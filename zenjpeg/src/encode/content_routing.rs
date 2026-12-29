//! Content-based YCbCr chroma-subsampling routing from a shared
//! [`zenanalyze_api::Offer`].
//!
//! Natural photographs and smooth low-chroma illustrations generally achieve
//! better rate-distortion efficiency with 4:2:0 ([`ChromaSubsampling::Quarter`]),
//! whereas crisp colored UI, text, and hybrid web screenshots suffer visible
//! chroma blur under 2×2 subsampling and benefit from 4:4:4
//! ([`ChromaSubsampling::None`]).
//!
//! Rather than running a pixel scanner inside `zenjpeg`, this module consumes
//! a borrowed [`zenanalyze_api::Offer`] (or [`zenanalyze_api::OwnedOffer`])
//! produced by an orchestrator's shared analysis pass. Call
//! [`subsampling_request`] to unionize this module's required feature names
//! with other codecs before running one analysis pass; callers can also check
//! `offer.satisfies(&subsampling_request())` before routing.
//!
//! Thresholds and routing heuristics may be refined in minor releases as codec
//! and analyzer calibrations evolve.
//!
//! # Example
//!
//! ```rust
//! use zenanalyze_api::{NamedFeature, OwnedFeatureResult, OwnedOffer, Provenance, Value};
//! use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, content_routing};
//!
//! // Build (or obtain from an orchestrator) an offer satisfying `subsampling_request()`.
//! let offer = OwnedOffer::new(
//!     vec![
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("flat_color_block_ratio", 1), Value::F32(0.45)),
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("distinct_color_bins", 1), Value::U32(1200)),
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("uniformity", 1), Value::F32(0.85)),
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("edge_slope_stdev", 1), Value::F32(44.0)),
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("skin_tone_fraction", 1), Value::F32(0.01)),
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("palette_fits_in_256", 1), Value::Bool(false)),
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("is_grayscale", 1), Value::Bool(false)),
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("cb_peak_sharpness", 1), Value::F32(18.0)),
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("cr_peak_sharpness", 1), Value::F32(8.0)),
//!     ],
//!     Provenance::new("example"),
//! );
//!
//! let subsampling = content_routing::recommend_subsampling_owned(&offer)
//!     .unwrap_or(ChromaSubsampling::Quarter);
//! assert_eq!(subsampling, ChromaSubsampling::None);
//! let _config = EncoderConfig::ycbcr(85.0, subsampling);
//! ```

use zenanalyze_api::{Offer, OwnedOffer, Request, Select, Value};

use crate::encode::encoder_types::ChromaSubsampling;

/// Bare `zenanalyze-api` feature names required by [`recommend_subsampling`]
/// and [`recommend_subsampling_owned`].
///
/// Requested via [`Select::Names`] so callers can satisfy the ask from any
/// compatible analyzer version without naming a concrete analyzer crate here.
pub const SUBSAMPLING_FEATURES: &[&str] = &[
    "flat_color_block_ratio",
    "distinct_color_bins",
    "uniformity",
    "edge_slope_stdev",
    "skin_tone_fraction",
    "palette_fits_in_256",
    "is_grayscale",
    "cb_peak_sharpness",
    "cr_peak_sharpness",
];

/// Feature ask for an orchestrator unionizing requests across multiple codecs
/// before running one shared analysis pass.
#[must_use]
pub fn subsampling_request() -> Request<'static> {
    Request::new(Select::Names(SUBSAMPLING_FEATURES))
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ChromaRoutingSignals {
    flat_color_block_ratio: f32,
    distinct_color_bins: u32,
    uniformity: f32,
    edge_slope_stdev: f32,
    skin_tone_fraction: f32,
    palette_fits_in_256: bool,
    is_grayscale: bool,
    cb_peak_sharpness: f32,
    cr_peak_sharpness: f32,
}

fn finite_f32(v: Option<Value>) -> Option<f32> {
    let x = v?.to_f32();
    x.is_finite().then_some(x)
}

fn u32_of(v: Option<Value>) -> Option<u32> {
    match v? {
        Value::U32(x) => Some(x),
        other => {
            let x = other.to_f32();
            (x.is_finite() && x >= 0.0 && x <= u32::MAX as f32).then_some(x as u32)
        }
    }
}

fn bool_of(v: Option<Value>) -> Option<bool> {
    match v? {
        Value::Bool(b) => Some(b),
        other => {
            let x = other.to_f32();
            x.is_finite().then_some(x > 0.5)
        }
    }
}

fn signals_from_lookup(mut get: impl FnMut(&str) -> Option<Value>) -> Option<ChromaRoutingSignals> {
    Some(ChromaRoutingSignals {
        flat_color_block_ratio: finite_f32(get("flat_color_block_ratio"))?,
        distinct_color_bins: u32_of(get("distinct_color_bins"))?,
        uniformity: finite_f32(get("uniformity"))?,
        edge_slope_stdev: finite_f32(get("edge_slope_stdev"))?,
        skin_tone_fraction: finite_f32(get("skin_tone_fraction"))?,
        palette_fits_in_256: bool_of(get("palette_fits_in_256"))?,
        is_grayscale: bool_of(get("is_grayscale"))?,
        cb_peak_sharpness: finite_f32(get("cb_peak_sharpness"))?,
        cr_peak_sharpness: finite_f32(get("cr_peak_sharpness"))?,
    })
}

fn signals_from_offer(offer: &Offer<'_>) -> Option<ChromaRoutingSignals> {
    signals_from_lookup(|name| offer.get(name).map(zenanalyze_api::FeatureResult::value))
}

fn signals_from_owned_offer(offer: &OwnedOffer) -> Option<ChromaRoutingSignals> {
    signals_from_lookup(|name| {
        offer
            .get(name)
            .map(zenanalyze_api::OwnedFeatureResult::value)
    })
}

fn recommend_chroma_subsampling(signals: &ChromaRoutingSignals) -> ChromaSubsampling {
    if signals.is_grayscale {
        return ChromaSubsampling::Quarter;
    }

    // 1. Non-photo gate:
    //    - Portrait/skin rescue keeps photographic skin + lens-MTF edges on 4:2:0.
    //    - Three complementary cues identify UI, web hybrids, documents, charts,
    //      and indexed graphics.
    if signals.skin_tone_fraction >= 0.15 && signals.edge_slope_stdev < 35.0 {
        return ChromaSubsampling::Quarter;
    }
    let sharp_synthetic =
        signals.edge_slope_stdev >= 38.0 && signals.flat_color_block_ratio >= 0.35;
    let flat_limited_palette = signals.flat_color_block_ratio >= 0.50
        && signals.distinct_color_bins < 4096
        && (signals.flat_color_block_ratio >= 0.70
            || (signals.uniformity >= 0.80 && signals.edge_slope_stdev >= 15.0));
    let indexed_graphics = signals.palette_fits_in_256
        && (signals.edge_slope_stdev >= 35.0 || signals.flat_color_block_ratio >= 0.35);
    if !(sharp_synthetic || flat_limited_palette || indexed_graphics) {
        return ChromaSubsampling::Quarter;
    }

    // 2. Chroma-edge gate: route to 4:4:4 only when strong chroma edges drive
    //    high peak Cb/Cr gradient magnitude; smooth/low-chroma flat artwork
    //    regresses under 4:4:4 and stays on 4:2:0.
    let peak = signals.cb_peak_sharpness.max(signals.cr_peak_sharpness);
    if peak >= 12.0 {
        ChromaSubsampling::None
    } else {
        ChromaSubsampling::Quarter
    }
}

/// Recommend YCbCr [`ChromaSubsampling`] from a borrowed [`Offer`].
///
/// Returns `None` if any feature in [`SUBSAMPLING_FEATURES`] is absent from
/// `offer`, carries a non-finite value, or supplies a negative
/// `distinct_color_bins` count (callers can also pre-check with
/// `offer.satisfies(&subsampling_request())` and fall back via
/// `.unwrap_or(ChromaSubsampling::Quarter)`).
///
/// When all required features are present and finite:
/// - Returns `Some(ChromaSubsampling::None)` (4:4:4) for non-photographic,
///   non-grayscale content with strong chroma edges (colored UI, text, and
///   hybrid web screenshots).
/// - Returns `Some(ChromaSubsampling::Quarter)` (4:2:0) for natural
///   photographs, grayscale images, and smooth low-chroma illustrations.
#[must_use]
pub fn recommend_subsampling(offer: &Offer<'_>) -> Option<ChromaSubsampling> {
    signals_from_offer(offer).map(|s| recommend_chroma_subsampling(&s))
}

/// Recommend YCbCr [`ChromaSubsampling`] from an [`OwnedOffer`].
///
/// Same decision rule and `None` contract as [`recommend_subsampling`].
#[must_use]
pub fn recommend_subsampling_owned(offer: &OwnedOffer) -> Option<ChromaSubsampling> {
    signals_from_owned_offer(offer).map(|s| recommend_chroma_subsampling(&s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use zenanalyze_api::{FeatureResult, NamedFeature, OwnedFeatureResult, Provenance};

    fn make_owned(pairs: &[(&str, Value)]) -> OwnedOffer {
        let cells: Vec<OwnedFeatureResult> = pairs
            .iter()
            .map(|(name, value)| {
                let q = NamedFeature::qualified_for(name, 0x1234_5678);
                OwnedFeatureResult::new(&q, *value)
            })
            .collect();
        OwnedOffer::new(cells, Provenance::new("test"))
    }

    fn complete_pairs(s: &ChromaRoutingSignals) -> [(&'static str, Value); 9] {
        [
            (
                "flat_color_block_ratio",
                Value::F32(s.flat_color_block_ratio),
            ),
            ("distinct_color_bins", Value::U32(s.distinct_color_bins)),
            ("uniformity", Value::F32(s.uniformity)),
            ("edge_slope_stdev", Value::F32(s.edge_slope_stdev)),
            ("skin_tone_fraction", Value::F32(s.skin_tone_fraction)),
            ("palette_fits_in_256", Value::Bool(s.palette_fits_in_256)),
            ("is_grayscale", Value::Bool(s.is_grayscale)),
            ("cb_peak_sharpness", Value::F32(s.cb_peak_sharpness)),
            ("cr_peak_sharpness", Value::F32(s.cr_peak_sharpness)),
        ]
    }

    fn base_photo() -> ChromaRoutingSignals {
        ChromaRoutingSignals {
            flat_color_block_ratio: 0.05,
            distinct_color_bins: 15000,
            uniformity: 0.20,
            edge_slope_stdev: 24.0,
            skin_tone_fraction: 0.0,
            palette_fits_in_256: false,
            is_grayscale: false,
            cb_peak_sharpness: 18.0,
            cr_peak_sharpness: 5.0,
        }
    }

    #[test]
    fn looked_up_feature_names_match_subsampling_features_bidirectionally() {
        let mut looked_up = BTreeSet::new();
        let all = complete_pairs(&base_photo());
        let lookup = |name: &str| {
            looked_up.insert(name.to_string());
            all.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
        };
        assert!(signals_from_lookup(lookup).is_some());

        let declared: BTreeSet<String> = SUBSAMPLING_FEATURES
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert_eq!(
            looked_up, declared,
            "lookup set and SUBSAMPLING_FEATURES must be identical"
        );
        assert_eq!(SUBSAMPLING_FEATURES.len(), declared.len());
    }

    #[test]
    fn subsampling_request_matches_features_and_offer_satisfaction() {
        let req = subsampling_request();
        match req.select() {
            Select::Names(names) => assert_eq!(names, SUBSAMPLING_FEATURES),
            other => panic!("expected Select::Names, got {other:?}"),
        }

        let complete_owned = make_owned(&complete_pairs(&base_photo()));
        let complete_cells: Vec<FeatureResult<'_>> = complete_owned
            .features()
            .iter()
            .map(OwnedFeatureResult::as_ref)
            .collect();
        let complete_offer = Offer::new(&complete_cells, Provenance::new("test"));
        assert!(complete_offer.satisfies(&req));

        let empty_offer = Offer::new(&[], Provenance::new("empty"));
        assert!(!empty_offer.satisfies(&req));
    }

    #[test]
    fn float_coercion_handles_valid_range_overflow_and_bool_fallbacks() {
        assert_eq!(u32_of(None), None);
        assert_eq!(u32_of(Some(Value::U32(42))), Some(42));
        assert_eq!(u32_of(Some(Value::F32(1200.0))), Some(1200));
        assert_eq!(u32_of(Some(Value::F32(-1.0))), None);
        assert_eq!(u32_of(Some(Value::F32(1e20))), None);
        assert_eq!(u32_of(Some(Value::F32(f32::NAN))), None);

        assert_eq!(bool_of(None), None);
        assert_eq!(bool_of(Some(Value::Bool(true))), Some(true));
        assert_eq!(bool_of(Some(Value::Bool(false))), Some(false));
        assert_eq!(bool_of(Some(Value::F32(1.0))), Some(true));
        assert_eq!(bool_of(Some(Value::F32(0.0))), Some(false));
        assert_eq!(bool_of(Some(Value::F32(f32::NAN))), None);

        // Verify float-encoded count/bool features round-trip through Offer routing.
        let mut pairs = complete_pairs(&ChromaRoutingSignals {
            flat_color_block_ratio: 0.55,
            distinct_color_bins: 1200,
            uniformity: 0.85,
            edge_slope_stdev: 44.0,
            skin_tone_fraction: 0.0,
            palette_fits_in_256: false,
            is_grayscale: false,
            cb_peak_sharpness: 18.0,
            cr_peak_sharpness: 6.0,
        });
        for (name, val) in &mut pairs {
            match *name {
                "distinct_color_bins" => *val = Value::F32(1200.0),
                "palette_fits_in_256" => *val = Value::F32(1.0),
                "is_grayscale" => *val = Value::F32(0.0),
                _ => {}
            }
        }
        assert_eq!(
            recommend_subsampling_owned(&make_owned(&pairs)),
            Some(ChromaSubsampling::None)
        );
        for (name, val) in &mut pairs {
            if *name == "distinct_color_bins" {
                *val = Value::F32(1e20);
            }
        }
        assert_eq!(recommend_subsampling_owned(&make_owned(&pairs)), None);
    }

    #[test]
    fn missing_or_non_finite_feature_returns_none_never_silently_disabling_vetoes() {
        let empty = OwnedOffer::new(Vec::new(), Provenance::new("empty"));
        assert_eq!(recommend_subsampling_owned(&empty), None);

        // Portrait with all 9 features returns Some(Quarter).
        let portrait = ChromaRoutingSignals {
            flat_color_block_ratio: 0.60,
            distinct_color_bins: 2000,
            uniformity: 0.90,
            edge_slope_stdev: 22.0,
            skin_tone_fraction: 0.25,
            palette_fits_in_256: false,
            is_grayscale: false,
            cb_peak_sharpness: 20.0,
            cr_peak_sharpness: 18.0,
        };
        let all = complete_pairs(&portrait);
        let full_owned = make_owned(&all);
        let full_borrowed_cells: Vec<FeatureResult<'_>> = full_owned
            .features()
            .iter()
            .map(OwnedFeatureResult::as_ref)
            .collect();
        let full_offer = Offer::new(&full_borrowed_cells, Provenance::new("test"));
        assert_eq!(
            recommend_subsampling(&full_offer),
            Some(ChromaSubsampling::Quarter)
        );
        assert_eq!(
            recommend_subsampling_owned(&full_owned),
            Some(ChromaSubsampling::Quarter)
        );

        // Dropping ANY single feature must yield None (including vetoes like
        // skin_tone_fraction or is_grayscale).
        for drop_idx in 0..all.len() {
            let partial: Vec<(&str, Value)> = all
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != drop_idx)
                .map(|(_, kv)| *kv)
                .collect();
            let owned = make_owned(&partial);
            let borrowed_cells: Vec<FeatureResult<'_>> = owned
                .features()
                .iter()
                .map(OwnedFeatureResult::as_ref)
                .collect();
            let offer = Offer::new(&borrowed_cells, Provenance::new("test"));
            assert_eq!(
                recommend_subsampling(&offer),
                None,
                "dropping {} must return None",
                all[drop_idx].0
            );
            assert_eq!(
                recommend_subsampling_owned(&owned),
                None,
                "dropping {} must return None (owned)",
                all[drop_idx].0
            );
        }

        // Non-finite values on ANY float feature (and non-finite/negative values
        // sent as F32 for bool/count features) must yield None.
        let float_features = [
            "flat_color_block_ratio",
            "uniformity",
            "edge_slope_stdev",
            "skin_tone_fraction",
            "cb_peak_sharpness",
            "cr_peak_sharpness",
            "is_grayscale",
            "palette_fits_in_256",
            "distinct_color_bins",
        ];
        for feat in float_features {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut mutated = all;
                for (name, val) in &mut mutated {
                    if *name == feat {
                        *val = Value::F32(bad);
                    }
                }
                let owned = make_owned(&mutated);
                assert_eq!(
                    recommend_subsampling_owned(&owned),
                    None,
                    "non-finite {bad} on {feat} must return None"
                );
            }
        }
        // Negative `distinct_color_bins` supplied as F32 must yield None.
        let mut neg_bins = all;
        for (name, val) in &mut neg_bins {
            if *name == "distinct_color_bins" {
                *val = Value::F32(-1.0);
            }
        }
        assert_eq!(recommend_subsampling_owned(&make_owned(&neg_bins)), None);
    }

    #[test]
    fn each_branch_threshold_and_veto_is_individually_verified() {
        // Baseline photo stays Quarter even with strong chroma edges.
        assert_eq!(
            recommend_chroma_subsampling(&base_photo()),
            ChromaSubsampling::Quarter
        );

        // Branch 1 (sharp_synthetic): isolated (bins >= 4096, pal256 = false).
        let sharp_only = ChromaRoutingSignals {
            flat_color_block_ratio: 0.35,
            distinct_color_bins: 6000,
            uniformity: 0.50,
            edge_slope_stdev: 38.0,
            skin_tone_fraction: 0.0,
            palette_fits_in_256: false,
            is_grayscale: false,
            cb_peak_sharpness: 12.0,
            cr_peak_sharpness: 0.0,
        };
        assert_eq!(
            recommend_chroma_subsampling(&sharp_only),
            ChromaSubsampling::None
        );
        // Below edge_slope_stdev threshold (37.9 < 38.0) -> Quarter.
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                edge_slope_stdev: 37.9,
                ..sharp_only
            }),
            ChromaSubsampling::Quarter
        );
        // Below flat_color_block_ratio threshold (0.34 < 0.35) -> Quarter.
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                flat_color_block_ratio: 0.34,
                ..sharp_only
            }),
            ChromaSubsampling::Quarter
        );

        // Branch 2a (flat_limited_palette via uniformity + slope): isolated
        // (edge_slope_stdev < 38, pal256 = false, flat in [0.50, 0.70)).
        let flat_unif = ChromaRoutingSignals {
            flat_color_block_ratio: 0.50,
            distinct_color_bins: 4095,
            uniformity: 0.80,
            edge_slope_stdev: 15.0,
            skin_tone_fraction: 0.0,
            palette_fits_in_256: false,
            is_grayscale: false,
            cb_peak_sharpness: 0.0,
            cr_peak_sharpness: 12.0, // Cr-only peak!
        };
        assert_eq!(
            recommend_chroma_subsampling(&flat_unif),
            ChromaSubsampling::None
        );
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                flat_color_block_ratio: 0.49,
                ..flat_unif
            }),
            ChromaSubsampling::Quarter
        );
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                distinct_color_bins: 4096,
                ..flat_unif
            }),
            ChromaSubsampling::Quarter
        );
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                uniformity: 0.79,
                ..flat_unif
            }),
            ChromaSubsampling::Quarter
        );
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                edge_slope_stdev: 14.9,
                ..flat_unif
            }),
            ChromaSubsampling::Quarter
        );
        // 32-bin colored UI must NOT be misrouted to 4:2:0 when !is_grayscale and peak >= 12.
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                distinct_color_bins: 32,
                ..flat_unif
            }),
            ChromaSubsampling::None
        );

        // Branch 2b (flat_limited_palette via flat >= 0.70 even with low uniformity/slope).
        let very_flat = ChromaRoutingSignals {
            flat_color_block_ratio: 0.70,
            uniformity: 0.50,
            edge_slope_stdev: 10.0,
            ..flat_unif
        };
        assert_eq!(
            recommend_chroma_subsampling(&very_flat),
            ChromaSubsampling::None
        );
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                flat_color_block_ratio: 0.69,
                ..very_flat
            }),
            ChromaSubsampling::Quarter
        );

        // Branch 3 (indexed_graphics): isolated (flat < 0.50, slope < 38).
        let indexed_by_slope = ChromaRoutingSignals {
            flat_color_block_ratio: 0.20,
            distinct_color_bins: 120,
            uniformity: 0.40,
            edge_slope_stdev: 35.0,
            skin_tone_fraction: 0.0,
            palette_fits_in_256: true,
            is_grayscale: false,
            cb_peak_sharpness: 14.0,
            cr_peak_sharpness: 2.0,
        };
        assert_eq!(
            recommend_chroma_subsampling(&indexed_by_slope),
            ChromaSubsampling::None
        );
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                edge_slope_stdev: 34.9,
                ..indexed_by_slope
            }),
            ChromaSubsampling::Quarter
        );
        let indexed_by_flat = ChromaRoutingSignals {
            flat_color_block_ratio: 0.35,
            edge_slope_stdev: 10.0,
            ..indexed_by_slope
        };
        assert_eq!(
            recommend_chroma_subsampling(&indexed_by_flat),
            ChromaSubsampling::None
        );
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                flat_color_block_ratio: 0.34,
                ..indexed_by_flat
            }),
            ChromaSubsampling::Quarter
        );

        // Skin-tone portrait rescue threshold (0.15) and edge-slope cap (< 35.0).
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                skin_tone_fraction: 0.15,
                edge_slope_stdev: 34.9,
                ..flat_unif
            }),
            ChromaSubsampling::Quarter
        );
        // Below skin threshold (0.14) does not rescue.
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                skin_tone_fraction: 0.14,
                edge_slope_stdev: 20.0,
                ..flat_unif
            }),
            ChromaSubsampling::None
        );
        // At edge_slope_stdev == 35.0, skin rescue does NOT suppress non-photo content.
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                skin_tone_fraction: 0.20,
                edge_slope_stdev: 35.0,
                ..flat_unif
            }),
            ChromaSubsampling::None
        );

        // Chroma peak threshold (both Cb and Cr below 12.0 -> Quarter).
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                cb_peak_sharpness: 11.9,
                cr_peak_sharpness: 11.9,
                ..sharp_only
            }),
            ChromaSubsampling::Quarter
        );
        // Grayscale veto -> Quarter.
        assert_eq!(
            recommend_chroma_subsampling(&ChromaRoutingSignals {
                is_grayscale: true,
                ..sharp_only
            }),
            ChromaSubsampling::Quarter
        );
    }

    #[test]
    fn recommended_subsampling_roundtrips_through_encoder_and_independent_decoder() {
        use crate::encoder::{EncoderConfig, PixelLayout};

        let (w, h) = (32u32, 32u32);
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 3) as usize;
                rgb[idx] = if (x / 4 + y / 4) % 2 == 0 { 220 } else { 30 };
                rgb[idx + 1] = if x < 16 { 40 } else { 200 };
                rgb[idx + 2] = 128;
            }
        }
        let ui_offer = make_owned(&complete_pairs(&ChromaRoutingSignals {
            flat_color_block_ratio: 0.55,
            distinct_color_bins: 64,
            uniformity: 0.85,
            edge_slope_stdev: 48.0,
            skin_tone_fraction: 0.0,
            palette_fits_in_256: false,
            is_grayscale: false,
            cb_peak_sharpness: 25.0,
            cr_peak_sharpness: 4.0,
        }));
        let photo_offer = make_owned(&complete_pairs(&base_photo()));

        let sub_ui = recommend_subsampling_owned(&ui_offer).expect("complete ui offer");
        let sub_photo = recommend_subsampling_owned(&photo_offer).expect("complete photo offer");
        assert_eq!(sub_ui, ChromaSubsampling::None);
        assert_eq!(sub_photo, ChromaSubsampling::Quarter);

        let mut mads = [0.0f64; 2];
        for (idx, (sub, expected_samp)) in [
            (sub_ui, [(1u8, 1u8), (1, 1), (1, 1)]),
            (sub_photo, [(2u8, 2u8), (1, 1), (1, 1)]),
        ]
        .into_iter()
        .enumerate()
        {
            let jpeg = EncoderConfig::ycbcr(85.0, sub)
                .encode_bytes(&rgb, w, h, PixelLayout::Rgb8Srgb)
                .expect("encode with recommended subsampling");
            let mut dec =
                zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(&jpeg));
            dec.decode_headers().expect("decode headers");
            let info = dec.info().expect("info");
            assert_eq!((info.width, info.height), (w as u16, h as u16));
            let decoded = dec.decode().expect("decode pixels");
            assert_eq!(decoded.len(), rgb.len());
            mads[idx] = rgb
                .iter()
                .zip(&decoded)
                .map(|(&a, &b)| (i32::from(a) - i32::from(b)).unsigned_abs() as f64)
                .sum::<f64>()
                / (rgb.len() as f64);
            let samp = find_sof_sampling(&jpeg).expect("SOF marker");
            assert_eq!(samp, expected_samp);
        }
        assert!(
            mads[0] < 8.0,
            "4:4:4 decode MAD on colored graphic too high: {:.2}",
            mads[0]
        );
        assert!(
            mads[0] * 2.0 < mads[1],
            "4:4:4 should strongly beat 4:2:0 on sharp colored graphic (444={:.2} vs 420={:.2})",
            mads[0],
            mads[1]
        );
        assert!(
            mads[1] < 25.0,
            "4:2:0 decode MAD unexpectedly huge: {:.2}",
            mads[1]
        );
    }

    fn find_sof_sampling(jpeg: &[u8]) -> Option<[(u8, u8); 3]> {
        let mut i = 2;
        while i + 4 < jpeg.len() {
            if jpeg[i] != 0xFF {
                i += 1;
                continue;
            }
            while i < jpeg.len() && jpeg[i] == 0xFF {
                i += 1;
            }
            if i >= jpeg.len() {
                break;
            }
            let marker = jpeg[i];
            i += 1;
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if i + 2 > jpeg.len() {
                break;
            }
            let len = u16::from_be_bytes([jpeg[i], jpeg[i + 1]]) as usize;
            if matches!(marker, 0xC0..=0xC2) && i + 17 <= jpeg.len() && jpeg[i + 7] == 3 {
                // len(2) + precision(1) + h(2) + w(2) + ncomp(1) + 3 * (id(1) + samp(1) + q(1))
                let s0 = jpeg[i + 9];
                let s1 = jpeg[i + 12];
                let s2 = jpeg[i + 15];
                return Some([
                    (s0 >> 4, s0 & 0x0F),
                    (s1 >> 4, s1 & 0x0F),
                    (s2 >> 4, s2 & 0x0F),
                ]);
            }
            i += len;
        }
        None
    }
}
