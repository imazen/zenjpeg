//! Content-based YCbCr chroma-subsampling routing from a shared
//! [`zenanalyze_api::Offer`].
//!
//! Natural photographs and low-chroma images generally achieve better
//! rate-distortion efficiency with 4:2:0 ([`ChromaSubsampling::Quarter`]),
//! whereas sharp chromatic edges (colored UI, text, plots, illustrations, and
//! high-quality colorful detail) benefit from 4:4:4 ([`ChromaSubsampling::None`]).
//! Across `zenjpeg`'s 4D `imazen-26` sweep (`n=344` renditions across photo,
//! screen/UI, text/mixed, and line-art, `64²..4096²`, `q5..q95`, progressive/
//! baseline/auto-optimize), 4:2:2 and 4:4:0 are Pareto-dominated on Zensim-A,
//! Zensim-B, and SSIMULACRA2 by the binary `{4:2:0, 4:4:4}` choice, and
//! scaling chroma quant tables coarser on 4:4:4 degrades rate-distortion
//! relative to `zenjpeg`'s default 3-table matrices.
//!
//! Rather than running a pixel scanner inside `zenjpeg`, this module consumes
//! a borrowed [`zenanalyze_api::Offer`] (or [`zenanalyze_api::OwnedOffer`])
//! produced by an orchestrator's shared analysis pass. Only five lightweight
//! features are required (Tier-2 chroma sharpness + strict grayscale — measured
//! `2.87 ms` median at 1 MP and `2.15 ms` at 4K via `zenanalyze::offer_for_request_view`
//! on an Intel Core Ultra 7 host). Call [`subsampling_request`] to unionize this
//! module's required feature names with other codecs before running one
//! analysis pass; callers can also check
//! `offer.satisfies(&subsampling_request())` before routing.
//!
//! Prefer [`ChromaSubsampling::from_offer`] /
//! [`ChromaSubsampling::from_owned_offer`] when the target [`Quality`] is
//! known: switching to 4:4:4 at a quality-dependent chroma-sharpness threshold
//! avoids low-quality bitrate blowups while capturing high-quality chromatic
//! fidelity. Use [`recommend_subsampling`] / [`recommend_subsampling_owned`]
//! when quality is unknown (conservative low-Q-safe threshold).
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
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("is_grayscale", 1), Value::Bool(false)),
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("cb_horiz_sharpness", 1), Value::F32(0.06)),
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("cb_vert_sharpness", 1), Value::F32(0.05)),
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("cr_horiz_sharpness", 1), Value::F32(0.07)),
//!         OwnedFeatureResult::new(&NamedFeature::qualified_for("cr_vert_sharpness", 1), Value::F32(0.04)),
//!     ],
//!     Provenance::new("example"),
//! );
//!
//! // Quality-aware routing (recommended when target quality is known):
//! let subsampling = ChromaSubsampling::from_owned_offer(&offer, 85.0)
//!     .unwrap_or(ChromaSubsampling::Quarter);
//! assert_eq!(subsampling, ChromaSubsampling::None);
//! let _config = EncoderConfig::ycbcr(85.0, subsampling);
//! ```

use zenanalyze_api::{Offer, OwnedOffer, Request, Select, Value};

use crate::encode::encoder_types::{ChromaSubsampling, Quality};

/// Bare `zenanalyze-api` feature names required by [`recommend_subsampling`],
/// [`recommend_subsampling_owned`], [`ChromaSubsampling::from_offer`], and
/// [`ChromaSubsampling::from_owned_offer`].
///
/// Requested via [`Select::Names`] so callers can satisfy the ask from any
/// compatible analyzer version without naming a concrete analyzer crate here.
/// Only Tier-2 chroma sharpness and strict grayscale are requested.
pub const SUBSAMPLING_FEATURES: &[&str] = &[
    "is_grayscale",
    "cb_horiz_sharpness",
    "cb_vert_sharpness",
    "cr_horiz_sharpness",
    "cr_vert_sharpness",
];

/// Minimum internal quality at which 4:4:4 can be recommended.
/// Below `q = 20`, heavy chroma quantization makes 4:2:0 dominate even on
/// sharp chromatic UI.
const MIN_QUALITY_FOR_444: f32 = 20.0;

/// Minimum mean Tier-2 chroma sharpness required to consider 4:4:4.
/// Protects near-achromatic images (e.g., grayscale with minor sensor noise)
/// from paying 4:4:4 overhead at very high quality.
const MIN_CHROMA_SHARPNESS: f32 = 5e-4;

/// Conservative quality-independent threshold on mean Tier-2 chroma sharpness
/// (approximately matches the `q = 20` crossover of `0.03953` on the
/// quality-dependent curve).
const QUALITY_INDEPENDENT_THRESHOLD: f32 = 0.04;

/// Feature ask for an orchestrator unionizing requests across multiple codecs
/// before running one shared analysis pass.
#[must_use]
pub fn subsampling_request() -> Request<'static> {
    Request::new(Select::Names(SUBSAMPLING_FEATURES))
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ChromaRoutingSignals {
    is_grayscale: bool,
    cb_horiz_sharpness: f32,
    cb_vert_sharpness: f32,
    cr_horiz_sharpness: f32,
    cr_vert_sharpness: f32,
}

impl ChromaRoutingSignals {
    #[inline]
    fn mean_chroma_sharpness(self) -> f32 {
        0.25 * (self.cb_horiz_sharpness
            + self.cb_vert_sharpness
            + self.cr_horiz_sharpness
            + self.cr_vert_sharpness)
    }
}

fn non_negative_f32(v: Option<Value>) -> Option<f32> {
    let x = v?.to_f32();
    (x.is_finite() && x >= 0.0).then_some(x)
}

fn bool_of(v: Option<Value>) -> Option<bool> {
    match v? {
        Value::Bool(b) => Some(b),
        other => {
            let x = other.to_f32();
            (x.is_finite() && (0.0..=1.0).contains(&x)).then_some(x > 0.5)
        }
    }
}

fn validated_internal_quality(quality: Quality) -> Option<f32> {
    let raw_finite = match quality {
        Quality::ApproxJpegli(q) => q.is_finite(),
        Quality::ApproxMozjpeg(_) => true,
        Quality::ApproxSsim2(s) => s.is_finite(),
        Quality::ApproxButteraugli(d) => d.is_finite(),
    };
    if !raw_finite {
        return None;
    }
    let internal = quality.to_internal();
    internal.is_finite().then_some(internal)
}

fn signals_from_lookup(mut get: impl FnMut(&str) -> Option<Value>) -> Option<ChromaRoutingSignals> {
    Some(ChromaRoutingSignals {
        is_grayscale: bool_of(get("is_grayscale"))?,
        cb_horiz_sharpness: non_negative_f32(get("cb_horiz_sharpness"))?,
        cb_vert_sharpness: non_negative_f32(get("cb_vert_sharpness"))?,
        cr_horiz_sharpness: non_negative_f32(get("cr_horiz_sharpness"))?,
        cr_vert_sharpness: non_negative_f32(get("cr_vert_sharpness"))?,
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

fn recommend_chroma_subsampling_qi(signals: &ChromaRoutingSignals) -> ChromaSubsampling {
    if signals.is_grayscale {
        return ChromaSubsampling::Quarter;
    }
    if signals.mean_chroma_sharpness() >= QUALITY_INDEPENDENT_THRESHOLD {
        ChromaSubsampling::None
    } else {
        ChromaSubsampling::Quarter
    }
}

fn recommend_chroma_subsampling_for_quality(
    signals: &ChromaRoutingSignals,
    quality_internal: f32,
) -> ChromaSubsampling {
    if signals.is_grayscale {
        return ChromaSubsampling::Quarter;
    }
    let mean = signals.mean_chroma_sharpness();
    if mean < MIN_CHROMA_SHARPNESS {
        return ChromaSubsampling::Quarter;
    }
    let q = quality_internal.clamp(0.0, 100.0);
    if q < MIN_QUALITY_FOR_444 {
        return ChromaSubsampling::Quarter;
    }
    // Calibrated on imazen-26 train (220 renditions, 64²..4096², q5..q95):
    //   threshold(q) = max(0.05, 0.50 - 0.50 * (q - 75) / 25)
    // Lower quality demands much sharper chroma detail to justify 4:4:4;
    // high quality switches to 4:4:4 even on moderate chroma detail.
    let threshold = (0.50 - 0.50 * (q - 75.0) / 25.0).max(0.05);
    if (mean * 100.0).ln_1p() >= threshold {
        ChromaSubsampling::None
    } else {
        ChromaSubsampling::Quarter
    }
}

/// Recommend YCbCr [`ChromaSubsampling`] from a borrowed [`Offer`] without
/// knowing the target encode quality.
///
/// Returns `None` if any feature in [`SUBSAMPLING_FEATURES`] is absent from
/// `offer`, carries a non-finite value, or supplies a negative sharpness value
/// (callers can also pre-check with `offer.satisfies(&subsampling_request())`
/// and fall back via `.unwrap_or(ChromaSubsampling::Quarter)`).
///
/// Uses a conservative low-quality-safe threshold (`mean_t2 >= 0.04`). When
/// the target encode quality is known, prefer
/// [`ChromaSubsampling::from_offer`], which unlocks additional rate-distortion
/// gains across mid and high qualities.
#[must_use]
pub fn recommend_subsampling(offer: &Offer<'_>) -> Option<ChromaSubsampling> {
    signals_from_offer(offer).map(|s| recommend_chroma_subsampling_qi(&s))
}

/// Recommend YCbCr [`ChromaSubsampling`] from an [`OwnedOffer`] without
/// knowing the target encode quality.
///
/// Same decision rule and `None` contract as [`recommend_subsampling`].
#[must_use]
pub fn recommend_subsampling_owned(offer: &OwnedOffer) -> Option<ChromaSubsampling> {
    signals_from_owned_offer(offer).map(|s| recommend_chroma_subsampling_qi(&s))
}

impl ChromaSubsampling {
    /// Recommend YCbCr [`ChromaSubsampling`] for `quality` from a borrowed
    /// [`zenanalyze_api::Offer`].
    ///
    /// Returns `None` if `quality` maps to a non-finite internal quality or if
    /// any feature in [`SUBSAMPLING_FEATURES`] is missing, non-finite, or
    /// negative.
    ///
    /// Uses a quality-dependent threshold on Tier-2 mean chroma sharpness
    /// (`cb/cr` horizontal and vertical):
    /// - Below `q = 20`, grayscale, or near-achromatic (`mean < 5e-4`):
    ///   returns `Some(ChromaSubsampling::Quarter)` (4:2:0).
    /// - Otherwise returns `Some(ChromaSubsampling::None)` (4:4:4) when
    ///   `ln(1 + 100 * mean) >= max(0.05, 0.50 - 0.50 * (q - 75) / 25)`.
    #[must_use]
    pub fn from_offer(offer: &Offer<'_>, quality: impl Into<Quality>) -> Option<Self> {
        let q = validated_internal_quality(quality.into())?;
        let signals = signals_from_offer(offer)?;
        Some(recommend_chroma_subsampling_for_quality(&signals, q))
    }

    /// Recommend YCbCr [`ChromaSubsampling`] for `quality` from an
    /// [`zenanalyze_api::OwnedOffer`].
    ///
    /// Same decision rule and `None` contract as [`Self::from_offer`].
    #[must_use]
    pub fn from_owned_offer(offer: &OwnedOffer, quality: impl Into<Quality>) -> Option<Self> {
        let q = validated_internal_quality(quality.into())?;
        let signals = signals_from_owned_offer(offer)?;
        Some(recommend_chroma_subsampling_for_quality(&signals, q))
    }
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

    fn complete_pairs(s: &ChromaRoutingSignals) -> [(&'static str, Value); 5] {
        [
            ("is_grayscale", Value::Bool(s.is_grayscale)),
            ("cb_horiz_sharpness", Value::F32(s.cb_horiz_sharpness)),
            ("cb_vert_sharpness", Value::F32(s.cb_vert_sharpness)),
            ("cr_horiz_sharpness", Value::F32(s.cr_horiz_sharpness)),
            ("cr_vert_sharpness", Value::F32(s.cr_vert_sharpness)),
        ]
    }

    fn make_signals(is_grayscale: bool, mean: f32) -> ChromaRoutingSignals {
        ChromaRoutingSignals {
            is_grayscale,
            cb_horiz_sharpness: mean,
            cb_vert_sharpness: mean,
            cr_horiz_sharpness: mean,
            cr_vert_sharpness: mean,
        }
    }

    #[test]
    fn looked_up_feature_names_match_subsampling_features_bidirectionally() {
        let mut looked_up = BTreeSet::new();
        let all = complete_pairs(&make_signals(false, 0.01));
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

        let complete_owned = make_owned(&complete_pairs(&make_signals(false, 0.01)));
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
    fn coercion_rejects_negative_or_non_finite_values_and_accepts_float_bools() {
        assert_eq!(non_negative_f32(None), None);
        assert_eq!(non_negative_f32(Some(Value::F32(0.0))), Some(0.0));
        assert_eq!(non_negative_f32(Some(Value::F32(-0.001))), None);
        assert_eq!(non_negative_f32(Some(Value::F32(f32::NAN))), None);
        assert_eq!(non_negative_f32(Some(Value::F32(f32::INFINITY))), None);

        assert_eq!(bool_of(None), None);
        assert_eq!(bool_of(Some(Value::Bool(true))), Some(true));
        assert_eq!(bool_of(Some(Value::Bool(false))), Some(false));
        assert_eq!(bool_of(Some(Value::F32(1.0))), Some(true));
        assert_eq!(bool_of(Some(Value::F32(0.0))), Some(false));
        assert_eq!(bool_of(Some(Value::F32(-1.0))), None);
        assert_eq!(bool_of(Some(Value::F32(1.5))), None);
        assert_eq!(bool_of(Some(Value::F32(f32::NAN))), None);

        // Float-encoded is_grayscale works identically through both QI and QD paths.
        let mut pairs = complete_pairs(&make_signals(false, 0.06));
        pairs[0] = ("is_grayscale", Value::F32(0.0));
        let owned = make_owned(&pairs);
        assert_eq!(
            recommend_subsampling_owned(&owned),
            Some(ChromaSubsampling::None)
        );
        assert_eq!(
            ChromaSubsampling::from_owned_offer(&owned, 85.0),
            Some(ChromaSubsampling::None)
        );
        pairs[0] = ("is_grayscale", Value::F32(1.0));
        let owned_gray = make_owned(&pairs);
        assert_eq!(
            recommend_subsampling_owned(&owned_gray),
            Some(ChromaSubsampling::Quarter)
        );
        assert_eq!(
            ChromaSubsampling::from_owned_offer(&owned_gray, 95.0),
            Some(ChromaSubsampling::Quarter)
        );
    }

    #[test]
    fn missing_non_finite_or_negative_inputs_return_none() {
        let empty = OwnedOffer::new(Vec::new(), Provenance::new("empty"));
        assert_eq!(recommend_subsampling_owned(&empty), None);
        assert_eq!(ChromaSubsampling::from_owned_offer(&empty, 85.0), None);

        let all = complete_pairs(&make_signals(false, 0.05));
        let full_owned = make_owned(&all);
        let full_cells: Vec<FeatureResult<'_>> = full_owned
            .features()
            .iter()
            .map(OwnedFeatureResult::as_ref)
            .collect();
        let full_offer = Offer::new(&full_cells, Provenance::new("test"));

        assert_eq!(
            recommend_subsampling(&full_offer),
            Some(ChromaSubsampling::None)
        );
        assert_eq!(
            ChromaSubsampling::from_offer(&full_offer, 85.0),
            Some(ChromaSubsampling::None)
        );
        // Non-finite quality returns None across all floating-point Quality variants.
        for bad_q in [
            Quality::ApproxJpegli(f32::NAN),
            Quality::ApproxJpegli(f32::INFINITY),
            Quality::ApproxJpegli(f32::NEG_INFINITY),
            Quality::ApproxSsim2(f32::NAN),
            Quality::ApproxSsim2(f32::INFINITY),
            Quality::ApproxSsim2(f32::NEG_INFINITY),
            Quality::ApproxButteraugli(f32::NAN),
            Quality::ApproxButteraugli(f32::INFINITY),
            Quality::ApproxButteraugli(f32::NEG_INFINITY),
        ] {
            assert_eq!(
                ChromaSubsampling::from_offer(&full_offer, bad_q),
                None,
                "non-finite {bad_q:?} must return None"
            );
            assert_eq!(
                ChromaSubsampling::from_owned_offer(&full_owned, bad_q),
                None,
                "non-finite {bad_q:?} must return None (owned)"
            );
        }

        // Dropping any single feature returns None across all 4 entry points.
        for drop_idx in 0..all.len() {
            let partial: Vec<(&str, Value)> = all
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != drop_idx)
                .map(|(_, kv)| *kv)
                .collect();
            let owned = make_owned(&partial);
            let cells: Vec<FeatureResult<'_>> = owned
                .features()
                .iter()
                .map(OwnedFeatureResult::as_ref)
                .collect();
            let offer = Offer::new(&cells, Provenance::new("test"));
            assert_eq!(recommend_subsampling(&offer), None);
            assert_eq!(recommend_subsampling_owned(&owned), None);
            assert_eq!(ChromaSubsampling::from_offer(&offer, 85.0), None);
            assert_eq!(ChromaSubsampling::from_owned_offer(&owned, 85.0), None);
        }

        // Non-finite or negative values on any feature return None.
        for feat in SUBSAMPLING_FEATURES {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, -1.0] {
                let mut mutated = all;
                for (name, val) in &mut mutated {
                    if *name == *feat {
                        *val = Value::F32(bad);
                    }
                }
                let owned = make_owned(&mutated);
                assert_eq!(recommend_subsampling_owned(&owned), None);
                assert_eq!(ChromaSubsampling::from_owned_offer(&owned, 85.0), None);
            }
        }
    }

    #[test]
    fn qi_and_qd_thresholds_vetoes_and_monotonicity_are_verified() {
        // Grayscale always stays Quarter regardless of sharpness or quality.
        let gray_sharp = make_signals(true, 1.0);
        assert_eq!(
            recommend_chroma_subsampling_qi(&gray_sharp),
            ChromaSubsampling::Quarter
        );
        assert_eq!(
            recommend_chroma_subsampling_for_quality(&gray_sharp, 100.0),
            ChromaSubsampling::Quarter
        );

        // Near-achromatic (< 5e-4) stays Quarter even at q=100.
        let near_gray = make_signals(false, 4e-4);
        assert_eq!(
            recommend_chroma_subsampling_for_quality(&near_gray, 100.0),
            ChromaSubsampling::Quarter
        );

        // QI boundary at mean = 0.04.
        assert_eq!(
            recommend_chroma_subsampling_qi(&make_signals(false, 0.0399)),
            ChromaSubsampling::Quarter
        );
        assert_eq!(
            recommend_chroma_subsampling_qi(&make_signals(false, 0.04)),
            ChromaSubsampling::None
        );

        // QD floor below q=20 stays Quarter even for high chroma sharpness.
        let very_sharp = make_signals(false, 0.20);
        assert_eq!(
            recommend_chroma_subsampling_for_quality(&very_sharp, 19.9),
            ChromaSubsampling::Quarter
        );
        assert_eq!(
            recommend_chroma_subsampling_for_quality(&very_sharp, 20.0),
            ChromaSubsampling::None
        );

        // QD quality-dependent crossover: moderate chroma (mean = 0.010,
        // ln(1 + 1.0) ≈ 0.693) stays 4:2:0 at q=60 (thr=0.80) and upgrades to
        // 4:4:4 at q=75 (thr=0.50).
        let moderate = make_signals(false, 0.010);
        assert_eq!(
            recommend_chroma_subsampling_for_quality(&moderate, 60.0),
            ChromaSubsampling::Quarter
        );
        assert_eq!(
            recommend_chroma_subsampling_for_quality(&moderate, 75.0),
            ChromaSubsampling::None
        );

        // QD high-quality threshold floor (0.05 at q=100): mean=0.0006
        // (ln(1+0.06)=0.0583 >= 0.05) -> None, while mean=0.0005
        // (ln(1+0.05)=0.0488 < 0.05) -> Quarter.
        assert_eq!(
            recommend_chroma_subsampling_for_quality(&make_signals(false, 0.0005), 100.0),
            ChromaSubsampling::Quarter
        );
        assert_eq!(
            recommend_chroma_subsampling_for_quality(&make_signals(false, 0.0006), 100.0),
            ChromaSubsampling::None
        );

        // Verify all 4 sharpness components contribute equally to mean_chroma_sharpness.
        let single_axis = ChromaRoutingSignals {
            is_grayscale: false,
            cb_horiz_sharpness: 0.16,
            cb_vert_sharpness: 0.0,
            cr_horiz_sharpness: 0.0,
            cr_vert_sharpness: 0.0,
        };
        assert_eq!(
            recommend_chroma_subsampling_qi(&single_axis),
            ChromaSubsampling::None
        );

        // Quality::ApproxSsim2 / ApproxMozjpeg / ApproxButteraugli all route through to_internal().
        let mod_owned = make_owned(&complete_pairs(&moderate));
        assert_eq!(
            ChromaSubsampling::from_owned_offer(&mod_owned, Quality::ApproxSsim2(85.0)),
            Some(ChromaSubsampling::None)
        );
        assert_eq!(
            ChromaSubsampling::from_owned_offer(&mod_owned, Quality::ApproxMozjpeg(35)),
            Some(ChromaSubsampling::Quarter)
        );
        assert_eq!(
            ChromaSubsampling::from_owned_offer(&mod_owned, Quality::ApproxButteraugli(1.0)),
            Some(ChromaSubsampling::None)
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
        let ui_offer = make_owned(&complete_pairs(&make_signals(false, 0.06)));
        let photo_offer = make_owned(&complete_pairs(&make_signals(false, 0.002)));

        // Matching-quality routing & encoding at Q85 (UI -> 4:4:4, smooth photo -> 4:2:0).
        let sub_ui =
            ChromaSubsampling::from_owned_offer(&ui_offer, 85.0).expect("complete ui offer");
        let sub_photo =
            ChromaSubsampling::from_owned_offer(&photo_offer, 85.0).expect("complete photo offer");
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
