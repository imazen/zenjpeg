//! Byte-identity keys for a resolved native encoder configuration.
//!
//! The key is scoped to the same image and job. Job-level metadata and limits
//! belong to that scope. The key includes the input layout and the resolved
//! parallel mode because the encoder can change restart framing in parallel.

use core::fmt::{self, Write as _};
use core::hash::{Hash as _, Hasher as _};
use std::hash::DefaultHasher;

use super::encoder_config::EncoderConfig;
use super::encoder_types::{AqMode, ChromaSubsampling, ColorMode, HuffmanStrategy, PixelLayout};
use super::plan::{TableResolveInputs, resolve_quant_tables};
use super::trellis::TrellisRdoMode;

#[cfg(feature = "metadata")]
use super::encoder_types::Quality;
#[cfg(feature = "metadata")]
use core::mem::discriminant;

struct StateHasher(DefaultHasher);

impl fmt::Write for StateHasher {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.0.write(text.as_bytes());
        Ok(())
    }
}

/// Hash the state consumed by the encoder after the adapter or sweep has
/// applied its presets and overrides. Digests are version-specific.
pub(crate) fn resolved_fingerprint(config: &EncoderConfig, layout: PixelLayout) -> u64 {
    // Exhaustive so a new native setting must get an explicit identity decision.
    let EncoderConfig {
        quality,
        quant_table_config,
        scan_mode,
        huffman,
        color_mode,
        downsampling_method,
        restart_mcu_rows,
        exact_restart_mcu_rows,
        force_restart_markers,
        edge_padding,
        #[cfg(feature = "parallel")]
        parallel,
        deringing,
        aq_enabled,
        aq_mode,
        allow_16bit_quant_tables,
        trellis,
        trellis_rdo,
        segments,
        pre_blur,
        encode_record,
        #[cfg(feature = "metadata")]
        record_history,
        tiny_file_mode,
        qybr_icc_profile,
        explicit_huffman: _,
        #[cfg(feature = "__boundary-rd")]
            boundary_rd_mode: _,
    } = config;

    let is_420 = matches!(
        color_mode,
        ColorMode::YCbCr {
            subsampling: ChromaSubsampling::Quarter
        } | ColorMode::Ycck {
            subsampling: ChromaSubsampling::Quarter
        }
    ) && !layout.is_grayscale();
    let tables = resolve_quant_tables(TableResolveInputs {
        quality: *quality,
        table_config: quant_table_config,
        use_xyb: matches!(color_mode, ColorMode::Xyb { .. }),
        use_qybr: matches!(color_mode, ColorMode::QYbr { .. }),
        is_qybr_quarter: matches!(
            color_mode,
            ColorMode::QYbr {
                subsampling: super::encoder_types::QYbrSubsampling::ByQuarter
            }
        ),
        use_rgb: matches!(color_mode, ColorMode::Rgb | ColorMode::Cmyk),
        is_420,
        allow_16bit: *allow_16bit_quant_tables,
    });
    let mut hash = StateHasher(DefaultHasher::new());
    "zenjpeg resolved encoder".hash(&mut hash.0);
    quant_table_config
        .separate_chroma_tables()
        .hash(&mut hash.0);
    for table in [&tables.quant.0, &tables.quant.1, &tables.quant.2] {
        table.values.hash(&mut hash.0);
        table.precision.hash(&mut hash.0);
    }
    for bias in [
        &tables.zero_bias.0,
        &tables.zero_bias.1,
        &tables.zero_bias.2,
    ] {
        bias.mul.map(f32::to_bits).hash(&mut hash.0);
        bias.offset.map(f32::to_bits).hash(&mut hash.0);
    }

    // The native progressive builder selects optimized Huffman tables.
    let huffman = if scan_mode.is_progressive() {
        &HuffmanStrategy::Optimize
    } else {
        huffman
    };
    let fixed_quality_tier = match huffman {
        HuffmanStrategy::Fixed => Some(crate::huffman::builtin_tables::nearest_quality_tier(
            quality.to_internal(),
        )),
        _ => None,
    };
    fixed_quality_tier.hash(&mut hash.0);
    let restart = if scan_mode.is_progressive() && !force_restart_markers {
        0
    } else {
        *restart_mcu_rows
    };
    restart.hash(&mut hash.0);
    exact_restart_mcu_rows.hash(&mut hash.0);
    let aq_taper = if is_420 && *aq_enabled && *aq_mode == AqMode::Zen {
        (quality.to_distance() * 0.5).clamp(0.0, 1.0)
    } else {
        0.0
    };
    aq_taper.to_bits().hash(&mut hash.0);
    pre_blur.to_bits().hash(&mut hash.0);
    let trellis = trellis.as_ref().filter(|config| config.is_enabled());
    let trellis_rdo = trellis.map_or(TrellisRdoMode::Legacy, |_| *trellis_rdo);
    // These native types derive Debug over their complete contents. In
    // particular, custom Huffman tables include the symbols and code arrays.
    write!(
        hash,
        "{layout:?} {color_mode:?} {scan_mode:?} {huffman:?} {downsampling_method:?} \
         {edge_padding:?} {aq_enabled:?} {aq_mode:?} {deringing:?} {tiny_file_mode:?} \
         {qybr_icc_profile:?} {trellis:?} {trellis_rdo:?}"
    )
    .expect("hashing native JPEG settings");

    // Auto can change restart framing. None is the feature-independent default.
    #[cfg(feature = "parallel")]
    if let Some(parallel) = parallel {
        write!(hash, "parallel {parallel:?}").expect("hashing JPEG parallel mode");
    }

    #[cfg(feature = "__boundary-rd")]
    if !(trellis.is_some() && trellis_rdo == TrellisRdoMode::Legacy)
        && let Some(boundary) = config.resolve_boundary_rd()
    {
        write!(hash, "boundary {boundary:?}").expect("hashing JPEG boundary refinement");
    }

    // Prepared metadata affects both bytes and admission. Hash its payloads
    // directly to avoid formatting or cloning large APP segments and images.
    segments.is_some().hash(&mut hash.0);
    if let Some(segments) = segments {
        segments.segments().len().hash(&mut hash.0);
        for segment in segments.segments() {
            segment.marker.hash(&mut hash.0);
            segment.segment_type.hash(&mut hash.0);
            segment.data.hash(&mut hash.0);
        }
        segments.mpf_images().len().hash(&mut hash.0);
        for image in segments.mpf_images() {
            image.image_type.type_code().hash(&mut hash.0);
            image.data.hash(&mut hash.0);
        }
    }

    // APP15 records the original quality dial and table family, even when
    // two requests resolve to the same tables and coefficients.
    #[cfg(not(feature = "metadata"))]
    let _ = encode_record;
    #[cfg(feature = "metadata")]
    if *encode_record {
        discriminant(quality).hash(&mut hash.0);
        discriminant(quant_table_config).hash(&mut hash.0);
        match *quality {
            Quality::ApproxJpegli(q) | Quality::ApproxSsim2(q) | Quality::ApproxButteraugli(q) => {
                q.to_bits()
            }
            Quality::ApproxMozjpeg(q) => f32::from(q).to_bits(),
        }
        .hash(&mut hash.0);
        for entry in record_history {
            entry.quality.to_bits().hash(&mut hash.0);
            write!(hash, "{entry:?}").expect("hashing JPEG encode history");
        }
    }

    hash.0.finish()
}

#[cfg(test)]
mod fingerprint_tests {
    use super::*;
    use crate::encode::encoder_types::{OptimizationPreset, QuantTableConfig};
    use crate::encoder::{EncoderSegments, HuffmanTableSet};

    fn key(config: &EncoderConfig) -> u64 {
        resolved_fingerprint(config, PixelLayout::Rgb8Srgb)
    }

    #[test]
    fn settings_outside_quantization_tables_affect_identity() {
        let base = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::HybridProgressive);
        assert_eq!(key(&base), key(&base.clone().restart_mcu_rows(9)));
        assert_ne!(key(&base), key(&base.clone().force_restart_markers(true)));
        assert_ne!(
            key(&base),
            resolved_fingerprint(&base, PixelLayout::Gray8Srgb)
        );
        assert_ne!(
            key(&base),
            key(&base.clone().trellis(*base.get_trellis().unwrap()))
        );
        assert_ne!(key(&base), key(&base.clone().aq_mode(AqMode::Jpegli)));

        let baseline = base.force_baseline();
        let annex = HuffmanTableSet::annex_k().unwrap();
        let mut changed = annex.clone();
        changed.ac_luma.values.swap(1, 2);
        assert_ne!(
            key(&baseline.clone().huffman(annex)),
            key(&baseline.clone().huffman(changed))
        );

        let comment = EncoderSegments::new().add_comment("hello");
        let other = EncoderSegments::new().add_comment("world");
        assert_ne!(
            key(&baseline.clone().with_segments(comment.clone())),
            key(&baseline.clone().with_segments(other))
        );
        let with_aux = |code| {
            baseline.clone().with_segments(
                comment
                    .clone()
                    .add_mpf_image(vec![0xff, 0xd8, 0xff, 0xd9], code),
            )
        };
        assert_ne!(
            key(&with_aux(crate::container::types::MpImageType::Undefined)),
            key(&with_aux(crate::container::types::MpImageType::Disparity)),
        );

        let fixed = baseline
            .quant_table_config(QuantTableConfig::GlassaLowBpp)
            .huffman(false)
            .encode_record(false);
        assert_ne!(key(&fixed.clone().quality(30)), key(&fixed.quality(90)));
    }

    #[cfg(feature = "metadata")]
    #[test]
    fn encode_record_preserves_requested_dial_and_history() {
        use crate::detect::record::{
            ColorFront, DialScale, EncodeEntry, EncodeFlags, EncoderId, SubsamplingCode,
            TableSource,
        };

        let config = EncoderConfig::ycbcr(70, ChromaSubsampling::Quarter)
            .quant_table_config(QuantTableConfig::GlassaLowBpp)
            .aq_enabled(false);
        let higher = config.clone().quality(90);
        assert_ne!(key(&config), key(&higher));
        assert_eq!(
            key(&config.clone().encode_record(false)),
            key(&higher.encode_record(false))
        );
        let tapered = config.clone().encode_record(false).aq_enabled(true);
        assert_ne!(key(&tapered), key(&tapered.clone().quality(90)));
        let moz = config.clone().quality(Quality::ApproxMozjpeg(70));
        assert_ne!(key(&config), key(&moz));
        let history = [EncodeEntry {
            encoder: EncoderId::Zenjpeg,
            version: (0, 9, 0),
            quality_scale: DialScale::Jpegli,
            quality: 75.0,
            table_source: TableSource::Zen,
            color_front: ColorFront::YCbCr,
            subsampling: SubsamplingCode::Quarter,
            flags: EncodeFlags::default(),
            pre_blur: 0.0,
            dqt_crc32: 12345,
        }];
        assert_ne!(
            key(&config),
            key(&config.clone().record_history(history.to_vec()))
        );
    }

    #[cfg(feature = "__boundary-rd")]
    #[test]
    fn boundary_refinement_can_affect_an_empirical_pilot() {
        use crate::encode::encoder_config::{BoundaryRd, BoundaryRdConfig};
        let baseline = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let mode = BoundaryRd::On(BoundaryRdConfig::default());
        assert_ne!(key(&baseline), key(&baseline.clone().boundary_rd(mode)));
        let legacy = baseline.trellis(crate::encode::trellis::TrellisConfig::default());
        assert_eq!(key(&legacy), key(&legacy.clone().boundary_rd(mode)));
    }
}
