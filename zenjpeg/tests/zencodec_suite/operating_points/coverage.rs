use super::*;
use zencodec::estimate::ResourceEstimate;
use zenjpeg::encoder::{EncoderConfig as Native, HuffmanStrategy, Quality};

#[test]
fn geometry_and_format_errors_surface_during_preflight() {
    let config = JpegEncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let compute = ComputeEnvironment::conservative();
    for invalid in [
        image(0, 49),
        image(65, 0),
        image(65536, 49),
        image(65, 65536),
        image(65, 49).with_frame_count(2),
    ] {
        assert!(matches!(
            config.try_resolve_operating_point(&invalid),
            Err(EncodeParamsError::InvalidValue { .. })
        ));
        assert_eq!(
            EncoderConfig::estimate_encode_resources(&config, &invalid, &compute),
            ResourceEstimate::unknown(),
        );
    }

    let narrow = PixelFormat::RGB8_SRGB
        .with_range(zenpixels::SignalRange::Narrow)
        .unwrap();
    assert!(matches!(
        config.try_resolve_operating_point(&ImageCharacteristics::new(65, 49, narrow)),
        Err(EncodeParamsError::Codec(_))
    ));
    let native_rgb = config
        .clone()
        .try_with_params(
            &EncodeParams::new()
                .with_custom(JpegCustomParams::new().with_color_mode(ColorMode::Rgb)),
        )
        .unwrap();
    assert!(matches!(
        native_rgb.try_resolve_operating_point(&ImageCharacteristics::new(
            65,
            49,
            PixelFormat::GRAY8_SRGB
        )),
        Err(EncodeParamsError::Codec(_))
    ));
}

#[test]
fn effort_getters_and_policy_remain_consistent_on_pinned_templates() {
    let config = JpegEncoderConfig::new();
    assert_eq!(config.effort(), Some(Effort::BALANCED));
    let fixed = config.clone().try_with_effort(Effort::FASTEST).unwrap();
    assert_eq!(fixed.generic_effort(), Some(0));
    let adaptive = config
        .clone()
        .try_with_effort(Effort::Adaptive(0.5))
        .unwrap();
    assert_eq!(adaptive.generic_effort(), None);
    assert!(
        adaptive
            .supported_decode_complexities()
            .iter()
            .any(|opt| opt.matches(DecodeComplexity::Normal))
    );

    let pinned = JpegEncoderConfig::from_preset("mozjpeg_progressive", 85.0).unwrap();
    assert!(pinned.supported_efforts().steps().is_empty());
    assert!(matches!(
        pinned.clone().try_with_effort(Effort::BALANCED),
        Err(EffortError::Unsupported)
    ));
    assert!(
        pinned
            .try_with_decode_complexity(DecodeComplexity::Fast)
            .is_err()
    );

    let mut expert = config.clone();
    *expert.inner_mut() = Native::grayscale(Quality::ApproxMozjpeg(80));
    assert_eq!(expert.effort(), None);
    let target = expert.resolved_target_fidelity().unwrap();
    let fidelity = resolve(&expert, &EncodeParams::new().with_fidelity(target));
    assert_eq!(fidelity.requested_fidelity(), Some(target));
    assert_eq!(fidelity.relative_file_size(), None);
    let params = EncodeParams::new().with_effort(Effort::BALANCED);
    let preferred = resolve(
        &expert,
        &params
            .clone()
            .with_conflict_policy(ConflictPolicy::PreferCustom),
    );
    assert_eq!(preferred.effective_effort(), None);
    let standard = resolve(
        &expert,
        &params.with_conflict_policy(ConflictPolicy::PreferStandard),
    );
    assert_eq!(standard.effective_effort(), Some(Effort::BALANCED));

    let snap = EncodeParams::new().with_conflict_policy(ConflictPolicy::SnapToSupported);
    let legacy = config
        .clone()
        .try_with_params(&EncodeParams::new().with_generic_effort(99))
        .unwrap();
    assert_eq!(legacy.generic_effort(), Some(99));
    assert_eq!(legacy.effort(), Some(Effort::MAX_PRACTICAL));
    for effort in [Effort::CodecSpecific(-1), Effort::Adaptive(1.4)] {
        let point = resolve(&config, &snap.clone().with_effort(effort));
        assert!(matches!(
            point.adjustments().first(),
            Some(ResolutionAdjustment::Clamped { .. })
        ));
    }
    let clamped = config
        .clone()
        .try_with_params(&snap.clone().with_effort(Effort::CodecSpecific(-1)))
        .unwrap();
    let balanced = clamped.try_with_effort(Effort::BALANCED).unwrap();
    assert!(resolve(&balanced, &EncodeParams::new()).is_exact());
    assert!(
        config
            .try_with_params(&snap.with_alpha_quality(101.0))
            .is_err()
    );
}

#[test]
fn pinned_decode_settings_and_native_metadata_are_checked() {
    let mut native = JpegEncoderConfig::new();
    *native.inner_mut() = Native::grayscale(85)
        .force_baseline()
        .allow_16bit_quant_tables(true)
        .with_segments(zenjpeg::encoder::EncoderSegments::new().add_comment("native segment"));
    assert!(
        native
            .clone()
            .try_with_decode_complexity(DecodeComplexity::Fast)
            .is_err()
    );
    let supported = native.supported_decode_complexities();
    assert_eq!(supported.len(), 1);
    assert!(supported[0].matches(DecodeComplexity::Normal));
    let error = native
        .job()
        .try_set_metadata_policy(
            zencodec::Metadata::none(),
            zencodec::MetadataPolicy::PreserveExact,
        )
        .unwrap_err();
    assert!(
        error
            .downcast_ref::<zencodec::UnsupportedOperation>()
            .is_some()
    );

    let optimized = JpegEncoderConfig::from_preset("zen_baseline", 85.0).unwrap();
    assert!(
        optimized
            .try_with_decode_complexity(DecodeComplexity::Fastest)
            .is_err()
    );
    let optimized = JpegCustomParams::new()
        .with_scan_mode(ProgressiveScanMode::Baseline)
        .with_optimize_huffman(true);
    let params = EncodeParams::new()
        .with_custom(optimized)
        .with_decode_complexity(DecodeComplexity::Fastest);
    assert!(JpegEncoderConfig::new().try_with_params(&params).is_err());

    let progressive = JpegEncoderConfig::new().with_progressive(true);
    let stream = resolve(
        &progressive,
        &EncodeParams::new().with_prefer_streaming(true),
    );
    assert!(!stream.is_exact());
    let constrained = progressive
        .try_with_params(
            &EncodeParams::new()
                .with_conflict_policy(ConflictPolicy::PreferStandard)
                .with_decode_complexity(DecodeComplexity::Fast),
        )
        .unwrap();
    let reset = constrained
        .try_with_decode_complexity(DecodeComplexity::Normal)
        .unwrap();
    assert!(resolve(&reset, &EncodeParams::new()).is_exact());
}

#[test]
fn custom_builders_and_fixed_huffman_keep_scan_constraints() {
    let config = JpegEncoderConfig::new();
    let fixed = JpegCustomParams::new()
        .with_optimize_huffman(false)
        .with_trellis(true)
        .with_allow_16bit_quant_tables(false);
    assert_eq!(fixed.format(), ImageFormat::Jpeg);
    assert_eq!(fixed.type_name(), std::any::type_name::<JpegCustomParams>());
    assert!(fixed.dyn_eq(&fixed.clone()));
    let params = EncodeParams::new()
        .with_effort(Effort::FASTEST)
        .with_custom(fixed.clone());
    let point = resolve(&config, &params);
    let applied = point.resolved_custom_as::<JpegCustomParams>().unwrap();
    assert_eq!(applied.scan_mode(), Some(ProgressiveScanMode::Baseline));
    assert_eq!(applied.trellis(), Some(true));
    assert_eq!(applied.optimize_huffman(), Some(false));
    assert_eq!(applied.allow_16bit_quant_tables(), Some(false));
    let bound = config.clone().try_with_params(&params).unwrap();
    let choices = bound.supported_decode_complexities();
    assert_eq!(choices.len(), 1);
    assert!(choices[0].matches(DecodeComplexity::Fast));
    let constrained = bound
        .try_with_decode_complexity(DecodeComplexity::Fastest)
        .unwrap();
    let again = constrained.try_with_params(&EncodeParams::new()).unwrap();
    assert_eq!(again.decode_complexity(), Some(DecodeComplexity::Fastest));

    let explicit = fixed
        .clone()
        .with_scan_mode(ProgressiveScanMode::Progressive);
    let pinned = fixed
        .clone()
        .with_preset(OptimizationPreset::HybridProgressive);
    for patch in [explicit, pinned] {
        assert!(matches!(
            config
                .clone()
                .try_with_params(&EncodeParams::new().with_custom(patch)),
            Err(EncodeParamsError::Custom(CustomParamsError::Conflict {
                axis: ResolutionAxis::Custom,
                ..
            }))
        ));
    }
    let mut native = config.clone();
    *native.inner_mut() = Native::grayscale(85).force_baseline();
    assert!(
        native
            .try_with_params(&EncodeParams::new().with_custom(fixed))
            .is_ok()
    );

    let pin = JpegCustomParams::new().with_preset(OptimizationPreset::HybridProgressive);
    let point = resolve(
        &config,
        &EncodeParams::new()
            .with_effort(Effort::BALANCED)
            .with_custom(pin),
    );
    assert_eq!(
        point
            .resolved_custom_as::<JpegCustomParams>()
            .unwrap()
            .preset(),
        Some(OptimizationPreset::HybridProgressive)
    );
}

#[test]
fn decode_cost_covers_chroma_layouts_and_huffman_strategies() {
    let qualified = [
        (ColorMode::Grayscale, 0.65),
        (
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::HalfHorizontal,
            },
            1.2,
        ),
        (
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::HalfVertical,
            },
            1.2,
        ),
        (ColorMode::Rgb, 1.35),
        (
            ColorMode::Xyb {
                subsampling: XybSubsampling::BQuarter,
            },
            1.65,
        ),
    ];
    let config = JpegEncoderConfig::new().with_progressive(false);
    for (color, cost) in qualified {
        let custom = JpegCustomParams::new().with_color_mode(color);
        let params = EncodeParams::new().with_custom(custom.clone());
        assert_eq!(resolve(&config, &params).decode_cost(), Some(cost));
        let fast = params
            .with_decode_complexity(DecodeComplexity::Fast)
            .with_conflict_policy(ConflictPolicy::PreferStandard);
        assert!(resolve(&config, &fast).decode_cost().unwrap() <= cost);
    }
    assert_eq!(
        config
            .try_resolve_operating_point(&ImageCharacteristics::new(
                65,
                49,
                PixelFormat::GRAY8_SRGB
            ))
            .unwrap()
            .decode_cost(),
        Some(0.65)
    );

    let extended = EncodeParams::new()
        .with_custom(JpegCustomParams::new().with_allow_16bit_quant_tables(true));
    assert_eq!(
        resolve(&config, &extended).effective_decode_complexity(),
        DecodeComplexity::Normal
    );
    assert!(
        config
            .clone()
            .try_with_params(&extended.with_decode_complexity(DecodeComplexity::Fast))
            .is_err()
    );
    let explicit_progressive = JpegEncoderConfig::new().with_progressive(true);
    assert!(
        explicit_progressive
            .try_with_decode_complexity(DecodeComplexity::Fast)
            .is_err()
    );
    let optimize = config.clone().with_huffman(true);
    assert!(
        optimize
            .try_with_decode_complexity(DecodeComplexity::Fastest)
            .is_err()
    );

    for strategy in [
        HuffmanStrategy::FixedAnnexK,
        zenjpeg::encoder::HuffmanTableSet::annex_k().unwrap().into(),
    ] {
        let pin = config.clone().with_huffman(strategy);
        let point = resolve(
            &pin,
            &EncodeParams::new().with_decode_complexity(DecodeComplexity::Fastest),
        );
        assert_eq!(
            point
                .resolved_custom_as::<JpegCustomParams>()
                .unwrap()
                .optimize_huffman(),
            None
        );
    }
    let smallest = JpegCustomParams::new().with_scan_mode(ProgressiveScanMode::Smallest);
    assert_eq!(
        resolve(&config, &EncodeParams::new().with_custom(smallest)).relative_file_size(),
        None
    );

    let stream = resolve(&config, &EncodeParams::new().with_prefer_streaming(true));
    assert!(stream.is_exact());
    let _ = config
        .job()
        .with_limits(ResourceLimits::none().with_threading(zencodec::ThreadingPolicy::Sequential))
        .plan_encode(&EncodeDeclaration::new(65, 49, PixelFormat::RGB8_SRGB))
        .unwrap();
}

#[cfg(feature = "__expert")]
#[test]
fn native_sweep_and_operating_point_agree_across_standard_axes() {
    use zenjpeg::encode::internal_params::InternalParams;
    use zenjpeg::encode::sweep::fingerprint;
    let base = JpegEncoderConfig::new();
    let mut override_blur = InternalParams::default();
    override_blur.pre_blur = Some(0.4);
    for (effort, preset) in [
        (Effort::FASTEST, OptimizationPreset::ZenBaseline),
        (Effort::BALANCED, OptimizationPreset::HybridProgressive),
        (
            Effort::MAX_PRACTICAL,
            OptimizationPreset::HybridMaxCompression,
        ),
    ] {
        for tier in [
            DecodeComplexity::Fastest,
            DecodeComplexity::Fast,
            DecodeComplexity::Normal,
            DecodeComplexity::Unconstrained,
        ] {
            for quality in [35.0, 75.0, 95.0] {
                for (subsampling, deringing) in [
                    (ChromaSubsampling::Quarter, true),
                    (ChromaSubsampling::None, false),
                ] {
                    let custom = JpegCustomParams::new()
                        .with_color_mode(ColorMode::YCbCr { subsampling })
                        .with_deringing(deringing);
                    let params = EncodeParams::new()
                        .with_effort(effort)
                        .with_decode_complexity(tier)
                        .with_fidelity(Fidelity::codec_quality(quality))
                        .with_custom(custom);
                    let point = resolve(&base, &params);
                    let mut native = Native::ycbcr(quality, subsampling)
                        .optimization(preset)
                        .deringing(deringing);
                    if matches!(tier, DecodeComplexity::Fast | DecodeComplexity::Fastest) {
                        native = native.force_baseline();
                    }
                    if tier == DecodeComplexity::Fastest {
                        native = native.huffman(false);
                    }
                    #[cfg(feature = "parallel")]
                    let native = native.parallel(zenjpeg::encoder::ParallelEncoding::Auto);
                    assert_eq!(
                        point.resolved_fingerprint(),
                        Some(fingerprint(&native)),
                        "{params:?}"
                    );
                    assert_eq!(
                        point.resolved_fingerprint(),
                        Some(fingerprint(
                            &native
                                .clone()
                                .with_internal_params(InternalParams::default())
                        ))
                    );
                    let overridden = native.with_internal_params(override_blur.clone());
                    assert_ne!(point.resolved_fingerprint(), Some(fingerprint(&overridden)));
                }
            }
        }
    }
}
