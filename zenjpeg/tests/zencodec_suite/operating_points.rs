//! The shared JPEG settings, discovery, planning and execution use the same native choices.
#![cfg(feature = "zencodec")]

use std::io::Cursor;

use zencodec::encode::{
    ConflictPolicy, CustomCodecParams, CustomParamsError, DecodeComplexity, DynEncoderConfig,
    Effort, EffortError, EncodeDeclaration, EncodeJob, EncodeParams, EncodeParamsError,
    EncoderConfig, Fidelity, OperatingPoint, OutputTiming, ParamsRejectionStage,
    ResolutionAdjustment, ResolutionAxis, RowEncoder, enumerate_dyn_operating_points_with,
    enumerate_operating_points_with, select_dyn_encode_params, select_encode_params,
};
use zencodec::estimate::{ComputeEnvironment, ImageCharacteristics};
use zencodec::{CodecSet, ImageFormat, ResourceLimits};
use zenjpeg::JpegEncoderConfig;
use zenjpeg::encoder::{
    ChromaSubsampling, ColorMode, JpegCustomParams, OptimizationPreset, ProgressiveScanMode,
    XybSubsampling,
};
use zenpixels::{PixelFormat, PixelView};

static RGB8: PixelFormat = PixelFormat::RGB8_SRGB;

fn image(width: u32, height: u32) -> ImageCharacteristics {
    ImageCharacteristics::new(width, height, PixelFormat::RGB8_SRGB)
}

fn resolve(config: &JpegEncoderConfig, params: &EncodeParams) -> OperatingPoint {
    config
        .try_resolve_operating_point_with(params, &image(65, 49))
        .unwrap()
}

fn fixture(width: u32, height: u32) -> Vec<u8> {
    let mut state = 1234567_u32;
    (0..width * height * 3)
        .map(|i| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 26) as u8 + (i / (width * 3 * 9) % 4) as u8 * 48
        })
        .collect()
}

fn encode(config: &JpegEncoderConfig, pixels: &PixelView<'_>) -> Vec<u8> {
    JpegEncoderConfig::encode(config, pixels.clone())
        .unwrap()
        .into_vec()
}

fn rows(config: JpegEncoderConfig, pixels: &PixelView<'_>) -> (OutputTiming, Vec<u8>) {
    let decl = EncodeDeclaration::new(pixels.width(), pixels.height(), pixels.format().clone());
    let job = config.job();
    let plan = job.plan_encode(&decl).unwrap();
    let mut encoder = job.row_encoder(&decl).unwrap();
    assert_eq!(&plan, encoder.plan());
    let mut out = Vec::new();
    encoder.take_output(&mut out);
    for start in (0..pixels.height()).step_by(17) {
        let len = 17.min(pixels.height() - start);
        encoder
            .push_rows(pixels.sub_rows(start, len).unwrap())
            .unwrap();
        encoder.take_output(&mut out);
    }
    out.extend(encoder.finish().unwrap().into_vec());
    (plan.timing, out)
}

fn header(jpeg: &[u8]) -> (u8, u8) {
    let mut i = 2;
    assert_eq!(&jpeg[..i], [0xff, 0xd8]);
    loop {
        let marker = jpeg[i + 1];
        assert_eq!(jpeg[i], 0xff);
        if matches!(marker, 0xc0..=0xc2) {
            // First component's sampling byte.
            return (marker, jpeg[i + 11]);
        }
        assert_ne!(marker, 0xda);
        let len = u16::from_be_bytes([jpeg[i + 2], jpeg[i + 3]]);
        i += usize::from(len) + 2;
    }
}

fn independent_decode(jpeg: &[u8], width: u32, height: u32) {
    let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(jpeg));
    assert_eq!(
        decoder.decode().unwrap().len(),
        (width * height * 3) as usize
    );
    let info = decoder.info().unwrap();
    assert_eq!(
        (u32::from(info.width), u32::from(info.height)),
        (width, height)
    );
}

#[test]
fn effort_stops_snap_clamp_and_reject_unsupported_work() {
    let config = JpegEncoderConfig::new();
    let support = config.supported_efforts();
    assert_eq!(support.native_range(), Some([0, 2]));
    assert_eq!(support.max_fixed(), Some(1.0));
    assert!(support.supports_adaptive());
    assert!(!support.supports_work_budget());
    for (native, stop) in support.steps().iter().enumerate() {
        let native = native as i32;
        assert_eq!(stop.native_effort(), Some(native));
        assert!(!stop.is_archival());
        let exact = resolve(&config, &EncodeParams::new().with_effort(stop.effort()));
        let integer = resolve(
            &config,
            &EncodeParams::new().with_effort(Effort::CodecSpecific(native)),
        );
        assert_eq!(exact.effective_native_effort(), Some(native));
        assert!(exact.is_exact());
        assert!(integer.is_exact());
        assert!(exact.collapses_with(&integer));
    }
    assert_eq!(support.steps().len(), 3);
    for effort in [
        Effort::Fixed(f32::NAN),
        Effort::Adaptive(f32::INFINITY),
        Effort::Fixed(-0.1),
    ] {
        assert!(matches!(
            config.clone().try_with_effort(effort),
            Err(EffortError::InvalidValue)
        ));
    }
    for effort in [
        Effort::ARCHIVAL,
        Effort::Work(zencodec::encode::WorkBudget::PerImage(100)),
        Effort::CodecSpecific(3),
    ] {
        assert!(matches!(
            config.clone().try_with_effort(effort),
            Err(EffortError::Unsupported)
        ));
    }
    let params = EncodeParams::new()
        .with_effort(Effort::ARCHIVAL)
        .with_conflict_policy(ConflictPolicy::SnapToSupported);
    let clamped = resolve(&config, &params);
    assert_eq!(clamped.effective_effort(), Some(Effort::MAX_PRACTICAL));
    assert!(matches!(
        clamped.adjustments(),
        [ResolutionAdjustment::Clamped {
            axis: ResolutionAxis::Effort,
            ..
        }]
    ));
    let snapped = resolve(
        &config,
        &EncodeParams::new().with_effort(Effort::Fixed(0.6)),
    );
    assert_eq!(snapped.effective_effort(), Some(Effort::BALANCED));
    assert!(matches!(
        snapped.adjustments(),
        [ResolutionAdjustment::Snapped {
            axis: ResolutionAxis::Effort,
            ..
        }]
    ));

    let dual = EncodeParams::new()
        .with_generic_effort(0)
        .with_effort(Effort::BALANCED);
    assert!(matches!(
        config.clone().try_with_params(&dual),
        Err(EncodeParamsError::Custom(CustomParamsError::Conflict {
            axis: ResolutionAxis::Effort,
            ..
        }))
    ));
    let point = resolve(
        &config,
        &dual.with_conflict_policy(ConflictPolicy::PreferCustom),
    );
    assert_eq!(point.requested_effort(), Some(Effort::BALANCED));
    assert_eq!(point.effective_native_effort(), Some(1));
    assert!(matches!(
        point.adjustments(),
        [ResolutionAdjustment::StandardOverridden {
            axis: ResolutionAxis::Effort,
            ..
        }]
    ));

    let native = JpegEncoderConfig::from_preset("hybrid_max", 85.0).unwrap();
    assert_eq!(native.supported_efforts().steps().len(), 1);
    let mut expert = config.clone();
    expert.inner_mut();
    assert!(expert.supported_efforts().steps().is_empty());
}

#[test]
fn adaptive_effort_matches_native_stops_and_row_execution() {
    let config = JpegEncoderConfig::new();
    let adaptive = config
        .clone()
        .try_with_effort(Effort::Adaptive(0.5))
        .unwrap();
    assert_eq!(adaptive.effort(), Some(Effort::Adaptive(0.5)));
    for (width, height, native) in [(65, 49, 2), (1000, 1000, 1)] {
        let point = adaptive
            .try_resolve_operating_point(&image(width, height))
            .unwrap();
        assert_eq!(point.effective_native_effort(), Some(native));
        assert!(!point.is_exact());
        let fixed = config
            .clone()
            .try_with_effort(Effort::CodecSpecific(native))
            .unwrap();
        let estimate = |config: &JpegEncoderConfig| {
            EncoderConfig::estimate_encode_resources(
                config,
                &image(width, height),
                &ComputeEnvironment::conservative(),
            )
        };
        assert_eq!(estimate(&adaptive), estimate(&fixed));
        let data = fixture(width, height);
        let pixels = PixelView::new(&data, width, height, (width * 3) as usize, &RGB8).unwrap();
        let jpeg = encode(&adaptive, &pixels);
        assert_eq!(jpeg, encode(&fixed, &pixels));
        assert_eq!(rows(adaptive.clone(), &pixels).1, jpeg);
        independent_decode(&jpeg, width, height);
    }
}

#[test]
fn decode_options_and_resolved_streams_match_jpeg_markers_and_row_timing() {
    let base = JpegEncoderConfig::new();
    let options = base.supported_decode_complexities();
    assert_eq!(options.len(), 3);
    assert!(options[2].matches(DecodeComplexity::Normal));
    assert!(options[2].matches(DecodeComplexity::Unconstrained));
    let baseline = base.clone().try_with_effort(Effort::FASTEST).unwrap();
    assert_eq!(baseline.supported_decode_complexities().len(), 2);
    assert!(baseline.supported_decode_complexities()[1].matches(DecodeComplexity::Normal));

    let data = fixture(65, 49);
    let pixels = PixelView::new(&data, 65, 49, 195, &RGB8).unwrap();
    let mut streams = Vec::new();
    for (tier, marker, streamed) in [
        (DecodeComplexity::Fastest, 0xc0, true),
        (DecodeComplexity::Fast, 0xc0, false),
        (DecodeComplexity::Normal, 0xc2, false),
        (DecodeComplexity::Unconstrained, 0xc2, false),
    ] {
        let config = base.clone().try_with_decode_complexity(tier).unwrap();
        assert_eq!(config.decode_complexity(), Some(tier));
        let encoded = encode(&config, &pixels);
        assert_eq!(header(&encoded), (marker, 0x22));
        let (timing, chunked) = rows(config, &pixels);
        assert_eq!(timing.streams(), streamed);
        assert_eq!(encoded, chunked);
        independent_decode(&encoded, 65, 49);
        streams.push(encoded);
    }
    assert_ne!(streams[0], streams[1]);
    assert_eq!(streams[2], streams[3]);
}

#[test]
fn all_conflict_policies_replay_the_selected_scan_and_custom_options() {
    let config = JpegEncoderConfig::new();
    let custom = JpegCustomParams::new()
        .with_scan_mode(ProgressiveScanMode::ProgressiveMozjpeg)
        .with_color_mode(ColorMode::YCbCr {
            subsampling: ChromaSubsampling::None,
        })
        .with_deringing(false)
        .with_trellis(false);
    let request = EncodeParams::new()
        .with_decode_complexity(DecodeComplexity::Fast)
        .with_custom(custom.clone());
    assert!(matches!(
        config.clone().try_with_params(&request),
        Err(EncodeParamsError::Custom(CustomParamsError::Conflict {
            axis: ResolutionAxis::DecodeComplexity,
            ..
        }))
    ));

    let data = fixture(65, 49);
    let pixels = PixelView::new(&data, 65, 49, 195, &RGB8).unwrap();
    for (policy, marker) in [
        (ConflictPolicy::PreferStandard, 0xc0),
        (ConflictPolicy::PreferCustom, 0xc2),
        (ConflictPolicy::SnapToSupported, 0xc0),
    ] {
        let params = request.clone().with_conflict_policy(policy);
        let point = resolve(&config, &params);
        let effective = point.resolved_custom_as::<JpegCustomParams>().unwrap();
        assert_eq!(effective.deringing(), Some(false));
        assert_eq!(effective.trellis(), Some(false));
        assert_eq!(
            effective.scan_mode().unwrap().is_progressive(),
            marker == 0xc2
        );
        assert_eq!(
            point.requested_decode_complexity(),
            Some(DecodeComplexity::Fast)
        );
        assert!(!point.is_exact());
        if policy == ConflictPolicy::PreferCustom {
            assert!(matches!(
                point.adjustments(),
                [ResolutionAdjustment::StandardOverridden { .. }]
            ));
        } else {
            assert!(matches!(
                point.adjustments(),
                [ResolutionAdjustment::CustomOverridden {
                    field: "scan_mode",
                    ..
                }]
            ));
        }
        let actual = config
            .dyn_job_with(&params)
            .unwrap()
            .encode(pixels.clone())
            .unwrap();
        let replay = point.apply_to_params(&params);
        let replayed = config
            .dyn_job_with(&replay)
            .unwrap()
            .encode(pixels.clone())
            .unwrap();
        assert!(resolve(&config, &replay).collapses_with(&point));
        assert_eq!(actual.data(), replayed.data());
        assert_eq!(header(actual.data()), (marker, 0x11));
        independent_decode(actual.data(), 65, 49);
        assert!(point.decode_cost().unwrap() > 1.0);
    }
}

#[derive(Debug, PartialEq)]
struct Foreign;

impl CustomCodecParams for Foreign {
    fn format(&self) -> ImageFormat {
        ImageFormat::Png
    }
    fn dyn_eq(&self, other: &dyn CustomCodecParams) -> bool {
        zencodec::encode::custom_params_eq(self, other)
    }
}

#[test]
fn foreign_custom_and_alpha_quality_follow_policy() {
    let config = JpegEncoderConfig::new();
    for policy in [ConflictPolicy::Strict, ConflictPolicy::PreferCustom] {
        let params = EncodeParams::new()
            .with_custom(Foreign)
            .with_conflict_policy(policy);
        assert!(matches!(
            config.clone().try_with_params(&params),
            Err(EncodeParamsError::Custom(
                CustomParamsError::ForeignType { .. }
            ))
        ));
    }
    for policy in [
        ConflictPolicy::PreferStandard,
        ConflictPolicy::SnapToSupported,
    ] {
        let params = EncodeParams::new()
            .with_custom(Foreign)
            .with_conflict_policy(policy);
        assert!(matches!(
            resolve(&config, &params).adjustments(),
            [ResolutionAdjustment::IgnoredForeignCustom { .. }]
        ));
    }
    let params = EncodeParams::new().with_alpha_quality(75.0);
    assert!(matches!(
        config.clone().try_with_params(&params),
        Err(EncodeParamsError::UnsupportedKnob {
            axis: ResolutionAxis::AlphaQuality,
            ..
        })
    ));
    let snap = params.with_conflict_policy(ConflictPolicy::SnapToSupported);
    assert!(matches!(
        resolve(&config, &snap).adjustments(),
        [ResolutionAdjustment::IgnoredUnsupported {
            axis: ResolutionAxis::AlphaQuality,
            ..
        }]
    ));
    let invalid = snap.with_alpha_quality(f32::NAN);
    assert!(matches!(
        config.clone().try_with_params(&invalid),
        Err(EncodeParamsError::InvalidValue {
            axis: ResolutionAxis::AlphaQuality,
            ..
        })
    ));
    let tiny = config
        .try_resolve_operating_point_with(
            &EncodeParams::new().with_prefer_streaming(true),
            &image(1, 1),
        )
        .unwrap();
    assert!(matches!(
        tiny.adjustments(),
        [ResolutionAdjustment::IgnoredUnsupported {
            axis: ResolutionAxis::Streaming,
            ..
        }]
    ));
}

#[test]
fn native_pins_compose_with_effort_and_baseline_constraints() {
    let base = JpegEncoderConfig::new();
    let xyb = JpegCustomParams::new()
        .with_color_mode(ColorMode::Xyb {
            subsampling: XybSubsampling::Full,
        })
        .with_scan_mode(ProgressiveScanMode::Baseline);
    let params = EncodeParams::new().with_custom(xyb.clone());
    let point = resolve(&base, &params);
    assert!(point.decode_cost().unwrap() > 1.0);
    assert_eq!(
        point.effective_decode_complexity(),
        DecodeComplexity::Normal
    );
    let pixels = fixture(65, 49);
    let pixels = PixelView::new(&pixels, 65, 49, 195, &RGB8).unwrap();
    let original = base
        .dyn_job_with(&params)
        .unwrap()
        .encode(pixels.clone())
        .unwrap();
    assert_eq!(header(original.data()), (0xc1, 0x11));
    independent_decode(original.data(), 65, 49);
    let fast = params.with_decode_complexity(DecodeComplexity::Fast);
    assert!(base.clone().try_with_params(&fast).is_err());
    let forced = fast.with_conflict_policy(ConflictPolicy::PreferStandard);
    let point = resolve(&base, &forced);
    assert_eq!(
        point
            .resolved_custom_as::<JpegCustomParams>()
            .unwrap()
            .color_mode(),
        Some(ColorMode::YCbCr {
            subsampling: ChromaSubsampling::None
        })
    );
    let jpeg = base.dyn_job_with(&forced).unwrap().encode(pixels).unwrap();
    assert_eq!(header(jpeg.data()), (0xc0, 0x11));
    independent_decode(jpeg.data(), 65, 49);

    let params = EncodeParams::new()
        .with_effort(Effort::FASTEST)
        .with_custom(JpegCustomParams::new().with_preset(OptimizationPreset::HybridMaxCompression));
    assert!(base.clone().try_with_params(&params).is_err());
    for (policy, native, trellis) in [
        (ConflictPolicy::PreferCustom, 2, true),
        (ConflictPolicy::PreferStandard, 0, false),
    ] {
        let params = params.clone().with_conflict_policy(policy);
        let point = resolve(&base, &params);
        assert_eq!(point.effective_native_effort(), Some(native));
        assert_eq!(
            point
                .resolved_custom_as::<JpegCustomParams>()
                .unwrap()
                .trellis(),
            Some(trellis)
        );
        assert!(point.collapses_with(&resolve(&base, &point.apply_to_params(&params))));
    }
}

#[test]
fn fingerprints_distinguish_effective_output_settings_and_collapse_aliases() {
    let config = JpegEncoderConfig::new();
    let normal = EncodeParams::new()
        .with_effort(Effort::BALANCED)
        .with_decode_complexity(DecodeComplexity::Normal);
    let point = resolve(&config, &normal);
    assert!(point.is_exact());
    assert_eq!(point.relative_file_size(), Some(1.0));
    assert!(
        point.collapses_with(&resolve(
            &config,
            &normal
                .clone()
                .with_decode_complexity(DecodeComplexity::Unconstrained)
        ))
    );
    let baseline = normal
        .clone()
        .with_decode_complexity(DecodeComplexity::Fast);
    assert_eq!(resolve(&config, &baseline).decode_cost(), Some(1.0));
    for distinct in [
        baseline,
        normal.clone().with_fidelity(Fidelity::codec_quality(82.0)),
        normal
            .clone()
            .with_custom(JpegCustomParams::new().with_deringing(false)),
        normal
            .clone()
            .with_custom(JpegCustomParams::new().with_trellis(false)),
        normal
            .clone()
            .with_custom(JpegCustomParams::new().with_color_mode(ColorMode::YCbCr {
                subsampling: ChromaSubsampling::None,
            })),
        normal.clone().with_custom(
            JpegCustomParams::new().with_scan_mode(ProgressiveScanMode::ProgressiveMozjpeg),
        ),
    ] {
        let other = resolve(&config, &distinct);
        assert!(other.resolved_fingerprint().is_some());
        assert!(!other.collapses_with(&point), "{distinct:?}");
    }
    let mut native = config.clone();
    let restart = native.inner().clone().force_baseline().restart_mcu_rows(19);
    *native.inner_mut() = restart.clone();
    let mut other = config;
    *other.inner_mut() = restart.restart_mcu_rows(20);
    assert!(
        !resolve(&native, &EncodeParams::new())
            .collapses_with(&resolve(&other, &EncodeParams::new()))
    );
}

#[test]
fn enumeration_selection_and_codec_set_match_the_concrete_encoder() {
    let config = JpegEncoderConfig::new();
    let erased: &dyn DynEncoderConfig = &config;
    let image = image(65, 49);
    let compute = ComputeEnvironment::conservative();
    let decl = EncodeDeclaration::new(65, 49, PixelFormat::RGB8_SRGB);
    let params = EncodeParams::new();
    let concrete =
        enumerate_operating_points_with(&config, &params, &image, &compute, None, Some(&decl))
            .unwrap();
    let dynamic =
        enumerate_dyn_operating_points_with(erased, &params, &image, &compute, None, Some(&decl))
            .unwrap();
    assert_eq!(concrete.len(), 8);
    assert_eq!(concrete.len(), dynamic.len());
    for (a, b) in concrete.iter().zip(&dynamic) {
        assert_eq!(a.collapsed_pairs(), b.collapsed_pairs());
        assert_eq!(a.operating_point(), b.operating_point());
        assert_eq!(a.estimate(), b.estimate());
        assert_eq!(a.plan().unwrap().unwrap(), b.plan().unwrap().unwrap());
    }
    let fast = EncodeParams::new().with_decode_complexity(DecodeComplexity::Fastest);
    let wants = [
        EncodeParams::new().with_fidelity(Fidelity::Lossless),
        EncodeParams::new().with_alpha_quality(51.0),
        fast.clone(),
    ];
    let a = select_encode_params(&config, &wants, &image, &compute, None, Some(&decl)).unwrap();
    let b = select_dyn_encode_params(erased, &wants, &image, &compute, None, Some(&decl)).unwrap();
    assert_eq!((a.index(), b.index()), (2, 2));
    assert_eq!(a.operating_point(), b.operating_point());
    assert_eq!(a.prior_rejections().len(), 2);
    assert_eq!(b.prior_rejections().len(), 2);
    for (i, (a, b)) in a
        .prior_rejections()
        .iter()
        .zip(b.prior_rejections())
        .enumerate()
    {
        assert_eq!((a.index, b.index), (i, i));
        assert_eq!(a.stage, ParamsRejectionStage::Apply);
        assert_eq!(a.stage, b.stage);
        assert_eq!(a.reason.to_string(), b.reason.to_string());
    }
    let data = fixture(65, 49);
    let pixels = PixelView::new(&data, 65, 49, 195, &RGB8).unwrap();
    let set = CodecSet::new().with_encoder(config.clone());
    let direct = encode(a.config(), &pixels);
    assert_eq!(
        set.encode_with_params(ImageFormat::Jpeg, &fast, pixels.clone())
            .unwrap()
            .data(),
        direct
    );
    assert_eq!(
        set.encode_job_from(b.configured().unwrap(), None)
            .unwrap()
            .encode(pixels.clone())
            .unwrap()
            .data(),
        direct
    );
    assert_eq!(
        set.encode_job_from(erased, Some(&b.operating_point().apply_to_params(&fast)))
            .unwrap()
            .encode(pixels)
            .unwrap()
            .data(),
        direct
    );
    assert_eq!(header(&direct), (0xc0, 0x22));
    independent_decode(&direct, 65, 49);

    let limits = ResourceLimits::none().with_max_memory(1);
    assert!(
        select_encode_params(
            &config,
            &[fast],
            &image,
            &compute,
            Some(&limits),
            Some(&decl)
        )
        .is_err()
    );
}

#[path = "operating_points/coverage.rs"]
mod coverage;
