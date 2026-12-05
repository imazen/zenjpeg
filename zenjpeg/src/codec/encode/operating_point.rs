//! Checked JPEG parameter composition and dimension-aware operating points.

use alloc::borrow::Cow;
use core::fmt::{self, Write as _};
use core::hash::{Hash as _, Hasher as _};
use std::hash::DefaultHasher;

use zencodec::encode::{
    ConflictPolicy, ConflictResolution, CustomCodecParams, CustomParamsError,
    DecodeComplexityOption, EncodeJob as _, EncoderConfig as _, Fidelity, ResolutionAdjustment,
    ResolutionAxis,
};

use super::*;
use crate::encode::encoder_types::{
    ColorMode, Effort as NativeEffort, HuffmanStrategy, OptimizationPreset, ProgressiveScanMode,
    XybSubsampling,
};
use crate::encode::trellis::{TrellisConfig, TrellisRdoMode};

const EFFORT_RANGE: [i32; 2] = [0, 2];
const EFFORT_STEPS: &[zencodec::encode::EffortStep] = &[
    zencodec::encode::EffortStep::new(Effort::FASTEST, "Zen baseline").with_native_effort(0),
    zencodec::encode::EffortStep::new(Effort::BALANCED, "Hybrid progressive").with_native_effort(1),
    zencodec::encode::EffortStep::new(Effort::MAX_PRACTICAL, "Hybrid maximum compression")
        .with_native_effort(2),
];

/// Optional JPEG settings for a shared encode request.
///
/// Unset fields inherit the template or the selected effort preset. A native
/// preset selects the quantization and optimization family, including hybrid
/// trellis. Individual flags override settings from that preset. The shared
/// conflict policy governs overlap with explicit standard constraints.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
#[must_use]
pub struct JpegCustomParams {
    preset: Option<OptimizationPreset>,
    scan_mode: Option<ProgressiveScanMode>,
    color_mode: Option<ColorMode>,
    optimize_huffman: Option<bool>,
    trellis: Option<bool>,
    deringing: Option<bool>,
    allow_16bit_quant_tables: Option<bool>,
}

impl JpegCustomParams {
    /// Create an empty patch.
    pub fn new() -> Self {
        Self::default()
    }
}

macro_rules! setting {
    ($field:ident, $setter:ident, $ty:ty, $doc:literal) => {
        impl JpegCustomParams {
            #[doc = $doc]
            pub fn $setter(mut self, value: $ty) -> Self {
                self.$field = Some(value);
                self
            }

            #[doc = $doc]
            pub const fn $field(&self) -> Option<$ty> {
                self.$field
            }
        }
    };
}

setting!(
    preset,
    with_preset,
    OptimizationPreset,
    "Native optimization preset, including hybrid and mozjpeg trellis modes."
);
setting!(
    scan_mode,
    with_scan_mode,
    ProgressiveScanMode,
    "Sequential, progressive, or scan-search mode."
);
setting!(
    color_mode,
    with_color_mode,
    ColorMode,
    "JPEG color mode and its chroma or XYB subsampling."
);
setting!(
    optimize_huffman,
    with_optimize_huffman,
    bool,
    "Choose optimized or fixed Huffman tables."
);
setting!(
    trellis,
    with_trellis,
    bool,
    "Enable trellis with preset or native defaults, or disable it."
);
setting!(
    deringing,
    with_deringing,
    bool,
    "Apply overshoot deringing."
);
setting!(
    allow_16bit_quant_tables,
    with_allow_16bit_quant_tables,
    bool,
    "Allow extended quantization tables."
);

impl CustomCodecParams for JpegCustomParams {
    fn format(&self) -> ImageFormat {
        ImageFormat::Jpeg
    }

    fn type_name(&self) -> &'static str {
        core::any::type_name::<Self>()
    }

    fn dyn_eq(&self, other: &dyn CustomCodecParams) -> bool {
        zencodec::encode::custom_params_eq(self, other)
    }
}

impl JpegCustomParams {
    fn merge(&mut self, patch: &Self) {
        self.preset = patch.preset.or(self.preset);
        self.scan_mode = patch.scan_mode.or(self.scan_mode);
        self.color_mode = patch.color_mode.or(self.color_mode);
        self.optimize_huffman = patch.optimize_huffman.or(self.optimize_huffman);
        self.trellis = patch.trellis.or(self.trellis);
        self.deringing = patch.deringing.or(self.deringing);
        self.allow_16bit_quant_tables = patch
            .allow_16bit_quant_tables
            .or(self.allow_16bit_quant_tables);
    }

    pub(super) fn apply(&self, mut config: EncoderConfig) -> EncoderConfig {
        if let Some(color) = self.color_mode {
            config = config.color_mode(color);
        }
        match self.trellis {
            Some(false) => {
                config.trellis = None;
                config.trellis_rdo = TrellisRdoMode::Legacy;
            }
            Some(true) if config.trellis.is_none() => {
                config = config.trellis(TrellisConfig::default());
            }
            _ => {}
        }
        if let Some(deringing) = self.deringing {
            config = config.deringing(deringing);
        }
        if let Some(extended) = self.allow_16bit_quant_tables {
            config = config.allow_16bit_quant_tables(extended);
        }
        config
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct Selection {
    pub(super) custom: JpegCustomParams,
    pub(super) effort: Option<Effort>,
    pub(super) requested_effort: Option<Effort>,
    pub(super) decode: Option<DecodeComplexity>,
    requested_decode: Option<DecodeComplexity>,
    requested_fidelity: Option<Fidelity>,
    adjustments: Vec<ResolutionAdjustment>,
}

pub(super) fn effort_preset(native: i32) -> OptimizationPreset {
    match native {
        0 => NativeEffort::Fast,
        2 => NativeEffort::Max,
        _ => NativeEffort::Balanced,
    }
    .to_preset()
}

pub(super) fn normalize_effort(native: i32) -> Effort {
    Effort::Fixed(Effort::normalize_from_range(native, EFFORT_RANGE))
}

fn effort_native(effort: Effort, image: Option<&ImageCharacteristics>) -> i32 {
    match effort {
        Effort::CodecSpecific(native) => native,
        Effort::Adaptive(base) => Effort::map_level_to_range(
            image.map_or(base, |img| Effort::adaptive_level_for_image(base, img)),
            EFFORT_RANGE,
        ),
        Effort::Fixed(level) => Effort::map_level_to_range(level, EFFORT_RANGE),
        _ => unreachable!("admitted JPEG effort"),
    }
}

pub(super) fn valid_geometry(image: &ImageCharacteristics) -> bool {
    let dim = 1..=u16::MAX.into();
    dim.contains(&image.width()) && dim.contains(&image.height()) && image.frame_count() == 1
}

fn force_complexity(mut config: EncoderConfig, tier: DecodeComplexity) -> EncoderConfig {
    if matches!(tier, DecodeComplexity::Fastest | DecodeComplexity::Fast) {
        config = config.force_baseline();
        if let ColorMode::Xyb { subsampling } = config.color_mode {
            config.color_mode = ColorMode::YCbCr {
                subsampling: match subsampling {
                    XybSubsampling::Full => ChromaSubsampling::None,
                    XybSubsampling::BQuarter => ChromaSubsampling::Quarter,
                },
            };
        }
        if tier == DecodeComplexity::Fastest && matches!(config.huffman, HuffmanStrategy::Optimize)
        {
            config = config.huffman(false);
        }
    }
    config
}

fn decode_tier(config: &EncoderConfig) -> DecodeComplexity {
    if config.scan_mode.is_progressive()
        || config.allow_16bit_quant_tables
        || matches!(config.color_mode, ColorMode::Xyb { .. })
    {
        DecodeComplexity::Normal
    } else if matches!(config.huffman, HuffmanStrategy::Optimize) {
        DecodeComplexity::Fast
    } else {
        DecodeComplexity::Fastest
    }
}

fn decode_cost(config: &EncoderConfig, gray_input: bool) -> f32 {
    // Structural estimate accounting for block density, repeated entropy
    // passes and color conversion.
    let cost = if gray_input {
        0.65
    } else {
        match config.color_mode {
            ColorMode::Grayscale => 0.65,
            ColorMode::YCbCr { subsampling } => match subsampling {
                ChromaSubsampling::Quarter => 1.0,
                ChromaSubsampling::HalfHorizontal | ChromaSubsampling::HalfVertical => 1.2,
                ChromaSubsampling::None => 1.5,
            },
            ColorMode::Rgb => 1.35,
            ColorMode::Xyb { subsampling } => match subsampling {
                XybSubsampling::BQuarter => 1.65,
                XybSubsampling::Full => 1.9,
            },
        }
    };
    cost * if config.scan_mode.is_progressive() {
        1.7
    } else {
        1.0
    }
}

fn relative_file_size(config: &EncoderConfig, native_effort: Option<i32>) -> Option<f32> {
    // Use the typical scan-mode and fixed-table overheads documented for
    // the encoder. There is no calibrated gain from trellis or scan search
    // that applies across content classes at an unchanged fidelity target.
    native_effort?;
    let scan = match config.scan_mode {
        ProgressiveScanMode::Baseline => 1.03,
        ProgressiveScanMode::Smallest | ProgressiveScanMode::SmallestSearch => return None,
        _ => 1.0,
    };
    let huffman = match config.huffman {
        HuffmanStrategy::Optimize => 1.0,
        HuffmanStrategy::Fixed => 1.025,
        HuffmanStrategy::FixedAnnexK => 1.08,
        HuffmanStrategy::Custom(_) => return None,
    };
    Some(scan * huffman)
}

/// Feed the complete native configuration into a hasher without allocating a
/// formatted copy, even for templates carrying large APP segments.
struct ConfigHasher(DefaultHasher);

impl fmt::Write for ConfigHasher {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.0.write(text.as_bytes());
        Ok(())
    }
}

fn fingerprint(mut config: EncoderConfig, layout: PixelLayout) -> u64 {
    // Native config fields derive Debug over their stored data. The explicit
    // Huffman flag only controls builder precedence, which is resolved here.
    config.explicit_huffman = false;
    let mut hash = ConfigHasher(DefaultHasher::new());
    "zenjpeg operating point".hash(&mut hash.0);
    // The presence of a native metadata source also affects job admission.
    let segments = config.segments.take();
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
    write!(hash, "{layout:?} {config:?}").expect("hashing native JPEG configuration");
    hash.0.finish()
}

impl JpegEncoderConfig {
    pub(super) fn native_effort(&self, image: Option<&ImageCharacteristics>) -> Option<i32> {
        if self.overrides.native_config {
            None
        } else if let Some(preset) = self.overrides.preset {
            (0..=2).find(|&native| effort_preset(native) == preset)
        } else {
            Some(self.selection.effort.map_or_else(
                || self.effort.clamp(0, 2),
                |effort| effort_native(effort, image),
            ))
        }
    }

    pub(super) fn uses_adaptive_effort(&self) -> bool {
        !self.overrides.native_config
            && self.overrides.preset.is_none()
            && matches!(self.selection.effort, Some(Effort::Adaptive(_)))
    }

    pub(super) fn effort_support(&self) -> EffortSupport {
        if self.overrides.native_config {
            return EffortSupport::unsupported();
        }
        if self.overrides.preset.is_some() {
            return self
                .native_effort(None)
                .map_or_else(EffortSupport::unsupported, |native| {
                    EffortSupport::from_static(&EFFORT_STEPS[native as usize..=native as usize])
                        .with_max_fixed(Some(Effort::normalize_from_range(native, EFFORT_RANGE)))
                });
        }
        EffortSupport::from_static(EFFORT_STEPS)
            .with_max_fixed(Some(1.0))
            .with_adaptive(true)
            .with_native_range(EFFORT_RANGE)
    }

    pub(super) fn apply_decode_constraint(&self, config: EncoderConfig) -> EncoderConfig {
        if let Some(tier) = self.selection.decode {
            force_complexity(config, tier)
        } else {
            config
        }
    }

    fn decode_conflicts(
        &self,
        config: &EncoderConfig,
        tier: DecodeComplexity,
    ) -> [Option<&'static str>; 4] {
        let pinned_preset = self.overrides.preset.is_some() || self.overrides.native_config;
        let custom = &self.selection.custom;
        [
            (config.scan_mode.is_progressive()
                && (pinned_preset
                    || custom.scan_mode.is_some()
                    || self.overrides.progressive.is_some()))
            .then_some("scan_mode"),
            matches!(config.color_mode, ColorMode::Xyb { .. }).then_some("color_mode"),
            (config.allow_16bit_quant_tables
                && (self.overrides.native_config || custom.allow_16bit_quant_tables.is_some()))
            .then_some("allow_16bit_quant_tables"),
            (tier == DecodeComplexity::Fastest
                && matches!(config.huffman, HuffmanStrategy::Optimize)
                && (pinned_preset
                    || custom.optimize_huffman.is_some()
                    || self.overrides.huffman.is_some()))
            .then_some("optimize_huffman"),
        ]
    }

    pub(super) fn decode_options(&self) -> Cow<'static, [DecodeComplexityOption]> {
        let effort = if self.uses_adaptive_effort() {
            Some(2)
        } else {
            self.native_effort(None)
        };
        let config = self.config_before_decode(effort);
        let normal = decode_tier(&config);
        let mut options: Vec<DecodeComplexityOption> = Vec::new();
        for (tier, label) in [
            (
                DecodeComplexity::Fastest,
                "Sequential with fixed Huffman tables",
            ),
            (DecodeComplexity::Fast, "Sequential baseline"),
        ] {
            if self
                .decode_conflicts(&config, tier)
                .into_iter()
                .any(|v| v.is_some())
            {
                continue;
            }
            let resolved = force_complexity(config.clone(), tier);
            if let Some(option) = options
                .iter_mut()
                .find(|option| option.tier() == decode_tier(&resolved))
            {
                *option = (*option).with_alias(tier);
            } else {
                options.push(
                    DecodeComplexityOption::new(tier, label)
                        .with_decode_cost(decode_cost(&resolved, false)),
                );
            }
        }
        if let Some(option) = options.iter_mut().find(|option| option.tier() == normal) {
            *option = (*option)
                .with_alias(DecodeComplexity::Normal)
                .with_alias(DecodeComplexity::Unconstrained);
        } else {
            options.push(
                DecodeComplexityOption::default_combined("Native JPEG scan mode")
                    .with_decode_cost(decode_cost(&config, false)),
            );
        }
        Cow::Owned(options)
    }

    pub(super) fn configure_params(
        mut self,
        params: &EncodeParams,
    ) -> Result<Self, EncodeParamsError> {
        use ResolutionAdjustment as Adjustment;
        use ResolutionAxis as Axis;
        let policy = params.conflict_policy();
        let (custom, ignored) = policy.extract_custom::<JpegCustomParams>(params)?;
        self.selection.adjustments.extend(ignored);
        if let Some(custom) = custom {
            self.selection.custom.merge(custom);
            if let Some(preset) = custom.preset {
                self.overrides.native_config = false;
                self.overrides.preset = Some(preset);
            }
        }

        if let Some(fidelity) = params.fidelity() {
            self.selection.requested_fidelity = Some(fidelity);
            // Replay a portable summary of native quality without changing
            // its underlying dial (for example, mozjpeg's quantizer).
            let native_quality =
                (self.resolved_target_fidelity() == Some(fidelity)).then_some(self.inner.quality);
            self = self.try_with_fidelity(fidelity)?;
            if let Some(quality) = native_quality {
                self.inner.quality = quality;
            }
        }

        let effort = params.effort();
        let legacy = params.generic_effort();
        if effort.is_some() || legacy.is_some() {
            self.selection
                .adjustments
                .retain(|a| a.axis() != Some(Axis::Effort));
        }
        if let Some(request) = effort {
            request.validate()?;
            if legacy.is_some() {
                let detail = "checked effort takes precedence over generic_effort";
                if policy == ConflictPolicy::Strict {
                    return Err(CustomParamsError::Conflict {
                        axis: Axis::Effort,
                        detail,
                    }
                    .into());
                }
                self.selection
                    .adjustments
                    .push(Adjustment::StandardOverridden {
                        axis: Axis::Effort,
                        detail,
                    });
            }
        }
        if let Some(request) = effort.or_else(|| legacy.map(Effort::CodecSpecific)) {
            self.configure_effort(request, effort.is_none(), policy)?;
        }

        if let Some(quality) = params.alpha_quality() {
            if !quality.is_finite() || !(0.0..=100.0).contains(&quality) {
                return Err(EncodeParamsError::InvalidValue {
                    axis: Axis::AlphaQuality,
                    detail: "alpha_quality must be finite and in 0.0..=100.0",
                });
            }
            let detail = "JPEG has no alpha channel";
            if policy == ConflictPolicy::Strict {
                return Err(EncodeParamsError::UnsupportedKnob {
                    axis: Axis::AlphaQuality,
                    detail,
                });
            }
            self.selection
                .adjustments
                .push(Adjustment::IgnoredUnsupported {
                    axis: Axis::AlphaQuality,
                    detail,
                });
        }
        if let Some(prefer) = params.prefer_streaming() {
            self.overrides.prefer_streaming = Some(prefer);
        }

        if let Some(tier) = params.decode_complexity().or(self.selection.decode) {
            if let Some(requested) = params.decode_complexity() {
                self.selection.requested_decode = Some(requested);
                self.selection
                    .adjustments
                    .retain(|a| a.axis() != Some(Axis::DecodeComplexity));
            }
            self.selection.decode = self.configure_decode(tier, policy)?;
        }

        if self.selection.custom.optimize_huffman == Some(false) {
            let cfg =
                self.apply_decode_constraint(self.config_before_decode(self.native_effort(None)));
            if cfg.scan_mode.is_progressive() {
                return Err(CustomParamsError::Conflict {
                    axis: Axis::Custom,
                    detail: "progressive JPEG requires optimized Huffman tables",
                }
                .into());
            }
        }
        Ok(self)
    }

    fn configure_effort(
        &mut self,
        request: Effort,
        legacy: bool,
        policy: ConflictPolicy,
    ) -> Result<(), EncodeParamsError> {
        use ResolutionAdjustment as Adjustment;
        use ResolutionAxis::Effort as Axis;
        self.selection.requested_effort = Some(request);
        let effort = match request {
            Effort::Fixed(value) | Effort::Adaptive(value) if value <= 1.0 => request,
            Effort::Fixed(_) | Effort::Adaptive(_) if policy == ConflictPolicy::SnapToSupported => {
                self.selection.adjustments.push(Adjustment::Clamped {
                    axis: Axis,
                    detail: "JPEG effort is capped at 1.0",
                });
                match request {
                    Effort::Adaptive(_) => Effort::Adaptive(1.0),
                    _ => Effort::MAX_PRACTICAL,
                }
            }
            Effort::CodecSpecific(native) if (0..=2).contains(&native) => request,
            Effort::CodecSpecific(native)
                if legacy || policy == ConflictPolicy::SnapToSupported =>
            {
                self.selection.adjustments.push(Adjustment::Clamped {
                    axis: Axis,
                    detail: "native JPEG effort is capped to 0..=2",
                });
                Effort::CodecSpecific(native.clamp(0, 2))
            }
            _ => return Err(EffortError::Unsupported.into()),
        };
        let matches_preset = !matches!(effort, Effort::Adaptive(_))
            && self.overrides.preset == Some(effort_preset(effort_native(effort, None)));
        if self.overrides.native_config || (self.overrides.preset.is_some() && !matches_preset) {
            let (side, adjustment) = policy.resolve_conflict(
                Axis,
                "preset",
                "native optimization settings already select an effort",
            )?;
            self.selection.adjustments.push(adjustment);
            if side == ConflictResolution::UseCustom {
                self.selection.effort = None;
                return Ok(());
            }
            self.overrides.native_config = false;
        }
        if !matches_preset {
            self.overrides.preset = None;
            self.selection.custom.preset = None;
        }
        if legacy {
            self.effort = if let Effort::CodecSpecific(native) = request {
                native
            } else {
                unreachable!()
            };
            self.selection.effort = None;
        } else {
            self.selection.effort = Some(effort);
        }
        Ok(())
    }

    fn configure_decode(
        &mut self,
        tier: DecodeComplexity,
        policy: ConflictPolicy,
    ) -> Result<Option<DecodeComplexity>, EncodeParamsError> {
        let config = self.config_before_decode(self.native_effort(None));
        let tier = match tier {
            DecodeComplexity::Fastest
            | DecodeComplexity::Fast
            | DecodeComplexity::Normal
            | DecodeComplexity::Unconstrained => tier,
            _ if policy == ConflictPolicy::SnapToSupported => {
                let options = self.decode_options();
                let Some(option) = tier.snap_to_supported(&options) else {
                    return Err(DecodeComplexityError::Unsupported.into());
                };
                self.selection
                    .adjustments
                    .push(ResolutionAdjustment::Snapped {
                        axis: ResolutionAxis::DecodeComplexity,
                        detail: "closest supported JPEG decode tier",
                    });
                option.tier()
            }
            _ => return Err(DecodeComplexityError::Unsupported.into()),
        };
        if matches!(tier, DecodeComplexity::Fast | DecodeComplexity::Fastest) {
            for field in self.decode_conflicts(&config, tier).into_iter().flatten() {
                let (side, adjustment) = policy.resolve_conflict(
                    ResolutionAxis::DecodeComplexity,
                    field,
                    "the native setting conflicts with the requested baseline decode tier",
                )?;
                self.selection.adjustments.push(adjustment);
                if side == ConflictResolution::UseCustom {
                    return Ok(None);
                }
            }
        }
        Ok(Some(tier))
    }

    pub(super) fn resolve_point(
        &self,
        image: &ImageCharacteristics,
    ) -> Result<OperatingPoint, EncodeParamsError> {
        if !valid_geometry(image) {
            return Err(EncodeParamsError::InvalidValue {
                axis: ResolutionAxis::Custom,
                detail: "JPEG requires one still image with dimensions in 1..=65535",
            });
        }
        let native = self.native_effort(Some(image));
        let mut encoder = self
            .clone()
            .job()
            .encoder()
            .map_err(|error| EncodeParamsError::Codec(Box::new(error)))?;
        encoder.resolve_dimensions(image.width(), image.height(), image.pixel_format());
        let layout = encoder
            .pixel_layout(image.pixel_format())
            .map_err(|error| EncodeParamsError::Codec(Box::new(error)))?;
        let config = &encoder.effective_config;
        let lag = crate::encode::byte_encoders::BytesEncoder::plan_output(
            config,
            image.width(),
            image.height(),
            layout,
            None,
        )
        .map_err(|error| EncodeParamsError::Codec(Box::new(error)))?;
        let custom = JpegCustomParams {
            preset: self.overrides.preset,
            scan_mode: Some(config.scan_mode),
            color_mode: Some(config.color_mode),
            optimize_huffman: match config.huffman {
                HuffmanStrategy::Optimize => Some(true),
                HuffmanStrategy::Fixed => Some(false),
                _ => None,
            },
            trellis: Some(config.trellis.is_some()),
            deringing: Some(config.deringing),
            allow_16bit_quant_tables: Some(config.allow_16bit_quant_tables),
        };
        let gray = image.pixel_format().layout().order() == zenpixels::ChannelOrder::Gray;
        let mut point = OperatingPoint::new(decode_tier(config))
            .with_decode_cost(decode_cost(config, gray))
            .with_resolved_custom(custom)
            .with_adjustments(self.selection.adjustments.clone());
        if let Some(size) = relative_file_size(config, native) {
            point = point.with_relative_file_size(size);
        }
        if let Some(request) = self.selection.requested_fidelity {
            point = point.with_requested_fidelity(request);
        }
        if let Some(effective) = self.resolved_target_fidelity() {
            point = point.with_effective_fidelity(effective);
        }
        if let Some(request) = self.selection.requested_effort {
            point = point.with_requested_effort(request);
        }
        if let Some(native) = native {
            let effective = normalize_effort(native);
            point = point
                .with_effective_effort(effective)
                .with_effective_native_effort(native);
            if matches!(
                self.selection.effort,
                Some(Effort::Fixed(_) | Effort::Adaptive(_))
            ) && self.selection.effort != Some(effective)
            {
                point = point.with_adjustment(ResolutionAdjustment::Snapped {
                    axis: ResolutionAxis::Effort,
                    detail: "resolved to a discrete JPEG effort stop",
                });
            }
        }
        if let Some(request) = self.selection.requested_decode {
            point = point.with_requested_decode_complexity(request);
        }

        if self.overrides.prefer_streaming == Some(true)
            && !encoder.timing(lag, image.height()).streams()
        {
            point = point.with_adjustment(ResolutionAdjustment::IgnoredUnsupported {
                axis: ResolutionAxis::Streaming,
                detail: "the selected JPEG configuration holds output until finish",
            });
        }
        Ok(point.with_resolved_fingerprint(fingerprint(encoder.effective_config, layout)))
    }
}
