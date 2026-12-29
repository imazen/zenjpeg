//! zencodec encode-side impls: `JpegEncoderConfig` / `JpegEncodeJob` / `JpegEncoder`.

use alloc::sync::Arc;
use alloc::vec::Vec;

use whereat::At;
use zencodec::encode::{
    DecodeComplexity, DecodeComplexityError, Effort, EffortError, EffortSupport,
    EncodeCapabilities, EncodeOutput, EncodeParams, EncodeParamsError, OperatingPoint,
};
use zencodec::estimate::ImageCharacteristics;
use zencodec::{CodecError, ImageFormat, Metadata, ResourceLimits, UnsupportedOperation};
use zenpixels::{Cicp, ColorSpace, IccColorSpace, PixelFormat, PixelView, Primaries, Transfer};

use crate::encode::encoder_config::EncoderConfig;
use crate::encode::encoder_types::{ChromaSubsampling, PixelLayout, Quality};
use crate::encode::exif::Exif;
use crate::error::{Error, ErrorKind};

mod operating_point;
pub use operating_point::JpegCustomParams;
use operating_point::Selection;

// ============================================================================
// Encode side: EncoderConfig → EncodeJob → Encoder
// ============================================================================

/// JPEG encode capabilities.
static JPEG_ENCODE_CAPS: EncodeCapabilities = EncodeCapabilities::new()
    .with_icc(true)
    .with_exif(true)
    .with_xmp(true)
    // JPEG has no CICP carrier: color is signaled only via an embedded APP2
    // ICC profile. Declare this explicitly so `resolve_color_emit` knows a
    // CICP-only source must synthesize an ICC rather than emit CICP. The two
    // carrier flags (`cicp_is_valid_carrier` / `cicp_safe_sole_carrier`) stay
    // at their `false` defaults for the same reason.
    .with_cicp(false)
    .with_stop(true)
    .with_lossy(true)
    .with_push_rows(true)
    .with_streaming_output(true) // fixed-table sequential configurations; see `row_encoder`
    .with_native_gray(true)
    .with_native_16bit(true)
    .with_native_f32(true)
    .with_enforces_max_pixels(true)
    .with_enforces_max_memory(true)
    .with_quality_range(0.0, 100.0)
    .with_effort_range(0, 2)
    .with_threads_supported_range(1, if cfg!(feature = "parallel") { 32 } else { 1 });

/// JPEG encoder configuration implementing [`zencodec::encode::EncoderConfig`].
///
/// Wraps [`EncoderConfig`] with the zencodec trait interface.
/// Defaults to YCbCr 4:2:0 at quality 85.
#[derive(Clone, Debug)]
#[must_use]
pub struct JpegEncoderConfig {
    inner: EncoderConfig,
    quality: f32,
    effort: i32,
    selection: Selection,
    /// Settings the caller made explicitly. They are applied after the
    /// effort preset (see `effective_config`), so the preset cannot undo them.
    overrides: Overrides,
}

/// Explicit settings that outrank the effort preset.
#[derive(Clone, Debug, Default)]
struct Overrides {
    /// A caller supplied native settings through `inner_mut`.
    native_config: bool,
    /// From `from_preset`: replaces the effort-derived preset.
    preset: Option<crate::encode::encoder_types::OptimizationPreset>,
    /// From `with_progressive`.
    progressive: Option<crate::encode::encoder_types::ProgressiveScanMode>,
    /// From `with_huffman`.
    huffman: Option<crate::encode::encoder_types::HuffmanStrategy>,
    /// From `EncoderConfig::with_prefer_streaming`: fixed tables and a
    /// sequential scan unless chosen explicitly above.
    prefer_streaming: Option<bool>,
}

impl JpegEncoderConfig {
    /// Create a default YCbCr 4:2:0 config at quality 85.
    pub fn new() -> Self {
        Self {
            inner: EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
            quality: 85.0,
            effort: 1,
            selection: Selection::default(),
            overrides: Overrides::default(),
        }
    }

    /// Create a YCbCr config with quality and subsampling.
    pub fn ycbcr(quality: f32, subsampling: ChromaSubsampling) -> Self {
        Self {
            inner: EncoderConfig::ycbcr(quality, subsampling),
            quality,
            effort: 1,
            selection: Selection::default(),
            overrides: Overrides::default(),
        }
    }

    /// Create a grayscale config with quality.
    pub fn grayscale(quality: f32) -> Self {
        Self {
            inner: EncoderConfig::grayscale(quality),
            quality,
            effort: 1,
            selection: Selection::default(),
            overrides: Overrides::default(),
        }
    }

    /// Create a 4-component CMYK passthrough config (Adobe `APP14` transform `0`).
    ///
    /// Accepts `zenpixels::SampleLayout::CMYK8_INVERTED` with
    /// `ColorSpace::Cmyk { inverted: true, alpha: AlphaMode::None, .. }` and
    /// refuses RGB, grayscale, and non-inverted CMYK inputs.
    pub fn cmyk(quality: f32) -> Self {
        Self {
            inner: EncoderConfig::cmyk(quality),
            quality,
            effort: 1,
            selection: Selection::default(),
            overrides: Overrides::default(),
        }
    }

    /// Create a 4-component YCCK config (Adobe `APP14` transform `2`).
    ///
    /// Accepts `zenpixels::SampleLayout::CMYK8_INVERTED` with
    /// `ColorSpace::Cmyk { inverted: true, alpha: AlphaMode::None, .. }` and
    /// refuses RGB, grayscale, and non-inverted CMYK inputs.
    pub fn ycck(quality: f32, subsampling: ChromaSubsampling) -> Self {
        Self {
            inner: EncoderConfig::ycck(quality, subsampling),
            quality,
            effort: 1,
            selection: Selection::default(),
            overrides: Overrides::default(),
        }
    }

    /// Create from a named optimization preset.
    ///
    /// Available presets: `"zen_baseline"`, `"zen_progressive"`,
    /// `"mozjpeg_baseline"`, `"mozjpeg_progressive"`, `"mozjpeg_max"`,
    /// `"jpegli_baseline"`, `"jpegli_progressive"`,
    /// `"hybrid_baseline"`, `"hybrid_progressive"`, `"hybrid_max"`.
    ///
    /// Returns `None` for unrecognized preset names.
    ///
    /// Uses [`ExpertConfig`](crate::encode::expert::ExpertConfig).
    #[must_use]
    pub fn from_preset(preset_name: &str, quality: f32) -> Option<Self> {
        use crate::encode::encoder_types::OptimizationPreset;
        use crate::encode::expert::ExpertConfig;

        let preset = match preset_name {
            "zen_baseline" => OptimizationPreset::ZenBaseline,
            "zen_progressive" => OptimizationPreset::ZenProgressive,
            "mozjpeg_baseline" => OptimizationPreset::MozjpegBaseline,
            "mozjpeg_progressive" => OptimizationPreset::MozjpegProgressive,
            "mozjpeg_max" => OptimizationPreset::MozjpegMaxCompression,
            "jpegli_baseline" => OptimizationPreset::JpegliBaseline,
            "jpegli_progressive" => OptimizationPreset::JpegliProgressive,
            "hybrid_baseline" => OptimizationPreset::HybridBaseline,
            "hybrid_progressive" => OptimizationPreset::HybridProgressive,
            "hybrid_max" => OptimizationPreset::HybridMaxCompression,
            _ => return None,
        };

        let expert = ExpertConfig::from_preset(preset, quality);
        let color_mode = crate::encode::encoder_types::ColorMode::YCbCr {
            subsampling: ChromaSubsampling::Quarter,
        };
        let inner = expert.to_encoder_config(color_mode);

        Some(Self {
            inner,
            quality,
            effort: 1,
            selection: Selection::default(),
            overrides: Overrides {
                preset: Some(preset),
                ..Overrides::default()
            },
        })
    }

    /// Choose a scan mode, overriding the effort level's choice.
    ///
    /// Accepts a bool for baseline or progressive encoding, or a specific
    /// [scan mode](crate::encoder::ProgressiveScanMode).
    pub fn with_progressive(
        mut self,
        mode: impl Into<crate::encode::encoder_types::ProgressiveScanMode>,
    ) -> Self {
        let mode = mode.into();
        self.inner = self.inner.progressive(mode);
        self.overrides.progressive = Some(mode);
        self
    }

    /// Choose the Huffman tables, overriding the effort level's choice
    /// (optimized per image).
    ///
    /// Accepts a `bool` (`true`: optimized, `false`: fixed general-purpose
    /// tables, which make larger files), a
    /// [`HuffmanStrategy`](crate::encoder::HuffmanStrategy), or a custom
    /// table set. Optimized tables need every block before the scan can be
    /// written, so their output arrives at `finish`. With fixed or custom
    /// tables and a sequential scan (`with_progressive(false)`, or effort
    /// 0), the encoder streams: `Encoder::begin` reports
    /// [`OutputTiming::streaming`](zencodec::encode::OutputTiming::streaming)
    /// and the header and each MCU row become available through
    /// `pending_output` as rows are pushed.
    pub fn with_huffman(
        mut self,
        strategy: impl Into<crate::encode::encoder_types::HuffmanStrategy>,
    ) -> Self {
        let strategy = strategy.into();
        self.inner = self.inner.huffman(strategy.clone());
        self.overrides.huffman = Some(strategy);
        self
    }

    /// Choose how to downsample chroma before encoding.
    pub fn with_downsampling_method(mut self, method: crate::encoder::DownsamplingMethod) -> Self {
        self.inner = self.inner.downsampling_method(method);
        self
    }

    /// Set YCbCr chroma subsampling mode, preserving all other settings
    /// (quality, SharpYUV, progressive, Huffman strategy, deringing, etc.).
    pub fn with_subsampling(mut self, subsampling: ChromaSubsampling) -> Self {
        self.inner.set_ycbcr_subsampling(subsampling);
        self
    }

    /// Set encoding quality using calibrated perceptual scale.
    pub fn with_calibrated_quality(mut self, quality: f32) -> Self {
        let q = quality.clamp(0.0, 100.0);
        self.quality = q;
        self.inner = self.inner.quality(Quality::ApproxJpegli(q));
        self
    }

    /// Access the underlying [`EncoderConfig`].
    #[must_use]
    pub fn inner(&self) -> &EncoderConfig {
        &self.inner
    }

    /// Mutable access to the underlying [`EncoderConfig`].
    ///
    /// Treats the native configuration as explicit: generic effort and a
    /// streaming preference do not replace its optimization choices.
    pub fn inner_mut(&mut self) -> &mut EncoderConfig {
        self.overrides.native_config = true;
        &mut self.inner
    }

    /// Convenience: encode pixels with this config via the zencodec trait path.
    ///
    /// Uses the default unstoppable job; for cancellation or progress reporting
    /// use [`zencodec::encode::EncoderConfig::job`] +
    /// [`zencodec::encode::EncodeJob::with_pulse`].
    ///
    /// Returns the shared [`At<CodecError>`] envelope (the same `type Error` the
    /// zencodec trait path uses), so the category + codec name survive type
    /// erasure; recover the native [`Error`] detail via
    /// [`CodecError::detail`](zencodec::CodecError::detail) when needed.
    pub fn encode(&self, pixels: PixelView<'_>) -> Result<EncodeOutput, At<CodecError>> {
        use zencodec::encode::{EncodeJob as _, Encoder as _, EncoderConfig as _};
        self.clone().job().encoder()?.encode(pixels)
    }

    /// Apply the selected preset, followed by the caller's explicit pins and
    /// the admitted decode-complexity constraint.
    fn effective_config(&self, image: Option<&ImageCharacteristics>) -> EncoderConfig {
        let mut config =
            self.apply_decode_constraint(self.config_before_decode(self.native_effort(image)));
        // Native progressive scans build their own optimized tables.
        if config.scan_mode.is_progressive() {
            config.huffman = crate::encode::encoder_types::HuffmanStrategy::Optimize;
        }
        config
    }

    fn config_for_job(
        &self,
        image: Option<&ImageCharacteristics>,
        _limits: ResourceLimits,
    ) -> EncoderConfig {
        #[allow(unused_mut)]
        let mut cfg = self.effective_config(image);

        // Map threading policy to parallel encoding config. We use the
        // `is_parallel()` accessor instead of matching individual variants
        // so that the code keeps working across zencodec 0.1.x releases
        // (e.g. the 0.1.19 bump deprecated `SingleThread`/`LimitOrSingle`/
        // `LimitOrAny`/`Balanced`/`Unlimited` in favor of
        // `Sequential`/`Parallel`).
        #[cfg(feature = "parallel")]
        {
            // A supplied native configuration already chose its parallel
            // mode. The generic default must not replace that choice.
            if _limits.threading.is_parallel() && !self.overrides.native_config {
                cfg = cfg.parallel(crate::encode::ParallelEncoding::Auto);
            }
            // Otherwise (Sequential): leave cfg.parallel as None.
        }

        cfg
    }

    fn target_fidelity(&self) -> zencodec::encode::Fidelity {
        use zencodec::encode::Fidelity;
        match self.inner.get_quality() {
            Quality::ApproxSsim2(s) => Fidelity::ssim2(s),
            Quality::ApproxButteraugli(d) => Fidelity::butteraugli(d),
            Quality::ApproxJpegli(q) => Fidelity::codec_quality(q),
            // Mozjpeg / future variants → report on the codec quality scale.
            other => Fidelity::codec_quality(other.to_internal()),
        }
    }

    fn config_before_decode(&self, effort: Option<i32>) -> EncoderConfig {
        let mut cfg = self.inner.clone();
        if !self.overrides.native_config {
            let preset = self.overrides.preset.unwrap_or_else(|| {
                operating_point::effort_preset(effort.unwrap_or(self.effort.clamp(0, 2)))
            });
            cfg = cfg.optimization(preset);
        }
        let stream = !self.overrides.native_config && self.overrides.prefer_streaming == Some(true);
        let custom = &self.selection.custom;
        // Select scan mode first so an explicit Huffman choice wins.
        let scan = if self.overrides.native_config {
            None
        } else {
            self.overrides.progressive
        };
        if let Some(mode) = custom.scan_mode().or(scan) {
            cfg = cfg.progressive(mode);
        } else if stream
            || (custom.optimize_huffman() == Some(false)
                && !self.overrides.native_config
                && self.overrides.preset.is_none())
        {
            cfg = cfg.progressive(false);
        }
        if let Some(optimize) = custom.optimize_huffman() {
            cfg = cfg.huffman(optimize);
        } else if let Some(huffman) = self
            .overrides
            .huffman
            .as_ref()
            .filter(|_| !self.overrides.native_config)
        {
            cfg = cfg.huffman(huffman.clone());
        } else if stream && !cfg.scan_mode.is_progressive() {
            cfg = cfg.huffman(false);
        }
        custom.apply(cfg)
    }
}

impl Default for JpegEncoderConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Supported encode pixel formats.
///
/// The native 16-bit layouts hold linear light, like the f32 ones.
/// sRGB-encoded 16-bit samples are decoded to linear f32 on the way in
/// ([`srgb16_layout`]); the linear 16-bit descriptors need no conversion.
static ENCODE_DESCRIPTORS: &[PixelFormat] = &[
    PixelFormat::RGB8_SRGB,
    PixelFormat::RGBA8_SRGB,
    PixelFormat::GRAY8_SRGB,
    PixelFormat::BGRA8_SRGB,
    PixelFormat::RGBX8_SRGB,
    PixelFormat::BGRX8_SRGB,
    PixelFormat::RGB16_SRGB,
    PixelFormat::RGBA16_SRGB,
    PixelFormat::GRAY16_SRGB,
    PixelFormat::RGBF32_LINEAR,
    PixelFormat::RGBAF32_LINEAR,
    PixelFormat::GRAYF32_LINEAR,
    PixelFormat::new_const(zenpixels::SampleLayout::RGB16, ColorSpace::LINEAR_SRGB),
    PixelFormat::new_const(
        zenpixels::SampleLayout::RGBA16,
        ColorSpace::LINEAR_SRGB_ALPHA,
    ),
    PixelFormat::new_const(zenpixels::SampleLayout::GRAY16, ColorSpace::GRAY_LINEAR),
];

impl zencodec::encode::EncoderConfig for JpegEncoderConfig {
    type Error = At<CodecError>;
    type Job = JpegEncodeJob;

    fn format() -> ImageFormat {
        ImageFormat::Jpeg
    }

    fn supported_pixel_formats() -> &'static [PixelFormat] {
        ENCODE_DESCRIPTORS
    }

    fn capabilities() -> &'static EncodeCapabilities {
        &JPEG_ENCODE_CAPS
    }

    /// Honor a [`Fidelity`](zencodec::encode::Fidelity) target as natively as
    /// JPEG allows. zenjpeg has **no lossless codestream**, but it *does* honor
    /// all three lossy targets natively: a SSIMULACRA2 score, a butteraugli
    /// max-norm distance, and its own jpegli quality dial.
    ///
    /// - `Lossless` → JPEG cannot be exact; best-effort highest quality
    ///   (`ApproxJpegli(100)`). `resolved_target_fidelity` reports the lossy
    ///   quality, never `Lossless`.
    /// - `Lossy(CodecSpecificQuality(q))` → the raw jpegli quality dial
    ///   (`Quality::ApproxJpegli`), bypassing the generic calibration.
    /// - `Lossy(ApproxSsim2(s))` → native `Quality::ApproxSsim2` (single-pass
    ///   SSIM2-calibrated).
    /// - `Lossy(ApproxButteraugli(d))` → native `Quality::ApproxButteraugli`
    ///   (single-pass jpegli-distance encode).
    fn with_fidelity(mut self, fidelity: zencodec::encode::Fidelity) -> Self {
        use zencodec::encode::{Fidelity, LossyTarget};
        match fidelity {
            Fidelity::Lossless => {
                self.quality = 100.0;
                self.inner = self.inner.quality(Quality::ApproxJpegli(100.0));
            }
            Fidelity::Lossy(LossyTarget::CodecSpecificQuality(q)) => {
                self.quality = q;
                self.inner = self.inner.quality(Quality::ApproxJpegli(q));
            }
            Fidelity::Lossy(LossyTarget::ApproxSsim2(s)) => {
                self.quality = s;
                self.inner = self.inner.quality(Quality::ApproxSsim2(s));
            }
            Fidelity::Lossy(LossyTarget::ApproxButteraugli(d)) => {
                self.inner = self.inner.quality(Quality::ApproxButteraugli(d));
            }
            // `Fidelity` / `LossyTarget` are `#[non_exhaustive]`: a future lossy
            // target falls back to the jpegli quality dial at a sane default.
            _ => {
                self.quality = 85.0;
                self.inner = self.inner.quality(Quality::ApproxJpegli(85.0));
            }
        }
        self
    }

    /// Report the native target the inner config will actually encode to. JPEG
    /// is never lossless, so this always returns a `Lossy` fidelity — read back
    /// from the inner [`Quality`], so a metric target round-trips as itself.
    fn resolved_target_fidelity(&self) -> Option<zencodec::encode::Fidelity> {
        Some(self.target_fidelity())
    }

    /// `true`: fixed general-purpose Huffman tables and a sequential scan,
    /// unless `with_huffman` / `with_progressive` chose otherwise, so
    /// `Encoder::begin` can stream (files grow by the fixed tables' cost).
    fn with_prefer_streaming(mut self, prefer: bool) -> Self {
        self.overrides.prefer_streaming = Some(prefer);
        self
    }

    fn prefers_streaming(&self) -> Option<bool> {
        Some(self.overrides.prefer_streaming.unwrap_or(false))
    }

    /// Set the generic-effort accept signal.
    ///
    /// zenjpeg supports three effort tiers, mapped at point-of-use in
    /// `effective_config`: `0` = `ZenBaseline` (fastest), `1` =
    /// `HybridProgressive` (default), `2` = `HybridMaxCompression`
    /// (slowest/smallest). Out-of-range values clamp into `0..=2` at encode
    /// time (e.g. `99` clamps to `2`), while the raw value passed here is
    /// stored verbatim and echoed back by
    /// [`generic_effort`](zencodec::encode::EncoderConfig::generic_effort).
    fn with_generic_effort(mut self, effort: i32) -> Self {
        // A later effort request replaces a named preset.
        self.effort = effort;
        self.selection.effort = None;
        self.selection.requested_effort = None;
        self.overrides.preset = None;
        self
    }

    fn generic_effort(&self) -> Option<i32> {
        match self.selection.effort {
            Some(Effort::Adaptive(_)) => None,
            Some(_) => self.native_effort(None),
            None => Some(self.effort),
        }
    }

    fn try_with_effort(self, effort: Effort) -> Result<Self, EffortError> {
        self.configure_params(&EncodeParams::new().with_effort(effort))
            .map_err(|error| match error {
                EncodeParamsError::Effort(error) => error,
                _ => EffortError::Unsupported,
            })
    }

    fn effort(&self) -> Option<Effort> {
        self.selection.effort.or_else(|| {
            self.native_effort(None)
                .map(operating_point::normalize_effort)
        })
    }

    fn supported_efforts(&self) -> EffortSupport {
        self.effort_support()
    }

    fn try_with_decode_complexity(
        self,
        tier: DecodeComplexity,
    ) -> Result<Self, DecodeComplexityError> {
        self.configure_params(&EncodeParams::new().with_decode_complexity(tier))
            .map_err(|_| DecodeComplexityError::Unsupported)
    }

    fn decode_complexity(&self) -> Option<DecodeComplexity> {
        self.selection.decode
    }

    fn supported_decode_complexities(
        &self,
    ) -> alloc::borrow::Cow<'static, [zencodec::encode::DecodeComplexityOption]> {
        self.decode_options()
    }

    fn try_with_params(self, params: &EncodeParams) -> Result<Self, EncodeParamsError> {
        self.configure_params(params)
    }

    fn try_resolve_operating_point(
        &self,
        image: &ImageCharacteristics,
    ) -> Result<OperatingPoint, EncodeParamsError> {
        self.resolve_point(image)
    }

    fn try_resolve_operating_point_with(
        &self,
        params: &EncodeParams,
        image: &ImageCharacteristics,
    ) -> Result<OperatingPoint, EncodeParamsError> {
        self.clone().configure_params(params)?.resolve_point(image)
    }

    fn estimate_encode_resources(
        &self,
        image: &zencodec::estimate::ImageCharacteristics,
        compute: &zencodec::estimate::ComputeEnvironment,
    ) -> zencodec::estimate::ResourceEstimate {
        use zencodec::estimate::ResourceEstimate;
        if !operating_point::valid_geometry(image) {
            return ResourceEstimate::unknown();
        }
        let config = self.effective_config(Some(image));
        let e = crate::heuristics::estimate_encode(image.width(), image.height(), &config);
        // `heuristics::estimate_encode` models the encoder's working set (calibrated
        // as VmHWM marginal, i.e. above the held input). The zencodec convention
        // (`ResourceEstimate::conservative`) is total peak = input buffer (held by the
        // caller throughout the encode) + working, so add the caller's input buffer.
        let input = image.uncompressed_frame_bytes();
        ResourceEstimate::new(e.peak_memory_bytes.saturating_add(input), e.time_ms as u64)
            .with_peak_memory_bytes_max(e.peak_memory_bytes_max.saturating_add(input))
            .with_threading(crate::heuristics::encode_threading_info())
            .at_cores(compute.cores())
    }

    fn job(self) -> Self::Job {
        JpegEncodeJob {
            config: self,
            pulse: None,
            metadata: None,
            metadata_requirement: None,
            discard_icc: false,
            limits: ResourceLimits::none(),
            policy: None,
            image_size: None,
        }
    }
}

// ── Encode job ──────────────────────────────────────────────────────────────

/// Per-operation JPEG encode job.
///
/// Created by [`EncoderConfig::job`](zencodec::encode::EncoderConfig::job). Owns
/// per-operation metadata, resource limits, and the optional pulse handle, and is
/// consumed by creating a [`JpegEncoder`] or [`JpegRowEncoder`].
#[derive(Clone)]
pub struct JpegEncodeJob {
    config: JpegEncoderConfig,
    pulse: Option<zencodec::SharedPulse>,
    metadata: Option<Metadata>,
    /// Policy-filtered record accepted by the checked setter. A later legacy
    /// setter may change metadata, but cannot erase this obligation.
    metadata_requirement: Option<Metadata>,
    /// Checked metadata policy explicitly drops ICC profiles (e.g. `DISCARD_ALL`).
    /// Must never silently re-emit source ICC bytes carried on pixel descriptors
    /// or relabel unconverted wide-gamut samples as sRGB.
    discard_icc: bool,
    limits: ResourceLimits,
    policy: Option<zencodec::encode::EncodePolicy>,
    /// Image dimensions, set via `with_canvas_size`. When known, enables true
    /// streaming in `push_rows` → `finish` (no full-image accumulation).
    image_size: Option<(u32, u32)>,
}

impl JpegEncodeJob {
    fn into_encoder(self) -> JpegEncoder {
        let effective_config = self.config.config_for_job(None, self.limits);
        JpegEncoder {
            effective_config,
            adaptive: self.config.uses_adaptive_effort().then_some(self.config),
            pulse: self.pulse,
            metadata: self.metadata,
            metadata_requirement: self.metadata_requirement,
            discard_icc: self.discard_icc,
            limits: self.limits,
            policy: self.policy,
            image_size: self.image_size,
        }
    }
}

impl core::fmt::Debug for JpegEncodeJob {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JpegEncodeJob")
            .field("config", &self.config)
            .field("has_pulse", &self.pulse.is_some())
            .field("has_metadata", &self.metadata.is_some())
            .field("limits", &self.limits)
            .field("policy", &self.policy)
            .field("image_size", &self.image_size)
            .finish()
    }
}

impl JpegEncodeJob {
    fn set_checked_metadata(
        &mut self,
        meta: Metadata,
        policy: zencodec::MetadataPolicy,
    ) -> Result<&Metadata, zencodec::encode::BoxedError> {
        // Native extra segments can carry stale EXIF, XMP or ICC independently
        // of this job. Refuse checked replacement until they can be reconciled.
        if self.config.inner.segments.is_some() {
            return Err(alloc::boxed::Box::new(
                UnsupportedOperation::MetadataRetention,
            ));
        }
        let retained = zenmeta::metadata::filter(&meta, &policy);
        // JPEG does not have exact carriers for these typed values. ICC is not
        // a substitute for retaining the actual CICP/HDR record.
        if retained.cicp.is_some()
            || retained.content_light_level.is_some()
            || retained.mastering_display.is_some()
            || retained.diffuse_white.is_some()
        {
            return Err(alloc::boxed::Box::new(
                UnsupportedOperation::MetadataRetention,
            ));
        }
        // Empty blobs are skipped by the marker writer. Restrict XMP to the
        // standard single-marker path, which preserves its UTF-8 bytes exactly;
        // extended XMP is not yet qualified as byte-exact. ICC chunk counters
        // are one byte, so at most 255 chunks can be represented.
        if retained
            .icc_profile
            .as_ref()
            .is_some_and(|icc| icc.is_empty() || icc.len() > 255 * 65_519)
            || retained.xmp.as_ref().is_some_and(|xmp| {
                xmp.is_empty() || xmp.len() > 65_502 || core::str::from_utf8(xmp).is_err()
            })
            || retained.exif.as_ref().is_some_and(|exif| {
                exif.is_empty() || exif.len() > 65_527 || exif.starts_with(b"Exif\0\0")
            })
        {
            return Err(alloc::boxed::Box::new(
                UnsupportedOperation::MetadataRetention,
            ));
        }
        if let Some(exif) = &retained.exif {
            let Some(parsed) = zenmeta::exif::Exif::parse(exif) else {
                return Err(alloc::boxed::Box::new(
                    UnsupportedOperation::MetadataRetention,
                ));
            };
            // The JPEG writer does not insert a missing orientation tag into
            // an existing raw EXIF blob. Never accept an unrepresentable field.
            if retained.orientation != zencodec::Orientation::Identity
                && parsed.orientation() != Some(retained.orientation)
            {
                return Err(alloc::boxed::Box::new(
                    UnsupportedOperation::MetadataRetention,
                ));
            }
        }
        // PreserveExact must not turn an unparseable retained EXIF blob into
        // an empty record through the filtering helper.
        if policy == zencodec::MetadataPolicy::PreserveExact
            && meta.exif.is_some()
            && retained.exif.is_none()
        {
            return Err(alloc::boxed::Box::new(
                UnsupportedOperation::MetadataRetention,
            ));
        }
        self.metadata = Some(retained.clone());
        self.discard_icc = matches!(policy.fields().icc, zencodec::IccRetention::Drop);
        Ok(self.metadata_requirement.insert(retained))
    }
}

impl zencodec::encode::EncodeJob for JpegEncodeJob {
    type Error = At<CodecError>;
    type Enc = JpegEncoder;
    type RowEnc = JpegRowEncoder;
    type AnimationFrameEnc = zencodec::encode::Unsupported<Self::Error>;

    fn with_pulse(mut self, pulse: zencodec::SharedPulse) -> Self {
        self.pulse = Some(pulse);
        self
    }

    fn with_unfiltered_metadata(mut self, meta: Metadata) -> Self {
        self.metadata = Some(meta);
        self
    }

    fn try_set_metadata_policy(
        &mut self,
        meta: Metadata,
        policy: zencodec::MetadataPolicy,
    ) -> Result<(), zencodec::encode::BoxedError> {
        self.set_checked_metadata(meta, policy).map(|_| ())
    }

    fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }

    fn try_set_policy(
        &mut self,
        policy: zencodec::encode::EncodePolicy,
    ) -> Result<(), zencodec::UnsupportedOperation> {
        use zencodec::encode::EncodePolicy;
        if policy == EncodePolicy::none() {
            return Ok(());
        }
        let mut admitted = EncodePolicy::none();
        admitted.color = policy.color;
        // Any other field (`strict` or a field a later zencodec adds) differs.
        if admitted != policy {
            return Err(zencodec::UnsupportedOperation::EncodePolicy);
        }
        self.policy = Some(policy);
        Ok(())
    }

    fn with_canvas_size(mut self, width: u32, height: u32) -> Self {
        self.image_size = Some((width, height));
        self
    }

    /// The plan [`EncodeJob::row_encoder`](zencodec::encode::EncodeJob::row_encoder)
    /// returns for this job and declaration: one ordered row pass, with the
    /// output timing of the native row encoder.
    ///
    /// Runs the same validation, limits, colour binding and native builder
    /// geometry as `row_encoder`, without starting native pixel or
    /// coefficient storage. Configuration and metadata preparation may
    /// allocate (a synthesized ICC profile, for example); this is not a memory
    /// bound. `declaration.color` is the current interpretation of the rows
    /// that will follow; retain this exact job, because the plan describes it
    /// and nothing else. JPEG never patches earlier bytes, so the declared
    /// access does not change the layout. Colour carriers are not reported
    /// yet (`carriers: None`, unknown). Errors are the job's own
    /// `At<CodecError>`, boxed.
    fn plan_encode(
        &self,
        declaration: &zencodec::encode::EncodeDeclaration,
    ) -> Result<zencodec::encode::EncodePlan, zencodec::encode::BoxedError> {
        let start = zencodec::encode::EncodeJob::encoder(self.clone())
            .and_then(|mut encoder| {
                encoder.resolve_dimensions(
                    declaration.width,
                    declaration.height,
                    &declaration.pixel_format,
                );
                encoder.prepare_rows(declaration, None).map_err(Into::into)
            })
            .map_err(|e| Box::new(e) as zencodec::encode::BoxedError)?;
        Ok(zencodec::encode::EncodePlan::rows(start.timing))
    }

    fn encoder(self) -> Result<JpegEncoder, Self::Error> {
        if let Some(required) = &self.metadata_requirement
            && self.metadata.as_ref() != Some(required)
        {
            return Err(Error::encode_policy_rejected(
                "a later metadata setter conflicts with checked retention",
            )
            .into());
        }
        Ok(self.into_encoder())
    }

    fn row_encoder(
        self,
        declaration: &zencodec::encode::EncodeDeclaration,
    ) -> Result<Self::RowEnc, Self::Error> {
        let mut encoder = zencodec::encode::EncodeJob::encoder(self)?;
        encoder.resolve_dimensions(
            declaration.width,
            declaration.height,
            &declaration.pixel_format,
        );
        encoder.start_rows(declaration, None)
    }

    fn animation_frame_encoder(self) -> Result<Self::AnimationFrameEnc, Self::Error> {
        Err(ErrorKind::UnsupportedOperation(UnsupportedOperation::AnimationEncode).into())
    }
}

// ── Encoder ─────────────────────────────────────────────────────────────────

const PREFERRED_STRIP_HEIGHT: u32 = 16;

/// One-shot single-image JPEG encoder implementing [`zencodec::encode::Encoder`].
pub struct JpegEncoder {
    effective_config: EncoderConfig,
    adaptive: Option<JpegEncoderConfig>,
    /// Cancellation and progress control. The native encoder polls it as a
    /// `Stop`; nothing reports progress through it yet.
    pulse: Option<zencodec::SharedPulse>,
    metadata: Option<Metadata>,
    /// Checked carrier obligations survive into every encode entry point.
    metadata_requirement: Option<Metadata>,
    /// Checked metadata policy explicitly drops ICC profiles (e.g. `DISCARD_ALL`).
    discard_icc: bool,
    limits: ResourceLimits,
    policy: Option<zencodec::encode::EncodePolicy>,
    /// Optional canvas size declared via `with_canvas_size` (validated on `row_encoder`).
    image_size: Option<(u32, u32)>,
}

impl core::fmt::Debug for JpegEncoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JpegEncoder")
            .field("effective_config", &self.effective_config)
            .field("has_pulse", &self.pulse.is_some())
            .field("has_metadata", &self.metadata.is_some())
            .field("limits", &self.limits)
            .field("policy", &self.policy)
            .field("image_size", &self.image_size)
            .finish()
    }
}

/// Started streaming row-level JPEG encoder implementing [`zencodec::encode::RowEncoder`].
pub struct JpegRowEncoder {
    enc: crate::encode::byte_encoders::BytesEncoder,
    plan: zencodec::encode::EncodePlan,
    width: u32,
    descriptor: PixelFormat,
    layout: PixelLayout,
    pulse: Option<zencodec::SharedPulse>,
    limits: ResourceLimits,
    /// Bytes taken through `consume_output` / `take_output`, for output-size limits.
    sent: u64,
    /// Reused linear f32 rows for 16-bit sRGB input (`decode_srgb16`).
    srgb16_rows: Vec<u8>,
    /// Authoritative ICC conversion, with a single reusable destination row.
    linear_cms: Option<LinearCms>,
}

#[cfg(feature = "parallel")]
impl JpegRowEncoder {
    /// Actual entropy workers used by the most recent strip/batch push.
    pub fn last_stream_workers(&self) -> usize {
        self.enc.last_stream_workers()
    }

    /// Encode already-arrived native MCU strips with ordered parallel restart
    /// entropy segments. `workers=1` avoids Rayon dispatch. DCT/AQ state remains
    /// continuous, so batching does not change quantization or pixels.
    pub fn push_planar_batch(
        &mut self,
        planes: &[zenpixels::PlanarView<'_>],
        workers: usize,
    ) -> Result<(), At<CodecError>> {
        for p in planes {
            if p.width() != self.width
                || self.linear_cms.is_some()
                || p.color() != Some(self.descriptor.color())
            {
                return Err(Error::unsupported_feature(
                    "native batch disagrees with declared color",
                )
                .into());
            }
        }
        let stop: &dyn enough::Stop = self.pulse.as_ref().map_or(&enough::Unstoppable, |s| s);
        self.enc.push_native_planar_batch(planes, workers, stop)?;
        self.limits
            .check_output_size(self.sent + self.enc.pending_output().len() as u64)
            .map_err(Error::from)?;
        Ok(())
    }
}

/// A sequential native JPEG encoder whose header is conditional on final
/// primary-image metadata. Only borrowed native U8 planes are accepted.
///
/// Obtain the header from an admitted native deferred-color JPEG decode.
/// The decode validates raw carrier completeness before calling the sink.
/// This route covers the primary ICC/EXIF/XMP record, not container inventory
/// or trailers. Publish the completion tail only after decoder Done.
pub struct JpegHeaderBoundNativeEncoder {
    encoder: JpegRowEncoder,
    header_format: PixelFormat,
    provisional_format: PixelFormat,
    header: zencodec::ImageInfo,
    retained: Metadata,
    metadata_policy: zencodec::MetadataPolicy,
    max_metadata_bytes: usize,
    failed: bool,
}

impl core::fmt::Debug for JpegHeaderBoundNativeEncoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JpegHeaderBoundNativeEncoder")
            .field("header_format", &self.header_format)
            .field("provisional_format", &self.provisional_format)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

impl JpegEncodeJob {
    /// Start an explicitly conditional native-code encode using the primary
    /// JPEG header snapshot. Pass the source's ordinary packed color
    /// interpretation as the declaration, and configure matching sampling.
    ///
    /// The writer emits ordinary header carriers. A change in final source
    /// color, orientation or retained primary metadata aborts the stream.
    /// A resolution record or dropping a profile required for source color
    /// interpretation is refused before any output. This is a lossy re-encode. Output already consumed cannot be recalled.
    pub fn native_row_encoder_header_bound(
        mut self,
        declaration: &zencodec::encode::EncodeDeclaration,
        header_info: &zencodec::ImageInfo,
        metadata_policy: zencodec::MetadataPolicy,
        max_metadata_bytes: usize,
    ) -> Result<JpegHeaderBoundNativeEncoder, At<CodecError>> {
        use crate::encode::encoder_types::{ColorMode, HuffmanStrategy};
        use zencodec::encode::EncodeJob as _;
        use zenpixels::SampleLayout;

        if let Some(pulse) = &self.pulse {
            enough::Stop::check(pulse).map_err(Error::from)?;
        }
        let image = ImageCharacteristics::new(
            declaration.width,
            declaration.height,
            declaration.pixel_format.clone(),
        );
        let cfg = self.config.effective_config(Some(&image));
        let gray = header_info.source_color.channel_count == Some(1);
        if self.metadata.is_some()
            || cfg.is_progressive()
            || !matches!(cfg.huffman, HuffmanStrategy::Fixed)
            || !matches!(
                cfg.color_mode,
                ColorMode::YCbCr { .. } | ColorMode::Grayscale
            )
            || (!gray && matches!(cfg.color_mode, ColorMode::Grayscale))
            || declaration.pixel_format.layout()
                != if gray {
                    SampleLayout::GRAY8
                } else {
                    SampleLayout::RGB8
                }
            || (declaration.width, declaration.height) != (header_info.width, header_info.height)
        {
            return Err(
                Error::unsupported_feature("incompatible header-bound native JPEG job").into(),
            );
        }
        let metadata = native_primary_metadata(header_info, max_metadata_bytes)?;
        let expected = zencodec::helpers::pixel_format_for_decoded_pixels(
            declaration.pixel_format.layout(),
            &header_info.source_color,
            None,
        )
        .map_err(cms_error)?;
        if expected != declaration.pixel_format {
            return Err(Error::icc_error(
                "native declaration contradicts source header color".into(),
            )
            .into());
        }
        let retained = self
            .set_checked_metadata(metadata, metadata_policy)
            .map_err(|_| Error::from(UnsupportedOperation::MetadataRetention))?
            .clone();
        let mut declaration = declaration.clone();
        if let Some(profile) = &header_info.source_color.icc_profile
            && retained.icc_profile.is_none()
        {
            if gray || !zenpixels::icc::IccIdentification::is_common_srgb(profile) {
                return Err(Error::encode_policy_rejected(
                    "dropping the source ICC would leave the native JPEG without its color interpretation",
                ).into());
            }
            // Keep the authoritative source descriptor for final verification.
            // Bind the writer to the equivalent untagged JPEG code domain so
            // the ordinary color planner cannot recover a discarded ICC.
            declaration.pixel_format = zencodec::helpers::pixel_format_for_decoded_pixels(
                declaration.pixel_format.layout(),
                &zencodec::SourceColor::default(),
                None,
            )
            .map_err(cms_error)?;
        }
        let mut encoder = self.encoder()?.start_rows(&declaration, Some(&retained))?;
        // Very short images have no pre-finish entropy, but still use the
        // fixed sequential native encoder and its ordinary header.
        if encoder.enc.pending_output().is_empty() {
            encoder.enc.start_output()?;
            encoder.check_total_output(encoder.enc.pending_output().len())?;
        }
        Ok(JpegHeaderBoundNativeEncoder {
            encoder,
            header_format: expected.clone(),
            provisional_format: super::info::provisional_format(&expected)?,
            header: header_info.clone(),
            retained,
            metadata_policy,
            max_metadata_bytes,
            failed: false,
        })
    }
}

fn native_primary_metadata(info: &zencodec::ImageInfo, max: usize) -> Result<Metadata, Error> {
    use zencodec::gainmap::GainMapPresence;
    let source = &info.source_color;
    if info.format != ImageFormat::Jpeg
        || info.is_progressive
        || info.has_alpha
        || source.bit_depth != Some(8)
        || !matches!(source.channel_count, Some(1 | 3))
        || !matches!(info.sequence, zencodec::ImageSequence::Single)
        || info.supplements != zencodec::advanced::Supplements::default()
        || matches!(info.gain_map, GainMapPresence::Available(_))
        || !info.warnings.is_empty()
    {
        return Err(Error::unsupported_feature(
            "unsupported primary JPEG metadata scope",
        ));
    }
    if info.resolution.is_some() {
        return Err(Error::unsupported_feature(
            "native JPEG header cannot retain source resolution or pixel aspect",
        ));
    }
    let metadata = info.metadata();
    let size = [
        metadata.icc_profile.as_ref(),
        metadata.exif.as_ref(),
        metadata.xmp.as_ref(),
    ]
    .into_iter()
    .flatten()
    .fold(0usize, |n, blob| n.saturating_add(blob.len()));
    if size > max {
        return Err(Error::resource_limit_exceeded(
            zencodec::errors::LimitKind::Memory,
            size as u64,
            max as u64,
        ));
    }
    if let Some(icc) = &metadata.icc_profile {
        zenpixels::validate_icc_structure(icc).map_err(cms_error)?;
    }
    Ok(metadata)
}

/// Account for the known metadata copies held during ordinary header startup.
fn primary_header_working_bytes(metadata: &Metadata) -> Result<u64, Error> {
    let icc = if let Some(icc) = &metadata.icc_profile {
        let framed = crate::encode::byte_encoders::icc_marker_len(icc.len())? as u64;
        // Owned profile, assembled marker buffer and serialized header.
        icc.len() as u64 + 2 * framed
    } else {
        0
    };
    let exif = metadata.exif.as_ref().map_or(0, |exif| {
        let payload = exif.len() as u64;
        // Raw EXIF owner and TIFF copy, then the marker buffer and header.
        2 * payload + 2 * (payload + 10)
    });
    let xmp = metadata.xmp.as_ref().map_or(0, |xmp| {
        let payload = xmp.len() as u64;
        // Owned XML, segment with its namespace, then the marker and header.
        payload + (payload + 29) + 2 * (payload + 33)
    });
    Ok(icc + exif + xmp)
}

impl JpegHeaderBoundNativeEncoder {
    /// Borrow bytes ready for the downstream writer. After a failed push the
    /// encoder is terminal and exposes no more output.
    pub fn pending_output(&self) -> &[u8] {
        if self.failed {
            &[]
        } else {
            self.encoder.enc.pending_output()
        }
    }

    /// Release the prefix successfully written downstream.
    pub fn consume_output(&mut self, count: usize) {
        if !self.failed {
            zencodec::encode::RowEncoder::consume_output(&mut self.encoder, count);
        }
    }

    fn check_strip(&self, planes: &zenpixels::PlanarView<'_>) -> Result<(), Error> {
        if self.failed {
            return Err(Error::invalid_state("native JPEG encoder failed"));
        }
        if planes.width() != self.encoder.width
            || planes.color() != Some(self.provisional_format.color())
        {
            return Err(Error::unsupported_feature(
                "strip disagrees with deferred JPEG declaration",
            ));
        }
        self.encoder.stop_ref().check()?;
        Ok(())
    }

    /// Encode one admitted MCU strip. The native pixel processor checks its
    /// physical grid, sampling, range, orientation and strip sequence.
    pub fn push_planar(&mut self, planes: zenpixels::PlanarView<'_>) -> Result<(), At<CodecError>> {
        let result = (|| {
            self.check_strip(&planes)?;
            let e = &mut self.encoder;
            let stop: &dyn enough::Stop = e.pulse.as_ref().map_or(&enough::Unstoppable, |s| s);
            e.enc.push_native_planar(&planes, stop)?;
            e.check_total_output(e.enc.pending_output().len())
        })();
        self.failed |= result.is_err();
        result.map_err(Into::into)
    }

    /// Encode an arrived batch using the ordinary restart worker path.
    #[cfg(feature = "parallel")]
    pub fn push_planar_batch(
        &mut self,
        planes: &[zenpixels::PlanarView<'_>],
        workers: usize,
    ) -> Result<(), At<CodecError>> {
        let result = (|| {
            if self.failed || planes.is_empty() || !(1..=64).contains(&workers) {
                return Err(Error::invalid_state(
                    "invalid native JPEG batch or worker count",
                ));
            }
            for plane in planes {
                self.check_strip(plane)?;
            }
            let e = &mut self.encoder;
            let stop: &dyn enough::Stop = e.pulse.as_ref().map_or(&enough::Unstoppable, |s| s);
            e.enc.push_native_planar_batch(planes, workers, stop)?;
            e.check_total_output(e.enc.pending_output().len())
        })();
        self.failed |= result.is_err();
        result.map_err(Into::into)
    }

    /// Actual workers used by the most recent native encode batch.
    #[cfg(feature = "parallel")]
    pub fn last_stream_workers(&self) -> usize {
        self.encoder.last_stream_workers()
    }

    /// Check that final decoder facts agree with the emitted header. Call
    /// this from the sink's deferred completion before accepting decoder Done.
    /// A conflict or stop is terminal and withholds all further bytes.
    pub fn validate_completion(
        &mut self,
        final_output: &zencodec::decode::OutputInfo,
        final_info: &zencodec::ImageInfo,
    ) -> Result<(), At<CodecError>> {
        let result = self.check_completion(final_output, final_info);
        self.failed |= result.is_err();
        result
    }

    fn check_completion(
        &self,
        final_output: &zencodec::decode::OutputInfo,
        final_info: &zencodec::ImageInfo,
    ) -> Result<(), At<CodecError>> {
        self.encoder.stop_ref().check().map_err(Error::from)?;
        if self.failed {
            return Err(Error::invalid_state("native JPEG encoder failed").into());
        }
        let metadata = native_primary_metadata(final_info, self.max_metadata_bytes)?;
        if (final_output.width, final_output.height) != (self.header.width, self.header.height)
            || (final_info.width, final_info.height) != (self.header.width, self.header.height)
            || final_output.native_format != self.header_format
            || final_output.has_alpha
            || final_output.crop_applied.is_some()
            || final_output.frame.is_some()
            || final_output.orientation_applied != zencodec::Orientation::Identity
            || final_info.orientation != self.header.orientation
            || final_info.source_color != self.header.source_color
            || zenmeta::metadata::filter(&metadata, &self.metadata_policy) != self.retained
        {
            return Err(Error::invalid_state(
                "final JPEG metadata conflicts with the emitted header",
            )
            .into());
        }
        self.encoder.stop_ref().check().map_err(Error::from)?;
        Ok(())
    }

    /// Verify the final descriptor and primary metadata after decoder Done,
    /// then complete the JPEG. Only success returns the EOI-containing tail.
    pub fn finish_verified(
        mut self,
        final_output: &zencodec::decode::OutputInfo,
        final_info: &zencodec::ImageInfo,
    ) -> Result<EncodeOutput, At<CodecError>> {
        self.validate_completion(final_output, final_info)?;
        let pulse = self.encoder.pulse.clone();
        let output = zencodec::encode::RowEncoder::finish(self.encoder)?;
        if let Some(pulse) = pulse {
            enough::Stop::check(&pulse).map_err(Error::from)?;
        }
        Ok(output)
    }
}

impl core::fmt::Debug for JpegRowEncoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JpegRowEncoder")
            .field("plan", &self.plan)
            .field("width", &self.width)
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}

/// What a row encode decides before native startup.
struct RowStart {
    layout: PixelLayout,
    binding: ColorBinding,
    timing: zencodec::encode::OutputTiming,
    linear_cms: Option<LinearCms>,
}

/// A row-bounded ICC-to-working-space conversion before native transfer encoding.
struct LinearCms {
    transform: Arc<dyn zenpixels_convert::CmsTransform>,
    row: zenpixels::PixelBuf,
}

fn cms_error(error: impl core::fmt::Display) -> Error {
    Error::icc_error(error.to_string())
}

fn working_icc(
    profile: zenpixels_convert::icc_profiles::SynthesizedIcc,
) -> Result<Arc<[u8]>, Error> {
    match profile {
        zenpixels_convert::icc_profiles::SynthesizedIcc::Profile(bytes) => {
            Ok(Arc::from(bytes.as_ref()))
        }
        _ => Err(Error::icc_error(
            "linear ICC working profile unavailable".into(),
        )),
    }
}

fn profile_of(spec: &PixelFormat) -> Option<&Arc<[u8]>> {
    match spec.color() {
        ColorSpace::Icc { profile, .. } => Some(profile),
        ColorSpace::Cmyk {
            icc: Some(profile), ..
        } => Some(profile),
        _ => None,
    }
}

fn icc_carrier(profile: &Arc<[u8]>, gray: bool) -> ColorSpace {
    ColorSpace::icc(
        Arc::clone(profile),
        if gray { 1 } else { 3 },
        zenpixels::AlphaMode::None,
        zenpixels::RenderingIntent::RelativeColorimetric,
    )
}

fn identify_icc(profile: &[u8]) -> Option<(Primaries, Transfer)> {
    zenpixels::icc::IccIdentification::from_icc_substitutable(profile)
        .map(|id| (id.primaries(), id.transfer()))
}

fn identify_cicp(cicp: Cicp) -> Option<(Primaries, Transfer)> {
    Some((
        Primaries::from_cicp(cicp.color_primaries)?,
        Transfer::from_cicp(cicp.transfer_characteristics)?,
    ))
}

fn pixel_transfer(spec: &PixelFormat) -> Transfer {
    match spec.color() {
        ColorSpace::Rgb { transfer, .. } | ColorSpace::Gray { transfer, .. } => *transfer,
        ColorSpace::Icc { profile, .. } => zenpixels::icc::IccIdentification::from_icc(profile)
            .map_or(Transfer::Unknown, |id| id.transfer()),
        _ => Transfer::Unknown,
    }
}

fn pixel_primaries(spec: &PixelFormat) -> Primaries {
    match spec.color() {
        ColorSpace::Rgb { primaries, .. } => *primaries,
        _ => Primaries::Unknown,
    }
}

impl LinearCms {
    fn source_icc(descriptor: &PixelFormat, layout: PixelLayout) -> Option<&Arc<[u8]>> {
        let icc = profile_of(descriptor)?;
        (transfer_changes(layout, descriptor) && identify_icc(icc).is_none()).then_some(icc)
    }

    fn prepare(
        descriptor: &PixelFormat,
        layout: PixelLayout,
        width: u32,
    ) -> Result<Option<Self>, Error> {
        Self::source_icc(descriptor, layout)
            .map(|icc| Self::new(descriptor, icc, layout, width))
            .transpose()
    }

    fn new(
        descriptor: &PixelFormat,
        icc: &Arc<[u8]>,
        layout: PixelLayout,
        width: u32,
    ) -> Result<Self, Error> {
        // The linear counterpart of the profile the JPEG carrier will use.
        // Gray CMS targets need a GRAY ICC, rather than an RGB CICP profile.
        use zenpixels_convert::icc_profiles::SynthesizedIcc;
        let id = zenpixels::icc::IccIdentification::from_icc(icc)
            .ok_or(Error::icc_error("unidentified linear ICC source".into()))?;
        let cicp = Cicp::new(
            if layout.is_grayscale() {
                1
            } else {
                id.primaries().to_cicp().ok_or(Error::icc_error(
                    "linear ICC primaries have no code point".into(),
                ))?
            },
            8,
            0,
            true,
        );
        let synthesized = if layout.is_grayscale() {
            SynthesizedIcc::for_gray_cicp(cicp)
        } else {
            SynthesizedIcc::for_cicp(cicp)
        };
        let target_icc = working_icc(synthesized)?;
        let target = PixelFormat::new(
            descriptor.layout(),
            ColorSpace::icc(
                target_icc,
                if layout.is_grayscale() { 1 } else { 3 },
                descriptor.color().alpha(),
                zenpixels::RenderingIntent::RelativeColorimetric,
            ),
        )
        .map_err(|error| Error::icc_error(alloc::format!("{error}")))?;
        use zenpixels_convert::CmsBackend as _;
        let transform = zenpixels_convert::Lcms
            .build_transform(descriptor, &target, None)
            .map_err(cms_error)?;
        let row_bytes = (width as usize).saturating_mul(target.layout().bytes_per_pixel());
        let row = zenpixels::PixelBuf::new(width, 1, target).map_err(
            crate::color::icc::pixel_buffer_error(row_bytes, "linear ICC row"),
        )?;
        Ok(Self { transform, row })
    }

    fn push(
        &mut self,
        rows: &PixelView<'_>,
        mut emit: impl FnMut(&[u8]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        for y in 0..rows.height() {
            let mut dst = self.row.as_view_mut();
            let dst = dst.row_mut(0);
            self.transform
                .transform_row(rows.row(y), dst, rows.width())
                .map_err(cms_error)?;
            emit(dst)?;
        }
        Ok(())
    }
}

/// What the stored samples mean, as a reader of the written file must
/// interpret them.
#[derive(Clone, Debug, PartialEq)]
enum StoredColor {
    /// The pixels assert nothing beyond the format default (sRGB).
    Default,
    /// This profile describes the stored samples.
    Icc(Arc<[u8]>),
    /// These code points describe the stored samples.
    Cicp(Cicp),
}

impl StoredColor {
    fn parts(&self) -> (Option<&[u8]>, Option<Cicp>) {
        match self {
            Self::Default => (None, None),
            Self::Icc(icc) => (Some(icc), None),
            Self::Cicp(cicp) => (None, Some(*cicp)),
        }
    }
}

/// Which description the colour carrier is written from.
#[derive(Clone, Debug, PartialEq)]
enum ColorBinding {
    /// The job metadata, which an explicit colour context agrees with, or
    /// which profile-tagged or default-labelled bytes use.
    Metadata,
    /// The stored samples' own interpretation.
    Stored(StoredColor),
}

/// Linear-light layouts, which the encoder stores sRGB-encoded.
fn stores_linear_as_srgb(layout: PixelLayout) -> bool {
    layout.is_16bit() || (layout.is_float() && !layout.is_ycbcr())
}

/// Whether the encoder's sRGB encoding changes what the input samples mean:
/// linear input does, 16-bit sRGB input (decoded to linear first) does not.
fn transfer_changes(layout: PixelLayout, descriptor: &PixelFormat) -> bool {
    stores_linear_as_srgb(layout) && pixel_transfer(descriptor) != Transfer::Srgb
}

/// U8 bytes whose interpretation only a retained ICC gives (`pixel_layout`).
fn is_profile_tagged(descriptor: &PixelFormat) -> bool {
    descriptor_to_layout(descriptor).is_err() && srgb16_layout(descriptor).is_none()
}

/// `primaries` with the sRGB transfer: what sRGB-encoded storage of linear
/// samples in those primaries means.
fn srgb_encoded(primaries: Primaries, gray: bool) -> Result<StoredColor, Error> {
    if gray {
        return Ok(StoredColor::Cicp(Cicp::new(2, 13, 0, true)));
    }
    primaries
        .to_cicp()
        .map(|code| StoredColor::Cicp(Cicp::new(code, 13, 0, true)))
        .ok_or_else(|| {
            Error::icc_error(
                "these primaries have no code point to synthesize a profile from; attach \
                 their ICC profile to the pixels"
                    .into(),
            )
        })
}

/// The primaries and transfer a description identifies. `None` for an
/// unidentified profile or code points zenpixels cannot name; an empty
/// description is the sRGB default.
fn identify((icc, cicp): (Option<&[u8]>, Option<Cicp>)) -> Option<(Primaries, Transfer)> {
    match (icc, cicp) {
        (Some(icc), _) => identify_icc(icc),
        (None, Some(cicp)) => identify_cicp(cicp),
        (None, None) => Some((Primaries::Bt709, Transfer::Srgb)),
    }
}

/// Whether two descriptions mean the same: identical profile bytes or code
/// points, or the same identified primaries and transfer (only the transfer
/// for grayscale samples).
fn same_meaning(
    a: (Option<&[u8]>, Option<Cicp>),
    b: (Option<&[u8]>, Option<Cicp>),
    gray: bool,
) -> bool {
    // Gray CICP may leave primaries unspecified; the default sRGB transfer
    // still agrees with an untagged gray header.
    if gray && is_default_meaning(a, true) && is_default_meaning(b, true) {
        return true;
    }
    if a.0.is_some() && a.0 == b.0 || a.0.is_none() && b.0.is_none() && a.1 == b.1 {
        return true;
    }
    match (identify(a), identify(b)) {
        (Some(a), Some(b)) => a.1 == b.1 && (gray || a.0 == b.0),
        _ => false,
    }
}

/// Whether a description is the sRGB default an untagged JPEG already means.
fn is_default_meaning((icc, cicp): (Option<&[u8]>, Option<Cicp>), gray: bool) -> bool {
    match (icc, cicp) {
        (None, None) => true,
        (None, Some(c)) => {
            matches!(c.transfer_characteristics, 2 | 13)
                && (gray || matches!(c.color_primaries, 1 | 2))
        }
        (Some(icc), _) => {
            zenpixels::icc::IccIdentification::is_common_srgb(icc)
                || matches!(
                    identify_icc(icc),
                    Some((primaries, Transfer::Srgb))
                        if gray || primaries == Primaries::Bt709
                )
        }
    }
}

impl JpegEncoder {
    fn resolve_dimensions(&mut self, width: u32, height: u32, descriptor: &PixelFormat) {
        if let Some(config) = self.adaptive.take() {
            let image = ImageCharacteristics::new(width, height, descriptor.clone());
            self.effective_config = config.config_for_job(Some(&image), self.limits);
        }
    }

    /// Get a reference to the stop token, defaulting to Unstoppable.
    fn stop_ref(&self) -> &dyn enough::Stop {
        match self.pulse {
            Some(ref s) => s,
            None => &enough::Unstoppable,
        }
    }

    fn start_rows(
        self,
        declaration: &zencodec::encode::EncodeDeclaration,
        header_metadata: Option<&Metadata>,
    ) -> Result<JpegRowEncoder, At<CodecError>> {
        let encoder = self;
        let (width, height, descriptor) = (
            declaration.width,
            declaration.height,
            &declaration.pixel_format,
        );
        let start = encoder.prepare_rows(declaration, header_metadata)?;
        let enc = encoder
            .build_request(start.layout, &start.binding)?
            .encode_from_bytes(width, height, start.layout)?;
        let mut row_enc = JpegRowEncoder {
            enc,
            plan: zencodec::encode::EncodePlan::rows(start.timing),
            width,
            descriptor: descriptor.clone(),
            layout: start.layout,
            pulse: encoder.pulse,
            limits: encoder.limits,
            sent: 0,
            srgb16_rows: Vec::new(),
            linear_cms: start.linear_cms,
        };
        if start.timing.streams() {
            row_enc.enc.start_output()?;
            row_enc.check_total_output(row_enc.enc.pending_output().len())?;
        }
        Ok(row_enc)
    }

    /// Everything `begin_declared` decides before native startup: layout,
    /// colour carrier and output timing. `plan_encode` reports it, and
    /// startup begins the native encoder from the same value.
    fn prepare_rows(
        &self,
        declaration: &zencodec::encode::EncodeDeclaration,
        header_metadata: Option<&Metadata>,
    ) -> Result<RowStart, Error> {
        // JPEG output is append-only: seek-back access permits nothing more.
        let (width, height, descriptor) = (
            declaration.width,
            declaration.height,
            &declaration.pixel_format,
        );
        self.stop_ref().check()?;
        if self.image_size.is_some_and(|s| s != (width, height)) {
            return Err(Error::invalid_state(
                "begin: size differs from with_canvas_size",
            ));
        }
        let layout = self.pixel_layout(descriptor)?;
        self.check_row_filters(layout)?;
        let header_bytes = header_metadata
            .map(primary_header_working_bytes)
            .transpose()?
            .unwrap_or(0);
        self.check_limits(width, height, layout, header_bytes)?;
        let binding = self.bind_color(descriptor, layout)?;
        let request = self.build_request(layout, &binding)?;
        if let Some(retained) = header_metadata
            && request.planned_icc() != retained.icc_profile.as_deref()
        {
            return Err(Error::encode_policy_rejected(
                "native JPEG ICC emission disagrees with metadata retention",
            ));
        }
        let lag = request.plan_byte_output(width, height, layout)?;
        let linear_cms = LinearCms::prepare(descriptor, layout, width)?;
        Ok(RowStart {
            layout,
            timing: self.timing(lag, height),
            binding,
            linear_cms,
        })
    }

    /// Row output timing for a native lag (`None`: everything at `finish`).
    ///
    /// Keeps the configuration's established conservative lag bound even
    /// when gray input uses smaller, single-component coding units. The bound
    /// describes availability, not coefficient/restart geometry. Holding every
    /// row would be no stream at all: the header alone is not worth a chunked
    /// response.
    fn timing(&self, lag: Option<u32>, height: u32) -> zencodec::encode::OutputTiming {
        use zencodec::encode::OutputTiming;
        let configured_lag = match self.effective_config.color_mode {
            crate::encode::encoder_types::ColorMode::YCbCr {
                subsampling: ChromaSubsampling::Quarter,
            } => 31,
            crate::encode::encoder_types::ColorMode::YCbCr {
                subsampling: ChromaSubsampling::None,
            } if self.effective_config.aq_enabled
                && self.effective_config.aq_mode == crate::encode::encoder_types::AqMode::Zen =>
            {
                // 5-pt AQ spatial smoothing adds one 8-row strip of vertical lookahead.
                23
            }
            _ => 15,
        };
        match lag.map(|lag| lag.max(configured_lag)) {
            Some(lag) if lag < height => OutputTiming::streaming(lag),
            _ => OutputTiming::AT_FINISH,
        }
    }

    /// Build an EncodeRequest from the current config, the bound colour
    /// carrier and the job's metadata, applying policy.
    fn build_request<'b>(
        &'b self,
        layout: PixelLayout,
        binding: &'b ColorBinding,
    ) -> Result<crate::encode::request::EncodeRequest<'b>, Error> {
        self.build_request_from(&self.effective_config, layout, binding)
    }

    /// Nonlinear byte encoders consume stored sample values without a transfer
    /// conversion. Qualify profile-tagged U8 input only in YCbCr mode and only
    /// when the matching ICC will actually be retained. XYB has a separate
    /// interpretation transform and is deliberately not admitted here.
    fn pixel_layout(&self, desc: &PixelFormat) -> Result<PixelLayout, Error> {
        use zenpixels::{AlphaMode, ChannelOrder, Primaries, SampleType, SignalRange, Transfer};
        desc.validate().map_err(cms_error)?;
        let is_four_comp_mode = matches!(
            self.effective_config.color_mode,
            crate::encode::encoder_types::ColorMode::Cmyk
                | crate::encode::encoder_types::ColorMode::Ycck { .. }
        );
        if is_four_comp_mode {
            return if desc.layout() == zenpixels::SampleLayout::CMYK8_INVERTED
                && matches!(
                    desc.color(),
                    ColorSpace::Cmyk {
                        inverted: true,
                        alpha: AlphaMode::None,
                        ..
                    }
                ) {
                Ok(PixelLayout::Cmyk8)
            } else {
                Err(zencodec::UnsupportedOperation::PixelFormat.into())
            };
        }
        if matches!(desc.color(), ColorSpace::Cmyk { .. }) {
            return Err(zencodec::UnsupportedOperation::PixelFormat.into());
        }
        if !desc.layout().packing().is_full()
            || desc.color().alpha() == AlphaMode::Premultiplied
            || matches!(
                desc.color(),
                ColorSpace::Rgb {
                    range: SignalRange::Narrow,
                    ..
                } | ColorSpace::Gray {
                    range: SignalRange::Narrow,
                    ..
                }
            )
        {
            return Err(zencodec::UnsupportedOperation::PixelFormat.into());
        }
        if let Ok(layout) = descriptor_to_layout(desc) {
            return Ok(layout);
        }
        if let Some(layout) = srgb16_layout(desc) {
            return Ok(layout);
        }
        let profile = profile_of(desc);
        if desc.layout().sample() != SampleType::U8
            || (profile.is_none()
                && !matches!(pixel_transfer(desc), Transfer::Unknown | Transfer::AdobeRgb))
            || !(matches!(
                self.effective_config.color_mode,
                crate::encode::encoder_types::ColorMode::YCbCr { .. }
            ) || profile.is_some()
                && desc.layout().order() == ChannelOrder::Gray
                && matches!(
                    self.effective_config.color_mode,
                    crate::encode::encoder_types::ColorMode::Grayscale
                ))
        {
            return Err(zencodec::UnsupportedOperation::PixelFormat.into());
        }
        if profile.is_some() {
            return match desc.layout().order() {
                ChannelOrder::Gray => Ok(PixelLayout::Gray8Srgb),
                ChannelOrder::Rgb => Ok(PixelLayout::Rgb8Srgb),
                ChannelOrder::Rgba => Ok(PixelLayout::Rgba8Srgb),
                ChannelOrder::Bgra => Ok(PixelLayout::Bgra8Srgb),
                ChannelOrder::Rgbx => Ok(PixelLayout::Rgbx8Srgb),
                ChannelOrder::Bgrx => Ok(PixelLayout::Bgrx8Srgb),
                _ => Err(zencodec::UnsupportedOperation::PixelFormat.into()),
            };
        }
        let Some(zencodec::Metadata {
            icc_profile: Some(icc),
            cicp,
            ..
        }) = &self.metadata
        else {
            return Err(Error::icc_error(
                "profile-tagged bytes require retained ICC metadata".into(),
            ));
        };
        if zenpixels::IccColorSpace::from_icc(icc) != Some(zenpixels::IccColorSpace::Rgb) {
            return Err(Error::icc_error(
                "RGB samples require an RGB ICC carrier".into(),
            ));
        }
        let resolved = identify_icc(icc);
        let compatible = match resolved {
            Some((primaries, transfer)) => {
                (pixel_primaries(desc) == Primaries::Unknown || pixel_primaries(desc) == primaries)
                    && (pixel_transfer(desc) == Transfer::Unknown
                        || pixel_transfer(desc) == transfer)
            }
            None => {
                pixel_primaries(desc) == Primaries::Unknown
                    && pixel_transfer(desc) == Transfer::Unknown
            }
        };
        if !compatible {
            return Err(Error::icc_error(
                "descriptor contradicts the retained ICC interpretation".into(),
            ));
        }
        let policy = self.policy.unwrap_or_default();
        let mut source = zencodec::SourceColor::default().with_icc_profile(icc.clone());
        source.cicp = *cicp;
        if !matches!(
            zencodec::color::resolve_color_emit(
                &source,
                &icc_carrier(icc, false),
                &JPEG_ENCODE_CAPS,
                policy.resolve_color(zencodec::ColorEmitPolicy::Balanced)
            )
            .map_err(cms_error)?
            .icc,
            zencodec::color::IccDisposition::KeepSource
        ) {
            return Err(Error::icc_error(
                "profile-tagged bytes require keeping their ICC carrier".into(),
            ));
        }
        match desc.layout().order() {
            ChannelOrder::Rgb => Ok(PixelLayout::Rgb8Srgb),
            ChannelOrder::Rgbx => Ok(PixelLayout::Rgbx8Srgb),
            ChannelOrder::Rgba => Ok(PixelLayout::Rgba8Srgb),
            ChannelOrder::Bgrx => Ok(PixelLayout::Bgrx8Srgb),
            ChannelOrder::Bgra => Ok(PixelLayout::Bgra8Srgb),
            // Gray profile and RGB/gray carrier compatibility need separate qualification.
            _ => Err(zencodec::UnsupportedOperation::PixelFormat.into()),
        }
    }

    /// What the stored samples mean, from the pixels being encoded: their
    /// colour context, then the primaries their descriptor asserts.
    ///
    /// Linear layouts are stored sRGB-encoded, so their interpretation is the
    /// same primaries with the sRGB transfer: a profile or code points that
    /// described the linear samples no longer apply, and an unidentified
    /// profile cannot be carried across that transform.
    fn stored_color(
        &self,
        descriptor: &PixelFormat,
        layout: PixelLayout,
    ) -> Result<StoredColor, Error> {
        if layout.is_cmyk() {
            // `desc.validate()` already verifies any ICC on `ColorSpace::Cmyk` has CMYK color space.
            return Ok(match profile_of(descriptor) {
                Some(icc) => StoredColor::Icc(Arc::clone(icc)),
                None => StoredColor::Default,
            });
        }
        let gray = layout.is_grayscale();
        let linear = transfer_changes(layout, descriptor);
        // BT.709 is what every untagged buffer is labelled with, so only other
        // primaries are an assertion. Grayscale has no primaries.
        let asserted = match pixel_primaries(descriptor) {
            _ if gray => None,
            Primaries::Unknown | Primaries::Bt709 => None,
            primaries => Some(primaries),
        };
        let refuse = |reason: &str| Err(Error::icc_error(reason.into()));
        if let Some(icc) = profile_of(descriptor) {
            let channels = if gray {
                IccColorSpace::Gray
            } else {
                IccColorSpace::Rgb
            };
            if zenpixels::IccColorSpace::from_icc(icc) != Some(channels) {
                return refuse("the pixels' ICC profile does not describe their channels");
            }
            // This is metadata validation. A metadata-only match is converted
            // through LinearCms before the native linear-to-sRGB operation.
            let identified = zenpixels::icc::IccIdentification::from_icc(icc)
                .map(|id| (id.primaries(), id.transfer()));
            if asserted.is_some() && identified.map(|(p, _)| p) != asserted {
                return refuse("the descriptor's primaries contradict the pixels' ICC profile");
            }
            if !linear {
                return Ok(StoredColor::Icc(Arc::clone(icc)));
            }
            return match identified {
                Some((primaries, Transfer::Linear)) => srgb_encoded(primaries, gray),
                Some(_) => refuse("the pixels' ICC profile does not describe linear samples"),
                None => refuse(
                    "an unidentified ICC profile cannot describe the sRGB-encoded samples \
                     stored for linear input",
                ),
            };
        }
        match asserted {
            None => Ok(StoredColor::Default),
            Some(primaries) => srgb_encoded(primaries, gray),
        }
    }

    /// Decide which description the colour carrier is written from.
    ///
    /// Job metadata can supply a carrier for default-labelled samples. A
    /// known profile must agree with explicit non-default sample color.
    /// Without metadata, keep the stored samples' own interpretation.
    fn bind_color(
        &self,
        descriptor: &PixelFormat,
        layout: PixelLayout,
    ) -> Result<ColorBinding, Error> {
        if layout.is_cmyk() {
            let stored = self.stored_color(descriptor, layout)?;
            let metadata = self
                .metadata
                .as_ref()
                .filter(|m| m.icc_profile.is_some() || m.cicp.is_some())
                .map(|m| (m.icc_profile.as_deref(), m.cicp));
            let Some(metadata) = metadata else {
                return Ok(ColorBinding::Stored(stored));
            };
            if metadata.1.is_some() && metadata.0.is_none() {
                return Err(Error::icc_error(
                    "CMYK JPEG cannot synthesize an ICC profile from CICP; supply a CMYK ICC profile".into(),
                ));
            }
            if profile_of(descriptor).is_none() {
                return Ok(ColorBinding::Metadata);
            }
            return if same_meaning(metadata, stored.parts(), false) {
                Ok(ColorBinding::Metadata)
            } else {
                Err(Error::icc_error(
                    "the colour metadata contradicts the pixels' current colour".into(),
                ))
            };
        }
        if is_profile_tagged(descriptor) && profile_of(descriptor).is_none() {
            return Ok(ColorBinding::Metadata);
        }
        let gray = layout.is_grayscale();
        let stored = self.stored_color(descriptor, layout)?;
        let metadata = self
            .metadata
            .as_ref()
            .filter(|m| m.icc_profile.is_some() || m.cicp.is_some())
            .map(|m| (m.icc_profile.as_deref(), m.cicp));
        if matches!(
            self.effective_config.color_mode,
            crate::encode::encoder_types::ColorMode::Xyb { .. }
                | crate::encode::encoder_types::ColorMode::QYbr { .. }
        ) && (!is_default_meaning(stored.parts(), gray)
            || metadata.is_some_and(|m| !is_default_meaning(m, gray)))
        {
            // XYB and QYbr convert from sRGB primaries and write their own profile.
            return Err(Error::icc_error(
                "XYB/QYbr encoding assumes sRGB primaries; convert these pixels first".into(),
            ));
        }
        let Some(metadata) = metadata else {
            return Ok(ColorBinding::Stored(stored));
        };
        let explicit = profile_of(descriptor).is_some();
        if !explicit {
            if let (Some(icc), Some(asserted)) = (
                metadata.0,
                match stored {
                    StoredColor::Cicp(cicp) => identify_cicp(cicp),
                    _ => None,
                },
            ) && zenpixels::icc::IccIdentification::from_icc(icc)
                .is_some_and(|id| (id.primaries(), id.transfer()) != asserted)
            {
                return Err(Error::icc_error(
                    "the supplied ICC contradicts the pixels' current colour".into(),
                ));
            }
            let metadata_transfer = metadata
                .0
                .and_then(zenpixels::icc::IccIdentification::from_icc)
                .map(|id| id.transfer())
                .or_else(|| identify(metadata).map(|(_, transfer)| transfer));
            if transfer_changes(layout, descriptor) && metadata_transfer == Some(Transfer::Linear) {
                return Err(Error::icc_error(
                    "the colour metadata describes linear samples, which this encoder \
                     stores sRGB-encoded"
                        .into(),
                ));
            }
            return Ok(ColorBinding::Metadata);
        }
        if same_meaning(metadata, stored.parts(), gray) {
            Ok(ColorBinding::Metadata)
        } else {
            Err(Error::icc_error(
                "the colour metadata contradicts the pixels' current colour".into(),
            ))
        }
    }

    /// Build an EncodeRequest from a specific config + metadata, applying policy.
    ///
    /// The color carrier decision (which ICC bytes JPEG embeds, if any) is
    /// resolved through [`zencodec::color::resolve_color_emit`] under the job's
    /// [`ColorEmitPolicy`](zencodec::ColorEmitPolicy): JPEG's only color
    /// carrier is an APP2 ICC profile (no CICP carrier), so a CICP-only
    /// source synthesizes an ICC via zenpixels-convert's
    /// `SynthesizedIcc::for_cicp` instead of silently producing an untagged
    /// (sRGB-assumed) JPEG. EXIF/XMP pass through verbatim — the blessed
    /// `with_metadata_policy` path has already filtered them (sub-field EXIF
    /// retention + orientation-tag reconciliation) before the bytes get here.
    ///
    /// Errors when the plan needs an ICC synthesized for the source CICP and
    /// this build can't produce one (see the `cms` feature): JPEG has no CICP
    /// carrier, so encoding without the ICC would misrepresent the image.
    fn build_request_from<'b>(
        &'b self,
        config: &'b EncoderConfig,
        layout: PixelLayout,
        binding: &'b ColorBinding,
    ) -> Result<crate::encode::request::EncodeRequest<'b>, Error> {
        let mut req = config.request();
        let policy = self.policy.unwrap_or_default();
        let gray = layout.is_grayscale();
        let cmyk = layout.is_cmyk();
        let (icc, cicp) = match binding {
            ColorBinding::Metadata => self
                .metadata
                .as_ref()
                .map_or((None, None), |m| (m.icc_profile.as_ref(), m.cicp)),
            ColorBinding::Stored(StoredColor::Default) => (None, None),
            ColorBinding::Stored(StoredColor::Icc(icc)) => (Some(icc), None),
            ColorBinding::Stored(StoredColor::Cicp(cicp)) => (None, Some(*cicp)),
        };
        if let Some(required) = &self.metadata_requirement
            && let Some(required_icc) = &required.icc_profile
        {
            if icc.map(|p| p.as_ref()) != Some(required_icc.as_ref()) {
                return Err(Error::encode_policy_rejected(
                    "the chosen color carrier is not the required ICC",
                ));
            }
            if matches!(
                config.color_mode,
                crate::encode::encoder_types::ColorMode::Xyb { .. }
                    | crate::encode::encoder_types::ColorMode::QYbr { .. }
            ) {
                return Err(Error::encode_policy_rejected(
                    "XYB/QYbr cannot retain the supplied ICC verbatim",
                ));
            }
        }
        let mut wrote_required_icc = false;
        let mut wrote_icc = false;
        if self.discard_icc && (icc.is_some() || cicp.is_some()) {
            // Checked ICC discard (`DISCARD_ALL` / `IccRetention::Drop`) must
            // never silently re-emit source ICC bytes carried on the pixel
            // descriptor, nor silently relabel non-sRGB pixels as sRGB.
            if !is_default_meaning((icc.map(|i| &i[..]), cicp), gray) {
                return Err(Error::encode_policy_rejected(
                    "the policy forbids embedding the ICC profile, leaving no carrier \
                     for this image's colour",
                ));
            }
        } else if icc.is_some() || cicp.is_some() {
            // Checked ICC retention is exact even for redundant sRGB. Only
            // supply Verbatim as the default: an explicit conflicting color
            // policy remains authoritative and is rejected below if it drops it.
            let default_color = if self
                .metadata_requirement
                .as_ref()
                .is_some_and(|required| required.icc_profile.is_some())
            {
                zencodec::ColorEmitPolicy::Verbatim
            } else {
                zencodec::ColorEmitPolicy::Balanced
            };
            let color_policy = policy.resolve_color(default_color);
            if color_policy.fields().icc == zencodec::IccRetention::Drop {
                if self
                    .metadata_requirement
                    .as_ref()
                    .is_some_and(|required| required.icc_profile.is_some())
                {
                    return Err(Error::encode_policy_rejected(
                        "the encoder cannot retain the required ICC verbatim",
                    ));
                }
                if !is_default_meaning((icc.map(|i| &i[..]), cicp), gray) {
                    return Err(Error::encode_policy_rejected(
                        "the policy forbids embedding the ICC profile, leaving no carrier \
                         for this image's colour",
                    ));
                }
            }
            // Gray synthesis uses its own profile class and transfer.
            let mut src =
                zencodec::SourceColor::default().with_channel_count(layout.channels() as u8);
            if let Some(c) = cicp {
                src = src.with_cicp(c);
            }
            if let Some(icc) = icc {
                src = src.with_icc_profile(Arc::clone(icc));
            }
            let color = if let Some(icc) = icc {
                let expected = if gray {
                    IccColorSpace::Gray
                } else if cmyk {
                    IccColorSpace::Cmyk
                } else {
                    IccColorSpace::Rgb
                };
                if IccColorSpace::from_icc(icc) != Some(expected) {
                    return Err(Error::icc_error(
                        "the ICC carrier does not describe the stored JPEG channels".into(),
                    ));
                }
                if cmyk {
                    ColorSpace::cmyk(true, zenpixels::AlphaMode::None, Some(Arc::clone(icc)))
                } else {
                    icc_carrier(icc, gray)
                }
            } else {
                let c = cicp.ok_or_else(|| Error::internal("JPEG colour carrier missing CICP"))?;
                if c.matrix_coefficients != 0 || !c.full_range {
                    return Err(Error::icc_error(
                        "JPEG ICC synthesis requires full-range identity-matrix input".into(),
                    ));
                }
                if c.primaries_name().is_none() || c.transfer_name().is_none() {
                    return Err(Error::icc_error(
                        "JPEG ICC synthesis requires assigned H.273 code points".into(),
                    ));
                }
                let primaries =
                    Primaries::from_cicp(c.color_primaries).unwrap_or(Primaries::Unknown);
                // Some H.273 codes map to a shared Transfer variant that
                // projects back to a different code. Let the RGB resolver
                // carry the exact source tuple in that case.
                let transfer = Transfer::from_cicp(c.transfer_characteristics)
                    .filter(|transfer| transfer.to_cicp() == Some(c.transfer_characteristics))
                    .unwrap_or(Transfer::Unknown);
                if gray {
                    ColorSpace::GRAY_SRGB.with_transfer(transfer)
                } else {
                    ColorSpace::SRGB
                        .with_primaries(primaries)
                        .with_transfer(transfer)
                }
            };
            let plan =
                zencodec::color::resolve_color_emit(&src, &color, &JPEG_ENCODE_CAPS, color_policy)
                    .map_err(cms_error)?;
            match plan.icc {
                zencodec::color::IccDisposition::KeepSource => {
                    if let Some(icc) = icc {
                        req = req.icc_profile(icc);
                        wrote_icc = true;
                        wrote_required_icc = self
                            .metadata_requirement
                            .as_ref()
                            .and_then(|required| required.icc_profile.as_ref())
                            .is_some_and(|required| required.as_ref() == icc.as_ref());
                    }
                }
                zencodec::color::IccDisposition::SynthesizeFrom(cicp)
                | zencodec::color::IccDisposition::SynthesizeGrayFrom(cicp) => {
                    use zenpixels_convert::icc_profiles::SynthesizedIcc;
                    // `Profile` → embed; `NotNeeded` (sRGB default) →
                    // nothing. Every other outcome is an ERROR, not a
                    // silent skip: JPEG has NO CICP carrier, so an
                    // embedded APP2 ICC carries the explicit color. The
                    // synthesizer can refuse valid code points such as HLG
                    // when the display rendering target is unspecified.
                    let synthesized = if gray {
                        SynthesizedIcc::for_gray_cicp(cicp)
                    } else {
                        SynthesizedIcc::for_cicp(cicp)
                    };
                    match synthesized {
                        SynthesizedIcc::Profile(bytes) => {
                            req = req.icc_profile_owned(bytes.into_owned());
                            wrote_icc = true;
                        }
                        SynthesizedIcc::NotNeeded => {}
                        outcome => {
                            return Err(Error::icc_error(alloc::format!(
                                "this image's color (CICP primaries {} / transfer {}) \
                                 needs a synthesized ICC profile that cannot be \
                                 produced ({outcome:?}); supply a matching ICC profile",
                                cicp.color_primaries,
                                cicp.transfer_characteristics
                            )));
                        }
                    }
                }
                zencodec::color::IccDisposition::Drop => {}
                // `IccDisposition` is #[non_exhaustive]; conservatively
                // keep the source ICC rather than silently dropping it.
                _ => {
                    if let Some(icc) = icc {
                        req = req.icc_profile(icc);
                        wrote_icc = true;
                    }
                }
            }
        }
        if self
            .metadata_requirement
            .as_ref()
            .is_some_and(|required| required.icc_profile.is_some())
            && !wrote_required_icc
        {
            return Err(Error::encode_policy_rejected(
                "the encoder cannot retain the required ICC verbatim",
            ));
        }
        // JPEG's only colour carrier is the ICC profile. A plan or policy that
        // writes none for a description other than the sRGB default would
        // relabel the image: an identified non-sRGB description, and also an
        // unidentified profile, which nothing shows to mean sRGB.
        let described = (icc.map(|i| &i[..]), cicp);
        if !wrote_icc && !is_default_meaning(described, gray) {
            return Err(Error::icc_error(
                "the policy leaves no carrier for this image's colour: JPEG can only \
                 describe it with an embedded ICC profile"
                    .into(),
            ));
        }
        if let Some(ref meta) = self.metadata {
            let oriented = meta.orientation != zencodec::Orientation::Identity;
            if let Some(ref exif) = meta.exif {
                req = req.exif(Exif::raw(exif.to_vec()));
            } else if oriented {
                // JPEG carries orientation only in EXIF. A field-only
                // orientation (a caller-set field, or one from a format
                // whose orientation is a container property) gets a
                // minimal EXIF holding just the tag.
                let mut exif = zenmeta::exif::Exif::new(zenmeta::exif::TextEncoding::Ascii);
                exif.set_orientation(meta.orientation);
                req = req.exif(Exif::raw(zenmeta::exif::serialize(&exif)));
            }
            if let Some(ref xmp) = meta.xmp {
                req = req.xmp(xmp);
            }

            // HDR content-light-level (`meta.content_light_level` — CTA-861.3
            // MaxCLL/MaxFALL) and mastering display (`meta.mastering_display` —
            // SMPTE ST 2086) have NO native JPEG marker and no standard
            // JPEG/XMP schema, so they are intentionally not emitted here — a
            // documented format limitation, not a silent give-up. The HDR
            // *peak* is not lost for true-HDR output: `ultrahdr::encode` carries
            // it as the gain-map headroom (`alternate_hdr_headroom`, measured
            // from the actual content ≈ `log2(MaxCLL / 203-nit diffuse white)`),
            // so no forwarded MaxCLL is needed. MaxFALL and the mastering volume
            // have no carrier in JPEG or UltraHDR and are dropped.
            let _ = (&meta.content_light_level, &meta.mastering_display);
        }
        if let Some(ref pulse) = self.pulse {
            req = req.stop(pulse);
        }
        Ok(req)
    }

    /// Pre-flight limit checks.
    fn check_limits(
        &self,
        width: u32,
        height: u32,
        layout: PixelLayout,
        header_bytes: u64,
    ) -> Result<(), Error> {
        self.limits
            .check_dimensions(width, height)
            .map_err(Error::from)?;
        // JPEG SOF dimensions are 16-bit (1..=65535). Reject invalid dimensions
        // before running memory heuristics, which align dimensions to MCU multiples
        // and would overflow `usize` on 32-bit targets for near-u32::MAX inputs.
        if width == 0 || height == 0 || width > u16::MAX as u32 || height > u16::MAX as u32 {
            return Err(Error::invalid_dimensions(
                width,
                height,
                "JPEG dimensions must be in 1..=65535",
            ));
        }
        // Honest pre-flight: gate on the calibrated peak estimate — the
        // encoder's working set (`heuristics::estimate_encode`, VmHWM-marginal
        // calibrated, 2026-06-23 sweep, `estimate_memory_ceiling`-backed safe
        // upper bound) PLUS the input buffer held for the encode's duration —
        // not just the `w*h*bpp` input buffer, which under-states the real
        // peak severalfold. Same input+working convention as
        // `estimate_encode_resources`.
        let input_bytes = width as u64 * height as u64 * layout.bytes_per_pixel() as u64;
        let est = crate::heuristics::estimate_encode(width, height, &self.effective_config);
        let estimated_mem = est
            .peak_memory_bytes
            .saturating_add(input_bytes)
            .saturating_add(header_bytes);
        self.limits.check_memory(estimated_mem).map_err(|_| {
            Error::resource_limit_exceeded(
                zencodec::errors::LimitKind::Memory,
                estimated_mem,
                self.limits.max_memory_bytes.unwrap_or(0),
            )
        })?;
        Ok(())
    }

    /// Check output size limits after encoding.
    fn check_output_size(&self, output: &[u8]) -> Result<(), Error> {
        self.limits
            .check_output_size(output.len() as u64)
            .map_err(|_| {
                Error::resource_limit_exceeded(
                    zencodec::errors::LimitKind::OutputSize,
                    output.len() as u64,
                    self.limits.max_output_bytes.unwrap_or(0),
                )
            })?;
        Ok(())
    }

    /// One-shot encode from raw bytes.
    fn encode_bytes_inner(
        &self,
        data: &[u8],
        width: u32,
        height: u32,
        layout: PixelLayout,
        binding: &ColorBinding,
    ) -> Result<EncodeOutput, Error> {
        self.check_limits(width, height, layout, 0)?;
        let req = self.build_request(layout, binding)?;
        let output = req.encode_bytes(data, width, height, layout)?;
        self.check_output_size(&output)?;
        Ok(EncodeOutput::new(output, ImageFormat::Jpeg))
    }

    /// One-shot encode of 16-bit sRGB-encoded pixels. Each strip is decoded
    /// to linear f32 ([`decode_srgb16`]) and pushed before the next, so the
    /// converted copy holds one strip, not the image. The bytes equal those of
    /// a single push of the whole converted image (no pre-blur applies to the
    /// f32 layouts).
    fn encode_srgb16(
        &self,
        pixels: &PixelView<'_>,
        layout: PixelLayout,
        binding: &ColorBinding,
    ) -> Result<EncodeOutput, Error> {
        let (width, height) = (pixels.width(), pixels.height());
        self.check_limits(width, height, layout, 0)?;
        let mut enc = self
            .build_request(layout, binding)?
            .encode_from_bytes(width, height, layout)?;
        let stop = self.stop_ref();
        let row_bytes = width as usize * layout.bytes_per_pixel();
        let strip = PREFERRED_STRIP_HEIGHT;
        let mut linear = Vec::new();
        let mut y = 0;
        while y < height {
            let rows = strip.min(height - y);
            decode_srgb16(&pixels.sub_rows(y, rows).map_err(cms_error)?, &mut linear)?;
            enc.push(&linear, rows as usize, row_bytes, stop)?;
            y += rows;
        }
        let output = enc.finish()?;
        self.check_output_size(&output)?;
        Ok(EncodeOutput::new(output, ImageFormat::Jpeg))
    }

    /// Pre-blur filters the whole image before encoding, and only a packed
    /// RGB8 push applies it (one-shot encodes). Row encodes cannot, so they
    /// refuse rather than write a file that differs from the one-shot encode
    /// of the same pixels.
    fn check_row_filters(&self, layout: PixelLayout) -> Result<(), Error> {
        if self.effective_config.pre_blur > 0.0 && layout == PixelLayout::Rgb8Srgb {
            return Err(Error::unsupported_feature(
                "pre-blur filters the whole image; encode it one-shot",
            ));
        }
        Ok(())
    }
}

impl JpegRowEncoder {
    fn stop_ref(&self) -> &dyn enough::Stop {
        match self.pulse {
            Some(ref s) => s,
            None => &enough::Unstoppable,
        }
    }

    /// The output-size limit over everything produced so far: bytes sent
    /// plus `more` still to come.
    fn check_total_output(&self, more: usize) -> Result<(), Error> {
        let total = self.sent.saturating_add(more as u64);
        self.limits.check_output_size(total).map_err(|_| {
            Error::resource_limit_exceeded(
                zencodec::errors::LimitKind::OutputSize,
                total,
                self.limits.max_output_bytes.unwrap_or(0),
            )
        })
    }
}

impl zencodec::encode::Encoder for JpegEncoder {
    type Error = At<CodecError>;

    fn reject(op: UnsupportedOperation) -> Self::Error {
        ErrorKind::UnsupportedOperation(op).into()
    }

    fn encode(mut self, pixels: PixelView<'_>) -> Result<EncodeOutput, Self::Error> {
        let descriptor = pixels.format().clone();
        self.resolve_dimensions(pixels.width(), pixels.height(), &descriptor);
        let layout = self.pixel_layout(&descriptor)?;
        self.check_limits(pixels.width(), pixels.height(), layout, 0)?;
        let binding = self.bind_color(&descriptor, layout)?;
        if let Some(icc) = LinearCms::source_icc(&descriptor, layout) {
            let mut encoder = self.build_request(layout, &binding)?.encode_from_bytes(
                pixels.width(),
                pixels.height(),
                layout,
            )?;
            let mut cms = LinearCms::new(&descriptor, icc, layout, pixels.width())?;
            cms.push(&pixels, |row| {
                encoder.push(row, 1, row.len(), self.stop_ref())
            })?;
            let output = encoder.finish()?;
            self.check_output_size(&output)?;
            return Ok(EncodeOutput::new(output, ImageFormat::Jpeg));
        }
        if srgb16_layout(&descriptor).is_some() {
            return self
                .encode_srgb16(&pixels, layout, &binding)
                .map_err(Into::into);
        }
        let contiguous =
            pixels
                .to_contiguous_bytes()
                .map_err(crate::color::icc::pixel_buffer_error(
                    0,
                    "packed JPEG input",
                ))?;
        self.encode_bytes_inner(
            &contiguous,
            pixels.width(),
            pixels.height(),
            layout,
            &binding,
        )
        .map_err(Into::into)
    }
}

impl zencodec::encode::RowEncoder for JpegRowEncoder {
    type Error = At<CodecError>;

    fn reject(op: UnsupportedOperation) -> Self::Error {
        ErrorKind::UnsupportedOperation(op).into()
    }

    fn plan(&self) -> &zencodec::encode::EncodePlan {
        &self.plan
    }

    fn preferred_strip_height(&self) -> u32 {
        PREFERRED_STRIP_HEIGHT
    }

    fn push_planar(&mut self, planes: zenpixels::PlanarView<'_>) -> Result<(), Self::Error> {
        if planes.width() != self.width
            || self.linear_cms.is_some()
            || planes.color() != Some(self.descriptor.color())
        {
            return Err(Error::unsupported_feature(
                "native planes disagree with declared JPEG color",
            )
            .into());
        }
        let stop: &dyn enough::Stop = self.pulse.as_ref().map_or(&enough::Unstoppable, |s| s);
        self.enc.push_native_planar(&planes, stop)?;
        self.limits
            .check_output_size(self.sent + self.enc.pending_output().len() as u64)
            .map_err(Error::from)?;
        Ok(())
    }

    fn push_rows(&mut self, rows: PixelView<'_>) -> Result<(), Self::Error> {
        let desc = rows.format();
        if rows.width() != self.width {
            return Err(
                Error::invalid_state("push_rows: width differs from the one declared").into(),
            );
        }
        if &self.descriptor != desc {
            return Err(Error::invalid_state(
                "push_rows: pixel format differs from the one declared",
            )
            .into());
        }
        let stop: &dyn enough::Stop = match self.pulse {
            Some(ref s) => s,
            None => &enough::Unstoppable,
        };
        if let Some(cms) = &mut self.linear_cms {
            cms.push(&rows, |row| self.enc.push(row, 1, row.len(), stop))?;
        } else if srgb16_layout(desc).is_some() {
            decode_srgb16(&rows, &mut self.srgb16_rows)?;
            self.enc.push(
                &self.srgb16_rows,
                rows.height() as usize,
                rows.width() as usize * self.layout.bytes_per_pixel(),
                stop,
            )?;
        } else {
            // Zero-copy strided fast path; fall back to per-row push for banded views.
            if let Some((bytes, stride)) = rows.as_strided() {
                self.enc.push(bytes, rows.height() as usize, stride, stop)?;
            } else {
                for y in 0..rows.height() {
                    let r = rows.row(y);
                    self.enc.push(r, 1, r.len(), stop)?;
                }
            }
        }
        let pending = self.enc.pending_output().len();
        self.check_total_output(pending)?;
        Ok(())
    }

    fn pending_output(&self) -> &[u8] {
        self.enc.pending_output()
    }

    fn consume_output(&mut self, n: usize) {
        let n = n.min(self.enc.pending_output().len());
        self.enc.consume_output(n);
        self.sent += n as u64;
    }

    fn take_output(&mut self, into: &mut Vec<u8>) {
        self.sent += self.enc.pending_output().len() as u64;
        self.enc.take_output(into);
    }

    fn finish_output(
        self,
    ) -> Result<zencodec::output_patch::OutputFinish<EncodeOutput>, Self::Error> {
        // A cancelled encode reports its stop reason, not the row count a
        // push cut short left behind.
        self.stop_ref().check().map_err(Error::from)?;
        let Self {
            enc, limits, sent, ..
        } = self;
        let output = enc.finish()?;
        let total = sent.saturating_add(output.len() as u64);
        limits.check_output_size(total).map_err(|_| {
            Error::resource_limit_exceeded(
                zencodec::errors::LimitKind::OutputSize,
                total,
                limits.max_output_bytes.unwrap_or(0),
            )
        })?;
        Ok(zencodec::output_patch::OutputFinish::forward(
            EncodeOutput::new(output, ImageFormat::Jpeg),
        ))
    }
}

/// Map a PixelFormat to a zenjpeg PixelLayout.
fn descriptor_to_layout(desc: &PixelFormat) -> Result<PixelLayout, Error> {
    use zenpixels::{ChannelOrder, SampleType, Transfer};

    match (
        desc.layout().sample(),
        desc.layout().order(),
        pixel_transfer(desc),
    ) {
        (SampleType::U8, ChannelOrder::Rgb, Transfer::Srgb) => Ok(PixelLayout::Rgb8Srgb),
        (SampleType::U8, ChannelOrder::Rgbx, Transfer::Srgb) => Ok(PixelLayout::Rgbx8Srgb),
        (SampleType::U8, ChannelOrder::Bgrx, Transfer::Srgb) => Ok(PixelLayout::Bgrx8Srgb),
        (SampleType::U8, ChannelOrder::Rgba, Transfer::Srgb) => {
            // Distinguish RGBA (has alpha) from RGBX (padding byte)
            if desc.layout().order().has_padding_slot() {
                Ok(PixelLayout::Rgbx8Srgb)
            } else {
                Ok(PixelLayout::Rgba8Srgb)
            }
        }
        (SampleType::U8, ChannelOrder::Bgra, Transfer::Srgb) => {
            if desc.layout().order().has_padding_slot() {
                Ok(PixelLayout::Bgrx8Srgb)
            } else {
                Ok(PixelLayout::Bgra8Srgb)
            }
        }
        (SampleType::U8, ChannelOrder::Gray, Transfer::Srgb) => Ok(PixelLayout::Gray8Srgb),
        // The native 16-bit layouts are linear light; sRGB-encoded 16-bit
        // samples are decoded to linear f32 first (`srgb16_layout`).
        (SampleType::U16, ChannelOrder::Rgb, Transfer::Linear | Transfer::Unknown) => {
            Ok(PixelLayout::Rgb16Linear)
        }
        (SampleType::U16, ChannelOrder::Rgba, Transfer::Linear | Transfer::Unknown) => {
            Ok(PixelLayout::Rgba16Linear)
        }
        (SampleType::U16, ChannelOrder::Gray, Transfer::Linear | Transfer::Unknown) => {
            Ok(PixelLayout::Gray16Linear)
        }
        (SampleType::F32, ChannelOrder::Rgb, Transfer::Linear) => Ok(PixelLayout::RgbF32Linear),
        (SampleType::F32, ChannelOrder::Rgba, Transfer::Linear) => Ok(PixelLayout::RgbaF32Linear),
        (SampleType::F32, ChannelOrder::Gray, Transfer::Linear) => Ok(PixelLayout::GrayF32Linear),
        // A caller-requested pixel format/descriptor this codec doesn't
        // negotiate — the dedicated `UnsupportedOperation::PixelFormat` axis,
        // not the generic string-payload `unsupported_feature` (caterr
        // Pattern-B follow-up finding #1 investigation).
        _ => Err(zencodec::UnsupportedOperation::PixelFormat.into()),
    }
}

/// The native layout 16-bit sRGB-encoded input is encoded through. No native
/// layout holds it as stored, so its rows are decoded to linear f32 on the
/// way in ([`decode_srgb16`]); the encoder's sRGB encoding then restores
/// them at f32 precision.
fn srgb16_layout(desc: &PixelFormat) -> Option<PixelLayout> {
    use zenpixels::{ChannelOrder, SampleType, Transfer};
    if desc.layout().sample() != SampleType::U16 || pixel_transfer(desc) != Transfer::Srgb {
        return None;
    }
    match desc.layout().order() {
        ChannelOrder::Rgb => Some(PixelLayout::RgbF32Linear),
        ChannelOrder::Rgba => Some(PixelLayout::RgbaF32Linear),
        ChannelOrder::Gray => Some(PixelLayout::GrayF32Linear),
        _ => None,
    }
}

/// Decode 16-bit sRGB-encoded rows to the linear f32 rows of
/// [`srgb16_layout`], packed, into `out`. Alpha is scaled, not decoded.
fn decode_srgb16(rows: &PixelView<'_>, out: &mut Vec<u8>) -> Result<(), Error> {
    use linear_srgb::default::{srgb_u16_to_linear_rgba_slice, srgb_u16_to_linear_slice};
    let desc = rows.format().clone();
    let samples = rows.width() as usize * desc.layout().order().channels();
    let rgba = desc.layout().order() == zenpixels::ChannelOrder::Rgba;
    let len = samples
        .checked_mul(4 * rows.height() as usize)
        .ok_or_else(|| Error::allocation_failed(usize::MAX, "16-bit sRGB rows"))?;
    out.clear();
    out.try_reserve(len)
        .map_err(|_| Error::allocation_failed(len, "16-bit sRGB rows"))?;
    let mut encoded: Vec<u16> = Vec::new();
    let mut linear: Vec<f32> = Vec::new();
    encoded
        .try_reserve(samples)
        .and_then(|()| linear.try_reserve(samples))
        .map_err(|_| Error::allocation_failed(samples * 6, "16-bit sRGB row"))?;
    linear.resize(samples, 0.0);
    for y in 0..rows.height() {
        encoded.clear();
        encoded.extend(
            rows.row(y)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_ne_bytes(*b)),
        );
        if rgba {
            srgb_u16_to_linear_rgba_slice(&encoded, &mut linear);
        } else {
            srgb_u16_to_linear_slice(&encoded, &mut linear);
        }
        for value in &linear {
            out.extend_from_slice(&value.to_ne_bytes());
        }
    }
    Ok(())
}

// ============================================================================
// Decode side: DecoderConfig → DecodeJob → Decoder / StreamingDecoder
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use zencodec::encode::{EncodeJob as _, EncoderConfig as _};
    mod profiles {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/compact_icc.rs"
        ));
    }

    #[test]
    fn explicit_scan_mode_survives_effort_selection() {
        use crate::encoder::ProgressiveScanMode;
        let cfg = JpegEncoderConfig::new().with_progressive(ProgressiveScanMode::Smallest);
        assert_eq!(
            cfg.effective_config(None).get_scan_mode(),
            ProgressiveScanMode::Smallest
        );
        for enable in [true, false] {
            assert_eq!(
                cfg.clone()
                    .with_progressive(enable)
                    .effective_config(None)
                    .get_scan_mode(),
                ProgressiveScanMode::from(enable)
            );
        }
    }

    #[test]
    fn row_encoder_rejects_mismatched_width_and_format() {
        use zencodec::encode::RowEncoder as _;
        let decl = zencodec::encode::EncodeDeclaration::new(4, 4, PixelFormat::RGB8_SRGB);
        let mut row_enc = JpegEncoderConfig::new().job().row_encoder(&decl).unwrap();
        let wrong_w = PixelView::new(&[1, 2, 3], 1, 1, 3, &zenpixels::formats::RGB8_SRGB).unwrap();
        let err = row_enc.push_rows(wrong_w).unwrap_err();
        assert!(err.to_string().contains("width differs"));
        let wrong_fmt =
            PixelView::new(&[1, 2, 3, 4], 4, 1, 4, &zenpixels::formats::GRAY8_SRGB).unwrap();
        let err = row_enc.push_rows(wrong_fmt).unwrap_err();
        assert!(err.to_string().contains("pixel format differs"));
    }

    #[test]
    fn working_icc_declines_fail_closed_and_descriptors_follow_authority() {
        use zenpixels_convert::icc_profiles::SynthesizedIcc;
        for unavailable in [
            SynthesizedIcc::NotNeeded,
            SynthesizedIcc::IccDbDisabled,
            SynthesizedIcc::Unsupported,
        ] {
            assert!(
                working_icc(unavailable)
                    .unwrap_err()
                    .to_string()
                    .contains("working profile unavailable")
            );
        }
        let srgb = profiles::profile("sRGB-v2-magic.icc");
        let description = zenpixels::icc::IccIdentification::from_icc(&srgb).unwrap();
        assert_eq!(description.primaries(), Primaries::Bt709);
        assert_eq!(description.transfer(), Transfer::Srgb);
        assert!(zenpixels::icc::IccIdentification::from_icc(b"opaque").is_none());
        assert!(is_default_meaning((Some(&srgb), None), false));
        let gray_linear = (None, Some(Cicp::new(2, 8, 0, true)));
        assert!(!same_meaning((None, None), gray_linear, true));
        assert!(!same_meaning(gray_linear, (None, None), true));
        let safe = profiles::profile("scRGB-v2.icc");
        assert!(identify_icc(&safe).is_some());
        let spec = PixelFormat::new(
            zenpixels::SampleLayout::RGBF32,
            ColorSpace::icc(
                Arc::from(safe),
                3,
                zenpixels::AlphaMode::None,
                zenpixels::RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        assert!(
            LinearCms::prepare(&spec, PixelLayout::RgbF32Linear, 1)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn profile_tagged_admission_checks_rgb_channel_model() {
        use zenpixels_convert::icc_profiles::ADOBE_RGB;
        let desc = PixelFormat::RGB8_SRGB
            .with_primaries(Primaries::AdobeRgb)
            .unwrap()
            .with_transfer(Transfer::AdobeRgb)
            .unwrap();
        let good = JpegEncoderConfig::new()
            .job()
            .try_with_metadata_policy(
                Metadata::none().with_icc(ADOBE_RGB),
                zencodec::MetadataPolicy::PreserveExact,
            )
            .unwrap()
            .encoder()
            .unwrap();
        assert_eq!(good.pixel_layout(&desc).unwrap(), PixelLayout::Rgb8Srgb);
        let bad = JpegEncoderConfig::new()
            .job()
            .try_with_metadata_policy(
                Metadata::none().with_icc(profiles::profile("sGrey-v2-micro.icc")),
                zencodec::MetadataPolicy::PreserveExact,
            )
            .unwrap()
            .encoder()
            .unwrap();
        assert!(
            bad.pixel_layout(&desc)
                .unwrap_err()
                .to_string()
                .contains("RGB samples require an RGB ICC")
        );
    }
}

#[cfg(test)]
mod encoder_invariant_tests {
    use super::*;
    use crate::container::{MarkerKind, marker};
    use crate::encode::encoder_types::AqMode;
    use crate::encode::extras::MpfImageType;
    use crate::encoder::HuffmanStrategy;
    use zencodec::CodecErrorExt;
    use zencodec::encode::{
        EncodeDeclaration, EncodeJob, Encoder, EncoderConfig as _, OutputTiming, RowEncoder,
    };

    fn jpeg_config(inner: EncoderConfig) -> JpegEncoderConfig {
        let mut config = JpegEncoderConfig::new();
        *config.inner_mut() = inner;
        config
    }

    #[test]
    fn row_timing_matches_started_encoder_and_emitted_bytes() {
        let fixed = |sub| {
            EncoderConfig::ycbcr(85.0, sub)
                .progressive(false)
                .huffman(HuffmanStrategy::Fixed)
        };
        let base = fixed(ChromaSubsampling::None);
        let auxiliary = EncoderConfig::grayscale(80.0)
            .encode_bytes(&[128; 64], 8, 8, PixelLayout::Gray8Srgb)
            .unwrap();
        let custom = base.clone().custom_huffman_tables(
            crate::huffman::optimize::HuffmanTableSet::from_standard().unwrap(),
        );
        let cases = [
            (
                "jpegli444",
                base.clone().aq_mode(AqMode::Jpegli),
                false,
                Some(15),
            ),
            ("zen444", base.clone(), false, Some(23)),
            (
                "440",
                fixed(ChromaSubsampling::HalfVertical),
                false,
                Some(31),
            ),
            ("420", fixed(ChromaSubsampling::Quarter), false, Some(31)),
            (
                "gray-from-420",
                fixed(ChromaSubsampling::Quarter),
                true,
                Some(31),
            ),
            (
                "custom",
                custom
                    .clone()
                    .trellis(crate::encode::trellis::TrellisConfig::disabled()),
                false,
                Some(23),
            ),
            (
                "custom-legacy-trellis",
                custom.trellis(crate::encode::trellis::TrellisConfig::default()),
                false,
                Some(23),
            ),
            (
                "custom-empirical-trellis",
                base.clone()
                    .optimization(crate::encode::encoder_types::OptimizationPreset::HybridBaseline)
                    .progressive(false)
                    .custom_huffman_tables(
                        crate::huffman::optimize::HuffmanTableSet::from_standard().unwrap(),
                    ),
                false,
                None,
            ),
            (
                "optimize",
                base.clone().huffman(HuffmanStrategy::Optimize),
                false,
                None,
            ),
            ("progressive", base.clone().progressive(true), false, None),
            (
                "mpf",
                base.add_mpf_image(auxiliary, MpfImageType::Undefined),
                false,
                None,
            ),
        ];
        for (name, config, gray, lag) in cases {
            let cfg = jpeg_config(config);
            let width = 25;
            let format = if gray {
                PixelFormat::GRAY8_SRGB
            } else {
                PixelFormat::RGB8_SRGB
            };
            let channels = format.layout().bytes_per_pixel();
            let heights = lag.map_or([15, 32, 41], |n| [n - 1, n, n + 1]);
            for height in heights {
                let label = (name, height);
                let declaration = EncodeDeclaration::new(width, height, format.clone());
                let job = cfg.clone().job();
                let planned = job.plan_encode(&declaration).unwrap();
                let mut started = job.clone().row_encoder(&declaration).unwrap();
                let encoder = job.encoder().unwrap();
                let actual = encoder.timing(
                    started
                        .enc
                        .can_stream_output()
                        .then(|| started.enc.output_lag_rows()),
                    height,
                );
                let expected = lag
                    .filter(|n| *n < height)
                    .map_or(OutputTiming::AT_FINISH, OutputTiming::streaming);
                assert_eq!(actual, expected, "{label:?}");
                assert_eq!(planned.timing, actual, "{label:?}");
                assert_eq!(started.plan().timing, actual, "{label:?}");
                let header = started.pending_output().len();
                assert_eq!(header != 0, actual.streams(), "{label:?}");
                if header != 0 {
                    assert!(
                        marker::iter(started.pending_output()).any(|m| m.kind == MarkerKind::Sos)
                    );
                }
                let count = width as usize * height as usize * channels;
                let data: Vec<_> = (0..count)
                    .map(|i| ((i * 39 + i / 11 * 67) & 255) as u8)
                    .collect();
                let pixels = PixelView::from_bytes(&data, width, height, &format).unwrap();
                let want = encoder.encode(pixels.clone()).unwrap();
                let mut first_entropy = None;
                for y in 0..height {
                    started.push_rows(pixels.sub_rows(y, 1).unwrap()).unwrap();
                    if started.pending_output().len() > header && first_entropy.is_none() {
                        first_entropy = Some(y + 1);
                    }
                }
                if let Some(lag) = actual.lag_rows() {
                    assert!(
                        first_entropy.is_some_and(|rows| rows <= lag + 1),
                        "{label:?}"
                    );
                } else {
                    assert_eq!(first_entropy, None, "{label:?}");
                }
                let got = started.finish().unwrap();
                assert_eq!(got.data(), want.data(), "{label:?}");
                assert!(got.data().ends_with(&[0xff, 0xd9]), "{label:?}");
                let mut oracle = jpeg_decoder::Decoder::new(got.data());
                assert_eq!(oracle.decode().unwrap().len(), count, "{label:?}");
                let info = oracle.info().unwrap();
                assert_eq!(
                    (u32::from(info.width), u32::from(info.height)),
                    (width, height)
                );
                if name == "mpf" {
                    assert!(
                        marker::iter(got.data()).any(
                            |m| m.kind == MarkerKind::App(2) && m.payload.starts_with(b"MPF\0")
                        )
                    );
                }
            }
        }
    }

    #[test]
    fn checked_and_legacy_metadata_keep_native_header_admission_precedence() {
        let inner = EncoderConfig::grayscale(85.0)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed);
        let jpeg = inner
            .encode_bytes(&[128; 64], 8, 8, PixelLayout::Gray8Srgb)
            .unwrap();
        let info = crate::codec::decode::JpegDecoderConfig::new()
            .probe_header(&jpeg)
            .unwrap();
        let declaration = EncodeDeclaration::new(8, 8, PixelFormat::GRAY8_SRGB);
        let start = |job: JpegEncodeJob| {
            job.native_row_encoder_header_bound(
                &declaration,
                &info,
                zencodec::MetadataPolicy::PreserveExact,
                4096,
            )
        };
        let record = Metadata::none().with_xmp(b"<x>checked</x>".as_slice());
        let cfg = jpeg_config(inner.clone());
        let checked = cfg
            .clone()
            .job()
            .try_with_metadata_policy(record, zencodec::MetadataPolicy::PreserveExact)
            .unwrap();
        let mut ordinary = checked.clone().row_encoder(&declaration).unwrap();
        let pixels = PixelView::from_bytes(&[128; 64], 8, 8, &declaration.pixel_format).unwrap();
        ordinary.push_rows(pixels).unwrap();
        let jpeg_with_xmp = ordinary.finish().unwrap();
        let mut oracle = jpeg_decoder::Decoder::new(jpeg_with_xmp.data());
        assert_eq!(oracle.decode().unwrap(), [128; 64]);
        assert!(
            marker::iter(jpeg_with_xmp.data())
                .any(|m| m.kind == MarkerKind::App(1) && m.payload.ends_with(b"<x>checked</x>"))
        );

        for prebound in [
            checked.clone(),
            cfg.clone().job().with_unfiltered_metadata(Metadata::none()),
        ] {
            let error =
                start(prebound).expect_err("prebound metadata must refuse native header admission");
            assert!(
                error
                    .to_string()
                    .contains("incompatible header-bound native JPEG job")
            );
        }
        let conflict = checked
            .with_unfiltered_metadata(Metadata::none())
            .row_encoder(&declaration)
            .expect_err("conflicting setter must refuse before startup");
        assert!(
            conflict
                .to_string()
                .contains("a later metadata setter conflicts with checked retention")
        );
        let mpf = jpeg_config(inner.add_mpf_image(jpeg, MpfImageType::Undefined));
        let error = start(mpf.job()).expect_err("MPF must refuse before any native output");
        assert_eq!(
            error.error_category(),
            Some(zencodec::ErrorCategory::Request(
                zencodec::errors::RequestError::Unsupported(
                    UnsupportedOperation::MetadataRetention
                )
            ))
        );
        let short = start(cfg.job()).unwrap();
        assert!(marker::iter(short.pending_output()).any(|m| m.kind == MarkerKind::Sos));

        // Progressive and sequential optimized-Huffman configs must both be
        // rejected by header_bound_native_encoder.
        for non_streaming in [
            JpegEncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
                .with_huffman(HuffmanStrategy::Fixed)
                .with_progressive(true),
            JpegEncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
                .with_progressive(false)
                .with_huffman(HuffmanStrategy::Optimize),
        ] {
            let err = start(non_streaming.job())
                .expect_err("non-streaming config must refuse native header-bound encoder");
            assert!(
                err.to_string()
                    .contains("incompatible header-bound native JPEG job")
            );
        }

        // Banded (non-strided) PixelView takes the per-row fallback in push_rows.
        let mut banded = zenpixels::PixelBuf::new_banded(
            16,
            16,
            zenpixels::PixelFormat::RGB8_SRGB,
            zenpixels::BandSizing::RowsPerBand(5),
        )
        .unwrap();
        assert!(banded.as_strided().is_none());
        for y in 0..16 {
            banded.as_view_mut().row_mut(y).fill((y * 15) as u8);
        }
        let banded_decl = EncodeDeclaration::new(16, 16, zenpixels::PixelFormat::RGB8_SRGB);
        let mut stream_enc = JpegEncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
            .job()
            .row_encoder(&banded_decl)
            .unwrap();
        stream_enc.push_rows(banded.as_view()).unwrap();
        let banded_out = stream_enc.finish().unwrap();
        assert!(!banded_out.data().is_empty());

        // QYbr rejects non-sRGB primaries and verbatim ICC retention in zencodec.
        let mut qcfg = JpegEncoderConfig::new();
        *qcfg.inner_mut() = EncoderConfig::qybr(85.0, crate::encoder::QYbrSubsampling::ByQuarter);
        let p3_fmt = zenpixels::PixelFormat::new(
            zenpixels::SampleLayout::RGB8,
            zenpixels::ColorSpace::DISPLAY_P3,
        )
        .unwrap();
        let p3_buf = zenpixels::PixelBuf::new(16, 16, p3_fmt).unwrap();
        assert!(qcfg.clone().encode(p3_buf.as_view()).is_err());

        let fake_icc: alloc::sync::Arc<[u8]> = alloc::sync::Arc::from(vec![0u8; 32]);
        let meta = zencodec::Metadata::none().with_icc(fake_icc);
        let mut job = qcfg.clone().job();
        job.metadata = Some(meta.clone());
        job.metadata_requirement = Some(meta);
        let enc = job.encoder().unwrap();
        let err =
            enc.build_request_from(qcfg.inner(), PixelLayout::Rgb8Srgb, &ColorBinding::Metadata);
        assert!(err.is_err());
    }
}
