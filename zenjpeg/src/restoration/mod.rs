//! Neural JPEG artifact removal powered by `zensr`.
//!
//! Configure restoration directly on [`crate::decoder::Decoder`] via
//! [`Decoder::restoration`](crate::decoder::DecodeConfig::restoration) or on
//! [`crate::JpegDecoderConfig`] via
//! [`JpegDecoderConfig::with_restoration`](crate::JpegDecoderConfig::with_restoration).
//!
//! JPEG parsing, resource limits, EXIF orientation, crop, and metadata handling
//! stay in `zenjpeg`; restoration policy, CNN inference, guards, and DCT
//! consistency projection live in `zensr`.

use alloc::string::ToString;
use alloc::vec::Vec;
use std::sync::OnceLock;

use enough::Stop;
use whereat::{At, at};
use zensr::source::{
    CoefficientsView, Component, DecodeMode, Dimensions, EncodedRgb8, JpegInfo, Needs, Quality,
    Source,
};
use zensr::{Limits, Options, Parallelism, RestoreError, Restorer, Routing};

use crate::color::planes::{Layout8, relayout_u8};
use crate::decode::color_model::{ChromaLayout, ColorModel};
use crate::decode::{DeblockMode, DecodeConfig, DecodeResult, DecodedCoefficients, OutputTarget};
use crate::detect::record::{DialScale, EncodeFlags, TableSource};
use crate::detect::{
    Confidence, EncoderFamily, JpegProbe, ProbeError, QualityEstimate, QualityScale,
};
use crate::encoder::Quality as EncoderQuality;
use crate::error::{Error, ErrorKind, Result};
use crate::foundation::alloc::{try_alloc_zeroed, try_alloc_zeroed_f32};
use crate::foundation::consts::{YCBCR_B_TO_Y, YCBCR_G_TO_Y, YCBCR_R_TO_Y};
use crate::types::{PixelFormat, Subsampling};

#[cfg(feature = "smart-restoration")]
pub use zensr::{
    AnalysisOfferRef, AnalysisWindow, AnalysisWindows, WindowOffer, WindowOfferRef,
    smart_routing_request, smart_routing_windows,
};
pub use zensr::{Consistency, Intent, NotProjected, Report, SkipReason, Status, Summary};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RestorationMode {
    Fast,
    #[cfg(feature = "smart-restoration")]
    Smart,
}

/// Configuration for optional neural JPEG artifact removal during decode.
///
/// Pass to [`DecodeConfig::restoration`](crate::decoder::DecodeConfig::restoration)
/// or [`JpegDecoderConfig::with_restoration`](crate::JpegDecoderConfig::with_restoration).
///
/// Construction is zero-allocation and `Copy`; the embedded 86 KiB f16 weights
/// unpack once lazily on the first restored decode.
///
/// # Examples
///
/// ```rust,no_run
/// use zenjpeg::decoder::{Decoder, Restoration};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let jpeg_bytes: &[u8] = &[];
/// let decoded = Decoder::new()
///     .restoration(Restoration::fast())
///     .request(jpeg_bytes)
///     .decode()?;
/// let summary = decoded.restoration();
/// # let _ = summary;
/// # Ok(())
/// # }
/// ```
///
/// Resource limits (`max_pixels`, `max_memory`) and threading (`num_threads` /
/// `DecodePool`) are inherited automatically from [`DecodeConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Restoration {
    mode: RestorationMode,
    intent: Intent,
    require_projection: bool,
}

impl Restoration {
    /// Realtime ×1 neural JPEG artifact removal with header/coefficient routing
    /// (`Routing::Auto` at 0.25 SSIM2).
    ///
    /// Behavior is identical whether or not the `smart-restoration` feature is
    /// enabled. Use [`Self::smart`] to opt into learned pixel+coefficient
    /// routing explicitly.
    #[must_use]
    pub const fn fast() -> Self {
        Self {
            mode: RestorationMode::Fast,
            intent: Intent::Fidelity,
            require_projection: false,
        }
    }

    /// Realtime ×1 neural JPEG artifact removal with learned decoded-pixel +
    /// coefficient smart routing (`zenanalyze`).
    ///
    /// Newly computed `zenanalyze-api` window offers are returned on
    /// [`DecodeResult::analysis_offers`] (in coded upright pre-crop coordinates)
    /// so downstream pipeline stages can reuse them without re-scanning pixels.
    /// To reuse pre-computed offers instead, attach them to
    /// [`DecodeRequest::analysis_offer`](crate::decoder::DecodeRequest::analysis_offer)
    /// or [`DecodeRequest::analysis_offers`](crate::decoder::DecodeRequest::analysis_offers).
    #[cfg(feature = "smart-restoration")]
    #[must_use]
    pub const fn smart() -> Self {
        Self {
            mode: RestorationMode::Smart,
            intent: Intent::Fidelity,
            require_projection: false,
        }
    }

    /// Select the quality/coverage tradeoff (`Intent::Fidelity` by default, or
    /// `Intent::Conservative` to skip marginal cases earlier).
    #[must_use]
    pub const fn intent(mut self, intent: Intent) -> Self {
        self.intent = intent;
        self
    }

    /// Require full 3-component DCT quantization-consistency projection.
    ///
    /// When `true`, frames where 3-component projection cannot run (such as
    /// grayscale or 4:2:2/4:4:0) return unmodified pixels with
    /// [`SkipReason::ConsistencyUnavailable`].
    #[must_use]
    pub const fn require_projection(mut self, require: bool) -> Self {
        self.require_projection = require;
        self
    }

    #[cfg(feature = "smart-restoration")]
    #[inline]
    pub(crate) const fn is_smart(self) -> bool {
        matches!(self.mode, RestorationMode::Smart)
    }

    fn to_zensr_options(self, config: &DecodeConfig) -> Options {
        let routing = match self.mode {
            RestorationMode::Fast => Routing::auto(0.25),
            #[cfg(feature = "smart-restoration")]
            RestorationMode::Smart => Routing::Smart,
        };
        Options::new()
            .intent(self.intent)
            .require_projection(self.require_projection)
            .routing(routing)
            .parallelism(parallelism_from_config(config.num_threads))
            .limits(limits_from_config(config))
    }
}

/// Process-wide cached realtime ×1 JPEG restorer (`Restorer::fast_jpeg()`).
pub(crate) fn fast_restorer() -> &'static Restorer {
    static SHARED: OnceLock<Restorer> = OnceLock::new();
    SHARED.get_or_init(Restorer::fast_jpeg)
}

/// Borrowed inbound `zenanalyze-api` offers passed to a single decode request.
#[cfg(feature = "smart-restoration")]
#[derive(Clone, Copy, Default)]
pub(crate) enum InboundOffers<'a> {
    #[default]
    None,
    Single(AnalysisOfferRef<'a>),
    Windows(&'a [WindowOfferRef<'a>]),
}

#[cfg(feature = "smart-restoration")]
impl InboundOffers<'_> {
    #[inline]
    pub(crate) const fn has_any(self) -> bool {
        match self {
            Self::None => false,
            Self::Single(_) => true,
            Self::Windows(offers) => !offers.is_empty(),
        }
    }
}

/// No-op placeholder when `smart-restoration` is disabled so internal decode
/// plumbing shares one signature cleanly.
#[cfg(not(feature = "smart-restoration"))]
#[derive(Clone, Copy, Default)]
pub(crate) struct InboundOffers<'a>(core::marker::PhantomData<&'a ()>);

#[cfg(not(feature = "smart-restoration"))]
impl InboundOffers<'static> {
    pub(crate) const EMPTY: Self = Self(core::marker::PhantomData);
}

/// Validate restoration settings and inbound offers before decoding or fallback
/// configuration rewriting.
pub(crate) fn validate_config(
    config: &DecodeConfig,
    inbound_offers: InboundOffers<'_>,
) -> Result<()> {
    #[cfg(feature = "smart-restoration")]
    if inbound_offers.has_any() && !config.restoration.is_some_and(Restoration::is_smart) {
        return Err(Error::invalid_config(
            "analysis offers require Restoration::smart() on the decoder".into(),
        ));
    }
    #[cfg(not(feature = "smart-restoration"))]
    let _ = inbound_offers;

    if config.restoration.is_some() {
        if config.output_target == OutputTarget::Native16 {
            return Err(Error::unsupported_feature(
                "artifact removal requires an 8-bit DCT JPEG",
            ));
        }
        if config.output_target.is_precise() || config.deblock_mode != DeblockMode::Off {
            return Err(Error::invalid_config(
                "restoration owns its deblocking policy and requires standard Srgb8/SrgbF32/LinearF32 output"
                    .into(),
            ));
        }
    }
    Ok(())
}

/// Validate that a `scanline_reader` request with restoration configured can
/// honor the caller's precision and offer contract.
pub(crate) fn validate_scanline_config(
    config: &DecodeConfig,
    inbound_offers: InboundOffers<'_>,
) -> Result<()> {
    validate_config(config, inbound_offers)?;
    if config.restoration.is_some() && config.output_target.is_f32() {
        return Err(Error::unsupported_feature(
            "scanline_reader with artifact removal requires 8-bit output; use decode() for f32",
        ));
    }
    Ok(())
}

fn limits_from_config(config: &DecodeConfig) -> Limits {
    let mut limits = Limits::new();
    if config.max_pixels > 0 {
        limits = limits.with_max_pixels(config.max_pixels);
    }
    if config.max_memory > 0 && config.max_memory < u64::MAX {
        limits = limits.with_max_bytes(config.max_memory);
    }
    limits
}

fn parallelism_from_config(num_threads: usize) -> Parallelism {
    match core::num::NonZeroUsize::new(num_threads) {
        None => Parallelism::Auto,
        Some(n) if n.get() == 1 => Parallelism::Single,
        Some(n) => Parallelism::Fixed(n),
    }
}

/// MCU-padded `i16` coefficient grid size (`128` bytes per 8×8 block) for 4:2:0.
#[cfg(feature = "zencodec")]
fn s420_coeff_grid_bytes(width: u32, height: u32) -> u64 {
    u64::from(width)
        .div_ceil(16)
        .saturating_mul(u64::from(height).div_ceil(16))
        .saturating_mul(6)
        .saturating_mul(128)
}

/// Exact upper bound on MCU-padded `i16` coefficient grid bytes across all
/// admitted 1- or 3-component JPEG sampling layouts (`1 <= h_i, v_i <= 4`).
///
/// For any component with `h_i <= max_h <= 4` and `v_i <= max_v <= 4`, the
/// padded grid width is bounded by `max_{f in 1..=4} ceil(w / (8 * f)) * f`
/// (and symmetrically vertically), covering every standard (4:4:4, 4:2:0,
/// 4:2:2, 4:4:0) and non-unit (e.g. 3×1, 4×4) sampling layout admitted by the
/// parser.
fn max_admitted_coeff_grid_bytes(width: u32, height: u32) -> u64 {
    let max_blocks = |dim: u64| -> u64 {
        let mut best = 0u64;
        for f in 1u64..=4 {
            best = best.max(dim.div_ceil(f * 8).saturating_mul(f));
        }
        best
    };
    max_blocks(u64::from(width))
        .saturating_mul(max_blocks(u64::from(height)))
        .saturating_mul(3)
        .saturating_mul(128)
}

/// Stage-by-stage conservative peak memory estimate shared by upfront
/// `max_memory` admission, [`DecodeConfig::estimate_memory_usage`], and
/// `zencodec`'s `estimate_decode_resources`.
fn estimate_restoration_peak_bytes(
    info: &JpegInfo,
    opts: &Options,
    allow_coefficients: bool,
    grid_bytes: u64,
    output_bpp: u64,
) -> Result<(u64, usize)> {
    let est = fast_restorer()
        .estimate(info, opts)
        .map_err(map_restore_error)?;
    let dims = info.dimensions();
    let pixels = u64::from(dims.width).saturating_mul(u64::from(dims.height));
    let rgb8_bytes = pixels.saturating_mul(3);
    let retained_coeff = if allow_coefficients { grid_bytes } else { 0 };

    // Stage 1 (prepare): JpegSource may hold `coefficients` while decoding
    // plain RGB8 or Knusperli/progressive pixels (which temporarily allocates
    // a second coefficient grid plus decoded RGB8).
    let prepare_stage = retained_coeff
        .saturating_add(grid_bytes)
        .saturating_add(rgb8_bytes);
    // Stage 2 (engine): JpegSource holds `coefficients` + decoded RGB8 while
    // `zensr` holds its working planes and scratch buffers.
    let engine_stage = retained_coeff
        .saturating_add(rgb8_bytes)
        .saturating_add(est.peak_bytes);
    // Stage 3 (output conversion): `source` is dropped first; `repaired`
    // planar f32 (12 B/px) is live alongside RGB8 (3 B/px) or f32 output
    // (`output_bpp`), and after `repaired` drops, RGB8 + relayout output is
    // bounded by `12 + max(3, output_bpp)`.
    let output_bytes = pixels.saturating_mul(output_bpp);
    let convert_stage = pixels
        .saturating_mul(12)
        .saturating_add(output_bytes.max(rgb8_bytes));

    let peak = prepare_stage.max(engine_stage).max(convert_stage);
    Ok((peak, est.threads))
}

/// Conservative worst-case peak memory estimate across all admitted MCU layouts
/// for [`DecodeConfig::estimate_memory_usage`] when restoration is configured.
pub(crate) fn estimate_peak_memory(
    config: &DecodeConfig,
    spec: Restoration,
    width: u32,
    height: u32,
    output_bpp: u64,
) -> u64 {
    let info = JpegInfo::new(Dimensions { width, height }, 3);
    let opts = spec.to_zensr_options(config);
    let worst_grid = max_admitted_coeff_grid_bytes(width, height);
    estimate_restoration_peak_bytes(&info, &opts, true, worst_grid, output_bpp)
        .map_or(0, |(peak, _)| peak)
}

/// Conservative resource estimate for `zencodec` when restoration is configured.
#[cfg(feature = "zencodec")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn estimate_zencodec_resources(
    config: &DecodeConfig,
    spec: Restoration,
    width: u32,
    height: u32,
    output_bpp: u64,
    base_peak: u64,
    base_peak_max: u64,
    base_time_ms: f32,
) -> (u64, u64, u64, u32) {
    let opts = spec.to_zensr_options(config);
    let info = JpegInfo::new(Dimensions { width, height }, 3);
    let (peak_typical, threads) = estimate_restoration_peak_bytes(
        &info,
        &opts,
        true,
        s420_coeff_grid_bytes(width, height),
        output_bpp,
    )
    .unwrap_or((0, parallelism_from_config(config.num_threads).resolve()));
    let peak_worst = estimate_restoration_peak_bytes(
        &info,
        &opts,
        true,
        max_admitted_coeff_grid_bytes(width, height),
        output_bpp,
    )
    .map_or(0, |(p, _)| p);
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    // Rough realtime canon4 CPU cost (~25 ns/pixel at 1 MP -> ~25 ms/MP) added
    // to decode time.
    let engine_ms = pixels / 40_000;
    (
        base_peak.max(peak_typical),
        base_peak_max.max(peak_worst),
        (base_time_ms as u64).saturating_add(engine_ms),
        threads as u32,
    )
}

fn map_probe_error(err: ProbeError) -> Error {
    match err {
        ProbeError::NotJpeg => Error::not_a_jpeg_file(),
        ProbeError::TooShort | ProbeError::Truncated => Error::truncated_data("JPEG header"),
        ProbeError::NoQuantTables => Error::invalid_jpeg_data("no quantization tables found"),
    }
}

fn map_encoder_family(encoder: EncoderFamily) -> zensr::EncoderFamily {
    match encoder {
        EncoderFamily::LibjpegTurbo => zensr::EncoderFamily::LibjpegTurbo,
        EncoderFamily::ImageMagick => zensr::EncoderFamily::ImageMagick,
        EncoderFamily::IjgFamily => zensr::EncoderFamily::IjgFamily,
        EncoderFamily::Mozjpeg => zensr::EncoderFamily::Mozjpeg,
        EncoderFamily::CjpegliYcbcr => zensr::EncoderFamily::CjpegliYcbcr,
        EncoderFamily::CjpegliXyb => zensr::EncoderFamily::CjpegliXyb,
        EncoderFamily::Photoshop => zensr::EncoderFamily::Photoshop,
        EncoderFamily::WindowsImaging => zensr::EncoderFamily::WindowsImaging,
        EncoderFamily::Unknown => zensr::EncoderFamily::Unknown,
    }
}

fn map_quality_scale(scale: QualityScale) -> zensr::QualityScale {
    match scale {
        QualityScale::IjgQuality => zensr::QualityScale::IjgQuality,
        QualityScale::MozjpegQuality => zensr::QualityScale::MozjpegQuality,
        QualityScale::ButteraugliDistance => zensr::QualityScale::ButteraugliDistance,
        QualityScale::WindowsQuality => zensr::QualityScale::WindowsQuality,
    }
}

fn map_subsampling(subsampling: Subsampling, num_components: u8) -> zensr::Subsampling {
    if num_components == 1 {
        return zensr::Subsampling::Gray;
    }
    match subsampling {
        Subsampling::S444 => zensr::Subsampling::S444,
        Subsampling::S422 => zensr::Subsampling::S422,
        Subsampling::S420 => zensr::Subsampling::S420,
        Subsampling::S440 => zensr::Subsampling::S440,
    }
}

fn map_restore_error(err: At<RestoreError>) -> Error {
    match err.error() {
        RestoreError::Stopped(reason) => Error::from(*reason),
        RestoreError::LimitExceeded {
            what,
            requested,
            limit,
        } => {
            if *what == "pixels" {
                Error::image_too_large(*requested, *limit)
            } else {
                Error::resource_limit_exceeded(
                    zencodec::errors::LimitKind::Memory,
                    *requested,
                    *limit,
                )
            }
        }
        RestoreError::OutOfMemory { requested } => {
            Error::allocation_failed(*requested, "neural artifact restoration")
        }
        _ => Error::decode_error(err.to_string()),
    }
}

fn build_jpeg_info(probe: &mut JpegProbe, encoded_len: usize) -> JpegInfo {
    let recorded = correct_record(probe);
    let adaptive_quantization = probe
        .record
        .as_ref()
        .and_then(|r| r.current())
        .and_then(|entry| {
            let is_jpegli_family = matches!(
                entry.table_source,
                TableSource::Jpegli
                    | TableSource::JpegliSharedChroma
                    | TableSource::Zen
                    | TableSource::ZenSharedChroma
            );
            (is_jpegli_family && matches!(probe.quality.scale, QualityScale::ButteraugliDistance))
                .then(|| entry.flags.has(EncodeFlags::AQ))
        });

    let quality = Quality::new(probe.quality.value, map_quality_scale(probe.quality.scale))
        .with_recorded(recorded);

    JpegInfo::new(
        Dimensions {
            width: probe.dimensions.width,
            height: probe.dimensions.height,
        },
        probe.num_components,
    )
    .with_encoder(map_encoder_family(probe.encoder))
    .with_subsampling(map_subsampling(probe.subsampling, probe.num_components))
    .with_quality(quality)
    .with_adaptive_quantization(adaptive_quantization)
    .with_encoded_len(encoded_len)
}

struct JpegSource<'a> {
    data: &'a [u8],
    config: DecodeConfig,
    info: JpegInfo,
    allow_coefficients: bool,
    coeff_grid_bytes: u64,
    plain: Option<DecodeResult>,
    deblocked: Option<DecodeResult>,
    coefficients: Option<DecodedCoefficients>,
    last_error: Option<Error>,
}

impl<'a> JpegSource<'a> {
    fn new(
        data: &'a [u8],
        config: &DecodeConfig,
        info: JpegInfo,
        allow_coefficients: bool,
        coeff_grid_bytes: u64,
    ) -> Self {
        let mut inner = config.clone();
        inner.restoration = None;
        inner.auto_orient = false;
        inner.decode_transform = None;
        inner.crop_region = None;
        inner.output_format = Some(PixelFormat::Rgb);
        inner.output_target = OutputTarget::Srgb8;
        inner.deblock_mode = DeblockMode::Off;

        Self {
            data,
            config: inner,
            info,
            allow_coefficients,
            coeff_grid_bytes,
            plain: None,
            deblocked: None,
            coefficients: None,
            last_error: None,
        }
    }

    fn inner_decode_config(&self, deblock: DeblockMode) -> DecodeConfig {
        let mut cfg = self.config.clone().deblock(deblock);
        if cfg.max_memory > 0 && cfg.max_memory < u64::MAX && self.coefficients.is_some() {
            cfg.max_memory = cfg.max_memory.saturating_sub(self.coeff_grid_bytes).max(1);
        }
        cfg
    }

    fn record_error(&mut self, err: Error) -> At<RestoreError> {
        if let ErrorKind::Cancelled(reason) = err.kind() {
            return at!(RestoreError::Stopped(*reason));
        }
        let msg = err.to_string();
        self.last_error = Some(err);
        at!(RestoreError::Source(alloc::boxed::Box::new(
            std::io::Error::other(msg)
        )))
    }

    fn take_last_error(&mut self) -> Option<Error> {
        self.last_error.take()
    }

    /// Return whichever decoded pixel buffer (`plain` or `deblocked`) was most
    /// recently prepared; the two fields are mutually exclusive.
    fn take_decoded_result(&mut self) -> Option<DecodeResult> {
        self.plain.take().or_else(|| self.deblocked.take())
    }
}

impl Source for JpegSource<'_> {
    fn info(&self) -> &JpegInfo {
        &self.info
    }

    fn prepare(
        &mut self,
        needs: Needs,
        stop: &dyn Stop,
    ) -> core::result::Result<(), At<RestoreError>> {
        stop.check()
            .map_err(|reason| at!(RestoreError::Stopped(reason)))?;
        if self.allow_coefficients && needs.coefficients() && self.coefficients.is_none() {
            match self.config.decode_coefficients(self.data, stop) {
                Ok(coeffs) => self.coefficients = Some(coeffs),
                Err(err) => return Err(self.record_error(err)),
            }
        }
        match needs.pixels() {
            Some(DecodeMode::Plain) if self.plain.is_none() => {
                // Drop any earlier deblocked frame before decoding plain pixels
                // (e.g. when `require_projection(true)` falls back to `Unchanged`)
                // so peak RAM never holds both and the retained result matches
                // the final outcome.
                self.deblocked = None;
                let cfg = self.inner_decode_config(DeblockMode::Off);
                match cfg.decode(self.data, stop) {
                    Ok(res) => self.plain = Some(res),
                    Err(err) => return Err(self.record_error(err)),
                }
            }
            Some(DecodeMode::Deblocked) if self.deblocked.is_none() => {
                // Calibrated restoration policy uses coefficient-domain Knusperli
                // deblocking at Annex-K q <= 9.5 (`DeblockMode::Auto` is pixel-domain
                // Boundary4Tap, so select Knusperli explicitly).
                self.plain = None;
                let cfg = self.inner_decode_config(DeblockMode::Knusperli);
                match cfg.decode(self.data, stop) {
                    Ok(res) => self.deblocked = Some(res),
                    Err(err) => return Err(self.record_error(err)),
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn pixels(&self, mode: DecodeMode) -> core::result::Result<EncodedRgb8<'_>, At<RestoreError>> {
        let decoded = match mode {
            DecodeMode::Deblocked => self.deblocked.as_ref(),
            _ => self.plain.as_ref(),
        }
        .ok_or_else(|| {
            at!(RestoreError::UnsupportedPixels(
                "codec pixels were not prepared"
            ))
        })?;
        let data = decoded
            .pixels_u8()
            .ok_or_else(|| at!(RestoreError::UnsupportedPixels("codec did not supply RGB8")))?;
        let width = decoded.width();
        EncodedRgb8::new(data, width, decoded.height())
    }

    fn coefficients_view(
        &self,
    ) -> core::result::Result<Option<CoefficientsView<'_>>, At<RestoreError>> {
        let Some(coefficients) = self.coefficients.as_ref() else {
            return Ok(None);
        };
        let count = coefficients.components.len().min(4);
        let mut components = Vec::with_capacity(count);
        for src in &coefficients.components[..count] {
            components.push(Component::new(
                &src.coeffs,
                src.blocks_wide,
                src.blocks_high,
                src.quant_table_idx,
                src.h_samp,
                src.v_samp,
            )?);
        }
        Ok(Some(CoefficientsView::new(
            &components,
            &coefficients.quant_tables,
        )))
    }
}

/// Minimal 1×1 4-component stub used only to obtain the canonical `zensr`
/// `Status::Unchanged(SkipReason::UnsupportedColorModel)` summary when decoding
/// raw 4-channel CMYK passthrough output.
struct CmykStubSource {
    info: JpegInfo,
    pixel: [u8; 3],
}

impl Source for CmykStubSource {
    fn info(&self) -> &JpegInfo {
        &self.info
    }

    fn prepare(
        &mut self,
        _needs: Needs,
        _stop: &dyn Stop,
    ) -> core::result::Result<(), At<RestoreError>> {
        Ok(())
    }

    fn pixels(&self, _mode: DecodeMode) -> core::result::Result<EncodedRgb8<'_>, At<RestoreError>> {
        EncodedRgb8::new(&self.pixel, 1, 1)
    }
}

fn cmyk_skip_summary(info: &JpegInfo) -> Option<Summary> {
    let stub_info = JpegInfo::new(
        Dimensions {
            width: 1,
            height: 1,
        },
        info.num_components(),
    )
    .with_encoder(info.encoder())
    .with_subsampling(info.subsampling())
    .with_quality(info.quality())
    .with_encoded_len(info.encoded_len());
    let mut stub = CmykStubSource {
        info: stub_info,
        pixel: [0; 3],
    };
    fast_restorer()
        .restore(&mut stub)
        .run()
        .ok()
        .map(|o| o.summary())
}

/// Replace the fingerprint estimate with the recorded dial where the APP15
/// `ZENJ` record is verified and the table family tells us which scale the
/// policy curves expect.
fn correct_record(probe: &mut JpegProbe) -> bool {
    let Some(e) = probe.record.as_ref().and_then(|r| r.current()).cloned() else {
        return false;
    };
    let dial = match e.quality_scale {
        DialScale::Jpegli => EncoderQuality::ApproxJpegli(e.quality),
        DialScale::Mozjpeg => {
            EncoderQuality::ApproxMozjpeg(e.quality.round().clamp(0.0, 100.0) as u8)
        }
        DialScale::Ssim2 => EncoderQuality::ApproxSsim2(e.quality),
        DialScale::Butteraugli => EncoderQuality::ApproxButteraugli(e.quality),
        _ => return false,
    };
    match e.table_source {
        TableSource::MozjpegRobidoux => {
            probe.encoder = EncoderFamily::Mozjpeg;
            probe.quality = QualityEstimate {
                value: dial.for_mozjpeg_tables() as f32,
                scale: QualityScale::MozjpegQuality,
                confidence: Confidence::Exact,
            };
            true
        }
        TableSource::Jpegli
        | TableSource::JpegliSharedChroma
        | TableSource::Zen
        | TableSource::ZenSharedChroma => {
            if matches!(probe.encoder, EncoderFamily::Unknown) {
                probe.encoder = EncoderFamily::CjpegliYcbcr;
            }
            probe.quality = QualityEstimate {
                value: dial.to_distance(),
                scale: QualityScale::ButteraugliDistance,
                confidence: Confidence::Exact,
            };
            true
        }
        _ => false,
    }
}

/// Check combined codec + `zensr` peak memory against `config.max_memory`
/// upfront before allocating pixel/coefficient buffers.
fn check_combined_memory(
    config: &DecodeConfig,
    info: &JpegInfo,
    opts: &Options,
    allow_coefficients: bool,
    grid_bytes: u64,
    output_bpp: u64,
) -> Result<()> {
    if config.max_memory == 0 || config.max_memory == u64::MAX {
        return Ok(());
    }
    let (total, _) =
        estimate_restoration_peak_bytes(info, opts, allow_coefficients, grid_bytes, output_bpp)?;
    let limit = config.max_memory;
    if total > limit {
        return Err(Error::resource_limit_exceeded(
            zencodec::errors::LimitKind::Memory,
            total,
            limit,
        ));
    }
    Ok(())
}

/// Run neural artifact restoration and construct the finished [`DecodeResult`]
/// without decoding the JPEG a second time.
pub(crate) fn run_restoration(
    config: &DecodeConfig,
    spec: Restoration,
    data: &[u8],
    stop: &dyn Stop,
    observer: Option<&dyn how_far::Pulse>,
    inbound_offers: InboundOffers<'_>,
) -> Result<DecodeResult> {
    validate_config(config, inbound_offers)?;

    stop.check()?;
    let mut probe = crate::detect::probe(data).map_err(map_probe_error)?;
    let header = config.source_header(data, stop)?;
    let info = build_jpeg_info(&mut probe, data.len());

    // 4-component CMYK/YCCK frames are always skipped by `zensr`
    // (`SkipReason::UnsupportedColorModel`). Route both raw CMYK passthrough
    // and CMYK->RGB/RGBA conversion through ordinary decoding upfront so they
    // never pay the neural memory preflight or allocate restoration buffers.
    if info.num_components() == 4 {
        let mut plain_cfg = config.clone();
        plain_cfg.restoration = None;
        let mut result = plain_cfg.decode_dyn(data, stop)?;
        result.restoration = cmyk_skip_summary(&info);
        return Ok(result);
    }

    let output_format = config.output_format.unwrap_or(PixelFormat::Rgb);
    let target_layout = if config.output_target.is_f32() {
        if !matches!(output_format, PixelFormat::Rgb | PixelFormat::Gray) {
            return Err(Error::unsupported_pixel_format(output_format));
        }
        None
    } else {
        Some(
            Layout8::from_pixel_format(output_format)
                .ok_or_else(|| Error::unsupported_pixel_format(output_format))?,
        )
    };
    let output_bpp = match target_layout {
        Some(layout) => layout.bytes_per_pixel() as u64,
        None => {
            if output_format == PixelFormat::Gray {
                4
            } else {
                12
            }
        }
    };

    // Only expose DCT coefficients for YCbCr (with component 0 carrying luma
    // and symmetric integer chroma ratios) and Gray frames. RGB and XYB frames
    // store non-YCbCr component planes, so projecting YCbCr against them would
    // be physically invalid.
    let allow_coefficients = header.color_model == ColorModel::Gray
        || (header.color_model == ColorModel::YCbCr && header.chroma != ChromaLayout::Other);

    let opts = spec.to_zensr_options(config);
    check_combined_memory(
        config,
        &info,
        &opts,
        allow_coefficients,
        header.coeff_grid_bytes,
        output_bpp,
    )?;

    let mut source = JpegSource::new(
        data,
        config,
        info,
        allow_coefficients,
        header.coeff_grid_bytes,
    );
    let mut req = fast_restorer().restore(&mut source).options(opts);
    req = match observer {
        Some(pulse) => req.pulse(pulse),
        None => req.stop(stop),
    };

    #[cfg(feature = "smart-restoration")]
    {
        req = match inbound_offers {
            InboundOffers::None => req,
            InboundOffers::Single(offer) => req.analysis_offer(offer),
            InboundOffers::Windows(offers) => req.analysis_offers(offers),
        };
    }

    #[allow(unused_mut)]
    let mut outcome = match req.run() {
        Ok(outcome) => outcome,
        Err(err) => {
            if let Some(orig) = source.take_last_error() {
                return Err(orig);
            }
            return Err(map_restore_error(err));
        }
    };
    stop.check()?;

    let summary = outcome.summary();
    #[cfg(feature = "smart-restoration")]
    let analysis_offers = outcome.take_analysis_offers();
    let repaired = outcome.into_pixels();

    let mut decoded_meta = source.take_decoded_result();
    // Free DCT coefficients and any remaining source state before allocating
    // fallback or output conversion buffers.
    drop(source);

    // When restoration declined (`Unchanged`), Gray8 (Y-plane) and float
    // targets (`SrgbF32`/`LinearF32`) must preserve the exact ordinary decode
    // rather than repacking through the RGB8 intermediate.
    if !summary.applied() && (output_format == PixelFormat::Gray || config.output_target.is_f32()) {
        drop(repaired);
        drop(decoded_meta);
        let mut plain_cfg = config.clone();
        plain_cfg.restoration = None;
        let mut result = plain_cfg.decode_dyn(data, stop)?;
        result.restoration = Some(summary);
        #[cfg(feature = "smart-restoration")]
        {
            result.analysis_offers = analysis_offers;
        }
        return Ok(result);
    }

    let (visible_w, visible_h) = (repaired.width(), repaired.height());
    let extras = decoded_meta.as_mut().and_then(DecodeResult::take_extras);
    let gain_map = decoded_meta.as_mut().and_then(DecodeResult::take_gain_map);
    let warnings = decoded_meta
        .as_ref()
        .map_or_else(Vec::new, |r| r.warnings().to_vec());

    let mut result = if let Some(target_layout) = target_layout {
        // When restoration was bypassed (`Unchanged`), reuse the plain RGB8
        // buffer decoded by `JpegSource` directly instead of re-quantizing.
        let rgb8 = match decoded_meta
            .and_then(|r| (!summary.applied()).then(|| r.into_pixels_u8()).flatten())
        {
            Some(plain) => plain,
            None => repaired.try_to_rgb8().map_err(map_restore_error)?,
        };
        drop(repaired);
        let pixels = if target_layout == Layout8::Rgb {
            rgb8
        } else {
            let npixels = visible_w as usize * visible_h as usize;
            let mut out = try_alloc_zeroed(
                npixels * target_layout.bytes_per_pixel(),
                "restored pixel layout",
            )?;
            relayout_u8(&rgb8, Layout8::Rgb, &mut out, target_layout);
            out
        };
        DecodeResult::new_u8(
            visible_w,
            visible_h,
            output_format,
            config.output_target,
            pixels,
            extras,
            warnings,
        )
    } else {
        drop(decoded_meta);
        let mut pixels = if output_format == PixelFormat::Gray {
            let npixels = visible_w as usize * visible_h as usize;
            let planes = repaired.planes();
            let (r_plane, rest) = planes.split_at(npixels);
            let (g_plane, b_plane) = rest.split_at(npixels);
            let mut gray = try_alloc_zeroed_f32(npixels, "restored gray f32")?;
            for i in 0..npixels {
                gray[i] = YCBCR_R_TO_Y * r_plane[i]
                    + YCBCR_G_TO_Y * g_plane[i]
                    + YCBCR_B_TO_Y * b_plane[i];
            }
            gray
        } else {
            repaired.try_to_rgb_f32().map_err(map_restore_error)?
        };
        drop(repaired);
        if config.output_target.is_linear() {
            crate::color::icc::srgb_to_linear_inplace(&mut pixels);
        }
        DecodeResult::new_f32(
            visible_w,
            visible_h,
            output_format,
            config.output_target,
            pixels,
            extras,
            warnings,
        )
    };

    if let Some(crop_region) = config.crop_region {
        let resolved = crop_region.resolve(visible_w, visible_h, 8)?;
        result.crop_in_place(resolved.x, resolved.y, resolved.width, resolved.height);
    }

    result.set_gain_map(gain_map);
    result.restoration = Some(summary);
    #[cfg(feature = "smart-restoration")]
    {
        result.analysis_offers = analysis_offers;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detect::record::{
        ColorFront, EncodeEntry, EncodeRecord, EncoderId, SubsamplingCode,
    };
    use crate::types::JpegMode;

    fn dummy_probe(record: Option<EncodeRecord>) -> JpegProbe {
        JpegProbe {
            encoder: EncoderFamily::Unknown,
            quality: QualityEstimate {
                value: 75.0,
                scale: QualityScale::IjgQuality,
                confidence: Confidence::Approximate,
            },
            dimensions: crate::types::Dimensions {
                width: 64,
                height: 64,
            },
            subsampling: Subsampling::S420,
            mode: JpegMode::Baseline,
            num_components: 3,
            scan_count: 1,
            dqt_tables: Vec::new(),
            record,
        }
    }

    fn make_record(
        quality_scale: DialScale,
        quality: f32,
        table_source: TableSource,
        flags: EncodeFlags,
    ) -> EncodeRecord {
        EncodeRecord {
            entries: vec![EncodeEntry {
                encoder: EncoderId::Zenjpeg,
                version: (0, 9, 1),
                quality_scale,
                quality,
                table_source,
                color_front: ColorFront::YCbCr,
                subsampling: SubsamplingCode::Quarter,
                flags,
                pre_blur: 0.0,
                dqt_crc32: 0,
            }],
            verified: true,
        }
    }

    #[test]
    fn maps_all_probe_and_restore_enums_cleanly() {
        assert!(matches!(
            map_probe_error(ProbeError::NotJpeg).kind(),
            ErrorKind::NotAJpegFile
        ));
        assert!(matches!(
            map_probe_error(ProbeError::TooShort).kind(),
            ErrorKind::TruncatedData { .. }
        ));
        assert!(matches!(
            map_probe_error(ProbeError::Truncated).kind(),
            ErrorKind::TruncatedData { .. }
        ));
        assert!(matches!(
            map_probe_error(ProbeError::NoQuantTables).kind(),
            ErrorKind::InvalidJpegData { .. }
        ));

        for fam in [
            EncoderFamily::LibjpegTurbo,
            EncoderFamily::ImageMagick,
            EncoderFamily::IjgFamily,
            EncoderFamily::Mozjpeg,
            EncoderFamily::CjpegliYcbcr,
            EncoderFamily::CjpegliXyb,
            EncoderFamily::Photoshop,
            EncoderFamily::WindowsImaging,
            EncoderFamily::Unknown,
        ] {
            let _ = map_encoder_family(fam);
        }

        for scale in [
            QualityScale::IjgQuality,
            QualityScale::MozjpegQuality,
            QualityScale::ButteraugliDistance,
            QualityScale::WindowsQuality,
        ] {
            let _ = map_quality_scale(scale);
        }

        assert_eq!(
            map_subsampling(Subsampling::S420, 1),
            zensr::Subsampling::Gray
        );
        assert_eq!(
            map_subsampling(Subsampling::S444, 3),
            zensr::Subsampling::S444
        );
        assert_eq!(
            map_subsampling(Subsampling::S422, 3),
            zensr::Subsampling::S422
        );
        assert_eq!(
            map_subsampling(Subsampling::S420, 3),
            zensr::Subsampling::S420
        );
        assert_eq!(
            map_subsampling(Subsampling::S440, 3),
            zensr::Subsampling::S440
        );

        assert!(matches!(
            map_restore_error(at!(RestoreError::Stopped(enough::StopReason::Cancelled))).kind(),
            ErrorKind::Cancelled(_)
        ));
        assert!(matches!(
            map_restore_error(at!(RestoreError::LimitExceeded {
                what: "pixels",
                requested: 200,
                limit: 100
            }))
            .kind(),
            ErrorKind::ImageTooLarge { .. }
        ));
        assert!(matches!(
            map_restore_error(at!(RestoreError::LimitExceeded {
                what: "bytes",
                requested: 200,
                limit: 100
            }))
            .kind(),
            ErrorKind::ResourceLimitExceeded { .. }
        ));
        assert!(matches!(
            map_restore_error(at!(RestoreError::OutOfMemory { requested: 64 })).kind(),
            ErrorKind::AllocationFailed { .. }
        ));
        assert!(matches!(
            map_restore_error(at!(RestoreError::InvalidInput("bad"))).kind(),
            ErrorKind::DecodeError(_)
        ));
    }

    #[test]
    fn correct_record_and_jpeg_info_cover_all_scales_and_tables() {
        let mut p_none = dummy_probe(None);
        assert!(!correct_record(&mut p_none));

        for (scale, val) in [
            (DialScale::Jpegli, 80.0),
            (DialScale::Mozjpeg, 75.0),
            (DialScale::Ssim2, 85.0),
            (DialScale::Butteraugli, 1.5),
        ] {
            let mut p_moz = dummy_probe(Some(make_record(
                scale,
                val,
                TableSource::MozjpegRobidoux,
                EncodeFlags::default(),
            )));
            assert!(correct_record(&mut p_moz));
            assert_eq!(p_moz.encoder, EncoderFamily::Mozjpeg);
            assert_eq!(p_moz.quality.scale, QualityScale::MozjpegQuality);
        }

        for tbl in [
            TableSource::Jpegli,
            TableSource::JpegliSharedChroma,
            TableSource::Zen,
            TableSource::ZenSharedChroma,
        ] {
            let mut p = dummy_probe(Some(make_record(
                DialScale::Jpegli,
                75.0,
                tbl,
                EncodeFlags(EncodeFlags::AQ),
            )));
            let info = build_jpeg_info(&mut p, 1024);
            assert_eq!(info.encoder(), zensr::EncoderFamily::CjpegliYcbcr);
            assert_eq!(info.adaptive_quantization(), Some(true));
        }

        // Known encoder stays intact when updating jpegli/zen table record.
        let mut p_known = dummy_probe(Some(make_record(
            DialScale::Butteraugli,
            2.0,
            TableSource::Zen,
            EncodeFlags::default(),
        )));
        p_known.encoder = EncoderFamily::CjpegliXyb;
        let info_known = build_jpeg_info(&mut p_known, 512);
        assert_eq!(info_known.encoder(), zensr::EncoderFamily::CjpegliXyb);
        assert_eq!(info_known.adaptive_quantization(), Some(false));

        // Unsupported DialScale and TableSource return false; build_jpeg_info
        // leaves adaptive_quantization as None when quality scale is not Butteraugli.
        let mut p_bad_scale = dummy_probe(Some(make_record(
            DialScale::ZensimA,
            80.0,
            TableSource::Zen,
            EncodeFlags::default(),
        )));
        assert!(!correct_record(&mut p_bad_scale));
        let info_bad_scale = build_jpeg_info(&mut p_bad_scale, 256);
        assert_eq!(info_bad_scale.adaptive_quantization(), None);

        let mut p_bad_tbl = dummy_probe(Some(make_record(
            DialScale::Jpegli,
            80.0,
            TableSource::Custom,
            EncodeFlags::default(),
        )));
        assert!(!correct_record(&mut p_bad_tbl));
        let info_bad_tbl = build_jpeg_info(&mut p_bad_tbl, 256);
        assert_eq!(info_bad_tbl.adaptive_quantization(), None);
    }

    #[test]
    fn limits_parallelism_and_source_error_paths() {
        let cfg_unlim = DecodeConfig::new().max_pixels(0).max_memory(u64::MAX);
        let lim = limits_from_config(&cfg_unlim);
        assert_eq!(lim.max_pixels(), None);
        assert_eq!(lim.max_bytes(), None);
        let info = JpegInfo::new(
            Dimensions {
                width: 8,
                height: 8,
            },
            3,
        );
        let opts = Restoration::fast().to_zensr_options(&cfg_unlim);
        let tuned = core::hint::black_box(Restoration::fast())
            .intent(core::hint::black_box(Intent::Conservative))
            .require_projection(core::hint::black_box(true));
        assert_eq!(tuned.intent, Intent::Conservative);
        assert!(tuned.require_projection);
        let cfg_rest = DecodeConfig::new().restoration(tuned);
        assert_eq!(cfg_rest.get_restoration(), Some(tuned));
        #[cfg(feature = "smart-restoration")]
        {
            let smart = core::hint::black_box(Restoration::smart())
                .intent(core::hint::black_box(Intent::Conservative));
            assert!(smart.is_smart());
            assert_eq!(smart.intent, Intent::Conservative);
        }
        let mut dummy_res = DecodeResult::new_u8(
            1,
            1,
            PixelFormat::Rgb,
            OutputTarget::Srgb8,
            alloc::vec![0, 0, 0],
            None,
            Vec::new(),
        );
        assert!(core::hint::black_box(&dummy_res).restoration().is_none());
        #[cfg(feature = "smart-restoration")]
        {
            assert!(
                core::hint::black_box(&dummy_res)
                    .analysis_offers()
                    .is_empty()
            );
            assert!(
                core::hint::black_box(&mut dummy_res)
                    .take_analysis_offers()
                    .is_empty()
            );
        }
        assert!(check_combined_memory(&cfg_unlim, &info, &opts, true, 768, 3).is_ok());
        assert!(check_combined_memory(&cfg_unlim, &info, &opts, false, 768, 12).is_ok());

        let cfg_lim = DecodeConfig::new().max_pixels(500).max_memory(4096);
        let lim2 = limits_from_config(&cfg_lim);
        assert_eq!(lim2.max_pixels(), Some(500));
        assert_eq!(lim2.max_bytes(), Some(4096));

        assert_eq!(parallelism_from_config(0), Parallelism::Auto);
        assert_eq!(parallelism_from_config(1), Parallelism::Single);
        assert_eq!(
            parallelism_from_config(3),
            Parallelism::Fixed(core::num::NonZeroUsize::new(3).unwrap())
        );

        let mut src = JpegSource::new(b"not a jpeg", &DecodeConfig::new(), info, true, 768);
        assert!(src.pixels(DecodeMode::Plain).is_err());
        assert!(src.pixels(DecodeMode::Deblocked).is_err());
        assert!(src.coefficients_view().unwrap().is_none());

        // record_error maps Cancelled -> Stopped and decode error -> Source + last_error.
        let cancel_err = src.record_error(Error::cancelled());
        assert!(matches!(cancel_err.error(), RestoreError::Stopped(_)));
        let dec_err = src.record_error(Error::not_a_jpeg_file());
        assert!(matches!(dec_err.error(), RestoreError::Source(_)));
        assert!(matches!(
            src.take_last_error().unwrap().kind(),
            ErrorKind::NotAJpegFile
        ));

        // Cancelled stop triggers early return in prepare().
        struct AlwaysCancel;
        impl Stop for AlwaysCancel {
            fn check(&self) -> core::result::Result<(), enough::StopReason> {
                Err(enough::StopReason::Cancelled)
            }
        }
        assert!(
            src.prepare(Needs::pixels_only(DecodeMode::Plain), &AlwaysCancel)
                .is_err()
        );

        // Corrupt bytes fail during prepare(coefficients / plain / deblocked).
        let needs_all = Needs::pixels_and_coefficients(DecodeMode::Plain);
        assert!(src.prepare(needs_all, &enough::Unstoppable).is_err());
        let needs_plain = Needs::pixels_only(DecodeMode::Plain);
        assert!(src.prepare(needs_plain, &enough::Unstoppable).is_err());
        let needs_deb = Needs::pixels_only(DecodeMode::Deblocked);
        assert!(src.prepare(needs_deb, &enough::Unstoppable).is_err());

        // Calling prepare(Deblocked) when deblocked is already populated is a no-op,
        // and non-u8 DecodeResult inside plain triggers UnsupportedPixels.
        src.deblocked = Some(DecodeResult::new_f32(
            1,
            1,
            PixelFormat::Rgb,
            OutputTarget::SrgbF32,
            vec![0.0, 0.0, 0.0],
            None,
            Vec::new(),
        ));
        assert!(
            src.prepare(
                Needs::pixels_only(DecodeMode::Deblocked),
                &enough::Unstoppable
            )
            .is_ok()
        );
        assert!(src.pixels(DecodeMode::Deblocked).is_err());
    }
}
