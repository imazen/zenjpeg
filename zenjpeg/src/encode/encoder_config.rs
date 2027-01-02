//! Encoder configuration for v2 API.

use super::byte_encoders::{BytesEncoder, RgbEncoder, YCbCrPlanarEncoder};
use super::encoder_types::{
    AqMode, ChromaSubsampling, ColorMode, DownsamplingMethod, HuffmanStrategy, PixelLayout,
    ProgressiveScanMode, QYbrIccProfile, QYbrSubsampling, Quality, QuantTableConfig, TinyFileMode,
    XybSubsampling,
};
use super::trellis::TrellisConfig;
use crate::error::Result;
use crate::types::EdgePaddingConfig;
use alloc::sync::Arc;

/// Boundary-continuity refinement mode (see [`EncoderConfig::boundary_rd`]).
///
/// Controls the optional post-quantization refinement from issue #91 that
/// reduces visible 8×8 block-seam artifacts. Off by default.
///
/// This enum is `#[non_exhaustive]`: a future `Auto` variant is tracked
/// in [issue #103], which will pair boundary-RD preset selection with an
/// in-house image content analyzer. Until that lands, callers supply a
/// [`BoundaryRdConfig`] directly via `On(...)`.
///
/// [issue #103]: https://github.com/imazen/zenjpeg/issues/103
#[cfg(feature = "__boundary-rd")]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub enum BoundaryRd {
    /// Refinement disabled. Default. Output is byte-identical to the
    /// feature-off build; the module stays entirely out of the hot path.
    #[default]
    Off,
    /// Refinement enabled with the supplied config.
    ///
    /// For unknown content, `BoundaryRd::On(BoundaryRdConfig::default())`
    /// is the documented best-we-know entry point. For per-class tuning
    /// before an automatic classifier ships (see [issue #103]), consult
    /// the committed BD-rate evidence under `benchmarks/boundary_rd/`
    /// and construct a [`BoundaryRdConfig`] via its composable sub-configs
    /// (`SeamPenalty`, `RetryPolicy`, `NeighborScope`).
    ///
    /// [issue #103]: https://github.com/imazen/zenjpeg/issues/103
    On(BoundaryRdConfig),
}

/// Seam-continuity distortion weighting for boundary-RD.
///
/// Controls the strength and trigger threshold of the D_b term added to
/// the per-block rate-distortion score when evaluating whether to retry
/// a quantization with a shrunken AQ strength.
///
/// # Adaptive scaling (experimental)
///
/// When [`Self::with_drift_gain`] or [`Self::with_retry_beta`] is set to
/// non-default values, α is scaled per retry candidate based on:
/// - how much the candidate's coefficients have drifted from the
///   baseline (default) quantization (via `drift_gain`), and
/// - how many retries have run already (via `retry_beta`).
///
/// This exists because empirical measurement on the step-5 jpegli+BD-RD
/// sweep showed ~20% of matched configs where BD-RD spent bits and
/// got a WORSE butteraugli score despite an SSIM2 improvement. Per-block
/// instrumentation (`__bdrd-trace`) found those configs have directional
/// (median anisotropy 0.20 vs 0.05 on productive controls,
/// Mann-Whitney p=0.006). The adaptive gates let each retry's cost
/// reflect how far the candidate has drifted from baseline, which
/// suppresses the accumulating-drift tail without the algorithm needing
/// to reason globally. See `SeamPenalty::adaptive_alpha_for` in the
/// strip processor for the exact formula.
///
/// Defaults are `0.0` / `1.0` — the adaptive gates are no-ops, keeping
/// output bit-identical to the non-adaptive path.
#[cfg(feature = "__boundary-rd")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SeamPenalty {
    /// Seam-jump weight in the D_b term. Larger → more aggressive
    /// penalty on cross-seam gradient mismatch. Default `2.0`.
    alpha: f32,
    /// D_b trigger threshold, expressed as a multiplier of per-block AC
    /// DCT energy. A block only triggers refinement if its D_b exceeds
    /// `threshold * ac_energy`. Default `0.02`.
    threshold: f32,
    /// Per-candidate α scaling by coefficient drift (L1 of the zigzag
    /// delta between the candidate and the baseline quantization,
    /// normalized by DCT block size 64). `0.0` disables the drift
    /// penalty, which is the default.
    drift_gain: f32,
    /// Per-retry α scaling: `α_k = α_0 × retry_beta^k` (k = retries
    /// completed so far). `1.0` disables, which is the default. Values
    /// `> 1.0` make later retries pay a stiffer seam penalty.
    retry_beta: f32,
}

#[cfg(feature = "__boundary-rd")]
impl Default for SeamPenalty {
    fn default() -> Self {
        Self {
            alpha: 2.0,
            threshold: 0.02,
            drift_gain: 0.0,
            retry_beta: 1.0,
        }
    }
}

#[cfg(feature = "__boundary-rd")]
impl SeamPenalty {
    /// Construct a seam penalty with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Seam-jump weight (`α`) in the D_b term.
    #[must_use]
    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Trigger threshold, as a multiplier of per-block AC DCT energy.
    #[must_use]
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Set the seam-jump weight (`α`). Typical range `[0.5, 4.0]`.
    #[must_use]
    pub fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the trigger threshold, as a multiplier of per-block AC DCT
    /// energy. Typical range `[0.01, 0.2]`.
    #[must_use]
    pub fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold;
        self
    }

    /// Drift gain (experimental). See [`SeamPenalty`] struct docs for
    /// background. `0.0` disables the drift penalty (the default).
    /// Typical productive range `[1.0, 8.0]` once enabled.
    #[must_use]
    pub fn with_drift_gain(mut self, drift_gain: f32) -> Self {
        self.drift_gain = drift_gain.max(0.0);
        self
    }

    /// Per-retry α multiplier (experimental). See [`SeamPenalty`] struct
    /// docs. `1.0` disables (the default). Typical productive range
    /// `[1.05, 1.50]`.
    #[must_use]
    pub fn with_retry_beta(mut self, retry_beta: f32) -> Self {
        self.retry_beta = retry_beta.max(1.0);
        self
    }

    /// Read the drift gain.
    #[must_use]
    pub fn drift_gain(&self) -> f32 {
        self.drift_gain
    }

    /// Read the per-retry β.
    #[must_use]
    pub fn retry_beta(&self) -> f32 {
        self.retry_beta
    }
}

/// Retry policy for boundary-RD refinement.
///
/// When a block's seam penalty exceeds [`SeamPenalty::threshold`], the
/// encoder may retry quantization with a shrunken AQ strength. This
/// struct controls how many retries are attempted and by how much the
/// AQ strength shrinks per retry.
///
/// A companion `zero_bias_shrink` knob was evaluated and removed
/// (2026-04-21). Over 2240 encodes across 40 stratified images and
/// 6 configs, the per-image Pareto rule (strict improvement on one
/// of bytes/SSIM2 without regression on the other) triggered on a
/// single image, far below the 70 % bar for keeping the knob. See
/// `benchmarks/boundary_rd/zero_bias_targeted/` for the evidence.
#[cfg(feature = "__boundary-rd")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct RetryPolicy {
    /// AQ-strength multiplier applied on each retry. Must be in
    /// `(0, 1]`. Smaller values (e.g. `0.25`) shrink more aggressively;
    /// `1.0` disables shrinkage (retries pick the same result).
    /// Default `0.5`.
    shrink: f32,
    /// Maximum number of retries per triggered block. `0` disables
    /// retry (the first quantization is always accepted). Default `2`.
    max_retries: u8,
}

#[cfg(feature = "__boundary-rd")]
impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            shrink: 0.5,
            max_retries: 2,
        }
    }
}

#[cfg(feature = "__boundary-rd")]
impl RetryPolicy {
    /// Construct a retry policy with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// AQ-strength shrink multiplier per retry.
    #[must_use]
    pub fn shrink(&self) -> f32 {
        self.shrink
    }

    /// Maximum number of retries per triggered block.
    #[must_use]
    pub fn max_retries(&self) -> u8 {
        self.max_retries
    }

    /// Set the AQ-strength shrink multiplier. Must be in `(0, 1]`.
    #[must_use]
    pub fn with_shrink(mut self, shrink: f32) -> Self {
        self.shrink = shrink;
        self
    }

    /// Set the maximum number of retries per triggered block.
    #[must_use]
    pub fn with_max_retries(mut self, max_retries: u8) -> Self {
        self.max_retries = max_retries;
        self
    }
}

/// Which neighbor edges the D_b seam-continuity term considers.
///
/// Left-only is the cheapest (no inter-iMCU buffer needed). Left-and-above
/// adds the top-edge term and requires a per-column cache of the committed
/// bottom-edge row from the iMCU above — one extra `blocks_w × 16 f32`
/// buffer.
#[cfg(feature = "__boundary-rd")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum NeighborScope {
    /// Consider only the left-neighbor's committed right-edge column.
    LeftOnly,
    /// Consider both the left-neighbor's right edge and the
    /// above-neighbor's committed bottom edge. Adds one inter-iMCU buffer.
    #[default]
    LeftAndAbove,
}

#[cfg(feature = "__boundary-rd")]
impl NeighborScope {
    /// Whether this scope includes the above-neighbor term.
    #[must_use]
    pub const fn includes_above(self) -> bool {
        matches!(self, Self::LeftAndAbove)
    }
}

/// Boundary-RD parameters.
///
/// Passed via [`BoundaryRd::On`] when enabling the feature.
/// `BoundaryRdConfig::default()` is the tuned "best-we-know for unknown
/// content" setting, retuned from the low-Q full-grid sweep
/// (`benchmarks/boundary_rd/low_q_full/` and
/// `benchmarks/boundary_rd/default_rationale_2026-04-21.md`).
///
/// # Composable structure
///
/// The config is composed of three `#[non_exhaustive]` sub-configs:
///
/// - [`SeamPenalty`] — `alpha` + `threshold`
/// - [`RetryPolicy`] — `shrink` + `max_retries`
/// - [`NeighborScope`] — left-only vs left-and-above
///
/// Builder methods come in three layers. For the common "tweak one knob
/// off the default" case, the direct accessors like
/// [`with_alpha`](Self::with_alpha) / [`with_threshold`](Self::with_threshold)
/// / [`with_shrink`](Self::with_shrink) /
/// [`with_max_retries`](Self::with_max_retries) / [`with_above`](Self::with_above)
/// preserve the one-liner ergonomics of a flat struct. For structured
/// construction, use the sub-config setters
/// [`with_seam`](Self::with_seam) / [`with_retry`](Self::with_retry) /
/// [`with_neighbors`](Self::with_neighbors).
///
/// Automatic per-image-class preset selection is deferred to [issue #103],
/// which will introduce an in-house image-content analyzer. Until then,
/// callers who want per-class tuning should supply values informed by
/// the committed evidence under `benchmarks/boundary_rd/`.
///
/// [issue #103]: https://github.com/imazen/zenjpeg/issues/103
/// Retuned 2026-04-21 from the low-Q full-grid sweep. Composed defaults:
/// `SeamPenalty { alpha=2.0, threshold=0.02 }`, `RetryPolicy { shrink=0.5,
/// max_retries=2 }`, `NeighborScope::LeftAndAbove`. Strictly dominates the
/// prior default (alpha=1.0, t=0.05, above=false) on BBS BD-rate across
/// every (class_bucket, q_range) cell in
/// `benchmarks/boundary_rd/low_q_full/per_class_per_q.csv`. Slight SSIM2
/// cost (+0.17 to +0.20 pts BD-rate) at low Q is accepted in exchange for
/// the larger BBS gain; at mid+high Q the tradeoff is strictly Pareto.
#[cfg(feature = "__boundary-rd")]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct BoundaryRdConfig {
    seam: SeamPenalty,
    retry: RetryPolicy,
    neighbors: NeighborScope,
}

#[cfg(feature = "__boundary-rd")]
impl BoundaryRdConfig {
    /// Construct a config with all defaults (the currently-tuned
    /// best-we-know values — see [`BoundaryRdConfig::default`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    // ── Sub-config getters ──

    /// Seam-penalty weighting ([`SeamPenalty`]).
    #[must_use]
    pub fn seam(&self) -> SeamPenalty {
        self.seam
    }

    /// Retry policy ([`RetryPolicy`]).
    #[must_use]
    pub fn retry(&self) -> RetryPolicy {
        self.retry
    }

    /// Neighbor scope for the D_b term ([`NeighborScope`]).
    #[must_use]
    pub fn neighbors(&self) -> NeighborScope {
        self.neighbors
    }

    // ── Sub-config setters (structured) ──

    /// Replace the seam-penalty sub-config.
    #[must_use]
    pub fn with_seam(mut self, seam: SeamPenalty) -> Self {
        self.seam = seam;
        self
    }

    /// Replace the retry-policy sub-config.
    #[must_use]
    pub fn with_retry(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }

    /// Replace the neighbor scope.
    #[must_use]
    pub fn with_neighbors(mut self, neighbors: NeighborScope) -> Self {
        self.neighbors = neighbors;
        self
    }

    // ── Convenience single-knob setters (preserve flat-struct ergonomics) ──

    /// Set the seam-penalty α (see [`SeamPenalty::with_alpha`]).
    #[must_use]
    pub fn with_alpha(self, alpha: f32) -> Self {
        self.with_seam(self.seam.with_alpha(alpha))
    }

    /// Set the seam-penalty trigger threshold
    /// (see [`SeamPenalty::with_threshold`]).
    #[must_use]
    pub fn with_threshold(self, threshold: f32) -> Self {
        self.with_seam(self.seam.with_threshold(threshold))
    }

    /// Set the retry AQ-strength shrink multiplier
    /// (see [`RetryPolicy::with_shrink`]).
    #[must_use]
    pub fn with_shrink(self, shrink: f32) -> Self {
        self.with_retry(self.retry.with_shrink(shrink))
    }

    /// Set the retry cap (see [`RetryPolicy::with_max_retries`]).
    #[must_use]
    pub fn with_max_retries(self, max_retries: u8) -> Self {
        self.with_retry(self.retry.with_max_retries(max_retries))
    }

    /// Enable or disable the above-neighbor term.
    /// `true` → [`NeighborScope::LeftAndAbove`];
    /// `false` → [`NeighborScope::LeftOnly`].
    #[must_use]
    pub fn with_above(self, enable: bool) -> Self {
        self.with_neighbors(if enable {
            NeighborScope::LeftAndAbove
        } else {
            NeighborScope::LeftOnly
        })
    }

    /// Flat view of the resolved parameters, for internal dispatch into
    /// the strip processor. This is the canonical "public → internal"
    /// boundary for boundary-RD knobs.
    pub(crate) fn resolved_flat(&self) -> super::strip::BoundaryRdFlat {
        super::strip::BoundaryRdFlat {
            alpha: self.seam.alpha,
            threshold: self.seam.threshold,
            shrink: self.retry.shrink,
            max_retries: self.retry.max_retries,
            above: self.neighbors.includes_above(),
            drift_gain: self.seam.drift_gain,
            retry_beta: self.seam.retry_beta,
        }
    }
}

/// JPEG encoder configuration. Dimension-independent, reusable across images.
#[derive(Clone, Debug)]
pub struct EncoderConfig {
    pub(crate) quality: Quality,
    /// Quantization table configuration (source, chroma layout, custom tables).
    /// Replaces the old `tables` + `separate_chroma_tables` + `quant_source` triple.
    pub(crate) quant_table_config: QuantTableConfig,
    /// Scan mode (baseline vs progressive, with script strategy).
    /// Replaces the old `progressive` + `scan_strategy` pair.
    pub(crate) scan_mode: ProgressiveScanMode,
    pub(crate) huffman: HuffmanStrategy,
    pub(crate) color_mode: ColorMode,
    pub(crate) downsampling_method: DownsamplingMethod,
    /// Restart marker interval in MCU rows (0 = disabled, default = 4).
    ///
    /// An MCU row is one row of Minimum Coded Units: 8 pixels tall for 4:4:4,
    /// 16 pixels tall for 4:2:0/4:2:2. Resolved to an exact MCU count at
    /// encode time when image dimensions are known.
    ///
    /// Restart markers enable parallel decoding and error recovery with
    /// negligible compression overhead when row-aligned (+0.04% at 4 rows).
    pub(crate) restart_mcu_rows: u16,
    pub(crate) exact_restart_mcu_rows: Option<u16>,
    /// Force restart marker emission in progressive mode.
    ///
    /// Progressive mode normally suppresses restart markers entirely — they
    /// provide no benefit (progressive decode is inherently multi-pass, so
    /// per-segment parallel decode is impossible) but cost ~10% in overhead
    /// from RST pairs + byte-alignment padding + DC prediction resets.
    ///
    /// Set this to `true` only when you specifically need RST markers in a
    /// progressive stream — e.g. test scaffolding that exercises decoder
    /// resync paths, or interop with decoders that expect them.
    pub(crate) force_restart_markers: bool,
    pub(crate) edge_padding: EdgePaddingConfig,
    /// Parallel encoding configuration (requires `parallel` feature)
    #[cfg(feature = "parallel")]
    pub(crate) parallel: Option<super::encoder_types::ParallelEncoding>,
    /// Enable overshoot deringing (on by default).
    pub(crate) deringing: bool,
    /// Enable adaptive quantization. On by default.
    /// When disabled, AQ computation is skipped entirely and all blocks
    /// receive neutral AQ strength (0.0).
    pub(crate) aq_enabled: bool,
    /// Adaptive quantization tuning profile (`AqMode::Zen` default vs exact `AqMode::Jpegli`).
    pub(crate) aq_mode: AqMode,
    /// Allow 16-bit quantization tables (extended JPEG, SOF1).
    /// When false, quant values are clamped to 255 for baseline compatibility.
    pub(crate) allow_16bit_quant_tables: bool,
    /// Trellis quantization configuration (mozjpeg-compatible API).
    /// When Some, enables trellis quantization for rate-distortion optimization.
    pub(crate) trellis: Option<TrellisConfig>,
    /// Internal empirical/perceptual trellis RDO mode (set by hybrid presets & `auto_optimize`).
    pub(crate) trellis_rdo: super::trellis::TrellisRdoMode,
    /// Prepared segments for injection (EXIF, XMP, ICC, etc.) and MPF secondary images.
    // Cloning a config to override its segments must not copy discarded MPF payloads.
    pub(crate) segments: Option<Arc<super::extras::EncoderSegments>>,
    /// Gaussian blur sigma applied before encoding (0.0 = disabled).
    ///
    /// A mild blur (σ=0.4) before JPEG encoding reduces file size ~5% with
    /// negligible perceptual quality loss. Only applies to u8 RGB/RGBA input.
    pub(crate) pre_blur: f32,
    /// Emit the APP15 `ZENJ` encoder parameter record (zenjpeg#189). On by
    /// default; tens of bytes. See [`crate::detect::record`].
    pub(crate) encode_record: bool,
    /// Prior generations to carry in the record (recompression hands the
    /// source's chain through); this encode's entry is appended.
    #[cfg(feature = "metadata")]
    pub(crate) record_history: Vec<crate::detect::record::EncodeEntry>,
    /// Tiny-file optimizations for small images.
    ///
    /// See [`TinyFileMode`] for details. Defaults to [`TinyFileMode::Auto`],
    /// which activates the optimizations (shared Huffman tables etc.) when
    /// the image pixel count falls below the heuristic's threshold.
    pub(crate) tiny_file_mode: TinyFileMode,
    /// Embedded ICC profile selection for QYbr output (default: [`QYbrIccProfile::Auto`]).
    pub(crate) qybr_icc_profile: QYbrIccProfile,
    /// Whether the caller explicitly chose a Huffman strategy via `.huffman(...)`.
    /// Prevents subsequent `.progressive(true)` / `.auto_optimize(true)` calls
    /// from silently overwriting an explicit `HuffmanStrategy::Fixed` or custom table.
    pub(crate) explicit_huffman: bool,
    /// Boundary-continuity refinement mode (issue #91 / PR #102).
    ///
    /// Only present when the crate is built with `--features __boundary-rd`.
    /// The default is [`BoundaryRd::Off`]; the feature-on default build is
    /// byte-identical to a feature-off build.
    #[cfg(feature = "__boundary-rd")]
    pub(crate) boundary_rd_mode: BoundaryRd,
}

// Note: No Default impl - quality and color mode are required via constructors

impl EncoderConfig {
    /// Create a YCbCr encoder configuration.
    ///
    /// YCbCr is the standard JPEG color space, compatible with all decoders.
    ///
    /// # Arguments
    /// - `quality`: Quality level (0-100 for jpegli scale, or use `Quality::*` variants)
    /// - `subsampling`: Chroma subsampling mode
    ///   - `ChromaSubsampling::None` (4:4:4) - best quality, larger files
    ///   - `ChromaSubsampling::Quarter` (4:2:0) - good compression, smaller files
    ///   - `ChromaSubsampling::HalfHorizontal` (4:2:2) - horizontal only
    ///   - `ChromaSubsampling::HalfVertical` (4:4:0) - vertical only
    ///
    /// # Example
    /// ```ignore
    /// use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling};
    ///
    /// let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
    ///     .progressive(true);
    /// ```
    #[must_use]
    pub fn ycbcr(quality: impl Into<Quality>, subsampling: ChromaSubsampling) -> Self {
        Self {
            quality: quality.into(),
            color_mode: ColorMode::YCbCr { subsampling },
            ..Self::default_internal()
        }
    }

    /// Create an XYB encoder configuration.
    ///
    /// XYB is a perceptual color space that can achieve better quality at the same
    /// file size for some images. The B (blue-yellow) channel can optionally be
    /// subsampled since it's less perceptually important.
    ///
    /// # Arguments
    /// - `quality`: Quality level (0-100 for jpegli scale, or use `Quality::*` variants)
    /// - `b_subsampling`: B channel subsampling
    ///   - `XybSubsampling::Full` - all channels at full resolution
    ///   - `XybSubsampling::BQuarter` - B channel at quarter resolution (default, recommended)
    ///
    /// # Notes
    /// - Requires linear RGB input (f32 or u16 pixel formats)
    /// - Keeps linear f32 samples above 1.0 up to 256; larger values,
    ///   infinity included, encode as 256 so coefficients stay in range
    /// - Embeds an ICC profile for proper color reproduction
    /// - Not all decoders support XYB JPEGs correctly
    ///
    /// # Example
    /// ```ignore
    /// use zenjpeg::encoder::{EncoderConfig, XybSubsampling};
    ///
    /// let config = EncoderConfig::xyb(85, XybSubsampling::BQuarter)
    ///     .progressive(true);
    /// ```
    #[must_use]
    pub fn xyb(quality: impl Into<Quality>, b_subsampling: XybSubsampling) -> Self {
        Self {
            quality: quality.into(),
            color_mode: ColorMode::Xyb {
                subsampling: b_subsampling,
            },
            // XYB doesn't need 16-bit quant tables (values >255 quantize to zero
            // anyway). SOF1 is forced separately via force_sof1 for DC categories.
            allow_16bit_quant_tables: false,
            ..Self::default_internal()
        }
    }

    /// Create a QYbr constant-luminance opponent encoder configuration.
    ///
    /// QYbr codes sRGB into `[Y_cl, Rg, By]` in a standard 8-bit baseline or
    /// progressive JPEG (`APP14 transform=0`, component IDs `'R','G','B'`) with
    /// an embedded sRGB QYbr ICC v4 profile so external CMS-aware decoders
    /// reproduce accurate sRGB while zenjpeg decodes directly in SIMD.
    #[must_use]
    pub fn qybr(quality: impl Into<Quality>, by_subsampling: QYbrSubsampling) -> Self {
        Self {
            quality: quality.into(),
            color_mode: ColorMode::QYbr {
                subsampling: by_subsampling,
            },
            allow_16bit_quant_tables: false,
            ..Self::default_internal()
        }
    }

    /// Create a grayscale encoder configuration.
    ///
    /// Only the luminance channel is encoded. Works with any input format;
    /// color inputs are converted to grayscale.
    ///
    /// # Arguments
    /// - `quality`: Quality level (0-100 for jpegli scale, or use `Quality::*` variants)
    ///
    /// # Example
    /// ```ignore
    /// use zenjpeg::encoder::EncoderConfig;
    ///
    /// let config = EncoderConfig::grayscale(85)
    ///     .progressive(true);
    /// ```
    #[must_use]
    pub fn grayscale(quality: impl Into<Quality>) -> Self {
        Self {
            quality: quality.into(),
            color_mode: ColorMode::Grayscale,
            ..Self::default_internal()
        }
    }

    /// Create an RGB passthrough encoder configuration (no color transform).
    ///
    /// Channels are stored verbatim as JPEG components R, G, B — no
    /// RGB→YCbCr matrix and no chroma subsampling (always 4:4:4), so the
    /// only loss is DCT quantization per channel. The file signals RGB via
    /// component IDs 'R','G','B' and an Adobe APP14 marker with
    /// transform=0; libjpeg-family decoders (and zenjpeg's own decoder)
    /// return the channels unmixed.
    ///
    /// Use this for images whose channels carry independent information
    /// (e.g. fluorescence microscopy stains packed into R/G/B), where
    /// cross-channel artifacts from a color transform are unacceptable.
    /// For natural photos, [`ycbcr`](Self::ycbcr) compresses substantially
    /// better at the same quality.
    ///
    /// Matches C++ jpegli / libjpeg `JCS_RGB` behavior: a single shared
    /// quantization table (ITU-T T.81 Annex K luminance, linearly scaled
    /// from `quality`) and a single shared Huffman table pair for all
    /// three components. Adaptive quantization uses the G channel as the
    /// luma proxy (as jpegli does); deringing does not apply.
    ///
    /// Requires an 8-bit RGB-family input layout (RGB, RGBA, BGR, BGRA,
    /// BGRX — alpha/padding bytes are ignored).
    ///
    /// # Example
    /// ```ignore
    /// use zenjpeg::encoder::EncoderConfig;
    ///
    /// let config = EncoderConfig::rgb(90);
    /// ```
    #[must_use]
    pub fn rgb(quality: impl Into<Quality>) -> Self {
        Self {
            quality: quality.into(),
            color_mode: ColorMode::Rgb,
            quant_table_config: QuantTableConfig::Jpegli {
                chroma_distance_scales: [1.0, 1.0],
            },
            aq_mode: AqMode::Jpegli,
            trellis: None,
            trellis_rdo: super::trellis::TrellisRdoMode::Legacy,
            ..Self::default_internal()
        }
    }

    /// Create a 4-component CMYK passthrough encoder configuration (no color
    /// transform).
    ///
    /// Channels are stored verbatim as 4 JPEG components (`1, 2, 3, 4`) at
    /// 4:4:4 sampling with an Adobe `APP14` marker (`transform = 0`, no JFIF
    /// `APP0`) and a single shared ITU-T T.81 Annex-K quantization table,
    /// matching `libjpeg` `JCS_CMYK`.
    ///
    /// Requires [`PixelLayout::Cmyk8`] input in Adobe-inverted polarity
    /// (`0` = 100% ink, `255` = 0% ink), matching [`PixelFormat::Cmyk`](crate::decoder::PixelFormat::Cmyk).
    ///
    /// # Example
    /// ```ignore
    /// use zenjpeg::encoder::{EncoderConfig, PixelLayout};
    ///
    /// let config = EncoderConfig::cmyk(90);
    /// let jpeg = config.encode_bytes(&cmyk_bytes, width, height, PixelLayout::Cmyk8)?;
    /// ```
    #[must_use]
    pub fn cmyk(quality: impl Into<Quality>) -> Self {
        Self {
            quality: quality.into(),
            color_mode: ColorMode::Cmyk,
            quant_table_config: QuantTableConfig::Jpegli {
                chroma_distance_scales: [1.0, 1.0],
            },
            aq_enabled: false,
            aq_mode: AqMode::Jpegli,
            trellis: None,
            trellis_rdo: super::trellis::TrellisRdoMode::Legacy,
            ..Self::default_internal()
        }
    }

    /// Create a 4-component YCCK encoder configuration.
    ///
    /// Converts Adobe-inverted `(C, M, Y)` to `(R' = 255 - C, G' = 255 - M,
    /// B' = 255 - Y)` and applies full-range BT.601 RGB→YCbCr while passing
    /// `K` verbatim as component 4, emitting an Adobe `APP14` marker
    /// (`transform = 2`, no JFIF `APP0`), matching `libjpeg` `JCS_YCCK`.
    ///
    /// `Y` (component 1) and `K` (component 4) share the configured full
    /// sampling factors and luma tables; `Cb` (component 2) and `Cr`
    /// (component 3) use `1×1` sampling and chroma tables.
    ///
    /// Requires [`PixelLayout::Cmyk8`] input in Adobe-inverted polarity
    /// (`0` = 100% ink, `255` = 0% ink).
    ///
    /// # Example
    /// ```ignore
    /// use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout};
    ///
    /// let config = EncoderConfig::ycck(90, ChromaSubsampling::Quarter);
    /// let jpeg = config.encode_bytes(&cmyk_bytes, width, height, PixelLayout::Cmyk8)?;
    /// ```
    #[must_use]
    pub fn ycck(quality: impl Into<Quality>, subsampling: ChromaSubsampling) -> Self {
        Self {
            quality: quality.into(),
            color_mode: ColorMode::Ycck { subsampling },
            aq_enabled: false,
            trellis: None,
            trellis_rdo: super::trellis::TrellisRdoMode::Legacy,
            ..Self::default_internal()
        }
    }

    /// Create a YCbCr encoder with effort-based defaults.
    ///
    /// Combines quality, subsampling, and an [`Effort`] level into a single call.
    /// The effort level maps to an [`OptimizationPreset`] that configures
    /// progressive mode, trellis, AQ, scan strategy, and deringing.
    ///
    #[doc(hidden)]
    #[must_use]
    pub fn ycbcr_effort(
        quality: impl Into<Quality>,
        subsampling: ChromaSubsampling,
        effort: super::encoder_types::Effort,
    ) -> Self {
        Self::ycbcr(quality, subsampling).optimization(effort.to_preset())
    }

    #[doc(hidden)]
    #[must_use]
    pub fn xyb_effort(
        quality: impl Into<Quality>,
        b_subsampling: XybSubsampling,
        effort: super::encoder_types::Effort,
    ) -> Self {
        Self::xyb(quality, b_subsampling).optimization(effort.to_preset())
    }

    #[doc(hidden)]
    #[must_use]
    pub fn qybr_effort(
        quality: impl Into<Quality>,
        by_subsampling: QYbrSubsampling,
        effort: super::encoder_types::Effort,
    ) -> Self {
        Self::qybr(quality, by_subsampling).optimization(effort.to_preset())
    }

    #[doc(hidden)]
    #[must_use]
    pub fn grayscale_effort(
        quality: impl Into<Quality>,
        effort: super::encoder_types::Effort,
    ) -> Self {
        Self::grayscale(quality).optimization(effort.to_preset())
    }

    /// Internal default for non-required fields only.
    ///
    /// Uses optimal zenjpeg defaults: `QuantTableConfig::Zen`, `AqMode::Zen`,
    /// progressive scans, optimized Huffman tables, and `EmpiricalFast` trellis
    /// quantization (equivalent to `OptimizationPreset::HybridProgressive`).
    /// For fast non-trellis encoding use `OptimizationPreset::ZenBaseline` or
    /// `ZenProgressive`; for exact C++ jpegli parity use `JpegliBaseline` or
    /// `JpegliProgressive`.
    fn default_internal() -> Self {
        Self {
            quality: Quality::default(),
            quant_table_config: QuantTableConfig::default(), // Zen, 3 tables
            scan_mode: ProgressiveScanMode::Progressive,     // Progressive gives 3-7% smaller
            huffman: HuffmanStrategy::Optimize,
            color_mode: ColorMode::default(),
            downsampling_method: DownsamplingMethod::default(),
            restart_mcu_rows: 4,
            exact_restart_mcu_rows: None,
            force_restart_markers: false,
            edge_padding: EdgePaddingConfig::default(),
            #[cfg(feature = "parallel")]
            parallel: None,
            deringing: true,
            aq_enabled: true,
            aq_mode: AqMode::default(),
            allow_16bit_quant_tables: false,
            trellis: Some(TrellisConfig::default()),
            trellis_rdo: super::trellis::TrellisRdoMode::EmpiricalFast,
            segments: None,
            pre_blur: 0.0,
            encode_record: true,
            #[cfg(feature = "metadata")]
            record_history: Vec::new(),
            tiny_file_mode: TinyFileMode::Auto,
            qybr_icc_profile: QYbrIccProfile::Auto,
            explicit_huffman: false,
            #[cfg(feature = "__boundary-rd")]
            boundary_rd_mode: BoundaryRd::Off,
        }
    }

    // === Quality & Quantization ===

    /// Override the quality level.
    ///
    /// Accepts any type that converts to `Quality`:
    /// - `f32` or `u8` for ApproxJpegli scale
    /// - `Quality::ApproxMozjpeg(u8)` for mozjpeg-like quality
    /// - `Quality::ApproxSsim2(f32)` for SSIMULACRA2 target
    /// - `Quality::ApproxButteraugli(f32)` for Butteraugli target
    #[must_use]
    pub fn quality(mut self, q: impl Into<Quality>) -> Self {
        self.quality = q.into();
        self
    }

    // === Encoding Mode ===

    /// Set the scan mode (baseline vs progressive, with script strategy).
    ///
    /// This is the preferred way to configure progressive encoding.
    /// It bundles the progressive flag and scan script strategy into a
    /// single type-safe enum, preventing invalid combinations.
    ///
    /// Progressive modes automatically enable optimized Huffman tables.
    ///
    /// # Example
    ///
    /// Set the progressive/baseline scan mode.
    ///
    /// Accepts `bool`, `ProgressiveScanMode`, or any type that converts to it.
    ///
    /// | Input | Result |
    /// |-------|--------|
    /// | `true` | `Progressive` (jpegli default script) |
    /// | `false` | `Baseline` (sequential JPEG) |
    /// | `ProgressiveScanMode::Progressive` | jpegli progressive script |
    /// | `ProgressiveScanMode::ProgressiveMozjpeg` | mozjpeg progressive script |
    /// | `ProgressiveScanMode::ProgressiveSearch` | search 64 candidates (~2% smaller) |
    ///
    /// All progressive modes automatically enable `HuffmanStrategy::Optimize`.
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// use zenjpeg::encoder::{EncoderConfig, ProgressiveScanMode, ChromaSubsampling};
    ///
    /// // Boolean
    /// let config = EncoderConfig::ycbcr(85, sub).progressive(true);
    ///
    /// // Explicit mode for best compression
    /// let config = EncoderConfig::ycbcr(85, sub)
    ///     .progressive(ProgressiveScanMode::ProgressiveSearch);
    /// ```
    #[must_use]
    pub fn progressive(mut self, mode: impl Into<ProgressiveScanMode>) -> Self {
        self.scan_mode = mode.into();
        if self.scan_mode.is_progressive() && !self.explicit_huffman {
            self.huffman = HuffmanStrategy::Optimize;
        }
        self
    }

    /// Set the quantization table configuration.
    ///
    /// This is the preferred way to configure quantization tables.
    /// It bundles table source, chroma layout, and custom tables into
    /// a single type-safe enum, preventing invalid combinations.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling, QuantTableConfig};
    ///
    /// let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
    ///     .quant_table_config(QuantTableConfig::MozjpegRobidoux { chroma_quality: None });
    /// ```
    #[must_use]
    pub fn quant_table_config(mut self, config: QuantTableConfig) -> Self {
        self.quant_table_config = config;
        self
    }

    #[doc(hidden)]
    #[must_use]
    pub fn optimization(self, preset: super::encoder_types::OptimizationPreset) -> Self {
        use super::encoder_types::OptimizationPreset::*;

        // Scan mode: bundles progressive + script strategy
        let scan_mode = match preset {
            ZenBaseline | JpegliBaseline | MozjpegBaseline | HybridBaseline => {
                ProgressiveScanMode::Baseline
            }
            ZenProgressive | JpegliProgressive | HybridProgressive => {
                ProgressiveScanMode::Progressive
            }
            MozjpegProgressive => ProgressiveScanMode::ProgressiveMozjpeg,
            MozjpegMaxCompression | HybridMaxCompression => ProgressiveScanMode::ProgressiveSearch,
        };

        // Quant table config: bundles source + chroma layout
        let quant_table_config = match preset {
            ZenBaseline | ZenProgressive | HybridBaseline | HybridProgressive
            | HybridMaxCompression => QuantTableConfig::default(),
            JpegliBaseline | JpegliProgressive => QuantTableConfig::Jpegli {
                chroma_distance_scales: [1.0, 1.0],
            },
            MozjpegBaseline | MozjpegProgressive | MozjpegMaxCompression => {
                QuantTableConfig::MozjpegRobidoux {
                    chroma_quality: None,
                }
            }
        };

        // AQ profile: Zen refinements for Zen/Hybrid presets, exact jpegli for Jpegli/Mozjpeg
        let aq_mode = match preset {
            ZenBaseline | ZenProgressive | HybridBaseline | HybridProgressive
            | HybridMaxCompression => AqMode::Zen,
            JpegliBaseline
            | JpegliProgressive
            | MozjpegBaseline
            | MozjpegProgressive
            | MozjpegMaxCompression => AqMode::Jpegli,
        };

        // Trellis configuration depends on preset lineage:
        // - Zen/Jpegli: no trellis (1x fast AQ-driven quality)
        // - Mozjpeg: Thorough (full search, matching C mozjpeg default)
        // - Hybrid: Adaptive (empirical progressive/sequential RDO) or Thorough (perceptual RDO)
        let trellis = {
            use super::trellis::{TrellisConfig, TrellisSpeedMode};
            match preset {
                ZenBaseline | ZenProgressive | JpegliBaseline | JpegliProgressive => None,
                MozjpegBaseline | MozjpegProgressive | MozjpegMaxCompression => {
                    Some(TrellisConfig::default().speed_mode(TrellisSpeedMode::Thorough))
                }
                HybridBaseline | HybridProgressive => Some(TrellisConfig::default()),
                HybridMaxCompression => {
                    Some(TrellisConfig::default().speed_mode(TrellisSpeedMode::Thorough))
                }
            }
        };

        let trellis_rdo = match preset {
            HybridBaseline => super::trellis::TrellisRdoMode::EmpiricalTwoPass,
            HybridProgressive => super::trellis::TrellisRdoMode::EmpiricalFast,
            HybridMaxCompression => super::trellis::TrellisRdoMode::PerceptualFull,
            ZenBaseline
            | ZenProgressive
            | JpegliBaseline
            | JpegliProgressive
            | MozjpegBaseline
            | MozjpegProgressive
            | MozjpegMaxCompression => super::trellis::TrellisRdoMode::Legacy,
        };

        // Deringing: independent of AQ. C mozjpeg enables overshoot deringing
        // only for JCP_MAX_COMPRESSION profile. All zen/jpegli/hybrid presets use it
        // (quality win, negligible cost). Mozjpeg baseline/progressive skip it
        // to match C mozjpeg's default profile.
        let deringing = match preset {
            MozjpegBaseline | MozjpegProgressive => false,
            ZenBaseline
            | ZenProgressive
            | JpegliBaseline
            | JpegliProgressive
            | MozjpegMaxCompression
            | HybridBaseline
            | HybridProgressive
            | HybridMaxCompression => true,
        };

        Self {
            scan_mode,
            quant_table_config,
            huffman: HuffmanStrategy::Optimize,
            explicit_huffman: false,
            deringing,
            aq_enabled: preset.uses_aq(),
            aq_mode,
            trellis,
            trellis_rdo,
            // Presets force baseline quant tables (matching cjpegli CLI and C
            // mozjpeg behavior). XYB SOF1 is handled by force_sof1, not this flag.
            allow_16bit_quant_tables: false,
            ..self
        }
    }

    /// Set the Huffman table strategy.
    ///
    /// Accepts `bool`, `HuffmanStrategy`, or `HuffmanTableSet`.
    ///
    /// - `true` → `HuffmanStrategy::Optimize` (two-pass, smallest files)
    /// - `false` → `HuffmanStrategy::Fixed` (single-pass, ~2.5% larger)
    /// - `HuffmanStrategy::*` → explicit strategy selection
    /// - `HuffmanTableSet` → custom tables (single-pass)
    ///
    /// Progressive mode requires `HuffmanStrategy::Optimize`.
    ///
    /// # Examples
    ///
    /// ```rust,ignore
    /// use zenjpeg::encoder::{EncoderConfig, HuffmanStrategy, HuffmanTableSet};
    ///
    /// // Boolean
    /// let config = EncoderConfig::ycbcr(85, sub).huffman(true);
    ///
    /// // Explicit strategy
    /// let config = EncoderConfig::ycbcr(85, sub).huffman(HuffmanStrategy::FixedAnnexK);
    ///
    /// // Custom tables
    /// let tables = HuffmanTableSet::annex_k()?;
    /// let config = EncoderConfig::ycbcr(85, sub).huffman(tables);
    /// ```
    #[must_use]
    pub fn huffman(mut self, strategy: impl Into<HuffmanStrategy>) -> Self {
        self.huffman = strategy.into();
        self.explicit_huffman = true;
        self
    }

    /// Allow 16-bit quantization tables.
    ///
    /// When enabled, quantization values can exceed 255, using 16-bit DQT
    /// markers and SOF1 (extended sequential) when needed.
    ///
    /// When disabled (default), quantization values are clamped to 255,
    /// using 8-bit DQT markers. This saves ~128 bytes at low quality.
    ///
    /// Note: XYB always uses SOF1 regardless of this setting because its
    /// wider dynamic range produces DC categories exceeding the baseline
    /// limit of 11. This flag only controls quant value precision, not
    /// the frame type.
    #[must_use]
    pub fn allow_16bit_quant_tables(mut self, enable: bool) -> Self {
        self.allow_16bit_quant_tables = enable;
        self
    }

    /// Use separate quantization tables for Cb and Cr components.
    ///
    /// When enabled (default), uses 3 quantization tables:
    /// - Table 0: Y (luma)
    /// - Table 1: Cb (blue chroma)
    /// - Table 2: Cr (red chroma)
    ///
    /// When disabled, uses 2 quantization tables:
    /// - Table 0: Y (luma)
    /// - Table 1: Cb and Cr (shared chroma)
    ///
    /// # Compatibility
    ///
    /// - 3 tables (default): Matches C++ jpegli's `jpegli_set_distance()` behavior
    /// - 2 tables: Matches C++ jpegli's `jpeg_set_quality()` behavior
    ///
    /// Use 2 tables when you need exact output parity with tools that use
    /// `jpeg_set_quality()` (most libjpeg-based encoders).
    ///
    /// # Example
    ///
    /// ```ignore
    /// // Match jpeg_set_quality() behavior (2 tables)
    /// let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
    ///     .separate_chroma_tables(false);
    /// ```
    #[must_use]
    pub fn separate_chroma_tables(mut self, enable: bool) -> Self {
        // Map the bool to the appropriate QuantTableConfig variant,
        // preserving mozjpeg vs jpegli distinction.
        match self.quant_table_config {
            QuantTableConfig::Custom(_)
            | QuantTableConfig::GlassaLowBpp
            | QuantTableConfig::PiecewiseV4 => {
                // Custom/Glassa/Piecewise tables define their own layout.
            }
            QuantTableConfig::MozjpegRobidoux { .. } => {
                // MozjpegRobidoux is always shared chroma; can't separate
                if enable {
                    // User is asking for separate chroma with mozjpeg tables,
                    // which isn't a valid combo — switch to Jpegli
                    self.quant_table_config = QuantTableConfig::default();
                }
            }
            QuantTableConfig::Zen {
                chroma_distance_scales,
            }
            | QuantTableConfig::ZenSharedChroma {
                chroma_distance_scales,
            } => {
                self.quant_table_config = if enable {
                    QuantTableConfig::Zen {
                        chroma_distance_scales,
                    }
                } else {
                    QuantTableConfig::ZenSharedChroma {
                        chroma_distance_scales,
                    }
                };
            }
            QuantTableConfig::Jpegli {
                chroma_distance_scales,
            }
            | QuantTableConfig::JpegliSharedChroma {
                chroma_distance_scales,
            } => {
                // Preserve the chroma scales across the layout toggle.
                self.quant_table_config = if enable {
                    QuantTableConfig::Jpegli {
                        chroma_distance_scales,
                    }
                } else {
                    QuantTableConfig::JpegliSharedChroma {
                        chroma_distance_scales,
                    }
                };
            }
        }
        self
    }

    /// Force baseline-compatible quantization and sequential scan mode.
    ///
    /// Equivalent to `.progressive(false).allow_16bit_quant_tables(false)`.
    ///
    /// Disables progressive encoding and clamps quant values to 255.
    /// For YCbCr, this produces true baseline JPEGs (SOF0).
    /// For XYB, this still uses SOF1 (required for DC categories >11),
    /// but with 8-bit quant tables for maximum decoder compatibility.
    #[must_use]
    pub fn force_baseline(self) -> Self {
        self.progressive(false).allow_16bit_quant_tables(false)
    }

    /// Set the restart marker interval in MCU rows (default: 4).
    ///
    /// An MCU (Minimum Coded Unit) row is one row of coding units in the
    /// JPEG grid. Its height in pixels depends on chroma subsampling:
    /// - 4:4:4 / 4:2:2: 8 pixels tall (1 block row)
    /// - 4:2:0 / 4:4:0: 16 pixels tall (2 block rows)
    ///
    /// The value is resolved to an exact MCU count at encode time when
    /// image dimensions are known (interval = rows × mcu_cols). This
    /// guarantees MCU-row-aligned restart boundaries, which is required
    /// for the fused chroma upsample + color conversion decode path.
    ///
    /// # Why restart markers matter
    ///
    /// Restart markers reset the DC prediction state and byte-align the
    /// bitstream, enabling:
    /// - **Parallel decoding**: independent segments can be decoded on
    ///   separate threads
    /// - **Error recovery**: corruption in one segment doesn't propagate
    /// - **Random access**: decoders can seek to any restart boundary
    ///
    /// # Compression overhead
    ///
    /// Row-aligned restart markers have negligible overhead because the
    /// DC prediction already makes a large jump at row boundaries (the
    /// last MCU of one row is spatially distant from the first MCU of
    /// the next row). Measured across 80 images at Q85:
    ///
    /// | MCU rows | Overhead | Pixel height (4:2:0) |
    /// |----------|----------|---------------------|
    /// | 1        | +0.16%   | 16 px               |
    /// | 4        | +0.04%   | 64 px               |
    /// | 8        | +0.02%   | 128 px              |
    ///
    /// Non-row-aligned intervals (e.g., DRI=64 MCUs) cost 3-15× more
    /// because they break DC prediction between adjacent MCUs mid-row.
    ///
    /// # Special values
    ///
    /// - `0`: disable restart markers entirely
    /// - `4` (default): good balance of parallelism and overhead
    ///
    /// # Small images
    ///
    /// The value is a minimum. At encode time the interval grows until each
    /// segment holds at least 64 MCUs and the markers cost at most 0.3% of
    /// the file size estimated at 0.5 bits per pixel. An image too small for
    /// one marker within that budget is written as a single segment: the DRI
    /// segment names the whole image and the scan has no RST markers. A
    /// 203x131 4:2:0 image at `restart_mcu_rows(1)` is one such image.
    #[must_use]
    pub fn restart_mcu_rows(mut self, rows: u16) -> Self {
        self.restart_mcu_rows = rows;
        self.exact_restart_mcu_rows = None;
        self
    }

    /// Request exactly this many MCU rows per restart interval, bypassing
    /// overhead heuristics. Zero disables restarts. Startup refuses intervals
    /// exceeding the JPEG DRI field instead of silently changing alignment.
    /// Sequential streaming callers can align independent HTTP work segments.
    pub fn restart_mcu_rows_exact(mut self, rows: u16) -> Self {
        self.restart_mcu_rows = rows;
        self.exact_restart_mcu_rows = Some(rows);
        self
    }

    /// Force restart marker emission in progressive mode.
    ///
    /// Progressive mode suppresses restart markers by default: they cost ~10%
    /// in overhead (RST pairs + byte-alignment padding + DC prediction resets)
    /// with no benefit, since progressive decode is inherently multi-pass and
    /// restart segments can't be decoded in parallel. Set this to `true` only
    /// when you specifically need RST markers in a progressive stream (e.g.
    /// decoder resync test fixtures, or decoder-side interop requirements).
    ///
    /// Has no effect in baseline mode, which always honors `restart_mcu_rows`.
    #[must_use]
    pub fn force_restart_markers(mut self, force: bool) -> Self {
        self.force_restart_markers = force;
        self
    }

    /// Enable parallel encoding for improved throughput on multi-core systems.
    ///
    /// When enabled, the encoder uses multiple threads for:
    /// - DCT computation (block transforms)
    /// - Entropy/Huffman encoding (via restart markers)
    ///
    /// # Restart Marker Behavior
    ///
    /// Parallel entropy encoding requires restart markers between segments.
    /// The default of 4 MCU rows works well. If `restart_mcu_rows` is 0,
    /// the encoder auto-selects an optimal interval (4-16 rows) targeting
    /// 8+ segments for good parallelism.
    ///
    /// # Performance
    ///
    /// - 2 threads: ~1.2-1.6x speedup
    /// - 4 threads: ~1.3-1.7x speedup
    /// - Minimum useful size: ~512x512 (smaller images have too much overhead)
    ///
    /// # Example
    ///
    /// ```ignore
    /// use zenjpeg::{EncoderConfig, ChromaSubsampling, ParallelEncoding};
    ///
    /// let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
    ///     .parallel(ParallelEncoding::Auto);
    /// ```
    ///
    /// Requires the `parallel` feature flag.
    #[cfg(feature = "parallel")]
    #[must_use]
    pub fn parallel(mut self, mode: super::encoder_types::ParallelEncoding) -> Self {
        self.parallel = Some(mode);
        self
    }

    // === Trellis Quantization ===

    /// Set trellis quantization configuration directly.
    ///
    /// **Expert API.** Prefer [`.optimization()`](Self::optimization)
    /// presets. Set [`TrellisConfig::aq_coupling`] for AQ-coupled
    /// (hybrid) per-block lambda.
    #[must_use]
    pub fn trellis(mut self, config: TrellisConfig) -> Self {
        self.trellis = Some(config);
        self.trellis_rdo = super::trellis::TrellisRdoMode::Legacy;
        self
    }

    /// Get the trellis configuration, if set.
    #[must_use]
    pub fn get_trellis(&self) -> Option<&TrellisConfig> {
        self.trellis.as_ref()
    }

    // === Color Mode ===

    /// Set the output color mode.
    #[must_use]
    pub fn color_mode(mut self, mode: ColorMode) -> Self {
        self.color_mode = mode;
        self
    }

    /// Set the chroma downsampling method.
    ///
    /// Only affects RGB/RGBX input with chroma subsampling enabled.
    /// Ignored for grayscale, YCbCr input, or 4:4:4 subsampling.
    #[must_use]
    pub fn downsampling_method(mut self, method: DownsamplingMethod) -> Self {
        self.downsampling_method = method;
        self
    }

    /// Internal: Set edge padding strategy for partial MCU blocks.
    #[doc(hidden)]
    #[must_use]
    pub fn edge_padding_internal(mut self, config: EdgePaddingConfig) -> Self {
        self.edge_padding = config;
        self
    }

    // === Tuning API (doc hidden) ===

    /// Apply custom encoding tables for experimentation.
    ///
    /// This replaces both quantization tables and zero-bias configuration
    /// with values from the provided `EncodingTables`.
    ///
    /// Takes `Box<EncodingTables>` since custom tables are rarely used and
    /// the struct is ~1.5KB. This keeps `EncoderConfig` small by default.
    ///
    /// # Notes
    /// - Tables must match the color mode (YCbCr or XYB)
    /// - When using `ScalingParams::Exact`, quality scaling is bypassed
    /// - When using `ScalingParams::Scaled`, tables are scaled by quality
    ///
    /// # Example
    /// ```
    /// use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling, EncodingTables};
    ///
    /// let mut tables = EncodingTables::default_ycbcr();
    /// tables.scale_quant(0, 0, 0.8);  // Reduce DC quantization
    ///
    /// let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
    ///     .tables(Box::new(tables));
    /// ```
    #[must_use]
    pub fn tables(mut self, tables: Box<super::tuning::EncodingTables>) -> Self {
        self.quant_table_config = QuantTableConfig::Custom(tables);
        self
    }

    /// Enable automatic optimization for best quality/size tradeoff.
    ///
    /// When enabled, applies hybrid trellis quantization (AQ + rate-distortion
    /// optimization) that beats both jpegli and mozjpeg across most quality levels.
    ///
    /// Benchmark results vs alternatives at matched file size:
    /// - vs JpegliProg: **+1.5 SSIM2** points average
    /// - vs cjpegli-444: **+1.6 SSIM2** and **-0.3 Butteraugli**
    ///
    /// Applies empirical progressive trellis RDO across the full quality range
    /// (Q10–Q95) on YCbCr, XYB, and Grayscale (passthrough RGB leaves trellis off).
    ///
    /// # Example
    /// ```
    /// use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling};
    ///
    /// let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
    ///     .auto_optimize(true);
    /// ```
    #[must_use]
    pub fn auto_optimize(mut self, enable: bool) -> Self {
        if !enable {
            self.trellis = None;
            return self;
        }

        // Empirical progressive trellis RDO (T3b + T4) wins across the full
        // quality range (q10-95) on YCbCr, XYB, and Grayscale.
        let should_use_trellis = !matches!(
            self.color_mode,
            ColorMode::Rgb | ColorMode::Cmyk | ColorMode::Ycck { .. }
        );
        if should_use_trellis {
            self.trellis = Some(TrellisConfig::default());
            self.trellis_rdo = super::trellis::TrellisRdoMode::EmpiricalFast;
        }

        // Enable progressive for better compression; keep an explicit
        // Huffman override so setter order does not silently change behavior.
        self.scan_mode = ProgressiveScanMode::Progressive;
        if !self.explicit_huffman {
            self.huffman = HuffmanStrategy::Optimize;
        }

        self
    }

    /// Update the color mode to YCbCr with the given subsampling, preserving all
    /// other configured fields (quality, downsampling, deringing, trellis, Huffman tables, etc.).
    #[cfg(feature = "zencodec")]
    pub(crate) fn set_ycbcr_subsampling(&mut self, subsampling: ChromaSubsampling) {
        self.color_mode = ColorMode::YCbCr { subsampling };
    }

    /// Sets custom Huffman tables for single-pass encoding.
    #[doc(hidden)]
    #[must_use]
    pub fn custom_huffman_tables(self, tables: crate::huffman::optimize::HuffmanTableSet) -> Self {
        self.huffman(tables)
    }

    /// Enable or disable overshoot deringing (enabled by default).
    ///
    /// Deringing reduces ringing artifacts on white backgrounds by smoothing hard
    /// edges. It allows pixel values to "overshoot" beyond the displayable range.
    /// Since JPEG decoders clamp values to 0-255, the overshoot is invisible but
    /// the smoother curve compresses better with fewer artifacts.
    ///
    /// This technique was pioneered by [@kornel](https://github.com/kornelski) in
    /// [mozjpeg](https://github.com/mozilla/mozjpeg) and significantly improves
    /// quality for documents, graphics, and text without degrading photographic
    /// content.
    ///
    /// Particularly effective for:
    /// - Documents and screenshots with white backgrounds
    /// - Text and graphics with hard edges
    /// - Any image with saturated regions (pixels at 0 or 255)
    ///
    /// There is no quality downside to leaving this enabled for photos.
    #[must_use]
    pub fn deringing(mut self, enable: bool) -> Self {
        self.deringing = enable;
        self
    }

    /// Enable or disable adaptive quantization (jpegli AQ).
    ///
    /// When enabled (default), the encoder computes per-block AQ strengths from
    /// luminance data, adjusting quantization to allocate more bits to smooth
    /// areas and fewer to textured areas.
    ///
    /// When disabled, AQ computation is skipped entirely and all blocks receive
    /// neutral AQ strength (0.0). This saves memory (~600KB-2.5MB depending on
    /// image size) and computation.
    ///
    /// Mozjpeg presets disable AQ automatically via
    /// [`optimization()`](Self::optimization). For mozjpeg presets where
    /// `zero_bias_mul` is all-zeros, disabling AQ produces identical output
    /// since AQ values are never applied.
    #[must_use]
    pub fn aq_enabled(mut self, enable: bool) -> Self {
        self.aq_enabled = enable;
        self
    }

    /// Select the adaptive quantization tuning profile (`AqMode::Zen` default vs `AqMode::Jpegli`).
    ///
    /// - [`AqMode::Zen`] (default): applies high-quality distance tapering on 4:2:0 YCbCr
    ///   and 5-point cross spatial smoothing on 4:4:4 YCbCr.
    /// - [`AqMode::Jpegli`]: exact C++ jpegli AQ field without zenjpeg refinements.
    #[must_use]
    pub fn aq_mode(mut self, mode: AqMode) -> Self {
        self.aq_mode = mode;
        self
    }

    /// Get the configured adaptive quantization tuning profile.
    #[must_use]
    pub fn get_aq_mode(&self) -> AqMode {
        self.aq_mode
    }

    /// Set Gaussian blur sigma applied before encoding (0.0 = disabled).
    ///
    /// A mild blur (σ ≈ 0.4) before JPEG encoding reduces file size ~5% with
    /// negligible perceptual quality loss (butteraugli delta < 0.2).
    ///
    /// Only applies to packed u8 sRGB input (Rgb8Srgb, Rgba8Srgb, etc.).
    /// Has no effect on f32/u16 linear input or YCbCr input.
    ///
    /// # Example
    /// ```ignore
    /// let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
    ///     .pre_blur(0.4);
    /// ```
    #[must_use]
    pub fn pre_blur(mut self, sigma: f32) -> Self {
        self.pre_blur = sigma;
        self
    }

    /// Whether to emit the APP15 `ZENJ` encoder parameter record (default
    /// `true`). Emission requires the default `metadata` feature; without
    /// it this setting has no effect. The record gives later decoders the dial, table family and
    /// knobs this encode actually used instead of a fingerprint estimate,
    /// plus a CRC of the quantization tables so they can tell when it no
    /// longer describes the file. 31 bytes for one generation, then 20 bytes
    /// for each additional generation. The `metadata` feature enables
    /// the reader in `detect::record`.
    #[must_use]
    pub fn encode_record(mut self, enable: bool) -> Self {
        self.encode_record = enable;
        self
    }

    /// Prior generations to carry in this encode's record, oldest first:
    /// a recompressor passes the source's [`crate::detect::EncodeRecord`]
    /// entries so the chain survives. This encode's own entry is appended;
    /// the oldest entries beyond [`crate::detect::record::MAX_ENTRIES`] are
    /// dropped at write time.
    #[must_use]
    #[cfg(feature = "metadata")]
    pub fn record_history(mut self, entries: Vec<crate::detect::record::EncodeEntry>) -> Self {
        self.record_history = entries;
        self
    }

    #[cfg(not(feature = "metadata"))]
    pub(crate) fn record_payload(&self, _jpeg: &[u8]) -> Option<Vec<u8>> {
        None
    }

    /// The APP15 payload for this encode, given the finished header (the
    /// DQT CRC is taken from `jpeg`). `None` when disabled or no DQT found.
    #[cfg(feature = "metadata")]
    pub(crate) fn record_payload(&self, jpeg: &[u8]) -> Option<Vec<u8>> {
        use super::encoder_types::ScanStrategy;
        use crate::detect::record::{
            ColorFront, DialScale, EncodeEntry, EncodeFlags, EncodeRecord, EncoderId,
            SubsamplingCode, TableSource, dqt_crc32,
        };
        if !self.encode_record {
            return None;
        }
        let dqt_crc32 = dqt_crc32(jpeg)?;
        let (quality_scale, quality) = match self.quality {
            Quality::ApproxJpegli(q) => (DialScale::Jpegli, q),
            Quality::ApproxMozjpeg(q) => (DialScale::Mozjpeg, q as f32),
            Quality::ApproxSsim2(q) => (DialScale::Ssim2, q),
            Quality::ApproxButteraugli(d) => (DialScale::Butteraugli, d),
        };
        let table_source = match &self.quant_table_config {
            QuantTableConfig::Zen { .. } => TableSource::Zen,
            QuantTableConfig::ZenSharedChroma { .. } => TableSource::ZenSharedChroma,
            QuantTableConfig::Jpegli { .. } => TableSource::Jpegli,
            QuantTableConfig::JpegliSharedChroma { .. } => TableSource::JpegliSharedChroma,
            QuantTableConfig::MozjpegRobidoux { .. } => TableSource::MozjpegRobidoux,
            QuantTableConfig::Custom(_) => TableSource::Custom,
            QuantTableConfig::PiecewiseV4 => TableSource::PiecewiseV4,
            QuantTableConfig::GlassaLowBpp => TableSource::GlassaLowBpp,
        };
        let (color_front, subsampling) = match self.color_mode {
            ColorMode::YCbCr { subsampling } => (
                ColorFront::YCbCr,
                match subsampling {
                    ChromaSubsampling::None => SubsamplingCode::Full,
                    ChromaSubsampling::Quarter => SubsamplingCode::Quarter,
                    ChromaSubsampling::HalfHorizontal => SubsamplingCode::HalfHorizontal,
                    ChromaSubsampling::HalfVertical => SubsamplingCode::HalfVertical,
                },
            ),
            ColorMode::Xyb { subsampling } => (
                ColorFront::Xyb,
                match subsampling {
                    XybSubsampling::Full => SubsamplingCode::Full,
                    XybSubsampling::BQuarter => SubsamplingCode::Quarter,
                },
            ),
            ColorMode::QYbr { subsampling } => (
                ColorFront::QYbr,
                match subsampling {
                    QYbrSubsampling::Full => SubsamplingCode::Full,
                    QYbrSubsampling::ByQuarter => SubsamplingCode::Quarter,
                },
            ),
            ColorMode::Grayscale => (ColorFront::Grayscale, SubsamplingCode::NotApplicable),
            ColorMode::Rgb => (ColorFront::Rgb, SubsamplingCode::NotApplicable),
            ColorMode::Cmyk => (ColorFront::Cmyk, SubsamplingCode::NotApplicable),
            ColorMode::Ycck { subsampling } => (
                ColorFront::Ycck,
                match subsampling {
                    ChromaSubsampling::None => SubsamplingCode::Full,
                    ChromaSubsampling::Quarter => SubsamplingCode::Quarter,
                    ChromaSubsampling::HalfHorizontal => SubsamplingCode::HalfHorizontal,
                    ChromaSubsampling::HalfVertical => SubsamplingCode::HalfVertical,
                },
            ),
        };
        let mut flags = 0u8;
        // Record the AQ that reached the coefficients, not the switch:
        // with all-zero zero-bias multipliers (Robidoux presets) the field
        // is computed and never applied, and the output is byte-identical
        // either way. The 4-component CMYK/YCCK encoder does not apply AQ.
        if self.aq_enabled && !matches!(self.color_mode, ColorMode::Cmyk | ColorMode::Ycck { .. }) {
            let resolved = super::plan::resolve_quant_tables(super::plan::TableResolveInputs {
                quality: self.quality,
                table_config: &self.quant_table_config,
                use_xyb: matches!(self.color_mode, ColorMode::Xyb { .. }),
                use_qybr: matches!(self.color_mode, ColorMode::QYbr { .. }),
                is_qybr_quarter: matches!(
                    self.color_mode,
                    ColorMode::QYbr {
                        subsampling: QYbrSubsampling::ByQuarter
                    }
                ),
                use_rgb: matches!(self.color_mode, ColorMode::Rgb | ColorMode::Cmyk),
                is_420: matches!(
                    self.color_mode,
                    ColorMode::YCbCr {
                        subsampling: ChromaSubsampling::Quarter
                    } | ColorMode::Ycck {
                        subsampling: ChromaSubsampling::Quarter
                    }
                ),
                allow_16bit: self.allow_16bit_quant_tables,
            });
            let zb = &resolved.zero_bias;
            if [&zb.0, &zb.1, &zb.2]
                .iter()
                .any(|p| p.mul.iter().any(|&m| m != 0.0))
            {
                flags |= EncodeFlags::AQ;
            }
        }
        if let Some(t) = &self.trellis
            && t.enabled
        {
            flags |= EncodeFlags::TRELLIS_AC;
            if t.dc_enabled {
                flags |= EncodeFlags::TRELLIS_DC;
            }
        }
        if self.deringing {
            flags |= EncodeFlags::DERINGING;
        }
        if self.scan_mode.is_progressive() {
            flags |= EncodeFlags::PROGRESSIVE;
        }
        if matches!(self.scan_mode.scan_strategy(), ScanStrategy::Search) {
            flags |= EncodeFlags::SCAN_SEARCH;
        }
        if !matches!(self.downsampling_method, DownsamplingMethod::Box) {
            flags |= EncodeFlags::GAMMA_AWARE_CHROMA;
        }
        let version = crate::detect::record::crate_version();
        let mut entries = self.record_history.clone();
        entries.push(EncodeEntry {
            encoder: EncoderId::Zenjpeg,
            version,
            quality_scale,
            quality,
            table_source,
            color_front,
            subsampling,
            flags: EncodeFlags(flags),
            pre_blur: self.pre_blur,
            dqt_crc32,
        });
        Some(
            EncodeRecord {
                entries,
                verified: true,
            }
            .to_payload(),
        )
    }

    /// Control tiny-file optimizations for small images.
    ///
    /// Defaults to [`TinyFileMode::Auto`], which activates the optimizations
    /// (shared Huffman tables etc.) when the image pixel count falls below
    /// the heuristic's threshold. See [`TinyFileMode`] for details.
    ///
    /// # Example
    /// ```ignore
    /// use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling, TinyFileMode};
    ///
    /// // Default Auto is usually what you want.
    /// let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
    ///
    /// // Disable entirely (standard JPEG, full markers, 4 Huffman tables).
    /// let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
    ///     .tiny_file_mode(TinyFileMode::Off);
    ///
    /// // Force-on even for large images.
    /// let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
    ///     .tiny_file_mode(TinyFileMode::Force);
    /// ```
    #[must_use]
    pub fn tiny_file_mode(mut self, mode: TinyFileMode) -> Self {
        self.tiny_file_mode = mode;
        self
    }

    /// Get the configured tiny-file mode.
    #[must_use]
    pub fn get_tiny_file_mode(&self) -> TinyFileMode {
        self.tiny_file_mode
    }

    /// Control which sRGB ICC v4 profile is embedded in QYbr JPEGs.
    ///
    /// Defaults to [`QYbrIccProfile::Auto`], which embeds the compact 1,292-byte
    /// (`4×9×7`) profile below 400,000 pixels and the accurate 2,024-byte (`5×11×9`)
    /// profile at or above 400,000 pixels. Ignored for non-QYbr color modes.
    #[must_use]
    pub fn qybr_icc_profile(mut self, profile: QYbrIccProfile) -> Self {
        self.qybr_icc_profile = profile;
        self
    }

    /// Get the configured QYbr ICC profile selection mode.
    #[must_use]
    pub fn get_qybr_icc_profile(&self) -> QYbrIccProfile {
        self.qybr_icc_profile
    }

    /// Create an [`AutoPick`](super::auto_pick::AutoPick) builder inheriting this
    /// configuration's encoding settings to automatically choose the best
    /// `(color space × subsampling)` mode.
    #[must_use]
    pub fn auto_pick(self) -> super::auto_pick::AutoPick {
        super::auto_pick::AutoPick::new(self)
    }

    /// Create a [`PatchRdo`](super::patch_rdo::PatchRdo) perceptual block-level
    /// rate-distortion optimizer inheriting this configuration's encoding settings.
    #[must_use]
    pub fn patch_rdo(self) -> super::patch_rdo::PatchRdo {
        super::patch_rdo::PatchRdo::new(self)
    }

    /// Create a [`MapAq`](super::map_aq::MapAq) closed-loop spatial error-map
    /// trellis lambda optimizer inheriting this configuration's encoding settings.
    #[must_use]
    pub fn map_aq(self) -> super::map_aq::MapAq {
        super::map_aq::MapAq::new(self)
    }

    // === Boundary-RD (issue #91, feature = "__boundary-rd") ===

    /// Enable or disable boundary-continuity refinement (issue #91).
    ///
    /// **Opt-in Cargo feature.** Only available when the crate is built
    /// with `--features __boundary-rd`. Without that feature, the whole
    /// refinement code path (types, state, and hot-path dispatch) is
    /// compiled out; callers only see the `Off`-equivalent default.
    ///
    /// Boundary-RD is an opt-in post-quantization refinement pass that
    /// reduces visible 8×8 block-seam discontinuities. It is **off by
    /// default**, and [`BoundaryRd::Off`] produces byte-identical output
    /// to a build without the feature wired in.
    ///
    /// # Modes
    ///
    /// - [`BoundaryRd::Off`] — disabled (default).
    /// - [`BoundaryRd::On(BoundaryRdConfig)`](BoundaryRd::On) — enabled
    ///   with the supplied parameters. `BoundaryRdConfig::default()` is
    ///   the tuned best-we-know setting for unknown content.
    ///
    /// # Automatic content-adaptive selection
    ///
    /// Per-image-class preset selection (photo vs screenshot vs
    /// illustration) is intentionally deferred — see [issue #103] for
    /// the follow-up that pairs boundary-RD with an in-house content
    /// analyzer. Until then, callers wanting per-class tuning should
    /// construct a [`BoundaryRdConfig`] with values informed by the
    /// committed BD-rate evidence under `benchmarks/boundary_rd/`.
    ///
    /// [issue #103]: https://github.com/imazen/zenjpeg/issues/103
    ///
    /// # Honest characterisation
    ///
    /// On the corpora measured in issue #91:
    ///
    /// - **BBS Pareto win on every class** (−3.7% to −8.6% BD-rate on
    ///   boundary-score).
    /// - **SSIM2 Pareto win on line-art / illustration** (−3% to −9%
    ///   BD-rate depending on image).
    /// - **SSIM2 neutral on most screenshots** (some within-class
    ///   bimodality — a few screenshots regress, most win or tie).
    /// - **SSIM2 mildly worse on photos** (~+0.2% to +0.4% Pareto cost).
    ///
    /// Encode-time overhead is roughly +12-15% at Q85 after SIMD
    /// optimization, depending on image, subsampling, and retry
    /// trigger rate.
    ///
    /// This setting is a no-op when trellis quantization is active (the
    /// trellis code path has its own boundary-D-augment, which landed as
    /// a near-zero result in #91).
    #[cfg(feature = "__boundary-rd")]
    #[must_use]
    pub fn boundary_rd(mut self, mode: BoundaryRd) -> Self {
        self.boundary_rd_mode = mode;
        self
    }

    /// Resolve the boundary-RD mode into the flat internal knob struct
    /// consumed by the strip processor. `None` = feature off (no
    /// refinement hot-path, byte-identical to feature-disabled output).
    /// `Some(flat)` = feature on with the supplied resolved knobs.
    ///
    /// This is the resolver at the public-API → internal-flat-state
    /// boundary: the composable public [`BoundaryRdConfig`] is unpacked
    /// here into the flat struct.
    #[cfg(feature = "__boundary-rd")]
    #[must_use]
    pub(crate) fn resolve_boundary_rd(&self) -> Option<super::strip::BoundaryRdFlat> {
        match self.boundary_rd_mode {
            BoundaryRd::Off => None,
            BoundaryRd::On(cfg) => Some(cfg.resolved_flat()),
        }
    }

    // === Validation ===

    /// Validate the configuration, returning an error for invalid combinations.
    ///
    /// Invalid combinations:
    /// - Progressive mode with disabled Huffman optimization
    pub fn validate(&self) -> Result<()> {
        // The 2-table shared-chroma layouts and Robidoux psychovisual
        // tables are YCbCr concepts; they have no defined meaning for
        // X,Y,B channels.
        if matches!(
            self.color_mode,
            ColorMode::Xyb { .. } | ColorMode::QYbr { .. }
        ) {
            let mode_name = if matches!(self.color_mode, ColorMode::QYbr { .. }) {
                "QYbr"
            } else {
                "XYB"
            };
            match self.quant_table_config {
                QuantTableConfig::ZenSharedChroma { .. }
                | QuantTableConfig::JpegliSharedChroma { .. } => {
                    return Err(crate::error::Error::invalid_config(format!(
                        "{mode_name} color mode requires per-component quant tables; \
                         shared-chroma tables are YCbCr-only"
                    )));
                }
                QuantTableConfig::MozjpegRobidoux { .. } => {
                    return Err(crate::error::Error::invalid_config(format!(
                        "MozjpegRobidoux tables are YCbCr psychovisual tables; \
                         use QuantTableConfig::Zen (default), Jpegli, or Custom for {mode_name}"
                    )));
                }
                QuantTableConfig::PiecewiseV4 => {
                    return Err(crate::error::Error::invalid_config(format!(
                        "PiecewiseV4 anchors are YCbCr-trained; \
                         use QuantTableConfig::Zen (default), Jpegli, or Custom for {mode_name}"
                    )));
                }
                _ => {}
            }
        }
        if matches!(self.color_mode, ColorMode::Xyb { .. })
            && matches!(self.huffman, HuffmanStrategy::FixedAnnexK)
        {
            return Err(crate::error::Error::invalid_config(
                "XYB color mode uses extended SOF1 coefficient range and cannot use baseline \
                 Annex K Huffman tables; use HuffmanStrategy::Optimize or HuffmanStrategy::Fixed"
                    .into(),
            ));
        }
        if self.scan_mode.is_progressive() && !matches!(self.huffman, HuffmanStrategy::Optimize) {
            return Err(crate::error::Error::invalid_config(
                "progressive mode requires optimized Huffman tables".into(),
            ));
        }
        // Custom Huffman tables (e.g. tables harvested from a decoded JPEG,
        // issue #77) are deliberately NOT completeness-checked here: per-image
        // optimized tables legitimately cover only the symbols that image
        // produces, and the DHT must round-trip byte-identically. Safety is
        // enforced at emission instead — encode_block_to_writer errors on any
        // codeless symbol rather than writing zero bits (issue #197), and the
        // XYB custom arms pre-verify their block arrays.
        Ok(())
    }

    // === Request Builder ===

    /// Create a per-image encode request from this config.
    ///
    /// Returns an [`EncodeRequest`](super::request::EncodeRequest) that can bind per-image metadata (ICC, EXIF, XMP)
    /// and controls (stop token, limits) without modifying the reusable config.
    ///
    /// # Example
    /// ```ignore
    /// use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling, Exif, Orientation};
    ///
    /// let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    ///
    /// // Reuse config, vary metadata per image
    /// let jpeg = config.request()
    ///     .icc_profile(&srgb_bytes)
    ///     .exif(Exif::build().orientation(Orientation::Rotate90))
    ///     .encode(&pixels, 1920, 1080)?;
    /// ```
    #[must_use]
    pub fn request(&self) -> super::request::EncodeRequest<'_> {
        super::request::EncodeRequest::new(self)
    }

    // === Encoder Creation ===

    /// Create an encoder from raw bytes with explicit pixel layout.
    ///
    /// Use this when working with raw byte buffers and you know the pixel layout.
    ///
    /// # Arguments
    /// - `width`: Image width in pixels
    /// - `height`: Image height in pixels
    /// - `layout`: Pixel data layout (channel order, depth, color space)
    ///
    /// # Example
    /// ```ignore
    /// use zenjpeg::{EncoderConfig, ChromaSubsampling, PixelLayout, Unstoppable};
    /// let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    /// let mut enc = config.encode_from_bytes(1920, 1080, PixelLayout::Rgb8Srgb)?;
    /// enc.push_packed(&rgb_bytes, Unstoppable)?;
    /// let jpeg = enc.finish()?;
    /// ```
    pub fn encode_from_bytes(
        &self,
        width: u32,
        height: u32,
        layout: PixelLayout,
    ) -> Result<BytesEncoder> {
        self.validate()?;
        self.request().encode_from_bytes(width, height, layout)
    }

    /// Create an encoder from rgb crate pixel types.
    ///
    /// Layout is inferred from the type parameter. For RGBA/BGRA types,
    /// the 4th channel is ignored.
    ///
    /// # Type Parameter
    /// - `P`: Pixel type from the `rgb` crate (e.g., `RGB<u8>`, `RGBA<f32>`)
    ///
    /// # Example
    /// ```ignore
    /// use rgb::RGB;
    /// use zenjpeg::{EncoderConfig, ChromaSubsampling, Unstoppable};
    ///
    /// let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    /// let mut enc = config.encode_from_rgb::<RGB<u8>>(1920, 1080)?;
    /// enc.push_packed(&pixels, Unstoppable)?;
    /// let jpeg = enc.finish()?;
    /// ```
    pub fn encode_from_rgb<P: super::byte_encoders::Pixel>(
        &self,
        width: u32,
        height: u32,
    ) -> Result<RgbEncoder<P>> {
        self.validate()?;
        self.request().encode_from_rgb(width, height)
    }

    /// Create an encoder from planar YCbCr data.
    ///
    /// Use with `ColorMode::YCbCr` to skip RGB conversion. Supply centered
    /// f32 values for all three planes, including luma.
    ///
    /// # Example
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    ///     use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, Unstoppable};
    ///     use zenpixels::{ChromaSiting, ColorSpace, MatrixCoefficients, PlanarBuf,
    ///         PlaneFormat, PlaneRole, RowAlign, SampleType, SignalRange};
    ///
    ///     // One 4:2:0 MCU strip. The zeroed planes represent neutral mid-gray.
    ///     let formats = [
    ///         PlaneFormat::new(PlaneRole::Y, SampleType::F32),
    ///         PlaneFormat::new(PlaneRole::Cb, SampleType::F32).with_subsampling(2, 2),
    ///         PlaneFormat::new(PlaneRole::Cr, SampleType::F32).with_subsampling(2, 2),
    ///     ];
    ///     let strip = PlanarBuf::new_zeroed(17, 16, &formats, RowAlign::Samples(8))?
    ///         .with_color(ColorSpace::SRGB)
    ///         .with_matrix_coefficients(MatrixCoefficients::BT601)
    ///         .with_range_override(SignalRange::Full)
    ///         .with_chroma_siting(ChromaSiting::Center);
    ///     let view = strip.as_view();
    ///     let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
    ///     let mut encoder = config.encode_from_ycbcr_planar(17, 16)?;
    ///     encoder.push_subsampled_view(&view, Unstoppable)?;
    ///     let jpeg = encoder.finish()?;
    ///     assert!(jpeg.starts_with(&[0xff, 0xd8]));
    /// #     Ok(())
    /// # }
    /// ```
    pub fn encode_from_ycbcr_planar(&self, width: u32, height: u32) -> Result<YCbCrPlanarEncoder> {
        self.validate()?;

        // Validate color mode
        if !matches!(self.color_mode, ColorMode::YCbCr { .. }) {
            return Err(crate::error::Error::invalid_config(
                "planar YCbCr input requires YCbCr color mode".into(),
            ));
        }

        self.request().encode_from_ycbcr_planar(width, height)
    }

    // === One-shot Convenience ===

    /// Encode a complete image from rgb crate pixel types in one call.
    ///
    /// This is a convenience wrapper around `encode_from_rgb` + `push_packed` + `finish`.
    /// For streaming or partial-image encoding, use [`encode_from_rgb`](Self::encode_from_rgb).
    ///
    /// # Example
    /// ```ignore
    /// use rgb::RGB;
    /// use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling};
    ///
    /// let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    /// let jpeg = config.encode(&pixels, 1920, 1080)?;
    /// ```
    pub fn encode<P: super::byte_encoders::Pixel>(
        &self,
        pixels: &[P],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>> {
        let mut enc = self.encode_from_rgb::<P>(width, height)?;
        enc.push_packed(pixels, enough::Unstoppable)?;
        enc.finish()
    }

    /// Encode a complete image into a caller-provided buffer.
    ///
    /// Like [`encode`](Self::encode) but writes into an existing `Vec<u8>` instead
    /// of allocating a new one.
    pub fn encode_into<P: super::byte_encoders::Pixel>(
        &self,
        pixels: &[P],
        width: u32,
        height: u32,
        output: &mut Vec<u8>,
    ) -> Result<()> {
        let mut enc = self.encode_from_rgb::<P>(width, height)?;
        enc.push_packed(pixels, enough::Unstoppable)?;
        enc.finish_into(output)
    }

    /// Encode a complete image from raw byte data in one call.
    ///
    /// This is a convenience wrapper around `encode_from_bytes` + `push_packed` + `finish`.
    pub fn encode_bytes(
        &self,
        data: &[u8],
        width: u32,
        height: u32,
        layout: PixelLayout,
    ) -> Result<Vec<u8>> {
        let mut enc = self.encode_from_bytes(width, height, layout)?;
        enc.push_packed(data, enough::Unstoppable)?;
        enc.finish()
    }

    /// Encode a complete image from raw byte data into a caller-provided buffer.
    pub fn encode_bytes_into(
        &self,
        data: &[u8],
        width: u32,
        height: u32,
        layout: PixelLayout,
        output: &mut Vec<u8>,
    ) -> Result<()> {
        let mut enc = self.encode_from_bytes(width, height, layout)?;
        enc.push_packed(data, enough::Unstoppable)?;
        enc.finish_into(output)
    }

    /// Encode RGB8 pixels using fused parallel encoding with optimized Huffman tables.
    ///
    /// Parallelizes the full pipeline (color convert → AQ → DCT → quantize → entropy)
    /// across restart segments. Produces baseline sequential JPEG with restart markers.
    ///
    /// Best for latency-sensitive single-image encoding. For high-concurrency proxy
    /// servers, sequential `encode_bytes` with OS-level parallelism is more CPU-efficient.
    ///
    /// Requires `parallel` feature. Returns error if image is too small for parallelism.
    #[cfg(feature = "parallel")]
    pub fn encode_bytes_parallel(&self, data: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
        let enc = self.encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)?;
        let inner = enc
            .inner()
            .expect("Rgb8Srgb layout always constructs Standard streaming encoder");
        let config = inner.config();
        let quant = inner.quant_context();

        let restart_mcu_rows = {
            let (h_samp, _) = match config.subsampling {
                crate::types::Subsampling::S444 => (1usize, 1usize),
                crate::types::Subsampling::S422 => (2, 1),
                crate::types::Subsampling::S420 => (2, 2),
                crate::types::Subsampling::S440 => (1, 2),
            };
            let mcu_cols = (width as usize + h_samp * 8 - 1) / (h_samp * 8);
            if config.restart_interval > 0 {
                config.restart_interval as usize / mcu_cols.max(1)
            } else {
                4
            }
        };

        let quality = self.quality.to_internal();

        let (scan_data, tables) = super::fused_parallel_encode::fused_parallel_encode(
            data,
            width,
            height,
            config.subsampling,
            quality,
            &quant.y_quant.values,
            &quant.cb_quant.values,
            &quant.cr_quant.values,
            &quant.y_zero_bias,
            &quant.cb_zero_bias,
            &quant.cr_zero_bias,
            restart_mcu_rows,
            self.deringing,
            self.is_aq_enabled(),
        )?;

        let mut output = Vec::with_capacity(scan_data.len() + 1024);
        config.write_header(&mut output)?;
        config.write_quant_tables(
            &mut output,
            &quant.y_quant,
            &quant.cb_quant,
            &quant.cr_quant,
        )?;
        let is_extended = config.force_sof1
            || quant.y_quant.precision > 0
            || quant.cb_quant.precision > 0
            || quant.cr_quant.precision > 0;
        config.write_frame_header_ex(&mut output, is_extended)?;
        config.write_huffman_tables_optimized(&mut output, &tables)?;
        if config.restart_interval > 0 {
            config.write_restart_interval(&mut output)?;
        }
        config.write_scan_header(&mut output)?;
        output.extend_from_slice(&scan_data);
        output.push(0xFF);
        output.push(crate::foundation::consts::MARKER_EOI);
        Ok(output)
    }

    // === Resource Estimation ===

    /// Estimate peak memory usage for encoding an image of the given dimensions.
    ///
    /// Returns estimated bytes based on color mode, subsampling, and dimensions.
    /// Delegates to the streaming encoder's estimate which accounts for all
    /// internal buffers.
    #[must_use]
    pub fn estimate_memory(&self, width: u32, height: u32) -> usize {
        use crate::encode::streaming::StreamingEncoder;

        let subsampling = match self.color_mode {
            ColorMode::Cmyk => {
                return super::cmyk::FourComponentEncoder::estimate_memory(
                    width,
                    height,
                    false,
                    crate::types::Subsampling::S444,
                );
            }
            ColorMode::Ycck { subsampling } => {
                return super::cmyk::FourComponentEncoder::estimate_memory(
                    width,
                    height,
                    true,
                    subsampling.into(),
                );
            }
            ColorMode::YCbCr { subsampling } => subsampling.into(),
            ColorMode::Xyb { .. } | ColorMode::QYbr { .. } => crate::types::Subsampling::S444,
            ColorMode::Grayscale => crate::types::Subsampling::S444,
            ColorMode::Rgb => crate::types::Subsampling::S444,
        };

        let mut builder = StreamingEncoder::new(width, height)
            .subsampling(subsampling)
            .huffman(self.huffman.clone())
            .trellis_rdo(self.trellis_rdo);
        if let Some(t) = self.trellis {
            builder = builder.trellis(t);
        }
        builder.estimate_memory_usage()
    }

    /// Returns an absolute ceiling on memory usage.
    ///
    /// Unlike `estimate_memory`, this returns a **guaranteed upper bound**
    /// that actual peak memory will never exceed. Use this for resource reservation
    /// when you need certainty rather than a close estimate.
    ///
    /// The ceiling accounts for:
    /// - Worst-case token counts per block (high-frequency content)
    /// - Maximum output buffer size (incompressible images)
    /// - Vec capacity overhead (allocator rounding)
    /// - All intermediate buffers at their maximum sizes
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling};
    ///
    /// let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    /// let ceiling = config.estimate_memory_ceiling(1920, 1080);
    ///
    /// // Reserve this much memory - actual usage guaranteed to be less
    /// let buffer = Vec::with_capacity(ceiling);
    /// ```
    #[must_use]
    pub fn estimate_memory_ceiling(&self, width: u32, height: u32) -> usize {
        use crate::encode::streaming::StreamingEncoder;

        let subsampling = match self.color_mode {
            ColorMode::Cmyk => {
                return super::cmyk::FourComponentEncoder::estimate_memory_ceiling(
                    width,
                    height,
                    false,
                    crate::types::Subsampling::S444,
                );
            }
            ColorMode::Ycck { subsampling } => {
                return super::cmyk::FourComponentEncoder::estimate_memory_ceiling(
                    width,
                    height,
                    true,
                    subsampling.into(),
                );
            }
            ColorMode::YCbCr { subsampling } => subsampling.into(),
            ColorMode::Xyb { .. } | ColorMode::QYbr { .. } => crate::types::Subsampling::S444,
            ColorMode::Grayscale => crate::types::Subsampling::S444,
            ColorMode::Rgb => crate::types::Subsampling::S444,
        };

        let mut builder = StreamingEncoder::new(width, height)
            .subsampling(subsampling)
            .huffman(self.huffman.clone())
            .trellis_rdo(self.trellis_rdo);
        if let Some(t) = self.trellis {
            builder = builder.trellis(t);
        }
        builder.estimate_memory_ceiling()
    }

    // === Accessors ===

    /// Get the configured quality.
    #[must_use]
    pub fn get_quality(&self) -> Quality {
        self.quality
    }

    /// Get the configured color mode.
    #[must_use]
    pub fn get_color_mode(&self) -> ColorMode {
        self.color_mode
    }

    /// Check if progressive mode is enabled.
    #[must_use]
    pub fn is_progressive(&self) -> bool {
        self.scan_mode.is_progressive()
    }

    /// Get the current scan mode.
    #[must_use]
    pub fn get_scan_mode(&self) -> ProgressiveScanMode {
        self.scan_mode
    }

    /// Get the current quantization table configuration.
    #[must_use]
    pub fn get_quant_table_config(&self) -> &QuantTableConfig {
        &self.quant_table_config
    }

    /// Check if Huffman optimization is enabled.
    #[must_use]
    pub fn is_optimize_huffman(&self) -> bool {
        matches!(self.huffman, HuffmanStrategy::Optimize)
    }

    /// Check if 16-bit quantization tables are allowed.
    #[must_use]
    pub fn is_allow_16bit_quant_tables(&self) -> bool {
        self.allow_16bit_quant_tables
    }

    /// Check if adaptive quantization (AQ) is enabled.
    #[must_use]
    pub fn is_aq_enabled(&self) -> bool {
        self.aq_enabled
    }

    /// Check if separate chroma tables are enabled (3 tables vs 2).
    #[must_use]
    pub fn is_separate_chroma_tables(&self) -> bool {
        self.quant_table_config.separate_chroma_tables()
    }

    /// Internal: Get the configured edge padding.
    #[doc(hidden)]
    #[must_use]
    pub fn get_edge_padding(&self) -> EdgePaddingConfig {
        self.edge_padding
    }

    // === Segment Injection ===

    /// Add prepared segments for injection into output.
    ///
    /// Use this to preserve metadata during round-trip encoding or to inject
    /// custom metadata and MPF secondary images.
    ///
    /// Segments that would contradict the output's colour model are dropped:
    ///
    /// - For RGB and XYB output ([`crate::encoder::ColorMode::Rgb`],
    ///   [`crate::encoder::ColorMode::Xyb`]) any JFIF APP0, with its pixel
    ///   density: JFIF means YCbCr to libjpeg-turbo, jpegli and zenjpeg, so
    ///   keeping it would make the file decode as YCbCr. libjpeg-turbo writes no
    ///   JFIF for RGB output either.
    /// - For every output, any Adobe APP14: YCbCr and gray output carry none (a
    ///   preserved transform 0 from an Adobe-RGB source would make YCbCr data
    ///   decode as RGB), and RGB and XYB output get the encoder's own.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use zenjpeg::decoder::Decoder;
    /// use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling};
    ///
    /// // Decode with metadata preservation
    /// let decoded = Decoder::new().decode(&original, enough::Unstoppable)?;
    /// let extras = decoded.extras().unwrap();
    ///
    /// // Re-encode with same metadata
    /// let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
    ///     .with_segments(extras.to_encoder_segments());
    /// ```
    #[must_use]
    pub fn with_segments(mut self, segments: super::extras::EncoderSegments) -> Self {
        self.segments = Some(Arc::new(segments));
        self
    }

    /// Add a single segment (convenience method).
    ///
    /// The segment type is inferred from the marker and data. A JFIF APP0 is
    /// dropped for RGB and XYB output and an Adobe APP14 for every output; see
    /// [`with_segments`](Self::with_segments).
    #[must_use]
    pub fn add_segment(mut self, marker: u8, data: Vec<u8>) -> Self {
        Arc::make_mut(self.segments.get_or_insert_default()).add_raw_mut(marker, data);
        self
    }

    /// Add an MPF secondary image (gain map, depth map, etc.).
    ///
    /// The image data must be a complete JPEG file. An MPF directory
    /// will be automatically generated during encoding.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling, MpfImageType};
    ///
    /// let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
    ///     .add_mpf_image(gainmap_jpeg, MpfImageType::Undefined);
    /// ```
    #[must_use]
    pub fn add_mpf_image(mut self, jpeg: Vec<u8>, typ: super::extras::MpfImageType) -> Self {
        Arc::make_mut(self.segments.get_or_insert_default()).add_mpf_image_mut(jpeg, typ);
        self
    }

    /// Add a gain map (convenience for `MpfImageType::Undefined`).
    ///
    /// Gain maps are used by UltraHDR for HDR rendering. The image data
    /// must be a complete JPEG file (typically grayscale).
    #[must_use]
    pub fn add_gainmap(self, jpeg: Vec<u8>) -> Self {
        self.add_mpf_image(jpeg, super::extras::MpfImageType::Undefined)
    }

    /// Get the configured segments, if any.
    #[must_use]
    pub fn get_segments(&self) -> Option<&super::extras::EncoderSegments> {
        self.segments.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::trellis::TrellisSpeedMode;

    #[cfg(feature = "metadata")]
    #[test]
    fn record_preserves_ssim2_dial_and_glassa_table_source() {
        use crate::detect::record::{DialScale, EncodeRecord, TableSource};
        let mut header = vec![255, 216, 255, 219, 0, 67, 0];
        header.extend_from_slice(&[1; 64]);
        header.extend_from_slice(&[255, 218, 0, 2]);
        let config = EncoderConfig::ycbcr(Quality::ApproxSsim2(60.0), ChromaSubsampling::Quarter)
            .quant_table_config(QuantTableConfig::GlassaLowBpp);
        let payload = config.record_payload(&header).unwrap();
        let record = EncodeRecord::from_payload(&payload).unwrap();
        let entry = &record.entries[0];
        assert_eq!(entry.quality_scale, DialScale::Ssim2);
        assert_eq!(entry.quality, 60.0);
        assert_eq!(entry.table_source, TableSource::GlassaLowBpp);
    }

    #[test]
    fn test_ycbcr_config() {
        let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::None);
        assert!(matches!(config.quality, Quality::ApproxJpegli(90.0)));
        assert!(config.scan_mode.is_progressive()); // Progressive is now the default
        assert!(matches!(config.huffman, HuffmanStrategy::Optimize));
        assert!(matches!(
            config.color_mode,
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::None
            }
        ));
    }

    #[test]
    fn test_xyb_config() {
        let config = EncoderConfig::xyb(90.0, XybSubsampling::BQuarter);
        assert!(matches!(config.quality, Quality::ApproxJpegli(90.0)));
        assert!(matches!(
            config.color_mode,
            ColorMode::Xyb {
                subsampling: XybSubsampling::BQuarter
            }
        ));

        let config = EncoderConfig::xyb(90.0, XybSubsampling::Full);
        assert!(matches!(
            config.color_mode,
            ColorMode::Xyb {
                subsampling: XybSubsampling::Full
            }
        ));
    }

    #[test]
    fn test_grayscale_config() {
        let config = EncoderConfig::grayscale(85);
        assert!(matches!(config.quality, Quality::ApproxJpegli(85.0)));
        assert!(matches!(config.color_mode, ColorMode::Grayscale));
    }

    #[test]
    fn test_builder_pattern() {
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::None)
            .progressive(true)
            .downsampling_method(crate::encoder::DownsamplingMethod::GammaAwareIterative);

        assert!(matches!(config.quality, Quality::ApproxJpegli(85.0)));
        assert!(config.scan_mode.is_progressive());
        assert!(matches!(config.huffman, HuffmanStrategy::Optimize)); // auto-enabled by progressive
        assert!(matches!(
            config.color_mode,
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::None
            }
        ));
        assert!(matches!(
            config.downsampling_method,
            DownsamplingMethod::GammaAwareIterative
        ));
    }

    #[test]
    fn test_progressive_preserves_explicit_huffman_and_validates() {
        // Explicit `huffman(false)` is NOT silently overwritten by `progressive(true)`,
        // so both call orders (`huffman(false).progressive(true)` and
        // `progressive(true).huffman(false)`) fail `validate()` identically.
        let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::None)
            .huffman(false)
            .progressive(true);
        assert!(matches!(config.huffman, HuffmanStrategy::Fixed));
        assert!(config.validate().is_err());

        // When Huffman strategy was not explicitly chosen, `progressive(true)` keeps Optimize.
        let default_prog = EncoderConfig::ycbcr(90.0, ChromaSubsampling::None)
            .progressive(false)
            .progressive(true);
        assert!(matches!(default_prog.huffman, HuffmanStrategy::Optimize));
        assert!(default_prog.validate().is_ok());
    }

    #[test]
    fn test_validation_progressive_huffman() {
        let mut config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::None);
        config.scan_mode = ProgressiveScanMode::Progressive;
        config.huffman = HuffmanStrategy::Fixed;

        assert!(config.validate().is_err());

        // XYB uses extended SOF1 DC/AC categories that baseline Annex K cannot represent.
        let xyb_annex_k = EncoderConfig::xyb(85.0, XybSubsampling::BQuarter)
            .progressive(false)
            .huffman(HuffmanStrategy::FixedAnnexK);
        assert!(xyb_annex_k.validate().is_err());
        let xyb_fixed = EncoderConfig::xyb(85.0, XybSubsampling::BQuarter)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed);
        assert!(xyb_fixed.validate().is_ok());
    }

    #[test]
    fn test_deprecated_new_still_works() {
        // Ensure backward compatibility during migration
        let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter);
        assert!(matches!(config.quality, Quality::ApproxJpegli(90.0)));
        assert!(matches!(
            config.color_mode,
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::Quarter
            }
        ));
    }
    #[test]
    fn test_trellis_config() {
        // Default config enables optimal hybrid trellis
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        assert!(config.trellis.is_some());
        assert!(config.get_trellis().is_some());

        // Fast ZenProgressive / JpegliProgressive presets have no trellis
        let fast = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(crate::encode::OptimizationPreset::ZenProgressive);
        assert!(fast.trellis.is_none());
        assert!(fast.get_trellis().is_none());

        // Enable trellis with defaults explicitly
        let config =
            EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter).trellis(TrellisConfig::default());
        assert!(config.trellis.is_some());
        let trellis = config.get_trellis().unwrap();
        assert!(trellis.is_ac_enabled());
        assert!(trellis.is_dc_enabled());
        assert_eq!(trellis.get_speed_mode(), TrellisSpeedMode::Adaptive);
    }
    #[test]
    fn test_trellis_config_builder() {
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter).trellis(
            TrellisConfig::default()
                .ac_trellis(true)
                .dc_trellis(false)
                .speed_mode(TrellisSpeedMode::Level(5))
                .rd_factor(0.8),
        );

        let trellis = config.get_trellis().unwrap();
        assert!(trellis.is_ac_enabled());
        assert!(!trellis.is_dc_enabled());
        assert_eq!(trellis.get_speed_mode(), TrellisSpeedMode::Level(5));
    }
    #[test]
    fn test_trellis_disabled() {
        let config =
            EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter).trellis(TrellisConfig::disabled());

        let trellis = config.get_trellis().unwrap();
        assert!(!trellis.is_enabled());
        assert!(!trellis.is_ac_enabled());
        assert!(!trellis.is_dc_enabled());
    }

    #[test]
    fn test_optimization_preset_jpegli_baseline() {
        use crate::encode::encoder_types::{
            AqMode, OptimizationPreset, ProgressiveScanMode, QuantTableConfig,
        };
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::JpegliBaseline);
        assert_eq!(config.scan_mode, ProgressiveScanMode::Baseline);
        assert!(config.deringing);
        assert_eq!(
            config.quant_table_config,
            QuantTableConfig::Jpegli {
                chroma_distance_scales: [1.0, 1.0]
            }
        );
        assert_eq!(config.aq_mode, AqMode::Jpegli);
        assert!(config.trellis.is_none());
        assert!(!config.allow_16bit_quant_tables);

        let zen_fast = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::ZenBaseline);
        assert_eq!(zen_fast.scan_mode, ProgressiveScanMode::Baseline);
        assert_eq!(zen_fast.quant_table_config, QuantTableConfig::default());
        assert_eq!(zen_fast.aq_mode, AqMode::Zen);
        assert!(zen_fast.trellis.is_none());
    }
    #[test]
    fn test_optimization_preset_mozjpeg_baseline() {
        use crate::encode::encoder_types::{
            OptimizationPreset, ProgressiveScanMode, QuantTableConfig,
        };
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::MozjpegBaseline);
        assert_eq!(config.scan_mode, ProgressiveScanMode::Baseline);
        assert!(!config.deringing); // C mozjpeg default profile: no overshoot
        assert!(matches!(
            config.quant_table_config,
            QuantTableConfig::MozjpegRobidoux { .. }
        ));
        assert!(config.trellis.is_some());
        let trellis = config.trellis.unwrap();
        assert_eq!(trellis.get_speed_mode(), TrellisSpeedMode::Thorough); // C mozjpeg = full search
        assert!(!config.allow_16bit_quant_tables);
    }
    #[test]
    fn test_optimization_preset_mozjpeg_progressive() {
        use crate::encode::encoder_types::{
            OptimizationPreset, ProgressiveScanMode, QuantTableConfig,
        };
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::MozjpegProgressive);
        assert_eq!(config.scan_mode, ProgressiveScanMode::ProgressiveMozjpeg);
        assert!(!config.deringing); // C mozjpeg default profile: no overshoot
        assert!(matches!(
            config.quant_table_config,
            QuantTableConfig::MozjpegRobidoux { .. }
        ));
        assert!(config.trellis.is_some());
        let trellis = config.trellis.unwrap();
        assert_eq!(trellis.get_speed_mode(), TrellisSpeedMode::Thorough); // C mozjpeg = full search
        assert!(!config.allow_16bit_quant_tables);
    }
    #[test]
    fn test_optimization_preset_mozjpeg_max() {
        use crate::encode::encoder_types::{
            OptimizationPreset, ProgressiveScanMode, QuantTableConfig,
        };
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::MozjpegMaxCompression);
        assert_eq!(config.scan_mode, ProgressiveScanMode::ProgressiveSearch);
        assert!(config.deringing); // JCP_MAX_COMPRESSION enables overshoot
        assert!(matches!(
            config.quant_table_config,
            QuantTableConfig::MozjpegRobidoux { .. }
        ));
        assert!(config.trellis.is_some());
        let trellis = config.trellis.unwrap();
        assert_eq!(trellis.get_speed_mode(), TrellisSpeedMode::Thorough);
        assert!(!config.allow_16bit_quant_tables);
    }
    #[test]
    fn test_optimization_preset_hybrid_progressive() {
        use crate::encode::encoder_types::{
            OptimizationPreset, ProgressiveScanMode, QuantTableConfig,
        };
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::HybridProgressive);
        assert_eq!(config.scan_mode, ProgressiveScanMode::Progressive);
        assert!(config.deringing);
        assert_eq!(config.quant_table_config, QuantTableConfig::default());
        assert!(config.trellis.is_some());
        assert!(!config.allow_16bit_quant_tables);
    }

    #[test]
    fn test_optimization_preset_preserves_quality() {
        use crate::encode::encoder_types::OptimizationPreset;
        let config = EncoderConfig::ycbcr(42.0, ChromaSubsampling::None)
            .optimization(OptimizationPreset::JpegliBaseline);
        assert!(matches!(config.quality, Quality::ApproxJpegli(q) if (q - 42.0).abs() < 0.01));
        assert!(matches!(
            config.color_mode,
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::None
            }
        ));
    }
    #[test]
    fn test_optimization_preset_overridable() {
        use crate::encode::encoder_types::{OptimizationPreset, ProgressiveScanMode};
        // Apply preset then override progressive
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::MozjpegProgressive)
            .progressive(false);
        assert_eq!(config.scan_mode, ProgressiveScanMode::Baseline);
        // Trellis should still be set from the preset
        assert!(config.trellis.is_some());
    }

    #[test]
    fn test_progressive_accepts_bool_and_enum() {
        use crate::encode::encoder_types::ProgressiveScanMode;

        // Bool: true → Progressive
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter).progressive(true);
        assert_eq!(config.scan_mode, ProgressiveScanMode::Progressive);

        // Bool: false → Baseline
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter).progressive(false);
        assert_eq!(config.scan_mode, ProgressiveScanMode::Baseline);

        // Enum: explicit ProgressiveSearch
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .progressive(ProgressiveScanMode::ProgressiveSearch);
        assert_eq!(config.scan_mode, ProgressiveScanMode::ProgressiveSearch);

        // Enum: ProgressiveMozjpeg
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .progressive(ProgressiveScanMode::ProgressiveMozjpeg);
        assert_eq!(config.scan_mode, ProgressiveScanMode::ProgressiveMozjpeg);
    }

    #[test]
    fn test_quant_table_config_custom() {
        use crate::encode::encoder_types::QuantTableConfig;
        let tables = crate::encode::tuning::EncodingTables::default_ycbcr();
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter).tables(Box::new(tables));
        assert!(matches!(
            config.quant_table_config,
            QuantTableConfig::Custom(_)
        ));
    }

    #[test]
    fn test_separate_chroma_mozjpeg_switches_to_jpegli() {
        use crate::encode::encoder_types::QuantTableConfig;
        // MozjpegRobidoux is always shared chroma; requesting separate
        // should switch to Jpegli tables
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .quant_table_config(QuantTableConfig::MozjpegRobidoux {
                chroma_quality: None,
            })
            .separate_chroma_tables(true);
        assert_eq!(config.quant_table_config, QuantTableConfig::default());
    }

    #[test]
    fn test_aq_enabled_default() {
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        assert!(config.is_aq_enabled(), "AQ should be enabled by default");
    }
    #[test]
    fn test_aq_enabled_mozjpeg_preset() {
        use crate::encode::encoder_types::OptimizationPreset;
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::MozjpegBaseline);
        assert!(!config.is_aq_enabled(), "Mozjpeg presets should disable AQ");

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::MozjpegProgressive);
        assert!(!config.is_aq_enabled());

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::MozjpegMaxCompression);
        assert!(!config.is_aq_enabled());
    }

    #[test]
    fn test_aq_enabled_jpegli_preset() {
        use crate::encode::encoder_types::OptimizationPreset;
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::JpegliBaseline);
        assert!(config.is_aq_enabled(), "Jpegli presets should enable AQ");

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::JpegliProgressive);
        assert!(config.is_aq_enabled());
    }
    #[test]
    fn test_aq_enabled_hybrid_preset() {
        use crate::encode::encoder_types::OptimizationPreset;
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::HybridProgressive);
        assert!(config.is_aq_enabled(), "Hybrid presets should enable AQ");
    }

    #[test]
    fn test_aq_enabled_override() {
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter).aq_enabled(false);
        assert!(!config.is_aq_enabled(), "Builder should override default");

        use crate::encode::encoder_types::OptimizationPreset;
        // Override after preset
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::JpegliBaseline)
            .aq_enabled(false);
        assert!(!config.is_aq_enabled(), "Builder should override preset");
    }

    #[test]
    fn test_effort_constructors_fast() {
        use crate::encode::encoder_types::Effort;

        let config = EncoderConfig::ycbcr_effort(85, ChromaSubsampling::Quarter, Effort::Fast);
        assert!(config.is_aq_enabled()); // JpegliBaseline uses AQ
        assert!(!config.scan_mode.is_progressive()); // Baseline
    }
    #[test]
    fn test_effort_constructors_trellis() {
        use crate::encode::encoder_types::Effort;

        let config = EncoderConfig::ycbcr_effort(85, ChromaSubsampling::Quarter, Effort::Balanced);
        assert!(config.is_aq_enabled()); // HybridProgressive uses AQ
        assert!(config.scan_mode.is_progressive());

        let config = EncoderConfig::ycbcr_effort(85, ChromaSubsampling::Quarter, Effort::Max);
        assert!(config.is_aq_enabled()); // HybridMaxCompression uses AQ
        assert!(config.scan_mode.is_progressive());
    }

    /// Helper: encode a 64x64 test image with the given config.
    fn encode_test_image(config: &EncoderConfig) -> Vec<u8> {
        use crate::encode::encoder_types::PixelLayout;
        // Create a simple 64x64 noise-like pattern (not a gradient!)
        let w = 64u32;
        let h = 64u32;
        let mut pixels = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 3) as usize;
                // Simple hash-based pattern for reproducibility
                let v = ((x.wrapping_mul(31).wrapping_add(y.wrapping_mul(67))) % 256) as u8;
                pixels[idx] = v;
                pixels[idx + 1] = v.wrapping_add(50);
                pixels[idx + 2] = v.wrapping_add(100);
            }
        }
        let stride = (w * 3) as usize;
        let mut enc = config
            .encode_from_bytes(w, h, PixelLayout::Rgb8Srgb)
            .unwrap();
        enc.push(&pixels, h as usize, stride, enough::Unstoppable)
            .unwrap();
        enc.finish().unwrap()
    }
    #[test]
    fn test_mozjpeg_aq_disabled_identical_output() {
        use crate::encode::encoder_types::OptimizationPreset;

        // Mozjpeg baseline with AQ enabled (default before this change)
        let config_with_aq = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::MozjpegBaseline)
            .aq_enabled(true);

        // Mozjpeg baseline with AQ disabled (new default from preset)
        let config_without_aq = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::MozjpegBaseline);
        assert!(!config_without_aq.is_aq_enabled());

        let jpeg_with = encode_test_image(&config_with_aq);
        let jpeg_without = encode_test_image(&config_without_aq);

        // Should be byte-identical: mozjpeg presets have zero_bias_mul = 0,
        // so AQ values are never applied to quantization
        assert_eq!(
            jpeg_with.len(),
            jpeg_without.len(),
            "Mozjpeg preset: AQ on vs off should produce same size (zero_bias_mul = 0)"
        );
        assert_eq!(
            jpeg_with, jpeg_without,
            "Mozjpeg preset: AQ on vs off should be byte-identical"
        );
    }

    #[test]
    fn test_jpegli_aq_disabled_different_output() {
        // Jpegli baseline with AQ enabled (default)
        let config_with_aq =
            EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter).progressive(false);
        assert!(config_with_aq.is_aq_enabled());

        // Jpegli baseline with AQ disabled
        let config_without_aq = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .progressive(false)
            .aq_enabled(false);
        assert!(!config_without_aq.is_aq_enabled());

        let jpeg_with = encode_test_image(&config_with_aq);
        let jpeg_without = encode_test_image(&config_without_aq);

        // Should differ: jpegli uses non-zero zero_bias_mul, so AQ affects output
        assert_ne!(
            jpeg_with, jpeg_without,
            "Jpegli preset: AQ on vs off should produce different output"
        );
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn test_encode_bytes_parallel_honors_deringing_and_aq_flags() {
        // Large enough for fused_parallel_encode (>= MIN_SEGMENTS restart segments)
        let (w, h) = (512u32, 512u32);
        let mut pixels = vec![255u8; (w * h * 3) as usize];
        // Sharp black stripes on white background (strong deringing signal) +
        // textured gradient region (strong AQ signal)
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 3) as usize;
                if y < h / 2 {
                    if (y % 16) < 4 {
                        pixels[idx] = 0;
                        pixels[idx + 1] = 0;
                        pixels[idx + 2] = 0;
                    }
                } else {
                    let v = ((x.wrapping_mul(17) ^ y.wrapping_mul(31)) & 0xFF) as u8;
                    pixels[idx] = v;
                    pixels[idx + 1] = v.wrapping_add(37);
                    pixels[idx + 2] = v.wrapping_add(91);
                }
            }
        }

        let cfg_on = EncoderConfig::ycbcr(75, ChromaSubsampling::Quarter)
            .progressive(false)
            .restart_mcu_rows(2)
            .deringing(true)
            .aq_enabled(true);
        let cfg_no_dering = EncoderConfig::ycbcr(75, ChromaSubsampling::Quarter)
            .progressive(false)
            .restart_mcu_rows(2)
            .deringing(false)
            .aq_enabled(true);
        let cfg_no_aq = EncoderConfig::ycbcr(75, ChromaSubsampling::Quarter)
            .progressive(false)
            .restart_mcu_rows(2)
            .deringing(true)
            .aq_enabled(false);

        let j_on = cfg_on.encode_bytes_parallel(&pixels, w, h).unwrap();
        let j_no_dering = cfg_no_dering.encode_bytes_parallel(&pixels, w, h).unwrap();
        let j_no_aq = cfg_no_aq.encode_bytes_parallel(&pixels, w, h).unwrap();

        assert_ne!(
            j_on, j_no_dering,
            "encode_bytes_parallel must honor deringing(false)"
        );
        assert_ne!(
            j_on, j_no_aq,
            "encode_bytes_parallel must honor aq_enabled(false)"
        );
    }

    #[test]
    fn test_deringing_hdr_f32_and_q100_checkerboard_no_overflow() {
        use crate::decode::Decoder;

        // 1. Out-of-range HDR f32 (> 1.0) in both YCbCr and XYB with deringing on
        let (w, h) = (32u32, 32u32);
        let mut hdr = vec![2.5f32; (w * h * 3) as usize];
        // Leave a dark stripe so deringing finds mixed blocks
        for x in 0..w as usize {
            hdr[x * 3] = 0.0;
            hdr[x * 3 + 1] = 0.0;
            hdr[x * 3 + 2] = 0.0;
        }
        let hdr_bytes: &[u8] = bytemuck::cast_slice(&hdr);

        // YCbCr clamps linear 2.5 to white;
        // XYB preserves > 1.0 luma (scaled_y * 255 > 255, triggering negative
        // deringing DC headroom) and must decode to white (>= 250), never wrap dark.
        for (cfg, min_luma) in [
            (
                EncoderConfig::ycbcr(90, ChromaSubsampling::None).deringing(true),
                250u8,
            ),
            (
                EncoderConfig::xyb(90, XybSubsampling::Full).deringing(true),
                250u8,
            ),
        ] {
            let jpeg = cfg
                .encode_bytes(hdr_bytes, w, h, PixelLayout::RgbF32Linear)
                .expect("HDR f32 encode with deringing");
            let dec = Decoder::new()
                .decode(&jpeg, enough::Unstoppable)
                .expect("HDR f32 decode");
            let px = dec.pixels_u8().unwrap();
            let mid = ((16 * w + 16) * 3) as usize;
            assert!(
                px[mid] >= min_luma && px[mid + 1] >= min_luma && px[mid + 2] >= min_luma,
                "HDR interior corrupted: {:?} (expected >= {min_luma})",
                &px[mid..mid + 3]
            );
        }

        // 2. Q=100 alternating 0/255 checkerboard with deringing enabled
        let mut checker = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = if (x + y) % 2 == 0 { 255 } else { 0 };
                let i = ((y * w + x) * 3) as usize;
                checker[i] = v;
                checker[i + 1] = v;
                checker[i + 2] = v;
            }
        }
        let jpeg = EncoderConfig::ycbcr(100, ChromaSubsampling::None)
            .deringing(true)
            .progressive(false)
            .encode_bytes(&checker, w, h, PixelLayout::Rgb8Srgb)
            .expect("Q100 checkerboard encode");
        let dec = Decoder::new()
            .decode(&jpeg, enough::Unstoppable)
            .expect("Q100 checkerboard decode");
        assert_eq!(dec.width(), w);
        assert_eq!(dec.height(), h);
    }

    #[test]
    fn qybr_icc_profile_builder_roundtrip() {
        let cfg = EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter);
        assert_eq!(cfg.get_qybr_icc_profile(), QYbrIccProfile::Auto);
        let cfg = cfg.qybr_icc_profile(QYbrIccProfile::Accurate);
        assert_eq!(cfg.get_qybr_icc_profile(), QYbrIccProfile::Accurate);
        let cfg = cfg.qybr_icc_profile(QYbrIccProfile::Compact);
        assert_eq!(cfg.get_qybr_icc_profile(), QYbrIccProfile::Compact);
    }
}
