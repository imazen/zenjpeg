//! Automatic color-space & subsampling selection across `(YCbCr / XYB / QYbr) × (subsampled / full)`.
//!
//! Different images favor different JPEG color spaces and chroma resolutions:
//!
//! - Photographic images often favor `QYbr ByQuarter` or `XYB BQuarter` over `YCbCr 4:2:0`.
//! - Sharp graphics, screenshots, and saturated edges often favor full chroma (`QYbr Full`,
//!   `XYB Full`, or `YCbCr 4:4:4`) because 2×2 chroma subsampling creates large perceptual error.
//! - Very small images can favor `YCbCr` because it carries no embedded ICC profile overhead.
//!
//! [`AutoPick`] evaluates a configurable [`CandidateSet`] (defaulting to all 6
//! `(YCbCr / XYB / QYbr) × (subsampled / full)` modes), decodes each candidate with `zenjpeg`
//! (or a caller-supplied [`DecodeConfig`]), scores it using any [`QualityScorer`] (closure via
//! [`FnScorer`], custom trait impl, or [`ZensimScorer`] under the default-off `auto-pick`
//! Cargo feature), and returns the winning JPEG bitstream plus per-candidate diagnostics.
//!
//! # Objectives
//!
//! - [`PickObjective::RateDistortion`]: single pass per candidate (~6× encode), maximizing
//!   `score - lambda * ln(bytes)` along the local rate-distortion tangent.
//! - [`PickObjective::TargetScore`]: bracketed secant search per candidate (with branch-and-bound
//!   pruning) finding the smallest bitstream achieving `score >= min_score`.
//! - [`PickObjective::MaxBytes`]: encode-only log-bytes secant search per candidate finding the
//!   highest quality fitting `bytes <= max_bytes`, followed by one decode+score per candidate to
//!   pick the highest visual quality within the byte budget.

use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use enough::Stop;

use crate::decode::DecodeConfig;
use crate::encode::encoder_config::EncoderConfig;
use crate::encode::encoder_types::{
    ChromaSubsampling, ColorMode, PixelLayout, QYbrSubsampling, Quality, XybSubsampling,
};
use crate::error::{Error, Result};
use crate::foundation::alloc::checked_size_2d;
use crate::types::PixelFormat;

/// Set of candidate [`ColorMode`]s evaluated by [`AutoPick`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateSet {
    modes: Vec<ColorMode>,
}

impl Default for CandidateSet {
    fn default() -> Self {
        Self::all()
    }
}

impl CandidateSet {
    /// All 6 `(YCbCr / XYB / QYbr) × (subsampled / full)` modes (default).
    #[must_use]
    pub fn all() -> Self {
        Self {
            modes: vec![
                ColorMode::YCbCr {
                    subsampling: ChromaSubsampling::Quarter,
                },
                ColorMode::YCbCr {
                    subsampling: ChromaSubsampling::None,
                },
                ColorMode::Xyb {
                    subsampling: XybSubsampling::BQuarter,
                },
                ColorMode::Xyb {
                    subsampling: XybSubsampling::Full,
                },
                ColorMode::QYbr {
                    subsampling: QYbrSubsampling::ByQuarter,
                },
                ColorMode::QYbr {
                    subsampling: QYbrSubsampling::Full,
                },
            ],
        }
    }

    /// The 3 chroma-subsampled modes (`YCbCr 4:2:0`, `XYB BQuarter`, `QYbr ByQuarter`).
    #[must_use]
    pub fn subsampled() -> Self {
        Self {
            modes: vec![
                ColorMode::YCbCr {
                    subsampling: ChromaSubsampling::Quarter,
                },
                ColorMode::Xyb {
                    subsampling: XybSubsampling::BQuarter,
                },
                ColorMode::QYbr {
                    subsampling: QYbrSubsampling::ByQuarter,
                },
            ],
        }
    }

    /// The 3 full-resolution modes (`YCbCr 4:4:4`, `XYB Full`, `QYbr Full`).
    #[must_use]
    pub fn full() -> Self {
        Self {
            modes: vec![
                ColorMode::YCbCr {
                    subsampling: ChromaSubsampling::None,
                },
                ColorMode::Xyb {
                    subsampling: XybSubsampling::Full,
                },
                ColorMode::QYbr {
                    subsampling: QYbrSubsampling::Full,
                },
            ],
        }
    }

    /// Only standard YCbCr modes (`4:2:0` and `4:4:4`), for maximum legacy decoder compatibility
    /// with zero embedded ICC profile overhead.
    #[must_use]
    pub fn ycbcr_only() -> Self {
        Self {
            modes: vec![
                ColorMode::YCbCr {
                    subsampling: ChromaSubsampling::Quarter,
                },
                ColorMode::YCbCr {
                    subsampling: ChromaSubsampling::None,
                },
            ],
        }
    }

    /// The 4 fast-decode modes (`YCbCr 4:2:0/4:4:4` and `QYbr ByQuarter/Full`), skipping XYB's
    /// floating-point decode path.
    #[must_use]
    pub fn fast_decode() -> Self {
        Self {
            modes: vec![
                ColorMode::YCbCr {
                    subsampling: ChromaSubsampling::Quarter,
                },
                ColorMode::YCbCr {
                    subsampling: ChromaSubsampling::None,
                },
                ColorMode::QYbr {
                    subsampling: QYbrSubsampling::ByQuarter,
                },
                ColorMode::QYbr {
                    subsampling: QYbrSubsampling::Full,
                },
            ],
        }
    }

    /// Custom candidate list. Duplicate modes are removed while preserving first-seen order.
    #[must_use]
    pub fn custom(modes: impl IntoIterator<Item = ColorMode>) -> Self {
        let mut dedup = Vec::new();
        for mode in modes {
            if !dedup.contains(&mode) {
                dedup.push(mode);
            }
        }
        Self { modes: dedup }
    }

    /// Candidate modes in evaluation order.
    #[must_use]
    pub fn modes(&self) -> &[ColorMode] {
        &self.modes
    }

    /// Number of candidate modes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.modes.len()
    }

    /// Whether the candidate set is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.modes.is_empty()
    }
}

/// Optimization objective for [`AutoPick`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum PickObjective {
    /// Single pass per candidate at the base [`EncoderConfig`]'s quality.
    ///
    /// Maximizes Lagrangian rate-distortion utility `score - lambda * ln(bytes)`.
    /// When `lambda` is `None`, uses [`default_rd_lambda`] calibrated for a 0–100
    /// perceptual score scale (such as `zensim` or `SSIMULACRA2`).
    RateDistortion {
        /// Optional explicit rate-distortion slope `d(score) / d(ln(bytes))`.
        /// Must be finite and non-negative when set.
        lambda: Option<f64>,
    },
    /// Quality search per candidate to achieve `score >= min_score` at minimum file size.
    ///
    /// Uses safeguarded secant/bisection search with branch-and-bound pruning.
    TargetScore {
        /// Minimum acceptable quality score (higher = better).
        min_score: f64,
        /// Early-stop score overshoot tolerance above `min_score` (default `0.25`).
        tolerance: f64,
        /// Maximum quality probes per candidate (default `6`, clamped to `1..=20`).
        max_iters: u8,
    },
    /// Quality search per candidate to stay within `bytes <= max_bytes` at maximum score.
    ///
    /// Uses encode-only log-bytes secant search (zero decodes during search), then decodes
    /// and scores each candidate once at its best feasible quality.
    MaxBytes {
        /// Hard output size ceiling in bytes.
        max_bytes: usize,
        /// Maximum quality probes per candidate (default `6`, clamped to `1..=20`).
        max_iters: u8,
    },
}

impl Default for PickObjective {
    fn default() -> Self {
        Self::rate_distortion()
    }
}

impl PickObjective {
    /// Single-pass rate-distortion pick using the default quality-calibrated `lambda`.
    #[must_use]
    pub const fn rate_distortion() -> Self {
        Self::RateDistortion { lambda: None }
    }

    /// Single-pass rate-distortion pick with an explicit `lambda = d(score) / d(ln(bytes))`.
    #[must_use]
    pub const fn rate_distortion_with_lambda(lambda: f64) -> Self {
        Self::RateDistortion {
            lambda: Some(lambda),
        }
    }

    /// Search each candidate for the smallest file achieving `score >= min_score`.
    #[must_use]
    pub const fn target_score(min_score: f64) -> Self {
        Self::TargetScore {
            min_score,
            tolerance: 0.25,
            max_iters: 5,
        }
    }

    /// Search each candidate for the highest score fitting `bytes <= max_bytes`.
    #[must_use]
    pub const fn max_bytes(max_bytes: usize) -> Self {
        Self::MaxBytes {
            max_bytes,
            max_iters: 6,
        }
    }
}

/// Default rate-distortion slope `lambda = d(score) / d(ln(bytes))` for a 0–100 perceptual
/// score scale (`zensim` / `SSIMULACRA2`) as a function of internal quality `q` (`0..=100`).
///
/// Piecewise-linear over empirical median RD slopes measured on training photos and graphics.
#[must_use]
pub fn default_rd_lambda(quality: f32) -> f64 {
    // Knots (internal quality, median d(zensim)/d(ln(bytes))) calibrated on TRAIN (n=30, 180 curves).
    const KNOTS: [(f64, f64); 7] = [
        (30.0, 33.6),
        (45.0, 30.8),
        (60.0, 25.4),
        (75.0, 20.3),
        (85.0, 15.8),
        (92.0, 11.2),
        (96.0, 8.5),
    ];
    let q = f64::from(quality);
    if q <= KNOTS[0].0 {
        return KNOTS[0].1;
    }
    let last = KNOTS[KNOTS.len() - 1];
    if q >= last.0 {
        return last.1;
    }
    for pair in KNOTS.windows(2) {
        let (q0, l0) = pair[0];
        let (q1, l1) = pair[1];
        if q <= q1 {
            let t = (q - q0) / (q1 - q0);
            return l0 + t * (l1 - l0);
        }
    }
    last.1
}

/// Prepared per-image reference state for scoring decoded candidates.
///
/// Must be `Send + Sync` so multiple candidates can be scored concurrently when
/// the `parallel` feature is enabled.
pub trait PreparedScorer: Send + Sync {
    /// Score a decoded packed `RGB8` sRGB image (`width * height * 3` bytes) against
    /// the prepared reference. Higher scores must indicate better visual quality.
    fn score(&self, decoded_rgb: &[u8]) -> Result<f64>;
}

/// Pluggable perceptual quality scorer for [`AutoPick`].
///
/// Reference analysis (e.g., building a multi-scale pyramid) runs once in
/// [`prepare`](Self::prepare) and is reused across every candidate and search iteration.
pub trait QualityScorer {
    /// Per-image prepared reference handle.
    type Prepared<'a>: PreparedScorer
    where
        Self: 'a;

    /// Prepare reference state for a packed `RGB8` sRGB image (`width * height * 3` bytes).
    fn prepare<'a>(
        &'a self,
        original_rgb: &'a [u8],
        width: u32,
        height: u32,
    ) -> Result<Self::Prepared<'a>>;
}

/// Adapter wrapping a closure `Fn(&[u8], &[u8], u32, u32) -> Result<f64>` as a [`QualityScorer`].
///
/// The closure receives `(original_rgb, decoded_rgb, width, height)` in packed `RGB8` sRGB
/// layout and must return a finite score where higher = better.
#[derive(Clone, Copy, Debug)]
pub struct FnScorer<F>(F);

impl<F> FnScorer<F>
where
    F: Fn(&[u8], &[u8], u32, u32) -> Result<f64> + Send + Sync,
{
    /// Wrap a scoring closure.
    #[must_use]
    pub const fn new(f: F) -> Self {
        Self(f)
    }
}

/// Prepared handle for [`FnScorer`].
pub struct PreparedFnScorer<'a, F> {
    f: &'a F,
    original_rgb: &'a [u8],
    width: u32,
    height: u32,
}

impl<F> PreparedScorer for PreparedFnScorer<'_, F>
where
    F: Fn(&[u8], &[u8], u32, u32) -> Result<f64> + Send + Sync,
{
    fn score(&self, decoded_rgb: &[u8]) -> Result<f64> {
        (self.f)(self.original_rgb, decoded_rgb, self.width, self.height)
    }
}

impl<F> QualityScorer for FnScorer<F>
where
    F: Fn(&[u8], &[u8], u32, u32) -> Result<f64> + Send + Sync,
{
    type Prepared<'a>
        = PreparedFnScorer<'a, F>
    where
        Self: 'a;

    fn prepare<'a>(
        &'a self,
        original_rgb: &'a [u8],
        width: u32,
        height: u32,
    ) -> Result<Self::Prepared<'a>> {
        Ok(PreparedFnScorer {
            f: &self.0,
            original_rgb,
            width,
            height,
        })
    }
}

/// Built-in [`QualityScorer`] backed by [`zensim::Zensim`] (`auto-pick` Cargo feature).
///
/// Precomputes the reference XYB pyramid once per image via
/// [`zensim::Zensim::precompute_reference`] and reuses it across all candidates.
#[cfg(feature = "auto-pick")]
#[derive(Clone, Copy, Debug)]
pub struct ZensimScorer {
    profile: zensim::ZensimProfile,
    parallel: bool,
}

#[cfg(feature = "auto-pick")]
impl Default for ZensimScorer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "auto-pick")]
impl ZensimScorer {
    /// Create a scorer using [`zensim::ZensimProfile::codec_target()`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            profile: zensim::ZensimProfile::codec_target(),
            parallel: true,
        }
    }

    /// Create a scorer with an explicit [`zensim::ZensimProfile`].
    #[must_use]
    pub fn with_profile(profile: zensim::ZensimProfile) -> Self {
        Self {
            profile,
            parallel: true,
        }
    }

    /// Control internal `zensim` multithreading (default `true`; ignored unless `parallel`
    /// feature is enabled).
    #[must_use]
    pub fn with_parallel(mut self, parallel: bool) -> Self {
        self.parallel = parallel;
        self
    }
}

/// Prepared reference pyramid for [`ZensimScorer`].
#[cfg(feature = "auto-pick")]
pub struct PreparedZensimScorer {
    zensim: zensim::Zensim,
    reference: zensim::PrecomputedReference,
    width: usize,
    height: usize,
}

#[cfg(feature = "auto-pick")]
impl PreparedScorer for PreparedZensimScorer {
    fn score(&self, decoded_rgb: &[u8]) -> Result<f64> {
        let pixels: &[[u8; 3]] = bytemuck::try_cast_slice(decoded_rgb)
            .map_err(|_| Error::internal("decoded RGB8 slice length not divisible by 3"))?;
        let dst = zensim::RgbSlice::new(pixels, self.width, self.height);
        let res = self
            .zensim
            .compute_with_ref(&self.reference, &dst)
            .map_err(|e| Error::invalid_config(alloc::format!("zensim scoring failed: {e}")))?;
        Ok(res.score())
    }
}

#[cfg(feature = "auto-pick")]
impl QualityScorer for ZensimScorer {
    type Prepared<'a>
        = PreparedZensimScorer
    where
        Self: 'a;

    fn prepare<'a>(
        &'a self,
        original_rgb: &'a [u8],
        width: u32,
        height: u32,
    ) -> Result<Self::Prepared<'a>> {
        let pixels: &[[u8; 3]] = bytemuck::try_cast_slice(original_rgb)
            .map_err(|_| Error::internal("original RGB8 slice length not divisible by 3"))?;
        let z = zensim::Zensim::new(self.profile).with_parallel(self.parallel);
        let src = zensim::RgbSlice::new(pixels, width as usize, height as usize);
        let reference = z
            .precompute_reference(&src)
            .map_err(|e| Error::invalid_config(alloc::format!("zensim precompute failed: {e}")))?;
        Ok(PreparedZensimScorer {
            zensim: z,
            reference,
            width: width as usize,
            height: height as usize,
        })
    }
}

/// Diagnostic summary for a single candidate [`ColorMode`] evaluated by [`AutoPick`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CandidateOutcome {
    color_mode: ColorMode,
    quality: f32,
    bytes: usize,
    score: f64,
    rd_utility: Option<f64>,
    encodes: u32,
    target_met: bool,
    pruned: bool,
}

impl CandidateOutcome {
    /// Candidate color mode.
    #[must_use]
    pub const fn color_mode(&self) -> ColorMode {
        self.color_mode
    }

    /// Final internal quality evaluated for this candidate.
    #[must_use]
    pub const fn quality(&self) -> f32 {
        self.quality
    }

    /// Final encoded JPEG size in bytes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Perceptual quality score returned by the scorer.
    #[must_use]
    pub const fn score(&self) -> f64 {
        self.score
    }

    /// Rate-distortion utility `score - lambda * ln(bytes)` (present for [`PickObjective::RateDistortion`]).
    #[must_use]
    pub const fn rd_utility(&self) -> Option<f64> {
        self.rd_utility
    }

    /// Number of encode probes performed for this candidate.
    #[must_use]
    pub const fn encodes(&self) -> u32 {
        self.encodes
    }

    /// Whether this candidate satisfied the requested target (`true` for `RateDistortion`).
    #[must_use]
    pub const fn target_met(&self) -> bool {
        self.target_met
    }

    /// Whether search stopped early via branch-and-bound pruning.
    #[must_use]
    pub const fn pruned(&self) -> bool {
        self.pruned
    }
}

/// Output of [`AutoPick`]: winning JPEG bytes and per-candidate diagnostics.
#[derive(Clone, Debug)]
pub struct AutoPickResult {
    jpeg: Vec<u8>,
    chosen: ColorMode,
    chosen_quality: f32,
    chosen_score: f64,
    target_met: bool,
    candidates: Vec<CandidateOutcome>,
}

impl AutoPickResult {
    /// Winning encoded JPEG bytes.
    #[must_use]
    pub fn jpeg(&self) -> &[u8] {
        &self.jpeg
    }

    /// Consume the result and return the winning JPEG bytes.
    #[must_use]
    pub fn into_jpeg(self) -> Vec<u8> {
        self.jpeg
    }

    /// Winning [`ColorMode`].
    #[must_use]
    pub const fn chosen(&self) -> ColorMode {
        self.chosen
    }

    /// Internal quality used for the winning JPEG.
    #[must_use]
    pub const fn chosen_quality(&self) -> f32 {
        self.chosen_quality
    }

    /// Perceptual quality score of the winning JPEG.
    #[must_use]
    pub const fn chosen_score(&self) -> f64 {
        self.chosen_score
    }

    /// Whether the chosen JPEG satisfied the objective constraint (`true` for `RateDistortion`,
    /// `score >= min_score` for `TargetScore`, `bytes <= max_bytes` for `MaxBytes`).
    #[must_use]
    pub const fn target_met(&self) -> bool {
        self.target_met
    }

    /// Diagnostic outcome for every candidate mode in [`CandidateSet`] order.
    #[must_use]
    pub fn candidates(&self) -> &[CandidateOutcome] {
        &self.candidates
    }

    /// Total encode probes executed across all candidates.
    #[must_use]
    pub fn total_encodes(&self) -> u32 {
        self.candidates.iter().map(|c| c.encodes).sum()
    }
}

/// Builder that automatically encodes across multiple `(color space × subsampling)` modes
/// and picks the best bitstream under a [`PickObjective`].
#[derive(Clone, Debug)]
pub struct AutoPick {
    base_config: EncoderConfig,
    candidates: CandidateSet,
    objective: PickObjective,
    decoder: Option<DecodeConfig>,
    min_quality: f32,
    max_quality: f32,
    #[cfg(feature = "parallel")]
    parallel_candidates: bool,
}

impl AutoPick {
    /// Create a new [`AutoPick`] builder inheriting encoding settings (progressive/baseline,
    /// trellis, AQ, deringing, restart markers, metadata segments, QYbr ICC policy, etc.)
    /// from `base_config`.
    ///
    /// Defaults to [`CandidateSet::all()`] (all 6 modes), [`PickObjective::rate_distortion()`],
    /// and native `zenjpeg` decoding (`Q.3` for `QYbr`, `f32` for `XYB`, `IdctMethod::Libjpeg`
    /// for `YCbCr`).
    #[must_use]
    pub fn new(base_config: EncoderConfig) -> Self {
        Self {
            base_config,
            candidates: CandidateSet::all(),
            objective: PickObjective::rate_distortion(),
            decoder: None,
            min_quality: 5.0,
            max_quality: 99.5,
            #[cfg(feature = "parallel")]
            parallel_candidates: true,
        }
    }

    /// Select which [`ColorMode`] candidates to evaluate.
    #[must_use]
    pub fn candidates(mut self, candidates: CandidateSet) -> Self {
        self.candidates = candidates;
        self
    }

    /// Set the selection objective ([`PickObjective::RateDistortion`],
    /// [`PickObjective::TargetScore`], or [`PickObjective::MaxBytes`]).
    #[must_use]
    pub fn objective(mut self, objective: PickObjective) -> Self {
        self.objective = objective;
        self
    }

    /// Override the [`DecodeConfig`] used to decode candidates before scoring.
    ///
    /// By default (`None`), uses native `zenjpeg` decoding (`Decoder::new().auto_orient(false)`:
    /// `Q.3` SIMD for `QYbr`, `f32` for `XYB`, `IdctMethod::Libjpeg` for `YCbCr`).
    /// Pass a custom decoder to score against e.g. `IdctMethod::Fractional` or
    /// `ChromaUpsampling::NearestNeighbor`. The configured decoder must produce 8-bit RGB output.
    #[must_use]
    pub fn decoder(mut self, decoder: DecodeConfig) -> Self {
        self.decoder = Some(decoder);
        self
    }

    /// Set quality search bounds `[min_quality, max_quality]` for [`PickObjective::TargetScore`]
    /// and [`PickObjective::MaxBytes`] (default `(5.0, 99.5)`).
    #[must_use]
    pub fn quality_bounds(mut self, min_quality: f32, max_quality: f32) -> Self {
        self.min_quality = min_quality;
        self.max_quality = max_quality;
        self
    }

    /// Evaluate candidates concurrently across threads via `rayon` (default `true`).
    #[cfg(feature = "parallel")]
    #[must_use]
    pub fn parallel_candidates(mut self, parallel: bool) -> Self {
        self.parallel_candidates = parallel;
        self
    }

    /// Encode packed `RGB8` sRGB input (`width * height * 3` bytes) using a pluggable scorer.
    pub fn encode_rgb8<S: QualityScorer>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        scorer: &S,
        stop: impl Stop,
    ) -> Result<AutoPickResult> {
        self.validate(rgb.len(), width, height)?;
        stop.check()?;

        let prepared = scorer.prepare(rgb, width, height)?;
        stop.check()?;

        let run_parallel = self.should_run_parallel();
        let eval_results = self.evaluate_all(rgb, width, height, &prepared, &stop, run_parallel)?;
        self.select_winner(eval_results)
    }

    /// Encode an 8-bit sRGB pixel buffer in `layout` (`Rgb8Srgb`, `Bgr8Srgb`, `Rgba8Srgb`,
    /// `Rgbx8Srgb`, `Bgra8Srgb`, `Bgrx8Srgb`, or `Gray8Srgb`) using a pluggable scorer.
    pub fn encode_bytes<S: QualityScorer>(
        &self,
        data: &[u8],
        width: u32,
        height: u32,
        layout: PixelLayout,
        scorer: &S,
        stop: impl Stop,
    ) -> Result<AutoPickResult> {
        if layout == PixelLayout::Rgb8Srgb {
            return self.encode_rgb8(data, width, height, scorer, stop);
        }
        let rgb = layout_to_rgb8(data, width, height, layout)?;
        self.encode_rgb8(&rgb, width, height, scorer, stop)
    }

    /// Convenience wrapper using [`ZensimScorer`] (`auto-pick` feature) on packed `RGB8` sRGB input.
    #[cfg(feature = "auto-pick")]
    pub fn encode_rgb8_zensim(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        stop: impl Stop,
    ) -> Result<AutoPickResult> {
        let scorer = ZensimScorer::new().with_parallel(!self.should_run_parallel());
        self.encode_rgb8(rgb, width, height, &scorer, stop)
    }

    /// Convenience wrapper using [`ZensimScorer`] (`auto-pick` feature) on 8-bit sRGB input.
    #[cfg(feature = "auto-pick")]
    pub fn encode_bytes_zensim(
        &self,
        data: &[u8],
        width: u32,
        height: u32,
        layout: PixelLayout,
        stop: impl Stop,
    ) -> Result<AutoPickResult> {
        let scorer = ZensimScorer::new().with_parallel(!self.should_run_parallel());
        self.encode_bytes(data, width, height, layout, &scorer, stop)
    }

    fn should_run_parallel(&self) -> bool {
        #[cfg(feature = "parallel")]
        {
            self.parallel_candidates && self.candidates.len() > 1
        }
        #[cfg(not(feature = "parallel"))]
        {
            false
        }
    }

    fn validate(&self, rgb_len: usize, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 {
            return Err(Error::invalid_dimensions(
                width,
                height,
                "dimensions must be non-zero",
            ));
        }
        let pixels = checked_size_2d(width as usize, height as usize)?;
        let expected = checked_size_2d(pixels, 3)?;
        if rgb_len != expected {
            return Err(Error::invalid_buffer_size(expected, rgb_len));
        }
        if self.candidates.is_empty() {
            return Err(Error::invalid_config(
                "AutoPick requires at least one candidate ColorMode".into(),
            ));
        }
        if !self.min_quality.is_finite()
            || !self.max_quality.is_finite()
            || self.min_quality < 1.0
            || self.max_quality > 100.0
            || self.min_quality >= self.max_quality
        {
            return Err(Error::invalid_config(
                "AutoPick quality_bounds must satisfy 1.0 <= min_quality < max_quality <= 100.0"
                    .into(),
            ));
        }
        match self.objective {
            PickObjective::RateDistortion { lambda } => {
                if let Some(l) = lambda
                    && (!l.is_finite() || l < 0.0)
                {
                    return Err(Error::invalid_config(
                        "PickObjective::RateDistortion lambda must be finite and >= 0".into(),
                    ));
                }
            }
            PickObjective::TargetScore {
                min_score,
                tolerance,
                max_iters,
            } => {
                if !min_score.is_finite() || !tolerance.is_finite() || tolerance < 0.0 {
                    return Err(Error::invalid_config(
                        "PickObjective::TargetScore requires finite min_score and tolerance >= 0"
                            .into(),
                    ));
                }
                if max_iters == 0 {
                    return Err(Error::invalid_config(
                        "PickObjective::TargetScore max_iters must be >= 1".into(),
                    ));
                }
            }
            PickObjective::MaxBytes {
                max_bytes,
                max_iters,
            } => {
                if max_bytes == 0 || max_iters == 0 {
                    return Err(Error::invalid_config(
                        "PickObjective::MaxBytes requires max_bytes > 0 and max_iters >= 1".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn evaluate_all<P: PreparedScorer, T: Stop>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        prepared: &P,
        stop: &T,
        run_parallel: bool,
    ) -> Result<Vec<CandidateEval>> {
        let best_feasible_bytes = AtomicUsize::new(usize::MAX);
        let eval_one = |&mode: &ColorMode| -> Result<CandidateEval> {
            self.evaluate_candidate(
                mode,
                rgb,
                width,
                height,
                prepared,
                stop,
                run_parallel,
                &best_feasible_bytes,
            )
        };

        #[cfg(feature = "parallel")]
        if run_parallel {
            use rayon::prelude::*;
            return self
                .candidates
                .modes
                .par_iter()
                .map(eval_one)
                .collect::<Result<Vec<_>>>();
        }

        self.candidates
            .modes
            .iter()
            .map(eval_one)
            .collect::<Result<Vec<_>>>()
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_candidate<P: PreparedScorer, T: Stop>(
        &self,
        mode: ColorMode,
        rgb: &[u8],
        width: u32,
        height: u32,
        prepared: &P,
        stop: &T,
        inner_single_thread: bool,
        best_feasible_bytes: &AtomicUsize,
    ) -> Result<CandidateEval> {
        stop.check()?;
        match self.objective {
            PickObjective::RateDistortion { lambda } => {
                let q = self.base_config.quality;
                let q_internal = q.to_internal();
                let lam = lambda.unwrap_or_else(|| default_rd_lambda(q_internal));
                let jpeg =
                    self.encode_once(mode, q, rgb, width, height, stop, inner_single_thread)?;
                let score = self.decode_and_score(
                    &jpeg,
                    width,
                    height,
                    prepared,
                    stop,
                    inner_single_thread,
                )?;
                let bytes = jpeg.len();
                let utility = score - lam * (bytes.max(1) as f64).ln();
                Ok(CandidateEval {
                    jpeg,
                    outcome: CandidateOutcome {
                        color_mode: mode,
                        quality: q_internal,
                        bytes,
                        score,
                        rd_utility: Some(utility),
                        encodes: 1,
                        target_met: true,
                        pruned: false,
                    },
                })
            }
            PickObjective::TargetScore {
                min_score,
                tolerance,
                max_iters,
            } => self.search_target_score(
                mode,
                min_score,
                tolerance,
                max_iters.clamp(1, 20),
                rgb,
                width,
                height,
                prepared,
                stop,
                inner_single_thread,
                best_feasible_bytes,
            ),
            PickObjective::MaxBytes {
                max_bytes,
                max_iters,
            } => self.search_max_bytes(
                mode,
                max_bytes,
                max_iters.clamp(1, 20),
                rgb,
                width,
                height,
                prepared,
                stop,
                inner_single_thread,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn search_target_score<P: PreparedScorer, T: Stop>(
        &self,
        mode: ColorMode,
        min_score: f64,
        tolerance: f64,
        max_iters: u8,
        rgb: &[u8],
        width: u32,
        height: u32,
        prepared: &P,
        stop: &T,
        inner_single_thread: bool,
        best_feasible_bytes: &AtomicUsize,
    ) -> Result<CandidateEval> {
        let q_min = self.min_quality;
        let q_max = self.max_quality;
        // Heuristic starting quality: for 0-100 perceptual scales, use the calibrated
        // ApproxSsim2 mapping; for custom scales (e.g. -butteraugli, PSNR), start at
        // the base config's quality.
        let mut q = if (40.0..=99.0).contains(&min_score) {
            Quality::ApproxSsim2(min_score as f32).to_internal()
        } else {
            self.base_config.quality.to_internal()
        }
        .clamp(q_min, q_max);

        let mut lo: Option<(f32, f64)> = None;
        let mut hi: Option<(f32, f64)> = None;
        let mut prev_infeasible: Option<(f32, f64)> = None;
        let mut prev_feasible: Option<(f32, f64)> = None;

        let mut best_feasible: Option<(f32, Vec<u8>, f64)> = None;
        let mut best_any: Option<(f32, Vec<u8>, f64)> = None;
        let mut encodes = 0u32;
        let mut pruned = false;

        for iter in 0..max_iters {
            stop.check()?;
            let jpeg = self.encode_once(
                mode,
                Quality::ApproxJpegli(q),
                rgb,
                width,
                height,
                stop,
                inner_single_thread,
            )?;
            encodes += 1;
            let bytes = jpeg.len();
            let score =
                self.decode_and_score(&jpeg, width, height, prepared, stop, inner_single_thread)?;

            if score >= min_score {
                best_feasible_bytes.fetch_min(bytes, Ordering::Relaxed);
                let replace = match &best_feasible {
                    None => true,
                    Some((_, best_j, best_s)) => {
                        bytes < best_j.len() || (bytes == best_j.len() && score > *best_s)
                    }
                };
                if replace {
                    best_feasible = Some((q, jpeg, score));
                }
                prev_feasible = hi;
                hi = Some((q, score));
            } else {
                let replace = match &best_any {
                    None => true,
                    Some((_, best_j, best_s)) => {
                        score > *best_s || ((score - *best_s).abs() < 1e-9 && bytes < best_j.len())
                    }
                };
                if replace {
                    best_any = Some((q, jpeg, score));
                }
                prev_infeasible = lo;
                lo = Some((q, score));

                // Exact-safe branch-and-bound: if this infeasible probe already costs > 1.02x
                // the best feasible bytes found by another candidate, raising quality can only
                // increase file size further.
                let global_best = best_feasible_bytes.load(Ordering::Relaxed);
                if global_best < usize::MAX && (bytes as f64) > (global_best as f64) * 1.02 {
                    pruned = true;
                    break;
                }
            }

            if iter + 1 >= max_iters {
                break;
            }

            // Pick next probe quality.
            let next_q = match (lo, hi) {
                (Some((lq, ls)), Some((hq, hs))) => {
                    if hs - min_score <= tolerance || (hq - lq) <= 0.5 {
                        break;
                    }
                    let denom = (hs - ls).max(1e-6);
                    let t = ((min_score - ls) / denom).clamp(0.15, 0.85) as f32;
                    lq + t * (hq - lq)
                }
                (Some((lq, ls)), None) => {
                    if (q_max - lq) < 0.25 {
                        break;
                    }
                    if iter + 2 == max_iters {
                        // Last remaining probe: check q_max directly to establish feasibility.
                        q_max
                    } else if let Some((pq, ps)) = prev_infeasible
                        && (lq - pq).abs() > 0.5
                        && (ls - ps) > 1e-4
                    {
                        let slope = (ls - ps) / f64::from(lq - pq);
                        let est = f64::from(lq) + (min_score - ls) / slope;
                        (est as f32).clamp((lq + 4.0).min(q_max), q_max)
                    } else {
                        (lq + ((q_max - lq) * 0.55).max(8.0)).min(q_max)
                    }
                }
                (None, Some((hq, hs))) => {
                    if hs - min_score <= tolerance || (hq - q_min) < 0.25 {
                        break;
                    }
                    if let Some((pq, ps)) = prev_feasible
                        && (pq - hq).abs() > 0.5
                        && (ps - hs) > 1e-4
                    {
                        let slope = (ps - hs) / f64::from(pq - hq);
                        let est = f64::from(hq) - (hs - min_score) / slope;
                        (est as f32).clamp(q_min, (hq - 2.0).max(q_min))
                    } else {
                        let step = (((hs - min_score) * 1.8) as f32)
                            .clamp(5.0, ((hq - q_min) * 0.6).max(5.0));
                        (hq - step).max(q_min)
                    }
                }
                (None, None) => unreachable!(),
            };

            if (next_q - q).abs() < 0.2 {
                break;
            }
            q = next_q.clamp(q_min, q_max);
        }

        let (target_met, (chosen_q, jpeg, score)) = match best_feasible {
            Some(best) => (true, best),
            None => (false, best_any.expect("at least one probe ran")),
        };
        let bytes = jpeg.len();
        Ok(CandidateEval {
            jpeg,
            outcome: CandidateOutcome {
                color_mode: mode,
                quality: chosen_q,
                bytes,
                score,
                rd_utility: None,
                encodes,
                target_met,
                pruned,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn search_max_bytes<P: PreparedScorer, T: Stop>(
        &self,
        mode: ColorMode,
        max_bytes: usize,
        max_iters: u8,
        rgb: &[u8],
        width: u32,
        height: u32,
        prepared: &P,
        stop: &T,
        inner_single_thread: bool,
    ) -> Result<CandidateEval> {
        let q_min = self.min_quality;
        let q_max = self.max_quality;
        let mut q = self.base_config.quality.to_internal().clamp(q_min, q_max);

        let mut lo: Option<(f32, usize)> = None; // feasible: bytes <= max_bytes
        let mut hi: Option<(f32, usize)> = None; // infeasible: bytes > max_bytes
        let mut best_feasible: Option<(f32, Vec<u8>)> = None;
        let mut smallest: Option<(f32, Vec<u8>)> = None;
        let mut encodes = 0u32;

        let target_ln = (max_bytes as f64).ln();

        // Encode-only search: zero decodes or metric calls until best q is found.
        for iter in 0..max_iters {
            stop.check()?;
            let jpeg = self.encode_once(
                mode,
                Quality::ApproxJpegli(q),
                rgb,
                width,
                height,
                stop,
                inner_single_thread,
            )?;
            encodes += 1;
            let bytes = jpeg.len();

            if bytes <= max_bytes {
                let replace = match &best_feasible {
                    None => true,
                    Some((best_q, best_j)) => {
                        q > *best_q || ((q - *best_q).abs() < 1e-6 && bytes > best_j.len())
                    }
                };
                if replace {
                    best_feasible = Some((q, jpeg));
                }
                lo = Some((q, bytes));
            } else {
                let replace = match &smallest {
                    None => true,
                    Some((_, small_j)) => bytes < small_j.len(),
                };
                if replace {
                    smallest = Some((q, jpeg));
                }
                hi = Some((q, bytes));
            }

            if iter + 1 >= max_iters {
                break;
            }

            let next_q = match (lo, hi) {
                (Some((lq, lb)), Some((hq, hb))) => {
                    if (max_bytes - lb) * 100 <= max_bytes || (hq - lq) <= 0.5 {
                        break;
                    }
                    let l_ln = (lb.max(1) as f64).ln();
                    let h_ln = (hb.max(1) as f64).ln();
                    let denom = (h_ln - l_ln).max(1e-6);
                    let t = ((target_ln - l_ln) / denom).clamp(0.15, 0.85) as f32;
                    lq + t * (hq - lq)
                }
                (Some((lq, lb)), None) => {
                    if (q_max - lq) < 0.25 || (max_bytes - lb) * 100 <= max_bytes {
                        break;
                    }
                    if iter + 2 == max_iters {
                        q_max
                    } else {
                        let ratio = (max_bytes as f64 / lb.max(1) as f64).ln();
                        let step = (ratio * 18.0).clamp(6.0, f64::from(q_max - lq)) as f32;
                        (lq + step).min(q_max)
                    }
                }
                (None, Some((hq, hb))) => {
                    if (hq - q_min) < 0.25 {
                        break;
                    }
                    if iter + 2 == max_iters {
                        q_min
                    } else {
                        let ratio = (hb as f64 / max_bytes.max(1) as f64).ln();
                        let step = (ratio * 22.0).clamp(8.0, f64::from(hq - q_min)) as f32;
                        (hq - step).max(q_min)
                    }
                }
                (None, None) => unreachable!(),
            };

            if (next_q - q).abs() < 0.2 {
                break;
            }
            q = next_q.clamp(q_min, q_max);
        }

        let (target_met, (chosen_q, jpeg)) = match best_feasible {
            Some(best) => (true, best),
            None => (false, smallest.expect("at least one probe ran")),
        };
        let bytes = jpeg.len();
        let score =
            self.decode_and_score(&jpeg, width, height, prepared, stop, inner_single_thread)?;

        Ok(CandidateEval {
            jpeg,
            outcome: CandidateOutcome {
                color_mode: mode,
                quality: chosen_q,
                bytes,
                score,
                rd_utility: None,
                encodes,
                target_met,
                pruned: false,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_once<T: Stop>(
        &self,
        mode: ColorMode,
        quality: Quality,
        rgb: &[u8],
        width: u32,
        height: u32,
        stop: &T,
        inner_single_thread: bool,
    ) -> Result<Vec<u8>> {
        stop.check()?;
        #[cfg_attr(not(feature = "parallel"), allow(unused_mut))]
        let mut cfg = self.base_config.clone().color_mode(mode).quality(quality);
        #[cfg(feature = "parallel")]
        if inner_single_thread {
            cfg.parallel = None;
        }
        #[cfg(not(feature = "parallel"))]
        let _ = inner_single_thread;

        let mut enc = cfg.encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)?;
        enc.push_packed(rgb, stop)?;
        enc.finish()
    }

    fn decode_and_score<P: PreparedScorer, T: Stop>(
        &self,
        jpeg: &[u8],
        width: u32,
        height: u32,
        prepared: &P,
        stop: &T,
        inner_single_thread: bool,
    ) -> Result<f64> {
        stop.check()?;
        let mut dec = match &self.decoder {
            Some(custom) => custom.clone(),
            None => DecodeConfig::new().auto_orient(false),
        };
        if inner_single_thread && self.decoder.is_none() {
            dec = dec.num_threads(1);
        }
        let decoded = dec.decode(jpeg, stop)?;
        if decoded.width() != width || decoded.height() != height {
            return Err(Error::internal(
                "auto_pick decoded dimensions do not match input dimensions",
            ));
        }
        let rgb = match decoded.format() {
            PixelFormat::Rgb => decoded.into_pixels_u8().ok_or_else(|| {
                Error::invalid_config("auto_pick decoder must produce u8 RGB".into())
            })?,
            PixelFormat::Gray => {
                let gray = decoded.into_pixels_u8().ok_or_else(|| {
                    Error::invalid_config("auto_pick decoder must produce u8 Gray".into())
                })?;
                let mut out = Vec::with_capacity(gray.len() * 3);
                for g in gray {
                    out.extend_from_slice(&[g, g, g]);
                }
                out
            }
            other => {
                return Err(Error::invalid_config(alloc::format!(
                    "auto_pick decoder override must produce 8-bit RGB output, got {other:?}"
                )));
            }
        };
        stop.check()?;
        let score = prepared.score(&rgb)?;
        if !score.is_finite() {
            return Err(Error::invalid_config(
                "QualityScorer returned a non-finite score".into(),
            ));
        }
        Ok(score)
    }

    fn select_winner(&self, mut evals: Vec<CandidateEval>) -> Result<AutoPickResult> {
        let winner_idx = match self.objective {
            PickObjective::RateDistortion { .. } => evals
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| {
                    let ua = a.outcome.rd_utility.unwrap_or(f64::NEG_INFINITY);
                    let ub = b.outcome.rd_utility.unwrap_or(f64::NEG_INFINITY);
                    ua.total_cmp(&ub)
                        .then_with(|| b.outcome.bytes.cmp(&a.outcome.bytes))
                        .then_with(|| ib.cmp(ia))
                })
                .map(|(i, _)| i),
            PickObjective::TargetScore { .. } => {
                let any_met = evals.iter().any(|e| e.outcome.target_met);
                if any_met {
                    evals
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| e.outcome.target_met)
                        .min_by(|(ia, a), (ib, b)| {
                            a.outcome
                                .bytes
                                .cmp(&b.outcome.bytes)
                                .then_with(|| b.outcome.score.total_cmp(&a.outcome.score))
                                .then_with(|| ia.cmp(ib))
                        })
                        .map(|(i, _)| i)
                } else {
                    evals
                        .iter()
                        .enumerate()
                        .max_by(|(ia, a), (ib, b)| {
                            a.outcome
                                .score
                                .total_cmp(&b.outcome.score)
                                .then_with(|| b.outcome.bytes.cmp(&a.outcome.bytes))
                                .then_with(|| ib.cmp(ia))
                        })
                        .map(|(i, _)| i)
                }
            }
            PickObjective::MaxBytes { .. } => {
                let any_met = evals.iter().any(|e| e.outcome.target_met);
                if any_met {
                    evals
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| e.outcome.target_met)
                        .max_by(|(ia, a), (ib, b)| {
                            a.outcome
                                .score
                                .total_cmp(&b.outcome.score)
                                .then_with(|| b.outcome.bytes.cmp(&a.outcome.bytes))
                                .then_with(|| ib.cmp(ia))
                        })
                        .map(|(i, _)| i)
                } else {
                    evals
                        .iter()
                        .enumerate()
                        .min_by(|(ia, a), (ib, b)| {
                            a.outcome
                                .bytes
                                .cmp(&b.outcome.bytes)
                                .then_with(|| b.outcome.score.total_cmp(&a.outcome.score))
                                .then_with(|| ia.cmp(ib))
                        })
                        .map(|(i, _)| i)
                }
            }
        }
        .ok_or_else(|| Error::invalid_config("AutoPick had no candidate outcomes".into()))?;

        let winning_jpeg = core::mem::take(&mut evals[winner_idx].jpeg);
        let chosen = evals[winner_idx].outcome.color_mode;
        let chosen_quality = evals[winner_idx].outcome.quality;
        let chosen_score = evals[winner_idx].outcome.score;
        let target_met = evals[winner_idx].outcome.target_met;
        let candidates = evals.into_iter().map(|e| e.outcome).collect();

        Ok(AutoPickResult {
            jpeg: winning_jpeg,
            chosen,
            chosen_quality,
            chosen_score,
            target_met,
            candidates,
        })
    }
}

struct CandidateEval {
    jpeg: Vec<u8>,
    outcome: CandidateOutcome,
}

fn layout_to_rgb8(data: &[u8], width: u32, height: u32, layout: PixelLayout) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(Error::invalid_dimensions(
            width,
            height,
            "dimensions must be non-zero",
        ));
    }
    let pixels = checked_size_2d(width as usize, height as usize)?;
    let bpp = layout.bytes_per_pixel();
    let expected = checked_size_2d(pixels, bpp)?;
    if data.len() != expected {
        return Err(Error::invalid_buffer_size(expected, data.len()));
    }
    let out_len = checked_size_2d(pixels, 3)?;
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(out_len)
        .map_err(|_| Error::allocation_failed(out_len, "auto_pick RGB8 reference buffer"))?;

    match layout {
        PixelLayout::Rgb8Srgb => rgb.extend_from_slice(data),
        PixelLayout::Bgr8Srgb => {
            for px in data.as_chunks::<3>().0 {
                rgb.extend_from_slice(&[px[2], px[1], px[0]]);
            }
        }
        PixelLayout::Rgba8Srgb | PixelLayout::Rgbx8Srgb => {
            for px in data.as_chunks::<4>().0 {
                rgb.extend_from_slice(&[px[0], px[1], px[2]]);
            }
        }
        PixelLayout::Bgra8Srgb | PixelLayout::Bgrx8Srgb => {
            for px in data.as_chunks::<4>().0 {
                rgb.extend_from_slice(&[px[2], px[1], px[0]]);
            }
        }
        PixelLayout::Gray8Srgb => {
            for &g in data {
                rgb.extend_from_slice(&[g, g, g]);
            }
        }
        _ => {
            return Err(Error::invalid_config(alloc::format!(
                "AutoPick::encode_bytes supports 8-bit sRGB layouts; got {layout:?}"
            )));
        }
    }
    Ok(rgb)
}
