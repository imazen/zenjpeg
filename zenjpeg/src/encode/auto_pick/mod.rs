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
//! [`FnScorer`], any [`zenpsy_api::PrepareReference`] metric via [`ZenpsyScorer`] /
//! [`AutoPick::encode_rgb8_zenpsy`] / [`AutoPick::encode_rgb8_zenpsy_patch_rdo`], or a custom
//! trait impl), and returns the winning JPEG bitstream plus per-candidate diagnostics.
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

mod scorer;
mod search;

pub use scorer::{
    FnScorer, PreparedFnScorer, PreparedScorer, PreparedZenpsyScorer, QualityScorer, ZenpsyScorer,
};

use alloc::vec;
use alloc::vec::Vec;

use enough::Stop;

use crate::decode::DecodeConfig;
use crate::encode::encoder_config::EncoderConfig;
use crate::encode::encoder_types::{
    ChromaSubsampling, ColorMode, PixelLayout, QYbrSubsampling, XybSubsampling,
};
use crate::error::{Error, Result};
use crate::foundation::alloc::checked_size_2d;

use search::CandidateEval;

/// Set of candidate [`ColorMode`]s evaluated by [`AutoPick`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateSet {
    pub(super) modes: Vec<ColorMode>,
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
        /// Maximum quality probes per candidate (default `5`, clamped to `1..=20`).
        max_iters: u8,
    },
    /// Quality search per candidate to stay within `bytes <= max_bytes` at maximum score.
    ///
    /// Uses encode-only log-bytes secant search (zero decodes during search), then decodes
    /// and scores each candidate once at its best feasible quality.
    MaxBytes {
        /// Hard output size ceiling in bytes.
        max_bytes: usize,
        /// Maximum quality probes per candidate (default `5`, clamped to `1..=20`).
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
    let idx = KNOTS.partition_point(|&(k, _)| k < q);
    let (q0, l0) = KNOTS[idx - 1];
    let (q1, l1) = KNOTS[idx];
    let t = (q - q0) / (q1 - q0);
    l0 + t * (l1 - l0)
}

/// Diagnostic summary for a single candidate [`ColorMode`] evaluated by [`AutoPick`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CandidateOutcome {
    pub(super) color_mode: ColorMode,
    pub(super) quality: f32,
    pub(super) bytes: usize,
    pub(super) score: f64,
    pub(super) rd_utility: Option<f64>,
    pub(super) encodes: u32,
    pub(super) target_met: bool,
    pub(super) pruned: bool,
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
    pub(super) base_config: EncoderConfig,
    pub(super) candidates: CandidateSet,
    pub(super) objective: PickObjective,
    pub(super) decoder: Option<DecodeConfig>,
    pub(super) min_quality: f32,
    pub(super) max_quality: f32,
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

    /// Convenience wrapper using any [`zenpsy_api::PrepareReference`] metric
    /// (`zensim`, `fast-ssim2`, `butteraugli`, or custom) on packed `RGB8` sRGB input.
    pub fn encode_rgb8_zenpsy<M>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        metric: &M,
        stop: impl Stop,
    ) -> Result<AutoPickResult>
    where
        M: zenpsy_api::PrepareReference,
        M::Prepared: Send,
    {
        self.validate(rgb.len(), width, height)?;
        stop.check()?;

        let scorer = ZenpsyScorer::new(metric);
        let prepared = scorer::StopAwareZenpsyScorer {
            inner: scorer.prepare_with_stop(rgb, width, height, &stop)?,
            stop: &stop,
        };
        stop.check()?;

        let run_parallel = self.should_run_parallel();
        let eval_results = self.evaluate_all(rgb, width, height, &prepared, &stop, run_parallel)?;
        self.select_winner(eval_results)
    }

    /// Convenience wrapper using any [`zenpsy_api::PrepareReference`] metric on 8-bit sRGB input.
    pub fn encode_bytes_zenpsy<M>(
        &self,
        data: &[u8],
        width: u32,
        height: u32,
        layout: PixelLayout,
        metric: &M,
        stop: impl Stop,
    ) -> Result<AutoPickResult>
    where
        M: zenpsy_api::PrepareReference,
        M::Prepared: Send,
    {
        if layout == PixelLayout::Rgb8Srgb {
            return self.encode_rgb8_zenpsy(data, width, height, metric, stop);
        }
        let rgb = layout_to_rgb8(data, width, height, layout)?;
        self.encode_rgb8_zenpsy(&rgb, width, height, metric, stop)
    }

    /// Run 3×2 [`AutoPick`] using a [`zenpsy_api::PrepareReference`] metric whose prepared
    /// reference also implements [`zenpsy_api::PreparePatchSession`], then refine the
    /// winning `(color mode, quality)` with perceptual block-level [`crate::encode::patch_rdo::PatchRdo`]
    /// while reusing the **same** prepared reference pyramid (zero duplicate reference prep).
    ///
    /// The refined bitstream is kept only when it satisfies the active [`PickObjective`]
    /// constraint and improves (or ties) the objective relative to the unrefined winner.
    pub fn encode_rgb8_zenpsy_patch_rdo<M>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        metric: &M,
        patch_rdo: crate::encode::patch_rdo::PatchRdoConfig,
        stop: impl Stop,
    ) -> Result<AutoPickResult>
    where
        M: zenpsy_api::PrepareReference,
        M::Prepared: zenpsy_api::PreparePatchSession + Send,
    {
        self.validate(rgb.len(), width, height)?;
        patch_rdo.validate()?;
        stop.check()?;

        let scorer = ZenpsyScorer::new(metric);
        let prepared = scorer::StopAwareZenpsyScorer {
            inner: scorer.prepare_with_stop(rgb, width, height, &stop)?,
            stop: &stop,
        };
        if !prepared.inner.supports_patch_session() {
            return Err(Error::invalid_config(
                "zenpsy prepared reference does not support patch sessions".into(),
            ));
        }
        stop.check()?;

        let run_parallel = self.should_run_parallel();
        let eval_results = self.evaluate_all(rgb, width, height, &prepared, &stop, run_parallel)?;
        let mut picked = self.select_winner(eval_results)?;

        let input_pref = prepared.inner.input_pref();
        let prepared_ref = prepared.inner.into_inner();
        let win_cfg = self.base_config.clone().color_mode(picked.chosen).quality(
            crate::encode::encoder_types::Quality::ApproxJpegli(picked.chosen_quality),
        );
        let refined = crate::encode::patch_rdo::PatchRdo::new(win_cfg)
            .config(patch_rdo)
            .encode_rgb8_with_prepared(rgb, width, height, &prepared_ref, &stop)?;

        // Re-score the finalized refined JPEG through the exact same decoder + metric path
        // so `chosen_score` and acceptance decisions reflect the true decoded bitstream.
        let prepared_check = scorer::StopAwareZenpsyScorer {
            inner: PreparedZenpsyScorer::from_parts(prepared_ref, width, height, input_pref)?,
            stop: &stop,
        };
        let refined_score =
            self.decode_and_score(refined.jpeg(), width, height, &prepared_check, &stop, false)?;
        let refined_bytes = refined.jpeg().len();
        let base_bytes = picked.jpeg.len();

        let accept = accept_patch_rdo_candidate(
            self.objective,
            picked.target_met,
            base_bytes,
            picked.chosen_score,
            picked.chosen_quality,
            refined_bytes,
            refined_score,
        );

        if accept {
            picked.jpeg = refined.into_jpeg();
            picked.chosen_score = refined_score;
            picked.target_met = match self.objective {
                PickObjective::RateDistortion { .. } => true,
                PickObjective::TargetScore { min_score, .. } => refined_score >= min_score,
                PickObjective::MaxBytes { max_bytes, .. } => refined_bytes <= max_bytes,
            };
        }

        Ok(picked)
    }

    /// 8-bit sRGB [`PixelLayout`] convenience wrapper for [`Self::encode_rgb8_zenpsy_patch_rdo`].
    pub fn encode_bytes_zenpsy_patch_rdo<M>(
        &self,
        data: &[u8],
        width: u32,
        height: u32,
        layout: PixelLayout,
        metric: &M,
        patch_rdo: crate::encode::patch_rdo::PatchRdoConfig,
        stop: impl Stop,
    ) -> Result<AutoPickResult>
    where
        M: zenpsy_api::PrepareReference,
        M::Prepared: zenpsy_api::PreparePatchSession + Send,
    {
        if layout == PixelLayout::Rgb8Srgb {
            return self.encode_rgb8_zenpsy_patch_rdo(data, width, height, metric, patch_rdo, stop);
        }
        let rgb = layout_to_rgb8(data, width, height, layout)?;
        self.encode_rgb8_zenpsy_patch_rdo(&rgb, width, height, metric, patch_rdo, stop)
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

    fn select_winner(&self, mut evals: Vec<CandidateEval>) -> Result<AutoPickResult> {
        let winner_idx = match self.objective {
            PickObjective::RateDistortion { .. } => evals
                .iter()
                .enumerate()
                .max_by(|(ia, a), (ib, b)| {
                    let ua = a.outcome.rd_utility.unwrap_or(f64::NEG_INFINITY);
                    let ub = b.outcome.rd_utility.unwrap_or(f64::NEG_INFINITY);
                    ua.total_cmp(&ub)
                        .then(b.outcome.bytes.cmp(&a.outcome.bytes))
                        .then(ib.cmp(ia))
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
                                .then(b.outcome.score.total_cmp(&a.outcome.score))
                                .then(ia.cmp(ib))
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
                                .then(b.outcome.bytes.cmp(&a.outcome.bytes))
                                .then(ib.cmp(ia))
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
                                .then(b.outcome.bytes.cmp(&a.outcome.bytes))
                                .then(ib.cmp(ia))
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
                                .then(b.outcome.score.total_cmp(&a.outcome.score))
                                .then(ia.cmp(ib))
                        })
                        .map(|(i, _)| i)
                }
            }
        }
        .expect("validate() ensures at least one candidate");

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
    let mut rgb =
        crate::foundation::alloc::try_with_capacity(out_len, "auto_pick RGB8 reference buffer")?;

    match layout {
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

fn accept_patch_rdo_candidate(
    objective: PickObjective,
    picked_met: bool,
    base_bytes: usize,
    base_score: f64,
    chosen_quality: f32,
    refined_bytes: usize,
    refined_score: f64,
) -> bool {
    match objective {
        PickObjective::RateDistortion { lambda } => {
            let lam = lambda.unwrap_or_else(|| default_rd_lambda(chosen_quality));
            let u_base = base_score - lam * (base_bytes.max(1) as f64).ln();
            let u_ref = refined_score - lam * (refined_bytes.max(1) as f64).ln();
            u_ref >= u_base
        }
        PickObjective::TargetScore { min_score, .. } => {
            if refined_score >= min_score {
                !picked_met
                    || refined_bytes < base_bytes
                    || (refined_bytes == base_bytes && refined_score > base_score)
            } else {
                !picked_met && refined_score > base_score
            }
        }
        PickObjective::MaxBytes { max_bytes, .. } => {
            if refined_bytes <= max_bytes {
                !picked_met
                    || refined_score > base_score
                    || (refined_score == base_score && refined_bytes < base_bytes)
            } else {
                !picked_met && refined_bytes < base_bytes
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accept_patch_rdo_candidate_covers_all_objectives() {
        let rd = PickObjective::rate_distortion();
        assert!(accept_patch_rdo_candidate(
            rd, true, 1000, 80.0, 80.0, 950, 80.5
        ));
        assert!(!accept_patch_rdo_candidate(
            rd, true, 1000, 85.0, 80.0, 1200, 80.0
        ));

        let ts = PickObjective::target_score(80.0);
        assert!(accept_patch_rdo_candidate(
            ts, false, 1000, 78.0, 80.0, 1050, 80.1
        ));
        assert!(accept_patch_rdo_candidate(
            ts, true, 1000, 81.0, 80.0, 950, 80.5
        ));
        assert!(accept_patch_rdo_candidate(
            ts, true, 1000, 80.5, 80.0, 1000, 81.0
        ));
        assert!(!accept_patch_rdo_candidate(
            ts, true, 1000, 80.5, 80.0, 1050, 82.0
        ));
        assert!(!accept_patch_rdo_candidate(
            ts, true, 1000, 81.0, 80.0, 1000, 80.5
        ));
        assert!(!accept_patch_rdo_candidate(
            ts, true, 1000, 81.0, 80.0, 900, 79.0
        ));
        assert!(accept_patch_rdo_candidate(
            ts, false, 1000, 78.0, 80.0, 1000, 79.0
        ));
        assert!(!accept_patch_rdo_candidate(
            ts, false, 1000, 78.0, 80.0, 1000, 77.0
        ));

        let mb = PickObjective::max_bytes(1000);
        assert!(accept_patch_rdo_candidate(
            mb, false, 1100, 80.0, 80.0, 990, 79.0
        ));
        assert!(accept_patch_rdo_candidate(
            mb, true, 990, 80.0, 80.0, 995, 81.0
        ));
        assert!(accept_patch_rdo_candidate(
            mb, true, 990, 80.0, 80.0, 980, 80.0
        ));
        assert!(!accept_patch_rdo_candidate(
            mb, true, 990, 80.0, 80.0, 950, 79.0
        ));
        assert!(!accept_patch_rdo_candidate(
            mb, true, 990, 80.0, 80.0, 995, 80.0
        ));
        assert!(!accept_patch_rdo_candidate(
            mb, true, 990, 80.0, 80.0, 1050, 85.0
        ));
        assert!(accept_patch_rdo_candidate(
            mb, false, 1100, 80.0, 80.0, 1050, 79.0
        ));
        assert!(!accept_patch_rdo_candidate(
            mb, false, 1100, 80.0, 80.0, 1150, 85.0
        ));
    }
}
