//! Perceptual block-level rate-distortion optimization driven by any
//! [`zenpsy_api::PreparePatchSession`] metric.
//!
//! Standard JPEG trellis quantization relies on local per-block distortion heuristics
//! (single-block AC norm, 3×3 activity, 8×8 seam differences). A metric implementing
//! [`zenpsy_api::PatchSession`] evaluates the **exact** multi-scale global perceptual
//! score delta of replacing one 8×8 (or 18×18 for 2×2 chroma) block in microseconds
//! while reusing the full-frame reference representation.
//!
//! [`PatchRdo`] starts from the encoder's already-optimized pass-1 blocks (including
//! progressive/sequential empirical trellis when enabled), reconstructs the exact
//! spatial planes, opens a [`zenpsy_api::PatchSession`], and performs coordinate-descent
//! Lagrangian optimization over each block's Pareto-optimal trellis frontier:
//!
//! ```text
//! maximize   Δscore  −  λ · Δln(bytes)
//! ```
//!
//! Because every AC candidate is generated from the block's true unquantized DCT
//! coefficients via the image's empirical sequential/progressive trellis DP (never
//! arbitrary pixel/coefficient perturbations), bit allocation shifts along physically
//! valid rate-distortion curves—shedding bits in strongly masked textures and investing
//! bits in smooth gradients, edges, and text—with strong cross-metric transfer.

mod recon;
pub(crate) mod zenpsy_input;

pub(crate) mod recon_bridge {
    use super::PlaneReconstructor;
    use crate::encode::byte_encoders::PreparedBytesRdo;
    use crate::error::Result;
    use alloc::vec::Vec;

    pub(crate) struct ReconHandle(#[allow(dead_code)] PlaneReconstructor);

    impl ReconHandle {
        pub(crate) fn new_from_state(prep: &PreparedBytesRdo) -> Result<(Self, Vec<u8>)> {
            let (recon, rgb) = PlaneReconstructor::new_from_blocks(
                &prep.state.config,
                &prep.state.y_quant,
                &prep.state.cb_quant,
                &prep.state.cr_quant,
                &prep.state.layout,
                &prep.state.strip_output,
            )?;
            Ok((Self(recon), rgb))
        }
    }
}

use alloc::vec::Vec;

use enough::Stop;
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, EvaluationRef, InputFormatPreference, PatchDecision,
    PatchSession, PreparePatchSession, PrepareReference, PreparedReference, ScoreScale,
    StageDecision,
};

use crate::encode::auto_pick::default_rd_lambda;
use crate::encode::byte_encoders::{BytesEncoder, PreparedBytesRdo};
use crate::encode::config::ComputedConfig;
use crate::encode::encoder_config::EncoderConfig;
use crate::encode::encoder_types::{HuffmanStrategy, PixelLayout, QYbrSubsampling, XybSubsampling};
use crate::encode::layout::LayoutParams;
use crate::encode::trellis::progressive_rdo::{PatchRdoModels, build_patch_rdo_models};
use crate::error::{Error, Result};
use crate::foundation::alloc::{checked_size_2d, try_alloc_zeroed_bytes};
use crate::foundation::consts::{DCT_BLOCK_SIZE, JPEG_ZIGZAG_ORDER};

use recon::PlaneReconstructor;
use zenpsy_input::{
    input_pref_from_bound_spec, map_metric_err, with_metric_frame_view, with_patch_frame_view,
};

/// Maximum patch rectangle side length in pixels (`18` for 2×2 triangle-upsampled chroma:
/// 16 luma pixels + 1 neighbor pixel on each edge).
const MAX_PATCH_SIDE: usize = 18;
/// Stack buffer capacity for a single rendered RGB8 patch (`18 * 18 * 3 = 972` bytes).
const MAX_PATCH_RGB_BYTES: usize = MAX_PATCH_SIDE * MAX_PATCH_SIDE * 3;
/// Maximum unique candidates evaluated per block.
const MAX_CANDS_PER_BLOCK: usize = 12;

/// Symmetric geometric trellis lambda multipliers interleaved coarser/finer so even
/// small probe budgets explore both bit-saving and detail-restoring directions.
///
/// In zenjpeg's trellis DP, larger `lambda` weights distortion more heavily (higher
/// quality / more bits), while smaller `lambda` weights rate more heavily (fewer bits).
const LAMBDA_LADDER: [f32; 6] = [0.55, 1.65, 0.32, 2.80, 0.78, 5.00];

/// Configuration for [`PatchRdo`] perceptual block optimization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatchRdoConfig {
    lambda: Option<f64>,
    passes: u8,
    optimize_chroma: bool,
    optimize_dc: bool,
    max_probes_per_block: u8,
    min_gain: f64,
    distortion_regularization: f64,
    max_block_error_ratio: f64,
    auto_lambda: bool,
}

impl Default for PatchRdoConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl PatchRdoConfig {
    /// Default balanced configuration: quality-calibrated `lambda`, 1 pass, luma + chroma,
    /// pure perceptual objective (`distortion_regularization = 0.0`), and a `1.30×`
    /// per-block worst-case quantization-SSE cap that preserves cross-metric fidelity
    /// (`zensim`, `SSIMULACRA2`, `Butteraugli`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lambda: None,
            passes: 1,
            optimize_chroma: true,
            optimize_dc: false,
            max_probes_per_block: 6,
            min_gain: 0.0,
            distortion_regularization: 0.0,
            max_block_error_ratio: 1.30,
            auto_lambda: false,
        }
    }

    /// Explicit Lagrangian rate-distortion slope `lambda = d(score) / d(ln(bytes))`.
    ///
    /// When unset (`None`), uses [`default_rd_lambda`] calibrated for 0–100 perceptual
    /// score scales (`zensim`, `SSIMULACRA2`). Must be finite and non-negative.
    #[must_use]
    pub const fn lambda(mut self, lambda: f64) -> Self {
        self.lambda = Some(lambda);
        self
    }

    /// Number of coordinate-descent passes across the image (default `1`, clamped to `1..=4`).
    #[must_use]
    pub const fn passes(mut self, passes: u8) -> Self {
        self.passes = passes;
        self
    }

    /// Whether to also optimize chroma planes in addition to luma (default `true`).
    #[must_use]
    pub const fn optimize_chroma(mut self, optimize: bool) -> Self {
        self.optimize_chroma = optimize;
        self
    }

    /// Whether to probe a ground-truth-directed `DC ± 1` step when DC trellis shifted DC
    /// away from unquantized rounding (default `false`).
    #[must_use]
    pub const fn optimize_dc(mut self, optimize: bool) -> Self {
        self.optimize_dc = optimize;
        self
    }

    /// Maximum unique candidate probes per 8×8 block (default `6`, clamped to `1..=12`).
    #[must_use]
    pub const fn max_probes_per_block(mut self, max_probes: u8) -> Self {
        self.max_probes_per_block = max_probes;
        self
    }

    /// Minimum Lagrangian utility gain required to commit a candidate block (default `0.0`).
    #[must_use]
    pub const fn min_gain(mut self, min_gain: f64) -> Self {
        self.min_gain = min_gain;
        self
    }

    /// Tikhonov DCT-distortion regularization weight penalizing `Δln(total_q_sse)` alongside
    /// the perceptual metric (default `0.0`). Set a positive value to anchor optimization
    /// toward DCT-domain quantization SSE.
    #[must_use]
    pub const fn distortion_regularization(mut self, weight: f64) -> Self {
        self.distortion_regularization = weight;
        self
    }

    /// Per-block worst-case quantization-SSE multiplier cap for bit-shedding candidates
    /// (default `1.30`; must be `>= 1.0` or `f64::INFINITY` to disable). Protects peak-error
    /// fidelity by preventing single-block over-blurring in metric blind spots.
    #[must_use]
    pub const fn max_block_error_ratio(mut self, ratio: f64) -> Self {
        self.max_block_error_ratio = ratio;
        self
    }

    /// Empirically calibrate the Lagrangian slope `lambda = d(score) / d(ln(bytes))` from
    /// the metric itself via a single pilot trellis perturbation when `lambda` is unset
    /// (default `false`, preserving [`default_rd_lambda`] for 0–100 score scales).
    ///
    /// Enable this for metrics on arbitrary score scales (for example JND-scale metrics
    /// where `d(score) / d(ln(bytes))` is ~1–2 instead of ~15–25).
    #[must_use]
    pub const fn auto_lambda(mut self, enable: bool) -> Self {
        self.auto_lambda = enable;
        self
    }

    pub(crate) const fn uses_auto_lambda(&self) -> bool {
        self.lambda.is_none() && self.auto_lambda
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if let Some(l) = self.lambda
            && (!l.is_finite() || l < 0.0)
        {
            return Err(Error::invalid_config(
                "PatchRdoConfig lambda must be finite and >= 0".into(),
            ));
        }
        if self.passes == 0 {
            return Err(Error::invalid_config(
                "PatchRdoConfig passes must be >= 1".into(),
            ));
        }
        if self.max_probes_per_block == 0 {
            return Err(Error::invalid_config(
                "PatchRdoConfig max_probes_per_block must be >= 1".into(),
            ));
        }
        if !self.min_gain.is_finite() || self.min_gain < 0.0 {
            return Err(Error::invalid_config(
                "PatchRdoConfig min_gain must be finite and >= 0".into(),
            ));
        }
        if !self.distortion_regularization.is_finite() || self.distortion_regularization < 0.0 {
            return Err(Error::invalid_config(
                "PatchRdoConfig distortion_regularization must be finite and >= 0".into(),
            ));
        }
        if self.max_block_error_ratio.is_nan() || self.max_block_error_ratio < 1.0 {
            return Err(Error::invalid_config(
                "PatchRdoConfig max_block_error_ratio must be >= 1.0".into(),
            ));
        }
        Ok(())
    }
}

/// Output and diagnostics from [`PatchRdo`].
#[derive(Clone, Debug)]
pub struct PatchRdoResult {
    jpeg: Vec<u8>,
    baseline_bytes: usize,
    refined_bytes: usize,
    baseline_score: f64,
    refined_score: f64,
    patches_probed: u64,
    patches_committed: u64,
    blocks_visited: u64,
}

impl PatchRdoResult {
    /// Final optimized JPEG bytes.
    #[must_use]
    pub fn jpeg(&self) -> &[u8] {
        &self.jpeg
    }

    /// Consume the result and return the optimized JPEG bytes.
    #[must_use]
    pub fn into_jpeg(self) -> Vec<u8> {
        self.jpeg
    }

    /// Encoded size in bytes before patch RDO refinement.
    #[must_use]
    pub const fn baseline_bytes(&self) -> usize {
        self.baseline_bytes
    }

    /// Encoded size in bytes after patch RDO refinement.
    #[must_use]
    pub const fn refined_bytes(&self) -> usize {
        self.refined_bytes
    }

    /// Perceptual score of the baseline pass-1 reconstruction (higher = better;
    /// automatically negated for [`Direction::Lower`] metrics).
    #[must_use]
    pub const fn baseline_score(&self) -> f64 {
        self.baseline_score
    }

    /// Perceptual score after patch RDO refinement (higher = better).
    #[must_use]
    pub const fn refined_score(&self) -> f64 {
        self.refined_score
    }

    /// Total number of [`PatchSession`] probes evaluated across all passes.
    #[must_use]
    pub const fn patches_probed(&self) -> u64 {
        self.patches_probed
    }

    /// Number of block updates committed during optimization.
    #[must_use]
    pub const fn patches_committed(&self) -> u64 {
        self.patches_committed
    }

    /// Total block visits across all passes and optimized planes.
    #[must_use]
    pub const fn blocks_visited(&self) -> u64 {
        self.blocks_visited
    }
}

/// Perceptual block-level RDO encoder driven by any [`zenpsy_api::PreparePatchSession`] metric.
#[derive(Clone, Debug)]
pub struct PatchRdo {
    base_config: EncoderConfig,
    config: PatchRdoConfig,
}

impl PatchRdo {
    /// Create a [`PatchRdo`] optimizer wrapping `base_config`.
    #[must_use]
    pub fn new(base_config: EncoderConfig) -> Self {
        Self {
            base_config,
            config: PatchRdoConfig::new(),
        }
    }

    /// Replace the [`PatchRdoConfig`].
    #[must_use]
    pub const fn config(mut self, config: PatchRdoConfig) -> Self {
        self.config = config;
        self
    }

    /// Set an explicit Lagrangian slope `d(score) / d(ln(bytes))`.
    #[must_use]
    pub const fn lambda(mut self, lambda: f64) -> Self {
        self.config = self.config.lambda(lambda);
        self
    }

    /// Set the number of coordinate-descent passes (`1..=4`).
    #[must_use]
    pub const fn passes(mut self, passes: u8) -> Self {
        self.config = self.config.passes(passes);
        self
    }

    /// Control whether chroma planes are optimized alongside luma.
    #[must_use]
    pub const fn optimize_chroma(mut self, optimize: bool) -> Self {
        self.config = self.config.optimize_chroma(optimize);
        self
    }

    /// Control whether `DC ± 1` candidates are probed.
    #[must_use]
    pub const fn optimize_dc(mut self, optimize: bool) -> Self {
        self.config = self.config.optimize_dc(optimize);
        self
    }

    /// Set the maximum number of unique probes per block (`1..=12`).
    #[must_use]
    pub const fn max_probes_per_block(mut self, max_probes: u8) -> Self {
        self.config = self.config.max_probes_per_block(max_probes);
        self
    }

    /// Set the Tikhonov DCT-distortion regularization weight (default `0.0`).
    #[must_use]
    pub const fn distortion_regularization(mut self, weight: f64) -> Self {
        self.config = self.config.distortion_regularization(weight);
        self
    }

    /// Set the per-block worst-case quantization-SSE multiplier cap (default `1.30`).
    #[must_use]
    pub const fn max_block_error_ratio(mut self, ratio: f64) -> Self {
        self.config = self.config.max_block_error_ratio(ratio);
        self
    }

    /// Enable empirical per-image Lagrangian slope calibration when `lambda` is unset.
    #[must_use]
    pub const fn auto_lambda(mut self, enable: bool) -> Self {
        self.config = self.config.auto_lambda(enable);
        self
    }

    /// Encode packed `RGB8` sRGB input (`width * height * 3` bytes) using `metric`,
    /// preparing the reference once and running perceptual block RDO via its [`PatchSession`].
    pub fn encode_rgb8<M>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        metric: &M,
        stop: impl Stop,
    ) -> Result<PatchRdoResult>
    where
        M: PrepareReference,
        M::Prepared: PreparePatchSession,
    {
        validate_rgb8(rgb, width, height)?;
        self.config.validate()?;
        stop.check()?;

        let stop_pulse = zenpsy_api::how_far::StopOnly::borrowed(&stop);
        let prep_opts = EvalOpts::new().with_pulse(&stop_pulse);
        let input_pref = metric.preferred_input_format();
        let prepared = with_metric_frame_view(rgb, width, height, input_pref, |ref_view| {
            zenpsy_api::prepare_reference(metric, ref_view, prep_opts)
                .map_err(|e| map_metric_err("zenpsy prepare failed", e))
        })?;
        self.encode_rgb8_with_prepared(rgb, width, height, &prepared, stop)
    }

    /// Encode packed `RGB8` sRGB input using an already-prepared checked
    /// [`zenpsy_api::PreparedReference`] (avoids recomputing the reference pyramid when
    /// chained after [`crate::encode::auto_pick::AutoPick`] or reused across qualities).
    ///
    /// Fails fast before encoding if `prepared` was bound to different dimensions or an
    /// unsupported pixel layout, or if `prepared.supports_patch_session()` is `false`.
    /// Empirical slope calibration runs through `&PreparedReference<P>` via
    /// [`zenpsy_api::PreparedReference::with_evaluation_shared`] (falling back seamlessly
    /// to a patch session when a metric does not override `evaluate_shared`).
    pub fn encode_rgb8_with_prepared<P>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        prepared: &PreparedReference<P>,
        stop: impl Stop,
    ) -> Result<PatchRdoResult>
    where
        P: PreparePatchSession,
    {
        validate_rgb8(rgb, width, height)?;
        self.config.validate()?;
        let input_pref = input_pref_from_bound_spec(&prepared.bound_frame_spec(), width, height)?;
        if !prepared.supports_patch_session() {
            return Err(Error::invalid_config(
                "zenpsy prepared reference does not support patch sessions".into(),
            ));
        }
        stop.check()?;

        // Ensure buffered mode so all blocks and raw DCTs are available for post-strip RDO.
        let mut cfg = self.base_config.clone();
        if !matches!(cfg.huffman, HuffmanStrategy::Optimize) {
            cfg.huffman = HuffmanStrategy::Optimize;
        }

        let mut enc = cfg.encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)?;
        enc.enable_raw_dct_retention()?;
        enc.push_packed(rgb, &stop)?;
        let prep = enc.finalize_for_patch_rdo(&stop)?;

        refine_prepared_state(
            prep,
            self.base_config.quality.to_internal(),
            width,
            height,
            prepared,
            input_pref,
            self.config,
            stop,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_prepared_state<P: PreparePatchSession>(
    mut prep: PreparedBytesRdo,
    base_quality_internal: f32,
    width: u32,
    height: u32,
    prepared: &PreparedReference<P>,
    input_pref: InputFormatPreference,
    config: PatchRdoConfig,
    stop: impl Stop,
) -> Result<PatchRdoResult> {
    if !prepared.supports_patch_session() {
        return Err(Error::invalid_config(
            "zenpsy prepared reference does not support patch sessions".into(),
        ));
    }
    let mut baseline_jpeg = Vec::new();
    BytesEncoder::serialize_rdo_snapshot(&prep, &mut baseline_jpeg, &stop)?;
    let baseline_bytes = baseline_jpeg.len();

    let models = build_patch_rdo_models(
        &prep.state.config,
        &prep.state.y_quant,
        &prep.state.cb_quant,
        &prep.state.cr_quant,
        &prep.state.strip_output,
    )?;
    if prep.state.cached_scans.is_none() {
        prep.state.cached_scans = models.cached_scans.clone();
    }

    let (mut recon, baseline_rgb) = PlaneReconstructor::new_from_blocks(
        &prep.state.config,
        &prep.state.y_quant,
        &prep.state.cb_quant,
        &prep.state.cr_quant,
        &prep.state.layout,
        &prep.state.strip_output,
    )?;

    let stop_pulse = zenpsy_api::how_far::StopOnly::borrowed(&stop);
    let eval_opts = EvalOpts::new().with_pulse(&stop_pulse);
    let mut session =
        with_metric_frame_view(&baseline_rgb, width, height, input_pref, |base_view| {
            prepared
                .prepare_patch_session(base_view, eval_opts)
                .map_err(|e| map_metric_err("patch session init failed", e))
        })?;

    let (baseline_score, is_hundred_pt) = extract_current_score_info(&session)?;
    let lambda_ln = if let Some(explicit) = config.lambda {
        explicit
    } else if !config.uses_auto_lambda() && is_hundred_pt {
        // Default 0-100 quality-calibrated lambda is valid only when the active
        // rdo_score() genuinely lives on a 0-100 headline scale (not LinearEnergy).
        default_rd_lambda(base_quality_internal)
    } else {
        match calibrate_lambda_from_state(&prep, width, height, prepared, input_pref, &stop)? {
            Some(calibrated) => calibrated,
            None if is_hundred_pt => default_rd_lambda(base_quality_internal),
            None => {
                // Non-0-100 metric produced a flat/non-monotonic perturbation bracket
                // (e.g. flat solid image or constant score). Do not substitute a
                // 0-100 constant in mismatched units; emit the baseline JPEG cleanly.
                return Ok(PatchRdoResult {
                    jpeg: baseline_jpeg,
                    baseline_bytes,
                    refined_bytes: baseline_bytes,
                    baseline_score,
                    refined_score: baseline_score,
                    patches_probed: 0,
                    patches_committed: 0,
                    blocks_visited: 0,
                });
            }
        }
    };

    let mut total_q_sse = plane_q_sse(
        &prep.state.strip_output.y_raw_dct,
        &prep.state.strip_output.y_blocks,
        &prep.state.y_quant.values,
    );
    let is_color = !prep.state.config.writes_gray();
    if is_color {
        total_q_sse += plane_q_sse(
            &prep.state.strip_output.cb_raw_dct,
            &prep.state.strip_output.cb_blocks,
            &prep.state.cb_quant.values,
        );
        total_q_sse += plane_q_sse(
            &prep.state.strip_output.cr_raw_dct,
            &prep.state.strip_output.cr_blocks,
            &prep.state.cr_quant.values,
        );
    }

    let mut stats = SweepStats {
        committed_score: baseline_score,
        total_bits: (baseline_bytes as f64) * 8.0,
        total_q_sse: total_q_sse.max(1.0),
        patches_probed: 0,
        patches_committed: 0,
        blocks_visited: 0,
    };

    let passes = config.passes.clamp(1, 4);
    let max_probes = (config.max_probes_per_block as usize).clamp(1, MAX_CANDS_PER_BLOCK);

    // Optimize luma first, then chroma. For XYB, plane 1 is luma Y, plane 0 is X, plane 2 is B.
    let plane_order: &[usize] = if !is_color || !config.optimize_chroma {
        if prep.state.config.use_xyb {
            &[1]
        } else {
            &[0]
        }
    } else if prep.state.config.use_xyb {
        &[1, 0, 2]
    } else {
        &[0, 1, 2]
    };

    for _pass in 0..passes {
        let commits_before = stats.patches_committed;
        for &plane_idx in plane_order {
            sweep_plane(
                plane_idx,
                &mut prep,
                &models,
                &mut recon,
                &mut session,
                input_pref,
                lambda_ln,
                config.min_gain,
                config.distortion_regularization,
                config.max_block_error_ratio,
                config.optimize_dc,
                max_probes,
                &mut stats,
                &stop,
            )?;
        }
        if stats.patches_committed == commits_before {
            break;
        }
    }

    drop(session);

    let (jpeg, refined_bytes) = if stats.patches_committed == 0 {
        (baseline_jpeg, baseline_bytes)
    } else {
        let mut refined_jpeg = Vec::new();
        BytesEncoder::finish_from_rdo_state(prep, &mut refined_jpeg, &stop)?;
        let len = refined_jpeg.len();
        (refined_jpeg, len)
    };

    Ok(PatchRdoResult {
        jpeg,
        baseline_bytes,
        refined_bytes,
        baseline_score,
        refined_score: stats.committed_score,
        patches_probed: stats.patches_probed,
        patches_committed: stats.patches_committed,
        blocks_visited: stats.blocks_visited,
    })
}

/// Build the baseline and coarser (`0.45×` trellis lambda) luma probe reconstructions
/// along with the empirical `Δln(bytes)` used by [`calibrate_lambda_from_state`].
fn build_lambda_calibration_pair(
    prep: &PreparedBytesRdo,
    width: u32,
    height: u32,
    stop: &impl Stop,
) -> Result<Option<(Vec<u8>, Vec<u8>, f64)>> {
    stop.check()?;
    let models = build_patch_rdo_models(
        &prep.state.config,
        &prep.state.y_quant,
        &prep.state.cb_quant,
        &prep.state.cr_quant,
        &prep.state.strip_output,
    )?;
    let (base_recon, base_rgb) = PlaneReconstructor::new_from_blocks(
        &prep.state.config,
        &prep.state.y_quant,
        &prep.state.cb_quant,
        &prep.state.cr_quant,
        &prep.state.layout,
        &prep.state.strip_output,
    )?;

    // Perturb luma plane with coarser trellis lambda (0.45×) and estimate bit delta.
    let plane_idx = if prep.state.config.use_xyb && !prep.state.config.writes_gray() {
        1
    } else {
        0
    };
    let (blocks_w, blocks_h) = base_recon.plane_block_dims(plane_idx);
    let (blocks, raw_dcts, qvals) = match plane_idx {
        0 => (
            &prep.state.strip_output.y_blocks,
            &prep.state.strip_output.y_raw_dct,
            &prep.state.y_quant.values,
        ),
        _ => (
            &prep.state.strip_output.cb_blocks,
            &prep.state.strip_output.cb_raw_dct,
            &prep.state.cb_quant.values,
        ),
    };
    let model = &models.planes[plane_idx];
    let lambda_tbl = &models.lambda_tbls[plane_idx];
    let mut probe_recon = base_recon;
    let mut delta_bits = 0.0f64;
    let mut changed = 0usize;
    for by in 0..blocks_h {
        stop.check()?;
        for bx in 0..blocks_w {
            let idx = by * blocks_w + bx;
            let cur = blocks[idx];
            let raw = &raw_dcts[idx];
            if !raw[1..].iter().any(|&v| v != 0) {
                continue;
            }
            let base_lam = models.base_block_lambda(raw);
            let cand = model.quantize_block(
                raw,
                qvals,
                lambda_tbl,
                base_lam * 0.45,
                models.speed_mode,
                cur[0],
            );
            if cand != cur {
                delta_bits += model.ac_bits(&cand) - model.ac_bits(&cur);
                probe_recon.write_block(plane_idx, bx, by, &cand, qvals);
                changed += 1;
            }
        }
    }
    if changed == 0 || !delta_bits.is_finite() || delta_bits >= -8.0 {
        return Ok(None);
    }

    stop.check()?;
    let mut probe_rgb = try_alloc_zeroed_bytes(base_rgb.len(), "patch_rdo calibration probe rgb")?;
    probe_recon.render_rect_rgb8(
        zenpixels::PixelRect::new(0, 0, width, height),
        &mut probe_rgb,
    );

    // Approximate baseline total bits via empirical model across active planes.
    let mut est_bits = 0.0f64;
    for (p, blks) in [
        (0usize, &prep.state.strip_output.y_blocks),
        (1, &prep.state.strip_output.cb_blocks),
        (2, &prep.state.strip_output.cr_blocks),
    ] {
        if p > 0 && prep.state.config.writes_gray() {
            break;
        }
        let pm = &models.planes[p];
        for b in blks {
            est_bits += pm.ac_bits(b);
        }
    }
    let est_bits = (est_bits + 2048.0).max(64.0);
    let new_bits = (est_bits + delta_bits).max(64.0);
    let d_ln_b = est_bits.ln() - new_bits.ln();
    if d_ln_b <= 0.005 {
        return Ok(None);
    }
    Ok(Some((base_rgb, probe_rgb, d_ln_b)))
}

fn finalize_calibrated_lambda(s0: Option<f64>, s1: Option<f64>, d_ln_b: f64) -> Option<f64> {
    if let (Some(s0), Some(s1)) = (s0, s1) {
        let d_score = s0 - s1;
        if d_score.is_finite() && d_score > 0.0 {
            let slope = d_score / d_ln_b;
            if slope.is_finite() && slope > 0.0 {
                return Some(slope);
            }
        }
    }
    None
}

/// Empirically measure scale-free `d(score) / d(ln(bytes))` through a shared
/// `&PreparedReference<P>`, preferring [`PreparedReference::with_evaluation_shared`]
/// and falling back to a temporary checked [`PatchSession`] (`with_current` +
/// `reset_candidate`) if the metric does not override `evaluate_shared`.
///
/// Returns `Ok(None)` when the perturbation bracket is flat or non-monotonic.
pub(crate) fn calibrate_lambda_from_state<P: PreparePatchSession>(
    prep: &PreparedBytesRdo,
    width: u32,
    height: u32,
    prepared: &PreparedReference<P>,
    input_pref: InputFormatPreference,
    stop: &impl Stop,
) -> Result<Option<f64>> {
    let Some((base_rgb, probe_rgb, d_ln_b)) =
        build_lambda_calibration_pair(prep, width, height, stop)?
    else {
        return Ok(None);
    };

    let stop_pulse = zenpsy_api::how_far::StopOnly::borrowed(stop);
    let eval_opts = EvalOpts::new().with_pulse(&stop_pulse);

    let shared_base = with_metric_frame_view(&base_rgb, width, height, input_pref, |view| {
        let mut s = None;
        let res = prepared.with_evaluation_shared(view, eval_opts, &mut |eval| {
            s = extract_eval_score(eval);
            Ok(())
        });
        match res {
            Ok(()) => Ok(Some(s)),
            Err(e) if e.error().kind() == ErrorKind::UnsupportedRequest => Ok(None),
            Err(e) => Err(map_metric_err("lambda calib base failed", e)),
        }
    })?;

    if let Some(s0) = shared_base {
        let s1 = with_metric_frame_view(&probe_rgb, width, height, input_pref, |view| {
            let mut s = None;
            prepared
                .with_evaluation_shared(view, eval_opts, &mut |eval| {
                    s = extract_eval_score(eval);
                    Ok(())
                })
                .map_err(|e| map_metric_err("lambda calib probe failed", e))?;
            Ok(s)
        })?;
        return Ok(finalize_calibrated_lambda(s0, s1, d_ln_b));
    }

    // Metric did not override `evaluate_shared`; evaluate the pair through a
    // checked PatchSession (`&self` on `PreparedReference<P>`).
    let mut sess = with_metric_frame_view(&base_rgb, width, height, input_pref, |view| {
        prepared
            .prepare_patch_session(view, eval_opts)
            .map_err(|e| map_metric_err("lambda calib session failed", e))
    })?;
    let mut s0 = None;
    sess.with_current(&mut |eval| {
        s0 = extract_eval_score(eval);
        Ok(())
    })
    .map_err(|e| map_metric_err("lambda calib current failed", e))?;
    with_metric_frame_view(&probe_rgb, width, height, input_pref, |view| {
        sess.reset_candidate(view, eval_opts)
            .map_err(|e| map_metric_err("lambda calib probe failed", e))?;
        Ok(())
    })?;
    let mut s1 = None;
    sess.with_current(&mut |eval| {
        s1 = extract_eval_score(eval);
        Ok(())
    })
    .map_err(|e| map_metric_err("lambda calib probe current failed", e))?;
    Ok(finalize_calibrated_lambda(s0, s1, d_ln_b))
}

struct SweepStats {
    committed_score: f64,
    total_bits: f64,
    total_q_sse: f64,
    patches_probed: u64,
    patches_committed: u64,
    blocks_visited: u64,
}

#[allow(clippy::too_many_arguments)]
fn sweep_plane<S: PatchSession>(
    plane_idx: usize,
    prep: &mut PreparedBytesRdo,
    models: &PatchRdoModels,
    recon: &mut PlaneReconstructor,
    session: &mut S,
    input_pref: InputFormatPreference,
    lambda_ln: f64,
    min_gain: f64,
    reg_weight: f64,
    max_error_ratio: f64,
    optimize_dc: bool,
    max_probes: usize,
    stats: &mut SweepStats,
    stop: &impl Stop,
) -> Result<()> {
    let (blocks_w, blocks_h) = recon.plane_block_dims(plane_idx);
    let qvals = match plane_idx {
        0 => &prep.state.y_quant.values,
        1 => &prep.state.cb_quant.values,
        _ => &prep.state.cr_quant.values,
    };
    let (blocks, raw_dcts) = match plane_idx {
        0 => (
            &mut prep.state.strip_output.y_blocks,
            &prep.state.strip_output.y_raw_dct,
        ),
        1 => (
            &mut prep.state.strip_output.cb_blocks,
            &prep.state.strip_output.cb_raw_dct,
        ),
        _ => (
            &mut prep.state.strip_output.cr_blocks,
            &prep.state.strip_output.cr_raw_dct,
        ),
    };
    debug_assert_eq!(blocks.len(), raw_dcts.len());
    debug_assert_eq!(blocks.len(), blocks_w * blocks_h);

    let model = &models.planes[plane_idx];
    let lambda_tbl = &models.lambda_tbls[plane_idx];
    let restart_blocks = restart_reset_period(&prep.state.config, &prep.state.layout, plane_idx);

    let mut patch_buf = [0u8; MAX_PATCH_RGB_BYTES];
    let mut best_patch_buf = [0u8; MAX_PATCH_RGB_BYTES];
    let mut patch_f32_buf = [0.0f32; MAX_PATCH_RGB_BYTES];
    let mut cands = [[0i16; DCT_BLOCK_SIZE]; MAX_CANDS_PER_BLOCK];
    let stop_pulse = zenpsy_api::how_far::StopOnly::borrowed(stop);
    let eval_opts = EvalOpts::new().with_pulse(&stop_pulse);

    let total_blocks = blocks.len();
    for by in 0..blocks_h {
        for bx in 0..blocks_w {
            let idx = by * blocks_w + bx;
            if (idx & 31) == 0 {
                stop.check()?;
            }
            stats.blocks_visited += 1;

            let cur = blocks[idx];
            let raw = &raw_dcts[idx];
            let base_lambda = models.base_block_lambda(raw);
            let cur_q_sse = block_q_sse(raw, &cur, qvals);
            let max_allowed_sse = cur_q_sse.max(4.0) * max_error_ratio;

            // Build deduplicated candidate list along the block's true RD frontier.
            let mut n_cands = 0usize;

            let has_raw_ac = raw[1..].iter().any(|&v| v != 0);
            if has_raw_ac {
                for &mult in &LAMBDA_LADDER {
                    if n_cands >= max_probes {
                        break;
                    }
                    let cand = model.quantize_block(
                        raw,
                        qvals,
                        lambda_tbl,
                        base_lambda * mult,
                        models.speed_mode,
                        cur[0],
                    );
                    if max_error_ratio.is_finite()
                        && block_q_sse(raw, &cand, qvals) > max_allowed_sse
                    {
                        continue;
                    }
                    push_unique_cand(&mut cands, &mut n_cands, &cur, cand);
                }
                if n_cands < max_probes {
                    push_unique_cand(
                        &mut cands,
                        &mut n_cands,
                        &cur,
                        PatchRdoModels::round_ac_block(raw, qvals, cur[0]),
                    );
                }
            }

            if optimize_dc && n_cands < max_probes {
                // Only move DC strictly toward the true unquantized DC coefficient so DC
                // updates reduce quantization error rather than introducing block seams.
                let q0 = (8 * i32::from(qvals[0])).max(1);
                let raw_dc = i32::from(raw[0]);
                let cur_dc = i32::from(cur[0]);
                let err = raw_dc - cur_dc * q0;
                if err.abs() * 4 > q0 {
                    let step = if err > 0 { 1i32 } else { -1i32 };
                    let dc1 = (cur_dc + step).clamp(-models.max_dc_val, models.max_dc_val) as i16;
                    let mut c1 = cur;
                    c1[0] = dc1;
                    push_unique_cand(&mut cands, &mut n_cands, &cur, c1);
                }
            }

            if n_cands == 0 {
                continue;
            }

            let rect = recon.affected_rect(plane_idx, bx, by);
            let rw = rect.width as usize;
            let rh = rect.height as usize;
            let patch_bytes = rw * rh * 3;
            debug_assert!(patch_bytes <= MAX_PATCH_RGB_BYTES);

            let cur_ac_bits = model.ac_bits(&cur);
            let prev_dc = if idx == 0 || (restart_blocks > 0 && idx % restart_blocks == 0) {
                0i32
            } else {
                i32::from(blocks[idx - 1][0])
            };
            let next_dc = if idx + 1 >= total_blocks
                || (restart_blocks > 0 && (idx + 1) % restart_blocks == 0)
            {
                None
            } else {
                Some(i32::from(blocks[idx + 1][0]))
            };
            let cur_dc_bits = dc_local_bits(model, prev_dc, i32::from(cur[0]), next_dc);

            let saved_block = recon.save_block(plane_idx, bx, by);
            // (cand_i, score, delta_bits, delta_q_sse, gain)
            let mut best: Option<(usize, f64, f64, f64, f64)> = None;

            if n_cands >= 2
                && let Some(staged) = session.as_staged_mut()
            {
                staged.discard_staged();
                for (ci, cand) in cands[..n_cands].iter().enumerate() {
                    let delta_ac = model.ac_bits(cand) - cur_ac_bits;
                    let delta_dc = if cand[0] != cur[0] {
                        dc_local_bits(model, prev_dc, i32::from(cand[0]), next_dc) - cur_dc_bits
                    } else {
                        0.0
                    };
                    let delta_bits = delta_ac + delta_dc;
                    let delta_q_sse = block_q_sse(raw, cand, qvals) - cur_q_sse;

                    recon.write_block(plane_idx, bx, by, cand, qvals);
                    recon.render_rect_rgb8(rect, &mut patch_buf[..patch_bytes]);

                    stats.patches_probed += 1;
                    let prev_best_gain = best.map_or(min_gain, |(_, _, _, _, g)| g);
                    let mut score_out = None;
                    let mut cand_gain = f64::NEG_INFINITY;
                    let decision = with_patch_frame_view(
                        &patch_buf[..patch_bytes],
                        &mut patch_f32_buf,
                        rect.width,
                        rect.height,
                        input_pref,
                        |patch_view| {
                            staged
                                .stage_patch(rect, patch_view, eval_opts, &mut |eval| {
                                    if let Some(sc) = extract_eval_score(eval) {
                                        score_out = Some(sc);
                                        let gain = compute_gain(
                                            stats.committed_score,
                                            stats.total_bits,
                                            stats.total_q_sse,
                                            sc,
                                            delta_bits,
                                            delta_q_sse,
                                            lambda_ln,
                                            reg_weight,
                                        );
                                        cand_gain = gain;
                                        if gain > prev_best_gain {
                                            return Ok(StageDecision::KeepAsBest);
                                        }
                                    }
                                    Ok(StageDecision::Discard)
                                })
                                .map_err(|e| map_metric_err("patch stage_patch failed", e))
                        },
                    )?;
                    let cand_score = score_out.ok_or_else(|| {
                        Error::invalid_config("zenpsy patch session emitted no usable score".into())
                    })?;
                    if decision == StageDecision::KeepAsBest {
                        best = Some((ci, cand_score, delta_bits, delta_q_sse, cand_gain));
                    }
                }

                if let Some((best_i, best_score, best_delta_bits, best_delta_q_sse, _)) = best {
                    let best_cand = cands[best_i];
                    staged
                        .commit_staged()
                        .map_err(|e| map_metric_err("patch commit_staged failed", e))?;
                    recon.write_block(plane_idx, bx, by, &best_cand, qvals);
                    let mut cur_score = None;
                    staged
                        .with_current(&mut |eval| {
                            cur_score = extract_eval_score(eval);
                            Ok(())
                        })
                        .map_err(|e| map_metric_err("patch with_current after commit failed", e))?;
                    stats.committed_score = cur_score.unwrap_or(best_score);
                    blocks[idx] = best_cand;
                    stats.total_bits = (stats.total_bits + best_delta_bits).max(8.0);
                    stats.total_q_sse = (stats.total_q_sse + best_delta_q_sse).max(1.0);
                    stats.patches_committed += 1;
                } else {
                    recon.restore_block(plane_idx, bx, by, saved_block);
                }
            } else {
                let mut last_committed = false;
                for (ci, cand) in cands[..n_cands].iter().enumerate() {
                    let delta_ac = model.ac_bits(cand) - cur_ac_bits;
                    let delta_dc = if cand[0] != cur[0] {
                        dc_local_bits(model, prev_dc, i32::from(cand[0]), next_dc) - cur_dc_bits
                    } else {
                        0.0
                    };
                    let delta_bits = delta_ac + delta_dc;
                    let delta_q_sse = block_q_sse(raw, cand, qvals) - cur_q_sse;

                    recon.write_block(plane_idx, bx, by, cand, qvals);
                    recon.render_rect_rgb8(rect, &mut patch_buf[..patch_bytes]);

                    stats.patches_probed += 1;
                    let is_last = ci + 1 == n_cands;

                    if is_last {
                        let prev_best_gain = best.map_or(min_gain, |(_, _, _, _, g)| g);
                        let mut score_out = None;
                        let decision = with_patch_frame_view(
                            &patch_buf[..patch_bytes],
                            &mut patch_f32_buf,
                            rect.width,
                            rect.height,
                            input_pref,
                            |patch_view| {
                                session
                                    .try_patch(rect, patch_view, eval_opts, &mut |eval| {
                                        if let Some(sc) = extract_eval_score(eval) {
                                            score_out = Some(sc);
                                            let gain = compute_gain(
                                                stats.committed_score,
                                                stats.total_bits,
                                                stats.total_q_sse,
                                                sc,
                                                delta_bits,
                                                delta_q_sse,
                                                lambda_ln,
                                                reg_weight,
                                            );
                                            if gain > prev_best_gain {
                                                return Ok(PatchDecision::Commit);
                                            }
                                        }
                                        Ok(PatchDecision::Rollback)
                                    })
                                    .map_err(|e| map_metric_err("patch try_patch failed", e))
                            },
                        )?;
                        let cand_score = score_out.ok_or_else(|| {
                            Error::invalid_config(
                                "zenpsy patch session emitted no usable score".into(),
                            )
                        })?;
                        if decision == PatchDecision::Commit {
                            let gain = compute_gain(
                                stats.committed_score,
                                stats.total_bits,
                                stats.total_q_sse,
                                cand_score,
                                delta_bits,
                                delta_q_sse,
                                lambda_ln,
                                reg_weight,
                            );
                            best = Some((ci, cand_score, delta_bits, delta_q_sse, gain));
                            last_committed = true;
                        }
                    } else {
                        let mut score_out = None;
                        with_patch_frame_view(
                            &patch_buf[..patch_bytes],
                            &mut patch_f32_buf,
                            rect.width,
                            rect.height,
                            input_pref,
                            |patch_view| {
                                session
                                    .with_probe_patch(rect, patch_view, eval_opts, &mut |eval| {
                                        score_out = extract_eval_score(eval);
                                        Ok(())
                                    })
                                    .map_err(|e| map_metric_err("patch probe failed", e))
                            },
                        )?;
                        let cand_score = score_out.ok_or_else(|| {
                            Error::invalid_config(
                                "zenpsy patch session emitted no usable score".into(),
                            )
                        })?;
                        let gain = compute_gain(
                            stats.committed_score,
                            stats.total_bits,
                            stats.total_q_sse,
                            cand_score,
                            delta_bits,
                            delta_q_sse,
                            lambda_ln,
                            reg_weight,
                        );
                        let beats = best.map_or(gain > min_gain, |(_, _, _, _, bg)| gain > bg);
                        if beats {
                            best = Some((ci, cand_score, delta_bits, delta_q_sse, gain));
                            best_patch_buf[..patch_bytes]
                                .copy_from_slice(&patch_buf[..patch_bytes]);
                        }
                    }
                }

                if let Some((best_i, best_score, best_delta_bits, best_delta_q_sse, _)) = best {
                    let best_cand = cands[best_i];
                    if !last_committed {
                        let mut applied_score = None;
                        with_patch_frame_view(
                            &best_patch_buf[..patch_bytes],
                            &mut patch_f32_buf,
                            rect.width,
                            rect.height,
                            input_pref,
                            |best_view| {
                                session
                                    .with_apply_patch(rect, best_view, eval_opts, &mut |eval| {
                                        applied_score = extract_eval_score(eval);
                                        Ok(())
                                    })
                                    .map_err(|e| map_metric_err("patch commit failed", e))
                            },
                        )?;
                        recon.write_block(plane_idx, bx, by, &best_cand, qvals);
                        stats.committed_score = applied_score.unwrap_or(best_score);
                    } else {
                        // Last candidate is already written into `recon` and committed in `session`.
                        stats.committed_score = best_score;
                    }
                    blocks[idx] = best_cand;
                    stats.total_bits = (stats.total_bits + best_delta_bits).max(8.0);
                    stats.total_q_sse = (stats.total_q_sse + best_delta_q_sse).max(1.0);
                    stats.patches_committed += 1;
                } else {
                    recon.restore_block(plane_idx, bx, by, saved_block);
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn push_unique_cand(
    cands: &mut [[i16; DCT_BLOCK_SIZE]; MAX_CANDS_PER_BLOCK],
    n_cands: &mut usize,
    cur: &[i16; DCT_BLOCK_SIZE],
    cand: [i16; DCT_BLOCK_SIZE],
) {
    if cand == *cur {
        return;
    }
    for existing in &cands[..*n_cands] {
        if *existing == cand {
            return;
        }
    }
    cands[*n_cands] = cand;
    *n_cands += 1;
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_gain(
    committed_score: f64,
    total_bits: f64,
    total_q_sse: f64,
    cand_score: f64,
    delta_bits: f64,
    delta_q_sse: f64,
    lambda_ln: f64,
    reg_weight: f64,
) -> f64 {
    let new_bits = (total_bits + delta_bits).max(8.0);
    let delta_ln_bits = new_bits.ln() - total_bits.max(8.0).ln();
    let reg_pen = if reg_weight > 0.0 {
        let new_sse = (total_q_sse + delta_q_sse).max(1.0);
        reg_weight * (new_sse.ln() - total_q_sse.max(1.0).ln())
    } else {
        0.0
    };
    (cand_score - committed_score) - lambda_ln * delta_ln_bits - reg_pen
}

/// Dimensionless quantization-step-normalized DCT squared error for one 8×8 block.
#[inline]
fn block_q_sse(
    raw: &[i16; DCT_BLOCK_SIZE],
    zigzag: &[i16; DCT_BLOCK_SIZE],
    qvals_natural: &[u16; DCT_BLOCK_SIZE],
) -> f64 {
    let mut sum = 0.0f64;
    for (nat, &zz) in JPEG_ZIGZAG_ORDER.iter().enumerate() {
        let q8 = (8 * i32::from(qvals_natural[nat])).max(1) as f64;
        let diff = (f64::from(raw[nat]) - f64::from(zigzag[zz as usize]) * q8) / q8;
        sum += diff * diff;
    }
    sum
}

fn plane_q_sse(
    raw_dcts: &[[i16; DCT_BLOCK_SIZE]],
    blocks: &[[i16; DCT_BLOCK_SIZE]],
    qvals_natural: &[u16; DCT_BLOCK_SIZE],
) -> f64 {
    raw_dcts
        .iter()
        .zip(blocks)
        .map(|(r, b)| block_q_sse(r, b, qvals_natural))
        .sum()
}

#[inline]
fn dc_local_bits(
    model: &crate::encode::trellis::progressive_rdo::EmpiricalPlaneModel,
    prev_dc: i32,
    cur_dc: i32,
    next_dc: Option<i32>,
) -> f64 {
    let mut bits = model.dc_diff_bits(cur_dc - prev_dc);
    if let Some(ndc) = next_dc {
        bits += model.dc_diff_bits(ndc - cur_dc);
    }
    bits
}

fn restart_reset_period(config: &ComputedConfig, layout: &LayoutParams, plane_idx: usize) -> usize {
    let ri = usize::from(config.restart_interval);
    if ri == 0 {
        return 0;
    }
    let blocks_per_mcu = if config.writes_gray() || config.use_rgb {
        1
    } else if config.use_xyb {
        if config.xyb_subsampling == XybSubsampling::BQuarter && plane_idx != 2 {
            4
        } else {
            1
        }
    } else if config.use_qybr {
        if config.qybr_subsampling == QYbrSubsampling::ByQuarter && plane_idx != 2 {
            4
        } else {
            1
        }
    } else if plane_idx == 0 {
        layout.subsampling.h_samp_factor_luma() as usize
            * layout.subsampling.v_samp_factor_luma() as usize
    } else {
        1
    };
    ri.saturating_mul(blocks_per_mcu)
}

fn extract_eval_score_info(eval: &EvaluationRef<'_>) -> Option<(f64, bool)> {
    let s = eval.rdo_score()?;
    let val = match s.spec.direction() {
        Direction::Lower => -s.value,
        Direction::Higher => s.value,
        _ => return None,
    };
    let is_hundred_pt = s.spec.direction() == Direction::Higher
        && s.spec.perfect() == Some(100.0)
        && s.spec.scale() != ScoreScale::LinearEnergy;
    Some((val, is_hundred_pt))
}

fn extract_eval_score(eval: &EvaluationRef<'_>) -> Option<f64> {
    extract_eval_score_info(eval).map(|(v, _)| v)
}

fn extract_current_score_info<S: PatchSession>(session: &S) -> Result<(f64, bool)> {
    let mut info = None;
    session
        .with_current(&mut |eval| {
            info = extract_eval_score_info(eval);
            Ok(())
        })
        .map_err(|e| map_metric_err("patch with_current failed", e))?;
    info.ok_or_else(|| {
        Error::invalid_config("zenpsy patch session emitted no baseline usable score".into())
    })
}

fn validate_rgb8(rgb: &[u8], width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(Error::invalid_dimensions(
            width,
            height,
            "dimensions must be non-zero",
        ));
    }
    let pixels = checked_size_2d(width as usize, height as usize)?;
    let expected = checked_size_2d(pixels, 3)?;
    if rgb.len() != expected {
        return Err(Error::invalid_buffer_size(expected, rgb.len()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::auto_pick::{
        AutoPick, CandidateSet, PickObjective, PreparedScorer, QualityScorer, ZenpsyScorer,
    };
    use crate::encode::encoder_types::{ChromaSubsampling, ColorMode, OptimizationPreset};
    use enough::Unstoppable;
    use zenpixels::PixelRect;
    use zenpsy_api::{
        ErrorKind as MetricErrorKind, Evaluation, FrameView, Metric, MetricError, MetricId,
        MetricResult, Score, ScoreSpec, WarmReference,
    };

    static MOCK_HIGHER: ScoreSpec = ScoreSpec::new("mock-hi", Direction::Higher);
    static MOCK_LOWER: ScoreSpec = ScoreSpec::new("mock-lo", Direction::Lower);

    #[derive(Clone, Copy)]
    enum MockFault {
        None,
        PrepareErr,
        EvalErr,
        EmptyScore,
        ProbeEmptyScore,
        TryEmptyScore,
        WarmSessionErr,
        CurrentErr,
        ProbeErr,
        TryErr,
        ApplyErr,
    }

    #[derive(Clone, Copy)]
    struct MockMetric {
        lower_is_better: bool,
        fault: MockFault,
        /// Optional constant score override (used to test accept/reject paths deterministically).
        fixed_score: Option<f64>,
    }

    impl MockMetric {
        const fn psnr(lower_is_better: bool) -> Self {
            Self {
                lower_is_better,
                fault: MockFault::None,
                fixed_score: None,
            }
        }
        fn spec(&self) -> &'static ScoreSpec {
            if self.lower_is_better {
                &MOCK_LOWER
            } else {
                &MOCK_HIGHER
            }
        }
    }

    struct MockEval {
        spec: &'static ScoreSpec,
        value: Option<f64>,
    }

    impl Evaluation for MockEval {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            self.value.map(|v| Score::new(self.spec, v)).into_iter()
        }
    }

    struct MockPrepared {
        metric: MockMetric,
        ref_rgb: Vec<u8>,
        width: usize,
    }

    struct MockSession<'a> {
        prep: &'a MockPrepared,
        cur_rgb: Vec<u8>,
    }

    fn mock_err(kind: MetricErrorKind) -> whereat::At<MetricError> {
        MetricError::new(kind).into()
    }

    fn copy_packed_rgb(frame: &FrameView<'_>) -> MetricResult<Vec<u8>> {
        match frame {
            FrameView::Packed(p) => {
                let mut out = Vec::with_capacity((p.width() * p.height() * 3) as usize);
                for y in 0..p.height() {
                    out.extend_from_slice(&p.row(y)[..(p.width() * 3) as usize]);
                }
                Ok(out)
            }
            _ => Err(mock_err(MetricErrorKind::UnsupportedInput)),
        }
    }

    fn compute_mock_score(metric: MockMetric, ref_rgb: &[u8], cand_rgb: &[u8]) -> f64 {
        if let Some(v) = metric.fixed_score {
            return v;
        }
        let mut mse = 0.0f64;
        for (&a, &b) in ref_rgb.iter().zip(cand_rgb) {
            let d = f64::from(a) - f64::from(b);
            mse += d * d;
        }
        mse /= ref_rgb.len().max(1) as f64;
        if metric.lower_is_better {
            // Lower is better (RMSE-like)
            mse.sqrt()
        } else if mse <= 1e-12 {
            100.0
        } else {
            (10.0 * (255.0 * 255.0 / mse).log10() * 2.0).clamp(0.0, 100.0)
        }
    }

    impl Metric for MockMetric {
        type Output = MockEval;
        fn id(&self) -> MetricId {
            MetricId::new("zenjpeg-test-mock", zenpsy_api::implementation!(1))
        }
        fn score_specs(&self) -> &[ScoreSpec] {
            core::slice::from_ref(self.spec())
        }
        fn evaluate(
            &mut self,
            reference: &FrameView<'_>,
            candidate: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            let r = copy_packed_rgb(reference)?;
            let c = copy_packed_rgb(candidate)?;
            Ok(MockEval {
                spec: self.spec(),
                value: Some(compute_mock_score(*self, &r, &c)),
            })
        }
    }

    impl PrepareReference for MockMetric {
        type Prepared = MockPrepared;
        fn warm_reference(
            &self,
            reference: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Prepared> {
            if matches!(self.fault, MockFault::PrepareErr) {
                return Err(mock_err(MetricErrorKind::UnsupportedRequest));
            }
            let (w, _h) = reference.size();
            let ref_rgb = copy_packed_rgb(reference)?;
            Ok(MockPrepared {
                metric: *self,
                ref_rgb,
                width: w as usize,
            })
        }
    }

    impl WarmReference for MockPrepared {
        type Output = MockEval;
        fn score_specs(&self) -> &[ScoreSpec] {
            core::slice::from_ref(self.metric.spec())
        }
        fn evaluate(
            &mut self,
            candidate: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            if matches!(self.metric.fault, MockFault::EvalErr) {
                return Err(mock_err(MetricErrorKind::UnsupportedRequest));
            }
            let c = copy_packed_rgb(candidate)?;
            let val = if matches!(self.metric.fault, MockFault::EmptyScore) {
                None
            } else {
                Some(compute_mock_score(self.metric, &self.ref_rgb, &c))
            };
            Ok(MockEval {
                spec: self.metric.spec(),
                value: val,
            })
        }
    }

    impl PreparePatchSession for MockPrepared {
        type Session<'a>
            = MockSession<'a>
        where
            Self: 'a;

        fn warm_patch_session<'a>(
            &'a self,
            baseline: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Session<'a>> {
            if matches!(self.metric.fault, MockFault::WarmSessionErr) {
                return Err(mock_err(MetricErrorKind::UnsupportedRequest));
            }
            Ok(MockSession {
                prep: self,
                cur_rgb: copy_packed_rgb(baseline)?,
            })
        }
    }

    impl MockSession<'_> {
        fn with_patched_rgb(
            &self,
            rect: PixelRect,
            patch: &FrameView<'_>,
        ) -> MetricResult<Vec<u8>> {
            let p = copy_packed_rgb(patch)?;
            let mut tmp = self.cur_rgb.clone();
            let rw = rect.width as usize;
            let rh = rect.height as usize;
            let rx = rect.x as usize;
            let ry = rect.y as usize;
            for dy in 0..rh {
                let src_off = dy * rw * 3;
                let dst_off = ((ry + dy) * self.prep.width + rx) * 3;
                tmp[dst_off..dst_off + rw * 3].copy_from_slice(&p[src_off..src_off + rw * 3]);
            }
            Ok(tmp)
        }

        fn make_eval(&self, rgb: &[u8]) -> MockEval {
            let value = if matches!(self.prep.metric.fault, MockFault::EmptyScore) {
                None
            } else {
                Some(compute_mock_score(
                    self.prep.metric,
                    &self.prep.ref_rgb,
                    rgb,
                ))
            };
            MockEval {
                spec: self.prep.metric.spec(),
                value,
            }
        }
    }

    impl PatchSession for MockSession<'_> {
        type Output = MockEval;

        fn with_current(
            &self,
            consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
        ) -> MetricResult<()> {
            if matches!(self.prep.metric.fault, MockFault::CurrentErr) {
                return Err(mock_err(MetricErrorKind::UnsupportedRequest));
            }
            let ev = self.make_eval(&self.cur_rgb);
            consumer(&EvaluationRef::new(&ev))
        }

        fn reset_candidate(
            &mut self,
            baseline: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            self.cur_rgb = copy_packed_rgb(baseline)?;
            Ok(self.make_eval(&self.cur_rgb))
        }

        fn probe_patch(
            &mut self,
            region: PixelRect,
            patch: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            if matches!(self.prep.metric.fault, MockFault::ProbeErr) {
                return Err(mock_err(MetricErrorKind::UnsupportedRequest));
            }
            if matches!(self.prep.metric.fault, MockFault::ProbeEmptyScore) {
                return Ok(MockEval {
                    spec: self.prep.metric.spec(),
                    value: None,
                });
            }
            let tmp = self.with_patched_rgb(region, patch)?;
            Ok(self.make_eval(&tmp))
        }

        fn apply_patch(
            &mut self,
            region: PixelRect,
            patch: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<Self::Output> {
            if matches!(self.prep.metric.fault, MockFault::ApplyErr) {
                return Err(mock_err(MetricErrorKind::UnsupportedRequest));
            }
            self.cur_rgb = self.with_patched_rgb(region, patch)?;
            Ok(self.make_eval(&self.cur_rgb))
        }

        fn try_patch(
            &mut self,
            region: PixelRect,
            patch: &FrameView<'_>,
            _opts: EvalOpts<'_>,
            decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
        ) -> MetricResult<PatchDecision> {
            if matches!(self.prep.metric.fault, MockFault::TryErr) {
                return Err(mock_err(MetricErrorKind::UnsupportedRequest));
            }
            let tmp = self.with_patched_rgb(region, patch)?;
            let ev = if matches!(self.prep.metric.fault, MockFault::TryEmptyScore) {
                MockEval {
                    spec: self.prep.metric.spec(),
                    value: None,
                }
            } else {
                self.make_eval(&tmp)
            };
            let decision = decide(&EvaluationRef::new(&ev))?;
            if decision == PatchDecision::Commit {
                self.cur_rgb = tmp;
            }
            Ok(decision)
        }
    }

    fn make_pattern(w: usize, h: usize) -> Vec<u8> {
        let mut rgb = alloc::vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let chk = if ((x / 4) + (y / 4)) % 2 == 0 {
                    30i32
                } else {
                    -30
                };
                rgb[i] = ((x * 5 + y * 3) as i32 % 200 + 30 + chk).clamp(0, 255) as u8;
                rgb[i + 1] = ((x * 2 + y * 7) as i32 % 200 + 25).clamp(0, 255) as u8;
                rgb[i + 2] = ((255 - x * 4 + y * 2) as i32 % 200 + 25 - chk).clamp(0, 255) as u8;
            }
        }
        rgb
    }

    #[test]
    fn patch_rdo_lib_mock_higher_lower_reg_dc_and_all_builders() {
        let (w, h) = (48u32, 32u32);
        let rgb = make_pattern(w as usize, h as usize);

        // Exercise Default, every builder method, regularization > 0, optimize_dc = true,
        // passes = 2 (early convergence or second pass), and Direction::Lower negation.
        let cfg = PatchRdoConfig::default()
            .lambda(12.0)
            .passes(2)
            .optimize_chroma(true)
            .optimize_dc(true)
            .max_probes_per_block(6)
            .min_gain(0.0)
            .distortion_regularization(5.0)
            .max_block_error_ratio(1.5);

        let hi = MockMetric::psnr(false);
        let lo = MockMetric::psnr(true);

        let r_hi = EncoderConfig::ycbcr(70.0, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::HybridMaxCompression)
            .patch_rdo()
            .config(cfg)
            .lambda(12.0)
            .passes(2)
            .optimize_chroma(true)
            .optimize_dc(true)
            .max_probes_per_block(6)
            .distortion_regularization(5.0)
            .max_block_error_ratio(1.5)
            .encode_rgb8(&rgb, w, h, &hi, Unstoppable)
            .expect("higher-is-better mock");
        assert!(r_hi.baseline_bytes() > 0 && r_hi.refined_bytes() > 0);
        assert!(r_hi.baseline_score() > 0.0 && r_hi.refined_score() > 0.0);
        assert!(r_hi.patches_probed() > 0 && r_hi.blocks_visited() > 0);
        assert!(!r_hi.into_jpeg().is_empty());

        // Direction::Lower (negated scores <= 0) + XYB luma-only (optimize_chroma=false -> plane [1])
        // + max_block_error_ratio(INFINITY) + sequential with exact restart markers!
        let r_lo = EncoderConfig::xyb(70.0, XybSubsampling::BQuarter)
            .progressive(false)
            .restart_mcu_rows_exact(1)
            .patch_rdo()
            .optimize_chroma(false)
            .optimize_dc(true)
            .max_block_error_ratio(f64::INFINITY)
            .encode_rgb8(&rgb, w, h, &lo, Unstoppable)
            .expect("lower-is-better XYB");
        assert!(r_lo.baseline_score() <= 0.0);
        assert!(r_lo.refined_score() <= 0.0);

        // Also cover restart_reset_period + exact restarts across all color modes (including XYB BQuarter chroma)
        for mode in [
            ColorMode::Xyb {
                subsampling: XybSubsampling::BQuarter,
            },
            ColorMode::QYbr {
                subsampling: QYbrSubsampling::ByQuarter,
            },
            ColorMode::QYbr {
                subsampling: QYbrSubsampling::Full,
            },
            ColorMode::Xyb {
                subsampling: XybSubsampling::Full,
            },
            ColorMode::Rgb,
            ColorMode::Grayscale,
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::HalfHorizontal,
            },
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::HalfVertical,
            },
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::None,
            },
        ] {
            let res = EncoderConfig::ycbcr(72.0, ChromaSubsampling::Quarter)
                .color_mode(mode)
                .progressive(false)
                .restart_mcu_rows_exact(1)
                .patch_rdo()
                .max_probes_per_block(3)
                .encode_rgb8(&rgb, w, h, &hi, Unstoppable)
                .unwrap();
            assert!(!res.jpeg().is_empty());
        }

        // Validation error branches on min_gain, distortion_regularization & max_block_error_ratio
        let base = || PatchRdo::new(EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter));
        assert!(
            base()
                .config(PatchRdoConfig::new().min_gain(f64::NAN))
                .encode_rgb8(&rgb, w, h, &hi, Unstoppable)
                .is_err()
        );
        assert!(
            base()
                .distortion_regularization(-1.0)
                .encode_rgb8(&rgb, w, h, &hi, Unstoppable)
                .is_err()
        );
        assert!(
            base()
                .distortion_regularization(f64::NAN)
                .encode_rgb8(&rgb, w, h, &hi, Unstoppable)
                .is_err()
        );
        assert!(
            base()
                .max_block_error_ratio(0.5)
                .encode_rgb8(&rgb, w, h, &hi, Unstoppable)
                .is_err()
        );
        assert!(
            base()
                .max_block_error_ratio(f64::NAN)
                .encode_rgb8(&rgb, w, h, &hi, Unstoppable)
                .is_err()
        );
    }

    #[test]
    fn patch_rdo_and_zenpsy_scorer_error_and_autopick_paths() {
        let (w, h) = (32u32, 32u32);
        let rgb = make_pattern(w as usize, h as usize);

        // Exercise JpegliProgressive (multi-band + SA Al=2->1->0 refinement scans!)
        // AND odd 24x20 dimensions (hits rows_buffered > 0 flush AND padded 4:2:0 MCU rw == 0 / rh == 0)
        // AND flat 16x16 image (hits has_raw_ac == false, n_cands == 0, passes == 2 early exit).
        let hi_sa = MockMetric::psnr(false);
        let odd_rgb = make_pattern(24, 20);
        let sa_res = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::JpegliProgressive)
            .patch_rdo()
            .passes(2)
            .optimize_dc(true)
            .max_probes_per_block(6)
            .encode_rgb8(&odd_rgb, 24, 20, &hi_sa, Unstoppable)
            .expect("Jpegli SA progressive + odd MCU padding");
        assert!(!sa_res.jpeg().is_empty());

        let flat_rgb = alloc::vec![128u8; 16 * 16 * 3];
        let flat_res = EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter)
            .patch_rdo()
            .passes(2)
            .encode_rgb8(&flat_rgb, 16, 16, &hi_sa, Unstoppable)
            .expect("flat zero-AC early break");
        assert_eq!(flat_res.patches_committed(), 0);

        // Also cover Jpegli SA on 4:4:4 (exercises step_ratio freq weighting + SA) and QYbr/XYB progressive
        for cfg in [
            EncoderConfig::ycbcr(82.0, ChromaSubsampling::None)
                .optimization(OptimizationPreset::JpegliProgressive),
            EncoderConfig::qybr(82.0, QYbrSubsampling::ByQuarter)
                .optimization(OptimizationPreset::JpegliProgressive),
            EncoderConfig::qybr(82.0, QYbrSubsampling::Full)
                .optimization(OptimizationPreset::JpegliProgressive),
            EncoderConfig::xyb(82.0, XybSubsampling::BQuarter)
                .optimization(OptimizationPreset::JpegliProgressive),
            EncoderConfig::xyb(82.0, XybSubsampling::Full)
                .optimization(OptimizationPreset::JpegliProgressive),
        ] {
            let res = cfg
                .patch_rdo()
                .max_probes_per_block(4)
                .encode_rgb8(&rgb, w, h, &hi_sa, Unstoppable)
                .unwrap();
            assert!(!res.jpeg().is_empty());
        }

        // Exercise every MockFault propagation path
        for fault in [
            MockFault::PrepareErr,
            MockFault::WarmSessionErr,
            MockFault::CurrentErr,
            MockFault::ProbeErr,
            MockFault::ProbeEmptyScore,
            MockFault::TryErr,
            MockFault::TryEmptyScore,
            MockFault::ApplyErr,
            MockFault::EmptyScore,
        ] {
            let m = MockMetric {
                lower_is_better: false,
                fault,
                fixed_score: None,
            };
            let res = EncoderConfig::ycbcr(70.0, ChromaSubsampling::Quarter)
                .patch_rdo()
                .lambda(0.0)
                .max_probes_per_block(3)
                .encode_rgb8(&rgb, w, h, &m, Unstoppable);
            assert!(res.is_err(), "expected fault to propagate");
        }

        // ZenpsyScorer: explicit Clone::clone, Direction::Lower, bad len, EvalErr, EmptyScore
        let lo = MockMetric::psnr(true);
        let scorer = ZenpsyScorer::new(&lo);
        #[allow(clippy::clone_on_copy)]
        let scorer_cloned = scorer.clone();
        assert!(scorer.prepare(&rgb[..3], w, h).is_err());
        let prep = scorer_cloned.prepare(&rgb, w, h).unwrap();
        assert!(prep.score(&rgb[..3]).is_err());
        assert!(prep.score(&rgb).unwrap() <= 0.0);

        let prep_err_m = MockMetric {
            lower_is_better: false,
            fault: MockFault::PrepareErr,
            fixed_score: None,
        };
        assert!(ZenpsyScorer::new(&prep_err_m).prepare(&rgb, w, h).is_err());

        let err_m = MockMetric {
            lower_is_better: false,
            fault: MockFault::EvalErr,
            fixed_score: None,
        };
        let err_p = ZenpsyScorer::new(&err_m).prepare(&rgb, w, h).unwrap();
        assert!(err_p.score(&rgb).is_err());

        let empty_m = MockMetric {
            lower_is_better: false,
            fault: MockFault::EmptyScore,
            fixed_score: None,
        };
        let empty_p = ZenpsyScorer::new(&empty_m).prepare(&rgb, w, h).unwrap();
        assert!(empty_p.score(&rgb).is_err());

        // AutoPick::encode_rgb8_zenpsy_patch_rdo + encode_bytes_zenpsy_patch_rdo
        // covering RateDistortion, TargetScore (met + unmet), MaxBytes (met + unmet), and
        // both Rgb8Srgb direct shortcut and layout conversion.
        let hi = MockMetric::psnr(false);
        let pr = PatchRdoConfig::new().max_probes_per_block(3);
        let pick = AutoPick::new(EncoderConfig::ycbcr(72.0, ChromaSubsampling::Quarter))
            .candidates(CandidateSet::ycbcr_only());
        assert!(
            pick.encode_bytes_zenpsy_patch_rdo(
                &rgb,
                w,
                h,
                PixelLayout::Rgb8Srgb,
                &hi,
                pr,
                Unstoppable
            )
            .is_ok()
        );
        // Unmet TargetScore & unmet MaxBytes branches
        let ts_unmet = pick
            .clone()
            .objective(PickObjective::TargetScore {
                min_score: 200.0,
                tolerance: 0.1,
                max_iters: 2,
            })
            .encode_rgb8_zenpsy_patch_rdo(&rgb, w, h, &hi, pr, Unstoppable)
            .unwrap();
        assert!(!ts_unmet.target_met());

        let mb_unmet = pick
            .clone()
            .objective(PickObjective::MaxBytes {
                max_bytes: 10,
                max_iters: 2,
            })
            .encode_rgb8_zenpsy_patch_rdo(&rgb, w, h, &hi, pr, Unstoppable)
            .unwrap();
        assert!(!mb_unmet.target_met());

        // target_quality::encode_rgb8_with_zenpsy: Direction::Higher, Direction::Lower, errors
        let tq_lo = crate::target_quality::encode_rgb8_with_zenpsy(
            &EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter),
            &rgb,
            w,
            h,
            -20.0,
            &crate::target_quality::TargetOptions {
                max_encodes: 3,
                ..Default::default()
            },
            &lo,
            Unstoppable,
        )
        .unwrap();
        assert!(!tq_lo.data.is_empty());

        // AutoPick::encode_rgb8_zenpsy_patch_rdo reject path (zero-commit PatchRdo leaves
        // identical bytes & score under TargetScore -> accept == false!)
        let const_m = MockMetric {
            lower_is_better: false,
            fault: MockFault::None,
            fixed_score: Some(50.0),
        };
        let rej = pick
            .clone()
            .objective(PickObjective::TargetScore {
                min_score: 40.0,
                tolerance: 50.0,
                max_iters: 2,
            })
            .encode_rgb8_zenpsy_patch_rdo(
                &rgb,
                w,
                h,
                &const_m,
                PatchRdoConfig::new()
                    .min_gain(1_000.0)
                    .max_probes_per_block(2),
                Unstoppable,
            )
            .unwrap();
        assert!(rej.target_met());

        // MaxBytes search hitting replace == false on best_feasible (high warm-start q fits,
        // subsequent lower q probe also fits with smaller q)
        let mb_replace_false =
            AutoPick::new(EncoderConfig::ycbcr(80.0, ChromaSubsampling::Quarter))
                .candidates(CandidateSet::ycbcr_only())
                .quality_bounds(20.0, 95.0)
                .objective(PickObjective::MaxBytes {
                    max_bytes: 950,
                    max_iters: 6,
                })
                .encode_rgb8_zenpsy(&rgb, w, h, &hi, Unstoppable)
                .unwrap();
        assert!(!mb_replace_false.jpeg().is_empty());

        assert!(
            crate::target_quality::encode_rgb8_with_zenpsy(
                &EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter),
                &rgb,
                0,
                h,
                70.0,
                &Default::default(),
                &hi,
                Unstoppable,
            )
            .is_err()
        );
        assert!(
            crate::target_quality::encode_rgb8_with_zenpsy(
                &EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter),
                &rgb,
                w,
                0,
                70.0,
                &Default::default(),
                &hi,
                Unstoppable,
            )
            .is_err()
        );
        assert!(
            crate::target_quality::encode_rgb8_with_zenpsy(
                &EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter),
                &rgb,
                w,
                h,
                70.0,
                &Default::default(),
                &prep_err_m,
                Unstoppable,
            )
            .is_err()
        );
        assert!(
            crate::target_quality::encode_rgb8_with_zenpsy(
                &EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter),
                &rgb,
                w,
                h,
                70.0,
                &Default::default(),
                &err_m,
                Unstoppable,
            )
            .is_err()
        );
        assert!(
            crate::target_quality::encode_rgb8_with_zenpsy(
                &EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter),
                &rgb[..3],
                w,
                h,
                70.0,
                &Default::default(),
                &hi,
                Unstoppable,
            )
            .is_err()
        );
        assert!(
            crate::target_quality::encode_rgb8_with_zenpsy(
                &EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter),
                &rgb,
                w,
                h,
                70.0,
                &Default::default(),
                &empty_m,
                Unstoppable,
            )
            .is_err()
        );
    }

    #[test]
    fn patch_rdo_staged_evaluate_shared_preferred_format_rdo_score_and_fail_fast() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        use zenpsy_api::{
            FrameView, InputFormatPreference, ScoreScale, SpatialPooling, StageDecision,
            StagedPatchSession,
        };

        #[derive(Default)]
        struct Counters {
            stage_calls: AtomicUsize,
            commit_staged_calls: AtomicUsize,
            probe_calls: AtomicUsize,
            apply_calls: AtomicUsize,
            try_calls: AtomicUsize,
            eval_shared_calls: AtomicUsize,
            warm_session_calls: AtomicUsize,
            seen_fmt: AtomicUsize, // 1=RGB8, 2=F32Packed, 3=F32Planar
        }

        fn frame_to_rgb8_and_kind(frame: &FrameView<'_>) -> MetricResult<(Vec<u8>, usize)> {
            match frame {
                FrameView::Packed(p) if p.format() == &zenpixels::formats::RGB8_SRGB => {
                    let mut out = Vec::with_capacity((p.width() * p.height() * 3) as usize);
                    for y in 0..p.height() {
                        out.extend_from_slice(&p.row(y)[..(p.width() * 3) as usize]);
                    }
                    Ok((out, 1))
                }
                FrameView::Packed(p) if p.format() == &zenpixels::formats::RGBF32_LINEAR => {
                    let mut out = Vec::with_capacity((p.width() * p.height() * 3) as usize);
                    for y in 0..p.height() {
                        let row: &[f32] =
                            bytemuck::cast_slice(&p.row(y)[..(p.width() * 12) as usize]);
                        for &v in row {
                            out.push(linear_srgb::default::linear_to_srgb_u8(v));
                        }
                    }
                    Ok((out, 2))
                }
                FrameView::Planar(p) => {
                    let (w, h) = (p.width() as usize, p.height() as usize);
                    let ps = p.planes();
                    let mut out = Vec::with_capacity(w * h * 3);
                    for y in 0..h {
                        let rr = ps[0].row_as::<f32>(y as u32).unwrap();
                        let gr = ps[1].row_as::<f32>(y as u32).unwrap();
                        let br = ps[2].row_as::<f32>(y as u32).unwrap();
                        for x in 0..w {
                            out.push(linear_srgb::default::linear_to_srgb_u8(rr[x]));
                            out.push(linear_srgb::default::linear_to_srgb_u8(gr[x]));
                            out.push(linear_srgb::default::linear_to_srgb_u8(br[x]));
                        }
                    }
                    Ok((out, 3))
                }
                _ => Err(mock_err(MetricErrorKind::UnsupportedInput)),
            }
        }

        static MAX_DEAD: ScoreSpec = ScoreSpec::new("max_dead", Direction::Lower)
            .with_perfect(0.0)
            .with_spatial_pooling(SpatialPooling::Max);
        static LIN_E: ScoreSpec = ScoreSpec::new("lin_e", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(ScoreScale::LinearEnergy)
            .with_spatial_pooling(SpatialPooling::Mean);

        struct RichEval {
            with_max_dead: bool,
            val: f64,
        }
        impl Evaluation for RichEval {
            fn scores(&self) -> impl Iterator<Item = Score<'_>> {
                let mut v = alloc::vec::Vec::with_capacity(2);
                if self.with_max_dead {
                    v.push(Score::new(&MAX_DEAD, 42.0)); // constant flat-gradient Max
                    v.push(Score::new(&LIN_E, self.val));
                } else {
                    v.push(Score::new(&MOCK_HIGHER, self.val));
                }
                v.into_iter()
            }
        }

        struct RichMetric {
            pref: InputFormatPreference,
            staged: bool,
            supports_patch: bool,
            supports_shared: bool,
            with_max_dead: bool,
            counters: alloc::sync::Arc<Counters>,
        }
        struct RichPrepared {
            ref_rgb: Vec<u8>,
            width: usize,
            staged: bool,
            supports_patch: bool,
            supports_shared: bool,
            with_max_dead: bool,
            counters: alloc::sync::Arc<Counters>,
        }
        struct RichSession<'a> {
            prep: &'a RichPrepared,
            cur_rgb: Vec<u8>,
            staged_buf: Option<Vec<u8>>,
        }

        impl RichPrepared {
            fn score_rgb(&self, cand: &[u8]) -> RichEval {
                let mut mse = 0.0f64;
                for (&a, &b) in self.ref_rgb.iter().zip(cand) {
                    let d = f64::from(a) - f64::from(b);
                    mse += d * d;
                }
                mse /= self.ref_rgb.len().max(1) as f64;
                if self.with_max_dead {
                    RichEval {
                        with_max_dead: true,
                        val: mse.sqrt(),
                    }
                } else {
                    let s = if mse <= 1e-12 {
                        100.0
                    } else {
                        (10.0 * (255.0 * 255.0 / mse).log10() * 2.0).clamp(0.0, 100.0)
                    };
                    RichEval {
                        with_max_dead: false,
                        val: s,
                    }
                }
            }
        }

        impl Metric for RichMetric {
            type Output = RichEval;
            fn id(&self) -> MetricId {
                MetricId::new("rich-013-mock", zenpsy_api::implementation!(1))
            }
            fn preferred_input_format(&self) -> InputFormatPreference {
                self.pref
            }
            fn evaluate(
                &mut self,
                r: &FrameView<'_>,
                c: &FrameView<'_>,
                opts: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.warm_reference(r, opts)?.evaluate(c, opts)
            }
        }
        impl PrepareReference for RichMetric {
            type Prepared = RichPrepared;
            fn warm_reference(
                &self,
                r: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Prepared> {
                let (ref_rgb, kind) = frame_to_rgb8_and_kind(r)?;
                self.counters.seen_fmt.store(kind, Ordering::SeqCst);
                Ok(RichPrepared {
                    ref_rgb,
                    width: r.width() as usize,
                    staged: self.staged,
                    supports_patch: self.supports_patch,
                    supports_shared: self.supports_shared,
                    with_max_dead: self.with_max_dead,
                    counters: alloc::sync::Arc::clone(&self.counters),
                })
            }
        }
        impl WarmReference for RichPrepared {
            type Output = RichEval;
            fn evaluate(
                &mut self,
                c: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                let (cand, _) = frame_to_rgb8_and_kind(c)?;
                Ok(self.score_rgb(&cand))
            }
            fn evaluate_shared(
                &self,
                c: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                if !self.supports_shared {
                    return Err(mock_err(MetricErrorKind::UnsupportedRequest));
                }
                self.counters
                    .eval_shared_calls
                    .fetch_add(1, Ordering::SeqCst);
                let (cand, _) = frame_to_rgb8_and_kind(c)?;
                Ok(self.score_rgb(&cand))
            }
        }
        impl PreparePatchSession for RichPrepared {
            type Session<'a>
                = RichSession<'a>
            where
                Self: 'a;
            fn supports_patch_session(&self) -> bool {
                self.supports_patch
            }
            fn warm_patch_session<'a>(
                &'a self,
                b: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Session<'a>> {
                self.counters
                    .warm_session_calls
                    .fetch_add(1, Ordering::SeqCst);
                let (cur_rgb, _) = frame_to_rgb8_and_kind(b)?;
                Ok(RichSession {
                    prep: self,
                    cur_rgb,
                    staged_buf: None,
                })
            }
        }
        impl RichSession<'_> {
            fn patch_rgb(&self, rect: PixelRect, patch: &FrameView<'_>) -> MetricResult<Vec<u8>> {
                let (p, _) = frame_to_rgb8_and_kind(patch)?;
                let mut tmp = self.cur_rgb.clone();
                let rw = rect.width as usize;
                let rh = rect.height as usize;
                for dy in 0..rh {
                    let src = dy * rw * 3;
                    let dst = ((rect.y as usize + dy) * self.prep.width + rect.x as usize) * 3;
                    tmp[dst..dst + rw * 3].copy_from_slice(&p[src..src + rw * 3]);
                }
                Ok(tmp)
            }
        }
        impl PatchSession for RichSession<'_> {
            type Output = RichEval;
            fn with_current(
                &self,
                consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
            ) -> MetricResult<()> {
                let ev = self.prep.score_rgb(&self.cur_rgb);
                consumer(&EvaluationRef::new(&ev))
            }
            fn reset_candidate(
                &mut self,
                b: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.staged_buf = None;
                let (cur_rgb, _) = frame_to_rgb8_and_kind(b)?;
                self.cur_rgb = cur_rgb;
                Ok(self.prep.score_rgb(&self.cur_rgb))
            }
            fn probe_patch(
                &mut self,
                region: PixelRect,
                patch: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.prep
                    .counters
                    .probe_calls
                    .fetch_add(1, Ordering::SeqCst);
                let tmp = self.patch_rgb(region, patch)?;
                Ok(self.prep.score_rgb(&tmp))
            }
            fn apply_patch(
                &mut self,
                region: PixelRect,
                patch: &FrameView<'_>,
                _: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.staged_buf = None;
                self.prep
                    .counters
                    .apply_calls
                    .fetch_add(1, Ordering::SeqCst);
                self.cur_rgb = self.patch_rgb(region, patch)?;
                Ok(self.prep.score_rgb(&self.cur_rgb))
            }
            fn try_patch(
                &mut self,
                region: PixelRect,
                patch: &FrameView<'_>,
                _: EvalOpts<'_>,
                decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
            ) -> MetricResult<PatchDecision> {
                self.prep.counters.try_calls.fetch_add(1, Ordering::SeqCst);
                let tmp = self.patch_rgb(region, patch)?;
                let ev = self.prep.score_rgb(&tmp);
                let d = decide(&EvaluationRef::new(&ev))?;
                if d == PatchDecision::Commit {
                    self.staged_buf = None;
                    self.cur_rgb = tmp;
                }
                Ok(d)
            }
            fn as_staged(&self) -> Option<&dyn StagedPatchSession<Output = Self::Output>> {
                self.prep.staged.then_some(self as _)
            }
            fn as_staged_mut(
                &mut self,
            ) -> Option<&mut dyn StagedPatchSession<Output = Self::Output>> {
                self.prep.staged.then_some(self as _)
            }
        }
        impl StagedPatchSession for RichSession<'_> {
            fn has_staged(&self) -> bool {
                self.staged_buf.is_some()
            }
            fn stage_patch(
                &mut self,
                region: PixelRect,
                patch: &FrameView<'_>,
                _: EvalOpts<'_>,
                decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
            ) -> MetricResult<StageDecision> {
                self.prep
                    .counters
                    .stage_calls
                    .fetch_add(1, Ordering::SeqCst);
                let tmp = self.patch_rgb(region, patch)?;
                let ev = self.prep.score_rgb(&tmp);
                let d = decide(&EvaluationRef::new(&ev))?;
                if d == StageDecision::KeepAsBest {
                    self.staged_buf = Some(tmp);
                }
                Ok(d)
            }
            fn commit_staged(&mut self) -> MetricResult<()> {
                let Some(buf) = self.staged_buf.take() else {
                    return Err(mock_err(MetricErrorKind::InvalidConfig));
                };
                self.prep
                    .counters
                    .commit_staged_calls
                    .fetch_add(1, Ordering::SeqCst);
                self.cur_rgb = buf;
                Ok(())
            }
            fn discard_staged(&mut self) {
                self.staged_buf = None;
            }
        }

        let (w, h) = (48u32, 32u32);
        let rgb = make_pattern(w as usize, h as usize);
        let cfg = EncoderConfig::ycbcr(72.0, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::HybridMaxCompression);

        // 1. StagedPatchSession avoids apply_patch re-probing and matches fallback bit-for-bit!
        let c_staged = alloc::sync::Arc::new(Counters::default());
        let m_staged = RichMetric {
            pref: InputFormatPreference::SrgbU8Packed,
            staged: true,
            supports_patch: true,
            supports_shared: true,
            with_max_dead: false,
            counters: alloc::sync::Arc::clone(&c_staged),
        };
        let c_fallback = alloc::sync::Arc::new(Counters::default());
        let m_fallback = RichMetric {
            pref: InputFormatPreference::SrgbU8Packed,
            staged: false,
            supports_patch: true,
            supports_shared: true,
            with_max_dead: false,
            counters: alloc::sync::Arc::clone(&c_fallback),
        };
        let pr_cfg = PatchRdoConfig::new()
            .max_probes_per_block(6)
            .auto_lambda(true);
        let res_staged = cfg
            .clone()
            .patch_rdo()
            .config(pr_cfg)
            .encode_rgb8(&rgb, w, h, &m_staged, Unstoppable)
            .unwrap();
        let res_fallback = cfg
            .clone()
            .patch_rdo()
            .config(pr_cfg)
            .encode_rgb8(&rgb, w, h, &m_fallback, Unstoppable)
            .unwrap();
        assert_eq!(res_staged.jpeg(), res_fallback.jpeg());
        assert_eq!(res_staged.patches_probed(), res_fallback.patches_probed());
        assert_eq!(
            res_staged.patches_committed(),
            res_fallback.patches_committed()
        );
        assert!(c_staged.stage_calls.load(Ordering::SeqCst) > 0);
        assert!(c_staged.commit_staged_calls.load(Ordering::SeqCst) > 0);
        assert_eq!(c_staged.apply_calls.load(Ordering::SeqCst), 0);
        assert_eq!(c_staged.probe_calls.load(Ordering::SeqCst), 0);
        assert_eq!(c_staged.eval_shared_calls.load(Ordering::SeqCst), 2);

        // 2. encode_rgb8_with_prepared(&PreparedReference<P>) with auto_lambda(true)
        //    uses evaluate_shared(&self) (and falls back cleanly via PatchSession when
        //    supports_shared == false)!
        let prep_shared = zenpsy_api::prepare_reference(
            &m_staged,
            &FrameView::Packed(
                zenpixels::PixelView::new(
                    &rgb,
                    w,
                    h,
                    (w * 3) as usize,
                    &zenpixels::formats::RGB8_SRGB,
                )
                .unwrap(),
            ),
            EvalOpts::new(),
        )
        .unwrap();
        let prev_shared = c_staged.eval_shared_calls.load(Ordering::SeqCst);
        let res_prep_shared = cfg
            .clone()
            .patch_rdo()
            .auto_lambda(true)
            .encode_rgb8_with_prepared(&rgb, w, h, &prep_shared, Unstoppable)
            .unwrap();
        assert_eq!(res_prep_shared.jpeg(), res_staged.jpeg());
        assert_eq!(
            c_staged.eval_shared_calls.load(Ordering::SeqCst),
            prev_shared + 2
        );

        // Mismatched PreparedReference dimensions must fail fast before encoding.
        let small_rgb = alloc::vec![128u8; 16 * 16 * 3];
        let prep_small = zenpsy_api::prepare_reference(
            &m_staged,
            &FrameView::Packed(
                zenpixels::PixelView::new(
                    &small_rgb,
                    16,
                    16,
                    16 * 3,
                    &zenpixels::formats::RGB8_SRGB,
                )
                .unwrap(),
            ),
            EvalOpts::new(),
        )
        .unwrap();
        assert!(
            cfg.clone()
                .patch_rdo()
                .encode_rgb8_with_prepared(&rgb, w, h, &prep_small, Unstoppable)
                .is_err()
        );

        let c_noshared = alloc::sync::Arc::new(Counters::default());
        let m_noshared = RichMetric {
            pref: InputFormatPreference::SrgbU8Packed,
            staged: true,
            supports_patch: true,
            supports_shared: false,
            with_max_dead: false,
            counters: alloc::sync::Arc::clone(&c_noshared),
        };
        let prep_noshared = zenpsy_api::prepare_reference(
            &m_noshared,
            &FrameView::Packed(
                zenpixels::PixelView::new(
                    &rgb,
                    w,
                    h,
                    (w * 3) as usize,
                    &zenpixels::formats::RGB8_SRGB,
                )
                .unwrap(),
            ),
            EvalOpts::new(),
        )
        .unwrap();
        let res_prep_noshared = cfg
            .clone()
            .patch_rdo()
            .auto_lambda(true)
            .encode_rgb8_with_prepared(&rgb, w, h, &prep_noshared, Unstoppable)
            .unwrap();
        assert_eq!(res_prep_noshared.jpeg(), res_staged.jpeg());
        assert_eq!(c_noshared.eval_shared_calls.load(Ordering::SeqCst), 0);

        // 3. supports_patch_session() == false fails fast before warm_patch_session!
        let c_nopatch = alloc::sync::Arc::new(Counters::default());
        let m_nopatch = RichMetric {
            pref: InputFormatPreference::SrgbU8Packed,
            staged: false,
            supports_patch: false,
            supports_shared: true,
            with_max_dead: false,
            counters: alloc::sync::Arc::clone(&c_nopatch),
        };
        assert!(
            cfg.clone()
                .patch_rdo()
                .encode_rgb8(&rgb, w, h, &m_nopatch, Unstoppable)
                .is_err()
        );
        assert!(
            AutoPick::new(cfg.clone())
                .candidates(CandidateSet::ycbcr_only())
                .encode_rgb8_zenpsy_patch_rdo(&rgb, w, h, &m_nopatch, pr_cfg, Unstoppable)
                .is_err()
        );
        assert_eq!(c_nopatch.warm_session_calls.load(Ordering::SeqCst), 0);

        // 4. preferred_input_format(): LinearRgbF32Planar & LinearRgbF32Packed respected!
        for (pref, expected_kind) in [
            (InputFormatPreference::LinearRgbF32Planar, 3usize),
            (InputFormatPreference::LinearRgbF32Packed, 2usize),
        ] {
            let c_fmt = alloc::sync::Arc::new(Counters::default());
            let m_fmt = RichMetric {
                pref,
                staged: true,
                supports_patch: true,
                supports_shared: true,
                with_max_dead: false,
                counters: alloc::sync::Arc::clone(&c_fmt),
            };
            let res_fmt = cfg
                .clone()
                .patch_rdo()
                .max_probes_per_block(3)
                .encode_rgb8(&rgb, w, h, &m_fmt, Unstoppable)
                .unwrap();
            assert!(!res_fmt.jpeg().is_empty());
            assert_eq!(c_fmt.seen_fmt.load(Ordering::SeqCst), expected_kind);
        }

        // 5. rdo_score() skips flat-gradient SpatialPooling::Max and optimizes via LinearEnergy!
        let c_rdo = alloc::sync::Arc::new(Counters::default());
        let m_rdo = RichMetric {
            pref: InputFormatPreference::SrgbU8Packed,
            staged: true,
            supports_patch: true,
            supports_shared: true,
            with_max_dead: true,
            counters: alloc::sync::Arc::clone(&c_rdo),
        };
        let res_rdo = cfg
            .clone()
            .patch_rdo()
            .auto_lambda(true)
            .max_probes_per_block(4)
            .encode_rgb8(&rgb, w, h, &m_rdo, Unstoppable)
            .unwrap();
        assert!(
            res_rdo.patches_committed() > 0,
            "rdo_score() must bypass flat-gradient SpatialPooling::Max"
        );
        assert!(res_rdo.baseline_score() <= 0.0);

        // 6. P0 regression: default config (auto_lambda=false, lambda=None) with a
        //    metric emitting BOTH a 0-100 headline AND a small-magnitude LinearEnergy
        //    score (~1/1000th scale) must calibrate lambda in LinearEnergy units rather
        //    than applying 0-100 default_rd_lambda(q), bounding headline quality loss!
        static P0_SPECS: [ScoreSpec; 2] = [
            ScoreSpec::new("headline100", Direction::Higher)
                .with_perfect(100.0)
                .with_scale(zenpsy_api::ScoreScale::Psychophysical),
            ScoreSpec::new("small_energy", Direction::Lower)
                .with_perfect(0.0)
                .with_scale(zenpsy_api::ScoreScale::LinearEnergy)
                .with_spatial_pooling(zenpsy_api::SpatialPooling::Mean),
        ];

        struct SmallEnergyEval {
            energy: f64,
        }
        impl Evaluation for SmallEnergyEval {
            fn scores(&self) -> impl Iterator<Item = Score<'_>> {
                [
                    Score::new(&P0_SPECS[0], 100.0 - 1000.0 * self.energy),
                    Score::new(&P0_SPECS[1], self.energy),
                ]
                .into_iter()
            }
        }
        struct SmallEnergyMetric {
            cancel_on_eval: bool,
        }
        struct SmallEnergyPrep {
            ref_rgb: Vec<u8>,
            w: u32,
            h: u32,
            cancel_on_eval: bool,
        }
        struct SmallEnergySess<'a> {
            prep: &'a SmallEnergyPrep,
            live: Vec<u8>,
            sse: f64,
        }
        impl SmallEnergyPrep {
            fn sse_of(&self, view: &FrameView<'_>) -> MetricResult<f64> {
                let FrameView::Packed(p) = view else {
                    return zenpsy_api::fail(MetricError::new(MetricErrorKind::UnsupportedInput));
                };
                let mut sum = 0.0;
                for y in 0..self.h {
                    let row = p.row(y);
                    let off = (y * self.w * 3) as usize;
                    for i in 0..(self.w * 3) as usize {
                        let d = f64::from(self.ref_rgb[off + i]) - f64::from(row[i]);
                        sum += d * d;
                    }
                }
                Ok(sum)
            }
            fn energy(&self, sse: f64) -> f64 {
                sse / (self.ref_rgb.len() as f64 * 255.0 * 255.0)
            }
        }
        impl Metric for SmallEnergyMetric {
            type Output = SmallEnergyEval;
            fn id(&self) -> MetricId {
                MetricId::new("small-energy-p0-mock", zenpsy_api::implementation!(1))
            }
            fn score_specs(&self) -> &[ScoreSpec] {
                &P0_SPECS
            }
            fn evaluate(
                &mut self,
                r: &FrameView<'_>,
                c: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.warm_reference(r, o)?.evaluate(c, o)
            }
        }
        impl WarmReference for SmallEnergyPrep {
            type Output = SmallEnergyEval;
            fn evaluate(
                &mut self,
                c: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                self.evaluate_shared(c, o)
            }
            fn evaluate_shared(
                &self,
                c: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                o.checkpoint()?;
                if self.cancel_on_eval {
                    return zenpsy_api::fail(MetricError::stopped(enough::StopReason::TimedOut));
                }
                Ok(SmallEnergyEval {
                    energy: self.energy(self.sse_of(c)?),
                })
            }
        }
        impl PrepareReference for SmallEnergyMetric {
            type Prepared = SmallEnergyPrep;
            fn warm_reference(
                &self,
                r: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<Self::Prepared> {
                o.checkpoint()?;
                let FrameView::Packed(p) = r else {
                    return zenpsy_api::fail(MetricError::new(MetricErrorKind::UnsupportedInput));
                };
                let (w, h) = (p.width(), p.height());
                let mut ref_rgb = Vec::with_capacity((w * h * 3) as usize);
                for y in 0..h {
                    ref_rgb.extend_from_slice(&p.row(y)[..(w * 3) as usize]);
                }
                Ok(SmallEnergyPrep {
                    ref_rgb,
                    w,
                    h,
                    cancel_on_eval: self.cancel_on_eval,
                })
            }
        }
        impl PreparePatchSession for SmallEnergyPrep {
            type Session<'a>
                = SmallEnergySess<'a>
            where
                Self: 'a;
            fn warm_patch_session<'a>(
                &'a self,
                b: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<Self::Session<'a>> {
                o.checkpoint()?;
                let FrameView::Packed(p) = b else {
                    return zenpsy_api::fail(MetricError::new(MetricErrorKind::UnsupportedInput));
                };
                let mut live = Vec::with_capacity(self.ref_rgb.len());
                for y in 0..self.h {
                    live.extend_from_slice(&p.row(y)[..(self.w * 3) as usize]);
                }
                let sse = self.sse_of(b)?;
                Ok(SmallEnergySess {
                    prep: self,
                    live,
                    sse,
                })
            }
        }
        impl SmallEnergySess<'_> {
            fn delta_sse(&self, rect: PixelRect, patch: &FrameView<'_>) -> MetricResult<f64> {
                let FrameView::Packed(p) = patch else {
                    return zenpsy_api::fail(MetricError::new(MetricErrorKind::UnsupportedInput));
                };
                let mut d = 0.0;
                for py in 0..rect.height {
                    let prow = p.row(py);
                    let off = (((rect.y + py) * self.prep.w + rect.x) * 3) as usize;
                    for i in 0..(rect.width * 3) as usize {
                        let r = f64::from(self.prep.ref_rgb[off + i]);
                        let old = r - f64::from(self.live[off + i]);
                        let new = r - f64::from(prow[i]);
                        d += new * new - old * old;
                    }
                }
                Ok(d)
            }
        }
        impl PatchSession for SmallEnergySess<'_> {
            type Output = SmallEnergyEval;
            fn with_current(
                &self,
                c: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
            ) -> MetricResult<()> {
                let ev = SmallEnergyEval {
                    energy: self.prep.energy(self.sse),
                };
                c(&EvaluationRef::new(&ev))
            }
            fn reset_candidate(
                &mut self,
                b: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                let s = self.prep.warm_patch_session(b, o)?;
                self.live = s.live;
                self.sse = s.sse;
                Ok(SmallEnergyEval {
                    energy: self.prep.energy(self.sse),
                })
            }
            fn probe_patch(
                &mut self,
                r: PixelRect,
                p: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                o.checkpoint()?;
                let d = self.delta_sse(r, p)?;
                Ok(SmallEnergyEval {
                    energy: self.prep.energy(self.sse + d),
                })
            }
            fn apply_patch(
                &mut self,
                r: PixelRect,
                p: &FrameView<'_>,
                o: EvalOpts<'_>,
            ) -> MetricResult<Self::Output> {
                o.checkpoint()?;
                let d = self.delta_sse(r, p)?;
                let FrameView::Packed(pk) = p else {
                    return zenpsy_api::fail(MetricError::new(MetricErrorKind::UnsupportedInput));
                };
                for py in 0..r.height {
                    let off = (((r.y + py) * self.prep.w + r.x) * 3) as usize;
                    let len = (r.width * 3) as usize;
                    self.live[off..off + len].copy_from_slice(&pk.row(py)[..len]);
                }
                self.sse += d;
                Ok(SmallEnergyEval {
                    energy: self.prep.energy(self.sse),
                })
            }
        }

        let res_small_default = cfg
            .clone()
            .patch_rdo()
            .encode_rgb8(
                &rgb,
                w,
                h,
                &SmallEnergyMetric {
                    cancel_on_eval: false,
                },
                Unstoppable,
            )
            .unwrap();
        let headline_base = 100.0 + 1000.0 * res_small_default.baseline_score();
        let headline_ref = 100.0 + 1000.0 * res_small_default.refined_score();
        let headline_loss = headline_base - headline_ref;
        assert!(
            headline_loss < 2.5,
            "default PatchRdo must calibrate lambda for small-magnitude LinearEnergy instead of crushing quality with 0-100 default_rd_lambda: headline_base={headline_base:.2}, headline_ref={headline_ref:.2}, loss={headline_loss:.2}"
        );

        // 7. Metric ErrorKind::Stopped(TimedOut) maps to zenjpeg ErrorKind::Cancelled(TimedOut).
        let err_stop = cfg
            .clone()
            .patch_rdo()
            .auto_lambda(true)
            .encode_rgb8(
                &rgb,
                w,
                h,
                &SmallEnergyMetric {
                    cancel_on_eval: true,
                },
                Unstoppable,
            )
            .unwrap_err();
        assert_eq!(
            err_stop.kind(),
            &crate::error::ErrorKind::Cancelled(enough::StopReason::TimedOut),
            "metric Stopped(TimedOut) must map to Cancelled(TimedOut), got {err_stop:?}"
        );
    }
}
