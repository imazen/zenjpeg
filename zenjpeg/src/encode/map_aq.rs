//! Closed-loop spatial error-map adaptive quantization (`MapView` -> per-block trellis lambda).
//!
//! Works with any [`zenpsy_api::PrepareReference`] metric that emits a native ordered
//! spatial error map ([`zenpsy_api::MapView`], supporting both
//! [`zenpsy_api::MapNormalization::Density`] and [`zenpsy_api::MapNormalization::AdditiveShare`]
//! over arbitrary [`zenpsy_api::MapGrid`] placements).
//!
//! Instead of modifying JPEG quantization tables (which are global per component), [`MapAq`]
//! feeds the scale-invariant log-centered per-block perceptual error density back into
//! `zenjpeg`'s empirical sequential/progressive trellis lambda field (`luma` / `cb` / `cr`
//! multipliers), allocating bits toward visually salient errors while shedding bits from
//! heavily masked regions.

use alloc::vec;
use alloc::vec::Vec;

use enough::Stop;
use zenpixels::{PixelRect, PixelView, formats::RGB8_SRGB};
use zenpsy_api::{Direction, EvalOpts, FrameView, MapView, PrepareReference, WarmReference};

use crate::encode::byte_encoders::{BytesEncoder, PreparedBytesRdo};
use crate::encode::encoder_config::EncoderConfig;
use crate::encode::encoder_types::{HuffmanStrategy, PixelLayout};
use crate::encode::patch_rdo::recon_bridge::ReconHandle;
use crate::encode::trellis::progressive_rdo::{
    TrellisLambdaMaps, map_luma_to_plane, run_trellis_rdo_with_maps,
};
use crate::error::{Error, Result};
use crate::foundation::alloc::checked_size_2d;

/// Spatial pooling mode used when aggregating a [`MapView`] onto each 8×8 luma block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum MapBlockPool {
    /// Area-weighted mean intensive density (`L1`).
    #[default]
    Mean,
    /// Root-mean-square intensive density (`L2`), emphasizing localized artifacts.
    Rms,
    /// Quartic Minkowski mean (`L4`), emphasizing peak ringing/blocking errors within each block.
    P4,
}

/// Reference-centering rule for converting block densities into log-domain lambda updates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum MapCenterMode {
    /// Geometric mean across active blocks (`e_norm > 1e-4`), keeping sparse graphics
    /// and flat backgrounds balanced without collapsing mid-tone edges.
    #[default]
    ActiveGeomMean,
    /// Geometric mean across all blocks including flat zero-error blocks.
    AllGeomMean,
    /// Center relative to the arithmetic mean density (`e_norm == 1.0`).
    MeanDensity,
}

/// Configuration for [`MapAq`] closed-loop spatial error-map trellis modulation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct MapAqConfig {
    strength: f64,
    iterations: u8,
    pool: MapBlockPool,
    center: MapCenterMode,
    keep_prior: bool,
    error_floor: f64,
    max_log_down: f64,
    max_log_up: f64,
    min_mult: f32,
    max_mult: f32,
    lambda_bias: f64,
    chroma_strength: f64,
    preserve_geom_mean: bool,
}

impl Default for MapAqConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl MapAqConfig {
    /// Balanced default tuned across photographic and UI content: `strength = 0.6`,
    /// `iterations = 2`, `MapBlockPool::Rms`, `MapCenterMode::ActiveGeomMean` with
    /// `preserve_geom_mean = true` to avoid bitrate drift on sparse images.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            strength: 0.6,
            iterations: 2,
            pool: MapBlockPool::Rms,
            center: MapCenterMode::ActiveGeomMean,
            keep_prior: true,
            error_floor: 0.15,
            max_log_down: 1.0,
            max_log_up: 1.4,
            min_mult: 0.25,
            max_mult: 4.0,
            lambda_bias: 1.0,
            chroma_strength: 1.0,
            preserve_geom_mean: true,
        }
    }

    /// Log-domain modulation exponent (`mult = exp(strength * delta_log)`).
    #[must_use]
    pub const fn strength(mut self, strength: f64) -> Self {
        self.strength = strength;
        self
    }

    /// Number of closed-loop map evaluation + empirical trellis iterations (`1..=6`).
    #[must_use]
    pub const fn iterations(mut self, iterations: u8) -> Self {
        self.iterations = iterations;
        self
    }

    /// Spatial pooling norm within each 8×8 luma block.
    #[must_use]
    pub const fn pool(mut self, pool: MapBlockPool) -> Self {
        self.pool = pool;
        self
    }

    /// Centering rule defining the zero-shift error reference per image.
    #[must_use]
    pub const fn center(mut self, center: MapCenterMode) -> Self {
        self.center = center;
        self
    }

    /// Whether to start from the encoder's heuristic `T2+T1` lambda map (`true`)
    /// or from a uniform `1.0` multiplier map (`false`).
    #[must_use]
    pub const fn keep_prior(mut self, keep: bool) -> Self {
        self.keep_prior = keep;
        self
    }

    /// Relative additive floor (`e / mean_e + error_floor`) applied before `ln()`.
    #[must_use]
    pub const fn error_floor(mut self, floor: f64) -> Self {
        self.error_floor = floor;
        self
    }

    /// Asymmetric log-ratio clamps `[-max_log_down, max_log_up]` applied before `strength`.
    #[must_use]
    pub const fn log_clamp(mut self, max_log_down: f64, max_log_up: f64) -> Self {
        self.max_log_down = max_log_down;
        self.max_log_up = max_log_up;
        self
    }

    /// Hard clamp bounds `[min_mult, max_mult]` on final per-block lambda multipliers.
    #[must_use]
    pub const fn mult_bounds(mut self, min_mult: f32, max_mult: f32) -> Self {
        self.min_mult = min_mult;
        self.max_mult = max_mult;
        self
    }

    /// Global scalar multiplier applied to the updated lambda map (`1.0` = neutral).
    #[must_use]
    pub const fn lambda_bias(mut self, bias: f64) -> Self {
        self.lambda_bias = bias;
        self
    }

    /// Relative modulation exponent for chroma planes (`0.0` = luma-only, `1.0` = match luma).
    #[must_use]
    pub const fn chroma_strength(mut self, strength: f64) -> Self {
        self.chroma_strength = strength;
        self
    }

    /// Re-center the updated luma lambda map's geometric mean back to the prior's
    /// geometric mean across active blocks to avoid bitrate drift on sparse images.
    #[must_use]
    pub const fn preserve_geom_mean(mut self, preserve: bool) -> Self {
        self.preserve_geom_mean = preserve;
        self
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if !self.strength.is_finite() || self.strength < 0.0 {
            return Err(Error::invalid_config(
                "MapAqConfig strength must be finite and >= 0".into(),
            ));
        }
        if self.iterations == 0 || self.iterations > 6 {
            return Err(Error::invalid_config(
                "MapAqConfig iterations must be in 1..=6".into(),
            ));
        }
        if !self.error_floor.is_finite() || self.error_floor <= 0.0 {
            return Err(Error::invalid_config(
                "MapAqConfig error_floor must be finite and > 0".into(),
            ));
        }
        if !self.max_log_down.is_finite()
            || self.max_log_down < 0.0
            || !self.max_log_up.is_finite()
            || self.max_log_up < 0.0
        {
            return Err(Error::invalid_config(
                "MapAqConfig log_clamp bounds must be finite and >= 0".into(),
            ));
        }
        if !self.min_mult.is_finite()
            || !self.max_mult.is_finite()
            || self.min_mult <= 0.0
            || self.max_mult < self.min_mult
        {
            return Err(Error::invalid_config(
                "MapAqConfig mult_bounds must satisfy 0 < min_mult <= max_mult".into(),
            ));
        }
        if !self.lambda_bias.is_finite() || self.lambda_bias <= 0.0 {
            return Err(Error::invalid_config(
                "MapAqConfig lambda_bias must be finite and > 0".into(),
            ));
        }
        if !self.chroma_strength.is_finite() || self.chroma_strength < 0.0 {
            return Err(Error::invalid_config(
                "MapAqConfig chroma_strength must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }
}

/// Output and diagnostics from [`MapAq`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct MapAqResult {
    jpeg: Vec<u8>,
    baseline_bytes: usize,
    refined_bytes: usize,
    baseline_score: f64,
    refined_score: f64,
    iterations_run: u8,
}

impl MapAqResult {
    /// Final encoded JPEG bytes.
    #[must_use]
    pub fn jpeg(&self) -> &[u8] {
        &self.jpeg
    }

    /// Consume the result and return the final JPEG bytes.
    #[must_use]
    pub fn into_jpeg(self) -> Vec<u8> {
        self.jpeg
    }

    /// Pass-1 encoded size in bytes before closed-loop map modulation.
    #[must_use]
    pub const fn baseline_bytes(&self) -> usize {
        self.baseline_bytes
    }

    /// Final encoded size in bytes after closed-loop map modulation.
    #[must_use]
    pub const fn refined_bytes(&self) -> usize {
        self.refined_bytes
    }

    /// Pass-1 perceptual score (higher = better; negated for [`Direction::Lower`]).
    #[must_use]
    pub const fn baseline_score(&self) -> f64 {
        self.baseline_score
    }

    /// Final perceptual score (higher = better; negated for [`Direction::Lower`]).
    #[must_use]
    pub const fn refined_score(&self) -> f64 {
        self.refined_score
    }

    /// Number of closed-loop modulation iterations completed.
    #[must_use]
    pub const fn iterations_run(&self) -> u8 {
        self.iterations_run
    }
}

/// Closed-loop spatial error-map trellis lambda optimizer driven by any
/// [`zenpsy_api::PrepareReference`] metric emitting a native ordered [`MapView`].
#[derive(Clone, Debug)]
pub struct MapAq {
    base_config: EncoderConfig,
    config: MapAqConfig,
}

impl MapAq {
    /// Create a [`MapAq`] optimizer wrapping `base_config`.
    #[must_use]
    pub fn new(base_config: EncoderConfig) -> Self {
        Self {
            base_config,
            config: MapAqConfig::new(),
        }
    }

    /// Replace the [`MapAqConfig`].
    #[must_use]
    pub const fn config(mut self, config: MapAqConfig) -> Self {
        self.config = config;
        self
    }

    /// Encode packed `RGB8` sRGB input (`width * height * 3` bytes) using `metric`.
    pub fn encode_rgb8<M>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        metric: &M,
        stop: impl Stop,
    ) -> Result<MapAqResult>
    where
        M: PrepareReference,
    {
        validate_rgb8(rgb, width, height)?;
        self.config.validate()?;
        stop.check()?;

        let stride = checked_size_2d(width as usize, 3)?;
        let ref_view = FrameView::Packed(
            PixelView::new(rgb, width, height, stride, &RGB8_SRGB)
                .expect("validated RGB8 dimensions"),
        );
        let mut prepared = metric
            .warm_reference(&ref_view, EvalOpts::new())
            .map_err(|e| Error::invalid_config(alloc::format!("zenpsy prepare failed: {e}")))?;

        self.encode_rgb8_with_prepared(rgb, width, height, &mut prepared, stop)
    }

    /// Encode packed `RGB8` sRGB input reusing an already-prepared [`WarmReference`].
    pub fn encode_rgb8_with_prepared<P>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        prepared: &mut P,
        stop: impl Stop,
    ) -> Result<MapAqResult>
    where
        P: WarmReference,
    {
        let (prep, baseline_bytes, baseline_score, refined_score, iterations_run) =
            self.run_map_aq_state(rgb, width, height, prepared, &stop)?;
        let mut jpeg = Vec::new();
        BytesEncoder::finish_from_rdo_state(prep, &mut jpeg, &stop)?;
        let refined_bytes = jpeg.len();
        Ok(MapAqResult {
            jpeg,
            baseline_bytes,
            refined_bytes,
            baseline_score,
            refined_score,
            iterations_run,
        })
    }

    /// Run closed-loop [`MapAq`] first, then refine the resulting blocks directly with
    /// [`crate::encode::patch_rdo::PatchRdo`] reusing both the prepared reference pyramid
    /// and the retained raw DCT state.
    pub fn encode_rgb8_with_prepared_and_patch_rdo<P>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        prepared: &mut P,
        patch_rdo: crate::encode::patch_rdo::PatchRdoConfig,
        stop: impl Stop,
    ) -> Result<MapAqResult>
    where
        P: WarmReference + zenpsy_api::PreparePatchSession,
    {
        patch_rdo.validate()?;
        let (prep, baseline_bytes, baseline_score, _map_score, iterations_run) =
            self.run_map_aq_state(rgb, width, height, prepared, &stop)?;
        let eff_prdo = if patch_rdo.uses_auto_lambda() {
            let calibrated = crate::encode::patch_rdo::calibrate_lambda_from_state(
                &prep,
                width,
                height,
                prepared,
                self.base_config.quality.to_internal(),
            )?;
            patch_rdo.lambda(calibrated)
        } else {
            patch_rdo
        };
        let prdo_res = crate::encode::patch_rdo::refine_prepared_state(
            prep,
            self.base_config.quality.to_internal(),
            width,
            height,
            prepared,
            eff_prdo,
            &stop,
        )?;
        let refined_bytes = prdo_res.refined_bytes();
        let refined_score = prdo_res.refined_score();
        Ok(MapAqResult {
            jpeg: prdo_res.into_jpeg(),
            baseline_bytes,
            refined_bytes,
            baseline_score,
            refined_score,
            iterations_run,
        })
    }

    fn run_map_aq_state<P: WarmReference>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        prepared: &mut P,
        stop: &impl Stop,
    ) -> Result<(PreparedBytesRdo, usize, f64, f64, u8)> {
        validate_rgb8(rgb, width, height)?;
        self.config.validate()?;
        stop.check()?;

        let mut cfg = self.base_config.clone();
        if !matches!(cfg.huffman, HuffmanStrategy::Optimize) {
            cfg.huffman = HuffmanStrategy::Optimize;
        }
        let mut enc = cfg.encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)?;
        enc.enable_raw_dct_retention()?;
        enc.push_packed(rgb, stop)?;
        let mut prep = enc.finalize_for_patch_rdo(stop)?;

        let mut baseline_jpeg = Vec::new();
        BytesEncoder::serialize_rdo_snapshot(&prep, &mut baseline_jpeg, stop)?;
        let baseline_bytes = baseline_jpeg.len();

        let is_color = !prep.state.config.writes_gray();
        let use_xyb = prep.state.config.use_xyb;
        let has_c2 = use_xyb || prep.state.config.use_qybr;
        let (y_bw, y_bh) = (prep.state.layout.y_blocks_w, prep.state.layout.y_blocks_h);
        let (cb_bw, cb_bh) = if has_c2 {
            (y_bw, y_bh)
        } else {
            (prep.state.layout.c_blocks_w, prep.state.layout.c_blocks_h)
        };
        let (cr_bw, cr_bh) = if has_c2 {
            (prep.state.layout.b_blocks_w, prep.state.layout.b_blocks_h)
        } else {
            (prep.state.layout.c_blocks_w, prep.state.layout.c_blocks_h)
        };

        let mut maps = if self.config.keep_prior
            && let Some(existing) = prep.state.lambda_maps.take()
        {
            existing
        } else {
            TrellisLambdaMaps {
                y: vec![1.0f32; y_bw * y_bh],
                cb: if is_color {
                    vec![1.0f32; cb_bw * cb_bh]
                } else {
                    Vec::new()
                },
                cr: if is_color {
                    vec![1.0f32; cr_bw * cr_bh]
                } else {
                    Vec::new()
                },
            }
        };

        let stride = checked_size_2d(width as usize, 3)?;
        let map_opts = EvalOpts::new().with_native_map();
        let mut baseline_score = f64::NAN;
        let mut last_score = f64::NAN;
        let mut iterations_run = 0u8;

        for iter in 0..self.config.iterations {
            stop.check()?;
            let (_recon, cur_rgb) = ReconHandle::new_from_state(&prep)?;
            let cand_view = FrameView::Packed(
                PixelView::new(&cur_rgb, width, height, stride, &RGB8_SRGB)
                    .expect("reconstructed RGB8 matches validated dimensions"),
            );

            let mut iter_score = None;
            let mut block_errs = vec![0.0f64; y_bw * y_bh];
            let pool = self.config.pool;
            prepared
                .with_evaluation(&cand_view, map_opts, &mut |eval| {
                    iter_score = eval.primary_score().map(|s| match s.spec.direction() {
                        Direction::Lower => -s.value,
                        _ => s.value,
                    });
                    let map = eval.primary_map().ok_or_else(|| {
                        whereat::at(
                            zenpsy_api::MetricError::new(zenpsy_api::ErrorKind::NoMap)
                                .with_message("metric emitted no native spatial map"),
                        )
                    })?;
                    pool_map_to_luma_blocks(
                        &map,
                        width,
                        height,
                        y_bw,
                        y_bh,
                        pool,
                        &mut block_errs,
                    )?;
                    Ok(())
                })
                .map_err(|e| {
                    Error::invalid_config(alloc::format!("map_aq evaluate failed: {e}"))
                })?;

            let score = iter_score.ok_or_else(|| {
                Error::invalid_config("zenpsy metric emitted no primary score".into())
            })?;
            if iter == 0 {
                baseline_score = score;
            }
            last_score = score;

            // Scale-invariant update applied to the perceptual luma map, then mapped to chroma.
            let step_strength = self.config.strength / (self.config.iterations as f64);
            let luma_target = if use_xyb && is_color {
                &mut maps.cb
            } else {
                &mut maps.y
            };
            apply_scale_invariant_update(luma_target, &block_errs, &self.config, step_strength);

            if is_color {
                let luma_copy = if use_xyb {
                    maps.cb.clone()
                } else {
                    maps.y.clone()
                };
                if use_xyb {
                    scale_plane_from_luma(
                        &mut maps.y,
                        &luma_copy,
                        y_bw,
                        y_bh,
                        y_bw,
                        y_bh,
                        self.config.chroma_strength,
                        self.config.min_mult,
                        self.config.max_mult,
                    )?;
                } else {
                    scale_plane_from_luma(
                        &mut maps.cb,
                        &luma_copy,
                        y_bw,
                        y_bh,
                        cb_bw,
                        cb_bh,
                        self.config.chroma_strength,
                        self.config.min_mult,
                        self.config.max_mult,
                    )?;
                }
                scale_plane_from_luma(
                    &mut maps.cr,
                    &luma_copy,
                    y_bw,
                    y_bh,
                    cr_bw,
                    cr_bh,
                    self.config.chroma_strength,
                    self.config.min_mult,
                    self.config.max_mult,
                )?;
            }

            if let Some(scans) = run_trellis_rdo_with_maps(
                &prep.state.config,
                &prep.state.y_quant,
                &prep.state.cb_quant,
                &prep.state.cr_quant,
                &prep.state.layout,
                &mut prep.state.strip_output,
                &maps,
            )? {
                prep.state.cached_scans = Some(scans);
            }
            iterations_run += 1;
        }

        // Re-evaluate final score after the last trellis pass (if iterations > 0).
        if iterations_run > 0 {
            let (_recon, final_rgb) = ReconHandle::new_from_state(&prep)?;
            let cand_view = FrameView::Packed(
                PixelView::new(&final_rgb, width, height, stride, &RGB8_SRGB)
                    .expect("final RGB8 matches validated dimensions"),
            );
            let mut final_score = None;
            prepared
                .with_evaluation(&cand_view, EvalOpts::new(), &mut |eval| {
                    final_score = eval.primary_score().map(|s| match s.spec.direction() {
                        Direction::Lower => -s.value,
                        _ => s.value,
                    });
                    Ok(())
                })
                .map_err(|e| {
                    Error::invalid_config(alloc::format!("map_aq final evaluate failed: {e}"))
                })?;
            if let Some(sc) = final_score {
                last_score = sc;
            }
        }

        prep.state.lambda_maps = Some(maps);
        Ok((
            prep,
            baseline_bytes,
            baseline_score,
            last_score,
            iterations_run,
        ))
    }
}

fn pool_map_to_luma_blocks(
    map: &MapView<'_>,
    width: u32,
    height: u32,
    y_bw: usize,
    y_bh: usize,
    pool: MapBlockPool,
    out: &mut [f64],
) -> zenpsy_api::MetricResult<()> {
    for by in 0..y_bh {
        let py = (by * 8) as u32;
        if py >= height {
            continue;
        }
        let ph = (height - py).min(8);
        for bx in 0..y_bw {
            let px = (bx * 8) as u32;
            if px >= width {
                continue;
            }
            let pw = (width - px).min(8);
            let rect = PixelRect::new(px, py, pw, ph);
            let mut acc = 0.0f64;
            let covered = map.visit_rect_densities(rect, |area, d| {
                let a = area as f64;
                let v = d.max(0.0);
                match pool {
                    MapBlockPool::Mean => acc += v * a,
                    MapBlockPool::Rms => acc += v * v * a,
                    MapBlockPool::P4 => {
                        let v2 = v * v;
                        acc += v2 * v2 * a;
                    }
                }
            })?;
            out[by * y_bw + bx] = if covered == 0 {
                0.0
            } else {
                let avg = acc / (covered as f64);
                match pool {
                    MapBlockPool::Mean => avg,
                    MapBlockPool::Rms => avg.sqrt(),
                    MapBlockPool::P4 => avg.powf(0.25),
                }
            };
        }
    }
    Ok(())
}

fn apply_scale_invariant_update(
    lambda_map: &mut [f32],
    errs: &[f64],
    cfg: &MapAqConfig,
    step_strength: f64,
) {
    let n = lambda_map.len().min(errs.len());
    if n == 0 || step_strength == 0.0 {
        return;
    }
    let sum_e: f64 = errs[..n].iter().copied().sum();
    let mean_e = sum_e / (n as f64);
    if !(mean_e > 1e-12 && mean_e.is_finite()) {
        return;
    }
    let floor = cfg.error_floor;
    let ref_log = match cfg.center {
        MapCenterMode::ActiveGeomMean => {
            let mut s = 0.0f64;
            let mut cnt = 0usize;
            for &e in &errs[..n] {
                let en = e / mean_e;
                if en > 1e-4 {
                    s += (en + floor).ln();
                    cnt += 1;
                }
            }
            if cnt == 0 {
                return;
            }
            s / (cnt as f64)
        }
        MapCenterMode::AllGeomMean => {
            let s: f64 = errs[..n].iter().map(|&e| (e / mean_e + floor).ln()).sum();
            s / (n as f64)
        }
        MapCenterMode::MeanDensity => (1.0 + floor).ln(),
    };

    let prior_log_mean = if cfg.preserve_geom_mean {
        let s: f64 = lambda_map[..n]
            .iter()
            .map(|&v| f64::from(v.max(1e-6)).ln())
            .sum();
        Some(s / (n as f64))
    } else {
        None
    };

    for i in 0..n {
        let en = errs[i] / mean_e;
        let delta = ((en + floor).ln() - ref_log).clamp(-cfg.max_log_down, cfg.max_log_up);
        let next = (f64::from(lambda_map[i]) * (step_strength * delta).exp() * cfg.lambda_bias)
            .clamp(f64::from(cfg.min_mult), f64::from(cfg.max_mult));
        lambda_map[i] = next as f32;
    }

    if let Some(target_log) = prior_log_mean {
        let new_log: f64 = lambda_map[..n]
            .iter()
            .map(|&v| f64::from(v.max(1e-6)).ln())
            .sum::<f64>()
            / (n as f64);
        let scale = (target_log - new_log).exp();
        for v in &mut lambda_map[..n] {
            *v = (f64::from(*v) * scale).clamp(f64::from(cfg.min_mult), f64::from(cfg.max_mult))
                as f32;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scale_plane_from_luma(
    dst: &mut [f32],
    luma: &[f32],
    y_bw: usize,
    y_bh: usize,
    dst_bw: usize,
    dst_bh: usize,
    chroma_strength: f64,
    min_mult: f32,
    max_mult: f32,
) -> Result<()> {
    if chroma_strength <= 0.0 {
        return Ok(());
    }
    let mapped = map_luma_to_plane(luma, y_bw, y_bh, dst_bw, dst_bh)?;
    if (chroma_strength - 1.0).abs() <= 1e-12 {
        dst.copy_from_slice(&mapped);
    } else {
        for (d, &m) in dst.iter_mut().zip(&mapped) {
            let v = (f64::from(m.max(1e-6))).powf(chroma_strength);
            *d = v.clamp(f64::from(min_mult), f64::from(max_mult)) as f32;
        }
    }
    Ok(())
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
    use crate::encode::encoder_types::{
        ChromaSubsampling, OptimizationPreset, QYbrSubsampling, XybSubsampling,
    };
    use enough::Unstoppable;
    use zenpsy_api::{
        ErrorKind as MetricErrorKind, Evaluation, Metric, MetricError, MetricId, MetricResult,
        PatchDecision, PatchSession, PreparePatchSession, Score, ScoreSpec, WarmReference,
    };

    static MOCK_SCORE: ScoreSpec = ScoreSpec::new("mock-jnd", Direction::Lower).with_perfect(0.0);
    static MOCK_MAP: ScoreSpec = ScoreSpec::new("mock.diffmap", Direction::Lower).with_perfect(0.0);

    #[derive(Clone, Copy)]
    enum Fault {
        None,
        NoMap,
        EmptyScore,
        PrepareErr,
        EvalErr,
    }

    struct MockEval {
        score: Option<f64>,
        map: Option<(Vec<f32>, u32, u32)>,
    }

    impl Evaluation for MockEval {
        fn scores(&self) -> impl Iterator<Item = Score<'_>> {
            self.score.map(|v| Score::new(&MOCK_SCORE, v)).into_iter()
        }
        fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
            self.map
                .as_ref()
                .map(|(v, w, h)| MapView::from_f32(&MOCK_MAP, v, *w, *h).unwrap())
                .into_iter()
        }
    }

    struct MockPrep {
        orig: Vec<u8>,
        w: u32,
        h: u32,
        fault: Fault,
        scale: f64,
    }

    impl MockPrep {
        fn mse_and_map(&self, cand: &FrameView<'_>, want_map: bool) -> (f64, Vec<f32>) {
            let FrameView::Packed(p) = cand else {
                panic!("expected packed RGB8");
            };
            let (w, h) = (self.w as usize, self.h as usize);
            let mut sum = 0.0f64;
            let mut map = if want_map {
                Vec::with_capacity(w * h)
            } else {
                Vec::new()
            };
            for y in 0..h {
                let row = p.row(y as u32);
                let ref_row = &self.orig[y * w * 3..(y + 1) * w * 3];
                for x in 0..w {
                    let i = x * 3;
                    let d = ((f64::from(ref_row[i]) - f64::from(row[i])).powi(2)
                        + (f64::from(ref_row[i + 1]) - f64::from(row[i + 1])).powi(2)
                        + (f64::from(ref_row[i + 2]) - f64::from(row[i + 2])).powi(2))
                        / 3.0;
                    let e = d.sqrt() * self.scale;
                    sum += e;
                    if want_map {
                        map.push(e as f32);
                    }
                }
            }
            (sum / ((w * h).max(1) as f64), map)
        }
    }

    impl WarmReference for MockPrep {
        type Output = MockEval;
        fn evaluate(
            &mut self,
            candidate: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<MockEval> {
            match self.fault {
                Fault::EvalErr => {
                    return zenpsy_api::fail(MetricError::new(MetricErrorKind::Internal));
                }
                Fault::EmptyScore => {
                    return Ok(MockEval {
                        score: None,
                        map: opts
                            .diagnostics()
                            .then(|| (vec![0.0; (self.w * self.h) as usize], self.w, self.h)),
                    });
                }
                _ => {}
            }
            let want_map = opts.diagnostics() && !matches!(self.fault, Fault::NoMap);
            let (score, map) = self.mse_and_map(candidate, want_map);
            Ok(MockEval {
                score: Some(score),
                map: want_map.then_some((map, self.w, self.h)),
            })
        }
    }

    struct MockSession<'a> {
        prep: &'a MockPrep,
        cur: Vec<u8>,
        cur_score: f64,
    }

    impl PatchSession for MockSession<'_> {
        type Output = MockEval;
        fn with_current(
            &self,
            consumer: &mut dyn FnMut(&zenpsy_api::EvaluationRef<'_>) -> MetricResult<()>,
        ) -> MetricResult<()> {
            let out = MockEval {
                score: Some(self.cur_score),
                map: None,
            };
            consumer(&zenpsy_api::EvaluationRef::new(&out))
        }
        fn reset_candidate(
            &mut self,
            baseline: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<MockEval> {
            let FrameView::Packed(p) = baseline else {
                return zenpsy_api::fail(MetricError::new(MetricErrorKind::UnsupportedInput));
            };
            self.cur.clear();
            for y in 0..p.height() {
                self.cur.extend_from_slice(p.row(y));
            }
            let (sc, _) = self.prep.mse_and_map(baseline, false);
            self.cur_score = sc;
            Ok(MockEval {
                score: Some(sc),
                map: None,
            })
        }
        fn probe_patch(
            &mut self,
            region: PixelRect,
            patch: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<MockEval> {
            let mut next = self.cur.clone();
            let FrameView::Packed(p) = patch else {
                return zenpsy_api::fail(MetricError::new(MetricErrorKind::UnsupportedInput));
            };
            let w = self.prep.w as usize;
            for dy in 0..region.height as usize {
                let y = region.y as usize + dy;
                let dst = &mut next[(y * w + region.x as usize) * 3
                    ..(y * w + region.x as usize + region.width as usize) * 3];
                dst.copy_from_slice(&p.row(dy as u32)[..region.width as usize * 3]);
            }
            let view = FrameView::Packed(
                PixelView::new(&next, self.prep.w, self.prep.h, w * 3, &RGB8_SRGB).unwrap(),
            );
            let (sc, _) = self.prep.mse_and_map(&view, false);
            Ok(MockEval {
                score: Some(sc),
                map: None,
            })
        }
        fn apply_patch(
            &mut self,
            region: PixelRect,
            patch: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<MockEval> {
            let FrameView::Packed(p) = patch else {
                return zenpsy_api::fail(MetricError::new(MetricErrorKind::UnsupportedInput));
            };
            let w = self.prep.w as usize;
            for dy in 0..region.height as usize {
                let y = region.y as usize + dy;
                let dst = &mut self.cur[(y * w + region.x as usize) * 3
                    ..(y * w + region.x as usize + region.width as usize) * 3];
                dst.copy_from_slice(&p.row(dy as u32)[..region.width as usize * 3]);
            }
            let view = FrameView::Packed(
                PixelView::new(&self.cur, self.prep.w, self.prep.h, w * 3, &RGB8_SRGB).unwrap(),
            );
            let (sc, _) = self.prep.mse_and_map(&view, false);
            self.cur_score = sc;
            Ok(MockEval {
                score: Some(sc),
                map: None,
            })
        }
        fn try_patch(
            &mut self,
            region: PixelRect,
            patch: &FrameView<'_>,
            opts: EvalOpts<'_>,
            decide: &mut dyn FnMut(&zenpsy_api::EvaluationRef<'_>) -> MetricResult<PatchDecision>,
        ) -> MetricResult<PatchDecision> {
            let out = self.probe_patch(region, patch, opts)?;
            let d = decide(&zenpsy_api::EvaluationRef::new(&out))?;
            if d == PatchDecision::Commit {
                self.apply_patch(region, patch, opts)?;
            }
            Ok(d)
        }
    }

    impl PreparePatchSession for MockPrep {
        type Session<'a> = MockSession<'a>;
        fn warm_patch_session<'a>(
            &'a self,
            baseline: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<MockSession<'a>> {
            let FrameView::Packed(p) = baseline else {
                return zenpsy_api::fail(MetricError::new(MetricErrorKind::UnsupportedInput));
            };
            let mut cur = Vec::with_capacity((self.w * self.h * 3) as usize);
            for y in 0..p.height() {
                cur.extend_from_slice(p.row(y));
            }
            let (cur_score, _) = self.mse_and_map(baseline, false);
            Ok(MockSession {
                prep: self,
                cur,
                cur_score,
            })
        }
    }

    struct MockMetric {
        fault: Fault,
        scale: f64,
    }

    impl Metric for MockMetric {
        type Output = MockEval;
        fn id(&self) -> MetricId {
            MetricId::new("mock-jnd", zenpsy_api::implementation!(1))
        }
        fn primary_map_key(&self) -> Option<&str> {
            Some("mock.diffmap")
        }
        fn evaluate(
            &mut self,
            reference: &FrameView<'_>,
            candidate: &FrameView<'_>,
            opts: EvalOpts<'_>,
        ) -> MetricResult<MockEval> {
            self.warm_reference(reference, opts)?
                .evaluate(candidate, opts)
        }
    }

    impl PrepareReference for MockMetric {
        type Prepared = MockPrep;
        fn warm_reference(
            &self,
            reference: &FrameView<'_>,
            _opts: EvalOpts<'_>,
        ) -> MetricResult<MockPrep> {
            if matches!(self.fault, Fault::PrepareErr) {
                return zenpsy_api::fail(MetricError::new(MetricErrorKind::Internal));
            }
            let FrameView::Packed(p) = reference else {
                return zenpsy_api::fail(MetricError::new(MetricErrorKind::UnsupportedInput));
            };
            let mut orig = Vec::with_capacity((p.width() * p.height() * 3) as usize);
            for y in 0..p.height() {
                orig.extend_from_slice(p.row(y));
            }
            Ok(MockPrep {
                orig,
                w: p.width(),
                h: p.height(),
                fault: self.fault,
                scale: self.scale,
            })
        }
    }

    fn make_img(w: usize, h: usize) -> Vec<u8> {
        let mut out = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                let block = if x > w / 3 && y > h / 3 { 45.0 } else { 0.0 };
                out[i] = ((x * 5 + y * 3) as f32 + block).clamp(0.0, 255.0) as u8;
                out[i + 1] = (((x * 7) ^ (y * 11)) as f32 * 0.8 + block).clamp(0.0, 255.0) as u8;
                out[i + 2] = ((y * 9) as f32 + ((x * 13) % 40) as f32).clamp(0.0, 255.0) as u8;
            }
        }
        out
    }

    #[test]
    fn map_aq_validation_and_error_paths() {
        let cfg = MapAqConfig::default();
        assert!(cfg.validate().is_ok());
        assert!(MapAqConfig::new().strength(-0.1).validate().is_err());
        assert!(MapAqConfig::new().strength(f64::NAN).validate().is_err());
        assert!(MapAqConfig::new().iterations(0).validate().is_err());
        assert!(MapAqConfig::new().iterations(7).validate().is_err());
        assert!(MapAqConfig::new().error_floor(0.0).validate().is_err());
        assert!(MapAqConfig::new().log_clamp(-1.0, 1.0).validate().is_err());
        assert!(MapAqConfig::new().log_clamp(1.0, -1.0).validate().is_err());
        assert!(MapAqConfig::new().mult_bounds(0.0, 2.0).validate().is_err());
        assert!(MapAqConfig::new().mult_bounds(3.0, 2.0).validate().is_err());
        assert!(MapAqConfig::new().lambda_bias(0.0).validate().is_err());
        assert!(MapAqConfig::new().chroma_strength(-0.5).validate().is_err());

        let (w, h) = (32u32, 32u32);
        let rgb = make_img(w as usize, h as usize);
        let enc = EncoderConfig::ycbcr(72.0, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::HybridMaxCompression);

        assert!(
            enc.clone()
                .map_aq()
                .encode_rgb8(
                    &rgb,
                    0,
                    h,
                    &MockMetric {
                        fault: Fault::None,
                        scale: 1.0
                    },
                    Unstoppable
                )
                .is_err()
        );
        assert!(
            enc.clone()
                .map_aq()
                .encode_rgb8(
                    &rgb[..10],
                    w,
                    h,
                    &MockMetric {
                        fault: Fault::None,
                        scale: 1.0
                    },
                    Unstoppable
                )
                .is_err()
        );
        assert!(
            enc.clone()
                .map_aq()
                .encode_rgb8(
                    &rgb,
                    w,
                    h,
                    &MockMetric {
                        fault: Fault::PrepareErr,
                        scale: 1.0
                    },
                    Unstoppable
                )
                .is_err()
        );
        assert!(
            enc.clone()
                .map_aq()
                .encode_rgb8(
                    &rgb,
                    w,
                    h,
                    &MockMetric {
                        fault: Fault::EvalErr,
                        scale: 1.0
                    },
                    Unstoppable
                )
                .is_err()
        );
        assert!(
            enc.clone()
                .map_aq()
                .encode_rgb8(
                    &rgb,
                    w,
                    h,
                    &MockMetric {
                        fault: Fault::NoMap,
                        scale: 1.0
                    },
                    Unstoppable
                )
                .is_err()
        );
        assert!(
            enc.clone()
                .map_aq()
                .encode_rgb8(
                    &rgb,
                    w,
                    h,
                    &MockMetric {
                        fault: Fault::EmptyScore,
                        scale: 1.0
                    },
                    Unstoppable
                )
                .is_err()
        );
    }

    #[test]
    fn map_aq_modes_pools_centers_and_patch_rdo_chain() {
        let (w, h) = (48u32, 36u32);
        let rgb = make_img(w as usize, h as usize);
        let metric = MockMetric {
            fault: Fault::None,
            scale: 0.1,
        };

        for pool in [MapBlockPool::Mean, MapBlockPool::Rms, MapBlockPool::P4] {
            for center in [
                MapCenterMode::ActiveGeomMean,
                MapCenterMode::AllGeomMean,
                MapCenterMode::MeanDensity,
            ] {
                let c = MapAqConfig::new()
                    .iterations(1)
                    .pool(pool)
                    .center(center)
                    .chroma_strength(if pool == MapBlockPool::Mean {
                        0.0
                    } else if pool == MapBlockPool::Rms {
                        0.5
                    } else {
                        1.0
                    })
                    .keep_prior(pool != MapBlockPool::Mean)
                    .preserve_geom_mean(center != MapCenterMode::MeanDensity);
                let res = EncoderConfig::ycbcr(70.0, ChromaSubsampling::Quarter)
                    .optimization(OptimizationPreset::HybridMaxCompression)
                    .huffman(HuffmanStrategy::Fixed)
                    .map_aq()
                    .config(c)
                    .encode_rgb8(&rgb, w, h, &metric, Unstoppable)
                    .expect("map_aq encode");
                assert!(!res.jpeg().is_empty());
                assert_eq!(res.iterations_run(), 1);
                assert!(res.baseline_bytes() > 0);
                assert!(res.refined_bytes() > 0);
                assert!(res.baseline_score().is_finite());
                assert!(res.refined_score().is_finite());
            }
        }

        // XYB, QYbr, Grayscale, Sequential
        let cfgs = [
            EncoderConfig::xyb(72.0, XybSubsampling::BQuarter)
                .optimization(OptimizationPreset::HybridMaxCompression),
            EncoderConfig::qybr(72.0, QYbrSubsampling::ByQuarter)
                .optimization(OptimizationPreset::HybridMaxCompression),
            EncoderConfig::grayscale(72.0)
                .progressive(false)
                .optimization(OptimizationPreset::HybridBaseline),
        ];
        for cfg in cfgs {
            let res = cfg
                .map_aq()
                .encode_rgb8(&rgb, w, h, &metric, Unstoppable)
                .expect("map_aq color mode");
            assert!(!res.into_jpeg().is_empty());
        }

        // Combined MapAq + PatchRdo with auto_lambda(true) and scale invariance check
        let ref_view =
            FrameView::Packed(PixelView::new(&rgb, w, h, w as usize * 3, &RGB8_SRGB).unwrap());
        let mut p1 = MockMetric {
            fault: Fault::None,
            scale: 1.0,
        }
        .warm_reference(&ref_view, EvalOpts::new())
        .unwrap();
        let mut p10 = MockMetric {
            fault: Fault::None,
            scale: 10.0,
        }
        .warm_reference(&ref_view, EvalOpts::new())
        .unwrap();

        let mut enc = EncoderConfig::ycbcr(72.0, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::HybridMaxCompression)
            .encode_from_bytes(w, h, PixelLayout::Rgb8Srgb)
            .unwrap();
        enc.enable_raw_dct_retention().unwrap();
        enc.push_packed(&rgb, Unstoppable).unwrap();
        let prep = enc.finalize_for_patch_rdo(Unstoppable).unwrap();
        let l1 = crate::encode::patch_rdo::calibrate_lambda_from_state(&prep, w, h, &mut p1, 72.0)
            .unwrap();
        let l10 =
            crate::encode::patch_rdo::calibrate_lambda_from_state(&prep, w, h, &mut p10, 72.0)
                .unwrap();
        assert!(
            (l10 / l1 - 10.0).abs() < 0.25,
            "expected 10× auto_lambda scaling, got {l1} vs {l10}"
        );

        // Flat solid image falls back cleanly to default_rd_lambda
        let flat = vec![128u8; (w * h * 3) as usize];
        let flat_view =
            FrameView::Packed(PixelView::new(&flat, w, h, w as usize * 3, &RGB8_SRGB).unwrap());
        let mut pf = MockMetric {
            fault: Fault::None,
            scale: 1.0,
        }
        .warm_reference(&flat_view, EvalOpts::new())
        .unwrap();
        let mut fenc = EncoderConfig::ycbcr(72.0, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::HybridMaxCompression)
            .encode_from_bytes(w, h, PixelLayout::Rgb8Srgb)
            .unwrap();
        fenc.enable_raw_dct_retention().unwrap();
        fenc.push_packed(&flat, Unstoppable).unwrap();
        let fprep = fenc.finalize_for_patch_rdo(Unstoppable).unwrap();
        let lf = crate::encode::patch_rdo::calibrate_lambda_from_state(&fprep, w, h, &mut pf, 72.0)
            .unwrap();
        assert!((lf - crate::encode::auto_pick::default_rd_lambda(72.0)).abs() < 1e-6);

        let chained = EncoderConfig::ycbcr(72.0, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::HybridMaxCompression)
            .map_aq()
            .encode_rgb8_with_prepared_and_patch_rdo(
                &rgb,
                w,
                h,
                &mut p1,
                crate::encode::patch_rdo::PatchRdoConfig::new().auto_lambda(true),
                Unstoppable,
            )
            .expect("chained map_aq + patch_rdo auto_lambda");
        assert!(!chained.jpeg().is_empty());

        let mut no_map_target = vec![1.0f32; 4];
        apply_scale_invariant_update(&mut no_map_target, &[0.0; 4], &MapAqConfig::default(), 0.5);
        assert_eq!(no_map_target, vec![1.0; 4]);
        apply_scale_invariant_update(&mut no_map_target, &[1.0; 4], &MapAqConfig::default(), 0.0);
        assert_eq!(no_map_target, vec![1.0; 4]);
    }
}
