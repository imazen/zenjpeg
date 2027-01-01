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

use alloc::vec::Vec;

use enough::Stop;
use zenpixels::PixelRect;
use zenpsy_api::{
    Direction, ErrorKind as MetricErrorKind, EvalOpts, InputFormatPreference, MapView, MetricError,
    PrepareReference, PreparedReference, ScoreScale, WarmReference,
};

use crate::encode::byte_encoders::{BytesEncoder, PreparedBytesRdo};
use crate::encode::encoder_config::EncoderConfig;
use crate::encode::encoder_types::{HuffmanStrategy, PixelLayout};
use crate::encode::patch_rdo::recon_bridge::ReconHandle;
use crate::encode::patch_rdo::zenpsy_input::{
    input_pref_from_bound_spec, map_metric_err, with_metric_frame_view,
};
use crate::encode::trellis::progressive_rdo::{
    TrellisLambdaMaps, map_luma_to_plane, run_trellis_rdo_with_maps,
};
use crate::error::{Error, Result};
use crate::foundation::alloc::{checked_size_2d, try_alloc_filled, try_alloc_vec};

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
    /// `iterations = 2`, `MapBlockPool::Rms`, `MapCenterMode::ActiveGeomMean`,
    /// `mult_bounds = [2/3, 1.5]` (verified `1.5×` OOD safety clamp preventing worst-case
    /// block-ratio spikes while preserving BD-rate gain), and `preserve_geom_mean = true`
    /// to avoid bitrate drift on sparse images.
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
            min_mult: 2.0 / 3.0,
            max_mult: 1.5,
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

        let stop_pulse = zenpsy_api::how_far::StopOnly::borrowed(&stop);
        let prep_opts = EvalOpts::new().with_pulse(&stop_pulse);
        let input_pref = metric.preferred_input_format();
        let mut prepared = with_metric_frame_view(rgb, width, height, input_pref, |ref_view| {
            zenpsy_api::prepare_reference(metric, ref_view, prep_opts)
                .map_err(|e| map_metric_err("zenpsy prepare failed", e))
        })?;

        let (prep, baseline_bytes, baseline_score, refined_score, iterations_run) =
            self.run_map_aq_state(rgb, width, height, &mut prepared, input_pref, &stop)?;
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

    /// Encode packed `RGB8` sRGB input reusing an already-prepared checked
    /// [`zenpsy_api::PreparedReference`].
    ///
    /// Fails fast if `prepared` was bound to different dimensions or an unsupported
    /// pixel layout.
    pub fn encode_rgb8_with_prepared<P>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        prepared: &mut PreparedReference<P>,
        stop: impl Stop,
    ) -> Result<MapAqResult>
    where
        P: WarmReference,
    {
        let input_pref = input_pref_from_bound_spec(&prepared.bound_frame_spec(), width, height)?;
        let (prep, baseline_bytes, baseline_score, refined_score, iterations_run) =
            self.run_map_aq_state(rgb, width, height, prepared, input_pref, &stop)?;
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
    /// [`crate::encode::patch_rdo::PatchRdo`] reusing both the prepared checked reference
    /// pyramid and the retained raw DCT state.
    pub fn encode_rgb8_with_prepared_and_patch_rdo<P>(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        prepared: &mut PreparedReference<P>,
        patch_rdo: crate::encode::patch_rdo::PatchRdoConfig,
        stop: impl Stop,
    ) -> Result<MapAqResult>
    where
        P: WarmReference + zenpsy_api::PreparePatchSession,
    {
        patch_rdo.validate()?;
        let pref = input_pref_from_bound_spec(&prepared.bound_frame_spec(), width, height)?;
        if !prepared.supports_patch_session() {
            return Err(Error::invalid_config(
                "zenpsy prepared reference does not support patch sessions".into(),
            ));
        }
        let (prep, baseline_bytes, baseline_score, _map_score, iterations_run) =
            self.run_map_aq_state(rgb, width, height, prepared, pref, &stop)?;
        let prdo_res = crate::encode::patch_rdo::refine_prepared_state(
            prep,
            self.base_config.quality.to_internal(),
            width,
            height,
            prepared,
            pref,
            patch_rdo,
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
        prepared: &mut PreparedReference<P>,
        input_pref: InputFormatPreference,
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

        let y_blocks = checked_size_2d(y_bw, y_bh)?;
        let cb_blocks = checked_size_2d(cb_bw, cb_bh)?;
        let cr_blocks = checked_size_2d(cr_bw, cr_bh)?;

        let mut maps = if self.config.keep_prior
            && let Some(existing) = prep.state.lambda_maps.take()
        {
            existing
        } else {
            TrellisLambdaMaps {
                y: try_alloc_filled(y_blocks, 1.0f32, "map_aq y lambda map")?,
                cb: if is_color {
                    try_alloc_filled(cb_blocks, 1.0f32, "map_aq cb lambda map")?
                } else {
                    Vec::new()
                },
                cr: if is_color {
                    try_alloc_filled(cr_blocks, 1.0f32, "map_aq cr lambda map")?
                } else {
                    Vec::new()
                },
            }
        };

        let stop_pulse = zenpsy_api::how_far::StopOnly::borrowed(stop);
        let map_opts = EvalOpts::new().with_native_map().with_pulse(&stop_pulse);
        let final_opts = EvalOpts::new().with_pulse(&stop_pulse);
        let block_p_np =
            compute_block_p_nonphoto_rgb8(rgb, width as usize, height as usize, y_bw, y_bh)?;
        let mut baseline_score = f64::NAN;
        let mut last_score = f64::NAN;
        let mut iterations_run = 0u8;

        for iter in 0..self.config.iterations {
            stop.check()?;
            let (_recon, cur_rgb) = ReconHandle::new_from_state(&prep)?;

            let mut block_errs = try_alloc_vec::<f64>(y_blocks, "map_aq block_errs")?;
            let pool = self.config.pool;
            let score = with_metric_frame_view(&cur_rgb, width, height, input_pref, |cand_view| {
                let mut iter_score = None;
                prepared
                    .with_evaluation(cand_view, map_opts, &mut |eval| {
                        iter_score = eval.rdo_score().and_then(|s| match s.spec.direction() {
                            Direction::Lower => Some(-s.value),
                            Direction::Higher => Some(s.value),
                            _ => None,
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
                    .map_err(|e| map_metric_err("map_aq evaluate failed", e))?;
                iter_score.ok_or_else(|| {
                    Error::invalid_config("zenpsy metric emitted no usable RDO score".into())
                })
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
            apply_scale_invariant_update(
                luma_target,
                &block_errs,
                Some(&block_p_np),
                &self.config,
                step_strength,
            );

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
            let final_score =
                with_metric_frame_view(&final_rgb, width, height, input_pref, |cand_view| {
                    let mut final_score = None;
                    prepared
                        .with_evaluation(cand_view, final_opts, &mut |eval| {
                            final_score = eval.rdo_score().and_then(|s| match s.spec.direction() {
                                Direction::Lower => Some(-s.value),
                                Direction::Higher => Some(s.value),
                                _ => None,
                            });
                            Ok(())
                        })
                        .map_err(|e| map_metric_err("map_aq final evaluate failed", e))?;
                    Ok(final_score)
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
    // Normalize spatial error maps onto a common degree-1 amplitude scale before pooling:
    // - `PerceptualDistance` / `Unspecified`: already degree-1 amplitude (`d ∝ amp`).
    // - `LinearEnergy`: quadratic distortion energy (`d ∝ amp²`), normalized via `sqrt(d)` so
    //   `Mean`/`Rms`/`P4` and log-domain updates are dimensionally identical across scale kinds.
    // - `Psychophysical` or unrecognized scales: fail closed instead of silently mis-steering on
    //   a concave/saturating curve.
    let sqrt_energy = match map.spec.scale() {
        ScoreScale::PerceptualDistance | ScoreScale::Unspecified => false,
        ScoreScale::LinearEnergy => true,
        ScoreScale::Psychophysical => {
            return zenpsy_api::fail(
                MetricError::new(MetricErrorKind::InvalidConfig).with_message(
                    "map_aq requires a PerceptualDistance or LinearEnergy spatial map, not Psychophysical",
                ),
            );
        }
        _ => {
            return zenpsy_api::fail(
                MetricError::new(MetricErrorKind::InvalidConfig)
                    .with_message("map_aq encountered unsupported spatial map ScoreScale"),
            );
        }
    };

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
                let raw = d.max(0.0);
                let v = if sqrt_energy { raw.sqrt() } else { raw };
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

/// Continuous non-photo damping factor applied per 8×8 luma block
/// (`eff_step = step_strength * (1.0 - NONPHOTO_AQ_DAMP * p_nonphoto)`).
///
/// Flat/sharp-step UI and graphic blocks have far lower spatial masking than natural
/// photographic textures, so damping AQ swings smoothly on non-photo tiles prevents
/// ringing/blocking regressions on screens and hybrid photo+UI images without hard
/// per-frame mode cliffs.
const NONPHOTO_AQ_DAMP: f64 = 0.60;

/// Fast, deterministic, per-16×16-tile continuous non-photo probability in `[0.0, 1.0]`,
/// upsampled onto the 8×8 luma block grid (`y_bw × y_bh`).
///
/// Combines three local cues with a smooth 3×3 separable tile filter:
/// - exact adjacent RGB flat-run fraction,
/// - small luma gradient (`|ΔY| ∈ [1, 3]`) sensor-noise veto, and
/// - sharp step-edge dominance (`|ΔY| >= 16`) plus quantized 5-5-5 RGB palette sparsity.
fn compute_block_p_nonphoto_rgb8(
    rgb: &[u8],
    w: usize,
    h: usize,
    y_bw: usize,
    y_bh: usize,
) -> Result<Vec<f64>> {
    let tw = w.div_ceil(16);
    let th = h.div_ceil(16);
    let tile_p = compute_p_nonphoto_16x16_rgb8(rgb, w, h, tw, th)?;
    let n_blocks = checked_size_2d(y_bw, y_bh)?;
    let mut bp = try_alloc_vec::<f64>(n_blocks, "map_aq block_p_nonphoto")?;
    if tw == 0 || th == 0 {
        return Ok(bp);
    }
    for by in 0..y_bh {
        let ty = (by / 2).min(th - 1);
        for bx in 0..y_bw {
            let tx = (bx / 2).min(tw - 1);
            bp[by * y_bw + bx] = tile_p[ty * tw + tx];
        }
    }
    Ok(bp)
}

fn compute_p_nonphoto_16x16_rgb8(
    rgb: &[u8],
    w: usize,
    h: usize,
    tw: usize,
    th: usize,
) -> Result<Vec<f64>> {
    fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    let n = checked_size_2d(tw, th)?;
    let mut p_raw = try_alloc_vec::<f64>(n, "map_aq tile p_nonphoto raw")?;
    if w == 0 || h == 0 || n == 0 {
        return Ok(p_raw);
    }
    // Heap-allocated 32,768-bit (4 KiB) palette occupancy table + touched-word list
    // keeps stack usage minimal while clearing in O(unique colors per tile).
    let mut bitset = try_alloc_vec::<u64>(512, "map_aq tile palette bitset")?;
    let mut touched = try_alloc_vec::<u16>(256, "map_aq tile palette touched")?;
    for ty in 0..th {
        let y0 = ty * 16;
        if y0 >= h {
            continue;
        }
        let bh = (y0 + 16).min(h) - y0;
        for tx in 0..tw {
            let x0 = tx * 16;
            if x0 >= w {
                continue;
            }
            let bw = (x0 + 16).min(w) - x0;
            let mut exact_eq = 0u32;
            let mut pair_cnt = 0u32;
            let mut small_g = 0u32;
            let mut sharp_g = 0u32;
            let mut n_touched = 0usize;
            let mut uniq = 0u32;
            for r in 0..bh {
                let row_off = (y0 + r) * w * 3;
                for c in 0..bw {
                    let o = row_off + (x0 + c) * 3;
                    let rv = rgb[o];
                    let gv = rgb[o + 1];
                    let bv = rgb[o + 2];
                    let yv = (77 * i32::from(rv) + 150 * i32::from(gv) + 29 * i32::from(bv)) >> 8;
                    let code = ((usize::from(rv) >> 3) << 10)
                        | ((usize::from(gv) >> 3) << 5)
                        | (usize::from(bv) >> 3);
                    let wi = code >> 6;
                    let bit = 1u64 << (code & 63);
                    if (bitset[wi] & bit) == 0 {
                        if bitset[wi] == 0 {
                            touched[n_touched] = wi as u16;
                            n_touched += 1;
                        }
                        bitset[wi] |= bit;
                        uniq += 1;
                    }
                    if c + 1 < bw {
                        let o2 = o + 3;
                        let r2 = rgb[o2];
                        let g2 = rgb[o2 + 1];
                        let b2 = rgb[o2 + 2];
                        if rv == r2 && gv == g2 && bv == b2 {
                            exact_eq += 1;
                        }
                        let y2 =
                            (77 * i32::from(r2) + 150 * i32::from(g2) + 29 * i32::from(b2)) >> 8;
                        let dy = (yv - y2).abs();
                        if (1..=3).contains(&dy) {
                            small_g += 1;
                        } else if dy >= 16 {
                            sharp_g += 1;
                        }
                        pair_cnt += 1;
                    }
                    if r + 1 < bh {
                        let o2 = o + w * 3;
                        let r2 = rgb[o2];
                        let g2 = rgb[o2 + 1];
                        let b2 = rgb[o2 + 2];
                        if rv == r2 && gv == g2 && bv == b2 {
                            exact_eq += 1;
                        }
                        let y2 =
                            (77 * i32::from(r2) + 150 * i32::from(g2) + 29 * i32::from(b2)) >> 8;
                        let dy = (yv - y2).abs();
                        if (1..=3).contains(&dy) {
                            small_g += 1;
                        } else if dy >= 16 {
                            sharp_g += 1;
                        }
                        pair_cnt += 1;
                    }
                }
            }
            for &wi in &touched[..n_touched] {
                bitset[usize::from(wi)] = 0;
            }
            let denom = f64::from(pair_cnt.max(1));
            let flat_run = f64::from(exact_eq) / denom;
            let small_grad = f64::from(small_g) / denom;
            let sharp_grad = f64::from(sharp_g) / denom;
            let step_ratio = sharp_grad / (sharp_grad + 2.0 * small_grad + 0.02);

            let no_sensor_noise = 1.0 - smoothstep(0.08, 0.28, small_grad);
            let s_flat = smoothstep(0.28, 0.65, flat_run) * no_sensor_noise;
            let s_step = smoothstep(0.15, 0.45, flat_run)
                * smoothstep(0.012, 0.07, sharp_grad)
                * smoothstep(0.20, 0.65, step_ratio);
            let s_pal = smoothstep(14.0, 4.0, f64::from(uniq))
                * no_sensor_noise
                * smoothstep(0.15, 0.45, flat_run);
            p_raw[ty * tw + tx] = 1.0 - (1.0 - s_flat) * (1.0 - s_step) * (1.0 - 0.75 * s_pal);
        }
    }

    // Separable 3×3 tile smoothing [0.15, 0.70, 0.15] removes hard tile boundaries
    // across photo/UI transitions inside hybrid images.
    let mut tmp = try_alloc_vec::<f64>(n, "map_aq tile p_nonphoto tmp")?;
    for ty in 0..th {
        for tx in 0..tw {
            let xl = tx.saturating_sub(1);
            let xr = (tx + 1).min(tw - 1);
            tmp[ty * tw + tx] = 0.15 * p_raw[ty * tw + xl]
                + 0.70 * p_raw[ty * tw + tx]
                + 0.15 * p_raw[ty * tw + xr];
        }
    }
    let mut out = try_alloc_vec::<f64>(n, "map_aq tile p_nonphoto out")?;
    for ty in 0..th {
        let yt = ty.saturating_sub(1);
        let yb = (ty + 1).min(th - 1);
        for tx in 0..tw {
            out[ty * tw + tx] =
                0.15 * tmp[yt * tw + tx] + 0.70 * tmp[ty * tw + tx] + 0.15 * tmp[yb * tw + tx];
        }
    }
    Ok(out)
}

fn apply_scale_invariant_update(
    lambda_map: &mut [f32],
    errs: &[f64],
    block_p_np: Option<&[f64]>,
    cfg: &MapAqConfig,
    step_strength: f64,
) {
    let n = lambda_map.len().min(errs.len());
    if n == 0 || step_strength == 0.0 {
        return;
    }
    let floor = cfg.error_floor;

    if cfg.center == MapCenterMode::ActiveGeomMean {
        let mut sum_pos = 0.0f64;
        let mut cnt_pos = 0usize;
        for &e in &errs[..n] {
            if e.is_finite() && e > 0.0 {
                sum_pos += e;
                cnt_pos += 1;
            }
        }
        if cnt_pos == 0 {
            return;
        }
        let mean_e = sum_pos / (cnt_pos as f64);
        if !(mean_e > 1e-12 && mean_e.is_finite()) {
            return;
        }
        let mut sum_log = 0.0f64;
        let mut prior_log = 0.0f64;
        let mut n_act = 0usize;
        for i in 0..n {
            let en = errs[i] / mean_e;
            if en > 1e-4 {
                sum_log += (en + floor).ln();
                prior_log += f64::from(lambda_map[i].max(1e-6)).ln();
                n_act += 1;
            }
        }
        if n_act == 0 {
            return;
        }
        let ref_log = sum_log / (n_act as f64);
        let prior_log_mean = prior_log / (n_act as f64);

        let mut new_log = 0.0f64;
        for i in 0..n {
            let en = errs[i] / mean_e;
            if en <= 1e-4 || !en.is_finite() {
                continue;
            }
            let p_np = block_p_np
                .and_then(|v| v.get(i).copied())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            let eff_step = step_strength * (1.0 - NONPHOTO_AQ_DAMP * p_np);
            let delta = ((en + floor).ln() - ref_log).clamp(-cfg.max_log_down, cfg.max_log_up);
            let next = (f64::from(lambda_map[i]) * (eff_step * delta).exp() * cfg.lambda_bias)
                .clamp(f64::from(cfg.min_mult), f64::from(cfg.max_mult));
            lambda_map[i] = next as f32;
            new_log += next.max(1e-6).ln();
        }
        if cfg.preserve_geom_mean {
            let scale = (prior_log_mean - new_log / (n_act as f64)).exp();
            for i in 0..n {
                let en = errs[i] / mean_e;
                if en <= 1e-4 || !en.is_finite() {
                    continue;
                }
                lambda_map[i] = (f64::from(lambda_map[i]) * scale)
                    .clamp(f64::from(cfg.min_mult), f64::from(cfg.max_mult))
                    as f32;
            }
        }
        return;
    }

    let sum_e: f64 = errs[..n].iter().copied().sum();
    let mean_e = sum_e / (n as f64);
    if !(mean_e > 1e-12 && mean_e.is_finite()) {
        return;
    }
    let ref_log = match cfg.center {
        MapCenterMode::ActiveGeomMean => unreachable!(),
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
        let p_np = block_p_np
            .and_then(|v| v.get(i).copied())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let eff_step = step_strength * (1.0 - NONPHOTO_AQ_DAMP * p_np);
        let delta = ((en + floor).ln() - ref_log).clamp(-cfg.max_log_down, cfg.max_log_up);
        let next = (f64::from(lambda_map[i]) * (eff_step * delta).exp() * cfg.lambda_bias)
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
    use alloc::vec;
    use enough::Unstoppable;
    use zenpixels::{PixelView, formats::RGB8_SRGB};
    use zenpsy_api::FrameView;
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
        let mut p1 = zenpsy_api::prepare_reference(
            &MockMetric {
                fault: Fault::None,
                scale: 1.0,
            },
            &ref_view,
            EvalOpts::new(),
        )
        .unwrap();
        let p10 = zenpsy_api::prepare_reference(
            &MockMetric {
                fault: Fault::None,
                scale: 10.0,
            },
            &ref_view,
            EvalOpts::new(),
        )
        .unwrap();

        let mut enc = EncoderConfig::ycbcr(72.0, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::HybridMaxCompression)
            .encode_from_bytes(w, h, PixelLayout::Rgb8Srgb)
            .unwrap();
        enc.enable_raw_dct_retention().unwrap();
        enc.push_packed(&rgb, Unstoppable).unwrap();
        let prep = enc.finalize_for_patch_rdo(Unstoppable).unwrap();
        let l1 = crate::encode::patch_rdo::calibrate_lambda_from_state(
            &prep,
            w,
            h,
            &p1,
            InputFormatPreference::SrgbU8Packed,
            &Unstoppable,
        )
        .unwrap()
        .expect("textured image should calibrate lambda");
        let l10 = crate::encode::patch_rdo::calibrate_lambda_from_state(
            &prep,
            w,
            h,
            &p10,
            InputFormatPreference::SrgbU8Packed,
            &Unstoppable,
        )
        .unwrap()
        .expect("textured image should calibrate 10x lambda");
        assert!(
            (l10 / l1 - 10.0).abs() < 0.25,
            "expected 10× auto_lambda scaling, got {l1} vs {l10}"
        );

        // Flat solid image has zero perturbation delta -> returns Ok(None) (no
        // mismatched-units 0-100 fallback constant injected for non-0-100 metrics).
        let flat = vec![128u8; (w * h * 3) as usize];
        let flat_view =
            FrameView::Packed(PixelView::new(&flat, w, h, w as usize * 3, &RGB8_SRGB).unwrap());
        let pf = zenpsy_api::prepare_reference(
            &MockMetric {
                fault: Fault::None,
                scale: 1.0,
            },
            &flat_view,
            EvalOpts::new(),
        )
        .unwrap();
        let mut fenc = EncoderConfig::ycbcr(72.0, ChromaSubsampling::Quarter)
            .optimization(OptimizationPreset::HybridMaxCompression)
            .encode_from_bytes(w, h, PixelLayout::Rgb8Srgb)
            .unwrap();
        fenc.enable_raw_dct_retention().unwrap();
        fenc.push_packed(&flat, Unstoppable).unwrap();
        let fprep = fenc.finalize_for_patch_rdo(Unstoppable).unwrap();
        let lf = crate::encode::patch_rdo::calibrate_lambda_from_state(
            &fprep,
            w,
            h,
            &pf,
            InputFormatPreference::SrgbU8Packed,
            &Unstoppable,
        )
        .unwrap();
        assert!(
            lf.is_none(),
            "flat image should report None slope, got {lf:?}"
        );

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
        apply_scale_invariant_update(
            &mut no_map_target,
            &[0.0; 4],
            None,
            &MapAqConfig::default(),
            0.5,
        );
        assert_eq!(no_map_target, vec![1.0; 4]);
        apply_scale_invariant_update(
            &mut no_map_target,
            &[1.0; 4],
            None,
            &MapAqConfig::default(),
            0.0,
        );
        assert_eq!(no_map_target, vec![1.0; 4]);
    }

    #[test]
    fn map_aq_active_centering_and_nonphoto_damping() {
        // Sparse screen-like error map: 6 flat zero-error blocks + 2 active blocks.
        // Inactive flat blocks must stay untouched at prior 1.0, and the active geometric
        // mean must stay centered at 1.0 without inflating active lambdas.
        let mut lams = vec![1.0f32; 8];
        let errs = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 2.0];
        let p_photo = [0.0f64; 8];
        apply_scale_invariant_update(
            &mut lams,
            &errs,
            Some(&p_photo),
            &MapAqConfig::default(),
            0.8,
        );
        for &v in &lams[..6] {
            assert_eq!(v, 1.0, "inactive flat block must remain untouched");
        }
        let act_geom = (f64::from(lams[6]) * f64::from(lams[7])).sqrt();
        assert!(
            (act_geom - 1.0).abs() < 1e-4,
            "active geometric mean must remain centered at 1.0, got {act_geom}"
        );
        assert!(lams[7] > 1.0 && lams[6] < 1.0);

        // Non-photo damping reduces log-domain swing smoothly on synthetic tiles.
        let mut lams_np = vec![1.0f32; 8];
        let p_ui = [1.0f64; 8];
        apply_scale_invariant_update(
            &mut lams_np,
            &errs,
            Some(&p_ui),
            &MapAqConfig::default(),
            0.8,
        );
        assert!(
            lams_np[7] < lams[7] && lams_np[6] > lams[6],
            "non-photo damping must narrow lambda swing: photo=({},{}) vs ui=({},{})",
            lams[6],
            lams[7],
            lams_np[6],
            lams_np[7]
        );

        // Continuous p_nonphoto classifier separates noisy photo-like half from
        // flat/sharp-step UI half inside a 64x32 hybrid frame.
        let (w, h) = (64usize, 32usize);
        let mut hybrid = vec![240u8; w * h * 3];
        let mut rng = 0x1234_5678u32;
        for y in 0..h {
            for x in 0..w / 2 {
                rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let n = ((rng >> 24) & 3) as u8;
                let o = (y * w + x) * 3;
                hybrid[o] = (60 + (x * 3) as u8).saturating_add(n);
                hybrid[o + 1] = (80 + (y * 3) as u8).saturating_add(n ^ 1);
                hybrid[o + 2] = (100 + ((x + y) * 2) as u8).saturating_add(n ^ 2);
            }
            // Crisp dark UI rule/text strokes on solid light background in right half.
            if y % 8 == 4 {
                for x in (w / 2 + 4)..(w - 4) {
                    let o = (y * w + x) * 3;
                    hybrid[o] = 20;
                    hybrid[o + 1] = 20;
                    hybrid[o + 2] = 20;
                }
            }
        }
        let tiles = compute_p_nonphoto_16x16_rgb8(&hybrid, w, h, w / 16, h / 16).unwrap();
        let photo_col_mean = (tiles[0] + tiles[4]) * 0.5;
        let ui_col_mean = (tiles[3] + tiles[7]) * 0.5;
        assert!(
            photo_col_mean < 0.25 && ui_col_mean > 0.75,
            "expected clean hybrid tile separation, got photo={photo_col_mean:.3} ui={ui_col_mean:.3}"
        );
    }

    #[test]
    fn map_aq_score_scale_parity_and_fail_closed_psychophysical() {
        let (w, h) = (16u32, 16u32);
        let (bw, bh) = (2usize, 2usize);
        let mut amp_vals = vec![0.0f32; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                amp_vals[y * (w as usize) + x] = 0.25 + ((x * 3 + y * 5) % 17) as f32 * 0.15;
            }
        }
        let energy_vals: Vec<f32> = amp_vals.iter().map(|&a| a * a).collect();

        let pd_spec = ScoreSpec::new("pd.map", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(ScoreScale::PerceptualDistance);
        let en_spec = ScoreSpec::new("en.map", Direction::Lower)
            .with_perfect(0.0)
            .with_scale(ScoreScale::LinearEnergy);
        let psy_spec = ScoreSpec::new("psy.map", Direction::Higher)
            .with_perfect(100.0)
            .with_scale(ScoreScale::Psychophysical);

        let pd_map = MapView::from_f32(&pd_spec, &amp_vals, w, h).unwrap();
        let en_map = MapView::from_f32(&en_spec, &energy_vals, w, h).unwrap();
        let psy_map = MapView::from_f32(&psy_spec, &amp_vals, w, h).unwrap();

        for pool in [MapBlockPool::Mean, MapBlockPool::Rms, MapBlockPool::P4] {
            let mut out_pd = vec![0.0f64; bw * bh];
            let mut out_en = vec![0.0f64; bw * bh];
            pool_map_to_luma_blocks(&pd_map, w, h, bw, bh, pool, &mut out_pd).unwrap();
            pool_map_to_luma_blocks(&en_map, w, h, bw, bh, pool, &mut out_en).unwrap();
            for i in 0..out_pd.len() {
                assert!(
                    (out_pd[i] - out_en[i]).abs() < 1e-5,
                    "LinearEnergy sqrt normalization must match PerceptualDistance for {pool:?} block {i}: pd={} vs en={}",
                    out_pd[i],
                    out_en[i]
                );
            }
        }

        // Psychophysical maps must fail closed instead of silently steering on a concave curve.
        let mut out_psy = vec![0.0f64; bw * bh];
        let err = pool_map_to_luma_blocks(&psy_map, w, h, bw, bh, MapBlockPool::Rms, &mut out_psy)
            .expect_err("Psychophysical map must fail closed");
        assert_eq!(err.error().kind(), MetricErrorKind::InvalidConfig);
    }

    #[test]
    fn map_aq_default_clamps_within_1p5x_bounds() {
        let cfg = MapAqConfig::default();
        assert!((cfg.min_mult - (2.0 / 3.0)).abs() < 1e-6);
        assert!((cfg.max_mult - 1.5).abs() < 1e-6);

        // Extreme 1000:1 distortion ratio must stay strictly clamped inside [2/3, 1.5].
        let mut lams = vec![1.0f32; 4];
        let errs = [0.001, 0.001, 1.0, 100.0];
        apply_scale_invariant_update(&mut lams, &errs, None, &cfg, 2.5);
        for &v in &lams {
            assert!(
                v >= cfg.min_mult - 1e-6 && v <= cfg.max_mult + 1e-6,
                "default MapAqConfig multiplier {v} escaped [2/3, 1.5]"
            );
        }
    }
}
