//! Candidate evaluation and safeguarded secant quality searches for [`AutoPick`].

use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use enough::Stop;

use crate::decode::DecodeConfig;
use crate::encode::encoder_types::{ColorMode, PixelLayout, Quality};
use crate::error::{Error, Result};
use crate::types::PixelFormat;

use super::{AutoPick, CandidateOutcome, PickObjective, PreparedScorer, default_rd_lambda};

pub(super) struct CandidateEval {
    pub(super) jpeg: Vec<u8>,
    pub(super) outcome: CandidateOutcome,
}

/// Safeguarded secant interpolation between two bracket endpoints `(lq, lv)` and `(hq, hv)`.
fn bracketed_secant(lq: f32, lv: f64, hq: f32, hv: f64, target: f64) -> f32 {
    let denom = (hv - lv).max(1e-6);
    let t = ((target - lv) / denom).clamp(0.15, 0.85) as f32;
    lq + t * (hq - lq)
}

/// Choose the next quality probe for `TargetScore`, or `None` when converged.
#[allow(clippy::too_many_arguments)]
fn next_target_score_q(
    lo: Option<(f32, f64)>,
    hi: Option<(f32, f64)>,
    prev_infeasible: Option<(f32, f64)>,
    prev_feasible: Option<(f32, f64)>,
    min_score: f64,
    tolerance: f64,
    q_min: f32,
    q_max: f32,
    is_penultimate_iter: bool,
) -> Option<f32> {
    if let (Some((lq, ls)), Some((hq, hs))) = (lo, hi) {
        if hs - min_score <= tolerance || (hq - lq) <= 0.5 {
            return None;
        }
        return Some(bracketed_secant(lq, ls, hq, hs, min_score));
    }
    if let Some((lq, ls)) = lo {
        if (q_max - lq) < 0.25 {
            return None;
        }
        let next = if is_penultimate_iter {
            // Last remaining probe: check q_max directly to establish feasibility.
            q_max
        } else if let Some((pq, ps)) = prev_infeasible
            && (ls - ps) > 1e-4
        {
            let slope = (ls - ps) / f64::from(lq - pq);
            let est = f64::from(lq) + (min_score - ls) / slope;
            (est as f32).clamp((lq + 4.0).min(q_max), q_max)
        } else {
            (lq + ((q_max - lq) * 0.55).max(8.0)).min(q_max)
        };
        return Some(next);
    }
    let (hq, hs) = hi.expect("at least one bound set");
    if hs - min_score <= tolerance || (hq - q_min) < 0.25 {
        return None;
    }
    let next = if let Some((pq, ps)) = prev_feasible
        && (ps - hs) > 1e-4
    {
        let slope = (ps - hs) / f64::from(pq - hq);
        let est = f64::from(hq) - (hs - min_score) / slope;
        (est as f32).clamp(q_min, (hq - 2.0).max(q_min))
    } else {
        let step = (((hs - min_score) * 1.8) as f32).clamp(5.0, ((hq - q_min) * 0.6).max(5.0));
        (hq - step).max(q_min)
    };
    Some(next)
}

/// Choose the next quality probe for `MaxBytes`, or `None` when converged.
#[allow(clippy::too_many_arguments)]
fn next_max_bytes_q(
    lo: Option<(f32, usize)>,
    hi: Option<(f32, usize)>,
    max_bytes: usize,
    target_ln: f64,
    q_min: f32,
    q_max: f32,
    is_penultimate_iter: bool,
) -> Option<f32> {
    if let (Some((lq, lb)), Some((hq, hb))) = (lo, hi) {
        if (max_bytes - lb) * 100 <= max_bytes || (hq - lq) <= 0.5 {
            return None;
        }
        return Some(bracketed_secant(
            lq,
            (lb.max(1) as f64).ln(),
            hq,
            (hb.max(1) as f64).ln(),
            target_ln,
        ));
    }
    if let Some((lq, lb)) = lo {
        if (q_max - lq) < 0.25 || (max_bytes - lb) * 100 <= max_bytes {
            return None;
        }
        let next = if is_penultimate_iter {
            q_max
        } else {
            let ratio = (max_bytes as f64 / lb.max(1) as f64).ln();
            let step = (ratio * 18.0).max(6.0).min(f64::from(q_max - lq)) as f32;
            (lq + step).min(q_max)
        };
        return Some(next);
    }
    let (hq, hb) = hi.expect("at least one bound set");
    if (hq - q_min) < 0.25 {
        return None;
    }
    let next = if is_penultimate_iter {
        q_min
    } else {
        let ratio = (hb as f64 / max_bytes.max(1) as f64).ln();
        let step = (ratio * 22.0).max(8.0).min(f64::from(hq - q_min)) as f32;
        (hq - step).max(q_min)
    };
    Some(next)
}

impl AutoPick {
    pub(super) fn evaluate_all<P: PreparedScorer, T: Stop>(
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
                let replace = best_feasible.as_ref().is_none_or(|(_, best_j, best_s)| {
                    bytes
                        .cmp(&best_j.len())
                        .then(best_s.total_cmp(&score))
                        .is_lt()
                });
                if replace {
                    best_feasible = Some((q, jpeg, score));
                }
                prev_feasible = hi;
                hi = Some((q, score));
            } else {
                let replace = best_any.as_ref().is_none_or(|(_, best_j, best_s)| {
                    score
                        .total_cmp(best_s)
                        .then(best_j.len().cmp(&bytes))
                        .is_gt()
                });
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
            let Some(next_q) = next_target_score_q(
                lo,
                hi,
                prev_infeasible,
                prev_feasible,
                min_score,
                tolerance,
                q_min,
                q_max,
                iter + 2 == max_iters,
            ) else {
                break;
            };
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
                // Feasible probes advance strictly upward in `q`, so the latest feasible probe
                // is always the highest-quality feasible bitstream found so far.
                best_feasible = Some((q, jpeg));
                lo = Some((q, bytes));
            } else {
                let replace = smallest
                    .as_ref()
                    .is_none_or(|(_, small_j)| bytes < small_j.len());
                if replace {
                    smallest = Some((q, jpeg));
                }
                hi = Some((q, bytes));
            }

            if iter + 1 >= max_iters {
                break;
            }
            let Some(next_q) = next_max_bytes_q(
                lo,
                hi,
                max_bytes,
                target_ln,
                q_min,
                q_max,
                iter + 2 == max_iters,
            ) else {
                break;
            };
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
        if (decoded.width(), decoded.height()) != (width, height) {
            return Err(Error::internal(
                "auto_pick decoded dimensions do not match input dimensions",
            ));
        }
        let fmt = decoded.format();
        let pixels = decoded.into_pixels_u8().ok_or_else(|| {
            Error::invalid_config("auto_pick decoder must produce 8-bit integer pixels".into())
        })?;
        let rgb = match fmt {
            PixelFormat::Rgb => pixels,
            PixelFormat::Gray => {
                let mut out = Vec::with_capacity(pixels.len() * 3);
                for g in pixels {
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
}
