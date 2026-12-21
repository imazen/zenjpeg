//! Candidate evaluation and safeguarded secant quality searches for [`AutoPick`].

use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use enough::Stop;

use crate::decode::DecodeConfig;
use crate::encode::encoder_types::{ColorMode, PixelLayout, Quality};
use crate::error::{Error, Result};
use crate::target_quality::SecantBracket;
use crate::types::PixelFormat;

use super::{AutoPick, CandidateOutcome, PickObjective, PreparedScorer, default_rd_lambda};

pub(super) struct CandidateEval {
    pub(super) jpeg: Vec<u8>,
    pub(super) outcome: CandidateOutcome,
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

        // Two-stage cross-mode warm-start for search objectives (`TargetScore` / `MaxBytes`):
        // evaluate candidate 0 first (using full internal threading) to establish an empirical
        // image-calibrated quality seed AND (for `TargetScore`) an immediate global byte ceiling
        // before probing the remaining candidates.
        let use_two_stage = !matches!(self.objective, PickObjective::RateDistortion { .. })
            && self.candidates.modes.len() > 1;

        if use_two_stage {
            let first = self.evaluate_candidate(
                self.candidates.modes[0],
                rgb,
                width,
                height,
                prepared,
                stop,
                false,
                &best_feasible_bytes,
                None,
            )?;
            let anchor_q = Some(first.outcome.quality);
            let rest = &self.candidates.modes[1..];
            let eval_rest = |&mode: &ColorMode| -> Result<CandidateEval> {
                self.evaluate_candidate(
                    mode,
                    rgb,
                    width,
                    height,
                    prepared,
                    stop,
                    run_parallel && rest.len() > 1,
                    &best_feasible_bytes,
                    anchor_q,
                )
            };

            #[cfg(feature = "parallel")]
            let mut rest_evals = if run_parallel && rest.len() > 1 {
                use rayon::prelude::*;
                rest.par_iter().map(eval_rest).collect::<Result<Vec<_>>>()?
            } else {
                rest.iter().map(eval_rest).collect::<Result<Vec<_>>>()?
            };
            #[cfg(not(feature = "parallel"))]
            let mut rest_evals = rest.iter().map(eval_rest).collect::<Result<Vec<_>>>()?;

            let mut out = Vec::with_capacity(self.candidates.modes.len());
            out.push(first);
            out.append(&mut rest_evals);
            return Ok(out);
        }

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
                None,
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
        warm_start_q: Option<f32>,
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
                warm_start_q,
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
                warm_start_q,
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
        warm_start_q: Option<f32>,
    ) -> Result<CandidateEval> {
        let q_min = self.min_quality;
        let q_max = self.max_quality;
        // Start from cross-mode warm-start anchor when available; otherwise use calibrated
        // ApproxSsim2 for 0-100 perceptual scales or the base config quality for custom scales.
        let mut q = warm_start_q
            .unwrap_or_else(|| {
                if (40.0..=99.0).contains(&min_score) {
                    Quality::ApproxSsim2(min_score as f32).to_internal()
                } else {
                    self.base_config.quality.to_internal()
                }
            })
            .clamp(q_min, q_max);

        let mut bracket = SecantBracket::new(q_min, q_max, 0.5, 0.15);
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
                bracket.record_hi(q, score);
                if score - min_score <= tolerance {
                    break;
                }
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
                bracket.record_lo(q, score);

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
            let is_penultimate = iter + 2 == max_iters;
            let Some(next_q) = bracket.next_q(
                min_score,
                q,
                is_penultimate && bracket.hi().is_none(),
                4.0,
                2.0,
                false,
                |lq, _| lq + ((q_max - lq) * 0.55).max(8.0),
                |hq, hs| {
                    let step =
                        (((hs - min_score) * 1.8) as f32).clamp(5.0, ((hq - q_min) * 0.6).max(5.0));
                    hq - step
                },
            ) else {
                break;
            };
            q = next_q;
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
        warm_start_q: Option<f32>,
    ) -> Result<CandidateEval> {
        let q_min = self.min_quality;
        let q_max = self.max_quality;
        let mut q = warm_start_q
            .unwrap_or_else(|| self.base_config.quality.to_internal())
            .clamp(q_min, q_max);

        let mut bracket = SecantBracket::new(q_min, q_max, 0.5, 0.15);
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
            let bytes_ln = (bytes.max(1) as f64).ln();

            if bytes <= max_bytes {
                // `SecantBracket` always probes strictly above the previous `lo` bound, so
                // every feasible probe strictly improves (or matches) the highest feasible `q`.
                best_feasible = Some((q, jpeg));
                bracket.record_lo(q, bytes_ln);
                if (max_bytes - bytes) * 100 <= max_bytes {
                    break;
                }
            } else {
                let replace = smallest
                    .as_ref()
                    .is_none_or(|(_, small_j)| bytes < small_j.len());
                if replace {
                    smallest = Some((q, jpeg));
                }
                bracket.record_hi(q, bytes_ln);
            }

            if iter + 1 >= max_iters {
                break;
            }
            let is_penultimate = iter + 2 == max_iters;
            let Some(next_q) = bracket.next_q(
                target_ln,
                q,
                is_penultimate,
                4.0,
                4.0,
                false,
                |lq, lb_ln| {
                    let ratio = (target_ln - lb_ln).max(0.0);
                    let step = (ratio * 18.0).max(6.0).min(f64::from(q_max - lq)) as f32;
                    lq + step
                },
                |hq, hb_ln| {
                    let ratio = (hb_ln - target_ln).max(0.0);
                    let step = (ratio * 22.0).max(8.0).min(f64::from(hq - q_min)) as f32;
                    hq - step
                },
            ) else {
                break;
            };
            q = next_q;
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

    pub(super) fn decode_and_score<P: PreparedScorer, T: Stop>(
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
