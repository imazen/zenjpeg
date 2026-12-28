//! Pluggable quality scorers for [`super::AutoPick`].

use std::sync::{Mutex, PoisonError};

use enough::Stop;
use zenpsy_api::{
    Direction, EvalOpts, InputFormatPreference, PrepareReference, PreparedReference, WarmReference,
};

use crate::encode::patch_rdo::zenpsy_input::{map_metric_err, with_metric_frame_view};
use crate::error::{Error, Result};
use crate::foundation::alloc::checked_size_2d;

/// Prepared per-image reference state for scoring decoded candidates.
///
/// Must be `Send + Sync` so multiple candidates can be scored concurrently when
/// the `parallel` feature is enabled.
pub trait PreparedScorer: Send + Sync {
    /// Score a decoded packed `RGB8` sRGB image (`width * height * 3` bytes) against
    /// the prepared reference. Higher scores must indicate better visual quality.
    fn score(&self, decoded_rgb: &[u8]) -> Result<f64>;
}

/// Pluggable perceptual quality scorer for [`super::AutoPick`].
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

/// Pluggable [`QualityScorer`] adapter for any [`zenpsy_api::PrepareReference`] metric
/// (`zensim`, `fast-ssim2`, `butteraugli`, or custom perceptual metrics).
///
/// Precomputes the reference representation once via [`PrepareReference::warm_reference`]
/// and reuses it across every candidate and quality probe via zero-allocation
/// [`WarmReference::with_evaluation`].
///
/// Metrics with [`Direction::Lower`] (such as Butteraugli or DSSIM) are automatically
/// negated so higher scores always represent better visual fidelity.
#[derive(Debug)]
pub struct ZenpsyScorer<'a, M> {
    metric: &'a M,
}

impl<M> Clone for ZenpsyScorer<'_, M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<M> Copy for ZenpsyScorer<'_, M> {}

impl<'a, M> ZenpsyScorer<'a, M> {
    /// Wrap a reference to a [`zenpsy_api::PrepareReference`] metric.
    #[must_use]
    pub const fn new(metric: &'a M) -> Self {
        Self { metric }
    }
}

/// Prepared reference handle for [`ZenpsyScorer`].
pub struct PreparedZenpsyScorer<P> {
    prepared: Mutex<PreparedReference<P>>,
    width: u32,
    height: u32,
    input_pref: InputFormatPreference,
}

impl<P> PreparedZenpsyScorer<P> {
    /// Wrap an already-prepared checked `zenpsy_api` reference for full-frame scoring.
    pub(crate) fn from_parts(
        prepared: PreparedReference<P>,
        width: u32,
        height: u32,
        input_pref: InputFormatPreference,
    ) -> Result<Self> {
        let _ = checked_size_2d(width as usize, 3)?;
        Ok(Self {
            prepared: Mutex::new(prepared),
            width,
            height,
            input_pref,
        })
    }

    pub(crate) const fn input_pref(&self) -> InputFormatPreference {
        self.input_pref
    }

    /// Recover the underlying checked prepared reference so it can be reused directly
    /// (for example, to launch a [`zenpsy_api::PreparePatchSession`] pass without
    /// rebuilding the reference pyramid).
    pub(crate) fn into_inner(self) -> PreparedReference<P> {
        self.prepared
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

impl<P: zenpsy_api::PreparePatchSession> PreparedZenpsyScorer<P> {
    pub(crate) fn supports_patch_session(&self) -> bool {
        self.prepared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .supports_patch_session()
    }
}

impl<P> PreparedZenpsyScorer<P>
where
    P: WarmReference + Send,
{
    pub(crate) fn score_with_stop(&self, decoded_rgb: &[u8], stop: &dyn Stop) -> Result<f64> {
        let pixels = checked_size_2d(self.width as usize, self.height as usize)?;
        let expected = checked_size_2d(pixels, 3)?;
        if decoded_rgb.len() != expected {
            return Err(Error::invalid_buffer_size(expected, decoded_rgb.len()));
        }
        let stop_pulse = zenpsy_api::how_far::StopOnly::borrowed(stop);
        let opts = EvalOpts::new().with_pulse(&stop_pulse);
        with_metric_frame_view(
            decoded_rgb,
            self.width,
            self.height,
            self.input_pref,
            |cand_view| {
                let mut guard = self.prepared.lock().unwrap_or_else(PoisonError::into_inner);
                let mut score_val = None;
                let mut unordered_key: Option<alloc::string::String> = None;
                guard
                    .with_evaluation(cand_view, opts, &mut |eval| {
                        if let Some(s) = eval.primary_score() {
                            match s.spec.direction() {
                                Direction::Lower => score_val = Some(-s.value),
                                Direction::Higher => score_val = Some(s.value),
                                _ => {
                                    unordered_key = Some(alloc::string::String::from(s.spec.key()));
                                }
                            }
                        }
                        Ok(())
                    })
                    .map_err(|e| map_metric_err("zenpsy evaluate failed", e))?;
                if let Some(key) = unordered_key {
                    return Err(Error::invalid_config(alloc::format!(
                        "zenpsy primary score `{key}` has non-ordered direction and cannot guide AutoPick"
                    )));
                }
                score_val.ok_or_else(|| {
                    Error::invalid_config("zenpsy metric emitted no primary score".into())
                })
            },
        )
    }
}

impl<P> PreparedScorer for PreparedZenpsyScorer<P>
where
    P: WarmReference + Send,
{
    fn score(&self, decoded_rgb: &[u8]) -> Result<f64> {
        self.score_with_stop(decoded_rgb, &enough::Unstoppable)
    }
}

impl<'a, M> ZenpsyScorer<'a, M>
where
    M: PrepareReference,
    M::Prepared: Send,
{
    pub(crate) fn prepare_with_stop(
        &self,
        original_rgb: &[u8],
        width: u32,
        height: u32,
        stop: &dyn Stop,
    ) -> Result<PreparedZenpsyScorer<M::Prepared>> {
        if width == 0 || height == 0 {
            return Err(Error::invalid_dimensions(
                width,
                height,
                "dimensions must be non-zero",
            ));
        }
        let pixels = checked_size_2d(width as usize, height as usize)?;
        let expected = checked_size_2d(pixels, 3)?;
        if original_rgb.len() != expected {
            return Err(Error::invalid_buffer_size(expected, original_rgb.len()));
        }
        let stop_pulse = zenpsy_api::how_far::StopOnly::borrowed(stop);
        let opts = EvalOpts::new().with_pulse(&stop_pulse);
        let input_pref = self.metric.preferred_input_format();
        let prepared =
            with_metric_frame_view(original_rgb, width, height, input_pref, |ref_view| {
                zenpsy_api::prepare_reference(self.metric, ref_view, opts)
                    .map_err(|e| map_metric_err("zenpsy prepare failed", e))
            })?;
        Ok(PreparedZenpsyScorer {
            prepared: Mutex::new(prepared),
            width,
            height,
            input_pref,
        })
    }
}

/// Internal `PreparedScorer` wrapper forwarding a caller's [`Stop`] token into
/// `zenpsy_api::EvalOpts` on every `AutoPick` candidate evaluation.
pub(crate) struct StopAwareZenpsyScorer<'s, P> {
    pub(crate) inner: PreparedZenpsyScorer<P>,
    pub(crate) stop: &'s dyn Stop,
}

impl<P> PreparedScorer for StopAwareZenpsyScorer<'_, P>
where
    P: WarmReference + Send,
{
    fn score(&self, decoded_rgb: &[u8]) -> Result<f64> {
        self.inner.score_with_stop(decoded_rgb, self.stop)
    }
}

impl<M> QualityScorer for ZenpsyScorer<'_, M>
where
    M: PrepareReference,
    M::Prepared: Send,
{
    type Prepared<'a>
        = PreparedZenpsyScorer<M::Prepared>
    where
        Self: 'a;

    fn prepare<'a>(
        &'a self,
        original_rgb: &'a [u8],
        width: u32,
        height: u32,
    ) -> Result<Self::Prepared<'a>> {
        self.prepare_with_stop(original_rgb, width, height, &enough::Unstoppable)
    }
}
