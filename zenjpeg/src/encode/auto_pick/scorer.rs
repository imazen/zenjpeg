//! Pluggable quality scorers for [`super::AutoPick`].

use std::sync::{Mutex, PoisonError};

use zenpsy_api::{Direction, EvalOpts, FrameView, PrepareReference, WarmReference};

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
    prepared: Mutex<P>,
    width: u32,
    height: u32,
    stride: usize,
}

impl<P> PreparedZenpsyScorer<P> {
    /// Wrap an already-prepared `zenpsy_api` reference for full-frame scoring.
    pub(crate) fn from_parts(prepared: P, width: u32, height: u32) -> Result<Self> {
        let stride = checked_size_2d(width as usize, 3)?;
        Ok(Self {
            prepared: Mutex::new(prepared),
            width,
            height,
            stride,
        })
    }

    /// Recover the underlying prepared reference so it can be reused directly
    /// (for example, to launch a [`zenpsy_api::PreparePatchSession`] pass without
    /// rebuilding the reference pyramid).
    pub(crate) fn into_inner(self) -> P {
        self.prepared
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

impl<P> PreparedScorer for PreparedZenpsyScorer<P>
where
    P: WarmReference + Send,
{
    fn score(&self, decoded_rgb: &[u8]) -> Result<f64> {
        let pixels = checked_size_2d(self.width as usize, self.height as usize)?;
        let expected = checked_size_2d(pixels, 3)?;
        if decoded_rgb.len() != expected {
            return Err(Error::invalid_buffer_size(expected, decoded_rgb.len()));
        }
        let cand_view = FrameView::Packed(
            zenpixels::PixelView::new(
                decoded_rgb,
                self.width,
                self.height,
                self.stride,
                &zenpixels::formats::RGB8_SRGB,
            )
            .expect("validated RGB8 candidate dimensions"),
        );
        let mut guard = self.prepared.lock().unwrap_or_else(PoisonError::into_inner);
        let mut score_val = None;
        guard
            .with_evaluation(&cand_view, EvalOpts::new(), &mut |eval| {
                if let Some(s) = eval.primary_score() {
                    score_val = Some(match s.spec.direction() {
                        Direction::Lower => -s.value,
                        _ => s.value,
                    });
                }
                Ok(())
            })
            .map_err(|e| Error::invalid_config(alloc::format!("zenpsy evaluate failed: {e}")))?;
        score_val
            .ok_or_else(|| Error::invalid_config("zenpsy metric emitted no primary score".into()))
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
        let stride = checked_size_2d(width as usize, 3)?;
        let ref_view = FrameView::Packed(
            zenpixels::PixelView::new(
                original_rgb,
                width,
                height,
                stride,
                &zenpixels::formats::RGB8_SRGB,
            )
            .expect("validated RGB8 reference dimensions"),
        );
        let prepared = self
            .metric
            .warm_reference(&ref_view, EvalOpts::new())
            .map_err(|e| Error::invalid_config(alloc::format!("zenpsy prepare failed: {e}")))?;
        Ok(PreparedZenpsyScorer {
            prepared: Mutex::new(prepared),
            width,
            height,
            stride,
        })
    }
}
