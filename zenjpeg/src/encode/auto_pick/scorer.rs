//! Pluggable quality scorers for [`super::AutoPick`].

#[cfg(feature = "auto-pick")]
use crate::error::Error;
use crate::error::Result;
#[cfg(feature = "auto-pick")]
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
fn zensim_err(e: zensim::ZensimError) -> Error {
    Error::invalid_config(alloc::format!("zensim failed: {e}"))
}

#[cfg(feature = "auto-pick")]
fn cast_rgb8_pixels(rgb: &[u8], width: usize, height: usize) -> Result<&[[u8; 3]]> {
    let expected = checked_size_2d(checked_size_2d(width, height)?, 3)?;
    if rgb.len() != expected {
        return Err(Error::invalid_buffer_size(expected, rgb.len()));
    }
    Ok(rgb.as_chunks::<3>().0)
}

#[cfg(feature = "auto-pick")]
impl PreparedScorer for PreparedZensimScorer {
    fn score(&self, decoded_rgb: &[u8]) -> Result<f64> {
        let pixels = cast_rgb8_pixels(decoded_rgb, self.width, self.height)?;
        let dst = zensim::RgbSlice::new(pixels, self.width, self.height);
        let res = self
            .zensim
            .compute_with_ref(&self.reference, &dst)
            .map_err(zensim_err)?;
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
        let pixels = cast_rgb8_pixels(original_rgb, width as usize, height as usize)?;
        let z = zensim::Zensim::new(self.profile).with_parallel(self.parallel);
        let src = zensim::RgbSlice::new(pixels, width as usize, height as usize);
        let reference = z.precompute_reference(&src).map_err(zensim_err)?;
        Ok(PreparedZensimScorer {
            zensim: z,
            reference,
            width: width as usize,
            height: height as usize,
        })
    }
}
