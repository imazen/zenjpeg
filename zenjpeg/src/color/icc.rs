//! Embedded ICC detection and explicit RGB correction through zenpixels-convert.
//! When both providers are enabled, pure-Rust LCMS takes precedence.

#![allow(unused_imports)]
// Imports used by decoder-only functions

// Dead-code analysis note: several items here are reachable only through
// the `__test-utils` pub surface (benches, examples, debugging tools) or
// through target-dependent SIMD dispatch tiers, so the default build
// cannot see their consumers. Suppress dead-code noise for the default
// build; keep the crate warning-clean so REAL warnings stay visible.
#![cfg_attr(not(feature = "__test-utils"), allow(dead_code))]

use crate::error::{Error, Result};

/// Retain resource failures from shared pixel allocation at the codec boundary.
#[cfg(any(feature = "zencodec", feature = "ultrahdr"))]
pub(crate) fn pixel_buffer_error(
    bytes: usize,
    context: &'static str,
) -> impl FnOnce(whereat::At<zenpixels::BufferError>) -> Error {
    move |error| match error.error() {
        zenpixels::BufferError::AllocationFailed => Error::allocation_failed(bytes, context),
        zenpixels::BufferError::InvalidDimensions => Error::size_overflow(context),
        _ => Error::icc_error(error.to_string()),
    }
}

/// ICC profile signature in APP2 marker
pub const ICC_PROFILE_SIGNATURE: &[u8; 12] = b"ICC_PROFILE\0";

/// Target color space for ICC profile conversion during decoding.
///
/// Enable `lcms` or `moxcms` for explicit correction during decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum TargetColorSpace {
    /// sRGB (IEC 61966-2-1). The universal web/display standard.
    #[default]
    Srgb,
    /// Display P3 (DCI-P3 primaries, sRGB transfer function, D65 white point).
    DisplayP3,
    /// ITU-R BT.2020 (wide gamut, BT.709 transfer, D65 white point).
    Rec2020,
}

/// XYB profile description substring for detection
const XYB_PROFILE_MARKER: &[u8] = b"XYB";

/// Extract ICC profile from JPEG data.
///
/// ICC profiles are stored in APP2 markers with signature "ICC_PROFILE\0".
/// Large profiles may be split across multiple APP2 markers.
///
/// Scans marker-to-marker (not byte-by-byte), stopping at SOS.
///
/// Only a complete, consistently numbered chunk set is returned. Chunk
/// payloads are borrowed during validation and the output is allocated fallibly
/// after checking the 16 MiB profile size limit.
/// A complete legacy single chunk numbered 0 of 1 remains readable.
pub fn extract_icc_profile(jpeg_data: &[u8]) -> Option<Vec<u8>> {
    if !jpeg_data.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let mut i = 2;
    let chunks = core::iter::from_fn(|| {
        // Keep header probing O(header): the structural marker iterator also
        // scans the entropy payload when it returns the first SOS.
        while i + 3 < jpeg_data.len() {
            if jpeg_data[i] != 0xff {
                return None;
            }
            while i + 1 < jpeg_data.len() && jpeg_data[i + 1] == 0xff {
                i += 1;
            }
            let marker_type = *jpeg_data.get(i + 1)?;
            if marker_type == 0xda || marker_type == 0xd9 {
                return None;
            }
            if marker_type == 0x00 || marker_type == 0x01 || (0xd0..=0xd7).contains(&marker_type) {
                i += 2;
                continue;
            }
            let length =
                u16::from_be_bytes([*jpeg_data.get(i + 2)?, *jpeg_data.get(i + 3)?]) as usize;
            if length < 2 {
                return None;
            }
            let end = i.checked_add(2)?.checked_add(length)?;
            let payload = jpeg_data.get(i + 4..end)?;
            i = end;
            if marker_type == 0xe2
                && payload.len() >= 14
                && payload.starts_with(ICC_PROFILE_SIGNATURE)
            {
                return Some((payload[12], payload[13], &payload[14..]));
            }
        }
        None
    });
    let profile = crate::container::chunks::icc_profile_for_decode(
        chunks,
        crate::foundation::alloc::MAX_ICC_PROFILE_SIZE,
    )
    .ok()??;
    match profile {
        alloc::borrow::Cow::Owned(bytes) => Some(bytes),
        alloc::borrow::Cow::Borrowed(bytes) => {
            let mut owned = Vec::new();
            owned.try_reserve_exact(bytes.len()).ok()?;
            owned.extend_from_slice(bytes);
            Some(owned)
        }
    }
}

/// Check if an ICC profile is an XYB profile from jpegli/JPEG XL.
pub fn is_xyb_profile(icc_data: &[u8]) -> bool {
    // Fast path: exact match against the known XYB ICC profile (720 bytes).
    // This is the profile embedded by zenjpeg and jpegli for XYB-encoded JPEGs.
    use crate::foundation::consts::XYB_ICC_PROFILE;
    if icc_data == XYB_ICC_PROFILE {
        return true;
    }

    // Fallback: check for "XYB" in profile description (ASCII or UTF-16BE).
    // XYB profiles have "XYB_Per" as description text.
    //
    // NOTE: The "jxl " CMM type (bytes 4-7) is NOT sufficient — cjpegli writes
    // "jxl " for ALL ICC profiles (including standard sRGB), not just XYB ones.
    // We must check for the XYB description text to avoid false positives.
    const XYB_UTF16BE: [u8; 6] = [0, b'X', 0, b'Y', 0, b'B'];
    icc_data
        .windows(XYB_PROFILE_MARKER.len())
        .any(|w| w == XYB_PROFILE_MARKER)
        || icc_data.windows(6).any(|w| w == XYB_UTF16BE)
}

#[cfg(any(feature = "lcms", feature = "moxcms"))]
pub(crate) struct Correction<'a> {
    pub target: TargetColorSpace,
    pub source: Source<'a>,
    pub fallback: crate::decoder::IccFallback,
}

/// What a frame's decoded RGB samples are encoded in.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Source<'a> {
    /// The embedded profile.
    Icc(&'a [u8]),
    /// No profile: sRGB, as JPEG decoders assume.
    Untagged,
    /// The decoder's approximate CMYK/YCCK conversion, which a CMYK profile
    /// cannot describe.
    ApproximateCmyk,
    /// A one-component frame expanded to RGB, with its gray profile if any.
    /// Neutral samples are the same in every D65 target; only the curve differs.
    Gray(Option<&'a [u8]>),
}

impl<'a> Source<'a> {
    pub(crate) fn of(num_components: u8, icc: Option<&'a [u8]>) -> Self {
        match icc {
            _ if num_components == 4 => Self::ApproximateCmyk,
            _ if num_components == 1 => Self::Gray(icc),
            Some(profile) => Self::Icc(profile),
            None => Self::Untagged,
        }
    }

    /// Whether correcting to `target` changes what an uncorrected decode
    /// returns. Only a source identified as the target, with the sRGB curve
    /// (whose inverse uncorrected linear output applies), does not: a CMS
    /// would only add rounding there (up to 4 codes from Display P3 to itself).
    pub(crate) fn changes(self, target: TargetColorSpace) -> bool {
        use zenpixels::{Primaries, Transfer, icc::IccIdentification};
        let (primaries, curve) = target.encoding(false);
        let identify = |profile| {
            IccIdentification::from_icc_substitutable(profile)
                .map(|id| (id.primaries(), id.transfer()))
        };
        let known = match self {
            Self::Icc(profile) => identify(profile),
            Self::Untagged => Some((Primaries::Bt709, Transfer::Srgb)),
            Self::ApproximateCmyk => None,
            Self::Gray(None) => Some((primaries, Transfer::Srgb)),
            Self::Gray(Some(profile)) => identify(profile).map(|(_, curve)| (primaries, curve)),
        };
        curve != Transfer::Srgb || known != Some((primaries, curve))
    }
}

impl TargetColorSpace {
    pub(crate) fn encoding(self, linear: bool) -> (zenpixels::Primaries, zenpixels::Transfer) {
        use zenpixels::{Primaries, Transfer};
        let (primaries, curve) = match self {
            Self::Srgb => (Primaries::Bt709, Transfer::Srgb),
            Self::DisplayP3 => (Primaries::DisplayP3, Transfer::Srgb),
            Self::Rec2020 => (Primaries::Bt2020, Transfer::Bt709),
        };
        (primaries, if linear { Transfer::Linear } else { curve })
    }
}

#[cfg(any(feature = "lcms", feature = "moxcms"))]
fn cms_error(e: whereat::At<zenpixels_convert::ConvertError>) -> Error {
    use zenpixels_convert::ConvertError;
    match e.error() {
        ConvertError::Cancelled(reason) => Error::from(*reason),
        ConvertError::AllocationFailed
        | ConvertError::Buffer(zenpixels::BufferError::AllocationFailed) => {
            Error::allocation_failed(0, "ICC transform")
        }
        _ => Error::icc_error(e.to_string()),
    }
}

#[cfg(any(feature = "lcms", feature = "moxcms"))]
pub(crate) fn rgb8_layout(format: crate::types::PixelFormat) -> Result<zenpixels::SampleLayout> {
    use crate::types::PixelFormat;
    use zenpixels::SampleLayout;
    match format {
        PixelFormat::Rgb => Ok(SampleLayout::RGB8),
        PixelFormat::Rgba => Ok(SampleLayout::RGBA8),
        PixelFormat::Bgr => Ok(SampleLayout::BGR8),
        PixelFormat::Bgra => Ok(SampleLayout::BGRA8),
        PixelFormat::Bgrx => Ok(SampleLayout::BGRX8),
        _ => Err(Error::unsupported_feature(
            "ICC correction requires RGB output",
        )),
    }
}

/// Convert packed RGB-family rows through the selected zenpixels backend.
/// The source ICC defines the encoded samples. The destination uses D65
/// with the requested primaries and either its native curve or linear light.
#[cfg(any(feature = "lcms", feature = "moxcms"))]
pub(crate) fn correct_rows(
    pixels: &mut [u8],
    width: usize,
    layout: zenpixels::SampleLayout,
    request: Correction<'_>,
    linear: bool,
    stop: &dyn enough::Stop,
) -> Result<()> {
    use crate::decoder::IccFallback;
    use zenpixels::{
        AlphaMode, ColorSpace, PixelFormat, Primaries, RenderingIntent, SignalRange, Transfer,
    };
    use zenpixels_convert::{CmsBackend as _, ConvertError};

    stop.check()?;
    let (primaries, transfer) = request.target.encoding(linear);
    if let Source::Gray(profile) = request.source {
        let encoding = (primaries, transfer);
        return correct_gray_rows(pixels, width, layout, profile, encoding, request, stop);
    }
    // Both providers accept RGB and RGBA. Normalize byte order within each row.
    let (layout, swap_rb) = match layout {
        zenpixels::SampleLayout::BGR8 => (zenpixels::SampleLayout::RGB8, true),
        zenpixels::SampleLayout::BGRA8 | zenpixels::SampleLayout::BGRX8 => {
            (zenpixels::SampleLayout::RGBA8, true)
        }
        _ => (layout, false),
    };
    let alpha = if layout.order().has_alpha_slot() {
        AlphaMode::Straight
    } else {
        AlphaMode::None
    };
    let format =
        |color| PixelFormat::new(layout, color).map_err(|e| Error::icc_error(e.to_string()));
    let dst = format(ColorSpace::rgb(
        primaries,
        transfer,
        SignalRange::Full,
        alpha,
        None,
    ))?;

    let backend = BACKEND;
    let transform = if let Source::Icc(profile) = request.source {
        let source = ColorSpace::icc(
            profile.into(),
            3,
            alpha,
            RenderingIntent::RelativeColorimetric,
        );
        let setup = PixelFormat::new(layout, source)
            .map_err(|e| whereat::at!(ConvertError::from(*e.error())))
            .and_then(|src| backend.build_transform(&src, &dst, None));
        match setup {
            Ok(transform) => Some(transform),
            Err(e) if request.fallback.permits_rgb(e.error()) => None,
            Err(e) => return Err(cms_error(e)),
        }
    } else {
        if matches!(request.source, Source::ApproximateCmyk)
            && request.fallback != IccFallback::AssumeSrgbOrApproximateCmyk
        {
            return Err(Error::icc_error(
                "cannot correct the approximate RGB of a CMYK frame".into(),
            ));
        }
        None
    };
    let row_bytes = width
        .checked_mul(layout.bytes_per_pixel())
        .ok_or_else(|| Error::size_overflow("ICC row"))?;
    let width = u32::try_from(width).map_err(|_| Error::size_overflow("ICC width"))?;
    if width == 0 || !pixels.len().is_multiple_of(row_bytes) {
        return Err(Error::invalid_buffer_size(row_bytes, pixels.len()));
    }
    let transform = if let Some(transform) = transform {
        transform
    } else if request.target == TargetColorSpace::Srgb {
        if linear {
            for row in pixels.chunks_exact_mut(row_bytes) {
                stop.check()?;
                srgb_to_linear_inplace(bytemuck::cast_slice_mut(row));
            }
        }
        return Ok(());
    } else {
        let srgb = format(ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Srgb,
            SignalRange::Full,
            alpha,
            None,
        ))?;
        backend
            .build_transform(&srgb, &dst, None)
            .map_err(cms_error)?
    };
    let mut scratch = crate::foundation::alloc::try_alloc_zeroed(row_bytes, "ICC row")?;
    for row in pixels.chunks_exact_mut(row_bytes) {
        stop.check()?;
        if swap_rb {
            for pixel in row.chunks_exact_mut(layout.bytes_per_pixel()) {
                pixel.swap(0, 2);
            }
        }
        transform
            .transform_row(row, &mut scratch, width)
            .map_err(cms_error)?;
        if swap_rb {
            for pixel in scratch.chunks_exact_mut(layout.bytes_per_pixel()) {
                pixel.swap(0, 2);
            }
        }
        row.copy_from_slice(&scratch);
    }
    Ok(())
}

/// Clamp a gray sample to the [0, 1] domain its profile is defined on; NaN
/// becomes 0.
///
/// Decoded float samples ring slightly outside it. LCMS evaluates a gray
/// curve there unbounded and moxcms (0.9.3 on) clamps, so the clamp gives
/// both backends the same input. RGB input needs none: both already clamp
/// RGB curve input. Output is not clamped: a target that cannot hold a
/// source colour returns components below 0 or above 1.
#[cfg(any(feature = "lcms", feature = "moxcms"))]
fn unit(v: f32) -> f32 {
    if v > 0.0 { v.min(1.0) } else { 0.0 }
}

/// The CMS that corrects decoded samples: LCMS when enabled, else moxcms.
#[cfg(feature = "lcms")]
const BACKEND: zenpixels_convert::Lcms = zenpixels_convert::Lcms;
#[cfg(all(feature = "moxcms", not(feature = "lcms")))]
const BACKEND: zenpixels_convert::MoxCms = zenpixels_convert::MoxCms;

/// Map a gray frame's samples, expanded to RGB, from its profile (or sRGB)
/// to the target curve on one channel, then write the result to R, G and B.
#[cfg(any(feature = "lcms", feature = "moxcms"))]
fn correct_gray_rows(
    pixels: &mut [u8],
    width: usize,
    layout: zenpixels::SampleLayout,
    profile: Option<&[u8]>,
    (primaries, transfer): (zenpixels::Primaries, zenpixels::Transfer),
    request: Correction<'_>,
    stop: &dyn enough::Stop,
) -> Result<()> {
    use zenpixels::{
        AlphaMode, ColorSpace, PixelFormat, RenderingIntent, SampleLayout, SignalRange, Transfer,
    };
    use zenpixels_convert::{CmsBackend as _, ConvertError};

    let bpp = layout.bytes_per_pixel();
    // Whole rows of at least one pixel, and room for the f32 row buffers.
    let row_bytes = width
        .checked_mul(bpp)
        .filter(|&n| n > 0 && pixels.len().is_multiple_of(n) && width.checked_mul(12).is_some());
    let (Some(row_bytes), Ok(columns)) = (row_bytes, u32::try_from(width)) else {
        return Err(Error::invalid_buffer_size(
            width.saturating_mul(bpp),
            pixels.len(),
        ));
    };
    let backend = BACKEND;
    // Float throughout: LCMS's 8-bit gray pipeline loses up to 10 codes in
    // the shadows (linear gray 2 became 12, where sRGB gives 22).
    let sample = layout.sample().byte_size();
    let format = |layout, color| {
        PixelFormat::new(layout, color).map_err(|e| whereat::at!(ConvertError::from(*e.error())))
    };
    let target = ColorSpace::rgb(
        primaries,
        transfer,
        SignalRange::Full,
        AlphaMode::None,
        None,
    );
    let build = |source| {
        let dst = format(SampleLayout::RGBF32, target.clone())?;
        backend.build_transform(&format(SampleLayout::GRAYF32, source)?, &dst, None)
    };
    let assume_srgb = || build(ColorSpace::gray_full(Transfer::Srgb)).map_err(cms_error);
    let transform = match profile {
        Some(profile) => {
            let intent = RenderingIntent::RelativeColorimetric;
            match build(ColorSpace::icc(profile.into(), 1, AlphaMode::None, intent)) {
                Ok(transform) => transform,
                Err(e) if request.fallback.permits_rgb(e.error()) => assume_srgb()?,
                Err(e) => return Err(cms_error(e)),
            }
        }
        None => assume_srgb()?,
    };
    let mut source = crate::foundation::alloc::try_alloc_zeroed(4 * width, "ICC row")?;
    let mut target = crate::foundation::alloc::try_alloc_zeroed(12 * width, "ICC row")?;
    for row in pixels.chunks_exact_mut(row_bytes) {
        stop.check()?;
        let gray: &mut [f32] = bytemuck::cast_slice_mut(&mut source);
        for (value, pixel) in gray.iter_mut().zip(row.chunks_exact(bpp)) {
            *value = match sample {
                4 => unit(bytemuck::pod_read_unaligned(&pixel[..4])),
                _ => f32::from(pixel[0]) / 255.0,
            };
        }
        transform
            .transform_row(&source, &mut target, columns)
            .map_err(cms_error)?;
        // R, G and B of a neutral are equal; the B/R order needs no swap.
        let rgb: &[f32] = bytemuck::cast_slice(&target);
        for (value, pixel) in rgb.as_chunks::<3>().0.iter().zip(row.chunks_exact_mut(bpp)) {
            for (&v, out) in value.iter().zip(pixel.chunks_exact_mut(sample)) {
                match sample {
                    4 => out.copy_from_slice(&v.to_ne_bytes()),
                    _ => out[0] = (v * 255.0 + 0.5).clamp(0.0, 255.0) as u8,
                }
            }
        }
    }
    Ok(())
}

/// Apply the configured CMS to packed RGB u8 samples in their source transfer.
pub fn apply_icc_transform(
    rgb_data: &[u8],
    _width: usize,
    _height: usize,
    _icc_profile: &[u8],
    _target: TargetColorSpace,
) -> Result<Vec<u8>> {
    let mut output = crate::foundation::alloc::try_with_capacity(rgb_data.len(), "ICC output")?;
    output.extend_from_slice(rgb_data);
    #[cfg(any(feature = "lcms", feature = "moxcms"))]
    correct_rows(
        bytemuck::cast_slice_mut(&mut output),
        _width,
        zenpixels::SampleLayout::RGB8,
        Correction {
            source: Source::Icc(_icc_profile),
            target: _target,
            fallback: crate::decoder::IccFallback::Reject,
        },
        false,
        &enough::Unstoppable,
    )?;
    Ok(output)
}

/// Apply the configured CMS to packed RGB f32 samples in their source transfer.
pub fn apply_icc_transform_f32(
    rgb_data: &[f32],
    _width: usize,
    _height: usize,
    _icc_profile: &[u8],
    _target: TargetColorSpace,
) -> Result<Vec<f32>> {
    let mut output = crate::foundation::alloc::try_with_capacity(rgb_data.len(), "ICC output")?;
    output.extend_from_slice(rgb_data);
    #[cfg(any(feature = "lcms", feature = "moxcms"))]
    correct_rows(
        bytemuck::cast_slice_mut(&mut output),
        _width,
        zenpixels::SampleLayout::RGBF32,
        Correction {
            source: Source::Icc(_icc_profile),
            target: _target,
            fallback: crate::decoder::IccFallback::Reject,
        },
        false,
        &enough::Unstoppable,
    )?;
    Ok(output)
}

// ============================================================================
// sRGB → Linear transfer function
// ============================================================================

/// Convert sRGB gamma-encoded f32 values to linear light.
///
/// Applies the sRGB EOTF (Electro-Optical Transfer Function) per IEC 61966-2-1.
/// Input values should be in [0.0, 1.0] nominal range (may exceed for unclamped data).
#[inline]
pub fn srgb_to_linear(v: f32) -> f32 {
    linear_srgb::default::srgb_to_linear(v)
}

/// Convert an entire f32 RGB pixel buffer from sRGB gamma to linear light.
///
/// Operates in-place for efficiency. Each channel is independently linearized.
/// Uses SIMD-accelerated batch conversion when available.
pub fn srgb_to_linear_inplace(pixels: &mut [f32]) {
    linear_srgb::default::srgb_to_linear_slice(pixels);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(feature = "zencodec", feature = "ultrahdr"))]
    #[test]
    fn pixel_allocation_errors_keep_resource_classification() {
        use crate::error::ErrorKind;
        use zenpixels::BufferError;
        let error =
            pixel_buffer_error(192, "ICC test")(whereat::at!(BufferError::AllocationFailed));
        assert!(matches!(
            error.kind(),
            ErrorKind::AllocationFailed { bytes: 192, .. }
        ));
        let error =
            pixel_buffer_error(192, "ICC test")(whereat::at!(BufferError::InvalidDimensions));
        assert!(matches!(error.kind(), ErrorKind::SizeOverflow { .. }));
        let error =
            pixel_buffer_error(192, "ICC test")(whereat::at!(BufferError::InsufficientData));
        assert!(matches!(error.kind(), ErrorKind::IccError(_)));
    }

    /// Gray correction refuses a buffer that is not whole rows of at least
    /// one pixel, before it allocates or builds a transform.
    #[test]
    #[cfg(any(feature = "lcms", feature = "moxcms"))]
    fn gray_correction_refuses_partial_rows() {
        use zenpixels::{Primaries, SampleLayout, Transfer};
        let encoding = (Primaries::Bt709, Transfer::Srgb);
        for (width, len) in [(0, 0), (4, 13), (usize::MAX, 12)] {
            let request = Correction {
                target: TargetColorSpace::Srgb,
                source: Source::Gray(None),
                fallback: crate::decoder::IccFallback::Reject,
            };
            let mut pixels = vec![0u8; len];
            let result = correct_gray_rows(
                &mut pixels,
                width,
                SampleLayout::RGB8,
                None,
                encoding,
                request,
                &enough::Unstoppable,
            );
            let error = result.expect_err("partial rows were corrected");
            assert!(
                matches!(
                    error.kind(),
                    crate::error::ErrorKind::InvalidBufferSize { .. }
                ),
                "{width} x {len}: {error}"
            );
        }
    }

    #[test]
    #[cfg(any(feature = "lcms", feature = "moxcms"))]
    fn icc_fallback_does_not_mask_limits_or_stop_reasons() {
        use crate::{decoder::IccFallback, error::ErrorKind};
        use zenpixels_convert::ConvertError;
        let fallback = IccFallback::AssumeSrgbOrApproximateCmyk;
        assert!(!fallback.permits_rgb(&ConvertError::AllocationFailed));
        assert!(matches!(
            cms_error(whereat::at!(ConvertError::AllocationFailed)).kind(),
            ErrorKind::AllocationFailed { .. }
        ));
        let stop = ConvertError::Cancelled(enough::StopReason::TimedOut);
        assert!(!fallback.permits_rgb(&stop));
        assert!(matches!(
            cms_error(whereat::at!(stop)).kind(),
            ErrorKind::Cancelled(enough::StopReason::TimedOut)
        ));
        assert!(rgb8_layout(crate::types::PixelFormat::Cmyk).is_err());
    }

    #[test]
    fn test_is_xyb_profile() {
        // XYB profile should contain "XYB" marker
        let xyb_profile = b"...XYB_Per...";
        assert!(is_xyb_profile(xyb_profile));

        // Known XYB ICC profile constant should match
        assert!(is_xyb_profile(&crate::foundation::consts::XYB_ICC_PROFILE));

        // Regular sRGB shouldn't match
        let srgb = b"sRGB IEC61966-2.1";
        assert!(!is_xyb_profile(srgb));

        // Regression: "jxl " CMM type alone must NOT trigger XYB detection.
        // cjpegli writes "jxl " for ALL ICC profiles including standard sRGB.
        let mut jxl_srgb = vec![0u8; 128];
        jxl_srgb[4..8].copy_from_slice(b"jxl ");
        jxl_srgb[8..23].copy_from_slice(b"sRGB IEC61966-2");
        assert!(
            !is_xyb_profile(&jxl_srgb),
            "jxl CMM type alone should not be detected as XYB"
        );
    }

    #[test]
    fn test_extract_icc_profile_empty() {
        let no_icc = [0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10]; // JFIF
        assert!(extract_icc_profile(&no_icc).is_none());
    }

    /// Regression for the security audit's H4 finding: many APP2/ICC
    /// chunks whose individual lengths fit in u16 but whose sum exceeds
    /// `MAX_ICC_PROFILE_SIZE` must be rejected without buffering hundreds
    /// of MB of u8 vectors first. We construct a JPEG-shaped byte sequence
    /// with enough chunks to (in aggregate) exceed the 16 MB cap and
    /// assert `extract_icc_profile` returns `None`.
    #[test]
    fn test_extract_icc_profile_oversize_rejected_incrementally() {
        use crate::foundation::alloc::MAX_ICC_PROFILE_SIZE;

        // Build a JPEG-like buffer: SOI then a long string of APP2 ICC
        // chunks. Each chunk: 0xFF 0xE2 [len_hi len_lo] "ICC_PROFILE\0"
        // [chunk_num total_chunks] [payload..]. We pick payload_len so
        // that ~2x MAX_ICC_PROFILE_SIZE worth of payload would be
        // accumulated if the cap weren't enforced incrementally.
        let payload_len: usize = 65500 - 16; // marker payload after sig+chunk hdrs
        let mut buf: Vec<u8> = Vec::with_capacity(MAX_ICC_PROFILE_SIZE * 2);
        buf.extend_from_slice(&[0xFF, 0xD8]); // SOI
        let mut total = 0usize;
        let mut chunk_num: u8 = 1;
        while total < MAX_ICC_PROFILE_SIZE * 2 {
            let length = 2 + 12 + 2 + payload_len;
            buf.push(0xFF);
            buf.push(0xE2);
            buf.push((length >> 8) as u8);
            buf.push((length & 0xFF) as u8);
            buf.extend_from_slice(ICC_PROFILE_SIGNATURE);
            buf.push(chunk_num);
            buf.push(0xFF); // total_chunks (unused in our scanner)
            buf.extend(std::iter::repeat_n(0u8, payload_len));
            total += payload_len;
            chunk_num = chunk_num.wrapping_add(1);
        }
        // Trailing EOI to terminate the marker walk cleanly
        buf.extend_from_slice(&[0xFF, 0xD9]);

        // The function must reject without exploding peak memory. We
        // can't directly assert peak memory in a unit test, but we *can*
        // assert it returns None, and the buffer-building above runs in
        // bounded ~2x MAX_ICC_PROFILE_SIZE bytes — meaning the function
        // iterates over our crafted input and refuses, which is the
        // intended fix.
        assert!(extract_icc_profile(&buf).is_none());
    }
}
