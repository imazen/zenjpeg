//! ICC profile extraction and XYB profile detection.
//!
//! zenjpeg performs no colour management: decoders return pixels in the
//! file's colour space with its ICC profile alongside.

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

/// Check if an ICC profile is one of zenjpeg's sRGB QYbr ICC profiles.
///
/// Matches exact bytes of [`crate::foundation::consts::QYBR_ICC_PROFILE`] (compact 1,292 B)
/// or [`crate::foundation::consts::QYBR_ICC_PROFILE_ACCURATE`] (accurate 2,024 B) so
/// future non-sRGB or differently parameterized QYbr profiles are never
/// silently mis-decoded with the sRGB QYbr inverse.
pub fn is_qybr_profile(icc_data: &[u8]) -> bool {
    icc_data == crate::foundation::consts::QYBR_ICC_PROFILE
        || icc_data == crate::foundation::consts::QYBR_ICC_PROFILE_ACCURATE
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

/// Build an ICC color-management row transform using the enabled CMS backend
/// (`cms-lcms`, Pure safe-Rust, preferred when both are enabled; otherwise
/// `cms-moxcms`). Returns an error when neither CMS feature is enabled.
#[cfg(any(feature = "ultrahdr", feature = "zencodec"))]
pub(crate) fn build_cms_transform(
    src: &zenpixels::PixelFormat,
    dst: &zenpixels::PixelFormat,
) -> crate::error::Result<alloc::sync::Arc<dyn zenpixels_convert::CmsTransform>> {
    #[cfg(feature = "cms-lcms")]
    {
        use zenpixels_convert::CmsBackend as _;
        zenpixels_convert::Lcms
            .build_transform(src, dst, None)
            .map_err(|e| crate::error::Error::icc_error(alloc::format!("{e}")))
    }
    #[cfg(all(not(feature = "cms-lcms"), feature = "cms-moxcms"))]
    {
        use zenpixels_convert::CmsBackend as _;
        zenpixels_convert::MoxCms
            .build_transform(src, dst, None)
            .map_err(|e| crate::error::Error::icc_error(alloc::format!("{e}")))
    }
    #[cfg(not(any(feature = "cms-lcms", feature = "cms-moxcms")))]
    {
        let _ = (src, dst);
        Err(crate::error::Error::icc_error(
            "ICC color conversion requires the `cms-lcms` (Pure safe-Rust) or `cms-moxcms` feature"
                .into(),
        ))
    }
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
    fn test_is_qybr_profile() {
        let compact = &crate::foundation::consts::QYBR_ICC_PROFILE;
        let accurate = &crate::foundation::consts::QYBR_ICC_PROFILE_ACCURATE;
        assert!(is_qybr_profile(compact));
        assert!(is_qybr_profile(accurate));
        assert!(!is_xyb_profile(compact));
        assert!(!is_xyb_profile(accurate));
        assert!(!is_qybr_profile(
            &crate::foundation::consts::XYB_ICC_PROFILE
        ));
        let mut modified = *compact;
        modified[100] ^= 1;
        assert!(!is_qybr_profile(&modified));
        let mut modified_acc = *accurate;
        modified_acc[100] ^= 1;
        assert!(!is_qybr_profile(&modified_acc));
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

    #[cfg(any(feature = "zencodec", feature = "ultrahdr"))]
    #[test]
    fn build_cms_transform_surfaces_backend_error() {
        let mut corrupt = vec![0u8; 132];
        corrupt[..4].copy_from_slice(&132u32.to_be_bytes());
        corrupt[12..16].copy_from_slice(b"mntr");
        corrupt[16..20].copy_from_slice(b"RGB ");
        corrupt[20..24].copy_from_slice(b"XYZ ");
        corrupt[36..40].copy_from_slice(b"acsp");
        let src = zenpixels::PixelFormat::new(
            zenpixels::SampleLayout::RGB8,
            zenpixels::ColorSpace::icc(
                alloc::sync::Arc::from(corrupt.as_slice()),
                3,
                zenpixels::AlphaMode::None,
                zenpixels::RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        let err = build_cms_transform(&src, &zenpixels::PixelFormat::RGB8_SRGB)
            .err()
            .expect("expected error for corrupt ICC profile");
        assert!(!err.to_string().is_empty());
    }
}
