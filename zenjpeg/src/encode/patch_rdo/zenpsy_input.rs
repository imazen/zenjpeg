//! Input layout conversion helpers honoring [`zenpsy_api::InputFormatPreference`].
//!
//! Converts packed `RGB8_SRGB` buffers into the metric's preferred SDR BT.709
//! [`FrameView`] representation (`SrgbU8Packed` zero-copy, `LinearRgbF32Planar`,
//! or `LinearRgbF32Packed`). Hot per-block patches (`<= 18×18`) convert strictly
//! into caller-owned stack scratch with zero heap allocations.

use alloc::vec::Vec;

use zenpixels::{
    ColorSpace, PixelView, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleType, SignalRange,
    formats::{RGB8_SRGB, RGBF32_LINEAR},
};
use zenpsy_api::{FrameLayoutSpec, FrameSpec, FrameView, InputFormatPreference, MetricError};

use crate::error::{Error, Result};
use crate::foundation::alloc::{checked_size_2d, try_with_capacity};

/// Map a [`zenpsy_api::MetricError`] to a `zenjpeg` [`Error`], preserving
/// cancellation / timeout reasons as [`crate::error::ErrorKind::Cancelled`].
pub(crate) fn map_metric_err(context: &str, err: whereat::At<MetricError>) -> Error {
    if let Some(reason) = zenpsy_api::stop_reason(&err) {
        return Error::from(reason);
    }
    Error::invalid_config(alloc::format!("{context}: {err}"))
}

/// Validate a [`zenpsy_api::PreparedReference`]'s bound [`FrameSpec`] against
/// `(width, height)` and derive the matching [`InputFormatPreference`] for
/// candidate / patch views.
pub(crate) fn input_pref_from_bound_spec(
    spec: &FrameSpec,
    expected_width: u32,
    expected_height: u32,
) -> Result<InputFormatPreference> {
    let (bw, bh) = spec.size();
    if bw != expected_width || bh != expected_height {
        return Err(Error::invalid_config(alloc::format!(
            "zenpsy prepared reference size ({bw}x{bh}) does not match encode dimensions ({expected_width}x{expected_height})"
        )));
    }
    if spec.is_linear_srgb_f32_planar() {
        return Ok(InputFormatPreference::LinearRgbF32Planar);
    }
    match spec.layout() {
        FrameLayoutSpec::Packed(pf) if *pf == RGB8_SRGB => Ok(InputFormatPreference::SrgbU8Packed),
        FrameLayoutSpec::Packed(pf) if *pf == RGBF32_LINEAR => {
            Ok(InputFormatPreference::LinearRgbF32Packed)
        }
        other => Err(Error::invalid_config(alloc::format!(
            "unsupported zenpsy prepared reference layout {other:?}; expected RGB8_SRGB, RGBF32_LINEAR, or linear sRGB f32 planar"
        ))),
    }
}

/// Invoke `f` with a [`FrameView`] representing packed `RGB8_SRGB` (`width * height * 3`)
/// in `pref`'s preferred SDR BT.709 layout.
///
/// - `Unspecified` / `SrgbU8Packed`: zero-copy borrow of `rgb`.
/// - `LinearRgbF32Planar`: fallible conversion to three planar linear BT.709 `f32` planes.
/// - `LinearRgbF32Packed`: fallible conversion to interleaved linear BT.709 `f32` RGB.
pub(crate) fn with_metric_frame_view<T>(
    rgb: &[u8],
    width: u32,
    height: u32,
    pref: InputFormatPreference,
    f: impl FnOnce(&FrameView<'_>) -> Result<T>,
) -> Result<T> {
    let w = width as usize;
    let h = height as usize;
    match pref {
        InputFormatPreference::LinearRgbF32Planar => {
            let npix = checked_size_2d(w, h)?;
            let mut r: Vec<f32> = try_with_capacity(npix, "zenpsy linear R plane")?;
            let mut g: Vec<f32> = try_with_capacity(npix, "zenpsy linear G plane")?;
            let mut b: Vec<f32> = try_with_capacity(npix, "zenpsy linear B plane")?;
            for px in rgb.as_chunks::<3>().0 {
                r.push(linear_srgb::default::srgb_u8_to_linear(px[0]));
                g.push(linear_srgb::default::srgb_u8_to_linear(px[1]));
                b.push(linear_srgb::default::srgb_u8_to_linear(px[2]));
            }
            let planes = [
                PlaneView::from_samples(
                    &r,
                    width,
                    height,
                    PlaneFormat::new(PlaneRole::R, SampleType::F32),
                )
                .expect("validated planar R dimensions"),
                PlaneView::from_samples(
                    &g,
                    width,
                    height,
                    PlaneFormat::new(PlaneRole::G, SampleType::F32),
                )
                .expect("validated planar G dimensions"),
                PlaneView::from_samples(
                    &b,
                    width,
                    height,
                    PlaneFormat::new(PlaneRole::B, SampleType::F32),
                )
                .expect("validated planar B dimensions"),
            ];
            let planar = PlanarView::new(width, height, &planes)
                .expect("validated planar RGB dimensions")
                .with_color_ref(&ColorSpace::LINEAR_SRGB)
                .with_range_override(SignalRange::Full);
            let view = FrameView::Planar(planar);
            f(&view)
        }
        InputFormatPreference::LinearRgbF32Packed => {
            let npix = checked_size_2d(w, h)?;
            let nfloats = checked_size_2d(npix, 3)?;
            let mut lin: Vec<f32> = try_with_capacity(nfloats, "zenpsy linear packed RGB")?;
            for &v in rgb {
                lin.push(linear_srgb::default::srgb_u8_to_linear(v));
            }
            let stride = checked_size_2d(w, 3 * core::mem::size_of::<f32>())?;
            let view = FrameView::Packed(
                PixelView::new(
                    bytemuck::cast_slice(&lin),
                    width,
                    height,
                    stride,
                    &RGBF32_LINEAR,
                )
                .expect("validated linear f32 packed dimensions"),
            );
            f(&view)
        }
        _ => {
            let stride = checked_size_2d(w, 3)?;
            let view = FrameView::Packed(
                PixelView::new(rgb, width, height, stride, &RGB8_SRGB)
                    .expect("validated RGB8 dimensions"),
            );
            f(&view)
        }
    }
}

/// Stack-only variant of [`with_metric_frame_view`] for a small `rw × rh` patch
/// (`rw * rh * 3 <= scratch_f32.len()`), performing zero heap allocations per probe.
pub(crate) fn with_patch_frame_view<T>(
    patch_rgb: &[u8],
    scratch_f32: &mut [f32],
    rw: u32,
    rh: u32,
    pref: InputFormatPreference,
    f: impl FnOnce(&FrameView<'_>) -> Result<T>,
) -> Result<T> {
    let npix = (rw as usize) * (rh as usize);
    let nvals = npix * 3;
    debug_assert_eq!(patch_rgb.len(), nvals);
    debug_assert!(scratch_f32.len() >= nvals);
    match pref {
        InputFormatPreference::LinearRgbF32Planar => {
            let (r_slice, rest) = scratch_f32[..nvals].split_at_mut(npix);
            let (g_slice, b_slice) = rest.split_at_mut(npix);
            for (i, px) in patch_rgb.as_chunks::<3>().0.iter().enumerate() {
                r_slice[i] = linear_srgb::default::srgb_u8_to_linear(px[0]);
                g_slice[i] = linear_srgb::default::srgb_u8_to_linear(px[1]);
                b_slice[i] = linear_srgb::default::srgb_u8_to_linear(px[2]);
            }
            let planes = [
                PlaneView::from_samples(
                    r_slice,
                    rw,
                    rh,
                    PlaneFormat::new(PlaneRole::R, SampleType::F32),
                )
                .expect("validated patch planar R"),
                PlaneView::from_samples(
                    g_slice,
                    rw,
                    rh,
                    PlaneFormat::new(PlaneRole::G, SampleType::F32),
                )
                .expect("validated patch planar G"),
                PlaneView::from_samples(
                    b_slice,
                    rw,
                    rh,
                    PlaneFormat::new(PlaneRole::B, SampleType::F32),
                )
                .expect("validated patch planar B"),
            ];
            let planar = PlanarView::new(rw, rh, &planes)
                .expect("validated patch planar RGB")
                .with_color_ref(&ColorSpace::LINEAR_SRGB)
                .with_range_override(SignalRange::Full);
            let view = FrameView::Planar(planar);
            f(&view)
        }
        InputFormatPreference::LinearRgbF32Packed => {
            let dst = &mut scratch_f32[..nvals];
            for (d, &s) in dst.iter_mut().zip(patch_rgb) {
                *d = linear_srgb::default::srgb_u8_to_linear(s);
            }
            let stride = (rw as usize) * 3 * core::mem::size_of::<f32>();
            let view = FrameView::Packed(
                PixelView::new(bytemuck::cast_slice(dst), rw, rh, stride, &RGBF32_LINEAR)
                    .expect("validated patch linear f32 packed"),
            );
            f(&view)
        }
        _ => {
            let stride = (rw as usize) * 3;
            let view = FrameView::Packed(
                PixelView::new(patch_rgb, rw, rh, stride, &RGB8_SRGB)
                    .expect("validated patch RGB8"),
            );
            f(&view)
        }
    }
}
