//! `--apply-icc`. zenjpeg returns the stored samples and the file's ICC
//! profile without colour management, so the CLI converts them itself with
//! zenpixels-convert, as any zenjpeg caller does.

use std::sync::Arc;

use anyhow::{Result, anyhow};
use zenjpeg::decoder::DecodeConfig;
use zenpixels::{AlphaMode, ColorSpace, PixelBuf, PixelFormat, RenderingIntent, SampleLayout};
use zenpixels_convert::{ConvertExt as _, ConvertPolicy, Lcms};

/// The RGB profile `--apply-icc` converts from, or `None` when the decoded
/// samples are already sRGB: no profile, a non-RGB profile, or an XYB file
/// (the decoder inverts XYB to sRGB itself).
pub fn source_profile(decoder: &DecodeConfig, data: &[u8]) -> Result<Option<Arc<[u8]>>> {
    let info = decoder
        .read_info(data)
        .map_err(|e| anyhow!("reading the ICC profile failed: {e}"))?;
    Ok(info
        .icc_profile()
        .filter(|icc| !info.is_xyb() && icc.get(16..20) == Some(b"RGB "))
        .map(Arc::from))
}

/// Packed RGB8 samples described by `icc`, converted to sRGB.
pub fn rgb8_to_srgb(pixels: &[u8], width: u32, height: u32, icc: &Arc<[u8]>) -> Result<Vec<u8>> {
    convert(
        pixels,
        (width, height),
        SampleLayout::RGB8,
        icc,
        &PixelFormat::RGB8_SRGB,
    )
}

/// Packed RGB f32 samples, still encoded with the profile's transfer curve
/// and described by `icc`, converted to linear-light sRGB.
pub fn rgbf32_to_linear_srgb(
    pixels: &[f32],
    width: u32,
    height: u32,
    icc: &Arc<[u8]>,
) -> Result<Vec<f32>> {
    let bytes = convert(
        bytemuck::cast_slice(pixels),
        (width, height),
        SampleLayout::RGBF32,
        icc,
        &PixelFormat::RGBF32_LINEAR,
    )?;
    Ok(bytemuck::pod_collect_to_vec(&bytes))
}

fn convert(
    bytes: &[u8],
    (width, height): (u32, u32),
    layout: SampleLayout,
    icc: &Arc<[u8]>,
    target: &PixelFormat,
) -> Result<Vec<u8>> {
    let color = ColorSpace::icc(
        icc.clone(),
        3,
        AlphaMode::None,
        RenderingIntent::RelativeColorimetric,
    );
    let source = PixelFormat::new(layout, color).map_err(|e| anyhow!("ICC source: {e}"))?;
    let pixels = PixelBuf::from_bytes(bytes.to_vec(), width, height, source)
        .map_err(|e| anyhow!("ICC source pixels: {e}"))?;
    let policy = ConvertPolicy::codec_fit().with_cms(Arc::new(Lcms));
    let converted = pixels
        .convert_to(target, &policy)
        .map_err(|e| anyhow!("ICC conversion: {e}"))?;
    let mut out = Vec::with_capacity(bytes.len());
    for y in 0..height {
        out.extend_from_slice(converted.row(y));
    }
    Ok(out)
}
