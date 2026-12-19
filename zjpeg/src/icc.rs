//! `--apply-icc`. zenjpeg returns the stored samples and the file's ICC
//! profile without colour management, so the CLI converts them itself with
//! zenpixels-convert, as any zenjpeg caller does.

use std::sync::Arc;

use anyhow::{Result, anyhow};
use zenjpeg::decoder::DecodeConfig;
use zenpixels::{AlphaMode, ColorSpace, PixelBuf, PixelFormat, RenderingIntent, SampleLayout};
use zenpixels_convert::{ConvertExt as _, ConvertPolicy, Lcms};

/// The RGB profile `--apply-icc` converts from, or `None` when the decoded
/// samples are already sRGB: no profile, or an XYB file (the decoder inverts
/// XYB to sRGB itself). Gray, CMYK and other profiles are refused: `--apply-icc`
/// strips the profile, so leaving their samples unconverted would relabel them.
pub fn source_profile(decoder: &DecodeConfig, data: &[u8]) -> Result<Option<Arc<[u8]>>> {
    let info = decoder
        .read_info(data)
        .map_err(|e| anyhow!("reading the ICC profile failed: {e}"))?;
    let Some(icc) = info.icc_profile().filter(|_| !info.is_xyb()) else {
        return Ok(None);
    };
    match icc.get(16..20) {
        Some(b"RGB ") => Ok(Some(Arc::from(icc))),
        space => Err(anyhow!(
            "--apply-icc converts RGB profiles; this file's profile describes {:?} data",
            space.map(String::from_utf8_lossy).unwrap_or_default()
        )),
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig};

    /// A 16x16 JPEG carrying a minimal profile whose data colour space is
    /// `space`.
    fn tagged(space: &[u8; 4]) -> Vec<u8> {
        let mut icc = vec![0u8; 512];
        icc[0..4].copy_from_slice(&512u32.to_be_bytes());
        icc[16..20].copy_from_slice(space);
        icc[36..40].copy_from_slice(b"acsp");
        EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
            .request()
            .icc_profile(&icc)
            .encode(&[rgb::RGB8::new(120, 80, 40); 16 * 16], 16, 16)
            .unwrap()
    }

    #[test]
    fn apply_icc_converts_rgb_profiles_and_refuses_others() {
        let decoder = DecodeConfig::new();
        let rgb = source_profile(&decoder, &tagged(b"RGB ")).unwrap();
        assert_eq!(rgb.as_deref().map(|p| &p[16..20]), Some(&b"RGB "[..]));
        for space in [b"GRAY", b"CMYK"] {
            let err = source_profile(&decoder, &tagged(space)).unwrap_err();
            let space = core::str::from_utf8(space).unwrap();
            assert!(err.to_string().contains(space), "{space}: {err}");
        }
        let plain = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
            .request()
            .encode(&[rgb::RGB8::new(120, 80, 40); 16 * 16], 16, 16)
            .unwrap();
        assert!(source_profile(&decoder, &plain).unwrap().is_none());
    }
}
