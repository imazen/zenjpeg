//! Integration tests for the layout pipeline module.
//!
//! Tests lossless path (DCT-domain transforms), lossy path (decode→resize→encode),
//! metadata preservation, and edge cases.

#![cfg(feature = "layout")]

use enough::Unstoppable;
use zenjpeg::decoder::Decoder;
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout};
use zenjpeg::layout::LayoutConfig;

/// Create a test JPEG with the given dimensions and a noise+patches pattern.
/// Uses LCG PRNG for reproducibility (not gradient — see CLAUDE.md benchmark rules).
fn make_test_jpeg(width: u32, height: u32) -> Vec<u8> {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter).progressive(true);
    let pixel_count = (width * height) as usize;
    let mut pixels = vec![0u8; pixel_count * 3];

    // LCG PRNG for reproducible noise
    let mut rng: u32 = 0x1234_5678;
    let next = |rng: &mut u32| -> u8 {
        *rng = rng.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (*rng >> 16) as u8
    };

    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) as usize * 3;
            // Noise base
            let r = next(&mut rng);
            let g = next(&mut rng);
            let b = next(&mut rng);

            // Patches: solid color blocks in some regions
            if x < width / 4 && y < height / 4 {
                pixels[idx] = 200;
                pixels[idx + 1] = 50;
                pixels[idx + 2] = 50;
            } else if x >= 3 * width / 4 && y >= 3 * height / 4 {
                pixels[idx] = 50;
                pixels[idx + 1] = 50;
                pixels[idx + 2] = 200;
            } else {
                pixels[idx] = r;
                pixels[idx + 1] = g;
                pixels[idx + 2] = b;
            }
        }
    }

    let mut encoder = config
        .request()
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    encoder.finish().unwrap()
}

/// Create a test JPEG with 4:4:4 subsampling (MCU = 8x8).
fn make_test_jpeg_444(width: u32, height: u32) -> Vec<u8> {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::None).progressive(true);
    let pixel_count = (width * height) as usize;
    let mut pixels = vec![128u8; pixel_count * 3];

    let mut rng: u32 = 0xDEAD_BEEF;
    let next = |rng: &mut u32| -> u8 {
        *rng = rng.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (*rng >> 16) as u8
    };

    for i in 0..pixel_count * 3 {
        pixels[i] = next(&mut rng);
    }

    let mut encoder = config
        .request()
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    encoder.finish().unwrap()
}

// =============================================================================
// Lossless path tests
// =============================================================================

#[test]
fn lossless_identity_returns_copy() {
    let jpeg = make_test_jpeg(64, 64);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless, "identity should use lossless path");
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);
    // Identity returns a copy of the input
    assert_eq!(result.data, jpeg);
}

#[test]
fn lossless_rotate_90() {
    // MCU-aligned for 4:2:0 (16x16 MCU)
    let jpeg = make_test_jpeg(64, 48);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .rotate_90()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless, "rotation-only should use lossless path");
    assert_eq!(result.width, 48, "rotate 90 swaps dimensions");
    assert_eq!(result.height, 64);
    assert_ne!(result.data, jpeg, "rotated data should differ");
}

#[test]
fn lossless_rotate_180() {
    let jpeg = make_test_jpeg(64, 64);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .rotate_180()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);
    assert_ne!(result.data, jpeg);
}

#[test]
fn lossless_rotate_270() {
    let jpeg = make_test_jpeg(64, 48);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .rotate_270()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.width, 48);
    assert_eq!(result.height, 64);
}

#[test]
fn lossless_flip_horizontal() {
    let jpeg = make_test_jpeg(64, 64);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .flip_h()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);
    assert_ne!(result.data, jpeg);
}

#[test]
fn lossless_flip_vertical() {
    let jpeg = make_test_jpeg(64, 64);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .flip_v()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);
}

#[test]
fn lossless_auto_orient_exif6() {
    // EXIF 6 = Rotate 90 CW
    let jpeg = make_test_jpeg(64, 48);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .auto_orient(6)
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.width, 48);
    assert_eq!(result.height, 64);
}

#[test]
fn lossless_auto_orient_exif1_is_noop() {
    // EXIF 1 = Normal (no transform needed)
    let jpeg = make_test_jpeg(64, 64);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .auto_orient(1)
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.data, jpeg, "EXIF 1 should return identical data");
}

#[test]
fn lossless_composed_rotations() {
    // Rotate90 + Rotate90 = Rotate180
    let jpeg = make_test_jpeg(64, 64);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .rotate_90()
        .rotate_90()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    // 90+90 = 180, no dimension swap
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);
}

#[test]
fn lossless_output_is_valid_jpeg() {
    let jpeg = make_test_jpeg(64, 48);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .rotate_90()
        .execute(&Unstoppable)
        .unwrap();

    // Verify the output can be decoded
    let decoded = Decoder::new().decode(&result.data, Unstoppable).unwrap();
    assert_eq!(decoded.width(), 48);
    assert_eq!(decoded.height(), 64);
}

// =============================================================================
// Lossy path tests
// =============================================================================

#[test]
fn lossy_fit_downscale() {
    let jpeg = make_test_jpeg(128, 128);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless, "resize should use lossy path");
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);

    // Verify output is valid JPEG
    let decoded = Decoder::new().decode(&result.data, Unstoppable).unwrap();
    assert_eq!(decoded.width(), 64);
    assert_eq!(decoded.height(), 64);
}

#[test]
fn lossy_fit_aspect_ratio_preserved() {
    // 128x64 → fit 64x64 → should produce 64x32 (preserve aspect ratio)
    let jpeg = make_test_jpeg(128, 64);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 32, "aspect ratio should be preserved");
}

#[test]
fn lossy_within_no_upscale() {
    // 64x64 → within 256x256 → should stay 64x64 (Within doesn't upscale)
    let jpeg = make_test_jpeg(64, 64);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .within(256, 256)
        .execute(&Unstoppable)
        .unwrap();

    // Goes through lossy path (conservative detection) but dimensions should match
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);
}

#[test]
fn lossy_within_downscale() {
    // 128x128 → within 64x64 → should produce 64x64
    let jpeg = make_test_jpeg(128, 128);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .within(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);
}

#[test]
fn lossy_orient_plus_resize() {
    // Rotate + resize should go through lossy path
    let jpeg = make_test_jpeg(128, 64);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .auto_orient(6) // Rotate 90
        .fit(32, 32)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    // After rotate 90: 64x128, then fit 32x32 → preserving aspect: 16x32 or 32x32 depending
    // on zenlayout's interpretation. Just verify it's valid and within bounds.
    assert!(result.width <= 32);
    assert!(result.height <= 32);

    let decoded = Decoder::new().decode(&result.data, Unstoppable).unwrap();
    assert_eq!(decoded.width(), result.width);
    assert_eq!(decoded.height(), result.height);
}

#[test]
fn lossy_output_smaller_than_input() {
    let jpeg = make_test_jpeg(128, 128);
    let original_size = jpeg.len();

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit(32, 32)
        .execute(&Unstoppable)
        .unwrap();

    // Smaller dimensions should generally produce smaller file
    assert!(
        result.data.len() < original_size,
        "32x32 should be smaller than 128x128: {} >= {}",
        result.data.len(),
        original_size
    );
}

// =============================================================================
// Edge cases
// =============================================================================

#[test]
fn small_image_lossless() {
    // Minimum reasonable size (8x8 = one MCU for 4:4:4)
    let jpeg = make_test_jpeg_444(8, 8);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .rotate_180()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.width, 8);
    assert_eq!(result.height, 8);
}

#[test]
fn small_image_lossy_resize() {
    let jpeg = make_test_jpeg(64, 64);
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit(16, 16)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 16);
    assert_eq!(result.height, 16);

    // Should produce valid JPEG
    let decoded = Decoder::new().decode(&result.data, Unstoppable).unwrap();
    assert_eq!(decoded.width(), 16);
}

#[test]
fn config_reuse_across_images() {
    let config = LayoutConfig::new(85.0_f32);

    let jpeg1 = make_test_jpeg(64, 64);
    let jpeg2 = make_test_jpeg(128, 128);

    let r1 = config
        .request(&jpeg1)
        .flip_h()
        .execute(&Unstoppable)
        .unwrap();
    let r2 = config
        .request(&jpeg2)
        .fit(32, 32)
        .execute(&Unstoppable)
        .unwrap();

    assert!(r1.lossless);
    assert!(!r2.lossless);
    assert_eq!(r1.width, 64);
    assert_eq!(r2.width, 32);
}

#[test]
fn custom_filter() {
    let jpeg = make_test_jpeg(128, 128);
    let result = LayoutConfig::new(85.0_f32)
        .with_filter(zenresize::Filter::Lanczos)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);
}

#[test]
fn custom_subsampling_444() {
    let jpeg = make_test_jpeg(128, 128);
    let result = LayoutConfig::new(85.0_f32)
        .with_subsampling(ChromaSubsampling::None)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);

    // Verify output decodes
    Decoder::new().decode(&result.data, Unstoppable).unwrap();
}

#[test]
fn non_progressive_output() {
    let jpeg = make_test_jpeg(128, 128);
    let result = LayoutConfig::new(85.0_f32)
        .with_progressive(false)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert_eq!(result.width, 64);
    Decoder::new().decode(&result.data, Unstoppable).unwrap();
}

// =============================================================================
// Lossless roundtrip consistency
// =============================================================================

#[test]
fn lossless_rotate_roundtrip() {
    // Rotate 90 four times should produce identical coefficients
    // (though re-optimized Huffman tables may differ in size)
    let jpeg = make_test_jpeg(64, 64);

    let r1 = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .rotate_90()
        .execute(&Unstoppable)
        .unwrap();
    let r2 = LayoutConfig::new(85.0_f32)
        .request(&r1.data)
        .rotate_90()
        .execute(&Unstoppable)
        .unwrap();
    let r3 = LayoutConfig::new(85.0_f32)
        .request(&r2.data)
        .rotate_90()
        .execute(&Unstoppable)
        .unwrap();
    let r4 = LayoutConfig::new(85.0_f32)
        .request(&r3.data)
        .rotate_90()
        .execute(&Unstoppable)
        .unwrap();

    // After 4 rotations, should have same dimensions
    assert_eq!(r4.width, 64);
    assert_eq!(r4.height, 64);

    // Decode both and compare pixel values (should be near-identical
    // since all transforms are lossless DCT-domain)
    let orig = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
    let round = Decoder::new().decode(&r4.data, Unstoppable).unwrap();

    let orig_px = orig.into_pixels_u8().unwrap();
    let round_px = round.into_pixels_u8().unwrap();
    assert_eq!(orig_px.len(), round_px.len());

    // Max pixel difference should be 0 (true lossless)
    let max_diff: u8 = orig_px
        .iter()
        .zip(round_px.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(max_diff, 0, "4x rotate 90 should be pixel-perfect lossless");
}

#[test]
fn lossless_flip_roundtrip() {
    // flip_h twice should return identical output
    let jpeg = make_test_jpeg(64, 64);

    let r1 = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .flip_h()
        .execute(&Unstoppable)
        .unwrap();
    let r2 = LayoutConfig::new(85.0_f32)
        .request(&r1.data)
        .flip_h()
        .execute(&Unstoppable)
        .unwrap();

    let orig = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
    let round = Decoder::new().decode(&r2.data, Unstoppable).unwrap();

    let orig_px = orig.into_pixels_u8().unwrap();
    let round_px = round.into_pixels_u8().unwrap();

    let max_diff: u8 = orig_px
        .iter()
        .zip(round_px.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_diff, 0,
        "double flip_h should be pixel-perfect lossless"
    );
}

// =============================================================================
// UltraHDR gain map preservation tests
// =============================================================================

/// UltraHDR XMP metadata for test images.
const ULTRAHDR_XMP: &str = r#"<?xpacket begin='' id='W5M0MpCehiHzreSzNTczkc9d'?>
<x:xmpmeta xmlns:x='adobe:ns:meta/'>
  <rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>
    <rdf:Description rdf:about=''
      xmlns:hdrgm='http://ns.adobe.com/hdr-gain-map/1.0/'
      hdrgm:Version='1.0'
      hdrgm:GainMapMax='4.0'/>
  </rdf:RDF>
</x:xmpmeta>
<?xpacket end='w'?>"#;

/// Create a fake UltraHDR JPEG: primary (with gain map XMP) + gain map JPEG appended after EOI.
fn make_ultrahdr_jpeg(primary_w: u32, primary_h: u32, gainmap_w: u32, gainmap_h: u32) -> Vec<u8> {
    make_ultrahdr_jpeg_with(
        primary_w,
        primary_h,
        gainmap_w,
        gainmap_h,
        ChromaSubsampling::Quarter,
    )
}

/// [`make_ultrahdr_jpeg`] with the gain map's chroma subsampling chosen.
fn make_ultrahdr_jpeg_with(
    primary_w: u32,
    primary_h: u32,
    gainmap_w: u32,
    gainmap_h: u32,
    gainmap_subsampling: ChromaSubsampling,
) -> Vec<u8> {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter).progressive(true);

    // Encode primary with UltraHDR XMP
    let primary_pixels = make_noise_pixels(primary_w, primary_h, 0x1234_5678);
    let mut primary_encoder = config
        .request()
        .xmp(ULTRAHDR_XMP.as_bytes())
        .encode_from_bytes(primary_w, primary_h, PixelLayout::Rgb8Srgb)
        .unwrap();
    primary_encoder
        .push_packed(&primary_pixels, Unstoppable)
        .unwrap();
    let primary_jpeg = primary_encoder.finish().unwrap();

    // Encode gain map (grayscale-like, but RGB for simplicity)
    let gm_pixels = make_noise_pixels(gainmap_w, gainmap_h, 0xDEAD_BEEF);
    let gm_config = EncoderConfig::ycbcr(75.0, gainmap_subsampling);
    let mut gm_encoder = gm_config
        .request()
        .encode_from_bytes(gainmap_w, gainmap_h, PixelLayout::Rgb8Srgb)
        .unwrap();
    gm_encoder.push_packed(&gm_pixels, Unstoppable).unwrap();
    let gm_jpeg = gm_encoder.finish().unwrap();

    // Concatenate: primary + gain map (simple UltraHDR structure)
    let mut ultrahdr = primary_jpeg;
    ultrahdr.extend_from_slice(&gm_jpeg);
    ultrahdr
}

/// Generate noise pixel data for test images.
fn make_noise_pixels(width: u32, height: u32, seed: u32) -> Vec<u8> {
    let pixel_count = (width * height) as usize;
    let mut pixels = vec![0u8; pixel_count * 3];
    let mut rng = seed;
    let next = |rng: &mut u32| -> u8 {
        *rng = rng.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (*rng >> 16) as u8
    };
    for p in pixels.iter_mut() {
        *p = next(&mut rng);
    }
    pixels
}

#[test]
fn ultrahdr_lossless_identity_preserves_gainmap() {
    let ultrahdr = make_ultrahdr_jpeg(64, 64, 32, 32);

    let result = LayoutConfig::new(85.0_f32)
        .request(&ultrahdr)
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);

    // The output should still contain the gain map (secondary JPEG after EOI)
    // Identity lossless returns a copy, which includes the appended gain map
    assert_eq!(
        result.data, ultrahdr,
        "identity should preserve the entire stream"
    );
}

/// The gain map is 4:4:4 (8x8 MCUs, like the grayscale gain maps cameras
/// write), so a 180-degree rotation of its 32x24 grid needs no trimming; the
/// 4:2:0 case is `ultrahdr_lossless_rotate_rejects_partial_gainmap_blocks`.
#[test]
fn ultrahdr_lossless_rotate_preserves_gainmap() {
    let ultrahdr = make_ultrahdr_jpeg_with(64, 48, 32, 24, ChromaSubsampling::None);

    let result = LayoutConfig::new(85.0_f32)
        .request(&ultrahdr)
        .rotate_180()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 48);

    // Output should be larger than just the primary (gain map appended)
    // Verify the output contains a secondary JPEG by checking for two SOI markers
    let soi_count = result
        .data
        .windows(2)
        .filter(|w| w[0] == 0xFF && w[1] == 0xD8)
        .count();
    assert!(
        soi_count >= 2,
        "output should contain at least 2 JPEG streams (primary + gain map), got {soi_count}"
    );

    // The output should be decodable as a regular JPEG (just the primary)
    let decoded = Decoder::new().decode(&result.data, Unstoppable).unwrap();
    assert_eq!(decoded.width(), 64);
    assert_eq!(decoded.height(), 48);
}

/// A 4:2:0 32x24 gain map would lose its bottom 8 rows to a lossless
/// 180-degree rotation (16x16 MCUs) while the 64x48 primary loses none. The
/// default edge handling refuses rather than drop or misregister it (#204);
/// main trimmed the gain map silently.
#[test]
fn ultrahdr_lossless_rotate_rejects_partial_gainmap_blocks() {
    let ultrahdr = make_ultrahdr_jpeg(64, 48, 32, 24);
    let result = LayoutConfig::new(85.0_f32)
        .request(&ultrahdr)
        .rotate_180()
        .execute(&Unstoppable);
    let Err(err) = result else {
        panic!("a partial-block gain map must not be trimmed");
    };
    assert!(
        matches!(err.kind(), zenjpeg::decoder::ErrorKind::InvalidConfig(_)),
        "{err:?}"
    );
}

#[test]
fn ultrahdr_lossy_resize_preserves_gainmap() {
    let ultrahdr = make_ultrahdr_jpeg(128, 128, 64, 64);

    let result = LayoutConfig::new(85.0_f32)
        .request(&ultrahdr)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);

    // Output should contain the resized gain map (two SOI markers)
    let soi_count = result
        .data
        .windows(2)
        .filter(|w| w[0] == 0xFF && w[1] == 0xD8)
        .count();
    assert!(
        soi_count >= 2,
        "lossy resize should preserve gain map: got {soi_count} SOI markers"
    );

    // Primary should be decodable at target dimensions
    let decoded = Decoder::new().decode(&result.data, Unstoppable).unwrap();
    assert_eq!(decoded.width(), 64);
    assert_eq!(decoded.height(), 64);
}

/// Real Ultra HDR files for the lossy gain-map tests (`ultrahdr` feature).
#[cfg(feature = "ultrahdr")]
mod lossy_gain_map {
    use super::*;
    use ultrahdr_core::pixel_buffer_from_vec;
    use zenjpeg::decoder::GainMapHandling;
    use zenjpeg::ultrahdr::{
        GainMapConfig, GainMapEncodingFormat, UhdrColorGamut, UhdrColorTransfer, UhdrPixelFormat,
        UltraHdrExtras, compute_gainmap, encode_ultrahdr_luma, encode_with_gainmap_format,
    };

    /// `w`x`h` linear HDR with `boost(x, y)` as its level.
    fn hdr(w: u32, h: u32, boost: impl Fn(u32, u32) -> f32) -> ultrahdr_core::PixelBuffer {
        let mut d = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let v = boost(x, y);
                for c in [v, v, v, 1.0f32] {
                    d.extend_from_slice(&c.to_le_bytes());
                }
            }
        }
        pixel_buffer_from_vec(
            d,
            w,
            h,
            UhdrPixelFormat::RGBAF32,
            UhdrColorGamut::Bt709,
            UhdrColorTransfer::Linear,
        )
        .unwrap()
    }

    /// The gain map's mean code value over each half: rows (`vertical`) or
    /// columns.
    fn gain_map_halves(jpeg: &[u8], vertical: bool) -> (f64, f64) {
        let d = Decoder::new()
            .gain_map(GainMapHandling::PreserveRaw)
            .decode(jpeg, Unstoppable)
            .unwrap();
        let map = d.gain_map().expect("gain map").jpeg();
        let g = Decoder::new().decode(map, Unstoppable).unwrap();
        let (w, h) = (g.width() as usize, g.height() as usize);
        let px = g.pixels_u8().unwrap();
        let bpp = px.len() / (w * h);
        let (mut a, mut b, mut na, mut nb) = (0.0, 0.0, 0.0, 0.0);
        for y in 0..h {
            for x in 0..w {
                let v = f64::from(px[(y * w + x) * bpp]);
                if (vertical && y < h / 2) || (!vertical && x < w / 2) {
                    a += v;
                    na += 1.0;
                } else {
                    b += v;
                    nb += 1.0;
                }
            }
        }
        (a / na, b / nb)
    }

    #[test]
    fn gain_map_follows_the_primary_rotation_and_crop() {
        // The left half is boosted. The lossy path resized the map to the
        // output's proportions but neither rotated nor cropped it.
        let src = encode_ultrahdr_luma(&hdr(64, 32, |x, y| {
            let level = if x < 32 { 4.0 } else { 0.25 };
            level * (1.0 + 0.05 * (((x * 7 + y * 13) % 5) as f32 - 2.0))
        }))
        .unwrap();
        let (left, right) = gain_map_halves(&src, false);
        assert!(left > right + 50.0, "{left} {right}");
        let cfg = LayoutConfig::new(85.0_f32);

        // Rotate 90° clockwise (lossy, with a resize): left becomes top.
        let out = cfg
            .request(&src)
            .rotate_90()
            .fit(16, 32)
            .execute(&Unstoppable)
            .unwrap();
        assert!(!out.lossless);
        let (top, bottom) = gain_map_halves(&out.data, true);
        assert!(top > bottom + 50.0, "top {top} bottom {bottom}");

        // Keep the right half: the map keeps only the low boost.
        let out = cfg
            .request(&src)
            .crop(32, 0, 32, 32)
            .fit(16, 16)
            .execute(&Unstoppable)
            .unwrap();
        let (l, r) = gain_map_halves(&out.data, false);
        assert!(l < left - 50.0 && r < left - 50.0, "cropped map {l} {r}");
    }

    #[test]
    fn gain_map_values_survive_a_downscale() {
        // A checkerboard map (4-pixel HDR cells, one gain-map pixel each at
        // the luma path's 1/4 scale). Resizing it in linear-light sRGB moved
        // its mean from 110 to 143 code values.
        let src = encode_ultrahdr_luma(&hdr(64, 64, |x, y| {
            if (x / 4 + y / 4) % 2 == 0 { 4.0 } else { 0.25 }
        }))
        .unwrap();
        let (a, b) = gain_map_halves(&src, false);
        let out = LayoutConfig::new(95.0_f32)
            .request(&src)
            .fit(32, 32)
            .execute(&Unstoppable)
            .unwrap();
        let (c, d) = gain_map_halves(&out.data, false);
        let (before, after) = ((a + b) / 2.0, (c + d) / 2.0);
        assert!((after - before).abs() < 6.0, "mean {before} -> {after}");
    }

    fn files() -> Vec<(GainMapEncodingFormat, Vec<u8>)> {
        let h = hdr(64, 64, |x, y| if (x + y) % 16 < 8 { 3.0 } else { 0.5 });
        let s = {
            let mut d = Vec::new();
            for y in 0..64u32 {
                for x in 0..64u32 {
                    let v = if (x + y) % 16 < 8 { 230 } else { 60 };
                    d.extend_from_slice(&[v, v, v, 255]);
                }
            }
            pixel_buffer_from_vec(
                d,
                64,
                64,
                UhdrPixelFormat::RGBA8,
                UhdrColorGamut::Bt709,
                UhdrColorTransfer::Srgb,
            )
            .unwrap()
        };
        let (gm, meta) = compute_gainmap(&h, &s, &GainMapConfig::default(), &Unstoppable).unwrap();
        [
            GainMapEncodingFormat::Xmp,
            GainMapEncodingFormat::Iso21496,
            GainMapEncodingFormat::Both,
        ]
        .into_iter()
        .map(|f| {
            let jpeg = encode_with_gainmap_format(
                &s,
                &gm,
                &meta,
                &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
                75.0,
                f,
                Unstoppable,
            )
            .unwrap();
            (f, jpeg)
        })
        .collect()
    }

    fn iso_records(jpeg: &[u8]) -> usize {
        jpeg.windows(zenmeta::gainmap::ISO_21496_1_URN.len())
            .filter(|w| *w == zenmeta::gainmap::ISO_21496_1_URN)
            .count()
    }

    #[test]
    fn every_metadata_format_keeps_its_gain_map_and_records() {
        // An ISO-only map was not detected (only hdrgm XMP was), so the
        // output had no gain map; the ISO records of the other formats were
        // dropped too.
        for (format, src) in files() {
            let out = LayoutConfig::new(85.0_f32)
                .request(&src)
                .fit(32, 32)
                .execute(&Unstoppable)
                .unwrap();
            assert!(!out.lossless);
            let d = Decoder::new().decode(&out.data, Unstoppable).unwrap();
            let extras = d.extras().unwrap();
            assert!(extras.gainmap().is_some(), "{format:?}: gain map dropped");
            assert_eq!(iso_records(&out.data), iso_records(&src), "{format:?}");
            let source = Decoder::new().decode(&src, Unstoppable).unwrap();
            let (want, _) = source
                .extras()
                .unwrap()
                .ultrahdr_metadata()
                .unwrap()
                .unwrap();
            let (got, _) = extras.ultrahdr_metadata().unwrap().unwrap();
            assert_eq!(got, want, "{format:?}: gain parameters changed");
        }
    }

    #[test]
    fn the_directory_points_at_the_new_gain_map() {
        // The primary's GContainer directory kept the source map's
        // Item:Length after the map was re-encoded.
        for (format, src) in files() {
            if format == GainMapEncodingFormat::Iso21496 {
                continue; // no XMP
            }
            let out = LayoutConfig::new(85.0_f32)
                .request(&src)
                .fit(32, 32)
                .execute(&Unstoppable)
                .unwrap();
            let streams = zenjpeg::container::find_jpeg_boundaries(&out.data);
            assert_eq!(streams.len(), 2, "{format:?}");
            let map_len = streams[1].end - streams[1].start;
            let d = Decoder::new().decode(&out.data, Unstoppable).unwrap();
            let xmp = d.extras().unwrap().xmp().unwrap().to_string();
            let items = zenjpeg::container::parse_xmp_full(&xmp).1;
            let lengths: Vec<_> = items.iter().filter_map(|i| i.length).collect();
            assert_eq!(lengths, vec![map_len], "{format:?}");
        }
    }
}

#[test]
fn non_ultrahdr_jpeg_unchanged_by_gainmap_detection() {
    // Regular JPEG without gain map XMP should work exactly as before
    let jpeg = make_test_jpeg(64, 64);

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .rotate_180()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);

    // Should have exactly one SOI (no gain map appended)
    let soi_count = result
        .data
        .windows(2)
        .filter(|w| w[0] == 0xFF && w[1] == 0xD8)
        .count();
    assert_eq!(soi_count, 1, "non-UltraHDR should have exactly 1 SOI");
}

// =============================================================================
// Metadata preservation tests
// =============================================================================

/// Create a test JPEG with EXIF orientation metadata.
fn make_test_jpeg_with_exif(width: u32, height: u32, orientation: u8) -> Vec<u8> {
    use zenjpeg::encoder::{Exif, Orientation};

    let orient = match orientation {
        1 => Orientation::Normal,
        2 => Orientation::FlipHorizontal,
        3 => Orientation::Rotate180,
        4 => Orientation::FlipVertical,
        5 => Orientation::Transpose,
        6 => Orientation::Rotate90,
        7 => Orientation::Transverse,
        8 => Orientation::Rotate270,
        _ => Orientation::Normal,
    };

    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter).progressive(true);
    let pixels = make_noise_pixels(width, height, 0xABCD_EF01);

    let mut encoder = config
        .request()
        .exif(Exif::build().orientation(orient))
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    encoder.finish().unwrap()
}

/// Create a test JPEG with an ICC profile.
fn make_test_jpeg_with_icc(width: u32, height: u32) -> Vec<u8> {
    // Minimal ICC profile: just enough bytes to round-trip as APP2 data.
    // Real ICC profiles are 500+ bytes; this 128-byte stub is structurally valid enough
    // for the encoder to embed and the decoder to extract.
    let mut icc = vec![0u8; 128];
    icc[0..4].copy_from_slice(&128u32.to_be_bytes()); // Profile size
    icc[36..40].copy_from_slice(b"acsp"); // Profile signature
    icc[12..16].copy_from_slice(b"mntr"); // Device class: monitor
    icc[16..20].copy_from_slice(b"RGB "); // Color space: RGB
    icc[20..24].copy_from_slice(b"XYZ "); // PCS: XYZ

    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter).progressive(true);
    let pixels = make_noise_pixels(width, height, 0x1111_2222);

    let mut encoder = config
        .request()
        .icc_profile(&icc)
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    encoder.finish().unwrap()
}

/// Create a test JPEG with XMP metadata.
fn make_test_jpeg_with_xmp(width: u32, height: u32) -> Vec<u8> {
    let xmp = r#"<?xpacket begin='' id='W5M0MpCehiHzreSzNTczkc9d'?>
<x:xmpmeta xmlns:x='adobe:ns:meta/'>
  <rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>
    <rdf:Description rdf:about='' xmlns:dc='http://purl.org/dc/elements/1.1/'>
      <dc:creator>test</dc:creator>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
<?xpacket end='w'?>"#;

    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter).progressive(true);
    let pixels = make_noise_pixels(width, height, 0x3333_4444);

    let mut encoder = config
        .request()
        .xmp(xmp.as_bytes())
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    encoder.finish().unwrap()
}

/// Create a grayscale test JPEG.
fn make_test_jpeg_gray(width: u32, height: u32) -> Vec<u8> {
    let config = EncoderConfig::grayscale(85.0).progressive(true);
    let pixel_count = (width * height) as usize;
    let mut pixels = vec![0u8; pixel_count];

    let mut rng: u32 = 0x5555_6666;
    let next = |rng: &mut u32| -> u8 {
        *rng = rng.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        (*rng >> 16) as u8
    };
    for p in pixels.iter_mut() {
        *p = next(&mut rng);
    }

    let mut encoder = config
        .request()
        .encode_from_bytes(width, height, PixelLayout::Gray8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    encoder.finish().unwrap()
}

/// Create a progressive 4:2:0 test JPEG (same as make_test_jpeg but explicitly named).
fn make_test_jpeg_progressive(width: u32, height: u32) -> Vec<u8> {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter).progressive(true);
    let pixels = make_noise_pixels(width, height, 0x7777_8888);

    let mut encoder = config
        .request()
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    encoder.finish().unwrap()
}

/// Read EXIF orientation from output JPEG bytes.
fn read_exif_orientation(jpeg_data: &[u8]) -> Option<u8> {
    let info = zenjpeg::decoder::DecodeConfig::new()
        .read_info(jpeg_data)
        .ok()?;
    let exif = info.exif()?;
    zenjpeg::lossless::parse_exif_orientation(exif)
}

#[test]
fn metadata_icc_preserved_through_lossy() {
    let jpeg = make_test_jpeg_with_icc(128, 128);

    // Verify source has ICC
    let src_info = zenjpeg::decoder::DecodeConfig::new()
        .read_info(&jpeg)
        .unwrap();
    assert!(src_info.icc_profile().is_some(), "source should have ICC");

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);

    // Verify output has ICC
    let out_info = zenjpeg::decoder::DecodeConfig::new()
        .read_info(&result.data)
        .unwrap();
    assert!(
        out_info.icc_profile().is_some(),
        "ICC profile should be preserved through lossy resize"
    );
}

#[test]
fn metadata_xmp_preserved_through_lossy() {
    let jpeg = make_test_jpeg_with_xmp(128, 128);

    // Verify source has XMP
    let src_info = zenjpeg::decoder::DecodeConfig::new()
        .read_info(&jpeg)
        .unwrap();
    assert!(src_info.xmp().is_some(), "source should have XMP");

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);

    // Verify output has XMP
    let out_info = zenjpeg::decoder::DecodeConfig::new()
        .read_info(&result.data)
        .unwrap();
    assert!(
        out_info.xmp().is_some(),
        "XMP metadata should be preserved through lossy resize"
    );
}

#[test]
fn metadata_exif_orientation_reset_after_lossy_orient() {
    // Create JPEG with EXIF orientation 6 (Rotate 90)
    let jpeg = make_test_jpeg_with_exif(128, 64, 6);

    // Verify source has orientation 6
    assert_eq!(read_exif_orientation(&jpeg), Some(6));

    // Apply auto_orient (reads EXIF 6 → Rotate90) + resize (forces lossy path)
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .auto_orient(6)
        .fit(32, 32)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);

    // After orient+resize, EXIF orientation should be reset to 1
    let out_orient = read_exif_orientation(&result.data);
    assert_eq!(
        out_orient,
        Some(1),
        "EXIF orientation should be 1 after lossy orient, got {:?}",
        out_orient
    );
}

#[test]
fn metadata_exif_preserved_without_orient() {
    // Create JPEG with EXIF orientation 3 (Rotate 180)
    let jpeg = make_test_jpeg_with_exif(128, 128, 3);

    // Resize only, no orient command
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);

    // Without orient commands, EXIF should be preserved as-is
    let out_orient = read_exif_orientation(&result.data);
    assert_eq!(
        out_orient,
        Some(3),
        "EXIF should be unchanged without orient commands, got {:?}",
        out_orient
    );
}

// =============================================================================
// Progressive input tests
// =============================================================================

#[test]
fn progressive_input_lossless_identity() {
    let jpeg = make_test_jpeg_progressive(64, 64);

    // Verify it's progressive
    let info = zenjpeg::decoder::DecodeConfig::new()
        .read_info(&jpeg)
        .unwrap();
    assert_eq!(
        info.mode(),
        zenjpeg::types::JpegMode::Progressive,
        "test JPEG should be progressive"
    );

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.data, jpeg);
}

#[test]
fn progressive_input_lossy_resize() {
    let jpeg = make_test_jpeg_progressive(128, 128);

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);

    // Verify output is decodable
    Decoder::new().decode(&result.data, Unstoppable).unwrap();
}

// =============================================================================
// 4:4:4 input tests
// =============================================================================

#[test]
fn input_444_lossless_rotate() {
    // 4:4:4 has 8x8 MCU — dimensions divisible by 8 are MCU-aligned
    let jpeg = make_test_jpeg_444(64, 48);

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .rotate_90()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.width, 48);
    assert_eq!(result.height, 64);
}

#[test]
fn input_444_lossy_resize() {
    let jpeg = make_test_jpeg_444(128, 128);

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);

    Decoder::new().decode(&result.data, Unstoppable).unwrap();
}

// =============================================================================
// FitCrop constraint test
// =============================================================================

#[test]
fn lossy_fit_crop() {
    // 128x64 with fit_crop 64x64 should produce exact 64x64
    let jpeg = make_test_jpeg(128, 64);

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit_crop(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 64, "fit_crop should produce exact width");
    assert_eq!(result.height, 64, "fit_crop should produce exact height");

    Decoder::new().decode(&result.data, Unstoppable).unwrap();
}

// =============================================================================
// All 8 EXIF orientations (lossless path)
// =============================================================================

#[test]
fn lossless_all_exif_orientations() {
    // MCU-aligned for 4:2:0: 64x48 (both divisible by 16)
    for exif in 1..=8u8 {
        let jpeg = make_test_jpeg(64, 48);

        let result = LayoutConfig::new(85.0_f32)
            .request(&jpeg)
            .auto_orient(exif)
            .execute(&Unstoppable)
            .unwrap();

        assert!(result.lossless, "EXIF {exif} should use lossless path");

        // Orientations 5-8 swap dimensions (transpose-based)
        let swaps = matches!(exif, 5..=8);
        let (expected_w, expected_h) = if swaps { (48, 64) } else { (64, 48) };

        assert_eq!(
            result.width, expected_w,
            "EXIF {exif}: expected width {expected_w}, got {}",
            result.width
        );
        assert_eq!(
            result.height, expected_h,
            "EXIF {exif}: expected height {expected_h}, got {}",
            result.height
        );

        // Verify output is valid JPEG
        let decoded = Decoder::new().decode(&result.data, Unstoppable).unwrap();
        assert_eq!(decoded.width(), expected_w);
        assert_eq!(decoded.height(), expected_h);
    }
}

// =============================================================================
// Grayscale tests
// =============================================================================

#[test]
fn grayscale_input_lossless() {
    let jpeg = make_test_jpeg_gray(64, 64);

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .rotate_180()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);
}

#[test]
fn grayscale_input_lossy_resize() {
    let jpeg = make_test_jpeg_gray(128, 128);

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);

    Decoder::new().decode(&result.data, Unstoppable).unwrap();
}

// =============================================================================
// Auto-optimize tests
// =============================================================================

#[test]
fn auto_optimize_produces_valid_jpeg() {
    let jpeg = make_test_jpeg(128, 128);

    // auto_optimize defaults to true
    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 64);

    Decoder::new().decode(&result.data, Unstoppable).unwrap();
}

#[test]
fn auto_optimize_off_produces_valid_jpeg() {
    let jpeg = make_test_jpeg(128, 128);

    let result = LayoutConfig::new(85.0_f32)
        .with_auto_optimize(false)
        .request(&jpeg)
        .fit(64, 64)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 64);

    Decoder::new().decode(&result.data, Unstoppable).unwrap();
}

// =============================================================================
// Edge cases
// =============================================================================

#[test]
fn non_mcu_aligned_lossless_with_trim() {
    // 70x50 is not divisible by 16 (4:2:0 MCU size)
    // With TrimPartialBlocks, lossless transform should trim to MCU boundary
    let jpeg = make_test_jpeg(80, 48);

    let result = LayoutConfig::new(85.0_f32)
        .with_edge_handling(zenjpeg::layout::EdgeHandling::TrimPartialBlocks)
        .request(&jpeg)
        .rotate_180()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    // 80 and 48 are both divisible by 16, so no trimming needed
    assert_eq!(result.width, 80);
    assert_eq!(result.height, 48);

    // Now test with actually non-aligned dimensions (4:4:4, MCU=8)
    let jpeg_444 = make_test_jpeg_444(70, 50);

    let result_444 = LayoutConfig::new(85.0_f32)
        .with_edge_handling(zenjpeg::layout::EdgeHandling::TrimPartialBlocks)
        .request(&jpeg_444)
        .rotate_180()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result_444.lossless);
    // 70 → trim to 64 (nearest 8), 50 → trim to 48
    // Rotate180 doesn't swap dimensions
    let decoded = Decoder::new()
        .decode(&result_444.data, Unstoppable)
        .unwrap();
    // Just verify it's valid — exact trim dimensions depend on MCU alignment logic
    assert!(decoded.width() <= 70);
    assert!(decoded.height() <= 50);
}

#[test]
fn upscale_via_fit() {
    // fit() CAN upscale (unlike within())
    let jpeg = make_test_jpeg(64, 64);

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .fit(256, 256)
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 256, "fit should upscale to target");
    assert_eq!(result.height, 256);

    Decoder::new().decode(&result.data, Unstoppable).unwrap();
}

// =============================================================================
// optimize_for_decode tests
// =============================================================================

/// Check if JPEG bytes use baseline sequential (SOF0 marker = 0xFFC0).
fn is_baseline_jpeg(jpeg_data: &[u8]) -> bool {
    // Look for SOF markers: 0xFFC0 = baseline, 0xFFC2 = progressive
    let mut i = 0;
    while i + 1 < jpeg_data.len() {
        if jpeg_data[i] == 0xFF {
            match jpeg_data[i + 1] {
                0xC0 => return true,  // SOF0 = baseline
                0xC2 => return false, // SOF2 = progressive
                _ => {}
            }
        }
        i += 1;
    }
    false // No SOF found
}

/// Check if JPEG bytes contain a DRI (Define Restart Interval) marker.
fn has_dri_marker(jpeg_data: &[u8]) -> bool {
    // DRI = 0xFFDD
    jpeg_data.windows(2).any(|w| w[0] == 0xFF && w[1] == 0xDD)
}

/// Create a baseline sequential test JPEG.
#[allow(dead_code)]
fn make_test_jpeg_baseline(width: u32, height: u32) -> Vec<u8> {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .restart_mcu_rows(0);
    let pixels = make_noise_pixels(width, height, 0x9999_AAAA);

    let mut encoder = config
        .request()
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    encoder.finish().unwrap()
}

#[test]
fn decode_fast_lossless_identity_progressive_to_baseline() {
    // Progressive input → optimize_for_decode → should output baseline with DRI
    let jpeg = make_test_jpeg_progressive(64, 64);
    assert!(!is_baseline_jpeg(&jpeg), "input should be progressive");

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless, "identity restructure is lossless");
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);
    assert!(
        is_baseline_jpeg(&result.data),
        "optimize_for_decode should convert to baseline"
    );
    assert!(
        has_dri_marker(&result.data),
        "optimize_for_decode should add DRI markers"
    );

    // Verify output decodes correctly
    let decoded = Decoder::new().decode(&result.data, Unstoppable).unwrap();
    assert_eq!(decoded.width(), 64);
    assert_eq!(decoded.height(), 64);
}

#[test]
fn decode_fast_lossless_transform_progressive_to_baseline() {
    // Progressive + rotate → optimize_for_decode → baseline with DRI + rotated
    let jpeg = make_test_jpeg_progressive(64, 48);
    assert!(!is_baseline_jpeg(&jpeg), "input should be progressive");

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .rotate_90()
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless, "rotate + restructure is lossless");
    assert_eq!(result.width, 48, "rotate 90 swaps dimensions");
    assert_eq!(result.height, 64);
    assert!(
        is_baseline_jpeg(&result.data),
        "should be baseline after optimize_for_decode"
    );
    assert!(has_dri_marker(&result.data), "should have DRI markers");

    let decoded = Decoder::new().decode(&result.data, Unstoppable).unwrap();
    assert_eq!(decoded.width(), 48);
    assert_eq!(decoded.height(), 64);
}

#[test]
fn decode_fast_lossy_forces_baseline() {
    // Lossy path + optimize_for_decode → should force baseline output
    let jpeg = make_test_jpeg_progressive(128, 128);

    let result = LayoutConfig::new(85.0_f32)
        .with_progressive(true) // Config says progressive, but decode_fast overrides
        .request(&jpeg)
        .fit(64, 64)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();

    assert!(!result.lossless);
    assert_eq!(result.width, 64);
    assert_eq!(result.height, 64);
    assert!(
        is_baseline_jpeg(&result.data),
        "optimize_for_decode should force baseline on lossy path"
    );
    // Encoder defaults to restart_mcu_rows=4, so DRI should be present
    assert!(
        has_dri_marker(&result.data),
        "lossy path with default config should have DRI"
    );

    Decoder::new().decode(&result.data, Unstoppable).unwrap();
}

#[test]
fn decode_fast_baseline_input_adds_dri() {
    // Large baseline without DRI → optimize_for_decode → should add DRI.
    // Uses >= 512x512 since smaller images skip DRI (parallel doesn't help).
    let jpeg = make_large_baseline_no_dri(512, 512);
    assert!(is_baseline_jpeg(&jpeg), "input should already be baseline");
    assert!(!has_dri_marker(&jpeg), "input should have no DRI");

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless, "identity restructure is lossless");
    assert!(is_baseline_jpeg(&result.data));
    assert!(
        has_dri_marker(&result.data),
        "optimize_for_decode should add DRI to large baseline input"
    );

    Decoder::new().decode(&result.data, Unstoppable).unwrap();
}

#[test]
fn decode_fast_pixel_identical_to_normal_lossless() {
    // Restructure should be pixel-identical to normal decode
    let jpeg = make_test_jpeg_progressive(64, 64);

    let normal = Decoder::new().decode(&jpeg, Unstoppable).unwrap();

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();

    let restructured = Decoder::new().decode(&result.data, Unstoppable).unwrap();

    let normal_px = normal.into_pixels_u8().unwrap();
    let restruct_px = restructured.into_pixels_u8().unwrap();
    assert_eq!(normal_px.len(), restruct_px.len());

    let max_diff: u8 = normal_px
        .iter()
        .zip(restruct_px.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_diff, 0,
        "restructured output should be pixel-identical to original"
    );
}

#[test]
fn decode_fast_auto_orients_mcu_aligned() {
    // MCU-aligned 4:2:0 (64x48, both divisible by 16) with EXIF 6 (Rotate90)
    // optimize_for_decode should auto-apply orientation AND reset EXIF to 1
    let jpeg = make_test_jpeg_with_exif(64, 48, 6);
    assert_eq!(read_exif_orientation(&jpeg), Some(6));

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless, "orient-only should be lossless");
    // EXIF 6 = Rotate90 → dimensions swapped
    assert_eq!(result.width, 48, "should be rotated: width = old height");
    assert_eq!(result.height, 64, "should be rotated: height = old width");
    assert!(is_baseline_jpeg(&result.data), "should be baseline");
    assert!(has_dri_marker(&result.data), "should have DRI");

    // EXIF orientation should be reset to 1
    let out_orient = read_exif_orientation(&result.data);
    assert_eq!(
        out_orient,
        Some(1),
        "EXIF should be reset to 1 after auto-orient, got {:?}",
        out_orient
    );
}

#[test]
fn decode_fast_skips_orient_non_mcu_aligned() {
    // Non-MCU-aligned 4:4:4 (70x50, not divisible by 8) with EXIF 6 (Rotate90)
    // Rotate90 needs height % mcu_h == 0. For 4:4:4, mcu_h=8, 50%8=2 → NOT safe.
    // optimize_for_decode should skip orientation but still restructure.
    // Create a 4:4:4 JPEG with EXIF orientation 6
    let config_444 = EncoderConfig::ycbcr(85.0, ChromaSubsampling::None).progressive(true);
    let pixels = make_noise_pixels(70, 50, 0xBBCC_DDEE);
    let mut encoder = config_444
        .request()
        .exif(zenjpeg::encoder::Exif::build().orientation(zenjpeg::encoder::Orientation::Rotate90))
        .encode_from_bytes(70, 50, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    let jpeg = encoder.finish().unwrap();

    assert_eq!(read_exif_orientation(&jpeg), Some(6));

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();

    assert!(
        result.lossless,
        "should still use lossless path (no resize)"
    );
    // Dimensions should NOT be swapped — orientation was skipped
    assert_eq!(result.width, 70, "should NOT be rotated (non-MCU-aligned)");
    assert_eq!(result.height, 50);
    assert!(is_baseline_jpeg(&result.data), "should still be baseline");
    assert!(has_dri_marker(&result.data), "should still have DRI");

    // EXIF should still be 6 (not reset, since orient wasn't applied)
    let out_orient = read_exif_orientation(&result.data);
    assert_eq!(
        out_orient,
        Some(6),
        "EXIF should remain 6 when orient was skipped, got {:?}",
        out_orient
    );
}

#[test]
fn decode_fast_auto_orient_flip_h_non_mcu_width() {
    // EXIF 2 = FlipHorizontal. For 4:2:0 (MCU=16), width must be divisible by 16.
    // 80x64: width=80 (80%16=0) → safe
    let jpeg_aligned = make_test_jpeg_with_exif(80, 64, 2);
    let result_aligned = LayoutConfig::new(85.0_f32)
        .request(&jpeg_aligned)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();
    assert!(result_aligned.lossless);
    // FlipH applied → EXIF should be 1
    assert_eq!(read_exif_orientation(&result_aligned.data), Some(1));

    // 72x64: width=72 (72%16=8) → NOT safe for flip_h
    let jpeg_unaligned = make_test_jpeg_with_exif(72, 64, 2);
    let result_unaligned = LayoutConfig::new(85.0_f32)
        .request(&jpeg_unaligned)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();
    assert!(result_unaligned.lossless);
    // FlipH skipped → EXIF should remain 2
    assert_eq!(read_exif_orientation(&result_unaligned.data), Some(2));
}

#[test]
fn decode_fast_auto_orient_transpose_always_safe() {
    // EXIF 5 = Transpose. Transpose NEVER trims, so should always apply.
    // Use non-MCU-aligned dimensions to prove it works
    let config_444 = EncoderConfig::ycbcr(85.0, ChromaSubsampling::None).progressive(true);
    let pixels = make_noise_pixels(70, 50, 0x1122_3344);
    let mut encoder = config_444
        .request()
        .exif(zenjpeg::encoder::Exif::build().orientation(zenjpeg::encoder::Orientation::Transpose))
        .encode_from_bytes(70, 50, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    let jpeg = encoder.finish().unwrap();

    assert_eq!(read_exif_orientation(&jpeg), Some(5));

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    // Transpose swaps dimensions
    assert_eq!(result.width, 50);
    assert_eq!(result.height, 70);
    // EXIF should be reset
    assert_eq!(read_exif_orientation(&result.data), Some(1));
}

#[test]
fn decode_fast_does_not_duplicate_explicit_orient() {
    // User explicitly calls .auto_orient(6) AND .optimize_for_decode()
    // Should NOT inject a second orient command
    let jpeg = make_test_jpeg_with_exif(64, 48, 6);

    let result = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .auto_orient(6)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(result.width, 48, "should be rotated");
    assert_eq!(result.height, 64);
    assert!(is_baseline_jpeg(&result.data));
}

#[test]
fn decode_fast_already_optimized_skips_restructure() {
    // If the input is already baseline with MCU-row-aligned DRI and no transform
    // needed, optimize_for_decode should return the input unchanged.
    let jpeg = make_test_jpeg_progressive(64, 64);

    // First pass: convert progressive → baseline+DRI (EveryMcuRows(4))
    let first = LayoutConfig::new(85.0_f32)
        .request(&jpeg)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();
    assert!(is_baseline_jpeg(&first.data));
    assert!(has_dri_marker(&first.data));

    // Second pass: already baseline+DRI, no transform → should return byte-identical
    let second = LayoutConfig::new(85.0_f32)
        .request(&first.data)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();
    assert!(second.lossless);
    assert_eq!(
        second.data, first.data,
        "already-optimized input should be returned unchanged"
    );
}

#[test]
fn decode_fast_small_baseline_no_dri_skips_restructure() {
    // Small baseline JPEG (< 512x512) without DRI should early-exit —
    // parallel decode doesn't help for small images.
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .restart_mcu_rows(0);
    let pixels = make_noise_pixels(64, 64, 0xDEAD_1234);
    let mut encoder = config
        .request()
        .encode_from_bytes(64, 64, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    let baseline_no_dri = encoder.finish().unwrap();

    assert!(is_baseline_jpeg(&baseline_no_dri));
    assert!(!has_dri_marker(&baseline_no_dri));

    let result = LayoutConfig::new(85.0_f32)
        .request(&baseline_no_dri)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert_eq!(
        result.data, baseline_no_dri,
        "small baseline without DRI should be returned unchanged"
    );
}

/// Create a large baseline JPEG without DRI for testing restructure on big images.
fn make_large_baseline_no_dri(width: u32, height: u32) -> Vec<u8> {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .restart_mcu_rows(0);
    let pixels = make_noise_pixels(width, height, 0xBEEF_CAFE);
    let mut encoder = config
        .request()
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    encoder.finish().unwrap()
}

#[test]
fn decode_fast_large_baseline_no_dri_restructures() {
    // Large baseline JPEG (>= 512x512) without DRI must be restructured
    // to add MCU-row-aligned DRI for parallel decode.
    let baseline_no_dri = make_large_baseline_no_dri(512, 512);

    assert!(is_baseline_jpeg(&baseline_no_dri));
    assert!(!has_dri_marker(&baseline_no_dri));

    let result = LayoutConfig::new(85.0_f32)
        .request(&baseline_no_dri)
        .optimize_for_decode()
        .execute(&Unstoppable)
        .unwrap();

    assert!(result.lossless);
    assert!(is_baseline_jpeg(&result.data));
    assert!(has_dri_marker(&result.data), "should now have DRI");
    assert_ne!(
        result.data, baseline_no_dri,
        "large baseline without DRI should be restructured"
    );
}

#[test]
fn subsampling_field_populated() {
    // Verify the new subsampling field in JpegInfo works
    let jpeg_420 = make_test_jpeg(64, 64);
    let info_420 = zenjpeg::decoder::DecodeConfig::new()
        .read_info(&jpeg_420)
        .unwrap();
    assert_eq!(
        info_420.subsampling(),
        zenjpeg::types::Subsampling::S420,
        "4:2:0 JPEG should report S420"
    );

    let jpeg_444 = make_test_jpeg_444(64, 64);
    let info_444 = zenjpeg::decoder::DecodeConfig::new()
        .read_info(&jpeg_444)
        .unwrap();
    assert_eq!(
        info_444.subsampling(),
        zenjpeg::types::Subsampling::S444,
        "4:4:4 JPEG should report S444"
    );
}
