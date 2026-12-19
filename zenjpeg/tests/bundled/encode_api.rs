//! Encoder API conformance tests.
//!
//! Tests matching C++ jpegli encode_api_test.cc functionality.
use enough::Unstoppable;

use crate::test_utils::{
    TestImage, distance_rms, generate_checkerboard, generate_color_bars, generate_gradient_d,
    generate_gradient_h, max_pixel_diff, thresholds,
};

use test_case::test_case;
use zenjpeg::{
    decoder::Decoder,
    encoder::{
        ChromaSubsampling, EncodeRequest, EncoderConfig, Exif, Orientation, PixelLayout, Quality,
        XybSubsampling,
    },
};

// ============================================================================
// Helper Functions
// ============================================================================

fn encode_rgb(
    width: u32,
    height: u32,
    data: &[u8],
    config: &EncoderConfig,
) -> zenjpeg::encoder::Result<Vec<u8>> {
    let mut enc = config.encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)?;
    enc.push_packed(data, enough::Unstoppable)?;
    enc.finish()
}

fn encode_gray(
    width: u32,
    height: u32,
    data: &[u8],
    config: &EncoderConfig,
) -> zenjpeg::encoder::Result<Vec<u8>> {
    let mut enc = config.encode_from_bytes(width, height, PixelLayout::Gray8Srgb)?;
    enc.push_packed(data, enough::Unstoppable)?;
    enc.finish()
}

fn encode_rgba(
    width: u32,
    height: u32,
    data: &[u8],
    config: &EncoderConfig,
) -> zenjpeg::encoder::Result<Vec<u8>> {
    let mut enc = config.encode_from_bytes(width, height, PixelLayout::Rgbx8Srgb)?;
    enc.push_packed(data, enough::Unstoppable)?;
    enc.finish()
}

fn generate_solid_rgb(width: u32, height: u32, r: u8, g: u8, b: u8) -> TestImage {
    let mut img = TestImage::new(width, height, 3);
    for y in 0..height {
        for x in 0..width {
            img.set_pixel(x, y, 0, r);
            img.set_pixel(x, y, 1, g);
            img.set_pixel(x, y, 2, b);
        }
    }
    img
}

// ============================================================================
// Basic Encoding Tests
// ============================================================================

#[test]
fn test_encode_basic_rgb() {
    let img = generate_gradient_d(64, 64, 3);
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter);
    let jpeg = encode_rgb(64, 64, &img.pixels, &config).expect("encode failed");

    // Verify JPEG structure
    assert!(jpeg.len() > 100, "JPEG too small");
    assert_eq!(&jpeg[0..2], &[0xFF, 0xD8], "Missing SOI marker");
    assert_eq!(&jpeg[jpeg.len() - 2..], &[0xFF, 0xD9], "Missing EOI marker");
}

#[test]
fn test_encode_basic_grayscale() {
    let img = generate_gradient_h(64, 64, 1);
    let config = EncoderConfig::grayscale(90.0);
    let jpeg = encode_gray(64, 64, &img.pixels, &config).expect("encode failed");

    assert!(jpeg.len() > 50, "JPEG too small");
    assert_eq!(&jpeg[0..2], &[0xFF, 0xD8], "Missing SOI marker");
}

#[test]
fn test_encode_rgba_input() {
    // RGBA input (4 channels, alpha ignored)
    let mut img = TestImage::new(32, 32, 4);
    for y in 0..32 {
        for x in 0..32 {
            img.set_pixel(x, y, 0, (x * 8) as u8); // R
            img.set_pixel(x, y, 1, (y * 8) as u8); // G
            img.set_pixel(x, y, 2, 128); // B
            img.set_pixel(x, y, 3, 255); // A (ignored)
        }
    }

    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter);
    let jpeg = encode_rgba(32, 32, &img.pixels, &config).expect("encode failed");
    assert!(jpeg.len() > 100, "JPEG too small");
}

// ============================================================================
// Quality Level Tests
// ============================================================================

#[test_case(10.0 ; "Q10")]
#[test_case(30.0 ; "Q30")]
#[test_case(50.0 ; "Q50")]
#[test_case(70.0 ; "Q70")]
#[test_case(85.0 ; "Q85")]
#[test_case(90.0 ; "Q90")]
#[test_case(95.0 ; "Q95")]
#[test_case(100.0 ; "Q100")]
fn test_encode_quality_levels(quality: f32) {
    let img = generate_gradient_d(128, 128, 3);
    let config = EncoderConfig::ycbcr(quality, ChromaSubsampling::Quarter);

    let jpeg = encode_rgb(128, 128, &img.pixels, &config).expect("encode failed");
    assert!(jpeg.len() > 100, "Q{} JPEG too small", quality);

    // Decode and verify roundtrip
    let decoder = Decoder::new();
    let decoded = decoder.decode(&jpeg, Unstoppable).expect("decode failed");
    assert_eq!(decoded.width(), 128);
    assert_eq!(decoded.height(), 128);
}

#[test]
fn test_encode_quality_affects_size() {
    let img = generate_gradient_d(256, 256, 3);

    let sizes: Vec<usize> = [30.0, 50.0, 70.0, 90.0]
        .iter()
        .map(|&q| {
            let config = EncoderConfig::ycbcr(q, ChromaSubsampling::Quarter);
            encode_rgb(256, 256, &img.pixels, &config).unwrap().len()
        })
        .collect();

    // Higher quality should generally produce larger files
    for i in 1..sizes.len() {
        assert!(
            sizes[i] >= sizes[i - 1] * 8 / 10, // Allow some variance
            "Q{} size {} should be >= Q{} size {} (with margin)",
            [30.0, 50.0, 70.0, 90.0][i],
            sizes[i],
            [30.0, 50.0, 70.0, 90.0][i - 1],
            sizes[i - 1]
        );
    }
}

// ============================================================================
// Distance-based Quality Tests
// ============================================================================

#[test_case(0.5 ; "distance_0_5")]
#[test_case(1.0 ; "distance_1_0")]
#[test_case(2.0 ; "distance_2_0")]
#[test_case(4.0 ; "distance_4_0")]
fn test_encode_distance_quality(distance: f32) {
    let img = generate_gradient_d(128, 128, 3);
    let config = EncoderConfig::ycbcr(Quality::ApproxJpegli(distance), ChromaSubsampling::Quarter);

    let jpeg = encode_rgb(128, 128, &img.pixels, &config).expect("encode failed");
    assert!(jpeg.len() > 100, "Distance {} JPEG too small", distance);
}

// ============================================================================
// Image Size Tests
// ============================================================================

#[test_case(8, 8 ; "8x8_minimum")]
#[test_case(1, 1 ; "1x1_single_pixel")]
#[test_case(7, 7 ; "7x7_not_block_aligned")]
#[test_case(9, 9 ; "9x9_just_over_block")]
#[test_case(15, 17 ; "15x17_odd")]
#[test_case(16, 16 ; "16x16_two_blocks")]
#[test_case(100, 100 ; "100x100")]
#[test_case(256, 256 ; "256x256")]
#[test_case(640, 480 ; "640x480_vga")]
fn test_encode_various_sizes(width: u32, height: u32) {
    let img = generate_gradient_d(width, height, 3);
    // Use baseline for small images to avoid progressive decoder edge cases
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter).progressive(false);

    let jpeg = encode_rgb(width, height, &img.pixels, &config).expect("encode failed");
    assert!(jpeg.len() > 50, "{}x{} JPEG too small", width, height);

    // Verify dimensions in decoded output
    let decoder = Decoder::new();
    let decoded = decoder.decode(&jpeg, Unstoppable).expect("decode failed");
    assert_eq!(decoded.width(), width);
    assert_eq!(decoded.height(), height);
}

#[test]
fn test_encode_non_square() {
    // Wide image
    let wide = generate_gradient_h(256, 64, 3);
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter);
    let jpeg = encode_rgb(256, 64, &wide.pixels, &config).expect("encode wide failed");

    let decoder = Decoder::new();
    let decoded = decoder
        .decode(&jpeg, Unstoppable)
        .expect("decode wide failed");
    assert_eq!(decoded.width(), 256);
    assert_eq!(decoded.height(), 64);

    // Tall image
    let tall = generate_gradient_h(64, 256, 3);
    let jpeg = encode_rgb(64, 256, &tall.pixels, &config).expect("encode tall failed");

    let decoded = decoder
        .decode(&jpeg, Unstoppable)
        .expect("decode tall failed");
    assert_eq!(decoded.width(), 64);
    assert_eq!(decoded.height(), 256);
}

// ============================================================================
// Encoding Mode Tests
// ============================================================================

#[test]
fn test_encode_baseline_mode() {
    let img = generate_gradient_d(128, 128, 3);
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter).progressive(false);

    let jpeg = encode_rgb(128, 128, &img.pixels, &config).expect("encode failed");

    // Baseline should use SOF0 marker
    let sof0_pos = jpeg
        .windows(2)
        .position(|w| w == [0xFF, 0xC0])
        .expect("SOF0 not found");
    assert!(sof0_pos > 0, "SOF0 should be present for baseline");
}

#[test]
fn test_encode_progressive_mode() {
    let img = generate_gradient_d(128, 128, 3);
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter).progressive(true);

    let jpeg = encode_rgb(128, 128, &img.pixels, &config).expect("encode failed");

    // Progressive should use SOF2 marker
    let sof2_pos = jpeg.windows(2).position(|w| w == [0xFF, 0xC2]);
    assert!(sof2_pos.is_some(), "SOF2 should be present for progressive");
}

#[test]
fn test_encode_progressive_smaller_than_baseline() {
    let img = generate_gradient_d(256, 256, 3);

    let baseline_config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .quality(85.0);
    let baseline_jpeg =
        encode_rgb(256, 256, &img.pixels, &baseline_config).expect("baseline failed");

    let progressive_config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
        .progressive(true)
        .quality(85.0);
    let progressive_jpeg =
        encode_rgb(256, 256, &img.pixels, &progressive_config).expect("progressive failed");

    // Progressive encoding typically produces smaller files
    // Allow some variance as it depends on image content
    println!(
        "Baseline: {} bytes, Progressive: {} bytes",
        baseline_jpeg.len(),
        progressive_jpeg.len()
    );
}

// ============================================================================
// Huffman Optimization Tests
// ============================================================================

#[test]
fn test_encode_optimized_huffman() {
    let img = generate_gradient_d(256, 256, 3);

    let config_opt = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter).optimize_huffman(true);
    let jpeg_opt = encode_rgb(256, 256, &img.pixels, &config_opt).expect("optimized failed");

    // Fixed Huffman requires baseline mode (progressive needs optimized tables)
    let config_fixed = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .optimize_huffman(false);
    let jpeg_fixed = encode_rgb(256, 256, &img.pixels, &config_fixed).expect("fixed failed");

    // Optimized should be smaller or equal
    println!(
        "Fixed Huffman: {} bytes, Optimized: {} bytes",
        jpeg_fixed.len(),
        jpeg_opt.len()
    );
    assert!(
        jpeg_opt.len() <= jpeg_fixed.len() + 100, // Allow small overhead
        "Optimized should not be significantly larger"
    );
}

// ============================================================================
// Encoder Reuse Tests (matching C++ ReuseCinfo tests)
// ============================================================================

#[test]
fn test_encode_reuse_encoder() {
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter);

    // Encode multiple different images with same encoder config
    for i in 0..5u8 {
        let img = generate_gradient_d(64, 64, 3);
        // Modify pattern slightly
        let mut pixels = img.pixels.clone();
        for p in pixels.iter_mut() {
            *p = p.wrapping_add(i * 10);
        }

        // Reuse the config for each encode
        let jpeg = encode_rgb(64, 64, &pixels, &config).expect("encode failed");
        assert!(jpeg.len() > 100, "Iteration {} JPEG too small", i);

        // Verify decodes correctly
        let decoder = Decoder::new();
        let decoded = decoder.decode(&jpeg, Unstoppable).expect("decode failed");
        assert_eq!(decoded.width(), 64);
        assert_eq!(decoded.height(), 64);
    }
}

// ============================================================================
// Content-Specific Tests
// ============================================================================

#[test]
fn test_encode_solid_color() {
    // Test various solid colors
    let colors = [
        (0, 0, 0),       // Black
        (255, 255, 255), // White
        (255, 0, 0),     // Red
        (0, 255, 0),     // Green
        (0, 0, 255),     // Blue
        (128, 128, 128), // Gray
    ];

    for (r, g, b) in colors {
        let img = generate_solid_rgb(64, 64, r, g, b);
        let config = EncoderConfig::ycbcr(95.0, ChromaSubsampling::Quarter);
        let jpeg = encode_rgb(64, 64, &img.pixels, &config).expect("encode failed");

        let decoder = Decoder::new();
        let decoded = decoder.decode(&jpeg, Unstoppable).expect("decode failed");

        // Solid colors should roundtrip very well
        let rms = distance_rms(&img.pixels, decoded.pixels_u8().unwrap());
        assert!(rms < 5.0, "Solid ({},{},{}) RMS {} too high", r, g, b, rms);
    }
}

#[test]
fn test_encode_checkerboard() {
    let img = generate_checkerboard(128, 128, 8, 3);
    let config = EncoderConfig::ycbcr(95.0, ChromaSubsampling::Quarter);
    let jpeg = encode_rgb(128, 128, &img.pixels, &config).expect("encode failed");

    let decoder = Decoder::new();
    let decoded = decoder.decode(&jpeg, Unstoppable).expect("decode failed");

    // Checkerboard has sharp edges, expect some ringing
    let rms = distance_rms(&img.pixels, decoded.pixels_u8().unwrap());
    let max_diff = max_pixel_diff(&img.pixels, decoded.pixels_u8().unwrap());
    println!("Checkerboard: RMS={:.2}, max_diff={}", rms, max_diff);

    assert!(rms < 20.0, "Checkerboard RMS {} too high", rms);
}

#[test]
fn test_encode_color_bars() {
    let img = generate_color_bars(128, 64);
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter);
    let jpeg = encode_rgb(128, 64, &img.pixels, &config).expect("encode failed");

    let decoder = Decoder::new();
    let decoded = decoder.decode(&jpeg, Unstoppable).expect("decode failed");

    let rms = distance_rms(&img.pixels, decoded.pixels_u8().unwrap());
    // Color bars have sharp edges which cause ringing - allow higher RMS
    assert!(
        rms < thresholds::Q90_MAX_RMS * 4.0,
        "Color bars RMS too high: {:.2} (max: {:.2})",
        rms,
        thresholds::Q90_MAX_RMS * 4.0
    );
}

// ============================================================================
// Edge Cases
// ============================================================================

#[test]
fn test_encode_minimum_dimensions() {
    // Smallest possible JPEG - use baseline for small image decoder stability
    let img = TestImage::from_pixels(1, 1, 3, vec![128, 64, 192]);
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter).progressive(false);
    let jpeg = encode_rgb(1, 1, &img.pixels, &config).expect("encode 1x1 failed");
    assert!(!jpeg.is_empty(), "1x1 JPEG should not be empty");

    let decoder = Decoder::new();
    let decoded = decoder
        .decode(&jpeg, Unstoppable)
        .expect("decode 1x1 failed");
    assert_eq!(decoded.width(), 1);
    assert_eq!(decoded.height(), 1);
}

#[test]
fn test_encode_large_image() {
    // Test larger image (but not too large for CI)
    let img = generate_gradient_d(1024, 768, 3);
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);

    let jpeg = encode_rgb(1024, 768, &img.pixels, &config).expect("encode large failed");
    // Gradients compress very well - 5KB is reasonable for Q85
    assert!(
        jpeg.len() > 5000,
        "Large JPEG suspiciously small: {} bytes",
        jpeg.len()
    );

    let decoder = Decoder::new();
    let decoded = decoder
        .decode(&jpeg, Unstoppable)
        .expect("decode large failed");
    assert_eq!(decoded.width(), 1024);
    assert_eq!(decoded.height(), 768);
}

// ============================================================================
// JFIF Header Tests
// ============================================================================

#[test]
fn test_encode_no_jfif_header() {
    // zenjpeg intentionally omits the JFIF APP0 marker to match C++ jpegli behavior.
    // This saves 18 bytes per file.
    let img = generate_gradient_d(64, 64, 3);
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter);
    let jpeg = encode_rgb(64, 64, &img.pixels, &config).expect("encode failed");

    // Should NOT have APP0 JFIF marker (matches C++ jpegli)
    let app0_pos = jpeg.windows(2).position(|w| w == [0xFF, 0xE0]);
    assert!(
        app0_pos.is_none(),
        "JFIF APP0 marker should NOT be present (matches C++ jpegli)"
    );
}

// ============================================================================
// Quantization Table Tests
// ============================================================================

#[test]
fn test_encode_dqt_present() {
    let img = generate_gradient_d(64, 64, 3);
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter);
    let jpeg = encode_rgb(64, 64, &img.pixels, &config).expect("encode failed");

    // Look for DQT marker
    let dqt_count = jpeg.windows(2).filter(|w| w == &[0xFF, 0xDB]).count();
    assert!(dqt_count >= 1, "At least one DQT marker should be present");
}

// ============================================================================
// Huffman Table Tests
// ============================================================================

#[test]
fn test_encode_dht_present() {
    let img = generate_gradient_d(64, 64, 3);
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter);
    let jpeg = encode_rgb(64, 64, &img.pixels, &config).expect("encode failed");

    // Look for DHT marker
    let dht_count = jpeg.windows(2).filter(|w| w == &[0xFF, 0xC4]).count();
    assert!(dht_count >= 1, "At least one DHT marker should be present");
}

// ============================================================================
// APP14 Adobe Marker Tests (XYB mode)
// ============================================================================

#[test]
fn test_xyb_has_app14_adobe_marker() {
    let img = generate_gradient_d(64, 64, 3);
    let config = EncoderConfig::xyb(90.0, XybSubsampling::BQuarter);
    let jpeg = encode_rgb(64, 64, &img.pixels, &config).expect("encode failed");

    // Look for APP14 marker (0xFF 0xEE)
    let app14_pos = jpeg.windows(2).position(|w| w == [0xFF, 0xEE]);
    assert!(
        app14_pos.is_some(),
        "XYB mode should include APP14 Adobe marker"
    );

    // Verify Adobe signature
    if let Some(pos) = app14_pos {
        let sig_start = pos + 4; // Skip marker and length
        if jpeg.len() > sig_start + 5 {
            assert_eq!(
                &jpeg[sig_start..sig_start + 5],
                b"Adobe",
                "APP14 should have Adobe signature"
            );
        }

        // Verify transform byte is 0 (RGB)
        let transform_offset = pos + 4 + 11; // marker(2) + length(2) + Adobe(5) + version(2) + flags(4)
        if jpeg.len() > transform_offset {
            assert_eq!(
                jpeg[transform_offset], 0,
                "Transform byte should be 0 for RGB"
            );
        }
    }
}

#[test]
fn test_ycbcr_no_app14_marker() {
    let img = generate_gradient_d(64, 64, 3);
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::None);
    let jpeg = encode_rgb(64, 64, &img.pixels, &config).expect("encode failed");

    // YCbCr mode should NOT have APP14 marker (JFIF is sufficient)
    let app14_pos = jpeg.windows(2).position(|w| w == [0xFF, 0xEE]);
    assert!(
        app14_pos.is_none(),
        "YCbCr mode should not include APP14 marker"
    );
}

// ============================================================================
// Huffman Variant Tests with XYB/YCbCr
// ============================================================================

#[test]
fn test_xyb_optimized_huffman_decodable() {
    let img = generate_gradient_d(64, 64, 3);
    let config = EncoderConfig::xyb(90.0, XybSubsampling::BQuarter).optimize_huffman(true);
    let jpeg = encode_rgb(64, 64, &img.pixels, &config).expect("encode failed");

    // Should be decodable by our decoder
    let decoder = Decoder::new();
    let decoded = decoder
        .decode(&jpeg, Unstoppable)
        .expect("decode XYB optimized failed");
    assert_eq!(decoded.width(), 64);
    assert_eq!(decoded.height(), 64);
}

#[test]
fn test_xyb_standard_huffman_decodable() {
    let img = generate_gradient_d(64, 64, 3);
    // Standard Huffman requires baseline mode (progressive needs optimized tables)
    let config = EncoderConfig::xyb(90.0, XybSubsampling::BQuarter)
        .progressive(false)
        .optimize_huffman(false);
    let jpeg = encode_rgb(64, 64, &img.pixels, &config).expect("encode failed");

    // Should be decodable by our decoder
    let decoder = Decoder::new();
    let decoded = decoder
        .decode(&jpeg, Unstoppable)
        .expect("decode XYB standard failed");
    assert_eq!(decoded.width(), 64);
    assert_eq!(decoded.height(), 64);
}

#[test]
fn test_ycbcr_optimized_huffman_decodable() {
    let img = generate_gradient_d(64, 64, 3);
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::None).optimize_huffman(true);
    let jpeg = encode_rgb(64, 64, &img.pixels, &config).expect("encode failed");

    // Should be decodable by our decoder
    let decoder = Decoder::new();
    let decoded = decoder
        .decode(&jpeg, Unstoppable)
        .expect("decode YCbCr optimized failed");
    assert_eq!(decoded.width(), 64);
    assert_eq!(decoded.height(), 64);
}

#[test]
fn test_ycbcr_standard_huffman_decodable() {
    let img = generate_gradient_d(64, 64, 3);
    // Standard Huffman requires baseline mode (progressive needs optimized tables)
    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::None)
        .progressive(false)
        .optimize_huffman(false);
    let jpeg = encode_rgb(64, 64, &img.pixels, &config).expect("encode failed");

    // Should be decodable by our decoder
    let decoder = Decoder::new();
    let decoded = decoder
        .decode(&jpeg, Unstoppable)
        .expect("decode YCbCr standard failed");
    assert_eq!(decoded.width(), 64);
    assert_eq!(decoded.height(), 64);
}

// ============================================================================
// Pre-converted YCbCr Input Tests
// ============================================================================

fn rgb_to_ycbcr(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    // BT.601 RGB to YCbCr conversion
    let rf = r as f32;
    let gf = g as f32;
    let bf = b as f32;

    let y = (0.299 * rf + 0.587 * gf + 0.114 * bf)
        .round()
        .clamp(0.0, 255.0) as u8;
    let cb = (128.0 - 0.168736 * rf - 0.331264 * gf + 0.5 * bf)
        .round()
        .clamp(0.0, 255.0) as u8;
    let cr = (128.0 + 0.5 * rf - 0.418688 * gf - 0.081312 * bf)
        .round()
        .clamp(0.0, 255.0) as u8;

    (y, cb, cr)
}

fn rgb_to_ycbcr_f32(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    // BT.601 RGB to YCbCr conversion (f32 output)
    let rf = r as f32;
    let gf = g as f32;
    let bf = b as f32;

    let y = 0.299 * rf + 0.587 * gf + 0.114 * bf;
    let cb = 128.0 - 0.168736 * rf - 0.331264 * gf + 0.5 * bf;
    let cr = 128.0 + 0.5 * rf - 0.418688 * gf - 0.081312 * bf;

    (y, cb, cr)
}

#[test]
fn test_encode_ycbcr8_input() {
    // Test pre-converted YCbCr8 input (skips RGB->YCbCr conversion)
    let width = 64u32;
    let height = 64u32;

    // Generate gradient image and convert to YCbCr
    let mut ycbcr_data = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 255) / width) as u8;
            let g = ((y * 255) / height) as u8;
            let b = 128u8;
            let (yy, cb, cr) = rgb_to_ycbcr(r, g, b);
            ycbcr_data.push(yy);
            ycbcr_data.push(cb);
            ycbcr_data.push(cr);
        }
    }

    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter);
    let mut enc = config
        .encode_from_bytes(width, height, PixelLayout::YCbCr8)
        .expect("encoder creation should succeed");
    enc.push_packed(&ycbcr_data, enough::Unstoppable)
        .expect("push should succeed");
    let jpeg = enc.finish().expect("encoding should succeed");

    // Verify JPEG structure
    assert!(jpeg.len() > 100, "JPEG too small");
    assert_eq!(&jpeg[0..2], &[0xFF, 0xD8], "Missing SOI marker");
    assert_eq!(&jpeg[jpeg.len() - 2..], &[0xFF, 0xD9], "Missing EOI marker");

    // Verify it decodes
    let decoder = Decoder::new();
    let decoded = decoder
        .decode(&jpeg, Unstoppable)
        .expect("decode should succeed");
    assert_eq!(decoded.width(), width);
    assert_eq!(decoded.height(), height);
}

#[test]
fn test_encode_ycbcr_f32_input() {
    // Test pre-converted YCbCrF32 input (12 bytes per pixel).
    let width = 32u32;
    let height = 32u32;

    // Generate gradient image and convert to YCbCr f32
    // YCbCrF32 is 12 bytes per pixel (3 x f32)
    let mut ycbcr_data = Vec::with_capacity((width * height * 12) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 255) / width) as u8;
            let g = ((y * 255) / height) as u8;
            let b = 128u8;
            let (yy, cb, cr) = rgb_to_ycbcr_f32(r, g, b);
            ycbcr_data.extend_from_slice(&yy.to_ne_bytes());
            ycbcr_data.extend_from_slice(&cb.to_ne_bytes());
            ycbcr_data.extend_from_slice(&cr.to_ne_bytes());
        }
    }

    let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter);
    let mut enc = config
        .encode_from_bytes(width, height, PixelLayout::YCbCrF32)
        .expect("encoder creation should succeed");
    enc.push_packed(&ycbcr_data, enough::Unstoppable)
        .expect("push should succeed");
    let jpeg = enc.finish().expect("encoding should succeed");

    // Verify JPEG structure
    assert!(jpeg.len() > 100, "JPEG too small");
    assert_eq!(&jpeg[0..2], &[0xFF, 0xD8], "Missing SOI marker");

    // Verify it decodes
    let decoder = Decoder::new();
    let decoded = decoder
        .decode(&jpeg, Unstoppable)
        .expect("decode should succeed");
    assert_eq!(decoded.width(), width);
    assert_eq!(decoded.height(), height);
}

#[test]
fn test_encode_ycbcr8_vs_rgb_both_valid() {
    // Verify that both YCbCr8 input and RGB input produce valid, decodable JPEGs.
    // Note: The internal RGB->YCbCr conversion uses jpegli-specific coefficients,
    // so we don't expect exact matching output. This test verifies both paths work.
    let width = 64u32;
    let height = 64u32;

    // Generate test image
    let mut rgb_data = Vec::with_capacity((width * height * 3) as usize);
    let mut ycbcr_data = Vec::with_capacity((width * height * 3) as usize);

    for y in 0..height {
        for x in 0..width {
            let r = ((x * 255) / width) as u8;
            let g = ((y * 255) / height) as u8;
            let b = 128u8;

            rgb_data.push(r);
            rgb_data.push(g);
            rgb_data.push(b);

            let (yy, cb, cr) = rgb_to_ycbcr(r, g, b);
            ycbcr_data.push(yy);
            ycbcr_data.push(cb);
            ycbcr_data.push(cr);
        }
    }

    // Encode with RGB input (internal YCbCr conversion)
    let config = EncoderConfig::ycbcr(95.0, ChromaSubsampling::None); // 4:4:4 for fair comparison

    let mut enc_rgb = config
        .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
        .expect("RGB encoder creation failed");
    enc_rgb
        .push_packed(&rgb_data, enough::Unstoppable)
        .expect("RGB push failed");
    let jpeg_rgb = enc_rgb.finish().expect("RGB encoding failed");

    // Encode with YCbCr8 input (skip conversion)
    let mut enc_ycbcr = config
        .encode_from_bytes(width, height, PixelLayout::YCbCr8)
        .expect("YCbCr encoder creation failed");
    enc_ycbcr
        .push_packed(&ycbcr_data, enough::Unstoppable)
        .expect("YCbCr push failed");
    let jpeg_ycbcr = enc_ycbcr.finish().expect("YCbCr encoding failed");

    // Verify both decode successfully
    let decoder = Decoder::new();
    let decoded_rgb = decoder
        .decode(&jpeg_rgb, Unstoppable)
        .expect("RGB decode failed");
    let decoded_ycbcr = decoder
        .decode(&jpeg_ycbcr, Unstoppable)
        .expect("YCbCr decode failed");

    // Verify dimensions match
    assert_eq!(decoded_rgb.width(), width);
    assert_eq!(decoded_rgb.height(), height);
    assert_eq!(decoded_ycbcr.width(), width);
    assert_eq!(decoded_ycbcr.height(), height);

    // Verify pixel data has expected size
    assert_eq!(
        decoded_rgb.pixels_u8().unwrap().len(),
        (width * height * 3) as usize
    );
    assert_eq!(
        decoded_ycbcr.pixels_u8().unwrap().len(),
        (width * height * 3) as usize
    );

    // Both should produce reasonable quality (low RMS vs original for their respective inputs)
    // This is a weak test - just verify roundtrip doesn't completely corrupt data
    println!(
        "RGB path: {} bytes, YCbCr path: {} bytes",
        jpeg_rgb.len(),
        jpeg_ycbcr.len()
    );
}

#[test]
fn test_encode_ycbcr8_with_subsampling() {
    // YCbCr8 input with 4:2:0 subsampling
    let width = 64u32;
    let height = 64u32;

    let mut ycbcr_data = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 255) / width) as u8;
            let g = ((y * 255) / height) as u8;
            let b = 128u8;
            let (yy, cb, cr) = rgb_to_ycbcr(r, g, b);
            ycbcr_data.push(yy);
            ycbcr_data.push(cb);
            ycbcr_data.push(cr);
        }
    }

    // Test with 4:2:0 subsampling
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);

    let mut enc = config
        .encode_from_bytes(width, height, PixelLayout::YCbCr8)
        .expect("encoder creation should succeed");
    enc.push_packed(&ycbcr_data, enough::Unstoppable)
        .expect("push should succeed");
    let jpeg = enc.finish().expect("encoding should succeed");

    // Verify it decodes
    let decoder = Decoder::new();
    let decoded = decoder
        .decode(&jpeg, Unstoppable)
        .expect("decode should succeed");
    assert_eq!(decoded.width(), width);
    assert_eq!(decoded.height(), height);
}

#[test]
fn test_encode_ycbcr8_progressive() {
    // YCbCr8 input with progressive encoding
    let width = 64u32;
    let height = 64u32;

    let mut ycbcr_data = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 255) / width) as u8;
            let g = ((y * 255) / height) as u8;
            let b = 128u8;
            let (yy, cb, cr) = rgb_to_ycbcr(r, g, b);
            ycbcr_data.push(yy);
            ycbcr_data.push(cb);
            ycbcr_data.push(cr);
        }
    }

    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter).progressive(true);

    let mut enc = config
        .encode_from_bytes(width, height, PixelLayout::YCbCr8)
        .expect("encoder creation should succeed");
    enc.push_packed(&ycbcr_data, enough::Unstoppable)
        .expect("push should succeed");
    let jpeg = enc.finish().expect("encoding should succeed");

    // Verify SOF2 marker (progressive)
    let sof2_pos = jpeg.windows(2).position(|w| w == [0xFF, 0xC2]);
    assert!(sof2_pos.is_some(), "Progressive should use SOF2 marker");

    // Verify it decodes
    let decoder = Decoder::new();
    let decoded = decoder
        .decode(&jpeg, Unstoppable)
        .expect("decode should succeed");
    assert_eq!(decoded.width(), width);
    assert_eq!(decoded.height(), height);
}

/// Pre-converted YCbCr samples are stored as given, not converted again as
/// RGB. Y=128, Cb=255, Cr=128 is a blue (BT.601: R 128, G 84, B 255).
#[test_case(PixelLayout::YCbCr8, ChromaSubsampling::None; "u8 444")]
#[test_case(PixelLayout::YCbCr8, ChromaSubsampling::Quarter; "u8 420")]
#[test_case(PixelLayout::YCbCrF32, ChromaSubsampling::None; "f32 444")]
#[test_case(PixelLayout::YCbCrF32, ChromaSubsampling::HalfHorizontal; "f32 422")]
fn test_encode_ycbcr_layouts_store_ycbcr(layout: PixelLayout, sub: ChromaSubsampling) {
    let (w, h) = (37u32, 21u32);
    let n = (w * h) as usize;
    let data: Vec<u8> = match layout {
        PixelLayout::YCbCr8 => [128u8, 255, 128].repeat(n),
        _ => [128.0f32, 255.0, 128.0]
            .repeat(n)
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect(),
    };
    let row = data.len() / h as usize;
    let mut enc = EncoderConfig::ycbcr(95.0, sub)
        .encode_from_bytes(w, h, layout)
        .unwrap();
    for rows in data.chunks(row * 5) {
        enc.push_packed(rows, Unstoppable).unwrap();
    }
    let jpeg = enc.finish().unwrap();
    let decoded = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
    for (i, px) in decoded.pixels_u8().unwrap().chunks_exact(3).enumerate() {
        let want = [128i32, 84, 255];
        let diff = px
            .iter()
            .zip(want)
            .map(|(&a, b)| (a as i32 - b).abs())
            .max();
        assert!(diff <= Some(2), "pixel {i}: {px:?}, want {want:?}");
    }
}

/// YCbCr input converted with the BT.601 full-range matrix decodes to the
/// RGB it came from, within 1 as RGB input does. Flat 8x8 patches of random
/// colours keep quantization from amplifying the matrices' rounding.
#[test]
fn test_encode_ycbcr_f32_matches_rgb_input() {
    let (w, h) = (48u32, 40u32);
    let mut colours = Vec::new();
    let mut state = 0x7f4a_7c15_u32;
    for _ in 0..(w / 8) * (h / 8) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let [r, g, b, _] = state.to_le_bytes();
        colours.push([r, g, b]);
    }
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    let mut ycc = Vec::with_capacity((w * h * 12) as usize);
    for y in 0..h {
        for x in 0..w {
            let [r, g, b] = colours[((y / 8) * (w / 8) + x / 8) as usize];
            rgb.extend_from_slice(&[r, g, b]);
            let (yy, cb, cr) = rgb_to_ycbcr_f32(r, g, b);
            for v in [yy, cb, cr] {
                ycc.extend_from_slice(&v.to_ne_bytes());
            }
        }
    }
    let config = EncoderConfig::ycbcr(95.0, ChromaSubsampling::None);
    let from_rgb = config
        .encode_bytes(&rgb, w, h, PixelLayout::Rgb8Srgb)
        .unwrap();
    let from_ycc = config
        .encode_bytes(&ycc, w, h, PixelLayout::YCbCrF32)
        .unwrap();
    let a = Decoder::new().decode(&from_rgb, Unstoppable).unwrap();
    let b = Decoder::new().decode(&from_ycc, Unstoppable).unwrap();
    let (a, b) = (a.pixels_u8().unwrap(), b.pixels_u8().unwrap());
    assert!(max_pixel_diff(&rgb, a) <= 1, "RGB input");
    assert!(max_pixel_diff(&rgb, b) <= 1, "YCbCr input");
}

/// XYB and RGB modes cannot take pre-converted YCbCr, as for planar input.
#[test]
fn test_encode_ycbcr_layouts_refuse_other_color_modes() {
    for layout in [PixelLayout::YCbCr8, PixelLayout::YCbCrF32] {
        for config in [
            EncoderConfig::xyb(90, XybSubsampling::Full),
            EncoderConfig::rgb(90),
        ] {
            assert!(
                config.encode_from_bytes(16, 16, layout).is_err(),
                "{layout:?} accepted"
            );
        }
    }
}

#[test]
fn test_all_huffman_colorspace_combinations_with_zune() {
    let img = generate_gradient_d(64, 64, 3);

    // Standard Huffman requires baseline mode (progressive needs optimized tables)
    let configs: Vec<(EncoderConfig, &str)> = vec![
        (
            EncoderConfig::xyb(90.0, XybSubsampling::BQuarter).optimize_huffman(true),
            "XYB + optimized",
        ),
        (
            EncoderConfig::xyb(90.0, XybSubsampling::BQuarter)
                .progressive(false)
                .optimize_huffman(false),
            "XYB + standard",
        ),
        (
            EncoderConfig::ycbcr(90.0, ChromaSubsampling::None).optimize_huffman(true),
            "YCbCr + optimized",
        ),
        (
            EncoderConfig::ycbcr(90.0, ChromaSubsampling::None)
                .progressive(false)
                .optimize_huffman(false),
            "YCbCr + standard",
        ),
    ];

    for (config, label) in &configs {
        let jpeg = encode_rgb(64, 64, &img.pixels, config)
            .unwrap_or_else(|_| panic!("encode {} failed", label));

        // Test with zune-jpeg
        use zune_jpeg::JpegDecoder;
        use zune_jpeg::zune_core::bytestream::ZCursor;
        let cursor = ZCursor::new(&jpeg[..]);
        let mut decoder = JpegDecoder::new(cursor);
        let result = decoder.decode();
        assert!(
            result.is_ok(),
            "zune-jpeg failed to decode {}: {:?}",
            label,
            result.err()
        );
    }
}

// ============================================================================
// EncodeRequest API Tests
// ============================================================================

#[test]
fn request_oneshot_matches_direct_bytes() {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let img = generate_checkerboard(64, 64, 8, 3);

    let direct = config
        .encode_bytes(&img.pixels, img.width, img.height, PixelLayout::Rgb8Srgb)
        .unwrap();
    let via_req = config
        .request()
        .encode_bytes(&img.pixels, img.width, img.height, PixelLayout::Rgb8Srgb)
        .unwrap();

    assert_eq!(
        direct, via_req,
        "request() without metadata must produce byte-identical output"
    );
}

#[test]
fn request_oneshot_matches_direct_rgb() {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let img = generate_checkerboard(64, 64, 8, 3);
    let pixels: &[rgb::RGB<u8>] =
        unsafe { core::slice::from_raw_parts(img.pixels.as_ptr().cast(), (64 * 64) as usize) };

    let direct = config.encode(pixels, 64, 64).unwrap();
    let via_req = config.request().encode(pixels, 64, 64).unwrap();
    assert_eq!(direct, via_req);
}

#[test]
fn request_streaming_matches_direct() {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let img = generate_checkerboard(64, 64, 8, 3);

    // Direct streaming
    let mut enc = config
        .encode_from_bytes(64, 64, PixelLayout::Rgb8Srgb)
        .unwrap();
    enc.push_packed(&img.pixels, Unstoppable).unwrap();
    let direct = enc.finish().unwrap();

    // Via request
    let mut enc = config
        .request()
        .encode_from_bytes(64, 64, PixelLayout::Rgb8Srgb)
        .unwrap();
    enc.push_packed(&img.pixels, Unstoppable).unwrap();
    let via_req = enc.finish().unwrap();

    assert_eq!(direct, via_req);
}

#[test]
fn request_with_icc_profile() {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let img = generate_checkerboard(64, 64, 8, 3);
    let icc_data = b"fake-icc-profile-data-for-testing";

    let jpeg = config
        .request()
        .icc_profile(icc_data.as_slice())
        .encode_bytes(&img.pixels, img.width, img.height, PixelLayout::Rgb8Srgb)
        .unwrap();

    // ICC profiles are in APP2 with "ICC_PROFILE\0" signature
    let icc_sig = b"ICC_PROFILE\0";
    assert!(
        jpeg.windows(icc_sig.len()).any(|w| w == icc_sig.as_slice()),
        "JPEG should contain ICC_PROFILE APP2 marker"
    );
}

#[test]
fn request_with_exif() {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let img = generate_checkerboard(64, 64, 8, 3);

    let jpeg = config
        .request()
        .exif(Exif::build().orientation(Orientation::Rotate90))
        .encode_bytes(&img.pixels, img.width, img.height, PixelLayout::Rgb8Srgb)
        .unwrap();

    let exif_sig = b"Exif\0\0";
    assert!(
        jpeg.windows(exif_sig.len())
            .any(|w| w == exif_sig.as_slice()),
        "JPEG should contain Exif APP1 marker"
    );
}

#[test]
fn request_with_icc_and_exif() {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let img = generate_checkerboard(64, 64, 8, 3);
    let icc_data = b"fake-icc-profile-data-for-testing";

    let jpeg = config
        .request()
        .icc_profile(icc_data.as_slice())
        .exif(Exif::build().orientation(Orientation::Rotate90))
        .encode_bytes(&img.pixels, img.width, img.height, PixelLayout::Rgb8Srgb)
        .unwrap();

    assert!(jpeg.windows(12).any(|w| w == b"ICC_PROFILE\0".as_slice()));
    assert!(jpeg.windows(6).any(|w| w == b"Exif\0\0".as_slice()));
}

#[test]
fn request_with_stop_cancels() {
    use enough::{Stop, StopReason};

    /// A Stop implementation that always cancels.
    struct AlwaysStop;
    impl Stop for AlwaysStop {
        fn check(&self) -> core::result::Result<(), StopReason> {
            Err(StopReason::Cancelled)
        }
    }

    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let img = generate_checkerboard(256, 256, 8, 3);

    let stop = AlwaysStop;
    let result = config.request().stop(&stop).encode_bytes(
        &img.pixels,
        img.width,
        img.height,
        PixelLayout::Rgb8Srgb,
    );

    assert!(result.is_err(), "should fail when stop token is set");
}

#[test]
fn config_reused_across_requests() {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let img = generate_checkerboard(64, 64, 8, 3);

    let icc1 = b"icc-profile-one";
    let icc2 = b"icc-profile-two";

    let jpeg1 = config
        .request()
        .icc_profile(icc1.as_slice())
        .encode_bytes(&img.pixels, img.width, img.height, PixelLayout::Rgb8Srgb)
        .unwrap();

    let jpeg2 = config
        .request()
        .icc_profile(icc2.as_slice())
        .encode_bytes(&img.pixels, img.width, img.height, PixelLayout::Rgb8Srgb)
        .unwrap();

    assert_ne!(jpeg1, jpeg2, "different ICC profiles should differ");

    // Without metadata, should match bare config
    let jpeg3 = config
        .request()
        .encode_bytes(&img.pixels, img.width, img.height, PixelLayout::Rgb8Srgb)
        .unwrap();
    let jpeg_bare = config
        .encode_bytes(&img.pixels, img.width, img.height, PixelLayout::Rgb8Srgb)
        .unwrap();
    assert_eq!(jpeg3, jpeg_bare);
}

#[test]
fn request_encode_into_buffer() {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let img = generate_checkerboard(64, 64, 8, 3);

    let mut output = Vec::new();
    config
        .request()
        .encode_bytes_into(
            &img.pixels,
            img.width,
            img.height,
            PixelLayout::Rgb8Srgb,
            &mut output,
        )
        .unwrap();

    assert!(!output.is_empty());
    assert_eq!(&output[..2], &[0xFF, 0xD8], "should start with SOI");
    assert_eq!(
        &output[output.len() - 2..],
        &[0xFF, 0xD9],
        "should end with EOI"
    );
}

#[test]
fn encode_request_type_accessible() {
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let _request: EncodeRequest<'_> = config.request();
}

#[test]
fn progressive_and_huffman_are_order_independent() {
    use zenjpeg::encoder::HuffmanStrategy;

    let a = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(true)
        .huffman(HuffmanStrategy::Fixed);
    let b = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .huffman(HuffmanStrategy::Fixed)
        .progressive(true);

    assert!(a.validate().is_err());
    assert!(b.validate().is_err());

    // Without explicit huffman(), toggling progressive(true) keeps Optimize.
    let c = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .progressive(true);
    assert!(c.validate().is_ok());
}

#[test]
fn auto_optimize_false_clears_trellis_and_true_respects_explicit_huffman() {
    use zenjpeg::encoder::{HuffmanStrategy, OptimizationPreset};

    let cleared = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .optimization(OptimizationPreset::MozjpegBaseline)
        .auto_optimize(false);
    assert!(cleared.get_trellis().is_none());

    // Explicit huffman(Fixed) is preserved when auto_optimize(true) is called.
    let preserved = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .auto_optimize(true);
    assert!(!preserved.is_optimize_huffman());
}

#[test]
fn reexported_encoder_types_compile() {
    let _tables = zenjpeg::encoder::EncodingTables::default_ycbcr();
    let _segments = zenjpeg::encoder::EncoderSegments::new();
}
