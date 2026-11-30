//! UltraHDR roundtrip integration tests.
//!
//! Tests the full encode → decode → re-encode workflow.
#![cfg(feature = "ultrahdr")]

use enough::Unstoppable;
use ultrahdr_core::pixel_buffer_from_vec;
use zenjpeg::decoder::Decoder;
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig};
use zenjpeg::ultrahdr::{
    GainMapConfig, ToneMapConfig, UhdrColorGamut, UhdrColorTransfer, UhdrPixelFormat, UhdrRawImage,
    UltraHdrExtras, UltraHdrMode, UltraHdrReaderConfig, encode_ultrahdr, tonemapper_from_ultrahdr,
};

/// Create a simple HDR test image (linear RGB float).
fn rgb_primaries(spec: &zenpixels::PixelFormat) -> zenpixels::Primaries {
    let zenpixels::ColorSpace::Rgb { primaries, .. } = spec.color() else {
        panic!("expected RGB layout");
    };
    *primaries
}

fn create_test_hdr(width: u32, height: u32) -> UhdrRawImage {
    let mut data = Vec::with_capacity((width * height * 16) as usize);

    for y in 0..height {
        for x in 0..width {
            // Gradient with HDR values (up to 4.0)
            let r = (x as f32 / width as f32) * 4.0;
            let g = (y as f32 / height as f32) * 2.0;
            let b = 0.5f32;
            let a = 1.0f32;

            data.extend_from_slice(&r.to_le_bytes());
            data.extend_from_slice(&g.to_le_bytes());
            data.extend_from_slice(&b.to_le_bytes());
            data.extend_from_slice(&a.to_le_bytes());
        }
    }

    pixel_buffer_from_vec(
        data,
        width,
        height,
        UhdrPixelFormat::RGBAF32,
        UhdrColorGamut::Bt709,
        UhdrColorTransfer::Linear,
    )
    .expect("Failed to create test HDR image")
}

#[test]
fn test_encode_decode_roundtrip() {
    let width = 64;
    let height = 64;
    let hdr = create_test_hdr(width, height);

    // Encode HDR → UltraHDR JPEG
    let jpeg = encode_ultrahdr(
        &hdr,
        &GainMapConfig::default(),
        &ToneMapConfig::default(),
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
        75.0,
        Unstoppable,
    )
    .expect("Encoding failed");

    // Verify it's a valid JPEG
    assert_eq!(&jpeg[0..2], &[0xFF, 0xD8], "Should start with SOI");
    assert_eq!(
        &jpeg[jpeg.len() - 2..],
        &[0xFF, 0xD9],
        "Primary image should end with EOI"
    );

    // Decode and check for UltraHDR
    let decoded = Decoder::new()
        .decode(&jpeg, Unstoppable)
        .expect("Decoding failed");

    assert_eq!(decoded.width(), width);
    assert_eq!(decoded.height(), height);

    let extras = decoded.extras().expect("Should have extras");
    assert!(extras.is_ultrahdr(), "Should be detected as UltraHDR");

    // Parse metadata
    let (metadata, _) = extras
        .ultrahdr_metadata()
        .expect("Should have metadata")
        .expect("Metadata parsing should succeed");

    // Verify metadata has reasonable values (gain_map_max is log2 [f64; 3] per channel)
    assert!(
        metadata.channel(0).max_gain_stops().to_f32() > 0.0
            || metadata.channel(1).max_gain_stops().to_f32() > 0.0
            || metadata.channel(2).max_gain_stops().to_f32() > 0.0,
        "HDR should have gain_map_max > 0.0 (log2 boost > 1.0) in at least one channel"
    );

    // Decode gain map
    let gainmap = extras
        .decode_gainmap()
        .expect("Should have gain map")
        .expect("Gain map decode should succeed");

    assert!(gainmap.width > 0);
    assert!(gainmap.height > 0);
}

#[test]
fn test_hdr_reconstruction() {
    use zenjpeg::ultrahdr::{HdrOutputFormat, decode_ultrahdr_hdr, encode_ultrahdr_luma};
    let jpeg = encode_ultrahdr_luma(&create_test_hdr(32, 24)).unwrap();
    let sdr = decode_ultrahdr_hdr(&jpeg, 1.0, HdrOutputFormat::LinearFloat).unwrap();
    let hdr = decode_ultrahdr_hdr(&jpeg, 4.0, HdrOutputFormat::LinearFloat).unwrap();
    assert_eq!((hdr.width(), hdr.height()), (32, 24));
    assert_ne!(
        hdr.as_view().as_strided_bytes(),
        sdr.as_view().as_strided_bytes()
    );
    assert!(
        hdr.as_view()
            .row_as::<f32>(12)
            .unwrap()
            .iter()
            .any(|&v| v > 1.0)
    );
}

#[test]
fn test_tonemapper_extraction() {
    let hdr = create_test_hdr(32, 32);

    // Encode
    let jpeg = encode_ultrahdr(
        &hdr,
        &GainMapConfig::default(),
        &ToneMapConfig::default(),
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
        75.0,
        Unstoppable,
    )
    .expect("Encoding failed");

    // Decode and extract tonemapper
    let decoded = Decoder::new()
        .decode(&jpeg, Unstoppable)
        .expect("Decoding failed");
    let extras = decoded.extras().expect("Should have extras");

    let tonemapper =
        tonemapper_from_ultrahdr(extras).expect("Tonemapper extraction should succeed");

    // Tonemapper should be usable
    let test_input = pixel_buffer_from_vec(
        vec![0u8; 64],
        2,
        2,
        UhdrPixelFormat::RGBAF32,
        UhdrColorGamut::Bt709,
        UhdrColorTransfer::Linear,
    )
    .unwrap();

    let _output = tonemapper
        .apply(&test_input)
        .expect("Tonemapper application should succeed");
}

#[test]
fn test_reencode_ultrahdr() {
    use zenjpeg::ultrahdr::{
        GainMapEncodingFormat, decode_ultrahdr, encode_ultrahdr_luma, encode_with_gainmap_format,
    };
    let original = encode_ultrahdr_luma(&create_test_hdr(32, 24)).unwrap();
    let base = decode_ultrahdr(&original).unwrap();
    let decoded = Decoder::new().decode(&original, Unstoppable).unwrap();
    let extras = decoded.extras().unwrap();
    let gain = extras.decode_gainmap().unwrap().unwrap();
    let (parameters, _) = extras.ultrahdr_metadata().unwrap().unwrap();
    let jpeg = encode_with_gainmap_format(
        &base,
        &gain,
        &parameters,
        &EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter),
        95.0,
        GainMapEncodingFormat::Iso21496,
        Unstoppable,
    )
    .unwrap();
    let decoded = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (32, 24));
    let extras = decoded.extras().unwrap();
    let (actual, _) = extras.ultrahdr_metadata().unwrap().unwrap();
    assert_eq!(actual, parameters);
    let actual_gain = extras.decode_gainmap().unwrap().unwrap();
    assert_eq!(
        (actual_gain.width, actual_gain.height, actual_gain.channels),
        (gain.width, gain.height, gain.channels)
    );
}

/// Smoke test for the idiot-proof convenience entry: a single call should
/// produce a valid Ultra HDR JPEG from an HDR `PixelBuf` with no config
/// assembly required.
#[test]
fn encode_ultrahdr_luma_smoke() {
    use ultrahdr_core::gainmap::HdrOutputFormat;
    use zenjpeg::ultrahdr::{decode_ultrahdr, decode_ultrahdr_hdr, encode_ultrahdr_luma};

    let hdr = create_test_hdr(32, 32);
    let bytes = encode_ultrahdr_luma(&hdr).expect("encode_ultrahdr_luma should succeed");

    // Output must be a JPEG with SOI/EOI bookends and UltraHDR XMP.
    assert_eq!(&bytes[0..2], &[0xFF, 0xD8]);
    assert_eq!(&bytes[bytes.len() - 2..], &[0xFF, 0xD9]);

    // SDR-decode round-trip via convenience entry: should yield Rgba8 sRGB.
    let sdr = decode_ultrahdr(&bytes).expect("decode_ultrahdr should succeed");
    assert_eq!(sdr.width(), 32);
    assert_eq!(sdr.height(), 32);

    // HDR-decode at 4× boost via convenience entry: linear f32 RGBA.
    let hdr_back = decode_ultrahdr_hdr(&bytes, 4.0, HdrOutputFormat::LinearFloat)
        .expect("decode_ultrahdr_hdr should succeed");
    assert_eq!(hdr_back.width(), 32);
    assert_eq!(hdr_back.height(), 32);
}

#[test]
fn test_metadata_passthrough() {
    let hdr = create_test_hdr(32, 32);

    // Encode with custom EXIF-like segment
    let jpeg = encode_ultrahdr(
        &hdr,
        &GainMapConfig::default(),
        &ToneMapConfig::default(),
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
        75.0,
        Unstoppable,
    )
    .expect("Encoding failed");

    // Decode
    let decoded = Decoder::new()
        .decode(&jpeg, Unstoppable)
        .expect("Decoding failed");
    let extras = decoded.extras().expect("Should have extras");

    // Should have XMP with UltraHDR metadata
    let xmp = extras.xmp().expect("Should have XMP");
    assert!(
        xmp.contains("hdrgm:") || xmp.contains("GainMapMax"),
        "XMP should contain gain map metadata"
    );
}

#[test]
fn test_gainmap_grayscale_roundtrip() {
    // Test that gainmap grayscale encode/decode preserves pixel values
    let hdr = create_test_hdr(64, 64);

    let jpeg = encode_ultrahdr(
        &hdr,
        &GainMapConfig::default(),
        &ToneMapConfig::default(),
        &EncoderConfig::ycbcr(95.0, ChromaSubsampling::None), // High quality for accurate test
        95.0,                                                 // High gainmap quality
        Unstoppable,
    )
    .expect("Encoding failed");

    let decoded = Decoder::new()
        .decode(&jpeg, Unstoppable)
        .expect("Decoding failed");
    let extras = decoded.extras().expect("Should have extras");

    // Decode gainmap
    let gainmap = extras
        .decode_gainmap()
        .expect("Should have gain map")
        .expect("Gain map decode should succeed");

    // Verify gainmap properties
    assert!(gainmap.width > 0, "Gainmap width should be positive");
    assert!(gainmap.height > 0, "Gainmap height should be positive");
    assert_eq!(
        gainmap.channels, 1,
        "Gainmap should be single-channel (grayscale)"
    );

    // Verify gainmap has valid pixel data
    let expected_size = (gainmap.width * gainmap.height) as usize;
    assert_eq!(
        gainmap.data.len(),
        expected_size,
        "Gainmap data size mismatch: {} vs {}",
        gainmap.data.len(),
        expected_size
    );

    // Verify pixel values are not all zero
    let mut non_zero_count = 0;
    for &pixel in &gainmap.data {
        if pixel > 0 {
            non_zero_count += 1;
        }
    }
    assert!(
        non_zero_count > expected_size / 10,
        "Too many zero pixels in gainmap: {}/{}",
        non_zero_count,
        expected_size
    );
}

#[test]
fn test_gainmap_pixel_variance() {
    // Test that gainmap has meaningful variation (not all same value)
    let hdr = create_test_hdr(128, 128);

    let jpeg = encode_ultrahdr(
        &hdr,
        &GainMapConfig::default(),
        &ToneMapConfig::default(),
        &EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter),
        85.0,
        Unstoppable,
    )
    .expect("Encoding failed");

    let decoded = Decoder::new()
        .decode(&jpeg, Unstoppable)
        .expect("Decoding failed");
    let extras = decoded.extras().expect("Should have extras");
    let gainmap = extras
        .decode_gainmap()
        .expect("Should have gain map")
        .expect("Gain map decode should succeed");

    // Calculate min/max/mean
    let min = *gainmap.data.iter().min().unwrap_or(&0);
    let max = *gainmap.data.iter().max().unwrap_or(&255);
    let sum: u64 = gainmap.data.iter().map(|&p| p as u64).sum();
    let mean = sum as f64 / gainmap.data.len() as f64;

    // Verify there's meaningful variation in the gainmap
    let range = max - min;
    assert!(
        range >= 10,
        "Gainmap should have meaningful variation: min={}, max={}, range={}",
        min,
        max,
        range
    );

    // Mean should be somewhere in the middle (not pegged to extremes)
    assert!(
        mean > 20.0 && mean < 235.0,
        "Gainmap mean should be reasonable: {}",
        mean
    );
}

#[test]
fn test_standalone_grayscale_encode_decode() {
    // Test grayscale JPEG encode/decode independent of UltraHDR
    use zenjpeg::encoder::{EncoderConfig, PixelLayout};

    // Create gradient grayscale image
    let width = 64u32;
    let height = 64u32;
    let mut gray_data = vec![0u8; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            // Gradient from dark to light
            gray_data[(y * width + x) as usize] = ((x + y) * 2).min(255) as u8;
        }
    }

    // Encode as grayscale
    let config = EncoderConfig::grayscale(95.0);
    let mut enc = config
        .encode_from_bytes(width, height, PixelLayout::Gray8Srgb)
        .expect("encoder setup");
    enc.push_packed(&gray_data, Unstoppable).expect("push");
    let jpeg_data = enc.finish().expect("finish encode");

    // Verify JPEG structure
    assert_eq!(&jpeg_data[0..2], &[0xFF, 0xD8], "Should start with SOI");
    assert_eq!(
        &jpeg_data[jpeg_data.len() - 2..],
        &[0xFF, 0xD9],
        "Should end with EOI"
    );

    // Decode and verify
    let decoded = Decoder::new()
        .decode(&jpeg_data, Unstoppable)
        .expect("decode failed");
    assert_eq!(decoded.width(), width);
    assert_eq!(decoded.height(), height);

    // Decoded grayscale may be expanded to RGB - check either format
    let decoded_pixels = decoded.pixels_u8().unwrap();
    let bytes_per_pixel = decoded_pixels.len() / (width * height) as usize;

    // Verify pixel values are approximately correct (lossy compression)
    for y in 0..height {
        for x in 0..width {
            let orig_val = gray_data[(y * width + x) as usize];
            let decoded_val = if bytes_per_pixel == 1 {
                decoded_pixels[(y * width + x) as usize]
            } else {
                // RGB format - take R channel (should equal G and B for grayscale)
                decoded_pixels[((y * width + x) * bytes_per_pixel as u32) as usize]
            };

            // Allow some error due to JPEG compression
            let diff = (orig_val as i32 - decoded_val as i32).unsigned_abs();
            assert!(
                diff < 15,
                "Pixel at ({},{}) differs too much: orig={}, decoded={}, diff={}",
                x,
                y,
                orig_val,
                decoded_val,
                diff
            );
        }
    }
}

/// Test that UltraHdrReader correctly detects UltraHDR files.
///
/// This test currently FAILS because UltraHdrReader's `extract_gainmap_early()`
/// does not find the gain map in this valid UltraHDR file, even though:
/// - The file has correct XMP with hdrgm:Version, hdrgm:GainMapMax, etc.
/// - The file has correct MPF marker with secondary image (type=Undefined=gainmap)
/// - The native `ultrahdr_rs::Decoder` correctly detects it as UltraHDR
///
/// Verifies that both ultrahdr_rs::Decoder and zenjpeg's UltraHdrReader
/// correctly detect and parse UltraHDR JPEGs with gain map metadata in
/// the secondary JPEG's XMP (the modern format used by libultrahdr).
#[test]
fn test_ultrahdr_reader_detection_bug() {
    // Generate a baseline UltraHDR JPEG (UltraHdrReader requires baseline)
    let hdr = create_test_hdr(64, 64);
    let data = encode_ultrahdr(
        &hdr,
        &GainMapConfig::default(),
        &ToneMapConfig::default(),
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter).progressive(false),
        75.0,
        Unstoppable,
    )
    .expect("Encoding failed");

    // Verify with ultrahdr-rs crate directly
    let ultrahdr_decoder =
        ultrahdr_rs::Decoder::new(&data).expect("ultrahdr_rs::Decoder creation failed");
    assert!(
        ultrahdr_decoder.is_ultrahdr(),
        "ultrahdr_rs::Decoder should detect this as UltraHDR"
    );
    assert!(
        ultrahdr_decoder.metadata().is_some(),
        "ultrahdr_rs::Decoder should find metadata"
    );
    assert!(
        ultrahdr_decoder.gainmap_jpeg().is_some(),
        "ultrahdr_rs::Decoder should find gainmap JPEG"
    );

    // Test with UltraHdrReader
    let config = UltraHdrReaderConfig::new()
        .mode(UltraHdrMode::SdrAndGainMap)
        .preserve_metadata(true);

    let reader = Decoder::new()
        .ultrahdr_reader(&data, config)
        .expect("UltraHdrReader creation should succeed");

    assert!(
        reader.is_ultrahdr(),
        "UltraHdrReader should detect this as UltraHDR"
    );
}

#[test]
fn test_gainmap_various_sizes() {
    // Test gainmap encoding at various resolutions
    for size in [16, 32, 64, 128] {
        let hdr = create_test_hdr(size, size);

        let jpeg = encode_ultrahdr(
            &hdr,
            &GainMapConfig::default(),
            &ToneMapConfig::default(),
            &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
            75.0,
            Unstoppable,
        )
        .unwrap_or_else(|e| panic!("Encoding failed for size {}: {:?}", size, e));

        let decoded = Decoder::new()
            .decode(&jpeg, Unstoppable)
            .unwrap_or_else(|e| panic!("Decoding failed for size {}: {:?}", size, e));

        let extras = decoded.extras().expect("Should have extras");
        let gainmap = extras
            .decode_gainmap()
            .expect("Should have gain map")
            .unwrap_or_else(|e| panic!("Gain map decode failed for size {}: {:?}", size, e));

        // Gainmap should be smaller than source (due to scale_factor)
        assert!(
            gainmap.width <= size && gainmap.height <= size,
            "Gainmap should be <= source size: {}x{} vs {}x{}",
            gainmap.width,
            gainmap.height,
            size,
            size
        );

        // Verify it's valid grayscale
        assert_eq!(gainmap.channels, 1, "Should be grayscale");
        assert_eq!(
            gainmap.data.len(),
            (gainmap.width * gainmap.height) as usize,
            "Data size mismatch"
        );
    }
}

// ============================================================================
// Coverage tests for previously-untested public HDR functions.
// Audit (2026-04-26): the existing suite covered encode_ultrahdr,
// decode_ultrahdr, decode_ultrahdr_hdr, encode_ultrahdr_luma,
// tonemapper_from_ultrahdr, and create_hdr_reconstructor. These tests
// fill the gap for encode_ultrahdr_with_curve, encode_ultrahdr_with_tonemapper,
// create_gainmap_computer, encode_with_gainmap, and encode_with_gainmap_format.
// ============================================================================

#[test]
fn encode_ultrahdr_with_curve_smoke() {
    // Closes #71 — the LumaToneMap path. Bt2446C is the published default
    // (used by encode_ultrahdr_luma). Driving it explicitly here means the
    // single-channel splitter path stays exercised even if encode_ultrahdr_luma
    // changes its default curve.
    use zenjpeg::ultrahdr::encode_ultrahdr_with_curve;
    use zentone::Bt2446C;

    let hdr = create_test_hdr(64, 64);
    let jpeg = encode_ultrahdr_with_curve(
        &hdr,
        &Bt2446C::new(1000.0, 203.0),
        &GainMapConfig::default(),
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
        75.0,
        Unstoppable,
    )
    .expect("encode_ultrahdr_with_curve should succeed");

    assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);
    assert_eq!(&jpeg[jpeg.len() - 2..], &[0xFF, 0xD9]);

    let decoded = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
    let extras = decoded.extras().expect("extras");
    assert!(extras.is_ultrahdr(), "should land as a real UltraHDR JPEG");
}

#[test]
fn encode_ultrahdr_with_tonemapper_round_trip() {
    // Encode once via encode_ultrahdr; pull the AdaptiveTonemapper out of the
    // resulting gain map; re-encode a (modified) HDR pair using that learned
    // tonemapper. This is the use case for editing HDR content without
    // re-deriving the SDR curve.
    use zenjpeg::ultrahdr::encode_ultrahdr_with_tonemapper;

    let hdr_first = create_test_hdr(64, 64);
    let jpeg_first = encode_ultrahdr(
        &hdr_first,
        &GainMapConfig::default(),
        &ToneMapConfig::default(),
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
        75.0,
        Unstoppable,
    )
    .expect("first encode");

    let decoded_first = Decoder::new().decode(&jpeg_first, Unstoppable).unwrap();
    let extras = decoded_first.extras().expect("extras");
    let tonemapper = tonemapper_from_ultrahdr(extras).expect("tonemapper extraction");

    // "Edited" HDR — same shape, different content.
    let hdr_second = create_test_hdr(64, 64);
    let jpeg_second = encode_ultrahdr_with_tonemapper(
        &hdr_second,
        &tonemapper,
        &GainMapConfig::default(),
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
        75.0,
        Unstoppable,
    )
    .expect("re-encode with learned tonemapper");

    assert_eq!(&jpeg_second[0..2], &[0xFF, 0xD8]);
    let decoded_second = Decoder::new().decode(&jpeg_second, Unstoppable).unwrap();
    let extras2 = decoded_second.extras().expect("extras");
    assert!(extras2.is_ultrahdr());
}

/// Build a synthetic SDR `PixelBuf` (Rgba8 / sRGB) the same shape as the
/// HDR test image. Used by the encode_with_gainmap_* coverage tests, which
/// need a paired HDR+SDR to feed `compute_gainmap` — we don't have a public
/// `tonemap_to_pixel_buffer` to derive SDR from HDR ourselves.
fn create_test_sdr(width: u32, height: u32) -> ultrahdr_core::PixelBuffer {
    let mut data = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            // Slightly different gradient than the HDR so the gain map
            // doesn't collapse to identity.
            data.push(((x * 255) / width.max(1)) as u8);
            data.push(((y * 200) / height.max(1)) as u8);
            data.push(128);
            data.push(0xFF);
        }
    }
    pixel_buffer_from_vec(
        data,
        width,
        height,
        UhdrPixelFormat::RGBA8,
        UhdrColorGamut::Bt709,
        UhdrColorTransfer::Srgb,
    )
    .expect("synthetic SDR PixelBuf")
}

#[test]
fn create_gainmap_computer_constructs() {
    // The streaming gain-map computer is the alternative to compute_gainmap()
    // for memory-bounded callers. Building one validates that the descriptor
    // negotiation works for the canonical HDR-RGBA-F32 + Bt709 inputs.
    use ultrahdr_core::ColorPrimaries;
    use zenjpeg::ultrahdr::create_gainmap_computer;

    let _row_encoder =
        create_gainmap_computer(128, 128, &GainMapConfig::default(), ColorPrimaries::Bt709)
            .expect("create_gainmap_computer Bt709 ok");

    // Bt2020 gamut path (HDR10 source primary) — separate code branch in
    // RowEncoder::new for the gamut-conversion matrix.
    let _row_encoder_2020 =
        create_gainmap_computer(128, 128, &GainMapConfig::default(), ColorPrimaries::Bt2020)
            .expect("create_gainmap_computer Bt2020 ok");
}

#[test]
fn encode_with_gainmap_default_format() {
    // encode_with_gainmap delegates to encode_with_gainmap_format with
    // GainMapEncodingFormat::Both. Drive it with synthetic HDR + SDR via the
    // public compute_gainmap to exercise the lower-level entry point.
    use zenjpeg::ultrahdr::{compute_gainmap, encode_with_gainmap};

    let hdr = create_test_hdr(64, 64);
    let sdr = create_test_sdr(64, 64);
    let (gainmap, metadata) = compute_gainmap(&hdr, &sdr, &GainMapConfig::default(), &Unstoppable)
        .expect("gainmap compute");

    let jpeg = encode_with_gainmap(
        &sdr,
        &gainmap,
        &metadata,
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
        75.0,
        Unstoppable,
    )
    .expect("encode_with_gainmap");

    assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);
    let decoded = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
    let extras = decoded.extras().expect("extras");
    assert!(
        extras.is_ultrahdr(),
        "default format should land as UltraHDR"
    );
}

#[test]
fn encode_with_gainmap_format_iso21496() {
    // The format-explicit overload lets callers pick the metadata serialization.
    // Iso21496 is the ISO 21496-1 box-only path (no XMP); useful for callers
    // that care about minimum metadata size on the wire.
    use zenjpeg::ultrahdr::{GainMapEncodingFormat, compute_gainmap, encode_with_gainmap_format};

    let hdr = create_test_hdr(64, 64);
    let sdr = create_test_sdr(64, 64);
    let (gainmap, metadata) = compute_gainmap(&hdr, &sdr, &GainMapConfig::default(), &Unstoppable)
        .expect("gainmap compute");

    let jpeg_iso = encode_with_gainmap_format(
        &sdr,
        &gainmap,
        &metadata,
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
        75.0,
        GainMapEncodingFormat::Iso21496,
        Unstoppable,
    )
    .expect("encode_with_gainmap_format Iso21496");
    assert_eq!(&jpeg_iso[0..2], &[0xFF, 0xD8]);

    // Both-format and Iso-only outputs differ in size: Both embeds XMP +
    // ISO box, Iso embeds only the box. Sanity-check that the two paths
    // produce DIFFERENT bytes (otherwise the format knob is silently a no-op).
    let jpeg_both = encode_with_gainmap_format(
        &sdr,
        &gainmap,
        &metadata,
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
        75.0,
        GainMapEncodingFormat::Both,
        Unstoppable,
    )
    .expect("encode_with_gainmap_format Both");
    assert_ne!(
        jpeg_iso, jpeg_both,
        "Iso21496 and Both should produce different bytes"
    );
}

/// One gain-map JPEG per metadata format, from the same HDR/SDR pair and
/// metadata (baseline, so the streaming reader can open them too).
fn gain_map_jpegs() -> (
    zenjpeg::ultrahdr::GainMapMetadata,
    Vec<(zenjpeg::ultrahdr::GainMapEncodingFormat, Vec<u8>)>,
) {
    use zenjpeg::ultrahdr::{GainMapEncodingFormat, compute_gainmap, encode_with_gainmap_format};
    let hdr = create_test_hdr(64, 64);
    let sdr = create_test_sdr(64, 64);
    let (gainmap, metadata) = compute_gainmap(&hdr, &sdr, &GainMapConfig::default(), &Unstoppable)
        .expect("gainmap compute");
    let files = [
        GainMapEncodingFormat::Xmp,
        GainMapEncodingFormat::Iso21496,
        GainMapEncodingFormat::Both,
    ]
    .into_iter()
    .map(|format| {
        let jpeg = encode_with_gainmap_format(
            &sdr,
            &gainmap,
            &metadata,
            &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter).progressive(false),
            75.0,
            format,
            Unstoppable,
        )
        .expect("encode_with_gainmap_format");
        (format, jpeg)
    })
    .collect();
    (metadata, files)
}

/// The largest channel value of a linear-float HDR reconstruction.
fn hdr_peak(jpeg: &[u8]) -> f32 {
    use zenjpeg::ultrahdr::{HdrOutputFormat, decode_ultrahdr_hdr};
    let hdr = decode_ultrahdr_hdr(jpeg, 8.0, HdrOutputFormat::LinearFloat).expect("HDR decode");
    hdr.as_view()
        .as_strided_bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .fold(0.0, f32::max)
}

#[test]
fn gain_map_metadata_round_trips_in_every_format() {
    // zenjpeg#216: an ISO 21496-1-only file decodes with its gain map, and
    // a file with both forms decodes from the ISO record (Ultra HDR v1.1).
    use zenjpeg::ultrahdr::{
        GainMapEncodingFormat, Iso21496Format, parse_iso21496_fmt, serialize_iso21496_fmt,
    };
    let (metadata, files) = gain_map_jpegs();
    let iso = parse_iso21496_fmt(
        &serialize_iso21496_fmt(&metadata, Iso21496Format::JpegApp2BodyWithUrn).unwrap(),
        Iso21496Format::JpegApp2BodyWithUrn,
    )
    .unwrap();
    for (format, jpeg) in &files {
        let decoded = Decoder::new().decode(jpeg, Unstoppable).unwrap();
        let extras = decoded.extras().expect("extras");
        assert!(extras.is_ultrahdr(), "{format:?}");
        let (got, _) = extras.ultrahdr_metadata().expect("metadata").unwrap();
        match format {
            GainMapEncodingFormat::Xmp => {
                assert!(
                    (got.alternate_hdr_headroom().to_f64()
                        - metadata.alternate_hdr_headroom().to_f64())
                    .abs()
                        < 1e-4,
                    "{format:?}: {got:?}"
                );
                for i in 0..3 {
                    assert!(
                        (got.channel(i).max_gain_stops().to_f64()
                            - metadata.channel(i).max_gain_stops().to_f64())
                        .abs()
                            < 1e-4,
                        "{format:?}: {got:?}"
                    );
                }
            }
            _ => assert_eq!(got, iso, "{format:?}"),
        }
        // The streaming reader finds the same metadata source.
        let reader = Decoder::new()
            .ultrahdr_reader(
                jpeg,
                UltraHdrReaderConfig::new().mode(UltraHdrMode::SdrAndGainMap),
            )
            .expect("UltraHdrReader");
        assert!(reader.is_ultrahdr(), "{format:?}");
        if *format != GainMapEncodingFormat::Xmp {
            assert_eq!(reader.metadata(), Some(&iso), "{format:?}");
        }
    }
    // Reconstruction applies the gain map in every format, to within the
    // metadata's rounding (XMP decimals vs ISO fractions).
    let peaks: Vec<f32> = files.iter().map(|(_, jpeg)| hdr_peak(jpeg)).collect();
    assert!(
        peaks[0] > 1.5,
        "the gain map boosts the highlights: {peaks:?}"
    );
    for peak in &peaks[1..] {
        assert!((peak - peaks[0]).abs() / peaks[0] < 1e-3, "{peaks:?}");
    }
}

#[test]
fn iso21496_format_writes_no_xmp() {
    // zencodec#132: `GainMapEncodingFormat::Iso21496` is ISO 21496-1 only;
    // `Xmp` and `Both` keep the `hdrgm` XMP.
    use zenjpeg::ultrahdr::GainMapEncodingFormat;
    let (_, files) = gain_map_jpegs();
    for (format, jpeg) in &files {
        let hdrgm = jpeg.windows(6).any(|w| w == b"hdrgm:");
        let xmp_ns = jpeg
            .windows(28)
            .any(|w| w == b"http://ns.adobe.com/xap/1.0/");
        let iso = jpeg
            .windows(zenmeta::gainmap::ISO_21496_1_URN.len())
            .filter(|w| *w == zenmeta::gainmap::ISO_21496_1_URN)
            .count();
        let decoded = Decoder::new().decode(jpeg, Unstoppable).unwrap();
        let primary_xmp = decoded.extras().unwrap().xmp().is_some();
        match format {
            GainMapEncodingFormat::Iso21496 => {
                assert!(!hdrgm && !xmp_ns && !primary_xmp, "{format:?}");
                // The primary's version record and the gain map's record.
                assert_eq!(iso, 2, "{format:?}");
            }
            GainMapEncodingFormat::Xmp => {
                assert!(hdrgm && primary_xmp, "{format:?}");
                assert_eq!(iso, 0, "{format:?}");
            }
            _ => {
                assert!(hdrgm && primary_xmp, "{format:?}");
                assert_eq!(iso, 2, "{format:?}");
            }
        }
    }
}

/// `jpeg` without the primary image's ISO 21496-1 version record. The record
/// must precede the MPF segment, so the MPF offsets (relative to the MPF
/// header) stay valid.
fn without_primary_iso_record(jpeg: &[u8]) -> Vec<u8> {
    let mut pos = 2;
    let (mut record, mut mpf) = (None, None);
    while jpeg[pos] == 0xFF && jpeg[pos + 1] != 0xDA {
        let len = u16::from_be_bytes([jpeg[pos + 2], jpeg[pos + 3]]) as usize;
        let payload = &jpeg[pos + 4..pos + 2 + len];
        if jpeg[pos + 1] == 0xE2 && payload.starts_with(zenmeta::gainmap::ISO_21496_1_URN) {
            record = Some(pos..pos + 2 + len);
        } else if jpeg[pos + 1] == 0xE2 && payload.starts_with(b"MPF\0") {
            mpf = Some(pos);
        }
        pos += 2 + len;
    }
    let record = record.expect("primary ISO 21496-1 record");
    assert!(record.end <= mpf.expect("MPF segment"), "record after MPF");
    [&jpeg[..record.start], &jpeg[record.end..]].concat()
}

/// What the buffered reading, decode's gain-map extraction and the streaming
/// reader say about `file`: (is Ultra HDR, its metadata).
fn every_reader(file: &[u8]) -> [(bool, Option<zenjpeg::ultrahdr::GainMapMetadata>); 3] {
    use zenjpeg::decoder::GainMapHandling;
    let decoded = Decoder::new()
        .gain_map(GainMapHandling::PreserveRaw)
        .decode(file, Unstoppable)
        .unwrap();
    let extras = decoded.extras().unwrap();
    let buffered_metadata = extras
        .ultrahdr_metadata()
        .and_then(Result::ok)
        .map(|(m, _)| m);
    let extracted = decoded.gain_map.as_ref().map(|g| g.jpeg.as_slice());
    assert!(
        extracted.is_none() || extracted == extras.gainmap(),
        "decode extracted a different gain map"
    );
    let reader = Decoder::new()
        .ultrahdr_reader(
            file,
            UltraHdrReaderConfig::new().mode(UltraHdrMode::SdrAndGainMap),
        )
        .unwrap();
    [
        (extras.is_ultrahdr(), buffered_metadata.clone()),
        (
            extracted.is_some(),
            buffered_metadata.filter(|_| extracted.is_some()),
        ),
        (reader.is_ultrahdr(), reader.metadata().cloned()),
    ]
}

#[test]
fn a_gain_map_with_its_own_metadata_is_found_by_every_reader() {
    // The primary carries no gain-map signal (no hdrgm XMP, no ISO 21496-1
    // version record), the MPF-listed gain map carries its own metadata.
    // The buffered reading accepted these files while the streaming reader
    // and decode's gain-map extraction reported no gain map; libultrahdr
    // 1.4.0 probes both as Ultra HDR with the gain map's parameters.
    use zenjpeg::ultrahdr::GainMapEncodingFormat;
    let (_, files) = gain_map_jpegs();
    let file = |wanted| {
        files
            .iter()
            .find(|(format, _)| *format == wanted)
            .map(|(_, jpeg)| jpeg.as_slice())
            .unwrap()
    };
    for (name, jpeg) in [
        (
            "ISO record in the gain map only",
            without_primary_iso_record(file(GainMapEncodingFormat::Iso21496)),
        ),
        (
            "hdrgm XMP in the gain map only",
            strip_app1_xmp(file(GainMapEncodingFormat::Xmp)),
        ),
    ] {
        let readers = every_reader(&jpeg);
        let expected = readers[0].1.clone();
        assert!(expected.is_some(), "{name}: buffered metadata");
        for (i, (is_ultrahdr, metadata)) in readers.iter().enumerate() {
            assert!(*is_ultrahdr, "{name}: reader {i}");
            assert_eq!(metadata, &expected, "{name}: reader {i}");
        }
    }

    // An MPF secondary without gain-map metadata, under a primary without a
    // signal, is no gain map to any of them.
    let mut gray = EncoderConfig::grayscale(80.0)
        .encode_from_bytes(16, 16, zenjpeg::encoder::PixelLayout::Gray8Srgb)
        .unwrap();
    gray.push_packed(&[100u8; 256], Unstoppable).unwrap();
    let secondary = gray.finish().unwrap();
    // Baseline: the streaming reader opens only baseline files.
    let mut primary = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .with_segments(
            zenjpeg::encode::EncoderSegments::new()
                .add_mpf_image(secondary, zenjpeg::encode::extras::MpfImageType::Undefined),
        )
        .encode_from_bytes(32, 32, zenjpeg::encoder::PixelLayout::Rgb8Srgb)
        .unwrap();
    primary
        .push_packed(&[90u8; 32 * 32 * 3], Unstoppable)
        .unwrap();
    let plain = primary.finish().unwrap();
    for (i, (is_ultrahdr, metadata)) in every_reader(&plain).iter().enumerate() {
        assert!(!is_ultrahdr && metadata.is_none(), "plain MPF: reader {i}");
    }
}

/// `jpeg` without its primary image's XMP APP1 segment (before the first SOS),
/// which precedes the MPF segment in zenjpeg's output.
fn strip_app1_xmp(jpeg: &[u8]) -> Vec<u8> {
    let mut pos = 2;
    while jpeg[pos] == 0xFF && jpeg[pos + 1] != 0xDA {
        let len = u16::from_be_bytes([jpeg[pos + 2], jpeg[pos + 3]]) as usize;
        if jpeg[pos + 1] == 0xE1 && jpeg[pos + 4..].starts_with(b"http://ns.adobe.com/xap/1.0/\0") {
            let mpf = jpeg[pos + 2 + len..]
                .windows(4)
                .position(|w| w == b"MPF\0")
                .expect("MPF after the XMP");
            assert!(mpf > 0);
            return [&jpeg[..pos], &jpeg[pos + 2 + len..]].concat();
        }
        pos += 2 + len;
    }
    panic!("no primary XMP");
}

/// `create_test_hdr` in other primaries.
fn create_test_hdr_in(primaries: UhdrColorGamut) -> UhdrRawImage {
    let hdr = create_test_hdr(64, 64);
    pixel_buffer_from_vec(
        hdr.as_view().as_strided_bytes().to_vec(),
        64,
        64,
        UhdrPixelFormat::RGBAF32,
        primaries,
        UhdrColorTransfer::Linear,
    )
    .expect("HDR buffer")
}

/// `create_test_sdr` in other primaries.
fn create_test_sdr_in(primaries: UhdrColorGamut) -> UhdrRawImage {
    let sdr = create_test_sdr(64, 64);
    pixel_buffer_from_vec(
        sdr.as_view().as_strided_bytes().to_vec(),
        64,
        64,
        UhdrPixelFormat::RGBA8,
        primaries,
        UhdrColorTransfer::Srgb,
    )
    .expect("SDR buffer")
}

fn primary_icc(jpeg: &[u8]) -> Option<Vec<u8>> {
    let decoded = Decoder::new().decode(jpeg, Unstoppable).unwrap();
    decoded.extras().unwrap().icc_profile().map(<[u8]>::to_vec)
}

#[test]
fn sdr_base_carries_an_icc_profile_for_its_primaries() {
    // zencodec#132: the `_luma` / `_with_curve` paths keep the HDR primaries
    // in the SDR base; a P3 or BT.2020 base must say so.
    use zenjpeg::ultrahdr::encode_ultrahdr_luma;
    use zenpixels::Cicp;
    use zenpixels_convert::icc_profiles::SynthesizedIcc;
    let expected = |cicp| match SynthesizedIcc::for_cicp(cicp) {
        SynthesizedIcc::Profile(icc) => icc.into_owned(),
        other => panic!("{other:?}"),
    };
    let p3 = encode_ultrahdr_luma(&create_test_hdr_in(UhdrColorGamut::DisplayP3)).unwrap();
    assert_eq!(primary_icc(&p3), Some(expected(Cicp::DISPLAY_P3)));
    let bt2020 = encode_ultrahdr_luma(&create_test_hdr_in(UhdrColorGamut::Bt2020)).unwrap();
    assert_eq!(
        primary_icc(&bt2020),
        Some(expected(Cicp::new(9, 13, 0, true)))
    );
    // The profiles say what the base holds in a `cicp` tag, which libultrahdr
    // reads before its colorant matching: P3 or BT.2020 primaries, the sRGB
    // transfer the base is encoded with. The curated profiles had no tag,
    // and the BT.2020 one carried the BT.709 curve (zenpixels#86, #87).
    for (jpeg, cicp) in [
        (&p3, Cicp::new(12, 13, 0, true)),
        (&bt2020, Cicp::new(9, 13, 0, true)),
    ] {
        let icc = primary_icc(jpeg).unwrap();
        assert_eq!(zenpixels::Cicp::from_icc(&icc), Some(cicp));
    }
    // BT.709 stays untagged: every reader assumes it.
    let bt709 = encode_ultrahdr_luma(&create_test_hdr_in(UhdrColorGamut::Bt709)).unwrap();
    assert_eq!(primary_icc(&bt709), None);
    // The gain map is still found and decoded.
    let decoded = Decoder::new().decode(&p3, Unstoppable).unwrap();
    assert!(decoded.extras().unwrap().decode_gainmap().unwrap().is_ok());
}

#[test]
fn sdr_base_keeps_the_callers_segments() {
    // The caller's ICC profile and EXIF stay; the Ultra HDR XMP replaces the
    // caller's XMP only when the format writes XMP.
    use zenjpeg::encode::EncoderSegments;
    use zenjpeg::ultrahdr::{GainMapEncodingFormat, compute_gainmap, encode_with_gainmap_format};
    let hdr = create_test_hdr_in(UhdrColorGamut::DisplayP3);
    let sdr = create_test_sdr_in(UhdrColorGamut::DisplayP3);
    let (gainmap, metadata) =
        compute_gainmap(&hdr, &sdr, &GainMapConfig::default(), &Unstoppable).unwrap();
    let icc = b"caller's own profile bytes".to_vec();
    let tiff = b"II*\0\x08\0\0\0\0\0\0\0\0\0".to_vec();
    let caller_xmp = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><caller/></x:xmpmeta>"#;
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter).with_segments(
        EncoderSegments::new()
            .set_icc(icc.clone())
            .set_exif(tiff.clone())
            .set_xmp(caller_xmp),
    );
    for format in [GainMapEncodingFormat::Both, GainMapEncodingFormat::Iso21496] {
        let jpeg = encode_with_gainmap_format(
            &sdr,
            &gainmap,
            &metadata,
            &config,
            75.0,
            format,
            Unstoppable,
        )
        .unwrap();
        let decoded = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
        let extras = decoded.extras().unwrap();
        assert_eq!(extras.icc_profile(), Some(&icc[..]), "{format:?}");
        assert_eq!(
            extras.exif(),
            Some(&[b"Exif\0\0".as_slice(), &tiff].concat()[..]),
            "{format:?}"
        );
        let xmp = extras.xmp().unwrap();
        match format {
            GainMapEncodingFormat::Iso21496 => assert!(xmp.contains("<caller/>"), "{xmp}"),
            _ => assert!(
                xmp.contains("hdrgm:Version") && !xmp.contains("<caller/>"),
                "{xmp}"
            ),
        }
        assert!(extras.is_ultrahdr(), "{format:?}");
    }
}

#[test]
fn sdr_base_in_a_gamut_without_a_profile_is_an_error() {
    // Adobe RGB with the sRGB transfer has no bundled profile: writing the
    // base untagged would mislabel it, so the encode fails and says why.
    use zenjpeg::ultrahdr::{compute_gainmap, encode_with_gainmap};
    let hdr = create_test_hdr_in(UhdrColorGamut::AdobeRgb);
    let sdr = create_test_sdr_in(UhdrColorGamut::AdobeRgb);
    let (gainmap, metadata) =
        compute_gainmap(&hdr, &sdr, &GainMapConfig::default(), &Unstoppable).unwrap();
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let err = encode_with_gainmap(&sdr, &gainmap, &metadata, &config, 75.0, Unstoppable)
        .expect_err("no profile for Adobe RGB with the sRGB transfer");
    assert!(err.to_string().contains("supply one"), "{err}");
    // With the caller's profile it encodes.
    let config = config.with_segments(
        zenjpeg::encode::EncoderSegments::new().set_icc(b"an Adobe RGB profile".to_vec()),
    );
    assert!(encode_with_gainmap(&sdr, &gainmap, &metadata, &config, 75.0, Unstoppable).is_ok());
}

#[cfg(feature = "inventory")]
#[test]
fn inventory_marks_the_selected_iso_gain_map_record() {
    use zencodec::decode::{DecodeJob, DecoderConfig};
    use zencodec::inventory::{Disposition, MetadataKind, PartKind};
    for (format, jpeg) in gain_map_jpegs().1 {
        if format == zenjpeg::ultrahdr::GainMapEncodingFormat::Xmp {
            continue;
        }
        let offset = jpeg
            .windows(zenmeta::gainmap::ISO_21496_1_URN.len())
            .rposition(|bytes| bytes == zenmeta::gainmap::ISO_21496_1_URN)
            .unwrap() as u64;
        for render in [
            zencodec::gainmap::GainMapRender::Components,
            zencodec::gainmap::GainMapRender::BaseOnly,
        ] {
            let inventory = zenjpeg::JpegDecoderConfig::new()
                .job()
                .with_gain_map_render(render)
                .inventory(&jpeg)
                .unwrap();
            inventory.validate().unwrap();
            let record = inventory
                .parts()
                .iter()
                .find(|part| part.kind() == PartKind::Segment && part.range().contains(&offset))
                .unwrap();
            assert_eq!(
                record.disposition() == Disposition::Metadata(MetadataKind::GainMap),
                render == zencodec::gainmap::GainMapRender::Components,
                "{format:?}/{render:?}: {record:?}"
            );
        }
    }
}

#[test]
fn explicit_gain_map_policy_preserves_display_and_removes_private_metadata() {
    use zenjpeg::ultrahdr::{GainMapEncodingFormat, compute_gainmap, encode_with_gainmap_metadata};
    let hdr = create_test_hdr_in(UhdrColorGamut::DisplayP3);
    let sdr = create_test_sdr_in(UhdrColorGamut::DisplayP3);
    let (gainmap, metadata) =
        compute_gainmap(&hdr, &sdr, &GainMapConfig::default(), &Unstoppable).unwrap();
    let mut exif = zenmeta::exif::Exif::new(zenmeta::exif::TextEncoding::Ascii);
    exif.set_orientation(zencodec::Orientation::Rotate90);
    exif.set_artist("PRIVATE-ARTIST");
    let source = zencodec::Metadata::none()
        .with_orientation(zencodec::Orientation::Rotate90)
        .with_exif(zenmeta::exif::serialize(&exif))
        .with_cicp(zencodec::Cicp::DISPLAY_P3);
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .with_segments(zenjpeg::encode::EncoderSegments::new().add_comment("PRIVATE-COMMENT"));
    for format in [GainMapEncodingFormat::Iso21496, GainMapEncodingFormat::Both] {
        let jpeg = encode_with_gainmap_metadata(
            &sdr,
            &gainmap,
            &metadata,
            &config,
            75.0,
            format,
            &source,
            &zencodec::MetadataPolicy::ColorAndRotation,
            Unstoppable,
        )
        .unwrap();
        assert!(!jpeg.windows(8).any(|w| w == b"PRIVATE-"));
        let decoded = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
        let extras = decoded.extras().unwrap();
        assert!(extras.icc_profile().is_some());
        assert_eq!(
            zenmeta::exif::Exif::parse(extras.exif().unwrap())
                .unwrap()
                .orientation(),
            Some(zencodec::Orientation::Rotate90)
        );
        assert!(extras.ultrahdr_metadata().unwrap().is_ok());
        if matches!(format, GainMapEncodingFormat::Iso21496) {
            assert!(extras.xmp().is_none());
        }
    }
    let source = source.with_xmp(b"<private/>".as_slice());
    assert!(
        encode_with_gainmap_metadata(
            &sdr,
            &gainmap,
            &metadata,
            &config,
            75.0,
            GainMapEncodingFormat::Both,
            &source,
            &zencodec::MetadataPolicy::PreserveExact,
            Unstoppable,
        )
        .is_err()
    );
}

#[test]
fn convenience_hdr_readers_retain_display_p3_primaries() {
    use zenjpeg::ultrahdr::{
        compute_gainmap, create_hdr_reconstructor, decode_ultrahdr, decode_ultrahdr_hdr,
        encode_with_gainmap,
    };
    let hdr = create_test_hdr_in(UhdrColorGamut::DisplayP3);
    let sdr = create_test_sdr_in(UhdrColorGamut::DisplayP3);
    let (gainmap, metadata) =
        compute_gainmap(&hdr, &sdr, &GainMapConfig::default(), &Unstoppable).unwrap();
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    let jpeg = encode_with_gainmap(&sdr, &gainmap, &metadata, &config, 75.0, Unstoppable).unwrap();
    let base = decode_ultrahdr(&jpeg).unwrap();
    assert_eq!(rgb_primaries(base.format()), UhdrColorGamut::DisplayP3);
    let output =
        decode_ultrahdr_hdr(&jpeg, 4.0, zenjpeg::ultrahdr::HdrOutputFormat::LinearFloat).unwrap();
    assert_eq!(rgb_primaries(output.format()), UhdrColorGamut::DisplayP3);
    let decoded = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
    let rows = create_hdr_reconstructor(
        decoded.width(),
        decoded.height(),
        decoded.extras().unwrap(),
        4.0,
    )
    .unwrap();
    assert_eq!(rows.gamut(), UhdrColorGamut::DisplayP3);
}

#[cfg(feature = "zencodec")]
#[test]
fn codec_hdr_matches_native_for_iso_aliases_and_wide_gamut() {
    use zencodec::decode::{Decode, DecodeJob, DecoderConfig};
    use zenjpeg::ultrahdr::{HdrOutputFormat, decode_ultrahdr_hdr, encode_ultrahdr_luma};
    let mut files: Vec<Vec<u8>> = gain_map_jpegs()
        .1
        .into_iter()
        .map(|(_, jpeg)| jpeg)
        .collect();
    let mut aliased = files[0].clone();
    for i in 0..aliased.len().saturating_sub(4) {
        if &aliased[i..i + 5] == b"hdrgm" {
            aliased[i..i + 5].copy_from_slice(b"other");
        }
    }
    files.push(aliased);
    files.push(encode_ultrahdr_luma(&create_test_hdr_in(UhdrColorGamut::DisplayP3)).unwrap());
    for (index, jpeg) in files.iter().enumerate() {
        let expected = decode_ultrahdr_hdr(jpeg, 4.0, HdrOutputFormat::LinearFloat).unwrap();
        let actual = zenjpeg::JpegDecoderConfig::new()
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .with_gain_map_render(zencodec::gainmap::GainMapRender::ReconstructHdr {
                target_headroom: Some(4.0),
            })
            .decoder(std::borrow::Cow::Borrowed(jpeg), &[])
            .unwrap()
            .decode()
            .unwrap();
        let (r, g, b) = rgb_primaries(expected.format()).chromaticity().unwrap();
        assert_eq!(
            actual
                .info()
                .source_color
                .mastering_display
                .unwrap()
                .primaries_xy,
            [[r.0, r.1], [g.0, g.1], [b.0, b.1]]
        );
        #[cfg(feature = "inventory")]
        {
            use zencodec::inventory::{Disposition, MetadataKind};
            let inventory = zenjpeg::JpegDecoderConfig::new()
                .job()
                .with_gain_map_render(zencodec::gainmap::GainMapRender::ReconstructHdr {
                    target_headroom: Some(4.0),
                })
                .inventory(jpeg)
                .unwrap();
            assert!(
                inventory
                    .parts()
                    .iter()
                    .any(|part| part.disposition() == Disposition::Metadata(MetadataKind::GainMap)),
                "file {index}"
            );
        }
        assert_eq!(actual.pixels().format(), expected.format(), "file {index}");
        assert_eq!(
            actual.pixels().as_strided_bytes(),
            expected.as_view().as_strided_bytes(),
            "file {index}"
        );
    }
}

#[cfg(all(feature = "zencodec", feature = "inventory"))]
#[test]
fn codec_hdr_policy_agrees_with_inventory() {
    use zencodec::decode::{Decode, DecodeJob, DecodePolicy, DecoderConfig};
    use zencodec::inventory::{Disposition, PartKind};
    let xmp = gain_map_jpegs().1.remove(0).1;
    let p3 =
        zenjpeg::ultrahdr::encode_ultrahdr_luma(&create_test_hdr_in(UhdrColorGamut::DisplayP3))
            .unwrap();
    for (jpeg, policy) in [
        (&xmp, DecodePolicy::none().with_allow_xmp(false)),
        (&p3, DecodePolicy::none().with_allow_icc(false)),
    ] {
        let job = || {
            zenjpeg::JpegDecoderConfig::new()
                .job()
                .try_with_policy(policy)
                .unwrap()
                .with_gain_map_render(zencodec::gainmap::GainMapRender::ReconstructHdr {
                    target_headroom: Some(4.0),
                })
        };
        let err = job()
            .decoder(std::borrow::Cow::Borrowed(jpeg), &[])
            .unwrap()
            .decode()
            .unwrap_err();
        assert!(err.to_string().contains("policy"), "{err}");
        let inventory = job().inventory(jpeg).unwrap();
        let scan = inventory
            .parts()
            .iter()
            .find(|p| p.kind() == PartKind::ScanData)
            .unwrap();
        assert_eq!(scan.disposition(), Disposition::Skipped);
    }
}

#[cfg(feature = "zencodec")]
#[test]
fn codec_hdr_color_conversion_follows_gainmap_application() {
    use zencodec::decode::{Decode, DecodeJob, DecoderConfig};
    use zenjpeg::color::icc::TargetColorSpace;
    let jpeg =
        zenjpeg::ultrahdr::encode_ultrahdr_luma(&create_test_hdr_in(UhdrColorGamut::DisplayP3))
            .unwrap();
    let native = zenjpeg::ultrahdr::decode_ultrahdr_hdr(
        &jpeg,
        4.0,
        zenjpeg::ultrahdr::HdrOutputFormat::LinearFloat,
    )
    .unwrap();
    let mut config = zenjpeg::JpegDecoderConfig::new();
    *config.inner_mut() = config
        .inner()
        .clone()
        .correct_color(Some(TargetColorSpace::Srgb));
    let got = config
        .job()
        .with_orientation(zencodec::OrientationHint::Preserve)
        .with_gain_map_render(zencodec::gainmap::GainMapRender::ReconstructHdr {
            target_headroom: Some(4.0),
        })
        .decoder(std::borrow::Cow::Borrowed(&jpeg), &[])
        .unwrap()
        .decode()
        .unwrap();
    let descriptor = native
        .format()
        .clone()
        .with_primaries(UhdrColorGamut::Bt709)
        .unwrap();
    let mut expected =
        zenpixels::PixelBuf::new(native.width(), native.height(), descriptor.clone()).unwrap();
    let converter = zenpixels_convert::RowPlan::build(
        native.format().clone(),
        descriptor.clone(),
        &zenpixels_convert::ConvertPolicy::default()
            .with_gamut(zenpixels_convert::GamutPolicy::PreserveExtended),
        None,
    )
    .unwrap();
    for row in 0..native.height() {
        converter
            .convert_row_at(
                row,
                native.as_view().row(row),
                expected.as_view_mut().row_mut(row),
                native.width(),
            )
            .unwrap();
    }
    assert_eq!(got.pixels().format(), &descriptor);
    assert_eq!(
        got.pixels().as_strided_bytes(),
        expected.as_view().as_strided_bytes()
    );
}

#[cfg(all(feature = "zencodec", feature = "inventory"))]
#[test]
#[allow(deprecated)] // Exercises the legacy decode policy setter.
fn codec_hdr_obeys_progressive_policy() {
    use zencodec::decode::{Decode, DecodeJob, DecodePolicy, DecoderConfig};
    use zencodec::inventory::{Disposition, PartKind};
    let hdr = create_test_hdr(64, 64);
    let sdr = create_test_sdr(64, 64);
    let (gainmap, metadata) =
        zenjpeg::ultrahdr::compute_gainmap(&hdr, &sdr, &GainMapConfig::default(), &Unstoppable)
            .unwrap();
    let jpeg = zenjpeg::ultrahdr::encode_with_gainmap(
        &sdr,
        &gainmap,
        &metadata,
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter).progressive(true),
        75.0,
        Unstoppable,
    )
    .unwrap();
    let job = || {
        zenjpeg::JpegDecoderConfig::new()
            .job()
            .try_with_policy(DecodePolicy::none().with_allow_progressive(false))
            .unwrap()
            .with_gain_map_render(zencodec::gainmap::GainMapRender::ReconstructHdr {
                target_headroom: Some(4.0),
            })
    };
    let err = job()
        .decoder(std::borrow::Cow::Borrowed(&jpeg), &[])
        .unwrap()
        .decode()
        .unwrap_err();
    assert!(
        err.to_string().contains("progressive JPEG rejected"),
        "{err}"
    );
    let inventory = job().inventory(&jpeg).unwrap();
    assert_eq!(
        inventory
            .parts()
            .iter()
            .find(|p| p.kind() == PartKind::ScanData)
            .unwrap()
            .disposition(),
        Disposition::Skipped
    );
}

/// Count of ICC chunk sets (chunks numbered 1) among `jpeg`'s APP2 segments.
fn icc_chunk_sets(jpeg: &[u8]) -> usize {
    zenjpeg::container::iter(jpeg)
        .filter(|s| {
            matches!(s.kind, zenjpeg::container::MarkerKind::App(2))
                && s.payload.starts_with(b"ICC_PROFILE\0")
                && s.payload.get(12) == Some(&1)
        })
        .count()
}

#[test]
fn xyb_sdr_base_carries_only_its_own_profile() {
    // XYB writes its own ICC profile and converts its input as sRGB. A P3
    // base got a second, Display P3 profile set next to the XYB one (and
    // libjpeg-turbo's read_icc_profile rejects duplicate sets); a caller's
    // profile did the same.
    use zenjpeg::encode::EncoderSegments;
    use zenjpeg::encoder::XybSubsampling;
    use zenjpeg::ultrahdr::{compute_gainmap, encode_with_gainmap};
    let xyb = EncoderConfig::xyb(85.0, XybSubsampling::BQuarter);
    let encode = |primaries, config: &EncoderConfig| {
        let hdr = create_test_hdr_in(primaries);
        let sdr = create_test_sdr_in(primaries);
        let (gm, meta) =
            compute_gainmap(&hdr, &sdr, &GainMapConfig::default(), &Unstoppable).unwrap();
        encode_with_gainmap(&sdr, &gm, &meta, config, 75.0, Unstoppable)
    };
    let srgb = encode(UhdrColorGamut::Bt709, &xyb).unwrap();
    assert_eq!(icc_chunk_sets(&srgb), 1);
    assert!(encode(UhdrColorGamut::DisplayP3, &xyb).is_err());
    let with_caller_icc = xyb
        .clone()
        .with_segments(EncoderSegments::new().set_icc(b"caller profile".to_vec()));
    assert!(encode(UhdrColorGamut::Bt709, &with_caller_icc).is_err());
}

#[test]
fn iso21496_drops_a_callers_gain_map_xmp() {
    // A caller XMP preserved from an Ultra HDR source names the source's
    // gain map (hdrgm properties, a GContainer Item:Length). Iso21496 writes
    // no XMP of its own and kept that packet; Xmp and Both replace it.
    use zenjpeg::encode::EncoderSegments;
    use zenjpeg::ultrahdr::{GainMapEncodingFormat, compute_gainmap, encode_with_gainmap_format};
    let hdr = create_test_hdr_in(UhdrColorGamut::Bt709);
    let sdr = create_test_sdr_in(UhdrColorGamut::Bt709);
    let (gm, meta) = compute_gainmap(&hdr, &sdr, &GainMapConfig::default(), &Unstoppable).unwrap();
    let stale = zenjpeg::container::generate_primary_xmp(123_456);
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .with_segments(EncoderSegments::new().set_xmp(&stale));
    let jpeg = encode_with_gainmap_format(
        &sdr,
        &gm,
        &meta,
        &config,
        75.0,
        GainMapEncodingFormat::Iso21496,
        Unstoppable,
    )
    .unwrap();
    assert!(!jpeg.windows(6).any(|w| w == b"hdrgm:"));
    assert!(!jpeg.windows(6).any(|w| w == b"123456"));
    let decoded = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
    assert!(decoded.extras().unwrap().is_ultrahdr());
}

#[test]
fn bt709_base_with_another_transfer_is_not_left_untagged() {
    // Untagged means sRGB. BT.709 primaries short-circuited to "no profile"
    // whatever the transfer, so a linear base was written untagged and read
    // as sRGB. It now gets a profile (zencodec's icc-db) or is an error.
    use zenjpeg::ultrahdr::{compute_gainmap, encode_with_gainmap};
    let hdr = create_test_hdr_in(UhdrColorGamut::Bt709);
    let sdr = create_test_sdr_in(UhdrColorGamut::Bt709);
    let (gm, meta) = compute_gainmap(&hdr, &sdr, &GainMapConfig::default(), &Unstoppable).unwrap();
    let linear = pixel_buffer_from_vec(
        sdr.as_view().as_strided_bytes().to_vec(),
        64,
        64,
        UhdrPixelFormat::RGBA8,
        UhdrColorGamut::Bt709,
        UhdrColorTransfer::Linear,
    )
    .unwrap();
    let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
    match encode_with_gainmap(&linear, &gm, &meta, &config, 75.0, Unstoppable) {
        Ok(jpeg) => assert!(primary_icc(&jpeg).is_some(), "linear base written untagged"),
        Err(e) => assert!(e.to_string().contains("profile"), "{e}"),
    }
    // The sRGB base stays untagged.
    let srgb = encode_with_gainmap(&sdr, &gm, &meta, &config, 75.0, Unstoppable).unwrap();
    assert_eq!(primary_icc(&srgb), None);
}
