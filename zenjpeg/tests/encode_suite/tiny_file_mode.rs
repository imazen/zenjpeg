//! Integration tests for automatic tiny-file shared Huffman tables.
//!
//! Baseline-sequential YCbCr and grayscale encodes automatically emit a
//! two-table shared DHT (`Td=0, Ta=0`) when it strictly beats the four-table
//! layout:
//! - Grayscale always uses two tables (~208 B pure header saving).
//! - Color baseline-sequential runs an exact byte-gated trial (<= 32 KiB)
//!   and emits whichever of 4-table vs 2-table is smaller.
//! - All outputs decode cleanly through zenjpeg's own decoder.

#[path = "../../src/test_utils.rs"]
mod test_utils;

use test_utils::{TestImage, generate_gradient_d};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout, XybSubsampling};

// ---------- helpers ---------------------------------------------------------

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

fn solid_gray_image(width: u32, height: u32) -> Vec<u8> {
    generate_gradient_d(width, height, 1).pixels
}

fn solid_rgb_image(width: u32, height: u32) -> TestImage {
    generate_gradient_d(width, height, 3)
}

fn baseline_ycbcr(q: u8) -> EncoderConfig {
    EncoderConfig::ycbcr(q, ChromaSubsampling::Quarter).progressive(false)
}

fn baseline_ycbcr_444(q: u8) -> EncoderConfig {
    EncoderConfig::ycbcr(q, ChromaSubsampling::None).progressive(false)
}

fn baseline_grayscale(q: u8) -> EncoderConfig {
    EncoderConfig::grayscale(q).progressive(false)
}

/// Count the total number of Huffman tables declared across all `DHT` (`0xFFC4`)
/// markers before `SOS` (`0xFFDA`).
fn count_dht_tables(jpeg: &[u8]) -> usize {
    assert!(jpeg.starts_with(&[0xFF, 0xD8]), "missing SOI");
    let mut i = 2;
    let mut count = 0usize;
    while i + 1 < jpeg.len() {
        assert_eq!(jpeg[i], 0xFF, "expected marker at offset {i}");
        while i < jpeg.len() && jpeg[i] == 0xFF {
            i += 1;
        }
        if i >= jpeg.len() {
            break;
        }
        let marker = jpeg[i];
        i += 1;
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        if (0xD0..=0xD8).contains(&marker) || marker == 0x01 {
            continue;
        }
        let len = u16::from_be_bytes([jpeg[i], jpeg[i + 1]]) as usize;
        let payload_start = i + 2;
        let payload_end = i + len;
        if marker == 0xC4 {
            let mut pos = payload_start;
            while pos < payload_end {
                let _tc_th = jpeg[pos];
                pos += 1;
                let num_syms: usize = jpeg[pos..pos + 16].iter().map(|&b| b as usize).sum();
                pos += 16 + num_syms;
                count += 1;
            }
            assert_eq!(pos, payload_end, "malformed DHT segment");
        }
        i = payload_end;
    }
    count
}

fn decode_zenjpeg(jpeg: &[u8]) {
    use zenjpeg::decoder::Decoder;
    let decoder = Decoder::new();
    let decoded = decoder
        .decode(jpeg, enough::Unstoppable)
        .expect("zenjpeg decoder rejected baseline JPEG");
    assert!(decoded.width() > 0 && decoded.height() > 0);
    let pixels = decoded
        .pixels_u8()
        .expect("u8 pixels expected for sRGB roundtrip");
    assert!(
        !pixels.is_empty(),
        "decoded pixel buffer unexpectedly empty"
    );
}

// ---------- automatic tiny-table selection ----------------------------------

#[test]
fn small_color_images_activate_shared_two_table_dht() {
    for (w, h) in [(64, 64), (128, 128), (144, 144)] {
        let img = solid_rgb_image(w, h);
        let cfg = baseline_ycbcr(85);
        let jpeg = encode_rgb(w, h, &img.pixels, &cfg).unwrap();
        assert_eq!(
            count_dht_tables(&jpeg),
            2,
            "expected shared 2-table DHT for {w}x{h} 4:2:0 gradient (len={})",
            jpeg.len()
        );
        // Encoding twice must be deterministic.
        let again = encode_rgb(w, h, &img.pixels, &cfg).unwrap();
        assert_eq!(jpeg, again, "baseline encode must be deterministic");
        decode_zenjpeg(&jpeg);
    }

    // Large flat image (768x768): huge pixel count, tiny byte count (<32 KiB) ->
    // exact byte-gated trial still activates 2-table shared DHT.
    let flat = vec![128u8; 768 * 768 * 3];
    let jpeg_flat = encode_rgb(768, 768, &flat, &baseline_ycbcr(85)).unwrap();
    assert_eq!(
        count_dht_tables(&jpeg_flat),
        2,
        "expected shared 2-table DHT for 768x768 flat image (len={})",
        jpeg_flat.len()
    );
    decode_zenjpeg(&jpeg_flat);
}

#[test]
fn four_table_dht_kept_when_standard_wins_or_exceeds_byte_gate() {
    // 128x128 4:4:4 gradient: 4-table beats shared 2-table.
    let img = solid_rgb_image(128, 128);
    let jpeg_444 = encode_rgb(128, 128, &img.pixels, &baseline_ycbcr_444(85)).unwrap();
    assert_eq!(
        count_dht_tables(&jpeg_444),
        4,
        "expected 4-table DHT for 128x128 4:4:4 (len={})",
        jpeg_444.len()
    );
    decode_zenjpeg(&jpeg_444);

    // 256x256 noisy RGB: far above the 32 KiB trial gate -> emits 4-table DHT.
    let mut noisy = Vec::with_capacity(256 * 256 * 3);
    let mut state = 0x51A7_9E37_79B9_7F4Au64;
    for _ in 0..256 * 256 * 3 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        noisy.push((state >> 32) as u8);
    }
    let jpeg_noisy = encode_rgb(256, 256, &noisy, &baseline_ycbcr(85)).unwrap();
    assert!(jpeg_noisy.len() > 32 * 1024);
    assert_eq!(count_dht_tables(&jpeg_noisy), 4);
    decode_zenjpeg(&jpeg_noisy);
}

#[test]
fn grayscale_always_uses_two_table_dht_even_for_large_noisy_images() {
    for (w, h) in [(32, 32), (512, 512)] {
        let pixels = solid_gray_image(w, h);
        let jpeg = encode_gray(w, h, &pixels, &baseline_grayscale(85)).unwrap();
        assert_eq!(
            count_dht_tables(&jpeg),
            2,
            "grayscale {w}x{h} must emit 2 DHT tables"
        );
        decode_zenjpeg(&jpeg);
    }

    // Large noisy grayscale (>32 KiB): structural dominance still uses 2 tables.
    let mut pixels = Vec::with_capacity(640 * 640);
    let mut state = 0xA076_1D64_78BD_642Fu64;
    for _ in 0..640 * 640 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        pixels.push((state >> 32) as u8);
    }
    let jpeg = encode_gray(640, 640, &pixels, &baseline_grayscale(85)).unwrap();
    assert!(jpeg.len() > 32 * 1024);
    assert_eq!(
        count_dht_tables(&jpeg),
        2,
        "large noisy grayscale must still emit 2 DHT tables"
    );
    decode_zenjpeg(&jpeg);
}

#[test]
fn xyb_and_rgb_sequential_and_smallest_roundtrip_cleanly() {
    use zenjpeg::encoder::ProgressiveScanMode;

    let img = solid_rgb_image(64, 64);
    let cfg = EncoderConfig::xyb(85, XybSubsampling::Full).progressive(false);
    let a = encode_rgb(64, 64, &img.pixels, &cfg).unwrap();
    let b = encode_rgb(64, 64, &img.pixels, &cfg).unwrap();
    assert_eq!(a, b);
    decode_zenjpeg(&a);

    // Exercise Smallest with XYB and RGB passthrough (both skip the YCbCr tiny candidate).
    let small = solid_rgb_image(16, 16);
    for cfg in [
        EncoderConfig::xyb(85, XybSubsampling::Full).progressive(ProgressiveScanMode::Smallest),
        EncoderConfig::rgb(85).progressive(ProgressiveScanMode::Smallest),
    ] {
        let jpeg = encode_rgb(16, 16, &small.pixels, &cfg).unwrap();
        decode_zenjpeg(&jpeg);
    }
}
