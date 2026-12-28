//! Integration tests for native 4-component CMYK (APP14 transform 0) and
//! YCCK (APP14 transform 2) JPEG encoding (issue #365).

use enough::Unstoppable;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use zenjpeg::decoder::{Decoder, PixelFormat};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, HuffmanStrategy, PixelLayout};
use zenjpeg::huffman::optimize::HuffmanTableSet;

/// Build a synthetic Adobe-inverted CMYK image (`0` = 100% ink, `255` = 0% ink)
/// with distinct C, M, Y, K quadrants, smooth gradients, and a K-only bar so
/// channel swaps, inversion errors, or subsampling bugs stand out immediately.
fn make_cmyk_pattern(w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![255u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 4;
            let u = ((x * 255) / w.max(1)) as u8;
            let v = ((y * 255) / h.max(1)) as u8;
            let (c, m, y_ink, k) = if y < h / 4 {
                // Pure cyan gradient (only C varies, M=Y=K=255 no ink)
                (u, 255, 255, 255)
            } else if y < h / 2 {
                // Pure magenta + black gradient
                (255, u, 255, 255u8.saturating_sub(v / 2))
            } else if y < (3 * h) / 4 {
                // Pure yellow + independent K ramp
                (255, 255, u, u)
            } else {
                // All four channels active with smooth spatial variation
                (
                    u.wrapping_add(30),
                    255u8.saturating_sub(v),
                    ((u as u16 + v as u16) / 2) as u8,
                    (u ^ (v >> 2)).clamp(24, 232),
                )
            };
            out[idx] = c;
            out[idx + 1] = m;
            out[idx + 2] = y_ink;
            out[idx + 3] = k;
        }
    }
    out
}

/// Solid 4-channel patches covering pure C, M, Y, K, white (no ink), and black (all ink).
fn make_cmyk_patches(w: usize, h: usize) -> Vec<u8> {
    let patches: [[u8; 4]; 6] = [
        [0, 255, 255, 255],   // 100% Cyan
        [255, 0, 255, 255],   // 100% Magenta
        [255, 255, 0, 255],   // 100% Yellow
        [255, 255, 255, 0],   // 100% Key (Black)
        [255, 255, 255, 255], // White (no ink)
        [64, 128, 192, 48],   // Mixed 4-channel ink
    ];
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        let band = (y * patches.len() / h).min(patches.len() - 1);
        let px = patches[band];
        for x in 0..w {
            let idx = (y * w + x) * 4;
            out[idx..idx + 4].copy_from_slice(&px);
        }
    }
    out
}

#[derive(Debug)]
struct ParsedMarkers {
    has_jfif: bool,
    adobe_transform: Option<u8>,
    sof_marker: u8,
    num_components: u8,
    comp_ids: Vec<u8>,
    sampling: Vec<(u8, u8)>,
    has_dri: bool,
}

fn parse_markers(jpeg: &[u8]) -> ParsedMarkers {
    assert!(jpeg.len() >= 4 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);
    let mut pos = 2;
    let mut has_jfif = false;
    let mut adobe_transform = None;
    let mut sof_marker = 0;
    let mut num_components = 0;
    let mut comp_ids = Vec::new();
    let mut sampling = Vec::new();
    let mut has_dri = false;

    while pos + 2 <= jpeg.len() {
        while pos < jpeg.len() && jpeg[pos] != 0xFF {
            pos += 1;
        }
        while pos < jpeg.len() && jpeg[pos] == 0xFF {
            pos += 1;
        }
        if pos >= jpeg.len() {
            break;
        }
        let marker = jpeg[pos];
        pos += 1;
        if marker == 0xD9 || marker == 0x00 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        assert!(pos + 2 <= jpeg.len(), "truncated marker 0x{marker:02X}");
        let len = u16::from_be_bytes([jpeg[pos], jpeg[pos + 1]]) as usize;
        assert!(len >= 2 && pos + len <= jpeg.len());
        let payload = &jpeg[pos + 2..pos + len];
        match marker {
            0xE0 if payload.starts_with(b"JFIF\0") => has_jfif = true,
            0xEE if payload.len() >= 12 && payload.starts_with(b"Adobe") => {
                adobe_transform = Some(payload[11]);
            }
            0xDD => has_dri = true,
            0xC0..=0xC2 => {
                sof_marker = marker;
                num_components = payload[5];
                for i in 0..num_components as usize {
                    let base = 6 + i * 3;
                    comp_ids.push(payload[base]);
                    let hv = payload[base + 1];
                    sampling.push((hv >> 4, hv & 0x0F));
                }
            }
            0xDA => break,
            _ => {}
        }
        pos += len;
    }

    ParsedMarkers {
        has_jfif,
        adobe_transform,
        sof_marker,
        num_components,
        comp_ids,
        sampling,
        has_dri,
    }
}

fn decode_with_jpeg_decoder(jpeg: &[u8]) -> (u16, u16, Vec<u8>) {
    let mut dec = jpeg_decoder::Decoder::new(jpeg);
    let mut pixels = dec.decode().expect("jpeg-decoder must decode 4-comp JPEG");
    let info = dec.info().expect("info");
    assert_eq!(
        info.pixel_format,
        jpeg_decoder::PixelFormat::CMYK32,
        "independent jpeg-decoder must report CMYK32"
    );
    // `jpeg-decoder`'s `CMYK32` outputs non-inverted ink levels (0 = no ink,
    // 255 = full ink) by inverting Adobe APP14 CMYK/YCCK samples on decode.
    // Convert back to Adobe-inverted polarity to compare directly with zenjpeg
    // (`PixelFormat::Cmyk` / `CMYK8_INVERTED`) and libjpeg.
    for v in &mut pixels {
        *v = 255 - *v;
    }
    (info.width, info.height, pixels)
}

fn max_channel_diff(a: &[u8], b: &[u8]) -> [u8; 4] {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len() % 4, 0);
    let mut max = [0u8; 4];
    for base in (0..a.len()).step_by(4) {
        for c in 0..4 {
            max[c] = max[c].max(a[base + c].abs_diff(b[base + c]));
        }
    }
    max
}

fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: u64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| u64::from(x.abs_diff(y)))
        .sum();
    sum as f64 / a.len() as f64
}

#[test]
fn cmyk_baseline_and_progressive_roundtrip_and_oracle_parity() {
    let (w, h) = (37u32, 29u32); // non-MCU-aligned dimensions
    let src = make_cmyk_pattern(w as usize, h as usize);

    for (progressive, huffman, restart_rows) in [
        (false, HuffmanStrategy::Optimize, 0u16),
        (false, HuffmanStrategy::Fixed, 0u16),
        (false, HuffmanStrategy::FixedAnnexK, 1u16),
        (true, HuffmanStrategy::Optimize, 0u16),
    ] {
        let config = EncoderConfig::cmyk(95)
            .progressive(progressive)
            .huffman(huffman.clone())
            .restart_mcu_rows_exact(restart_rows);
        let jpeg = config
            .encode_bytes(&src, w, h, PixelLayout::Cmyk8)
            .expect("CMYK encode must succeed");

        let markers = parse_markers(&jpeg);
        assert!(!markers.has_jfif, "CMYK JPEG must not emit JFIF APP0");
        assert_eq!(
            markers.adobe_transform,
            Some(0),
            "CMYK JPEG must emit Adobe APP14 transform=0"
        );
        assert_eq!(markers.num_components, 4);
        assert_eq!(markers.comp_ids, vec![1, 2, 3, 4]);
        assert_eq!(markers.sampling, vec![(1, 1), (1, 1), (1, 1), (1, 1)]);
        assert_eq!(markers.sof_marker, if progressive { 0xC2 } else { 0xC0 });
        if !progressive && restart_rows > 0 {
            assert!(markers.has_dri, "DRI expected when restart_rows > 0");
        }

        // Decode with zenjpeg directly to 4-channel CMYK.
        let mut zen_px = vec![0u8; (w * h * 4) as usize];
        let written = Decoder::new()
            .decode_into(&jpeg, PixelFormat::Cmyk, &mut zen_px, Unstoppable)
            .expect("zenjpeg must decode CMYK JPEG");
        assert_eq!(written, zen_px.len());
        assert!(
            mean_abs_diff(&src, &zen_px) < 1.5,
            "CMYK Q95 round-trip MAD too high: {}",
            mean_abs_diff(&src, &zen_px)
        );

        // Independent oracle: jpeg-decoder crate.
        let (ow, oh, oracle_px) = decode_with_jpeg_decoder(&jpeg);
        assert_eq!((ow as u32, oh as u32), (w, h));
        let parity = max_channel_diff(&zen_px, &oracle_px);
        assert!(
            parity.iter().all(|&d| d <= 2),
            "zenjpeg vs jpeg-decoder CMYK parity diff too high: {parity:?}"
        );
    }
}

#[test]
fn ycck_all_subsamplings_baseline_and_progressive_oracle_parity() {
    let (w, h) = (45u32, 35u32); // non-MCU-aligned for both 8x8 and 16x16 MCUs
    let src = make_cmyk_pattern(w as usize, h as usize);

    let subsamplings = [
        (ChromaSubsampling::None, (1u8, 1u8)),
        (ChromaSubsampling::HalfHorizontal, (2, 1)),
        (ChromaSubsampling::HalfVertical, (1, 2)),
        (ChromaSubsampling::Quarter, (2, 2)),
    ];

    for (sub, expected_yk) in subsamplings {
        for progressive in [false, true] {
            let config = EncoderConfig::ycck(95, sub).progressive(progressive);
            let jpeg = config
                .encode_bytes(&src, w, h, PixelLayout::Cmyk8)
                .expect("YCCK encode must succeed");

            let markers = parse_markers(&jpeg);
            assert!(!markers.has_jfif, "YCCK JPEG must not emit JFIF APP0");
            assert_eq!(
                markers.adobe_transform,
                Some(2),
                "YCCK JPEG must emit Adobe APP14 transform=2"
            );
            assert_eq!(markers.num_components, 4);
            assert_eq!(markers.comp_ids, vec![1, 2, 3, 4]);
            assert_eq!(
                markers.sampling,
                vec![expected_yk, (1, 1), (1, 1), expected_yk],
                "Y and K must share sampling {expected_yk:?}, Cb/Cr must be 1x1"
            );
            assert_eq!(markers.sof_marker, if progressive { 0xC2 } else { 0xC0 });

            let mut zen_px = vec![0u8; (w * h * 4) as usize];
            let written = Decoder::new()
                .decode_into(&jpeg, PixelFormat::Cmyk, &mut zen_px, Unstoppable)
                .expect("zenjpeg must decode YCCK JPEG");
            assert_eq!(written, zen_px.len());
            // Independent oracle: jpeg-decoder crate must closely match zenjpeg
            // on the exact same bitstream across all 4 subsampling geometries.
            let (ow, oh, oracle_px) = decode_with_jpeg_decoder(&jpeg);
            assert_eq!((ow as u32, oh as u32), (w, h));
            let oracle_mad = mean_abs_diff(&zen_px, &oracle_px);
            assert!(
                oracle_mad < 1.5,
                "zenjpeg vs jpeg-decoder YCCK ({sub:?}, prog={progressive}) MAD too high: {oracle_mad}"
            );

            // K channel is full-resolution in all YCCK subsamplings (never subsampled).
            let k_mad: f64 = (0..src.len())
                .step_by(4)
                .map(|base| f64::from(src[base + 3].abs_diff(zen_px[base + 3])))
                .sum::<f64>()
                / (w * h) as f64;
            assert!(
                k_mad < 1.5,
                "YCCK ({sub:?}, prog={progressive}) full-res K MAD too high: {k_mad}"
            );

            // Overall 4-channel MAD: 4:4:4 and 4:2:2 preserve horizontal-band
            // step transitions tightly; 4:4:0 and 4:2:0 vertically subsample
            // chroma across the 3 hard horizontal quadrant boundaries in the
            // 35px-tall test pattern.
            let mad = mean_abs_diff(&src, &zen_px);
            let mad_limit = match sub {
                ChromaSubsampling::None | ChromaSubsampling::HalfHorizontal => 3.5,
                ChromaSubsampling::HalfVertical | ChromaSubsampling::Quarter => 7.0,
                _ => unreachable!(),
            };
            assert!(
                mad < mad_limit,
                "YCCK ({sub:?}, prog={progressive}) round-trip MAD too high: {mad} (limit {mad_limit})"
            );
        }
    }
}

#[test]
fn cmyk_and_ycck_preserve_pure_ink_patches_and_polarity() {
    let (w, h) = (32u32, 48u32); // 6 bands of 8px each (MCU-aligned for 4:4:4)
    let src = make_cmyk_patches(w as usize, h as usize);

    for (label, config) in [
        ("cmyk", EncoderConfig::cmyk(95)),
        ("ycck-444", EncoderConfig::ycck(95, ChromaSubsampling::None)),
    ] {
        let jpeg = config
            .encode_bytes(&src, w, h, PixelLayout::Cmyk8)
            .expect(label);
        let mut px = vec![0u8; (w * h * 4) as usize];
        let written = Decoder::new()
            .decode_into(&jpeg, PixelFormat::Cmyk, &mut px, Unstoppable)
            .expect(label);
        assert_eq!(written, px.len());
        let max_err = max_channel_diff(&src, &px);
        assert!(
            max_err.iter().all(|&d| d <= 3),
            "{label}: pure ink patches drifted too far: max_err={max_err:?}"
        );

        let (_, _, oracle_px) = decode_with_jpeg_decoder(&jpeg);
        let oracle_err = max_channel_diff(&src, &oracle_px);
        assert!(
            oracle_err.iter().all(|&d| d <= 3),
            "{label}: jpeg-decoder pure ink patches drifted too far: {oracle_err:?}"
        );
    }
}

#[test]
fn cmyk_custom_huffman_tables_and_strided_push() {
    let (w, h) = (24u32, 16u32);
    let src = make_cmyk_pattern(w as usize, h as usize);
    let annex_k = HuffmanTableSet::annex_k().expect("annex k");

    let config = EncoderConfig::ycck(90, ChromaSubsampling::Quarter)
        .progressive(false)
        .huffman(annex_k);

    // Push with extra stride padding to verify strided 4-bpp input handling.
    let stride = w as usize * 4 + 12;
    let mut strided = vec![0xAAu8; stride * h as usize];
    for y in 0..h as usize {
        strided[y * stride..y * stride + w as usize * 4]
            .copy_from_slice(&src[y * w as usize * 4..(y + 1) * w as usize * 4]);
    }

    let mut enc = config
        .encode_from_bytes(w, h, PixelLayout::Cmyk8)
        .expect("start encoder");
    enc.push(&strided, h as usize, stride, Unstoppable)
        .expect("strided push");
    let jpeg = enc.finish().expect("finish");

    let mut zen_px = vec![0u8; (w * h * 4) as usize];
    Decoder::new()
        .decode_into(&jpeg, PixelFormat::Cmyk, &mut zen_px, Unstoppable)
        .expect("zenjpeg decode");
    let (_, _, oracle_px) = decode_with_jpeg_decoder(&jpeg);
    assert!(
        mean_abs_diff(&zen_px, &oracle_px) < 1.5,
        "zenjpeg vs jpeg-decoder MAD: {}",
        mean_abs_diff(&zen_px, &oracle_px)
    );
    assert!(
        mean_abs_diff(&src, &oracle_px) < 10.0,
        "src vs oracle MAD: {}",
        mean_abs_diff(&src, &oracle_px)
    );
}

#[test]
fn cmyk_layout_and_color_mode_mismatches_are_refused_explicitly() {
    assert_eq!(PixelLayout::from(PixelFormat::Cmyk), PixelLayout::Cmyk8);
    assert_eq!(PixelFormat::from(PixelLayout::Cmyk8), PixelFormat::Cmyk);
    assert_eq!(PixelLayout::Cmyk8.bytes_per_pixel(), 4);
    assert_eq!(PixelLayout::Cmyk8.channels(), 4);
    assert!(PixelLayout::Cmyk8.is_cmyk());

    let cmyk = vec![128u8; 8 * 8 * 4];
    let rgb = vec![128u8; 8 * 8 * 3];

    // Non-CMYK color modes must refuse PixelLayout::Cmyk8 (no silent conversion).
    for cfg in [
        EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter),
        EncoderConfig::grayscale(85),
        EncoderConfig::rgb(85),
    ] {
        assert!(
            cfg.encode_bytes(&cmyk, 8, 8, PixelLayout::Cmyk8).is_err(),
            "non-CMYK mode {:?} must refuse PixelLayout::Cmyk8",
            cfg.get_color_mode()
        );
    }

    // CMYK/YCCK color modes must refuse RGB/Gray layouts.
    for cfg in [
        EncoderConfig::cmyk(85),
        EncoderConfig::ycck(85, ChromaSubsampling::Quarter),
    ] {
        assert!(cfg.encode_bytes(&rgb, 8, 8, PixelLayout::Rgb8Srgb).is_err());
        assert!(
            cfg.encode_bytes(&cmyk, 8, 8, PixelLayout::Rgba8Srgb)
                .is_err()
        );
        assert!(cfg.encode_from_ycbcr_planar(8, 8).is_err());
    }
}

#[test]
fn cmyk_encode_honors_stop_and_estimates_memory() {
    struct FlagStop(Arc<AtomicBool>);
    impl enough::Stop for FlagStop {
        fn check(&self) -> Result<(), enough::StopReason> {
            if self.0.load(Ordering::SeqCst) {
                Err(enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    let cfg = EncoderConfig::ycck(85, ChromaSubsampling::Quarter);
    let est = cfg.estimate_memory(512, 512);
    let ceil = cfg.estimate_memory_ceiling(512, 512);
    assert!(est > 0 && ceil >= est);

    let flag = Arc::new(AtomicBool::new(true));
    let mut enc = cfg
        .encode_from_bytes(16, 16, PixelLayout::Cmyk8)
        .expect("start");
    let data = vec![255u8; 16 * 16 * 4];
    let err = enc.push_packed(&data, FlagStop(flag)).unwrap_err();
    assert!(
        matches!(err.kind(), zenjpeg::encoder::ErrorKind::Cancelled(_)),
        "expected Cancelled, got {err:?}"
    );
}

#[test]
fn cmyk_and_ycck_decode_cleanly_with_djpeg_when_available() {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    // Only run the external binary check when `djpeg` is available on PATH.
    let Ok(ver) = Command::new("djpeg").arg("-version").output() else {
        return;
    };
    if !ver.status.success() && ver.stderr.is_empty() {
        return;
    }

    // 37x21 exercises both horizontal (ceil(37/8)=5 < 6) and vertical
    // (ceil(21/8)=3 < 4) non-MCU-aligned progressive scan dimensions.
    let (w, h) = (37u32, 21u32);
    let src = make_cmyk_pattern(w as usize, h as usize);

    for (label, cfg) in [
        ("cmyk-baseline", EncoderConfig::cmyk(95).progressive(false)),
        (
            "cmyk-progressive",
            EncoderConfig::cmyk(95).progressive(true),
        ),
        (
            "ycck-444-baseline",
            EncoderConfig::ycck(95, ChromaSubsampling::None).progressive(false),
        ),
        (
            "ycck-444-progressive",
            EncoderConfig::ycck(95, ChromaSubsampling::None).progressive(true),
        ),
        (
            "ycck-422-baseline",
            EncoderConfig::ycck(95, ChromaSubsampling::HalfHorizontal).progressive(false),
        ),
        (
            "ycck-422-progressive",
            EncoderConfig::ycck(95, ChromaSubsampling::HalfHorizontal).progressive(true),
        ),
        (
            "ycck-440-baseline",
            EncoderConfig::ycck(95, ChromaSubsampling::HalfVertical).progressive(false),
        ),
        (
            "ycck-440-progressive",
            EncoderConfig::ycck(95, ChromaSubsampling::HalfVertical).progressive(true),
        ),
        (
            "ycck-420-baseline",
            EncoderConfig::ycck(95, ChromaSubsampling::Quarter).progressive(false),
        ),
        (
            "ycck-420-progressive",
            EncoderConfig::ycck(95, ChromaSubsampling::Quarter).progressive(true),
        ),
    ] {
        let jpeg = cfg
            .encode_bytes(&src, w, h, PixelLayout::Cmyk8)
            .expect(label);

        let mut child = Command::new("djpeg")
            .args(["-pnm", "-strict"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn djpeg");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(&jpeg)
            .expect("write jpeg to djpeg");
        let output = child.wait_with_output().expect("wait djpeg");
        assert!(
            output.status.success(),
            "{label}: djpeg failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );

        // Parse P6 PPM header: "P6\n<w> <h>\n255\n<rgb bytes>"
        let ppm = &output.stdout;
        assert!(ppm.starts_with(b"P6\n"), "{label}: expected P6 PPM");
        let mut nl_count = 0usize;
        let mut data_start = 0usize;
        for (i, &b) in ppm.iter().enumerate() {
            if b == b'\n' {
                nl_count += 1;
                if nl_count == 3 {
                    data_start = i + 1;
                    break;
                }
            }
        }
        let djpeg_rgb = &ppm[data_start..];
        assert_eq!(
            djpeg_rgb.len(),
            (w * h * 3) as usize,
            "{label}: unexpected djpeg RGB byte count"
        );

        // Compare against zenjpeg's RGB decode of the exact same CMYK/YCCK JPEG.
        let mut zen_rgb = vec![0u8; (w * h * 3) as usize];
        Decoder::new()
            .decode_into(&jpeg, PixelFormat::Rgb, &mut zen_rgb, Unstoppable)
            .expect("zenjpeg rgb decode");
        let mad = mean_abs_diff(&zen_rgb, djpeg_rgb);
        assert!(
            mad < 1.5,
            "{label}: zenjpeg vs djpeg RGB MAD too high: {mad}"
        );
    }
}
