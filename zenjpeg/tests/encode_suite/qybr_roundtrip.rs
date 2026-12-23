//! End-to-end integration tests for QYbr JPEG encoding, native SIMD decoding,
//! multi-path bit-identical parity, and external decoder (`djpeg` + CMS) compatibility.

use zenjpeg::color::icc::is_qybr_profile;
use zenjpeg::decoder::{ChromaUpsampling, Decoder, Output, OutputTarget, PixelFormat};
use zenjpeg::encoder::{
    EncoderConfig, HuffmanStrategy, PixelLayout, ProgressiveScanMode, QYbrIccProfile,
    QYbrSubsampling, TinyFileMode,
};
use zenjpeg::types::ColorSpace;

fn make_test_image(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            // Smooth gradients + saturated regions + gray ramp strip at top
            if y < (h / 8).max(2) {
                let g = ((x * 255) / w.max(1)) as u8;
                rgb[idx] = g;
                rgb[idx + 1] = g;
                rgb[idx + 2] = g;
            } else {
                let fx = x as f32 / w.max(1) as f32;
                let fy = y as f32 / h.max(1) as f32;
                let r = (127.5 + 120.0 * (fx * 6.28).sin() * (fy * 3.14).cos()).clamp(0.0, 255.0);
                let g = (127.5 + 120.0 * (fy * 6.28).sin()).clamp(0.0, 255.0);
                let b = (127.5 + 120.0 * ((fx + fy) * 4.5).cos()).clamp(0.0, 255.0);
                rgb[idx] = r as u8;
                rgb[idx + 1] = g as u8;
                rgb[idx + 2] = b as u8;
            }
        }
    }
    rgb
}

fn find_sof_marker(jpeg: &[u8]) -> Option<u8> {
    let mut i = 2;
    while i + 3 < jpeg.len() {
        if jpeg[i] != 0xFF {
            return None;
        }
        while i + 1 < jpeg.len() && jpeg[i + 1] == 0xFF {
            i += 1;
        }
        let m = *jpeg.get(i + 1)?;
        if matches!(m, 0xC0..=0xC2) {
            return Some(m);
        }
        if m == 0xDA || m == 0xD9 {
            return None;
        }
        if m == 0x00 || m == 0x01 || (0xD0..=0xD7).contains(&m) {
            i += 2;
            continue;
        }
        let len = u16::from_be_bytes([*jpeg.get(i + 2)?, *jpeg.get(i + 3)?]) as usize;
        i += 2 + len;
    }
    None
}

fn rmse_u8(a: &[u8], b: &[u8]) -> (f64, u8) {
    assert_eq!(a.len(), b.len());
    let mut sum_sq = 0.0f64;
    let mut max_d = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x.abs_diff(y);
        max_d = max_d.max(d);
        sum_sq += (d as f64) * (d as f64);
    }
    ((sum_sq / a.len().max(1) as f64).sqrt(), max_d)
}

#[test]
fn qybr_roundtrip_modes_dimensions_and_markers() {
    for &sub in &[QYbrSubsampling::ByQuarter, QYbrSubsampling::Full] {
        for &(w, h) in &[(1usize, 1), (7, 5), (17, 19), (33, 31), (64, 48), (129, 97)] {
            let src = make_test_image(w, h);
            for &scan_mode in &[
                ProgressiveScanMode::Baseline,
                ProgressiveScanMode::Progressive,
                ProgressiveScanMode::ProgressiveSearch,
            ] {
                let cfg = EncoderConfig::qybr(90.0, sub).progressive(scan_mode);
                let jpeg = cfg
                    .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
                    .expect("encode qybr");

                let sof = find_sof_marker(&jpeg).expect("SOF marker");
                if scan_mode == ProgressiveScanMode::Baseline {
                    assert_eq!(sof, 0xC0, "QYbr baseline must emit SOF0, got 0x{sof:02X}");
                } else {
                    assert_eq!(sof, 0xC2, "QYbr progressive must emit SOF2");
                }

                let decoded = Decoder::new()
                    .decode(&jpeg, enough::Unstoppable)
                    .expect("decode qybr");
                assert_eq!(decoded.width(), w as u32);
                assert_eq!(decoded.height(), h as u32);
                let info = Decoder::new().read_info(&jpeg).expect("read_info qybr");
                assert_eq!(info.color_space(), ColorSpace::QYbr);
                assert!(info.is_qybr());
                assert!(!info.is_xyb());
                assert!(info.icc_profile().is_some_and(is_qybr_profile));

                let pixels = decoded.pixels_u8().expect("u8 pixels");
                let (rmse, max_d) = rmse_u8(&src, pixels);
                let ref_ycbcr = EncoderConfig::ycbcr(
                    90.0,
                    match sub {
                        QYbrSubsampling::Full => zenjpeg::encoder::ChromaSubsampling::None,
                        QYbrSubsampling::ByQuarter => zenjpeg::encoder::ChromaSubsampling::Quarter,
                        _ => unreachable!(),
                    },
                )
                .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
                .unwrap();
                let ref_dec = Decoder::new()
                    .decode(&ref_ycbcr, enough::Unstoppable)
                    .unwrap();
                let (ref_rmse, _) = rmse_u8(&src, ref_dec.pixels_u8().unwrap());
                assert!(
                    rmse <= ref_rmse * 1.5 + 2.0,
                    "QYbr {sub:?} {scan_mode:?} {w}x{h} RMSE too high: {rmse:.2} vs YCbCr {ref_rmse:.2} (max {max_d})"
                );
            }
        }
    }
}

#[test]
fn qybr_decode_paths_bit_identical() {
    // 512x384 triggers fused parallel DRI decoding (>1024 MCUs, row-aligned DRI)
    let (w, h) = (512usize, 384usize);
    let src = make_test_image(w, h);

    for &sub in &[QYbrSubsampling::ByQuarter, QYbrSubsampling::Full] {
        // Baseline with restart markers (exercises streaming 1T + fused parallel + fast_integer + scanline)
        let jpeg_base = EncoderConfig::qybr(85.0, sub)
            .progressive(false)
            .restart_mcu_rows(4)
            .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
            .expect("encode baseline");

        // Progressive (exercises fast_integer 1T + parallel + scanline)
        let jpeg_prog = EncoderConfig::qybr(85.0, sub)
            .progressive(true)
            .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
            .expect("encode progressive");

        for &up in &[
            ChromaUpsampling::Triangle,
            ChromaUpsampling::NearestNeighbor,
        ] {
            for &fmt in &[
                PixelFormat::Rgb,
                PixelFormat::Bgr,
                PixelFormat::Rgba,
                PixelFormat::Bgra,
                PixelFormat::Gray,
            ] {
                let d1 = Decoder::new()
                    .chroma_upsampling(up)
                    .with_output(Output::Pixels {
                        format: Some(fmt),
                        target: OutputTarget::Srgb8,
                    })
                    .num_threads(1)
                    .decode(&jpeg_base, enough::Unstoppable)
                    .expect("base 1T");
                let d4 = Decoder::new()
                    .chroma_upsampling(up)
                    .with_output(Output::Pixels {
                        format: Some(fmt),
                        target: OutputTarget::Srgb8,
                    })
                    .num_threads(4)
                    .decode(&jpeg_base, enough::Unstoppable)
                    .expect("base 4T");
                assert_eq!(
                    d1.pixels_u8(),
                    d4.pixels_u8(),
                    "baseline 1T vs 4T mismatch: {sub:?} {up:?} {fmt:?}"
                );

                // Progressive 1T vs 4T
                let p1 = Decoder::new()
                    .chroma_upsampling(up)
                    .with_output(Output::Pixels {
                        format: Some(fmt),
                        target: OutputTarget::Srgb8,
                    })
                    .num_threads(1)
                    .decode(&jpeg_prog, enough::Unstoppable)
                    .expect("prog 1T");
                let p4 = Decoder::new()
                    .chroma_upsampling(up)
                    .with_output(Output::Pixels {
                        format: Some(fmt),
                        target: OutputTarget::Srgb8,
                    })
                    .num_threads(4)
                    .decode(&jpeg_prog, enough::Unstoppable)
                    .expect("prog 4T");
                assert_eq!(
                    p1.pixels_u8(),
                    p4.pixels_u8(),
                    "progressive 1T vs 4T mismatch: {sub:?} {up:?} {fmt:?}"
                );
            }

            // ScanlineReader RGB8 parity vs one-shot Decoder
            let ref_rgb = Decoder::new()
                .chroma_upsampling(up)
                .num_threads(1)
                .decode(&jpeg_base, enough::Unstoppable)
                .expect("ref rgb");
            let mut reader = Decoder::new()
                .chroma_upsampling(up)
                .scanline_reader(&jpeg_base)
                .expect("scanline_reader");
            assert!(reader.info().is_qybr());
            let mut sl_buf = vec![0u8; w * h * 3];
            let mut y = 0;
            while y < h {
                let n = reader
                    .read_rows_rgb8(imgref::ImgRefMut::new(
                        &mut sl_buf[y * w * 3..],
                        w * 3,
                        h - y,
                    ))
                    .expect("read_rows_rgb8");
                assert!(n > 0);
                y += n;
            }
            assert_eq!(
                &sl_buf[..],
                ref_rgb.pixels_u8().unwrap(),
                "ScanlineReader mismatch: {sub:?} {up:?}"
            );
        }

        // Also check non-aligned dimensions with DRI (triggers both horizontal and vertical edge padding + fixup)
        let (nw, nh) = (515usize, 389usize);
        let nsrc = make_test_image(nw, nh);
        let njpeg = EncoderConfig::qybr(85.0, sub)
            .progressive(false)
            .restart_mcu_rows(4)
            .encode_bytes(&nsrc, nw as u32, nh as u32, PixelLayout::Rgb8Srgb)
            .expect("encode odd DRI");
        let n1 = Decoder::new()
            .num_threads(1)
            .decode(&njpeg, enough::Unstoppable)
            .expect("odd 1T");
        let n4 = Decoder::new()
            .num_threads(4)
            .decode(&njpeg, enough::Unstoppable)
            .expect("odd 4T");
        assert_eq!(
            n1.pixels_u8(),
            n4.pixels_u8(),
            "odd-dim 1T vs 4T fused parallel mismatch for {sub:?}"
        );

        // Verify f32 output works cleanly
        let f32_dec = Decoder::new()
            .with_output(Output::Pixels {
                format: None,
                target: OutputTarget::SrgbF32,
            })
            .decode(&jpeg_prog, enough::Unstoppable)
            .expect("f32 decode");
        assert_eq!(f32_dec.pixels_f32().unwrap().len(), w * h * 3);
    }
}

#[test]
fn qybr_huffman_strategies_and_pixel_layouts() {
    let (w, h) = (64usize, 48usize);
    let rgb = make_test_image(w, h);
    let mut rgba = Vec::with_capacity(w * h * 4);
    let mut bgr = Vec::with_capacity(w * h * 3);
    let mut bgra = Vec::with_capacity(w * h * 4);
    for px in rgb.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        bgr.extend_from_slice(&[px[2], px[1], px[0]]);
        bgra.extend_from_slice(&[px[2], px[1], px[0], 255]);
    }

    for &sub in &[QYbrSubsampling::ByQuarter, QYbrSubsampling::Full] {
        let base_rgb = EncoderConfig::qybr(88.0, sub)
            .progressive(false)
            .encode_bytes(&rgb, w as u32, h as u32, PixelLayout::Rgb8Srgb)
            .unwrap();
        let base_rgba = EncoderConfig::qybr(88.0, sub)
            .progressive(false)
            .encode_bytes(&rgba, w as u32, h as u32, PixelLayout::Rgba8Srgb)
            .unwrap();
        let base_bgr = EncoderConfig::qybr(88.0, sub)
            .progressive(false)
            .encode_bytes(&bgr, w as u32, h as u32, PixelLayout::Bgr8Srgb)
            .unwrap();
        let base_bgra = EncoderConfig::qybr(88.0, sub)
            .progressive(false)
            .encode_bytes(&bgra, w as u32, h as u32, PixelLayout::Bgra8Srgb)
            .unwrap();
        assert_eq!(base_rgb, base_rgba, "RGB vs RGBA mismatch for {sub:?}");
        assert_eq!(base_rgb, base_bgr, "RGB vs BGR mismatch for {sub:?}");
        assert_eq!(base_rgb, base_bgra, "RGB vs BGRA mismatch for {sub:?}");

        // Fixed Huffman & TinyFileMode::Force
        for huff in [HuffmanStrategy::Fixed, HuffmanStrategy::FixedAnnexK] {
            let j = EncoderConfig::qybr(85.0, sub)
                .progressive(false)
                .huffman(huff)
                .encode_bytes(&rgb, w as u32, h as u32, PixelLayout::Rgb8Srgb)
                .expect("fixed huffman qybr");
            let dec = Decoder::new().decode(&j, enough::Unstoppable).unwrap();
            let (rmse, _) = rmse_u8(&rgb, dec.pixels_u8().unwrap());
            assert!(rmse < 6.0, "fixed huff RMSE {rmse}");
        }
        let j_tiny = EncoderConfig::qybr(85.0, sub)
            .progressive(false)
            .tiny_file_mode(TinyFileMode::Force)
            .encode_bytes(&rgb, w as u32, h as u32, PixelLayout::Rgb8Srgb)
            .expect("tiny qybr");
        let dec = Decoder::new().decode(&j_tiny, enough::Unstoppable).unwrap();
        let (rmse, _) = rmse_u8(&rgb, dec.pixels_u8().unwrap());
        assert!(rmse < 6.0, "tiny qybr RMSE {rmse}");
    }
}

#[test]
fn qybr_external_djpeg_and_lcms_moxcms_parity() {
    use std::process::Command;

    // Skip only if djpeg binary isn't installed on this host
    if Command::new("djpeg").arg("-version").output().is_err() {
        return;
    }

    let (w, h) = (192usize, 128usize);
    let src = make_test_image(w, h);

    for &sub in &[QYbrSubsampling::ByQuarter, QYbrSubsampling::Full] {
        for &prog in &[false, true] {
            let jpeg = EncoderConfig::qybr(90.0, sub)
                .progressive(prog)
                .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
                .expect("encode qybr");

            // Native zenjpeg decode
            let native = Decoder::new()
                .decode(&jpeg, enough::Unstoppable)
                .expect("native decode");
            let native_rgb = native.pixels_u8().unwrap();

            // External libjpeg-turbo `djpeg` decode (raw QYbr samples in RGB container)
            let tmp_jpg = std::env::temp_dir().join(format!(
                "qybr_test_{:?}_{}.jpg",
                sub,
                if prog { "prog" } else { "base" }
            ));
            std::fs::write(&tmp_jpg, &jpeg).unwrap();
            let out = Command::new("djpeg")
                .args(["-pnm", tmp_jpg.to_str().unwrap()])
                .output()
                .expect("run djpeg");
            let _ = std::fs::remove_file(&tmp_jpg);
            assert!(
                out.status.success(),
                "djpeg failed on QYbr {sub:?} prog={prog}: {}",
                String::from_utf8_lossy(&out.stderr)
            );

            // Parse binary P6 PPM header
            let ppm = &out.stdout;
            let mut nl = 0;
            let mut pos = 0;
            while nl < 3 && pos < ppm.len() {
                if ppm[pos] == b'\n' {
                    nl += 1;
                }
                pos += 1;
            }
            let raw_qybr_rgb = &ppm[pos..];
            assert_eq!(raw_qybr_rgb.len(), w * h * 3);

            // Extract embedded ICC profile from JPEG and transform raw_qybr_rgb -> sRGB
            // via zenpixels-convert's pure-Rust lcms CMS backend.
            let icc = zenjpeg::color::icc::extract_icc_profile(&jpeg).expect("embedded ICC");
            assert!(is_qybr_profile(&icc));

            use zenpixels_convert::CmsBackend as _;
            let dst_spec = zenpixels_convert::PixelFormat::new(
                zenpixels_convert::SampleLayout::RGB8,
                zenpixels_convert::ColorSpace::SRGB,
            )
            .expect("srgb pixel format");
            let src_spec = zenpixels_convert::PixelFormat::new(
                zenpixels_convert::SampleLayout::RGB8,
                zenpixels_convert::ColorSpace::icc(
                    std::sync::Arc::from(icc.as_slice()),
                    3,
                    dst_spec.color().alpha(),
                    zenpixels_convert::RenderingIntent::RelativeColorimetric,
                ),
            )
            .expect("icc pixel format");
            let xform = zenpixels_convert::Lcms
                .build_transform(&src_spec, &dst_spec, None)
                .expect("build lcms transform");
            let mut lcms_rgb = vec![0u8; w * h * 3];
            xform
                .transform_row(raw_qybr_rgb, &mut lcms_rgb, (w * h) as u32)
                .expect("transform row");

            let (rmse, max_d) = rmse_u8(native_rgb, &lcms_rgb);
            eprintln!("djpeg+lcms ({sub:?}, prog={prog}): rmse={rmse:.3} max={max_d}");
            assert!(
                rmse < 1.5 && max_d <= 8,
                "djpeg+lcms vs native mismatch ({sub:?}, prog={prog}): rmse={rmse:.3} max={max_d}"
            );

            // Check interior gray ramp strip neutrality (stay 2 rows clear of the
            // sharp gray -> saturated cyan boundary at y = h/8 where 2x2 ByQuarter bleeds)
            let mut max_gray_err = 0u8;
            let gray_h = (h / 8).saturating_sub(2).max(1);
            for y in 0..gray_h {
                for x in 0..w {
                    let i = (y * w + x) * 3;
                    let [r, g, b] = [lcms_rgb[i], lcms_rgb[i + 1], lcms_rgb[i + 2]];
                    let spread = r.max(g).max(b) - r.min(g).min(b);
                    max_gray_err = max_gray_err.max(spread);
                }
            }
            assert!(
                max_gray_err <= 2,
                "djpeg+lcms gray neutrality drift ({sub:?}, prog={prog}): {max_gray_err}"
            );

            // Also verify ImageMagick (C liblcms2) directly on the JPEG file if installed!
            let srgb_sys = std::path::Path::new("/usr/share/color/icc/colord/sRGB.icc");
            if srgb_sys.exists() && Command::new("magick").arg("-version").output().is_ok() {
                let jpg_path = std::env::temp_dir().join(format!(
                    "qybr_im_{:?}_{}.jpg",
                    sub,
                    if prog { "prog" } else { "base" }
                ));
                let ppm_path = std::env::temp_dir().join(format!(
                    "qybr_im_{:?}_{}.ppm",
                    sub,
                    if prog { "prog" } else { "base" }
                ));
                std::fs::write(&jpg_path, &jpeg).unwrap();
                let im = Command::new("magick")
                    .args([
                        jpg_path.to_str().unwrap(),
                        "-intent",
                        "Relative",
                        "-profile",
                        srgb_sys.to_str().unwrap(),
                        ppm_path.to_str().unwrap(),
                    ])
                    .output()
                    .expect("run magick");
                let _ = std::fs::remove_file(&jpg_path);
                assert!(
                    im.status.success(),
                    "magick failed on QYbr {sub:?} prog={prog}: {}",
                    String::from_utf8_lossy(&im.stderr)
                );
                let im_ppm = std::fs::read(&ppm_path).unwrap();
                let _ = std::fs::remove_file(&ppm_path);
                let mut nl2 = 0;
                let mut pos2 = 0;
                while nl2 < 3 && pos2 < im_ppm.len() {
                    if im_ppm[pos2] == b'\n' {
                        nl2 += 1;
                    }
                    pos2 += 1;
                }
                let im_rgb = &im_ppm[pos2..];
                let (im_rmse, im_max) = rmse_u8(native_rgb, im_rgb);
                eprintln!(
                    "magick(liblcms2) ({sub:?}, prog={prog}): rmse={im_rmse:.3} max={im_max}"
                );
                assert!(
                    im_rmse < 1.5 && im_max <= 8,
                    "magick vs native mismatch ({sub:?}, prog={prog}): rmse={im_rmse:.3} max={im_max}"
                );
            }
        }
    }
}

#[test]
fn qybr_icc_profile_auto_and_overrides() {
    use zenjpeg::color::icc::extract_icc_profile;
    use zenjpeg::foundation::consts::{QYBR_ICC_PROFILE, QYBR_ICC_PROFILE_ACCURATE};

    // Below threshold: 640x624 = 399,360 px -> Auto selects Compact (1,292 B).
    let (sw, sh) = (640usize, 624usize);
    let small_rgb = make_test_image(sw, sh);
    // At threshold: 640x625 = 400,000 px -> Auto selects Accurate (2,024 B).
    let (lw, lh) = (640usize, 625usize);
    let large_rgb = make_test_image(lw, lh);

    for &prog in &[false, true] {
        // Default (Auto) below threshold -> 1,292 B
        let j_small_auto = EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
            .progressive(prog)
            .encode_bytes(&small_rgb, sw as u32, sh as u32, PixelLayout::Rgb8Srgb)
            .expect("encode small auto");
        let icc = extract_icc_profile(&j_small_auto).expect("icc small auto");
        assert_eq!(icc.as_slice(), QYBR_ICC_PROFILE.as_slice());
        assert!(is_qybr_profile(&icc));

        // Explicit Accurate below threshold -> 2,024 B, identical native pixels!
        let j_small_acc = EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
            .progressive(prog)
            .qybr_icc_profile(QYbrIccProfile::Accurate)
            .encode_bytes(&small_rgb, sw as u32, sh as u32, PixelLayout::Rgb8Srgb)
            .expect("encode small accurate");
        let icc_acc = extract_icc_profile(&j_small_acc).expect("icc small accurate");
        assert_eq!(icc_acc.as_slice(), QYBR_ICC_PROFILE_ACCURATE.as_slice());
        assert!(is_qybr_profile(&icc_acc));
        let dec_c = Decoder::new()
            .decode(&j_small_auto, enough::Unstoppable)
            .expect("decode compact");
        let dec_a = Decoder::new()
            .decode(&j_small_acc, enough::Unstoppable)
            .expect("decode accurate");
        assert_eq!(dec_c.pixels_u8(), dec_a.pixels_u8());

        // Default (Auto) at threshold -> 2,024 B
        let j_large_auto = EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
            .progressive(prog)
            .encode_bytes(&large_rgb, lw as u32, lh as u32, PixelLayout::Rgb8Srgb)
            .expect("encode large auto");
        let icc_large = extract_icc_profile(&j_large_auto).expect("icc large auto");
        assert_eq!(icc_large.as_slice(), QYBR_ICC_PROFILE_ACCURATE.as_slice());
        assert!(is_qybr_profile(&icc_large));
        let info = Decoder::new()
            .read_info(&j_large_auto)
            .expect("info large auto");
        assert!(info.is_qybr());

        // Explicit Compact above threshold -> 1,292 B, identical native pixels!
        let j_large_cmp = EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
            .progressive(prog)
            .qybr_icc_profile(QYbrIccProfile::Compact)
            .encode_bytes(&large_rgb, lw as u32, lh as u32, PixelLayout::Rgb8Srgb)
            .expect("encode large compact");
        let icc_cmp = extract_icc_profile(&j_large_cmp).expect("icc large compact");
        assert_eq!(icc_cmp.as_slice(), QYBR_ICC_PROFILE.as_slice());
        let dec_la = Decoder::new()
            .decode(&j_large_auto, enough::Unstoppable)
            .expect("decode large auto");
        let dec_lc = Decoder::new()
            .decode(&j_large_cmp, enough::Unstoppable)
            .expect("decode large compact");
        assert_eq!(dec_la.pixels_u8(), dec_lc.pixels_u8());
    }

    // Verify Accurate 2,024 B profile via external lcms2/zenpixels-convert CMS transform
    let (w, h) = (192usize, 128usize);
    let src = make_test_image(w, h);
    let jpeg_acc = EncoderConfig::qybr(90.0, QYbrSubsampling::Full)
        .qybr_icc_profile(QYbrIccProfile::Accurate)
        .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
        .expect("encode accurate");
    let native = Decoder::new()
        .decode(&jpeg_acc, enough::Unstoppable)
        .expect("native decode");
    let icc = extract_icc_profile(&jpeg_acc).expect("extract accurate icc");
    assert_eq!(icc.len(), 2024);

    if std::process::Command::new("djpeg")
        .arg("-version")
        .output()
        .is_ok()
    {
        let tmp_jpg = std::env::temp_dir().join("qybr_test_accurate_2024.jpg");
        std::fs::write(&tmp_jpg, &jpeg_acc).unwrap();
        let out = std::process::Command::new("djpeg")
            .args(["-pnm", tmp_jpg.to_str().unwrap()])
            .output()
            .expect("run djpeg");
        let _ = std::fs::remove_file(&tmp_jpg);
        assert!(out.status.success());
        let ppm = &out.stdout;
        let mut nl = 0;
        let mut pos = 0;
        while nl < 3 && pos < ppm.len() {
            if ppm[pos] == b'\n' {
                nl += 1;
            }
            pos += 1;
        }
        let raw_qybr = &ppm[pos..];

        use zenpixels_convert::CmsBackend as _;
        let dst_spec = zenpixels_convert::PixelFormat::new(
            zenpixels_convert::SampleLayout::RGB8,
            zenpixels_convert::ColorSpace::SRGB,
        )
        .unwrap();
        let src_spec = zenpixels_convert::PixelFormat::new(
            zenpixels_convert::SampleLayout::RGB8,
            zenpixels_convert::ColorSpace::icc(
                std::sync::Arc::from(icc.as_slice()),
                3,
                dst_spec.color().alpha(),
                zenpixels_convert::RenderingIntent::RelativeColorimetric,
            ),
        )
        .unwrap();
        let xform = zenpixels_convert::Lcms
            .build_transform(&src_spec, &dst_spec, None)
            .expect("build lcms transform for 2024B profile");
        let mut lcms_rgb = vec![0u8; w * h * 3];
        xform
            .transform_row(raw_qybr, &mut lcms_rgb, (w * h) as u32)
            .expect("transform row");
        let (rmse, max_d) = rmse_u8(native.pixels_u8().unwrap(), &lcms_rgb);
        eprintln!("djpeg+lcms (Accurate 2024B): rmse={rmse:.3} max={max_d}");
        assert!(
            rmse < 1.2 && max_d <= 8,
            "Accurate 2024B profile CMS mismatch: rmse={rmse:.3} max={max_d}"
        );
    }
}

#[test]
fn qybr_coverage_matrix() {
    use zenjpeg::decoder::{
        ChromaUpsampling, CropRegion, DeblockMode, Decoder, IdctMethod, Output, OutputTarget,
        Reconstruction, Rows, Strictness,
    };
    use zenjpeg::encode::Effort;
    use zenjpeg::encoder::{
        ChromaSubsampling, EncoderSegments, HuffmanStrategy, OptimizationPreset, PixelLayout,
        QYbrIccProfile, QYbrSubsampling, QuantTableConfig,
    };

    struct AlwaysStop;
    impl enough::Stop for AlwaysStop {
        fn check(&self) -> Result<(), enough::StopReason> {
            Err(enough::StopReason::Cancelled)
        }
    }

    let (w, h) = (97usize, 73usize);
    let src = make_test_image(w, h);

    // 1. 16-bit and f32 RGB inputs (Full & ByQuarter) + unsupported Gray8 error.
    let mut rgb16 = Vec::with_capacity(w * h * 6);
    let mut rgba16 = Vec::with_capacity(w * h * 8);
    let mut rgbf32 = Vec::with_capacity(w * h * 12);
    let mut rgbaf32 = Vec::with_capacity(w * h * 16);
    for px in src.as_chunks::<3>().0 {
        let r = (px[0] as u16) * 257;
        let g = (px[1] as u16) * 257;
        let b = (px[2] as u16) * 257;
        rgb16.extend_from_slice(&r.to_ne_bytes());
        rgb16.extend_from_slice(&g.to_ne_bytes());
        rgb16.extend_from_slice(&b.to_ne_bytes());
        rgba16.extend_from_slice(&r.to_ne_bytes());
        rgba16.extend_from_slice(&g.to_ne_bytes());
        rgba16.extend_from_slice(&b.to_ne_bytes());
        rgba16.extend_from_slice(&u16::MAX.to_ne_bytes());
        let rf = px[0] as f32 / 255.0;
        let gf = px[1] as f32 / 255.0;
        let bf = px[2] as f32 / 255.0;
        rgbf32.extend_from_slice(&rf.to_ne_bytes());
        rgbf32.extend_from_slice(&gf.to_ne_bytes());
        rgbf32.extend_from_slice(&bf.to_ne_bytes());
        rgbaf32.extend_from_slice(&rf.to_ne_bytes());
        rgbaf32.extend_from_slice(&gf.to_ne_bytes());
        rgbaf32.extend_from_slice(&bf.to_ne_bytes());
        rgbaf32.extend_from_slice(&1.0f32.to_ne_bytes());
    }
    for sub in [QYbrSubsampling::ByQuarter, QYbrSubsampling::Full] {
        for (bytes, layout) in [
            (rgb16.as_slice(), PixelLayout::Rgb16Linear),
            (rgba16.as_slice(), PixelLayout::Rgbx16Linear),
            (rgbf32.as_slice(), PixelLayout::RgbF32Linear),
            (rgbaf32.as_slice(), PixelLayout::RgbxF32Linear),
        ] {
            let jpg = EncoderConfig::qybr(85.0, sub)
                .encode_bytes(bytes, w as u32, h as u32, layout)
                .expect("16-bit/f32 qybr encode");
            let dec = Decoder::new()
                .decode(&jpg, enough::Unstoppable)
                .expect("decode 16-bit/f32 qybr");
            assert_eq!((dec.width(), dec.height()), (w as u32, h as u32));
        }
    }
    let gray = vec![128u8; w * h];
    assert!(
        EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
            .encode_bytes(&gray, w as u32, h as u32, PixelLayout::Gray8Srgb)
            .is_err()
    );

    // 2. EncoderConfig helpers, resolve_plan, memory estimates, validation errors,
    //    custom quant tables (non-uniform), 16-bit quant tables (SOF1), Q100, and ExpertConfig.
    let cfg_eff = EncoderConfig::qybr_effort(80.0, QYbrSubsampling::Full, Effort::Fast)
        .qybr_icc_profile(QYbrIccProfile::Accurate);
    assert_eq!(cfg_eff.get_qybr_icc_profile(), QYbrIccProfile::Accurate);
    assert!(cfg_eff.estimate_memory(w as u32, h as u32) > 0);
    assert!(cfg_eff.estimate_memory_ceiling(w as u32, h as u32) > 0);
    let _plan_full = cfg_eff.resolve_plan(w as u32, h as u32);
    let _plan_bq = EncoderConfig::qybr(80.0, QYbrSubsampling::ByQuarter)
        .progressive(true)
        .force_restart_markers(true)
        .resolve_plan(w as u32, h as u32);

    // Invalid quant table configs for QYbr
    assert!(
        EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
            .quant_table_config(QuantTableConfig::ZenSharedChroma {
                chroma_distance_scales: [1.0, 1.0],
            })
            .validate()
            .is_err()
    );
    assert!(
        EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
            .quant_table_config(QuantTableConfig::MozjpegRobidoux {
                chroma_quality: None,
            })
            .validate()
            .is_err()
    );
    assert!(
        EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
            .quant_table_config(QuantTableConfig::PiecewiseV4)
            .validate()
            .is_err()
    );

    // Non-uniform per-component custom quant tables (hits quant_table_to_distance_component_qybr)
    let custom_tables = zenjpeg::encoder::EncodingTables::default_ycbcr();
    let j_custom_qt = EncoderConfig::qybr(82.0, QYbrSubsampling::ByQuarter)
        .tables(Box::new(custom_tables))
        .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
        .expect("qybr custom quant");
    assert!(!j_custom_qt.is_empty());

    // Low-Q 16-bit quant tables (SOF1 + QUANT_MAX_EXTENDED + is_extended) and Q100 (dist_min==0)
    let j_ext = EncoderConfig::qybr(5.0, QYbrSubsampling::ByQuarter)
        .progressive(false)
        .allow_16bit_quant_tables(true)
        .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
        .expect("qybr extended 16-bit quant");
    assert!(!j_ext.is_empty());
    let j_q100 = EncoderConfig::qybr(100.0, QYbrSubsampling::Full)
        .progressive(false)
        .restart_mcu_rows(0)
        .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
        .expect("qybr q100");
    assert!(!j_q100.is_empty());

    // Baseline QYbr ByQuarter without DRI + Custom Huffman + frequency collection
    let mut enc_freq = EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
        .progressive(false)
        .restart_mcu_rows(0)
        .tiny_file_mode(zenjpeg::encoder::TinyFileMode::Off)
        .encode_from_bytes(w as u32, h as u32, PixelLayout::Rgb8Srgb)
        .expect("enc freq");
    enc_freq.push_packed(&src, enough::Unstoppable).unwrap();
    let (j_nodri, freqs) = enc_freq
        .finish_with_huffman_frequencies()
        .expect("finish freqs");
    let custom_huff = freqs
        .expect("freqs")
        .generate_tables()
        .expect("generate custom huff");
    let j_custom_huff = EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
        .progressive(false)
        .restart_mcu_rows(0)
        .tiny_file_mode(zenjpeg::encoder::TinyFileMode::Off)
        .huffman(HuffmanStrategy::Custom(Box::new(custom_huff.clone())))
        .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
        .expect("custom huff no-dri");
    assert_eq!(
        Decoder::new()
            .decode(&j_nodri, enough::Unstoppable)
            .unwrap()
            .pixels_u8(),
        Decoder::new()
            .decode(&j_custom_huff, enough::Unstoppable)
            .unwrap()
            .pixels_u8()
    );
    let j_custom_huff_dri = EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
        .progressive(false)
        .restart_mcu_rows(2)
        .tiny_file_mode(zenjpeg::encoder::TinyFileMode::Off)
        .huffman(HuffmanStrategy::Custom(Box::new(custom_huff)))
        .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
        .expect("custom huff dri");
    assert!(!j_custom_huff_dri.is_empty());

    // Auto-parallel DRI (restart_mcu_rows(0) + parallel) on ByQuarter and Full
    let (bw, bh) = (645usize, 517usize);
    let big_src = make_test_image(bw, bh);
    let j_auto_par_bq = EncoderConfig::qybr(82.0, QYbrSubsampling::ByQuarter)
        .progressive(false)
        .restart_mcu_rows(0)
        .encode_bytes(&big_src, bw as u32, bh as u32, PixelLayout::Rgb8Srgb)
        .expect("auto par bq");
    let j_auto_par_full = EncoderConfig::qybr(82.0, QYbrSubsampling::Full)
        .progressive(false)
        .restart_mcu_rows(0)
        .encode_bytes(&big_src, bw as u32, bh as u32, PixelLayout::Rgb8Srgb)
        .expect("auto par full");
    assert!(!j_auto_par_bq.is_empty() && !j_auto_par_full.is_empty());

    // Progressive QYbr ByQuarter with HybridMaxCompression (closed-loop T1 trellis + scan search)
    let j_prog_hybrid = EncoderConfig::qybr(78.0, QYbrSubsampling::ByQuarter)
        .optimization(OptimizationPreset::HybridMaxCompression)
        .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
        .expect("prog hybrid bq");
    let dec_ph = Decoder::new()
        .decode(&j_prog_hybrid, enough::Unstoppable)
        .expect("decode prog hybrid");
    assert_eq!((dec_ph.width(), dec_ph.height()), (w as u32, h as u32));

    // Request with explicit ICC segment on QYbr (stripped/replaced cleanly by QYbr's own ICC)
    let segs = EncoderSegments::new().set_icc(vec![1, 2, 3, 4]);
    let j_with_seg = EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
        .request()
        .segments(segs)
        .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
        .expect("qybr with icc seg");
    let info_seg = Decoder::new().read_info(&j_with_seg).expect("info seg");
    assert!(info_seg.is_qybr());

    // ExpertConfig with QYbr
    #[cfg(feature = "__expert")]
    {
        use zenjpeg::encoder::ColorMode;
        let exp = zenjpeg::encoder::ExpertConfig::default_ycbcr(85.0).to_encoder_config(
            ColorMode::QYbr {
                subsampling: QYbrSubsampling::ByQuarter,
            },
        );
        assert!(matches!(exp.get_color_mode(), ColorMode::QYbr { .. }));
    }

    // 3. Fused parallel & streaming decode coverage on non-MCU-aligned 645x517 DRI ByQuarter
    let j_big_dri = EncoderConfig::qybr(82.0, QYbrSubsampling::ByQuarter)
        .progressive(false)
        .restart_mcu_rows(4)
        .encode_bytes(&big_src, bw as u32, bh as u32, PixelLayout::Rgb8Srgb)
        .expect("big dri bq");

    for up in [
        ChromaUpsampling::Triangle,
        ChromaUpsampling::NearestNeighbor,
    ] {
        let d1 = Decoder::new()
            .chroma_upsampling(up)
            .num_threads(1)
            .decode(&j_big_dri, enough::Unstoppable)
            .expect("1t big dri");
        let d4 = Decoder::new()
            .chroma_upsampling(up)
            .num_threads(4)
            .decode(&j_big_dri, enough::Unstoppable)
            .expect("4t big dri");
        assert_eq!(d1.pixels_u8(), d4.pixels_u8(), "645x517 DRI {up:?} 1T==4T");

        // Streaming with active splittable progress pulse on both Triangle and NearestNeighbor
        struct CountingPulse(std::sync::Arc<std::sync::atomic::AtomicU64>);
        impl enough::Stop for CountingPulse {
            fn check(&self) -> Result<(), enough::StopReason> {
                Ok(())
            }
        }
        impl how_far::Report for CountingPulse {
            fn advance(&self, n: u64) {
                self.0.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            }
        }
        impl how_far::Pulse for CountingPulse {
            fn split(
                &self,
                _execution: how_far::Execution,
                parts: &[how_far::PhaseSpec<'_>],
            ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
                Ok(parts
                    .iter()
                    .map(|_| how_far::Child::new(CountingPulse(self.0.clone())))
                    .collect())
            }
        }
        impl how_far::ChildPulse for CountingPulse {
            fn finish(
                self: Box<Self>,
                _outcome: how_far::Outcome,
            ) -> Result<(), how_far::PlanError> {
                Ok(())
            }
        }
        let counter = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let pulse = CountingPulse(counter.clone());
        let prog_dec = Decoder::new()
            .chroma_upsampling(up)
            .num_threads(1)
            .decode_with_pulse(&j_nodri, Some(&pulse))
            .expect("streaming with pulse");
        assert_eq!((prog_dec.width(), prog_dec.height()), (w as u32, h as u32));
        assert!(counter.load(std::sync::atomic::Ordering::Relaxed) > 0);
    }

    // Strictness + truncated stream + cancellation on fused parallel & streaming
    let trunc_big = &j_big_dri[..j_big_dri.len() - 40];
    let _ = Decoder::new()
        .strictness(Strictness::Lenient)
        .num_threads(4)
        .decode(trunc_big, enough::Unstoppable);
    let _ = Decoder::new()
        .strictness(Strictness::Strict)
        .num_threads(4)
        .decode(&j_big_dri, enough::Unstoppable)
        .expect("strict valid");
    let _ = Decoder::new()
        .strictness(Strictness::Lenient)
        .num_threads(1)
        .decode(&j_nodri[..j_nodri.len() - 30], enough::Unstoppable);
    assert!(
        Decoder::new()
            .num_threads(4)
            .decode(&j_big_dri, AlwaysStop)
            .is_err()
    );

    // 4. Special decode targets on QYbr: decode_to_ycbcr_f32 (error), SrgbF32, Deblock4Tap,
    //    cropped progressive ByQuarter (start > 0), and all float/gray16 scanline_reader methods.
    assert!(
        Decoder::new()
            .decode_to_ycbcr_f32(&j_nodri, enough::Unstoppable)
            .is_err()
    );
    let f32_dec = Decoder::new()
        .with_output(Output::Pixels {
            format: None,
            target: OutputTarget::SrgbF32,
        })
        .decode(&j_prog_hybrid, enough::Unstoppable)
        .expect("qybr f32");
    assert_eq!(f32_dec.pixels_f32().unwrap().len(), w * h * 3);

    let deblock_dec = Decoder::new()
        .deblock(DeblockMode::Boundary4Tap)
        .decode(&j_prog_hybrid, enough::Unstoppable)
        .expect("qybr deblock");
    assert_eq!(
        (deblock_dec.width(), deblock_dec.height()),
        (w as u32, h as u32)
    );

    let cropped = Decoder::new()
        .crop(CropRegion::pixels(8, 24, 48, 32))
        .decode(&j_prog_hybrid, enough::Unstoppable)
        .expect("cropped prog bq");
    assert_eq!((cropped.width(), cropped.height()), (48, 32));

    // Scanline reader on QYbr Full & ByQuarter: RgbF32, RgbaF32, GrayF32, GrayLinearF32, Gray16, and YCbCr error
    for jpg in [&j_q100, &j_prog_hybrid] {
        let mut r_rf = Decoder::new()
            .with_output(Output::Source {
                format: Rows::RgbF32,
                via: Reconstruction::Integer(IdctMethod::Fractional),
            })
            .scanline_reader(jpg)
            .expect("rgb f32 reader");
        let mut buf_f32 = vec![0.0f32; w * 3 * h];
        assert_eq!(
            r_rf.read_rows_rgb_f32(imgref::ImgRefMut::new(&mut buf_f32, w * 3, h))
                .expect("read rgb f32"),
            h
        );

        let mut r_rl = Decoder::new()
            .with_output(Output::Source {
                format: Rows::RgbaF32,
                via: Reconstruction::Integer(IdctMethod::Fractional),
            })
            .scanline_reader(jpg)
            .expect("rgba f32 reader");
        let mut buf_lin = vec![0.0f32; w * 4 * h];
        assert_eq!(
            r_rl.read_rows_rgba_f32(imgref::ImgRefMut::new(&mut buf_lin, w * 4, h))
                .expect("read rgba f32"),
            h
        );

        let mut r_gf = Decoder::new()
            .with_output(Output::Source {
                format: Rows::GrayF32,
                via: Reconstruction::Integer(IdctMethod::Fractional),
            })
            .scanline_reader(jpg)
            .expect("gray f32 reader");
        let mut buf_gf = vec![0.0f32; w * h];
        assert_eq!(
            r_gf.read_rows_gray_f32(imgref::ImgRefMut::new(&mut buf_gf, w, h))
                .expect("read gray f32"),
            h
        );

        let mut r_gl = Decoder::new()
            .with_output(Output::Source {
                format: Rows::GrayLinearF32,
                via: Reconstruction::Integer(IdctMethod::Fractional),
            })
            .scanline_reader(jpg)
            .expect("gray lin reader");
        let mut buf_gl = vec![0.0f32; w * h];
        assert_eq!(
            r_gl.read_rows_gray_linear_f32(imgref::ImgRefMut::new(&mut buf_gl, w, h))
                .expect("read gray lin"),
            h
        );

        let mut r_g16 = Decoder::new()
            .with_output(Output::Source {
                format: Rows::Gray16,
                via: Reconstruction::Integer(IdctMethod::Fractional),
            })
            .scanline_reader(jpg)
            .expect("gray16 reader");
        let mut buf_g16 = vec![0u16; w * h];
        assert_eq!(
            r_g16
                .read_rows_gray16(imgref::ImgRefMut::new(&mut buf_g16, w, h))
                .expect("read gray16"),
            h
        );

        let mut r_ycc = Decoder::new()
            .with_output(Output::Source {
                format: Rows::NativeI16,
                via: Reconstruction::Integer(IdctMethod::Libjpeg),
            })
            .scanline_reader(jpg)
            .expect("ycc reader");
        let mut yb = vec![0i16; w * h];
        let mut cbb = vec![0i16; w * h];
        let mut crb = vec![0i16; w * h];
        assert!(
            r_ycc
                .read_rows_ycbcr_native_i16(&mut yb, w, &mut cbb, &mut crb, w, 1)
                .is_err()
        );
    }

    // 5. LibjpegFast on non-DRI baseline 4:4:4 and wave-parallel 645x517 DRI (covers scan.rs + wave fast_integer)
    let j_ycc444 = EncoderConfig::ycbcr(85.0, ChromaSubsampling::None)
        .progressive(false)
        .restart_mcu_rows(0)
        .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
        .expect("ycc 444");
    let _ = Decoder::new()
        .with_output(Output::Source {
            format: Rows::Rgb8,
            via: Reconstruction::Integer(IdctMethod::LibjpegFast),
        })
        .num_threads(1)
        .decode(&j_ycc444, enough::Unstoppable)
        .expect("libjpegfast 444");

    let j_ycc420_dri = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .restart_mcu_rows(4)
        .encode_bytes(&big_src, bw as u32, bh as u32, PixelLayout::Rgb8Srgb)
        .expect("ycc 420 dri");
    let mut r_wave = Decoder::new()
        .with_output(Output::Source {
            format: Rows::Rgb8,
            via: Reconstruction::Integer(IdctMethod::LibjpegFast),
        })
        .num_threads(4)
        .scanline_reader(&j_ycc420_dri)
        .expect("wave libjpegfast");
    let mut wbuf = vec![0u8; bw * 3 * bh];
    let mut read = 0;
    while !r_wave.is_finished() {
        read += r_wave
            .read_rows_rgb8(imgref::ImgRefMut::new(
                &mut wbuf[read * bw * 3..],
                bw * 3,
                bh - read,
            ))
            .expect("read wave");
    }
    assert_eq!(read, bh);

    // 6. Targeted edge cases for 100% changed-line and changed-branch coverage:
    // 6a. Parallel fused C2H2v2 strict error (padding_state == None), padding error (padding_state == Some),
    //     and single-thread missing RST marker tolerance (streaming_truncation_mcu.is_none() == true).
    {
        let sos_pos = j_big_dri
            .windows(2)
            .position(|w| w == [0xFF, 0xDA])
            .expect("SOS in j_big_dri");
        let sos_len = u16::from_be_bytes([j_big_dri[sos_pos + 2], j_big_dri[sos_pos + 3]]) as usize;
        let scan_start = sos_pos + 2 + sos_len;

        // Invalid Huffman code (64 consecutive 1-bits via 0xFF 0x00) early in scan -> Err(e), padding_state == None
        let mut corrupt_strict = j_big_dri.clone();
        for k in 0..8 {
            corrupt_strict[scan_start + 8 + k * 2] = 0xFF;
            corrupt_strict[scan_start + 8 + k * 2 + 1] = 0x00;
        }
        assert!(
            Decoder::new()
                .strictness(Strictness::Strict)
                .num_threads(4)
                .decode(&corrupt_strict, enough::Unstoppable)
                .is_err()
        );

        // Truncated DRI stream hits read_restart_marker_tolerant == false when streaming_truncation_mcu is already Some
        let trunc_dri = &j_big_dri[..scan_start + (j_big_dri.len() - scan_start) / 3];
        let _ = Decoder::new()
            .strictness(Strictness::Lenient)
            .num_threads(1)
            .decode(trunc_dri, enough::Unstoppable);

        // Corrupt the first RST0 marker (0xFF 0xD0) after scan_start so segment 0 completes cleanly
        // and read_restart_marker_tolerant returns false while streaming_truncation_mcu is None.
        let rst0_rel = j_big_dri[scan_start..]
            .windows(2)
            .position(|w| w == [0xFF, 0xD0])
            .expect("RST0 in j_big_dri");
        let mut bad_rst = j_big_dri.clone();
        bad_rst[scan_start + rst0_rel] = 0x00;
        bad_rst[scan_start + rst0_rel + 1] = 0x00;
        let _ = Decoder::new()
            .strictness(Strictness::Lenient)
            .num_threads(1)
            .decode(&bad_rst, enough::Unstoppable);

        // Corrupt padding blocks near EOI of a non-MCU-aligned 645x517 DRI QYbr in Balanced mode
        // so decoder.decode_block_into returns Err while padding_state is Some(state).
        let eoi_pos = j_big_dri
            .windows(2)
            .rposition(|w| w == [0xFF, 0xD9])
            .unwrap_or(j_big_dri.len() - 2);
        for back in [4usize, 8, 12, 16, 20, 24] {
            if eoi_pos > scan_start + back + 16 {
                let mut corrupt_pad = j_big_dri.clone();
                let p = eoi_pos - back;
                for k in 0..(back / 2).min(6) {
                    corrupt_pad[p + k * 2] = 0xFF;
                    corrupt_pad[p + k * 2 + 1] = 0x00;
                }
                let _ = Decoder::new()
                    .strictness(Strictness::Balanced)
                    .num_threads(4)
                    .decode(&corrupt_pad, enough::Unstoppable);
            }
        }
    }

    // 6b. Deblock on QYbr -> Rgb & Gray + scanline_reader buffer_gray (decode/mod.rs:1525),
    //     and progressive QYbr -> Gray8 (skips fast_integer_plan -> f32 IDCT -> three_chan_planes_to_rgb_u8).
    for mode in [
        zenjpeg::decoder::DeblockMode::Boundary4Tap,
        zenjpeg::decoder::DeblockMode::Knusperli,
    ] {
        for fmt in [PixelFormat::Rgb, PixelFormat::Gray] {
            let dec = Decoder::new()
                .deblock(mode)
                .with_output(Output::Pixels {
                    format: Some(fmt),
                    target: OutputTarget::Srgb8,
                })
                .decode(&j_nodri, enough::Unstoppable)
                .expect("deblock qybr");
            assert_eq!((dec.width(), dec.height()), (w as u32, h as u32));
        }
    }
    {
        let mut r_gray_deblock = Decoder::new()
            .deblock(zenjpeg::decoder::DeblockMode::Boundary4Tap)
            .with_output(Output::Pixels {
                format: Some(PixelFormat::Gray),
                target: OutputTarget::Srgb8,
            })
            .scanline_reader(&j_nodri)
            .expect("scanline deblock gray");
        let mut gbuf = vec![0u8; w * h];
        assert_eq!(
            r_gray_deblock
                .read_rows_gray8(imgref::ImgRefMut::new(&mut gbuf, w, h))
                .expect("read deblock gray"),
            h
        );

        let dec_f32_u8 = Decoder::new()
            .with_output(Output::Pixels {
                format: Some(PixelFormat::Gray),
                target: OutputTarget::Srgb8,
            })
            .decode(&j_prog_hybrid, enough::Unstoppable)
            .expect("progressive qybr -> gray via f32 u8");
        assert_eq!(
            (dec_f32_u8.width(), dec_f32_u8.height()),
            (w as u32, h as u32)
        );
    }

    // 6c. decode_to_ycbcr_f32 rejects both QYbr and XYB
    assert!(
        Decoder::new()
            .decode_to_ycbcr_f32(&j_nodri, enough::Unstoppable)
            .is_err()
    );
    {
        let j_xyb = EncoderConfig::xyb(85.0, zenjpeg::encoder::XybSubsampling::BQuarter)
            .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
            .expect("xyb encode");
        assert!(
            Decoder::new()
                .decode_to_ycbcr_f32(&j_xyb, enough::Unstoppable)
                .is_err()
        );
    }

    // 6d. scanline_reader read_rows_ycbcr_f32 on QYbr ByQuarter AND QYbr Full (RowSrc::Planes + PlaneMatrix::QYbr)
    for jpg in [&j_nodri, &j_q100] {
        let mut r = Decoder::new()
            .with_output(Output::Source {
                format: Rows::YcbcrF32,
                via: Reconstruction::Integer(IdctMethod::Fractional),
            })
            .scanline_reader(jpg)
            .expect("ycbcr f32 reader on qybr");
        let mut yp = vec![0.0f32; w * h];
        let mut cbp = vec![0.0f32; w * h];
        let mut crp = vec![0.0f32; w * h];
        assert_eq!(
            r.read_rows_ycbcr_f32(&mut yp, &mut cbp, &mut crp, w, h)
                .unwrap(),
            h
        );
    }

    // 6e. Progressive 1600x1280 (> MIN_PIXELS_PARALLEL = 2M) QYbr ByQuarter decoded with 4 threads (start > 0)
    {
        let (pw, ph) = (1600usize, 1280usize);
        let huge_src = vec![128u8; pw * ph * 3];
        let j_prog_huge = EncoderConfig::qybr(82.0, QYbrSubsampling::ByQuarter)
            .progressive(true)
            .encode_bytes(&huge_src, pw as u32, ph as u32, PixelLayout::Rgb8Srgb)
            .expect("prog huge qybr");
        let d1 = Decoder::new()
            .num_threads(1)
            .decode(&j_prog_huge, enough::Unstoppable)
            .unwrap();
        let d4 = Decoder::new()
            .num_threads(4)
            .decode(&j_prog_huge, enough::Unstoppable)
            .unwrap();
        assert_eq!(d1.pixels_u8(), d4.pixels_u8());
    }

    // 6f. QYbr request().icc_profile(..) ignored cleanly (byte_encoders.rs:810)
    {
        let j = EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
            .request()
            .icc_profile(&[1, 2, 3, 4])
            .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
            .expect("qybr with direct icc");
        assert!(Decoder::new().read_info(&j).unwrap().is_qybr());
    }

    // 6g. 16-bit extended SOF1 QYbr (covering y, rg, and by-only > 255) & non-uniform / shared chroma scales
    {
        use zenjpeg::encoder::{Quality, QuantTableConfig};
        let j_sof1_by =
            EncoderConfig::qybr(Quality::ApproxButteraugli(85.0), QYbrSubsampling::ByQuarter)
                .progressive(false)
                .allow_16bit_quant_tables(true)
                .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
                .expect("qybr sof1 by");
        assert_eq!(find_sof_marker(&j_sof1_by), Some(0xC1));
        let j_sof1_only_by =
            EncoderConfig::qybr(Quality::ApproxButteraugli(20.0), QYbrSubsampling::ByQuarter)
                .progressive(false)
                .allow_16bit_quant_tables(true)
                .quant_table_config(QuantTableConfig::Zen {
                    chroma_distance_scales: [0.2, 5.0],
                })
                .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
                .expect("qybr sof1 only by");
        assert_eq!(find_sof_marker(&j_sof1_only_by), Some(0xC1));
        let j_sof1_only_rg =
            EncoderConfig::qybr(Quality::ApproxButteraugli(35.0), QYbrSubsampling::Full)
                .progressive(false)
                .allow_16bit_quant_tables(true)
                .quant_table_config(QuantTableConfig::Zen {
                    chroma_distance_scales: [5.0, 0.2],
                })
                .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
                .expect("qybr sof1 only rg");
        assert_eq!(find_sof_marker(&j_sof1_only_rg), Some(0xC1));
        let j_sof1_y =
            EncoderConfig::qybr(Quality::ApproxButteraugli(300.0), QYbrSubsampling::Full)
                .progressive(false)
                .allow_16bit_quant_tables(true)
                .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
                .expect("qybr sof1 y");
        assert_eq!(find_sof_marker(&j_sof1_y), Some(0xC1));

        let j_nonunif = EncoderConfig::qybr(80.0, QYbrSubsampling::ByQuarter)
            .quant_table_config(QuantTableConfig::Zen {
                chroma_distance_scales: [1.2, 1.3],
            })
            .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
            .expect("qybr non-uniform");
        assert!(!j_nonunif.is_empty());

        let j_shared = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
            .quant_table_config(QuantTableConfig::ZenSharedChroma {
                chroma_distance_scales: [1.0, 1.0],
            })
            .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
            .expect("ycbcr shared chroma");
        assert!(!j_shared.is_empty());

        let _ = EncoderConfig::grayscale(85.0).resolve_plan(64, 64);
    }

    // 6h. ParallelEncoding::Auto + restart_mcu_rows(0) auto-DRI on baseline QYbr ByQuarter, Full, and YCbCr
    #[cfg(feature = "parallel")]
    {
        use zenjpeg::encoder::ParallelEncoding;
        for cfg in [
            EncoderConfig::qybr(82.0, QYbrSubsampling::ByQuarter)
                .progressive(false)
                .restart_mcu_rows(0)
                .parallel(ParallelEncoding::Auto),
            EncoderConfig::qybr(82.0, QYbrSubsampling::Full)
                .progressive(false)
                .restart_mcu_rows(0)
                .parallel(ParallelEncoding::Auto),
            EncoderConfig::ycbcr(82.0, ChromaSubsampling::Quarter)
                .progressive(false)
                .restart_mcu_rows(0)
                .parallel(ParallelEncoding::Auto),
        ] {
            let j = cfg
                .encode_bytes(&big_src, bw as u32, bh as u32, PixelLayout::Rgb8Srgb)
                .expect("parallel auto dri");
            assert!(!j.is_empty());
        }
    }

    // 6i. Baseline QYbr HuffmanStrategy::Fixed with and without DRI + deringing(true/false)
    {
        for (dri, dering) in [(0u16, false), (2u16, true)] {
            let j = EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
                .progressive(false)
                .huffman(HuffmanStrategy::Fixed)
                .restart_mcu_rows(dri)
                .deringing(dering)
                .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
                .expect("fixed huff qybr");
            assert!(!j.is_empty());
        }
    }

    // 6j. ColorMode::Rgb (partial bottom strip + progressive HybridMaxCompression),
    //     and ProgressiveScanMode::ProgressiveSearch across QYbr ByQuarter, QYbr Full, YCbCr 4:2:0, Grayscale
    {
        let small_src = make_test_image(17, 13);
        let j_rgb_part = EncoderConfig::rgb(85.0)
            .progressive(false)
            .encode_bytes(&small_src, 17, 13, PixelLayout::Rgb8Srgb)
            .expect("rgb partial strip");
        assert!(!j_rgb_part.is_empty());

        for cfg in [
            EncoderConfig::rgb(80.0).optimization(OptimizationPreset::HybridMaxCompression),
            EncoderConfig::qybr(80.0, QYbrSubsampling::ByQuarter)
                .optimization(OptimizationPreset::JpegliProgressive)
                .progressive(ProgressiveScanMode::ProgressiveSearch),
            EncoderConfig::qybr(80.0, QYbrSubsampling::Full)
                .optimization(OptimizationPreset::JpegliProgressive)
                .progressive(ProgressiveScanMode::ProgressiveSearch),
            EncoderConfig::ycbcr(80.0, ChromaSubsampling::Quarter)
                .optimization(OptimizationPreset::JpegliProgressive)
                .progressive(ProgressiveScanMode::ProgressiveSearch),
            EncoderConfig::grayscale(80.0)
                .optimization(OptimizationPreset::JpegliProgressive)
                .progressive(ProgressiveScanMode::ProgressiveSearch),
        ] {
            let j = cfg
                .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
                .expect("progressive search matrix");
            assert!(!j.is_empty());
        }
    }

    // 6k. LibjpegFast on wave box (NearestNeighbor) and wave planar (NativeI16) DRI readers (fused_parallel.rs:3257, 3551)
    {
        let mut r_box = Decoder::new()
            .chroma_upsampling(ChromaUpsampling::NearestNeighbor)
            .with_output(Output::Source {
                format: Rows::Rgb8,
                via: Reconstruction::Integer(IdctMethod::LibjpegFast),
            })
            .num_threads(4)
            .scanline_reader(&j_ycc420_dri)
            .expect("wave box libjpegfast");
        let mut bbuf = vec![0u8; bw * 3 * bh];
        let mut got = 0;
        while !r_box.is_finished() {
            got += r_box
                .read_rows_rgb8(imgref::ImgRefMut::new(
                    &mut bbuf[got * bw * 3..],
                    bw * 3,
                    bh - got,
                ))
                .expect("read wave box");
        }
        assert_eq!(got, bh);

        let mut r_planar = Decoder::new()
            .with_output(Output::Source {
                format: Rows::NativeI16,
                via: Reconstruction::Integer(IdctMethod::LibjpegFast),
            })
            .num_threads(4)
            .scanline_reader(&j_ycc420_dri)
            .expect("wave planar libjpegfast");
        let yw = bw.div_ceil(16) * 16;
        let yh = bh.div_ceil(16) * 16;
        let cw = bw.div_ceil(16) * 8;
        let ch = bh.div_ceil(16) * 8;
        let mut yp = vec![0i16; yw * yh];
        let mut cbp = vec![0i16; cw * ch];
        let mut crp = vec![0i16; cw * ch];
        let (y_got, _c_got) = r_planar
            .read_rows_ycbcr_native_i16(&mut yp, yw, &mut cbp, &mut crp, cw, bh)
            .expect("read wave planar");
        assert!(y_got > 0);
    }
}
