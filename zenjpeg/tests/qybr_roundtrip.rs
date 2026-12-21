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
