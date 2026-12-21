//! Parity, SIMD tier, accuracy, and edge-case tests for `IdctMethod::Fractional` (`Q.3`).
//!
//! Verifies that:
//! 1. Every decode path (`decode()` 1T, `decode()` MT, `scanline_reader()` 1T,
//!    `scanline_reader()` MT / wave) produces byte-identical output across all
//!    subsamplings (4:2:0, 4:2:2, 4:4:0, 4:4:4), baseline + DRI and progressive,
//!    Triangle and NearestNeighbor upsampling, high-frequency and DC-only chroma,
//!    and odd / even non-MCU-aligned dimensions.
//! 2. All SIMD tiers (AVX-512, AVX2, scalar) produce byte-identical output.
//! 3. `IdctMethod::Fractional` tracks floating-point `OutputTarget::SrgbF32`
//!    much more closely than `IdctMethod::Libjpeg` (lower RMSE vs f32 reference).
//! 4. Grayscale, RGB passthrough, `Rows::NativeI16`, f32 scanline conversions,
//!    and `Reconstruction::Unclamped` behave safely under `IdctMethod::Fractional`.

use enough::Unstoppable;
use zenjpeg::decode::{
    ChromaUpsampling, Decoder, IdctMethod, Output, OutputTarget, Reconstruction, Rows,
};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout};

fn high_freq_image(w: usize, h: usize) -> Vec<u8> {
    let mut d = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            d[i] = if (y / 8) % 2 == 0 { 255 } else { 0 };
            d[i + 1] = ((x * 3 + y * 7) % 200) as u8;
            d[i + 2] = ((x * 5 + y * 11) % 240) as u8;
        }
    }
    d
}

fn smooth_chroma_image(w: usize, h: usize) -> Vec<u8> {
    let mut d = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let (r, g, b) = match (y / 16) % 4 {
                0 => (200i32, 90i32, 70i32),
                1 => (70, 180, 90),
                2 => (80, 90, 210),
                _ => (190, 190, 70),
            };
            let luma = ((x * 7 + y * 3) % 90) as i32 / 3;
            d[i] = (r + luma).clamp(0, 255) as u8;
            d[i + 1] = (g + luma).clamp(0, 255) as u8;
            d[i + 2] = (b + luma).clamp(0, 255) as u8;
        }
    }
    d
}

fn gradient_image(w: usize, h: usize) -> Vec<u8> {
    let mut d = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let fx = x as f32 / w.max(1) as f32;
            let fy = y as f32 / h.max(1) as f32;
            d[i] = (20.0 + 215.0 * fx + 15.0 * (fy * 9.0).sin())
                .round()
                .clamp(0.0, 255.0) as u8;
            d[i + 1] = (25.0 + 205.0 * fy + 18.0 * (fx * 11.0).cos())
                .round()
                .clamp(0.0, 255.0) as u8;
            d[i + 2] = (30.0 + 190.0 * (1.0 - 0.5 * fx - 0.5 * fy))
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }
    d
}

fn encode_ycbcr(
    px: &[u8],
    w: u32,
    h: u32,
    sub: ChromaSubsampling,
    progressive: bool,
    q: f32,
) -> Vec<u8> {
    let mut cfg = EncoderConfig::ycbcr(q, sub)
        .progressive(progressive)
        .allow_16bit_quant_tables(false);
    if !progressive {
        cfg = cfg.restart_mcu_rows(2);
    }
    let mut e = cfg
        .encode_from_bytes(w, h, PixelLayout::Rgb8Srgb)
        .expect("encoder");
    e.push_packed(px, Unstoppable).expect("push");
    e.finish().expect("finish")
}

fn decoder_with(method: IdctMethod, rows: Rows, up: ChromaUpsampling) -> Decoder {
    Decoder::new()
        .with_output(Output::Source {
            format: rows,
            via: Reconstruction::Integer(method),
        })
        .chroma_upsampling(up)
        .auto_orient(false)
}

fn decode_scanline_rgb8(dec: &Decoder, jpeg: &[u8]) -> Vec<u8> {
    let mut r = dec.scanline_reader(jpeg).expect("scanline_reader");
    let (w, h) = (r.width() as usize, r.height() as usize);
    let stride = w * 3;
    let mut px = vec![0u8; stride * h];
    let mut total = 0;
    while !r.is_finished() {
        let out = imgref::ImgRefMut::new(&mut px[total * stride..], stride, h - total);
        total += r.read_rows_rgb8(out).expect("read");
    }
    assert_eq!(total, h);
    px
}

#[test]
fn fractional_idct_all_paths_byte_identical() {
    let subsamplings = [
        ("4:2:0", ChromaSubsampling::Quarter),
        ("4:2:2", ChromaSubsampling::HalfHorizontal),
        ("4:4:0", ChromaSubsampling::HalfVertical),
        ("4:4:4", ChromaSubsampling::None),
    ];
    let sizes = [
        (67usize, 45usize),
        (74, 58),
        (130, 47),
        (256, 192),
        (640, 512),
    ];
    let makers: [(&str, fn(usize, usize) -> Vec<u8>); 2] =
        [("hf", high_freq_image), ("smooth", smooth_chroma_image)];

    for &(w, h) in &sizes {
        for (kind, make) in makers {
            let pixels = make(w, h);
            for &(sub_name, sub) in &subsamplings {
                for progressive in [false, true] {
                    let jpeg = encode_ycbcr(&pixels, w as u32, h as u32, sub, progressive, 82.0);
                    for up in [
                        ChromaUpsampling::Triangle,
                        ChromaUpsampling::NearestNeighbor,
                    ] {
                        let label = format!(
                            "{w}x{h} {kind} {sub_name} {} {up:?}",
                            if progressive { "prog" } else { "base" }
                        );
                        let d1 =
                            decoder_with(IdctMethod::Fractional, Rows::Rgb8, up).num_threads(1);
                        let d4 =
                            decoder_with(IdctMethod::Fractional, Rows::Rgb8, up).num_threads(4);

                        let full_1t = d1
                            .decode(&jpeg, Unstoppable)
                            .expect("decode 1t")
                            .into_pixels_u8()
                            .expect("u8");
                        let full_mt = d4
                            .decode(&jpeg, Unstoppable)
                            .expect("decode mt")
                            .into_pixels_u8()
                            .expect("u8");
                        let scan_1t = decode_scanline_rgb8(&d1, &jpeg);
                        let scan_mt = decode_scanline_rgb8(&d4, &jpeg);

                        assert_eq!(full_1t, full_mt, "full 1T vs MT mismatch: {label}");
                        assert_eq!(full_1t, scan_1t, "full 1T vs scanline 1T mismatch: {label}");
                        assert_eq!(full_1t, scan_mt, "full 1T vs scanline MT mismatch: {label}");
                    }
                }
            }
        }
    }
}

#[test]
fn fractional_idct_layouts_and_all_simd_tiers_byte_identical() {
    let pixels = gradient_image(137, 113);
    let cases = [
        encode_ycbcr(&pixels, 137, 113, ChromaSubsampling::Quarter, false, 85.0),
        encode_ycbcr(
            &pixels,
            137,
            113,
            ChromaSubsampling::HalfHorizontal,
            false,
            85.0,
        ),
        encode_ycbcr(
            &pixels,
            137,
            113,
            ChromaSubsampling::HalfVertical,
            false,
            85.0,
        ),
        encode_ycbcr(&pixels, 137, 113, ChromaSubsampling::None, true, 85.0),
        encode_ycbcr(&pixels, 137, 113, ChromaSubsampling::None, false, 85.0),
    ];

    // Cross-layout parity (decode vs scanline)
    for (idx, jpeg) in cases.iter().enumerate() {
        for rows in [Rows::Bgr8, Rows::Rgba8, Rows::Bgra8, Rows::Gray8] {
            let dec = decoder_with(IdctMethod::Fractional, rows, ChromaUpsampling::Triangle)
                .num_threads(1);
            let full = dec
                .decode(jpeg, Unstoppable)
                .expect("decode")
                .into_pixels_u8()
                .expect("u8");
            let mut r = dec.scanline_reader(jpeg).expect("reader");
            let (w, h) = (r.width() as usize, r.height() as usize);
            let bpp = match rows {
                Rows::Gray8 => 1,
                Rows::Bgr8 => 3,
                Rows::Rgba8 | Rows::Bgra8 => 4,
                _ => unreachable!(),
            };
            let stride = w * bpp;
            let mut scan = vec![0u8; stride * h];
            let mut total = 0;
            while !r.is_finished() {
                let out = imgref::ImgRefMut::new(&mut scan[total * stride..], stride, h - total);
                total += match rows {
                    Rows::Bgr8 => r.read_rows_bgr8(out).expect("bgr8"),
                    Rows::Rgba8 => r.read_rows_rgba8(out).expect("rgba8"),
                    Rows::Bgra8 => r.read_rows_bgra8(out).expect("bgra8"),
                    Rows::Gray8 => r.read_rows_gray8(out).expect("gray8"),
                    _ => unreachable!(),
                };
            }
            assert_eq!(full, scan, "case {idx} {rows:?} decode vs scanline");
        }
    }

    // SIMD tier parity (AVX-512 / AVX2 / scalar)
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
        let baseline: Vec<Vec<u8>> = cases
            .iter()
            .map(|jpeg| {
                decoder_with(
                    IdctMethod::Fractional,
                    Rows::Rgb8,
                    ChromaUpsampling::Triangle,
                )
                .num_threads(1)
                .decode(jpeg, Unstoppable)
                .expect("decode")
                .into_pixels_u8()
                .expect("u8")
            })
            .collect();
        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            for (idx, jpeg) in cases.iter().enumerate() {
                let got = decoder_with(
                    IdctMethod::Fractional,
                    Rows::Rgb8,
                    ChromaUpsampling::Triangle,
                )
                .num_threads(1)
                .decode(jpeg, Unstoppable)
                .expect("decode")
                .into_pixels_u8()
                .expect("u8");
                assert_eq!(got, baseline[idx], "tier mismatch on case {idx} ({perm:?})");
            }
            // Also exercise scalar/AVX2 tiers on baseline 4:4:4 with Libjpeg & Jpegli.
            for method in [IdctMethod::Libjpeg, IdctMethod::Jpegli] {
                let _ = decoder_with(method, Rows::Rgb8, ChromaUpsampling::Triangle)
                    .num_threads(1)
                    .decode(&cases[4], Unstoppable)
                    .expect("4:4:4 base");
            }
        });
        assert!(report.permutations_run >= 2);
    }
}

#[test]
fn fractional_idct_beats_libjpeg_accuracy_against_srgb_f32() {
    let pixels = gradient_image(160, 120);
    for (name, sub) in [
        ("4:4:4", ChromaSubsampling::None),
        ("4:2:0", ChromaSubsampling::Quarter),
    ] {
        let jpeg = encode_ycbcr(&pixels, 160, 120, sub, true, 90.0);

        let f32_ref: Vec<f64> = Decoder::new()
            .with_output(Output::Pixels {
                format: None,
                target: OutputTarget::SrgbF32,
            })
            .chroma_upsampling(ChromaUpsampling::Triangle)
            .auto_orient(false)
            .decode(&jpeg, Unstoppable)
            .expect("f32")
            .pixels_f32()
            .expect("f32")
            .iter()
            .map(|&v| (v as f64 * 255.0).clamp(0.0, 255.0))
            .collect();

        let libjpeg_u8 = decoder_with(IdctMethod::Libjpeg, Rows::Rgb8, ChromaUpsampling::Triangle)
            .decode(&jpeg, Unstoppable)
            .expect("libjpeg")
            .into_pixels_u8()
            .expect("u8");

        let frac_u8 = decoder_with(
            IdctMethod::Fractional,
            Rows::Rgb8,
            ChromaUpsampling::Triangle,
        )
        .decode(&jpeg, Unstoppable)
        .expect("fractional")
        .into_pixels_u8()
        .expect("u8");

        let rmse = |u8s: &[u8]| -> f64 {
            let sum: f64 = u8s
                .iter()
                .zip(&f32_ref)
                .map(|(&a, &b)| {
                    let d = a as f64 - b;
                    d * d
                })
                .sum();
            (sum / u8s.len() as f64).sqrt()
        };
        let rmse_libjpeg = rmse(&libjpeg_u8);
        let rmse_frac = rmse(&frac_u8);
        let max_frac: f64 = frac_u8
            .iter()
            .zip(&f32_ref)
            .map(|(&a, &b)| (a as f64 - b).abs())
            .fold(0.0, f64::max);

        assert!(
            rmse_frac < rmse_libjpeg,
            "{name}: expected Fractional RMSE ({rmse_frac:.4}) < Libjpeg RMSE ({rmse_libjpeg:.4})"
        );
        assert!(
            max_frac <= 1.1,
            "{name}: Fractional max diff vs SrgbF32 too high: {max_frac:.4}"
        );
    }
}

#[test]
fn fractional_idct_non_ycbcr_and_special_readers_are_safe() {
    let w = 64u32;
    let h = 48u32;
    let pixels = gradient_image(w as usize, h as usize);

    // 1. Grayscale: Fractional normalizes to Libjpeg (byte-identical).
    let gray_in: Vec<u8> = pixels.as_chunks::<3>().0.iter().map(|p| p[1]).collect();
    let mut enc_g = EncoderConfig::grayscale(85.0)
        .encode_from_bytes(w, h, PixelLayout::Gray8Srgb)
        .expect("gray enc");
    enc_g.push_packed(&gray_in, Unstoppable).expect("push");
    let gray_jpg = enc_g.finish().expect("finish");
    let g_lib = decoder_with(IdctMethod::Libjpeg, Rows::Gray8, ChromaUpsampling::Triangle)
        .decode(&gray_jpg, Unstoppable)
        .expect("g lib")
        .into_pixels_u8()
        .expect("u8");
    let g_frac = decoder_with(
        IdctMethod::Fractional,
        Rows::Gray8,
        ChromaUpsampling::Triangle,
    )
    .decode(&gray_jpg, Unstoppable)
    .expect("g frac")
    .into_pixels_u8()
    .expect("u8");
    assert_eq!(g_lib, g_frac, "grayscale Fractional must match Libjpeg");

    // 2. RGB passthrough: Identity matrix stays Q.0 (byte-identical to Libjpeg).
    let mut enc_rgb = EncoderConfig::rgb(85.0)
        .encode_from_bytes(w, h, PixelLayout::Rgb8Srgb)
        .expect("rgb enc");
    enc_rgb.push_packed(&pixels, Unstoppable).expect("push");
    let rgb_jpg = enc_rgb.finish().expect("finish");
    let r_lib = decoder_with(IdctMethod::Libjpeg, Rows::Rgb8, ChromaUpsampling::Triangle)
        .decode(&rgb_jpg, Unstoppable)
        .expect("r lib")
        .into_pixels_u8()
        .expect("u8");
    let r_frac = decoder_with(
        IdctMethod::Fractional,
        Rows::Rgb8,
        ChromaUpsampling::Triangle,
    )
    .decode(&rgb_jpg, Unstoppable)
    .expect("r frac")
    .into_pixels_u8()
    .expect("u8");
    assert_eq!(
        r_lib, r_frac,
        "RGB passthrough Fractional must match Libjpeg"
    );

    // 3. YCbCr special scanline outputs: NativeI16 stays [0, 255], f32 readers stay normalized.
    let ycc_jpg = encode_ycbcr(&pixels, w, h, ChromaSubsampling::Quarter, false, 85.0);
    let mut r_nat_lib = decoder_with(
        IdctMethod::Libjpeg,
        Rows::NativeI16,
        ChromaUpsampling::Triangle,
    )
    .num_threads(1)
    .scanline_reader(&ycc_jpg)
    .expect("nat lib");
    let mut r_nat_frac = decoder_with(
        IdctMethod::Fractional,
        Rows::NativeI16,
        ChromaUpsampling::Triangle,
    )
    .num_threads(1)
    .scanline_reader(&ycc_jpg)
    .expect("nat frac");
    let mut y1 = vec![0i16; (w * h) as usize];
    let mut cb1 = vec![0i16; (w * h / 4) as usize];
    let mut cr1 = vec![0i16; (w * h / 4) as usize];
    let mut y2 = vec![0i16; (w * h) as usize];
    let mut cb2 = vec![0i16; (w * h / 4) as usize];
    let mut cr2 = vec![0i16; (w * h / 4) as usize];
    r_nat_lib
        .read_rows_ycbcr_native_i16(
            &mut y1,
            w as usize,
            &mut cb1,
            &mut cr1,
            (w / 2) as usize,
            h as usize,
        )
        .expect("read nat lib");
    r_nat_frac
        .read_rows_ycbcr_native_i16(
            &mut y2,
            w as usize,
            &mut cb2,
            &mut cr2,
            (w / 2) as usize,
            h as usize,
        )
        .expect("read nat frac");
    assert_eq!((y1, cb1, cr1), (y2, cb2, cr2), "NativeI16 must stay Q.0");

    // YCbCr f32 scanline reader under Fractional stays normalized [0, 1] / [-0.5, 0.5]
    let mut r_yf = decoder_with(
        IdctMethod::Fractional,
        Rows::YcbcrF32,
        ChromaUpsampling::Triangle,
    )
    .num_threads(1)
    .scanline_reader(&ycc_jpg)
    .expect("ycbcr f32");
    let mut yf = vec![0.0f32; (w * h) as usize];
    let mut cbf = vec![0.0f32; (w * h) as usize];
    let mut crf = vec![0.0f32; (w * h) as usize];
    let rows = r_yf
        .read_rows_ycbcr_f32(&mut yf, &mut cbf, &mut crf, w as usize, h as usize)
        .expect("read ycbcr f32");
    assert_eq!(rows, h as usize);
    assert!(yf.iter().all(|&v| (-0.1..=1.1).contains(&v)));
    assert!(cbf.iter().all(|&v| (-0.6..=0.6).contains(&v)));
    assert!(crf.iter().all(|&v| (-0.6..=0.6).contains(&v)));

    // 4. Unclamped(IdctMethod::Fractional) is cleanly rejected.
    let res = Decoder::new()
        .with_output(Output::Source {
            format: Rows::Rgb8,
            via: Reconstruction::Unclamped(IdctMethod::Fractional),
        })
        .scanline_reader(&ycc_jpg);
    assert!(res.is_err(), "Unclamped(Fractional) must be rejected");

    // 5. Special scanline readers under Fractional (LinearRgbF32, GrayF32, GrayLinearF32, Gray16),
    //    deblocked progressive path (output.rs Q.3 -> f32 plane), and 4:4:0 Jpegli Zune14 path.
    let mut r_lin = decoder_with(
        IdctMethod::Fractional,
        Rows::RgbF32,
        ChromaUpsampling::Triangle,
    )
    .num_threads(1)
    .scanline_reader(&ycc_jpg)
    .expect("linear rgb f32");
    let mut lin_rgb = vec![0.0f32; (w * h * 3) as usize];
    assert_eq!(
        r_lin
            .read_rows_rgb_f32(imgref::ImgRefMut::new(
                &mut lin_rgb,
                (w * 3) as usize,
                h as usize
            ))
            .expect("read linear rgb f32"),
        h as usize
    );
    assert!(lin_rgb.iter().all(|v| v.is_finite()));

    for method in [IdctMethod::Fractional, IdctMethod::Libjpeg] {
        let mut r_gf = decoder_with(method, Rows::GrayF32, ChromaUpsampling::Triangle)
            .num_threads(1)
            .scanline_reader(&ycc_jpg)
            .expect("gray f32");
        let mut gf = vec![0.0f32; (w * h) as usize];
        assert_eq!(
            r_gf.read_rows_gray_f32(imgref::ImgRefMut::new(&mut gf, w as usize, h as usize))
                .expect("read gray f32"),
            h as usize
        );
        assert!(gf.iter().all(|&v| (0.0..=1.0).contains(&v)));

        let mut r_gl = decoder_with(method, Rows::GrayLinearF32, ChromaUpsampling::Triangle)
            .num_threads(1)
            .scanline_reader(&ycc_jpg)
            .expect("gray linear f32");
        let mut gl = vec![0.0f32; (w * h) as usize];
        assert_eq!(
            r_gl.read_rows_gray_linear_f32(imgref::ImgRefMut::new(&mut gl, w as usize, h as usize))
                .expect("read gray linear f32"),
            h as usize
        );
        assert!(gl.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }

    let mut r_g16 = decoder_with(
        IdctMethod::Fractional,
        Rows::Gray16,
        ChromaUpsampling::Triangle,
    )
    .num_threads(1)
    .scanline_reader(&ycc_jpg)
    .expect("gray 16");
    let mut g16 = vec![0u16; (w * h) as usize];
    assert_eq!(
        r_g16
            .read_rows_gray16(imgref::ImgRefMut::new(&mut g16, w as usize, h as usize))
            .expect("read gray 16"),
        h as usize
    );
    assert!(g16.iter().all(|&v| v <= 255));

    // Deblocked non-MCU-aligned progressive JPEG exercises output.rs Q.3 -> f32 plane
    // (both cols == 8 interior blocks and cols < 8 right-edge blocks).
    let odd_px = gradient_image(67, 51);
    let odd_prog = encode_ycbcr(&odd_px, 67, 51, ChromaSubsampling::Quarter, true, 80.0);
    let deblocked = decoder_with(
        IdctMethod::Fractional,
        Rows::Rgb8,
        ChromaUpsampling::Triangle,
    )
    .deblock(zenjpeg::decode::DeblockMode::Boundary4Tap)
    .decode(&odd_prog, Unstoppable)
    .expect("deblocked fractional");
    assert_eq!((deblocked.width(), deblocked.height()), (67, 51));

    // Non-MCU-aligned progressive YCbCr f32 decode exercises
    // `output.rs::idct_block_i16_into_plane` for both interior (`cols == 8`)
    // and right-edge (`cols < 8`) blocks under both Fractional and Libjpeg.
    for method in [IdctMethod::Fractional, IdctMethod::Libjpeg] {
        let ycc_f32 = decoder_with(method, Rows::Rgb8, ChromaUpsampling::Triangle)
            .decode_to_ycbcr_f32(&odd_prog, Unstoppable)
            .expect("decode_to_ycbcr_f32");
        assert_eq!((ycc_f32.width, ycc_f32.height), (67, 51));
    }

    // Exercise IdctMethod::Jpegli (Zune14 / non-turbo h2v2 bias) across 4:4:0,
    // baseline 4:2:2 (fused AVX2 Zune14 row), progressive 4:2:0, scanline 4:2:0,
    // and 640x512 fused parallel 4:2:0/4:2:2/4:4:4 (also with Libjpeg & LibjpegFast).
    let h1v2_jpg = encode_ycbcr(
        &odd_px,
        67,
        51,
        ChromaSubsampling::HalfVertical,
        false,
        85.0,
    );
    let h1v2_j = decoder_with(IdctMethod::Jpegli, Rows::Rgb8, ChromaUpsampling::Triangle)
        .num_threads(1)
        .decode(&h1v2_jpg, Unstoppable)
        .expect("4:4:0 jpegli");
    assert_eq!((h1v2_j.width(), h1v2_j.height()), (67, 51));

    let h2v1_jpg = encode_ycbcr(
        &odd_px,
        67,
        51,
        ChromaSubsampling::HalfHorizontal,
        false,
        85.0,
    );
    let h2v1_j = decoder_with(IdctMethod::Jpegli, Rows::Rgb8, ChromaUpsampling::Triangle)
        .num_threads(1)
        .decode(&h2v1_jpg, Unstoppable)
        .expect("4:2:2 jpegli");
    assert_eq!((h2v1_j.width(), h2v1_j.height()), (67, 51));

    let _ = decoder_with(IdctMethod::Jpegli, Rows::Rgb8, ChromaUpsampling::Triangle)
        .num_threads(1)
        .decode(&odd_prog, Unstoppable)
        .expect("prog 4:2:0 jpegli");
    let _ = decode_scanline_rgb8(
        &decoder_with(IdctMethod::Jpegli, Rows::Rgb8, ChromaUpsampling::Triangle).num_threads(1),
        &ycc_jpg,
    );

    let big_px = smooth_chroma_image(640, 512);
    for sub in [
        ChromaSubsampling::Quarter,
        ChromaSubsampling::HalfHorizontal,
        ChromaSubsampling::None,
    ] {
        let big_jpg = encode_ycbcr(&big_px, 640, 512, sub, false, 82.0);
        for up in [
            ChromaUpsampling::Triangle,
            ChromaUpsampling::NearestNeighbor,
        ] {
            for method in [
                IdctMethod::Libjpeg,
                IdctMethod::Jpegli,
                IdctMethod::LibjpegFast,
            ] {
                let d = decoder_with(method, Rows::Rgb8, up).num_threads(4);
                let _ = d.decode(&big_jpg, Unstoppable).expect("big parallel");
                if sub == ChromaSubsampling::Quarter && up == ChromaUpsampling::Triangle {
                    let _ = decode_scanline_rgb8(&d, &big_jpg);
                }
            }
        }
    }
}

#[test]
fn idct_method_auto_routes_all_paths_and_q100_444() {
    use zenjpeg::decoder::DeblockMode;
    use zenjpeg::encoder::{QYbrSubsampling, XybSubsampling};

    let pixels = gradient_image(96, 64);
    let big_px = smooth_chroma_image(640, 512);

    // 1. 4:4:4 Q100 (all-1s DQT) -> Auto resolves to Libjpeg byte-identically across all paths.
    let q100_444_base = encode_ycbcr(&pixels, 96, 64, ChromaSubsampling::None, false, 100.0);
    let q100_444_prog = encode_ycbcr(&pixels, 96, 64, ChromaSubsampling::None, true, 100.0);
    let q100_444_dri = EncoderConfig::ycbcr(100.0, ChromaSubsampling::None)
        .progressive(false)
        .restart_mcu_rows(4)
        .encode_bytes(&big_px, 640, 512, PixelLayout::Rgb8Srgb)
        .expect("q100 444 dri");

    for (label, jpeg) in [
        ("4:4:4 Q100 base", &q100_444_base),
        ("4:4:4 Q100 prog", &q100_444_prog),
        ("4:4:4 Q100 DRI", &q100_444_dri),
    ] {
        for threads in [1usize, 4] {
            let d_auto = decoder_with(IdctMethod::Auto, Rows::Rgb8, ChromaUpsampling::Triangle)
                .num_threads(threads);
            let d_lib = decoder_with(IdctMethod::Libjpeg, Rows::Rgb8, ChromaUpsampling::Triangle)
                .num_threads(threads);
            assert_eq!(
                d_auto.decode(jpeg, Unstoppable).unwrap().pixels_u8(),
                d_lib.decode(jpeg, Unstoppable).unwrap().pixels_u8(),
                "{label} decode {threads}T: Auto must equal Libjpeg"
            );
            assert_eq!(
                decode_scanline_rgb8(&d_auto, jpeg),
                decode_scanline_rgb8(&d_lib, jpeg),
                "{label} scanline {threads}T: Auto must equal Libjpeg"
            );
        }
    }

    // 2. Every other 8-bit YCbCr frame (4:4:4 Q98, 4:2:0 Q100, 4:2:0 Q85, 4:2:2, 4:4:0)
    //    -> Auto resolves to Fractional byte-identically across decode() & scanline_reader().
    let q98_444 = encode_ycbcr(&pixels, 96, 64, ChromaSubsampling::None, false, 98.0);
    let q100_420 = encode_ycbcr(&pixels, 96, 64, ChromaSubsampling::Quarter, false, 100.0);
    let q85_420_prog = encode_ycbcr(&pixels, 96, 64, ChromaSubsampling::Quarter, true, 85.0);
    let q85_420_dri = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .restart_mcu_rows(4)
        .encode_bytes(&big_px, 640, 512, PixelLayout::Rgb8Srgb)
        .expect("q85 420 dri");
    let q85_422 = encode_ycbcr(
        &pixels,
        96,
        64,
        ChromaSubsampling::HalfHorizontal,
        false,
        85.0,
    );
    let q85_440 = encode_ycbcr(
        &pixels,
        96,
        64,
        ChromaSubsampling::HalfVertical,
        false,
        85.0,
    );

    for (label, jpeg) in [
        ("4:4:4 Q98", &q98_444),
        ("4:2:0 Q100", &q100_420),
        ("4:2:0 Q85 prog", &q85_420_prog),
        ("4:2:0 Q85 DRI", &q85_420_dri),
        ("4:2:2 Q85", &q85_422),
        ("4:4:0 Q85", &q85_440),
    ] {
        for threads in [1usize, 4] {
            let d_auto = decoder_with(IdctMethod::Auto, Rows::Rgb8, ChromaUpsampling::Triangle)
                .num_threads(threads);
            let d_frac = decoder_with(
                IdctMethod::Fractional,
                Rows::Rgb8,
                ChromaUpsampling::Triangle,
            )
            .num_threads(threads);
            assert_eq!(
                d_auto.decode(jpeg, Unstoppable).unwrap().pixels_u8(),
                d_frac.decode(jpeg, Unstoppable).unwrap().pixels_u8(),
                "{label} decode {threads}T: Auto must equal Fractional"
            );
            assert_eq!(
                decode_scanline_rgb8(&d_auto, jpeg),
                decode_scanline_rgb8(&d_frac, jpeg),
                "{label} scanline {threads}T: Auto must equal Fractional"
            );
        }
    }

    // 3. Non-YCbCr & Grayscale resolve cleanly to Libjpeg (byte-identical)
    let gray_jpg = EncoderConfig::grayscale(85.0)
        .encode_bytes(&pixels, 96, 64, PixelLayout::Rgb8Srgb)
        .expect("gray");
    let rgb_jpg = EncoderConfig::rgb(85.0)
        .encode_bytes(&pixels, 96, 64, PixelLayout::Rgb8Srgb)
        .expect("rgb");
    let xyb_jpg = EncoderConfig::xyb(85.0, XybSubsampling::BQuarter)
        .encode_bytes(&pixels, 96, 64, PixelLayout::Rgb8Srgb)
        .expect("xyb");
    let qybr_jpg = EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
        .encode_bytes(&pixels, 96, 64, PixelLayout::Rgb8Srgb)
        .expect("qybr");
    for (label, jpeg) in [
        ("gray", &gray_jpg),
        ("rgb", &rgb_jpg),
        ("xyb", &xyb_jpg),
        ("qybr", &qybr_jpg),
    ] {
        let d_auto = decoder_with(IdctMethod::Auto, Rows::Rgb8, ChromaUpsampling::Triangle);
        let d_lib = decoder_with(IdctMethod::Libjpeg, Rows::Rgb8, ChromaUpsampling::Triangle);
        assert_eq!(
            d_auto.decode(jpeg, Unstoppable).unwrap().pixels_u8(),
            d_lib.decode(jpeg, Unstoppable).unwrap().pixels_u8(),
            "{label}: Auto must match Libjpeg"
        );
    }

    // 4. Unclamped(Auto) rejected cleanly; Unclamped(Libjpeg) works for Rgb8 and rejects NativeStrip;
    //    NativeI16(Auto) normalizes to Libjpeg.
    assert!(
        Decoder::new()
            .with_output(Output::Source {
                format: Rows::Rgb8,
                via: Reconstruction::Unclamped(IdctMethod::Auto),
            })
            .scanline_reader(&q85_420_dri)
            .is_err()
    );
    assert!(
        Decoder::new()
            .with_output(Output::Source {
                format: Rows::NativeStrip,
                via: Reconstruction::Unclamped(IdctMethod::Libjpeg),
            })
            .scanline_reader(&q100_420)
            .is_err()
    );
    assert!(
        Decoder::new()
            .with_output(Output::Source {
                format: Rows::Rgb8,
                via: Reconstruction::Unclamped(IdctMethod::Libjpeg),
            })
            .scanline_reader(&q100_420)
            .is_ok()
    );
    let mut r_nat_auto = Decoder::new()
        .with_output(Output::Source {
            format: Rows::NativeI16,
            via: Reconstruction::Integer(IdctMethod::Auto),
        })
        .scanline_reader(&q100_420)
        .expect("native i16 auto");
    let mut y = vec![0i16; 96 * 64];
    let mut cb = vec![0i16; 48 * 32];
    let mut cr = vec![0i16; 48 * 32];
    let (ry, _) = r_nat_auto
        .read_rows_ycbcr_native_i16(&mut y, 96, &mut cb, &mut cr, 48, 64)
        .expect("read native i16");
    assert_eq!(ry, 64);

    // 5. DeblockMode::Boundary4Tap pairs cleanly with IdctMethod::Auto (matches Fractional + Boundary4Tap).
    let q40_420 = encode_ycbcr(&pixels, 96, 64, ChromaSubsampling::Quarter, false, 40.0);
    let db_auto = decoder_with(IdctMethod::Auto, Rows::Rgb8, ChromaUpsampling::Triangle)
        .deblock(DeblockMode::Boundary4Tap)
        .decode(&q40_420, Unstoppable)
        .expect("deblock auto");
    let db_frac = decoder_with(
        IdctMethod::Fractional,
        Rows::Rgb8,
        ChromaUpsampling::Triangle,
    )
    .deblock(DeblockMode::Boundary4Tap)
    .decode(&q40_420, Unstoppable)
    .expect("deblock frac");
    assert_eq!(db_auto.pixels_u8(), db_frac.pixels_u8());

    // 6. Grayscale baseline via scanline_reader (covers ParsedScanData::resolve_idct_method n != 3)
    //    and multi-threaded restart-marker wave reader (covers incremental_wave::try_new).
    let gray_in: Vec<u8> = pixels.as_chunks::<3>().0.iter().map(|p| p[1]).collect();
    let mut enc_g = EncoderConfig::grayscale(85.0)
        .progressive(false)
        .encode_from_bytes(96, 64, PixelLayout::Gray8Srgb)
        .expect("gray enc");
    enc_g.push_packed(&gray_in, Unstoppable).expect("push");
    let gray_base = enc_g.finish().expect("finish");
    let mut g_reader = decoder_with(IdctMethod::Auto, Rows::Gray8, ChromaUpsampling::Triangle)
        .scanline_reader(&gray_base)
        .expect("gray scanline");
    let mut g_out = vec![0u8; 96 * 64];
    let mut gy = 0;
    while gy < 64 {
        gy += g_reader
            .read_rows_gray8(imgref::ImgRefMut::new(&mut g_out[gy * 96..], 96, 64 - gy))
            .expect("read gray");
    }

    #[cfg(feature = "parallel")]
    {
        let mut enc_rst = EncoderConfig::ycbcr(80.0, ChromaSubsampling::Quarter)
            .progressive(false)
            .restart_mcu_rows(1)
            .encode_from_bytes(96, 64, PixelLayout::Rgb8Srgb)
            .expect("rst enc");
        enc_rst.push_packed(&pixels, Unstoppable).expect("push");
        let rst_jpg = enc_rst.finish().expect("finish");
        let mut w_auto = decoder_with(IdctMethod::Auto, Rows::Rgb8, ChromaUpsampling::Triangle)
            .num_threads(2)
            .scanline_reader(&rst_jpg)
            .expect("wave auto");
        let mut w_frac = decoder_with(
            IdctMethod::Fractional,
            Rows::Rgb8,
            ChromaUpsampling::Triangle,
        )
        .num_threads(2)
        .scanline_reader(&rst_jpg)
        .expect("wave frac");
        let mut buf_a = vec![0u8; 96 * 64 * 3];
        let mut buf_f = vec![0u8; 96 * 64 * 3];
        let (mut ya, mut yf) = (0, 0);
        while ya < 64 {
            ya += w_auto
                .read_rows_rgb8(imgref::ImgRefMut::new(
                    &mut buf_a[ya * 96 * 3..],
                    96 * 3,
                    64 - ya,
                ))
                .expect("read wave auto");
        }
        while yf < 64 {
            yf += w_frac
                .read_rows_rgb8(imgref::ImgRefMut::new(
                    &mut buf_f[yf * 96 * 3..],
                    96 * 3,
                    64 - yf,
                ))
                .expect("read wave frac");
        }
        assert_eq!(buf_a, buf_f, "wave scanline Auto must match Fractional");
    }
}

#[cfg(feature = "fast-restoration")]
#[test]
fn idct_method_auto_pairs_with_restoration() {
    use zenjpeg::decoder::Restoration;

    let pixels = gradient_image(96, 64);
    let low_q = encode_ycbcr(&pixels, 96, 64, ChromaSubsampling::Quarter, false, 35.0);
    let high_q98 = encode_ycbcr(&pixels, 96, 64, ChromaSubsampling::None, false, 98.0);
    let high_q100 = encode_ycbcr(&pixels, 96, 64, ChromaSubsampling::None, false, 100.0);

    // Low-Q restored with Auto matches Fractional + Restoration byte-identically.
    let auto_rest = decoder_with(IdctMethod::Auto, Rows::Rgb8, ChromaUpsampling::Triangle)
        .restoration(Restoration::fast())
        .decode(&low_q, Unstoppable)
        .expect("auto + fast restoration");
    let frac_rest = decoder_with(
        IdctMethod::Fractional,
        Rows::Rgb8,
        ChromaUpsampling::Triangle,
    )
    .restoration(Restoration::fast())
    .decode(&low_q, Unstoppable)
    .expect("frac + fast restoration");
    assert!(auto_rest.restoration().unwrap().applied());
    assert_eq!(auto_rest.pixels_u8(), frac_rest.pixels_u8());

    // Bypassed high-Q frames remain bit-identical to plain Auto decode (Fractional at Q98, Libjpeg at Q100).
    for (label, jpg, expected_plain) in [
        ("Q98 4:4:4", &high_q98, IdctMethod::Fractional),
        ("Q100 4:4:4", &high_q100, IdctMethod::Libjpeg),
    ] {
        let bypassed = decoder_with(IdctMethod::Auto, Rows::Rgb8, ChromaUpsampling::Triangle)
            .restoration(Restoration::fast())
            .decode(jpg, Unstoppable)
            .expect("bypassed restoration");
        assert!(
            !bypassed.restoration().unwrap().applied(),
            "{label} should bypass restoration"
        );
        let plain = decoder_with(expected_plain, Rows::Rgb8, ChromaUpsampling::Triangle)
            .decode(jpg, Unstoppable)
            .expect("plain");
        assert_eq!(
            bypassed.pixels_u8(),
            plain.pixels_u8(),
            "{label}: bypassed Auto+Restoration must match plain {expected_plain:?}"
        );
    }

    #[cfg(feature = "smart-restoration")]
    {
        let smart_low = decoder_with(IdctMethod::Auto, Rows::Rgb8, ChromaUpsampling::Triangle)
            .restoration(Restoration::smart())
            .decode(&low_q, Unstoppable)
            .expect("auto + smart restoration");
        assert!(smart_low.restoration().is_some());
    }
}
