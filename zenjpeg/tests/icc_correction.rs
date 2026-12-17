//! Explicit colour correction (`Decoder::correct_color`) on every decode route.
//!
//! A correction either changes the samples (and every route that cannot apply
//! it refuses), or leaves them exactly as an uncorrected decode returns them.
#![cfg(any(feature = "lcms", feature = "moxcms"))]

use enough::Unstoppable;
use imgref::ImgRefMut;
use zenjpeg::decoder::{
    Decoder, IccFallback, IccPreserve, OutputTarget, PixelFormat, PreserveConfig, TargetColorSpace,
    extract_icc_profile,
};
use zenjpeg::decoder::{ErrorKind, Result, StandardProfile};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout};
use zenpixels_convert::icc_profiles::{ADOBE_RGB, DISPLAY_P3_V4};

const W: usize = 48;
const H: usize = 32;

/// Saturated, varied colours, so a gamut conversion moves most samples.
fn untagged() -> Vec<u8> {
    let mut src = vec![0u8; W * H * 3];
    for (i, p) in src.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (x, y) = (i % W, i / W);
        *p = [(x * 5) as u8, (y * 7) as u8, ((x ^ y) * 9) as u8];
    }
    EncoderConfig::ycbcr(90, ChromaSubsampling::None)
        .encode_bytes(&src, W as u32, H as u32, PixelLayout::Rgb8Srgb)
        .unwrap()
}

/// `jpeg` with `icc` in one APP2 chunk after SOI.
fn tagged(jpeg: &[u8], icc: &[u8]) -> Vec<u8> {
    let mut seg = b"ICC_PROFILE\0\x01\x01".to_vec();
    seg.extend_from_slice(icc);
    let mut out = jpeg[..2].to_vec();
    out.extend_from_slice(&[0xFF, 0xE2]);
    out.extend_from_slice(&u16::try_from(seg.len() + 2).unwrap().to_be_bytes());
    out.extend_from_slice(&seg);
    out.extend_from_slice(&jpeg[2..]);
    out
}

/// The sRGB IEC61966-2.1 profile a camera wrote (committed fuzz seed).
fn srgb_profile() -> Vec<u8> {
    let camera = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fuzz/seeds/Canon_40D.jpg"
    ))
    .unwrap();
    let profile = extract_icc_profile(&camera).unwrap();
    assert!(zenpixels::icc::IccIdentification::is_common_srgb(&profile));
    profile
}

fn u8_pixels(decoder: &Decoder, jpeg: &[u8], format: PixelFormat) -> Vec<u8> {
    let image = decoder
        .clone()
        .output_format(format)
        .decode(jpeg, Unstoppable)
        .unwrap();
    image.pixels_u8().unwrap().to_vec()
}

fn f32_pixels(decoder: &Decoder, jpeg: &[u8], target: OutputTarget) -> Vec<u32> {
    let image = decoder
        .clone()
        .output_target(target)
        .decode(jpeg, Unstoppable)
        .unwrap();
    image
        .pixels_f32()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn a_profile_already_in_the_target_space_leaves_samples_unchanged() {
    let srgb = srgb_profile();
    for (label, icc, target) in [
        ("sRGB", &srgb[..], TargetColorSpace::Srgb),
        ("Display P3", DISPLAY_P3_V4, TargetColorSpace::DisplayP3),
    ] {
        let jpeg = tagged(&untagged(), icc);
        let plain = Decoder::new();
        let corrected = Decoder::new().correct_color(Some(target));
        for format in [PixelFormat::Rgb, PixelFormat::Rgba, PixelFormat::Bgr] {
            assert!(
                u8_pixels(&plain, &jpeg, format) == u8_pixels(&corrected, &jpeg, format),
                "{label} {format:?}"
            );
        }
        for output in [OutputTarget::SrgbF32, OutputTarget::LinearF32] {
            assert!(
                f32_pixels(&plain, &jpeg, output) == f32_pixels(&corrected, &jpeg, output),
                "{label} {output:?}"
            );
        }
    }
}

#[test]
fn untagged_rgb_is_converted_as_srgb() {
    let jpeg = untagged();
    let plain = u8_pixels(&Decoder::new(), &jpeg, PixelFormat::Rgb);
    let to = |target| Decoder::new().correct_color(Some(target));
    assert_eq!(
        u8_pixels(&to(TargetColorSpace::Srgb), &jpeg, PixelFormat::Rgb),
        plain
    );
    // An unusable profile recovered as sRGB takes the same conversion.
    let broken = tagged(&jpeg, &[0x55; 132]);
    for target in [TargetColorSpace::DisplayP3, TargetColorSpace::Rec2020] {
        let converted = u8_pixels(&to(target), &jpeg, PixelFormat::Rgb);
        let changed = converted.iter().zip(&plain).filter(|(a, b)| a != b);
        assert!(changed.count() > plain.len() / 4, "{target:?}");
        let recovered = to(target).with_icc_fallback(IccFallback::AssumeSrgb);
        assert_eq!(
            u8_pixels(&recovered, &broken, PixelFormat::Rgb),
            converted,
            "{target:?}"
        );
    }
}

fn scanline_rgb8(decoder: &Decoder, jpeg: &[u8]) -> Result<Vec<u8>> {
    let mut reader = decoder.scanline_reader(jpeg)?;
    let mut out = vec![0u8; W * H * 3];
    let mut row = 0;
    while row < H {
        let rows = ImgRefMut::new(&mut out[row * W * 3..], W * 3, H - row);
        row += reader.read_rows_rgb8(rows)?;
    }
    Ok(out)
}

fn rows_rgb8(decoder: &Decoder, jpeg: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let collect = |row: zenjpeg::decoder::RowSlice<'_>| {
        out.extend_from_slice(row.as_bytes());
        Ok(())
    };
    decoder.decode_rows(jpeg, PixelFormat::Rgb, collect, Unstoppable)?;
    Ok(out)
}

fn rows_f32(decoder: &Decoder, jpeg: &[u8]) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    let collect = |row: zenjpeg::decoder::RowSliceF32<'_>| {
        out.extend_from_slice(row.as_slice());
        Ok(())
    };
    decoder.decode_rows_f32(jpeg, PixelFormat::RgbaF32, collect, Unstoppable)?;
    Ok(out)
}

/// Streaming routes return source samples, so they refuse every request
/// `decode()` would honour by changing them, and serve the rest unchanged.
#[test]
fn streaming_routes_refuse_a_correction_they_cannot_apply() {
    let plain = untagged();
    let p3 = tagged(&plain, DISPLAY_P3_V4);
    let srgb = tagged(&plain, &srgb_profile());
    for (label, jpeg, target, changes) in [
        ("P3 to sRGB", &p3, TargetColorSpace::Srgb, true),
        ("untagged to P3", &plain, TargetColorSpace::DisplayP3, true),
        ("sRGB to Rec. 2020", &srgb, TargetColorSpace::Rec2020, true),
        ("untagged to sRGB", &plain, TargetColorSpace::Srgb, false),
        ("sRGB to sRGB", &srgb, TargetColorSpace::Srgb, false),
        ("P3 to P3", &p3, TargetColorSpace::DisplayP3, false),
    ] {
        let decoder = Decoder::new().correct_color(Some(target));
        let full = u8_pixels(&decoder, jpeg, PixelFormat::Rgb);
        let routes = [
            ("scanline", scanline_rgb8(&decoder, jpeg)),
            ("decode_rows", rows_rgb8(&decoder, jpeg)),
        ];
        for (route, result) in routes {
            match result {
                Ok(rows) => {
                    assert!(!changes, "{label}: {route} served uncorrected rows");
                    assert!(rows == full, "{label}: {route} differs from decode()");
                }
                Err(e) => {
                    assert!(changes, "{label}: {route} refused: {e}");
                    let refused = matches!(e.kind(), ErrorKind::UnsupportedFeature { .. });
                    assert!(refused, "{label}: {route}: {e}");
                }
            }
        }
        let float = rows_f32(&decoder, jpeg);
        assert_eq!(float.is_err(), changes, "{label}: decode_rows_f32");
    }
}

#[test]
fn drop_standard_removes_only_an_identified_srgb_profile() {
    let srgb = srgb_profile();
    // Text is no identification: a Display P3 profile that mentions sRGB.
    let mut mentions_srgb = DISPLAY_P3_V4.to_vec();
    mentions_srgb.extend_from_slice(b"sRGB IEC61966-2.1");
    let extras = |icc: &[u8], preserve: IccPreserve| {
        let jpeg = tagged(&untagged(), icc);
        let decoder = Decoder::new().preserve(PreserveConfig::default().icc(preserve));
        decoder
            .decode(&jpeg, Unstoppable)
            .unwrap()
            .extras()
            .cloned()
            .unwrap()
    };
    for (label, icc, standard) in [
        ("sRGB", &srgb[..], Some(StandardProfile::SrgbIec61966)),
        (
            "Display P3",
            DISPLAY_P3_V4,
            Some(StandardProfile::DisplayP3),
        ),
        ("P3 mentioning sRGB", &mentions_srgb[..], None),
        ("Adobe RGB", ADOBE_RGB, None),
    ] {
        let all = extras(icc, IccPreserve::All);
        assert_eq!(all.icc_profile(), Some(icc), "{label}");
        assert_eq!(all.icc_is_standard(), standard, "{label}");
        let dropped = extras(icc, IccPreserve::DropStandard);
        let kept = standard != Some(StandardProfile::SrgbIec61966);
        let want = kept.then_some(icc);
        assert_eq!(dropped.icc_profile(), want, "{label}");
    }
}

/// Untagged gray is sRGB gray. Targets on the sRGB curve leave it unchanged,
/// Rec.2020 applies its BT.709 curve, and an unusable profile recovered as
/// sRGB takes the same conversion; without a fallback it is refused.
#[test]
fn untagged_gray_is_converted_as_srgb() {
    let src: Vec<u8> = (0..W * H).map(|i| (i * 7 % 251) as u8).collect();
    let gray = EncoderConfig::grayscale(90)
        .encode_bytes(&src, W as u32, H as u32, PixelLayout::Gray8Srgb)
        .unwrap();
    let to = |target| Decoder::new().correct_color(Some(target));
    let plain = u8_pixels(&Decoder::new(), &gray, PixelFormat::Rgb);
    for target in [TargetColorSpace::Srgb, TargetColorSpace::DisplayP3] {
        let corrected = u8_pixels(&to(target), &gray, PixelFormat::Rgb);
        assert_eq!(corrected, plain, "{target:?}");
    }
    let rec2020 = u8_pixels(&to(TargetColorSpace::Rec2020), &gray, PixelFormat::Rgb);
    for (p, q) in plain
        .as_chunks::<3>()
        .0
        .iter()
        .zip(rec2020.as_chunks::<3>().0)
    {
        let l = linear_srgb::default::srgb_to_linear(f32::from(p[0]) / 255.0);
        let v = if l < 0.018 {
            4.5 * l
        } else {
            1.099 * l.powf(0.45) - 0.099
        };
        assert!((f32::from(q[0]) - 255.0 * v).abs() <= 1.0, "{p:?} -> {q:?}");
        assert!(q.iter().all(|&c| c == q[0]), "{q:?}");
    }
    let broken = tagged(&gray, &[0x55; 132]);
    let recovered = to(TargetColorSpace::Rec2020).with_icc_fallback(IccFallback::AssumeSrgb);
    assert_eq!(u8_pixels(&recovered, &broken, PixelFormat::Rgb), rec2020);
    let refused = to(TargetColorSpace::Rec2020)
        .output_format(PixelFormat::Rgb)
        .decode(&broken, Unstoppable);
    assert!(refused.is_err(), "an unusable gray profile was corrected");
}

/// A gray frame's profile maps its one channel to the target curve. Here the
/// profile is linear, so sRGB output applies the sRGB curve to the samples.
#[cfg(feature = "zencodec")]
#[test]
fn gray_profiles_correct_the_gray_channel() {
    use zenpixels_convert::icc_profiles::SynthesizedIcc;
    let linear = zencodec::Cicp::new(1, 8, 0, true);
    let SynthesizedIcc::Profile(icc) = SynthesizedIcc::for_gray_cicp(linear) else {
        panic!("no linear gray profile");
    };
    let src: Vec<u8> = (0..W * H).map(|i| (i * 7 % 251) as u8).collect();
    let gray = EncoderConfig::grayscale(90)
        .encode_bytes(&src, W as u32, H as u32, PixelLayout::Gray8Srgb)
        .unwrap();
    let jpeg = tagged(&gray, &icc);
    let samples = u8_pixels(&Decoder::new(), &jpeg, PixelFormat::Gray);
    let srgb = Decoder::new().correct_color(Some(TargetColorSpace::Srgb));
    for format in [PixelFormat::Rgb, PixelFormat::Bgra] {
        let channels = if format == PixelFormat::Rgb { 3 } else { 4 };
        let corrected = u8_pixels(&srgb, &jpeg, format);
        for (&v, pixel) in samples.iter().zip(corrected.chunks_exact(channels)) {
            let want = 255.0 * linear_srgb::default::linear_to_srgb(f32::from(v) / 255.0);
            let got = f32::from(pixel[0]);
            assert!((got - want).abs() <= 1.0, "{format:?} {v}: {got} vs {want}");
            assert!(pixel[..3].iter().all(|&c| c == pixel[0]), "{format:?}");
        }
    }
    // The profile is linear: linear output is the float samples, clamped to
    // the profile's [0, 1] domain. Ringing leaves some outside it.
    let encoded = f32_pixels(&Decoder::new(), &jpeg, OutputTarget::SrgbF32);
    let linear = f32_pixels(&srgb, &jpeg, OutputTarget::LinearF32);
    let outside = encoded
        .iter()
        .filter(|&&v| !(0.0..=1.0).contains(&f32::from_bits(v)))
        .count();
    assert!(outside > 0, "no ringing outside [0, 1] to clamp");
    for (want, got) in encoded.iter().zip(&linear) {
        let (want, got) = (f32::from_bits(*want).clamp(0.0, 1.0), f32::from_bits(*got));
        assert!((got - want).abs() < 1e-3, "{got} vs {want}");
    }
    assert!(scanline_rgb8(&srgb, &jpeg).is_err(), "scanline served it");
}

/// Float output keeps colours a target cannot hold: saturated Display P3
/// greens and reds fall below 0 in sRGB.
#[test]
fn corrected_float_output_keeps_out_of_gamut_colours() {
    let p3 = tagged(&untagged(), DISPLAY_P3_V4);
    let decoder = Decoder::new().correct_color(Some(TargetColorSpace::Srgb));
    for output in [OutputTarget::SrgbF32, OutputTarget::LinearF32] {
        let min = f32_pixels(&decoder, &p3, output)
            .iter()
            .map(|&v| f32::from_bits(v))
            .fold(f32::INFINITY, f32::min);
        assert!(min < -0.01, "{output:?}: min {min}");
    }
}

/// ICC transforms are defined on [0, 1]. Decoded float samples ring outside
/// it; both backends clamp RGB curve input, and sRGB fits inside Display P3
/// and Rec. 2020, so the corrected output stays in [0, 1].
#[test]
fn ringing_does_not_leave_an_in_gamut_correction_out_of_range() {
    let srgb = tagged(&untagged(), &srgb_profile());
    let encoded = f32_pixels(&Decoder::new(), &srgb, OutputTarget::SrgbF32);
    assert!(
        encoded
            .iter()
            .any(|&v| !(0.0..=1.0).contains(&f32::from_bits(v))),
        "fixture has no ringing outside [0, 1]"
    );
    for target in [TargetColorSpace::DisplayP3, TargetColorSpace::Rec2020] {
        let decoder = Decoder::new().correct_color(Some(target));
        for output in [OutputTarget::SrgbF32, OutputTarget::LinearF32] {
            let (lo, hi) = f32_pixels(&decoder, &srgb, output)
                .iter()
                .map(|&v| f32::from_bits(v))
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), v| {
                    (lo.min(v), hi.max(v))
                });
            assert!(
                lo >= -1e-4 && hi <= 1.0 + 1e-4,
                "{target:?} {output:?}: [{lo}, {hi}]"
            );
        }
    }
}
