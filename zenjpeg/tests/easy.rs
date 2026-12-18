//! `zenjpeg::easy`: decoding into a target format and colour space, and
//! encoding from any layout, checked against independent references.
//!
//! - Colour conversion: the sRGB curves and RGB-to-RGB matrices derived here
//!   from the published chromaticities, applied to the decoder's own output.
//! - HDR: the SMPTE ST 2084 (PQ) curve written out here.
//! - Encoded files: read back with `jpeg-decoder`, profile and EXIF bytes
//!   included; markers walked here.
//! - Pass-through paths: byte equality with the zencodec decoder and encoder.
#![cfg(feature = "easy")]

use std::borrow::Cow;
use std::sync::Arc;

use zencodec::decode::{Decode as _, DecodeJob as _, DecoderConfig as _};
use zencodec::encode::{EncodeJob as _, Encoder as _, EncoderConfig as _};
use zencodec::{Metadata, MetadataPolicy, Orientation, OrientationHint};
use zenjpeg::easy::{ColorTarget, Decode, Encode};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig};
use zenjpeg::{JpegDecoderConfig, JpegEncoderConfig};
use zenpixels::{
    AlphaMode, ColorSpace, PixelBuf, PixelFormat, PixelView, Primaries, RenderingIntent,
    SampleLayout, Transfer,
};

const W: u32 = 61;
const H: u32 = 37;

/// Saturated noise with flat patches: chroma outside sRGB once read as
/// Display P3, and both flat and busy 8x8 blocks.
fn photo(w: u32, h: u32) -> Vec<u8> {
    let mut state = 0x2545_f491_u32;
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let noise = (state >> 24) as u8 / 4;
            let patch = ((x / 12) + (y / 9)) % 4;
            let base = match patch {
                0 => [230, 20, 30],
                1 => [20, 210, 40],
                2 => [30, 40, 220],
                _ => [200, 190, 20],
            };
            out.extend(base.map(|c: u8| c.saturating_add(noise)));
        }
    }
    out
}

fn p3_profile() -> Arc<[u8]> {
    Arc::from(zenpixels_convert::icc_profiles::DISPLAY_P3_V4)
}

fn icc_format(layout: SampleLayout, profile: &Arc<[u8]>) -> PixelFormat {
    let channels = if layout.order().is_gray_family() {
        1
    } else {
        3
    };
    PixelFormat::new(
        layout,
        ColorSpace::icc(
            profile.clone(),
            channels,
            AlphaMode::None,
            RenderingIntent::RelativeColorimetric,
        ),
    )
    .unwrap()
}

/// A JPEG of `rgb` written by the zencodec encoder, labelled with `format`.
fn jpeg_of(rgb: &[u8], format: &PixelFormat, metadata: Option<Metadata>) -> Vec<u8> {
    let view = PixelView::new(rgb, W, H, W as usize * 3, format).unwrap();
    let job = JpegEncoderConfig::new().with_calibrated_quality(92.0).job();
    let job = match metadata {
        Some(meta) => job
            .try_with_metadata_policy(meta, MetadataPolicy::PreserveExact)
            .unwrap(),
        None => job,
    };
    job.encoder().unwrap().encode(view).unwrap().into_vec()
}

/// The zencodec decoder's own output for `layout`, labelled with the file's colour.
fn adapter_decode(jpeg: &[u8], layout: SampleLayout, hint: OrientationHint) -> PixelBuf {
    JpegDecoderConfig::new()
        .job()
        .with_orientation(hint)
        .decoder(
            Cow::Borrowed(jpeg),
            &[zencodec::helpers::codec_spec(layout)],
        )
        .unwrap()
        .decode()
        .unwrap()
        .into_buffer()
}

fn packed(buf: &PixelBuf) -> Vec<u8> {
    (0..buf.height())
        .flat_map(|y| buf.row(y).to_vec())
        .collect()
}

/// Linear RGB to XYZ for primaries and white given as xy chromaticities.
fn rgb_to_xyz(primaries: [[f64; 2]; 3], white: [f64; 2]) -> [[f64; 3]; 3] {
    let xyz = |[x, y]: [f64; 2]| [x / y, 1.0, (1.0 - x - y) / y];
    let p = primaries.map(xyz);
    let m = [
        [p[0][0], p[1][0], p[2][0]],
        [p[0][1], p[1][1], p[2][1]],
        [p[0][2], p[1][2], p[2][2]],
    ];
    let w = xyz(white);
    let inv = invert(m);
    let s: [f64; 3] = core::array::from_fn(|i| (0..3).map(|j| inv[i][j] * w[j]).sum());
    core::array::from_fn(|r| core::array::from_fn(|c| m[r][c] * s[c]))
}

fn invert(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c = |r: usize, k: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (k1, k2) = ((k + 1) % 3, (k + 2) % 3);
        m[r1][k1] * m[r2][k2] - m[r1][k2] * m[r2][k1]
    };
    let det: f64 = (0..3).map(|k| m[0][k] * c(0, k)).sum();
    core::array::from_fn(|r| core::array::from_fn(|k| c(k, r) / det))
}

fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

const D65: [f64; 2] = [0.3127, 0.3290];
const BT709: [[f64; 2]; 3] = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]];
const P3: [[f64; 2]; 3] = [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]];
const BT2020: [[f64; 2]; 3] = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]];

/// Linear RGB in `from` primaries to linear RGB in `to` (both D65, so
/// relative colorimetric needs no adaptation).
fn rgb_matrix(from: [[f64; 2]; 3], to: [[f64; 2]; 3]) -> [[f64; 3]; 3] {
    let a = rgb_to_xyz(from, D65);
    let b = invert(rgb_to_xyz(to, D65));
    core::array::from_fn(|r| core::array::from_fn(|c| (0..3).map(|k| b[r][k] * a[k][c]).sum()))
}

fn apply(m: &[[f64; 3]; 3], l: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|r| (0..3).map(|c| m[r][c] * l[c]).sum::<f64>())
}

/// 8-bit sRGB-transfer samples in `from` primaries converted to `to`, clipped.
fn convert_u8(rgb: &[u8], from: [[f64; 2]; 3], to: [[f64; 2]; 3]) -> Vec<u8> {
    let m = rgb_matrix(from, to);
    rgb.chunks(3)
        .flat_map(|px| {
            let l = [0, 1, 2].map(|i| srgb_to_linear(f64::from(px[i]) / 255.0));
            apply(&m, l).map(|v| (linear_to_srgb(v) * 255.0).round() as u8)
        })
        .collect()
}

/// SMPTE ST 2084 inverse EOTF: absolute luminance to a PQ signal in 0..=1.
#[cfg(feature = "ultrahdr")]
fn pq(nits: f64) -> f64 {
    let (m1, m2) = (2610.0 / 16384.0, 2523.0 / 4096.0 * 128.0);
    let (c1, c2, c3) = (
        3424.0 / 4096.0,
        2413.0 / 4096.0 * 32.0,
        2392.0 / 4096.0 * 32.0,
    );
    let y = (nits / 10_000.0).clamp(0.0, 1.0).powf(m1);
    ((c1 + c2 * y) / (1.0 + c3 * y)).powf(m2)
}

/// The JPEG's marker segments before the first scan: (marker, payload).
fn segments(jpeg: &[u8]) -> Vec<(u8, &[u8])> {
    let mut out = Vec::new();
    let mut i = 2;
    while i + 4 <= jpeg.len() && jpeg[i] == 0xFF {
        let marker = jpeg[i + 1];
        let len = usize::from(u16::from_be_bytes([jpeg[i + 2], jpeg[i + 3]]));
        out.push((marker, &jpeg[i + 4..i + 2 + len]));
        if marker == 0xDA {
            break;
        }
        i += 2 + len;
    }
    out
}

/// The frame marker and each component's sampling byte.
fn frame(jpeg: &[u8]) -> (u8, Vec<u8>) {
    let (marker, sof) = segments(jpeg)
        .into_iter()
        .find(|(m, _)| matches!(m, 0xC0..=0xC2))
        .unwrap();
    let comps = usize::from(sof[5]);
    (marker, (0..comps).map(|c| sof[6 + 3 * c + 1]).collect())
}

fn max_diff(a: &[u8], b: &[u8]) -> u8 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap()
}

#[test]
fn untagged_targets_the_decoder_writes_are_its_output_byte_for_byte() {
    let jpeg = jpeg_of(&photo(W, H), &PixelFormat::RGB8_SRGB, None);
    for (target, layout) in [
        (PixelFormat::RGB8_SRGB, SampleLayout::RGB8),
        (PixelFormat::RGBA8_SRGB, SampleLayout::RGBA8),
        (PixelFormat::BGRA8_SRGB, SampleLayout::BGRA8),
    ] {
        let easy = Decode::new(&jpeg).with_layout(layout).decode().unwrap();
        let direct = adapter_decode(&jpeg, layout, OrientationHint::Correct);
        assert_eq!(easy.format(), &target);
        assert_eq!(packed(&easy), packed(&direct), "{target:?}");
    }
}

#[test]
fn display_p3_file_converts_to_srgb_like_the_colour_maths() {
    let profile = p3_profile();
    let jpeg = jpeg_of(
        &photo(W, H),
        &icc_format(SampleLayout::RGB8, &profile),
        None,
    );
    let stored = packed(&adapter_decode(
        &jpeg,
        SampleLayout::RGB8,
        OrientationHint::Correct,
    ));
    let reference = convert_u8(&stored, P3, BT709);

    let easy = Decode::new(&jpeg).decode().unwrap();
    assert_eq!(easy.format(), &PixelFormat::RGB8_SRGB);
    let easy = packed(&easy);
    // The profile stores its primaries as D50-adapted s15.16 values.
    assert!(
        max_diff(&easy, &reference) <= 1,
        "max {}",
        max_diff(&easy, &reference)
    );
    // And the conversion happened: saturated P3 lands outside sRGB.
    let moved = easy
        .iter()
        .zip(&stored)
        .filter(|(a, b)| a.abs_diff(**b) > 4)
        .count();
    assert!(moved > easy.len() / 4, "only {moved} samples moved");
}

#[test]
fn gray_file_decodes_to_gray_directly_and_to_equal_rgb() {
    let gray: Vec<u8> = photo(W, H).chunks(3).map(|px| px[1]).collect();
    let format = PixelFormat::GRAY8_SRGB;
    let view = PixelView::new(&gray, W, H, W as usize, &format).unwrap();
    let jpeg = JpegEncoderConfig::new()
        .with_calibrated_quality(92.0)
        .encode(view)
        .unwrap()
        .into_vec();
    let direct = packed(&adapter_decode(
        &jpeg,
        SampleLayout::GRAY8,
        OrientationHint::Correct,
    ));
    assert_eq!(direct.len(), (W * H) as usize, "fixture decodes as gray");

    let easy = Decode::new(&jpeg)
        .with_layout(SampleLayout::GRAY8)
        .decode()
        .unwrap();
    assert_eq!(packed(&easy), direct);
    let rgb = packed(&Decode::new(&jpeg).decode().unwrap());
    let expanded: Vec<u8> = direct.iter().flat_map(|&v| [v, v, v]).collect();
    assert_eq!(rgb, expanded);
}

#[test]
fn decode_into_matches_decode_and_refuses_a_wrong_size() {
    let jpeg = jpeg_of(
        &photo(W, H),
        &icc_format(SampleLayout::RGB8, &p3_profile()),
        None,
    );
    let expected = Decode::new(&jpeg)
        .with_layout(SampleLayout::RGBA8)
        .decode()
        .unwrap();
    let mut dst = PixelBuf::new(W, H, PixelFormat::RGBA8_SRGB).unwrap();
    Decode::new(&jpeg)
        .decode_into(&mut dst.as_view_mut())
        .unwrap();
    assert_eq!(packed(&dst), packed(&expected));

    let mut wrong = PixelBuf::new(H, W, PixelFormat::RGBA8_SRGB).unwrap();
    assert!(
        Decode::new(&jpeg)
            .decode_into(&mut wrong.as_view_mut())
            .is_err()
    );
}

#[test]
fn float_and_16_bit_targets_agree_with_the_8_bit_conversion() {
    let jpeg = jpeg_of(
        &photo(W, H),
        &icc_format(SampleLayout::RGB8, &p3_profile()),
        None,
    );
    let rgb8 = packed(&Decode::new(&jpeg).decode().unwrap());

    let linear = Decode::new(&jpeg)
        .with_layout(SampleLayout::RGBF32)
        .decode()
        .unwrap();
    assert_eq!(linear.format(), &PixelFormat::RGBF32_LINEAR);
    let linear: Vec<f32> = bytemuck::pod_collect_to_vec(&packed(&linear));
    let rgb16 = Decode::new(&jpeg)
        .with_layout(SampleLayout::RGB16)
        .decode()
        .unwrap();
    assert_eq!(rgb16.format(), &PixelFormat::RGB16_SRGB);
    let rgb16: Vec<u16> = bytemuck::pod_collect_to_vec(&packed(&rgb16));

    // sRGB decoding curve, written out (IEC 61966-2-1).
    let to_linear = |v: f32| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    for ((&q, &l), &w) in rgb8.iter().zip(&linear).zip(&rgb16) {
        let q = f32::from(q) / 255.0;
        // The float path decodes in float, so it differs from the 8-bit
        // result by rounding plus a little decoder precision.
        assert!(
            (to_linear(q) - l.clamp(0.0, 1.0)).abs() < 0.02,
            "{q} vs linear {l}"
        );
        assert!(
            (f32::from(w) / 65535.0 - q).abs() < 2.5 / 255.0,
            "{q} vs {w}"
        );
    }
}

#[test]
fn orientation_hint_is_honoured_and_preserve_is_recorded() {
    let meta = Metadata::default().with_orientation(Orientation::Rotate90);
    let jpeg = jpeg_of(&photo(W, H), &PixelFormat::RGB8_SRGB, Some(meta));
    let info = JpegDecoderConfig::new().job().probe(&jpeg).unwrap();
    assert_eq!(info.orientation, Orientation::Rotate90, "fixture");

    let upright = Decode::new(&jpeg).decode().unwrap();
    assert_eq!((upright.width(), upright.height()), (H, W));
    assert_eq!(upright.orientation(), Orientation::Identity);
    let adapter = adapter_decode(&jpeg, SampleLayout::RGB8, OrientationHint::Correct);
    assert_eq!(packed(&upright), packed(&adapter));

    let stored = Decode::new(&jpeg)
        .with_orientation(OrientationHint::Preserve)
        .decode()
        .unwrap();
    assert_eq!((stored.width(), stored.height()), (W, H));
    assert_eq!(stored.orientation(), Orientation::Rotate90);

    let flipped = Decode::new(&jpeg)
        .with_orientation(OrientationHint::ExactTransform(Orientation::FlipH))
        .decode()
        .unwrap();
    assert_eq!((flipped.width(), flipped.height()), (W, H));
    assert_eq!(flipped.orientation(), Orientation::Identity);
    let mirrored = packed(&adapter_decode(
        &jpeg,
        SampleLayout::RGB8,
        OrientationHint::ExactTransform(Orientation::FlipH),
    ));
    assert_eq!(packed(&flipped), mirrored);
}

#[test]
fn encode_carries_the_profile_and_converts_layouts_the_encoder_lacks() {
    let rgb = photo(W, H);
    let profile = p3_profile();

    // RGB8 in Display P3: the encoder's own bytes, profile embedded.
    let format = icc_format(SampleLayout::RGB8, &profile);
    let view = PixelView::new(&rgb, W, H, W as usize * 3, &format).unwrap();
    let jpeg = Encode::new(95.0).encode(view.clone()).unwrap();
    let native = JpegEncoderConfig::new()
        .with_calibrated_quality(95.0)
        .encode(view)
        .unwrap();
    assert_eq!(jpeg, native.data());
    let mut reader = jpeg_decoder::Decoder::new(jpeg.as_slice());
    reader.decode().unwrap();
    assert_eq!(reader.icc_profile().as_deref(), Some(&profile[..]));

    // Non-linear float (sRGB transfer) goes through 16-bit: the same file as
    // the encoder makes from those values widened to 16 bits (v * 257).
    let floats: Vec<f32> = rgb.iter().map(|&v| f32::from(v) / 255.0).collect();
    let srgb_float = PixelFormat::RGBF32_LINEAR
        .with_transfer(Transfer::Srgb)
        .unwrap();
    let bytes: &[u8] = bytemuck::cast_slice(&floats);
    let view = PixelView::new(bytes, W, H, W as usize * 12, &srgb_float).unwrap();
    let from_float = Encode::new(95.0).encode(view).unwrap();
    let wide: Vec<u16> = rgb.iter().map(|&v| u16::from(v) * 257).collect();
    let wide_format = PixelFormat::RGB16_SRGB;
    let wide_view = PixelView::new(
        bytemuck::cast_slice(&wide),
        W,
        H,
        W as usize * 6,
        &wide_format,
    )
    .unwrap();
    let native = JpegEncoderConfig::new()
        .with_calibrated_quality(95.0)
        .encode(wide_view)
        .unwrap();
    assert_eq!(from_float, native.data());

    // Linear 8-bit Display P3 goes through float (v / 255) and keeps its
    // primaries; the carrier is the synthesised P3 profile.
    let linear_p3 = PixelFormat::RGB8_SRGB
        .with_primaries(Primaries::DisplayP3)
        .unwrap()
        .with_transfer(Transfer::Linear)
        .unwrap();
    let view = PixelView::new(&rgb, W, H, W as usize * 3, &linear_p3).unwrap();
    let jpeg = Encode::new(95.0).encode(view).unwrap();
    let float_p3 = PixelFormat::RGBF32_LINEAR
        .with_primaries(Primaries::DisplayP3)
        .unwrap();
    let float_view = PixelView::new(bytes, W, H, W as usize * 12, &float_p3).unwrap();
    let native = JpegEncoderConfig::new()
        .with_calibrated_quality(95.0)
        .encode(float_view)
        .unwrap();
    assert_eq!(jpeg, native.data());
    let mut reader = jpeg_decoder::Decoder::new(jpeg.as_slice());
    reader.decode().unwrap();
    let id = zenpixels::icc::IccIdentification::from_icc(&reader.icc_profile().unwrap()).unwrap();
    assert_eq!(
        (id.primaries(), id.transfer()),
        (Primaries::DisplayP3, Transfer::Srgb)
    );
}

#[test]
fn round_trip_keeps_a_wide_gamut_file_wide() {
    let profile = p3_profile();
    let jpeg = jpeg_of(
        &photo(W, H),
        &icc_format(SampleLayout::RGB8, &profile),
        None,
    );
    let stored = Decode::new(&jpeg)
        .with_color(ColorTarget::Keep)
        .decode()
        .unwrap();
    assert_eq!(stored.format(), &icc_format(SampleLayout::RGB8, &profile));
    // Same profile in and out: no conversion, the decoder's own samples.
    assert_eq!(
        packed(&stored),
        packed(&adapter_decode(
            &jpeg,
            SampleLayout::RGB8,
            OrientationHint::Correct
        ))
    );
    let again = Encode::new(95.0).encode(stored.as_view()).unwrap();
    let mut reader = jpeg_decoder::Decoder::new(again.as_slice());
    reader.decode().unwrap();
    assert_eq!(reader.icc_profile().as_deref(), Some(&profile[..]));
}

#[test]
fn named_and_icc_targets_convert_like_the_colour_maths() {
    let jpeg = jpeg_of(&photo(W, H), &PixelFormat::RGB8_SRGB, None);
    let stored = packed(&adapter_decode(
        &jpeg,
        SampleLayout::RGB8,
        OrientationHint::Correct,
    ));
    let p3 = PixelFormat::RGB8_SRGB
        .with_primaries(Primaries::DisplayP3)
        .unwrap();
    let bt2020 = PixelFormat::RGB8_SRGB
        .with_primaries(Primaries::Bt2020)
        .unwrap();
    for (color, format, primaries) in [
        (ColorTarget::DisplayP3, p3, P3),
        (ColorTarget::Bt2020, bt2020, BT2020),
        (
            ColorTarget::Icc(p3_profile()),
            icc_format(SampleLayout::RGB8, &p3_profile()),
            P3,
        ),
    ] {
        let easy = Decode::new(&jpeg)
            .with_color(color.clone())
            .decode()
            .unwrap();
        assert_eq!(easy.format(), &format, "{color:?}");
        let reference = convert_u8(&stored, BT709, primaries);
        let diff = max_diff(&packed(&easy), &reference);
        assert!(diff <= 1, "{color:?}: max {diff}");
    }
}

#[test]
fn encode_with_color_converts_and_tags_the_file() {
    let rgb = photo(W, H);
    let p3 = icc_format(SampleLayout::RGB8, &p3_profile());
    let view = PixelView::new(&rgb, W, H, W as usize * 3, &p3).unwrap();
    let easy = Encode::new(95.0)
        .with_color(ColorTarget::Srgb)
        .encode(view)
        .unwrap();
    // The same file as encoding the converted samples directly, up to the
    // one-code-value difference between lcms and the colour maths.
    let srgb = convert_u8(&rgb, P3, BT709);
    let srgb_view =
        PixelView::new(&srgb, W, H, W as usize * 3, &zenpixels::formats::RGB8_SRGB).unwrap();
    let reference = Encode::new(95.0).encode(srgb_view).unwrap();
    let mut reader = jpeg_decoder::Decoder::new(easy.as_slice());
    let decoded = reader.decode().unwrap();
    assert_eq!(reader.icc_profile(), None, "sRGB needs no profile");
    let expected = jpeg_decoder::Decoder::new(reference.as_slice())
        .decode()
        .unwrap();
    let diff = max_diff(&decoded, &expected);
    assert!(diff <= 3, "max {diff}");

    let view = PixelView::new(&srgb, W, H, W as usize * 3, &zenpixels::formats::RGB8_SRGB).unwrap();
    let wide = Encode::new(95.0)
        .with_color(ColorTarget::DisplayP3)
        .encode(view)
        .unwrap();
    let mut reader = jpeg_decoder::Decoder::new(wide.as_slice());
    reader.decode().unwrap();
    let id = zenpixels::icc::IccIdentification::from_icc(&reader.icc_profile().unwrap()).unwrap();
    assert_eq!(id.primaries(), Primaries::DisplayP3);
}

#[test]
fn encode_options_reach_the_encoder() {
    let rgb = photo(W, H);
    let view = PixelView::new(&rgb, W, H, W as usize * 3, &zenpixels::formats::RGB8_SRGB).unwrap();

    let default = Encode::new(85.0).encode(view.clone()).unwrap();
    assert_eq!(frame(&default).1, [0x22, 0x11, 0x11], "default 4:2:0");

    let easy = Encode::new(85.0)
        .with_subsampling(ChromaSubsampling::None)
        .with_progressive(false)
        .encode(view.clone())
        .unwrap();
    assert_eq!(frame(&easy), (0xC0, vec![0x11, 0x11, 0x11]));
    let native = JpegEncoderConfig::new()
        .with_calibrated_quality(85.0)
        .with_subsampling(ChromaSubsampling::None)
        .with_progressive(false)
        .encode(view.clone())
        .unwrap();
    assert_eq!(easy, native.data());

    let progressive = Encode::new(85.0)
        .with_progressive(true)
        .encode(view.clone())
        .unwrap();
    assert_eq!(frame(&progressive).0, 0xC2);

    // A native configuration replaces quality and settings.
    let config = EncoderConfig::ycbcr(70.0, ChromaSubsampling::None).progressive(false);
    let easy = Encode::new(20.0)
        .with_config(config.clone())
        .encode(view.clone())
        .unwrap();
    let mut adapter = JpegEncoderConfig::new();
    *adapter.inner_mut() = config;
    assert_eq!(easy, adapter.encode(view).unwrap().data());
    assert_eq!(frame(&easy), (0xC0, vec![0x11, 0x11, 0x11]));
}

#[test]
fn metadata_travels_and_its_colour_fields_do_not() {
    let rgb = photo(W, H);
    let p3 = icc_format(SampleLayout::RGB8, &p3_profile());
    let view = PixelView::new(&rgb, W, H, W as usize * 3, &p3).unwrap();
    let mut exif = zenmeta::exif::Exif::new(zenmeta::exif::TextEncoding::Ascii);
    exif.set_orientation(Orientation::Rotate90);
    let exif = zenmeta::exif::serialize(&exif);
    let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"/>"#.to_vec();
    // A stale sRGB-labelled profile in the metadata must not relabel P3 pixels.
    let meta = Metadata::default()
        .with_exif(exif.clone())
        .with_xmp(xmp.clone())
        .with_orientation(Orientation::Rotate90)
        .with_icc(zenpixels_convert::icc_profiles::DISPLAY_P3_V4[..64].to_vec());

    let jpeg = Encode::new(90.0)
        .with_metadata(meta.clone(), MetadataPolicy::PreserveExact)
        .encode(view.clone())
        .unwrap();
    let mut reader = jpeg_decoder::Decoder::new(jpeg.as_slice());
    reader.decode().unwrap();
    assert_eq!(reader.exif_data(), Some(&exif[..]));
    assert_eq!(reader.icc_profile().as_deref(), Some(&p3_profile()[..]));
    let has_xmp = |jpeg: &[u8]| {
        segments(jpeg)
            .iter()
            .any(|(m, p)| *m == 0xE1 && p.starts_with(b"http://ns.adobe.com/xap/1.0/\0"))
    };
    assert!(has_xmp(&jpeg));

    let stripped = Encode::new(90.0)
        .with_metadata(meta, MetadataPolicy::ColorAndRotation)
        .encode(view)
        .unwrap();
    assert!(!has_xmp(&stripped), "ColorAndRotation drops XMP");
}

#[cfg(feature = "ultrahdr")]
mod ultrahdr {
    use super::*;
    use zencodec::gainmap::GainMapRender;
    use zenjpeg::ultrahdr::GainMapConfig;
    use zenpixels::DiffuseWhite;

    const FULL: GainMapRender = GainMapRender::ReconstructHdr {
        target_headroom: None,
    };

    /// Linear BT.709 RGBA, 1.0 = SDR white: flat patches from shadow to
    /// four times SDR white, with mild noise.
    fn hdr_photo() -> Vec<f32> {
        let mut state = 0x9e37_79b9_u32;
        let mut out = Vec::with_capacity((W * H * 4) as usize);
        for y in 0..H {
            for x in 0..W {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let noise = 1.0 + ((state >> 24) as f32 / 255.0 - 0.5) * 0.05;
                let (level, tint) = match ((x / 16) + (y / 12)) % 4 {
                    0 => (0.05, [1.0, 0.6, 0.4]),
                    1 => (0.6, [0.5, 1.0, 0.6]),
                    2 => (2.0, [0.6, 0.7, 1.0]),
                    _ => (4.0, [1.0, 1.0, 0.9]),
                };
                out.extend(tint.map(|t| t * level * noise));
                out.push(1.0);
            }
        }
        out
    }

    fn hdr_format() -> PixelFormat {
        PixelFormat::RGBAF32_LINEAR.with_diffuse_white(DiffuseWhite::BT2408)
    }

    fn adapter_hdr(jpeg: &[u8]) -> PixelBuf {
        JpegDecoderConfig::new()
            .job()
            .with_gain_map_render(FULL)
            .decoder(
                Cow::Borrowed(jpeg),
                &[zencodec::helpers::codec_spec(SampleLayout::RGBAF32)],
            )
            .unwrap()
            .decode()
            .unwrap()
            .into_buffer()
    }

    fn ultrahdr_file(config: GainMapConfig) -> Vec<u8> {
        let hdr = hdr_photo();
        let format = hdr_format();
        let view =
            PixelView::new(bytemuck::cast_slice(&hdr), W, H, W as usize * 16, &format).unwrap();
        Encode::new(95.0)
            .with_ultrahdr(config)
            .encode(view)
            .unwrap()
    }

    /// Mean |log2| ratio between two RGBA buffers over patch interiors: per
    /// RGB sample, or of relative luminance in `primaries` when `luma` is
    /// set. A single-channel map scales all three channels by one gain, so
    /// it restores luminance but not the hue of highlights whose SDR base
    /// clipped a channel. Within two pixels of a patch edge the decoder
    /// blends the gains of both patches (the map has a quarter of the
    /// resolution), which is the format's trade, so edges are excluded.
    fn mean_log_error(a: &[f32], b: &[f32], luma: Option<[[f64; 2]; 3]>) -> f64 {
        let y = luma.map(|primaries| rgb_to_xyz(primaries, D65)[1]);
        let values = |px: &[f32]| -> Vec<f64> {
            let rgb = [0, 1, 2].map(|c| f64::from(px[c]));
            match y {
                Some(y) => vec![y[0] * rgb[0] + y[1] * rgb[1] + y[2] * rgb[2]],
                None => rgb.to_vec(),
            }
        };
        let interior = |i: usize| {
            let (x, y) = (i as u32 % W, i as u32 / W);
            (4..12).contains(&(x % 16)) && (4..8).contains(&(y % 12))
        };
        let pairs = a.chunks(4).zip(b.chunks(4)).enumerate();
        let interiors = pairs.filter(|(i, _)| interior(*i)).map(|(_, pair)| pair);
        let (sum, n) = interiors.fold((0.0, 0), |(s, n), (p, q)| {
            let (p, q) = (values(p), values(q));
            let e: f64 = p
                .iter()
                .zip(&q)
                .map(|(x, y)| (x.max(1e-3) / y.max(1e-3)).log2().abs())
                .sum();
            (s + e, n + p.len())
        });
        sum / n as f64
    }

    /// Gain-map configurations with what they restore and a limit about
    /// 1.6 times the measured mean error (0.022 and 0.037 stops).
    fn configs() -> [(GainMapConfig, bool, f64); 2] {
        [
            (GainMapConfig::new(), true, 0.04),
            (GainMapConfig::new().with_multi_channel(true), false, 0.06),
        ]
    }

    #[test]
    fn ultrahdr_round_trip_restores_the_hdr_input() {
        for (config, luma, limit) in configs() {
            let jpeg = ultrahdr_file(config);
            // An ordinary JPEG reader sees the SDR base.
            jpeg_decoder::Decoder::new(jpeg.as_slice())
                .decode()
                .unwrap();
            assert!(
                segments(&jpeg)
                    .iter()
                    .any(|(m, p)| *m == 0xE2 && p.starts_with(b"MPF\0")),
                "MPF directory for the gain map"
            );
            let restored: Vec<f32> = bytemuck::pod_collect_to_vec(&packed(&adapter_hdr(&jpeg)));
            let error = mean_log_error(&restored, &hdr_photo(), luma.then_some(BT709));
            assert!(error < limit, "luma {luma}: mean log2 error {error}");
            // The highlights survive: SDR would clip them at 1.0.
            let peak = restored.iter().copied().fold(0.0_f32, f32::max);
            assert!(peak > 3.0, "peak {peak}");
        }
    }

    #[test]
    fn hdr_decode_keeps_or_converts_the_reconstruction() {
        let jpeg = ultrahdr_file(GainMapConfig::new());
        let reference = adapter_hdr(&jpeg);
        let keep = Decode::new(&jpeg)
            .with_gain_map(FULL)
            .with_layout(SampleLayout::RGBAF32)
            .with_color(ColorTarget::Keep)
            .decode()
            .unwrap();
        assert_eq!(packed(&keep), packed(&reference));

        let linear: Vec<f32> = bytemuck::pod_collect_to_vec(&packed(&reference));
        let pq16 = Decode::new(&jpeg)
            .with_gain_map(FULL)
            .with_layout(SampleLayout::RGB16)
            .with_color(ColorTarget::Bt2020)
            .decode()
            .unwrap();
        assert_eq!(pq16.format().transfer(), Some(Transfer::Pq));
        let pq16: Vec<u16> = bytemuck::pod_collect_to_vec(&packed(&pq16));
        let m = rgb_matrix(BT709, BT2020);
        let mut worst = 0_u16;
        for (px, out) in linear.chunks(4).zip(pq16.chunks(3)) {
            let l = apply(&m, [0, 1, 2].map(|c| f64::from(px[c])));
            for c in 0..3 {
                let want = (pq(l[c] * 203.0) * 65535.0).round() as u16;
                worst = worst.max(want.abs_diff(out[c]));
            }
        }
        assert!(worst <= 8, "max {worst} of 65535");

        let refused = Decode::new(&jpeg)
            .with_gain_map(FULL)
            .with_layout(SampleLayout::RGB8)
            .decode();
        assert!(refused.is_err(), "8-bit HDR");
    }

    #[test]
    fn pq_input_needs_ultrahdr_and_round_trips_with_it() {
        let m = rgb_matrix(BT709, BT2020);
        let linear_2020: Vec<[f64; 3]> = hdr_photo()
            .chunks(4)
            .map(|px| apply(&m, [0, 1, 2].map(|c| f64::from(px[c]))))
            .collect();
        let pq16: Vec<u16> = linear_2020
            .iter()
            .flat_map(|l| l.map(|v| (pq(v * 203.0) * 65535.0).round() as u16))
            .collect();
        let format = PixelFormat::RGB16_SRGB
            .with_primaries(Primaries::Bt2020)
            .unwrap()
            .with_transfer(Transfer::Pq)
            .unwrap();
        let view =
            PixelView::new(bytemuck::cast_slice(&pq16), W, H, W as usize * 6, &format).unwrap();
        assert!(Encode::new(95.0).encode(view.clone()).is_err());

        let expected: Vec<f32> = linear_2020
            .iter()
            .flat_map(|l| [l[0] as f32, l[1] as f32, l[2] as f32, 1.0])
            .collect();
        for (config, luma, limit) in configs() {
            let jpeg = Encode::new(95.0)
                .with_ultrahdr(config)
                .encode(view.clone())
                .unwrap();
            // Keep: the base and the reconstruction stay BT.2020.
            let mut reader = jpeg_decoder::Decoder::new(jpeg.as_slice());
            reader.decode().unwrap();
            let id = zenpixels::icc::IccIdentification::from_icc(&reader.icc_profile().unwrap())
                .unwrap();
            assert_eq!(id.primaries(), Primaries::Bt2020);
            let restored = Decode::new(&jpeg)
                .with_gain_map(FULL)
                .with_layout(SampleLayout::RGBAF32)
                .with_color(ColorTarget::Bt2020)
                .decode()
                .unwrap();
            let restored: Vec<f32> = bytemuck::pod_collect_to_vec(&packed(&restored));
            let error = mean_log_error(&restored, &expected, luma.then_some(BT2020));
            assert!(error < limit, "luma {luma}: mean log2 error {error}");
        }
    }
}
