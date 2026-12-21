//! Float and ICC decode paths, each anchored outside its own code.
//!
//! A net for refactoring these paths: each check states a contract the
//! refactor keeps, so a failure is an accident, not an intended difference.
//! Route-to-route bit identity and out-of-range policy are not pinned here.
//!
//! - Known answers: DC-only frames from `jpeg_writer` decode to their block
//!   DC values exactly, so every float route has an f64 reference (BT.601,
//!   IEC 61966-2-1). Values stay inside [0, 1].
//! - Precise targets apply the Laplacian dequantization bias, which pulls
//!   reconstructed AC coefficients towards zero.
//! - ICC correction of a Display P3 source matches, for each target, the
//!   conversion computed from the primaries.
//! - ICC chunk sets: every read route returns the written profile, or none
//!   for a set it must refuse.
//!
//! `scripts/colorspace_mutation_reach.py` (`MUTATION_SET=float-icc`) checks
//! that a wrong result at each float and ICC site fails a test.

#[path = "support/jpeg_writer.rs"]
#[allow(dead_code)]
mod jpeg_writer;

use enough::Unstoppable;
use imgref::ImgRefMut;
use jpeg_writer::{Comp, Segment, Spec, app14, dc_block, jfif};
use zenjpeg::decode::{Decoder, OutputTarget};
use zenjpeg::types::PixelFormat;

const W: u32 = 37;
const H: u32 = 29;
/// f32 against the f64 known answer (the routes differ by ~1e-7 today).
const TOL: f64 = 2e-5;

fn hash(a: usize, b: usize, c: usize) -> u32 {
    let mut x = 0x5EED_F10Au32
        ^ (a as u32).wrapping_mul(0x9E37_79B1)
        ^ (b as u32).wrapping_mul(0x85EB_CA77)
        ^ (c as u32).wrapping_mul(0xC2B2_AE3D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D);
    x ^= x >> 12;
    x ^ (x >> 15)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Gray,
    /// RGB-signalled (Adobe transform 0): samples are R, G, B.
    Rgb,
    /// YCbCr 4:4:4, chroma within 128 +- 20 so RGB stays inside [0, 255].
    YCbCr444,
    /// YCbCr 4:2:0, one colour: upsampling cannot change a constant plane.
    YCbCr420Solid,
}

/// DC value of component `c`'s block at (bx, by).
fn dc(kind: Kind, c: usize, bx: usize, by: usize) -> u8 {
    match kind {
        Kind::Gray | Kind::Rgb => 24 + (hash(c, bx, by) % 208) as u8,
        Kind::YCbCr444 if c == 0 => 48 + (hash(c, bx, by) % 160) as u8,
        Kind::YCbCr444 => 108 + (hash(c, bx, by) % 41) as u8,
        Kind::YCbCr420Solid => [150, 110, 140][c],
    }
}

fn frame(kind: Kind, segments: Vec<Segment>) -> Vec<u8> {
    let (ids, samp): (&[u8], &[(u8, u8)]) = match kind {
        Kind::Gray => (&[1], &[(1, 1)]),
        Kind::Rgb => (b"RGB", &[(1, 1); 3]),
        Kind::YCbCr444 => (&[1, 2, 3], &[(1, 1); 3]),
        Kind::YCbCr420Solid => (&[1, 2, 3], &[(2, 2), (1, 1), (1, 1)]),
    };
    let block = move |c: usize, bx: usize, by: usize| dc_block(dc(kind, c, bx, by));
    let mut segs = vec![Segment::PreFrame(if kind == Kind::Rgb {
        app14(0)
    } else {
        jfif()
    })];
    segs.extend(segments);
    jpeg_writer::write(&Spec {
        width: W,
        height: H,
        comps: ids
            .iter()
            .zip(samp)
            .map(|(&id, &(h, v))| Comp { id, h, v })
            .collect(),
        block: &block,
        restart_interval: 0,
        quant: 8,
        segments: segs,
    })
}

/// sRGB-encoded reference in [0, 1]: one value per pixel for gray, else R, G, B.
fn expected_srgb(kind: Kind) -> Vec<f64> {
    let mut out = Vec::new();
    for y in 0..H as usize {
        for x in 0..W as usize {
            let s = |c: usize| {
                let (bx, by) = match kind {
                    Kind::YCbCr420Solid => (0, 0),
                    _ => (x / 8, y / 8),
                };
                f64::from(dc(kind, c, bx, by))
            };
            match kind {
                Kind::Gray => out.push(s(0) / 255.0),
                Kind::Rgb => out.extend([s(0) / 255.0, s(1) / 255.0, s(2) / 255.0]),
                Kind::YCbCr444 | Kind::YCbCr420Solid => {
                    let (yy, cb, cr) = (s(0), s(1) - 128.0, s(2) - 128.0);
                    out.extend([
                        (yy + 1.402 * cr) / 255.0,
                        (yy - 0.344_136_286 * cb - 0.714_136_286 * cr) / 255.0,
                        (yy + 1.772 * cb) / 255.0,
                    ]);
                }
            }
        }
    }
    out
}

/// IEC 61966-2-1 decoding curve.
fn eotf(v: f64) -> f64 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn linear(srgb: &[f64]) -> Vec<f64> {
    srgb.iter().map(|&v| eotf(v)).collect()
}

/// Inserts an opaque 1.0 alpha after every RGB triple.
fn with_alpha(rgb: &[f64]) -> Vec<f64> {
    rgb.chunks(3)
        .flat_map(|p| [p[0], p[1], p[2], 1.0])
        .collect()
}

/// RGB triples to BT.601 luma (what RGB-family frames report as gray).
fn luma(rgb: &[f64]) -> Vec<f64> {
    rgb.chunks(3)
        .map(|p| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2])
        .collect()
}

#[track_caller]
fn assert_close(label: &str, got: &[f32], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{label}: sample count");
    let (mut worst, mut at) = (0.0f64, 0);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let d = (f64::from(g) - w).abs();
        if d > worst || d.is_nan() {
            (worst, at) = (d, i);
        }
    }
    assert!(
        worst <= tol,
        "{label}: sample {at} is {} but should be {} (|diff| {worst:.3e} > {tol:.0e})",
        got[at],
        want[at]
    );
}

fn one_shot(jpeg: &[u8], target: OutputTarget, fmt: PixelFormat) -> Vec<f32> {
    Decoder::new()
        .with_output(zenjpeg::decoder::Output::Pixels {
            format: Some(fmt),
            target,
        })
        .decode(jpeg, Unstoppable)
        .unwrap_or_else(|e| panic!("{target:?} {fmt:?}: {e}"))
        .into_pixels_f32()
        .expect("f32 pixels")
}

/// Every float route of the native decoder returns the known answer.
#[test]
fn native_float_routes_return_known_answers() {
    for kind in [Kind::Gray, Kind::Rgb, Kind::YCbCr444, Kind::YCbCr420Solid] {
        let jpeg = frame(kind, Vec::new());
        let srgb = expected_srgb(kind);
        let gray = kind == Kind::Gray;
        let (rgb, gray_srgb) = if gray {
            (srgb.iter().flat_map(|&v| [v, v, v]).collect(), srgb.clone())
        } else {
            // Gray output of a colour frame: its Y plane, i.e. BT.601 luma.
            (srgb.clone(), luma(&srgb))
        };
        for target in [
            OutputTarget::SrgbF32,
            OutputTarget::LinearF32,
            OutputTarget::SrgbF32Precise,
            OutputTarget::LinearF32Precise,
        ] {
            // DC-only blocks have no AC to bias: Precise returns the same answer.
            let encode = |v: &[f64]| {
                if target.is_linear() {
                    linear(v)
                } else {
                    v.to_vec()
                }
            };
            for (fmt, want) in [
                (PixelFormat::Rgb, encode(&rgb)),
                (PixelFormat::Gray, encode(&gray_srgb)),
            ] {
                let got = one_shot(&jpeg, target, fmt);
                assert_close(
                    &format!("{kind:?} one-shot {target:?} {fmt:?}"),
                    &got,
                    &want,
                    TOL,
                );
            }
        }

        // Row callbacks: RgbaF32 rows are linear, GrayF32 rows sRGB-encoded.
        for (fmt, want) in [
            (PixelFormat::RgbaF32, with_alpha(&linear(&rgb))),
            (PixelFormat::GrayF32, gray_srgb.clone()),
        ] {
            let mut rows = Vec::new();
            Decoder::new()
                .decode_rows_f32(
                    &jpeg,
                    fmt,
                    |row| {
                        let n = row.width() * if fmt == PixelFormat::GrayF32 { 1 } else { 4 };
                        rows.extend_from_slice(&row.as_slice()[..n]);
                        Ok(())
                    },
                    Unstoppable,
                )
                .unwrap_or_else(|e| panic!("{kind:?} decode_rows_f32 {fmt:?}: {e}"));
            assert_close(
                &format!("{kind:?} decode_rows_f32 {fmt:?}"),
                &rows,
                &want,
                TOL,
            );
        }

        // Scanline reads in odd batches. Linear gray linearizes the gray or Y
        // sample. An RGB frame's linear gray is being redefined (see
        // colorspace_paths, which pins it bit for bit), so it is skipped here.
        for (read, channels, want) in [
            ("rgba_f32", 4, with_alpha(&linear(&rgb))),
            ("gray_f32", 1, gray_srgb.clone()),
            ("gray_linear_f32", 1, linear(&gray_srgb)),
        ] {
            if kind == Kind::Rgb && read == "gray_linear_f32" {
                continue;
            }
            let got = scanline_f32(&jpeg, read, channels);
            assert_close(&format!("{kind:?} scanline {read}"), &got, &want, TOL);
        }
    }
}

fn scanline_f32(jpeg: &[u8], read: &str, channels: usize) -> Vec<f32> {
    use zenjpeg::decoder::Rows;
    let mut r = Decoder::new()
        .with_output(match read {
            "rgba_f32" => Rows::RgbaF32,
            "gray_f32" => Rows::GrayF32,
            _ => Rows::GrayLinearF32,
        })
        .scanline_reader(jpeg)
        .expect("scanline_reader");
    let (w, h) = (r.width() as usize, r.height() as usize);
    let stride = w * channels;
    let mut out = vec![f32::NAN; stride * h];
    let mut row = 0;
    while row < h {
        let n = 5.min(h - row);
        let img = ImgRefMut::new(&mut out[row * stride..(row + n) * stride], stride, n);
        let got = match read {
            "rgba_f32" => r.read_rows_rgba_f32(img),
            "gray_f32" => r.read_rows_gray_f32(img),
            "gray_linear_f32" => r.read_rows_gray_linear_f32(img),
            _ => unreachable!(),
        }
        .unwrap_or_else(|e| panic!("{read}: {e}"));
        assert!(got > 0, "{read} stalled at row {row}");
        row += got;
    }
    out
}

/// Noise over 16 px squares: AC in every block, plus block edges.
fn textured_jpeg(q: f32) -> (Vec<u8>, usize) {
    use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout};
    let (w, h) = (96usize, 160usize);
    let rgb: Vec<u8> = (0..w * h * 3)
        .map(|i| {
            let (x, y) = (i / 3 % w, i / 3 / w);
            (hash(i, 7, 1) >> 25) as u8 + if (x / 16 + y / 16) % 2 == 0 { 0 } else { 100 }
        })
        .collect();
    let jpeg = EncoderConfig::ycbcr(q, ChromaSubsampling::None)
        .encode_bytes(&rgb, w as u32, h as u32, PixelLayout::Rgb8Srgb)
        .expect("encode");
    (jpeg, w)
}

/// Sum of squared horizontal neighbour differences of RGB samples.
fn energy(v: &[f64], w: usize) -> f64 {
    v.chunks(w * 3)
        .flat_map(|row| {
            row.windows(6)
                .step_by(3)
                .map(|p| (0..3).map(|c| (p[c] - p[c + 3]).powi(2)).sum::<f64>())
        })
        .sum()
}

/// Precise targets apply the Laplacian dequantization bias: reconstructed AC
/// moves towards zero, so the image is measurably smoother than the integer
/// decode of the same coefficients (ratio 0.78-0.81 here). Without the bias
/// the f32 IDCT keeps about the integer decode's energy.
#[test]
fn precise_targets_apply_the_dequantization_bias() {
    for q in [30.0, 50.0] {
        let (jpeg, w) = textured_jpeg(q);
        let int: Vec<f64> = Decoder::new()
            .decode(&jpeg, Unstoppable)
            .unwrap()
            .into_pixels_u8()
            .unwrap()
            .iter()
            .map(|&v| f64::from(v) / 255.0)
            .collect();
        for target in [OutputTarget::SrgbF32Precise, OutputTarget::LinearF32Precise] {
            let reference = if target.is_linear() {
                linear(&int)
            } else {
                int.clone()
            };
            let got: Vec<f64> = one_shot(&jpeg, target, PixelFormat::Rgb)
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let ratio = energy(&got, w) / energy(&reference, w);
            assert!(
                ratio < BIASED_ENERGY_RATIO,
                "q{q} {target:?}: energy ratio {ratio:.4}"
            );
        }
    }
}

const BIASED_ENERGY_RATIO: f64 = 0.9;

/// zencodec float routes (one-shot, push, pull) return the known answer.
///
/// Preferences are hints: a route may answer another F32 linear layout
/// (today one-shot answers RGB for a gray preference, push RGBA for RGB), so
/// the check reads whatever layout came back.
#[cfg(feature = "zencodec")]
mod zencodec_routes {
    use super::*;
    use std::borrow::Cow;
    use std::num::NonZeroU32;
    use zencodec::decode::{
        Decode, DecodeJob, DecodeRowSink, DecoderConfig, SinkError, StreamingDecode,
    };
    use zenjpeg::JpegDecoderConfig;
    use zenpixels::{PixelFormat as Px, PixelViewMut, SampleType, Transfer};

    struct Sink {
        out: Vec<u8>,
        stride: usize,
        spec: Option<Px>,
    }

    impl DecodeRowSink for Sink {
        fn begin(&mut self, width: u32, height: u32, spec: Px) -> Result<(), SinkError> {
            self.stride = width as usize * spec.layout().bytes_per_pixel();
            self.out.resize(self.stride * height as usize, 0xa5);
            self.spec = Some(spec);
            Ok(())
        }
        fn max_buffer_rows(&self) -> NonZeroU32 {
            NonZeroU32::new(3).unwrap()
        }
        fn provide_next_buffer(
            &mut self,
            strip: zencodec::decode::RowStrip,
            spec: &Px,
        ) -> Result<PixelViewMut<'_>, SinkError> {
            let start = self.stride * strip.y as usize;
            let end = start + self.stride * strip.height as usize;
            Ok(PixelViewMut::new(
                &mut self.out[start..end],
                strip.width,
                strip.height,
                self.stride,
                spec.clone(),
            )?)
        }
    }

    /// Samples as `want_channels` (1 = gray, 3 = RGB, 4 = RGBA) from whatever
    /// F32 linear layout the route answered.
    fn reshape(route: &str, fmt: &Px, bytes: &[u8], want_channels: usize) -> Vec<f32> {
        assert_eq!(fmt.sample(), SampleType::F32, "{route}: {fmt:?}");
        assert_eq!(fmt.transfer(), Some(Transfer::Linear), "{route}: {fmt:?}");
        let got: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_ne_bytes(*b))
            .collect();
        let channels = fmt.channels();
        let px = got.chunks_exact(channels);
        match (channels, want_channels) {
            (a, b) if a == b => got,
            (3 | 4, 1) => px
                .map(|p| {
                    assert!(p[0] == p[1] && p[1] == p[2], "{route}: gray as RGB {p:?}");
                    p[0]
                })
                .collect(),
            (4, 3) => px
                .flat_map(|p| {
                    assert_eq!(p[3], 1.0, "{route}: alpha");
                    [p[0], p[1], p[2]]
                })
                .collect(),
            (3, 4) => px.flat_map(|p| [p[0], p[1], p[2], 1.0]).collect(),
            (a, b) => panic!("{route}: answered {a} channels for {b}"),
        }
    }

    #[test]
    fn zencodec_float_routes_return_known_answers() {
        let config = JpegDecoderConfig::new();
        for kind in [Kind::Gray, Kind::Rgb, Kind::YCbCr444, Kind::YCbCr420Solid] {
            let jpeg = frame(kind, Vec::new());
            let lin = linear(&expected_srgb(kind));
            let requests = if kind == Kind::Gray {
                vec![(Px::GRAYF32_LINEAR, 1, lin.clone())]
            } else {
                vec![
                    (Px::RGBF32_LINEAR, 3, lin.clone()),
                    (Px::RGBAF32_LINEAR, 4, with_alpha(&lin)),
                ]
            };
            for (fmt, channels, want) in requests {
                let pref = std::slice::from_ref(&fmt);
                let label = |route: &str| format!("{kind:?} {route} {:?}", fmt.order());

                let one = config
                    .clone()
                    .job()
                    .decoder(Cow::Borrowed(&jpeg), pref)
                    .unwrap()
                    .decode()
                    .unwrap();
                let bytes: Vec<u8> = (0..one.height())
                    .flat_map(|y| one.pixels().row(y).to_vec())
                    .collect();
                let got = reshape(&label("one-shot"), one.pixels().format(), &bytes, channels);
                assert_close(&label("one-shot"), &got, &want, TOL);

                let mut sink = Sink {
                    out: Vec::new(),
                    stride: 0,
                    spec: None,
                };
                config
                    .clone()
                    .job()
                    .push_decoder(Cow::Borrowed(&jpeg), &mut sink, pref)
                    .unwrap();
                let got = reshape(
                    &label("push"),
                    sink.spec.as_ref().unwrap(),
                    &sink.out,
                    channels,
                );
                assert_close(&label("push"), &got, &want, TOL);

                let mut reader = config
                    .clone()
                    .job()
                    .streaming_decoder(Cow::Borrowed(&jpeg), pref)
                    .unwrap();
                let (mut bytes, mut answered) = (Vec::new(), None);
                while let Some((_, batch)) = reader.next_batch().unwrap() {
                    answered.get_or_insert_with(|| batch.format().clone());
                    assert_eq!(Some(batch.format()), answered.as_ref(), "{}", label("pull"));
                    (0..batch.height()).for_each(|r| bytes.extend_from_slice(batch.row(r)));
                }
                let got = reshape(&label("pull"), &answered.unwrap(), &bytes, channels);
                assert_close(&label("pull"), &got, &want, TOL);
            }
        }
    }
}

/// One APP2 ICC_PROFILE chunk.
fn icc_chunk(sequence: u8, count: u8, data: &[u8]) -> Segment {
    let len = 2 + 12 + 2 + data.len();
    let mut seg = vec![0xFF, 0xE2, (len >> 8) as u8, len as u8];
    seg.extend_from_slice(b"ICC_PROFILE\0");
    seg.extend_from_slice(&[sequence, count]);
    seg.extend_from_slice(data);
    Segment::PreFrame(seg)
}

/// ICC chunk sets: every read route returns the profile assembled in sequence
/// order, or no profile for a set a reader must refuse.
#[test]
fn icc_chunk_sets_agree_with_the_written_profile() {
    // Size header and `acsp` signature; the body avoids ASCII.
    let mut profile: Vec<u8> = (0..300).map(|i| 0x80 | (hash(i, 3, 9) as u8)).collect();
    profile[..4].copy_from_slice(&300u32.to_be_bytes());
    profile[36..40].copy_from_slice(b"acsp");
    let (a, b, c) = (&profile[..100], &profile[100..210], &profile[210..]);
    let cases: [(&str, Vec<Segment>, bool); 8] = [
        (
            "in order",
            vec![icc_chunk(1, 3, a), icc_chunk(2, 3, b), icc_chunk(3, 3, c)],
            true,
        ),
        (
            "reversed",
            vec![icc_chunk(3, 3, c), icc_chunk(2, 3, b), icc_chunk(1, 3, a)],
            true,
        ),
        (
            "interleaved",
            vec![icc_chunk(2, 3, b), icc_chunk(1, 3, a), icc_chunk(3, 3, c)],
            true,
        ),
        ("legacy 0 of 1", vec![icc_chunk(0, 1, &profile)], true),
        (
            "duplicate",
            vec![
                icc_chunk(1, 3, a),
                icc_chunk(2, 3, b),
                icc_chunk(2, 3, b),
                icc_chunk(3, 3, c),
            ],
            false,
        ),
        (
            "missing",
            vec![icc_chunk(1, 3, a), icc_chunk(3, 3, c)],
            false,
        ),
        (
            "count mismatch",
            vec![icc_chunk(1, 3, a), icc_chunk(2, 2, b), icc_chunk(3, 3, c)],
            false,
        ),
        (
            "out of range",
            vec![icc_chunk(1, 2, a), icc_chunk(3, 2, b)],
            false,
        ),
    ];
    for (name, segments, valid) in cases {
        let jpeg = frame(Kind::YCbCr444, segments);
        let want = valid.then_some(profile.as_slice());
        let extracted = zenjpeg::decoder::extract_icc_profile(&jpeg);
        assert_eq!(extracted.as_deref(), want, "{name}: extract_icc_profile");
        let info = Decoder::new()
            .read_info(&jpeg)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(info.icc_profile(), want, "{name}: read_info");
        let decoded = Decoder::new()
            .decode(&jpeg, Unstoppable)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            decoded.extras().and_then(|e| e.icc_profile()),
            want,
            "{name}: decode extras"
        );
    }
}
