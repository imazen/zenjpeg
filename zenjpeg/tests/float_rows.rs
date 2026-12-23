//! f32 output must be independent of the delivery schedule: scanline rows
//! equal collected decoding bit for bit, for every f32 target and read.
use enough::Unstoppable;
use imgref::ImgRefMut;
use zenjpeg::decode::{ChromaUpsampling, CropRegion, Decoder, OutputTarget, PixelFormat};
use zenjpeg::encoder::{ChromaSubsampling as Sub, EncoderConfig, PixelLayout};
use zenjpeg::lossless::LosslessTransform as Transform;

fn fixture(w: u32, h: u32, sub: Sub, progressive: bool, gray: bool, flat: bool) -> Vec<u8> {
    let mut state = 0x12345678u32;
    let mut pixels = Vec::new();
    for y in 0..h {
        for x in 0..w {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let l = 48 + (state % 128) as u8;
            let shift = ((x / 16 + y / 16) % 3) as u8 * 20;
            if gray {
                pixels.push(l);
            } else if flat {
                pixels.extend_from_slice(&[l + shift, l, l + 40 - shift]);
            } else {
                pixels.extend_from_slice(&state.to_le_bytes()[..3]);
            }
        }
    }
    let mut encoder = EncoderConfig::ycbcr(87.0, sub)
        .progressive(progressive)
        .restart_mcu_rows(2)
        .encode_from_bytes(
            w,
            h,
            if gray {
                PixelLayout::Gray8Srgb
            } else {
                PixelLayout::Rgb8Srgb
            },
        )
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    encoder.finish().unwrap()
}

/// The collected target with `target`'s reconstruction and the given transfer.
fn with_transfer(target: OutputTarget, linear: bool) -> OutputTarget {
    match (target.is_precise(), linear) {
        (false, false) => OutputTarget::SrgbF32,
        (false, true) => OutputTarget::LinearF32,
        (true, false) => OutputTarget::SrgbF32Precise,
        (true, true) => OutputTarget::LinearF32Precise,
    }
}

/// Gray frames read gray; colour frames read linear RGBA and gray (Y or luma).
fn reads(gray_frame: bool) -> &'static [bool] {
    if gray_frame { &[true] } else { &[false, true] }
}

/// `gray` reads gray (both transfers) from any frame; otherwise linear RGBA.
fn check(jpeg: &[u8], gray: bool, transform: Transform, crop: bool, ups: ChromaUpsampling) {
    for target in [
        OutputTarget::SrgbF32,
        OutputTarget::LinearF32,
        OutputTarget::SrgbF32Precise,
        OutputTarget::LinearF32Precise,
    ] {
        let reads: &[Option<bool>] = if gray {
            &[Some(false), Some(true)]
        } else {
            &[None]
        };
        for &read in reads {
            check_target(jpeg, read, transform, crop, ups, target);
        }
    }
}

/// `gray`: `Some(linear)` reads gray in that transfer, `None` linear RGBA.
fn check_target(
    jpeg: &[u8],
    gray: Option<bool>,
    transform: Transform,
    crop: bool,
    ups: ChromaUpsampling,
    target: OutputTarget,
) {
    let mut decoder = Decoder::new()
        .with_output(zenjpeg::decoder::Output::Pixels {
            format: Some(if gray.is_some() {
                PixelFormat::Gray
            } else {
                PixelFormat::Rgb
            }),
            target,
        })
        .transform(transform)
        .chroma_upsampling(ups);
    if crop {
        decoder = decoder.crop(CropRegion::pixels(3, 5, 43, 47));
    }
    let full = decoder
        .clone()
        .with_output(zenjpeg::decoder::Output::Pixels {
            format: Some(if gray.is_some() {
                PixelFormat::Gray
            } else {
                PixelFormat::Rgb
            }),
            target: with_transfer(target, gray.unwrap_or(true)),
        })
        .decode(jpeg, Unstoppable)
        .unwrap();
    let (w, h) = (full.width() as usize, full.height() as usize);
    let expected = full.pixels_f32().unwrap();
    let channels = if gray.is_some() { 1 } else { 4 };
    let stride = w * channels + 5;
    let mut rows = vec![f32::NAN; stride * 19];
    use zenjpeg::decoder::{Dequantization, Output, Reconstruction, Rows};
    let format = match gray {
        Some(true) => Rows::GrayLinearF32,
        Some(false) => Rows::GrayF32,
        None => Rows::RgbaF32,
    };
    let mut reader = decoder
        .clone()
        .with_output(Output::Source {
            format,
            via: Reconstruction::Float(if target.is_precise() {
                Dequantization::Laplacian
            } else {
                Dequantization::Midpoint
            }),
        })
        .scanline_reader(jpeg)
        .unwrap();
    assert_eq!((reader.width() as usize, reader.height() as usize), (w, h));
    let mut y = 0;
    for batch in [1, 7, 3, 19, 2].into_iter().cycle() {
        rows.fill(f32::NAN);
        let view = ImgRefMut::new_stride(&mut rows, w * channels, batch, stride);
        let n = match gray {
            Some(true) => reader.read_rows_gray_linear_f32(view),
            Some(false) => reader.read_rows_gray_f32(view),
            None => reader.read_rows_rgba_f32(view),
        }
        .unwrap();
        if n == 0 {
            break;
        }
        for (i, row) in rows.chunks_exact(stride).take(n).enumerate() {
            for x in 0..w {
                let count = if gray.is_some() { 1 } else { 3 };
                for c in 0..count {
                    assert_eq!(
                        row[x * channels + c].to_bits(),
                        expected[((y + i) * w + x) * count + c].to_bits(),
                        "{target:?} gray {gray:?} {transform:?} {ups:?} {w}x{h} at ({x},{}) channel {c}",
                        y + i
                    );
                }
                if gray.is_none() {
                    assert_eq!(row[x * 4 + 3], 1.0);
                }
            }
            assert!(row[w * channels..].iter().all(|v| v.is_nan()));
        }
        y += n;
        assert_eq!(reader.current_row(), y);
    }
    assert_eq!(y, h);
    assert!(reader.is_finished());
}

#[test]
fn linear_samples_match_across_mcu_boundaries() {
    for progressive in [false, true] {
        for (sub, gray) in [
            (Sub::None, true),
            (Sub::None, false),
            (Sub::HalfHorizontal, false),
            (Sub::HalfVertical, false),
            (Sub::Quarter, false),
        ] {
            for flat in [true, false] {
                for (w, h) in [(1, 1), (32, 16), (97, 65), (130, 131)] {
                    let data = fixture(w, h, sub, progressive, gray, flat);
                    for ups in [
                        ChromaUpsampling::Triangle,
                        ChromaUpsampling::NearestNeighbor,
                    ] {
                        // Colour frames also read gray (Y).
                        for &read_gray in reads(gray) {
                            check(&data, read_gray, Transform::None, false, ups);
                            if w > 64 {
                                check(&data, read_gray, Transform::None, true, ups);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn float_orientation_is_after_reconstruction() {
    for progressive in [false, true] {
        for (sub, gray) in [
            (Sub::None, true),
            (Sub::None, false),
            (Sub::HalfHorizontal, false),
            (Sub::HalfVertical, false),
            (Sub::Quarter, false),
        ] {
            for flat in [true, false] {
                let data = fixture(97, 65, sub, progressive, gray, flat);
                for t in [
                    Transform::FlipHorizontal,
                    Transform::FlipVertical,
                    Transform::Rotate180,
                    Transform::Rotate90,
                    Transform::Rotate270,
                    Transform::Transpose,
                    Transform::Transverse,
                ] {
                    for crop in [false, true] {
                        for &read_gray in reads(gray) {
                            check(&data, read_gray, t, crop, ChromaUpsampling::Triangle);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(feature = "zencodec")]
#[test]
fn adapters_match_every_float_sample() {
    use std::borrow::Cow;
    use zencodec::{OrientationHint, decode::*};
    use zenjpeg::JpegDecoderConfig;
    use zenpixels::PixelFormat as P;
    for progressive in [false, true] {
        for format in [P::GRAYF32_LINEAR, P::RGBF32_LINEAR, P::RGBAF32_LINEAR] {
            let expected = if format == P::RGBAF32_LINEAR {
                format
                    .clone()
                    .with_alpha(zenpixels::AlphaMode::Opaque)
                    .unwrap()
            } else {
                format.clone()
            };
            for flat in [false, true] {
                let mut data = fixture(
                    97,
                    65,
                    Sub::Quarter,
                    progressive,
                    format == P::GRAYF32_LINEAR,
                    flat,
                );
                let mut exif = zenmeta::exif::Exif::new(zenmeta::exif::TextEncoding::Ascii);
                exif.set_orientation(zencodec::Orientation::Rotate90);
                let tiff = exif.to_bytes();
                let mut marker = vec![255, 225];
                marker.extend(((tiff.len() + 8) as u16).to_be_bytes());
                marker.extend(b"Exif\0\0");
                marker.extend(tiff);
                data.splice(2..2, marker);
                for hint in [OrientationHint::Preserve, OrientationHint::Correct] {
                    let job = || JpegDecoderConfig::new().job().with_orientation(hint);
                    let full = job()
                        .decoder(Cow::Borrowed(&data), core::slice::from_ref(&format))
                        .unwrap()
                        .decode()
                        .unwrap();
                    let pixels = full.pixels();
                    assert_eq!(pixels.format(), &expected);
                    if format == P::RGBAF32_LINEAR {
                        for y in 0..pixels.height() {
                            for pixel in pixels.row(y).as_chunks::<16>().0 {
                                assert_eq!(pixel[12..], 1.0f32.to_ne_bytes());
                            }
                        }
                    }
                    let mut pull = job()
                        .streaming_decoder(Cow::Owned(data.clone()), core::slice::from_ref(&format))
                        .unwrap();
                    let mut count = 0;
                    while let Some((y, rows)) = pull.next_batch().unwrap() {
                        assert_eq!(rows.format(), &expected);
                        assert_eq!(y, count);
                        for i in 0..rows.height() {
                            assert_eq!(rows.row(i), pixels.row(y + i));
                        }
                        count += rows.height();
                    }
                    assert_eq!(count, pixels.height());
                    let mut sink = zencodec_io::CollectSink::new();
                    job()
                        .push_decoder(
                            Cow::Borrowed(&data),
                            &mut sink,
                            core::slice::from_ref(&format),
                        )
                        .unwrap();
                    let pushed = sink.as_pixel_view().unwrap();
                    assert_eq!(pushed.height(), pixels.height());
                    assert_eq!(pushed.format(), &expected);
                    for y in 0..pixels.height() {
                        assert_eq!(pushed.row(y), pixels.row(y));
                    }
                }
            }
        }
    }
}

#[allow(dead_code)]
#[path = "support/jpeg_writer.rs"]
mod jpeg_writer;

/// An RGB-signalled frame (APP14 transform 0, component ids "RGB").
fn rgb_frame() -> Vec<u8> {
    use jpeg_writer::{Comp, Segment, Spec, app14, dc_block};
    jpeg_writer::write(&Spec {
        width: 97,
        height: 65,
        comps: b"RGB".iter().map(|&id| Comp { id, h: 1, v: 1 }).collect(),
        block: &|c, x, y| {
            let mut block = dc_block(32 + (c * 68 + x + y) as u8);
            block[2] = -5;
            block
        },
        restart_interval: 7,
        quant: 8,
        segments: vec![Segment::PreFrame(app14(0))],
    })
}

/// Both frames contain the same 13 x 6 blocks per channel. Grouping two
/// block rows per MCU keeps the control below the fourth MCU row, when
/// Precise first applies its adaptive bias.
#[test]
fn ordinary_float_samples_are_independent_of_bias_windows() {
    use jpeg_writer::{Comp, Segment, Spec, app14};
    let frame = |v| {
        jpeg_writer::write(&Spec {
            width: 97,
            height: 47,
            comps: b"RGB".iter().map(|&id| Comp { id, h: 1, v }).collect(),
            block: &|c, x, y| {
                let mut b = [0; 64];
                b[0] = ((c + x + y) % 111) as i16 - 50;
                b[1] = ((c * 13 + x * 17 + y * 9) % 11) as i16 - 5;
                b[4] = ((c + x * 3 + y) % 7) as i16 - 3;
                b
            },
            restart_interval: 0,
            quant: 8,
            segments: vec![Segment::PreFrame(app14(0))],
        })
    };
    let (single, double) = (frame(1), frame(2));
    for (plain, precise) in [
        (OutputTarget::SrgbF32, OutputTarget::SrgbF32Precise),
        (OutputTarget::LinearF32, OutputTarget::LinearF32Precise),
    ] {
        let decode = |jpeg: &[u8], target| {
            Decoder::new()
                .with_output(zenjpeg::decoder::Output::Pixels {
                    format: None,
                    target,
                })
                .decode(jpeg, Unstoppable)
                .unwrap()
                .into_pixels_f32()
                .unwrap()
        };
        let control = decode(&double, precise);
        for jpeg in [&single, &double] {
            let actual = decode(jpeg, plain);
            for (i, (a, b)) in actual.iter().zip(&control).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{plain:?} sample {i}");
            }
        }
        let biased = decode(&single, precise);
        let first = biased
            .iter()
            .zip(&control)
            .position(|(a, b)| a.to_bits() != b.to_bits())
            .unwrap();
        assert_eq!(first / (97 * 3), 24);
    }
}

#[test]
fn rgb_components_keep_their_identity_and_read_mode() {
    let data = rgb_frame();
    for transform in [Transform::None, Transform::Rotate90] {
        check(&data, false, transform, true, ChromaUpsampling::Triangle);
        // Gray of an RGB frame is the BT.601 luma of R, G, B in both transfers.
        check(&data, true, transform, true, ChromaUpsampling::Triangle);
        let cfg =
            Decoder::new()
                .transform(transform)
                .with_output(zenjpeg::decoder::Output::Pixels {
                    format: None,
                    target: OutputTarget::LinearF32,
                });
        let mut reader = cfg
            .clone()
            .with_output(zenjpeg::decoder::Output::Source {
                format: zenjpeg::decoder::Rows::RgbaF32,
                via: zenjpeg::decoder::Reconstruction::Float(
                    zenjpeg::decoder::Dequantization::Midpoint,
                ),
            })
            .scanline_reader(&data)
            .unwrap();
        let w = reader.width() as usize;
        let mut pixels = vec![0.; w * 4];
        reader
            .read_rows_rgba_f32(ImgRefMut::new(&mut pixels, w * 4, 1))
            .unwrap();
        let mut bytes = vec![0; w * 3];
        assert!(
            reader
                .read_rows_rgb8(ImgRefMut::new(&mut bytes, w * 3, 1))
                .is_err()
        );
        let mut integer = cfg
            .clone()
            .with_output(zenjpeg::decoder::Rows::Rgb8)
            .scanline_reader(&data)
            .unwrap();
        assert_eq!(
            integer
                .read_rows_rgb8(ImgRefMut::new(&mut bytes, w * 3, 1))
                .unwrap(),
            1
        );
        if transform == Transform::None {
            assert!(
                integer
                    .read_rows_rgba_f32(ImgRefMut::new(&mut pixels, w * 4, 1))
                    .is_err()
            );
        }
        let full = cfg
            .with_output(zenjpeg::decoder::Output::Pixels {
                format: None,
                target: OutputTarget::Srgb8,
            })
            .decode(&data, Unstoppable)
            .unwrap();
        assert_eq!(bytes, &full.pixels_u8().unwrap()[..w * 3]);
    }
}

#[test]
fn float_reader_preserves_alternate_modes() {
    use zenjpeg::decode::DeblockMode;
    let data = fixture(97, 65, Sub::Quarter, false, false, true);
    let linear = Decoder::new().with_output(zenjpeg::decoder::Output::Pixels {
        format: None,
        target: OutputTarget::LinearF32,
    });
    let filtered = linear.clone().deblock(DeblockMode::Boundary4Tap);
    // Check both reconstruction choices under the same filter and rotation.
    // Integer reconstruction must use the exact byte transfer table.
    for mode in [DeblockMode::Boundary4Tap, DeblockMode::Knusperli] {
        let cfg = Decoder::new().deblock(mode).transform(Transform::Rotate90);
        let bytes = cfg.decode(&data, Unstoppable).unwrap();
        let (w, h) = (bytes.width() as usize, bytes.height() as usize);
        let mut rows = vec![f32::NAN; w * 4 * h];
        let float = cfg.clone().with_output(zenjpeg::decoder::Output::Source {
            format: zenjpeg::decoder::Rows::RgbaF32,
            via: zenjpeg::decoder::Reconstruction::Float(
                zenjpeg::decoder::Dequantization::Midpoint,
            ),
        });
        let mut reader = float.scanline_reader(&data).unwrap();
        assert_eq!(
            reader
                .read_rows_rgba_f32(ImgRefMut::new(&mut rows, w * 4, h))
                .unwrap(),
            h
        );
        assert_eq!(
            rows,
            float
                .decode(&data, Unstoppable)
                .unwrap()
                .pixels_f32()
                .unwrap()
        );
        rows.fill(f32::NAN);
        let mut reader = cfg
            .with_output(zenjpeg::decoder::Rows::RgbaF32)
            .scanline_reader(&data)
            .unwrap();
        let mut y = 0;
        while y < h {
            let view = ImgRefMut::new(&mut rows[y * w * 4..], w * 4, h - y);
            y += reader.read_rows_rgba_f32(view).unwrap();
        }
        for (i, (p, b)) in rows
            .as_chunks::<4>()
            .0
            .iter()
            .zip(bytes.pixels_u8().unwrap().as_chunks::<3>().0)
            .enumerate()
        {
            let want = b.map(|v| linear_srgb::default::srgb_u8_to_linear(v).to_bits());
            assert_eq!(
                [p[0], p[1], p[2]].map(f32::to_bits),
                want,
                "{mode:?} pixel {i}"
            );
        }
    }
    for cfg in [Decoder::new(), filtered] {
        let mut reader = cfg
            .clone()
            .with_output(zenjpeg::decoder::Output::Source {
                format: zenjpeg::decoder::Rows::RgbaF32,
                via: zenjpeg::decoder::Reconstruction::Float(
                    zenjpeg::decoder::Dequantization::Midpoint,
                ),
            })
            .scanline_reader(&data)
            .unwrap();
        let mut rgba = [f32::NAN; 97 * 4];
        assert_eq!(
            reader
                .read_rows_rgba_f32(ImgRefMut::new(&mut rgba, 97 * 4, 1))
                .unwrap(),
            1
        );
        assert!(rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 1.0));
    }
    let mut gray = [f32::NAN; 97];
    let mut reader = linear
        .clone()
        .with_output(zenjpeg::decoder::Output::Source {
            format: zenjpeg::decoder::Rows::GrayLinearF32,
            via: zenjpeg::decoder::Reconstruction::Float(
                zenjpeg::decoder::Dequantization::Midpoint,
            ),
        })
        .scanline_reader(&data)
        .unwrap();
    assert_eq!(
        reader
            .read_rows_gray_linear_f32(ImgRefMut::new(&mut gray, 97, 1))
            .unwrap(),
        1
    );
    assert!(gray.iter().all(|v| v.is_finite()));
    // Reconstructed rows hold one form (linear RGB, gray, linear gray), so a
    // reader keeps its first float read; another read refuses mid-image.
    let read = |r: &mut zenjpeg::decode::ScanlineReader<'_>, kind: usize| {
        let mut buf = [0.0f32; 97 * 4];
        match kind {
            0 => r.read_rows_rgba_f32(ImgRefMut::new(&mut buf, 97 * 4, 1)),
            1 => r.read_rows_gray_f32(ImgRefMut::new(&mut buf[..97], 97, 1)),
            _ => r.read_rows_gray_linear_f32(ImgRefMut::new(&mut buf[..97], 97, 1)),
        }
    };
    for (first, second) in [(0, 1), (1, 2), (2, 0)] {
        use zenjpeg::decoder::{Dequantization, Output, Reconstruction, Rows};
        let mut reader = linear
            .clone()
            .with_output(Output::Source {
                format: [Rows::RgbaF32, Rows::GrayF32, Rows::GrayLinearF32][first],
                via: Reconstruction::Float(Dequantization::Midpoint),
            })
            .scanline_reader(&data)
            .unwrap();
        assert_eq!(read(&mut reader, first).unwrap(), 1);
        let err = read(&mut reader, second).unwrap_err();
        assert!(
            matches!(err.kind(), zenjpeg::decoder::ErrorKind::InvalidState { .. }),
            "{err}"
        );
        assert_eq!(read(&mut reader, first).unwrap(), 1);
    }
    let gray = fixture(97, 65, Sub::None, true, true, true);
    assert_eq!(Decoder::new().scanline_reader(&gray).unwrap().width(), 97);
}

#[test]
fn alternate_precision_and_component_models_keep_their_routes() {
    let deep = include_bytes!("../fuzz/seeds/native/11-p12-c3-sof30-mode0-s1.jpg");
    let cmyk = include_bytes!("../fuzz/seeds/native/15-p8-c4-sof30-mode0-s1.jpg");
    let lossless = include_bytes!("../fuzz/seeds/native/46-p8-c1-sof31-mode0-s1.jpg");
    let linear = Decoder::new().with_output(zenjpeg::decoder::Output::Pixels {
        format: None,
        target: OutputTarget::LinearF32,
    });
    let mut reader = linear
        .clone()
        .with_output(zenjpeg::decoder::Output::Source {
            format: zenjpeg::decoder::Rows::RgbaF32,
            via: zenjpeg::decoder::Reconstruction::Float(
                zenjpeg::decoder::Dequantization::Midpoint,
            ),
        })
        .scanline_reader(deep)
        .unwrap();
    let w = reader.width() as usize * 4;
    let mut row = vec![0.; w];
    assert_eq!(
        reader
            .read_rows_rgba_f32(ImgRefMut::new(&mut row, w, 1))
            .unwrap(),
        1
    );
    assert!(row.as_chunks::<4>().0.iter().all(|p| p[3] == 1.0));
    for data in [deep.as_slice(), cmyk.as_slice(), lossless.as_slice()] {
        let cfg = linear.clone().transform(Transform::Rotate90);
        let borrowed = cfg.scanline_reader(data).unwrap();
        let owned = cfg
            .scanline_reader_cow(std::borrow::Cow::Owned(data.to_vec()))
            .unwrap();
        let info = linear.read_info(data).unwrap();
        assert_eq!(
            (borrowed.width(), borrowed.height()),
            (info.dimensions().height, info.dimensions().width)
        );
        assert_eq!(
            (owned.width(), owned.height()),
            (borrowed.width(), borrowed.height())
        );
    }
}

#[test]
fn float_bias_excludes_xyb_and_knusperli_still_reconstructs_bytes() {
    use zenjpeg::decode::DeblockMode;
    use zenjpeg::encoder::XybSubsampling;
    let pixels: Vec<u8> = (0..65 * 47 * 3usize)
        .map(|i| (i.wrapping_mul(9173) ^ (i >> 3)) as u8)
        .collect();
    let data = EncoderConfig::xyb(82, XybSubsampling::BQuarter)
        .encode_bytes(&pixels, 65, 47, PixelLayout::Rgb8Srgb)
        .unwrap();
    let decode = |target| {
        Decoder::new()
            .with_output(zenjpeg::decoder::Output::Pixels {
                format: None,
                target,
            })
            .decode(&data, Unstoppable)
            .unwrap()
            .into_pixels_f32()
            .unwrap()
    };
    assert_eq!(
        decode(OutputTarget::LinearF32)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        decode(OutputTarget::LinearF32Precise)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );

    let data = fixture(97, 65, Sub::Quarter, false, false, true);
    let decoder = Decoder::new().deblock(DeblockMode::Knusperli);
    let bytes = decoder.decode(&data, Unstoppable).unwrap();
    let floats = decoder
        .with_output(zenjpeg::decoder::Output::Pixels {
            format: None,
            target: OutputTarget::SrgbF32,
        })
        .decode(&data, Unstoppable)
        .unwrap();
    for (&b, &v) in bytes
        .pixels_u8()
        .unwrap()
        .iter()
        .zip(floats.pixels_f32().unwrap())
    {
        assert_eq!(b, (v * 255. + 0.5).clamp(0., 255.) as u8);
    }
}

#[test]
fn gray_float_callbacks_respect_transfer_and_native_precision() {
    // Gray, YCbCr (Y) and RGB (BT.601 luma) frames read as gray.
    let image = fixture(97, 65, Sub::None, false, true, false);
    let ycbcr = fixture(97, 65, Sub::Quarter, true, false, false);
    let rgb = rgb_frame();
    let inputs = [
        include_bytes!("../fuzz/seeds/native/30-p2-c1-sof31-mode0-s1.jpg").as_slice(),
        include_bytes!("../fuzz/seeds/native/46-p8-c1-sof31-mode0-s1.jpg").as_slice(),
        include_bytes!("../fuzz/seeds/native/01-p12-c1-sof30-mode0-s1.jpg").as_slice(),
        image.as_slice(),
        ycbcr.as_slice(),
        rgb.as_slice(),
    ];
    for (target, cases) in [
        (OutputTarget::SrgbF32, &inputs[..]),
        (OutputTarget::LinearF32, &inputs[..]),
        (OutputTarget::SrgbF32Precise, &inputs[3..]),
        (OutputTarget::LinearF32Precise, &inputs[3..]),
    ] {
        for data in cases {
            let cfg = Decoder::new().with_output(zenjpeg::decoder::Output::Pixels {
                format: Some(PixelFormat::Gray),
                target,
            });
            let full = cfg.decode(data, Unstoppable).unwrap();
            let mut samples = Vec::new();
            cfg.decode_rows_f32(
                data,
                PixelFormat::GrayF32,
                |r| {
                    samples.extend(r.as_slice().iter().map(|v| v.to_bits()));
                    Ok(())
                },
                Unstoppable,
            )
            .unwrap();
            assert_eq!(samples.len(), full.pixels_f32().unwrap().len());
            for (i, (&bits, &v)) in samples.iter().zip(full.pixels_f32().unwrap()).enumerate() {
                assert_eq!(bits, v.to_bits(), "{target:?} sample {i}");
            }
        }
    }
}
