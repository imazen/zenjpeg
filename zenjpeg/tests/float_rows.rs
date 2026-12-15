//! Linear f32 output must be independent of the delivery schedule.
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

fn check(jpeg: &[u8], gray: bool, transform: Transform, crop: bool, ups: ChromaUpsampling) {
    let mut decoder = Decoder::new()
        .output_target(OutputTarget::LinearF32)
        .transform(transform)
        .chroma_upsampling(ups)
        .output_format(if gray {
            PixelFormat::Gray
        } else {
            PixelFormat::Rgb
        });
    if crop {
        decoder = decoder.crop(CropRegion::pixels(3, 5, 43, 47));
    }
    let full = decoder.decode(jpeg, Unstoppable).unwrap();
    let (w, h) = (full.width() as usize, full.height() as usize);
    let expected = full.pixels_f32().unwrap();
    let channels = if gray { 1 } else { 4 };
    let stride = w * channels + 5;
    let mut rows = vec![f32::NAN; stride * 19];
    let mut reader = decoder.scanline_reader(jpeg).unwrap();
    assert_eq!((reader.width() as usize, reader.height() as usize), (w, h));
    let mut y = 0;
    for batch in [1, 7, 3, 19, 2].into_iter().cycle() {
        rows.fill(f32::NAN);
        let view = ImgRefMut::new_stride(&mut rows, w * channels, batch, stride);
        let n = if gray {
            reader.read_rows_gray_linear_f32(view)
        } else {
            reader.read_rows_rgba_f32(view)
        }
        .unwrap();
        if n == 0 {
            break;
        }
        for (i, row) in rows.chunks_exact(stride).take(n).enumerate() {
            for x in 0..w {
                let count = if gray { 1 } else { 3 };
                for c in 0..count {
                    assert_eq!(
                        row[x * channels + c].to_bits(),
                        expected[((y + i) * w + x) * count + c].to_bits(),
                        "{transform:?} {ups:?} {w}x{h} at ({x},{}) channel {c}",
                        y + i
                    );
                }
                if !gray {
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
                        check(&data, gray, Transform::None, false, ups);
                        if w > 64 {
                            check(&data, gray, Transform::None, true, ups);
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
                        check(&data, gray, t, crop, ChromaUpsampling::Triangle);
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
                    assert_eq!(pixels.format(), &format);
                    let mut pull = job()
                        .streaming_decoder(Cow::Owned(data.clone()), core::slice::from_ref(&format))
                        .unwrap();
                    let mut count = 0;
                    while let Some((y, rows)) = pull.next_batch().unwrap() {
                        assert_eq!(rows.format(), &format);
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
                    for y in 0..pixels.height() {
                        if format == P::RGBF32_LINEAR && pushed.format() == &P::RGBAF32_LINEAR {
                            for (a, b) in pushed
                                .row(y)
                                .as_chunks::<16>()
                                .0
                                .iter()
                                .zip(pixels.row(y).as_chunks::<12>().0)
                            {
                                assert_eq!(&a[..12], b);
                                assert_eq!(&a[12..], &1.0f32.to_ne_bytes());
                            }
                        } else {
                            assert_eq!(pushed.format(), &format);
                            assert_eq!(pushed.row(y), pixels.row(y));
                        }
                    }
                }
            }
        }
    }
}
