//! A declared destination must survive every delivery path, including failed reads.
use enough::Unstoppable;
use imgref::ImgRefMut;
use std::borrow::Cow;
use zenjpeg::decoder::{
    ChromaUpsampling, DeblockMode, DecodeConfig, Dequantization, IdctMethod, Output,
    PixelFormat as Legacy, Reconstruction,
};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout};
use zenpixels::{BitPacking, ColorSpace, PixelFormat, SampleLayout};

fn fixture(w: usize, h: usize, sub: ChromaSubsampling) -> Vec<u8> {
    let rgb: Vec<_> = (0..w * h * 3)
        .map(|i| if (i / 3 + i % 3 * 3) % 17 < 8 { 255 } else { 0 })
        .collect();
    EncoderConfig::ycbcr(87., sub)
        .progressive(false)
        .restart_mcu_rows_exact(1)
        .encode_bytes(&rgb, w as u32, h as u32, PixelLayout::Rgb8Srgb)
        .unwrap()
}

fn integer(format: PixelFormat) -> Output {
    Output::Bounded {
        format,
        via: Reconstruction::Integer(IdctMethod::Libjpeg),
    }
}

#[test]
fn last_declaration_binds_every_read() {
    let (w, h) = (513, 515);
    for sub in [
        ChromaSubsampling::Quarter,
        ChromaSubsampling::HalfHorizontal,
    ] {
        let jpeg = fixture(w, h, sub);
        for (format, legacy) in [
            (PixelFormat::RGB8_SRGB, Legacy::Rgb),
            (PixelFormat::GRAY8_SRGB, Legacy::Gray),
            (PixelFormat::BGR8_SRGB, Legacy::Bgr),
            (PixelFormat::BGRA8_SRGB, Legacy::Bgra),
            (PixelFormat::RGBA8_SRGB, Legacy::Rgba),
            (PixelFormat::BGRX8_SRGB, Legacy::Bgrx),
        ] {
            let base = DecodeConfig::new().chroma_upsampling(ChromaUpsampling::NearestNeighbor);
            let cfg = base
                .clone()
                .with_output(integer(PixelFormat::BGR8_SRGB))
                .with_output(integer(format.clone()));
            let want = base
                .num_threads(1)
                .with_output(legacy)
                .decode(&jpeg, Unstoppable)
                .unwrap()
                .into_pixels_u8()
                .unwrap();
            assert_eq!(
                cfg.decode(&jpeg, Unstoppable).unwrap().pixels_u8().unwrap(),
                want
            );
            let stride = w * legacy.bytes_per_pixel();
            let mut dst = vec![0; stride * h];
            assert_eq!(
                cfg.decode_into(&jpeg, legacy, &mut dst, Unstoppable)
                    .unwrap(),
                dst.len()
            );
            assert!(dst == want);
            let wrong = if legacy == Legacy::Gray {
                Legacy::Rgb
            } else {
                Legacy::Gray
            };
            assert!(
                cfg.decode_into(&jpeg, wrong, &mut dst, Unstoppable)
                    .is_err()
            );
            let mut collected = Vec::new();
            cfg.decode_rows(
                &jpeg,
                legacy,
                |row| {
                    collected.extend_from_slice(row.as_bytes());
                    Ok(())
                },
                Unstoppable,
            )
            .unwrap();
            assert!(collected == want);
            for data in [Cow::Borrowed(jpeg.as_slice()), Cow::Owned(jpeg.clone())] {
                let mut reader = cfg.scanline_reader_cow(data).unwrap();
                assert_eq!(reader.output_format(), Some(&format));
                let mut untouched = vec![123; w * 4];
                assert!(
                    reader
                        .read_rows_rgbx8(ImgRefMut::new(&mut untouched, w * 4, 1))
                        .is_err()
                );
                assert!(reader.next_native_strip().is_err());
                assert_eq!(reader.current_row(), 0);
                assert!(untouched.iter().all(|&v| v == 123));
                dst.fill(0);
                let img = ImgRefMut::new(&mut dst, stride, h);
                let rows = match legacy {
                    Legacy::Rgb => reader.read_rows_rgb8(img),
                    Legacy::Gray => reader.read_rows_gray8(img),
                    Legacy::Rgba => reader.read_rows_rgba8(img),
                    Legacy::Bgr => reader.read_rows_bgr8(img),
                    Legacy::Bgra => reader.read_rows_bgra8(img),
                    Legacy::Bgrx => reader.read_rows_bgrx8(img),
                    _ => unreachable!(),
                }
                .unwrap();
                assert_eq!(rows, h);
                assert!(dst == want, "{sub:?} {format:?}");
            }
        }
    }
}

#[test]
fn exact_float_transfer_and_range_survive_row_boundaries() {
    let (w, h) = (83, 109);
    let jpeg = fixture(w, h, ChromaSubsampling::Quarter);
    for (format, channels, linear) in [
        (PixelFormat::RGBF32_LINEAR, 3, true),
        (PixelFormat::RGBAF32_LINEAR, 4, true),
        (
            PixelFormat::new(SampleLayout::RGBAF32, ColorSpace::SRGB_ALPHA).unwrap(),
            4,
            false,
        ),
        (
            PixelFormat::new(SampleLayout::RGBF32, ColorSpace::SRGB).unwrap(),
            3,
            false,
        ),
        (PixelFormat::GRAYF32_LINEAR, 1, true),
        (
            PixelFormat::new(SampleLayout::GRAYF32, ColorSpace::GRAY_SRGB).unwrap(),
            1,
            false,
        ),
    ] {
        for dequant in [Dequantization::Midpoint, Dequantization::Laplacian] {
            let extended = Output::Extended {
                format: format.clone(),
                dequant,
            };
            let bounded = Output::Bounded {
                format: format.clone(),
                via: Reconstruction::Float(dequant),
            };
            let mut raw = Vec::new();
            for output in [extended, bounded] {
                let cfg = DecodeConfig::new().with_output(output);
                assert!(cfg.estimate_memory_usage(w as u32, h as u32) >= w * h * channels * 4);
                let want = cfg
                    .decode(&jpeg, Unstoppable)
                    .unwrap()
                    .into_pixels_f32()
                    .unwrap();
                if raw.is_empty() {
                    if channels == 3 {
                        assert!(
                            want.iter().any(|&v| v > 1. || v < 0.),
                            "no extended samples {format:?}"
                        );
                    }
                    raw = want.clone();
                } else {
                    assert!(
                        want.iter()
                            .zip(&raw)
                            .all(|(&v, &r)| v.to_bits() == r.clamp(0., 1.).to_bits())
                    );
                }
                if channels == 4 {
                    assert!(want.as_chunks::<4>().0.iter().all(|p| p[3] == 1.));
                }
                if channels >= 3 {
                    let mut pushed = Vec::new();
                    cfg.decode_rows_f32(
                        &jpeg,
                        if channels == 3 {
                            Legacy::RgbF32
                        } else {
                            Legacy::RgbaF32
                        },
                        |row| {
                            pushed.extend_from_slice(row.as_slice());
                            Ok(())
                        },
                        Unstoppable,
                    )
                    .unwrap();
                    assert_eq!(pushed, want);
                    assert!(
                        cfg.decode_into(&jpeg, Legacy::Rgb, &mut [], Unstoppable)
                            .is_err()
                    );
                }
                let mut reader = cfg.scanline_reader_with_pulse(&jpeg, None).unwrap();
                let stride = w * channels;
                let mut got = vec![0.; stride * h];
                if channels == 1 {
                    let img = ImgRefMut::new(&mut got, w, h);
                    let wrong = if linear {
                        reader.read_rows_gray_f32(img)
                    } else {
                        reader.read_rows_gray_linear_f32(img)
                    };
                    assert!(wrong.is_err());
                    assert_eq!(reader.current_row(), 0);
                    let mut pushed = Vec::new();
                    cfg.decode_rows_f32(
                        &jpeg,
                        Legacy::GrayF32,
                        |row| {
                            pushed.extend_from_slice(row.as_slice());
                            Ok(())
                        },
                        Unstoppable,
                    )
                    .unwrap();
                    assert!(pushed == want);
                }
                for chunk in got.chunks_mut(stride * 7) {
                    let n = chunk.len() / stride;
                    let img = ImgRefMut::new(chunk, stride, n);
                    let read = if channels == 4 {
                        reader.read_rows_rgba_f32(img)
                    } else if channels == 3 {
                        reader.read_rows_rgb_f32(img)
                    } else if linear {
                        reader.read_rows_gray_linear_f32(img)
                    } else {
                        reader.read_rows_gray_f32(img)
                    };
                    assert_eq!(read.unwrap(), n);
                }
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{format:?} {dequant:?}"
                );
            }
        }
    }
}

#[test]
fn native_packing_and_unsupported_requests() {
    assert!(DecodeConfig::new().estimate_memory_usage(512, 512) > 0);
    let ordinary = fixture(35, 39, ChromaSubsampling::Quarter);
    let exact = DecodeConfig::new()
        .with_output(Legacy::Bgr)
        .with_output(Output::Extended {
            format: PixelFormat::RGBAF32_LINEAR,
            dequant: Dequantization::Laplacian,
        });
    assert_eq!(exact.get_output_format(), Some(Legacy::Rgba));
    assert_eq!(
        exact.get_output_target(),
        zenjpeg::decoder::OutputTarget::LinearF32Precise
    );
    assert!(
        DecodeConfig::new()
            .decode_rows_f32(
                &ordinary,
                Legacy::Rgb,
                |_| panic!("byte layout accepted"),
                Unstoppable
            )
            .is_err()
    );
    let deep = include_bytes!("../../fuzz/seeds/native/11-p12-c3-sof30-mode0-s1.jpg");
    let gray = include_bytes!("../../fuzz/seeds/native/01-p12-c1-sof30-mode0-s1.jpg");
    let cmyk = include_bytes!("../../fuzz/seeds/native/15-p8-c4-sof30-mode0-s1.jpg");
    let native = |format| Output::Bounded {
        format,
        via: Reconstruction::Native,
    };
    let float = |format| Output::Extended {
        format,
        dequant: Dequantization::Midpoint,
    };
    for (source, layout, space) in [
        (deep.as_slice(), SampleLayout::RGB16, ColorSpace::SRGB),
        (gray.as_slice(), SampleLayout::GRAY16, ColorSpace::GRAY_SRGB),
    ] {
        let layout = layout.try_with_packing(BitPacking::U12_LSB).unwrap();
        let format = PixelFormat::new(layout, space).unwrap();
        let cfg = DecodeConfig::new().with_output(native(format.clone()));
        if !cfg!(feature = "extended-jpeg") {
            assert!(cfg.scanline_reader(source).is_err());
            assert!(cfg.decode(source, Unstoppable).is_err());
            continue;
        }
        let mut reader = cfg.scanline_reader(source).unwrap();
        assert_eq!(reader.output_format(), Some(&format));
        let (w, h) = (reader.width() as usize, reader.height() as usize);
        let got = if layout.order() == zenpixels::ChannelOrder::Gray {
            let mut buf = vec![0; w * h];
            reader
                .read_rows_gray16(ImgRefMut::new(&mut buf, w, h))
                .unwrap();
            buf
        } else {
            let mut buf = vec![rgb::RGB::new(0u16, 0, 0); w * h];
            reader
                .read_rows_rgb16(ImgRefMut::new(&mut buf, w, h))
                .unwrap();
            buf.iter().flat_map(|p| [p.r, p.g, p.b]).collect()
        };
        assert_eq!(
            got,
            cfg.decode(source, Unstoppable)
                .unwrap()
                .pixels_u16()
                .unwrap()
        );
    }
    for (layout, color) in [
        (SampleLayout::GRAY16, ColorSpace::GRAY_LINEAR),
        (SampleLayout::RGB16, ColorSpace::DISPLAY_P3),
        (SampleLayout::RGBA16, ColorSpace::SRGB_ALPHA),
    ] {
        let layout = layout.try_with_packing(BitPacking::U12_LSB).unwrap();
        let cfg = DecodeConfig::new().with_output(native(PixelFormat::new(layout, color).unwrap()));
        assert!(cfg.scanline_reader(deep).is_err());
    }
    let mut tagged = vec![255, 216, 255, 226, 0, 17];
    tagged.extend_from_slice(b"ICC_PROFILE\0\x01\x01x");
    tagged.extend_from_slice(&ordinary[2..]);
    for (jpeg, request) in [
        (ordinary.as_slice(), integer(PixelFormat::RGBF32_LINEAR)),
        (&ordinary, float(PixelFormat::RGB8_SRGB)),
        (
            &ordinary,
            float(PixelFormat::new(SampleLayout::RGBF32, ColorSpace::DISPLAY_P3).unwrap()),
        ),
        (&ordinary, native(PixelFormat::RGB16_SRGB)),
        (deep, integer(PixelFormat::RGB8_SRGB)),
        (deep, float(PixelFormat::RGBF32_LINEAR)),
        (deep, native(PixelFormat::RGB16_SRGB)),
        (deep, native(PixelFormat::RGB8_SRGB)),
        (cmyk, integer(PixelFormat::RGB8_SRGB)),
        (&tagged, integer(PixelFormat::RGB8_SRGB)),
    ] {
        let cfg = DecodeConfig::new().with_output(request.clone());
        assert!(cfg.scanline_reader(jpeg).is_err(), "{request:?}");
        assert!(cfg.decode(jpeg, Unstoppable).is_err(), "{request:?}");
    }
    assert!(
        DecodeConfig::new()
            .with_output(float(PixelFormat::RGBF32_LINEAR))
            .deblock(DeblockMode::Boundary4Tap)
            .scanline_reader(&ordinary)
            .is_err()
    );
}

#[cfg(feature = "parallel")]
#[test]
fn float_callbacks_preserve_every_sample_and_stop_in_order() {
    use zenjpeg::decoder::CropRegion;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    for sub in [
        ChromaSubsampling::Quarter,
        ChromaSubsampling::HalfHorizontal,
    ] {
        let jpeg = fixture(513, 519, sub);
        let read = |threads, budget, format| {
            let mut out = Vec::new();
            let mut n = 0;
            let cfg = DecodeConfig::new()
                .chroma_upsampling(ChromaUpsampling::NearestNeighbor)
                .num_threads(threads)
                .max_memory(budget)
                .crop(CropRegion::pixels(7, 19, 503, 499));
            cfg.decode_rows_f32(
                &jpeg,
                format,
                |row| {
                    assert_eq!(row.row_index(), n);
                    out.extend(row.as_slice().iter().map(|f| f.to_bits()));
                    n += 1;
                    Ok(())
                },
                Unstoppable,
            )
            .unwrap();
            assert_eq!(n, 499);
            out
        };
        for format in [Legacy::RgbaF32, Legacy::GrayF32] {
            let want = read(1, 0, format);
            for budget in [0, 120_000] {
                assert!(
                    pool.install(|| read(0, budget, format)) == want,
                    "{format:?} {sub:?} {budget}"
                );
            }
        }
        let mut calls = 0;
        let cfg = DecodeConfig::new().chroma_upsampling(ChromaUpsampling::NearestNeighbor);
        let result = cfg.decode_rows_f32(
            &jpeg,
            Legacy::RgbaF32,
            |_| {
                calls += 1;
                if calls == 23 {
                    return Err(cfg.read_info(&[]).unwrap_err());
                }
                Ok(())
            },
            Unstoppable,
        );
        assert!(result.is_err());
        assert_eq!(calls, 23);
    }
}

#[test]
fn construction_binds_channel_order_alpha_precision_and_transfer() {
    use zenjpeg::decoder::ErrorKind;
    let w = 35;
    let jpeg = fixture(w, 39, ChromaSubsampling::Quarter);
    let cfg = DecodeConfig::new();
    let mut reader = cfg
        .clone()
        .with_output(zenjpeg::decoder::Rows::Rgba8)
        .scanline_reader(&jpeg)
        .unwrap();
    let mut buf = vec![0; w * 4];
    // Validation failures and empty calls do not consume a row.
    assert!(
        reader
            .read_rows_rgb8(ImgRefMut::new(&mut buf, w, 1))
            .is_err()
    );
    assert_eq!(
        reader
            .read_rows_rgba8(ImgRefMut::new(&mut [], w * 4, 0))
            .unwrap(),
        0
    );
    assert_eq!(
        reader
            .read_rows_rgba8(ImgRefMut::new(&mut buf, w * 4, 1))
            .unwrap(),
        1
    );
    buf.fill(0x5a);
    let mut wide = vec![rgb::RGB::new(42u16, 42, 42); w];
    for error in [
        reader
            .read_rows_rgbx8(ImgRefMut::new(&mut buf, w * 4, 1))
            .unwrap_err(),
        reader
            .read_rows_bgra8(ImgRefMut::new(&mut buf, w * 4, 1))
            .unwrap_err(),
        reader
            .read_rows_rgb16(ImgRefMut::new(&mut wide, w, 1))
            .unwrap_err(),
    ] {
        assert!(
            matches!(error.kind(), ErrorKind::InvalidState { .. }),
            "{error}"
        );
    }
    assert_eq!(reader.current_row(), 1);
    assert!(buf.iter().all(|&v| v == 0x5a));
    assert!(wide.iter().all(|&p| p == rgb::RGB::new(42, 42, 42)));
    assert_eq!(
        reader
            .read_rows_rgba8(ImgRefMut::new(&mut buf, w * 4, 1))
            .unwrap(),
        1
    );
    let expected = cfg
        .clone()
        .with_output(Legacy::Rgba)
        .decode(&jpeg, Unstoppable)
        .unwrap();
    assert_eq!(buf, expected.pixels_u8().unwrap()[w * 4..w * 8]);
    drop(reader);

    let mut gray = vec![0.; w];
    let mut reader = cfg
        .with_output(zenjpeg::decoder::Rows::GrayF32)
        .scanline_reader_cow(Cow::Owned(jpeg))
        .unwrap();
    assert_eq!(
        reader
            .read_rows_gray_f32(ImgRefMut::new(&mut gray, w, 1))
            .unwrap(),
        1
    );
    gray.fill(-42.);
    assert!(
        reader
            .read_rows_gray_linear_f32(ImgRefMut::new(&mut gray, w, 1))
            .is_err()
    );
    assert_eq!(reader.current_row(), 1);
    assert!(gray.iter().all(|&v| v == -42.));
}

#[test]
fn requests_retain_cancellation_and_pool_for_both_input_owners() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use zenjpeg::decoder::{DecodePool, ErrorKind};
    struct Pause(AtomicBool);
    impl enough::Stop for Pause {
        fn check(&self) -> Result<(), enough::StopReason> {
            if self.0.load(Ordering::Relaxed) {
                Err(enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }
    let jpeg = fixture(513, 257, ChromaSubsampling::HalfHorizontal);
    let cfg = DecodeConfig::new().with_output(integer(PixelFormat::RGB8_SRGB));
    let pool = DecodePool::new();
    let pause = Pause(AtomicBool::new(false));
    let expected = cfg
        .decode(&jpeg, Unstoppable)
        .unwrap()
        .into_pixels_u8()
        .unwrap();
    for input in [Cow::Borrowed(&jpeg[..]), Cow::Owned(jpeg.clone())] {
        pause.0.store(true, Ordering::Relaxed);
        let err = cfg
            .request_cow(input.clone())
            .stop(&pause)
            .pool(&pool)
            .scanline_reader()
            .err()
            .unwrap();
        assert!(matches!(
            err.kind(),
            ErrorKind::Cancelled(enough::StopReason::Cancelled)
        ));
        assert_eq!(pool.active_count(), 0);
        pause.0.store(false, Ordering::Relaxed);
        let mut reader = cfg
            .request_cow(input)
            .stop(&pause)
            .pool(&pool)
            .scanline_reader()
            .unwrap();
        assert_eq!(pool.active_count(), 1);
        let stride = 513 * 3;
        let mut buf = vec![85; stride * 257];
        assert_eq!(
            reader
                .read_rows_rgb8(ImgRefMut::new(&mut buf, stride, 1))
                .unwrap(),
            1
        );
        pause.0.store(true, Ordering::Relaxed);
        let err = reader
            .read_rows_rgb8(ImgRefMut::new(&mut buf[stride..], stride, 256))
            .unwrap_err();
        assert!(matches!(
            err.kind(),
            ErrorKind::Cancelled(enough::StopReason::Cancelled)
        ));
        assert_eq!(reader.current_row(), 1);
        assert!(buf[stride..].iter().all(|&v| v == 85));
        pause.0.store(false, Ordering::Relaxed);
        assert_eq!(
            reader
                .read_rows_rgb8(ImgRefMut::new(&mut buf[stride..], stride, 256))
                .unwrap(),
            256
        );
        assert_eq!(buf, expected);
        drop(reader);
        assert_eq!(pool.active_count(), 0);
    }
}

#[test]
fn source_rgb_transfer_matches_collected_pixels() {
    use zenjpeg::decoder::OutputTarget;
    let (w, h) = (83, 109);
    let jpeg = fixture(w, h, ChromaSubsampling::Quarter);
    for target in [
        OutputTarget::SrgbF32,
        OutputTarget::SrgbF32Precise,
        OutputTarget::LinearF32,
        OutputTarget::LinearF32Precise,
    ] {
        let cfg = DecodeConfig::new().with_output(Output::Pixels {
            format: Some(Legacy::Rgb),
            target,
        });
        let want = cfg
            .decode(&jpeg, Unstoppable)
            .unwrap()
            .into_pixels_f32()
            .unwrap();
        let mut got = vec![f32::NAN; w * h * 3];
        let mut rows = cfg.scanline_reader(&jpeg).unwrap();
        let mut y = 0;
        while y < h {
            let n = rows
                .read_rows_rgb_f32(ImgRefMut::new(&mut got[y * w * 3..], w * 3, h - y))
                .unwrap();
            assert!(n > 0);
            y += n;
        }
        assert_eq!(got.len(), want.len());
        assert_eq!(
            got.iter()
                .zip(want)
                .position(|(a, b)| a.to_bits() != b.to_bits()),
            None,
            "{target:?}"
        );
    }
}

fn check_float_rows(cfg: DecodeConfig, data: &[u8], channels: usize, linear: bool) {
    let image = cfg.decode(data, Unstoppable).unwrap();
    let mut reader = cfg.scanline_reader(data).unwrap();
    let (w, h) = (reader.width() as usize, reader.height() as usize);
    assert_eq!(image.stride(), w * channels);
    let mut got = vec![f32::NAN; w * h * channels];
    let mut y = 0;
    while y < h {
        let view = ImgRefMut::new(&mut got[y * w * channels..], w * channels, (h - y).min(7));
        let n = match channels {
            1 if linear => reader.read_rows_gray_linear_f32(view),
            1 => reader.read_rows_gray_f32(view),
            3 => reader.read_rows_rgb_f32(view),
            _ => reader.read_rows_rgba_f32(view),
        }
        .unwrap();
        assert!(n > 0);
        y += n;
    }
    let expected = image.pixels_f32().unwrap();
    assert_eq!(got.len(), expected.len());
    if let Some(i) = (0..got.len()).find(|&i| got[i].to_bits() != expected[i].to_bits()) {
        panic!("{cfg:?} at {i}: {} vs {}", got[i], expected[i]);
    }
}

#[test]
fn collected_float_layouts_match_rows() {
    use zenjpeg::decoder::{OutputTarget, Rows};
    let data = fixture(83, 77, ChromaSubsampling::Quarter);
    check_float_rows(
        DecodeConfig::new()
            .transform(zenjpeg::lossless::LosslessTransform::Rotate90)
            .crop(zenjpeg::decoder::CropRegion::pixels(1, 2, 62, 62))
            .with_output(Output::Pixels {
                format: Some(Legacy::RgbaF32),
                target: OutputTarget::SrgbF32,
            }),
        &data,
        4,
        false,
    );
    for target in [OutputTarget::LinearF32, OutputTarget::SrgbF32Precise] {
        for format in [
            Legacy::Rgba,
            Legacy::RgbaF32,
            Legacy::RgbF32,
            Legacy::GrayF32,
        ] {
            check_float_rows(
                DecodeConfig::new().with_output(Output::Pixels {
                    format: Some(format),
                    target,
                }),
                &data,
                format.num_channels() + usize::from(format.has_alpha_or_padding()),
                target.is_linear(),
            );
        }
    }
    check_float_rows(
        DecodeConfig::new().with_output(Output::Source {
            format: Rows::RgbaF32,
            via: Reconstruction::Float(Dequantization::Midpoint),
        }),
        &data,
        4,
        true,
    );
}

#[test]
fn rotated_byte_callback_uses_declared_storage() {
    let data = fixture(83, 77, ChromaSubsampling::Quarter);
    let cfg = DecodeConfig::new().transform(zenjpeg::lossless::LosslessTransform::Rotate90);
    let expected = cfg.decode(&data, Unstoppable).unwrap();
    let mut bytes = Vec::new();
    cfg.with_output(Output::Pixels {
        format: Some(Legacy::Rgb),
        target: zenjpeg::decoder::OutputTarget::SrgbF32,
    })
    .decode_rows(
        &data,
        Legacy::Rgb,
        |row| {
            bytes.extend_from_slice(row.as_bytes());
            Ok(())
        },
        Unstoppable,
    )
    .unwrap();
    assert_eq!(bytes, expected.pixels_u8().unwrap());
}

#[test]
fn encoded_float_fallback_preserves_transfer() {
    use zenjpeg::decoder::OutputTarget;
    let data = fixture(83, 77, ChromaSubsampling::Quarter);
    let cfg = DecodeConfig::new().with_output(Output::Pixels {
        format: Some(Legacy::Rgb),
        target: OutputTarget::SrgbF32,
    });
    for mode in [DeblockMode::Boundary4Tap, DeblockMode::Knusperli] {
        check_float_rows(cfg.clone().deblock(mode), &data, 3, false);
    }
    for bytes in [
        &include_bytes!("../../fuzz/seeds/native/11-p12-c3-sof30-mode0-s1.jpg")[..],
        include_bytes!("../../fuzz/seeds/native/32-p12-c3-sof31-mode0-s1.jpg"),
        include_bytes!("../../fuzz/seeds/native/10-p8-c3-sof30-mode0-s1.jpg"),
    ] {
        check_float_rows(cfg.clone(), bytes, 3, false);
    }
    let linear = DecodeConfig::new().with_output(Output::Pixels {
        format: Some(Legacy::Rgb),
        target: OutputTarget::LinearF32,
    });
    check_float_rows(linear.deblock(DeblockMode::Boundary4Tap), &data, 3, true);
    let xyb = EncoderConfig::xyb(82, zenjpeg::encoder::XybSubsampling::BQuarter)
        .encode_bytes(&[119; 64 * 48 * 3], 64, 48, PixelLayout::Rgb8Srgb)
        .unwrap();
    check_float_rows(cfg.clone(), &xyb, 3, false);
    let words = DecodeConfig::new().with_output(zenjpeg::decoder::Rows::Rgb16);
    let mut samples = vec![rgb::RGB::<u16>::default(); 64 * 48];
    let mut reader = words.scanline_reader(&xyb).unwrap();
    assert_eq!(
        reader
            .read_rows_rgb16(ImgRefMut::new(&mut samples, 64, 48))
            .unwrap(),
        48
    );
    let image = words.decode(&xyb, Unstoppable).unwrap();
    assert_eq!(
        image.pixels_u16().unwrap(),
        samples
            .iter()
            .flat_map(|p| [p.r, p.g, p.b])
            .collect::<Vec<_>>()
    );
    check_float_rows(
        cfg.transform(zenjpeg::lossless::LosslessTransform::Rotate90),
        &xyb,
        3,
        false,
    );
    for target in [OutputTarget::LinearF32, OutputTarget::SrgbF32] {
        check_float_rows(
            DecodeConfig::new().with_output(Output::Pixels {
                format: Some(Legacy::Gray),
                target,
            }),
            &xyb,
            1,
            target.is_linear(),
        );
    }
}

#[test]
fn source_reconstruction_never_switches_kernels_or_storage() {
    use zenjpeg::decoder::Rows;
    let data = fixture(83, 77, ChromaSubsampling::Quarter);
    let config = |format, via| DecodeConfig::new().with_output(Output::Source { format, via });
    let invalid = config(Rows::Rgb8, Reconstruction::Float(Dequantization::Midpoint));
    assert!(invalid.scanline_reader(&data).is_err());
    assert!(invalid.decode(&data, Unstoppable).is_err());
    let unclamped = Reconstruction::Unclamped(IdctMethod::Libjpeg);
    assert!(
        config(Rows::NativeStrip, unclamped)
            .scanline_reader(&data)
            .is_err()
    );
    assert!(
        config(
            Rows::Rgb8,
            Reconstruction::Unclamped(IdctMethod::LibjpegFast)
        )
        .scanline_reader(&data)
        .is_err()
    );
    let deep = include_bytes!("../../fuzz/seeds/native/32-p12-c3-sof31-mode0-s1.jpg");
    assert!(config(Rows::Rgb8, unclamped).scanline_reader(deep).is_err());
    let by_method = |method| {
        let via = Reconstruction::Unclamped(method);
        for format in [Rows::Rgb8, Rows::YcbcrF32, Rows::NativeI16, Rows::RgbF32] {
            let cfg = config(format, via);
            assert!(cfg.decode(&data, Unstoppable).is_err());
            cfg.scanline_reader(&data).unwrap();
        }
        let mut out = vec![f32::NAN; 83 * 77 * 3];
        let mut r = config(Rows::RgbF32, via).scanline_reader(&data).unwrap();
        assert_eq!(
            r.read_rows_rgb_f32(ImgRefMut::new(&mut out, 83 * 3, 77))
                .unwrap(),
            77
        );
        assert!(out.iter().all(|v| v.is_finite()));
        out
    };
    assert!(by_method(IdctMethod::Jpegli) != by_method(IdctMethod::Libjpeg));
}

#[test]
fn gray_buffer_keeps_source_component_count() {
    use zenjpeg::decoder::Rows;
    use zenjpeg::lossless::LosslessTransform;
    let data = fixture(83, 77, ChromaSubsampling::Quarter);
    let cfg = DecodeConfig::new().with_output(Rows::Gray8);
    for cfg in [
        cfg.clone(),
        cfg.clone().deblock(DeblockMode::Knusperli),
        cfg.transform(LosslessTransform::Rotate90),
    ] {
        let mut r = cfg.scanline_reader(&data).unwrap();
        assert_eq!(r.num_components(), 3);
        assert!(!r.is_grayscale());
        let (w, h) = (r.width() as usize, r.height() as usize);
        let mut out = vec![0; w * h];
        assert_eq!(
            r.read_rows_gray8(ImgRefMut::new(&mut out, w, h)).unwrap(),
            h
        );
        assert_eq!(
            out,
            cfg.decode(&data, Unstoppable).unwrap().pixels_u8().unwrap()
        );
    }
}

#[test]
fn byte_destination_rejects_word_rows_before_writing() {
    use zenjpeg::decoder::Rows;
    let data = fixture(83, 77, ChromaSubsampling::Quarter);
    for format in [Rows::Rgb16, Rows::Gray16] {
        for mode in [DeblockMode::Off, DeblockMode::Boundary4Tap] {
            let cfg = DecodeConfig::new().with_output(format).deblock(mode);
            let mut out = vec![33; 83 * 77 * 3];
            assert!(
                cfg.decode_into(&data, Legacy::Rgb, &mut out, Unstoppable)
                    .is_err()
            );
            assert!(out.iter().all(|&v| v == 33));
            let image = cfg.decode(&data, Unstoppable).unwrap();
            let mut reader = cfg.scanline_reader(&data).unwrap();
            let mut samples = vec![0; 83 * 77];
            let expected = if format == Rows::Gray16 {
                reader
                    .read_rows_gray16(ImgRefMut::new(&mut samples, 83, 77))
                    .unwrap();
                samples
            } else {
                let mut rgb = vec![rgb::RGB::<u16>::default(); 83 * 77];
                reader
                    .read_rows_rgb16(ImgRefMut::new(&mut rgb, 83, 77))
                    .unwrap();
                rgb.into_iter().flat_map(|p| [p.r, p.g, p.b]).collect()
            };
            assert_eq!(image.pixels_u16().unwrap(), expected);
        }
    }
}

#[test]
fn cmyk_byte_fallback_respects_rgb_transfer() {
    use zenjpeg::decoder::{OutputTarget, Rows};
    let jpeg = include_bytes!("../../fuzz/seeds/native/15-p8-c4-sof30-mode0-s1.jpg");
    let mut bytes = DecodeConfig::new()
        .with_output(Rows::Rgb8)
        .scanline_reader(jpeg)
        .unwrap();
    let w = bytes.width() as usize;
    let h = bytes.height() as usize;
    let mut rgb = vec![0; w * h * 3];
    assert_eq!(
        bytes
            .read_rows_rgb8(ImgRefMut::new(&mut rgb, w * 3, h))
            .unwrap(),
        h
    );
    let mut reader = DecodeConfig::new()
        .with_output(Output::Pixels {
            format: Some(Legacy::Rgb),
            target: OutputTarget::SrgbF32,
        })
        .scanline_reader(jpeg)
        .unwrap();
    let mut samples = vec![0.; rgb.len()];
    assert_eq!(
        reader
            .read_rows_rgb_f32(ImgRefMut::new(&mut samples, w * 3, h))
            .unwrap(),
        h
    );
    assert_eq!(
        samples,
        rgb.iter().map(|v| f32::from(*v) / 255.).collect::<Vec<_>>()
    );
}

#[test]
fn opaque_alpha_reserves_one_additional_float_buffer() {
    use zenjpeg::decoder::OutputTarget;
    let data = fixture(83, 77, ChromaSubsampling::Quarter);
    let minimum = |format| {
        let cfg = DecodeConfig::new().with_output(Output::Pixels {
            format: Some(format),
            target: OutputTarget::SrgbF32,
        });
        let fits = |n| cfg.clone().max_memory(n).decode(&data, Unstoppable).is_ok();
        let (mut lo, mut hi) = (1, 1 << 26);
        assert!(fits(hi));
        while lo < hi {
            let mid = (lo + hi) / 2;
            if fits(mid) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    };
    assert_eq!(minimum(Legacy::Rgba) - minimum(Legacy::Rgb), 83 * 77 * 16);
}
