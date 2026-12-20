//! A declared destination must survive every delivery path, including failed reads.
use enough::Unstoppable;
use imgref::ImgRefMut;
use std::borrow::Cow;
use zenjpeg::decoder::{
    ChromaUpsampling, DeblockMode, DecodeConfig, Dequantization, IdctMethod, Output, OutputTarget,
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
fn declaration_precedes_legacy_setters_and_binds_every_read() {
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
                .with_output(integer(format.clone()))
                .idct_method(IdctMethod::LibjpegFast)
                .output_format(Legacy::Gray)
                .output_target(OutputTarget::SrgbF32);
            let want = base
                .num_threads(1)
                .output_format(legacy)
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
                assert!(reader.enable_native_planar().is_err());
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
    let deep = include_bytes!("../fuzz/seeds/native/11-p12-c3-sof30-mode0-s1.jpg");
    let gray = include_bytes!("../fuzz/seeds/native/01-p12-c1-sof30-mode0-s1.jpg");
    let cmyk = include_bytes!("../fuzz/seeds/native/15-p8-c4-sof30-mode0-s1.jpg");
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
