//! Auto uses the same filter as Boundary4Tap on every decoder entry point.
use enough::Unstoppable;
use imgref::ImgRefMut;
use zenjpeg::decoder::DeblockMode::{Auto, Boundary4Tap};
use zenjpeg::decoder::{DeblockMode, Decoder, OutputTarget};
use zenjpeg::encoder::{ChromaSubsampling as Sub, EncoderConfig, PixelLayout};

const W: usize = 97;
const H: usize = 65;

fn fixture(quality: u8, sub: Sub) -> Vec<u8> {
    let mut seed = 17u32;
    let pixels: Vec<u8> = (0..W * H * 3)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect();
    EncoderConfig::ycbcr(quality, sub)
        .progressive(false)
        .encode_bytes(&pixels, W as u32, H as u32, PixelLayout::Rgb8Srgb)
        .unwrap()
}

fn rows(jpeg: &[u8], mode: DeblockMode) -> Vec<u8> {
    let mut reader = Decoder::new().deblock(mode).scanline_reader(jpeg).unwrap();
    let mut pixels = vec![0; W * H * 3];
    for batch in pixels.chunks_mut(W * 3 * 7) {
        let height = batch.len() / (W * 3);
        let view = ImgRefMut::new(batch, W * 3, height);
        assert_eq!(reader.read_rows_rgb8(view).unwrap(), height);
    }
    pixels
}

#[test]
fn auto_matches_boundary_on_pixels_and_rows() {
    let mut differences = Vec::new();
    for sub in [Sub::Quarter, Sub::None] {
        for quality in [15, 85] {
            let jpeg = fixture(quality, sub);
            let decode = |mode, target| {
                Decoder::new()
                    .deblock(mode)
                    .with_output(zenjpeg::decoder::Output::Pixels {
                        format: None,
                        target,
                    })
                    .decode(&jpeg, Unstoppable)
                    .unwrap()
            };
            let expected = decode(Boundary4Tap, OutputTarget::Srgb8)
                .into_pixels_u8()
                .unwrap();
            assert!(decode(Auto, OutputTarget::Srgb8).pixels_u8().unwrap() == expected);
            for mode in [Auto, Boundary4Tap, DeblockMode::AutoStreamable] {
                assert!(rows(&jpeg, mode) == expected, "{sub:?} Q{quality} {mode:?}");
            }
            for target in [OutputTarget::SrgbF32, OutputTarget::LinearF32] {
                let bits = |mode| {
                    decode(mode, target)
                        .into_pixels_f32()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                };
                for mode in [Auto, DeblockMode::AutoStreamable] {
                    if !bits(mode).eq(bits(Boundary4Tap)) {
                        differences.push((sub, quality, target));
                    }
                }
            }
        }
    }
    assert!(differences.is_empty(), "float mismatches: {differences:?}");
}

#[cfg(feature = "zencodec")]
#[test]
fn auto_matches_boundary_in_zencodec() {
    use std::borrow::Cow;
    use zencodec::decode::*;
    use zenjpeg::JpegDecoderConfig;
    use zenpixels::PixelFormat;

    let mut differences = Vec::new();
    for sub in [Sub::Quarter, Sub::None] {
        for quality in [15, 85] {
            let jpeg = fixture(quality, sub);
            let expected = rows(&jpeg, Boundary4Tap);
            for mode in [Auto, Boundary4Tap, DeblockMode::AutoStreamable] {
                let config = JpegDecoderConfig::new().with_deblock(mode);
                let formats = [PixelFormat::RGB8_SRGB];
                let data = Cow::Borrowed(jpeg.as_slice());
                let full = config
                    .clone()
                    .job()
                    .decoder(data.clone(), &formats)
                    .unwrap()
                    .decode()
                    .unwrap();
                let mut pull = config
                    .clone()
                    .job()
                    .streaming_decoder(data.clone(), &formats)
                    .unwrap();
                let mut pulled = Vec::with_capacity(W * H * 3);
                let mut next_y = 0u32;
                while let Some((y, rows)) = pull.next_batch().unwrap() {
                    assert_eq!(y, next_y);
                    assert_eq!(rows.format(), &formats[0]);
                    for r in 0..rows.height() {
                        pulled.extend_from_slice(rows.row(r));
                    }
                    next_y += rows.height();
                }
                assert_eq!(next_y, H as u32);
                if let Some(y) = (0..H).find(|&y| {
                    pulled[y * W * 3..(y + 1) * W * 3] != expected[y * W * 3..(y + 1) * W * 3]
                }) {
                    differences.push((sub, quality, mode, "pull", y));
                }
                let mut sink = zencodec_io::CollectSink::new();
                config
                    .job()
                    .push_decoder(data, &mut sink, &formats)
                    .unwrap();
                for (path, view) in [
                    ("decode", full.pixels()),
                    ("push", sink.as_pixel_view().unwrap()),
                ] {
                    assert_eq!((view.width(), view.height()), (W as u32, H as u32));
                    assert_eq!(view.format(), &formats[0]);
                    if let Some(y) = (0..H)
                        .find(|&y| view.row(y as u32) != &expected[y * W * 3..(y + 1) * W * 3])
                    {
                        differences.push((sub, quality, mode, path, y));
                    }
                }
            }
        }
    }
    assert!(
        differences.is_empty(),
        "zencodec mismatches: {differences:?}"
    );
}

#[cfg(feature = "zencodec")]
#[allow(dead_code)]
#[path = "support/jpeg_writer.rs"]
mod jpeg_writer;

#[cfg(feature = "zencodec")]
mod zencodec_f32 {
    use super::*;
    use std::borrow::Cow;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use zencodec::decode::*;
    use zencodec::errors::{ErrorCategory, LimitKind, ResourceError};
    use zencodec::{OrientationHint, ResourceLimits};
    use zenjpeg::JpegDecoderConfig;
    use zenjpeg::encoder::XybSubsampling;
    use zenpixels::{PixelFormat as P, PixelRect};

    fn inject_exif_rotate90(data: &mut Vec<u8>) {
        let mut exif = zenmeta::exif::Exif::new(zenmeta::exif::TextEncoding::Ascii);
        exif.set_orientation(zencodec::Orientation::Rotate90);
        let tiff = exif.to_bytes();
        let mut marker = vec![0xFF, 0xE1];
        marker.extend(((tiff.len() + 8) as u16).to_be_bytes());
        marker.extend(b"Exif\0\0");
        marker.extend(tiff);
        data.splice(2..2, marker);
    }

    fn assert_paths_agree(
        label: &str,
        data: &[u8],
        format: &P,
        make_job: impl Fn() -> zenjpeg::JpegDecodeJob,
        expect_progressive: bool,
        expected_crop: Option<[u32; 4]>,
    ) {
        let preferred = core::slice::from_ref(format);
        let expected = if format.order().has_alpha_slot() {
            format
                .clone()
                .with_alpha(zenpixels::AlphaMode::Opaque)
                .unwrap()
        } else {
            format.clone()
        };
        let full = make_job()
            .decoder(Cow::Borrowed(data), preferred)
            .unwrap()
            .decode()
            .unwrap();
        let pixels = full.pixels();
        assert_eq!(pixels.format(), &expected, "{label}: decode format");

        let mut pull = make_job()
            .streaming_decoder(Cow::Owned(data.to_vec()), preferred)
            .unwrap();
        assert_eq!(pull.info().width, pixels.width(), "{label}: pull width");
        assert_eq!(pull.info().height, pixels.height(), "{label}: pull height");
        assert_eq!(
            pull.info().is_progressive,
            expect_progressive,
            "{label}: pull progressive"
        );
        assert_eq!(
            pull.info().source_color.icc_profile,
            full.info().source_color.icc_profile,
            "{label}: pull ICC"
        );
        let mut count = 0;
        while let Some((y, rows)) = pull.next_batch().unwrap() {
            assert_eq!(rows.format(), &expected, "{label}: pull format");
            assert_eq!(y, count, "{label}: pull y");
            for i in 0..rows.height() {
                assert_eq!(
                    rows.row(i),
                    pixels.row(y + i),
                    "{label}: pull row {}",
                    y + i
                );
            }
            count += rows.height();
        }
        assert_eq!(count, pixels.height(), "{label}: pull total rows");

        let mut sink = zencodec_io::CollectSink::new();
        let out_info = make_job()
            .push_decoder(Cow::Borrowed(data), &mut sink, preferred)
            .unwrap();
        let pushed = sink.as_pixel_view().unwrap();
        assert_eq!(
            (out_info.width, out_info.height),
            (pixels.width(), pixels.height()),
            "{label}: push dims"
        );
        if let Some(crop) = expected_crop {
            assert_eq!(out_info.crop_applied, Some(crop), "{label}: push crop");
        }
        assert_eq!(pushed.height(), pixels.height(), "{label}: push height");
        assert_eq!(pushed.format(), &expected, "{label}: push format");
        for y in 0..pixels.height() {
            assert_eq!(pushed.row(y), pixels.row(y), "{label}: push row {y}");
        }
    }

    fn assert_limits_rejected(
        data: &[u8],
        format: &P,
        make_job: impl Fn(ResourceLimits) -> zenjpeg::JpegDecodeJob,
    ) {
        let fmt = core::slice::from_ref(format);
        for (limits, kind) in [
            (
                ResourceLimits::none().with_max_memory(1024),
                LimitKind::Memory,
            ),
            (
                ResourceLimits::none().with_max_output(1024),
                LimitKind::OutputSize,
            ),
        ] {
            let input = Cow::Borrowed(data);
            let mut sink = zencodec_io::CollectSink::new();
            for (name, err) in [
                (
                    "decode",
                    make_job(limits)
                        .decoder(input.clone(), fmt)
                        .unwrap()
                        .decode()
                        .unwrap_err(),
                ),
                (
                    "pull",
                    make_job(limits)
                        .streaming_decoder(input.clone(), fmt)
                        .unwrap_err(),
                ),
                (
                    "push",
                    make_job(limits)
                        .push_decoder(input, &mut sink, fmt)
                        .unwrap_err(),
                ),
            ] {
                assert_eq!(
                    err.error().category(),
                    ErrorCategory::Resource(ResourceError::Limits(kind)),
                    "{name} should reject {kind:?}, got: {err}"
                );
            }
        }
    }

    struct StripSink {
        max_rows: u32,
        rows: u32,
        stop_on_strip: Option<Arc<AtomicBool>>,
        buf: Option<zenpixels::PixelBuf>,
    }
    impl DecodeRowSink for StripSink {
        fn begin(&mut self, w: u32, _h: u32, fmt: P) -> Result<(), SinkError> {
            self.buf = Some(
                zenpixels::PixelBuf::new(w, self.max_rows, fmt)
                    .map_err(|e| -> SinkError { Box::new(e) })?,
            );
            Ok(())
        }
        fn max_buffer_rows(&self) -> core::num::NonZeroU32 {
            core::num::NonZeroU32::new(self.max_rows).unwrap()
        }
        fn provide_next_buffer(
            &mut self,
            strip: RowStrip,
            fmt: &P,
        ) -> Result<zenpixels::PixelViewMut<'_>, SinkError> {
            self.rows += strip.height;
            if let Some(flag) = &self.stop_on_strip {
                flag.store(true, Ordering::SeqCst);
            }
            self.buf = Some(
                zenpixels::PixelBuf::new(strip.width, strip.height, fmt.clone())
                    .map_err(|e| -> SinkError { Box::new(e) })?,
            );
            Ok(self.buf.as_mut().unwrap().as_view_mut())
        }
        fn finish(&mut self) -> Result<(), SinkError> {
            Ok(())
        }
    }

    #[test]
    fn zencodec_f32_deblock_paths_agree_and_enforce_limits() {
        let make_jpeg = |progressive: bool, gray: bool, flat: bool| {
            let mut state = 0x1234_5678u32;
            let mut pixels = Vec::new();
            for y in 0..H {
                for x in 0..W {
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
            let mut data = EncoderConfig::ycbcr(25.0, if gray { Sub::None } else { Sub::Quarter })
                .progressive(progressive)
                .encode_bytes(
                    &pixels,
                    W as u32,
                    H as u32,
                    if gray {
                        PixelLayout::Gray8Srgb
                    } else {
                        PixelLayout::Rgb8Srgb
                    },
                )
                .unwrap();
            inject_exif_rotate90(&mut data);
            data
        };

        for progressive in [false, true] {
            for format in [P::GRAYF32_LINEAR, P::RGBF32_LINEAR, P::RGBAF32_LINEAR] {
                for flat in [false, true] {
                    let data = make_jpeg(progressive, format == P::GRAYF32_LINEAR, flat);
                    for mode in [
                        Auto,
                        DeblockMode::AutoStreamable,
                        Boundary4Tap,
                        DeblockMode::Knusperli,
                    ] {
                        for hint in [OrientationHint::Preserve, OrientationHint::Correct] {
                            let label = format!(
                                "{mode:?} {:?} prog={progressive} flat={flat} {hint:?}",
                                format.layout()
                            );
                            assert_paths_agree(
                                &label,
                                &data,
                                &format,
                                || {
                                    JpegDecoderConfig::new()
                                        .with_deblock(mode)
                                        .job()
                                        .with_orientation(hint)
                                },
                                progressive,
                                None,
                            );
                        }
                    }
                }
            }
        }

        // Deblocking also runs on the scanline path for all packed byte layouts.
        for format in [
            P::GRAY8_SRGB,
            P::RGBA8_SRGB,
            P::RGBX8_SRGB,
            P::BGRA8_SRGB,
            P::BGRX8_SRGB,
        ] {
            let data = make_jpeg(false, format == P::GRAY8_SRGB, false);
            assert_paths_agree(
                &format!("u8 {format:?}"),
                &data,
                &format,
                || JpegDecoderConfig::new().with_deblock(Auto).job(),
                false,
                None,
            );
        }

        // Verify crop hint, memory limit, output limit, and cancellation on f32 deblocked paths.
        let data = make_jpeg(false, false, true);
        let crop = PixelRect::new(5, 7, 41, 33);
        let fmt = P::RGBAF32_LINEAR;
        assert_paths_agree(
            "deblock crop",
            &data,
            &fmt,
            || {
                JpegDecoderConfig::new()
                    .with_deblock(Auto)
                    .job()
                    .with_crop_hint(crop)
            },
            false,
            Some([5, 7, 41, 33]),
        );
        assert_limits_rejected(&data, &fmt, |limits| {
            JpegDecoderConfig::new()
                .with_deblock(Auto)
                .job()
                .with_limits(limits)
        });

        let full = JpegDecoderConfig::new()
            .with_deblock(Auto)
            .job()
            .with_crop_hint(crop)
            .decoder(Cow::Borrowed(&data), core::slice::from_ref(&fmt))
            .unwrap()
            .decode()
            .unwrap();
        let mut strip_dec = JpegDecoderConfig::new()
            .with_deblock(Auto)
            .job()
            .with_crop_hint(crop)
            .streaming_decoder(Cow::Borrowed(&data), core::slice::from_ref(&fmt))
            .unwrap();
        let mut strip_y = 0u32;
        while let Some(entry) = strip_dec.next_strip().unwrap() {
            assert_eq!(entry.start_y, strip_y);
            let zenpixels::Strip::Packed(band) = entry.strip else {
                panic!("expected packed strip for F32 deblock");
            };
            for r in 0..band.height() {
                assert_eq!(band.row(r), full.pixels().row(strip_y + r));
            }
            strip_y += band.height();
        }
        assert_eq!(strip_y, full.pixels().height());

        struct FlagStop(Arc<AtomicBool>);
        impl enough::Stop for FlagStop {
            fn check(&self) -> Result<(), enough::StopReason> {
                if self.0.load(Ordering::SeqCst) {
                    Err(enough::StopReason::Cancelled)
                } else {
                    Ok(())
                }
            }
        }
        let stop_flag = Arc::new(AtomicBool::new(false));
        let pulse = zencodec::how_far::SharedPulse::new(zencodec::how_far::StopOnly::new(
            FlagStop(stop_flag.clone()),
        ));
        let mut pull = JpegDecoderConfig::new()
            .with_deblock(Auto)
            .job()
            .with_pulse(pulse)
            .streaming_decoder(Cow::Borrowed(&data), core::slice::from_ref(&fmt))
            .unwrap();
        assert!(pull.next_batch().unwrap().is_some());
        stop_flag.store(true, Ordering::SeqCst);
        assert_eq!(
            pull.next_batch().unwrap_err().error().category(),
            ErrorCategory::Stopped(enough::StopReason::Cancelled),
        );

        let np_err = JpegDecoderConfig::new()
            .with_deblock(Auto)
            .job()
            .streaming_decoder(Cow::Borrowed(&data), core::slice::from_ref(&fmt))
            .unwrap()
            .with_native_planar()
            .unwrap_err();
        assert!(np_err.to_string().contains("native"), "{np_err}");

        let push_flag = Arc::new(AtomicBool::new(false));
        let push_pulse = zencodec::how_far::SharedPulse::new(zencodec::how_far::StopOnly::new(
            FlagStop(push_flag.clone()),
        ));
        let mut stop_sink = StripSink {
            max_rows: 8,
            rows: 0,
            stop_on_strip: Some(push_flag),
            buf: None,
        };
        let push_err = JpegDecoderConfig::new()
            .with_deblock(Auto)
            .job()
            .with_pulse(push_pulse)
            .push_decoder(
                Cow::Borrowed(&data),
                &mut stop_sink,
                core::slice::from_ref(&fmt),
            )
            .unwrap_err();
        assert_eq!(
            push_err.error().category(),
            ErrorCategory::Stopped(enough::StopReason::Cancelled),
        );
    }

    #[test]
    fn zencodec_off_deblock_nonstrip_f32_paths_agree_and_strip_stays_streaming() {
        use jpeg_writer::{Comp, Spec};

        // 1. XYB (BQuarter + Full, baseline + progressive, Preserve + Correct, crop + limits).
        let (w, h) = (65u32, 47u32);
        let pixels: Vec<u8> = (0..(w * h * 3) as usize)
            .map(|i| (i.wrapping_mul(9173) ^ (i >> 3)) as u8)
            .collect();
        for sub in [XybSubsampling::BQuarter, XybSubsampling::Full] {
            for progressive in [false, true] {
                let mut jpeg = EncoderConfig::xyb(84.0, sub)
                    .progressive(progressive)
                    .encode_bytes(&pixels, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap();
                inject_exif_rotate90(&mut jpeg);
                for format in [P::RGBF32_LINEAR, P::RGBAF32_LINEAR] {
                    for hint in [OrientationHint::Preserve, OrientationHint::Correct] {
                        assert_paths_agree(
                            &format!(
                                "xyb {sub:?} prog={progressive} {:?} {hint:?}",
                                format.layout()
                            ),
                            &jpeg,
                            &format,
                            || JpegDecoderConfig::new().job().with_orientation(hint),
                            progressive,
                            None,
                        );
                    }
                }
            }
        }
        let xyb = EncoderConfig::xyb(84.0, XybSubsampling::BQuarter)
            .progressive(false)
            .encode_bytes(&pixels, w, h, PixelLayout::Rgb8Srgb)
            .unwrap();
        let crop = PixelRect::new(5, 3, 33, 29);
        assert_paths_agree(
            "xyb crop",
            &xyb,
            &P::RGBAF32_LINEAR,
            || JpegDecoderConfig::new().job().with_crop_hint(crop),
            false,
            Some([5, 3, 33, 29]),
        );
        assert_limits_rejected(&xyb, &P::RGBF32_LINEAR, |limits| {
            JpegDecoderConfig::new().job().with_limits(limits)
        });

        // 2. Non-strip 8-bit DCT sampling shapes (4:1:1, fractional, asymmetric, oversampled gray).
        let block = |c: usize, x: usize, y: usize| {
            let mut b = [0i16; 64];
            b[0] = ((c * 31 + x * 17 + y * 13) % 100) as i16 - 50;
            b[1] = ((c * 7 + x * 5 + y * 3) % 13) as i16 - 6;
            b[8] = ((c * 3 + x * 11 + y * 7) % 11) as i16 - 5;
            b
        };
        let shapes: &[(&str, &[(u8, u8)], &[P])] = &[
            (
                "4:1:1",
                &[(4, 1), (1, 1), (1, 1)],
                &[P::RGBF32_LINEAR, P::RGBAF32_LINEAR],
            ),
            (
                "fractional 3:2",
                &[(3, 1), (2, 1), (2, 1)],
                &[P::RGBF32_LINEAR, P::RGBAF32_LINEAR],
            ),
            (
                "asymmetric chroma",
                &[(2, 2), (2, 1), (1, 1)],
                &[P::RGBF32_LINEAR, P::RGBAF32_LINEAR],
            ),
            ("gray 2x2", &[(2, 2)], &[P::GRAYF32_LINEAR]),
        ];
        for &(name, samp, formats) in shapes {
            let mut jpeg = jpeg_writer::write(&Spec {
                width: 53,
                height: 37,
                comps: samp
                    .iter()
                    .enumerate()
                    .map(|(i, &(h, v))| Comp {
                        id: (i + 1) as u8,
                        h,
                        v,
                    })
                    .collect(),
                block: &block,
                restart_interval: 0,
                quant: 6,
                segments: vec![],
            });
            inject_exif_rotate90(&mut jpeg);
            for format in formats {
                for hint in [OrientationHint::Preserve, OrientationHint::Correct] {
                    assert_paths_agree(
                        &format!("{name} {:?} {hint:?}", format.layout()),
                        &jpeg,
                        format,
                        || JpegDecoderConfig::new().job().with_orientation(hint),
                        false,
                        None,
                    );
                }
            }
        }

        for data in [
            include_bytes!("../fuzz/seeds/native/01-p12-c1-sof30-mode0-s1.jpg").as_slice(),
            include_bytes!("../fuzz/seeds/native/46-p8-c1-sof31-mode0-s1.jpg").as_slice(),
        ] {
            assert_paths_agree(
                "native gray",
                data,
                &P::GRAYF32_LINEAR,
                || JpegDecoderConfig::new().job(),
                false,
                None,
            );
        }

        // 3. Normal 8-bit 4:2:0 baseline Off+F32 stays streaming under a tight budget
        //    that rejects full-frame decode() (>8 MiB) while admitting pull and push.
        let (sw, sh) = (512u32, 512u32);
        let big: Vec<u8> = (0..(sw * sh * 3) as usize)
            .map(|i| ((i * 37) % 256) as u8)
            .collect();
        let baseline = EncoderConfig::ycbcr(85.0, Sub::Quarter)
            .progressive(false)
            .encode_bytes(&big, sw, sh, PixelLayout::Rgb8Srgb)
            .unwrap();
        let fmt = [P::RGBF32_LINEAR];
        let budget = ResourceLimits::none().with_max_memory(2 * 1024 * 1024);
        assert_eq!(
            JpegDecoderConfig::new()
                .job()
                .with_limits(budget)
                .decoder(Cow::Borrowed(&baseline), &fmt)
                .unwrap()
                .decode()
                .unwrap_err()
                .error()
                .category(),
            ErrorCategory::Resource(ResourceError::Limits(LimitKind::Memory)),
        );
        let mut pull = JpegDecoderConfig::new()
            .job()
            .with_limits(budget)
            .streaming_decoder(Cow::Borrowed(&baseline), &fmt)
            .unwrap();
        let mut pull_rows = 0u32;
        while let Some((_, batch)) = pull.next_batch().unwrap() {
            pull_rows += batch.height();
        }
        assert_eq!(pull_rows, sh);
        let mut sink = StripSink {
            max_rows: 16,
            rows: 0,
            stop_on_strip: None,
            buf: None,
        };
        JpegDecoderConfig::new()
            .job()
            .with_limits(budget)
            .push_decoder(Cow::Borrowed(&baseline), &mut sink, &fmt)
            .unwrap();
        assert_eq!(sink.rows, sh);
    }
}
