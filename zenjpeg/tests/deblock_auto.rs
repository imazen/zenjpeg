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
                    .output_target(target)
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
#[test]
fn zencodec_f32_deblock_paths_agree_and_enforce_limits() {
    use std::borrow::Cow;
    use zencodec::decode::*;
    use zencodec::errors::{ErrorCategory, LimitKind, ResourceError};
    use zencodec::{OrientationHint, ResourceLimits};
    use zenjpeg::JpegDecoderConfig;
    use zenpixels::{PixelFormat as P, PixelRect};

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
        let mut exif = zenmeta::exif::Exif::new(zenmeta::exif::TextEncoding::Ascii);
        exif.set_orientation(zencodec::Orientation::Rotate90);
        let tiff = exif.to_bytes();
        let mut marker = vec![0xFF, 0xE1];
        marker.extend(((tiff.len() + 8) as u16).to_be_bytes());
        marker.extend(b"Exif\0\0");
        marker.extend(tiff);
        data.splice(2..2, marker);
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
                        let job = || {
                            JpegDecoderConfig::new()
                                .with_deblock(mode)
                                .job()
                                .with_orientation(hint)
                        };
                        let full = job()
                            .decoder(Cow::Borrowed(&data), core::slice::from_ref(&format))
                            .unwrap()
                            .decode()
                            .unwrap();
                        let pixels = full.pixels();
                        assert_eq!(pixels.format(), &format);

                        let mut pull = job()
                            .streaming_decoder(
                                Cow::Owned(data.clone()),
                                core::slice::from_ref(&format),
                            )
                            .unwrap();
                        assert_eq!(pull.info().width, pixels.width());
                        assert_eq!(pull.info().height, pixels.height());
                        assert_eq!(pull.info().is_progressive, progressive);
                        let mut count = 0;
                        while let Some((y, rows)) = pull.next_batch().unwrap() {
                            assert_eq!(rows.format(), &format);
                            assert_eq!(y, count);
                            for i in 0..rows.height() {
                                assert_eq!(
                                    rows.row(i),
                                    pixels.row(y + i),
                                    "pull {mode:?} {:?} prog={progressive} flat={flat} {hint:?} row {}",
                                    format.layout(),
                                    y + i
                                );
                            }
                            count += rows.height();
                        }
                        assert_eq!(count, pixels.height());

                        let mut sink = zencodec_io::CollectSink::new();
                        let out_info = job()
                            .push_decoder(
                                Cow::Borrowed(&data),
                                &mut sink,
                                core::slice::from_ref(&format),
                            )
                            .unwrap();
                        let pushed = sink.as_pixel_view().unwrap();
                        assert_eq!(
                            (out_info.width, out_info.height),
                            (pixels.width(), pixels.height())
                        );
                        assert_eq!(pushed.height(), pixels.height());
                        assert_eq!(pushed.format(), &format);
                        for y in 0..pixels.height() {
                            assert_eq!(
                                pushed.row(y),
                                pixels.row(y),
                                "push {mode:?} {:?} prog={progressive} flat={flat} {hint:?} row {y}",
                                format.layout()
                            );
                        }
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
        let job = || JpegDecoderConfig::new().with_deblock(Auto).job();
        let preferred = core::slice::from_ref(&format);
        let input = Cow::Borrowed(data.as_slice());
        let full = job()
            .decoder(input.clone(), preferred)
            .unwrap()
            .decode()
            .unwrap();
        let pixels = full.pixels();
        let mut pull = job().streaming_decoder(input, preferred).unwrap();
        let mut count = 0;
        while let Some((y, rows)) = pull.next_batch().unwrap() {
            assert_eq!(y, count);
            assert_eq!(rows.format(), &format);
            for i in 0..rows.height() {
                assert_eq!(rows.row(i), pixels.row(y + i), "{format:?} row {}", y + i);
            }
            count += rows.height();
        }
        assert_eq!(count, pixels.height());
    }

    // Verify crop hint, memory limit, output limit, and cancellation on f32 deblocked paths.
    let data = make_jpeg(false, false, true);
    let crop = PixelRect::new(5, 7, 41, 33);
    let fmt = [P::RGBAF32_LINEAR];
    let full = JpegDecoderConfig::new()
        .with_deblock(Auto)
        .job()
        .with_crop_hint(crop)
        .decoder(Cow::Borrowed(&data), &fmt)
        .unwrap()
        .decode()
        .unwrap();
    let mut sink = zencodec_io::CollectSink::new();
    let push_info = JpegDecoderConfig::new()
        .with_deblock(Auto)
        .job()
        .with_crop_hint(crop)
        .push_decoder(Cow::Borrowed(&data), &mut sink, &fmt)
        .unwrap();
    assert_eq!(push_info.crop_applied, Some([5, 7, 41, 33]));
    assert_eq!(
        (push_info.width, push_info.height),
        (full.pixels().width(), full.pixels().height())
    );
    let pushed = sink.as_pixel_view().unwrap();
    for y in 0..full.pixels().height() {
        assert_eq!(pushed.row(y), full.pixels().row(y));
    }

    // Decode, pull and push must all reject the same limit before yielding pixels.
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
        let job = || {
            JpegDecoderConfig::new()
                .with_deblock(Auto)
                .job()
                .with_limits(limits)
        };
        let input = Cow::Borrowed(data.as_slice());
        let mut sink = zencodec_io::CollectSink::new();
        for (name, err) in [
            (
                "decode",
                job()
                    .decoder(input.clone(), &fmt)
                    .unwrap()
                    .decode()
                    .unwrap_err(),
            ),
            (
                "pull",
                job().streaming_decoder(input.clone(), &fmt).unwrap_err(),
            ),
            (
                "push",
                job().push_decoder(input, &mut sink, &fmt).unwrap_err(),
            ),
        ] {
            assert_eq!(
                err.error().category(),
                ErrorCategory::Resource(ResourceError::Limits(kind)),
                "{name} should reject {kind:?}, got: {err}"
            );
        }
    }

    // Verify next_strip() and mid-stream cancellation on buffered F32 deblock pull/push.
    let mut strip_dec = JpegDecoderConfig::new()
        .with_deblock(Auto)
        .job()
        .with_crop_hint(crop)
        .streaming_decoder(Cow::Borrowed(&data), &fmt)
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

    let stop_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    struct FlagStop(std::sync::Arc<std::sync::atomic::AtomicBool>);
    impl enough::Stop for FlagStop {
        fn check(&self) -> Result<(), enough::StopReason> {
            if self.0.load(std::sync::atomic::Ordering::SeqCst) {
                Err(enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }
    let pulse = zencodec::how_far::SharedPulse::new(zencodec::how_far::StopOnly::new(FlagStop(
        stop_flag.clone(),
    )));
    let mut pull = JpegDecoderConfig::new()
        .with_deblock(Auto)
        .job()
        .with_pulse(pulse)
        .streaming_decoder(Cow::Borrowed(&data), &fmt)
        .unwrap();
    assert!(pull.next_batch().unwrap().is_some());
    stop_flag.store(true, std::sync::atomic::Ordering::SeqCst);
    let err = pull.next_batch().unwrap_err();
    assert_eq!(
        err.error().category(),
        ErrorCategory::Stopped(enough::StopReason::Cancelled),
        "expected Cancelled after mid-stream stop, got: {err}"
    );

    // Buffered F32 streaming decoder must refuse with_native_planar().
    let np_err = JpegDecoderConfig::new()
        .with_deblock(Auto)
        .job()
        .streaming_decoder(Cow::Borrowed(&data), &fmt)
        .unwrap()
        .with_native_planar()
        .unwrap_err();
    assert!(
        np_err.to_string().contains("native"),
        "expected native planar refusal on buffered F32 decoder, got: {np_err}"
    );

    // Mid-push cancellation inside push_decoder_via_full_decode strip loop.
    struct StoppingSink {
        stop_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
        buf: Option<zenpixels::PixelBuf>,
    }
    impl DecodeRowSink for StoppingSink {
        fn begin(&mut self, w: u32, _h: u32, fmt: P) -> Result<(), SinkError> {
            self.buf = Some(
                zenpixels::PixelBuf::new(w, 8, fmt).map_err(|e| -> SinkError { Box::new(e) })?,
            );
            Ok(())
        }
        fn max_buffer_rows(&self) -> core::num::NonZeroU32 {
            core::num::NonZeroU32::new(8).unwrap()
        }
        fn provide_next_buffer(
            &mut self,
            strip: RowStrip,
            fmt: &P,
        ) -> Result<zenpixels::PixelViewMut<'_>, SinkError> {
            self.stop_flag
                .store(true, std::sync::atomic::Ordering::SeqCst);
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
    let push_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let push_pulse = zencodec::how_far::SharedPulse::new(zencodec::how_far::StopOnly::new(
        FlagStop(push_flag.clone()),
    ));
    let mut stop_sink = StoppingSink {
        stop_flag: push_flag,
        buf: None,
    };
    let push_err = JpegDecoderConfig::new()
        .with_deblock(Auto)
        .job()
        .with_pulse(push_pulse)
        .push_decoder(Cow::Borrowed(&data), &mut stop_sink, &fmt)
        .unwrap_err();
    assert_eq!(
        push_err.error().category(),
        ErrorCategory::Stopped(enough::StopReason::Cancelled),
        "expected Cancelled mid-push, got: {push_err}"
    );
}
