//! Public-path witnesses for the residual JPEG production coverage.
#![cfg(feature = "zencodec")]
#![forbid(unsafe_code)]

use std::num::NonZeroU32;
use zencodec::decode::{
    BatchMeta, DecodeJob, DecodeRowSink, DecoderConfig, DeferredColorDelivery, Event,
    IncrementalDecode, Input, OutputInfo, RowStrip, SinkError, StepError,
};
use zencodec::errors::CategorizedError;
use zencodec::{ImageInfo, OrientationHint, ResourceLimits};
use zenjpeg::container::{MarkerKind, marker};
use zenjpeg::decoder::Decoder;
use zenjpeg::decoder::ErrorKind;
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, HuffmanStrategy, PixelLayout};
use zenjpeg::{JpegDecoderConfig, JpegIncrementalDecoder};
use zenpixels::{PixelFormat, PixelView, PixelViewMut, PlaneRole, Strip};

type Error = Box<dyn std::error::Error + Send + Sync>;

const GRAY_WIDTH: u32 = 8;
const GRAY_HEIGHT: u32 = 304;

fn gray_restart_fixture() -> Result<Vec<u8>, Error> {
    let gray: Vec<_> = (0..GRAY_HEIGHT)
        .flat_map(|row| [(32 + (row / 8 * 17) % 192) as u8; GRAY_WIDTH as usize])
        .collect();
    Ok(EncoderConfig::grayscale(94.0)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .restart_mcu_rows_exact(1)
        .encode_record(false)
        .encode_bytes(&gray, GRAY_WIDTH, GRAY_HEIGHT, PixelLayout::Gray8Srgb)?)
}

fn independent_gray(input: &[u8], width: u32, height: u32) -> Result<Vec<u8>, Error> {
    let mut oracle = jpeg_decoder::Decoder::new(input);
    let pixels = oracle.decode()?;
    assert_eq!(
        oracle
            .info()
            .map(|i| (u32::from(i.width), u32::from(i.height))),
        Some((width, height))
    );
    assert_eq!(pixels.len(), (width * height) as usize);
    Ok(pixels)
}

#[derive(Default)]
struct GraySink {
    pixels: Vec<u8>,
    width: u32,
    height: u32,
    admitted: bool,
    finished: bool,
    native: bool,
    row_limit: Option<NonZeroU32>,
}

impl DecodeRowSink for GraySink {
    fn begin_deferred_color(
        &mut self,
        width: u32,
        height: u32,
        delivery: DeferredColorDelivery,
        _: PixelFormat,
        info: &ImageInfo,
    ) -> Result<bool, SinkError> {
        assert!(!self.admitted);
        if self.native {
            assert_eq!(delivery, DeferredColorDelivery::NativePlanar);
        }
        assert_eq!((width, height), (info.width, info.height));
        self.width = width;
        self.height = height;
        self.admitted = true;
        Ok(true)
    }

    fn finish_deferred_color(
        &mut self,
        output: &OutputInfo,
        info: &ImageInfo,
    ) -> Result<(), SinkError> {
        assert!(!self.finished);
        assert_eq!((output.width, output.height), (self.width, self.height));
        assert_eq!((info.width, info.height), (self.width, self.height));
        assert_eq!(self.pixels.len(), (self.width * self.height) as usize);
        self.finished = true;
        Ok(())
    }

    fn begin(&mut self, _: u32, _: u32, _: PixelFormat) -> Result<(), SinkError> {
        panic!("this sequential input requires deferred color admission")
    }

    fn max_buffer_rows(&self) -> NonZeroU32 {
        self.row_limit.unwrap_or(NonZeroU32::new(64).unwrap())
    }

    fn provide_next_buffer(
        &mut self,
        _: RowStrip,
        _: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        panic!("this sink does not lend buffers")
    }

    fn push_rows(&mut self, meta: BatchMeta, view: PixelView<'_>) -> Result<(), SinkError> {
        assert!(self.admitted && !self.finished && !self.native);
        assert_eq!(meta.y * self.width, self.pixels.len() as u32);
        assert_eq!(view.format().layout().bytes_per_pixel(), 1);
        assert_eq!(view.width(), self.width);
        for row in 0..view.height() {
            self.pixels.extend_from_slice(view.row(row));
        }
        Ok(())
    }

    fn push_strip(&mut self, meta: BatchMeta, strip: Strip<'_>) -> Result<(), SinkError> {
        assert!(self.admitted && !self.finished && self.native);
        assert_eq!(meta.y * self.width, self.pixels.len() as u32);
        let view = strip.into_planar_view().ok_or("expected planar strip")?;
        assert_eq!(view.planes().len(), 1);
        let y = view.plane_by_role(PlaneRole::Y).expect("native gray Y");
        assert_eq!(y.width(), self.width);
        for row in 0..y.height() {
            self.pixels.extend_from_slice(y.row(row));
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), SinkError> {
        panic!("this sequential input requires deferred color completion")
    }
}

fn decoder(native: bool) -> Result<JpegIncrementalDecoder, Error> {
    let mut config = JpegDecoderConfig::new();
    *config.inner_mut() = config.inner().clone().num_threads(1);
    let job = config
        .job()
        .with_limits(ResourceLimits::none().with_max_memory(8 * 1024 * 1024))
        .with_orientation(OrientationHint::Preserve);
    if native {
        Ok(job.into_incremental_decoder(&[])?.with_native_planar()?)
    } else {
        Ok(job.into_incremental_decoder(&[PixelFormat::GRAY8_SRGB])?)
    }
}

#[test]
fn residual_native_reader_mode_and_scanline_refusals_preserve_rows() -> Result<(), Error> {
    let width = 16;
    let height = 16;
    let rgb: Vec<_> = (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                if (x / 8 + y / 8) % 2 == 0 {
                    [31, 80, 170]
                } else {
                    [190, 110, 55]
                }
            })
        })
        .collect();
    let make_jpeg = |config: EncoderConfig| {
        config
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .encode_bytes(&rgb, width, height, PixelLayout::Rgb8Srgb)
    };
    let jpeg = make_jpeg(EncoderConfig::ycbcr(90.0, ChromaSubsampling::None))?;
    let mut oracle = jpeg_decoder::Decoder::new(jpeg.as_slice());
    oracle.set_color_transform(jpeg_decoder::ColorTransform::None);
    let expected = oracle.decode()?;
    assert_eq!(expected.len(), (width * height * 3) as usize);
    let config = Decoder::new().num_threads(1);
    let mut reader = config
        .clone()
        .with_output(zenjpeg::decoder::Rows::NativeStrip)
        .scanline_reader(&jpeg)?;
    let mut row = vec![0xa5; (width * 3) as usize];
    let error = reader
        .read_rows_rgb8(imgref::ImgRefMut::new(&mut row, (width * 3) as usize, 1))
        .unwrap_err();
    assert!(
        matches!(error.kind(), ErrorKind::InvalidState { .. }),
        "{error}"
    );
    assert!(
        error
            .to_string()
            .contains("native planar mode requires native strip reads")
    );
    assert_eq!(reader.current_row(), 0);
    assert!(row.iter().all(|&b| b == 0xa5));
    let mut seen = 0;
    while let Some(planes) = reader.next_native_strip()? {
        for (component, role) in [PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr]
            .into_iter()
            .enumerate()
        {
            let p = planes.plane_by_role(role).unwrap();
            for y in 0..p.height() as usize {
                let start = ((seen + y) * 3 + component) * width as usize;
                assert_eq!(p.row(y as u32), &expected[start..start + width as usize]);
            }
        }
        seen += planes.height() as usize;
    }
    assert_eq!(seen, height as usize);

    let mut reader = config.scanline_reader(&jpeg)?;
    assert_eq!(
        reader.read_rows_rgb8(imgref::ImgRefMut::new(&mut row, (width * 3) as usize, 1))?,
        1
    );
    let first = row.clone();
    let error = reader.next_native_strip().unwrap_err();
    assert!(
        matches!(error.kind(), ErrorKind::InvalidState { .. }),
        "{error}"
    );
    assert_eq!(reader.current_row(), 1);
    assert_eq!(row, first);

    let rgb_jpeg = make_jpeg(EncoderConfig::rgb(90.0))?;
    let mut independent = jpeg_decoder::Decoder::new(rgb_jpeg.as_slice());
    assert_eq!(independent.decode()?.len(), rgb.len());
    let reader = config.clone().scanline_reader(&rgb_jpeg)?;
    let error = config
        .with_output(zenjpeg::decoder::Rows::NativeStrip)
        .scanline_reader(&rgb_jpeg)
        .err()
        .unwrap();
    assert!(
        matches!(error.kind(), ErrorKind::UnsupportedFeature { .. }),
        "{error}"
    );
    assert_eq!(reader.current_row(), 0);
    Ok(())
}

#[test]
fn residual_native_serial_gray_restart_and_strict_restart_error() -> Result<(), Error> {
    let jpeg = gray_restart_fixture()?;
    let expected = independent_gray(&jpeg, GRAY_WIDTH, GRAY_HEIGHT)?;
    let restarts = restart_offsets(&jpeg);
    assert_eq!(restarts.len(), 37);
    let mut reader = Decoder::new()
        .num_threads(1)
        .with_output(zenjpeg::decoder::Rows::NativeStrip)
        .scanline_reader(&jpeg)?;
    let mut seen = Vec::new();
    while let Some(planes) = reader.next_native_strip()? {
        let y = planes.plane_by_role(PlaneRole::Y).unwrap();
        for row in 0..y.height() {
            seen.extend_from_slice(y.row(row));
        }
    }
    assert_eq!(seen, expected);

    let mut malformed = jpeg.clone();
    malformed[restarts[0] + 1] = 0xd4;
    let mut reader = Decoder::new()
        .num_threads(1)
        .strictness(zenjpeg::decoder::Strictness::Strict)
        .with_output(zenjpeg::decoder::Rows::NativeStrip)
        .scanline_reader(&malformed)?;
    let first = reader.next_native_strip()?.expect("first restart segment");
    let y = first.plane_by_role(PlaneRole::Y).unwrap();
    for row in 0..y.height() {
        let start = (row * GRAY_WIDTH) as usize;
        assert_eq!(y.row(row), &expected[start..start + GRAY_WIDTH as usize]);
    }
    let error = reader
        .next_native_strip()
        .expect_err("wrong restart number");
    assert!(
        matches!(error.kind(), ErrorKind::InvalidJpegData { .. }),
        "{error}"
    );
    assert!(
        error.to_string().to_ascii_lowercase().contains("restart"),
        "{error}"
    );
    assert_eq!(reader.current_row(), 8);
    Ok(())
}

fn restart_offsets(jpeg: &[u8]) -> Vec<usize> {
    let sos = marker::iter(jpeg)
        .find(|m| m.kind == MarkerKind::Sos)
        .unwrap();
    let start = sos.offset + 4 + sos.payload.len();
    jpeg[start..]
        .windows(2)
        .enumerate()
        .filter_map(|(index, pair)| {
            (pair[0] == 0xff && (0xd0..=0xd7).contains(&pair[1])).then_some(start + index)
        })
        .collect()
}

fn drive_prefix(
    d: &mut JpegIncrementalDecoder,
    sink: &mut GraySink,
    jpeg: &[u8],
    end: usize,
    pos: &mut usize,
    known_length: bool,
) -> Result<Option<OutputInfo>, StepError<whereat::At<zencodec::CodecError>>> {
    for _ in 0..=end + 256 {
        let mut input = Input::new(*pos as u64, &jpeg[*pos..end]);
        if known_length {
            input = input.with_total_len(end as u64);
        }
        let progress = d.step(input, sink, None)?;
        assert!(progress.consumed <= end - *pos);
        *pos += progress.consumed;
        if let Event::Done(output) = progress.event {
            assert_eq!(*pos, end);
            return Ok(Some(output));
        }
        if progress.consumed == 0 && *pos == end && matches!(progress.event, Event::Need) {
            return Ok(None);
        }
    }
    panic!("finite JPEG schedule did not make terminal progress")
}

#[test]
fn residual_native_serial_step_reaches_completion_with_exact_y() -> Result<(), Error> {
    let jpeg = gray_restart_fixture()?;
    let expected = independent_gray(&jpeg, GRAY_WIDTH, GRAY_HEIGHT)?;
    let mut d = decoder(true)?;
    let mut sink = GraySink {
        native: true,
        ..GraySink::default()
    };
    let mut pos = 0;
    assert!(jpeg.ends_with(&[0xff, 0xd9]));
    let scan_end = jpeg.len() - 2;
    assert!(drive_prefix(&mut d, &mut sink, &jpeg, scan_end, &mut pos, false)?.is_none());
    let rows_before_marker = sink.pixels.len() / GRAY_WIDTH as usize;
    assert_eq!(sink.pixels, expected[..sink.pixels.len()]);
    assert!(drive_prefix(&mut d, &mut sink, &jpeg, scan_end + 1, &mut pos, false)?.is_none());
    let rows_after_ff = sink.pixels.len() / GRAY_WIDTH as usize;
    assert_eq!(sink.pixels, expected[..sink.pixels.len()]);
    assert!(!sink.finished);
    println!("native rows before EOI: {rows_before_marker}, after FF: {rows_after_ff}");
    let output = drive_prefix(&mut d, &mut sink, &jpeg, jpeg.len(), &mut pos, true)?
        .expect("all declared bytes reach Done");
    assert_eq!((output.width, output.height), (GRAY_WIDTH, GRAY_HEIGHT));
    assert_eq!(d.last_decode_workers(), 1);
    assert!(sink.admitted && sink.finished);
    assert_eq!(sink.pixels, expected);
    Ok(())
}

#[test]
fn residual_native_stop_inside_serial_and_final_metadata_reads() -> Result<(), Error> {
    use enough::{Stop, StopReason};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct StopAt {
        checks: Arc<AtomicUsize>,
        at: usize,
        reason: StopReason,
    }
    impl Stop for StopAt {
        fn check(&self) -> Result<(), StopReason> {
            if self.checks.fetch_add(1, Ordering::Relaxed) + 1 >= self.at {
                Err(self.reason)
            } else {
                Ok(())
            }
        }
    }

    let jpeg = gray_restart_fixture()?;
    let expected = independent_gray(&jpeg, GRAY_WIDTH, GRAY_HEIGHT)?;
    let second_scan_start = restart_offsets(&jpeg)[0] + 2;
    for final_metadata in [false, true] {
        for reason in [StopReason::Cancelled, StopReason::TimedOut] {
            let mut decoder = decoder(true)?;
            let mut sink = GraySink {
                native: true,
                ..GraySink::default()
            };
            let mut pos = 0;
            if final_metadata {
                for _ in 0..=jpeg.len() {
                    let progress = decoder.step(
                        Input::new(pos as u64, &jpeg[pos..]).with_total_len(jpeg.len() as u64),
                        &mut sink,
                        None,
                    )?;
                    assert!(!matches!(progress.event, Event::Done(_)));
                    pos += progress.consumed;
                    if sink.pixels.len() == expected.len() {
                        assert!(matches!(progress.event, Event::Rows { .. }));
                        break;
                    }
                }
                assert_eq!(pos, jpeg.len());
                assert_eq!(sink.pixels, expected);
            } else {
                assert!(
                    drive_prefix(
                        &mut decoder,
                        &mut sink,
                        &jpeg,
                        second_scan_start,
                        &mut pos,
                        false
                    )?
                    .is_none()
                );
                assert_eq!(sink.pixels.len(), (GRAY_WIDTH * 8) as usize);
                assert_eq!(sink.pixels, expected[..sink.pixels.len()]);
            }
            assert!(sink.admitted && !sink.finished);
            let published = sink.pixels.len();
            let checks = Arc::new(AtomicUsize::new(0));
            // Finalizing checks entry, the finished row reader and the delivery boundary
            // before walking metadata.
            // The serial path also checks the pending MCU and incoming chunk before decoding it.
            let at = if final_metadata { 4 } else { 5 };
            let pulse = zencodec::how_far::StopOnly::new(StopAt {
                checks: checks.clone(),
                at,
                reason,
            });
            let error = decoder
                .step(
                    Input::new(pos as u64, &jpeg[pos..]).with_total_len(jpeg.len() as u64),
                    &mut sink,
                    Some(&pulse),
                )
                .unwrap_err();
            assert!(
                matches!(error, StepError::Cancelled(actual) if actual == reason),
                "{error:?}"
            );
            assert_eq!(checks.load(Ordering::Relaxed), at);
            assert_eq!(sink.pixels.len(), published);
            assert!(!sink.finished);
            assert!(matches!(
                decoder.step(Input::new(pos as u64, &[]), &mut sink, None),
                Err(StepError::Finished)
            ));
        }
    }
    Ok(())
}

#[test]
fn residual_incremental_compacts_entropy_and_waits_for_eoi() -> Result<(), Error> {
    let (width, height) = (383, 337);
    let mut state = 0x91b0_32abu32;
    let gray: Vec<_> = (0..width * height)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .collect();
    let jpeg = EncoderConfig::grayscale(95.0)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .encode_record(false)
        .encode_bytes(&gray, width, height, PixelLayout::Gray8Srgb)?;
    let sos = marker::iter(&jpeg)
        .find(|m| m.kind == MarkerKind::Sos)
        .unwrap();
    assert!(jpeg.len() - sos.offset > 2 * 32768);
    let _ = independent_gray(&jpeg, width, height)?;
    assert!(jpeg.ends_with(&[0xff, 0xd9]));

    let mut scanline = Decoder::new()
        .num_threads(1)
        .with_output(zenjpeg::decoder::Rows::Gray8)
        .scanline_reader(&jpeg)?;
    let mut expected = vec![0; (width * height) as usize];
    assert_eq!(
        scanline.read_rows_gray8(imgref::ImgRefMut::new(
            &mut expected,
            width as usize,
            height as usize,
        ))?,
        height as usize
    );
    let mut d = decoder(false)?;
    let mut sink = GraySink::default();
    let mut pos = 0;
    let scan_end = jpeg.len() - 2;
    // Feed entropy in a long contiguous window. The incremental reader still
    // caps each accept step, so completed strips leave an unread entropy tail.
    assert!(drive_prefix(&mut d, &mut sink, &jpeg, scan_end, &mut pos, false)?.is_none());
    assert_eq!(pos, scan_end);
    assert!(sink.admitted && !sink.finished);
    assert_eq!(sink.pixels, expected[..sink.pixels.len()]);
    assert!(drive_prefix(&mut d, &mut sink, &jpeg, scan_end + 1, &mut pos, false)?.is_none());
    assert_eq!(pos, scan_end + 1);
    assert!(!sink.finished);
    let output = drive_prefix(&mut d, &mut sink, &jpeg, jpeg.len(), &mut pos, true)?
        .expect("only complete EOI publishes Done");
    assert_eq!((output.width, output.height), (width, height));
    assert!(sink.finished);
    assert_eq!(sink.pixels, expected);

    let mut truncated = decoder(false)?;
    let mut sink = GraySink::default();
    let error = drive_prefix(&mut truncated, &mut sink, &jpeg, scan_end, &mut 0, true)
        .expect_err("declared EOF without EOI must be a codec error");
    assert!(
        matches!(error, StepError::Codec(ref cause)
        if cause.category() == zencodec::ErrorCategory::Image(zencodec::errors::ImageError::UnexpectedEof)),
        "{error:?}"
    );
    assert!(!sink.finished);
    assert_eq!(sink.pixels, expected[..sink.pixels.len()]);
    Ok(())
}

#[test]
fn residual_restart_reservation_is_fallible_before_first_row() -> Result<(), Error> {
    let jpeg = gray_restart_fixture()?;
    assert_eq!(restart_offsets(&jpeg).len(), 37);
    let mut d = decoder(true)?;
    let mut sink = GraySink {
        native: true,
        ..GraySink::default()
    };
    let mut pos = 0;
    let result = drive_prefix(&mut d, &mut sink, &jpeg, jpeg.len(), &mut pos, true);
    if let Ok(locus) = std::env::var("ZENJPEG_RESERVATION_WITNESS") {
        let context = match locus.as_str() {
            "restart-markers" => "restart markers",
            "restart-scratch" => "restart scan scratch",
            _ => panic!("unknown allocation witness {locus}"),
        };
        let error = result.expect_err("targeted reserve must return allocation failure");
        assert!(
            matches!(&error, StepError::Codec(cause)
            if cause.category() == zencodec::ErrorCategory::Resource(zencodec::errors::ResourceError::OutOfMemory)
                && cause.to_string().contains(context)),
            "{error:?}"
        );
        assert!(sink.pixels.is_empty());
        assert!(!sink.finished);
    } else {
        assert!(result?.is_some());
        assert!(sink.finished);
        assert_eq!(
            sink.pixels,
            independent_gray(&jpeg, GRAY_WIDTH, GRAY_HEIGHT)?
        );
    }
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn packed_wave_reserves_scratch_at_construction() -> Result<(), Error> {
    use zenjpeg::decoder::{ChromaUpsampling, IdctMethod, Output, Reconstruction};

    // 33 MCU columns of 4:2:2 need a 33 * 8 * 8 * 2 byte chroma strip.
    let (width, height) = (513, 257);
    let input: Vec<u8> = (0..width * height * 3)
        .map(|i| (i * 7 % 251) as u8)
        .collect();
    let jpeg = EncoderConfig::ycbcr(90., ChromaSubsampling::HalfHorizontal)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .restart_mcu_rows_exact(1)
        .encode_bytes(&input, width, height, PixelLayout::Rgb8Srgb)?;
    let config = Decoder::new()
        .chroma_upsampling(ChromaUpsampling::NearestNeighbor)
        .with_output(Output::Bounded {
            format: PixelFormat::RGB8_SRGB,
            via: Reconstruction::Integer(IdctMethod::Libjpeg),
        });
    let reader = config.clone().num_threads(2).scanline_reader(&jpeg);
    if let Ok(locus) = std::env::var("ZENJPEG_RESERVATION_WITNESS") {
        assert_eq!(locus, "packed-wave-scratch");
        let Err(error) = reader else {
            panic!("packed reader did not reserve worker scratch during construction")
        };
        assert_eq!(
            error.kind(),
            &ErrorKind::AllocationFailed {
                bytes: 4_224,
                context: "native worker scratch",
            }
        );
        return Ok(());
    }

    let mut parallel = reader?;
    let mut serial = config.num_threads(1).scanline_reader(&jpeg)?;
    let stride = width as usize * 3;
    let mut got = vec![0; input.len()];
    let mut want = vec![0; input.len()];
    for (reader, dst) in [(&mut parallel, &mut got), (&mut serial, &mut want)] {
        assert_eq!(
            reader.read_rows_rgb8(imgref::ImgRefMut::new(dst, stride, height as usize))?,
            height as usize
        );
    }
    assert!(got == want, "packed and serial RGB samples differ");
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn residual_native_decoder_reservations_are_fallible_before_output() -> Result<(), Error> {
    let (width, height) = (263u32, 256u32);
    let input = vec![128; (width * height) as usize];
    let jpeg = EncoderConfig::grayscale(94.0)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .restart_mcu_rows_exact(1)
        .encode_record(false)
        .encode_bytes(&input, width, height, PixelLayout::Gray8Srgb)?;
    let locus = std::env::var("ZENJPEG_RESERVATION_WITNESS").ok();
    assert!(locus.as_deref().is_none_or(|value| matches!(
        value,
        "native-strip" | "native-batch" | "native-tls" | "native-wave-workers"
    )));
    let stride = width as usize;
    let strip_bytes = stride * 8;

    if locus.as_deref().is_none_or(|locus| locus == "native-strip") {
        let mut reader = Decoder::new()
            .num_threads(1)
            .with_output(zenjpeg::decoder::Rows::NativeStrip)
            .scanline_reader(&jpeg)?;
        let strip = reader.next_native_strip();
        if locus.is_some() {
            assert_eq!(
                strip.expect_err("strip allocation failure").kind(),
                &ErrorKind::AllocationFailed {
                    bytes: strip_bytes,
                    context: "native planar strip"
                }
            );
            assert_eq!(reader.current_row(), 0);
        } else {
            let planes = strip?.expect("first strip");
            let y = planes.plane_by_role(PlaneRole::Y).unwrap();
            assert_eq!((y.width(), y.height()), (width, 8));
            for row in 0..8 {
                assert_eq!(y.row(row), &input[..stride]);
            }
        }
    }

    if locus.as_deref().is_none_or(|locus| locus == "native-tls") {
        let mut reader = Decoder::new()
            .num_threads(2)
            .with_output(zenjpeg::decoder::Rows::NativeI16)
            .scanline_reader(&jpeg)?;
        let mut destination = vec![i16::MIN; (stride + 1) * 8];
        let result =
            reader.read_rows_ycbcr_native_i16(&mut destination, stride + 1, &mut [], &mut [], 0, 1);
        if locus.is_some() {
            let error = result.unwrap_err();
            assert!(
                matches!(
                    error.kind(),
                    ErrorKind::AllocationFailed {
                        bytes: 4_224,
                        context: "native worker scratch"
                    }
                ),
                "{error}"
            );
            assert_eq!(reader.current_row(), 0);
            assert!(destination.iter().all(|&value| value == i16::MIN));
        } else {
            assert_eq!(result?, (8, 0));
            let mut serial = Decoder::new()
                .num_threads(1)
                .with_output(zenjpeg::decoder::Rows::NativeI16)
                .scanline_reader(&jpeg)?;
            let mut expected = vec![i16::MIN; destination.len()];
            assert_eq!(
                serial.read_rows_ycbcr_native_i16(
                    &mut expected,
                    stride + 1,
                    &mut [],
                    &mut [],
                    0,
                    1
                )?,
                (8, 0)
            );
            assert_eq!(destination, expected);
        }
    }

    for (case, threads, context) in [
        ("native-batch", 1, "native batch"),
        ("native-wave-workers", 53, "native workers"),
    ] {
        if locus.as_deref().is_some_and(|locus| locus != case) {
            continue;
        }
        let mut decoder = decoder(true)?.with_stream_threads(
            zenjpeg::StreamThreadConfig::new(threads).with_single_thread_bytes_per_sec(f64::MAX),
        )?;
        let mut sink = GraySink {
            native: true,
            row_limit: NonZeroU32::new(height),
            ..GraySink::default()
        };
        let mut offset = 0;
        let result = drive_prefix(
            &mut decoder,
            &mut sink,
            &jpeg,
            jpeg.len(),
            &mut offset,
            true,
        );
        if locus.is_some() {
            let error = result.unwrap_err();
            assert!(
                matches!(&error, StepError::Codec(cause)
                    if matches!(zencodec::find_cause::<ErrorKind>(cause),
                        Some(ErrorKind::AllocationFailed { context: actual_context, .. })
                        if *actual_context == context)),
                "{error:?}"
            );
            assert!(sink.admitted);
            assert!(sink.pixels.is_empty());
            assert!(!sink.finished);
            assert!(matches!(
                decoder.step(Input::new(0, &[]), &mut sink, None),
                Err(StepError::Finished)
            ));
        } else {
            assert!(result?.is_some() && sink.finished);
            assert_eq!(sink.pixels, independent_gray(&jpeg, width, height)?);
        }
    }
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn residual_native_encode_workers_report_reservation_and_missing_entropic_symbol()
-> Result<(), Error> {
    use zencodec::encode::{EncodeDeclaration, EncodeJob, EncoderConfig as _, RowEncoder};
    use zenjpeg::huffman::optimize::{HuffmanTableSet, OptimizedTable};
    use zenpixels::{
        ColorSpace, MatrixCoefficients, PlanarBuf, PlaneFormat, SampleType, SignalRange,
    };

    let (width, height) = (17, 336);
    let mut planes = PlanarBuf::new_zeroed(
        width,
        height,
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
        ],
        zenpixels::RowAlign::Tight,
    )?
    .with_color(ColorSpace::SRGB)
    .with_matrix_coefficients(MatrixCoefficients::BT601)
    .with_range_override(SignalRange::Full);
    for index in 0..3 {
        let mut plane = planes.planes_mut()[index].as_view_mut();
        for y in 0..plane.height() {
            plane.row_mut(y).fill(128);
        }
    }
    let strips = (0..height)
        .step_by(16)
        .map(|y| planes.as_view().sub_rows(y, 16))
        .collect::<Result<Vec<_>, _>>()?;
    let declaration = EncodeDeclaration::new(width, height, PixelFormat::RGB8_SRGB);
    let make_encoder = |tables| {
        let mut config = zenjpeg::JpegEncoderConfig::new();
        *config.inner_mut() = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
            .progressive(false)
            .restart_mcu_rows_exact(1)
            .trellis(zenjpeg::encoder::TrellisConfig::disabled())
            .custom_huffman_tables(tables);
        config.job().row_encoder(&declaration)
    };
    let full = HuffmanTableSet::from_standard()?;
    let mut encoder = make_encoder(full.clone())?;
    let before = encoder.pending_output().to_vec();
    let result = encoder.push_planar_batch(&strips, 17);
    if std::env::var("ZENJPEG_RESERVATION_WITNESS").as_deref() == Ok("entropy-workers") {
        let error = result.unwrap_err();
        assert_eq!(encoder.last_stream_workers(), 17);
        assert!(
            matches!(
                zencodec::find_cause::<ErrorKind>(&error),
                Some(ErrorKind::AllocationFailed {
                    context: "entropy workers",
                    ..
                })
            ),
            "{error}"
        );
        assert_eq!(encoder.pending_output(), before);
    } else {
        result?;
        assert_eq!(encoder.last_stream_workers(), 17);
        let output = encoder.finish()?;
        let mut oracle = jpeg_decoder::Decoder::new(output.data());
        assert_eq!(oracle.decode()?, vec![128; (width * height * 3) as usize]);
        let info = oracle.info().unwrap();
        assert_eq!(
            (u32::from(info.width), u32::from(info.height)),
            (width, height)
        );

        // A valid one-code table with no EOB. The flat luma blocks need EOB
        // in the first complete restart segment handled by a worker.
        let mut short = full;
        let mut counts = [0; 16];
        counts[0] = 1;
        short.ac_luma = OptimizedTable::from_bits_values(counts, vec![1])?;
        let mut encoder = make_encoder(short)?;
        let before = encoder.pending_output().to_vec();
        let error = encoder.push_planar_batch(&strips, 17).unwrap_err();
        assert_eq!(encoder.last_stream_workers(), 17);
        assert!(
            matches!(
                zencodec::find_cause::<ErrorKind>(&error),
                Some(ErrorKind::InvalidConfig(reason)) if reason == "Huffman AC table has no code for EOB (0x00)"
            ),
            "{error}"
        );
        assert_eq!(encoder.pending_output(), before);
        assert!(!marker::iter(encoder.pending_output()).any(|span| span.kind == MarkerKind::Eoi));
    }
    Ok(())
}

#[test]
fn residual_icc_reservations_are_fallible_before_output() -> Result<(), Error> {
    use zenpixels_convert::icc_profiles::SynthesizedIcc;

    let SynthesizedIcc::Profile(profile) =
        SynthesizedIcc::for_cicp(zencodec::Cicp::new(12, 13, 0, true))
    else {
        panic!("expected an actual profile");
    };
    let mut profile = profile.into_owned();
    let profile_len = 65_492usize;
    profile.resize(profile_len, 0);
    profile[..4].copy_from_slice(&(profile_len as u32).to_be_bytes());
    let cfg = EncoderConfig::ycbcr(91.0, ChromaSubsampling::None)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .encode_record(false);
    let pixels = [103u8; 16 * 16 * 3];
    let untagged = cfg.encode_bytes(&pixels, 16, 16, PixelLayout::Rgb8Srgb)?;
    let framed = profile_len + 18;
    println!("ICC allocation sizes: {framed} {}", untagged.len() + framed);
    let mut encoder = cfg
        .request()
        .icc_profile_owned(profile.clone())
        .encode_from_bytes(16, 16, PixelLayout::Rgb8Srgb)?;
    encoder.push_packed(&pixels, enough::Unstoppable)?;
    let result = encoder.finish();
    if let Ok(locus) = std::env::var("ZENJPEG_RESERVATION_WITNESS") {
        let expected = match locus.as_str() {
            "icc-markers" => ErrorKind::AllocationFailed {
                bytes: framed,
                context: "ICC APP2 markers",
            },
            "icc-output" => ErrorKind::AllocationFailed {
                bytes: untagged.len() + framed,
                context: "JPEG with ICC APP2 markers",
            },
            _ => panic!("unknown allocation witness {locus}"),
        };
        assert_eq!(result.unwrap_err().kind(), &expected);
    } else {
        let jpeg = result?;
        let mut actual = jpeg_decoder::Decoder::new(jpeg.as_slice());
        let mut expected = jpeg_decoder::Decoder::new(untagged.as_slice());
        assert_eq!(actual.decode()?, expected.decode()?);
        assert_eq!(actual.icc_profile().as_deref(), Some(profile.as_slice()));
        assert_eq!(jpeg.len(), untagged.len() + framed);
    }
    Ok(())
}

#[cfg(feature = "extended-jpeg")]
#[test]
fn residual_native_reader_refuses_twelve_bit_without_consuming_samples() -> Result<(), Error> {
    // A legal extended-sequential 8×8 gray MCU with zero DC/AC coefficients.
    // The single-bit DC zero and AC EOB symbols leave six 1-bit padding bits.
    let mut jpeg = vec![0xff, 0xd8];
    let mut q = [1; 65];
    q[0] = 0;
    let mut huffman = [0; 36];
    huffman[1] = 1;
    huffman[18] = 0x10;
    huffman[19] = 1;
    for (code, payload) in [
        (0xdb, q.as_slice()),
        (0xc1, &[12, 0, 8, 0, 8, 1, 1, 0x11, 0]),
        (0xc4, &huffman),
        (0xda, &[1, 1, 0, 0, 63, 0]),
    ] {
        jpeg.extend_from_slice(&[0xff, code]);
        jpeg.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        jpeg.extend_from_slice(payload);
    }
    jpeg.extend_from_slice(&[0x3f, 0xff, 0xd9]);

    let mut reader = Decoder::new()
        .num_threads(1)
        .with_output(zenjpeg::decoder::Rows::Components16)
        .scanline_reader(&jpeg)?;
    let error = Decoder::new()
        .with_output(zenjpeg::decoder::Rows::NativeStrip)
        .scanline_reader(&jpeg)
        .err()
        .unwrap();
    assert!(
        matches!(error.kind(), ErrorKind::UnsupportedFeature { .. }),
        "{error}"
    );
    assert_eq!(reader.current_row(), 0);
    let mut rows = [[0u16; 1]; 8 * 8];
    assert_eq!(
        reader.read_rows_components16(imgref::ImgRefMut::new(&mut rows, 8, 8))?,
        8
    );
    assert_eq!(rows, [[2048]; 8 * 8]);
    Ok(())
}
