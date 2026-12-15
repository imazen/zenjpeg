//! Placement and fixtures adapted from zencodec jpeg-policy-validation at aaf16692.
use zencodec::encode::EncoderConfig;
use zenjpeg::JpegEncoderConfig;
use zenjpeg::container::{MarkerKind, marker};
use zenpixels::PixelView;

pub const WIDTH: u32 = 97;
pub const HEIGHT: u32 = 65;
pub const STRIDE: usize = WIDTH as usize * 3 + 21;
pub const PRIVATE: &[u8] = b"PRIVATE-fixture@example.test";

pub fn raw() -> Vec<u8> {
    let mut bytes = vec![0xa5; STRIDE * HEIGHT as usize];
    let mut state = 0x12345678u32;
    for y in 0..HEIGHT as usize {
        for b in &mut bytes[y * STRIDE..y * STRIDE + WIDTH as usize * 3] {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *b = state as u8;
        }
    }
    bytes
}
pub fn pixels(bytes: &[u8]) -> PixelView<'_> {
    PixelView::new(bytes, WIDTH, HEIGHT, STRIDE, &zenpixels::formats::RGB8_SRGB).unwrap()
}
pub fn config(progressive: bool, optimized: bool) -> JpegEncoderConfig {
    JpegEncoderConfig::new()
        .with_calibrated_quality(87.0)
        .with_progressive(progressive)
        .with_huffman(optimized)
}
pub fn base(progressive: bool) -> Vec<u8> {
    config(progressive, true)
        .encode(pixels(&raw()))
        .unwrap()
        .data()
        .to_vec()
}
pub fn profile() -> Vec<u8> {
    use zenpixels_convert::icc_profiles::SynthesizedIcc;
    match SynthesizedIcc::for_cicp(zencodec::Cicp::new(12, 13, 0, true)) {
        SynthesizedIcc::Profile(bytes) => bytes.into_owned(),
        other => panic!("expected an actual Display P3 profile: {other:?}"),
    }
}

// Fixture framing follows zenjpeg tests/metadata_rewrite.rs at a2a128ab. Parsing,
// encoding and rewriting are delegated to existing implementations below.
pub fn segment(marker: u8, payload: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0xff, marker];
    bytes.extend_from_slice(&u16::try_from(payload.len() + 2).unwrap().to_be_bytes());
    bytes.extend_from_slice(payload);
    bytes
}
pub fn icc_part(profile: &[u8], part: u8, total: u8) -> Vec<u8> {
    let mut payload = b"ICC_PROFILE\0".to_vec();
    payload.extend_from_slice(&[part, total]);
    payload.extend_from_slice(profile);
    segment(0xe2, &payload)
}
pub fn descriptive() -> Vec<u8> {
    let mut exif = zenmeta::exif::Exif::new(zenmeta::exif::TextEncoding::Ascii);
    exif.set_orientation(zencodec::Orientation::Rotate90);
    exif.set_artist(core::str::from_utf8(PRIVATE).unwrap());
    let tiff = exif.to_bytes();
    let mut payload = b"Exif\0\0".to_vec();
    payload.extend_from_slice(&tiff);
    let mut bytes = segment(0xe1, &payload);
    let mut xmp = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
    xmp.extend_from_slice(b"<x xmlns='urn:private'>PRIVATE-fixture@example.test</x>");
    bytes.extend(segment(0xe1, &xmp));
    bytes.extend(segment(0xfe, PRIVATE));
    bytes
}
#[derive(Clone, Copy, Debug)]
pub enum Placement {
    Header,
    AfterFirstScan,
    BeforeEoi,
    SplitIcc,
}
pub fn fixture(progressive: bool, placement: Placement) -> Vec<u8> {
    let jpeg = base(progressive);
    let spans: Vec<_> = marker::iter(&jpeg).collect();
    let first_scan = spans.iter().find(|s| s.kind == MarkerKind::Sos).unwrap();
    let eoi = spans
        .iter()
        .find(|s| s.kind == MarkerKind::Eoi)
        .unwrap()
        .offset;
    let profile = profile();
    let mid = profile.len() / 2;
    let first = icc_part(&profile[..mid], 1, 2);
    let second = icc_part(&profile[mid..], 2, 2);
    let insertion = match placement {
        Placement::Header => 2,
        Placement::AfterFirstScan | Placement::SplitIcc => first_scan.offset + first_scan.length,
        Placement::BeforeEoi => eoi,
    };
    let mut out = Vec::new();
    if matches!(placement, Placement::SplitIcc) {
        out.extend_from_slice(&jpeg[..2]);
        out.extend(first);
        out.extend_from_slice(&jpeg[2..insertion]);
    } else {
        out.extend_from_slice(&jpeg[..insertion]);
        out.extend(first);
    }
    out.extend(second);
    out.extend(descriptive());
    out.extend_from_slice(&jpeg[insertion..]);
    out
}

use super::witnesses::{self, Error, TranscodeSink};
use std::borrow::Cow;
use zencodec::decode::{Decode, DecodeJob, DecoderConfig, Event, IncrementalDecode, Input};
use zencodec::helpers::WholeFileIncremental;
use zencodec::{Orientation, OrientationHint};
use zencodec_io::CollectSink;
use zenjpeg::JpegDecoderConfig;

fn decode_case(
    decoder: &mut impl IncrementalDecode<Error = zencodec::At<zencodec::CodecError>>,
    data: &[u8],
    unknown: bool,
    chunk: usize,
    sink: &mut CollectSink,
) -> Result<(zencodec::decode::OutputInfo, bool, usize), Error> {
    let mut early = false;
    let mut pos = 0;
    for _ in 0..data.len() + 512 {
        let end = (pos + chunk).min(data.len());
        let length = (!unknown || pos == data.len()).then_some(data.len() as u64);
        let progress = decoder
            .step(
                Input::new(pos as u64, &data[pos..end]).with_total_len_opt(length),
                sink,
                None,
            )
            .map_err(|e| format!("{e:?}"))?;
        pos += progress.consumed;
        match progress.event {
            Event::Rows { .. } => early |= pos < data.len() || length.is_none(),
            Event::Done(output) => return Ok((output, early, pos)),
            _ => {}
        }
    }
    Err("fixture did not complete".into())
}

fn assert_pixels(
    sink: &CollectSink,
    output: &zencodec::decode::OutputInfo,
    expected: &zencodec::decode::DecodeOutput,
) {
    let view = sink.as_pixel_view().unwrap();
    assert_eq!(
        (output.width, output.height),
        (expected.pixels().width(), expected.pixels().height())
    );
    assert_eq!(&output.native_format, expected.pixels().format());
    assert_eq!(view.format(), expected.pixels().format());
    for y in 0..view.height() {
        assert_eq!(view.row(y), expected.pixels().row(y));
    }
}

#[test]
fn complete_and_deferred_color_match_all_38_delivery_cases() -> Result<(), Error> {
    let mut count = 0;
    for progressive in [false, true] {
        for placement in [
            Placement::Header,
            Placement::AfterFirstScan,
            Placement::BeforeEoi,
            Placement::SplitIcc,
        ] {
            let data = fixture(progressive, placement);
            for orient in [OrientationHint::Preserve, OrientationHint::Correct] {
                let job = || JpegDecoderConfig::new().job().with_orientation(orient);
                let reference = job().decoder(Cow::Borrowed(&data), &[])?.decode()?;
                let mut push = CollectSink::new();
                let push_output = job().push_decoder(Cow::Borrowed(&data), &mut push, &[])?;
                assert_pixels(&push, &push_output, &reference);
                assert_eq!(
                    push_output.orientation_applied,
                    if orient == OrientationHint::Correct {
                        Orientation::Rotate90
                    } else {
                        Orientation::Identity
                    }
                );

                for whole in [false, true] {
                    let mut sink = CollectSink::new();
                    let (output, early, pos) = if whole {
                        let (output, _) = zencodec_io::drive_from_slice(
                            &mut WholeFileIncremental::new(job(), &[]),
                            &data,
                            &mut sink,
                            None,
                            7,
                        )?;
                        (output, false, data.len())
                    } else {
                        decode_case(
                            &mut job().into_incremental_decoder(&[])?,
                            &data,
                            false,
                            7,
                            &mut sink,
                        )?
                    };
                    assert_pixels(&sink, &output, &reference);
                    assert!(!early);
                    assert_eq!(pos, data.len());
                    assert_eq!(
                        output.orientation_applied,
                        if orient == OrientationHint::Correct {
                            Orientation::Rotate90
                        } else {
                            Orientation::Identity
                        }
                    );
                    count += 1;
                }
                if !progressive && orient == OrientationHint::Preserve {
                    let mut d = job().into_incremental_decoder(&[])?;
                    let mut sink = CollectSink::new().with_deferred_color()?;
                    let (out, early, _) = decode_case(&mut d, &data, false, 7, &mut sink)?;
                    assert!(early, "packed {placement:?}");
                    assert_pixels(&sink, &out, &reference);
                    assert_eq!(
                        d.info().unwrap().source_color.icc_profile,
                        reference.info().source_color.icc_profile
                    );
                    assert_eq!(
                        d.info().unwrap().embedded_metadata.exif,
                        reference.info().embedded_metadata.exif
                    );
                    assert_eq!(
                        d.info().unwrap().embedded_metadata.xmp,
                        reference.info().embedded_metadata.xmp
                    );
                }
            }
            if matches!(placement, Placement::BeforeEoi) {
                let job = || {
                    JpegDecoderConfig::new()
                        .job()
                        .with_orientation(OrientationHint::Preserve)
                };
                let reference = job().decoder(Cow::Borrowed(&data), &[])?.decode()?;
                for chunk in [1, 7, 4096] {
                    let mut sink = CollectSink::new();
                    let (out, early, pos) = decode_case(
                        &mut job().into_incremental_decoder(&[])?,
                        &data,
                        true,
                        chunk,
                        &mut sink,
                    )?;
                    assert_pixels(&sink, &out, &reference);
                    assert!(!early);
                    assert_eq!(pos, data.len());
                    count += 1;
                    if !progressive {
                        let mut sink = CollectSink::new().with_deferred_color()?;
                        let (out, early, pos) = decode_case(
                            &mut job().into_incremental_decoder(&[])?,
                            &data,
                            true,
                            chunk,
                            &mut sink,
                        )?;
                        assert_pixels(&sink, &out, &reference);
                        assert!(early);
                        assert_eq!(pos, data.len());
                    }
                }
            }
        }
    }
    assert_eq!(count, 38);
    Ok(())
}

fn primary_records() -> Vec<u8> {
    let profile = profile();
    let mut records = icc_part(&profile, 1, 1);
    let mut description = descriptive();
    // The original harness also carries an opaque COM. Header-bound
    // admission must refuse that obligation rather than drop it.
    description.truncate(description.len() - segment(0xfe, PRIVATE).len());
    records.extend_from_slice(&description);
    records
}

fn insert(input: &[u8], at: usize, markers: &[u8]) -> Vec<u8> {
    [&input[..at], markers, &input[at..]].concat()
}

fn native_transfer(input: &[u8], workers: usize, output: &mut Vec<u8>) -> Result<bool, Error> {
    let mut d = JpegDecoderConfig::new()
        .job()
        .with_orientation(OrientationHint::Preserve)
        .into_incremental_decoder(&[])?
        .with_native_planar()?
        .with_stream_threads(
            zenjpeg::StreamThreadConfig::new(workers).with_single_thread_bytes_per_sec(100.0),
        )?;
    d.observe_arrival(input.len(), std::time::Duration::from_millis(1));
    let mut sink = TranscodeSink::new(witnesses::config(
        82.0,
        zenjpeg::encoder::ChromaSubsampling::Quarter,
        1,
    ));
    let mut pos = 0;
    let mut early = false;
    for _ in 0..input.len() + 256 {
        let end = (pos + 997).min(input.len());
        let progress = d.step(Input::new(pos as u64, &input[pos..end]), &mut sink, None)?;
        pos += progress.consumed;
        early |= !sink.pending().is_empty() && pos < input.len();
        output.extend_from_slice(sink.pending());
        sink.consume(sink.pending().len());
        if let Event::Done(done) = progress.event {
            assert!(!sink.finished);
            assert_eq!(pos, input.len());
            sink.complete(&done)?;
            output.extend_from_slice(sink.pending());
            return Ok(early);
        }
        if progress.consumed == 0 && pos == input.len() && matches!(progress.event, Event::Need) {
            return Err("native transfer requested more after input".into());
        }
    }
    Err("native transfer did not complete".into())
}

#[test]
fn header_bound_native_preserves_primary_metadata_and_aborts_conflicts() -> Result<(), Error> {
    let input = witnesses::config(90.0, zenjpeg::encoder::ChromaSubsampling::Quarter, 1)
        .encode(pixels(&raw()))?
        .into_vec();
    let records = primary_records();
    let header = insert(&input, 2, &records);
    for (name, bytes) in [("absent", &input), ("header", &header)] {
        let mut serial = Vec::new();
        let mut batch = Vec::new();
        assert!(native_transfer(bytes, 1, &mut serial)?);
        assert!(native_transfer(bytes, 6, &mut batch)?);
        assert_eq!(serial, batch);
        witnesses::oracle(&serial, WIDTH, HEIGHT)?;
        let source = JpegDecoderConfig::new().job().probe_full(bytes)?;
        let result = JpegDecoderConfig::new().job().probe_full(&serial)?;
        assert_eq!(source.metadata(), result.metadata());
        if let Some(dir) = std::env::var_os("SEQ_HTTP_COLOR_ARTIFACTS") {
            let path = std::path::PathBuf::from(dir);
            std::fs::write(path.join(format!("{name}-input.jpg")), bytes)?;
            std::fs::write(path.join(format!("{name}-new.jpg")), &serial)?;
        }
    }
    let late = insert(&input, input.len() - 2, &records);
    let duplicate = insert(&header, header.len() - 2, &records);
    let malformed = insert(&input, input.len() - 2, &icc_part(&profile(), 2, 2));
    let incomplete_header = insert(&input, 2, &icc_part(&profile(), 1, 2));
    let late_exif_xmp = insert(
        &input,
        input.len() - 2,
        &records[icc_part(&profile(), 1, 1).len()..],
    );
    let opaque = insert(&input, 2, &segment(0xfe, b"opaque"));
    let icc = profile();
    let mid = icc.len() / 2;
    let split = insert(
        &insert(&input, input.len() - 2, &icc_part(&icc[mid..], 2, 2)),
        2,
        &icc_part(&icc[..mid], 1, 2),
    );
    for (name, bytes, emits) in [
        ("late", late, true),
        ("duplicate", duplicate, true),
        ("bad-icc", malformed, true),
        ("header-incomplete", incomplete_header, false),
        ("late-exif-xmp", late_exif_xmp, true),
        ("opaque", opaque, false),
        ("split", split, false),
    ] {
        let mut output = Vec::new();
        assert!(native_transfer(&bytes, 1, &mut output).is_err(), "{name}");
        assert_eq!(!output.is_empty(), emits, "{name}");
        assert!(!output.ends_with(&[0xff, 0xd9]), "{name}");
    }
    Ok(())
}

#[test]
fn header_bound_admission_preserves_caps_and_stop_reasons() -> Result<(), Error> {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use zencodec::encode::{EncodeDeclaration, EncodeJob};
    use zencodec::{CodecErrorExt, MetadataPolicy, ResourceLimits};

    struct Stop(Arc<AtomicBool>, enough::StopReason);
    impl enough::Stop for Stop {
        fn check(&self) -> Result<(), enough::StopReason> {
            if self.0.load(Ordering::Acquire) {
                Err(self.1)
            } else {
                Ok(())
            }
        }
    }

    let input = insert(&base(false), 2, &primary_records());
    let info = JpegDecoderConfig::new().job().probe(&input)?;
    let descriptor = zencodec::helpers::pixel_format_for_decoded_pixels(
        zenpixels::SampleLayout::RGB8,
        &info.source_color,
        None,
    )?;
    let declaration = EncodeDeclaration::new(WIDTH, HEIGHT, descriptor.clone());
    let job = || witnesses::config(82.0, zenjpeg::encoder::ChromaSubsampling::Quarter, 1).job();

    for (limit, expected) in [
        (
            ResourceLimits::default(),
            zencodec::errors::LimitKind::Memory,
        ),
        (
            ResourceLimits::default().with_max_output(1),
            zencodec::errors::LimitKind::OutputSize,
        ),
    ] {
        let metadata_cap = if expected == zencodec::errors::LimitKind::Memory {
            1
        } else {
            4096
        };
        let error = job()
            .with_limits(limit)
            .native_row_encoder_header_bound(
                &declaration,
                &info,
                MetadataPolicy::PreserveExact,
                metadata_cap,
            )
            .expect_err("limits must refuse startup");
        assert_eq!(
            error.error_category(),
            Some(zencodec::ErrorCategory::Resource(
                zencodec::errors::ResourceError::Limits(expected),
            ))
        );
    }
    use zencodec::decode::{DecodeRowSink, StepError};
    for reason in [enough::StopReason::Cancelled, enough::StopReason::TimedOut] {
        let stopped = Arc::new(AtomicBool::new(true));
        let pulse = zencodec::SharedPulse::new(zencodec::how_far::StopOnly::new(Stop(
            stopped.clone(),
            reason,
        )));
        let refused = job()
            .with_pulse(pulse.clone())
            .native_row_encoder_header_bound(
                &declaration,
                &info,
                MetadataPolicy::PreserveExact,
                4096,
            )
            .expect_err("stopped begin");
        assert_eq!(
            refused.error_category(),
            Some(zencodec::ErrorCategory::Stopped(reason))
        );

        stopped.store(false, Ordering::Release);
        let encoder = job()
            .with_pulse(pulse.clone())
            .native_row_encoder_header_bound(
                &declaration,
                &info,
                MetadataPolicy::PreserveExact,
                4096,
            )?;
        assert!(!encoder.pending_output().is_empty());
        stopped.store(true, Ordering::Release);
        let error = encoder
            .finish_verified(
                &zencodec::decode::OutputInfo::full_decode(WIDTH, HEIGHT, descriptor.clone()),
                &info,
            )
            .unwrap_err();
        assert_eq!(
            error.error_category(),
            Some(zencodec::ErrorCategory::Stopped(reason))
        );

        let mut decoder = JpegDecoderConfig::new()
            .job()
            .with_orientation(OrientationHint::Preserve)
            .with_pulse(pulse)
            .into_incremental_decoder(&[])?
            .with_native_planar()?;
        let mut sink = TranscodeSink::new(witnesses::config(
            82.0,
            zenjpeg::encoder::ChromaSubsampling::Quarter,
            1,
        ));
        assert!(
            matches!(decoder.step(Input::new(0, &input), &mut sink, None),
            Err(StepError::Cancelled(actual)) if actual == reason)
        );
        assert!(sink.pending().is_empty());

        // The legacy collector must refuse a native-only request before rows.
        let mut decoder = JpegDecoderConfig::new()
            .job()
            .with_orientation(OrientationHint::Preserve)
            .into_incremental_decoder(&[])?
            .with_native_planar()?;
        let mut sink = CollectSink::new();
        assert!(matches!(
            decoder.step(Input::new(0, &input), &mut sink, None),
            Err(StepError::Codec(_))
        ));
        assert!(sink.bytes().is_empty());
        assert!(sink.finish().is_err());
    }
    Ok(())
}

#[test]
fn stop_after_native_sink_completion_withholds_eoi_and_done() -> Result<(), Error> {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use zencodec::decode::{
        BatchMeta, DecodeRowSink, DeferredColorDelivery, OutputInfo, RowStrip, SinkError, StepError,
    };

    struct Stop(Arc<AtomicBool>);
    impl enough::Stop for Stop {
        fn check(&self) -> Result<(), enough::StopReason> {
            if self.0.load(Ordering::Acquire) {
                Err(enough::StopReason::TimedOut)
            } else {
                Ok(())
            }
        }
    }
    struct StageThenStop {
        inner: TranscodeSink,
        flag: Arc<AtomicBool>,
    }
    impl DecodeRowSink for StageThenStop {
        fn begin_deferred_color(
            &mut self,
            w: u32,
            h: u32,
            delivery: DeferredColorDelivery,
            format: zenpixels::PixelFormat,
            info: &zencodec::ImageInfo,
        ) -> Result<bool, SinkError> {
            self.inner
                .begin_deferred_color(w, h, delivery, format, info)
        }
        fn provide_next_buffer(
            &mut self,
            _: RowStrip,
            _: &zenpixels::PixelFormat,
        ) -> Result<zenpixels::PixelViewMut<'_>, SinkError> {
            panic!("native sink must receive strips")
        }
        fn push_strip(
            &mut self,
            meta: BatchMeta,
            strip: zenpixels::Strip<'_>,
        ) -> Result<(), SinkError> {
            self.inner.push_strip(meta, strip)
        }
        fn finish_deferred_color(
            &mut self,
            out: &OutputInfo,
            info: &zencodec::ImageInfo,
        ) -> Result<(), SinkError> {
            self.inner.finish_deferred_color(out, info)?;
            self.flag.store(true, Ordering::Release);
            Ok(())
        }
    }

    let input = witnesses::config(90.0, zenjpeg::encoder::ChromaSubsampling::Quarter, 1)
        .encode(pixels(&raw()))?
        .into_vec();
    let flag = Arc::new(AtomicBool::new(false));
    let pulse = zencodec::SharedPulse::new(zencodec::how_far::StopOnly::new(Stop(flag.clone())));
    let mut sink = StageThenStop {
        inner: TranscodeSink::new(witnesses::config(
            82.0,
            zenjpeg::encoder::ChromaSubsampling::Quarter,
            1,
        )),
        flag,
    };
    let mut d = JpegDecoderConfig::new()
        .job()
        .with_orientation(OrientationHint::Preserve)
        .with_pulse(pulse)
        .into_incremental_decoder(&[])?
        .with_native_planar()?;
    let mut pos = 0;
    let mut bytes = Vec::new();
    loop {
        let end = (pos + 997).min(input.len());
        let offered = Input::new(pos as u64, &input[pos..end]).with_total_len(input.len() as u64);
        match d.step(offered, &mut sink, None) {
            Ok(progress) => {
                assert!(!matches!(progress.event, Event::Done(_)));
                pos += progress.consumed;
                bytes.extend_from_slice(sink.inner.pending());
                sink.inner.consume(sink.inner.pending().len());
            }
            Err(StepError::Cancelled(enough::StopReason::TimedOut)) => break,
            Err(error) => return Err(format!("unexpected terminal error {error:?}").into()),
        }
    }
    assert!(!bytes.is_empty());
    assert!(!bytes.ends_with(&[0xff, 0xd9]));
    assert!(!sink.inner.finished);
    assert!(matches!(
        d.step(Input::empty(), &mut sink, None),
        Err(StepError::Finished)
    ));
    Ok(())
}

fn native_declaration(
    info: &zencodec::ImageInfo,
) -> Result<zencodec::encode::EncodeDeclaration, Error> {
    let format = zencodec::helpers::pixel_format_for_decoded_pixels(
        zenpixels::SampleLayout::RGB8,
        &info.source_color,
        None,
    )?;
    Ok(zencodec::encode::EncodeDeclaration::new(
        info.width,
        info.height,
        format,
    ))
}

#[test]
fn review_icc_discard_refuses_wide_gamut_before_header() -> Result<(), Error> {
    let input = insert(&base(false), 2, &icc_part(&profile(), 1, 1));
    let info = JpegDecoderConfig::new().job().probe_full(&input)?;
    let mut fields = zencodec::advanced::MetadataFields::KEEP_ALL;
    fields.icc = zencodec::IccRetention::Drop;
    let result = witnesses::config(82.0, zenjpeg::encoder::ChromaSubsampling::Quarter, 1)
        .job()
        .native_row_encoder_header_bound(
            &native_declaration(&info)?,
            &info,
            zencodec::MetadataPolicy::Custom(fields),
            4096,
        );
    if let Ok(writer) = result {
        assert!(
            marker::iter(writer.pending_output()).all(|span| span.kind != MarkerKind::App(2)),
            "ICC Drop leaked an APP2 header"
        );
        panic!("the source gamut has no faithful untagged representation");
    }
    Ok(())
}

#[cfg(feature = "moxcms")]
#[test]
fn review_late_icc_correction_cannot_publish_uncorrected_pixels() -> Result<(), Error> {
    use moxcms::{
        BarycentricWeightScale, ColorProfile, InterpolationMethod, Layout, TransformOptions,
    };
    use zenjpeg::decoder::TargetColorSpace;

    let input = base(false);
    let icc = profile();
    let plain = JpegDecoderConfig::new()
        .job()
        .with_orientation(OrientationHint::Preserve)
        .decoder(Cow::Borrowed(&input), &[])?
        .decode()?;
    let samples: Vec<_> = (0..HEIGHT)
        .flat_map(|y| plain.pixels().row(y).iter().copied())
        .collect();
    let cms = ColorProfile::new_from_slice(&icc)?.create_transform_8bit(
        Layout::Rgb,
        &ColorProfile::new_srgb(),
        Layout::Rgb,
        TransformOptions {
            allow_use_cicp_transfer: false,
            barycentric_weight_scale: BarycentricWeightScale::High,
            interpolation_method: InterpolationMethod::Tetrahedral,
            ..Default::default()
        },
    )?;
    let mut transformed = vec![0; samples.len()];
    cms.transform(&samples, &mut transformed)?;
    assert_ne!(
        samples, transformed,
        "the independent transform must change samples"
    );

    let mut config = JpegDecoderConfig::new();
    *config.inner_mut() = config
        .inner()
        .clone()
        .correct_color(Some(TargetColorSpace::Srgb));
    let tagged = insert(&input, 2, &icc_part(&icc, 1, 1));
    let late = insert(&input, input.len() - 2, &icc_part(&icc, 1, 1));
    let corrected = config
        .clone()
        .job()
        .with_orientation(OrientationHint::Preserve)
        .decoder(Cow::Borrowed(&tagged), &[])?
        .decode()?;
    assert_eq!(corrected.pixels().format(), &zenpixels::formats::RGB8_SRGB);
    let (rows, remaining) = transformed.as_chunks::<{ WIDTH as usize * 3 }>();
    assert!(remaining.is_empty());
    for (y, expected) in rows.iter().enumerate() {
        assert_eq!(corrected.pixels().row(y as u32), expected);
    }

    let mut incremental = config
        .clone()
        .job()
        .with_orientation(OrientationHint::Preserve)
        .into_incremental_decoder(&[])?;
    let mut collected = CollectSink::new().with_deferred_color()?;
    let (done, early, position) = decode_case(&mut incremental, &tagged, true, 17, &mut collected)?;
    assert!(!early);
    assert_eq!(position, tagged.len());
    assert_pixels(&collected, &done, &corrected);
    assert_eq!(
        incremental.info().unwrap().metadata(),
        corrected.info().metadata()
    );

    for input in [&late, &tagged] {
        assert!(
            config
                .clone()
                .job()
                .with_orientation(OrientationHint::Preserve)
                .streaming_decoder(Cow::Borrowed(input), &[])
                .is_err()
        );
        let mut sink = CollectSink::new();
        let error = config
            .clone()
            .job()
            .with_orientation(OrientationHint::Preserve)
            .push_decoder(
                Cow::Borrowed(input),
                &mut sink,
                core::slice::from_ref(&zenpixels::formats::RGB8_SRGB),
            )
            .expect_err("ICC correction must refuse before push sink admission");
        assert!(
            error
                .to_string()
                .contains("ICC conversion is unavailable for push JPEG decoding")
        );
        assert!(sink.as_pixel_view().is_none() && sink.bytes().is_empty());
    }
    Ok(())
}

#[test]
fn review_late_primary_conflict_returns_sink_error_before_done() -> Result<(), Error> {
    use zencodec::decode::StepError;

    let input = base(false);
    let records = primary_records();
    let late = insert(
        &input,
        input.len() - 2,
        &records[icc_part(&profile(), 1, 1).len()..],
    );
    let mut decoder = JpegDecoderConfig::new()
        .job()
        .with_orientation(OrientationHint::Preserve)
        .into_incremental_decoder(&[])?
        .with_native_planar()?;
    let mut sink = TranscodeSink::new(witnesses::config(
        82.0,
        zenjpeg::encoder::ChromaSubsampling::Quarter,
        1,
    ));
    let mut pos = 0;
    let mut prefix = Vec::new();
    let mut rejected = false;
    for _ in 0..late.len() + 16 {
        let end = (pos + 157).min(late.len());
        match decoder.step(Input::new(pos as u64, &late[pos..end]), &mut sink, None) {
            Err(StepError::Sink(_)) => {
                rejected = true;
                break;
            }
            Err(error) => {
                return Err(
                    format!("expected sink error for a valid late carrier: {error:?}").into(),
                );
            }
            Ok(progress) => {
                assert!(
                    !matches!(progress.event, Event::Done(_)),
                    "known metadata conflict returned Done"
                );
                pos += progress.consumed;
                prefix.extend_from_slice(sink.pending());
                sink.consume(sink.pending().len());
            }
        }
    }
    assert!(rejected && !prefix.is_empty());
    assert!(!prefix.ends_with(&[0xff, 0xd9]));
    assert!(sink.pending().is_empty() && sink.tail.is_empty() && !sink.finished);
    Ok(())
}

#[test]
fn review_native_header_includes_primary_carriers_after_sof() -> Result<(), Error> {
    let input = base(false);
    let sos = marker::iter(&input)
        .find(|s| s.kind == MarkerKind::Sos)
        .unwrap()
        .offset;
    let records = primary_records();
    let before_sof = insert(&input, 2, &records);
    let after_sof = insert(&input, sos, &records);
    let mut expected = Vec::new();
    let mut actual = Vec::new();
    assert!(native_transfer(&before_sof, 1, &mut expected)?);
    assert!(native_transfer(&after_sof, 1, &mut actual)?);
    assert_eq!(actual, expected);
    let source = JpegDecoderConfig::new().job().probe_full(&after_sof)?;
    let output = JpegDecoderConfig::new().job().probe_full(&actual)?;
    assert_eq!(source.metadata(), output.metadata());
    witnesses::oracle(&actual, WIDTH, HEIGHT)?;
    Ok(())
}

#[test]
fn review_rgb_coded_input_refuses_before_native_admission() -> Result<(), Error> {
    use zencodec::decode::{DecodeRowSink, DeferredColorDelivery, RowStrip, SinkError, StepError};
    use zenpixels::{PixelFormat, PixelViewMut};

    #[derive(Default)]
    struct Count(usize);
    impl DecodeRowSink for Count {
        fn begin_deferred_color(
            &mut self,
            _: u32,
            _: u32,
            _: DeferredColorDelivery,
            _: PixelFormat,
            _: &zencodec::ImageInfo,
        ) -> Result<bool, SinkError> {
            self.0 += 1;
            Ok(true)
        }

        fn provide_next_buffer(
            &mut self,
            _: RowStrip,
            _: &PixelFormat,
        ) -> Result<PixelViewMut<'_>, SinkError> {
            panic!("RGB-coded input cannot yield native YCbCr samples");
        }
    }

    let mut config = JpegEncoderConfig::new();
    *config.inner_mut() = zenjpeg::encoder::EncoderConfig::rgb(85.0).progressive(false);
    let input = config.encode(pixels(&raw()))?.into_vec();
    let mut decoder = JpegDecoderConfig::new()
        .job()
        .with_orientation(OrientationHint::Preserve)
        .into_incremental_decoder(&[])?
        .with_native_planar()?;
    let mut sink = Count::default();
    let mut pos = 0;
    for _ in 0..8 {
        match decoder.step(
            Input::new(pos as u64, &input[pos..]).with_total_len(input.len() as u64),
            &mut sink,
            None,
        ) {
            Err(StepError::Codec(_)) => {
                assert_eq!(sink.0, 0);
                return Ok(());
            }
            Err(error) => return Err(format!("unexpected error: {error:?}").into()),
            Ok(progress) => {
                assert!(matches!(progress.event, Event::Need));
                pos += progress.consumed;
            }
        }
    }
    Err("RGB-coded input was not refused".into())
}

#[test]
fn review_correct_push_reports_rotation_when_exif_is_suppressed() -> Result<(), Error> {
    let input = base(false);
    let records = primary_records();
    let input = insert(
        &input,
        input.len() - 2,
        &records[icc_part(&profile(), 1, 1).len()..],
    );
    let job = || {
        JpegDecoderConfig::new()
            .job()
            .with_orientation(OrientationHint::Correct)
    };
    let expected = job().decoder(Cow::Borrowed(&input), &[])?.decode()?;
    let policy = zencodec::decode::DecodePolicy::none().with_allow_exif(false);
    let job = job().try_with_policy(policy)?;
    assert!(job.probe_full(&input)?.embedded_metadata.exif.is_none());
    let mut sink = CollectSink::new();
    let output = job.push_decoder(Cow::Borrowed(&input), &mut sink, &[])?;
    assert_eq!((output.width, output.height), (HEIGHT, WIDTH));
    assert_pixels(&sink, &output, &expected);
    let unrotated = JpegDecoderConfig::new()
        .job()
        .with_orientation(OrientationHint::Preserve)
        .decoder(Cow::Borrowed(&input), &[])?
        .decode()?;
    let rotated = sink.as_pixel_view().unwrap();
    for y in 0..HEIGHT {
        let row = unrotated.pixels().row(y);
        let target_x = (HEIGHT - y - 1) as usize * 3;
        let (pixels, remaining) = row.as_chunks::<3>();
        assert!(remaining.is_empty());
        for (x, rgb) in pixels.iter().enumerate() {
            assert_eq!(&rotated.row(x as u32)[target_x..target_x + 3], rgb);
        }
    }
    assert_eq!(output.orientation_applied, Orientation::Rotate90);
    Ok(())
}

#[test]
fn review_non_square_jfif_refuses_before_output() -> Result<(), Error> {
    let jfif = segment(0xe0, b"JFIF\0\x01\x01\0\0\x02\0\x01\0\0");
    let input = insert(&base(false), 2, &jfif);
    let info = JpegDecoderConfig::new().job().probe_full(&input)?;
    let aspect = info.resolution.unwrap();
    assert_eq!((aspect.x, aspect.y), (2.0, 1.0));
    let mut output = Vec::new();
    assert!(native_transfer(&input, 1, &mut output).is_err());
    assert!(
        output.is_empty(),
        "admission leaked a header without the source aspect"
    );
    Ok(())
}

#[test]
fn review_large_header_is_charged_to_job_memory_before_output() -> Result<(), Error> {
    use zencodec::CodecErrorExt;
    use zencodec::encode::EncodeJob;
    let input = base(false);
    let info = JpegDecoderConfig::new().job().probe_full(&input)?;
    let config = witnesses::config(82.0, zenjpeg::encoder::ChromaSubsampling::Quarter, 1);
    let cap = zenjpeg::heuristics::estimate_encode(WIDTH, HEIGHT, config.inner()).peak_memory_bytes
        + u64::from(WIDTH * HEIGHT * 3)
        + 4096;
    let small = config
        .clone()
        .job()
        .with_limits(zencodec::ResourceLimits::none().with_max_memory(cap))
        .native_row_encoder_header_bound(
            &native_declaration(&info)?,
            &info,
            zencodec::MetadataPolicy::PreserveExact,
            4096,
        )?;
    assert!(!small.pending_output().is_empty());

    let mut large = profile();
    large.resize(usize::try_from(cap)? + 1, 0);
    let size = large.len();
    large[..4].copy_from_slice(&u32::try_from(size)?.to_be_bytes());
    zenpixels::validate_icc_structure(&large)?;
    let info = info.with_icc_profile(large);
    let declaration = native_declaration(&info)?;
    let writer = config.clone().job().native_row_encoder_header_bound(
        &declaration,
        &info,
        zencodec::MetadataPolicy::PreserveExact,
        size,
    )?;
    assert!(writer.pending_output().len() as u64 > cap);
    let error = config
        .clone()
        .job()
        .with_limits(zencodec::ResourceLimits::none().with_max_memory(cap))
        .native_row_encoder_header_bound(
            &declaration,
            &info,
            zencodec::MetadataPolicy::PreserveExact,
            size,
        )
        .expect_err("serialized header alone exceeds the entire job ceiling");
    assert_eq!(
        error.error_category(),
        Some(zencodec::ErrorCategory::Resource(
            zencodec::errors::ResourceError::Limits(zencodec::errors::LimitKind::Memory)
        ))
    );

    // Include the ordinary image working estimate and a complete serialized
    // header, while still leaving less than two live ICC payloads.
    let working = cap - 4096;
    let between_copies = working + writer.pending_output().len() as u64 + size as u64 / 4;
    assert!(working + (writer.pending_output().len() as u64) < between_copies);
    assert!(between_copies < working + 2 * size as u64);
    let error = config
        .job()
        .with_limits(zencodec::ResourceLimits::none().with_max_memory(between_copies))
        .native_row_encoder_header_bound(
            &declaration,
            &info,
            zencodec::MetadataPolicy::PreserveExact,
            size,
        )
        .expect_err("one serialized header fits, but the simultaneous ICC copies do not");
    assert_eq!(
        error.error_category(),
        Some(zencodec::ErrorCategory::Resource(
            zencodec::errors::ResourceError::Limits(zencodec::errors::LimitKind::Memory)
        ))
    );
    Ok(())
}

#[test]
fn native_header_admits_the_exact_multi_marker_icc_budget() -> Result<(), Error> {
    use zencodec::CodecErrorExt;
    use zencodec::encode::EncodeJob;

    let config = witnesses::config(82.0, zenjpeg::encoder::ChromaSubsampling::Quarter, 1);
    let info = JpegDecoderConfig::new().job().probe_full(&base(false))?;
    let size = 8 * 1024 * 1024;
    let mut icc = profile();
    icc.resize(size, 0);
    icc[..4].copy_from_slice(&u32::try_from(size)?.to_be_bytes());
    let info = info.with_icc_profile(icc);
    let declaration = native_declaration(&info)?;
    let framing = 129 * 18;
    let working = zenjpeg::heuristics::estimate_encode(WIDTH, HEIGHT, config.inner())
        .peak_memory_bytes
        + u64::from(WIDTH * HEIGHT * 3);
    let cap = working + (size + 2 * (size + framing)) as u64;
    let start = |cap| {
        config
            .clone()
            .job()
            .with_limits(zencodec::ResourceLimits::none().with_max_memory(cap))
            .native_row_encoder_header_bound(
                &declaration,
                &info,
                zencodec::MetadataPolicy::PreserveExact,
                size,
            )
    };
    let writer = start(cap)?;
    let mut offset = 0;
    let mut count = 0;
    let expected = info.source_color.icc_profile.as_deref().unwrap();
    for segment in marker::iter(writer.pending_output()).filter(|s| s.kind == MarkerKind::App(2)) {
        count += 1;
        assert_eq!(
            &segment.payload[..14],
            &[b"ICC_PROFILE\0".as_slice(), &[count, 129]].concat()
        );
        let chunk = &segment.payload[14..];
        assert_eq!(chunk, &expected[offset..offset + chunk.len()]);
        offset += chunk.len();
    }
    assert_eq!((count, offset), (129, size));
    let error = start(cap - 1).expect_err("one byte below the working budget");
    assert_eq!(
        error.error_category(),
        Some(zencodec::ErrorCategory::Resource(
            zencodec::errors::ResourceError::Limits(zencodec::errors::LimitKind::Memory)
        ))
    );
    Ok(())
}

#[test]
fn review_redundant_icc_drop_keeps_codes_and_emits_no_app2() -> Result<(), Error> {
    // Reuse the repository's sRGB IEC61966-2.1 profile fixture without adding bytes.
    let camera = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fuzz/seeds/Canon_40D.jpg"
    ))?;
    let camera = JpegDecoderConfig::new().job().probe(&camera)?;
    let profile = camera.source_color.icc_profile.as_deref().unwrap();
    assert!(zenpixels::icc::IccIdentification::is_common_srgb(profile));
    let input = base(false);
    let tagged = insert(&input, 2, &icc_part(profile, 1, 1));
    let plain = JpegDecoderConfig::new().job().probe_full(&input)?;
    let info = JpegDecoderConfig::new().job().probe_full(&tagged)?;
    let config = || witnesses::config(82.0, zenjpeg::encoder::ChromaSubsampling::Quarter, 1).job();
    let mut fields = zencodec::advanced::MetadataFields::KEEP_ALL;
    fields.icc = zencodec::IccRetention::Drop;
    let plain_writer = config().native_row_encoder_header_bound(
        &native_declaration(&plain)?,
        &plain,
        zencodec::MetadataPolicy::PreserveExact,
        4096,
    )?;
    let unfiltered = config().native_row_encoder_header_bound(
        &native_declaration(&info)?,
        &info,
        zencodec::MetadataPolicy::PreserveExact,
        4096,
    )?;
    assert!(marker::iter(unfiltered.pending_output()).any(|span| span.kind == MarkerKind::App(2)));
    let declaration = native_declaration(&info)?;
    let mut dropped = config().native_row_encoder_header_bound(
        &declaration,
        &info,
        zencodec::MetadataPolicy::Custom(fields),
        4096,
    )?;
    assert!(!dropped.pending_output().is_empty());
    assert!(marker::iter(dropped.pending_output()).all(|span| span.kind != MarkerKind::App(2)));
    assert_eq!(dropped.pending_output(), plain_writer.pending_output());
    let done = zencodec::decode::OutputInfo::full_decode(
        info.width,
        info.height,
        declaration.pixel_format,
    );
    dropped.validate_completion(&done, &info)?;
    assert!(
        dropped.validate_completion(&done, &plain).is_err(),
        "source color remains frozen after filtering"
    );
    assert!(dropped.pending_output().is_empty());
    Ok(())
}

#[path = "qualification.rs"]
mod qualification;

#[test]
fn pull_metadata_matches_primary_scan_scope() -> Result<(), Error> {
    use zencodec::decode::StreamingDecode;
    for progressive in [false, true] {
        for placement in [
            Placement::Header,
            Placement::AfterFirstScan,
            Placement::BeforeEoi,
            Placement::SplitIcc,
        ] {
            let data = fixture(progressive, placement);
            let cfg = JpegDecoderConfig::new();
            let header = cfg.probe_header(&data)?;
            let full = cfg.probe_full_metadata(&data)?;
            assert_eq!(
                header.source_color.icc_profile.is_some(),
                matches!(placement, Placement::Header)
            );
            assert_eq!(
                full.source_color.icc_profile.as_deref(),
                Some(profile().as_slice())
            );
            for orient in [OrientationHint::Preserve, OrientationHint::Correct] {
                let job = || cfg.clone().job().with_orientation(orient);
                let reference = job().decoder(Cow::Borrowed(&data), &[])?.decode()?;
                let mut pull = job().streaming_decoder(Cow::Owned(data.clone()), &[])?;
                assert_eq!(
                    pull.info().metadata(),
                    reference.info().metadata(),
                    "{placement:?}"
                );
                assert_eq!(pull.info().orientation, reference.info().orientation);
                while let Some((y, rows)) = pull.next_batch()? {
                    assert_eq!(rows.format(), reference.pixels().format());
                    for row in 0..rows.height() {
                        assert_eq!(rows.row(row), reference.pixels().row(y + row));
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn primary_icc_order_and_completeness() -> Result<(), Error> {
    use zencodec::decode::StreamingDecode;
    let icc = profile();
    for progressive in [false, true] {
        let jpeg = base(progressive);
        let cfg = JpegDecoderConfig::new();
        for split in [1, icc.len() / 2, icc.len() - 1] {
            let a = icc_part(&icc[..split], 1, 2);
            let b = icc_part(&icc[split..], 2, 2);
            for (before, after, valid) in [
                ([&b[..], &a].concat(), vec![], true),
                (b.clone(), a.clone(), true),
                (a.clone(), vec![], false),
                ([&a[..], &b].concat(), a.clone(), false),
                (a.clone(), icc_part(&icc[split..], 2, 3), false),
                (vec![], vec![], false),
            ] {
                let input = insert(&insert(&jpeg, jpeg.len() - 2, &after), 2, &before);
                let expected = valid.then_some(icc.as_slice());
                let full = cfg.probe_full_metadata(&input)?;
                assert_eq!(full.source_color.icc_profile.as_deref(), expected);
                let job = || {
                    cfg.clone()
                        .job()
                        .with_orientation(OrientationHint::Preserve)
                };
                let pull = job().streaming_decoder(Cow::Borrowed(&input), &[])?;
                assert_eq!(pull.info().source_color.icc_profile.as_deref(), expected);
                let buffered = job().decoder(Cow::Borrowed(&input), &[])?.decode()?;
                assert_eq!(
                    buffered.info().source_color.icc_profile.as_deref(),
                    expected
                );
            }
        }
    }
    Ok(())
}

#[test]
fn full_probe_distinguishes_absent_incomplete_and_unfinished() -> Result<(), Error> {
    let jpeg = base(false);
    let mut strict = JpegDecoderConfig::new();
    *strict.inner_mut() = strict.inner().clone().strict();
    assert!(
        strict
            .probe_full_metadata(&jpeg)?
            .source_color
            .icc_profile
            .is_none()
    );
    let valid = icc_part(&profile(), 1, 1);
    let complete = insert(&jpeg, 2, &valid);
    assert_eq!(
        strict
            .probe_full_metadata(&complete)?
            .source_color
            .icc_profile
            .as_deref(),
        Some(profile().as_slice())
    );
    for extra in [
        segment(0xe2, b"ICC_PROFILE\0"),
        segment(0xe2, b"ICC_PROFILE\0\x01"),
        valid.clone(),
    ] {
        let bad = insert(&insert(&jpeg, 2, &valid), 2, &extra);
        let tolerant = JpegDecoderConfig::new();
        assert!(
            tolerant
                .probe_header(&bad)?
                .source_color
                .icc_profile
                .is_none()
        );
        assert!(
            tolerant
                .probe_full_metadata(&bad)?
                .source_color
                .icc_profile
                .is_none()
        );
        assert!(strict.probe_full_metadata(&bad).is_err());
    }
    let missing = insert(&jpeg, jpeg.len() - 2, &icc_part(&profile(), 1, 2));
    assert!(strict.probe_full_metadata(&missing).is_err());
    assert!(
        strict
            .clone()
            .job()
            .streaming_decoder(Cow::Borrowed(&missing), &[])
            .is_err()
    );
    let prefix = &jpeg[..jpeg.len() - 2];
    assert!(
        JpegDecoderConfig::new()
            .probe_full_metadata(prefix)
            .is_err()
    );
    assert!(
        strict
            .job()
            .streaming_decoder(Cow::Borrowed(prefix), &[])
            .is_err()
    );
    Ok(())
}

#[test]
fn full_probe_charges_preserved_and_assembled_profile() -> Result<(), Error> {
    let jpeg = base(false);
    let mut large = profile();
    large.resize(60000, 0);
    large[..4].copy_from_slice(&60000u32.to_be_bytes());
    let input = insert(&jpeg, jpeg.len() - 2, &icc_part(&large, 1, 1));
    let probe = |limit| {
        JpegDecoderConfig::new()
            .job()
            .with_limits(zencodec::ResourceLimits::none().with_max_memory(limit))
            .probe_full(&input)
    };
    assert_eq!(
        probe(150000)?.source_color.icc_profile.as_deref(),
        Some(large.as_slice())
    );
    let error = probe(90000).expect_err("both the segment and assembled ICC must fit");
    use zencodec::CodecErrorExt;
    assert_eq!(
        error.error_category(),
        Some(zencodec::ErrorCategory::Resource(
            zencodec::errors::ResourceError::Limits(zencodec::errors::LimitKind::Memory)
        ))
    );
    Ok(())
}
