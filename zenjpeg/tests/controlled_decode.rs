//! Native qualification of required interpretation decisions. This feature is
//! explicitly whole-source. Native workspace is outside its storage allowance.
#![cfg(feature = "controlled-decode")]
use std::borrow::Cow;
use std::convert::Infallible;
use zencodec::{
    At, CodecSet, Orientation, OrientationHint,
    decode::*,
    encode::{EncodeJob, EncoderConfig},
    operation::{Decision, Decline, DecodeOptions, PolicySet, Question},
    source::SliceReadAt,
    storage::StorageBudget,
};
use zencodec_io::{CollectSink, DriveOptions, PolicyDecoder, drive_from_read_at, drive_from_slice};
use zenjpeg::{JpegDecoderConfig, JpegEncoderConfig};
use zenpixels::{PixelFormat, PixelView, PixelViewMut};

const WIDTH: u32 = 97;
const HEIGHT: u32 = 65;
fn base(progressive: bool) -> Vec<u8> {
    let stride = WIDTH as usize * 3 + 21;
    let mut bytes = vec![0xa5; stride * HEIGHT as usize];
    for y in 0..HEIGHT as usize {
        for x in 0..WIDTH as usize * 3 {
            bytes[y * stride + x] = (x ^ (y * 7)) as u8;
        }
    }
    JpegEncoderConfig::new()
        .with_calibrated_quality(87.0)
        .with_progressive(progressive)
        .encode(
            PixelView::new(
                &bytes,
                WIDTH,
                HEIGHT,
                stride,
                &zenpixels::formats::RGB8_SRGB,
            )
            .unwrap(),
        )
        .unwrap()
        .into_vec()
}
fn part(bytes: &[u8], number: u8, total: u8) -> Vec<u8> {
    let mut payload = b"ICC_PROFILE\0".to_vec();
    payload.extend([number, total]);
    payload.extend(bytes);
    let mut segment = vec![0xff, 0xe2];
    segment.extend(u16::try_from(payload.len() + 2).unwrap().to_be_bytes());
    segment.extend(payload);
    segment
}
fn profile() -> Vec<u8> {
    use zenpixels_convert::icc_profiles::SynthesizedIcc;
    match SynthesizedIcc::for_cicp(zencodec::Cicp::DISPLAY_P3) {
        SynthesizedIcc::Profile(bytes) => bytes.into_owned(),
        other => panic!("{other:?}"),
    }
}
fn with_profile(bytes: &[u8], late: bool, split: bool) -> Vec<u8> {
    let profile = profile();
    let mid = profile.len() / 2;
    let first = part(&profile[..mid], 1, 2);
    let second = part(&profile[mid..], 2, 2);
    if late {
        [
            &bytes[..2],
            if split { first.as_slice() } else { &[] },
            &bytes[2..bytes.len() - 2],
            if split { &[] } else { first.as_slice() },
            &second,
            &bytes[bytes.len() - 2..],
        ]
        .concat()
    } else {
        [&bytes[..2], &second, &first, &bytes[2..]].concat()
    }
}
#[derive(Default)]
struct Sink {
    output: CollectSink,
    effects: usize,
}
impl DecodeRowSink for Sink {
    fn begin(&mut self, w: u32, h: u32, d: PixelFormat) -> Result<(), SinkError> {
        self.effects += 1;
        self.output.begin(w, h, d)
    }
    fn provide_next_buffer(
        &mut self,
        strip: RowStrip,
        d: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        self.effects += 1;
        self.output.provide_next_buffer(strip, d)
    }
    fn finish(&mut self) -> Result<(), SinkError> {
        self.effects += 1;
        self.output.finish()
    }
}
fn budget() -> StorageBudget {
    StorageBudget::new(1 << 20, 4)
}

#[test]
fn generic_erased_and_registered_paths_match_native_pixels() {
    for progressive in [false, true] {
        let base = base(progressive);
        for bytes in [base.clone(), with_profile(&base, false, false)] {
            for descriptor in [
                PixelFormat::RGB8_SRGB,
                PixelFormat::RGBA8_SRGB,
                PixelFormat::BGRA8_SRGB,
                PixelFormat::RGBX8_SRGB,
                PixelFormat::BGRX8_SRGB,
            ] {
                let config = JpegDecoderConfig::new();
                let direct = config
                    .clone()
                    .job()
                    .decoder(Cow::Borrowed(&bytes), core::slice::from_ref(&descriptor))
                    .unwrap()
                    .decode()
                    .unwrap();
                for route in 0..3 {
                    let budget = budget();
                    let set = CodecSet::new().with_decoder(config.clone());
                    let native = match route {
                        0 => config
                            .clone()
                            .job()
                            .dyn_controlled_decoder(
                                core::slice::from_ref(&descriptor),
                                budget.clone(),
                            )
                            .unwrap(),
                        1 => set
                            .decode_job(zencodec::ImageFormat::Jpeg)
                            .unwrap()
                            .into_controlled_decoder(
                                core::slice::from_ref(&descriptor),
                                budget.clone(),
                            )
                            .unwrap(),
                        _ => DecodeOptions::new()
                            .prefer_pixel_formats(vec![descriptor.clone()])
                            .start_controlled(&set, budget.clone())
                            .unwrap(),
                    };
                    let mut resolver =
                        |question: Question<'_>| -> Result<Decision, At<Infallible>> {
                            let Question::Boundary { choices, .. } = question else {
                                panic!()
                            };
                            assert_eq!(choices.len(), 1);
                            Ok(Decision::UsePreset)
                        };
                    let mut session = PolicyDecoder::new(native, &mut resolver);
                    let mut sink = Sink::default();
                    if route == 1 {
                        drive_from_read_at(
                            &mut session,
                            &mut SliceReadAt::new(&bytes),
                            &mut sink,
                            None,
                            DriveOptions::new(0, 37),
                        )
                        .unwrap();
                    } else {
                        drive_from_slice(&mut session, &bytes, &mut sink, None, 7).unwrap();
                    }
                    assert_eq!(session.report().decisions().count(), 2);
                    let pixels = sink.output.as_pixel_view().unwrap();
                    assert_eq!(pixels.format(), direct.pixels().format());
                    for y in 0..HEIGHT {
                        assert_eq!(
                            pixels.row(y),
                            direct.pixels().row(y),
                            "{progressive}/{descriptor:?}/{route}/{y}"
                        );
                    }
                    assert_eq!((budget.reserved_bytes(), budget.reserved_objects()), (0, 0));
                }
            }
        }
    }
}

#[test]
fn unavailable_profiles_and_policy_refusal_have_no_sink_effects() {
    for progressive in [false, true] {
        let base = base(progressive);
        for (bytes, ignore_icc, decline) in [
            (with_profile(&base, true, false), false, false),
            (with_profile(&base, true, true), false, false),
            (with_profile(&base, false, false), true, false),
            (base.clone(), false, true),
        ] {
            let storage = budget();
            let job = JpegDecoderConfig::new()
                .job()
                .try_with_policy(DecodePolicy::none().with_allow_icc(!ignore_icc))
                .unwrap();
            let native = job.dyn_controlled_decoder(&[], storage.clone()).unwrap();
            let mut unavailable = false;
            let mut resolver = |q: Question<'_>| -> Result<Decision, At<Infallible>> {
                let Question::Boundary { facts, choices } = q else {
                    panic!()
                };
                if facts.state == InterpretationState::Unavailable {
                    unavailable = true;
                    assert!(choices.is_empty());
                    assert!(matches!(
                        facts.unavailable,
                        Some(
                            InterpretationUnavailable::LateColorMetadata
                                | InterpretationUnavailable::ForbiddenColorMetadata
                        )
                    ));
                }
                Ok(if decline {
                    Decision::decline(Decline::ApplicationRule)
                } else {
                    Decision::UsePreset
                })
            };
            let mut session = PolicyDecoder::new(native, &mut resolver);
            let mut sink = Sink::default();
            assert!(drive_from_slice(&mut session, &bytes, &mut sink, None, 13).is_err());
            assert_eq!(sink.effects, 0);
            assert_eq!(storage.reserved_bytes(), 0);
            drop(session);
            assert!(decline || unavailable);
        }
    }
}

#[test]
fn late_orientation_is_bound_before_adoption_and_matches_direct_decode() {
    let mut exif = zenmeta::exif::Exif::new(zenmeta::exif::TextEncoding::Ascii);
    exif.set_orientation(Orientation::Rotate90);
    let metadata = zencodec::Metadata::none().with_exif(zenmeta::exif::serialize(&exif));
    let raw = (0..WIDTH as usize * HEIGHT as usize * 3)
        .map(|i| (i.wrapping_mul(37) ^ (i / (WIDTH as usize * 3)).wrapping_mul(11)) as u8)
        .collect::<Vec<_>>();
    let encoded = JpegEncoderConfig::new()
        .job()
        .with_unfiltered_metadata(zenmeta::metadata::filter(
            &metadata,
            &zencodec::MetadataPolicy::PreserveExact,
        ))
        .encode(
            PixelView::new(
                &raw,
                WIDTH,
                HEIGHT,
                WIDTH as usize * 3,
                &zenpixels::formats::RGB8_SRGB,
            )
            .unwrap(),
        )
        .unwrap()
        .into_vec();
    let exif_span = zenjpeg::container::marker::iter(&encoded)
        .find(|s| s.payload.starts_with(b"Exif\0\0"))
        .unwrap();
    let mut bytes = encoded[..exif_span.offset].to_vec();
    bytes.extend_from_slice(&encoded[exif_span.offset + exif_span.length..encoded.len() - 2]);
    bytes.extend_from_slice(&encoded[exif_span.offset..exif_span.offset + exif_span.length]);
    bytes.extend([0xff, 0xd9]);
    for orientation in [OrientationHint::Preserve, OrientationHint::Correct] {
        let direct = JpegDecoderConfig::new()
            .job()
            .with_orientation(orientation)
            .decoder(Cow::Borrowed(&bytes), &[])
            .unwrap()
            .decode()
            .unwrap();
        let native = JpegDecoderConfig::new()
            .job()
            .with_orientation(orientation)
            .dyn_controlled_decoder(&[], budget())
            .unwrap();
        let mut session = PolicyDecoder::new(native, PolicySet::new());
        let mut sink = CollectSink::new();
        drive_from_slice(&mut session, &bytes, &mut sink, None, 11).unwrap();
        let actual = sink.as_pixel_view().unwrap();
        assert_eq!(
            (actual.width(), actual.height()),
            (direct.width(), direct.height())
        );
        assert_eq!(
            session.info().unwrap().orientation,
            direct.info().orientation
        );
        for y in 0..actual.height() {
            assert_eq!(actual.row(y), direct.pixels().row(y));
        }
    }
}

#[test]
fn admitted_storage_is_released_on_native_error_refusal_and_unwind() {
    use zencodec::storage::BudgetError as StorageError;
    for progressive in [false, true] {
        let bytes = base(progressive);
        for objects in [2, 3] {
            let storage = StorageBudget::new(1 << 20, objects);
            let native = JpegDecoderConfig::new()
                .job()
                .dyn_controlled_decoder(&[], storage.clone())
                .unwrap();
            let mut session = PolicyDecoder::new(native, PolicySet::new());
            let mut sink = Sink::default();
            let error = drive_from_slice(&mut session, &bytes, &mut sink, None, 31).unwrap_err();
            assert!(zencodec::find_cause::<StorageError>(&error).is_some());
            assert_eq!(sink.effects, 0);
            assert_eq!(
                (storage.reserved_bytes(), storage.reserved_objects()),
                (0, 0)
            );
        }
        let storage = budget();
        let native = JpegDecoderConfig::new()
            .job()
            .dyn_controlled_decoder(&[], storage.clone())
            .unwrap();
        let mut session = PolicyDecoder::new(native, PolicySet::new());
        let mut sink = Sink::default();
        let error = drive_from_slice(&mut session, &bytes[..bytes.len() - 2], &mut sink, None, 31)
            .unwrap_err();
        assert!(zencodec::find_cause::<zencodec::CodecError>(&error).is_some());
        assert_eq!(sink.effects, 0);
        assert_eq!(
            (storage.reserved_bytes(), storage.reserved_objects()),
            (0, 0)
        );

        let native = JpegDecoderConfig::new()
            .job()
            .dyn_controlled_decoder(&[], storage.clone())
            .unwrap();
        let mut session = PolicyDecoder::new(
            native,
            |q: Question<'_>| -> Result<Decision, At<Infallible>> {
                if let Question::Boundary { facts, .. } = q
                    && facts.state == InterpretationState::Final
                {
                    panic!("application refusal panic");
                }
                Ok(Decision::UsePreset)
            },
        );
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drive_from_slice(
                &mut session,
                &bytes,
                &mut sink,
                None,
                31
            )))
            .is_err()
        );
        assert_eq!(sink.effects, 0);
        assert_eq!(
            (storage.reserved_bytes(), storage.reserved_objects()),
            (0, 0)
        );
        assert!(matches!(
            session.step(Input::empty(), &mut sink, Some(&zencodec::NoPulse)),
            Err(StepError::Finished)
        ));
    }
}

#[test]
fn crop_is_refused_before_input() {
    let job = JpegDecoderConfig::new()
        .job()
        .with_crop_hint(zenpixels::PixelRect::new(0, 0, 3, 3));
    let storage = budget();
    let error = match job.dyn_controlled_decoder(&[], storage.clone()) {
        Ok(_) => panic!("unqualified route"),
        Err(e) => e,
    };
    assert_eq!(
        zencodec::find_cause::<ControlError>(&*error),
        Some(&ControlError::NotControlled)
    );
    assert_eq!(storage.reserved_bytes(), 0);
}

#[test]
fn unqualified_native_float_rows_refuse_before_effects() {
    // Float strip IDCT and the whole-image float IDCT are different algorithms.
    // Until qualified, neither descriptor equality nor a callback may bless it.
    for progressive in [false, true] {
        let bytes = base(progressive);
        for descriptor in [PixelFormat::RGBF32_LINEAR, PixelFormat::RGBAF32_LINEAR] {
            let storage = budget();
            let native = JpegDecoderConfig::new()
                .job()
                .dyn_controlled_decoder(core::slice::from_ref(&descriptor), storage.clone())
                .unwrap();
            let mut seen = false;
            let mut resolver = |q: Question<'_>| -> Result<Decision, At<Infallible>> {
                if let Question::Boundary { facts, choices } = q
                    && facts.state == InterpretationState::Unavailable
                {
                    seen = true;
                    assert!(choices.is_empty());
                    assert_eq!(
                        facts.unavailable,
                        Some(InterpretationUnavailable::UnqualifiedOutput)
                    );
                }
                Ok(Decision::UsePreset)
            };
            let mut session = PolicyDecoder::new(native, &mut resolver);
            let mut sink = Sink::default();
            assert!(drive_from_slice(&mut session, &bytes, &mut sink, None, 17).is_err());
            assert_eq!(sink.effects, 0);
            assert_eq!(storage.reserved_bytes(), 0);
            drop(session);
            assert!(seen);
        }
    }
}

#[test]
fn ordinary_float_rgb_strips_compact_rgba_and_keep_linear_labels() {
    for progressive in [false, true] {
        let bytes = base(progressive);
        let mut rgb = JpegDecoderConfig::new()
            .job()
            .streaming_decoder(Cow::Borrowed(&bytes), &[PixelFormat::RGBF32_LINEAR])
            .unwrap();
        let mut rgba = JpegDecoderConfig::new()
            .job()
            .streaming_decoder(Cow::Borrowed(&bytes), &[PixelFormat::RGBAF32_LINEAR])
            .unwrap();
        while let Some((y, rgb)) = rgb.next_batch().unwrap() {
            let (ry, rgba) = rgba.next_batch().unwrap().unwrap();
            assert_eq!(y, ry);
            assert_eq!(rgb.format(), &PixelFormat::RGBF32_LINEAR);
            assert_eq!(
                rgba.format(),
                &PixelFormat::RGBAF32_LINEAR
                    .with_alpha(zenpixels::AlphaMode::Opaque)
                    .unwrap()
            );
            assert_eq!(rgb.height(), rgba.height());
            for row in 0..rgb.height() {
                for (rgb, rgba) in rgb
                    .row(row)
                    .as_chunks::<12>()
                    .0
                    .iter()
                    .zip(rgba.row(row).as_chunks::<16>().0.iter())
                {
                    assert_eq!(rgb, &rgba[..12]);
                    assert_eq!(&rgba[12..], &1.0f32.to_ne_bytes());
                }
            }
        }
        assert!(rgba.next_batch().unwrap().is_none());
    }
}

#[test]
fn grayscale_byte_rows_match_the_native_decoder() {
    let stride = WIDTH as usize + 17;
    let raw: Vec<u8> = (0..stride * HEIGHT as usize)
        .map(|i| (i ^ (i / stride * 13)) as u8)
        .collect();
    for progressive in [false, true] {
        let bytes = JpegEncoderConfig::new()
            .with_progressive(progressive)
            .encode(
                PixelView::new(&raw, WIDTH, HEIGHT, stride, &zenpixels::formats::GRAY8_SRGB)
                    .unwrap(),
            )
            .unwrap();
        let mut oracle = jpeg_decoder::Decoder::new(std::io::Cursor::new(bytes.data()));
        let oracle_pixels = oracle.decode().expect("independent grayscale decoder");
        assert_eq!(oracle_pixels.len(), WIDTH as usize * HEIGHT as usize);
        let direct = JpegDecoderConfig::new().decode(bytes.data()).unwrap();
        assert_eq!(direct.pixels().format(), &PixelFormat::GRAY8_SRGB);
        let native = JpegDecoderConfig::new()
            .job()
            .dyn_controlled_decoder(&[], budget())
            .unwrap();
        let mut session = PolicyDecoder::new(native, PolicySet::new());
        let mut sink = CollectSink::new();
        let result = drive_from_slice(&mut session, bytes.data(), &mut sink, None, 7);
        assert!(
            result.is_ok(),
            "progressive={progressive}, result={result:?}, markers={:?}",
            zenjpeg::container::iter(bytes.data())
                .filter(|s| matches!(
                    s.kind,
                    zenjpeg::container::MarkerKind::Sof(_) | zenjpeg::container::MarkerKind::Dri
                ))
                .map(|s| (s.kind, s.payload))
                .collect::<Vec<_>>()
        );
        let actual = sink.as_pixel_view().unwrap();
        assert_eq!(actual.format(), direct.pixels().format());
        for y in 0..HEIGHT {
            assert_eq!(actual.row(y), direct.pixels().row(y));
        }
    }
}

#[test]
fn limits_and_job_cancellation_precede_pixel_effects() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use zencodec::ResourceLimits;
    struct Cancel(Arc<AtomicBool>);
    impl zencodec::enough::Stop for Cancel {
        fn check(&self) -> Result<(), zencodec::enough::StopReason> {
            if self.0.load(Ordering::SeqCst) {
                Err(zencodec::enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }
    let bytes = base(true);
    for limits in [
        ResourceLimits::none().with_max_width(WIDTH - 1),
        ResourceLimits::none().with_max_height(HEIGHT - 1),
        ResourceLimits::none().with_max_input_bytes(bytes.len() as u64 - 1),
        ResourceLimits::none().with_max_output(u64::from(WIDTH) * u64::from(HEIGHT) * 3 - 1),
    ] {
        let storage = budget();
        let native = JpegDecoderConfig::new()
            .job()
            .with_limits(limits)
            .dyn_controlled_decoder(&[], storage.clone())
            .unwrap();
        let mut session = PolicyDecoder::new(native, PolicySet::new());
        let mut sink = Sink::default();
        let error = drive_from_slice(&mut session, &bytes, &mut sink, None, 7).unwrap_err();
        assert!(zencodec::find_cause::<zencodec::CodecError>(&error).is_some());
        assert_eq!(sink.effects, 0);
        assert_eq!(storage.reserved_bytes(), 0);
    }
    let cancelled = Arc::new(AtomicBool::new(false));
    let storage = budget();
    let native = JpegDecoderConfig::new()
        .job()
        .with_pulse(zencodec::how_far::SharedPulse::new(
            zencodec::how_far::StopOnly::new(Cancel(cancelled.clone())),
        ))
        .dyn_controlled_decoder(&[], storage.clone())
        .unwrap();
    let mut session = PolicyDecoder::new(
        native,
        |q: Question<'_>| -> Result<Decision, At<Infallible>> {
            if let Question::Boundary { facts, .. } = q
                && facts.state == InterpretationState::Final
            {
                cancelled.store(true, Ordering::SeqCst);
            }
            Ok(Decision::UsePreset)
        },
    );
    let mut sink = Sink::default();
    assert!(drive_from_slice(&mut session, &bytes, &mut sink, None, 7).is_err());
    assert_eq!(sink.effects, 0);
    assert_eq!(storage.reserved_bytes(), 0);
}

#[test]
fn absent_or_noop_per_call_control_keeps_owned_timeout_and_terminal_release() {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    struct Deadline(Arc<AtomicBool>);
    impl zencodec::enough::Stop for Deadline {
        fn check(&self) -> Result<(), zencodec::enough::StopReason> {
            if self.0.load(Ordering::SeqCst) {
                Err(zencodec::enough::StopReason::TimedOut)
            } else {
                Ok(())
            }
        }
    }
    for progressive in [false, true] {
        let bytes = base(progressive);
        for pulse in [None, Some(&zencodec::NoPulse as &dyn zencodec::Pulse)] {
            let expired = Arc::new(AtomicBool::new(false));
            let storage = budget();
            let native = JpegDecoderConfig::new()
                .job()
                .with_pulse(zencodec::SharedPulse::new(
                    zencodec::how_far::StopOnly::new(Deadline(expired.clone())),
                ))
                .dyn_controlled_decoder(&[], storage.clone())
                .unwrap();
            let mut session = PolicyDecoder::new(
                native,
                |question: Question<'_>| -> Result<Decision, At<Infallible>> {
                    if let Question::Boundary { facts, .. } = question
                        && facts.state == InterpretationState::Final
                    {
                        expired.store(true, Ordering::SeqCst);
                    }
                    Ok(Decision::UsePreset)
                },
            );
            let mut sink = Sink::default();
            let error = drive_from_slice(&mut session, &bytes, &mut sink, pulse, 7).unwrap_err();
            let cause = zencodec::find_cause::<zencodec::CodecError>(&error).unwrap();
            assert_eq!(
                cause.category(),
                zencodec::ErrorCategory::Stopped(zencodec::enough::StopReason::TimedOut)
            );
            assert_eq!(sink.effects, 0);
            assert_eq!(
                (storage.reserved_bytes(), storage.reserved_objects()),
                (0, 0)
            );
            expired.store(false, Ordering::SeqCst);
            assert!(matches!(
                session.step(Input::empty(), &mut sink, None),
                Err(StepError::Finished)
            ));
            assert_eq!(sink.effects, 0);
        }
    }
}

#[test]
fn complete_probe_establishes_plain_image_scope_and_preserves_late_auxiliary_signals() {
    fn marker(number: u8, payload: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0xff, number];
        bytes.extend(u16::try_from(payload.len() + 2).unwrap().to_be_bytes());
        bytes.extend(payload);
        bytes
    }
    for progressive in [false, true] {
        let bytes = base(progressive);
        let job = JpegDecoderConfig::new().job();
        assert!(matches!(
            job.probe(&bytes).unwrap().gain_map,
            zencodec::gainmap::GainMapPresence::Unknown
        ));
        let plain = job.probe_full(&bytes).unwrap();
        assert!(matches!(
            plain.gain_map,
            zencodec::gainmap::GainMapPresence::Absent
        ));
        assert!(matches!(plain.sequence, zencodec::ImageSequence::Single));
        for signal in [
            marker(0xe2, b"MPF\0unresolved"),
            marker(0xe2, b"urn:iso:std:iso:ts:21496:-1\0\0\0"),
            marker(
                0xe1,
                b"http://ns.adobe.com/xap/1.0/\0<x hdrgm:Version='1.0'/>",
            ),
        ] {
            let late = [
                &bytes[..bytes.len() - 2],
                signal.as_slice(),
                &bytes[bytes.len() - 2..],
            ]
            .concat();
            let full = job.probe_full(&late).unwrap();
            assert!(matches!(
                full.gain_map,
                zencodec::gainmap::GainMapPresence::Unknown
            ));
            assert!(full.supplements.gain_map || full.supplements.auxiliary);
        }
        let multiple = [bytes.as_slice(), bytes.as_slice()].concat();
        let full = job.probe_full(&multiple).unwrap();
        assert!(matches!(
            full.sequence,
            zencodec::ImageSequence::Multi {
                image_count: Some(2),
                ..
            }
        ));
        assert!(full.supplements.auxiliary);
        assert!(matches!(
            full.gain_map,
            zencodec::gainmap::GainMapPresence::Unknown
        ));
    }
}

#[test]
fn non_square_jfif_aspect_survives_header_and_full_decode_info() {
    use zenjpeg::decoder::{DensityUnits, JfifInfo};
    use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig as NativeConfig, PixelLayout};
    for (x, y) in [(120, 80), (80, 120), (65535, 1), (1, 65535), (1, 1)] {
        let native = NativeConfig::ycbcr(90.0, ChromaSubsampling::Quarter);
        let segments = native
            .get_segments()
            .cloned()
            .unwrap_or_default()
            .set_jfif(JfifInfo {
                version_major: 1,
                version_minor: 2,
                density_units: DensityUnits::None,
                x_density: x,
                y_density: y,
            });
        let data = native
            .with_segments(segments)
            .encode_bytes(&[19, 83, 201].repeat(17 * 9), 17, 9, PixelLayout::Rgb8Srgb)
            .unwrap();
        let config = JpegDecoderConfig::new();
        let probe = config.clone().job().probe_full(&data).unwrap();
        let decoded = config.decode(&data).unwrap();
        let expected = (x != y).then_some(zencodec::Resolution {
            x: x.into(),
            y: y.into(),
            unit: zencodec::ResolutionUnit::Unknown,
        });
        assert_eq!(probe.resolution, expected);
        assert_eq!(decoded.info().resolution, expected);
    }
}

#[test]
fn controlled_grayscale_fixtures_match_reference_raster_hashes() {
    use sha2::{Digest, Sha256};
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("support/native_manifest.json")).unwrap();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds/native");
    let mut checked = 0;
    for entry in manifest.as_array().unwrap() {
        if entry["args"][1] != "8" || entry["args"][2] != "1" {
            continue;
        }
        let name = entry["name"].as_str().unwrap();
        let data = std::fs::read(root.join(format!("{name}.jpg"))).unwrap();
        let native = JpegDecoderConfig::new()
            .job()
            .dyn_controlled_decoder(&[PixelFormat::GRAY8_SRGB], budget())
            .unwrap();
        let mut session = PolicyDecoder::new(native, PolicySet::new());
        let mut sink = CollectSink::new();
        drive_from_slice(&mut session, &data, &mut sink, None, 7).unwrap();
        let pixels = sink.as_pixel_view().unwrap();
        assert_eq!(pixels.format(), &PixelFormat::GRAY8_SRGB);
        let mut hash = Sha256::new();
        for y in 0..pixels.height() {
            for &sample in pixels.row(y) {
                hash.update(u16::from(sample).to_be_bytes());
            }
        }
        assert_eq!(
            hash.finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            entry["samples_sha256"].as_str().unwrap(),
            "{name}"
        );
        checked += 1;
    }
    assert_eq!(checked, 2);
}

#[test]
fn controlled_admission_refuses_small_storage_and_unqualified_headers() {
    let error = match JpegDecoderConfig::new()
        .job()
        .dyn_controlled_decoder(&[], StorageBudget::new(0, 0))
    {
        Ok(_) => panic!("zero storage admitted"),
        Err(error) => error,
    };
    assert!(zencodec::find_cause::<zencodec::storage::BudgetError>(&*error).is_some());
    let mut policy = JpegDecoderConfig::new().job();
    for denied in [
        DecodePolicy::none().with_allow_truncated(true),
        DecodePolicy::none().with_strict(true),
    ] {
        assert_eq!(
            policy.try_set_policy(denied),
            Err(zencodec::UnsupportedOperation::DecodePolicy)
        );
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds/native");
    for name in ["01-p12-c1-sof30-mode0-s1", "15-p8-c4-sof30-mode0-s1"] {
        let data = std::fs::read(root.join(format!("{name}.jpg"))).unwrap();
        let native = JpegDecoderConfig::new()
            .job()
            .dyn_controlled_decoder(&[], budget())
            .unwrap();
        let mut session = PolicyDecoder::new(native, PolicySet::new());
        let mut sink = Sink::default();
        assert!(drive_from_slice(&mut session, &data, &mut sink, None, 7).is_err());
        assert_eq!(sink.effects, 0);
    }
    let data = base(false);
    let incomplete = [&data[..2], &part(&profile()[..32], 1, 2), &data[2..]].concat();
    let native = JpegDecoderConfig::new()
        .job()
        .dyn_controlled_decoder(&[], budget())
        .unwrap();
    let mut session = PolicyDecoder::new(native, PolicySet::new());
    let mut sink = Sink::default();
    assert!(drive_from_slice(&mut session, &incomplete, &mut sink, None, 7).is_err());
    assert_eq!(sink.effects, 0);
    let ordinary_app2 = [
        &data[..2],
        &[0xff, 0xe2, 0, 5, b'x', b'y', b'z'],
        &data[2..],
    ]
    .concat();
    let native = JpegDecoderConfig::new()
        .job()
        .dyn_controlled_decoder(&[], budget())
        .unwrap();
    let mut session = PolicyDecoder::new(native, PolicySet::new());
    let mut sink = Sink::default();
    drive_from_slice(&mut session, &ordinary_app2, &mut sink, None, 7).unwrap();
}

#[test]
fn controlled_xyb_refusal_precedes_output() {
    let mut config = JpegEncoderConfig::new();
    *config.inner_mut() =
        zenjpeg::encode::EncoderConfig::xyb(87.0, zenjpeg::encode::XybSubsampling::Full);
    let raw = [17, 31, 61].repeat(16);
    let bytes = config
        .encode(PixelView::new(&raw, 4, 4, 12, &zenpixels::formats::RGB8_SRGB).unwrap())
        .unwrap();
    let native = JpegDecoderConfig::new()
        .job()
        .dyn_controlled_decoder(&[], budget())
        .unwrap();
    let mut session = PolicyDecoder::new(native, PolicySet::new());
    let mut sink = Sink::default();
    assert!(drive_from_slice(&mut session, bytes.data(), &mut sink, None, 7).is_err());
    assert_eq!(sink.effects, 0);
}

#[test]
fn linear_grayscale_streaming_rows_match_native_samples() {
    for progressive in [false, true] {
        let raw: Vec<u8> = (0..WIDTH * HEIGHT)
            .map(|i| (i ^ (i / WIDTH * 13)) as u8)
            .collect();
        let bytes = JpegEncoderConfig::new()
            .with_progressive(progressive)
            .encode(
                PixelView::new(
                    &raw,
                    WIDTH,
                    HEIGHT,
                    WIDTH as usize,
                    &zenpixels::formats::GRAY8_SRGB,
                )
                .unwrap(),
            )
            .unwrap()
            .into_vec();
        // Match the requested precision. The default Srgb8 reader deliberately
        // linearizes rounded bytes, covered separately in colorspace_paths.
        let config =
            zenjpeg::decode::DecodeConfig::new().with_output(zenjpeg::decoder::Output::Pixels {
                format: Some(zenjpeg::decode::PixelFormat::Gray),
                target: zenjpeg::decode::OutputTarget::LinearF32,
            });
        let full = config.decode(&bytes, enough::Unstoppable).unwrap();
        let mut native = config.scanline_reader(&bytes).unwrap();
        let mut expected = vec![0.0f32; (WIDTH * HEIGHT) as usize];
        assert_eq!(
            native
                .read_rows_gray_linear_f32(imgref::ImgRefMut::new(
                    &mut expected,
                    WIDTH as usize,
                    HEIGHT as usize
                ))
                .unwrap(),
            HEIGHT as usize
        );
        assert_eq!(
            bytemuck::cast_slice::<f32, u8>(&expected),
            bytemuck::cast_slice::<f32, u8>(full.pixels_f32().unwrap())
        );
        let mut reader = JpegDecoderConfig::new()
            .job()
            .streaming_decoder(Cow::Borrowed(&bytes), &[PixelFormat::GRAYF32_LINEAR])
            .unwrap();
        let mut count = 0;
        while let Some((y, pixels)) = reader.next_batch().unwrap() {
            assert_eq!(pixels.format(), &PixelFormat::GRAYF32_LINEAR);
            for row in 0..pixels.height() {
                assert_eq!(
                    pixels.row(row),
                    bytemuck::cast_slice::<f32, u8>(
                        &expected[((y + row) * WIDTH) as usize..((y + row + 1) * WIDTH) as usize]
                    )
                );
            }
            count += pixels.height();
        }
        assert_eq!(count, HEIGHT);
    }
}

#[test]
fn added_alpha_is_opaque_in_every_advertised_rgba_layout() {
    use zenpixels::AlphaMode;
    let codecs = CodecSet::new().with_decoder(JpegDecoderConfig::new());
    for progressive in [false, true] {
        let bytes = base(progressive);
        for straight in [
            PixelFormat::RGBA8_SRGB,
            PixelFormat::BGRA8_SRGB,
            PixelFormat::RGBA16_SRGB,
            PixelFormat::RGBAF32_LINEAR,
        ] {
            let expected = straight.clone().with_alpha(AlphaMode::Opaque).unwrap();
            assert!(
                <JpegDecoderConfig as DecoderConfig>::supported_pixel_formats().contains(&expected)
            );
            let actual = DecodeOptions::new()
                .require_pixel_format(expected.clone())
                .decode(&codecs, &bytes)
                .unwrap();
            assert_eq!(actual.pixel_format(), &expected);
            let width = expected.layout().sample().byte_size();
            let max: &[u8] = match width {
                1 => &[255],
                2 => &u16::MAX.to_ne_bytes(),
                4 => &1f32.to_ne_bytes(),
                _ => unreachable!(),
            };
            for y in 0..actual.height() {
                for pixel in actual.pixels().row(y).chunks_exact(4 * width) {
                    assert_eq!(&pixel[3 * width..], max);
                }
            }
            let error = DecodeOptions::new()
                .require_pixel_format(straight.clone())
                .decode(&codecs, &bytes)
                .unwrap_err();
            assert!(matches!(
                error.error(),
                zencodec::operation::OperationError::OutputPixelFormat { requested, actual }
                    if **requested == straight && **actual == expected
            ));
        }
    }
}

#[test]
fn advertised_rgba_float_decode_preserves_rgb_bits_and_supplies_opaque_alpha() {
    for progressive in [false, true] {
        let bytes = base(progressive);
        let config = JpegDecoderConfig::new();
        assert!(
            <JpegDecoderConfig as DecoderConfig>::supported_pixel_formats().contains(
                &PixelFormat::RGBAF32_LINEAR
                    .with_alpha(zenpixels::AlphaMode::Opaque)
                    .unwrap()
            )
        );
        let rgb = config
            .clone()
            .job()
            .decoder(Cow::Borrowed(&bytes), &[PixelFormat::RGBF32_LINEAR])
            .unwrap()
            .decode()
            .unwrap();
        for preferred in [
            vec![PixelFormat::RGBAF32_LINEAR],
            vec![PixelFormat::RGBAF32_LINEAR, PixelFormat::RGBF32_LINEAR],
        ] {
            let rgba = config
                .clone()
                .job()
                .decoder(Cow::Borrowed(&bytes), &preferred)
                .unwrap()
                .decode()
                .unwrap();
            assert_eq!(
                rgba.pixels().format(),
                &PixelFormat::RGBAF32_LINEAR
                    .with_alpha(zenpixels::AlphaMode::Opaque)
                    .unwrap()
            );
            assert_eq!((rgba.width(), rgba.height()), (rgb.width(), rgb.height()));
            assert_eq!(rgba.metadata(), rgb.metadata());
            for y in 0..rgba.height() {
                for (actual, expected) in rgba
                    .pixels()
                    .row(y)
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(rgb.pixels().row(y).as_chunks::<12>().0.iter())
                {
                    assert_eq!(&actual[..12], expected);
                    assert_eq!(&actual[12..], &1.0f32.to_ne_bytes());
                }
            }
        }
        let codecs = CodecSet::new().with_decoder(config);
        let checked = DecodeOptions::new()
            .require_pixel_format(
                PixelFormat::RGBAF32_LINEAR
                    .with_alpha(zenpixels::AlphaMode::Opaque)
                    .unwrap(),
            )
            .decode(&codecs, &bytes)
            .unwrap();
        assert_eq!(
            checked.pixels().format(),
            &PixelFormat::RGBAF32_LINEAR
                .with_alpha(zenpixels::AlphaMode::Opaque)
                .unwrap()
        );
    }
}

#[test]
fn ranked_native_output_does_not_promote_a_later_float_preference() {
    for progressive in [false, true] {
        let bytes = base(progressive);
        for preferred in [
            [PixelFormat::RGB8_SRGB, PixelFormat::RGBF32_LINEAR],
            [PixelFormat::RGBA8_SRGB, PixelFormat::RGBAF32_LINEAR],
            [PixelFormat::RGBF32_LINEAR, PixelFormat::RGB8_SRGB],
            [PixelFormat::RGBAF32_LINEAR, PixelFormat::RGBA8_SRGB],
        ] {
            let config = JpegDecoderConfig::new();
            let expected = config
                .clone()
                .job()
                .decoder(Cow::Borrowed(&bytes), &preferred[..1])
                .unwrap()
                .decode()
                .unwrap();
            let actual = DecodeOptions::new()
                .prefer_pixel_formats(preferred.to_vec())
                .decode(&CodecSet::new().with_decoder(config), &bytes)
                .unwrap();
            assert_eq!(
                actual.pixels().format(),
                expected.pixels().format(),
                "progressive={progressive}, preferred={preferred:?}"
            );
            assert_eq!(actual.metadata(), expected.metadata());
            for row in 0..actual.height() {
                assert_eq!(actual.pixels().row(row), expected.pixels().row(row));
            }
        }
    }
}

#[test]
fn completion_retains_native_metadata_and_ancillary_owners() {
    use zenjpeg::decoder::DecodedExtras;
    for (progressive, late) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut bytes = base(progressive);
        let payload = b"completion comment";
        let mut comment = vec![0xff, 0xfe];
        comment.extend(u16::try_from(payload.len() + 2).unwrap().to_be_bytes());
        comment.extend(payload);
        let pos = if late { bytes.len() - 2 } else { 2 };
        bytes.splice(pos..pos, comment);
        let config = JpegDecoderConfig::new();
        let direct = config
            .clone()
            .job()
            .decoder(Cow::Borrowed(&bytes), &[PixelFormat::RGB8_SRGB])
            .unwrap()
            .decode()
            .unwrap();
        let native = config
            .job()
            .dyn_controlled_decoder(&[PixelFormat::RGB8_SRGB], budget())
            .unwrap();
        let mut resolver =
            |_q: Question<'_>| -> Result<Decision, At<Infallible>> { Ok(Decision::UsePreset) };
        let mut session = PolicyDecoder::new(native, &mut resolver);
        assert!(session.take_details().is_none());
        let mut sink = Sink::default();
        drive_from_slice(&mut session, &bytes, &mut sink, None, 7).unwrap();
        let details = session.take_details().expect("native completion owner");
        assert!(session.take_details().is_none());
        assert_eq!(details.info.width, WIDTH);
        assert_eq!(details.info.height, HEIGHT);
        let actual = details
            .extensions
            .get::<DecodedExtras>()
            .expect("native extras");
        let expected = direct.extras::<DecodedExtras>().unwrap();
        let segments = |extra: &DecodedExtras| {
            extra
                .segments()
                .iter()
                .map(|s| (s.marker, s.segment_type, s.data.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(segments(actual), segments(expected));
        assert!(actual.segments().iter().any(|s| s.data == payload));
        assert_eq!(
            actual.secondary_images().len(),
            expected.secondary_images().len()
        );
        assert_eq!(
            details.source_encoding.is_some(),
            direct.source_encoding_details().is_some()
        );
        let raster = sink.output.as_pixel_view().unwrap();
        for y in 0..HEIGHT {
            assert_eq!(raster.row(y), direct.pixels().row(y));
        }
    }
}

#[test]
fn completion_retains_embedded_mpf_image_bytes() {
    use zenjpeg::decoder::DecodedExtras;
    use zenjpeg::decoder::MpfImageType;
    use zenjpeg::encode::EncoderSegments;
    use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig as NativeEncoder, PixelLayout};
    let secondary = base(false);
    let segments = EncoderSegments::new().add_mpf_image(secondary.clone(), MpfImageType::Undefined);
    let mut encoder = NativeEncoder::ycbcr(87, ChromaSubsampling::None)
        .with_segments(segments)
        .encode_from_bytes(WIDTH, HEIGHT, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder
        .push_packed(
            &vec![73; WIDTH as usize * HEIGHT as usize * 3],
            enough::Unstoppable,
        )
        .unwrap();
    let bytes = encoder.finish().unwrap();
    let config = JpegDecoderConfig::new();
    let direct = config
        .clone()
        .job()
        .decoder(Cow::Borrowed(&bytes), &[])
        .unwrap()
        .decode()
        .unwrap();
    let native = config.job().dyn_controlled_decoder(&[], budget()).unwrap();
    let mut resolver =
        |_q: Question<'_>| -> Result<Decision, At<Infallible>> { Ok(Decision::UsePreset) };
    let mut session = PolicyDecoder::new(native, &mut resolver);
    let mut sink = Sink::default();
    drive_from_slice(&mut session, &bytes, &mut sink, None, 7).unwrap();
    let details = session.take_details().unwrap();
    let actual = details.extensions.get::<DecodedExtras>().unwrap();
    let expected = direct.extras::<DecodedExtras>().unwrap();
    assert_eq!(expected.secondary_images().len(), 1);
    assert_eq!(actual.secondary_images().len(), 1);
    assert_eq!(actual.secondary_images()[0].data, secondary);
    assert_eq!(
        actual.secondary_images()[0].data,
        expected.secondary_images()[0].data
    );
}

#[test]
fn controlled_decode_marks_qybr_unsupported_color() {
    use zenjpeg::encoder::{EncoderConfig as NativeEncoder, PixelLayout, QYbrSubsampling};

    let rgb = vec![128u8; 16 * 16 * 3];
    let qybr = NativeEncoder::qybr(85.0, QYbrSubsampling::ByQuarter)
        .encode_bytes(&rgb, 16, 16, PixelLayout::Rgb8Srgb)
        .unwrap();
    let config = JpegDecoderConfig::new();
    let native = config.job().dyn_controlled_decoder(&[], budget()).unwrap();
    let mut resolver =
        |_q: Question<'_>| -> Result<Decision, At<Infallible>> { Ok(Decision::UsePreset) };
    let mut session = PolicyDecoder::new(native, &mut resolver);
    let mut sink = Sink::default();
    let err = drive_from_slice(&mut session, &qybr, &mut sink, None, 64)
        .expect_err("controlled decode must decline QYbr as UnsupportedColor");
    assert!(format!("{err:?}").contains("UnsupportedColor"));
    assert_eq!(sink.effects, 0);
}

#[test]
fn controlled_decode_allow_exif_false_preserves_orientation() {
    use zencodec::decode::DecodePolicy;
    use zencodec::{Orientation, OrientationHint};
    use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig as NativeEncoder, Exif, PixelLayout};

    let rgb = vec![128u8; 24 * 16 * 3];
    let mut orient_exif = zenmeta::exif::Exif::new(zenmeta::exif::TextEncoding::Ascii);
    orient_exif.set_orientation(Orientation::Rotate90);
    let oriented = NativeEncoder::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .request()
        .exif(Exif::raw(zenmeta::exif::serialize(&orient_exif)))
        .encode_bytes(&rgb, 24, 16, PixelLayout::Rgb8Srgb)
        .unwrap();

    let no_exif = DecodePolicy::none().with_allow_exif(false);
    let native = JpegDecoderConfig::new()
        .job()
        .with_orientation(OrientationHint::Preserve)
        .try_with_policy(no_exif)
        .unwrap()
        .dyn_controlled_decoder(&[], budget())
        .unwrap();
    let mut resolver =
        |_q: Question<'_>| -> Result<Decision, At<Infallible>> { Ok(Decision::UsePreset) };
    let mut session = PolicyDecoder::new(native, &mut resolver);
    let mut sink = Sink::default();
    drive_from_slice(&mut session, &oriented, &mut sink, None, 64).unwrap();
    let details = session.take_details().unwrap();
    assert!(details.info.embedded_metadata.exif.is_none());
    assert_eq!(details.info.orientation, Orientation::Rotate90);
}
