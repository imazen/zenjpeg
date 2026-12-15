use super::*;
use zencodec::decode::{DecodePolicy, OutputInfo, StepError};
use zencodec::encode::{EncodeDeclaration, EncodeJob, RowEncoder};
use zencodec::{ImageInfo, MetadataPolicy};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig as NativeConfig, HuffmanStrategy};
use zenpixels::{SampleLayout, formats};

fn row_config() -> JpegEncoderConfig {
    witnesses::config(82.0, ChromaSubsampling::Quarter, 1)
}

fn stored_decoder() -> zenjpeg::JpegDecodeJob {
    JpegDecoderConfig::new()
        .job()
        .with_orientation(OrientationHint::Preserve)
}

fn gray_image(width: u32, height: u32) -> Result<Vec<u8>, Error> {
    let samples: Vec<_> = (0..width * height)
        .map(|i| i.wrapping_mul(157) as u8)
        .collect();
    let data = NativeConfig::grayscale(90.0)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .encode_bytes(
            &samples,
            width,
            height,
            zenjpeg::encoder::PixelLayout::Gray8Srgb,
        )?;
    Ok(data)
}

fn gray_profile() -> Vec<u8> {
    use zenpixels_convert::icc_profiles::SynthesizedIcc;
    match SynthesizedIcc::for_gray_cicp(zencodec::Cicp::new(1, 8, 0, true)) {
        SynthesizedIcc::Profile(bytes) => bytes.into_owned(),
        other => panic!("expected a linear gray profile, got {other:?}"),
    }
}

#[test]
fn push_preserves_cmyk_codes_and_reports_no_baked_orientation() -> Result<(), Error> {
    let data = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/testdata/cymk.jpg"
    ))?;
    let expected = stored_decoder()
        .decoder(Cow::Borrowed(&data), &[])?
        .decode()?;
    assert_eq!(
        expected.pixels().format().layout().order(),
        zenpixels::ChannelOrder::CmykInverted
    );
    let mut sink = CollectSink::new();
    let done = stored_decoder().push_decoder(Cow::Borrowed(&data), &mut sink, &[])?;
    assert_pixels(&sink, &done, &expected);
    assert_eq!(done.orientation_applied, Orientation::Identity);
    Ok(())
}

#[test]
fn push_missing_eoi_obeys_strictness_without_publishing_in_strict_mode() -> Result<(), Error> {
    let data = base(false);
    let missing = data.strip_suffix(&[0xff, 0xd9]).unwrap();
    let expected = stored_decoder()
        .decoder(Cow::Borrowed(&data), &[])?
        .decode()?;
    let mut sink = CollectSink::new();
    let mut config = JpegDecoderConfig::new();
    *config.inner_mut() = config
        .inner()
        .clone()
        .strictness(zenjpeg::decoder::Strictness::Permissive);
    let done = config
        .job()
        .with_orientation(OrientationHint::Preserve)
        .push_decoder(Cow::Borrowed(missing), &mut sink, &[])?;
    assert_pixels(&sink, &done, &expected);

    let mut sink = CollectSink::new();
    let error = stored_decoder()
        .try_with_policy(DecodePolicy::none().with_allow_truncated(false))?
        .push_decoder(Cow::Borrowed(missing), &mut sink, &[])
        .expect_err("strict push requires primary EOI");
    assert!(
        error
            .to_string()
            .contains("full primary-image metadata inspection")
    );
    assert!(sink.bytes().is_empty() && sink.as_pixel_view().is_none());
    Ok(())
}

#[cfg(any(feature = "lcms", feature = "moxcms"))]
#[test]
fn correction_request_keeps_existing_xyb_gray_and_untagged_push_behavior() -> Result<(), Error> {
    let mut correction = JpegDecoderConfig::new();
    *correction.inner_mut() = correction
        .inner()
        .clone()
        .correct_color(Some(zenjpeg::decoder::TargetColorSpace::Srgb));
    let gray = gray_image(WIDTH, HEIGHT)?;
    let gray = insert(&gray, 2, &icc_part(&gray_profile(), 1, 1));
    let rgb = base(false);
    let mut xyb = JpegEncoderConfig::new();
    *xyb.inner_mut() =
        NativeConfig::xyb(90.0, zenjpeg::encoder::XybSubsampling::BQuarter).progressive(false);
    let xyb = xyb.encode(pixels(&raw()))?.into_vec();

    for (input, layout, icc) in [
        (&gray, SampleLayout::GRAY8, true),
        (&rgb, SampleLayout::RGB8, false),
        (&xyb, SampleLayout::RGB8, true),
    ] {
        let baseline = stored_decoder()
            .decoder(Cow::Borrowed(input), &[])?
            .decode()?;
        assert_eq!(baseline.info().source_color.icc_profile.is_some(), icc);
        let mut sink = CollectSink::new();
        let done = correction
            .clone()
            .job()
            .with_orientation(OrientationHint::Preserve)
            .push_decoder(Cow::Borrowed(input), &mut sink, &[])?;
        assert_eq!(done.native_format.layout(), layout);
        assert_pixels(&sink, &done, &baseline);
    }
    Ok(())
}

#[test]
fn gray_source_icc_drop_refuses_without_reinterpreting_tone_curve() -> Result<(), Error> {
    let gray = gray_image(WIDTH, HEIGHT)?;
    let tagged = insert(&gray, 2, &icc_part(&gray_profile(), 1, 1));
    let info = stored_decoder().probe_full(&tagged)?;
    let format = zencodec::helpers::pixel_format_for_decoded_pixels(
        SampleLayout::GRAY8,
        &info.source_color,
        None,
    )?;
    let declaration = EncodeDeclaration::new(WIDTH, HEIGHT, format);
    let mut fields = zencodec::advanced::MetadataFields::KEEP_ALL;
    fields.icc = zencodec::IccRetention::Drop;
    let kept = row_config().job().native_row_encoder_header_bound(
        &declaration,
        &info,
        MetadataPolicy::PreserveExact,
        4096,
    )?;
    assert!(marker::iter(kept.pending_output()).any(|span| span.kind == MarkerKind::App(2)));
    let error = row_config()
        .job()
        .native_row_encoder_header_bound(&declaration, &info, MetadataPolicy::Custom(fields), 4096)
        .expect_err("the gray transfer function requires its profile");
    assert!(
        error
            .to_string()
            .contains("without its color interpretation")
    );
    Ok(())
}

#[test]
fn row_plan_and_tiny_native_header_agree_with_ordinary_jpeg_output() -> Result<(), Error> {
    let config = row_config();
    let data = gray_image(9, 7)?;
    let decoded = stored_decoder()
        .decoder(Cow::Borrowed(&data), &[])?
        .decode()?;
    let info = stored_decoder().probe_full(&data)?;
    let declaration = EncodeDeclaration::new(9, 7, formats::GRAY8_SRGB.clone());
    let job = config.clone().job();
    let expected = job.plan_encode(&declaration)?;
    let mut generic = job.row_encoder(&declaration)?;
    assert_eq!(&expected, generic.plan());
    assert!(
        generic.pending_output().is_empty(),
        "generic one-strip encode finishes only at EOF"
    );
    generic.push_rows(decoded.pixels())?;
    let generic = generic.finish()?;

    let mut output = Vec::new();
    native_transfer(&data, 1, &mut output)?;
    witnesses::oracle(&output, 9, 7)?;
    assert_eq!(
        output,
        generic.data(),
        "small native path emits the exact ordinary header and scan"
    );
    let pulse = zencodec::SharedPulse::new(zencodec::how_far::StopOnly::new(enough::Unstoppable));
    let mut with_pulse = config
        .job()
        .with_pulse(pulse)
        .native_row_encoder_header_bound(
            &declaration,
            &info,
            MetadataPolicy::PreserveExact,
            4096,
        )?;
    let mut reader = zenjpeg::decoder::Decoder::new()
        .num_threads(1)
        .scanline_reader(&data)?;
    let provisional = zenpixels::ColorSpace::gray(
        zenpixels::Transfer::Unknown,
        zenpixels::SignalRange::Full,
        declaration.pixel_format.color().alpha(),
        None,
    );
    while let Some(strip) = reader.next_native_strip()? {
        // The deferred writer accepts the Gray codes with provisional color.
        // The original source descriptor is committed below with completion.
        with_pulse.push_planar(strip.with_color(provisional.clone()))?;
    }
    let done = OutputInfo::full_decode(9, 7, formats::GRAY8_SRGB.clone());
    let completed = with_pulse.finish_verified(&done, &info)?;
    assert_eq!(completed.data(), output);
    assert_eq!(info.source_color.channel_count, Some(1));
    Ok(())
}

#[test]
fn policy_suppression_buffers_packed_rows_and_blocks_native_admission() -> Result<(), Error> {
    let input = insert(&base(false), 2, &primary_records());
    let policies = [
        (
            DecodePolicy::none().with_allow_icc(false),
            [false, true, true],
        ),
        (
            DecodePolicy::none().with_allow_exif(false),
            [true, false, true],
        ),
        (
            DecodePolicy::none().with_allow_xmp(false),
            [true, true, false],
        ),
    ];
    for (policy, expected) in policies {
        let mut sink = CollectSink::new().with_deferred_color()?;
        let job = || stored_decoder().try_with_policy(policy);
        let one_shot = job()?.decoder(Cow::Borrowed(&input), &[])?.decode()?;
        let mut decoder = job()?.into_incremental_decoder(&[])?;
        let (done, early, position) = decode_case(&mut decoder, &input, true, 17, &mut sink)?;
        assert!(!early && position == input.len());
        assert_pixels(&sink, &done, &one_shot);
        let info = decoder.info().expect("authoritative deferred metadata");
        assert_eq!(
            [
                info.source_color.icc_profile.is_some(),
                info.embedded_metadata.exif.is_some(),
                info.embedded_metadata.xmp.is_some(),
            ],
            expected
        );
        assert_eq!(info.metadata(), one_shot.info().metadata());

        let error = job()?
            .into_incremental_decoder(&[])?
            .with_native_planar()
            .expect_err("native policy cannot authorize a partial metadata snapshot");
        assert!(
            error
                .to_string()
                .contains("requires an untransformed sequential job")
        );
    }
    Ok(())
}

#[test]
fn native_metadata_admission_accepts_coding_markers_and_refuses_invalid_carriers()
-> Result<(), Error> {
    let input = base(false);
    let square = segment(0xe0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
    let adobe = segment(0xee, b"Adobe\0\x64\0\0\0\0\x01");
    let mut normal = Vec::new();
    assert!(native_transfer(&input, 1, &mut normal)?);
    for marker in [&square, &adobe] {
        let data = insert(&input, 2, marker);
        let mut output = Vec::new();
        assert!(native_transfer(&data, 1, &mut output)?);
        assert_eq!(output, normal);
    }
    witnesses::oracle(&normal, WIDTH, HEIGHT)?;

    let xmp = |xml: &[u8]| {
        segment(
            0xe1,
            &[b"http://ns.adobe.com/xap/1.0/\0".as_slice(), xml].concat(),
        )
    };
    let profile = profile();
    let duplicate_exif = segment(0xe1, b"Exif\0\0MM\0*\0\0\0\x08\0\0\0\0\0\0");
    for markers in [
        [square.as_slice(), square.as_slice()].concat(),
        [adobe.as_slice(), adobe.as_slice()].concat(),
        segment(0xe0, b"private APP0"),
        segment(0xe0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0"),
        segment(0xe0, b"JFIF\0\x01\x01\0\0\x01\0\x01\x01\x01"),
        segment(0xee, b"private APP14"),
        segment(0xee, b"Adobe\0\x64\0\0\0\0\x01\0"),
        segment(0xe1, b"private APP1"),
        segment(0xe2, b"private APP2"),
        segment(0xe1, b"Exif\0\0broken"),
        [duplicate_exif.as_slice(), duplicate_exif.as_slice()].concat(),
        xmp(b""),
        xmp(b"\xff"),
        [xmp(b"<x/>"), xmp(b"<z/>")].concat(),
        segment(0xe2, b"ICC_PROFILE\0"),
        icc_part(&profile, 0, 1),
        icc_part(&profile, 2, 1),
        icc_part(&[], 1, 1),
        [icc_part(&profile, 1, 2), icc_part(&profile, 2, 3)].concat(),
        [icc_part(&profile, 1, 2), icc_part(&profile, 1, 2)].concat(),
    ] {
        let data = insert(&input, 2, &markers);
        let mut output = Vec::new();
        let error = native_transfer(&data, 1, &mut output).unwrap_err();
        assert!(
            matches!(
                error.downcast_ref::<StepError<whereat::At<zencodec::CodecError>>>(),
                Some(StepError::Codec(_))
            ),
            "expected codec rejection of the malformed header: {error}"
        );
        assert!(output.is_empty(), "invalid metadata escaped admission");
    }
    for marker in [&square, &adobe] {
        let late = insert(&input, input.len() - 2, marker);
        let mut output = Vec::new();
        let error = native_transfer(&late, 1, &mut output).unwrap_err();
        assert!(
            matches!(
                error.downcast_ref::<StepError<whereat::At<zencodec::CodecError>>>(),
                Some(StepError::Codec(codec))
                    if codec.to_string().contains("unsupported native JPEG ancillary record")
            ),
            "expected the codec to reject the late ancillary record: {error}"
        );
        assert!(!output.is_empty(), "the valid primary header arrived first");
        assert!(!marker::iter(&output).any(|s| s.kind == MarkerKind::Eoi));
    }
    Ok(())
}

#[test]
fn native_writer_plan_refuses_incompatible_job_declarations_and_nonjpeg_metadata()
-> Result<(), Error> {
    let input = insert(&base(false), 2, &primary_records());
    let header = stored_decoder().probe_full(&input)?;
    let declaration = native_declaration(&header)?;
    let refusal =
        |job: zenjpeg::JpegEncodeJob, decl: &EncodeDeclaration, info: &ImageInfo, what: &str| {
            let error = job
                .native_row_encoder_header_bound(decl, info, MetadataPolicy::PreserveExact, 4096)
                .expect_err("incompatible header-bound request");
            assert!(error.to_string().contains(what), "{error}");
        };

    let fixed = row_config();
    let incompatible = "incompatible header-bound native JPEG job";
    refusal(
        fixed
            .clone()
            .job()
            .with_unfiltered_metadata(zencodec::Metadata::default()),
        &declaration,
        &header,
        incompatible,
    );
    let mut optimized = fixed.clone();
    *optimized.inner_mut() = optimized.inner().clone().huffman(HuffmanStrategy::Optimize);
    refusal(optimized.job(), &declaration, &header, incompatible);
    let mut progressive = fixed.clone();
    *progressive.inner_mut() = progressive.inner().clone().progressive(true);
    refusal(progressive.job(), &declaration, &header, incompatible);
    let mut rgb = fixed.clone();
    *rgb.inner_mut() = NativeConfig::rgb(82.0)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed);
    refusal(rgb.job(), &declaration, &header, incompatible);
    let mut gray = fixed.clone();
    *gray.inner_mut() = NativeConfig::grayscale(82.0)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed);
    refusal(gray.job(), &declaration, &header, incompatible);

    for decl in [
        EncodeDeclaration::new(WIDTH, HEIGHT, formats::RGBA8_SRGB.clone()),
        EncodeDeclaration::new(WIDTH, HEIGHT + 1, declaration.pixel_format.clone()),
    ] {
        refusal(fixed.clone().job(), &decl, &header, incompatible);
    }
    let contradictory = EncodeDeclaration::new(WIDTH, HEIGHT, formats::RGB8_SRGB.clone());
    refusal(
        fixed.clone().job(),
        &contradictory,
        &header,
        "contradicts source header color",
    );

    let mut unsupported = header.clone();
    unsupported.format = zencodec::ImageFormat::Png;
    let mut progressive = header.clone();
    progressive.is_progressive = true;
    let mut alpha = header.clone();
    alpha.has_alpha = true;
    for info in [
        unsupported,
        progressive,
        alpha,
        header.clone().with_bit_depth(12),
        header.clone().with_channel_count(4),
        header.clone().with_warning("estimated geometry".into()),
    ] {
        refusal(
            fixed.clone().job(),
            &declaration,
            &info,
            "unsupported primary JPEG metadata scope",
        );
    }

    let unsupported = header
        .clone()
        .with_cicp(zencodec::Cicp::new(9, 13, 0, true));
    let error = fixed
        .job()
        .native_row_encoder_header_bound(
            &native_declaration(&unsupported)?,
            &unsupported,
            MetadataPolicy::PreserveExact,
            4096,
        )
        .expect_err("JPEG has no CICP carrier");
    assert!(error.to_string().contains("metadata_retention"), "{error}");
    Ok(())
}

#[test]
fn completion_rejects_conflicting_output_facts_and_poisoned_writer_stays_closed()
-> Result<(), Error> {
    let input = insert(&base(false), 2, &primary_records());
    let info = stored_decoder().probe_full(&input)?;
    let declaration = native_declaration(&info)?;
    let done = OutputInfo::full_decode(WIDTH, HEIGHT, declaration.pixel_format.clone());
    let new_writer = || {
        row_config().job().native_row_encoder_header_bound(
            &declaration,
            &info,
            MetadataPolicy::PreserveExact,
            4096,
        )
    };
    let mut wrong_source_size = info.clone();
    wrong_source_size.height += 1;
    for (output, facts) in [
        (
            OutputInfo::full_decode(WIDTH + 1, HEIGHT, declaration.pixel_format.clone()),
            info.clone(),
        ),
        (done.clone(), wrong_source_size),
        (
            OutputInfo::full_decode(WIDTH, HEIGHT, formats::RGB8_SRGB.clone()),
            info.clone(),
        ),
        (done.clone().with_alpha(true), info.clone()),
        (
            done.clone().with_crop_applied([0, 0, WIDTH, HEIGHT]),
            info.clone(),
        ),
        (
            done.clone().with_frame(zencodec::decode::FrameCompletion {
                duration: zencodec::animation::FrameDuration::from_millis(1),
                frame_index: 0,
                pts: None,
            }),
            info.clone(),
        ),
        (
            done.clone()
                .with_orientation_applied(Orientation::Rotate180),
            info.clone(),
        ),
        (
            done.clone(),
            info.clone().with_orientation(Orientation::Rotate180),
        ),
        (
            done.clone(),
            info.clone().with_cicp(zencodec::Cicp::new(1, 13, 0, true)),
        ),
        (done.clone(), info.clone().with_xmp(&b"<changed/>"[..])),
    ] {
        let mut writer = new_writer()?;
        assert!(!writer.pending_output().is_empty());
        let error = writer.validate_completion(&output, &facts).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("final JPEG metadata conflicts with the emitted header"),
            "{error}"
        );
        assert!(writer.pending_output().is_empty());
        writer.consume_output(1);
        assert!(
            writer.finish_verified(&done, &info).is_err(),
            "retry cannot reopen the writer"
        );
    }
    Ok(())
}

#[test]
fn deferred_output_requires_eoi_even_after_the_last_pixel_row() -> Result<(), Error> {
    let data = base(false);
    let without_eoi = data.strip_suffix(&[0xff, 0xd9]).unwrap();
    let mut decoder = stored_decoder().into_incremental_decoder(&[])?;
    let mut sink = CollectSink::new().with_deferred_color()?;
    let mut position = 0;
    let mut rows = 0;
    for _ in 0..without_eoi.len() + 16 {
        let end = (position + 113).min(without_eoi.len());
        let event = decoder.step(
            Input::new(position as u64, &without_eoi[position..end])
                .with_total_len(without_eoi.len() as u64),
            &mut sink,
            None,
        );
        match event {
            Ok(progress) => {
                position += progress.consumed;
                match progress.event {
                    Event::Rows { rows: emitted, .. } => rows += emitted,
                    Event::Done(_) => panic!("incomplete JPEG published Done"),
                    _ => {}
                }
            }
            Err(StepError::Codec(error)) => {
                assert!(
                    error
                        .to_string()
                        .contains("deferred JPEG color requires primary EOI")
                );
                assert_eq!(rows, HEIGHT);
                assert!(sink.as_pixel_view().is_none());
                assert!(matches!(
                    decoder.step(Input::new(position as u64, &[]), &mut sink, None),
                    Err(StepError::Finished)
                ));
                return Ok(());
            }
            Err(error) => return Err(format!("unexpected EOF result: {error:?}").into()),
        }
    }
    Err("deferred JPEG did not terminate at EOF".into())
}

#[test]
fn native_writer_refuses_synthesized_icc_when_cicp_retention_is_disabled() -> Result<(), Error> {
    // A caller supplying typed color facts cannot authorize the writer to invent
    // an ICC carrier when it requested neither ICC nor retention of the CICP tuple.
    let header = stored_decoder()
        .probe_full(&base(false))?
        .with_cicp(zencodec::Cicp::new(9, 13, 0, true));
    let declaration = native_declaration(&header)?;
    let mut fields = zencodec::advanced::MetadataFields::KEEP_ALL;
    fields.cicp = zencodec::exif::Retention::Discard;
    let error = row_config()
        .job()
        .native_row_encoder_header_bound(
            &declaration,
            &header,
            MetadataPolicy::Custom(fields),
            4096,
        )
        .expect_err("the planned ICC must be identical to the retention plan");
    assert!(
        error
            .to_string()
            .contains("ICC emission disagrees with metadata retention"),
        "{error}"
    );
    Ok(())
}

#[derive(Default)]
struct AdmissionCount {
    begins: usize,
    deferred_begins: usize,
}

impl zencodec::decode::DecodeRowSink for AdmissionCount {
    fn begin(
        &mut self,
        _: u32,
        _: u32,
        _: zenpixels::PixelFormat,
    ) -> Result<(), zencodec::decode::SinkError> {
        self.begins += 1;
        Err("test counted ordinary admission".into())
    }

    fn begin_deferred_color(
        &mut self,
        _: u32,
        _: u32,
        _: zencodec::decode::DeferredColorDelivery,
        _: zenpixels::PixelFormat,
        _: &ImageInfo,
    ) -> Result<bool, zencodec::decode::SinkError> {
        self.deferred_begins += 1;
        Err("test counted deferred admission".into())
    }

    fn provide_next_buffer(
        &mut self,
        _: zencodec::decode::RowStrip,
        _: &zenpixels::PixelFormat,
    ) -> Result<zenpixels::PixelViewMut<'_>, zencodec::decode::SinkError> {
        panic!("refused input cannot request a buffer")
    }
}

#[test]
#[cfg(any(feature = "lcms", feature = "moxcms"))]
fn signoff_suppressed_icc_correction_cannot_admit_push_sink() -> Result<(), Error> {
    let untagged = base(false);
    let icc = icc_part(&profile(), 1, 1);
    let mut corrected = JpegDecoderConfig::new();
    *corrected.inner_mut() = corrected
        .inner()
        .clone()
        .correct_color(Some(zenjpeg::decoder::TargetColorSpace::Srgb));
    let mut admissions = Vec::new();
    let mut errors = Vec::new();
    for position in [2, untagged.len() - 2] {
        let input = insert(&untagged, position, &icc);
        assert!(
            stored_decoder()
                .probe_full(&input)?
                .source_color
                .icc_profile
                .is_some()
        );
        let job = corrected
            .clone()
            .job()
            .try_with_policy(DecodePolicy::none().with_allow_icc(false))?
            .with_orientation(OrientationHint::Preserve);
        assert!(job.probe_full(&input)?.source_color.icc_profile.is_none());
        let mut sink = AdmissionCount::default();
        let error = job
            .push_decoder(Cow::Borrowed(&input), &mut sink, &[])
            .expect_err("suppressed ICC makes the requested push correction unavailable");
        admissions.push(sink.begins);
        errors.push(error);
    }
    assert_eq!(
        admissions,
        [0, 0],
        "header and late ICC suppression must refuse before begin"
    );
    for error in errors {
        assert!(
            error.to_string().contains("requires ICC extraction"),
            "{error}"
        );
    }
    Ok(())
}

/// Keep RGB entropy untouched, but change the header IDs to ordinary numeric
/// IDs and move Adobe transform 0 behind SOF. This distinguishes the stored RGB
/// model from the default at SOF for readers that stop looking for APP14 there.
fn adobe_rgb_after_sof(control: &[u8]) -> Vec<u8> {
    let mut modified = control.to_vec();
    let adobe = marker::iter(control)
        .find(|m| m.kind == MarkerKind::App(14))
        .unwrap();
    let frame = marker::iter(control)
        .find(|m| matches!(m.kind, MarkerKind::Sof(_)))
        .unwrap();
    let scan = marker::iter(control)
        .find(|m| m.kind == MarkerKind::Sos)
        .unwrap();
    assert_eq!(adobe.payload[11], 0);
    assert_eq!(frame.payload[5], 3);
    assert_eq!(scan.payload[0], 3);
    for (component, id) in (1..=3).enumerate() {
        modified[frame.offset + 4 + 6 + component * 3] = id;
        modified[scan.offset + 4 + 1 + component * 2] = id;
    }
    let mut out = Vec::new();
    for segment in marker::iter(&modified) {
        if segment.kind == MarkerKind::Sos {
            out.extend_from_slice(&control[adobe.offset..adobe.offset + adobe.length]);
        }
        if !matches!(segment.kind, MarkerKind::App(14 | 15)) {
            out.extend_from_slice(&modified[segment.offset..segment.offset + segment.length]);
        }
    }
    out
}

#[test]
fn signoff_post_sof_adobe_rgb_refuses_before_native_admission() -> Result<(), Error> {
    let w = 32;
    let h = 24;
    let samples = [210, 49, 137].repeat(w as usize * h as usize);
    let control = NativeConfig::rgb(95.0)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .encode_bytes(&samples, w, h, zenjpeg::encoder::PixelLayout::Rgb8Srgb)?;
    let late = adobe_rgb_after_sof(&control);
    if let Some(dir) = std::env::var_os("SEQ_HTTP_ADOBE_ARTIFACTS") {
        let path = std::path::PathBuf::from(dir);
        std::fs::write(path.join("rgb-header.jpg"), &control)?;
        std::fs::write(path.join("rgb-post-sof.jpg"), &late)?;
    }
    // jpeg-decoder checks the RGB control. libjpeg-turbo independently
    // qualifies both placements using the emitted artifacts.
    let decoded = jpeg_decoder::Decoder::new(std::io::Cursor::new(&control)).decode()?;
    assert!(
        decoded == samples,
        "control must retain the three distinct RGB codes"
    );

    let mut decoder = stored_decoder()
        .into_incremental_decoder(&[])?
        .with_native_planar()?;
    let mut sink = AdmissionCount::default();
    let error = decoder
        .step(
            Input::new(0, &late).with_total_len(late.len() as u64),
            &mut sink,
            None,
        )
        .expect_err("physical RGB is not admissible to the native YCbCr path");
    assert_eq!(sink.deferred_begins, 0);
    assert!(matches!(error, StepError::Codec(error)
        if error.to_string().contains("color model changes before the first scan")));
    Ok(())
}

#[test]
fn header_bound_rejects_wrong_width_color_and_invalid_batch_atomically() -> Result<(), Error> {
    let input = base(false);
    let info = stored_decoder().probe_full(&input)?;
    let declaration = native_declaration(&info)?;
    let start = || {
        row_config().job().native_row_encoder_header_bound(
            &declaration,
            &info,
            MetadataPolicy::PreserveExact,
            4096,
        )
    };

    let mut reader = zenjpeg::decoder::Decoder::new()
        .num_threads(1)
        .scanline_reader(&input)?;
    let strip = reader.next_native_strip()?.expect("first native strip");
    let wrong_width = strip.crop(zenpixels::PixelRect::new(
        0,
        0,
        strip.width() - 1,
        strip.height(),
    ))?;
    let wrong_color = strip.clone().with_color(zenpixels::ColorSpace::LINEAR_SRGB);

    for invalid in [wrong_width, wrong_color] {
        let mut writer = start()?;
        let error = writer.push_planar(invalid.clone()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("strip disagrees with deferred JPEG declaration")
        );
        assert!(writer.pending_output().is_empty());
        assert!(
            writer
                .push_planar(invalid)
                .unwrap_err()
                .to_string()
                .contains("encoder failed")
        );
    }

    let mut writer = start()?;
    let error = writer.push_planar_batch(&[], 1).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("invalid native JPEG batch or worker count")
    );
    assert!(writer.pending_output().is_empty());
    assert!(
        writer
            .push_planar_batch(core::slice::from_ref(&strip), 1)
            .is_err()
    );
    let mut writer = start()?;
    assert!(writer.push_planar_batch(&[strip], 65).is_err());
    assert!(writer.pending_output().is_empty());
    Ok(())
}

#[test]
fn native_reader_cannot_change_delivery_mode_after_a_row_or_with_a_crop() -> Result<(), Error> {
    use zenjpeg::decoder::{CropRegion, Decoder, OutputTarget};

    let input = base(false);
    let config = Decoder::new().num_threads(1);
    let mut reader = config.scanline_reader(&input)?;
    let mut row = vec![0; WIDTH as usize * 3];
    assert_eq!(
        reader.read_rows_rgb8(imgref::ImgRefMut::new(&mut row, WIDTH as usize * 3, 1))?,
        1
    );
    assert!(reader.enable_native_planar().is_err());

    for config in [
        config
            .clone()
            .crop(CropRegion::pixels(0, 0, WIDTH - 1, HEIGHT)),
        config.output_target(OutputTarget::SrgbF32),
    ] {
        let mut reader = config.scanline_reader(&input)?;
        assert!(reader.next_native_strip().is_err());
    }
    Ok(())
}

#[cfg(feature = "metadata")]
#[test]
fn residual_native_app15_accepts_only_a_canonical_record_for_this_scan() -> Result<(), Error> {
    let raw = raw();
    let encode = |quality| -> Result<Vec<u8>, Error> {
        let mut config = row_config();
        *config.inner_mut() = NativeConfig::ycbcr(quality, ChromaSubsampling::Quarter)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .restart_mcu_rows_exact(1)
            .encode_record(true);
        Ok(config.encode(pixels(&raw))?.into_vec())
    };
    let record = |bytes: &[u8]| {
        let mut records = marker::iter(bytes).filter(|m| m.kind == MarkerKind::App(15));
        let record = records.next().expect("one encoder-generated APP15");
        assert!(records.next().is_none());
        let span = record.offset..record.offset + record.payload.len() + 4;
        assert!(
            zenjpeg::detect::record::read_record(bytes)
                .unwrap()
                .verified
        );
        span
    };

    let input = encode(82.0)?;
    let other = encode(37.0)?;
    let current = record(&input);
    let different = record(&other);
    assert_ne!(
        zenjpeg::detect::record::dqt_crc32(&input),
        zenjpeg::detect::record::dqt_crc32(&other)
    );
    let markers = primary_records();
    let without_record = [&input[..current.start], &input[current.end..]].concat();
    let reference = insert(&without_record, 2, &markers);
    let canonical = insert(&input, 2, &markers);
    let mut expected = Vec::new();
    let mut actual = Vec::new();
    assert!(native_transfer(&reference, 1, &mut expected)?);
    assert!(native_transfer(&canonical, 1, &mut actual)?);
    assert_eq!(actual, expected);
    assert_eq!(
        witnesses::oracle(&actual, WIDTH, HEIGHT)?,
        witnesses::oracle(&expected, WIDTH, HEIGHT)?
    );
    let retained = stored_decoder().probe_full(&actual)?;
    let original = stored_decoder().probe_full(&reference)?;
    assert_eq!(
        retained.source_color.icc_profile,
        original.source_color.icc_profile
    );
    assert_eq!(
        retained.embedded_metadata.exif,
        original.embedded_metadata.exif
    );
    assert_eq!(
        retained.embedded_metadata.xmp,
        original.embedded_metadata.xmp
    );

    let duplicate = insert(&input, current.end, &input[current.clone()]);
    let stale = [
        &input[..current.start],
        &other[different],
        &input[current.end..],
    ]
    .concat();
    for invalid in [&duplicate, &stale] {
        let mut output = Vec::new();
        let error = native_transfer(invalid, 1, &mut output).unwrap_err();
        assert!(
            matches!(
                zencodec::find_cause::<zenjpeg::decoder::ErrorKind>(error.as_ref()),
                Some(zenjpeg::decoder::ErrorKind::UnsupportedFeature {
                    feature: "unsupported native JPEG ancillary record"
                })
            ),
            "{error}"
        );
        assert!(output.is_empty());
    }

    let eoi = without_record.strip_suffix(&[0xff, 0xd9]).unwrap().len();
    let late = insert(&without_record, eoi, &input[current]);
    let late_marker = marker::iter(&late)
        .find(|span| span.kind == MarkerKind::App(15))
        .unwrap();
    assert_eq!(late_marker.offset, eoi);
    let mut late_record =
        zenjpeg::detect::record::EncodeRecord::from_payload(late_marker.payload).unwrap();
    late_record.verify_against(&late);
    assert!(late_record.verified);
    assert_eq!(late_record.to_payload(), late_marker.payload);
    let independent = |data: &[u8]| -> Result<Vec<u8>, Error> {
        let mut decoder = jpeg_decoder::Decoder::new(data);
        let pixels = decoder.decode()?;
        let info = decoder.info().expect("independent decoder geometry");
        assert_eq!(
            (u32::from(info.width), u32::from(info.height)),
            (WIDTH, HEIGHT)
        );
        Ok(pixels)
    };
    assert_eq!(independent(&late)?, independent(&input)?);
    let mut output = Vec::new();
    let error = native_transfer(&late, 1, &mut output).unwrap_err();
    assert!(
        matches!(
            zencodec::find_cause::<zenjpeg::decoder::ErrorKind>(error.as_ref()),
            Some(zenjpeg::decoder::ErrorKind::UnsupportedFeature {
                feature: "unsupported native JPEG ancillary record"
            })
        ),
        "{error}"
    );
    assert!(
        !output.is_empty(),
        "the valid header must be admitted first"
    );
    assert!(!marker::iter(&output).any(|span| span.kind == MarkerKind::Eoi));
    Ok(())
}

#[test]
fn native_header_refuses_xmp_gain_map_before_output() -> Result<(), Error> {
    let jpeg = base(false);
    let packet = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/"
    hdrgm:Version="1.0" hdrgm:GainMapMax="2.0"/>
</rdf:RDF>
</x:xmpmeta>"#;
    let mut payload = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
    payload.extend_from_slice(packet);
    let with_gain_map = insert(&jpeg, 2, &segment(0xe1, &payload));
    let probe =
        zenjpeg::container::probe(&with_gain_map, zenjpeg::container::Wants::ULTRAHDR_DETECT);
    assert_eq!(
        probe.gainmap_presence(),
        zenjpeg::container::GainMapPresence::XmpHdrgmLegacy
    );
    assert_eq!(
        witnesses::oracle(&with_gain_map, WIDTH, HEIGHT)?,
        witnesses::oracle(&jpeg, WIDTH, HEIGHT)?
    );

    let mut output = Vec::new();
    let error = native_transfer(&with_gain_map, 1, &mut output).unwrap_err();
    assert!(
        matches!(
            zencodec::find_cause::<zenjpeg::decoder::ErrorKind>(error.as_ref()),
            Some(zenjpeg::decoder::ErrorKind::UnsupportedFeature {
                feature: "native JPEG cannot preserve a gain map"
            })
        ),
        "{error}"
    );
    assert!(output.is_empty());
    Ok(())
}

#[test]
fn residual_writer_rejects_sequence_supplements_and_preexisting_checked_metadata()
-> Result<(), Error> {
    use zencodec::advanced::Supplements;

    let input = insert(&base(false), 2, &primary_records());
    let header = stored_decoder().probe_full(&input)?;
    let declaration = native_declaration(&header)?;
    let mut supplement = Supplements::default();
    supplement.depth_map = true;
    for unsupported in [
        header
            .clone()
            .with_sequence(zencodec::ImageSequence::Multi {
                image_count: Some(2),
                random_access: true,
            }),
        header.clone().with_supplements(supplement),
    ] {
        let error = row_config()
            .job()
            .native_row_encoder_header_bound(
                &declaration,
                &unsupported,
                MetadataPolicy::PreserveExact,
                4096,
            )
            .expect_err("unsupported public scope must refuse before returning a writer");
        assert!(
            error
                .to_string()
                .contains("unsupported primary JPEG metadata scope")
        );
    }
    let reserved = row_config()
        .job()
        .try_with_metadata_policy(zencodec::Metadata::default(), MetadataPolicy::PreserveExact)?;
    let error = reserved
        .native_row_encoder_header_bound(&declaration, &header, MetadataPolicy::PreserveExact, 4096)
        .expect_err("preexisting checked metadata must refuse before returning a writer");
    assert!(
        error
            .to_string()
            .contains("incompatible header-bound native JPEG job")
    );

    let mut output = Vec::new();
    assert!(native_transfer(&input, 1, &mut output)?);
    witnesses::oracle(&output, WIDTH, HEIGHT)?;
    let out = stored_decoder().probe_full(&output)?;
    assert_eq!(
        out.source_color.icc_profile,
        header.source_color.icc_profile
    );
    assert_eq!(out.embedded_metadata.exif, header.embedded_metadata.exif);
    assert_eq!(out.embedded_metadata.xmp, header.embedded_metadata.xmp);
    Ok(())
}

#[test]
fn owned_native_wave_can_shrink_grow_and_continue_with_a_partial_serial_strip() -> Result<(), Error>
{
    let width = 17;
    for gray in [false, true] {
        let (mcu_height, layout, encoder) = if gray {
            (
                8,
                zenjpeg::encoder::PixelLayout::Gray8Srgb,
                NativeConfig::grayscale(87.0),
            )
        } else {
            (
                16,
                zenjpeg::encoder::PixelLayout::Rgb8Srgb,
                NativeConfig::ycbcr(87.0, ChromaSubsampling::Quarter),
            )
        };
        let height = 8 * mcu_height + 3;
        let channels = if gray { 1 } else { 3 };
        let samples: Vec<_> = (0..width * height * channels)
            .map(|p| ((p * 31 + p / 117 * 7) % 256) as u8)
            .collect();
        let encoder = encoder
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .restart_mcu_rows_exact(1);
        let input = encoder.encode_bytes(&samples, width, height, layout)?;
        witnesses::oracle(&input, width, height)?;
        let sos = marker::iter(&input)
            .find(|m| m.kind == MarkerKind::Sos)
            .unwrap();
        let scan = sos.offset + 4 + sos.payload.len();
        let markers: Vec<_> = input[scan..]
            .windows(2)
            .enumerate()
            .filter_map(|(i, pair)| {
                (pair[0] == 0xff && (0xd0..=0xd7).contains(&pair[1])).then_some(scan + i)
            })
            .collect();
        assert_eq!(markers.len(), 8);
        let ends = [markers[2] + 2, markers[4] + 2, markers[7] + 2, input.len()];

        let run = |threads| -> Result<_, Error> {
            let mut decoder = stored_decoder()
                .into_incremental_decoder(&[])?
                .with_native_planar()?
                .with_stream_threads(
                    zenjpeg::StreamThreadConfig::new(threads)
                        .with_single_thread_bytes_per_sec(100.0),
                )?;
            let mut config = row_config();
            *config.inner_mut() = encoder.clone();
            let mut sink = TranscodeSink::new(config);
            let mut pos = 0;
            let mut bytes = Vec::new();
            let mut batches = Vec::new();
            for end in ends {
                for _ in 0..=input.len() {
                    let p = decoder.step(
                        Input::new(pos as u64, &input[pos..end]).with_total_len(input.len() as u64),
                        &mut sink,
                        None,
                    )?;
                    pos += p.consumed;
                    bytes.extend_from_slice(sink.pending());
                    sink.consume(sink.pending().len());
                    match p.event {
                        Event::Rows { rows, .. } => {
                            batches.push((decoder.last_decode_workers(), rows));
                        }
                        Event::Done(done) => {
                            assert_eq!(pos, input.len());
                            assert_eq!((done.width, done.height), (width, height));
                            sink.complete(&done)?;
                            bytes.extend_from_slice(sink.pending());
                            return Ok((bytes, batches));
                        }
                        Event::Need if p.consumed == 0 => {
                            assert_eq!(pos, end);
                            break;
                        }
                        _ => {}
                    }
                }
            }
            Err("native wave schedule did not reach Done".into())
        };
        let (serial, serial_batches) = run(1)?;
        let (parallel, batches) = run(3)?;
        assert!(serial_batches.iter().all(|&(workers, _)| workers == 1));
        assert_eq!(
            batches,
            [
                (3, 3 * mcu_height),
                (2, 2 * mcu_height),
                (3, 3 * mcu_height),
                (1, 3)
            ]
        );
        assert_eq!(parallel, serial, "gray={gray}");
        assert_eq!(
            witnesses::oracle(&parallel, width, height)?,
            witnesses::oracle(&serial, width, height)?
        );
        println!("gray={gray} workers/rows: {batches:?}");
    }
    Ok(())
}

#[test]
fn header_bound_final_resolution_refuses_before_completion_comparison() -> Result<(), Error> {
    let input = insert(&base(false), 2, &primary_records());
    let header = stored_decoder().probe_full(&input)?;
    assert!(header.resolution.is_none());
    let declaration = native_declaration(&header)?;
    let mut writer = row_config().job().native_row_encoder_header_bound(
        &declaration,
        &header,
        MetadataPolicy::PreserveExact,
        4096,
    )?;
    assert!(!writer.pending_output().is_empty());
    let final_info = header.with_resolution(zencodec::Resolution {
        x: 72.0,
        y: 73.0,
        unit: zencodec::ResolutionUnit::Inch,
    });
    let output = OutputInfo::full_decode(WIDTH, HEIGHT, declaration.pixel_format);
    let error = writer
        .validate_completion(&output, &final_info)
        .unwrap_err();
    assert_eq!(
        error
            .error()
            .detail()
            .and_then(|e| e.downcast_ref::<zenjpeg::decoder::ErrorKind>()),
        Some(&zenjpeg::decoder::ErrorKind::UnsupportedFeature {
            feature: "native JPEG header cannot retain source resolution or pixel aspect",
        }),
    );
    assert!(writer.pending_output().is_empty());
    Ok(())
}
