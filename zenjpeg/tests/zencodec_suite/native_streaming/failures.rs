//! Reachable native admission and delivery failures. No numerical/API changes.
use super::witnesses::{self, Error};
use std::borrow::Cow;
use std::num::NonZeroU32;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use zencodec::decode::{
    BatchMeta, Decode, DecodeJob, DecodeRowSink, DecoderConfig, Event, IncrementalDecode, Input,
    RowStrip, SinkError, StepError, StreamingDecode,
};
use zencodec::encode::{EncodeDeclaration, EncodeJob, EncoderConfig, RowEncoder};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig as NativeConfig, HuffmanStrategy};
use zenjpeg::{JpegDecoderConfig, JpegEncoderConfig};
use zenpixels::{
    ColorSpace, MatrixCoefficients, Orientation, PixelFormat, PixelView, PixelViewMut, PlanarBuf,
    PlaneFormat, PlaneRole, SampleType, SignalRange,
};

fn formats() -> [PlaneFormat; 3] {
    [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
    ]
}
fn planar(w: u32, h: u32, formats: &[PlaneFormat]) -> PlanarBuf {
    let mut p = PlanarBuf::new_zeroed(w, h, formats, zenpixels::RowAlign::Tight)
        .unwrap()
        .with_color(ColorSpace::SRGB)
        .with_matrix_coefficients(MatrixCoefficients::BT601)
        .with_range_override(SignalRange::Full);
    for i in 0..formats.len() {
        let mut plane = p.planes_mut()[i].as_view_mut();
        for y in 0..plane.height() {
            for (x, v) in plane.row_mut(y).iter_mut().enumerate() {
                *v = ((x * 31 + y as usize * 17 + i * 43) % 256) as u8;
            }
        }
    }
    p
}
fn encode_plane(p: &PlanarBuf) -> Result<Vec<u8>, Error> {
    let mut e = witnesses::config(82.0, ChromaSubsampling::Quarter, 1)
        .job()
        .row_encoder(&EncodeDeclaration::new(
            p.width(),
            p.height(),
            PixelFormat::RGB8_SRGB,
        ))?;
    e.push_planar(p.as_view())?;
    Ok(e.finish()?.into_vec())
}
fn fixture() -> Vec<u8> {
    let (w, h) = (17, 33);
    let pixels: Vec<u8> = (0..w * h * 3)
        .map(|i| ((i * 73 + i / 11 * 19) % 256) as u8)
        .collect();
    witnesses::config(90.0, ChromaSubsampling::Quarter, 1)
        .encode(PixelView::from_bytes(&pixels, w, h, &PixelFormat::RGB8_SRGB).unwrap())
        .unwrap()
        .into_vec()
}
fn decoder_config() -> JpegDecoderConfig {
    let mut c = JpegDecoderConfig::new();
    *c.inner_mut() = c.inner().clone().num_threads(1);
    c
}

#[test]
fn declaration_width_and_color_refusals_preserve_pending_output() -> Result<(), Error> {
    let good = planar(17, 16, &formats());
    let wide = planar(18, 16, &formats());
    let linear = planar(17, 16, &formats()).with_color(ColorSpace::LINEAR_SRGB);
    let reference = encode_plane(&good)?;
    for batch in [false, true] {
        for bad in [&wide, &linear] {
            let mut e = witnesses::config(82.0, ChromaSubsampling::Quarter, 1)
                .job()
                .row_encoder(&EncodeDeclaration::new(17, 16, PixelFormat::RGB8_SRGB))?;
            let before = e.pending_output().to_vec();
            let error = if batch {
                e.push_planar_batch(&[bad.as_view()], 2)
            } else {
                e.push_planar(bad.as_view())
            }
            .unwrap_err();
            assert!(error.to_string().contains("disagree"));
            assert_eq!(e.pending_output(), before);
            e.push_planar(good.as_view())?;
            let bytes = e.finish()?.into_vec();
            assert_eq!(bytes, reference);
            witnesses::oracle(&bytes, 17, 16)?;
        }
    }
    Ok(())
}

#[test]
fn grid_interpretation_and_plane_role_refusals_are_atomic() -> Result<(), Error> {
    let good = planar(17, 16, &formats());
    // All-subsampled layouts (no 1x1 plane) are rejected by the carrier itself.
    let mut all_subsampled_h = formats();
    all_subsampled_h[0] = all_subsampled_h[0].with_subsampling(2, 1);
    assert!(PlanarBuf::new_zeroed(17, 16, &all_subsampled_h, zenpixels::RowAlign::Tight).is_err());
    let mut all_subsampled_v = formats();
    all_subsampled_v[0] = all_subsampled_v[0].with_subsampling(1, 2);
    assert!(PlanarBuf::new_zeroed(17, 16, &all_subsampled_v, zenpixels::RowAlign::Tight).is_err());
    // Pair subsampled Y with 1x1 chroma so the carrier is valid and JPEG refuses subsampled Y.
    let subsampled_y = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8).with_subsampling(2, 1),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8),
    ];
    let vertically_subsampled_y = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8).with_subsampling(1, 2),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8),
    ];
    let mut wrong_cb_width = formats();
    wrong_cb_width[1] = wrong_cb_width[1].with_subsampling(1, 2);
    let mut wrong_cb_height = formats();
    wrong_cb_height[1] = wrong_cb_height[1].with_subsampling(2, 1);
    // Unpaired chroma is rejected by the carrier itself; do not manufacture
    // that impossible representation to reach a JPEG guard.
    assert!(
        PlanarBuf::new_zeroed(
            17,
            16,
            &[PlaneFormat::new(PlaneRole::Cb, SampleType::U8)],
            zenpixels::RowAlign::Tight
        )
        .is_err()
    );
    let missing_y = [PlaneFormat::new(PlaneRole::Alpha, SampleType::U8)];
    let wrong_roles = [
        formats()[0],
        PlaneFormat::new(PlaneRole::CbCr, SampleType::U8),
        PlaneFormat::new(PlaneRole::Alpha, SampleType::U8),
    ];
    let u16_formats = [PlaneFormat::new(PlaneRole::Y, SampleType::U16)];
    let cases = [
        planar(17, 16, &formats()).with_orientation(Orientation::Rotate180),
        planar(17, 16, &formats()).with_range_override(SignalRange::Narrow),
        planar(17, 16, &formats()).with_matrix_coefficients(MatrixCoefficients::BT709),
        planar(17, 8, &formats()),
        planar(17, 16, &missing_y),
        planar(17, 16, &formats()[..1]),
        planar(17, 16, &wrong_roles),
        planar(17, 16, &subsampled_y),
        planar(17, 16, &vertically_subsampled_y),
        planar(17, 16, &wrong_cb_width),
        planar(17, 16, &wrong_cb_height),
        planar(17, 16, &u16_formats),
    ];
    let reference = encode_plane(&good)?;
    for (case, bad) in cases.iter().enumerate() {
        let mut e = witnesses::config(82.0, ChromaSubsampling::Quarter, 1)
            .job()
            .row_encoder(&EncodeDeclaration::new(17, 16, PixelFormat::RGB8_SRGB))?;
        let before = e.pending_output().to_vec();
        assert!(e.push_planar(bad.as_view()).is_err(), "case {case}");
        assert_eq!(e.pending_output(), before, "case {case}");
        e.push_planar(good.as_view())?;
        assert_eq!(e.finish()?.data(), reference, "case {case}");
    }
    // This is a valid 0.6 cropped grid; its odd vertical chroma phase is
    // incompatible with JPEG, independently of the existing odd-x witness.
    let parent = planar(17, 18, &formats());
    let odd_y = parent.crop_view(zenpixels::PixelRect::new(0, 1, 17, 16))?;
    let mut e = witnesses::config(82.0, ChromaSubsampling::Quarter, 1)
        .job()
        .row_encoder(&EncodeDeclaration::new(17, 16, PixelFormat::RGB8_SRGB))?;
    let before = e.pending_output().to_vec();
    assert!(e.push_planar(odd_y).is_err());
    assert_eq!(e.pending_output(), before);
    Ok(())
}

#[test]
fn tiny_chroma_grid_rejects_wrong_divisors_even_when_dimensions_match() -> Result<(), Error> {
    let mut bad = formats();
    bad[1] = bad[1].with_subsampling(1, 2);
    let p = planar(1, 16, &bad);
    let mut e = witnesses::config(82.0, ChromaSubsampling::Quarter, 1)
        .job()
        .row_encoder(&EncodeDeclaration::new(1, 16, PixelFormat::RGB8_SRGB))?;
    assert_eq!(p.as_view().plane_by_role(PlaneRole::Cb).unwrap().width(), 1);
    assert!(e.push_planar(p.as_view()).is_err());
    let mut bad = formats();
    bad[1] = bad[1].with_subsampling(2, 1);
    let p = planar(1, 1, &bad);
    let mut e = witnesses::config(82.0, ChromaSubsampling::Quarter, 1)
        .job()
        .row_encoder(&EncodeDeclaration::new(1, 1, PixelFormat::RGB8_SRGB))?;
    assert_eq!(
        p.as_view().plane_by_role(PlaneRole::Cb).unwrap().height(),
        1
    );
    assert!(e.push_planar(p.as_view()).is_err());
    let good = planar(1, 1, &formats());
    witnesses::oracle(&encode_plane(&good)?, 1, 1)?;
    Ok(())
}

#[test]
fn native_order_and_batch_mode_refusals_do_not_consume_valid_strips() -> Result<(), Error> {
    let p = planar(17, 16, &formats());
    for batch in [false, true] {
        let mut e = witnesses::config(82.0, ChromaSubsampling::Quarter, 1)
            .job()
            .row_encoder(&EncodeDeclaration::new(17, 16, PixelFormat::RGB8_SRGB))?;
        e.push_planar(p.as_view())?;
        let before = e.pending_output().to_vec();
        assert!(
            if batch {
                e.push_planar_batch(&[p.as_view()], 2)
            } else {
                e.push_planar(p.as_view())
            }
            .is_err()
        );
        assert_eq!(e.pending_output(), before);
        witnesses::oracle(e.finish()?.data(), 17, 16)?;
    }
    for batch in [false, true] {
        let mut e = witnesses::config(82.0, ChromaSubsampling::Quarter, 1)
            .job()
            .row_encoder(&EncodeDeclaration::new(17, 16, PixelFormat::RGB8_SRGB))?;
        let rgb = vec![100u8; 17 * 16 * 3];
        e.push_rows(PixelView::from_bytes(
            &rgb[..17 * 3],
            17,
            1,
            &PixelFormat::RGB8_SRGB,
        )?)?;
        let before = e.pending_output().to_vec();
        assert!(
            if batch {
                e.push_planar_batch(&[p.as_view()], 2)
            } else {
                e.push_planar(p.as_view())
            }
            .is_err()
        );
        assert_eq!(e.pending_output(), before);
        e.push_rows(PixelView::from_bytes(
            &rgb[17 * 3..],
            17,
            15,
            &PixelFormat::RGB8_SRGB,
        )?)?;
        witnesses::oracle(e.finish()?.data(), 17, 16)?;
    }
    let mut e = witnesses::config(82.0, ChromaSubsampling::Quarter, 1)
        .job()
        .row_encoder(&EncodeDeclaration::new(17, 16, PixelFormat::RGB8_SRGB))?;
    let before = e.pending_output().to_vec();
    assert!(e.push_planar_batch(&[p.as_view()], 0).is_err());
    assert_eq!(e.pending_output(), before);
    e.push_planar(p.as_view())?;
    witnesses::oracle(e.finish()?.data(), 17, 16)?;
    let mut c = witnesses::config(82.0, ChromaSubsampling::Quarter, 1);
    *c.inner_mut() = c.inner().clone().huffman(HuffmanStrategy::Optimize);
    let mut e = c
        .job()
        .row_encoder(&EncodeDeclaration::new(17, 16, PixelFormat::RGB8_SRGB))?;
    assert!(e.push_planar_batch(&[p.as_view()], 2).is_err());
    e.push_planar(p.as_view())?;
    witnesses::oracle(e.finish()?.data(), 17, 16)?;
    Ok(())
}

#[test]
fn native_batches_with_no_dri_or_partial_restart_progress_match_serial() -> Result<(), Error> {
    // Two ordinary pushes leave actual entropy progress inside a four-row
    // interval after AQ lookahead, before the remaining arrived batch.
    for (height, prefix) in [(48, 1), (80, 2)] {
        let p = planar(17, height, &formats());
        let strips: Vec<_> = (0..height)
            .step_by(16)
            .map(|y| p.as_view().sub_rows(y, 16).unwrap())
            .collect();
        for dri in [0, 4] {
            let c = witnesses::config(82.0, ChromaSubsampling::Quarter, dri);
            let decl = EncodeDeclaration::new(17, height, PixelFormat::RGB8_SRGB);
            let mut serial = c.clone().job().row_encoder(&decl)?;
            for s in &strips {
                serial.push_planar(s.clone())?;
            }
            let reference = serial.finish()?.into_vec();
            let mut batch = c.job().row_encoder(&decl)?;
            for strip in &strips[..prefix] {
                batch.push_planar(strip.clone())?;
            }
            batch.push_planar_batch(&strips[prefix..], 3)?;
            let bytes = batch.finish()?.into_vec();
            assert_eq!(bytes, reference, "DRI rows {dri}");
            witnesses::oracle(&bytes, 17, height)?;
        }
    }
    Ok(())
}

#[test]
fn rgb_and_xyb_encoders_refuse_native_yuv_before_pixel_processing() -> Result<(), Error> {
    let p = planar(17, 16, &formats());
    let rgb = vec![100u8; 17 * 16 * 3];
    for native in [
        NativeConfig::rgb(82.0),
        NativeConfig::xyb(82.0, zenjpeg::encoder::XybSubsampling::Full),
    ] {
        let mut c = JpegEncoderConfig::new();
        *c.inner_mut() = native
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .restart_mcu_rows_exact(1);
        let mut e = c
            .job()
            .row_encoder(&EncodeDeclaration::new(17, 16, PixelFormat::RGB8_SRGB))?;
        let before = e.pending_output().to_vec();
        let error = e.push_planar(p.as_view()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("incompatible native planar encode")
        );
        assert_eq!(e.pending_output(), before);
        e.push_rows(PixelView::from_bytes(
            &rgb,
            17,
            16,
            &PixelFormat::RGB8_SRGB,
        )?)?;
        witnesses::oracle(e.finish()?.data(), 17, 16)?;
    }
    Ok(())
}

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
#[test]
fn streaming_strip_facade_preserves_cancellation_and_packed_fallback() -> Result<(), Error> {
    use zencodec::CodecErrorExt;
    let bytes = fixture();
    witnesses::oracle(&bytes, 17, 33)?;
    let flag = Arc::new(AtomicBool::new(false));
    let mut native = decoder_config()
        .job()
        .with_orientation(zencodec::OrientationHint::Preserve)
        .with_pulse(zencodec::SharedPulse::new(
            zencodec::how_far::StopOnly::new(Cancel(flag.clone())),
        ))
        .streaming_decoder(Cow::Borrowed(&bytes), &[])?
        .with_native_planar()?;
    flag.store(true, Ordering::SeqCst);
    let err = match native.next_strip() {
        Err(e) => e,
        Ok(_) => panic!("cancelled reader must refuse"),
    };
    assert_eq!(
        err.error_category(),
        Some(zencodec::ErrorCategory::Stopped(
            zencodec::enough::StopReason::Cancelled
        ))
    );
    flag.store(false, Ordering::SeqCst);
    let mut y = 0;
    while let Some(s) = native.next_strip()? {
        assert_eq!(s.start_y, y);
        let p = s.strip.into_planar_view().ok_or("expected planar strip")?;
        y += p.height();
    }
    assert_eq!(y, 33);
    assert!(native.next_strip()?.is_none());
    let reference = decoder_config()
        .job()
        .with_orientation(zencodec::OrientationHint::Preserve)
        .decoder(Cow::Borrowed(&bytes), &[])?
        .decode()?;
    let mut packed = decoder_config()
        .job()
        .with_orientation(zencodec::OrientationHint::Preserve)
        .streaming_decoder(Cow::Borrowed(&bytes), &[])?;
    let mut y = 0;
    while let Some(s) = packed.next_strip()? {
        assert_eq!(s.start_y, y);
        let p = s.strip.into_pixel_view().ok_or("expected packed strip")?;
        for r in 0..p.height() {
            assert_eq!(p.row(r), reference.pixels().row(y + r));
        }
        y += p.height();
    }
    assert_eq!(y, 33);
    assert!(packed.next_strip()?.is_none());
    Ok(())
}

#[derive(Clone, Copy)]
enum Refuse {
    None,
    Begin,
    Rows,
    Strip,
}
struct Sink {
    refuse: Refuse,
    max: u32,
    accepted: u32,
    begun: bool,
    finished: bool,
}
impl Sink {
    fn new(refuse: Refuse, max: u32) -> Self {
        Self {
            refuse,
            max,
            accepted: 0,
            begun: false,
            finished: false,
        }
    }
}
impl DecodeRowSink for Sink {
    fn begin_deferred_color(
        &mut self,
        width: u32,
        height: u32,
        _: zencodec::decode::DeferredColorDelivery,
        format: PixelFormat,
        _: &zencodec::ImageInfo,
    ) -> Result<bool, SinkError> {
        self.begin(width, height, format).map(|()| true)
    }
    fn finish_deferred_color(
        &mut self,
        _: &zencodec::decode::OutputInfo,
        _: &zencodec::ImageInfo,
    ) -> Result<(), SinkError> {
        self.finish()
    }
    fn begin(&mut self, _: u32, _: u32, _: PixelFormat) -> Result<(), SinkError> {
        if matches!(self.refuse, Refuse::Begin) {
            return Err("deliberate begin refusal".into());
        }
        self.begun = true;
        Ok(())
    }
    fn max_buffer_rows(&self) -> NonZeroU32 {
        NonZeroU32::new(self.max).unwrap()
    }
    fn provide_next_buffer(
        &mut self,
        _: RowStrip,
        _: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        Err("unexpected direct loan".into())
    }
    fn push_rows(&mut self, _: BatchMeta, p: PixelView<'_>) -> Result<(), SinkError> {
        if matches!(self.refuse, Refuse::Rows) {
            return Err("deliberate rows refusal".into());
        }
        self.accepted += p.height();
        Ok(())
    }
    fn push_strip(&mut self, meta: BatchMeta, p: zenpixels::Strip<'_>) -> Result<(), SinkError> {
        if matches!(self.refuse, Refuse::Strip) {
            return Err("deliberate strip refusal".into());
        }
        assert_eq!(meta.y, self.accepted);
        let p = p.into_planar_view().ok_or("expected planar strip")?;
        assert!(p.plane_by_role(PlaneRole::Y).is_some());
        self.accepted += p.height();
        Ok(())
    }
    fn finish(&mut self) -> Result<(), SinkError> {
        self.finished = true;
        Ok(())
    }
}
fn drive<D: IncrementalDecode>(
    d: &mut D,
    bytes: &[u8],
    sink: &mut impl DecodeRowSink,
) -> Result<(), StepError<D::Error>> {
    let mut pos = 0;
    for _ in 0..1024 {
        let p = d.step(
            Input::new(pos as u64, &bytes[pos..]).with_total_len(bytes.len() as u64),
            sink,
            None,
        )?;
        pos += p.consumed;
        if matches!(p.event, Event::Done(_)) {
            assert_eq!(pos, bytes.len());
            return Ok(());
        }
    }
    panic!("valid finite fixture did not terminate")
}

#[test]
fn incremental_sink_failures_remain_sink_errors_and_native_limits_refuse() -> Result<(), Error> {
    let bytes = fixture();
    for (native, refuse, message) in [
        (true, Refuse::Begin, "begin"),
        (true, Refuse::Strip, "strip"),
        (false, Refuse::Rows, "rows"),
    ] {
        let d = decoder_config()
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[])?;
        let mut d = if native { d.with_native_planar()? } else { d };
        let mut sink = Sink::new(refuse, 64);
        match drive(&mut d, &bytes, &mut sink) {
            Err(StepError::Sink(e)) => {
                assert_eq!(e.to_string(), format!("deliberate {message} refusal"))
            }
            other => panic!("sink identity was lost: {other:?}"),
        }
        assert_eq!(sink.accepted, 0);
        assert!(!sink.finished);
    }
    let mut d = decoder_config()
        .job()
        .with_orientation(zencodec::OrientationHint::Preserve)
        .into_incremental_decoder(&[])?
        .with_native_planar()?;
    let mut narrow = Sink::new(Refuse::None, 1);
    match drive(&mut d, &bytes, &mut narrow) {
        Err(StepError::Codec(e)) => assert!(e.to_string().contains("smaller than MCU batch")),
        other => panic!("expected native strip admission refusal: {other:?}"),
    }
    assert_eq!(narrow.accepted, 0);
    let mut d = decoder_config()
        .job()
        .with_orientation(zencodec::OrientationHint::Preserve)
        .into_incremental_decoder(&[])?
        .with_native_planar()?;
    let mut good = Sink::new(Refuse::None, 64);
    drive(&mut d, &bytes, &mut good).map_err(|e| format!("{e:?}"))?;
    assert_eq!(good.accepted, 33);
    assert!(good.finished);
    Ok(())
}

#[test]
fn native_incremental_refuses_unsupported_headers_before_sink_admission() -> Result<(), Error> {
    let baseline = fixture();
    let progressive = super::color::base(true);
    let multiscan = include_bytes!("../../testdata/non_interleaved/ni420_88x54.jpg");
    for (bytes, preferred, message) in [
        (&[0, 0][..], &[][..], "not a JPEG file: missing SOI marker"),
        (
            progressive.as_slice(),
            &[][..],
            "native planar input is not sequential 8-bit JPEG",
        ),
        (
            multiscan.as_slice(),
            &[][..],
            "native planar streaming requires an interleaved color scan",
        ),
        (
            baseline.as_slice(),
            &[PixelFormat::RGBA8_SRGB][..],
            "native strips require the source's unconverted descriptor",
        ),
    ] {
        let mut decoder = decoder_config()
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(preferred)?
            .with_native_planar()?;
        let mut sink = Sink::new(Refuse::Begin, 64);
        assert!(matches!(
            drive(&mut decoder, bytes, &mut sink),
            Err(StepError::Codec(error)) if error.to_string().contains(message)
        ));
        assert_eq!(sink.accepted, 0);
        assert!(!sink.finished);
        assert!(matches!(
            decoder.step(Input::new(0, &[]), &mut sink, None),
            Err(StepError::Finished)
        ));
    }
    Ok(())
}

#[test]
fn native_incremental_enforces_output_budget_and_deferred_sink_consent() -> Result<(), Error> {
    use zencodec::CodecErrorExt;
    use zencodec::errors::{ErrorCategory, LimitKind, ResourceError};

    let bytes = fixture();
    let planar_size = 17 * 33 + 2 * 9 * 17;
    let decoder = |max| {
        decoder_config()
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .with_limits(zencodec::ResourceLimits::none().with_max_output(max))
            .into_incremental_decoder(&[])?
            .with_native_planar()
    };

    let mut guard = Sink::new(Refuse::Begin, 64);
    assert!(matches!(
        drive(&mut decoder(planar_size - 1)?, &bytes, &mut guard),
        Err(StepError::Codec(error))
            if error.error_category() == Some(ErrorCategory::Resource(
                ResourceError::Limits(LimitKind::OutputSize),
            ))
    ));
    assert_eq!(guard.accepted, 0);
    assert!(!guard.finished);

    let mut zero_pixels = decoder_config()
        .job()
        .with_orientation(zencodec::OrientationHint::Preserve)
        .with_limits(zencodec::ResourceLimits::none().with_max_pixels(0))
        .into_incremental_decoder(&[])?
        .with_native_planar()?;
    let mut guard = Sink::new(Refuse::Begin, 64);
    assert!(matches!(
        drive(&mut zero_pixels, &bytes, &mut guard),
        Err(StepError::Codec(error))
            if error.error_category() == Some(ErrorCategory::Resource(
                ResourceError::Limits(LimitKind::Pixels),
            ))
    ));
    assert_eq!(guard.accepted, 0);
    assert!(!guard.finished);

    let mut packed = zencodec_io::CollectSink::new();
    assert!(matches!(
        drive(&mut decoder(planar_size)?, &bytes, &mut packed),
        Err(StepError::Codec(error))
            if error.to_string().contains("sink declined deferred native JPEG delivery")
    ));
    assert!(packed.bytes().is_empty());
    assert!(!packed.finished());

    let mut native = Sink::new(Refuse::None, 64);
    drive(&mut decoder(planar_size)?, &bytes, &mut native).map_err(|error| format!("{error:?}"))?;
    assert_eq!(native.accepted, 33);
    assert!(native.finished);
    Ok(())
}

#[test]
fn native_incremental_finishes_only_after_split_eoi() -> Result<(), Error> {
    let bytes = fixture();
    let prefix = bytes.strip_suffix(&[0xff, 0xd9]).unwrap();
    let mut decoder = decoder_config()
        .job()
        .with_orientation(zencodec::OrientationHint::Preserve)
        .into_incremental_decoder(&[])?
        .with_native_planar()?;
    let mut sink = Sink::new(Refuse::None, 64);
    let mut pos = 0;
    for _ in 0..=prefix.len() {
        let p = decoder.step(Input::new(pos as u64, &prefix[pos..]), &mut sink, None)?;
        pos += p.consumed;
        assert!(!matches!(p.event, Event::Done(_)));
        if pos == prefix.len() && matches!(p.event, Event::Need) {
            break;
        }
    }
    assert_eq!(pos, prefix.len());
    // The final one-row strip still needs entropy lookahead on this fixture.
    assert_eq!(sink.accepted, 32);
    assert!(!sink.finished);

    let first = decoder.step(Input::new(pos as u64, &[0xff]), &mut sink, None)?;
    assert_eq!(first.consumed, 1);
    assert!(matches!(first.event, Event::Need));
    assert!(!sink.finished);

    let last = decoder.step(
        Input::new((pos + 1) as u64, &[0xd9]).with_total_len(bytes.len() as u64),
        &mut sink,
        None,
    )?;
    assert_eq!(last.consumed, 1);
    assert!(matches!(last.event, Event::Rows { rows: 1, .. }));
    assert_eq!(sink.accepted, 33);
    assert!(!sink.finished);
    let done = decoder.step(
        Input::new(bytes.len() as u64, &[]).with_total_len(bytes.len() as u64),
        &mut sink,
        None,
    )?;
    assert_eq!(done.consumed, 0);
    let Event::Done(info) = done.event else {
        panic!("EOI must publish completion")
    };
    assert_eq!((info.width, info.height), (17, 33));
    assert_eq!(sink.accepted, 33);
    assert!(sink.finished);
    Ok(())
}

#[test]
fn native_incremental_decodes_valid_restart_intervals_that_split_mcu_rows() -> Result<(), Error> {
    use zencodec::decode::DeferredColorDelivery;
    use zenjpeg::container::{MarkerKind, marker};

    let samples: Vec<u8> = [
        [32u8, 64, 96],
        [110, 70, 30],
        [155, 200, 101],
        [210, 164, 206],
    ]
    .into_iter()
    .flat_map(|rgb| [rgb; 8 * 8].into_iter().flatten())
    .collect();
    let original = NativeConfig::ycbcr(90.0, ChromaSubsampling::None)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .restart_mcu_rows_exact(1)
        .encode_bytes(&samples, 8, 32, zenjpeg::encoder::PixelLayout::Rgb8Srgb)?;
    let dri = marker::iter(&original)
        .find(|m| m.kind == MarkerKind::Dri)
        .expect("one restart per MCU");
    assert_eq!(dri.payload, 1u16.to_be_bytes());
    let sof = marker::iter(&original)
        .find(|m| m.kind == MarkerKind::Sof(0))
        .expect("baseline SOF");
    let mut reshaped = original.clone();
    // Four independent 8×8 MCUs remain in the same scan order. Reshape the
    // one-column frame into two columns so the fixed DRI now splits each row.
    reshaped[sof.offset + 5..sof.offset + 9].copy_from_slice(&[0, 16, 0, 16]);
    let mut oracle = jpeg_decoder::Decoder::new(original.as_slice());
    oracle.set_color_transform(jpeg_decoder::ColorTransform::None);
    let original_pixels = oracle.decode()?;
    let mut oracle = jpeg_decoder::Decoder::new(reshaped.as_slice());
    oracle.set_color_transform(jpeg_decoder::ColorTransform::None);
    let reshaped_pixels = oracle.decode()?;
    assert_eq!(oracle.info().map(|i| (i.width, i.height)), Some((16, 16)));
    assert_eq!(reshaped_pixels.len(), 16 * 16 * 3);
    // With ColorTransform::None, each output row stores Y, Cb, then Cr spans.
    assert_ne!(&reshaped_pixels[16..32], &reshaped_pixels[32..48]);
    for y in 0..16 {
        for col in 0..2 {
            let source_y = (y / 8 * 2 + col) * 8 + y % 8;
            for component in 0..3 {
                let src = (source_y * 3 + component) * 8;
                let dst = (y * 3 + component) * 16 + col * 8;
                assert_eq!(
                    &reshaped_pixels[dst..dst + 8],
                    &original_pixels[src..src + 8]
                );
            }
        }
    }

    struct ComponentSink<'a> {
        expected: &'a [u8],
        rows: u32,
        finished: bool,
    }
    impl DecodeRowSink for ComponentSink<'_> {
        fn begin_deferred_color(
            &mut self,
            width: u32,
            height: u32,
            delivery: DeferredColorDelivery,
            _: PixelFormat,
            _: &zencodec::ImageInfo,
        ) -> Result<bool, SinkError> {
            assert_eq!((width, height), (16, 16));
            assert_eq!(delivery, DeferredColorDelivery::NativePlanar);
            Ok(true)
        }

        fn provide_next_buffer(
            &mut self,
            _: RowStrip,
            _: &PixelFormat,
        ) -> Result<PixelViewMut<'_>, SinkError> {
            Err("native restart witness requires planar delivery".into())
        }

        fn push_rows(&mut self, _: BatchMeta, _: PixelView<'_>) -> Result<(), SinkError> {
            Err("native restart witness received packed rows".into())
        }

        fn push_strip(
            &mut self,
            meta: BatchMeta,
            strip: zenpixels::Strip<'_>,
        ) -> Result<(), SinkError> {
            let view = strip.into_planar_view().ok_or("expected planar strip")?;
            assert_eq!(meta.y, self.rows);
            assert_eq!(view.width(), 16);
            for (component, role) in [PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr]
                .into_iter()
                .enumerate()
            {
                let plane = view.plane_by_role(role).expect("4:4:4 component plane");
                assert_eq!((plane.width(), plane.height()), (16, view.height()));
                for y in 0..view.height() {
                    let first = ((self.rows + y) as usize * 3 + component) * 16;
                    assert_eq!(
                        plane.row(y),
                        &self.expected[first..first + 16],
                        "{role:?} row {}",
                        self.rows + y
                    );
                }
            }
            self.rows += view.height();
            Ok(())
        }

        fn finish_deferred_color(
            &mut self,
            _: &zencodec::decode::OutputInfo,
            _: &zencodec::ImageInfo,
        ) -> Result<(), SinkError> {
            self.finished = true;
            Ok(())
        }
    }

    let mut decoder = decoder_config()
        .job()
        .with_orientation(zencodec::OrientationHint::Preserve)
        .into_incremental_decoder(&[])?
        .with_native_planar()?
        .with_stream_threads(
            zenjpeg::StreamThreadConfig::new(3).with_single_thread_bytes_per_sec(100.0),
        )?;
    let mut sink = ComponentSink {
        expected: &reshaped_pixels,
        rows: 0,
        finished: false,
    };
    let mut pos = 0;
    for _ in 0..=reshaped.len() {
        let progress = decoder.step(
            Input::new(pos as u64, &reshaped[pos..]).with_total_len(reshaped.len() as u64),
            &mut sink,
            None,
        )?;
        pos += progress.consumed;
        assert_eq!(decoder.last_decode_workers(), 1);
        if matches!(progress.event, Event::Done(_)) {
            break;
        }
    }
    assert_eq!(pos, reshaped.len());
    assert_eq!(sink.rows, 16);
    assert!(sink.finished);
    Ok(())
}

#[test]
fn empty_icc_injection_is_byte_identical_to_an_absent_profile() -> Result<(), Error> {
    let cfg = NativeConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed);
    let pixels = [128u8; 17 * 33 * 3];
    let mut absent = cfg.encode_from_bytes(17, 33, zenjpeg::encoder::PixelLayout::Rgb8Srgb)?;
    let mut empty = cfg
        .request()
        .icc_profile_owned(Vec::new())
        .encode_from_bytes(17, 33, zenjpeg::encoder::PixelLayout::Rgb8Srgb)?;
    absent.push_packed(&pixels, enough::Unstoppable)?;
    empty.push_packed(&pixels, enough::Unstoppable)?;
    let absent = absent.finish()?;
    let empty = empty.finish()?;
    assert_eq!(absent, empty);
    assert!(
        zenjpeg::container::marker::iter(&empty)
            .all(|s| s.kind != zenjpeg::container::MarkerKind::App(2))
    );
    witnesses::oracle(&empty, 17, 33)?;
    Ok(())
}

#[derive(Clone, Copy)]
enum Loan {
    Good,
    Refuse,
    Width,
    Height,
    Format,
}
struct Direct {
    mode: Loan,
    buf: Vec<u8>,
    format: PixelFormat,
    expected: Vec<u8>,
    pending: Option<RowStrip>,
    completed: u32,
}
impl Direct {
    fn check(&mut self) {
        if let Some(p) = self.pending.take() {
            let row_bytes = p.width as usize * self.format.layout().bytes_per_pixel();
            let stride = row_bytes + 17;
            for r in 0..p.height as usize {
                let y = p.y as usize + r;
                assert_eq!(
                    &self.buf[r * stride..r * stride + row_bytes],
                    &self.expected[y * row_bytes..(y + 1) * row_bytes]
                );
                assert!(
                    self.buf[r * stride + row_bytes..(r + 1) * stride]
                        .iter()
                        .all(|&v| v == 165)
                );
            }
            self.completed += p.height;
        }
    }
}
impl DecodeRowSink for Direct {
    fn begin_deferred_color(
        &mut self,
        width: u32,
        height: u32,
        _: zencodec::decode::DeferredColorDelivery,
        format: PixelFormat,
        _: &zencodec::ImageInfo,
    ) -> Result<bool, SinkError> {
        self.begin(width, height, format).map(|()| true)
    }
    fn finish_deferred_color(
        &mut self,
        _: &zencodec::decode::OutputInfo,
        _: &zencodec::ImageInfo,
    ) -> Result<(), SinkError> {
        self.finish()
    }
    fn prefers_direct_write(&self) -> bool {
        true
    }
    fn max_buffer_rows(&self) -> NonZeroU32 {
        NonZeroU32::new(3).unwrap()
    }
    fn provide_next_buffer(
        &mut self,
        p: RowStrip,
        f: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        self.check();
        if matches!(self.mode, Loan::Refuse) {
            return Err("deliberate loan refusal".into());
        }
        let w = if matches!(self.mode, Loan::Width) {
            p.width - 1
        } else {
            p.width
        };
        let h = if matches!(self.mode, Loan::Height) {
            p.height + 1
        } else {
            p.height
        };
        self.format = if matches!(self.mode, Loan::Format) {
            PixelFormat::RGBA8_SRGB
        } else {
            f.clone()
        };
        let stride = w as usize * self.format.layout().bytes_per_pixel() + 17;
        self.buf.resize(stride * h as usize, 165);
        self.buf.fill(165);
        if matches!(self.mode, Loan::Good) {
            self.pending = Some(p);
        }
        Ok(PixelViewMut::new(
            &mut self.buf,
            w,
            h,
            stride,
            &self.format,
        )?)
    }
    fn push_rows(&mut self, _: BatchMeta, _: PixelView<'_>) -> Result<(), SinkError> {
        panic!("direct sink must not receive copied rows")
    }
    fn finish(&mut self) -> Result<(), SinkError> {
        self.check();
        Ok(())
    }
}
#[test]
fn direct_buffer_requests_reject_mismatches_and_preserve_strided_success() -> Result<(), Error> {
    let bytes = fixture();
    let r = decoder_config()
        .job()
        .with_orientation(zencodec::OrientationHint::Preserve)
        .decoder(Cow::Borrowed(&bytes), &[])?
        .decode()?;
    let expected: Vec<u8> = (0..33).flat_map(|y| r.pixels().row(y).to_vec()).collect();
    for mode in [
        Loan::Refuse,
        Loan::Width,
        Loan::Height,
        Loan::Format,
        Loan::Good,
    ] {
        let mut d = decoder_config()
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[])?;
        let mut sink = Direct {
            mode,
            buf: Vec::new(),
            format: PixelFormat::RGB8_SRGB,
            expected: expected.clone(),
            pending: None,
            completed: 0,
        };
        match (mode, drive(&mut d, &bytes, &mut sink)) {
            (Loan::Good, Ok(())) => assert_eq!(sink.completed, 33),
            (Loan::Refuse, Err(StepError::Sink(e))) => {
                assert_eq!(e.to_string(), "deliberate loan refusal")
            }
            (Loan::Width | Loan::Height | Loan::Format, Err(StepError::Codec(e))) => {
                assert!(
                    e.to_string()
                        .contains("sink direct buffer disagrees with request")
                );
                assert_eq!(sink.completed, 0);
            }
            (_, other) => panic!("unexpected direct delivery result: {other:?}"),
        }
    }
    Ok(())
}

#[test]
fn incremental_direct_loans_preserve_selected_packed_layouts_and_padding() -> Result<(), Error> {
    let bytes = fixture();
    let shades: Vec<_> = (0..17 * 33).map(|i| (i * 31) as u8).collect();
    let gray = NativeConfig::grayscale(90.0)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .encode_bytes(&shades, 17, 33, zenjpeg::encoder::PixelLayout::Gray8Srgb)?;
    witnesses::oracle(&gray, 17, 33)?;
    for (bytes, format) in [
        (gray.as_slice(), PixelFormat::GRAY8_SRGB),
        (bytes.as_slice(), PixelFormat::RGBA8_SRGB),
        (bytes.as_slice(), PixelFormat::RGBX8_SRGB),
        (bytes.as_slice(), PixelFormat::BGRA8_SRGB),
        (bytes.as_slice(), PixelFormat::BGRX8_SRGB),
    ] {
        let preferred = [format];
        let job = || {
            decoder_config()
                .job()
                .with_orientation(zencodec::OrientationHint::Preserve)
        };
        let reference = job().decoder(Cow::Borrowed(bytes), &preferred)?.decode()?;
        assert_eq!(reference.pixels().format().layout(), preferred[0].layout());
        let mut decoder = job().into_incremental_decoder(&preferred)?;
        let mut sink = Direct {
            mode: Loan::Good,
            buf: Vec::new(),
            format: preferred[0].clone(),
            expected: (0..33)
                .flat_map(|row| reference.pixels().row(row).to_vec())
                .collect(),
            pending: None,
            completed: 0,
        };
        drive(&mut decoder, bytes, &mut sink).map_err(|error| format!("{error:?}"))?;
        assert_eq!(sink.format.layout(), preferred[0].layout());
        assert_eq!(sink.completed, 33);
    }
    Ok(())
}
