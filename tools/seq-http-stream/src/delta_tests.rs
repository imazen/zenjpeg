//! Focused audit regressions, independent of the HTTP benchmark matrix.
use super::*;
use zencodec::decode::{DecodeJob, DecoderConfig, Event, IncrementalDecode, Input};
use zencodec::encode::{EncodeDeclaration, EncodeJob, EncoderConfig, RowEncoder};
use zenjpeg::{JpegDecoderConfig, encoder::ChromaSubsampling};
use zenpixels::{
    BitPacking, ChromaSiting, ColorSpace, MatrixCoefficients, PlanarBuf, PlaneFormat, PlaneRole,
    SampleType, SignalRange,
};

fn planar(w: u32, h: u32, packed_role: Option<PlaneRole>, packing: BitPacking) -> PlanarBuf {
    let mut formats = [
        PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(2, 2),
        PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(2, 2),
    ];
    for f in &mut formats {
        if Some(f.role()) == packed_role {
            *f = f.try_with_packing(packing).unwrap();
        }
    }
    let mut out = PlanarBuf::new_zeroed(w, h, &formats, zenpixels::RowAlign::Cache64)
        .unwrap()
        .with_color(ColorSpace::SRGB)
        .with_range_override(SignalRange::Full)
        .with_matrix_coefficients(MatrixCoefficients::BT601)
        .with_chroma_siting(ChromaSiting::Center);
    for i in 0..3 {
        let p = &mut out.planes_mut()[i];
        for y in 0..p.height() {
            for (x, v) in p.row_mut(y).iter_mut().enumerate() {
                *v = ((x * 31 + y as usize * 17 + i * 43) % 256) as u8;
            }
        }
    }
    out
}
#[test]
fn audit_native_admission_refuses_partial_codes_and_mismatched_siting_before_output()
-> Result<(), Error> {
    let cfg = config(82.0, ChromaSubsampling::Quarter, 1);
    for role in [PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr] {
        for packing in [BitPacking::lsb(7).unwrap(), BitPacking::msb(5).unwrap()] {
            let p = planar(17, 16, Some(role), packing);
            for batch in [false, true] {
                let mut enc = cfg.clone().job().row_encoder(&EncodeDeclaration::new(
                    17,
                    16,
                    PixelFormat::RGB8_SRGB,
                ))?;
                let before = enc.pending_output().to_vec();
                let result = if batch {
                    enc.push_planar_batch(&[p.as_view()], 3)
                } else {
                    enc.push_planar(p.as_view())
                };
                assert!(result.is_err(), "{role:?} {packing:?} batch={batch}");
                assert_eq!(enc.pending_output(), before);
            }
        }
    }
    for siting in [
        ChromaSiting::Left,
        ChromaSiting::TopLeft,
        ChromaSiting::Top,
        ChromaSiting::Bottom,
    ] {
        let p = planar(17, 16, None, BitPacking::Full).with_chroma_siting(siting);
        for batch in [false, true] {
            let mut enc = cfg.clone().job().row_encoder(&EncodeDeclaration::new(
                17,
                16,
                PixelFormat::RGB8_SRGB,
            ))?;
            let before = enc.pending_output().to_vec();
            let result = if batch {
                enc.push_planar_batch(&[p.as_view()], 3)
            } else {
                enc.push_planar(p.as_view())
            };
            assert!(result.is_err(), "{siting:?} batch={batch}");
            assert_eq!(enc.pending_output(), before);
        }
    }
    Ok(())
}
#[test]
fn audit_native_phase_refusal_and_aligned_strided_crop_success() -> Result<(), Error> {
    let p = planar(22, 36, None, BitPacking::Full);
    let cfg = config(82.0, ChromaSubsampling::Quarter, 1);
    // 0.6 deliberately preserves odd crop phase; dimensions can still match.
    let odd = p.crop_view(zenpixels::PixelRect::new(1, 0, 17, 16))?;
    assert_eq!(odd.plane_by_role(PlaneRole::Cb).unwrap().width(), 9);
    assert_eq!(odd.crop_origin(), (1, 0));
    for batch in [false, true] {
        let mut enc = cfg.clone().job().row_encoder(&EncodeDeclaration::new(
            17,
            16,
            PixelFormat::RGB8_SRGB,
        ))?;
        let before = enc.pending_output().to_vec();
        let result = if batch {
            enc.push_planar_batch(std::slice::from_ref(&odd), 3)
        } else {
            enc.push_planar(odd.clone())
        };
        assert!(result.is_err());
        assert_eq!(enc.pending_output(), before);
    }
    // A later invalid batch entry must also be admitted before processing any entry.
    let first = p.crop_view(zenpixels::PixelRect::new(0, 0, 17, 16))?;
    let bad = p.crop_view(zenpixels::PixelRect::new(1, 16, 17, 16))?;
    let mut enc =
        cfg.clone()
            .job()
            .row_encoder(&EncodeDeclaration::new(17, 32, PixelFormat::RGB8_SRGB))?;
    let before = enc.pending_output().to_vec();
    assert!(enc.push_planar_batch(&[first, bad], 3).is_err());
    assert_eq!(enc.pending_output(), before);
    let aligned = p.crop_view(zenpixels::PixelRect::new(2, 2, 17, 16))?;
    let mut tight = planar(17, 16, None, BitPacking::Full);
    for i in 0..3 {
        let src = aligned.planes()[i];
        let dst = &mut tight.planes_mut()[i];
        for y in 0..src.height() {
            dst.row_mut(y).copy_from_slice(src.row(y));
        }
    }
    let mut outputs = Vec::new();
    for view in [
        aligned,
        tight.as_view().with_chroma_siting(ChromaSiting::Unknown),
    ] {
        for batch in [false, true] {
            let mut enc = cfg.clone().job().row_encoder(&EncodeDeclaration::new(
                17,
                16,
                PixelFormat::RGB8_SRGB,
            ))?;
            if batch {
                enc.push_planar_batch(std::slice::from_ref(&view), 3)?;
            } else {
                enc.push_planar(view.clone())?;
            }
            outputs.push(enc.finish()?.into_vec());
        }
    }
    let reference = oracle(&outputs[0], 17, 16)?;
    for out in &outputs {
        assert_eq!(out, &outputs[0]);
        assert!(score(&reference, &oracle(out, 17, 16)?, 17, 16)?.is_finite());
    }
    Ok(())
}
fn source(height: u32) -> Result<Vec<u8>, Error> {
    let rgb: Vec<_> = (0..16 * height * 3)
        .map(|i| ((i * 73 + i / 11 * 19) % 256) as u8)
        .collect();
    Ok(config(90.0, ChromaSubsampling::Quarter, 1)
        .encode(PixelView::new(
            &rgb,
            16,
            height,
            48,
            &zenpixels::formats::RGB8_SRGB,
        )?)?
        .into_vec())
}
fn rst_positions(bytes: &[u8]) -> Vec<usize> {
    bytes
        .windows(2)
        .enumerate()
        .filter_map(|(i, b)| (b[0] == 255 && (208..=215).contains(&b[1])).then_some(i))
        .collect()
}
fn transcode(bytes: &[u8], threads: usize, chunk: usize) -> Result<(Vec<u8>, usize), Error> {
    let mut cfg = JpegDecoderConfig::new();
    *cfg.inner_mut() = cfg.inner().clone().num_threads(1);
    let mut d = cfg
        .job()
        .with_orientation(zencodec::OrientationHint::Preserve)
        .into_incremental_decoder(&[])?
        .with_native_planar()?
        .with_stream_threads(
            zenjpeg::StreamThreadConfig::new(threads).with_single_thread_bytes_per_sec(100.0),
        )?;
    d.observe_arrival(bytes.len(), std::time::Duration::from_millis(1));
    let mut sink = TranscodeSink::new(config(82.0, ChromaSubsampling::Quarter, 1));
    let mut pos = 0;
    let mut out = Vec::new();
    let mut workers = 1;
    loop {
        let end = (pos + chunk).min(bytes.len());
        let p = d
            .step(
                Input::new(pos as u64, &bytes[pos..end]).with_total_len(bytes.len() as u64),
                &mut sink,
                None,
            )
            .map_err(|e| format!("{e:?}"))?;
        pos += p.consumed;
        workers = workers.max(d.last_decode_workers());
        out.extend_from_slice(sink.pending());
        let n = sink.pending().len();
        sink.consume(n);
        if let Event::Done(output) = p.event {
            sink.complete(&output)?;
            out.extend_from_slice(sink.pending());
            break;
        }
    }
    Ok((out, workers))
}
#[test]
fn audit_surplus_rst_after_initial_waves_errors_across_chunk_splits() -> Result<(), Error> {
    let input = source(64)?;
    let marks = rst_positions(&input);
    assert_eq!(marks.len(), 3);
    let split = marks[1] + 2;
    for workers in [2, 3, 6] {
        for tail_chunk in [1, 2, 7, 65536] {
            let mut bad = input.clone();
            bad.splice(bad.len() - 2..bad.len() - 2, [255, 211, 255, 212]);
            let mut cfg = JpegDecoderConfig::new();
            *cfg.inner_mut() = cfg.inner().clone().num_threads(1);
            let mut d = cfg
                .job()
                .with_orientation(zencodec::OrientationHint::Preserve)
                .into_incremental_decoder(&[])?
                .with_native_planar()?
                .with_stream_threads(
                    zenjpeg::StreamThreadConfig::new(workers)
                        .with_single_thread_bytes_per_sec(100.0),
                )?;
            d.observe_arrival(input.len(), std::time::Duration::from_millis(1));
            let mut sink = TranscodeSink::new(config(82.0, ChromaSubsampling::Quarter, 1));
            let mut pos = 0;
            let mut parallel = false;
            loop {
                let p = d
                    .step(Input::new(pos as u64, &input[pos..split]), &mut sink, None)
                    .map_err(|e| format!("{e:?}"))?;
                pos += p.consumed;
                parallel |= d.last_decode_workers() > 1;
                if pos == split && matches!(p.event, Event::Need) {
                    break;
                }
            }
            assert!(
                parallel,
                "must pass valid initial wave before malformed suffix"
            );
            let mut refused = false;
            loop {
                let end = (pos + tail_chunk).min(bad.len());
                match d.step(
                    Input::new(pos as u64, &bad[pos..end]).with_total_len(bad.len() as u64),
                    &mut sink,
                    None,
                ) {
                    Err(zencodec::decode::StepError::Codec(e)) => {
                        assert!(format!("{e:?}").contains("surplus restart"), "{e:?}");
                        refused = true;
                        break;
                    }
                    Err(e) => return Err(format!("unexpected non-codec refusal: {e:?}").into()),
                    Ok(p) => {
                        pos += p.consumed;
                        if matches!(p.event, Event::Done(_)) {
                            break;
                        }
                    }
                }
            }
            assert!(refused, "T={workers}, split={tail_chunk}");
        }
    }
    Ok(())
}
#[test]
fn audit_balanced_restart_number_recovery_matches_serial_through_wave_transitions()
-> Result<(), Error> {
    let input = source(208)?;
    let marks = rst_positions(&input);
    for bad_index in [0, 1, 7, 8, 9, 11] {
        let mut bad = input.clone();
        bad[marks[bad_index] + 1] = 208 + (((bad_index + 3) & 7) as u8);
        let (serial, _) =
            transcode(&bad, 1, 65536).map_err(|e| format!("bad_index={bad_index} serial: {e}"))?;
        for chunk in [97, 65536] {
            let (parallel, workers) = transcode(&bad, 3, chunk)
                .map_err(|e| format!("bad_index={bad_index} parallel chunk={chunk}: {e}"))?;
            assert_eq!(parallel, serial, "index={bad_index}, chunk={chunk}");
            if chunk == 65536 {
                assert!(workers > 1);
            }
            let ref_pixels = oracle(&serial, 16, 208)?;
            assert!(score(&ref_pixels, &oracle(&parallel, 16, 208)?, 16, 208)?.is_finite());
        }
    }
    // Fill bytes before an opening RST must not count as an extra closing
    // boundary when a wave follows serial progress or prefix compaction.
    let mut filled = input.clone();
    filled.splice(marks[7]..marks[7], [255, 255]);
    let (serial, _) = transcode(&filled, 1, 65536)?;
    for chunk in [1, 2, 7, 97, 65536] {
        let (parallel, workers) = transcode(&filled, 3, chunk)?;
        assert_eq!(parallel, serial, "filled opening RST, chunk={chunk}");
        if chunk == 65536 {
            assert!(workers > 1);
        }
        let ref_pixels = oracle(&serial, 16, 208)?;
        assert!(score(&ref_pixels, &oracle(&parallel, 16, 208)?, 16, 208)?.is_finite());
    }
    Ok(())
}
