#![forbid(unsafe_code)]
use zencodec::{
    decode::{BatchMeta, DecodeRowSink, DeferredColorDelivery, OutputInfo, SinkError},
    encode::{EncodeDeclaration, EncodeJob, EncoderConfig, RowEncoder},
};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig as NativeConfig, HuffmanStrategy};
use zenjpeg::{JpegEncoderConfig, JpegHeaderBoundNativeEncoder, JpegRowEncoder};
use zenpixels::{PixelFormat, PixelView, PixelViewMut};
pub type Error = Box<dyn std::error::Error + Send + Sync>;

pub fn config(q: f32, sampling: ChromaSubsampling, dri: u16) -> JpegEncoderConfig {
    let mut c = JpegEncoderConfig::ycbcr(q, sampling);
    *c.inner_mut() = NativeConfig::ycbcr(q, sampling)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .restart_mcu_rows_exact(dri);
    c
}
/// Immediate forwarding sink. The decoder lends its MCU strip directly to the
/// row encoder; the HTTP writer later borrows its pending compressed bytes.
pub struct TranscodeSink {
    config: JpegEncoderConfig,
    pub encoder: Option<JpegRowEncoder>,
    native: Option<JpegHeaderBoundNativeEncoder>,
    completion: Option<(OutputInfo, zencodec::ImageInfo)>,
    pub tail: Vec<u8>,
    pub strips: usize,
    pub finished: bool,
    pub worker_histogram: [usize; 65],
    pub max_workers: usize,
}
impl TranscodeSink {
    pub fn new(config: JpegEncoderConfig) -> Self {
        Self {
            config,
            encoder: None,
            native: None,
            completion: None,
            tail: Vec::new(),
            strips: 0,
            finished: false,
            worker_histogram: [0; 65],
            max_workers: 6,
        }
    }
    pub fn pending(&self) -> &[u8] {
        if let Some(native) = &self.native {
            return native.pending_output();
        }
        self.encoder
            .as_ref()
            .map_or(&self.tail, |e| e.pending_output())
    }
    pub fn consume(&mut self, n: usize) {
        if let Some(native) = &mut self.native {
            native.consume_output(n);
        } else if let Some(e) = &mut self.encoder {
            e.consume_output(n)
        } else {
            self.tail.drain(..n.min(self.tail.len()));
        }
    }
    /// Complete only after receiving the matching decoder Done event.
    pub fn complete(&mut self, done: &OutputInfo) -> Result<(), Error> {
        if let Some(native) = self.native.take() {
            let (output, info) = self
                .completion
                .take()
                .ok_or("missing deferred completion")?;
            if &output != done {
                return Err("decoder Done disagrees with deferred completion".into());
            }
            self.tail = native.finish_verified(done, &info)?.into_vec();
            self.finished = true;
        } else if !self.finished {
            return Err("decoder Done before sink completion".into());
        }
        Ok(())
    }
}
impl DecodeRowSink for TranscodeSink {
    fn begin(&mut self, w: u32, h: u32, f: PixelFormat) -> Result<(), SinkError> {
        if self.encoder.is_some() || self.native.is_some() || self.finished {
            return Err("duplicate begin".into());
        }
        let enc = self
            .config
            .clone()
            .job()
            .row_encoder(&EncodeDeclaration::new(w, h, f))?;
        assert!(
            !enc.pending_output().is_empty(),
            "fixed sequential header must be immediate"
        );
        self.encoder = Some(enc);
        Ok(())
    }
    fn begin_deferred_color(
        &mut self,
        width: u32,
        height: u32,
        delivery: DeferredColorDelivery,
        provisional: PixelFormat,
        header: &zencodec::ImageInfo,
    ) -> Result<bool, SinkError> {
        if delivery != DeferredColorDelivery::NativePlanar {
            return Ok(false);
        }
        if self.encoder.is_some() || self.native.is_some() || self.finished {
            return Err("duplicate begin".into());
        }
        let format = zencodec::helpers::pixel_format_for_decoded_pixels(
            provisional.layout(),
            &header.source_color,
            None,
        )?;
        self.native = Some(self.config.clone().job().native_row_encoder_header_bound(
            &EncodeDeclaration::new(width, height, format),
            header,
            zencodec::MetadataPolicy::PreserveExact,
            1024 * 1024,
        )?);
        Ok(true)
    }

    fn finish_deferred_color(
        &mut self,
        output: &OutputInfo,
        info: &zencodec::ImageInfo,
    ) -> Result<(), SinkError> {
        if self.completion.is_some() {
            return Err("unexpected native completion".into());
        }
        self.native
            .as_mut()
            .ok_or("unexpected native completion")?
            .validate_completion(output, info)?;
        self.completion = Some((output.clone(), info.clone()));
        Ok(())
    }

    fn provide_next_buffer(
        &mut self,
        _: zencodec::decode::RowStrip,
        _: &PixelFormat,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        Err("forwarding sink requires borrowed strips".into())
    }
    fn push_rows(&mut self, _: BatchMeta, p: PixelView<'_>) -> Result<(), SinkError> {
        self.encoder
            .as_mut()
            .ok_or("rows before begin")?
            .push_rows(p)?;
        self.strips += 1;
        self.worker_histogram[1] += 1;
        Ok(())
    }
    fn push_strip(&mut self, _: BatchMeta, p: zenpixels::Strip<'_>) -> Result<(), SinkError> {
        let planes = p.into_planar_view().ok_or("expected planar strip")?;
        let enc = self.native.as_mut().ok_or("planes before begin")?;
        let height = planes.height();
        let vf = planes
            .plane_by_role(zenpixels::PlaneRole::Cb)
            .map_or(1, |p| p.format().subsampling().1.get()) as u32;
        let sh = 8 * vf;
        let count = height.div_ceil(sh) as usize;
        if count > 1 {
            if count > 64 {
                return Err("native batch exceeds harness bound".into());
            }
            let views: smallvec::SmallVec<[zenpixels::PlanarView<'_>; 64]> = (0..count)
                .map(|i| {
                    let y = i as u32 * sh;
                    planes
                        .sub_rows(y, sh.min(height - y))
                        .expect("MCU-aligned checked batch")
                })
                .collect();
            enc.push_planar_batch(&views[..count], self.max_workers)?;
        } else {
            enc.push_planar(planes)?;
        }
        self.worker_histogram[enc.last_stream_workers().min(64)] += 1;
        self.strips += count;
        Ok(())
    }
    fn finish(&mut self) -> Result<(), SinkError> {
        let enc = self.encoder.take().ok_or("finish before begin")?;
        self.tail = enc.finish()?.into_vec();
        self.finished = true;
        Ok(())
    }
}

/// Independent marker-envelope check for the sequential outputs of this tool.
/// Entropy correctness is checked separately by both external Rust decoders.
pub fn marker_structure(bytes: &[u8], w: u32, h: u32) -> Result<(usize, usize), Error> {
    if !bytes.starts_with(&[255, 216]) {
        return Err("missing SOI".into());
    }
    let mut pos = 2;
    let mut dri = 0usize;
    let mut cols = 0usize;
    let mut rows = 0usize;
    loop {
        if bytes.get(pos) != Some(&255) {
            return Err("invalid header marker".into());
        }
        while bytes.get(pos) == Some(&255) {
            pos += 1;
        }
        let code = *bytes.get(pos).ok_or("truncated marker")?;
        pos += 1;
        let n = u16::from_be_bytes(
            bytes
                .get(pos..pos + 2)
                .ok_or("truncated marker length")?
                .try_into()?,
        ) as usize;
        if n < 2 || pos + n > bytes.len() {
            return Err("invalid marker length".into());
        }
        let data = &bytes[pos + 2..pos + n];
        match code {
            192 | 193 => {
                if data.len() < 6
                    || data[0] != 8
                    || u16::from_be_bytes([data[1], data[2]]) as u32 != h
                    || u16::from_be_bytes([data[3], data[4]]) as u32 != w
                {
                    return Err("SOF facts disagree".into());
                }
                let comps = data[5] as usize;
                if data.len() != 6 + 3 * comps {
                    return Err("invalid SOF components".into());
                }
                let hf = data[7] >> 4;
                let vf = data[7] & 15;
                if hf == 0 || vf == 0 {
                    return Err("invalid sampling".into());
                }
                cols = (w as usize).div_ceil(8 * hf as usize);
                rows = (h as usize).div_ceil(8 * vf as usize);
            }
            221 => {
                if data.len() != 2 {
                    return Err("invalid DRI".into());
                }
                dri = u16::from_be_bytes(data.try_into()?) as usize;
            }
            218 => {
                pos += n;
                break;
            }
            _ => {}
        }
        pos += n;
    }
    if cols == 0 || rows == 0 || (dri > 0 && !dri.is_multiple_of(cols)) {
        return Err("missing SOF or unaligned DRI".into());
    }
    let mut rst = 0usize;
    loop {
        let b = *bytes.get(pos).ok_or("missing EOI")?;
        pos += 1;
        if b != 255 {
            continue;
        }
        while bytes.get(pos) == Some(&255) {
            pos += 1;
        }
        let b = *bytes.get(pos).ok_or("truncated entropy marker")?;
        pos += 1;
        match b {
            0 => {}
            208..=215 => {
                if b != 208 + (rst % 8) as u8 {
                    return Err("RST numbering".into());
                }
                rst += 1;
            }
            217 => {
                if pos != bytes.len() {
                    return Err("trailing output bytes".into());
                }
                break;
            }
            _ => return Err("unexpected sequential scan marker".into()),
        }
    }
    let expected = (cols * rows - 1).checked_div(dri).unwrap_or(0);
    if rst != expected {
        return Err(format!("RST count {rst}, expected {expected}").into());
    }
    Ok((if dri == 0 { 0 } else { dri / cols }, rst))
}

pub fn oracle(bytes: &[u8], w: u32, h: u32) -> Result<Vec<u8>, Error> {
    marker_structure(bytes, w, h)?;
    let mut z = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(bytes));
    let mut rgb = z.decode()?;
    let info = z.info().ok_or("zune info missing")?;
    let area = w as usize * h as usize;
    if (info.width as u32, info.height as u32) != (w, h) || ![area, area * 3].contains(&rgb.len()) {
        return Err("zune dimensions/layout".into());
    }
    let mut j = jpeg_decoder::Decoder::new(std::io::Cursor::new(bytes));
    let pixels = j.decode()?;
    let info = j.info().ok_or("jpeg-decoder info missing")?;
    if (info.width as u32, info.height as u32) != (w, h)
        || ![area, area * 3].contains(&pixels.len())
    {
        return Err("jpeg-decoder dimensions/layout".into());
    }
    if rgb.len() == area {
        rgb = rgb.into_iter().flat_map(|v| [v; 3]).collect();
    }
    #[cfg(test)]
    if let Some(path) = std::env::var_os("SEQ_HTTP_DJPEG") {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let mut child = Command::new(path)
            .args(["-outfile", "/dev/null"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()?;
        child.stdin.take().ok_or("djpeg stdin")?.write_all(bytes)?;
        let result = child.wait_with_output()?;
        if !result.status.success() || !result.stderr.is_empty() {
            return Err(format!("djpeg: {}", String::from_utf8_lossy(&result.stderr)).into());
        }
    }
    Ok(rgb)
}
pub fn score(a: &[u8], b: &[u8], w: u32, h: u32) -> Result<f64, Error> {
    let stride = w as usize * 3;
    let a_view = fast_ssim2::PixelView::new(a, w, h, stride, fast_ssim2::PixelFormat::RGB8_SRGB)?;
    let b_view = fast_ssim2::PixelView::new(b, w, h, stride, fast_ssim2::PixelFormat::RGB8_SRGB)?;
    Ok(fast_ssim2::compute_ssimulacra2(&a_view, &b_view)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zencodec::decode::{DecodeJob, DecoderConfig, Event, IncrementalDecode, Input};
    use zenjpeg::JpegDecoderConfig;
    use zenjpeg::decoder::ChromaUpsampling;
    #[test]
    fn native_lending_refuses_converted_output_descriptors() -> Result<(), Error> {
        use std::borrow::Cow;
        let (w, h) = (129, 97);
        let pixels = source(w, h);
        let input = config(90.0, ChromaSubsampling::Quarter, 1)
            .encode(PixelView::new(
                &pixels,
                w,
                h,
                w as usize * 3,
                &zenpixels::formats::RGB8_SRGB,
            )?)?
            .into_vec();
        let mut dc = JpegDecoderConfig::new();
        *dc.inner_mut() = dc.inner().clone().num_threads(1);
        for format in [
            PixelFormat::RGBA8_SRGB,
            PixelFormat::RGB16_SRGB,
            PixelFormat::RGBF32_LINEAR,
        ] {
            assert!(
                dc.clone()
                    .job()
                    .with_orientation(zencodec::OrientationHint::Preserve)
                    .streaming_decoder(Cow::Borrowed(&input), std::slice::from_ref(&format))?
                    .with_native_planar()
                    .is_err(),
                "converted format {format:?}"
            );
            let decoder = dc
                .clone()
                .job()
                .with_orientation(zencodec::OrientationHint::Preserve)
                .into_incremental_decoder(&[format])?
                .with_native_planar();
            let Ok(mut decoder) = decoder else {
                continue;
            };
            let mut sink = TranscodeSink::new(config(82.0, ChromaSubsampling::Quarter, 1));
            let mut pos = 0;
            loop {
                match decoder.step(
                    Input::new(pos as u64, &input[pos..]).with_total_len(input.len() as u64),
                    &mut sink,
                    None,
                ) {
                    Err(_) => break,
                    Ok(p) => {
                        pos += p.consumed;
                        assert!(
                            !matches!(p.event, Event::Done(_)),
                            "converted descriptor must refuse native lending"
                        );
                    }
                }
            }
            assert!(
                sink.encoder.is_none(),
                "refuse before publishing a mismatched native header"
            );
        }
        // Gray is not a supported preference for a color frame: negotiation
        // keeps RGB8, so native lending remains valid for this fallback.
        assert!(
            dc.job()
                .with_orientation(zencodec::OrientationHint::Preserve)
                .streaming_decoder(Cow::Borrowed(&input), &[PixelFormat::GRAY8_SRGB])?
                .with_native_planar()
                .is_ok()
        );
        Ok(())
    }
    #[test]
    fn native_gray_and_lending_reader_mode_are_explicit() -> Result<(), Error> {
        use std::borrow::Cow;
        use zencodec::decode::StreamingDecode;
        let (w, h) = (129, 97);
        let gray: Vec<_> = (0..w * h)
            .map(|i| ((i * 73 + i / w * 17) % 256) as u8)
            .collect();
        let mut cfg = JpegEncoderConfig::grayscale(82.0);
        *cfg.inner_mut() = NativeConfig::grayscale(82.0)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .restart_mcu_rows_exact(1);
        let input = cfg
            .clone()
            .encode(PixelView::new(
                &gray,
                w,
                h,
                w as usize,
                &zenpixels::formats::GRAY8_SRGB,
            )?)?
            .into_vec();
        let reference = oracle(&input, w, h)?;
        let mut dc = JpegDecoderConfig::new();
        *dc.inner_mut() = dc.inner().clone().num_threads(1);
        let mut reader = dc
            .clone()
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .streaming_decoder(Cow::Borrowed(&input), &[])?
            .with_native_planar()?;
        assert!(
            reader.next_batch().is_err(),
            "native selection must reject packed reads"
        );
        let mut rows = 0;
        while let Some(strip) = reader.next_strip()? {
            let planes = strip
                .strip
                .into_planar_view()
                .ok_or("expected planar strip")?;
            assert!(planes.plane_by_role(zenpixels::PlaneRole::Y).is_some());
            assert!(planes.plane_by_role(zenpixels::PlaneRole::Cb).is_none());
            rows += planes.height();
        }
        assert_eq!(rows, h);
        let mut decoder = dc
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[])?
            .with_native_planar()?
            .with_stream_threads(
                zenjpeg::StreamThreadConfig::new(6).with_single_thread_bytes_per_sec(100.0),
            )?;
        decoder.observe_arrival(input.len(), std::time::Duration::from_millis(1));
        let mut sink = TranscodeSink::new(cfg);
        let mut output = Vec::new();
        let mut pos = 0;
        loop {
            let p = decoder
                .step(
                    Input::new(pos as u64, &input[pos..]).with_total_len(input.len() as u64),
                    &mut sink,
                    None,
                )
                .map_err(|e| format!("{e:?}"))?;
            pos += p.consumed;
            output.extend_from_slice(sink.pending());
            let n = sink.pending().len();
            sink.consume(n);
            if let Event::Done(done) = p.event {
                sink.complete(&done)?;
                output.extend_from_slice(sink.pending());
                break;
            }
        }
        let decoded = oracle(&output, w, h)?;
        assert!(score(&reference, &decoded, w, h)?.is_finite());
        Ok(())
    }
    fn source(w: u32, h: u32) -> Vec<u8> {
        (0..w * h * 3)
            .map(|i| {
                let x = i / 3 % w;
                let y = i / 3 / w;
                ((x * 13 + y * 29 + (x * y) % 113 + (i % 3) * 37) ^ ((x / 8 + y / 8) * 17)) as u8
            })
            .collect()
    }
    #[test]
    fn incremental_native_and_fancy_rgb_are_valid_and_stream_before_eof() -> Result<(), Error> {
        for (w, h) in [(17, 65), (129, 97)] {
            let pixels = source(w, h);
            for sampling in [
                ChromaSubsampling::None,
                ChromaSubsampling::HalfHorizontal,
                ChromaSubsampling::Quarter,
            ] {
                let input = config(90.0, sampling, 1)
                    .encode(PixelView::new(
                        &pixels,
                        w,
                        h,
                        w as usize * 3,
                        &zenpixels::formats::RGB8_SRGB,
                    )?)?
                    .into_vec();
                let reference = oracle(&input, w, h)?;
                for planar in [false, true] {
                    let mut dc = JpegDecoderConfig::new();
                    if planar {
                        *dc.inner_mut() = dc
                            .inner()
                            .clone()
                            .chroma_upsampling(ChromaUpsampling::NearestNeighbor)
                            .num_threads(1);
                    }
                    let decoder = dc
                        .job()
                        .with_orientation(zencodec::OrientationHint::Preserve)
                        .into_incremental_decoder(&[])?;
                    let mut decoder = if planar {
                        decoder.with_native_planar()?.with_stream_threads(
                            zenjpeg::StreamThreadConfig::new(6)
                                .with_single_thread_bytes_per_sec(100.0),
                        )?
                    } else {
                        decoder
                    };
                    decoder.observe_arrival(100000, std::time::Duration::from_millis(1));
                    let mut sink = TranscodeSink::new(config(82.0, sampling, 1));
                    let mut output = Vec::new();
                    let mut pos = 0;
                    let mut early = false;
                    for _ in 0..100000 {
                        let end = (pos + 127).min(input.len());
                        let progress = decoder
                            .step(
                                Input::new(pos as u64, &input[pos..end])
                                    .with_total_len(input.len() as u64),
                                &mut sink,
                                None,
                            )
                            .map_err(|e| format!("{e:?}"))?;
                        pos += progress.consumed;
                        if !sink.pending().is_empty() {
                            early |= pos < input.len();
                            output.extend_from_slice(sink.pending());
                            let n = sink.pending().len();
                            sink.consume(n);
                        }
                        if let Event::Done(done) = progress.event {
                            sink.complete(&done)?;
                            output.extend_from_slice(sink.pending());
                            break;
                        }
                    }
                    assert!(sink.finished);
                    assert_eq!(
                        early, planar,
                        "only the admitted native writer emits before EOF"
                    );
                    let decoded = oracle(&output, w, h)?;
                    assert!(score(&reference, &decoded, w, h)?.is_finite());
                }
            }
        }
        Ok(())
    }
    #[test]
    fn native_parallel_restart_batches_match_serial_bytes() -> Result<(), Error> {
        use zenpixels::{
            ColorSpace, MatrixCoefficients, PlanarBuf, PlaneFormat, PlaneRole, SampleType,
            SignalRange,
        };
        for sampling in [
            ChromaSubsampling::None,
            ChromaSubsampling::HalfHorizontal,
            ChromaSubsampling::Quarter,
        ] {
            let (w, h) = (129u32, 193u32);
            let hf = sampling.h_factor();
            let vf = sampling.v_factor();
            let formats = [
                PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(hf, vf),
                PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(hf, vf),
            ];
            let mut frame = PlanarBuf::new_zeroed(w, h, &formats, zenpixels::RowAlign::Tight)?
                .with_color(ColorSpace::SRGB)
                .with_matrix_coefficients(MatrixCoefficients::BT601)
                .with_range_override(SignalRange::Full);
            for i in 0..3 {
                let p = &mut frame.planes_mut()[i];
                for y in 0..p.height() {
                    for (x, v) in p.row_mut(y).iter_mut().enumerate() {
                        *v = if i == 0 {
                            ((x * 17 + y as usize * 31 + (x * y as usize) % 93) % 256) as u8
                        } else {
                            (80 + (x / 8 * 13 + y as usize / 8 * 17 + i * 19) % 100) as u8
                        };
                    }
                }
            }
            let sh = 8 * vf as u32;
            let strips: Vec<_> = (0..h)
                .step_by(sh as usize)
                .map(|y| {
                    frame
                        .crop_view(zenpixels::PixelRect::new(0, y, w, sh.min(h - y)))
                        .unwrap()
                })
                .collect();
            for dri in [1, 4] {
                let cfg = config(82.0, sampling, dri);
                let declaration = EncodeDeclaration::new(w, h, zenpixels::PixelFormat::RGB8_SRGB);
                let mut serial = cfg.clone().job().row_encoder(&declaration)?;
                for p in &strips {
                    serial.push_planar(p.clone())?;
                }
                let serial = serial.finish()?.into_vec();
                let reference = oracle(&serial, w, h)?;
                for threads in [1, 2, 6] {
                    let mut batch = cfg.clone().job().row_encoder(&declaration)?;
                    batch.push_planar_batch(&strips, threads)?;
                    let batch = batch.finish()?.into_vec();
                    assert_eq!(
                        batch, serial,
                        "sampling={sampling:?}, dri={dri}, workers={threads}"
                    );
                    let pixels = oracle(&batch, w, h)?;
                    assert!(score(&reference, &pixels, w, h)?.is_finite());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn adaptive_incremental_waves_match_serial_at_every_restart_mode() -> Result<(), Error> {
        use zencodec::decode::{DecodeJob, DecoderConfig, Event, IncrementalDecode, Input};
        use zenjpeg::JpegDecoderConfig;
        let (w, h) = (1920u32, 1080u32);
        let pixels = source(w, h);
        for sampling in [
            ChromaSubsampling::None,
            ChromaSubsampling::HalfHorizontal,
            ChromaSubsampling::Quarter,
        ] {
            for dri in [0, 1, 4] {
                let input = config(90.0, sampling, dri)
                    .encode(PixelView::new(
                        &pixels,
                        w,
                        h,
                        w as usize * 3,
                        &zenpixels::formats::RGB8_SRGB,
                    )?)?
                    .into_vec();
                let mut runs = Vec::new();
                for threads in [1, 6] {
                    let mut dc = JpegDecoderConfig::new();
                    *dc.inner_mut() = dc
                        .inner()
                        .clone()
                        .chroma_upsampling(zenjpeg::decoder::ChromaUpsampling::NearestNeighbor)
                        .num_threads(1);
                    let mut d = dc
                        .job()
                        .with_orientation(zencodec::OrientationHint::Preserve)
                        .into_incremental_decoder(&[])?
                        .with_native_planar()?
                        .with_stream_threads(
                            zenjpeg::StreamThreadConfig::new(threads)
                                .with_single_thread_bytes_per_sec(100.0),
                        )?;
                    d.observe_arrival(input.len(), std::time::Duration::from_millis(1));
                    let mut sink = TranscodeSink::new(config(82.0, sampling, 1));
                    let mut pos = 0;
                    let mut out = Vec::new();
                    let mut max_decode = 1;
                    loop {
                        let p = d
                            .step(
                                Input::new(pos as u64, &input[pos..])
                                    .with_total_len(input.len() as u64),
                                &mut sink,
                                None,
                            )
                            .map_err(|e| format!("{sampling:?} dri={dri} T={threads}: {e:?}"))?;
                        max_decode = max_decode.max(d.last_decode_workers());
                        pos += p.consumed;
                        out.extend_from_slice(sink.pending());
                        let n = sink.pending().len();
                        sink.consume(n);
                        if let Event::Done(done) = p.event {
                            sink.complete(&done)?;
                            out.extend_from_slice(sink.pending());
                            break;
                        }
                    }
                    if dri > 0 && threads > 1 {
                        assert!(
                            max_decode > 1,
                            "parallel restart decode must execute: {sampling:?}, DRI={dri}"
                        );
                    }
                    oracle(&out, w, h)?;
                    runs.push(out);
                }
                assert_eq!(
                    runs[0], runs[1],
                    "adaptive changed pixels/bytes: {sampling:?}, DRI={dri}"
                );
                // Both runs are identical bytes and share this scalar score.
                assert!(score(&oracle(&input, w, h)?, &oracle(&runs[0], w, h)?, w, h)?.is_finite());
            }
        }
        Ok(())
    }

    #[test]
    fn fancy_incremental_is_pixel_exact_with_flat_and_textured_chroma() -> Result<(), Error> {
        use zencodec::decode::{Decode, DecodeJob, DecoderConfig, Event, IncrementalDecode, Input};
        struct Compare<'a> {
            expected: PixelView<'a>,
            next: u32,
        }
        impl DecodeRowSink for Compare<'_> {
            fn begin_deferred_color(
                &mut self,
                _: u32,
                _: u32,
                delivery: DeferredColorDelivery,
                _: PixelFormat,
                _: &zencodec::ImageInfo,
            ) -> Result<bool, SinkError> {
                Ok(delivery == DeferredColorDelivery::Packed)
            }
            fn finish_deferred_color(
                &mut self,
                output: &OutputInfo,
                _: &zencodec::ImageInfo,
            ) -> Result<(), SinkError> {
                assert_eq!(&output.native_format, self.expected.format());
                self.finish()
            }

            fn provide_next_buffer(
                &mut self,
                _: zencodec::decode::RowStrip,
                _: &PixelFormat,
            ) -> Result<PixelViewMut<'_>, SinkError> {
                Err("must lend rows".into())
            }
            fn push_rows(&mut self, meta: BatchMeta, p: PixelView<'_>) -> Result<(), SinkError> {
                assert_eq!(meta.y, self.next);
                for row in 0..p.height() {
                    assert_eq!(
                        p.row(row),
                        self.expected.row(meta.y + row),
                        "fancy seam row {}",
                        meta.y + row
                    );
                }
                self.next += p.height();
                Ok(())
            }
        }
        for (w, h) in [(17u32, 65u32), (129, 97)] {
            for smooth in [false, true] {
                let mut pixels = source(w, h);
                if smooth {
                    for y in 0..h {
                        for x in 0..w {
                            let base = 80 + ((x * 13 + y * 7) % 60) as u8;
                            let off = (((x / 16 + y / 16) % 3) * 10) as u8;
                            let i = ((y * w + x) * 3) as usize;
                            pixels[i..i + 3].copy_from_slice(&[base + off, base, base + 20 - off]);
                        }
                    }
                }
                for sampling in [
                    ChromaSubsampling::None,
                    ChromaSubsampling::HalfHorizontal,
                    ChromaSubsampling::Quarter,
                ] {
                    let input = config(90.0, sampling, 1)
                        .encode(PixelView::new(
                            &pixels,
                            w,
                            h,
                            w as usize * 3,
                            &zenpixels::formats::RGB8_SRGB,
                        )?)?
                        .into_vec();
                    let mut dc = zenjpeg::JpegDecoderConfig::new();
                    *dc.inner_mut() = dc.inner().clone().num_threads(1);
                    let expected = dc
                        .clone()
                        .job()
                        .with_orientation(zencodec::OrientationHint::Preserve)
                        .decoder(std::borrow::Cow::Borrowed(&input), &[])?
                        .decode()?;
                    for size in [1usize, 7, 127, 4096] {
                        let mut d = dc
                            .clone()
                            .job()
                            .with_orientation(zencodec::OrientationHint::Preserve)
                            .into_incremental_decoder(&[])?;
                        let mut sink = Compare {
                            expected: expected.pixels(),
                            next: 0,
                        };
                        let mut pos = 0;
                        loop {
                            let end = (pos + size).min(input.len());
                            let p = d
                                .step(
                                    Input::new(pos as u64, &input[pos..end])
                                        .with_total_len(input.len() as u64),
                                    &mut sink,
                                    None,
                                )
                                .map_err(|e| format!("{e:?}"))?;
                            pos += p.consumed;
                            if matches!(p.event, Event::Done(_)) {
                                break;
                            }
                        }
                        assert_eq!(sink.next, h);
                    }
                }
            }
        }
        Ok(())
    }
    #[test]
    fn direct_caller_buffers_are_strided_and_fancy_pixel_exact() -> Result<(), Error> {
        use zencodec::decode::{
            Decode, DecodeJob, DecoderConfig, Event, IncrementalDecode, Input, RowStrip,
        };
        struct Direct<'a> {
            expected: PixelView<'a>,
            buf: Vec<u8>,
            format: PixelFormat,
            pending: Option<RowStrip>,
            done: u32,
        }
        impl Direct<'_> {
            fn check(&mut self) {
                if let Some(p) = self.pending.take() {
                    let stride = p.width as usize * 3 + 17;
                    for r in 0..p.height {
                        assert_eq!(
                            &self.buf
                                [r as usize * stride..r as usize * stride + p.width as usize * 3],
                            self.expected.row(p.y + r)
                        );
                        assert!(
                            self.buf[r as usize * stride + p.width as usize * 3
                                ..(r as usize + 1) * stride]
                                .iter()
                                .all(|&v| v == 165)
                        );
                    }
                    self.done += p.height;
                }
            }
        }
        impl DecodeRowSink for Direct<'_> {
            fn begin_deferred_color(
                &mut self,
                _: u32,
                _: u32,
                delivery: DeferredColorDelivery,
                _: PixelFormat,
                _: &zencodec::ImageInfo,
            ) -> Result<bool, SinkError> {
                Ok(delivery == DeferredColorDelivery::Packed)
            }
            fn finish_deferred_color(
                &mut self,
                output: &OutputInfo,
                _: &zencodec::ImageInfo,
            ) -> Result<(), SinkError> {
                assert_eq!(&output.native_format, self.expected.format());
                self.finish()
            }

            fn prefers_direct_write(&self) -> bool {
                true
            }
            fn max_buffer_rows(&self) -> core::num::NonZeroU32 {
                core::num::NonZeroU32::new(3).unwrap()
            }
            fn provide_next_buffer(
                &mut self,
                p: RowStrip,
                f: &PixelFormat,
            ) -> Result<PixelViewMut<'_>, SinkError> {
                self.check();
                assert_eq!(p.y, self.done);
                self.format = f.clone();
                let stride = p.width as usize * 3 + 17;
                self.buf.resize(stride * p.height as usize, 165);
                self.buf.fill(165);
                self.pending = Some(p);
                Ok(PixelViewMut::new(
                    &mut self.buf,
                    p.width,
                    p.height,
                    stride,
                    &self.format,
                )?)
            }
            fn push_rows(&mut self, _: BatchMeta, _: PixelView<'_>) -> Result<(), SinkError> {
                panic!("direct sink must not receive intermediate RGB strips")
            }
            fn finish(&mut self) -> Result<(), SinkError> {
                self.check();
                assert_eq!(self.done, self.expected.height());
                Ok(())
            }
        }
        let (w, h) = (129u32, 97u32);
        let pixels = source(w, h);
        for sampling in [
            ChromaSubsampling::None,
            ChromaSubsampling::HalfHorizontal,
            ChromaSubsampling::Quarter,
        ] {
            let input = config(90.0, sampling, 1)
                .encode(PixelView::new(
                    &pixels,
                    w,
                    h,
                    w as usize * 3,
                    &zenpixels::formats::RGB8_SRGB,
                )?)?
                .into_vec();
            let mut dc = zenjpeg::JpegDecoderConfig::new();
            *dc.inner_mut() = dc.inner().clone().num_threads(1);
            let expected = dc
                .clone()
                .job()
                .with_orientation(zencodec::OrientationHint::Preserve)
                .decoder(std::borrow::Cow::Borrowed(&input), &[])?
                .decode()?;
            let mut d = dc
                .job()
                .with_orientation(zencodec::OrientationHint::Preserve)
                .into_incremental_decoder(&[])?;
            let mut sink = Direct {
                expected: expected.pixels(),
                buf: Vec::new(),
                format: PixelFormat::RGB8_SRGB,
                pending: None,
                done: 0,
            };
            let mut pos = 0;
            loop {
                let end = (pos + 127).min(input.len());
                let p = d
                    .step(
                        Input::new(pos as u64, &input[pos..end]).with_total_len(input.len() as u64),
                        &mut sink,
                        None,
                    )
                    .map_err(|e| format!("{e:?}"))?;
                pos += p.consumed;
                if matches!(p.event, Event::Done(_)) {
                    break;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod delta_tests;
