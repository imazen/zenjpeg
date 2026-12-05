# Incremental Native Planar & Adaptive HTTP Streaming

Enable `features = ["zencodec", "parallel"]` for multi-worker decode waves and
parallel restart encoding. Select `OrientationHint::Preserve` and pass `&[]`
for the source's unconverted format. Default auto-orientation can buffer a
rotated JPEG; preserving stored orientation keeps the bounded native route.
Native admission requires sequential, interleaved, 8-bit YCbCr or Gray, without
crop, color correction, Knusperli or gain-map rendering. Progressive, multi-scan
color and incompatible color/depth requests return `UnsupportedFeature`.
Gray's single component is supported. `DRI == 0`, unaligned DRI, and input
restart intervals above eight MCU rows still emit native `PlanarView` strips
with T=1 serial entropy decoding; they do not require an RGB fallback.

A complete decoder setup (the same example used in both READMEs):

```rust
use zenjpeg::{JpegDecoderConfig, JpegIncrementalDecoder};
use zencodec::decode::{DecodeJob, DecoderConfig};
use zencodec::OrientationHint;

fn native_decoder() -> Result<JpegIncrementalDecoder, Box<dyn std::error::Error>> {
    Ok(JpegDecoderConfig::new().job()
        .with_orientation(OrientationHint::Preserve)
        .into_incremental_decoder(&[])?
        .with_native_planar()?
        .with_stream_threads(6, 20_000_000.0, 1)?)
}
```

`with_stream_threads(max_threads, single_thread_bytes_per_sec, output_dri_rows)`
is set before accepting bytes:

- `max_threads`: 1 through 64, a ceiling, not a promise to dispatch that many.
- `single_thread_bytes_per_sec`: measured single-worker **compressed input JPEG
  bytes/sec**, excluding HTTP framing. An initial calibration might be around
  `15_000_000.0..50_000_000.0`; measure your machine, JPEGs and decode settings.
  These are unit/scale examples, not promised throughput. Do not substitute
  decoded RGB MiB/s or pass `0.0`: invalid/nonpositive values disable rate-driven
  scaling conservatively, while ready backlog can still select more workers.
- `output_dri_rows`: 1 through 8 MCU rows, matching the downstream encoder's
  `restart_mcu_rows_exact` cadence and desired batch height. Input restart
  cadence remains independent. Observe only newly arrived transport bytes and
  the elapsed arrival interval, excluding codec CPU time.

Fixed-Huffman sequential output enables parallel entropy encoding. Keep source
sampling, configure `restart_mcu_rows_exact(output_dri_rows)`, and submit complete
MCU strips with `JpegRowEncoder::push_planar_batch(views, worker_limit)`. DCT/AQ
stays ordered. `with_stream_threads` configures the decoder's batch policy; it
does not configure or dispatch the separate encoder. No input DRI can still
feed parallel output segments after enough pixels arrive.

## Complete byte-fed caller

The function below consumes already-framed HTTP body payload chunks plus caller
arrival intervals and writes a forward-only JPEG response. HTTP framing and
async socket I/O remain in the caller. Replace the synchronous `write_all`
with awaited writes in an async driver, preserving the pending-byte borrow and
consuming only a successfully written prefix. On any codec or I/O error, abort
the partial response. The iterator must end when the HTTP body ends; an empty
chunk by itself is not EOF.

`begin` stores the packed logical declaration. The first native strip exposes
actual sampling, so this sink starts its encoder lazily, then forwards that same
strip. `EncoderSink` starts at `begin` instead: use it when sampling is already
known and the encoder has been configured to match.

```rust
use std::{error::Error, io::{self, Write}, time::Duration};
use zencodec::decode::{
    BatchMeta, DecodeJob, DecodeRowSink, DecoderConfig, Event, IncrementalDecode,
    Input, RowStrip, SinkError,
};
use zencodec::encode::{EncodeDeclaration, EncodeJob, EncoderConfig as _, RowEncoder};
use zencodec::OrientationHint;
use zenjpeg::{JpegDecoderConfig, JpegEncoderConfig, JpegRowEncoder};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, HuffmanStrategy};
use zenpixels::{PixelFormat, PixelViewMut, PlaneRole, Strip};

#[derive(Default)]
struct NativeSink {
    declaration: Option<EncodeDeclaration>,
    encoder: Option<JpegRowEncoder>,
}
impl DecodeRowSink for NativeSink {
    fn begin(&mut self, w: u32, h: u32, f: PixelFormat) -> Result<(), SinkError> {
        if self.declaration.is_some() {
            return Err("duplicate begin".into());
        }
        self.declaration = Some(EncodeDeclaration::new(w, h, f));
        Ok(())
    }
    fn provide_next_buffer(&mut self, _: RowStrip, _: &PixelFormat)
        -> Result<PixelViewMut<'_>, SinkError>
    {
        Err("this sink requires borrowed native strips".into())
    }
    fn push_strip(&mut self, _: BatchMeta, strip: Strip<'_>) -> Result<(), SinkError> {
        let planes = strip.into_planar_view()?;
        let (hf, vf) = planes.plane_by_role(PlaneRole::Cb)
            .map_or((1, 1), |p| {
                let (h, v) = p.format().subsampling();
                (h.get(), v.get())
            });
        if self.encoder.is_none() {
            let native = if planes.planes().len() == 1 {
                EncoderConfig::grayscale(82.0)
            } else {
                let sampling = match (hf, vf) {
                    (1, 1) => ChromaSubsampling::None,
                    (2, 1) => ChromaSubsampling::HalfHorizontal,
                    (1, 2) => ChromaSubsampling::HalfVertical,
                    (2, 2) => ChromaSubsampling::Quarter,
                    _ => return Err("unsupported native sampling".into()),
                };
                EncoderConfig::ycbcr(82.0, sampling)
            };
            let mut config = JpegEncoderConfig::new();
            *config.inner_mut() = native.progressive(false)
                .huffman(HuffmanStrategy::Fixed).restart_mcu_rows_exact(1);
            let declaration = self.declaration.as_ref().ok_or("strip before begin")?;
            self.encoder = Some(config.job().row_encoder(declaration)?);
        }
        let strip_height = 8 * u32::from(vf);
        let views = (0..planes.height()).step_by(strip_height as usize)
            .map(|y| planes.sub_rows(y, strip_height.min(planes.height() - y)))
            .collect::<Result<Vec<_>, _>>()?;
        self.encoder.as_mut().ok_or("missing encoder")?
            .push_planar_batch(&views, 6)?;
        Ok(())
    }
}
impl NativeSink {
    fn drain(&mut self, writer: &mut impl Write) -> io::Result<()> {
        if let Some(encoder) = &mut self.encoder {
            let pending = encoder.pending_output();
            let n = pending.len();
            writer.write_all(pending)?;
            encoder.consume_output(n);
        }
        Ok(())
    }
}

fn transcode_http_body<'a>(
    chunks: impl IntoIterator<Item = (&'a [u8], Duration)>,
    writer: &mut impl Write,
) -> Result<(), Box<dyn Error>> {
    let mut decoder = JpegDecoderConfig::new().job()
        .with_orientation(OrientationHint::Preserve)
        .into_incremental_decoder(&[])?
        .with_native_planar()?
        .with_stream_threads(6, 20_000_000.0, 1)?;
    let mut sink = NativeSink::default();
    let mut offset = 0_u64;
    let mut done = false;
    for (chunk, arrival_interval) in chunks {
        if done { return Err("body payload after JPEG completion".into()); }
        decoder.observe_arrival(chunk.len(), arrival_interval);
        let mut used = 0;
        loop {
            let p = decoder.step(Input::new(offset, &chunk[used..]), &mut sink, None)?;
            used += p.consumed;
            offset += p.consumed as u64;
            sink.drain(writer)?;
            match p.event {
                Event::Done(_) => { done = true; break; }
                Event::Need if used == chunk.len() => break,
                Event::Need if p.consumed == 0 => return Err("input made no progress".into()),
                _ => {} // rows/metadata can require a zero-byte resume
            }
        }
        if used != chunk.len() { return Err("unconsumed body payload".into()); }
    }
    // Unknown Content-Length becomes known only when the HTTP body ends.
    while !done {
        let eof = Input::new(offset, &[]).with_total_len(offset);
        let p = decoder.step(eof, &mut sink, None)?;
        sink.drain(writer)?;
        match p.event {
            Event::Done(_) => done = true,
            Event::Need => return Err("JPEG incomplete at body EOF".into()),
            _ => {}
        }
    }
    let encoder = sink.encoder.take().ok_or("no native strips received")?;
    let tail = encoder.finish()?; // refuses finish patches on a forward destination
    writer.write_all(tail.data())?;
    Ok(())
}
# let pixels = vec![128_u8; 17 * 33 * 3];
# let input = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
#     .progressive(false).huffman(HuffmanStrategy::Fixed).restart_mcu_rows_exact(1)
#     .encode_bytes(&pixels, 17, 33, zenjpeg::encoder::PixelLayout::Rgb8Srgb)?;
# jpeg_decoder::Decoder::new(input.as_slice()).decode()?;
# let mut response = Vec::new();
# transcode_http_body(input.chunks(97).map(|b| (b, Duration::from_millis(1))), &mut response)?;
# let mut oracle = jpeg_decoder::Decoder::new(response.as_slice());
# oracle.decode()?;
# let info = oracle.info().ok_or("oracle has no dimensions")?;
# assert_eq!((info.width, info.height), (17, 33));
# Ok::<(), Box<dyn Error>>(())
```

For HTTP Content-Length known upfront, attach the same total length to every
`Input` with `with_total_len(total)`. Otherwise retain unconsumed bytes at their
absolute offsets and attach the final total at body EOF, including to the last
nonempty fragment when needed. `IncrementalDecode` has no `eof()` method.
Neither `Input::empty()` at offset zero nor an empty unknown-length input at the
current offset signals EOF. Drain each row event's output before scheduling the
next codec batch; yielding between batches lets other connections progress.
