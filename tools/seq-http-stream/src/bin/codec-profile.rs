//! Resident compressed input and strip-discarding output for external profilers.
#![forbid(unsafe_code)]
use seq_http_stream::{Error, TranscodeSink, config};
use zencodec::decode::{DecodeJob, DecoderConfig, Event, IncrementalDecode, Input};
use zenjpeg::{JpegDecoderConfig, decoder::ChromaUpsampling, encoder::ChromaSubsampling};

fn main() -> Result<(), Error> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 5 {
        return Err("codec-profile INPUT.jpg 420|444 WORKERS REPEATS".into());
    }
    let input = std::fs::read(&args[1])?;
    let sampling = match args[2].as_str() {
        "420" => ChromaSubsampling::Quarter,
        "444" => ChromaSubsampling::None,
        _ => return Err("sampling must be 420 or 444".into()),
    };
    let workers = args[3].parse::<usize>()?;
    let repeats = args[4].parse::<usize>()?;
    let mut bytes = 0usize;
    for _ in 0..repeats {
        let mut dc = JpegDecoderConfig::new();
        *dc.inner_mut() = dc
            .inner()
            .clone()
            .num_threads(1)
            .chroma_upsampling(ChromaUpsampling::NearestNeighbor);
        let mut decoder = dc
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[])?
            .with_native_planar()?
            .with_stream_threads(
                zenjpeg::StreamThreadConfig::new(workers).with_single_thread_bytes_per_sec(100.0),
            )?;
        decoder.observe_arrival(input.len(), std::time::Duration::from_millis(1));
        let mut sink = TranscodeSink::new(config(82.0, sampling, 1));
        sink.max_workers = workers;
        let mut pos = 0;
        loop {
            let end = (pos + 262144).min(input.len());
            let p = decoder
                .step(
                    Input::new(pos as u64, &input[pos..end]).with_total_len(input.len() as u64),
                    &mut sink,
                    None,
                )
                .map_err(|e| format!("{e:?}"))?;
            pos += p.consumed;
            bytes += std::hint::black_box(sink.pending()).len();
            let n = sink.pending().len();
            sink.consume(n);
            if let Event::Done(output) = p.event {
                sink.complete(&output)?;
                bytes += sink.pending().len();
                break;
            }
        }
    }
    println!(
        "completed {repeats} native strip transcodes; discarded {bytes} compressed output bytes"
    );
    Ok(())
}
