#![forbid(unsafe_code)]
use seq_http_stream::{Error, TranscodeSink, config, marker_structure, oracle, score};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpStream},
    time::Instant,
};
use zencodec::{
    decode::{Decode, DecodeJob, DecoderConfig, Event, IncrementalDecode, Input},
    encode::EncoderConfig,
};
use zenjpeg::JpegDecoderConfig;
use zenjpeg::decoder::ChromaUpsampling;
use zenjpeg::encoder::ChromaSubsampling;
use zenpixels::PixelView;

async fn headers<R: tokio::io::AsyncBufRead + Unpin>(r: &mut R) -> Result<Vec<String>, Error> {
    let mut lines = Vec::new();
    let mut n = 0;
    loop {
        let mut s = String::new();
        let got = r.read_line(&mut s).await?;
        n += got;
        if got == 0 || n > 16384 {
            return Err("invalid HTTP header".into());
        }
        if s == "\r\n" {
            break;
        }
        lines.push(s);
    }
    Ok(lines)
}
async fn read_chunk<R: tokio::io::AsyncBufRead + Unpin>(
    r: &mut R,
    b: &mut Vec<u8>,
    trailers: &mut Vec<String>,
) -> Result<bool, Error> {
    let mut line = String::new();
    if r.read_line(&mut line).await? == 0 {
        return Err("truncated chunk header".into());
    }
    if line.len() > 32 {
        return Err("oversized chunk header".into());
    }
    let n = usize::from_str_radix(line.trim(), 16)?;
    if n > 1024 * 1024 {
        return Err("oversized chunk".into());
    }
    if n == 0 {
        *trailers = headers(r).await?;
        b.clear();
        return Ok(false);
    }
    b.resize(n, 0);
    r.read_exact(b).await?;
    let mut crlf = [0; 2];
    r.read_exact(&mut crlf).await?;
    if crlf != *b"\r\n" {
        return Err("bad chunk terminator".into());
    }
    Ok(n > 0)
}
async fn write_chunk<W: tokio::io::AsyncWrite + Unpin>(w: &mut W, b: &[u8]) -> Result<(), Error> {
    if b.is_empty() {
        return Ok(());
    }
    let mut header = [0u8; 2 * core::mem::size_of::<usize>() + 2];
    let end = header.len();
    header[end - 2..].copy_from_slice(b"\r\n");
    let mut at = end - 2;
    let mut len = b.len();
    loop {
        at -= 1;
        header[at] = b"0123456789abcdef"[len & 15];
        len >>= 4;
        if len == 0 {
            break;
        }
    }
    w.write_all(&header[at..]).await?;
    w.write_all(b).await?;
    w.write_all(b"\r\n").await?;
    Ok(())
}
async fn drain<W: tokio::io::AsyncWrite + Unpin>(
    w: &mut W,
    s: &mut TranscodeSink,
) -> Result<(), Error> {
    let n = s.pending().len();
    write_chunk(w, s.pending()).await?;
    s.consume(n);
    Ok(())
}
fn param<'a>(path: &'a str, key: &str) -> Option<&'a str> {
    path.split_once('?')?
        .1
        .split('&')
        .filter_map(|s| s.split_once('='))
        .find(|(k, _)| *k == key)
        .map(|(_, v)| v)
}
fn sampling(v: &str) -> Result<ChromaSubsampling, Error> {
    Ok(match v {
        "444" => ChromaSubsampling::None,
        "422" => ChromaSubsampling::HalfHorizontal,
        "420" => ChromaSubsampling::Quarter,
        _ => return Err("invalid sampling".into()),
    })
}
async fn serve(stream: TcpStream) -> Result<(), Error> {
    stream.set_nodelay(true)?;
    let (r, mut w) = stream.into_split();
    let mut r = BufReader::new(r);
    let h = headers(&mut r).await?;
    let request = h.first().ok_or("missing request")?;
    let path = request.split_whitespace().nth(1).ok_or("missing path")?;
    if !request.starts_with("POST /transcode?")
        || !h
            .iter()
            .any(|s| s.eq_ignore_ascii_case("Transfer-Encoding: chunked\r\n"))
    {
        return Err("expected chunked POST /transcode".into());
    }
    let mode = param(path, "mode").unwrap_or("planar");
    if !matches!(mode, "rgb" | "planar" | "buffered") {
        return Err("invalid mode".into());
    }
    let q = param(path, "q").unwrap_or("82").parse::<f32>()?;
    let dri = param(path, "out_dri_rows").unwrap_or("1").parse::<u16>()?;
    let ss = sampling(param(path, "sampling").unwrap_or("420"))?;
    let ec = config(q, ss, dri);
    w.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").await?;
    let mut dc = JpegDecoderConfig::new();
    let native = dc
        .inner()
        .clone()
        .num_threads(1)
        .chroma_upsampling(if mode == "planar" {
            ChromaUpsampling::NearestNeighbor
        } else {
            ChromaUpsampling::Triangle
        });
    *dc.inner_mut() = native;
    let dec = dc
        .clone()
        .job()
        .with_orientation(zencodec::OrientationHint::Preserve)
        .into_incremental_decoder(&[])?;
    let mut dec = if mode == "planar" {
        dec.with_native_planar()?.with_stream_threads(
            zenjpeg::StreamThreadConfig::new(6)
                .with_single_thread_bytes_per_sec(
                    param(path, "single_bps").unwrap_or("inf").parse::<f64>()?,
                )
                .with_output_dri_rows(dri.max(1) as usize),
        )?
    } else {
        dec
    };
    let mut sink = TranscodeSink::new(ec.clone());
    let mut chunk = Vec::new();
    let mut whole = Vec::new();
    let mut offset = 0u64;
    let mut done = false;
    let mut decode_workers_max = 1usize;
    let mut trailers = Vec::new();
    loop {
        let arrival = Instant::now();
        let more = read_chunk(&mut r, &mut chunk, &mut trailers).await?;
        dec.observe_arrival(chunk.len(), arrival.elapsed());
        if mode == "buffered" {
            if whole.len() + chunk.len() > 64 * 1024 * 1024 {
                return Err("input exceeds harness bound".into());
            }
            whole.extend_from_slice(&chunk);
            if !more {
                break;
            }
            continue;
        }
        let mut pos = 0;
        loop {
            let input = Input::new(offset, &chunk[pos..]).with_total_len_opt(if more {
                None
            } else {
                Some(offset)
            });
            let p = dec
                .step(input, &mut sink, None)
                .map_err(|e| format!("incremental: {e:?}"))?;
            pos += p.consumed;
            offset += p.consumed as u64;
            if matches!(p.event, Event::Rows { .. }) {
                let t = dec.last_decode_workers().min(64);
                sink.worker_histogram[t] += 1;
                decode_workers_max = decode_workers_max.max(t);
            }
            drain(&mut w, &mut sink).await?;
            // Ready sockets need not yield. Bound codec work per poll so a
            // busy connection cannot postpone another connection's first strip.
            tokio::task::yield_now().await;
            if let Event::Done(output) = p.event {
                sink.complete(&output)?;
                drain(&mut w, &mut sink).await?;
                done = true;
                break;
            }
            if p.consumed == 0 && matches!(p.event, Event::Need) {
                break;
            }
        }
        if !more {
            break;
        }
    }
    if mode == "buffered" {
        let output = dc
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .decoder(std::borrow::Cow::Owned(whole), &[])?
            .decode()?;
        let output = ec.encode(output.pixels())?.into_vec();
        write_chunk(&mut w, &output).await?;
    } else if !done {
        return Err("incomplete incremental stream".into());
    }
    let total: usize = sink.worker_histogram.iter().sum();
    let min = sink
        .worker_histogram
        .iter()
        .position(|&n| n > 0)
        .unwrap_or(1);
    let max = sink
        .worker_histogram
        .iter()
        .rposition(|&n| n > 0)
        .unwrap_or(1);
    let mut cumulative = 0;
    let median = sink
        .worker_histogram
        .iter()
        .position(|&n| {
            cumulative += n;
            cumulative >= total.div_ceil(2)
        })
        .unwrap_or(1)
        .max(1);
    w.write_all(format!("0\r\nX-Workers: {min},{median},{max}\r\nX-Decode-Workers-Max: {decode_workers_max}\r\n\r\n").as_bytes()).await?;
    w.shutdown().await?;
    Ok(())
}
#[derive(Serialize)]
struct Record {
    decode_workers_max: usize,
    single_thread_bytes_per_sec: f64,
    width: u32,
    height: u32,
    sampling: String,
    input_dri: u16,
    mode: String,
    rate_mb_s: u32,
    concurrency: usize,
    elapsed_ms: f64,
    ttfb_ms: f64,
    entropy_ttfb_ms: f64,
    upload_ms: f64,
    upload_fraction_at_entropy: f64,
    mp_s: f64,
    in_mb_s: f64,
    out_mb_s: f64,
    threads_min: usize,
    threads_median: usize,
    threads_max: usize,
    oracle_zune: bool,
    oracle_jpeg_decoder: bool,
    ssim2: f64,
    input_sha256: String,
    output_sha256: String,
}
struct Response {
    decode_workers_max: usize,
    workers: [usize; 3],
    bytes: Vec<u8>,
    ttfb: f64,
    entropy: f64,
    elapsed: f64,
    upload: f64,
    upload_at_entropy: usize,
}
async fn client(
    addr: std::net::SocketAddr,
    input: Arc<Vec<u8>>,
    mode: &str,
    ss: &str,
    rate: u32,
    single_bps: f64,
) -> Result<Response, Error> {
    let s = TcpStream::connect(addr).await?;
    s.set_nodelay(true)?;
    let (r, mut w) = s.into_split();
    let start = Instant::now();
    let progress = Arc::new(AtomicUsize::new(0));
    let progress2 = progress.clone();
    let len = input.len();
    let path = format!(
        "POST /transcode?q=82&out_dri_rows=1&mode={mode}&sampling={ss}&single_bps={single_bps} HTTP/1.1\r\nHost: benchmark\r\nTransfer-Encoding: chunked\r\n\r\n"
    );
    let upload = tokio::spawn(async move {
        w.write_all(path.as_bytes()).await?;
        let chunk_bytes = if rate == 0 || rate >= 500 {
            262144
        } else {
            16384
        };
        for (i, chunk) in input.chunks(chunk_bytes).enumerate() {
            if rate > 0 {
                let deadline = start
                    + std::time::Duration::from_secs_f64(
                        (i * chunk_bytes) as f64 / (rate as f64 * 1_000_000.0),
                    );
                tokio::time::sleep_until(deadline).await;
            }
            write_chunk(&mut w, chunk).await?;
            progress2.fetch_add(chunk.len(), Ordering::Relaxed);
        }
        w.write_all(b"0\r\n\r\n").await?;
        Ok::<f64, Error>(start.elapsed().as_secs_f64() * 1000.0)
    });
    let mut r = BufReader::new(r);
    headers(&mut r).await?;
    let mut chunk = Vec::new();
    let mut trailers = Vec::new();
    let mut bytes = Vec::new();
    let mut ttfb = 0.0;
    let mut entropy = 0.0;
    let mut upload_at_entropy = len;
    while read_chunk(&mut r, &mut chunk, &mut trailers).await? {
        if bytes.is_empty() {
            ttfb = start.elapsed().as_secs_f64() * 1000.0;
        } else if entropy == 0.0 {
            entropy = start.elapsed().as_secs_f64() * 1000.0;
            upload_at_entropy = progress.load(Ordering::Relaxed);
        }
        bytes.extend_from_slice(&chunk);
    }
    let elapsed = start.elapsed().as_secs_f64() * 1000.0;
    let upload = upload.await??;
    if entropy == 0.0 {
        entropy = ttfb;
        upload_at_entropy = len;
    }
    let mut workers = [1usize; 3];
    if let Some(line) = trailers.iter().find(|s| s.starts_with("X-Workers: ")) {
        let values: Vec<usize> = line
            .trim()
            .trim_start_matches("X-Workers: ")
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        if values.len() != 3 {
            return Err("invalid worker trailer".into());
        }
        workers.copy_from_slice(&values);
    }
    let decode_workers_max = trailers
        .iter()
        .find_map(|l| l.trim().strip_prefix("X-Decode-Workers-Max: "))
        .map(str::parse)
        .transpose()?
        .unwrap_or(1);
    Ok(Response {
        decode_workers_max,
        workers,
        bytes,
        ttfb,
        entropy,
        elapsed,
        upload,
        upload_at_entropy,
    })
}
fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
#[tokio::main(flavor = "multi_thread", worker_threads = 6)]
async fn main() -> Result<(), Error> {
    let args: Vec<_> = std::env::args().collect();
    if args.get(1).is_some_and(|s| s == "serve") {
        let port = args.get(2).map_or(Ok(3007), |s| s.parse::<u16>())?;
        if !(3000..4000).contains(&port) {
            return Err("port must be 3000..3999".into());
        }
        let listener = TcpListener::bind((std::net::Ipv4Addr::UNSPECIFIED, port)).await?;
        loop {
            let (s, _) = listener.accept().await?;
            tokio::spawn(async move {
                if let Err(e) = serve(s).await {
                    eprintln!("server: {e}");
                }
            });
        }
    }
    if args.len() < 6 {
        return Err("usage: seq-http-stream <raw RGB file> <width> <height> <artifact dir> <jsonl path> [smoke]".into());
    }
    let (w, h) = (args[2].parse::<u32>()?, args[3].parse::<u32>()?);
    let pixels = std::fs::read(&args[1])?;
    if pixels.len() != w as usize * h as usize * 3 {
        return Err("RGB file dimensions disagree".into());
    }
    let artifacts = PathBuf::from(&args[4]);
    std::fs::create_dir_all(&artifacts)?;
    let mut report = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args[5])?;
    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).await?;
    let addr = listener.local_addr()?;
    let server = tokio::spawn(async move {
        loop {
            let (s, _) = listener.accept().await?;
            tokio::spawn(async move {
                if let Err(e) = serve(s).await {
                    eprintln!("server: {e}");
                }
            });
        }
        #[allow(unreachable_code)]
        Ok::<(), Error>(())
    });
    let smoke = args.get(6).is_some_and(|s| s == "smoke");
    let cell = args.get(6).is_some_and(|s| s == "cell");
    if cell && args.len() != 12 {
        return Err("cell requires sampling dri mode rate concurrency".into());
    }
    let mut scores = std::collections::HashMap::new();
    for ss in ["420", "444"] {
        for dri in [0, 1, 4] {
            if cell && (args[7] != ss || args[8].parse::<u16>()? != dri) {
                continue;
            }
            let input = Arc::new(
                config(90.0, sampling(ss)?, dri)
                    .encode(PixelView::new(
                        &pixels,
                        w,
                        h,
                        w as usize * 3,
                        &zenpixels::formats::RGB8_SRGB,
                    )?)?
                    .into_vec(),
            );
            let input_hash = sha(&input);
            std::fs::write(artifacts.join(format!("{input_hash}.jpg")), &*input)?;
            let reference = oracle(&input, w, h)?;
            let (actual_dri, _) = marker_structure(&input, w, h)?;
            if actual_dri != dri as usize {
                return Err("input restart cadence does not match matrix label".into());
            }
            for mode in ["buffered", "rgb", "planar"] {
                if cell && args[9] != mode {
                    continue;
                }
                // Resident single-worker calibration in the same input-byte domain.
                let mut dc = JpegDecoderConfig::new();
                *dc.inner_mut() =
                    dc.inner()
                        .clone()
                        .num_threads(1)
                        .chroma_upsampling(if mode == "planar" {
                            ChromaUpsampling::NearestNeighbor
                        } else {
                            ChromaUpsampling::Triangle
                        });
                let d = dc
                    .job()
                    .with_orientation(zencodec::OrientationHint::Preserve)
                    .into_incremental_decoder(&[])?;
                let mut d = if mode == "planar" {
                    d.with_native_planar()?
                } else {
                    d
                };
                let mut cal_sink = TranscodeSink::new(config(82.0, sampling(ss)?, 1));
                let mut pos = 0usize;
                let mut cal_out = Vec::with_capacity(input.len());
                let cal_start = Instant::now();
                loop {
                    let p = d
                        .step(
                            Input::new(pos as u64, &input[pos..])
                                .with_total_len(input.len() as u64),
                            &mut cal_sink,
                            None,
                        )
                        .map_err(|e| format!("calibration: {e:?}"))?;
                    pos += p.consumed;
                    cal_out.extend_from_slice(cal_sink.pending());
                    let n = cal_sink.pending().len();
                    cal_sink.consume(n);
                    if let Event::Done(output) = p.event {
                        cal_sink.complete(&output)?;
                        cal_out.extend_from_slice(cal_sink.pending());
                        break;
                    }
                }
                let single_bps = input.len() as f64 / cal_start.elapsed().as_secs_f64();
                let cal_pixels = oracle(&cal_out, w, h)?;
                let cal_hash = sha(&cal_out);
                scores.insert(cal_hash.clone(), score(&reference, &cal_pixels, w, h)?);
                std::fs::write(artifacts.join(format!("{cal_hash}.jpg")), &cal_out)?;
                for rate in if smoke {
                    vec![10]
                } else {
                    vec![10, 100, 500, 0]
                } {
                    for concurrency in if smoke { vec![1] } else { vec![1, 4, 16] } {
                        if cell
                            && (args[10].parse::<u32>()? != rate
                                || args[11].parse::<usize>()? != concurrency)
                        {
                            continue;
                        }
                        let batch_start = Instant::now();
                        let mut jobs = tokio::task::JoinSet::new();
                        for _ in 0..concurrency {
                            let input = input.clone();
                            jobs.spawn(async move {
                                client(addr, input, mode, ss, rate, single_bps).await
                            });
                        }
                        let mut results = Vec::new();
                        while let Some(r) = jobs.join_next().await {
                            results.push(r??);
                        }
                        let wall = batch_start.elapsed().as_secs_f64();
                        let in_mb = input.len() as f64 * concurrency as f64 / 1e6 / wall;
                        let out_mb = results.iter().map(|r| r.bytes.len()).sum::<usize>() as f64
                            / 1e6
                            / wall;
                        let mp = w as f64 * h as f64 * concurrency as f64 / 1e6 / wall;
                        for r in results {
                            let decoded = oracle(&r.bytes, w, h)?;
                            if marker_structure(&r.bytes, w, h)?.0 != 1 {
                                return Err("output DRI is not one MCU row".into());
                            }
                            let output_hash = sha(&r.bytes);
                            let ssim2 = if let Some(s) = scores.get(&output_hash) {
                                *s
                            } else {
                                let s = score(&reference, &decoded, w, h)?;
                                scores.insert(output_hash.clone(), s);
                                s
                            };
                            std::fs::write(artifacts.join(format!("{output_hash}.jpg")), &r.bytes)?;
                            // This assertion measures entropy payload, not just HTTP/JPEG headers.
                            if rate == 10 && w >= 3840 && mode != "buffered" {
                                assert!(
                                    r.upload_at_entropy * 2 < input.len(),
                                    "entropy must precede bottom-half upload: mode={mode}, fraction={}",
                                    r.upload_at_entropy as f64 / input.len() as f64
                                );
                            }
                            let record = Record {
                                decode_workers_max: r.decode_workers_max,
                                single_thread_bytes_per_sec: single_bps,
                                width: w,
                                height: h,
                                sampling: ss.into(),
                                input_dri: dri,
                                mode: mode.into(),
                                rate_mb_s: rate,
                                concurrency,
                                elapsed_ms: r.elapsed,
                                ttfb_ms: r.ttfb,
                                entropy_ttfb_ms: r.entropy,
                                upload_ms: r.upload,
                                upload_fraction_at_entropy: r.upload_at_entropy as f64
                                    / input.len() as f64,
                                mp_s: mp,
                                in_mb_s: in_mb,
                                out_mb_s: out_mb,
                                threads_min: r.workers[0],
                                threads_median: r.workers[1],
                                threads_max: r.workers[2],
                                oracle_zune: true,
                                oracle_jpeg_decoder: true,
                                ssim2,
                                input_sha256: input_hash.clone(),
                                output_sha256: output_hash,
                            };
                            use std::io::Write;
                            writeln!(report, "{}", serde_json::to_string(&record)?)?;
                            report.flush()?;
                        }
                    }
                }
            }
        }
    }
    server.abort();
    let _ = server.await;
    Ok(())
}
