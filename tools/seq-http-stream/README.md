# Sequential JPEG over full-duplex HTTP

This excluded Tokio tool compares whole-frame buffered, packed RGB delivery,
and native Y/Cb/Cr strips. The server accepts chunked HTTP/1.1 POST requests and
writes chunked JPEG responses while the upload continues. Pending encoded bytes
are borrowed across socket writes. Each codec batch yields to Tokio so ready
connections get their first strips promptly under concurrent uploads.

Build with `cargo build --release --manifest-path tools/seq-http-stream/Cargo.toml
--bins` through the workspace's resource wrapper. `seq-http-stream serve 3007`
binds `0.0.0.0:3007`; ports must be in 3000–3999. The endpoint is
`POST /transcode?q=82&out_dri_rows=1&mode=planar&sampling=420&single_bps=20000000`.
`single_bps` is measured resident single-worker compressed-input bytes/sec. Its
default disables rate-driven scaling, leaving backlog-driven scaling available.
The sample server bounds header/chunk/input sizes and supports this endpoint's
chunked framing, without implementing a general HTTP server.

## Native admission and storage

Choose `with_native_planar()` before accepting bytes. Native strips require
interleaved sequential 8-bit YCbCr/Gray, preserved orientation, no crop, and no
gain-map rendering. Encoding requires identity orientation, full range, BT.601
matrix, full U8 packing on every plane, matching color and sampling, and
complete MCU strips. Cropped native encode views must have subsampling-aligned
absolute origins and JPEG-centered chroma siting; unspecified siting uses the
centered default. Both single and batch pushes validate before processing.
Native lending
and packed reads are distinct modes: packed reads after native selection fail.
The current native input is u8; IDCT i16 samples are clamped/packed once into a
reusable native batch, then widened into existing f32 DCT/AQ working storage.
The native sink explicitly opts into deferred color. It writes ICC, EXIF and
XMP from the validated primary header, lends native code planes, and verifies
final source interpretation and retained metadata before decoder Done and waits for Done before
writing the final EOI. Incomplete header ICC and unsupported ancillary records
are refused. A late conflict stops the incomplete response. The packed measure
uses the ordinary authoritative descriptor and waits for EOF; it does not
measure an early packed transcode.

The seam itself copies no pixels and performs no RGB conversion or resampling.
RGB pipelines keep `PixelView` delivery or strided caller-buffer reconstruction.
Triangle chroma upsampling retains a bounded one-MCU lookahead, including the
last deferred row, and matches one-shot pixels exactly.

`with_stream_threads(max, single_bps, output_dri_rows)` bounds workers to 1–64
and output batch geometry to 1–8 MCU rows per restart segment. Native parallel
input decode admits aligned input DRI of at most eight MCU rows, and requires
complete arrived segments. No-DRI and other inputs use serial entropy decode;
arrived strips can still feed parallel output entropy segments. Fixed
sequential output uses `restart_mcu_rows_exact`, which refuses u16 overflow.
The normal restart setting retains its existing overhead heuristic.

`AdaptiveStreamThreads` uses a quarter-weight ingress EWMA. Slow ingress with
fewer than two queued segments stays at one worker; higher rates or backlog
scale within arrived work and the caller's maximum. Decode and encode workers
are measured separately. DCT/AQ processing remains ordered and continuous;
independent fixed-Huffman restart entropy segments use reusable worker writers
and are concatenated in order. The one-worker path avoids Rayon dispatch.
Pixel storage is bounded by worker count, restart rows and width, rather than
frame height. There is no frame-sized RGB allocation in native streaming.
The retained-memory model includes the native batch, wave pixels, request-owned
worker IDCT strips, geometry/Huffman tables and marker vector capacities during
later scan/metadata growth. Geometry and memory checks precede marker/table
allocation. Restart numbers derive from global segment positions and follow
the configured recovery policy across wave/serial transitions.

## Reproduction and interpretation

`seq-http-stream RAW_RGB WIDTH HEIGHT ARTIFACT_DIR JSONL cell 420 1 planar 10 16`
runs one isolated cell. Omit `cell …` for the built-in matrix or use `smoke` for
one connection at 10 MB/s. `bench_matrix.py ROOT BINARY RESOURCE_WRAPPER` runs
432 cells with per-cell RSS and resumable identity checks. It requires
`ROOT/photo-1920x1080.rgb` and `ROOT/photo-3840x2160.rgb`.

Every response is independently decoded by zune-jpeg and jpeg-decoder, checked
for dimensions, sequential marker structure, exact DRI cadence, RST numbering
and EOI, and scored by fast-ssim2. Identical SHA256 output bytes share their
scalar score. Encoded inputs and outputs are retained by hash. The 4K streaming
10 MB/s cells assert that the first entropy payload precedes bottom-half upload.
Headers alone do not satisfy that assertion.

Set `SEQ_HTTP_DJPEG` to an explicit executable when running library tests to
also verify each oracle call with libjpeg-turbo. An invalid path or decoder
warning fails the test. `verify_artifacts.py ROOT /usr/bin/djpeg` verifies every
retained unique JPEG, including its SHA256 name; `summarize.py ROOT` requires
the complete 432-cell matrix and emits scalar CSV, JSON and a full Markdown table.

Rate labels use decimal MB/s. Upload chunks are 16 KiB at 10/100 MB/s and 256 KiB
at 500 MB/s/unthrottled, exposing arrived backlog at faster rates. Throughput
uses concurrent batch wall time; latency and TTFB are per connection. RSS
includes source generation, calibration and both independent decoders; it is
not codec-only memory. The buffered baseline uses full-frame decode and encode.
The single-worker policy calibration uses the incremental path for each mode.

`codec-profile INPUT.jpg 420 WORKERS REPEATS` lends native strips and discards
encoded bytes for external perf/heaptrack profiling. It retains compressed
input, without calibration, quality scoring or full-frame decode oracles.

See [the measured study](../../benchmarks/seq_http_streaming_2026-12-05.md).
