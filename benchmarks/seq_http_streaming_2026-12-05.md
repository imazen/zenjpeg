# Sequential JPEG full-duplex HTTP streaming — 2026-12-05

Audit delta `4d38d79e` subsequently hardened native plane admission, restart
geometry/numbering and retained-memory accounting, and pinned zenpixels git
`31d2025e`. Its focused regression/oracle tests pass; the 432-cell matrix was
not rerun. All throughput, latency and RSS numbers below remain measurements
of the original retained binaries, not new performance claims for that delta.

All 432 cells and 3,024 streams passed. Native streaming peaked at
**261.76 MP/s** for 4K 4:2:0, input DRI=4 rows, unthrottled, 16 connections
(34.72 input MB/s, 23.26 output MB/s; run-heavy peak RSS 1.23 GiB).
The matching RGB cell reached 243.24 MP/s. No-input-DRI native entropy decode
correctly stayed at one worker while output entropy reached six workers.

Native batching has a throughput/latency tradeoff and is **not universally
faster**. For 4K 4:4:4, input DRI=1 and one unthrottled connection, native
reached 22.60 MP/s versus RGB's 27.07 MP/s. RGB often delivered its first
payload sooner. Keep the RGB path and caller worker limit available; these
single-photo measurements do not establish a universal production policy.

All **36** 4K streaming cells at 10 MB/s (252 streams) emitted entropy before
half the upload. Their first-entropy upload fractions ranged from **4.92% to
34.25%**, with observed entropy latency **5.78–40.99 ms**. Buffered baselines
waited for the complete upload. A first attempt failed at 55.11% in a
16-connection case because ready sockets did not reliably yield between CPU
batches. Explicit per-batch Tokio yielding fixed that gate; the original 50%
assertion remains. The failed attempt is preserved separately and excluded
from every table here.

## Method and scope

Measured on **i270, Intel Core Ultra 7 270K Plus, 24 logical CPUs**, Rust
1.99.1 / LLVM 23.1.1, x86_64-unknown-linux-gnu release builds. No
`target-cpu=native`. Tokio uses six workers; run-heavy caps Rayon/Cargo jobs to
six and memory to 12 GiB, with idle CPU/I/O priority. Cells run in isolated
processes without concurrent builds or profiling.

The input is an existing photograph of purple irises, droplets, stems and
foliage: source ID 11510 from the photo-rdo study, **one photograph**, not a
claim of CID22/CLIC membership or corpus-wide performance. The 3024×4032 RGB8
source is rotated 90° counterclockwise, center-cropped to 3840×2160, and resized
with Pillow Lanczos to 1920×1080. The exact original/prepared hashes and crop
rectangle are recorded in `source-provenance.json` and `matrix-manifest.json`.
Input JPEGs use quality 90; output uses quality 82, fixed sequential Huffman,
AQ enabled, default trellis behavior retained, matching sampling and **exact
one-MCU-row output DRI**. The encoder never uses an external encoder oracle.

The complete matrix has 2 sizes × 2 sampling modes × 3 input DRI modes ×
3 pipelines × 4 ingress targets × 3 connection counts = **432 cells** and
**3,024 response streams**. Rates are decimal payload MB/s, paced by the client
on real chunked HTTP/1.1 TCP connections: 10, 100, 500 and unthrottled loopback.
Request chunks are 16 KiB at 10/100 MB/s and 256 KiB at 500/unthrottled. Rate
labels are targets; achieved input/output MB/s are recorded separately.

Throughput is concurrent batch wall time, including connections and client
response collection, excluding source generation, calibration and independent
oracles. TTFB is the first JPEG payload, entropy TTFB is the first payload after
the initial header, and latency ends with response trailers. Per-cell times
are medians across its connections. T min/median/max describes adaptive decode
and entropy-encode batches; the median is the median of each stream's median.
Buffered/RGB T=1 means no adaptive native-worker dispatch, not one OS thread.
The resident single-worker calibration is measured in compressed input bytes/s
on the same incremental pipeline and feeds the ingress/backlog controller.

Every response passes **zune-jpeg 0.5.15 and jpeg-decoder 0.3.2**, dimension and
sequential SOF/SOS/DRI/RST/EOI checks, and **fast-ssim2 0.8.2** scalar fidelity.
The SSIM2 reference is zune's independent decode of the *input JPEG*, not the
original pre-JPEG photograph. All 36 size/sampling/DRI/mode groups produce
identical output bytes across rates and concurrency; there are eight unique
response JPEGs. Identical hashes share scalar scores. All 23 retained unique
JPEGs, including earlier witnesses and inputs, also pass installed
**libjpeg-turbo djpeg 2.1.5** without warnings. No metric maps are generated.

Run-heavy peak RSS is **whole-cell process memory**, including the original
RGB source, source encoding, calibration, retained responses and full-frame
independent decoders: 0.31–0.32 GiB at 1080p and 1.23–1.24 GiB at 4K. It is
not the streaming codec's memory consumption. Separate core-only heap profiles
are described below; no memory result is extrapolated between dimensions.

## Unthrottled throughput

| Size | Sampling | Input DRI rows | Connections | Buffered MP/s | RGB MP/s | Native MP/s | Native T max / decode max |
|---|---|---:|---:|---:|---:|---:|---|
| 1920×1080 | 420 | 0 | 1 | 34.78 | 23.38 | 25.51 | 6 / 1 |
| 1920×1080 | 420 | 0 | 4 | 110.01 | 90.24 | 95.07 | 6 / 1 |
| 1920×1080 | 420 | 0 | 16 | 174.63 | 168.39 | 168.66 | 6 / 1 |
| 1920×1080 | 420 | 1 | 1 | 24.61 | 23.09 | 24.09 | 6 / 6 |
| 1920×1080 | 420 | 1 | 4 | 96.03 | 92.69 | 96.96 | 6 / 6 |
| 1920×1080 | 420 | 1 | 16 | 165.80 | 169.76 | 179.43 | 6 / 6 |
| 1920×1080 | 420 | 4 | 1 | 26.03 | 33.40 | 24.79 | 6 / 6 |
| 1920×1080 | 420 | 4 | 4 | 96.06 | 93.42 | 95.40 | 6 / 6 |
| 1920×1080 | 420 | 4 | 16 | 167.02 | 166.30 | 180.38 | 6 / 6 |
| 1920×1080 | 444 | 0 | 1 | 19.18 | 17.96 | 17.38 | 6 / 1 |
| 1920×1080 | 444 | 0 | 4 | 74.07 | 68.45 | 71.37 | 6 / 1 |
| 1920×1080 | 444 | 0 | 16 | 121.10 | 128.69 | 125.43 | 6 / 1 |
| 1920×1080 | 444 | 1 | 1 | 20.26 | 17.94 | 17.04 | 6 / 6 |
| 1920×1080 | 444 | 1 | 4 | 74.60 | 69.48 | 67.59 | 6 / 6 |
| 1920×1080 | 444 | 1 | 16 | 119.92 | 128.28 | 119.53 | 6 / 6 |
| 1920×1080 | 444 | 4 | 1 | 24.49 | 17.87 | 17.15 | 6 / 6 |
| 1920×1080 | 444 | 4 | 4 | 78.87 | 70.17 | 70.80 | 6 / 6 |
| 1920×1080 | 444 | 4 | 16 | 123.42 | 129.33 | 125.30 | 6 / 6 |
| 3840×2160 | 420 | 0 | 1 | 39.47 | 37.38 | 34.47 | 6 / 1 |
| 3840×2160 | 420 | 0 | 4 | 155.05 | 141.66 | 156.54 | 6 / 1 |
| 3840×2160 | 420 | 0 | 16 | 232.23 | 236.23 | 248.87 | 6 / 1 |
| 3840×2160 | 420 | 1 | 1 | 39.88 | 35.40 | 41.66 | 6 / 6 |
| 3840×2160 | 420 | 1 | 4 | 164.09 | 134.42 | 139.63 | 6 / 6 |
| 3840×2160 | 420 | 1 | 16 | 237.57 | 235.44 | 256.65 | 6 / 6 |
| 3840×2160 | 420 | 4 | 1 | 40.29 | 34.96 | 36.23 | 6 / 6 |
| 3840×2160 | 420 | 4 | 4 | 155.86 | 138.05 | 139.20 | 6 / 6 |
| 3840×2160 | 420 | 4 | 16 | 235.59 | 243.24 | 261.76 | 6 / 6 |
| 3840×2160 | 444 | 0 | 1 | 27.96 | 29.36 | 24.71 | 6 / 1 |
| 3840×2160 | 444 | 0 | 4 | 111.83 | 100.50 | 107.53 | 6 / 1 |
| 3840×2160 | 444 | 0 | 16 | 158.36 | 166.19 | 169.86 | 6 / 1 |
| 3840×2160 | 444 | 1 | 1 | 27.62 | 27.07 | 22.60 | 6 / 6 |
| 3840×2160 | 444 | 1 | 4 | 109.77 | 101.45 | 105.72 | 6 / 6 |
| 3840×2160 | 444 | 1 | 16 | 159.31 | 166.88 | 164.46 | 6 / 6 |
| 3840×2160 | 444 | 4 | 1 | 27.96 | 27.25 | 25.33 | 6 / 6 |
| 3840×2160 | 444 | 4 | 4 | 109.81 | 106.93 | 103.94 | 6 / 6 |
| 3840×2160 | 444 | 4 | 16 | 159.00 | 166.67 | 166.85 | 6 / 6 |

## Scalar fidelity

Scores are identical across input restart modes, rates and concurrency for
these exact bytes. Buffered and streaming RGB produce identical JPEG output.
Native planes preserve chroma codes without the RGB round trip.

| Size | Sampling | Buffered / RGB SSIM2 | Native SSIM2 |
|---|---|---:|---:|
| 1920×1080 | 420 | 83.549 | 84.014 |
| 1920×1080 | 444 | 86.138 | 86.329 |
| 3840×2160 | 420 | 83.049 | 83.194 |
| 3840×2160 | 444 | 85.980 | 86.061 |

## 4K early entropy at 10 MB/s

| Sampling | Input DRI rows | Mode | Connections | JPEG TTFB ms | Entropy ms | Latency ms | Worst upload at entropy |
|---|---:|---|---:|---:|---:|---:|---:|
| 420 | 0 | rgb | 1 | 9.15 | 11.59 | 279.34 | 10.43% |
| 420 | 0 | rgb | 4 | 7.35 | 10.29 | 242.37 | 8.94% |
| 420 | 0 | rgb | 16 | 9.61 | 14.91 | 561.54 | 19.36% |
| 420 | 0 | planar | 1 | 9.14 | 12.93 | 253.20 | 11.92% |
| 420 | 0 | planar | 4 | 8.60 | 12.32 | 237.84 | 11.92% |
| 420 | 0 | planar | 16 | 9.65 | 14.47 | 545.83 | 25.32% |
| 420 | 1 | rgb | 1 | 3.51 | 6.25 | 276.12 | 5.96% |
| 420 | 1 | rgb | 4 | 7.64 | 10.88 | 236.68 | 10.42% |
| 420 | 1 | rgb | 16 | 7.39 | 13.38 | 553.11 | 20.85% |
| 420 | 1 | planar | 1 | 11.59 | 16.17 | 271.67 | 14.89% |
| 420 | 1 | planar | 4 | 6.26 | 10.24 | 234.10 | 8.93% |
| 420 | 1 | planar | 16 | 16.04 | 25.30 | 556.68 | 34.25% |
| 420 | 4 | rgb | 1 | 4.73 | 6.76 | 224.02 | 5.96% |
| 420 | 4 | rgb | 4 | 7.94 | 11.49 | 232.87 | 10.43% |
| 420 | 4 | rgb | 16 | 9.73 | 14.85 | 553.42 | 19.36% |
| 420 | 4 | planar | 1 | 7.81 | 11.26 | 264.08 | 10.43% |
| 420 | 4 | planar | 4 | 9.59 | 13.39 | 221.02 | 13.40% |
| 420 | 4 | planar | 16 | 10.59 | 15.23 | 540.67 | 23.83% |
| 444 | 0 | rgb | 1 | 4.95 | 8.34 | 345.26 | 6.15% |
| 444 | 0 | rgb | 4 | 7.13 | 11.11 | 324.72 | 8.62% |
| 444 | 0 | rgb | 16 | 8.17 | 12.95 | 800.27 | 13.54% |
| 444 | 0 | planar | 1 | 10.42 | 15.74 | 389.88 | 12.31% |
| 444 | 0 | planar | 4 | 5.84 | 10.14 | 325.19 | 8.62% |
| 444 | 0 | planar | 16 | 9.46 | 16.80 | 805.28 | 20.92% |
| 444 | 1 | rgb | 1 | 5.65 | 9.46 | 348.16 | 7.38% |
| 444 | 1 | rgb | 4 | 6.91 | 10.91 | 323.25 | 8.61% |
| 444 | 1 | rgb | 16 | 7.71 | 13.01 | 796.86 | 12.30% |
| 444 | 1 | planar | 1 | 9.26 | 15.52 | 374.88 | 12.30% |
| 444 | 1 | planar | 4 | 3.08 | 9.03 | 332.45 | 7.38% |
| 444 | 1 | planar | 16 | 7.43 | 23.94 | 788.33 | 29.53% |
| 444 | 4 | rgb | 1 | 3.82 | 5.78 | 313.48 | 4.92% |
| 444 | 4 | rgb | 4 | 6.48 | 10.05 | 318.00 | 7.38% |
| 444 | 4 | rgb | 16 | 7.58 | 12.28 | 795.73 | 13.54% |
| 444 | 4 | planar | 1 | 3.52 | 8.68 | 343.39 | 7.38% |
| 444 | 4 | planar | 4 | 7.57 | 13.01 | 333.63 | 9.85% |
| 444 | 4 | planar | 16 | 9.56 | 15.74 | 785.86 | 19.69% |

## Allocation profile

The resident `codec-profile` driver retains compressed input and discards
borrowed compressed output; it excludes HTTP framing, source JPEG encoding,
quality scoring and full-frame decode oracles. Two 1920×1080 4:4:4/DRI-4
transcodes were profiled per process. Heaptrack measured **2.35 MB peak heap
at T=1** (469 allocation calls) and **9.36 MB at T=6** (837 allocation calls).
Run-heavy measured 0.09 GiB peak RSS for each complete profiler job. These are
measurements at 1080p only.

Allocation traces show startup and capacity growth, shared Rayon/TLS state and
bounded working storage. The native pixel path has no fresh per-row RGB or
chroma Vec and no frame-sized RGB/coefficient raster. Scanner marker scratch,
IDCT worker strips and entropy bitwriters are reused. This is **not** a claim
of zero allocations for a whole request: startup, growth and transport framing
still allocate. Native decode packs/clamps IDCT i16 codes into a reusable u8
batch and the encoder widens them into its existing f32 DCT/AQ strips. The
borrowed decoder→encoder seam adds no pixel copy or RGB conversion/resampling.

Symbol inspection confirms native packing, direct planar processing and
parallel restart entropy paths in the release executable. `perf stat` was
attempted but denied by `perf_event_paranoid=4`; no cycle/instruction/cache-miss
numbers are claimed. Heaptrack traces, allocation stacks/histograms, native
symbols and the perf denial log are retained with the study.

## Reproduction and full data

The [standalone tool](../tools/seq-http-stream/README.md) documents native
admission, worker calibration, commands, tests and storage bounds. The full
432-cell table, CSV/JSON, per-stream records, independent decoder evidence,
per-cell RSS logs, source provenance and preserved binaries are listed in the
[artifact pointer](seq_http_streaming_2026-12-05.pointer.md). The complete table
also appears in the requested handoff report. Generated bulk data and images
are outside the repository.

The matrix executable SHA256 is
`1e4bdd913e6b51e0c7f997e6c07c115624b87d927be2d829cc3586729cf0beb3`,
built from zenjpeg `156c12254de1e69e383e72f11b521925aa762bf0`, zencodec
`e98c3d691e7f7380797f98ee63877800168cca94` and zenpixels
`31d2025eff30f6ab0197eff1ecd6e754cb07f4af`. After the matrix, cold native-descriptor
admission guards and nonparallel cfg fixes were added; strip decode/encode,
scanner and transport bodies are unchanged. The qualified executable's
18-case 4K HTTP smoke run reproduced the matrix output hashes and passed the
unchanged early-entropy gate (worst 8.93% uploaded). See
`final-smoke-manifest.json` for that separate binary identity. Validation reuses
the measured unchanged hot path rather than replacing the matrix with smoke
measurements.

These are local integration commits with sibling path patches for zenpixels
0.6. No release/publication or cross-target performance qualification is claimed.
