# JPEG speed and memory in 0.9.1

The [measurements](zenjpeg-0.9.1.csv) cover four photographs. Each timing is
the total for processing the four images in sequence. One thread means one
image on one thread. Eight means up to eight Rayon workers on **one image**.
The C APIs ran on one thread throughout.

## Progressive decode

On progressive JPEGs made by libjpeg-turbo, zenjpeg took **29.2% less time**
than libjpeg-turbo to produce full RGB8 buffers on one thread. The paired
95% interval was 28.5–30.0% less time. The five-process means were 33.88 ms
for zenjpeg, 47.89 ms for libjpeg-turbo, 47.80 ms for mozjpeg and 69.20 ms
for jpegli. Each decoder read the same 1,235,874 bytes.

## Encoding

With `EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter).auto_optimize(false)`,
progressive encoding took **18.1% less time** than libjpeg-turbo and **20.1%
less** than jpegli on one thread. The paired 95% intervals were 17.6–18.5%
and 19.4–20.7% less time, respectively. These are five-process means.

| Q85, 4:2:0 | Time | Output bytes |
|---|---:|---:|
| zenjpeg without trellis | 64.46 ms | 919,336 |
| libjpeg-turbo | 78.67 ms | 1,235,874 |
| jpegli | 80.64 ms | 908,954 |

The quality scales and progressive scan scripts differ. We did not match
perceptual quality or output size. In a separate exploratory comparison
with trellis enabled, zenjpeg took 261.55 ms on one thread and 101.78 ms
with eight workers. mozjpeg took 421.45 ms on one thread. Their outputs
totaled 961,880 and 978,778 bytes respectively.

## Restart markers and memory

Setting `.progressive(false).restart_mcu_rows_exact(4)` on the single-thread
zenjpeg encoder produced 995,256 bytes, up from 994,968 with interval zero.
The restart interval was four MCU rows, or 64 pixel rows at 4:2:0.
In the exploratory run, full-buffer zenjpeg decode took the following times.

| Baseline files | One thread | Eight workers |
|---|---:|---:|
| Without markers | 14.45 ms | 14.45 ms |
| With markers | 14.53 ms | 4.98 ms |

On the same files with markers, single-thread libjpeg-turbo took 15.11 ms.
Dividing by 4.98 ms gives 3.03× throughput with eight zenjpeg workers.
We also tested sequential files encoded by libjpeg-turbo with the same
restart spacing. The corresponding times were 16.75 ms and 5.58 ms (3.00×).

The eight-worker result applies to full-buffer decode. Reading 16 rows at a
time with default upsampling used roughly one core even with eight workers.
On the first baseline image without markers, one-thread peak RSS fell from
14,376 to 5,388 KiB with a reusable 16-row buffer. For progressive JPEG the
corresponding figures were 24,100 and 20,708 KiB. libjpeg-turbo used less
memory in both modes. See the CSV for all codecs.

We compared all zenjpeg RGB bytes across thread counts and full versus
scanline output. They matched on both encoders’ progressive and restart
files and on zenjpeg baseline files without markers. Adding markers to
zenjpeg baseline also preserved every decoded RGB byte. Different codecs
can round differently.

## Measurement protocol

- Linux x86-64, Ryzen 9 7900X, rustc 1.99.1, GCC 15.2.0. Release builds
  with runtime SIMD dispatch and no native CPU tuning. zenjpeg `6bc90324`
  used default features plus `parallel`. libjpeg-turbo 3.2.1 and mozjpeg
  4.1.1 both used NASM SIMD. IJG libjpeg 10 used its static library.
  Google jpegli `c7d342c25d35` used its libjpeg-compatible shared library.
- First four PNGs in filename order from the CLIC 2025 training split.
  Read each as packed RGB8 with ImageMagick at depth 8, without resizing.
  Total size was 11,458,560 pixels.

| Filename | Dimensions |
|---|---:|
| `097cb426910ba8ce2525dd8bb7fb1777.png` | 1507 × 2048 |
| `0c49a5cce349020bbba2f97ae41e90ba.png` | 2048 × 1358 |
| `100a02c269c5948392f283b2aa3bb4da.png` | 2048 × 1365 |
| `100f17892cf7bb12beb12479641fcc4c.png` | 1365 × 2048 |

- zenbench 0.1.12 interleaved resident codec processes. Each timed batch
  included one pipe request and acknowledgment, codec setup, fresh output
  allocation and teardown. File I/O, process startup and verification ran
  outside timing. Peak RSS is the median of three separate fresh processes
  per setting, measured with GNU time on the first image only. It includes
  the executable, input, temporary buffers and output.
- For zenjpeg use `encode_from_bytes`, `Rgb8Srgb`, `push_packed` and `finish`.
  Only eight-worker encodes set `ParallelEncoding::Auto`. For decode set
  `num_threads` and the Rayon pool size to the same limit. Use `decode`
  for full RGB8 or `scanline_reader` and `read_rows_rgb8` for strips.
- For C use `jpeg_mem_src`, default upsampling and `jpeg_read_scanlines`
  with up to 16 row pointers into the full or reusable buffer. Encode via
  `jpeg_mem_dest`, `jpeg_set_quality(85, TRUE)`, 2×2 luma sampling and
  `jpeg_write_scanlines`. Request optimized Huffman coding except for
  `fixed`. Set `restart_in_rows = 4` for restart files. For progressive
  files use `jpeg_simple_progression` and no markers. mozjpeg retained
  its default optimizations and was timed only for progressive encode.

## Reading the CSV

- `tprog` and `fastprog` are zenbench confirmation runs with five fresh
  processes and ten rounds each. The confidence intervals use paired
  process log ratios. Both runs classified jpegli as slower than the
  libjpeg-turbo reference, which sets the comparison exit code to 1.
- All other series are exploratory medians. `matrix` and `cross` use
  20 rounds of full decode with zenjpeg and libjpeg-turbo inputs respectively.
  `scan` uses 12 rounds of strip decode. Separate 12-round encoder groups
  cover optimized Huffman and fixed tables (`opt`), restart and progressive
  (`encode`), trellis versus mozjpeg (`trellis`) and trellis off (`quick`).
  Only compare timings within a series and mode, pairing the no-trellis
  rows with the corresponding C rows. The same RSS observation appears
  wherever an identical configuration recurs.
- Additional confirmation attempts for the zenjpeg-generated decode set
  and parallel restart comparisons flagged background activity. Those
  attempts are excluded. Treat the eight-worker timings as observations
  on this machine.
