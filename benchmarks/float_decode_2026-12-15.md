# Float JPEG decoding, 2026-12-15

Use ordinary `LinearF32` for resizing and compositing, or `SrgbF32` for fractional encoded samples. Keep `Srgb8` for fast YCbCr display. The largest measured quality gain came from the ordinary float YCbCr path. Precise changes the reconstruction model and costs extra work. It rarely improved the scores here.

## Quality at 8-bit source precision

Means over six CID22 validation images (512 px, IDs 1025469, 1544947, 2253934, 3156482, 5055743, 844297), each encoded at Q60, 85 and 95 in each layout. Sequential, no restart markers, default encoder settings otherwise. Gray uses rounded BT.601 luma replicated into RGB. No optional ICC correction. Scores use SSIMULACRA2 (fast-ssim2 0.10.1, higher is better) against the source at the same size. Compare within each row. Layouts differ in bitrate and content.

Scores in each cell follow **byte / ordinary float / Precise** order. At full size, round and clamp encoded output to sRGB8 for scoring. At half size, average 2×2 samples in linear light and convert to sRGB8 once at the end, applying the same filter to the reference. The byte path linearizes after rounding. The other two request linear output directly.

| Input | Full size | Half size |
|---|---|---|
| Gray | 86.842 / 86.854 / 86.426 | 93.668 / 93.742 / 93.447 |
| RGB | 85.918 / 85.911 / 85.371 | 93.266 / 93.318 / 92.907 |
| YCbCr 4:4:4 | 82.511 / 83.855 / 83.246 | 90.213 / 91.442 / 90.914 |
| YCbCr 4:2:2 | 80.976 / 82.117 / 81.725 | 89.092 / 90.162 / 89.891 |
| YCbCr 4:4:0 | 80.808 / 82.029 / 81.632 | 89.108 / 90.207 / 89.911 |
| YCbCr 4:2:0 | 80.298 / 81.308 / 80.830 | 89.159 / 90.076 / 89.674 |
| XYB Full | 82.064 / 82.063 / 82.063 | 90.813 / 90.899 / 90.899 |
| XYB BQuarter | 79.426 / 79.423 / 79.423 | 88.956 / 89.028 / 89.028 |

On the 108 non-XYB inputs, Precise beat ordinary float in 4 full-size and 7 half-size comparisons. Mean full-size differences at Q60 / 85 / 95 were −0.823 / −0.437 / −0.163. Both paths use a float IDCT. Only Precise applies Laplacian dequantization bias, starting on the fourth MCU row of full-resolution components. XYB bypasses bias. These are paired decoder comparisons on a small sample. They include differences in upsampling and color math.

The default byte reader's linear row methods yielded half-size scores of 90.669 / 89.482 / 89.507 / 89.457 for 4:4:4 / 4:2:2 / 4:4:0 / 4:2:0. Explicit linear output improved all four.

## Speed

Tested with parallel, zencodec, extended-jpeg and moxcms enabled. Exploratory zenbench 0.1.12 release medians, 20 rounds on a Ryzen 9 7900X, one decoder worker, input in memory, allocations included. Shared host with variable load. Small differences are inconclusive. Color rows deliver RGBA and collected output delivers RGB. Gray uses one channel throughout. Pull reads 16 rows per call. Push consumes callbacks without copying. Fixtures use image 1025469 at Q85, 512×512, no restart markers. Times in ms, sequential unless marked P for progressive.

| Input | Collected byte / encoded / linear | Precise encoded / linear |
|---|---|---|
| Gray | 0.19 / 0.32 / 0.36 | 0.81 / 0.84 |
| Gray P | 0.89 / 0.49 / 0.53 | 0.97 / 1.00 |
| RGB | 0.63 / 1.18 / 1.30 | 2.65 / 2.76 |
| RGB P | 1.38 / 1.66 / 1.77 | 3.11 / 3.23 |
| 4:4:4 | 0.39 / 0.93 / 1.04 | 1.81 / 1.90 |
| 4:4:4 P | 0.76 / 1.13 / 1.24 | 2.00 / 2.11 |
| 4:2:2 | 0.38 / 1.00 / 1.11 | 1.53 / 1.63 |
| 4:4:0 | 0.37 / 1.03 / 1.15 | 1.56 / 1.67 |
| 4:2:0 | 0.35 / 0.99 / 1.10 | 1.46 / 1.56 |
| 4:2:0 P | 0.58 / 1.12 / 1.25 | 1.60 / 1.71 |
| XYB Full | 14.06 / 1.34 / 1.45 | 1.33 / 1.44 |
| XYB BQuarter | 14.09 / 1.36 / 1.47 | 1.36 / 1.47 |
| XYB BQuarter P | 14.23 / 1.53 / 1.63 | 1.53 / 1.64 |

| Input | Linear pull via byte reader / ordinary / Precise | Ordinary linear push |
|---|---|---|
| Gray | 0.35 / 1.33 / 1.80 | 1.33 |
| Gray P | 0.95 / 1.50 / 1.97 | 1.49 |
| RGB | 2.08 / 2.93 / 4.35 | 2.93 |
| RGB P | 2.81 / 3.47 / 4.81 | 3.43 |
| 4:4:4 | 2.92 / 2.50 / 3.32 | 2.49 |
| 4:4:4 P | 3.36 / 2.75 / 3.52 | 2.71 |
| 4:2:2 | 3.00 / 2.43 / 2.90 | 2.40 |
| 4:4:0 | 2.88 / 2.98 / 3.53 | 2.93 |
| 4:2:0 | 2.86 / 2.99 / 3.49 | 2.96 |
| 4:2:0 P | 3.17 / 3.12 / 3.61 | 3.15 |
| XYB Full | 15.20 / 15.20 / 15.20 | 15.21 |
| XYB BQuarter | 15.30 / 15.32 / 15.27 | 15.25 |
| XYB BQuarter P | 15.34 / 15.35 / 15.39 | 15.34 |

| Input | YCbCr planes collected / pull (ms) | Encoded gray pull (ms) |
|---|---|---|
| Gray | — | 0.29 |
| Gray P | — | 0.93 |
| RGB | 2.96 / 0.97 | — |
| RGB P | 3.44 / 1.71 | — |
| 4:4:4 | 1.87 / 0.55 | — |
| 4:4:4 P | 2.07 / 0.99 | — |
| 4:2:2 | 1.52 / 0.63 | — |
| 4:4:0 | 1.56 / 0.50 | — |
| 4:2:0 | 1.43 / 0.48 | — |
| 4:2:0 P | 1.58 / 0.81 | — |

Before optimizing unrotated tile copies, an earlier run of the same linear pull workload took 2.81 ms gray, 4.18 ms RGB, 3.76 ms 4:4:4 and 4.26 ms 4:2:0. This comparison isolates a change within the float row implementation. It does not measure a regression against a prior release. The older byte reader remains much faster for gray when rounded samples suffice.

## Precision and consistency

- For supported 8-bit gray, RGB and YCbCr layouts above with deblocking off, explicit linear pull and callback output matched collected float bits in both modes on sequential and progressive fixtures. The regression suite also covers padding, crops, orientations, full and flat chroma. Repacking identical DCT blocks as 1×1 versus 1×2 MCUs previously changed 6,565 of 13,677 ordinary samples on a 97×47 fixture. Ordinary output now matches. Precise still depends on MCU grouping.
- Linear gray callbacks now honor the selected transfer. Encoded `read_rows_gray_f32` still uses integer reconstruction on 8-bit DCT. Maximum absolute differences from collected encoded float were 0.002272 sequential and 0.023560 progressive. `read_rows_rgba_f32` delivers linear samples. Selecting the byte reader first can lose fractional values.
- For planar YCbCr, compare collected (Y + 128) / 255, Cb / 255 and Cr / 255 with normalized rows. 4:4:4 matched. Subsampled chroma differed by up to 0.001961 (about half a code). RGB-derived planes also showed small rounding differences. Use these methods to access components. They do not promise floating-point RGB reconstruction.
- XYB collected float avoids the byte conversion. Rows still go through 8-bit RGB. On sequential BQuarter, 785,263 of 786,432 linear samples differed, maximum 0.004419. Fixing this would address both speed and precision.
- For 8-bit CMYK / YCCK, collected RGB float declined the request. Row output used the byte approximation even with Precise selected. Pull / push medians in ms were 4.92 / 4.92 (600×397 CMYK), 29.15 / 28.48 (1174×734 CMYK) and 6.37 / 6.39 (500×333 YCCK). No print-color accuracy claim.

## Native depths

For 12-bit DCT and 2–16-bit predictive input, ordinary float preserves native output codes through normalization, with an optional sRGB transfer to linear. Precise is unsupported. For gray and RGB output, `tests/native_precision.rs` compares against libjpeg-turbo 3.2.1 samples, including exact linear float bits from collected and callback decoding. The six independent reference tests passed. For deep CMYK the RGB comparison checks internal agreement only. Preserve native components when the ink values matter. Unknown component layouts and the subsampled lossless T.83 O1/O2 fixtures did not yield RGB float.

On 227×149 12-bit YCbCr (testorig12), medians in ms were 0.50 / 0.40 / 0.58 for byte / encoded / linear and 0.61 / 0.60 for linear pull / push. The following 9×9 fixtures measure setup latency in **µs**. They cannot predict photographic throughput or perceptual quality.

| Input | Byte / encoded / linear | Linear pull / push |
|---|---|---|
| Gray 12 DCT | 5.10 / 5.07 / 5.21 | 4.46 / 4.60 |
| Gray 12 progressive | 12.33 / 12.33 / 12.51 | 11.61 / 11.73 |
| YCbCr 12 DCT | 6.81 / 6.64 / 7.03 | 6.47 / 6.58 |
| YCbCr 12 arithmetic | 14.47 / 14.22 / 14.62 | 14.11 / 14.26 |
| CMYK 12 DCT | 8.81 / 8.67 / 9.04 | 8.58 / 8.68 |
| Gray 2 predictive | 2.66 / 2.63 / 2.77 | 2.72 / 2.85 |
| RGB 12 predictive | 3.86 / 3.69 / 4.12 | 4.35 / 4.36 |
| CMYK 16 predictive | 4.50 / 4.32 / 4.59 | 4.81 / 4.84 |
| Gray 8 predictive | 2.73 / 2.70 / 2.87 | 2.83 / 2.95 |

See [decoder paths](../zenjpeg/docs/DECODER_PATHS.md) for buffering and the precise scope of the row equivalence tests. This evaluation excludes ICC conversions, HDR gain-map reconstruction, parallel scaling and encoder throughput.

## Converting the same pixels with zenpixels-convert

A separate check on the same Q85 fixtures isolated the transfer from JPEG reconstruction. It passed the collected encoded float samples to `RowPlan` (zenpixels-convert 0.6.2) with sRGB source, linear sRGB destination, `ConvertPolicy::lossless()`, no ICC transform. Each native linear result matched the clamped `linear-srgb` 0.7.1 function exactly. Each converted result matched its extended function exactly, both with default accelerators and with `WEB_SDR`. The comparison covered 24 files, 40 combinations including bias, with sequential, progressive, XYB and native-depth cases.

| Input | Samples outside 0–1 | Largest absolute linear difference |
|---|---|---|
| Gray | 11 / 262,144 | 0.00153 |
| RGB | 741 / 786,432 | 0.05233 |
| YCbCr 4:2:0 | 992 / 786,432 | 0.16740 |
| YCbCr 4:4:4 | 1,060 / 786,432 | 0.24485 |
| XYB BQuarter | 0 / 786,432 | 0.00000060 |
| YCbCr 12-bit (testorig12) | 0 / 101,469 | 0.00000054 |

Within 0–1 the native and extended functions differed by at most 0.00000060 on the unbiased samples. With 4:4:4, an encoded 1.1008043 yielded 1.0 native and 1.2448455 extended. Selecting `GamutPolicy::Clip` reduced the maximum difference on that file to 0.00000060. For a separate gray8-to-linear test all 256 codes matched the native byte lookup table exactly.

For 4:2:0, `PixelFormat::Gray` returns JPEG luma. Converting the decoded RGB8 to gray8 with `ConvertPolicy::permissive()` used encoded BT.709 weights and changed 121,507 / 262,144 pixels by up to 10 codes relative to luma. Selecting encoded BT.601 weights reduced the differences to 1,147 pixels by up to 5 codes. Recovering luma after RGB quantization is a different operation from reading it directly.
