# Forward XYB block traversal (2026-11-28)

The RGB8, RGBA8 and BGRA8 kernels receive fixed-size input groups and
write directly to three eight-float output blocks. Slice checks move out of
the inner loop. The LUT, opsin matrix, cube-root precision, output scaling
and scalar remainder use the previous math.

Before was zenjpeg `42cebefb`. Both release builds used rustc 1.100.0, default
CPU target, AVX2 dispatch and one encoding thread on a Ryzen 9 5900XT. Input
was the retained 1024×1024 RGB8 decode of the previous Full baseline fixture.
The kernel uses preallocated planes. The end-to-end cell is Q85 XYB Full
baseline with `OptimizationPreset::ZenBaseline` and includes allocation and
entropy coding. Both cells alternate old/new/new/old with `perf stat`.
Throughput divides the processed pixels by process task-clock. Run-heavy
reported 0.02 GiB peak RSS in each invocation.

| Scope | Before MPx/s | After MPx/s | Throughput change | Retired instructions change |
|---|---:|---:|---:|---:|
| kernel | 376.48 | 446.55 | +18.6% | -16.4% |
| jpeg | 90.42 | 95.16 | +5.2% | -4.3% |

[Per-run counters and input identity](xyb_forward_2026-11-28.csv).

A separate profile of the default Q85 XYB Full baseline on a 1024² noise
fixture spent 82.64% of sampled cycles in trellis search and 0.88% in the
forward SIMD color kernel. The fast preset measurement above does not
characterize the default trellis preset.

The RGB conversion produced identical f32 plane bits against the previous
kernel for eight input lengths, including partial blocks. The four combinations
of Full/BQuarter and baseline/progressive produced byte-identical JPEG
files with the fast preset. ImageMagick read all four to completion.

To repeat the whole-encode cell, run the `profile_xyb` example with
`XYB_PROFILE_FAST=1`, set `XYB_PROFILE_RGB8` to the RGB8 fixture and pass
`xyb-full baseline 1024 120`. Wrap the binary with `perf stat -e task-clock,instructions`.
A fifth argument saves a JPEG when the iteration count is one.
