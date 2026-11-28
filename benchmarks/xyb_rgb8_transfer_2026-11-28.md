# Canonical XYB RGB8 transfer (2026-11-28)

The RGB8 decoder uses IMI's `u8_dsqrt_d4` transfer from revision
`e628b9d5e7960ddbbc8a34f7cb7c4e834af3ebf9`. An IEC sRGB linear toe joins a
binary32 fourth-degree polynomial in `sqrt(sqrt(linear))`. The kernel rounds
to nearest even and uses separate multiply and add operations in the RGB8
inverse matrix and transfer. Partial vectors follow the same arithmetic.
The f32 decode retains the rational transfer and its existing inverse matrix.

On a Ryzen 9 5900XT, the RGB8 change raised single-thread XYB decode throughput
20.5–25.5% over `084acabb`. The three YCbCr control modes varied by less than
0.6%. These are means of two zenbench runs per build in before/after/after/before
order, with 30 rounds per run, in-memory JPEGs, and fresh output per decode.
Both builds used rustc 1.100.0, the workspace lockfile, release settings and
the default compiler CPU target. Run-heavy reported 0.17 GiB peak RSS in all
four bench invocations. Input was the same 1024×1024 Q85 crop and seven JPEG
fixtures as in the [previous run](xyb_decode_2026-11-24.md).

| Decode mode | Before (MPx/s) | After (MPx/s) | Change |
|---|---:|---:|---:|
| xyb-bquarter-baseline | 69.31 | 86.39 | +24.7% |
| xyb-bquarter-progressive | 66.71 | 83.74 | +25.5% |
| xyb-full-baseline | 65.19 | 80.11 | +22.9% |
| xyb-full-progressive | 63.76 | 76.82 | +20.5% |
| ycbcr-420-baseline | 708.95 | 712.55 | +0.5% |
| ycbcr-444-baseline | 706.28 | 706.74 | +0.1% |
| ycbcr-420-progressive | 336.37 | 335.93 | -0.1% |

[Per-run timings and input SHA-256s](xyb_rgb8_transfer_2026-11-28.csv).

Keep vector operations in named inline helpers inside the target-feature
context. On this build, vector array adapters outlined math into baseline
functions and dropped the BQuarter baseline result to 24.0–24.2 MPx/s.
Removing the array adapters while keeping an outlined per-channel closure
gave 33.2 MPx/s on the first run. Disassembly of the final full-block loop
shows vector square roots and packing without calls to those helpers.

Each old/new BQuarter decode differs in 13,392 of 1,048,576 pixels
(13,426 of 3,145,728 channels). Each Full decode differs in 13,687 pixels
(13,710 channels). The maximum absolute change is one code per channel.
All seven f32 outputs and all three RGB8 YCbCr controls compare byte for byte.

The production kernel checks passed on AVX2, scalar, WASM SIMD128, and
AArch64 NEON under QEMU. Tests compare RGB8 SIMD output to scalar at every
tail length, check ties-to-even and all 256 sRGB8 round trips, and check
65,536 evenly spaced linear values against a binary64 IEC sRGB oracle with
a 0.009 code bound before rounding. The kernel comparison starts at IDCT
samples. End-to-end cross-ISA equality also depends on the decoder's IDCT.
Hardware NEON timings, AVX-512 timings and C++ jpegli parity were unmeasured.
