# zenyuv

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenjpeg/zenyuv-ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/zenjpeg/actions/workflows/zenyuv-ci.yml)
[![crates.io](https://img.shields.io/crates/v/zenyuv?style=flat-square)](https://crates.io/crates/zenyuv)
[![docs.rs](https://img.shields.io/docsrs/zenyuv/latest?style=flat-square)](https://docs.rs/zenyuv/latest/zenyuv/)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/zenjpeg/blob/main/zenyuv/Cargo.toml)
<!-- crates.io:skip-end -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zenyuv-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zenyuv-light.svg">
  <img alt="Imazen-Supported zenyuv spec plate" src="https://www.imazen.io/badges/zenyuv.svg">
</picture>

Fast YUV and YCbCr color matrix conversion for BT.601, BT.709, and BT.2020, including 4:4:4, 4:2:0, and Sharp YUV encoding in Pure safe-Rust.

`#![forbid(unsafe_code)]`, `no_std + alloc`, with runtime SIMD dispatch on x86-64, aarch64, and WASM SIMD128. Dual-licensed MIT/Apache-2.0.

## Usage

```rust
use imgref::{ImgRef, ImgRefMut};
use zenyuv::{Matrix, Range, YuvContext};

let mut ctx = YuvContext::new(Range::Full, Matrix::Bt601);

// Encode: RGB -> YCbCr 4:2:0
let (w, h) = (640, 480);
let (cw, ch) = (w / 2, h / 2);
let rgb = vec![128u8; w * h * 3]; // packed R,G,B (width = w * 3 bytes)
let mut y = vec![0u8; w * h];
let mut cb = vec![0u8; cw * ch];
let mut cr = vec![0u8; cw * ch];
ctx.encode_420_u8(
    ImgRef::new(&rgb, w * 3, h),
    ImgRefMut::new(&mut y, w, h),
    ImgRefMut::new(&mut cb, cw, ch),
    ImgRefMut::new(&mut cr, cw, ch),
)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`YuvContext` is reusable across frames. Internal buffers are lazy-allocated on first use -- plain u8 box-average encode allocates nothing.

## Byte input layout: packed **R, G, B** (3 bytes per pixel, strided `imgref` views)

The `ImgRef<'_, u8>` passed to each `YuvContext` encode method is interpreted as **R first, then G, then B** -- byte `i*3+0` is red, `i*3+1` is green, `i*3+2` is blue. There is no BGR variant: passing BGR data produces a swapped-but-silent result (Cb/Cr inverted), not an error. If your source is BGR(A), swizzle to RGB before calling. Both the AVX2 fast path and the scalar/NEON/WASM paths use the identical R,G,B order, so the channel mapping is the same on every CPU.

Every encode method takes strided `imgref::ImgRef` / `imgref::ImgRefMut` planes (use `ImgRef::new_stride` for padded buffers). Row padding is neither read nor written, and the last row does not need trailing stride padding.

## API

`YuvContext` provides the strided encode methods listed below. Every method returns `Result<(), whereat::At<YuvError>>`: it refuses undersized planes, mismatched dimensions, overflowing sizes, and images exceeding the pixel limit (`DEFAULT_MAX_PIXELS`, 120 MP; configurable via `YuvContext::with_max_pixels`), writing nothing on refusal and allocating scratch fallibly.

### Encode methods (RGB -> YCbCr)

| Method | Subsampling | Output type | Notes |
|--------|-------------|-------------|-------|
| `encode_444_u8` | 4:4:4 | `u8` | Full-resolution Cb/Cr |
| `encode_420_u8` | 4:2:0 | `u8` | Box-average chroma |
| `encode_420_f32` | 4:2:0 | `f32` | u8 values widened to `f32` (0.0..=255.0); for zenjpeg's DCT pipeline |
| `encode_420_y_only_u8` | 4:2:0 | `u8` | Y plane only; caller supplies chroma elsewhere |
| `encode_sharp_420_u8` | 4:2:0 | `u8` | Sharp YUV (see below); takes `&SharpYuvConfig` |
| `encode_sharp_420_f32` | 4:2:0 | `f32` | Sharp YUV from `u8` RGB, `f32` output; takes `&SharpYuvConfig` |
| `encode_sharp_420_f32_from_f32` | 4:2:0 | `f32` | Sharp YUV from gamma-encoded `[f32; 3]` RGB, `f32` output; takes `&SharpYuvConfig` |

There is currently **no 4:2:2 encode** and **no 4:4:4 `f32` encode** -- only the rows above exist. (4:2:2 and 4:0:0 exist on the decode side; see "Decode".)

The `sharp` module additionally exposes the underlying Sharp YUV free functions for callers that manage their own `SharpYuvWorkspace` or pre-seed chroma: `sharp::rgb_to_yuv420_sharp`, `sharp::rgb_to_yuv420_sharp_f32`, `sharp::refine_chroma_420_u8`, and `sharp::refine_y_420_u8`. These take the same packed-RGB input and use a panic-on-undersized-buffer contract.

### Strided float input

`YuvContext::encode_sharp_420_f32_from_f32` (fallible, reusing the context's
workspace) and `sharp::rgb_f32_to_yuv420_sharp` (panicking, caller-owned
`SharpYuvWorkspace`) accept an `imgref::ImgRef<[f32; 3]>` of
**gamma-encoded R, G, B in 0.0..=255.0**, plus three `ImgRefMut<f32>` output
planes. Apply the output transfer function
(e.g. sRGB) to linear RGB before calling. Samples must be finite and in range.
This preserves fractional RGB and Y values; the `encode_sharp_420_f32` method
above accepts byte input and describes its output type.

Every plane has its own stride in pixels. Output dimensions must match the
full-resolution Y and half-resolution Cb/Cr sizes below. The function allocates
nothing and shares the existing chroma-refinement kernel. For streaming, pass
even-height strips starting at even image rows; the final strip may be odd.

### Buffer sizes & return contract

For an image of `width × height`, with `cw = ceil(width/2)` and `ch = ceil(height/2)`:

| Plane | 4:4:4 size | 4:2:0 size |
|-------|------------|------------|
| `rgb` (input) | `width * height * 3` | `width * height * 3` |
| `y` | `width * height` | `width * height` |
| `cb` | `width * height` | `cw * ch` |
| `cr` | `width * height` | `cw * ch` |

- `YuvContext` methods take strided `ImgRef`/`ImgRefMut` planes and return `Result<(), At<YuvError>>`, validating plane dimensions and strides up front and writing nothing on refusal. Over-sized buffers with larger strides are fine (row padding is neither read nor written).
- **Odd dimensions round up** for chroma: a 5-wide image has `cw = 3` chroma columns; a 5-tall image has `ch = 3` chroma rows. Size your `cb`/`cr` planes with `ceil`, not integer-truncating division, or you will panic on odd-dimension images.
- These are not streaming APIs -- one call converts the whole image (or the whole strip) you pass in.

## Output range and neutral chroma

The `Range` argument fixes the numeric range of the YCbCr output (useful for validating results):

| `Range` | Y range | Cb/Cr range | Neutral (achromatic) Cb/Cr |
|---------|---------|-------------|----------------------------|
| `Range::Full` (JFIF) | `0..=255` | `0..=255` | `128` |
| `Range::Limited` (studio/VP8) | `16..=235` | `16..=240` | `128` |

A solid gray RGB input encodes to a flat Cb = Cr = 128 in both ranges; only the Y level and the Cb/Cr excursion scale differ. (This is why a grey-128 example can't reveal channel order -- R, G, and B are equal, so a channel swap is invisible.)

## Required arguments: `Range` and `Matrix` are not optional

`YuvContext::new(range, matrix)` takes both as **required enum arguments** -- there is no "default colorspace." This is deliberate: silently guessing the matrix (BT.601 vs 709 vs 2020) or the range (full vs limited) is exactly how YUV pipelines produce washed-out or color-shifted output. You choose explicitly:

- `Matrix` -- `Bt601` (SD video, JFIF JPEG), `Bt709` (HD), `Bt2020` (UHD/HDR). `Matrix` is `#[non_exhaustive]`.
- `Range` -- `Full` or `Limited`, as above.

JPEG always uses `Matrix::Bt601`; WebP's VP8 uses `Range::Limited`. Pick the pair your container demands.

## Decode (YCbCr -> RGB)

Decode kernels (4:4:4, 4:2:0 nearest + bilinear, 4:2:2, and 4:0:0/grayscale) exist in the source under `cfg(test)` only and write packed **R, G, B** output (same byte order as the encode input). **They are not part of the public API yet** -- the inverse path is on the Phase 3 roadmap. If you need YCbCr -> RGB today, use the `yuv` crate; this section will list the public decode entry points once they land. The internal test-only functions are `yuv444_to_rgb` (with `yuv444_to_rgb_with`), `yuv420_to_rgb`, `yuv420_to_rgb_bilinear`, `yuv422_to_rgb`, and `yuv400_to_rgb`.

## Performance

Encode benchmarks on a Ryzen 9 7950X (WSL2), AVX2 dispatch. Compared against the `yuv` crate v0.8 in Professional mode.

### 4:4:4 RGB to YCbCr

| Size | zenyuv | yuv crate | Delta |
|------|--------|-----------|-------|
| 256 | 14.7 us | 16.5 us | **-11%** |
| 512 | 59.3 us | 62.8 us | **-6%** |
| 1024 | 239.8 us | 244.7 us | -2% |
| 2048 | 4.94 ms | 5.00 ms | -1% |
| 4096 | 20.44 ms | 20.74 ms | -1.5% |

### 4:2:0 RGB to YCbCr

| Size | zenyuv | yuv crate | Delta |
|------|--------|-----------|-------|
| 256 | 11.0 us | 11.4 us | **-3%** |
| 512 | 45.9 us | 45.9 us | 0% |
| 1024 | 184.6 us | 175.7 us | +5% |
| 2048 | 875.6 us | 870.2 us | 0% |
| 4096 | 4.66 ms | 4.84 ms | **-4%** |

## Sharp YUV

Sharp YUV minimizes chroma reconstruction error in gamma-encoded RGB space. Standard box-average chroma subsampling (4:2:0) discards spatial information, producing visible color bleeding at high-contrast edges. Sharp YUV iteratively adjusts Cb/Cr values to minimize the L2 error between the original RGB and the reconstructed RGB after chroma upsampling.

zenyuv uses an L2-optimal Newton step: for each 2x2 chroma block, compute the exact reconstruction error using the inverse color matrix Jacobian, then apply the analytically derived correction. Two iterations converge where traditional forward-matrix gradient methods need 4+. The iteration loop is vectorized across blocks via magetypes `f32x8`, achieving a **25x speedup** over the original scalar implementation with better quality (correct Jacobian vs hand-tuned damping constants).

Configure via `SharpYuvConfig`:

```rust
use imgref::{ImgRef, ImgRefMut};
use zenyuv::{Matrix, Range, SharpYuvConfig, YuvContext};

let mut ctx = YuvContext::new(Range::Full, Matrix::Bt601);
let config = SharpYuvConfig::new(); // 2 Newton iterations

let (w, h) = (640, 480);
let (cw, ch) = (w / 2, h / 2);
let rgb = vec![128u8; w * h * 3]; // packed R,G,B
let mut y = vec![0u8; w * h];
let mut cb = vec![0u8; cw * ch];
let mut cr = vec![0u8; cw * ch];
ctx.encode_sharp_420_u8(
    ImgRef::new(&rgb, w * 3, h),
    ImgRefMut::new(&mut y, w, h),
    ImgRefMut::new(&mut cb, cw, ch),
    ImgRefMut::new(&mut cr, cw, ch),
    &config,
)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

An optional post-chroma Y refinement pass (`sharp::refine_y_420_u8`) adjusts Y to compensate for the luma error introduced by 4:2:0 chroma subsampling, matching libwebp's `SharpYuvUpdateY` (note that `encode_sharp_420_u8` / `sharp::rgb_to_yuv420_sharp` run chroma refinement only; call `sharp::refine_y_420_u8` explicitly when Y refinement is desired). For callers that produce initial Cb/Cr with a different averaging model (e.g., gamma-corrected downsampling), `sharp::refine_chroma_420_u8` runs the Newton iteration on pre-seeded chroma without recomputing Y.

## Feature Matrix

### Encode (RGB to YCbCr)

| | 4:4:4 | 4:2:0 | 4:2:0 Sharp |
|---|---|---|---|
| BT.601 | yes | yes | yes |
| BT.709 | yes | yes | yes |
| BT.2020 | yes | yes | yes |
| Full range | yes | yes | yes |
| Limited range | yes | yes | yes |
| u8 output | yes | yes | yes |
| f32 output | no | yes | yes |

Per-cell: `u8` output is available for 4:4:4, 4:2:0, and 4:2:0 Sharp. `f32` output is available for **4:2:0 and 4:2:0 Sharp only** (no 4:4:4 `f32` method). 4:2:2 and 4:0:0 are decode-only (not yet public; see "Decode").

## Platform Support

| Platform | ISA | Kernel | Pixels/iter |
|----------|-----|--------|-------------|
| x86-64 | AVX2+FMA | `#[arcane]` pmaddwd + pshufb deinterleave | 32 |
| aarch64 | NEON | `#[arcane]` vld3q_u8 deinterleave + vmulq | 16 |
| wasm32 | SIMD128 | `#[arcane]` i32x4_dot_i16x8 | 8 |
| All others | Scalar | magetypes `i32x8` fixed-point | 8 |

SIMD tier is selected at runtime via archmage token dispatch (`X64V3Token::summon()` etc.). No compile-time target features required.

## `no_std`

zenyuv is `#![no_std]` with `alloc`. The `std` feature (enabled by default) adds nothing to the public API -- disable it for embedded or WASM targets:

```toml
[dependencies]
zenyuv = { version = "0.3", default-features = false }
```

Core encode with u8 buffers requires zero heap allocation. The f32 output paths and Sharp YUV lazy-allocate internal workspace on first use.

## Production Supply Chain

Pure safe-Rust (`#![forbid(unsafe_code)]`, `no_std + alloc`). Production dependencies are limited to `archmage` + `magetypes` + `safe_unaligned_simd` (safe token-based SIMD), `imgref` (strided plane views), and `whereat` (error location tracking). Zero C/FFI dependencies.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/imazen/zenjpeg/blob/main/zenyuv/LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT License ([LICENSE-MIT](https://github.com/imazen/zenjpeg/blob/main/zenyuv/LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.
