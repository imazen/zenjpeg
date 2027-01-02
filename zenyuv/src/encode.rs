//! RGB->YCbCr encode functions (public API).
//!
//! Each function dispatches to the best available SIMD kernel at runtime:
//! AVX2 > NEON > WASM SIMD128 > generic (magetypes f32x8).

extern crate alloc;

use crate::types::{ForwardCoeffs, Matrix, Range, Strides};
use archmage::prelude::*;

/// Convert packed RGB to three Y/Cb/Cr planes at full resolution (4:4:4), each at
/// its own stride. The dimensions are checked by the caller: `rgb` spans
/// `(height - 1) * strides.rgb + width * 3` bytes and each plane
/// `(height - 1) * stride + width` samples. Tight planes take a one-run fast path.
pub(crate) fn rgb_to_yuv444(
    rgb: &[u8],
    y: &mut [u8],
    cb: &mut [u8],
    cr: &mut [u8],
    width: usize,
    height: usize,
    strides: Strides,
    range: Range,
    matrix: Matrix,
) {
    let coeffs = ForwardCoeffs::new(matrix, range);
    if strides.rgb == width * 3 && strides.y == width && strides.cb == width && strides.cr == width
    {
        rgb_to_yuv444_run(rgb, y, cb, cr, width * height, &coeffs);
        return;
    }
    for row in 0..height {
        rgb_to_yuv444_run(
            &rgb[row * strides.rgb..],
            &mut y[row * strides.y..],
            &mut cb[row * strides.cb..],
            &mut cr[row * strides.cr..],
            width,
            &coeffs,
        );
    }
}

/// One contiguous run of `n` pixels through the best available kernel.
fn rgb_to_yuv444_run(
    rgb: &[u8],
    y: &mut [u8],
    cb: &mut [u8],
    cr: &mut [u8],
    n: usize,
    coeffs: &ForwardCoeffs,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(token) = archmage::X64V3Token::summon() {
        let done = crate::avx2_encode::rgb_to_yuv444_avx2(token, rgb, y, cb, cr, n, coeffs);
        if done < n {
            rgb_to_yuv444_scalar_tail(rgb, y, cb, cr, done, n, coeffs);
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if let Some(token) = archmage::NeonToken::summon() {
        let done = crate::neon_encode::rgb_to_yuv444_neon(token, rgb, y, cb, cr, n, coeffs);
        if done < n {
            rgb_to_yuv444_scalar_tail(rgb, y, cb, cr, done, n, coeffs);
        }
        return;
    }

    #[cfg(target_arch = "wasm32")]
    if let Some(token) = archmage::Wasm128Token::summon() {
        let done = crate::wasm_encode::rgb_to_yuv444_wasm(token, rgb, y, cb, cr, n, coeffs);
        if done < n {
            rgb_to_yuv444_scalar_tail(rgb, y, cb, cr, done, n, coeffs);
        }
        return;
    }

    incant!(crate::encode_generic::rgb_to_yuv444_generic(
        rgb, y, cb, cr, n, coeffs
    ));
}

/// Convert packed RGB to three Y/Cb/Cr planes with 4:2:0 subsampling, each at its
/// own stride. The dimensions are checked by the caller: `rgb` spans
/// `(height - 1) * strides.rgb + width * 3` bytes, each plane
/// `(rows - 1) * stride + plane_width` samples.
pub(crate) fn rgb_to_yuv420(
    rgb: &[u8],
    y: &mut [u8],
    cb: &mut [u8],
    cr: &mut [u8],
    width: usize,
    height: usize,
    strides: Strides,
    range: Range,
    matrix: Matrix,
) {
    let coeffs = ForwardCoeffs::new(matrix, range);

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = archmage::X64V3Token::summon() {
        crate::avx2_encode::rgb_to_yuv420_avx2(
            token, rgb, y, cb, cr, width, height, strides, &coeffs,
        );
        return;
    }

    #[cfg(target_arch = "wasm32")]
    if let Some(token) = archmage::Wasm128Token::summon() {
        crate::wasm_encode::rgb_to_yuv420_wasm(
            token, rgb, y, cb, cr, width, height, strides, &coeffs,
        );
        return;
    }

    incant!(crate::encode_generic::rgb_to_yuv420_generic(
        rgb, y, cb, cr, width, height, strides, &coeffs
    ));
}

/// Compute only the Y plane for a 4:2:0 encode at its own strides, `rgb_stride` in
/// bytes and `y_stride` in samples. Skips chroma entirely, for a caller replacing
/// it with a custom downsampling (e.g., gamma-corrected averaging). The dimensions
/// are checked by the caller.
///
/// Called via [`crate::YuvContext::encode_420_y_only_u8`], the public surface.
pub(crate) fn rgb_to_yuv420_y_only(
    rgb: &[u8],
    y: &mut [u8],
    width: usize,
    height: usize,
    rgb_stride: usize,
    y_stride: usize,
    range: Range,
    matrix: Matrix,
) {
    let coeffs = ForwardCoeffs::new(matrix, range);

    #[cfg(target_arch = "x86_64")]
    if let Some(token) = archmage::X64V3Token::summon() {
        crate::avx2_encode::rgb_to_yuv420_y_only_avx2(
            token, rgb, y, width, height, rgb_stride, y_stride, &coeffs,
        );
        return;
    }

    // Fallback: pure scalar Y. Covers NEON, WASM SIMD, and scalar targets.
    // (AVX2 Y-only kernel above already handles its scalar tail internally.)
    rgb_to_y_scalar_tail(rgb, y, width, height, 0, rgb_stride, y_stride, &coeffs);
}

/// Y-only scalar tail: writes Y values for columns `[simd_cols..width)` across
/// all rows. Used by both the AVX2 Y-only kernel's tail and the non-x86_64
/// fallback (with simd_cols = 0).
#[inline]
pub(crate) fn rgb_to_y_scalar_tail(
    rgb: &[u8],
    y_out: &mut [u8],
    width: usize,
    height: usize,
    simd_cols: usize,
    row_stride: usize,
    y_stride: usize,
    coeffs: &ForwardCoeffs,
) {
    use crate::types::PREC;
    for row in 0..height {
        for col in simd_cols..width {
            let p = row * row_stride + col * 3;
            let r = rgb[p] as i32;
            let g = rgb[p + 1] as i32;
            let b = rgb[p + 2] as i32;
            y_out[row * y_stride + col] = ((r * coeffs.yr as i32
                + g * coeffs.yg as i32
                + b * coeffs.yb as i32
                + coeffs.y_bias)
                >> PREC)
                .clamp(0, 255) as u8;
        }
    }
}

/// The Y plane of a 4:4:4 encode at its own strides, `rgb_stride` in bytes and
/// `y_stride` in samples, through the full 4:4:4 kernel with Cb/Cr discarded. The
/// dimensions are checked by the caller. Uses fixed stack scratch chunks so it
/// performs zero heap allocations on both tight and strided planes.
pub(crate) fn rgb_to_yuv444_y_only(
    rgb: &[u8],
    y: &mut [u8],
    width: usize,
    height: usize,
    rgb_stride: usize,
    y_stride: usize,
    range: Range,
    matrix: Matrix,
) {
    // Multiple of 32/16/8 so AVX2, NEON, WASM SIMD128, and generic loops
    // incur zero extra scalar tail overhead while staying L1-cache resident
    // and allocation-free.
    const CHUNK: usize = 4096;
    let coeffs = ForwardCoeffs::new(matrix, range);
    let mut cb_discard = [0u8; CHUNK];
    let mut cr_discard = [0u8; CHUNK];

    if rgb_stride == width * 3 && y_stride == width {
        let n = width * height;
        let mut offset = 0;
        while offset < n {
            let len = (n - offset).min(CHUNK);
            rgb_to_yuv444_run(
                &rgb[offset * 3..],
                &mut y[offset..],
                &mut cb_discard[..len],
                &mut cr_discard[..len],
                len,
                &coeffs,
            );
            offset += len;
        }
        return;
    }

    for row in 0..height {
        let rgb_row = &rgb[row * rgb_stride..];
        let y_row = &mut y[row * y_stride..];
        let mut x = 0;
        while x < width {
            let len = (width - x).min(CHUNK);
            rgb_to_yuv444_run(
                &rgb_row[x * 3..],
                &mut y_row[x..],
                &mut cb_discard[..len],
                &mut cr_discard[..len],
                len,
                &coeffs,
            );
            x += len;
        }
    }
}

/// Scalar tail for 4:4:4 encode (pixels not covered by SIMD blocks).
/// Uses the same 15-bit fixed-point integer math as the SIMD kernels
/// so all dispatch tiers produce identical output.
#[inline]
#[cfg_attr(
    not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
pub(crate) fn rgb_to_yuv444_scalar_tail(
    rgb: &[u8],
    y: &mut [u8],
    cb: &mut [u8],
    cr: &mut [u8],
    start: usize,
    end: usize,
    coeffs: &ForwardCoeffs,
) {
    use crate::types::PREC;
    for i in start..end {
        let p = i * 3;
        let r = rgb[p] as i32;
        let g = rgb[p + 1] as i32;
        let b = rgb[p + 2] as i32;
        y[i] =
            ((r * coeffs.yr as i32 + g * coeffs.yg as i32 + b * coeffs.yb as i32 + coeffs.y_bias)
                >> PREC)
                .clamp(0, 255) as u8;
        cb[i] = ((r * coeffs.cb_r as i32
            + g * coeffs.cb_g as i32
            + b * coeffs.cb_b as i32
            + coeffs.uv_bias)
            >> PREC)
            .clamp(0, 255) as u8;
        cr[i] = ((r * coeffs.cr_r as i32
            + g * coeffs.cr_g as i32
            + b * coeffs.cr_b as i32
            + coeffs.uv_bias)
            >> PREC)
            .clamp(0, 255) as u8;
    }
}

/// Scalar fallback for 4:2:0 columns/rows not covered by SIMD blocks.
/// Replicates the exact AVX2 sequence: avg_epu8 vertical, maddubs horizontal,
/// pmaddwd at PREC+1, shift by PREC+1. Arch-independent — called from both
/// the AVX2 and WASM SIMD128 kernels (NEON has its own tail handling).
#[cfg(any(target_arch = "x86_64", target_arch = "wasm32"))]
pub(crate) fn rgb_to_yuv420_scalar_tail(
    rgb: &[u8],
    y_out: &mut [u8],
    cb_out: &mut [u8],
    cr_out: &mut [u8],
    width: usize,
    height: usize,
    simd_cols: usize,
    strides: Strides,
    coeffs: &ForwardCoeffs,
) {
    use crate::types::PREC;
    let row_stride = strides.rgb;

    // Y for columns simd_cols..width (all rows).
    for row in 0..height {
        for col in simd_cols..width {
            let p = row * row_stride + col * 3;
            let r = rgb[p] as i32;
            let g = rgb[p + 1] as i32;
            let b = rgb[p + 2] as i32;
            y_out[row * strides.y + col] = ((r * coeffs.yr as i32
                + g * coeffs.yg as i32
                + b * coeffs.yb as i32
                + coeffs.y_bias)
                >> PREC)
                .clamp(0, 255) as u8;
        }
    }

    // Cb/Cr for chroma columns not covered by SIMD.
    let simd_cx = simd_cols / 2;
    let mut cy = 0usize;
    let mut row = 0usize;
    while row < height {
        let row1 = (row + 1).min(height - 1);
        let mut cx = simd_cx;
        let mut col = simd_cols;
        while col < width {
            let col1 = (col + 1).min(width - 1);
            let i00 = row * row_stride + col * 3;
            let i01 = row * row_stride + col1 * 3;
            let i10 = row1 * row_stride + col * 3;
            let i11 = row1 * row_stride + col1 * 3;
            let r_v0 = (rgb[i00] as i32 + rgb[i10] as i32 + 1) / 2;
            let r_v1 = (rgb[i01] as i32 + rgb[i11] as i32 + 1) / 2;
            let g_v0 = (rgb[i00 + 1] as i32 + rgb[i10 + 1] as i32 + 1) / 2;
            let g_v1 = (rgb[i01 + 1] as i32 + rgb[i11 + 1] as i32 + 1) / 2;
            let b_v0 = (rgb[i00 + 2] as i32 + rgb[i10 + 2] as i32 + 1) / 2;
            let b_v1 = (rgb[i01 + 2] as i32 + rgb[i11 + 2] as i32 + 1) / 2;
            let r_ps = r_v0 + r_v1;
            let g_ps = g_v0 + g_v1;
            let b_ps = b_v0 + b_v1;
            cb_out[cy * strides.cb + cx] = ((r_ps * coeffs.cb_r as i32
                + g_ps * coeffs.cb_g as i32
                + b_ps * coeffs.cb_b as i32
                + coeffs.uv_bias_420)
                >> (PREC + 1))
                .clamp(0, 255) as u8;
            cr_out[cy * strides.cr + cx] = ((r_ps * coeffs.cr_r as i32
                + g_ps * coeffs.cr_g as i32
                + b_ps * coeffs.cr_b as i32
                + coeffs.uv_bias_420)
                >> (PREC + 1))
                .clamp(0, 255) as u8;
            cx += 1;
            col += 2;
        }
        cy += 1;
        row += 2;
    }

    // Odd last row in the SIMD-covered Y/chroma region.
    if height % 2 == 1 {
        let last_row = height - 1;
        for col in 0..simd_cols.min(width) {
            let p = last_row * row_stride + col * 3;
            let r = rgb[p] as i32;
            let g = rgb[p + 1] as i32;
            let b = rgb[p + 2] as i32;
            y_out[last_row * strides.y + col] = ((r * coeffs.yr as i32
                + g * coeffs.yg as i32
                + b * coeffs.yb as i32
                + coeffs.y_bias)
                >> PREC)
                .clamp(0, 255) as u8;
        }
        let cy = height / 2;
        for cx in 0..simd_cx {
            let col = cx * 2;
            let col1 = (col + 1).min(width - 1);
            let i00 = last_row * row_stride + col * 3;
            let i01 = last_row * row_stride + col1 * 3;
            let r_ps = rgb[i00] as i32 + rgb[i01] as i32;
            let g_ps = rgb[i00 + 1] as i32 + rgb[i01 + 1] as i32;
            let b_ps = rgb[i00 + 2] as i32 + rgb[i01 + 2] as i32;
            cb_out[cy * strides.cb + cx] = ((r_ps * coeffs.cb_r as i32
                + g_ps * coeffs.cb_g as i32
                + b_ps * coeffs.cb_b as i32
                + coeffs.uv_bias_420)
                >> (PREC + 1))
                .clamp(0, 255) as u8;
            cr_out[cy * strides.cr + cx] = ((r_ps * coeffs.cr_r as i32
                + g_ps * coeffs.cr_g as i32
                + b_ps * coeffs.cr_b as i32
                + coeffs.uv_bias_420)
                >> (PREC + 1))
                .clamp(0, 255) as u8;
        }
    }
}
