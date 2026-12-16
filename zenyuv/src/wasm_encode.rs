//! WASM SIMD128 encode kernels (wasm32 only).
//!
//! Uses `i32x4_dot_i16x8` (pmaddwd equivalent) for matrix multiply and
//! `i16x8_narrow_i32x4` + `u8x16_narrow_i16x8` for saturating narrow. Processes 8 pixels per
//! iteration. Matches the integer math of the AVX2/NEON kernels exactly
//! for dispatch parity.

#![cfg(target_arch = "wasm32")]

use crate::types::{ForwardCoeffs, PREC, Strides, pack_i16_pair};
use archmage::prelude::*;

/// 16 bytes of `rgb` from `off`.
#[rite]
fn load16(_token: archmage::Wasm128Token, rgb: &[u8], off: usize) -> v128 {
    v128_load(<&[u8; 16]>::try_from(&rgb[off..off + 16]).unwrap())
}

/// `[R, G]` and `[B, 0]` i16 pairs (`i32x4_dot_i16x8` operands) of 8 pixels
/// from their 24 bytes: `lo` = bytes 0..16 (pixels 0..4) and `hi` = bytes
/// 8..24 (pixels 4..8, starting at byte 4). Shuffle indices 16.. are zero.
#[rite]
fn rgb8_pairs(_token: archmage::Wasm128Token, lo: v128, hi: v128) -> [v128; 4] {
    let z = u8x16_splat(0);
    [
        i8x16_shuffle::<0, 16, 1, 16, 3, 16, 4, 16, 6, 16, 7, 16, 9, 16, 10, 16>(lo, z),
        i8x16_shuffle::<2, 16, 16, 16, 5, 16, 16, 16, 8, 16, 16, 16, 11, 16, 16, 16>(lo, z),
        i8x16_shuffle::<4, 16, 5, 16, 7, 16, 8, 16, 10, 16, 11, 16, 13, 16, 14, 16>(hi, z),
        i8x16_shuffle::<6, 16, 16, 16, 9, 16, 16, 16, 12, 16, 16, 16, 15, 16, 16, 16>(hi, z),
    ]
}

/// Cb and Cr of one 2×8 block (four each) at PREC + 1, from the rows'
/// vertical averages `lo` (bytes 0..16) and `hi` (bytes 8..24): the sums of
/// horizontal pixel pairs times the coefficients, clamped to 0..=255.
#[rite]
fn chroma4(
    _token: archmage::Wasm128Token,
    lo: v128,
    hi: v128,
    cb: [v128; 2],
    cr: [v128; 2],
    bias: v128,
) -> ([u8; 4], [u8; 4]) {
    // Bytes 16.. are `hi`. The B lanes repeat B in the odd i16 lanes, which
    // the coefficient pair `[c_b, 0]` multiplies by zero.
    let even_rg = i8x16_shuffle::<0, 1, 6, 7, 20, 21, 26, 27, 0, 0, 0, 0, 0, 0, 0, 0>(lo, hi);
    let odd_rg = i8x16_shuffle::<3, 4, 9, 10, 23, 24, 29, 30, 0, 0, 0, 0, 0, 0, 0, 0>(lo, hi);
    let even_b = i8x16_shuffle::<2, 2, 8, 8, 22, 22, 28, 28, 0, 0, 0, 0, 0, 0, 0, 0>(lo, hi);
    let odd_b = i8x16_shuffle::<5, 5, 11, 11, 25, 25, 31, 31, 0, 0, 0, 0, 0, 0, 0, 0>(lo, hi);
    let sum = |e, o| i16x8_add(u16x8_extend_low_u8x16(e), u16x8_extend_low_u8x16(o));
    let (rg, bz) = (sum(even_rg, odd_rg), sum(even_b, odd_b));
    let channel = |[c_rg, c_b0]: [v128; 2]| {
        let v = i32x4_add(
            i32x4_add(i32x4_dot_i16x8(rg, c_rg), i32x4_dot_i16x8(bz, c_b0)),
            bias,
        );
        i32x4_shr(v, PREC as u32 + 1)
    };
    // Saturating narrows clamp exactly like `clamp(0, 255)`.
    let w = i16x8_narrow_i32x4(channel(cb), channel(cr));
    let b = u64x2_extract_lane::<0>(u8x16_narrow_i16x8(w, w)).to_le_bytes();
    ([b[0], b[1], b[2], b[3]], [b[4], b[5], b[6], b[7]])
}

/// One output channel of 8 pixels: `(pair · coefficients + bias) >> PREC`,
/// clamped to 0..=255.
#[rite]
fn channel8(
    _token: archmage::Wasm128Token,
    pairs: &[v128; 4],
    c_rg: v128,
    c_b0: v128,
    bias: v128,
) -> [u8; 8] {
    let half = |rg, bz| {
        let v = i32x4_add(
            i32x4_add(i32x4_dot_i16x8(rg, c_rg), i32x4_dot_i16x8(bz, c_b0)),
            bias,
        );
        i32x4_shr(v, PREC as u32)
    };
    // Saturating narrows clamp exactly like `clamp(0, 255)`.
    let w = i16x8_narrow_i32x4(half(pairs[0], pairs[1]), half(pairs[2], pairs[3]));
    u64x2_extract_lane::<0>(u8x16_narrow_i16x8(w, w)).to_le_bytes()
}

/// 4:4:4 WASM SIMD128 encode kernel. Returns number of pixels processed
/// (multiple of 8).
#[arcane(import_intrinsics)]
pub(crate) fn rgb_to_yuv444_wasm(
    token: archmage::Wasm128Token,
    rgb: &[u8],
    y_out: &mut [u8],
    cb_out: &mut [u8],
    cr_out: &mut [u8],
    n: usize,
    coeffs: &ForwardCoeffs,
) -> usize {
    let y_rg = i32x4_splat(pack_i16_pair(coeffs.yr, coeffs.yg));
    let y_b0 = i32x4_splat(pack_i16_pair(coeffs.yb, 0));
    let cb_rg = i32x4_splat(pack_i16_pair(coeffs.cb_r, coeffs.cb_g));
    let cb_b0 = i32x4_splat(pack_i16_pair(coeffs.cb_b, 0));
    let cr_rg = i32x4_splat(pack_i16_pair(coeffs.cr_r, coeffs.cr_g));
    let cr_b0 = i32x4_splat(pack_i16_pair(coeffs.cr_b, 0));

    let y_bias_v = i32x4_splat(coeffs.y_bias);
    let uv_bias_v = i32x4_splat(coeffs.uv_bias);

    // Process 8 pixels per iteration.
    let blocks = n / 8;
    for blk in 0..blocks {
        let base = blk * 8;

        let p = base * 3;
        let pairs = rgb8_pairs(token, load16(token, rgb, p), load16(token, rgb, p + 8));
        let y = channel8(token, &pairs, y_rg, y_b0, y_bias_v);
        let cb = channel8(token, &pairs, cb_rg, cb_b0, uv_bias_v);
        let cr = channel8(token, &pairs, cr_rg, cr_b0, uv_bias_v);
        y_out[base..base + 8].copy_from_slice(&y);
        cb_out[base..base + 8].copy_from_slice(&cb);
        cr_out[base..base + 8].copy_from_slice(&cr);
    }
    blocks * 8
}

/// 4:2:0 WASM SIMD128 fused kernel. Processes pairs of 2 rows × 8 pixels.
/// Replicates the exact AVX2 sequence (avg_epu8 vertical, pair-sum
/// horizontal, pmaddwd at PREC+1) for dispatch parity.
#[arcane(import_intrinsics)]
pub(crate) fn rgb_to_yuv420_wasm(
    token: archmage::Wasm128Token,
    rgb: &[u8],
    y_out: &mut [u8],
    cb_out: &mut [u8],
    cr_out: &mut [u8],
    width: usize,
    height: usize,
    strides: Strides,
    coeffs: &ForwardCoeffs,
) {
    // Y plane uses the same 4:4:4 math.
    let y_rg = i32x4_splat(pack_i16_pair(coeffs.yr, coeffs.yg));
    let y_b0 = i32x4_splat(pack_i16_pair(coeffs.yb, 0));
    let y_bias_v = i32x4_splat(coeffs.y_bias);

    // Chroma at PREC+1 with uv_bias_420.
    let cb_rg = i32x4_splat(pack_i16_pair(coeffs.cb_r, coeffs.cb_g));
    let cb_b0 = i32x4_splat(pack_i16_pair(coeffs.cb_b, 0));
    let cr_rg = i32x4_splat(pack_i16_pair(coeffs.cr_r, coeffs.cr_g));
    let cr_b0 = i32x4_splat(pack_i16_pair(coeffs.cr_b, 0));
    let uv_bias_420_v = i32x4_splat(coeffs.uv_bias_420);

    let row_stride = strides.rgb;
    let col_blocks = width / 8;
    let row_pairs = height / 2;

    for ry in 0..row_pairs {
        let top = ry * 2;
        let bot = top + 1;
        let top_off = top * row_stride;
        let bot_off = bot * row_stride;
        let y_top_off = top * strides.y;
        let y_bot_off = bot * strides.y;
        let cb_row_off = ry * strides.cb;
        let cr_row_off = ry * strides.cr;

        for cx in 0..col_blocks {
            let px = cx * 8;

            // --- Y plane for top and bottom rows (8 pixels each) ---
            let (t, bt) = (top_off + px * 3, bot_off + px * 3);
            let (tlo, thi) = (load16(token, rgb, t), load16(token, rgb, t + 8));
            let (blo, bhi) = (load16(token, rgb, bt), load16(token, rgb, bt + 8));
            let y = channel8(token, &rgb8_pairs(token, tlo, thi), y_rg, y_b0, y_bias_v);
            y_out[y_top_off + px..y_top_off + px + 8].copy_from_slice(&y);
            let y = channel8(token, &rgb8_pairs(token, blo, bhi), y_rg, y_b0, y_bias_v);
            y_out[y_bot_off + px..y_bot_off + px + 8].copy_from_slice(&y);

            // Chroma: avg_epu8 vertical, pair-sum horizontal, as AVX2.
            let (lo, hi) = (u8x16_avgr(tlo, blo), u8x16_avgr(thi, bhi));
            let (cb, cr) = chroma4(token, lo, hi, [cb_rg, cb_b0], [cr_rg, cr_b0], uv_bias_420_v);
            let c = cx * 4;
            cb_out[cb_row_off + c..cb_row_off + c + 4].copy_from_slice(&cb);
            cr_out[cr_row_off + c..cr_row_off + c + 4].copy_from_slice(&cr);
        }
    }

    // Scalar tail: remaining columns not covered by 8-wide SIMD blocks,
    // plus any odd last row.
    let simd_cols = col_blocks * 8;
    crate::encode::rgb_to_yuv420_scalar_tail(
        rgb, y_out, cb_out, cr_out, width, height, simd_cols, strides, coeffs,
    );
}
