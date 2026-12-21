//! QYbr (Quadratic Constant-Luminance Opponent) color space conversion.
//!
//! `QYbr` codes sRGB gamma-encoded RGB in `[0, 1]` (or `[0, 255]` JPEG sample
//! units) into three channels stored directly in an untransformed standard
//! 8-bit JPEG (`APP14 transform=0`, component IDs `'R','G','B'`, embedded
//! `QYBR_ICC_PROFILE`):
//!
//! - Component 0 (`Y_cl`): constant-luminance quadratic-credited luma in `[0, 255]`
//! - Component 1 (`Rg`): red-green opponent `r - g` scaled to `[1, 255]`, centered at `128`
//! - Component 2 (`By`): blue-yellow opponent `b - s_gam` scaled to `[1, 255]`, centered at `128`
//!
//! ## Math (sRGB / BT.709 default)
//!
//! Forward (encoder, 1 hardware div, 0 sqrt, 0 LUT):
//! ```text
//! s_gam = 0.2126*r + 0.7152*g + 0.0722*b
//! rg    = r - g
//! by    = b - s_gam
//! q     = (k0 / 255) * rg^2 + (k2 / 255) * by^2
//! s_cl  = (s_gam + q) / (1 + (alpha / 255) * q)
//! c0    = s_cl
//! c1    = 128 + (127 / 255) * rg
//! c2    = 128 + (127 / (255 * 0.9278)) * by
//! ```
//!
//! Inverse (decoder, 15 non-FMA binary32 ops/pixel + 2 chroma unscales, 0 div,
//! 0 sqrt, 0 branches, 0 LUT — bit-identical across AVX-512, AVX2, NEON,
//! WASM128, and scalar):
//! ```text
//! rg    = (c1 - 128) * (255 / 127)
//! by    = (c2 - 128) * (255 * 0.9278 / 127)
//! q     = (k0 / 255) * rg^2 + (k2 / 255) * by^2
//! s_gam = s_cl - q * (1 - (alpha / 255) * s_cl)
//! b     = s_gam + by
//! g     = (s_gam - g1 * rg) - g2 * by
//! r     = g + rg
//! ```

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "__test-utils"), allow(dead_code))]

use archmage::prelude::*;
use magetypes::simd::generic::f32x8 as GenericF32x8;

/// BT.709 / sRGB luma weights.
pub const WR: f32 = 0.2126;
pub const WG: f32 = 0.7152;
pub const WB: f32 = 0.0722;

/// Inverse green derivation weights: `g1 = w_r / (w_r + w_g)`, `g2 = w_b / (w_r + w_g)`.
#[allow(clippy::excessive_precision)]
pub const G1: f32 = 0.229_146_36;
#[allow(clippy::excessive_precision)]
pub const G2: f32 = 0.077_818_49;

/// Quadratic constant-luminance credit coefficients (sRGB / BT.709).
pub const K0: f32 = 0.447_567;
pub const K2: f32 = 0.265_320;
pub const ALPHA: f32 = 0.9;

/// Scaled constants for `[0, 255]` sample domain (`coeff / 255.0`).
pub const K0_255: f32 = K0 / 255.0;
pub const K2_255: f32 = K2 / 255.0;
pub const ALPHA_255: f32 = ALPHA / 255.0;

/// Maximum magnitude of `by = b - s_gam` on `[0, 1]^3`: `1.0 - 0.0722 = 0.9278`.
pub const MAX_BY: f32 = 0.9278;

/// Forward scale mapping `rg in [-255, 255]` to `[-127, 127]` around `128`.
pub const FWD_RG_SCALE: f32 = 127.0 / 255.0;
/// Forward scale mapping `by in [-255*0.9278, 255*0.9278]` to `[-127, 127]` around `128`.
pub const FWD_BY_SCALE: f32 = 127.0 / (255.0 * MAX_BY);

/// Inverse scale mapping `(c1 - 128) in [-128, 127]` back to `rg` in `[-255, 255]`.
pub const INV_RG_SCALE: f32 = 255.0 / 127.0;
/// Inverse scale mapping `(c2 - 128) in [-128, 127]` back to `by` in `[-236.589, 236.589]`.
pub const INV_BY_SCALE: f32 = (255.0 * MAX_BY) / 127.0;

/// Minimum `Q.3` centered sample (`(0 - 128) * 8 = -1024`), corresponding to `0.0`.
pub const Q3_MIN: i16 = -1024;
/// Maximum `Q.3` centered sample (`(255 - 128) * 8 = +1016`), corresponding to `255.0`.
pub const Q3_MAX: i16 = 1016;
/// Exact binary32 scale converting `Q.3` fixed-point samples back to `[0, 255]`.
pub const Q3_SCALE: f32 = 0.125;
/// Inverse scale mapping `Q.3` centered `Rg` in `[-1024, 1016]` to `rg` in `[-255, 255]`.
pub const INV_RG_SCALE_Q3: f32 = INV_RG_SCALE * Q3_SCALE;
/// Inverse scale mapping `Q.3` centered `By` in `[-1024, 1016]` to `by` in `[-236.589, 236.589]`.
pub const INV_BY_SCALE_Q3: f32 = INV_BY_SCALE * Q3_SCALE;

/// Exact forward scalar `sRGB [0..255] -> QYbr [0..255]`.
#[inline(always)]
#[must_use]
pub fn srgb_255_to_qybr(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let s_gam = (WR * r + WG * g) + WB * b;
    let rg = r - g;
    let by = b - s_gam;
    let q = K0_255 * (rg * rg) + K2_255 * (by * by);
    let s_cl = ((s_gam + q) / (1.0 + ALPHA_255 * q)).clamp(0.0, 255.0);
    let c1 = 128.0 + FWD_RG_SCALE * rg;
    let c2 = 128.0 + FWD_BY_SCALE * by;
    (s_cl, c1, c2)
}

/// Normative non-FMA scalar inverse `QYbr [0..255] -> clamped sRGB f32 [0..255]`.
#[inline(always)]
#[must_use]
pub fn qybr_255_to_srgb_clamped(c0: f32, c1: f32, c2: f32) -> (f32, f32, f32) {
    let s_cl = c0.clamp(0.0, 255.0);
    let rg = (c1.clamp(0.0, 255.0) - 128.0) * INV_RG_SCALE;
    let by = (c2.clamp(0.0, 255.0) - 128.0) * INV_BY_SCALE;
    let q = K0_255 * (rg * rg) + K2_255 * (by * by);
    let s_gam = s_cl - q * (1.0 - ALPHA_255 * s_cl);
    let b = s_gam + by;
    let g = (s_gam - G1 * rg) - G2 * by;
    let r = g + rg;
    (
        r.clamp(0.0, 255.0),
        g.clamp(0.0, 255.0),
        b.clamp(0.0, 255.0),
    )
}

/// Normative scalar inverse from `Q.3` centered `i16` IDCT samples
/// (`round((sample - 128) * 8)`, `[0, 255]` = `[-1024, +1016]`) to rounded `u8` RGB.
#[inline(always)]
#[must_use]
pub fn qybr_i16_to_rgb_u8(c0: i16, c1: i16, c2: i16) -> [u8; 3] {
    let s_cl = (c0.clamp(Q3_MIN, Q3_MAX) + 1024) as f32 * Q3_SCALE;
    let rg = c1.clamp(Q3_MIN, Q3_MAX) as f32 * INV_RG_SCALE_Q3;
    let by = c2.clamp(Q3_MIN, Q3_MAX) as f32 * INV_BY_SCALE_Q3;
    let q = K0_255 * (rg * rg) + K2_255 * (by * by);
    let s_gam = s_cl - q * (1.0 - ALPHA_255 * s_cl);
    let b = s_gam + by;
    let g = (s_gam - G1 * rg) - G2 * by;
    let r = g + rg;
    [
        r.clamp(0.0, 255.0).round_ties_even() as u8,
        g.clamp(0.0, 255.0).round_ties_even() as u8,
        b.clamp(0.0, 255.0).round_ties_even() as u8,
    ]
}

// ============================================================================
// SIMD Forward (Encoder): interleaved RGB8 / RGBA8 / BGR8 / BGRA8 -> QYbr f32
// ============================================================================

/// Convert a single row of interleaved 8-bit sRGB pixels (`bpp = 3` or `4`,
/// `is_bgr` swaps R and B) into `[Y_cl, Rg, By]` planes in `[0, 255]`.
pub fn rgb_u8_row_to_qybr_planes(
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
    width: usize,
    bpp: usize,
    is_bgr: bool,
) {
    debug_assert!(src.len() >= width * bpp);
    debug_assert!(y_out.len() >= width);
    debug_assert!(rg_out.len() >= width);
    debug_assert!(by_out.len() >= width);
    debug_assert!(bpp == 3 || bpp == 4);

    #[cfg(target_arch = "x86_64")]
    let done = if bpp == 3 {
        if let Some(t) = X64V4xToken::summon() {
            if is_bgr {
                rgb3_u8_row_to_qybr_v4x::<true>(t, src, y_out, rg_out, by_out, width)
            } else {
                rgb3_u8_row_to_qybr_v4x::<false>(t, src, y_out, rg_out, by_out, width)
            }
        } else if let Some(t) = X64V3Token::summon() {
            if is_bgr {
                rgb3_u8_row_to_qybr_v3::<true>(t, src, y_out, rg_out, by_out, width)
            } else {
                rgb3_u8_row_to_qybr_v3::<false>(t, src, y_out, rg_out, by_out, width)
            }
        } else {
            0
        }
    } else if let Some(t) = X64V4Token::summon() {
        if is_bgr {
            rgb4_u8_row_to_qybr_v4::<true>(t, src, y_out, rg_out, by_out, width)
        } else {
            rgb4_u8_row_to_qybr_v4::<false>(t, src, y_out, rg_out, by_out, width)
        }
    } else if let Some(t) = X64V3Token::summon() {
        if is_bgr {
            rgb4_u8_row_to_qybr_v3::<true>(t, src, y_out, rg_out, by_out, width)
        } else {
            rgb4_u8_row_to_qybr_v3::<false>(t, src, y_out, rg_out, by_out, width)
        }
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;

    if done < width {
        #[cfg(target_arch = "x86_64")]
        let done = if done < width && width - done >= 16 && bpp == 3 {
            if let Some(t) = X64V3Token::summon() {
                let d2 = if is_bgr {
                    rgb3_u8_row_to_qybr_v3::<true>(
                        t,
                        &src[done * 3..],
                        &mut y_out[done..width],
                        &mut rg_out[done..width],
                        &mut by_out[done..width],
                        width - done,
                    )
                } else {
                    rgb3_u8_row_to_qybr_v3::<false>(
                        t,
                        &src[done * 3..],
                        &mut y_out[done..width],
                        &mut rg_out[done..width],
                        &mut by_out[done..width],
                        width - done,
                    )
                };
                done + d2
            } else {
                done
            }
        } else {
            done
        };
        if done < width {
            incant!(
                rgb_u8_row_to_qybr_impl(
                    &src[done * bpp..],
                    &mut y_out[done..width],
                    &mut rg_out[done..width],
                    &mut by_out[done..width],
                    bpp,
                    is_bgr,
                ),
                [v3, neon, wasm128, scalar]
            );
        }
    }
}

/// Convert three full-range sRGB `[0, 255]` f32 planes in place to QYbr `[0, 255]`
/// (`r -> Y_cl`, `g -> Rg`, `b -> By`). Used for 16-bit / f32 linear inputs after
/// linear-to-sRGB conversion.
pub fn srgb_f32_planes_to_qybr_inplace(r_y: &mut [f32], g_rg: &mut [f32], b_by: &mut [f32]) {
    let n = r_y.len().min(g_rg.len()).min(b_by.len());
    #[cfg(target_arch = "x86_64")]
    let done = if let Some(t) = X64V4Token::summon() {
        srgb_f32_to_qybr_v4(t, &mut r_y[..n], &mut g_rg[..n], &mut b_by[..n])
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    if done < n {
        incant!(
            srgb_f32_to_qybr_impl(&mut r_y[done..n], &mut g_rg[done..n], &mut b_by[done..n],),
            [v3, neon, wasm128, scalar]
        );
    }
}

/// VBMI (`vpermt2b`) deinterleave tables for 32 packed RGB3 pixels (96 bytes).
/// `DEILV_RGB32_C01` extracts channel 0 into bytes `0..32` and channel 1 into `32..64`.
/// `DEILV_RGB32_C2` extracts channel 2 into bytes `0..32`.
#[cfg(target_arch = "x86_64")]
static DEILV_RGB32_C01: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        t[i] = (i * 3) as u8;
        t[32 + i] = (i * 3 + 1) as u8;
        i += 1;
    }
    t
};

#[cfg(target_arch = "x86_64")]
static DEILV_RGB32_C2: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        t[i] = (i * 3 + 2) as u8;
        i += 1;
    }
    t
};

/// AVX-512 V4x (VBMI): 32 RGB3/BGR3 pixels per iteration via two `vpermt2b` deinterleaves.
#[cfg(target_arch = "x86_64")]
#[arcane(import_intrinsics)]
fn rgb3_u8_row_to_qybr_v4x<const IS_BGR: bool>(
    _t: X64V4xToken,
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
    width: usize,
) -> usize {
    let groups = width / 32;
    if groups == 0 {
        return 0;
    }

    let vwr = _mm512_set1_ps(WR);
    let vwg = _mm512_set1_ps(WG);
    let vwb = _mm512_set1_ps(WB);
    let vk0 = _mm512_set1_ps(K0_255);
    let vk2 = _mm512_set1_ps(K2_255);
    let valpha = _mm512_set1_ps(ALPHA_255);
    let one = _mm512_set1_ps(1.0);
    let c128 = _mm512_set1_ps(128.0);
    let s_rg = _mm512_set1_ps(FWD_RG_SCALE);
    let s_by = _mm512_set1_ps(FWD_BY_SCALE);
    let v_zero = _mm512_setzero_ps();
    let v_255 = _mm512_set1_ps(255.0);

    let idx_c01 = _mm512_loadu_si512(&DEILV_RGB32_C01);
    let idx_c2 = _mm512_loadu_si512(&DEILV_RGB32_C2);

    let done = groups * 32;
    let src_chunks = src[..groups * 96].as_chunks::<96>().0;
    let yc = y_out[..done].as_chunks_mut::<32>().0;
    let rgc = rg_out[..done].as_chunks_mut::<32>().0;
    let byc = by_out[..done].as_chunks_mut::<32>().0;

    for (chunk_idx, ((yo, rgo), byo)) in yc.iter_mut().zip(rgc).zip(byc).enumerate() {
        let (s0, s1) = src_chunks[chunk_idx].split_at(64);
        let a = _mm512_loadu_si512(<&[u8; 64]>::try_from(s0).unwrap());
        let b_lo = _mm256_loadu_si256(<&[u8; 32]>::try_from(s1).unwrap());
        let b = _mm512_castsi256_si512(b_lo);

        let c01 = _mm512_permutex2var_epi8(a, idx_c01, b);
        let c2v = _mm512_permutex2var_epi8(a, idx_c2, b);

        // First 16 pixels
        let ch0_0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(c01)));
        let g0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(c01)));
        let ch2_0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(c2v)));
        let (r0, b0) = if IS_BGR {
            (ch2_0, ch0_0)
        } else {
            (ch0_0, ch2_0)
        };

        let s_gam0 = _mm512_add_ps(
            _mm512_add_ps(_mm512_mul_ps(vwr, r0), _mm512_mul_ps(vwg, g0)),
            _mm512_mul_ps(vwb, b0),
        );
        let rg0 = _mm512_sub_ps(r0, g0);
        let by0 = _mm512_sub_ps(b0, s_gam0);
        let q0 = _mm512_add_ps(
            _mm512_mul_ps(vk0, _mm512_mul_ps(rg0, rg0)),
            _mm512_mul_ps(vk2, _mm512_mul_ps(by0, by0)),
        );
        let s_cl0 = _mm512_min_ps(
            _mm512_max_ps(
                _mm512_div_ps(
                    _mm512_add_ps(s_gam0, q0),
                    _mm512_add_ps(one, _mm512_mul_ps(valpha, q0)),
                ),
                v_zero,
            ),
            v_255,
        );
        let (yo0, yo1) = yo.split_at_mut(16);
        let (rgo0, rgo1) = rgo.split_at_mut(16);
        let (byo0, byo1) = byo.split_at_mut(16);
        _mm512_storeu_ps(<&mut [f32; 16]>::try_from(yo0).unwrap(), s_cl0);
        _mm512_storeu_ps(
            <&mut [f32; 16]>::try_from(rgo0).unwrap(),
            _mm512_add_ps(c128, _mm512_mul_ps(s_rg, rg0)),
        );
        _mm512_storeu_ps(
            <&mut [f32; 16]>::try_from(byo0).unwrap(),
            _mm512_add_ps(c128, _mm512_mul_ps(s_by, by0)),
        );

        // Second 16 pixels
        let ch0_1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(c01)));
        let g1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<3>(c01)));
        let ch2_1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(c2v)));
        let (r1, b1) = if IS_BGR {
            (ch2_1, ch0_1)
        } else {
            (ch0_1, ch2_1)
        };

        let s_gam1 = _mm512_add_ps(
            _mm512_add_ps(_mm512_mul_ps(vwr, r1), _mm512_mul_ps(vwg, g1)),
            _mm512_mul_ps(vwb, b1),
        );
        let rg1 = _mm512_sub_ps(r1, g1);
        let by1 = _mm512_sub_ps(b1, s_gam1);
        let q1 = _mm512_add_ps(
            _mm512_mul_ps(vk0, _mm512_mul_ps(rg1, rg1)),
            _mm512_mul_ps(vk2, _mm512_mul_ps(by1, by1)),
        );
        let s_cl1 = _mm512_min_ps(
            _mm512_max_ps(
                _mm512_div_ps(
                    _mm512_add_ps(s_gam1, q1),
                    _mm512_add_ps(one, _mm512_mul_ps(valpha, q1)),
                ),
                v_zero,
            ),
            v_255,
        );
        _mm512_storeu_ps(<&mut [f32; 16]>::try_from(yo1).unwrap(), s_cl1);
        _mm512_storeu_ps(
            <&mut [f32; 16]>::try_from(rgo1).unwrap(),
            _mm512_add_ps(c128, _mm512_mul_ps(s_rg, rg1)),
        );
        _mm512_storeu_ps(
            <&mut [f32; 16]>::try_from(byo1).unwrap(),
            _mm512_add_ps(c128, _mm512_mul_ps(s_by, by1)),
        );
    }
    done
}

/// AVX-512 V4: 16 RGBA4/BGRA4 pixels per iteration via single 64-byte load + shift/mask.
#[cfg(target_arch = "x86_64")]
#[arcane(import_intrinsics)]
fn rgb4_u8_row_to_qybr_v4<const IS_BGR: bool>(
    _t: X64V4Token,
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
    width: usize,
) -> usize {
    let groups = width / 16;
    if groups == 0 {
        return 0;
    }

    let vwr = _mm512_set1_ps(WR);
    let vwg = _mm512_set1_ps(WG);
    let vwb = _mm512_set1_ps(WB);
    let vk0 = _mm512_set1_ps(K0_255);
    let vk2 = _mm512_set1_ps(K2_255);
    let valpha = _mm512_set1_ps(ALPHA_255);
    let one = _mm512_set1_ps(1.0);
    let c128 = _mm512_set1_ps(128.0);
    let s_rg = _mm512_set1_ps(FWD_RG_SCALE);
    let s_by = _mm512_set1_ps(FWD_BY_SCALE);
    let mask_ff = _mm512_set1_epi32(0xFF);
    let v_zero = _mm512_setzero_ps();
    let v_255 = _mm512_set1_ps(255.0);

    let done = groups * 16;
    let src_chunks = src[..groups * 64].as_chunks::<64>().0;
    let yc = y_out[..done].as_chunks_mut::<16>().0;
    let rgc = rg_out[..done].as_chunks_mut::<16>().0;
    let byc = by_out[..done].as_chunks_mut::<16>().0;

    for (chunk_idx, ((yo, rgo), byo)) in yc.iter_mut().zip(rgc).zip(byc).enumerate() {
        let px = _mm512_loadu_si512(&src_chunks[chunk_idx]);
        let ch0 = _mm512_cvtepi32_ps(_mm512_and_si512(px, mask_ff));
        let g = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32::<8>(px), mask_ff));
        let ch2 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32::<16>(px), mask_ff));
        let (r, b) = if IS_BGR { (ch2, ch0) } else { (ch0, ch2) };

        let s_gam = _mm512_add_ps(
            _mm512_add_ps(_mm512_mul_ps(vwr, r), _mm512_mul_ps(vwg, g)),
            _mm512_mul_ps(vwb, b),
        );
        let rg = _mm512_sub_ps(r, g);
        let by = _mm512_sub_ps(b, s_gam);
        let q = _mm512_add_ps(
            _mm512_mul_ps(vk0, _mm512_mul_ps(rg, rg)),
            _mm512_mul_ps(vk2, _mm512_mul_ps(by, by)),
        );
        let s_cl = _mm512_min_ps(
            _mm512_max_ps(
                _mm512_div_ps(
                    _mm512_add_ps(s_gam, q),
                    _mm512_add_ps(one, _mm512_mul_ps(valpha, q)),
                ),
                v_zero,
            ),
            v_255,
        );
        _mm512_storeu_ps(yo, s_cl);
        _mm512_storeu_ps(rgo, _mm512_add_ps(c128, _mm512_mul_ps(s_rg, rg)));
        _mm512_storeu_ps(byo, _mm512_add_ps(c128, _mm512_mul_ps(s_by, by)));
    }
    done
}

/// AVX2 V3: 16 RGB3/BGR3 pixels per iteration via `pshufb` 48-byte deinterleave.
#[cfg(target_arch = "x86_64")]
#[arcane(import_intrinsics)]
fn rgb3_u8_row_to_qybr_v3<const IS_BGR: bool>(
    _t: X64V3Token,
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
    width: usize,
) -> usize {
    let groups = width / 16;
    if groups == 0 {
        return 0;
    }

    let vwr = _mm256_set1_ps(WR);
    let vwg = _mm256_set1_ps(WG);
    let vwb = _mm256_set1_ps(WB);
    let vk0 = _mm256_set1_ps(K0_255);
    let vk2 = _mm256_set1_ps(K2_255);
    let valpha = _mm256_set1_ps(ALPHA_255);
    let one = _mm256_set1_ps(1.0);
    let c128 = _mm256_set1_ps(128.0);
    let s_rg = _mm256_set1_ps(FWD_RG_SCALE);
    let s_by = _mm256_set1_ps(FWD_BY_SCALE);
    let v_zero = _mm256_setzero_ps();
    let v_255 = _mm256_set1_ps(255.0);

    // 48-byte -> 3x16-byte deinterleave masks (-1 zeros that lane for OR combine)
    let m0_c0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let m1_c0 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
    let m2_c0 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);

    let m0_c1 = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let m1_c1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
    let m2_c1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);

    let m0_c2 = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let m1_c2 = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
    let m2_c2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);

    let done = groups * 16;
    let src_chunks = src[..groups * 48].as_chunks::<48>().0;
    let yc = y_out[..done].as_chunks_mut::<16>().0;
    let rgc = rg_out[..done].as_chunks_mut::<16>().0;
    let byc = by_out[..done].as_chunks_mut::<16>().0;

    for (chunk_idx, ((yo, rgo), byo)) in yc.iter_mut().zip(rgc).zip(byc).enumerate() {
        let s = &src_chunks[chunk_idx];
        let v0 = _mm_loadu_si128(<&[u8; 16]>::try_from(&s[0..16]).unwrap());
        let v1 = _mm_loadu_si128(<&[u8; 16]>::try_from(&s[16..32]).unwrap());
        let v2 = _mm_loadu_si128(<&[u8; 16]>::try_from(&s[32..48]).unwrap());

        let c0_b = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(v0, m0_c0), _mm_shuffle_epi8(v1, m1_c0)),
            _mm_shuffle_epi8(v2, m2_c0),
        );
        let c1_b = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(v0, m0_c1), _mm_shuffle_epi8(v1, m1_c1)),
            _mm_shuffle_epi8(v2, m2_c1),
        );
        let c2_b = _mm_or_si128(
            _mm_or_si128(_mm_shuffle_epi8(v0, m0_c2), _mm_shuffle_epi8(v1, m1_c2)),
            _mm_shuffle_epi8(v2, m2_c2),
        );

        let (r_b, b_b) = if IS_BGR { (c2_b, c0_b) } else { (c0_b, c2_b) };
        let (yo0, yo1) = yo.split_at_mut(8);
        let (rgo0, rgo1) = rgo.split_at_mut(8);
        let (byo0, byo1) = byo.split_at_mut(8);

        // Low 8 pixels
        let r0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r_b));
        let g0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c1_b));
        let b0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b_b));
        let s_gam0 = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(vwr, r0), _mm256_mul_ps(vwg, g0)),
            _mm256_mul_ps(vwb, b0),
        );
        let rg0 = _mm256_sub_ps(r0, g0);
        let by0 = _mm256_sub_ps(b0, s_gam0);
        let q0 = _mm256_add_ps(
            _mm256_mul_ps(vk0, _mm256_mul_ps(rg0, rg0)),
            _mm256_mul_ps(vk2, _mm256_mul_ps(by0, by0)),
        );
        let s_cl0 = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_div_ps(
                    _mm256_add_ps(s_gam0, q0),
                    _mm256_add_ps(one, _mm256_mul_ps(valpha, q0)),
                ),
                v_zero,
            ),
            v_255,
        );
        _mm256_storeu_ps(<&mut [f32; 8]>::try_from(yo0).unwrap(), s_cl0);
        _mm256_storeu_ps(
            <&mut [f32; 8]>::try_from(rgo0).unwrap(),
            _mm256_add_ps(c128, _mm256_mul_ps(s_rg, rg0)),
        );
        _mm256_storeu_ps(
            <&mut [f32; 8]>::try_from(byo0).unwrap(),
            _mm256_add_ps(c128, _mm256_mul_ps(s_by, by0)),
        );

        // High 8 pixels
        let r1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(r_b)));
        let g1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(c1_b)));
        let b1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(b_b)));
        let s_gam1 = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(vwr, r1), _mm256_mul_ps(vwg, g1)),
            _mm256_mul_ps(vwb, b1),
        );
        let rg1 = _mm256_sub_ps(r1, g1);
        let by1 = _mm256_sub_ps(b1, s_gam1);
        let q1 = _mm256_add_ps(
            _mm256_mul_ps(vk0, _mm256_mul_ps(rg1, rg1)),
            _mm256_mul_ps(vk2, _mm256_mul_ps(by1, by1)),
        );
        let s_cl1 = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_div_ps(
                    _mm256_add_ps(s_gam1, q1),
                    _mm256_add_ps(one, _mm256_mul_ps(valpha, q1)),
                ),
                v_zero,
            ),
            v_255,
        );
        _mm256_storeu_ps(<&mut [f32; 8]>::try_from(yo1).unwrap(), s_cl1);
        _mm256_storeu_ps(
            <&mut [f32; 8]>::try_from(rgo1).unwrap(),
            _mm256_add_ps(c128, _mm256_mul_ps(s_rg, rg1)),
        );
        _mm256_storeu_ps(
            <&mut [f32; 8]>::try_from(byo1).unwrap(),
            _mm256_add_ps(c128, _mm256_mul_ps(s_by, by1)),
        );
    }
    done
}

/// AVX2 V3: 8 RGBA4/BGRA4 pixels per iteration via single 32-byte load + shift/mask.
#[cfg(target_arch = "x86_64")]
#[arcane(import_intrinsics)]
fn rgb4_u8_row_to_qybr_v3<const IS_BGR: bool>(
    _t: X64V3Token,
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
    width: usize,
) -> usize {
    let groups = width / 8;
    if groups == 0 {
        return 0;
    }

    let vwr = _mm256_set1_ps(WR);
    let vwg = _mm256_set1_ps(WG);
    let vwb = _mm256_set1_ps(WB);
    let vk0 = _mm256_set1_ps(K0_255);
    let vk2 = _mm256_set1_ps(K2_255);
    let valpha = _mm256_set1_ps(ALPHA_255);
    let one = _mm256_set1_ps(1.0);
    let c128 = _mm256_set1_ps(128.0);
    let s_rg = _mm256_set1_ps(FWD_RG_SCALE);
    let s_by = _mm256_set1_ps(FWD_BY_SCALE);
    let mask_ff = _mm256_set1_epi32(0xFF);
    let v_zero = _mm256_setzero_ps();
    let v_255 = _mm256_set1_ps(255.0);

    let done = groups * 8;
    let src_chunks = src[..groups * 32].as_chunks::<32>().0;
    let yc = y_out[..done].as_chunks_mut::<8>().0;
    let rgc = rg_out[..done].as_chunks_mut::<8>().0;
    let byc = by_out[..done].as_chunks_mut::<8>().0;

    for (chunk_idx, ((yo, rgo), byo)) in yc.iter_mut().zip(rgc).zip(byc).enumerate() {
        let px = _mm256_loadu_si256(&src_chunks[chunk_idx]);
        let ch0 = _mm256_cvtepi32_ps(_mm256_and_si256(px, mask_ff));
        let g = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<8>(px), mask_ff));
        let ch2 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<16>(px), mask_ff));
        let (r, b) = if IS_BGR { (ch2, ch0) } else { (ch0, ch2) };

        let s_gam = _mm256_add_ps(
            _mm256_add_ps(_mm256_mul_ps(vwr, r), _mm256_mul_ps(vwg, g)),
            _mm256_mul_ps(vwb, b),
        );
        let rg = _mm256_sub_ps(r, g);
        let by = _mm256_sub_ps(b, s_gam);
        let q = _mm256_add_ps(
            _mm256_mul_ps(vk0, _mm256_mul_ps(rg, rg)),
            _mm256_mul_ps(vk2, _mm256_mul_ps(by, by)),
        );
        let s_cl = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_div_ps(
                    _mm256_add_ps(s_gam, q),
                    _mm256_add_ps(one, _mm256_mul_ps(valpha, q)),
                ),
                v_zero,
            ),
            v_255,
        );
        _mm256_storeu_ps(yo, s_cl);
        _mm256_storeu_ps(rgo, _mm256_add_ps(c128, _mm256_mul_ps(s_rg, rg)));
        _mm256_storeu_ps(byo, _mm256_add_ps(c128, _mm256_mul_ps(s_by, by)));
    }
    done
}

#[magetypes(v3, neon, wasm128, scalar)]
fn rgb_u8_row_to_qybr_impl(
    token: Token,
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
    bpp: usize,
    is_bgr: bool,
) {
    #[allow(non_camel_case_types)]
    type f32x8 = GenericF32x8<Token>;

    let width = y_out.len();
    let vwr = f32x8::splat_t(token, WR);
    let vwg = f32x8::splat_t(token, WG);
    let vwb = f32x8::splat_t(token, WB);
    let vk0 = f32x8::splat_t(token, K0_255);
    let vk2 = f32x8::splat_t(token, K2_255);
    let valpha = f32x8::splat_t(token, ALPHA_255);
    let one = f32x8::splat_t(token, 1.0);
    let c128 = f32x8::splat_t(token, 128.0);
    let s_rg = f32x8::splat_t(token, FWD_RG_SCALE);
    let s_by = f32x8::splat_t(token, FWD_BY_SCALE);
    let v_zero = f32x8::splat_t(token, 0.0);
    let v_255 = f32x8::splat_t(token, 255.0);

    let (r_off, b_off) = if is_bgr {
        (2usize, 0usize)
    } else {
        (0usize, 2usize)
    };

    let (yc, yr) = y_out.as_chunks_mut::<8>();
    let (rgc, rgr) = rg_out.as_chunks_mut::<8>();
    let (byc, byr) = by_out.as_chunks_mut::<8>();

    for (chunk_idx, ((yo, rgo), byo)) in yc.iter_mut().zip(rgc).zip(byc).enumerate() {
        let base = chunk_idx * 8 * bpp;
        let mut r_arr = [0.0f32; 8];
        let mut g_arr = [0.0f32; 8];
        let mut b_arr = [0.0f32; 8];
        if bpp == 3 {
            let chunk = &src[base..base + 24];
            for i in 0..8 {
                let p = i * 3;
                r_arr[i] = chunk[p + r_off] as f32;
                g_arr[i] = chunk[p + 1] as f32;
                b_arr[i] = chunk[p + b_off] as f32;
            }
        } else {
            let chunk = &src[base..base + 32];
            for i in 0..8 {
                let p = i * 4;
                r_arr[i] = chunk[p + r_off] as f32;
                g_arr[i] = chunk[p + 1] as f32;
                b_arr[i] = chunk[p + b_off] as f32;
            }
        }
        let r = f32x8::from_array_t(token, r_arr);
        let g = f32x8::from_array_t(token, g_arr);
        let b = f32x8::from_array_t(token, b_arr);
        let s_gam = (vwr * r + vwg * g) + vwb * b;
        let rg = r - g;
        let by = b - s_gam;
        let q = vk0 * (rg * rg) + vk2 * (by * by);
        let s_cl = ((s_gam + q) / (one + valpha * q)).clamp(v_zero, v_255);
        s_cl.store(yo);
        (c128 + s_rg * rg).store(rgo);
        (c128 + s_by * by).store(byo);
    }

    let tail_start = width / 8 * 8;
    for (i, ((yo, rgo), byo)) in yr.iter_mut().zip(rgr).zip(byr).enumerate() {
        let p = (tail_start + i) * bpp;
        let (y, rg, by) = srgb_255_to_qybr(
            src[p + r_off] as f32,
            src[p + 1] as f32,
            src[p + b_off] as f32,
        );
        *yo = y;
        *rgo = rg;
        *byo = by;
    }
}

#[cfg(target_arch = "x86_64")]
#[arcane]
fn srgb_f32_to_qybr_v4(token: X64V4Token, p0: &mut [f32], p1: &mut [f32], p2: &mut [f32]) -> usize {
    use magetypes::simd::generic::f32x16;

    let n = p0.len().min(p1.len()).min(p2.len());
    let done = n / 16 * 16;
    let vwr = f32x16::splat_t(token, WR);
    let vwg = f32x16::splat_t(token, WG);
    let vwb = f32x16::splat_t(token, WB);
    let vk0 = f32x16::splat_t(token, K0_255);
    let vk2 = f32x16::splat_t(token, K2_255);
    let valpha = f32x16::splat_t(token, ALPHA_255);
    let one = f32x16::splat_t(token, 1.0);
    let c128 = f32x16::splat_t(token, 128.0);
    let s_rg = f32x16::splat_t(token, FWD_RG_SCALE);
    let s_by = f32x16::splat_t(token, FWD_BY_SCALE);

    let (c0, _) = p0[..done].as_chunks_mut::<16>();
    let (c1, _) = p1[..done].as_chunks_mut::<16>();
    let (c2, _) = p2[..done].as_chunks_mut::<16>();
    for ((a, b), c) in c0.iter_mut().zip(c1).zip(c2) {
        let r = f32x16::load_t(token, a);
        let g = f32x16::load_t(token, b);
        let bl = f32x16::load_t(token, c);
        let s_gam = (vwr * r + vwg * g) + vwb * bl;
        let rg = r - g;
        let by = bl - s_gam;
        let q = vk0 * (rg * rg) + vk2 * (by * by);
        let s_cl = (s_gam + q) / (one + valpha * q);
        s_cl.store(a);
        (c128 + s_rg * rg).store(b);
        (c128 + s_by * by).store(c);
    }
    done
}

#[magetypes(v3, neon, wasm128, scalar)]
fn srgb_f32_to_qybr_impl(token: Token, p0: &mut [f32], p1: &mut [f32], p2: &mut [f32]) {
    #[allow(non_camel_case_types)]
    type f32x8 = GenericF32x8<Token>;

    let n = p0.len().min(p1.len()).min(p2.len());
    let vwr = f32x8::splat_t(token, WR);
    let vwg = f32x8::splat_t(token, WG);
    let vwb = f32x8::splat_t(token, WB);
    let vk0 = f32x8::splat_t(token, K0_255);
    let vk2 = f32x8::splat_t(token, K2_255);
    let valpha = f32x8::splat_t(token, ALPHA_255);
    let one = f32x8::splat_t(token, 1.0);
    let c128 = f32x8::splat_t(token, 128.0);
    let s_rg = f32x8::splat_t(token, FWD_RG_SCALE);
    let s_by = f32x8::splat_t(token, FWD_BY_SCALE);

    let (c0, r0) = p0[..n].as_chunks_mut::<8>();
    let (c1, r1) = p1[..n].as_chunks_mut::<8>();
    let (c2, r2) = p2[..n].as_chunks_mut::<8>();
    for ((a, b), c) in c0.iter_mut().zip(c1).zip(c2) {
        let r = f32x8::load_t(token, a);
        let g = f32x8::load_t(token, b);
        let bl = f32x8::load_t(token, c);
        let s_gam = (vwr * r + vwg * g) + vwb * bl;
        let rg = r - g;
        let by = bl - s_gam;
        let q = vk0 * (rg * rg) + vk2 * (by * by);
        let s_cl = (s_gam + q) / (one + valpha * q);
        s_cl.store(a);
        (c128 + s_rg * rg).store(b);
        (c128 + s_by * by).store(c);
    }
    for ((a, b), c) in r0.iter_mut().zip(r1).zip(r2) {
        let (y, rg, by) = srgb_255_to_qybr(*a, *b, *c);
        *a = y;
        *b = rg;
        *c = by;
    }
}

// ============================================================================
// SIMD Inverse (Decoder): i16 IDCT planes -> RGB8 / BGR8 / RGBA8 / BGRA8
// ============================================================================

/// Byte permute table for AVX-512 VBMI (`vpermt2b`) interleaving 32 RGB pixels:
/// byte `n` picks R (`0..32`), G (`32..64`) or B (`64..96`) of pixel `n / 3`.
#[cfg(target_arch = "x86_64")]
static ILV_RGB32: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut n = 0;
    while n < 96 {
        t[n] = ((n % 3) * 32 + n / 3) as u8;
        n += 1;
    }
    t
};

/// Convert one row of level-shifted `i16` QYbr planes (`[Y_cl, Rg, By]` in `[0, 255]`)
/// into packed 3-byte RGB or BGR (`swap_rb = true`).
///
/// Bit-identical across AVX-512 V4x, AVX2 V3, NEON, WASM128, and scalar.
pub fn qybr_planes_i16_to_rgb_u8(
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
    swap_rb: bool,
) {
    let n = c0.len();
    debug_assert!(c1.len() >= n && c2.len() >= n);
    debug_assert!(out.len() >= n * 3);

    #[cfg(target_arch = "x86_64")]
    let mut done = if let Some(t) = X64V4xToken::summon() {
        if swap_rb {
            qybr_i16_to_rgb3_v4x::<true>(t, c0, c1, c2, out, n)
        } else {
            qybr_i16_to_rgb3_v4x::<false>(t, c0, c1, c2, out, n)
        }
    } else {
        0
    };
    #[cfg(target_arch = "x86_64")]
    if n - done >= 16
        && let Some(t) = X64V3Token::summon()
    {
        done += if swap_rb {
            qybr_i16_to_rgb3_v3::<true>(
                t,
                &c0[done..n],
                &c1[done..n],
                &c2[done..n],
                &mut out[done * 3..n * 3],
                n - done,
            )
        } else {
            qybr_i16_to_rgb3_v3::<false>(
                t,
                &c0[done..n],
                &c1[done..n],
                &c2[done..n],
                &mut out[done * 3..n * 3],
                n - done,
            )
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;

    if done < n {
        if swap_rb {
            incant!(
                qybr_i16_to_bgr3_impl(
                    &c0[done..n],
                    &c1[done..n],
                    &c2[done..n],
                    &mut out[done * 3..n * 3]
                ),
                [v3, neon, wasm128, scalar]
            );
        } else {
            incant!(
                qybr_i16_to_rgb3_impl(
                    &c0[done..n],
                    &c1[done..n],
                    &c2[done..n],
                    &mut out[done * 3..n * 3]
                ),
                [v3, neon, wasm128, scalar]
            );
        }
    }
}

/// Convert one row of level-shifted `i16` QYbr planes (`[Y_cl, Rg, By]`)
/// into packed 4-byte RGBX (`swap_rb = false`) or BGRX (`swap_rb = true`), alpha = 255.
///
/// Bit-identical across AVX-512 V4x, AVX2 V3, NEON, WASM128, and scalar.
pub fn qybr_planes_i16_to_xrgba_u8(
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
    swap_rb: bool,
) {
    let n = c0.len();
    debug_assert!(c1.len() >= n && c2.len() >= n);
    debug_assert!(out.len() >= n * 4);

    #[cfg(target_arch = "x86_64")]
    let mut done = if let Some(t) = X64V4Token::summon() {
        if swap_rb {
            qybr_i16_to_rgb4_v4::<true>(t, c0, c1, c2, out, n)
        } else {
            qybr_i16_to_rgb4_v4::<false>(t, c0, c1, c2, out, n)
        }
    } else {
        0
    };
    #[cfg(target_arch = "x86_64")]
    if n - done >= 16
        && let Some(t) = X64V3Token::summon()
    {
        done += if swap_rb {
            qybr_i16_to_rgb4_v3::<true>(
                t,
                &c0[done..n],
                &c1[done..n],
                &c2[done..n],
                &mut out[done * 4..n * 4],
                n - done,
            )
        } else {
            qybr_i16_to_rgb4_v3::<false>(
                t,
                &c0[done..n],
                &c1[done..n],
                &c2[done..n],
                &mut out[done * 4..n * 4],
                n - done,
            )
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;

    if done < n {
        if swap_rb {
            incant!(
                qybr_i16_to_bgr4_impl(
                    &c0[done..n],
                    &c1[done..n],
                    &c2[done..n],
                    &mut out[done * 4..n * 4]
                ),
                [v3, neon, wasm128, scalar]
            );
        } else {
            incant!(
                qybr_i16_to_rgb4_impl(
                    &c0[done..n],
                    &c1[done..n],
                    &c2[done..n],
                    &mut out[done * 4..n * 4]
                ),
                [v3, neon, wasm128, scalar]
            );
        }
    }
}

/// AVX-512 V4x (BW + VBMI): 32 pixels per iteration, direct i16 -> f32 -> u8
/// with two `vpermt2b` RGB interleaves. Zero FMA, exact banker's rounding.
#[cfg(target_arch = "x86_64")]
#[arcane(import_intrinsics)]
fn qybr_i16_to_rgb3_v4x<const SWAP_RB: bool>(
    _t: X64V4xToken,
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
    n: usize,
) -> usize {
    let groups = n / 32;
    if groups == 0 {
        return 0;
    }

    let min_q3 = _mm256_set1_epi16(Q3_MIN);
    let max_q3 = _mm256_set1_epi16(Q3_MAX);
    let add_1024 = _mm256_set1_epi16(1024);

    let q3_scale = _mm512_set1_ps(Q3_SCALE);
    let inv_rg = _mm512_set1_ps(INV_RG_SCALE_Q3);
    let inv_by = _mm512_set1_ps(INV_BY_SCALE_Q3);
    let k0 = _mm512_set1_ps(K0_255);
    let k2 = _mm512_set1_ps(K2_255);
    let alpha = _mm512_set1_ps(ALPHA_255);
    let one = _mm512_set1_ps(1.0);
    let g1 = _mm512_set1_ps(G1);
    let g2 = _mm512_set1_ps(G2);
    let zero_f = _mm512_setzero_ps();
    let max255_f = _mm512_set1_ps(255.0);

    let ilv0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV_RGB32[..64]).unwrap());
    let ilv1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV_RGB32[64..]).unwrap());

    let c0_chunks = c0[..groups * 32].as_chunks::<32>().0;
    let c1_chunks = c1[..groups * 32].as_chunks::<32>().0;
    let c2_chunks = c2[..groups * 32].as_chunks::<32>().0;
    let out_chunks = out[..groups * 96].as_chunks_mut::<96>().0;

    for (g_idx, dst) in out_chunks.iter_mut().enumerate() {
        let (a0, a1) = c0_chunks[g_idx].split_at(16);
        let (b0, b1) = c1_chunks[g_idx].split_at(16);
        let (d0, d1) = c2_chunks[g_idx].split_at(16);

        // First 16 pixels
        let y_i0 = _mm256_add_epi16(
            _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(<&[i16; 16]>::try_from(a0).unwrap()),
                    min_q3,
                ),
                max_q3,
            ),
            add_1024,
        );
        let rg_i0 = _mm256_min_epi16(
            _mm256_max_epi16(
                _mm256_loadu_si256(<&[i16; 16]>::try_from(b0).unwrap()),
                min_q3,
            ),
            max_q3,
        );
        let by_i0 = _mm256_min_epi16(
            _mm256_max_epi16(
                _mm256_loadu_si256(<&[i16; 16]>::try_from(d0).unwrap()),
                min_q3,
            ),
            max_q3,
        );

        let s_cl0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(y_i0)), q3_scale);
        let rg0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(rg_i0)), inv_rg);
        let by0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(by_i0)), inv_by);
        let q0 = _mm512_add_ps(
            _mm512_mul_ps(k0, _mm512_mul_ps(rg0, rg0)),
            _mm512_mul_ps(k2, _mm512_mul_ps(by0, by0)),
        );
        let s_gam0 = _mm512_sub_ps(
            s_cl0,
            _mm512_mul_ps(q0, _mm512_sub_ps(one, _mm512_mul_ps(alpha, s_cl0))),
        );
        let bv0 = _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(s_gam0, by0), zero_f), max255_f);
        let gv0_raw = _mm512_sub_ps(
            _mm512_sub_ps(s_gam0, _mm512_mul_ps(g1, rg0)),
            _mm512_mul_ps(g2, by0),
        );
        let rv0 = _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(gv0_raw, rg0), zero_f), max255_f);
        let gv0 = _mm512_min_ps(_mm512_max_ps(gv0_raw, zero_f), max255_f);

        // Second 16 pixels
        let y_i1 = _mm256_add_epi16(
            _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(<&[i16; 16]>::try_from(a1).unwrap()),
                    min_q3,
                ),
                max_q3,
            ),
            add_1024,
        );
        let rg_i1 = _mm256_min_epi16(
            _mm256_max_epi16(
                _mm256_loadu_si256(<&[i16; 16]>::try_from(b1).unwrap()),
                min_q3,
            ),
            max_q3,
        );
        let by_i1 = _mm256_min_epi16(
            _mm256_max_epi16(
                _mm256_loadu_si256(<&[i16; 16]>::try_from(d1).unwrap()),
                min_q3,
            ),
            max_q3,
        );

        let s_cl1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(y_i1)), q3_scale);
        let rg1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(rg_i1)), inv_rg);
        let by1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(by_i1)), inv_by);
        let q1 = _mm512_add_ps(
            _mm512_mul_ps(k0, _mm512_mul_ps(rg1, rg1)),
            _mm512_mul_ps(k2, _mm512_mul_ps(by1, by1)),
        );
        let s_gam1 = _mm512_sub_ps(
            s_cl1,
            _mm512_mul_ps(q1, _mm512_sub_ps(one, _mm512_mul_ps(alpha, s_cl1))),
        );
        let bv1 = _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(s_gam1, by1), zero_f), max255_f);
        let gv1_raw = _mm512_sub_ps(
            _mm512_sub_ps(s_gam1, _mm512_mul_ps(g1, rg1)),
            _mm512_mul_ps(g2, by1),
        );
        let rv1 = _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(gv1_raw, rg1), zero_f), max255_f);
        let gv1 = _mm512_min_ps(_mm512_max_ps(gv1_raw, zero_f), max255_f);

        let (ch0_lo, ch0_hi, ch2_lo, ch2_hi) = if SWAP_RB {
            (bv0, bv1, rv0, rv1)
        } else {
            (rv0, rv1, bv0, bv1)
        };

        let p0_lo = _mm512_cvtusepi32_epi8(_mm512_cvt_roundps_epi32::<
            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
        >(ch0_lo));
        let p0_hi = _mm512_cvtusepi32_epi8(_mm512_cvt_roundps_epi32::<
            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
        >(ch0_hi));
        let p1_lo = _mm512_cvtusepi32_epi8(_mm512_cvt_roundps_epi32::<
            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
        >(gv0));
        let p1_hi = _mm512_cvtusepi32_epi8(_mm512_cvt_roundps_epi32::<
            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
        >(gv1));
        let p2_lo = _mm512_cvtusepi32_epi8(_mm512_cvt_roundps_epi32::<
            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
        >(ch2_lo));
        let p2_hi = _mm512_cvtusepi32_epi8(_mm512_cvt_roundps_epi32::<
            { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
        >(ch2_hi));

        let r256 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(p0_lo), p0_hi);
        let g256 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(p1_lo), p1_hi);
        let b256 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(p2_lo), p2_hi);

        let rg512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(r256), g256);
        let b512 = _mm512_castsi256_si512(b256);
        let o0 = _mm512_permutex2var_epi8(rg512, ilv0, b512);
        let o1 = _mm512_permutex2var_epi8(rg512, ilv1, b512);
        let (h0, h1) = dst.split_at_mut(64);
        _mm512_storeu_si512(<&mut [u8; 64]>::try_from(h0).unwrap(), o0);
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(h1).unwrap(),
            _mm512_castsi512_si256(o1),
        );
    }
    groups * 32
}

/// AVX-512 V4: 16 pixels per iteration directly into packed RGBA8 / BGRA8 (alpha = 255).
#[cfg(target_arch = "x86_64")]
#[arcane(import_intrinsics)]
fn qybr_i16_to_rgb4_v4<const SWAP_RB: bool>(
    _t: X64V4Token,
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
    n: usize,
) -> usize {
    let groups = n / 16;
    if groups == 0 {
        return 0;
    }

    let min_q3 = _mm256_set1_epi16(Q3_MIN);
    let max_q3 = _mm256_set1_epi16(Q3_MAX);
    let add_1024 = _mm256_set1_epi16(1024);

    let q3_scale = _mm512_set1_ps(Q3_SCALE);
    let inv_rg = _mm512_set1_ps(INV_RG_SCALE_Q3);
    let inv_by = _mm512_set1_ps(INV_BY_SCALE_Q3);
    let k0 = _mm512_set1_ps(K0_255);
    let k2 = _mm512_set1_ps(K2_255);
    let alpha = _mm512_set1_ps(ALPHA_255);
    let one = _mm512_set1_ps(1.0);
    let g1 = _mm512_set1_ps(G1);
    let g2 = _mm512_set1_ps(G2);
    let zero_f = _mm512_setzero_ps();
    let max255_f = _mm512_set1_ps(255.0);
    let alpha_ff = _mm512_set1_epi32(0xff00_0000u32 as i32);

    let c0_chunks = c0[..groups * 16].as_chunks::<16>().0;
    let c1_chunks = c1[..groups * 16].as_chunks::<16>().0;
    let c2_chunks = c2[..groups * 16].as_chunks::<16>().0;
    let out_chunks = out[..groups * 64].as_chunks_mut::<64>().0;

    for (g_idx, dst) in out_chunks.iter_mut().enumerate() {
        let y_i = _mm256_add_epi16(
            _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(&c0_chunks[g_idx]), min_q3),
                max_q3,
            ),
            add_1024,
        );
        let rg_i = _mm256_min_epi16(
            _mm256_max_epi16(_mm256_loadu_si256(&c1_chunks[g_idx]), min_q3),
            max_q3,
        );
        let by_i = _mm256_min_epi16(
            _mm256_max_epi16(_mm256_loadu_si256(&c2_chunks[g_idx]), min_q3),
            max_q3,
        );

        let s_cl = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(y_i)), q3_scale);
        let rg = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(rg_i)), inv_rg);
        let by = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(by_i)), inv_by);
        let q = _mm512_add_ps(
            _mm512_mul_ps(k0, _mm512_mul_ps(rg, rg)),
            _mm512_mul_ps(k2, _mm512_mul_ps(by, by)),
        );
        let s_gam = _mm512_sub_ps(
            s_cl,
            _mm512_mul_ps(q, _mm512_sub_ps(one, _mm512_mul_ps(alpha, s_cl))),
        );
        let bv = _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(s_gam, by), zero_f), max255_f);
        let gv_raw = _mm512_sub_ps(
            _mm512_sub_ps(s_gam, _mm512_mul_ps(g1, rg)),
            _mm512_mul_ps(g2, by),
        );
        let rv = _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(gv_raw, rg), zero_f), max255_f);
        let gv = _mm512_min_ps(_mm512_max_ps(gv_raw, zero_f), max255_f);

        let (ch0, ch2) = if SWAP_RB { (bv, rv) } else { (rv, bv) };
        let i0 = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(ch0);
        let i1 = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(gv);
        let i2 = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(ch2);
        // Pack 4 bytes per lane: ch0 | (ch1 << 8) | (ch2 << 16) | (255 << 24)
        let packed = _mm512_or_si512(
            _mm512_or_si512(i0, _mm512_slli_epi32::<8>(i1)),
            _mm512_or_si512(_mm512_slli_epi32::<16>(i2), alpha_ff),
        );
        _mm512_storeu_si512(dst, packed);
    }
    groups * 16
}

/// AVX2 V3: 16 pixels per iteration, direct i16 -> f32 -> u8 with 128-bit `pshufb` RGB3 interleave.
/// Zero FMA, exact banker's rounding (bit-identical to scalar and AVX-512 V4x).
#[cfg(target_arch = "x86_64")]
#[arcane(import_intrinsics)]
fn qybr_i16_to_rgb3_v3<const SWAP_RB: bool>(
    _t: X64V3Token,
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
    n: usize,
) -> usize {
    let groups = n / 16;
    if groups == 0 {
        return 0;
    }

    let z16 = _mm256_setzero_si256();
    let min_q3 = _mm256_set1_epi16(Q3_MIN);
    let max_q3 = _mm256_set1_epi16(Q3_MAX);
    let add_1024 = _mm256_set1_epi16(1024);

    let q3_scale = _mm256_set1_ps(Q3_SCALE);
    let inv_rg = _mm256_set1_ps(INV_RG_SCALE_Q3);
    let inv_by = _mm256_set1_ps(INV_BY_SCALE_Q3);
    let k0 = _mm256_set1_ps(K0_255);
    let k2 = _mm256_set1_ps(K2_255);
    let alpha = _mm256_set1_ps(ALPHA_255);
    let one = _mm256_set1_ps(1.0);
    let g1 = _mm256_set1_ps(G1);
    let g2 = _mm256_set1_ps(G2);
    let zero_f = _mm256_setzero_ps();
    let max255_f = _mm256_set1_ps(255.0);

    // 16-pixel planar u8 -> interleaved RGB3 (48 bytes) shuffle & blend masks
    let sh_0 = _mm_setr_epi8(0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15, 10, 5);
    let sh_1 = _mm_setr_epi8(5, 0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15, 10);
    let sh_2 = _mm_setr_epi8(10, 5, 0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15);
    let m0 = _mm_setr_epi8(0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0);
    let m1 = _mm_setr_epi8(0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0);

    let c0_chunks = c0[..groups * 16].as_chunks::<16>().0;
    let c1_chunks = c1[..groups * 16].as_chunks::<16>().0;
    let c2_chunks = c2[..groups * 16].as_chunks::<16>().0;
    let out_chunks = out[..groups * 48].as_chunks_mut::<48>().0;

    for (g_idx, dst) in out_chunks.iter_mut().enumerate() {
        let y_i = _mm256_add_epi16(
            _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(&c0_chunks[g_idx]), min_q3),
                max_q3,
            ),
            add_1024,
        );
        let rg_i = _mm256_min_epi16(
            _mm256_max_epi16(_mm256_loadu_si256(&c1_chunks[g_idx]), min_q3),
            max_q3,
        );
        let by_i = _mm256_min_epi16(
            _mm256_max_epi16(_mm256_loadu_si256(&c2_chunks[g_idx]), min_q3),
            max_q3,
        );

        // Unpack lo=[0..3, 8..11], hi=[4..7, 12..15] so packs_epi32 restores [0..7 | 8..15]
        let rg_sign = _mm256_srai_epi16(rg_i, 15);
        let by_sign = _mm256_srai_epi16(by_i, 15);

        let s_cl_lo = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_unpacklo_epi16(y_i, z16)),
            q3_scale,
        );
        let rg_lo = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_unpacklo_epi16(rg_i, rg_sign)),
            inv_rg,
        );
        let by_lo = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_unpacklo_epi16(by_i, by_sign)),
            inv_by,
        );
        let q_lo = _mm256_add_ps(
            _mm256_mul_ps(k0, _mm256_mul_ps(rg_lo, rg_lo)),
            _mm256_mul_ps(k2, _mm256_mul_ps(by_lo, by_lo)),
        );
        let sg_lo = _mm256_sub_ps(
            s_cl_lo,
            _mm256_mul_ps(q_lo, _mm256_sub_ps(one, _mm256_mul_ps(alpha, s_cl_lo))),
        );
        let b_lo = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_add_ps(sg_lo, by_lo), zero_f),
            max255_f,
        ));
        let g_lo_raw = _mm256_sub_ps(
            _mm256_sub_ps(sg_lo, _mm256_mul_ps(g1, rg_lo)),
            _mm256_mul_ps(g2, by_lo),
        );
        let r_lo = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_add_ps(g_lo_raw, rg_lo), zero_f),
            max255_f,
        ));
        let g_lo = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(g_lo_raw, zero_f), max255_f));

        let s_cl_hi = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_unpackhi_epi16(y_i, z16)),
            q3_scale,
        );
        let rg_hi = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_unpackhi_epi16(rg_i, rg_sign)),
            inv_rg,
        );
        let by_hi = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_unpackhi_epi16(by_i, by_sign)),
            inv_by,
        );
        let q_hi = _mm256_add_ps(
            _mm256_mul_ps(k0, _mm256_mul_ps(rg_hi, rg_hi)),
            _mm256_mul_ps(k2, _mm256_mul_ps(by_hi, by_hi)),
        );
        let sg_hi = _mm256_sub_ps(
            s_cl_hi,
            _mm256_mul_ps(q_hi, _mm256_sub_ps(one, _mm256_mul_ps(alpha, s_cl_hi))),
        );
        let b_hi = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_add_ps(sg_hi, by_hi), zero_f),
            max255_f,
        ));
        let g_hi_raw = _mm256_sub_ps(
            _mm256_sub_ps(sg_hi, _mm256_mul_ps(g1, rg_hi)),
            _mm256_mul_ps(g2, by_hi),
        );
        let r_hi = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_add_ps(g_hi_raw, rg_hi), zero_f),
            max255_f,
        ));
        let g_hi = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(g_hi_raw, zero_f), max255_f));

        let (c0_lo, c0_hi, c2_lo, c2_hi) = if SWAP_RB {
            (b_lo, b_hi, r_lo, r_hi)
        } else {
            (r_lo, r_hi, b_lo, b_hi)
        };

        let c0_8 = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b11_01_10_00>(
            _mm256_packus_epi16(_mm256_packs_epi32(c0_lo, c0_hi), z16),
        ));
        let c1_8 = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b11_01_10_00>(
            _mm256_packus_epi16(_mm256_packs_epi32(g_lo, g_hi), z16),
        ));
        let c2_8 = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b11_01_10_00>(
            _mm256_packus_epi16(_mm256_packs_epi32(c2_lo, c2_hi), z16),
        ));

        let s0 = _mm_shuffle_epi8(c0_8, sh_0);
        let s1 = _mm_shuffle_epi8(c1_8, sh_1);
        let s2 = _mm_shuffle_epi8(c2_8, sh_2);

        let p0 = _mm_blendv_epi8(_mm_blendv_epi8(s0, s1, m0), s2, m1);
        let p1 = _mm_blendv_epi8(_mm_blendv_epi8(s1, s2, m0), s0, m1);
        let p2 = _mm_blendv_epi8(_mm_blendv_epi8(s2, s0, m0), s1, m1);

        _mm_storeu_si128(<&mut [u8; 16]>::try_from(&mut dst[0..16]).unwrap(), p0);
        _mm_storeu_si128(<&mut [u8; 16]>::try_from(&mut dst[16..32]).unwrap(), p1);
        _mm_storeu_si128(<&mut [u8; 16]>::try_from(&mut dst[32..48]).unwrap(), p2);
    }
    groups * 16
}

/// AVX2 V3: 16 pixels per iteration directly into packed RGBA8 / BGRA8 (alpha = 255).
#[cfg(target_arch = "x86_64")]
#[arcane(import_intrinsics)]
fn qybr_i16_to_rgb4_v3<const SWAP_RB: bool>(
    _t: X64V3Token,
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
    n: usize,
) -> usize {
    let groups = n / 16;
    if groups == 0 {
        return 0;
    }

    let min_q3 = _mm256_set1_epi16(Q3_MIN);
    let max_q3 = _mm256_set1_epi16(Q3_MAX);
    let add_1024 = _mm256_set1_epi16(1024);

    let q3_scale = _mm256_set1_ps(Q3_SCALE);
    let inv_rg = _mm256_set1_ps(INV_RG_SCALE_Q3);
    let inv_by = _mm256_set1_ps(INV_BY_SCALE_Q3);
    let k0 = _mm256_set1_ps(K0_255);
    let k2 = _mm256_set1_ps(K2_255);
    let alpha = _mm256_set1_ps(ALPHA_255);
    let one = _mm256_set1_ps(1.0);
    let g1 = _mm256_set1_ps(G1);
    let g2 = _mm256_set1_ps(G2);
    let zero_f = _mm256_setzero_ps();
    let max255_f = _mm256_set1_ps(255.0);
    let alpha_ff = _mm256_set1_epi32(0xff00_0000u32 as i32);

    let c0_chunks = c0[..groups * 16].as_chunks::<16>().0;
    let c1_chunks = c1[..groups * 16].as_chunks::<16>().0;
    let c2_chunks = c2[..groups * 16].as_chunks::<16>().0;
    let out_chunks = out[..groups * 64].as_chunks_mut::<64>().0;

    for (g_idx, dst) in out_chunks.iter_mut().enumerate() {
        let y_i = _mm256_add_epi16(
            _mm256_min_epi16(
                _mm256_max_epi16(_mm256_loadu_si256(&c0_chunks[g_idx]), min_q3),
                max_q3,
            ),
            add_1024,
        );
        let rg_i = _mm256_min_epi16(
            _mm256_max_epi16(_mm256_loadu_si256(&c1_chunks[g_idx]), min_q3),
            max_q3,
        );
        let by_i = _mm256_min_epi16(
            _mm256_max_epi16(_mm256_loadu_si256(&c2_chunks[g_idx]), min_q3),
            max_q3,
        );

        let (d0, d1) = dst.split_at_mut(32);

        // Low 8 pixels
        let s_cl0 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(y_i))),
            q3_scale,
        );
        let rg0 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(rg_i))),
            inv_rg,
        );
        let by0 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(by_i))),
            inv_by,
        );
        let q0 = _mm256_add_ps(
            _mm256_mul_ps(k0, _mm256_mul_ps(rg0, rg0)),
            _mm256_mul_ps(k2, _mm256_mul_ps(by0, by0)),
        );
        let sg0 = _mm256_sub_ps(
            s_cl0,
            _mm256_mul_ps(q0, _mm256_sub_ps(one, _mm256_mul_ps(alpha, s_cl0))),
        );
        let bv0 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_add_ps(sg0, by0), zero_f),
            max255_f,
        ));
        let gv0_raw = _mm256_sub_ps(
            _mm256_sub_ps(sg0, _mm256_mul_ps(g1, rg0)),
            _mm256_mul_ps(g2, by0),
        );
        let rv0 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_add_ps(gv0_raw, rg0), zero_f),
            max255_f,
        ));
        let gv0 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(gv0_raw, zero_f), max255_f));
        let (ch0_0, ch2_0) = if SWAP_RB { (bv0, rv0) } else { (rv0, bv0) };
        let pk0 = _mm256_or_si256(
            _mm256_or_si256(ch0_0, _mm256_slli_epi32::<8>(gv0)),
            _mm256_or_si256(_mm256_slli_epi32::<16>(ch2_0), alpha_ff),
        );
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(d0).unwrap(), pk0);

        // High 8 pixels
        let s_cl1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(y_i))),
            q3_scale,
        );
        let rg1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(rg_i))),
            inv_rg,
        );
        let by1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(by_i))),
            inv_by,
        );
        let q1 = _mm256_add_ps(
            _mm256_mul_ps(k0, _mm256_mul_ps(rg1, rg1)),
            _mm256_mul_ps(k2, _mm256_mul_ps(by1, by1)),
        );
        let sg1 = _mm256_sub_ps(
            s_cl1,
            _mm256_mul_ps(q1, _mm256_sub_ps(one, _mm256_mul_ps(alpha, s_cl1))),
        );
        let bv1 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_add_ps(sg1, by1), zero_f),
            max255_f,
        ));
        let gv1_raw = _mm256_sub_ps(
            _mm256_sub_ps(sg1, _mm256_mul_ps(g1, rg1)),
            _mm256_mul_ps(g2, by1),
        );
        let rv1 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_add_ps(gv1_raw, rg1), zero_f),
            max255_f,
        ));
        let gv1 = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(gv1_raw, zero_f), max255_f));
        let (ch0_1, ch2_1) = if SWAP_RB { (bv1, rv1) } else { (rv1, bv1) };
        let pk1 = _mm256_or_si256(
            _mm256_or_si256(ch0_1, _mm256_slli_epi32::<8>(gv1)),
            _mm256_or_si256(_mm256_slli_epi32::<16>(ch2_1), alpha_ff),
        );
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(d1).unwrap(), pk1);
    }
    groups * 16
}

/// Portable 8-lane SIMD core for `i16` QYbr -> clamped rounded `[i32; 8]` RGB.
#[inline(always)]
fn qybr_i16_x8_core<T: magetypes::simd::backends::F32x8Convert>(
    token: T,
    a: &[i16; 8],
    b: &[i16; 8],
    c: &[i16; 8],
) -> ([i32; 8], [i32; 8], [i32; 8]) {
    #[allow(non_camel_case_types)]
    type f32x8<T> = GenericF32x8<T>;

    let mut y_arr = [0.0f32; 8];
    let mut rg_arr = [0.0f32; 8];
    let mut by_arr = [0.0f32; 8];
    for i in 0..8 {
        y_arr[i] = (a[i].clamp(Q3_MIN, Q3_MAX) + 1024) as f32;
        rg_arr[i] = b[i].clamp(Q3_MIN, Q3_MAX) as f32;
        by_arr[i] = c[i].clamp(Q3_MIN, Q3_MAX) as f32;
    }

    let s_cl = f32x8::<T>::from_array_t(token, y_arr) * f32x8::<T>::splat_t(token, Q3_SCALE);
    let rg = f32x8::<T>::from_array_t(token, rg_arr) * f32x8::<T>::splat_t(token, INV_RG_SCALE_Q3);
    let by = f32x8::<T>::from_array_t(token, by_arr) * f32x8::<T>::splat_t(token, INV_BY_SCALE_Q3);

    let k0 = f32x8::<T>::splat_t(token, K0_255);
    let k2 = f32x8::<T>::splat_t(token, K2_255);
    let alpha = f32x8::<T>::splat_t(token, ALPHA_255);
    let one = f32x8::<T>::splat_t(token, 1.0);
    let g1 = f32x8::<T>::splat_t(token, G1);
    let g2 = f32x8::<T>::splat_t(token, G2);
    let zero = f32x8::<T>::splat_t(token, 0.0);
    let max255 = f32x8::<T>::splat_t(token, 255.0);

    let q = k0 * (rg * rg) + k2 * (by * by);
    let s_gam = s_cl - q * (one - alpha * s_cl);
    let bv = (s_gam + by).clamp(zero, max255);
    let gv_raw = (s_gam - g1 * rg) - g2 * by;
    let rv = (gv_raw + rg).clamp(zero, max255);
    let gv = gv_raw.clamp(zero, max255);

    (
        rv.to_i32_round().to_array(),
        gv.to_i32_round().to_array(),
        bv.to_i32_round().to_array(),
    )
}

#[magetypes(v3, neon, wasm128, scalar)]
fn qybr_i16_to_rgb3_impl(token: Token, c0: &[i16], c1: &[i16], c2: &[i16], out: &mut [u8]) {
    let (a_chunks, a_rem) = c0.as_chunks::<8>();
    let (b_chunks, b_rem) = c1.as_chunks::<8>();
    let (d_chunks, d_rem) = c2.as_chunks::<8>();
    let (o_chunks, o_rem) = out.as_chunks_mut::<24>();
    for (((a, b), d), o) in a_chunks.iter().zip(b_chunks).zip(d_chunks).zip(o_chunks) {
        let (r, g, bl) = qybr_i16_x8_core(token, a, b, d);
        for i in 0..8 {
            o[i * 3] = r[i] as u8;
            o[i * 3 + 1] = g[i] as u8;
            o[i * 3 + 2] = bl[i] as u8;
        }
    }
    for (((&a, &b), &d), o) in a_rem
        .iter()
        .zip(b_rem)
        .zip(d_rem)
        .zip(o_rem.as_chunks_mut::<3>().0)
    {
        *o = qybr_i16_to_rgb_u8(a, b, d);
    }
}

#[magetypes(v3, neon, wasm128, scalar)]
fn qybr_i16_to_bgr3_impl(token: Token, c0: &[i16], c1: &[i16], c2: &[i16], out: &mut [u8]) {
    let (a_chunks, a_rem) = c0.as_chunks::<8>();
    let (b_chunks, b_rem) = c1.as_chunks::<8>();
    let (d_chunks, d_rem) = c2.as_chunks::<8>();
    let (o_chunks, o_rem) = out.as_chunks_mut::<24>();
    for (((a, b), d), o) in a_chunks.iter().zip(b_chunks).zip(d_chunks).zip(o_chunks) {
        let (r, g, bl) = qybr_i16_x8_core(token, a, b, d);
        for i in 0..8 {
            o[i * 3] = bl[i] as u8;
            o[i * 3 + 1] = g[i] as u8;
            o[i * 3 + 2] = r[i] as u8;
        }
    }
    for (((&a, &b), &d), o) in a_rem
        .iter()
        .zip(b_rem)
        .zip(d_rem)
        .zip(o_rem.as_chunks_mut::<3>().0)
    {
        let [r, g, bl] = qybr_i16_to_rgb_u8(a, b, d);
        *o = [bl, g, r];
    }
}

#[magetypes(v3, neon, wasm128, scalar)]
fn qybr_i16_to_rgb4_impl(token: Token, c0: &[i16], c1: &[i16], c2: &[i16], out: &mut [u8]) {
    let (a_chunks, a_rem) = c0.as_chunks::<8>();
    let (b_chunks, b_rem) = c1.as_chunks::<8>();
    let (d_chunks, d_rem) = c2.as_chunks::<8>();
    let (o_chunks, o_rem) = out.as_chunks_mut::<32>();
    for (((a, b), d), o) in a_chunks.iter().zip(b_chunks).zip(d_chunks).zip(o_chunks) {
        let (r, g, bl) = qybr_i16_x8_core(token, a, b, d);
        for i in 0..8 {
            o[i * 4] = r[i] as u8;
            o[i * 4 + 1] = g[i] as u8;
            o[i * 4 + 2] = bl[i] as u8;
            o[i * 4 + 3] = 255;
        }
    }
    for (((&a, &b), &d), o) in a_rem
        .iter()
        .zip(b_rem)
        .zip(d_rem)
        .zip(o_rem.as_chunks_mut::<4>().0)
    {
        let [r, g, bl] = qybr_i16_to_rgb_u8(a, b, d);
        *o = [r, g, bl, 255];
    }
}

#[magetypes(v3, neon, wasm128, scalar)]
fn qybr_i16_to_bgr4_impl(token: Token, c0: &[i16], c1: &[i16], c2: &[i16], out: &mut [u8]) {
    let (a_chunks, a_rem) = c0.as_chunks::<8>();
    let (b_chunks, b_rem) = c1.as_chunks::<8>();
    let (d_chunks, d_rem) = c2.as_chunks::<8>();
    let (o_chunks, o_rem) = out.as_chunks_mut::<32>();
    for (((a, b), d), o) in a_chunks.iter().zip(b_chunks).zip(d_chunks).zip(o_chunks) {
        let (r, g, bl) = qybr_i16_x8_core(token, a, b, d);
        for i in 0..8 {
            o[i * 4] = bl[i] as u8;
            o[i * 4 + 1] = g[i] as u8;
            o[i * 4 + 2] = r[i] as u8;
            o[i * 4 + 3] = 255;
        }
    }
    for (((&a, &b), &d), o) in a_rem
        .iter()
        .zip(b_rem)
        .zip(d_rem)
        .zip(o_rem.as_chunks_mut::<4>().0)
    {
        let [r, g, bl] = qybr_i16_to_rgb_u8(a, b, d);
        *o = [bl, g, r, 255];
    }
}

// ============================================================================
// Float-plane inverse (for f32 output, deblock, dequant_bias, exotic shapes)
// ============================================================================

/// Convert centered `f32` IDCT planes (`[-128, 127]` raw IDCT output) to packed sRGB u8.
pub fn qybr_planes_f32_to_srgb_u8(c0: &[f32], c1: &[f32], c2: &[f32], out: &mut [u8]) {
    let n = c0.len().min(c1.len()).min(c2.len());
    debug_assert!(out.len() >= n * 3);
    incant!(
        qybr_f32_to_srgb_u8_impl(&c0[..n], &c1[..n], &c2[..n], &mut out[..n * 3]),
        [v3, neon, wasm128, scalar]
    );
}

#[magetypes(v3, neon, wasm128, scalar)]
fn qybr_f32_to_srgb_u8_impl(token: Token, c0: &[f32], c1: &[f32], c2: &[f32], out: &mut [u8]) {
    #[allow(non_camel_case_types)]
    type f32x8 = GenericF32x8<Token>;

    let c128 = f32x8::splat_t(token, 128.0);
    let zero = f32x8::splat_t(token, 0.0);
    let max255 = f32x8::splat_t(token, 255.0);
    let inv_rg = f32x8::splat_t(token, INV_RG_SCALE);
    let inv_by = f32x8::splat_t(token, INV_BY_SCALE);
    let k0 = f32x8::splat_t(token, K0_255);
    let k2 = f32x8::splat_t(token, K2_255);
    let alpha = f32x8::splat_t(token, ALPHA_255);
    let one = f32x8::splat_t(token, 1.0);
    let g1 = f32x8::splat_t(token, G1);
    let g2 = f32x8::splat_t(token, G2);

    let (a_chunks, a_rem) = c0.as_chunks::<8>();
    let (b_chunks, b_rem) = c1.as_chunks::<8>();
    let (d_chunks, d_rem) = c2.as_chunks::<8>();
    let (o_chunks, o_rem) = out.as_chunks_mut::<24>();

    for (((a, b), d), o) in a_chunks.iter().zip(b_chunks).zip(d_chunks).zip(o_chunks) {
        let s_cl = (f32x8::load_t(token, a) + c128).clamp(zero, max255);
        let rg = ((f32x8::load_t(token, b) + c128).clamp(zero, max255) - c128) * inv_rg;
        let by = ((f32x8::load_t(token, d) + c128).clamp(zero, max255) - c128) * inv_by;
        let q = k0 * (rg * rg) + k2 * (by * by);
        let s_gam = s_cl - q * (one - alpha * s_cl);
        let bv = (s_gam + by).clamp(zero, max255).to_i32_round().to_array();
        let gv_raw = (s_gam - g1 * rg) - g2 * by;
        let rv = (gv_raw + rg).clamp(zero, max255).to_i32_round().to_array();
        let gv = gv_raw.clamp(zero, max255).to_i32_round().to_array();
        for i in 0..8 {
            o[i * 3] = rv[i] as u8;
            o[i * 3 + 1] = gv[i] as u8;
            o[i * 3 + 2] = bv[i] as u8;
        }
    }

    for (((&a, &b), &d), o) in a_rem
        .iter()
        .zip(b_rem)
        .zip(d_rem)
        .zip(o_rem.as_chunks_mut::<3>().0)
    {
        let (r, g, bl) = qybr_255_to_srgb_clamped(a + 128.0, b + 128.0, d + 128.0);
        o[0] = r.round_ties_even() as u8;
        o[1] = g.round_ties_even() as u8;
        o[2] = bl.round_ties_even() as u8;
    }
}

/// Convert centered `f32` IDCT planes (`[-128, 127]` raw IDCT output) to
/// normalized sRGB `f32` in `[0.0, 1.0]`.
pub fn qybr_planes_f32_to_srgb_f32(c0: &[f32], c1: &[f32], c2: &[f32], out: &mut [f32]) {
    let n = c0.len().min(c1.len()).min(c2.len());
    debug_assert!(out.len() >= n * 3);
    const INV_255: f32 = 1.0 / 255.0;
    for (o, ((&a, &b), &d)) in out[..n * 3]
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(c0[..n].iter().zip(&c1[..n]).zip(&c2[..n]))
    {
        let (r, g, bl) = qybr_255_to_srgb_clamped(a + 128.0, b + 128.0, d + 128.0);
        o[0] = r * INV_255;
        o[1] = g * INV_255;
        o[2] = bl * INV_255;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_grays_roundtrip_exact() {
        for v in 0..=255u8 {
            let (y, rg, by) = srgb_255_to_qybr(v as f32, v as f32, v as f32);
            let y_q3 = ((y - 128.0) * 8.0).round() as i16;
            assert_eq!(y_q3, (i16::from(v) - 128) * 8, "gray {v} Y_cl Q.3 mismatch");
            assert_eq!(rg.round() as i16, 128, "gray {v} Rg not 128");
            assert_eq!(by.round() as i16, 128, "gray {v} By not 128");
            let rgb = qybr_i16_to_rgb_u8(y_q3, 0, 0);
            assert_eq!(rgb, [v, v, v], "gray {v} inverse mismatch");
        }
    }

    #[test]
    fn dense_rgb_roundtrip_accurate() {
        let mut max_err = 0u8;
        for r in (0..=255u8).step_by(5) {
            for g in (0..=255u8).step_by(5) {
                for b in (0..=255u8).step_by(5) {
                    let (y, rg, by) = srgb_255_to_qybr(r as f32, g as f32, b as f32);
                    assert!(
                        (0.0..=255.0).contains(&y)
                            && (0.0..=255.0).contains(&rg)
                            && (0.0..=255.0).contains(&by),
                        "out of [0,255] range for ({r},{g},{b}): ({y},{rg},{by})"
                    );
                    let rec = qybr_i16_to_rgb_u8(
                        ((y - 128.0) * 8.0).round() as i16,
                        ((rg - 128.0) * 8.0).round() as i16,
                        ((by - 128.0) * 8.0).round() as i16,
                    );
                    max_err = max_err
                        .max(r.abs_diff(rec[0]))
                        .max(g.abs_diff(rec[1]))
                        .max(b.abs_diff(rec[2]));
                }
            }
        }
        assert!(
            max_err <= 1,
            "expected Q.3 max roundtrip err <= 1, got {max_err}"
        );
    }

    #[test]
    fn simd_tiers_bit_identical_inverse_and_forward() {
        // Test across non-multiple-of-32 width (97 pixels) including out-of-range Q.3 ringing
        let n = 97usize;
        let mut c0 = vec![0i16; n];
        let mut c1 = vec![0i16; n];
        let mut c2 = vec![0i16; n];
        let mut src_rgb = vec![0u8; n * 3];
        let mut src_rgba = vec![0u8; n * 4];
        for i in 0..n {
            c0[i] = ((i as i32 * 293 - 1500) % 2600 - 1300) as i16;
            c1[i] = ((i as i32 * 587 + 113) % 2600 - 1300) as i16;
            c2[i] = ((i as i32 * 907 + 71) % 2600 - 1300) as i16;
            src_rgb[i * 3] = ((i * 17) % 256) as u8;
            src_rgb[i * 3 + 1] = ((i * 53 + 19) % 256) as u8;
            src_rgb[i * 3 + 2] = ((i * 97 + 41) % 256) as u8;
            src_rgba[i * 4] = src_rgb[i * 3];
            src_rgba[i * 4 + 1] = src_rgb[i * 3 + 1];
            src_rgba[i * 4 + 2] = src_rgb[i * 3 + 2];
            src_rgba[i * 4 + 3] = 255;
        }

        let mut ref_rgb3 = vec![0u8; n * 3];
        let mut ref_bgr3 = vec![0u8; n * 3];
        let mut ref_rgb4 = vec![0u8; n * 4];
        let mut ref_bgr4 = vec![0u8; n * 4];
        for i in 0..n {
            let [r, g, b] = qybr_i16_to_rgb_u8(c0[i], c1[i], c2[i]);
            ref_rgb3[i * 3..i * 3 + 3].copy_from_slice(&[r, g, b]);
            ref_bgr3[i * 3..i * 3 + 3].copy_from_slice(&[b, g, r]);
            ref_rgb4[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, 255]);
            ref_bgr4[i * 4..i * 4 + 4].copy_from_slice(&[b, g, r, 255]);
        }

        let mut ref_y = vec![0.0f32; n];
        let mut ref_rg = vec![0.0f32; n];
        let mut ref_by = vec![0.0f32; n];
        for i in 0..n {
            let (y, rg, by) = srgb_255_to_qybr(
                src_rgb[i * 3] as f32,
                src_rgb[i * 3 + 1] as f32,
                src_rgb[i * 3 + 2] as f32,
            );
            ref_y[i] = y;
            ref_rg[i] = rg;
            ref_by[i] = by;
        }

        let report = archmage::testing::for_each_token_permutation(
            archmage::testing::CompileTimePolicy::Warn,
            |perm| {
                let mut o_rgb3 = vec![0u8; n * 3];
                let mut o_bgr3 = vec![0u8; n * 3];
                let mut o_rgb4 = vec![0u8; n * 4];
                let mut o_bgr4 = vec![0u8; n * 4];
                qybr_planes_i16_to_rgb_u8(&c0, &c1, &c2, &mut o_rgb3, false);
                qybr_planes_i16_to_rgb_u8(&c0, &c1, &c2, &mut o_bgr3, true);
                qybr_planes_i16_to_xrgba_u8(&c0, &c1, &c2, &mut o_rgb4, false);
                qybr_planes_i16_to_xrgba_u8(&c0, &c1, &c2, &mut o_bgr4, true);
                assert_eq!(o_rgb3, ref_rgb3, "rgb3 mismatch on {perm}");
                assert_eq!(o_bgr3, ref_bgr3, "bgr3 mismatch on {perm}");
                assert_eq!(o_rgb4, ref_rgb4, "rgb4 mismatch on {perm}");
                assert_eq!(o_bgr4, ref_bgr4, "bgr4 mismatch on {perm}");

                let mut fy = vec![0.0f32; n];
                let mut frg = vec![0.0f32; n];
                let mut fby = vec![0.0f32; n];
                rgb_u8_row_to_qybr_planes(&src_rgb, &mut fy, &mut frg, &mut fby, n, 3, false);
                for i in 0..n {
                    assert_eq!(fy[i].to_bits(), ref_y[i].to_bits(), "fwd y[{i}] on {perm}");
                    assert_eq!(
                        frg[i].to_bits(),
                        ref_rg[i].to_bits(),
                        "fwd rg[{i}] on {perm}"
                    );
                    assert_eq!(
                        fby[i].to_bits(),
                        ref_by[i].to_bits(),
                        "fwd by[{i}] on {perm}"
                    );
                }
                rgb_u8_row_to_qybr_planes(&src_rgba, &mut fy, &mut frg, &mut fby, n, 4, false);
                for i in 0..n {
                    assert_eq!(
                        fy[i].to_bits(),
                        ref_y[i].to_bits(),
                        "fwd rgba y[{i}] on {perm}"
                    );
                    assert_eq!(
                        frg[i].to_bits(),
                        ref_rg[i].to_bits(),
                        "fwd rgba rg[{i}] on {perm}"
                    );
                    assert_eq!(
                        fby[i].to_bits(),
                        ref_by[i].to_bits(),
                        "fwd rgba by[{i}] on {perm}"
                    );
                }
                let mut src_bgr = vec![0u8; n * 3];
                let mut src_bgra = vec![0u8; n * 4];
                for i in 0..n {
                    src_bgr[i * 3] = src_rgb[i * 3 + 2];
                    src_bgr[i * 3 + 1] = src_rgb[i * 3 + 1];
                    src_bgr[i * 3 + 2] = src_rgb[i * 3];
                    src_bgra[i * 4] = src_rgb[i * 3 + 2];
                    src_bgra[i * 4 + 1] = src_rgb[i * 3 + 1];
                    src_bgra[i * 4 + 2] = src_rgb[i * 3];
                    src_bgra[i * 4 + 3] = 255;
                }
                rgb_u8_row_to_qybr_planes(&src_bgr, &mut fy, &mut frg, &mut fby, n, 3, true);
                for i in 0..n {
                    assert_eq!(
                        fy[i].to_bits(),
                        ref_y[i].to_bits(),
                        "fwd bgr y[{i}] on {perm}"
                    );
                    assert_eq!(
                        frg[i].to_bits(),
                        ref_rg[i].to_bits(),
                        "fwd bgr rg[{i}] on {perm}"
                    );
                    assert_eq!(
                        fby[i].to_bits(),
                        ref_by[i].to_bits(),
                        "fwd bgr by[{i}] on {perm}"
                    );
                }
                rgb_u8_row_to_qybr_planes(&src_bgra, &mut fy, &mut frg, &mut fby, n, 4, true);
                for i in 0..n {
                    assert_eq!(
                        fy[i].to_bits(),
                        ref_y[i].to_bits(),
                        "fwd bgra y[{i}] on {perm}"
                    );
                    assert_eq!(
                        frg[i].to_bits(),
                        ref_rg[i].to_bits(),
                        "fwd bgra rg[{i}] on {perm}"
                    );
                    assert_eq!(
                        fby[i].to_bits(),
                        ref_by[i].to_bits(),
                        "fwd bgra by[{i}] on {perm}"
                    );
                }
            },
        );
        assert!(report.permutations_run >= 1);
    }
}
