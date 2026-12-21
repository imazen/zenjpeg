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

// ============================================================================
// Normative scalar math (source of truth for bit-identical SIMD tiers)
// ============================================================================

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
// SIMD Forward (Encoder): RGB8/RGBA8/BGR8/BGRA8 and f32 planes -> QYbr f32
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
    let src = &src[..width * bpp];
    let y_out = &mut y_out[..width];
    let rg_out = &mut rg_out[..width];
    let by_out = &mut by_out[..width];

    if bpp == 3 {
        if is_bgr {
            attuned!(
                rgb3_u8_to_qybr::<true>(src, y_out, rg_out, by_out),
                [_v4x, _v3, _neon, _wasm128, _scalar]
            );
        } else {
            attuned!(
                rgb3_u8_to_qybr::<false>(src, y_out, rg_out, by_out),
                [_v4x, _v3, _neon, _wasm128, _scalar]
            );
        }
    } else if is_bgr {
        attuned!(
            rgb4_u8_to_qybr::<true>(src, y_out, rg_out, by_out),
            [_v4, _v3, _neon, _wasm128, _scalar]
        );
    } else {
        attuned!(
            rgb4_u8_to_qybr::<false>(src, y_out, rg_out, by_out),
            [_v4, _v3, _neon, _wasm128, _scalar]
        );
    }
}

/// Convert three full-range sRGB `[0, 255]` f32 planes in place to QYbr `[0, 255]`
/// (`r -> Y_cl`, `g -> Rg`, `b -> By`). Used for 16-bit / f32 linear inputs after
/// linear-to-sRGB conversion.
pub fn srgb_f32_planes_to_qybr_inplace(r_y: &mut [f32], g_rg: &mut [f32], b_by: &mut [f32]) {
    let n = r_y.len().min(g_rg.len()).min(b_by.len());
    attuned!(
        srgb_f32_to_qybr(&mut r_y[..n], &mut g_rg[..n], &mut b_by[..n]),
        [_v4, _v3, _neon, _wasm128, _scalar]
    );
}

#[attune(_*_t, +v4, define(f32x16))]
fn srgb_f32_to_qybr(token: Token, p0: &mut [f32], p1: &mut [f32], p2: &mut [f32]) {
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
    let v_zero = f32x16::zero_t(token);
    let v_255 = f32x16::splat_t(token, 255.0);

    let (c0, r0) = p0.as_chunks_mut::<16>();
    let (c1, r1) = p1.as_chunks_mut::<16>();
    let (c2, r2) = p2.as_chunks_mut::<16>();
    for ((a, b), c) in c0.iter_mut().zip(c1).zip(c2) {
        let r = f32x16::load_t(token, a);
        let g = f32x16::load_t(token, b);
        let bl = f32x16::load_t(token, c);
        let s_gam = (vwr * r + vwg * g) + vwb * bl;
        let rg = r - g;
        let by = bl - s_gam;
        let q = vk0 * (rg * rg) + vk2 * (by * by);
        let s_cl = ((s_gam + q) / (one + valpha * q)).clamp(v_zero, v_255);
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

#[inline(always)]
fn rgb_u8_tail_scalar<const BPP: usize, const IS_BGR: bool>(
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
) {
    let (r_off, b_off) = if IS_BGR { (2, 0) } else { (0, 2) };
    for (px, ((yo, rgo), byo)) in src
        .as_chunks::<BPP>()
        .0
        .iter()
        .zip(y_out.iter_mut().zip(rg_out).zip(by_out))
    {
        let (y, rg, by) = srgb_255_to_qybr(px[r_off] as f32, px[1] as f32, px[b_off] as f32);
        *yo = y;
        *rgo = rg;
        *byo = by;
    }
}

/// Shared AVX-512 16-pixel forward core (zero FMA, exact binary32 parity).
#[cfg(target_arch = "x86_64")]
#[attune(v4, import_intrinsics)]
fn qybr_fwd_16_v4(
    r: __m512,
    g: __m512,
    b: __m512,
    yo: &mut [f32; 16],
    rgo: &mut [f32; 16],
    byo: &mut [f32; 16],
) {
    let s_gam = _mm512_add_ps(
        _mm512_add_ps(
            _mm512_mul_ps(_mm512_set1_ps(WR), r),
            _mm512_mul_ps(_mm512_set1_ps(WG), g),
        ),
        _mm512_mul_ps(_mm512_set1_ps(WB), b),
    );
    let rg = _mm512_sub_ps(r, g);
    let by = _mm512_sub_ps(b, s_gam);
    let q = _mm512_add_ps(
        _mm512_mul_ps(_mm512_set1_ps(K0_255), _mm512_mul_ps(rg, rg)),
        _mm512_mul_ps(_mm512_set1_ps(K2_255), _mm512_mul_ps(by, by)),
    );
    let s_cl = _mm512_min_ps(
        _mm512_max_ps(
            _mm512_div_ps(
                _mm512_add_ps(s_gam, q),
                _mm512_add_ps(
                    _mm512_set1_ps(1.0),
                    _mm512_mul_ps(_mm512_set1_ps(ALPHA_255), q),
                ),
            ),
            _mm512_setzero_ps(),
        ),
        _mm512_set1_ps(255.0),
    );
    let c128 = _mm512_set1_ps(128.0);
    _mm512_storeu_ps(yo, s_cl);
    _mm512_storeu_ps(
        rgo,
        _mm512_add_ps(c128, _mm512_mul_ps(_mm512_set1_ps(FWD_RG_SCALE), rg)),
    );
    _mm512_storeu_ps(
        byo,
        _mm512_add_ps(c128, _mm512_mul_ps(_mm512_set1_ps(FWD_BY_SCALE), by)),
    );
}

/// Shared AVX2 8-pixel forward core (zero FMA, exact binary32 parity).
#[cfg(target_arch = "x86_64")]
#[attune(v3, import_intrinsics)]
fn qybr_fwd_8_v3(
    r: __m256,
    g: __m256,
    b: __m256,
    yo: &mut [f32; 8],
    rgo: &mut [f32; 8],
    byo: &mut [f32; 8],
) {
    let s_gam = _mm256_add_ps(
        _mm256_add_ps(
            _mm256_mul_ps(_mm256_set1_ps(WR), r),
            _mm256_mul_ps(_mm256_set1_ps(WG), g),
        ),
        _mm256_mul_ps(_mm256_set1_ps(WB), b),
    );
    let rg = _mm256_sub_ps(r, g);
    let by = _mm256_sub_ps(b, s_gam);
    let q = _mm256_add_ps(
        _mm256_mul_ps(_mm256_set1_ps(K0_255), _mm256_mul_ps(rg, rg)),
        _mm256_mul_ps(_mm256_set1_ps(K2_255), _mm256_mul_ps(by, by)),
    );
    let s_cl = _mm256_min_ps(
        _mm256_max_ps(
            _mm256_div_ps(
                _mm256_add_ps(s_gam, q),
                _mm256_add_ps(
                    _mm256_set1_ps(1.0),
                    _mm256_mul_ps(_mm256_set1_ps(ALPHA_255), q),
                ),
            ),
            _mm256_setzero_ps(),
        ),
        _mm256_set1_ps(255.0),
    );
    let c128 = _mm256_set1_ps(128.0);
    _mm256_storeu_ps(yo, s_cl);
    _mm256_storeu_ps(
        rgo,
        _mm256_add_ps(c128, _mm256_mul_ps(_mm256_set1_ps(FWD_RG_SCALE), rg)),
    );
    _mm256_storeu_ps(
        byo,
        _mm256_add_ps(c128, _mm256_mul_ps(_mm256_set1_ps(FWD_BY_SCALE), by)),
    );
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

/// AVX-512 V4x (VBMI): 32 RGB3/BGR3 pixels/iter via two `vpermt2b` deinterleaves,
/// delegating any `<32`-pixel tail directly to AVX2 V3.
#[cfg(target_arch = "x86_64")]
#[attune(import_intrinsics)]
fn rgb3_u8_to_qybr_v4x_t<const IS_BGR: bool>(
    _t: X64V4xToken,
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
) {
    let idx_c01 = _mm512_loadu_si512(&DEILV_RGB32_C01);
    let idx_c2 = _mm512_loadu_si512(&DEILV_RGB32_C2);

    let (src_chunks, src_rem) = src.as_chunks::<96>();
    let (yc, y_rem) = y_out.as_chunks_mut::<32>();
    let (rgc, rg_rem) = rg_out.as_chunks_mut::<32>();
    let (byc, by_rem) = by_out.as_chunks_mut::<32>();

    for (s, ((yo, rgo), byo)) in src_chunks.iter().zip(yc.iter_mut().zip(rgc).zip(byc)) {
        let (s0, s1) = s.split_at(64);
        let a = _mm512_loadu_si512(<&[u8; 64]>::try_from(s0).unwrap());
        let b = _mm512_castsi256_si512(_mm256_loadu_si256(<&[u8; 32]>::try_from(s1).unwrap()));
        let c01 = _mm512_permutex2var_epi8(a, idx_c01, b);
        let c2v = _mm512_permutex2var_epi8(a, idx_c2, b);

        let (yo0, yo1) = yo.split_at_mut(16);
        let (rgo0, rgo1) = rgo.split_at_mut(16);
        let (byo0, byo1) = byo.split_at_mut(16);

        let ch0_0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(c01)));
        let g0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(c01)));
        let ch2_0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(c2v)));
        let (r0, b0) = if IS_BGR {
            (ch2_0, ch0_0)
        } else {
            (ch0_0, ch2_0)
        };
        qybr_fwd_16_v4(
            r0,
            g0,
            b0,
            <&mut [f32; 16]>::try_from(yo0).unwrap(),
            <&mut [f32; 16]>::try_from(rgo0).unwrap(),
            <&mut [f32; 16]>::try_from(byo0).unwrap(),
        );

        let ch0_1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(c01)));
        let g1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<3>(c01)));
        let ch2_1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(c2v)));
        let (r1, b1) = if IS_BGR {
            (ch2_1, ch0_1)
        } else {
            (ch0_1, ch2_1)
        };
        qybr_fwd_16_v4(
            r1,
            g1,
            b1,
            <&mut [f32; 16]>::try_from(yo1).unwrap(),
            <&mut [f32; 16]>::try_from(rgo1).unwrap(),
            <&mut [f32; 16]>::try_from(byo1).unwrap(),
        );
    }

    if !y_rem.is_empty() {
        rgb3_u8_to_qybr_v3::<IS_BGR>(src_rem, y_rem, rg_rem, by_rem);
    }
}

/// AVX2 V3: 16 RGB3/BGR3 pixels/iter via `pshufb` 48-byte deinterleave + scalar tail.
#[cfg(target_arch = "x86_64")]
#[attune(_v3, _v3_t, import_intrinsics)]
fn rgb3_u8_to_qybr<const IS_BGR: bool>(
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
) {
    let m0_c0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let m1_c0 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
    let m2_c0 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);

    let m0_c1 = _mm_setr_epi8(1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let m1_c1 = _mm_setr_epi8(-1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1);
    let m2_c1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14);

    let m0_c2 = _mm_setr_epi8(2, 5, 8, 11, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    let m1_c2 = _mm_setr_epi8(-1, -1, -1, -1, -1, 1, 4, 7, 10, 13, -1, -1, -1, -1, -1, -1);
    let m2_c2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 3, 6, 9, 12, 15);

    let (src_chunks, src_rem) = src.as_chunks::<48>();
    let (yc, y_rem) = y_out.as_chunks_mut::<16>();
    let (rgc, rg_rem) = rg_out.as_chunks_mut::<16>();
    let (byc, by_rem) = by_out.as_chunks_mut::<16>();

    for (s, ((yo, rgo), byo)) in src_chunks.iter().zip(yc.iter_mut().zip(rgc).zip(byc)) {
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

        qybr_fwd_8_v3(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(r_b)),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c1_b)),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b_b)),
            <&mut [f32; 8]>::try_from(yo0).unwrap(),
            <&mut [f32; 8]>::try_from(rgo0).unwrap(),
            <&mut [f32; 8]>::try_from(byo0).unwrap(),
        );
        qybr_fwd_8_v3(
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(r_b))),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(c1_b))),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(b_b))),
            <&mut [f32; 8]>::try_from(yo1).unwrap(),
            <&mut [f32; 8]>::try_from(rgo1).unwrap(),
            <&mut [f32; 8]>::try_from(byo1).unwrap(),
        );
    }

    rgb_u8_tail_scalar::<3, IS_BGR>(src_rem, y_rem, rg_rem, by_rem);
}

/// AVX-512 V4: 16 RGBA4/BGRA4 pixels/iter via 64-byte load + shift/mask,
/// delegating any `<16`-pixel tail directly to AVX2 V3.
#[cfg(target_arch = "x86_64")]
#[attune(import_intrinsics)]
fn rgb4_u8_to_qybr_v4_t<const IS_BGR: bool>(
    _t: X64V4Token,
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
) {
    let mask_ff = _mm512_set1_epi32(0xFF);
    let (src_chunks, src_rem) = src.as_chunks::<64>();
    let (yc, y_rem) = y_out.as_chunks_mut::<16>();
    let (rgc, rg_rem) = rg_out.as_chunks_mut::<16>();
    let (byc, by_rem) = by_out.as_chunks_mut::<16>();

    for (s, ((yo, rgo), byo)) in src_chunks.iter().zip(yc.iter_mut().zip(rgc).zip(byc)) {
        let px = _mm512_loadu_si512(s);
        let ch0 = _mm512_cvtepi32_ps(_mm512_and_si512(px, mask_ff));
        let g = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32::<8>(px), mask_ff));
        let ch2 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32::<16>(px), mask_ff));
        let (r, b) = if IS_BGR { (ch2, ch0) } else { (ch0, ch2) };
        qybr_fwd_16_v4(r, g, b, yo, rgo, byo);
    }

    if !y_rem.is_empty() {
        rgb4_u8_to_qybr_v3::<IS_BGR>(src_rem, y_rem, rg_rem, by_rem);
    }
}

/// AVX2 V3: 8 RGBA4/BGRA4 pixels/iter via 32-byte load + shift/mask + scalar tail.
#[cfg(target_arch = "x86_64")]
#[attune(_v3, _v3_t, import_intrinsics)]
fn rgb4_u8_to_qybr<const IS_BGR: bool>(
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
) {
    let mask_ff = _mm256_set1_epi32(0xFF);
    let (src_chunks, src_rem) = src.as_chunks::<32>();
    let (yc, y_rem) = y_out.as_chunks_mut::<8>();
    let (rgc, rg_rem) = rg_out.as_chunks_mut::<8>();
    let (byc, by_rem) = by_out.as_chunks_mut::<8>();

    for (s, ((yo, rgo), byo)) in src_chunks.iter().zip(yc.iter_mut().zip(rgc).zip(byc)) {
        let px = _mm256_loadu_si256(s);
        let ch0 = _mm256_cvtepi32_ps(_mm256_and_si256(px, mask_ff));
        let g = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<8>(px), mask_ff));
        let ch2 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32::<16>(px), mask_ff));
        let (r, b) = if IS_BGR { (ch2, ch0) } else { (ch0, ch2) };
        qybr_fwd_8_v3(r, g, b, yo, rgo, byo);
    }

    rgb_u8_tail_scalar::<4, IS_BGR>(src_rem, y_rem, rg_rem, by_rem);
}

#[inline(always)]
fn qybr_fwd_x8_store<T: magetypes::simd::backends::F32x8Backend>(
    token: T,
    r: GenericF32x8<T>,
    g: GenericF32x8<T>,
    b: GenericF32x8<T>,
    yo: &mut [f32; 8],
    rgo: &mut [f32; 8],
    byo: &mut [f32; 8],
) {
    let s_gam = (GenericF32x8::splat_t(token, WR) * r + GenericF32x8::splat_t(token, WG) * g)
        + GenericF32x8::splat_t(token, WB) * b;
    let rg = r - g;
    let by = b - s_gam;
    let q = GenericF32x8::splat_t(token, K0_255) * (rg * rg)
        + GenericF32x8::splat_t(token, K2_255) * (by * by);
    let s_cl = ((s_gam + q)
        / (GenericF32x8::splat_t(token, 1.0) + GenericF32x8::splat_t(token, ALPHA_255) * q))
        .clamp(
            GenericF32x8::zero_t(token),
            GenericF32x8::splat_t(token, 255.0),
        );
    let c128 = GenericF32x8::splat_t(token, 128.0);
    s_cl.store(yo);
    (c128 + GenericF32x8::splat_t(token, FWD_RG_SCALE) * rg).store(rgo);
    (c128 + GenericF32x8::splat_t(token, FWD_BY_SCALE) * by).store(byo);
}

/// Portable NEON / WASM128 / scalar 3-byte RGB/BGR -> QYbr forward kernel.
#[attune(_neon_t, _wasm128_t, _scalar_t, define(f32x8))]
fn rgb3_u8_to_qybr<const IS_BGR: bool>(
    token: Token,
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
) {
    let (src_chunks, src_rem) = src.as_chunks::<24>();
    let (yc, y_rem) = y_out.as_chunks_mut::<8>();
    let (rgc, rg_rem) = rg_out.as_chunks_mut::<8>();
    let (byc, by_rem) = by_out.as_chunks_mut::<8>();

    for (chunk, ((yo, rgo), byo)) in src_chunks.iter().zip(yc.iter_mut().zip(rgc).zip(byc)) {
        let (ch0, g, ch2) = f32x8::load_rgb_u8_t(token, chunk);
        let (r, b) = if IS_BGR { (ch2, ch0) } else { (ch0, ch2) };
        qybr_fwd_x8_store(token, r, g, b, yo, rgo, byo);
    }

    rgb_u8_tail_scalar::<3, IS_BGR>(src_rem, y_rem, rg_rem, by_rem);
}

/// Portable NEON / WASM128 / scalar 4-byte RGBA/BGRA -> QYbr forward kernel.
#[attune(_neon_t, _wasm128_t, _scalar_t, define(f32x8))]
fn rgb4_u8_to_qybr<const IS_BGR: bool>(
    token: Token,
    src: &[u8],
    y_out: &mut [f32],
    rg_out: &mut [f32],
    by_out: &mut [f32],
) {
    let (r_off, b_off) = if IS_BGR { (2, 0) } else { (0, 2) };
    let (src_chunks, src_rem) = src.as_chunks::<32>();
    let (yc, y_rem) = y_out.as_chunks_mut::<8>();
    let (rgc, rg_rem) = rg_out.as_chunks_mut::<8>();
    let (byc, by_rem) = by_out.as_chunks_mut::<8>();

    for (chunk, ((yo, rgo), byo)) in src_chunks.iter().zip(yc.iter_mut().zip(rgc).zip(byc)) {
        let mut r_arr = [0.0f32; 8];
        let mut g_arr = [0.0f32; 8];
        let mut b_arr = [0.0f32; 8];
        for i in 0..8 {
            let p = i * 4;
            r_arr[i] = chunk[p + r_off] as f32;
            g_arr[i] = chunk[p + 1] as f32;
            b_arr[i] = chunk[p + b_off] as f32;
        }
        qybr_fwd_x8_store(
            token,
            f32x8::from_array_t(token, r_arr),
            f32x8::from_array_t(token, g_arr),
            f32x8::from_array_t(token, b_arr),
            yo,
            rgo,
            byo,
        );
    }

    rgb_u8_tail_scalar::<4, IS_BGR>(src_rem, y_rem, rg_rem, by_rem);
}

// ============================================================================
// SIMD Inverse (Decoder): Q.3 i16 IDCT planes -> RGB8 / BGR8 / RGBA8 / BGRA8
// ============================================================================

/// Convert one row of `Q.3` centered `i16` QYbr planes (`[Y_cl, Rg, By]`)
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
    let (c0, c1, c2, out) = (&c0[..n], &c1[..n], &c2[..n], &mut out[..n * 3]);
    if swap_rb {
        attuned!(
            qybr_i16_to_rgb3::<true>(c0, c1, c2, out),
            [_v4x, _v3, _neon, _wasm128, _scalar]
        );
    } else {
        attuned!(
            qybr_i16_to_rgb3::<false>(c0, c1, c2, out),
            [_v4x, _v3, _neon, _wasm128, _scalar]
        );
    }
}

/// Convert one row of `Q.3` centered `i16` QYbr planes (`[Y_cl, Rg, By]`)
/// into packed 4-byte RGBX (`swap_rb = false`) or BGRX (`swap_rb = true`), alpha = 255.
///
/// Bit-identical across AVX-512 V4, AVX2 V3, NEON, WASM128, and scalar.
pub fn qybr_planes_i16_to_xrgba_u8(
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
    swap_rb: bool,
) {
    let n = c0.len();
    let (c0, c1, c2, out) = (&c0[..n], &c1[..n], &c2[..n], &mut out[..n * 4]);
    if swap_rb {
        attuned!(
            qybr_i16_to_rgb4::<true>(c0, c1, c2, out),
            [_v4, _v3, _neon, _wasm128, _scalar]
        );
    } else {
        attuned!(
            qybr_i16_to_rgb4::<false>(c0, c1, c2, out),
            [_v4, _v3, _neon, _wasm128, _scalar]
        );
    }
}

#[inline(always)]
fn qybr_i16_tail_rgb3_scalar<const SWAP_RB: bool>(
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
) {
    for (((&a, &b), &d), o) in c0.iter().zip(c1).zip(c2).zip(out.as_chunks_mut::<3>().0) {
        let [r, g, bl] = qybr_i16_to_rgb_u8(a, b, d);
        *o = if SWAP_RB { [bl, g, r] } else { [r, g, bl] };
    }
}

#[inline(always)]
fn qybr_i16_tail_rgb4_scalar<const SWAP_RB: bool>(
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
) {
    for (((&a, &b), &d), o) in c0.iter().zip(c1).zip(c2).zip(out.as_chunks_mut::<4>().0) {
        let [r, g, bl] = qybr_i16_to_rgb_u8(a, b, d);
        *o = if SWAP_RB {
            [bl, g, r, 255]
        } else {
            [r, g, bl, 255]
        };
    }
}

/// Shared AVX-512 16-pixel inverse core: Q.3 `i16` -> clamped `f32` `(r, g, b)` in `[0, 255]`.
/// Zero FMA, exact binary32 parity with scalar.
#[cfg(target_arch = "x86_64")]
#[attune(v4, import_intrinsics)]
fn qybr_inv_16_v4(a: &[i16; 16], b: &[i16; 16], d: &[i16; 16]) -> (__m512, __m512, __m512) {
    let min_q3 = _mm256_set1_epi16(Q3_MIN);
    let max_q3 = _mm256_set1_epi16(Q3_MAX);
    let y_i = _mm256_add_epi16(
        _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(a), min_q3), max_q3),
        _mm256_set1_epi16(1024),
    );
    let rg_i = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(b), min_q3), max_q3);
    let by_i = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(d), min_q3), max_q3);

    let s_cl = _mm512_mul_ps(
        _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(y_i)),
        _mm512_set1_ps(Q3_SCALE),
    );
    let rg = _mm512_mul_ps(
        _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(rg_i)),
        _mm512_set1_ps(INV_RG_SCALE_Q3),
    );
    let by = _mm512_mul_ps(
        _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(by_i)),
        _mm512_set1_ps(INV_BY_SCALE_Q3),
    );
    let q = _mm512_add_ps(
        _mm512_mul_ps(_mm512_set1_ps(K0_255), _mm512_mul_ps(rg, rg)),
        _mm512_mul_ps(_mm512_set1_ps(K2_255), _mm512_mul_ps(by, by)),
    );
    let s_gam = _mm512_sub_ps(
        s_cl,
        _mm512_mul_ps(
            q,
            _mm512_sub_ps(
                _mm512_set1_ps(1.0),
                _mm512_mul_ps(_mm512_set1_ps(ALPHA_255), s_cl),
            ),
        ),
    );
    let zero_f = _mm512_setzero_ps();
    let max255_f = _mm512_set1_ps(255.0);
    let bv = _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(s_gam, by), zero_f), max255_f);
    let gv_raw = _mm512_sub_ps(
        _mm512_sub_ps(s_gam, _mm512_mul_ps(_mm512_set1_ps(G1), rg)),
        _mm512_mul_ps(_mm512_set1_ps(G2), by),
    );
    let rv = _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(gv_raw, rg), zero_f), max255_f);
    let gv = _mm512_min_ps(_mm512_max_ps(gv_raw, zero_f), max255_f);
    (rv, gv, bv)
}

/// Shared AVX2 16-lane Q.3 clamp + Y level-shift (`+1024`).
#[cfg(target_arch = "x86_64")]
#[attune(v3, import_intrinsics)]
fn qybr_clamp_q3_16_v3(a: &[i16; 16], b: &[i16; 16], d: &[i16; 16]) -> (__m256i, __m256i, __m256i) {
    let min_q3 = _mm256_set1_epi16(Q3_MIN);
    let max_q3 = _mm256_set1_epi16(Q3_MAX);
    let y_i = _mm256_add_epi16(
        _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(a), min_q3), max_q3),
        _mm256_set1_epi16(1024),
    );
    let rg_i = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(b), min_q3), max_q3);
    let by_i = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(d), min_q3), max_q3);
    (y_i, rg_i, by_i)
}

/// Shared AVX2 8-pixel inverse core: widened `i32` Q.3 lanes -> rounded `[0, 255]` `i32` `(r, g, b)`.
/// Zero FMA, exact nearest-even rounding.
#[cfg(target_arch = "x86_64")]
#[attune(v3, import_intrinsics)]
fn qybr_inv_8_v3(y_i32: __m256i, rg_i32: __m256i, by_i32: __m256i) -> (__m256i, __m256i, __m256i) {
    let s_cl = _mm256_mul_ps(_mm256_cvtepi32_ps(y_i32), _mm256_set1_ps(Q3_SCALE));
    let rg = _mm256_mul_ps(_mm256_cvtepi32_ps(rg_i32), _mm256_set1_ps(INV_RG_SCALE_Q3));
    let by = _mm256_mul_ps(_mm256_cvtepi32_ps(by_i32), _mm256_set1_ps(INV_BY_SCALE_Q3));
    let q = _mm256_add_ps(
        _mm256_mul_ps(_mm256_set1_ps(K0_255), _mm256_mul_ps(rg, rg)),
        _mm256_mul_ps(_mm256_set1_ps(K2_255), _mm256_mul_ps(by, by)),
    );
    let s_gam = _mm256_sub_ps(
        s_cl,
        _mm256_mul_ps(
            q,
            _mm256_sub_ps(
                _mm256_set1_ps(1.0),
                _mm256_mul_ps(_mm256_set1_ps(ALPHA_255), s_cl),
            ),
        ),
    );
    let zero_f = _mm256_setzero_ps();
    let max255_f = _mm256_set1_ps(255.0);
    let bv = _mm256_cvtps_epi32(_mm256_min_ps(
        _mm256_max_ps(_mm256_add_ps(s_gam, by), zero_f),
        max255_f,
    ));
    let gv_raw = _mm256_sub_ps(
        _mm256_sub_ps(s_gam, _mm256_mul_ps(_mm256_set1_ps(G1), rg)),
        _mm256_mul_ps(_mm256_set1_ps(G2), by),
    );
    let rv = _mm256_cvtps_epi32(_mm256_min_ps(
        _mm256_max_ps(_mm256_add_ps(gv_raw, rg), zero_f),
        max255_f,
    ));
    let gv = _mm256_cvtps_epi32(_mm256_min_ps(_mm256_max_ps(gv_raw, zero_f), max255_f));
    (rv, gv, bv)
}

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

/// AVX-512 V4x (BW + VBMI): 32 pixels/iter with two `vpermt2b` RGB3 interleaves,
/// delegating any `<32`-pixel tail directly to AVX2 V3.
#[cfg(target_arch = "x86_64")]
#[attune(import_intrinsics)]
fn qybr_i16_to_rgb3_v4x_t<const SWAP_RB: bool>(
    _t: X64V4xToken,
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
) {
    let ilv0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV_RGB32[..64]).unwrap());
    let ilv1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&ILV_RGB32[64..]).unwrap());

    let (c0_chunks, c0_rem) = c0.as_chunks::<32>();
    let (c1_chunks, c1_rem) = c1.as_chunks::<32>();
    let (c2_chunks, c2_rem) = c2.as_chunks::<32>();
    let (out_chunks, out_rem) = out.as_chunks_mut::<96>();

    for (((a, b), d), dst) in c0_chunks
        .iter()
        .zip(c1_chunks)
        .zip(c2_chunks)
        .zip(out_chunks)
    {
        let (a0, a1) = a.split_at(16);
        let (b0, b1) = b.split_at(16);
        let (d0, d1) = d.split_at(16);

        let (rv0, gv0, bv0) = qybr_inv_16_v4(
            <&[i16; 16]>::try_from(a0).unwrap(),
            <&[i16; 16]>::try_from(b0).unwrap(),
            <&[i16; 16]>::try_from(d0).unwrap(),
        );
        let (rv1, gv1, bv1) = qybr_inv_16_v4(
            <&[i16; 16]>::try_from(a1).unwrap(),
            <&[i16; 16]>::try_from(b1).unwrap(),
            <&[i16; 16]>::try_from(d1).unwrap(),
        );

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

    if !c0_rem.is_empty() {
        qybr_i16_to_rgb3_v3::<SWAP_RB>(c0_rem, c1_rem, c2_rem, out_rem);
    }
}

/// AVX2 V3: 16 pixels/iter with 128-bit `pshufb` RGB3 interleave + scalar tail.
#[cfg(target_arch = "x86_64")]
#[attune(_v3, _v3_t, import_intrinsics)]
fn qybr_i16_to_rgb3<const SWAP_RB: bool>(c0: &[i16], c1: &[i16], c2: &[i16], out: &mut [u8]) {
    let z16 = _mm256_setzero_si256();
    let sh_0 = _mm_setr_epi8(0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15, 10, 5);
    let sh_1 = _mm_setr_epi8(5, 0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15, 10);
    let sh_2 = _mm_setr_epi8(10, 5, 0, 11, 6, 1, 12, 7, 2, 13, 8, 3, 14, 9, 4, 15);
    let m0 = _mm_setr_epi8(0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0);
    let m1 = _mm_setr_epi8(0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0);

    let (c0_chunks, c0_rem) = c0.as_chunks::<16>();
    let (c1_chunks, c1_rem) = c1.as_chunks::<16>();
    let (c2_chunks, c2_rem) = c2.as_chunks::<16>();
    let (out_chunks, out_rem) = out.as_chunks_mut::<48>();

    for (((a, b), d), dst) in c0_chunks
        .iter()
        .zip(c1_chunks)
        .zip(c2_chunks)
        .zip(out_chunks)
    {
        let (y_i, rg_i, by_i) = qybr_clamp_q3_16_v3(a, b, d);
        let rg_sign = _mm256_srai_epi16(rg_i, 15);
        let by_sign = _mm256_srai_epi16(by_i, 15);

        // Unpack lo=[0..3, 8..11], hi=[4..7, 12..15] so packs_epi32 restores [0..7 | 8..15].
        let (r_lo, g_lo, b_lo) = qybr_inv_8_v3(
            _mm256_unpacklo_epi16(y_i, z16),
            _mm256_unpacklo_epi16(rg_i, rg_sign),
            _mm256_unpacklo_epi16(by_i, by_sign),
        );
        let (r_hi, g_hi, b_hi) = qybr_inv_8_v3(
            _mm256_unpackhi_epi16(y_i, z16),
            _mm256_unpackhi_epi16(rg_i, rg_sign),
            _mm256_unpackhi_epi16(by_i, by_sign),
        );

        let r16 = _mm256_packs_epi32(r_lo, r_hi);
        let g16 = _mm256_packs_epi32(g_lo, g_hi);
        let b16 = _mm256_packs_epi32(b_lo, b_hi);
        let r8 = _mm_packus_epi16(
            _mm256_castsi256_si128(r16),
            _mm256_extracti128_si256::<1>(r16),
        );
        let g8 = _mm_packus_epi16(
            _mm256_castsi256_si128(g16),
            _mm256_extracti128_si256::<1>(g16),
        );
        let b8 = _mm_packus_epi16(
            _mm256_castsi256_si128(b16),
            _mm256_extracti128_si256::<1>(b16),
        );

        let (ch0, ch2) = if SWAP_RB { (b8, r8) } else { (r8, b8) };
        let a0 = _mm_shuffle_epi8(ch0, sh_0);
        let a1 = _mm_shuffle_epi8(g8, sh_1);
        let a2 = _mm_shuffle_epi8(ch2, sh_2);
        let p0 = _mm_blendv_epi8(_mm_blendv_epi8(a0, a1, m0), a2, m1);
        let p1 = _mm_blendv_epi8(_mm_blendv_epi8(a1, a2, m0), a0, m1);
        let p2 = _mm_blendv_epi8(_mm_blendv_epi8(a2, a0, m0), a1, m1);
        _mm_storeu_si128(<&mut [u8; 16]>::try_from(&mut dst[0..16]).unwrap(), p0);
        _mm_storeu_si128(<&mut [u8; 16]>::try_from(&mut dst[16..32]).unwrap(), p1);
        _mm_storeu_si128(<&mut [u8; 16]>::try_from(&mut dst[32..48]).unwrap(), p2);
    }

    qybr_i16_tail_rgb3_scalar::<SWAP_RB>(c0_rem, c1_rem, c2_rem, out_rem);
}

/// AVX-512 V4: 16 pixels/iter directly into packed RGBA8 / BGRA8 (alpha = 255) + scalar tail.
#[cfg(target_arch = "x86_64")]
#[attune(import_intrinsics)]
fn qybr_i16_to_rgb4_v4_t<const SWAP_RB: bool>(
    _t: X64V4Token,
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
) {
    let alpha_ff = _mm512_set1_epi32(0xff00_0000u32 as i32);
    let (c0_chunks, c0_rem) = c0.as_chunks::<16>();
    let (c1_chunks, c1_rem) = c1.as_chunks::<16>();
    let (c2_chunks, c2_rem) = c2.as_chunks::<16>();
    let (out_chunks, out_rem) = out.as_chunks_mut::<64>();

    for (((a, b), d), dst) in c0_chunks
        .iter()
        .zip(c1_chunks)
        .zip(c2_chunks)
        .zip(out_chunks)
    {
        let (rv, gv, bv) = qybr_inv_16_v4(a, b, d);
        let (ch0, ch2) = if SWAP_RB { (bv, rv) } else { (rv, bv) };
        let i0 = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(ch0);
        let i1 = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(gv);
        let i2 = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(ch2);
        let packed = _mm512_or_si512(
            _mm512_or_si512(i0, _mm512_slli_epi32::<8>(i1)),
            _mm512_or_si512(_mm512_slli_epi32::<16>(i2), alpha_ff),
        );
        _mm512_storeu_si512(dst, packed);
    }

    qybr_i16_tail_rgb4_scalar::<SWAP_RB>(c0_rem, c1_rem, c2_rem, out_rem);
}

/// AVX2 V3: 16 pixels/iter directly into packed RGBA8 / BGRA8 (alpha = 255) + scalar tail.
#[cfg(target_arch = "x86_64")]
#[attune(import_intrinsics)]
fn qybr_i16_to_rgb4_v3_t<const SWAP_RB: bool>(
    _t: X64V3Token,
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
) {
    let alpha_ff = _mm256_set1_epi32(0xff00_0000u32 as i32);
    let (c0_chunks, c0_rem) = c0.as_chunks::<16>();
    let (c1_chunks, c1_rem) = c1.as_chunks::<16>();
    let (c2_chunks, c2_rem) = c2.as_chunks::<16>();
    let (out_chunks, out_rem) = out.as_chunks_mut::<64>();

    for (((a, b), d), dst) in c0_chunks
        .iter()
        .zip(c1_chunks)
        .zip(c2_chunks)
        .zip(out_chunks)
    {
        let (y_i, rg_i, by_i) = qybr_clamp_q3_16_v3(a, b, d);
        let (d0, d1) = dst.split_at_mut(32);

        let (rv0, gv0, bv0) = qybr_inv_8_v3(
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(y_i)),
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(rg_i)),
            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(by_i)),
        );
        let (ch0_0, ch2_0) = if SWAP_RB { (bv0, rv0) } else { (rv0, bv0) };
        let pk0 = _mm256_or_si256(
            _mm256_or_si256(ch0_0, _mm256_slli_epi32::<8>(gv0)),
            _mm256_or_si256(_mm256_slli_epi32::<16>(ch2_0), alpha_ff),
        );
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(d0).unwrap(), pk0);

        let (rv1, gv1, bv1) = qybr_inv_8_v3(
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(y_i)),
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(rg_i)),
            _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(by_i)),
        );
        let (ch0_1, ch2_1) = if SWAP_RB { (bv1, rv1) } else { (rv1, bv1) };
        let pk1 = _mm256_or_si256(
            _mm256_or_si256(ch0_1, _mm256_slli_epi32::<8>(gv1)),
            _mm256_or_si256(_mm256_slli_epi32::<16>(ch2_1), alpha_ff),
        );
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(d1).unwrap(), pk1);
    }

    qybr_i16_tail_rgb4_scalar::<SWAP_RB>(c0_rem, c1_rem, c2_rem, out_rem);
}

/// Portable 8-pixel Q.3 `i16` -> clamped `f32` `(r, g, b)` in `[0, 255]`.
#[inline(always)]
fn qybr_i16_x8_core<T: magetypes::simd::backends::F32x8Convert>(
    token: T,
    a: &[i16; 8],
    b: &[i16; 8],
    d: &[i16; 8],
) -> (GenericF32x8<T>, GenericF32x8<T>, GenericF32x8<T>) {
    let mut y_arr = [0.0f32; 8];
    let mut rg_arr = [0.0f32; 8];
    let mut by_arr = [0.0f32; 8];
    for i in 0..8 {
        y_arr[i] = (a[i].clamp(Q3_MIN, Q3_MAX) + 1024) as f32;
        rg_arr[i] = b[i].clamp(Q3_MIN, Q3_MAX) as f32;
        by_arr[i] = d[i].clamp(Q3_MIN, Q3_MAX) as f32;
    }
    let s_cl = GenericF32x8::from_array_t(token, y_arr) * GenericF32x8::splat_t(token, Q3_SCALE);
    let rg =
        GenericF32x8::from_array_t(token, rg_arr) * GenericF32x8::splat_t(token, INV_RG_SCALE_Q3);
    let by =
        GenericF32x8::from_array_t(token, by_arr) * GenericF32x8::splat_t(token, INV_BY_SCALE_Q3);
    let q = GenericF32x8::splat_t(token, K0_255) * (rg * rg)
        + GenericF32x8::splat_t(token, K2_255) * (by * by);
    let s_gam = s_cl
        - q * (GenericF32x8::splat_t(token, 1.0) - GenericF32x8::splat_t(token, ALPHA_255) * s_cl);
    let zero = GenericF32x8::zero_t(token);
    let max255 = GenericF32x8::splat_t(token, 255.0);
    let bv = (s_gam + by).clamp(zero, max255);
    let gv_raw =
        (s_gam - GenericF32x8::splat_t(token, G1) * rg) - GenericF32x8::splat_t(token, G2) * by;
    let rv = (gv_raw + rg).clamp(zero, max255);
    let gv = gv_raw.clamp(zero, max255);
    (rv, gv, bv)
}

/// Portable NEON / WASM128 / scalar 3-byte RGB/BGR inverse kernel.
#[attune(_neon_t, _wasm128_t, _scalar_t, define(f32x8))]
fn qybr_i16_to_rgb3<const SWAP_RB: bool>(
    token: Token,
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
) {
    let (a_chunks, a_rem) = c0.as_chunks::<8>();
    let (b_chunks, b_rem) = c1.as_chunks::<8>();
    let (d_chunks, d_rem) = c2.as_chunks::<8>();
    let (o_chunks, o_rem) = out.as_chunks_mut::<24>();

    for (((a, b), d), o) in a_chunks.iter().zip(b_chunks).zip(d_chunks).zip(o_chunks) {
        let (rv, gv, bv) = qybr_i16_x8_core(token, a, b, d);
        let (ch0, ch2) = if SWAP_RB { (bv, rv) } else { (rv, bv) };
        f32x8::store_rgb_u8(ch0, gv, ch2, o);
    }

    qybr_i16_tail_rgb3_scalar::<SWAP_RB>(a_rem, b_rem, d_rem, o_rem);
}

/// Portable NEON / WASM128 / scalar 4-byte RGBA/BGRA inverse kernel (alpha = 255).
#[attune(_neon_t, _wasm128_t, _scalar_t, define(f32x8))]
fn qybr_i16_to_rgb4<const SWAP_RB: bool>(
    token: Token,
    c0: &[i16],
    c1: &[i16],
    c2: &[i16],
    out: &mut [u8],
) {
    let alpha = f32x8::splat_t(token, 255.0);
    let (a_chunks, a_rem) = c0.as_chunks::<8>();
    let (b_chunks, b_rem) = c1.as_chunks::<8>();
    let (d_chunks, d_rem) = c2.as_chunks::<8>();
    let (o_chunks, o_rem) = out.as_chunks_mut::<32>();

    for (((a, b), d), o) in a_chunks.iter().zip(b_chunks).zip(d_chunks).zip(o_chunks) {
        let (rv, gv, bv) = qybr_i16_x8_core(token, a, b, d);
        let (ch0, ch2) = if SWAP_RB { (bv, rv) } else { (rv, bv) };
        f32x8::store_rgba_u8(ch0, gv, ch2, alpha, o);
    }

    qybr_i16_tail_rgb4_scalar::<SWAP_RB>(a_rem, b_rem, d_rem, o_rem);
}

// ============================================================================
// Float-plane inverse (for f32 output, deblock, dequant_bias, exotic shapes)
// ============================================================================

/// Convert centered `f32` IDCT planes (`[-128, 127]` raw IDCT output) to packed sRGB u8.
pub fn qybr_planes_f32_to_srgb_u8(c0: &[f32], c1: &[f32], c2: &[f32], out: &mut [u8]) {
    let n = c0.len().min(c1.len()).min(c2.len());
    attuned!(qybr_f32_to_srgb_u8(
        &c0[..n],
        &c1[..n],
        &c2[..n],
        &mut out[..n * 3]
    ));
}

#[attune(_*_t, define(f32x8))]
fn qybr_f32_to_srgb_u8(token: Token, c0: &[f32], c1: &[f32], c2: &[f32], out: &mut [u8]) {
    let c128 = f32x8::splat_t(token, 128.0);
    let zero = f32x8::zero_t(token);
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
        let bv = (s_gam + by).clamp(zero, max255);
        let gv_raw = (s_gam - g1 * rg) - g2 * by;
        let rv = (gv_raw + rg).clamp(zero, max255);
        let gv = gv_raw.clamp(zero, max255);
        f32x8::store_rgb_u8(rv, gv, bv, o);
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
        // Test across small (<8), V3/V4 boundaries (16, 24, 32, 48), and non-multiple (97)
        // widths, including out-of-range Q.3 ringing and float-plane helpers.
        let report = archmage::testing::for_each_token_permutation(
            archmage::testing::CompileTimePolicy::Warn,
            |perm| {
                for n in [7usize, 16, 24, 32, 48, 97] {
                    let mut c0 = vec![0i16; n];
                    let mut c1 = vec![0i16; n];
                    let mut c2 = vec![0i16; n];
                    let mut src_rgb = vec![0u8; n * 3];
                    let mut src_rgba = vec![0u8; n * 4];
                    let mut src_bgr = vec![0u8; n * 3];
                    let mut src_bgra = vec![0u8; n * 4];
                    for i in 0..n {
                        c0[i] = ((i as i32 * 293 - 1500) % 2600 - 1300) as i16;
                        c1[i] = ((i as i32 * 587 + 113) % 2600 - 1300) as i16;
                        c2[i] = ((i as i32 * 907 + 71) % 2600 - 1300) as i16;
                        let r = ((i * 17) % 256) as u8;
                        let g = ((i * 53 + 19) % 256) as u8;
                        let b = ((i * 97 + 41) % 256) as u8;
                        src_rgb[i * 3..i * 3 + 3].copy_from_slice(&[r, g, b]);
                        src_rgba[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, 255]);
                        src_bgr[i * 3..i * 3 + 3].copy_from_slice(&[b, g, r]);
                        src_bgra[i * 4..i * 4 + 4].copy_from_slice(&[b, g, r, 255]);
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

                    let mut o_rgb3 = vec![0u8; n * 3];
                    let mut o_bgr3 = vec![0u8; n * 3];
                    let mut o_rgb4 = vec![0u8; n * 4];
                    let mut o_bgr4 = vec![0u8; n * 4];
                    qybr_planes_i16_to_rgb_u8(&c0, &c1, &c2, &mut o_rgb3, false);
                    qybr_planes_i16_to_rgb_u8(&c0, &c1, &c2, &mut o_bgr3, true);
                    qybr_planes_i16_to_xrgba_u8(&c0, &c1, &c2, &mut o_rgb4, false);
                    qybr_planes_i16_to_xrgba_u8(&c0, &c1, &c2, &mut o_bgr4, true);
                    assert_eq!(o_rgb3, ref_rgb3, "rgb3 n={n} on {perm}");
                    assert_eq!(o_bgr3, ref_bgr3, "bgr3 n={n} on {perm}");
                    assert_eq!(o_rgb4, ref_rgb4, "rgb4 n={n} on {perm}");
                    assert_eq!(o_bgr4, ref_bgr4, "bgr4 n={n} on {perm}");

                    let mut fy = vec![0.0f32; n];
                    let mut frg = vec![0.0f32; n];
                    let mut fby = vec![0.0f32; n];
                    for (src, bpp, is_bgr) in [
                        (src_rgb.as_slice(), 3usize, false),
                        (src_rgba.as_slice(), 4, false),
                        (src_bgr.as_slice(), 3, true),
                        (src_bgra.as_slice(), 4, true),
                    ] {
                        rgb_u8_row_to_qybr_planes(src, &mut fy, &mut frg, &mut fby, n, bpp, is_bgr);
                        for i in 0..n {
                            assert_eq!(fy[i].to_bits(), ref_y[i].to_bits(), "y[{i}] n={n} {perm}");
                            assert_eq!(
                                frg[i].to_bits(),
                                ref_rg[i].to_bits(),
                                "rg[{i}] n={n} {perm}"
                            );
                            assert_eq!(
                                fby[i].to_bits(),
                                ref_by[i].to_bits(),
                                "by[{i}] n={n} {perm}"
                            );
                        }
                    }

                    // Float-plane forward + inverse helpers
                    let mut pr: Vec<f32> = (0..n).map(|i| src_rgb[i * 3] as f32).collect();
                    let mut pg: Vec<f32> = (0..n).map(|i| src_rgb[i * 3 + 1] as f32).collect();
                    let mut pb: Vec<f32> = (0..n).map(|i| src_rgb[i * 3 + 2] as f32).collect();
                    srgb_f32_planes_to_qybr_inplace(&mut pr, &mut pg, &mut pb);
                    for i in 0..n {
                        assert_eq!(
                            pr[i].to_bits(),
                            ref_y[i].to_bits(),
                            "f32 y[{i}] n={n} {perm}"
                        );
                        assert_eq!(
                            pg[i].to_bits(),
                            ref_rg[i].to_bits(),
                            "f32 rg[{i}] n={n} {perm}"
                        );
                        assert_eq!(
                            pb[i].to_bits(),
                            ref_by[i].to_bits(),
                            "f32 by[{i}] n={n} {perm}"
                        );
                    }
                    let centered_y: Vec<f32> = pr.iter().map(|&v| v - 128.0).collect();
                    let centered_rg: Vec<f32> = pg.iter().map(|&v| v - 128.0).collect();
                    let centered_by: Vec<f32> = pb.iter().map(|&v| v - 128.0).collect();
                    let mut out_u8 = vec![0u8; n * 3];
                    qybr_planes_f32_to_srgb_u8(
                        &centered_y,
                        &centered_rg,
                        &centered_by,
                        &mut out_u8,
                    );
                    let mut out_f32 = vec![0.0f32; n * 3];
                    qybr_planes_f32_to_srgb_f32(
                        &centered_y,
                        &centered_rg,
                        &centered_by,
                        &mut out_f32,
                    );
                    for i in 0..n * 3 {
                        assert!(
                            src_rgb[i].abs_diff(out_u8[i]) <= 1,
                            "f32->u8[{i}] n={n} {perm}"
                        );
                        assert!(
                            ((out_f32[i] * 255.0) - src_rgb[i] as f32).abs() <= 1.0,
                            "f32->f32[{i}] n={n} {perm}"
                        );
                    }
                }
            },
        );
        assert!(report.permutations_run >= 1);
    }
}
