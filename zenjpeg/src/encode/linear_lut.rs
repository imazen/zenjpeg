//! Fast linear RGB to sRGB/YCbCr conversion using the linear-srgb crate.
//!
//! The linear-srgb crate provides SIMD-optimized rational polynomial approximations
//! for the sRGB transfer function, dispatched via archmage tokens (AVX2/NEON/WASM128).
//!
//! The x8 functions use archmage `#[arcane]` entry points to fuse u16->f32 conversion,
//! sRGB transfer, x255 scaling, and YCbCr matrix multiply into a single SIMD pass,
//! eliminating per-call dispatch overhead from `linear_to_srgb_slice`.

use crate::foundation::consts::{
    YCBCR_B_TO_CB, YCBCR_B_TO_CR, YCBCR_B_TO_Y, YCBCR_G_TO_CB, YCBCR_G_TO_CR, YCBCR_G_TO_Y,
    YCBCR_R_TO_CB, YCBCR_R_TO_CR, YCBCR_R_TO_Y,
};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::foundation::simd_types::MulAddTier;
#[cfg(target_arch = "x86_64")]
use archmage::SimdToken;

/// Cb/Cr offset (128.0 for 8-bit JPEG)
const CHROMA_OFFSET: f32 = 128.0;

/// sRGB transfer function (linear -> sRGB) via linear-srgb crate.
/// Uses rational polynomial approximation (no powf).
#[inline]
fn linear_to_srgb(x: f32) -> f32 {
    linear_srgb::default::linear_to_srgb(x)
}

// ============================================================================
// 16-bit input conversion
// ============================================================================

/// Convert linear u16 [0, 65535] to sRGB f32 [0, 255].
#[inline]
pub fn linear_u16_to_srgb_255(value: u16) -> f32 {
    let linear = value as f32 / 65535.0;
    linear_to_srgb_255(linear)
}

/// Convert linear RGB16 pixel to YCbCr f32.
#[inline]
pub fn linear_rgb16_to_ycbcr(r: u16, g: u16, b: u16) -> (f32, f32, f32) {
    let r = linear_u16_to_srgb_255(r);
    let g = linear_u16_to_srgb_255(g);
    let b = linear_u16_to_srgb_255(b);

    let y = YCBCR_R_TO_Y.mul_add(r, YCBCR_G_TO_Y.mul_add(g, YCBCR_B_TO_Y * b));
    let cb = YCBCR_R_TO_CB.mul_add(r, YCBCR_G_TO_CB.mul_add(g, YCBCR_B_TO_CB * b)) + CHROMA_OFFSET;
    let cr = YCBCR_R_TO_CR.mul_add(r, YCBCR_G_TO_CR.mul_add(g, YCBCR_B_TO_CR * b)) + CHROMA_OFFSET;

    (y, cb, cr)
}

// ============================================================================
// f32 input conversion
// ============================================================================

/// Clamp a linear sample to the [0, 1] the linear input layouts describe.
///
/// Above 1 (including +inf) is white, below 0 and NaN are black (`f32::clamp`
/// would keep NaN). The SIMD kernels use `max(0)` then `min(1)`, which
/// magetypes specifies to return the number for a NaN operand, as `f32::max`
/// does, on every backend.
#[inline]
pub(crate) fn clamp_unit(x: f32) -> f32 {
    if x > 0.0 { x.min(1.0) } else { 0.0 }
}

/// Convert linear f32 to sRGB [0, 255], clamping to [0, 1] first
/// ([`clamp_unit`]).
///
/// Uses direct transfer function computation (no LUTs).
#[inline]
pub fn linear_to_srgb_255(x: f32) -> f32 {
    let x = clamp_unit(x);
    if x <= 0.0 {
        return 0.0;
    }
    linear_to_srgb(x) * 255.0
}

/// Fast sRGB conversion using direct computation.
#[inline]
#[allow(dead_code)]
pub fn linear_to_srgb_fast(x: f32) -> f32 {
    linear_to_srgb_255(x) / 255.0
}

/// Convert linear f32 `[0, 1]` to sRGB f32 `[0, 255]` using fast computation.
#[inline]
pub fn linear_f32_to_srgb_255_fast(x: f32) -> f32 {
    linear_to_srgb_255(x)
}

/// Alias for `linear_to_srgb_255` (compatibility).
#[cfg(test)]
#[inline]
pub fn linear_f32_to_srgb_255_lut(x: f32) -> f32 {
    linear_to_srgb_255(x)
}

/// Convert linear RGB f32 pixel to YCbCr f32.
#[inline]
pub fn linear_rgbf32_to_ycbcr_fast(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let r = linear_to_srgb_255(r);
    let g = linear_to_srgb_255(g);
    let b = linear_to_srgb_255(b);

    let y = YCBCR_R_TO_Y.mul_add(r, YCBCR_G_TO_Y.mul_add(g, YCBCR_B_TO_Y * b));
    let cb = YCBCR_R_TO_CB.mul_add(r, YCBCR_G_TO_CB.mul_add(g, YCBCR_B_TO_CB * b)) + CHROMA_OFFSET;
    let cr = YCBCR_R_TO_CR.mul_add(r, YCBCR_G_TO_CR.mul_add(g, YCBCR_B_TO_CR * b)) + CHROMA_OFFSET;

    (y, cb, cr)
}

/// Alias for `linear_rgbf32_to_ycbcr_fast` (compatibility).
#[inline]
#[allow(dead_code)]
pub fn linear_rgbf32_to_ycbcr_lut(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    linear_rgbf32_to_ycbcr_fast(r, g, b)
}

// ============================================================================
// SIMD implementations (8-wide)
// ============================================================================

// x86_64 SIMD: fused u16->sRGB->x255->YCbCr using archmage #[arcane] + linear-srgb tokens.
// Eliminates per-call incant! dispatch overhead from linear_to_srgb_slice and ensures
// u16->f32 and x255 scaling are vectorized (they don't autovectorize at trip count 8).
#[cfg(target_arch = "x86_64")]
mod simd_fused {
    use super::*;
    use archmage::{X64V3Token, arcane, rite};
    use magetypes::simd::f32x8 as mt_f32x8;

    /// Convert 8 u16 values to f32 and divide by 65535.0, all in SIMD.
    #[rite]
    fn u16x8_to_linear_f32(token: X64V3Token, values: &[u16; 8]) -> mt_f32x8 {
        // Convert u16 to f32 array, then load + scale in SIMD.
        // The scalar u16->f32 casts are cheap (single vcvtsi2ss each) and the
        // subsequent SIMD multiply ensures the division is vectorized.
        let arr = [
            values[0] as f32,
            values[1] as f32,
            values[2] as f32,
            values[3] as f32,
            values[4] as f32,
            values[5] as f32,
            values[6] as f32,
            values[7] as f32,
        ];
        let v = mt_f32x8::from_array_t(token, arr);
        v * mt_f32x8::splat_t(token, 1.0 / 65535.0)
    }

    /// Apply sRGB transfer and x255 scaling to an f32x8 of linear [0,1] values.
    /// Returns sRGB values in [0, 255].
    #[rite]
    fn linear_to_srgb_255_simd(token: X64V3Token, linear: mt_f32x8) -> mt_f32x8 {
        let srgb_arr = linear_srgb::target_features::x8::linear_to_srgb_v3(linear.to_array());
        mt_f32x8::from_array_t(token, srgb_arr) * mt_f32x8::splat_t(token, 255.0)
    }

    /// Fused linear u16->sRGB->x255 for 8 values.
    #[arcane]
    pub(super) fn linear_u16_to_srgb_255_x8_v3(token: X64V3Token, values: &[u16; 8]) -> [f32; 8] {
        let linear = u16x8_to_linear_f32(token, values);
        linear_to_srgb_255_simd(token, linear).to_array()
    }

    /// [`clamp_unit`] on 8 lanes.
    #[rite]
    fn clamp_unit_x8(token: X64V3Token, x: &[f32; 8]) -> mt_f32x8 {
        let zero = mt_f32x8::zero_t(token);
        let one = mt_f32x8::splat_t(token, 1.0);
        mt_f32x8::from_array_t(token, *x).max(zero).min(one)
    }

    /// Fused linear f32->clamp->sRGB->x255 for 8 values.
    #[arcane]
    pub(super) fn linear_to_srgb_255_x8_v3(token: X64V3Token, x: &[f32; 8]) -> [f32; 8] {
        linear_to_srgb_255_simd(token, clamp_unit_x8(token, x)).to_array()
    }

    /// Fused linear RGB16->sRGB->YCbCr for 8 pixels.
    /// Single dispatch, single target_feature context for all operations.
    #[arcane]
    pub(super) fn linear_rgb16_to_ycbcr_x8_v3(
        token: X64V3Token,
        r: &[u16; 8],
        g: &[u16; 8],
        b: &[u16; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        // u16->f32->sRGB->x255 for each channel
        let r = linear_to_srgb_255_simd(token, u16x8_to_linear_f32(token, r));
        let g = linear_to_srgb_255_simd(token, u16x8_to_linear_f32(token, g));
        let b = linear_to_srgb_255_simd(token, u16x8_to_linear_f32(token, b));

        // BT.601 RGB->YCbCr matrix multiply in SIMD
        let kr_y = mt_f32x8::splat_t(token, YCBCR_R_TO_Y);
        let kg_y = mt_f32x8::splat_t(token, YCBCR_G_TO_Y);
        let kb_y = mt_f32x8::splat_t(token, YCBCR_B_TO_Y);
        let kr_cb = mt_f32x8::splat_t(token, YCBCR_R_TO_CB);
        let kg_cb = mt_f32x8::splat_t(token, YCBCR_G_TO_CB);
        let kb_cb = mt_f32x8::splat_t(token, YCBCR_B_TO_CB);
        let kr_cr = mt_f32x8::splat_t(token, YCBCR_R_TO_CR);
        let kg_cr = mt_f32x8::splat_t(token, YCBCR_G_TO_CR);
        let kb_cr = mt_f32x8::splat_t(token, YCBCR_B_TO_CR);
        let offset = mt_f32x8::splat_t(token, CHROMA_OFFSET);

        let y = kr_y.mul_add_tier(r, kg_y.mul_add_tier(g, kb_y * b));
        let cb = kr_cb.mul_add_tier(r, kg_cb.mul_add_tier(g, kb_cb * b)) + offset;
        let cr = kr_cr.mul_add_tier(r, kg_cr.mul_add_tier(g, kb_cr * b)) + offset;

        (y.to_array(), cb.to_array(), cr.to_array())
    }

    /// Fused linear RGB f32->sRGB->YCbCr for 8 pixels.
    #[arcane]
    pub(super) fn linear_rgbf32_to_ycbcr_x8_v3(
        token: X64V3Token,
        r: &[f32; 8],
        g: &[f32; 8],
        b: &[f32; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        let process =
            |x: &[f32; 8]| -> mt_f32x8 { linear_to_srgb_255_simd(token, clamp_unit_x8(token, x)) };

        let r = process(r);
        let g = process(g);
        let b = process(b);

        // BT.601 RGB->YCbCr
        let kr_y = mt_f32x8::splat_t(token, YCBCR_R_TO_Y);
        let kg_y = mt_f32x8::splat_t(token, YCBCR_G_TO_Y);
        let kb_y = mt_f32x8::splat_t(token, YCBCR_B_TO_Y);
        let kr_cb = mt_f32x8::splat_t(token, YCBCR_R_TO_CB);
        let kg_cb = mt_f32x8::splat_t(token, YCBCR_G_TO_CB);
        let kb_cb = mt_f32x8::splat_t(token, YCBCR_B_TO_CB);
        let kr_cr = mt_f32x8::splat_t(token, YCBCR_R_TO_CR);
        let kg_cr = mt_f32x8::splat_t(token, YCBCR_G_TO_CR);
        let kb_cr = mt_f32x8::splat_t(token, YCBCR_B_TO_CR);
        let offset = mt_f32x8::splat_t(token, CHROMA_OFFSET);

        let y = kr_y.mul_add_tier(r, kg_y.mul_add_tier(g, kb_y * b));
        let cb = kr_cb.mul_add_tier(r, kg_cb.mul_add_tier(g, kb_cb * b)) + offset;
        let cr = kr_cr.mul_add_tier(r, kg_cr.mul_add_tier(g, kb_cr * b)) + offset;

        (y.to_array(), cb.to_array(), cr.to_array())
    }
}

/// aarch64 fused kernels.
///
/// These mirror `simd_fused`'s x86 bodies but are built on
/// `linear_srgb::tokens::x4`, not `x8`. That is forced, not a preference: the
/// whole `linear_srgb::tokens::x8` module is `#[cfg(target_arch = "x86_64")]`,
/// so there is no 8-wide transfer-function path on ARM to reuse. Adding
/// `#[magetypes]` to the x8 body was tried and reverted — it generates a
/// `_neon` variant inside a module that does not exist on aarch64.
///
/// So each 8-value kernel runs the x4 NEON transfer twice. The surrounding
/// arithmetic (the clamp, the BT.601 matrix) stays 4-wide to match, which keeps
/// the operation order per lane identical to the scalar reference.
#[cfg(target_arch = "aarch64")]
mod simd_fused_neon {
    use super::*;
    use archmage::{NeonToken, arcane, rite};
    use magetypes::simd::generic::f32x4 as mt_f32x4;

    type F32x4 = mt_f32x4<NeonToken>;

    /// sRGB transfer + x255 on 4 linear values, via the x4 NEON entry point.
    #[rite]
    fn linear_to_srgb_255_x4(token: NeonToken, v: F32x4) -> F32x4 {
        let srgb = linear_srgb::target_features::x4::linear_to_srgb_neon(v.to_array());
        F32x4::from_array_t(token, srgb) * F32x4::splat_t(token, 255.0)
    }

    /// [`clamp_unit`] on 4 lanes, identical in form to the x86 body.
    #[rite]
    fn clamp_unit_x4(token: NeonToken, x: F32x4) -> F32x4 {
        x.max(F32x4::zero_t(token)).min(F32x4::splat_t(token, 1.0))
    }

    #[rite]
    fn u16x4_to_linear(token: NeonToken, v: &[u16], off: usize) -> F32x4 {
        let arr = [
            v[off] as f32,
            v[off + 1] as f32,
            v[off + 2] as f32,
            v[off + 3] as f32,
        ];
        F32x4::from_array_t(token, arr) * F32x4::splat_t(token, 1.0 / 65535.0)
    }

    #[arcane]
    pub(super) fn linear_to_srgb_255_x8_neon(token: NeonToken, x: &[f32; 8]) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        for h in 0..2 {
            let lo = h * 4;
            let v = F32x4::from_array_t(token, [x[lo], x[lo + 1], x[lo + 2], x[lo + 3]]);
            let r = linear_to_srgb_255_x4(token, clamp_unit_x4(token, v)).to_array();
            out[lo..lo + 4].copy_from_slice(&r);
        }
        out
    }

    #[arcane]
    pub(super) fn linear_u16_to_srgb_255_x8_neon(token: NeonToken, values: &[u16; 8]) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        for h in 0..2 {
            let lo = h * 4;
            let v = u16x4_to_linear(token, values, lo);
            let r = linear_to_srgb_255_x4(token, v).to_array();
            out[lo..lo + 4].copy_from_slice(&r);
        }
        out
    }

    /// BT.601 RGB->YCbCr on 4 already-sRGB-x255 lanes.
    #[rite]
    fn ycbcr_x4(token: NeonToken, r: F32x4, g: F32x4, b: F32x4) -> (F32x4, F32x4, F32x4) {
        let kr_y = F32x4::splat_t(token, YCBCR_R_TO_Y);
        let kg_y = F32x4::splat_t(token, YCBCR_G_TO_Y);
        let kb_y = F32x4::splat_t(token, YCBCR_B_TO_Y);
        let kr_cb = F32x4::splat_t(token, YCBCR_R_TO_CB);
        let kg_cb = F32x4::splat_t(token, YCBCR_G_TO_CB);
        let kb_cb = F32x4::splat_t(token, YCBCR_B_TO_CB);
        let kr_cr = F32x4::splat_t(token, YCBCR_R_TO_CR);
        let kg_cr = F32x4::splat_t(token, YCBCR_G_TO_CR);
        let kb_cr = F32x4::splat_t(token, YCBCR_B_TO_CR);
        let offset = F32x4::splat_t(token, CHROMA_OFFSET);

        let y = kr_y.mul_add_tier(r, kg_y.mul_add_tier(g, kb_y * b));
        let cb = kr_cb.mul_add_tier(r, kg_cb.mul_add_tier(g, kb_cb * b)) + offset;
        let cr = kr_cr.mul_add_tier(r, kg_cr.mul_add_tier(g, kb_cr * b)) + offset;
        (y, cb, cr)
    }

    #[arcane]
    pub(super) fn linear_rgb16_to_ycbcr_x8_neon(
        token: NeonToken,
        r: &[u16; 8],
        g: &[u16; 8],
        b: &[u16; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        let (mut oy, mut ocb, mut ocr) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
        for h in 0..2 {
            let lo = h * 4;
            let rr = linear_to_srgb_255_x4(token, u16x4_to_linear(token, r, lo));
            let gg = linear_to_srgb_255_x4(token, u16x4_to_linear(token, g, lo));
            let bb = linear_to_srgb_255_x4(token, u16x4_to_linear(token, b, lo));
            let (y, cb, cr) = ycbcr_x4(token, rr, gg, bb);
            oy[lo..lo + 4].copy_from_slice(&y.to_array());
            ocb[lo..lo + 4].copy_from_slice(&cb.to_array());
            ocr[lo..lo + 4].copy_from_slice(&cr.to_array());
        }
        (oy, ocb, ocr)
    }

    #[arcane]
    pub(super) fn linear_rgbf32_to_ycbcr_x8_neon(
        token: NeonToken,
        r: &[f32; 8],
        g: &[f32; 8],
        b: &[f32; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        let (mut oy, mut ocb, mut ocr) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
        let load = |c: &[f32; 8], lo: usize| {
            F32x4::from_array_t(token, [c[lo], c[lo + 1], c[lo + 2], c[lo + 3]])
        };
        for h in 0..2 {
            let lo = h * 4;
            let rr = linear_to_srgb_255_x4(token, clamp_unit_x4(token, load(r, lo)));
            let gg = linear_to_srgb_255_x4(token, clamp_unit_x4(token, load(g, lo)));
            let bb = linear_to_srgb_255_x4(token, clamp_unit_x4(token, load(b, lo)));
            let (y, cb, cr) = ycbcr_x4(token, rr, gg, bb);
            oy[lo..lo + 4].copy_from_slice(&y.to_array());
            ocb[lo..lo + 4].copy_from_slice(&cb.to_array());
            ocr[lo..lo + 4].copy_from_slice(&cr.to_array());
        }
        (oy, ocb, ocr)
    }
}

/// Constructor-selected conversion tier, reused across all strip rows and batches.
/// The methods call the original kernels, preserving their arithmetic graph.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LinearDispatch {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    V3(archmage::X64V3Token),
    #[cfg(target_arch = "aarch64")]
    Neon(archmage::NeonToken),
}

impl LinearDispatch {
    pub(crate) fn summon() -> Self {
        #[cfg(target_arch = "x86_64")]
        if let Some(token) = archmage::X64V3Token::summon() {
            return Self::V3(token);
        }
        #[cfg(target_arch = "aarch64")]
        {
            use archmage::SimdToken as _;
            if let Some(token) = archmage::NeonToken::summon() {
                return Self::Neon(token);
            }
        }
        Self::Scalar
    }

    #[inline(always)]
    pub(crate) fn linear_to_srgb_255_x8(self, x: &[f32; 8]) -> [f32; 8] {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::V3(token) => simd_fused::linear_to_srgb_255_x8_v3(token, x),
            #[cfg(target_arch = "aarch64")]
            Self::Neon(token) => simd_fused_neon::linear_to_srgb_255_x8_neon(token, x),
            Self::Scalar => linear_to_srgb_255_x8_scalar(x),
        }
    }

    #[inline(always)]
    pub(crate) fn linear_u16_to_srgb_255_x8(self, values: &[u16; 8]) -> [f32; 8] {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::V3(token) => simd_fused::linear_u16_to_srgb_255_x8_v3(token, values),
            #[cfg(target_arch = "aarch64")]
            Self::Neon(token) => simd_fused_neon::linear_u16_to_srgb_255_x8_neon(token, values),
            Self::Scalar => linear_u16_to_srgb_255_x8_scalar(values),
        }
    }

    #[inline(always)]
    pub(crate) fn linear_rgb16_to_ycbcr_x8(
        self,
        r: &[u16; 8],
        g: &[u16; 8],
        b: &[u16; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::V3(token) => simd_fused::linear_rgb16_to_ycbcr_x8_v3(token, r, g, b),
            #[cfg(target_arch = "aarch64")]
            Self::Neon(token) => simd_fused_neon::linear_rgb16_to_ycbcr_x8_neon(token, r, g, b),
            Self::Scalar => {
                let r = linear_u16_to_srgb_255_x8_scalar(r);
                let g = linear_u16_to_srgb_255_x8_scalar(g);
                let b = linear_u16_to_srgb_255_x8_scalar(b);
                rgb_to_ycbcr_x8_scalar(&r, &g, &b)
            }
        }
    }

    #[inline(always)]
    pub(crate) fn linear_rgbf32_to_ycbcr_x8(
        self,
        r: &[f32; 8],
        g: &[f32; 8],
        b: &[f32; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::V3(token) => simd_fused::linear_rgbf32_to_ycbcr_x8_v3(token, r, g, b),
            #[cfg(target_arch = "aarch64")]
            Self::Neon(token) => simd_fused_neon::linear_rgbf32_to_ycbcr_x8_neon(token, r, g, b),
            Self::Scalar => {
                let r = linear_to_srgb_255_x8_scalar(r);
                let g = linear_to_srgb_255_x8_scalar(g);
                let b = linear_to_srgb_255_x8_scalar(b);
                rgb_to_ycbcr_x8_scalar(&r, &g, &b)
            }
        }
    }
}

/// Convert 8 linear f32 values to sRGB [0, 255], clamping each to [0, 1]
/// first ([`clamp_unit`]).
///
/// Uses fused SIMD on x86_64 (archmage + linear-srgb tokens), scalar elsewhere.
#[cfg(any(test, feature = "__test-utils"))]
#[inline(always)]
pub fn linear_to_srgb_255_x8(x: &[f32; 8]) -> [f32; 8] {
    LinearDispatch::summon().linear_to_srgb_255_x8(x)
}

/// Scalar fallback for linear f32->sRGB x255.
#[inline(always)]
fn linear_to_srgb_255_x8_scalar(x: &[f32; 8]) -> [f32; 8] {
    let mut buf = [0.0f32; 8];
    for i in 0..8 {
        buf[i] = clamp_unit(x[i]);
    }
    linear_srgb::default::linear_to_srgb_slice(&mut buf);
    for i in 0..8 {
        buf[i] *= 255.0;
    }
    buf
}

/// Convert 8 linear u16 values [0, 65535] to sRGB [0, 255].
///
/// Uses fused SIMD on x86_64 (archmage + linear-srgb tokens), scalar elsewhere.
#[cfg(any(test, feature = "__test-utils"))]
#[inline(always)]
pub fn linear_u16_to_srgb_255_x8(values: &[u16; 8]) -> [f32; 8] {
    LinearDispatch::summon().linear_u16_to_srgb_255_x8(values)
}

/// Scalar fallback for linear u16->sRGB x255.
#[inline(always)]
fn linear_u16_to_srgb_255_x8_scalar(values: &[u16; 8]) -> [f32; 8] {
    let mut buf = [0.0f32; 8];
    for i in 0..8 {
        buf[i] = values[i] as f32 / 65535.0;
    }
    linear_srgb::default::linear_to_srgb_slice(&mut buf);
    for i in 0..8 {
        buf[i] *= 255.0;
    }
    buf
}

/// Convert 8 linear RGB16 pixels to 8 Y, 8 Cb, 8 Cr values.
///
/// Takes R, G, B as separate arrays of 8 u16 values.
/// Returns (Y, Cb, Cr) as [f32; 8] arrays.
/// Uses a single SIMD dispatch on x86_64 for the entire u16->sRGB->YCbCr pipeline.
#[cfg(any(test, feature = "__test-utils"))]
#[inline(always)]
pub fn linear_rgb16_to_ycbcr_x8(
    r: &[u16; 8],
    g: &[u16; 8],
    b: &[u16; 8],
) -> ([f32; 8], [f32; 8], [f32; 8]) {
    LinearDispatch::summon().linear_rgb16_to_ycbcr_x8(r, g, b)
}

/// Convert 8 linear RGB f32 pixels to 8 Y, 8 Cb, 8 Cr values.
///
/// Takes R, G, B as separate [f32; 8] arrays (structure-of-arrays layout).
/// Returns (Y, Cb, Cr) as [f32; 8] arrays.
/// Uses a single SIMD dispatch on x86_64 for the entire f32->sRGB->YCbCr pipeline.
#[cfg(any(test, feature = "__test-utils"))]
#[inline(always)]
pub fn linear_rgbf32_to_ycbcr_x8(
    r: &[f32; 8],
    g: &[f32; 8],
    b: &[f32; 8],
) -> ([f32; 8], [f32; 8], [f32; 8]) {
    LinearDispatch::summon().linear_rgbf32_to_ycbcr_x8(r, g, b)
}

/// BT.601 RGB->YCbCr matrix multiply for 8 pixels (SoA layout). Scalar fallback.
#[inline(always)]
fn rgb_to_ycbcr_x8_scalar(
    r: &[f32; 8],
    g: &[f32; 8],
    b: &[f32; 8],
) -> ([f32; 8], [f32; 8], [f32; 8]) {
    let mut y = [0.0f32; 8];
    let mut cb = [0.0f32; 8];
    let mut cr = [0.0f32; 8];
    for i in 0..8 {
        y[i] = YCBCR_R_TO_Y * r[i] + YCBCR_G_TO_Y * g[i] + YCBCR_B_TO_Y * b[i];
        cb[i] = YCBCR_R_TO_CB * r[i] + YCBCR_G_TO_CB * g[i] + YCBCR_B_TO_CB * b[i] + CHROMA_OFFSET;
        cr[i] = YCBCR_R_TO_CR * r[i] + YCBCR_G_TO_CR * g[i] + YCBCR_B_TO_CR * b[i] + CHROMA_OFFSET;
    }
    (y, cb, cr)
}

// ============================================================================
// Reference implementation (accurate, slow)
// ============================================================================

/// Reference sRGB conversion using standard formula with powf, clamping to
/// `[0, 1]` via [`clamp_unit`] to match [`linear_to_srgb_255`].
#[inline]
#[allow(dead_code)]
pub fn linear_to_srgb_reference(x: f32) -> f32 {
    let x = clamp_unit(x);
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }

    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Reference: convert linear f32 to sRGB [0, 255].
#[inline]
#[allow(dead_code)]
pub fn linear_f32_to_srgb_255_reference(x: f32) -> f32 {
    linear_to_srgb_reference(x) * 255.0
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_u16_endpoints() {
        // Black
        assert!((linear_u16_to_srgb_255(0) - 0.0).abs() < 0.001);
        // White
        assert!((linear_u16_to_srgb_255(65535) - 255.0).abs() < 0.001);
        // Linear 0.5 should be ~186 in sRGB (brighter due to gamma)
        let mid = linear_u16_to_srgb_255(32768);
        assert!(mid > 180.0 && mid < 195.0, "mid gray = {}", mid);
    }

    #[test]
    fn test_u16_matches_reference() {
        for i in (0..65536).step_by(256) {
            let linear = i as f32 / 65535.0;
            let result = linear_u16_to_srgb_255(i as u16);
            let ref_val = linear_f32_to_srgb_255_reference(linear);
            let diff = (result - ref_val).abs();
            assert!(
                diff < 0.1,
                "u16 mismatch at {}: result={}, ref={}, diff={}",
                i,
                result,
                ref_val,
                diff
            );
        }
    }

    #[test]
    fn test_f32_fast_accuracy() {
        let mut max_error = 0.0f32;
        let mut max_error_at = 0.0f32;

        for i in 0..1000 {
            let linear = i as f32 / 999.0;
            let fast = linear_f32_to_srgb_255_fast(linear);
            let reference = linear_f32_to_srgb_255_reference(linear);
            let error = (fast - reference).abs();

            if error > max_error {
                max_error = error;
                max_error_at = linear;
            }
        }

        println!("Fast max error: {} at linear={}", max_error, max_error_at);
        assert!(
            max_error < 0.1,
            "Fast approximation error too high: {} at {}",
            max_error,
            max_error_at
        );
    }

    #[test]
    fn test_ycbcr_conversion_u16() {
        // Test that YCbCr conversion produces valid ranges
        let (y, cb, cr) = linear_rgb16_to_ycbcr(32768, 32768, 32768);
        // Mid gray should have Y around 128, Cb/Cr around 128
        assert!(y > 100.0 && y < 200.0, "Y = {}", y);
        assert!(cb > 120.0 && cb < 136.0, "Cb = {}", cb);
        assert!(cr > 120.0 && cr < 136.0, "Cr = {}", cr);

        // Pure red
        let (y, cb, cr) = linear_rgb16_to_ycbcr(65535, 0, 0);
        assert!(y > 50.0 && y < 100.0, "Red Y = {}", y);
        assert!(cb < 128.0, "Red Cb = {}", cb); // Cb should be below neutral
        assert!(cr > 200.0, "Red Cr = {}", cr); // Cr should be high for red
    }

    #[test]
    fn test_out_of_range_clamps() {
        // The linear layouts describe [0, 1]. Reinhard applied only above 1
        // jumped from white at 1.0 to 188 just above it.
        let white = linear_f32_to_srgb_255_fast(1.0);
        for x in [1.000_000_1, 2.0, 10.0, f32::MAX, f32::INFINITY] {
            assert_eq!(linear_f32_to_srgb_255_fast(x), white, "{x}");
        }
        for x in [-0.5, f32::NEG_INFINITY, f32::NAN] {
            assert_eq!(linear_f32_to_srgb_255_fast(x), 0.0, "{x}");
        }
        let lanes = [
            1.000_000_1,
            2.0,
            f32::INFINITY,
            f32::NAN,
            -1.0,
            0.5,
            1.0,
            0.0,
        ];
        let got = linear_to_srgb_255_x8(&lanes);
        let want = lanes.map(linear_f32_to_srgb_255_fast);
        for i in 0..8 {
            assert!(
                (got[i] - want[i]).abs() < 1e-3,
                "lane {i}: {} vs {}",
                got[i],
                want[i]
            );
        }
    }

    #[test]
    fn test_negative_handling() {
        assert_eq!(linear_f32_to_srgb_255_fast(-0.5), 0.0);
        assert_eq!(linear_f32_to_srgb_255_lut(-0.5), 0.0);
        assert_eq!(linear_u16_to_srgb_255(0), 0.0);
    }

    /// Verify that SIMD and scalar paths produce identical results.
    #[test]
    fn test_simd_scalar_parity_u16() {
        let values: [u16; 8] = [0, 1000, 10000, 20000, 32768, 50000, 60000, 65535];
        let simd_result = linear_u16_to_srgb_255_x8(&values);
        for (i, &v) in values.iter().enumerate() {
            let scalar_result = linear_u16_to_srgb_255(v);
            let diff = (simd_result[i] - scalar_result).abs();
            assert!(
                diff < 0.01,
                "u16 SIMD/scalar mismatch at {}: simd={}, scalar={}, diff={}",
                v,
                simd_result[i],
                scalar_result,
                diff
            );
        }
    }

    /// Verify that SIMD and scalar YCbCr paths produce identical results.
    #[test]
    fn test_simd_scalar_parity_rgb16_ycbcr() {
        let r: [u16; 8] = [65535, 0, 0, 32768, 10000, 50000, 20000, 40000];
        let g: [u16; 8] = [0, 65535, 0, 32768, 20000, 30000, 50000, 10000];
        let b: [u16; 8] = [0, 0, 65535, 32768, 40000, 10000, 30000, 60000];

        let (y_simd, cb_simd, cr_simd) = linear_rgb16_to_ycbcr_x8(&r, &g, &b);

        for i in 0..8 {
            let (y_scalar, cb_scalar, cr_scalar) = linear_rgb16_to_ycbcr(r[i], g[i], b[i]);
            let y_diff = (y_simd[i] - y_scalar).abs();
            let cb_diff = (cb_simd[i] - cb_scalar).abs();
            let cr_diff = (cr_simd[i] - cr_scalar).abs();
            assert!(
                y_diff < 0.05 && cb_diff < 0.05 && cr_diff < 0.05,
                "RGB16 YCbCr SIMD/scalar mismatch at pixel {}: Y diff={}, Cb diff={}, Cr diff={}",
                i,
                y_diff,
                cb_diff,
                cr_diff
            );
        }
    }

    /// Benchmark-style test to compare performance
    #[test]
    fn bench_conversion_methods() {
        use std::time::Instant;

        const ITERATIONS: usize = 1_000_000;

        // Generate test data
        let test_values: Vec<f32> = (0..1000).map(|i| i as f32 / 999.0).collect();
        let test_u16: Vec<u16> = (0..1000).map(|i| (i * 65) as u16).collect();

        // Warm up caches
        for &v in &test_values {
            let _ = linear_f32_to_srgb_255_reference(v);
            let _ = linear_f32_to_srgb_255_fast(v);
        }
        for &v in &test_u16 {
            let _ = linear_u16_to_srgb_255(v);
        }

        // Benchmark reference (powf)
        let start = Instant::now();
        let mut sum = 0.0f32;
        for _ in 0..ITERATIONS / 1000 {
            for &v in &test_values {
                sum += linear_f32_to_srgb_255_reference(v);
            }
        }
        let ref_time = start.elapsed();
        println!("Reference (powf): {:?}, sum={}", ref_time, sum);

        // Benchmark fast (linear-srgb crate)
        let start = Instant::now();
        let mut sum = 0.0f32;
        for _ in 0..ITERATIONS / 1000 {
            for &v in &test_values {
                sum += linear_f32_to_srgb_255_fast(v);
            }
        }
        let fast_time = start.elapsed();
        println!("Fast (linear-srgb): {:?}, sum={}", fast_time, sum);

        // Benchmark u16 conversion
        let start = Instant::now();
        let mut sum = 0.0f32;
        for _ in 0..ITERATIONS / 1000 {
            for &v in &test_u16 {
                sum += linear_u16_to_srgb_255(v);
            }
        }
        let u16_time = start.elapsed();
        println!("U16 conversion: {:?}, sum={}", u16_time, sum);

        // Print speedups
        let ref_ns = ref_time.as_nanos() as f64;
        println!(
            "\nSpeedups vs reference:\n  Fast: {:.1}x\n  U16: {:.1}x",
            ref_ns / fast_time.as_nanos() as f64,
            ref_ns / u16_time.as_nanos() as f64
        );
    }

    #[test]
    fn test_linear_to_srgb_reference_matches_fast_including_clamps_and_nonfinite() {
        let exact_cases = [
            (-1.0f32, 0.0f32),
            (-0.0, 0.0),
            (0.0, 0.0),
            (1.0, 255.0),
            (2.0, 255.0),
            (f32::INFINITY, 255.0),
            (f32::NEG_INFINITY, 0.0),
            (f32::NAN, 0.0),
        ];
        for (input, expected) in exact_cases {
            let fast = linear_to_srgb_255(input);
            let reference = linear_f32_to_srgb_255_reference(input);
            assert_eq!(fast, expected, "fast mismatch for {input:?}");
            assert_eq!(reference, expected, "reference mismatch for {input:?}");
        }

        for input in [0.001f32, 0.003_130_8, 0.01, 0.2, 0.5, 0.9] {
            let fast = linear_to_srgb_255(input);
            let reference = linear_f32_to_srgb_255_reference(input);
            assert!(
                (fast - reference).abs() < 0.05,
                "mismatch at {input}: fast={fast}, ref={reference}"
            );
        }
    }
}

#[cfg(test)]
mod arm_linear_lut_tests {
    use super::*;

    /// The four fused `*_x8` kernels must agree with their scalar twins on
    /// whatever tier this host dispatches to.
    ///
    /// These had NO aarch64 arm — x86 dispatched a fused SIMD path and ARM fell
    /// through to scalar. The ARM kernels added alongside are built on
    /// `linear_srgb::tokens::x4` rather than `x8`, because the entire
    /// `tokens::x8` module is x86-only, so they run the 4-wide transfer twice
    /// per 8 values. That is a different decomposition from the x86 body, which
    /// is exactly why it needs checking rather than assuming.
    ///
    /// Inputs deliberately span the sRGB piecewise knee (0.0031308), the
    /// linear segment below it, the power segment above, exact 0 and 1, and
    /// values > 1 that hit the clamp — a transfer curve can agree in
    /// midtones while a branch or a clamp is wrong at a boundary.
    fn probe_f32() -> [f32; 8] {
        [0.0, 0.001, 0.0031308, 0.01, 0.2, 0.5, 1.0, 4.0]
    }
    fn probe_u16() -> [u16; 8] {
        [0, 1, 205, 512, 13107, 32768, 60000, 65535]
    }

    #[test]
    fn linear_to_srgb_255_x8_matches_scalar() {
        let x = probe_f32();
        let got = linear_to_srgb_255_x8(&x);
        let want = linear_to_srgb_255_x8_scalar(&x);
        for i in 0..8 {
            assert!(
                (got[i] - want[i]).abs() < 1e-3,
                "lane {i}: dispatched {} vs scalar {}",
                got[i],
                want[i]
            );
        }
    }

    #[test]
    fn linear_u16_to_srgb_255_x8_matches_scalar() {
        let v = probe_u16();
        let got = linear_u16_to_srgb_255_x8(&v);
        let want = linear_u16_to_srgb_255_x8_scalar(&v);
        for i in 0..8 {
            assert!(
                (got[i] - want[i]).abs() < 1e-3,
                "lane {i}: dispatched {} vs scalar {}",
                got[i],
                want[i]
            );
        }
    }

    #[test]
    fn linear_rgb16_to_ycbcr_x8_matches_scalar() {
        let r = probe_u16();
        let g = [65535u16, 60000, 32768, 13107, 512, 205, 1, 0];
        let b = [512u16, 0, 65535, 1, 32768, 13107, 60000, 205];
        let (y, cb, cr) = linear_rgb16_to_ycbcr_x8(&r, &g, &b);
        // The wrapper's own scalar fallback path, composed the same way.
        let (wy, wcb, wcr) = {
            let rs = linear_u16_to_srgb_255_x8_scalar(&r);
            let gs = linear_u16_to_srgb_255_x8_scalar(&g);
            let bs = linear_u16_to_srgb_255_x8_scalar(&b);
            rgb_to_ycbcr_x8_scalar(&rs, &gs, &bs)
        };
        for i in 0..8 {
            assert!(
                (y[i] - wy[i]).abs() < 1e-3,
                "Y lane {i}: {} vs {}",
                y[i],
                wy[i]
            );
            assert!(
                (cb[i] - wcb[i]).abs() < 1e-3,
                "Cb lane {i}: {} vs {}",
                cb[i],
                wcb[i]
            );
            assert!(
                (cr[i] - wcr[i]).abs() < 1e-3,
                "Cr lane {i}: {} vs {}",
                cr[i],
                wcr[i]
            );
        }
    }

    #[test]
    fn linear_rgbf32_to_ycbcr_x8_matches_scalar() {
        let r = probe_f32();
        let g = [4.0f32, 1.0, 0.5, 0.2, 0.01, 0.0031308, 0.001, 0.0];
        let b = [0.2f32, 0.0, 4.0, 0.001, 0.5, 0.01, 1.0, 0.0031308];
        let (y, cb, cr) = linear_rgbf32_to_ycbcr_x8(&r, &g, &b);
        let (wy, wcb, wcr) = {
            let rs = linear_to_srgb_255_x8_scalar(&r);
            let gs = linear_to_srgb_255_x8_scalar(&g);
            let bs = linear_to_srgb_255_x8_scalar(&b);
            rgb_to_ycbcr_x8_scalar(&rs, &gs, &bs)
        };
        for i in 0..8 {
            assert!(
                (y[i] - wy[i]).abs() < 1e-3,
                "Y lane {i}: {} vs {}",
                y[i],
                wy[i]
            );
            assert!(
                (cb[i] - wcb[i]).abs() < 1e-3,
                "Cb lane {i}: {} vs {}",
                cb[i],
                wcb[i]
            );
            assert!(
                (cr[i] - wcr[i]).abs() < 1e-3,
                "Cr lane {i}: {} vs {}",
                cr[i],
                wcr[i]
            );
        }
    }
}
