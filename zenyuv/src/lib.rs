//! SIMD-optimized RGB->YCbCr color matrix conversion.
//!
//! Supports BT.601, BT.709, and BT.2020 matrices in both full and limited
//! (studio) range, plus libwebp's `WebpEncoder` matrix for limited range
//! (`Range::Full` falls back to canonical BT.601). Public encode API covers
//! 4:4:4, 4:2:0 (box-average and Sharp YUV), and Y-only 4:2:0. Decode kernels
//! exist in the crate under `cfg(test)` only and are not yet part of the
//! public API.
//!
//! # Dispatch tiers
//!
//! - **x86-64 AVX2** -- `#[arcane]` `pmaddwd` kernels (32 pixels/iter for 4:4:4,
//!   2×32 fused Y+chroma for 4:2:0). Entry point selected at runtime via
//!   `X64V3Token::summon()`.
//! - **aarch64 NEON** -- `#[arcane]` `vld3q_u8` 4:4:4 kernel (16 pixels/iter).
//! - **wasm32 SIMD128** -- `#[arcane]` SIMD128 kernels (8 pixels/iter for 4:4:4,
//!   2×8 fused Y+chroma for 4:2:0).
//! - **Generic fallback** -- `magetypes` `i32x8` fixed-point via
//!   `#[magetypes(v3, neon, wasm128, scalar)]`, bit-identical to the native
//!   kernels across every tier.
//!
//! # Example
//!
//! ```
//! use imgref::{ImgRef, ImgRefMut};
//! use zenyuv::{YuvContext, Range, Matrix};
//!
//! let mut ctx = YuvContext::new(Range::Full, Matrix::Bt601);
//!
//! // Encode: RGB -> YCbCr 4:2:0
//! let rgb = vec![128u8; 64 * 64 * 3];
//! let mut y = vec![0u8; 64 * 64];
//! let mut cb = vec![0u8; 32 * 32];
//! let mut cr = vec![0u8; 32 * 32];
//! ctx.encode_420_u8(
//!     ImgRef::new(&rgb[..], 64 * 3, 64),
//!     ImgRefMut::new(&mut y[..], 64, 64),
//!     ImgRefMut::new(&mut cb[..], 32, 32),
//!     ImgRefMut::new(&mut cr[..], 32, 32),
//! )
//! .unwrap();
//! ```

#![no_std]
#![forbid(unsafe_code)]

whereat::define_at_crate_info!(path = "zenyuv/");

// ── Modules ────────────────────────────────────────────────────────────────

pub mod context;
// Decode exists only as the inverse that encode tests round-trip through. No zen crate
// called it, and its SIMD and scalar paths disagree on tail rounding, so it isn't built
// outside tests.
#[cfg(test)]
mod decode;
#[cfg(test)]
mod decode_generic;
mod encode;
mod encode_generic;
mod error;
pub mod sharp;
pub(crate) mod types;

#[cfg(target_arch = "x86_64")]
mod avx2_encode;

#[cfg(target_arch = "aarch64")]
mod neon_encode;

#[cfg(target_arch = "wasm32")]
mod wasm_encode;

// ── Public re-exports ──────────────────────────────────────────────────────

pub use context::{DEFAULT_MAX_PIXELS, YuvContext};
pub use error::YuvError;
pub use sharp::SharpYuvConfig;
pub use types::{Matrix, Range};

// ── Shared utilities ───────────────────────────────────────────────────────

#[cfg(test)]
#[inline(always)]
fn clamp_round(v: f32) -> u8 {
    let r = v.round() as i32;
    r.clamp(0, 255) as u8
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
extern crate alloc;
#[cfg(test)]
extern crate std;

#[cfg(test)]
mod strided_tests;
#[cfg(test)]
mod tight_for_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tight_for_tests::*;
    fn ctx() -> YuvContext {
        YuvContext::new(Range::Full, Matrix::Bt601)
    }
    #[allow(dead_code)]
    fn ctx_limited() -> YuvContext {
        YuvContext::new(Range::Limited, Matrix::Bt601)
    }
    use alloc::{string::ToString, vec, vec::Vec};
    use std::eprintln;

    #[test]
    fn yuv_context_stack_size() {
        let size = core::mem::size_of::<YuvContext>();
        eprintln!("YuvContext size: {size} bytes");
        assert!(
            size <= 256,
            "YuvContext is {size} bytes — too large for stack"
        );
    }

    fn make_pattern(width: usize, height: usize) -> Vec<u8> {
        let mut rgb = vec![0u8; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                let i = (y * width + x) * 3;
                rgb[i] = ((x * 7 + y * 3) & 0xff) as u8;
                rgb[i + 1] = (((x * 3) ^ (y * 11)) & 0xff) as u8;
                rgb[i + 2] = (((x + y) * 5) & 0xff) as u8;
            }
        }
        rgb
    }

    fn mean_abs_err(a: &[u8], b: &[u8]) -> f64 {
        let mut s = 0u64;
        for (x, y) in a.iter().zip(b.iter()) {
            s += x.abs_diff(*y) as u64;
        }
        s as f64 / a.len() as f64
    }

    fn max_abs_err(a: &[u8], b: &[u8]) -> u32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| x.abs_diff(*y) as u32)
            .max()
            .unwrap_or(0)
    }

    #[test]
    fn yuv444_matches_yuv_crate() {
        let (w, h) = (123, 45);
        let rgb = make_pattern(w, h);
        let n = w * h;

        let mut y = vec![0u8; n];
        let mut cb = vec![0u8; n];
        let mut cr = vec![0u8; n];
        {
            let mut c = ctx();
            c.t_encode_444_u8(&rgb, &mut y, &mut cb, &mut cr, w, h);
        }

        let mut ref_img =
            yuv::YuvPlanarImageMut::alloc(w as u32, h as u32, yuv::YuvChromaSubsampling::Yuv444);
        yuv::rgb_to_yuv444(
            &mut ref_img,
            &rgb,
            (w * 3) as u32,
            yuv::YuvRange::Full,
            yuv::YuvStandardMatrix::Bt601,
            yuv::YuvConversionMode::Professional,
        )
        .unwrap();

        let ry = ref_img.y_plane.borrow();
        let ru = ref_img.u_plane.borrow();
        let rv = ref_img.v_plane.borrow();

        assert!(max_abs_err(&y, ry) <= 1, "Y max err > 1");
        assert!(max_abs_err(&cb, ru) <= 1, "Cb max err > 1");
        assert!(max_abs_err(&cr, rv) <= 1, "Cr max err > 1");
        assert!(mean_abs_err(&y, ry) < 0.05);
        assert!(mean_abs_err(&cb, ru) < 0.05);
        assert!(mean_abs_err(&cr, rv) < 0.05);
    }

    #[test]
    fn yuv420_matches_yuv_crate() {
        let (w, h) = (124, 46);
        let rgb = make_pattern(w, h);
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);

        let mut y = vec![0u8; w * h];
        let mut cb = vec![0u8; cw * ch];
        let mut cr = vec![0u8; cw * ch];
        {
            let mut c = ctx();
            c.t_encode_420_u8(&rgb, &mut y, &mut cb, &mut cr, w, h);
        }

        let mut ref_img =
            yuv::YuvPlanarImageMut::alloc(w as u32, h as u32, yuv::YuvChromaSubsampling::Yuv420);
        yuv::rgb_to_yuv420(
            &mut ref_img,
            &rgb,
            (w * 3) as u32,
            yuv::YuvRange::Full,
            yuv::YuvStandardMatrix::Bt601,
            yuv::YuvConversionMode::Professional,
        )
        .unwrap();

        let ry = ref_img.y_plane.borrow();
        let ru = ref_img.u_plane.borrow();
        let rv = ref_img.v_plane.borrow();

        let y_max = max_abs_err(&y, ry);
        let cb_max = max_abs_err(&cb, ru);
        let cr_max = max_abs_err(&cr, rv);
        let cb_mean = mean_abs_err(&cb, ru);
        let cr_mean = mean_abs_err(&cr, rv);
        eprintln!(
            "420 parity: Y max={y_max} Cb max={cb_max} mean={cb_mean:.4} Cr max={cr_max} mean={cr_mean:.4}"
        );
        assert!(y_max <= 1, "Y max err {y_max} > 1");
        assert!(cb_max <= 3, "Cb max err {cb_max} > 3");
        assert!(cr_max <= 3, "Cr max err {cr_max} > 3");
        assert!(cb_mean < 0.3, "Cb mean err {cb_mean} > 0.3");
        assert!(cr_mean < 0.3, "Cr mean err {cr_mean} > 0.3");
    }

    #[test]
    fn clamp_boundaries_white_and_black() {
        let rgb: Vec<u8> = [[0u8, 0, 0], [255, 255, 255]]
            .iter()
            .flatten()
            .copied()
            .collect();
        let mut y = [0u8; 2];
        let mut cb = [0u8; 2];
        let mut cr = [0u8; 2];
        {
            let mut c = ctx();
            c.t_encode_444_u8(&rgb, &mut y, &mut cb, &mut cr, 2, 1);
        }
        assert_eq!(y, [0, 255]);
        assert_eq!(cb, [128, 128]);
        assert_eq!(cr, [128, 128]);
    }

    /// All combinations of Matrix × Range that must produce byte-identical
    /// output across SIMD dispatch tiers.
    /// Matrix × Range combinations that have a clean canonical (Kr, Kb)
    /// decomposition. Used for f64-reference exhaustive accuracy tests
    /// where we compare zenyuv's integer kernel against a `kr * r + kg * g
    /// + kb * b` ground truth.
    const ALL_MATRIX_RANGE: &[(Matrix, Range, &str)] = &[
        (Matrix::Bt601, Range::Full, "BT.601 Full"),
        (Matrix::Bt601, Range::Limited, "BT.601 Limited"),
        (Matrix::Bt709, Range::Full, "BT.709 Full"),
        (Matrix::Bt709, Range::Limited, "BT.709 Limited"),
        (Matrix::Bt2020, Range::Full, "BT.2020 Full"),
        (Matrix::Bt2020, Range::Limited, "BT.2020 Limited"),
    ];

    /// Every Matrix × Range combination the dispatch-parity tests must
    /// cover, including [`Matrix::WebpEncoder`] which is empirical and
    /// has no canonical (Kr, Kb) — so we test it for SIMD-tier byte
    /// equivalence here, but pin its values directly against libwebp's
    /// reference in `webp_encoder_matches_libwebp_kwebp_matrix` rather
    /// than against a derived f64 ground truth.
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128", feature = "__dev")
    ))]
    const ALL_DISPATCH_MATRIX_RANGE: &[(Matrix, Range, &str)] = &[
        (Matrix::Bt601, Range::Full, "BT.601 Full"),
        (Matrix::Bt601, Range::Limited, "BT.601 Limited"),
        (Matrix::Bt709, Range::Full, "BT.709 Full"),
        (Matrix::Bt709, Range::Limited, "BT.709 Limited"),
        (Matrix::Bt2020, Range::Full, "BT.2020 Full"),
        (Matrix::Bt2020, Range::Limited, "BT.2020 Limited"),
        (Matrix::WebpEncoder, Range::Limited, "WebpEncoder Limited"),
    ];

    /// Verify all SIMD dispatch tiers produce BYTE-IDENTICAL output for 4:4:4
    /// across every matrix and range combination. All tiers use the same
    /// 15-bit fixed-point integer math → any drift is a bug.
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128", feature = "__dev")
    ))]
    #[test]
    fn yuv444_dispatch_parity() {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        // Odd dimensions to exercise the scalar tail.
        let (w, h) = (257, 129);
        let rgb = make_pattern(w, h);
        let n = w * h;

        for &(matrix, range, name) in ALL_DISPATCH_MATRIX_RANGE {
            let mut y_ref = vec![0u8; n];
            let mut cb_ref = vec![0u8; n];
            let mut cr_ref = vec![0u8; n];
            {
                let mut c = YuvContext::new(range, matrix);
                c.t_encode_444_u8(&rgb, &mut y_ref, &mut cb_ref, &mut cr_ref, w, h);
            }

            let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
                let mut y = vec![0u8; n];
                let mut cb = vec![0u8; n];
                let mut cr = vec![0u8; n];
                {
                    let mut c = YuvContext::new(range, matrix);
                    c.t_encode_444_u8(&rgb, &mut y, &mut cb, &mut cr, w, h);
                }
                assert_eq!(y, y_ref, "{name}: Y not byte-identical at {perm}");
                assert_eq!(cb, cb_ref, "{name}: Cb not byte-identical at {perm}");
                assert_eq!(cr, cr_ref, "{name}: Cr not byte-identical at {perm}");
            });
            std::eprintln!("yuv444 dispatch parity ({name}): {report}");
            assert!(report.permutations_run >= 2, "need at least 2 permutations");
        }
    }

    /// Verify all SIMD dispatch tiers produce BYTE-IDENTICAL output for 4:2:0
    /// across every matrix and range combination. Odd dimensions exercise
    /// the scalar tail + odd-row chroma path.
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128", feature = "__dev")
    ))]
    #[test]
    fn yuv420_dispatch_parity() {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        // Odd dimensions: tests width tail (33 cols not fitting in 32-wide SIMD),
        // odd height, and the odd-last-row chroma fallback.
        let (w, h) = (257usize, 129usize);
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let rgb = make_pattern(w, h);

        for &(matrix, range, name) in ALL_DISPATCH_MATRIX_RANGE {
            let mut y_ref = vec![0u8; w * h];
            let mut cb_ref = vec![0u8; cw * ch];
            let mut cr_ref = vec![0u8; cw * ch];
            {
                let mut c = YuvContext::new(range, matrix);
                c.t_encode_420_u8(&rgb, &mut y_ref, &mut cb_ref, &mut cr_ref, w, h);
            }

            let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
                let mut y = vec![0u8; w * h];
                let mut cb = vec![0u8; cw * ch];
                let mut cr = vec![0u8; cw * ch];
                {
                    let mut c = YuvContext::new(range, matrix);
                    c.t_encode_420_u8(&rgb, &mut y, &mut cb, &mut cr, w, h);
                }
                assert_eq!(y, y_ref, "{name}: Y not byte-identical at {perm}");
                assert_eq!(cb, cb_ref, "{name}: Cb not byte-identical at {perm}");
                assert_eq!(cr, cr_ref, "{name}: Cr not byte-identical at {perm}");
            });
            std::eprintln!("yuv420 dispatch parity ({name}): {report}");
            assert!(report.permutations_run >= 2, "need at least 2 permutations");
        }
    }

    /// Reference implementation using f64 (not f32) for maximum precision.
    /// Bit-exactness to this reference is NOT expected — our integer math has
    /// ±1 rounding differences from true f64. This is our accuracy ceiling.
    fn ycbcr_reference_f64(r: u8, g: u8, b: u8, matrix: Matrix, range: Range) -> (u8, u8, u8) {
        let (kr, kb) = match matrix {
            Matrix::Bt601 => (0.299f64, 0.114),
            Matrix::Bt709 => (0.2126, 0.0722),
            Matrix::Bt2020 => (0.2627, 0.0593),
            // WebpEncoder doesn't decompose cleanly to (Kr, Kb); the
            // exhaustive f64-reference tests iterate ALL_MATRIX_RANGE
            // (canonical only) so this arm is never reached. Falls back
            // to canonical Bt601 to keep the function total instead of
            // panicking — matches `Matrix::kr_kb()` policy.
            Matrix::WebpEncoder => (0.299f64, 0.114),
        };
        let kg = 1.0 - kr - kb;
        let (rf, gf, bf) = (r as f64, g as f64, b as f64);

        let (y, cb, cr) = match range {
            Range::Full => {
                let y = kr * rf + kg * gf + kb * bf;
                let cb =
                    -0.5 * kr / (1.0 - kb) * rf + -0.5 * kg / (1.0 - kb) * gf + 0.5 * bf + 128.0;
                let cr =
                    0.5 * rf + -0.5 * kg / (1.0 - kr) * gf + -0.5 * kb / (1.0 - kr) * bf + 128.0;
                (y, cb, cr)
            }
            Range::Limited => {
                let sy = 219.0 / 255.0;
                let suv = 224.0 / 255.0;
                let y = (kr * rf + kg * gf + kb * bf) * sy + 16.0;
                let cb = (-0.5 * kr / (1.0 - kb) * rf + -0.5 * kg / (1.0 - kb) * gf + 0.5 * bf)
                    * suv
                    + 128.0;
                let cr = (0.5 * rf + -0.5 * kg / (1.0 - kr) * gf + -0.5 * kb / (1.0 - kr) * bf)
                    * suv
                    + 128.0;
                (y, cb, cr)
            }
        };

        let clamp = |v: f64| -> u8 { (v.round() as i32).clamp(0, 255) as u8 };
        (clamp(y), clamp(cb), clamp(cr))
    }

    /// Exhaustive single-pixel precision: all 256^3 RGB inputs through 4:4:4.
    #[test]
    #[ignore]
    fn exhaustive_all_rgb_values() {
        let mut max_diff_y = 0u8;
        let mut max_diff_cb = 0u8;
        let mut max_diff_cr = 0u8;

        for g in 0..=255u8 {
            for b in 0..=255u8 {
                let mut rgb = [0u8; 256 * 3];
                for r in 0..=255u8 {
                    rgb[r as usize * 3] = r;
                    rgb[r as usize * 3 + 1] = g;
                    rgb[r as usize * 3 + 2] = b;
                }
                let mut y = [0u8; 256];
                let mut cb_arr = [0u8; 256];
                let mut cr_arr = [0u8; 256];
                {
                    let mut c = ctx();
                    c.t_encode_444_u8(&rgb, &mut y, &mut cb_arr, &mut cr_arr, 256, 1);
                }

                for r in 0..=255u8 {
                    let rf = r as f32;
                    let gf = g as f32;
                    let bf = b as f32;
                    let y_ref = clamp_round(0.299 * rf + 0.587 * gf + 0.114 * bf);
                    let cb_ref = clamp_round(-0.168_736 * rf + -0.331_264 * gf + 0.5 * bf + 128.0);
                    let cr_ref = clamp_round(0.5 * rf + -0.418_688 * gf + -0.081_312 * bf + 128.0);

                    let dy = y[r as usize].abs_diff(y_ref);
                    let dcb = cb_arr[r as usize].abs_diff(cb_ref);
                    let dcr = cr_arr[r as usize].abs_diff(cr_ref);
                    max_diff_y = max_diff_y.max(dy);
                    max_diff_cb = max_diff_cb.max(dcb);
                    max_diff_cr = max_diff_cr.max(dcr);

                    assert!(
                        dy <= 1 && dcb <= 1 && dcr <= 1,
                        "R={r} G={g} B={b}: Y {}/{y_ref} Cb {}/{cb_ref} Cr {}/{cr_ref}",
                        y[r as usize],
                        cb_arr[r as usize],
                        cr_arr[r as usize],
                    );
                }
            }
        }
        std::eprintln!(
            "exhaustive 256^3: max diff Y={max_diff_y} Cb={max_diff_cb} Cr={max_diff_cr}"
        );
    }

    /// Exhaustive 4:4:4 accuracy for ALL Matrix × Range combinations against
    /// f64 reference. Integer fixed-point should be within ±1 of true f64 at
    /// every RGB input.
    #[test]
    #[ignore]
    fn exhaustive_all_matrix_range_444() {
        for &(matrix, range, name) in ALL_MATRIX_RANGE {
            let mut ctx_combo = YuvContext::new(range, matrix);
            let mut max_diff_y = 0u8;
            let mut max_diff_cb = 0u8;
            let mut max_diff_cr = 0u8;
            let mut sum_y = 0u64;
            let mut sum_cb = 0u64;
            let mut sum_cr = 0u64;

            for g in 0..=255u8 {
                for b in 0..=255u8 {
                    let mut rgb = [0u8; 256 * 3];
                    for r in 0..=255u8 {
                        rgb[r as usize * 3] = r;
                        rgb[r as usize * 3 + 1] = g;
                        rgb[r as usize * 3 + 2] = b;
                    }
                    let mut y = [0u8; 256];
                    let mut cb = [0u8; 256];
                    let mut cr = [0u8; 256];
                    ctx_combo.t_encode_444_u8(&rgb, &mut y, &mut cb, &mut cr, 256, 1);

                    for r in 0..=255u8 {
                        let (y_ref, cb_ref, cr_ref) = ycbcr_reference_f64(r, g, b, matrix, range);
                        let dy = y[r as usize].abs_diff(y_ref);
                        let dcb = cb[r as usize].abs_diff(cb_ref);
                        let dcr = cr[r as usize].abs_diff(cr_ref);
                        max_diff_y = max_diff_y.max(dy);
                        max_diff_cb = max_diff_cb.max(dcb);
                        max_diff_cr = max_diff_cr.max(dcr);
                        sum_y += dy as u64;
                        sum_cb += dcb as u64;
                        sum_cr += dcr as u64;
                        assert!(
                            dy <= 1 && dcb <= 1 && dcr <= 1,
                            "{name} R={r} G={g} B={b}: Y {}/{y_ref} Cb {}/{cb_ref} Cr {}/{cr_ref}",
                            y[r as usize],
                            cb[r as usize],
                            cr[r as usize],
                        );
                    }
                }
            }
            let total = 256u64.pow(3);
            std::eprintln!(
                "{name}: max Y={max_diff_y} Cb={max_diff_cb} Cr={max_diff_cr} | mean Y={:.5} Cb={:.5} Cr={:.5}",
                sum_y as f64 / total as f64,
                sum_cb as f64 / total as f64,
                sum_cr as f64 / total as f64,
            );
        }
    }

    /// Exhaustive 4:2:0 accuracy on uniform 2×2 blocks (R=G=B same across block).
    /// Covers all 256³ RGB values through the chroma averaging path.
    #[test]
    #[ignore]
    fn exhaustive_all_matrix_range_420_uniform() {
        for &(matrix, range, name) in ALL_MATRIX_RANGE {
            let mut ctx_combo = YuvContext::new(range, matrix);
            let mut max_diff_y = 0u8;
            let mut max_diff_cb = 0u8;
            let mut max_diff_cr = 0u8;

            // Build a 256×2 image where each column is a constant 2×2 block
            // with varying (R, G, B). Iterate over G, B; encode all 256 R at once.
            for g in 0..=255u8 {
                for b in 0..=255u8 {
                    let mut rgb = vec![0u8; 256 * 2 * 3];
                    for row in 0..2 {
                        for r in 0..=255u8 {
                            let p = (row * 256 + r as usize) * 3;
                            rgb[p] = r;
                            rgb[p + 1] = g;
                            rgb[p + 2] = b;
                        }
                    }
                    let mut y = [0u8; 256 * 2];
                    let mut cb = [0u8; 128];
                    let mut cr = [0u8; 128];
                    ctx_combo.t_encode_420_u8(&rgb, &mut y, &mut cb, &mut cr, 256, 2);

                    // For each 2×2 block, verify against f64 reference.
                    // With uniform R/G/B across the block, the chroma average
                    // equals the pixel value exactly (avg_epu8 is identity).
                    for block_x in 0..128 {
                        let r0 = (block_x * 2) as u8;
                        let r1 = (block_x * 2 + 1) as u8;
                        // Y values should match 4:4:4 exactly.
                        let (y_ref0, _, _) = ycbcr_reference_f64(r0, g, b, matrix, range);
                        let (y_ref1, _, _) = ycbcr_reference_f64(r1, g, b, matrix, range);
                        let dy0 = y[block_x * 2].abs_diff(y_ref0);
                        let dy1 = y[block_x * 2 + 1].abs_diff(y_ref1);
                        max_diff_y = max_diff_y.max(dy0).max(dy1);

                        // Chroma: f64 reference using the average of the 4 RGB values.
                        // For uniform block: avg_r = (r0 + r1) / 2 rounded.
                        let avg_r = (r0 as f64 + r1 as f64) / 2.0;
                        let (_, cb_ref, cr_ref) =
                            chroma_reference_f64(avg_r, g as f64, b as f64, matrix, range);
                        let dcb = cb[block_x].abs_diff(cb_ref);
                        let dcr = cr[block_x].abs_diff(cr_ref);
                        max_diff_cb = max_diff_cb.max(dcb);
                        max_diff_cr = max_diff_cr.max(dcr);
                        // 4:2:0 chroma can differ by up to 2 from true f64 due
                        // to the two-step avg_epu8 + maddubs rounding sequence.
                        assert!(
                            dcb <= 2 && dcr <= 2,
                            "{name} block R=[{r0},{r1}] G={g} B={b}: Cb {}/{cb_ref} Cr {}/{cr_ref}",
                            cb[block_x],
                            cr[block_x],
                        );
                    }
                }
            }
            std::eprintln!(
                "{name} 4:2:0 uniform: max Y={max_diff_y} Cb={max_diff_cb} Cr={max_diff_cr}"
            );
        }
    }

    /// f64 reference for chroma only (averaged RGB input).
    fn chroma_reference_f64(
        rf: f64,
        gf: f64,
        bf: f64,
        matrix: Matrix,
        range: Range,
    ) -> (u8, u8, u8) {
        let (kr, kb) = match matrix {
            Matrix::Bt601 => (0.299f64, 0.114),
            Matrix::Bt709 => (0.2126, 0.0722),
            Matrix::Bt2020 => (0.2627, 0.0593),
            // WebpEncoder doesn't decompose cleanly to (Kr, Kb); the
            // exhaustive f64-reference tests iterate ALL_MATRIX_RANGE
            // (canonical only) so this arm is never reached. Falls back
            // to canonical Bt601 to keep the function total instead of
            // panicking — matches `Matrix::kr_kb()` policy.
            Matrix::WebpEncoder => (0.299f64, 0.114),
        };
        let kg = 1.0 - kr - kb;
        let (cb, cr) = match range {
            Range::Full => {
                let cb =
                    -0.5 * kr / (1.0 - kb) * rf + -0.5 * kg / (1.0 - kb) * gf + 0.5 * bf + 128.0;
                let cr =
                    0.5 * rf + -0.5 * kg / (1.0 - kr) * gf + -0.5 * kb / (1.0 - kr) * bf + 128.0;
                (cb, cr)
            }
            Range::Limited => {
                let suv = 224.0 / 255.0;
                let cb = (-0.5 * kr / (1.0 - kb) * rf + -0.5 * kg / (1.0 - kb) * gf + 0.5 * bf)
                    * suv
                    + 128.0;
                let cr = (0.5 * rf + -0.5 * kg / (1.0 - kr) * gf + -0.5 * kb / (1.0 - kr) * bf)
                    * suv
                    + 128.0;
                (cb, cr)
            }
        };
        let clamp = |v: f64| -> u8 { (v.round() as i32).clamp(0, 255) as u8 };
        (0, clamp(cb), clamp(cr))
    }

    // ── Decode tests ───────────────────────────────────────────────────────

    #[test]
    fn yuv444_roundtrip() {
        let (w, h) = (64, 64);
        let rgb = make_pattern(w, h);
        let n = w * h;

        let mut y = vec![0u8; n];
        let mut cb = vec![0u8; n];
        let mut cr = vec![0u8; n];
        {
            let mut c = ctx();
            c.t_encode_444_u8(&rgb, &mut y, &mut cb, &mut cr, w, h);
        }

        let mut out = vec![0u8; n * 3];
        {
            let c = ctx();
            c.t_decode_444_to_rgb(&y, &cb, &cr, &mut out, w, h);
        }

        // Roundtrip error: encode + decode should be <= 2 levels max.
        let max_err = max_abs_err(&rgb, &out);
        let mean_err = mean_abs_err(&rgb, &out);
        eprintln!("444 roundtrip: max={max_err} mean={mean_err:.4}");
        assert!(max_err <= 2, "roundtrip max err {max_err} > 2");
        assert!(mean_err < 0.5, "roundtrip mean err {mean_err} > 0.5");
    }

    #[test]
    fn yuv420_roundtrip() {
        // Use a smooth gradient to avoid extreme chroma errors from high-frequency
        // content. make_pattern() has rapidly varying colors that cause large
        // roundtrip errors with 4:2:0 (inherent to chroma subsampling).
        let (w, h) = (64, 64);
        let n = w * h;
        let mut rgb = vec![0u8; n * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                rgb[i] = ((x * 4) & 0xff) as u8;
                rgb[i + 1] = ((y * 4) & 0xff) as u8;
                rgb[i + 2] = (((x + y) * 2) & 0xff) as u8;
            }
        }
        let cw = w / 2;
        let ch = h / 2;

        let mut y_plane = vec![0u8; n];
        let mut cb = vec![0u8; cw * ch];
        let mut cr = vec![0u8; cw * ch];
        {
            let mut c = ctx();
            c.t_encode_420_u8(&rgb, &mut y_plane, &mut cb, &mut cr, w, h);
        }

        let mut out = vec![0u8; n * 3];
        {
            let c = ctx();
            c.t_decode_420_to_rgb(&y_plane, &cb, &cr, &mut out, w, h);
        }

        // 4:2:0 loses chroma resolution. Smooth gradients should roundtrip
        // with modest error since adjacent 2x2 blocks are similar.
        let max_err = max_abs_err(&rgb, &out);
        let mean_err = mean_abs_err(&rgb, &out);
        eprintln!("420 roundtrip: max={max_err} mean={mean_err:.4}");
        assert!(max_err <= 10, "roundtrip max err {max_err} > 10");
        assert!(mean_err < 3.0, "roundtrip mean err {mean_err} > 3.0");
    }

    #[test]
    fn yuv400_grayscale() {
        let y = [0u8, 128, 255];
        let mut rgb = [0u8; 9];
        yuv400_to_rgb(&y, &mut rgb, 3, 1);
        assert_eq!(rgb, [0, 0, 0, 128, 128, 128, 255, 255, 255]);
    }

    #[test]
    fn yuv422_roundtrip_basic() {
        // Pure gray: should roundtrip perfectly.
        let (w, h) = (4, 2);
        let rgb = [128u8; 4 * 2 * 3];
        let n = w * h;
        let cw = w / 2;

        let mut y = vec![0u8; n];
        let mut cb = vec![0u8; cw * h];
        let mut cr = vec![0u8; cw * h];
        // Manually set YCbCr for gray: Y=128, Cb=128, Cr=128
        for i in 0..n {
            y[i] = 128;
        }
        for i in 0..cw * h {
            cb[i] = 128;
            cr[i] = 128;
        }

        let mut out = vec![0u8; n * 3];
        yuv422_to_rgb(&y, &cb, &cr, &mut out, w, h);

        assert_eq!(&out, &rgb);
    }

    #[test]
    fn decode_white_and_black() {
        // White: Y=255, Cb=128, Cr=128
        // Black: Y=0, Cb=128, Cr=128
        let y = [0u8, 255];
        let cb = [128u8, 128];
        let cr = [128u8, 128];
        let mut rgb = [0u8; 6];
        yuv444_to_rgb(&y, &cb, &cr, &mut rgb, 2, 1);
        assert_eq!(rgb, [0, 0, 0, 255, 255, 255]);
    }

    #[test]
    fn limited_range_encode_decode() {
        // Limited range: Y should be in [16, 235].
        let rgb = [255u8, 255, 255, 0, 0, 0];
        let mut y = [0u8; 2];
        let mut cb = [0u8; 2];
        let mut cr = [0u8; 2];
        rgb_to_yuv444_with(
            &rgb,
            &mut y,
            &mut cb,
            &mut cr,
            2,
            1,
            Range::Limited,
            Matrix::Bt601,
        );

        // White should map to Y~235, black to Y~16.
        assert!(
            y[0] >= 233 && y[0] <= 237,
            "white Y={}, expected ~235",
            y[0]
        );
        assert!(y[1] >= 14 && y[1] <= 18, "black Y={}, expected ~16", y[1]);

        // Roundtrip through limited range decode.
        let mut out = [0u8; 6];
        yuv444_to_rgb_with(&y, &cb, &cr, &mut out, 2, 1, Range::Limited, Matrix::Bt601);

        // Should recover close to original.
        let max_err = max_abs_err(&rgb, &out);
        eprintln!("limited roundtrip: max={max_err}, out={out:?}");
        assert!(max_err <= 2, "limited roundtrip max err {max_err} > 2");
    }

    #[test]
    fn bt709_coefficients() {
        // Just verify BT.709 produces different output than BT.601.
        let rgb = [200u8, 100, 50];
        let mut y601 = [0u8; 1];
        let mut cb601 = [0u8; 1];
        let mut cr601 = [0u8; 1];
        let mut y709 = [0u8; 1];
        let mut cb709 = [0u8; 1];
        let mut cr709 = [0u8; 1];

        rgb_to_yuv444_with(
            &rgb,
            &mut y601,
            &mut cb601,
            &mut cr601,
            1,
            1,
            Range::Full,
            Matrix::Bt601,
        );
        rgb_to_yuv444_with(
            &rgb,
            &mut y709,
            &mut cb709,
            &mut cr709,
            1,
            1,
            Range::Full,
            Matrix::Bt709,
        );

        // BT.709 has less weight on red for Y, so Y should differ.
        assert_ne!(
            y601[0], y709[0],
            "BT.601 and BT.709 should produce different Y"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn yuv444_decode_dispatch_parity() {
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        let (w, h) = (256, 256);
        let rgb = make_pattern(w, h);
        let n = w * h;

        // Encode first.
        let mut y = vec![0u8; n];
        let mut cb = vec![0u8; n];
        let mut cr = vec![0u8; n];
        {
            let mut c = ctx();
            c.t_encode_444_u8(&rgb, &mut y, &mut cb, &mut cr, w, h);
        }

        // Reference decode.
        let mut ref_out = vec![0u8; n * 3];
        yuv444_to_rgb(&y, &cb, &cr, &mut ref_out, w, h);

        let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let mut out = vec![0u8; n * 3];
            {
                let c = ctx();
                c.t_decode_444_to_rgb(&y, &cb, &cr, &mut out, w, h);
            }
            let max_err = max_abs_err(&out, &ref_out);
            assert!(
                max_err <= 1,
                "decode tier parity exceeded +/-1 at {perm}: max={max_err}"
            );
        });
        std::eprintln!("yuv444 decode dispatch parity: {report}");
        assert!(report.permutations_run >= 2);
    }

    #[test]
    fn sharp_yuv_420_basic() {
        let (w, h) = (64, 64);
        let rgb = make_pattern(w, h);
        let cw = w / 2;
        let ch = h / 2;
        let mut y = vec![0u8; w * h];
        let mut cb = vec![0u8; cw * ch];
        let mut cr = vec![0u8; cw * ch];

        let config = SharpYuvConfig::default();
        rgb_to_yuv420_sharp(
            &rgb,
            &mut y,
            &mut cb,
            &mut cr,
            w,
            h,
            Range::Full,
            Matrix::Bt601,
            &config,
        );

        // Y should match the non-sharp 4:4:4 Y exactly (same kernel).
        let mut y_ref = vec![0u8; w * h];
        let mut cb_ref = vec![0u8; w * h];
        let mut cr_ref = vec![0u8; w * h];
        {
            let mut c = ctx();
            c.t_encode_444_u8(&rgb, &mut y_ref, &mut cb_ref, &mut cr_ref, w, h);
        }
        // Fused scalar Y vs SIMD Y may differ by ±1 (different rounding).
        let y_max = max_abs_err(&y, &y_ref);
        assert!(
            y_max <= 1,
            "Y max err {y_max} > 1 between sharp and standard"
        );

        // Cb/Cr from sharp should differ from simple box-average 4:2:0
        // (the whole point of iterative refinement).
        let mut cb_box = vec![0u8; cw * ch];
        let mut cr_box = vec![0u8; cw * ch];
        let mut y_box = vec![0u8; w * h];
        rgb_to_yuv420(&rgb, &mut y_box, &mut cb_box, &mut cr_box, w, h);

        // Sharp should NOT be identical to box (it refines).
        let cb_diff: usize = cb
            .iter()
            .zip(cb_box.iter())
            .map(|(a, b)| a.abs_diff(*b) as usize)
            .sum();
        let cr_diff: usize = cr
            .iter()
            .zip(cr_box.iter())
            .map(|(a, b)| a.abs_diff(*b) as usize)
            .sum();
        eprintln!("sharp vs box: cb_diff={cb_diff} cr_diff={cr_diff}");
        assert!(cb_diff > 0 || cr_diff > 0, "sharp should differ from box");
    }

    #[test]
    fn sharp_yuv_420_limited_range() {
        let (w, h) = (32, 32);
        let rgb = make_pattern(w, h);
        let cw = w / 2;
        let ch = h / 2;
        let mut y = vec![0u8; w * h];
        let mut cb = vec![0u8; cw * ch];
        let mut cr = vec![0u8; cw * ch];

        let config = SharpYuvConfig::default();
        rgb_to_yuv420_sharp(
            &rgb,
            &mut y,
            &mut cb,
            &mut cr,
            w,
            h,
            Range::Limited,
            Matrix::Bt601,
            &config,
        );

        // Limited range Y should be in [16, 235]
        for &yv in y.iter() {
            assert!((16..=235).contains(&yv), "Y={yv} outside limited range");
        }
    }

    #[test]
    fn sharp_yuv_420_limited_range_2() {
        let (w, h) = (32, 32);
        let rgb = make_pattern(w, h);
        let cw = w / 2;
        let ch = h / 2;
        let mut y = vec![0u8; w * h];
        let mut cb = vec![0u8; cw * ch];
        let mut cr = vec![0u8; cw * ch];

        let config = sharp::SharpYuvConfig::default();
        rgb_to_yuv420_sharp(
            &rgb,
            &mut y,
            &mut cb,
            &mut cr,
            w,
            h,
            Range::Limited,
            Matrix::Bt601,
            &config,
        );

        // Should not panic, output should be valid
        for &yv in y.iter() {
            assert!((16..=235).contains(&yv), "Y={yv} outside limited range");
        }
    }

    /// Test that Y refinement reduces reconstruction error.
    ///
    /// Pipeline: Y (SIMD) → chroma (box avg) → refine chroma → refine Y.
    /// The Y-refined roundtrip should have lower mean absolute error than
    /// the chroma-only refined roundtrip.
    #[test]
    fn refine_y_reduces_reconstruction_error() {
        let (w, h) = (64, 64);
        let rgb = make_pattern(w, h);
        let n = w * h;
        let cw = w / 2;
        let ch = h / 2;

        // Chroma-only refinement (no Y refinement).
        let mut y_chroma = vec![0u8; n];
        let mut cb_chroma = vec![0u8; cw * ch];
        let mut cr_chroma = vec![0u8; cw * ch];
        let config_no_y = sharp::SharpYuvConfig {
            refine_y: false,
            ..Default::default()
        };
        rgb_to_yuv420_sharp(
            &rgb,
            &mut y_chroma,
            &mut cb_chroma,
            &mut cr_chroma,
            w,
            h,
            Range::Full,
            Matrix::Bt601,
            &config_no_y,
        );
        let mut rt_chroma = vec![0u8; n * 3];
        yuv420_to_rgb(&y_chroma, &cb_chroma, &cr_chroma, &mut rt_chroma, w, h);
        let chroma_err = mean_abs_err(&rgb, &rt_chroma);

        // Chroma + Y refinement.
        let mut y_both = y_chroma.clone();
        let total_diff = refine_y_420_u8(
            &rgb,
            &mut y_both,
            &cb_chroma,
            &cr_chroma,
            w,
            h,
            Range::Full,
            Matrix::Bt601,
        );
        let mut rt_both = vec![0u8; n * 3];
        yuv420_to_rgb(&y_both, &cb_chroma, &cr_chroma, &mut rt_both, w, h);
        let both_err = mean_abs_err(&rgb, &rt_both);

        eprintln!(
            "refine_y: chroma_only_err={chroma_err:.4} with_y_err={both_err:.4} total_diff={total_diff}"
        );
        eprintln!(
            "refine_y improvement: {:.2}%",
            (chroma_err - both_err) / chroma_err * 100.0
        );

        // Y refinement should not make things worse.
        assert!(
            both_err <= chroma_err + 0.01,
            "Y refinement made error worse: {both_err:.4} > {chroma_err:.4}"
        );

        // Y refinement should have made some changes.
        assert!(total_diff > 0, "Y refinement had zero effect — not working");

        // Y values should have changed from the chroma-only version.
        let y_changes: usize = y_both
            .iter()
            .zip(y_chroma.iter())
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "refine_y: {y_changes} / {n} Y values changed ({:.1}%)",
            y_changes as f64 / n as f64 * 100.0
        );
        assert!(y_changes > 0, "no Y values changed");
    }

    /// Y refinement should keep Y in [16, 235] for limited range.
    #[test]
    fn refine_y_limited_range() {
        let (w, h) = (32, 32);
        let rgb = make_pattern(w, h);
        let cw = w / 2;
        let ch = h / 2;

        let mut y = vec![0u8; w * h];
        let mut cb = vec![0u8; cw * ch];
        let mut cr = vec![0u8; cw * ch];
        let config = sharp::SharpYuvConfig {
            refine_y: false,
            ..Default::default()
        };
        rgb_to_yuv420_sharp(
            &rgb,
            &mut y,
            &mut cb,
            &mut cr,
            w,
            h,
            Range::Limited,
            Matrix::Bt601,
            &config,
        );

        // Apply Y refinement.
        refine_y_420_u8(&rgb, &mut y, &cb, &cr, w, h, Range::Limited, Matrix::Bt601);

        // All Y values should remain in limited range.
        for &yv in y.iter() {
            assert!(
                (16..=235).contains(&yv),
                "Y={yv} outside limited range after Y refinement"
            );
        }
    }

    /// Compare sharp YUV quality on real CID22 photos: measure reconstruction
    /// error for box-average, our sharp, and the yuv crate's sharp.
    #[test]
    fn sharp_yuv_quality_comparison() {
        let corpus_dir =
            std::path::Path::new(&std::env::var("HOME").unwrap_or_else(|_| "/home/lilith".into()))
                .join("work/codec-eval/codec-corpus/CID22/CID22-512/training");

        let mut paths: Vec<_> = std::fs::read_dir(&corpus_dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.path()
                    .extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case("png"))
            })
            .map(|e| e.path())
            .collect();
        paths.sort();
        paths.truncate(10);

        if paths.is_empty() {
            eprintln!("No CID22 corpus found, using synthetic pattern");
            paths.clear();
        }

        // Aggregate stats across all images.
        let mut total_box_sum = 0.0f64;
        let mut total_sharp_sum = 0.0f64;
        let mut total_yuv_sum = 0.0f64;
        let mut total_pixels = 0u64;
        let mut images_tested = 0u32;

        // If no corpus, fall back to synthetic.
        let synthetic;
        let test_images: Vec<(&[u8], usize, usize)> = if paths.is_empty() {
            synthetic = make_pattern(512, 512);
            vec![(&synthetic, 512, 512)]
        } else {
            vec![] // filled below
        };

        let mut loaded: Vec<(Vec<u8>, usize, usize)> = Vec::new();
        for p in &paths {
            if let Some((rgb, w, h)) = load_png_rgb(p) {
                loaded.push((rgb, w as usize, h as usize));
            }
        }
        let test_data: Vec<(&[u8], usize, usize)> = if loaded.is_empty() {
            test_images
        } else {
            loaded
                .iter()
                .map(|(r, w, h)| (r.as_slice(), *w, *h))
                .collect()
        };

        eprintln!(
            "=== Sharp YUV Quality Comparison (BT.601 Full, {} images) ===",
            test_data.len()
        );
        eprintln!(
            "{:>30} {:>8} {:>8} {:>8}",
            "image", "box", "sharp", "yuv_shp"
        );

        for (rgb, w, h) in &test_data {
            let (w, h) = (*w, *h);
            let n = w * h;
            let cw = w / 2;
            let ch = h / 2;

            // Box average 4:2:0.
            let mut y_box = vec![0u8; n];
            let mut cb_box = vec![0u8; cw * ch];
            let mut cr_box = vec![0u8; cw * ch];
            rgb_to_yuv420(rgb, &mut y_box, &mut cb_box, &mut cr_box, w, h);
            let mut rt_box = vec![0u8; n * 3];
            yuv420_to_rgb(&y_box, &cb_box, &cr_box, &mut rt_box, w, h);
            let box_mean = mean_abs_err(rgb, &rt_box);

            // Our sharp.
            let mut y_sharp = vec![0u8; n];
            let mut cb_sharp = vec![0u8; cw * ch];
            let mut cr_sharp = vec![0u8; cw * ch];
            let config = SharpYuvConfig::default();
            rgb_to_yuv420_sharp(
                rgb,
                &mut y_sharp,
                &mut cb_sharp,
                &mut cr_sharp,
                w,
                h,
                Range::Full,
                Matrix::Bt601,
                &config,
            );
            let mut rt_sharp = vec![0u8; n * 3];
            yuv420_to_rgb(&y_sharp, &cb_sharp, &cr_sharp, &mut rt_sharp, w, h);
            let sharp_mean = mean_abs_err(rgb, &rt_sharp);

            // yuv crate sharp.
            let mut ref_img = yuv::YuvPlanarImageMut::alloc(
                w as u32,
                h as u32,
                yuv::YuvChromaSubsampling::Yuv420,
            );
            yuv::rgb_to_sharp_yuv420(
                &mut ref_img,
                rgb,
                (w * 3) as u32,
                yuv::YuvRange::Full,
                yuv::YuvStandardMatrix::Bt601,
                yuv::SharpYuvGammaTransfer::Srgb,
            )
            .unwrap();
            let ry = ref_img.y_plane.borrow();
            let ru = ref_img.u_plane.borrow();
            let rv = ref_img.v_plane.borrow();
            let mut rt_yuv = vec![0u8; n * 3];
            yuv420_to_rgb(ry, ru, rv, &mut rt_yuv, w, h);
            let yuv_mean = mean_abs_err(rgb, &rt_yuv);

            let name = paths
                .get(images_tested as usize)
                .map(|p| p.file_stem().unwrap().to_string_lossy().to_string())
                .unwrap_or_else(|| "synthetic".into());
            eprintln!("{name:>30} {box_mean:8.4} {sharp_mean:8.4} {yuv_mean:8.4}");

            total_box_sum += box_mean * n as f64;
            total_sharp_sum += sharp_mean * n as f64;
            total_yuv_sum += yuv_mean * n as f64;
            total_pixels += n as u64;
            images_tested += 1;
        }

        let avg_box = total_box_sum / total_pixels as f64;
        let avg_sharp = total_sharp_sum / total_pixels as f64;
        let avg_yuv = total_yuv_sum / total_pixels as f64;
        eprintln!("{:>30} {avg_box:8.4} {avg_sharp:8.4} {avg_yuv:8.4}", "MEAN");
        eprintln!();
        eprintln!(
            "sharp vs box: {:.2}%",
            (avg_sharp - avg_box) / avg_box * 100.0
        );
        eprintln!(
            "sharp vs yuv: {:.2}%",
            (avg_sharp - avg_yuv) / avg_yuv * 100.0
        );
    }

    fn load_png_rgb(path: &std::path::Path) -> Option<(Vec<u8>, u32, u32)> {
        let file = std::fs::File::open(path).ok()?;
        let dec = png::Decoder::new(std::io::BufReader::new(file));
        let mut reader = dec.read_info().ok()?;
        let mut buf = vec![0u8; reader.output_buffer_size()?];
        let info = reader.next_frame(&mut buf).ok()?;
        let rgb = match info.color_type {
            png::ColorType::Rgb => buf[..info.buffer_size()].to_vec(),
            png::ColorType::Rgba => {
                let src = &buf[..info.buffer_size()];
                let mut out = Vec::with_capacity((info.width * info.height * 3) as usize);
                for c in src.chunks_exact(4) {
                    out.extend_from_slice(&c[..3]);
                }
                out
            }
            _ => return None,
        };
        Some((rgb, info.width, info.height))
    }

    /// Pin `Matrix::WebpEncoder` Y output to libwebp's PREC=16 reference
    /// for every R=G=B input.
    ///
    /// This is the byte-exactness contract the variant exists to provide:
    /// for any gray input, our PREC=15 zenyuv kernel must produce the same
    /// Y value as libwebp's hardcoded `(16839, 33059, 6420)` PREC=16 math.
    /// Drift on any of the 256 inputs means the variant has lost its
    /// libwebp-parity reason for existing — investigate before changing.
    ///
    /// Reference (from `libwebp/src/dsp/yuv.h` `VP8RGBToY`):
    ///   `Y = (16839*r + 33059*g + 6420*b + (1 << 15) + (16 << 16)) >> 16`
    #[test]
    fn webp_encoder_matches_libwebp_kwebp_matrix() {
        // libwebp's exact scalar Y for R=G=B=g.
        fn libwebp_y(g: u8) -> u8 {
            const COEFF: i32 = 16839 + 33059 + 6420; // = 56318
            const FIX: i32 = 16;
            const HALF: i32 = 1 << (FIX - 1);
            const OFFSET: i32 = (16 << FIX) + HALF;
            ((COEFF * g as i32 + OFFSET) >> FIX).clamp(0, 255) as u8
        }

        // 16x16 image with constant gray; sweep gray 0..=255.
        let (w, h) = (16usize, 16usize);
        let mut mismatches: Vec<(u8, u8, u8)> = Vec::new();
        for g in 0..=255u8 {
            let rgb: Vec<u8> = vec![g; w * h * 3];
            let mut y = vec![0u8; w * h];
            let mut cb = vec![0u8; w * h];
            let mut cr = vec![0u8; w * h];
            let mut ctx = YuvContext::new(Range::Limited, Matrix::WebpEncoder);
            ctx.t_encode_444_u8(&rgb, &mut y, &mut cb, &mut cr, w, h);

            let expected_y = libwebp_y(g);
            let actual_y = y[(h / 2) * w + w / 2]; // center pixel; avoid any padding
            if actual_y != expected_y {
                mismatches.push((g, expected_y, actual_y));
            }

            // Chroma must be exactly 128 for grayscale (R=G=B → U=V=128
            // mathematically, regardless of matrix).
            let center = (h / 2) * w + w / 2;
            assert_eq!(cb[center], 128, "U at gray={g}");
            assert_eq!(cr[center], 128, "V at gray={g}");
        }
        assert!(
            mismatches.is_empty(),
            "Matrix::WebpEncoder Y diverges from libwebp's kWebpMatrix on {} of 256 grays \
             (first mismatch: gray={}, expected={}, got={})",
            mismatches.len(),
            mismatches[0].0,
            mismatches[0].1,
            mismatches[0].2,
        );
    }

    /// `Matrix::WebpEncoder + Range::Full` silently maps to canonical
    /// Bt601 Full because libwebp itself uses `kRec601FullMatrix` for
    /// Full range — `kWebpMatrix` only exists in libwebp's source for
    /// Limited. So the fallback is the libwebp-correct behavior.
    #[test]
    fn webp_encoder_full_range_falls_back_to_canonical_bt601_forward() {
        let webp_full = crate::types::ForwardCoeffs::new(Matrix::WebpEncoder, Range::Full);
        let bt601_full = crate::types::ForwardCoeffs::new(Matrix::Bt601, Range::Full);
        // Y/Cb/Cr i16 coefficients must match Bt601 Full bytewise.
        assert_eq!(webp_full.yr, bt601_full.yr);
        assert_eq!(webp_full.yg, bt601_full.yg);
        assert_eq!(webp_full.yb, bt601_full.yb);
        assert_eq!(webp_full.cb_r, bt601_full.cb_r);
        assert_eq!(webp_full.cb_g, bt601_full.cb_g);
        assert_eq!(webp_full.cb_b, bt601_full.cb_b);
        assert_eq!(webp_full.cr_r, bt601_full.cr_r);
        assert_eq!(webp_full.cr_g, bt601_full.cr_g);
        assert_eq!(webp_full.cr_b, bt601_full.cr_b);
        assert_eq!(webp_full.y_bias, bt601_full.y_bias);
        assert_eq!(webp_full.uv_bias, bt601_full.uv_bias);
    }

    #[test]
    fn webp_encoder_full_range_falls_back_to_canonical_bt601_inverse() {
        let webp_full = crate::types::InverseCoeffs::new(Matrix::WebpEncoder, Range::Full);
        let bt601_full = crate::types::InverseCoeffs::new(Matrix::Bt601, Range::Full);
        assert_eq!(webp_full.y_coeff, bt601_full.y_coeff);
        assert_eq!(webp_full.cr_to_r, bt601_full.cr_to_r);
        assert_eq!(webp_full.cr_to_g, bt601_full.cr_to_g);
        assert_eq!(webp_full.cb_to_g, bt601_full.cb_to_g);
        assert_eq!(webp_full.cb_to_b, bt601_full.cb_to_b);
        assert_eq!(webp_full.y_offset, bt601_full.y_offset);
    }

    /// Chunked `rgb_to_yuv444_y_only` must match full `rgb_to_yuv444` Y
    /// bit-for-bit across widths spanning the 4096-pixel stack chunk boundary,
    /// both tight and padded strides, and every matrix/range combination.
    #[test]
    fn rgb_to_yuv444_y_only_matches_full_444_across_chunk_boundary() {
        let widths = [1usize, 7, 31, 32, 33, 4095, 4096, 4097, 5000];
        let combos = [
            (Matrix::Bt601, Range::Full),
            (Matrix::Bt601, Range::Limited),
            (Matrix::Bt709, Range::Full),
            (Matrix::Bt709, Range::Limited),
            (Matrix::Bt2020, Range::Full),
            (Matrix::Bt2020, Range::Limited),
            (Matrix::WebpEncoder, Range::Limited),
            (Matrix::WebpEncoder, Range::Full),
        ];

        for &(matrix, range) in &combos {
            for &w in &widths {
                let h = if w >= 4095 { 2 } else { 3 };
                for pad in [0usize, 13] {
                    let rgb_stride = w * 3 + pad;
                    let y_stride = w + pad;
                    let rgb_len = (h - 1) * rgb_stride + w * 3;
                    let y_len = (h - 1) * y_stride + w;

                    let mut rgb = vec![0xA5u8; rgb_len];
                    for row in 0..h {
                        for x in 0..w {
                            let i = row * rgb_stride + x * 3;
                            rgb[i] = ((x * 37 + row * 71) & 0xFF) as u8;
                            rgb[i + 1] = ((x * 53 + row * 19 + 41) & 0xFF) as u8;
                            rgb[i + 2] = ((x * 97 + row * 11 + 83) & 0xFF) as u8;
                        }
                    }

                    let mut y_full = vec![0x5Au8; y_len];
                    let mut cb_full = vec![0u8; y_len];
                    let mut cr_full = vec![0u8; y_len];
                    let strides = crate::types::Strides {
                        rgb: rgb_stride,
                        y: y_stride,
                        cb: y_stride,
                        cr: y_stride,
                    };
                    crate::encode::rgb_to_yuv444(
                        &rgb,
                        &mut y_full,
                        &mut cb_full,
                        &mut cr_full,
                        w,
                        h,
                        strides,
                        range,
                        matrix,
                    );

                    let mut y_only = vec![0x5Au8; y_len];
                    crate::encode::rgb_to_yuv444_y_only(
                        &rgb,
                        &mut y_only,
                        w,
                        h,
                        rgb_stride,
                        y_stride,
                        range,
                        matrix,
                    );

                    assert_eq!(
                        y_only, y_full,
                        "y_only mismatch for {matrix:?}/{range:?} {w}x{h} pad={pad}"
                    );
                }
            }
        }
    }

    /// 2-row-strip `encode_sharp_420_f32` must match full-frame Y widening and
    /// produce bit-identical Y, Cb, Cr on even, odd, 1-row, strided, and wide
    /// (>4096) inputs.
    #[test]
    fn encode_sharp_420_f32_strip_matches_full_frame_y_and_strided_edges() {
        let dims = [
            (1usize, 1usize, 0usize),
            (1, 5, 0),
            (5, 1, 0),
            (7, 5, 0),
            (7, 5, 11),
            (32, 18, 0),
            (33, 19, 7),
            (4097, 3, 5),
        ];
        let cfg = SharpYuvConfig::new().with_refine_y(false);

        for &(w, h, pad) in &dims {
            let cw = w.div_ceil(2);
            let ch = h.div_ceil(2);
            let rgb_stride = w * 3 + pad;
            let y_stride = w + pad;
            let c_stride = cw + pad;

            let mut rgb = vec![0x33u8; (h - 1) * rgb_stride + w * 3];
            for row in 0..h {
                for x in 0..w {
                    let i = row * rgb_stride + x * 3;
                    rgb[i] = ((x * 29 + row * 61 + 7) & 0xFF) as u8;
                    rgb[i + 1] = ((x * 43 + row * 17 + 123) & 0xFF) as u8;
                    rgb[i + 2] = ((x * 73 + row * 89 + 211) & 0xFF) as u8;
                }
            }

            // Tight reference via YuvContext::encode_sharp_420_f32 on unpadded copy
            let mut rgb_tight = vec![0u8; w * h * 3];
            for row in 0..h {
                rgb_tight[row * w * 3..(row + 1) * w * 3]
                    .copy_from_slice(&rgb[row * rgb_stride..row * rgb_stride + w * 3]);
            }
            let mut y_ref = vec![0.0f32; w * h];
            let mut cb_ref = vec![0.0f32; cw * ch];
            let mut cr_ref = vec![0.0f32; cw * ch];
            let mut ctx = YuvContext::new(Range::Full, Matrix::Bt601);
            ctx.encode_sharp_420_f32(
                imgref::ImgRef::new(&rgb_tight, w * 3, h),
                imgref::ImgRefMut::new(&mut y_ref, w, h),
                imgref::ImgRefMut::new(&mut cb_ref, cw, ch),
                imgref::ImgRefMut::new(&mut cr_ref, cw, ch),
                &cfg,
            )
            .unwrap();

            // Check Y matches full 4:4:4 u8 widened to f32
            let mut y_444 = vec![0u8; w * h];
            let mut cb_444 = vec![0u8; w * h];
            let mut cr_444 = vec![0u8; w * h];
            ctx.encode_444_u8(
                imgref::ImgRef::new(&rgb_tight, w * 3, h),
                imgref::ImgRefMut::new(&mut y_444, w, h),
                imgref::ImgRefMut::new(&mut cb_444, w, h),
                imgref::ImgRefMut::new(&mut cr_444, w, h),
            )
            .unwrap();
            for i in 0..w * h {
                assert_eq!(
                    y_ref[i],
                    f32::from(y_444[i]),
                    "Y mismatch at {w}x{h} idx={i}"
                );
            }

            // Cross-check Cb/Cr against full-frame encode_sharp_420_u8 (same Newton steps, rounded to u8)
            let mut y_u8 = vec![0u8; w * h];
            let mut cb_u8 = vec![0u8; cw * ch];
            let mut cr_u8 = vec![0u8; cw * ch];
            ctx.encode_sharp_420_u8(
                imgref::ImgRef::new(&rgb_tight, w * 3, h),
                imgref::ImgRefMut::new(&mut y_u8, w, h),
                imgref::ImgRefMut::new(&mut cb_u8, cw, ch),
                imgref::ImgRefMut::new(&mut cr_u8, cw, ch),
                &cfg,
            )
            .unwrap();
            assert_eq!(y_u8, y_444);
            for i in 0..cw * ch {
                assert_eq!(
                    cb_ref[i].round().clamp(0.0, 255.0) as u8,
                    cb_u8[i],
                    "Cb u8 parity mismatch at {w}x{h} idx={i}"
                );
                assert_eq!(
                    cr_ref[i].round().clamp(0.0, 255.0) as u8,
                    cr_u8[i],
                    "Cr u8 parity mismatch at {w}x{h} idx={i}"
                );
            }

            // Strided output must match tight output bit-for-bit, leaving padding untouched
            let sentinel = -123.5f32;
            let mut y_strided = vec![sentinel; (h - 1) * y_stride + w];
            let mut cb_strided = vec![sentinel; (ch - 1) * c_stride + cw];
            let mut cr_strided = vec![sentinel; (ch - 1) * c_stride + cw];
            ctx.encode_sharp_420_f32(
                imgref::ImgRef::new_stride(&rgb, w * 3, h, rgb_stride),
                imgref::ImgRefMut::new_stride(&mut y_strided, w, h, y_stride),
                imgref::ImgRefMut::new_stride(&mut cb_strided, cw, ch, c_stride),
                imgref::ImgRefMut::new_stride(&mut cr_strided, cw, ch, c_stride),
                &cfg,
            )
            .unwrap();

            for row in 0..h {
                for x in 0..w {
                    assert_eq!(
                        y_strided[row * y_stride + x].to_bits(),
                        y_ref[row * w + x].to_bits(),
                        "strided Y mismatch at {w}x{h} ({x},{row})"
                    );
                }
                if row + 1 < h {
                    for p in w..y_stride {
                        assert_eq!(y_strided[row * y_stride + p], sentinel);
                    }
                }
            }
            for cy in 0..ch {
                for cx in 0..cw {
                    assert_eq!(
                        cb_strided[cy * c_stride + cx].to_bits(),
                        cb_ref[cy * cw + cx].to_bits(),
                        "strided Cb mismatch at {w}x{h} ({cx},{cy})"
                    );
                    assert_eq!(
                        cr_strided[cy * c_stride + cx].to_bits(),
                        cr_ref[cy * cw + cx].to_bits(),
                        "strided Cr mismatch at {w}x{h} ({cx},{cy})"
                    );
                }
                if cy + 1 < ch {
                    for p in cw..c_stride {
                        assert_eq!(cb_strided[cy * c_stride + p], sentinel);
                        assert_eq!(cr_strided[cy * c_stride + p], sentinel);
                    }
                }
            }
        }
    }
}
