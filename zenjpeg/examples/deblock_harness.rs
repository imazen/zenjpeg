//! Deblocking experiment harness.
//!
//! Encodes source images with libjpeg-turbo, mozjpeg, and cjpegli at multiple
//! quality levels, caching the encoded JPEGs to disk. Then measures decode quality
//! with pluggable deblocking strategies.
//!
//! The cache is reusable across runs — encode once, measure many times.
//!
//! Usage:
//! ```bash
//! # Generate cached encoded JPEGs (first run)
//! cargo run --release -p zenjpeg --example deblock_harness -- --generate
//!
//! # Measure baseline (no deblocking)
//! cargo run --release -p zenjpeg --example deblock_harness -- --measure
//!
//! # Both in one shot
//! cargo run --release -p zenjpeg --example deblock_harness
//!
//! # Limit to N images for quick testing
//! cargo run --release -p zenjpeg --example deblock_harness -- --images 3
//!
//! # Use specific corpus
//! cargo run --release -p zenjpeg --example deblock_harness -- --corpus cid22
//! ```

use rayon::prelude::*;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use zenjpeg::detect::{self, EncoderFamily};
use zenjpeg_bench_utils::{ImageData, QualityMetrics, RgbImage, decode_jpeg_with_icc};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

fn cache_dir() -> std::path::PathBuf {
    zenjpeg_bench_utils::zenjpeg_output_dir().join("deblock")
}
fn results_dir() -> std::path::PathBuf {
    zenjpeg_bench_utils::zenjpeg_output_dir().join("deblock/results")
}

const QUALITY_LEVELS: [u8; 17] = [
    5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 85, 90, 93, 95, 97,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Encoder {
    Turbo420,
    Mozjpeg420,
    Cjpegli,
}

impl Encoder {
    fn dir_name(self) -> &'static str {
        match self {
            Self::Turbo420 => "turbo-420",
            Self::Mozjpeg420 => "mozjpeg-420",
            Self::Cjpegli => "cjpegli",
        }
    }

    fn display_name(self) -> &'static str {
        match self {
            Self::Turbo420 => "libjpeg-turbo 4:2:0",
            Self::Mozjpeg420 => "mozjpeg 4:2:0",
            Self::Cjpegli => "cjpegli",
        }
    }

    fn expected_family(self) -> EncoderFamily {
        match self {
            Self::Turbo420 => EncoderFamily::LibjpegTurbo,
            Self::Mozjpeg420 => EncoderFamily::Mozjpeg,
            Self::Cjpegli => EncoderFamily::CjpegliYcbcr,
        }
    }

    fn all() -> &'static [Encoder] {
        &[Self::Turbo420, Self::Mozjpeg420, Self::Cjpegli]
    }
}

/// A deblocking strategy. Takes JPEG bytes, returns decoded (possibly enhanced) RGB.
trait DeblockStrategy: Send + Sync {
    fn name(&self) -> &str;
    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage>;
}

/// Baseline: standard zenjpeg integer IDCT decode, no enhancements.
struct BaselineDecode;

impl DeblockStrategy for BaselineDecode {
    fn name(&self) -> &str {
        "baseline"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        decode_jpeg_with_icc(jpeg_bytes).ok()
    }
}

/// Dequant bias: zenjpeg f32 IDCT with Laplacian dequantization biases.
struct DequantBiasDecode;

impl DeblockStrategy for DequantBiasDecode {
    fn name(&self) -> &str {
        "dequant_bias"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        use enough::Unstoppable;
        use zenjpeg::decoder::Decoder;

        let decoded = Decoder::new()
            .with_output(zenjpeg::decoder::Output::Pixels {
                format: None,
                target: zenjpeg::decoder::OutputTarget::SrgbF32Precise,
            })
            .decode(jpeg_bytes, Unstoppable)
            .ok()?;

        let w = decoded.width() as usize;
        let h = decoded.height() as usize;

        // dequant_bias uses SrgbF32Precise → f32 output in [0.0, 1.0], convert to u8
        let f32_pixels = decoded.pixels_f32()?;
        let u8_pixels: Vec<u8> = f32_pixels
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)
            .collect();
        Some(zenjpeg_bench_utils::bytes_to_rgb(&u8_pixels, w, h))
    }
}

// ---------------------------------------------------------------------------
// Deblocking helpers
// ---------------------------------------------------------------------------

/// JPEG zigzag order: maps natural (raster) index → zigzag index.
/// natural_to_zigzag[natural_pos] = zigzag_pos
const NATURAL_TO_ZIGZAG: [usize; 64] = [
    0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42, 3, 8, 12, 17, 25, 30, 41, 43, 9, 11,
    18, 24, 31, 40, 44, 53, 10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60, 21, 34,
    37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63,
];

/// Dequantize and unzigzag: takes zigzag-order coefficients and NATURAL-order quant table
/// (as returned by DecodedCoefficients::quant_tables), returns natural (raster) order
/// f32 coefficients ready for IDCT.
///
/// Note: the decoder parser converts quant tables from zigzag to natural order during
/// DQT parsing (markers.rs:267-273), so quant_tables are always in natural order.
fn dequantize_unzigzag(zigzag_coeffs: &[i16; 64], natural_quant: &[u16; 64]) -> [f32; 64] {
    let mut result = [0.0f32; 64];
    for nat in 0..64 {
        let zi = NATURAL_TO_ZIGZAG[nat];
        result[nat] = zigzag_coeffs[zi] as f32 * natural_quant[nat] as f32;
    }
    result
}

/// Get the DC quantization step for the luma component.
/// Used to scale filter strength — larger quant step = more blocking = stronger filter.
#[allow(dead_code)]
fn get_luma_dc_quant(jpeg_bytes: &[u8]) -> Option<u16> {
    use enough::Unstoppable;
    use zenjpeg::decoder::Decoder;
    let coeffs = Decoder::new()
        .decode_coefficients(jpeg_bytes, Unstoppable)
        .ok()?;
    if coeffs.components.is_empty() {
        return None;
    }
    let qt_idx = coeffs.components[0].quant_table_idx as usize;
    let qt = coeffs.quant_tables.get(qt_idx)?.as_ref()?;
    Some(qt[0]) // DC value is zigzag position 0
}

/// Decode JPEG to planar Y, Cb, Cr (each as Vec<f32> in 0-255 range).
/// For 4:2:0: cb/cr are half-resolution.
fn decode_to_coeff_planes(jpeg_bytes: &[u8]) -> Option<CoeffPlanes> {
    use enough::Unstoppable;
    use zenjpeg::decoder::Decoder;

    let coeffs = Decoder::new()
        .decode_coefficients(jpeg_bytes, Unstoppable)
        .ok()?;

    if coeffs.components.len() < 3 {
        return None;
    }

    let w = coeffs.width as usize;
    let h = coeffs.height as usize;

    let mut planes = Vec::with_capacity(3);

    for ci in 0..3 {
        let comp = &coeffs.components[ci];
        let qt_idx = comp.quant_table_idx as usize;
        let qt = coeffs.quant_tables[qt_idx].as_ref()?;
        let bw = comp.blocks_wide;
        let bh = comp.blocks_high;
        let pw = bw * 8;
        let ph = bh * 8;

        let mut plane = vec![0.0f32; pw * ph];

        for by in 0..bh {
            for bx in 0..bw {
                let block_zigzag = comp.block_at(bx, by);
                let block_arr: [i16; 64] = block_zigzag.try_into().unwrap();
                // dequantize + convert zigzag → natural order for IDCT
                let dequant = dequantize_unzigzag(&block_arr, qt);
                let pixels = zenjpeg::decode::idct::inverse_dct_8x8(&dequant);

                for row in 0..8 {
                    for col in 0..8 {
                        let px = bx * 8 + col;
                        let py = by * 8 + row;
                        if px < pw && py < ph {
                            plane[py * pw + px] = pixels[row * 8 + col] + 128.0;
                        }
                    }
                }
            }
        }

        planes.push(ComponentPlane {
            data: plane,
            width: pw,
            height: ph,
            blocks_wide: bw,
            blocks_high: bh,
            quant_table: *qt,
        });
    }

    Some(CoeffPlanes {
        planes,
        image_width: w,
        image_height: h,
    })
}

struct ComponentPlane {
    data: Vec<f32>,
    width: usize,
    height: usize,
    #[allow(dead_code)]
    blocks_wide: usize,
    #[allow(dead_code)]
    blocks_high: usize,
    quant_table: [u16; 64],
}

struct CoeffPlanes {
    planes: Vec<ComponentPlane>,
    image_width: usize,
    image_height: usize,
}

/// Simple bilinear 2x upsample for chroma planes (4:2:0 → full res).
fn upsample_2x(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; dw * dh];
    for dy in 0..dh {
        let sy_f = (dy as f32 + 0.5) * (sh as f32 / dh as f32) - 0.5;
        let sy0 = (sy_f.floor() as isize).max(0) as usize;
        let sy1 = (sy0 + 1).min(sh - 1);
        let fy = sy_f - sy0 as f32;

        for dx in 0..dw {
            let sx_f = (dx as f32 + 0.5) * (sw as f32 / dw as f32) - 0.5;
            let sx0 = (sx_f.floor() as isize).max(0) as usize;
            let sx1 = (sx0 + 1).min(sw - 1);
            let fx = sx_f - sx0 as f32;

            let v00 = src[sy0 * sw + sx0];
            let v10 = src[sy0 * sw + sx1];
            let v01 = src[sy1 * sw + sx0];
            let v11 = src[sy1 * sw + sx1];

            dst[dy * dw + dx] = v00 * (1.0 - fx) * (1.0 - fy)
                + v10 * fx * (1.0 - fy)
                + v01 * (1.0 - fx) * fy
                + v11 * fx * fy;
        }
    }
    dst
}

/// Convert YCbCr planes (f32, 0-255 range) to RGB ImgVec.
fn ycbcr_planes_to_rgb(y: &[f32], cb: &[f32], cr: &[f32], w: usize, h: usize) -> RgbImage {
    use imgref::ImgVec;
    use rgb::RGB8;

    let mut pixels = vec![RGB8::default(); w * h];
    for i in 0..w * h {
        let yv = y[i];
        let cbv = cb[i] - 128.0;
        let crv = cr[i] - 128.0;
        let r = (yv + 1.402 * crv).round().clamp(0.0, 255.0) as u8;
        let g = (yv - 0.344136 * cbv - 0.714136 * crv)
            .round()
            .clamp(0.0, 255.0) as u8;
        let b = (yv + 1.772 * cbv).round().clamp(0.0, 255.0) as u8;
        pixels[i] = RGB8 { r, g, b };
    }
    ImgVec::new(pixels, w, h)
}

/// Standard reconstruction from coefficient planes (no deblocking).
fn planes_to_rgb(cp: &CoeffPlanes) -> RgbImage {
    let w = cp.image_width;
    let h = cp.image_height;

    let y_plane = &cp.planes[0];
    let cb_plane = &cp.planes[1];
    let cr_plane = &cp.planes[2];

    // Trim Y to image dimensions
    let mut y = vec![0.0f32; w * h];
    for row in 0..h {
        for col in 0..w {
            y[row * w + col] = y_plane.data[row * y_plane.width + col];
        }
    }

    // Upsample chroma if needed
    let cb_up = if cb_plane.width < w || cb_plane.height < h {
        upsample_2x(&cb_plane.data, cb_plane.width, cb_plane.height, w, h)
    } else {
        let mut out = vec![0.0f32; w * h];
        for row in 0..h {
            out[row * w..row * w + w]
                .copy_from_slice(&cb_plane.data[row * cb_plane.width..row * cb_plane.width + w]);
        }
        out
    };
    let cr_up = if cr_plane.width < w || cr_plane.height < h {
        upsample_2x(&cr_plane.data, cr_plane.width, cr_plane.height, w, h)
    } else {
        let mut out = vec![0.0f32; w * h];
        for row in 0..h {
            out[row * w..row * w + w]
                .copy_from_slice(&cr_plane.data[row * cr_plane.width..row * cr_plane.width + w]);
        }
        out
    };

    ycbcr_planes_to_rgb(&y, &cb_up, &cr_up, w, h)
}

// ---------------------------------------------------------------------------
// Strategy: Reconstruct (verify pipeline - should match baseline)
// ---------------------------------------------------------------------------

/// Verification: coefficient decode → IDCT → color convert, NO filtering.
/// This should produce results very close to baseline. If it doesn't,
/// the reconstruction pipeline is broken.
#[allow(dead_code)]
struct ReconstructVerify;

impl DeblockStrategy for ReconstructVerify {
    fn name(&self) -> &str {
        "reconstruct_verify"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        let cp = decode_to_coeff_planes(jpeg_bytes)?;
        Some(planes_to_rgb(&cp))
    }
}

// ---------------------------------------------------------------------------
// Strategy: Boundary 4-tap filter (H.264-inspired)
// ---------------------------------------------------------------------------

/// H.264-style boundary filter. Applies 4-tap weighted average at 8x8 block
/// boundaries. Strength proportional to quantization step.
struct Boundary4Tap;

// Boundary4Tap now uses library implementation: zenjpeg::deblock::boundary

impl DeblockStrategy for Boundary4Tap {
    fn name(&self) -> &str {
        "boundary_4tap"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        let mut cp = decode_to_coeff_planes(jpeg_bytes)?;

        // Use library implementation for each component plane
        for plane in &mut cp.planes {
            let strength = zenjpeg::deblock::BoundaryStrength::from_dc_quant(plane.quant_table[0]);
            zenjpeg::deblock::filter_plane_boundary_4tap(
                &mut plane.data,
                plane.width,
                plane.height,
                strength,
            );
        }

        Some(planes_to_rgb(&cp))
    }
}

// ---------------------------------------------------------------------------
// Strategy: Triage (US 7,079,703 B2 three-category pixel-domain filter)
//
// Kept here (not in the library) because the full-corpus evaluation showed it
// can't beat bilateral_bnd / boundary_4tap at any quality level. Useful as an
// academic reference for the patent but not a shippable deblocker.
// ---------------------------------------------------------------------------

/// Triage filter implementation — ported verbatim from the earlier
/// `zenjpeg::deblock::triage` module after it was removed from the library.
#[allow(dead_code)]
mod triage_impl {
    const BLOCK: usize = 8;

    // 3×3 deringing low-pass kernel from the patent, divided by its sum.
    //   [1 3 1]
    //   [3 6 3]  / 22
    //   [1 3 1]
    const DERING_KERNEL: [i32; 9] = [1, 3, 1, 3, 6, 3, 1, 3, 1];
    const DERING_NORM: f32 = 22.0;

    // 7×7 Gaussian deblocking kernel (σ = 1 pixel, scaled by 1024 and rounded).
    //   [  0    2    7   11    7    2    0]
    //   [  2   19   84  139   84   19    2]
    //   [  7   84  377  621  377   84    7]
    //   [ 11  139  621 1024  621  139   11] / 6436
    //   [  7   84  377  621  377   84    7]
    //   [  2   19   84  139   84   19    2]
    //   [  0    2    7   11    7    2    0]
    #[rustfmt::skip]
    const DEBLOCK_KERNEL: [i32; 49] = [
        0,   2,   7,  11,   7,   2,  0,
        2,  19,  84, 139,  84,  19,  2,
        7,  84, 377, 621, 377,  84,  7,
       11, 139, 621,1024, 621, 139, 11,
        7,  84, 377, 621, 377,  84,  7,
        2,  19,  84, 139,  84,  19,  2,
        0,   2,   7,  11,   7,   2,  0,
    ];
    const DEBLOCK_NORM: f32 = 6436.0;

    #[derive(Debug, Clone, Copy)]
    pub struct TriageConfig {
        pub uniform_threshold: u32,
    }

    impl Default for TriageConfig {
        fn default() -> Self {
            Self {
                uniform_threshold: 64,
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum BlockClass {
        Uniform,
        Transitional,
        Busy,
    }

    pub fn filter_plane_triage(
        plane: &mut [f32],
        width: usize,
        height: usize,
        config: TriageConfig,
    ) {
        assert!(plane.len() >= width * height, "plane buffer too small");

        let nbx = width / BLOCK;
        let nby = height / BLOCK;
        if nbx < 3 || nby < 3 {
            return;
        }

        let varmap = compute_varmap(plane, width, nbx, nby);
        let logicmap = build_logicmap(&varmap, nbx, nby, config.uniform_threshold as i64);

        let mut needs_work = false;
        for &c in &logicmap {
            if !matches!(c, BlockClass::Busy) {
                needs_work = true;
                break;
            }
        }
        if !needs_work {
            return;
        }

        // Kernels must read from the original plane; one clone beats a
        // full-plane convolution pass.
        let src: Vec<f32> = plane[..width * height].to_vec();

        for by in 0..nby {
            for bx in 0..nbx {
                match logicmap[by * nbx + bx] {
                    BlockClass::Uniform => convolve_block(
                        &src,
                        plane,
                        width,
                        height,
                        bx,
                        by,
                        &DEBLOCK_KERNEL,
                        7,
                        DEBLOCK_NORM,
                    ),
                    BlockClass::Transitional => convolve_block(
                        &src,
                        plane,
                        width,
                        height,
                        bx,
                        by,
                        &DERING_KERNEL,
                        3,
                        DERING_NORM,
                    ),
                    BlockClass::Busy => {}
                }
            }
        }
    }

    fn compute_varmap(plane: &[f32], width: usize, nbx: usize, nby: usize) -> Vec<i64> {
        let mut out = vec![0i64; nbx * nby];
        for by in 0..nby {
            for bx in 0..nbx {
                let y0 = by * BLOCK;
                let x0 = bx * BLOCK;
                let mut sum = 0.0_f64;
                for y in y0..y0 + BLOCK {
                    let row = &plane[y * width + x0..y * width + x0 + BLOCK];
                    for &p in row {
                        sum += p as f64;
                    }
                }
                let mean = sum / 64.0;
                let mut sq = 0.0_f64;
                for y in y0..y0 + BLOCK {
                    let row = &plane[y * width + x0..y * width + x0 + BLOCK];
                    for &p in row {
                        let d = p as f64 - mean;
                        sq += d * d;
                    }
                }
                // Sample variance (N-1 = 63), matches Mathematica Variance[].
                out[by * nbx + bx] = (sq / 63.0).round() as i64;
            }
        }
        out
    }

    fn build_logicmap(varmap: &[i64], nbx: usize, nby: usize, thresh1: i64) -> Vec<BlockClass> {
        let mut out = vec![BlockClass::Busy; nbx * nby];
        for i in 1..nby - 1 {
            for j in 1..nbx - 1 {
                let v = |di: isize, dj: isize| -> i64 {
                    let ii = (i as isize + di) as usize;
                    let jj = (j as isize + dj) as usize;
                    varmap[ii * nbx + jj]
                };
                let centre = v(0, 0);
                let mut sum9: i64 = 0;
                for m in -1..=1 {
                    for n in -1..=1 {
                        sum9 += v(m, n);
                    }
                }
                let mean9 = sum9 as f64 / 9.0;
                let mut ssq = 0.0_f64;
                for m in -1..=1 {
                    for n in -1..=1 {
                        let d = v(m, n) as f64 - mean9;
                        ssq += d * d;
                    }
                }
                let stdvar = (ssq / 8.0).sqrt().round() as i64;
                let uniform = mean9.round() as i64;

                let leftavg = (v(-1, -1) + v(0, -1) + v(1, -1)) / 3;
                let rightavg = (v(-1, 1) + v(0, 1) + v(1, 1)) / 3;
                let topavg = (v(-1, -1) + v(-1, 0) + v(-1, 1)) / 3;
                let botavg = (v(1, -1) + v(1, 0) + v(1, 1)) / 3;
                let corner1 = (v(-1, -1) + v(0, -1) + v(-1, 0)) / 3;
                let corner2 = (v(1, -1) + v(0, -1) + v(1, 0)) / 3;
                let corner3 = (v(-1, 1) + v(-1, 0) + v(0, 1)) / 3;
                let corner4 = (v(1, 1) + v(0, 1) + v(1, 0)) / 3;

                let idx = i * nbx + j;

                if uniform <= thresh1 {
                    out[idx] = BlockClass::Uniform;
                    continue;
                }
                if centre > thresh1
                    && (leftavg <= thresh1
                        || rightavg <= thresh1
                        || topavg <= thresh1
                        || botavg <= thresh1
                        || corner1 <= thresh1
                        || corner2 <= thresh1
                        || corner3 <= thresh1
                        || corner4 <= thresh1)
                {
                    out[idx] = BlockClass::Transitional;
                    continue;
                }
                let mut any_quiet_neighbour = false;
                'outer: for m in -1..=1_isize {
                    for n in -1..=1_isize {
                        if (m, n) == (0, 0) {
                            continue;
                        }
                        if v(m, n) <= thresh1 {
                            any_quiet_neighbour = true;
                            break 'outer;
                        }
                    }
                }
                if centre > thresh1 && any_quiet_neighbour {
                    out[idx] = BlockClass::Transitional;
                    continue;
                }
                if (centre - uniform).abs() <= 2 * stdvar {
                    out[idx] = BlockClass::Busy;
                    continue;
                }
                out[idx] = BlockClass::Transitional;
            }
        }
        out
    }

    #[inline]
    fn convolve_block(
        src: &[f32],
        dst: &mut [f32],
        width: usize,
        height: usize,
        bx: usize,
        by: usize,
        kernel: &[i32],
        size: usize,
        norm: f32,
    ) {
        debug_assert!(size * size == kernel.len());
        debug_assert!(size % 2 == 1);
        let radius = size / 2;
        let inv_norm = 1.0_f32 / norm;
        let x0 = bx * BLOCK;
        let y0 = by * BLOCK;
        let interior = x0 >= radius
            && y0 >= radius
            && x0 + BLOCK + radius <= width
            && y0 + BLOCK + radius <= height;

        if interior {
            for y in y0..y0 + BLOCK {
                let row_out = y * width;
                for x in x0..x0 + BLOCK {
                    let mut acc = 0.0_f32;
                    let sy0 = y - radius;
                    let sx0 = x - radius;
                    for dy in 0..size {
                        let row_in = (sy0 + dy) * width + sx0;
                        let krow = dy * size;
                        for dx in 0..size {
                            acc += src[row_in + dx] * kernel[krow + dx] as f32;
                        }
                    }
                    dst[row_out + x] = (acc * inv_norm).clamp(0.0, 255.0);
                }
            }
            return;
        }

        for y in y0..y0 + BLOCK {
            let row_out = y * width;
            for x in x0..x0 + BLOCK {
                let mut acc = 0.0_f32;
                for dy in 0..size {
                    let sy = clamp_edge(y as isize + dy as isize - radius as isize, height);
                    let row_in = sy * width;
                    let krow = dy * size;
                    for dx in 0..size {
                        let sx = clamp_edge(x as isize + dx as isize - radius as isize, width);
                        acc += src[row_in + sx] * kernel[krow + dx] as f32;
                    }
                }
                dst[row_out + x] = (acc * inv_norm).clamp(0.0, 255.0);
            }
        }
    }

    #[inline]
    fn clamp_edge(i: isize, len: usize) -> usize {
        if i < 0 {
            0
        } else if i >= len as isize {
            len - 1
        } else {
            i as usize
        }
    }
}

/// Per-block classification of the luma plane into uniform / transitional /
/// busy, then assembly from a 7×7 Gaussian deblock, a 3×3 low-pass dering, or
/// the original pixels — per the Kriss patent. Chroma is untouched, matching
/// the patent's luma-only design.
struct TriageDecode {
    uniform_threshold: u32,
    /// Cached name string — `triage` (default 64) or `triage_t<N>`.
    name: String,
}

impl TriageDecode {
    fn new(uniform_threshold: u32) -> Self {
        let name = if uniform_threshold == 64 {
            "triage".to_string()
        } else {
            format!("triage_t{uniform_threshold}")
        };
        Self {
            uniform_threshold,
            name,
        }
    }
}

impl DeblockStrategy for TriageDecode {
    fn name(&self) -> &str {
        &self.name
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        let mut cp = decode_to_coeff_planes(jpeg_bytes)?;

        // Patent is luma-only: filter plane 0, leave chroma untouched.
        if let Some(luma) = cp.planes.first_mut() {
            triage_impl::filter_plane_triage(
                &mut luma.data,
                luma.width,
                luma.height,
                triage_impl::TriageConfig {
                    uniform_threshold: self.uniform_threshold,
                },
            );
        }

        Some(planes_to_rgb(&cp))
    }
}

/// Quality-gated triage: only invoke the filter at quality levels where the
/// cid22 sweep showed it is net-positive. Threshold rises slightly as quality
/// drops — heavier quantization produces more artefact-heavy blocks that
/// benefit from more aggressive smoothing. See
/// `benchmarks/triage/deblock_full_2026-04-13.md` plus the `triage_t*` sweep
/// for the calibration data.
///
/// Gate: luma DC quant >= ~50 (≈ Q15 libjpeg-turbo / mozjpeg, ≈ Q20 cjpegli).
/// Above that the filter's over-blurring out-weighs the discontinuity
/// reduction — we fall back to the raw baseline decode.
struct TriageGated;

impl DeblockStrategy for TriageGated {
    fn name(&self) -> &str {
        "triage_gated"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        let probe = detect::probe(jpeg_bytes).ok()?;
        let dc_quant = probe.dqt_tables.first().map(|t| t.values[0]).unwrap_or(1);

        // Above this DC_quant the filter under-performs baseline at every
        // threshold we tested (16…512). Skip to baseline.
        const GATE_DC_QUANT: u16 = 50;
        if dc_quant < GATE_DC_QUANT {
            return decode_jpeg_with_icc(jpeg_bytes).ok();
        }

        // Quality-adaptive uniform threshold. Values from the cid22 sweep
        // (`triage_t*` winners per quality band):
        //   Q ≤ 5   (DC_quant ≥ 120): t128 wins by +0.06 SS2 over t64
        //   Q 10-15 (DC_quant 50-120): t64 default is near-optimum
        let uniform_threshold = if dc_quant >= 120 { 128 } else { 64 };

        let mut cp = decode_to_coeff_planes(jpeg_bytes)?;
        if let Some(luma) = cp.planes.first_mut() {
            triage_impl::filter_plane_triage(
                &mut luma.data,
                luma.width,
                luma.height,
                triage_impl::TriageConfig { uniform_threshold },
            );
        }
        Some(planes_to_rgb(&cp))
    }
}

// ---------------------------------------------------------------------------
// Strategy: Bilateral boundary filter (edge-preserving boundary_4tap)
// ---------------------------------------------------------------------------

/// Like Boundary4Tap but weights neighbors by intensity similarity.
/// Preserves real edges that happen to fall on block boundaries while still
/// smoothing blocking artifacts. sigma_r controls the range kernel width.
struct BilateralBoundary {
    sigma_r: f32,
}

impl BilateralBoundary {
    fn new(sigma_r: f32) -> Self {
        Self { sigma_r }
    }

    /// Bilateral filter at block boundaries. Instead of fixed [1,3,3,1]/8 weights,
    /// the spatial weights are multiplied by range weights based on intensity difference.
    fn filter_plane(plane: &mut [f32], w: usize, h: usize, strength: f32, sigma_r: f32) {
        if strength < 0.5 {
            return;
        }

        let thresh = strength * 0.4;
        let inv_2sigma2 = 1.0 / (2.0 * sigma_r * sigma_r);

        // Vertical boundaries (columns at 8, 16, 24, ...)
        for y in 0..h {
            for bx in 1..(w / 8) {
                let col = bx * 8;
                if col + 1 >= w || col < 2 {
                    continue;
                }

                let p1 = plane[y * w + col - 2];
                let p0 = plane[y * w + col - 1];
                let q0 = plane[y * w + col];
                let q1 = plane[y * w + col + 1];

                let disc = (p0 - q0).abs();
                if disc < thresh {
                    continue;
                }

                // Reference value: midpoint of the boundary pair
                let ref_val = (p0 + q0) * 0.5;

                // Range weights: exp(-diff² / 2σ²)
                let rw_p1 = (-(p1 - ref_val).powi(2) * inv_2sigma2).exp();
                let rw_p0 = (-(p0 - ref_val).powi(2) * inv_2sigma2).exp();
                let rw_q0 = (-(q0 - ref_val).powi(2) * inv_2sigma2).exp();
                let rw_q1 = (-(q1 - ref_val).powi(2) * inv_2sigma2).exp();

                // Spatial weights [1, 3, 3, 1] × range weights
                let w_p1 = 1.0 * rw_p1;
                let w_p0 = 3.0 * rw_p0;
                let w_q0 = 3.0 * rw_q0;
                let w_q1 = 1.0 * rw_q1;
                let w_sum = w_p1 + w_p0 + w_q0 + w_q1;

                if w_sum < 1e-6 {
                    continue;
                }

                let avg = (w_p1 * p1 + w_p0 * p0 + w_q0 * q0 + w_q1 * q1) / w_sum;
                let delta_p = (avg - p0).clamp(-strength, strength);
                let delta_q = (avg - q0).clamp(-strength, strength);

                plane[y * w + col - 1] = (p0 + delta_p).clamp(0.0, 255.0);
                plane[y * w + col] = (q0 + delta_q).clamp(0.0, 255.0);
            }
        }

        // Horizontal boundaries (rows at 8, 16, 24, ...)
        for x in 0..w {
            for by in 1..(h / 8) {
                let row = by * 8;
                if row + 1 >= h || row < 2 {
                    continue;
                }

                let p1 = plane[(row - 2) * w + x];
                let p0 = plane[(row - 1) * w + x];
                let q0 = plane[row * w + x];
                let q1 = plane[(row + 1) * w + x];

                let disc = (p0 - q0).abs();
                if disc < thresh {
                    continue;
                }

                let ref_val = (p0 + q0) * 0.5;

                let rw_p1 = (-(p1 - ref_val).powi(2) * inv_2sigma2).exp();
                let rw_p0 = (-(p0 - ref_val).powi(2) * inv_2sigma2).exp();
                let rw_q0 = (-(q0 - ref_val).powi(2) * inv_2sigma2).exp();
                let rw_q1 = (-(q1 - ref_val).powi(2) * inv_2sigma2).exp();

                let w_p1 = 1.0 * rw_p1;
                let w_p0 = 3.0 * rw_p0;
                let w_q0 = 3.0 * rw_q0;
                let w_q1 = 1.0 * rw_q1;
                let w_sum = w_p1 + w_p0 + w_q0 + w_q1;

                if w_sum < 1e-6 {
                    continue;
                }

                let avg = (w_p1 * p1 + w_p0 * p0 + w_q0 * q0 + w_q1 * q1) / w_sum;
                let delta_p = (avg - p0).clamp(-strength, strength);
                let delta_q = (avg - q0).clamp(-strength, strength);

                plane[(row - 1) * w + x] = (p0 + delta_p).clamp(0.0, 255.0);
                plane[row * w + x] = (q0 + delta_q).clamp(0.0, 255.0);
            }
        }
    }
}

impl DeblockStrategy for BilateralBoundary {
    fn name(&self) -> &str {
        "bilateral_bnd"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        let mut cp = decode_to_coeff_planes(jpeg_bytes)?;

        for plane in &mut cp.planes {
            let dc_quant = plane.quant_table[0] as f32;
            let strength = (dc_quant * 0.25).min(12.0);
            // Fixed sigma_r: doesn't scale with quant. Strength already controls
            // how much correction is applied; sigma_r controls WHICH pixels get
            // filtered. We want tight range kernel at all qualities.
            Self::filter_plane(
                &mut plane.data,
                plane.width,
                plane.height,
                strength,
                self.sigma_r,
            );
        }

        Some(planes_to_rgb(&cp))
    }
}

// ---------------------------------------------------------------------------
// Strategy: CDEF-style directional filter
// ---------------------------------------------------------------------------

/// CDEF-inspired directional constrained nonlinear filter.
/// For each 8x8 block, finds the best direction, then applies a tap filter
/// along that direction with strength derived from the quant table.
struct CDEFDirection;

impl CDEFDirection {
    /// AV1 CDEF directions: 8 angles, each defined by (dx, dy) offsets.
    const DIRECTIONS: [(i32, i32); 8] = [
        (1, 0),   // 0°: horizontal
        (1, 1),   // 45°
        (0, 1),   // 90°: vertical
        (-1, 1),  // 135°
        (1, 0),   // 180° = 0° (same as 0 but we use abs for symmetry)
        (1, -1),  // 225° = 315°
        (0, -1),  // 270° = 90°
        (-1, -1), // 315° = 135°
    ];

    /// Find the best direction for a block by minimizing variance along the direction.
    fn find_direction(plane: &[f32], w: usize, bx: usize, by: usize) -> usize {
        let mut best_dir = 0;
        let mut best_var = f32::MAX;

        // Only check the 4 unique directions (0°, 45°, 90°, 135°)
        for dir in 0..4 {
            let (dx, dy) = Self::DIRECTIONS[dir];
            let mut sum_diff_sq = 0.0f32;
            let mut count = 0;

            // For each pixel in the block, measure orthogonal variance
            for iy in 0..8 {
                for ix in 0..8 {
                    let px = bx * 8 + ix;
                    let py = by * 8 + iy;

                    // Sample along the direction
                    let nx = px as i32 + dx;
                    let ny = py as i32 + dy;

                    if nx >= 0 && (nx as usize) < w && ny >= 0 {
                        let ny_u = ny as usize;
                        let h = plane.len() / w;
                        if ny_u < h {
                            let cur = plane[py * w + px];
                            let next = plane[ny_u * w + nx as usize];
                            sum_diff_sq += (cur - next) * (cur - next);
                            count += 1;
                        }
                    }
                }
            }

            let var = if count > 0 {
                sum_diff_sq / count as f32
            } else {
                f32::MAX
            };
            if var < best_var {
                best_var = var;
                best_dir = dir;
            }
        }

        best_dir
    }

    /// Constrain function: clip large differences (reject outliers).
    #[inline]
    fn constrain(diff: f32, strength: f32, damping: f32) -> f32 {
        let abs_diff = diff.abs();
        if abs_diff >= strength {
            return 0.0;
        }
        let sign = diff.signum();
        // Smooth rolloff near strength threshold
        let dampened = abs_diff.max(0.0) - (abs_diff * abs_diff / (damping * 2.0)).min(abs_diff);
        sign * dampened
    }

    /// Apply CDEF filter to boundary pixels of a plane.
    fn filter_plane(plane: &mut [f32], w: usize, h: usize, strength: f32) {
        if strength < 0.5 {
            return;
        }

        let damping = (strength * 3.0).max(3.0);
        let bw = w / 8;
        let bh = h / 8;

        // Work on a copy so we read original values
        let orig = plane.to_vec();

        for by in 0..bh {
            for bx in 0..bw {
                let dir = Self::find_direction(&orig, w, bx, by);
                let (dx, dy) = Self::DIRECTIONS[dir];

                // Only filter pixels near block boundaries (2 pixels each side)
                for iy in 0..8 {
                    for ix in 0..8 {
                        // Skip interior pixels (not near any block boundary)
                        let near_h_boundary = ix <= 1 || ix >= 6;
                        let near_v_boundary = iy <= 1 || iy >= 6;
                        if !near_h_boundary && !near_v_boundary {
                            continue;
                        }

                        let px = bx * 8 + ix;
                        let py = by * 8 + iy;
                        if px >= w || py >= h {
                            continue;
                        }

                        let center = orig[py * w + px];
                        let mut sum = 0.0f32;

                        // Primary taps: along direction, weights [2, 2]
                        for dist in [1i32, 2] {
                            let tap_weight = if dist == 1 { 2.0 } else { 1.0 };

                            for sign in [-1i32, 1] {
                                let tx = px as i32 + dx * dist * sign;
                                let ty = py as i32 + dy * dist * sign;

                                if tx >= 0 && (tx as usize) < w && ty >= 0 && (ty as usize) < h {
                                    let tap = orig[ty as usize * w + tx as usize];
                                    sum += Self::constrain(tap - center, strength, damping)
                                        * tap_weight;
                                }
                            }
                        }

                        // Apply: center + round(sum / 8)
                        let delta = (sum / 8.0).clamp(-strength, strength);
                        plane[py * w + px] = (center + delta).clamp(0.0, 255.0);
                    }
                }
            }
        }
    }
}

impl DeblockStrategy for CDEFDirection {
    fn name(&self) -> &str {
        "cdef_direction"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        let mut cp = decode_to_coeff_planes(jpeg_bytes)?;

        for plane in &mut cp.planes {
            let dc_quant = plane.quant_table[0] as f32;
            let strength = (dc_quant * 0.3).min(15.0);
            Self::filter_plane(&mut plane.data, plane.width, plane.height, strength);
        }

        Some(planes_to_rgb(&cp))
    }
}

// ---------------------------------------------------------------------------
// Strategy: SGR (Self-Guided Restoration) from AV1
// ---------------------------------------------------------------------------

/// AV1's self-guided restoration filter. Uses box filter to compute local
/// means and variances, then blends original with filtered version.
/// Edge-preserving: pixels in high-variance regions are less affected.
/// AOM patent pledge makes this royalty-free.
struct SGRFilter {
    /// Radius for box filter (1 = 3x3, 2 = 5x5)
    radius: usize,
    /// Noise parameter (controls how much filtering). Higher = more filtering.
    /// Typical range: 10-100 for JPEG deblocking.
    eps: f32,
    /// Blend strength (0.0 = no filter, 1.0 = full filter)
    strength: f32,
}

impl SGRFilter {
    fn new(radius: usize, eps: f32, strength: f32) -> Self {
        Self {
            radius,
            eps,
            strength,
        }
    }

    /// Box-filter SGR on a single plane. The algorithm:
    /// 1. Compute local mean and variance in a (2r+1)×(2r+1) window
    /// 2. Compute shrinkage weight: w = variance / (variance + eps)
    /// 3. Guided output: out = w * original + (1 - w) * mean
    /// 4. Final: blend = alpha * (out - original) + original
    ///
    /// High variance (texture/edges): w → 1, output ≈ original (preserved)
    /// Low variance (smooth/blocking): w → 0, output ≈ local mean (smoothed)
    fn filter_plane(plane: &mut [f32], w: usize, h: usize, radius: usize, eps: f32, alpha: f32) {
        if alpha < 1e-6 || w < 3 || h < 3 {
            return;
        }

        let r = radius as isize;
        let orig = plane[..w * h].to_vec();

        // Use integral images for O(1) box filter per pixel
        // sum[y][x] = sum of values in [0..y, 0..x]
        // sum_sq[y][x] = sum of squared values
        let iw = w + 1;
        let ih = h + 1;
        let mut sum = vec![0.0f64; iw * ih];
        let mut sum_sq = vec![0.0f64; iw * ih];

        for y in 0..h {
            for x in 0..w {
                let v = orig[y * w + x] as f64;
                sum[(y + 1) * iw + (x + 1)] =
                    v + sum[y * iw + (x + 1)] + sum[(y + 1) * iw + x] - sum[y * iw + x];
                sum_sq[(y + 1) * iw + (x + 1)] =
                    v * v + sum_sq[y * iw + (x + 1)] + sum_sq[(y + 1) * iw + x]
                        - sum_sq[y * iw + x];
            }
        }

        let eps_d = eps as f64;

        for y in 0..h {
            let y0 = (y as isize - r).max(0) as usize;
            let y1 = ((y as isize + r + 1) as usize).min(h);
            for x in 0..w {
                let x0 = (x as isize - r).max(0) as usize;
                let x1 = ((x as isize + r + 1) as usize).min(w);

                let count = ((y1 - y0) * (x1 - x0)) as f64;
                let s =
                    sum[y1 * iw + x1] - sum[y0 * iw + x1] - sum[y1 * iw + x0] + sum[y0 * iw + x0];
                let sq = sum_sq[y1 * iw + x1] - sum_sq[y0 * iw + x1] - sum_sq[y1 * iw + x0]
                    + sum_sq[y0 * iw + x0];

                let mean = s / count;
                let variance = (sq / count - mean * mean).max(0.0);

                // Shrinkage: preserve high-variance regions, smooth low-variance
                let shrinkage = variance / (variance + eps_d);

                // Guided output
                let original = orig[y * w + x] as f64;
                let guided = shrinkage * original + (1.0 - shrinkage) * mean;

                // Blend with strength
                let result = original + alpha as f64 * (guided - original);
                plane[y * w + x] = (result as f32).clamp(0.0, 255.0);
            }
        }
    }
}

impl DeblockStrategy for SGRFilter {
    fn name(&self) -> &str {
        "sgr"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        let mut cp = decode_to_coeff_planes(jpeg_bytes)?;

        for plane in &mut cp.planes {
            let dc_quant = plane.quant_table[0] as f32;
            // Scale eps with quantization: higher quant → more noise → more filtering
            let eps = self.eps * dc_quant;
            SGRFilter::filter_plane(
                &mut plane.data,
                plane.width,
                plane.height,
                self.radius,
                eps,
                self.strength,
            );
        }

        Some(planes_to_rgb(&cp))
    }
}

// ---------------------------------------------------------------------------
// Strategy: Coefficient smoothing (single-pass boundary minimization)
// ---------------------------------------------------------------------------

/// Single-pass coefficient refinement: adjusts low-frequency AC coefficients
/// within their quantization intervals to minimize boundary discontinuity.
struct CoeffSmooth;

impl CoeffSmooth {
    /// Single-pass DCT-domain coefficient smoothing across ALL AC frequencies.
    ///
    /// Like CoeffRefineTV but smooths all frequencies (not just low ones).
    /// Uses cardinal neighbor averaging with a single pass, small alpha.
    /// More aggressive than CoeffRefineTV (touches HF) but single-pass (no
    /// iteration), making it faster and less prone to over-smoothing.
    fn process_component(
        zigzag_coeffs: &[i16],
        blocks_wide: usize,
        blocks_high: usize,
        quant_table: &[u16; 64],
    ) -> Vec<f32> {
        let num_blocks = blocks_wide * blocks_high;

        // Dequantize with interval tracking
        let mut dequant = vec![[0.0f32; 64]; num_blocks];
        let mut block_min = vec![[0.0f32; 64]; num_blocks];
        let mut block_max = vec![[0.0f32; 64]; num_blocks];

        for bi in 0..num_blocks {
            let block: [i16; 64] = zigzag_coeffs[bi * 64..(bi + 1) * 64].try_into().unwrap();
            for nat in 0..64 {
                let zi = NATURAL_TO_ZIGZAG[nat];
                let q = quant_table[nat] as f32;
                let mid = block[zi] as f32 * q;
                dequant[bi][nat] = mid;
                block_min[bi][nat] = mid - q * 0.5;
                block_max[bi][nat] = mid + q * 0.5;
            }
        }

        let alpha = 0.10;
        let snapshot = dequant.clone();

        for bi in 0..num_blocks {
            let by = bi / blocks_wide;
            let bx = bi % blocks_wide;

            // Smooth ALL AC coefficients (skip DC)
            for nat in 1..64 {
                let center = snapshot[bi][nat];

                let mut sum = 0.0f32;
                let mut count = 0u32;

                if by > 0 {
                    sum += snapshot[(by - 1) * blocks_wide + bx][nat];
                    count += 1;
                }
                if by + 1 < blocks_high {
                    sum += snapshot[(by + 1) * blocks_wide + bx][nat];
                    count += 1;
                }
                if bx > 0 {
                    sum += snapshot[by * blocks_wide + bx - 1][nat];
                    count += 1;
                }
                if bx + 1 < blocks_wide {
                    sum += snapshot[by * blocks_wide + bx + 1][nat];
                    count += 1;
                }

                if count > 0 {
                    let avg = sum / count as f32;
                    let new_val = center + alpha * (avg - center);
                    dequant[bi][nat] = new_val.clamp(block_min[bi][nat], block_max[bi][nat]);
                }
            }
        }

        // Final IDCT
        let pw = blocks_wide * 8;
        let ph = blocks_high * 8;
        let mut output = vec![0.0f32; pw * ph];
        for bi in 0..num_blocks {
            let by = bi / blocks_wide;
            let bx = bi % blocks_wide;
            let pixels = zenjpeg::decode::idct::inverse_dct_8x8(&dequant[bi]);
            for row in 0..8 {
                for col in 0..8 {
                    output[(by * 8 + row) * pw + bx * 8 + col] = pixels[row * 8 + col] + 128.0;
                }
            }
        }

        output
    }
}

impl DeblockStrategy for CoeffSmooth {
    fn name(&self) -> &str {
        "coeff_smooth"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        use enough::Unstoppable;
        use zenjpeg::decoder::Decoder;

        let coeffs = Decoder::new()
            .decode_coefficients(jpeg_bytes, Unstoppable)
            .ok()?;

        let w = coeffs.width as usize;
        let h = coeffs.height as usize;

        let mut planes = Vec::with_capacity(3);
        for ci in 0..coeffs.components.len().min(3) {
            let comp = &coeffs.components[ci];
            let qt_idx = comp.quant_table_idx as usize;
            let qt = coeffs.quant_tables[qt_idx].as_ref()?;
            let bw = comp.blocks_wide;
            let bh = comp.blocks_high;
            let pw = bw * 8;
            let ph = bh * 8;

            let plane_data = Self::process_component(&comp.coeffs, bw, bh, qt);

            planes.push(ComponentPlane {
                data: plane_data,
                width: pw,
                height: ph,
                blocks_wide: bw,
                blocks_high: bh,
                quant_table: *qt,
            });
        }

        let cp = CoeffPlanes {
            planes,
            image_width: w,
            image_height: h,
        };
        Some(planes_to_rgb(&cp))
    }
}

// ---------------------------------------------------------------------------
// Strategy: Iterative low-frequency DCT coefficient smoothing
// ---------------------------------------------------------------------------

/// Iterative low-frequency DCT coefficient smoothing.
///
/// For each iteration, averages low-frequency AC coefficients with cardinal
/// neighbors (4-connected: up/down/left/right blocks), clamping to quantization
/// intervals. Only modifies coefficients where row+col < 4 in the DCT matrix
/// (the lowest 10 frequencies), leaving high-frequency detail untouched.
///
/// Works purely in DCT domain — no forward DCT needed, avoiding numerical
/// noise from FDCT/IDCT mismatch that destroyed the POCS approach.
struct CoeffRefineTV {
    iterations: usize,
}

impl CoeffRefineTV {
    fn new(iterations: usize) -> Self {
        Self { iterations }
    }

    fn process_component(
        zigzag_coeffs: &[i16],
        blocks_wide: usize,
        blocks_high: usize,
        quant_table: &[u16; 64],
        iterations: usize,
    ) -> Vec<f32> {
        let num_blocks = blocks_wide * blocks_high;

        // Dequantize with interval tracking
        let mut dequant = vec![[0.0f32; 64]; num_blocks];
        let mut block_min = vec![[0.0f32; 64]; num_blocks];
        let mut block_max = vec![[0.0f32; 64]; num_blocks];

        for bi in 0..num_blocks {
            let block: [i16; 64] = zigzag_coeffs[bi * 64..(bi + 1) * 64].try_into().unwrap();
            for nat in 0..64 {
                let zi = NATURAL_TO_ZIGZAG[nat];
                let q = quant_table[nat] as f32;
                let mid = block[zi] as f32 * q;
                dequant[bi][nat] = mid;
                block_min[bi][nat] = mid - q * 0.5;
                block_max[bi][nat] = mid + q * 0.5;
            }
        }

        for iter in 0..iterations {
            let alpha = 0.15 / (1.0 + iter as f32);

            let snapshot = dequant.clone();

            for bi in 0..num_blocks {
                let by = bi / blocks_wide;
                let bx = bi % blocks_wide;

                // Only smooth low-frequency AC coefficients (skip DC)
                for nat in 1..64 {
                    let row = nat / 8;
                    let col = nat % 8;
                    if row + col >= 4 {
                        continue;
                    }

                    let center = snapshot[bi][nat];

                    // Average with cardinal neighbors only
                    let mut sum = 0.0f32;
                    let mut count = 0u32;

                    if by > 0 {
                        sum += snapshot[(by - 1) * blocks_wide + bx][nat];
                        count += 1;
                    }
                    if by + 1 < blocks_high {
                        sum += snapshot[(by + 1) * blocks_wide + bx][nat];
                        count += 1;
                    }
                    if bx > 0 {
                        sum += snapshot[by * blocks_wide + bx - 1][nat];
                        count += 1;
                    }
                    if bx + 1 < blocks_wide {
                        sum += snapshot[by * blocks_wide + bx + 1][nat];
                        count += 1;
                    }

                    if count > 0 {
                        let avg = sum / count as f32;
                        let new_val = center + alpha * (avg - center);
                        dequant[bi][nat] = new_val.clamp(block_min[bi][nat], block_max[bi][nat]);
                    }
                }
            }
        }

        // Final IDCT
        let pw = blocks_wide * 8;
        let ph = blocks_high * 8;
        let mut output = vec![0.0f32; pw * ph];
        for bi in 0..num_blocks {
            let by = bi / blocks_wide;
            let bx = bi % blocks_wide;
            let pixels = zenjpeg::decode::idct::inverse_dct_8x8(&dequant[bi]);
            for row in 0..8 {
                for col in 0..8 {
                    output[(by * 8 + row) * pw + bx * 8 + col] = pixels[row * 8 + col] + 128.0;
                }
            }
        }

        output
    }
}

impl DeblockStrategy for CoeffRefineTV {
    fn name(&self) -> &str {
        "coeff_refine_tv"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        use enough::Unstoppable;
        use zenjpeg::decoder::Decoder;

        let coeffs = Decoder::new()
            .decode_coefficients(jpeg_bytes, Unstoppable)
            .ok()?;

        let w = coeffs.width as usize;
        let h = coeffs.height as usize;

        let mut planes = Vec::with_capacity(3);
        for ci in 0..coeffs.components.len().min(3) {
            let comp = &coeffs.components[ci];
            let qt_idx = comp.quant_table_idx as usize;
            let qt = coeffs.quant_tables[qt_idx].as_ref()?;
            let bw = comp.blocks_wide;
            let bh = comp.blocks_high;
            let pw = bw * 8;
            let ph = bh * 8;

            let plane_data = Self::process_component(&comp.coeffs, bw, bh, qt, self.iterations);

            planes.push(ComponentPlane {
                data: plane_data,
                width: pw,
                height: ph,
                blocks_wide: bw,
                blocks_high: bh,
                quant_table: *qt,
            });
        }

        let cp = CoeffPlanes {
            planes,
            image_width: w,
            image_height: h,
        };
        Some(planes_to_rgb(&cp))
    }
}

// ---------------------------------------------------------------------------
// Strategy: POCS (Projection Onto Convex Sets) — matched FDCT/IDCT
// ---------------------------------------------------------------------------

/// True POCS deblocking with a matched forward/inverse DCT pair.
///
/// The key insight: pixel-domain boundary smoothing + DCT-domain quantization
/// interval clamping. The matched DCT pair ensures the roundtrip is lossless
/// (up to float precision), so the iterations converge instead of diverging.
///
/// Each iteration:
/// 1. IDCT all blocks → pixel plane
/// 2. Apply boundary smoothing (reduce block edge discontinuities)
/// 3. FDCT all blocks → DCT coefficients
/// 4. Clamp each coefficient to its quantization interval
///
/// The quantization intervals are the "convex set" — each coefficient must
/// stay within [int*q - q/2, int*q + q/2]. The boundary smoothing is the
/// "desired property" — reduce visible blocking artifacts.
struct CoeffPOCS {
    iterations: usize,
    /// Fraction of boundary discontinuity to correct per iteration (0.0-1.0)
    correction: f32,
    /// tc multiplier on dc_quant (higher = allow larger corrections)
    tc_mul: f32,
    /// Frequency cutoff: coefficients with row+col >= this are restored to original
    /// 0 = full clamping (all coefficients), 4 = LF only, 8 = no clamping (all HF restored)
    freq_cutoff: usize,
    /// Label for output
    label: &'static str,
}

impl CoeffPOCS {
    fn with_params(
        iterations: usize,
        correction: f32,
        tc_mul: f32,
        freq_cutoff: usize,
        label: &'static str,
    ) -> Self {
        Self {
            iterations,
            correction,
            tc_mul,
            freq_cutoff,
            label,
        }
    }

    /// Compute the 8x8 orthonormal DCT-II basis matrix.
    /// basis[k][n] = alpha(k) * cos(pi * (2n+1) * k / 16)
    /// where alpha(0) = 1/sqrt(8), alpha(k>0) = sqrt(2/8) = 1/2
    fn dct_basis() -> [[f32; 8]; 8] {
        let mut basis = [[0.0f32; 8]; 8];
        for k in 0..8u32 {
            let alpha = if k == 0 {
                1.0 / (8.0f32).sqrt()
            } else {
                (2.0 / 8.0f32).sqrt()
            };
            for n in 0..8u32 {
                basis[k as usize][n as usize] =
                    alpha * (std::f32::consts::PI * (2 * n + 1) as f32 * k as f32 / 16.0).cos();
            }
        }
        basis
    }

    /// 1D forward DCT: output[k] = sum_n basis[k][n] * input[n]
    #[inline]
    fn fdct_1d(input: &[f32; 8], basis: &[[f32; 8]; 8]) -> [f32; 8] {
        let mut output = [0.0f32; 8];
        for k in 0..8 {
            let b = &basis[k];
            output[k] = b[0] * input[0]
                + b[1] * input[1]
                + b[2] * input[2]
                + b[3] * input[3]
                + b[4] * input[4]
                + b[5] * input[5]
                + b[6] * input[6]
                + b[7] * input[7];
        }
        output
    }

    /// 1D inverse DCT: output[n] = sum_k basis[k][n] * input[k] (transpose)
    #[inline]
    fn idct_1d(input: &[f32; 8], basis: &[[f32; 8]; 8]) -> [f32; 8] {
        let mut output = [0.0f32; 8];
        for n in 0..8 {
            output[n] = basis[0][n] * input[0]
                + basis[1][n] * input[1]
                + basis[2][n] * input[2]
                + basis[3][n] * input[3]
                + basis[4][n] * input[4]
                + basis[5][n] * input[5]
                + basis[6][n] * input[6]
                + basis[7][n] * input[7];
        }
        output
    }

    /// 2D forward DCT (separable): F = basis * pixels * basis^T
    fn fdct_2d(block: &[f32; 64], basis: &[[f32; 8]; 8]) -> [f32; 64] {
        // DCT on rows
        let mut temp = [0.0f32; 64];
        for row in 0..8 {
            let input: [f32; 8] = block[row * 8..row * 8 + 8].try_into().unwrap();
            let output = Self::fdct_1d(&input, basis);
            temp[row * 8..row * 8 + 8].copy_from_slice(&output);
        }
        // DCT on columns
        let mut result = [0.0f32; 64];
        for col in 0..8 {
            let mut input = [0.0f32; 8];
            for row in 0..8 {
                input[row] = temp[row * 8 + col];
            }
            let output = Self::fdct_1d(&input, basis);
            for row in 0..8 {
                result[row * 8 + col] = output[row];
            }
        }
        result
    }

    /// 2D inverse DCT (separable): pixels = basis^T * F * basis
    fn idct_2d(block: &[f32; 64], basis: &[[f32; 8]; 8]) -> [f32; 64] {
        // IDCT on rows
        let mut temp = [0.0f32; 64];
        for row in 0..8 {
            let input: [f32; 8] = block[row * 8..row * 8 + 8].try_into().unwrap();
            let output = Self::idct_1d(&input, basis);
            temp[row * 8..row * 8 + 8].copy_from_slice(&output);
        }
        // IDCT on columns
        let mut result = [0.0f32; 64];
        for col in 0..8 {
            let mut input = [0.0f32; 8];
            for row in 0..8 {
                input[row] = temp[row * 8 + col];
            }
            let output = Self::idct_1d(&input, basis);
            for row in 0..8 {
                result[row * 8 + col] = output[row];
            }
        }
        result
    }

    fn process_component(
        zigzag_coeffs: &[i16],
        blocks_wide: usize,
        blocks_high: usize,
        quant_table: &[u16; 64],
        iterations: usize,
        correction: f32,
        tc_mul: f32,
        freq_cutoff: usize,
    ) -> Vec<f32> {
        let basis = Self::dct_basis();
        let num_blocks = blocks_wide * blocks_high;
        let pw = blocks_wide * 8;
        let ph = blocks_high * 8;

        // Derive smoothing threshold from DC quantization step.
        // Large Q = coarse quantization = big artifacts = smooth aggressively.
        // Small Q = fine quantization = subtle artifacts = smooth gently.
        let dc_quant = quant_table[0] as f32;
        let tc = dc_quant * tc_mul;

        // Dequantize to natural order, track quantization intervals
        let mut coeffs = vec![[0.0f32; 64]; num_blocks];
        let mut coeff_min = vec![[0.0f32; 64]; num_blocks];
        let mut coeff_max = vec![[0.0f32; 64]; num_blocks];

        for bi in 0..num_blocks {
            let block: [i16; 64] = zigzag_coeffs[bi * 64..(bi + 1) * 64].try_into().unwrap();
            for nat in 0..64 {
                let zi = NATURAL_TO_ZIGZAG[nat];
                let q = quant_table[nat] as f32;
                let mid = block[zi] as f32 * q;
                coeffs[bi][nat] = mid;
                coeff_min[bi][nat] = mid - q * 0.5;
                coeff_max[bi][nat] = mid + q * 0.5;
            }
        }

        let mut pixels = vec![0.0f32; pw * ph];

        for _iter in 0..iterations {
            // Step 1: IDCT all blocks → pixel plane
            for bi in 0..num_blocks {
                let by = bi / blocks_wide;
                let bx = bi % blocks_wide;
                let block_pixels = Self::idct_2d(&coeffs[bi], &basis);
                for row in 0..8 {
                    let py = by * 8 + row;
                    let base = py * pw + bx * 8;
                    for col in 0..8 {
                        pixels[base + col] = block_pixels[row * 8 + col] + 128.0;
                    }
                }
            }

            // Step 2: Adaptive boundary smoothing in pixel domain.
            // Only correct discontinuities, clamped by tc (from quant step).
            // Only touch the two boundary pixels (p0, q0) — no p1/q1.

            // Horizontal boundaries
            for by in 1..blocks_high {
                let y = by * 8;
                for x in 0..pw {
                    let p0 = pixels[(y - 1) * pw + x];
                    let q0 = pixels[y * pw + x];
                    let disc = p0 - q0;

                    let delta = (disc * correction).clamp(-tc, tc);
                    if delta.abs() < 0.1 {
                        continue;
                    }

                    pixels[(y - 1) * pw + x] -= delta;
                    pixels[y * pw + x] += delta;
                }
            }

            // Vertical boundaries
            for bx in 1..blocks_wide {
                let x = bx * 8;
                for y in 0..ph {
                    let p0 = pixels[y * pw + x - 1];
                    let q0 = pixels[y * pw + x];
                    let disc = p0 - q0;

                    let delta = (disc * correction).clamp(-tc, tc);
                    if delta.abs() < 0.1 {
                        continue;
                    }

                    pixels[y * pw + x - 1] -= delta;
                    pixels[y * pw + x] += delta;
                }
            }

            // Step 3: FDCT all blocks (matched pair — roundtrip is lossless)
            for bi in 0..num_blocks {
                let by = bi / blocks_wide;
                let bx = bi % blocks_wide;
                let mut block_pixels = [0.0f32; 64];
                for row in 0..8 {
                    let py = by * 8 + row;
                    let base = py * pw + bx * 8;
                    for col in 0..8 {
                        block_pixels[row * 8 + col] = pixels[base + col] - 128.0;
                    }
                }
                coeffs[bi] = Self::fdct_2d(&block_pixels, &basis);
            }

            // Step 4: Frequency-selective projection onto quantization intervals.
            // LF coefficients (row+col < 4): clamp to full quantization interval.
            //   These control block-to-block smoothness — the target of deblocking.
            // HF coefficients (row+col >= 4): restore to original values.
            //   This prevents boundary smoothing from introducing parasitic HF noise
            //   that degrades interior pixels.
            for bi in 0..num_blocks {
                let block: [i16; 64] = zigzag_coeffs[bi * 64..(bi + 1) * 64].try_into().unwrap();
                for nat in 0..64 {
                    let row = nat / 8;
                    let col = nat % 8;
                    if freq_cutoff == 0 || row + col < freq_cutoff {
                        // Allowed band: clamp to quantization interval (allow movement)
                        coeffs[bi][nat] =
                            coeffs[bi][nat].clamp(coeff_min[bi][nat], coeff_max[bi][nat]);
                    } else {
                        // Frozen band: restore to original dequantized value
                        let zi = NATURAL_TO_ZIGZAG[nat];
                        let q = quant_table[nat] as f32;
                        coeffs[bi][nat] = block[zi] as f32 * q;
                    }
                }
            }
        }

        // Final IDCT to pixel plane
        for bi in 0..num_blocks {
            let by = bi / blocks_wide;
            let bx = bi % blocks_wide;
            let block_pixels = Self::idct_2d(&coeffs[bi], &basis);
            for row in 0..8 {
                let py = by * 8 + row;
                let base = py * pw + bx * 8;
                for col in 0..8 {
                    pixels[base + col] = block_pixels[row * 8 + col] + 128.0;
                }
            }
        }

        pixels
    }
}

impl DeblockStrategy for CoeffPOCS {
    fn name(&self) -> &str {
        self.label
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        use enough::Unstoppable;
        use zenjpeg::decoder::Decoder;

        let coeffs = Decoder::new()
            .decode_coefficients(jpeg_bytes, Unstoppable)
            .ok()?;

        let w = coeffs.width as usize;
        let h = coeffs.height as usize;

        let mut planes = Vec::with_capacity(3);
        for ci in 0..coeffs.components.len().min(3) {
            let comp = &coeffs.components[ci];
            let qt_idx = comp.quant_table_idx as usize;
            let qt = coeffs.quant_tables[qt_idx].as_ref()?;
            let bw = comp.blocks_wide;
            let bh = comp.blocks_high;
            let pw = bw * 8;
            let ph = bh * 8;

            let plane_data = Self::process_component(
                &comp.coeffs,
                bw,
                bh,
                qt,
                self.iterations,
                self.correction,
                self.tc_mul,
                self.freq_cutoff,
            );

            planes.push(ComponentPlane {
                data: plane_data,
                width: pw,
                height: ph,
                blocks_wide: bw,
                blocks_high: bh,
                quant_table: *qt,
            });
        }

        let cp = CoeffPlanes {
            planes,
            image_width: w,
            image_height: h,
        };
        Some(planes_to_rgb(&cp))
    }
}

// ---------------------------------------------------------------------------
// Strategy: Knusperli (Google) — single-pass DCT-domain boundary correction
// ---------------------------------------------------------------------------

/// Knusperli-style deblocking. Now uses library: zenjpeg::deblock::knusperli
struct Knusperli;

impl DeblockStrategy for Knusperli {
    fn name(&self) -> &str {
        "knusperli"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        use enough::Unstoppable;
        use zenjpeg::decoder::Decoder;

        let coeffs = Decoder::new()
            .decode_coefficients(jpeg_bytes, Unstoppable)
            .ok()?;

        let w = coeffs.width as usize;
        let h = coeffs.height as usize;

        let mut planes = Vec::with_capacity(3);
        for ci in 0..coeffs.components.len().min(3) {
            let comp = &coeffs.components[ci];
            let qt_idx = comp.quant_table_idx as usize;
            let qt = coeffs.quant_tables[qt_idx].as_ref()?;
            let bw = comp.blocks_wide;
            let bh = comp.blocks_high;
            let pw = bw * 8;
            let ph = bh * 8;

            // Use library Knusperli implementation
            let plane_data =
                zenjpeg::deblock::knusperli::process_component(&comp.coeffs, bw, bh, qt);

            planes.push(ComponentPlane {
                data: plane_data,
                width: pw,
                height: ph,
                blocks_wide: bw,
                blocks_high: bh,
                quant_table: *qt,
            });
        }

        let cp = CoeffPlanes {
            planes,
            image_width: w,
            image_height: h,
        };
        Some(planes_to_rgb(&cp))
    }
}

// ---------------------------------------------------------------------------
// Strategy: QuantSmooth bilateral (jpeg-quantsmooth low-quality mode)
// ---------------------------------------------------------------------------

/// DCT-domain coefficient smoothing (jpeg-quantsmooth algorithm).
///
/// For each AC coefficient position, compute a bilateral-weighted average
/// from the 3x3 block neighborhood (same coefficient in neighboring blocks).
/// Clamp to quantization interval. Iterate.
///
/// This is fundamentally different from pixel-domain approaches: it smooths
/// individual DCT frequencies across block boundaries using spatial coherence.
struct QuantSmoothBilateral;

impl QuantSmoothBilateral {
    const ITERATIONS: usize = 4;

    fn process_component(
        zigzag_coeffs: &[i16],
        blocks_wide: usize,
        blocks_high: usize,
        quant_table: &[u16; 64],
    ) -> Vec<f32> {
        let pw = blocks_wide * 8;
        let ph = blocks_high * 8;
        let num_blocks = blocks_wide * blocks_high;

        // Dequantize all blocks with interval tracking
        let mut dequant = vec![[0.0f32; 64]; num_blocks];
        let mut block_min = vec![[0.0f32; 64]; num_blocks];
        let mut block_max = vec![[0.0f32; 64]; num_blocks];

        for bi in 0..num_blocks {
            let block: [i16; 64] = zigzag_coeffs[bi * 64..(bi + 1) * 64].try_into().unwrap();
            for nat in 0..64 {
                let zi = NATURAL_TO_ZIGZAG[nat];
                let q = quant_table[nat] as f32;
                let mid = block[zi] as f32 * q;
                dequant[bi][nat] = mid;
                block_min[bi][nat] = mid - q * 0.5;
                block_max[bi][nat] = mid + q * 0.5;
            }
        }

        for iter in 0..Self::ITERATIONS {
            // Decreasing blend strength — conservative to avoid
            // over-smoothing at low quality where quant steps are large
            let alpha = 0.25 / (1.0 + iter as f32 * 0.3);

            // Snapshot for bilateral weight computation (avoid read-write race)
            let snapshot = dequant.clone();

            for bi in 0..num_blocks {
                let by = bi / blocks_wide;
                let bx = bi % blocks_wide;

                // Only smooth mid/high-frequency AC coefficients.
                // Low-frequency coefficients carry structural info and
                // shouldn't be averaged across blocks.
                for nat in 1..64 {
                    let row = nat / 8;
                    let col = nat % 8;
                    if row + col < 2 {
                        continue;
                    } // skip DC and two lowest AC
                    let q = quant_table[nat] as f32;
                    if q < 1.0 {
                        continue;
                    }
                    let center = snapshot[bi][nat];

                    // Bilateral range = 2.0 * quant step for this coefficient
                    let range = q * 2.0;

                    // Weighted average from 3×3 block neighborhood
                    let mut sum = 0.0f32;
                    let mut weight_sum = 0.0f32;

                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = bx as i32 + dx;
                            let ny = by as i32 + dy;
                            if nx < 0
                                || nx >= blocks_wide as i32
                                || ny < 0
                                || ny >= blocks_high as i32
                            {
                                continue;
                            }
                            let ni = ny as usize * blocks_wide + nx as usize;
                            let neighbor = snapshot[ni][nat];

                            // Bilateral weight: high when neighbor is similar
                            let diff = (center - neighbor).abs();
                            let t = (range - diff).max(0.0);
                            // Distance weight: cardinal=1.0, diagonal=0.707
                            let dw = if dx == 0 || dy == 0 {
                                1.0
                            } else {
                                1.0 / std::f32::consts::SQRT_2
                            };
                            let w = t * t * dw;

                            sum += neighbor * w;
                            weight_sum += w;
                        }
                    }

                    if weight_sum > 0.0 {
                        let smoothed = sum / weight_sum;
                        // Blend toward smoothed value
                        let new_val = center + alpha * (smoothed - center);
                        // Clamp to quantization interval
                        dequant[bi][nat] = new_val.clamp(block_min[bi][nat], block_max[bi][nat]);
                    }
                }
            }
        }

        // Final IDCT
        let mut output = vec![0.0f32; pw * ph];
        for bi in 0..num_blocks {
            let by = bi / blocks_wide;
            let bx = bi % blocks_wide;
            let pixels = zenjpeg::decode::idct::inverse_dct_8x8(&dequant[bi]);
            for row in 0..8 {
                for col in 0..8 {
                    output[(by * 8 + row) * pw + bx * 8 + col] = pixels[row * 8 + col] + 128.0;
                }
            }
        }

        output
    }
}

impl DeblockStrategy for QuantSmoothBilateral {
    fn name(&self) -> &str {
        "quantsmooth_bilateral"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        use enough::Unstoppable;
        use zenjpeg::decoder::Decoder;

        let coeffs = Decoder::new()
            .decode_coefficients(jpeg_bytes, Unstoppable)
            .ok()?;

        let w = coeffs.width as usize;
        let h = coeffs.height as usize;

        let mut planes = Vec::with_capacity(3);
        for ci in 0..coeffs.components.len().min(3) {
            let comp = &coeffs.components[ci];
            let qt_idx = comp.quant_table_idx as usize;
            let qt = coeffs.quant_tables[qt_idx].as_ref()?;
            let bw = comp.blocks_wide;
            let bh = comp.blocks_high;
            let pw = bw * 8;
            let ph = bh * 8;

            let plane_data = Self::process_component(&comp.coeffs, bw, bh, qt);

            planes.push(ComponentPlane {
                data: plane_data,
                width: pw,
                height: ph,
                blocks_wide: bw,
                blocks_high: bh,
                quant_table: *qt,
            });
        }

        let cp = CoeffPlanes {
            planes,
            image_width: w,
            image_height: h,
        };
        Some(planes_to_rgb(&cp))
    }
}

// ---------------------------------------------------------------------------
// Strategy: Adaptive (content-aware deblocking)
// ---------------------------------------------------------------------------

/// Content-aware adaptive deblocking with quality-dependent strategy selection.
///
/// Three-tier dispatch based on content type and quality:
/// - **Low quality photos** (DC quant >= 27): Knusperli DCT-domain smoothing
///   (+14.5 SS2 at Q5 turbo vs +9.3 for boundary_4tap)
/// - **Mid-high quality photos** (DC quant < 27): Boundary 4-tap filter
///   (+0.9 SS2 reliably at all quality levels)
/// - **Screenshots at Q10+**: Skip entirely (up to -36.7 SS2 harm from deblocking)
struct Adaptive;

impl DeblockStrategy for Adaptive {
    fn name(&self) -> &str {
        "adaptive"
    }

    fn decode(&self, jpeg_bytes: &[u8]) -> Option<RgbImage> {
        use zenjpeg::detect::content;

        // Probe encoder info from headers
        let probe = detect::probe(jpeg_bytes).ok()?;

        // Classify content from luma coefficients
        let (content_type, zero_ac_frac) = {
            use enough::Unstoppable;
            use zenjpeg::decoder::Decoder;
            let coeffs = Decoder::new()
                .decode_coefficients(jpeg_bytes, Unstoppable)
                .ok()?;
            let luma = coeffs.components.first()?;
            let num_blocks = luma.blocks_wide * luma.blocks_high;
            content::classify_from_luma_coefficients(&luma.coeffs, num_blocks)
        };

        // Get recommendation
        let rec = content::recommend_deblock(&probe, content_type, zero_ac_frac);

        match rec.action {
            content::DeblockAction::Skip => {
                // Return baseline decode (no deblocking)
                decode_jpeg_with_icc(jpeg_bytes).ok()
            }
            content::DeblockAction::Boundary4Tap => Boundary4Tap.decode(jpeg_bytes),
            content::DeblockAction::Knusperli => Knusperli.decode(jpeg_bytes),
        }
    }
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

struct Args {
    generate: bool,
    measure: bool,
    bench: bool,
    corpus: String,
    max_images: usize,
    strategies: Vec<Box<dyn DeblockStrategy>>,
    verbose: bool,
}

fn parse_args() -> Args {
    let mut args = Args {
        generate: false,
        measure: false,
        bench: false,
        corpus: "gb82+cid22".to_string(),
        max_images: usize::MAX,
        strategies: vec![
            Box::new(BaselineDecode),
            Box::new(DequantBiasDecode),
            Box::new(Boundary4Tap),
            Box::new(TriageDecode::new(64)),
            Box::new(TriageGated),
            // Bilateral boundary: sigma_r=15.0 (range kernel, preserves edges >30 intensity diff)
            Box::new(BilateralBoundary::new(15.0)),
            Box::new(CDEFDirection),
            // SGR: radius=2 (5x5), eps=0.5, strength=0.8
            Box::new(SGRFilter::new(2, 0.5, 0.8)),
            Box::new(Knusperli),
            Box::new(QuantSmoothBilateral),
            Box::new(CoeffSmooth),
            Box::new(CoeffRefineTV::new(4)),
            // POCS: 2 iterations, 15% correction, full interval clamping
            Box::new(CoeffPOCS::with_params(2, 0.15, 0.25, 0, "pocs")),
            // Adaptive: content-aware dispatch (skip for screenshots, boundary_4tap for photos)
            Box::new(Adaptive),
        ],
        verbose: false,
    };

    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--generate" => args.generate = true,
            "--measure" => args.measure = true,
            "--bench" => args.bench = true,
            "--corpus" => {
                if let Some(s) = iter.next() {
                    args.corpus = s;
                }
            }
            "--images" => {
                args.max_images = iter
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(usize::MAX);
            }
            "--strategy" | "--strategies" => {
                // Comma-separated allow-list. Baseline is always retained so
                // the delta tables still have a reference column.
                let list = iter.next().unwrap_or_default();
                let wanted: Vec<String> = list.split(',').map(|s| s.trim().to_string()).collect();
                args.strategies.retain(|s| {
                    let n = s.name();
                    n == "baseline" || wanted.iter().any(|w| w == n)
                });
                if args.strategies.is_empty() {
                    eprintln!("--strategy: no matches for {list:?}");
                    std::process::exit(1);
                }
            }
            "--verbose" | "-v" => args.verbose = true,
            "--help" | "-h" => {
                eprintln!("Usage: deblock_harness [OPTIONS]");
                eprintln!("  --generate       Encode cached JPEGs (skip if already cached)");
                eprintln!("  --measure        Run measurements with deblock strategies");
                eprintln!("  --bench          Benchmark decode timing per strategy");
                eprintln!("  --corpus <name>  gb82, cid22, gb82-sc, or gb82+cid22 (default)");
                eprintln!("  --images <N>     Max images per corpus");
                eprintln!("  --strategy <csv> Run only these strategies (baseline is always kept)");
                eprintln!("  --verbose        Per-image output");
                eprintln!();
                eprintln!("With no flags, runs both --generate and --measure.");
                std::process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(1);
            }
        }
    }

    // Default: both phases
    if !args.generate && !args.measure {
        args.generate = true;
        args.measure = true;
    }

    args
}

// ---------------------------------------------------------------------------
// Image loading
// ---------------------------------------------------------------------------

fn load_corpus_images(corpus_name: &str, max_images: usize) -> Vec<ImageData> {
    let cc = codec_corpus::Corpus::new().expect("codec-corpus unavailable");
    let mut images = Vec::new();

    let corpora: Vec<&str> = match corpus_name {
        "gb82+cid22" => vec!["gb82", "cid22"],
        other => vec![other],
    };

    for name in corpora {
        let dir = match name {
            "gb82" => cc.get("gb82").expect("gb82 not found"),
            "cid22" => cc
                .get("CID22")
                .expect("CID22 not found")
                .join("CID22-512/validation"),
            "gb82-sc" => cc.get("gb82-sc").expect("gb82-sc not found"),
            other => {
                eprintln!("Unknown corpus: {other}");
                continue;
            }
        };

        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("cannot read corpus dir")
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .is_some_and(|ext| ext == "png" || ext == "PNG")
            })
            .collect();
        paths.sort();

        for path in paths.into_iter().take(max_images) {
            match ImageData::from_path(&path) {
                Some(img) => images.push(img),
                None => eprintln!("  skip {}: load failed", path.display()),
            }
        }
    }

    images
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

/// Encode with libjpeg-turbo cjpeg CLI (4:2:0). Returns JPEG bytes.
fn encode_turbo_420(ppm_path: &Path, quality: u8) -> Option<Vec<u8>> {
    let output = Command::new("cjpeg")
        .arg("-quality")
        .arg(quality.to_string())
        .arg(ppm_path)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(output.stdout)
}

/// Encode with mozjpeg-rs (in-process, progressive 4:2:0).
fn encode_mozjpeg_420(pixels: &[u8], w: usize, h: usize, quality: u8) -> Option<Vec<u8>> {
    mozjpeg_rs::Encoder::new(mozjpeg_rs::Preset::ProgressiveSmallest)
        .quality(quality)
        .subsampling(mozjpeg_rs::Subsampling::S420)
        .encode_rgb(pixels, w as u32, h as u32)
        .ok()
}

/// Encode with cjpegli CLI. Returns JPEG bytes.
fn encode_cjpegli(png_path: &Path, quality: u8, tmp_dir: &Path) -> Option<Vec<u8>> {
    let stem = png_path.file_stem().unwrap_or_default().to_string_lossy();
    let tmp_out = tmp_dir.join(format!("cjpegli_{stem}_q{quality}.jpg"));
    let output = Command::new("cjpegli")
        .arg(png_path)
        .arg(&tmp_out)
        .arg("-q")
        .arg(quality.to_string())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let data = std::fs::read(&tmp_out).ok()?;
    std::fs::remove_file(&tmp_out).ok();
    Some(data)
}

/// Write PPM for cjpeg CLI input.
fn write_ppm(path: &Path, pixels: &[u8], w: usize, h: usize) -> std::io::Result<()> {
    let mut f = std::fs::File::create(path)?;
    write!(f, "P6\n{w} {h}\n255\n")?;
    f.write_all(pixels)?;
    Ok(())
}

/// Cache key: encoder/image_name_qXX.jpg
fn cache_path(encoder: Encoder, image_name: &str, quality: u8) -> PathBuf {
    cache_dir()
        .join("sources")
        .join(encoder.dir_name())
        .join(format!("{image_name}_q{quality}.jpg"))
}

/// Generate all cached encoded JPEGs. Skips files that already exist.
fn generate_cache(images: &[ImageData]) {
    let sources_dir = cache_dir().join("sources");

    // Create directories
    for enc in Encoder::all() {
        let dir = sources_dir.join(enc.dir_name());
        std::fs::create_dir_all(&dir).expect("cannot create cache dir");
    }

    let tmp_dir = cache_dir().join("tmp");
    std::fs::create_dir_all(&tmp_dir).expect("cannot create tmp dir");

    // Count what needs encoding
    let mut needed = 0u64;
    let mut cached = 0u64;
    for img in images {
        for &enc in Encoder::all() {
            for &q in &QUALITY_LEVELS {
                if cache_path(enc, &img.name, q).exists() {
                    cached += 1;
                } else {
                    needed += 1;
                }
            }
        }
    }

    eprintln!(
        "Cache: {cached} existing, {needed} to encode ({} images x {} encoders x {} qualities)",
        images.len(),
        Encoder::all().len(),
        QUALITY_LEVELS.len()
    );

    if needed == 0 {
        eprintln!("All JPEGs cached, nothing to encode.");
        return;
    }

    let progress = AtomicUsize::new(0);
    let total = needed as usize;
    let start = Instant::now();

    // Build work items
    struct EncodeJob {
        encoder: Encoder,
        quality: u8,
        image_idx: usize,
    }

    let mut jobs = Vec::new();
    for (i, img) in images.iter().enumerate() {
        for &enc in Encoder::all() {
            for &q in &QUALITY_LEVELS {
                if !cache_path(enc, &img.name, q).exists() {
                    jobs.push(EncodeJob {
                        encoder: enc,
                        quality: q,
                        image_idx: i,
                    });
                }
            }
        }
    }

    // Pre-write PPM files for turbo (cjpeg needs file input)
    let ppm_dir = tmp_dir.join("ppm");
    std::fs::create_dir_all(&ppm_dir).expect("cannot create ppm dir");

    let needs_ppm: Vec<usize> = jobs
        .iter()
        .filter(|j| j.encoder == Encoder::Turbo420)
        .map(|j| j.image_idx)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();

    for &idx in &needs_ppm {
        let img = &images[idx];
        let ppm_path = ppm_dir.join(format!("{}.ppm", img.name));
        if !ppm_path.exists() {
            write_ppm(&ppm_path, &img.pixels, img.width, img.height)
                .unwrap_or_else(|e| panic!("write PPM {}: {e}", ppm_path.display()));
        }
    }

    // Encode in parallel
    jobs.par_iter().for_each(|job| {
        let img = &images[job.image_idx];
        let out_path = cache_path(job.encoder, &img.name, job.quality);

        let jpeg = match job.encoder {
            Encoder::Turbo420 => {
                let ppm_path = ppm_dir.join(format!("{}.ppm", img.name));
                encode_turbo_420(&ppm_path, job.quality)
            }
            Encoder::Mozjpeg420 => {
                encode_mozjpeg_420(&img.pixels, img.width, img.height, job.quality)
            }
            Encoder::Cjpegli => {
                // cjpegli needs PNG input — find the original
                let cc = codec_corpus::Corpus::new().unwrap();
                let png_path = find_source_png(&cc, &img.name);
                match png_path {
                    Some(p) => encode_cjpegli(&p, job.quality, &tmp_dir),
                    None => {
                        eprintln!("  cannot find PNG for {}", img.name);
                        None
                    }
                }
            }
        };

        if let Some(data) = jpeg {
            if let Err(e) = std::fs::write(&out_path, &data) {
                eprintln!("  write error {}: {e}", out_path.display());
            }
        } else {
            eprintln!(
                "  encode failed: {} q{} {}",
                img.name,
                job.quality,
                job.encoder.display_name()
            );
        }

        let done = progress.fetch_add(1, Ordering::Relaxed) + 1;
        if done % 50 == 0 || done == total {
            let elapsed = start.elapsed().as_secs_f64();
            let rate = done as f64 / elapsed;
            let remaining = (total - done) as f64 / rate;
            eprint!(
                "\r  Encoded {done}/{total} ({:.0}/s, {:.0}s remaining)    ",
                rate, remaining
            );
        }
    });

    eprintln!("\n  Done in {:.1}s", start.elapsed().as_secs_f64());

    // Cleanup PPMs
    std::fs::remove_dir_all(&ppm_dir).ok();
}

/// Find the original PNG source for an image name.
/// `name` may include the .png extension (e.g., "baby-lossless.png").
fn find_source_png(cc: &codec_corpus::Corpus, name: &str) -> Option<PathBuf> {
    // Strip .png/.PNG extension if present (ImageData.name includes extension)
    let stem = name
        .strip_suffix(".png")
        .or_else(|| name.strip_suffix(".PNG"))
        .unwrap_or(name);

    // Try gb82
    if let Ok(gb82) = cc.get("gb82") {
        let path = gb82.join(format!("{stem}.png"));
        if path.exists() {
            return Some(path);
        }
    }

    // Try CID22
    if let Ok(cid22) = cc.get("CID22") {
        let path = cid22.join(format!("CID22-512/validation/{stem}.png"));
        if path.exists() {
            return Some(path);
        }
        // Some CID22 images may use .PNG extension
        let path = cid22.join(format!("CID22-512/validation/{stem}.PNG"));
        if path.exists() {
            return Some(path);
        }
    }

    // Try gb82-sc
    if let Ok(sc) = cc.get("gb82-sc") {
        let path = sc.join(format!("{stem}.png"));
        if path.exists() {
            return Some(path);
        }
    }

    None
}

// ---------------------------------------------------------------------------
// Measurement
// ---------------------------------------------------------------------------

/// Boundary discontinuity metric: mean |p0-q0| at 8x8 block boundaries.
/// Computed on the Y (luma) channel. Returns (smooth_mean, edge_mean, overall_mean).
fn boundary_discontinuity(img: &RgbImage) -> (f64, f64, f64) {
    let w = img.width();
    let h = img.height();
    let buf = img.buf();

    // Convert to Y channel (BT.601)
    let mut y = vec![0f32; w * h];
    for row in 0..h {
        for col in 0..w {
            let px = buf[row * img.stride() + col];
            y[row * w + col] = 0.299 * px.r as f32 + 0.587 * px.g as f32 + 0.114 * px.b as f32;
        }
    }

    let mut smooth_sum = 0.0f64;
    let mut smooth_count = 0u64;
    let mut edge_sum = 0.0f64;
    let mut edge_count = 0u64;

    // Edge threshold: if local gradient > this, it's an edge region
    let edge_thresh = 20.0f32;

    // Vertical boundaries (between columns 7-8, 15-16, etc.)
    for by in 0..h {
        for bx_idx in 1..(w / 8) {
            let col = bx_idx * 8;
            if col >= w {
                break;
            }
            let p0 = y[by * w + col - 1];
            let q0 = y[by * w + col];
            let disc = (p0 - q0).abs();

            // Check if this is an edge region: gradient magnitude around boundary
            let p1 = if col >= 2 { y[by * w + col - 2] } else { p0 };
            let q1 = if col + 1 < w { y[by * w + col + 1] } else { q0 };
            let grad = ((p0 - p1).abs() + (q1 - q0).abs()) * 0.5;

            if grad > edge_thresh {
                edge_sum += disc as f64;
                edge_count += 1;
            } else {
                smooth_sum += disc as f64;
                smooth_count += 1;
            }
        }
    }

    // Horizontal boundaries (between rows 7-8, 15-16, etc.)
    for bx in 0..w {
        for by_idx in 1..(h / 8) {
            let row = by_idx * 8;
            if row >= h {
                break;
            }
            let p0 = y[(row - 1) * w + bx];
            let q0 = y[row * w + bx];
            let disc = (p0 - q0).abs();

            let p1 = if row >= 2 { y[(row - 2) * w + bx] } else { p0 };
            let q1 = if row + 1 < h {
                y[(row + 1) * w + bx]
            } else {
                q0
            };
            let grad = ((p0 - p1).abs() + (q1 - q0).abs()) * 0.5;

            if grad > edge_thresh {
                edge_sum += disc as f64;
                edge_count += 1;
            } else {
                smooth_sum += disc as f64;
                smooth_count += 1;
            }
        }
    }

    let smooth_mean = if smooth_count > 0 {
        smooth_sum / smooth_count as f64
    } else {
        0.0
    };
    let edge_mean = if edge_count > 0 {
        edge_sum / edge_count as f64
    } else {
        0.0
    };
    let total = smooth_sum + edge_sum;
    let total_count = smooth_count + edge_count;
    let overall = if total_count > 0 {
        total / total_count as f64
    } else {
        0.0
    };

    (smooth_mean, edge_mean, overall)
}

/// Interior sharpness metric: Laplacian variance at pixels NOT adjacent to 8x8 boundaries.
/// Higher = sharper. Measured on Y (luma) channel.
/// Only considers pixels at least 2 pixels away from any 8x8 block boundary,
/// so deblocking filters that only touch boundary pixels cannot affect this metric.
fn interior_sharpness(img: &RgbImage) -> f64 {
    let w = img.width();
    let h = img.height();
    if w < 4 || h < 4 {
        return 0.0;
    }
    let buf = img.buf();

    // Convert to Y channel (BT.601)
    let mut y = vec![0f32; w * h];
    for row in 0..h {
        for col in 0..w {
            let px = buf[row * img.stride() + col];
            y[row * w + col] = 0.299 * px.r as f32 + 0.587 * px.g as f32 + 0.114 * px.b as f32;
        }
    }

    // Compute Laplacian (discrete: center*4 - up - down - left - right) at interior pixels
    // "Interior" = at least 2 pixels from any 8x8 block boundary
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut count = 0u64;

    for row in 1..h - 1 {
        // Skip rows adjacent to horizontal block boundaries (rows 0,1,6,7 of each block)
        let row_in_block = row % 8;
        if row_in_block <= 1 || row_in_block >= 6 {
            continue;
        }

        for col in 1..w - 1 {
            // Skip columns adjacent to vertical block boundaries
            let col_in_block = col % 8;
            if col_in_block <= 1 || col_in_block >= 6 {
                continue;
            }

            let center = y[row * w + col];
            let up = y[(row - 1) * w + col];
            let down = y[(row + 1) * w + col];
            let left = y[row * w + col - 1];
            let right = y[row * w + col + 1];

            let laplacian = 4.0 * center - up - down - left - right;
            sum += laplacian as f64;
            sum_sq += (laplacian * laplacian) as f64;
            count += 1;
        }
    }

    if count == 0 {
        return 0.0;
    }

    let mean = sum / count as f64;
    // Variance of Laplacian = E[L^2] - E[L]^2
    (sum_sq / count as f64) - mean * mean
}

#[derive(Debug)]
struct Measurement {
    image: String,
    encoder: Encoder,
    quality: u8,
    strategy: String,
    ssim2: f64,
    dssim: f64,
    butteraugli: f64,
    boundary_smooth: f64,
    boundary_edge: f64,
    boundary_overall: f64,
    sharpness: f64,
    file_size: usize,
    detected_encoder: String,
    detected_quality: String,
    /// Fraction of luma blocks with all-zero AC coefficients (0.0-1.0).
    /// High values indicate screenshot/synthetic content.
    zero_ac_frac: f64,
}

/// Run measurements for all cached JPEGs with all strategies.
fn run_measurements(
    images: &[ImageData],
    strategies: &[Box<dyn DeblockStrategy>],
    verbose: bool,
) -> Vec<Measurement> {
    let results_dir = results_dir();
    std::fs::create_dir_all(results_dir).expect("cannot create results dir");

    // Build work items: (image_idx, encoder, quality)
    struct MeasureJob {
        image_idx: usize,
        encoder: Encoder,
        quality: u8,
    }

    let mut jobs = Vec::new();
    for (i, img) in images.iter().enumerate() {
        for &enc in Encoder::all() {
            for &q in &QUALITY_LEVELS {
                let path = cache_path(enc, &img.name, q);
                if path.exists() {
                    jobs.push(MeasureJob {
                        image_idx: i,
                        encoder: enc,
                        quality: q,
                    });
                }
            }
        }
    }

    eprintln!(
        "Measuring {} cached JPEGs x {} strategies = {} decode+measure ops",
        jobs.len(),
        strategies.len(),
        jobs.len() * strategies.len()
    );

    let progress = AtomicUsize::new(0);
    let total = jobs.len() * strategies.len();
    let start = Instant::now();

    // Measure in parallel over jobs (strategies are fast, parallelize over images)
    let measurements: Vec<Vec<Measurement>> = jobs
        .par_iter()
        .map(|job| {
            let img = &images[job.image_idx];
            let jpeg_path = cache_path(job.encoder, &img.name, job.quality);
            let jpeg_bytes = match std::fs::read(&jpeg_path) {
                Ok(b) => b,
                Err(_) => return vec![],
            };

            // Probe encoder detection
            let probe = detect::probe(&jpeg_bytes).ok();
            let detected_encoder = probe
                .as_ref()
                .map(|p| format!("{:?}", p.encoder))
                .unwrap_or_else(|| "ProbeError".to_string());
            let detected_quality = probe
                .as_ref()
                .map(|p| format!("{:?}", p.quality))
                .unwrap_or_else(|| "?".to_string());

            // Verify encoder detection
            if let Some(ref p) = probe {
                let expected = job.encoder.expected_family();
                let actual = p.encoder;
                if actual != expected {
                    eprintln!(
                        "  DETECTION MISMATCH: {} q{} {} — expected {:?}, got {:?}",
                        img.name,
                        job.quality,
                        job.encoder.display_name(),
                        expected,
                        actual
                    );
                }
            }

            // Compute zero-AC-block fraction for luma (content classification signal)
            let zero_ac_frac = {
                use enough::Unstoppable;
                use zenjpeg::decoder::Decoder;
                Decoder::new()
                    .decode_coefficients(&jpeg_bytes, Unstoppable)
                    .ok()
                    .and_then(|coeffs| {
                        let luma = coeffs.components.first()?;
                        let num_blocks = luma.blocks_wide * luma.blocks_high;
                        if num_blocks == 0 {
                            return Some(0.0);
                        }
                        let mut zero_ac_count = 0u64;
                        for bi in 0..num_blocks {
                            let block = luma.block(bi);
                            // Zigzag positions 1..64 are AC coefficients
                            if block[1..64].iter().all(|&c| c == 0) {
                                zero_ac_count += 1;
                            }
                        }
                        Some(zero_ac_count as f64 / num_blocks as f64)
                    })
                    .unwrap_or(0.0)
            };

            // Build reference RgbImage from source pixels
            let reference = {
                use imgref::ImgVec;
                use rgb::RGB8;
                let px: Vec<RGB8> = img
                    .pixels
                    .as_chunks::<3>().0.iter()
                    .map(|c| RGB8 {
                        r: c[0],
                        g: c[1],
                        b: c[2],
                    })
                    .collect();
                ImgVec::new(px, img.width, img.height)
            };

            let mut results = Vec::with_capacity(strategies.len());

            for strategy in strategies {
                let decoded = match strategy.decode(&jpeg_bytes) {
                    Some(d) => d,
                    None => {
                        eprintln!(
                            "  decode failed: {} q{} {} [{}]",
                            img.name,
                            job.quality,
                            job.encoder.display_name(),
                            strategy.name()
                        );
                        continue;
                    }
                };

                // Quality metrics vs source
                let ssim2 = QualityMetrics::ssimulacra2(reference.as_ref(), decoded.as_ref());
                let dssim_val = QualityMetrics::dssim(reference.as_ref(), decoded.as_ref());
                let ba = QualityMetrics::butteraugli(reference.as_ref(), decoded.as_ref());

                // Boundary discontinuity
                let (bsmooth, bedge, boverall) = boundary_discontinuity(&decoded);

                // Interior sharpness (Laplacian variance at non-boundary pixels)
                let sharp = interior_sharpness(&decoded);

                if verbose {
                    eprintln!(
                        "  {:<20} {:>10} q{:<3} [{:<13}] SS2={:6.2} DSSIM={:.5} BA={:5.2} BD={:.2} SH={:.1}",
                        img.name,
                        job.encoder.display_name(),
                        job.quality,
                        strategy.name(),
                        ssim2,
                        dssim_val,
                        ba,
                        bsmooth,
                        sharp
                    );
                }

                results.push(Measurement {
                    image: img.name.clone(),
                    encoder: job.encoder,
                    quality: job.quality,
                    strategy: strategy.name().to_string(),
                    ssim2,
                    dssim: dssim_val,
                    butteraugli: ba,
                    boundary_smooth: bsmooth,
                    boundary_edge: bedge,
                    boundary_overall: boverall,
                    sharpness: sharp,
                    file_size: jpeg_bytes.len(),
                    detected_encoder: detected_encoder.clone(),
                    detected_quality: detected_quality.clone(),
                    zero_ac_frac,
                });

                let done = progress.fetch_add(1, Ordering::Relaxed) + 1;
                if done % 20 == 0 || done == total {
                    let elapsed = start.elapsed().as_secs_f64();
                    let rate = done as f64 / elapsed;
                    let remaining = (total - done) as f64 / rate;
                    eprint!(
                        "\r  Measured {done}/{total} ({:.1}/s, {:.0}s remaining)    ",
                        rate, remaining
                    );
                }
            }

            results
        })
        .collect();

    let measurements: Vec<Measurement> = measurements.into_iter().flatten().collect();
    eprintln!(
        "\n  Done: {} measurements in {:.1}s",
        measurements.len(),
        start.elapsed().as_secs_f64()
    );

    measurements
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

fn write_csv(measurements: &[Measurement], path: &Path) {
    let mut f = std::fs::File::create(path).expect("cannot create CSV");
    writeln!(
        f,
        "image,encoder,quality,strategy,ssim2,dssim,butteraugli,bd_smooth,bd_edge,bd_overall,\
         sharpness,file_size,detected_encoder,detected_quality,zero_ac_frac"
    )
    .unwrap();

    for m in measurements {
        writeln!(
            f,
            "{},{},{},{},{:.4},{:.6},{:.4},{:.4},{:.4},{:.4},{:.2},{},{},{},{:.4}",
            m.image,
            m.encoder.dir_name(),
            m.quality,
            m.strategy,
            m.ssim2,
            m.dssim,
            m.butteraugli,
            m.boundary_smooth,
            m.boundary_edge,
            m.boundary_overall,
            m.sharpness,
            m.file_size,
            m.detected_encoder,
            m.detected_quality,
            m.zero_ac_frac,
        )
        .unwrap();
    }
}

/// Print summary table: mean metrics per encoder × quality × strategy.
fn print_summary(measurements: &[Measurement]) {
    // Group by (strategy, encoder, quality) → collect metrics [ss2, dssim, ba, bd_smooth, sharpness]
    let mut groups: BTreeMap<(String, Encoder, u8), Vec<[f64; 5]>> = BTreeMap::new();

    for m in measurements {
        groups
            .entry((m.strategy.clone(), m.encoder, m.quality))
            .or_default()
            .push([
                m.ssim2,
                m.dssim,
                m.butteraugli,
                m.boundary_smooth,
                m.sharpness,
            ]);
    }

    // Get all strategies
    let strategies: Vec<String> = measurements
        .iter()
        .map(|m| m.strategy.clone())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();

    for strategy in &strategies {
        eprintln!("\n=== Strategy: {} ===", strategy);
        eprintln!(
            "{:<14} {:>3}  {:>7} {:>8} {:>7} {:>7}  {:>3}",
            "Encoder", "Q", "SS2", "DSSIM", "BA", "BD_sm", "N"
        );
        eprintln!("{}", "-".repeat(62));

        for &enc in Encoder::all() {
            for &q in &QUALITY_LEVELS {
                if let Some(vals) = groups.get(&(strategy.clone(), enc, q)) {
                    let n = vals.len();
                    let mean = |i: usize| vals.iter().map(|v| v[i]).sum::<f64>() / n as f64;

                    eprintln!(
                        "{:<14} {:>3}  {:>7.2} {:>8.5} {:>7.2} {:>7.2}  {:>3}",
                        enc.dir_name(),
                        q,
                        mean(0), // ss2
                        mean(1), // dssim
                        mean(2), // ba
                        mean(3), // bd_smooth
                        n
                    );
                }
            }
        }
    }

    // Delta table: strategy improvements over baseline
    if strategies.len() > 1 {
        eprintln!("\n=== Deltas vs baseline ===");
        for strategy in strategies.iter().filter(|s| *s != "baseline") {
            eprintln!("\n--- {} vs baseline ---", strategy);
            eprintln!(
                "{:<14} {:>3}  {:>8} {:>10} {:>8} {:>8} {:>8}",
                "Encoder", "Q", "dSS2", "dDSSIM", "dBA", "dBD_sm", "dSH"
            );
            eprintln!("{}", "-".repeat(75));

            for &enc in Encoder::all() {
                for &q in &QUALITY_LEVELS {
                    let baseline_key = ("baseline".to_string(), enc, q);
                    let strategy_key = (strategy.clone(), enc, q);

                    if let (Some(base), Some(strat)) =
                        (groups.get(&baseline_key), groups.get(&strategy_key))
                    {
                        let n = base.len().min(strat.len());
                        let delta = |i: usize| {
                            strat.iter().map(|v| v[i]).sum::<f64>() / n as f64
                                - base.iter().map(|v| v[i]).sum::<f64>() / n as f64
                        };

                        eprintln!(
                            "{:<14} {:>3}  {:>+8.3} {:>+10.6} {:>+8.3} {:>+8.3} {:>+8.3}",
                            enc.dir_name(),
                            q,
                            delta(0), // dSS2
                            delta(1), // dDSSIM
                            delta(2), // dBA
                            delta(3), // dBD_sm
                            delta(4), // dSH
                        );
                    }
                }
            }
        }
    }

    // Detection accuracy
    let mut correct = 0usize;
    let mut total = 0usize;
    let mut mismatches = Vec::new();
    // Deduplicate: check once per (encoder, quality, image)
    let mut seen = std::collections::HashSet::new();
    for m in measurements {
        if m.strategy != "baseline" {
            continue;
        }
        let key = (m.encoder, m.quality, m.image.clone());
        if !seen.insert(key) {
            continue;
        }
        total += 1;
        let expected = format!("{:?}", m.encoder.expected_family());
        if m.detected_encoder == expected {
            correct += 1;
        } else {
            mismatches.push(format!(
                "  {} q{} {}: expected {}, got {}",
                m.image,
                m.quality,
                m.encoder.dir_name(),
                expected,
                m.detected_encoder
            ));
        }
    }

    eprintln!("\n=== Encoder Detection ===");
    eprintln!("Correct: {correct}/{total}");
    if !mismatches.is_empty() {
        eprintln!("Mismatches:");
        for mm in &mismatches[..mismatches.len().min(20)] {
            eprintln!("{mm}");
        }
        if mismatches.len() > 20 {
            eprintln!("  ... and {} more", mismatches.len() - 20);
        }
    }
}

// ---------------------------------------------------------------------------
// Benchmark: decode-only timing per strategy
// ---------------------------------------------------------------------------

fn run_bench(strategies: &[Box<dyn DeblockStrategy>]) {
    // Use cached JPEGs at a few quality levels
    let qualities = [20, 50, 85];
    let encoder = Encoder::Turbo420;

    // Collect all available cached files for this encoder
    let cache_dir = cache_dir().join("sources").join(encoder.dir_name());

    // Find image names from Q50 files
    let mut image_names: Vec<String> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&cache_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.ends_with("_q50.jpg") {
                let stem = name.trim_end_matches("_q50.jpg").to_string();
                image_names.push(stem);
            }
        }
    }
    image_names.sort();

    if image_names.is_empty() {
        eprintln!("No cached JPEGs found! Run --generate first.");
        return;
    }

    // Load all JPEGs into memory
    let mut jpeg_data: Vec<(String, u8, Vec<u8>)> = Vec::new();
    for name in &image_names {
        for &q in &qualities {
            let path = cache_path(encoder, name, q);
            if let Ok(bytes) = std::fs::read(&path) {
                jpeg_data.push((name.clone(), q, bytes));
            }
        }
    }

    let n_images = jpeg_data.len();
    eprintln!(
        "Benchmarking {} strategies x {} images ({} names x {} qualities)",
        strategies.len(),
        n_images,
        image_names.len(),
        qualities.len()
    );

    const WARMUP: usize = 1;
    const ITERS: usize = 3;

    // First: measure the shared coefficient decode + f32 IDCT cost
    // (decode_to_coeff_planes + planes_to_rgb without any enhancement)
    eprintln!("Measuring shared coeff decode + f32 IDCT baseline...");
    for _ in 0..WARMUP {
        for (_, _, bytes) in &jpeg_data {
            let cp = decode_to_coeff_planes(bytes);
            if let Some(cp) = cp {
                let _ = std::hint::black_box(planes_to_rgb(&cp));
            }
        }
    }
    let start = Instant::now();
    for _ in 0..ITERS {
        for (_, _, bytes) in &jpeg_data {
            let cp = decode_to_coeff_planes(bytes);
            if let Some(cp) = cp {
                let _ = std::hint::black_box(planes_to_rgb(&cp));
            }
        }
    }
    let coeff_baseline_ms = start.elapsed().as_secs_f64() * 1000.0 / ITERS as f64;

    // Now measure each strategy
    println!();
    println!(
        "{:<25} {:>8} {:>9} {:>10} {:>12}",
        "Strategy", "Total ms", "ms/image", "vs i16dec", "vs coeff_dec"
    );
    println!("{}", "-".repeat(68));

    let mut baseline_total = 0.0f64;

    // Print shared coeff decode cost
    println!(
        "{:<25} {:>8.1} {:>9.2} {:>10} {:>12}",
        "(coeff decode+IDCT)",
        coeff_baseline_ms,
        coeff_baseline_ms / n_images as f64,
        "",
        "(shared base)"
    );

    for strategy in strategies {
        // Warmup
        for _ in 0..WARMUP {
            for (_, _, bytes) in &jpeg_data {
                let _ = strategy.decode(bytes);
            }
        }

        // Timed iterations
        let start = Instant::now();
        for _ in 0..ITERS {
            for (_, _, bytes) in &jpeg_data {
                let _ = std::hint::black_box(strategy.decode(bytes));
            }
        }
        let elapsed = start.elapsed().as_secs_f64() * 1000.0; // ms
        let total = elapsed / ITERS as f64;
        let per_image = total / n_images as f64;

        let name = strategy.name();
        if name == "baseline" {
            baseline_total = total;
            println!(
                "{:<25} {:>8.1} {:>9.2} {:>10} {:>12}",
                name, total, per_image, "1.00x", "n/a (i16)"
            );
        } else {
            let vs_i16 = total / baseline_total;
            let enhancement_ms = total - coeff_baseline_ms;
            let enhancement_per = enhancement_ms / n_images as f64;
            if enhancement_ms > 0.0 {
                println!(
                    "{:<25} {:>8.1} {:>9.2} {:>9.1}x {:>+8.0}ms ({:>+.2}/img)",
                    name, total, per_image, vs_i16, enhancement_ms, enhancement_per
                );
            } else {
                println!(
                    "{:<25} {:>8.1} {:>9.2} {:>9.1}x {:>12}",
                    name, total, per_image, vs_i16, "(faster)"
                );
            }
        }
    }

    eprintln!(
        "\n({} images x {} iters, {} warmup, turbo-420 Q{{20,50,85}})",
        n_images, ITERS, WARMUP
    );
    eprintln!(
        "All non-baseline strategies share coeff decode + f32 IDCT cost ({:.1}ms).",
        coeff_baseline_ms
    );
    eprintln!("The last column shows additional cost beyond that shared base.");
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    let args = parse_args();

    if args.bench {
        run_bench(&args.strategies);
        return;
    }

    eprintln!("Loading corpus: {}", args.corpus);
    let images = load_corpus_images(&args.corpus, args.max_images);
    eprintln!("Loaded {} images", images.len());

    if images.is_empty() {
        eprintln!("No images found!");
        return;
    }

    if args.generate {
        eprintln!("\n--- Phase 1: Generate cached JPEGs ---");
        generate_cache(&images);
    }

    if args.measure {
        eprintln!("\n--- Phase 2: Measure with strategies ---");
        let measurements = run_measurements(&images, &args.strategies, args.verbose);

        if measurements.is_empty() {
            eprintln!("No measurements collected! Run --generate first.");
            return;
        }

        // Write CSV
        let csv_path = results_dir().join("baseline.csv");
        write_csv(&measurements, &csv_path);
        eprintln!("\nCSV written to: {}", csv_path.display());

        // Print summary
        print_summary(&measurements);
    }
}
