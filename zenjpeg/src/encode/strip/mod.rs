//! Strip-based low-memory JPEG encoding.
//!
//! This module implements a strip-based encoder that processes the image
//! in horizontal strips (MCU rows), avoiding full-plane f32 allocations.
//!
//! # Memory Model
//!
//! Traditional encoder peak memory for 12MP (4000x3000):
//! - f32 YCbCr planes: ~137 MB
//! - f32 downsampled chroma: ~23 MB
//! - i16 quantized blocks: ~36 MB
//! - Total: ~230 MB measured
//!
//! Strip-based encoder with incremental quantization:
//! - f32 strip buffers (reused): ~1 MB
//! - f32 pending iMCU DCT blocks (2x): ~0.7 MB (double-buffered)
//! - i16 quantized blocks: ~36 MB
//! - AQ accumulators: ~2.5 MB
//! - Total: ~40 MB (vs 72 MB without incremental quantization)
//!
//! # Algorithm
//!
//! For each strip of 16 rows (2 MCU rows for 4:2:0):
//! 1. Convert RGB -> YCbCr (f32 strips, reused)
//! 2. Accumulate AQ features for this strip
//! 3. Downsample chroma if needed
//! 4. DCT -> store f32 coefficients in pending buffer
//! 5. If AQ returns strengths for previous iMCU:
//!    - Quantize pending f32 -> i16
//!    - Append to final i16 storage
//! 6. Swap pending buffers
//!
//! After all strips:
//! 1. Flush last iMCU (quantize remaining pending blocks)
//! 2. Build optimized Huffman tables
//! 3. Encode from stored i16 blocks

// Dead-code analysis note: several items here are reachable only through
// the `__test-utils` pub surface (benches, examples, debugging tools) or
// through target-dependent SIMD dispatch tiers, so the default build
// cannot see their consumers. Suppress dead-code noise for the default
// build; keep the crate warning-clean so REAL warnings stay visible.
#![cfg_attr(not(feature = "__test-utils"), allow(dead_code))]

mod convert;
#[cfg(test)]
mod padding_tests;

use crate::encode::encoder_types::{DownsamplingMethod, YCbCrPlanes};
use crate::encode::layout::LayoutParams;
use crate::error::Result;
use crate::foundation::alloc::{
    EncodeStats, try_alloc_filled, try_alloc_zeroed_f32_tracked, try_with_capacity_tracked,
};
use crate::foundation::consts::DCT_BLOCK_SIZE;
use crate::foundation::simd_types::{QuantTableSimd, ZeroBiasSimd};
use crate::quant::aq::streaming::StreamingAQ;
use crate::quant::{QuantTable, ZeroBiasParams};
use crate::types::{PixelFormat, Subsampling};

// Trellis quantization support
use crate::encode::trellis::TrellisConfig;
use crate::encode::trellis::TrellisContext;
use crate::foundation::consts::JPEG_ZIGZAG_ORDER;

/// Quantization context: groups all quantization tables and bias parameters.
///
/// This struct is created once via `set_quant_tables()` and ensures all
/// quantization parameters are set together (no partial initialization).
#[derive(Debug, Clone)]
pub struct QuantContext {
    // SIMD quantization tables (for fast quantization)
    pub y_quant_simd: QuantTableSimd,
    pub cb_quant_simd: QuantTableSimd,
    pub cr_quant_simd: QuantTableSimd,
    pub y_zero_bias_simd: ZeroBiasSimd,
    pub cb_zero_bias_simd: ZeroBiasSimd,
    pub cr_zero_bias_simd: ZeroBiasSimd,

    // Original tables (for progressive encoding and table output)
    pub y_quant: QuantTable,
    pub cb_quant: QuantTable,
    pub cr_quant: QuantTable,
    pub y_zero_bias: ZeroBiasParams,
    pub cb_zero_bias: ZeroBiasParams,
    pub cr_zero_bias: ZeroBiasParams,
}

/// Flat, resolved boundary-continuity refinement knobs as consumed by
/// [`StripProcessor`]. Produced at the public-API → internal-state boundary
/// from the composable [`crate::encode::encoder_config::BoundaryRdConfig`].
///
/// Kept `pub(crate)` — it is a hot-path resolved shape, not a public API.
/// A value with `shrink == 1.0` produces no refinement (the retry picks the
/// same result), which is equivalent to `BoundaryRd::Off`.
#[cfg(feature = "__boundary-rd")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoundaryRdFlat {
    /// Seam-jump weight (α) in the D_b term.
    pub alpha: f32,
    /// D_b trigger threshold, expressed as a multiplier of per-block
    /// AC DCT energy.
    pub threshold: f32,
    /// AQ-strength multiplier applied on each retry. `1.0` disables
    /// retries (they pick the same result).
    pub shrink: f32,
    /// Maximum retries per triggered block.
    pub max_retries: u8,
    /// Whether the above-neighbor (top-edge) term is included in D_b.
    pub above: bool,
    /// Drift-gain adaptive scaling: effective α for a candidate with
    /// coefficient-delta L1 `d` (vs the baseline quantize) is
    /// `α_base × (1 + drift_gain × d / 64)`. `0.0` disables.
    pub drift_gain: f32,
    /// Per-retry α multiplier: `α_k = α_0 × retry_beta^k`. `1.0`
    /// disables. Applied multiplicatively with `drift_gain`.
    pub retry_beta: f32,
}

/// Live boundary-RD state owned by a [`StripProcessor`].
///
/// `None` in `StripProcessor::boundary_rd` means the feature is off and
/// the entire refinement module stays out of the hot path. When `Some`,
/// the Vec buffers are allocated lazily inside the refinement method
/// (they start empty on first iMCU and get `resize`d to `blocks_w`).
///
/// Edge caches are **flat `Vec<[f32; 8]>`**, not `Vec<Option<[f32; 8]>>`:
/// validity is tracked by `row_started` (per-row, reset on row start)
/// and `above_row_written` (one bit total, flips true once any full
/// block row has been committed). Eliminates per-block Option-tag
/// branches in the hot path.
#[cfg(feature = "__boundary-rd")]
#[derive(Debug)]
pub(crate) struct BoundaryRdState {
    /// Resolved per-block knobs.
    pub config: BoundaryRdFlat,
    /// Per-block-row cache of the committed right-edge column for the
    /// last-written block in the current row. Indexed by `bx` in
    /// `0..blocks_w`. Only valid for indices `< row_emitted` within the
    /// current row.
    pub left_rec_edges: Vec<[f32; 8]>,
    /// Companion cache: the *original* (unquantized IDCT) right-edge
    /// column of each committed block in the current row. Avoids the
    /// redundant `idct_reference_block_fast(&prev_dct)` at each bx>0 block
    /// (it was already computed when processing block bx-1).
    pub left_orig_edges: Vec<[f32; 8]>,
    /// How many blocks in the current row have been emitted so far.
    /// Reset to 0 at each row boundary; `row_emitted` entries in both
    /// `left_*_edges` are live and contain the committed/original
    /// right-edge of those blocks.
    pub row_emitted: usize,
    /// Per-column cache of the committed bottom-edge row for the block
    /// directly above (reconstructed, post-quantize). Persists across
    /// iMCUs so the first block row of a new iMCU can consult the last
    /// row of the previous iMCU. Only populated when `config.above`.
    pub above_rec_edges: Vec<[f32; 8]>,
    /// Companion buffer holding the *original* (unquantized IDCT)
    /// bottom-edge row of the block above — needed for the "orig" side
    /// of the symmetric D_b term.
    pub above_orig_edges: Vec<[f32; 8]>,
    /// True once at least one full block row has been written into the
    /// `above_*` buffers. Flips to `true` exactly when the first row
    /// of an image finishes emitting; the second and subsequent rows
    /// read the full `above_*` buffer.
    pub above_row_written: bool,
}

#[cfg(feature = "__boundary-rd")]
impl BoundaryRdState {
    pub fn new(config: BoundaryRdFlat) -> Self {
        Self {
            config,
            left_rec_edges: Vec::new(),
            left_orig_edges: Vec::new(),
            row_emitted: 0,
            above_rec_edges: Vec::new(),
            above_orig_edges: Vec::new(),
            above_row_written: false,
        }
    }
}

impl QuantContext {
    /// Creates a default quantization context for tests (standard JPEG tables at q75).
    #[cfg(test)]
    fn default_for_tests() -> Self {
        let qt = QuantTable {
            values: [16; 64],
            precision: 0,
        };
        let zb = ZeroBiasParams::for_ycbcr(1.0, 0);
        Self::new(qt.clone(), qt.clone(), qt, zb.clone(), zb.clone(), zb)
    }

    /// Creates a new quantization context from the component tables.
    pub fn new(
        y_quant: QuantTable,
        cb_quant: QuantTable,
        cr_quant: QuantTable,
        y_zero_bias: ZeroBiasParams,
        cb_zero_bias: ZeroBiasParams,
        cr_zero_bias: ZeroBiasParams,
    ) -> Self {
        Self {
            y_quant_simd: QuantTableSimd::from_values(&y_quant.values),
            cb_quant_simd: QuantTableSimd::from_values(&cb_quant.values),
            cr_quant_simd: QuantTableSimd::from_values(&cr_quant.values),
            y_zero_bias_simd: ZeroBiasSimd::from_params(&y_zero_bias),
            cb_zero_bias_simd: ZeroBiasSimd::from_params(&cb_zero_bias),
            cr_zero_bias_simd: ZeroBiasSimd::from_params(&cr_zero_bias),
            y_quant,
            cb_quant,
            cr_quant,
            y_zero_bias,
            cb_zero_bias,
            cr_zero_bias,
        }
    }
}

use crate::foundation::simd_types::Block8x8f;
use archmage::prelude::*;
use magetypes::simd::generic::f32x8 as GenericF32x8;

/// Block extraction with level shift: returns Block8x8f directly.
///
/// Assumes strip is properly padded (MCU-aligned) so no bounds checking needed.
/// This is the fast path for the hot encoding loop.
///
/// IMPORTANT: Applies level shift (-128) as required for JPEG DCT.
///
/// # Safety invariant
/// `strip` must have at least `(local_by * 8 + 7) * strip_width + bx * 8 + 8` elements.
/// This is guaranteed by MCU-aligned padding in `LayoutParams::padded_width`.
#[inline]
pub(crate) fn extract_block_from_strip_wide(
    strip: &[f32],
    bx: usize,
    local_by: usize,
    strip_width: usize,
) -> Block8x8f {
    incant!(extract_block_impl(strip, bx, local_by, strip_width))
}

#[magetypes(v3, neon, wasm128, scalar)]
#[inline(always)]
fn extract_block_impl(
    token: Token,
    strip: &[f32],
    bx: usize,
    local_by: usize,
    strip_width: usize,
) -> Block8x8f {
    #[allow(non_camel_case_types)]
    type f32x8 = GenericF32x8<Token>;

    let x_start = bx * 8;
    let y_start = local_by * 8;

    let last_row_end = (y_start + 7) * strip_width + x_start + 8;
    debug_assert!(
        last_row_end <= strip.len(),
        "extract_block_impl: block ({bx}, {local_by}) out of bounds \
         (need {last_row_end}, have {}; strip_width={strip_width})",
        strip.len(),
    );

    let level_shift = f32x8::splat_t(token, 128.0);
    let mut rows = [[0.0f32; 8]; 8];
    for dy in 0..8 {
        let row_start = (y_start + dy) * strip_width + x_start;
        let src = f32x8::load_t(token, strip[row_start..row_start + 8].try_into().unwrap());
        rows[dy] = (src - level_shift).to_array();
    }

    Block8x8f { rows }
}

/// Performs forward DCT on a block, dispatching to archmage SIMD when available.
///
/// When an archmage token is available (x86_64 with AVX2),
/// uses the token-based archmage implementation. Otherwise falls back to the
/// portable wide crate implementation.
#[cfg(target_arch = "x86_64")]
#[inline]
fn forward_dct_dispatch(
    token: Option<crate::encode::mage_simd::Desktop64>,
    block: &Block8x8f,
) -> Block8x8f {
    if let Some(t) = token {
        return crate::encode::mage_simd::mage_forward_dct_8x8_wide(t, block);
    }
    crate::encode::dct::simd::forward_dct_8x8_wide(block)
}

/// Performs forward DCT on a block using wasm SIMD128 when available.
///
/// When a `Wasm128Token` is available, calls the wasm128-specific magetypes
/// DCT directly, bypassing the `incant!` dispatch in `forward_dct_8x8_wide`.
#[cfg(target_arch = "wasm32")]
#[inline]
fn forward_dct_dispatch(token: Option<archmage::Wasm128Token>, block: &Block8x8f) -> Block8x8f {
    if let Some(t) = token {
        return crate::encode::dct::simd::forward_dct_8x8_wide_wasm(t, block);
    }
    crate::encode::dct::simd::forward_dct_8x8_wide(block)
}

/// Performs forward DCT on a block (generic fallback for non-x86_64, non-wasm32).
/// The `_token` parameter is ignored but accepted for API consistency.
#[cfg(not(any(target_arch = "x86_64", target_arch = "wasm32")))]
#[inline]
fn forward_dct_dispatch(_token: (), block: &Block8x8f) -> Block8x8f {
    crate::encode::dct::simd::forward_dct_8x8_wide(block)
}

// StreamingAQ uses rolling buffers for low memory (~2.5 MB for 4K vs 33 MB).

/// Ring-buffered pending DCT blocks for iMCU overlap.
///
/// Holds raw f32 DCT coefficients until AQ strengths are available.
/// Uses 2 slots normally (1-iMCU AQ lookahead) or 3 slots when 5-point cross
/// spatial AQ smoothing adds 1 block-row of vertical lookahead on 4:4:4.
#[derive(Debug)]
struct PendingBuffers {
    y: [Vec<Block8x8f>; 3],
    cb: [Vec<Block8x8f>; 3],
    cr: [Vec<Block8x8f>; 3],
    ring_len: usize,
    write_idx: usize,
    read_idx: usize,
}

impl PendingBuffers {
    /// Index of the buffer currently being filled.
    #[inline]
    fn current_idx(&self) -> usize {
        self.write_idx
    }

    /// Index of the oldest pending buffer (next to quantize).
    #[inline]
    fn prev_idx(&self) -> usize {
        self.read_idx
    }

    /// Advance write slot to the next ring entry after completing an iMCU.
    #[inline]
    fn swap(&mut self) {
        self.write_idx = (self.write_idx + 1) % self.ring_len;
    }

    /// Clear the oldest pending buffer after quantization and advance read slot.
    fn clear_prev(&mut self) {
        let idx = self.read_idx;
        self.y[idx].clear();
        self.cb[idx].clear();
        self.cr[idx].clear();
        self.read_idx = (self.read_idx + 1) % self.ring_len;
    }

    /// Current Y buffer (being filled).
    #[inline]
    #[allow(dead_code)]
    fn current_y(&self) -> &Vec<Block8x8f> {
        &self.y[self.current_idx()]
    }

    /// Current Y buffer (mutable, being filled).
    #[inline]
    #[allow(dead_code)] // Accessor for double-buffered pending blocks
    fn current_y_mut(&mut self) -> &mut Vec<Block8x8f> {
        let idx = self.current_idx();
        &mut self.y[idx]
    }

    /// Current Cb buffer (mutable, being filled).
    #[inline]
    #[allow(dead_code)] // Accessor for double-buffered pending blocks
    fn current_cb_mut(&mut self) -> &mut Vec<Block8x8f> {
        let idx = self.current_idx();
        &mut self.cb[idx]
    }

    /// Current Cr buffer (mutable, being filled).
    #[inline]
    #[allow(dead_code)] // Accessor for double-buffered pending blocks
    fn current_cr_mut(&mut self) -> &mut Vec<Block8x8f> {
        let idx = self.current_idx();
        &mut self.cr[idx]
    }

    /// Previous Y buffer (awaiting quantization).
    #[inline]
    fn prev_y(&self) -> &Vec<Block8x8f> {
        &self.y[self.prev_idx()]
    }

    /// Previous Cb buffer (awaiting quantization).
    #[inline]
    #[allow(dead_code)] // Accessor for double-buffered pending blocks
    fn prev_cb(&self) -> &Vec<Block8x8f> {
        &self.cb[self.prev_idx()]
    }

    /// Previous Cr buffer (awaiting quantization).
    #[inline]
    #[allow(dead_code)] // Accessor for double-buffered pending blocks
    fn prev_cr(&self) -> &Vec<Block8x8f> {
        &self.cr[self.prev_idx()]
    }
}

/// Quantizes a chroma component's pending DCT blocks to i16.
///
/// Shared logic for both Cb and Cr (and XYB Y/B channels) quantization.
/// Maps chroma block positions to the corresponding Y-block AQ strength.
///
/// Accepts an optional `TrellisContext` for rate-distortion optimized
/// quantization; `None` uses the fast SIMD quantization path.
#[allow(clippy::too_many_arguments)]
#[allow(unused_variables, unused_mut)]
fn quantize_chroma_blocks(
    pending: &[Block8x8f],
    output: &mut Vec<[i16; DCT_BLOCK_SIZE]>,
    mut dc_raw_output: Option<&mut Vec<i32>>,
    all_aq_strengths: &[f32],
    quant_simd: &QuantTableSimd,
    zero_bias_simd: &ZeroBiasSimd,
    quant_values: &[u16; DCT_BLOCK_SIZE],
    trellis_ctx: Option<&TrellisContext>,
    use_trellis: bool,
    is_luma: bool,
    max_dc_val: i32,
    #[cfg(feature = "parallel")] parallel: bool,
    chroma_blocks_h: usize,
    chroma_blocks_v: usize,
    y_blocks_w: usize,
    y_blocks_h: usize,
) {
    let blocks_h = chroma_blocks_h.max(1);
    let blocks_v = chroma_blocks_v.max(1);
    let global_chroma_by = output.len() / blocks_h;

    #[cfg(feature = "parallel")]
    if use_trellis && parallel && pending.len() >= 64 {
        use rayon::prelude::*;

        if let Some(dc_raw) = dc_raw_output.as_deref_mut() {
            dc_raw.reserve(pending.len());
            for dct in pending {
                let row0: [f32; 8] = dct.rows[0];
                dc_raw.push((row0[0] * 64.0).round() as i32);
            }
        }

        let ctx = trellis_ctx.unwrap();
        let out_base = output.len();
        output.resize(out_base + pending.len(), [0i16; DCT_BLOCK_SIZE]);
        let out_slice = &mut output[out_base..];

        const CHUNK: usize = 16;
        out_slice
            .par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let base_i = chunk_idx * CHUNK;
                for (offset, dst) in out_chunk.iter_mut().enumerate() {
                    let i = base_i + offset;
                    let dct = &pending[i];
                    let bx = i % blocks_h;
                    let local_by = i / blocks_h;
                    let y_bx = (bx * y_blocks_w) / blocks_h;
                    let chroma_by = global_chroma_by + local_by;
                    let y_by = (chroma_by * y_blocks_h) / blocks_v;
                    let global_aq_idx = y_by * y_blocks_w + y_bx.min(y_blocks_w.saturating_sub(1));
                    let aq_strength = all_aq_strengths.get(global_aq_idx).copied().unwrap_or(0.08);
                    let dct_arr = dct.to_array();
                    let natural = ctx.quantize_block_with_max_dc(
                        &dct_arr,
                        quant_values,
                        aq_strength,
                        is_luma,
                        max_dc_val,
                    );
                    let mut result = [0i16; DCT_BLOCK_SIZE];
                    for j in 0..DCT_BLOCK_SIZE {
                        result[JPEG_ZIGZAG_ORDER[j] as usize] = natural[j];
                    }
                    *dst = result;
                }
            });
        return;
    }

    for (i, dct) in pending.iter().enumerate() {
        // Store raw DC if DC trellis is enabled (scaled by 64 for trellis compatibility)
        if let Some(dc_raw) = dc_raw_output.as_deref_mut() {
            let row0: [f32; 8] = dct.rows[0];
            let dc_val = (row0[0] * 64.0).round() as i32;
            dc_raw.push(dc_val);
        }

        let bx = i % blocks_h;
        let local_by = i / blocks_h;
        let y_bx = (bx * y_blocks_w) / blocks_h;
        let chroma_by = global_chroma_by + local_by;
        let y_by = (chroma_by * y_blocks_h) / blocks_v;
        let global_aq_idx = y_by * y_blocks_w + y_bx.min(y_blocks_w.saturating_sub(1));
        let aq_strength = if global_aq_idx < all_aq_strengths.len() {
            all_aq_strengths[global_aq_idx]
        } else {
            0.08 // C++ mean fallback
        };
        let zigzag = if use_trellis {
            let dct_arr = dct.to_array();
            let natural = trellis_ctx.unwrap().quantize_block_with_max_dc(
                &dct_arr,
                quant_values,
                aq_strength,
                is_luma,
                max_dc_val,
            );
            let mut result = [0i16; DCT_BLOCK_SIZE];
            for j in 0..DCT_BLOCK_SIZE {
                result[JPEG_ZIGZAG_ORDER[j] as usize] = natural[j];
            }
            result
        } else {
            quant_simd.quantize_with_zero_bias_zigzag(dct, zero_bias_simd, aq_strength)
        };

        output.push(zigzag);
    }
}

/// Strip-based encoder for low-memory JPEG encoding.
///
/// Processes the image in horizontal strips to avoid materializing
/// full f32 planes in memory.
#[derive(Debug)]
pub struct StripProcessor {
    /// Immutable image layout — single source of truth for all geometry.
    pub(super) layout: LayoutParams,
    /// Pixel format of input data
    pub(super) pixel_format: PixelFormat,
    /// Chroma downsampling method (Box, GammaAware, GammaAwareIterative)
    pub(super) chroma_downsampling: DownsamplingMethod,
    /// RGB passthrough mode (issue #185): channels stored verbatim as
    /// components R, G, B with no color transform. Geometry is plain
    /// S444 (`layout.use_xyb == false`), but all three planes live in
    /// the padded-stride strip buffers like XYB, AQ reads the G plane
    /// (component 1, matching C++ jpegli's `y_channel` for `JCS_RGB`),
    /// and deringing is skipped (luma-calibrated preprocessor).
    pub(super) use_rgb: bool,
    /// Rows are interleaved YCbCr, copied instead of converted
    /// (`StreamingEncoderBuilder::ycbcr_input`).
    pub(super) ycbcr_input: bool,

    // === Reusable strip buffers (f32) ===
    //
    // BUFFER LAYOUT INVARIANTS (issue #186 class of bugs — read this
    // before touching any padding/conversion code).
    //
    // The five buffers change MEANING and STRIDE depending on color mode
    // and pipeline stage. "padded" = rows at `layout.padded_width` (or the
    // buffer's own padded chroma width) with right-edge replication;
    // "packed" = rows at `layout.width` (resp. `c_width`), no padding.
    // Vertical padding (`pad_strips_vertically`) MUST use the stride the
    // buffer is in at that moment — getting this wrong was issue #186.
    //
    // State immediately AFTER `color_convert_strip` (and therefore at
    // `pad_strips_vertically` and AQ time):
    //
    // | mode            | y_strip     | cb_strip     | cr_strip     | cb_down       | cr_down          |
    // |-----------------|-------------|--------------|--------------|---------------|------------------|
    // | YCbCr (std)     | Y, padded   | Cb, packed   | Cr, packed   | (later)       | (later)          |
    // | YCbCr gamma-awr | Y, padded   | unused       | unused       | Cb, padded-c  | Cr, padded-c     |
    // | YCbCr fused 420 | Y, padded   | unused       | unused       | Cb, padded-c  | Cr, padded-c     |
    // | XYB             | X, padded   | Y', padded   | scratch      | unused        | B, padded-b (*)  |
    // | RGB passthrough | R, padded   | G, padded    | B, padded    | unused        | unused           |
    // | Grayscale       | Y, padded   | unused       | unused       | unused        | unused           |
    //
    // (*) XYB B: BQuarter = 2x2-downsampled at b-geometry; Full =
    //     full-res (mem::swap from cr_strip). Vertically padded inside
    //     `convert_strip_to_xyb` for partial bottom strips.
    //
    // For the standard YCbCr path, `downsample_chroma_strip` later
    // consumes the packed cb/cr strips (AFTER vertical padding) and
    // produces padded-c `cb_down`/`cr_down` for the DCT stage. The DCT
    // stage reads: y_strip (padded) always; cb_strip/cr_strip (padded)
    // under XYB/RGB; cb_down/cr_down (padded-c / padded-b) otherwise.
    //
    // AQ reads the "luma role" plane: y_strip for YCbCr/gray, cb_strip
    // for XYB (perceptual Y) and RGB (G channel) — always padded stride.
    /// Y channel strip buffer
    pub(super) y_strip: Vec<f32>,
    /// Cb channel strip buffer (full res before downsample)
    pub(super) cb_strip: Vec<f32>,
    /// Cr channel strip buffer (full res before downsample)
    pub(super) cr_strip: Vec<f32>,
    /// Cb downsampled strip buffer
    pub(super) cb_down: Vec<f32>,
    /// Cr downsampled strip buffer
    pub(super) cr_down: Vec<f32>,

    // === Final quantized block storage (i16) ===
    /// Y channel quantized blocks (zigzag order)
    y_blocks: Vec<[i16; DCT_BLOCK_SIZE]>,
    /// Cb channel quantized blocks
    cb_blocks: Vec<[i16; DCT_BLOCK_SIZE]>,
    /// Cr channel quantized blocks
    cr_blocks: Vec<[i16; DCT_BLOCK_SIZE]>,

    // === Raw DC values for DC trellis optimization ===
    /// Y channel raw DC coefficients (scaled by 64 for trellis compatibility).
    /// Only populated when DC trellis is enabled.
    y_dc_raw: Vec<i32>,
    /// Cb channel raw DC coefficients (scaled by 64 for trellis compatibility).
    cb_dc_raw: Vec<i32>,
    /// Cr channel raw DC coefficients (scaled by 64 for trellis compatibility).
    cr_dc_raw: Vec<i32>,

    // === Retained raw i16 DCT blocks (empirical / perceptual two-pass trellis RDO) ===
    /// Retain raw DCT blocks across all strips (at 1x trellis scale `round(coeff * 64.0)`)
    /// for post-strip two-pass RDO.
    retain_raw_dct: bool,
    /// Skip initial quantization inside `quantize_prev_pending_imcu` (when Pass-1
    /// trellis runs over retained raw DCT blocks in `progressive_rdo`).
    skip_initial_quant: bool,
    y_raw_dct: Vec<[i16; 64]>,
    cb_raw_dct: Vec<[i16; 64]>,
    cr_raw_dct: Vec<[i16; 64]>,

    // === Pending iMCU DCT blocks (wide-native, double-buffered) ===
    pending: PendingBuffers,

    // === Quantization context ===
    /// Quantization context (exposed for fused parallel encoder).
    pub(crate) quant: QuantContext,

    // Block dimensions accessible via self.layout.*

    // === Accumulated AQ strengths for batch finalize (debugging) ===
    all_aq_strengths: Vec<f32>,

    // === Streaming AQ state (low memory, rolling buffers) ===
    aq_state: StreamingAQ,

    // === Allocation tracking ===
    /// Tracks all allocations made by this processor
    stats: crate::foundation::alloc::EncodeStats,

    // === Optional preprocessing ===
    /// Enable overshoot deringing (on by default)
    deringing: bool,

    // === Boundary-continuity refinement (issue #91 / PR #102) ===
    /// `Some` enables the post-quantize refinement loop from #91: after each
    /// luma block is quantized via the non-trellis SIMD path, the encoder
    /// compares its reconstructed left (and optionally top) edge against the
    /// committed edges of its neighbors and may retry the quantize with
    /// shrunken AQ strength. `None` (default) means the whole refinement
    /// module stays out of the hot path — the default
    /// `quantize_prev_pending_imcu` loop runs unmodified.
    ///
    /// Feature-gated: only present when the crate is built with
    /// `--features __boundary-rd`. Without the feature, the default fast
    /// path is the only path.
    #[cfg(feature = "__boundary-rd")]
    boundary_rd: Option<BoundaryRdState>,

    // === Trellis quantization ===
    /// Trellis quantization context for rate-distortion optimization.
    /// When Some, uses trellis quantization instead of standard SIMD quantization.
    trellis_ctx: Option<TrellisContext>,

    /// Whether parallel trellis quantization is enabled for this encoder.
    #[cfg(feature = "parallel")]
    parallel: bool,

    // Linear conversion dispatch is selected once, outside strip/pixel loops.
    linear_dispatch: super::linear_lut::LinearDispatch,

    // === Archmage SIMD token (feature-gated) ===
    /// Desktop64 token for zero-dispatch SIMD operations.
    /// Obtained once at construction, reused for all blocks.
    #[cfg(target_arch = "x86_64")]
    simd_token: Option<crate::encode::mage_simd::Desktop64>,

    /// Wasm128Token for zero-dispatch wasm SIMD128 operations.
    /// Obtained once at construction, reused for all blocks.
    #[cfg(target_arch = "wasm32")]
    simd_token: Option<archmage::Wasm128Token>,

    // === Reusable u8 buffers for zenyuv path (avoids per-strip allocation) ===
    /// Temporary Y buffer for zenyuv conversion
    yuv_temp_y: Vec<u8>,
    /// Temporary Cb buffer for zenyuv conversion
    yuv_temp_cb: Vec<u8>,
    /// Temporary Cr buffer for zenyuv conversion
    yuv_temp_cr: Vec<u8>,

    // === Reusable AQ strengths buffer ===
    /// Buffer for AQ strengths from process_y_strip_into (avoids per-strip allocation)
    aq_strengths_buffer: Vec<f32>,

    // === Per-iMCU AQ controller hook (issue #113, PR-A) ===
    /// Optional controller invoked between `StreamingAQ` emitting per-iMCU
    /// strengths and `quantize_prev_pending_imcu` consuming them. `None`
    /// (default) is the byte-identity path — locked-hash tests verify
    /// this. Future layers (Layers 3–4 of #113) install a real controller
    /// to drive a target-zensim closed loop.
    ///
    /// Counts iMCU rows for which `adjust` has been called, so the
    /// controller sees a monotonic 0-based index even when AQ buffers
    /// arrive in irregular shapes (e.g. zero-length flush at EOI).
    aq_controller: Option<Box<dyn crate::encode::aq_controller::AqController>>,
    aq_controller_imcu_idx: usize,

    #[cfg(feature = "__diagnostics")]
    diagnostics: Option<alloc::sync::Arc<spin::Mutex<super::diagnostics::EncodeDiagnostics>>>,
    #[cfg(feature = "__diagnostics")]
    diagnostics_cursor: [usize; 3],
}

impl StripProcessor {
    /// Creates a new strip processor with default settings (for tests only).
    #[cfg(test)]
    pub fn new(
        width: usize,
        height: usize,
        subsampling: Subsampling,
        pixel_format: PixelFormat,
    ) -> Result<Self> {
        let quant = QuantContext::default_for_tests();
        Self::with_color_modes(
            width,
            height,
            subsampling,
            pixel_format,
            DownsamplingMethod::Box,
            0,
            false,
            crate::encode::encoder_types::XybSubsampling::BQuarter,
            false, // use_rgb
            quant,
            true, // aq_enabled
        )
    }

    /// Creates a new strip processor with XYB / QYbr / RGB mode support.
    #[allow(clippy::too_many_arguments)]
    pub fn with_color_modes(
        width: usize,
        height: usize,
        subsampling: Subsampling,
        pixel_format: PixelFormat,
        chroma_downsampling: DownsamplingMethod,
        _restart_interval: u16,
        use_xyb: bool,
        xyb_subsampling: crate::encode::encoder_types::XybSubsampling,
        use_rgb: bool,
        quant: QuantContext,
        aq_enabled: bool,
    ) -> Result<Self> {
        Self::with_color_modes_full(
            width,
            height,
            subsampling,
            pixel_format,
            chroma_downsampling,
            _restart_interval,
            use_xyb,
            xyb_subsampling,
            false,
            crate::encode::encoder_types::QYbrSubsampling::ByQuarter,
            use_rgb,
            quant,
            aq_enabled,
            false,
        )
    }

    /// Like [`with_color_modes`](Self::with_color_modes), with streaming-through support.
    #[allow(clippy::too_many_arguments)]
    pub fn with_color_modes_streaming(
        width: usize,
        height: usize,
        subsampling: Subsampling,
        pixel_format: PixelFormat,
        chroma_downsampling: DownsamplingMethod,
        _restart_interval: u16,
        use_xyb: bool,
        xyb_subsampling: crate::encode::encoder_types::XybSubsampling,
        use_rgb: bool,
        quant: QuantContext,
        aq_enabled: bool,
    ) -> Result<Self> {
        Self::with_color_modes_full(
            width,
            height,
            subsampling,
            pixel_format,
            chroma_downsampling,
            _restart_interval,
            use_xyb,
            xyb_subsampling,
            false,
            crate::encode::encoder_types::QYbrSubsampling::ByQuarter,
            use_rgb,
            quant,
            aq_enabled,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_color_modes_full(
        width: usize,
        height: usize,
        subsampling: Subsampling,
        pixel_format: PixelFormat,
        chroma_downsampling: DownsamplingMethod,
        _restart_interval: u16,
        use_xyb: bool,
        xyb_subsampling: crate::encode::encoder_types::XybSubsampling,
        use_qybr: bool,
        qybr_subsampling: crate::encode::encoder_types::QYbrSubsampling,
        use_rgb: bool,
        quant: QuantContext,
        aq_enabled: bool,
        streaming_through: bool,
    ) -> Result<Self> {
        let layout = LayoutParams::new_full(
            width,
            height,
            subsampling,
            use_xyb,
            xyb_subsampling,
            use_qybr,
            qybr_subsampling,
        );

        let strip_height = layout.strip_height;
        let padded_width = layout.padded_width;
        let padded_c_width = layout.padded_c_width;
        let padded_b_width = layout.padded_b_width;
        let c_strip_height = layout.c_strip_height;
        let b_strip_height = layout.b_strip_height;
        let total_y_blocks = layout.total_y_blocks;
        let total_c_blocks = layout.total_c_blocks;
        let pending_y_capacity = layout.pending_y_capacity;
        let pending_c_capacity = layout.pending_c_capacity;

        let is_color = !pixel_format.is_grayscale();

        // Track all allocations
        let mut stats = EncodeStats::new();

        // Initialize streaming AQ from layout and quant tables
        let y_quant_01 = quant.y_quant.values[1]; // Position [0,1] in zigzag
        let aq_state = StreamingAQ::new(&layout, y_quant_01, aq_enabled)?;

        Ok(Self {
            layout,
            pixel_format,
            chroma_downsampling,
            use_rgb,
            ycbcr_input: false,

            // Strip buffers (sized for PADDED width for edge handling parity)
            y_strip: try_alloc_zeroed_f32_tracked(
                padded_width * strip_height,
                "y_strip",
                &mut stats,
            )?,
            cb_strip: if is_color {
                try_alloc_zeroed_f32_tracked(padded_width * strip_height, "cb_strip", &mut stats)?
            } else {
                Vec::new()
            },
            cr_strip: if is_color {
                try_alloc_zeroed_f32_tracked(padded_width * strip_height, "cr_strip", &mut stats)?
            } else {
                Vec::new()
            },
            cb_down: if is_color {
                try_alloc_zeroed_f32_tracked(
                    padded_c_width * c_strip_height,
                    "cb_down",
                    &mut stats,
                )?
            } else {
                Vec::new()
            },
            cr_down: if is_color {
                // For XYB/QYbr mode, cr_down holds comp 2 (B / By)
                let cr_down_size = if use_xyb || use_qybr {
                    padded_b_width * b_strip_height
                } else {
                    padded_c_width * c_strip_height
                };
                try_alloc_zeroed_f32_tracked(cr_down_size, "cr_down", &mut stats)?
            } else {
                Vec::new()
            },

            // Final i16 block storage (pre-allocated capacity).
            // In streaming-through mode, blocks are drained each strip,
            // so we only need one strip's worth of capacity.
            y_blocks: {
                let cap = if streaming_through {
                    pending_y_capacity
                } else {
                    total_y_blocks
                };
                try_with_capacity_tracked(cap, "y_blocks", &mut stats)?
            },
            cb_blocks: if is_color {
                let cap = if streaming_through {
                    pending_c_capacity
                } else {
                    total_c_blocks
                };
                try_with_capacity_tracked(cap, "cb_blocks", &mut stats)?
            } else {
                Vec::new()
            },
            cr_blocks: if is_color {
                let cap = if streaming_through {
                    pending_c_capacity
                } else {
                    total_c_blocks
                };
                try_with_capacity_tracked(cap, "cr_blocks", &mut stats)?
            } else {
                Vec::new()
            },

            // Raw DC values for DC trellis (only populated when DC trellis enabled)
            // Allocation is deferred - we'll grow these lazily if needed
            y_dc_raw: Vec::new(),
            cb_dc_raw: Vec::new(),
            cr_dc_raw: Vec::new(),
            retain_raw_dct: false,
            skip_initial_quant: false,
            y_raw_dct: Vec::new(),
            cb_raw_dct: Vec::new(),
            cr_raw_dct: Vec::new(),

            // Pending f32 DCT blocks (2-slot ring normally; slot 2 allocated lazily if 5-pt AQ smooth enabled)
            pending: PendingBuffers {
                y: [
                    try_with_capacity_tracked(pending_y_capacity, "pending_y[0]", &mut stats)?,
                    try_with_capacity_tracked(pending_y_capacity, "pending_y[1]", &mut stats)?,
                    Vec::new(),
                ],
                cb: if is_color {
                    [
                        try_with_capacity_tracked(pending_c_capacity, "pending_cb[0]", &mut stats)?,
                        try_with_capacity_tracked(pending_c_capacity, "pending_cb[1]", &mut stats)?,
                        Vec::new(),
                    ]
                } else {
                    [Vec::new(), Vec::new(), Vec::new()]
                },
                cr: if is_color {
                    [
                        try_with_capacity_tracked(pending_c_capacity, "pending_cr[0]", &mut stats)?,
                        try_with_capacity_tracked(pending_c_capacity, "pending_cr[1]", &mut stats)?,
                        Vec::new(),
                    ]
                } else {
                    [Vec::new(), Vec::new(), Vec::new()]
                },
                ring_len: 2,
                write_idx: 0,
                read_idx: 0,
            },

            quant,

            // Accumulated AQ strengths (for output)
            all_aq_strengths: {
                let cap = if streaming_through {
                    pending_y_capacity
                } else {
                    total_y_blocks
                };
                try_with_capacity_tracked(cap, "all_aq_strengths", &mut stats)?
            },

            aq_state,

            // Allocation tracking
            stats,

            // Optional preprocessing (deringing on by default)
            deringing: true,

            // Boundary-RD refinement (disabled by default; see issue #91).
            // `None` is the hot-path identity — zero overhead vs feature-off.
            #[cfg(feature = "__boundary-rd")]
            boundary_rd: None,

            // Trellis quantization (disabled by default)
            trellis_ctx: None,

            #[cfg(feature = "parallel")]
            parallel: false,

            linear_dispatch: super::linear_lut::LinearDispatch::summon(),

            // Archmage SIMD token (obtained once, reused for all blocks)
            #[cfg(target_arch = "x86_64")]
            simd_token: {
                use archmage::SimdToken;
                crate::encode::mage_simd::Desktop64::summon()
            },
            #[cfg(target_arch = "wasm32")]
            simd_token: {
                use archmage::SimdToken;
                archmage::Wasm128Token::summon()
            },

            // Reusable u8 buffers for zenyuv (one strip worth of pixels)
            // Allocated once, reused for each strip to avoid per-strip allocation
            yuv_temp_y: if is_color {
                vec![0u8; padded_width * strip_height]
            } else {
                Vec::new()
            },
            yuv_temp_cb: if is_color {
                vec![0u8; padded_width * strip_height]
            } else {
                Vec::new()
            },
            yuv_temp_cr: if is_color {
                vec![0u8; padded_width * strip_height]
            } else {
                Vec::new()
            },

            // Reusable AQ strengths buffer (one iMCU row worth of blocks)
            // Size: blocks_per_row * v_samp_factor (max 2 for 4:2:0)
            aq_strengths_buffer: vec![0.0f32; pending_y_capacity],

            // No AQ controller installed by default (#113 PR-A scaffold).
            aq_controller: None,
            aq_controller_imcu_idx: 0,
            #[cfg(feature = "__diagnostics")]
            diagnostics: None,
            #[cfg(feature = "__diagnostics")]
            diagnostics_cursor: [0; 3],
        })
    }

    #[cfg(feature = "__diagnostics")]
    pub(crate) fn capture_diagnostics(
        &mut self,
        gray: bool,
    ) -> Result<super::diagnostics::DiagnosticsHandle> {
        use super::diagnostics::{
            BlockDiagnostics, ComponentDiagnostics, DiagnosticsHandle, EncodeDiagnostics,
        };
        use crate::foundation::alloc::{try_alloc_filled, try_with_capacity};
        use alloc::sync::Arc;
        if self.diagnostics.is_some() {
            return Err(crate::error::Error::invalid_state(
                "diagnostics already enabled",
            ));
        }
        let layout = &self.layout;
        let flatten = |rows: &[[f32; 8]; 8]| {
            let mut result = [0.0; 64];
            for (i, row) in rows.iter().enumerate() {
                result[i * 8..(i + 1) * 8].copy_from_slice(row);
            }
            result
        };
        let count = if gray { 1 } else { 3 };
        let mut components = try_with_capacity(count, "diagnostics components")?;
        let mut sampling_factors = try_with_capacity(count, "diagnostics sampling factors")?;
        let dimensions = [
            (layout.y_blocks_w, layout.y_blocks_h),
            (layout.c_blocks_w, layout.c_blocks_h),
            if layout.use_xyb {
                (layout.b_blocks_w, layout.b_blocks_h)
            } else {
                (layout.c_blocks_w, layout.c_blocks_h)
            },
        ];
        let quant = [
            &self.quant.y_quant,
            &self.quant.cb_quant,
            &self.quant.cr_quant,
        ];
        let bias = [
            &self.quant.y_zero_bias_simd,
            &self.quant.cb_zero_bias_simd,
            &self.quant.cr_zero_bias_simd,
        ];
        let h = if layout.use_xyb
            && matches!(
                layout.xyb_subsampling,
                super::encoder_types::XybSubsampling::BQuarter
            ) {
            2
        } else {
            layout.h_samp as u8
        };
        let v = layout.v_samp as u8;
        for i in 0..count {
            let (w, h_blocks) = dimensions[i];
            let block_count = w.checked_mul(h_blocks).ok_or_else(|| {
                crate::error::Error::invalid_state("diagnostics dimensions overflow")
            })?;
            components.push(ComponentDiagnostics {
                component_id: (i + 1) as u8,
                block_grid: (w as u32, h_blocks as u32),
                quant_table_base: quant[i].values,
                zero_bias: flatten(&bias[i].offset_rows),
                zero_bias_mul: flatten(&bias[i].mul_rows),
                blocks: try_alloc_filled(
                    block_count,
                    BlockDiagnostics::default(),
                    "diagnostics blocks",
                )?,
            });
            sampling_factors.push(if gray {
                (1, 1)
            } else if i == 0 || (layout.use_xyb && i == 1) {
                (h, v)
            } else {
                (1, 1)
            });
        }
        if (self.use_rgb || layout.use_xyb) && !gray {
            components[0].component_id = b'R';
            components[1].component_id = b'G';
            components[2].component_id = b'B';
        }
        let data = Arc::new(spin::Mutex::new(EncodeDiagnostics {
            width: layout.width as u32,
            height: layout.height as u32,
            color_path: if gray {
                "Grayscale"
            } else if layout.use_xyb {
                "XYB"
            } else if self.use_rgb {
                "RGB"
            } else {
                "YCbCr"
            },
            sampling_factors,
            components,
        }));
        self.diagnostics = Some(data.clone());
        Ok(DiagnosticsHandle(data))
    }

    #[cfg(feature = "__diagnostics")]
    fn capture_quantized_imcu(&mut self, buffer: usize, starts: [usize; 3], aq_start: usize) {
        let Some(data) = &self.diagnostics else {
            return;
        };
        let mut data = data.lock();
        let pending = [
            &self.pending.y[buffer],
            &self.pending.cb[buffer],
            &self.pending.cr[buffer],
        ];
        let levels = [&self.y_blocks, &self.cb_blocks, &self.cr_blocks];
        let widths = [
            self.layout.y_blocks_w,
            self.layout.c_blocks_w,
            if self.layout.use_xyb {
                self.layout.b_blocks_w
            } else {
                self.layout.c_blocks_w
            },
        ];
        let heights = [
            self.layout.y_blocks_h,
            self.layout.c_blocks_h,
            if self.layout.use_xyb {
                self.layout.b_blocks_h
            } else {
                self.layout.c_blocks_h
            },
        ];
        for (c, component) in data.components.iter_mut().enumerate() {
            for (i, dct) in pending[c].iter().enumerate() {
                let level = levels[c]
                    .get(starts[c] + i)
                    .copied()
                    .unwrap_or([0i16; DCT_BLOCK_SIZE]);
                let strength = if c == 0 {
                    self.all_aq_strengths
                        .get(aq_start + i)
                        .copied()
                        .unwrap_or(0.08)
                } else {
                    // Mirror quantize_chroma_blocks, including its per-strip fallback.
                    let w = widths[c].max(1);
                    let chroma_y = starts[c] / w + i / w;
                    let y_x = (i % w) * self.layout.y_blocks_w / w;
                    let y_y = chroma_y * self.layout.y_blocks_h / heights[c].max(1);
                    let idx = y_y * self.layout.y_blocks_w
                        + y_x.min(self.layout.y_blocks_w.saturating_sub(1));
                    self.all_aq_strengths.get(idx).copied().unwrap_or(0.08)
                };
                if let Some(slot) = component.blocks.get_mut(self.diagnostics_cursor[c] + i) {
                    slot.coef_pre_quant = dct.to_array();
                    slot.coef_levels = level;
                    slot.aq_strength = strength;
                }
            }
            self.diagnostics_cursor[c] += pending[c].len();
        }
    }

    #[cfg(feature = "__diagnostics")]
    fn capture_final_levels(&self) {
        let Some(data) = &self.diagnostics else {
            return;
        };
        let mut data = data.lock();
        let levels = [&self.y_blocks, &self.cb_blocks, &self.cr_blocks];
        for (c, component) in data.components.iter_mut().enumerate() {
            let offset = self.diagnostics_cursor[c].saturating_sub(levels[c].len());
            for (block, level) in component
                .blocks
                .iter_mut()
                .skip(offset)
                .zip(levels[c].iter())
            {
                block.coef_levels = *level;
            }
        }
    }

    /// Returns allocation statistics for this processor.
    #[must_use]
    pub fn encode_stats(&self) -> &EncodeStats {
        &self.stats
    }

    /// Borrow the accumulated Y blocks.
    pub fn y_blocks(&self) -> &[[i16; DCT_BLOCK_SIZE]] {
        &self.y_blocks
    }

    /// Borrow the accumulated Cb blocks.
    pub fn cb_blocks(&self) -> &[[i16; DCT_BLOCK_SIZE]] {
        &self.cb_blocks
    }

    /// Borrow the accumulated Cr blocks.
    pub fn cr_blocks(&self) -> &[[i16; DCT_BLOCK_SIZE]] {
        &self.cr_blocks
    }

    /// Clear accumulated blocks, keeping allocations for reuse.
    pub fn clear_blocks(&mut self) {
        self.y_blocks.clear();
        self.cb_blocks.clear();
        self.cr_blocks.clear();
        self.all_aq_strengths.clear();
        self.y_dc_raw.clear();
        self.cb_dc_raw.clear();
        self.cr_dc_raw.clear();
        self.y_raw_dct.clear();
        self.cb_raw_dct.clear();
        self.cr_raw_dct.clear();
    }

    #[must_use]
    pub fn take_blocks(&mut self) -> StripProcessorOutput {
        StripProcessorOutput {
            y_blocks: core::mem::take(&mut self.y_blocks),
            cb_blocks: core::mem::take(&mut self.cb_blocks),
            cr_blocks: core::mem::take(&mut self.cr_blocks),
            aq_strengths: core::mem::take(&mut self.all_aq_strengths),
            stats: EncodeStats::new(), // Fresh stats for remaining work
            y_dc_raw: core::mem::take(&mut self.y_dc_raw),
            cb_dc_raw: core::mem::take(&mut self.cb_dc_raw),
            cr_dc_raw: core::mem::take(&mut self.cr_dc_raw),
            y_raw_dct: core::mem::take(&mut self.y_raw_dct),
            cb_raw_dct: core::mem::take(&mut self.cb_raw_dct),
            cr_raw_dct: core::mem::take(&mut self.cr_raw_dct),
        }
    }

    /// Clones the internal diagnostics sink, if diagnostics capture is enabled.
    #[cfg(feature = "__diagnostics")]
    pub(crate) fn diagnostics_sink(
        &self,
    ) -> Option<alloc::sync::Arc<spin::Mutex<super::diagnostics::EncodeDiagnostics>>> {
        self.diagnostics.clone()
    }

    /// Returns the archmage SIMD token if available.
    ///
    /// The token is obtained once at construction and can be reused for all blocks
    /// with zero per-call dispatch overhead.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[must_use]
    pub fn simd_token(&self) -> Option<crate::encode::mage_simd::Desktop64> {
        self.simd_token
    }

    /// Enables or disables overshoot deringing (on by default).
    ///
    /// When enabled, hard edges (like text on white) are smoothed by allowing
    /// values to overshoot beyond the maximum. This reduces ringing artifacts
    /// while maintaining visual fidelity (overshoots are clamped on decode).
    ///
    /// This technique was pioneered by @kornel in mozjpeg.
    pub fn set_deringing(&mut self, enable: bool) {
        self.deringing = enable;
    }

    /// Copy interleaved YCbCr rows instead of converting RGB.
    pub(crate) fn set_ycbcr_input(&mut self, enable: bool) {
        self.ycbcr_input = enable;
    }

    /// Configure boundary-continuity refinement (issue #91 / PR #102).
    ///
    /// `None` (the default) skips the refinement pass entirely; the default
    /// encode path is unchanged. `Some(flat)` installs the supplied resolved
    /// knobs and grows the per-row edge caches lazily on first use.
    ///
    /// Only compiled when `--features __boundary-rd` is enabled.
    #[cfg(feature = "__boundary-rd")]
    pub(crate) fn set_boundary_rd(&mut self, flat: Option<BoundaryRdFlat>) {
        self.boundary_rd = flat.map(BoundaryRdState::new);
    }

    /// Install a per-iMCU AQ-strength controller (#113 PR-A scaffold).
    ///
    /// `Some(ctrl)` enables the hook in `process_strip_common`: the
    /// controller's `adjust` is invoked once per iMCU row, immediately
    /// after `StreamingAQ` finalizes that iMCU's strengths and before
    /// quantization consumes them. `None` (the default) leaves the
    /// strength buffer untouched — encode is byte-identical to the
    /// pre-controller path.
    ///
    /// The iMCU index passed to `adjust` is reset whenever a new
    /// controller is installed.
    ///
    /// Currently unused inside the crate — wired up by external callers
    /// in PR-D (target-zensim closed loop). The compiler's dead-code lint
    /// is silenced until then.
    #[allow(dead_code)]
    pub(crate) fn set_aq_controller(
        &mut self,
        ctrl: Option<Box<dyn crate::encode::aq_controller::AqController>>,
    ) {
        self.aq_controller = ctrl;
        self.aq_controller_imcu_idx = 0;
    }

    /// Apply the controller to every quantized iMCU, including the final flush.
    fn adjust_aq(&mut self, strengths: &mut [f32]) {
        if let Some(ctrl) = self.aq_controller.as_mut() {
            ctrl.adjust(strengths, self.aq_controller_imcu_idx);
            self.aq_controller_imcu_idx += 1;
        }
    }

    /// Configure zenjpeg AQ refinements (distance tapering and/or 5-pt cross spatial smooth).
    ///
    /// Must be called before any strips are processed. When 5-pt cross smooth is
    /// activated on 4:4:4 (`v_samp == 1`), expands the pending DCT ring to 3 slots
    /// to accommodate the 1-block-row vertical lookahead.
    pub(crate) fn set_aq_tuning(&mut self, taper_scale: f32, smooth_5pt: bool) -> Result<()> {
        self.aq_state.set_tuning(taper_scale, smooth_5pt)?;
        if self.aq_state.has_smooth_lookahead() && self.pending.ring_len < 3 {
            let is_color = !self.pixel_format.is_grayscale();
            self.pending.y[2] = try_with_capacity_tracked(
                self.layout.pending_y_capacity,
                "pending_y[2]",
                &mut self.stats,
            )?;
            if is_color {
                self.pending.cb[2] = try_with_capacity_tracked(
                    self.layout.pending_c_capacity,
                    "pending_cb[2]",
                    &mut self.stats,
                )?;
                self.pending.cr[2] = try_with_capacity_tracked(
                    self.layout.pending_c_capacity,
                    "pending_cr[2]",
                    &mut self.stats,
                )?;
            }
            self.pending.ring_len = 3;
        }
        Ok(())
    }

    /// Whether 5-pt AQ spatial smoothing adds one extra iMCU strip of lookahead.
    #[cfg(all(test, feature = "zencodec"))]
    #[inline]
    pub(crate) fn has_extra_aq_lookahead(&self) -> bool {
        self.aq_state.has_smooth_lookahead()
    }

    /// Sets trellis quantization configuration.
    ///
    /// When enabled, uses trellis quantization for rate-distortion optimization
    /// instead of standard SIMD quantization. This typically produces 10-15%
    /// smaller files at the same quality.
    pub fn set_trellis(&mut self, config: TrellisConfig) {
        if config.is_enabled() {
            self.trellis_ctx = Some(TrellisContext::new(config));
        } else {
            self.trellis_ctx = None;
        }
    }

    /// Enables or disables parallel trellis quantization across blocks within each strip.
    #[cfg(feature = "parallel")]
    pub(crate) fn set_parallel(&mut self, enable: bool) {
        self.parallel = enable;
    }

    /// Whether raw DCT retention is currently enabled.
    #[inline]
    pub(crate) fn retains_raw_dct(&self) -> bool {
        self.retain_raw_dct
    }

    /// Enable retaining raw f32 DCT blocks across all strips for post-strip two-pass
    /// empirical/perceptual trellis RDO. Pre-allocates with fallible capacity reservation.
    pub(crate) fn set_retain_raw_dct(
        &mut self,
        retain: bool,
        skip_initial_quant: bool,
    ) -> Result<()> {
        self.retain_raw_dct = retain;
        self.skip_initial_quant = retain && skip_initial_quant;
        if retain {
            let is_color = !self.pixel_format.is_grayscale();
            self.y_raw_dct = try_with_capacity_tracked(
                self.layout.total_y_blocks,
                "y_raw_dct",
                &mut self.stats,
            )?;
            if is_color {
                self.cb_raw_dct = try_with_capacity_tracked(
                    self.layout.total_c_blocks,
                    "cb_raw_dct",
                    &mut self.stats,
                )?;
                let cr_cap = if self.layout.has_c2_plane() {
                    self.layout.b_blocks_w * self.layout.b_blocks_h
                } else {
                    self.layout.total_c_blocks
                };
                self.cr_raw_dct = try_with_capacity_tracked(cr_cap, "cr_raw_dct", &mut self.stats)?;
            }
        }
        Ok(())
    }

    /// Returns whether XYB mode is enabled.
    #[must_use]
    pub fn is_xyb(&self) -> bool {
        self.layout.use_xyb
    }

    /// Returns the strip height for iteration.
    pub fn strip_height(&self) -> usize {
        self.layout.strip_height
    }

    /// Returns the subsampling mode.
    pub fn subsampling(&self) -> Subsampling {
        self.layout.subsampling
    }

    /// Returns the strip buffer used as AQ input (luminance channel).
    ///
    /// In YCbCr mode this is `y_strip`. In XYB mode, the Y perceptual channel
    /// is stored in `cb_strip` (component index 1), not `y_strip` (which holds X).
    /// C++ jpegli uses `y_channel = (jpeg_color_space == JCS_RGB) ? 1 : 0`.
    #[allow(dead_code)] // XYB encoding path (not yet integrated into streaming)
    fn aq_input_strip(&self) -> &[f32] {
        if self.layout.use_xyb || self.use_rgb {
            &self.cb_strip
        } else {
            &self.y_strip
        }
    }

    /// Processes one strip of RGB input data.
    ///
    /// Dispatch color conversion for a strip of RGB input.
    ///
    /// Returns `true` if chroma was already downsampled by a fused path
    /// (XYB, gamma-aware, or fused 420).
    fn color_convert_strip(
        &mut self,
        rgb_strip: &[u8],
        strip_y: usize,
        actual_strip_height: usize,
    ) -> Result<bool> {
        if self.layout.use_xyb {
            self.convert_strip_to_xyb(rgb_strip, actual_strip_height)?;
            return Ok(true); // XYB handles B downsampling internally
        }

        if self.layout.use_qybr {
            self.convert_strip_to_qybr(rgb_strip, actual_strip_height)?;
            return Ok(true); // QYbr handles By downsampling internally
        }

        if self.use_rgb {
            // RGB passthrough (issue #185): deinterleave channels verbatim
            // into all three strip buffers at padded stride. No color
            // transform, no downsample stage (always 4:4:4).
            self.convert_strip_to_rgb_passthrough(rgb_strip, actual_strip_height)?;
            return Ok(true);
        }

        if self.ycbcr_input {
            self.copy_interleaved_ycbcr(rgb_strip, actual_strip_height);
            return Ok(false);
        }

        // YCbCr mode: choose optimal path based on subsampling
        let uses_gamma_aware_fused = self.chroma_downsampling.uses_gamma_aware()
            && !self.pixel_format.is_grayscale()
            && self.layout.subsampling != Subsampling::S444;

        if uses_gamma_aware_fused {
            self.convert_strip_gamma_aware(rgb_strip, strip_y, actual_strip_height)?;
            return Ok(true);
        }

        // Try fused 420 path when applicable (significantly faster)
        if self.layout.subsampling == Subsampling::S420
            && !self.pixel_format.is_grayscale()
            && self.convert_strip_to_ycbcr_420(rgb_strip, actual_strip_height)?
        {
            return Ok(true);
        }

        // Standard path: convert to YCbCr 444, then downsample separately
        self.convert_strip_to_ycbcr(rgb_strip, actual_strip_height)?;
        Ok(false)
    }

    /// # Arguments
    /// * `rgb_strip` - RGB pixel data for this strip
    /// * `strip_y` - Starting row index of this strip
    ///
    /// # Returns
    /// Number of blocks added during this strip
    pub fn process_strip(&mut self, rgb_strip: &[u8], strip_y: usize) -> Result<usize> {
        let actual_strip_height = self.layout.strip_height.min(self.layout.height - strip_y);

        // Color convert RGB -> YCbCr or XYB into strip buffers
        let chroma_already_downsampled =
            self.color_convert_strip(rgb_strip, strip_y, actual_strip_height)?;

        // Pad strips vertically if this is a partial bottom strip
        // (needed for vertical downsampling modes at image bottom)
        if actual_strip_height < self.layout.strip_height {
            self.pad_strips_vertically(actual_strip_height, self.layout.strip_height);
            // Fused RGB paths write cb_down/cr_down directly. Replicating the
            // unused full-resolution cb/cr strips does not pad the DCT input.
            if chroma_already_downsampled && !self.layout.has_c2_plane() && !self.use_rgb {
                self.pad_chroma_down_vertically(actual_strip_height)?;
            }
        }

        let need_chroma_downsample =
            !self.pixel_format.is_grayscale() && !chroma_already_downsampled;
        self.process_strip_common(strip_y, actual_strip_height, need_chroma_downsample)
    }

    /// Processes one strip of YCbCr f32 input data.
    ///
    /// This bypasses the RGB->YCbCr conversion, accepting YCbCr data directly.
    /// Values should be in centered range [-128, 127] (will be level-shifted to [0, 255]).
    ///
    /// # Arguments
    /// * `y_row` - Y plane data for this row (width floats)
    /// * `cb_row` - Cb plane data for this row (width floats, full resolution)
    /// * `cr_row` - Cr plane data for this row (width floats, full resolution)
    /// * `strip_y` - Starting row index of this strip
    ///
    /// # Returns
    /// Number of blocks added during this strip
    ///
    /// # Errors
    /// Returns an error if XYB mode is enabled (use RGB input for XYB).
    pub fn process_strip_ycbcr_f32(
        &mut self,
        y_row: &[f32],
        cb_row: &[f32],
        cr_row: &[f32],
        strip_y: usize,
    ) -> Result<usize> {
        // XYB/QYbr mode requires RGB input for conversion
        if self.layout.has_c2_plane() {
            return Err(crate::error::Error::unsupported_feature(
                "YCbCr input not supported for XYB/QYbr mode",
            ));
        }

        // RGB passthrough stores untransformed channels; pre-converted
        // YCbCr input contradicts the mode.
        if self.use_rgb {
            return Err(crate::error::Error::unsupported_feature(
                "YCbCr input not supported for RGB passthrough mode",
            ));
        }

        let actual_strip_height = self.layout.strip_height.min(self.layout.height - strip_y);

        // Copy YCbCr data to strip buffers with level shift
        // Convert from centered [-128, 127] to JPEG range [0, 255]
        self.copy_ycbcr_to_strips(y_row, cb_row, cr_row, actual_strip_height)?;

        // Pad strips vertically if this is a partial bottom strip
        if actual_strip_height < self.layout.strip_height {
            self.pad_strips_vertically(actual_strip_height, self.layout.strip_height);
        }

        let need_chroma_downsample = !self.pixel_format.is_grayscale();
        self.process_strip_common(strip_y, actual_strip_height, need_chroma_downsample)
    }

    /// Processes one strip of pre-downsampled YCbCr f32 input data.
    ///
    /// This accepts chroma data that is already downsampled according to the
    /// subsampling mode. Skips the internal chroma downsampling step.
    ///
    /// # Arguments
    /// * `planes` - This strip's rows, starting at each slice's first sample.
    ///   Each plane has its own stride, in samples; padding is never read.
    ///   Cb/Cr are already downsampled.
    /// * `strip_y` - Starting row index of this strip
    ///
    /// # Value Range
    /// Values should be in centered range [-128, 127].
    ///
    /// # Chroma Dimensions
    /// - 4:4:4: cb/cr at full width
    /// - 4:2:2: cb/cr at width/2
    /// - 4:2:0: cb/cr at width/2 (and height/2, but handled row-by-row)
    pub fn process_strip_ycbcr_f32_subsampled(
        &mut self,
        planes: &YCbCrPlanes<'_>,
        strip_y: usize,
    ) -> Result<usize> {
        // XYB/QYbr mode requires RGB input for conversion
        if self.layout.has_c2_plane() {
            return Err(crate::error::Error::unsupported_feature(
                "YCbCr input not supported for XYB/QYbr mode",
            ));
        }

        // RGB passthrough stores untransformed channels; pre-converted
        // YCbCr input contradicts the mode.
        if self.use_rgb {
            return Err(crate::error::Error::unsupported_feature(
                "YCbCr input not supported for RGB passthrough mode",
            ));
        }

        let actual_strip_height = self.layout.strip_height.min(self.layout.height - strip_y);

        // Copy Y with level shift, copy chroma directly to downsampled buffers
        self.copy_ycbcr_subsampled_to_strips(planes, actual_strip_height)?;

        // Pad strips vertically if this is a partial bottom strip
        if actual_strip_height < self.layout.strip_height {
            self.pad_strips_vertically(actual_strip_height, self.layout.strip_height);
            // Also pad chroma downsampled buffers
            self.pad_chroma_down_vertically(actual_strip_height)?;
        }

        // Chroma already downsampled by caller
        self.process_strip_common(strip_y, actual_strip_height, false)
    }

    /// Admit native code geometry and interpretation before mutating DCT/AQ state.
    #[cfg(any(feature = "zencodec", feature = "parallel"))]
    pub(crate) fn validate_native_planar(
        &self,
        planes: &zenpixels::PlanarView<'_>,
        strip_y: usize,
    ) -> Result<()> {
        use zenpixels::{PlaneRole, SampleType};
        if self.layout.has_c2_plane()
            || self.use_rgb
            || planes.width() as usize != self.layout.width
        {
            return Err(crate::error::Error::unsupported_feature(
                "incompatible native planar encode",
            ));
        }
        if strip_y >= self.layout.height {
            return Err(crate::error::Error::invalid_state(
                "native strip exceeds image",
            ));
        }
        let (ox, oy) = planes.crop_origin();
        let hf = self.subsampling().h_samp_factor_luma();
        let vf = self.subsampling().v_samp_factor_luma();
        let siting = planes
            .chroma_siting()
            .offset_in_luma_pixels_for_divisors(hf, vf);
        let jpeg_siting =
            zenpixels::ChromaSiting::Center.offset_in_luma_pixels_for_divisors(hf, vf);
        // Unknown is the existing native API's implicit JPEG-centered default.
        if planes.orientation() != zenpixels::Orientation::Identity
            || planes.effective_range() != Some(zenpixels::SignalRange::Full)
            || planes.matrix_coefficients() != Some(zenpixels::MatrixCoefficients::BT601)
            || ox % u32::from(hf) != 0
            || oy % u32::from(vf) != 0
            || siting.is_some_and(|s| Some(s) != jpeg_siting)
            || planes
                .planes()
                .iter()
                .any(|p| p.format().sample() != SampleType::U8 || !p.format().packing().is_full())
        {
            return Err(crate::error::Error::unsupported_feature(
                "native JPEG requires full u8 codes on its centered, aligned BT.601 grid",
            ));
        }
        let h = planes.height() as usize;
        let expected = self.layout.strip_height.min(self.layout.height - strip_y);
        if h != expected {
            return Err(crate::error::Error::invalid_state(
                "native input must contain one complete MCU strip",
            ));
        }
        let y = planes
            .plane_by_role(PlaneRole::Y)
            .ok_or_else(|| crate::error::Error::invalid_state("missing Y plane"))?;
        let cb = planes.plane_by_role(PlaneRole::Cb);
        let cr = planes.plane_by_role(PlaneRole::Cr);
        let gray = self.pixel_format.is_grayscale();
        let cw = self.layout.c_width;
        let ch = self.layout.c_strip_height_for(h);
        let hf = self.subsampling().h_samp_factor_luma();
        let vf = self.subsampling().v_samp_factor_luma();
        if planes.planes().len() != if gray { 1 } else { 3 }
            || y.format().subsampling().0.get() != 1
            || y.format().subsampling().1.get() != 1
            || (!gray
                && [cb.as_ref(), cr.as_ref()].into_iter().any(|p| {
                    p.is_none_or(|p| {
                        p.width() as usize != cw
                            || p.height() as usize != ch
                            || p.format().subsampling().0.get() != hf
                            || p.format().subsampling().1.get() != vf
                    })
                }))
        {
            return Err(crate::error::Error::unsupported_feature(
                "native planes must match output sampling and u8 code layout",
            ));
        }
        Ok(())
    }

    /// Copy admitted code planes into existing DCT/AQ working strips.
    #[cfg(any(feature = "zencodec", feature = "parallel"))]
    pub(crate) fn process_native_planar(
        &mut self,
        planes: &zenpixels::PlanarView<'_>,
        strip_y: usize,
    ) -> Result<usize> {
        self.validate_native_planar(planes, strip_y)?;
        use zenpixels::PlaneRole;
        let h = planes.height() as usize;
        let y = planes.plane_by_role(PlaneRole::Y).unwrap();
        let cb = planes.plane_by_role(PlaneRole::Cb);
        let cr = planes.plane_by_role(PlaneRole::Cr);
        let gray = self.pixel_format.is_grayscale();
        let cw = self.layout.c_width;
        let ch = self.layout.c_strip_height_for(h);
        for row in 0..h {
            let src = y.row(row as u32);
            let dst = &mut self.y_strip
                [row * self.layout.padded_width..(row + 1) * self.layout.padded_width];
            for x in 0..self.layout.width {
                dst[x] = src[x] as f32;
            }
            let last = dst[self.layout.width - 1];
            dst[self.layout.width..].fill(last);
        }
        if !gray {
            let (cb, cr) = (cb.unwrap(), cr.unwrap());
            for row in 0..ch {
                let (b, r) = (cb.row(row as u32), cr.row(row as u32));
                for x in 0..cw {
                    self.cb_down[row * cw + x] = b[x] as f32;
                    self.cr_down[row * cw + x] = r[x] as f32;
                }
            }
            self.pad_chroma_down_strip(ch, cw);
        }
        if h < self.layout.strip_height {
            self.pad_strips_vertically(h, self.layout.strip_height);
            if !gray {
                self.pad_chroma_down_vertically(h)?;
            }
        }
        self.process_strip_common(strip_y, h, false)
    }

    /// Shared tail for all process_strip variants: AQ, downsample, quantize, DCT.
    ///
    /// Called after the preamble (color conversion or YCbCr copy) and vertical
    /// padding have been completed. The `need_chroma_downsample` flag encodes
    /// whether the chroma planes still need downsampling:
    /// - `process_strip`: `!grayscale && !fused_path`
    /// - `process_strip_ycbcr_f32`: `!grayscale` (always needs downsample)
    /// - `process_strip_ycbcr_f32_subsampled`: `false` (caller did it)
    fn process_strip_common(
        &mut self,
        strip_y: usize,
        actual_strip_height: usize,
        need_chroma_downsample: bool,
    ) -> Result<usize> {
        // Process AQ and check if previous iMCU strengths are ready.
        // AQ uses the luminance channel: y_strip for YCbCr, cb_strip for XYB
        // (perceptual Y) and RGB passthrough (G, matching C++ jpegli's
        // `y_channel = 1` for JCS_RGB).
        // (see aq_input_strip() for rationale; inlined here to avoid borrow conflict)
        let aq_input = if self.layout.use_xyb || self.use_rgb {
            &self.cb_strip
        } else {
            &self.y_strip
        };
        // Invariant (see buffer-layout table above): the AQ input plane is
        // in PADDED layout for every mode by this point.
        debug_assert!(
            aq_input.len() >= actual_strip_height * self.layout.padded_width,
            "AQ input plane smaller than padded strip: {} < {}x{}",
            aq_input.len(),
            actual_strip_height,
            self.layout.padded_width
        );
        let aq_count = self.aq_state.process_y_strip_into(
            aq_input,
            strip_y,
            actual_strip_height,
            &mut self.aq_strengths_buffer,
        );

        // Use full strip height for downsample/DCT when bottom strip was padded
        let downsample_height = if actual_strip_height < self.layout.strip_height {
            self.layout.strip_height
        } else {
            actual_strip_height
        };

        // Downsample chroma if needed (skipped when fused path or caller handled it)
        if need_chroma_downsample {
            // Downsample only real rows. Padding full-resolution rows first
            // would replace the last chroma average with the last source row
            // when an even-height 420/440 strip ends inside a chroma block.
            self.downsample_chroma_strip(actual_strip_height)?;
            self.pad_chroma_down_vertically(actual_strip_height)?;
        }

        // If we got AQ strengths, quantize the previous pending iMCU.
        // This is the key optimization: quantize to i16 immediately instead of storing f32.
        if let Some(count) = aq_count {
            // Use mem::take to avoid borrow conflict (moves buffer, no allocation)
            let mut temp_buffer = std::mem::take(&mut self.aq_strengths_buffer);

            // Per-iMCU AQ controller hook (#113 PR-A). Default is `None`,
            // which leaves `temp_buffer` untouched — encode is byte-identical
            // to the pre-controller path. Locked-hash regression tests verify
            // this is preserved (see tests/bundled/locked_values.rs).
            self.adjust_aq(&mut temp_buffer[..count]);

            self.quantize_prev_pending_imcu(&temp_buffer[..count]);
            self.aq_strengths_buffer = temp_buffer;
            self.pending.clear_prev();
        }

        // Compute DCT for blocks in this strip into the current pending buffer.
        // Swap of pending buffers happens inside dct_strip_blocks_to_pending on iMCU boundary.
        self.dct_strip_blocks_to_pending(strip_y, downsample_height)
    }

    /// Computes DCT for blocks in the current strip and stores in pending buffer.
    /// This allows quantization to happen incrementally when AQ strengths become available.
    fn dct_strip_blocks_to_pending(
        &mut self,
        strip_y: usize,
        strip_height: usize,
    ) -> Result<usize> {
        // Use original dimensions for block counts (parity with full-plane encoder)
        let blocks_w = self.layout.blocks_w;
        let strip_blocks_h = (strip_height + 7) / 8;
        let start_block_y = strip_y / 8;
        let height = self.layout.height;
        let pending_idx = self.pending.current_idx();

        // Y strip is now in padded layout (padded_width pixels per row)
        let padded_width = self.layout.padded_width;

        // Extract SIMD token once for all blocks in this strip
        #[cfg(target_arch = "x86_64")]
        let simd_token = self.simd_token;
        #[cfg(target_arch = "wasm32")]
        let simd_token = self.simd_token;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "wasm32")))]
        let simd_token = ();

        // y_strip is in padded layout, so use padded_width for sizing
        let y_size = strip_height * padded_width;

        // Calculate actual block rows to process (may be limited by image height)
        let max_block_y = (height + 7) / 8;
        let actual_strip_blocks_h = strip_blocks_h.min(max_block_y.saturating_sub(start_block_y));
        let blocks_added = actual_strip_blocks_h * blocks_w;

        // Compute DCT for the first strip buffer (y_strip) into pending.y.
        //
        // Channel mapping:
        //   YCbCr mode: y_strip holds Y (luma), so deringing applies here
        //               using y_quant.values[0] as the DC quant.
        //   XYB mode:   y_strip holds X (red-green residual), NOT luma.
        //               Mozjpeg-style overshoot-deringing is calibrated for
        //               the luma-tone distribution — it would misbehave on X.
        //               So deringing is skipped on this loop under XYB and
        //               applied to the cb_strip (Y-perceptual-luma) loop
        //               below instead.
        //   RGB mode:   channels are untransformed data with no luma plane,
        //               so deringing is skipped entirely (C++ jpegli has no
        //               deringing preprocessor at all).
        let apply_deringing_here = self.deringing && !self.layout.use_xyb && !self.use_rgb;
        #[cfg(feature = "parallel")]
        {
            let deringing = if apply_deringing_here {
                Some(self.quant.y_quant.values[0])
            } else {
                None
            };
            super::parallel::parallel_dct_y_blocks(
                &self.y_strip[..y_size],
                blocks_w,
                actual_strip_blocks_h,
                padded_width,
                deringing,
                &mut self.pending.y[pending_idx],
            );
        }

        #[cfg(not(feature = "parallel"))]
        {
            // Pre-allocate and write directly to avoid push overhead
            let start_idx = self.pending.y[pending_idx].len();
            self.pending.y[pending_idx].resize(start_idx + blocks_added, Block8x8f::default());
            let output = &mut self.pending.y[pending_idx][start_idx..];

            // Get DC quant value for deringing (if enabled)
            let y_dc_quant = self.quant.y_quant.values[0];

            let mut idx = 0;
            for local_by in 0..actual_strip_blocks_h {
                for bx in 0..blocks_w {
                    // Extract 8x8 block from Y strip and DCT (wide-native path)
                    let mut block = extract_block_from_strip_wide(
                        &self.y_strip[..y_size],
                        bx,
                        local_by,
                        padded_width,
                    );

                    // Apply deringing only in YCbCr mode (see comment above).
                    if apply_deringing_here {
                        super::deringing::preprocess_deringing_block(&mut block, y_dc_quant);
                    }

                    output[idx] = forward_dct_dispatch(simd_token, &block);
                    idx += 1;
                }
            }
        }

        // Compute DCT for Cb/Cr blocks (if color)
        if !self.pixel_format.is_grayscale() {
            if self.layout.has_c2_plane() {
                // XYB / QYbr mode: comp 1 (`cb_strip`) is full-res, comp 2 (`cr_down`) is Full or 2x2 downsampled
                let y_size = strip_height * padded_width;

                let cb_blocks_total = actual_strip_blocks_h * blocks_w;
                let cb_start = self.pending.cb[pending_idx].len();
                self.pending.cb[pending_idx]
                    .resize(cb_start + cb_blocks_total, Block8x8f::default());

                // In XYB mode cb_strip holds the perceptual Y (luma) channel,
                // so deringing applies here. In QYbr mode y_strip is luma (already
                // deringed above) and cb_strip is Rg chroma (no deringing).
                let y_dc_quant_xyb = self.quant.cb_quant.values[0];
                let apply_deringing_xyb_luma = self.deringing && self.layout.use_xyb;
                let mut cb_idx = 0;
                for local_by in 0..strip_blocks_h {
                    let global_by = start_block_y + local_by;
                    if global_by >= (height + 7) / 8 {
                        break;
                    }
                    for bx in 0..blocks_w {
                        let mut cb_block = extract_block_from_strip_wide(
                            &self.cb_strip[..y_size],
                            bx,
                            local_by,
                            padded_width,
                        );
                        if apply_deringing_xyb_luma {
                            super::deringing::preprocess_deringing_block(
                                &mut cb_block,
                                y_dc_quant_xyb,
                            );
                        }
                        self.pending.cb[pending_idx][cb_start + cb_idx] =
                            forward_dct_dispatch(simd_token, &cb_block);
                        cb_idx += 1;
                    }
                }

                // Process B component (2x2 downsampled from cr_down)
                let b_blocks_w = self.layout.b_blocks_w;
                let b_strip_height = self.layout.b_strip_height;
                let b_strip_blocks_h = (b_strip_height + 7) / 8;
                let b_blocks_total = b_blocks_w * b_strip_blocks_h;
                let padded_b_width = self.layout.padded_b_width;
                let b_size = b_strip_height * padded_b_width;

                let cr_start = self.pending.cr[pending_idx].len();
                self.pending.cr[pending_idx]
                    .resize(cr_start + b_blocks_total, Block8x8f::default());

                let mut cr_idx = 0;
                for local_by in 0..b_strip_blocks_h {
                    for bx in 0..b_blocks_w {
                        let cr_block = extract_block_from_strip_wide(
                            &self.cr_down[..b_size],
                            bx,
                            local_by,
                            padded_b_width,
                        );
                        self.pending.cr[pending_idx][cr_start + cr_idx] =
                            forward_dct_dispatch(simd_token, &cr_block);
                        cr_idx += 1;
                    }
                }
            } else if self.use_rgb {
                // RGB passthrough: G and B are full-resolution planes in
                // cb_strip/cr_strip (padded stride, same geometry as the R
                // plane in y_strip). No deringing — the channels are
                // untransformed data with no luma plane.
                let y_size = strip_height * padded_width;
                let plane_blocks_total = actual_strip_blocks_h * blocks_w;

                let cb_start = self.pending.cb[pending_idx].len();
                self.pending.cb[pending_idx]
                    .resize(cb_start + plane_blocks_total, Block8x8f::default());
                let cr_start = self.pending.cr[pending_idx].len();
                self.pending.cr[pending_idx]
                    .resize(cr_start + plane_blocks_total, Block8x8f::default());

                let mut idx = 0;
                for local_by in 0..strip_blocks_h {
                    let global_by = start_block_y + local_by;
                    if global_by >= (height + 7) / 8 {
                        break;
                    }
                    for bx in 0..blocks_w {
                        let g_block = extract_block_from_strip_wide(
                            &self.cb_strip[..y_size],
                            bx,
                            local_by,
                            padded_width,
                        );
                        self.pending.cb[pending_idx][cb_start + idx] =
                            forward_dct_dispatch(simd_token, &g_block);

                        let b_block = extract_block_from_strip_wide(
                            &self.cr_strip[..y_size],
                            bx,
                            local_by,
                            padded_width,
                        );
                        self.pending.cr[pending_idx][cr_start + idx] =
                            forward_dct_dispatch(simd_token, &b_block);
                        idx += 1;
                    }
                }
            } else {
                // YCbCr mode: chroma dimensions from layout (single source of truth)
                let c_blocks_w = self.layout.c_blocks_w;
                let c_strip_height = self.layout.c_strip_height;
                let c_strip_blocks_h = (c_strip_height + 7) / 8;
                let c_blocks_total = c_blocks_w * c_strip_blocks_h;
                let padded_c_width = self.layout.padded_c_width;
                let c_size = c_strip_height * padded_c_width;

                // Pre-allocate chroma buffers
                let cb_start = self.pending.cb[pending_idx].len();
                let cr_start = self.pending.cr[pending_idx].len();
                self.pending.cb[pending_idx]
                    .resize(cb_start + c_blocks_total, Block8x8f::default());
                self.pending.cr[pending_idx]
                    .resize(cr_start + c_blocks_total, Block8x8f::default());

                let mut idx = 0;
                for local_by in 0..c_strip_blocks_h {
                    for bx in 0..c_blocks_w {
                        // Cb block - DCT only (wide-native path)
                        let cb_block = extract_block_from_strip_wide(
                            &self.cb_down[..c_size],
                            bx,
                            local_by,
                            padded_c_width,
                        );
                        self.pending.cb[pending_idx][cb_start + idx] =
                            forward_dct_dispatch(simd_token, &cb_block);

                        // Cr block - DCT only (wide-native path)
                        let cr_block = extract_block_from_strip_wide(
                            &self.cr_down[..c_size],
                            bx,
                            local_by,
                            padded_c_width,
                        );
                        self.pending.cr[pending_idx][cr_start + idx] =
                            forward_dct_dispatch(simd_token, &cr_block);
                        idx += 1;
                    }
                }
            }
        }

        // Swap pending buffer for next iMCU
        self.pending.swap();

        Ok(blocks_added)
    }

    /// Quantizes the previous pending iMCU's f32 DCT blocks to i16 using AQ strengths.
    ///
    /// This is the key memory optimization: quantize incrementally as soon as
    /// AQ strengths become available, rather than storing all f32 blocks.
    ///
    /// When trellis quantization is enabled (via `set_trellis()`), uses
    /// rate-distortion optimization for better compression. Otherwise uses
    /// fast SIMD quantization.
    fn quantize_prev_pending_imcu(&mut self, aq_strengths: &[f32]) {
        let buffer_idx = self.pending.prev_idx();
        #[cfg(feature = "__diagnostics")]
        let starts = [
            self.y_blocks.len(),
            self.cb_blocks.len(),
            self.cr_blocks.len(),
        ];
        #[cfg(feature = "__diagnostics")]
        let aq_start = self.all_aq_strengths.len();

        if self.retain_raw_dct {
            crate::foundation::simd_types::append_raw_dct_i16(
                &self.pending.y[buffer_idx],
                &mut self.y_raw_dct,
            );
            if !self.pending.cb[buffer_idx].is_empty() {
                crate::foundation::simd_types::append_raw_dct_i16(
                    &self.pending.cb[buffer_idx],
                    &mut self.cb_raw_dct,
                );
            }
            if !self.pending.cr[buffer_idx].is_empty() {
                crate::foundation::simd_types::append_raw_dct_i16(
                    &self.pending.cr[buffer_idx],
                    &mut self.cr_raw_dct,
                );
            }
            if self.skip_initial_quant {
                let n_y = self.pending.y[buffer_idx].len();
                self.all_aq_strengths.reserve(n_y);
                for i in 0..n_y {
                    self.all_aq_strengths
                        .push(aq_strengths.get(i).copied().unwrap_or(0.08));
                }
                #[cfg(feature = "__diagnostics")]
                self.capture_quantized_imcu(buffer_idx, starts, aq_start);
                return;
            }
        }

        // Check if we have trellis context for R-D optimization
        let use_trellis = self.trellis_ctx.is_some();

        let store_dc_raw = self
            .trellis_ctx
            .as_ref()
            .is_some_and(|ctx| ctx.is_dc_trellis_enabled());

        // Boundary-RD (#91 / PR #102) only fires for the non-trellis path —
        // the trellis path will get its own D_b augmentation in a later phase.
        // `boundary_rd.is_some()` is the fast-path check: `None` means the
        // whole refinement module stays out of the loop. Entire branch is
        // compiled out when the `__boundary-rd` feature is off.
        #[cfg(feature = "__boundary-rd")]
        let use_boundary_rd = self.boundary_rd.is_some() && !use_trellis;
        #[cfg(not(feature = "__boundary-rd"))]
        let use_boundary_rd = false;

        // XYB stores (X, Y, B) in (y_blocks, cb_blocks, cr_blocks) and uses SOF1
        // where scaled DC values can exceed baseline's 10-bit limit (1023).
        let use_xyb = self.layout.use_xyb;
        let max_dc_val: i32 = if use_xyb { 16383 } else { 1023 };
        let y_is_luma = !use_xyb;
        let cb_is_luma = use_xyb;

        // Slower path: refinement after each luma block. The default path
        // (boundary_rd == None) still hits the fast loop below with zero
        // overhead. Builds without the feature have no refinement branch.
        #[cfg(feature = "__boundary-rd")]
        if use_boundary_rd {
            self.quantize_y_with_boundary_rd(buffer_idx, aq_strengths, store_dc_raw);
        }
        if !use_boundary_rd {
            let pending_y = &self.pending.y[buffer_idx];
            #[cfg(feature = "parallel")]
            let run_parallel_y = use_trellis && self.parallel && pending_y.len() >= 64;
            #[cfg(not(feature = "parallel"))]
            let run_parallel_y = false;

            if run_parallel_y {
                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;

                    if store_dc_raw {
                        self.y_dc_raw.reserve(pending_y.len());
                        for dct in pending_y {
                            let row0: [f32; 8] = dct.rows[0];
                            self.y_dc_raw.push((row0[0] * 64.0).round() as i32);
                        }
                    }
                    self.all_aq_strengths.reserve(pending_y.len());
                    for i in 0..pending_y.len() {
                        self.all_aq_strengths
                            .push(aq_strengths.get(i).copied().unwrap_or(0.08));
                    }

                    let ctx = self.trellis_ctx.as_ref().unwrap();
                    let qvals = &self.quant.y_quant.values;
                    let out_base = self.y_blocks.len();
                    self.y_blocks
                        .resize(out_base + pending_y.len(), [0i16; DCT_BLOCK_SIZE]);
                    let out_slice = &mut self.y_blocks[out_base..];

                    const CHUNK: usize = 16;
                    out_slice.par_chunks_mut(CHUNK).enumerate().for_each(
                        |(chunk_idx, out_chunk)| {
                            let base_i = chunk_idx * CHUNK;
                            for (offset, dst) in out_chunk.iter_mut().enumerate() {
                                let i = base_i + offset;
                                let aq_strength = aq_strengths.get(i).copied().unwrap_or(0.08);
                                let dct_arr = pending_y[i].to_array();
                                let natural = ctx.quantize_block_with_max_dc(
                                    &dct_arr,
                                    qvals,
                                    aq_strength,
                                    y_is_luma,
                                    max_dc_val,
                                );
                                let mut result = [0i16; DCT_BLOCK_SIZE];
                                for j in 0..DCT_BLOCK_SIZE {
                                    result[JPEG_ZIGZAG_ORDER[j] as usize] = natural[j];
                                }
                                *dst = result;
                            }
                        },
                    );
                }
            } else {
                let quant = &self.quant;
                // Default fast path — unchanged from before boundary-RD was added.
                for (i, dct) in pending_y.iter().enumerate() {
                    // Use get() with fallback to avoid branch on common path
                    let aq_strength = aq_strengths.get(i).copied().unwrap_or(0.08);

                    // Store raw DC if DC trellis is enabled (scaled by 64 for trellis compatibility)
                    if store_dc_raw {
                        let row0: [f32; 8] = dct.rows[0];
                        let dc_raw = (row0[0] * 64.0).round() as i32;
                        self.y_dc_raw.push(dc_raw);
                    }
                    let zigzag = if use_trellis {
                        // Trellis path: convert to array, quantize with R-D, apply zigzag
                        let dct_arr = dct.to_array();
                        let natural = self
                            .trellis_ctx
                            .as_ref()
                            .unwrap()
                            .quantize_block_with_max_dc(
                                &dct_arr,
                                &quant.y_quant.values,
                                aq_strength,
                                y_is_luma,
                                max_dc_val,
                            );
                        // Apply zigzag reordering
                        let mut result = [0i16; DCT_BLOCK_SIZE];
                        for j in 0..DCT_BLOCK_SIZE {
                            result[JPEG_ZIGZAG_ORDER[j] as usize] = natural[j];
                        }
                        result
                    } else {
                        // Fast SIMD path: fused quantization + zigzag reorder
                        quant.y_quant_simd.quantize_with_zero_bias_zigzag(
                            dct,
                            &quant.y_zero_bias_simd,
                            aq_strength,
                        )
                    };

                    self.y_blocks.push(zigzag);
                    self.all_aq_strengths.push(aq_strength);
                }
            }
        }

        // Quantize Cb/Cr blocks
        {
            let quant = &self.quant;
            let y_blocks_w = self.layout.y_blocks_w;
            let y_blocks_h = self.layout.y_blocks_h;
            let c_blocks_w = self.layout.c_blocks_w;
            let c_blocks_h = self.layout.c_blocks_h;

            // Cb (or perceptual Y in XYB): uses c_blocks dimensions
            let cb_dc_raw = if store_dc_raw {
                Some(&mut self.cb_dc_raw)
            } else {
                None
            };
            quantize_chroma_blocks(
                &self.pending.cb[buffer_idx],
                &mut self.cb_blocks,
                cb_dc_raw,
                &self.all_aq_strengths,
                &quant.cb_quant_simd,
                &quant.cb_zero_bias_simd,
                &quant.cb_quant.values,
                self.trellis_ctx.as_ref(),
                use_trellis,
                cb_is_luma,
                max_dc_val,
                #[cfg(feature = "parallel")]
                self.parallel,
                c_blocks_w,
                c_blocks_h,
                y_blocks_w,
                y_blocks_h,
            );

            // Cr (or B in XYB / By in QYbr): use b_blocks dimensions when has_c2_plane
            let cr_blocks_h = if self.layout.has_c2_plane() {
                self.layout.b_blocks_w
            } else {
                c_blocks_w
            };
            let cr_blocks_v = if self.layout.has_c2_plane() {
                self.layout.b_blocks_h
            } else {
                c_blocks_h
            };
            let cr_dc_raw = if store_dc_raw {
                Some(&mut self.cr_dc_raw)
            } else {
                None
            };
            quantize_chroma_blocks(
                &self.pending.cr[buffer_idx],
                &mut self.cr_blocks,
                cr_dc_raw,
                &self.all_aq_strengths,
                &quant.cr_quant_simd,
                &quant.cr_zero_bias_simd,
                &quant.cr_quant.values,
                self.trellis_ctx.as_ref(),
                use_trellis,
                false,
                max_dc_val,
                #[cfg(feature = "parallel")]
                self.parallel,
                cr_blocks_h,
                cr_blocks_v,
                y_blocks_w,
                y_blocks_h,
            );
        }
        #[cfg(feature = "__diagnostics")]
        self.capture_quantized_imcu(buffer_idx, starts, aq_start);
    }

    /// Non-trellis Y-plane quantize with boundary-continuity refinement
    /// (issue #91 / PR #102, opt-in via
    /// [`Self::set_boundary_rd`]). This is the slow-path counterpart to
    /// the inline loop in [`Self::quantize_prev_pending_imcu`]; only
    /// invoked when `self.boundary_rd.is_some()` and trellis is NOT in
    /// use.
    ///
    /// Behavior contract: when `config.threshold <= 0.0`, the refinement
    /// never fires and output matches the default path — useful for
    /// debugging and A/B comparison.
    #[cfg(feature = "__boundary-rd")]
    fn quantize_y_with_boundary_rd(
        &mut self,
        buffer_idx: usize,
        aq_strengths: &[f32],
        store_dc_raw: bool,
    ) {
        // Split borrow of `self`: take `&mut boundary_rd` state out, then
        // borrow the rest of `self` freely. The state is put back via drop
        // when the local goes out of scope (it's a `&mut Option<...>`, so
        // we leave it in place and just access through `.as_mut()`).
        let state = self
            .boundary_rd
            .as_mut()
            .expect("quantize_y_with_boundary_rd invoked with boundary_rd == None");
        Self::quantize_y_with_boundary_rd_impl(
            state,
            &self.pending,
            &self.quant,
            self.layout.blocks_w,
            buffer_idx,
            aq_strengths,
            store_dc_raw,
            &mut self.y_blocks,
            &mut self.all_aq_strengths,
            &mut self.y_dc_raw,
        );
    }

    /// Actual refinement body, taking disjoint borrows to keep the borrow
    /// checker happy. All reads of the per-block knobs go through
    /// `state.config`; all buffer accesses go through `state.*_edges`.
    #[cfg(feature = "__boundary-rd")]
    #[allow(clippy::too_many_arguments)]
    fn quantize_y_with_boundary_rd_impl(
        state: &mut BoundaryRdState,
        pending: &PendingBuffers,
        quant: &QuantContext,
        blocks_w: usize,
        buffer_idx: usize,
        aq_strengths: &[f32],
        store_dc_raw: bool,
        y_blocks: &mut Vec<[i16; DCT_BLOCK_SIZE]>,
        all_aq_strengths: &mut Vec<f32>,
        y_dc_raw: &mut Vec<i32>,
    ) {
        use super::boundary_rd as br;

        let alpha = state.config.alpha;
        let threshold = state.config.threshold;
        let shrink_factor: f32 = state.config.shrink;
        let max_retries: u8 = state.config.max_retries;
        // Phase 4: above-neighbor term (opt-in on top of left-only).
        let use_above = state.config.above;
        // Adaptive α scaling knobs. Both disabled (0.0, 1.0) by default,
        // which collapses the fast path back to the constant-α
        // boundary_distortion_raw used in the original BD-RD loop.
        let drift_gain: f32 = state.config.drift_gain;
        let retry_beta: f32 = state.config.retry_beta;
        let adaptive_on: bool = drift_gain > 0.0 || (retry_beta - 1.0).abs() > f32::EPSILON;

        // Summon SIMD tokens ONCE for this entire iMCU refinement pass.
        // The kernel functions take this by copy and skip their own
        // `incant!` atomic loads on subsequent calls.
        let tokens = br::BoundaryRdTokens::summon();

        // Natural-order quant values. `QuantTable.values` is natural-row-major
        // despite its outdated docstring — verified by inspecting the DQT
        // serializer which reads `values[JPEG_NATURAL_ORDER[i]]`.
        let quant_natural = &quant.y_quant.values;

        // Lazily grow per-row edge caches to `blocks_w`. Flat `Vec<[f32; 8]>` —
        // validity is tracked by `state.row_emitted` within the current row
        // (a counter of blocks committed; anything below that index is valid)
        // and by `state.above_row_written` for the above-neighbor buffers.
        if state.left_rec_edges.len() < blocks_w {
            state.left_rec_edges.resize(blocks_w, [0.0f32; 8]);
            state.left_orig_edges.resize(blocks_w, [0.0f32; 8]);
        }
        // Phase 4 above-neighbor buffers: allocated only when `above` is on,
        // and persist across iMCUs (they're how the first row of iMCU N sees
        // the last row of iMCU N-1).
        if use_above && state.above_rec_edges.len() < blocks_w {
            state.above_rec_edges.resize(blocks_w, [0.0f32; 8]);
            state.above_orig_edges.resize(blocks_w, [0.0f32; 8]);
        }

        let pending_len = pending.y[buffer_idx].len();
        // For the global `by` in trace entries, compute the number of
        // full block rows already committed to `y_blocks` before this
        // iMCU. Zero-cost when `__bdrd-trace` is off.
        #[cfg(feature = "__bdrd-trace")]
        let trace_by_base: usize = y_blocks.len() / blocks_w.max(1);
        for i in 0..pending_len {
            // Copy the DCT (small: 256 bytes) so we can borrow self mutably
            // below to push into y_blocks / y_dc_raw without aliasing.
            let dct = pending.y[buffer_idx][i];
            let aq_strength = aq_strengths.get(i).copied().unwrap_or(0.08);

            if store_dc_raw {
                let dc_raw = (dct.rows[0][0] * 64.0).round() as i32;
                y_dc_raw.push(dc_raw);
            }

            let bx = i % blocks_w;
            if bx == 0 {
                // Start of a new row — no left neighbor. Reset `row_emitted`
                // to 0; entries in `left_*_edges` below the new `row_emitted`
                // will be overwritten as we progress through the row.
                //
                // When `bx == 0` transitions from the last block of the
                // previous row (row_emitted == blocks_w) to the first block
                // of a new row, mark the above-neighbor buffers as fully
                // written (valid for every column). Works across iMCUs
                // because the state persists.
                if use_above && state.row_emitted == blocks_w {
                    state.above_row_written = true;
                }
                state.row_emitted = 0;
            }

            // Compute reference block (IDCT of unquantized f32 DCT).
            // Its LEFT-edge column (`orig_left`) is consumed here; its
            // RIGHT-edge column is written into `left_orig_edges[bx]` at
            // the end of the iteration so the NEXT block in the row
            // (`bx+1`) can read it WITHOUT re-IDCTing the previous block.
            let ref_block = br::idct_reference_block_fast(tokens, &dct);
            let orig_left = br::left_edge_col(&ref_block);
            // Phase 4: current-block's top-edge ROW (r=0), from the unquantized
            // reference block. Analogous to orig_left, just transposed.
            let orig_top: [f32; 8] = if use_above {
                br::top_edge_row(&ref_block)
            } else {
                [0.0f32; 8]
            };

            // Left neighbor's right-edge columns (committed + original).
            // Both were computed when block `bx-1` was processed; we read
            // them directly here. `has_left_neighbor = bx > 0` — which
            // is equivalent to `state.row_emitted > 0` after the row-start
            // reset above, but we key on `bx` for clarity.
            let has_left_neighbor = bx > 0;
            let rec_left_right: &[f32; 8] = if has_left_neighbor {
                &state.left_rec_edges[bx - 1]
            } else {
                &[0.0f32; 8]
            };
            let orig_left_right: &[f32; 8] = if has_left_neighbor {
                &state.left_orig_edges[bx - 1]
            } else {
                &[0.0f32; 8]
            };

            // Above neighbor's bottom-edge ROW (committed, reconstructed)
            // and the same block's original bottom-edge row. Available
            // only after the first full row of blocks has been emitted.
            let has_above_neighbor = use_above && state.above_row_written;
            let rec_top_above: &[f32; 8] = if has_above_neighbor {
                &state.above_rec_edges[bx]
            } else {
                &[0.0f32; 8]
            };
            let orig_top_above: &[f32; 8] = if has_above_neighbor {
                &state.above_orig_edges[bx]
            } else {
                &[0.0f32; 8]
            };

            // --- Candidate 1: default AQ strength (no zero-bias shrink) ---
            let zigzag_default = quant.y_quant_simd.quantize_with_zero_bias_zigzag(
                &dct,
                &quant.y_zero_bias_simd,
                aq_strength,
            );
            let rec_default = br::idct_quantized_block_fast(tokens, &zigzag_default, quant_natural);
            let rec_left_default = br::left_edge_col(&rec_default);
            let db_default_left = if has_left_neighbor {
                br::boundary_distortion_raw(
                    &rec_left_default,
                    rec_left_right,
                    &orig_left,
                    orig_left_right,
                    alpha,
                )
            } else {
                0.0
            };
            let db_default_above = if has_above_neighbor {
                let rec_top_default = br::top_edge_row(&rec_default);
                br::boundary_distortion_raw(
                    &rec_top_default,
                    rec_top_above,
                    &orig_top,
                    orig_top_above,
                    alpha,
                )
            } else {
                0.0
            };
            let db_default = db_default_left + db_default_above;

            let ac_energy = br::ac_dct_energy(&dct);
            let trigger = threshold > 0.0 && db_default > threshold * ac_energy;

            let mut best_zigzag = zigzag_default;
            let mut best_rec = rec_default;
            let mut best_db = db_default;
            // Track retries actually executed and the AQ strength that
            // produced the committed candidate, for the trace sink.
            #[cfg(feature = "__bdrd-trace")]
            let mut retries_run: u8 = 0;
            #[cfg(feature = "__bdrd-trace")]
            let mut best_aq: f32 = aq_strength;

            if trigger {
                let mut aq = aq_strength;
                // retry_beta_pow grows by retry_beta each iteration;
                // stays at 1.0 when adaptive_on is false, so the
                // adaptive formula collapses to the constant-α path.
                let mut retry_beta_pow: f32 = 1.0;
                for _ in 0..max_retries {
                    aq *= shrink_factor;
                    retry_beta_pow *= retry_beta;
                    #[cfg(feature = "__bdrd-trace")]
                    {
                        retries_run = retries_run.saturating_add(1);
                    }
                    let z = quant.y_quant_simd.quantize_with_zero_bias_zigzag(
                        &dct,
                        &quant.y_zero_bias_simd,
                        aq,
                    );
                    // Candidate-local α: when adaptive_on, scale α by
                    // (1 + drift_gain × delta_l1 / 64) × retry_beta^k.
                    // Both gates are zero-effect at default values.
                    let alpha_eff: f32 = if adaptive_on {
                        let mut delta_l1: u32 = 0;
                        for k in 0..z.len() {
                            let d = (z[k] as i32) - (zigzag_default[k] as i32);
                            delta_l1 = delta_l1.saturating_add(d.unsigned_abs());
                        }
                        let drift_mul = 1.0 + drift_gain * (delta_l1 as f32) * (1.0 / 64.0);
                        alpha * drift_mul * retry_beta_pow
                    } else {
                        alpha
                    };
                    let rec = br::idct_quantized_block_fast(tokens, &z, quant_natural);
                    let rec_left = br::left_edge_col(&rec);
                    let db_left = if has_left_neighbor {
                        br::boundary_distortion_raw(
                            &rec_left,
                            rec_left_right,
                            &orig_left,
                            orig_left_right,
                            alpha_eff,
                        )
                    } else {
                        0.0
                    };
                    let db_above = if has_above_neighbor {
                        let rec_top = br::top_edge_row(&rec);
                        br::boundary_distortion_raw(
                            &rec_top,
                            rec_top_above,
                            &orig_top,
                            orig_top_above,
                            alpha_eff,
                        )
                    } else {
                        0.0
                    };
                    let db = db_left + db_above;
                    if db < best_db {
                        best_db = db;
                        best_zigzag = z;
                        best_rec = rec;
                        #[cfg(feature = "__bdrd-trace")]
                        {
                            best_aq = aq;
                        }
                    }
                }
            }

            // Emit a per-block trace entry when the thread-local sink
            // is active. Compiled out entirely without `__bdrd-trace`.
            #[cfg(feature = "__bdrd-trace")]
            {
                use crate::encode::bdrd_trace::{BdrdBlockEntry, push_block};
                let mut delta_l1: u32 = 0;
                for k in 0..best_zigzag.len() {
                    let d = (best_zigzag[k] as i32) - (zigzag_default[k] as i32);
                    delta_l1 = delta_l1.saturating_add(d.unsigned_abs());
                }
                let by_local = i / blocks_w.max(1);
                let by_global = (trace_by_base + by_local).min(u16::MAX as usize) as u16;
                push_block(BdrdBlockEntry {
                    bx: bx as u16,
                    by: by_global,
                    triggered: trigger,
                    retries_run,
                    db_default,
                    db_final: best_db,
                    ac_energy,
                    aq_final: best_aq,
                    coeff_delta_l1: delta_l1,
                });
            }

            // Cache THIS block's committed right-edge column (for next block's
            // rec lookup) and original right-edge column (for next block's
            // orig lookup — avoids IDCTing `pending.y[buffer_idx][i]` again
            // when that block is processed as `bx-1`).
            state.left_rec_edges[bx] = br::right_edge_col(&best_rec);
            state.left_orig_edges[bx] = br::right_edge_col(&ref_block);
            // Phase 4: cache THIS block's committed bottom-edge row for the
            // block directly below, and the corresponding orig row from the
            // unquantized reference. Writes persist across iMCUs — when the
            // next iMCU's first block row starts, `bx = i % blocks_w` maps
            // to the column of the block above.
            if use_above {
                state.above_rec_edges[bx] = br::bottom_edge_row(&best_rec);
                state.above_orig_edges[bx] = br::bottom_edge_row(&ref_block);
            }

            state.row_emitted = bx + 1;
            y_blocks.push(best_zigzag);
            all_aq_strengths.push(aq_strength);
        }
    }

    /// Finalizes encoding after all strips have been processed.
    ///
    /// With incremental quantization, most blocks are already quantized.
    /// This method only handles the last pending iMCU.
    pub fn finalize(mut self) -> Result<StripProcessorOutput> {
        // Flush AQ to get any remaining pending iMCUs' strengths
        // (1 iMCU normally, up to 2 when 5-pt cross spatial AQ smoothing is active).
        while let Some(count) = self.aq_state.flush_into(&mut self.aq_strengths_buffer) {
            if !self.pending.prev_y().is_empty() {
                let mut temp_buffer = std::mem::take(&mut self.aq_strengths_buffer);
                self.adjust_aq(&mut temp_buffer[..count]);
                self.quantize_prev_pending_imcu(&temp_buffer[..count]);
                self.aq_strengths_buffer = temp_buffer;
                self.pending.clear_prev();
            }
        }

        // Also quantize any blocks still remaining in the pending ring
        // (for edge cases where blocks were pushed without completing an AQ boundary).
        while !self.pending.prev_y().is_empty() {
            let mut default_aq =
                try_alloc_filled(self.pending.prev_y().len(), 0.08f32, "default_aq_strengths")?;
            self.adjust_aq(&mut default_aq);
            self.quantize_prev_pending_imcu(&default_aq);
            self.pending.clear_prev();
        }

        // Apply DC trellis optimization if enabled
        if !self.y_dc_raw.is_empty() {
            self.apply_dc_trellis()?;
        }

        #[cfg(feature = "__diagnostics")]
        self.capture_final_levels();

        Ok(StripProcessorOutput {
            y_blocks: self.y_blocks,
            cb_blocks: self.cb_blocks,
            cr_blocks: self.cr_blocks,
            aq_strengths: self.all_aq_strengths,
            stats: self.stats,
            y_dc_raw: self.y_dc_raw,
            cb_dc_raw: self.cb_dc_raw,
            cr_dc_raw: self.cr_dc_raw,
            y_raw_dct: self.y_raw_dct,
            cb_raw_dct: self.cb_raw_dct,
            cr_raw_dct: self.cr_raw_dct,
        })
    }

    /// Apply DC trellis optimization to all quantized blocks.
    ///
    /// DC trellis uses dynamic programming to find optimal DC coefficients
    /// that minimize rate (differential encoding cost) + distortion.
    /// Must be called after all blocks are quantized and DC raw values stored.
    ///
    /// Processes each row of blocks independently, propagating `last_dc` from
    /// one row to the next (matching C mozjpeg behavior). When `delta_dc_weight > 0`,
    /// also considers vertical DC gradients from the row above.
    fn apply_dc_trellis(&mut self) -> Result<()> {
        let Some(ref trellis_ctx) = self.trellis_ctx else {
            return Ok(());
        };
        if !trellis_ctx.is_dc_trellis_enabled() {
            return Ok(());
        }

        let config = trellis_ctx.trellis_config();
        let lambda1 = config.lambda_log_scale1();
        let lambda2 = config.lambda_log_scale2();
        let delta_dc_weight = config.get_delta_dc_weight();
        let use_xyb = self.layout.use_xyb;
        let max_dc_val: i32 = if use_xyb { 16383 } else { 1023 };

        // Component 0 (Y in YCbCr, X in XYB) DC trellis (row-by-row)
        if !self.y_dc_raw.is_empty() && !self.y_blocks.is_empty() {
            let blocks_w = self.layout.y_blocks_w;
            let dc_quantval = self.quant.y_quant.values[0];
            let dc_table = if use_xyb {
                trellis_ctx.chroma_dc_rate_table()
            } else {
                trellis_ctx.luma_dc_rate_table()
            };
            dc_trellis_channel_row_by_row(
                &self.y_dc_raw,
                &mut self.y_blocks,
                blocks_w,
                dc_quantval,
                dc_table,
                lambda1,
                lambda2,
                delta_dc_weight,
                max_dc_val,
            )?;
        }

        // Component 1 (Cb in YCbCr, perceptual Y in XYB) DC trellis (row-by-row)
        if !self.cb_dc_raw.is_empty() && !self.cb_blocks.is_empty() {
            let blocks_w = self.layout.c_blocks_w;
            let dc_quantval = self.quant.cb_quant.values[0];
            let dc_table = if use_xyb {
                trellis_ctx.luma_dc_rate_table()
            } else {
                trellis_ctx.chroma_dc_rate_table()
            };
            dc_trellis_channel_row_by_row(
                &self.cb_dc_raw,
                &mut self.cb_blocks,
                blocks_w,
                dc_quantval,
                dc_table,
                lambda1,
                lambda2,
                delta_dc_weight,
                max_dc_val,
            )?;
        }

        // Component 2 (Cr in YCbCr, B in XYB, By in QYbr) DC trellis (row-by-row)
        if !self.cr_dc_raw.is_empty() && !self.cr_blocks.is_empty() {
            let blocks_w = if self.layout.has_c2_plane() {
                self.layout.b_blocks_w
            } else {
                self.layout.c_blocks_w
            };
            let dc_quantval = self.quant.cr_quant.values[0];
            let dc_table = trellis_ctx.chroma_dc_rate_table();
            dc_trellis_channel_row_by_row(
                &self.cr_dc_raw,
                &mut self.cr_blocks,
                blocks_w,
                dc_quantval,
                dc_table,
                lambda1,
                lambda2,
                delta_dc_weight,
                max_dc_val,
            )?;
        }

        Ok(())
    }
}

/// Apply DC trellis optimization to one channel, processing row-by-row in place.
///
/// C mozjpeg processes DC trellis one row at a time, propagating `last_dc`
/// from the end of each row to the start of the next. This matches that
/// behavior and also supports `delta_dc_weight` for vertical DC gradients.
///
/// Updates `blocks[i][0]` directly without copying or zigzag-reordering AC
/// coefficients (DC is index 0 in both zigzag and natural order).
#[allow(clippy::too_many_arguments)]
fn dc_trellis_channel_row_by_row(
    dc_raw: &[i32],
    blocks: &mut [[i16; DCT_BLOCK_SIZE]],
    blocks_w: usize,
    dc_quantval: u16,
    dc_table: &crate::encode::trellis::RateTable,
    lambda1: f32,
    lambda2: f32,
    delta_dc_weight: f32,
    max_dc_val: i32,
) -> Result<()> {
    if dc_raw.is_empty() || blocks.is_empty() || blocks_w == 0 {
        return Ok(());
    }

    let num_blocks = blocks.len().min(dc_raw.len());
    let blocks_h = (num_blocks + blocks_w - 1) / blocks_w;

    // Reusable per-row buffers (O(blocks_w), never O(total_blocks)).
    let mut above_raw_dc: Vec<i32> = if delta_dc_weight > 0.0 {
        try_alloc_filled(blocks_w, 0i32, "dc trellis above_raw")?
    } else {
        Vec::new()
    };
    let mut above_quant_dc: Vec<i16> = if delta_dc_weight > 0.0 {
        try_alloc_filled(blocks_w, 0i16, "dc trellis above_quant")?
    } else {
        Vec::new()
    };
    let mut scratch = crate::encode::trellis::dc::DcTrellisScratch::new();

    let mut last_dc: i16 = 0;

    for row in 0..blocks_h {
        let row_start = row * blocks_w;
        let row_end = (row_start + blocks_w).min(num_blocks);
        let row_len = row_end - row_start;

        let above_data = if delta_dc_weight > 0.0 && row > 0 {
            Some((&above_raw_dc[..row_len], &above_quant_dc[..row_len]))
        } else {
            None
        };

        last_dc = crate::encode::trellis::dc::dc_trellis_optimize_row_direct(
            &dc_raw[row_start..row_end],
            &mut blocks[row_start..row_end],
            dc_quantval,
            dc_table,
            last_dc,
            lambda1,
            lambda2,
            delta_dc_weight,
            above_data,
            max_dc_val,
            &mut scratch,
        )?;

        if delta_dc_weight > 0.0 {
            above_raw_dc[..row_len].copy_from_slice(&dc_raw[row_start..row_end]);
            for col in 0..row_len {
                above_quant_dc[col] = blocks[row_start + col][0];
            }
        }
    }

    Ok(())
}

/// Output from strip processing.
#[derive(Debug)]
pub struct StripProcessorOutput {
    /// Y channel quantized blocks
    pub y_blocks: Vec<[i16; DCT_BLOCK_SIZE]>,
    /// Cb channel quantized blocks
    pub cb_blocks: Vec<[i16; DCT_BLOCK_SIZE]>,
    /// Cr channel quantized blocks
    pub cr_blocks: Vec<[i16; DCT_BLOCK_SIZE]>,
    /// Per-block AQ strengths (for optional re-quantization)
    pub aq_strengths: Vec<f32>,
    /// Allocation statistics from the encoding process
    pub stats: EncodeStats,
    /// Y channel raw DC coefficients (scaled, for DC trellis post-processing).
    /// Empty if DC trellis was not enabled.
    pub y_dc_raw: Vec<i32>,
    /// Cb channel raw DC coefficients.
    pub cb_dc_raw: Vec<i32>,
    /// Cr channel raw DC coefficients.
    pub cr_dc_raw: Vec<i32>,
    /// Retained raw DCT blocks (at 1x trellis scale `round(coeff * 64.0)`); non-empty
    /// only for post-strip trellis RDO.
    pub(crate) y_raw_dct: Vec<[i16; 64]>,
    pub(crate) cb_raw_dct: Vec<[i16; 64]>,
    pub(crate) cr_raw_dct: Vec<[i16; 64]>,
}

impl StripProcessorOutput {
    /// Immediately release retained raw f32 DCT buffers (called right after
    /// post-strip trellis RDO finishes, before progressive tokenization allocates).
    pub(crate) fn drop_raw_dct(&mut self) {
        self.y_raw_dct = Vec::new();
        self.cb_raw_dct = Vec::new();
        self.cr_raw_dct = Vec::new();
    }

    /// Update captured diagnostics with final quantized levels after post-strip RDO.
    #[cfg(feature = "__diagnostics")]
    pub(crate) fn update_diagnostics_levels(
        &self,
        sink: Option<&alloc::sync::Arc<spin::Mutex<super::diagnostics::EncodeDiagnostics>>>,
    ) {
        let Some(data) = sink else {
            return;
        };
        let mut data = data.lock();
        let levels = [&self.y_blocks, &self.cb_blocks, &self.cr_blocks];
        for (c, component) in data.components.iter_mut().enumerate() {
            for (block, level) in component.blocks.iter_mut().zip(levels[c].iter()) {
                block.coef_levels = *level;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strip_processor_creation() {
        let processor = StripProcessor::new(1920, 1080, Subsampling::S420, PixelFormat::Rgb);
        assert!(processor.is_ok());
        let processor = processor.unwrap();
        assert_eq!(processor.strip_height(), 16); // 4:2:0 uses 16-row strips
    }

    #[test]
    fn test_strip_processor_444_strip_height() {
        let processor = StripProcessor::new(1920, 1080, Subsampling::S444, PixelFormat::Rgb);
        assert!(processor.is_ok());
        let processor = processor.unwrap();
        assert_eq!(processor.strip_height(), 8); // 4:4:4 uses 8-row strips
    }

    // StreamingAQ tests are in quant/aq/streaming.rs

    /// Test that strip encoder produces valid output for partial MCU heights.
    /// This test checks heights 56-72 which cross the 64-pixel boundary (4 MCU rows).
    /// Validates that decoded output is close to original (PSNR-based check).
    #[test]
    fn test_strip_partial_mcu_heights() {
        use crate::encode::{EncoderConfig, PixelLayout};
        use enough::Unstoppable;

        let width = 64usize;
        let mut results = Vec::new();

        for height in 56..=72 {
            let mut rgb = vec![0u8; width * height * 3];
            // Use a structured pattern with sharp edges to exercise edge handling
            // This pattern has:
            // - Vertical color bands at 8-pixel block boundaries
            // - Horizontal bands at varying positions
            // - Sharp transitions that expose edge padding bugs
            // Unlike smooth gradients, this exercises edge/boundary handling
            for y in 0..height {
                for x in 0..width {
                    let idx = (y * width + x) * 3;
                    // Create color blocks with sharp edges at 8-pixel boundaries
                    let block_x = x / 8;
                    let block_y = y / 8;

                    // Distinct colors for each block - creates sharp edges
                    // Colors chosen to be compressible but distinct
                    let colors: [(u8, u8, u8); 8] = [
                        (200, 100, 80),  // coral
                        (80, 180, 100),  // green
                        (100, 80, 180),  // purple
                        (180, 180, 80),  // yellow
                        (80, 150, 180),  // cyan
                        (180, 80, 150),  // magenta
                        (140, 140, 140), // gray
                        (220, 180, 140), // tan
                    ];

                    // Select color based on block position (varies both x and y)
                    let color_idx = (block_x + block_y * 3) % 8;
                    let (r, g, b) = colors[color_idx];

                    // Add smooth gradient within each block to avoid banding
                    // but keep sharp edges at boundaries
                    let intra_x = (x % 8) as i16;
                    let intra_y = (y % 8) as i16;
                    let grad = ((intra_x + intra_y) / 2) as u8; // 0-7 range

                    rgb[idx] = r.saturating_add(grad);
                    rgb[idx + 1] = g.saturating_sub(grad / 2);
                    rgb[idx + 2] = b.saturating_add(grad / 2);
                }
            }

            // Encode with strip encoder (baseline for test stability)
            let config = EncoderConfig::ycbcr(85.0, crate::encode::ChromaSubsampling::Quarter)
                .progressive(false)
                .huffman(true);
            let mut enc = config
                .encode_from_bytes(width as u32, height as u32, PixelLayout::Rgb8Srgb)
                .expect("encoder creation failed");
            enc.push_packed(&rgb, Unstoppable).expect("push failed");
            let jpeg_strip = enc.finish().expect("strip encode failed");

            // Decode and verify
            let decoded_strip = crate::decode::Decoder::new()
                .decode(&jpeg_strip, enough::Unstoppable)
                .expect("strip decode failed");

            // Check dimensions match
            assert_eq!(
                decoded_strip.width, width as u32,
                "strip width mismatch at height {}",
                height
            );
            assert_eq!(
                decoded_strip.height, height as u32,
                "strip height mismatch at height {}",
                height
            );

            // Check decoded data size matches
            let expected_size = width * height * 3;
            let decoded_pixels = decoded_strip.pixels_u8().unwrap();
            assert_eq!(
                decoded_pixels.len(),
                expected_size,
                "strip data size mismatch at height {}: got {} expected {}",
                height,
                decoded_pixels.len(),
                expected_size
            );

            // Compute mean squared error between original and decoded
            // Note: per-pixel checks removed because sharp synthetic edges create
            // larger compression artifacts than natural images. PSNR is the real
            // quality measure. For real-world parity testing, see
            // tests/strip_edge_cpp_comparison.rs which uses corpus images.
            let mut sum_sq_err: u64 = 0;
            let mut max_diff: i32 = 0;
            for (&orig, &dec) in rgb.iter().zip(decoded_pixels.iter()) {
                let diff = (orig as i32 - dec as i32).abs();
                sum_sq_err += (diff as u64) * (diff as u64);
                if diff > max_diff {
                    max_diff = diff;
                }
            }

            let mse = sum_sq_err as f64 / expected_size as f64;
            let psnr = if mse > 0.0 {
                10.0 * (255.0 * 255.0 / mse).log10()
            } else {
                100.0
            };

            results.push((height, max_diff, jpeg_strip.len(), psnr));
        }

        // Print summary
        println!("\nHeight  MaxDiff  Size     PSNR");
        for (height, max_diff, size, psnr) in &results {
            let marker = if *psnr < 25.0 { " <-- LOW" } else { "" };
            println!(
                "{:>6} {:>8} {:>8} {:>8.2}{}",
                height, max_diff, size, psnr, marker
            );
        }

        // Quality at 85 should produce PSNR > 25 dB for sharp block patterns
        // (Natural images would be >30 dB, but sharp synthetic edges are harder)
        for (height, _, _, psnr) in &results {
            assert!(
                *psnr > 25.0,
                "strip encoder PSNR {} at height {} is too low (expected > 25)",
                psnr,
                height
            );
        }
    }

    /// AqController scaffold (#113 PR-A): the hook is invoked once per
    /// iMCU row with a monotonic index. The trait requires `Send`, so
    /// the test stashes its log in a thread_local instead of `Rc<RefCell>`.
    /// We exercise the live encode path via `process_strip` and verify
    /// the controller saw at least one call with monotonic indices and
    /// non-empty strength slices.
    #[test]
    fn aq_controller_hook_is_called_per_imcu() {
        use crate::encode::aq_controller::AqController;
        use core::cell::RefCell;

        thread_local! {
            static LOG: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
        }

        #[derive(Debug)]
        struct Recorder;
        impl AqController for Recorder {
            fn adjust(&mut self, strengths: &mut [f32], imcu_idx: usize) {
                LOG.with(|l| l.borrow_mut().push((imcu_idx, strengths.len())));
            }
        }

        LOG.with(|l| l.borrow_mut().clear());

        let width = 64usize;
        let height = 64usize;
        let mut rgb = vec![0u8; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) * 3;
                rgb[idx] = ((x * 4) & 0xFF) as u8;
                rgb[idx + 1] = ((y * 4) & 0xFF) as u8;
                rgb[idx + 2] = (((x + y) * 2) & 0xFF) as u8;
            }
        }

        let mut processor = StripProcessor::new(width, height, Subsampling::S420, PixelFormat::Rgb)
            .expect("processor creation");
        processor.set_aq_controller(Some(Box::new(Recorder)));

        let strip_h = processor.strip_height();
        for strip_y in (0..height).step_by(strip_h) {
            let h = strip_h.min(height - strip_y);
            let row_size = width * 3;
            let strip = &rgb[strip_y * row_size..(strip_y + h) * row_size];
            processor
                .process_strip(strip, strip_y)
                .expect("process_strip");
        }

        processor.finalize().expect("finalize");
        let log = LOG.with(|l| l.borrow().clone());
        // 64-row 4:2:0 image is 4 iMCU rows (16 px per iMCU). StreamingAQ
        // holds back the first iMCU as lookahead for fuzzy erosion, so
        // the trailing emission lands at flush time and must also be controlled.
        assert_eq!(log.len(), height.div_ceil(strip_h));
        assert_eq!(log.iter().map(|(_, n)| n).sum::<usize>(), 64);
        for (n, (idx, len)) in log.iter().enumerate() {
            assert_eq!(*idx, n, "imcu_idx must be monotonic from 0");
            assert!(*len > 0, "strength slice must not be empty");
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_progressive_omits_dri_and_matches_sequential_trellis_exact() {
        // XYB bytes depend on the SIMD tier; other tests toggle dispatch.
        let _guard = archmage::testing::lock_token_testing();
        use crate::encode::trellis::TrellisConfig;
        use crate::encode::{
            ChromaSubsampling, EncoderConfig, ParallelEncoding, PixelLayout, XybSubsampling,
        };
        use enough::Unstoppable;

        // Wide enough that each 16-row strip has >= 64 Y blocks (exercising parallel trellis).
        let (w, h) = (512u32, 112u32);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let hash = ((x.wrapping_mul(31337) ^ y.wrapping_mul(7919)).wrapping_mul(2654435761)
                    >> 24) as u8;
                let r = ((x * 255 / w) as u8).saturating_add(hash & 0x3F);
                let g = ((y * 255 / h) as u8).saturating_add((hash >> 2) & 0x3F);
                let b = (((x + y) * 127 / (w + h)) as u8).saturating_add((hash >> 4) & 0x3F);
                rgb.push(r);
                rgb.push(g);
                rgb.push(b);
            }
        }

        let has_dri = |jpg: &[u8]| jpg.windows(2).any(|w2| w2 == [0xFF, 0xDD]);

        let configs = [
            (
                "ycbcr420_prog_trellis",
                EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter)
                    .progressive(true)
                    .trellis(TrellisConfig::default()),
            ),
            (
                "ycbcr444_prog_trellis",
                EncoderConfig::ycbcr(75.0, ChromaSubsampling::None)
                    .progressive(true)
                    .trellis(TrellisConfig::default()),
            ),
            (
                "xyb_bquarter_prog_trellis",
                EncoderConfig::xyb(75.0, XybSubsampling::BQuarter)
                    .progressive(true)
                    .trellis(TrellisConfig::default()),
            ),
        ];

        for (label, base_cfg) in configs {
            let par_cfg = base_cfg.clone().parallel(ParallelEncoding::Auto);

            let seq = base_cfg
                .encode_bytes(&rgb, w, h, PixelLayout::Rgb8Srgb)
                .unwrap();
            let par = par_cfg
                .encode_bytes(&rgb, w, h, PixelLayout::Rgb8Srgb)
                .unwrap();

            assert!(
                !has_dri(&par),
                "{label}: parallel progressive encode must not inject DRI markers"
            );
            assert_eq!(
                seq, par,
                "{label}: parallel trellis output must be byte-identical to sequential"
            );
            let dec = crate::decode::Decoder::new()
                .decode(&par, Unstoppable)
                .unwrap_or_else(|e| panic!("{label}: decode failed: {e}"));
            assert_eq!((dec.width, dec.height), (w, h));
        }
    }

    #[test]
    fn xyb_trellis_nonsquare_bquarter_and_high_dc_roundtrip() {
        use crate::encode::trellis::TrellisConfig;
        use crate::encode::{EncoderConfig, PixelLayout, XybSubsampling};
        use enough::Unstoppable;

        // Non-square, non-multiple-of-16 dimensions exercise BQuarter b_blocks_w != c_blocks_w
        // in apply_dc_trellis, while black/white split stresses XYB DC range at high Q.
        let (w, h) = (133u32, 77u32);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                if (x / 16 + y / 16) % 2 == 0 {
                    rgb.extend_from_slice(&[255, 255, 255]);
                } else {
                    rgb.extend_from_slice(&[0, 0, 0]);
                }
            }
        }
        let cfg = EncoderConfig::xyb(95.0, XybSubsampling::BQuarter)
            .progressive(true)
            .trellis(TrellisConfig::default());
        let jpg = cfg.encode_bytes(&rgb, w, h, PixelLayout::Rgb8Srgb).unwrap();
        let dec = crate::decode::Decoder::new()
            .decode(&jpg, Unstoppable)
            .expect("XYB trellis decode failed");
        assert_eq!((dec.width, dec.height), (w, h));
    }

    #[cfg(all(feature = "parallel", feature = "zencodec"))]
    #[test]
    fn native_processor_bad_width_leaves_complete_gray_batch_usable() {
        use crate::encoder::{EncoderConfig, HuffmanStrategy, PixelLayout};
        use crate::error::ErrorKind;
        use zenpixels::{
            MatrixCoefficients, PlanarBuf, PlaneFormat, PlaneRole, SampleType, SignalRange,
        };

        let make_plane = |width| {
            let mut planes = PlanarBuf::new_zeroed(
                width,
                8,
                &[PlaneFormat::new(PlaneRole::Y, SampleType::U8)],
                zenpixels::RowAlign::Tight,
            )
            .unwrap()
            .with_range_override(SignalRange::Full)
            .with_matrix_coefficients(MatrixCoefficients::BT601);
            let mut y = planes.planes_mut()[0].as_view_mut();
            for row in 0..8 {
                y.row_mut(row).fill(128);
            }
            planes
        };
        let wrong = make_plane(17);
        let good = make_plane(16);
        let mut encoder = EncoderConfig::grayscale(90.0)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .restart_mcu_rows_exact(1)
            .encode_from_bytes(16, 16, PixelLayout::Gray8Srgb)
            .unwrap();
        encoder.start_output().unwrap();
        let before = encoder.pending_output().to_vec();
        let error = encoder
            .push_native_planar_batch(&[wrong.as_view()], 2, &enough::Unstoppable)
            .unwrap_err();
        assert!(matches!(
            error.kind(),
            ErrorKind::UnsupportedFeature {
                feature: "incompatible native planar encode"
            }
        ));
        assert_eq!(encoder.pending_output(), before);
        encoder
            .push_native_planar_batch(&[good.as_view(), good.as_view()], 2, &enough::Unstoppable)
            .unwrap();
        let output = encoder.finish().unwrap();
        let mut oracle = jpeg_decoder::Decoder::new(output.as_slice());
        assert_eq!(oracle.decode().unwrap(), [128; 256]);
        let info = oracle.info().unwrap();
        assert_eq!((info.width, info.height), (16, 16));
    }
}

#[cfg(all(test, feature = "zencodec", feature = "parallel"))]
#[test]
fn native_batch_preserves_sample_and_geometry_refusal_order() {
    use crate::encoder::{ChromaSubsampling, EncoderConfig, HuffmanStrategy, PixelLayout};
    use crate::error::ErrorKind;
    use zenpixels::{
        MatrixCoefficients, PlanarBuf, PlaneFormat, PlaneRole, SampleType, SignalRange,
    };

    let make_planes = |cb_sample, divisors| {
        let mut planes = PlanarBuf::new_zeroed(
            25,
            16,
            &[
                PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                PlaneFormat::new(PlaneRole::Cb, cb_sample).with_subsampling(divisors, divisors),
                PlaneFormat::new(PlaneRole::Cr, SampleType::U8)
                    .with_subsampling(divisors, divisors),
            ],
            zenpixels::RowAlign::Tight,
        )
        .unwrap()
        .with_range_override(SignalRange::Full)
        .with_matrix_coefficients(MatrixCoefficients::BT601);
        for index in 0..3 {
            let mut plane = planes.planes_mut()[index].as_view_mut();
            for y in 0..plane.height() {
                plane.row_mut(y).fill(128);
            }
        }
        planes
    };
    let mixed = make_planes(SampleType::U16, 2);
    let wrong_sampling = make_planes(SampleType::U8, 1);
    let correct = make_planes(SampleType::U8, 2);
    let mut encoder = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .restart_mcu_rows_exact(1)
        .encode_from_bytes(25, 32, PixelLayout::Rgb8Srgb)
        .unwrap();
    encoder.start_output().unwrap();
    let header = encoder.pending_output().to_vec();
    for (invalid, reason) in [
        (
            &mixed,
            "native JPEG requires full u8 codes on its centered, aligned BT.601 grid",
        ),
        (
            &wrong_sampling,
            "native planes must match output sampling and u8 code layout",
        ),
    ] {
        let error = encoder
            .push_native_planar_batch(
                &[correct.as_view(), invalid.as_view()],
                2,
                &enough::Unstoppable,
            )
            .unwrap_err();
        assert!(
            matches!(error.kind(), ErrorKind::UnsupportedFeature { feature } if *feature == reason),
            "{error}"
        );
        assert_eq!(encoder.pending_output(), header);
    }
    encoder
        .push_native_planar_batch(
            &[correct.as_view(), correct.as_view()],
            2,
            &enough::Unstoppable,
        )
        .unwrap();
    let jpeg = encoder.finish().unwrap();
    let mut oracle = jpeg_decoder::Decoder::new(jpeg.as_slice());
    assert_eq!(oracle.decode().unwrap(), [128; 25 * 32 * 3]);
    let info = oracle.info().unwrap();
    assert_eq!((info.width, info.height), (25, 32));
}

#[cfg(all(test, feature = "zencodec", feature = "parallel"))]
#[test]
fn qybr_strip_rejects_ycbcr_and_planar_inputs() {
    use zenpixels::{PlanarBuf, PlaneFormat, PlaneRole, SampleType};

    let proc = StripProcessor::with_color_modes(
        16,
        16,
        Subsampling::S444,
        PixelFormat::Rgb,
        crate::encode::encoder_types::DownsamplingMethod::Box,
        0,
        false,
        crate::encode::encoder_types::XybSubsampling::BQuarter,
        false,
        QuantContext::default_for_tests(),
        false,
    )
    .unwrap();
    assert!(!proc.layout.has_c2_plane());

    let mut qproc = StripProcessor::with_color_modes_full(
        16,
        16,
        Subsampling::S444,
        PixelFormat::Rgb,
        crate::encode::encoder_types::DownsamplingMethod::Box,
        0,
        false,
        crate::encode::encoder_types::XybSubsampling::BQuarter,
        true,
        crate::encode::encoder_types::QYbrSubsampling::ByQuarter,
        false,
        QuantContext::default_for_tests(),
        false,
        false,
    )
    .unwrap();
    let plane = vec![0.0f32; 16 * 16];
    assert!(
        qproc
            .process_strip_ycbcr_f32(&plane, &plane, &plane, 0)
            .is_err()
    );
    let ycc = crate::encode::encoder_types::YCbCrPlanes {
        y: &plane,
        y_stride: 16,
        cb: &plane,
        cb_stride: 16,
        cr: &plane,
        cr_stride: 16,
    };
    assert!(qproc.process_strip_ycbcr_f32_subsampled(&ycc, 0).is_err());
    let planar = PlanarBuf::new_zeroed(
        16,
        16,
        &[
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
            PlaneFormat::new(PlaneRole::Cb, SampleType::U8),
            PlaneFormat::new(PlaneRole::Cr, SampleType::U8),
        ],
        zenpixels::RowAlign::Tight,
    )
    .unwrap();
    assert!(qproc.validate_native_planar(&planar.as_view(), 0).is_err());

    let rproc = StripProcessor::with_color_modes_streaming(
        16,
        16,
        Subsampling::S444,
        PixelFormat::Rgb,
        crate::encode::encoder_types::DownsamplingMethod::Box,
        0,
        false,
        crate::encode::encoder_types::XybSubsampling::BQuarter,
        true,
        QuantContext::default_for_tests(),
        false,
    )
    .unwrap();
    assert!(rproc.validate_native_planar(&planar.as_view(), 0).is_err());
}
