//! AC coefficient trellis quantization.
//!
//! Core Viterbi dynamic programming for optimal rate-distortion quantization
//! of the 63 AC coefficients in each 8x8 DCT block.
//!
//! Ported from mozjpeg jcdctmgr.c:937-1379.
//!
//! The DP evaluates up to four predecessors per SIMD step. Each lane adds the
//! cost terms in the scalar order and keeps its own first minimum, and the
//! lanes are reduced to the first minimum in `(predecessor, candidate)` order,
//! so the output is bit-identical to the scalar DP on every SIMD tier.

use super::compat::TrellisConfig;
use crate::foundation::consts::{DCT_BLOCK_SIZE, JPEG_NATURAL_ORDER};
use archmage::prelude::*;
use magetypes::simd::generic::f32x4 as GenericF32x4;

use super::rate::RateTable;

/// Number of bits needed to represent the absolute value of a coefficient.
///
/// Returns 0 for value 0, otherwise the position of the highest set bit.
/// Equivalent to mozjpeg's `jpeg_nbits`.
#[inline]
pub(crate) fn jpeg_nbits(val: i16) -> u8 {
    let abs = val.unsigned_abs();
    if abs == 0 {
        0
    } else {
        16 - abs.leading_zeros() as u8
    }
}

/// Perform trellis quantization on a single 8x8 block.
///
/// This is the core rate-distortion optimization algorithm matching mozjpeg.
///
/// # Arguments
/// * `src` - Raw DCT coefficients (scaled by 8, before any division)
/// * `quantized` - Output buffer for quantized coefficients
/// * `qtable` - Quantization table values
/// * `ac_table` - Rate table for AC coefficients (for rate estimation)
/// * `config` - Trellis configuration
#[allow(clippy::needless_range_loop)]
pub fn trellis_quantize_block(
    src: &[i32; DCT_BLOCK_SIZE],
    quantized: &mut [i16; DCT_BLOCK_SIZE],
    qtable: &[u16; DCT_BLOCK_SIZE],
    ac_table: &RateTable,
    config: &TrellisConfig,
) {
    // max_coef_bits = data_precision + 2 = 8 + 2 = 10 for 8-bit baseline JPEG.
    const BASELINE_MAX_DC_VAL: i32 = (1 << 10) - 1; // 1023
    trellis_quantize_block_with_max_dc(
        src,
        quantized,
        qtable,
        ac_table,
        config,
        BASELINE_MAX_DC_VAL,
    );
}

/// Internal AC trellis entry point with configurable DC clamp.
///
/// Baseline 8-bit YCbCr/grayscale clamps DC to `1023` (10-bit magnitude), while
/// XYB uses SOF1 (extended sequential/progressive) whose scaled dynamic range
/// requires up to 14-bit DC magnitudes (`16383`). AC coefficients remain
/// clamped to `1023` to fit standard 10-bit JPEG AC size categories.
#[allow(clippy::needless_range_loop)]
pub(crate) fn trellis_quantize_block_with_max_dc(
    src: &[i32; DCT_BLOCK_SIZE],
    quantized: &mut [i16; DCT_BLOCK_SIZE],
    qtable: &[u16; DCT_BLOCK_SIZE],
    ac_table: &RateTable,
    config: &TrellisConfig,
    max_dc_val: i32,
) {
    trellis_quantize_block_prepared(
        src,
        quantized,
        qtable,
        &AcRateLut::new(ac_table),
        config,
        max_dc_val,
    );
}

/// AC rates laid out for the vectorized DP.
///
/// `rev[k][63 - zero_run]` is the rate (Huffman code length + value bits +
/// ZRL codes) of candidate `k` (value bits `k + 1`) after `zero_run` zeros,
/// or +inf where the scalar DP skips the transition (no code assigned).
/// Reversed so the index `64 - i + j` grows with the predecessor position
/// `j`. Index 0 (a run of 63 zeros) never occurs and stays +inf. Rates are
/// small integers, so they are exact in f32.
pub(crate) struct AcRateLut {
    pub(crate) rev: [[f32; DCT_BLOCK_SIZE]; 10],
    eob: f32,
}

impl AcRateLut {
    pub(crate) fn new(ac_table: &RateTable) -> Self {
        let (_, zrl_size) = ac_table.get_code(0xF0);
        let mut rev = [[f32::INFINITY; DCT_BLOCK_SIZE]; 10];
        for (k, row) in rev.iter_mut().enumerate() {
            let bits = (k + 1) as u8;
            for zero_run in 0..63usize {
                if zero_run >= 16 && zrl_size == 0 {
                    continue;
                }
                let (_, code_size) = ac_table.get_code(((zero_run as u8 & 15) << 4) | bits);
                if code_size == 0 {
                    continue;
                }
                let rate = code_size as usize + bits as usize + (zero_run / 16) * zrl_size as usize;
                row[63 - zero_run] = rate as f32;
            }
        }
        let (_, eob_size) = ac_table.get_code(0x00);
        Self {
            rev,
            eob: eob_size as f32,
        }
    }
}

/// [`trellis_quantize_block_with_max_dc`] with the rate lookup prebuilt
/// (`TrellisContext` builds it once per encode).
pub(crate) fn trellis_quantize_block_prepared(
    src: &[i32; DCT_BLOCK_SIZE],
    quantized: &mut [i16; DCT_BLOCK_SIZE],
    qtable: &[u16; DCT_BLOCK_SIZE],
    lut: &AcRateLut,
    config: &TrellisConfig,
    max_dc_val: i32,
) {
    incant!(quantize_block_impl(
        src, quantized, qtable, lut, config, max_dc_val
    ));
}

#[magetypes(v3, neon, wasm128, scalar)]
#[inline(always)]
fn quantize_block_impl(
    token: Token,
    src: &[i32; DCT_BLOCK_SIZE],
    quantized: &mut [i16; DCT_BLOCK_SIZE],
    qtable: &[u16; DCT_BLOCK_SIZE],
    lut: &AcRateLut,
    config: &TrellisConfig,
    max_dc_val: i32,
) {
    #[allow(non_camel_case_types)]
    type f32x4 = GenericF32x4<Token>;

    // Quantize DC coefficient (simple rounding - DC trellis is optional)
    {
        // Unsigned like the AC quotients, so saturated input cannot overflow.
        let x = src[0].unsigned_abs();
        let sign = if src[0] < 0 { -1i16 } else { 1i16 };
        let q = 8 * u32::from(qtable[0]);
        let qval = ((x + q / 2) / q).min(max_dc_val.unsigned_abs());
        quantized[0] = (qval as i16) * sign;
    }

    // Rounded quotients in zigzag order, divided once and clamped to the
    // 10-bit AC range (unsigned, so they stay in range for any input).
    let mut qvals = [0u16; DCT_BLOCK_SIZE];
    let mut nonzero_count = 0i32;
    for i in 1..DCT_BLOCK_SIZE {
        let z = JPEG_NATURAL_ORDER[i] as usize;
        let x = src[z].unsigned_abs();
        let q = 8 * qtable[z] as u32;
        qvals[i] = ((x + q / 2) / q).min(1023) as u16;
        nonzero_count += i32::from(qvals[i] > 0);
    }
    if nonzero_count == 0 {
        // Every AC coefficient rounds to zero, so the DP can only pick zeros.
        quantized[1..].fill(0);
        return;
    }

    // Calculate per-coefficient lambda weights: 1/q^2
    // Note: C mozjpeg has CSF weights but mode=1 is hardcoded, which always
    // uses flat weights.
    let mut lambda_tbl = [0.0f32; DCT_BLOCK_SIZE];
    for i in 0..DCT_BLOCK_SIZE {
        let q = qtable[i] as f32;
        lambda_tbl[i] = 1.0 / (q * q);
    }

    // Calculate block norm from AC coefficients (for adaptive lambda)
    let mut norm: f32 = 0.0;
    for i in 1..DCT_BLOCK_SIZE {
        let c = src[i] as f32;
        norm += c * c;
    }
    norm /= 63.0;

    // Calculate lambda using mozjpeg's formula
    // lambda = 2^scale1 * lambda_base / (2^scale2 + norm)
    // In mode 1, lambda_base = 1.0
    let lambda = if config.lambda_log_scale2 > 0.0 {
        let scale1 = 2.0_f32.powf(config.lambda_log_scale1);
        let scale2 = 2.0_f32.powf(config.lambda_log_scale2);
        scale1 / (scale2 + norm)
    } else {
        2.0_f32.powf(config.lambda_log_scale1 - 12.0)
    };

    // Running sum of the distortion of zeroing coefficients 1..=i.
    let mut zero_dist_sum = 0.0f32;
    let mut run_start = [0usize; DCT_BLOCK_SIZE];
    // Valid predecessors as structure-of-arrays slots, ascending by position:
    // position, zero-distortion sum and accumulated cost. Slot 0 is j = 0
    // (after DC) with sum and cost 0.0, exactly the scalar DP's values for
    // j = 0. Padded by one vector so a load at any slot stays in bounds;
    // unused slots have position u8::MAX.
    let mut slot_pos = [u8::MAX; DCT_BLOCK_SIZE + 4];
    slot_pos[0] = 0;
    let mut slot_zd = [0.0f32; DCT_BLOCK_SIZE + 4];
    let mut slot_cost = [0.0f32; DCT_BLOCK_SIZE + 4];
    let mut n_slots = 1usize;
    let mut first_slot = 0usize;
    let lane_offset = f32x4::from_array_t(token, [0.0, 16.0, 32.0, 48.0]);

    // ===== Speed Optimization: Adaptive Search Limiting =====
    //
    // Trellis quantization has O(n²) complexity due to the predecessor search.
    // For high-entropy blocks (many non-zero coefficients at high quality),
    // this becomes slow. We detect such blocks and limit the search.
    //
    // Only significant for Q80-100 on noisy images; at lower quality most
    // blocks have few non-zero coefficients anyway.
    let (max_lookback, max_candidates) = config.speed_mode.get_limits(nonzero_count);

    // Process AC coefficients in zigzag order (positions 1 to 63)
    for i in 1..DCT_BLOCK_SIZE {
        let z = JPEG_NATURAL_ORDER[i] as usize;
        let x = src[z].unsigned_abs();
        let sign = if src[z] < 0 { -1i16 } else { 1i16 };
        let q = 8 * qtable[z] as i32;

        // Distortion from zeroing this coefficient
        let zero_dist_prev = zero_dist_sum;
        zero_dist_sum += (x as f32).powi(2) * lambda * lambda_tbl[z];

        let qval = qvals[i] as i32;
        if qval == 0 {
            // Coefficient rounds to zero - no choice needed
            quantized[z] = 0;
            run_start[i] = i - 1;
            continue;
        }

        // Generate candidate quantized values
        // Candidates are: 1, 3, 7, 15, ..., (2^k - 1), and the rounded value
        let num_candidates = (jpeg_nbits(qval as i16) as usize).min(max_candidates);
        let mut candidates = [(0i32, 0u8, 0.0f32); 16]; // (value, bits, distortion)

        for k in 0..num_candidates {
            let candidate_val = if k < num_candidates - 1 {
                (2 << k) - 1 // 1, 3, 7, 15, ...
            } else {
                qval
            };
            // Distortion: squared error between dequantized and original
            let delta = i64::from(candidate_val * q) - i64::from(x);
            let dist = (delta as f32).powi(2) * lambda * lambda_tbl[z];
            candidates[k] = (candidate_val, (k + 1) as u8, dist);
        }

        // Limit lookback for high-entropy blocks (speed optimization).
        // Positions ascend and j_start only grows, so a cursor suffices.
        let j_start = i.saturating_sub(max_lookback);
        while first_slot < n_slots && (slot_pos[first_slot] as usize) < j_start {
            first_slot += 1;
        }

        // Four predecessors per step (see the module docs).
        let rate_base = DCT_BLOCK_SIZE - i; // rate_base + j == 63 - (i - 1 - j)
        let zd_prev = f32x4::splat_t(token, zero_dist_prev);
        let mut best = f32x4::splat_t(token, f32::MAX);
        let mut best_ak = f32x4::zero_t(token);
        let mut a = first_slot;
        while a < n_slots {
            let zero_run_dist = zd_prev - f32x4::from_slice_t(token, &slot_zd[a..]);
            let prev_cost = f32x4::from_slice_t(token, &slot_cost[a..]);
            // Unused lanes (position u8::MAX) read index 0: rate +inf. Plain
            // indexing, like the rate gather below.
            let lane = |l: usize| {
                let j = rate_base + slot_pos[a + l] as usize;
                if j < DCT_BLOCK_SIZE { j } else { 0 }
            };
            let idx = [lane(0), lane(1), lane(2), lane(3)];
            // Lane l holds slot a + l; candidate k is index (a + l) * 16 + k.
            let ak_base = lane_offset + f32x4::splat_t(token, (a * 16) as f32);
            for k in 0..num_candidates {
                let row = &lut.rev[k];
                // Plain indexing: LLVM may leave `array::map` uninlined.
                let r = [row[idx[0]], row[idx[1]], row[idx[2]], row[idx[3]]];
                let rate = f32x4::from_array_t(token, r);
                let cost =
                    ((rate + f32x4::splat_t(token, candidates[k].2)) + zero_run_dist) + prev_cost;
                let better = cost.simd_lt(best);
                best = f32x4::blend(better, cost, best);
                best_ak = f32x4::blend(better, ak_base + f32x4::splat_t(token, k as f32), best_ak);
            }
            a += 4;
        }

        // First minimum across lanes in (slot, candidate) order.
        let costs = best.to_array();
        let aks = best_ak.to_array();
        let (mut best_cost, mut best_index) = (f32::MAX, 0.0);
        for l in 0..4 {
            if (costs[l], aks[l]) < (best_cost, best_index) {
                (best_cost, best_index) = (costs[l], aks[l]);
            }
        }

        if best_cost < f32::MAX {
            let ak = best_index as usize;
            let (slot, k) = (ak / 16, ak % 16);
            quantized[z] = (candidates[k].0 as i16) * sign;
            run_start[i] = slot_pos[slot] as usize;
        }
        // else: no transition beat f32::MAX; like the scalar DP, leave
        // quantized[z] and run_start[i] untouched.
        if quantized[z] != 0 {
            slot_pos[n_slots] = i as u8;
            slot_zd[n_slots] = zero_dist_sum;
            slot_cost[n_slots] = best_cost;
            n_slots += 1;
        }
    }

    // Find optimal ending point (last non-zero coefficient)
    let eob_cost = lut.eob;
    let mut best_cost = zero_dist_sum + eob_cost;
    let mut last_coeff_idx = 0;
    for s in 1..n_slots {
        let i = slot_pos[s] as usize;
        // Cost if this is the last non-zero coefficient
        let tail_zero_dist = zero_dist_sum - slot_zd[s];
        let mut cost = slot_cost[s] + tail_zero_dist;
        if i < DCT_BLOCK_SIZE - 1 {
            cost += eob_cost;
        }
        if cost < best_cost {
            best_cost = cost;
            last_coeff_idx = i;
        }
    }

    // Zero out coefficients after optimal ending and those in runs
    let mut i = DCT_BLOCK_SIZE - 1;
    while i >= 1 {
        while i > last_coeff_idx {
            let z = JPEG_NATURAL_ORDER[i] as usize;
            quantized[z] = 0;
            i -= 1;
        }
        if i >= 1 {
            last_coeff_idx = run_start[i];
            i -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::trellis::TrellisSpeedMode;

    fn create_ac_table() -> RateTable {
        RateTable::standard_luma_ac()
    }

    fn create_qtable() -> [u16; DCT_BLOCK_SIZE] {
        // Standard JPEG luminance quantization table
        #[rustfmt::skip]
        let table: [u16; 64] = [
            16, 11, 10, 16,  24,  40,  51,  61,
            12, 12, 14, 19,  26,  58,  60,  55,
            14, 13, 16, 24,  40,  57,  69,  56,
            14, 17, 22, 29,  51,  87,  80,  62,
            18, 22, 37, 56,  68, 109, 103,  77,
            24, 35, 55, 64,  81, 104, 113,  92,
            49, 64, 78, 87, 103, 121, 120, 101,
            72, 92, 95, 98, 112, 100, 103,  99,
        ];
        table
    }

    #[test]
    fn test_trellis_quantize_zero_block() {
        let ac_table = create_ac_table();
        let qtable = create_qtable();
        let config = TrellisConfig::default();

        let src = [0i32; DCT_BLOCK_SIZE];
        let mut quantized = [0i16; DCT_BLOCK_SIZE];

        trellis_quantize_block(&src, &mut quantized, &qtable, &ac_table, &config);

        for &q in quantized.iter() {
            assert_eq!(q, 0);
        }
    }

    #[test]
    fn test_trellis_quantize_dc_only() {
        let ac_table = create_ac_table();
        let qtable = create_qtable();
        let config = TrellisConfig::default();

        let mut src = [0i32; DCT_BLOCK_SIZE];
        src[0] = 1000 * 8; // DC only (raw DCT, scaled by 8)

        let mut quantized = [0i16; DCT_BLOCK_SIZE];
        trellis_quantize_block(&src, &mut quantized, &qtable, &ac_table, &config);

        assert!(quantized[0] > 0);
        for i in 1..DCT_BLOCK_SIZE {
            assert_eq!(quantized[i], 0);
        }
    }

    #[test]
    fn test_trellis_preserves_large_coefficients() {
        let ac_table = create_ac_table();
        let qtable = create_qtable();
        let config = TrellisConfig::default();

        let mut src = [0i32; DCT_BLOCK_SIZE];
        src[0] = 500 * 8;
        src[1] = 200 * 8;

        let mut quantized = [0i16; DCT_BLOCK_SIZE];
        trellis_quantize_block(&src, &mut quantized, &qtable, &ac_table, &config);

        assert!(quantized[0] != 0);
    }

    #[test]
    fn test_trellis_negative_coefficients() {
        let ac_table = create_ac_table();
        let qtable = create_qtable();
        let config = TrellisConfig::default();

        let mut src = [0i32; DCT_BLOCK_SIZE];
        src[0] = -1000 * 8;
        src[1] = -200 * 8;

        let mut quantized = [0i16; DCT_BLOCK_SIZE];
        trellis_quantize_block(&src, &mut quantized, &qtable, &ac_table, &config);

        assert!(quantized[0] < 0);
    }

    #[test]
    fn test_speed_modes() {
        let ac_table = create_ac_table();
        let qtable = create_qtable();

        // Create a high-entropy block
        let mut src = [0i32; DCT_BLOCK_SIZE];
        for (i, s) in src.iter_mut().enumerate() {
            *s = ((i as i32 + 1) * 50) * 8;
        }

        // Test with different speed modes
        for mode in [
            TrellisSpeedMode::Thorough,
            TrellisSpeedMode::Adaptive,
            TrellisSpeedMode::Level(5),
            TrellisSpeedMode::Level(10),
        ] {
            let config = TrellisConfig::default().speed_mode(mode);
            let mut quantized = [0i16; DCT_BLOCK_SIZE];
            trellis_quantize_block(&src, &mut quantized, &qtable, &ac_table, &config);
            // Should not panic and should produce valid output
            assert!(
                quantized[0] != 0,
                "DC should be non-zero for mode {:?}",
                mode
            );
        }
    }

    #[test]
    fn test_jpeg_nbits() {
        assert_eq!(jpeg_nbits(0), 0);
        assert_eq!(jpeg_nbits(1), 1);
        assert_eq!(jpeg_nbits(-1), 1);
        assert_eq!(jpeg_nbits(2), 2);
        assert_eq!(jpeg_nbits(3), 2);
        assert_eq!(jpeg_nbits(4), 3);
        assert_eq!(jpeg_nbits(7), 3);
        assert_eq!(jpeg_nbits(8), 4);
        assert_eq!(jpeg_nbits(255), 8);
        assert_eq!(jpeg_nbits(1023), 10);
    }

    struct XorShift(u64);
    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Mix of sparsity levels and magnitudes, like real DCT blocks (scaled by
    /// 8, before division), including all-zero AC.
    fn random_block(rng: &mut XorShift) -> [i32; DCT_BLOCK_SIZE] {
        let density = rng.below(65);
        let scale = [16u64, 128, 1024, 8192][rng.below(4) as usize];
        let mut b = [0i32; DCT_BLOCK_SIZE];
        for (i, v) in b.iter_mut().enumerate() {
            if i == 0 || rng.below(64) < density {
                let mag = (rng.below(scale) / (1 + i as u64 / 8)) as i32;
                *v = if rng.below(2) == 0 { mag } else { -mag };
            }
        }
        b
    }

    /// Codes only for runs 0..=3 and sizes 1..=4, no ZRL: most transitions
    /// have rate +inf, and some coefficients have no transition at all.
    fn sparse_rate_table() -> RateTable {
        let mut values = vec![0x00u8]; // EOB
        for run in 0..4u8 {
            for size in 1..=4u8 {
                values.push((run << 4) | size);
            }
        }
        let mut bits = [0u8; 16];
        bits[4] = values.len() as u8; // every code 5 bits long
        RateTable::from_bits_values(&bits, &values)
    }

    /// Default lambdas, spelled out so the locked hash does not follow the defaults.
    fn base_config() -> TrellisConfig {
        TrellisConfig::default()
            .lambda_scales(14.75, 16.5)
            .speed_mode(TrellisSpeedMode::Adaptive)
    }

    fn custom(lookback: u8, candidates: u8) -> TrellisConfig {
        base_config().speed_mode(TrellisSpeedMode::Custom {
            tier1_threshold: 63,
            tier1_lookback: 63,
            tier1_candidates: 16,
            tier2_threshold: 0,
            tier2_lookback: lookback,
            tier2_candidates: candidates,
        })
    }

    /// FNV-1a hash of every output of `check_blocks`, recorded from the scalar
    /// DP of zenjpeg v0.9.1 before it was vectorized. Change it only for an
    /// intended change of the trellis' decisions.
    const V0_9_1_OUTPUT_HASH: u64 = 0xadcf_e854_6b9b_6879;

    /// Random blocks across quantization tables, rate tables (incl. one with
    /// missing codes and no ZRL), speed limits (incl. lookback 0/1 and 0/1
    /// candidates), lambdas (incl. inf and 0), DC limits and stale output
    /// contents; every third block is dyadic, so exact costs tie across
    /// predecessors, candidates and SIMD lanes. Returns the output hash.
    fn check_blocks(n: usize) -> u64 {
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        let base = create_qtable();
        let qtables: Vec<[u16; DCT_BLOCK_SIZE]> = [1u16, 2, 3, 5, 8]
            .iter()
            .map(|&d| base.map(|q| (q / d).max(1)))
            .chain([1u16, 2, 4].map(|q| [q; DCT_BLOCK_SIZE]))
            .collect();
        let base = base_config();
        let mut configs = vec![
            base,
            base.speed_mode(TrellisSpeedMode::Thorough),
            base.lambda_scales(14.0, 0.0),
            base.lambda_scales(13.0, 15.5),
            base.lambda_scales(200.0, 0.0),
            base.lambda_scales(-200.0, 0.0),
        ];
        for level in [0u8, 3, 7, 10] {
            configs.push(base.speed_mode(TrellisSpeedMode::Level(level)));
        }
        for (lookback, candidates) in [(0, 16), (1, 16), (2, 1), (3, 2), (5, 16), (6, 3), (7, 0)] {
            configs.push(custom(lookback, candidates));
        }
        let luts = [
            AcRateLut::new(&RateTable::standard_luma_ac()),
            AcRateLut::new(&RateTable::standard_chroma_ac()),
            AcRateLut::new(&sparse_rate_table()),
        ];
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for round in 0..n {
            let (qt, cfg, src) = if round % 3 == 0 {
                // Dyadic steps, lambda 2^-k and coefficients: exact costs.
                let qt = &qtables[5 + rng.below(3) as usize];
                let cfg = configs[[1, 14, 15][rng.below(3) as usize]]
                    .lambda_scales(12.0 - rng.below(9) as f32, 0.0);
                let span = [9u64, 33, 129][rng.below(3) as usize];
                let density = rng.below(65);
                let src: [i32; DCT_BLOCK_SIZE] = core::array::from_fn(|i| {
                    if i == 0 || rng.below(64) < density {
                        (rng.below(span) as i32 - span as i32 / 2) * 4 * qt[0] as i32
                    } else {
                        0
                    }
                });
                (qt, cfg, src)
            } else {
                let qt = &qtables[rng.below(qtables.len() as u64) as usize];
                let cfg = configs[rng.below(configs.len() as u64) as usize];
                (qt, cfg, random_block(&mut rng))
            };
            let lut = &luts[rng.below(luts.len() as u64) as usize];
            let max_dc = if round % 7 == 0 { 16383 } else { 1023 };
            let stale: [i16; DCT_BLOCK_SIZE] = core::array::from_fn(|_| rng.below(5) as i16 - 2);
            let (mut a, mut b) = (stale, stale);
            trellis_quantize_block_prepared(&src, &mut a, qt, lut, &cfg, max_dc);
            quantize_block_impl_scalar(archmage::ScalarToken, &src, &mut b, qt, lut, &cfg, max_dc);
            assert_eq!(a, b, "round {round}: scalar tier differs, block {src:?}");
            for byte in a.iter().flat_map(|v| v.to_le_bytes()) {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        hash
    }

    /// The vectorized DP reproduces the v0.9.1 scalar DP bit for bit, and the
    /// scalar tier (called directly, without toggling SIMD process-wide)
    /// agrees with the tier dispatched on this CPU.
    #[test]
    fn matches_v0_9_1() {
        assert_eq!(check_blocks(1500), V0_9_1_OUTPUT_HASH);
    }

    /// Saturated AC input (as `dct_f32_to_i32` produces from non-finite
    /// pixels) stays within the 10 candidate sizes.
    #[test]
    fn saturated_ac_coefficients() {
        for v in [i32::MAX, i32::MIN] {
            let mut src = [v; DCT_BLOCK_SIZE];
            src[0] = 0;
            let mut out = [0i16; DCT_BLOCK_SIZE];
            // Thorough: no candidate limit, so all 10 sizes are evaluated.
            let config = TrellisConfig::default().speed_mode(TrellisSpeedMode::Thorough);
            trellis_quantize_block(
                &src,
                &mut out,
                &create_qtable(),
                &create_ac_table(),
                &config,
            );
            assert!(out[1..].iter().all(|c| c.unsigned_abs() <= 1023), "v = {v}");
        }
    }

    /// Saturated DC clamps to the frame's DC limit with its sign, as
    /// saturated AC does, instead of overflowing `x + q / 2`.
    #[test]
    fn saturated_dc_coefficient() {
        for max_dc in [1023, 16383] {
            for v in [i32::MAX, i32::MIN] {
                let mut src = [0; DCT_BLOCK_SIZE];
                src[0] = v;
                let mut out = [0i16; DCT_BLOCK_SIZE];
                trellis_quantize_block_with_max_dc(
                    &src,
                    &mut out,
                    &create_qtable(),
                    &create_ac_table(),
                    &TrellisConfig::default(),
                    max_dc,
                );
                assert_eq!(i32::from(out[0]), max_dc * v.signum(), "v = {v}");
            }
        }
    }
}
