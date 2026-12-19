//! Frequency-based cost estimation for candidate scans.
//!
//! Uses Huffman frequency counting to estimate relative scan sizes.
//! This is sufficient for ranking candidates since we only need relative
//! ordering, not exact byte counts.
//!
//! # Caching
//!
//! [`ScanHistogramCache`] precomputes per-scan frequency histograms once,
//! keyed by `(component, ss, se, ah, al)`. Since block data is constant
//! across all candidate scripts, identical scan parameters always produce
//! identical histograms. This avoids redundant block-scanning passes when
//! the same scan appears in multiple candidate scripts or in both the
//! Phase 1 mixed-SA search and Phase 2 mozjpeg-style search.
//!
//! AC histograms are computed from per-block bitmasks (see [`Masks`]),
//! visiting only the coefficients each scan codes.

use alloc::collections::BTreeMap;

use super::generate::TrialScan;
use crate::error::Result;
use crate::foundation::alloc::try_with_capacity;
use crate::foundation::consts::DCT_BLOCK_SIZE;
use crate::huffman::optimize::FrequencyCounter;
use crate::huffman::optimize::cluster::cluster_histograms;

/// Key for cached scan histograms: `(component, ss, se, ah, al)`.
///
/// A scan's histogram depends only on these 5 parameters plus the block data
/// (which is constant across all candidates). Using a tuple keeps the key
/// small and comparison cheap.
type ScanKey = (u8, u8, u8, u8, u8);

/// Cached histogram and extra bits for a single scan key.
///
/// The `FrequencyCounter` contains the Huffman symbol frequencies.
/// `extra_bits` contains all non-Huffman bits (value bits, refbits, EOB extra bits).
type CachedHistogram = (FrequencyCounter, usize);

/// Pre-computed scan histogram cache.
///
/// Computes each unique `(component, ss, se, ah, al)` histogram exactly once,
/// then serves lookups for both `estimate_all_scan_sizes` (Phase 2) and
/// `estimate_script_cost` (Phase 1 mixed-SA + final ranking).
pub(crate) struct ScanHistogramCache<'a> {
    cache: BTreeMap<ScanKey, CachedHistogram>,
    /// Block data references for on-demand computation of missing keys.
    y_blocks: &'a [[i16; DCT_BLOCK_SIZE]],
    cb_blocks: &'a [[i16; DCT_BLOCK_SIZE]],
    cr_blocks: &'a [[i16; DCT_BLOCK_SIZE]],
}

/// Levels the masks cover: `al` up to 3, the most the search uses.
const MASK_LEVELS: usize = 4;

/// `masks[a][b]` has bit `k` set iff `|blocks[b][k]| >> a != 0` (`k >= 1`).
type Masks = [Vec<u64>; MASK_LEVELS];

fn build_masks(blocks: &[[i16; DCT_BLOCK_SIZE]]) -> Result<Masks> {
    let mut masks = Masks::default();
    for m in &mut masks {
        *m = try_with_capacity(blocks.len(), "scan search masks")?;
    }
    for b in blocks {
        let mut bits = [0u64; MASK_LEVELS];
        for k in 1..DCT_BLOCK_SIZE {
            let a = b[k].unsigned_abs();
            for (level, bits) in bits.iter_mut().enumerate() {
                *bits |= u64::from(a >> level != 0) << k;
            }
        }
        for (m, bits) in masks.iter_mut().zip(bits) {
            m.push(bits);
        }
    }
    Ok(masks)
}

/// Histogram of one scan key, from `blocks`' masks where they cover the key
/// (identical to the per-coefficient estimators either way).
fn compute_histogram(
    key: ScanKey,
    blocks: &[[i16; DCT_BLOCK_SIZE]],
    masks: &Masks,
) -> CachedHistogram {
    let (_, ss, se, ah, al) = key;
    if ss == 0 {
        estimate_dc_scan_detailed(blocks)
    } else if ah == 0 && (al as usize) < MASK_LEVELS {
        ac_scan_masked(blocks, masks, ss, se, 0, al)
    } else if ah == 0 {
        estimate_ac_first_scan_detailed(blocks, ss, se, al)
    } else if (ah as usize) < MASK_LEVELS {
        // Refinement scans always have `al == ah - 1`.
        ac_scan_masked(blocks, masks, ss, se, ah, al)
    } else {
        estimate_ac_refinement_scan_detailed(blocks, ss, se, ah, al)
    }
}

impl<'a> ScanHistogramCache<'a> {
    /// Build a cache pre-populated with histograms for all unique scan keys
    /// that appear in the given trial scans and candidate scripts.
    ///
    /// Reduces the blocks to bitmasks once, then computes each unique key's
    /// histogram from them. Additional keys requested later via `get()` are
    /// computed on-demand and cached.
    #[allow(clippy::too_many_arguments)]
    pub fn warm(
        trial_scans: &[TrialScan],
        scripts: &[Vec<super::super::config::ProgressiveScan>],
        extra_scripts: &[Vec<super::super::config::ProgressiveScan>],
        y_blocks: &'a [[i16; DCT_BLOCK_SIZE]],
        cb_blocks: &'a [[i16; DCT_BLOCK_SIZE]],
        cr_blocks: &'a [[i16; DCT_BLOCK_SIZE]],
        num_components: u8,
        #[cfg(feature = "parallel")] use_parallel: bool,
    ) -> Result<Self> {
        let mut keys = alloc::collections::BTreeSet::<ScanKey>::new();

        // Collect keys from Phase 2 trial scans
        for scan in trial_scans {
            if scan.is_dc() {
                if scan.comps_in_scan > 1 {
                    // Multi-component DC: need individual component histograms
                    for c in 0..num_components {
                        keys.insert((c, 0, 0, 0, 0));
                    }
                } else {
                    keys.insert((scan.component, 0, 0, 0, 0));
                }
            } else {
                keys.insert((scan.component, scan.ss, scan.se, scan.ah, scan.al));
            }
        }

        // Collect keys from candidate scripts
        for script in scripts.iter().chain(extra_scripts.iter()) {
            for scan in script {
                if scan.ss == 0 && scan.se == 0 {
                    for &comp in &scan.components {
                        keys.insert((comp, 0, 0, 0, 0));
                    }
                } else {
                    keys.insert((scan.components[0], scan.ss, scan.se, scan.ah, scan.al));
                }
            }
        }

        let mut masks: [Masks; 3] = Default::default();
        for (comp, blocks) in [y_blocks, cb_blocks, cr_blocks].into_iter().enumerate() {
            if keys.iter().any(|k| k.0 as usize == comp && k.1 > 0) {
                masks[comp] = build_masks(blocks)?;
            }
        }

        let compute_key = |key: ScanKey| -> Option<(ScanKey, CachedHistogram)> {
            let comp = key.0 as usize;
            let blocks = *[y_blocks, cb_blocks, cr_blocks].get(comp)?;
            Some((key, compute_histogram(key, blocks, &masks[comp])))
        };

        // Compute histogram for each unique key (parallel across keys when enabled;
        // collecting into BTreeMap keeps iteration order 100% deterministic).
        #[cfg(feature = "parallel")]
        let cache: BTreeMap<ScanKey, CachedHistogram> = if use_parallel && y_blocks.len() >= 512 {
            use rayon::prelude::*;
            let keys_vec: Vec<ScanKey> = keys.into_iter().collect();
            keys_vec.into_par_iter().filter_map(compute_key).collect()
        } else {
            keys.into_iter().filter_map(compute_key).collect()
        };

        #[cfg(not(feature = "parallel"))]
        let cache: BTreeMap<ScanKey, CachedHistogram> =
            keys.into_iter().filter_map(compute_key).collect();

        Ok(Self {
            cache,
            y_blocks,
            cb_blocks,
            cr_blocks,
        })
    }

    /// Look up a cached histogram, computing on-demand if the key was not pre-warmed.
    ///
    /// Keys from trial scans and pre-generated scripts are computed in bulk during
    /// `warm()`. Keys from dynamically-generated scripts (e.g., `build_final_scans`)
    /// are computed and cached on first access.
    fn get(&mut self, key: &ScanKey) -> &CachedHistogram {
        if !self.cache.contains_key(key) {
            let (comp, ss, se, ah, al) = *key;
            let blocks = match comp {
                0 => self.y_blocks,
                1 => self.cb_blocks,
                _ => self.cr_blocks,
            };
            let entry = if ss == 0 && se == 0 {
                estimate_dc_scan_detailed(blocks)
            } else if ah == 0 {
                estimate_ac_first_scan_detailed(blocks, ss, se, al)
            } else {
                estimate_ac_refinement_scan_detailed(blocks, ss, se, ah, al)
            };
            self.cache.insert(*key, entry);
        }
        self.cache.get(key).unwrap()
    }

    /// Estimate encoded sizes for all candidate scans using cached histograms.
    ///
    /// Replaces `estimate_all_scan_sizes`: instead of scanning blocks per scan,
    /// looks up pre-computed histograms and computes the combined cost.
    pub fn estimate_all_scan_sizes_cached(&mut self, scans: &[TrialScan]) -> Vec<usize> {
        let mut sizes = Vec::with_capacity(scans.len());

        for scan in scans {
            let estimated = if scan.is_dc() {
                if scan.comps_in_scan > 1 {
                    // Multi-component DC: sum individual component costs
                    let mut total = 0usize;
                    // Components 0, 1, 2 for 3-component; just 0 for grayscale
                    for c in 0..scan.comps_in_scan {
                        let (counter, extra) = self.get(&(c, 0, 0, 0, 0));
                        total += counter.estimate_encoding_cost() as usize + extra;
                    }
                    total
                } else {
                    let (counter, extra) = self.get(&(scan.component, 0, 0, 0, 0));
                    counter.estimate_encoding_cost() as usize + extra
                }
            } else {
                let key = (scan.component, scan.ss, scan.se, scan.ah, scan.al);
                let (counter, extra) = self.get(&key);
                counter.estimate_encoding_cost() as usize + extra
            };

            sizes.push(estimated);
        }

        sizes
    }

    /// Estimate total cost of a complete progressive scan script using cached histograms.
    ///
    /// Replaces `estimate_script_cost`: uses cached histograms for clustering-aware
    /// cost computation without re-scanning blocks.
    pub fn estimate_script_cost_cached(
        &mut self,
        script: &[super::super::config::ProgressiveScan],
    ) -> usize {
        let mut dc_histograms: Vec<FrequencyCounter> = Vec::new();
        let mut ac_histograms: Vec<FrequencyCounter> = Vec::new();
        let mut extra_bits_total: usize = 0;

        for scan in script {
            if scan.ss == 0 && scan.se == 0 {
                // DC scan — one histogram per component in the scan
                for &comp in &scan.components {
                    let (counter, extra) = self.get(&(comp, 0, 0, 0, 0));
                    dc_histograms.push(counter.clone());
                    extra_bits_total += extra;
                }
            } else {
                let key = (scan.components[0], scan.ss, scan.se, scan.ah, scan.al);
                let (counter, extra) = self.get(&key);
                ac_histograms.push(counter.clone());
                extra_bits_total += extra;
            }
        }

        // Cluster DC and AC histograms separately (matching encoder behavior).
        let mut huffman_total: usize = 0;

        if !dc_histograms.is_empty() {
            let dc_result = cluster_histograms(&dc_histograms, 4, false);
            for h in &dc_result.cluster_histograms {
                huffman_total += h.estimate_encoding_cost() as usize;
            }
        }

        if !ac_histograms.is_empty() {
            let ac_result = cluster_histograms(&ac_histograms, 32, false);
            for h in &ac_result.cluster_histograms {
                huffman_total += h.estimate_encoding_cost() as usize;
            }
        }

        huffman_total + extra_bits_total + script.len() * SOS_HEADER_BITS
    }
}

/// Estimate encoded sizes for all candidate scans (non-cached path).
///
/// Returns a vector of estimated sizes (in bits) for each candidate scan.
/// Uses Huffman frequency analysis for AC scans and simple category counting
/// for DC scans.
///
/// Prefer [`ScanHistogramCache::estimate_all_scan_sizes_cached`] when multiple
/// estimation passes share the same block data.
#[allow(dead_code)] // Non-cached estimation path; cached version preferred
pub(crate) fn estimate_all_scan_sizes(
    scans: &[TrialScan],
    y_blocks: &[[i16; DCT_BLOCK_SIZE]],
    cb_blocks: &[[i16; DCT_BLOCK_SIZE]],
    cr_blocks: &[[i16; DCT_BLOCK_SIZE]],
) -> Vec<usize> {
    let mut counter = FrequencyCounter::new();
    let mut sizes = Vec::with_capacity(scans.len());

    for scan in scans {
        counter.reset();

        let blocks = match scan.component {
            0 => y_blocks,
            1 => cb_blocks,
            2 => cr_blocks,
            _ => &[],
        };

        let estimated = if scan.is_dc() {
            if scan.comps_in_scan > 1 {
                // Multi-component DC: estimate each component separately and sum
                estimate_dc_scan(&mut counter, y_blocks)
                    + estimate_dc_scan(&mut counter, cb_blocks)
                    + estimate_dc_scan(&mut counter, cr_blocks)
            } else {
                estimate_dc_scan(&mut counter, blocks)
            }
        } else if scan.ah == 0 {
            // AC first scan
            estimate_ac_first_scan(&mut counter, blocks, scan.ss, scan.se, scan.al)
        } else {
            // AC refinement scan
            estimate_ac_refinement_scan(blocks, scan.ss, scan.se, scan.ah, scan.al)
        };

        sizes.push(estimated);
    }

    sizes
}

/// Estimate DC scan cost using Huffman frequency analysis.
///
/// Counts DC delta categories (the standard JPEG DC difference encoding)
/// and estimates encoding cost from the resulting Huffman code lengths.
#[allow(dead_code)] // Helper for estimate_all_scan_sizes
fn estimate_dc_scan(counter: &mut FrequencyCounter, blocks: &[[i16; DCT_BLOCK_SIZE]]) -> usize {
    counter.reset();

    if blocks.is_empty() {
        return 0;
    }

    let mut prev_dc = 0i16;

    for block in blocks {
        let dc = block[0];
        let diff = dc.wrapping_sub(prev_dc);
        prev_dc = dc;

        // DC category = number of bits needed to represent the difference
        let category = dc_category(diff);
        counter.count(category);
    }

    // Cost = Huffman table overhead + sum(count × code_length) + extra bits
    // For DC, each symbol also carries `category` extra bits for the actual value
    let huffman_cost = counter.estimate_encoding_cost();
    let extra_bits: f64 = blocks
        .iter()
        .scan(0i16, |prev, block| {
            let diff = block[0].wrapping_sub(*prev);
            *prev = block[0];
            Some(dc_category(diff) as f64)
        })
        .sum();

    (huffman_cost + extra_bits) as usize
}

/// Estimate AC first scan cost (ah=0).
///
/// Counts run/value Huffman symbols for coefficients shifted by `al`,
/// within the spectral range [ss, se]. Properly accumulates EOB runs
/// across blocks (progressive JPEG merges consecutive empty blocks into
/// a single EOB run symbol + extra bits, rather than individual EOBs).
#[allow(dead_code)] // Helper for estimate_all_scan_sizes
fn estimate_ac_first_scan(
    counter: &mut FrequencyCounter,
    blocks: &[[i16; DCT_BLOCK_SIZE]],
    ss: u8,
    se: u8,
    al: u8,
) -> usize {
    counter.reset();

    if blocks.is_empty() {
        return 0;
    }

    let ss = ss as usize;
    let se = se as usize;
    let mut eob_run = 0u32;
    let mut eob_extra_bits = 0usize;

    for block in blocks {
        let mut run = 0u8;
        let mut block_has_nonzero = false;

        for k in ss..=se {
            // Must use unsigned_abs() BEFORE shift to match actual encoder behavior.
            // Signed shift fills with 1-bits, so (-1i16 >> 2) = -1 (non-zero!),
            // but unsigned_abs(-1) >> 2 = 1 >> 2 = 0 (correctly zero).
            let abs_coeff = block[k].unsigned_abs() >> al;

            if abs_coeff == 0 {
                run += 1;
                continue;
            }

            // First non-zero in this block: flush pending EOB run
            if !block_has_nonzero && eob_run > 0 {
                eob_extra_bits += count_eob_run(counter, eob_run);
                eob_run = 0;
            }
            block_has_nonzero = true;

            // Emit ZRL (16 zero run) symbols for long runs
            while run >= 16 {
                counter.count(0xF0); // ZRL symbol
                run -= 16;
            }

            // Encode run/size symbol
            let size = ac_category(abs_coeff);
            let symbol = (run << 4) | size;
            counter.count(symbol);
            run = 0;
        }

        if run > 0 {
            // Trailing zeros in this block → accumulate into EOB run
            eob_run += 1;
            if eob_run >= 32767 {
                eob_extra_bits += count_eob_run(counter, eob_run);
                eob_run = 0;
            }
        }
    }

    // Flush final EOB run
    if eob_run > 0 {
        eob_extra_bits += count_eob_run(counter, eob_run);
    }

    // Extra bits: each non-zero AC coefficient carries `size` extra bits (includes sign)
    let value_extra_bits: f64 = blocks
        .iter()
        .map(|block| {
            let mut bits = 0.0f64;
            for k in ss..=se {
                let abs_coeff = block[k].unsigned_abs() >> al;
                if abs_coeff > 0 {
                    bits += ac_category(abs_coeff) as f64; // value bits include sign
                }
            }
            bits
        })
        .sum();

    (counter.estimate_encoding_cost() + value_extra_bits) as usize + eob_extra_bits
}

/// Estimate AC refinement scan cost (ah > 0).
///
/// In refinement scans, coefficients fall into three categories:
/// 1. Already non-zero from previous pass: contribute 1 refbit each
/// 2. Newly non-zero in this pass: Huffman-coded run/value symbol + 1 sign bit
/// 3. Still zero: part of the run length
///
/// Refbits (1 bit per previously-nonzero coefficient) are NOT Huffman-coded,
/// so we track them separately. EOB runs are accumulated across blocks.
#[allow(dead_code)] // Helper for estimate_all_scan_sizes
fn estimate_ac_refinement_scan(
    blocks: &[[i16; DCT_BLOCK_SIZE]],
    ss: u8,
    se: u8,
    ah: u8,
    al: u8,
) -> usize {
    if blocks.is_empty() {
        return 0;
    }

    let ss = ss as usize;
    let se = se as usize;
    let mut counter = FrequencyCounter::new();
    let mut total_refbits = 0usize;
    let mut eob_run = 0u32;
    let mut eob_extra_bits = 0usize;

    for block in blocks {
        let mut run = 0u8;
        let mut block_has_newly_sig = false;
        let mut block_has_nonzero = false;
        // A position (zero or established) follows the last newly significant one.
        let mut tail = false;

        for k in ss..=se {
            let coeff = block[k];
            let abs_coeff = coeff.unsigned_abs();

            // Check if this coefficient was non-zero in the previous pass
            let prev_nonzero = (abs_coeff >> ah) > 0;
            // Check if this coefficient becomes non-zero in the current pass
            let cur_bit = (abs_coeff >> al) & 1;

            // The tokenizer ends a pending EOB run at a block's first
            // nonzero coefficient, established or newly significant.
            if (prev_nonzero || cur_bit != 0) && !block_has_nonzero {
                block_has_nonzero = true;
                if eob_run > 0 {
                    eob_extra_bits += count_eob_run(&mut counter, eob_run);
                    eob_run = 0;
                }
            }
            if prev_nonzero {
                // Already established: 1 refbit (not Huffman-coded)
                total_refbits += 1;
                tail = true;
            } else if cur_bit != 0 {
                block_has_newly_sig = true;
                tail = false;

                while run >= 16 {
                    counter.count(0xF0); // ZRL
                    run -= 16;
                }
                // Symbol is (run << 4) | 1 for newly-significant coefficients
                let symbol = (run << 4) | 1;
                counter.count(symbol);
                total_refbits += 1; // sign bit
                run = 0;
            } else {
                // Still zero
                run += 1;
                tail = true;
            }
        }

        // EOB if no newly-significant coefficient, or anything after the last
        // one: trailing zeros or correction bits.
        if !block_has_newly_sig || tail {
            eob_run += 1;
            if eob_run >= 32767 {
                eob_extra_bits += count_eob_run(&mut counter, eob_run);
                eob_run = 0;
            }
        }
    }

    // Flush final EOB run
    if eob_run > 0 {
        eob_extra_bits += count_eob_run(&mut counter, eob_run);
    }

    let huffman_cost = counter.estimate_encoding_cost();
    (huffman_cost as usize) + total_refbits + eob_extra_bits
}

/// Per-scan overhead in bits for SOS marker header + byte alignment padding.
///
/// SOS header = 2 (marker) + 2 (length) + 1 (Ns) + 2*Ns (component selectors)
///            + 3 (Ss, Se, Ah|Al) = 10 bytes for 1-component = 80 bits.
/// Plus ~4 bits average for byte alignment at end of scan data.
const SOS_HEADER_BITS: usize = 84;

/// Per-scan overhead used by `estimate_all_scan_sizes()` for individual scan
/// evaluation (where clustering is not applicable).
///
/// This matches the SCAN_OVERHEAD constant in select.rs.
#[allow(dead_code)] // Used by estimate_all_scan_sizes
const SCAN_OVERHEAD_BITS: usize = 150;

/// Estimate the total encoded cost of a complete progressive scan script.
///
/// Uses Huffman histogram clustering to model how the actual encoder shares
/// tables across scans with similar symbol distributions. This eliminates
/// the systematic bias that occurs with per-scan independent estimation:
///
/// - Collects per-scan Huffman histograms
/// - Clusters DC and AC histograms separately (matching encoder behavior)
/// - Computes cost using clustered tables (ONE header per cluster, shared
///   code lengths for all scans in the cluster)
/// - Adds non-Huffman bits (value bits, refbits, EOB extra bits) per scan
/// - Adds SOS header overhead per scan
///
/// Returns the estimated total cost in bits.
#[allow(dead_code)] // Complete script cost estimation (not yet integrated)
pub(crate) fn estimate_script_cost(
    script: &[super::super::config::ProgressiveScan],
    y_blocks: &[[i16; DCT_BLOCK_SIZE]],
    cb_blocks: &[[i16; DCT_BLOCK_SIZE]],
    cr_blocks: &[[i16; DCT_BLOCK_SIZE]],
) -> usize {
    let mut dc_histograms: Vec<FrequencyCounter> = Vec::new();
    let mut ac_histograms: Vec<FrequencyCounter> = Vec::new();
    let mut extra_bits_total: usize = 0;

    for scan in script {
        if scan.ss == 0 && scan.se == 0 {
            // DC scan — one histogram per component in the scan
            for &comp in &scan.components {
                let blocks = match comp {
                    0 => y_blocks,
                    1 => cb_blocks,
                    2 => cr_blocks,
                    _ => continue,
                };
                let (counter, extra) = estimate_dc_scan_detailed(blocks);
                dc_histograms.push(counter);
                extra_bits_total += extra;
            }
        } else if scan.ah == 0 {
            // AC first scan (single component)
            let blocks = match scan.components[0] {
                0 => y_blocks,
                1 => cb_blocks,
                2 => cr_blocks,
                _ => continue,
            };
            let (counter, extra) =
                estimate_ac_first_scan_detailed(blocks, scan.ss, scan.se, scan.al);
            ac_histograms.push(counter);
            extra_bits_total += extra;
        } else {
            // AC refinement scan (single component)
            let blocks = match scan.components[0] {
                0 => y_blocks,
                1 => cb_blocks,
                2 => cr_blocks,
                _ => continue,
            };
            let (counter, extra) =
                estimate_ac_refinement_scan_detailed(blocks, scan.ss, scan.se, scan.ah, scan.al);
            ac_histograms.push(counter);
            extra_bits_total += extra;
        }
    }

    // Cluster DC and AC histograms separately (matching encoder behavior).
    // The clustering algorithm merges histograms with similar symbol distributions
    // into shared tables, reducing DHT overhead.
    let mut huffman_total: usize = 0;

    if !dc_histograms.is_empty() {
        let dc_result = cluster_histograms(&dc_histograms, 4, false);
        for h in &dc_result.cluster_histograms {
            huffman_total += h.estimate_encoding_cost() as usize;
        }
    }

    if !ac_histograms.is_empty() {
        let ac_result = cluster_histograms(&ac_histograms, 32, false);
        for h in &ac_result.cluster_histograms {
            huffman_total += h.estimate_encoding_cost() as usize;
        }
    }

    huffman_total + extra_bits_total + script.len() * SOS_HEADER_BITS
}

// === Detailed estimators for clustering-aware cost computation ===
//
// These return the Huffman histogram and non-Huffman extra bits separately,
// allowing the caller to cluster histograms before computing final costs.

/// Estimate DC scan, returning histogram and extra bits separately.
fn estimate_dc_scan_detailed(blocks: &[[i16; DCT_BLOCK_SIZE]]) -> (FrequencyCounter, usize) {
    let mut counter = FrequencyCounter::new();

    if blocks.is_empty() {
        return (counter, 0);
    }

    let mut prev_dc = 0i16;
    let mut extra_bits: usize = 0;

    for block in blocks {
        let dc = block[0];
        let diff = dc.wrapping_sub(prev_dc);
        prev_dc = dc;

        let category = dc_category(diff);
        counter.count(category);
        extra_bits += category as usize;
    }

    (counter, extra_bits)
}

/// Estimate AC first scan (ah=0), returning histogram and extra bits separately.
fn estimate_ac_first_scan_detailed(
    blocks: &[[i16; DCT_BLOCK_SIZE]],
    ss: u8,
    se: u8,
    al: u8,
) -> (FrequencyCounter, usize) {
    let mut counter = FrequencyCounter::new();

    if blocks.is_empty() {
        return (counter, 0);
    }

    let ss = ss as usize;
    let se = se as usize;
    let mut eob_run = 0u32;
    let mut eob_extra_bits = 0usize;

    for block in blocks {
        let mut run = 0u8;
        let mut block_has_nonzero = false;

        for k in ss..=se {
            // Must use unsigned_abs() BEFORE shift to match actual encoder behavior.
            let abs_coeff = block[k].unsigned_abs() >> al;

            if abs_coeff == 0 {
                run += 1;
                continue;
            }

            if !block_has_nonzero && eob_run > 0 {
                eob_extra_bits += count_eob_run(&mut counter, eob_run);
                eob_run = 0;
            }
            block_has_nonzero = true;

            while run >= 16 {
                counter.count(0xF0);
                run -= 16;
            }

            let size = ac_category(abs_coeff);
            let symbol = (run << 4) | size;
            counter.count(symbol);
            run = 0;
        }

        if run > 0 {
            eob_run += 1;
            if eob_run >= 32767 {
                eob_extra_bits += count_eob_run(&mut counter, eob_run);
                eob_run = 0;
            }
        }
    }

    if eob_run > 0 {
        eob_extra_bits += count_eob_run(&mut counter, eob_run);
    }

    // Value extra bits: each non-zero AC coefficient carries `size` bits (includes sign)
    let value_extra_bits: usize = blocks
        .iter()
        .map(|block| {
            let mut bits = 0usize;
            for k in ss..=se {
                let abs_coeff = block[k].unsigned_abs() >> al;
                if abs_coeff > 0 {
                    bits += ac_category(abs_coeff) as usize;
                }
            }
            bits
        })
        .sum();

    (counter, value_extra_bits + eob_extra_bits)
}

/// Estimate AC refinement scan (ah > 0), returning histogram and extra bits separately.
fn estimate_ac_refinement_scan_detailed(
    blocks: &[[i16; DCT_BLOCK_SIZE]],
    ss: u8,
    se: u8,
    ah: u8,
    al: u8,
) -> (FrequencyCounter, usize) {
    let mut counter = FrequencyCounter::new();

    if blocks.is_empty() {
        return (counter, 0);
    }

    let ss = ss as usize;
    let se = se as usize;
    let mut total_refbits = 0usize;
    let mut eob_run = 0u32;
    let mut eob_extra_bits = 0usize;

    for block in blocks {
        let mut run = 0u8;
        let mut block_has_newly_sig = false;
        let mut block_has_nonzero = false;
        // A position (zero or established) follows the last newly significant one.
        let mut tail = false;

        for k in ss..=se {
            let coeff = block[k];
            let abs_coeff = coeff.unsigned_abs();
            let prev_nonzero = (abs_coeff >> ah) > 0;
            let cur_bit = (abs_coeff >> al) & 1;

            if (prev_nonzero || cur_bit != 0) && !block_has_nonzero {
                block_has_nonzero = true;
                if eob_run > 0 {
                    eob_extra_bits += count_eob_run(&mut counter, eob_run);
                    eob_run = 0;
                }
            }
            if prev_nonzero {
                total_refbits += 1;
                tail = true;
            } else if cur_bit != 0 {
                block_has_newly_sig = true;
                tail = false;

                while run >= 16 {
                    counter.count(0xF0);
                    run -= 16;
                }
                let symbol = (run << 4) | 1;
                counter.count(symbol);
                total_refbits += 1; // sign bit
                run = 0;
            } else {
                run += 1;
                tail = true;
            }
        }

        if !block_has_newly_sig || tail {
            eob_run += 1;
            if eob_run >= 32767 {
                eob_extra_bits += count_eob_run(&mut counter, eob_run);
                eob_run = 0;
            }
        }
    }

    if eob_run > 0 {
        eob_extra_bits += count_eob_run(&mut counter, eob_run);
    }

    (counter, total_refbits + eob_extra_bits)
}

/// [`estimate_ac_first_scan_detailed`] (`ah == 0`) or
/// [`estimate_ac_refinement_scan_detailed`] (`ah == al + 1`) from the masks,
/// for `1 <= ss <= se <= 63` and `ah, al < MASK_LEVELS`.
fn ac_scan_masked(
    blocks: &[[i16; DCT_BLOCK_SIZE]],
    masks: &Masks,
    ss: u8,
    se: u8,
    ah: u8,
    al: u8,
) -> (FrequencyCounter, usize) {
    let mut counter = FrequencyCounter::new();
    let band = (u64::MAX >> (63 - se)) & (u64::MAX << ss);
    let mut extra_bits = 0usize;
    let mut eob_run = 0u32;

    for (b, block) in blocks.iter().enumerate() {
        let nonzero = masks[al as usize][b] & band;
        // Coefficients that get a run/size symbol in this scan. In a
        // refinement scan those already nonzero at `ah` only send a
        // correction bit and do not count toward runs.
        let mut coded = nonzero;
        if ah > 0 {
            let established = masks[ah as usize][b] & band;
            extra_bits += established.count_ones() as usize;
            coded &= !established;
        }
        // Zero at `al`: these make up the runs.
        let mut zeros = band & !nonzero;
        let any_coded = coded != 0;
        // Band positions after the last coded coefficient: trailing zeros, or
        // a refinement scan's correction bits.
        let tail = band & (u64::MAX << (63 - coded.leading_zeros().min(63)) << 1);
        // The tokenizer ends a pending EOB run at a block's first nonzero
        // coefficient (coded, or established in a refinement scan).
        if nonzero != 0 && eob_run > 0 {
            extra_bits += count_eob_run(&mut counter, eob_run);
            eob_run = 0;
        }
        while coded != 0 {
            let k = coded.trailing_zeros();
            let below = (1u64 << k) - 1;
            let mut run = (zeros & below).count_ones();
            zeros &= !below;
            while run >= 16 {
                counter.count(0xF0);
                run -= 16;
            }
            // Value bits, or a refinement scan's sign bit.
            let size = if ah == 0 {
                ac_category(block[k as usize].unsigned_abs()) - al
            } else {
                1
            };
            counter.count(((run as u8) << 4) | size);
            extra_bits += size as usize;
            coded &= coded - 1;
        }
        // EOB if nothing was coded or anything follows the last coded one.
        if !any_coded || tail != 0 {
            eob_run += 1;
            if eob_run >= 32767 {
                extra_bits += count_eob_run(&mut counter, eob_run);
                eob_run = 0;
            }
        }
    }
    if eob_run > 0 {
        extra_bits += count_eob_run(&mut counter, eob_run);
    }
    (counter, extra_bits)
}

/// Count an EOB run into the frequency counter.
///
/// Progressive JPEG encodes consecutive end-of-block markers as:
/// - n=1: symbol 0x00, 0 extra bits
/// - n=2-3: symbol 0x10, 1 extra bit
/// - n=4-7: symbol 0x20, 2 extra bits
/// - n=2^k .. 2^(k+1)-1: symbol (k<<4), k extra bits
///
/// Returns the number of extra bits for this run.
fn count_eob_run(counter: &mut FrequencyCounter, n: u32) -> usize {
    debug_assert!(n > 0);
    // category = floor(log2(n))
    let category = 31 - n.leading_zeros();
    let symbol = (category as u8) << 4;
    counter.count(symbol);
    category as usize
}

/// Compute the DC category (number of bits) for a DC difference value.
#[inline]
fn dc_category(diff: i16) -> u8 {
    if diff == 0 {
        return 0;
    }
    let abs_diff = diff.unsigned_abs();
    16 - abs_diff.leading_zeros() as u8
}

/// Compute the AC category (number of bits) for an absolute AC coefficient.
#[inline]
fn ac_category(abs_val: u16) -> u8 {
    if abs_val == 0 {
        return 0;
    }
    16 - abs_val.leading_zeros() as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::scan_optimize::ScanSearchConfig;
    use crate::encode::scan_optimize::generate::generate_search_scans;

    #[test]
    fn test_dc_category() {
        assert_eq!(dc_category(0), 0);
        assert_eq!(dc_category(1), 1);
        assert_eq!(dc_category(-1), 1);
        assert_eq!(dc_category(2), 2);
        assert_eq!(dc_category(3), 2);
        assert_eq!(dc_category(4), 3);
        assert_eq!(dc_category(7), 3);
        assert_eq!(dc_category(-7), 3);
        assert_eq!(dc_category(255), 8);
    }

    #[test]
    fn test_ac_category() {
        assert_eq!(ac_category(0), 0);
        assert_eq!(ac_category(1), 1);
        assert_eq!(ac_category(2), 2);
        assert_eq!(ac_category(3), 2);
        assert_eq!(ac_category(255), 8);
        assert_eq!(ac_category(1023), 10);
    }

    #[test]
    fn test_eob_run_encoding() {
        let mut counter = FrequencyCounter::new();

        // n=1: symbol 0x00, 0 extra bits
        assert_eq!(count_eob_run(&mut counter, 1), 0);

        // n=2: symbol 0x10, 1 extra bit
        counter.reset();
        assert_eq!(count_eob_run(&mut counter, 2), 1);

        // n=4: symbol 0x20, 2 extra bits
        counter.reset();
        assert_eq!(count_eob_run(&mut counter, 4), 2);

        // n=100: symbol 0x60 (category 6), 6 extra bits
        counter.reset();
        assert_eq!(count_eob_run(&mut counter, 100), 6);

        // n=32767: symbol 0xe0 (category 14), 14 extra bits
        counter.reset();
        assert_eq!(count_eob_run(&mut counter, 32767), 14);
    }

    #[test]
    fn test_eob_runs_cheaper_than_individual() {
        // 1000 all-zero blocks: EOB run should be much cheaper than 1000 individual EOBs
        let zero_blocks = vec![[0i16; 64]; 1000];

        // Estimate with EOB runs (current implementation)
        let mut counter = FrequencyCounter::new();
        let cost_with_runs = estimate_ac_first_scan(&mut counter, &zero_blocks, 1, 63, 0);

        // The cost should be very small: just one EOB run symbol + extra bits
        // For 1000 blocks: category = floor(log2(1000)) = 9, so symbol 0x90, 9 extra bits
        // Huffman table overhead ~200 bits + 1 symbol code + 9 extra bits
        assert!(
            cost_with_runs < 300,
            "1000 zero-block EOB run should be very cheap, got {}",
            cost_with_runs
        );
    }

    #[test]
    fn test_estimate_zero_blocks() {
        let config = ScanSearchConfig::default();
        let scans = generate_search_scans(3, &config);
        let zero_blocks = vec![[0i16; 64]; 100];

        let sizes = estimate_all_scan_sizes(&scans, &zero_blocks, &zero_blocks, &zero_blocks);

        assert_eq!(sizes.len(), 64);
        // All sizes should be non-negative (some may be 0 for degenerate cases)
        for (i, &size) in sizes.iter().enumerate() {
            // DC scans with zero blocks should still have some overhead
            assert!(
                size < 1_000_000,
                "Scan {} has unreasonably large size: {}",
                i,
                size
            );
        }
    }

    #[test]
    fn test_estimate_produces_valid_sizes() {
        let config = ScanSearchConfig::default();
        let scans = generate_search_scans(3, &config);

        // Create blocks with some realistic-ish data
        let mut y_blocks = vec![[0i16; 64]; 64];
        let mut cb_blocks = vec![[0i16; 64]; 64];
        let cr_blocks = vec![[0i16; 64]; 64];

        for (i, block) in y_blocks.iter_mut().enumerate() {
            block[0] = (i as i16) * 10; // DC values
            block[1] = 5; // Some AC
            block[2] = -3;
            if i % 4 == 0 {
                block[10] = 2;
                block[20] = -1;
            }
        }
        for (i, block) in cb_blocks.iter_mut().enumerate() {
            block[0] = (i as i16) * 5;
            block[1] = 2;
        }

        let sizes = estimate_all_scan_sizes(&scans, &y_blocks, &cb_blocks, &cr_blocks);

        assert_eq!(sizes.len(), 64);

        // DC scan (index 0) should have some cost
        assert!(sizes[0] > 0, "DC scan should have non-zero cost");

        // AC scans for populated Y blocks should have significant cost
        assert!(sizes[1] > 0, "Y AC 1-8 should have non-zero cost with data");
    }

    #[test]
    fn test_dc_scan_monotonic_with_more_blocks() {
        let mut counter = FrequencyCounter::new();

        // More blocks should never produce smaller DC estimate
        let small_blocks = vec![[10i16; 64]; 10];
        let large_blocks = vec![[10i16; 64]; 100];

        let small_cost = estimate_dc_scan(&mut counter, &small_blocks);
        let large_cost = estimate_dc_scan(&mut counter, &large_blocks);

        assert!(
            large_cost >= small_cost,
            "More blocks should cost at least as much: {} < {}",
            large_cost,
            small_cost
        );
    }

    /// The masked estimator matches the per-coefficient estimators on random
    /// blocks plus saturated, isolated high-frequency and empty blocks (past
    /// the 32767 EOB-run flush), and a block already nonzero at every `ah`.
    #[test]
    fn test_masked_matches_per_coefficient() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut rng = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let mut blocks: Vec<[i16; 64]> = (0..500)
            .map(|_| {
                let (density, scale) = (rng(65), [2, 9, 40, 300, 2048][rng(5) as usize]);
                core::array::from_fn(|_| {
                    if rng(64) < density {
                        (rng(scale) as i16) * if rng(2) == 0 { 1 } else { -1 }
                    } else {
                        0
                    }
                })
            })
            .collect();
        blocks.extend([[i16::MIN; 64], [i16::MAX; 64], [0; 64]]);
        blocks.extend([1usize, 17, 33, 63].map(|k| core::array::from_fn(|i| 5 * (i == k) as i16)));
        blocks.extend(core::iter::repeat_n([0i16; 64], 33_000));
        blocks.push([8; 64]);

        let masks = build_masks(&blocks).unwrap();
        let flat = |r: (FrequencyCounter, usize)| {
            (r.1, (0..=255).map(|s| r.0.get_count(s)).collect::<Vec<_>>())
        };
        // The masked estimator matches the per-coefficient ones wherever the
        // masks cover a key, and `compute_histogram` matches them for every
        // key, including `al` and `ah` = MASK_LEVELS, past what the masks cover.
        for (ss, se) in [(1u8, 63u8), (1, 1), (1, 5), (9, 63), (63, 63), (13, 40)] {
            for al in 0..=MASK_LEVELS as u8 {
                let ah = al + 1;
                let first = flat(estimate_ac_first_scan_detailed(&blocks, ss, se, al));
                let refine = flat(estimate_ac_refinement_scan_detailed(
                    &blocks, ss, se, ah, al,
                ));
                let key = format!("({ss}, {se}, al {al})");
                if (al as usize) < MASK_LEVELS {
                    let masked = ac_scan_masked(&blocks, &masks, ss, se, 0, al);
                    assert_eq!(flat(masked), first, "masked first scan {key}");
                }
                if (ah as usize) < MASK_LEVELS {
                    let masked = ac_scan_masked(&blocks, &masks, ss, se, ah, al);
                    assert_eq!(flat(masked), refine, "masked refinement {key}");
                }
                let routed = compute_histogram((0, ss, se, 0, al), &blocks, &masks);
                assert_eq!(flat(routed), first, "first scan {key}");
                let routed = compute_histogram((0, ss, se, ah, al), &blocks, &masks);
                assert_eq!(flat(routed), refine, "refinement {key}");
            }
        }
    }

    /// Refinement-scan estimates count exactly the symbols and extra bits the
    /// encoder's tokenizer emits: blocks holding only established
    /// coefficients end a pending EOB run, and a block whose last newly
    /// significant coefficient is followed only by correction bits still ends
    /// with EOB.
    #[test]
    fn refinement_estimate_matches_the_tokenizer() {
        use crate::huffman::optimize::ProgressiveTokenBuffer;
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut rng = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let mut blocks: Vec<[i16; 64]> = (0..2000)
            .map(|_| {
                let (density, scale) = (rng(65), [2, 4, 9, 40, 300][rng(5) as usize]);
                core::array::from_fn(|_| {
                    if rng(64) < density {
                        (rng(scale) as i16) * if rng(2) == 0 { 1 } else { -1 }
                    } else {
                        0
                    }
                })
            })
            .collect();
        // Only established coefficients; a newly significant one followed only
        // by established ones; a lone newly significant one at the band end.
        blocks.extend([
            [6i16; 64],
            core::array::from_fn(|i| if i == 1 { 1 } else { 7 }),
        ]);
        blocks.extend([core::array::from_fn(|i| (i == 63) as i16)]);
        blocks.extend(core::iter::repeat_n([0i16; 64], 33_000));
        blocks.push([3; 64]);
        let masks = build_masks(&blocks).unwrap();
        let flat = |r: (FrequencyCounter, usize)| {
            (r.1, (0..=255).map(|s| r.0.get_count(s)).collect::<Vec<_>>())
        };
        for (ss, se) in [(1u8, 63u8), (1, 1), (1, 5), (9, 63), (63, 63), (13, 40)] {
            for ah in 1..=MASK_LEVELS as u8 {
                let al = ah - 1;
                let mut tokens = ProgressiveTokenBuffer::new(1, 2);
                tokens
                    .tokenize_ac_refinement_scan(&blocks, 1, ss, se, ah, al, 0)
                    .unwrap();
                let info = tokens.scan_info.last().unwrap();
                let signs = info
                    .ref_tokens
                    .iter()
                    .filter(|t| t.symbol & 0x0F != 0)
                    .count();
                let eob_bits: usize = info
                    .ref_tokens
                    .iter()
                    .filter(|t| t.symbol & 0x0F == 0 && t.symbol != 0xF0)
                    .map(|t| (t.symbol >> 4) as usize)
                    .sum();
                let counter = tokens.counter(1).unwrap();
                let tokenized = (
                    info.refbits.len() + signs + eob_bits,
                    (0..=255).map(|s| counter.get_count(s)).collect::<Vec<_>>(),
                );
                let key = format!("({ss}, {se}, ah {ah})");
                let detailed = estimate_ac_refinement_scan_detailed(&blocks, ss, se, ah, al);
                assert_eq!(flat(detailed), tokenized, "per-coefficient {key}");
                let (counter, extra) =
                    estimate_ac_refinement_scan_detailed(&blocks, ss, se, ah, al);
                assert_eq!(
                    estimate_ac_refinement_scan(&blocks, ss, se, ah, al),
                    counter.estimate_encoding_cost() as usize + extra,
                    "plain {key}"
                );
                if (ah as usize) < MASK_LEVELS {
                    let masked = ac_scan_masked(&blocks, &masks, ss, se, ah, al);
                    assert_eq!(flat(masked), tokenized, "masked {key}");
                }
            }
        }
    }

    #[test]
    fn test_refinement_has_refbits() {
        // Blocks with non-zero coefficients at ah level should produce refbits
        let mut blocks = vec![[0i16; 64]; 10];
        for block in blocks.iter_mut() {
            // Coefficient with bit 1 set (will be non-zero at ah=1)
            block[1] = 2; // binary 10, so at ah=1 this is non-zero
            block[2] = 3; // binary 11, non-zero at both levels
        }

        let cost = estimate_ac_refinement_scan(&blocks, 1, 63, 1, 0);
        assert!(cost > 0, "Refinement scan should have non-zero cost");
    }
}
