//! Progressive JPEG tokenization buffer.
//!
//! This module provides `ProgressiveTokenBuffer` for two-pass progressive
//! JPEG encoding with optimized Huffman tables.

// Dead-code analysis note: several items here are reachable only through
// the `__test-utils` pub surface (benches, examples, debugging tools) or
// through target-dependent SIMD dispatch tiers, so the default build
// cannot see their consumers. Suppress dead-code noise for the default
// build; keep the crate warning-clean so REAL warnings stay visible.
#![cfg_attr(not(feature = "__test-utils"), allow(dead_code))]

use crate::error::Result;
use tinyvec::ArrayVec;

use super::cluster::cluster_histograms;
use super::frequency::{FrequencyCounter, HuffmanTableSet, OptimizedTable};
use super::tokens::{RefToken, ScanTokenInfo, Token};

/// Builds two 64-bit coefficient masks for progressive AC refinement tokenization.
///
/// Returns `(any_nz_mask, was_nz_mask)` where bit k corresponds to coefficient k:
/// - `any_nz_mask` bit k = 1 iff `abs(coeffs[k]) >> al != 0` (visible at current precision)
/// - `was_nz_mask` bit k = 1 iff `abs(coeffs[k]) >> ah != 0` (previously coded)
///
/// The returned masks are NOT restricted to the [ss, se] range — callers mask
/// the bits they care about. For AC refinement, `al = ah - 1` so
/// `newly_nonzero = any_nz & !was_nz`.
///
/// Dispatches to v3/neon/wasm128/scalar via magetypes + `incant!`.
#[inline]
fn build_refine_masks(coeffs: &[i16; 64], ah: u8, al: u8) -> (u64, u64) {
    // Caller validates ah/al: JPEG limits them to 13. Our thresholds are
    // `1 << ah` and `1 << al`; both must fit in i16 (max 32767), so ah <= 14.
    debug_assert!(ah <= 14 && al <= 14);
    refine_mask_dispatch::build(coeffs, ah, al)
}

/// Nested module isolates the magetypes macro's `Token` generic parameter
/// from this file's `super::tokens::Token` import, which is an unrelated enum.
mod refine_mask_dispatch {
    use archmage::prelude::*;
    use magetypes::simd::generic::i16x8 as GenericI16x8;

    #[inline]
    pub(super) fn build(coeffs: &[i16; 64], ah: u8, al: u8) -> (u64, u64) {
        incant!(mage_build_refine_masks(coeffs, ah, al))
    }

    /// 8 coefficients per iteration via `i16x8`. Uses 128-bit lanes (not `i16x16`)
    /// because `i16x16::bitmask()` has lane-crossing issues with `_mm256_packs_epi16`.
    /// Same rationale as `encode::blocks::build_nonzero_mask`.
    #[magetypes(v3, neon, wasm128, scalar)]
    #[inline(always)]
    fn mage_build_refine_masks(token: Token, coeffs: &[i16; 64], ah: u8, al: u8) -> (u64, u64) {
        #[allow(non_camel_case_types)]
        type i16x8 = GenericI16x8<Token>;

        let thresh_al = i16x8::splat_t(token, 1i16 << al);
        let thresh_ah = i16x8::splat_t(token, 1i16 << ah);

        let mut any_nz_mask: u64 = 0;
        let mut was_nz_mask: u64 = 0;

        for chunk in 0..8 {
            let start = chunk * 8;
            let v = i16x8::load_t(token, coeffs[start..start + 8].try_into().unwrap());
            let absv = v.abs();
            let any_nz = absv.simd_ge(thresh_al);
            let was_nz = absv.simd_ge(thresh_ah);
            any_nz_mask |= (any_nz.bitmask() as u64) << start;
            was_nz_mask |= (was_nz.bitmask() as u64) << start;
        }

        (any_nz_mask, was_nz_mask)
    }
}

/// Buffer for all tokens across all progressive scans.
///
/// This implements the C++ jpegli two-pass approach:
/// 1. Tokenize all scans, collecting symbols without encoding
/// 2. Build histograms from actual token usage
/// 3. Optionally cluster similar histograms
/// 4. Generate optimized Huffman tables
/// 5. Replay tokens with optimized tables
#[derive(Clone, Debug)]
pub struct ProgressiveTokenBuffer {
    /// Main token storage for DC and AC first scans
    pub tokens: Vec<Token>,
    /// Per-scan metadata and tokens
    pub scan_info: Vec<ScanTokenInfo>,
    /// Frequency counters per context
    pub counters: Vec<FrequencyCounter>,
    /// Number of contexts (DC components + AC scans)
    pub num_contexts: usize,
    /// DC predictors per component (for tokenization)
    dc_pred: Vec<i16>,
    /// Count symbols and refinement bits across all scans without storing
    /// tokens, refinement bits, EOB runs, or restart positions.
    count_only: bool,
}

impl ProgressiveTokenBuffer {
    /// Creates a new buffer for progressive tokenization.
    ///
    /// # Arguments
    /// * `num_components` - Number of color components (1 for gray, 3 for color)
    /// * `num_scans` - Number of progressive scans
    ///
    /// Context mapping:
    /// - DC contexts: 0..num_components
    /// - AC contexts: num_components..num_components + num_ac_scans
    pub fn new(num_components: usize, num_scans: usize) -> Self {
        // Estimate contexts: DC (one per component) + AC (one per scan with Se > 0)
        // We'll allocate generously and track actual usage
        let num_contexts = num_components + num_scans;
        Self {
            tokens: Vec::new(),
            scan_info: Vec::with_capacity(num_scans),
            counters: vec![FrequencyCounter::new(); num_contexts],
            num_contexts,
            dc_pred: vec![0; num_components],
            count_only: false,
        }
    }

    /// A buffer that counts symbols and refinement bits across all scans
    /// without storing their tokens, for pricing a scan script that will not
    /// be emitted.
    pub(crate) fn counting(num_components: usize, num_scans: usize) -> Self {
        Self {
            count_only: true,
            ..Self::new(num_components, num_scans)
        }
    }

    /// Creates a buffer with pre-estimated capacity.
    pub fn with_capacity(num_components: usize, num_scans: usize, estimated_tokens: usize) -> Self {
        let mut buf = Self::new(num_components, num_scans);
        buf.tokens.reserve(estimated_tokens);
        buf
    }

    /// Returns the number of tokens in the main buffer.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns true if the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Resets DC predictors (call at start of each scan or restart interval).
    pub fn reset_dc_pred(&mut self) {
        self.dc_pred.fill(0);
    }

    /// Merges a single-scan `ProgressiveTokenBuffer` into `self` in scan order.
    #[cfg(feature = "parallel")]
    pub(crate) fn merge_scan(&mut self, mut other: ProgressiveTokenBuffer) {
        let base_offset = self.tokens.len();
        self.tokens.append(&mut other.tokens);
        for mut info in other.scan_info {
            info.token_offset += base_offset;
            self.scan_info.push(info);
        }
        for (dst, src) in self.counters.iter_mut().zip(other.counters.iter()) {
            dst.add(src);
        }
    }

    /// Gets the current DC predictor for a component.
    pub fn dc_pred(&self, component: usize) -> i16 {
        self.dc_pred.get(component).copied().unwrap_or(0)
    }

    /// Updates the DC predictor for a component.
    pub fn set_dc_pred(&mut self, component: usize, value: i16) {
        if component < self.dc_pred.len() {
            self.dc_pred[component] = value;
        }
    }

    /// Adds a token to the main buffer and updates the frequency counter.
    #[inline]
    pub fn push(&mut self, token: Token) {
        if (token.context as usize) < self.counters.len() {
            self.counters[token.context as usize].count(token.symbol);
        }
        if !self.count_only {
            self.tokens.push(token);
        }
    }

    /// Adds a refinement token to the current scan.
    #[inline]
    pub fn push_ref(&mut self, token: RefToken) {
        if let Some(info) = self.scan_info.last_mut() {
            // Count the symbol for Huffman table building
            // - EOB symbols: 0x00, 0x10, 0x20, ... (high nibble = bits needed for run)
            // - Newly-nonzero: 0x01/0x03, 0x11/0x13, ... (high nibble = run, low nibble = 1 or 3)
            // - ZRL: 0xF0
            // For AC refinement, mask with 0xFD (253) to merge positive/negative
            // symbols together for histogram building, matching C++ behavior.
            // Only mask category 1 symbols (low nibble == 1 or 3), not EOB or ZRL.
            let context = info.context as usize;
            if context < self.counters.len() {
                // Mask only if this is a newly-nonzero symbol (category 1)
                let low_nibble = token.symbol & 0x0F;
                let masked_symbol = if low_nibble == 1 || low_nibble == 3 {
                    token.symbol & 253 // Clear sign bit
                } else {
                    token.symbol
                };
                self.counters[context].count(masked_symbol);
            }
            if !self.count_only {
                info.ref_tokens.push(token);
            }
        }
    }

    /// Adds a refinement bit (0 or 1) to the current scan.
    #[inline]
    pub fn push_refbit(&mut self, bit: u8) {
        if let Some(info) = self.scan_info.last_mut() {
            info.refbit_count += 1;
            if !self.count_only {
                info.refbits.push(bit & 1);
            }
        }
    }

    /// Starts a new scan.
    pub fn start_scan(&mut self, context: u8, ss: u8, se: u8, ah: u8, al: u8) {
        let mut info = ScanTokenInfo::new(context, ss, se, ah, al);
        info.count_only = self.count_only;
        info.token_offset = self.tokens.len();
        self.scan_info.push(info);
    }

    /// Starts a new AC refinement scan with pre-allocated capacity.
    ///
    /// Uses fallible allocation for the internal vectors based on block count.
    /// In `count_only` mode, skips pre-allocating token/refbit/eobrun storage.
    pub fn start_scan_for_refinement(
        &mut self,
        context: u8,
        ss: u8,
        se: u8,
        ah: u8,
        al: u8,
        num_blocks: usize,
    ) -> Result<()> {
        let mut info = if self.count_only {
            ScanTokenInfo::new(context, ss, se, ah, al)
        } else {
            ScanTokenInfo::with_capacity_refinement(context, ss, se, ah, al, num_blocks)?
        };
        info.count_only = self.count_only;
        info.token_offset = self.tokens.len();
        self.scan_info.push(info);
        Ok(())
    }

    /// Finalizes the current scan, recording the token count.
    pub fn end_scan(&mut self) {
        if let Some(info) = self.scan_info.last_mut() {
            info.num_tokens = self.tokens.len() - info.token_offset;
        }
    }

    /// Marks a restart position in the current scan.
    pub fn mark_restart(&mut self) {
        if !self.count_only
            && let Some(info) = self.scan_info.last_mut()
        {
            let pos = if info.is_refinement() {
                info.ref_tokens.len()
            } else {
                self.tokens.len() - info.token_offset
            };
            info.restarts.push(pos);
        }
        self.reset_dc_pred();
    }

    /// Returns the tokens for a specific scan.
    pub fn scan_tokens(&self, scan_index: usize) -> &[Token] {
        debug_assert!(!self.count_only, "scan_tokens called on count_only buffer");
        if let Some(info) = self.scan_info.get(scan_index) {
            let start = info.token_offset;
            let end = start + info.num_tokens;
            &self.tokens[start..end]
        } else {
            &[]
        }
    }

    /// Returns the frequency counter for a context.
    pub fn counter(&self, context: usize) -> Option<&FrequencyCounter> {
        self.counters.get(context)
    }

    /// Clusters histograms and generates optimized Huffman tables.
    ///
    /// This is the main entry point for two-pass progressive encoding optimization.
    ///
    /// # Arguments
    /// * `max_dc_clusters` - Max DC table clusters (typically 2-4)
    /// * `max_ac_clusters` - Max AC table clusters (typically 2-4)
    /// * `num_dc_contexts` - Number of DC contexts (= num_components)
    /// * `force_baseline` - If true, limit to 2 clusters per type for baseline JPEG
    ///
    /// # Returns
    /// - `context_map`: Maps each context to a table index
    /// - `num_dc_tables`: Number of DC tables (for indexing into tables array)
    /// - `tables`: Optimized Huffman tables for each cluster (DC tables first, then AC)
    /// - `ac_slot_ids`: Slot IDs for each AC table (0-3), for on-demand DHT emission
    pub fn generate_optimized_tables(
        &self,
        max_dc_clusters: usize,
        max_ac_clusters: usize,
        num_dc_contexts: usize,
        force_baseline: bool,
    ) -> Result<(Vec<usize>, usize, Vec<OptimizedTable>, Vec<usize>)> {
        // Split into DC and AC histograms
        let dc_histograms: Vec<_> = self.counters[..num_dc_contexts].to_vec();
        let ac_histograms: Vec<_> = self.counters[num_dc_contexts..].to_vec();

        // Cluster DC and AC separately
        let dc_clusters = cluster_histograms(&dc_histograms, max_dc_clusters, force_baseline);
        let ac_clusters = cluster_histograms(&ac_histograms, max_ac_clusters, force_baseline);

        // Build context map
        let mut context_map = Vec::with_capacity(self.num_contexts);

        // DC contexts map to clusters 0..num_dc_clusters
        for ctx in 0..num_dc_contexts {
            context_map.push(dc_clusters.context_map[ctx]);
        }

        // AC contexts map to clusters num_dc_clusters..
        let dc_offset = dc_clusters.num_clusters;
        for ctx in 0..ac_histograms.len() {
            context_map.push(dc_offset + ac_clusters.context_map[ctx]);
        }

        // Generate tables from clustered histograms
        let mut tables = Vec::new();

        // DC tables
        for histo in &dc_clusters.cluster_histograms {
            if histo.is_empty_histogram() {
                // Empty histogram - use a default table
                let mut default = FrequencyCounter::new();
                default.count(0); // At least one symbol
                tables.push(default.generate_table_with_dht()?);
            } else {
                tables.push(histo.generate_table_with_dht()?);
            }
        }

        // AC tables
        for histo in &ac_clusters.cluster_histograms {
            if histo.is_empty_histogram() {
                let mut default = FrequencyCounter::new();
                default.count(0); // At least one symbol (EOB)
                tables.push(default.generate_table_with_dht()?);
            } else {
                tables.push(histo.generate_table_with_dht()?);
            }
        }

        // AC slot IDs for on-demand DHT emission
        let ac_slot_ids = ac_clusters.slot_ids.clone();

        Ok((context_map, dc_clusters.num_clusters, tables, ac_slot_ids))
    }

    /// Generates optimized Huffman tables with explicit luma/chroma grouping.
    ///
    /// This method creates exactly 2 DC tables and 2 AC tables by explicitly
    /// grouping luma (component 0) vs chroma (components 1+) rather than
    /// using automatic clustering. This ensures the table assignment matches
    /// what the replay code expects.
    ///
    /// # Arguments
    /// * `num_dc_contexts` - Number of DC contexts (= num_components)
    ///
    /// # Returns
    /// - `num_dc_tables`: Always 2 (luma + chroma)
    /// - `tables`: [DC luma, DC chroma, AC luma, AC chroma]
    pub fn generate_luma_chroma_tables(
        &self,
        num_dc_contexts: usize,
    ) -> Result<(usize, Vec<OptimizedTable>)> {
        let mut tables = Vec::with_capacity(4);

        // DC tables: luma = context 0, chroma = contexts 1+
        let dc_luma = &self.counters[0];
        let mut dc_chroma = FrequencyCounter::new();
        for ctx in 1..num_dc_contexts {
            dc_chroma.add(&self.counters[ctx]);
        }

        // Generate DC luma table
        if dc_luma.is_empty_histogram() {
            let mut default = FrequencyCounter::new();
            default.count(0);
            tables.push(default.generate_table_with_dht()?);
        } else {
            tables.push(dc_luma.generate_table_with_dht()?);
        }

        // Generate DC chroma table
        if dc_chroma.is_empty_histogram() {
            tables.push(tables[0].clone()); // Use luma table as fallback
        } else {
            tables.push(dc_chroma.generate_table_with_dht()?);
        }

        // AC tables: need to identify which contexts are luma vs chroma
        // AC contexts start at num_dc_contexts
        //
        // Context assignment: context = num_components + component_index
        // This ensures consistent table assignment regardless of scan order:
        // - AC Y (component 0): context = 3 + 0 = 3 → counters[3] = ac_histograms[0]
        // - AC Cb (component 1): context = 3 + 1 = 4 → counters[4] = ac_histograms[1]
        // - AC Cr (component 2): context = 3 + 2 = 5 → counters[5] = ac_histograms[2]

        let ac_start = num_dc_contexts;
        let ac_histograms = &self.counters[ac_start..];

        // AC luma = component 0 = context num_dc_contexts = ac_histograms[0]
        let ac_luma_idx = 0;
        let ac_luma = if ac_luma_idx < ac_histograms.len() {
            &ac_histograms[ac_luma_idx]
        } else {
            // Fallback for grayscale - should not happen
            &self.counters[0]
        };

        // AC chroma = components 1, 2 = contexts num_dc_contexts+1, num_dc_contexts+2
        let mut ac_chroma = FrequencyCounter::new();
        for idx in 1..ac_histograms.len() {
            ac_chroma.add(&ac_histograms[idx]);
        }

        // Generate AC luma table
        if ac_luma.is_empty_histogram() {
            let mut default = FrequencyCounter::new();
            default.count(0); // EOB
            tables.push(default.generate_table_with_dht()?);
        } else {
            tables.push(ac_luma.generate_table_with_dht()?);
        }

        // Generate AC chroma table
        if ac_chroma.is_empty_histogram() {
            tables.push(tables[2].clone()); // Use AC luma as fallback
        } else {
            tables.push(ac_chroma.generate_table_with_dht()?);
        }

        Ok((2, tables)) // Always 2 DC tables
    }

    /// Generates optimized Huffman tables for XYB mode.
    ///
    /// In XYB mode, all components use the same Huffman table (no luma/chroma split).
    /// This function merges all DC contexts and all AC contexts into single tables.
    pub fn generate_xyb_tables(&self, num_dc_contexts: usize) -> Result<HuffmanTableSet> {
        // Merge all DC contexts into one table
        let mut dc_merged = FrequencyCounter::new();
        for ctx in 0..num_dc_contexts {
            dc_merged.add(&self.counters[ctx]);
        }

        // Merge all AC contexts into one table
        let ac_start = num_dc_contexts;
        let mut ac_merged = FrequencyCounter::new();
        for counter in self.counters[ac_start..].iter() {
            ac_merged.add(counter);
        }

        // Generate DC table
        let dc_table = if dc_merged.is_empty_histogram() {
            let mut default = FrequencyCounter::new();
            default.count(0);
            default.generate_table_with_dht()?
        } else {
            dc_merged.generate_table_with_dht()?
        };

        // Generate AC table
        let ac_table = if ac_merged.is_empty_histogram() {
            let mut default = FrequencyCounter::new();
            default.count(0); // EOB
            default.generate_table_with_dht()?
        } else {
            ac_merged.generate_table_with_dht()?
        };

        // XYB uses same table for all components, so luma = chroma
        Ok(HuffmanTableSet {
            dc_luma: dc_table.clone(),
            ac_luma: ac_table.clone(),
            dc_chroma: dc_table,
            ac_chroma: ac_table,
        })
    }

    /// Dumps all tokens to a JSON file for C++ comparison.
    #[cfg(feature = "__debug-tokens")]
    pub fn dump_tokens(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        let mut file = std::fs::File::create(path)?;
        writeln!(file, "[")?;
        for (i, token) in self.tokens.iter().enumerate() {
            let comma = if i + 1 < self.tokens.len() { "," } else { "" };
            writeln!(file, "  {}{}", token.to_debug_json(), comma)?;
        }
        writeln!(file, "]")?;
        Ok(())
    }

    /// Dumps histograms to a JSON file for C++ comparison.
    #[cfg(feature = "__debug-tokens")]
    pub fn dump_histograms(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        let mut file = std::fs::File::create(path)?;
        writeln!(file, "{{")?;
        for (ctx, counter) in self.counters.iter().enumerate() {
            let total = counter.total();
            if total == 0 {
                continue;
            }
            writeln!(file, r#"  "context_{}": {{"#, ctx)?;
            writeln!(file, r#"    "total": {},"#, total)?;
            write!(file, r#"    "counts": ["#)?;
            for (i, count) in (0..256).map(|s| counter.get_count(s as u8)).enumerate() {
                if i > 0 {
                    write!(file, ",")?;
                }
                write!(file, "{}", count)?;
            }
            writeln!(file, "]")?;
            writeln!(file, "  }},")?;
        }
        writeln!(file, "}}")?;
        Ok(())
    }

    // =========================================================================
    // Tokenization Methods
    // =========================================================================

    /// Tokenizes a DC scan (first pass or refinement).
    ///
    /// For interleaved DC scans, blocks should be provided in MCU order:
    /// `[comp0_block0, comp1_block0, comp2_block0, comp0_block1, ...]`
    ///
    /// # Arguments
    /// * `blocks` - Quantized DCT blocks for each component, in MCU order
    /// * `component_indices` - Which components are in this scan (e.g., [0, 1, 2])
    /// * `al` - Successive approximation low bit (0 for first pass)
    /// * `ah` - Successive approximation high bit (0 for first pass)
    pub fn tokenize_dc_scan(
        &mut self,
        blocks: &[&[[i16; 64]]],
        component_indices: &[usize],
        al: u8,
        ah: u8,
        restart_interval: u16,
    ) {
        // Start the scan - DC uses context = component index
        // For interleaved scans, we'll emit tokens for each component
        self.start_scan(0, 0, 0, ah, al);
        self.reset_dc_pred();

        if ah == 0 {
            // First DC scan: encode DC coefficients shifted by al
            self.tokenize_dc_first(blocks, component_indices, al, restart_interval);
        } else {
            // DC refinement: just emit one bit per block
            self.tokenize_dc_refine(blocks, component_indices, al, restart_interval);
        }

        self.end_scan();
    }

    /// Tokenizes DC first scan (ah == 0).
    fn tokenize_dc_first(
        &mut self,
        blocks: &[&[[i16; 64]]],
        component_indices: &[usize],
        al: u8,
        restart_interval: u16,
    ) {
        // Get the number of blocks (all components should have same count for interleaved)
        let num_blocks = blocks.first().map(|b| b.len()).unwrap_or(0);
        let ri = restart_interval as usize;

        // Iterate using zip to ensure matched lengths without bounds checks
        for block_idx in 0..num_blocks {
            // Insert restart boundary: reset DC prediction, mark position.
            // block_idx counts MCUs (1 block per component per MCU).
            if ri > 0 && block_idx > 0 && block_idx % ri == 0 {
                self.mark_restart();
            }

            for (&comp_idx, &comp_blocks) in component_indices.iter().zip(blocks.iter()) {
                // Use get() for block access - gracefully handles mismatched block counts
                if let Some(block) = comp_blocks.get(block_idx) {
                    // Get DC coefficient and shift by al
                    let dc = block[0] >> al;
                    let prev = self.dc_pred(comp_idx);
                    let diff = dc.wrapping_sub(prev);
                    self.set_dc_pred(comp_idx, dc);

                    // Create DC token
                    let token = Token::dc(comp_idx as u8, diff);
                    self.push(token);
                }
            }
        }
    }

    /// Tokenizes DC refinement scan (ah > 0).
    fn tokenize_dc_refine(
        &mut self,
        blocks: &[&[[i16; 64]]],
        component_indices: &[usize],
        al: u8,
        restart_interval: u16,
    ) {
        let num_blocks = blocks.first().map(|b| b.len()).unwrap_or(0);
        let ri = restart_interval as usize;

        // Iterate using zip to ensure matched lengths without bounds checks
        for block_idx in 0..num_blocks {
            // Insert restart boundary.
            if ri > 0 && block_idx > 0 && block_idx % ri == 0 {
                self.mark_restart();
            }

            for (&comp_idx, &comp_blocks) in component_indices.iter().zip(blocks.iter()) {
                // Use get() for block access - gracefully handles mismatched block counts
                if let Some(block) = comp_blocks.get(block_idx) {
                    // For DC refinement, just emit the bit at position al
                    let bit = ((block[0] >> al) & 1) as u8;

                    // DC refinement uses symbol 0 with extra bit
                    let token = Token::new(comp_idx as u8, 0, bit as u16, 1);
                    self.push(token);
                }
            }
        }
    }

    /// Tokenizes an AC first scan (ah == 0).
    ///
    /// IMPORTANT: We must use absolute values for zero-detection to match
    /// the refinement scan's classification. Otherwise, small negative
    /// coefficients like -2 with al=2 would be incorrectly tokenized here
    /// (because (-2) >> 2 = -1 in signed arithmetic) but classified as
    /// "newly-nonzero" in refinement (because abs(-2) >> 2 = 0).
    ///
    /// # Arguments
    /// * `blocks` - Quantized DCT blocks for this component
    /// * `context` - Context ID for this scan (for histogram)
    /// * `ss` - Spectral selection start (1-63)
    /// * `se` - Spectral selection end (1-63, >= ss)
    /// * `al` - Successive approximation low bit
    ///
    /// # Panics
    /// Panics if `ss == 0`, `se > 63`, or `ss > se`.
    pub fn tokenize_ac_first_scan(
        &mut self,
        blocks: &[[i16; 64]],
        context: u8,
        ss: u8,
        se: u8,
        al: u8,
        restart_interval: u16,
    ) {
        // Validate spectral selection bounds (1-63 for AC, ss <= se)
        // This assertion helps the compiler eliminate bounds checks below.
        assert!(
            ss >= 1 && se <= 63 && ss <= se,
            "invalid spectral selection: ss={}, se={}",
            ss,
            se
        );

        self.start_scan(context, ss, se, 0, al);

        let mut eob_run: u16 = 0;
        let ri = restart_interval as usize;

        // Convert ss/se to usize once, with bounds the compiler can prove
        let ss_idx = ss as usize;
        let se_idx = se as usize;

        for (block_idx, block) in blocks.iter().enumerate() {
            // Restart boundary: flush pending EOB run, mark position.
            // Each block is one MCU in a non-interleaved scan.
            if ri > 0 && block_idx > 0 && block_idx % ri == 0 {
                if eob_run > 0 {
                    self.emit_eob_run(context, eob_run);
                    eob_run = 0;
                }
                self.mark_restart();
            }

            // Extract the coefficient slice once per block.
            // Since we validated 1 <= ss <= se <= 63, this is guaranteed in-bounds.
            // The compiler can now eliminate bounds checks in the inner loops.
            let coeffs = &block[ss_idx..=se_idx];

            // Single forward pass: flush any pending EOB run only when we hit the
            // first nonzero coefficient; trailing zeros (or an all-zero block) leave
            // `run > 0` at the end, folding directly into `eob_run`.
            let mut run = 0u8;
            for &coef in coeffs {
                let abs_shifted = coef.unsigned_abs() >> al;
                if abs_shifted == 0 {
                    run += 1;
                } else {
                    if eob_run > 0 {
                        self.emit_eob_run(context, eob_run);
                        eob_run = 0;
                    }
                    while run >= 16 {
                        self.push(Token::new(context, 0xF0, 0, 0));
                        run -= 16;
                    }
                    let shifted_value = if coef < 0 {
                        -(abs_shifted as i16)
                    } else {
                        abs_shifted as i16
                    };
                    self.push(Token::ac(context, run, shifted_value));
                    run = 0;
                }
            }

            if run > 0 {
                eob_run += 1;
                if eob_run == 0x7FFF {
                    self.emit_eob_run(context, eob_run);
                    eob_run = 0;
                }
            }
        }

        // Flush remaining EOB run
        if eob_run > 0 {
            self.emit_eob_run(context, eob_run);
        }

        self.end_scan();
    }

    /// Emits an EOB run token.
    fn emit_eob_run(&mut self, context: u8, run: u16) {
        if run == 0 {
            return;
        }

        // EOB run encoding: symbol = (log2(run) << 4) | extra
        // For run = 1: symbol = 0 (simple EOB)
        // For run = 2-3: symbol = 0x10 | (run - 2)
        // For run = 4-7: symbol = 0x20 | (run - 4)
        // etc.
        if run == 1 {
            let token = Token::new(context, 0x00, 0, 0);
            self.push(token);
        } else {
            let log2 = 15 - run.leading_zeros() as u8;
            let extra_bits = run - (1 << log2);
            let symbol = log2 << 4;
            let token = Token::new(context, symbol, extra_bits, log2);
            self.push(token);
        }
    }

    /// Tokenizes an AC refinement scan (ah > 0).
    ///
    /// This is the most complex tokenization because it must interleave:
    /// - Symbols for newly-nonzero coefficients
    /// - Refinement bits for previously-nonzero coefficients
    ///
    /// # Arguments
    /// * `blocks` - Quantized DCT blocks for this component
    /// * `context` - Context ID for this scan
    /// * `ss` - Spectral selection start (1-63)
    /// * `se` - Spectral selection end (1-63, >= ss)
    /// * `ah` - Successive approximation high bit (previous precision)
    /// * `al` - Successive approximation low bit (current precision)
    ///
    /// # Errors
    /// Returns an error if memory allocation fails.
    pub fn tokenize_ac_refinement_scan(
        &mut self,
        blocks: &[[i16; 64]],
        context: u8,
        ss: u8,
        se: u8,
        ah: u8,
        al: u8,
        restart_interval: u16,
    ) -> Result<()> {
        use crate::error::Error;

        // Validate spectral selection bounds (1-63 for AC, ss <= se)
        // This helps the compiler eliminate bounds checks below.
        if ss == 0 || se > 63 || ss > se {
            return Err(Error::internal(
                "invalid spectral selection for AC refinement",
            ));
        }

        // Pre-allocate scan storage based on block count
        self.start_scan_for_refinement(context, ss, se, ah, al, blocks.len())?;

        let mut eob_run: u16 = 0;
        let ri = restart_interval as usize;

        // Pre-allocate pending_refbits - max 256 before flush
        let mut pending_refbits: Vec<u8> = Vec::new();
        pending_refbits
            .try_reserve(256)
            .map_err(|_| Error::allocation_failed(256, "pending refinement bits"))?;

        // Use stack-allocated ArrayVec for block_refbits - no heap allocation needed.
        // Max refbits per block = se - ss + 1 <= 63 (spectral range 1-63), so 64 is sufficient.
        // ArrayVec is reused with clear() between blocks.
        let mut block_refbits: ArrayVec<[u8; 64]> = ArrayVec::new();

        // Convert ss/se to usize once, with bounds that the compiler can prove
        let ss_idx = ss as usize;
        let se_idx = se as usize;

        // Range mask covers bits [ss_idx, se_idx] inclusive.
        // Used to restrict the SIMD-built masks to the spectral selection range.
        let range_mask: u64 = {
            let lo = ss_idx as u32;
            let hi = se_idx as u32;
            // Set bits lo..=hi. hi < 64 always, lo <= hi.
            let hi_bit = 1u64 << hi;
            // All bits <= hi: (hi_bit << 1) - 1. But hi < 63 always (AC is 1..=63).
            // hi == 63: (hi_bit << 1) overflows. Use mask via arithmetic.
            let upper_inclusive: u64 = if hi == 63 {
                u64::MAX
            } else {
                (hi_bit << 1).wrapping_sub(1)
            };
            let lower_exclusive: u64 = (1u64 << lo) - 1;
            upper_inclusive & !lower_exclusive
        };

        // Hoist this scan's metadata out of `scan_info` for the duration of
        // the block loop: every token/bit append below writes through `info`
        // directly instead of re-acquiring `scan_info.last_mut()` per call.
        // The entry is pushed back before `end_scan`. All fallible setup above
        // is complete, so nothing between the pop and the push-back can bail.
        let mut info = self
            .scan_info
            .pop()
            .expect("start_scan_for_refinement pushed an entry");

        for (block_idx, block) in blocks.iter().enumerate() {
            // Restart boundary: flush pending EOB run + refbits, mark position.
            if ri > 0 && block_idx > 0 && block_idx % ri == 0 {
                if eob_run > 0 || !pending_refbits.is_empty() {
                    Self::emit_eob_run_with_refbits(
                        &mut self.counters,
                        &mut info,
                        eob_run,
                        &pending_refbits,
                    );
                    pending_refbits.clear();
                    eob_run = 0;
                }
                // mark_restart() inlined for the hoisted AC refinement info
                if !info.count_only {
                    info.restarts.push(info.ref_tokens.len());
                }
                self.reset_dc_pred();
            }

            // SIMD pre-pass: build two 64-bit masks over the whole block, then
            // restrict to the [ss, se] range. This replaces two scalar loops
            // (has_content search and rposition) with a single SIMD scan.
            let (any_nz_full, was_nz_full) = build_refine_masks(block, ah, al);
            let any_nz = any_nz_full & range_mask;
            let was_nz = was_nz_full & range_mask;
            // Newly nonzero coefficients: any_nz set but not was_nz.
            // (any_nz is a superset of was_nz by construction — al < ah means
            // abs>>al != 0 implies abs>>ah != 0 only when the coefficient is
            // large enough, so was_nz ⊆ any_nz.)
            let newly_nz = any_nz & !was_nz;

            if any_nz == 0 {
                // All zeros in range — add to EOB run.
                // DON'T flush pending refbits here — they accumulate with the
                // EOB run just like C++ does. Only flush when we hit limits.
                eob_run += 1;

                // Flush if we hit the maximum EOB run OR refbits limit
                if eob_run == 0x7FFF || pending_refbits.len() > 255 {
                    Self::emit_eob_run_with_refbits(
                        &mut self.counters,
                        &mut info,
                        eob_run,
                        &pending_refbits,
                    );
                    pending_refbits.clear();
                    eob_run = 0;
                }
                continue;
            }

            // Emit pending EOB run
            if eob_run > 0 {
                Self::emit_eob_run_with_refbits(
                    &mut self.counters,
                    &mut info,
                    eob_run,
                    &pending_refbits,
                );
                pending_refbits.clear();
                eob_run = 0;
            }

            // Last position with a newly-nonzero coefficient (within range).
            // ZRL must only be emitted BEFORE this position — after it, any
            // ZRL would be followed by EOB, which djpegli rejects (in_zero_run
            // is only cleared by a newly-nonzero symbol, not by EOB).
            let last_newly_nonzero_pos: Option<usize> = if newly_nz != 0 {
                Some(63 - newly_nz.leading_zeros() as usize)
            } else {
                None
            };

            // Iterate only over nonzero positions via trailing_zeros(). For
            // each visited position we know it's either previously-nonzero
            // (was_nz bit set) or newly-nonzero (newly_nz bit set). The
            // implicit `run` between positions is their index gap minus one.
            //
            // Note: `pos` walks across all visited nonzero positions. The
            // positions outside [ss_idx, se_idx] have been masked out already.
            let mut run = 0u8;
            let mut prev_pos: i32 = ss_idx as i32 - 1;
            block_refbits.clear(); // Reuse allocation from previous iteration
            let mut remaining = any_nz;

            while remaining != 0 {
                let pos = remaining.trailing_zeros() as usize;
                remaining &= remaining - 1; // clear lowest set bit

                // Accumulate zero-run from previous visited nonzero (or scan
                // start) up to this position.
                let gap = (pos as i32 - prev_pos - 1) as u8;
                run = run.wrapping_add(gap);
                prev_pos = pos as i32;

                // Emit ZRL tokens BEFORE processing the current coefficient,
                // but only if a newly-nonzero coefficient follows later in
                // this block. Otherwise the ZRL would be followed by EOB,
                // which djpegli rejects (in_zero_run check).
                let may_emit_zrl = last_newly_nonzero_pos.is_some_and(|last_pos| pos <= last_pos);
                while run >= 16 && may_emit_zrl {
                    let ref_token = RefToken::new(0xF0, block_refbits.len() as u8);
                    Self::push_ref_into(&mut self.counters, &mut info, ref_token);
                    info.refbit_count += block_refbits.len();
                    if !info.count_only {
                        info.refbits.extend_from_slice(block_refbits.as_slice());
                    }
                    block_refbits.clear();
                    run -= 16;
                }

                // Classify this nonzero: previously-coded vs newly-nonzero.
                let bit_mask = 1u64 << pos;
                if (was_nz & bit_mask) != 0 {
                    // Previously nonzero — collect refinement bit.
                    let refbit = (block[pos].unsigned_abs() >> al) & 1;
                    block_refbits.push(refbit as u8);
                    continue;
                }

                // Newly nonzero (absval == 1 at current precision).
                let coef = block[pos];
                let symbol = if coef < 0 {
                    (run << 4) | 1 // 0x?1 for negative
                } else {
                    (run << 4) | 3 // 0x?3 for positive
                };
                let ref_token = RefToken::new(symbol, block_refbits.len() as u8);
                Self::push_ref_into(&mut self.counters, &mut info, ref_token);
                info.refbit_count += block_refbits.len();
                if !info.count_only {
                    info.refbits.extend_from_slice(block_refbits.as_slice());
                }
                block_refbits.clear();
                run = 0;
            }

            // Trailing zero run between last visited nonzero and se_idx.
            if prev_pos < se_idx as i32 {
                let trailing = (se_idx as i32 - prev_pos) as u8;
                run = run.wrapping_add(trailing);
            }

            // If we have trailing refbits or trailing zeros, this block ends with EOB.
            // Accumulate refbits with any pending ones from previous EOB blocks.
            if run > 0 || !block_refbits.is_empty() {
                // Check if adding these refbits would exceed the limit
                if pending_refbits.len() + block_refbits.len() > 255 {
                    // Flush current EOB run before starting a new one
                    if eob_run > 0 {
                        Self::emit_eob_run_with_refbits(
                            &mut self.counters,
                            &mut info,
                            eob_run,
                            &pending_refbits,
                        );
                        pending_refbits.clear();
                        eob_run = 0;
                    }
                }
                pending_refbits.extend(&block_refbits);
                eob_run += 1;

                // Also check if we've hit the max run or refbits limit after accumulation
                if eob_run == 0x7FFF || pending_refbits.len() > 255 {
                    Self::emit_eob_run_with_refbits(
                        &mut self.counters,
                        &mut info,
                        eob_run,
                        &pending_refbits,
                    );
                    pending_refbits.clear();
                    eob_run = 0;
                }
            }
        }

        // Flush remaining EOB run
        if eob_run > 0 || !pending_refbits.is_empty() {
            Self::emit_eob_run_with_refbits(
                &mut self.counters,
                &mut info,
                eob_run,
                &pending_refbits,
            );
        }

        if !info.count_only {
            debug_assert_eq!(info.refbit_count, info.refbits.len());
        }

        // Restore the hoisted scan entry before end_scan records num_tokens.
        self.scan_info.push(info);
        self.end_scan();

        // Debug: dump tokens and refbits for comparison with C++
        if std::env::var("DUMP_AC_REFINEMENT").is_ok()
            && let Some(info) = self.scan_info.last()
        {
            eprintln!(
                "=== Rust AC Refinement Scan (Ss={} Se={} Ah={} Al={}) ===",
                ss, se, ah, al
            );
            eprintln!(
                "num_blocks={} num_tokens={} num_refbits={} num_eobruns={}",
                blocks.len(),
                info.ref_tokens.len(),
                info.refbits.len(),
                info.eobruns.len()
            );
            eprintln!("TOKENS:");
            for (i, t) in info.ref_tokens.iter().enumerate().take(100) {
                eprintln!("  [{}] symbol=0x{:02x} refbits={}", i, t.symbol, t.refbits);
            }
            if info.ref_tokens.len() > 100 {
                eprintln!("  ... ({} more tokens)", info.ref_tokens.len() - 100);
            }
            eprintln!("REFBITS:");
            eprint!("  ");
            for (i, &b) in info.refbits.iter().enumerate().take(200) {
                eprint!("{}", b);
                if (i + 1) % 64 == 0 {
                    eprintln!();
                    eprint!("  ");
                }
            }
            eprintln!();
            if info.refbits.len() > 200 {
                eprintln!("  ... ({} more refbits)", info.refbits.len() - 200);
            }
            eprintln!("EOBRUNS:");
            eprint!("  ");
            for &r in info.eobruns.iter().take(50) {
                eprint!("{} ", r);
            }
            eprintln!();
            eprintln!("=== End Rust AC Refinement Scan ===\n");
        }

        Ok(())
    }

    /// Adds a refinement token to `info`, updating the frequency counter.
    ///
    /// `push_ref` with the scan's `ScanTokenInfo` passed in, so a caller that
    /// has hoisted the entry out of `scan_info` does not re-acquire
    /// `scan_info.last_mut()` per token.
    #[inline]
    fn push_ref_into(counters: &mut [FrequencyCounter], info: &mut ScanTokenInfo, token: RefToken) {
        // Same counting/masking contract as push_ref: EOB and ZRL symbols pass
        // through; newly-nonzero category-1 symbols mask the sign bit.
        let context = info.context as usize;
        if context < counters.len() {
            let low_nibble = token.symbol & 0x0F;
            let masked_symbol = if low_nibble == 1 || low_nibble == 3 {
                token.symbol & 253 // Clear sign bit
            } else {
                token.symbol
            };
            counters[context].count(masked_symbol);
        }
        if !info.count_only {
            info.ref_tokens.push(token);
        }
    }

    /// Emits an EOB run token with associated refinement bits into `info`.
    ///
    /// Same behavior as the per-bit version but appends the bit run with a
    /// single `extend_from_slice` — refbit values are already 0/1, so the
    /// `bit & 1` masking `push_refbit` applies is a no-op here.
    fn emit_eob_run_with_refbits(
        counters: &mut [FrequencyCounter],
        info: &mut ScanTokenInfo,
        run: u16,
        refbits: &[u8],
    ) {
        let symbol = if run <= 1 {
            0x00
        } else {
            let log2 = 15 - run.leading_zeros() as u8;
            log2 << 4
        };

        let ref_token = RefToken::new(symbol, refbits.len() as u8);
        Self::push_ref_into(counters, info, ref_token);

        info.refbit_count += refbits.len();
        if !info.count_only {
            // Store the EOB run value if > 1
            if run > 1 {
                info.eobruns.push(run);
            }
            info.refbits.extend_from_slice(refbits);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_progressive_token_buffer_new() {
        let buf = ProgressiveTokenBuffer::new(3, 4);
        assert_eq!(buf.num_contexts, 7); // 3 DC + 4 scans
        assert!(buf.is_empty());
        assert_eq!(buf.len(), 0);
    }

    #[test]
    fn test_progressive_token_buffer_push() {
        let mut buf = ProgressiveTokenBuffer::new(1, 2);

        // Start a DC scan
        buf.start_scan(0, 0, 0, 0, 0);

        // Push a DC token
        let token = Token::dc(0, 100);
        buf.push(token);

        assert_eq!(buf.len(), 1);
        assert_eq!(buf.counter(0).unwrap().total(), 1);

        buf.end_scan();
        assert_eq!(buf.scan_info.len(), 1);
        assert_eq!(buf.scan_info[0].num_tokens, 1);
    }

    #[test]
    fn test_progressive_token_buffer_dc_pred() {
        let mut buf = ProgressiveTokenBuffer::new(3, 1);

        // Initial DC predictors should be 0
        assert_eq!(buf.dc_pred(0), 0);
        assert_eq!(buf.dc_pred(1), 0);
        assert_eq!(buf.dc_pred(2), 0);

        // Update predictor
        buf.set_dc_pred(1, 512);
        assert_eq!(buf.dc_pred(1), 512);

        // Reset
        buf.reset_dc_pred();
        assert_eq!(buf.dc_pred(1), 0);
    }

    #[test]
    fn test_progressive_token_buffer_scan_tokens() {
        let mut buf = ProgressiveTokenBuffer::new(1, 2);

        // First scan
        buf.start_scan(0, 0, 0, 0, 0);
        buf.push(Token::dc(0, 50));
        buf.push(Token::dc(0, 60));
        buf.end_scan();

        // Second scan
        buf.start_scan(1, 1, 63, 0, 0);
        buf.push(Token::ac(1, 0, 10));
        buf.push(Token::ac(1, 2, 5));
        buf.push(Token::ac(1, 0, 0)); // EOB
        buf.end_scan();

        // Check scan tokens
        let scan0 = buf.scan_tokens(0);
        assert_eq!(scan0.len(), 2);

        let scan1 = buf.scan_tokens(1);
        assert_eq!(scan1.len(), 3);
    }

    #[test]
    fn test_progressive_token_buffer_refinement() {
        let mut buf = ProgressiveTokenBuffer::new(1, 2);

        // Start a refinement scan
        buf.start_scan(4, 1, 63, 2, 1);

        // Push refinement tokens
        buf.push_ref(RefToken::new(0x11, 3));
        buf.push_refbit(1);
        buf.push_refbit(0);
        buf.push_refbit(1);

        buf.end_scan();

        // Check refinement data stored correctly
        let info = &buf.scan_info[0];
        assert!(info.is_refinement());
        assert_eq!(info.ref_tokens.len(), 1);
        assert_eq!(info.refbits.len(), 3);
        assert_eq!(info.refbits, vec![1, 0, 1]);
    }

    #[test]
    fn test_progressive_token_buffer_restart() {
        let mut buf = ProgressiveTokenBuffer::new(1, 1);

        buf.start_scan(0, 0, 0, 0, 0);
        buf.set_dc_pred(0, 100);

        buf.push(Token::dc(0, 50));
        buf.mark_restart();

        // DC pred should be reset
        assert_eq!(buf.dc_pred(0), 0);

        // Restart position should be recorded
        assert_eq!(buf.scan_info[0].restarts.len(), 1);
        assert_eq!(buf.scan_info[0].restarts[0], 1); // After 1 token

        buf.push(Token::dc(0, 60));
        buf.end_scan();
    }

    #[test]
    fn test_tokenize_dc_first_single_component() {
        let mut buf = ProgressiveTokenBuffer::new(1, 1);

        // Create test blocks with known DC values
        let blocks: [[i16; 64]; 3] = [
            {
                let mut b = [0i16; 64];
                b[0] = 100;
                b
            },
            {
                let mut b = [0i16; 64];
                b[0] = 120;
                b
            },
            {
                let mut b = [0i16; 64];
                b[0] = 80;
                b
            },
        ];

        let block_refs: &[[i16; 64]] = &blocks;
        buf.tokenize_dc_scan(&[block_refs], &[0], 0, 0, 0);

        // Should have 3 tokens
        assert_eq!(buf.len(), 3);

        // Check differential encoding:
        // Block 0: diff = 100 - 0 = 100
        // Block 1: diff = 120 - 100 = 20
        // Block 2: diff = 80 - 120 = -40
        let tokens: Vec<_> = buf.tokens.iter().collect();

        // First token: diff = 100, category = 7 (needs 7 bits)
        assert_eq!(tokens[0].context, 0);
        assert_eq!(tokens[0].symbol, 7); // category(100) = 7

        // Second token: diff = 20, category = 5
        assert_eq!(tokens[1].symbol, 5); // category(20) = 5

        // Third token: diff = -40, category = 6
        assert_eq!(tokens[2].symbol, 6); // category(-40) = 6
    }

    #[test]
    fn test_tokenize_dc_interleaved() {
        let mut buf = ProgressiveTokenBuffer::new(3, 1);

        // Create blocks for 3 components
        let y_blocks: [[i16; 64]; 2] = [
            {
                let mut b = [0i16; 64];
                b[0] = 512;
                b
            },
            {
                let mut b = [0i16; 64];
                b[0] = 520;
                b
            },
        ];
        let cb_blocks: [[i16; 64]; 2] = [
            {
                let mut b = [0i16; 64];
                b[0] = 0;
                b
            },
            {
                let mut b = [0i16; 64];
                b[0] = 10;
                b
            },
        ];
        let cr_blocks: [[i16; 64]; 2] = [
            {
                let mut b = [0i16; 64];
                b[0] = -5;
                b
            },
            {
                let mut b = [0i16; 64];
                b[0] = 5;
                b
            },
        ];

        let blocks: &[&[[i16; 64]]] = &[&y_blocks, &cb_blocks, &cr_blocks];
        buf.tokenize_dc_scan(blocks, &[0, 1, 2], 0, 0, 0);

        // Should have 6 tokens (2 blocks × 3 components)
        assert_eq!(buf.len(), 6);

        // Check context assignment
        assert_eq!(buf.tokens[0].context, 0); // Y
        assert_eq!(buf.tokens[1].context, 1); // Cb
        assert_eq!(buf.tokens[2].context, 2); // Cr
        assert_eq!(buf.tokens[3].context, 0); // Y
        assert_eq!(buf.tokens[4].context, 1); // Cb
        assert_eq!(buf.tokens[5].context, 2); // Cr
    }

    #[test]
    fn test_tokenize_dc_with_al() {
        let mut buf = ProgressiveTokenBuffer::new(1, 1);

        // Create blocks with DC values that will be shifted
        let blocks: [[i16; 64]; 2] = [
            {
                let mut b = [0i16; 64];
                b[0] = 100;
                b
            }, // 100 >> 1 = 50
            {
                let mut b = [0i16; 64];
                b[0] = 120;
                b
            }, // 120 >> 1 = 60
        ];

        let block_refs: &[[i16; 64]] = &blocks;
        buf.tokenize_dc_scan(&[block_refs], &[0], 1, 0, 0); // al = 1

        // First token: diff = 50 - 0 = 50, category = 6
        assert_eq!(buf.tokens[0].symbol, 6);

        // Second token: diff = 60 - 50 = 10, category = 4
        assert_eq!(buf.tokens[1].symbol, 4);
    }

    #[test]
    fn test_tokenize_ac_first_simple() {
        let mut buf = ProgressiveTokenBuffer::new(1, 2);

        // Create a block with some non-zero AC coefficients
        let mut block = [0i16; 64];
        block[1] = 10; // Position 1
        block[5] = -5; // Position 5
        // Positions 2, 3, 4 are zeros (run of 3)

        let blocks = [block];
        buf.tokenize_ac_first_scan(&blocks, 4, 1, 63, 0, 0);

        // Should have tokens for:
        // - Coef at position 1 (run=0, value=10)
        // - Coef at position 5 (run=3, value=-5)
        // - EOB
        assert!(buf.len() >= 2);

        // First token: run=0, category=4 (for value 10)
        let t0 = &buf.tokens[0];
        assert_eq!(t0.context, 4);
        assert_eq!(t0.symbol, 4); // run=0, cat=4

        // Second token: run=3, category=3 (for value -5)
        let t1 = &buf.tokens[1];
        assert_eq!(t1.symbol, (3 << 4) | 3); // run=3, cat=3
    }

    #[test]
    fn test_tokenize_ac_eob_run() {
        let mut buf = ProgressiveTokenBuffer::new(1, 2);

        // Create multiple empty blocks
        let blocks: Vec<[i16; 64]> = vec![[0i16; 64]; 5];
        buf.tokenize_ac_first_scan(&blocks, 4, 1, 63, 0, 0);

        // Should have one EOB run token for 5 blocks
        assert!(!buf.is_empty());

        // The EOB run encoding for 5:
        // log2(5) = 2, 5 - 4 = 1 -> symbol = 0x20, extra = 1
        let t = &buf.tokens[0];
        assert_eq!(t.symbol, 0x20); // log2(5) << 4 = 2 << 4 = 0x20
        assert_eq!(t.extra_bits, 1); // 5 - 4 = 1
        assert_eq!(t.num_extra, 2); // 2 bits for the run value
    }

    #[test]
    fn test_tokenize_ac_zrl() {
        let mut buf = ProgressiveTokenBuffer::new(1, 2);

        // Create a block with a run > 16
        let mut block = [0i16; 64];
        block[20] = 7; // Position 20, with 19 zeros before (positions 1-19)

        let blocks = [block];
        buf.tokenize_ac_first_scan(&blocks, 4, 1, 63, 0, 0);

        // Should have:
        // - ZRL (16 zeros)
        // - Coefficient (run=3, value=7)
        // - EOB
        assert!(buf.len() >= 2);

        // First token should be ZRL
        assert_eq!(buf.tokens[0].symbol, 0xF0);

        // Second token: run=3, category=3
        assert_eq!(buf.tokens[1].symbol, (3 << 4) | 3);
    }

    #[test]
    fn test_counting_buffer_ac_refinement_matches_full_without_allocating_storage() {
        // Construct blocks exercising established nonzero coeffs, newly nonzero
        // +/- coeffs, ZRL (0xF0), EOB runs, and restart boundaries at Ah=2, Al=1
        // (total 515 refinement bits across the scan).
        let mut blocks = Vec::new();
        // 1. Mixed newly-nonzero (+/-) + ZRL + established nonzero (2 refbits)
        let mut b_zrl = [0i16; 64];
        b_zrl[1] = 6; // established (6 >> 2 != 0)
        b_zrl[20] = 2; // newly nonzero + (2 >> 1 == 1, 2 >> 2 == 0)
        b_zrl[40] = -2; // newly nonzero -
        b_zrl[45] = 10; // established trailing
        blocks.push(b_zrl);

        // 2. Sixteen blocks with 32 established nonzero coeffs each (512 refbits)
        let mut b_est = [0i16; 64];
        for k in 1..=32 {
            b_est[k] = if k % 2 == 0 { 6 } else { -4 };
        }
        for _ in 0..16 {
            blocks.push(b_est);
        }

        // 3. Empty blocks for EOB run
        for _ in 0..12 {
            blocks.push([0i16; 64]);
        }

        // 4. Another newly-nonzero block after EOB run and restart boundary (1 refbit)
        let mut b_tail = [0i16; 64];
        b_tail[3] = -2;
        b_tail[25] = 2;
        b_tail[63] = 8;
        blocks.push(b_tail);

        for restart_interval in [0u16, 7u16] {
            let mut full = ProgressiveTokenBuffer::new(1, 2);
            let mut counting = ProgressiveTokenBuffer::counting(1, 2);

            full.tokenize_ac_refinement_scan(&blocks, 1, 1, 63, 2, 1, restart_interval)
                .unwrap();
            counting
                .tokenize_ac_refinement_scan(&blocks, 1, 1, 63, 2, 1, restart_interval)
                .unwrap();

            let full_counter = full.counter(1).unwrap();
            let count_counter = counting.counter(1).unwrap();
            for sym in 0..=255u8 {
                assert_eq!(
                    count_counter.get_count(sym),
                    full_counter.get_count(sym),
                    "symbol {sym:#04x} mismatch (ri={restart_interval})"
                );
            }

            let full_info = &full.scan_info[0];
            let count_info = &counting.scan_info[0];
            assert_eq!(full_info.refbits.len(), 515);
            assert_eq!(full_info.refbit_count(), 515);
            assert_eq!(count_info.refbit_count(), 515);

            // Counting buffer must leave all refinement storage unallocated
            assert!(count_info.ref_tokens.is_empty());
            assert_eq!(count_info.ref_tokens.capacity(), 0);
            assert!(count_info.refbits.is_empty());
            assert_eq!(count_info.refbits.capacity(), 0);
            assert!(count_info.eobruns.is_empty());
            assert_eq!(count_info.eobruns.capacity(), 0);
            assert!(count_info.restarts.is_empty());
            assert_eq!(count_info.restarts.capacity(), 0);
        }

        // Max EOB run boundary (0x7FFF = 32,767 blocks): first block has 63
        // established nonzero AC coeffs, followed by 32,767 zero blocks ->
        // one 32,767-block EOB run (symbol 0xE0) carrying 63 refbits, then a
        // 1-block EOB (symbol 0x00).
        let mut max_run_blocks = vec![[0i16; 64]; 32_768];
        for k in 1..64 {
            max_run_blocks[0][k] = 6;
        }
        let mut full = ProgressiveTokenBuffer::new(1, 2);
        let mut counting = ProgressiveTokenBuffer::counting(1, 2);
        full.tokenize_ac_refinement_scan(&max_run_blocks, 1, 1, 63, 2, 1, 0)
            .unwrap();
        counting
            .tokenize_ac_refinement_scan(&max_run_blocks, 1, 1, 63, 2, 1, 0)
            .unwrap();

        let full_counter = full.counter(1).unwrap();
        let count_counter = counting.counter(1).unwrap();
        assert_eq!(full_counter.get_count(0xE0), 1);
        assert_eq!(full_counter.get_count(0x00), 1);
        for sym in 0..=255u8 {
            assert_eq!(
                count_counter.get_count(sym),
                full_counter.get_count(sym),
                "max EOB run symbol {sym:#04x} mismatch"
            );
        }
        assert_eq!(full.scan_info[0].refbits.len(), 63);
        assert_eq!(counting.scan_info[0].refbit_count(), 63);
        assert_eq!(counting.scan_info[0].ref_tokens.capacity(), 0);
        assert_eq!(counting.scan_info[0].refbits.capacity(), 0);
        assert_eq!(counting.scan_info[0].eobruns.capacity(), 0);
        assert_eq!(counting.scan_info[0].restarts.capacity(), 0);

        // Exercise direct push_ref / push_refbit / mark_restart in counting mode,
        // empty full-buffer mark_restart (no active scan), and scan_tokens on the full buffer.
        assert!(full.scan_tokens(0).is_empty());
        let mut empty = ProgressiveTokenBuffer::new(1, 2);
        empty.mark_restart();
        assert!(empty.scan_info.is_empty());
        let mut manual = ProgressiveTokenBuffer::counting(1, 2);
        manual.start_scan_for_refinement(1, 1, 63, 2, 1, 4).unwrap();
        manual.push_ref(RefToken::new(0x01, 1));
        manual.push_refbit(1);
        manual.mark_restart();
        assert_eq!(manual.counter(1).unwrap().get_count(0x01), 1);
        assert_eq!(manual.scan_info[0].refbit_count(), 1);
        assert_eq!(manual.scan_info[0].ref_tokens.capacity(), 0);
        assert_eq!(manual.scan_info[0].refbits.capacity(), 0);
        assert_eq!(manual.scan_info[0].restarts.capacity(), 0);
    }
}
