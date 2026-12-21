//! Block operations for JPEG encoding.
//!
//! This module contains:
//! - Block quantization functions (YCbCr and XYB)
//! - Block extraction from planes
//! - Huffman table optimization
//! - Scan encoding

use super::config::ComputedConfig;
use crate::entropy::{self, EntropyEncoder};
use crate::error::Result;
use crate::foundation::consts::DCT_BLOCK_SIZE;
use crate::huffman::HuffmanEncodeTable;
use crate::huffman::optimize::{FrequencyCounter, HuffmanTableSet, OptimizedTable};
use crate::types::Subsampling;
#[cfg(target_arch = "x86_64")]
use archmage::SimdToken;

/// Frequency counts from an optimized Huffman encoding pass.
///
/// Contains the raw symbol frequencies for each of the 4 Huffman tables
/// (DC luma, AC luma, DC chroma, AC chroma). These can be aggregated
/// across multiple images to build optimized tables.
#[derive(Clone, Debug)]
pub struct HuffmanSymbolFrequencies {
    /// DC luminance symbol frequencies
    pub dc_luma: FrequencyCounter,
    /// AC luminance symbol frequencies
    pub ac_luma: FrequencyCounter,
    /// DC chrominance symbol frequencies
    pub dc_chroma: FrequencyCounter,
    /// AC chrominance symbol frequencies
    pub ac_chroma: FrequencyCounter,
}

impl HuffmanSymbolFrequencies {
    /// Adds another set of frequency counts into this one.
    pub fn add(&mut self, other: &HuffmanSymbolFrequencies) {
        self.dc_luma.add(&other.dc_luma);
        self.ac_luma.add(&other.ac_luma);
        self.dc_chroma.add(&other.dc_chroma);
        self.ac_chroma.add(&other.ac_chroma);
    }

    /// Returns a pair of (merged DC, merged AC) optimized tables that collapse
    /// luma and chroma frequencies into a single DC/AC pair. Used by
    /// [`TinyFileMode`] to emit a two-table DHT that all components in SOS
    /// reference via `Td=0, Ta=0`.
    pub(crate) fn generate_shared_tables(&self) -> Result<(OptimizedTable, OptimizedTable)> {
        use crate::types::HuffmanMethod;
        let mut merged_dc = self.dc_luma.clone();
        merged_dc.add(&self.dc_chroma);
        let mut merged_ac = self.ac_luma.clone();
        merged_ac.add(&self.ac_chroma);
        let dc = merged_dc.generate_table_with_method(HuffmanMethod::JpegliCreateTree)?;
        let ac = merged_ac.generate_table_with_method(HuffmanMethod::JpegliCreateTree)?;
        Ok((dc, ac))
    }

    /// Generates a `HuffmanTableSet` from the aggregated frequencies.
    ///
    /// Uses the default `JpegliCreateTree` algorithm.
    pub fn generate_tables(&self) -> Result<HuffmanTableSet> {
        self.generate_tables_with_method(crate::types::HuffmanMethod::JpegliCreateTree)
    }

    /// Generates a `HuffmanTableSet` using the specified algorithm.
    pub fn generate_tables_with_method(
        &self,
        method: crate::types::HuffmanMethod,
    ) -> Result<HuffmanTableSet> {
        let dc_luma = self.dc_luma.generate_table_with_method(method)?;
        let ac_luma = self.ac_luma.generate_table_with_method(method)?;

        let (dc_chroma, ac_chroma) = if self.dc_chroma.is_empty_histogram() {
            use crate::huffman::optimize::OptimizedTable;
            use crate::huffman::{
                STD_AC_CHROMINANCE_BITS, STD_AC_CHROMINANCE_VALUES, STD_DC_CHROMINANCE_BITS,
                STD_DC_CHROMINANCE_VALUES,
            };
            (
                OptimizedTable {
                    table: HuffmanEncodeTable::std_dc_chrominance().clone(),
                    bits: STD_DC_CHROMINANCE_BITS,
                    values: STD_DC_CHROMINANCE_VALUES.to_vec(),
                },
                OptimizedTable {
                    table: HuffmanEncodeTable::std_ac_chrominance().clone(),
                    bits: STD_AC_CHROMINANCE_BITS,
                    values: STD_AC_CHROMINANCE_VALUES.to_vec(),
                },
            )
        } else {
            (
                self.dc_chroma.generate_table_with_method(method)?,
                self.ac_chroma.generate_table_with_method(method)?,
            )
        };

        Ok(HuffmanTableSet {
            dc_luma,
            ac_luma,
            dc_chroma,
            ac_chroma,
        })
    }
}

impl ComputedConfig {
    /// Verify caller-supplied (Custom) Huffman tables cover every symbol the
    /// given blocks will emit, using the EXACT counting traversals the
    /// optimizers use (same MCU order and restart-boundary DC resets as the
    /// emitters). A codeless symbol would otherwise encode as ZERO bits and
    /// silently corrupt the stream (issue #197). Only invoked on the Custom
    /// strategy — zero cost for every other path.
    pub(crate) fn verify_custom_coverage_ycbcr(
        &self,
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cb_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cr_blocks: &[[i16; DCT_BLOCK_SIZE]],
        is_color: bool,
        tables: &HuffmanTableSet,
    ) -> Result<()> {
        let freqs = self.count_block_frequencies(y_blocks, cb_blocks, cr_blocks, is_color);
        Self::check_coverage(&freqs.dc_luma, &tables.dc_luma.table, "dc_luma")?;
        Self::check_coverage(&freqs.ac_luma, &tables.ac_luma.table, "ac_luma")?;
        if is_color {
            Self::check_coverage(&freqs.dc_chroma, &tables.dc_chroma.table, "dc_chroma")?;
            Self::check_coverage(&freqs.ac_chroma, &tables.ac_chroma.table, "ac_chroma")?;
        }
        Ok(())
    }

    /// Counts symbol frequencies for QYbr sequential mode (`'R'=Y_cl` → luma table 0,
    /// `'G'=Rg` and `'B'=By` → chroma table 1), matching exact MCU order (`1+1+1` for
    /// `Full`, `4+4+1` for `ByQuarter`) and restart-boundary DC resets.
    pub(crate) fn count_block_frequencies_qybr(
        &self,
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        rg_blocks: &[[i16; DCT_BLOCK_SIZE]],
        by_blocks: &[[i16; DCT_BLOCK_SIZE]],
    ) -> HuffmanSymbolFrequencies {
        let mut dc_luma = FrequencyCounter::new();
        let mut ac_luma = FrequencyCounter::new();
        let mut dc_chroma = FrequencyCounter::new();
        let mut ac_chroma = FrequencyCounter::new();

        const ZERO_BLOCK: [i16; DCT_BLOCK_SIZE] = [0i16; DCT_BLOCK_SIZE];
        let width = self.width as usize;
        let height = self.height as usize;
        let blocks_w = (width + 7) / 8;
        let blocks_h = (height + 7) / 8;
        let qybr_full =
            self.qybr_subsampling == crate::encode::encoder_types::QYbrSubsampling::Full;
        let restart_interval = self.restart_interval as usize;
        let mut prev_dc = [0i16; 3];
        let mut mcu_idx = 0usize;

        if qybr_full {
            let total_mcus = blocks_w * blocks_h;
            for by in 0..blocks_h {
                for bx in 0..blocks_w {
                    let idx = by * blocks_w + bx;
                    let yb = y_blocks.get(idx).unwrap_or(&ZERO_BLOCK);
                    Self::collect_block_frequencies(yb, prev_dc[0], &mut dc_luma, &mut ac_luma);
                    prev_dc[0] = yb[0];

                    let rgb = rg_blocks.get(idx).unwrap_or(&ZERO_BLOCK);
                    Self::collect_block_frequencies(
                        rgb,
                        prev_dc[1],
                        &mut dc_chroma,
                        &mut ac_chroma,
                    );
                    prev_dc[1] = rgb[0];

                    let byb = by_blocks.get(idx).unwrap_or(&ZERO_BLOCK);
                    Self::collect_block_frequencies(
                        byb,
                        prev_dc[2],
                        &mut dc_chroma,
                        &mut ac_chroma,
                    );
                    prev_dc[2] = byb[0];

                    mcu_idx += 1;
                    if restart_interval > 0
                        && mcu_idx < total_mcus
                        && mcu_idx % restart_interval == 0
                    {
                        prev_dc = [0i16; 3];
                    }
                }
            }
        } else {
            let by_blocks_w = (width + 15) / 16;
            let by_blocks_h = (height + 15) / 16;
            let mcu_h = (blocks_w + 1) / 2;
            let mcu_v = (blocks_h + 1) / 2;
            let total_mcus = mcu_h * mcu_v;

            for mcu_y in 0..mcu_v {
                for mcu_x in 0..mcu_h {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let bx = mcu_x * 2 + dx;
                            let by = mcu_y * 2 + dy;
                            let block = if bx < blocks_w && by < blocks_h {
                                &y_blocks[by * blocks_w + bx]
                            } else {
                                &ZERO_BLOCK
                            };
                            Self::collect_block_frequencies(
                                block,
                                prev_dc[0],
                                &mut dc_luma,
                                &mut ac_luma,
                            );
                            prev_dc[0] = block[0];
                        }
                    }
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let bx = mcu_x * 2 + dx;
                            let by = mcu_y * 2 + dy;
                            let block = if bx < blocks_w && by < blocks_h {
                                &rg_blocks[by * blocks_w + bx]
                            } else {
                                &ZERO_BLOCK
                            };
                            Self::collect_block_frequencies(
                                block,
                                prev_dc[1],
                                &mut dc_chroma,
                                &mut ac_chroma,
                            );
                            prev_dc[1] = block[0];
                        }
                    }
                    let by_block = if mcu_x < by_blocks_w && mcu_y < by_blocks_h {
                        &by_blocks[mcu_y * by_blocks_w + mcu_x]
                    } else {
                        &ZERO_BLOCK
                    };
                    Self::collect_block_frequencies(
                        by_block,
                        prev_dc[2],
                        &mut dc_chroma,
                        &mut ac_chroma,
                    );
                    prev_dc[2] = by_block[0];

                    mcu_idx += 1;
                    if restart_interval > 0
                        && mcu_idx < total_mcus
                        && mcu_idx % restart_interval == 0
                    {
                        prev_dc = [0i16; 3];
                    }
                }
            }
        }

        HuffmanSymbolFrequencies {
            dc_luma,
            ac_luma,
            dc_chroma,
            ac_chroma,
        }
    }

    /// Verifies custom Huffman table coverage for QYbr sequential mode.
    pub(crate) fn verify_custom_coverage_qybr(
        &self,
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        rg_blocks: &[[i16; DCT_BLOCK_SIZE]],
        by_blocks: &[[i16; DCT_BLOCK_SIZE]],
        tables: &HuffmanTableSet,
    ) -> Result<()> {
        let freqs = self.count_block_frequencies_qybr(y_blocks, rg_blocks, by_blocks);
        Self::check_coverage(&freqs.dc_luma, &tables.dc_luma.table, "dc_luma")?;
        Self::check_coverage(&freqs.ac_luma, &tables.ac_luma.table, "ac_luma")?;
        Self::check_coverage(&freqs.dc_chroma, &tables.dc_chroma.table, "dc_chroma")?;
        Self::check_coverage(&freqs.ac_chroma, &tables.ac_chroma.table, "ac_chroma")?;
        Ok(())
    }

    /// Encodes QYbr sequential blocks (`1+1+1` for `Full`, `4+4+1` for `ByQuarter`)
    /// using either 2 table pairs (luma slot 0, chroma slot 1) or 1 shared pair
    /// (tiny-file mode, slot 0 everywhere).
    pub(crate) fn encode_with_tables_qybr(
        &self,
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        rg_blocks: &[[i16; DCT_BLOCK_SIZE]],
        by_blocks: &[[i16; DCT_BLOCK_SIZE]],
        tables: &HuffmanTableSet,
        shared_tables: bool,
    ) -> Result<Vec<u8>> {
        const ZERO_BLOCK: [i16; DCT_BLOCK_SIZE] = [0i16; DCT_BLOCK_SIZE];
        let width = self.width as usize;
        let height = self.height as usize;
        let blocks_w = (width + 7) / 8;
        let blocks_h = (height + 7) / 8;
        let qybr_full =
            self.qybr_subsampling == crate::encode::encoder_types::QYbrSubsampling::Full;

        let total_blocks = y_blocks.len() + rg_blocks.len() + by_blocks.len();
        let mut encoder = EntropyEncoder::with_capacity(total_blocks * 3);

        encoder.set_dc_table(0, &tables.dc_luma.table);
        encoder.set_ac_table(0, &tables.ac_luma.table);
        let chroma_slot = if shared_tables {
            0
        } else {
            encoder.set_dc_table(1, &tables.dc_chroma.table);
            encoder.set_ac_table(1, &tables.ac_chroma.table);
            1
        };

        if self.restart_interval > 0 {
            encoder.set_restart_interval(self.restart_interval);
        }

        let mut mcu_idx = 0usize;
        if qybr_full {
            let total_mcus = blocks_w * blocks_h;
            for by in 0..blocks_h {
                for bx in 0..blocks_w {
                    let idx = by * blocks_w + bx;
                    encoder.encode_block(y_blocks.get(idx).unwrap_or(&ZERO_BLOCK), 0, 0, 0);
                    encoder.encode_block(
                        rg_blocks.get(idx).unwrap_or(&ZERO_BLOCK),
                        1,
                        chroma_slot,
                        chroma_slot,
                    );
                    encoder.encode_block(
                        by_blocks.get(idx).unwrap_or(&ZERO_BLOCK),
                        2,
                        chroma_slot,
                        chroma_slot,
                    );
                    mcu_idx += 1;
                    if mcu_idx < total_mcus {
                        encoder.check_restart();
                    }
                }
            }
        } else {
            let by_blocks_w = (width + 15) / 16;
            let by_blocks_h = (height + 15) / 16;
            let mcu_h = (blocks_w + 1) / 2;
            let mcu_v = (blocks_h + 1) / 2;
            let total_mcus = mcu_h * mcu_v;

            for mcu_y in 0..mcu_v {
                for mcu_x in 0..mcu_h {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let bx = mcu_x * 2 + dx;
                            let by = mcu_y * 2 + dy;
                            let block = if bx < blocks_w && by < blocks_h {
                                &y_blocks[by * blocks_w + bx]
                            } else {
                                &ZERO_BLOCK
                            };
                            encoder.encode_block(block, 0, 0, 0);
                        }
                    }
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let bx = mcu_x * 2 + dx;
                            let by = mcu_y * 2 + dy;
                            let block = if bx < blocks_w && by < blocks_h {
                                &rg_blocks[by * blocks_w + bx]
                            } else {
                                &ZERO_BLOCK
                            };
                            encoder.encode_block(block, 1, chroma_slot, chroma_slot);
                        }
                    }
                    let by_block = if mcu_x < by_blocks_w && mcu_y < by_blocks_h {
                        &by_blocks[mcu_y * by_blocks_w + mcu_x]
                    } else {
                        &ZERO_BLOCK
                    };
                    encoder.encode_block(by_block, 2, chroma_slot, chroma_slot);

                    mcu_idx += 1;
                    if mcu_idx < total_mcus {
                        encoder.check_restart();
                    }
                }
            }
        }

        Ok(encoder.finish())
    }

    /// XYB variant of [`Self::verify_custom_coverage_ycbcr`] — XYB shares one
    /// (dc, ac) table pair across all components.
    pub(crate) fn verify_custom_coverage_xyb(
        &self,
        x_blocks: &[[i16; DCT_BLOCK_SIZE]],
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        b_blocks: &[[i16; DCT_BLOCK_SIZE]],
        xyb_full: bool,
        dc_table: &crate::huffman::optimize::OptimizedTable,
        ac_table: &crate::huffman::optimize::OptimizedTable,
    ) -> Result<()> {
        let (dc_freqs, ac_freqs) =
            self.count_block_frequencies_xyb_per_comp(x_blocks, y_blocks, b_blocks, xyb_full);
        let mut dc_all = dc_freqs[0].clone();
        dc_all.add(&dc_freqs[1]);
        dc_all.add(&dc_freqs[2]);
        let mut ac_all = ac_freqs[0].clone();
        ac_all.add(&ac_freqs[1]);
        ac_all.add(&ac_freqs[2]);
        Self::check_coverage(&dc_all, &dc_table.table, "dc (shared)")?;
        Self::check_coverage(&ac_all, &ac_table.table, "ac (shared)")?;
        Ok(())
    }

    fn check_coverage(
        freq: &FrequencyCounter,
        table: &HuffmanEncodeTable,
        name: &str,
    ) -> Result<()> {
        for sym in 0..=255u8 {
            if freq.get_count(sym) > 0 && table.lengths[sym as usize] == 0 {
                return Err(crate::error::Error::invalid_config(alloc::format!(
                    "custom Huffman table {name} has no code for symbol \
                     {sym:#04x}, which this content emits — encoding would \
                     silently corrupt the stream"
                )));
            }
        }
        Ok(())
    }

    /// Counts symbol frequencies from quantized blocks (for Huffman optimization).
    pub(crate) fn count_block_frequencies(
        &self,
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cb_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cr_blocks: &[[i16; DCT_BLOCK_SIZE]],
        is_color: bool,
    ) -> HuffmanSymbolFrequencies {
        let mut dc_luma_freq = FrequencyCounter::new();
        let mut dc_chroma_freq = FrequencyCounter::new();
        let mut ac_luma_freq = FrequencyCounter::new();
        let mut ac_chroma_freq = FrequencyCounter::new();

        let width = self.width as usize;
        let height = self.height as usize;
        let (h_samp, v_samp) = match self.subsampling {
            Subsampling::S444 => (1, 1),
            Subsampling::S422 => (2, 1),
            Subsampling::S420 => (2, 2),
            Subsampling::S440 => (1, 2),
        };

        // Zero block for padding
        const ZERO_BLOCK: [i16; DCT_BLOCK_SIZE] = [0i16; DCT_BLOCK_SIZE];

        if h_samp == 1 && v_samp == 1 {
            // 4:4:4 mode - simple iteration, no padding needed
            let mut prev_y_dc: i16 = 0;
            let mut prev_cb_dc: i16 = 0;
            let mut prev_cr_dc: i16 = 0;

            // Restart interval tracking (must match encoder behavior exactly)
            let restart_interval = self.restart_interval as usize;
            let total_mcus = y_blocks.len();

            for (i, y_block) in y_blocks.iter().enumerate() {
                Self::collect_block_frequencies(
                    y_block,
                    prev_y_dc,
                    &mut dc_luma_freq,
                    &mut ac_luma_freq,
                );
                prev_y_dc = y_block[0];

                if is_color {
                    Self::collect_block_frequencies(
                        &cb_blocks[i],
                        prev_cb_dc,
                        &mut dc_chroma_freq,
                        &mut ac_chroma_freq,
                    );
                    prev_cb_dc = cb_blocks[i][0];

                    Self::collect_block_frequencies(
                        &cr_blocks[i],
                        prev_cr_dc,
                        &mut dc_chroma_freq,
                        &mut ac_chroma_freq,
                    );
                    prev_cr_dc = cr_blocks[i][0];
                }

                // Reset DC prediction at restart boundaries (same logic as encoder)
                // This ensures Huffman tables account for DC differences after resets
                if restart_interval > 0 && i + 1 < total_mcus && (i + 1) % restart_interval == 0 {
                    prev_y_dc = 0;
                    prev_cb_dc = 0;
                    prev_cr_dc = 0;
                }
            }
        } else {
            // Subsampled mode - iterate in MCU order with padding
            let y_blocks_w = (width + 7) / 8;
            let y_blocks_h = (height + 7) / 8;
            // Use ceiling division for chroma dimensions: (n + d - 1) / d
            let c_width = (width + h_samp - 1) / h_samp;
            let c_height = (height + v_samp - 1) / v_samp;
            let c_blocks_w = (c_width + 7) / 8;
            let c_blocks_h = (c_height + 7) / 8;
            let mcu_h = (y_blocks_w + h_samp - 1) / h_samp;
            let mcu_v = (y_blocks_h + v_samp - 1) / v_samp;

            let mut prev_y_dc: i16 = 0;
            let mut prev_cb_dc: i16 = 0;
            let mut prev_cr_dc: i16 = 0;

            // Restart interval tracking (must match encoder behavior exactly)
            let restart_interval = self.restart_interval as usize;
            let total_mcus = mcu_h * mcu_v;
            let mut mcu_idx = 0;

            for mcu_y in 0..mcu_v {
                for mcu_x in 0..mcu_h {
                    // Y blocks in this MCU
                    for dy in 0..v_samp {
                        for dx in 0..h_samp {
                            let y_bx = mcu_x * h_samp + dx;
                            let y_by = mcu_y * v_samp + dy;
                            let block = if y_bx < y_blocks_w && y_by < y_blocks_h {
                                let y_idx = y_by * y_blocks_w + y_bx;
                                &y_blocks[y_idx]
                            } else {
                                &ZERO_BLOCK
                            };
                            Self::collect_block_frequencies(
                                block,
                                prev_y_dc,
                                &mut dc_luma_freq,
                                &mut ac_luma_freq,
                            );
                            prev_y_dc = block[0];
                        }
                    }

                    // Chroma blocks
                    if is_color {
                        let (cb_block, cr_block) = if mcu_x < c_blocks_w && mcu_y < c_blocks_h {
                            let c_idx = mcu_y * c_blocks_w + mcu_x;
                            (&cb_blocks[c_idx], &cr_blocks[c_idx])
                        } else {
                            (&ZERO_BLOCK, &ZERO_BLOCK)
                        };

                        Self::collect_block_frequencies(
                            cb_block,
                            prev_cb_dc,
                            &mut dc_chroma_freq,
                            &mut ac_chroma_freq,
                        );
                        prev_cb_dc = cb_block[0];

                        Self::collect_block_frequencies(
                            cr_block,
                            prev_cr_dc,
                            &mut dc_chroma_freq,
                            &mut ac_chroma_freq,
                        );
                        prev_cr_dc = cr_block[0];
                    }

                    // Reset DC prediction at restart boundaries (same logic as encoder)
                    mcu_idx += 1;
                    if restart_interval > 0
                        && mcu_idx < total_mcus
                        && mcu_idx % restart_interval == 0
                    {
                        prev_y_dc = 0;
                        prev_cb_dc = 0;
                        prev_cr_dc = 0;
                    }
                }
            }
        }

        HuffmanSymbolFrequencies {
            dc_luma: dc_luma_freq,
            ac_luma: ac_luma_freq,
            dc_chroma: dc_chroma_freq,
            ac_chroma: ac_chroma_freq,
        }
    }

    pub(crate) fn build_optimized_tables(
        &self,
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cb_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cr_blocks: &[[i16; DCT_BLOCK_SIZE]],
        is_color: bool,
    ) -> Result<HuffmanTableSet> {
        self.count_block_frequencies(y_blocks, cb_blocks, cr_blocks, is_color)
            .generate_tables()
    }

    pub(crate) fn build_optimized_tables_with_counts(
        &self,
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cb_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cr_blocks: &[[i16; DCT_BLOCK_SIZE]],
        is_color: bool,
    ) -> Result<(HuffmanTableSet, Box<HuffmanSymbolFrequencies>)> {
        let counts = self.count_block_frequencies(y_blocks, cb_blocks, cr_blocks, is_color);
        let tables = counts.generate_tables()?;
        Ok((tables, Box::new(counts)))
    }

    /// Build a [`HuffmanTableSet`] whose luma and chroma slots point at the
    /// **same** merged DC and AC tables. Used when [`TinyFileMode`] is active
    /// so that the emitted bitstream is identical regardless of which JPEG
    /// slot (`0` or `1`) the entropy encoder consults — only the DHT and SOS
    /// markers need to change to reflect the single-pair layout.
    pub(crate) fn build_shared_tables(
        &self,
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cb_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cr_blocks: &[[i16; DCT_BLOCK_SIZE]],
        is_color: bool,
    ) -> Result<HuffmanTableSet> {
        let counts = self.count_block_frequencies(y_blocks, cb_blocks, cr_blocks, is_color);
        let (dc, ac) = counts.generate_shared_tables()?;
        Ok(HuffmanTableSet {
            dc_luma: dc.clone(),
            ac_luma: ac.clone(),
            dc_chroma: dc,
            ac_chroma: ac,
        })
    }

    /// Like [`Self::build_shared_tables`], but also returns the raw
    /// per-channel frequencies so callers that need them (e.g. trained-table
    /// aggregation pipelines) can still get at them.
    #[allow(dead_code)]
    pub(crate) fn build_shared_tables_with_counts(
        &self,
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cb_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cr_blocks: &[[i16; DCT_BLOCK_SIZE]],
        is_color: bool,
    ) -> Result<(HuffmanTableSet, Box<HuffmanSymbolFrequencies>)> {
        let counts = self.count_block_frequencies(y_blocks, cb_blocks, cr_blocks, is_color);
        let (dc, ac) = counts.generate_shared_tables()?;
        let tables = HuffmanTableSet {
            dc_luma: dc.clone(),
            ac_luma: ac.clone(),
            dc_chroma: dc,
            ac_chroma: ac,
        };
        Ok((tables, Box::new(counts)))
    }

    /// Encodes blocks using Huffman tables.
    ///
    /// If `tables` is Some, uses the optimized tables. If None, uses standard (fixed) tables.
    /// Handles MCU interleaving for subsampled modes (4:2:0, 4:2:2, 4:4:0).
    pub(crate) fn encode_with_tables(
        &self,
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cb_blocks: &[[i16; DCT_BLOCK_SIZE]],
        cr_blocks: &[[i16; DCT_BLOCK_SIZE]],
        is_color: bool,
        tables: Option<&HuffmanTableSet>,
    ) -> Result<Vec<u8>> {
        let width = self.width as usize;
        let height = self.height as usize;
        let (h_samp, v_samp) = match self.subsampling {
            Subsampling::S444 => (1, 1),
            Subsampling::S422 => (2, 1),
            Subsampling::S420 => (2, 2),
            Subsampling::S440 => (1, 2),
        };

        // Use parallel entropy encoding when explicitly enabled AND restart
        // markers are in play. Segmented parallel emission joins segments at
        // RST markers, so with restart_interval == 0 (the documented way to
        // DISABLE restart markers) the parallel form would emit RST markers
        // without any DRI header and reset DC prediction where the frequency
        // count had none — an undecodable/corrupt stream (sweep issue #197).
        // The old code silently substituted 64 here, at emission only; never
        // resolve the interval inside the emitter alone. With markers
        // disabled we fall through to sequential emission instead.
        #[cfg(feature = "parallel")]
        if self.parallel && self.restart_interval > 0 {
            let restart_interval = self.restart_interval;
            use super::parallel::{
                ParallelEntropyConfig, parallel_entropy_encode_444,
                parallel_entropy_encode_subsampled,
            };

            let config = if let Some(tables) = tables {
                ParallelEntropyConfig {
                    dc_luma: tables.dc_luma.table.clone(),
                    ac_luma: tables.ac_luma.table.clone(),
                    dc_chroma: tables.dc_chroma.table.clone(),
                    ac_chroma: tables.ac_chroma.table.clone(),
                }
            } else {
                ParallelEntropyConfig {
                    dc_luma: HuffmanEncodeTable::std_dc_luminance().clone(),
                    ac_luma: HuffmanEncodeTable::std_ac_luminance().clone(),
                    dc_chroma: HuffmanEncodeTable::std_dc_chrominance().clone(),
                    ac_chroma: HuffmanEncodeTable::std_ac_chrominance().clone(),
                }
            };

            return if h_samp == 1 && v_samp == 1 {
                Ok(parallel_entropy_encode_444(
                    y_blocks,
                    cb_blocks,
                    cr_blocks,
                    is_color,
                    restart_interval,
                    &config,
                ))
            } else {
                Ok(parallel_entropy_encode_subsampled(
                    y_blocks,
                    cb_blocks,
                    cr_blocks,
                    width,
                    height,
                    h_samp,
                    v_samp,
                    is_color,
                    restart_interval,
                    &config,
                ))
            };
        }

        // Sequential encoding path (default, or when parallel feature disabled)
        // Estimate output size: ~3 bytes/block average; Vec doubles if more needed
        let total_blocks = y_blocks.len() + cb_blocks.len() + cr_blocks.len();
        let mut encoder = EntropyEncoder::with_capacity(total_blocks * 3);

        // Set up Huffman tables - optimized if provided, standard otherwise
        if let Some(tables) = tables {
            encoder.set_dc_table(0, &tables.dc_luma.table);
            encoder.set_ac_table(0, &tables.ac_luma.table);
            encoder.set_dc_table(1, &tables.dc_chroma.table);
            encoder.set_ac_table(1, &tables.ac_chroma.table);
        } else {
            encoder.set_dc_table(0, HuffmanEncodeTable::std_dc_luminance());
            encoder.set_ac_table(0, HuffmanEncodeTable::std_ac_luminance());
            encoder.set_dc_table(1, HuffmanEncodeTable::std_dc_chrominance());
            encoder.set_ac_table(1, HuffmanEncodeTable::std_ac_chrominance());
        }

        if self.restart_interval > 0 {
            encoder.set_restart_interval(self.restart_interval);
        }

        if h_samp == 1 && v_samp == 1 {
            // 4:4:4 mode - simple 1:1 interleaving
            let total_mcus = y_blocks.len();
            for (i, y_block) in y_blocks.iter().enumerate() {
                encoder.encode_block(y_block, 0, 0, 0);

                if is_color {
                    encoder.encode_block(&cb_blocks[i], 1, 1, 1);
                    encoder.encode_block(&cr_blocks[i], 2, 1, 1);
                }

                // Only check restart if not the last MCU
                if i + 1 < total_mcus {
                    encoder.check_restart();
                }
            }
        } else {
            // Subsampled mode - MCU interleaving
            let y_blocks_w = (width + 7) / 8;
            let y_blocks_h = (height + 7) / 8;
            // Use ceiling division for chroma dimensions: (n + d - 1) / d
            let c_width = (width + h_samp - 1) / h_samp;
            let c_height = (height + v_samp - 1) / v_samp;
            let c_blocks_w = (c_width + 7) / 8;
            let c_blocks_h = (c_height + 7) / 8;

            let mcu_h = (y_blocks_w + h_samp - 1) / h_samp;
            let mcu_v = (y_blocks_h + v_samp - 1) / v_samp;
            let total_mcus = mcu_h * mcu_v;

            // Zero block for padding out-of-bounds MCU positions
            const ZERO_BLOCK: [i16; DCT_BLOCK_SIZE] = [0i16; DCT_BLOCK_SIZE];

            let mut mcu_idx = 0;
            for mcu_y in 0..mcu_v {
                for mcu_x in 0..mcu_h {
                    // Encode Y blocks in this MCU (must encode all even if out of bounds)
                    for dy in 0..v_samp {
                        for dx in 0..h_samp {
                            let y_bx = mcu_x * h_samp + dx;
                            let y_by = mcu_y * v_samp + dy;
                            if y_bx < y_blocks_w && y_by < y_blocks_h {
                                let y_idx = y_by * y_blocks_w + y_bx;
                                encoder.encode_block(&y_blocks[y_idx], 0, 0, 0);
                            } else {
                                // Out of bounds - encode zero block (padding)
                                encoder.encode_block(&ZERO_BLOCK, 0, 0, 0);
                            }
                        }
                    }

                    // Encode Cb and Cr blocks (always, even if out of bounds)
                    if is_color {
                        if mcu_x < c_blocks_w && mcu_y < c_blocks_h {
                            let c_idx = mcu_y * c_blocks_w + mcu_x;
                            encoder.encode_block(&cb_blocks[c_idx], 1, 1, 1);
                            encoder.encode_block(&cr_blocks[c_idx], 2, 1, 1);
                        } else {
                            // Out of bounds - encode zero blocks (padding)
                            encoder.encode_block(&ZERO_BLOCK, 1, 1, 1);
                            encoder.encode_block(&ZERO_BLOCK, 2, 1, 1);
                        }
                    }

                    // Only check restart if not the last MCU
                    mcu_idx += 1;
                    if mcu_idx < total_mcus {
                        encoder.check_restart();
                    }
                }
            }
        }

        Ok(encoder.finish())
    }

    /// Collects symbol frequencies from a block for Huffman optimization.
    /// Uses SIMD to build a nonzero mask and skip zero coefficients.
    fn collect_block_frequencies(
        coeffs: &[i16; DCT_BLOCK_SIZE],
        prev_dc: i16,
        dc_freq: &mut FrequencyCounter,
        ac_freq: &mut FrequencyCounter,
    ) {
        collect_block_frequencies_simd(coeffs, prev_dc, dc_freq, ac_freq);
    }
}

/// SIMD-accelerated frequency collection using nonzero mask.
/// Uses `build_nonzero_mask` (with archmage dispatch) for SIMD — no need for
/// `#[autoversion]` since this function is pure integer bit manipulation.
#[inline]
fn collect_block_frequencies_simd(
    coeffs: &[i16; DCT_BLOCK_SIZE],
    prev_dc: i16,
    dc_freq: &mut FrequencyCounter,
    ac_freq: &mut FrequencyCounter,
) {
    // DC coefficient - must match the unclamped category used in actual encoding
    // (entropy/mod.rs:172, entropy/encoder.rs:64,247,382). XYB can produce DC
    // differences > ±2047 (category 12+) at low quality. If we clamp here but
    // not during encoding, the Huffman table won't have codes for categories
    // 12+, causing (code=0, len=0) writes that corrupt the bitstream.
    let dc_diff = coeffs[0] - prev_dc;
    let dc_category = entropy::category(dc_diff);
    dc_freq.count(dc_category);

    // Build 64-bit mask of non-zero coefficients using SIMD
    let nonzero_mask = build_nonzero_mask(coeffs);

    // Clear DC bit (bit 0), keep only AC bits (1-63)
    let ac_mask = nonzero_mask & !1u64;

    // Fast path: all AC coefficients are zero
    if ac_mask == 0 {
        ac_freq.count(0x00); // EOB
        return;
    }

    // Find position of last non-zero AC coefficient (1-63)
    let last_nonzero_idx = 63 - ac_mask.leading_zeros() as usize;

    // Process each non-zero AC coefficient using bit manipulation
    let mut remaining = ac_mask;
    let mut prev_idx = 0usize;

    while remaining != 0 {
        let idx = remaining.trailing_zeros() as usize;
        let run = (idx - prev_idx - 1) as u8;

        // Encode runs of 16+ zeros (emit ZRL symbols)
        let mut r = run;
        while r >= 16 {
            ac_freq.count(0xF0); // ZRL
            r -= 16;
        }

        // Encode run/size symbol
        let ac = coeffs[idx];
        let ac_category = entropy::category(ac);
        let symbol = (r << 4) | ac_category;
        ac_freq.count(symbol);

        prev_idx = idx;
        remaining &= remaining - 1; // Clear lowest set bit
    }

    // EOB if there are trailing zeros
    if last_nonzero_idx < 63 {
        ac_freq.count(0x00); // EOB
    }
}

/// Build a 64-bit mask of non-zero coefficients using SIMD.
///
/// Archmage AVX2 path processes 16 coefficients per iteration (4 iterations total).
/// Scalar fallback processes 8 per iteration (8 iterations).
#[inline]
pub(crate) fn build_nonzero_mask(coeffs: &[i16; DCT_BLOCK_SIZE]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(token) = archmage::X64V3Token::summon() {
            return mage_build_nonzero_mask(token, coeffs);
        }
    }
    scalar_build_nonzero_mask(coeffs)
}

/// AVX2 nonzero mask: 8 coefficients per iteration via magetypes i16x8.
///
/// Uses i16x8 (128-bit) instead of i16x16 (256-bit) because the i16x16
/// bitmask() implementation has lane-crossing issues with _mm256_packs_epi16
/// that produce incorrect results.
#[cfg(target_arch = "x86_64")]
#[archmage::arcane]
fn mage_build_nonzero_mask(_token: archmage::X64V3Token, coeffs: &[i16; DCT_BLOCK_SIZE]) -> u64 {
    use magetypes::simd::i16x8 as mi16x8;
    let token = _token;
    let zero = mi16x8::zero_t(token);
    let mut nonzero_mask: u64 = 0;

    // Process 8 coefficients at a time (8 chunks of 8 = 64 total)
    for chunk in 0..8 {
        let start = chunk * 8;
        let v = mi16x8::load_t(token, coeffs[start..start + 8].try_into().unwrap());
        let is_zero = v.simd_eq(zero);
        let zero_bits = is_zero.bitmask() as u8;
        let nonzero_bits = !zero_bits;
        nonzero_mask |= (nonzero_bits as u64) << start;
    }

    nonzero_mask
}

/// Scalar fallback: per-element comparison.
#[inline]
fn scalar_build_nonzero_mask(coeffs: &[i16; DCT_BLOCK_SIZE]) -> u64 {
    let mut nonzero_mask: u64 = 0;
    for i in 0..DCT_BLOCK_SIZE {
        if coeffs[i] != 0 {
            nonzero_mask |= 1u64 << i;
        }
    }
    nonzero_mask
}

impl ComputedConfig {
    /// Builds a single shared optimized Huffman table pair for 1×1×1 full-res
    /// blocks (used by RGB passthrough).
    pub(crate) fn build_optimized_tables_shared_full(
        &self,
        x_blocks: &[[i16; DCT_BLOCK_SIZE]],
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        b_blocks: &[[i16; DCT_BLOCK_SIZE]],
    ) -> Result<(
        crate::huffman::optimize::OptimizedTable,
        crate::huffman::optimize::OptimizedTable,
        Box<HuffmanSymbolFrequencies>,
    )> {
        let mut dc_freq = FrequencyCounter::new();
        let mut ac_freq = FrequencyCounter::new();

        let width = self.width as usize;
        let height = self.height as usize;
        let blocks_w = (width + 7) / 8;
        let blocks_h = (height + 7) / 8;

        const ZERO_BLOCK: [i16; DCT_BLOCK_SIZE] = [0i16; DCT_BLOCK_SIZE];

        let mut prev_dc = [0i16; 3];
        let restart_interval = self.restart_interval as usize;
        let total_mcus = blocks_w * blocks_h;
        let mut mcu_idx = 0usize;

        for by in 0..blocks_h {
            for bx in 0..blocks_w {
                let idx = by * blocks_w + bx;
                let comps: [&[[i16; DCT_BLOCK_SIZE]]; 3] = [x_blocks, y_blocks, b_blocks];
                for (comp_idx, blocks) in comps.iter().enumerate() {
                    let block = blocks.get(idx).unwrap_or(&ZERO_BLOCK);
                    Self::collect_block_frequencies(
                        block,
                        prev_dc[comp_idx],
                        &mut dc_freq,
                        &mut ac_freq,
                    );
                    prev_dc[comp_idx] = block[0];
                }

                // Reset DC prediction at restart boundaries — must mirror the
                // paired emitter's check_restart() (called after every MCU
                // except the last) EXACTLY, or post-restart DC diffs produce
                // categories this count never saw and the optimized table
                // emits them as zero bits (sweep issue #197, same mechanism
                // as #194).
                mcu_idx += 1;
                if restart_interval > 0 && mcu_idx < total_mcus && mcu_idx % restart_interval == 0 {
                    prev_dc = [0i16; 3];
                }
            }
        }

        let huffman_method = crate::types::HuffmanMethod::JpegliCreateTree;
        let dc_table = dc_freq.generate_table_with_method(huffman_method)?;
        let ac_table = ac_freq.generate_table_with_method(huffman_method)?;

        let frequencies = Box::new(HuffmanSymbolFrequencies {
            dc_luma: dc_freq,
            ac_luma: ac_freq,
            dc_chroma: FrequencyCounter::new(),
            ac_chroma: FrequencyCounter::new(),
        });

        Ok((dc_table, ac_table, frequencies))
    }

    /// Counts per-component DC and AC symbol frequencies for sequential XYB (`[X, Y, B]`).
    ///
    /// Mirrors MCU order and restart-interval DC resets for both `XYB Full` (1+1+1 per MCU)
    /// and `XYB BQuarter` (4+4+1 per MCU) in a single pass.
    pub(crate) fn count_block_frequencies_xyb_per_comp(
        &self,
        x_blocks: &[[i16; DCT_BLOCK_SIZE]],
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        b_blocks: &[[i16; DCT_BLOCK_SIZE]],
        xyb_full: bool,
    ) -> ([FrequencyCounter; 3], [FrequencyCounter; 3]) {
        let mut dc_freqs = [
            FrequencyCounter::new(),
            FrequencyCounter::new(),
            FrequencyCounter::new(),
        ];
        let mut ac_freqs = [
            FrequencyCounter::new(),
            FrequencyCounter::new(),
            FrequencyCounter::new(),
        ];

        let width = self.width as usize;
        let height = self.height as usize;
        let xy_blocks_w = width.div_ceil(8);
        let xy_blocks_h = height.div_ceil(8);
        const ZERO_BLOCK: [i16; DCT_BLOCK_SIZE] = [0i16; DCT_BLOCK_SIZE];

        let mut prev_dc = [0i16; 3];
        let restart_interval = self.restart_interval as usize;
        let mut mcu_idx = 0usize;

        if xyb_full {
            let total_mcus = xy_blocks_w * xy_blocks_h;
            for by in 0..xy_blocks_h {
                for bx in 0..xy_blocks_w {
                    let idx = by * xy_blocks_w + bx;
                    let comps: [&[[i16; DCT_BLOCK_SIZE]]; 3] = [x_blocks, y_blocks, b_blocks];
                    for (c, blocks) in comps.iter().enumerate() {
                        let block = blocks.get(idx).unwrap_or(&ZERO_BLOCK);
                        Self::collect_block_frequencies(
                            block,
                            prev_dc[c],
                            &mut dc_freqs[c],
                            &mut ac_freqs[c],
                        );
                        prev_dc[c] = block[0];
                    }
                    mcu_idx += 1;
                    if restart_interval > 0
                        && mcu_idx < total_mcus
                        && mcu_idx % restart_interval == 0
                    {
                        prev_dc = [0i16; 3];
                    }
                }
            }
        } else {
            let mcu_h = xy_blocks_w.div_ceil(2);
            let mcu_v = xy_blocks_h.div_ceil(2);
            let total_mcus = mcu_h * mcu_v;

            for mcu_y in 0..mcu_v {
                for mcu_x in 0..mcu_h {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let bx = mcu_x * 2 + dx;
                            let by = mcu_y * 2 + dy;
                            let block = if bx < xy_blocks_w && by < xy_blocks_h {
                                &x_blocks[by * xy_blocks_w + bx]
                            } else {
                                &ZERO_BLOCK
                            };
                            Self::collect_block_frequencies(
                                block,
                                prev_dc[0],
                                &mut dc_freqs[0],
                                &mut ac_freqs[0],
                            );
                            prev_dc[0] = block[0];
                        }
                    }
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let bx = mcu_x * 2 + dx;
                            let by = mcu_y * 2 + dy;
                            let block = if bx < xy_blocks_w && by < xy_blocks_h {
                                &y_blocks[by * xy_blocks_w + bx]
                            } else {
                                &ZERO_BLOCK
                            };
                            Self::collect_block_frequencies(
                                block,
                                prev_dc[1],
                                &mut dc_freqs[1],
                                &mut ac_freqs[1],
                            );
                            prev_dc[1] = block[0];
                        }
                    }
                    let b_block = &b_blocks[mcu_y * mcu_h + mcu_x];
                    Self::collect_block_frequencies(
                        b_block,
                        prev_dc[2],
                        &mut dc_freqs[2],
                        &mut ac_freqs[2],
                    );
                    prev_dc[2] = b_block[0];

                    mcu_idx += 1;
                    if restart_interval > 0
                        && mcu_idx < total_mcus
                        && mcu_idx % restart_interval == 0
                    {
                        prev_dc = [0i16; 3];
                    }
                }
            }
        }

        (dc_freqs, ac_freqs)
    }

    /// Picks the minimum-byte Huffman table clustering for 3 XYB channels `[X, Y, B]`.
    ///
    /// Evaluates exact DHT header bits + Huffman symbol bits for:
    /// - 1 shared table (`X+Y+B` -> `[0, 0, 0]`)
    /// - 2 tables (`Y` luma at slot 0, `X+B` chroma at slot 1 -> `[1, 0, 1]`)
    /// - 3 tables (`X` slot 0, `Y` slot 1, `B` slot 2 -> `[0, 1, 2]`, valid in SOF1)
    ///
    /// When `force_single` is true (`TinyFileMode::Force`), always emits the single shared table.
    pub(crate) fn select_xyb_sequential_tables(
        freqs: &[FrequencyCounter; 3],
        force_single: bool,
    ) -> Result<(Vec<crate::huffman::optimize::OptimizedTable>, [u8; 3])> {
        let method = crate::types::HuffmanMethod::JpegliCreateTree;
        let cost_bits =
            |f: &FrequencyCounter, t: &crate::huffman::optimize::OptimizedTable| -> u64 {
                let dht_bits = ((1 + 16 + t.values.len()) as u64) * 8;
                let mut sym_bits = 0u64;
                for sym in 0..256usize {
                    let c = f.get_count(sym as u8);
                    if c > 0 {
                        sym_bits += (c as u64) * (t.table.lengths[sym] as u64);
                    }
                }
                dht_bits + sym_bits
            };

        // Candidate 1: 1 shared table (X + Y + B)
        let mut f_all = freqs[0].clone();
        f_all.add(&freqs[1]);
        f_all.add(&freqs[2]);
        let t_all = f_all.generate_table_with_method(method)?;
        let c1 = cost_bits(&f_all, &t_all);

        if force_single {
            return Ok((vec![t_all], [0, 0, 0]));
        }

        // Candidate 2: 2 tables — slot 0 = Y (luma), slot 1 = X + B (chroma)
        let mut f_xb = freqs[0].clone();
        f_xb.add(&freqs[2]);
        let t_y = freqs[1].generate_table_with_method(method)?;
        let t_xb = f_xb.generate_table_with_method(method)?;
        let c_y = cost_bits(&freqs[1], &t_y);
        let c2 = c_y + cost_bits(&f_xb, &t_xb);

        // Candidate 3: 3 separate tables — slot 0 = X, slot 1 = Y, slot 2 = B (SOF1 allows 0..=3)
        let t_x = freqs[0].generate_table_with_method(method)?;
        let t_b = freqs[2].generate_table_with_method(method)?;
        let c3 = cost_bits(&freqs[0], &t_x) + c_y + cost_bits(&freqs[2], &t_b);

        if c3 < c1.min(c2) {
            Ok((vec![t_x, t_y, t_b], [0, 1, 2]))
        } else if c2 < c1 {
            Ok((vec![t_y, t_xb], [1, 0, 1]))
        } else {
            Ok((vec![t_all], [0, 0, 0]))
        }
    }

    /// Encodes sequential XYB blocks using per-component DC/AC Huffman table mappings.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_with_tables_xyb_mapped(
        &self,
        x_blocks: &[[i16; DCT_BLOCK_SIZE]],
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        b_blocks: &[[i16; DCT_BLOCK_SIZE]],
        xyb_full: bool,
        dc_tables: &[&HuffmanEncodeTable],
        ac_tables: &[&HuffmanEncodeTable],
        dc_sel: [u8; 3],
        ac_sel: [u8; 3],
    ) -> Result<Vec<u8>> {
        let width = self.width as usize;
        let height = self.height as usize;
        let xy_blocks_w = width.div_ceil(8);
        let xy_blocks_h = height.div_ceil(8);
        const ZERO_BLOCK: [i16; DCT_BLOCK_SIZE] = [0i16; DCT_BLOCK_SIZE];

        let total_blocks = x_blocks.len() + y_blocks.len() + b_blocks.len();
        let mut encoder = EntropyEncoder::with_capacity(total_blocks * 3);
        for (slot, t) in dc_tables.iter().enumerate() {
            encoder.set_dc_table(slot, t);
        }
        for (slot, t) in ac_tables.iter().enumerate() {
            encoder.set_ac_table(slot, t);
        }
        if self.restart_interval > 0 {
            encoder.set_restart_interval(self.restart_interval);
        }

        let d0 = dc_sel[0] as usize;
        let a0 = ac_sel[0] as usize;
        let d1 = dc_sel[1] as usize;
        let a1 = ac_sel[1] as usize;
        let d2 = dc_sel[2] as usize;
        let a2 = ac_sel[2] as usize;

        let mut mcu_idx = 0usize;
        if xyb_full {
            let total_mcus = xy_blocks_w * xy_blocks_h;
            for by in 0..xy_blocks_h {
                for bx in 0..xy_blocks_w {
                    let idx = by * xy_blocks_w + bx;
                    encoder.encode_block(x_blocks.get(idx).unwrap_or(&ZERO_BLOCK), 0, d0, a0);
                    encoder.encode_block(y_blocks.get(idx).unwrap_or(&ZERO_BLOCK), 1, d1, a1);
                    encoder.encode_block(b_blocks.get(idx).unwrap_or(&ZERO_BLOCK), 2, d2, a2);
                    mcu_idx += 1;
                    if mcu_idx < total_mcus {
                        encoder.check_restart();
                    }
                }
            }
        } else {
            let mcu_h = xy_blocks_w.div_ceil(2);
            let mcu_v = xy_blocks_h.div_ceil(2);
            let total_mcus = mcu_h * mcu_v;
            for mcu_y in 0..mcu_v {
                for mcu_x in 0..mcu_h {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let bx = mcu_x * 2 + dx;
                            let by = mcu_y * 2 + dy;
                            let block = if bx < xy_blocks_w && by < xy_blocks_h {
                                &x_blocks[by * xy_blocks_w + bx]
                            } else {
                                &ZERO_BLOCK
                            };
                            encoder.encode_block(block, 0, d0, a0);
                        }
                    }
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let bx = mcu_x * 2 + dx;
                            let by = mcu_y * 2 + dy;
                            let block = if bx < xy_blocks_w && by < xy_blocks_h {
                                &y_blocks[by * xy_blocks_w + bx]
                            } else {
                                &ZERO_BLOCK
                            };
                            encoder.encode_block(block, 1, d1, a1);
                        }
                    }
                    encoder.encode_block(&b_blocks[mcu_y * mcu_h + mcu_x], 2, d2, a2);
                    mcu_idx += 1;
                    if mcu_idx < total_mcus {
                        encoder.check_restart();
                    }
                }
            }
        }

        Ok(encoder.finish())
    }

    /// Encodes XYB Full raster-ordered blocks using optimized Huffman tables.
    /// All three components are at the same resolution — 1 block per component per MCU.
    pub(crate) fn encode_with_tables_shared_full(
        &self,
        x_blocks: &[[i16; DCT_BLOCK_SIZE]],
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        b_blocks: &[[i16; DCT_BLOCK_SIZE]],
        dc_table: &crate::huffman::optimize::OptimizedTable,
        ac_table: &crate::huffman::optimize::OptimizedTable,
    ) -> Result<Vec<u8>> {
        let width = self.width as usize;
        let height = self.height as usize;
        let blocks_w = (width + 7) / 8;
        let blocks_h = (height + 7) / 8;

        const ZERO_BLOCK: [i16; DCT_BLOCK_SIZE] = [0i16; DCT_BLOCK_SIZE];

        let total_blocks = x_blocks.len() + y_blocks.len() + b_blocks.len();
        let mut encoder = EntropyEncoder::with_capacity(total_blocks * 3);

        // Single shared (dc, ac) table at slot 0 (matches XYB DHT layout).
        encoder.set_dc_table(0, &dc_table.table);
        encoder.set_ac_table(0, &ac_table.table);

        if self.restart_interval > 0 {
            encoder.set_restart_interval(self.restart_interval);
        }

        let total_mcus = blocks_w * blocks_h;
        let mut mcu_idx = 0;

        for by in 0..blocks_h {
            for bx in 0..blocks_w {
                let idx = by * blocks_w + bx;
                let x_block = x_blocks.get(idx).unwrap_or(&ZERO_BLOCK);
                let y_block = y_blocks.get(idx).unwrap_or(&ZERO_BLOCK);
                let b_block = b_blocks.get(idx).unwrap_or(&ZERO_BLOCK);

                // Per-component DC predictors at slots 0/1/2; shared Huffman tables at slot 0.
                encoder.encode_block(x_block, 0, 0, 0);
                encoder.encode_block(y_block, 1, 0, 0);
                encoder.encode_block(b_block, 2, 0, 0);

                mcu_idx += 1;
                if mcu_idx < total_mcus {
                    encoder.check_restart();
                }
            }
        }

        Ok(encoder.finish())
    }

    /// Encodes XYB raster-ordered blocks using optimized Huffman tables.
    pub(crate) fn encode_with_tables_xyb_raster(
        &self,
        x_blocks: &[[i16; DCT_BLOCK_SIZE]],
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        b_blocks: &[[i16; DCT_BLOCK_SIZE]],
        dc_table: &crate::huffman::optimize::OptimizedTable,
        ac_table: &crate::huffman::optimize::OptimizedTable,
    ) -> Result<Vec<u8>> {
        let width = self.width as usize;
        let height = self.height as usize;

        // X and Y are full resolution
        let xy_blocks_w = (width + 7) / 8;
        let xy_blocks_h = (height + 7) / 8;

        // B is 2x2 downsampled
        let b_blocks_w = (width + 15) / 16;
        let b_blocks_h = (height + 15) / 16;

        // MCU is 16x16 pixels
        let mcu_h = (xy_blocks_w + 1) / 2;
        let mcu_v = (xy_blocks_h + 1) / 2;

        // Zero block for padding
        const ZERO_BLOCK: [i16; DCT_BLOCK_SIZE] = [0i16; DCT_BLOCK_SIZE];

        // Estimate output size (~3 bytes/block average; Vec doubles if more needed)
        let total_blocks = x_blocks.len() + y_blocks.len() + b_blocks.len();
        let mut encoder = EntropyEncoder::with_capacity(total_blocks * 3);

        // Use the same optimized table for all components
        encoder.set_dc_table(0, &dc_table.table);
        encoder.set_ac_table(0, &ac_table.table);

        if self.restart_interval > 0 {
            encoder.set_restart_interval(self.restart_interval);
        }

        let total_mcus = mcu_h * mcu_v;
        let mut mcu_idx = 0;

        for mcu_y in 0..mcu_v {
            for mcu_x in 0..mcu_h {
                // X blocks (4 per MCU in 2x2 arrangement)
                for dy in 0..2 {
                    for dx in 0..2 {
                        let bx = mcu_x * 2 + dx;
                        let by = mcu_y * 2 + dy;
                        let block = if bx < xy_blocks_w && by < xy_blocks_h {
                            let idx = by * xy_blocks_w + bx;
                            &x_blocks[idx]
                        } else {
                            &ZERO_BLOCK
                        };
                        encoder.encode_block(block, 0, 0, 0);
                    }
                }

                // Y blocks (4 per MCU in 2x2 arrangement)
                for dy in 0..2 {
                    for dx in 0..2 {
                        let bx = mcu_x * 2 + dx;
                        let by = mcu_y * 2 + dy;
                        let block = if bx < xy_blocks_w && by < xy_blocks_h {
                            let idx = by * xy_blocks_w + bx;
                            &y_blocks[idx]
                        } else {
                            &ZERO_BLOCK
                        };
                        encoder.encode_block(block, 1, 0, 0);
                    }
                }

                // B block (1 per MCU)
                let b_block = if mcu_x < b_blocks_w && mcu_y < b_blocks_h {
                    let idx = mcu_y * b_blocks_w + mcu_x;
                    &b_blocks[idx]
                } else {
                    &ZERO_BLOCK
                };
                encoder.encode_block(b_block, 2, 0, 0);

                // Only check restart if not the last MCU
                mcu_idx += 1;
                if mcu_idx < total_mcus {
                    encoder.check_restart();
                }
            }
        }

        Ok(encoder.finish())
    }

    /// Encodes XYB raster-ordered blocks using standard (non-optimized) Huffman tables.
    #[allow(dead_code)] // XYB block-based encoding path (not yet integrated)
    pub(crate) fn encode_with_tables_xyb_standard_raster(
        &self,
        x_blocks: &[[i16; DCT_BLOCK_SIZE]],
        y_blocks: &[[i16; DCT_BLOCK_SIZE]],
        b_blocks: &[[i16; DCT_BLOCK_SIZE]],
    ) -> Result<Vec<u8>> {
        let width = self.width as usize;
        let height = self.height as usize;

        // X and Y are full resolution
        let xy_blocks_w = (width + 7) / 8;
        let xy_blocks_h = (height + 7) / 8;

        // B is 2x2 downsampled
        let b_blocks_w = (width + 15) / 16;
        let b_blocks_h = (height + 15) / 16;

        // MCU is 16x16 pixels
        let mcu_h = (xy_blocks_w + 1) / 2;
        let mcu_v = (xy_blocks_h + 1) / 2;

        // Zero block for padding
        const ZERO_BLOCK: [i16; DCT_BLOCK_SIZE] = [0i16; DCT_BLOCK_SIZE];

        // Estimate output size (~3 bytes/block average; Vec doubles if more needed)
        let total_blocks = x_blocks.len() + y_blocks.len() + b_blocks.len();
        let mut encoder = EntropyEncoder::with_capacity(total_blocks * 3);

        // Use standard luminance tables for all components in XYB mode
        encoder.set_dc_table(0, HuffmanEncodeTable::std_dc_luminance());
        encoder.set_ac_table(0, HuffmanEncodeTable::std_ac_luminance());

        if self.restart_interval > 0 {
            encoder.set_restart_interval(self.restart_interval);
        }

        let total_mcus = mcu_h * mcu_v;
        let mut mcu_idx = 0;

        for mcu_y in 0..mcu_v {
            for mcu_x in 0..mcu_h {
                // X blocks (4 per MCU in 2x2 arrangement)
                for dy in 0..2 {
                    for dx in 0..2 {
                        let bx = mcu_x * 2 + dx;
                        let by = mcu_y * 2 + dy;
                        let block = if bx < xy_blocks_w && by < xy_blocks_h {
                            let idx = by * xy_blocks_w + bx;
                            &x_blocks[idx]
                        } else {
                            &ZERO_BLOCK
                        };
                        encoder.encode_block(block, 0, 0, 0);
                    }
                }

                // Y blocks (4 per MCU in 2x2 arrangement)
                for dy in 0..2 {
                    for dx in 0..2 {
                        let bx = mcu_x * 2 + dx;
                        let by = mcu_y * 2 + dy;
                        let block = if bx < xy_blocks_w && by < xy_blocks_h {
                            let idx = by * xy_blocks_w + bx;
                            &y_blocks[idx]
                        } else {
                            &ZERO_BLOCK
                        };
                        encoder.encode_block(block, 1, 0, 0);
                    }
                }

                // B block (1 per MCU)
                let b_block = if mcu_x < b_blocks_w && mcu_y < b_blocks_h {
                    let idx = mcu_y * b_blocks_w + mcu_x;
                    &b_blocks[idx]
                } else {
                    &ZERO_BLOCK
                };
                encoder.encode_block(b_block, 2, 0, 0);

                // Only check restart if not the last MCU
                mcu_idx += 1;
                if mcu_idx < total_mcus {
                    encoder.check_restart();
                }
            }
        }

        Ok(encoder.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_mask(coeffs: &[i16; 64]) -> u64 {
        let mut mask = 0u64;
        for i in 0..64 {
            if coeffs[i] != 0 {
                mask |= 1u64 << i;
            }
        }
        mask
    }

    #[test]
    fn test_build_nonzero_mask_all_positions() {
        // Single nonzero at each of 64 positions
        for pos in 0..64 {
            let mut b = [0i16; 64];
            b[pos] = 1;
            let expected = 1u64 << pos;
            let got = build_nonzero_mask(&b);
            assert_eq!(
                got, expected,
                "pos {pos}: expected {expected:#066b}, got {got:#066b}"
            );
        }
    }

    #[test]
    fn test_build_nonzero_mask_patterns() {
        // All zeros
        assert_eq!(build_nonzero_mask(&[0i16; 64]), 0);

        // All nonzero
        let mut all = [0i16; 64];
        for i in 0..64 {
            all[i] = (i as i16) + 1;
        }
        assert_eq!(build_nonzero_mask(&all), u64::MAX);

        // Alternating
        let mut alt = [0i16; 64];
        for i in (0..64).step_by(2) {
            alt[i] = 42;
        }
        assert_eq!(build_nonzero_mask(&alt), reference_mask(&alt));

        // Negative values
        let mut neg = [0i16; 64];
        for i in 8..16 {
            neg[i] = -1;
        }
        assert_eq!(build_nonzero_mask(&neg), reference_mask(&neg));
    }

    #[test]
    fn test_build_nonzero_mask_scalar_matches_dispatch() {
        // Verify scalar fallback matches dispatcher on multiple patterns
        let patterns: &[[i16; 64]] = &[
            [0i16; 64],
            {
                let mut b = [0i16; 64];
                b[0] = 100;
                b[1] = -50;
                b[8] = 20;
                b[63] = 5;
                b
            },
            {
                let mut b = [0i16; 64];
                for i in 0..64 {
                    b[i] = if i % 3 == 0 { (i as i16) - 20 } else { 0 };
                }
                b
            },
        ];

        for (idx, block) in patterns.iter().enumerate() {
            let scalar = scalar_build_nonzero_mask(block);
            let dispatch = build_nonzero_mask(block);
            assert_eq!(
                scalar, dispatch,
                "pattern {idx}: scalar and dispatch disagree"
            );
        }
    }
}
