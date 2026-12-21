//! Fused parallel decode: entropy decode + IDCT in a single parallel pass.
//!
//! When DRI is MCU-row-aligned (`restart_interval % mcu_cols == 0`), segments
//! map to disjoint pixel rows. This lets each thread entropy-decode and IDCT
//! immediately (data is cache-hot in L1/L2), writing pixel values directly.
//!
//! ## Paths
//!
//! - **4:4:4 / grayscale**: Single pass — decode → IDCT → color convert → RGB
//! - **4:2:0 + NearestNeighbor**: Single pass — decode → IDCT → fused box upsample+CC → RGB
//! - **4:2:0 + fancy upsample**: Single pass with double-buffered extended chroma strips.
//!   Each thread processes MCU rows with a 1-row lag for ±1 chroma context. Boundary
//!   fixup pass after all threads complete corrects the 2 rows per segment junction
//!   where edge replication was used.
//! - **4:2:2 (h2v1)**: Single pass — decode → IDCT → horizontal upsample Cb/Cr → CC → RGB.
//!   No vertical subsampling, so no cross-segment boundary fixup needed.
//!
//! ## Adaptive Segment Grouping
//!
//! Fine-grained DRI (1 MCU row) is grouped adaptively based on thread count:
//! `rows_per_group = max(1, total_markers / (2 * num_threads))` gives 2× oversubscription
//! for load balancing.

use crate::entropy::EntropyDecoder;
use crate::error::{Error, Result, ScanRead};
use crate::foundation::alloc::{
    checked_size_2d, try_alloc_zeroed_bytes_pref, try_clone_slice, try_with_capacity,
};
use crate::foundation::consts::{DCT_BLOCK_SIZE, MAX_HUFFMAN_TABLES};
use crate::huffman::HuffmanDecodeTable;
use crate::quant::dequantize_unzigzag_i32_into_partial;

use super::idct_int::{idct_int_tiered, idct_int_tiered_libjpeg, idct_int_tiered_q3};

#[inline]
fn select_fused_idct(
    idct_method: IdctMethod,
    is_q3: bool,
) -> (fn(&mut [i32; 64], &mut [i16], usize, u8), bool) {
    if is_q3 {
        return (idct_int_tiered_q3, false);
    }
    let f: fn(&mut [i32; 64], &mut [i16], usize, u8) = match idct_method {
        IdctMethod::Libjpeg | IdctMethod::Fractional => idct_int_tiered_libjpeg,
        IdctMethod::Jpegli => idct_int_tiered,
        // Never called: LibjpegFast blocks take the fused JDCT_IFAST kernel.
        IdctMethod::LibjpegFast => idct_int_tiered_libjpeg,
    };
    (f, idct_method == IdctMethod::LibjpegFast)
}
use super::rst_scan::compute_segments;
#[derive(Default)]
pub(super) struct NativeWaveScratch {
    pub y: Vec<i16>,
    pub cb: Vec<i16>,
    pub cr: Vec<i16>,
}

type Worker = std::sync::Mutex<NativeWaveScratch>;

/// Peak owned storage beyond the output wave, including one padded
/// MCU strip per segment slot and a pair of upsampled chroma rows.
/// Charge each Huffman slot for the maximum symbol and fast AC tables.
pub(super) fn wave_overhead(
    width: usize,
    strip_bytes: usize,
    slots: usize,
    segments: usize,
) -> u64 {
    use core::mem::size_of;
    let huffman =
        size_of::<Option<HuffmanDecodeTable>>() + 256 + (2 << HuffmanDecodeTable::FAST_BITS);
    let geometry = 3 * (128 + size_of::<(usize, u8, u8)>() + 4 * size_of::<usize>());
    (geometry
        + 2 * MAX_HUFFMAN_TABLES * huffman
        + 2 * segments * size_of::<usize>()
        + slots * (strip_bytes + size_of::<Worker>())
        + 4 * width) as u64
}

/// Max chroma strip width for stack-allocated scratch in triangle upsampling.
/// Covers images up to 8192px wide (chroma width 4096 at 4:2:0).
const MAX_UPSAMPLE_SCRATCH: usize = 4096;
use super::color_model::ChromaLayout;
use super::{ChromaUpsampling, DecodeWarning, IdctMethod};
use crate::color::planes::{Layout8, RowKernel};

use super::parser::JpegParser;

use rayon::prelude::*;

/// Minimum restart segments to justify parallel overhead.
const MIN_SEGMENTS: usize = 4;

/// Minimum total MCUs to justify parallel decode.
const MIN_BLOCKS: usize = 1024;

/// Minimum grouped segments to justify parallel overhead.
const MIN_FUSED_SEGMENTS: usize = 4;

/// Check if parallel decode should be used for this image.
pub(super) fn should_use_parallel(
    restart_interval: u16,
    total_mcus: usize,
    num_rst_markers: usize,
) -> bool {
    if restart_interval == 0 {
        return false;
    }
    let num_segments = num_rst_markers + 1;
    if num_segments < MIN_SEGMENTS {
        return false;
    }
    total_mcus >= MIN_BLOCKS
}

/// Result of a fused decode function: (result, ac_overflow, invalid_huffman, truncation_mcu, padding_error, total_mcus)
type FusedDecodeResult = Result<(FusedResult, bool, bool, Option<u32>, bool, u32)>;

/// Result of fused parallel decode — always single-pass RGB.
pub(super) struct FusedResult(pub Vec<u8>);

/// The fused kernel serving a frame (see `try_fused_parallel_decode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FusedKernel {
    /// Grayscale or 4:4:4: one block per component per MCU.
    Full,
    /// 4:2:2 / 4:2:0, nearest-neighbour: chroma replicated by the row kernel.
    Box,
    /// 4:2:2, triangle filter: horizontal-only upsampling.
    H2v1,
    /// 4:2:0, triangle filter: extended chroma strips plus a boundary fix-up.
    Fancy,
    /// `C2H2V2` (`2x2, 2x2, 1x1`), nearest-neighbour: only comp 2 replicated.
    C2H2v2Box,
    /// `C2H2V2` (`2x2, 2x2, 1x1`), triangle filter: only comp 2 upsampled + boundary fixup.
    C2H2v2Fancy,
}

/// Warnings collected from a single segment decode.
struct SegmentWarnings {
    had_ac_overflow: bool,
    had_invalid_huffman: bool,
    truncation_mcu: Option<u32>,
    had_padding_error: bool,
}

impl SegmentWarnings {
    /// Wave reads return no warnings, so under Strict a segment refuses what
    /// fused decoding's `JpegParser::warn` would. A Strict segment never
    /// rewinds a padding block or recovers a Huffman code, and the wave
    /// admits a Strict scan only when a marker ends every segment, where
    /// the bit reader pads with zero bits instead of reporting a cut. An AC
    /// run past the block is what is left.
    fn refuse_under_strict(&self, strict: bool) -> Result<()> {
        if strict && self.had_ac_overflow {
            return Err(Error::invalid_jpeg_data(
                "AC coefficient index out of bounds",
            ));
        }
        Ok(())
    }
}

impl<'a> JpegParser<'a> {
    /// Try fused parallel decode for baseline JPEG with MCU-row-aligned DRI.
    ///
    /// Returns `Ok(true)` if fused decode was used, `Ok(false)` to fall through
    /// to existing parallel or sequential paths.
    pub(super) fn try_fused_parallel_decode(
        &mut self,
        scan_components: &[(usize, u8, u8)],
        stop: &dyn enough::Stop,
    ) -> Result<bool> {
        use super::rst_scan::scan_rst_markers;

        // Quick eligibility checks
        if self.decode_mode == super::parser::DecodeMode::Coefficient {
            return Ok(false); // Need coefficient storage for f32/transform/dequant_bias paths
        }
        if self.num_threads == 1 {
            return Ok(false);
        }
        if self.restart_interval == 0 {
            return Ok(false);
        }
        // Fused parallel kernels write packed 8-bit RGB. For a YCbCr frame,
        // grayscale output is the Y plane itself, not the BT.601 luma of
        // clamped RGB, so stay on the streaming or fast-integer path.
        if self.streaming_output_format == Some(crate::types::PixelFormat::Gray)
            && self.color_model == super::color_model::ColorModel::YCbCr
        {
            return Ok(false);
        }

        let num_comps = self.num_components as usize;
        // Like the streaming path, this renders the WHOLE frame from ONE scan by
        // walking the frame's interleaved MCU grid. That only reads the
        // bitstream correctly when the scan carries every frame component
        // (ISO/IEC 10918-1 A.2.3). A sequential frame split into per-component
        // non-interleaved scans (`Ns=1`, A.2.2) must go to the buffered path.
        if scan_components.len() != num_comps {
            return Ok(false);
        }

        // The fused kernel and its row conversion follow from the colour model
        // and sampling shape decided at SOF, before anything is charged or
        // allocated: grayscale and 4:4:4 (1x1 chroma) take the 4:4:4 kernel;
        // 4:2:2 / 4:2:0 take the box kernel for nearest-neighbour and the h2v1
        // / fancy kernels for the triangle filter. Every other model or shape
        // (XYB, CMYK, oversampled grayscale, 4:4:0, 4:1:1, fractional or
        // asymmetric sampling) stays on the sequential paths.
        let Some(layout) = self.plan().mcu_kernel() else {
            return Ok(false);
        };
        let fused = match (layout, self.chroma_upsampling) {
            (ChromaLayout::Gray | ChromaLayout::S444, _) => FusedKernel::Full,
            (ChromaLayout::H2V1 | ChromaLayout::H2V2, ChromaUpsampling::NearestNeighbor) => {
                FusedKernel::Box
            }
            (ChromaLayout::H2V1, ChromaUpsampling::Triangle) => FusedKernel::H2v1,
            (ChromaLayout::H2V2, ChromaUpsampling::Triangle) => FusedKernel::Fancy,
            (ChromaLayout::C2H2V2, ChromaUpsampling::NearestNeighbor) => FusedKernel::C2H2v2Box,
            (ChromaLayout::C2H2V2, ChromaUpsampling::Triangle) => FusedKernel::C2H2v2Fancy,
            _ => return Ok(false),
        };
        let Some(kernel) = self.color_model.row_kernel(Layout8::Rgb, self.idct_method) else {
            return Ok(false);
        };

        // Calculate MCU grid
        let max_h_samp = (0..num_comps)
            .map(|i| self.components[i].h_samp_factor)
            .max()
            .unwrap_or(1) as usize;
        let max_v_samp = (0..num_comps)
            .map(|i| self.components[i].v_samp_factor)
            .max()
            .unwrap_or(1) as usize;
        let mcu_width = max_h_samp * 8;
        // The kernels below re-derive the chroma ratio from the component
        // factors; the gate admitted only shapes where that is exact.
        debug_assert!(
            num_comps == 1
                || self.shape.chroma == ChromaLayout::C2H2V2
                || (
                    max_h_samp / self.components[1].h_samp_factor as usize,
                    max_v_samp / self.components[1].v_samp_factor as usize
                ) == self.shape.chroma_ratios(),
            "fused gate admitted a shape whose ratios disagree with FrameShape"
        );
        let mcu_height = max_v_samp * 8;
        let mcu_cols = (self.width as usize + mcu_width - 1) / mcu_width;
        let mcu_rows = (self.height as usize + mcu_height - 1) / mcu_height;
        let total_mcus = mcu_cols * mcu_rows;

        if total_mcus < 1024 {
            return Ok(false);
        }

        // MCU-row alignment gate
        let ri = self.restart_interval as usize;
        if ri == 0 || ri % mcu_cols != 0 {
            return Ok(false);
        }

        // SIMD RST scan
        let expected_markers = total_mcus / ri;
        let scan_data = &self.data[self.position..];
        let rst_result = scan_rst_markers(scan_data, expected_markers);

        if rst_result.markers.is_empty() {
            return Ok(false);
        }
        // Segments split at marker positions whatever their numbers, so a
        // misnumbered marker that Strict refuses is left to the sequential
        // decoder, which refuses it at the same place.
        let rst_resyncs = super::rst_scan::misnumbered(&rst_result.markers);
        if rst_resyncs != 0 && !self.strictness.recovers_data_errors() {
            return Ok(false);
        }

        // Compute raw segments (one per restart interval)
        let (mut seg_starts, mut seg_ends) =
            compute_segments(&rst_result.markers, rst_result.entropy_end, scan_data.len());
        // A cut scan lacks the intervals after its last marker. Each gets an
        // empty segment whose blocks decode `Truncated` and zero-fill, as the
        // sequential decoder's do once its restart resync runs out of data;
        // otherwise the cut segment would decode them from its padding bits.
        let intervals = total_mcus.div_ceil(ri);
        if seg_starts.len() < intervals {
            seg_starts.resize(intervals, scan_data.len());
            seg_ends.resize(intervals, scan_data.len());
        }
        let num_raw_segments = seg_starts.len();

        // Compute group_stride from parallel strategy
        let group_stride = match self.parallel_strategy {
            super::config::ParallelStrategy::PerSegment => 1,
            super::config::ParallelStrategy::FixedStride(s) => s.max(1),
            super::config::ParallelStrategy::Grouped { groups_per_thread } => {
                let pool = rayon::current_num_threads();
                let target = pool * groups_per_thread.max(1);
                (num_raw_segments + target - 1) / target.max(1)
            }
            super::config::ParallelStrategy::Auto => {
                if num_raw_segments <= 16 {
                    1
                } else {
                    let pool = rayon::current_num_threads();
                    let target = pool * 2;
                    (num_raw_segments + target - 1) / target.max(1)
                }
            }
        }
        .max(1);

        // If grouping produces too few rayon tasks, fall back to stride=1
        // rather than disabling fused decode (which would use a different
        // code path that handles segment boundaries differently).
        let group_stride = {
            let grouped = (num_raw_segments + group_stride - 1) / group_stride;
            if grouped < MIN_FUSED_SEGMENTS && num_raw_segments >= MIN_FUSED_SEGMENTS {
                1
            } else {
                group_stride
            }
        };
        let num_segments = (num_raw_segments + group_stride - 1) / group_stride;

        // Threshold check (uses raw segment count, not grouped)
        if !should_use_parallel(self.restart_interval, total_mcus, rst_result.markers.len()) {
            return Ok(false);
        }
        if num_segments < MIN_FUSED_SEGMENTS {
            return Ok(false);
        }

        // Check for missing DHT
        {
            let mut any_missing = false;
            for (_comp_idx, dc_table, ac_table) in scan_components {
                let dc_idx = (*dc_table as usize).min(MAX_HUFFMAN_TABLES - 1);
                let ac_idx = (*ac_table as usize).min(MAX_HUFFMAN_TABLES - 1);
                if self.dc_tables[dc_idx].is_none() || self.ac_tables[ac_idx].is_none() {
                    any_missing = true;
                    break;
                }
            }
            if any_missing {
                self.warn(DecodeWarning::MissingHuffmanTables)?;
            }
        }

        // Every fused path below allocates one `width * height * 3` output
        // buffer sized from the (untrusted) SOF dimensions. Charge it once
        // here, where `&mut self` is available (the four workers take `&self`).
        // This IS the fused path's output buffer, so `to_pixels` does not
        // charge again for it; the per-segment strips the workers allocate are
        // O(width) and are not charged (see `JpegParser::charge_memory`).
        {
            let rgb_size = checked_size_2d(self.width as usize, self.height as usize)
                .and_then(|s| checked_size_2d(s, 3))?;
            self.charge_memory(rgb_size, "pixel output buffer")?;
        }

        // Run the selected fused kernel.
        let chroma_upsampling = self.chroma_upsampling;
        let idct_method = self.idct_method;
        let (result, any_ac, any_huff, first_trunc, any_pad, total_mcus) = match fused {
            FusedKernel::Full => self.decode_fused_444(
                scan_components,
                scan_data,
                &seg_starts,
                &seg_ends,
                num_segments,
                mcu_cols,
                mcu_rows,
                max_h_samp,
                max_v_samp,
                ri,
                group_stride,
                idct_method,
                kernel,
                stop,
            )?,
            FusedKernel::Box => self.decode_fused_subsampled_box(
                scan_components,
                scan_data,
                &seg_starts,
                &seg_ends,
                num_segments,
                mcu_cols,
                mcu_rows,
                max_h_samp,
                max_v_samp,
                ri,
                group_stride,
                chroma_upsampling,
                idct_method,
                kernel,
                stop,
            )?,
            FusedKernel::Fancy => self.decode_fused_subsampled_fancy(
                scan_components,
                scan_data,
                &seg_starts,
                &seg_ends,
                num_segments,
                mcu_cols,
                mcu_rows,
                max_h_samp,
                max_v_samp,
                ri,
                group_stride,
                chroma_upsampling,
                idct_method,
                kernel,
                stop,
            )?,
            FusedKernel::H2v1 => self.decode_fused_subsampled_h2v1(
                scan_components,
                scan_data,
                &seg_starts,
                &seg_ends,
                num_segments,
                mcu_cols,
                mcu_rows,
                max_h_samp,
                max_v_samp,
                ri,
                group_stride,
                chroma_upsampling,
                idct_method,
                kernel,
                stop,
            )?,
            FusedKernel::C2H2v2Box | FusedKernel::C2H2v2Fancy => self.decode_fused_c2h2v2(
                scan_components,
                scan_data,
                &seg_starts,
                &seg_ends,
                num_segments,
                mcu_cols,
                mcu_rows,
                ri,
                group_stride,
                matches!(fused, FusedKernel::C2H2v2Fancy),
                idct_method,
                kernel,
                stop,
            )?,
        };

        // Advance position past entropy data
        self.position += rst_result.entropy_end;

        // Emit warnings
        if let Some(at_mcu) = first_trunc {
            self.warn(DecodeWarning::TruncatedScan {
                blocks_decoded: at_mcu,
                blocks_expected: total_mcus,
            })?;
        }
        if any_pad {
            self.warn(DecodeWarning::PaddingBlockError)?;
        }
        if any_ac {
            self.warn(DecodeWarning::AcIndexOverflow)?;
        }
        if any_huff {
            self.warn(DecodeWarning::InvalidHuffmanCode)?;
        }
        if rst_resyncs > 0 {
            self.warn(DecodeWarning::RestartMarkerResync { count: rst_resyncs })?;
        }

        self.fused_result = Some(result);
        Ok(true)
    }

    /// Build Huffman table arrays for thread-safe parallel access.
    fn build_huffman_tables(
        &self,
        scan_components: &[(usize, u8, u8)],
    ) -> (
        Vec<Option<HuffmanDecodeTable>>,
        Vec<Option<HuffmanDecodeTable>>,
    ) {
        let dc_tables: Vec<Option<HuffmanDecodeTable>> = (0..MAX_HUFFMAN_TABLES)
            .map(|idx| {
                self.dc_tables[idx].clone().or_else(|| {
                    let needed = scan_components
                        .iter()
                        .any(|(_, dc, _)| (*dc as usize).min(MAX_HUFFMAN_TABLES - 1) == idx);
                    if needed {
                        Some(if idx == 0 {
                            HuffmanDecodeTable::std_dc_luminance().clone()
                        } else {
                            HuffmanDecodeTable::std_dc_chrominance().clone()
                        })
                    } else {
                        None
                    }
                })
            })
            .collect();

        let ac_tables: Vec<Option<HuffmanDecodeTable>> = (0..MAX_HUFFMAN_TABLES)
            .map(|idx| {
                self.ac_tables[idx].clone().or_else(|| {
                    let needed = scan_components
                        .iter()
                        .any(|(_, _, ac)| (*ac as usize).min(MAX_HUFFMAN_TABLES - 1) == idx);
                    if needed {
                        Some(if idx == 0 {
                            HuffmanDecodeTable::std_ac_luminance().clone()
                        } else {
                            HuffmanDecodeTable::std_ac_chrominance().clone()
                        })
                    } else {
                        None
                    }
                })
            })
            .collect();

        (dc_tables, ac_tables)
    }

    /// Set up an EntropyDecoder with Huffman tables for a segment.
    fn setup_segment_decoder<'d, 't>(
        seg_data: &'d [u8],
        scan_comps: &[(usize, u8, u8)],
        dc_tables: &'t [Option<HuffmanDecodeTable>],
        ac_tables: &'t [Option<HuffmanDecodeTable>],
        lenient: bool,
        permissive_rst: bool,
    ) -> EntropyDecoder<'d, 't> {
        let mut decoder = EntropyDecoder::new(seg_data);
        if lenient {
            decoder.set_lenient(true);
        }
        if permissive_rst {
            decoder.set_permissive_rst(true);
        }
        for (_, dc_table, ac_table) in scan_comps {
            let dc_idx = (*dc_table as usize).min(MAX_HUFFMAN_TABLES - 1);
            let ac_idx = (*ac_table as usize).min(MAX_HUFFMAN_TABLES - 1);
            if let Some(t) = &dc_tables[dc_idx] {
                decoder.set_dc_table(dc_idx, t);
            }
            if let Some(t) = &ac_tables[ac_idx] {
                decoder.set_ac_table(ac_idx, t);
            }
        }
        decoder
    }

    /// Compute MCU range for a grouped segment.
    ///
    /// Each grouped segment covers `group_stride` restart intervals.
    fn segment_mcu_range(
        seg_idx: usize,
        num_segments: usize,
        ri: usize,
        group_stride: usize,
        total_mcus: usize,
    ) -> (usize, usize) {
        let mcus_per_group = ri * group_stride;
        let mcu_start = seg_idx * mcus_per_group;
        let mcu_end = if seg_idx + 1 == num_segments {
            total_mcus
        } else {
            ((seg_idx + 1) * mcus_per_group).min(total_mcus)
        };
        (mcu_start, mcu_end)
    }

    /// Single-pass fused decode for 4:4:4 and grayscale.
    ///
    /// Each thread: entropy decode → dequant → IDCT → color convert → write RGB.
    #[allow(clippy::too_many_arguments)]
    fn decode_fused_444(
        &self,
        scan_components: &[(usize, u8, u8)],
        scan_data: &[u8],
        seg_starts: &[usize],
        seg_ends: &[usize],
        _num_segments: usize,
        mcu_cols: usize,
        mcu_rows: usize,
        _max_h_samp: usize,
        _max_v_samp: usize,
        ri: usize,
        group_stride: usize,
        idct_method: IdctMethod,
        kernel: RowKernel,
        stop: &dyn enough::Stop,
    ) -> FusedDecodeResult {
        // Rows below are addressed at 3 bytes per pixel.
        debug_assert_eq!(kernel.layout(), Layout8::Rgb);
        let width = self.width as usize;
        let height = self.height as usize;
        let num_comps = self.num_components as usize;
        let total_mcus = mcu_cols * mcu_rows;
        let num_raw_segments = seg_starts.len();
        let strip_width = mcu_cols * 8; // padded width

        // Select IDCT function
        let (idct_fn, fast_integer) = select_fused_idct(idct_method, kernel.is_q3());

        // Build thread-safe Huffman tables
        let (dc_tables, ac_tables) = self.build_huffman_tables(scan_components);

        // Get quant tables
        let quant_tables: Vec<&[u16; DCT_BLOCK_SIZE]> = (0..num_comps)
            .map(|ci| {
                self.quant_tables[self.components[ci].quant_table_idx as usize]
                    .as_ref()
                    .ok_or_else(|| Error::internal("missing quantization table"))
            })
            .collect::<Result<_>>()?;

        let scan_comps: Vec<(usize, u8, u8)> = scan_components.to_vec();
        let lenient = self.strictness.lenient_entropy_recovery();
        let permissive_rst = self.strictness.recovers_data_errors();
        let strict = self.strictness.is_strict();

        // Pre-compute per-component actual block counts for padding detection.
        // 4:4:4: all components have h_samp=1, v_samp=1, so actual_blocks = ceil(dim/8).
        let actual_blocks_h: Vec<usize> = scan_comps
            .iter()
            .map(|(ci, _, _)| {
                let h = self.components[*ci].h_samp_factor as usize;
                let comp_w = (width * h + _max_h_samp - 1) / _max_h_samp;
                (comp_w + 7) / 8
            })
            .collect();
        let actual_blocks_v: Vec<usize> = scan_comps
            .iter()
            .map(|(ci, _, _)| {
                let v = self.components[*ci].v_samp_factor as usize;
                let comp_h = (height * v + _max_v_samp - 1) / _max_v_samp;
                (comp_h + 7) / 8
            })
            .collect();

        // Allocate RGB output
        let rgb_size = checked_size_2d(width, height).and_then(|s| checked_size_2d(s, 3))?;
        let mut rgb: Vec<u8> =
            try_alloc_zeroed_bytes_pref(self.alloc_pref, true, rgb_size, "fused 444 RGB output")?;

        // Compute bytes per pixel row for RGB
        let rgb_row_bytes = width * 3;

        // Each segment covers group_stride restart intervals = group_stride * ri MCUs
        // = group_stride * ri / mcu_cols MCU rows
        // = group_stride * (ri / mcu_cols) MCU rows (ri is MCU-row-aligned)
        let mcu_rows_per_ri = ri / mcu_cols;
        let mcu_rows_per_seg = mcu_rows_per_ri * group_stride;
        let pixel_rows_per_seg = mcu_rows_per_seg * 8; // 4:4:4: MCU height = 8

        // Split RGB output into per-segment chunks
        let seg_rgb_bytes = pixel_rows_per_seg * rgb_row_bytes;
        let rgb_chunks: Vec<&mut [u8]> = rgb.chunks_mut(seg_rgb_bytes).collect();

        // Parallel decode + IDCT + color convert
        let seg_warnings: Vec<Result<SegmentWarnings>> = rgb_chunks
            .into_par_iter()
            .enumerate()
            .map(|(group_idx, rgb_chunk)| {
                let first_raw = group_idx * group_stride;
                let last_raw_excl = ((group_idx + 1) * group_stride).min(num_raw_segments);

                let group_first_pixel_row = (first_raw * mcu_rows_per_ri) * 8;

                let mut coeffs_buf = [0i16; DCT_BLOCK_SIZE];
                let mut dequant_buf = [0i32; DCT_BLOCK_SIZE];
                let mut truncation_mcu: Option<u32> = None;
                let mut had_padding_error = false;
                let mut had_ac_overflow = false;
                let mut had_invalid_huffman = false;

                // Thread-local strip buffers (reused across sub-segments)
                let strip_pixels = strip_width * 8;
                let mut y_strip: Vec<i16> = vec![0i16; strip_pixels];
                let mut cb_strip: Vec<i16> = if num_comps >= 2 {
                    vec![0i16; strip_pixels]
                } else {
                    Vec::new()
                };
                let mut cr_strip: Vec<i16> = if num_comps >= 3 {
                    vec![0i16; strip_pixels]
                } else {
                    Vec::new()
                };

                // One MCU row of strips → RGB rows `first..first + rows` of
                // this chunk. Grayscale passes no chroma planes.
                let flush_rows = |y_strip: &[i16],
                                  cb_strip: &[i16],
                                  cr_strip: &[i16],
                                  first: usize,
                                  rows: usize,
                                  rgb_chunk: &mut [u8]| {
                    let cols = width.min(strip_width);
                    for py in 0..rows {
                        let s = py * strip_width;
                        let o = (first + py) * rgb_row_bytes;
                        if o + cols * 3 > rgb_chunk.len() {
                            break;
                        }
                        let (c1, c2) = if num_comps == 1 {
                            (&[][..], &[][..])
                        } else {
                            (&cb_strip[s..], &cr_strip[s..])
                        };
                        kernel.row(
                            &y_strip[s..s + cols],
                            c1,
                            c2,
                            &mut rgb_chunk[o..o + cols * 3],
                        );
                    }
                };

                for raw_idx in first_raw..last_raw_excl {
                    let seg_data = &scan_data[seg_starts[raw_idx]..seg_ends[raw_idx]];
                    let (mcu_start, mcu_end) =
                        Self::segment_mcu_range(raw_idx, num_raw_segments, ri, 1, total_mcus);

                    let mut decoder = Self::setup_segment_decoder(
                        seg_data,
                        &scan_comps,
                        &dc_tables,
                        &ac_tables,
                        lenient,
                        permissive_rst,
                    );
                    let mut prev_coeff_count: u8 = 64;

                    let first_mcu_row = mcu_start / mcu_cols;
                    let mut current_mcu_row = first_mcu_row;

                    for mcu_idx in mcu_start..mcu_end {
                        stop.check()?;
                        let mcu_row = mcu_idx / mcu_cols;
                        let mcu_col = mcu_idx % mcu_cols;

                        // Flush completed MCU row to RGB
                        if mcu_row != current_mcu_row {
                            let pixel_row_start =
                                (current_mcu_row * 8).saturating_sub(group_first_pixel_row);
                            let pixel_rows_this = 8.min(height.saturating_sub(current_mcu_row * 8));
                            flush_rows(
                                &y_strip,
                                &cb_strip,
                                &cr_strip,
                                pixel_row_start,
                                pixel_rows_this,
                                rgb_chunk,
                            );

                            current_mcu_row = mcu_row;
                        }

                        // Decode blocks for this MCU
                        let base_px = mcu_col * 8;

                        for (sc_idx, (comp_idx, dc_table, ac_table)) in
                            scan_comps.iter().enumerate()
                        {
                            let is_padding = mcu_col >= actual_blocks_h[sc_idx]
                                || mcu_row >= actual_blocks_v[sc_idx];
                            let padding_state = if is_padding && !strict {
                                Some(decoder.save_state())
                            } else {
                                None
                            };

                            let count = match decoder.decode_block_into(
                                &mut coeffs_buf,
                                prev_coeff_count,
                                *comp_idx,
                                *dc_table as usize,
                                *ac_table as usize,
                            ) {
                                Ok(ScanRead::Value(c)) => c,
                                Ok(end @ (ScanRead::EndOfScan | ScanRead::Truncated)) => {
                                    // A marker inside a padding block means the encoder omitted
                                    // it: rewind and let the next block read those bits. A cut
                                    // (`Truncated`) is a cut wherever it lands — rewinding would
                                    // hand the padding block's bits to the NEXT block (#92).
                                    if let Some(state) = padding_state
                                        && matches!(end, ScanRead::EndOfScan)
                                    {
                                        decoder.restore_state(state);
                                        coeffs_buf = [0i16; 64];
                                        had_padding_error = true;
                                        prev_coeff_count = 64;
                                        continue;
                                    }
                                    if truncation_mcu.is_none() {
                                        truncation_mcu = Some(mcu_idx as u32);
                                    }
                                    coeffs_buf = [0i16; 64];
                                    1
                                }
                                Err(e) => {
                                    if let Some(state) = padding_state {
                                        decoder.restore_state(state);
                                        coeffs_buf = [0i16; 64];
                                        had_padding_error = true;
                                        prev_coeff_count = 64;
                                        continue;
                                    }
                                    return Err(e);
                                }
                            };
                            prev_coeff_count = count;

                            let strip = match sc_idx {
                                0 => &mut y_strip,
                                1 => &mut cb_strip,
                                _ => &mut cr_strip,
                            };

                            if fast_integer {
                                super::idct_int::idct_int_ifast_zigzag(
                                    &coeffs_buf,
                                    count,
                                    &super::idct_int::ifast_multipliers(quant_tables[*comp_idx]),
                                    &mut strip[base_px..],
                                    strip_width,
                                );
                            } else {
                                if count <= 1 {
                                    dequant_buf[0] =
                                        coeffs_buf[0] as i32 * quant_tables[*comp_idx][0] as i32;
                                } else {
                                    dequantize_unzigzag_i32_into_partial(
                                        &coeffs_buf,
                                        quant_tables[*comp_idx],
                                        &mut dequant_buf,
                                        count,
                                    );
                                }
                                idct_fn(
                                    &mut dequant_buf,
                                    &mut strip[base_px..],
                                    strip_width,
                                    count,
                                );
                            }
                        }
                    }

                    // Flush last MCU row of this sub-segment
                    {
                        let pixel_row_start =
                            (current_mcu_row * 8).saturating_sub(group_first_pixel_row);
                        let pixel_rows_this = 8.min(height.saturating_sub(current_mcu_row * 8));
                        flush_rows(
                            &y_strip,
                            &cb_strip,
                            &cr_strip,
                            pixel_row_start,
                            pixel_rows_this,
                            rgb_chunk,
                        );
                    }

                    had_ac_overflow |= decoder.had_ac_overflow;
                    had_invalid_huffman |= decoder.had_invalid_huffman;
                }

                Ok(SegmentWarnings {
                    had_ac_overflow,
                    had_invalid_huffman,
                    truncation_mcu,
                    had_padding_error,
                })
            })
            .collect();

        let (any_ac, any_huff, first_trunc, any_pad) =
            Self::aggregate_fused_warnings(seg_warnings)?;

        Ok((
            FusedResult(rgb),
            any_ac,
            any_huff,
            first_trunc,
            any_pad,
            total_mcus as u32,
        ))
    }

    /// Single-pass fused decode for 4:2:0 + NearestNeighbor (box filter).
    ///
    /// Each thread: entropy decode → dequant → IDCT → fused box upsample+CC → write RGB.
    #[allow(clippy::too_many_arguments)]
    fn decode_fused_subsampled_box(
        &self,
        scan_components: &[(usize, u8, u8)],
        scan_data: &[u8],
        seg_starts: &[usize],
        seg_ends: &[usize],
        _num_segments: usize,
        mcu_cols: usize,
        mcu_rows: usize,
        max_h_samp: usize,
        max_v_samp: usize,
        ri: usize,
        group_stride: usize,
        _chroma_upsampling: ChromaUpsampling,
        idct_method: IdctMethod,
        kernel: RowKernel,
        stop: &dyn enough::Stop,
    ) -> FusedDecodeResult {
        // Rows below are addressed at 3 bytes per pixel.
        debug_assert_eq!(kernel.layout(), Layout8::Rgb);
        let width = self.width as usize;
        let height = self.height as usize;
        let total_mcus = mcu_cols * mcu_rows;
        let num_raw_segments = seg_starts.len();

        let y_h = self.components[0].h_samp_factor as usize;
        let y_v = self.components[0].v_samp_factor as usize;
        let _mcu_pixel_width = max_h_samp * 8;
        let mcu_pixel_height = max_v_samp * 8;

        // Strip dimensions for one MCU row
        let y_strip_width = mcu_cols * y_h * 8;
        let y_strip_height = y_v * 8;
        let c_strip_width = mcu_cols * self.components[1].h_samp_factor as usize * 8;
        let c_strip_height = self.components[1].v_samp_factor as usize * 8;

        // Select IDCT function
        let (idct_fn, fast_integer) = select_fused_idct(idct_method, kernel.is_q3());

        let (dc_tables, ac_tables) = self.build_huffman_tables(scan_components);

        let quant_tables: Vec<&[u16; DCT_BLOCK_SIZE]> = (0..3)
            .map(|ci| {
                self.quant_tables[self.components[ci].quant_table_idx as usize]
                    .as_ref()
                    .ok_or_else(|| Error::internal("missing quantization table"))
            })
            .collect::<Result<_>>()?;

        let scan_comps: Vec<(usize, u8, u8)> = scan_components.to_vec();
        let lenient = self.strictness.lenient_entropy_recovery();
        let permissive_rst = self.strictness.recovers_data_errors();
        let strict = self.strictness.is_strict();

        // Component info for sub-block iteration
        let comp_h_samps: Vec<usize> = (0..3)
            .map(|ci| self.components[ci].h_samp_factor as usize)
            .collect();
        let comp_v_samps: Vec<usize> = (0..3)
            .map(|ci| self.components[ci].v_samp_factor as usize)
            .collect();

        // Pre-compute per-component actual block counts for padding detection
        let actual_blocks_h: Vec<usize> = (0..3)
            .map(|ci| {
                let h = self.components[ci].h_samp_factor as usize;
                let comp_w = (width * h + max_h_samp - 1) / max_h_samp;
                (comp_w + 7) / 8
            })
            .collect();
        let actual_blocks_v: Vec<usize> = (0..3)
            .map(|ci| {
                let v = self.components[ci].v_samp_factor as usize;
                let comp_h = (height * v + max_v_samp - 1) / max_v_samp;
                (comp_h + 7) / 8
            })
            .collect();

        let rgb_size = checked_size_2d(width, height).and_then(|s| checked_size_2d(s, 3))?;
        let mut rgb: Vec<u8> =
            try_alloc_zeroed_bytes_pref(self.alloc_pref, true, rgb_size, "fused box RGB output")?;

        let rgb_row_bytes = width * 3;
        let mcu_rows_per_ri = ri / mcu_cols;
        let mcu_rows_per_seg = mcu_rows_per_ri * group_stride;
        let pixel_rows_per_seg = mcu_rows_per_seg * mcu_pixel_height;
        let seg_rgb_bytes = pixel_rows_per_seg * rgb_row_bytes;

        let rgb_chunks: Vec<&mut [u8]> = rgb.chunks_mut(seg_rgb_bytes).collect();

        let seg_warnings: Vec<Result<SegmentWarnings>> = rgb_chunks
            .into_par_iter()
            .enumerate()
            .map(|(group_idx, rgb_chunk)| {
                let first_raw = group_idx * group_stride;
                let last_raw_excl = ((group_idx + 1) * group_stride).min(num_raw_segments);

                let group_first_pixel_row = (first_raw * mcu_rows_per_ri) * mcu_pixel_height;

                let mut coeffs_buf = [0i16; DCT_BLOCK_SIZE];
                let mut dequant_buf = [0i32; DCT_BLOCK_SIZE];
                let mut truncation_mcu: Option<u32> = None;
                let mut had_padding_error = false;
                let mut had_ac_overflow = false;
                let mut had_invalid_huffman = false;

                // Thread-local strip buffers (reused across sub-segments)
                let mut y_strip: Vec<i16> = vec![0i16; y_strip_width * y_strip_height];
                let mut cb_strip: Vec<i16> = vec![0i16; c_strip_width * c_strip_height];
                let mut cr_strip: Vec<i16> = vec![0i16; c_strip_width * c_strip_height];

                // Closure to flush one MCU row of strips to RGB via fused box/hfancy upsample
                let flush_mcu_row = |current_mcu_row: usize,
                                     y_strip: &[i16],
                                     cb_strip: &[i16],
                                     cr_strip: &[i16],
                                     rgb_chunk: &mut [u8]| {
                    let pixel_row_start =
                        (current_mcu_row * mcu_pixel_height).saturating_sub(group_first_pixel_row);
                    let pixel_rows_this = mcu_pixel_height
                        .min(height.saturating_sub(current_mcu_row * mcu_pixel_height));
                    let cols_this = width.min(y_strip_width);

                    for py in 0..pixel_rows_this {
                        let y_off = py * y_strip_width;
                        let c_row = py / (max_v_samp / comp_v_samps[1].max(1));
                        let c_off = c_row * c_strip_width;
                        let rgb_off = (pixel_row_start + py) * rgb_row_bytes;
                        if rgb_off + cols_this * 3 > rgb_chunk.len() {
                            break;
                        }
                        kernel.row_h2(
                            &y_strip[y_off..y_off + cols_this],
                            &cb_strip[c_off..],
                            &cr_strip[c_off..],
                            &mut rgb_chunk[rgb_off..rgb_off + cols_this * 3],
                        );
                    }
                };

                for raw_idx in first_raw..last_raw_excl {
                    let seg_data = &scan_data[seg_starts[raw_idx]..seg_ends[raw_idx]];
                    let (mcu_start, mcu_end) =
                        Self::segment_mcu_range(raw_idx, num_raw_segments, ri, 1, total_mcus);

                    let mut decoder = Self::setup_segment_decoder(
                        seg_data,
                        &scan_comps,
                        &dc_tables,
                        &ac_tables,
                        lenient,
                        permissive_rst,
                    );
                    let mut prev_coeff_count: u8 = 64;

                    let first_mcu_row = mcu_start / mcu_cols;
                    let mut current_mcu_row = first_mcu_row;

                    for mcu_idx in mcu_start..mcu_end {
                        stop.check()?;
                        let mcu_row = mcu_idx / mcu_cols;
                        let mcu_col = mcu_idx % mcu_cols;

                        // Flush completed MCU row
                        if mcu_row != current_mcu_row {
                            flush_mcu_row(
                                current_mcu_row,
                                &y_strip,
                                &cb_strip,
                                &cr_strip,
                                rgb_chunk,
                            );
                            current_mcu_row = mcu_row;
                        }

                        // Decode blocks for this MCU (multi-block per component for subsampled)
                        for (sc_idx, (comp_idx, dc_table, ac_table)) in
                            scan_comps.iter().enumerate()
                        {
                            let h_samp = comp_h_samps[*comp_idx];
                            let v_samp = comp_v_samps[*comp_idx];

                            let (strip, strip_stride) = match sc_idx {
                                0 => (&mut y_strip as &mut Vec<i16>, y_strip_width),
                                1 => (&mut cb_strip, c_strip_width),
                                _ => (&mut cr_strip, c_strip_width),
                            };

                            for v in 0..v_samp {
                                for h in 0..h_samp {
                                    // Check if this sub-block is beyond actual image bounds
                                    let block_x = mcu_col * h_samp + h;
                                    let block_y = mcu_row * v_samp + v;
                                    let is_padding = block_x >= actual_blocks_h[*comp_idx]
                                        || block_y >= actual_blocks_v[*comp_idx];

                                    let padding_state = if is_padding && !strict {
                                        Some(decoder.save_state())
                                    } else {
                                        None
                                    };

                                    let count = match decoder.decode_block_into(
                                        &mut coeffs_buf,
                                        prev_coeff_count,
                                        *comp_idx,
                                        *dc_table as usize,
                                        *ac_table as usize,
                                    ) {
                                        Ok(ScanRead::Value(c)) => c,
                                        Ok(end @ (ScanRead::EndOfScan | ScanRead::Truncated)) => {
                                            // A marker inside a padding block means the encoder omitted
                                            // it: rewind and let the next block read those bits. A cut
                                            // (`Truncated`) is a cut wherever it lands — rewinding would
                                            // hand the padding block's bits to the NEXT block (#92).
                                            if let Some(state) = padding_state
                                                && matches!(end, ScanRead::EndOfScan)
                                            {
                                                decoder.restore_state(state);
                                                coeffs_buf = [0i16; 64];
                                                had_padding_error = true;
                                                prev_coeff_count = 64;
                                                continue;
                                            }
                                            if truncation_mcu.is_none() {
                                                truncation_mcu = Some(mcu_idx as u32);
                                            }
                                            coeffs_buf = [0i16; 64];
                                            1
                                        }
                                        Err(e) => {
                                            if let Some(state) = padding_state {
                                                decoder.restore_state(state);
                                                coeffs_buf = [0i16; 64];
                                                had_padding_error = true;
                                                prev_coeff_count = 64;
                                                continue;
                                            }
                                            return Err(e);
                                        }
                                    };
                                    prev_coeff_count = count;

                                    let block_px = mcu_col * h_samp * 8 + h * 8;
                                    let block_py = v * 8;
                                    let strip_off = block_py * strip_stride + block_px;

                                    if fast_integer {
                                        super::idct_int::idct_int_ifast_zigzag(
                                            &coeffs_buf,
                                            count,
                                            &super::idct_int::ifast_multipliers(
                                                quant_tables[*comp_idx],
                                            ),
                                            &mut strip[strip_off..],
                                            strip_stride,
                                        );
                                    } else {
                                        if count <= 1 {
                                            dequant_buf[0] = coeffs_buf[0] as i32
                                                * quant_tables[*comp_idx][0] as i32;
                                        } else {
                                            dequantize_unzigzag_i32_into_partial(
                                                &coeffs_buf,
                                                quant_tables[*comp_idx],
                                                &mut dequant_buf,
                                                count,
                                            );
                                        }
                                        idct_fn(
                                            &mut dequant_buf,
                                            &mut strip[strip_off..],
                                            strip_stride,
                                            count,
                                        );
                                    }
                                }
                            }
                        }
                    }

                    // Flush last MCU row of this sub-segment
                    flush_mcu_row(current_mcu_row, &y_strip, &cb_strip, &cr_strip, rgb_chunk);

                    had_ac_overflow |= decoder.had_ac_overflow;
                    had_invalid_huffman |= decoder.had_invalid_huffman;
                }

                Ok(SegmentWarnings {
                    had_ac_overflow,
                    had_invalid_huffman,
                    truncation_mcu,
                    had_padding_error,
                })
            })
            .collect();

        let (any_ac, any_huff, first_trunc, any_pad) =
            Self::aggregate_fused_warnings(seg_warnings)?;

        Ok((
            FusedResult(rgb),
            any_ac,
            any_huff,
            first_trunc,
            any_pad,
            total_mcus as u32,
        ))
    }

    /// Single-pass fused decode for 4:2:2 (h2v1) + fancy/libjpeg-compat upsample.
    ///
    /// Simpler than h2v2: no vertical subsampling means no cross-segment chroma
    /// context and no boundary fixup. Each thread: entropy decode → IDCT →
    /// horizontal upsample Cb/Cr → YCbCr→RGB color convert → write output.
    #[allow(clippy::too_many_arguments)]
    fn decode_fused_subsampled_h2v1(
        &self,
        scan_components: &[(usize, u8, u8)],
        scan_data: &[u8],
        seg_starts: &[usize],
        seg_ends: &[usize],
        _num_segments: usize,
        mcu_cols: usize,
        mcu_rows: usize,
        max_h_samp: usize,
        max_v_samp: usize,
        ri: usize,
        group_stride: usize,
        chroma_upsampling: ChromaUpsampling,
        idct_method: IdctMethod,
        kernel: RowKernel,
        stop: &dyn enough::Stop,
    ) -> FusedDecodeResult {
        // Rows below are addressed at 3 bytes per pixel.
        debug_assert_eq!(kernel.layout(), Layout8::Rgb);
        use super::upsample::{
            upsample_h2v1_i16_libjpeg_strided, upsample_h2v1_i16_nearest_strided,
        };

        let width = self.width as usize;
        let height = self.height as usize;
        let total_mcus = mcu_cols * mcu_rows;
        let num_raw_segments = seg_starts.len();

        let y_h = self.components[0].h_samp_factor as usize;
        let y_v = self.components[0].v_samp_factor as usize;
        let mcu_pixel_height = max_v_samp * 8; // v_samp=1 for h2v1, so 8

        // Strip dimensions for one MCU row
        let y_strip_width = mcu_cols * y_h * 8;
        let y_strip_height = y_v * 8;
        let c_strip_width = mcu_cols * self.components[1].h_samp_factor as usize * 8;
        let c_strip_height = self.components[1].v_samp_factor as usize * 8;
        // Real (unpadded) chroma width — upsampling the MCU-padded strip width
        // makes the last visible column interpolate against padding chroma
        // (#188). Feed real widths + padded strides so the right-edge sample is
        // replicated from the last real chroma column, matching scanline_reader.
        let h_ratio = max_h_samp / self.components[1].h_samp_factor as usize;
        let real_chroma_width = width.div_ceil(h_ratio);

        // Select IDCT function
        let (idct_fn, fast_integer) = select_fused_idct(idct_method, kernel.is_q3());

        // Select h2v1 upsample function (strided: real widths, padded strides).
        type UpsampleFn = fn(&[i16], usize, usize, usize, &mut [i16], usize, usize, usize);
        let upsample_fn: UpsampleFn = match chroma_upsampling {
            ChromaUpsampling::NearestNeighbor => upsample_h2v1_i16_nearest_strided,
            ChromaUpsampling::Triangle => upsample_h2v1_i16_libjpeg_strided,
        };

        let (dc_tables, ac_tables) = self.build_huffman_tables(scan_components);

        let quant_tables: Vec<&[u16; DCT_BLOCK_SIZE]> = (0..3)
            .map(|ci| {
                self.quant_tables[self.components[ci].quant_table_idx as usize]
                    .as_ref()
                    .ok_or_else(|| Error::internal("missing quantization table"))
            })
            .collect::<Result<_>>()?;

        let scan_comps: Vec<(usize, u8, u8)> = scan_components.to_vec();
        let lenient = self.strictness.lenient_entropy_recovery();
        let permissive_rst = self.strictness.recovers_data_errors();
        let strict = self.strictness.is_strict();

        let comp_h_samps: Vec<usize> = (0..3)
            .map(|ci| self.components[ci].h_samp_factor as usize)
            .collect();
        let comp_v_samps: Vec<usize> = (0..3)
            .map(|ci| self.components[ci].v_samp_factor as usize)
            .collect();

        // Pre-compute per-component actual block counts for padding detection
        let actual_blocks_h: Vec<usize> = (0..3)
            .map(|ci| {
                let h = self.components[ci].h_samp_factor as usize;
                let comp_w = (width * h + max_h_samp - 1) / max_h_samp;
                (comp_w + 7) / 8
            })
            .collect();
        let actual_blocks_v: Vec<usize> = (0..3)
            .map(|ci| {
                let v = self.components[ci].v_samp_factor as usize;
                let comp_h = (height * v + max_v_samp - 1) / max_v_samp;
                (comp_h + 7) / 8
            })
            .collect();

        let rgb_size = checked_size_2d(width, height).and_then(|s| checked_size_2d(s, 3))?;
        let mut rgb: Vec<u8> =
            try_alloc_zeroed_bytes_pref(self.alloc_pref, true, rgb_size, "fused h2v1 RGB output")?;

        let rgb_row_bytes = width * 3;
        let mcu_rows_per_ri = ri / mcu_cols;
        let mcu_rows_per_seg = mcu_rows_per_ri * group_stride;
        let pixel_rows_per_seg = mcu_rows_per_seg * mcu_pixel_height;
        let seg_rgb_bytes = pixel_rows_per_seg * rgb_row_bytes;
        let y_cols_this = width.min(y_strip_width);

        let rgb_chunks: Vec<&mut [u8]> = rgb.chunks_mut(seg_rgb_bytes).collect();

        let seg_warnings: Vec<Result<SegmentWarnings>> = rgb_chunks
            .into_par_iter()
            .enumerate()
            .map(|(group_idx, rgb_chunk)| {
                let first_raw = group_idx * group_stride;
                let last_raw_excl = ((group_idx + 1) * group_stride).min(num_raw_segments);

                let group_first_pixel_row = (first_raw * mcu_rows_per_ri) * mcu_pixel_height;

                let mut coeffs_buf = [0i16; DCT_BLOCK_SIZE];
                let mut dequant_buf = [0i32; DCT_BLOCK_SIZE];
                let mut truncation_mcu: Option<u32> = None;
                let mut had_padding_error = false;
                let mut had_ac_overflow = false;
                let mut had_invalid_huffman = false;

                // Thread-local strip buffers (reused across sub-segments)
                let mut y_strip: Vec<i16> = vec![0i16; y_strip_width * y_strip_height];
                let mut cb_strip: Vec<i16> = vec![0i16; c_strip_width * c_strip_height];
                let mut cr_strip: Vec<i16> = vec![0i16; c_strip_width * c_strip_height];
                // Upsampled chroma (same height, double width)
                let mut cb_up: Vec<i16> = vec![0i16; y_strip_width * c_strip_height];
                let mut cr_up: Vec<i16> = vec![0i16; y_strip_width * c_strip_height];

                // Flush one MCU row: upsample chroma horizontally, then color convert
                let flush_mcu_row = |current_mcu_row: usize,
                                     y_strip: &[i16],
                                     cb_strip: &[i16],
                                     cr_strip: &[i16],
                                     cb_up: &mut [i16],
                                     cr_up: &mut [i16],
                                     rgb_chunk: &mut [u8]| {
                    let pixel_row_start =
                        (current_mcu_row * mcu_pixel_height).saturating_sub(group_first_pixel_row);
                    let pixel_rows_this = mcu_pixel_height
                        .min(height.saturating_sub(current_mcu_row * mcu_pixel_height));

                    // Fused h2v1: upsample+convert per row, no plane materialize
                    // (Triangle YCbCr only — NearestNeighbor and RGB frames
                    // stay on upsample_fn + the row kernel).
                    #[cfg(target_arch = "x86_64")]
                    if matches!(chroma_upsampling, ChromaUpsampling::Triangle)
                        && let Some(swap_rb) = kernel.fused_ycbcr()
                        && let Some(token) = <archmage::X64V3Token as archmage::SimdToken>::summon()
                    {
                        for py in 0..pixel_rows_this {
                            let y_off = py * y_strip_width;
                            let c_off = py * c_strip_width;
                            let rgb_off = (pixel_row_start + py) * rgb_row_bytes;
                            if rgb_off + y_cols_this * 3 > rgb_chunk.len() {
                                break;
                            }
                            match kernel
                                .ycc_mode()
                                .unwrap_or(crate::color::ycbcr::YccMode::Turbo16)
                            {
                                crate::color::ycbcr::YccMode::Q3 => {
                                    crate::color::ycbcr::fused_h2v1_fancy_ycbcr_row_avx2::<
                                        { crate::color::ycbcr::YCC_Q3 },
                                    >(
                                        token,
                                        &y_strip[y_off..y_off + y_cols_this],
                                        &cb_strip[c_off..c_off + real_chroma_width],
                                        &cr_strip[c_off..c_off + real_chroma_width],
                                        &mut rgb_chunk[rgb_off..rgb_off + y_cols_this * 3],
                                        y_cols_this,
                                        real_chroma_width,
                                    );
                                }
                                crate::color::ycbcr::YccMode::Turbo16 => {
                                    crate::color::ycbcr::fused_h2v1_fancy_ycbcr_row_avx2::<
                                        { crate::color::ycbcr::YCC_TURBO16 },
                                    >(
                                        token,
                                        &y_strip[y_off..y_off + y_cols_this],
                                        &cb_strip[c_off..c_off + real_chroma_width],
                                        &cr_strip[c_off..c_off + real_chroma_width],
                                        &mut rgb_chunk[rgb_off..rgb_off + y_cols_this * 3],
                                        y_cols_this,
                                        real_chroma_width,
                                    );
                                }
                                crate::color::ycbcr::YccMode::Zune14 => {
                                    crate::color::ycbcr::fused_h2v1_fancy_ycbcr_row_avx2::<
                                        { crate::color::ycbcr::YCC_ZUNE14 },
                                    >(
                                        token,
                                        &y_strip[y_off..y_off + y_cols_this],
                                        &cb_strip[c_off..c_off + real_chroma_width],
                                        &cr_strip[c_off..c_off + real_chroma_width],
                                        &mut rgb_chunk[rgb_off..rgb_off + y_cols_this * 3],
                                        y_cols_this,
                                        real_chroma_width,
                                    );
                                }
                            }
                            if swap_rb {
                                crate::color::ycbcr::rgb_u8_swap_rb_inplace(
                                    &mut rgb_chunk[rgb_off..rgb_off + y_cols_this * 3],
                                );
                            }
                        }
                        return;
                    }

                    // Horizontal upsample Cb/Cr: real_chroma_width → width, at
                    // padded strides (c_strip_width / y_strip_width).
                    upsample_fn(
                        cb_strip,
                        real_chroma_width,
                        c_strip_width,
                        c_strip_height,
                        cb_up,
                        width,
                        y_strip_width,
                        c_strip_height,
                    );
                    upsample_fn(
                        cr_strip,
                        real_chroma_width,
                        c_strip_width,
                        c_strip_height,
                        cr_up,
                        width,
                        y_strip_width,
                        c_strip_height,
                    );

                    for py in 0..pixel_rows_this {
                        let y_off = py * y_strip_width;
                        let c_off = py * y_strip_width; // same height, upsampled width
                        let rgb_off = (pixel_row_start + py) * rgb_row_bytes;
                        if rgb_off + y_cols_this * 3 > rgb_chunk.len() {
                            break;
                        }
                        kernel.row(
                            &y_strip[y_off..y_off + y_cols_this],
                            &cb_up[c_off..],
                            &cr_up[c_off..],
                            &mut rgb_chunk[rgb_off..rgb_off + y_cols_this * 3],
                        );
                    }
                };

                for raw_idx in first_raw..last_raw_excl {
                    let seg_data = &scan_data[seg_starts[raw_idx]..seg_ends[raw_idx]];
                    let (mcu_start, mcu_end) =
                        Self::segment_mcu_range(raw_idx, num_raw_segments, ri, 1, total_mcus);

                    let mut decoder = Self::setup_segment_decoder(
                        seg_data,
                        &scan_comps,
                        &dc_tables,
                        &ac_tables,
                        lenient,
                        permissive_rst,
                    );
                    let mut prev_coeff_count: u8 = 64;

                    let first_mcu_row = mcu_start / mcu_cols;
                    let mut current_mcu_row = first_mcu_row;

                    for mcu_idx in mcu_start..mcu_end {
                        stop.check()?;
                        let mcu_row = mcu_idx / mcu_cols;
                        let mcu_col = mcu_idx % mcu_cols;

                        // Flush completed MCU row
                        if mcu_row != current_mcu_row {
                            flush_mcu_row(
                                current_mcu_row,
                                &y_strip,
                                &cb_strip,
                                &cr_strip,
                                &mut cb_up,
                                &mut cr_up,
                                rgb_chunk,
                            );
                            current_mcu_row = mcu_row;
                        }

                        // Decode blocks for this MCU
                        for (sc_idx, (comp_idx, dc_table, ac_table)) in
                            scan_comps.iter().enumerate()
                        {
                            let h_samp = comp_h_samps[*comp_idx];
                            let v_samp = comp_v_samps[*comp_idx];

                            let (strip, strip_stride) = match sc_idx {
                                0 => (&mut y_strip as &mut Vec<i16>, y_strip_width),
                                1 => (&mut cb_strip, c_strip_width),
                                _ => (&mut cr_strip, c_strip_width),
                            };

                            for v in 0..v_samp {
                                for h in 0..h_samp {
                                    let block_x = mcu_col * h_samp + h;
                                    let block_y = mcu_row * v_samp + v;
                                    let is_padding = block_x >= actual_blocks_h[*comp_idx]
                                        || block_y >= actual_blocks_v[*comp_idx];

                                    let padding_state = if is_padding && !strict {
                                        Some(decoder.save_state())
                                    } else {
                                        None
                                    };

                                    let count = match decoder.decode_block_into(
                                        &mut coeffs_buf,
                                        prev_coeff_count,
                                        *comp_idx,
                                        *dc_table as usize,
                                        *ac_table as usize,
                                    ) {
                                        Ok(ScanRead::Value(c)) => c,
                                        Ok(end @ (ScanRead::EndOfScan | ScanRead::Truncated)) => {
                                            // A marker inside a padding block means the encoder omitted
                                            // it: rewind and let the next block read those bits. A cut
                                            // (`Truncated`) is a cut wherever it lands — rewinding would
                                            // hand the padding block's bits to the NEXT block (#92).
                                            if let Some(state) = padding_state
                                                && matches!(end, ScanRead::EndOfScan)
                                            {
                                                decoder.restore_state(state);
                                                coeffs_buf = [0i16; 64];
                                                had_padding_error = true;
                                                prev_coeff_count = 64;
                                                continue;
                                            }
                                            if truncation_mcu.is_none() {
                                                truncation_mcu = Some(mcu_idx as u32);
                                            }
                                            coeffs_buf = [0i16; 64];
                                            1
                                        }
                                        Err(e) => {
                                            if let Some(state) = padding_state {
                                                decoder.restore_state(state);
                                                coeffs_buf = [0i16; 64];
                                                had_padding_error = true;
                                                prev_coeff_count = 64;
                                                continue;
                                            }
                                            return Err(e);
                                        }
                                    };
                                    prev_coeff_count = count;

                                    let block_px = mcu_col * h_samp * 8 + h * 8;
                                    let block_py = v * 8;
                                    let strip_off = block_py * strip_stride + block_px;

                                    if fast_integer {
                                        super::idct_int::idct_int_ifast_zigzag(
                                            &coeffs_buf,
                                            count,
                                            &super::idct_int::ifast_multipliers(
                                                quant_tables[*comp_idx],
                                            ),
                                            &mut strip[strip_off..],
                                            strip_stride,
                                        );
                                    } else {
                                        if count <= 1 {
                                            dequant_buf[0] = coeffs_buf[0] as i32
                                                * quant_tables[*comp_idx][0] as i32;
                                        } else {
                                            dequantize_unzigzag_i32_into_partial(
                                                &coeffs_buf,
                                                quant_tables[*comp_idx],
                                                &mut dequant_buf,
                                                count,
                                            );
                                        }
                                        idct_fn(
                                            &mut dequant_buf,
                                            &mut strip[strip_off..],
                                            strip_stride,
                                            count,
                                        );
                                    }
                                }
                            }
                        }
                    }

                    // Flush last MCU row of this sub-segment
                    flush_mcu_row(
                        current_mcu_row,
                        &y_strip,
                        &cb_strip,
                        &cr_strip,
                        &mut cb_up,
                        &mut cr_up,
                        rgb_chunk,
                    );

                    had_ac_overflow |= decoder.had_ac_overflow;
                    had_invalid_huffman |= decoder.had_invalid_huffman;
                }

                Ok(SegmentWarnings {
                    had_ac_overflow,
                    had_invalid_huffman,
                    truncation_mcu,
                    had_padding_error,
                })
            })
            .collect();

        let (any_ac, any_huff, first_trunc, any_pad) =
            Self::aggregate_fused_warnings(seg_warnings)?;

        Ok((
            FusedResult(rgb),
            any_ac,
            any_huff,
            first_trunc,
            any_pad,
            total_mcus as u32,
        ))
    }

    /// Single-pass fused decode for subsampled + fancy upsample (h2v2 only).
    ///
    /// Each thread uses double-buffered extended chroma strips (c_strip_height + 2
    /// rows) with a 1-MCU-row lag: decode MCU row N+1, then output MCU row N
    /// using N+1's first chroma row as below context. At segment boundaries,
    /// edge replication is used (identical to image-edge behavior).
    ///
    /// After all segments complete, a sequential fixup pass corrects the 2
    /// pixel rows per segment junction where edge replication differed from the
    /// real adjacent chroma, achieving exact parity with the sequential path.
    #[allow(clippy::too_many_arguments)]
    fn decode_fused_subsampled_fancy(
        &self,
        scan_components: &[(usize, u8, u8)],
        scan_data: &[u8],
        seg_starts: &[usize],
        seg_ends: &[usize],
        num_segments: usize,
        mcu_cols: usize,
        mcu_rows: usize,
        _max_h_samp: usize,
        _max_v_samp: usize,
        ri: usize,
        group_stride: usize,
        _chroma_upsampling: ChromaUpsampling,
        idct_method: IdctMethod,
        kernel: RowKernel,
        stop: &dyn enough::Stop,
    ) -> FusedDecodeResult {
        // Rows below are addressed at 3 bytes per pixel.
        debug_assert_eq!(kernel.layout(), Layout8::Rgb);
        use super::upsample::upsample_h2v2_i16_libjpeg;

        let width = self.width as usize;
        let height = self.height as usize;
        let total_mcus = mcu_cols * mcu_rows;
        let num_raw_segments = seg_starts.len();

        let y_h = self.components[0].h_samp_factor as usize;
        let y_v = self.components[0].v_samp_factor as usize;
        let c_v = self.components[1].v_samp_factor as usize;

        let mcu_pixel_height = y_v * 8; // y_v == max_v_samp for h2v2
        let v_ratio = y_v / c_v; // 2 for h2v2

        // Strip dimensions for one MCU row
        let y_strip_width = mcu_cols * y_h * 8;
        let y_strip_height = y_v * 8;
        let c_strip_width = mcu_cols * self.components[1].h_samp_factor as usize * 8;
        let c_strip_height = c_v * 8;

        let ext_height = c_strip_height + 2;

        // Select IDCT function
        let (idct_fn, fast_integer) = select_fused_idct(idct_method, kernel.is_q3());

        // Only Triangle reaches this path (NearestNeighbor uses box path).
        // IdctMethod::Libjpeg / LibjpegFast / Fractional => turbo's fixed h2v2 rounding bias.
        type UpsampleFn = fn(&[i16], usize, usize, &mut [i16], usize, usize);
        let upsample_fn: UpsampleFn = if idct_method.uses_turbo_h2v2_bias() {
            super::upsample::upsample_h2v2_i16_libjpeg_turbo
        } else {
            upsample_h2v2_i16_libjpeg
        };

        let (dc_tables, ac_tables) = self.build_huffman_tables(scan_components);

        let quant_tables: Vec<&[u16; DCT_BLOCK_SIZE]> = (0..3)
            .map(|ci| {
                self.quant_tables[self.components[ci].quant_table_idx as usize]
                    .as_ref()
                    .ok_or_else(|| Error::internal("missing quantization table"))
            })
            .collect::<Result<_>>()?;

        let scan_comps: Vec<(usize, u8, u8)> = scan_components.to_vec();
        let lenient = self.strictness.lenient_entropy_recovery();
        let permissive_rst = self.strictness.recovers_data_errors();
        let strict = self.strictness.is_strict();
        let max_h_samp = _max_h_samp;
        let max_v_samp = _max_v_samp;

        let comp_h_samps: Vec<usize> = (0..3)
            .map(|ci| self.components[ci].h_samp_factor as usize)
            .collect();
        let comp_v_samps: Vec<usize> = (0..3)
            .map(|ci| self.components[ci].v_samp_factor as usize)
            .collect();

        // Pre-compute per-component actual block counts for padding detection
        let actual_blocks_h: Vec<usize> = (0..3)
            .map(|ci| {
                let h = self.components[ci].h_samp_factor as usize;
                let comp_w = (width * h + max_h_samp - 1) / max_h_samp;
                (comp_w + 7) / 8
            })
            .collect();
        let actual_blocks_v: Vec<usize> = (0..3)
            .map(|ci| {
                let v = self.components[ci].v_samp_factor as usize;
                let comp_h = (height * v + max_v_samp - 1) / max_v_samp;
                (comp_h + 7) / 8
            })
            .collect();

        let rgb_size = checked_size_2d(width, height).and_then(|s| checked_size_2d(s, 3))?;
        let mut rgb: Vec<u8> =
            try_alloc_zeroed_bytes_pref(self.alloc_pref, true, rgb_size, "fused fancy RGB output")?;

        let rgb_row_bytes = width * 3;
        let mcu_rows_per_ri = ri / mcu_cols;
        let mcu_rows_per_seg = mcu_rows_per_ri * group_stride;
        let pixel_rows_per_seg = mcu_rows_per_seg * mcu_pixel_height;
        let seg_rgb_bytes = pixel_rows_per_seg * rgb_row_bytes;

        let rgb_chunks: Vec<&mut [u8]> = rgb.chunks_mut(seg_rgb_bytes).collect();

        let upsample_out_height = ext_height * v_ratio;
        let upsample_out_size = upsample_out_height * y_strip_width;
        let y_cols_this_image = width.min(y_strip_width);

        // Chroma padding: edge-replicate last real row/column over MCU padding
        // to match libjpeg-turbo's set_bottom_pointers() behavior.
        let c_h_samp = self.components[1].h_samp_factor as usize;
        let h_ratio = y_h / c_h_samp;
        let downsampled_w = (width + h_ratio - 1) / h_ratio;
        let has_h_padding = downsampled_w < c_strip_width;
        let downsampled_h = (height + v_ratio - 1) / v_ratio;

        // Boundary data saved per segment for the fixup pass
        struct SegmentBoundary {
            first_cb_row: Vec<i16>,
            first_cr_row: Vec<i16>,
            last_cb_row: Vec<i16>,
            last_cr_row: Vec<i16>,
            first_y_row: Vec<i16>,
            last_y_row: Vec<i16>,
        }

        // Parallel decode + IDCT + upsample + color convert
        let results: Vec<Result<(SegmentWarnings, Vec<SegmentBoundary>)>> = rgb_chunks
            .into_par_iter()
            .enumerate()
            .map(|(group_idx, rgb_chunk)| {
                let first_raw = group_idx * group_stride;
                let last_raw_excl = ((group_idx + 1) * group_stride).min(num_raw_segments);

                let group_first_pixel_row = (first_raw * mcu_rows_per_ri) * mcu_pixel_height;

                let mut coeffs_buf = [0i16; DCT_BLOCK_SIZE];
                let mut dequant_buf = [0i32; DCT_BLOCK_SIZE];
                let mut truncation_mcu: Option<u32> = None;
                let mut had_padding_error = false;
                let mut had_ac_overflow = false;
                let mut had_invalid_huffman = false;

                // Double-buffered Y strips (one MCU row each)
                let y_strip_size = y_strip_width * y_strip_height;
                let mut y_strip_a: Vec<i16> = vec![0i16; y_strip_size];
                let mut y_strip_b: Vec<i16> = vec![0i16; y_strip_size];

                // Double-buffered extended chroma strips
                let ext_size = ext_height * c_strip_width;
                let mut ext_cb_a: Vec<i16> = vec![0i16; ext_size];
                let mut ext_cb_b: Vec<i16> = vec![0i16; ext_size];
                let mut ext_cr_a: Vec<i16> = vec![0i16; ext_size];
                let mut ext_cr_b: Vec<i16> = vec![0i16; ext_size];

                // Upsampled chroma output
                let mut cb_up: Vec<i16> = vec![0i16; upsample_out_size];
                let mut cr_up: Vec<i16> = vec![0i16; upsample_out_size];
                // Colsum scratch for the fused h2v2 path (w + 2 padded taps)
                let mut cs_cb: Vec<i16> = vec![0i16; c_strip_width + 2];
                let mut cs_cr: Vec<i16> = vec![0i16; c_strip_width + 2];

                // Scratch for Triangle upsample
                let mut upsample_scratch = [0i16; MAX_UPSAMPLE_SCRATCH];

                // Boundaries collected per sub-segment
                let mut boundaries: Vec<SegmentBoundary> =
                    Vec::with_capacity(last_raw_excl - first_raw);

                // Edge-replicate horizontal padding columns in extended chroma buffers.
                let fixup_h_padding = |buf: &mut [i16]| {
                    if has_h_padding {
                        super::parser::output_helpers::edge_replicate_h_padding(
                            buf,
                            downsampled_w,
                            c_strip_width,
                            ext_height,
                        );
                    }
                };

                // Helper closure: upsample extended chroma strip and color convert
                // one MCU row to RGB output
                #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
                let upsample_and_output =
                    |mcu_row: usize,
                     y_strip: &[i16],
                     ext_cb: &[i16],
                     ext_cr: &[i16],
                     cb_up: &mut [i16],
                     cr_up: &mut [i16],
                     scratch: &mut [i16; MAX_UPSAMPLE_SCRATCH],
                     cs_cb: &mut [i16],
                     cs_cr: &mut [i16],
                     rgb_chunk: &mut [u8]| {
                        let _ = scratch; // scratch unused after SeparableBiased removal

                        let pixel_row_start =
                            (mcu_row * mcu_pixel_height).saturating_sub(group_first_pixel_row);
                        let pixel_rows_this =
                            mcu_pixel_height.min(height.saturating_sub(mcu_row * mcu_pixel_height));

                        // Fused h2v2: shared colsums + upsample→RGB fused rows
                        // (same kernel as the sequential streaming strip path;
                        // YCbCr only, RGB frames take upsample + row kernel).
                        #[cfg(target_arch = "x86_64")]
                        if let Some(swap_rb) = kernel.fused_ycbcr()
                            && let Some(token) =
                                <archmage::X64V3Token as archmage::SimdToken>::summon()
                        {
                            super::parser::baseline_streaming::output_fancy_strip_fused(
                                token,
                                ext_cb,
                                ext_cr,
                                c_strip_width,
                                c_strip_height,
                                y_strip,
                                y_strip_width,
                                rgb_chunk,
                                width,
                                pixel_row_start,
                                pixel_rows_this,
                                kernel
                                    .ycc_mode()
                                    .unwrap_or(crate::color::ycbcr::YccMode::Turbo16),
                                swap_rb,
                                cs_cb,
                                cs_cr,
                            );
                            return;
                        }

                        upsample_fn(
                            ext_cb,
                            c_strip_width,
                            ext_height,
                            cb_up,
                            y_strip_width,
                            upsample_out_height,
                        );
                        upsample_fn(
                            ext_cr,
                            c_strip_width,
                            ext_height,
                            cr_up,
                            y_strip_width,
                            upsample_out_height,
                        );

                        for row in 0..pixel_rows_this {
                            let y_off = row * y_strip_width;
                            let up_row = v_ratio + row;
                            let chroma_off = up_row * y_strip_width;
                            let rgb_off = (pixel_row_start + row) * rgb_row_bytes;
                            if rgb_off + y_cols_this_image * 3 > rgb_chunk.len() {
                                break;
                            }
                            kernel.row(
                                &y_strip[y_off..y_off + y_cols_this_image],
                                &cb_up[chroma_off..],
                                &cr_up[chroma_off..],
                                &mut rgb_chunk[rgb_off..rgb_off + y_cols_this_image * 3],
                            );
                        }
                    };

                for raw_idx in first_raw..last_raw_excl {
                    let seg_data = &scan_data[seg_starts[raw_idx]..seg_ends[raw_idx]];
                    let (mcu_start, mcu_end) =
                        Self::segment_mcu_range(raw_idx, num_raw_segments, ri, 1, total_mcus);
                    // The last raw segment nominally runs to the end of the
                    // image. This chunk only holds this group's MCU rows, and
                    // the boundary rows saved below must come from the last
                    // row IN the chunk — on a truncated stream (fewer segments
                    // than the image needs) the unclamped range decoded every
                    // remaining row as zero blocks into the void and saved the
                    // last of THOSE as the boundary, so the fixup pass blended
                    // the junction against grey instead of real data (#92).
                    let mcu_end =
                        mcu_end.min(((group_idx + 1) * group_stride * ri).min(total_mcus));

                    let mut decoder = Self::setup_segment_decoder(
                        seg_data,
                        &scan_comps,
                        &dc_tables,
                        &ac_tables,
                        lenient,
                        permissive_rst,
                    );
                    let mut prev_coeff_count: u8 = 64;

                    let first_mcu_row = mcu_start / mcu_cols;
                    let last_mcu_idx = (mcu_end - 1).max(mcu_start);
                    let last_mcu_row = last_mcu_idx / mcu_cols;
                    let seg_mcu_rows = last_mcu_row - first_mcu_row + 1;

                    let mut boundary = SegmentBoundary {
                        first_cb_row: vec![0i16; c_strip_width],
                        first_cr_row: vec![0i16; c_strip_width],
                        last_cb_row: vec![0i16; c_strip_width],
                        last_cr_row: vec![0i16; c_strip_width],
                        first_y_row: vec![0i16; y_strip_width],
                        last_y_row: vec![0i16; y_strip_width],
                    };

                    // Process MCU rows with 1-row lag for chroma context
                    for local_row in 0..seg_mcu_rows {
                        let mcu_row = first_mcu_row + local_row;
                        let row_mcu_start = mcu_row * mcu_cols;
                        let row_mcu_end = ((mcu_row + 1) * mcu_cols).min(mcu_end);

                        // Decode all MCUs in this row into b buffers
                        // Y blocks → y_strip_b, chroma blocks → ext_cb_b/ext_cr_b data region
                        for mcu_idx in row_mcu_start..row_mcu_end {
                            stop.check()?;
                            let mcu_col = mcu_idx % mcu_cols;

                            for (sc_idx, (comp_idx, dc_table, ac_table)) in
                                scan_comps.iter().enumerate()
                            {
                                let h_samp = comp_h_samps[*comp_idx];
                                let v_samp = comp_v_samps[*comp_idx];

                                for v in 0..v_samp {
                                    for h in 0..h_samp {
                                        // Check if this sub-block is beyond actual image bounds
                                        let block_x = mcu_col * h_samp + h;
                                        let block_y = mcu_row * v_samp + v;
                                        let is_padding = block_x >= actual_blocks_h[*comp_idx]
                                            || block_y >= actual_blocks_v[*comp_idx];

                                        let padding_state = if is_padding && !strict {
                                            Some(decoder.save_state())
                                        } else {
                                            None
                                        };

                                        let count = match decoder.decode_block_into(
                                            &mut coeffs_buf,
                                            prev_coeff_count,
                                            *comp_idx,
                                            *dc_table as usize,
                                            *ac_table as usize,
                                        ) {
                                            Ok(ScanRead::Value(c)) => c,
                                            Ok(
                                                end @ (ScanRead::EndOfScan | ScanRead::Truncated),
                                            ) => {
                                                // A marker inside a padding block means the encoder omitted
                                                // it: rewind and let the next block read those bits. A cut
                                                // (`Truncated`) is a cut wherever it lands — rewinding would
                                                // hand the padding block's bits to the NEXT block (#92).
                                                if let Some(state) = padding_state
                                                    && matches!(end, ScanRead::EndOfScan)
                                                {
                                                    decoder.restore_state(state);
                                                    coeffs_buf = [0i16; 64];
                                                    had_padding_error = true;
                                                    prev_coeff_count = 64;
                                                    continue;
                                                }
                                                if truncation_mcu.is_none() {
                                                    truncation_mcu = Some(mcu_idx as u32);
                                                }
                                                coeffs_buf = [0i16; 64];
                                                1
                                            }
                                            Err(e) => {
                                                if let Some(state) = padding_state {
                                                    decoder.restore_state(state);
                                                    coeffs_buf = [0i16; 64];
                                                    had_padding_error = true;
                                                    prev_coeff_count = 64;
                                                    continue;
                                                }
                                                return Err(e);
                                            }
                                        };
                                        prev_coeff_count = count;

                                        if sc_idx == 0 {
                                            // Y block → y_strip_b
                                            let block_px = mcu_col * h_samp * 8 + h * 8;
                                            let block_py = v * 8;
                                            let strip_off = block_py * y_strip_width + block_px;

                                            if fast_integer {
                                                super::idct_int::idct_int_ifast_zigzag(
                                                    &coeffs_buf,
                                                    count,
                                                    &super::idct_int::ifast_multipliers(
                                                        quant_tables[*comp_idx],
                                                    ),
                                                    &mut y_strip_b[strip_off..],
                                                    y_strip_width,
                                                );
                                            } else {
                                                if count <= 1 {
                                                    dequant_buf[0] = coeffs_buf[0] as i32
                                                        * quant_tables[*comp_idx][0] as i32;
                                                } else {
                                                    dequantize_unzigzag_i32_into_partial(
                                                        &coeffs_buf,
                                                        quant_tables[*comp_idx],
                                                        &mut dequant_buf,
                                                        count,
                                                    );
                                                }
                                                idct_fn(
                                                    &mut dequant_buf,
                                                    &mut y_strip_b[strip_off..],
                                                    y_strip_width,
                                                    count,
                                                );
                                            }
                                        } else {
                                            // Chroma block → ext_cb_b or ext_cr_b data region
                                            // Data region starts at row 1 (row 0 is above context)
                                            let ext = if sc_idx == 1 {
                                                &mut ext_cb_b
                                            } else {
                                                &mut ext_cr_b
                                            };
                                            let block_px = mcu_col * h_samp * 8 + h * 8;
                                            let block_py = v * 8;
                                            let data_offset = c_strip_width; // skip row 0 (context)
                                            let strip_off =
                                                data_offset + block_py * c_strip_width + block_px;

                                            if fast_integer {
                                                super::idct_int::idct_int_ifast_zigzag(
                                                    &coeffs_buf,
                                                    count,
                                                    &super::idct_int::ifast_multipliers(
                                                        quant_tables[*comp_idx],
                                                    ),
                                                    &mut ext[strip_off..],
                                                    c_strip_width,
                                                );
                                            } else {
                                                if count <= 1 {
                                                    dequant_buf[0] = coeffs_buf[0] as i32
                                                        * quant_tables[*comp_idx][0] as i32;
                                                } else {
                                                    dequantize_unzigzag_i32_into_partial(
                                                        &coeffs_buf,
                                                        quant_tables[*comp_idx],
                                                        &mut dequant_buf,
                                                        count,
                                                    );
                                                }
                                                idct_fn(
                                                    &mut dequant_buf,
                                                    &mut ext[strip_off..],
                                                    c_strip_width,
                                                    count,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // MCU row decoded into b buffers. Handle context and output.

                        if local_row == 0 {
                            // First row in segment: set above context = edge replicate
                            ext_cb_b.copy_within(c_strip_width..2 * c_strip_width, 0);
                            ext_cr_b.copy_within(c_strip_width..2 * c_strip_width, 0);
                        }

                        if local_row > 0 {
                            // Output previous row (in a buffers) — now we have below context
                            let below_ctx_start = (c_strip_height + 1) * c_strip_width;
                            // Set a's below context = b's first data row
                            let src = c_strip_width;
                            ext_cb_a[below_ctx_start..below_ctx_start + c_strip_width]
                                .copy_from_slice(&ext_cb_b[src..src + c_strip_width]);
                            ext_cr_a[below_ctx_start..below_ctx_start + c_strip_width]
                                .copy_from_slice(&ext_cr_b[src..src + c_strip_width]);

                            fixup_h_padding(&mut ext_cb_a);
                            fixup_h_padding(&mut ext_cr_a);

                            upsample_and_output(
                                first_mcu_row + local_row - 1,
                                &y_strip_a,
                                &ext_cb_a,
                                &ext_cr_a,
                                &mut cb_up,
                                &mut cr_up,
                                &mut upsample_scratch,
                                &mut cs_cb,
                                &mut cs_cr,
                                rgb_chunk,
                            );

                            // Set b's above context = a's last data row
                            let last_data = c_strip_height * c_strip_width;
                            ext_cb_b[..c_strip_width]
                                .copy_from_slice(&ext_cb_a[last_data..last_data + c_strip_width]);
                            ext_cr_b[..c_strip_width]
                                .copy_from_slice(&ext_cr_a[last_data..last_data + c_strip_width]);
                        }

                        // Save boundary data
                        if local_row == 0 {
                            let src = c_strip_width; // first data row in ext
                            boundary
                                .first_cb_row
                                .copy_from_slice(&ext_cb_b[src..src + c_strip_width]);
                            boundary
                                .first_cr_row
                                .copy_from_slice(&ext_cr_b[src..src + c_strip_width]);
                            boundary
                                .first_y_row
                                .copy_from_slice(&y_strip_b[..y_strip_width]);
                        }
                        if local_row == seg_mcu_rows - 1 {
                            let last_data = c_strip_height * c_strip_width;
                            boundary
                                .last_cb_row
                                .copy_from_slice(&ext_cb_b[last_data..last_data + c_strip_width]);
                            boundary
                                .last_cr_row
                                .copy_from_slice(&ext_cr_b[last_data..last_data + c_strip_width]);
                            let last_y_off = (y_strip_height - 1) * y_strip_width;
                            boundary.last_y_row.copy_from_slice(
                                &y_strip_b[last_y_off..last_y_off + y_strip_width],
                            );
                        }

                        // Swap buffers: b becomes a (pending output), a becomes b (free)
                        core::mem::swap(&mut y_strip_a, &mut y_strip_b);
                        core::mem::swap(&mut ext_cb_a, &mut ext_cb_b);
                        core::mem::swap(&mut ext_cr_a, &mut ext_cr_b);
                    }

                    // Output last MCU row of this sub-segment (now in a buffers after final swap)

                    // Vertical chroma padding: on the image's last MCU row,
                    // edge-replicate the last real chroma row over padding rows.
                    // Matches libjpeg-turbo's set_bottom_pointers().
                    if last_mcu_row == mcu_rows - 1 {
                        let real_rows_in_strip = c_strip_height
                            .min(downsampled_h.saturating_sub(last_mcu_row * c_strip_height));
                        if real_rows_in_strip < c_strip_height {
                            let c_data_offset = c_strip_width; // row 0 is above context
                            let last_real =
                                c_data_offset + (real_rows_in_strip - 1) * c_strip_width;
                            for pad_row in real_rows_in_strip..c_strip_height {
                                let dst = c_data_offset + pad_row * c_strip_width;
                                ext_cb_a.copy_within(last_real..last_real + c_strip_width, dst);
                                ext_cr_a.copy_within(last_real..last_real + c_strip_width, dst);
                            }
                        }
                    }

                    let below_ctx_start = (c_strip_height + 1) * c_strip_width;
                    let last_data = c_strip_height * c_strip_width;
                    // Set below context = edge replicate (segment boundary)
                    ext_cb_a.copy_within(last_data..last_data + c_strip_width, below_ctx_start);
                    ext_cr_a.copy_within(last_data..last_data + c_strip_width, below_ctx_start);

                    fixup_h_padding(&mut ext_cb_a);
                    fixup_h_padding(&mut ext_cr_a);

                    upsample_and_output(
                        last_mcu_row,
                        &y_strip_a,
                        &ext_cb_a,
                        &ext_cr_a,
                        &mut cb_up,
                        &mut cr_up,
                        &mut upsample_scratch,
                        &mut cs_cb,
                        &mut cs_cr,
                        rgb_chunk,
                    );

                    boundaries.push(boundary);
                    had_ac_overflow |= decoder.had_ac_overflow;
                    had_invalid_huffman |= decoder.had_invalid_huffman;
                }

                Ok((
                    SegmentWarnings {
                        had_ac_overflow,
                        had_invalid_huffman,
                        truncation_mcu,
                        had_padding_error,
                    },
                    boundaries,
                ))
            })
            .collect();

        // Separate warnings from boundary data (flatten sub-segment boundaries)
        let mut seg_boundaries: Vec<SegmentBoundary> = Vec::with_capacity(num_raw_segments);
        let mut seg_warnings: Vec<Result<SegmentWarnings>> = Vec::with_capacity(num_segments);
        for result in results {
            match result {
                Ok((warnings, boundaries)) => {
                    seg_warnings.push(Ok(warnings));
                    seg_boundaries.extend(boundaries);
                }
                Err(e) => {
                    seg_warnings.push(Err(e));
                }
            }
        }

        let (any_ac, any_huff, first_trunc, any_pad) =
            Self::aggregate_fused_warnings(seg_warnings)?;

        // Boundary fixup pass: each raw segment starts with edge-replicated
        // above/below chroma context.  At the junction between consecutive
        // segments the two rows adjacent to the boundary (bottom of seg N,
        // top of seg N+1) used the wrong vertical neighbour.  Re-upsample
        // those two rows with correct cross-segment chroma context and
        // re-do the color conversion.
        {
            use super::upsample::upsample_h2v2_libjpeg_row;

            for i in 0..seg_boundaries.len().saturating_sub(1) {
                let prev_seg = &seg_boundaries[i];
                let next_seg = &seg_boundaries[i + 1];

                let boundary_pixel_row = (i + 1) * mcu_rows_per_ri * mcu_pixel_height;
                let bot_pixel_row = boundary_pixel_row - 1;
                let top_pixel_row = boundary_pixel_row;

                if top_pixel_row >= height {
                    continue;
                }

                // Fix bottom row (last pixel row of segment i)
                // near = last chroma row of seg i, far = first chroma row of seg i+1
                {
                    let mut cb_row = vec![0i16; y_strip_width];
                    let mut cr_row = vec![0i16; y_strip_width];
                    let in_w = c_strip_width.min(downsampled_w);
                    upsample_h2v2_libjpeg_row(
                        &prev_seg.last_cb_row[..in_w],
                        &next_seg.first_cb_row[..in_w],
                        &mut cb_row,
                        in_w,
                        y_cols_this_image,
                        super::upsample::H2v2Bias::for_idct_method(idct_method, false),
                    );
                    upsample_h2v2_libjpeg_row(
                        &prev_seg.last_cr_row[..in_w],
                        &next_seg.first_cr_row[..in_w],
                        &mut cr_row,
                        in_w,
                        y_cols_this_image,
                        super::upsample::H2v2Bias::for_idct_method(idct_method, false),
                    );
                    let rgb_off = bot_pixel_row * rgb_row_bytes;
                    if rgb_off + y_cols_this_image * 3 <= rgb.len() {
                        kernel.row(
                            &prev_seg.last_y_row[..y_cols_this_image],
                            &cb_row,
                            &cr_row,
                            &mut rgb[rgb_off..rgb_off + y_cols_this_image * 3],
                        );
                    }
                }

                // Fix top row (first pixel row of segment i+1)
                // near = first chroma row of seg i+1, far = last chroma row of seg i
                {
                    let mut cb_row = vec![0i16; y_strip_width];
                    let mut cr_row = vec![0i16; y_strip_width];
                    let in_w = c_strip_width.min(downsampled_w);
                    upsample_h2v2_libjpeg_row(
                        &next_seg.first_cb_row[..in_w],
                        &prev_seg.last_cb_row[..in_w],
                        &mut cb_row,
                        in_w,
                        y_cols_this_image,
                        super::upsample::H2v2Bias::for_idct_method(idct_method, true),
                    );
                    upsample_h2v2_libjpeg_row(
                        &next_seg.first_cr_row[..in_w],
                        &prev_seg.last_cr_row[..in_w],
                        &mut cr_row,
                        in_w,
                        y_cols_this_image,
                        super::upsample::H2v2Bias::for_idct_method(idct_method, true),
                    );
                    let rgb_off = top_pixel_row * rgb_row_bytes;
                    if rgb_off + y_cols_this_image * 3 <= rgb.len() {
                        kernel.row(
                            &next_seg.first_y_row[..y_cols_this_image],
                            &cb_row,
                            &cr_row,
                            &mut rgb[rgb_off..rgb_off + y_cols_this_image * 3],
                        );
                    }
                }
            }
        }

        Ok((
            FusedResult(rgb),
            any_ac,
            any_huff,
            first_trunc,
            any_pad,
            total_mcus as u32,
        ))
    }

    /// Single-pass fused parallel decode for `C2H2V2` (`2x2, 2x2, 1x1`) frames
    /// (e.g. `QYbr ByQuarter`), supporting both box (nearest-neighbor) and fancy
    /// (triangle + 1-channel boundary fixup) upsampling of component 2.
    #[allow(clippy::too_many_arguments)]
    fn decode_fused_c2h2v2(
        &self,
        scan_components: &[(usize, u8, u8)],
        scan_data: &[u8],
        seg_starts: &[usize],
        seg_ends: &[usize],
        num_segments: usize,
        mcu_cols: usize,
        mcu_rows: usize,
        ri: usize,
        group_stride: usize,
        fancy: bool,
        idct_method: IdctMethod,
        kernel: RowKernel,
        stop: &dyn enough::Stop,
    ) -> FusedDecodeResult {
        debug_assert_eq!(kernel.layout(), Layout8::Rgb);

        let width = self.width as usize;
        let height = self.height as usize;
        let total_mcus = mcu_cols * mcu_rows;
        let num_raw_segments = seg_starts.len();

        let mcu_pixel_height = 16usize;
        let full_w = mcu_cols * 16;
        let full_h = 16usize;
        let c2_w = mcu_cols * 8;
        let c2_h = 8usize;
        let ext_h = if fancy { c2_h + 2 } else { c2_h };
        let c2_data_offset = if fancy { c2_w } else { 0 };

        let (idct_fn, fast_integer) = select_fused_idct(idct_method, kernel.is_q3());
        let upsample_fn: fn(&[i16], usize, usize, &mut [i16], usize, usize) =
            if idct_method.uses_turbo_h2v2_bias() {
                super::upsample::upsample_h2v2_i16_libjpeg_turbo
            } else {
                super::upsample::upsample_h2v2_i16_libjpeg
            };

        let (dc_tables, ac_tables) = self.build_huffman_tables(scan_components);
        let quant_tables: Vec<&[u16; DCT_BLOCK_SIZE]> = (0..3)
            .map(|ci| {
                self.quant_tables[self.components[ci].quant_table_idx as usize]
                    .as_ref()
                    .ok_or_else(|| Error::internal("missing quantization table"))
            })
            .collect::<Result<_>>()?;

        let scan_comps: Vec<(usize, u8, u8)> = scan_components.to_vec();
        let lenient = self.strictness.lenient_entropy_recovery();
        let permissive_rst = self.strictness.recovers_data_errors();
        let strict = self.strictness.is_strict();

        let comp_h_samps: [usize; 3] = [
            self.components[0].h_samp_factor as usize,
            self.components[1].h_samp_factor as usize,
            self.components[2].h_samp_factor as usize,
        ];
        let comp_v_samps: [usize; 3] = [
            self.components[0].v_samp_factor as usize,
            self.components[1].v_samp_factor as usize,
            self.components[2].v_samp_factor as usize,
        ];
        let actual_blocks_h: [usize; 3] =
            [width.div_ceil(8), width.div_ceil(8), width.div_ceil(16)];
        let actual_blocks_v: [usize; 3] =
            [height.div_ceil(8), height.div_ceil(8), height.div_ceil(16)];

        let rgb_size = checked_size_2d(width, height).and_then(|s| checked_size_2d(s, 3))?;
        let mut rgb: Vec<u8> =
            try_alloc_zeroed_bytes_pref(self.alloc_pref, true, rgb_size, "fused C2H2V2 RGB")?;

        let rgb_row_bytes = width * 3;
        let mcu_rows_per_ri = ri / mcu_cols;
        let mcu_rows_per_seg = mcu_rows_per_ri * group_stride;
        let pixel_rows_per_seg = mcu_rows_per_seg * mcu_pixel_height;
        let seg_rgb_bytes = pixel_rows_per_seg * rgb_row_bytes;
        let rgb_chunks: Vec<&mut [u8]> = rgb.chunks_mut(seg_rgb_bytes).collect();

        let upsample_out_height = ext_h * 2;
        let y_cols = width.min(full_w);
        let downsampled_w = width.div_ceil(2);
        let has_h_padding = downsampled_w < c2_w;
        let downsampled_h = height.div_ceil(2);

        struct C2Boundary {
            first_c0: Vec<i16>,
            first_c1: Vec<i16>,
            first_c2: Vec<i16>,
            last_c0: Vec<i16>,
            last_c1: Vec<i16>,
            last_c2: Vec<i16>,
        }

        let results: Vec<Result<(SegmentWarnings, Vec<C2Boundary>)>> = rgb_chunks
            .into_par_iter()
            .enumerate()
            .map(|(group_idx, rgb_chunk)| {
                let first_raw = group_idx * group_stride;
                let last_raw_excl = ((group_idx + 1) * group_stride).min(num_raw_segments);
                let group_first_pixel_row = (first_raw * mcu_rows_per_ri) * mcu_pixel_height;

                let mut coeffs_buf = [0i16; DCT_BLOCK_SIZE];
                let mut dequant_buf = [0i32; DCT_BLOCK_SIZE];
                let mut truncation_mcu: Option<u32> = None;
                let mut had_padding_error = false;
                let mut had_ac_overflow = false;
                let mut had_invalid_huffman = false;

                let full_size = full_w * full_h;
                let mut c0_a = vec![0i16; full_size];
                let mut c1_a = vec![0i16; full_size];
                let mut c2_a = vec![0i16; c2_w * ext_h];
                let mut c0_b = if fancy {
                    vec![0i16; full_size]
                } else {
                    Vec::new()
                };
                let mut c1_b = if fancy {
                    vec![0i16; full_size]
                } else {
                    Vec::new()
                };
                let mut c2_b = if fancy {
                    vec![0i16; c2_w * ext_h]
                } else {
                    Vec::new()
                };
                let mut c2_up = if fancy {
                    vec![0i16; upsample_out_height * full_w]
                } else {
                    Vec::new()
                };
                let mut boundaries = if fancy {
                    Vec::with_capacity(last_raw_excl - first_raw)
                } else {
                    Vec::new()
                };

                let fixup_h_padding = |buf: &mut [i16]| {
                    if has_h_padding {
                        super::parser::output_helpers::edge_replicate_h_padding(
                            buf,
                            downsampled_w,
                            c2_w,
                            ext_h,
                        );
                    }
                };

                let emit_fancy_row = |mcu_row: usize,
                                      c0: &[i16],
                                      c1: &[i16],
                                      ext_c2: &[i16],
                                      c2_up: &mut [i16],
                                      rgb_chunk: &mut [u8]| {
                    let pixel_row_start =
                        (mcu_row * mcu_pixel_height).saturating_sub(group_first_pixel_row);
                    let pixel_rows_this =
                        mcu_pixel_height.min(height.saturating_sub(mcu_row * mcu_pixel_height));
                    upsample_fn(ext_c2, c2_w, ext_h, c2_up, full_w, upsample_out_height);
                    for r in 0..pixel_rows_this {
                        let s = r * full_w;
                        let c = (2 + r) * full_w;
                        let o = (pixel_row_start + r) * rgb_row_bytes;
                        if o + y_cols * 3 <= rgb_chunk.len() {
                            kernel.row(
                                &c0[s..s + y_cols],
                                &c1[s..s + y_cols],
                                &c2_up[c..c + y_cols],
                                &mut rgb_chunk[o..o + y_cols * 3],
                            );
                        }
                    }
                };

                for raw_idx in first_raw..last_raw_excl {
                    if stop.should_stop() {
                        return Err(Error::cancelled());
                    }
                    let start_mcu = raw_idx * ri;
                    let end_mcu = (start_mcu + ri).min(total_mcus);
                    if start_mcu >= total_mcus {
                        break;
                    }
                    let first_mcu_row = start_mcu / mcu_cols;
                    let last_mcu_row = (end_mcu - 1) / mcu_cols;
                    let seg_mcu_rows = last_mcu_row - first_mcu_row + 1;

                    let seg_slice = &scan_data[seg_starts[raw_idx]..seg_ends[raw_idx]];
                    let mut decoder = EntropyDecoder::new(seg_slice);
                    if lenient {
                        decoder.set_lenient(true);
                    }
                    if permissive_rst {
                        decoder.set_permissive_rst(true);
                    }
                    for &(_ci, dc_t, ac_t) in &scan_comps {
                        let dc_idx = (dc_t as usize).min(MAX_HUFFMAN_TABLES - 1);
                        let ac_idx = (ac_t as usize).min(MAX_HUFFMAN_TABLES - 1);
                        if let Some(ref table) = dc_tables[dc_idx] {
                            decoder.set_dc_table(dc_idx, table);
                        }
                        if let Some(ref table) = ac_tables[ac_idx] {
                            decoder.set_ac_table(ac_idx, table);
                        }
                    }

                    let mut boundary = if fancy {
                        Some(C2Boundary {
                            first_c0: vec![0i16; full_w],
                            first_c1: vec![0i16; full_w],
                            first_c2: vec![0i16; c2_w],
                            last_c0: vec![0i16; full_w],
                            last_c1: vec![0i16; full_w],
                            last_c2: vec![0i16; c2_w],
                        })
                    } else {
                        None
                    };

                    let mut prev_coeff_count: u8 = 64;
                    for local_row in 0..seg_mcu_rows {
                        let mcu_row = first_mcu_row + local_row;
                        let (dst_c0, dst_c1, dst_c2) = if fancy {
                            (&mut c0_b, &mut c1_b, &mut c2_b)
                        } else {
                            (&mut c0_a, &mut c1_a, &mut c2_a)
                        };

                        for mcu_col in 0..mcu_cols {
                            let mcu_idx = mcu_row * mcu_cols + mcu_col;
                            if mcu_idx >= end_mcu {
                                break;
                            }
                            for &(comp_idx, dc_t, ac_t) in &scan_comps {
                                let h_samp = comp_h_samps[comp_idx];
                                let v_samp = comp_v_samps[comp_idx];
                                for v in 0..v_samp {
                                    for h in 0..h_samp {
                                        let is_padding = mcu_col * h_samp + h
                                            >= actual_blocks_h[comp_idx]
                                            || mcu_row * v_samp + v >= actual_blocks_v[comp_idx];
                                        let padding_state = if is_padding && !strict {
                                            Some(decoder.save_state())
                                        } else {
                                            None
                                        };
                                        let count = match decoder.decode_block_into(
                                            &mut coeffs_buf,
                                            prev_coeff_count,
                                            comp_idx,
                                            dc_t as usize,
                                            ac_t as usize,
                                        ) {
                                            Ok(ScanRead::Value(c)) => c,
                                            Ok(
                                                end @ (ScanRead::EndOfScan | ScanRead::Truncated),
                                            ) => {
                                                if let Some(state) = padding_state
                                                    && matches!(end, ScanRead::EndOfScan)
                                                {
                                                    decoder.restore_state(state);
                                                    coeffs_buf = [0i16; DCT_BLOCK_SIZE];
                                                    had_padding_error = true;
                                                    prev_coeff_count = 64;
                                                    continue;
                                                }
                                                if truncation_mcu.is_none() {
                                                    truncation_mcu = Some(mcu_idx as u32);
                                                }
                                                coeffs_buf = [0i16; DCT_BLOCK_SIZE];
                                                1
                                            }
                                            Err(e) => {
                                                if let Some(state) = padding_state {
                                                    decoder.restore_state(state);
                                                    coeffs_buf = [0i16; DCT_BLOCK_SIZE];
                                                    had_padding_error = true;
                                                    prev_coeff_count = 64;
                                                    continue;
                                                }
                                                return Err(e);
                                            }
                                        };
                                        prev_coeff_count = count;
                                        let (strip, stride, off) = if comp_idx == 0 {
                                            (
                                                &mut *dst_c0,
                                                full_w,
                                                (v * 8) * full_w + mcu_col * 16 + h * 8,
                                            )
                                        } else if comp_idx == 1 {
                                            (
                                                &mut *dst_c1,
                                                full_w,
                                                (v * 8) * full_w + mcu_col * 16 + h * 8,
                                            )
                                        } else {
                                            (
                                                &mut *dst_c2,
                                                c2_w,
                                                c2_data_offset
                                                    + (v * 8) * c2_w
                                                    + mcu_col * 8
                                                    + h * 8,
                                            )
                                        };
                                        if fast_integer {
                                            super::idct_int::idct_int_ifast_zigzag(
                                                &coeffs_buf,
                                                count,
                                                &super::idct_int::ifast_multipliers(
                                                    quant_tables[comp_idx],
                                                ),
                                                &mut strip[off..],
                                                stride,
                                            );
                                        } else {
                                            if count <= 1 {
                                                dequant_buf[0] = coeffs_buf[0] as i32
                                                    * quant_tables[comp_idx][0] as i32;
                                            } else {
                                                dequantize_unzigzag_i32_into_partial(
                                                    &coeffs_buf,
                                                    quant_tables[comp_idx],
                                                    &mut dequant_buf,
                                                    count,
                                                );
                                            }
                                            idct_fn(
                                                &mut dequant_buf,
                                                &mut strip[off..],
                                                stride,
                                                count,
                                            );
                                        }
                                    }
                                }
                            }
                        }

                        if fancy {
                            if local_row == 0 {
                                c2_b.copy_within(c2_w..2 * c2_w, 0);
                            } else {
                                let below_start = (c2_h + 1) * c2_w;
                                c2_a[below_start..below_start + c2_w]
                                    .copy_from_slice(&c2_b[c2_w..2 * c2_w]);
                                fixup_h_padding(&mut c2_a);
                                emit_fancy_row(
                                    mcu_row - 1,
                                    &c0_a,
                                    &c1_a,
                                    &c2_a,
                                    &mut c2_up,
                                    rgb_chunk,
                                );
                                let last_data = c2_h * c2_w;
                                c2_b[..c2_w].copy_from_slice(&c2_a[last_data..last_data + c2_w]);
                            }
                            if let Some(ref mut b) = boundary {
                                if local_row == 0 {
                                    b.first_c0.copy_from_slice(&c0_b[..full_w]);
                                    b.first_c1.copy_from_slice(&c1_b[..full_w]);
                                    b.first_c2.copy_from_slice(&c2_b[c2_w..2 * c2_w]);
                                }
                                if local_row == seg_mcu_rows - 1 {
                                    let last_full = (full_h - 1) * full_w;
                                    let last_data = c2_h * c2_w;
                                    b.last_c0
                                        .copy_from_slice(&c0_b[last_full..last_full + full_w]);
                                    b.last_c1
                                        .copy_from_slice(&c1_b[last_full..last_full + full_w]);
                                    b.last_c2
                                        .copy_from_slice(&c2_b[last_data..last_data + c2_w]);
                                }
                            }
                            core::mem::swap(&mut c0_a, &mut c0_b);
                            core::mem::swap(&mut c1_a, &mut c1_b);
                            core::mem::swap(&mut c2_a, &mut c2_b);
                        } else {
                            let pixel_row_start =
                                (mcu_row * mcu_pixel_height).saturating_sub(group_first_pixel_row);
                            let pixel_rows_this = mcu_pixel_height
                                .min(height.saturating_sub(mcu_row * mcu_pixel_height));
                            for r in 0..pixel_rows_this {
                                let s = r * full_w;
                                let c = (r / 2).min(c2_h - 1) * c2_w;
                                let o = (pixel_row_start + r) * rgb_row_bytes;
                                if o + y_cols * 3 <= rgb_chunk.len() {
                                    kernel.row_c2_h2(
                                        &c0_a[s..s + y_cols],
                                        &c1_a[s..s + y_cols],
                                        &c2_a[c..c + c2_w],
                                        &mut rgb_chunk[o..o + y_cols * 3],
                                    );
                                }
                            }
                        }
                    }

                    if fancy {
                        if last_mcu_row == mcu_rows - 1 {
                            let real_rows =
                                c2_h.min(downsampled_h.saturating_sub(last_mcu_row * c2_h));
                            if real_rows < c2_h {
                                let last_real = c2_data_offset + (real_rows - 1) * c2_w;
                                for pad_row in real_rows..c2_h {
                                    let dst = c2_data_offset + pad_row * c2_w;
                                    c2_a.copy_within(last_real..last_real + c2_w, dst);
                                }
                            }
                        }
                        let below_start = (c2_h + 1) * c2_w;
                        let last_data = c2_h * c2_w;
                        c2_a.copy_within(last_data..last_data + c2_w, below_start);
                        fixup_h_padding(&mut c2_a);
                        emit_fancy_row(last_mcu_row, &c0_a, &c1_a, &c2_a, &mut c2_up, rgb_chunk);
                        if let Some(b) = boundary {
                            boundaries.push(b);
                        }
                    }

                    had_ac_overflow |= decoder.had_ac_overflow;
                    had_invalid_huffman |= decoder.had_invalid_huffman;
                }

                Ok((
                    SegmentWarnings {
                        had_ac_overflow,
                        had_invalid_huffman,
                        truncation_mcu,
                        had_padding_error,
                    },
                    boundaries,
                ))
            })
            .collect();

        let mut seg_boundaries = Vec::with_capacity(if fancy { num_raw_segments } else { 0 });
        let mut seg_warnings = Vec::with_capacity(num_segments);
        for res in results {
            match res {
                Ok((w, b)) => {
                    seg_warnings.push(Ok(w));
                    seg_boundaries.extend(b);
                }
                Err(e) => seg_warnings.push(Err(e)),
            }
        }
        let (any_ac, any_huff, first_trunc, any_pad) =
            Self::aggregate_fused_warnings(seg_warnings)?;

        if fancy {
            use super::upsample::upsample_h2v2_libjpeg_row;
            let in_w = c2_w.min(downsampled_w);
            let mut c2_row = vec![0i16; full_w];
            for i in 0..seg_boundaries.len().saturating_sub(1) {
                let prev_seg = &seg_boundaries[i];
                let next_seg = &seg_boundaries[i + 1];
                let boundary_pixel_row = (i + 1) * mcu_rows_per_ri * mcu_pixel_height;
                let bot_pixel_row = boundary_pixel_row - 1;
                let top_pixel_row = boundary_pixel_row;
                if top_pixel_row >= height {
                    continue;
                }

                // Bottom row of segment i
                upsample_h2v2_libjpeg_row(
                    &prev_seg.last_c2[..in_w],
                    &next_seg.first_c2[..in_w],
                    &mut c2_row,
                    in_w,
                    y_cols,
                    super::upsample::H2v2Bias::for_idct_method(idct_method, false),
                );
                let bot_off = bot_pixel_row * rgb_row_bytes;
                if bot_off + y_cols * 3 <= rgb.len() {
                    kernel.row(
                        &prev_seg.last_c0[..y_cols],
                        &prev_seg.last_c1[..y_cols],
                        &c2_row,
                        &mut rgb[bot_off..bot_off + y_cols * 3],
                    );
                }

                // Top row of segment i+1
                upsample_h2v2_libjpeg_row(
                    &next_seg.first_c2[..in_w],
                    &prev_seg.last_c2[..in_w],
                    &mut c2_row,
                    in_w,
                    y_cols,
                    super::upsample::H2v2Bias::for_idct_method(idct_method, true),
                );
                let top_off = top_pixel_row * rgb_row_bytes;
                if top_off + y_cols * 3 <= rgb.len() {
                    kernel.row(
                        &next_seg.first_c0[..y_cols],
                        &next_seg.first_c1[..y_cols],
                        &c2_row,
                        &mut rgb[top_off..top_off + y_cols * 3],
                    );
                }
            }
        }

        Ok((
            FusedResult(rgb),
            any_ac,
            any_huff,
            first_trunc,
            any_pad,
            total_mcus as u32,
        ))
    }

    /// Aggregate warnings from fused decode segments.
    ///
    /// Returns aggregated warning flags. Propagates any errors from segments.
    fn aggregate_fused_warnings(
        seg_warnings: Vec<Result<SegmentWarnings>>,
    ) -> Result<(bool, bool, Option<u32>, bool)> {
        let mut any_ac_overflow = false;
        let mut any_invalid_huffman = false;
        let mut first_truncation: Option<u32> = None;
        let mut any_padding_error = false;

        for result in seg_warnings {
            let w = result?;
            any_ac_overflow |= w.had_ac_overflow;
            any_invalid_huffman |= w.had_invalid_huffman;
            any_padding_error |= w.had_padding_error;
            if let Some(mcu) = w.truncation_mcu {
                first_truncation = Some(match first_truncation {
                    Some(existing) => existing.min(mcu),
                    None => mcu,
                });
            }
        }

        Ok((
            any_ac_overflow,
            any_invalid_huffman,
            first_truncation,
            any_padding_error,
        ))
    }
}

// ── Wave-based parallel decode state ─────────────────────────────────────────

/// State for wave-based parallel scanline decode.
///
/// Captures everything needed to decode arbitrary restart segments on demand,
/// outliving the `JpegParser`. The scanline reader holds this and decodes
/// `wave_size` segments at a time into a reusable buffer, serving rows from
/// it, then recycling the buffer for the next wave.
///
/// **Prototype scope**: Box filter 4:2:0 path only.
pub(super) struct WaveParallelState {
    /// Byte offset where scan data begins in the JPEG data.
    pub scan_data_start: usize,
    /// Per-segment byte offsets (relative to scan_data_start).
    pub seg_starts: Vec<usize>,
    pub seg_ends: Vec<usize>,

    // Owned Huffman tables
    pub dc_tables: super::parser::HuffmanTables,
    pub ac_tables: super::parser::HuffmanTables,

    // Per-component quant tables (indexed by component, not table slot)
    pub quant_tables: Vec<[u16; DCT_BLOCK_SIZE]>,

    // Scan component mapping: (comp_idx, dc_table_idx, ac_table_idx)
    pub scan_comps: Vec<(usize, u8, u8)>,

    // Dimensions
    pub width: usize,
    pub height: usize,
    pub mcu_cols: usize,
    pub mcu_rows: usize,
    pub ri: usize,
    pub max_v_samp: usize,

    // Per-component sampling
    pub comp_h_samps: Vec<usize>,
    pub comp_v_samps: Vec<usize>,
    pub actual_blocks_h: Vec<usize>,
    pub actual_blocks_v: Vec<usize>,

    // Config
    pub lenient: bool,
    pub permissive_rst: bool,
    pub strict: bool,
    pub idct_method: IdctMethod,
    /// The frame's colour model and its planes → RGB rows kernel (wave box
    /// output).
    pub color_model: super::color_model::ColorModel,
    /// The sampling shape classified at SOF.
    pub shape: super::color_model::FrameShape,
    pub kernel: RowKernel,

    pub(super) workers: Vec<Worker>,
    // Wave parameters
    pub wave_size: usize,
    pub num_segments: usize,
    pub mcu_pixel_height: usize,
    pub pixel_rows_per_seg: usize,
}

impl WaveParallelState {
    /// The frame's chroma subsampling, for reporting, from the shape
    /// classified at SOF. Wave-only readers serve H2V1 and H2V2 frames
    /// (`PathPlan::mcu_kernel`); planar waves also 4:4:4 and gray.
    pub(super) fn subsampling(&self) -> crate::types::Subsampling {
        use super::color_model::ChromaLayout;
        use crate::types::Subsampling;
        match self.shape.chroma {
            ChromaLayout::H2V2 => Subsampling::S420,
            ChromaLayout::H2V1 => Subsampling::S422,
            ChromaLayout::H1V2 => Subsampling::S440,
            ChromaLayout::Gray
            | ChromaLayout::S444
            | ChromaLayout::C2H2V2
            | ChromaLayout::Other => Subsampling::S444,
        }
    }
    /// Allocate scratch together with the admitted wave's pixel storage.
    /// Each segment slot can be reused even if Rayon moves it to another
    /// thread. A strip reader that never requests planes needs no slots.
    pub(super) fn allocate_workers(&mut self) -> Result<()> {
        use crate::foundation::alloc::try_alloc_vec;
        debug_assert!(self.workers.is_empty());
        let strip_len = |i: usize| self.mcu_cols * self.comp_h_samps[i] * self.comp_v_samps[i] * 64;
        let y = strip_len(0);
        let c = if self.scan_comps.len() >= 3 {
            strip_len(1)
        } else {
            0
        };
        let mut workers = try_with_capacity(self.wave_size, "native workers")?;
        for _ in 0..self.wave_size {
            workers.push(Worker::new(NativeWaveScratch {
                y: try_alloc_vec(y, "native worker scratch")?,
                cb: try_alloc_vec(c, "native worker scratch")?,
                cr: try_alloc_vec(c, "native worker scratch")?,
            }));
        }
        self.workers = workers;
        Ok(())
    }

    /// Create wave state from parsed scan data and admitted offsets.
    pub fn new(
        scan_data: &super::parser::ParsedScanData,
        seg_starts: Vec<usize>,
        seg_ends: Vec<usize>,
        strictness: super::Strictness,
        idct_method: IdctMethod,
        kernel: RowKernel,
        wave_size: usize,
    ) -> Result<Self> {
        let width = scan_data.width as usize;
        let height = scan_data.height as usize;
        let num_comps = scan_data.num_components as usize;
        debug_assert_eq!(kernel.layout(), Layout8::Rgb);

        let max_h_samp = scan_data.h_samp[..num_comps]
            .iter()
            .copied()
            .max()
            .unwrap_or(1) as usize;
        let max_v_samp = scan_data.v_samp[..num_comps]
            .iter()
            .copied()
            .max()
            .unwrap_or(1) as usize;

        let mcu_width = max_h_samp * 8;
        let mcu_height = max_v_samp * 8;
        let mcu_cols = (width + mcu_width - 1) / mcu_width;
        let mcu_rows = (height + mcu_height - 1) / mcu_height;
        let ri = scan_data.restart_interval as usize;
        let mcu_rows_per_ri = ri / mcu_cols;
        let pixel_rows_per_seg = mcu_rows_per_ri * mcu_height;

        let mut scan_comps = try_with_capacity(num_comps, "wave components")?;
        let mut quant_tables = try_with_capacity(num_comps, "wave quantization")?;
        let mut comp_h_samps = try_with_capacity(num_comps, "wave sampling")?;
        let mut comp_v_samps = try_with_capacity(num_comps, "wave sampling")?;
        let mut actual_blocks_h = try_with_capacity(num_comps, "wave blocks")?;
        let mut actual_blocks_v = try_with_capacity(num_comps, "wave blocks")?;
        let mut dc_tables = super::parser::empty_huffman_tables()?;
        let mut ac_tables = super::parser::empty_huffman_tables()?;
        for i in 0..num_comps {
            let (dc, ac) = scan_data.table_mapping[i];
            scan_comps.push((i, dc as u8, ac as u8));
            let dc = dc.min(MAX_HUFFMAN_TABLES - 1);
            let ac = ac.min(MAX_HUFFMAN_TABLES - 1);
            if dc_tables[dc].is_none() {
                let table = scan_data.dc_tables[dc].as_ref().unwrap_or_else(|| {
                    if dc == 0 {
                        HuffmanDecodeTable::std_dc_luminance()
                    } else {
                        HuffmanDecodeTable::std_dc_chrominance()
                    }
                });
                dc_tables[dc] = Some(copy_wave_table(table)?);
            }
            if ac_tables[ac].is_none() {
                let table = scan_data.ac_tables[ac].as_ref().unwrap_or_else(|| {
                    if ac == 0 {
                        HuffmanDecodeTable::std_ac_luminance()
                    } else {
                        HuffmanDecodeTable::std_ac_chrominance()
                    }
                });
                ac_tables[ac] = Some(copy_wave_table(table)?);
            }
            quant_tables.push(
                scan_data.quant_tables[scan_data.quant_indices[i]]
                    .ok_or_else(|| Error::internal("missing quantization table"))?,
            );
            let h = scan_data.h_samp[i] as usize;
            let v = scan_data.v_samp[i] as usize;
            comp_h_samps.push(h);
            comp_v_samps.push(v);
            actual_blocks_h.push((width * h).div_ceil(max_h_samp * 8));
            actual_blocks_v.push((height * v).div_ceil(max_v_samp * 8));
        }
        let lenient = strictness.lenient_entropy_recovery();
        let permissive_rst = strictness.recovers_data_errors();
        let strict = strictness.is_strict();

        let num_segments = seg_starts.len();

        Ok(WaveParallelState {
            workers: Vec::new(),
            scan_data_start: scan_data.scan_data_start,
            seg_starts,
            seg_ends,
            dc_tables,
            ac_tables,
            quant_tables,
            scan_comps,
            width,
            height,
            mcu_cols,
            mcu_rows,
            ri,
            max_v_samp,
            comp_h_samps,
            comp_v_samps,
            actual_blocks_h,
            actual_blocks_v,
            lenient,
            permissive_rst,
            strict,
            idct_method: idct_method.for_components(num_comps),
            color_model: scan_data.color_model,
            shape: scan_data.shape,
            kernel,
            wave_size,
            num_segments,
            mcu_pixel_height: mcu_height,
            pixel_rows_per_seg,
        })
    }

    /// Decode a wave of segments in parallel, writing RGB output to `wave_buf`.
    ///
    /// Decodes segments `seg_range_start..seg_range_end` using rayon, with each
    /// segment writing to its corresponding chunk in `wave_buf`.
    ///
    /// Returns the number of valid pixel rows written.
    pub fn decode_wave_box<T: Send>(
        &self,
        jpeg_data: &[u8],
        seg_range_start: usize,
        seg_range_end: usize,
        wave_buf: &mut [T],
        render: fn(RowKernel, &[i16], &[i16], &[i16], &mut [T]),
        stop: &dyn enough::Stop,
    ) -> Result<usize> {
        let wave_count = seg_range_end - seg_range_start;
        if wave_count == 0 {
            return Ok(0);
        }

        let scan_data = &jpeg_data[self.scan_data_start..];
        let row_pixels = self.width;
        let seg_pixels = self.pixel_rows_per_seg * row_pixels;
        let total_mcus = self.mcu_cols * self.mcu_rows;

        let y_h = self.comp_h_samps[0];
        let y_strip_width = self.mcu_cols * y_h * 8;
        let c_strip_width = self.mcu_cols * self.comp_h_samps[1] * 8;

        let (idct_fn, fast_integer) = select_fused_idct(self.idct_method, self.kernel.is_q3());

        wave_buf[..wave_count * seg_pixels]
            .par_chunks_mut(seg_pixels)
            .enumerate()
            .try_for_each(|(i, rgb_chunk)| {
                let raw_idx = seg_range_start + i;
                let seg_start = self.seg_starts[raw_idx];
                let seg_end = self.seg_ends[raw_idx];
                let seg_data = &scan_data[seg_start..seg_end];

                // One restart interval per slot. A shortened index must
                // never extend the last slot to the remaining frame height.
                let mcu_start = raw_idx * self.ri;
                let mcu_end = (mcu_start + self.ri).min(total_mcus);

                let mut decoder = JpegParser::setup_segment_decoder(
                    seg_data,
                    &self.scan_comps,
                    &self.dc_tables[..],
                    &self.ac_tables[..],
                    self.lenient,
                    self.permissive_rst,
                );

                let mut coeffs_buf = [0i16; DCT_BLOCK_SIZE];
                let mut dequant_buf = [0i32; DCT_BLOCK_SIZE];
                let mut prev_coeff_count: u8 = 64;
                let mut truncation_mcu: Option<u32> = None;
                let mut had_padding_error = false;

                let mut worker = self.workers[i]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let NativeWaveScratch {
                    y: y_strip,
                    cb: cb_strip,
                    cr: cr_strip,
                } = &mut *worker;

                let first_mcu_row = mcu_start / self.mcu_cols;
                let mut current_mcu_row = first_mcu_row;
                let seg_first_pixel_row = first_mcu_row * self.mcu_pixel_height;

                let flush_mcu_row = |current_mcu_row: usize,
                                     y_strip: &[i16],
                                     cb_strip: &[i16],
                                     cr_strip: &[i16],
                                     rgb_chunk: &mut [T]|
                 -> Result<()> {
                    let pixel_row_start = (current_mcu_row * self.mcu_pixel_height)
                        .saturating_sub(seg_first_pixel_row);
                    let pixel_rows_this = self.mcu_pixel_height.min(
                        self.height
                            .saturating_sub(current_mcu_row * self.mcu_pixel_height),
                    );
                    let cols_this = self.width.min(y_strip_width);

                    for py in 0..pixel_rows_this {
                        stop.check()?;
                        let y_off = py * y_strip_width;
                        let c_row = py / (self.max_v_samp / self.comp_v_samps[1].max(1));
                        let c_off = c_row * c_strip_width;
                        let rgb_off = (pixel_row_start + py) * row_pixels;
                        render(
                            self.kernel,
                            &y_strip[y_off..y_off + cols_this],
                            &cb_strip[c_off..],
                            &cr_strip[c_off..],
                            &mut rgb_chunk[rgb_off..rgb_off + cols_this],
                        );
                    }
                    Ok(())
                };

                for mcu_idx in mcu_start..mcu_end {
                    stop.check()?;
                    let mcu_row = mcu_idx / self.mcu_cols;
                    let mcu_col = mcu_idx % self.mcu_cols;

                    if mcu_row != current_mcu_row {
                        flush_mcu_row(current_mcu_row, y_strip, cb_strip, cr_strip, rgb_chunk)?;
                        current_mcu_row = mcu_row;
                    }

                    for (sc_idx, (comp_idx, dc_table, ac_table)) in
                        self.scan_comps.iter().enumerate()
                    {
                        let h_samp = self.comp_h_samps[*comp_idx];
                        let v_samp = self.comp_v_samps[*comp_idx];

                        let (strip, strip_stride) = match sc_idx {
                            0 => (&mut *y_strip, y_strip_width),
                            1 => (&mut *cb_strip, c_strip_width),
                            _ => (&mut *cr_strip, c_strip_width),
                        };

                        for v in 0..v_samp {
                            for h in 0..h_samp {
                                let block_x = mcu_col * h_samp + h;
                                let block_y = mcu_row * v_samp + v;
                                let is_padding = block_x >= self.actual_blocks_h[*comp_idx]
                                    || block_y >= self.actual_blocks_v[*comp_idx];

                                let padding_state = if is_padding && !self.strict {
                                    Some(decoder.save_state())
                                } else {
                                    None
                                };

                                let count = match decoder.decode_block_into(
                                    &mut coeffs_buf,
                                    prev_coeff_count,
                                    *comp_idx,
                                    *dc_table as usize,
                                    *ac_table as usize,
                                ) {
                                    Ok(ScanRead::Value(c)) => c,
                                    Ok(end @ (ScanRead::EndOfScan | ScanRead::Truncated)) => {
                                        // A marker inside a padding block means the encoder omitted
                                        // it: rewind and let the next block read those bits. A cut
                                        // (`Truncated`) is a cut wherever it lands — rewinding would
                                        // hand the padding block's bits to the NEXT block (#92).
                                        if let Some(state) = padding_state
                                            && matches!(end, ScanRead::EndOfScan)
                                        {
                                            decoder.restore_state(state);
                                            coeffs_buf = [0i16; 64];
                                            had_padding_error = true;
                                            prev_coeff_count = 64;
                                            continue;
                                        }
                                        if truncation_mcu.is_none() {
                                            truncation_mcu = Some(mcu_idx as u32);
                                        }
                                        coeffs_buf = [0i16; 64];
                                        1
                                    }
                                    Err(e) => {
                                        if let Some(state) = padding_state {
                                            decoder.restore_state(state);
                                            coeffs_buf = [0i16; 64];
                                            had_padding_error = true;
                                            prev_coeff_count = 64;
                                            continue;
                                        }
                                        return Err(e);
                                    }
                                };
                                prev_coeff_count = count;

                                let block_px = mcu_col * h_samp * 8 + h * 8;
                                let block_py = v * 8;
                                let strip_off = block_py * strip_stride + block_px;

                                if fast_integer {
                                    super::idct_int::idct_int_ifast_zigzag(
                                        &coeffs_buf,
                                        count,
                                        &super::idct_int::ifast_multipliers(
                                            &self.quant_tables[*comp_idx],
                                        ),
                                        &mut strip[strip_off..],
                                        strip_stride,
                                    );
                                } else {
                                    if count <= 1 {
                                        dequant_buf[0] = coeffs_buf[0] as i32
                                            * self.quant_tables[*comp_idx][0] as i32;
                                    } else {
                                        dequantize_unzigzag_i32_into_partial(
                                            &coeffs_buf,
                                            &self.quant_tables[*comp_idx],
                                            &mut dequant_buf,
                                            count,
                                        );
                                    }
                                    idct_fn(
                                        &mut dequant_buf,
                                        &mut strip[strip_off..],
                                        strip_stride,
                                        count,
                                    );
                                }
                            }
                        }
                    }
                }

                // Flush last MCU row
                flush_mcu_row(current_mcu_row, y_strip, cb_strip, cr_strip, rgb_chunk)?;

                SegmentWarnings {
                    had_ac_overflow: decoder.had_ac_overflow,
                    had_invalid_huffman: decoder.had_invalid_huffman,
                    truncation_mcu,
                    had_padding_error,
                }
                .refuse_under_strict(self.strict)
            })?;

        // Compute valid pixel rows
        let first_row = seg_range_start * self.pixel_rows_per_seg;
        let last_row = (seg_range_end * self.pixel_rows_per_seg).min(self.height);
        Ok(last_row.saturating_sub(first_row))
    }

    /// Number of native chroma pixel rows per restart segment.
    pub fn chroma_rows_per_seg(&self) -> usize {
        if self.scan_comps.len() < 2 {
            return 0;
        }
        let c_v = self.comp_v_samps[1].max(1);
        let v_scale = self.max_v_samp / c_v;
        self.pixel_rows_per_seg / v_scale
    }

    /// Native chroma strip width in pixels.
    pub fn chroma_width(&self) -> usize {
        if self.scan_comps.len() < 2 {
            return 0;
        }
        self.mcu_cols * self.comp_h_samps[1] * 8
    }

    /// Decode a wave of segments in parallel, writing planar i16 Y/Cb/Cr output.
    ///
    /// No upsampling or color conversion — raw IDCT samples at native resolution.
    /// Y is written to `wave_y`, Cb to `wave_cb`, Cr to `wave_cr`.
    ///
    /// Returns `(luma_rows, chroma_rows)` written.
    pub fn decode_wave_planar(
        &self,
        jpeg_data: &[u8],
        seg_range_start: usize,
        seg_range_end: usize,
        wave_y: &mut [i16],
        wave_cb: &mut [i16],
        wave_cr: &mut [i16],
        stop: &dyn enough::Stop,
    ) -> Result<(usize, usize)> {
        let wave_count = seg_range_end - seg_range_start;
        if wave_count == 0 {
            return Ok((0, 0));
        }

        let scan_data = &jpeg_data[self.scan_data_start..];
        let total_mcus = self.mcu_cols * self.mcu_rows;

        let y_h = self.comp_h_samps[0];
        let y_strip_width = self.mcu_cols * y_h * 8;

        let num_comps = self.scan_comps.len();
        let has_chroma = num_comps >= 3;
        let c_strip_width = if has_chroma {
            self.mcu_cols * self.comp_h_samps[1] * 8
        } else {
            0
        };
        let c_strip_height = if has_chroma {
            self.comp_v_samps[1] * 8
        } else {
            0
        };

        let luma_rows_per_seg = self.pixel_rows_per_seg;
        let chroma_rows_per_seg = self.chroma_rows_per_seg();
        let y_seg_samples = luma_rows_per_seg * self.width;
        let c_seg_samples = if has_chroma {
            chroma_rows_per_seg * self.chroma_width()
        } else {
            0
        };

        let (idct_fn, fast_integer) = select_fused_idct(self.idct_method, false);

        struct SegChunks<'a> {
            y: &'a mut [i16],
            cb: Option<&'a mut [i16]>,
            cr: Option<&'a mut [i16]>,
        }
        let work = |i: usize, y: &mut [i16], cb: Option<&mut [i16]>, cr: Option<&mut [i16]>| {
            let decode = |scratch: &mut NativeWaveScratch| {
                let mut chunks = SegChunks { y, cb, cr };
                let raw_idx = seg_range_start + i;
                let seg_start = self.seg_starts[raw_idx];
                let seg_end = self.seg_ends[raw_idx];
                let seg_data = &scan_data[seg_start..seg_end];

                // One restart interval per slot. A shortened index must
                // never extend the last slot to the remaining frame height.
                let mcu_start = raw_idx * self.ri;
                let mcu_end = (mcu_start + self.ri).min(total_mcus);

                let mut decoder = JpegParser::setup_segment_decoder(
                    seg_data,
                    &self.scan_comps,
                    &self.dc_tables[..],
                    &self.ac_tables[..],
                    self.lenient,
                    self.permissive_rst,
                );

                let mut coeffs_buf = [0i16; DCT_BLOCK_SIZE];
                let mut dequant_buf = [0i32; DCT_BLOCK_SIZE];
                let mut prev_coeff_count: u8 = 64;
                let mut truncation_mcu: Option<u32> = None;
                let mut had_padding_error = false;

                let NativeWaveScratch {
                    y: y_strip,
                    cb: cb_strip_buf,
                    cr: cr_strip_buf,
                } = scratch;

                let first_mcu_row = mcu_start / self.mcu_cols;
                let mut current_mcu_row = first_mcu_row;
                let seg_first_pixel_row = first_mcu_row * self.mcu_pixel_height;
                let seg_first_chroma_row = if has_chroma {
                    first_mcu_row * c_strip_height
                } else {
                    0
                };

                // Geometry for flush
                let img_width = self.width;
                let img_height = self.height;
                let mcu_pixel_height = self.mcu_pixel_height;
                let max_v = self.max_v_samp;
                let chroma_out_width = self.chroma_width();
                // Subsampled chroma's padding columns repeat the last real
                // column, as the strip's `truncate_chroma_padding` makes them.
                let chroma_real_width = match self.subsampling() {
                    crate::types::Subsampling::S444 => chroma_out_width,
                    _ => {
                        let max_h = self.comp_h_samps.iter().copied().max().unwrap_or(1);
                        let c_h = self.comp_h_samps.get(1).copied().unwrap_or(1).max(1);
                        img_width.div_ceil(max_h / c_h)
                    }
                };

                // Main decode loop
                for mcu_idx in mcu_start..mcu_end {
                    stop.check()?;
                    let mcu_row = mcu_idx / self.mcu_cols;
                    let mcu_col = mcu_idx % self.mcu_cols;

                    if mcu_row != current_mcu_row {
                        // Flush luma
                        flush_planar_luma(
                            current_mcu_row,
                            y_strip,
                            y_strip_width,
                            chunks.y,
                            img_width,
                            img_height,
                            mcu_pixel_height,
                            seg_first_pixel_row,
                        );
                        // Flush chroma
                        if let (Some(cb_out), Some(cr_out)) = (&mut chunks.cb, &mut chunks.cr) {
                            flush_planar_chroma(
                                current_mcu_row,
                                cb_strip_buf,
                                cr_strip_buf,
                                c_strip_width,
                                c_strip_height,
                                cb_out,
                                cr_out,
                                chroma_out_width,
                                chroma_real_width,
                                img_height,
                                max_v,
                                seg_first_chroma_row,
                            );
                        }
                        current_mcu_row = mcu_row;
                    }

                    for (sc_idx, (comp_idx, dc_table, ac_table)) in
                        self.scan_comps.iter().enumerate()
                    {
                        let h_samp = self.comp_h_samps[*comp_idx];
                        let v_samp = self.comp_v_samps[*comp_idx];

                        let (strip, strip_stride) = match sc_idx {
                            0 => (&mut *y_strip, y_strip_width),
                            1 => (&mut *cb_strip_buf, c_strip_width),
                            _ => (&mut *cr_strip_buf, c_strip_width),
                        };

                        for v in 0..v_samp {
                            for h in 0..h_samp {
                                let block_x = mcu_col * h_samp + h;
                                let block_y = mcu_row * v_samp + v;
                                let is_padding = block_x >= self.actual_blocks_h[*comp_idx]
                                    || block_y >= self.actual_blocks_v[*comp_idx];

                                let padding_state = if is_padding && !self.strict {
                                    Some(decoder.save_state())
                                } else {
                                    None
                                };

                                let count = match decoder.decode_block_into(
                                    &mut coeffs_buf,
                                    prev_coeff_count,
                                    *comp_idx,
                                    *dc_table as usize,
                                    *ac_table as usize,
                                ) {
                                    Ok(ScanRead::Value(c)) => c,
                                    Ok(end @ (ScanRead::EndOfScan | ScanRead::Truncated)) => {
                                        // A marker inside a padding block means the encoder omitted
                                        // it: rewind and let the next block read those bits. A cut
                                        // (`Truncated`) is a cut wherever it lands — rewinding would
                                        // hand the padding block's bits to the NEXT block (#92).
                                        if let Some(state) = padding_state
                                            && matches!(end, ScanRead::EndOfScan)
                                        {
                                            decoder.restore_state(state);
                                            coeffs_buf = [0i16; 64];
                                            had_padding_error = true;
                                            prev_coeff_count = 64;
                                            continue;
                                        }
                                        if truncation_mcu.is_none() {
                                            truncation_mcu = Some(mcu_idx as u32);
                                        }
                                        coeffs_buf = [0i16; 64];
                                        1
                                    }
                                    Err(e) => {
                                        if let Some(state) = padding_state {
                                            decoder.restore_state(state);
                                            coeffs_buf = [0i16; 64];
                                            had_padding_error = true;
                                            prev_coeff_count = 64;
                                            continue;
                                        }
                                        return Err(e);
                                    }
                                };
                                prev_coeff_count = count;

                                let block_px = mcu_col * h_samp * 8 + h * 8;
                                let block_py = v * 8;
                                let strip_off = block_py * strip_stride + block_px;

                                if fast_integer {
                                    super::idct_int::idct_int_ifast_zigzag(
                                        &coeffs_buf,
                                        count,
                                        &super::idct_int::ifast_multipliers(
                                            &self.quant_tables[*comp_idx],
                                        ),
                                        &mut strip[strip_off..],
                                        strip_stride,
                                    );
                                } else {
                                    if count <= 1 {
                                        dequant_buf[0] = coeffs_buf[0] as i32
                                            * self.quant_tables[*comp_idx][0] as i32;
                                    } else {
                                        dequantize_unzigzag_i32_into_partial(
                                            &coeffs_buf,
                                            &self.quant_tables[*comp_idx],
                                            &mut dequant_buf,
                                            count,
                                        );
                                    }
                                    idct_fn(
                                        &mut dequant_buf,
                                        &mut strip[strip_off..],
                                        strip_stride,
                                        count,
                                    );
                                }
                            }
                        }
                    }
                }

                // Flush last MCU row
                flush_planar_luma(
                    current_mcu_row,
                    y_strip,
                    y_strip_width,
                    chunks.y,
                    img_width,
                    img_height,
                    mcu_pixel_height,
                    seg_first_pixel_row,
                );
                if let (Some(cb_out), Some(cr_out)) = (&mut chunks.cb, &mut chunks.cr) {
                    flush_planar_chroma(
                        current_mcu_row,
                        cb_strip_buf,
                        cr_strip_buf,
                        c_strip_width,
                        c_strip_height,
                        cb_out,
                        cr_out,
                        chroma_out_width,
                        chroma_real_width,
                        img_height,
                        max_v,
                        seg_first_chroma_row,
                    );
                }

                Ok(SegmentWarnings {
                    had_ac_overflow: decoder.had_ac_overflow,
                    had_invalid_huffman: decoder.had_invalid_huffman,
                    truncation_mcu,
                    had_padding_error,
                })
            };
            let mut scratch = self.workers[i]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let result = decode(&mut scratch);
            result.and_then(|w: SegmentWarnings| w.refuse_under_strict(self.strict))
        };
        if has_chroma {
            wave_y[..wave_count * y_seg_samples]
                .par_chunks_mut(y_seg_samples)
                .zip(wave_cb[..wave_count * c_seg_samples].par_chunks_mut(c_seg_samples))
                .zip(wave_cr[..wave_count * c_seg_samples].par_chunks_mut(c_seg_samples))
                .enumerate()
                .try_for_each(|(i, ((y, cb), cr))| work(i, y, Some(cb), Some(cr)))?;
        } else {
            wave_y[..wave_count * y_seg_samples]
                .par_chunks_mut(y_seg_samples)
                .enumerate()
                .try_for_each(|(i, y)| work(i, y, None, None))?;
        }

        // Compute valid rows
        let first_luma_row = seg_range_start * luma_rows_per_seg;
        let last_luma_row = (seg_range_end * luma_rows_per_seg).min(self.height);
        let luma_rows = last_luma_row.saturating_sub(first_luma_row);

        let chroma_height_total = if has_chroma {
            (self.height + self.max_v_samp - 1) / self.max_v_samp
        } else {
            0
        };
        let first_chroma_row = seg_range_start * chroma_rows_per_seg;
        let last_chroma_row = (seg_range_end * chroma_rows_per_seg).min(chroma_height_total);
        let chroma_rows = last_chroma_row.saturating_sub(first_chroma_row);

        Ok((luma_rows, chroma_rows))
    }
}

/// Flush luma strip rows to the planar output buffer.
#[inline]
fn flush_planar_luma(
    current_mcu_row: usize,
    y_strip: &[i16],
    y_strip_width: usize,
    y_out: &mut [i16],
    img_width: usize,
    img_height: usize,
    mcu_pixel_height: usize,
    seg_first_pixel_row: usize,
) {
    let y_row_start = (current_mcu_row * mcu_pixel_height).saturating_sub(seg_first_pixel_row);
    let y_rows_this =
        mcu_pixel_height.min(img_height.saturating_sub(current_mcu_row * mcu_pixel_height));
    let cols_y = img_width.min(y_strip_width);

    for py in 0..y_rows_this {
        let src_off = py * y_strip_width;
        let dst_off = (y_row_start + py) * img_width;
        if dst_off + cols_y > y_out.len() {
            break;
        }
        y_out[dst_off..dst_off + cols_y].copy_from_slice(&y_strip[src_off..src_off + cols_y]);
    }
}

/// Flush chroma strip rows to the planar output buffers. Columns from
/// `chroma_real_width` on (the MCU padding of subsampled chroma) repeat the
/// last real column, as the sequential strip's `truncate_chroma_padding`
/// makes them, so native i16 reads agree for every column at any thread count.
#[allow(clippy::too_many_arguments)]
#[inline]
fn flush_planar_chroma(
    current_mcu_row: usize,
    cb_strip: &[i16],
    cr_strip: &[i16],
    c_strip_width: usize,
    c_strip_height: usize,
    cb_out: &mut [i16],
    cr_out: &mut [i16],
    chroma_out_width: usize,
    chroma_real_width: usize,
    img_height: usize,
    max_v_samp: usize,
    seg_first_chroma_row: usize,
) {
    let c_row_start = (current_mcu_row * c_strip_height).saturating_sub(seg_first_chroma_row);
    let chroma_height_total = (img_height + max_v_samp - 1) / max_v_samp;
    let c_rows_this =
        c_strip_height.min(chroma_height_total.saturating_sub(current_mcu_row * c_strip_height));
    let cols_c = chroma_out_width.min(c_strip_width);

    for py in 0..c_rows_this {
        let src_off = py * c_strip_width;
        let dst_off = (c_row_start + py) * chroma_out_width;
        if dst_off + cols_c > cb_out.len() {
            break;
        }
        cb_out[dst_off..dst_off + cols_c].copy_from_slice(&cb_strip[src_off..src_off + cols_c]);
        cr_out[dst_off..dst_off + cols_c].copy_from_slice(&cr_strip[src_off..src_off + cols_c]);
        let real = chroma_real_width.min(cols_c);
        if real > 0 && real < cols_c {
            let (cb_last, cr_last) = (cb_out[dst_off + real - 1], cr_out[dst_off + real - 1]);
            cb_out[dst_off + real..dst_off + cols_c].fill(cb_last);
            cr_out[dst_off + real..dst_off + cols_c].fill(cr_last);
        }
    }
}

/// Copy only the tables used by this scan. Both variable-size fields
/// must be fallible, including the boxed fast AC lookup.
fn copy_wave_table(table: &HuffmanDecodeTable) -> Result<HuffmanDecodeTable> {
    let fast_ac = if let Some(lookup) = &table.fast_ac {
        let copy = try_clone_slice(&lookup[..], "wave AC lookup")?;
        Some(
            copy.into_boxed_slice()
                .try_into()
                .expect("fixed-size lookup copy"),
        )
    } else {
        None
    };
    Ok(HuffmanDecodeTable {
        fast_ac,
        values: try_clone_slice(&table.values, "wave symbols")?,
        ..*table
    })
}
