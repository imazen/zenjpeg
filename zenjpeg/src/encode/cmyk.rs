//! Native 4-component CMYK and YCCK JPEG encoding (issue #365).
//!
//! Encodes Adobe-inverted 4-channel CMYK input (`0` = 100% ink, `255` = 0% ink,
//! matching [`PixelFormat::Cmyk`](crate::types::PixelFormat::Cmyk) and
//! `zenpixels::SampleLayout::CMYK8_INVERTED`) into standard 4-component JPEG
//! frames:
//!
//! - **CMYK (`ColorMode::Cmyk`)**: Adobe `APP14` transform `0`, 4:4:4 sampling
//!   on all 4 components (IDs `1, 2, 3, 4`), single shared Annex-K quantization
//!   table (table 0), and no JFIF `APP0`.
//! - **YCCK (`ColorMode::Ycck`)**: Adobe `APP14` transform `2`, no JFIF `APP0`,
//!   converting inverted `(C, M, Y)` to direct `(R' = 255 - C, G' = 255 - M,
//!   B' = 255 - Y)` and applying full-range BT.601 RGB→YCbCr while passing `K`
//!   verbatim. `Y` (comp 1) and `K` (comp 4) share the full `(h_samp, v_samp)`
//!   sampling factors and luma quantization/Huffman tables (slot 0); `Cb`
//!   (comp 2) and `Cr` (comp 3) use `1×1` sampling and chroma quantization/
//!   Huffman tables (matching `libjpeg-turbo`'s `JCS_YCCK`).
//!
//! Both sequential (`SOF0` / `SOF1`, fixed/custom/optimized Huffman, optional
//! `DRI`/`RST` restart markers) and progressive (`SOF2`, per-component DC +
//! multi-band AC scans with optimized Huffman tables) modes are supported in
//! pure safe Rust with bounded strip memory and cooperative `Stop` checks.

use alloc::vec::Vec;

use enough::Stop;

use crate::encode::dct::simd::forward_dct_8x8_wide;
use crate::encode::encoder_config::EncoderConfig;
use crate::encode::encoder_types::{ColorMode, HuffmanStrategy, Quality};
use crate::encode::strip::extract_block_from_strip_wide;
use crate::entropy::{EntropyEncoder, category};
use crate::error::{Error, Result};
use crate::foundation::alloc::{
    EncodeStats, try_alloc_zeroed_f32_tracked, try_with_capacity_tracked,
};
use crate::foundation::consts::{
    DCT_BLOCK_SIZE, JPEG_NATURAL_ORDER, MARKER_APP14, MARKER_DHT, MARKER_DQT, MARKER_DRI,
    MARKER_EOI, MARKER_SOF0, MARKER_SOF1, MARKER_SOF2, MARKER_SOI, MARKER_SOS,
};
use crate::foundation::simd_types::{QuantTableSimd, ZeroBiasSimd};
use crate::huffman::HuffmanEncodeTable;
use crate::huffman::optimize::{FrequencyCounter, HuffmanTableSet, OptimizedTable};
use crate::quant::{QuantTable, ZeroBiasParams};
use crate::types::Subsampling;

/// Pure safe-Rust strip-based 4-component CMYK / YCCK JPEG encoder.
pub(crate) struct FourComponentEncoder {
    width: usize,
    height: usize,
    is_ycck: bool,
    subsampling: Subsampling,
    h_samp: usize,
    v_samp: usize,
    mcu_cols: usize,
    mcu_rows: usize,
    y_blocks_w: usize,
    c_blocks_w: usize,
    padded_w: usize,
    strip_h: usize,

    progressive: bool,
    separate_chroma_tables: bool,
    quality: Quality,
    huffman: HuffmanStrategy,
    restart_interval: u16,

    // Quantization tables + SIMD precomputed inverses
    q0: QuantTable,
    q1: QuantTable,
    q2: QuantTable,
    q0_simd: QuantTableSimd,
    q1_simd: QuantTableSimd,
    q2_simd: QuantTableSimd,
    zb0_simd: ZeroBiasSimd,
    zb1_simd: ZeroBiasSimd,
    zb2_simd: ZeroBiasSimd,

    // Row staging buffer (up to 1 MCU row = strip_h rows of 4 bytes/pixel)
    row_buffer: Vec<u8>,
    rows_buffered: usize,
    rows_pushed: usize,

    // Reusable single-MCU-strip f32 planes (padded_w × strip_h)
    c0_strip: Vec<f32>,
    c1_strip: Vec<f32>,
    c2_strip: Vec<f32>,
    c3_strip: Vec<f32>,
    // Downsampled chroma strips for subsampled YCCK (c_blocks_w * 8 × 8)
    cb_down: Vec<f32>,
    cr_down: Vec<f32>,

    // Quantized DCT blocks in zigzag order (raster block order per component)
    c0_blocks: Vec<[i16; DCT_BLOCK_SIZE]>,
    c1_blocks: Vec<[i16; DCT_BLOCK_SIZE]>,
    c2_blocks: Vec<[i16; DCT_BLOCK_SIZE]>,
    c3_blocks: Vec<[i16; DCT_BLOCK_SIZE]>,

    stats: EncodeStats,
}

impl FourComponentEncoder {
    /// Construct a new 4-component CMYK or YCCK encoder from `config`.
    pub(crate) fn new(config: &EncoderConfig, width: u32, height: u32) -> Result<Self> {
        if width == 0 || height == 0 || width > u16::MAX as u32 || height > u16::MAX as u32 {
            return Err(Error::invalid_dimensions(
                width,
                height,
                "JPEG dimensions must be in 1..=65535",
            ));
        }

        let (is_ycck, subsampling) = match config.color_mode {
            ColorMode::Cmyk => (false, Subsampling::S444),
            ColorMode::Ycck { subsampling } => (true, subsampling.into()),
            _ => {
                return Err(Error::invalid_color_format(
                    "FourComponentEncoder requires ColorMode::Cmyk or ColorMode::Ycck",
                ));
            }
        };

        let h_samp = subsampling.h_samp_factor_luma() as usize;
        let v_samp = subsampling.v_samp_factor_luma() as usize;
        let mcu_w = h_samp * 8;
        let mcu_h = v_samp * 8;

        let w = width as usize;
        let h = height as usize;
        let mcu_cols = w.div_ceil(mcu_w);
        let mcu_rows = h.div_ceil(mcu_h);
        let y_blocks_w = mcu_cols * h_samp;
        let y_blocks_h = mcu_rows * v_samp;
        let c_blocks_w = mcu_cols;
        let c_blocks_h = mcu_rows;
        let padded_w = y_blocks_w * 8;
        let strip_h = mcu_h;

        let is_420 = subsampling == Subsampling::S420;
        let resolved = super::plan::resolve_quant_tables(super::plan::TableResolveInputs {
            quality: config.quality,
            table_config: &config.quant_table_config,
            use_xyb: false,
            use_qybr: false,
            is_qybr_quarter: false,
            use_rgb: !is_ycck,
            is_420,
            allow_16bit: config.allow_16bit_quant_tables,
        });
        let (q0, q1, q2) = resolved.quant;
        let (zb0, zb1, zb2) = if is_ycck {
            resolved.zero_bias
        } else {
            let z = ZeroBiasParams::for_rgb();
            (z.clone(), z.clone(), z)
        };

        let progressive = config.scan_mode.is_progressive();
        let restart_interval = if progressive && !config.force_restart_markers {
            0
        } else if let Some(rows) = config.exact_restart_mcu_rows {
            let cols = mcu_cols as u64;
            u16::try_from(cols * u64::from(rows)).map_err(|_| {
                Error::invalid_config("exact restart interval exceeds JPEG DRI".into())
            })?
        } else {
            super::config::resolve_restart_rows(config.restart_mcu_rows, width, height, subsampling)
        };

        let mut stats = EncodeStats::new();
        // Dimensions are validated to 1..=65535 above, so padded_w <= 65552,
        // strip_h <= 16, and block counts <= 67_141_632 cannot overflow usize.
        let strip_elems = padded_w * strip_h;
        let c0_strip = try_alloc_zeroed_f32_tracked(strip_elems, "cmyk c0 strip", &mut stats)?;
        let c1_strip = try_alloc_zeroed_f32_tracked(strip_elems, "cmyk c1 strip", &mut stats)?;
        let c2_strip = try_alloc_zeroed_f32_tracked(strip_elems, "cmyk c2 strip", &mut stats)?;
        let c3_strip = try_alloc_zeroed_f32_tracked(strip_elems, "cmyk c3 strip", &mut stats)?;

        let (cb_down, cr_down) = if is_ycck && (h_samp > 1 || v_samp > 1) {
            let c_elems = c_blocks_w * 8 * 8;
            (
                try_alloc_zeroed_f32_tracked(c_elems, "ycck cb down strip", &mut stats)?,
                try_alloc_zeroed_f32_tracked(c_elems, "ycck cr down strip", &mut stats)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        let row_buf_bytes = w * 4 * strip_h;
        let row_buffer = try_with_capacity_tracked(row_buf_bytes, "cmyk row buffer", &mut stats)?;

        let y_total_blocks = y_blocks_w * y_blocks_h;
        let c_total_blocks = c_blocks_w * c_blocks_h;

        let c0_blocks = try_with_capacity_tracked(y_total_blocks, "cmyk c0 blocks", &mut stats)?;
        let c1_blocks = try_with_capacity_tracked(c_total_blocks, "cmyk c1 blocks", &mut stats)?;
        let c2_blocks = try_with_capacity_tracked(c_total_blocks, "cmyk c2 blocks", &mut stats)?;
        let c3_blocks = try_with_capacity_tracked(y_total_blocks, "cmyk c3 blocks", &mut stats)?;

        let q0_simd = QuantTableSimd::from_values(&q0.values);
        let q1_simd = QuantTableSimd::from_values(&q1.values);
        let q2_simd = QuantTableSimd::from_values(&q2.values);
        let zb0_simd = ZeroBiasSimd::from_params(&zb0);
        let zb1_simd = ZeroBiasSimd::from_params(&zb1);
        let zb2_simd = ZeroBiasSimd::from_params(&zb2);

        Ok(Self {
            width: w,
            height: h,
            is_ycck,
            subsampling,
            h_samp,
            v_samp,
            mcu_cols,
            mcu_rows,
            y_blocks_w,
            c_blocks_w,
            padded_w,
            strip_h,
            progressive,
            separate_chroma_tables: config.is_separate_chroma_tables(),
            quality: config.quality,
            huffman: config.huffman.clone(),
            restart_interval,
            q0,
            q1,
            q2,
            q0_simd,
            q1_simd,
            q2_simd,
            zb0_simd,
            zb1_simd,
            zb2_simd,
            row_buffer,
            rows_buffered: 0,
            rows_pushed: 0,
            c0_strip,
            c1_strip,
            c2_strip,
            c3_strip,
            cb_down,
            cr_down,
            c0_blocks,
            c1_blocks,
            c2_blocks,
            c3_blocks,
            stats,
        })
    }

    pub(crate) fn rows_pushed(&self) -> usize {
        self.rows_pushed
    }

    pub(crate) fn encode_stats(&self) -> &EncodeStats {
        &self.stats
    }

    /// Estimate typical working memory in bytes for a 4-component CMYK/YCCK encode.
    pub(crate) fn estimate_memory(
        width: u32,
        height: u32,
        is_ycck: bool,
        subsampling: Subsampling,
    ) -> usize {
        let h_samp = subsampling.h_samp_factor_luma() as usize;
        let v_samp = subsampling.v_samp_factor_luma() as usize;
        let w = width as usize;
        let h = height as usize;
        let mcu_cols = w.div_ceil(h_samp * 8);
        let mcu_rows = h.div_ceil(v_samp * 8);
        let y_blocks = mcu_cols
            .saturating_mul(h_samp)
            .saturating_mul(mcu_rows.saturating_mul(v_samp));
        let c_blocks = mcu_cols.saturating_mul(mcu_rows);
        let total_blocks = y_blocks
            .saturating_mul(2)
            .saturating_add(c_blocks.saturating_mul(2));
        let block_bytes = total_blocks.saturating_mul(DCT_BLOCK_SIZE * core::mem::size_of::<i16>());

        let padded_w = mcu_cols.saturating_mul(h_samp * 8);
        let strip_h = v_samp * 8;
        let strip_bytes = padded_w
            .saturating_mul(strip_h)
            .saturating_mul(4 * core::mem::size_of::<f32>());
        let chroma_down = if is_ycck && (h_samp > 1 || v_samp > 1) {
            mcu_cols.saturating_mul(8 * 8 * 2 * core::mem::size_of::<f32>())
        } else {
            0
        };
        let row_stage = w.saturating_mul(4).saturating_mul(strip_h);
        let out_est = w.saturating_mul(h).saturating_div(2).saturating_add(4096);

        block_bytes
            .saturating_add(strip_bytes)
            .saturating_add(chroma_down)
            .saturating_add(row_stage)
            .saturating_add(out_est)
    }

    /// Guaranteed upper-bound working memory in bytes for a 4-component CMYK/YCCK encode.
    pub(crate) fn estimate_memory_ceiling(
        width: u32,
        height: u32,
        is_ycck: bool,
        subsampling: Subsampling,
    ) -> usize {
        let base = Self::estimate_memory(width, height, is_ycck, subsampling);
        let worst_out = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(2);
        base.saturating_add(worst_out).saturating_add(64 * 1024)
    }

    /// Push `num_rows` tightly packed 4-byte-per-pixel Adobe-inverted CMYK rows.
    pub(crate) fn push_rows(
        &mut self,
        data: &[u8],
        num_rows: usize,
        stop: &dyn Stop,
    ) -> Result<()> {
        let row_bytes = self.width * 4;
        for row_idx in 0..num_rows {
            stop.check()?;
            let start = row_idx * row_bytes;
            self.row_buffer
                .extend_from_slice(&data[start..start + row_bytes]);
            self.rows_buffered += 1;
            self.rows_pushed += 1;
            if self.rows_buffered == self.strip_h {
                self.process_strip(self.strip_h);
                self.row_buffer.clear();
                self.rows_buffered = 0;
            }
        }
        Ok(())
    }

    fn process_strip(&mut self, valid_rows: usize) {
        let w = self.width;
        let pw = self.padded_w;
        let sh = self.strip_h;

        if self.is_ycck {
            for row in 0..valid_rows {
                let src = &self.row_buffer[row * w * 4..(row + 1) * w * 4];
                let dst = row * pw;
                for x in 0..w {
                    let p = x * 4;
                    // Input is Adobe-inverted CMYK (0 = full ink, 255 = no ink).
                    // Invert C, M, Y to direct ink/RGB-like values for YCbCr,
                    // matching libjpeg's `cmyk_ycck_convert` and zenjpeg's
                    // `ycck_planes_to_cmyk_u8`. K passes through unchanged.
                    let r = 255.0 - f32::from(src[p]);
                    let g = 255.0 - f32::from(src[p + 1]);
                    let b = 255.0 - f32::from(src[p + 2]);
                    let k = f32::from(src[p + 3]);

                    let y = 0.299 * r + 0.587 * g + 0.114 * b;
                    let cb = -0.168_735_89 * r - 0.331_264_1 * g + 0.5 * b + 128.0;
                    let cr = 0.5 * r - 0.418_687_6 * g - 0.081_312_41 * b + 128.0;

                    self.c0_strip[dst + x] = y;
                    self.c1_strip[dst + x] = cb;
                    self.c2_strip[dst + x] = cr;
                    self.c3_strip[dst + x] = k;
                }
                pad_row_right(&mut self.c0_strip, row, w, pw);
                pad_row_right(&mut self.c1_strip, row, w, pw);
                pad_row_right(&mut self.c2_strip, row, w, pw);
                pad_row_right(&mut self.c3_strip, row, w, pw);
            }
        } else {
            for row in 0..valid_rows {
                let src = &self.row_buffer[row * w * 4..(row + 1) * w * 4];
                let dst = row * pw;
                for x in 0..w {
                    let p = x * 4;
                    self.c0_strip[dst + x] = f32::from(src[p]);
                    self.c1_strip[dst + x] = f32::from(src[p + 1]);
                    self.c2_strip[dst + x] = f32::from(src[p + 2]);
                    self.c3_strip[dst + x] = f32::from(src[p + 3]);
                }
                pad_row_right(&mut self.c0_strip, row, w, pw);
                pad_row_right(&mut self.c1_strip, row, w, pw);
                pad_row_right(&mut self.c2_strip, row, w, pw);
                pad_row_right(&mut self.c3_strip, row, w, pw);
            }
        }

        // Replicate bottom edge vertically for partial trailing MCU strip.
        // Callers only invoke `process_strip` with `valid_rows >= 1`.
        if valid_rows < sh {
            replicate_rows_down(&mut self.c0_strip, valid_rows - 1, valid_rows..sh, pw);
            replicate_rows_down(&mut self.c1_strip, valid_rows - 1, valid_rows..sh, pw);
            replicate_rows_down(&mut self.c2_strip, valid_rows - 1, valid_rows..sh, pw);
            replicate_rows_down(&mut self.c3_strip, valid_rows - 1, valid_rows..sh, pw);
        }

        // DCT + quantize full-res components 0 (C or Y) and 3 (K).
        for local_by in 0..self.v_samp {
            for bx in 0..self.y_blocks_w {
                let b0 = extract_block_from_strip_wide(&self.c0_strip, bx, local_by, pw);
                let d0 = forward_dct_8x8_wide(&b0);
                self.c0_blocks
                    .push(
                        self.q0_simd
                            .quantize_with_zero_bias_zigzag(&d0, &self.zb0_simd, 0.0),
                    );

                let b3 = extract_block_from_strip_wide(&self.c3_strip, bx, local_by, pw);
                let d3 = forward_dct_8x8_wide(&b3);
                self.c3_blocks
                    .push(
                        self.q0_simd
                            .quantize_with_zero_bias_zigzag(&d3, &self.zb0_simd, 0.0),
                    );
            }
        }

        // DCT + quantize components 1 (M or Cb) and 2 (Y or Cr).
        if self.is_ycck && (self.h_samp > 1 || self.v_samp > 1) {
            let cw = self.c_blocks_w * 8;
            downsample_plane(
                &self.c1_strip,
                &mut self.cb_down,
                pw,
                cw,
                self.h_samp,
                self.v_samp,
            );
            downsample_plane(
                &self.c2_strip,
                &mut self.cr_down,
                pw,
                cw,
                self.h_samp,
                self.v_samp,
            );
            for bx in 0..self.c_blocks_w {
                let b1 = extract_block_from_strip_wide(&self.cb_down, bx, 0, cw);
                let d1 = forward_dct_8x8_wide(&b1);
                self.c1_blocks
                    .push(
                        self.q1_simd
                            .quantize_with_zero_bias_zigzag(&d1, &self.zb1_simd, 0.0),
                    );

                let b2 = extract_block_from_strip_wide(&self.cr_down, bx, 0, cw);
                let d2 = forward_dct_8x8_wide(&b2);
                self.c2_blocks
                    .push(
                        self.q2_simd
                            .quantize_with_zero_bias_zigzag(&d2, &self.zb2_simd, 0.0),
                    );
            }
        } else {
            for bx in 0..self.c_blocks_w {
                let b1 = extract_block_from_strip_wide(&self.c1_strip, bx, 0, pw);
                let d1 = forward_dct_8x8_wide(&b1);
                self.c1_blocks
                    .push(
                        self.q1_simd
                            .quantize_with_zero_bias_zigzag(&d1, &self.zb1_simd, 0.0),
                    );

                let b2 = extract_block_from_strip_wide(&self.c2_strip, bx, 0, pw);
                let d2 = forward_dct_8x8_wide(&b2);
                self.c2_blocks
                    .push(
                        self.q2_simd
                            .quantize_with_zero_bias_zigzag(&d2, &self.zb2_simd, 0.0),
                    );
            }
        }
    }

    /// Finish encoding and write the complete 4-component JPEG into `output`.
    pub(crate) fn finish_into(mut self, output: &mut Vec<u8>, stop: &dyn Stop) -> Result<()> {
        if self.rows_pushed != self.height {
            return Err(Error::incomplete_image(
                self.height as u32,
                self.rows_pushed as u32,
            ));
        }
        if self.rows_buffered > 0 {
            let valid = self.rows_buffered;
            self.process_strip(valid);
            self.row_buffer.clear();
            self.rows_buffered = 0;
        }
        stop.check()?;

        // Lossless 16-bit -> 8-bit DQT downgrade when no nonzero coefficient
        // lands on a clamped position.
        let (q0, q1, q2) = self.downgrade_quant_tables();
        let is_extended = if self.is_ycck {
            q0.precision > 0
                || q1.precision > 0
                || (self.separate_chroma_tables && q2.precision > 0)
        } else {
            q0.precision > 0
        };

        output.clear();
        // 1. SOI (no JFIF APP0 for 4-component CMYK/YCCK)
        output.extend_from_slice(&[0xFF, MARKER_SOI]);

        // 2. Adobe APP14 marker (transform 0 = CMYK, transform 2 = YCCK)
        write_app14_adobe(output, if self.is_ycck { 2 } else { 0 });

        // 3. DQT
        if !self.is_ycck {
            write_dqt(output, &[(0u8, &q0)]);
        } else if self.separate_chroma_tables {
            write_dqt(output, &[(0u8, &q0), (1u8, &q1), (2u8, &q2)]);
        } else {
            write_dqt(output, &[(0u8, &q0), (1u8, &q1)]);
        }

        // 4. SOF0 / SOF1 / SOF2 (4 components, IDs 1, 2, 3, 4)
        self.write_sof(output, is_extended);

        // 5. Scans (progressive or sequential)
        if self.progressive {
            self.encode_progressive(output, stop)?;
        } else {
            self.encode_sequential(output, stop)?;
        }

        // 6. EOI
        output.extend_from_slice(&[0xFF, MARKER_EOI]);
        Ok(())
    }

    fn downgrade_quant_tables(&self) -> (QuantTable, QuantTable, QuantTable) {
        let mut q0 = self.q0.clone();
        let mut q1 = self.q1.clone();
        let mut q2 = self.q2.clone();
        if !self.is_ycck {
            downgrade_if_dominated(
                &mut q0,
                &[
                    &self.c0_blocks,
                    &self.c1_blocks,
                    &self.c2_blocks,
                    &self.c3_blocks,
                ],
            );
        } else {
            downgrade_if_dominated(&mut q0, &[&self.c0_blocks, &self.c3_blocks]);
            if self.separate_chroma_tables {
                downgrade_if_dominated(&mut q1, &[&self.c1_blocks]);
                downgrade_if_dominated(&mut q2, &[&self.c2_blocks]);
            } else {
                downgrade_if_dominated(&mut q1, &[&self.c1_blocks, &self.c2_blocks]);
            }
        }
        (q0, q1, q2)
    }

    fn write_sof(&self, output: &mut Vec<u8>, is_extended: bool) {
        let marker = if self.progressive {
            MARKER_SOF2
        } else if is_extended {
            MARKER_SOF1
        } else {
            MARKER_SOF0
        };
        output.push(0xFF);
        output.push(marker);

        let length = 8u16 + 4 * 3; // 20 bytes
        output.push((length >> 8) as u8);
        output.push(length as u8);

        output.push(8); // 8-bit sample precision
        output.push(((self.height as u16) >> 8) as u8);
        output.push(self.height as u8);
        output.push(((self.width as u16) >> 8) as u8);
        output.push(self.width as u8);
        output.push(4); // 4 components

        let yk_samp = ((self.h_samp as u8) << 4) | (self.v_samp as u8);
        let q_c1 = if self.is_ycck { 1 } else { 0 };
        let q_c2 = if self.is_ycck {
            if self.separate_chroma_tables { 2 } else { 1 }
        } else {
            0
        };

        // Component 1: C (CMYK) or Y (YCCK)
        output.extend_from_slice(&[1, yk_samp, 0]);
        // Component 2: M (CMYK) or Cb (YCCK)
        output.extend_from_slice(&[2, 0x11, q_c1]);
        // Component 3: Y (CMYK) or Cr (YCCK)
        output.extend_from_slice(&[3, 0x11, q_c2]);
        // Component 4: K
        output.extend_from_slice(&[4, yk_samp, 0]);
    }

    fn encode_sequential(&self, output: &mut Vec<u8>, stop: &dyn Stop) -> Result<()> {
        if self.restart_interval > 0 {
            output.extend_from_slice(&[
                0xFF,
                MARKER_DRI,
                0x00,
                0x04,
                (self.restart_interval >> 8) as u8,
                self.restart_interval as u8,
            ]);
        }

        let shared_tables = !self.is_ycck;
        let (dc0, ac0, dc1, ac1): (
            OptimizedTable,
            OptimizedTable,
            Option<OptimizedTable>,
            Option<OptimizedTable>,
        ) = match &self.huffman {
            HuffmanStrategy::Optimize => {
                let mut dc0_c = FrequencyCounter::new();
                let mut ac0_c = FrequencyCounter::new();
                let mut dc1_c = FrequencyCounter::new();
                let mut ac1_c = FrequencyCounter::new();
                let mut prev_dc = [0i16; 4];
                let mut mcu_idx = 0usize;
                let ri = self.restart_interval as usize;

                for mcu_y in 0..self.mcu_rows {
                    stop.check()?;
                    for mcu_x in 0..self.mcu_cols {
                        if ri > 0 && mcu_idx > 0 && mcu_idx % ri == 0 {
                            prev_dc = [0; 4];
                        }
                        // Comp 0 (C / Y): v_samp * h_samp blocks
                        for dy in 0..self.v_samp {
                            for dx in 0..self.h_samp {
                                let idx = (mcu_y * self.v_samp + dy) * self.y_blocks_w
                                    + mcu_x * self.h_samp
                                    + dx;
                                count_block_symbols(
                                    &self.c0_blocks[idx],
                                    &mut prev_dc[0],
                                    &mut dc0_c,
                                    &mut ac0_c,
                                );
                            }
                        }
                        // Comp 1 (M / Cb): 1 block
                        let c_idx = mcu_y * self.c_blocks_w + mcu_x;
                        if shared_tables {
                            count_block_symbols(
                                &self.c1_blocks[c_idx],
                                &mut prev_dc[1],
                                &mut dc0_c,
                                &mut ac0_c,
                            );
                            count_block_symbols(
                                &self.c2_blocks[c_idx],
                                &mut prev_dc[2],
                                &mut dc0_c,
                                &mut ac0_c,
                            );
                        } else {
                            count_block_symbols(
                                &self.c1_blocks[c_idx],
                                &mut prev_dc[1],
                                &mut dc1_c,
                                &mut ac1_c,
                            );
                            count_block_symbols(
                                &self.c2_blocks[c_idx],
                                &mut prev_dc[2],
                                &mut dc1_c,
                                &mut ac1_c,
                            );
                        }
                        // Comp 3 (K): v_samp * h_samp blocks
                        for dy in 0..self.v_samp {
                            for dx in 0..self.h_samp {
                                let idx = (mcu_y * self.v_samp + dy) * self.y_blocks_w
                                    + mcu_x * self.h_samp
                                    + dx;
                                count_block_symbols(
                                    &self.c3_blocks[idx],
                                    &mut prev_dc[3],
                                    &mut dc0_c,
                                    &mut ac0_c,
                                );
                            }
                        }
                        mcu_idx += 1;
                    }
                }
                let dc0_t = dc0_c.generate_table_with_dht()?;
                let ac0_t = ac0_c.generate_table_with_dht()?;
                if shared_tables {
                    (dc0_t, ac0_t, None, None)
                } else {
                    (
                        dc0_t,
                        ac0_t,
                        Some(dc1_c.generate_table_with_dht()?),
                        Some(ac1_c.generate_table_with_dht()?),
                    )
                }
            }
            HuffmanStrategy::Fixed => {
                let std_set = crate::huffman::builtin_tables::select_tables(
                    &self.quality,
                    false,
                    self.subsampling,
                );
                if shared_tables {
                    (std_set.dc_luma, std_set.ac_luma, None, None)
                } else {
                    (
                        std_set.dc_luma,
                        std_set.ac_luma,
                        Some(std_set.dc_chroma),
                        Some(std_set.ac_chroma),
                    )
                }
            }
            HuffmanStrategy::FixedAnnexK => {
                let std_set = HuffmanTableSet::annex_k()?;
                if shared_tables {
                    (std_set.dc_luma, std_set.ac_luma, None, None)
                } else {
                    (
                        std_set.dc_luma,
                        std_set.ac_luma,
                        Some(std_set.dc_chroma),
                        Some(std_set.ac_chroma),
                    )
                }
            }
            HuffmanStrategy::Custom(custom) => {
                self.verify_custom_coverage(custom, shared_tables)?;
                if shared_tables {
                    (custom.dc_luma.clone(), custom.ac_luma.clone(), None, None)
                } else {
                    (
                        custom.dc_luma.clone(),
                        custom.ac_luma.clone(),
                        Some(custom.dc_chroma.clone()),
                        Some(custom.ac_chroma.clone()),
                    )
                }
            }
        };

        // Write DHT
        if shared_tables {
            write_dht_tables(output, &[(0x00, &dc0), (0x10, &ac0)]);
        } else {
            let dc1_ref = dc1.as_ref().expect("ycck dc1");
            let ac1_ref = ac1.as_ref().expect("ycck ac1");
            write_dht_tables(
                output,
                &[(0x00, &dc0), (0x01, dc1_ref), (0x10, &ac0), (0x11, ac1_ref)],
            );
        }

        // Write SOS (4 components: IDs 1, 2, 3, 4)
        let c_sel = if shared_tables { 0x00u8 } else { 0x11u8 };
        output.extend_from_slice(&[
            0xFF, MARKER_SOS, 0x00, 14, // length = 6 + 4*2 = 14
            4,  // 4 components
            1, 0x00, 2, c_sel, 3, c_sel, 4, 0x00, 0x00, // Ss
            0x3F, // Se
            0x00, // Ah/Al
        ]);

        // Entropy encode MCUs
        let mut enc = EntropyEncoder::with_capacity(self.width * self.height / 2 + 1024);
        enc.set_dc_table(0, &dc0.table);
        enc.set_ac_table(0, &ac0.table);
        if let (Some(dc1_t), Some(ac1_t)) = (&dc1, &ac1) {
            enc.set_dc_table(1, &dc1_t.table);
            enc.set_ac_table(1, &ac1_t.table);
        }
        if self.restart_interval > 0 {
            enc.set_restart_interval(self.restart_interval);
        }

        let chroma_tbl = if shared_tables { 0 } else { 1 };
        let total_mcus = self.mcu_cols * self.mcu_rows;
        let mut mcu_idx = 0usize;

        for mcu_y in 0..self.mcu_rows {
            stop.check()?;
            for mcu_x in 0..self.mcu_cols {
                for dy in 0..self.v_samp {
                    for dx in 0..self.h_samp {
                        let idx =
                            (mcu_y * self.v_samp + dy) * self.y_blocks_w + mcu_x * self.h_samp + dx;
                        enc.encode_block_simd(&self.c0_blocks[idx], 0, 0, 0);
                    }
                }
                let c_idx = mcu_y * self.c_blocks_w + mcu_x;
                enc.encode_block_simd(&self.c1_blocks[c_idx], 1, chroma_tbl, chroma_tbl);
                enc.encode_block_simd(&self.c2_blocks[c_idx], 2, chroma_tbl, chroma_tbl);
                for dy in 0..self.v_samp {
                    for dx in 0..self.h_samp {
                        let idx =
                            (mcu_y * self.v_samp + dy) * self.y_blocks_w + mcu_x * self.h_samp + dx;
                        enc.encode_block_simd(&self.c3_blocks[idx], 3, 0, 0);
                    }
                }
                mcu_idx += 1;
                if mcu_idx < total_mcus {
                    enc.check_restart();
                }
            }
        }

        let scan_bytes = enc.finish();
        output.extend_from_slice(&scan_bytes);
        Ok(())
    }

    fn verify_custom_coverage(&self, custom: &HuffmanTableSet, shared_tables: bool) -> Result<()> {
        let mut dc0_c = FrequencyCounter::new();
        let mut ac0_c = FrequencyCounter::new();
        let mut dc1_c = FrequencyCounter::new();
        let mut ac1_c = FrequencyCounter::new();
        let mut prev_dc = [0i16; 4];
        let mut mcu_idx = 0usize;
        let ri = self.restart_interval as usize;

        for mcu_y in 0..self.mcu_rows {
            for mcu_x in 0..self.mcu_cols {
                if ri > 0 && mcu_idx > 0 && mcu_idx % ri == 0 {
                    prev_dc = [0; 4];
                }
                for dy in 0..self.v_samp {
                    for dx in 0..self.h_samp {
                        let idx =
                            (mcu_y * self.v_samp + dy) * self.y_blocks_w + mcu_x * self.h_samp + dx;
                        count_block_symbols(
                            &self.c0_blocks[idx],
                            &mut prev_dc[0],
                            &mut dc0_c,
                            &mut ac0_c,
                        );
                    }
                }
                let c_idx = mcu_y * self.c_blocks_w + mcu_x;
                if shared_tables {
                    count_block_symbols(
                        &self.c1_blocks[c_idx],
                        &mut prev_dc[1],
                        &mut dc0_c,
                        &mut ac0_c,
                    );
                    count_block_symbols(
                        &self.c2_blocks[c_idx],
                        &mut prev_dc[2],
                        &mut dc0_c,
                        &mut ac0_c,
                    );
                } else {
                    count_block_symbols(
                        &self.c1_blocks[c_idx],
                        &mut prev_dc[1],
                        &mut dc1_c,
                        &mut ac1_c,
                    );
                    count_block_symbols(
                        &self.c2_blocks[c_idx],
                        &mut prev_dc[2],
                        &mut dc1_c,
                        &mut ac1_c,
                    );
                }
                for dy in 0..self.v_samp {
                    for dx in 0..self.h_samp {
                        let idx =
                            (mcu_y * self.v_samp + dy) * self.y_blocks_w + mcu_x * self.h_samp + dx;
                        count_block_symbols(
                            &self.c3_blocks[idx],
                            &mut prev_dc[3],
                            &mut dc0_c,
                            &mut ac0_c,
                        );
                    }
                }
                mcu_idx += 1;
            }
        }
        check_table_covers(&dc0_c, &custom.dc_luma.table, "DC luma")?;
        check_table_covers(&ac0_c, &custom.ac_luma.table, "AC luma")?;
        if !shared_tables {
            check_table_covers(&dc1_c, &custom.dc_chroma.table, "DC chroma")?;
            check_table_covers(&ac1_c, &custom.ac_chroma.table, "AC chroma")?;
        }
        Ok(())
    }

    fn encode_progressive(&self, output: &mut Vec<u8>, stop: &dyn Stop) -> Result<()> {
        // ITU-T T.81 A.2.3: non-interleaved scans contain exactly
        // ceil(ceil(X * H_i / H_max) / 8) × ceil(ceil(Y * V_i / V_max) / 8)
        // blocks — NOT the MCU-padded grid size. For Y and K (H_i=H_max,
        // V_i=V_max), that is ceil(width/8) × ceil(height/8) extracted from
        // the MCU-padded block array of stride `y_blocks_w`.
        let y_scan_w = self.width.div_ceil(8);
        let y_scan_h = self.height.div_ceil(8);
        let c_scan_w = self.c_blocks_w;
        let c_scan_h = self.mcu_rows;

        let extract_scan_blocks = |src: &[[i16; DCT_BLOCK_SIZE]],
                                   stride: usize,
                                   sw: usize,
                                   sh: usize|
         -> Result<Vec<[i16; DCT_BLOCK_SIZE]>> {
            let mut scratch_stats = EncodeStats::new();
            let mut out =
                try_with_capacity_tracked(sw * sh, "progressive scan blocks", &mut scratch_stats)?;
            for by in 0..sh {
                let row_start = by * stride;
                out.extend_from_slice(&src[row_start..row_start + sw]);
            }
            Ok(out)
        };

        let c0_scan = if y_scan_w == self.y_blocks_w && y_scan_h == self.mcu_rows * self.v_samp {
            None
        } else {
            Some(extract_scan_blocks(
                &self.c0_blocks,
                self.y_blocks_w,
                y_scan_w,
                y_scan_h,
            )?)
        };
        let c3_scan = if y_scan_w == self.y_blocks_w && y_scan_h == self.mcu_rows * self.v_samp {
            None
        } else {
            Some(extract_scan_blocks(
                &self.c3_blocks,
                self.y_blocks_w,
                y_scan_w,
                y_scan_h,
            )?)
        };
        debug_assert_eq!(self.c1_blocks.len(), c_scan_w * c_scan_h);
        debug_assert_eq!(self.c2_blocks.len(), c_scan_w * c_scan_h);

        let planes: [&[[i16; DCT_BLOCK_SIZE]]; 4] = [
            c0_scan.as_deref().unwrap_or(&self.c0_blocks),
            &self.c1_blocks,
            &self.c2_blocks,
            c3_scan.as_deref().unwrap_or(&self.c3_blocks),
        ];

        // 1. Non-interleaved DC scans for each of the 4 components (works for all subsamplings)
        for (comp_idx, blocks) in planes.iter().enumerate() {
            stop.check()?;
            let mut dc_counter = FrequencyCounter::new();
            let mut prev_dc = 0i16;
            for block in *blocks {
                let diff = block[0].wrapping_sub(prev_dc);
                prev_dc = block[0];
                dc_counter.count(category(diff));
            }
            let dc_table = dc_counter.generate_table_with_dht()?;
            write_dht_tables(output, &[(0x00, &dc_table)]);

            let comp_id = (comp_idx + 1) as u8;
            output.extend_from_slice(&[
                0xFF, MARKER_SOS, 0x00, 8, 1, comp_id, 0x00, 0x00, 0x00, 0x00,
            ]);

            let mut enc = EntropyEncoder::with_capacity(blocks.len() * 2 + 64);
            enc.set_dc_table(0, &dc_table.table);
            for block in *blocks {
                enc.encode_dc_progressive(block[0], comp_idx, 0, 0, 0)?;
            }
            output.extend_from_slice(&enc.finish());
        }

        // 2. Spectral-split AC scans per component: 1..=5 then 6..=63
        for &(ss, se) in &[(1u8, 5u8), (6u8, 63u8)] {
            for (comp_idx, blocks) in planes.iter().enumerate() {
                stop.check()?;
                let mut ac_counter = FrequencyCounter::new();
                count_progressive_ac_first(blocks, ss, se, &mut ac_counter);
                let ac_table = ac_counter.generate_table_with_dht()?;
                write_dht_tables(output, &[(0x10, &ac_table)]);

                let comp_id = (comp_idx + 1) as u8;
                output.extend_from_slice(&[
                    0xFF, MARKER_SOS, 0x00, 8, 1, comp_id, 0x00, ss, se, 0x00,
                ]);

                let mut enc = EntropyEncoder::with_capacity(blocks.len() * 4 + 64);
                enc.set_ac_table(0, &ac_table.table);
                let mut eob_run = 0u16;
                for block in *blocks {
                    enc.encode_ac_progressive_first(block, 0, ss, se, 0, &mut eob_run)?;
                }
                if eob_run > 0 {
                    enc.flush_eob_run(0, eob_run)?;
                }
                output.extend_from_slice(&enc.finish());
            }
        }

        Ok(())
    }
}

#[inline]
fn pad_row_right(strip: &mut [f32], row: usize, valid_width: usize, stride: usize) {
    if valid_width >= stride {
        return;
    }
    let start = row * stride;
    let edge = strip[start + valid_width - 1];
    for x in valid_width..stride {
        strip[start + x] = edge;
    }
}

fn replicate_rows_down(
    strip: &mut [f32],
    src_row: usize,
    dst_rows: core::ops::Range<usize>,
    stride: usize,
) {
    let src = src_row * stride;
    for row in dst_rows {
        let dst = row * stride;
        strip.copy_within(src..src + stride, dst);
    }
}

fn downsample_plane(
    src: &[f32],
    dst: &mut [f32],
    src_stride: usize,
    dst_stride: usize,
    h_samp: usize,
    v_samp: usize,
) {
    let inv = 1.0 / (h_samp * v_samp) as f32;
    for cy in 0..8 {
        let dst_row = cy * dst_stride;
        let sy0 = cy * v_samp;
        for cx in 0..dst_stride {
            let sx0 = cx * h_samp;
            let mut sum = 0.0f32;
            for dy in 0..v_samp {
                let srow = (sy0 + dy) * src_stride + sx0;
                for dx in 0..h_samp {
                    sum += src[srow + dx];
                }
            }
            dst[dst_row + cx] = sum * inv;
        }
    }
}

fn count_block_symbols(
    coeffs: &[i16; DCT_BLOCK_SIZE],
    prev_dc: &mut i16,
    dc_counter: &mut FrequencyCounter,
    ac_counter: &mut FrequencyCounter,
) {
    let dc = coeffs[0];
    let diff = dc.wrapping_sub(*prev_dc);
    *prev_dc = dc;
    dc_counter.count(category(diff));

    let mut run = 0u8;
    for &ac in &coeffs[1..] {
        if ac == 0 {
            run += 1;
        } else {
            while run >= 16 {
                ac_counter.count(0xF0); // ZRL
                run -= 16;
            }
            ac_counter.count((run << 4) | category(ac));
            run = 0;
        }
    }
    if run > 0 {
        ac_counter.count(0x00); // EOB
    }
}

fn count_progressive_ac_first(
    blocks: &[[i16; DCT_BLOCK_SIZE]],
    ss: u8,
    se: u8,
    ac_counter: &mut FrequencyCounter,
) {
    let mut eob_run = 0u16;
    let flush_eob = |run: &mut u16, counter: &mut FrequencyCounter| {
        if *run > 0 {
            let bits = 15 - run.leading_zeros() as u8;
            counter.count(bits << 4);
            *run = 0;
        }
    };

    for coeffs in blocks {
        let mut last_nz = None;
        for k in (ss as usize..=se as usize).rev() {
            if coeffs[k] != 0 {
                last_nz = Some(k);
                break;
            }
        }
        let Some(last_nz) = last_nz else {
            eob_run += 1;
            if eob_run == 0x7FFF {
                flush_eob(&mut eob_run, ac_counter);
            }
            continue;
        };
        flush_eob(&mut eob_run, ac_counter);

        let mut run = 0u8;
        for &ac in &coeffs[ss as usize..=last_nz] {
            if ac == 0 {
                run += 1;
            } else {
                while run >= 16 {
                    ac_counter.count(0xF0);
                    run -= 16;
                }
                ac_counter.count((run << 4) | category(ac));
                run = 0;
            }
        }
        if last_nz < se as usize {
            // `flush_eob` above reset `eob_run` to 0, so this starts a fresh run of 1.
            eob_run += 1;
        }
    }
    flush_eob(&mut eob_run, ac_counter);
}

fn downgrade_if_dominated(table: &mut QuantTable, sets: &[&[[i16; DCT_BLOCK_SIZE]]]) {
    if table.precision == 0 {
        return;
    }
    let clamped = table.clone().clamp_to_baseline();
    // `sets` hold quantized blocks in zigzag order while `QuantTable.values` is
    // stored in natural (row-major) order; map each zigzag index via `JPEG_NATURAL_ORDER`.
    let mut changed = [false; DCT_BLOCK_SIZE];
    let mut any = false;
    for z in 0..DCT_BLOCK_SIZE {
        let nat = JPEG_NATURAL_ORDER[z] as usize;
        changed[z] = clamped.values[nat] != table.values[nat];
        any |= changed[z];
    }
    if !any {
        *table = clamped;
        return;
    }
    let dominated = sets
        .iter()
        .flat_map(|s| s.iter())
        .all(|block| (0..DCT_BLOCK_SIZE).all(|z| !changed[z] || block[z] == 0));
    if dominated {
        *table = clamped;
    }
}

fn check_table_covers(
    counter: &FrequencyCounter,
    table: &HuffmanEncodeTable,
    label: &str,
) -> Result<()> {
    for sym in 0u8..=255 {
        if counter.get_count(sym) > 0 && table.lengths[sym as usize] == 0 {
            return Err(Error::invalid_config(alloc::format!(
                "custom {label} Huffman table lacks a code for symbol 0x{sym:02X}"
            )));
        }
    }
    Ok(())
}

fn write_app14_adobe(output: &mut Vec<u8>, transform: u8) {
    output.extend_from_slice(&[
        0xFF,
        MARKER_APP14,
        0x00,
        0x0E, // length = 14
        b'A',
        b'd',
        b'o',
        b'b',
        b'e',
        0x00,
        0x64, // version 100
        0x00,
        0x00, // flags0
        0x00,
        0x00, // flags1
        transform,
    ]);
}

fn write_dqt(output: &mut Vec<u8>, tables: &[(u8, &QuantTable)]) {
    let mut length = 2usize;
    for (_, qt) in tables {
        length += 1 + if qt.precision == 0 { 64 } else { 128 };
    }
    output.push(0xFF);
    output.push(MARKER_DQT);
    output.push((length >> 8) as u8);
    output.push(length as u8);
    for &(table_id, qt) in tables {
        output.push((qt.precision << 4) | (table_id & 0x0F));
        if qt.precision == 0 {
            for &nat in &JPEG_NATURAL_ORDER[..DCT_BLOCK_SIZE] {
                output.push(qt.values[nat as usize] as u8);
            }
        } else {
            for &nat in &JPEG_NATURAL_ORDER[..DCT_BLOCK_SIZE] {
                let v = qt.values[nat as usize];
                output.push((v >> 8) as u8);
                output.push(v as u8);
            }
        }
    }
}

fn write_dht_tables(output: &mut Vec<u8>, tables: &[(u8, &OptimizedTable)]) {
    let mut length = 2usize;
    for (_, t) in tables {
        length += 1 + 16 + t.values.len();
    }
    output.push(0xFF);
    output.push(MARKER_DHT);
    output.push((length >> 8) as u8);
    output.push(length as u8);
    for &(class_id, t) in tables {
        output.push(class_id);
        output.extend_from_slice(&t.bits);
        output.extend_from_slice(&t.values);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::encoder_types::ChromaSubsampling;

    #[test]
    fn four_component_validation_error_paths_and_stats() {
        let cmyk_cfg = EncoderConfig::cmyk(85);
        assert!(FourComponentEncoder::new(&cmyk_cfg, 0, 8).is_err());
        assert!(FourComponentEncoder::new(&cmyk_cfg, 8, 0).is_err());
        assert!(FourComponentEncoder::new(&cmyk_cfg, 70_000, 8).is_err());
        assert!(FourComponentEncoder::new(&cmyk_cfg, 8, 70_000).is_err());

        // Exercise estimate_memory across CMYK + YCCK 4:4:4 and 4:4:0 (h_samp==1, v_samp==2).
        assert!(FourComponentEncoder::estimate_memory(32, 32, false, Subsampling::S444) > 0);
        assert!(FourComponentEncoder::estimate_memory(32, 32, true, Subsampling::S444) > 0);
        assert!(FourComponentEncoder::estimate_memory(32, 32, true, Subsampling::S440) > 0);

        // Progressive with force_restart_markers(true) exercises non-suppressed progressive RI.
        let prog_rst = EncoderConfig::cmyk(85)
            .progressive(true)
            .force_restart_markers(true);
        let _ = FourComponentEncoder::new(&prog_rst, 16, 16).unwrap();

        let rgb_cfg = EncoderConfig::rgb(85);
        assert!(FourComponentEncoder::new(&rgb_cfg, 8, 8).is_err());

        // Exact restart interval overflow (> u16::MAX MCUs).
        let huge_ri = EncoderConfig::cmyk(85)
            .progressive(false)
            .restart_mcu_rows_exact(u16::MAX);
        assert!(FourComponentEncoder::new(&huge_ri, 160, 16).is_err());

        // Incomplete image error + encode_stats accessor.
        let mut enc = FourComponentEncoder::new(&cmyk_cfg, 8, 16).unwrap();
        assert!(!format!("{:?}", enc.encode_stats()).is_empty());
        enc.push_rows(&[255u8; 8 * 8 * 4], 8, &enough::Unstoppable)
            .unwrap();
        let mut out = Vec::new();
        assert!(enc.finish_into(&mut out, &enough::Unstoppable).is_err());
    }

    #[test]
    fn four_component_huffman_modes_restarts_shared_dqt_and_16bit_dqt() {
        let (w, h) = (24u32, 24u32);
        let mut px = vec![0u8; (w * h * 4) as usize];
        for i in 0..px.len() {
            px[i] = ((i * 73 + (i / 17) * 31) & 0xFF) as u8;
        }

        // YCCK Fixed, FixedAnnexK, Custom (CMYK shared + YCCK), shared chroma DQT,
        // and optimized Huffman with restart markers.
        let annex = HuffmanTableSet::annex_k().unwrap();
        for cfg in [
            EncoderConfig::ycck(85, ChromaSubsampling::Quarter)
                .progressive(false)
                .huffman(HuffmanStrategy::Fixed)
                .separate_chroma_tables(false),
            EncoderConfig::ycck(85, ChromaSubsampling::Quarter)
                .progressive(false)
                .huffman(HuffmanStrategy::FixedAnnexK),
            EncoderConfig::ycck(85, ChromaSubsampling::Quarter)
                .progressive(false)
                .restart_mcu_rows_exact(1),
            EncoderConfig::cmyk(85)
                .progressive(false)
                .restart_mcu_rows_exact(1)
                .huffman(annex.clone()),
            EncoderConfig::cmyk(85)
                .progressive(false)
                .restart_mcu_rows_exact(0)
                .huffman(annex.clone()),
        ] {
            let mut enc = FourComponentEncoder::new(&cfg, w, h).unwrap();
            enc.push_rows(&px, h as usize, &enough::Unstoppable)
                .unwrap();
            let mut out = Vec::new();
            enc.finish_into(&mut out, &enough::Unstoppable).unwrap();
            assert!(out.starts_with(&[0xFF, 0xD8]));
        }

        // 16-bit DQT: low quality with alternating 0/255 checkerboard puts
        // strong energy in high-frequency AC slots so >255 quant values stay
        // non-dominated (SOF1), while a uniform image downgrades to 8-bit SOF0.
        let mut checker = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let v = if ((x + y) & 1) == 0 { 0u8 } else { 255u8 };
                let p = (y * w as usize + x) * 4;
                checker[p..p + 4].copy_from_slice(&[v, 255 - v, v, 255 - v]);
            }
        }
        let low_q_16 = EncoderConfig::ycck(50.0, ChromaSubsampling::None)
            .progressive(false)
            .allow_16bit_quant_tables(true)
            .separate_chroma_tables(false);
        let mut enc_noisy = FourComponentEncoder::new(&low_q_16, w, h).unwrap();
        enc_noisy
            .push_rows(&checker, h as usize, &enough::Unstoppable)
            .unwrap();
        let mut noisy_out = Vec::new();
        enc_noisy
            .finish_into(&mut noisy_out, &enough::Unstoppable)
            .unwrap();
        assert!(noisy_out.windows(2).any(|w| w == [0xFF, MARKER_SOF1]));

        // Also test 16-bit luma DQT (q0 > 255) on YCCK with full-spectrum luma noise.
        let mut luma_noise = vec![0u8; 32 * 32 * 4];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for px in luma_noise.as_chunks_mut::<4>().0 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let v = (state >> 33) as u8;
            *px = [v, v, v, v];
        }
        let ycck_luma_16 = EncoderConfig::ycck(5, ChromaSubsampling::None)
            .optimization(crate::encode::encoder_types::OptimizationPreset::MozjpegBaseline)
            .allow_16bit_quant_tables(true);
        let mut enc_ycck_q0 = FourComponentEncoder::new(&ycck_luma_16, 32, 32).unwrap();
        assert_eq!(enc_ycck_q0.q0.precision, 1);
        enc_ycck_q0
            .push_rows(&luma_noise, 32, &enough::Unstoppable)
            .unwrap();
        let mut ycck_q0_out = Vec::new();
        enc_ycck_q0
            .finish_into(&mut ycck_q0_out, &enough::Unstoppable)
            .unwrap();
        assert!(ycck_q0_out.windows(2).any(|w| w == [0xFF, MARKER_SOF1]));

        // Also test 16-bit DQT on CMYK (q0 > 255 non-dominated).
        let cmyk_16 = EncoderConfig::cmyk(15.0)
            .progressive(false)
            .allow_16bit_quant_tables(true);
        let mut enc_cmyk16 = FourComponentEncoder::new(&cmyk_16, w, h).unwrap();
        enc_cmyk16
            .push_rows(&checker, h as usize, &enough::Unstoppable)
            .unwrap();
        let mut cmyk16_out = Vec::new();
        enc_cmyk16
            .finish_into(&mut cmyk16_out, &enough::Unstoppable)
            .unwrap();
        assert!(cmyk16_out.windows(2).any(|w| w == [0xFF, MARKER_SOF1]));

        let flat = vec![128u8; (w * h * 4) as usize];
        let mut enc_flat = FourComponentEncoder::new(&low_q_16, w, h).unwrap();
        enc_flat
            .push_rows(&flat, h as usize, &enough::Unstoppable)
            .unwrap();
        let mut flat_out = Vec::new();
        enc_flat
            .finish_into(&mut flat_out, &enough::Unstoppable)
            .unwrap();
        assert!(flat_out.windows(2).any(|w| w == [0xFF, MARKER_SOF0]));

        // Downgrade when precision==1 already fits in 8-bit values (!any branch).
        let mut qt = QuantTable {
            values: [16u16; 64],
            precision: 1,
        };
        downgrade_if_dominated(&mut qt, &[]);
        assert_eq!(qt.precision, 0);

        // Incomplete custom Huffman table must fail coverage verification cleanly.
        let mut minimal_dc = FrequencyCounter::new();
        minimal_dc.count(0);
        let mut minimal_ac = FrequencyCounter::new();
        minimal_ac.count(0x00);
        let tiny_set = HuffmanTableSet {
            dc_luma: minimal_dc.generate_table_with_dht().unwrap(),
            ac_luma: minimal_ac.generate_table_with_dht().unwrap(),
            dc_chroma: minimal_dc.generate_table_with_dht().unwrap(),
            ac_chroma: minimal_ac.generate_table_with_dht().unwrap(),
        };
        let bad_custom = EncoderConfig::cmyk(95).progressive(false).huffman(tiny_set);
        let mut enc_bad = FourComponentEncoder::new(&bad_custom, w, h).unwrap();
        enc_bad
            .push_rows(&px, h as usize, &enough::Unstoppable)
            .unwrap();
        let mut out_bad = Vec::new();
        assert!(
            enc_bad
                .finish_into(&mut out_bad, &enough::Unstoppable)
                .is_err()
        );
    }

    #[test]
    fn progressive_ac_counter_handles_zrl_and_max_eob_runs() {
        // Block with 20 consecutive zeros before a nonzero AC hits ZRL (>= 16 run),
        // followed by 32768 zero blocks hitting the 0x7FFF EOB-run flush cap, plus
        // trailing non-full-band blocks hitting the second EOB-run flush cap.
        let mut zrl_block = [0i16; DCT_BLOCK_SIZE];
        zrl_block[25] = 3;
        let mut partial_block = [0i16; DCT_BLOCK_SIZE];
        partial_block[1] = 2;

        let mut blocks = Vec::with_capacity(0x8002);
        blocks.push(zrl_block);
        blocks.resize(0x8001, [0i16; DCT_BLOCK_SIZE]);
        blocks.push(partial_block);
        let mut counter = FrequencyCounter::new();
        count_progressive_ac_first(&blocks, 1, 63, &mut counter);
        assert!(counter.get_count(0xF0) > 0);
        assert!(counter.get_count(0xE0) > 0);
    }
}
