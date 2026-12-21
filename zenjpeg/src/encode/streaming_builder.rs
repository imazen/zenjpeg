//! Builder for creating a streaming encoder.
//!
//! Split from `streaming.rs` for readability. The builder configures encoding
//! parameters; the actual encoder lives in `super::streaming::StreamingEncoder`.

use super::encoder_types::AqMode;
use super::encoder_types::DownsamplingMethod;
use super::encoder_types::HuffmanStrategy;
use super::encoder_types::Quality;
use super::encoder_types::QuantTableConfig;
use super::encoder_types::ScanStrategy;
use super::encoder_types::TinyFileMode;
use super::layout::LayoutParams;
use super::streaming::StreamingEncoder;
use crate::error::Result;
use crate::types::{JpegMode, PixelFormat, Subsampling};

/// Builder for creating a streaming encoder.
///
/// Use [`StreamingEncoder::new()`] to start building.
#[derive(Debug, Clone)]
pub(crate) struct StreamingEncoderBuilder {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) quality: Quality,
    pub(crate) subsampling: Subsampling,
    pub(crate) pixel_format: PixelFormat,
    pub(crate) mode: JpegMode,
    pub(crate) huffman: HuffmanStrategy,
    pub(crate) chroma_downsampling: DownsamplingMethod,
    /// Quantization table family + its live knobs. Resolved via
    /// `encode::plan::resolve_quant_tables` at construction.
    pub(crate) quant_table_config: QuantTableConfig,
    pub(crate) restart_interval: u16,
    pub(crate) use_xyb: bool,
    /// XYB B-channel layout (BQuarter or Full). Ignored when `use_xyb` is false.
    pub(crate) xyb_subsampling: super::encoder_types::XybSubsampling,
    /// QYbr constant-luminance opponent color space mode.
    pub(crate) use_qybr: bool,
    /// QYbr By-channel layout (`ByQuarter` or `Full`). Ignored when `use_qybr` is false.
    pub(crate) qybr_subsampling: super::encoder_types::QYbrSubsampling,
    /// RGB passthrough mode (issue #185): no color transform, 4:4:4,
    /// component IDs 'R','G','B' + Adobe APP14 transform=0. Mutually
    /// exclusive with `use_xyb`.
    pub(crate) use_rgb: bool,
    /// Write only Y (see `ComputedConfig::gray_output`).
    pub(crate) gray_output: bool,
    /// Rows hold interleaved Y, Cb, Cr (0-255, chroma centred on 128) in the
    /// sample type of `pixel_format` (Rgb: u8, RgbF32: f32), stored as given.
    pub(crate) ycbcr_input: bool,
    /// Enable mozjpeg-style overshoot deringing (on by default)
    pub(crate) deringing: bool,
    /// Enable adaptive quantization. On by default.
    pub(crate) aq_enabled: bool,
    /// Adaptive quantization tuning profile (Zen vs exact C++ Jpegli).
    pub(crate) aq_mode: AqMode,
    /// Boundary-continuity refinement (#91 / PR #102) config. `None` (the
    /// default) disables the refinement pass entirely and keeps the hot
    /// path byte-identical to feature-disabled output. Populated from
    /// [`crate::encode::encoder_config::EncoderConfig::resolve_boundary_rd`].
    ///
    /// Only present when the crate is built with `--features __boundary-rd`.
    #[cfg(feature = "__boundary-rd")]
    pub(crate) boundary_rd_flat: Option<super::strip::BoundaryRdFlat>,
    /// Allow 16-bit quantization tables (default: false)
    pub(crate) allow_16bit_quant_tables: bool,
    /// Force SOF1 (extended sequential) regardless of quant table precision.
    /// Required for XYB (DC categories can exceed baseline limit of 11).
    pub(crate) force_sof1: bool,
    /// Progressive scan script strategy
    pub(crate) scan_strategy: ScanStrategy,
    /// Enable parallel encoding (requires `parallel` feature)
    #[cfg(feature = "parallel")]
    pub(crate) parallel: bool,
    /// Trellis quantization config (mozjpeg-compat API)
    pub(crate) trellis: Option<super::trellis::TrellisConfig>,
    /// Internal empirical/perceptual trellis RDO mode (preset-selected)
    pub(crate) trellis_rdo: super::trellis::TrellisRdoMode,
    /// Tiny-file optimization mode (default: Auto).
    pub(crate) tiny_file_mode: TinyFileMode,
    /// QYbr ICC profile selection mode (default: Auto).
    pub(crate) qybr_icc_profile: super::encoder_types::QYbrIccProfile,
    /// Exact smallest-entropy selection (ProgressiveScanMode::Smallest).
    pub(crate) smallest_scan: bool,
    /// Restart interval the SEQUENTIAL candidates use under Smallest —
    /// exactly what an explicit Baseline encode would emit (the
    /// progressive candidate keeps progressive suppression).
    pub(crate) smallest_seq_restart_interval: u16,
}

impl StreamingEncoderBuilder {
    /// Creates a new streaming encoder builder with default settings.
    pub(crate) fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            quality: Quality::default(),
            subsampling: Subsampling::S444,
            pixel_format: PixelFormat::Rgb,
            mode: JpegMode::Baseline,
            huffman: HuffmanStrategy::Optimize,
            chroma_downsampling: DownsamplingMethod::Box,
            quant_table_config: QuantTableConfig::default(),
            restart_interval: 0,
            use_xyb: false,
            xyb_subsampling: super::encoder_types::XybSubsampling::BQuarter,
            use_qybr: false,
            qybr_subsampling: super::encoder_types::QYbrSubsampling::ByQuarter,
            use_rgb: false,
            gray_output: false,
            ycbcr_input: false,
            deringing: true,
            aq_enabled: true,
            aq_mode: AqMode::default(),
            // Boundary-RD defaults to `None` (feature off). When the public
            // config sets `BoundaryRd::On`, the byte_encoders bridge fills
            // this in via `.with_boundary_rd_flat(Some(...))`.
            #[cfg(feature = "__boundary-rd")]
            boundary_rd_flat: None,
            allow_16bit_quant_tables: false,
            force_sof1: false,
            scan_strategy: ScanStrategy::Default,
            #[cfg(feature = "parallel")]
            parallel: false,
            trellis: None,
            trellis_rdo: super::trellis::TrellisRdoMode::Legacy,
            tiny_file_mode: TinyFileMode::default(),
            qybr_icc_profile: super::encoder_types::QYbrIccProfile::default(),
            smallest_scan: false,
            smallest_seq_restart_interval: 0,
        }
    }

    /// Sets the quality using jpegli's native quality scale.
    ///
    /// Accepts either:
    /// - An integer (1-100) for traditional JPEG quality
    /// - A `Quality` enum for advanced options including butteraugli distance
    #[must_use]
    pub(crate) fn quality(mut self, quality: impl Into<Quality>) -> Self {
        self.quality = quality.into();
        self
    }

    /// Enables or disables progressive JPEG encoding.
    ///
    /// Progressive JPEGs display a low-quality version first, then progressively
    /// improve as more data loads. They're slightly smaller but require optimized
    /// Huffman tables.
    ///
    /// When enabled, `optimize_huffman` is automatically enabled as well.
    ///
    /// When disabled, if the current mode is Progressive, it switches to Baseline.
    /// Otherwise, the current mode (e.g., Extended) is preserved.
    ///
    /// Enables exact smallest-entropy selection (implies progressive
    /// buffering + optimized Huffman; the winner may still be sequential).
    #[must_use]
    pub(crate) fn smallest_scan(mut self, enable: bool) -> Self {
        self.smallest_scan = enable;
        self
    }

    /// Restart interval for Smallest's sequential candidates.
    #[must_use]
    pub(crate) fn smallest_seq_restart_interval(mut self, interval: u16) -> Self {
        self.smallest_seq_restart_interval = interval;
        self
    }

    pub(crate) fn progressive(mut self, enable: bool) -> Self {
        if enable {
            self.mode = JpegMode::Progressive;
            self.huffman = HuffmanStrategy::Optimize;
        } else if self.mode == JpegMode::Progressive {
            // Only change from Progressive to Baseline; preserve other modes like Extended
            self.mode = JpegMode::Baseline;
        }
        self
    }

    /// Sets chroma subsampling.
    #[must_use]
    pub(crate) fn subsampling(mut self, subsampling: Subsampling) -> Self {
        self.subsampling = subsampling;
        self
    }

    /// Sets the pixel format of input data.
    #[must_use]
    pub(crate) fn pixel_format(mut self, format: PixelFormat) -> Self {
        self.pixel_format = format;
        self
    }

    /// Sets the Huffman table strategy.
    #[must_use]
    pub(crate) fn huffman(mut self, strategy: HuffmanStrategy) -> Self {
        self.huffman = strategy;
        self
    }

    /// Sets chroma downsampling method for subsampled modes.
    #[must_use]
    pub(crate) fn chroma_downsampling(mut self, method: DownsamplingMethod) -> Self {
        self.chroma_downsampling = method;
        self
    }

    /// Sets the restart interval (MCUs between restart markers).
    #[must_use]
    pub(crate) fn restart_interval(mut self, interval: u16) -> Self {
        self.restart_interval = interval;
        self
    }

    /// Enables parallel encoding for improved throughput on multi-core systems.
    ///
    /// When enabled, the encoder will use multiple threads for entropy encoding
    /// (and optionally DCT). This requires restart markers, so if the restart
    /// interval is 0 it is auto-resolved (4+ MCU rows via the standard restart
    /// heuristics) at config computation — consistently for the DRI header,
    /// frequency counting, and emission.
    #[cfg(feature = "parallel")]
    #[must_use]
    pub(crate) fn parallel(mut self, enable: bool) -> Self {
        self.parallel = enable;
        self
    }

    /// Enables XYB color space encoding.
    ///
    /// XYB is a perceptual color space used by JPEG XL that better models human
    /// vision than YCbCr. When enabled, the output JPEG uses XYB-encoded data
    /// with an ICC profile that allows compatible decoders to render correctly.
    #[must_use]
    pub(crate) fn use_xyb(mut self, enable: bool) -> Self {
        self.use_xyb = enable;
        self
    }

    /// Sets the XYB B-channel subsampling layout. Ignored unless `use_xyb` is set.
    #[must_use]
    pub(crate) fn xyb_subsampling(mut self, sub: super::encoder_types::XybSubsampling) -> Self {
        self.xyb_subsampling = sub;
        self
    }

    /// Enables QYbr constant-luminance opponent color space encoding.
    #[must_use]
    pub(crate) fn use_qybr(mut self, enable: bool) -> Self {
        self.use_qybr = enable;
        self
    }

    /// Sets the QYbr By-channel subsampling layout. Ignored unless `use_qybr` is set.
    #[must_use]
    pub(crate) fn qybr_subsampling(mut self, sub: super::encoder_types::QYbrSubsampling) -> Self {
        self.qybr_subsampling = sub;
        self
    }

    /// Enables RGB passthrough encoding (no color transformation).
    ///
    /// Channels are stored verbatim as JPEG components R, G, B at 4:4:4,
    /// signaled via component IDs 'R','G','B' and an Adobe APP14 marker
    /// with transform=0 (issue #185). Mutually exclusive with `use_xyb`;
    /// requires `Subsampling::S444` and an 8-bit RGB-family pixel format.
    #[must_use]
    pub(crate) fn use_rgb(mut self, enable: bool) -> Self {
        self.use_rgb = enable;
        self
    }

    /// Rows are pre-converted YCbCr (see the `ycbcr_input` field).
    #[must_use]
    pub(crate) fn ycbcr_input(mut self, enable: bool) -> Self {
        self.ycbcr_input = enable;
        self
    }

    /// Write only the Y component whatever the input format.
    pub(crate) fn gray_output(mut self, enable: bool) -> Self {
        self.gray_output = enable;
        self
    }

    /// Enables mozjpeg-style overshoot deringing.
    ///
    /// This reduces visible ringing artifacts near sharp edges, particularly
    /// on white backgrounds.
    ///
    /// Enabled by default.
    #[must_use]
    pub(crate) fn deringing(mut self, enable: bool) -> Self {
        self.deringing = enable;
        self
    }

    /// Enables or disables adaptive quantization (jpegli AQ).
    ///
    /// When disabled, AQ computation is skipped entirely and all blocks
    /// receive neutral AQ strength (0.0).
    #[must_use]
    pub(crate) fn aq_enabled(mut self, enable: bool) -> Self {
        self.aq_enabled = enable;
        self
    }

    /// Sets the adaptive quantization tuning profile (`AqMode::Zen` vs `AqMode::Jpegli`).
    #[must_use]
    pub(crate) fn aq_mode(mut self, mode: AqMode) -> Self {
        self.aq_mode = mode;
        self
    }

    /// Set the resolved boundary-RD knobs (or `None` to disable).
    ///
    /// `None` is the hot-path identity: no refinement, byte-identical to
    /// the feature-disabled encode. `Some(flat)` installs the supplied
    /// resolved knobs into the strip processor.
    ///
    /// Only available when the crate is built with `--features __boundary-rd`.
    #[cfg(feature = "__boundary-rd")]
    #[must_use]
    pub(crate) fn boundary_rd_flat(mut self, flat: Option<super::strip::BoundaryRdFlat>) -> Self {
        self.boundary_rd_flat = flat;
        self
    }

    /// Allow 16-bit quantization tables for better low-quality precision.
    ///
    /// When enabled, quantization values can exceed 255, using 16-bit DQT
    /// markers. When any table exceeds 255, SOF1 is used automatically.
    ///
    /// When disabled, quantization values are clamped to 255 (8-bit DQT).
    /// SOF0 is used unless `force_sof1` is set.
    #[must_use]
    pub(crate) fn allow_16bit_quant_tables(mut self, enable: bool) -> Self {
        self.allow_16bit_quant_tables = enable;
        self
    }

    /// Force SOF1 (extended sequential) regardless of quant table precision.
    ///
    /// Required for XYB color space, where DC categories can exceed the
    /// baseline limit of 11 due to the wider dynamic range.
    #[must_use]
    pub(crate) fn force_sof1(mut self, enable: bool) -> Self {
        self.force_sof1 = enable;
        self
    }

    /// Sets the progressive scan script strategy.
    #[must_use]
    pub(crate) fn scan_strategy(mut self, strategy: ScanStrategy) -> Self {
        self.scan_strategy = strategy;
        self
    }

    /// Sets trellis quantization configuration (mozjpeg-compatible API).
    #[must_use]
    pub fn trellis(mut self, config: super::trellis::TrellisConfig) -> Self {
        self.trellis = Some(config);
        self
    }

    /// Sets the internal empirical/perceptual trellis RDO mode.
    #[must_use]
    pub(crate) fn trellis_rdo(mut self, mode: super::trellis::TrellisRdoMode) -> Self {
        self.trellis_rdo = mode;
        self
    }

    /// Sets the quantization table configuration (family + live knobs).
    #[must_use]
    pub(crate) fn quant_table_config(mut self, config: QuantTableConfig) -> Self {
        self.quant_table_config = config;
        self
    }

    /// Sets the tiny-file mode (default: [`TinyFileMode::Auto`]).
    #[must_use]
    pub(crate) fn tiny_file_mode(mut self, mode: TinyFileMode) -> Self {
        self.tiny_file_mode = mode;
        self
    }

    /// Sets the QYbr ICC profile selection mode (default: [`QYbrIccProfile::Auto`]).
    #[must_use]
    pub(crate) fn qybr_icc_profile(
        mut self,
        profile: super::encoder_types::QYbrIccProfile,
    ) -> Self {
        self.qybr_icc_profile = profile;
        self
    }

    // Shared by planning and startup. No native pixel/coefficients allocation.
    pub(crate) fn validate_input(&mut self) -> Result<()> {
        use crate::error::Error;
        // Header, coefficient order, frequency counting and restart units must
        // all agree for a single-component frame, including direct builders.
        if self.gray_output || self.pixel_format.is_grayscale() {
            self.subsampling = Subsampling::S444;
        }

        if self.width == 0 || self.height == 0 {
            return Err(Error::invalid_dimensions(
                self.width,
                self.height,
                "dimensions must be non-zero",
            ));
        }
        if self.width > u16::MAX as u32 || self.height > u16::MAX as u32 {
            return Err(Error::invalid_dimensions(
                self.width,
                self.height,
                "dimensions exceed JPEG's 16-bit fields",
            ));
        }

        if self.ycbcr_input && (self.use_xyb || self.use_qybr || self.use_rgb) {
            return Err(Error::invalid_config(
                "pre-converted YCbCr input requires YCbCr color mode".into(),
            ));
        }

        if self.use_xyb && self.use_qybr {
            return Err(Error::invalid_config(
                "XYB mode and QYbr mode are mutually exclusive".into(),
            ));
        }

        if self.use_rgb {
            if self.use_xyb || self.use_qybr {
                return Err(Error::invalid_config(
                    "RGB passthrough mode and XYB/QYbr mode are mutually exclusive".into(),
                ));
            }
            if self.subsampling != Subsampling::S444 {
                return Err(Error::invalid_config(
                    "RGB passthrough mode requires 4:4:4 (no chroma subsampling)".into(),
                ));
            }
            match self.pixel_format {
                crate::types::PixelFormat::Rgb
                | crate::types::PixelFormat::Rgba
                | crate::types::PixelFormat::Bgr
                | crate::types::PixelFormat::Bgra
                | crate::types::PixelFormat::Bgrx => {}
                _ => {
                    return Err(Error::unsupported_feature(
                        "RGB passthrough mode requires an 8-bit RGB-family pixel format",
                    ));
                }
            }
        }

        Ok(())
    }

    /// Whether 5-pt AQ spatial smoothing adds one extra iMCU strip of lookahead
    /// (3 pending strips instead of 2 on 4:4:4 YCbCr color with `AqMode::Zen`).
    pub(crate) fn has_extra_aq_lookahead(&self) -> bool {
        self.aq_enabled
            && self.aq_mode == super::encoder_types::AqMode::Zen
            && !self.use_xyb
            && !self.use_qybr
            && !self.use_rgb
            && !self.pixel_format.is_grayscale()
            && !self.gray_output
            && self.subsampling == Subsampling::S444
    }

    pub(crate) fn streams_output(&self) -> bool {
        // Custom Huffman tables (e.g. harvested from an earlier optimized encode)
        // must run the same two-pass empirical trellis RDO as `HuffmanStrategy::Optimize`
        // so quantized coefficients and emitted symbols stay identical.
        let custom_needs_rdo = matches!(self.huffman, HuffmanStrategy::Custom(_))
            && self.trellis_rdo != super::trellis::TrellisRdoMode::Legacy
            && self.trellis.is_some_and(|t| t.is_enabled());
        !matches!(self.huffman, HuffmanStrategy::Optimize)
            && !custom_needs_rdo
            && self.mode != JpegMode::Progressive
            && !self.use_xyb
            && !self.use_qybr
            && !self.use_rgb
    }

    #[cfg(feature = "zencodec")]
    pub(crate) fn planned_output_lag(mut self) -> Result<Option<u32>> {
        self.validate_input()?;
        if !self.streams_output() {
            return Ok(None);
        }
        let layout = LayoutParams::new_full(
            self.width as usize,
            self.height as usize,
            self.subsampling,
            self.use_xyb,
            self.xyb_subsampling,
            self.use_qybr,
            self.qybr_subsampling,
        );
        let pending_strips = if self.has_extra_aq_lookahead() { 3 } else { 2 };
        Ok(Some((pending_strips * layout.strip_height - 1) as u32))
    }

    /// Starts a streaming encoder for row-by-row input.
    pub(crate) fn start(self) -> Result<StreamingEncoder> {
        StreamingEncoder::from_builder(self)
    }

    /// Convenience: wrap a `HuffmanTableSet` in `HuffmanStrategy::Custom`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn custom_huffman_tables(
        mut self,
        tables: crate::huffman::optimize::HuffmanTableSet,
    ) -> Self {
        self.huffman = HuffmanStrategy::Custom(Box::new(tables));
        self
    }

    /// One-shot encode: push the whole buffer and finish.
    #[cfg(test)]
    pub(crate) fn encode(self, data: &[u8]) -> Result<Vec<u8>> {
        let width = self.width as usize;
        let height = self.height as usize;
        let bpp = self.pixel_format.bytes_per_pixel();
        let expected_size = width * height * bpp;
        if data.len() != expected_size {
            return Err(crate::error::Error::invalid_buffer_size(
                expected_size,
                data.len(),
            ));
        }
        let mut encoder = self.start()?;
        let row_size = width * bpp;
        for y in 0..height {
            let start = y * row_size;
            encoder.push_row(&data[start..start + row_size])?;
        }
        encoder.finish()
    }

    /// Estimates the peak memory usage for this configuration.
    ///
    /// Returns the estimated peak memory in bytes based on image dimensions,
    /// subsampling mode, and pixel format. Uses `LayoutParams` for all geometry
    /// to correctly handle XYB mode (strip_height=16, v_samp=2).
    #[must_use]
    pub(crate) fn estimate_memory_usage(&self) -> usize {
        let lp = LayoutParams::new_full(
            self.width as usize,
            self.height as usize,
            self.subsampling,
            self.use_xyb,
            self.xyb_subsampling,
            self.use_qybr,
            self.qybr_subsampling,
        );

        let y_block_count = lp.total_y_blocks;
        let c_block_count = lp.total_c_blocks;

        // 1. Row buffer for input (one strip's worth)
        let bpp = self.pixel_format.bytes_per_pixel();
        let row_buffer = lp.width * lp.strip_height * bpp;

        // 2. Strip f32 buffers (Y, Cb, Cr at full resolution before downsampling)
        let strip_y = lp.padded_width * lp.strip_height * 4; // f32 = 4 bytes
        let strip_cb = lp.padded_width * lp.strip_height * 4;
        let strip_cr = lp.padded_width * lp.strip_height * 4;

        // 3. Downsampled chroma temp buffers
        let strip_cb_down = lp.padded_c_width * lp.c_strip_height * 4;
        let strip_cr_down = lp.padded_c_width * lp.c_strip_height * 4;

        // 4. Pending f32 DCT blocks (2 iMCU rows normally, 3 with 5-pt AQ smooth lookahead)
        let pending_slots = if self.has_extra_aq_lookahead() { 3 } else { 2 };
        let pending_y_f32 = pending_slots * lp.pending_y_capacity * 256;
        let pending_cb_f32 = pending_slots * lp.pending_c_capacity * 256;
        let pending_cr_f32 = pending_slots * lp.pending_c_capacity * 256;

        // 5. Final i16 blocks (128 bytes per block)
        let y_blocks_i16 = y_block_count * 128;
        let c_blocks_i16 = c_block_count * 2 * 128; // Cb + Cr

        // 6. AQ strengths (one f32 per Y block)
        let aq_strengths = y_block_count * 4;

        // 7. Entropy encoder output buffer (baseline mode)
        let total_blocks = y_block_count + c_block_count * 2;
        let entropy_output = total_blocks * 3;

        // 8. Output buffer estimate (grows during encoding)
        let output_estimate = lp.width * lp.height / 8;

        // 9. Optional retained raw f32 DCT blocks for two-pass empirical trellis RDO
        // (capped at MAX_RDO_RAW_DCT_BYTES; freed before progressive tokenization).
        let rdo_raw_dct = if !self.streams_output()
            && self.trellis_rdo != super::trellis::TrellisRdoMode::Legacy
            && self.trellis.is_some_and(|t| t.is_enabled())
        {
            let is_color = !self.pixel_format.is_grayscale() && !self.gray_output;
            let raw_blocks = y_block_count
                + if is_color {
                    c_block_count
                        + if lp.has_c2_plane() {
                            lp.b_blocks_w * lp.b_blocks_h
                        } else {
                            c_block_count
                        }
                } else {
                    0
                };
            let bytes = raw_blocks.saturating_mul(128);
            if bytes <= super::trellis::MAX_RDO_RAW_DCT_BYTES {
                bytes
            } else {
                0
            }
        } else {
            0
        };

        // Total estimate
        row_buffer
            + strip_y
            + strip_cb
            + strip_cr
            + strip_cb_down
            + strip_cr_down
            + pending_y_f32
            + pending_cb_f32
            + pending_cr_f32
            + y_blocks_i16
            + c_blocks_i16
            + aq_strengths
            + entropy_output
            + output_estimate
            + rdo_raw_dct
    }

    /// Returns an absolute ceiling on memory usage.
    ///
    /// Unlike [`estimate_memory_usage`], this returns a **guaranteed upper bound**
    /// that actual peak memory will never exceed. Uses `LayoutParams` for all geometry
    /// to correctly handle XYB mode.
    #[must_use]
    pub(crate) fn estimate_memory_ceiling(&self) -> usize {
        let lp = LayoutParams::new_full(
            self.width as usize,
            self.height as usize,
            self.subsampling,
            self.use_xyb,
            self.xyb_subsampling,
            self.use_qybr,
            self.qybr_subsampling,
        );

        // Use padded dimensions for ceiling (worst case)
        let padded_height = (lp.height + lp.mcu_size - 1) / lp.mcu_size * lp.mcu_size;
        let y_blocks_w_padded = lp.padded_width / 8;
        let y_blocks_h_padded = padded_height / 8;
        let y_block_count = y_blocks_w_padded * y_blocks_h_padded;

        let c_block_count = match lp.subsampling {
            Subsampling::S420 => (lp.padded_width / 16) * (padded_height / 16),
            Subsampling::S422 => (lp.padded_width / 16) * y_blocks_h_padded,
            Subsampling::S440 => y_blocks_w_padded * (padded_height / 16),
            Subsampling::S444 => y_block_count,
        };

        let max_bpp = 4;
        let row_buffer = lp.padded_width * lp.strip_height * max_bpp;

        let strip_y = lp.padded_width * lp.strip_height * 4;
        let strip_cb = lp.padded_width * lp.strip_height * 4;
        let strip_cr = lp.padded_width * lp.strip_height * 4;

        let strip_cb_down = lp.padded_c_width * lp.c_strip_height * 4;
        let strip_cr_down = lp.padded_c_width * lp.c_strip_height * 4;

        let pending_slots = if self.has_extra_aq_lookahead() { 3 } else { 2 };
        let pending_y_f32 = pending_slots * lp.pending_y_capacity * 256;
        let pending_cb_f32 = pending_slots * lp.pending_c_capacity * 256;
        let pending_cr_f32 = pending_slots * lp.pending_c_capacity * 256;

        let y_blocks_i16 = y_block_count * 128;
        let c_blocks_i16 = c_block_count * 2 * 128;

        let aq_strengths = y_block_count * 4;

        let total_blocks = y_block_count + c_block_count * 2;
        let entropy_output = total_blocks * 10;

        let output_ceiling = lp.padded_width * padded_height;

        let huffman_tables = 4 * 256 * 8;
        let scan_overhead = 64 * 8;

        let rdo_raw_dct = if !self.streams_output()
            && self.trellis_rdo != super::trellis::TrellisRdoMode::Legacy
            && self.trellis.is_some_and(|t| t.is_enabled())
        {
            let is_color = !self.pixel_format.is_grayscale() && !self.gray_output;
            let raw_blocks = y_block_count + if is_color { c_block_count * 2 } else { 0 };
            let bytes = raw_blocks.saturating_mul(128);
            if bytes <= super::trellis::MAX_RDO_RAW_DCT_BYTES {
                bytes
            } else {
                0
            }
        } else {
            0
        };

        let subtotal = row_buffer
            + strip_y
            + strip_cb
            + strip_cr
            + strip_cb_down
            + strip_cr_down
            + pending_y_f32
            + pending_cb_f32
            + pending_cr_f32
            + y_blocks_i16
            + c_blocks_i16
            + aq_strengths
            + entropy_output
            + output_ceiling
            + huffman_tables
            + scan_overhead
            + rdo_raw_dct;

        // Add 5% allocator overhead ceiling
        subtotal + subtotal / 20
    }
}

#[cfg(test)]
mod qybr_validation_tests {
    use super::*;

    #[test]
    fn qybr_builder_validation_and_lookahead() {
        let mut b_ok = StreamingEncoderBuilder::new(64, 64);
        b_ok.ycbcr_input = true;
        assert!(b_ok.validate_input().is_ok());

        let mut b_xyb = StreamingEncoderBuilder::new(64, 64);
        b_xyb.ycbcr_input = true;
        b_xyb.use_xyb = true;
        assert!(b_xyb.validate_input().is_err());

        let mut b = StreamingEncoderBuilder::new(64, 64);
        b.ycbcr_input = true;
        b.use_qybr = true;
        assert!(b.validate_input().is_err());

        let mut b_rgb_ycc = StreamingEncoderBuilder::new(64, 64);
        b_rgb_ycc.ycbcr_input = true;
        b_rgb_ycc.use_rgb = true;
        assert!(b_rgb_ycc.validate_input().is_err());

        let mut b2 = StreamingEncoderBuilder::new(64, 64);
        b2.use_xyb = true;
        b2.use_qybr = true;
        assert!(b2.validate_input().is_err());

        let mut b_rgb_xyb = StreamingEncoderBuilder::new(64, 64);
        b_rgb_xyb.use_rgb = true;
        b_rgb_xyb.use_xyb = true;
        assert!(b_rgb_xyb.validate_input().is_err());

        let mut b3 = StreamingEncoderBuilder::new(64, 64);
        b3.use_rgb = true;
        b3.use_qybr = true;
        assert!(b3.validate_input().is_err());

        let mut b4 = StreamingEncoderBuilder::new(64, 64);
        b4.use_qybr = true;
        b4.subsampling = Subsampling::S444;
        assert!(!b4.has_extra_aq_lookahead());
        b4.mode = JpegMode::Progressive;
        b4.trellis = Some(crate::encode::trellis::TrellisConfig::default());
        b4.trellis_rdo = crate::encode::trellis::TrellisRdoMode::EmpiricalFast;
        assert!(b4.estimate_memory_usage() > 0);
        assert!(b4.estimate_memory_ceiling() > 0);
    }
}
