//! Encoder implementations for v2 API.

use core::marker::PhantomData;

use std::io::Write;

use enough::Stop;

use super::encoder_config::EncoderConfig;
use super::encoder_types::{PixelLayout, YCbCrPlanes};
use super::extras::inject_encoder_segments;
use super::streaming::{PreparedRdoState, StreamingEncoder};
use crate::error::{Error, Result};
use crate::foundation::consts::MAX_ICC_BYTES_PER_MARKER;

/// Editable pre-serialization state produced by [`BytesEncoder::finalize_for_patch_rdo`].
pub(crate) struct PreparedBytesRdo {
    pub(crate) config: EncoderConfig,
    pub(crate) output: OutputPlan,
    pub(crate) state: PreparedRdoState,
}

/// Internal backend for [`BytesEncoder`].
enum BytesEncoderInner {
    Standard(Box<StreamingEncoder>),
    FourComponent(Box<super::cmyk::FourComponentEncoder>),
}
/// Encoder for raw byte input with explicit pixel layout.
///
/// This encoder accepts rows incrementally and supports YCbCr, grayscale,
/// XYB, QYbr, RGB passthrough, and 4-component CMYK/YCCK color modes.
pub struct BytesEncoder {
    config: EncoderConfig,
    /// Pixel layout
    layout: PixelLayout,
    /// Image dimensions
    width: u32,
    height: u32,
    /// Inner encoder backend.
    inner: BytesEncoderInner,
    output: OutputPlan,
}

// Reject non-finite (`NaN`, `±infinity`) float samples in active channels at the
// public encode boundary before transform, quantization, or clamping.
fn validate_finite_f32_slice(samples: &[f32]) -> Result<()> {
    if samples.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::invalid_config(
            "non-finite float sample (NaN or infinity) in encode input".into(),
        ))
    }
}

// Validate active float channels per row, ignoring row stride padding and
// explicitly undefined padding lanes (lane 3 of `RgbxF32Linear`).
fn validate_finite_f32_bytes(
    layout: PixelLayout,
    data: &[u8],
    width: usize,
    rows: usize,
    stride_bytes: usize,
) -> Result<()> {
    let (active_ch, total_ch) = match layout {
        PixelLayout::GrayF32Linear => (1, 1),
        PixelLayout::RgbF32Linear | PixelLayout::YCbCrF32 => (3, 3),
        PixelLayout::RgbaF32Linear => (4, 4),
        PixelLayout::RgbxF32Linear => (3, 4),
        _ => return Ok(()),
    };
    let pixel_bytes = total_ch * 4;
    let active_bytes = active_ch * 4;
    let row_bytes = width * pixel_bytes;
    for row in 0..rows {
        let row_slice = &data[row * stride_bytes..row * stride_bytes + row_bytes];
        let all_finite = if active_ch == total_ch {
            row_slice
                .as_chunks::<4>()
                .0
                .iter()
                .all(|&b| f32::from_ne_bytes(b).is_finite())
        } else {
            row_slice.chunks_exact(pixel_bytes).all(|px| {
                px[..active_bytes]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|&b| f32::from_ne_bytes(b).is_finite())
            })
        };
        if !all_finite {
            return Err(Error::invalid_config(
                "non-finite float sample (NaN or infinity) in encode input".into(),
            ));
        }
    }
    Ok(())
}

// Validate before allocating the pixel encoder or writing any output.
fn validate_metadata(config: &EncoderConfig, exif: Option<&super::exif::Exif>) -> Result<()> {
    if let Some(segments) = &config.segments {
        for segment in segments.segments() {
            if segment.data.len() > u16::MAX as usize - 2 {
                return Err(Error::invalid_config(
                    "metadata exceeds a JPEG segment carrier".into(),
                ));
            }
        }
    }
    let exif_len = match exif {
        Some(super::exif::Exif::Raw(bytes)) => super::exif::strip_app1_exif_header(bytes).len(),
        Some(fields) => fields.to_bytes().map_or(0, |bytes| bytes.len()),
        None => 0,
    };
    if exif_len > MAX_EXIF_BYTES {
        return Err(Error::invalid_config(
            "EXIF exceeds the JPEG APP1 carrier".into(),
        ));
    }
    Ok(())
}

impl BytesEncoder {
    #[cfg(feature = "zencodec")]
    pub(crate) fn push_native_planar(
        &mut self,
        planes: &zenpixels::PlanarView<'_>,
        stop: &dyn Stop,
    ) -> Result<()> {
        stop.check()?;
        match &mut self.inner {
            BytesEncoderInner::Standard(s) => s.push_native_planar(planes),
            BytesEncoderInner::FourComponent(_) => Err(Error::unsupported_feature(
                "native planar push is not supported for 4-component CMYK/YCCK encoding",
            )),
        }
    }

    #[cfg(feature = "parallel")]
    #[cfg_attr(not(feature = "zencodec"), allow(dead_code))]
    pub(crate) fn push_native_planar_batch(
        &mut self,
        planes: &[zenpixels::PlanarView<'_>],
        workers: usize,
        stop: &dyn Stop,
    ) -> Result<()> {
        stop.check()?;
        match &mut self.inner {
            BytesEncoderInner::Standard(s) => s.push_native_planar_batch(planes, workers),
            BytesEncoderInner::FourComponent(_) => Err(Error::unsupported_feature(
                "native planar batch push is not supported for 4-component CMYK/YCCK encoding",
            )),
        }
    }

    #[cfg(feature = "parallel")]
    #[cfg_attr(not(feature = "zencodec"), allow(dead_code))]
    pub(crate) fn last_stream_workers(&self) -> usize {
        match &self.inner {
            BytesEncoderInner::Standard(s) => s.last_stream_workers(),
            BytesEncoderInner::FourComponent(_) => 1,
        }
    }

    /// Access inner streaming encoder (for fused parallel encoder).
    #[cfg(feature = "parallel")]
    pub(crate) fn inner(&self) -> Option<&StreamingEncoder> {
        match &self.inner {
            BytesEncoderInner::Standard(s) => Some(s),
            BytesEncoderInner::FourComponent(_) => None,
        }
    }

    /// Validate that 4-component CMYK/YCCK color modes and `PixelLayout::Cmyk8`
    /// are paired explicitly and never silently converted.
    fn validate_cmyk_pairing(config: &EncoderConfig, layout: PixelLayout) -> Result<bool> {
        let is_four_comp_mode = matches!(
            config.color_mode,
            super::encoder_types::ColorMode::Cmyk | super::encoder_types::ColorMode::Ycck { .. }
        );
        let is_cmyk_layout = layout.is_cmyk();
        match (is_four_comp_mode, is_cmyk_layout) {
            (true, true) => Ok(true),
            (false, false) => Ok(false),
            (true, false) => Err(Error::invalid_color_format(
                "ColorMode::Cmyk and ColorMode::Ycck require PixelLayout::Cmyk8 input",
            )),
            (false, true) => Err(Error::invalid_color_format(
                "PixelLayout::Cmyk8 requires ColorMode::Cmyk or ColorMode::Ycck",
            )),
        }
    }

    pub(crate) fn new(
        config: EncoderConfig,
        width: u32,
        height: u32,
        layout: PixelLayout,
        output: OutputPlan,
    ) -> Result<Self> {
        // Validate dimensions
        if width == 0 || height == 0 {
            return Err(Error::invalid_dimensions(
                width,
                height,
                "dimensions cannot be zero",
            ));
        }

        // Check for overflow
        let pixel_count = (width as u64) * (height as u64);
        if pixel_count > u32::MAX as u64 {
            return Err(Error::invalid_dimensions(
                width,
                height,
                "dimensions too large",
            ));
        }

        let inner = if Self::validate_cmyk_pairing(&config, layout)? {
            BytesEncoderInner::FourComponent(Box::new(super::cmyk::FourComponentEncoder::new(
                &config, width, height,
            )?))
        } else {
            // Build and start the streaming encoder with config from v2.
            BytesEncoderInner::Standard(Box::new(Self::build_streaming_encoder(
                &config, width, height, layout,
            )?))
        };
        Ok(Self {
            config,
            layout,
            width,
            height,
            inner,
            output,
        })
    }

    /// Apply the builder configuration shared by every encode entry point
    /// (interleaved-pixel and YCbCr-planar): restart resolution, scan-mode
    /// decomposition, deringing/AQ, boundary-RD, 16-bit tables, tiny-file
    /// mode, parallelism, and trellis. Callers add input-specific settings
    /// (pixel format, color-mode wiring) before calling `.start()`.
    fn apply_common_builder_config(
        mut builder: crate::encode::streaming_builder::StreamingEncoderBuilder,
        config: &EncoderConfig,
        width: u32,
        height: u32,
        subsampling: crate::types::Subsampling,
    ) -> Result<crate::encode::streaming_builder::StreamingEncoderBuilder> {
        // Progressive mode: restart markers provide no benefit (progressive
        // decode requires multi-pass coefficient storage — parallel decode via
        // restart segments is impossible) but cost ~10% in overhead from RST
        // marker pairs + byte-alignment padding + DC prediction resets.
        // `force_restart_markers(true)` overrides this for test scaffolding /
        // decoder-side interop.
        let restart_interval = if config.scan_mode.is_progressive() && !config.force_restart_markers
        {
            0
        } else if let Some(rows) = config.exact_restart_mcu_rows {
            let cols = u64::from(width).div_ceil(8 * subsampling.h_samp_factor_luma() as u64);
            u16::try_from(cols * u64::from(rows)).map_err(|_| {
                Error::invalid_config("exact restart interval exceeds JPEG DRI".into())
            })?
        } else {
            super::config::resolve_restart_rows(config.restart_mcu_rows, width, height, subsampling)
        };
        builder = builder
            .quality(config.quality)
            .subsampling(subsampling)
            .huffman(config.huffman.clone())
            .chroma_downsampling(config.downsampling_method)
            .restart_interval(restart_interval)
            .quant_table_config(config.quant_table_config.clone());

        // Decompose ProgressiveScanMode into builder's individual fields
        if config.scan_mode.is_progressive() {
            builder = builder.progressive(true);
        }
        if matches!(
            config.scan_mode,
            super::encoder_types::ProgressiveScanMode::Smallest
                | super::encoder_types::ProgressiveScanMode::SmallestSearch
        ) {
            // Sequential candidates are restart-free (pure rate
            // minimizer) unless restart markers are explicitly forced.
            let seq_interval = if config.force_restart_markers {
                super::config::resolve_restart_rows(
                    config.restart_mcu_rows,
                    width,
                    height,
                    subsampling,
                )
            } else {
                0
            };
            builder = builder
                .smallest_scan(true)
                .smallest_seq_restart_interval(seq_interval);
        }
        builder = builder.scan_strategy(config.scan_mode.scan_strategy());

        // Always pass deringing and AQ settings (StreamingEncoder defaults both to true)
        builder = builder.deringing(config.deringing);
        builder = builder.aq_enabled(config.aq_enabled);
        builder = builder.aq_mode(config.aq_mode);

        // Boundary-RD (#91 / PR #102, off by default). The public composable
        // config is resolved into the flat internal knob struct here. Only
        // compiled when `--features __boundary-rd` is enabled.
        #[cfg(feature = "__boundary-rd")]
        {
            builder = builder.boundary_rd_flat(config.resolve_boundary_rd());
        }

        builder = builder.allow_16bit_quant_tables(config.allow_16bit_quant_tables);
        builder = builder.force_sof1(matches!(
            config.color_mode,
            super::encoder_types::ColorMode::Xyb { .. }
        ));

        builder = builder.tiny_file_mode(config.tiny_file_mode);
        builder = builder.qybr_icc_profile(config.qybr_icc_profile);

        #[cfg(feature = "parallel")]
        if config.parallel.is_some() {
            // ParallelEncoding::Auto means enable parallel encoding
            // Future variants may have different behaviors
            builder = builder.parallel(true);
        }

        // Apply trellis quantization config
        if let Some(ref trellis) = config.trellis {
            builder = builder.trellis(*trellis);
        }
        builder = builder.trellis_rdo(config.trellis_rdo);

        Ok(builder)
    }

    #[cfg(feature = "zencodec")]
    pub(crate) fn plan_output(
        config: &EncoderConfig,
        width: u32,
        height: u32,
        layout: PixelLayout,
        exif: Option<&super::exif::Exif>,
    ) -> Result<Option<u32>> {
        validate_metadata(config, exif)?;
        if width as u64 * height as u64 > u32::MAX as u64 {
            return Err(Error::invalid_dimensions(
                width,
                height,
                "dimensions too large",
            ));
        }
        if Self::validate_cmyk_pairing(config, layout)? {
            // 4-component CMYK/YCCK encodes buffer quantized blocks and emit at finish.
            if width == 0 || height == 0 || width > u16::MAX as u32 || height > u16::MAX as u32 {
                return Err(Error::invalid_dimensions(
                    width,
                    height,
                    "JPEG dimensions must be in 1..=65535",
                ));
            }
            return Ok(None);
        }
        let lag = Self::streaming_builder(config, width, height, layout)?.planned_output_lag()?;
        // An MPF index records the primary image's length, so it is written
        // once that length is known: no bytes before `finish`.
        if config.segments.as_ref().is_some_and(|s| s.has_mpf_images()) {
            return Ok(None);
        }
        Ok(lag)
    }

    /// Build a StreamingEncoder from v2 config.
    fn build_streaming_encoder(
        config: &EncoderConfig,
        width: u32,
        height: u32,
        layout: PixelLayout,
    ) -> Result<StreamingEncoder> {
        Self::streaming_builder(config, width, height, layout)?.start()
    }

    fn streaming_builder(
        config: &EncoderConfig,
        width: u32,
        height: u32,
        layout: PixelLayout,
    ) -> Result<crate::encode::streaming_builder::StreamingEncoderBuilder> {
        use crate::encode::streaming::StreamingEncoder as SE;
        use crate::types::PixelFormat;

        // Pre-converted YCbCr is sized like RGB of its sample type; the
        // processor copies it instead of converting (`ycbcr_input`).
        let pixel_format: PixelFormat = layout.into();
        // `validate_cmyk_pairing` routes CMYK/YCCK to `FourComponentEncoder`.
        let subsampling = match config.color_mode {
            super::encoder_types::ColorMode::YCbCr { subsampling } => subsampling.into(),
            _ => crate::types::Subsampling::S444,
        };

        let mut builder = SE::new(width, height)
            .pixel_format(pixel_format)
            .ycbcr_input(layout.is_ycbcr());

        if let super::encoder_types::ColorMode::Xyb { subsampling } = config.color_mode {
            builder = builder.use_xyb(true).xyb_subsampling(subsampling);
        }
        if let super::encoder_types::ColorMode::QYbr { subsampling } = config.color_mode {
            builder = builder.use_qybr(true).qybr_subsampling(subsampling);
        }
        if matches!(config.color_mode, super::encoder_types::ColorMode::Rgb) {
            builder = builder.use_rgb(true);
        }
        if matches!(
            config.color_mode,
            super::encoder_types::ColorMode::Grayscale
        ) {
            builder = builder.gray_output(true);
        }

        // A one-component frame has one 8x8 block per MCU, regardless of the
        // color configuration's unused chroma subsampling. Resolve restart
        // cadence and every downstream layout from that same geometry.
        // For QYbr ByQuarter, MCUs are 16x16 (2x2, 2x2, 1x1), matching S420 MCU cadence.
        let restart_subsampling = if pixel_format.is_grayscale() {
            crate::types::Subsampling::S444
        } else if matches!(
            config.color_mode,
            super::encoder_types::ColorMode::QYbr {
                subsampling: super::encoder_types::QYbrSubsampling::ByQuarter
            }
        ) {
            crate::types::Subsampling::S420
        } else {
            subsampling
        };
        let mut builder =
            Self::apply_common_builder_config(builder, config, width, height, restart_subsampling)?;
        // Keep internal `subsampling = S444` for QYbr so `c_blocks_*` equals full-res Rg.
        if matches!(
            config.color_mode,
            super::encoder_types::ColorMode::QYbr { .. }
        ) {
            builder = builder.subsampling(crate::types::Subsampling::S444);
        }
        Ok(builder)
    }

    /// Push rows with explicit stride.
    ///
    /// - `data`: Raw pixel bytes: `rows` rows `stride_bytes` apart, the last
    ///   needing only `width * bytes_per_pixel` bytes
    /// - `rows`: Number of scanlines to push
    /// - `stride_bytes`: Bytes per row in buffer (>= width * bytes_per_pixel)
    /// - `stop`: Cancellation token (use `enough::Unstoppable` if not needed)
    pub fn push(
        &mut self,
        data: &[u8],
        rows: usize,
        stride_bytes: usize,
        stop: impl Stop,
    ) -> Result<()> {
        // Check cancellation
        stop.check()?;

        let bpp = self.layout.bytes_per_pixel();
        let min_stride = self.width as usize * bpp;

        // Validate stride
        if stride_bytes < min_stride {
            return Err(Error::stride_too_small(self.width, stride_bytes));
        }

        let current_rows = self.rows_pushed();
        let new_total = current_rows + rows as u32;
        if new_total > self.height {
            return Err(Error::too_many_rows(self.height, new_total));
        }

        // Validate buffer size. The last row needs only its pixels, not a
        // full stride: a strided view of a larger image (a crop) ends there.
        let expected_size = match rows {
            0 => 0,
            n => (n - 1) * stride_bytes + min_stride,
        };
        if data.len() < expected_size {
            return Err(Error::invalid_buffer_size(expected_size, data.len()));
        }

        validate_finite_f32_bytes(self.layout, data, self.width as usize, rows, stride_bytes)?;

        match &mut self.inner {
            BytesEncoderInner::Standard(s) => {
                if stride_bytes == min_stride {
                    // Streaming path, packed data — direct push.
                    s.push_rows_with_stop(&data[..rows * min_stride], rows, &stop)?;
                } else {
                    // Streaming path, strided data — row by row.
                    for row in 0..rows {
                        stop.check()?;

                        let src_start = row * stride_bytes;
                        let src_end = src_start + min_stride;
                        s.push_row_with_stop(&data[src_start..src_end], &stop)?;
                    }
                }
            }
            BytesEncoderInner::FourComponent(c) => {
                if stride_bytes == min_stride {
                    c.push_rows(&data[..rows * min_stride], rows, &stop)?;
                } else {
                    for row in 0..rows {
                        stop.check()?;
                        let src_start = row * stride_bytes;
                        let src_end = src_start + min_stride;
                        c.push_rows(&data[src_start..src_end], 1, &stop)?;
                    }
                }
            }
        }

        Ok(())
    }

    /// Push contiguous (packed) data.
    ///
    /// Stride is assumed to be `width * bytes_per_pixel`.
    /// Rows inferred from `data.len() / (width * bytes_per_pixel)`.
    pub fn push_packed(&mut self, data: &[u8], stop: impl Stop) -> Result<()> {
        let bpp = self.layout.bytes_per_pixel();
        let row_bytes = self.width as usize * bpp;

        if row_bytes == 0 {
            return Err(Error::invalid_dimensions(
                self.width,
                self.height,
                "row size is zero",
            ));
        }

        let rows = data.len() / row_bytes;
        if rows == 0 && !data.is_empty() {
            return Err(Error::invalid_buffer_size(row_bytes, data.len()));
        }

        // Apply pre-blur if configured and layout is compatible
        if self.config.pre_blur > 0.0 {
            let w = self.width as usize;
            let h = rows;
            if self.layout == PixelLayout::Rgb8Srgb {
                let blurred = crate::blur::gaussian_blur_rgb(data, w, h, self.config.pre_blur);
                return self.push(&blurred, rows, row_bytes, stop);
            }
        }

        self.push(data, rows, row_bytes, stop)
    }

    // === Status ===

    /// Get image width.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Get image height.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Get number of rows pushed so far.
    #[must_use]
    pub fn rows_pushed(&self) -> u32 {
        match &self.inner {
            BytesEncoderInner::Standard(s) => s.rows_pushed() as u32,
            BytesEncoderInner::FourComponent(c) => c.rows_pushed() as u32,
        }
    }

    /// Get number of rows remaining.
    #[must_use]
    pub fn rows_remaining(&self) -> u32 {
        self.height - self.rows_pushed()
    }

    /// Get allocation statistics from the strip processor.
    ///
    /// This tracks all major allocations made during encoding setup.
    #[must_use]
    pub fn encode_stats(&self) -> &crate::foundation::alloc::EncodeStats {
        match &self.inner {
            BytesEncoderInner::Standard(s) => s.encode_stats(),
            BytesEncoderInner::FourComponent(c) => c.encode_stats(),
        }
    }

    /// Get the pixel layout.
    #[must_use]
    pub fn layout(&self) -> PixelLayout {
        self.layout
    }

    /// Install an internal per-iMCU AQ controller for research instrumentation.
    #[allow(dead_code)] // Research instrumentation is not part of the normal encoder path.
    pub(crate) fn set_aq_controller(
        &mut self,
        ctrl: Option<Box<dyn super::aq_controller::AqController>>,
    ) {
        if let BytesEncoderInner::Standard(s) = &mut self.inner {
            s.set_aq_controller(ctrl);
        }
    }

    /// Start an unstable per-block capture before pushing any rows.
    /// The returned handle owns the data after this encoder is finished.
    #[cfg(feature = "__diagnostics")]
    pub fn capture_diagnostics(&mut self) -> Result<super::diagnostics::DiagnosticsHandle> {
        if self.rows_pushed() != 0 {
            return Err(Error::invalid_state(
                "diagnostics must be enabled before the first row",
            ));
        }
        match &mut self.inner {
            BytesEncoderInner::Standard(s) => s.capture_diagnostics(),
            BytesEncoderInner::FourComponent(_) => Err(Error::unsupported_feature(
                "per-block diagnostics are not supported for 4-component CMYK/YCCK encoding",
            )),
        }
    }

    // === Finish ===

    /// Enable raw DCT retention on the inner strip processor for patch RDO.
    pub(crate) fn enable_raw_dct_retention(&mut self) -> Result<()> {
        match &mut self.inner {
            BytesEncoderInner::Standard(s) => s.enable_raw_dct_retention(),
            BytesEncoderInner::FourComponent(_) => Err(Error::unsupported_feature(
                "patch RDO is not supported for 4-component CMYK/YCCK encoding",
            )),
        }
    }

    /// Finalize pushed strips into an editable block-level RDO state.
    pub(crate) fn finalize_for_patch_rdo(self, stop: impl Stop) -> Result<PreparedBytesRdo> {
        match self.inner {
            BytesEncoderInner::Standard(s) => {
                debug_assert_eq!(s.rows_pushed() as u32, self.height);
                let state = s.finalize_for_patch_rdo(stop)?;
                Ok(PreparedBytesRdo {
                    config: self.config,
                    output: self.output,
                    state,
                })
            }
            BytesEncoderInner::FourComponent(_) => Err(Error::unsupported_feature(
                "patch RDO is not supported for 4-component CMYK/YCCK encoding",
            )),
        }
    }

    /// Serialize an edited [`PreparedBytesRdo`] state into a complete JPEG bitstream
    /// with all configured metadata segments and ICC profiles applied.
    pub(crate) fn finish_from_rdo_state(
        mut prepared: PreparedBytesRdo,
        output: &mut Vec<u8>,
        stop: impl Stop,
    ) -> Result<()> {
        prepared.state.strip_output.drop_raw_dct();
        StreamingEncoder::build_jpeg_from_blocks_into(
            &prepared.state.config,
            &prepared.state.y_quant,
            &prepared.state.cb_quant,
            &prepared.state.cr_quant,
            prepared.state.width,
            prepared.state.height,
            prepared.state.strip_output,
            prepared.state.cached_scans.as_deref(),
            output,
            stop,
        )?;
        prepared.output.apply(&mut prepared.config, output)
    }

    /// Emit a JPEG snapshot from a borrowed [`PreparedBytesRdo`] without consuming it
    /// (used to record exact baseline size and fallback bytes before patch RDO mutates blocks).
    pub(crate) fn serialize_rdo_snapshot(
        prepared: &PreparedBytesRdo,
        output: &mut Vec<u8>,
        stop: impl Stop,
    ) -> Result<()> {
        let snap = crate::encode::strip::StripProcessorOutput {
            y_blocks: prepared.state.strip_output.y_blocks.clone(),
            cb_blocks: prepared.state.strip_output.cb_blocks.clone(),
            cr_blocks: prepared.state.strip_output.cr_blocks.clone(),
            aq_strengths: Vec::new(),
            stats: Default::default(),
            y_dc_raw: Vec::new(),
            cb_dc_raw: Vec::new(),
            cr_dc_raw: Vec::new(),
            y_raw_dct: Vec::new(),
            cb_raw_dct: Vec::new(),
            cr_raw_dct: Vec::new(),
        };
        let mut cfg = prepared.config.clone();
        let mut out_plan = prepared.output.clone();
        StreamingEncoder::build_jpeg_from_blocks_into(
            &prepared.state.config,
            &prepared.state.y_quant,
            &prepared.state.cb_quant,
            &prepared.state.cr_quant,
            prepared.state.width,
            prepared.state.height,
            snap,
            prepared.state.cached_scans.as_deref(),
            output,
            stop,
        )?;
        out_plan.apply(&mut cfg, output)
    }

    /// Finish encoding, return JPEG bytes.
    ///
    pub fn finish(self) -> Result<Vec<u8>> {
        let mut output = Vec::new();
        self.finish_into(&mut output)?;
        Ok(output)
    }

    /// Finish encoding, writing directly to the provided buffer.
    ///
    /// This is the most efficient way to complete encoding as it avoids
    /// intermediate allocations. The buffer is cleared before writing.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let mut output = Vec::new();
    /// encoder.finish_into(&mut output)?;
    /// // output now contains the JPEG data
    /// ```
    pub fn finish_into(self, output: &mut Vec<u8>) -> Result<()> {
        let rows_pushed = self.rows_pushed();
        if rows_pushed != self.height {
            return Err(Error::incomplete_image(self.height, rows_pushed));
        }

        match self.inner {
            BytesEncoderInner::Standard(s) => self.output.finish(*s, self.config, output),
            BytesEncoderInner::FourComponent(c) => {
                self.output.finish_four_component(*c, self.config, output)
            }
        }
    }

    /// Whether this encode can hand out bytes before `finish`: stream-through
    /// mode (fixed or custom Huffman tables, sequential, not XYB or RGB),
    /// no output size limit, no target-quality loop, and no MPF index (which records the primary
    /// image's length).
    #[cfg(feature = "zencodec")]
    pub(crate) fn can_stream_output(&self) -> bool {
        let is_streaming = match &self.inner {
            BytesEncoderInner::Standard(s) => s.is_streaming(),
            BytesEncoderInner::FourComponent(_) => false,
        };
        is_streaming
            && self.output.max_output.is_none()
            && !self
                .config
                .segments
                .as_ref()
                .is_some_and(|s| s.has_mpf_images())
    }

    /// Write the header, metadata included, and make it and every later
    /// byte available through [`pending_output`](Self::pending_output) as
    /// rows are encoded. Call before the first row, only when
    /// [`can_stream_output`](Self::can_stream_output). The bytes handed out
    /// plus `finish`'s return equal what `finish` alone would return.
    #[cfg(feature = "zencodec")]
    pub(crate) fn start_output(&mut self) -> Result<()> {
        let can_stream = self.can_stream_output();
        let BytesEncoderInner::Standard(s) = &mut self.inner else {
            return Err(Error::invalid_state(
                "this configuration cannot stream its output",
            ));
        };
        if !can_stream {
            return Err(Error::invalid_state(
                "this configuration cannot stream its output",
            ));
        }
        let mut header = s.take_header()?;
        self.output.apply(&mut self.config, &mut header)?;
        // The record is in the streamed header now; `finish_into` must not add a second.
        self.config.encode_record = false;
        s.start_output(header)
    }

    /// Bytes ready to send after [`start_output`](Self::start_output).
    #[cfg(feature = "zencodec")]
    pub(crate) fn pending_output(&self) -> &[u8] {
        match &self.inner {
            BytesEncoderInner::Standard(s) => s.pending_output(),
            BytesEncoderInner::FourComponent(_) => &[],
        }
    }

    /// Mark the first `n` pending bytes as sent.
    #[cfg(feature = "zencodec")]
    pub(crate) fn consume_output(&mut self, n: usize) {
        if let BytesEncoderInner::Standard(s) = &mut self.inner {
            s.consume_output(n);
        }
    }

    /// Hand the pending bytes to `into`; see the streaming encoder's
    /// `take_output`.
    #[cfg(feature = "zencodec")]
    pub(crate) fn take_output(&mut self, into: &mut Vec<u8>) {
        if let BytesEncoderInner::Standard(s) = &mut self.inner {
            s.take_output(into);
        }
    }

    /// The most pushed rows whose bytes are not yet pending, once output
    /// streams.
    #[cfg(all(test, feature = "zencodec"))]
    pub(crate) fn output_lag_rows(&self) -> u32 {
        match &self.inner {
            BytesEncoderInner::Standard(s) => s.output_lag_rows(),
            BytesEncoderInner::FourComponent(_) => 0,
        }
    }

    /// Finish encoding and return both JPEG bytes and Huffman frequency counts.
    ///
    /// The frequency counts can be aggregated across multiple images to build
    /// general-purpose trained Huffman tables. Works with both sequential and progressive
    /// mode. For sequential with `optimize_huffman`, the counts come from the
    /// optimization pass at no extra cost.
    ///
    /// Returns `None` for counts if streaming-through mode was used (no buffered
    /// blocks to count from).
    pub fn finish_with_huffman_frequencies(
        mut self,
    ) -> Result<(
        Vec<u8>,
        Option<Box<super::blocks::HuffmanSymbolFrequencies>>,
    )> {
        let rows_pushed = self.rows_pushed();
        if rows_pushed != self.height {
            return Err(Error::incomplete_image(self.height, rows_pushed));
        }
        let (mut data, frequencies) = match self.inner {
            BytesEncoderInner::Standard(s) => s.finish_with_huffman_frequencies()?,
            BytesEncoderInner::FourComponent(c) => {
                let mut data = Vec::new();
                c.finish_into(&mut data, &enough::Unstoppable)?;
                (data, None)
            }
        };
        self.output.apply(&mut self.config, &mut data)?;
        Ok((data, frequencies))
    }

    /// Finish encoding to Write destination.
    pub fn finish_to<W: Write>(self, mut output: W) -> Result<W> {
        let mut jpeg = Vec::new();
        self.finish_into(&mut jpeg)?;
        output.write_all(&jpeg)?;
        Ok(output)
    }
}

/// ICC profile signature for APP2 marker.
const ICC_PROFILE_SIGNATURE: &[u8; 12] = b"ICC_PROFILE\0";

/// Marker and length bytes, ICC signature, and the two chunk counters.
const ICC_APP2_OVERHEAD: usize = 4 + ICC_PROFILE_SIGNATURE.len() + 2;

/// Serialized length of the APP2 chunks, including framing.
pub(crate) fn icc_marker_len(payload_len: usize) -> Result<usize> {
    let chunks = payload_len.div_ceil(MAX_ICC_BYTES_PER_MARKER);
    if chunks > u8::MAX as usize {
        return Err(Error::invalid_config(
            "ICC profile exceeds 255 APP2 chunks".into(),
        ));
    }
    // With at most 255 chunks, the framed size is bounded by 16,711,935
    // bytes, which fits usize on every supported target.
    Ok(payload_len + chunks * ICC_APP2_OVERHEAD)
}

/// Find the position to insert ICC markers (after SOI and APP0/APP1).
fn find_icc_insert_position(jpeg: &[u8]) -> usize {
    // Start after SOI marker (2 bytes)
    let mut pos = 2;

    // Skip any existing APP0 (JFIF) and APP1 (EXIF) markers
    while pos + 4 <= jpeg.len() {
        if jpeg[pos] != 0xFF {
            break;
        }

        let marker = jpeg[pos + 1];
        // APP0 = 0xE0, APP1 = 0xE1
        if marker == 0xE0 || marker == 0xE1 {
            // Get segment length (big-endian, includes length bytes)
            let length = ((jpeg[pos + 2] as usize) << 8) | (jpeg[pos + 3] as usize);
            pos += 2 + length;
        } else {
            break;
        }
    }

    pos
}

/// Build ICC profile APP2 marker segments with proper chunking.
fn build_icc_markers(icc_data: &[u8]) -> Result<Vec<u8>> {
    let framed_len = icc_marker_len(icc_data.len())?;
    let num_chunks = icc_data.len().div_ceil(MAX_ICC_BYTES_PER_MARKER);
    let mut markers = Vec::new();
    markers
        .try_reserve_exact(framed_len)
        .map_err(|_| Error::allocation_failed(framed_len, "ICC APP2 markers"))?;

    let mut offset = 0;
    for chunk_num in 0..num_chunks {
        let chunk_size = (icc_data.len() - offset).min(MAX_ICC_BYTES_PER_MARKER);

        // APP2 marker
        markers.push(0xFF);
        markers.push(0xE2); // APP2

        // Length: 2 (length field) + 12 (signature) + 2 (chunk info) + data
        let segment_length = 2 + 12 + 2 + chunk_size;
        markers.push((segment_length >> 8) as u8);
        markers.push(segment_length as u8);

        // ICC_PROFILE signature
        markers.extend_from_slice(ICC_PROFILE_SIGNATURE);

        // Chunk number (1-based) and total chunks
        markers.push((chunk_num + 1) as u8);
        markers.push(num_chunks as u8);

        // ICC data chunk
        markers.extend_from_slice(&icc_data[offset..offset + chunk_size]);

        offset += chunk_size;
    }

    Ok(markers)
}

/// Maximum EXIF data bytes per APP1 marker segment.
/// APP1 max length is 65535, minus 2 (length) - 6 (signature) = 65527.
const MAX_EXIF_BYTES: usize = 65527;

#[cfg(not(feature = "metadata"))]
fn inject_record_inplace(_jpeg: &mut Vec<u8>, _payload: Option<&[u8]>) {}

/// Insert the APP15 `ZENJ` record (zenjpeg#189) after every other APPn,
/// just before the first DQT.
#[cfg(feature = "metadata")]
fn inject_record_inplace(jpeg: &mut Vec<u8>, payload: Option<&[u8]>) {
    let Some(payload) = payload else { return };
    let at = crate::detect::record::record_insert_position(jpeg);
    let len = payload.len() + 2;
    let mut seg = Vec::with_capacity(len + 2);
    seg.extend_from_slice(&[
        0xFF,
        crate::detect::record::MARKER_APP15,
        (len >> 8) as u8,
        len as u8,
    ]);
    seg.extend_from_slice(payload);
    jpeg.splice(at..at, seg);
}

// In-place metadata injection functions (for finish_into)
// These use Vec::splice to avoid creating new Vecs
// ============================================================================

/// Inject ICC profile into a JPEG in-place using splice.
fn inject_icc_profile_inplace(jpeg: &mut Vec<u8>, icc_data: &[u8]) -> Result<()> {
    let insert_pos = find_icc_insert_position(jpeg);
    let icc_markers = build_icc_markers(icc_data)?;
    // Reserve the destination while its exact-size marker buffer is live.
    // Splice can then move the scan suffix without geometrically growing it.
    let output_len = jpeg.len().saturating_add(icc_markers.len());
    jpeg.try_reserve_exact(icc_markers.len())
        .map_err(|_| Error::allocation_failed(output_len, "JPEG with ICC APP2 markers"))?;
    jpeg.splice(insert_pos..insert_pos, icc_markers);
    Ok(())
}

/// Drop the caller-supplied segments that would contradict the colour model
/// this encode writes, however they were added (`EncoderSegments::set_jfif`,
/// `set_printer_dpi`, `add_segment`, or preserved `DecodedExtras`):
///
/// - A JFIF APP0 (payload starting with `JFIF`) unless the output is YCbCr or
///   gray. JFIF means YCbCr to libjpeg-turbo, jpegli and zenjpeg, and
///   libjpeg-turbo's `jpeg_set_colorspace` writes it only for gray and YCbCr.
///   The JFIF density goes with it.
/// - Every Adobe APP14 (payload starting with `Adobe`). For YCbCr and gray
///   output libjpeg-turbo writes no Adobe segment, and a caller's transform 0
///   (any Adobe-RGB source, or zenjpeg's own RGB output, re-encoded with
///   preserved extras) would make the YCbCr data decode as RGB. For RGB and
///   XYB output the encoder writes its own APP14 (transform 0), so a caller's
///   copy is a duplicate whose transform may disagree.
/// - For XYB output, every ICC chunk: XYB writes its own profile.
fn drop_caller_colour_signals(
    segments: super::extras::EncoderSegments,
    mode: super::encoder_types::ColorMode,
) -> super::extras::EncoderSegments {
    let allows_jfif = mode.allows_jfif();
    let self_icc = matches!(
        mode,
        super::encoder_types::ColorMode::Xyb { .. } | super::encoder_types::ColorMode::QYbr { .. }
    );
    segments.remove_where(|s| {
        (s.marker == 0xE0 && s.data.starts_with(b"JFIF") && !allows_jfif)
            || (s.marker == 0xEE && s.data.starts_with(b"Adobe"))
            || (self_icc && s.segment_type == crate::decode::SegmentType::Icc)
    })
}

/// Metadata is normalized once, before encoding. Only an ICC profile without
/// an MPF directory uses the direct, fallible APP2 writer. MPF needs every
/// marker in the segment list when computing its image offsets.
#[derive(Clone)]
pub(crate) struct OutputPlan {
    direct_icc: Option<Vec<u8>>,
    pub(super) max_output: Option<u64>,
}

impl OutputPlan {
    pub(super) fn new(
        config: &mut EncoderConfig,
        exif: Option<super::exif::Exif>,
        xmp: Option<&[u8]>,
        icc: Option<Vec<u8>>,
        max_output: Option<u64>,
    ) -> Result<Self> {
        validate_metadata(config, exif.as_ref())?;
        let mode = config.color_mode;
        let mut segments = drop_caller_colour_signals(
            config
                .segments
                .take()
                .map(alloc::sync::Arc::unwrap_or_clone)
                .unwrap_or_default(),
            mode,
        );
        // Empty request fields leave inherited markers intact.
        if let Some(data) = exif.and_then(|value| value.to_bytes())
            && !data.is_empty()
        {
            segments.set_exif_mut(data);
        }
        if let Some(data) = xmp
            && !data.is_empty()
        {
            segments = segments.set_xmp(
                core::str::from_utf8(data)
                    .map_err(|_| Error::invalid_config("XMP must be UTF-8".into()))?,
            );
        }
        let mut direct_icc = None;
        if let Some(profile) = icc
            && !profile.is_empty()
            && !matches!(
                mode,
                super::encoder_types::ColorMode::Xyb { .. }
                    | super::encoder_types::ColorMode::QYbr { .. }
            )
        {
            icc_marker_len(profile.len())?;
            if segments.has_mpf_images() {
                segments = segments.set_icc(profile);
            } else {
                segments = segments.remove_icc();
                direct_icc = Some(profile);
            }
        }
        if !segments.is_empty() {
            config.segments = Some(alloc::sync::Arc::new(segments));
        }
        Ok(Self {
            direct_icc,
            max_output,
        })
    }

    fn apply(&mut self, config: &mut EncoderConfig, output: &mut Vec<u8>) -> Result<()> {
        let record = config.record_payload(output);
        inject_record_inplace(output, record.as_deref());
        if let Some(segments) = config.segments.take() {
            *output = inject_encoder_segments(core::mem::take(output), &segments);
        }
        if let Some(profile) = self.direct_icc.take() {
            inject_icc_profile_inplace(output, &profile)?;
        }
        let actual = output.len() as u64;
        if let Some(max) = self.max_output
            && actual > max
        {
            return Err(Error::resource_limit_exceeded(
                zencodec::errors::LimitKind::OutputSize,
                actual,
                max,
            ));
        }
        Ok(())
    }

    fn finish(
        mut self,
        inner: StreamingEncoder,
        mut config: EncoderConfig,
        output: &mut Vec<u8>,
    ) -> Result<()> {
        let mut staged = Vec::new();
        let dest = if self.max_output.is_some() {
            &mut staged
        } else {
            &mut *output
        };
        inner.finish_into(dest)?;
        self.apply(&mut config, dest)?;
        if self.max_output.is_some() {
            *output = staged;
        }
        Ok(())
    }

    fn finish_four_component(
        mut self,
        inner: super::cmyk::FourComponentEncoder,
        mut config: EncoderConfig,
        output: &mut Vec<u8>,
    ) -> Result<()> {
        let mut staged = Vec::new();
        let dest = if self.max_output.is_some() {
            &mut staged
        } else {
            &mut *output
        };
        inner.finish_into(dest, &enough::Unstoppable)?;
        self.apply(&mut config, dest)?;
        if self.max_output.is_some() {
            *output = staged;
        }
        Ok(())
    }
}

/// Marker trait for supported rgb crate pixel types.
pub trait Pixel: Copy + 'static + bytemuck::Pod {
    /// Equivalent PixelLayout for this type.
    const LAYOUT: PixelLayout;
}

// Implement Pixel for rgb crate types
impl Pixel for rgb::RGB<u8> {
    const LAYOUT: PixelLayout = PixelLayout::Rgb8Srgb;
}
impl Pixel for rgb::RGBA<u8> {
    const LAYOUT: PixelLayout = PixelLayout::Rgba8Srgb;
}
impl Pixel for rgb::Bgr<u8> {
    const LAYOUT: PixelLayout = PixelLayout::Bgr8Srgb;
}
impl Pixel for rgb::Bgra<u8> {
    const LAYOUT: PixelLayout = PixelLayout::Bgra8Srgb;
}
impl Pixel for rgb::Gray<u8> {
    const LAYOUT: PixelLayout = PixelLayout::Gray8Srgb;
}

impl Pixel for rgb::RGB<u16> {
    const LAYOUT: PixelLayout = PixelLayout::Rgb16Linear;
}
impl Pixel for rgb::RGBA<u16> {
    const LAYOUT: PixelLayout = PixelLayout::Rgba16Linear;
}
impl Pixel for rgb::Gray<u16> {
    const LAYOUT: PixelLayout = PixelLayout::Gray16Linear;
}

impl Pixel for rgb::RGB<f32> {
    const LAYOUT: PixelLayout = PixelLayout::RgbF32Linear;
}
impl Pixel for rgb::RGBA<f32> {
    const LAYOUT: PixelLayout = PixelLayout::RgbaF32Linear;
}
impl Pixel for rgb::Gray<f32> {
    const LAYOUT: PixelLayout = PixelLayout::GrayF32Linear;
}

/// Encoder for rgb crate pixel types.
///
/// Type parameter P determines pixel layout at compile time.
/// For RGBA/BGRA types, 4th channel is ignored.
pub struct RgbEncoder<P: Pixel> {
    inner: BytesEncoder,
    _marker: PhantomData<P>,
}

impl<P: Pixel> RgbEncoder<P> {
    pub(crate) fn new(
        config: EncoderConfig,
        width: u32,
        height: u32,
        output: OutputPlan,
    ) -> Result<Self> {
        let inner = BytesEncoder::new(config, width, height, P::LAYOUT, output)?;
        Ok(Self {
            inner,
            _marker: PhantomData,
        })
    }

    /// Push rows with explicit stride (in pixels).
    ///
    /// - `data`: Pixel slice
    /// - `rows`: Number of scanlines to push
    /// - `stride`: Pixels per row in buffer (>= width)
    /// - `stop`: Cancellation token
    pub fn push(&mut self, data: &[P], rows: usize, stride: usize, stop: impl Stop) -> Result<()> {
        let stride_bytes = stride * core::mem::size_of::<P>();
        let bytes = bytemuck::cast_slice(data);
        self.inner.push(bytes, rows, stride_bytes, stop)
    }

    /// Push contiguous (packed) data.
    ///
    /// Stride assumed to be `width`. Rows inferred from `data.len() / width`.
    pub fn push_packed(&mut self, data: &[P], stop: impl Stop) -> Result<()> {
        let bytes = bytemuck::cast_slice(data);
        self.inner.push_packed(bytes, stop)
    }

    // === Status ===

    /// Get image width.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.inner.width()
    }

    /// Get image height.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.inner.height()
    }

    /// Get number of rows pushed so far.
    #[must_use]
    pub fn rows_pushed(&self) -> u32 {
        self.inner.rows_pushed()
    }

    /// Get number of rows remaining.
    #[must_use]
    pub fn rows_remaining(&self) -> u32 {
        self.inner.rows_remaining()
    }

    /// Get allocation statistics from the strip processor.
    ///
    /// This tracks all major allocations made during encoding setup.
    #[must_use]
    pub fn encode_stats(&self) -> &crate::foundation::alloc::EncodeStats {
        self.inner.encode_stats()
    }

    /// Start an unstable per-block capture before pushing any rows.
    #[cfg(feature = "__diagnostics")]
    pub fn capture_diagnostics(&mut self) -> Result<super::diagnostics::DiagnosticsHandle> {
        self.inner.capture_diagnostics()
    }

    // === Finish ===

    /// Finish encoding, return JPEG bytes.
    pub fn finish(self) -> Result<Vec<u8>> {
        self.inner.finish()
    }

    /// Finish encoding, writing directly to the provided buffer.
    ///
    /// This is the most efficient way to complete encoding as it avoids
    /// intermediate allocations. The buffer is cleared before writing.
    pub fn finish_into(self, output: &mut Vec<u8>) -> Result<()> {
        self.inner.finish_into(output)
    }

    /// Finish encoding to Write destination.
    pub fn finish_to<W: Write>(self, output: W) -> Result<W> {
        self.inner.finish_to(output)
    }
}

/// Encoder for planar f32 YCbCr input.
///
/// Use with `ColorMode::YCbCr` to skip RGB conversion. Supply full-range
/// BT.601 JPEG values derived from nonlinear RGB. Center **all three** planes
/// by subtracting 128 from unsigned 8-bit code values. Neutral mid-gray is
/// `(0.0, 0.0, 0.0)`. Keep fractional precision in each sample.
///
/// # Streaming
///
/// Data can be pushed in any row count - the encoder buffers partial strips
/// internally and flushes when a complete strip is accumulated.
pub struct YCbCrPlanarEncoder {
    config: EncoderConfig,
    /// Image width
    width: u32,
    /// Image height
    height: u32,
    /// Chroma subsampling configuration
    subsampling: super::encoder_types::ChromaSubsampling,
    /// Strip height for MCU alignment (8 for 4:4:4, 16 for 4:2:0)
    strip_height: usize,
    /// Total rows received so far
    total_rows_pushed: usize,
    /// Y plane buffer (accumulates until strip_height rows)
    y_buffer: Vec<f32>,
    /// Cb plane buffer
    cb_buffer: Vec<f32>,
    /// Cr plane buffer
    cr_buffer: Vec<f32>,
    /// Number of rows currently buffered
    buffered_rows: usize,
    /// Whether pending chroma uses the subsampled row layout.
    buffered_subsampled: bool,
    /// Inner streaming encoder (handles actual encoding)
    inner: StreamingEncoder,
    output: OutputPlan,
}

impl YCbCrPlanarEncoder {
    pub(crate) fn new(
        config: EncoderConfig,
        width: u32,
        height: u32,
        output: OutputPlan,
    ) -> Result<Self> {
        // Validate dimensions
        if width == 0 || height == 0 {
            return Err(Error::invalid_dimensions(
                width,
                height,
                "dimensions cannot be zero",
            ));
        }

        // Check for overflow
        let pixel_count = (width as u64) * (height as u64);
        if pixel_count > u32::MAX as u64 {
            return Err(Error::invalid_dimensions(
                width,
                height,
                "dimensions too large",
            ));
        }

        // Extract subsampling from color mode
        let subsampling = match config.color_mode {
            super::encoder_types::ColorMode::YCbCr { subsampling } => subsampling,
            _ => {
                return Err(Error::invalid_config(
                    "YCbCrPlanarEncoder requires YCbCr color mode".into(),
                ));
            }
        };

        // Build the streaming encoder
        let inner = Self::build_streaming_encoder(&config, width, height)?;

        // Get strip height from inner encoder (8 for 4:4:4, 16 for 4:2:0)
        let strip_height = inner.strip_height();

        // Allocate buffers for one strip
        let width_usize = width as usize;
        let buffer_size = width_usize * strip_height;

        Ok(Self {
            config,
            width,
            height,
            subsampling,
            strip_height,
            total_rows_pushed: 0,
            y_buffer: crate::foundation::alloc::try_alloc_vec(buffer_size, "planar encoder strip")?,
            cb_buffer: crate::foundation::alloc::try_alloc_vec(
                buffer_size,
                "planar encoder strip",
            )?,
            cr_buffer: crate::foundation::alloc::try_alloc_vec(
                buffer_size,
                "planar encoder strip",
            )?,
            buffered_rows: 0,
            buffered_subsampled: false,
            inner,
            output,
        })
    }

    /// Build a StreamingEncoder from v2 config for YCbCr planar input.
    fn build_streaming_encoder(
        config: &EncoderConfig,
        width: u32,
        height: u32,
    ) -> Result<StreamingEncoder> {
        use crate::types::PixelFormat;

        let subsampling = match config.color_mode {
            super::encoder_types::ColorMode::YCbCr { subsampling } => subsampling.into(),
            _ => crate::types::Subsampling::S444,
        };

        // Use RGB pixel format - the streaming encoder will accept YCbCr data
        // via push_ycbcr_strip_f32, but needs a pixel format for buffer sizing
        let builder = StreamingEncoder::new(width, height).pixel_format(PixelFormat::Rgb); // Buffer sizing only

        // NOTE: the shared config applies `.trellis()` here where the old
        // planar-specific bridge did not; the planar encoder previously
        // silently ignored a configured trellis, which was itself a bug
        // (config said trellis, output was non-trellis).
        BytesEncoder::apply_common_builder_config(builder, config, width, height, subsampling)?
            .start()
    }

    /// Push full-resolution planes. Encoder subsamples chroma as needed.
    ///
    /// All three planes must be at full luma resolution (width × rows).
    /// The encoder will perform chroma subsampling according to the configured
    /// `ChromaSubsampling` mode.
    ///
    /// Data can be pushed in any amount - the encoder buffers partial strips
    /// internally and flushes when a complete strip is accumulated.
    /// Switch to `push_subsampled()` only at a complete-strip boundary;
    /// a switch while rows are buffered is rejected without consuming input.
    ///
    /// # Arguments
    /// - `planes`: Y, Cb, Cr plane data with per-plane strides
    /// - `rows`: Number of luma rows to push
    /// - `stop`: Cancellation token (use `Unstoppable` if not needed)
    ///
    /// Y, Cb and Cr are all centered (nominally −128 to 127).
    pub fn push(&mut self, planes: &YCbCrPlanes<'_>, rows: usize, stop: impl Stop) -> Result<()> {
        self.push_planar(planes, rows, false, stop)
    }

    /// Flush exactly one complete strip, or the image's final partial strip.
    fn flush_buffer(&mut self) -> Result<()> {
        if self.buffered_rows == 0 {
            return Ok(());
        }
        let y_len = self.buffered_rows * self.width as usize;
        if self.buffered_subsampled {
            let cw = (self.width as usize).div_ceil(self.subsampling.h_factor() as usize);
            let ch = self
                .buffered_rows
                .div_ceil(self.subsampling.v_factor() as usize);
            let strip_planes = YCbCrPlanes {
                y: &self.y_buffer[..y_len],
                y_stride: self.width as usize,
                cb: &self.cb_buffer[..cw * ch],
                cb_stride: cw,
                cr: &self.cr_buffer[..cw * ch],
                cr_stride: cw,
            };
            self.inner
                .push_ycbcr_strip_f32_subsampled(&strip_planes, self.buffered_rows)?;
        } else {
            self.inner.push_ycbcr_strip_f32(
                &self.y_buffer[..y_len],
                &self.cb_buffer[..y_len],
                &self.cr_buffer[..y_len],
                self.buffered_rows,
            )?;
        }
        self.buffered_rows = 0;
        Ok(())
    }

    /// Push with pre-subsampled chroma.
    ///
    /// Use this when your chroma planes are already at the target subsampled resolution.
    /// Y stays at full resolution. Center Y, Cb and Cr as for [`Self::push`].
    ///
    /// Any luma row count is accepted; partial strips are buffered internally.
    /// If the first luma row of this push is `y`, chroma starts at row
    /// `floor(y / v_factor)` of the original chroma planes. For 4:2:0/4:4:0,
    /// a push starting on an odd luma row repeats the shared first chroma row
    /// from the preceding push. Its values must match the buffered samples.
    /// Supply `ceil((y % v_factor + y_rows) / v_factor)` chroma rows.
    ///
    /// Full-resolution and pre-sampled input may alternate at complete-strip
    /// boundaries. Switching methods while a partial strip is buffered returns
    /// an error without consuming input. A zero-row push is a no-op.
    ///
    /// # Arguments
    /// - `planes`: Y at full resolution, Cb/Cr at subsampled resolution
    /// - `y_rows`: Number of luma rows to push
    /// - `stop`: Cancellation token
    ///
    /// # Chroma Dimensions
    /// The expected chroma dimensions depend on the subsampling mode:
    /// - 4:4:4 (None): cb/cr at full width × full height
    /// - 4:2:2 (HalfHorizontal): ceil(width/2) × full height
    /// - 4:2:0 (Quarter): ceil(width/2) × chroma rows as described above
    /// - 4:4:0 (HalfVertical): full width × chroma rows as described above
    pub fn push_subsampled(
        &mut self,
        planes: &YCbCrPlanes<'_>,
        y_rows: usize,
        stop: impl Stop,
    ) -> Result<()> {
        self.push_planar(planes, y_rows, true, stop)
    }

    /// Push all luma rows of a borrowed [`zenpixels::PlanarView`].
    ///
    /// Supply exactly three strided f32 planes in any order, with full-resolution Y
    /// and JPEG-centered Cb and Cr at the configured sampling. The view must have
    /// identity orientation, a BT.601 matrix and full range. Linear light is unsupported.
    /// The caller must center **all** samples, including Y, by subtracting 128 from
    /// unsigned JPEG codes. The encoder does no range conversion or ICC processing.
    ///
    /// The view must span the encoder width and start on a horizontal chroma
    /// boundary. Its vertical chroma phase must match [`Self::rows_pushed`].
    /// Crop the original view to retain the shared chroma row across odd splits.
    /// This borrows each plane directly for [`Self::push_subsampled`].
    pub fn push_subsampled_view(
        &mut self,
        view: &zenpixels::PlanarView<'_>,
        stop: impl Stop,
    ) -> Result<()> {
        use zenpixels::{
            ChromaSiting, MatrixCoefficients, Orientation, PlaneFormat, PlaneRole, SampleType,
            SignalRange,
        };

        let (h, v) = (self.subsampling.h_factor(), self.subsampling.v_factor());
        let (x, y) = view.crop_origin();
        if view.width() != self.width
            || !x.is_multiple_of(u32::from(h))
            || y % u32::from(v) != self.rows_pushed() % u32::from(v)
            || view.orientation() != Orientation::Identity
            || view
                .chroma_siting()
                .offset_in_luma_pixels_for_divisors(h, v)
                != ChromaSiting::Center.offset_in_luma_pixels_for_divisors(h, v)
        {
            return Err(Error::unsupported_feature(
                "YCbCr planes require the encoder width and centered JPEG sampling grid",
            ));
        }
        if view.matrix_coefficients() != Some(MatrixCoefficients::BT601)
            || view.effective_range() != Some(SignalRange::Full)
            || view
                .color()
                .and_then(|c| c.transfer())
                .is_some_and(|t| t.is_linear())
        {
            return Err(Error::unsupported_feature(
                "YCbCr planes require full-range nonlinear BT.601",
            ));
        }
        if view.planes().len() != 3 {
            return Err(Error::unsupported_feature(
                "YCbCr planes require exactly three components",
            ));
        }
        let plane =
            |role, dx, dy| {
                let format = PlaneFormat::new(role, SampleType::F32).with_subsampling(dx, dy);
                view.plane_by_role(role)
                .filter(|p| p.format() == format)
                .and_then(|p| p.as_strided_samples::<f32>().ok().flatten())
                .ok_or_else(|| Error::unsupported_feature(
                    "YCbCr planes require strided f32 Y, Cb and Cr with matching subsampling",
                ))
            };
        let (y, y_stride) = plane(PlaneRole::Y, 1, 1)?;
        let (cb, cb_stride) = plane(PlaneRole::Cb, h, v)?;
        let (cr, cr_stride) = plane(PlaneRole::Cr, h, v)?;
        let planes = YCbCrPlanes {
            y,
            y_stride,
            cb,
            cb_stride,
            cr,
            cr_stride,
        };
        self.push_subsampled(&planes, view.height() as usize, stop)
    }

    // Validate every plane before consuming rows, including the final visible
    // row without requiring unused stride padding after it.
    fn validate_plane(data: &[f32], width: usize, rows: usize, stride: usize) -> Result<()> {
        if stride < width {
            return Err(Error::stride_too_small(width as u32, stride));
        }
        let required = (rows - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(width))
            .ok_or_else(|| {
                Error::invalid_config("planar row layout exceeds addressable memory".into())
            })?;
        if data.len() < required {
            return Err(Error::invalid_buffer_size(required, data.len()));
        }
        for row in 0..rows {
            validate_finite_f32_slice(&data[row * stride..row * stride + width])?;
        }
        Ok(())
    }

    fn push_planar(
        &mut self,
        planes: &YCbCrPlanes<'_>,
        rows: usize,
        subsampled: bool,
        stop: impl Stop,
    ) -> Result<()> {
        stop.check()?;
        if rows > self.height as usize - self.total_rows_pushed {
            return Err(Error::too_many_rows(
                self.height,
                self.total_rows_pushed
                    .saturating_add(rows)
                    .min(u32::MAX as usize) as u32,
            ));
        }
        if rows == 0 {
            return Ok(());
        }
        if self.buffered_rows > 0 && self.buffered_subsampled != subsampled {
            return Err(Error::invalid_config(
                "cannot switch planar sampling while a partial strip is buffered".into(),
            ));
        }
        let width = self.width as usize;
        let (cw, vf) = if subsampled {
            (
                width.div_ceil(self.subsampling.h_factor() as usize),
                self.subsampling.v_factor() as usize,
            )
        } else {
            (width, 1)
        };
        let phase = self.total_rows_pushed % vf;
        let chroma_rows = (phase + rows).div_ceil(vf);
        Self::validate_plane(planes.y, width, rows, planes.y_stride)?;
        Self::validate_plane(planes.cb, cw, chroma_rows, planes.cb_stride)?;
        Self::validate_plane(planes.cr, cw, chroma_rows, planes.cr_stride)?;
        if phase != 0 {
            let first = (self.buffered_rows / vf) * cw;
            // Equal values or identical bits: a re-supplied row holding NaN matches.
            let same = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .all(|(x, y)| x == y || x.to_bits() == y.to_bits())
            };
            if !same(&self.cb_buffer[first..first + cw], &planes.cb[..cw])
                || !same(&self.cr_buffer[first..first + cw], &planes.cr[..cw])
            {
                return Err(Error::invalid_config(
                    "chroma row shared by adjacent pushes must match".into(),
                ));
            }
        }
        self.buffered_subsampled = subsampled;
        let contiguous =
            planes.y_stride == width && planes.cb_stride == cw && planes.cr_stride == cw;
        let mut src_row = 0;
        while src_row < rows {
            stop.check()?;
            let n = (rows - src_row).min(self.strip_height - self.buffered_rows);
            let cs = (phase + src_row) / vf;
            let ce = (phase + src_row + n).div_ceil(vf);
            let complete_strip = self.buffered_rows == 0
                && (n == self.strip_height || n == self.height as usize - self.total_rows_pushed);
            // Subsampled complete strips read caller strides directly without
            // copying; full-res complete strips take the direct path when packed.
            if complete_strip && subsampled {
                let strip_planes = YCbCrPlanes {
                    y: &planes.y[src_row * planes.y_stride..],
                    y_stride: planes.y_stride,
                    cb: &planes.cb[cs * planes.cb_stride..],
                    cb_stride: planes.cb_stride,
                    cr: &planes.cr[cs * planes.cr_stride..],
                    cr_stride: planes.cr_stride,
                };
                self.inner
                    .push_ycbcr_strip_f32_subsampled(&strip_planes, n)?;
                self.total_rows_pushed += n;
                src_row += n;
                continue;
            }
            if complete_strip && contiguous {
                let y = &planes.y[src_row * width..(src_row + n) * width];
                let cb = &planes.cb[cs * cw..ce * cw];
                let cr = &planes.cr[cs * cw..ce * cw];
                self.inner.push_ycbcr_strip_f32(y, cb, cr, n)?;
                self.total_rows_pushed += n;
                src_row += n;
                continue;
            }
            for i in 0..n {
                stop.check()?;
                let start = (src_row + i) * planes.y_stride;
                let dst = (self.buffered_rows + i) * width;
                self.y_buffer[dst..dst + width].copy_from_slice(&planes.y[start..start + width]);
            }
            let dst_c = self.buffered_rows / vf;
            for i in 0..ce - cs {
                stop.check()?;
                let cb_start = (cs + i) * planes.cb_stride;
                let cr_start = (cs + i) * planes.cr_stride;
                let dst = (dst_c + i) * cw;
                self.cb_buffer[dst..dst + cw].copy_from_slice(&planes.cb[cb_start..cb_start + cw]);
                self.cr_buffer[dst..dst + cw].copy_from_slice(&planes.cr[cr_start..cr_start + cw]);
            }
            self.buffered_rows += n;
            self.total_rows_pushed += n;
            src_row += n;
            if self.buffered_rows == self.strip_height
                || self.total_rows_pushed == self.height as usize
            {
                self.flush_buffer()?;
            }
        }
        Ok(())
    }

    // === Status ===

    /// Get image width.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Get image height.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Get number of rows pushed so far (including buffered rows).
    #[must_use]
    pub fn rows_pushed(&self) -> u32 {
        self.total_rows_pushed as u32
    }

    /// Get number of rows remaining.
    #[must_use]
    pub fn rows_remaining(&self) -> u32 {
        self.height - self.rows_pushed()
    }

    // === Finish ===

    /// Finish encoding, return JPEG bytes.
    pub fn finish(self) -> Result<Vec<u8>> {
        let mut output = Vec::new();
        self.finish_into(&mut output)?;
        Ok(output)
    }

    /// Finish encoding, writing directly to the provided buffer.
    ///
    /// This is the most efficient way to complete encoding as it avoids
    /// intermediate allocations. The buffer is cleared before writing.
    pub fn finish_into(mut self, output: &mut Vec<u8>) -> Result<()> {
        // Check if all rows were pushed
        if self.total_rows_pushed != self.height as usize {
            return Err(Error::incomplete_image(
                self.height,
                self.total_rows_pushed as u32,
            ));
        }

        // Flush any remaining buffered rows
        self.flush_buffer()?;

        self.output.finish(self.inner, self.config, output)
    }

    /// Finish encoding to Write destination.
    pub fn finish_to<W: Write>(self, mut output: W) -> Result<W> {
        let mut jpeg = Vec::new();
        self.finish_into(&mut jpeg)?;
        output.write_all(&jpeg)?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::ChromaSubsampling;
    use crate::error::ErrorKind;
    use enough::Unstoppable;
    use rgb::RGB;

    #[cfg(feature = "zencodec")]
    #[test]
    fn output_limit_prevents_early_header_delivery() {
        let cfg = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
            .progressive(false)
            .huffman(false);
        let plain = cfg
            .encode_from_bytes(16, 16, PixelLayout::Rgb8Srgb)
            .unwrap();
        assert!(plain.can_stream_output());
        let mut limited = cfg
            .request()
            .limits(crate::types::Limits::default().max_output(1))
            .encode_from_bytes(16, 16, PixelLayout::Rgb8Srgb)
            .unwrap();
        assert!(!limited.can_stream_output());
        assert!(limited.start_output().is_err());
        limited
            .push_packed(&[77; 16 * 16 * 3], Unstoppable)
            .unwrap();
        assert!(matches!(
            limited.finish().unwrap_err().kind(),
            ErrorKind::ResourceLimitExceeded {
                kind: zencodec::errors::LimitKind::OutputSize,
                ..
            }
        ));
    }

    #[test]
    fn test_bytes_encoder_basic() {
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let mut enc = config
            .encode_from_bytes(8, 8, PixelLayout::Rgb8Srgb)
            .unwrap();

        // Create 8x8 red image
        let pixels = [255u8, 0, 0].repeat(64);
        enc.push_packed(&pixels, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();
        assert!(!jpeg.is_empty());
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]); // JPEG SOI marker
    }

    #[test]
    fn test_rgb_encoder_basic() {
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let mut enc = config.encode_from_rgb::<RGB<u8>>(8, 8).unwrap();

        // Create 8x8 green image
        let pixels: Vec<RGB<u8>> = vec![RGB::new(0, 255, 0); 64];
        enc.push_packed(&pixels, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();
        assert!(!jpeg.is_empty());
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]); // JPEG SOI marker
    }

    #[test]
    fn test_stride_validation() {
        let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::None);
        let mut enc = config
            .encode_from_bytes(100, 10, PixelLayout::Rgb8Srgb)
            .unwrap();

        // Stride too small (less than width * 3)
        let result = enc.push(&[0u8; 100], 1, 100, Unstoppable);
        assert!(matches!(
            result.as_ref().map_err(|e| e.kind()),
            Err(ErrorKind::StrideTooSmall { .. })
        ));
    }

    #[test]
    fn test_too_many_rows() {
        let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::None);
        let mut enc = config
            .encode_from_bytes(8, 4, PixelLayout::Rgb8Srgb)
            .unwrap();

        let row_data = vec![0u8; 8 * 3];

        // Push all 4 rows
        for _ in 0..4 {
            enc.push_packed(&row_data, Unstoppable).unwrap();
        }

        // Try to push one more
        let result = enc.push_packed(&row_data, Unstoppable);
        assert!(matches!(
            result.as_ref().map_err(|e| e.kind()),
            Err(ErrorKind::TooManyRows { .. })
        ));
    }

    #[test]
    fn test_incomplete_image() {
        let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::None);
        let mut enc = config
            .encode_from_bytes(8, 8, PixelLayout::Rgb8Srgb)
            .unwrap();

        // Only push 4 rows
        let rows_data = vec![0u8; 8 * 3 * 4];
        enc.push_packed(&rows_data, Unstoppable).unwrap();

        // Try to finish
        let result = enc.finish();
        assert!(matches!(
            result.as_ref().map_err(|e| e.kind()),
            Err(ErrorKind::IncompleteImage { .. })
        ));
    }

    #[test]
    fn test_icc_profile_injection() {
        // Small fake ICC profile (just for testing structure)
        let fake_icc = vec![0u8; 1000];

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let mut enc = config
            .request()
            .icc_profile_owned(fake_icc.clone())
            .encode_from_bytes(8, 8, PixelLayout::Rgb8Srgb)
            .unwrap();

        let pixels = vec![128u8; 8 * 8 * 3];
        enc.push_packed(&pixels, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();

        // Verify JPEG structure
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]); // SOI

        // Find APP2 ICC profile marker
        let mut found_icc = false;
        let mut pos = 2;
        while pos + 4 < jpeg.len() {
            if jpeg[pos] == 0xFF && jpeg[pos + 1] == 0xE2 {
                // APP2 marker - check for ICC signature
                if jpeg.len() > pos + 16 && &jpeg[pos + 4..pos + 16] == b"ICC_PROFILE\0" {
                    found_icc = true;
                    // Verify chunk numbers
                    assert_eq!(jpeg[pos + 16], 1); // chunk 1
                    assert_eq!(jpeg[pos + 17], 1); // of 1 total
                    break;
                }
            }
            if jpeg[pos] == 0xFF && jpeg[pos + 1] != 0x00 && jpeg[pos + 1] != 0xFF {
                let len = ((jpeg[pos + 2] as usize) << 8) | (jpeg[pos + 3] as usize);
                pos += 2 + len;
            } else {
                pos += 1;
            }
        }
        assert!(found_icc, "ICC profile APP2 marker not found");
    }

    #[test]
    fn icc_marker_and_header_capacity_match_the_framed_length() {
        // The last chunk crosses a Vec growth boundary when grown by appending.
        let profile = vec![0x53; 8 * 1024 * 1024];
        let framed_len = profile.len() + 129 * 18;
        let markers = build_icc_markers(&profile).unwrap();
        assert_eq!(markers.len(), framed_len);
        assert_eq!(markers.capacity(), framed_len, "temporary APP2 allocation");

        let mut header = vec![0xff, 0xd8, 0xff, 0xd9];
        let header_len = header.len();
        inject_icc_profile_inplace(&mut header, &profile).unwrap();
        assert_eq!(
            header.capacity(),
            header_len + framed_len,
            "destination allocation"
        );
        assert_eq!(&header[2..2 + framed_len], &markers);
        assert_eq!(&header[2 + framed_len..], &[0xff, 0xd9]);
    }

    #[test]
    fn icc_framing_checks_the_chunk_counter_limit() {
        let limit = usize::from(u8::MAX) * MAX_ICC_BYTES_PER_MARKER;
        assert_eq!(
            icc_marker_len(limit).unwrap(),
            limit + usize::from(u8::MAX) * ICC_APP2_OVERHEAD
        );
        assert!(icc_marker_len(limit + 1).is_err());
    }

    #[test]
    fn test_icc_profile_chunking() {
        // Large ICC profile that requires multiple chunks
        let large_icc = vec![0xABu8; 100_000]; // > 65519 bytes

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let mut enc = config
            .request()
            .icc_profile_owned(large_icc)
            .encode_from_bytes(8, 8, PixelLayout::Rgb8Srgb)
            .unwrap();

        let pixels = vec![128u8; 8 * 8 * 3];
        enc.push_packed(&pixels, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();

        // Count APP2 ICC chunks
        let mut chunk_count = 0;
        let mut pos = 2;
        while pos + 4 < jpeg.len() {
            if jpeg[pos] == 0xFF
                && jpeg[pos + 1] == 0xE2
                && jpeg.len() > pos + 16
                && &jpeg[pos + 4..pos + 16] == b"ICC_PROFILE\0"
            {
                chunk_count += 1;
                let chunk_num = jpeg[pos + 16];
                let total_chunks = jpeg[pos + 17];
                assert_eq!(chunk_num as usize, chunk_count);
                assert_eq!(total_chunks, 2); // 100000 / 65519 = 2 chunks
            }
            if jpeg[pos] == 0xFF && jpeg[pos + 1] != 0x00 && jpeg[pos + 1] != 0xFF {
                let len = ((jpeg[pos + 2] as usize) << 8) | (jpeg[pos + 3] as usize);
                pos += 2 + len;
            } else {
                pos += 1;
            }
        }
        assert_eq!(chunk_count, 2, "Expected 2 ICC chunks for 100KB profile");
    }

    #[test]
    fn test_finish_into() {
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let mut enc = config.encode_from_rgb::<RGB<u8>>(8, 8).unwrap();

        let pixels: Vec<RGB<u8>> = vec![RGB::new(100, 150, 200); 64];
        enc.push_packed(&pixels, Unstoppable).unwrap();

        // Finish into provided buffer
        let mut output = Vec::new();
        enc.finish_into(&mut output).unwrap();

        assert!(!output.is_empty());
        assert_eq!(&output[0..2], &[0xFF, 0xD8]); // JPEG SOI marker
    }

    #[test]
    fn test_icc_roundtrip_extraction() {
        // Test that we can extract the same ICC profile we injected
        let original_icc: Vec<u8> = (0..=255).cycle().take(3000).collect();

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let mut enc = config
            .request()
            .icc_profile_owned(original_icc.clone())
            .encode_from_bytes(8, 8, PixelLayout::Rgb8Srgb)
            .unwrap();

        let pixels = vec![100u8; 8 * 8 * 3];
        enc.push_packed(&pixels, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();

        // Extract ICC profile using the existing extraction function
        let extracted = crate::color::icc::extract_icc_profile(&jpeg);
        assert!(extracted.is_some(), "Failed to extract ICC profile");
        assert_eq!(
            extracted.unwrap(),
            original_icc,
            "Extracted ICC doesn't match original"
        );
    }

    // =========================================================================
    // YCbCrPlanarEncoder tests
    // =========================================================================

    /// Helper: Convert RGB to YCbCr f32 using BT.601 coefficients.
    fn rgb_to_ycbcr_f32(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
        let r = r as f32;
        let g = g as f32;
        let b = b as f32;

        // BT.601 coefficients
        let y = 0.299 * r + 0.587 * g + 0.114 * b;
        let cb = -0.168736 * r - 0.331264 * g + 0.5 * b;
        let cr = 0.5 * r - 0.418688 * g - 0.081312 * b;

        (y, cb, cr)
    }

    #[test]
    fn test_ycbcr_planar_encoder_basic() {
        use crate::encode::YCbCrPlanes;

        let width = 8usize;
        let height = 8usize;

        // Create YCbCr data for a solid red image
        let mut y_plane = vec![0.0f32; width * height];
        let mut cb_plane = vec![0.0f32; width * height];
        let mut cr_plane = vec![0.0f32; width * height];

        for i in 0..(width * height) {
            let (y, cb, cr) = rgb_to_ycbcr_f32(255, 0, 0); // Red
            y_plane[i] = y;
            cb_plane[i] = cb;
            cr_plane[i] = cr;
        }

        let planes = YCbCrPlanes {
            y: &y_plane,
            y_stride: width,
            cb: &cb_plane,
            cb_stride: width,
            cr: &cr_plane,
            cr_stride: width,
        };

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let mut enc = config
            .encode_from_ycbcr_planar(width as u32, height as u32)
            .unwrap();

        enc.push(&planes, height, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();
        assert!(!jpeg.is_empty());
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]); // JPEG SOI marker
    }

    #[test]
    fn test_ycbcr_planar_encoder_gradient() {
        use crate::encode::YCbCrPlanes;

        let width = 64usize;
        let height = 64usize;

        // Create YCbCr data for a horizontal gradient (black to white)
        let mut y_plane = vec![0.0f32; width * height];
        let mut cb_plane = vec![0.0f32; width * height];
        let mut cr_plane = vec![0.0f32; width * height];

        for row in 0..height {
            for col in 0..width {
                let gray = (col * 255 / (width - 1)) as u8;
                let (y, cb, cr) = rgb_to_ycbcr_f32(gray, gray, gray);
                let idx = row * width + col;
                y_plane[idx] = y;
                cb_plane[idx] = cb;
                cr_plane[idx] = cr;
            }
        }

        let planes = YCbCrPlanes {
            y: &y_plane,
            y_stride: width,
            cb: &cb_plane,
            cb_stride: width,
            cr: &cr_plane,
            cr_stride: width,
        };

        // Test with 4:4:4 subsampling
        let config = EncoderConfig::ycbcr(90, ChromaSubsampling::None);
        let mut enc = config
            .encode_from_ycbcr_planar(width as u32, height as u32)
            .unwrap();

        enc.push(&planes, height, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();
        assert!(!jpeg.is_empty());
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn test_ycbcr_planar_encoder_strided_input() {
        use crate::encode::YCbCrPlanes;

        let width = 8usize;
        let height = 8usize;
        let stride = 16usize; // Larger stride than width

        // Create YCbCr data with padding (stride > width)
        let mut y_plane = vec![0.0f32; stride * height];
        let mut cb_plane = vec![0.0f32; stride * height];
        let mut cr_plane = vec![0.0f32; stride * height];

        for row in 0..height {
            for col in 0..width {
                let (y, cb, cr) = rgb_to_ycbcr_f32(0, 255, 0); // Green
                let idx = row * stride + col;
                y_plane[idx] = y;
                cb_plane[idx] = cb;
                cr_plane[idx] = cr;
            }
            // Rest of the row (padding) is zeros
        }

        let planes = YCbCrPlanes {
            y: &y_plane,
            y_stride: stride,
            cb: &cb_plane,
            cb_stride: stride,
            cr: &cr_plane,
            cr_stride: stride,
        };

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let mut enc = config
            .encode_from_ycbcr_planar(width as u32, height as u32)
            .unwrap();

        enc.push(&planes, height, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();
        assert!(!jpeg.is_empty());
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn test_ycbcr_planar_encoder_multiple_pushes() {
        use crate::encode::YCbCrPlanes;

        // Use 4:4:4 which has 8-row strips, allowing 8-row pushes
        let width = 16usize;
        let height = 32usize;
        let rows_per_push = 8usize;

        // Create full image YCbCr data
        let mut y_plane = vec![0.0f32; width * height];
        let mut cb_plane = vec![0.0f32; width * height];
        let mut cr_plane = vec![0.0f32; width * height];

        for row in 0..height {
            for col in 0..width {
                // Different color for each 8-row strip
                let strip = row / 8;
                let (r, g, b) = match strip {
                    0 => (255, 0, 0),   // Red
                    1 => (0, 255, 0),   // Green
                    2 => (0, 0, 255),   // Blue
                    _ => (255, 255, 0), // Yellow
                };
                let (y, cb, cr) = rgb_to_ycbcr_f32(r, g, b);
                let idx = row * width + col;
                y_plane[idx] = y;
                cb_plane[idx] = cb;
                cr_plane[idx] = cr;
            }
        }

        // Use 4:4:4 subsampling which has 8-row strip height
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::None);
        let mut enc = config
            .encode_from_ycbcr_planar(width as u32, height as u32)
            .unwrap();

        // Push in 4 chunks of 8 rows each
        for chunk in 0..4 {
            let start_row = chunk * rows_per_push;
            let start_idx = start_row * width;
            let end_idx = start_idx + rows_per_push * width;

            let planes = YCbCrPlanes {
                y: &y_plane[start_idx..end_idx],
                y_stride: width,
                cb: &cb_plane[start_idx..end_idx],
                cb_stride: width,
                cr: &cr_plane[start_idx..end_idx],
                cr_stride: width,
            };

            enc.push(&planes, rows_per_push, Unstoppable).unwrap();
            assert_eq!(enc.rows_pushed(), ((chunk + 1) * rows_per_push) as u32);
        }

        let jpeg = enc.finish().unwrap();
        assert!(!jpeg.is_empty());
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn test_ycbcr_planar_encoder_incomplete_image() {
        use crate::encode::YCbCrPlanes;

        // Use 4:4:4 with 8-row strip height for easier testing
        let width = 8usize;
        let height = 16usize;

        // Only create data for half the image
        let half_height = 8usize;
        let y_plane = vec![128.0f32; width * half_height];
        let cb_plane = vec![0.0f32; width * half_height];
        let cr_plane = vec![0.0f32; width * half_height];

        let planes = YCbCrPlanes {
            y: &y_plane,
            y_stride: width,
            cb: &cb_plane,
            cb_stride: width,
            cr: &cr_plane,
            cr_stride: width,
        };

        // Use 4:4:4 subsampling which has 8-row strip height
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::None);
        let mut enc = config
            .encode_from_ycbcr_planar(width as u32, height as u32)
            .unwrap();

        // Only push half the rows (8 of 16)
        enc.push(&planes, half_height, Unstoppable).unwrap();

        // Try to finish - should fail because only 8 of 16 rows pushed
        let result = enc.finish();
        assert!(matches!(
            result.as_ref().map_err(|e| e.kind()),
            Err(ErrorKind::IncompleteImage { .. })
        ));
    }

    #[test]
    fn test_ycbcr_planar_encoder_subsampled_444() {
        use crate::encode::YCbCrPlanes;

        let width = 16usize;
        let height = 16usize;

        // For 4:4:4, chroma is same size as luma
        let y_plane: Vec<f32> = (0..width * height).map(|i| (i % 256) as f32).collect();
        let cb_plane = vec![0.0f32; width * height];
        let cr_plane = vec![0.0f32; width * height];

        let planes = YCbCrPlanes {
            y: &y_plane,
            y_stride: width,
            cb: &cb_plane,
            cb_stride: width,
            cr: &cr_plane,
            cr_stride: width,
        };

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::None);
        let mut enc = config
            .encode_from_ycbcr_planar(width as u32, height as u32)
            .unwrap();

        enc.push_subsampled(&planes, height, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();
        assert!(!jpeg.is_empty());
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn test_ycbcr_planar_encoder_subsampled_420() {
        use crate::encode::YCbCrPlanes;

        let width = 16usize;
        let height = 16usize;
        let chroma_width = (width + 1) / 2; // 8
        let chroma_height = (height + 1) / 2; // 8

        // For 4:2:0, chroma is half size in both dimensions
        let y_plane: Vec<f32> = (0..width * height).map(|i| (i % 256) as f32).collect();
        let cb_plane = vec![0.0f32; chroma_width * chroma_height];
        let cr_plane = vec![0.0f32; chroma_width * chroma_height];

        let planes = YCbCrPlanes {
            y: &y_plane,
            y_stride: width,
            cb: &cb_plane,
            cb_stride: chroma_width,
            cr: &cr_plane,
            cr_stride: chroma_width,
        };

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let mut enc = config
            .encode_from_ycbcr_planar(width as u32, height as u32)
            .unwrap();

        enc.push_subsampled(&planes, height, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();
        assert!(!jpeg.is_empty());
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);
    }

    /// `src` (tight, `w` wide) at `stride`: garbage padding on every row but the
    /// last, so the buffer is the exact minimum and padding read shows up.
    fn with_padding(src: &[f32], w: usize, stride: usize) -> Vec<f32> {
        let h = src.len() / w;
        let mut out = vec![1.0e6f32; (h - 1) * stride + w];
        for (row, line) in src.chunks_exact(w).enumerate() {
            out[row * stride..row * stride + w].copy_from_slice(line);
        }
        out
    }

    fn ycbcr_sample(x: usize, y: usize, plane: usize) -> f32 {
        let v = (x * 3 + y * 5 + (x * y) / 7 + plane * 37) % 251;
        if plane == 0 {
            v as f32
        } else {
            v as f32 - 128.0
        }
    }

    fn ycbcr_plane(w: usize, h: usize, plane: usize) -> Vec<f32> {
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| ycbcr_sample(x, y, plane))
            .collect()
    }

    const SUBSAMPLINGS: [ChromaSubsampling; 4] = [
        ChromaSubsampling::None,
        ChromaSubsampling::HalfHorizontal,
        ChromaSubsampling::Quarter,
        ChromaSubsampling::HalfVertical,
    ];

    fn chroma_dims(sub: ChromaSubsampling, w: usize, h: usize) -> (usize, usize) {
        match sub {
            ChromaSubsampling::None => (w, h),
            ChromaSubsampling::HalfHorizontal => (w.div_ceil(2), h),
            ChromaSubsampling::Quarter => (w.div_ceil(2), h.div_ceil(2)),
            ChromaSubsampling::HalfVertical => (w, h.div_ceil(2)),
        }
    }

    /// Encode through `push_subsampled`, feeding `chunk` luma rows per call.
    fn encode_subsampled(
        sub: ChromaSubsampling,
        (w, h): (usize, usize),
        planes: &crate::encode::YCbCrPlanes<'_>,
        chunk: usize,
    ) -> Vec<u8> {
        let mut enc = EncoderConfig::ycbcr(85, sub)
            .encode_from_ycbcr_planar(w as u32, h as u32)
            .unwrap();
        // Luma rows per chroma row: only even row offsets are pushed below.
        let factor = if matches!(
            sub,
            ChromaSubsampling::Quarter | ChromaSubsampling::HalfVertical
        ) {
            2
        } else {
            1
        };
        let mut row = 0;
        while row < h {
            let rows = chunk.min(h - row);
            let c_row = row / factor;
            let part = crate::encode::YCbCrPlanes {
                y: &planes.y[row * planes.y_stride..],
                y_stride: planes.y_stride,
                cb: &planes.cb[c_row * planes.cb_stride..],
                cb_stride: planes.cb_stride,
                cr: &planes.cr[c_row * planes.cr_stride..],
                cr_stride: planes.cr_stride,
            };
            enc.push_subsampled(&part, rows, Unstoppable).unwrap();
            row += rows;
        }
        enc.finish().unwrap()
    }

    #[test]
    fn test_push_subsampled_strided_is_byte_identical_to_tight() {
        for sub in SUBSAMPLINGS {
            for (w, h) in [(16usize, 16usize), (33, 27), (64, 48), (65, 67), (17, 8)] {
                let (cw, ch) = chroma_dims(sub, w, h);
                let (y, cb, cr) = (
                    ycbcr_plane(w, h, 0),
                    ycbcr_plane(cw, ch, 1),
                    ycbcr_plane(cw, ch, 2),
                );
                let tight = crate::encode::YCbCrPlanes {
                    y: &y,
                    y_stride: w,
                    cb: &cb,
                    cb_stride: cw,
                    cr: &cr,
                    cr_stride: cw,
                };
                let baseline = encode_subsampled(sub, (w, h), &tight, h);
                assert!(!baseline.is_empty());

                let (ys, cbs, crs) = (w + 7, cw + 3, cw + 11);
                let (py, pcb, pcr) = (
                    with_padding(&y, w, ys),
                    with_padding(&cb, cw, cbs),
                    with_padding(&cr, cw, crs),
                );
                let strided = crate::encode::YCbCrPlanes {
                    y: &py,
                    y_stride: ys,
                    cb: &pcb,
                    cb_stride: cbs,
                    cr: &pcr,
                    cr_stride: crs,
                };
                let label = format!("{sub:?} {w}x{h}");
                assert!(
                    baseline == encode_subsampled(sub, (w, h), &strided, h),
                    "{label} strided one-shot"
                );
                // Streaming strips (16 luma rows keeps 2x2 chroma blocks whole)
                // against one-shot, tight and strided.
                assert!(
                    baseline == encode_subsampled(sub, (w, h), &tight, 16),
                    "{label} tight strips"
                );
                assert!(
                    baseline == encode_subsampled(sub, (w, h), &strided, 16),
                    "{label} strided strips"
                );
            }
        }
    }

    #[test]
    fn test_push_subsampled_rejects_bad_geometry_before_encoding() {
        use crate::error::ErrorKind;
        let (w, h) = (33usize, 27usize);
        let sub = ChromaSubsampling::Quarter;
        let (cw, ch) = chroma_dims(sub, w, h);
        let (y, cb, cr) = (
            with_padding(&ycbcr_plane(w, h, 0), w, w + 7),
            with_padding(&ycbcr_plane(cw, ch, 1), cw, cw + 3),
            with_padding(&ycbcr_plane(cw, ch, 2), cw, cw + 11),
        );
        let good = crate::encode::YCbCrPlanes {
            y: &y,
            y_stride: w + 7,
            cb: &cb,
            cb_stride: cw + 3,
            cr: &cr,
            cr_stride: cw + 11,
        };
        let try_push = |planes: crate::encode::YCbCrPlanes<'_>| {
            EncoderConfig::ycbcr(85, sub)
                .encode_from_ycbcr_planar(w as u32, h as u32)
                .unwrap()
                .push_subsampled(&planes, h, Unstoppable)
        };
        try_push(good).unwrap();
        for bad in [
            crate::encode::YCbCrPlanes {
                y_stride: w - 1,
                ..good
            },
            crate::encode::YCbCrPlanes {
                cb_stride: cw - 1,
                ..good
            },
            crate::encode::YCbCrPlanes {
                cr_stride: cw - 1,
                ..good
            },
        ] {
            let e = try_push(bad).unwrap_err();
            assert!(
                matches!(e.kind(), ErrorKind::StrideTooSmall { .. }),
                "{e:?}"
            );
        }
        for bad in [
            crate::encode::YCbCrPlanes {
                y: &y[..y.len() - 1],
                ..good
            },
            crate::encode::YCbCrPlanes {
                cb: &cb[..cb.len() - 1],
                ..good
            },
            crate::encode::YCbCrPlanes {
                cr: &cr[..cr.len() - 1],
                ..good
            },
        ] {
            let e = try_push(bad).unwrap_err();
            assert!(
                matches!(e.kind(), ErrorKind::InvalidBufferSize { .. }),
                "{e:?}"
            );
        }

        // Offset arithmetic that overflows is rejected cleanly before encoding.
        let overflow_err = try_push(crate::encode::YCbCrPlanes {
            y_stride: usize::MAX,
            ..good
        })
        .unwrap_err();
        assert!(
            matches!(overflow_err.kind(), ErrorKind::InvalidConfig(_)),
            "{overflow_err:?}"
        );
    }

    #[test]
    fn test_push_subsampled_partial_strided_matches_whole_tight() {
        let (w, h) = (33usize, 27usize);
        let sub = ChromaSubsampling::Quarter;
        let (cw, ch) = chroma_dims(sub, w, h);
        let (y, cb, cr) = (
            ycbcr_plane(w, h, 0),
            ycbcr_plane(cw, ch, 1),
            ycbcr_plane(cw, ch, 2),
        );
        let tight = {
            let mut enc = EncoderConfig::ycbcr(85, sub)
                .encode_from_ycbcr_planar(w as u32, h as u32)
                .unwrap();
            let planes = crate::encode::YCbCrPlanes {
                y: &y,
                y_stride: w,
                cb: &cb,
                cb_stride: cw,
                cr: &cr,
                cr_stride: cw,
            };
            enc.push_subsampled(&planes, h, Unstoppable).unwrap();
            enc.finish().unwrap()
        };
        // Push 3 rows (partial strip, buffered) then remaining 24 rows (strided).
        let pad = |src: &[f32], rw: usize, rh: usize, stride: usize, sentinel: f32| {
            let mut out = vec![sentinel; rh * stride];
            for r in 0..rh {
                out[r * stride..r * stride + rw].copy_from_slice(&src[r * rw..(r + 1) * rw]);
            }
            out
        };
        let (ys, cs) = (w + 7, cw + 5);
        let (sy, scb, scr) = (
            pad(&y, w, h, ys, 999.0),
            pad(&cb, cw, ch, cs, -999.0),
            pad(&cr, cw, ch, cs, 777.0),
        );
        let chunked = {
            let mut enc = EncoderConfig::ycbcr(85, sub)
                .encode_from_ycbcr_planar(w as u32, h as u32)
                .unwrap();
            let p1 = crate::encode::YCbCrPlanes {
                y: &sy,
                y_stride: ys,
                cb: &scb,
                cb_stride: cs,
                cr: &scr,
                cr_stride: cs,
            };
            enc.push_subsampled(&p1, 3, Unstoppable).unwrap();
            // Row 3 is odd (phase 1), so chroma starts at row 3/2 = 1.
            let p2 = crate::encode::YCbCrPlanes {
                y: &sy[3 * ys..],
                y_stride: ys,
                cb: &scb[cs..],
                cb_stride: cs,
                cr: &scr[cs..],
                cr_stride: cs,
            };
            enc.push_subsampled(&p2, h - 3, Unstoppable).unwrap();
            enc.finish().unwrap()
        };
        assert_eq!(chunked, tight);
    }

    #[test]
    fn test_push_subsampled_of_no_rows_changes_nothing() {
        let (w, h) = (33usize, 27usize);
        let sub = ChromaSubsampling::Quarter;
        let (cw, ch) = chroma_dims(sub, w, h);
        let (y, cb, cr) = (
            ycbcr_plane(w, h, 0),
            ycbcr_plane(cw, ch, 1),
            ycbcr_plane(cw, ch, 2),
        );
        let planes = crate::encode::YCbCrPlanes {
            y: &y,
            y_stride: w,
            cb: &cb,
            cb_stride: cw,
            cr: &cr,
            cr_stride: cw,
        };
        let empty = crate::encode::YCbCrPlanes {
            y: &[],
            y_stride: w,
            cb: &[],
            cb_stride: cw,
            cr: &[],
            cr_stride: cw,
        };
        let mut encoder = EncoderConfig::ycbcr(85, sub)
            .encode_from_ycbcr_planar(w as u32, h as u32)
            .unwrap();
        encoder.push_subsampled(&empty, 0, Unstoppable).unwrap();
        encoder.push_subsampled(&planes, h, Unstoppable).unwrap();
        assert!(encoder.finish().unwrap() == encode_subsampled(sub, (w, h), &planes, h));
    }

    #[test]
    fn test_push_rejects_a_stride_below_the_width() {
        use crate::error::ErrorKind;
        let (w, h) = (16usize, 16usize);
        let plane = ycbcr_plane(w, h, 0);
        let good = crate::encode::YCbCrPlanes {
            y: &plane,
            y_stride: w,
            cb: &plane,
            cb_stride: w,
            cr: &plane,
            cr_stride: w,
        };
        for bad in [
            crate::encode::YCbCrPlanes {
                y_stride: w - 1,
                ..good
            },
            crate::encode::YCbCrPlanes {
                cb_stride: w - 1,
                ..good
            },
            crate::encode::YCbCrPlanes {
                cr_stride: w - 1,
                ..good
            },
        ] {
            let e = EncoderConfig::ycbcr(85, ChromaSubsampling::None)
                .encode_from_ycbcr_planar(w as u32, h as u32)
                .unwrap()
                .push(&bad, h, Unstoppable)
                .unwrap_err();
            assert!(
                matches!(e.kind(), ErrorKind::StrideTooSmall { .. }),
                "{e:?}"
            );
        }
    }

    #[test]
    fn test_ycbcr_planar_encoder_requires_ycbcr_mode() {
        // Try to create planar encoder with XYB mode - should fail
        let config = EncoderConfig::xyb(85, crate::encode::encoder_types::XybSubsampling::BQuarter);
        let result = config.encode_from_ycbcr_planar(8, 8);
        assert!(result.is_err());
    }

    #[test]
    fn test_ycbcr_planar_encoder_status_methods() {
        use crate::encode::YCbCrPlanes;

        let width = 16u32;
        let height = 32u32;

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let enc = config.encode_from_ycbcr_planar(width, height).unwrap();

        assert_eq!(enc.width(), width);
        assert_eq!(enc.height(), height);
        assert_eq!(enc.rows_pushed(), 0);
        assert_eq!(enc.rows_remaining(), height);

        // Push some rows
        let y_plane = vec![128.0f32; 16 * 16];
        let cb_plane = vec![0.0f32; 16 * 16];
        let cr_plane = vec![0.0f32; 16 * 16];

        let planes = YCbCrPlanes {
            y: &y_plane,
            y_stride: 16,
            cb: &cb_plane,
            cb_stride: 16,
            cr: &cr_plane,
            cr_stride: 16,
        };

        let mut enc = config.encode_from_ycbcr_planar(width, height).unwrap();
        enc.push(&planes, 16, Unstoppable).unwrap();

        assert_eq!(enc.rows_pushed(), 16);
        assert_eq!(enc.rows_remaining(), 16);
    }

    #[test]
    fn test_ycbcr_planar_encoder_with_icc_profile() {
        use crate::encode::YCbCrPlanes;

        let width = 8usize;
        let height = 8usize;

        let y_plane = vec![128.0f32; width * height];
        let cb_plane = vec![0.0f32; width * height];
        let cr_plane = vec![0.0f32; width * height];

        let planes = YCbCrPlanes {
            y: &y_plane,
            y_stride: width,
            cb: &cb_plane,
            cb_stride: width,
            cr: &cr_plane,
            cr_stride: width,
        };

        // Create config with ICC profile
        let fake_icc = vec![0xABu8; 1000];
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let mut enc = config
            .request()
            .icc_profile_owned(fake_icc)
            .encode_from_ycbcr_planar(width as u32, height as u32)
            .unwrap();

        enc.push(&planes, height, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();

        // Verify ICC profile was injected
        let mut found_icc = false;
        let mut pos = 2;
        while pos + 4 < jpeg.len() {
            if jpeg[pos] == 0xFF
                && jpeg[pos + 1] == 0xE2
                && jpeg.len() > pos + 16
                && &jpeg[pos + 4..pos + 16] == b"ICC_PROFILE\0"
            {
                found_icc = true;
                break;
            }
            if jpeg[pos] == 0xFF && jpeg[pos + 1] != 0x00 && jpeg[pos + 1] != 0xFF {
                let len = ((jpeg[pos + 2] as usize) << 8) | (jpeg[pos + 3] as usize);
                pos += 2 + len;
            } else {
                pos += 1;
            }
        }
        assert!(found_icc, "ICC profile should be present in output");
    }

    #[test]
    fn test_ycbcr_planar_encoder_odd_width() {
        use crate::encode::YCbCrPlanes;

        // Non-8-aligned width (tests partial block handling)
        let width = 13usize;
        let height = 17usize;

        let y_plane: Vec<f32> = (0..width * height).map(|i| (i % 256) as f32).collect();
        let cb_plane = vec![0.0f32; width * height];
        let cr_plane = vec![0.0f32; width * height];

        let planes = YCbCrPlanes {
            y: &y_plane,
            y_stride: width,
            cb: &cb_plane,
            cb_stride: width,
            cr: &cr_plane,
            cr_stride: width,
        };

        // Test with 4:4:4 (strip height 8)
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::None);
        let mut enc = config
            .encode_from_ycbcr_planar(width as u32, height as u32)
            .unwrap();

        enc.push(&planes, height, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();
        assert!(!jpeg.is_empty());
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn test_ycbcr_planar_encoder_single_row_pushes() {
        use crate::encode::YCbCrPlanes;

        // Push one row at a time - tests buffering
        let width = 16usize;
        let height = 24usize;

        let y_plane: Vec<f32> = (0..width * height).map(|i| (i % 256) as f32).collect();
        let cb_plane = vec![0.0f32; width * height];
        let cr_plane = vec![0.0f32; width * height];

        // Use 4:4:4 (strip height 8)
        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::None);
        let mut enc = config
            .encode_from_ycbcr_planar(width as u32, height as u32)
            .unwrap();

        // Push one row at a time
        for row in 0..height {
            let start = row * width;
            let end = start + width;
            let planes = YCbCrPlanes {
                y: &y_plane[start..end],
                y_stride: width,
                cb: &cb_plane[start..end],
                cb_stride: width,
                cr: &cr_plane[start..end],
                cr_stride: width,
            };
            enc.push(&planes, 1, Unstoppable).unwrap();
        }

        let jpeg = enc.finish().unwrap();
        assert!(!jpeg.is_empty());
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);
    }

    #[test]
    fn test_ycbcr_planar_encoder_420_partial_pushes() {
        use crate::encode::YCbCrPlanes;

        // 4:2:0 has 16-row strip height - test partial push buffering
        let width = 16usize;
        let height = 32usize;

        let y_plane: Vec<f32> = (0..width * height).map(|i| (i % 256) as f32).collect();
        let cb_plane = vec![0.0f32; width * height];
        let cr_plane = vec![0.0f32; width * height];

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter);
        let mut enc = config
            .encode_from_ycbcr_planar(width as u32, height as u32)
            .unwrap();

        // Push in chunks smaller than strip height (16)
        // Push 5 + 5 + 6 = 16 rows (one strip)
        // Then 8 + 8 = 16 rows (one strip)
        let push_sizes = [5, 5, 6, 8, 8];
        let mut offset = 0;
        for &rows in &push_sizes {
            let start = offset * width;
            let end = start + rows * width;
            let planes = YCbCrPlanes {
                y: &y_plane[start..end],
                y_stride: width,
                cb: &cb_plane[start..end],
                cb_stride: width,
                cr: &cr_plane[start..end],
                cr_stride: width,
            };
            enc.push(&planes, rows, Unstoppable).unwrap();
            offset += rows;
        }

        let jpeg = enc.finish().unwrap();
        assert!(!jpeg.is_empty());
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);
    }

    // =========================================================================
    // EncoderSegments integration tests
    // =========================================================================

    #[test]
    fn test_encoder_segments_injection() {
        use crate::encode::extras::EncoderSegments;

        // Create segments with EXIF and comment
        let segments = EncoderSegments::new()
            .set_exif(vec![0x49, 0x49, 0x2A, 0x00]) // Minimal TIFF header
            .add_comment("Test comment");

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter).with_segments(segments);

        let mut enc = config
            .encode_from_bytes(8, 8, PixelLayout::Rgb8Srgb)
            .unwrap();

        let pixels = vec![128u8; 8 * 8 * 3];
        enc.push_packed(&pixels, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();

        // Verify SOI
        assert_eq!(&jpeg[0..2], &[0xFF, 0xD8]);

        // Find EXIF (APP1 with "Exif\0\0" signature)
        let mut found_exif = false;
        let mut pos = 2;
        while pos + 4 < jpeg.len() {
            if jpeg[pos] == 0xFF
                && jpeg[pos + 1] == 0xE1
                && jpeg.len() > pos + 10
                && &jpeg[pos + 4..pos + 10] == b"Exif\0\0"
            {
                found_exif = true;
                break;
            }
            if jpeg[pos] == 0xFF && jpeg[pos + 1] != 0x00 && jpeg[pos + 1] != 0xFF {
                let len = ((jpeg[pos + 2] as usize) << 8) | (jpeg[pos + 3] as usize);
                pos += 2 + len;
            } else {
                pos += 1;
            }
        }
        assert!(found_exif, "EXIF segment not found in output");

        // Find comment (COM marker 0xFE)
        let mut found_comment = false;
        pos = 2;
        while pos + 4 < jpeg.len() {
            if jpeg[pos] == 0xFF && jpeg[pos + 1] == 0xFE {
                let len = ((jpeg[pos + 2] as usize) << 8) | (jpeg[pos + 3] as usize);
                let comment_data = &jpeg[pos + 4..pos + 2 + len];
                if comment_data == b"Test comment" {
                    found_comment = true;
                    break;
                }
            }
            if jpeg[pos] == 0xFF && jpeg[pos + 1] != 0x00 && jpeg[pos + 1] != 0xFF {
                let len = ((jpeg[pos + 2] as usize) << 8) | (jpeg[pos + 3] as usize);
                pos += 2 + len;
            } else {
                pos += 1;
            }
        }
        assert!(found_comment, "Comment segment not found in output");
    }

    #[test]
    fn test_encoder_segments_icc_chunking() {
        use crate::encode::extras::EncoderSegments;

        // Large ICC profile that needs chunking
        let large_profile = vec![0xAB; 100_000];

        let segments = EncoderSegments::new().set_icc(large_profile);

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter).with_segments(segments);

        let mut enc = config
            .encode_from_bytes(8, 8, PixelLayout::Rgb8Srgb)
            .unwrap();

        let pixels = vec![128u8; 8 * 8 * 3];
        enc.push_packed(&pixels, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();

        // Count ICC chunks
        let mut chunk_count = 0;
        let mut pos = 2;
        while pos + 4 < jpeg.len() {
            if jpeg[pos] == 0xFF
                && jpeg[pos + 1] == 0xE2
                && jpeg.len() > pos + 16
                && &jpeg[pos + 4..pos + 16] == b"ICC_PROFILE\0"
            {
                chunk_count += 1;
            }
            if jpeg[pos] == 0xFF && jpeg[pos + 1] != 0x00 && jpeg[pos + 1] != 0xFF {
                let len = ((jpeg[pos + 2] as usize) << 8) | (jpeg[pos + 3] as usize);
                pos += 2 + len;
            } else {
                pos += 1;
            }
        }
        assert_eq!(chunk_count, 2, "Expected 2 ICC chunks for 100KB profile");
    }

    #[test]
    fn test_encoder_segments_xmp() {
        use crate::encode::extras::EncoderSegments;

        let xmp = "<?xml version=\"1.0\"?><x:xmpmeta>test XMP data</x:xmpmeta>";
        let segments = EncoderSegments::new().set_xmp(xmp);

        let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter).with_segments(segments);

        let mut enc = config
            .encode_from_bytes(8, 8, PixelLayout::Rgb8Srgb)
            .unwrap();

        let pixels = vec![128u8; 8 * 8 * 3];
        enc.push_packed(&pixels, Unstoppable).unwrap();

        let jpeg = enc.finish().unwrap();

        // Find XMP (APP1 with XMP namespace)
        let xmp_ns = b"http://ns.adobe.com/xap/1.0/\0";
        let mut found_xmp = false;
        let mut pos = 2;
        while pos + 4 < jpeg.len() {
            if jpeg[pos] == 0xFF && jpeg[pos + 1] == 0xE1 {
                let len = ((jpeg[pos + 2] as usize) << 8) | (jpeg[pos + 3] as usize);
                if jpeg.len() > pos + 4 + xmp_ns.len()
                    && &jpeg[pos + 4..pos + 4 + xmp_ns.len()] == xmp_ns
                {
                    found_xmp = true;
                    // Verify XMP content follows namespace
                    let xmp_start = pos + 4 + xmp_ns.len();
                    let xmp_end = pos + 2 + len;
                    if xmp_end <= jpeg.len() {
                        let xmp_data = &jpeg[xmp_start..xmp_end];
                        assert!(
                            xmp_data.starts_with(b"<?xml"),
                            "XMP data should start with XML declaration"
                        );
                    }
                    break;
                }
            }
            if jpeg[pos] == 0xFF && jpeg[pos + 1] != 0x00 && jpeg[pos + 1] != 0xFF {
                let len = ((jpeg[pos + 2] as usize) << 8) | (jpeg[pos + 3] as usize);
                pos += 2 + len;
            } else {
                pos += 1;
            }
        }
        assert!(found_xmp, "XMP segment not found in output");
    }
}

#[cfg(test)]
mod audit_dri_tests {
    use crate::encoder::{ChromaSubsampling, EncoderConfig, HuffmanStrategy, PixelLayout};
    fn rejects_exact(width: u32) {
        // Constructor-only: no pixel buffer or image allocation is required.
        let result = EncoderConfig::ycbcr(82.0, ChromaSubsampling::None)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .restart_mcu_rows_exact(65535)
            .encode_from_bytes(width, 1, PixelLayout::Rgb8Srgb);
        let error = match result {
            Err(e) => e,
            Ok(_) => panic!("oversized exact DRI admitted"),
        };
        assert!(
            error
                .to_string()
                .contains("exact restart interval exceeds JPEG DRI"),
            "{error}"
        );
    }
    #[test]
    fn audit_exact_dri_legal_width_u16_overflow_refuses_without_pixels() {
        rejects_exact(65528);
    }
    #[test]
    fn audit_exact_dri_oversized_width_u32_product_refuses_without_pixels() {
        rejects_exact(524304);
    }

    #[test]
    fn cmyk_bytes_encoder_wrapper_surface_and_plans() {
        use crate::encode::encoder_types::{ColorMode, OptimizationPreset};
        use crate::encode::expert::ExpertConfig;

        let cmyk_cfg = EncoderConfig::cmyk(85);
        let ycck_cfg = EncoderConfig::ycck(85, ChromaSubsampling::Quarter);

        // resolve_plan + ExpertConfig::to_encoder_config for Cmyk and Ycck
        let _ = cmyk_cfg.resolve_plan(16, 16);
        let _ = ycck_cfg.resolve_plan(16, 16);
        let exp = ExpertConfig::from_preset(OptimizationPreset::JpegliBaseline, 85.0);
        let _ = exp.to_encoder_config(ColorMode::Cmyk);
        let _ = exp.to_encoder_config(ColorMode::Ycck {
            subsampling: ChromaSubsampling::Quarter,
        });

        let mut enc = cmyk_cfg
            .encode_from_bytes(8, 8, PixelLayout::Cmyk8)
            .unwrap();
        assert!(!format!("{:?}", enc.encode_stats()).is_empty());
        enc.set_aq_controller(None);
        assert!(enc.enable_raw_dct_retention().is_err());

        let rdo_refused = cmyk_cfg
            .encode_from_bytes(8, 8, PixelLayout::Cmyk8)
            .unwrap();
        assert!(
            rdo_refused
                .finalize_for_patch_rdo(enough::Unstoppable)
                .is_err()
        );

        #[cfg(feature = "parallel")]
        {
            assert_eq!(enc.last_stream_workers(), 1);
            assert!(enc.inner().is_none());
        }

        #[cfg(feature = "zencodec")]
        {
            assert!(!enc.can_stream_output());
            assert!(enc.start_output().is_err());
            assert!(enc.pending_output().is_empty());
            enc.consume_output(0);
            let mut sink = Vec::new();
            enc.take_output(&mut sink);
            assert!(sink.is_empty());
            assert_eq!(enc.output_lag_rows(), 0);
            assert!(
                super::BytesEncoder::plan_output(&cmyk_cfg, 0, 8, PixelLayout::Cmyk8, None)
                    .is_err()
            );
            assert!(
                super::BytesEncoder::plan_output(&cmyk_cfg, 8, 0, PixelLayout::Cmyk8, None)
                    .is_err()
            );
            assert!(
                super::BytesEncoder::plan_output(&cmyk_cfg, 70_000, 8, PixelLayout::Cmyk8, None)
                    .is_err()
            );
            assert!(
                super::BytesEncoder::plan_output(&cmyk_cfg, 8, 70_000, PixelLayout::Cmyk8, None)
                    .is_err()
            );

            let formats = [zenpixels::PlaneFormat::new(
                zenpixels::PlaneRole::Y,
                zenpixels::SampleType::U8,
            )];
            let planar =
                zenpixels::PlanarBuf::new_zeroed(8, 8, &formats, zenpixels::RowAlign::Samples(8))
                    .unwrap();
            assert!(
                enc.push_native_planar(&planar.as_view(), &enough::Unstoppable)
                    .is_err()
            );
            #[cfg(feature = "parallel")]
            assert!(
                enc.push_native_planar_batch(&[planar.as_view()], 1, &enough::Unstoppable)
                    .is_err()
            );
        }

        let px = vec![200u8; 8 * 8 * 4];
        enc.push_packed(&px, enough::Unstoppable).unwrap();
        let (jpeg, freqs) = enc.finish_with_huffman_frequencies().unwrap();
        assert!(jpeg.starts_with(&[0xFF, 0xD8]));
        assert!(freqs.is_none());

        // Succeeding max_output exercises the staged OutputPlan::finish_four_component path.
        let mut out = Vec::new();
        let mut bounded = ycck_cfg
            .request()
            .limits(crate::encoder::Limits::default().max_output(1024 * 1024))
            .encode_from_bytes(8, 8, PixelLayout::Cmyk8)
            .unwrap();
        bounded.push_packed(&px, enough::Unstoppable).unwrap();
        bounded.finish_into(&mut out).unwrap();
        assert!(out.starts_with(&[0xFF, 0xD8]));

        // Strided push on standard RGB8 encoder (covers Standard strided + stats/aq paths).
        let mut rgb_enc = EncoderConfig::ycbcr(85, ChromaSubsampling::None)
            .encode_from_bytes(8, 8, PixelLayout::Rgb8Srgb)
            .unwrap();
        assert!(!format!("{:?}", rgb_enc.encode_stats()).is_empty());
        rgb_enc.set_aq_controller(None);
        #[cfg(feature = "parallel")]
        assert!(rgb_enc.inner().is_some());
        #[cfg(feature = "zencodec")]
        {
            let _ = crate::codec::JpegEncoderConfig::cmyk(std::hint::black_box(85.0));
            let _ = crate::codec::JpegEncoderConfig::ycck(
                std::hint::black_box(85.0),
                std::hint::black_box(ChromaSubsampling::Quarter),
            );
            let _ = rgb_enc.output_lag_rows();
        }
        #[cfg(feature = "__diagnostics")]
        {
            let mut diag_cmyk = cmyk_cfg
                .encode_from_bytes(8, 8, PixelLayout::Cmyk8)
                .unwrap();
            assert!(diag_cmyk.capture_diagnostics().is_err());
            let mut diag_rgb = EncoderConfig::ycbcr(85, ChromaSubsampling::None)
                .encode_from_bytes(8, 8, PixelLayout::Rgb8Srgb)
                .unwrap();
            assert!(diag_rgb.capture_diagnostics().is_ok());
            let diag_px = vec![128u8; 8 * 8 * 3];
            diag_rgb.push_packed(&diag_px, enough::Unstoppable).unwrap();
            assert!(diag_rgb.capture_diagnostics().is_err());
        }
        let stride = 8 * 3 + 4;
        let strided_rgb = vec![128u8; stride * 8];
        rgb_enc
            .push(&strided_rgb, 8, stride, enough::Unstoppable)
            .unwrap();
        assert!(rgb_enc.finish().unwrap().starts_with(&[0xFF, 0xD8]));

        #[cfg(feature = "parallel")]
        {
            let par_rgb = vec![128u8; 64 * 64 * 3];
            let par_jpeg = EncoderConfig::ycbcr(85, ChromaSubsampling::None)
                .encode_bytes_parallel(&par_rgb, 64, 64)
                .unwrap();
            assert!(par_jpeg.starts_with(&[0xFF, 0xD8]));
        }
    }
}
