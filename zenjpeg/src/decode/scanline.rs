//! Pull-based scanline decoder for streaming JPEG decoding.
//!
//! This module provides a scanline-by-scanline decoder that allows reading
//! JPEG images row by row without loading the entire image into memory.
//!
//! # Example
//! ```ignore
//! use zenjpeg::{Decoder, ImgRefMut};
//!
//! let mut reader = Decoder::new().scanline_reader(&jpeg_data)?;
//! let width = reader.width() as usize;
//! let height = reader.height() as usize;
//!
//! // Allocate output buffer
//! let mut pixels = vec![0u8; width * height * 3];
//!
//! // Read in chunks
//! let mut rows_read = 0;
//! while rows_read < height {
//!     let remaining = height - rows_read;
//!     let output = ImgRefMut::new(&mut pixels[rows_read * width * 3..], width, remaining);
//!     let count = reader.read_rows_rgb8(output)?;
//!     rows_read += count;
//! }
//! ```

mod float;
use alloc::borrow::Cow;

use super::DeblockMode;
use super::color_model::ColorModel;
use super::config::ResolvedCrop;
use super::pipeline::StripProcessor;
use super::pool::PoolGuard;
use crate::color::planes::{
    Layout8, PlaneMatrix, RowKernel, gray8_row, rgb_luma_f32, rgb_to_ycbcr_normalized, rgb8_row,
};
use crate::color::ycbcr_to_rgb_f32;
use crate::deblock::BoundaryStrength;
use crate::deblock::boundary::Taps;
use crate::entropy::{EntropyDecoder, EntropyDecoderState};
use crate::error::{Error, Result, ScanRead};
#[cfg(feature = "parallel")]
use crate::foundation::alloc::try_alloc_vec;
use crate::foundation::consts::{DCT_BLOCK_SIZE, MAX_COMPONENTS};
use crate::types::{ColorSpace, Dimensions, Subsampling};
use imgref::ImgRefMut;

#[cfg(feature = "parallel")]
enum WaveRows {
    /// Sequential rows. Only legacy mixed readers can also lend native waves.
    Strip,
    Planar,
    Rgb(Vec<u8>),
}

/// Information about the JPEG being decoded.
#[derive(Debug, Clone)]
pub struct ScanlineInfo {
    /// Image dimensions
    pub dimensions: Dimensions,
    /// Color space
    pub color_space: ColorSpace,
    /// Whether this is an XYB image
    pub is_xyb: bool,
    /// Chroma subsampling mode
    pub subsampling: Subsampling,
}

/// Pull-based scanline reader for JPEG decoding.
///
/// Decodes JPEG images row by row, only decoding MCU rows as needed.
/// This minimizes memory usage and allows early processing of image data.
///
/// For progressive JPEGs, the image is fully decoded upfront and served
/// from a buffer, since progressive encoding requires all scans to be
/// processed before final pixels are available.
pub struct ScanlineReader<'a> {
    output: Option<super::Output>,
    pub(super) stop: &'a dyn enough::Stop,
    pub(super) progress: Option<&'a dyn how_far::Report>,
    // Raw JPEG data (unused in buffered mode).
    // `Cow::Borrowed` when created from a slice; `Cow::Owned` when the caller
    // donates a `Vec<u8>` so the reader can be `'static`.
    pub(super) data: Cow<'a, [u8]>,

    // Image dimensions
    width: u32,
    height: u32,
    num_components: u8,

    // Buffered mode for progressive JPEGs
    // When Some, we serve from this buffer instead of decoding on-the-fly
    buffered_rgb: Option<Vec<u8>>,
    /// Buffered readers of YCbCr frames: the decode that gives the frame's
    /// gray output, its Y plane (the luma of `buffered_rgb` is not). It runs
    /// on the first luma read, into `buffered_luma`.
    luma_decode: Option<Box<super::DecodeConfig>>,
    buffered_luma: Option<Vec<u8>>,
    precision: u8,
    component_rows: Option<super::parser::component_rows::ComponentRows>,
    component_ids: [u8; MAX_COMPONENTS],
    predictive: Option<super::parser::predictive::PredictiveReader>,
    buffered_native: Option<Vec<u16>>,

    // Strip processing (IDCT + upsampling)
    strip: StripProcessor,
    native_strip: Vec<u8>,
    native_output: bool,
    #[cfg(feature = "zencodec")]
    incremental_halo_pending: bool,

    // Current position
    current_row: usize,     // Current output row (0 to height-1)
    current_mcu_row: usize, // Current MCU row being processed
    row_in_mcu: usize,      // Row within current MCU (0 to mcu_height-1)
    mcu_row_decoded: bool,  // Whether current MCU row has been decoded

    // Quantization tables (copied, since we outlive the parser)
    quant_tables: [Option<[u16; DCT_BLOCK_SIZE]>; 4],
    quant_indices: [usize; 3], // Which quant table each component uses

    // Huffman tables (copied)
    // Only the streaming entropy route reads tables; the others hold none.
    dc_tables: Option<super::parser::HuffmanTables>,
    ac_tables: Option<super::parser::HuffmanTables>,
    table_mapping: [(usize, usize); 3], // (dc_table, ac_table) for each component

    // Entropy decoder state
    scan_data_start: usize, // Position where scan data begins
    decoder_state: Option<EntropyDecoderState>, // Saved state for resuming (None = start of scan)

    // Restart markers
    restart_interval: u16,
    mcu_count: u32,
    next_restart_num: u8,
    strictness: super::Strictness,

    // Reusable buffers for zero-copy decode
    coeffs_buf: [i16; DCT_BLOCK_SIZE],
    /// Track previous coefficient count per component for smart zeroing
    prev_coeff_counts: [u8; 4],

    // The frame's colour model (decided at SOF) and the plane conversion the
    // strip readers apply (for buffered and wave readers, which hold decoded
    // RGB, it is unused).
    color_model: ColorModel,
    planes: PlaneMatrix,

    // Coefficient-based mode for decode-time transforms.
    // When Some, we read from pre-decoded/transformed coefficients instead of entropy decoding.
    stored_coeffs: Option<super::DecodedCoefficients>,
    float: Option<alloc::boxed::Box<float::Rows>>,
    pub(super) float_orientation: zenpixels::Orientation,
    pub(super) integer_fallback: Option<alloc::boxed::Box<super::DecodeConfig>>,

    // Streaming bottom-boundary fixup state.
    // When the streaming decoder pre-decodes the next MCU row to provide
    // bottom chroma context, this flag indicates the next MCU is already decoded.
    next_mcu_preloaded: bool,

    // Crop-on-decode state.
    // When Some, only IDCT/upsample MCU rows overlapping the crop region.
    // Entropy decoding still runs for all rows (DC predictor chain).
    crop: Option<ResolvedCrop>,
    // Whether skip_to_crop_start() has been called.
    crop_skip_done: bool,

    // Wave-based parallel decode state.
    // When Some, decode wave_size segments at a time via rayon instead of streaming.
    #[cfg(feature = "parallel")]
    wave_state: Option<super::fused_parallel::WaveParallelState>,
    #[cfg(feature = "parallel")]
    wave_rows: WaveRows,
    #[cfg(feature = "parallel")]
    wave_first_row: usize,
    #[cfg(feature = "parallel")]
    wave_row_count: usize,
    #[cfg(feature = "parallel")]
    wave_next_seg: usize,

    // Wave planar decode buffers (lazy-allocated on first read_rows_ycbcr_native_i16 call)
    #[cfg(feature = "parallel")]
    wave_y: Vec<i16>,
    #[cfg(feature = "parallel")]
    wave_cb: Vec<i16>,
    #[cfg(feature = "parallel")]
    wave_cr: Vec<i16>,
    #[cfg(feature = "parallel")]
    wave_planar_first_luma_row: usize,
    #[cfg(feature = "parallel")]
    wave_planar_luma_rows: usize,
    #[cfg(feature = "parallel")]
    wave_planar_first_chroma_row: usize,
    #[cfg(feature = "parallel")]
    wave_planar_chroma_rows: usize,
    #[cfg(feature = "parallel")]
    wave_planar_next_seg: usize,
    #[cfg(feature = "parallel")]
    wave_chroma_row: Vec<i16>,
    /// True after a sequential strip reader with attached `wave_state` served
    /// rows via `read_rows_planar_i16_wave`, so the next strip read must
    /// resync sequential entropy and chroma boundary state to `current_mcu_row`.
    #[cfg(feature = "parallel")]
    strip_needs_wave_sync: bool,

    // Pool guard for adaptive threading. When Some, the pool slot is held
    // for the lifetime of this reader and released on drop.
    pub(super) pool_guard: Option<PoolGuard<'a>>,

    /// Set when `leave_float_rows` failed after consuming fallback state.
    fallback_failed: bool,

    /// Boundary 4-tap deblocking: the luma DC strength when the filter
    /// changes this image; None otherwise, and no deblock code runs. Rows are
    /// filtered after conversion, as one-shot decoding filters its output.
    deblock_strength: Option<Taps>,
    /// Converted, filtered rows around the next one to deliver. Created by
    /// the first strip read under `deblock_strength`.
    deblocked: Option<Box<DeblockRows>>,
    /// The requested deblocking. Float rows reconstruct only when it is
    /// `Off`: one-shot float decoding filters its planes under any other
    /// mode, even where `deblock_strength` is None because 8-bit output
    /// would not change.
    deblock_mode: DeblockMode,
}

/// CMYK channel values in the JPEG sample range, without ICC conversion.
/// Values retain JPEG's channel convention, including Adobe inversion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cmyk16 {
    /// Cyan channel.
    pub c: u16,
    /// Magenta channel.
    pub m: u16,
    /// Yellow channel.
    pub y: u16,
    /// Black channel.
    pub k: u16,
}

impl<'a> ScanlineReader<'a> {
    pub(super) fn bind_output(mut self, output: &super::Output) -> Result<Self> {
        if output.format().layout().sample() == zenpixels::SampleType::F32
            && !self.use_float_rows(false)
        {
            return Err(Error::unsupported_feature(
                "reader cannot retain floating reconstruction",
            ));
        }
        self.output = Some(output.clone());
        Ok(self)
    }

    /// Exact packed output selected by [`DecodeConfig::with_output`](super::DecodeConfig::with_output).
    /// A legacy reader without a declaration accepts multiple row types.
    pub fn output_format(&self) -> Option<&zenpixels::PixelFormat> {
        self.output.as_ref().map(super::Output::format)
    }

    fn require_row(&self, layout: Option<zenpixels::SampleLayout>) -> Result<()> {
        if let Some(format) = self.output_format() {
            let expected = format.layout();
            if !layout
                .is_some_and(|l| l.order() == expected.order() && l.sample() == expected.sample())
            {
                return Err(Error::invalid_state(
                    "row method does not match declared output",
                ));
            }
        }
        Ok(())
    }

    /// Creates a new scanline reader from parsed JPEG scan data.
    ///
    /// This is called internally by `Decoder::scanline_reader()`.
    pub(crate) fn from_scan_data(
        scan: super::parser::ParsedScanData<'a>,
        chroma_upsampling: super::ChromaUpsampling,
        idct_method: super::IdctMethod,
        output_target: super::OutputTarget,
        deblock_mode: DeblockMode,
        alloc_pref: zencodec::resources::AllocPreference,
    ) -> Result<Self> {
        let data_cow = Cow::Borrowed(scan.data);
        Self::from_scan_data_cow(
            scan,
            data_cow,
            chroma_upsampling,
            idct_method,
            output_target,
            deblock_mode,
            alloc_pref,
        )
    }

    /// Like [`from_scan_data`](Self::from_scan_data), but accepts a `Cow` for
    /// the raw JPEG data. When `Cow::Owned`, the reader owns the data and can
    /// be `'static`.
    ///
    /// `scan_data`'s `.data` field is ignored — `data_cow` is stored instead.
    pub(crate) fn from_scan_data_cow(
        scan: super::parser::ParsedScanData<'_>,
        data_cow: Cow<'a, [u8]>,
        chroma_upsampling: super::ChromaUpsampling,
        idct_method: super::IdctMethod,
        output_target: super::OutputTarget,
        deblock_mode: DeblockMode,
        alloc_pref: zencodec::resources::AllocPreference,
    ) -> Result<Self> {
        let super::parser::ParsedScanData {
            precision,
            data: _,
            width,
            height,
            num_components,
            h_samp,
            v_samp,
            quant_tables,
            quant_indices,
            dc_tables,
            ac_tables,
            table_mapping,
            scan_data_start,
            restart_interval,
            color_model,
            shape: _,
            interleaved: _,
            strictness,
        } = scan;

        let mut strip = StripProcessor::new(
            width,
            num_components,
            h_samp,
            v_samp,
            chroma_upsampling,
            idct_method,
            output_target,
            alloc_pref,
        )?;

        strip.precision = precision;
        if crate::decode::precision::is_12_bit(precision) {
            strip.idct_method = super::IdctMethod::Libjpeg;
            if width <= 4 && matches!(strip.subsampling, Subsampling::S422 | Subsampling::S420) {
                strip.chroma_upsampling = super::ChromaUpsampling::NearestNeighbor;
            }
        }

        // Knusperli needs coefficients; its requests never reach this reader.
        let deblock_strength = boundary_strength(
            deblock_mode,
            quant_tables[quant_indices[0]].as_ref(),
            width,
            height,
        );

        Ok(Self {
            component_ids: frame_component_ids(&data_cow),
            data: data_cow,
            width,
            height,
            num_components,
            buffered_rgb: None,
            luma_decode: None,
            buffered_luma: None,
            precision,
            stop: &enough::Unstoppable,
            progress: None,
            output: None,
            predictive: None,
            component_rows: None,
            buffered_native: None,
            strip,
            current_row: 0,
            current_mcu_row: 0,
            native_strip: Vec::new(),
            native_output: false,
            #[cfg(feature = "zencodec")]
            incremental_halo_pending: false,
            row_in_mcu: 0,
            mcu_row_decoded: false,
            quant_tables,
            quant_indices,
            dc_tables: Some(dc_tables),
            ac_tables: Some(ac_tables),
            table_mapping,
            scan_data_start,
            decoder_state: None,
            restart_interval,
            mcu_count: 0,
            next_restart_num: 0,
            strictness,
            coeffs_buf: [0i16; DCT_BLOCK_SIZE],
            prev_coeff_counts: [64; 4],
            color_model,
            planes: plane_matrix(color_model, idct_method)?,
            stored_coeffs: None,
            float: None,
            float_orientation: zenpixels::Orientation::Identity,
            integer_fallback: None,
            next_mcu_preloaded: false,
            crop: None,
            crop_skip_done: false,
            #[cfg(feature = "parallel")]
            wave_state: None,
            #[cfg(feature = "parallel")]
            wave_rows: WaveRows::Strip,
            #[cfg(feature = "parallel")]
            wave_first_row: 0,
            #[cfg(feature = "parallel")]
            wave_row_count: 0,
            #[cfg(feature = "parallel")]
            wave_next_seg: 0,
            #[cfg(feature = "parallel")]
            wave_y: Vec::new(),
            #[cfg(feature = "parallel")]
            wave_cb: Vec::new(),
            #[cfg(feature = "parallel")]
            wave_cr: Vec::new(),
            #[cfg(feature = "parallel")]
            wave_planar_first_luma_row: 0,
            #[cfg(feature = "parallel")]
            wave_planar_luma_rows: 0,
            #[cfg(feature = "parallel")]
            wave_planar_first_chroma_row: 0,
            #[cfg(feature = "parallel")]
            wave_planar_chroma_rows: 0,
            #[cfg(feature = "parallel")]
            wave_planar_next_seg: 0,
            #[cfg(feature = "parallel")]
            wave_chroma_row: Vec::new(),
            #[cfg(feature = "parallel")]
            strip_needs_wave_sync: false,
            pool_guard: None,
            fallback_failed: false,
            deblock_strength,
            deblocked: None,
            deblock_mode,
        })
    }

    /// Creates a scanline reader backed by pre-decoded DCT coefficients — the
    /// coefficient-centric buffered path (see docs/DECODER_UNIFICATION_PLAN.md,
    /// issue #187).
    ///
    /// Progressive/arithmetic JPEGs can't stream (a scan refines coefficients
    /// across the whole image), so their coefficients are decoded up front.
    /// Unlike [`new_buffered`](Self::new_buffered) — which stores pre-converted
    /// RGB and then re-derives YCbCr/gray *lossily* on demand — this stores the
    /// coefficients and runs the SAME strip pipeline as streaming decode
    /// (`decode_mcu_row_from_coefficients` → IDCT → upsample → the native
    /// read paths). Every output format is produced natively, and the read
    /// methods take their streaming branch instead of forking on `buffered_rgb`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_coefficients(
        data: Cow<'a, [u8]>,
        coeffs: super::DecodedCoefficients,
        chroma_upsampling: super::ChromaUpsampling,
        idct_method: super::IdctMethod,
        output_target: super::OutputTarget,
        deblock_mode: DeblockMode,
        alloc_pref: zencodec::resources::AllocPreference,
        color_model: ColorModel,
        precision: u8,
    ) -> Result<Self> {
        let width = coeffs.width;
        let height = coeffs.height;
        let num_components = coeffs.components.len() as u8;

        let mut h_samp = [1u8; 3];
        let mut v_samp = [1u8; 3];
        let mut quant_indices = [0usize; 3];
        for (i, c) in coeffs.components.iter().take(3).enumerate() {
            h_samp[i] = c.h_samp;
            v_samp[i] = c.v_samp;
            quant_indices[i] = c.quant_table_idx as usize;
        }

        if num_components == 1 && crate::decode::precision::is_12_bit(precision) {
            h_samp = [1; 3];
            v_samp = [1; 3];
        }
        let mut quant_tables: [Option<[u16; DCT_BLOCK_SIZE]>; 4] = [None; 4];
        for (i, slot) in quant_tables.iter_mut().enumerate() {
            *slot = coeffs.quant_tables.get(i).copied().flatten();
        }

        let mut strip = StripProcessor::new(
            width,
            num_components,
            h_samp,
            v_samp,
            chroma_upsampling,
            idct_method,
            output_target,
            alloc_pref,
        )?;

        strip.precision = precision;
        if crate::decode::precision::is_12_bit(precision) {
            strip.idct_method = super::IdctMethod::Libjpeg;
            if width <= 4 && matches!(strip.subsampling, Subsampling::S422 | Subsampling::S420) {
                strip.chroma_upsampling = super::ChromaUpsampling::NearestNeighbor;
            }
        }

        let deblock_strength = boundary_strength(
            deblock_mode,
            quant_tables[quant_indices[0]].as_ref(),
            width,
            height,
        );

        Ok(Self {
            component_ids: frame_component_ids(&data),
            data,
            width,
            height,
            num_components,
            buffered_rgb: None,
            luma_decode: None,
            buffered_luma: None,
            precision,
            stop: &enough::Unstoppable,
            progress: None,
            output: None,
            predictive: None,
            component_rows: None,
            buffered_native: None,
            strip,
            current_row: 0,
            current_mcu_row: 0,
            native_strip: Vec::new(),
            native_output: false,
            #[cfg(feature = "zencodec")]
            incremental_halo_pending: false,
            row_in_mcu: 0,
            mcu_row_decoded: false,
            quant_tables,
            quant_indices,
            dc_tables: None,
            ac_tables: None,
            table_mapping: [(0, 0); 3],
            scan_data_start: 0,
            decoder_state: None,
            restart_interval: 0,
            mcu_count: 0,
            next_restart_num: 0,
            strictness: super::Strictness::Strict,
            coeffs_buf: [0i16; DCT_BLOCK_SIZE],
            prev_coeff_counts: [64; 4],
            color_model,
            planes: plane_matrix(color_model, idct_method)?,
            stored_coeffs: Some(coeffs),
            float: None,
            float_orientation: zenpixels::Orientation::Identity,
            integer_fallback: None,
            next_mcu_preloaded: false,
            crop: None,
            crop_skip_done: false,
            #[cfg(feature = "parallel")]
            wave_state: None,
            #[cfg(feature = "parallel")]
            wave_rows: WaveRows::Strip,
            #[cfg(feature = "parallel")]
            wave_first_row: 0,
            #[cfg(feature = "parallel")]
            wave_row_count: 0,
            #[cfg(feature = "parallel")]
            wave_next_seg: 0,
            #[cfg(feature = "parallel")]
            wave_y: Vec::new(),
            #[cfg(feature = "parallel")]
            wave_cb: Vec::new(),
            #[cfg(feature = "parallel")]
            wave_cr: Vec::new(),
            #[cfg(feature = "parallel")]
            wave_planar_first_luma_row: 0,
            #[cfg(feature = "parallel")]
            wave_planar_luma_rows: 0,
            #[cfg(feature = "parallel")]
            wave_planar_first_chroma_row: 0,
            #[cfg(feature = "parallel")]
            wave_planar_chroma_rows: 0,
            #[cfg(feature = "parallel")]
            wave_planar_next_seg: 0,
            #[cfg(feature = "parallel")]
            wave_chroma_row: Vec::new(),
            #[cfg(feature = "parallel")]
            strip_needs_wave_sync: false,
            pool_guard: None,
            fallback_failed: false,
            deblock_strength,
            deblocked: None,
            deblock_mode,
        })
    }

    /// Creates a new scanline reader in buffered mode (for progressive JPEGs).
    ///
    /// In buffered mode, the image has already been decoded and we serve
    /// rows from the pre-decoded buffer.
    pub(crate) fn new_buffered(
        data: &'a [u8],
        width: u32,
        height: u32,
        num_components: u8,
        subsampling: Subsampling,
        pixels: Vec<u8>,
        color_model: ColorModel,
    ) -> Self {
        Self::new_buffered_cow(
            Cow::Borrowed(data),
            width,
            height,
            num_components,
            subsampling,
            pixels,
            color_model,
        )
    }

    /// Like [`new_buffered`](Self::new_buffered), but accepts a `Cow` for the
    /// raw JPEG data. When `Cow::Owned`, the reader owns the data.
    pub(crate) fn new_buffered_cow(
        data: Cow<'a, [u8]>,
        width: u32,
        height: u32,
        num_components: u8,
        subsampling: Subsampling,
        pixels: Vec<u8>,
        color_model: ColorModel,
    ) -> Self {
        Self {
            component_ids: frame_component_ids(&data),
            data,
            width,
            height,
            num_components,
            buffered_rgb: Some(pixels),
            luma_decode: None,
            buffered_luma: None,
            precision: 8,
            stop: &enough::Unstoppable,
            progress: None,
            output: None,
            predictive: None,
            component_rows: None,
            buffered_native: None,
            strip: StripProcessor::new_dummy(subsampling),
            current_row: 0,
            current_mcu_row: 0,
            native_strip: Vec::new(),
            native_output: false,
            #[cfg(feature = "zencodec")]
            incremental_halo_pending: false,
            row_in_mcu: 0,
            mcu_row_decoded: false,
            quant_tables: [None, None, None, None],
            quant_indices: [0, 0, 0],
            dc_tables: None,
            ac_tables: None,
            table_mapping: [(0, 0), (0, 0), (0, 0)],
            scan_data_start: 0,
            decoder_state: None,
            restart_interval: 0,
            mcu_count: 0,
            next_restart_num: 0,
            strictness: super::Strictness::Strict,
            coeffs_buf: [0i16; DCT_BLOCK_SIZE],
            prev_coeff_counts: [64; 4],
            color_model,
            planes: PlaneMatrix::Identity,
            stored_coeffs: None,
            float: None,
            float_orientation: zenpixels::Orientation::Identity,
            integer_fallback: None,
            next_mcu_preloaded: false,
            crop: None,
            crop_skip_done: false,
            #[cfg(feature = "parallel")]
            wave_state: None,
            #[cfg(feature = "parallel")]
            wave_rows: WaveRows::Strip,
            #[cfg(feature = "parallel")]
            wave_first_row: 0,
            #[cfg(feature = "parallel")]
            wave_row_count: 0,
            #[cfg(feature = "parallel")]
            wave_next_seg: 0,
            #[cfg(feature = "parallel")]
            wave_y: Vec::new(),
            #[cfg(feature = "parallel")]
            wave_cb: Vec::new(),
            #[cfg(feature = "parallel")]
            wave_cr: Vec::new(),
            #[cfg(feature = "parallel")]
            wave_planar_first_luma_row: 0,
            #[cfg(feature = "parallel")]
            wave_planar_luma_rows: 0,
            #[cfg(feature = "parallel")]
            wave_planar_first_chroma_row: 0,
            #[cfg(feature = "parallel")]
            wave_planar_chroma_rows: 0,
            #[cfg(feature = "parallel")]
            wave_planar_next_seg: 0,
            #[cfg(feature = "parallel")]
            wave_chroma_row: Vec::new(),
            #[cfg(feature = "parallel")]
            strip_needs_wave_sync: false,
            pool_guard: None,
            fallback_failed: false,
            deblock_strength: None,
            deblocked: None,
            deblock_mode: DeblockMode::Off,
        }
    }

    pub(super) fn from_predictive(
        data: Cow<'a, [u8]>,
        width: u32,
        height: u32,
        channels: u8,
        precision: u8,
        predictive: super::parser::predictive::PredictiveReader,
        model: ColorModel,
        ids: [u8; MAX_COMPONENTS],
    ) -> Self {
        let mut reader = Self::new_buffered_cow(
            data,
            width,
            height,
            channels,
            Subsampling::S444,
            Vec::new(),
            model,
        );
        reader.buffered_rgb = None;
        reader.precision = precision;
        reader.predictive = Some(predictive);
        reader.component_ids = ids;
        reader
    }

    pub(super) fn from_native_result(
        data: Cow<'a, [u8]>,
        result: super::DecodeResult,
    ) -> Result<Self> {
        let precision = result.sample_precision();
        let channels = result.format().num_channels() as u8;
        let mut reader = Self::new_buffered_cow(
            data,
            result.width(),
            result.height(),
            channels,
            Subsampling::S444,
            Vec::new(),
            if result.format() == crate::types::PixelFormat::Cmyk {
                ColorModel::Cmyk
            } else if channels == 1 {
                ColorModel::Gray
            } else {
                ColorModel::Rgb
            },
        );
        let super::OwnedDecodedPixels::U16(samples) = result.into_pixels() else {
            return Err(Error::internal("expected native samples"));
        };
        reader.buffered_rgb = None;
        reader.buffered_native = Some(samples);
        reader.precision = precision;
        Ok(reader)
    }

    /// Sample precision declared by the JPEG frame, before output conversion.
    pub fn sample_precision(&self) -> u8 {
        self.precision
    }

    pub(super) fn replace_data(&mut self, data: Vec<u8>) {
        self.data = Cow::Owned(data);
    }

    pub(super) fn from_component_rows(
        data: Cow<'a, [u8]>,
        parser: &super::parser::JpegParser<'_>,
        source: super::parser::component_rows::ComponentRows,
    ) -> Self {
        let mut reader = Self::new_buffered_cow(
            data,
            parser.width,
            parser.height,
            parser.num_components,
            Subsampling::S444,
            Vec::new(),
            parser.color_model,
        );
        reader.buffered_rgb = None;
        reader.precision = parser.precision;
        reader.component_ids = core::array::from_fn(|i| parser.components[i].id);
        reader.component_rows = Some(source);
        reader
    }

    /// Filters this buffered reader's rows under `Boundary4Tap` (`taps` from
    /// [`boundary_strength`]): its pixels were decoded unfiltered.
    pub(super) fn set_deblock(&mut self, taps: Option<Taps>) {
        self.deblock_strength = taps;
    }

    /// Component identifiers in frame order. Raw component pixels use this order.
    pub fn component_ids(&self) -> &[u8] {
        &self.component_ids[..self.num_components as usize]
    }

    /// Read full-resolution components in frame order, without color conversion.
    /// `N` must equal the frame component count. Stride is in N-channel pixels.
    /// Samples retain source precision and transfer function; DCT components are
    /// upsampled using the configured filter. No ICC conversion is performed.
    pub fn read_rows_components16<const N: usize>(
        &mut self,
        mut output: ImgRefMut<'_, [u16; N]>,
    ) -> Result<usize> {
        self.require_row(None)?;
        self.leave_float_rows()?;
        let width = self.width() as usize;
        if N != self.num_components as usize {
            return Err(Error::unsupported_feature(
                "component pixel channel count does not match frame",
            ));
        }
        if output.width() < width {
            return Err(Error::invalid_buffer_size(width, output.width()));
        }
        if self.buffered_rgb.is_some() || self.buffered_native.is_some() {
            return Err(Error::unsupported_feature(
                "reader holds converted pixels, not source components",
            ));
        }
        let (rows, stride) = (output.height(), output.stride());
        let max = ((1u32 << self.precision) - 1) as i32;
        let buf = output.buf_mut();
        self.read_component_rows_with(rows, RowKind::Components, |i, row| {
            for x in 0..width {
                buf[i * stride + x] = row.components16(x, max);
            }
        })
    }

    /// Read CMYK samples, preserving the source range and JPEG inversion convention.
    /// YCCK is converted to CMYK with the libjpeg matrix; no ICC conversion is done.
    /// Stride is measured in CMYK pixels.
    pub fn read_rows_cmyk16(&mut self, mut output: ImgRefMut<'_, Cmyk16>) -> Result<usize> {
        self.require_row(None)?;
        self.leave_float_rows()?;
        if !matches!(self.color_model, ColorModel::Cmyk | ColorModel::Ycck)
            || (self.predictive.is_none()
                && self.component_rows.is_none()
                && self.buffered_native.is_none())
        {
            return Err(Error::unsupported_feature(
                "CMYK16 requires native CMYK/YCCK components",
            ));
        }
        let width = self.width() as usize;
        if output.width() < width {
            return Err(Error::invalid_buffer_size(width, output.width()));
        }
        let (rows, stride) = (output.height(), output.stride());
        let precision = self.precision;
        let max = ((1u32 << precision) - 1) as u16;
        let buf = output.buf_mut();
        self.read_component_rows_with(rows, RowKind::Components, |i, row| {
            let RowSrc::Native(p, 4, model) = row else {
                unreachable!()
            };
            for x in 0..width {
                let p = &p[x * 4..x * 4 + 4];
                let [c, m, y] = if model == ColorModel::Ycck {
                    native_ycbcr([p[0], p[1], p[2]], precision).map(|v| max - v)
                } else {
                    [p[0], p[1], p[2]]
                };
                buf[i * stride + x] = Cmyk16 { c, m, y, k: p[3] };
            }
        })
    }

    /// Read RGB in the frame's native integer range (0–4095 for 12-bit JPEG).
    /// Retains source primaries and transfer function. Stride is in RGB pixels.
    pub fn read_rows_rgb16(&mut self, mut output: ImgRefMut<'_, rgb::RGB<u16>>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::RGB16))?;
        let width = self.width() as usize;
        if output.width() < width {
            return Err(Error::invalid_buffer_size(width, output.width()));
        }
        let (rows, stride) = (output.height(), output.stride());
        let (precision, matrix) = (self.precision, self.planes);
        let buf = output.buf_mut();
        self.read_rows_with(rows, false, |i, row| {
            for x in 0..width {
                let [r, g, b] = row.rgb16(x, precision, matrix);
                buf[i * stride + x] = rgb::RGB::new(r, g, b);
            }
        })
    }

    /// Read gray/luma samples in the frame's native integer range.
    /// Gray and YCbCr retain their gray/Y channel; RGB and XYB use BT.601 luma.
    /// CMYK and YCCK return
    /// [`UnsupportedFeature`](crate::decoder::ErrorKind::UnsupportedFeature).
    /// Stride is in single-channel u16 samples.
    pub fn read_rows_gray16(&mut self, mut output: ImgRefMut<'_, u16>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::GRAY16))?;
        let width = self.width() as usize;
        if output.width() < width {
            return Err(Error::invalid_buffer_size(width, output.width()));
        }
        let (rows, stride) = (output.height(), output.stride());
        let (precision, matrix) = (self.precision, self.planes);
        let buf = output.buf_mut();
        self.read_rows_with(rows, true, |i, row| {
            for x in 0..width {
                buf[i * stride + x] = row.gray16(x, precision, matrix);
            }
        })
    }

    /// Sets the crop region for this reader.
    ///
    /// Must be called before reading any rows.
    pub(crate) fn set_crop(&mut self, crop: ResolvedCrop) {
        self.crop = Some(crop);
    }

    /// Creates a scanline reader in wave-parallel mode.
    ///
    /// Instead of decoding one MCU row at a time (streaming) or the full image
    /// (buffered), this decodes `wave_size` restart segments at a time via rayon,
    /// serving rows from a reusable buffer. Gives parallel speed with bounded
    /// memory: `wave_size * pixel_rows_per_seg * width * 3` bytes.
    ///
    /// **Prototype scope**: Box filter 4:2:0 path only.
    #[cfg(feature = "parallel")]
    pub(super) fn new_wave_parallel(
        data: &'a [u8],
        wave_state: super::fused_parallel::WaveParallelState,
        layout: Option<zenpixels::SampleLayout>,
    ) -> Result<Self> {
        Self::new_wave_parallel_cow(Cow::Borrowed(data), wave_state, layout)
    }

    /// Like [`new_wave_parallel`](Self::new_wave_parallel), but accepts a `Cow`
    /// for the raw JPEG data. When `Cow::Owned`, the reader owns the data.
    /// Legacy mixed readers use planes for the entire frame.
    #[cfg(feature = "parallel")]
    pub(super) fn new_wave_parallel_cow(
        data: Cow<'a, [u8]>,
        wave_state: super::fused_parallel::WaveParallelState,
        layout: Option<zenpixels::SampleLayout>,
    ) -> Result<Self> {
        let width = wave_state.width as u32;
        let height = wave_state.height as u32;

        // Only a known byte color destination can discard native samples.
        let wave_rows = if layout.is_some_and(|l| {
            l.sample() == zenpixels::SampleType::U8 && l.order() != zenpixels::ChannelOrder::Gray
        }) {
            let len = wave_state.wave_size * wave_state.pixel_rows_per_seg * wave_state.width * 3;
            WaveRows::Rgb(try_alloc_vec(len, "RGB wave")?)
        } else {
            WaveRows::Planar
        };

        Ok(Self {
            component_ids: frame_component_ids(&data),
            data,
            width,
            height,
            num_components: 3,
            buffered_rgb: None,
            luma_decode: None,
            buffered_luma: None,
            precision: 8,
            stop: &enough::Unstoppable,
            progress: None,
            output: None,
            predictive: None,
            component_rows: None,
            buffered_native: None,
            strip: StripProcessor::new_dummy(wave_state.subsampling()),
            current_row: 0,
            current_mcu_row: 0,
            native_strip: Vec::new(),
            native_output: false,
            #[cfg(feature = "zencodec")]
            incremental_halo_pending: false,
            row_in_mcu: 0,
            mcu_row_decoded: false,
            quant_tables: [None, None, None, None],
            quant_indices: [0, 0, 0],
            dc_tables: None,
            ac_tables: None,
            table_mapping: [(0, 0), (0, 0), (0, 0)],
            scan_data_start: 0,
            decoder_state: None,
            restart_interval: 0,
            mcu_count: 0,
            next_restart_num: 0,
            strictness: super::Strictness::Strict,
            coeffs_buf: [0i16; DCT_BLOCK_SIZE],
            prev_coeff_counts: [64; 4],
            color_model: wave_state.color_model,
            planes: wave_state.kernel.matrix(),
            stored_coeffs: None,
            float: None,
            float_orientation: zenpixels::Orientation::Identity,
            integer_fallback: None,
            next_mcu_preloaded: false,
            crop: None,
            crop_skip_done: false,
            wave_state: Some(wave_state),
            wave_rows,
            wave_first_row: 0,
            wave_row_count: 0,
            wave_next_seg: 0,
            #[cfg(feature = "parallel")]
            wave_y: Vec::new(),
            #[cfg(feature = "parallel")]
            wave_cb: Vec::new(),
            #[cfg(feature = "parallel")]
            wave_cr: Vec::new(),
            #[cfg(feature = "parallel")]
            wave_planar_first_luma_row: 0,
            #[cfg(feature = "parallel")]
            wave_planar_luma_rows: 0,
            #[cfg(feature = "parallel")]
            wave_planar_first_chroma_row: 0,
            #[cfg(feature = "parallel")]
            wave_planar_chroma_rows: 0,
            #[cfg(feature = "parallel")]
            wave_planar_next_seg: 0,
            #[cfg(feature = "parallel")]
            wave_chroma_row: Vec::new(),
            #[cfg(feature = "parallel")]
            strip_needs_wave_sync: false,
            pool_guard: None,
            fallback_failed: false,
            deblock_strength: None,
            deblocked: None,
            deblock_mode: DeblockMode::Off,
        })
    }

    /// Attach wave-parallel state to a sequential reader.
    ///
    /// This enables `read_rows_ycbcr_native_i16` to use wave-parallel decode while
    /// `read_rows_rgb8` and other interleaved outputs continue using the
    /// sequential streaming path.
    #[cfg(feature = "parallel")]
    pub(super) fn attach_wave_state(
        &mut self,
        wave_state: super::fused_parallel::WaveParallelState,
    ) {
        self.wave_state = Some(wave_state);
    }

    /// Returns the output width (crop width if set, otherwise image width).
    #[inline]
    pub fn width(&self) -> u32 {
        self.crop.map_or_else(
            || {
                self.float_orientation
                    .output_dimensions(self.width, self.height)
                    .0
            },
            |c| c.width,
        )
    }

    /// Returns the output height (crop height if set, otherwise image height).
    #[inline]
    pub fn height(&self) -> u32 {
        self.crop.map_or_else(
            || {
                self.float_orientation
                    .output_dimensions(self.width, self.height)
                    .1
            },
            |c| c.height,
        )
    }

    /// Returns image info (reflects crop dimensions if set).
    pub fn info(&self) -> ScanlineInfo {
        ScanlineInfo {
            dimensions: Dimensions {
                width: self.width(),
                height: self.height(),
            },
            color_space: self.color_model.color_space(),
            is_xyb: self.color_model == ColorModel::Xyb,
            subsampling: self.strip.subsampling,
        }
    }

    /// Returns the chroma subsampling mode.
    #[inline]
    pub fn subsampling(&self) -> Subsampling {
        self.strip.subsampling
    }

    /// Returns the current row position within the crop (0 to crop_height-1).
    #[inline]
    pub fn current_row(&self) -> usize {
        self.current_row
    }

    /// Returns true if all rows have been read.
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.current_row >= self.height() as usize
    }

    /// Returns true if this is a grayscale (single-component) image.
    #[inline]
    pub fn is_grayscale(&self) -> bool {
        self.num_components == 1
    }

    /// Returns the number of components (1 for grayscale, 3 for color).
    #[inline]
    pub fn num_components(&self) -> u8 {
        self.num_components
    }

    /// Returns the chroma plane width at native resolution (before upsampling).
    ///
    /// Use this width for the Cb and Cr strides. It includes MCU padding
    /// even for 4:4:4, and is zero for grayscale.
    #[inline]
    pub fn chroma_width(&self) -> u32 {
        if self.num_components == 1 {
            return 0;
        }
        // Wave-only readers have a dummy strip; use wave_state dimensions instead
        #[cfg(feature = "parallel")]
        if let Some(ref ws) = self.wave_state {
            return ws.chroma_width() as u32;
        }
        self.strip.chroma_strip_width as u32
    }

    /// Returns the chroma plane height at native resolution (before upsampling).
    ///
    /// For 4:2:0 or 4:4:0: `(height + 1) / 2`. For 4:4:4 or 4:2:2: `height`. For grayscale: 0.
    #[inline]
    pub fn chroma_height(&self) -> u32 {
        if self.num_components == 1 {
            return 0;
        }
        // Reports a single chroma height — only valid when Cb and Cr share
        // sampling factors. Asymmetric files are routed through the buffered
        // f32 path in `Decoder::scanline_reader` before reaching this point.
        debug_assert!(
            self.strip.v_samp[1] == self.strip.v_samp[2]
                && self.strip.h_samp[1] == self.strip.h_samp[2],
            "chroma_height requires symmetric Cb/Cr; got Cb=({},{}) Cr=({},{})",
            self.strip.h_samp[1],
            self.strip.v_samp[1],
            self.strip.h_samp[2],
            self.strip.v_samp[2]
        );
        // Wave-only readers have a dummy strip; derive from wave_state
        #[cfg(feature = "parallel")]
        if let Some(ref ws) = self.wave_state {
            let v_scale = ws.max_v_samp;
            let c_v = ws.comp_v_samps.get(1).copied().unwrap_or(1).max(1);
            return if c_v < v_scale {
                ((self.height as usize + v_scale - 1) / v_scale) as u32
            } else {
                self.height
            };
        }
        let max_v = self.strip.v_samp[0]
            .max(self.strip.v_samp[1])
            .max(self.strip.v_samp[2]);
        let c_v = self.strip.v_samp[1];
        if c_v < max_v {
            // Vertically subsampled
            (self.height + 1) / 2
        } else {
            self.height
        }
    }

    /// Returns the number of luma rows per MCU row.
    ///
    /// 16 for 4:2:0/4:4:0, 8 for 4:4:4/4:2:2/grayscale.
    #[inline]
    pub fn luma_rows_per_mcu(&self) -> usize {
        #[cfg(feature = "parallel")]
        if let Some(ref ws) = self.wave_state {
            return ws.mcu_pixel_height;
        }
        self.strip.mcu_height
    }

    /// Returns `true` when the reader has a fully-materialized RGB buffer
    /// backing it (progressive JPEGs, coefficient-deblock fallbacks, exotic
    /// chroma sampling). Callers can use this to skip per-MCU-strip loops and
    /// request the whole image in a single `read_rows_*` call.
    pub fn is_buffered(&self) -> bool {
        self.buffered_rgb.is_some()
    }

    /// Returns the number of chroma rows per MCU row at native resolution.
    ///
    /// Always 8 for color images. 0 for grayscale.
    #[inline]
    pub fn chroma_rows_per_mcu(&self) -> usize {
        if self.num_components == 1 {
            return 0;
        }
        #[cfg(feature = "parallel")]
        if let Some(ref ws) = self.wave_state {
            let c_v = ws.comp_v_samps.get(1).copied().unwrap_or(1).max(1);
            return c_v * 8;
        }
        self.strip.chroma_strip_height
    }

    /// Extract gain map JPEG bytes from an UltraHDR image, if present.
    ///
    /// Returns the raw gain map JPEG as a zero-copy slice into the original
    /// JPEG data. Returns `None` for regular JPEGs without UltraHDR metadata.
    ///
    /// This allows streaming decoders to detect and access gain maps without
    /// requiring the full `ultrahdr_reader()` API.
    #[cfg(feature = "ultrahdr")]
    pub fn gain_map_jpeg(&self) -> Option<&[u8]> {
        // Parse the JPEG header markers to find gain map
        // We need a temporary parser just for marker scanning
        let mut parser = match super::parser::JpegParser::new(&self.data, u64::MAX, None) {
            Ok(p) => p,
            Err(_) => return None,
        };
        if parser.read_header().is_err() {
            return None;
        }
        let (range, _metadata) = parser.extract_gainmap_early(&self.data).ok()?;
        let (start, end) = range?;
        Some(&self.data[start..end])
    }

    /// Entropy-decode MCU rows before the crop region without IDCT.
    ///
    /// Runs the Huffman decoder for all MCU rows before `crop.mcu_row_start`,
    /// maintaining the DC predictor chain, but skips IDCT and upsampling.
    fn skip_to_crop_start(&mut self) -> Result<()> {
        let crop = match self.crop {
            Some(c) => c,
            None => return Ok(()),
        };

        if self.crop_skip_done || self.current_mcu_row >= crop.mcu_row_start {
            self.crop_skip_done = true;
            return Ok(());
        }

        // For v-subsampled images (4:2:0, 4:4:0), the first crop MCU row needs
        // chroma context from the previous MCU row's last chroma line. Without it,
        // fixup_vertical_boundary() can't correct row 0's bilinear interpolation.
        let needs_prev_context = self.strip.needs_vertical_upsample() && crop.mcu_row_start > 0;

        // For buffered mode, just advance current_row — no entropy to skip
        if self.buffered_rgb.is_some() {
            self.crop_skip_done = true;
            return Ok(());
        }

        // For coefficient mode: coefficients are already stored, just advance.
        // But for v-subsampled, IDCT+upsample the previous MCU row for chroma context.
        if self.stored_coeffs.is_some() {
            if needs_prev_context {
                self.current_mcu_row = crop.mcu_row_start - 1;
                self.mcu_row_decoded = false;
                self.decode_mcu_row()?;
            }
            self.current_mcu_row = crop.mcu_row_start;
            self.mcu_row_decoded = false;
            self.crop_skip_done = true;
            return Ok(());
        }

        // Streaming mode: entropy-decode-only (no IDCT) until near the crop.
        // For v-subsampled, stop one row early so we can IDCT+upsample it for context.
        let skip_target = if needs_prev_context {
            crop.mcu_row_start - 1
        } else {
            crop.mcu_row_start
        };

        let scan_data = &self.data[self.scan_data_start..];
        let mut decoder = EntropyDecoder::new(scan_data);
        decoder.set_lenient(self.strictness.lenient_entropy_recovery());
        decoder.set_permissive_rst(self.strictness.recovers_data_errors());

        // Set up Huffman tables
        for comp_idx in 0..self.num_components as usize {
            let (dc_idx, ac_idx) = self.table_mapping[comp_idx];
            if let Some(table) = self.dc_tables.as_ref().and_then(|t| t[dc_idx].as_ref()) {
                decoder.set_dc_table(dc_idx, table);
            }
            if let Some(table) = self.ac_tables.as_ref().and_then(|t| t[ac_idx].as_ref()) {
                decoder.set_ac_table(ac_idx, table);
            }
        }

        // Restore state if we have one
        if let Some(ref state) = self.decoder_state {
            decoder.restore_state(*state);
        }

        let mcu_cols = self.strip.mcu_cols();

        while self.current_mcu_row < skip_target {
            self.stop.check()?;
            // Decode one MCU row (entropy only, no IDCT)
            for _mcu_x in 0..mcu_cols {
                // Check for restart marker
                if self.restart_interval > 0
                    && self.mcu_count > 0
                    && self.mcu_count % self.restart_interval as u32 == 0
                {
                    decoder.align_to_byte();
                    // A cut at the boundary: the blocks below decode `Truncated`.
                    let _ = decoder.read_restart_marker_tolerant(self.next_restart_num)?;
                    self.next_restart_num = (self.next_restart_num + 1) & 7;
                    decoder.reset_dc();
                    self.prev_coeff_counts = [64; 4];
                }

                for comp_idx in 0..self.num_components as usize {
                    let h_blocks = self.strip.h_samp[comp_idx] as usize;
                    let v_blocks = self.strip.v_samp[comp_idx] as usize;
                    let (dc_idx, ac_idx) = self.table_mapping[comp_idx];

                    for _v in 0..v_blocks {
                        for _h in 0..h_blocks {
                            // Decode block but skip IDCT — just maintain DC chain
                            match decoder.decode_block_into(
                                &mut self.coeffs_buf,
                                self.prev_coeff_counts[comp_idx],
                                comp_idx,
                                dc_idx,
                                ac_idx,
                            )? {
                                ScanRead::Value(c) => {
                                    self.prev_coeff_counts[comp_idx] =
                                        self.prev_coeff_counts[comp_idx].max(c);
                                }
                                ScanRead::EndOfScan | ScanRead::Truncated => {
                                    self.missing_block()?;
                                    self.prev_coeff_counts[comp_idx] = 64;
                                }
                            }
                        }
                    }
                }

                self.mcu_count += 1;
            }

            self.current_mcu_row += 1;
        }

        self.decoder_state = Some(decoder.save_state());
        self.mcu_row_decoded = false;

        // For v-subsampled, decode the last pre-crop MCU row with full IDCT + upsample.
        // This populates prev_cb_row/prev_cr_row so fixup_vertical_boundary() can
        // correct row 0 of the first crop MCU row.
        if needs_prev_context {
            self.decode_mcu_row()?;
            self.current_mcu_row += 1;
            self.mcu_row_decoded = false;
        }

        self.crop_skip_done = true;

        Ok(())
    }

    /// Returns true if the given MCU row index is within the crop region.
    #[inline]
    fn mcu_row_in_crop(&self, mcu_row: usize) -> bool {
        match self.crop {
            Some(c) => {
                // Include one extra MCU row before crop start so the chroma
                // boundary fixup (h2v2 row0) has correct data from the
                // previous MCU row's last chroma line.
                let effective_start = c.mcu_row_start.saturating_sub(1);
                mcu_row >= effective_start && mcu_row < c.mcu_row_end
            }
            None => true,
        }
    }

    /// Decodes the current MCU row into strip buffers.
    /// Resolve per-component quantization tables.
    ///
    /// Returns owned copies in an array of 4 (Y, Cb, Cr, and a spare copy of Y).
    /// Components beyond `num_components` fall back to the Y table.
    /// Copies are returned to avoid holding a `&self` borrow that would conflict
    /// with mutable access to `self.strip` and `self.coeffs_buf` in the MCU loop.
    fn resolve_quant_tables(&self) -> Result<[[u16; 64]; 4]> {
        let quant_y = self.quant_tables[self.quant_indices[0]]
            .ok_or_else(|| Error::internal("missing Y quantization table"))?;
        let quant_cb = if self.num_components > 1 {
            self.quant_tables[self.quant_indices[1]]
                .ok_or_else(|| Error::internal("missing Cb quantization table"))?
        } else {
            quant_y
        };
        let quant_cr = if self.num_components > 2 {
            self.quant_tables[self.quant_indices[2]]
                .ok_or_else(|| Error::internal("missing Cr quantization table"))?
        } else {
            quant_y
        };
        Ok([quant_y, quant_cb, quant_cr, quant_y])
    }

    fn decode_mcu_row(&mut self) -> Result<()> {
        self.stop.check()?;
        if self.mcu_row_decoded {
            return Ok(());
        }

        // Dispatch to coefficient-based path if we have stored coefficients
        if self.stored_coeffs.is_some() {
            return self.decode_mcu_row_from_coefficients();
        }

        // Always create decoder from the full scan data slice
        let scan_data = &self.data[self.scan_data_start..];
        let mut decoder = EntropyDecoder::new(scan_data);
        decoder.set_lenient(self.strictness.lenient_entropy_recovery());
        decoder.set_permissive_rst(self.strictness.recovers_data_errors());

        // Set up Huffman tables first (before restoring state)
        for comp_idx in 0..self.num_components as usize {
            let (dc_idx, ac_idx) = self.table_mapping[comp_idx];

            if let Some(table) = self.dc_tables.as_ref().and_then(|t| t[dc_idx].as_ref()) {
                decoder.set_dc_table(dc_idx, table);
            }
            if let Some(table) = self.ac_tables.as_ref().and_then(|t| t[ac_idx].as_ref()) {
                decoder.set_ac_table(ac_idx, table);
            }
        }

        // Restore full decoder state if we have one (includes bit buffer position)
        if let Some(ref state) = self.decoder_state {
            decoder.restore_state(*state);
        }

        let quant_refs = self.resolve_quant_tables()?;

        let mcu_cols = self.strip.mcu_cols();

        // Decode one MCU row
        for mcu_x in 0..mcu_cols {
            // Check for restart marker
            if self.restart_interval > 0
                && self.mcu_count > 0
                && self.mcu_count % self.restart_interval as u32 == 0
            {
                decoder.align_to_byte();
                // A cut at the boundary: the blocks below decode `Truncated`
                // and are emitted as zero blocks.
                let _ = decoder.read_restart_marker_tolerant(self.next_restart_num)?;
                self.next_restart_num = (self.next_restart_num + 1) & 7;
                decoder.reset_dc();
                self.prev_coeff_counts = [64; 4];
            }

            // Decode each component's blocks
            let do_idct = self.mcu_row_in_crop(self.current_mcu_row);

            for comp_idx in 0..self.num_components as usize {
                let h_blocks = self.strip.h_samp[comp_idx] as usize;
                let v_blocks = self.strip.v_samp[comp_idx] as usize;

                let (dc_idx, ac_idx) = self.table_mapping[comp_idx];
                let quant = &quant_refs[comp_idx];

                for v in 0..v_blocks {
                    for h in 0..h_blocks {
                        let coeff_count = match decoder.decode_block_into(
                            &mut self.coeffs_buf,
                            self.prev_coeff_counts[comp_idx],
                            comp_idx,
                            dc_idx,
                            ac_idx,
                        )? {
                            ScanRead::Value(c) => c,
                            ScanRead::EndOfScan | ScanRead::Truncated => {
                                self.missing_block()?;
                                // Emit the documented zero block. `continue`
                                // skipped the IDCT and served whatever the
                                // previous MCU row had left in the strip (#92).
                                self.prev_coeff_counts[comp_idx] = 64;
                                self.coeffs_buf = [0i16; 64];
                                1
                            }
                        };
                        self.prev_coeff_counts[comp_idx] =
                            self.prev_coeff_counts[comp_idx].max(coeff_count);

                        if do_idct {
                            self.strip.idct_block(
                                comp_idx,
                                mcu_x,
                                h,
                                v,
                                &self.coeffs_buf,
                                coeff_count,
                                quant,
                            );
                        }
                    }
                }
            }

            self.mcu_count += 1;
        }
        self.check_scan_end(&scan_data[decoder.position()..])?;

        // Save full state for next MCU row (includes bit buffer position)
        self.decoder_state = Some(decoder.save_state());

        // Upsample chroma only if this MCU row is in the crop
        if self.mcu_row_in_crop(self.current_mcu_row) {
            // Edge-replicate the last real chroma row/column over MCU padding so
            // the upsampler doesn't interpolate with IDCT-rounded padding data.
            self.strip.truncate_chroma_padding(
                self.width as usize,
                self.height as usize,
                self.current_mcu_row,
            );

            if !self.native_output {
                self.strip.upsample_chroma();
            }
        }

        self.mcu_row_decoded = true;

        Ok(())
    }

    /// Apply configured restart-number recovery to the incremental slice reader.
    #[cfg(feature = "zencodec")]
    pub(crate) fn set_incremental_strictness(&mut self, strictness: super::Strictness) {
        self.strictness = strictness;
    }

    /// Attempt to decode one MCU row from an incremental scan slice.
    ///
    /// If there is enough data in `scan_slice` to complete the MCU row:
    /// - Decodes blocks, runs IDCT, upsamples chroma, and marks `mcu_row_decoded = true`.
    /// - Sets `self.decoder_state` position to 0 and returns `Ok(Some(bytes_consumed))`.
    ///
    /// If `scan_slice` ran out of data mid-row (or `is_overread()` is true):
    /// - Rolls back all state cleanly (`decoder_state`, `mcu_count`, `prev_coeff_counts`, `next_restart_num`).
    /// - Returns `Ok(None)` so the caller can push more input data and retry.
    #[cfg(feature = "zencodec")]
    pub(crate) fn decode_mcu_row_slice(
        &mut self,
        scan_slice: &[u8],
        is_eof: bool,
        stop: &dyn enough::Stop,
    ) -> Result<Option<usize>> {
        if self.mcu_row_decoded {
            return Ok(Some(0));
        }

        // Save state for clean rollback if data ends mid-row
        let saved_state = self.decoder_state;
        let saved_mcu_count = self.mcu_count;
        let saved_prev_coeff = self.prev_coeff_counts;
        let saved_coeffs = self.coeffs_buf;
        let saved_restart_num = self.next_restart_num;

        let mut decoder = EntropyDecoder::new(scan_slice);
        decoder.set_lenient(self.strictness.lenient_entropy_recovery());
        decoder.set_permissive_rst(self.strictness.recovers_data_errors());

        // Set up Huffman tables first (before restoring state)
        for comp_idx in 0..self.num_components as usize {
            let (dc_idx, ac_idx) = self.table_mapping[comp_idx];

            if let Some(table) = self.dc_tables.as_ref().and_then(|t| t[dc_idx].as_ref()) {
                decoder.set_dc_table(dc_idx, table);
            }
            if let Some(table) = self.ac_tables.as_ref().and_then(|t| t[ac_idx].as_ref()) {
                decoder.set_ac_table(ac_idx, table);
            }
        }

        // Restore full decoder state if we have one
        if let Some(ref state) = self.decoder_state {
            decoder.restore_state(*state);
        }

        let quant_refs = self.resolve_quant_tables()?;
        let mcu_cols = self.strip.mcu_cols();
        let is_last_row = self.is_last_mcu_row();

        let mut hit_truncation = false;

        'mcu_loop: for mcu_x in 0..mcu_cols {
            stop.check()?;
            // Check for restart marker
            if self.restart_interval > 0
                && self.mcu_count > 0
                && self.mcu_count % self.restart_interval as u32 == 0
            {
                decoder.align_to_byte();
                match decoder.read_restart_marker_tolerant(self.next_restart_num) {
                    Ok(_) => {
                        self.next_restart_num = (self.next_restart_num + 1) & 7;
                        decoder.reset_dc();
                        self.prev_coeff_counts = [64; 4];
                    }
                    Err(e) => return Err(e),
                }
            }

            let do_idct = self.mcu_row_in_crop(self.current_mcu_row);

            for comp_idx in 0..self.num_components as usize {
                let h_blocks = self.strip.h_samp[comp_idx] as usize;
                let v_blocks = self.strip.v_samp[comp_idx] as usize;

                let (dc_idx, ac_idx) = self.table_mapping[comp_idx];
                let quant = &quant_refs[comp_idx];

                for v in 0..v_blocks {
                    for h in 0..h_blocks {
                        let coeff_count = match decoder.decode_block_into(
                            &mut self.coeffs_buf,
                            self.prev_coeff_counts[comp_idx],
                            comp_idx,
                            dc_idx,
                            ac_idx,
                        )? {
                            ScanRead::Value(c) => c,
                            ScanRead::Truncated if !is_eof => {
                                hit_truncation = true;
                                break 'mcu_loop;
                            }
                            ScanRead::Truncated => {
                                self.prev_coeff_counts[comp_idx] = 64;
                                self.coeffs_buf = [0i16; 64];
                                1
                            }
                            ScanRead::EndOfScan => {
                                if !is_last_row && !is_eof {
                                    hit_truncation = true;
                                    break 'mcu_loop;
                                }
                                self.prev_coeff_counts[comp_idx] = 64;
                                self.coeffs_buf = [0i16; 64];
                                1
                            }
                        };
                        self.prev_coeff_counts[comp_idx] =
                            self.prev_coeff_counts[comp_idx].max(coeff_count);

                        if do_idct {
                            self.strip.idct_block(
                                comp_idx,
                                mcu_x,
                                h,
                                v,
                                &self.coeffs_buf,
                                coeff_count,
                                quant,
                            );
                        }
                    }
                }
            }

            self.mcu_count += 1;
        }

        // If block decoding was truncated or bit reader overread without EOF, we cannot finish this row
        if hit_truncation || (!is_eof && decoder.is_overread()) {
            // Roll back all state
            self.decoder_state = saved_state;
            self.mcu_count = saved_mcu_count;
            self.prev_coeff_counts = saved_prev_coeff;
            self.coeffs_buf = saved_coeffs;
            self.next_restart_num = saved_restart_num;
            return Ok(None);
        }

        // Successfully decoded the row!
        let mut new_state = decoder.save_state();
        let start_pos = saved_state.map_or(0, |s| s.position());
        let end_pos = new_state.position();
        let bytes_consumed = end_pos.saturating_sub(start_pos).min(scan_slice.len());
        new_state.advance_buffer_by(end_pos);
        self.decoder_state = Some(new_state);

        if self.mcu_row_in_crop(self.current_mcu_row) {
            self.strip.truncate_chroma_padding(
                self.width as usize,
                self.height as usize,
                self.current_mcu_row,
            );

            if !self.native_output {
                self.strip.upsample_chroma();
            }
        }

        self.mcu_row_decoded = true;
        Ok(Some(bytes_consumed))
    }

    #[cfg(feature = "zencodec")]
    pub(crate) fn direct_rows_before_halo(&self) -> usize {
        let remaining =
            (self.height as usize - self.current_row).min(self.strip.mcu_height - self.row_in_mcu);
        if self.incremental_needs_halo() {
            remaining.saturating_sub(1)
        } else {
            remaining
        }
    }

    #[cfg(feature = "zencodec")]
    pub(crate) fn incremental_needs_halo(&self) -> bool {
        !self.native_output
            && self.strip.needs_vertical_upsample()
            && self.strip.chroma_upsampling != super::ChromaUpsampling::NearestNeighbor
            && !self.is_last_mcu_row()
            && !self.next_mcu_preloaded
    }

    /// Supply one future MCU row before emitting the current strip's last RGB
    /// row. Only the saved bottom luma and chroma seam survive input starvation.
    #[cfg(feature = "zencodec")]
    pub(crate) fn prepare_incremental_halo(
        &mut self,
        bytes: &[u8],
        eof: bool,
        stop: &dyn enough::Stop,
    ) -> Result<Option<usize>> {
        if !self.incremental_needs_halo() {
            return Ok(Some(0));
        }
        if !self.incremental_halo_pending {
            self.strip.save_deferred_y_row();
            self.incremental_halo_pending = true;
        }
        self.current_mcu_row += 1;
        self.mcu_row_decoded = false;
        // Keep previous-strip context intact until the new row is complete.
        self.native_output = true;
        let result = self.decode_mcu_row_slice(bytes, eof, stop);
        self.native_output = false;
        self.current_mcu_row -= 1;
        self.mcu_row_decoded = true;
        if result.as_ref().is_ok_and(|r| r.is_some()) {
            self.strip.compute_deferred_bottom();
            self.strip.upsample_chroma();
            self.next_mcu_preloaded = true;
            self.incremental_halo_pending = false;
        }
        result
    }

    /// Decode an MCU row from pre-stored coefficients (no entropy decoding).
    ///
    /// Reads blocks from `self.stored_coeffs`, applies IDCT via the strip
    /// processor, then upsamples chroma. Used for decode-time transforms.
    fn decode_mcu_row_from_coefficients(&mut self) -> Result<()> {
        // Skip IDCT entirely if this MCU row is outside the crop
        if !self.mcu_row_in_crop(self.current_mcu_row) {
            self.mcu_row_decoded = true;
            return Ok(());
        }

        let quant_refs = self.resolve_quant_tables()?;

        let mcu_cols = self.strip.mcu_cols();
        let coeffs = self.stored_coeffs.as_ref().unwrap();

        for mcu_x in 0..mcu_cols {
            for comp_idx in 0..self.num_components as usize {
                let h_blocks = self.strip.h_samp[comp_idx] as usize;
                let v_blocks = self.strip.v_samp[comp_idx] as usize;
                let quant = &quant_refs[comp_idx];
                let blocks_wide = coeffs.components[comp_idx].blocks_wide;

                for v in 0..v_blocks {
                    for h in 0..h_blocks {
                        let by = self.current_mcu_row * v_blocks + v;
                        let bx = mcu_x * h_blocks + h;
                        let block_idx = by * blocks_wide + bx;

                        let block = coeffs.components[comp_idx].block(block_idx);
                        self.coeffs_buf.copy_from_slice(block);

                        // Count non-zero coefficients for tiered IDCT
                        let coeff_count = if block.iter().all(|&c| c == 0) {
                            0
                        } else {
                            // Find the highest non-zero position + 1
                            block
                                .iter()
                                .rposition(|&c| c != 0)
                                .map(|p| (p + 1) as u8)
                                .unwrap_or(0)
                        };

                        self.strip.idct_block(
                            comp_idx,
                            mcu_x,
                            h,
                            v,
                            &self.coeffs_buf,
                            coeff_count,
                            quant,
                        );
                    }
                }
            }
        }

        // Peek ahead: IDCT first chroma block row of next MCU for bottom context
        if self.strip.needs_vertical_upsample() && !self.is_last_mcu_row() {
            self.peek_next_chroma_row(&quant_refs);
        }

        // Edge-replicate the last real chroma row/column over MCU padding so
        // the upsampler doesn't interpolate with IDCT-rounded padding data.
        // Vertical: only affects the last MCU row. Horizontal: affects any
        // MCU row where image width is not MCU-aligned. Both are handled
        // inside truncate_chroma_padding with early-return when no-op.
        self.strip.truncate_chroma_padding(
            self.width as usize,
            self.height as usize,
            self.current_mcu_row,
        );

        // Upsample chroma if needed
        self.strip.upsample_chroma();
        self.mcu_row_decoded = true;

        Ok(())
    }

    /// IDCT the first chroma block row of the next MCU row from stored coefficients.
    ///
    /// Writes the results into `strip.next_cb_row` / `strip.next_cr_row` for
    /// bottom boundary fixup during upsampling.
    fn peek_next_chroma_row(&mut self, quant_refs: &[[u16; 64]; 4]) {
        let mcu_cols = self.strip.mcu_cols();
        let coeffs = self.stored_coeffs.as_ref().unwrap();
        let next_mcu_row = self.current_mcu_row + 1;

        for comp_idx in 1..self.num_components as usize {
            let v_blocks = self.strip.v_samp[comp_idx] as usize;
            let h_blocks = self.strip.h_samp[comp_idx] as usize;
            let blocks_wide = coeffs.components[comp_idx].blocks_wide;
            let by = next_mcu_row * v_blocks; // first block row of next MCU
            let quant = &quant_refs[comp_idx];

            let next_row = if comp_idx == 1 {
                &mut self.strip.next_cb_row
            } else {
                &mut self.strip.next_cr_row
            };

            for mcu_x in 0..mcu_cols {
                for h in 0..h_blocks {
                    let bx = mcu_x * h_blocks + h;
                    let block_idx = by * blocks_wide + bx;
                    let block = coeffs.components[comp_idx].block(block_idx);

                    let coeff_count = if block.iter().all(|&c| c == 0) {
                        0
                    } else {
                        block
                            .iter()
                            .rposition(|&c| c != 0)
                            .map(|p| (p + 1) as u8)
                            .unwrap_or(0)
                    };

                    let x_offset = mcu_x * h_blocks * 8 + h * 8;

                    {
                        // Always route through the real IDCT — it has its own
                        // DC-only fast path (`idct_int_dc_only`), so a
                        // hand-rolled shortcut here buys nothing and can only
                        // drift from the strip's own reconstruction. It did:
                        // this used to special-case `coeff_count <= 1` as
                        // `((dc * quant[0]) + 1024) >> 11`, but a DC-only IDCT
                        // is `(dc + 4 + 1024) >> 3` — wrong shift (11 vs 3) and
                        // no rounding term, so neutral chroma (dequantized
                        // DC ~ 0) peeked as 0 instead of 128. Smooth chroma
                        // quantizes to DC-only constantly, so every real photo
                        // hit it (waterhouse.jpg: 76/255 on the last row of
                        // every MCU row) while high-frequency synthetic test
                        // images never did.
                        let mut temp_coeffs = [0i16; 64];
                        temp_coeffs.copy_from_slice(block);
                        let mut dequant_buf = [0i32; 64];
                        crate::quant::dequantize_unzigzag_i32_into_partial(
                            &temp_coeffs,
                            quant,
                            &mut dequant_buf,
                            coeff_count,
                        );
                        let mut temp_pixels = [0i16; 64];
                        if crate::decode::precision::is_12_bit(self.precision) {
                            super::idct_int::idct_libjpeg_precision::<12>(
                                &dequant_buf,
                                &mut temp_pixels,
                                8,
                            );
                        } else {
                            match self.strip.idct_method {
                                super::IdctMethod::Libjpeg => {
                                    super::idct_int::idct_int_tiered_libjpeg(
                                        &mut dequant_buf,
                                        &mut temp_pixels,
                                        8,
                                        coeff_count,
                                    );
                                }
                                super::IdctMethod::Jpegli => {
                                    super::idct_int::idct_int_tiered(
                                        &mut dequant_buf,
                                        &mut temp_pixels,
                                        8,
                                        coeff_count,
                                    );
                                }
                                super::IdctMethod::LibjpegFast => {
                                    super::idct_int::idct_int_ifast_zigzag(
                                        &temp_coeffs,
                                        coeff_count,
                                        &super::idct_int::ifast_multipliers(quant),
                                        &mut temp_pixels,
                                        8,
                                    );
                                }
                            }
                        }
                        for px in 0..8 {
                            if x_offset + px < next_row.len() {
                                next_row[x_offset + px] = temp_pixels[px];
                            }
                        }
                    }
                }
            }
        }

        self.strip.truncate_next_row_padding(self.width as usize);
        self.strip.has_next_context = true;
    }

    /// A block the scan ends before: zero-filled at recovering levels, as the
    /// one-shot decoder does; Strict refuses the file there.
    fn missing_block(&self) -> Result<()> {
        if self.strictness.recovers_data_errors() {
            Ok(())
        } else {
            Err(Error::invalid_jpeg_data("scan data truncated"))
        }
    }

    /// After the last MCU row, Strict requires a marker (EOI, or the next
    /// segment) after the scan's padding bits, as the one-shot decoder's
    /// marker read does. `rest` is the scan data the entropy decoder has not
    /// loaded; it stops at a marker, so only padding bytes precede one. Only
    /// the last row searches it: a search per row would read the rest of the
    /// scan once per MCU row.
    fn check_scan_end(&self, rest: &[u8]) -> Result<()> {
        if self.strictness.recovers_data_errors() || !self.is_last_mcu_row() {
            return Ok(());
        }
        let marker = rest
            .windows(2)
            .any(|w| w[0] == 0xFF && !matches!(w[1], 0x00 | 0xFF));
        if marker {
            Ok(())
        } else {
            Err(Error::truncated_data("marker data"))
        }
    }

    /// Returns true if this is the last MCU row of the image.
    fn is_last_mcu_row(&self) -> bool {
        let mcu_height = self.strip.mcu_height;
        let total_mcu_rows = (self.height as usize + mcu_height - 1) / mcu_height;
        self.current_mcu_row + 1 >= total_mcu_rows
    }

    /// Initialize crop state: skip MCU rows before the crop, set row_in_mcu.
    ///
    /// Must be called before the first `ensure_row_ready()`.
    fn ensure_crop_initialized(&mut self) -> Result<()> {
        if self.crop.is_some() && !self.crop_skip_done {
            self.skip_to_crop_start()?;
            // Set row_in_mcu to the first crop row within the first crop MCU row
            let crop = self.crop.unwrap();
            self.row_in_mcu = crop.y as usize - crop.mcu_row_start * self.strip.mcu_height;
        }
        Ok(())
    }

    /// Ensure the current row is ready to read.
    ///
    /// Decodes the current MCU row if needed, then for the streaming path
    /// (non-coefficient), pre-decodes the next MCU row when about to read
    /// the last row of the current MCU, providing correct bottom chroma context.
    fn ensure_row_ready(&mut self) -> Result<()> {
        self.decode_mcu_row()?;

        // Streaming bottom fixup: when about to read the last row, decode the
        // next MCU row first to get correct bottom chroma interpolation.
        if self.row_in_mcu == self.strip.mcu_height - 1
            && self.strip.needs_vertical_upsample()
            && self.strip.chroma_upsampling != super::ChromaUpsampling::NearestNeighbor
            && !self.strip.has_deferred_bottom
            && !self.is_last_mcu_row()
            && self.stored_coeffs.is_none()
        {
            self.prepare_streaming_bottom()?;
        }

        Ok(())
    }

    /// Pre-decode the next MCU row for streaming bottom-boundary fixup.
    ///
    /// 1. Save current last Y row into deferred buffer
    /// 2. Decode next MCU row (entropy + IDCT)
    /// 3. Compute corrected bottom chroma using prev_cb_row + cb_strip[0]
    /// 4. Upsample the next MCU (so it's ready when we advance)
    /// 5. Mark next MCU as preloaded
    fn prepare_streaming_bottom(&mut self) -> Result<()> {
        // 1. Save the Y row for the last output row of the current MCU
        self.strip.save_deferred_y_row();

        // 2. Compute corrected bottom chroma BEFORE the next decode overwrites prev_cb_row.
        // At this point:
        //   prev_cb_row = last chroma row of current MCU (from save_last_chroma_row)
        //   We need to decode the next MCU to get cb_strip[0] as the neighbor.

        // Decode next MCU row's entropy data + IDCT into strip buffers
        self.current_mcu_row += 1;
        self.mcu_row_decoded = false;

        // Save/restore state so we can call decode_mcu_row_streaming
        self.decode_mcu_row_streaming()?;

        // 3. Edge-replicate the next MCU row's padding first: the corrected
        //    bottom row below interpolates against its first chroma row, and
        //    that row's horizontal padding must not reach the last column.
        self.strip.truncate_chroma_padding(
            self.width as usize,
            self.height as usize,
            self.current_mcu_row,
        );

        // 4. Now cb_strip[0] has the first chroma row of the next MCU.
        //    prev_cb_row still has the last chroma row of the previous MCU.
        //    Compute the corrected bottom chroma.
        self.strip.compute_deferred_bottom();

        // 5. Upsample the next MCU row (top boundary fixup uses prev_cb_row)
        self.strip.upsample_chroma();

        // 6. Mark state
        self.current_mcu_row -= 1; // Restore to current MCU row
        self.next_mcu_preloaded = true;
        self.mcu_row_decoded = true; // Current MCU is still decoded

        Ok(())
    }

    /// Decode entropy data + IDCT for the current MCU row (streaming only).
    ///
    /// This is the entropy decode + IDCT portion of `decode_mcu_row` without
    /// the upsample step. Used by `prepare_streaming_bottom` to decode the
    /// next MCU row separately from upsampling.
    fn decode_mcu_row_streaming(&mut self) -> Result<()> {
        self.decode_blocks(StripProcessor::idct_block)
    }

    // The integer route consumes blocks immediately. Float reconstruction
    // needs all statistics for the current MCU row before its first IDCT.
    fn decode_blocks(
        &mut self,
        mut emit: impl FnMut(
            &mut StripProcessor,
            usize,
            usize,
            usize,
            usize,
            &[i16; 64],
            u8,
            &[u16; 64],
        ),
    ) -> Result<()> {
        let scan_data = &self.data[self.scan_data_start..];
        let mut decoder = EntropyDecoder::new(scan_data);
        decoder.set_lenient(self.strictness.lenient_entropy_recovery());
        decoder.set_permissive_rst(self.strictness.recovers_data_errors());

        for comp_idx in 0..self.num_components as usize {
            let (dc_idx, ac_idx) = self.table_mapping[comp_idx];
            if let Some(table) = self.dc_tables.as_ref().and_then(|t| t[dc_idx].as_ref()) {
                decoder.set_dc_table(dc_idx, table);
            }
            if let Some(table) = self.ac_tables.as_ref().and_then(|t| t[ac_idx].as_ref()) {
                decoder.set_ac_table(ac_idx, table);
            }
        }

        if let Some(ref state) = self.decoder_state {
            decoder.restore_state(*state);
        }

        let quant_refs = self.resolve_quant_tables()?;
        let mcu_cols = self.strip.mcu_cols();

        for mcu_x in 0..mcu_cols {
            self.stop.check()?;
            if self.restart_interval > 0
                && self.mcu_count > 0
                && self.mcu_count % self.restart_interval as u32 == 0
            {
                decoder.align_to_byte();
                // A cut at the boundary: the blocks below decode `Truncated`
                // and are emitted as zero blocks.
                let _ = decoder.read_restart_marker_tolerant(self.next_restart_num)?;
                self.next_restart_num = (self.next_restart_num + 1) & 7;
                decoder.reset_dc();
                self.prev_coeff_counts = [64; 4];
            }

            for comp_idx in 0..self.num_components as usize {
                let h_blocks = self.strip.h_samp[comp_idx] as usize;
                let v_blocks = self.strip.v_samp[comp_idx] as usize;
                let (dc_idx, ac_idx) = self.table_mapping[comp_idx];
                let quant = &quant_refs[comp_idx];

                for v in 0..v_blocks {
                    for h in 0..h_blocks {
                        let coeff_count = match decoder.decode_block_into(
                            &mut self.coeffs_buf,
                            self.prev_coeff_counts[comp_idx],
                            comp_idx,
                            dc_idx,
                            ac_idx,
                        )? {
                            ScanRead::Value(c) => c,
                            ScanRead::EndOfScan | ScanRead::Truncated => {
                                self.missing_block()?;
                                // Emit the documented zero block. `continue`
                                // skipped the IDCT and served whatever the
                                // previous MCU row had left in the strip (#92).
                                self.prev_coeff_counts[comp_idx] = 64;
                                self.coeffs_buf = [0i16; 64];
                                1
                            }
                        };
                        self.prev_coeff_counts[comp_idx] =
                            self.prev_coeff_counts[comp_idx].max(coeff_count);

                        emit(
                            &mut self.strip,
                            comp_idx,
                            mcu_x,
                            h,
                            v,
                            &self.coeffs_buf,
                            coeff_count,
                            quant,
                        );
                    }
                }
            }

            self.mcu_count += 1;
        }
        self.check_scan_end(&scan_data[decoder.position()..])?;

        self.decoder_state = Some(decoder.save_state());
        Ok(())
    }

    /// Advances to the next MCU row.
    fn advance_mcu_row(&mut self) {
        self.current_mcu_row += 1;
        self.row_in_mcu = 0;
        self.strip.has_deferred_bottom = false;
        if self.next_mcu_preloaded {
            self.mcu_row_decoded = true;
            self.next_mcu_preloaded = false;
        } else {
            self.mcu_row_decoded = false;
        }
    }

    /// Shared geometry + bounds check for the buffered (progressive) serve
    /// path. Every interleaved-format `read_rows_*` method that serves from
    /// `buffered_rgb` computed the same source-row stride and validated the
    /// same buffer-size bound before its format-specific copy loop; this is
    /// the single copy. Returns `(bpp, src_row_bytes, crop_y)`.
    ///
    /// `#[inline]` and progressive-only, so it lowers to the same code the
    /// open-coded prologue did and never touches the streaming hot path.
    #[inline]
    fn buffered_geometry(
        &self,
        buffer_len: usize,
        out_height: usize,
    ) -> Result<(usize, usize, usize)> {
        let bpp = if self.num_components == 1 { 1 } else { 3 };
        let src_row_bytes = self.width as usize * bpp;
        let crop_y = self.crop.map_or(0, |c| c.y as usize);
        if (crop_y + out_height) * src_row_bytes > buffer_len {
            return Err(Error::internal(
                "buffered RGB data too small for image dimensions",
            ));
        }
        Ok((bpp, src_row_bytes, crop_y))
    }

    /// Serve luma reads of a buffered YCbCr frame from `config`, which must
    /// decode the image `buffered_rgb` holds, with gray output.
    pub(super) fn set_luma_decode(&mut self, config: super::DecodeConfig) {
        self.luma_decode = Some(Box::new(config));
    }

    /// Attach the JPEG a reader built from decoded coefficients reads from.
    pub(super) fn attach_data(&mut self, data: Cow<'a, [u8]>) {
        self.component_ids = frame_component_ids(&data);
        self.data = data;
    }

    /// Every read other than the float row reads starts here. Float rows read
    /// ahead of the row cursor, so once one is read the others refuse. A
    /// reader that reconstructs float rows in another orientation becomes
    /// the ordinary post-IDCT transform reader on its first other read.
    fn leave_float_rows(&mut self) -> Result<()> {
        self.stop.check()?;
        if self.float.is_some() {
            return Err(Error::invalid_state("cannot switch from float rows"));
        }
        if self.fallback_failed {
            return Err(Error::invalid_state("interrupted integer fallback"));
        }
        if let Some(config) = self.integer_fallback.take() {
            self.stored_coeffs = None;
            let data = core::mem::replace(&mut self.data, Cow::Borrowed(&[]));
            let result = match data {
                Cow::Borrowed(data) => config.scanline_reader_stopped(data, self.stop),
                owned => config.scanline_reader_cow(owned),
            };
            let mut reader = match result {
                Ok(reader) => reader,
                Err(err) => {
                    self.fallback_failed = true;
                    return Err(err);
                }
            };
            reader.stop = self.stop;
            reader.progress = self.progress;
            reader.pool_guard = self.pool_guard.take();
            *self = reader;
        }
        Ok(())
    }

    /// Drive one `read_rows_*` call: for each of up to `max_rows` output
    /// rows, hand `emit(i, row)` that row's source, already cropped to the
    /// output columns. Every read method is this loop plus one conversion,
    /// so the reader modes (streaming, coefficient, buffered, wave) serve
    /// every method the same way.
    ///
    /// `gray` reads derive from the luma: under `Boundary4Tap` their rows are
    /// filtered as gray, as one-shot gray output is.
    fn read_rows_with(
        &mut self,
        max_rows: usize,
        gray: bool,
        emit: impl FnMut(usize, RowSrc<'_>),
    ) -> Result<usize> {
        self.leave_float_rows()?;
        if self.native_output {
            return Err(Error::invalid_state(
                "native planar mode requires native strip reads",
            ));
        }
        // As decode(Gray), jpegli and libjpeg-turbo: CMYK has no luma short of
        // an unmanaged CMYK->RGB conversion.
        if gray && matches!(self.color_model, ColorModel::Cmyk | ColorModel::Ycck) {
            return Err(Error::unsupported_feature(
                "unsupported color conversion: CMYK/YCCK to gray",
            ));
        }
        let kind = if gray { RowKind::Gray } else { RowKind::Rgb };
        self.read_component_rows_with(max_rows, kind, emit)
    }

    fn read_component_rows_with(
        &mut self,
        max_rows: usize,
        kind: RowKind,
        mut emit: impl FnMut(usize, RowSrc<'_>),
    ) -> Result<usize> {
        self.leave_float_rows()?;
        let raw = kind == RowKind::Components;
        if !raw && self.color_model == ColorModel::Unknown {
            return Err(Error::unsupported_feature(
                "unknown component color space: use read_rows_components16",
            ));
        }
        let out_width = self.width() as usize;
        let out_height = self.height() as usize;
        let crop_x = self.crop.map_or(0, |c| c.x as usize);
        let crop_y = self.crop.map_or(0, |c| c.y as usize);
        let cols = crop_x..crop_x + out_width;
        let mut n = 0;

        if let Some(taps) = self.deblock_strength {
            return self.read_deblocked_rows(max_rows, kind, taps, emit);
        }

        if let Some(samples) = &self.buffered_native {
            let channels = self.num_components as usize;
            while n < max_rows && self.current_row < out_height {
                self.stop.check()?;
                let start = ((crop_y + self.current_row) * self.width as usize + crop_x) * channels;
                emit(
                    n,
                    RowSrc::Native(
                        &samples[start..start + out_width * channels],
                        channels,
                        self.color_model,
                    ),
                );
                n += 1;
                self.current_row += 1;
                if let Some(progress) = self.progress {
                    progress.advance(1);
                }
            }
            return Ok(n);
        }

        if let Some(source) = &mut self.component_rows {
            let channels = self.num_components as usize;
            while n < max_rows && self.current_row < out_height {
                self.stop.check()?;
                while source.current_row <= crop_y + self.current_row {
                    source.next_row(&self.data, self.stop)?;
                }
                emit(
                    n,
                    RowSrc::Native(
                        &source.row[crop_x * channels..(crop_x + out_width) * channels],
                        channels,
                        self.color_model,
                    ),
                );
                n += 1;
                self.current_row += 1;
                if let Some(progress) = self.progress {
                    progress.advance(1);
                }
            }
            return Ok(n);
        }

        if let Some(predictive) = &mut self.predictive {
            let channels = self.num_components as usize;
            while n < max_rows && self.current_row < out_height {
                self.stop.check()?;
                let source_y = crop_y + self.current_row;
                while predictive.current_row() <= source_y {
                    predictive.next_row(&self.data, self.stop)?;
                }
                emit(
                    n,
                    RowSrc::Native(
                        &predictive.row[crop_x * channels..(crop_x + out_width) * channels],
                        channels,
                        self.color_model,
                    ),
                );
                n += 1;
                self.current_row += 1;
                if let Some(progress) = self.progress {
                    progress.advance(1);
                }
            }
            return Ok(n);
        }

        // Wave-parallel reader: one wave of restart segments at a time, as
        // decoded RGB rows or, for reads that need them, as planes.
        #[cfg(feature = "parallel")]
        if matches!(self.wave_rows, WaveRows::Planar) {
            return self.read_wave_plane_rows(max_rows, cols, crop_y, emit);
        }
        #[cfg(feature = "parallel")]
        if self.is_wave_only() {
            let row_bytes = self.width as usize * 3;
            while n < max_rows && self.current_row < out_height {
                self.stop.check()?;
                let image_row = crop_y + self.current_row;
                while image_row >= self.wave_first_row + self.wave_row_count {
                    let next = self.wave_next_seg;
                    self.decode_next_wave()?;
                    if self.wave_next_seg == next {
                        return Err(Error::internal("wave decode ended before the last row"));
                    }
                }
                let off = (image_row - self.wave_first_row) * row_bytes + crop_x * 3;
                let WaveRows::Rgb(buf) = &self.wave_rows else {
                    unreachable!()
                };
                emit(n, RowSrc::Rgb8(&buf[off..off + out_width * 3]));
                n += 1;
                self.current_row += 1;
                if let Some(progress) = self.progress {
                    progress.advance(1);
                }
            }
            return Ok(n);
        }

        // A YCbCr frame's gray output is its Y plane, not the luma of the RGB
        // held below: decode it the first time a luma read asks for it.
        if kind == RowKind::Gray
            && let Some(config) = &self.luma_decode
        {
            let rows = max_rows.min(out_height - self.current_row);
            if rows > 0 && self.buffered_luma.is_none() {
                let held = self.buffered_rgb.as_ref().map_or(0, Vec::len);
                self.buffered_luma = Some(decode_luma(config, &self.data, self.stop, held)?);
            }
            let luma = self.buffered_luma.as_deref().unwrap_or_default();
            let width = self.width as usize;
            for _ in 0..rows {
                self.stop.check()?;
                let off = (crop_y + self.current_row) * width + crop_x;
                let row = luma.get(off..off + out_width);
                emit(
                    n,
                    RowSrc::Gray8(row.ok_or_else(|| Error::internal("luma rows short"))?),
                );
                n += 1;
                self.current_row += 1;
                if let Some(progress) = self.progress {
                    progress.advance(1);
                }
            }
            return Ok(n);
        }

        // Buffered reader: the whole image, decoded up front.
        if let Some(buffer) = &self.buffered_rgb {
            let (bpp, row_bytes, _) = self.buffered_geometry(buffer.len(), out_height)?;
            while n < max_rows && self.current_row < out_height {
                self.stop.check()?;
                let off = (crop_y + self.current_row) * row_bytes + crop_x * bpp;
                let src = &buffer[off..off + out_width * bpp];
                emit(
                    n,
                    if bpp == 1 {
                        RowSrc::Gray8(src)
                    } else {
                        RowSrc::Rgb8(src)
                    },
                );
                n += 1;
                self.current_row += 1;
                if let Some(progress) = self.progress {
                    progress.advance(1);
                }
            }
            return Ok(n);
        }

        // Streaming and coefficient readers: one strip (MCU row) of planes.
        #[cfg(feature = "parallel")]
        if self.strip_needs_wave_sync {
            self.sync_strip_from_wave_planar()?;
        }
        self.ensure_crop_initialized()?;
        let strip_cols = (self.width as usize).min(self.strip.strip_width);
        while n < max_rows && self.current_row < out_height {
            self.stop.check()?;
            self.ensure_row_ready()?;
            let row = if self.num_components == 1 {
                RowSrc::Planes(
                    &self.strip.y_row(self.row_in_mcu, strip_cols)[cols.clone()],
                    &[],
                    &[],
                )
            } else {
                let (y, cb, cr) = self.strip.row_planes(self.row_in_mcu, strip_cols);
                RowSrc::Planes(&y[cols.clone()], &cb[cols.clone()], &cr[cols.clone()])
            };
            emit(n, row);
            n += 1;
            self.current_row += 1;
            if let Some(progress) = self.progress {
                progress.advance(1);
            }
            self.row_in_mcu += 1;
            if self.row_in_mcu >= self.strip.mcu_height {
                self.advance_mcu_row();
            }
        }
        Ok(n)
    }

    /// Strip rows under `Boundary4Tap`, as one-shot decoding outputs them:
    /// 8-bit RGB (gray for gray reads and frames), filtered on the 8 x 8
    /// grid of the full image. Every read derives from these rows.
    fn read_deblocked_rows(
        &mut self,
        max_rows: usize,
        kind: RowKind,
        taps: Taps,
        mut emit: impl FnMut(usize, RowSrc<'_>),
    ) -> Result<usize> {
        if kind == RowKind::Components {
            return Err(Error::unsupported_feature(
                "Boundary4Tap filters converted RGB or gray rows, not source components",
            ));
        }
        let channels = if kind == RowKind::Gray || self.num_components == 1 {
            1
        } else {
            3
        };
        let mut rows = match self.deblocked.take() {
            Some(rows) if rows.failed => {
                self.deblocked = Some(rows);
                return Err(Error::invalid_state(
                    "deblocked rows cannot resume after an error or a native read",
                ));
            }
            Some(rows) => rows,
            None if self.current_row == 0 => self.start_deblocked_rows(channels)?,
            None => {
                return Err(Error::invalid_state(
                    "deblocked rows cannot resume after an error or a native read",
                ));
            }
        };
        if rows.channels != channels {
            self.deblocked = Some(rows);
            return Err(Error::invalid_state(
                "cannot switch deblocked rows between gray and colour reads",
            ));
        }
        let (out_width, out_height) = (self.width() as usize, self.height() as usize);
        let crop_x = self.crop.map_or(0, |c| c.x as usize) * channels;
        let crop_y = self.crop.map_or(0, |c| c.y as usize);
        let height = self.height as usize;
        let mut n = 0;
        while n < max_rows && self.current_row < out_height {
            if let Err(err) = self.stop.check() {
                self.deblocked = Some(rows);
                return Err(err.into());
            }
            let y = crop_y + self.current_row;
            // The edges at y and y + 1 move row y; the lower one reads row y + 2.
            while rows.produced < (y + 3).min(height) {
                if let Err(err) = self.produce_deblocked_row(&mut rows, &taps) {
                    rows.failed = true;
                    self.deblocked = Some(rows);
                    return Err(err);
                }
            }
            let row = &rows.row(y)[crop_x..crop_x + out_width * channels];
            emit(
                n,
                if channels == 1 {
                    RowSrc::Gray8(row)
                } else {
                    RowSrc::Rgb8(row)
                },
            );
            n += 1;
            self.current_row += 1;
            if let Some(progress) = self.progress {
                progress.advance(1);
            }
        }
        self.deblocked = Some(rows);
        Ok(n)
    }

    /// Starts conversion two rows above the first row to deliver: a crop
    /// also decodes the strips around it that its edges read. Buffered
    /// readers hold the whole unfiltered image.
    fn start_deblocked_rows(&mut self, channels: usize) -> Result<Box<DeblockRows>> {
        let (width, height) = (self.width as usize, self.height as usize);
        let first = self.crop.map_or(0, |c| (c.y as usize).saturating_sub(2));
        // Only strip readers and `set_deblock`'s buffered readers filter.
        if self.buffered_rgb.is_none() {
            let mcu_height = self.strip.mcu_height;
            if let Some(crop) = self.crop {
                let end = ((crop.y + crop.height) as usize + 2).min(height);
                self.crop = Some(ResolvedCrop {
                    mcu_row_start: first / mcu_height,
                    mcu_row_end: end.div_ceil(mcu_height),
                    ..crop
                });
            }
            self.ensure_crop_initialized()?;
            self.row_in_mcu = first % mcu_height;
        }
        Ok(Box::new(DeblockRows {
            rows: crate::foundation::alloc::try_alloc_zeroed(
                8 * width * channels,
                "deblocked rows",
            )?,
            row_bytes: width * channels,
            channels,
            produced: first,
            failed: false,
        }))
    }

    /// Converts and filters the next image row into `rows`.
    fn produce_deblocked_row(&mut self, rows: &mut DeblockRows, taps: &Taps) -> Result<()> {
        let width = self.width as usize;
        let (y, channels) = (rows.produced, rows.channels);
        let layout = if channels == 1 {
            Layout8::Gray
        } else {
            Layout8::Rgb
        };
        // A YCbCr frame's gray rows are its Y plane (`luma_decode`), filtered
        // as one-shot gray output is, not the luma of the RGB held below.
        if channels == 1
            && self.buffered_luma.is_none()
            && let Some(config) = &self.luma_decode
        {
            let held = self.buffered_rgb.as_ref().map_or(0, Vec::len);
            self.buffered_luma = Some(decode_luma(config, &self.data, self.stop, held)?);
        }
        let out = rows.row_mut(y);
        if channels == 1
            && let Some(luma) = &self.buffered_luma
        {
            let row = luma.get(y * width..(y + 1) * width);
            out.copy_from_slice(row.ok_or_else(|| Error::internal("luma rows short"))?);
        } else if let Some(buffer) = &self.buffered_rgb {
            // `set_deblock` readers hold the whole image (`new_buffered`).
            let bpp = if self.num_components == 1 { 1 } else { 3 };
            let src = &buffer[y * width * bpp..(y + 1) * width * bpp];
            if bpp == 1 {
                gray8_row(src, layout, out);
            } else {
                rgb8_row(src, layout, out);
            }
        } else {
            self.ensure_row_ready()?;
            let kernel = RowKernel::new(self.planes, layout);
            if self.num_components == 1 {
                kernel.row(self.strip.y_row(self.row_in_mcu, width), &[], &[], out);
            } else {
                let (c0, c1, c2) = self.strip.row_planes(self.row_in_mcu, width);
                kernel.row(c0, c1, c2, out);
            }
            self.row_in_mcu += 1;
            if self.row_in_mcu >= self.strip.mcu_height {
                self.advance_mcu_row();
            }
        }
        crate::deblock::boundary::filter_row_vertical_u8(rows.row_mut(y), width, channels, taps);
        rows.produced += 1;
        // Row y completes the edge above row y - 1.
        let edge = y.wrapping_sub(1);
        if edge >= 8 && edge % 8 == 0 && edge < self.height as usize / 8 * 8 {
            rows.filter_edge(taps);
        }
        Ok(())
    }

    /// Whether this is a wave-parallel reader (RGB rows or planes), not a
    /// strip reader with an attached planar wave.
    #[cfg(feature = "parallel")]
    #[inline]
    fn is_wave_only(&self) -> bool {
        !matches!(self.wave_rows, WaveRows::Strip)
    }

    /// Wave-parallel rows from the planar wave. The wave-only route serves
    /// only nearest-neighbour 4:2:2 and 4:2:0, so chroma is upsampled as the
    /// strip's `upsample_h2v{1,2}_i16_nearest_strided` does it, from the same
    /// IDCT samples: every read equals the strip reader's (`num_threads(1)`).
    #[cfg(feature = "parallel")]
    fn read_wave_plane_rows(
        &mut self,
        max_rows: usize,
        cols: core::ops::Range<usize>,
        crop_y: usize,
        mut emit: impl FnMut(usize, RowSrc<'_>),
    ) -> Result<usize> {
        let out_height = self.height() as usize;
        if max_rows == 0 || self.current_row >= out_height {
            return Ok(0);
        }
        self.ensure_wave_planes()?;
        let state = self.wave_state.as_ref().unwrap();
        let (width, rows_per_seg) = (state.width, state.pixel_rows_per_seg);
        let chroma_width = state.chroma_width();
        let max_h = state.comp_h_samps.iter().copied().max().unwrap_or(1);
        let h_ratio = max_h / state.comp_h_samps[1].max(1);
        let v_ratio = state.max_v_samp / state.comp_v_samps[1].max(1);
        // The route serves 2x horizontal chroma only: shift, not divide, per pixel.
        let h_shift = h_ratio.trailing_zeros();
        debug_assert_eq!(h_ratio, 1 << h_shift);
        let out_width = cols.len();
        if self.wave_chroma_row.len() < 2 * out_width {
            self.wave_chroma_row = try_alloc_vec(2 * out_width, "wave chroma row")?;
        }
        let mut n = 0;
        while n < max_rows && self.current_row < out_height {
            self.stop.check()?;
            let image_row = crop_y + self.current_row;
            let first = self.wave_planar_first_luma_row;
            if !(first..first + self.wave_planar_luma_rows).contains(&image_row) {
                self.wave_planar_next_seg = image_row / rows_per_seg;
                self.decode_next_wave_planar()?;
                let first = self.wave_planar_first_luma_row;
                if !(first..first + self.wave_planar_luma_rows).contains(&image_row) {
                    return Err(Error::internal("wave decode ended before the last row"));
                }
            }
            let y_row = (image_row - self.wave_planar_first_luma_row) * width;
            let c_row = (image_row / v_ratio - self.wave_planar_first_chroma_row)
                .min(self.wave_planar_chroma_rows - 1)
                * chroma_width;
            let (cb, cr) = (
                &self.wave_cb[c_row..c_row + chroma_width],
                &self.wave_cr[c_row..c_row + chroma_width],
            );
            let (cb_up, cr_up) = self.wave_chroma_row[..2 * out_width].split_at_mut(out_width);
            for ((x, b), r) in cols.clone().zip(cb_up.iter_mut()).zip(cr_up.iter_mut()) {
                let cx = (x >> h_shift).min(chroma_width - 1);
                (*b, *r) = (cb[cx], cr[cx]);
            }
            let y = &self.wave_y[y_row + cols.start..y_row + cols.end];
            emit(n, RowSrc::Planes(y, cb_up, cr_up));
            n += 1;
            self.current_row += 1;
            if let Some(progress) = self.progress {
                progress.advance(1);
            }
        }
        if self.current_row == out_height {
            // No later read can use this wave.
            self.wave_y = Vec::new();
            self.wave_cb = Vec::new();
            self.wave_cr = Vec::new();
        }
        Ok(n)
    }

    /// Allocate the planar wave buffers (one wave of segments) on first use.
    #[cfg(feature = "parallel")]
    fn ensure_wave_planes(&mut self) -> Result<()> {
        if !self.wave_y.is_empty() {
            return Ok(());
        }
        let state = self.wave_state.as_ref().unwrap();
        let luma = state.wave_size * state.pixel_rows_per_seg * state.width;
        let chroma = state.wave_size * state.chroma_rows_per_seg() * state.chroma_width();
        // All or nothing: a nonempty luma plane marks the planes allocated.
        let y = try_alloc_vec(luma, "wave luma plane")?;
        if chroma > 0 {
            let cb = try_alloc_vec(chroma, "wave chroma plane")?;
            self.wave_cr = try_alloc_vec(chroma, "wave chroma plane")?;
            self.wave_cb = cb;
        }
        self.wave_y = y;
        Ok(())
    }

    /// 8-bit interleaved reads: the frame's row kernel for strip rows, a
    /// relayout of decoded RGB / gray rows otherwise.
    fn read_rows_u8(&mut self, mut output: ImgRefMut<'_, u8>, layout: Layout8) -> Result<usize> {
        let row_bytes = self.width() as usize * layout.bytes_per_pixel();
        if output.width() < row_bytes {
            return Err(Error::invalid_buffer_size(row_bytes, output.width()));
        }
        let planes = self.planes;
        let kernel = RowKernel::new(self.planes, layout);
        let (max_rows, stride) = (output.height(), output.stride());
        // Rows are addressed through the flat buffer, so the last row only
        // needs `row_bytes`, not a full stride.
        let buf = output.buf_mut();
        let precision = self.precision;
        self.read_rows_with(max_rows, layout == Layout8::Gray, |i, row| {
            let out = &mut buf[i * stride..i * stride + row_bytes];
            match row {
                RowSrc::Native(..) => row.write_native_u8(precision, planes, layout, out),
                RowSrc::Planes(..) if precision != 8 => {
                    row.write_native_u8(precision, planes, layout, out)
                }
                RowSrc::Planes(c0, c1, c2) => kernel.row(c0, c1, c2, out),
                RowSrc::Rgb8(rgb) => rgb8_row(rgb, layout, out),
                RowSrc::Gray8(gray) => gray8_row(gray, layout, out),
            }
        })
    }

    /// Read rows into an RGB8 buffer (3 bytes per pixel).
    ///
    /// Returns the number of rows actually written (may be less than requested
    /// if end of image is reached).
    pub fn read_rows_rgb8(&mut self, output: ImgRefMut<'_, u8>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::RGB8))?;
        self.read_rows_u8(output, Layout8::Rgb)
    }

    /// Read rows into an RGBX8 buffer (RGB with padding byte, X=255).
    ///
    /// Returns the number of rows actually written.
    pub fn read_rows_rgbx8(&mut self, output: ImgRefMut<'_, u8>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::RGBX8))?;
        self.read_rows_u8(output, Layout8::Rgbx)
    }

    /// Read rows into a BGR8 buffer (3 bytes per pixel, B-G-R order).
    ///
    /// Returns the number of rows actually written.
    pub fn read_rows_bgr8(&mut self, output: ImgRefMut<'_, u8>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::BGR8))?;
        self.read_rows_u8(output, Layout8::Bgr)
    }

    /// Read rows into an RGBA8 buffer (4 bytes per pixel, R-G-B-A order, A=255).
    ///
    /// Identical layout to `read_rows_rgbx8` — the fourth byte is always 255.
    /// Returns the number of rows actually written.
    #[inline]
    pub fn read_rows_rgba8(&mut self, output: ImgRefMut<'_, u8>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::RGBA8))?;
        self.read_rows_u8(output, Layout8::Rgbx)
    }

    /// Read rows into a BGRA8 buffer (4 bytes per pixel, B-G-R-A=255).
    ///
    /// Returns the number of rows actually written.
    pub fn read_rows_bgra8(&mut self, output: ImgRefMut<'_, u8>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::BGRA8))?;
        self.read_rows_u8(output, Layout8::Bgrx)
    }

    /// Read rows into a BGRX8 buffer (4 bytes per pixel, B-G-R-X=255).
    ///
    /// Identical to `read_rows_bgra8` — the pad byte is always 255.
    /// Returns the number of rows actually written.
    #[inline]
    pub fn read_rows_bgrx8(&mut self, output: ImgRefMut<'_, u8>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::BGRX8))?;
        self.read_rows_u8(output, Layout8::Bgrx)
    }

    /// Read rows into a grayscale u8 buffer.
    ///
    /// Grayscale frames return their samples, YCbCr frames their Y plane, and
    /// RGB and XYB frames the BT.601 luma of the decoded R, G, B
    /// (libjpeg-turbo's `rgb_gray_convert`): the rows
    /// [`decode()`](crate::decoder::Decoder::decode) returns for
    /// [`PixelFormat::Gray`](crate::types::PixelFormat::Gray). A reader that
    /// holds decoded RGB (sampling shapes the strip does not serve,
    /// orientation and deblock fallbacks) decodes those rows on its first
    /// luma read when they are not the luma of its RGB: the Y plane of a
    /// YCbCr frame, or a deblocked frame filtered as gray. CMYK and YCCK
    /// frames return
    /// [`UnsupportedFeature`](crate::decoder::ErrorKind::UnsupportedFeature),
    /// as `decode()` does: their luma would need an unmanaged CMYK to RGB step.
    ///
    /// Returns the number of rows actually written (may be less than requested
    /// if end of image is reached).
    pub fn read_rows_gray8(&mut self, output: ImgRefMut<'_, u8>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::GRAY8))?;
        self.read_rows_u8(output, Layout8::Gray)
    }

    /// Read RGB floats using the declared transfer, or linear RGB on a legacy reader.
    pub fn read_rows_rgb_f32(&mut self, output: ImgRefMut<'_, f32>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::RGBF32))?;
        self.read_rgb_float(output, false)
    }

    /// Read rows into a linear f32 RGBA buffer.
    ///
    /// Output is in linear light (not sRGB gamma), alpha 1.0.
    ///
    /// Select an f32 [`OutputTarget`](crate::decoder::OutputTarget) before
    /// reading to keep fractional samples. On 8-bit DCT frames with deblocking
    /// off, rows are then reconstructed in floating point and equal collected
    /// decoding to RGB with the linear target of the same precision
    /// (`LinearF32` or `LinearF32Precise`) bit for bit. Once reconstruction has
    /// started, keep to the same read: RGB(A), gray or linear gray.
    ///
    /// Otherwise (the default `Srgb8` target, deblocking, readers holding
    /// decoded RGB) integer samples are linearized through the exact 8-bit
    /// sRGB table; YCbCr frames convert to RGB in f32 first.
    ///
    /// Returns the number of rows actually written.
    pub fn read_rows_rgba_f32(&mut self, output: ImgRefMut<'_, f32>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::RGBAF32))?;
        self.read_rgb_float(output, true)
    }

    pub(crate) fn read_rgb_float(
        &mut self,
        mut output: ImgRefMut<'_, f32>,
        alpha: bool,
    ) -> Result<usize> {
        let channels = 3 + usize::from(alpha);
        let row_len = self.width() as usize * channels;
        if output.width() < row_len {
            return Err(Error::invalid_buffer_size(row_len, output.width()));
        }
        if self.use_float_rows(false) {
            let encoded = self
                .output_format()
                .is_some_and(|f| *f.color() == zenpixels::ColorSpace::SRGB);
            return self.read_float_rows(output, channels, encoded);
        }
        // YCbCr frames convert their planes in f32, not rounded RGB rows.
        let planes = self.planes;
        let (max_rows, stride) = (output.height(), output.stride());
        let buf = output.buf_mut();
        let precision = self.precision;
        self.read_rows_with(max_rows, false, |i, row| {
            let out = &mut buf[i * stride..i * stride + row_len];
            let mut put = |px: usize, r: f32, g: f32, b: f32| {
                out[px * channels..(px + 1) * channels]
                    .copy_from_slice(&[r, g, b, 1.0][..channels]);
            };
            match row {
                RowSrc::Native(..) => {
                    let max = ((1u32 << precision) - 1) as f32;
                    for x in 0..row.len() {
                        let [r, g, b] = row
                            .rgb16(x, precision, planes)
                            .map(|v| srgb_to_linear_f32(v as f32 / max));
                        put(x, r, g, b);
                    }
                }
                RowSrc::Planes(..) if precision != 8 => {
                    let max = ((1u32 << precision) - 1) as f32;
                    for x in 0..row.len() {
                        let [r, g, b] = row
                            .rgb16(x, precision, planes)
                            .map(|v| srgb_to_linear_f32(v as f32 / max));
                        put(x, r, g, b);
                    }
                }
                RowSrc::Planes(c0, c1, c2) => match planes {
                    PlaneMatrix::YCbCr { .. } => {
                        for (px, ((&y, &cb), &cr)) in c0.iter().zip(c1).zip(c2).enumerate() {
                            let (r, g, b) = ycbcr_to_rgb_f32(y as f32, cb as f32, cr as f32);
                            put(
                                px,
                                srgb_to_linear_f32(r / 255.0),
                                srgb_to_linear_f32(g / 255.0),
                                srgb_to_linear_f32(b / 255.0),
                            );
                        }
                    }
                    PlaneMatrix::Identity => {
                        for (px, ((&r, &g), &b)) in c0.iter().zip(c1).zip(c2).enumerate() {
                            put(px, lin_i16(r), lin_i16(g), lin_i16(b));
                        }
                    }
                    PlaneMatrix::Gray => {
                        for (px, &v) in c0.iter().enumerate() {
                            let l = lin_i16(v);
                            put(px, l, l, l);
                        }
                    }
                },
                RowSrc::Rgb8(rgb) => {
                    for (px, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
                        put(
                            px,
                            srgb_to_linear(p[0]),
                            srgb_to_linear(p[1]),
                            srgb_to_linear(p[2]),
                        );
                    }
                }
                RowSrc::Gray8(gray) => {
                    for (px, &v) in gray.iter().enumerate() {
                        let l = srgb_to_linear(v);
                        put(px, l, l, l);
                    }
                }
            }
        })
    }

    /// Read rows into separate YCbCr f32 planes (upsampled to full resolution).
    ///
    /// Each plane receives normalized values in range \[0, 1\] for Y, \[-0.5, 0.5\] for Cb/Cr
    /// (with an f32 [`OutputTarget`](crate::decoder::OutputTarget), gray and YCbCr frames' samples
    /// come from the unclamped IDCT and ringing can leave those ranges).
    /// Chroma values are upsampled to full resolution for subsampled images
    /// (all three planes have the same dimensions).
    /// Returns the number of rows actually written: at most `max_rows`, and at
    /// most as many rows as the shortest plane holds at `stride` (its last row
    /// needs only the image width). With `max_rows > 0`, a plane shorter than
    /// one row is an [`InvalidBufferSize`](crate::decoder::ErrorKind::InvalidBufferSize)
    /// error and a `stride` below the width a
    /// [`StrideTooSmall`](crate::decoder::ErrorKind::StrideTooSmall) error, whether
    /// or not rows are left.
    ///
    /// YCbCr frames return their planes. RGB frames, and readers that hold
    /// decoded RGB (sampling shapes the strip does not serve, CMYK, XYB,
    /// orientation and deblock fallbacks), convert R, G, B with the BT.601 matrix; for the
    /// latter that is a re-derivation from rounded RGB.
    ///
    /// For native-resolution chroma output (no upsampling), use
    /// [`read_rows_ycbcr_native_i16()`](Self::read_rows_ycbcr_native_i16) instead.
    pub fn read_rows_ycbcr_f32(
        &mut self,
        y_plane: &mut [f32],
        cb_plane: &mut [f32],
        cr_plane: &mut [f32],
        stride: usize,
        max_rows: usize,
    ) -> Result<usize> {
        self.require_row(None)?;
        let out_width = self.width() as usize;
        if stride < out_width {
            return Err(Error::stride_too_small(self.width(), stride));
        }
        // Rows the three planes can hold (the last row needs only `out_width`).
        // The arguments are checked before the reader's state, so a plane
        // shorter than one row is refused even when no rows are left.
        let shortest = y_plane.len().min(cb_plane.len()).min(cr_plane.len());
        let capacity = shortest
            .checked_sub(out_width)
            .map_or(0, |rest| rest / stride + 1);
        if max_rows > 0 && capacity == 0 {
            return Err(Error::invalid_buffer_size(out_width, shortest));
        }
        let max_rows = max_rows.min(capacity);
        let planes = self.planes;
        let precision = self.precision;
        self.read_rows_with(max_rows, false, |i, row| {
            let o = i * stride;
            let (y, cb, cr) = (
                &mut y_plane[o..o + out_width],
                &mut cb_plane[o..o + out_width],
                &mut cr_plane[o..o + out_width],
            );
            let mut put = |px: usize, (vy, vcb, vcr): (f32, f32, f32)| {
                (y[px], cb[px], cr[px]) = (vy, vcb, vcr);
            };
            match row {
                RowSrc::Native(p, n, ColorModel::Gray | ColorModel::YCbCr) => {
                    let max = ((1u32 << precision) - 1) as f32;
                    let center = (1u32 << (precision - 1)) as f32;
                    for x in 0..row.len() {
                        put(
                            x,
                            (
                                p[x * n] as f32 / max,
                                if n == 1 {
                                    0.0
                                } else {
                                    (p[x * n + 1] as f32 - center) / max
                                },
                                if n == 1 {
                                    0.0
                                } else {
                                    (p[x * n + 2] as f32 - center) / max
                                },
                            ),
                        );
                    }
                }
                RowSrc::Native(..) => {
                    let max = ((1u32 << precision) - 1) as f32;
                    for x in 0..row.len() {
                        let [r, g, b] = row.rgb16(x, precision, planes).map(|v| v as f32 / max);
                        let yy = 0.299 * r + 0.587 * g + 0.114 * b;
                        put(x, (yy, (b - yy) / 1.772, (r - yy) / 1.402));
                    }
                }
                RowSrc::Planes(c0, c1, c2) if precision != 8 && planes != PlaneMatrix::Identity => {
                    let max = ((1u32 << precision) - 1) as f32;
                    let center = (1u32 << (precision - 1)) as f32;
                    for x in 0..c0.len() {
                        put(
                            x,
                            (
                                c0[x] as f32 / max,
                                if planes == PlaneMatrix::Gray {
                                    0.0
                                } else {
                                    (c1[x] as f32 - center) / max
                                },
                                if planes == PlaneMatrix::Gray {
                                    0.0
                                } else {
                                    (c2[x] as f32 - center) / max
                                },
                            ),
                        );
                    }
                }
                RowSrc::Planes(..) if precision != 8 => {
                    let max = ((1u32 << precision) - 1) as f32;
                    for x in 0..row.len() {
                        let [r, g, b] = row.rgb16(x, precision, planes).map(|v| v as f32 / max);
                        let yy = 0.299 * r + 0.587 * g + 0.114 * b;
                        put(x, (yy, (b - yy) / 1.772, (r - yy) / 1.402));
                    }
                }
                RowSrc::Planes(c0, c1, c2) => match planes {
                    PlaneMatrix::YCbCr { .. } => {
                        for (px, ((&a, &b), &c)) in c0.iter().zip(c1).zip(c2).enumerate() {
                            put(
                                px,
                                (
                                    a as f32 / 255.0,
                                    (b as f32 - 128.0) / 255.0,
                                    (c as f32 - 128.0) / 255.0,
                                ),
                            );
                        }
                    }
                    PlaneMatrix::Identity => {
                        for (px, ((&r, &g), &b)) in c0.iter().zip(c1).zip(c2).enumerate() {
                            put(px, rgb_to_ycbcr_normalized(u8c(r), u8c(g), u8c(b)));
                        }
                    }
                    PlaneMatrix::Gray => {
                        for (px, &v) in c0.iter().enumerate() {
                            put(px, (v as f32 / 255.0, 0.0, 0.0));
                        }
                    }
                },
                RowSrc::Rgb8(rgb) => {
                    for (px, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
                        put(px, rgb_to_ycbcr_normalized(p[0], p[1], p[2]));
                    }
                }
                RowSrc::Gray8(gray) => {
                    for (px, &v) in gray.iter().enumerate() {
                        put(px, (v as f32 / 255.0, 0.0, 0.0));
                    }
                }
            }
        })
    }

    /// Read rows into a grayscale f32 buffer, normalized to [0, 1].
    ///
    /// Grayscale frames return their samples, YCbCr frames their Y plane (also
    /// on readers that hold decoded RGB; see
    /// [`read_rows_gray8`](Self::read_rows_gray8)), and RGB and XYB frames
    /// the BT.601 luma of R, G, B. CMYK and YCCK frames return
    /// [`UnsupportedFeature`](crate::decoder::ErrorKind::UnsupportedFeature).
    /// With an f32 [`OutputTarget`](crate::decoder::OutputTarget) the samples
    /// are not clamped, so ringing can leave [0, 1]. On 8-bit DCT frames with
    /// deblocking off they are then reconstructed in floating point and equal
    /// collected decoding to gray with the sRGB target of the same precision
    /// (`SrgbF32` or `SrgbF32Precise`) bit for bit; keep to this read once
    /// reconstruction has started.
    ///
    /// Returns the number of rows actually written.
    pub fn read_rows_gray_f32(&mut self, mut output: ImgRefMut<'_, f32>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::GRAYF32))?;
        if self
            .output_format()
            .is_some_and(|f| *f == zenpixels::PixelFormat::GRAYF32_LINEAR)
        {
            return Err(Error::invalid_state("wrong gray transfer"));
        }
        let out_width = self.width() as usize;
        if output.width() < out_width {
            return Err(Error::invalid_buffer_size(out_width, output.width()));
        }
        if self.use_float_rows(true) {
            return self.read_float_rows(output, 1, true);
        }
        let planes = self.planes;
        let (max_rows, stride) = (output.height(), output.stride());
        let buf = output.buf_mut();
        let precision = self.precision;
        self.read_rows_with(max_rows, true, |i, row| {
            let out = &mut buf[i * stride..i * stride + out_width];
            match row {
                RowSrc::Native(..) => {
                    let max = ((1u32 << precision) - 1) as f32;
                    for (x, o) in out.iter_mut().enumerate() {
                        *o = row.gray16(x, precision, planes) as f32 / max;
                    }
                }
                RowSrc::Planes(..) if precision != 8 => {
                    let max = ((1u32 << precision) - 1) as f32;
                    for (x, o) in out.iter_mut().enumerate() {
                        *o = row.gray16(x, precision, planes) as f32 / max;
                    }
                }
                RowSrc::Planes(c0, c1, c2) if planes == PlaneMatrix::Identity => {
                    for (o, ((&r, &g), &b)) in out.iter_mut().zip(c0.iter().zip(c1).zip(c2)) {
                        *o = rgb_luma_f32(u8c(r), u8c(g), u8c(b));
                    }
                }
                RowSrc::Planes(c0, _, _) => {
                    for (o, &v) in out.iter_mut().zip(c0) {
                        *o = v as f32 / 255.0;
                    }
                }
                RowSrc::Rgb8(rgb) => {
                    for (o, p) in out.iter_mut().zip(rgb.as_chunks::<3>().0.iter()) {
                        *o = rgb_luma_f32(p[0], p[1], p[2]);
                    }
                }
                RowSrc::Gray8(gray) => {
                    for (o, &v) in out.iter_mut().zip(gray) {
                        *o = v as f32 / 255.0;
                    }
                }
            }
        })
    }

    /// Read rows into a linear f32 grayscale buffer, range [0, 1].
    ///
    /// Each sample is the sRGB decoding curve applied to the gray sample
    /// [`read_rows_gray_f32`](Self::read_rows_gray_f32) defines: the gray or Y
    /// sample (also on readers that hold decoded RGB; see
    /// [`read_rows_gray8`](Self::read_rows_gray8)), or for RGB and XYB frames
    /// the BT.601 luma of R, G, B. A picture therefore gets the same linear
    /// gray whether it was stored as YCbCr or as RGB. CMYK and YCCK frames
    /// return [`UnsupportedFeature`](crate::decoder::ErrorKind::UnsupportedFeature).
    /// 8-bit gray and Y samples go through the exact 8-bit sRGB table, so every
    /// reader mode returns the same bits. With an f32
    /// [`OutputTarget`](crate::decoder::OutputTarget) and deblocking off, 8-bit
    /// gray, YCbCr and RGB frames instead reconstruct in floating point and
    /// equal collected decoding to gray with the linear target of the same
    /// precision bit for bit; keep to this read once reconstruction has
    /// started.
    ///
    /// Returns the number of rows actually written.
    pub fn read_rows_gray_linear_f32(&mut self, mut output: ImgRefMut<'_, f32>) -> Result<usize> {
        self.require_row(Some(zenpixels::SampleLayout::GRAYF32))?;
        if self
            .output_format()
            .is_some_and(|f| *f != zenpixels::PixelFormat::GRAYF32_LINEAR)
        {
            return Err(Error::invalid_state("wrong gray transfer"));
        }
        let out_width = self.width() as usize;
        if output.width() < out_width {
            return Err(Error::invalid_buffer_size(out_width, output.width()));
        }
        if self.use_float_rows(true) {
            return self.read_float_rows(output, 1, false);
        }
        let planes = self.planes;
        let (max_rows, stride) = (output.height(), output.stride());
        let buf = output.buf_mut();
        let precision = self.precision;
        self.read_rows_with(max_rows, true, |i, row| {
            let out = &mut buf[i * stride..i * stride + out_width];
            // 8-bit gray and Y samples use the table; other gray samples are
            // fractional, so the row is linearized after the gray is formed.
            match row {
                RowSrc::Native(..) => {
                    let max = ((1u32 << precision) - 1) as f32;
                    for (x, o) in out.iter_mut().enumerate() {
                        *o = row.gray16(x, precision, planes) as f32 / max;
                    }
                }
                RowSrc::Planes(..) if precision != 8 => {
                    let max = ((1u32 << precision) - 1) as f32;
                    for (x, o) in out.iter_mut().enumerate() {
                        *o = row.gray16(x, precision, planes) as f32 / max;
                    }
                }
                RowSrc::Planes(c0, c1, c2) if planes == PlaneMatrix::Identity => {
                    for (o, ((&r, &g), &b)) in out.iter_mut().zip(c0.iter().zip(c1).zip(c2)) {
                        *o = rgb_luma_f32(u8c(r), u8c(g), u8c(b));
                    }
                }
                RowSrc::Planes(c0, _, _) => {
                    for (o, &v) in out.iter_mut().zip(c0) {
                        *o = lin_i16(v);
                    }
                    return;
                }
                RowSrc::Rgb8(rgb) => {
                    for (o, p) in out.iter_mut().zip(rgb.as_chunks::<3>().0.iter()) {
                        *o = rgb_luma_f32(p[0], p[1], p[2]);
                    }
                }
                RowSrc::Gray8(gray) => {
                    for (o, &v) in out.iter_mut().zip(gray) {
                        *o = srgb_to_linear(v);
                    }
                    return;
                }
            }
            crate::color::icc::srgb_to_linear_inplace(out);
        })
    }

    /// Decode the next wave of segments into the wave buffer.
    #[cfg(feature = "parallel")]
    fn decode_next_wave(&mut self) -> Result<()> {
        let state = self.wave_state.as_ref().unwrap();
        let seg_start = self.wave_next_seg;
        let seg_end = (seg_start + state.wave_size).min(state.num_segments);

        if seg_start >= seg_end {
            return Ok(());
        }

        let WaveRows::Rgb(buf) = &mut self.wave_rows else {
            unreachable!()
        };

        let row_count = state.decode_wave_box(&self.data, seg_start, seg_end, buf, self.stop)?;

        self.wave_first_row = seg_start * state.pixel_rows_per_seg;
        self.wave_row_count = row_count;
        self.wave_next_seg = seg_end;
        Ok(())
    }

    /// Wave-parallel: serve planar i16 rows from wave buffer, triggering decode on demand.
    #[cfg(feature = "parallel")]
    fn read_rows_planar_i16_wave(
        &mut self,
        y: &mut [i16],
        y_stride: usize,
        cb: &mut [i16],
        cr: &mut [i16],
        c_stride: usize,
        max_mcu_rows: usize,
    ) -> Result<(usize, usize)> {
        if max_mcu_rows == 0 || self.current_row >= self.height as usize {
            return Ok((0, 0));
        }
        self.ensure_wave_planes()?;
        let needs_sync = !self.is_wave_only();
        let state = self.wave_state.as_ref().unwrap();
        let luma_width = state.width;
        let rows_per_seg = state.pixel_rows_per_seg;
        let chroma_width = state.chroma_width();
        let luma_rows_per_mcu = state.mcu_pixel_height;
        let chroma_rows_per_mcu = if chroma_width > 0 {
            state.chroma_rows_per_seg() / (state.pixel_rows_per_seg / luma_rows_per_mcu).max(1)
        } else {
            0
        };
        let out_height = state.height;
        let chroma_height = if chroma_width > 0 {
            (state.height + state.max_v_samp - 1) / state.max_v_samp
        } else {
            0
        };
        let total_mcu_rows = (out_height + luma_rows_per_mcu - 1) / luma_rows_per_mcu;

        let mut total_luma_rows = 0usize;
        let mut total_chroma_rows = 0usize;
        // Row reads move only `current_row`. Serve the MCU row holding it, as
        // the strip reader does, decoding its wave if another one is held.
        self.current_mcu_row = self.current_row / luma_rows_per_mcu;

        for _ in 0..max_mcu_rows {
            self.stop.check()?;
            if self.current_mcu_row >= total_mcu_rows {
                break;
            }

            let luma_row_abs = self.current_mcu_row * luma_rows_per_mcu;
            let chroma_row_abs = self.current_mcu_row * chroma_rows_per_mcu;

            let first = self.wave_planar_first_luma_row;
            if !(first..first + self.wave_planar_luma_rows).contains(&luma_row_abs) {
                self.wave_planar_next_seg = luma_row_abs / rows_per_seg;
                self.decode_next_wave_planar()?;
                let first = self.wave_planar_first_luma_row;
                if !(first..first + self.wave_planar_luma_rows).contains(&luma_row_abs) {
                    return Err(Error::internal("wave decode ended before the last row"));
                }
            }

            // Luma rows for this MCU
            let remaining_luma = out_height.saturating_sub(luma_row_abs);
            let luma_rows_this = luma_rows_per_mcu.min(remaining_luma);

            // Chroma rows for this MCU
            let remaining_chroma = chroma_height.saturating_sub(chroma_row_abs);
            let chroma_rows_this = if chroma_width > 0 {
                chroma_rows_per_mcu.min(remaining_chroma)
            } else {
                0
            };

            // Copy luma rows from wave buffer
            let y_wave_row = luma_row_abs - self.wave_planar_first_luma_row;
            for row in 0..luma_rows_this {
                let src_off = (y_wave_row + row) * luma_width;
                let dst_off = (total_luma_rows + row) * y_stride;
                y[dst_off..dst_off + luma_width]
                    .copy_from_slice(&self.wave_y[src_off..src_off + luma_width]);
            }

            // Copy chroma rows from wave buffer
            if chroma_width > 0 && chroma_rows_this > 0 {
                let c_wave_row = chroma_row_abs - self.wave_planar_first_chroma_row;
                for row in 0..chroma_rows_this {
                    let src_off = (c_wave_row + row) * chroma_width;
                    let dst_off = (total_chroma_rows + row) * c_stride;
                    cb[dst_off..dst_off + chroma_width]
                        .copy_from_slice(&self.wave_cb[src_off..src_off + chroma_width]);
                    cr[dst_off..dst_off + chroma_width]
                        .copy_from_slice(&self.wave_cr[src_off..src_off + chroma_width]);
                }
            }

            total_luma_rows += luma_rows_this;
            total_chroma_rows += chroma_rows_this;
            // The next row read starts after this MCU row, even when a row
            // read left the cursor inside it.
            let end = luma_row_abs + luma_rows_this;
            if let Some(progress) = self.progress {
                progress.advance((end - self.current_row) as u64);
            }
            self.current_row = end;
            self.current_mcu_row += 1;
            // A stop between MCU rows still leaves the cursor advanced.
            self.strip_needs_wave_sync = needs_sync;
        }

        Ok((total_luma_rows, total_chroma_rows))
    }

    /// Resync sequential strip entropy and chroma boundary state to
    /// `self.current_mcu_row` after `read_rows_planar_i16_wave` advanced a
    /// non-wave-only reader.
    #[cfg(feature = "parallel")]
    fn sync_strip_from_wave_planar(&mut self) -> Result<()> {
        self.row_in_mcu = 0;
        self.mcu_row_decoded = false;
        self.next_mcu_preloaded = false;
        self.strip.has_deferred_bottom = false;
        self.prev_coeff_counts = [64; 4];

        let out_height = self.height as usize;
        if self.current_row >= out_height {
            self.strip_needs_wave_sync = false;
            return Ok(());
        }

        let state = self.wave_state.as_ref().unwrap();
        let luma_rows_per_mcu = state.mcu_pixel_height;
        let mcu_rows_per_seg = (state.pixel_rows_per_seg / luma_rows_per_mcu).max(1);
        let seg = self.current_mcu_row / mcu_rows_per_seg;
        let rem_mcu_rows = self.current_mcu_row % mcu_rows_per_seg;
        let ri = state.ri;
        let rst_pos = (seg > 0).then(|| state.seg_starts[seg].saturating_sub(2));

        if self.strip.needs_vertical_upsample() {
            let chroma_width = state.chroma_width();
            debug_assert!(self.current_mcu_row > 0);
            let chroma_rows_per_mcu = state.chroma_rows_per_seg() / mcu_rows_per_seg;
            let last_c_abs = self.current_mcu_row * chroma_rows_per_mcu - 1;
            let first = self.wave_planar_first_chroma_row;
            debug_assert!((first..first + self.wave_planar_chroma_rows).contains(&last_c_abs));
            let off = (last_c_abs - first) * chroma_width;
            self.strip.set_prev_chroma_row(
                &self.wave_cb[off..off + chroma_width],
                &self.wave_cr[off..off + chroma_width],
                self.width as usize,
            );
        }

        match rst_pos {
            None => {
                self.decoder_state = None;
                self.mcu_count = 0;
                self.next_restart_num = 0;
            }
            Some(pos) => {
                self.decoder_state = Some(EntropyDecoderState::at_position(
                    pos,
                    self.strictness.recovers_data_errors(),
                ));
                self.mcu_count = (seg * ri) as u32;
                self.next_restart_num = ((seg - 1) & 7) as u8;
            }
        }

        for _ in 0..rem_mcu_rows {
            self.decode_blocks(|_, _, _, _, _, _, _, _| {})?;
        }
        self.strip_needs_wave_sync = false;
        Ok(())
    }

    /// Decode the next wave of segments into planar i16 buffers.
    #[cfg(feature = "parallel")]
    fn decode_next_wave_planar(&mut self) -> Result<()> {
        let state = self.wave_state.as_ref().unwrap();
        let seg_start = self.wave_planar_next_seg;
        let seg_end = (seg_start + state.wave_size).min(state.num_segments);

        if seg_start >= seg_end {
            return Ok(());
        }

        let luma_rows_per_seg = state.pixel_rows_per_seg;
        let chroma_rows_per_seg = state.chroma_rows_per_seg();

        let (luma_rows, chroma_rows) = state.decode_wave_planar(
            &self.data,
            seg_start,
            seg_end,
            &mut self.wave_y,
            &mut self.wave_cb,
            &mut self.wave_cr,
            self.stop,
        )?;

        self.wave_planar_first_luma_row = seg_start * luma_rows_per_seg;
        self.wave_planar_luma_rows = luma_rows;
        self.wave_planar_first_chroma_row = seg_start * chroma_rows_per_seg;
        self.wave_planar_chroma_rows = chroma_rows;
        self.wave_planar_next_seg = seg_end;
        Ok(())
    }

    /// Read planar i16 Y/Cb/Cr at native chroma resolution (no upsampling, no color conversion).
    ///
    /// Outputs raw IDCT samples as i16 at the native resolution of each component:
    /// - Y plane: full image resolution
    /// - Cb/Cr planes: native chroma resolution (e.g., half width/height for 4:2:0)
    ///
    /// For grayscale images, `cb` and `cr` are unused (pass empty slices).
    ///
    /// For upsampled full-resolution f32 output, use
    /// [`read_rows_ycbcr_f32()`](Self::read_rows_ycbcr_f32) instead.
    ///
    /// # Arguments
    /// - `y`, `y_stride`: Luma output buffer and stride (in i16 elements)
    /// - `cb`, `cr`, `c_stride`: Chroma output buffers and stride (in i16 elements)
    /// - `max_mcu_rows`: Maximum number of MCU rows to decode
    ///
    /// # Returns
    /// `(luma_rows, chroma_rows)` — the number of rows written to each plane.
    /// For 4:2:0: luma_rows = 2 * chroma_rows. For 4:4:4: luma_rows = chroma_rows.
    pub fn read_rows_ycbcr_native_i16(
        &mut self,
        y: &mut [i16],
        y_stride: usize,
        cb: &mut [i16],
        cr: &mut [i16],
        c_stride: usize,
        max_mcu_rows: usize,
    ) -> Result<(usize, usize)> {
        self.require_row(None)?;
        self.leave_float_rows()?;
        match self.color_model {
            ColorModel::Rgb => {
                return Err(Error::unsupported_feature(
                    "read_rows_ycbcr_native_i16: this JPEG stores RGB components, so it has no \
                     native YCbCr planes (use read_rows_ycbcr_f32 or an RGB read)",
                ));
            }
            ColorModel::Xyb => {
                return Err(Error::unsupported_feature(
                    "read_rows_ycbcr_native_i16: this JPEG stores XYB components, so it has no \
                     native YCbCr planes (use an RGB read)",
                ));
            }
            ColorModel::Cmyk | ColorModel::Ycck | ColorModel::Unknown => {
                return Err(Error::unsupported_feature(
                    "read_rows_ycbcr_native_i16: this JPEG has no three YCbCr planes",
                ));
            }
            ColorModel::Gray | ColorModel::YCbCr => {}
        }
        if self.buffered_rgb.is_some()
            || self.predictive.is_some()
            || self.buffered_native.is_some()
            || self.component_rows.is_some()
        {
            return Err(Error::unsupported_feature(
                "read_rows_ycbcr_native_i16: this reader holds decoded pixels, not planes \
                 (progressive grayscale, a sampling shape the strip reader does not serve, \
                 or a transform/deblock fallback)",
            ));
        }
        if self.crop.is_some() {
            return Err(Error::unsupported_feature(
                "read_rows_ycbcr_native_i16 does not support crop",
            ));
        }
        if self.deblocked.is_some() {
            return Err(Error::invalid_state(
                "read_rows_ycbcr_native_i16 cannot follow deblocked pixel reads",
            ));
        }

        // Native reads use the same planar storage throughout.
        #[cfg(feature = "parallel")]
        if self.wave_state.is_some() {
            return self.read_rows_planar_i16_wave(y, y_stride, cb, cr, c_stride, max_mcu_rows);
        }

        self.read_rows_planar_i16_seq(y, y_stride, cb, cr, c_stride, max_mcu_rows)
    }

    /// Enable native 8-bit Y/Cb/Cr lending before reading any rows. Only
    /// untransformed sequential YCbCr/Gray readers are admitted; interpretation
    /// stays in JPEG's full-range BT.601 code domain, with centered chroma.
    pub fn enable_native_planar(&mut self) -> Result<()> {
        self.require_row(None)?;
        if self.current_row != 0
            || self.precision != 8
            || self.strip.output_target != crate::decode::OutputTarget::Srgb8
            || self.crop.is_some()
            || !matches!(self.color_model, ColorModel::Gray | ColorModel::YCbCr)
            || self.buffered_rgb.is_some()
            || self.buffered_native.is_some()
            || self.predictive.is_some()
            || self.component_rows.is_some()
            || self.stored_coeffs.is_some()
            || self.deblocked.is_some()
            || self.deblock_mode != DeblockMode::Off
        {
            return Err(Error::unsupported_feature(
                "native strip requires sequential 8-bit YCbCr/Gray without transform",
            ));
        }
        #[cfg(feature = "parallel")]
        if self.wave_state.is_some() {
            return Err(Error::unsupported_feature(
                "native lending requires a sequential strip reader",
            ));
        }
        self.native_output = true;
        Ok(())
    }

    /// Lend one native MCU strip, bypassing chroma upsampling and RGB conversion.
    /// Returned bytes borrow reusable strip storage until the next mutable read.
    pub fn next_native_strip(&mut self) -> Result<Option<zenpixels::PlanarView<'_>>> {
        if self.is_finished() {
            return Ok(None);
        }
        if !self.native_output {
            self.enable_native_planar()?;
        }
        self.decode_mcu_row()?;
        self.take_decoded_native_strip().map(Some)
    }

    #[cfg(all(feature = "parallel", feature = "zencodec"))]
    pub(crate) fn advance_native_wave(&mut self, rows: usize) {
        self.current_row += rows;
        self.current_mcu_row = self.current_row / self.strip.mcu_height;
        self.mcu_count = (self.current_mcu_row * self.strip.mcu_cols()) as u32;
        self.next_restart_num =
            ((self.mcu_count / u32::from(self.restart_interval)).saturating_sub(1) & 7) as u8;
        self.decoder_state = None;
        self.mcu_row_decoded = false;
        self.row_in_mcu = 0;
    }

    #[cfg(feature = "zencodec")]
    pub(crate) fn write_decoded_native_strip(
        &mut self,
        dst: &mut zenpixels::PlanarViewMut<'_>,
    ) -> Result<usize> {
        use zenpixels::PlaneRole;
        if !self.native_output || !self.mcu_row_decoded {
            return Err(Error::invalid_state("no native MCU row"));
        }
        let h = self
            .strip
            .mcu_height
            .min(self.height as usize - self.current_row);
        if dst.width() != self.width || dst.height() as usize != h {
            return Err(Error::invalid_state("native destination strip geometry"));
        }
        let gray = self.num_components == 1;
        for role in [PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr] {
            if gray && role != PlaneRole::Y {
                continue;
            }
            let p = dst
                .planes_mut()
                .iter_mut()
                .find(|p| p.format().role() == role)
                .ok_or_else(|| Error::invalid_state("missing native destination plane"))?;
            let width = p.width() as usize;
            for row in 0..p.height() as usize {
                let src = match role {
                    PlaneRole::Y => self.strip.y_row(row, width),
                    PlaneRole::Cb => self.strip.chroma_row_native(row, width).0,
                    _ => self.strip.chroma_row_native(row, width).1,
                };
                for (dst, &src) in p.row_mut(row as u32).iter_mut().zip(src) {
                    *dst = src.clamp(0, 255) as u8;
                }
            }
        }
        self.current_row += h;
        self.advance_mcu_row();
        Ok(h)
    }

    pub(crate) fn take_decoded_native_strip(&mut self) -> Result<zenpixels::PlanarView<'_>> {
        use zenpixels::{PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleType};
        if !self.native_output || !self.mcu_row_decoded {
            return Err(Error::invalid_state("no decoded native strip"));
        }
        let w = self.width as usize;
        let h = self
            .strip
            .mcu_height
            .min(self.height as usize - self.current_row);
        let gray = self.num_components == 1;
        let hf = self.strip.subsampling.h_samp_factor_luma() as usize;
        let vf = self.strip.subsampling.v_samp_factor_luma() as usize;
        let cw = w.div_ceil(hf);
        let ch = h.div_ceil(vf);
        let ylen = w * h;
        let clen = if gray { 0 } else { cw * ch };
        let needed = ylen + 2 * clen;
        self.native_strip
            .try_reserve(needed.saturating_sub(self.native_strip.len()))
            .map_err(|_| Error::allocation_failed(needed, "native planar strip"))?;
        self.native_strip.resize(needed, 0);
        for row in 0..h {
            for (dst, &src) in self.native_strip[row * w..(row + 1) * w]
                .iter_mut()
                .zip(self.strip.y_row(row, w))
            {
                *dst = src.clamp(0, 255) as u8;
            }
        }
        if !gray {
            for row in 0..ch {
                let (cb, cr) = self.strip.chroma_row_native(row, cw);
                for x in 0..cw {
                    self.native_strip[ylen + row * cw + x] = cb[x].clamp(0, 255) as u8;
                    self.native_strip[ylen + clen + row * cw + x] = cr[x].clamp(0, 255) as u8;
                }
            }
        }
        self.current_row += h;
        self.advance_mcu_row();
        let y = PlaneView::from_samples(
            &self.native_strip[..ylen],
            w as u32,
            h as u32,
            PlaneFormat::new(PlaneRole::Y, SampleType::U8),
        )
        .map_err(native_planar_geometry_error)?;
        let planes = if gray {
            PlanarView::new(w as u32, h as u32, &[y])
        } else {
            let fmt =
                |role| PlaneFormat::new(role, SampleType::U8).with_subsampling(hf as u8, vf as u8);
            let cb = PlaneView::from_samples(
                &self.native_strip[ylen..ylen + clen],
                cw as u32,
                ch as u32,
                fmt(PlaneRole::Cb),
            )
            .map_err(native_planar_geometry_error)?;
            let cr = PlaneView::from_samples(
                &self.native_strip[ylen + clen..],
                cw as u32,
                ch as u32,
                fmt(PlaneRole::Cr),
            )
            .map_err(native_planar_geometry_error)?;
            PlanarView::new(w as u32, h as u32, &[y, cb, cr])
        }
        .map_err(native_planar_geometry_error)?;
        Ok(planes
            .with_color(if gray {
                zenpixels::ColorSpace::GRAY_SRGB
            } else {
                zenpixels::ColorSpace::SRGB
            })
            .with_matrix_coefficients(zenpixels::MatrixCoefficients::BT601)
            .with_range_override(zenpixels::SignalRange::Full))
    }

    /// Sequential implementation of `read_rows_ycbcr_native_i16`.
    fn read_rows_planar_i16_seq(
        &mut self,
        y: &mut [i16],
        y_stride: usize,
        cb: &mut [i16],
        cr: &mut [i16],
        c_stride: usize,
        max_mcu_rows: usize,
    ) -> Result<(usize, usize)> {
        let luma_width = self.width as usize;
        let chroma_width = self.strip.chroma_strip_width;
        let luma_rows_per_mcu = self.strip.mcu_height;
        let chroma_rows_per_mcu = self.strip.chroma_strip_height;
        let out_height = self.height as usize;
        let is_grayscale = self.num_components == 1;

        let total_mcu_rows = (out_height + luma_rows_per_mcu - 1) / luma_rows_per_mcu;
        let mut total_luma_rows = 0usize;
        let mut total_chroma_rows = 0usize;

        for _ in 0..max_mcu_rows {
            self.stop.check()?;
            if self.current_mcu_row >= total_mcu_rows {
                break;
            }

            // Decode this MCU row (entropy + IDCT + upsample; we ignore the upsample result)
            self.decode_mcu_row()?;

            // How many luma pixel rows in this MCU row?
            let remaining_luma =
                out_height.saturating_sub(self.current_mcu_row * luma_rows_per_mcu);
            let luma_rows_this = luma_rows_per_mcu.min(remaining_luma);

            // How many chroma pixel rows in this MCU row?
            let chroma_height_total = if is_grayscale {
                0
            } else {
                self.chroma_height() as usize
            };
            let remaining_chroma =
                chroma_height_total.saturating_sub(self.current_mcu_row * chroma_rows_per_mcu);
            let chroma_rows_this = chroma_rows_per_mcu.min(remaining_chroma);

            let strip_cols_y = luma_width.min(self.strip.strip_width);
            let strip_cols_c = chroma_width.min(self.strip.chroma_strip_stride);

            // Copy luma rows
            for row in 0..luma_rows_this {
                let src = self.strip.y_row(row, strip_cols_y);
                let dst_off = (total_luma_rows + row) * y_stride;
                y[dst_off..dst_off + luma_width.min(strip_cols_y)]
                    .copy_from_slice(&src[..luma_width.min(strip_cols_y)]);
            }

            // Copy chroma rows
            if !is_grayscale {
                for row in 0..chroma_rows_this {
                    let (cb_src, cr_src) = self.strip.chroma_row_native(row, strip_cols_c);
                    let dst_off = (total_chroma_rows + row) * c_stride;
                    let copy_width = chroma_width.min(strip_cols_c);
                    cb[dst_off..dst_off + copy_width].copy_from_slice(&cb_src[..copy_width]);
                    cr[dst_off..dst_off + copy_width].copy_from_slice(&cr_src[..copy_width]);
                }
            }

            total_luma_rows += luma_rows_this;
            total_chroma_rows += chroma_rows_this;

            // The next row read starts after this MCU row, even when a row
            // read left the cursor inside it.
            let end = self.current_mcu_row * luma_rows_per_mcu + luma_rows_this;
            if let Some(progress) = self.progress {
                progress.advance((end - self.current_row) as u64);
            }
            self.current_row = end;
            self.advance_mcu_row();
        }

        Ok((total_luma_rows, total_chroma_rows))
    }
}

/// Convert sRGB u8 to linear f32 via 256-entry LUT.
#[inline]
fn srgb_to_linear(srgb: u8) -> f32 {
    linear_srgb::default::srgb_u8_to_linear(srgb)
}

/// The plane conversion a strip reader applies for `model`. Models without
/// one (XYB, CMYK, YCCK) never reach a strip reader (`PathPlan::strip`); a
/// caller that sends one is a bug, reported rather than converted wrongly.
fn plane_matrix(model: ColorModel, idct_method: super::IdctMethod) -> Result<PlaneMatrix> {
    model.plane_matrix(idct_method).ok_or_else(|| {
        Error::internal("strip reader built for a colour model without a row kernel")
    })
}

/// Clamp an IDCT sample to 8 bits.
#[inline(always)]
fn u8c(v: i16) -> u8 {
    v.clamp(0, 255) as u8
}

/// Linearize an integer IDCT sample through the exact 8-bit table.
#[inline(always)]
fn lin_i16(v: i16) -> f32 {
    srgb_to_linear(u8c(v))
}

/// What a `read_*` call derives its rows from.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RowKind {
    /// RGB, or any read but gray of a colour frame.
    Rgb,
    /// Luma: gray reads.
    Gray,
    /// Source components without colour conversion.
    Components,
}

/// Strip rows under `Boundary4Tap`, filtered as one-shot decoding filters its
/// whole output (`deblock::boundary`): converted to 8-bit RGB or gray,
/// vertical edges filtered as each row arrives and each horizontal edge once
/// the row below it does. Image row `y` sits in slot `y % 8`; conversion runs
/// at most three rows ahead of delivery.
struct DeblockRows {
    rows: Vec<u8>,
    row_bytes: usize,
    channels: usize,
    /// Image rows converted so far.
    produced: usize,
    /// Set if an error interrupted row conversion after advancing reader state.
    failed: bool,
}

impl DeblockRows {
    fn row(&self, y: usize) -> &[u8] {
        let start = y % 8 * self.row_bytes;
        &self.rows[start..start + self.row_bytes]
    }

    fn row_mut(&mut self, y: usize) -> &mut [u8] {
        let start = y % 8 * self.row_bytes;
        &mut self.rows[start..start + self.row_bytes]
    }

    /// Filters the edge at a multiple of 8, whose rows sit in slots 6, 7, 0
    /// and 1.
    fn filter_edge(&mut self, taps: &Taps) {
        let bytes = self.row_bytes;
        let (below, above) = self.rows.split_at_mut(2 * bytes);
        let (q0, q1) = below.split_at_mut(bytes);
        let (p1, p0) = above[4 * bytes..].split_at_mut(bytes);
        crate::deblock::boundary::filter_rows_horizontal_u8(p1, p0, q0, q1, taps);
    }
}

/// `Boundary4Tap`'s strength for a reader of a `width` x `height` image, as
/// one-shot 8-bit decoding derives it (luma DC step; `Auto` and
/// `AutoStreamable` filter 8-bit output the same way), or None when the
/// filter would leave the image unchanged.
pub(super) fn boundary_strength(
    mode: DeblockMode,
    luma_quant: Option<&[u16; DCT_BLOCK_SIZE]>,
    width: u32,
    height: u32,
) -> Option<Taps> {
    let filters = matches!(
        mode,
        DeblockMode::Boundary4Tap | DeblockMode::Auto | DeblockMode::AutoStreamable
    );
    let strength = BoundaryStrength::from_dc_quant(luma_quant.map_or(1, |q| q[0]));
    (filters && !strength.skips(width as usize, height as usize)).then(|| Taps::new(&strength))
}

/// A buffered frame's gray output, from its `luma_decode`. The reader
/// already holds `held` bytes of decoded RGB, so the gray decode gets what
/// is left of the memory budget.
fn decode_luma(
    config: &super::DecodeConfig,
    data: &[u8],
    stop: &dyn enough::Stop,
    held: usize,
) -> Result<Vec<u8>> {
    let mut config = config.clone();
    if config.max_memory != 0 {
        // 0 means unlimited, so the remainder is never 0.
        config.max_memory = config.max_memory.saturating_sub(held as u64).max(1);
    }
    let gray = config.decode_dyn(data, stop)?.into_pixels_u8();
    gray.ok_or_else(|| Error::internal("gray decode returned no 8-bit pixels"))
}

/// One output row's source data, cropped to the output columns.
#[derive(Clone, Copy)]
enum RowSrc<'r> {
    Native(&'r [u16], usize, ColorModel),
    /// Decoded RGB, three bytes per pixel (buffered and wave readers).
    Rgb8(&'r [u8]),
    /// Decoded gray, one byte per pixel (buffered reader of a grayscale frame).
    Gray8(&'r [u8]),
    /// Strip planes (streaming and coefficient readers). `c1`/`c2` are empty
    /// for grayscale; their meaning is the reader's [`PlaneMatrix`].
    Planes(&'r [i16], &'r [i16], &'r [i16]),
}

impl RowSrc<'_> {
    fn components16<const N: usize>(self, x: usize, max: i32) -> [u16; N] {
        core::array::from_fn(|c| match self {
            Self::Native(p, n, _) => p[x * n + c],
            Self::Planes(y, cb, cr) => ([y, cb, cr][c][x] as i32).clamp(0, max) as u16,
            _ => unreachable!("converted rows cannot supply source components"),
        })
    }

    fn len(self) -> usize {
        match self {
            Self::Native(p, c, _) => p.len() / c,
            Self::Planes(y, _, _) => y.len(),
            Self::Rgb8(p) => p.len() / 3,
            Self::Gray8(p) => p.len(),
        }
    }
    fn rgb16(self, x: usize, precision: u8, matrix: PlaneMatrix) -> [u16; 3] {
        match self {
            Self::Native(p, 1, _) => [p[x]; 3],
            Self::Native(p, c, model) => {
                let p = &p[x * c..(x + 1) * c];
                let max = (1u32 << precision) - 1;
                match model {
                    ColorModel::YCbCr => native_ycbcr([p[0], p[1], p[2]], precision),
                    ColorModel::Cmyk | ColorModel::Ycck => {
                        let cmy = if model == ColorModel::Ycck {
                            native_ycbcr([p[0], p[1], p[2]], precision).map(|v| max as u16 - v)
                        } else {
                            [p[0], p[1], p[2]]
                        };
                        cmy.map(|v| ((v as u32 * p[3] as u32 + max / 2) / max) as u16)
                    }
                    _ => [p[0], p[1], p[2]],
                }
            }
            Self::Gray8(p) => [p[x] as u16; 3],
            Self::Rgb8(p) => [p[x * 3] as u16, p[x * 3 + 1] as u16, p[x * 3 + 2] as u16],
            Self::Planes(y, cb, cr) => {
                if precision == 8 {
                    let mut pixel = [0u8; 3];
                    RowKernel::new(matrix, Layout8::Rgb).row(
                        &y[x..x + 1],
                        if cb.is_empty() { &[] } else { &cb[x..x + 1] },
                        if cr.is_empty() { &[] } else { &cr[x..x + 1] },
                        &mut pixel,
                    );
                    return pixel.map(u16::from);
                }
                let max = (1i64 << precision) - 1;
                let clamp = |v: i64| v.clamp(0, max) as u16;
                match matrix {
                    PlaneMatrix::Gray => [clamp(y[x] as i64); 3],
                    PlaneMatrix::Identity => {
                        [clamp(y[x] as i64), clamp(cb[x] as i64), clamp(cr[x] as i64)]
                    }
                    PlaneMatrix::YCbCr { .. } => native_ycbcr(
                        [clamp(y[x] as i64), clamp(cb[x] as i64), clamp(cr[x] as i64)],
                        precision,
                    ),
                }
            }
        }
    }
    fn write_native_u8(self, precision: u8, matrix: PlaneMatrix, layout: Layout8, out: &mut [u8]) {
        let max = (1u32 << precision) - 1;
        let scale = |v: u16| ((v as u32 * 255 + max / 2) / max) as u8;
        for (x, dst) in out.chunks_exact_mut(layout.bytes_per_pixel()).enumerate() {
            if layout == Layout8::Gray {
                dst[0] = scale(self.gray16(x, precision, matrix));
            } else {
                let [r, g, b] = self.rgb16(x, precision, matrix).map(scale);
                let pixel = if matches!(layout, Layout8::Bgr | Layout8::Bgrx) {
                    [b, g, r]
                } else {
                    [r, g, b]
                };
                dst[..3].copy_from_slice(&pixel);
                if dst.len() == 4 {
                    dst[3] = 255;
                }
            }
        }
    }

    fn gray16(self, x: usize, precision: u8, matrix: PlaneMatrix) -> u16 {
        if let Self::Native(p, n, ColorModel::Gray | ColorModel::YCbCr) = self {
            return p[x * n];
        }
        if let Self::Planes(y, _, _) = self
            && matrix != PlaneMatrix::Identity
        {
            return (y[x] as i64).clamp(0, (1i64 << precision) - 1) as u16;
        }
        let [r, g, b] = self.rgb16(x, precision, matrix).map(u64::from);
        ((19595 * r + 38470 * g + 7471 * b + 32768) >> 16) as u16
    }
}

/// Convert sRGB f32 (0.0-1.0) to linear f32.
///
/// Out-of-range values from IDCT are clamped to [0, 1] — JPEG pixel values
/// are inherently [0, 255], so clamping is correct for decode output.
#[inline]
fn srgb_to_linear_f32(s: f32) -> f32 {
    linear_srgb::default::srgb_to_linear(s)
}

fn native_ycbcr(p: [u16; 3], precision: u8) -> [u16; 3] {
    let max = (1i64 << precision) - 1;
    let [y, b, r] = p.map(i64::from);
    let (b, r) = (b - (1 << (precision - 1)), r - (1 << (precision - 1)));
    [
        y + ((91881 * r + 32768) >> 16),
        y + ((-22554 * b - 46802 * r + 32768) >> 16),
        y + ((116130 * b + 32768) >> 16),
    ]
    .map(|v| v.clamp(0, max) as u16)
}

fn frame_component_ids(data: &[u8]) -> [u8; MAX_COMPONENTS] {
    use crate::container::marker::{self, MarkerKind};
    let mut ids = [0; MAX_COMPONENTS];
    if let Some(frame) = marker::iter(data).find(|s| matches!(s.kind, MarkerKind::Sof(_)))
        && let Some(components) = frame.payload.get(6..)
    {
        for (id, c) in ids.iter_mut().zip(components.as_chunks::<3>().0.iter()) {
            *id = c[0];
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converted_row_lengths_and_gray_rgb() {
        let gray = RowSrc::Gray8(&[17, 29]);
        assert_eq!(gray.len(), 2);
        assert_eq!(gray.rgb16(1, 8, PlaneMatrix::Identity), [29; 3]);
        let rgb = RowSrc::Rgb8(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(rgb.len(), 2);
        assert_eq!(rgb.rgb16(1, 8, PlaneMatrix::Identity), [4, 5, 6]);
    }

    #[test]
    #[should_panic(expected = "converted rows cannot supply source components")]
    fn converted_rows_cannot_be_mislabeled_as_native() {
        RowSrc::Rgb8(&[1, 2, 3]).components16::<3>(0, 255);
    }

    /// Helper to encode RGB pixels with 4:4:4 (no subsampling).
    /// This ensures the streaming decode path is used, which matches the scanline reader's
    /// integer IDCT implementation.
    fn encode_rgb(width: u32, height: u32, pixels: &[u8], quality: f32) -> Vec<u8> {
        use crate::encode::v2::{ChromaSubsampling, EncoderConfig, PixelLayout};
        use enough::Unstoppable;
        // Use 4:4:4 to ensure streaming decode path is used (same IDCT as scanline reader)
        let config = EncoderConfig::ycbcr(quality, ChromaSubsampling::None);
        let mut enc = config
            .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
            .unwrap();
        enc.push_packed(pixels, Unstoppable).unwrap();
        enc.finish().unwrap()
    }

    /// Helper to encode RGB pixels with subsampling (baseline mode for test stability)
    fn encode_rgb_subsampled(
        width: u32,
        height: u32,
        pixels: &[u8],
        quality: f32,
        subsampling: crate::encode::v2::ChromaSubsampling,
    ) -> Vec<u8> {
        use crate::encode::v2::{EncoderConfig, PixelLayout};
        use enough::Unstoppable;
        let config = EncoderConfig::ycbcr(quality, subsampling).progressive(false);
        let mut enc = config
            .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
            .unwrap();
        enc.push_packed(pixels, Unstoppable).unwrap();
        enc.finish().unwrap()
    }

    /// Compare two u8 slices and return (max_diff, diff_count, first_diff_idx)
    fn compare_u8_slices(a: &[u8], b: &[u8]) -> (u8, usize, Option<usize>) {
        assert_eq!(a.len(), b.len(), "slice length mismatch");
        let mut max_diff: u8 = 0;
        let mut diff_count: usize = 0;
        let mut first_diff_idx: Option<usize> = None;

        for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
            let diff = (va as i16 - vb as i16).unsigned_abs() as u8;
            if diff > 0 {
                diff_count += 1;
                if first_diff_idx.is_none() {
                    first_diff_idx = Some(i);
                }
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        (max_diff, diff_count, first_diff_idx)
    }

    /// Compare two f32 slices and return (max_diff, diff_count, first_diff_idx)
    #[allow(dead_code)]
    fn compare_f32_slices(a: &[f32], b: &[f32]) -> (f32, usize, Option<usize>) {
        assert_eq!(a.len(), b.len(), "slice length mismatch");
        let mut max_diff: f32 = 0.0;
        let mut diff_count: usize = 0;
        let mut first_diff_idx: Option<usize> = None;

        for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
            let diff = (va - vb).abs();
            if diff > 1e-6 {
                diff_count += 1;
                if first_diff_idx.is_none() {
                    first_diff_idx = Some(i);
                }
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        (max_diff, diff_count, first_diff_idx)
    }

    /// Assert slices are equal, with detailed diff info on failure
    fn assert_slices_equal_u8(actual: &[u8], expected: &[u8], context: &str) {
        let (max_diff, diff_count, first_diff_idx) = compare_u8_slices(actual, expected);
        if diff_count > 0 {
            let first_idx = first_diff_idx.unwrap();
            panic!(
                "{}: slices differ - max_diff={}, diff_count={}/{} ({:.2}%), first_diff at idx {} (actual={}, expected={})",
                context,
                max_diff,
                diff_count,
                actual.len(),
                100.0 * diff_count as f64 / actual.len() as f64,
                first_idx,
                actual[first_idx],
                expected[first_idx]
            );
        }
    }

    /// Assert f32 slices are equal, with detailed diff info on failure
    #[allow(dead_code)]
    fn assert_slices_equal_f32(actual: &[f32], expected: &[f32], context: &str) {
        let (max_diff, diff_count, first_diff_idx) = compare_f32_slices(actual, expected);
        if diff_count > 0 {
            let first_idx = first_diff_idx.unwrap();
            panic!(
                "{}: slices differ - max_diff={:.6}, diff_count={}/{} ({:.2}%), first_diff at idx {} (actual={:.6}, expected={:.6})",
                context,
                max_diff,
                diff_count,
                actual.len(),
                100.0 * diff_count as f64 / actual.len() as f64,
                first_idx,
                actual[first_idx],
                expected[first_idx]
            );
        }
    }

    #[test]
    fn test_srgb_to_linear() {
        // Black
        assert!((srgb_to_linear(0) - 0.0).abs() < 1e-6);
        // White
        assert!((srgb_to_linear(255) - 1.0).abs() < 1e-6);
        // Mid-gray (sRGB 128 ≈ linear 0.2159)
        assert!((srgb_to_linear(128) - 0.2159).abs() < 0.01);
    }

    #[test]
    fn test_scanline_reader_rgb8() {
        use crate::decode::Decoder;

        // Create test image - 64x48 for multiple MCU rows
        let width = 64u32;
        let height = 48u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                pixels[idx] = (x * 4) as u8; // R gradient
                pixels[idx + 1] = (y * 5) as u8; // G gradient
                pixels[idx + 2] = 128; // B constant
            }
        }

        // Encode as baseline 4:4:4 (default)
        let jpeg = encode_rgb(width, height, &pixels, 95.0);

        // Decode normally for comparison
        let decoder = Decoder::new();
        let decoded = decoder
            .decode(&jpeg, enough::Unstoppable)
            .expect("decode failed");

        // Decode via scanline reader
        let mut reader = decoder
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed");
        assert_eq!(reader.width(), width);
        assert_eq!(reader.height(), height);

        let mut scanline_pixels = vec![0u8; (width * height * 3) as usize];

        // Read all rows
        let mut total_rows = 0;
        while !reader.is_finished() {
            let remaining = height as usize - total_rows;
            let stride = (width * 3) as usize;
            let buf_start = total_rows * stride;
            let output =
                imgref::ImgRefMut::new(&mut scanline_pixels[buf_start..], stride, remaining);
            let rows = reader
                .read_rows_rgb8(output)
                .expect("read_rows_rgb8 failed");
            total_rows += rows;
        }

        assert_eq!(total_rows, height as usize);

        // Compare outputs - should be identical
        assert_eq!(
            scanline_pixels.len(),
            decoded.pixels_u8().unwrap().len(),
            "output size mismatch"
        );
        assert_slices_equal_u8(
            &scanline_pixels,
            decoded.pixels_u8().unwrap(),
            "test_scanline_reader_rgb8",
        );
    }

    #[test]
    fn test_scanline_reader_partial_reads() {
        use crate::decode::Decoder;

        // Create test image - 32x32
        let width = 32u32;
        let height = 32u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                pixels[idx] = ((x + y) * 4) as u8;
                pixels[idx + 1] = ((x * 2 + y) % 256) as u8;
                pixels[idx + 2] = ((y * 2 + x) % 256) as u8;
            }
        }

        let jpeg = encode_rgb(width, height, &pixels, 90.0);

        let decoder = Decoder::new();
        let decoded = decoder
            .decode(&jpeg, enough::Unstoppable)
            .expect("decode failed");

        // Read in small chunks (3 rows at a time)
        let mut reader = decoder
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed");
        let mut scanline_pixels = vec![0u8; (width * height * 3) as usize];
        let stride = (width * 3) as usize;

        let mut total_rows = 0;
        while !reader.is_finished() {
            let chunk_size = 3; // Read 3 rows at a time
            let rows_to_read = chunk_size.min(height as usize - total_rows);
            let buf_start = total_rows * stride;
            let output =
                imgref::ImgRefMut::new(&mut scanline_pixels[buf_start..], stride, rows_to_read);
            let rows = reader.read_rows_rgb8(output).expect("read failed");
            assert!(rows > 0 || reader.is_finished());
            total_rows += rows;
        }

        assert_eq!(total_rows, height as usize);
        assert_slices_equal_u8(
            &scanline_pixels,
            decoded.pixels_u8().unwrap(),
            "test_scanline_reader_partial_reads",
        );
    }

    #[test]
    fn test_scanline_reader_rgbx8() {
        use crate::decode::Decoder;

        let width = 24u32;
        let height = 24u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for i in 0..pixels.len() {
            pixels[i] = ((i * 7) % 256) as u8;
        }

        let jpeg = encode_rgb(width, height, &pixels, 85.0);

        let decoder = Decoder::new();
        let decoded = decoder
            .decode(&jpeg, enough::Unstoppable)
            .expect("decode failed");

        let mut reader = decoder
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed");
        let mut rgbx_pixels = vec![0u8; (width * height * 4) as usize];
        let stride = (width * 4) as usize;

        let mut total_rows = 0;
        while !reader.is_finished() {
            let remaining = height as usize - total_rows;
            let buf_start = total_rows * stride;
            let output = imgref::ImgRefMut::new(&mut rgbx_pixels[buf_start..], stride, remaining);
            let rows = reader.read_rows_rgbx8(output).expect("read failed");
            total_rows += rows;
        }

        // Verify RGBX matches RGB with alpha=255
        // First collect stats
        let mut max_diff: u8 = 0;
        let mut diff_count: usize = 0;
        let mut first_diff: Option<(usize, usize, &str, u8, u8)> = None;

        for y in 0..height as usize {
            for x in 0..width as usize {
                let rgb_idx = (y * width as usize + x) * 3;
                let rgbx_idx = (y * width as usize + x) * 4;

                for (c, name) in [(0, "R"), (1, "G"), (2, "B")] {
                    let actual = rgbx_pixels[rgbx_idx + c];
                    let expected = decoded.pixels_u8().unwrap()[rgb_idx + c];
                    let diff = (actual as i16 - expected as i16).unsigned_abs() as u8;
                    if diff > 0 {
                        diff_count += 1;
                        if first_diff.is_none() {
                            first_diff = Some((x, y, name, actual, expected));
                        }
                        if diff > max_diff {
                            max_diff = diff;
                        }
                    }
                }
                assert_eq!(rgbx_pixels[rgbx_idx + 3], 255, "Alpha should be 255");
            }
        }

        if diff_count > 0 {
            let (x, y, ch, actual, expected) = first_diff.unwrap();
            let total = (width * height * 3) as usize;
            panic!(
                "test_scanline_reader_rgbx8: max_diff={}, diff_count={}/{} ({:.2}%), first_diff at ({},{}) {}={} expected={}",
                max_diff,
                diff_count,
                total,
                100.0 * diff_count as f64 / total as f64,
                x,
                y,
                ch,
                actual,
                expected
            );
        }
    }

    #[test]
    fn test_scanline_reader_rgba_f32() {
        use crate::decode::Decoder;

        let width = 16u32;
        let height = 16u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for i in 0..pixels.len() {
            pixels[i] = ((i * 11) % 256) as u8;
        }

        let jpeg = encode_rgb(width, height, &pixels, 90.0);

        let decoder = Decoder::new();
        let decoded = decoder
            .decode(&jpeg, enough::Unstoppable)
            .expect("decode failed");

        let mut reader = decoder
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed");
        let mut rgba_pixels = vec![0.0f32; (width * height * 4) as usize];
        let stride = (width * 4) as usize;

        let mut total_rows = 0;
        while !reader.is_finished() {
            let remaining = height as usize - total_rows;
            let buf_start = total_rows * stride;
            let output = imgref::ImgRefMut::new(&mut rgba_pixels[buf_start..], stride, remaining);
            let rows = reader.read_rows_rgba_f32(output).expect("read failed");
            total_rows += rows;
        }

        // Verify values are in valid range
        for (i, &val) in rgba_pixels.iter().enumerate() {
            if i % 4 == 3 {
                // Alpha channel
                assert!(
                    (val - 1.0).abs() < 1e-6,
                    "Alpha at {} should be 1.0, got {}",
                    i,
                    val
                );
            } else {
                // RGB channels should be in [0, 1] range
                assert!(
                    (0.0..=1.0).contains(&val),
                    "Value at {} should be in [0,1], got {}",
                    i,
                    val
                );
            }
        }

        // Verify RGB matches (converting back from linear)
        let mut max_diff: f32 = 0.0;
        let mut diff_count: usize = 0;
        let mut first_diff: Option<(usize, usize, usize, f32, f32)> = None;

        for y in 0..height as usize {
            for x in 0..width as usize {
                let rgb_idx = (y * width as usize + x) * 3;
                let rgba_idx = (y * width as usize + x) * 4;

                for c in 0..3 {
                    let expected_linear = srgb_to_linear(decoded.pixels_u8().unwrap()[rgb_idx + c]);
                    let actual_linear = rgba_pixels[rgba_idx + c];
                    let diff = (expected_linear - actual_linear).abs();
                    if diff > 0.01 {
                        diff_count += 1;
                        if first_diff.is_none() {
                            first_diff = Some((x, y, c, actual_linear, expected_linear));
                        }
                        if diff > max_diff {
                            max_diff = diff;
                        }
                    }
                }
            }
        }

        if diff_count > 0 {
            let (x, y, c, actual, expected) = first_diff.unwrap();
            let total = (width * height * 3) as usize;
            panic!(
                "test_scanline_reader_rgba_f32: max_diff={:.6}, diff_count={}/{} ({:.2}%), first_diff at ({},{}) ch{}={:.6} expected={:.6}",
                max_diff,
                diff_count,
                total,
                100.0 * diff_count as f64 / total as f64,
                x,
                y,
                c,
                actual,
                expected
            );
        }
    }

    #[test]
    fn test_scanline_reader_ycbcr_planes() {
        use crate::decode::Decoder;

        let width = 32u32;
        let height = 24u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for i in 0..pixels.len() {
            pixels[i] = ((i * 13) % 256) as u8;
        }

        let jpeg = encode_rgb(width, height, &pixels, 90.0);

        let decoder = Decoder::new();

        let mut reader = decoder
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed");
        let plane_size = (width * height) as usize;
        let mut y_plane = vec![0.0f32; plane_size];
        let mut cb_plane = vec![0.0f32; plane_size];
        let mut cr_plane = vec![0.0f32; plane_size];

        let mut total_rows = 0;
        while !reader.is_finished() {
            let remaining = height as usize - total_rows;
            let offset = total_rows * width as usize;
            let rows = reader
                .read_rows_ycbcr_f32(
                    &mut y_plane[offset..],
                    &mut cb_plane[offset..],
                    &mut cr_plane[offset..],
                    width as usize,
                    remaining,
                )
                .expect("read failed");
            total_rows += rows;
        }

        // Verify Y values are in [0, 1] and Cb/Cr in [-0.5, 0.5]
        for i in 0..plane_size {
            assert!(
                (0.0..=1.0).contains(&y_plane[i]),
                "Y[{}] = {} out of range",
                i,
                y_plane[i]
            );
            assert!(
                (-0.6..=0.6).contains(&cb_plane[i]),
                "Cb[{}] = {} out of range",
                i,
                cb_plane[i]
            );
            assert!(
                (-0.6..=0.6).contains(&cr_plane[i]),
                "Cr[{}] = {} out of range",
                i,
                cr_plane[i]
            );
        }
    }

    #[test]
    fn test_scanline_reader_non_mcu_aligned() {
        use crate::decode::Decoder;

        // Non-MCU-aligned dimensions (not multiples of 8)
        let width = 37u32;
        let height = 29u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                pixels[idx] = (x * 7) as u8;
                pixels[idx + 1] = (y * 9) as u8;
                pixels[idx + 2] = ((x + y) * 3) as u8;
            }
        }

        let jpeg = encode_rgb(width, height, &pixels, 90.0);

        let decoder = Decoder::new();
        let decoded = decoder
            .decode(&jpeg, enough::Unstoppable)
            .expect("decode failed");

        let mut reader = decoder
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed");
        let mut scanline_pixels = vec![0u8; (width * height * 3) as usize];
        let stride = (width * 3) as usize;

        let mut total_rows = 0;
        while !reader.is_finished() {
            let remaining = height as usize - total_rows;
            let buf_start = total_rows * stride;
            let output =
                imgref::ImgRefMut::new(&mut scanline_pixels[buf_start..], stride, remaining);
            let rows = reader.read_rows_rgb8(output).expect("read failed");
            total_rows += rows;
        }

        assert_eq!(total_rows, height as usize);
        assert_slices_equal_u8(
            &scanline_pixels,
            decoded.pixels_u8().unwrap(),
            "test_scanline_reader_non_mcu_aligned",
        );
    }

    #[test]
    fn test_scanline_reader_420() {
        use crate::decode::Decoder;
        use crate::encode::v2::ChromaSubsampling;

        // Create test image - 64x48 for multiple MCU rows
        // 4:2:0 has 16x16 MCUs, so this is 4x3 MCUs
        let width = 64u32;
        let height = 48u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                pixels[idx] = (x * 4) as u8; // R gradient
                pixels[idx + 1] = (y * 5) as u8; // G gradient
                pixels[idx + 2] = 128; // B constant
            }
        }

        // Encode as 4:2:0
        let jpeg = encode_rgb_subsampled(width, height, &pixels, 95.0, ChromaSubsampling::Quarter);

        // Decode normally for comparison
        let decoder = Decoder::new();
        let decoded = decoder
            .decode(&jpeg, enough::Unstoppable)
            .expect("decode failed");

        // Decode via scanline reader
        let mut reader = decoder
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed");
        assert_eq!(reader.width(), width);
        assert_eq!(reader.height(), height);
        assert_eq!(reader.subsampling(), Subsampling::S420);

        let mut scanline_pixels = vec![0u8; (width * height * 3) as usize];
        let stride = (width * 3) as usize;

        let mut total_rows = 0;
        while !reader.is_finished() {
            let remaining = height as usize - total_rows;
            let buf_start = total_rows * stride;
            let output =
                imgref::ImgRefMut::new(&mut scanline_pixels[buf_start..], stride, remaining);
            let rows = reader
                .read_rows_rgb8(output)
                .expect("read_rows_rgb8 failed");
            total_rows += rows;
        }

        assert_eq!(total_rows, height as usize);
        assert_eq!(
            scanline_pixels.len(),
            decoded.pixels_u8().unwrap().len(),
            "output size mismatch"
        );

        // Compare outputs with tolerance - scanline reader uses simpler i16 processing
        // while regular decoder uses f32 with bias computation, so outputs won't be bit-identical
        let mut max_diff = 0i32;
        let mut total_diff = 0u64;
        for (i, (&a, &b)) in scanline_pixels
            .iter()
            .zip(decoded.pixels_u8().unwrap().iter())
            .enumerate()
        {
            let diff = (a as i32 - b as i32).abs();
            max_diff = max_diff.max(diff);
            total_diff += diff as u64;
            if diff > 10 {
                panic!(
                    "Pixel at index {} differs by {} (scanline={}, regular={})",
                    i, diff, a, b
                );
            }
        }
        let avg_diff = total_diff as f64 / scanline_pixels.len() as f64;
        assert!(
            avg_diff < 3.0,
            "Average pixel difference {} too high (max diff: {})",
            avg_diff,
            max_diff
        );
    }

    #[test]
    fn test_scanline_reader_420_non_mcu_aligned() {
        use crate::decode::Decoder;
        use crate::encode::v2::ChromaSubsampling;

        // Non-MCU-aligned dimensions (not multiples of 16 for 4:2:0)
        let width = 37u32;
        let height = 29u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                pixels[idx] = (x * 7) as u8;
                pixels[idx + 1] = (y * 9) as u8;
                pixels[idx + 2] = ((x + y) * 3) as u8;
            }
        }

        // Encode as 4:2:0
        let jpeg = encode_rgb_subsampled(width, height, &pixels, 90.0, ChromaSubsampling::Quarter);

        // Decode normally for comparison
        let decoder = Decoder::new();
        let decoded = decoder
            .decode(&jpeg, enough::Unstoppable)
            .expect("decode failed");

        // Decode via scanline reader
        let mut reader = decoder
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed");
        let mut scanline_pixels = vec![0u8; (width * height * 3) as usize];
        let stride = (width * 3) as usize;

        let mut total_rows = 0;
        while !reader.is_finished() {
            let remaining = height as usize - total_rows;
            let buf_start = total_rows * stride;
            let output =
                imgref::ImgRefMut::new(&mut scanline_pixels[buf_start..], stride, remaining);
            let rows = reader.read_rows_rgb8(output).expect("read failed");
            total_rows += rows;
        }

        assert_eq!(total_rows, height as usize);
        assert_eq!(
            scanline_pixels.len(),
            decoded.pixels_u8().unwrap().len(),
            "output size mismatch"
        );

        // Compare with tolerance
        let mut max_diff = 0i32;
        let mut total_diff = 0u64;
        for (i, (&a, &b)) in scanline_pixels
            .iter()
            .zip(decoded.pixels_u8().unwrap().iter())
            .enumerate()
        {
            let diff = (a as i32 - b as i32).abs();
            max_diff = max_diff.max(diff);
            total_diff += diff as u64;
            if diff > 10 {
                panic!(
                    "Pixel at index {} differs by {} (scanline={}, regular={})",
                    i, diff, a, b
                );
            }
        }
        let avg_diff = total_diff as f64 / scanline_pixels.len() as f64;
        assert!(
            avg_diff < 3.0,
            "Average pixel difference {} too high (max diff: {})",
            avg_diff,
            max_diff
        );
    }

    /// Helper to encode grayscale pixels.
    fn encode_grayscale(width: u32, height: u32, pixels: &[u8], quality: f32) -> Vec<u8> {
        use crate::encode::v2::{EncoderConfig, PixelLayout};
        use enough::Unstoppable;
        let config = EncoderConfig::grayscale(quality);
        let mut enc = config
            .encode_from_bytes(width, height, PixelLayout::Gray8Srgb)
            .unwrap();
        enc.push_packed(pixels, Unstoppable).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn test_scanline_reader_grayscale_basic() {
        use crate::decode::Decoder;
        use crate::types::PixelFormat;

        // Create test grayscale image - 64x48 for multiple MCU rows
        let width = 64u32;
        let height = 48u32;
        let mut pixels = vec![0u8; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                // Diagonal gradient
                pixels[idx] = ((x + y) * 2) as u8;
            }
        }

        // Encode as grayscale
        let jpeg = encode_grayscale(width, height, &pixels, 95.0);

        // Decode normally for comparison - use Gray output format
        let decoder = Decoder::new().output_format(PixelFormat::Gray);
        let decoded = decoder
            .decode(&jpeg, enough::Unstoppable)
            .expect("decode failed");

        // Decode via scanline reader
        let mut reader = Decoder::new()
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed for grayscale");
        assert_eq!(reader.width(), width);
        assert_eq!(reader.height(), height);
        assert!(reader.is_grayscale());
        assert_eq!(reader.num_components(), 1);

        let mut scanline_pixels = vec![0u8; (width * height) as usize];

        // Read all rows using grayscale method
        let mut total_rows = 0;
        while !reader.is_finished() {
            let remaining = height as usize - total_rows;
            let stride = width as usize;
            let buf_start = total_rows * stride;
            let output =
                imgref::ImgRefMut::new(&mut scanline_pixels[buf_start..], stride, remaining);
            let rows = reader
                .read_rows_gray8(output)
                .expect("read_rows_gray8 failed");
            total_rows += rows;
        }

        assert_eq!(total_rows, height as usize);

        // Compare outputs - should match within JPEG compression tolerance
        assert_eq!(
            scanline_pixels.len(),
            decoded.pixels_u8().unwrap().len(),
            "output size mismatch"
        );

        let (max_diff, diff_count, _) =
            compare_u8_slices(&scanline_pixels, decoded.pixels_u8().unwrap());
        assert!(
            max_diff <= 2,
            "grayscale scanline reader max_diff {} > 2 (diff_count: {})",
            max_diff,
            diff_count
        );
    }

    #[test]
    fn test_scanline_reader_grayscale_non_mcu_aligned() {
        use crate::decode::Decoder;
        use crate::types::PixelFormat;

        // Non-MCU-aligned dimensions (not multiples of 8)
        let width = 37u32;
        let height = 29u32;
        let mut pixels = vec![0u8; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                pixels[idx] = (x * 7 + y * 3) as u8;
            }
        }

        let jpeg = encode_grayscale(width, height, &pixels, 90.0);

        // Use Gray output format for comparison
        let decoder = Decoder::new().output_format(PixelFormat::Gray);
        let decoded = decoder
            .decode(&jpeg, enough::Unstoppable)
            .expect("decode failed");

        let mut reader = Decoder::new()
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed");
        assert!(reader.is_grayscale());

        let mut scanline_pixels = vec![0u8; (width * height) as usize];
        let stride = width as usize;

        let mut total_rows = 0;
        while !reader.is_finished() {
            let remaining = height as usize - total_rows;
            let buf_start = total_rows * stride;
            let output =
                imgref::ImgRefMut::new(&mut scanline_pixels[buf_start..], stride, remaining);
            let rows = reader.read_rows_gray8(output).expect("read failed");
            total_rows += rows;
        }

        assert_eq!(total_rows, height as usize);
        let (max_diff, _, _) = compare_u8_slices(&scanline_pixels, decoded.pixels_u8().unwrap());
        assert!(
            max_diff <= 2,
            "grayscale non-MCU-aligned max_diff {} > 2",
            max_diff
        );
    }

    #[test]
    fn test_scanline_reader_grayscale_f32() {
        use crate::decode::Decoder;

        let width = 32u32;
        let height = 24u32;
        let mut pixels = vec![0u8; (width * height) as usize];
        for i in 0..pixels.len() {
            pixels[i] = ((i * 13) % 256) as u8;
        }

        let jpeg = encode_grayscale(width, height, &pixels, 90.0);

        let decoder = Decoder::new();
        let mut reader = decoder
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed");

        let mut gray_pixels = vec![0.0f32; (width * height) as usize];
        let stride = width as usize;

        let mut total_rows = 0;
        while !reader.is_finished() {
            let remaining = height as usize - total_rows;
            let buf_start = total_rows * stride;
            let output = imgref::ImgRefMut::new(&mut gray_pixels[buf_start..], stride, remaining);
            let rows = reader.read_rows_gray_f32(output).expect("read failed");
            total_rows += rows;
        }

        assert_eq!(total_rows, height as usize);

        // Verify values are in valid [0, 1] range
        for (i, &val) in gray_pixels.iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&val),
                "Value at {} should be in [0,1], got {}",
                i,
                val
            );
        }
    }

    #[test]
    fn test_scanline_reader_grayscale_linear_f32() {
        use crate::decode::Decoder;

        let width = 16u32;
        let height = 16u32;
        let mut pixels = vec![0u8; (width * height) as usize];
        for i in 0..pixels.len() {
            pixels[i] = (i % 256) as u8;
        }

        let jpeg = encode_grayscale(width, height, &pixels, 95.0);

        let decoder = Decoder::new();
        let mut reader = decoder
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed");

        let mut linear_pixels = vec![0.0f32; (width * height) as usize];
        let stride = width as usize;

        let mut total_rows = 0;
        while !reader.is_finished() {
            let remaining = height as usize - total_rows;
            let buf_start = total_rows * stride;
            let output = imgref::ImgRefMut::new(&mut linear_pixels[buf_start..], stride, remaining);
            let rows = reader
                .read_rows_gray_linear_f32(output)
                .expect("read failed");
            total_rows += rows;
        }

        // Verify values are in valid [0, 1] range
        for (i, &val) in linear_pixels.iter().enumerate() {
            assert!(
                (0.0..=1.0).contains(&val),
                "Linear value at {} should be in [0,1], got {}",
                i,
                val
            );
        }

        // Verify linear conversion: sRGB 128 ≈ linear 0.2159
        // Find pixels close to 128 and verify they're near 0.2159 in linear
        // (Since JPEG is lossy, we can't be exact, but the relationship should hold)
    }

    /// Encode to progressive JPEG using the encoder
    fn encode_progressive_rgb(width: u32, height: u32, pixels: &[u8], quality: f32) -> Vec<u8> {
        use crate::encode::v2::{ChromaSubsampling, EncoderConfig, PixelLayout};
        use enough::Unstoppable;
        // Use progressive mode
        let config = EncoderConfig::ycbcr(quality, ChromaSubsampling::None).progressive(true);
        let mut enc = config
            .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
            .unwrap();
        enc.push_packed(pixels, Unstoppable).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn test_scanline_reader_progressive() {
        // Test that progressive JPEG works via buffered mode
        let width = 16u32;
        let height = 16u32;
        let mut input_pixels = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                input_pixels[idx] = ((x * 16) % 256) as u8; // R
                input_pixels[idx + 1] = ((y * 16) % 256) as u8; // G
                input_pixels[idx + 2] = 128; // B
            }
        }

        // Encode as progressive JPEG
        let progressive_jpeg = encode_progressive_rgb(width, height, &input_pixels, 95.0);

        // Verify it's actually progressive by checking SOF marker
        assert!(
            progressive_jpeg.windows(2).any(|w| w == [0xFF, 0xC2]), // SOF2 = progressive
            "JPEG should be progressive (SOF2)"
        );

        // Decode via scanline reader
        let decoder = crate::decode::Decoder::new();
        let mut reader = decoder
            .scanline_reader(&progressive_jpeg)
            .expect("scanline_reader should support progressive via buffered mode");

        assert_eq!(reader.width(), width);
        assert_eq!(reader.height(), height);

        // Read all rows
        let mut scanline_pixels = vec![0u8; (width * height * 3) as usize];
        let mut rows_read = 0;
        while rows_read < height as usize {
            let remaining = height as usize - rows_read;
            let output = ImgRefMut::new(
                &mut scanline_pixels[rows_read * width as usize * 3..],
                width as usize * 3,
                remaining,
            );
            let count = reader
                .read_rows_rgb8(output)
                .expect("read_rows_rgb8 failed");
            if count == 0 {
                break;
            }
            rows_read += count;
        }

        assert_eq!(rows_read, height as usize, "Should read all rows");

        // Compare with full-frame decode
        let decoded = decoder
            .decode(&progressive_jpeg, enough::Unstoppable)
            .expect("decode failed");
        let (max_diff, diff_count, _) =
            compare_u8_slices(&scanline_pixels, decoded.pixels_u8().unwrap());

        // Should be identical (same decode path for progressive)
        assert_eq!(
            max_diff, 0,
            "Scanline reader should match full-frame decode for progressive JPEG (max diff={}, diff_count={})",
            max_diff, diff_count
        );
    }

    #[test]
    fn test_scanline_reader_progressive_grayscale() {
        // Test that progressive grayscale JPEG works via buffered mode
        let width = 16u32;
        let height = 16u32;
        let mut input_pixels = vec![0u8; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) as usize;
                input_pixels[idx] = ((x * 16 + y * 8) % 256) as u8;
            }
        }

        // Encode grayscale as progressive JPEG
        use crate::encode::v2::{EncoderConfig, PixelLayout};
        use enough::Unstoppable;
        let config = EncoderConfig::grayscale(95.0).progressive(true);
        let mut enc = config
            .encode_from_bytes(width, height, PixelLayout::Gray8Srgb)
            .unwrap();
        enc.push_packed(&input_pixels, Unstoppable).unwrap();
        let progressive_jpeg = enc.finish().unwrap();

        // Verify it's actually progressive
        assert!(
            progressive_jpeg.windows(2).any(|w| w == [0xFF, 0xC2]),
            "JPEG should be progressive (SOF2)"
        );

        // Decode via scanline reader
        let decoder = crate::decode::Decoder::new();
        let mut reader = decoder
            .scanline_reader(&progressive_jpeg)
            .expect("scanline_reader should support progressive grayscale");

        // Read grayscale rows
        let mut scanline_pixels = vec![0u8; (width * height) as usize];
        let mut rows_read = 0;
        while rows_read < height as usize {
            let remaining = height as usize - rows_read;
            let output = ImgRefMut::new(
                &mut scanline_pixels[rows_read * width as usize..],
                width as usize,
                remaining,
            );
            let count = reader
                .read_rows_gray8(output)
                .expect("read_rows_gray8 failed");
            if count == 0 {
                break;
            }
            rows_read += count;
        }

        assert_eq!(rows_read, height as usize, "Should read all rows");

        // The grayscale values should be reasonable (can't compare exactly since
        // the full-frame decoder uses PixelFormat::Rgb which converts grayscale to RGB)
        let mean: f64 =
            scanline_pixels.iter().map(|&x| x as f64).sum::<f64>() / scanline_pixels.len() as f64;
        assert!(
            mean > 50.0 && mean < 200.0,
            "Grayscale mean should be reasonable: {}",
            mean
        );
    }

    /// Test that scanline 4:2:0 bottom-boundary chroma is corrected.
    ///
    /// Encodes a high-contrast image as 4:2:0, decodes via both buffered and
    /// scanline paths, and verifies that the scanline output at MCU boundaries
    /// (rows 15, 31, etc.) closely matches the buffered decoder.
    #[test]
    fn test_scanline_420_bottom_boundary_fixup() {
        use crate::decode::Decoder;
        use crate::encode::v2::ChromaSubsampling;

        // Use a 64x64 image (4x4 MCUs at 16x16 each for 4:2:0)
        // with high-contrast content to make chroma boundary errors visible
        let width = 64u32;
        let height = 64u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                // High-contrast color pattern - alternating colored stripes
                if (y / 8) % 2 == 0 {
                    pixels[idx] = 255; // Red
                    pixels[idx + 1] = 0;
                    pixels[idx + 2] = 0;
                } else {
                    pixels[idx] = 0;
                    pixels[idx + 1] = 0;
                    pixels[idx + 2] = 255; // Blue
                }
            }
        }

        let jpeg = encode_rgb_subsampled(width, height, &pixels, 90.0, ChromaSubsampling::Quarter);

        // Decode via buffered path (reference - has correct boundary handling)
        let decoder = Decoder::new();
        let decoded = decoder
            .decode(&jpeg, enough::Unstoppable)
            .expect("decode failed");
        let reference = decoded.pixels_u8().unwrap();

        // Decode via scanline path
        let mut reader = decoder
            .scanline_reader(&jpeg)
            .expect("scanline_reader failed");
        let mut scanline_pixels = vec![0u8; (width * height * 3) as usize];
        let stride = (width * 3) as usize;

        let mut total_rows = 0;
        while !reader.is_finished() {
            let remaining = height as usize - total_rows;
            let buf_start = total_rows * stride;
            let output =
                imgref::ImgRefMut::new(&mut scanline_pixels[buf_start..], stride, remaining);
            let rows = reader.read_rows_rgb8(output).expect("read failed");
            total_rows += rows;
        }

        // Check max diff at MCU boundary rows (rows 15, 31, 47 for 4:2:0)
        let mcu_height = 16usize;
        let mut boundary_max_diff = 0i32;
        let mut interior_max_diff = 0i32;

        for y in 0..height as usize {
            for x in 0..width as usize {
                for c in 0..3 {
                    let idx = (y * width as usize + x) * 3 + c;
                    let diff = (scanline_pixels[idx] as i32 - reference[idx] as i32).abs();
                    let is_boundary = y % mcu_height == mcu_height - 1;
                    if is_boundary {
                        boundary_max_diff = boundary_max_diff.max(diff);
                    } else {
                        interior_max_diff = interior_max_diff.max(diff);
                    }
                }
            }
        }

        // After the fix, boundary rows should have similar error to interior rows.
        // Previously boundary_max_diff could be ~43, now should be <=4 (IDCT rounding).
        assert!(
            boundary_max_diff <= 4,
            "Bottom boundary max diff {} too high (interior max diff: {}). \
             Bottom boundary fixup may not be working.",
            boundary_max_diff,
            interior_max_diff
        );
    }

    // ========================================================================
    // Crop tests
    // ========================================================================

    /// Full scanline decode, then extract crop region from pixel buffer.
    /// Uses scanline reader (not decode()) so IDCT/upsampling matches the crop path.
    fn full_scanline_and_crop(jpeg: &[u8], cx: u32, cy: u32, cw: u32, ch: u32) -> Vec<u8> {
        use crate::decode::DecodeConfig;
        let mut reader = DecodeConfig::new().scanline_reader(jpeg).unwrap();
        let width = reader.width() as usize;
        let height = reader.height() as usize;
        let mut full = vec![0u8; width * height * 3];
        let mut rows_read = 0;
        while !reader.is_finished() {
            let remaining = height - rows_read;
            let output =
                imgref::ImgRefMut::new(&mut full[rows_read * width * 3..], width * 3, remaining);
            rows_read += reader.read_rows_rgb8(output).unwrap();
        }
        let bpp = 3;
        let mut cropped = vec![0u8; cw as usize * ch as usize * bpp];
        for y in 0..ch as usize {
            let src_off = ((cy as usize + y) * width + cx as usize) * bpp;
            let dst_off = y * cw as usize * bpp;
            let row_bytes = cw as usize * bpp;
            cropped[dst_off..dst_off + row_bytes]
                .copy_from_slice(&full[src_off..src_off + row_bytes]);
        }
        cropped
    }

    /// Full decode (buffered), then extract crop region from pixel buffer.
    fn full_decode_and_crop(jpeg: &[u8], cx: u32, cy: u32, cw: u32, ch: u32) -> Vec<u8> {
        use crate::decode::DecodeConfig;
        let result = DecodeConfig::new()
            .decode(jpeg, enough::Unstoppable)
            .unwrap();
        let width = result.width() as usize;
        let pixels = result.pixels_u8().unwrap();
        let bpp = 3; // RGB
        let mut cropped = vec![0u8; cw as usize * ch as usize * bpp];
        for y in 0..ch as usize {
            let src_off = ((cy as usize + y) * width + cx as usize) * bpp;
            let dst_off = y * cw as usize * bpp;
            let row_bytes = cw as usize * bpp;
            cropped[dst_off..dst_off + row_bytes]
                .copy_from_slice(&pixels[src_off..src_off + row_bytes]);
        }
        cropped
    }

    #[test]
    fn test_crop_pixel_scanline_444() {
        use crate::decode::DecodeConfig;
        use crate::decode::config::CropRegion;
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        let width = 64u32;
        let height = 64u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                pixels[idx] = (x * 4) as u8;
                pixels[idx + 1] = (y * 4) as u8;
                pixels[idx + 2] = 128;
            }
        }
        let jpeg = encode_rgb(width, height, &pixels, 95.0);
        let (cx, cy, cw, ch) = (10u32, 10u32, 20u32, 20u32);

        let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let reference = full_decode_and_crop(&jpeg, cx, cy, cw, ch);

            let mut reader = DecodeConfig::new()
                .crop(CropRegion::pixels(cx, cy, cw, ch))
                .scanline_reader(&jpeg)
                .unwrap();
            let out_w = cw as usize;
            let out_h = ch as usize;
            let mut out = vec![0u8; out_w * out_h * 3];
            let mut rows_read = 0;
            while !reader.is_finished() {
                let remaining = out_h - rows_read;
                let output =
                    imgref::ImgRefMut::new(&mut out[rows_read * out_w * 3..], out_w * 3, remaining);
                rows_read += reader.read_rows_rgb8(output).unwrap();
            }
            assert_eq!(rows_read, out_h);
            assert_eq!(out, reference, "crop 444 mismatch at {perm}");
        });
    }

    #[test]
    fn test_crop_pixel_scanline_420() {
        use crate::decode::DecodeConfig;
        use crate::decode::config::CropRegion;
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        let width = 64u32;
        let height = 64u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                pixels[idx] = (x * 4) as u8;
                pixels[idx + 1] = (y * 4) as u8;
                pixels[idx + 2] = 128;
            }
        }
        let jpeg = encode_rgb_subsampled(
            width,
            height,
            &pixels,
            95.0,
            crate::encode::v2::ChromaSubsampling::Quarter,
        );
        let (cx, cy, cw, ch) = (8u32, 16u32, 32u32, 24u32);

        let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let reference = full_scanline_and_crop(&jpeg, cx, cy, cw, ch);

            let mut reader = DecodeConfig::new()
                .crop(CropRegion::pixels(cx, cy, cw, ch))
                .scanline_reader(&jpeg)
                .unwrap();
            let out_w = cw as usize;
            let out_h = ch as usize;
            let mut out = vec![0u8; out_w * out_h * 3];
            let mut rows_read = 0;
            while !reader.is_finished() {
                let remaining = out_h - rows_read;
                let output =
                    imgref::ImgRefMut::new(&mut out[rows_read * out_w * 3..], out_w * 3, remaining);
                rows_read += reader.read_rows_rgb8(output).unwrap();
            }
            assert_eq!(rows_read, out_h);
            assert_eq!(out, reference, "crop 420 mismatch at {perm}");
        });
    }

    #[test]
    fn test_crop_percent() {
        use crate::decode::DecodeConfig;
        use crate::decode::config::CropRegion;
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        let width = 100u32;
        let height = 100u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                pixels[idx] = x as u8;
                pixels[idx + 1] = y as u8;
                pixels[idx + 2] = 64;
            }
        }
        let jpeg = encode_rgb(width, height, &pixels, 95.0);

        let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let result = DecodeConfig::new()
                .crop(CropRegion::percent(0.25, 0.25, 0.5, 0.5))
                .decode(&jpeg, enough::Unstoppable)
                .unwrap();
            assert_eq!(result.width(), 50);
            assert_eq!(result.height(), 50);
            let reference = full_decode_and_crop(&jpeg, 25, 25, 50, 50);
            assert_eq!(
                result.pixels_u8().unwrap(),
                &reference[..],
                "crop percent mismatch at {perm}"
            );
        });
    }

    #[test]
    fn test_crop_full_image_is_noop() {
        use crate::decode::DecodeConfig;
        use crate::decode::config::CropRegion;
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        let width = 48u32;
        let height = 48u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for i in 0..pixels.len() {
            pixels[i] = (i * 7) as u8;
        }
        let jpeg = encode_rgb(width, height, &pixels, 90.0);

        let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let full = DecodeConfig::new()
                .decode(&jpeg, enough::Unstoppable)
                .unwrap();
            let cropped = DecodeConfig::new()
                .crop(CropRegion::pixels(0, 0, width, height))
                .decode(&jpeg, enough::Unstoppable)
                .unwrap();
            assert_eq!(full.width(), cropped.width());
            assert_eq!(full.height(), cropped.height());
            assert_eq!(
                full.pixels_u8().unwrap(),
                cropped.pixels_u8().unwrap(),
                "full-image crop noop mismatch at {perm}"
            );
        });
    }

    #[test]
    fn test_crop_streaming_dimensions() {
        // Verify width(), height(), current_row(), is_finished() reflect crop
        let width = 64u32;
        let height = 64u32;
        let pixels = vec![128u8; (width * height * 3) as usize];
        let jpeg = encode_rgb(width, height, &pixels, 90.0);

        use crate::decode::DecodeConfig;
        use crate::decode::config::CropRegion;

        let mut reader = DecodeConfig::new()
            .crop(CropRegion::pixels(10, 20, 30, 15))
            .scanline_reader(&jpeg)
            .unwrap();

        assert_eq!(reader.width(), 30);
        assert_eq!(reader.height(), 15);
        assert_eq!(reader.current_row(), 0);
        assert!(!reader.is_finished());

        // Read all rows
        let out_w = 30usize;
        let mut out = vec![0u8; out_w * 15 * 3];
        let output = imgref::ImgRefMut::new(&mut out, out_w * 3, 15);
        let n = reader.read_rows_rgb8(output).unwrap();
        assert_eq!(n, 15);
        assert!(reader.is_finished());
        assert_eq!(reader.current_row(), 15);
    }

    #[test]
    fn test_crop_buffered_progressive() {
        use crate::decode::DecodeConfig;
        use crate::decode::config::CropRegion;
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        let width = 64u32;
        let height = 64u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                pixels[idx] = (x * 4) as u8;
                pixels[idx + 1] = (y * 4) as u8;
                pixels[idx + 2] = 100;
            }
        }
        use crate::encode::v2::{ChromaSubsampling, EncoderConfig, PixelLayout};
        let config = EncoderConfig::ycbcr(90.0, ChromaSubsampling::None).progressive(true);
        let mut enc = config
            .encode_from_bytes(width, height, PixelLayout::Rgb8Srgb)
            .unwrap();
        enc.push_packed(&pixels, enough::Unstoppable).unwrap();
        let jpeg = enc.finish().unwrap();
        let (cx, cy, cw, ch) = (8u32, 8u32, 32u32, 32u32);

        let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let reference = full_decode_and_crop(&jpeg, cx, cy, cw, ch);

            // decode() path
            let result = DecodeConfig::new()
                .crop(CropRegion::pixels(cx, cy, cw, ch))
                .decode(&jpeg, enough::Unstoppable)
                .unwrap();
            assert_eq!(result.width(), cw);
            assert_eq!(result.height(), ch);
            assert_eq!(
                result.pixels_u8().unwrap(),
                &reference[..],
                "progressive crop decode() mismatch at {perm}"
            );

            // scanline_reader path
            let mut reader = DecodeConfig::new()
                .crop(CropRegion::pixels(cx, cy, cw, ch))
                .scanline_reader(&jpeg)
                .unwrap();
            let out_w = cw as usize;
            let out_h = ch as usize;
            let mut out = vec![0u8; out_w * out_h * 3];
            let mut rows_read = 0;
            while !reader.is_finished() {
                let remaining = out_h - rows_read;
                let output =
                    imgref::ImgRefMut::new(&mut out[rows_read * out_w * 3..], out_w * 3, remaining);
                rows_read += reader.read_rows_rgb8(output).unwrap();
            }
            assert_eq!(
                out, reference,
                "progressive crop scanline mismatch at {perm}"
            );
        });
    }

    #[test]
    fn test_crop_grayscale() {
        use crate::decode::DecodeConfig;
        use crate::decode::config::CropRegion;
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        let width = 48u32;
        let height = 48u32;
        let mut pixels = vec![0u8; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                pixels[(y * width + x) as usize] = ((x + y) * 3) as u8;
            }
        }
        let jpeg = encode_grayscale(width, height, &pixels, 95.0);
        let (cx, cy, cw, ch) = (4u32, 4u32, 24u32, 24u32);

        let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let full = DecodeConfig::new()
                .decode(&jpeg, enough::Unstoppable)
                .unwrap();
            let full_pix = full.pixels_u8().unwrap();
            let full_w = full.width() as usize;
            let bpp = full.format().bytes_per_pixel();
            let mut reference = vec![0u8; cw as usize * ch as usize * bpp];
            for y in 0..ch as usize {
                let src_off = ((cy as usize + y) * full_w + cx as usize) * bpp;
                let dst_off = y * cw as usize * bpp;
                let row_bytes = cw as usize * bpp;
                reference[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&full_pix[src_off..src_off + row_bytes]);
            }
            let cropped = DecodeConfig::new()
                .crop(CropRegion::pixels(cx, cy, cw, ch))
                .decode(&jpeg, enough::Unstoppable)
                .unwrap();
            assert_eq!(cropped.width(), cw);
            assert_eq!(cropped.height(), ch);
            assert_eq!(
                cropped.pixels_u8().unwrap(),
                &reference[..],
                "grayscale crop mismatch at {perm}"
            );
        });
    }

    #[test]
    fn test_crop_gray8_scanline() {
        use crate::decode::DecodeConfig;
        use crate::decode::config::CropRegion;
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        let width = 48u32;
        let height = 48u32;
        let mut pixels = vec![0u8; (width * height) as usize];
        for y in 0..height {
            for x in 0..width {
                pixels[(y * width + x) as usize] = ((x + y) * 3) as u8;
            }
        }
        let jpeg = encode_grayscale(width, height, &pixels, 95.0);
        let (cx, cy, cw, ch) = (4u32, 4u32, 24u32, 24u32);

        let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            // Full scanline decode + manual crop
            let mut full_reader = DecodeConfig::new().scanline_reader(&jpeg).unwrap();
            let fw = full_reader.width() as usize;
            let fh = full_reader.height() as usize;
            let mut full_gray = vec![0u8; fw * fh];
            let mut rows_read = 0;
            while !full_reader.is_finished() {
                let remaining = fh - rows_read;
                let output =
                    imgref::ImgRefMut::new(&mut full_gray[rows_read * fw..], fw, remaining);
                rows_read += full_reader.read_rows_gray8(output).unwrap();
            }
            let mut ref_gray = vec![0u8; cw as usize * ch as usize];
            for y in 0..ch as usize {
                let src_off = (cy as usize + y) * fw + cx as usize;
                let dst_off = y * cw as usize;
                ref_gray[dst_off..dst_off + cw as usize]
                    .copy_from_slice(&full_gray[src_off..src_off + cw as usize]);
            }

            // Crop scanline decode
            let mut reader = DecodeConfig::new()
                .crop(CropRegion::pixels(cx, cy, cw, ch))
                .scanline_reader(&jpeg)
                .unwrap();
            let out_w = cw as usize;
            let out_h = ch as usize;
            let mut out = vec![0u8; out_w * out_h];
            let mut rows_read = 0;
            while !reader.is_finished() {
                let remaining = out_h - rows_read;
                let output =
                    imgref::ImgRefMut::new(&mut out[rows_read * out_w..], out_w, remaining);
                rows_read += reader.read_rows_gray8(output).unwrap();
            }
            assert_eq!(out, ref_gray, "gray8 crop scanline mismatch at {perm}");
        });
    }

    #[test]
    fn test_crop_validation_errors() {
        let jpeg = encode_rgb(64, 64, &vec![128u8; 64 * 64 * 3], 90.0);

        use crate::decode::DecodeConfig;
        use crate::decode::config::CropRegion;

        // Crop exceeds image bounds
        let err = DecodeConfig::new()
            .crop(CropRegion::pixels(50, 50, 20, 20))
            .decode(&jpeg, enough::Unstoppable);
        assert!(err.is_err(), "Crop exceeding bounds should fail");

        // Zero width crop
        let err = DecodeConfig::new()
            .crop(CropRegion::pixels(0, 0, 0, 10))
            .decode(&jpeg, enough::Unstoppable);
        assert!(err.is_err(), "Zero width crop should fail");

        // Zero height crop
        let err = DecodeConfig::new()
            .crop(CropRegion::pixels(0, 0, 10, 0))
            .decode(&jpeg, enough::Unstoppable);
        assert!(err.is_err(), "Zero height crop should fail");

        // Percent out of range
        let err = DecodeConfig::new()
            .crop(CropRegion::percent(0.0, 0.0, 1.5, 1.0))
            .decode(&jpeg, enough::Unstoppable);
        assert!(err.is_err(), "Percent > 1.0 should fail");
    }

    #[test]
    fn test_crop_non_mcu_boundary() {
        use crate::decode::DecodeConfig;
        use crate::decode::config::CropRegion;
        use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

        // Test crop at non-MCU-aligned boundaries with 4:2:0
        // MCU size for 4:2:0 is 16x16
        let width = 96u32;
        let height = 96u32;
        let mut pixels = vec![0u8; (width * height * 3) as usize];
        for y in 0..height {
            for x in 0..width {
                let idx = ((y * width + x) * 3) as usize;
                pixels[idx] = x as u8;
                pixels[idx + 1] = y as u8;
                pixels[idx + 2] = ((x + y) / 2) as u8;
            }
        }
        let jpeg = encode_rgb_subsampled(
            width,
            height,
            &pixels,
            95.0,
            crate::encode::v2::ChromaSubsampling::Quarter,
        );

        // Non-MCU-aligned crop: (5, 7, 37, 29)
        let (cx, cy, cw, ch) = (5u32, 7u32, 37u32, 29u32);

        let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
            let reference = full_scanline_and_crop(&jpeg, cx, cy, cw, ch);

            let mut reader = DecodeConfig::new()
                .crop(CropRegion::pixels(cx, cy, cw, ch))
                .scanline_reader(&jpeg)
                .unwrap();

            assert_eq!(reader.width(), cw);
            assert_eq!(reader.height(), ch);

            let out_w = cw as usize;
            let out_h = ch as usize;
            let mut out = vec![0u8; out_w * out_h * 3];
            let mut rows_read = 0;
            while !reader.is_finished() {
                let remaining = out_h - rows_read;
                let output =
                    imgref::ImgRefMut::new(&mut out[rows_read * out_w * 3..], out_w * 3, remaining);
                rows_read += reader.read_rows_rgb8(output).unwrap();
            }
            assert_eq!(
                out, reference,
                "Non-MCU-aligned crop differs from reference at {perm}"
            );
        });
    }
}

#[cfg(test)]
mod native_reader_guards {
    use super::*;
    #[test]
    fn component_id_probe_refuses_short_frame_payload() {
        assert_eq!(
            frame_component_ids(&[255, 216, 255, 193, 0, 2, 255, 217]),
            [0; MAX_COMPONENTS]
        );
    }
    #[test]
    #[cfg(panic = "unwind")]
    fn cmyk_row_invariant_is_checked() {
        let result = super::super::DecodeResult::new_u16(
            1,
            1,
            crate::types::PixelFormat::Cmyk,
            12,
            vec![0; 4],
            None,
            Vec::new(),
        );
        let mut reader = ScanlineReader::from_native_result(Cow::Borrowed(&[]), result).unwrap();
        // A broken internal channel invariant must fail rather than indexing
        // a three-channel pixel as CMYK. Public construction always sets four.
        reader.num_components = 3;
        let mut pixel = [Cmyk16::default()];
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                reader.read_rows_cmyk16(imgref::ImgRefMut::new(&mut pixel, 1, 1))
            }))
            .is_err()
        );
    }
}

#[cfg(all(test, feature = "zencodec"))]
mod native_reader_contract_tests {
    use super::ScanlineReader;
    use crate::decode::{DecodeConfig, OutputTarget};
    use crate::encoder::{ChromaSubsampling, EncoderConfig, HuffmanStrategy, PixelLayout};
    use crate::error::ErrorKind;
    use imgref::ImgRefMut;
    use zenpixels::{PlanarBuf, PlaneFormat, PlaneRole, SampleType};

    fn independent(data: &[u8], width: u32, height: u32, native: bool) -> Vec<u8> {
        let mut decoder = jpeg_decoder::Decoder::new(data);
        if native {
            decoder.set_color_transform(jpeg_decoder::ColorTransform::None);
        }
        let pixels = decoder.decode().unwrap();
        let info = decoder.info().unwrap();
        assert_eq!(
            (u32::from(info.width), u32::from(info.height)),
            (width, height)
        );
        pixels
    }

    fn admission_refusal(reader: &mut ScanlineReader<'_>, message: &'static str) {
        assert_eq!(reader.current_row(), 0);
        let error = reader.enable_native_planar().unwrap_err();
        assert!(
            matches!(error.kind(), ErrorKind::UnsupportedFeature { feature } if *feature == message),
            "{error}"
        );
        assert_eq!(reader.current_row(), 0);
        assert!(!reader.native_output);
    }

    #[test]
    fn native_admission_preserves_buffered_and_coefficient_readers() {
        const REFUSAL: &str = "native strip requires sequential 8-bit YCbCr/Gray without transform";
        let decoder = DecodeConfig::new().num_threads(1);
        let gray = EncoderConfig::grayscale(90.0)
            .progressive(true)
            .encode_bytes(&[128; 256], 16, 16, PixelLayout::Gray8Srgb)
            .unwrap();
        let gray_pixels = independent(&gray, 16, 16, false);
        let mut buffered = decoder.scanline_reader(&gray).unwrap();
        assert!(buffered.buffered_rgb.is_some());
        admission_refusal(&mut buffered, REFUSAL);
        let mut row = [0xa5; 16];
        assert_eq!(
            buffered
                .read_rows_gray8(ImgRefMut::new(&mut row, 16, 1))
                .unwrap(),
            1
        );
        assert_eq!(row, gray_pixels[..16]);

        let mut buffered_native = decoder
            .clone()
            .output_target(OutputTarget::Native16)
            .transform(crate::lossless::LosslessTransform::FlipHorizontal)
            .scanline_reader(&gray)
            .unwrap();
        assert_eq!(buffered_native.sample_precision(), 8);
        assert!(buffered_native.buffered_native.is_some());
        admission_refusal(&mut buffered_native, REFUSAL);
        let mut native_row = [0xffff; 16];
        assert_eq!(
            buffered_native
                .read_rows_gray16(ImgRefMut::new(&mut native_row, 16, 1))
                .unwrap(),
            1
        );
        assert_eq!(
            native_row,
            core::array::from_fn(|i| u16::from(gray_pixels[15 - i]))
        );

        let progressive = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
            .progressive(true)
            .encode_bytes(&[128; 16 * 16 * 3], 16, 16, PixelLayout::Rgb8Srgb)
            .unwrap();
        let rgb_pixels = independent(&progressive, 16, 16, false);
        let mut coefficients = decoder.scanline_reader(&progressive).unwrap();
        assert!(coefficients.stored_coeffs.is_some());
        admission_refusal(&mut coefficients, REFUSAL);
        let mut rgb_row = [0xa5; 16 * 3];
        assert_eq!(
            coefficients
                .read_rows_rgb8(ImgRefMut::new(&mut rgb_row, 16 * 3, 1))
                .unwrap(),
            1
        );
        assert_eq!(rgb_row, rgb_pixels[..16 * 3]);

        let jpeg = include_bytes!(
            "../../tests/crash_repro/lossless_progressive_chroma_above_luma_2x3.jpg"
        );
        let config = decoder.output_target(OutputTarget::Native16);
        let mut components = config.scanline_reader(jpeg).unwrap();
        assert!(components.component_rows.is_some());
        let width = components.width() as usize;
        let mut expected = vec![[0; 3]; width];
        assert_eq!(
            config
                .scanline_reader(jpeg)
                .unwrap()
                .read_rows_components16(ImgRefMut::new(&mut expected, width, 1))
                .unwrap(),
            1
        );
        admission_refusal(&mut components, REFUSAL);
        let mut actual = vec![[u16::MAX; 3]; width];
        assert_eq!(
            components
                .read_rows_components16(ImgRefMut::new(&mut actual, width, 1))
                .unwrap(),
            1
        );
        assert_eq!(actual, expected);
    }

    /// Declared color output keeps RGB, and a mixed or gray reader keeps
    /// its native planes even while serving RGB rows.
    #[cfg(feature = "parallel")]
    #[test]
    fn wave_route_and_plane_mode() {
        use crate::decode::{ChromaUpsampling, DeblockMode};
        let (width, height) = (512, 512);
        let pixels: Vec<u8> = (0..width * height * 3)
            .map(|i| (i * 37 % 251) as u8)
            .collect();
        for sub in [
            ChromaSubsampling::Quarter,
            ChromaSubsampling::HalfHorizontal,
        ] {
            let jpeg = EncoderConfig::ycbcr(90.0, sub)
                .progressive(false)
                .restart_mcu_rows_exact(1)
                .encode_bytes(&pixels, width as u32, height as u32, PixelLayout::Rgb8Srgb)
                .unwrap();
            for (target, deblock) in [
                (OutputTarget::Srgb8, DeblockMode::Off),
                (OutputTarget::SrgbF32, DeblockMode::Off),
                (OutputTarget::Srgb8, DeblockMode::Boundary4Tap),
            ] {
                for ups in [
                    ChromaUpsampling::NearestNeighbor,
                    ChromaUpsampling::Triangle,
                ] {
                    let config = DecodeConfig::new()
                        .num_threads(2)
                        .chroma_upsampling(ups)
                        .output_target(target)
                        .deblock(deblock);
                    let label = format!("{sub:?} {target:?} {deblock:?} {ups:?}");
                    let wave = ups == ChromaUpsampling::NearestNeighbor
                        && target == OutputTarget::Srgb8
                        && deblock == DeblockMode::Off;
                    let mut reader = config.scanline_reader(&jpeg).unwrap();
                    assert_eq!(reader.is_wave_only(), wave, "{label}");
                    let mut rgb = vec![0; width * 3];
                    reader
                        .read_rows_rgb8(ImgRefMut::new(&mut rgb, width * 3, 1))
                        .unwrap();
                    assert_eq!(
                        matches!(reader.wave_rows, super::WaveRows::Planar),
                        wave,
                        "{label}"
                    );
                    let storage = reader.wave_y.as_ptr();
                    // A filtering reader delivers gray or colour rows, not both.
                    if reader.deblock_strength.is_some() {
                        reader = config.scanline_reader(&jpeg).unwrap();
                    }
                    let mut gray = vec![0; width];
                    reader
                        .read_rows_gray8(ImgRefMut::new(&mut gray, width, 1))
                        .unwrap();
                    assert_eq!(
                        matches!(reader.wave_rows, super::WaveRows::Planar),
                        wave,
                        "{label}"
                    );
                    assert_eq!(reader.is_wave_only(), wave, "{label}");
                    assert_eq!(reader.wave_y.as_ptr(), storage);
                    let planes = config
                        .for_rows(zenpixels::SampleLayout::GRAY8)
                        .scanline_reader(&jpeg)
                        .unwrap();
                    assert_eq!(planes.is_wave_only(), wave, "{label}");
                    assert_eq!(
                        matches!(planes.wave_rows, super::WaveRows::Planar),
                        wave,
                        "{label}"
                    );
                    let mut packed = config
                        .for_rows(zenpixels::SampleLayout::RGB8)
                        .scanline_reader(&jpeg)
                        .unwrap();
                    assert_eq!(
                        matches!(packed.wave_rows, super::WaveRows::Rgb(_)),
                        wave,
                        "{label}"
                    );
                    let mut packed_row = vec![0; width * 3];
                    packed
                        .read_rows_rgb8(ImgRefMut::new(&mut packed_row, width * 3, 1))
                        .unwrap();
                    assert_eq!(packed_row, rgb);
                    let mut native = config.scanline_reader(&jpeg).unwrap();
                    let (cw, lr) = (native.chroma_width() as usize, native.luma_rows_per_mcu());
                    let cr_rows = native.chroma_rows_per_mcu();
                    let mut y = vec![0i16; (width + 16) * lr];
                    let mut cb = vec![0i16; (cw + 16) * cr_rows];
                    let mut cr = cb.clone();
                    native
                        .read_rows_ycbcr_native_i16(
                            &mut y,
                            width + 16,
                            &mut cb,
                            &mut cr,
                            cw + 16,
                            1,
                        )
                        .unwrap();
                    assert!(
                        !matches!(native.wave_rows, super::WaveRows::Rgb(_)),
                        "{label}: RGB wave kept beside planes"
                    );
                }
            }
        }
    }

    /// Wave readers refuse rows their wave state does not hold instead of
    /// indexing past it. Admission keeps truncated scans off the route
    /// (`colorspace_paths` checks them against `num_threads(1)`), so this
    /// drops the last segment by hand.
    #[cfg(feature = "parallel")]
    #[test]
    fn wave_readers_refuse_rows_past_their_segments() {
        let (width, height) = (512, 512);
        let jpeg = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
            .progressive(false)
            .restart_mcu_rows_exact(1)
            .encode_bytes(
                &vec![128; width * height * 3],
                width as u32,
                height as u32,
                PixelLayout::Rgb8Srgb,
            )
            .unwrap();
        for read in ["gray", "rgb", "native"] {
            let mut reader = DecodeConfig::new()
                .num_threads(2)
                .chroma_upsampling(crate::decode::ChromaUpsampling::NearestNeighbor)
                .scanline_reader(&jpeg)
                .unwrap();
            assert!(reader.is_wave_only());
            reader.wave_state.as_mut().unwrap().num_segments -= 1;
            let err = match read {
                "gray" => {
                    let mut buf = vec![0; width * height];
                    reader
                        .read_rows_gray8(ImgRefMut::new(&mut buf, width, height))
                        .map(drop)
                }
                "rgb" => {
                    let mut buf = vec![0; width * 3 * height];
                    reader
                        .read_rows_rgb8(ImgRefMut::new(&mut buf, width * 3, height))
                        .map(drop)
                }
                _ => {
                    let (mut y, cw) = (vec![0i16; width * height], width / 2);
                    let (mut cb, mut cr) =
                        (vec![0i16; cw * height / 2], vec![0i16; cw * height / 2]);
                    reader
                        .read_rows_ycbcr_native_i16(
                            &mut y,
                            width,
                            &mut cb,
                            &mut cr,
                            cw,
                            height / 16,
                        )
                        .map(drop)
                }
            }
            .unwrap_err();
            assert!(
                err.to_string()
                    .contains("wave decode ended before the last row"),
                "{read}: {err}"
            );
        }
    }

    /// A 4:2:0 frame of `mcu_rows` MCU rows, 1024 MCUs in all, with a restart
    /// marker per MCU row: wave-eligible apart from its segment count.
    #[cfg(feature = "parallel")]
    fn wave_frame(mcu_rows: usize) -> (Vec<u8>, usize, usize) {
        let (width, height) = (16 * 1024 / mcu_rows, 16 * mcu_rows);
        let pixels: Vec<u8> = (0..width * height * 3)
            .map(|i| (i * 7 % 251) as u8)
            .collect();
        let jpeg = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
            .progressive(false)
            .restart_mcu_rows_exact(1)
            .encode_bytes(&pixels, width as u32, height as u32, PixelLayout::Rgb8Srgb)
            .unwrap();
        (jpeg, width, height)
    }

    #[cfg(feature = "parallel")]
    fn wave_reader(jpeg: &[u8], threads: usize) -> ScanlineReader<'_> {
        DecodeConfig::new()
            .num_threads(threads)
            .chroma_upsampling(crate::decode::ChromaUpsampling::NearestNeighbor)
            .scanline_reader(jpeg)
            .unwrap()
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn wave_intervals_are_at_most_eight_mcu_rows() {
        let (width, height) = (256, 1152);
        let pixels: Vec<_> = (0..width * height * 3).map(|i| (i % 239) as u8).collect();
        for interval in [8, 9] {
            let jpeg = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
                .progressive(false)
                .restart_mcu_rows_exact(interval)
                .encode_bytes(&pixels, width as u32, height as u32, PixelLayout::Rgb8Srgb)
                .unwrap();
            let mut reader = wave_reader(&jpeg, 2);
            assert_eq!(reader.is_wave_only(), interval == 8);
            let mut got = vec![0; width * height * 3];
            let mut want = got.clone();
            assert_eq!(
                reader
                    .read_rows_rgb8(ImgRefMut::new(&mut got, width * 3, height))
                    .unwrap(),
                height
            );
            assert_eq!(
                wave_reader(&jpeg, 1)
                    .read_rows_rgb8(ImgRefMut::new(&mut want, width * 3, height))
                    .unwrap(),
                height
            );
            assert!(got == want);
        }
    }

    /// Fewer than four restart segments are not worth a wave: such a frame
    /// keeps the strip reader, with the same rows.
    #[cfg(feature = "parallel")]
    #[test]
    fn wave_admission_needs_four_segments() {
        for (mcu_rows, wave) in [(2, false), (4, true)] {
            let (jpeg, width, height) = wave_frame(mcu_rows);
            let mut reader = wave_reader(&jpeg, 2);
            assert_eq!(reader.wave_state.is_some(), wave, "{mcu_rows} MCU rows");
            let mut got = vec![0; width * 3 * height];
            let mut want = got.clone();
            reader
                .read_rows_rgb8(ImgRefMut::new(&mut got, width * 3, height))
                .unwrap();
            wave_reader(&jpeg, 1)
                .read_rows_rgb8(ImgRefMut::new(&mut want, width * 3, height))
                .unwrap();
            assert!(got == want, "{mcu_rows} MCU rows");
        }
    }

    /// A plane read whose buffer outlasts the image returns the rows left,
    /// then nothing, as the sequential reader does.
    #[cfg(feature = "parallel")]
    #[test]
    fn wave_plane_reads_stop_at_the_last_row() {
        let (jpeg, width, height) = wave_frame(8);
        let read = |threads| {
            let mut reader = wave_reader(&jpeg, threads);
            assert_eq!(reader.is_wave_only(), threads != 1);
            let mut rows = Vec::new();
            for batch in [height - 5, 64, 64] {
                let mut buf = vec![0; width * batch];
                let n = reader
                    .read_rows_gray8(ImgRefMut::new(&mut buf, width, batch))
                    .unwrap();
                rows.push(n);
                rows.extend(buf[..n * width].iter().map(|&v| usize::from(v)));
            }
            rows
        };
        let wave = read(2);
        assert_eq!(wave[0], height - 5);
        assert!(wave == read(1));
    }

    /// Native i16 planes follow any row read from the MCU row holding the
    /// next row, decoding that row's wave when another is held, and row reads
    /// resume after the last MCU row served. Two threads make four-segment
    /// waves, so every prefix past row 63 changes wave. The rows read add up
    /// to the frame: before, a native read from row 63 left the strip reader
    /// returning rows 96..1008 for a cursor at 111.
    #[cfg(feature = "parallel")]
    #[test]
    fn wave_native_reads_follow_row_reads() {
        let (jpeg, width, height) = wave_frame(64);
        let two = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let (cw, mcus) = (width / 2, 3);
        let read = |mut reader: ScanlineReader<'_>, gray: bool, prefix: usize| {
            let bpp = if gray { 1 } else { 3 };
            let mut out = Vec::new();
            let rows = |reader: &mut ScanlineReader<'_>, n: usize, out: &mut Vec<i32>| {
                let mut buf = vec![0u8; width * bpp * n];
                let img = ImgRefMut::new(&mut buf, width * bpp, n);
                let got = if gray {
                    reader.read_rows_gray8(img)
                } else {
                    reader.read_rows_rgb8(img)
                }
                .unwrap();
                out.push(got as i32);
                out.extend(buf[..got * width * bpp].iter().map(|&v| i32::from(v)));
            };
            rows(&mut reader, prefix, &mut out);
            let mut y = vec![0i16; width * 16 * mcus];
            let (mut cb, mut cr) = (vec![0i16; cw * 8 * mcus], vec![0i16; cw * 8 * mcus]);
            let (ly, lc) = reader
                .read_rows_ycbcr_native_i16(&mut y, width, &mut cb, &mut cr, cw, mcus)
                .unwrap();
            out.extend([ly as i32, lc as i32]);
            let planes = y[..ly * width]
                .iter()
                .chain(&cb[..lc * cw])
                .chain(&cr[..lc * cw]);
            out.extend(planes.map(|&v| i32::from(v)));
            rows(&mut reader, height, &mut out);
            out
        };
        // Progress reports the rows the cursor moves, so it totals the frame.
        #[derive(Default)]
        struct Meter(core::sync::atomic::AtomicU64);
        impl how_far::Report for Meter {
            fn advance(&self, n: u64) {
                self.0.fetch_add(n, core::sync::atomic::Ordering::Relaxed);
            }
        }
        for gray in [false, true] {
            for prefix in [0, 63, 64, 65, 769] {
                let meters = [Meter::default(), Meter::default()];
                let mut wave = two.install(|| wave_reader(&jpeg, 0));
                assert_eq!(wave.wave_state.as_ref().unwrap().wave_size, 4);
                wave.progress = Some(&meters[0]);
                let mut strip = wave_reader(&jpeg, 1);
                strip.progress = Some(&meters[1]);
                let want = read(strip, gray, prefix);
                let served = prefix / 16 * 16 + 48;
                let bpp = if gray { 1 } else { 3 };
                let rest = 1 + prefix * width * bpp + 2 + 48 * width + 2 * 24 * cw;
                assert_eq!(want[0] as usize, prefix);
                assert_eq!(want[rest] as usize, height - served, "{prefix} rows first");
                assert!(
                    read(wave, gray, prefix) == want,
                    "gray {gray}, {prefix} rows first"
                );
                for meter in &meters {
                    assert_eq!(
                        meter.0.load(core::sync::atomic::Ordering::Relaxed),
                        height as u64
                    );
                }
            }
        }
    }

    /// Plane reads that return no rows, empty or past the end, allocate no
    /// wave planes.
    #[cfg(feature = "parallel")]
    #[test]
    fn wave_empty_plane_reads_allocate_nothing() {
        let (jpeg, width, height) = wave_frame(8);
        let (mut y, mut cb, mut cr) = (
            vec![0i16; width * 16],
            vec![0; width * 4],
            vec![0; width * 4],
        );
        let mut fresh = wave_reader(&jpeg, 2);
        let mut none: Vec<u8> = Vec::new();
        let empty = fresh.read_rows_gray8(ImgRefMut::new(&mut none, width, 0));
        assert_eq!(empty.unwrap(), 0);
        let native =
            fresh.read_rows_ycbcr_native_i16(&mut y, width, &mut cb, &mut cr, width / 2, 0);
        assert_eq!(native.unwrap(), (0, 0));
        assert_eq!((fresh.wave_y.len(), fresh.wave_cb.len()), (0, 0));

        let mut done = wave_reader(&jpeg, 2);
        let mut all = vec![0; width * 3 * height];
        let n = done.read_rows_rgb8(ImgRefMut::new(&mut all, width * 3, height));
        assert_eq!(n.unwrap(), height);
        let mut row = vec![0; width];
        assert_eq!(
            done.read_rows_gray8(ImgRefMut::new(&mut row, width, 1))
                .unwrap(),
            0
        );
        let native = done.read_rows_ycbcr_native_i16(&mut y, width, &mut cb, &mut cr, width / 2, 1);
        assert_eq!(native.unwrap(), (0, 0));
        assert_eq!((done.wave_y.len(), done.wave_cb.len()), (0, 0));
    }

    /// A wave that would exceed `max_memory` keeps the strip reader, which
    /// returns the same rows; a budget that holds the wave admits it. A
    /// segment is sized by the larger of its RGB rows and its i16 planes:
    /// 3 bytes a pixel both ways at 4:2:0, but 4 for 4:2:2 planes, so a 4:2:2
    /// budget that holds only the RGB wave refuses.
    #[cfg(feature = "parallel")]
    #[test]
    fn wave_admission_respects_max_memory() {
        let two = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        // 1024 MCUs 256 px wide, one restart segment per MCU row; two threads
        // make four-segment waves.
        for (sub, mcu_rows, plane_px) in [
            (ChromaSubsampling::Quarter, 16, 3),
            (ChromaSubsampling::HalfHorizontal, 8, 4),
        ] {
            let (width, height) = (256, 64 * mcu_rows);
            let pixels: Vec<u8> = (0..width * height * 3)
                .map(|i| (i * 7 % 251) as u8)
                .collect();
            let jpeg = EncoderConfig::ycbcr(90.0, sub)
                .progressive(false)
                .restart_mcu_rows_exact(1)
                .encode_bytes(&pixels, width as u32, height as u32, PixelLayout::Rgb8Srgb)
                .unwrap();
            let strip = mcu_rows * width * plane_px;
            let pixels_only = 4 * strip as u64;
            let held =
                pixels_only + crate::decode::fused_parallel::wave_overhead(width, strip, 4, 64);
            assert!(
                held > 2 * pixels_only,
                "worker strips and offset tables must be charged"
            );
            let rows = |budget: u64, threads: usize| {
                let mut reader = two.install(|| {
                    DecodeConfig::new()
                        .num_threads(threads)
                        .max_memory(budget)
                        .chroma_upsampling(crate::decode::ChromaUpsampling::NearestNeighbor)
                        .scanline_reader(&jpeg)
                        .unwrap()
                });
                let wave = reader.wave_state.is_some();
                let mut out = vec![0; width * 3 * height];
                reader
                    .read_rows_rgb8(ImgRefMut::new(&mut out, width * 3, height))
                    .unwrap();
                (wave, out)
            };
            let (_, want) = rows(0, 1);
            let rgb_held = 4 * (mcu_rows * width) as u64 * 3;
            for (budget, wave) in [
                (rgb_held, false),
                (pixels_only, false),
                (held - 1, false),
                (held, true),
            ] {
                let (got_wave, got) = rows(budget, 0);
                assert_eq!(got_wave, wave, "{sub:?}, budget {budget}");
                assert!(got == want, "{sub:?}, budget {budget}");
            }
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn native_admission_preserves_wave_reader() {
        let (width, height) = (512, 512);
        let jpeg = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .restart_mcu_rows_exact(1)
            .encode_bytes(
                &vec![128; width * height * 3],
                width as u32,
                height as u32,
                PixelLayout::Rgb8Srgb,
            )
            .unwrap();
        let expected = independent(&jpeg, width as u32, height as u32, false);
        let mut reader = DecodeConfig::new()
            .num_threads(2)
            .scanline_reader(&jpeg)
            .unwrap();
        assert!(reader.wave_state.is_some());
        admission_refusal(
            &mut reader,
            "native lending requires a sequential strip reader",
        );
        let mut row = vec![0xa5; width * 3];
        assert_eq!(
            reader
                .read_rows_rgb8(ImgRefMut::new(&mut row, width * 3, 1))
                .unwrap(),
            1
        );
        assert_eq!(row, expected[..width * 3]);
    }

    #[test]
    fn native_destination_checks_state_and_preserves_active_samples() {
        let pixels: Vec<_> = (0..16)
            .flat_map(|y| {
                (0..16).flat_map(move |x| {
                    if (x / 8 + y / 8) % 2 == 0 {
                        [31, 80, 170]
                    } else {
                        [190, 110, 55]
                    }
                })
            })
            .collect();
        let jpeg = EncoderConfig::ycbcr(90.0, ChromaSubsampling::None)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .encode_bytes(&pixels, 16, 16, PixelLayout::Rgb8Srgb)
            .unwrap();
        let expected = independent(&jpeg, 16, 16, true);
        let mut reader = DecodeConfig::new()
            .num_threads(1)
            .scanline_reader(&jpeg)
            .unwrap();
        let roles = [PlaneRole::Y, PlaneRole::Cb, PlaneRole::Cr];
        let formats = roles.map(|role| PlaneFormat::new(role, SampleType::U8));
        let create = |width, height, formats: &[PlaneFormat]| {
            let mut buffer =
                PlanarBuf::new_zeroed(width, height, formats, zenpixels::RowAlign::Tight).unwrap();
            for index in 0..formats.len() {
                let mut plane = buffer.planes_mut()[index].as_view_mut();
                for y in 0..plane.height() {
                    plane.row_mut(y).fill(0xa5);
                }
            }
            buffer
        };
        let mut valid = create(16, 8, &formats);
        let refuse = |reader: &mut ScanlineReader<'_>, dest: &mut PlanarBuf, expected| {
            let error = reader
                .write_decoded_native_strip(&mut dest.as_view_mut())
                .unwrap_err();
            assert!(
                matches!(error.kind(), ErrorKind::InvalidState { reason } if *reason == expected),
                "{error}"
            );
            assert_eq!(reader.current_row(), 0);
            for plane in dest.as_view().planes() {
                assert!((0..plane.height()).all(|y| plane.row(y).iter().all(|&b| b == 0xa5)));
            }
        };
        refuse(&mut reader, &mut valid, "no native MCU row");
        reader.enable_native_planar().unwrap();
        refuse(&mut reader, &mut valid, "no native MCU row");
        assert!(matches!(
            reader.take_decoded_native_strip().err().unwrap().kind(),
            ErrorKind::InvalidState {
                reason: "no decoded native strip"
            }
        ));
        assert_eq!(
            reader
                .prepare_incremental_halo(&[], false, &enough::Unstoppable)
                .unwrap(),
            Some(0)
        );
        assert_eq!((reader.current_row(), reader.mcu_count), (0, 0));
        assert!(!reader.mcu_row_decoded);
        reader.decode_mcu_row().unwrap();
        refuse(
            &mut reader,
            &mut create(17, 8, &formats),
            "native destination strip geometry",
        );
        refuse(
            &mut reader,
            &mut create(16, 7, &formats),
            "native destination strip geometry",
        );
        refuse(
            &mut reader,
            &mut create(16, 8, &[PlaneFormat::new(PlaneRole::Alpha, SampleType::U8)]),
            "missing native destination plane",
        );
        assert_eq!(
            reader
                .write_decoded_native_strip(&mut valid.as_view_mut())
                .unwrap(),
            8
        );
        assert_eq!(reader.current_row(), 8);
        for (component, role) in roles.into_iter().enumerate() {
            let plane = valid.plane_by_role(role).unwrap();
            for y in 0..8 {
                let start = (y * 3 + component) * 16;
                assert_eq!(plane.row(y as u32), &expected[start..start + 16]);
            }
        }
    }
}

#[cfg(all(test, feature = "zencodec"))]
#[test]
fn native_take_refuses_before_native_output_is_enabled() {
    let input = include_bytes!("../../tests/testdata/non_interleaved/int420_88x54.jpg");
    let mut reader = super::DecodeConfig::new()
        .num_threads(1)
        .scanline_reader(input)
        .unwrap();
    let error = reader.take_decoded_native_strip().err().unwrap();
    assert!(matches!(
        error.kind(),
        crate::error::ErrorKind::InvalidState {
            reason: "no decoded native strip"
        }
    ));
    assert_eq!(reader.current_row(), 0);
    assert_eq!(reader.next_native_strip().unwrap().unwrap().width(), 88);
}

#[cfg(all(test, feature = "zencodec"))]
#[test]
fn strict_incremental_slice_rejects_a_misnumbered_restart() {
    use crate::encoder::{EncoderConfig, HuffmanStrategy, PixelLayout};
    use crate::error::ErrorKind;
    use enough::Unstoppable;

    let pixels = core::array::from_fn::<_, 384, _>(|i| [64, 128, 192][i / 128]);
    let jpeg = EncoderConfig::grayscale(90.0)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .restart_mcu_rows_exact(1)
        .encode_bytes(&pixels, 16, 24, PixelLayout::Gray8Srgb)
        .unwrap();
    let mut oracle = jpeg_decoder::Decoder::new(jpeg.as_slice());
    let reference = oracle.decode().unwrap();
    let info = oracle.info().unwrap();
    assert_eq!((info.width, info.height), (16, 24));
    let decoder = super::DecodeConfig::new().num_threads(1);
    let scan_start = decoder.scanline_reader(&jpeg).unwrap().scan_data_start;
    let rst = jpeg[scan_start..]
        .windows(2)
        .position(|pair| pair == [0xff, 0xd0])
        .unwrap()
        + scan_start;
    let mut wrong = jpeg.clone();
    wrong[rst + 1] = 0xd5;

    for (input, recover, expect_refusal) in [
        (&jpeg, false, false),
        (&wrong, true, false),
        (&wrong, false, true),
    ] {
        let mut reader = decoder.scanline_reader(&jpeg).unwrap();
        reader.enable_native_planar().unwrap();
        reader.set_incremental_strictness(if recover {
            super::Strictness::Balanced
        } else {
            super::Strictness::Strict
        });
        assert_eq!(
            usize::from(reader.restart_interval),
            reader.strip.mcu_cols()
        );
        let mut cursor = scan_start;
        for top in [0, 8, 16] {
            let decoded = reader.decode_mcu_row_slice(&input[cursor..], true, &Unstoppable);
            if top == 8 && expect_refusal {
                assert_eq!(cursor, rst);
                let error = decoded.unwrap_err();
                assert!(
                    matches!(
                        error.kind(),
                        ErrorKind::InvalidJpegData {
                            reason: "restart marker sequence mismatch"
                        }
                    ),
                    "{error}"
                );
                assert_eq!(reader.current_row(), top);
                assert!(reader.take_decoded_native_strip().is_err());
                break;
            }
            cursor += decoded.unwrap().unwrap();
            let strip = reader.take_decoded_native_strip().unwrap();
            assert_eq!((strip.width(), strip.height()), (16, 8));
            assert_eq!(strip.planes().len(), 1);
            let luma = &strip.planes()[0];
            for row in 0..8 {
                let start = (top + row as usize) * 16;
                assert_eq!(luma.row(row), &reference[start..start + 16]);
            }
        }
        assert_eq!(reader.current_row(), if expect_refusal { 8 } else { 24 });
    }
}

#[cfg(all(test, feature = "zencodec"))]
#[test]
fn cropped_entropy_readers_skip_beyond_mcu_lookbehind() {
    use crate::decode::{CropRegion, DecodeConfig};
    use crate::encoder::{ChromaSubsampling, EncoderConfig, HuffmanStrategy, PixelLayout};

    const WIDTH: usize = 24;
    const HEIGHT: usize = 64;
    let pixels: Vec<_> = (0..HEIGHT)
        .flat_map(|y| {
            (0..WIDTH).flat_map(move |x| {
                let value = [32, 96, 160, 224][(y / 8 + x / 8) % 4];
                [value; 3]
            })
        })
        .collect();
    let input = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .huffman(HuffmanStrategy::Fixed)
        .encode_bytes(&pixels, WIDTH as u32, HEIGHT as u32, PixelLayout::Rgb8Srgb)
        .unwrap();
    let mut oracle = jpeg_decoder::Decoder::new(input.as_slice());
    let full = oracle.decode().unwrap();
    let info = oracle.info().unwrap();
    assert_eq!(
        (usize::from(info.width), usize::from(info.height)),
        (WIDTH, HEIGHT)
    );

    let (x, y, width, height) = (3, 34, 11, 10);
    let expected: Vec<_> = (y..y + height)
        .flat_map(|row| {
            let start = (row * WIDTH + x) * 3;
            full[start..start + width * 3].iter().copied()
        })
        .collect();
    assert_ne!(
        expected[..width * 3],
        expected[8 * width * 3..9 * width * 3]
    );

    for slice in [false, true] {
        let mut reader = DecodeConfig::new()
            .num_threads(1)
            .crop(CropRegion::pixels(
                x as u32,
                y as u32,
                width as u32,
                height as u32,
            ))
            .scanline_reader(&input)
            .unwrap();
        assert_eq!(reader.strip.mcu_height, 16);
        let crop_start = reader.crop.unwrap().mcu_row_start;
        assert_eq!(crop_start, 2);
        assert!(!reader.mcu_row_in_crop(0));
        assert!(reader.mcu_row_in_crop(1));
        let mut offset = reader.scan_data_start;
        for mcu_row in 0..=crop_start {
            assert_eq!(reader.current_mcu_row, mcu_row);
            if slice {
                offset += reader
                    .decode_mcu_row_slice(&input[offset..], true, &enough::Unstoppable)
                    .unwrap()
                    .unwrap();
            } else {
                reader.decode_mcu_row().unwrap();
            }
            assert!(reader.mcu_row_decoded);
            if mcu_row < crop_start {
                reader.advance_mcu_row();
            }
        }
        assert_eq!(reader.current_row(), 0);
        let mut output = vec![0xa5; width * height * 3];
        assert_eq!(
            reader
                .read_rows_rgb8(imgref::ImgRefMut::new(&mut output, width * 3, height))
                .unwrap(),
            height
        );
        assert!(reader.is_finished());
        assert_eq!(output, expected, "slice reader = {slice}");
    }
}

fn native_planar_geometry_error<E>(_: E) -> Error {
    Error::internal("native planar geometry")
}

#[cfg(test)]
mod native_planar_geometry_tests {
    #[test]
    fn native_planar_geometry_error_maps_pixel_error_to_internal() {
        let pixel_err = zenpixels::PlaneView::from_samples(
            &[] as &[u8],
            1,
            1,
            zenpixels::PlaneFormat::new(zenpixels::PlaneRole::Y, zenpixels::SampleType::U8),
        )
        .unwrap_err();
        let err = super::native_planar_geometry_error(pixel_err);
        assert!(matches!(
            err.kind(),
            crate::error::ErrorKind::InternalError {
                reason: "native planar geometry"
            }
        ));
    }
}

#[cfg(test)]
mod restart_strictness_parity_tests {
    use crate::decode::{ChromaUpsampling, DecodeConfig, Strictness};
    use crate::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout, ProgressiveScanMode};
    use enough::Unstoppable;
    use imgref::ImgRefMut;

    const W: usize = 256;
    const H: usize = 1024;

    /// 4:2:0 noise, a restart marker after every MCU row: 1024 MCUs and 64
    /// segments, enough for the wave reader.
    fn frame() -> Vec<u8> {
        let mut state = 0x2545_f491u32;
        let rgb: Vec<u8> = (0..W * H * 3)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect();
        EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
            .progressive(ProgressiveScanMode::Baseline)
            .restart_mcu_rows_exact(1)
            .encode_bytes(&rgb, W as u32, H as u32, PixelLayout::Rgb8Srgb)
            .unwrap()
    }

    /// Renumbers every restart marker after the scan header to RST0 and
    /// returns how many it rewrote.
    fn all_rst0(jpeg: &mut [u8]) -> usize {
        let sos = jpeg.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
        let scan = sos + 2 + usize::from(u16::from_be_bytes([jpeg[sos + 2], jpeg[sos + 3]]));
        let mut n = 0;
        for i in scan..jpeg.len() - 1 {
            if jpeg[i] == 0xFF && (0xD0..=0xD7).contains(&jpeg[i + 1]) {
                jpeg[i + 1] = 0xD0;
                n += 1;
            }
        }
        n
    }

    fn config(strictness: Strictness, threads: usize) -> DecodeConfig {
        DecodeConfig::new()
            .strictness(strictness)
            .num_threads(threads)
            .chroma_upsampling(ChromaUpsampling::NearestNeighbor)
    }

    fn one_shot(jpeg: &[u8], strictness: Strictness, threads: usize) -> Result<Vec<u8>, String> {
        config(strictness, threads)
            .decode(jpeg, Unstoppable)
            .map(|r| r.into_pixels_u8().unwrap())
            .map_err(|e| e.to_string())
    }

    /// Reads every row; `wave` says which reader the configuration must
    /// build, when it matters.
    fn streamed(
        jpeg: &[u8],
        strictness: Strictness,
        threads: usize,
        wave: Option<bool>,
    ) -> Result<Vec<u8>, String> {
        let mut reader = config(strictness, threads)
            .scanline_reader(jpeg)
            .map_err(|e| e.to_string())?;
        #[cfg(feature = "parallel")]
        if let Some(wave) = wave {
            assert_eq!(
                reader.wave_state.is_some(),
                wave,
                "{strictness:?}, {threads} threads"
            );
        }
        #[cfg(not(feature = "parallel"))]
        let _ = wave;
        let mut out = vec![0; W * H * 3];
        let n = reader
            .read_rows_rgb8(ImgRefMut::new(&mut out, W * 3, H))
            .map_err(|e| e.to_string())?;
        assert_eq!(n, H);
        Ok(out)
    }

    const LEVELS: [Strictness; 4] = [
        Strictness::Strict,
        Strictness::Balanced,
        Strictness::Lenient,
        Strictness::Permissive,
    ];

    /// Markers 0, 8, .., 56 of the 63 already read RST0.
    const RESYNCS: usize = H / 16 - 1 - (H / 16 - 1).div_ceil(8);

    #[test]
    fn misnumbered_restart_markers_follow_strictness_on_every_path() {
        let clean = frame();
        let mut jpeg = clean.clone();
        assert_eq!(all_rst0(&mut jpeg), H / 16 - 1);
        let reference = one_shot(&clean, Strictness::Strict, 1).unwrap();
        let mut wrong = Vec::new();
        for strictness in LEVELS {
            #[cfg_attr(not(feature = "parallel"), allow(unused_mut))]
            let mut results = vec![
                ("one-shot", one_shot(&jpeg, strictness, 1)),
                ("strip", streamed(&jpeg, strictness, 1, Some(false))),
            ];
            #[cfg(feature = "parallel")]
            rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap()
                .install(|| {
                    results.push(("fused", one_shot(&jpeg, strictness, 0)));
                    // Strict leaves misnumbered files to the strip reader.
                    let wave = strictness != Strictness::Strict;
                    results.push(("wave", streamed(&jpeg, strictness, 0, Some(wave))));
                });
            for (path, result) in results {
                let outcome = match (strictness, result) {
                    (Strictness::Strict, Err(e))
                        if e.contains("restart marker sequence mismatch") =>
                    {
                        continue;
                    }
                    (Strictness::Strict, Err(e)) => format!("refused with another error: {e}"),
                    (Strictness::Strict, Ok(_)) => "accepted".into(),
                    (_, Ok(pixels)) if pixels == reference => continue,
                    (_, Ok(_)) => "decoded different pixels".into(),
                    (_, Err(e)) => format!("refused: {e}"),
                };
                wrong.push(format!("{path} {strictness:?}: {outcome}"));
            }
            // One-shot decodes report the accepted markers on every path.
            let warned = |threads| {
                config(strictness, threads)
                    .decode(&jpeg, Unstoppable)
                    .is_ok_and(|r| {
                        r.warnings().iter().any(|w| {
                            matches!(w, crate::decode::DecodeWarning::RestartMarkerResync { count }
                                if *count as usize == RESYNCS)
                        })
                    })
            };
            if strictness != Strictness::Strict && !warned(1) {
                wrong.push(format!("one-shot {strictness:?}: no resync warning"));
            }
            #[cfg(feature = "parallel")]
            if strictness != Strictness::Strict
                && !rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .unwrap()
                    .install(|| warned(0))
            {
                wrong.push(format!("fused {strictness:?}: no resync warning"));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn truncated_scans_follow_strictness_on_every_path() {
        let clean = frame();
        let mut wrong = Vec::new();
        let cut = clean.len() * 3 / 5;
        let mut cut_eoi = clean[..cut].to_vec();
        cut_eoi.extend_from_slice(&[0xFF, 0xD9]);
        // 64 bytes gone from inside one segment, every marker kept.
        let mut short = clean.clone();
        let at = (cut..)
            .find(|&i| clean[i - 1] != 0xFF && clean[i + 64] != 0x00)
            .unwrap();
        short.drain(at..at + 64);
        let count = |j: &[u8]| j.windows(2).filter(|w| w[0] == 0xFF && w[1] != 0).count();
        assert_eq!(count(&short), count(&clean));
        // One segment's data gone: two restart markers back to back.
        let rst = |i: usize| clean[i] == 0xFF && (0xD0..=0xD7).contains(&clean[i + 1]);
        let first = (cut..).find(|&i| rst(i)).unwrap() + 2;
        let next = (first..).find(|&i| rst(i)).unwrap();
        let mut empty = clean.clone();
        empty.drain(first..next);
        // Cut inside the scan, with and without an EOI after the cut, and
        // after the scan (no EOI).
        for (name, jpeg) in [
            ("cut", &clean[..cut]),
            ("cut+EOI", &cut_eoi[..]),
            ("short segment", &short[..]),
            ("empty segment", &empty[..]),
            ("no EOI", &clean[..clean.len() - 2]),
        ] {
            for strictness in LEVELS {
                let reference = one_shot(jpeg, strictness, 1);
                #[cfg_attr(not(feature = "parallel"), allow(unused_mut))]
                let mut results = vec![("strip", streamed(jpeg, strictness, 1, Some(false)))];
                #[cfg(feature = "parallel")]
                rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .unwrap()
                    .install(|| {
                        results.push(("fused", one_shot(jpeg, strictness, 0)));
                        results.push(("wave", streamed(jpeg, strictness, 0, None)));
                    });
                // A crop below the cut that ends above the last row: the
                // reader skips the rows above it and never reaches the end.
                let crop = crate::decode::CropRegion::pixels(0, 896, W as u32, 64);
                let cropped = |jpeg: &[u8]| -> Result<Vec<u8>, String> {
                    let mut reader = config(strictness, 1)
                        .crop(crop)
                        .scanline_reader(jpeg)
                        .map_err(|e| e.to_string())?;
                    let mut out = vec![0; W * 64 * 3];
                    reader
                        .read_rows_rgb8(ImgRefMut::new(&mut out, W * 3, 64))
                        .map_err(|e| e.to_string())?;
                    Ok(out)
                };
                let whole = config(strictness, 1)
                    .crop(crop)
                    .decode(jpeg, Unstoppable)
                    .map(|r| r.into_pixels_u8().unwrap())
                    .map_err(|e| e.to_string());
                // The reader stops at the crop's last row; the missing EOI
                // lies below it (`DecodeConfig::crop`).
                let unread = name == "no EOI" && strictness == Strictness::Strict;
                if !unread && cropped(jpeg).map_err(|_| ()) != whole.clone().map_err(|_| ()) {
                    wrong.push(format!(
                        "{name} cropped strip {strictness:?}: one-shot {:?}",
                        whole.map(|_| "pixels")
                    ));
                }
                for (path, result) in results {
                    let same = match (&reference, &result) {
                        (Ok(a), Ok(b)) => a == b,
                        // A refusal, not a reader that lost its rows.
                        (Err(_), Err(e)) => !e.contains("internal error"),
                        _ => false,
                    };
                    if !same {
                        wrong.push(format!(
                            "{name} {path} {strictness:?}: one-shot {:?}, {path} {:?}",
                            reference.as_ref().map(|_| "pixels"),
                            result.as_ref().map(|_| "pixels"),
                        ));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[cfg(feature = "extended-jpeg")]
    fn segment(jpeg: &mut Vec<u8>, marker: u8, payload: &[u8]) {
        jpeg.extend_from_slice(&[0xFF, marker]);
        jpeg.extend_from_slice(&(payload.len() as u16 + 2).to_be_bytes());
        jpeg.extend_from_slice(payload);
    }

    /// A 16x32 8-bit frame of `n` components, each symbol the one-bit code
    /// `0` (difference category zero; AC end-of-block), a restart marker
    /// after every MCU row. `rst` numbers the k-th marker.
    #[cfg(feature = "extended-jpeg")]
    fn restart_fixture(lossless: bool, n: u8, rst: impl Fn(usize) -> u8) -> Vec<u8> {
        let (w, h) = (16usize, 32usize);
        let mut jpeg = vec![0xFF, 0xD8];
        let mut frame = vec![8, 0, h as u8, 0, w as u8, n];
        for c in 0..n {
            frame.extend_from_slice(&[10 + c, 0x11, 0]);
        }
        segment(&mut jpeg, if lossless { 0xC3 } else { 0xC1 }, &frame);
        let mut table = vec![0, 1];
        table.extend_from_slice(&[0; 15]);
        table.push(0);
        segment(&mut jpeg, 0xC4, &table);
        if !lossless {
            table[0] = 0x10;
            segment(&mut jpeg, 0xC4, &table);
            let mut quant = vec![0];
            quant.extend_from_slice(&[1; 64]);
            segment(&mut jpeg, 0xDB, &quant);
        }
        // One MCU row per interval: a pixel per MCU lossless, a block per
        // component per MCU otherwise.
        let (mcus, rows, bits_per_mcu) = if lossless {
            (w, h, usize::from(n))
        } else {
            (w / 8, h / 8, 2 * usize::from(n))
        };
        segment(&mut jpeg, 0xDD, &(mcus as u16).to_be_bytes());
        let mut scan = vec![n];
        for c in 0..n {
            scan.extend_from_slice(&[10 + c, 0]);
        }
        scan.extend_from_slice(if lossless { &[1, 0, 0] } else { &[0, 63, 0] });
        segment(&mut jpeg, 0xDA, &scan);
        let bits = mcus * bits_per_mcu;
        for row in 0..rows {
            if row > 0 {
                jpeg.extend_from_slice(&[0xFF, 0xD0 + rst(row - 1)]);
            }
            jpeg.resize(jpeg.len() + bits.div_ceil(8), 0);
            if bits % 8 != 0 {
                *jpeg.last_mut().unwrap() = (1 << (8 - bits % 8)) - 1;
            }
        }
        jpeg.extend_from_slice(&[0xFF, 0xD9]);
        jpeg
    }

    #[cfg(feature = "extended-jpeg")]
    #[test]
    fn misnumbered_restart_markers_follow_strictness_on_component_and_lossless_readers() {
        use crate::decode::OutputTarget;
        let mut wrong = Vec::new();
        for (lossless, n) in [(false, 2u8), (true, 1), (true, 2)] {
            let read = |jpeg: &[u8], strictness| -> Result<Vec<u16>, String> {
                let config = DecodeConfig::new()
                    .strictness(strictness)
                    .output_target(OutputTarget::Native16);
                let mut reader = config.scanline_reader(jpeg).map_err(|e| e.to_string())?;
                let mut out = vec![0u16; 16 * 32 * usize::from(n)];
                let rows = if n == 1 {
                    reader.read_rows_gray16(ImgRefMut::new(&mut out, 16, 32))
                } else {
                    let (pairs, _) = out.as_chunks_mut::<2>();
                    reader.read_rows_components16(ImgRefMut::new(pairs, 16, 32))
                }
                .map_err(|e| e.to_string())?;
                assert_eq!(rows, 32);
                Ok(out)
            };
            let reference = read(
                &restart_fixture(lossless, n, |k| (k & 7) as u8),
                Strictness::Strict,
            )
            .unwrap();
            let jpeg = restart_fixture(lossless, n, |_| 0);
            for strictness in LEVELS {
                let outcome = match (strictness, read(&jpeg, strictness)) {
                    (Strictness::Strict, Err(e))
                        if e.contains("restart marker sequence mismatch") =>
                    {
                        continue;
                    }
                    (Strictness::Strict, Err(e)) => format!("refused with another error: {e}"),
                    (Strictness::Strict, Ok(_)) => "accepted".into(),
                    (_, Ok(samples)) if samples == reference => continue,
                    (_, Ok(_)) => "decoded different samples".into(),
                    (_, Err(e)) => format!("refused: {e}"),
                };
                wrong.push(format!(
                    "lossless={lossless} n={n} {strictness:?}: {outcome}"
                ));
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
