//! zencodec incremental decode impl: `JpegIncrementalDecoder`.

use alloc::borrow::Cow;
use alloc::vec::Vec;

use enough::Stop;
use imgref::ImgRefMut;
use whereat::At;
use zencodec::Pulse;
use zencodec::decode::{
    BatchMeta, DecodeRowSink, DeferredColorDelivery, Event, IncrementalDecode, Input, InputRequest,
    Progress, StepError,
};
use zencodec::{CodecError, ImageInfo, ResourceLimits};
use zenpixels::{ChannelOrder, PixelBuf, PixelFormat, SampleType};

use crate::decode::parser::JpegParser;
use crate::decode::{DeblockMode, DecodeConfig, OutputTarget, ScanlineReader};
use crate::error::Error;

use super::decode::{JpegDecoderConfig, build_decode_config, select_decode_descriptor};
use super::info::{decode_descriptor, to_image_info};

/// Incremental JPEG decoder implementing [`zencodec::decode::IncrementalDecode`].
///
/// Accepts compressed input bytes in arbitrary chunks without performing any I/O,
/// decoding and yielding scanlines/batches as soon as sufficient data has been pushed.
///
/// Interleaved 8-bit sequential (baseline) YCbCr/Grayscale JPEGs stream MCU row by MCU row
/// directly from incoming chunks when the sink admits deferred color. Legacy sinks
/// receive authoritative rows after buffered decode at EOF.
/// [`crate::decoder::ChromaUpsampling::Triangle`] retains one MCU row of chroma lookahead.
/// Progressive, arithmetic, non-interleaved,
/// 12-bit, CMYK, XYB, auto-oriented, cropped, and gain-map decodes buffer
/// within effective resource limits and execute the exact one-shot [`super::JpegDecodeJob`] decoder
/// at EOF, delivering strips directly from the decoded buffer without a second full-frame copy.
#[cfg_attr(feature = "parallel", doc = include_str!("incremental-native-planar.md"))]
pub struct JpegIncrementalDecoder {
    config: JpegDecoderConfig,
    limits: ResourceLimits,
    effective_max_pixels: u64,
    effective_max_memory: u64,
    crop_hint: Option<(u32, u32, u32, u32)>,
    orientation: zencodec::OrientationHint,
    policy: Option<zencodec::decode::DecodePolicy>,
    gain_map_render: zencodec::gainmap::GainMapRender,
    stop: Option<zencodec::SharedPulse>,
    preferred: Vec<PixelFormat>,
    format: Option<PixelFormat>,
    info: Option<ImageInfo>,

    // Header / whole-file accumulation & mode selection
    header_buf: Vec<u8>,
    header_parsed: bool,
    buffered_whole_file: bool,
    buffered_output: Option<PixelBuf>,
    buffered_y: u32,
    orientation_applied: zencodec::Orientation,

    // Streaming scanline reader (baseline single-scan MCU-row mode)
    reader: Option<ScanlineReader<'static>>,
    mcu_height: usize,
    current_row: u32,
    row_buf: Vec<u8>,
    rendered_rows: usize,
    pending_direct: bool,

    // Pending compressed scan data (for baseline streaming)
    pending_scan: Vec<u8>,
    pending_scan_pos: usize,
    mcu_row_ready: bool,
    native_planar: bool,
    native_batch: Option<zenpixels::PlanarBuf>,
    native_charge: u64,
    #[cfg(feature = "parallel")]
    native_wave: Option<crate::decode::incremental_wave::IncrementalNativeWave>,
    last_decode_workers: usize,
    stream_threads: crate::streaming::AdaptiveStreamThreads,
    stream_max_threads: usize,
    output_dri_rows: usize,
    rst_scanner: crate::decode::rst_scan::IncrementalRstScanner,

    // Status
    is_eof: bool,
    is_complete: bool,
    total_input_bytes: u64,
    request: [InputRequest; 1],
    begun: bool,
    failed: bool,
    done: Option<zencodec::decode::OutputInfo>,
    pending_rows: u32,
    pending_y: u32,
    pending_offset_rows: usize,
    metadata: crate::container::marker::MetadataCapture,
}

impl core::fmt::Debug for JpegIncrementalDecoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JpegIncrementalDecoder")
            .field("header_parsed", &self.header_parsed)
            .field("buffered_whole_file", &self.buffered_whole_file)
            .field("current_row", &self.current_row)
            .field("native_planar", &self.native_planar)
            .field("is_complete", &self.is_complete)
            .finish_non_exhaustive()
    }
}

fn normalize_unlimited_limit(value: u64) -> u64 {
    if value == 0 { u64::MAX } else { value }
}

/// Admit actual backing-capacity growth for `vec` before allocating, keeping
/// `other_retained + vec.capacity() <= max_memory`.
fn try_admit_vec_growth(
    vec: &mut Vec<u8>,
    additional: usize,
    other_retained: u64,
    max_memory: u64,
    context: &'static str,
) -> Result<(), At<CodecError>> {
    let needed_len = vec
        .len()
        .checked_add(additional)
        .ok_or_else(|| Error::allocation_failed(usize::MAX, context))?;
    if needed_len <= vec.capacity() {
        return Ok(());
    }
    let projected_min = other_retained.saturating_add(needed_len as u64);
    if projected_min > max_memory {
        return Err(Error::resource_limit_exceeded(
            zencodec::errors::LimitKind::Memory,
            projected_min,
            max_memory,
        )
        .into());
    }
    let max_self = max_memory
        .saturating_sub(other_retained)
        .min(usize::MAX as u64) as usize;
    let doubled = vec.capacity().saturating_mul(2).max(needed_len);
    let target_cap = doubled.min(max_self).max(needed_len);
    let extra = target_cap.saturating_sub(vec.len());
    vec.try_reserve_exact(extra)
        .map_err(|_| Error::allocation_failed(extra, context))?;
    let actual = other_retained.saturating_add(vec.capacity() as u64);
    if actual > max_memory {
        return Err(Error::resource_limit_exceeded(
            zencodec::errors::LimitKind::Memory,
            actual,
            max_memory,
        )
        .into());
    }
    Ok(())
}

/// Conservative retained native working set. Marker capacities are charged
/// separately as they grow. Reader strips include unused upsampling/context
/// buffers retained by the shared scanline implementation.
fn native_working_charge(
    scan: &crate::decode::parser::ParsedScanData<'_>,
    rows: u32,
    threads: usize,
) -> u64 {
    let w = scan.width as u64;
    let mcuw = scan.h_samp[0] as u64 * 8;
    let mcuh = scan.v_samp[0] as u64 * 8;
    let padded = (w.div_ceil(mcuw) * mcuw).div_ceil(32) * 32;
    let reader = padded * (10 * mcuh + 14);
    // At most four DC and four AC tables, retained by both reader and wave.
    let tables = 16
        * (core::mem::size_of::<Option<crate::huffman::HuffmanDecodeTable>>() as u64
            + 2 * (1 << crate::huffman::HuffmanDecodeTable::FAST_BITS)
            + 256);
    let batch = w * rows as u64 * 3 + 3 * core::mem::size_of::<zenpixels::PlaneBuf>() as u64;
    #[cfg(feature = "parallel")]
    let wave =
        crate::decode::incremental_wave::IncrementalNativeWave::working_memory_bytes(scan, threads);
    #[cfg(not(feature = "parallel"))]
    let wave = {
        let _ = threads;
        0
    };
    reader
        .saturating_add(tables)
        .saturating_add(batch)
        .saturating_add(wave)
}

impl JpegIncrementalDecoder {
    /// Create a new incremental decoder from job parameters.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        config: JpegDecoderConfig,
        limits: ResourceLimits,
        crop_hint: Option<(u32, u32, u32, u32)>,
        orientation: zencodec::OrientationHint,
        policy: Option<zencodec::decode::DecodePolicy>,
        gain_map_render: zencodec::gainmap::GainMapRender,
        stop: Option<zencodec::SharedPulse>,
        preferred: &[PixelFormat],
        force_buffered: bool,
    ) -> Self {
        // Preserve explicit zencodec job caps (including `Some(0)`), while normalizing
        // native `DecodeConfig`'s `0 == unlimited` sentinel when the job did not set a cap.
        let effective_max_pixels = match limits.max_pixels {
            Some(n) => n,
            None => normalize_unlimited_limit(config.inner.get_max_pixels()),
        };
        let effective_max_memory = match limits.max_memory_bytes {
            Some(n) => n,
            None => normalize_unlimited_limit(config.inner.max_memory),
        };
        // Decode policies are applied by the buffered job. Keep policy-bearing
        // jobs out of incremental header parsing and native strip admission.
        let force_buffered = force_buffered || policy.is_some();
        Self {
            config,
            limits,
            effective_max_pixels,
            effective_max_memory,
            crop_hint,
            orientation,
            policy,
            gain_map_render,
            stop,
            preferred: preferred.to_vec(),
            format: None,
            info: None,
            header_buf: Vec::new(),
            header_parsed: force_buffered,
            buffered_whole_file: force_buffered,
            buffered_output: None,
            buffered_y: 0,
            orientation_applied: zencodec::Orientation::Identity,
            reader: None,
            mcu_height: 8,
            current_row: 0,
            row_buf: Vec::new(),
            rendered_rows: 0,
            pending_direct: false,
            pending_scan: Vec::new(),
            pending_scan_pos: 0,
            mcu_row_ready: false,
            native_planar: false,
            native_batch: None,
            native_charge: 0,
            #[cfg(feature = "parallel")]
            native_wave: None,
            last_decode_workers: 1,
            stream_threads: crate::streaming::AdaptiveStreamThreads::new(1, f64::MAX),
            stream_max_threads: 1,
            output_dri_rows: 1,
            rst_scanner: Default::default(),
            is_eof: false,
            is_complete: false,
            total_input_bytes: 0,
            request: [InputRequest::AtLeast {
                offset: 0,
                min_len: 1,
            }],
            begun: false,
            failed: false,
            done: None,
            pending_rows: 0,
            pending_y: 0,
            pending_offset_rows: 0,
            metadata: crate::container::marker::MetadataCapture::new(),
        }
    }

    /// Select native Y/Cb/Cr MCU strip delivery before accepting any bytes.
    /// Construct the job with `OrientationHint::Preserve` and `&[]` format
    /// preferences. Default auto-orientation buffers rotated images. The sink
    /// must implement `DecodeRowSink::push_strip`; compatible input is sequential,
    /// interleaved 8-bit YCbCr or single-component Gray, without crop, color
    /// correction, Knusperli or gain-map rendering. Incompatible progressive,
    /// multi-scan color or transformed jobs return `UnsupportedFeature`.
    /// No DRI, unaligned DRI or DRI above eight MCU rows keeps native strips but
    /// uses serial entropy decoding. Multi-worker waves need `parallel`.
    /// The sink must accept `DeferredColorDelivery::NativePlanar` explicitly.
    /// Its provisional packed descriptor does not replace native grid validation.
    pub fn with_native_planar(mut self) -> Result<Self, At<CodecError>> {
        if self.total_input_bytes != 0 || self.buffered_whole_file {
            return Err(Error::unsupported_feature(
                "native planar streaming requires an untransformed sequential job",
            )
            .into());
        }
        self.native_planar = true;
        Ok(self)
    }

    /// Configure a bounded native batch controller before accepting input.
    ///
    /// Validates `1..=64` workers (`config.max_threads()`) and `1..=8` output MCU
    /// rows (`config.output_dri_rows()`, matching the downstream encoder's
    /// `restart_mcu_rows_exact` cadence). This method configures decoder batching,
    /// not the separate encoder: use fixed sequential Huffman tables and
    /// `JpegRowEncoder::push_planar_batch` there.
    pub fn with_stream_threads(
        mut self,
        config: crate::streaming::StreamThreadConfig,
    ) -> Result<Self, At<CodecError>> {
        let max_threads = config.max_threads();
        let output_dri_rows = config.output_dri_rows();
        if self.total_input_bytes != 0
            || !(1..=64).contains(&max_threads)
            || !(1..=8).contains(&output_dri_rows)
        {
            return Err(Error::unsupported_feature(
                "stream thread/batch bound invalid or input already accepted",
            )
            .into());
        }
        self.stream_threads = crate::streaming::AdaptiveStreamThreads::new(
            max_threads,
            config.single_thread_bytes_per_sec(),
        );
        self.stream_max_threads = max_threads;
        self.output_dri_rows = output_dri_rows;
        Ok(self)
    }
    /// Record newly arrived compressed JPEG body bytes and their arrival interval,
    /// excluding HTTP framing and codec execution time. Do not count retries of
    /// bytes the decoder has not yet consumed.
    pub fn observe_arrival(&mut self, bytes: usize, elapsed: core::time::Duration) {
        self.stream_threads.observe_arrival(bytes, elapsed);
    }

    /// Actual workers in the most recent native decode batch.
    pub fn last_decode_workers(&self) -> usize {
        self.last_decode_workers
    }

    /// Complete restart segments currently retained, for transport scheduling.
    /// Input without row-aligned DRI still requires sequential entropy decode.
    pub fn ready_restart_segments(&self) -> usize {
        self.rst_scanner.markers.len()
    }

    fn update_restart_scan(&mut self) -> Result<(), At<CodecError>> {
        let other = self
            .retained_except_metadata()
            .saturating_add(self.metadata.capacity() as u64)
            .saturating_sub(self.rst_scanner.memory_bytes());
        self.rst_scanner
            .update_bounded(&self.pending_scan, other, self.effective_max_memory)?;
        Ok(())
    }

    fn retained_except_header(&self) -> u64 {
        (self.pending_scan.capacity() as u64)
            .saturating_add(self.row_buf.capacity() as u64)
            .saturating_add(self.metadata.capacity() as u64)
            .saturating_add(self.native_charge)
            .saturating_add(self.rst_scanner.memory_bytes())
    }

    fn retained_except_scan(&self) -> u64 {
        (self.header_buf.capacity() as u64)
            .saturating_add(self.row_buf.capacity() as u64)
            .saturating_add(self.metadata.capacity() as u64)
            .saturating_add(self.native_charge)
            .saturating_add(self.rst_scanner.memory_bytes())
    }

    fn retained_except_metadata(&self) -> u64 {
        (self.header_buf.capacity() as u64)
            .saturating_add(self.pending_scan.capacity() as u64)
            .saturating_add(self.row_buf.capacity() as u64)
            .saturating_add(self.native_charge)
            .saturating_add(self.rst_scanner.memory_bytes())
    }

    /// Try parsing the header and initializing the streaming scanline reader,
    /// or switch cleanly to whole-file buffered decode for non-streamable JPEGs.
    fn try_parse_header(
        &mut self,
        is_eof: bool,
        stop: &dyn Stop,
        admit: impl FnOnce(
            u32,
            u32,
            DeferredColorDelivery,
            PixelFormat,
            &ImageInfo,
        ) -> Result<bool, zencodec::decode::SinkError>,
    ) -> Result<bool, StepError<At<CodecError>>> {
        let preserve = super::decode::metadata_preserve(self.policy.as_ref());
        let mut parser = match JpegParser::with_strictness(
            &self.header_buf,
            self.effective_max_pixels,
            self.effective_max_memory,
            Some(&preserve),
            self.config.inner.strictness,
            self.config.inner.alloc_pref,
        ) {
            Ok(p) => p,
            Err(e) if !is_eof && (self.header_buf.len() < 2 || e.is_truncated()) => {
                return Ok(false);
            }
            Err(e) => return Err(native_step_error(e.into())),
        };

        match parser.read_header() {
            Ok(()) => {
                let (width, height, precision) = parser.frame_geometry();
                self.limits
                    .check_dimensions(width, height)
                    .map_err(|e| native_step_error(Error::from(e).into()))?;
                let pixels = u64::from(width).saturating_mul(u64::from(height));
                check_effective_max_pixels(pixels, self.effective_max_pixels)?;
                // Provisional delivery needs only the layout. Reading parser
                // metadata here would cache partial ICC/XMP before the SOS walk.
                let format = select_decode_descriptor(
                    &self.preferred,
                    parser.num_components,
                    precision,
                    parser.mode,
                    self.config.cmyk_handling(),
                );
                if self.native_planar
                    && format.layout().order()
                        != if parser.num_components == 1 {
                            ChannelOrder::Gray
                        } else {
                            ChannelOrder::Rgb
                        }
                {
                    return Err(native_step_error(
                        Error::unsupported_feature(
                            "native strips require the source's unconverted descriptor",
                        )
                        .into(),
                    ));
                }
                let format_streamable = format.layout().sample() == SampleType::U8
                    && matches!(
                        format.layout().order(),
                        ChannelOrder::Gray
                            | ChannelOrder::Rgb
                            | ChannelOrder::Rgba
                            | ChannelOrder::Rgbx
                            | ChannelOrder::Bgra
                            | ChannelOrder::Bgrx
                    );
                let can_stream_baseline =
                    DecodeConfig::can_stream_incremental(&parser) && format_streamable;

                if !can_stream_baseline {
                    if self.native_planar {
                        return Err(native_step_error(
                            Error::unsupported_feature(
                                "native planar input is not sequential 8-bit JPEG",
                            )
                            .into(),
                        ));
                    }
                    self.metadata = crate::container::marker::MetadataCapture::new();
                    self.buffered_whole_file = true;
                    self.header_parsed = true;
                    return Ok(true);
                }

                let is_grayscale = parser.num_components == 1;
                match parser.into_scan_data_with_info(is_grayscale, self.native_planar) {
                    Ok((scan_data, header)) => {
                        if self.native_planar
                            && !matches!(
                                scan_data.color_model,
                                crate::decode::color_model::ColorModel::Gray
                                    | crate::decode::color_model::ColorModel::YCbCr
                            )
                        {
                            return Err(native_step_error(
                                Error::unsupported_feature(
                                    "native JPEG strips require a Gray or YCbCr coded source",
                                )
                                .into(),
                            ));
                        }
                        if !is_grayscale && !scan_data.interleaved {
                            if self.native_planar {
                                return Err(native_step_error(Error::unsupported_feature(
                                    "native planar streaming requires an interleaved color scan",
                                )
                                .into()));
                            }
                            self.metadata = crate::container::marker::MetadataCapture::new();
                            self.buffered_whole_file = true;
                            self.header_parsed = true;
                            return Ok(true);
                        }
                        let scan_data_start = scan_data.scan_data_start;
                        let width = scan_data.width;
                        let height = scan_data.height;
                        let cols = (width as usize).div_ceil(scan_data.h_samp[0] as usize * 8);
                        let input_dri_rows = if scan_data.restart_interval as usize % cols == 0 {
                            scan_data.restart_interval as usize / cols
                        } else {
                            0
                        };
                        let mcuh = scan_data.v_samp[0] as usize * 8;
                        let batch_rows = (mcuh
                            * self.stream_max_threads
                            * self.output_dri_rows.max(if input_dri_rows <= 8 {
                                input_dri_rows
                            } else {
                                1
                            }))
                        .min(height as usize) as u32;
                        let total_mcus = cols * (height as usize).div_ceil(mcuh);
                        self.rst_scanner
                            .set_marker_limit(if scan_data.restart_interval == 0 {
                                0
                            } else {
                                (total_mcus - 1) / scan_data.restart_interval as usize
                            });
                        if self.native_planar {
                            let charge = native_working_charge(
                                &scan_data,
                                batch_rows,
                                self.stream_max_threads,
                            );
                            let retained = self
                                .retained_except_header()
                                .saturating_add(self.header_buf.capacity() as u64);
                            let needed = retained.saturating_add(charge);
                            if needed > self.effective_max_memory {
                                return Err(native_step_error(
                                    Error::resource_limit_exceeded(
                                        zencodec::errors::LimitKind::Memory,
                                        needed,
                                        self.effective_max_memory,
                                    )
                                    .into(),
                                ));
                            }
                            // This charge remains live through subsequent scan/metadata growth.
                            // It precedes restart tables, worker strips and batch allocations.
                            self.native_charge = charge;
                        }
                        let info = to_image_info(&header);
                        if self.native_planar {
                            super::info::validate_native_carriers(
                                &self.header_buf[..scan_data_start],
                                &info,
                                false,
                                stop,
                            )
                            .map_err(|e| native_step_error(e.into()))?;
                        }
                        let format = super::info::provisional_format(&format)
                            .map_err(native_step_error_from)?;
                        stop.check().map_err(StepError::Cancelled)?;
                        let delivery = if self.native_planar {
                            DeferredColorDelivery::NativePlanar
                        } else {
                            DeferredColorDelivery::Packed
                        };
                        let output_bytes = if self.native_planar && !is_grayscale {
                            let chroma_width =
                                u64::from(width).div_ceil(u64::from(scan_data.h_samp[0]));
                            let chroma_height =
                                u64::from(height).div_ceil(u64::from(scan_data.v_samp[0]));
                            pixels + 2 * chroma_width * chroma_height
                        } else {
                            pixels * format.layout().bytes_per_pixel() as u64
                        };
                        self.limits
                            .check_output_size(output_bytes)
                            .map_err(|e| native_step_error(Error::from(e).into()))?;
                        let accepted = admit(width, height, delivery, format.clone(), &info)
                            .map_err(StepError::Sink)?;
                        stop.check().map_err(StepError::Cancelled)?;
                        if !accepted {
                            if self.native_planar {
                                return Err(native_step_error(
                                    Error::unsupported_feature(
                                        "sink declined deferred native JPEG delivery",
                                    )
                                    .into(),
                                ));
                            }
                            self.metadata = crate::container::marker::MetadataCapture::new();
                            self.buffered_whole_file = true;
                            self.header_parsed = true;
                            return Ok(true);
                        }
                        self.begun = true;
                        #[cfg(feature = "parallel")]
                        if self.native_planar {
                            self.native_wave =
                                crate::decode::incremental_wave::IncrementalNativeWave::new(
                                    &scan_data,
                                    self.stream_max_threads,
                                    self.config.inner.effective_idct_method(),
                                    self.config.inner.strictness,
                                )
                                .map_err(|e| native_step_error(e.into()))?;
                        }
                        let mut reader = ScanlineReader::from_scan_data_cow(
                            scan_data,
                            Cow::Borrowed(&[]),
                            self.config.inner.chroma_upsampling,
                            self.config.inner.effective_idct_method(),
                            OutputTarget::Srgb8,
                            DeblockMode::Off,
                            self.config.inner.alloc_pref,
                        )
                        .map_err(native_step_error_from)?;

                        reader.set_incremental_restart_recovery(
                            self.config.inner.strictness.recovers_data_errors(),
                        );

                        if self.header_buf.len() > scan_data_start {
                            let tail_len = self.header_buf.len() - scan_data_start;
                            let other = self.retained_except_scan();
                            try_admit_vec_growth(
                                &mut self.pending_scan,
                                tail_len,
                                other,
                                self.effective_max_memory,
                                "incremental JPEG scan tail",
                            )
                            .map_err(native_step_error)?;
                            self.pending_scan
                                .extend_from_slice(&self.header_buf[scan_data_start..]);
                        }
                        self.header_buf = Vec::new();
                        if self.native_planar {
                            reader
                                .enable_native_planar()
                                .map_err(native_step_error_from)?;
                            use zenpixels::{PlaneFormat, PlaneRole, SampleType};
                            let sampling = reader.subsampling();
                            let formats = [
                                PlaneFormat::new(PlaneRole::Y, SampleType::U8),
                                PlaneFormat::new(PlaneRole::Cb, SampleType::U8).with_subsampling(
                                    sampling.h_samp_factor_luma(),
                                    sampling.v_samp_factor_luma(),
                                ),
                                PlaneFormat::new(PlaneRole::Cr, SampleType::U8).with_subsampling(
                                    sampling.h_samp_factor_luma(),
                                    sampling.v_samp_factor_luma(),
                                ),
                            ];
                            let rows = batch_rows;
                            self.native_batch = Some(
                                zenpixels::PlanarBuf::new_zeroed(
                                    width,
                                    rows,
                                    &formats[..if is_grayscale { 1 } else { 3 }],
                                    zenpixels::RowAlign::Tight,
                                )
                                .map_err(|_| {
                                    Error::allocation_failed(
                                        width as usize * rows as usize * 3,
                                        "native batch",
                                    )
                                })
                                .map_err(|e| native_step_error(e.into()))?
                                .with_color(format.color().clone())
                                .with_matrix_coefficients(zenpixels::MatrixCoefficients::BT601)
                                .with_range_override(zenpixels::SignalRange::Full),
                            );
                        }

                        let cfg = build_decode_config(
                            &self.config.inner,
                            &self.limits,
                            self.crop_hint,
                            self.orientation,
                            self.policy.as_ref(),
                        );

                        let mcu_height = reader.luma_rows_per_mcu();
                        cfg.apply_crop(&mut reader, width, height, mcu_height)
                            .map_err(native_step_error_from)?;

                        self.info = Some(info);
                        self.format = Some(format);
                        self.mcu_height = mcu_height;
                        self.reader = Some(reader);
                        self.header_parsed = true;
                        Ok(true)
                    }
                    Err(e) if !is_eof && e.is_truncated() => Ok(false),
                    Err(e) => Err(native_step_error(e.into())),
                }
            }
            Err(e) if !is_eof && e.is_truncated() => Ok(false),
            Err(e) => Err(native_step_error(e.into())),
        }
    }

    fn push_chunk(
        &mut self,
        chunk: &[u8],
        is_eof: bool,
        stop: &dyn Stop,
        sink: &mut dyn DecodeRowSink,
    ) -> Result<(), StepError<At<CodecError>>> {
        stop.check().map_err(StepError::Cancelled)?;

        if self.is_complete {
            return Ok(());
        }

        self.total_input_bytes = self.total_input_bytes.saturating_add(chunk.len() as u64);
        self.limits
            .check_input_size(self.total_input_bytes)
            .map_err(|_| {
                Error::resource_limit_exceeded(
                    zencodec::errors::LimitKind::InputSize,
                    self.total_input_bytes,
                    self.limits.max_input_bytes.unwrap_or(0),
                )
            })
            .map_err(|e| native_step_error(e.into()))?;

        if is_eof {
            self.is_eof = true;
        }

        if !self.buffered_whole_file {
            let other = self.retained_except_metadata();
            self.metadata
                .push_bounded(chunk, other, self.effective_max_memory)
                .map_err(|e| native_step_error(e.into()))?;
        }

        // Phase 1: Header or Whole-File Accumulation
        if !self.header_parsed {
            let other = self.retained_except_header();
            try_admit_vec_growth(
                &mut self.header_buf,
                chunk.len(),
                other,
                self.effective_max_memory,
                "incremental JPEG header",
            )
            .map_err(native_step_error)?;
            self.header_buf.extend_from_slice(chunk);
            if !self.try_parse_header(is_eof, stop, |w, h, delivery, format, info| {
                sink.begin_deferred_color(w, h, delivery, format, info)
            })? {
                return Ok(());
            }
        } else if !self.buffered_whole_file {
            let other = self.retained_except_scan();
            try_admit_vec_growth(
                &mut self.pending_scan,
                chunk.len(),
                other,
                self.effective_max_memory,
                "incremental JPEG scan",
            )
            .map_err(native_step_error)?;
            self.pending_scan.extend_from_slice(chunk);
        } else {
            let other = self.retained_except_header();
            try_admit_vec_growth(
                &mut self.header_buf,
                chunk.len(),
                other,
                self.effective_max_memory,
                "incremental JPEG whole-file buffer",
            )
            .map_err(native_step_error)?;
            self.header_buf.extend_from_slice(chunk);
        }

        // Phase 2: Whole-File Buffered Fallback (exact one-shot JpegDecodeJob parity)
        if self.buffered_whole_file {
            if !self.is_eof {
                return Ok(());
            }
            if self.buffered_output.is_none() {
                use zencodec::decode::{DecodeJob as _, DecoderConfig as _};
                let data = core::mem::take(&mut self.header_buf);
                let mut limits = self.limits;
                if self.effective_max_memory < u64::MAX {
                    // `data` remains live throughout the one-shot decode, so
                    // deduct its retained capacity from the inner memory budget.
                    limits.max_memory_bytes = Some(
                        self.effective_max_memory
                            .saturating_sub(data.capacity() as u64),
                    );
                }
                let mut job = self
                    .config
                    .clone()
                    .job()
                    .with_limits(limits)
                    .with_orientation(self.orientation)
                    .with_gain_map_render(self.gain_map_render);
                if let Some((x, y, w, h)) = self.crop_hint {
                    job = job.with_crop_hint(zenpixels::PixelRect::new(x, y, w, h));
                }
                if let Some(policy) = self.policy {
                    job = job
                        .try_with_policy(policy)
                        .map_err(native_step_error_from)?;
                }
                if let Some(stop_tok) = self.stop.clone() {
                    job = job.with_pulse(stop_tok);
                }
                let completion_config = build_decode_config(
                    &self.config.inner,
                    &limits,
                    self.crop_hint,
                    self.orientation,
                    self.policy.as_ref(),
                );
                self.orientation_applied = super::decode::lossless_to_orientation(
                    completion_config.compute_effective_transform_from_data(&data),
                );
                let out = job
                    .decoder(Cow::Owned(data), &self.preferred)
                    .and_then(|decoder| decoder.decode_with_stop(Some(stop)))
                    .map_err(native_step_error)?;
                let fmt = out.pixels().format().clone();
                let info = out.info().clone();
                self.info = Some(info);
                self.format = Some(fmt);
                self.buffered_y = 0;
                self.buffered_output = Some(out.into_buffer());
            }
            return Ok(());
        }

        self.update_restart_scan().map_err(native_step_error)?;

        // Phase 3: Baseline Streaming
        if !(self.native_planar && self.stream_max_threads > 1)
            && !self.mcu_row_ready
            && let Some(ref mut reader) = self.reader
        {
            let slice = &self.pending_scan[self.pending_scan_pos..];
            if let Some(bytes) = reader
                .decode_mcu_row_slice(slice, self.is_eof, stop)
                .map_err(|e| native_step_error(e.into()))?
            {
                self.pending_scan_pos += bytes;
                self.mcu_row_ready = true;
            }
        }

        if self
            .reader
            .as_ref()
            .is_some_and(|reader| reader.is_finished())
        {
            self.is_complete = true;
        }
        Ok(())
    }

    /// Decode the next streaming MCU row into `self.row_buf`, returning `(y, row_count)`.
    fn pull_streaming_batch(
        &mut self,
        stop: &dyn Stop,
        direct: bool,
    ) -> Result<Option<(u32, u32)>, At<CodecError>> {
        stop.check().map_err(Error::from)?;

        if self.is_complete || self.buffered_whole_file {
            return Ok(None);
        }

        self.last_decode_workers = 1;
        #[cfg(feature = "parallel")]
        if self.native_planar
            && !self.mcu_row_ready
            && let Some(wave) = &mut self.native_wave
            && self.current_row as usize % wave.rows_per_segment() == 0
        {
            let ready = wave.ready(
                &self.pending_scan,
                &self.rst_scanner.markers,
                self.pending_scan_pos,
                self.current_row as usize,
            )?;
            let workers =
                self.stream_threads
                    .decode_workers(wave.interval(), wave.cols(), ready, ready);
            if workers > 1 {
                let rows = workers * wave.rows_per_segment();
                let mut dst = self
                    .native_batch
                    .as_mut()
                    .unwrap()
                    .crop_view_mut(zenpixels::PixelRect::new(
                        0,
                        0,
                        self.info.as_ref().unwrap().width,
                        rows as u32,
                    ))
                    .map_err(incremental_geometry_error)?;
                let (consumed, rows) = wave.decode(
                    &self.pending_scan,
                    &self.rst_scanner.markers,
                    self.pending_scan_pos,
                    self.current_row as usize,
                    workers,
                    &mut dst,
                    stop,
                )?;
                self.pending_scan_pos += consumed;
                self.reader.as_mut().unwrap().advance_native_wave(rows);
                let y = self.current_row;
                self.current_row += rows as u32;
                self.last_decode_workers = workers;
                return Ok(Some((y, rows as u32)));
            }
        }

        if !self.mcu_row_ready
            && let Some(ref mut reader) = self.reader
            && !reader.is_finished()
        {
            let slice = &self.pending_scan[self.pending_scan_pos..];
            if let Some(bytes) = reader.decode_mcu_row_slice(slice, self.is_eof, stop)? {
                self.pending_scan_pos += bytes;
                self.mcu_row_ready = true;
            }
        }

        if !self.mcu_row_ready {
            if let Some(ref reader) = self.reader
                && reader.is_finished()
            {
                self.is_complete = true;
            }
            return Ok(None);
        }

        let Some(reader) = self.reader.as_mut() else {
            return Ok(None);
        };

        if reader.is_finished() {
            self.is_complete = true;
            return Ok(None);
        }

        let width = reader.width() as usize;
        let format = self
            .format
            .as_ref()
            .ok_or_else(|| Error::internal("incremental decode: format missing"))?;

        if self.native_planar {
            let cols = (reader.width() as usize)
                .div_ceil(8 * reader.subsampling().h_samp_factor_luma() as usize);
            let workers = self.stream_threads.encode_workers(
                cols * self.output_dri_rows,
                cols,
                self.stream_max_threads,
                self.rst_scanner.markers.len(),
                true,
            );
            let target_rows = self.mcu_height * workers * self.output_dri_rows;
            let batch = self.native_batch.as_mut().unwrap();
            let mut filled = 0usize;
            loop {
                let rows = (reader.height() as usize - self.current_row as usize - filled)
                    .min(self.mcu_height);
                let mut dst = batch
                    .crop_view_mut(zenpixels::PixelRect::new(
                        0,
                        filled as u32,
                        reader.width(),
                        rows as u32,
                    ))
                    .map_err(incremental_geometry_error)?;
                filled += reader.write_decoded_native_strip(&mut dst)?;
                self.mcu_row_ready = false;
                if filled >= target_rows || reader.is_finished() {
                    break;
                }
                let bytes = &self.pending_scan[self.pending_scan_pos..];
                let Some(consumed) = reader.decode_mcu_row_slice(bytes, self.is_eof, stop)? else {
                    break;
                };
                self.pending_scan_pos += consumed;
            }
            let y = self.current_row;
            self.current_row += filled as u32;
            return Ok(Some((y, filled as u32)));
        }

        if direct {
            let mut rows = reader.direct_rows_before_halo();
            if rows == 0 {
                let Some(bytes) = reader.prepare_incremental_halo(
                    &self.pending_scan[self.pending_scan_pos..],
                    self.is_eof,
                    stop,
                )?
                else {
                    return Ok(None);
                };
                self.pending_scan_pos += bytes;
                rows = reader.direct_rows_before_halo();
            }
            self.pending_direct = true;
            return Ok(Some((self.current_row, rows as u32)));
        }

        let bpp = format.layout().bytes_per_pixel();
        let row_bytes = width
            .checked_mul(bpp)
            .ok_or_else(|| Error::allocation_failed(usize::MAX, "incremental JPEG row stride"))?;
        let batch_rows = self.mcu_height;
        let batch_bytes = row_bytes
            .checked_mul(batch_rows)
            .ok_or_else(|| Error::allocation_failed(usize::MAX, "incremental JPEG MCU strip"))?;

        if self.row_buf.len() < batch_bytes {
            let grow = batch_bytes - self.row_buf.len();
            let other = (self.header_buf.capacity() as u64)
                .saturating_add(self.pending_scan.capacity() as u64)
                .saturating_add(self.metadata.capacity() as u64);
            try_admit_vec_growth(
                &mut self.row_buf,
                grow,
                other,
                self.effective_max_memory,
                "incremental JPEG MCU strip",
            )?;
            self.row_buf.resize(batch_bytes, 0);
        }

        let sample = format.layout().sample();
        let order = format.layout().order();
        // Fancy h2v2 needs one future MCU's first chroma row for its final
        // output row. Render the prefix once, then resume the halo on new bytes.
        let prefix = if reader.incremental_needs_halo() {
            batch_rows - 1
        } else {
            batch_rows
        };
        if self.rendered_rows < prefix {
            let offset = self.rendered_rows * row_bytes;
            let out = ImgRefMut::new(
                &mut self.row_buf[offset..prefix * row_bytes],
                row_bytes,
                prefix - self.rendered_rows,
            );
            self.rendered_rows += read_u8_rows(reader, out, sample, order)?;
        }
        if reader.incremental_needs_halo() {
            let slice = &self.pending_scan[self.pending_scan_pos..];
            let Some(bytes) = reader.prepare_incremental_halo(slice, self.is_eof, stop)? else {
                return Ok(None);
            };
            self.pending_scan_pos += bytes;
            let offset = self.rendered_rows * row_bytes;
            let out = ImgRefMut::new(
                &mut self.row_buf[offset..batch_bytes],
                row_bytes,
                batch_rows - self.rendered_rows,
            );
            self.rendered_rows += read_u8_rows(reader, out, sample, order)?;
        }
        let count = self.rendered_rows;
        self.rendered_rows = 0;

        self.mcu_row_ready = false;

        if count == 0 {
            self.is_complete = true;
            return Ok(None);
        }

        if self.pending_scan_pos >= self.pending_scan.len() {
            self.rst_scanner.discard_prefix(self.pending_scan_pos);
            self.pending_scan.clear();
            self.pending_scan_pos = 0;
        } else if self.pending_scan_pos > 32768 {
            self.rst_scanner.discard_prefix(self.pending_scan_pos);
            self.pending_scan.drain(..self.pending_scan_pos);
            self.pending_scan_pos = 0;
        }

        let y = self.current_row;
        self.current_row += count as u32;

        if reader.is_finished() {
            self.is_complete = true;
        }

        Ok(Some((y, count as u32)))
    }
}

impl IncrementalDecode for JpegIncrementalDecoder {
    type Error = At<CodecError>;
    fn requested(&self) -> &[InputRequest] {
        &self.request
    }
    fn info(&self) -> Option<&ImageInfo> {
        self.info.as_ref()
    }
    fn output_pixel_format(&self) -> Option<PixelFormat> {
        self.format.clone()
    }
    fn step(
        &mut self,
        input: Input<'_>,
        sink: &mut dyn DecodeRowSink,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Progress, StepError<Self::Error>> {
        if self.failed {
            return Err(StepError::Finished);
        }
        if let Some(done) = self.done.clone() {
            return Ok(Progress::new(0, Event::Done(done)));
        }
        self.failed = true; // Poison before native or sink code can unwind.
        let result = self.step_inner(input, sink, pulse);
        if result.is_ok() {
            self.failed = false;
        }
        if result.is_err() {
            self.failed = true;
            self.reader = None;
            self.native_batch = None;
            #[cfg(feature = "parallel")]
            {
                self.native_wave = None;
            }
            self.native_charge = 0;
            self.rst_scanner = Default::default();
            self.buffered_output = None;
            self.metadata = crate::container::marker::MetadataCapture::new();
            self.header_buf = Vec::new();
            self.pending_scan = Vec::new();
            self.row_buf = Vec::new();
        }
        result
    }
}

impl JpegIncrementalDecoder {
    fn check(&self, pulse: Option<&dyn Pulse>) -> Result<(), StepError<At<CodecError>>> {
        if let Some(owned) = &self.stop {
            owned.check().map_err(StepError::Cancelled)?;
        }
        if let Some(pulse) = pulse {
            pulse.check().map_err(StepError::Cancelled)?;
        }
        Ok(())
    }

    fn next_accept_len(&self, available: usize) -> usize {
        let mut cap = available.min(if self.native_planar && self.stream_max_threads > 1 {
            262144
        } else {
            4096
        });
        if let Some(max_in) = self.limits.max_input_bytes {
            // Allow at most remaining + 1 so exceeding max_input_bytes triggers
            // the typed InputSize limit error without copying an unbounded chunk.
            let remaining = max_in.saturating_sub(self.total_input_bytes);
            let allowed = remaining.saturating_add(1).min(cap as u64) as usize;
            cap = allowed;
        }
        cap
    }

    fn step_inner(
        &mut self,
        input: Input<'_>,
        sink: &mut dyn DecodeRowSink,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Progress, StepError<At<CodecError>>> {
        self.check(pulse)?;
        let owned = self.stop.clone();
        let combined = CombinedStop {
            owned: owned.as_ref(),
            call: pulse,
        };
        let mut consumed = 0usize;

        // Buffered whole-file strip delivery directly from `buffered_output` (zero second copy).
        if self.buffered_output.is_none() && self.pending_rows == 0 && !self.is_complete {
            if !self.buffered_whole_file
                && let Some((y, h)) = self
                    .pull_streaming_batch(&combined, sink.prefers_direct_write())
                    .map_err(native_step_error)?
            {
                self.pending_y = y;
                self.pending_rows = h;
                self.pending_offset_rows = 0;
            }
            if self.buffered_output.is_none() && self.pending_rows == 0 && !self.is_complete {
                if input.offset != self.total_input_bytes {
                    return Ok(Progress::new(0, Event::Need));
                }
                let accepted = self.next_accept_len(input.bytes.len());
                let eof = input.total_len == Some(input.offset + accepted as u64);
                self.push_chunk(&input.bytes[..accepted], eof, &combined, sink)?;
                consumed = accepted;
                self.request = [InputRequest::AtLeast {
                    offset: self.total_input_bytes,
                    min_len: 1,
                }];
                if !self.buffered_whole_file
                    && let Some((y, h)) = self
                        .pull_streaming_batch(&combined, sink.prefers_direct_write())
                        .map_err(native_step_error)?
                {
                    self.pending_y = y;
                    self.pending_rows = h;
                    self.pending_offset_rows = 0;
                }
                if eof
                    && self.buffered_output.is_none()
                    && self.pending_rows == 0
                    && !self.is_complete
                {
                    return Err(StepError::Codec(
                        Error::internal("native input resumption made no progress at EOF").into(),
                    ));
                }
            }
        }
        self.check(pulse)?;

        // Direct strip delivery from buffered whole-file `PixelBuf`.
        if let Some(ref buf) = self.buffered_output {
            let view = buf.as_view();
            let width = view.width();
            let height = view.height();
            let format = view.format().clone();
            if !self.begun {
                sink.begin(width, height, format.clone())
                    .map_err(StepError::Sink)?;
                self.begun = true;
                self.check(pulse)?;
            }
            let remaining = height.saturating_sub(self.buffered_y);
            if remaining > 0 {
                let rows = remaining.min(sink.max_buffer_rows().get());
                let y = self.buffered_y;
                let rows_view = view
                    .sub_rows(y, rows)
                    .map_err(incremental_step_geometry_error)?;
                sink.push_rows(BatchMeta::final_rows(y), rows_view)
                    .map_err(StepError::Sink)?;
                self.check(pulse)?;
                self.buffered_y += rows;
                if self.buffered_y >= height {
                    self.buffered_output = None;
                    self.is_complete = true;
                }
                return Ok(Progress::new(
                    consumed,
                    Event::Rows {
                        meta: BatchMeta::final_rows(y),
                        rows,
                    },
                ));
            }
            self.buffered_output = None;
            self.is_complete = true;
        }

        // Streaming MCU-row strip delivery from `self.row_buf`.
        if self.pending_rows > 0 {
            let info = self.info.as_ref().unwrap();
            let width = info.width;
            let format = self.format.as_ref().unwrap().clone();
            debug_assert!(self.begun, "streaming rows require deferred admission");
            let rows = self.pending_rows.min(sink.max_buffer_rows().get());
            if self.pending_direct {
                let row_bytes = width as usize * format.layout().bytes_per_pixel();
                let mut dst = sink
                    .provide_next_buffer(
                        zencodec::decode::RowStrip::new(self.pending_y, width, rows),
                        &format,
                    )
                    .map_err(StepError::Sink)?;
                if dst.width() != width || dst.height() != rows || dst.format() != &format {
                    return Err(native_step_error(
                        Error::invalid_state("sink direct buffer disagrees with request").into(),
                    ));
                }
                let mut count = 0usize;
                for mut band in dst.bands_mut() {
                    let band_rows = band.height() as usize;
                    let stride = band.stride_bytes();
                    let dst_bytes = band.as_bytes_mut();
                    let out = ImgRefMut::new_stride(dst_bytes, row_bytes, band_rows, stride);
                    count += read_u8_rows(
                        self.reader.as_mut().unwrap(),
                        out,
                        format.layout().sample(),
                        format.layout().order(),
                    )
                    .map_err(native_step_error_from)?;
                }
                check_direct_row_count(count, rows)?;
                self.current_row += rows;
                self.pending_y += rows;
                self.pending_rows -= rows;
                if self.pending_rows == 0 {
                    self.pending_direct = false;
                    self.mcu_row_ready = false;
                }
                self.check(pulse)?;
                if self.pending_scan_pos > 0 {
                    self.rst_scanner.discard_prefix(self.pending_scan_pos);
                    self.pending_scan.drain(..self.pending_scan_pos);
                    self.pending_scan_pos = 0;
                }
                return Ok(Progress::new(
                    consumed,
                    Event::Rows {
                        meta: BatchMeta::final_rows(self.pending_y - rows),
                        rows,
                    },
                ));
            }
            let stride = width as usize * format.layout().bytes_per_pixel();
            let start = self.pending_offset_rows * stride;
            if self.native_planar {
                if self.pending_rows != rows {
                    return Err(StepError::Codec(
                        Error::unsupported_feature(
                            "sink native strip limit is smaller than MCU batch",
                        )
                        .into(),
                    ));
                }
                let planes = self
                    .native_batch
                    .as_ref()
                    .unwrap()
                    .as_view()
                    .sub_rows(0, rows)
                    .map_err(incremental_step_geometry_error)?;
                let strip = zenpixels::Strip::Planar(planes);
                sink.push_strip(BatchMeta::final_rows(self.pending_y), strip)
                    .map_err(StepError::Sink)?;
            } else {
                let view =
                    zenpixels::PixelView::new(&self.row_buf[start..], width, rows, stride, &format)
                        .map_err(incremental_step_geometry_error)?;
                sink.push_rows(BatchMeta::final_rows(self.pending_y), view)
                    .map_err(StepError::Sink)?;
            }
            if self.native_planar && self.pending_scan_pos > 0 {
                self.rst_scanner.discard_prefix(self.pending_scan_pos);
                self.pending_scan.drain(..self.pending_scan_pos);
                self.pending_scan_pos = 0;
            }
            self.check(pulse)?;
            let y = self.pending_y;
            self.pending_y += rows;
            self.pending_rows -= rows;
            self.pending_offset_rows += rows as usize;
            return Ok(Progress::new(
                consumed,
                Event::Rows {
                    meta: BatchMeta::final_rows(y),
                    rows,
                },
            ));
        }

        if self.is_complete {
            if !self.buffered_whole_file {
                if !self.metadata.done() && !self.is_eof {
                    if consumed == 0 && input.offset == self.total_input_bytes {
                        let accepted = self.next_accept_len(input.bytes.len());
                        self.limits
                            .check_input_size(self.total_input_bytes + accepted as u64)
                            .map_err(|e| StepError::Codec(Error::from(e).into()))?;
                        if self.native_planar && self.rst_scanner.entropy_end.is_none() {
                            let other = self.retained_except_scan();
                            try_admit_vec_growth(
                                &mut self.pending_scan,
                                accepted,
                                other,
                                self.effective_max_memory,
                                "incremental JPEG final scan",
                            )
                            .map_err(native_step_error)?;
                            self.pending_scan
                                .extend_from_slice(&input.bytes[..accepted]);
                            self.update_restart_scan().map_err(native_step_error)?;
                        }
                        let other = self.retained_except_metadata();
                        self.metadata
                            .push_bounded(
                                &input.bytes[..accepted],
                                other,
                                self.effective_max_memory,
                            )
                            .map_err(|e| StepError::Codec(e.into()))?;
                        self.total_input_bytes += accepted as u64;
                        consumed = accepted;
                        self.is_eof = input.total_len == Some(self.total_input_bytes);
                        self.request = [InputRequest::at_least(self.total_input_bytes, 1)];
                    }
                    if !self.metadata.done() && !self.is_eof {
                        return Ok(Progress::need(consumed));
                    }
                }
                if !self.metadata.done() {
                    return Err(native_step_error(
                        Error::truncated_data("deferred JPEG color requires primary EOI").into(),
                    ));
                }
                {
                    let meta_cfg = build_decode_config(
                        &self.config.inner,
                        &self.limits,
                        self.crop_hint,
                        self.orientation,
                        self.policy.as_ref(),
                    );
                    let full = meta_cfg
                        .read_full_info_preserving(
                            self.metadata.bytes(),
                            &super::decode::metadata_preserve(self.policy.as_ref()),
                            &combined,
                        )
                        .map_err(|e| native_step_error(e.into()))?;
                    let info = to_image_info(&full);
                    if self.native_planar {
                        super::info::validate_native_carriers(
                            self.metadata.bytes(),
                            &info,
                            true,
                            &combined,
                        )
                        .map_err(|e| native_step_error(e.into()))?;
                    }
                    self.format = Some(
                        decode_descriptor(&self.preferred, &full, self.config.cmyk_handling())
                            .map_err(native_step_error_from)?,
                    );
                    self.info = Some(info);
                }
            }
            self.check(pulse)?;
            let info = self.info.as_ref().unwrap();
            let format = self.format.as_ref().unwrap().clone();
            let done = zencodec::decode::OutputInfo::full_decode(info.width, info.height, format)
                .with_orientation_applied(self.orientation_applied);
            if self.buffered_whole_file {
                sink.finish().map_err(StepError::Sink)?;
            } else {
                sink.finish_deferred_color(&done, info)
                    .map_err(StepError::Sink)?;
            }
            self.check(pulse)?;
            self.done = Some(done.clone());
            return Ok(Progress::new(consumed, Event::Done(done)));
        }
        Ok(Progress::need(consumed))
    }
}

struct CombinedStop<'a> {
    owned: Option<&'a zencodec::SharedPulse>,
    call: Option<&'a dyn Pulse>,
}

impl enough::Stop for CombinedStop<'_> {
    fn check(&self) -> Result<(), enough::StopReason> {
        if let Some(owned) = self.owned {
            owned.check()?;
        }
        if let Some(call) = self.call {
            call.check()?;
        }
        Ok(())
    }

    fn may_stop(&self) -> bool {
        self.owned.is_some_and(|o| o.may_stop()) || self.call.is_some_and(|c| c.may_stop())
    }
}

fn native_step_error(error: At<CodecError>) -> StepError<At<CodecError>> {
    use zencodec::CodecErrorExt;
    if let Some(zencodec::ErrorCategory::Stopped(reason)) = error.error_category() {
        StepError::Cancelled(reason)
    } else {
        StepError::Codec(error)
    }
}

fn native_step_error_from<E: Into<Error>>(error: E) -> StepError<At<CodecError>> {
    native_step_error(error.into().into())
}

fn incremental_geometry_error<E>(_: E) -> At<CodecError> {
    Error::internal("incremental strip geometry").into()
}

fn incremental_step_geometry_error<E>(err: E) -> StepError<At<CodecError>> {
    native_step_error(incremental_geometry_error(err))
}

fn check_effective_max_pixels(pixels: u64, limit: u64) -> Result<(), StepError<At<CodecError>>> {
    if pixels > limit {
        return Err(native_step_error(
            Error::resource_limit_exceeded(zencodec::errors::LimitKind::Pixels, pixels, limit)
                .into(),
        ));
    }
    Ok(())
}

fn check_direct_row_count(count: usize, expected: u32) -> Result<(), StepError<At<CodecError>>> {
    if count != expected as usize {
        return Err(native_step_error(
            Error::internal("short direct strip reconstruction").into(),
        ));
    }
    Ok(())
}

fn read_u8_rows(
    reader: &mut ScanlineReader<'_>,
    out: ImgRefMut<'_, u8>,
    sample: SampleType,
    order: ChannelOrder,
) -> Result<usize, Error> {
    match (sample, order) {
        (SampleType::U8, ChannelOrder::Gray) => reader.read_rows_gray8(out),
        (SampleType::U8, ChannelOrder::Rgb) => reader.read_rows_rgb8(out),
        (SampleType::U8, ChannelOrder::Rgba) => reader.read_rows_rgba8(out),
        (SampleType::U8, ChannelOrder::Rgbx) => reader.read_rows_rgbx8(out),
        (SampleType::U8, ChannelOrder::Bgra) => reader.read_rows_bgra8(out),
        (SampleType::U8, ChannelOrder::Bgrx) => reader.read_rows_bgrx8(out),
        _ => Err(Error::from(zencodec::UnsupportedOperation::PixelFormat)),
    }
}

#[cfg(all(test, feature = "parallel"))]
mod audit_memory_tests {
    use super::*;
    use crate::encoder::{ChromaSubsampling, EncoderConfig, HuffmanStrategy, PixelLayout};
    use zencodec::decode::{DecodeJob, DecoderConfig};
    use zencodec::errors::{ErrorCategory, LimitKind, ResourceError};
    struct Discard;
    impl DecodeRowSink for Discard {
        fn begin_deferred_color(
            &mut self,
            _: u32,
            _: u32,
            delivery: DeferredColorDelivery,
            _: PixelFormat,
            _: &ImageInfo,
        ) -> Result<bool, zencodec::decode::SinkError> {
            Ok(delivery == DeferredColorDelivery::NativePlanar)
        }

        fn finish_deferred_color(
            &mut self,
            _: &zencodec::decode::OutputInfo,
            _: &ImageInfo,
        ) -> Result<(), zencodec::decode::SinkError> {
            Ok(())
        }

        fn provide_next_buffer(
            &mut self,
            _: zencodec::decode::RowStrip,
            _: &PixelFormat,
        ) -> Result<zenpixels::PixelViewMut<'_>, zencodec::decode::SinkError> {
            panic!("native lending only");
        }
        fn push_strip(
            &mut self,
            _: BatchMeta,
            _: zenpixels::Strip<'_>,
        ) -> Result<(), zencodec::decode::SinkError> {
            Ok(())
        }
    }
    fn fixture() -> (Vec<u8>, u64, usize) {
        let rgb: Vec<_> = (0..16 * 64 * 3)
            .map(|i| ((i * 73 + i / 11 * 19) % 256) as u8)
            .collect();
        let bytes = EncoderConfig::ycbcr(90.0, ChromaSubsampling::Quarter)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .restart_mcu_rows_exact(1)
            .encode_bytes(&rgb, 16, 64, PixelLayout::Rgb8Srgb)
            .unwrap();
        let mut parser = JpegParser::with_strictness(
            &bytes,
            u64::MAX,
            u64::MAX,
            None,
            crate::decode::Strictness::Balanced,
            zencodec::resources::AllocPreference::Fallible,
        )
        .unwrap();
        parser.read_header().unwrap();
        let scan = parser.into_scan_data(false).unwrap();
        let charge = native_working_charge(&scan, 48, 3);
        let offset = scan.scan_data_start;
        (bytes, charge, offset)
    }
    #[test]
    fn native_working_budget_refuses_before_admission_and_allows_a_complete_frame() {
        let (input, charge, _) = fixture();
        let start = |budget| {
            let mut cfg = JpegDecoderConfig::new();
            *cfg.inner_mut() = cfg.inner().clone().num_threads(1);
            cfg.job()
                .with_limits(ResourceLimits::none().with_max_memory(budget))
                .with_orientation(zencodec::OrientationHint::Preserve)
                .into_incremental_decoder(&[])
                .unwrap()
                .with_native_planar()
                .unwrap()
                .with_stream_threads(
                    crate::streaming::StreamThreadConfig::new(3)
                        .with_single_thread_bytes_per_sec(100.0),
                )
                .unwrap()
        };

        let mut refused = start(charge - 1);
        let mut sink = Discard;
        let error = refused
            .step(
                Input::new(0, &input).with_total_len(input.len() as u64),
                &mut sink,
                None,
            )
            .unwrap_err();
        let StepError::Codec(error) = error else {
            panic!("expected a codec memory limit")
        };
        assert_eq!(
            error.error().category(),
            ErrorCategory::Resource(ResourceError::Limits(LimitKind::Memory))
        );
        assert!(!refused.begun);

        let mut decoder = start(charge + 4 * input.len() as u64 + 8192);
        let mut pos = 0;
        let mut decoded_rows = 0;
        assert_eq!(decoder.ready_restart_segments(), 0);
        for _ in 0..input.len() + 16 {
            let progress = decoder
                .step(
                    Input::new(pos as u64, &input[pos..]).with_total_len(input.len() as u64),
                    &mut sink,
                    None,
                )
                .unwrap();
            pos += progress.consumed;
            match progress.event {
                Event::Rows { rows, .. } => decoded_rows += rows,
                Event::Done(info) => {
                    assert_eq!((info.width, info.height, decoded_rows), (16, 64, 64));
                    assert_eq!(pos, input.len());
                    return;
                }
                _ => {}
            }
        }
        panic!("admitted native frame failed to complete within the input bound");
    }

    #[test]
    fn audit_native_charge_survives_scan_and_metadata_growth() {
        let (input, charge, offset) = fixture();
        let marks = crate::decode::rst_scan::scan_rst_markers(&input[offset..], 0).markers;
        let prefix = offset + marks[1].offset + 2;
        for metadata in [false, true] {
            let max = charge + 4 * input.len() as u64 + 8192;
            let mut cfg = JpegDecoderConfig::new();
            *cfg.inner_mut() = cfg.inner().clone().num_threads(1);
            let mut d = cfg
                .job()
                .with_limits(ResourceLimits::none().with_max_memory(max))
                .with_orientation(zencodec::OrientationHint::Preserve)
                .into_incremental_decoder(&[])
                .unwrap()
                .with_native_planar()
                .unwrap()
                .with_stream_threads(
                    crate::streaming::StreamThreadConfig::new(3)
                        .with_single_thread_bytes_per_sec(100.0),
                )
                .unwrap();
            d.observe_arrival(prefix, core::time::Duration::from_millis(1));
            let mut sink = Discard;
            let mut pos = 0;
            let mut parallel = false;
            // A complete pair of RST segments must run before testing later growth.
            loop {
                let p = d
                    .step(Input::new(pos as u64, &input[pos..prefix]), &mut sink, None)
                    .unwrap();
                pos += p.consumed;
                parallel |= d.last_decode_workers() > 1;
                if pos == prefix && matches!(p.event, Event::Need) {
                    break;
                }
            }
            assert!(parallel);
            assert_eq!(d.native_charge, charge);
            let retained = d.retained_except_header() + d.header_buf.capacity() as u64;
            assert!(retained <= max);
            let error = if metadata {
                let mut app = vec![255, 225, 255, 255];
                app.resize(65537, 7);
                let other = d.retained_except_metadata();
                d.metadata
                    .push_bounded(&app, other, max)
                    .map_err(|e| At::<CodecError>::from(e))
                    .unwrap_err()
            } else {
                let junk = vec![0; 65536];
                let other = d.retained_except_scan();
                try_admit_vec_growth(&mut d.pending_scan, junk.len(), other, max, "audit scan")
                    .unwrap_err()
            };
            assert_eq!(
                error.error().category(),
                ErrorCategory::Resource(ResourceError::Limits(LimitKind::Memory))
            );
            assert!(d.retained_except_header() + d.header_buf.capacity() as u64 <= max);
        }
    }
}

#[cfg(test)]
mod native_admission_tests {
    use super::*;
    use zencodec::decode::{DecodeJob, DecoderConfig};

    #[test]
    fn native_multiscan_refuses_before_whole_file_fallback() {
        let bytes = include_bytes!("../../tests/testdata/non_interleaved/ni420_88x54.jpg");
        let mut decoder = JpegDecoderConfig::new()
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[])
            .unwrap()
            .with_native_planar()
            .unwrap();
        decoder.header_buf.extend_from_slice(bytes);
        let error = decoder
            .try_parse_header(true, &enough::Unstoppable, |_, _, _, _, _| {
                panic!("invalid scan must refuse before admission")
            })
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("requires an interleaved color scan")
        );
        assert!(!decoder.buffered_whole_file);
        assert!(!decoder.header_parsed);
        assert!(!decoder.begun);
        assert!(decoder.buffered_output.is_none());
        assert!(decoder.native_batch.is_none());
        assert_eq!(decoder.native_charge, 0);
    }
}

#[cfg(test)]
mod native_byte_schedule_tests {
    use super::*;
    use crate::container::{MarkerKind, marker};
    use crate::encode::exif::Exif;
    use crate::encoder::{EncoderConfig, HuffmanStrategy, PixelLayout};
    use zencodec::decode::{DecodeJob, DecoderConfig, OutputInfo, RowStrip, SinkError};
    use zenpixels::{PixelViewMut, PlaneRole, Strip};

    #[derive(Default)]
    struct GraySink {
        pixels: Vec<u8>,
        admitted: bool,
        finished: Option<(OutputInfo, ImageInfo)>,
    }

    impl DecodeRowSink for GraySink {
        fn begin_deferred_color(
            &mut self,
            width: u32,
            _: u32,
            delivery: DeferredColorDelivery,
            _: PixelFormat,
            _: &ImageInfo,
        ) -> Result<bool, SinkError> {
            assert!(!self.admitted);
            assert_eq!(width, 8);
            assert_eq!(delivery, DeferredColorDelivery::NativePlanar);
            self.admitted = true;
            Ok(true)
        }

        fn provide_next_buffer(
            &mut self,
            _: RowStrip,
            _: &PixelFormat,
        ) -> Result<PixelViewMut<'_>, SinkError> {
            panic!("expected only native strips")
        }

        fn push_strip(&mut self, meta: BatchMeta, strip: Strip<'_>) -> Result<(), SinkError> {
            assert!(self.admitted && self.finished.is_none());
            assert_eq!(meta.y as usize * 8, self.pixels.len());
            let planes = strip.into_planar_view().ok_or("expected planar strip")?;
            assert_eq!(planes.width(), 8);
            assert_eq!(planes.planes().len(), 1);
            let luma = planes.plane_by_role(PlaneRole::Y).unwrap();
            for row in 0..luma.height() {
                self.pixels.extend_from_slice(luma.row(row));
            }
            Ok(())
        }

        fn finish_deferred_color(
            &mut self,
            info: &OutputInfo,
            image: &ImageInfo,
        ) -> Result<(), SinkError> {
            assert!(self.finished.is_none());
            self.finished = Some((info.clone(), image.clone()));
            Ok(())
        }
    }

    #[test]
    fn native_gray_rows_can_finish_before_split_eoi() {
        let height = 40;
        let mut cfg = JpegDecoderConfig::new();
        *cfg.inner_mut() = cfg.inner().clone().num_threads(1);
        let exif = Exif::build()
            .copyright("native byte schedule")
            .to_bytes()
            .unwrap();
        let mut encoder = EncoderConfig::grayscale(90.0)
            .progressive(false)
            .huffman(HuffmanStrategy::Fixed)
            .request()
            .exif(Exif::raw(exif.clone()))
            .encode_from_bytes(8, height, PixelLayout::Gray8Srgb)
            .unwrap();
        encoder
            .push_packed(&[128; 8 * 40], enough::Unstoppable)
            .unwrap();
        let input = encoder.finish().unwrap();
        let entropy_end = input.strip_suffix(&[0xff, 0xd9]).unwrap().len();
        let sos = marker::iter(&input)
            .find(|m| m.kind == MarkerKind::Sos)
            .unwrap();
        let scan_start = sos.offset + 4 + sos.payload.len();
        let mut bytes = input[..entropy_end].to_vec();
        bytes.extend_from_slice(&[0xff, 0xff, 0xd9]);
        let one_shot = JpegDecoderConfig::decode(&cfg, &bytes).unwrap();
        assert_eq!(
            one_shot.info().embedded_metadata.exif.as_deref(),
            Some(exif.as_slice())
        );
        let mut oracle = jpeg_decoder::Decoder::new(bytes.as_slice());
        let expected = oracle.decode().unwrap();
        assert_eq!(one_shot.pixels().as_contiguous_bytes().unwrap(), expected);
        let mut decoder = cfg
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[])
            .unwrap()
            .with_native_planar()
            .unwrap();
        let mut sink = GraySink::default();
        assert_eq!(entropy_end - scan_start, 4);
        let mut pos = 0;
        let mut step = |end: usize, decoder: &mut JpegIncrementalDecoder, sink: &mut GraySink| {
            let before = decoder.pending_scan.len();
            let mut input = Input::new(pos as u64, &bytes[pos..end]);
            if end == bytes.len() {
                input = input.with_total_len(bytes.len() as u64);
            }
            let progress = decoder.step(input, sink, None).unwrap();
            let next = pos + progress.consumed;
            assert!(next <= end);
            let appended = next.max(scan_start) - pos.max(scan_start);
            pos = next;
            let drained = before + appended - decoder.pending_scan.len();
            (progress, drained)
        };

        let (header, drained) = step(scan_start, &mut decoder, &mut sink);
        assert_eq!((header.consumed, drained), (scan_start, 0));
        assert!(matches!(header.event, Event::Need));
        let (prefix, drained) = step(entropy_end - 1, &mut decoder, &mut sink);
        assert_eq!((prefix.consumed, drained), (3, 0));
        assert!(matches!(prefix.event, Event::Need));
        assert!(sink.pixels.is_empty());

        // The final entropy byte fills the reservoir. Subsequent stripes
        // require neither additional input nor any scan-buffer compaction.
        for y in (0..height).step_by(8) {
            let (progress, drained) = step(entropy_end, &mut decoder, &mut sink);
            assert_eq!(
                (progress.consumed, drained),
                if y == 0 { (1, 4) } else { (0, 0) }
            );
            assert!(matches!(progress.event, Event::Rows { meta, rows: 8 } if meta.y == y));
            assert!(decoder.rst_scanner.entropy_end.is_none());
            assert!(!decoder.metadata.done() && sink.finished.is_none());
        }
        assert_eq!(sink.pixels, expected);
        let (need, drained) = step(entropy_end, &mut decoder, &mut sink);
        assert_eq!((need.consumed, drained), (0, 0));
        assert!(matches!(need.event, Event::Need));
        assert!(decoder.is_complete);

        // Send the extra FF, marker FF and EOI code as three arrivals.
        for end in [entropy_end + 1, entropy_end + 2] {
            let (progress, drained) = step(end, &mut decoder, &mut sink);
            assert_eq!((progress.consumed, drained), (1, 0));
            assert!(matches!(progress.event, Event::Need));
            assert!(decoder.rst_scanner.entropy_end.is_none());
            assert!(!decoder.metadata.done() && sink.finished.is_none());
        }
        let (last, drained) = step(bytes.len(), &mut decoder, &mut sink);
        assert_eq!((last.consumed, drained), (1, 0));
        assert_eq!(pos, bytes.len());
        assert!(decoder.rst_scanner.entropy_end.is_some() && decoder.metadata.done());
        let Event::Done(info) = last.event else {
            panic!("EOI must complete deferred delivery");
        };
        let (final_info, image) = sink.finished.unwrap();
        assert_eq!(info, final_info);
        assert_eq!((info.width, info.height), (8, height));
        assert_eq!(&info.native_format, one_shot.pixels().format());
        assert_eq!(&image, one_shot.info());
        assert_eq!(sink.pixels, expected);
    }

    #[test]
    fn incremental_pixel_limit_non_halo_direct_and_error_helpers() {
        use crate::decode::Decoder;
        use crate::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout};

        // 4:4:4 baseline JPEG: no chroma halo needed on direct incremental decode.
        let src = vec![110u8; 16 * 16 * 3];
        let jpeg = EncoderConfig::ycbcr(85.0, ChromaSubsampling::None)
            .progressive(false)
            .encode_bytes(&src, 16, 16, PixelLayout::Rgb8Srgb)
            .unwrap();

        struct DirectRgbSink {
            buf: Vec<u8>,
            width: u32,
            height: u32,
            format: Option<PixelFormat>,
        }
        impl DecodeRowSink for DirectRgbSink {
            fn begin_deferred_color(
                &mut self,
                width: u32,
                height: u32,
                delivery: DeferredColorDelivery,
                format: PixelFormat,
                _: &ImageInfo,
            ) -> Result<bool, zencodec::decode::SinkError> {
                if delivery != DeferredColorDelivery::Packed {
                    return Ok(false);
                }
                self.width = width;
                self.height = height;
                self.buf =
                    vec![0u8; width as usize * height as usize * format.layout().bytes_per_pixel()];
                self.format = Some(format);
                Ok(true)
            }
            fn provide_next_buffer(
                &mut self,
                strip: zencodec::decode::RowStrip,
                _format: &PixelFormat,
            ) -> Result<zenpixels::PixelViewMut<'_>, zencodec::decode::SinkError> {
                let format = self.format.as_ref().unwrap();
                let stride = self.width as usize * format.layout().bytes_per_pixel();
                let start = strip.y as usize * stride;
                let len = strip.height as usize * stride;
                zenpixels::PixelViewMut::new(
                    &mut self.buf[start..start + len],
                    strip.width,
                    strip.height,
                    stride,
                    format,
                )
                .map_err(zencodec::decode::SinkError::from)
            }
            fn finish_deferred_color(
                &mut self,
                _: &zencodec::decode::OutputInfo,
                _: &ImageInfo,
            ) -> Result<(), zencodec::decode::SinkError> {
                Ok(())
            }
        }

        // 1. Config max_pixels triggers effective_max_pixels guard before admission.
        let mut limited_cfg = JpegDecoderConfig::new();
        *limited_cfg.inner_mut() = limited_cfg.inner().clone().max_pixels(16);
        let mut limited_dec = limited_cfg
            .job()
            .into_incremental_decoder(&[PixelFormat::RGB8_SRGB])
            .unwrap();
        let mut sink = DirectRgbSink {
            buf: Vec::new(),
            width: 0,
            height: 0,
            format: None,
        };
        let err = limited_dec
            .step(
                Input::new(0, &jpeg).with_total_len(jpeg.len() as u64),
                &mut sink,
                None,
            )
            .unwrap_err();
        assert!(matches!(err, StepError::Codec(_)), "{err:?}");

        // 2. Non-halo 4:4:4 direct incremental decode completes without halo lookahead.
        let mut direct_dec = JpegDecoderConfig::new()
            .job()
            .into_incremental_decoder(&[PixelFormat::RGB8_SRGB])
            .unwrap();
        let mut pos = 0;
        let mut done = false;
        while !done {
            let progress = direct_dec
                .step(
                    Input::new(pos as u64, &jpeg[pos..]).with_total_len(jpeg.len() as u64),
                    &mut sink,
                    None,
                )
                .unwrap();
            pos += progress.consumed;
            if matches!(progress.event, Event::Done(_)) {
                done = true;
            }
        }
        assert_eq!(sink.buf.len(), 16 * 16 * 3);

        // 3. Pixel-limit helper, direct row-count mismatch, error helpers, and read_u8_rows unsupported arm.
        assert!(check_effective_max_pixels(16, 16).is_ok());
        assert!(check_effective_max_pixels(17, 16).is_err());
        assert!(check_direct_row_count(8, 8).is_ok());
        assert!(check_direct_row_count(7, 8).is_err());
        let _ = native_step_error_from(Error::internal("test"));
        let pixel_err =
            zenpixels::PixelView::new(&[] as &[u8], 1, 1, 3, &PixelFormat::RGB8_SRGB).unwrap_err();
        let _ = incremental_step_geometry_error(pixel_err);
        let mut reader = Decoder::new().scanline_reader(&jpeg).unwrap();
        let mut row_buf = vec![0u8; 16 * 3];
        let out = ImgRefMut::new(&mut row_buf, 16 * 3, 1);
        assert!(read_u8_rows(&mut reader, out, SampleType::F32, ChannelOrder::Rgb).is_err());
    }
}
