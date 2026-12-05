//! zencodec incremental decode impl: `JpegIncrementalDecoder`.

use alloc::borrow::Cow;
use alloc::vec::Vec;

use enough::Stop;
use imgref::ImgRefMut;
use whereat::At;
use zencodec::Pulse;
use zencodec::decode::{
    BatchMeta, DecodeRowSink, Event, IncrementalDecode, Input, InputRequest, Progress, StepError,
};
use zencodec::{CodecError, ImageInfo, ResourceLimits};
use zenpixels::{ChannelOrder, PixelBuf, PixelFormat, SampleType};

use crate::decode::parser::JpegParser;
use crate::decode::{DeblockMode, DecodeConfig, OutputTarget, ScanlineReader};
use crate::error::Error;

use super::decode::{JpegDecoderConfig, build_decode_config, will_auto_orient};
use super::info::{decode_descriptor, to_image_info};

/// Incremental JPEG decoder implementing [`zencodec::decode::IncrementalDecode`].
///
/// Accepts compressed input bytes in arbitrary chunks without performing any I/O,
/// decoding and yielding scanlines/batches as soon as sufficient data has been pushed.
///
/// Interleaved 8-bit sequential (baseline) YCbCr/Grayscale JPEGs stream MCU row by MCU row
/// directly from incoming chunks with preserved orientation and standard 8-bit output.
/// [`ChromaUpsampling::Triangle`] retains one MCU row of chroma lookahead.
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
    /// Sink `begin` has a logical packed descriptor, not native subsampling:
    /// preconfigure matching encode sampling or start lazily at the first strip.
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
    /// `max_threads` is 1..=64; `output_dri_rows` is 1..=8 MCU rows and should
    /// match the downstream encoder's `restart_mcu_rows_exact` cadence. This
    /// method configures decoder batching, not the separate encoder: use fixed
    /// sequential Huffman tables and `JpegRowEncoder::push_planar_batch` there.
    /// `single_thread_bytes_per_sec` is measured compressed-input JPEG bytes/sec,
    /// excluding HTTP framing and decoded RGB bytes. Calibrate locally; values
    /// around 15_000_000.0..50_000_000.0 illustrate the intended unit/scale,
    /// not a throughput promise. Nonpositive/nonfinite values disable rate-driven
    /// scaling conservatively; ready backlog can still select multiple workers.
    pub fn with_stream_threads(
        mut self,
        max_threads: usize,
        single_thread_bytes_per_sec: f64,
        output_dri_rows: usize,
    ) -> Result<Self, At<CodecError>> {
        if self.total_input_bytes != 0
            || !(1..=64).contains(&max_threads)
            || !(1..=8).contains(&output_dri_rows)
        {
            return Err(Error::unsupported_feature(
                "stream thread/batch bound invalid or input already accepted",
            )
            .into());
        }
        self.stream_threads =
            crate::streaming::AdaptiveStreamThreads::new(max_threads, single_thread_bytes_per_sec);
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
    fn try_parse_header(&mut self, is_eof: bool) -> Result<bool, At<CodecError>> {
        let mut parser = match JpegParser::with_strictness(
            &self.header_buf,
            self.effective_max_pixels,
            self.effective_max_memory,
            None,
            self.config.inner.strictness,
            self.config.inner.alloc_pref,
        ) {
            Ok(p) => p,
            Err(e) if !is_eof && (self.header_buf.len() < 2 || e.is_truncated()) => {
                return Ok(false);
            }
            Err(e) => return Err(e.into()),
        };

        match parser.read_header() {
            Ok(()) => {
                let header = parser.info();
                self.limits
                    .check_dimensions(header.dimensions.width, header.dimensions.height)
                    .map_err(Error::from)?;
                let pixels = u64::from(header.dimensions.width)
                    .saturating_mul(u64::from(header.dimensions.height));
                if pixels > self.effective_max_pixels {
                    return Err(Error::resource_limit_exceeded(
                        zencodec::errors::LimitKind::Pixels,
                        pixels,
                        self.effective_max_pixels,
                    )
                    .into());
                }
                let info = to_image_info(&header);
                let format = decode_descriptor(
                    &self.preferred,
                    &header,
                    self.config.inner.correct_color.as_ref(),
                )?;
                if self.native_planar
                    && format.layout().order()
                        != if header.num_components == 1 {
                            ChannelOrder::Gray
                        } else {
                            ChannelOrder::Rgb
                        }
                {
                    return Err(Error::unsupported_feature(
                        "native strips require the source's unconverted descriptor",
                    )
                    .into());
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
                        return Err(Error::unsupported_feature(
                            "native planar input is not sequential 8-bit JPEG",
                        )
                        .into());
                    }
                    self.metadata = crate::container::marker::MetadataCapture::new();
                    self.buffered_whole_file = true;
                    self.header_parsed = true;
                    return Ok(true);
                }

                let is_grayscale = parser.num_components == 1;
                match parser.into_scan_data(is_grayscale) {
                    Ok(scan_data) => {
                        if !is_grayscale && !scan_data.interleaved {
                            if self.native_planar {
                                return Err(Error::unsupported_feature(
                                    "native planar streaming requires an interleaved color scan",
                                )
                                .into());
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
                                return Err(Error::resource_limit_exceeded(
                                    zencodec::errors::LimitKind::Memory,
                                    needed,
                                    self.effective_max_memory,
                                )
                                .into());
                            }
                            // This charge remains live through subsequent scan/metadata growth.
                            // It precedes restart tables, worker strips and batch allocations.
                            self.native_charge = charge;
                        }
                        #[cfg(feature = "parallel")]
                        if self.native_planar {
                            self.native_wave =
                                crate::decode::incremental_wave::IncrementalNativeWave::new(
                                    &scan_data,
                                    self.stream_max_threads,
                                    self.config.inner.effective_idct_method(),
                                    self.config.inner.strictness,
                                )?;
                        }
                        let mut reader = ScanlineReader::from_scan_data_cow(
                            scan_data,
                            Cow::Borrowed(&[]),
                            self.config.inner.chroma_upsampling,
                            self.config.inner.effective_idct_method(),
                            OutputTarget::Srgb8,
                            DeblockMode::Off,
                            self.config.inner.alloc_pref,
                        )?;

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
                            )?;
                            self.pending_scan
                                .extend_from_slice(&self.header_buf[scan_data_start..]);
                        }
                        self.header_buf = Vec::new();
                        if self.native_planar {
                            reader.enable_native_planar()?;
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
                                zenpixels::PlanarBuf::new(
                                    width,
                                    rows,
                                    &formats[..if is_grayscale { 1 } else { 3 }],
                                )
                                .map_err(|_| {
                                    Error::allocation_failed(
                                        width as usize * rows as usize * 3,
                                        "native batch",
                                    )
                                })?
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
                        cfg.apply_crop(&mut reader, width, height, mcu_height)?;

                        self.info = Some(info);
                        self.format = Some(format);
                        self.mcu_height = mcu_height;
                        self.reader = Some(reader);
                        self.header_parsed = true;
                        Ok(true)
                    }
                    Err(e) if !is_eof && e.is_truncated() => Ok(false),
                    Err(e) => Err(e.into()),
                }
            }
            Err(e) if !is_eof && e.is_truncated() => Ok(false),
            Err(e) => Err(e.into()),
        }
    }

    fn push_chunk(
        &mut self,
        chunk: &[u8],
        is_eof: bool,
        stop: &dyn Stop,
    ) -> Result<(), At<CodecError>> {
        stop.check().map_err(Error::from)?;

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
            })?;

        if is_eof {
            self.is_eof = true;
        }

        if !self.buffered_whole_file {
            let other = self.retained_except_metadata();
            self.metadata
                .push_bounded(chunk, other, self.effective_max_memory)?;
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
            )?;
            self.header_buf.extend_from_slice(chunk);
            if !self.try_parse_header(is_eof)? {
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
            )?;
            self.pending_scan.extend_from_slice(chunk);
        } else {
            let other = self.retained_except_header();
            try_admit_vec_growth(
                &mut self.header_buf,
                chunk.len(),
                other,
                self.effective_max_memory,
                "incremental JPEG whole-file buffer",
            )?;
            self.header_buf.extend_from_slice(chunk);
        }

        // Phase 2: Whole-File Buffered Fallback (exact one-shot JpegDecodeJob parity)
        if self.buffered_whole_file {
            if !self.is_eof {
                return Ok(());
            }
            if self.buffered_output.is_none() {
                use zencodec::decode::{DecodeJob as _, DecoderConfig as _};
                let mut job = self
                    .config
                    .clone()
                    .job()
                    .with_limits(self.limits)
                    .with_orientation(self.orientation)
                    .with_gain_map_render(self.gain_map_render);
                if let Some((x, y, w, h)) = self.crop_hint {
                    job = job.with_crop_hint(zenpixels::PixelRect::new(x, y, w, h));
                }
                if let Some(policy) = self.policy {
                    job = job.try_with_policy(policy).map_err(Error::from)?;
                }
                if let Some(stop_tok) = self.stop.clone() {
                    job = job.with_pulse(stop_tok);
                }
                let data = core::mem::take(&mut self.header_buf);
                let out = job
                    .decoder(Cow::Owned(data), &self.preferred)?
                    .decode_with_stop(Some(stop))?;
                let fmt = out.pixels().format().clone();
                let info = out.info().clone();
                self.info = Some(info);
                self.format = Some(fmt);
                self.buffered_y = 0;
                self.buffered_output = Some(out.into_buffer());
            }
            return Ok(());
        }

        self.update_restart_scan()?;

        // Phase 3: Baseline Streaming
        if !(self.native_planar && self.stream_max_threads > 1)
            && !self.mcu_row_ready
            && let Some(ref mut reader) = self.reader
        {
            let slice = &self.pending_scan[self.pending_scan_pos..];
            if let Some(bytes) = reader.decode_mcu_row_slice(slice, self.is_eof, stop)? {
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
                    .map_err(|_| Error::internal("parallel native batch geometry"))?;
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
                    .map_err(|_| Error::internal("native batch crop"))?;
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
            if rows == 0 && reader.incremental_needs_halo() {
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
                self.push_chunk(&input.bytes[..accepted], eof, &combined)
                    .map_err(native_step_error)?;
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
                let rows_view = view.sub_rows(y, rows).map_err(|_| {
                    StepError::Codec(Error::internal("buffered strip geometry").into())
                })?;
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
            let (width, height) = (info.width, info.height);
            let format = self.format.as_ref().unwrap().clone();
            if !self.begun {
                sink.begin(width, height, format.clone())
                    .map_err(StepError::Sink)?;
                self.begun = true;
                self.check(pulse)?;
            }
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
                let stride = dst.stride_bytes();
                let out = ImgRefMut::new_stride(
                    dst.as_strided_bytes_mut(),
                    row_bytes,
                    rows as usize,
                    stride,
                );
                let count = read_u8_rows(
                    self.reader.as_mut().unwrap(),
                    out,
                    format.layout().sample(),
                    format.layout().order(),
                )
                .map_err(|e| native_step_error(e.into()))?;
                if count != rows as usize {
                    return Err(native_step_error(
                        Error::internal("short direct strip reconstruction").into(),
                    ));
                }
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
                    .sub_rows(0, rows)
                    .map_err(|_| {
                        native_step_error(Error::internal("native batch geometry").into())
                    })?;
                let strip = zenpixels::RasterView::from(planes)
                    .into_strip()
                    .map_err(|_| {
                        native_step_error(Error::internal("native strip geometry").into())
                    })?;
                sink.push_strip(BatchMeta::final_rows(self.pending_y), strip)
                    .map_err(StepError::Sink)?;
            } else {
                let view =
                    zenpixels::PixelView::new(&self.row_buf[start..], width, rows, stride, &format)
                        .map_err(|_| {
                            native_step_error(Error::internal("incremental strip geometry").into())
                        })?;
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
                if self.metadata.done() {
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
                            &crate::decode::PreserveConfig::all(),
                            &combined,
                        )
                        .map_err(|e| native_step_error(e.into()))?;
                    let mut info = to_image_info(&full);
                    if will_auto_orient(self.orientation) {
                        info.orientation = zencodec::Orientation::Identity;
                    }
                    self.info = Some(info);
                }
            }
            sink.finish().map_err(StepError::Sink)?;
            self.check(pulse)?;
            let info = self.info.as_ref().unwrap();
            let format = self.format.as_ref().unwrap().clone();
            let done = zencodec::decode::OutputInfo::full_decode(info.width, info.height, format);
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
                .with_stream_threads(3, 100.0, 1)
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
        let error = decoder.try_parse_header(true).unwrap_err();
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
