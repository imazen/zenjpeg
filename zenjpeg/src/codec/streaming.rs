//! zencodec streaming decode impl: `JpegStreamingDecoder`.

use whereat::At;
use zencodec::{CodecError, ImageInfo};
use zenpixels::{PixelFormat, PixelView};

use crate::error::Error;

// ── StreamingDecode ─────────────────────────────────────────────────────────

/// Backing row source for [`JpegStreamingDecoder`].
///
/// `Scanline` is kept inline rather than boxed to avoid an extra ~13 KiB heap
/// allocation on every fast-path streaming decode (matching the pre-enum
/// `JpegStreamingDecoder` layout); `Buffered` is only used for deblocked F32
/// jobs, which already hold a full-frame `PixelBuf`.
#[allow(clippy::large_enum_variant)]
pub(super) enum StreamingSource<'a> {
    Scanline(crate::decode::ScanlineReader<'a>),
    Buffered(zenpixels::PixelBuf),
}

impl<'a> StreamingSource<'a> {
    fn scanline_mut(&mut self) -> Result<&mut crate::decode::ScanlineReader<'a>, Error> {
        match self {
            Self::Scanline(reader) => Ok(reader),
            Self::Buffered(_) => Err(Error::unsupported_feature(
                "native strips require the source's unconverted 8-bit descriptor",
            )),
        }
    }
}

/// Streaming JPEG decoder implementing [`zencodec::decode::StreamingDecode`].
///
/// For 8-bit, 16-bit, and non-deblocked F32 decodes, wraps zenjpeg's
/// `ScanlineReader` to stream MCU-row batches (8 or 16 rows) via
/// `next_batch()`.
///
/// When a non-`Off` [`DeblockMode`](crate::decoder::DeblockMode) is combined
/// with an `F32` pixel format, this decoder runs the full-frame f32
/// component-plane deblocking decode up front (under the job's
/// `max_memory_bytes` and `max_output_bytes` limits) and yields MCU-row views
/// from that buffer so `decode()`, `streaming_decoder()`, and `push_decoder()`
/// match bit-for-bit. To preserve bounded streaming memory with deblocking
/// enabled, request an 8-bit descriptor with `Boundary4Tap`, `Auto`, or
/// `AutoStreamable`.
pub struct JpegStreamingDecoder<'a> {
    pub(super) source: StreamingSource<'a>,
    pub(super) info: ImageInfo,
    pub(super) descriptor: PixelFormat,
    pub(super) origin: zenpixels::ColorOrigin,
    /// Reusable row buffer for decoded pixel data (sized for MCU-row batches).
    /// 4-byte aligned so bytemuck casts to &mut [f32] are safe.
    pub(super) row_buf: aligned_vec::AVec<u8, aligned_vec::ConstAlign<4>>,
    pub(super) current_row: u32,
    pub(super) native_planar: bool,
    /// MCU height in pixels (8 or 16 depending on subsampling).
    pub(super) mcu_height: u32,
    /// The frame's sample precision, which selects the U16 widening.
    pub(super) precision: u8,
    /// Cooperative cancellation (and progress) control, polled as a `Stop`.
    pub(super) stop: Option<zencodec::SharedPulse>,
}

impl core::fmt::Debug for JpegStreamingDecoder<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JpegStreamingDecoder")
            .field("descriptor", &self.descriptor)
            .field("current_row", &self.current_row)
            .field("native_planar", &self.native_planar)
            .field("mcu_height", &self.mcu_height)
            .finish_non_exhaustive()
    }
}

impl JpegStreamingDecoder<'_> {
    /// Lend native full-range BT.601 planes on the strip API. Configure a
    /// single-thread scanline reader for this bounded sequential path.
    pub fn with_native_planar(mut self) -> Result<Self, At<CodecError>> {
        let reader = self.source.scanline_mut()?;
        let order = if reader.component_ids().len() == 1 {
            zenpixels::ChannelOrder::Gray
        } else {
            zenpixels::ChannelOrder::Rgb
        };
        if self.descriptor.layout().sample() != zenpixels::SampleType::U8
            || self.descriptor.layout().order() != order
        {
            return Err(Error::unsupported_feature(
                "native strips require the source's unconverted 8-bit descriptor",
            )
            .into());
        }
        reader.enable_native_planar()?;
        self.native_planar = true;
        Ok(self)
    }
}

impl zencodec::decode::StreamingDecode for JpegStreamingDecoder<'_> {
    type Error = At<CodecError>;

    fn next_batch(&mut self) -> Result<Option<(u32, PixelView<'_>)>, Self::Error> {
        if self.native_planar {
            return Err(Error::invalid_state("native planar mode requires next_strip").into());
        }
        {
            use imgref::ImgRefMut;
            use zenpixels::{ChannelOrder, SampleType};

            // Check cooperative cancellation before doing work. `StopReason` is
            // not a `core::error::Error`, so route it through the native `Error`
            // (→ `ErrorKind::Cancelled`, which categorizes as Cancelled/TimedOut)
            // before the bridge lifts it into the envelope.
            if let Some(ref stop) = self.stop {
                use enough::Stop;
                stop.check().map_err(Error::from)?;
            }

            let reader = match &mut self.source {
                StreamingSource::Buffered(buf) => {
                    let view = buf.as_view();
                    let height = view.height();
                    if self.current_row >= height {
                        return Ok(None);
                    }
                    let y = self.current_row;
                    let count = self.mcu_height.min(height - y);
                    self.current_row += count;
                    let slice = view
                        .sub_rows(y, count)
                        .expect("buffered streaming rows in bounds");
                    return Ok(Some((y, slice)));
                }
                StreamingSource::Scanline(reader) => reader,
            };

            if reader.is_finished() {
                return Ok(None);
            }

            let width = reader.width() as usize;
            let bpp = self.descriptor.layout().bytes_per_pixel();
            let row_bytes = width * bpp;
            // Allocate for MCU-row batch instead of single row
            let batch_rows = self.mcu_height as usize;
            let batch_bytes = row_bytes * batch_rows;
            self.row_buf.resize(batch_bytes, 0);

            let ch_type = self.descriptor.layout().sample();
            let ch_layout = self.descriptor.layout().order();

            let count = match (ch_type, ch_layout) {
                (SampleType::U8, ChannelOrder::Gray) => {
                    let out =
                        ImgRefMut::new(&mut self.row_buf[..batch_bytes], row_bytes, batch_rows);
                    reader.read_rows_gray8(out)?
                }
                (SampleType::U8, ChannelOrder::Rgb) => {
                    let out =
                        ImgRefMut::new(&mut self.row_buf[..batch_bytes], row_bytes, batch_rows);
                    reader.read_rows_rgb8(out)?
                }
                (SampleType::U8, ChannelOrder::Rgba | ChannelOrder::Rgbx) => {
                    if self.descriptor.layout().order().has_padding_slot() {
                        let out =
                            ImgRefMut::new(&mut self.row_buf[..batch_bytes], row_bytes, batch_rows);
                        reader.read_rows_rgbx8(out)?
                    } else {
                        let out =
                            ImgRefMut::new(&mut self.row_buf[..batch_bytes], row_bytes, batch_rows);
                        reader.read_rows_rgba8(out)?
                    }
                }
                (SampleType::U8, ChannelOrder::Bgra | ChannelOrder::Bgrx) => {
                    if self.descriptor.layout().order().has_padding_slot() {
                        let out =
                            ImgRefMut::new(&mut self.row_buf[..batch_bytes], row_bytes, batch_rows);
                        reader.read_rows_bgrx8(out)?
                    } else {
                        let out =
                            ImgRefMut::new(&mut self.row_buf[..batch_bytes], row_bytes, batch_rows);
                        reader.read_rows_bgra8(out)?
                    }
                }
                (SampleType::F32, ChannelOrder::Gray) => {
                    let float_count = width * batch_rows;
                    let float_bytes = float_count * 4;
                    self.row_buf.resize(float_bytes, 0);
                    let float_slice: &mut [f32] = bytemuck::cast_slice_mut(&mut self.row_buf);
                    let f_out = ImgRefMut::new(float_slice, width, batch_rows);
                    reader.read_rows_gray_linear_f32(f_out)?
                }
                (SampleType::F32, ChannelOrder::Rgb | ChannelOrder::Rgba) => {
                    let samples = bytemuck::cast_slice_mut(&mut self.row_buf);
                    let out = ImgRefMut::new(samples, row_bytes / 4, batch_rows);
                    reader.read_rgb_float(out, ch_layout == ChannelOrder::Rgba)?
                }
                (SampleType::U16, ChannelOrder::Gray | ChannelOrder::Rgb | ChannelOrder::Rgba) => {
                    super::decode::read_canonical_u16_rows(
                        reader,
                        &mut self.row_buf[..batch_bytes],
                        row_bytes,
                        batch_rows,
                        ch_layout,
                        self.precision,
                    )?
                }
                _ => {
                    // A caller-requested pixel format/descriptor this codec
                    // doesn't negotiate — the dedicated
                    // `UnsupportedOperation::PixelFormat` axis, not the
                    // generic string-payload `unsupported_feature` (caterr
                    // Pattern-B follow-up finding #1 investigation). Two
                    // explicit hops: `UnsupportedOperation` → `Error` (via
                    // `From<zencodec::UnsupportedOperation>`) → `At<CodecError>`
                    // (via `From<Error>`) — `Into` doesn't chain transitively.
                    return Err(Error::from(zencodec::UnsupportedOperation::PixelFormat).into());
                }
            };

            if count == 0 {
                return Ok(None);
            }

            let y = self.current_row;
            self.current_row += count as u32;

            let actual_bytes = row_bytes * count;
            let stride = row_bytes;
            let slice = PixelView::new(
                &self.row_buf[..actual_bytes],
                width as u32,
                count as u32,
                stride,
                &self.descriptor,
            )
            .map_err(|_| Error::internal("streaming decode: pixel slice construction failed"))?
            .with_origin(&self.origin);
            let slice = if ch_type == SampleType::U16 {
                let mut claims = slice.attached_claims();
                claims.depth = Some(super::decode::u16_exact_depth(self.precision)?);
                slice.with_assumed_claims(claims)
            } else {
                slice
            };

            Ok(Some((y, slice)))
        }
    }

    fn next_strip(&mut self) -> Result<Option<zenpixels::StripEntry<'_>>, Self::Error> {
        if self.native_planar {
            if let Some(ref stop) = self.stop {
                use enough::Stop;
                stop.check().map_err(Error::from)?;
            }
            let start_y = self.current_row;
            let Some(planes) = self.source.scanline_mut()?.next_native_strip()? else {
                return Ok(None);
            };
            self.current_row += planes.height();
            let planes = planes
                .with_color(self.descriptor.color().clone())
                .with_origin(&self.origin);
            let strip = zenpixels::Strip::Planar(planes);
            Ok(Some(zenpixels::StripEntry { start_y, strip }))
        } else {
            self.next_batch().map(|batch| {
                batch.map(|(start_y, pixels)| zenpixels::StripEntry {
                    start_y,
                    strip: zenpixels::Strip::Packed(
                        pixels.bands().next().expect("contiguous PixelView"),
                    ),
                })
            })
        }
    }

    fn info(&self) -> &ImageInfo {
        &self.info
    }
}
