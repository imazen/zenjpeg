//! zencodec streaming decode impl: `JpegStreamingDecoder`.

use whereat::At;
use zencodec::{CodecError, ImageInfo};
use zenpixels::{PixelFormat, PixelView};

use crate::error::Error;

// ── StreamingDecode ─────────────────────────────────────────────────────────

/// Streaming JPEG decoder implementing [`zencodec::decode::StreamingDecode`].
///
/// Wraps zenjpeg's `ScanlineReader` to yield scanline batches via `next_batch()`.
/// Each batch contains one MCU-row worth of decoded pixels (8 or 16 rows).
pub struct JpegStreamingDecoder<'a> {
    pub(super) reader: crate::decode::ScanlineReader<'a>,
    pub(super) info: ImageInfo,
    pub(super) descriptor: PixelFormat,
    pub(super) origin: zenpixels::ColorOrigin,
    /// Reusable row buffer for decoded pixel data (sized for MCU-row batches).
    /// 4-byte aligned so bytemuck casts to &mut [f32] are safe.
    pub(super) row_buf: aligned_vec::AVec<u8, aligned_vec::ConstAlign<4>>,
    pub(super) current_row: u32,
    /// MCU height in pixels (8 or 16 depending on subsampling).
    pub(super) mcu_height: u32,
    /// The frame's sample precision, which selects the U16 widening.
    pub(super) precision: u8,
    /// Cooperative cancellation (and progress) control, polled as a `Stop`.
    pub(super) stop: Option<zencodec::SharedPulse>,
}

impl zencodec::decode::StreamingDecode for JpegStreamingDecoder<'_> {
    type Error = At<CodecError>;

    fn next_batch(&mut self) -> Result<Option<(u32, PixelView<'_>)>, Self::Error> {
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

            if self.reader.is_finished() {
                return Ok(None);
            }

            let width = self.reader.width() as usize;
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
                    self.reader.read_rows_gray8(out)?
                }
                (SampleType::U8, ChannelOrder::Rgb) => {
                    let out =
                        ImgRefMut::new(&mut self.row_buf[..batch_bytes], row_bytes, batch_rows);
                    self.reader.read_rows_rgb8(out)?
                }
                (SampleType::U8, ChannelOrder::Rgba | ChannelOrder::Rgbx) => {
                    if self.descriptor.layout().order().has_padding_slot() {
                        let out =
                            ImgRefMut::new(&mut self.row_buf[..batch_bytes], row_bytes, batch_rows);
                        self.reader.read_rows_rgbx8(out)?
                    } else {
                        let out =
                            ImgRefMut::new(&mut self.row_buf[..batch_bytes], row_bytes, batch_rows);
                        self.reader.read_rows_rgba8(out)?
                    }
                }
                (SampleType::U8, ChannelOrder::Bgra | ChannelOrder::Bgrx) => {
                    if self.descriptor.layout().order().has_padding_slot() {
                        let out =
                            ImgRefMut::new(&mut self.row_buf[..batch_bytes], row_bytes, batch_rows);
                        self.reader.read_rows_bgrx8(out)?
                    } else {
                        let out =
                            ImgRefMut::new(&mut self.row_buf[..batch_bytes], row_bytes, batch_rows);
                        self.reader.read_rows_bgra8(out)?
                    }
                }
                (SampleType::F32, ChannelOrder::Gray) => {
                    let float_count = width * batch_rows;
                    let float_bytes = float_count * 4;
                    self.row_buf.resize(float_bytes, 0);
                    let float_slice: &mut [f32] = bytemuck::cast_slice_mut(&mut self.row_buf);
                    let f_out = ImgRefMut::new(float_slice, width, batch_rows);
                    self.reader.read_rows_gray_linear_f32(f_out)?
                }
                (SampleType::F32, ChannelOrder::Rgb | ChannelOrder::Rgba) => {
                    // read_rows_rgba_f32 always writes 4 channels
                    let channels = 4;
                    let float_count = width * channels * batch_rows;
                    let float_bytes = float_count * 4;
                    self.row_buf.resize(float_bytes, 0);
                    let float_slice: &mut [f32] = bytemuck::cast_slice_mut(&mut self.row_buf);
                    let f_out = ImgRefMut::new(float_slice, width * channels, batch_rows);
                    let count = self.reader.read_rows_rgba_f32(f_out)?;
                    if ch_layout == ChannelOrder::Rgb {
                        // Compact RGBA to RGB in the same allocation, across all
                        // returned rows. Publishing it as RGB without compaction
                        // would expose alpha as the next pixel's red component.
                        for pixel in 0..width * count {
                            float_slice.copy_within(pixel * 4..pixel * 4 + 3, pixel * 3);
                        }
                    }
                    count
                }
                (SampleType::U16, ChannelOrder::Gray | ChannelOrder::Rgb | ChannelOrder::Rgba) => {
                    super::decode::read_canonical_u16_rows(
                        &mut self.reader,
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

    fn info(&self) -> &ImageInfo {
        &self.info
    }
}
