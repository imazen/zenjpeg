//! Packed wave buffers. Restart workers reconstruct and convert one segment
//! each. The caller borrows the completed rows in image order.
use super::{ColorModel, Error, Result, RowKernel, ScanlineReader, linear_ycbcr, try_alloc_vec};
use crate::decode::{PixelFormat, RowSliceF32, fused_parallel::WaveParallelState};
use zenpixels::{ChannelOrder, SampleLayout, SampleType};

pub(super) enum WaveRows {
    Strip,
    Planar,
    Rgb(Packed<[u8; 3]>),
    RgbaFloat(Packed<[f32; 4]>),
}

type Render<T> = fn(RowKernel, &[i16], &[i16], &[i16], &mut [T]);

pub(super) struct Packed<T> {
    pixels: Vec<T>,
    valid: core::ops::Range<usize>,
    render: Render<T>,
}

impl WaveRows {
    pub(super) fn new(state: &WaveParallelState, layout: Option<SampleLayout>) -> Result<Self> {
        let len = state.wave_size * state.pixel_rows_per_seg * state.width;
        Ok(match layout {
            // Only legacy RGBA callbacks linearize integer IDCT samples.
            // Explicit float reconstruction always uses the float reader.
            Some(SampleLayout::RGBAF32) if state.color_model == ColorModel::YCbCr => {
                Self::RgbaFloat(Packed {
                    pixels: try_alloc_vec(len, "linear RGBA wave")?,
                    valid: 0..0,
                    render: |_, y, cb, cr, dst| {
                        for (x, (pixel, &luma)) in dst.iter_mut().zip(y).enumerate() {
                            let [r, g, b] = linear_ycbcr(luma, cb[x / 2], cr[x / 2]);
                            *pixel = [r, g, b, 1.];
                        }
                    },
                })
            }
            Some(l) if l.sample() == SampleType::U8 && l.order() != ChannelOrder::Gray => {
                Self::Rgb(Packed {
                    pixels: try_alloc_vec(len, "RGB wave")?,
                    valid: 0..0,
                    render: |kernel, y, cb, cr, dst| {
                        kernel.row_h2(y, cb, cr, dst.as_flattened_mut())
                    },
                })
            }
            _ => Self::Planar,
        })
    }
}

impl<T: Send> Packed<T> {
    pub(super) fn row(
        &mut self,
        state: &WaveParallelState,
        data: &[u8],
        y: usize,
        stop: &dyn enough::Stop,
    ) -> Result<&[T]> {
        stop.check()?;
        if !self.valid.contains(&y) {
            let first = y / state.pixel_rows_per_seg;
            let end = (first + state.wave_size).min(state.num_segments);
            if first >= end {
                return Err(Error::internal("wave decode ended before the last row"));
            }
            let start = first * state.pixel_rows_per_seg;
            let count =
                state.decode_wave_box(data, first, end, &mut self.pixels, self.render, stop)?;
            self.valid = start..start + count;
        }
        let offset = (y - self.valid.start) * state.width;
        Ok(&self.pixels[offset..offset + state.width])
    }
}

impl ScanlineReader<'_> {
    pub(in crate::decode) fn deliver_float_wave(
        &mut self,
        callback: &mut dyn FnMut(RowSliceF32<'_>) -> Result<()>,
    ) -> Result<bool> {
        let (width, height) = (self.width() as usize, self.height() as usize);
        let Some(state) = &self.wave_state else {
            return Ok(false);
        };
        let WaveRows::RgbaFloat(wave) = &mut self.wave_rows else {
            return Ok(false);
        };
        let (x, y) = self.crop.map_or((0, 0), |c| (c.x as usize, c.y as usize));
        while self.current_row < height {
            let row = wave.row(state, &self.data, y + self.current_row, self.stop)?;
            callback(RowSliceF32::new(
                row[x..x + width].as_flattened(),
                self.current_row,
                width,
                PixelFormat::RgbaF32,
            ))?;
            self.current_row += 1;
        }
        Ok(true)
    }
}
