//! Color conversion and strip processing methods for StripProcessor.
//!
//! This module contains methods for:
//! - RGB to YCbCr conversion
//! - RGB to XYB conversion
//! - YCbCr input handling (f32 direct input)
//! - Chroma downsampling
//! - Strip padding (horizontal and vertical)

use crate::encode::encoder_types::{DownsamplingMethod, YCbCrPlanes};
use crate::error::Result;
use crate::types::{PixelFormat, Subsampling};

use super::StripProcessor;

/// Mutable view of a strip plane with an EXPLICIT row stride.
///
/// The #186 class of bug is "code assumed the wrong stride for a buffer
/// whose layout depends on color mode". Passing one of these instead of a
/// bare `&mut [f32]` forces the stride decision to the call site, where
/// the buffer-layout table (strip/mod.rs) is in view.
pub(super) struct PlaneStripMut<'a> {
    pub(super) data: &'a mut [f32],
    /// Row stride in elements (padded or packed — caller decides, per the
    /// buffer-layout invariant table).
    pub(super) stride: usize,
}

impl<'a> PlaneStripMut<'a> {
    pub(super) fn new(data: &'a mut [f32], stride: usize) -> Self {
        debug_assert!(stride > 0);
        Self { data, stride }
    }

    /// Replicate row `src_row` over rows `dst_rows` (vertical padding).
    pub(super) fn replicate_row_down(&mut self, src_row: usize, dst_rows: core::ops::Range<usize>) {
        let stride = self.stride;
        let src = src_row * stride;
        debug_assert!(src + stride <= self.data.len(), "source row out of bounds");
        for row in dst_rows {
            let dst = row * stride;
            debug_assert!(dst + stride <= self.data.len(), "dest row out of bounds");
            self.data.copy_within(src..src + stride, dst);
        }
    }

    /// Replicate the last valid column (`valid_width - 1`) across this row's
    /// padding columns (`valid_width..stride`) — the horizontal edge-pad used
    /// throughout strip conversion. No-op when `valid_width >= stride`.
    ///
    /// Routing every horizontal pad through this one method keeps the stride
    /// (padded vs packed) an explicit call-site decision, which is exactly the
    /// distinction the #186 class of bug got wrong. `#[inline]` so it lowers to
    /// the same code as the hand-written `for x in valid_width..stride` loop it
    /// replaces.
    #[inline]
    pub(super) fn pad_row_right(&mut self, row: usize, valid_width: usize) {
        let stride = self.stride;
        if valid_width >= stride {
            return;
        }
        debug_assert!(valid_width >= 1, "need a valid column to replicate");
        let start = row * stride;
        debug_assert!(start + stride <= self.data.len(), "row out of bounds");
        let edge = self.data[start + valid_width - 1];
        for x in valid_width..stride {
            self.data[start + x] = edge;
        }
    }
}

/// Largest linear sample XYB encodes; larger samples encode as the cap, and
/// negative samples as 0.
///
/// XYB keeps linear light above white, but its scaled samples grow without
/// limit: level-shifted, 2,842 for gray at linear 1,000, and -702 to 1,741
/// with every channel in [0, cap]. Within +/-2,047 the DC coefficient stays
/// inside the 16383 limit of XYB's SOF1 frames (the DC trellis bound) at
/// quantizer 1 (13,923 at most over the cube's corners and a 9^3 grid), and
/// no quantizer reaches i16::MIN, whose category 16 no JPEG can hold. A
/// negative sample beside a large one escapes that range: (-531, 256, 0)
/// zeroes red's opsin absorbance but not green's, and its X saturates.
const XYB_LINEAR_CAP: f32 = 256.0;

/// NaN stays NaN: the opsin stage reads it as zero absorbance, as before.
fn cap_xyb_linear(v: f32) -> f32 {
    v.clamp(0.0, XYB_LINEAR_CAP)
}

/// Clamp a pre-converted YCbCr sample (0-255 scale, not centred) to the range
/// full-range BT.601 conversion of 8-bit RGB produces: Cb and Cr reach 255.5.
/// Within it every coefficient fits baseline JPEG; NaN becomes 0.
fn ycbcr_sample(v: f32) -> f32 {
    if v > 0.0 { v.min(255.5) } else { 0.0 }
}

impl StripProcessor {
    /// Copies YCbCr f32 data to strip buffers with level shift.
    ///
    /// Converts from centered [-128, 127] to JPEG range [0, 255].
    /// Copy interleaved Y, Cb, Cr rows (u8 for `PixelFormat::Rgb`, f32 for
    /// `PixelFormat::RgbF32`, both 0-255) into the strip buffers, as
    /// [`Self::copy_ycbcr_to_strips`] stores centred planes after its shift.
    pub(super) fn copy_interleaved_ycbcr(&mut self, strip: &[u8], strip_height: usize) {
        let width = self.layout.width;
        let padded_width = self.layout.padded_width;
        let float = self.pixel_format == PixelFormat::RgbF32;
        let bpp = if float { 12 } else { 3 };
        for row in 0..strip_height {
            let src = &strip[row * width * bpp..(row + 1) * width * bpp];
            for (x, pixel) in src.chunks_exact(bpp).enumerate() {
                let [y, cb, cr] = if float {
                    bytemuck::pod_read_unaligned::<[f32; 3]>(pixel)
                } else {
                    [
                        f32::from(pixel[0]),
                        f32::from(pixel[1]),
                        f32::from(pixel[2]),
                    ]
                };
                self.y_strip[row * padded_width + x] = ycbcr_sample(y);
                self.cb_strip[row * width + x] = ycbcr_sample(cb);
                self.cr_strip[row * width + x] = ycbcr_sample(cr);
            }
            PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
        }
    }

    pub(super) fn copy_ycbcr_to_strips(
        &mut self,
        y_row: &[f32],
        cb_row: &[f32],
        cr_row: &[f32],
        strip_height: usize,
    ) -> Result<()> {
        let width = self.layout.width;
        let padded_width = self.layout.padded_width;

        // Validate input sizes
        let expected_y_size = strip_height * width;
        if y_row.len() < expected_y_size {
            return Err(crate::error::Error::internal("Y plane too small for strip"));
        }

        if !self.pixel_format.is_grayscale()
            && (cb_row.len() < expected_y_size || cr_row.len() < expected_y_size)
        {
            return Err(crate::error::Error::internal(
                "Cb/Cr planes too small for strip",
            ));
        }

        // Copy Y with level shift and padded stride
        for row in 0..strip_height {
            let src_start = row * width;
            let dst_start = row * padded_width;

            // Copy and level-shift Y values
            for x in 0..width {
                self.y_strip[dst_start + x] = ycbcr_sample(y_row[src_start + x] + 128.0);
            }

            // Edge-pad Y row
            PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
        }

        // Copy Cb/Cr with level shift (no padding, full resolution)
        if !self.pixel_format.is_grayscale() {
            let num_pixels = strip_height * width;
            for i in 0..num_pixels {
                self.cb_strip[i] = ycbcr_sample(cb_row[i] + 128.0);
                self.cr_strip[i] = ycbcr_sample(cr_row[i] + 128.0);
            }
        }

        Ok(())
    }

    /// Copies pre-downsampled YCbCr f32 data to strip buffers.
    ///
    /// Y goes to y_strip with level shift.
    /// Cb/Cr go directly to cb_down/cr_down (already downsampled).
    pub(super) fn copy_ycbcr_subsampled_to_strips(
        &mut self,
        planes: &YCbCrPlanes<'_>,
        strip_height: usize,
    ) -> Result<()> {
        let width = self.layout.width;
        let padded_width = self.layout.padded_width;

        let chroma_width = self.layout.c_width;
        let chroma_height = self.layout.c_strip_height_for(strip_height);

        // `push_subsampled` validated each plane for its rows. A push that stops inside
        // a strip reaches here with fewer rows than the strip needs. The last row needs
        // only its samples.
        if strip_height > 0 && planes.y.len() < (strip_height - 1) * planes.y_stride + width {
            return Err(crate::error::Error::internal("Y plane too small for strip"));
        }

        if !self.pixel_format.is_grayscale() && chroma_height > 0 {
            let cb_need = (chroma_height - 1) * planes.cb_stride + chroma_width;
            let cr_need = (chroma_height - 1) * planes.cr_stride + chroma_width;
            if planes.cb.len() < cb_need || planes.cr.len() < cr_need {
                return Err(crate::error::Error::internal(
                    "Cb/Cr planes too small for subsampled strip",
                ));
            }
        }

        // Copy Y with level shift and padded stride
        for row in 0..strip_height {
            let src_start = row * planes.y_stride;
            let dst_start = row * padded_width;

            for x in 0..width {
                self.y_strip[dst_start + x] = ycbcr_sample(planes.y[src_start + x] + 128.0);
            }

            PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
        }

        // Copy Cb/Cr directly to downsampled buffers with level shift
        if !self.pixel_format.is_grayscale() {
            for row in 0..chroma_height {
                let dst = row * chroma_width;
                let (cb_src, cr_src) = (row * planes.cb_stride, row * planes.cr_stride);
                for x in 0..chroma_width {
                    self.cb_down[dst + x] = ycbcr_sample(planes.cb[cb_src + x] + 128.0);
                    self.cr_down[dst + x] = ycbcr_sample(planes.cr[cr_src + x] + 128.0);
                }
            }
            // DCT and vertical edge replication consume padded chroma rows.
            self.pad_chroma_down_strip(chroma_height, chroma_width);
        }

        Ok(())
    }

    /// Pads chroma downsampled buffers vertically for partial bottom strips.
    pub(super) fn pad_chroma_down_vertically(&mut self, actual_height: usize) -> Result<()> {
        let stride = self.layout.padded_c_width;
        let target_height = self.layout.c_strip_height;
        let actual_chroma_height = self.layout.c_strip_height_for(actual_height);

        if actual_chroma_height >= target_height {
            return Ok(());
        }

        PlaneStripMut::new(&mut self.cb_down, stride).replicate_row_down(
            actual_chroma_height - 1,
            actual_chroma_height..target_height,
        );
        PlaneStripMut::new(&mut self.cr_down, stride).replicate_row_down(
            actual_chroma_height - 1,
            actual_chroma_height..target_height,
        );

        Ok(())
    }

    /// Converts RGB strip data to YCbCr in the strip buffers.
    ///
    /// Uses strided SIMD conversion that writes Y directly with padded stride,
    /// eliminating the need for a separate rearrange pass.
    pub(super) fn convert_strip_to_ycbcr(
        &mut self,
        rgb_strip: &[u8],
        strip_height: usize,
    ) -> Result<()> {
        let linear_dispatch = self.linear_dispatch;
        let width = self.layout.width;
        let padded_width = self.layout.padded_width;
        let num_pixels = strip_height * width;
        let y_size = strip_height * padded_width;

        match self.pixel_format {
            PixelFormat::Rgb | PixelFormat::Rgba => {
                let bpp = self.pixel_format.bytes_per_pixel();
                crate::encode_simd::rgb_to_ycbcr_strided_reuse(
                    rgb_strip,
                    &mut self.y_strip[..y_size],
                    &mut self.cb_strip[..num_pixels],
                    &mut self.cr_strip[..num_pixels],
                    &mut self.yuv_temp_y[..num_pixels],
                    &mut self.yuv_temp_cb[..num_pixels],
                    &mut self.yuv_temp_cr[..num_pixels],
                    width,
                    strip_height,
                    padded_width,
                    bpp,
                );
            }
            PixelFormat::Bgr => {
                let bpp = self.pixel_format.bytes_per_pixel();
                crate::encode_simd::bgr_to_ycbcr_strided_reuse(
                    rgb_strip,
                    &mut self.y_strip[..y_size],
                    &mut self.cb_strip[..num_pixels],
                    &mut self.cr_strip[..num_pixels],
                    &mut self.yuv_temp_y[..num_pixels],
                    &mut self.yuv_temp_cb[..num_pixels],
                    &mut self.yuv_temp_cr[..num_pixels],
                    width,
                    strip_height,
                    padded_width,
                    bpp,
                );
            }
            PixelFormat::Gray => {
                // Grayscale: write Y with strided layout directly
                for row in 0..strip_height {
                    let src_start = row * width;
                    let dst_start = row * padded_width;
                    for x in 0..width {
                        self.y_strip[dst_start + x] = rgb_strip[src_start + x] as f32;
                    }
                    // Edge-pad Y row
                    PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
                }
            }
            PixelFormat::Cmyk => {
                // CMYK: scalar conversion with strided Y output
                use crate::foundation::consts::{
                    YCBCR_B_TO_CB, YCBCR_B_TO_CR, YCBCR_B_TO_Y, YCBCR_G_TO_CB, YCBCR_G_TO_CR,
                    YCBCR_G_TO_Y, YCBCR_R_TO_CB, YCBCR_R_TO_CR, YCBCR_R_TO_Y,
                };
                let bpp = self.pixel_format.bytes_per_pixel();
                for row in 0..strip_height {
                    let y_row_start = row * padded_width;
                    let cbcr_row_start = row * width;
                    for x in 0..width {
                        let idx = (row * width + x) * bpp;

                        let c = rgb_strip[idx] as f32 / 255.0;
                        let m = rgb_strip[idx + 1] as f32 / 255.0;
                        let y_val = rgb_strip[idx + 2] as f32 / 255.0;
                        let k = rgb_strip[idx + 3] as f32 / 255.0;

                        let r = 255.0 * (1.0 - c) * (1.0 - k);
                        let g = 255.0 * (1.0 - m) * (1.0 - k);
                        let b = 255.0 * (1.0 - y_val) * (1.0 - k);

                        // Use FMA for accuracy (single rounding)
                        self.y_strip[y_row_start + x] =
                            YCBCR_R_TO_Y.mul_add(r, YCBCR_G_TO_Y.mul_add(g, YCBCR_B_TO_Y * b));
                        self.cb_strip[cbcr_row_start + x] = YCBCR_R_TO_CB
                            .mul_add(r, YCBCR_G_TO_CB.mul_add(g, YCBCR_B_TO_CB.mul_add(b, 128.0)));
                        self.cr_strip[cbcr_row_start + x] = YCBCR_R_TO_CR
                            .mul_add(r, YCBCR_G_TO_CR.mul_add(g, YCBCR_B_TO_CR.mul_add(b, 128.0)));
                    }
                    // Edge-pad Y row
                    PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
                }
            }
            PixelFormat::Bgra | PixelFormat::Bgrx => {
                // BGRA/BGRX: fast path - 4 bytes per pixel, alpha/padding ignored
                crate::encode_simd::bgr_to_ycbcr_strided_inplace(
                    rgb_strip,
                    &mut self.y_strip[..y_size],
                    &mut self.cb_strip[..num_pixels],
                    &mut self.cr_strip[..num_pixels],
                    width,
                    strip_height,
                    padded_width,
                    4, // BGRA/BGRX is 4 bytes per pixel
                );
            }
            // 16-bit and float formats: linear RGB input
            // Uses optimized LUT conversion: linear -> sRGB -> YCbCr
            // Samples outside [0, 1] clamp (linear_lut::clamp_unit)
            PixelFormat::Gray16 => {
                use super::super::linear_lut::linear_u16_to_srgb_255;

                // Gray16: 2 bytes per pixel, native endian, linear
                for row in 0..strip_height {
                    let src_start = row * width * 2;
                    let dst_start = row * padded_width;

                    // Process 8 pixels at a time with SIMD
                    let simd_width = width / 8 * 8;
                    for x in (0..simd_width).step_by(8) {
                        let idx = src_start + x * 2;
                        // Single unaligned load of 8 u16 values (16 bytes)
                        let values: [u16; 8] =
                            bytemuck::pod_read_unaligned(&rgb_strip[idx..idx + 16]);
                        let srgb = linear_dispatch.linear_u16_to_srgb_255_x8(&values);
                        self.y_strip[dst_start + x..dst_start + x + 8].copy_from_slice(&srgb);
                    }

                    // Handle remainder with scalar
                    for x in simd_width..width {
                        let idx = src_start + x * 2;
                        let value = u16::from_ne_bytes([rgb_strip[idx], rgb_strip[idx + 1]]);
                        self.y_strip[dst_start + x] = linear_u16_to_srgb_255(value);
                    }

                    // Edge-pad Y row
                    PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
                }
            }
            PixelFormat::Rgb16 | PixelFormat::Rgba16 => {
                use super::super::linear_lut::linear_rgb16_to_ycbcr;

                // RGB16/RGBA16: 6/8 bytes per pixel, native endian, linear
                // Uses SIMD for fast linear -> YCbCr conversion
                let bpp = self.pixel_format.bytes_per_pixel();

                for row in 0..strip_height {
                    let y_row_start = row * padded_width;
                    let cbcr_row_start = row * width;
                    let row_base = row * width * bpp;

                    // Process 8 pixels at a time with SIMD
                    let simd_width = width / 8 * 8;
                    for x in (0..simd_width).step_by(8) {
                        // Deinterleave 8 RGB pixels into separate R, G, B arrays
                        let mut r_arr = [0u16; 8];
                        let mut g_arr = [0u16; 8];
                        let mut b_arr = [0u16; 8];

                        for i in 0..8 {
                            let base = row_base + (x + i) * bpp;
                            let rgb: [u16; 3] =
                                bytemuck::pod_read_unaligned(&rgb_strip[base..base + 6]);
                            r_arr[i] = rgb[0];
                            g_arr[i] = rgb[1];
                            b_arr[i] = rgb[2];
                        }

                        let (y, cb, cr) =
                            linear_dispatch.linear_rgb16_to_ycbcr_x8(&r_arr, &g_arr, &b_arr);

                        self.y_strip[y_row_start + x..y_row_start + x + 8].copy_from_slice(&y);
                        self.cb_strip[cbcr_row_start + x..cbcr_row_start + x + 8]
                            .copy_from_slice(&cb);
                        self.cr_strip[cbcr_row_start + x..cbcr_row_start + x + 8]
                            .copy_from_slice(&cr);
                    }

                    // Handle remainder with scalar
                    for x in simd_width..width {
                        let base = row_base + x * bpp;
                        let rgb: [u16; 3] =
                            bytemuck::pod_read_unaligned(&rgb_strip[base..base + 6]);

                        let (y, cb, cr) = linear_rgb16_to_ycbcr(rgb[0], rgb[1], rgb[2]);
                        self.y_strip[y_row_start + x] = y;
                        self.cb_strip[cbcr_row_start + x] = cb;
                        self.cr_strip[cbcr_row_start + x] = cr;
                    }

                    // Edge-pad Y row
                    PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
                }
            }
            PixelFormat::GrayF32 => {
                use super::super::linear_lut::linear_f32_to_srgb_255_fast;

                // GrayF32: 4 bytes per pixel, linear
                for row in 0..strip_height {
                    let src_start = row * width * 4;
                    let dst_start = row * padded_width;

                    // Process 8 pixels at a time
                    let simd_width = width / 8 * 8;
                    for x in (0..simd_width).step_by(8) {
                        let idx = src_start + x * 4;
                        let values: [f32; 8] =
                            bytemuck::pod_read_unaligned(&rgb_strip[idx..idx + 32]);
                        let srgb = linear_dispatch.linear_to_srgb_255_x8(&values);
                        self.y_strip[dst_start + x..dst_start + x + 8].copy_from_slice(&srgb);
                    }

                    // Handle remainder with scalar
                    for x in simd_width..width {
                        let idx = src_start + x * 4;
                        let linear: f32 = bytemuck::pod_read_unaligned(&rgb_strip[idx..idx + 4]);
                        self.y_strip[dst_start + x] = linear_f32_to_srgb_255_fast(linear);
                    }

                    // Edge-pad Y row
                    PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
                }
            }
            PixelFormat::RgbF32 | PixelFormat::RgbaF32 => {
                use super::super::linear_lut::linear_rgbf32_to_ycbcr_fast;

                // RgbF32/RgbaF32: 12/16 bytes per pixel, linear
                let bpp = self.pixel_format.bytes_per_pixel();

                for row in 0..strip_height {
                    let y_row_start = row * padded_width;
                    let cbcr_row_start = row * width;
                    let row_base = row * width * bpp;

                    // Process 8 pixels at a time
                    let simd_width = width / 8 * 8;
                    for x in (0..simd_width).step_by(8) {
                        // Deinterleave 8 RGB pixels into separate R, G, B vectors
                        let mut r_arr = [0.0f32; 8];
                        let mut g_arr = [0.0f32; 8];
                        let mut b_arr = [0.0f32; 8];

                        for i in 0..8 {
                            let base = row_base + (x + i) * bpp;
                            let rgb: [f32; 3] =
                                bytemuck::pod_read_unaligned(&rgb_strip[base..base + 12]);
                            r_arr[i] = rgb[0];
                            g_arr[i] = rgb[1];
                            b_arr[i] = rgb[2];
                        }

                        let (y, cb, cr) =
                            linear_dispatch.linear_rgbf32_to_ycbcr_x8(&r_arr, &g_arr, &b_arr);

                        self.y_strip[y_row_start + x..y_row_start + x + 8].copy_from_slice(&y);
                        self.cb_strip[cbcr_row_start + x..cbcr_row_start + x + 8]
                            .copy_from_slice(&cb);
                        self.cr_strip[cbcr_row_start + x..cbcr_row_start + x + 8]
                            .copy_from_slice(&cr);
                    }

                    // Handle remainder with scalar
                    for x in simd_width..width {
                        let base = row_base + x * bpp;
                        let rgb: [f32; 3] =
                            bytemuck::pod_read_unaligned(&rgb_strip[base..base + 12]);

                        let (y, cb, cr) = linear_rgbf32_to_ycbcr_fast(rgb[0], rgb[1], rgb[2]);
                        self.y_strip[y_row_start + x] = y;
                        self.cb_strip[cbcr_row_start + x] = cb;
                        self.cr_strip[cbcr_row_start + x] = cr;
                    }

                    // Edge-pad Y row
                    PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
                }
            }
        }

        Ok(())
    }

    /// Converts RGB strip to YCbCr 4:2:0 in a single fused pass.
    ///
    /// This is significantly faster than 444→downsample because:
    /// - Single pass through RGB data (better cache locality)
    /// - SIMD downsampling integrated into color conversion
    /// - No intermediate full-resolution Cb/Cr buffers
    ///
    /// Only available for RGB/RGBA/BGR/BGRA formats. Other formats fall back
    /// to the standard 444+downsample path.
    ///
    /// Returns true if the fused path was used, false if caller should use standard path.
    pub(super) fn convert_strip_to_ycbcr_420(
        &mut self,
        rgb_strip: &[u8],
        strip_height: usize,
    ) -> Result<bool> {
        let width = self.layout.width;
        let padded_width = self.layout.padded_width;
        let num_pixels = strip_height * width;
        let y_size = strip_height * padded_width;
        let c_width = self.layout.c_width;
        let c_height = self.layout.c_strip_height_for(strip_height);
        let c_size = c_width * c_height;

        match self.pixel_format {
            PixelFormat::Rgb | PixelFormat::Rgba => {
                let bpp = self.pixel_format.bytes_per_pixel();
                crate::color::fast_yuv::rgb_to_ycbcr_420_reuse(
                    rgb_strip,
                    &mut self.y_strip[..y_size],
                    &mut self.cb_down[..c_size],
                    &mut self.cr_down[..c_size],
                    &mut self.yuv_temp_y[..num_pixels],
                    &mut self.yuv_temp_cb[..c_size],
                    &mut self.yuv_temp_cr[..c_size],
                    width,
                    strip_height,
                    padded_width,
                    bpp,
                );

                // Pad chroma down buffers horizontally
                self.pad_chroma_down_strip(c_height, c_width);
                Ok(true)
            }
            PixelFormat::Bgr | PixelFormat::Bgra | PixelFormat::Bgrx => {
                let bpp = self.pixel_format.bytes_per_pixel();
                crate::color::fast_yuv::bgr_to_ycbcr_420_reuse(
                    rgb_strip,
                    &mut self.y_strip[..y_size],
                    &mut self.cb_down[..c_size],
                    &mut self.cr_down[..c_size],
                    &mut self.yuv_temp_y[..num_pixels],
                    &mut self.yuv_temp_cb[..c_size],
                    &mut self.yuv_temp_cr[..c_size],
                    width,
                    strip_height,
                    padded_width,
                    bpp,
                );

                // Pad chroma down buffers horizontally
                self.pad_chroma_down_strip(c_height, c_width);
                Ok(true)
            }
            // Other formats: fall back to standard path
            _ => Ok(false),
        }
    }

    /// Converts RGB strip to scaled XYB color space.
    ///
    /// XYB layout in strip buffers:
    /// - y_strip: scaled X component (full res, padded stride)
    /// - cb_strip: scaled Y component (full res)
    /// - cr_strip: scaled B component (full res, before downsampling)
    /// - cb_down: scaled Y component (copied, full res but in downsampled buffer layout)
    /// - cr_down: scaled B component (2x2 downsampled)
    ///
    /// Note: XYB always uses fixed subsampling: X=1x1, Y=1x1, B=2x2
    pub(super) fn convert_strip_to_xyb(
        &mut self,
        rgb_strip: &[u8],
        strip_height: usize,
    ) -> Result<()> {
        let width = self.layout.width;
        let padded_width = self.layout.padded_width;
        let bpp = self.pixel_format.bytes_per_pixel();

        // XYB supports RGB formats (8-bit sRGB or linear float/16-bit)
        // Grayscale and CMYK are not supported
        match self.pixel_format {
            PixelFormat::Rgb
            | PixelFormat::Rgba
            | PixelFormat::Bgr
            | PixelFormat::Bgra
            | PixelFormat::Bgrx
            | PixelFormat::Rgb16
            | PixelFormat::Rgba16
            | PixelFormat::RgbF32
            | PixelFormat::RgbaF32 => {}
            PixelFormat::Gray | PixelFormat::Gray16 | PixelFormat::GrayF32 | PixelFormat::Cmyk => {
                return Err(crate::error::Error::unsupported_feature(
                    "XYB mode only supports RGB/RGBA pixel formats",
                ));
            }
        }

        // Convert RGB to scaled XYB
        // XYB values are stored as:
        // - X in y_strip with padded stride
        // - Y in cb_strip with packed stride
        // - B in cr_strip with packed stride

        // 8-bit sRGB formats: use SIMD batch conversion (one row at a time due to
        // y_strip having padded_width stride vs cb/cr_strip having width stride).
        // The SIMD functions output scaled XYB; we multiply by 255.0 afterward
        // to match the JPEG sample range expected downstream.
        let uses_simd_batch = matches!(
            self.pixel_format,
            PixelFormat::Rgb
                | PixelFormat::Rgba
                | PixelFormat::Bgr
                | PixelFormat::Bgra
                | PixelFormat::Bgrx
        );

        for row in 0..strip_height {
            let y_row_start = row * padded_width;
            let cbcr_row_start = row * width;
            let row_byte_start = row * width * bpp;

            if uses_simd_batch {
                let row_bytes = &rgb_strip[row_byte_start..row_byte_start + width * bpp];

                // Borrow each strip field independently for the SIMD call.
                // The block scope ensures these mutable borrows are released
                // before the * 255.0 scaling loops below.
                {
                    let x_out = &mut self.y_strip[y_row_start..y_row_start + width];
                    let y_out = &mut self.cb_strip[cbcr_row_start..cbcr_row_start + width];
                    let b_out = &mut self.cr_strip[cbcr_row_start..cbcr_row_start + width];

                    match self.pixel_format {
                        PixelFormat::Rgb => {
                            crate::color::xyb::srgb_to_scaled_xyb_planes_simd_inplace(
                                row_bytes, x_out, y_out, b_out, width,
                            );
                        }
                        PixelFormat::Rgba => {
                            crate::color::xyb::srgb_to_scaled_xyb_planes_simd_rgba_inplace(
                                row_bytes, x_out, y_out, b_out, width,
                            );
                        }
                        PixelFormat::Bgra | PixelFormat::Bgrx => {
                            crate::color::xyb::srgb_to_scaled_xyb_planes_simd_bgra_inplace(
                                row_bytes, x_out, y_out, b_out, width,
                            );
                        }
                        PixelFormat::Bgr => {
                            crate::color::xyb::srgb_to_scaled_xyb_planes_simd_bgr_inplace(
                                row_bytes, x_out, y_out, b_out, width,
                            );
                        }
                        _ => unreachable!(),
                    }
                }

                // Scale from scaled-XYB to JPEG sample range (* 255.0)
                for v in &mut self.y_strip[y_row_start..y_row_start + width] {
                    *v *= 255.0;
                }
                for v in &mut self.cb_strip[cbcr_row_start..cbcr_row_start + width] {
                    *v *= 255.0;
                }
                for v in &mut self.cr_strip[cbcr_row_start..cbcr_row_start + width] {
                    *v *= 255.0;
                }
            } else {
                // Scalar path for linear float/16-bit formats
                for x in 0..width {
                    let src_idx = row_byte_start + x * bpp;

                    let (r_linear, g_linear, b_linear): (f32, f32, f32) = match self.pixel_format {
                        // 16-bit linear: read and normalize to 0-1
                        PixelFormat::Rgb16 | PixelFormat::Rgba16 => {
                            let r = u16::from_ne_bytes([rgb_strip[src_idx], rgb_strip[src_idx + 1]])
                                as f32
                                / 65535.0;
                            let g = u16::from_ne_bytes([
                                rgb_strip[src_idx + 2],
                                rgb_strip[src_idx + 3],
                            ]) as f32
                                / 65535.0;
                            let b = u16::from_ne_bytes([
                                rgb_strip[src_idx + 4],
                                rgb_strip[src_idx + 5],
                            ]) as f32
                                / 65535.0;
                            (r, g, b)
                        }
                        // Float linear: read directly
                        PixelFormat::RgbF32 | PixelFormat::RgbaF32 => {
                            let r = f32::from_ne_bytes([
                                rgb_strip[src_idx],
                                rgb_strip[src_idx + 1],
                                rgb_strip[src_idx + 2],
                                rgb_strip[src_idx + 3],
                            ]);
                            let g = f32::from_ne_bytes([
                                rgb_strip[src_idx + 4],
                                rgb_strip[src_idx + 5],
                                rgb_strip[src_idx + 6],
                                rgb_strip[src_idx + 7],
                            ]);
                            let b = f32::from_ne_bytes([
                                rgb_strip[src_idx + 8],
                                rgb_strip[src_idx + 9],
                                rgb_strip[src_idx + 10],
                                rgb_strip[src_idx + 11],
                            ]);
                            (cap_xyb_linear(r), cap_xyb_linear(g), cap_xyb_linear(b))
                        }
                        _ => unreachable!(),
                    };

                    // Convert linear RGB (0..1) to raw XYB, then apply the same
                    // scale_xyb() → ×255.0 pipeline as the sRGB-input branch. The
                    // old path called `linear_rgb_to_xyb_255` (which returns UN-scaled
                    // XYB on a 0-255 input range), then multiplied by 255 again,
                    // yielding Y values around ~1600 that saturated every MCU to
                    // white. See Known Bug #7 in CLAUDE.md.
                    let (raw_x, raw_y, raw_b) =
                        crate::color::xyb::linear_rgb_to_xyb(r_linear, g_linear, b_linear);
                    let (scaled_x, scaled_y, scaled_b) =
                        crate::color::xyb::scale_xyb(raw_x, raw_y, raw_b);

                    // Store: X→y_strip, Y→cb_strip, B→cr_strip
                    // Scale to JPEG sample range for level shift consistency
                    self.y_strip[y_row_start + x] = scaled_x * 255.0;
                    self.cb_strip[cbcr_row_start + x] = scaled_y * 255.0;
                    self.cr_strip[cbcr_row_start + x] = scaled_b * 255.0;
                }
            }

            // Edge-pad X (y_strip) row
            PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
        }

        // For XYB mode, we handle the components differently:
        // - X is in y_strip (full res, already padded)
        // - Y is in cb_strip (full res, needs to stay there for DCT)
        // - B handling depends on xyb_subsampling:
        //   - BQuarter: 2x2 downsample cr_strip → cr_down (default, R:2×2 G:2×2 B:1×1)
        //   - Full: copy cr_strip → cr_down at full resolution (all R:1×1 G:1×1 B:1×1)
        //
        // Note: The DCT step uses layout.b_blocks_*, layout.b_strip_height,
        // layout.padded_b_width — all sized correctly by LayoutParams.
        let b_width = self.layout.b_width;
        let b_height = self.layout.b_strip_height_for(strip_height);

        if self.layout.xyb_subsampling == super::super::encoder_types::XybSubsampling::Full {
            // Full mode: B is at luma resolution. cr_strip and cr_down are
            // allocated with identical capacity (padded_width * strip_height ==
            // padded_b_width * b_strip_height in Full), so a swap moves the
            // freshly-converted B data into cr_down without copying.
            // cr_strip becomes scratch — convert overwrites it on the next call.
            core::mem::swap(&mut self.cr_strip, &mut self.cr_down);
        } else {
            // BQuarter mode: 2x2 box filter downsample.
            crate::encode_simd::downsample_2x2_simd_inplace(
                &self.cr_strip[..strip_height * width],
                width,
                strip_height,
                &mut self.cr_down[..b_width * b_height],
            );
        }

        // Rearrange and pad cr_down (B channel) using XYB-specific function
        self.pad_b_down_strip(b_height, b_width);

        // Vertically pad the B plane for partial bottom strips (issue
        // #186): rows b_height..b_strip_height would otherwise keep the
        // previous strip's stale rows, which the bottom B blocks then DCT
        // over. pad_b_down_strip has already rearranged rows 0..b_height
        // to padded layout, so replicate full padded rows.
        let b_target = self.layout.b_strip_height;
        if b_height > 0 && b_height < b_target {
            let padded_b_width = self.layout.padded_b_width;
            let src = (b_height - 1) * padded_b_width;
            for row in b_height..b_target {
                let dst = row * padded_b_width;
                self.cr_down.copy_within(src..src + padded_b_width, dst);
            }
        }

        // For Y component (cb_strip): rearrange to padded layout directly
        // We'll use cb_strip as the source for DCT in XYB mode
        if padded_width > width {
            for row in (0..strip_height).rev() {
                let src_start = row * width;
                let dst_start = row * padded_width;
                for x in (0..width).rev() {
                    self.cb_strip[dst_start + x] = self.cb_strip[src_start + x];
                }
                PlaneStripMut::new(&mut self.cb_strip, padded_width).pad_row_right(row, width);
            }
        }

        Ok(())
    }

    /// Converts RGB/RGBA/BGR/BGRA/16-bit/f32 strip to QYbr planes (`[Y_cl, Rg, By]`).
    ///
    /// Layout invariants established on return:
    /// - `y_strip` (`Y_cl`): full-res, **padded** stride (`padded_width`), right-padded.
    /// - `cb_strip` (`Rg`): full-res, **padded** stride (`padded_width`), right-padded.
    /// - `cr_down` (`By`): `b_width × b_strip_height`, **padded** stride (`padded_b_width`),
    ///   horizontally AND vertically padded (`Full`: full-res; `ByQuarter`: 2x2 downsampled).
    pub(super) fn convert_strip_to_qybr(
        &mut self,
        rgb_strip: &[u8],
        strip_height: usize,
    ) -> Result<()> {
        let width = self.layout.width;
        let padded_width = self.layout.padded_width;
        let bpp = self.pixel_format.bytes_per_pixel();
        let qybr_full = self.layout.is_c2_full();

        let is_u8_rgb = matches!(
            self.pixel_format,
            PixelFormat::Rgb
                | PixelFormat::Rgba
                | PixelFormat::Bgr
                | PixelFormat::Bgra
                | PixelFormat::Bgrx
        );
        let is_bgr = matches!(
            self.pixel_format,
            PixelFormat::Bgr | PixelFormat::Bgra | PixelFormat::Bgrx
        );

        if is_u8_rgb {
            for row in 0..strip_height {
                let row_byte_start = row * width * bpp;
                let padded_row_start = row * padded_width;
                let src_row = &rgb_strip[row_byte_start..row_byte_start + width * bpp];

                if qybr_full {
                    crate::color::qybr::rgb_u8_row_to_qybr_planes(
                        src_row,
                        &mut self.y_strip[padded_row_start..padded_row_start + width],
                        &mut self.cb_strip[padded_row_start..padded_row_start + width],
                        &mut self.cr_down[padded_row_start..padded_row_start + width],
                        width,
                        bpp,
                        is_bgr,
                    );
                    PlaneStripMut::new(&mut self.cr_down, padded_width).pad_row_right(row, width);
                } else {
                    let packed_row_start = row * width;
                    crate::color::qybr::rgb_u8_row_to_qybr_planes(
                        src_row,
                        &mut self.y_strip[padded_row_start..padded_row_start + width],
                        &mut self.cb_strip[padded_row_start..padded_row_start + width],
                        &mut self.cr_strip[packed_row_start..packed_row_start + width],
                        width,
                        bpp,
                        is_bgr,
                    );
                }
                PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
                PlaneStripMut::new(&mut self.cb_strip, padded_width).pad_row_right(row, width);
            }
        } else if matches!(
            self.pixel_format,
            PixelFormat::Rgb16 | PixelFormat::Rgba16 | PixelFormat::RgbF32 | PixelFormat::RgbaF32
        ) {
            for row in 0..strip_height {
                let row_byte_start = row * width * bpp;
                let padded_row_start = row * padded_width;
                let by_row_start = if qybr_full {
                    padded_row_start
                } else {
                    row * width
                };
                let by_buf = if qybr_full {
                    &mut self.cr_down
                } else {
                    &mut self.cr_strip
                };

                for x in 0..width {
                    let src_idx = row_byte_start + x * bpp;
                    let (r_lin, g_lin, b_lin) = match self.pixel_format {
                        PixelFormat::Rgb16 | PixelFormat::Rgba16 => (
                            u16::from_ne_bytes([rgb_strip[src_idx], rgb_strip[src_idx + 1]]) as f32
                                / 65535.0,
                            u16::from_ne_bytes([rgb_strip[src_idx + 2], rgb_strip[src_idx + 3]])
                                as f32
                                / 65535.0,
                            u16::from_ne_bytes([rgb_strip[src_idx + 4], rgb_strip[src_idx + 5]])
                                as f32
                                / 65535.0,
                        ),
                        PixelFormat::RgbF32 | PixelFormat::RgbaF32 => (
                            f32::from_ne_bytes([
                                rgb_strip[src_idx],
                                rgb_strip[src_idx + 1],
                                rgb_strip[src_idx + 2],
                                rgb_strip[src_idx + 3],
                            ])
                            .clamp(0.0, 1.0),
                            f32::from_ne_bytes([
                                rgb_strip[src_idx + 4],
                                rgb_strip[src_idx + 5],
                                rgb_strip[src_idx + 6],
                                rgb_strip[src_idx + 7],
                            ])
                            .clamp(0.0, 1.0),
                            f32::from_ne_bytes([
                                rgb_strip[src_idx + 8],
                                rgb_strip[src_idx + 9],
                                rgb_strip[src_idx + 10],
                                rgb_strip[src_idx + 11],
                            ])
                            .clamp(0.0, 1.0),
                        ),
                        _ => unreachable!(),
                    };
                    self.y_strip[padded_row_start + x] =
                        linear_srgb::default::linear_to_srgb(r_lin) * 255.0;
                    self.cb_strip[padded_row_start + x] =
                        linear_srgb::default::linear_to_srgb(g_lin) * 255.0;
                    by_buf[by_row_start + x] = linear_srgb::default::linear_to_srgb(b_lin) * 255.0;
                }

                crate::color::qybr::srgb_f32_planes_to_qybr_inplace(
                    &mut self.y_strip[padded_row_start..padded_row_start + width],
                    &mut self.cb_strip[padded_row_start..padded_row_start + width],
                    &mut by_buf[by_row_start..by_row_start + width],
                );
                PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
                PlaneStripMut::new(&mut self.cb_strip, padded_width).pad_row_right(row, width);
                if qybr_full {
                    PlaneStripMut::new(&mut self.cr_down, padded_width).pad_row_right(row, width);
                }
            }
        } else {
            return Err(crate::error::Error::unsupported_feature(
                "QYbr encoding requires an RGB-family pixel format",
            ));
        }

        let b_width = self.layout.b_width;
        let b_height = self.layout.b_strip_height_for(strip_height);

        if !qybr_full {
            crate::encode_simd::downsample_2x2_simd_inplace(
                &self.cr_strip[..strip_height * width],
                width,
                strip_height,
                &mut self.cr_down[..b_width * b_height],
            );
            self.pad_b_down_strip(b_height, b_width);
        }

        // Vertically pad By plane for partial bottom strips.
        let b_target = self.layout.b_strip_height;
        if b_height > 0 && b_height < b_target {
            let padded_b_width = self.layout.padded_b_width;
            let src = (b_height - 1) * padded_b_width;
            for row in b_height..b_target {
                let dst = row * padded_b_width;
                self.cr_down.copy_within(src..src + padded_b_width, dst);
            }
        }

        Ok(())
    }

    /// Deinterleaves RGB input verbatim into the three strip buffers for
    /// RGB passthrough mode (issue #185).
    ///
    /// No color transform: R→y_strip, G→cb_strip, B→cr_strip, all at
    /// **padded** stride with right-edge replication (the same layout the
    /// XYB converter leaves its planes in), so AQ can read the G plane and
    /// the DCT stage extracts all three planes with `padded_width` directly.
    /// Values are the raw 0..255 samples as f32 — the DCT applies the
    /// level shift, exactly as in the YCbCr path.
    pub(super) fn convert_strip_to_rgb_passthrough(
        &mut self,
        rgb_strip: &[u8],
        strip_height: usize,
    ) -> Result<()> {
        let width = self.layout.width;
        let padded_width = self.layout.padded_width;
        let bpp = self.pixel_format.bytes_per_pixel();

        // Channel order within each pixel: (r, g, b) byte offsets.
        let (r_off, g_off, b_off) = match self.pixel_format {
            PixelFormat::Rgb | PixelFormat::Rgba => (0usize, 1usize, 2usize),
            PixelFormat::Bgr | PixelFormat::Bgra | PixelFormat::Bgrx => (2, 1, 0),
            _ => {
                return Err(crate::error::Error::unsupported_feature(
                    "RGB passthrough mode requires an 8-bit RGB-family pixel format",
                ));
            }
        };

        for row in 0..strip_height {
            let dst_start = row * padded_width;
            let row_byte_start = row * width * bpp;

            for x in 0..width {
                let src = row_byte_start + x * bpp;
                self.y_strip[dst_start + x] = rgb_strip[src + r_off] as f32;
                self.cb_strip[dst_start + x] = rgb_strip[src + g_off] as f32;
                self.cr_strip[dst_start + x] = rgb_strip[src + b_off] as f32;
            }

            // Right-edge replicate each plane to the padded width. Three
            // separate typed pads instead of one fused loop — the loop only
            // covers the ≤7 padding columns, so the cost is identical, and
            // each plane's stride stays an explicit decision.
            PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
            PlaneStripMut::new(&mut self.cb_strip, padded_width).pad_row_right(row, width);
            PlaneStripMut::new(&mut self.cr_strip, padded_width).pad_row_right(row, width);
        }

        Ok(())
    }

    /// Converts RGB strip to YCbCr using gamma-aware chroma downsampling.
    ///
    /// This computes Y at full resolution and Cb/Cr directly at the downsampled
    /// resolution using gamma-aware averaging in linear RGB space.
    pub(super) fn convert_strip_gamma_aware(
        &mut self,
        rgb_strip: &[u8],
        _strip_y: usize,
        strip_height: usize,
    ) -> Result<()> {
        let width = self.layout.width;
        let use_iterative = self.chroma_downsampling == DownsamplingMethod::GammaAwareIterative;

        if self.layout.subsampling == Subsampling::S444 {
            // No downsampling needed for 4:4:4, use standard path
            return self.convert_strip_to_ycbcr(rgb_strip, strip_height);
        }

        let c_width = self.layout.c_width;
        let c_strip_height = self.layout.c_strip_height_for(strip_height);
        let num_pixels = strip_height * width;
        let c_size = c_width * c_strip_height;

        crate::encode::chroma::gamma_aware_strip(
            rgb_strip,
            width,
            strip_height,
            width,
            self.pixel_format,
            self.layout.subsampling,
            use_iterative,
            &mut self.y_strip[..num_pixels],
            &mut self.cb_down[..c_size],
            &mut self.cr_down[..c_size],
        )?;

        // Rearrange Y strip from packed to padded layout
        self.rearrange_y_strip_only(strip_height);

        // Pad chroma strips (cb_down, cr_down are already at downsampled resolution)
        self.pad_chroma_down_strip(c_strip_height, c_width);

        Ok(())
    }

    /// Rearranges only the Y strip from packed to padded layout.
    /// Used by gamma-aware conversion where Cb/Cr go directly to cb_down/cr_down.
    pub(super) fn rearrange_y_strip_only(&mut self, strip_height: usize) {
        let width = self.layout.width;
        let padded_width = self.layout.padded_width;

        if padded_width == width {
            return;
        }

        for row in (0..strip_height).rev() {
            let src_start = row * width;
            let dst_start = row * padded_width;

            for x in (0..width).rev() {
                self.y_strip[dst_start + x] = self.y_strip[src_start + x];
            }

            PlaneStripMut::new(&mut self.y_strip, padded_width).pad_row_right(row, width);
        }
    }

    /// Pads strips vertically by replicating the last valid row.
    ///
    /// This is needed for the bottom strip when it has fewer rows than strip_height.
    /// Called after color conversion and horizontal padding.
    pub(super) fn pad_strips_vertically(&mut self, actual_height: usize, target_height: usize) {
        if actual_height >= target_height {
            return;
        }

        let padded_width = self.layout.padded_width;
        let is_color = !self.pixel_format.is_grayscale();

        // Get last valid row index
        let last_row = actual_height - 1;

        // Y/X/R plane is ALWAYS in padded layout after conversion.
        PlaneStripMut::new(&mut self.y_strip, padded_width)
            .replicate_row_down(last_row, actual_height..target_height);

        if is_color {
            // Invariant (issue #186): the stride used below MUST match the
            // layout each buffer is in at this stage — see the buffer-layout
            // table in strip/mod.rs. cb/cr are PADDED under RGB and XYB
            // (rearranged by their converters), PACKED under standard YCbCr.
            // `PlaneStripMut` forces that decision to be explicit here.
            debug_assert!(
                self.cb_strip.len() >= target_height * padded_width
                    && self.cr_strip.len() >= target_height * padded_width,
                "cb/cr strip buffers smaller than padded strip"
            );
            if self.use_rgb {
                // RGB passthrough: the converter leaves all three planes in
                // padded layout, so replicate full padded rows.
                PlaneStripMut::new(&mut self.cb_strip, padded_width)
                    .replicate_row_down(last_row, actual_height..target_height);
                PlaneStripMut::new(&mut self.cr_strip, padded_width)
                    .replicate_row_down(last_row, actual_height..target_height);
            } else if self.layout.use_xyb || self.layout.use_qybr {
                // XYB / QYbr (issue #186): cb_strip is already in PADDED layout,
                // so replicate full padded rows. cr_down is vertically padded inside
                // the converter.
                PlaneStripMut::new(&mut self.cb_strip, padded_width)
                    .replicate_row_down(last_row, actual_height..target_height);
            } else {
                // Standard YCbCr: cb/cr are still in PACKED layout here
                // (downsample_chroma_strip consumes them later).
                let width = self.layout.width;
                PlaneStripMut::new(&mut self.cb_strip, width)
                    .replicate_row_down(last_row, actual_height..target_height);
                PlaneStripMut::new(&mut self.cr_strip, width)
                    .replicate_row_down(last_row, actual_height..target_height);
            }
        }
    }

    /// Pads chroma down strips (cb_down, cr_down) horizontally.
    pub(super) fn pad_chroma_down_strip(&mut self, c_strip_height: usize, c_width: usize) {
        let padded_c_width = self.layout.padded_c_width;

        if padded_c_width == c_width {
            return;
        }

        // Rearrange and pad cb_down
        for row in (0..c_strip_height).rev() {
            let src_start = row * c_width;
            let dst_start = row * padded_c_width;

            for x in (0..c_width).rev() {
                self.cb_down[dst_start + x] = self.cb_down[src_start + x];
                self.cr_down[dst_start + x] = self.cr_down[src_start + x];
            }

            PlaneStripMut::new(&mut self.cb_down, padded_c_width).pad_row_right(row, c_width);
            PlaneStripMut::new(&mut self.cr_down, padded_c_width).pad_row_right(row, c_width);
        }
    }

    /// Rearranges B channel (cr_down) from packed to padded layout for XYB mode.
    ///
    /// Unlike `pad_chroma_down_strip`, this only handles cr_down and uses
    /// `padded_b_width` which is correct for the 2x2 downsampled B channel.
    pub(super) fn pad_b_down_strip(&mut self, b_strip_height: usize, b_width: usize) {
        let padded_b_width = self.layout.padded_b_width;

        if padded_b_width == b_width {
            return;
        }

        // Rearrange and pad cr_down (B channel) only
        for row in (0..b_strip_height).rev() {
            let src_start = row * b_width;
            let dst_start = row * padded_b_width;

            for x in (0..b_width).rev() {
                self.cr_down[dst_start + x] = self.cr_down[src_start + x];
            }

            PlaneStripMut::new(&mut self.cr_down, padded_b_width).pad_row_right(row, b_width);
        }
    }

    /// Downsamples chroma strips according to subsampling mode.
    ///
    /// Uses SIMD downsampling for floating-point parity with full-plane encoder.
    /// Input cb_strip/cr_strip are in packed layout (width pixels per row).
    /// Output cb_down/cr_down are rearranged to padded layout.
    pub(super) fn downsample_chroma_strip(&mut self, strip_height: usize) -> Result<()> {
        let width = self.layout.width;
        let num_pixels = strip_height * width;
        let c_width = self.layout.c_width;
        let c_strip_height = self.layout.c_strip_height_for(strip_height);
        let c_size = c_width * c_strip_height;

        match self.layout.subsampling {
            Subsampling::S420 => {
                crate::encode_simd::downsample_2x2_simd_inplace(
                    &self.cb_strip[..num_pixels],
                    width,
                    strip_height,
                    &mut self.cb_down[..c_size],
                );
                crate::encode_simd::downsample_2x2_simd_inplace(
                    &self.cr_strip[..num_pixels],
                    width,
                    strip_height,
                    &mut self.cr_down[..c_size],
                );
            }
            Subsampling::S422 => {
                crate::encode_simd::downsample_2x1_simd_inplace(
                    &self.cb_strip[..num_pixels],
                    width,
                    strip_height,
                    &mut self.cb_down[..c_size],
                );
                crate::encode_simd::downsample_2x1_simd_inplace(
                    &self.cr_strip[..num_pixels],
                    width,
                    strip_height,
                    &mut self.cr_down[..c_size],
                );
            }
            Subsampling::S440 => {
                crate::encode_simd::downsample_1x2_simd_inplace(
                    &self.cb_strip[..num_pixels],
                    width,
                    strip_height,
                    &mut self.cb_down[..c_size],
                );
                crate::encode_simd::downsample_1x2_simd_inplace(
                    &self.cr_strip[..num_pixels],
                    width,
                    strip_height,
                    &mut self.cr_down[..c_size],
                );
            }
            Subsampling::S444 => {
                // No downsampling - copy directly
                self.cb_down[..c_size].copy_from_slice(&self.cb_strip[..c_size]);
                self.cr_down[..c_size].copy_from_slice(&self.cr_strip[..c_size]);
            }
        }

        // Rearrange cb_down/cr_down to padded layout for DCT block extraction
        self.pad_chroma_down_strip(c_strip_height, c_width);

        Ok(())
    }
}
