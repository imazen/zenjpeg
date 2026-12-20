//! Floating-point scanlines for 8-bit DCT frames under an f32 output target:
//! linear RGB, and gray in either transfer. Baseline entropy advances only
//! through the next chroma neighbor. Other scans already own coefficients.
use super::{ColorModel, DeblockMode, Error, ImgRefMut, Result, ScanlineReader};
use crate::decode::{
    ChromaUpsampling,
    parser::output::idct_block_f32_into_plane,
    upsample::{upsample_libjpeg_f32_into_stopped, upsample_nearest_f32_stopped},
};
use crate::foundation::{
    alloc::{try_alloc_zeroed_f32, try_with_capacity},
    consts::{JPEG_NATURAL_ORDER, YCBCR_B_TO_Y, YCBCR_G_TO_Y, YCBCR_R_TO_Y},
};
use crate::quant::DequantBiasStats;
use alloc::{boxed::Box, vec::Vec};
use zenpixels::Orientation;

type Bias = [[f32; 64]; 3];

pub(super) struct Rows {
    ring: [Vec<[i16; 64]>; 3],
    loaded: usize,
    failed: bool,
    stats: DequantBiasStats,
    bias: Bias,
    checkpoints: Vec<Bias>,
    start: usize,
    end: usize,
    band: Vec<f32>,
    planes: [Vec<f32>; 3],
    native: Vec<f32>,
    expanded: Vec<f32>,
    rgb: Vec<f32>,
    /// Gray of a colour frame: every pixel carries the collected decoder's
    /// gray sample (Y, or BT.601 luma of R, G, B) in all three channels.
    luma: bool,
    /// Keep the sRGB-encoded samples instead of linearizing them.
    encoded: bool,
}

impl ScanlineReader<'_> {
    pub(super) fn use_float_rows(&self, gray: bool) -> bool {
        // Pixel, predictive and wave readers have a dummy Srgb8 strip.
        // Native lending also requires Srgb8. Only real DCT strips carry f32.
        self.strip.output_target.is_f32()
            && self.precision == 8
            && self.deblock_mode == DeblockMode::Off
            && (!gray
                || matches!(
                    self.color_model,
                    ColorModel::Gray | ColorModel::YCbCr | ColorModel::Rgb
                ))
    }

    /// `encoded` keeps gray samples sRGB-encoded; RGB rows are always linear.
    pub(super) fn read_float_rows(
        &mut self,
        mut out: ImgRefMut<'_, f32>,
        channels: usize,
        encoded: bool,
    ) -> Result<usize> {
        if self.fallback_failed {
            return Err(Error::invalid_state("interrupted integer fallback"));
        }
        let n = out.height().min(self.height() as usize - self.current_row);
        if n == 0 {
            return Ok(0);
        }
        self.stop.check()?;
        let luma = channels == 1 && self.color_model != ColorModel::Gray;
        let mut state = match self.float.take() {
            Some(rows) if rows.failed => {
                self.float = Some(rows);
                return Err(Error::invalid_state("interrupted float reconstruction"));
            }
            Some(rows) if (rows.luma, rows.encoded) != (luma, encoded) => {
                self.float = Some(rows);
                return Err(Error::invalid_state(
                    "cannot switch float rows between gray, colour and transfers",
                ));
            }
            Some(rows) => rows,
            None if self.current_row != 0 => {
                return Err(Error::invalid_state("cannot switch to float rows"));
            }
            None => Box::new(Rows::new(self, luma, encoded)?),
        };

        let stride = out.stride();
        let w = self.width() as usize;
        let (cx, cy) = self.crop.map_or((0, 0), |c| (c.x as usize, c.y as usize));
        let buf = out.buf_mut();
        for i in 0..n {
            if let Err(err) = self.stop.check() {
                self.float = Some(state);
                return Err(err.into());
            }
            let y = cy + self.current_row;
            if y >= state.end
                && let Err(err) = state.render(self, y)
            {
                // Entropy or bias state may have advanced partway through the band.
                state.failed = true;
                self.float = Some(state);
                return Err(err);
            }
            let offset = ((y - state.start)
                * self
                    .float_orientation
                    .output_dimensions(self.width, self.height)
                    .0 as usize
                + cx)
                * 3;
            let row = &state.band[offset..offset + w * 3];
            let dest = &mut buf[i * stride..][..w * channels];
            // One loop per layout: a per-pixel slice of variable length
            // compiles to a memcpy call per pixel.
            match channels {
                1 => {
                    for (dst, rgb) in dest.iter_mut().zip(row.as_chunks::<3>().0) {
                        *dst = rgb[0];
                    }
                }
                3 => dest.copy_from_slice(row),
                _ => {
                    for (dst, rgb) in dest
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(row.as_chunks::<3>().0)
                    {
                        *dst = [rgb[0], rgb[1], rgb[2], 1.0];
                    }
                }
            }
            if self
                .output
                .as_ref()
                .is_some_and(super::super::Output::bounded)
            {
                for sample in dest {
                    *sample = sample.clamp(0., 1.);
                }
            }
            self.current_row += 1;
            if let Some(progress) = self.progress {
                progress.advance(1);
            }
        }
        self.float = Some(state);
        Ok(n)
    }
}

fn natural(block: &[i16]) -> [i16; 64] {
    let mut coefficients = [0; 64];
    for (&i, &v) in JPEG_NATURAL_ORDER.iter().zip(block) {
        coefficients[i as usize] = v;
    }
    coefficients
}

impl Rows {
    fn new(r: &ScanlineReader<'_>, luma: bool, encoded: bool) -> Result<Self> {
        let strip = &r.strip;
        let mut ring = [Vec::new(), Vec::new(), Vec::new()];
        if r.stored_coeffs.is_none() {
            for (c, slot) in ring.iter_mut().enumerate().take(r.num_components as usize) {
                let count =
                    3 * strip.mcu_cols() * strip.h_samp[c] as usize * strip.v_samp[c] as usize;
                *slot = try_with_capacity(count, "float coefficient rows")?;
                slot.resize(count, [0; 64]);
            }
        }
        let rows = (r.height as usize).div_ceil(strip.mcu_height);
        let oriented =
            strip.output_target.uses_dequant_bias() && r.float_orientation != Orientation::Identity;
        let checkpoint_count = if oriented { 1 + rows / 4 } else { 0 };
        let width = r.float_orientation.output_dimensions(r.width, r.height).0 as usize;
        // One tile spans up to 128 x 16 pixels. The chroma scratch includes
        // one adjacent block on each side and space for 2x interpolation.
        let allocate = |n| try_alloc_zeroed_f32(n, "float row scratch");
        let mut state = Self {
            ring,
            loaded: 0,
            failed: false,
            stats: DequantBiasStats::new(3),
            bias: [[0.; 64]; 3],
            checkpoints: try_with_capacity(checkpoint_count, "float bias history")?,
            start: 0,
            end: 0,
            band: allocate(width * 16 * 3)?,
            planes: [
                allocate(128 * 16)?,
                allocate(128 * 16)?,
                allocate(128 * 16)?,
            ],
            native: allocate(144 * 32)?,
            expanded: allocate(144 * 32)?,
            rgb: allocate(128 * 16 * 3)?,
            luma,
            encoded,
        };
        // A rotation visits rows out of order. The full-image estimator
        // refreshes the bias before reconstructing rows 3, 7, 11, ...
        if oriented {
            state.checkpoints.push(state.bias);
            for y in 0..rows {
                state.gather(r, y)?;
                if y % 4 == 3 {
                    state.checkpoints.push(state.bias);
                }
            }
        }
        Ok(state)
    }

    fn block<'a>(&'a self, r: &'a ScanlineReader<'_>, c: usize, x: usize, y: usize) -> &'a [i16] {
        if let Some(stored) = &r.stored_coeffs {
            return stored.components[c].block_at(x, y);
        }
        let cols = r.strip.mcu_cols() * r.strip.h_samp[c] as usize;
        &self.ring[c][(y % (3 * r.strip.v_samp[c] as usize)) * cols + x]
    }

    fn gather(&mut self, r: &ScanlineReader<'_>, row: usize) -> Result<()> {
        for c in 0..r.num_components as usize {
            let s = &r.strip;
            let (h, v) = (s.h_samp[c] as usize, s.v_samp[c] as usize);
            if h != s.max_h_samp as usize || v * 8 != s.mcu_height {
                continue;
            }
            for y in row * v..(row + 1) * v {
                for x in 0..s.mcu_cols() * h {
                    if x % 128 == 0 {
                        r.stop.check()?;
                    }
                    let coeff = natural(self.block(r, c, x, y));
                    self.stats.gather_block(c, &coeff);
                }
            }
            if row % 4 == 3 {
                self.bias[c] = self.stats.compute_biases(c);
            }
        }
        Ok(())
    }

    fn prepare(&mut self, r: &mut ScanlineReader<'_>, row: usize) -> Result<()> {
        let total = (r.height as usize).div_ceil(r.strip.mcu_height);
        while self.loaded < total.min(row + 2) {
            let i = self.loaded;
            if r.stored_coeffs.is_none() {
                // The end-of-scan check reads the MCU row being decoded.
                r.current_mcu_row = i;
                r.decode_blocks(|s, c, x, h, v, block, _, _| {
                    let (hs, vs) = (s.h_samp[c] as usize, s.v_samp[c] as usize);
                    self.ring[c][((i % 3 * vs + v) * s.mcu_cols() + x) * hs + h] = *block;
                })?;
            }
            // Chroma lookahead cannot advance the bias for the current row.
            if r.strip.output_target.uses_dequant_bias() && i > 0 {
                self.gather(r, i - 1)?;
            }
            self.loaded += 1;
        }
        if r.strip.output_target.uses_dequant_bias() && row + 1 == total {
            self.gather(r, row)?;
        }
        Ok(())
    }

    fn render(&mut self, r: &mut ScanlineReader<'_>, y: usize) -> Result<()> {
        let orient = r.float_orientation;
        let dims = (r.width, r.height);
        let out = orient.output_dimensions(r.width, r.height);
        let (sx, sy) = orient.inverse().map_pixel_coordinates((0, y as u32), out);
        let (mw, mh) = (r.strip.max_h_samp as usize * 8, r.strip.mcu_height);
        let x0 = sx as usize / mw * mw;
        let y0 = sy as usize / mh * mh;
        let src = (r.width as usize, r.height as usize);
        let end_x = (x0 + mw).min(src.0);
        let end_y = (y0 + mh).min(src.1);
        let start = orient.map_pixel_coordinates((x0 as u32, y0 as u32), dims).1;
        let last = orient
            .map_pixel_coordinates(((end_x - 1) as u32, (end_y - 1) as u32), dims)
            .1;
        self.start = start.min(last) as usize;
        self.end = start.max(last) as usize + 1;
        if orient == Orientation::Identity {
            self.prepare(r, y0 / mh)?;
        }
        let quant = r.resolve_quant_tables()?;
        let (xs, ys) = if orient.swaps_axes() {
            (x0..end_x, 0..src.1)
        } else {
            (0..src.0, y0..end_y)
        };
        for ty in ys.clone().step_by(mh) {
            if !self.checkpoints.is_empty() {
                self.bias = self.checkpoints[(ty / mh + 1) / 4];
            }
            for tx in xs.clone().step_by(128) {
                r.stop.check()?;
                let w = 128.min(xs.end - tx);
                let h = mh.min(ys.end - ty);
                // Gray of a YCbCr frame needs only the Y plane.
                let planes = if self.luma && r.color_model == ColorModel::YCbCr {
                    1
                } else {
                    r.num_components as usize
                };
                for (c, q) in quant.iter().enumerate().take(planes) {
                    self.plane(r, c, q, (tx, ty), (w, h))?;
                }
                let [a, b, c] = &self.planes;
                let count = w * h;
                let rgb = &mut self.rgb[..count * 3];
                match r.color_model {
                    // The Y plane of a YCbCr frame takes the gray path.
                    ColorModel::Gray | ColorModel::YCbCr
                        if r.color_model == ColorModel::Gray || self.luma =>
                    {
                        // Match the normalized vector body and scalar tail of
                        // gray_f32_to_gray_f32 at the *image* boundary.
                        let tail = (src.0 * src.1) / 8 * 8;
                        for (j, row) in rgb.chunks_exact_mut(w * 3).enumerate() {
                            let start = (ty + j) * src.0 + tx;
                            for (x, p) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                                let t = a[j * w + x] + 128.;
                                p.fill(if start + x >= tail {
                                    t / 255.
                                } else {
                                    t * (1. / 255.)
                                });
                            }
                        }
                    }
                    ColorModel::Rgb if self.luma => {
                        for (i, p) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                            let [red, green, blue] = [a[i], b[i], c[i]].map(|v| (v + 128.) / 255.);
                            p.fill(YCBCR_R_TO_Y * red + YCBCR_G_TO_Y * green + YCBCR_B_TO_Y * blue);
                        }
                    }
                    ColorModel::Rgb => {
                        for (i, p) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                            *p = [a[i], b[i], c[i]].map(|v| (v + 128.) / 255.);
                        }
                    }
                    _ => crate::color::ycbcr_planes_f32_to_rgb_f32(
                        &a[..count],
                        &b[..count],
                        &c[..count],
                        rgb,
                    ),
                }
                if !self.encoded {
                    if r.output.is_some() {
                        linear_srgb::default::srgb_to_linear_extended_slice(rgb);
                    } else {
                        crate::color::icc::srgb_to_linear_inplace(rgb);
                    }
                }
                if orient == Orientation::Identity {
                    for (j, row) in rgb.chunks_exact(w * 3).enumerate() {
                        let off = (j * src.0 + tx) * 3;
                        self.band[off..off + row.len()].copy_from_slice(row);
                    }
                    continue;
                }
                for (i, p) in rgb.as_chunks::<3>().0.iter().enumerate() {
                    let (dx, dy) = orient
                        .map_pixel_coordinates(((tx + i % w) as u32, (ty + i / w) as u32), dims);
                    let off = ((dy as usize - self.start) * out.0 as usize + dx as usize) * 3;
                    self.band[off..off + 3].copy_from_slice(p);
                }
            }
        }
        Ok(())
    }

    fn plane(
        &mut self,
        r: &ScanlineReader<'_>,
        c: usize,
        q: &[u16; 64],
        (x, y): (usize, usize),
        (w, h): (usize, usize),
    ) -> Result<()> {
        let s = &r.strip;
        let sx = (s.max_h_samp / s.h_samp[c]) as usize;
        let sy = s.mcu_height / (8 * s.v_samp[c] as usize);
        // Include neighbors only along interpolated axes. Keep the true
        // first and last columns so the kernel uses the same edge rules.
        let bounds = |pos: usize, n: usize, scale: usize, limit: usize| {
            let halo = usize::from(scale > 1);
            let first = (pos / scale / 8).saturating_sub(halo);
            let end = ((pos + n).div_ceil(scale * 8) + halo).min(limit.div_ceil(scale * 8));
            (first, end, (end - first) * 8, pos - first * 8 * scale)
        };
        let (bx, ex, stride, left) = bounds(x, w, sx, r.width as usize);
        let (by, ey, rows, top) = bounds(y, h, sy, r.height as usize);
        for j in by..ey {
            for i in bx..ex {
                let coeff = natural(self.block(r, c, i, j));
                idct_block_f32_into_plane(
                    &coeff,
                    q,
                    &self.bias[c],
                    false,
                    s.output_target.uses_dequant_bias(),
                    &mut self.native,
                    stride,
                    (i - bx) * 8,
                    (j - by) * 8,
                    8,
                    8,
                );
            }
        }
        let visible_w = stride.min((r.width as usize).div_ceil(sx) - bx * 8);
        let visible_h = rows.min((r.height as usize).div_ceil(sy) - by * 8);
        for row in self.native[..visible_h * stride].chunks_exact_mut(stride) {
            let edge = row[visible_w - 1];
            row[visible_w..].fill(edge);
        }
        for j in visible_h..rows {
            self.native
                .copy_within((visible_h - 1) * stride..visible_h * stride, j * stride);
        }
        if (sx, sy) == (1, 1) {
            // Full resolution: both kernels would copy these samples as is.
            for j in 0..h {
                let off = (j + top) * stride + left;
                self.planes[c][j * w..(j + 1) * w].copy_from_slice(&self.native[off..off + w]);
            }
            return Ok(());
        }
        let expand = match s.chroma_upsampling {
            ChromaUpsampling::Triangle => upsample_libjpeg_f32_into_stopped,
            ChromaUpsampling::NearestNeighbor => upsample_nearest_f32_stopped,
        };
        // Only the tile's rows: rows above it are context, not output.
        expand(
            &self.native[..stride * rows],
            stride,
            rows,
            &mut self.expanded[..(left + w) * h],
            left + w,
            top..top + h,
            sx,
            sy,
            r.stop,
        )?;
        for j in 0..h {
            let off = j * (left + w) + left;
            self.planes[c][j * w..(j + 1) * w].copy_from_slice(&self.expanded[off..off + w]);
        }
        Ok(())
    }
}
