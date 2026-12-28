//! Pixel-exact local spatial reconstructor for [`super::PatchRdo`].
//!
//! Maintains decoded spatial planes matching `zenjpeg::decoder`'s default IDCT,
//! triangle chroma upsampling, and color transform across `YCbCr`, `QYbr`,
//! `XYB`, `Grayscale`, and `RGB`. Modifying a single 8×8 block requires one
//! IDCT and re-rendering only its affected `8×8`..`18×18` RGB8 rectangle into
//! a stack buffer (zero heap allocations per probe).

use alloc::vec::Vec;

use zenpixels::PixelRect;

use crate::color::qybr::qybr_i16_to_rgb_u8;
use crate::color::xyb::scaled_xyb_to_srgb;
use crate::color::ycbcr::ycbcr_to_rgb;
use crate::decode::idct::inverse_dct_8x8;
use crate::decode::idct_int::{idct_int_libjpeg_auto, idct_int_q3_auto};
use crate::encode::config::ComputedConfig;
use crate::encode::encoder_types::{QYbrSubsampling, XybSubsampling};
use crate::encode::layout::LayoutParams;
use crate::encode::strip::StripProcessorOutput;
use crate::error::Result;
use crate::foundation::alloc::{checked_size_2d, try_with_capacity};
use crate::foundation::consts::{DCT_BLOCK_SIZE, JPEG_ZIGZAG_ORDER};
use crate::quant::QuantTable;
use crate::types::Subsampling;

/// Stack-allocated backup of one 8×8 spatial block for O(1) rollback.
pub(super) struct SavedBlock {
    i16_blk: [i16; DCT_BLOCK_SIZE],
    f32_blk: [f32; DCT_BLOCK_SIZE],
}

/// Compact plane storage for `i16`-domain modes (`YCbCr`, `QYbr`, `Gray`, `Rgb`)
/// vs `f32`-domain `XYB`.
enum I16ColorSpace {
    YCbCr {
        subsampling: Subsampling,
        cw: usize,
        ch: usize,
    },
    QYbr {
        by_subsampled: bool,
        bw: usize,
        bh: usize,
    },
    Gray,
    Rgb,
}

enum ReconPlanes {
    I16 {
        /// Up to 3 planes (`[p0, p1, p2]`; `p1`/`p2` empty for `Gray`).
        data: [Vec<i16>; 3],
        /// `(blocks_w, blocks_h)` per plane.
        dims: [(usize, usize); 3],
        q3: bool,
        space: I16ColorSpace,
    },
    Xyb {
        data: [Vec<f32>; 3],
        dims: [(usize, usize); 3],
        b_subsampled: bool,
        bw: usize,
        bh: usize,
    },
}

pub(super) struct PlaneReconstructor {
    width: usize,
    height: usize,
    planes: ReconPlanes,
}

impl PlaneReconstructor {
    pub(super) fn new_from_blocks(
        config: &ComputedConfig,
        y_quant: &QuantTable,
        cb_quant: &QuantTable,
        cr_quant: &QuantTable,
        layout: &LayoutParams,
        strip: &StripProcessorOutput,
    ) -> Result<(Self, Vec<u8>)> {
        let width = layout.width;
        let height = layout.height;
        let y_bw = layout.y_blocks_w;
        let y_bh = layout.y_blocks_h;
        let y_len = checked_size_2d(y_bw * 8, y_bh * 8)?;

        let planes = if config.writes_gray() {
            let mut y = try_zeroed::<i16>(y_len, "patch_rdo gray plane")?;
            fill_i16_plane(&mut y, y_bw, y_bh, &strip.y_blocks, &y_quant.values, false);
            ReconPlanes::I16 {
                data: [y, Vec::new(), Vec::new()],
                dims: [(y_bw, y_bh), (0, 0), (0, 0)],
                q3: false,
                space: I16ColorSpace::Gray,
            }
        } else if config.use_rgb {
            let mut r = try_zeroed::<i16>(y_len, "patch_rdo rgb r")?;
            let mut g = try_zeroed::<i16>(y_len, "patch_rdo rgb g")?;
            let mut b = try_zeroed::<i16>(y_len, "patch_rdo rgb b")?;
            fill_i16_plane(&mut r, y_bw, y_bh, &strip.y_blocks, &y_quant.values, false);
            fill_i16_plane(
                &mut g,
                y_bw,
                y_bh,
                &strip.cb_blocks,
                &cb_quant.values,
                false,
            );
            fill_i16_plane(
                &mut b,
                y_bw,
                y_bh,
                &strip.cr_blocks,
                &cr_quant.values,
                false,
            );
            ReconPlanes::I16 {
                data: [r, g, b],
                dims: [(y_bw, y_bh), (y_bw, y_bh), (y_bw, y_bh)],
                q3: false,
                space: I16ColorSpace::Rgb,
            }
        } else if config.use_qybr {
            let by_subsampled = config.qybr_subsampling == QYbrSubsampling::ByQuarter;
            let b_bw = layout.b_blocks_w;
            let b_bh = layout.b_blocks_h;
            let b_len = checked_size_2d(b_bw * 8, b_bh * 8)?;
            let mut y = try_zeroed::<i16>(y_len, "patch_rdo qybr y")?;
            let mut rg = try_zeroed::<i16>(y_len, "patch_rdo qybr rg")?;
            let mut by = try_zeroed::<i16>(b_len, "patch_rdo qybr by")?;
            fill_i16_plane(&mut y, y_bw, y_bh, &strip.y_blocks, &y_quant.values, true);
            fill_i16_plane(
                &mut rg,
                y_bw,
                y_bh,
                &strip.cb_blocks,
                &cb_quant.values,
                true,
            );
            fill_i16_plane(
                &mut by,
                b_bw,
                b_bh,
                &strip.cr_blocks,
                &cr_quant.values,
                true,
            );
            ReconPlanes::I16 {
                data: [y, rg, by],
                dims: [(y_bw, y_bh), (y_bw, y_bh), (b_bw, b_bh)],
                q3: true,
                space: I16ColorSpace::QYbr {
                    by_subsampled,
                    bw: if by_subsampled {
                        width.div_ceil(2)
                    } else {
                        width
                    },
                    bh: if by_subsampled {
                        height.div_ceil(2)
                    } else {
                        height
                    },
                },
            }
        } else if config.use_xyb {
            let b_subsampled = config.xyb_subsampling == XybSubsampling::BQuarter;
            let b_bw = layout.b_blocks_w;
            let b_bh = layout.b_blocks_h;
            let b_len = checked_size_2d(b_bw * 8, b_bh * 8)?;
            let mut x = try_zeroed::<f32>(y_len, "patch_rdo xyb x")?;
            let mut y = try_zeroed::<f32>(y_len, "patch_rdo xyb y")?;
            let mut b = try_zeroed::<f32>(b_len, "patch_rdo xyb b")?;
            fill_f32_plane(&mut x, y_bw, y_bh, &strip.y_blocks, &y_quant.values);
            fill_f32_plane(&mut y, y_bw, y_bh, &strip.cb_blocks, &cb_quant.values);
            fill_f32_plane(&mut b, b_bw, b_bh, &strip.cr_blocks, &cr_quant.values);
            ReconPlanes::Xyb {
                data: [x, y, b],
                dims: [(y_bw, y_bh), (y_bw, y_bh), (b_bw, b_bh)],
                b_subsampled,
                bw: if b_subsampled {
                    width.div_ceil(2)
                } else {
                    width
                },
                bh: if b_subsampled {
                    height.div_ceil(2)
                } else {
                    height
                },
            }
        } else {
            let c_bw = layout.c_blocks_w;
            let c_bh = layout.c_blocks_h;
            let c_len = checked_size_2d(c_bw * 8, c_bh * 8)?;
            let mut y = try_zeroed::<i16>(y_len, "patch_rdo y")?;
            let mut cb = try_zeroed::<i16>(c_len, "patch_rdo cb")?;
            let mut cr = try_zeroed::<i16>(c_len, "patch_rdo cr")?;
            fill_i16_plane(&mut y, y_bw, y_bh, &strip.y_blocks, &y_quant.values, false);
            fill_i16_plane(
                &mut cb,
                c_bw,
                c_bh,
                &strip.cb_blocks,
                &cb_quant.values,
                false,
            );
            fill_i16_plane(
                &mut cr,
                c_bw,
                c_bh,
                &strip.cr_blocks,
                &cr_quant.values,
                false,
            );
            let (cw, ch) = match layout.subsampling {
                Subsampling::S444 => (width, height),
                Subsampling::S422 => (width.div_ceil(2), height),
                Subsampling::S440 => (width, height.div_ceil(2)),
                Subsampling::S420 => (width.div_ceil(2), height.div_ceil(2)),
            };
            ReconPlanes::I16 {
                data: [y, cb, cr],
                dims: [(y_bw, y_bh), (c_bw, c_bh), (c_bw, c_bh)],
                q3: false,
                space: I16ColorSpace::YCbCr {
                    subsampling: layout.subsampling,
                    cw,
                    ch,
                },
            }
        };

        let recon = Self {
            width,
            height,
            planes,
        };
        let rgb_len = checked_size_2d(checked_size_2d(width, height)?, 3)?;
        let mut baseline_rgb = try_with_capacity(rgb_len, "patch_rdo baseline rgb")?;
        baseline_rgb.resize(rgb_len, 0);
        recon.render_rect_rgb8(
            PixelRect::new(0, 0, width as u32, height as u32),
            &mut baseline_rgb,
        );
        Ok((recon, baseline_rgb))
    }

    pub(super) fn plane_block_dims(&self, plane_idx: usize) -> (usize, usize) {
        match &self.planes {
            ReconPlanes::I16 { dims, .. } | ReconPlanes::Xyb { dims, .. } => dims[plane_idx],
        }
    }

    pub(super) fn affected_rect(&self, plane_idx: usize, bx: usize, by: usize) -> PixelRect {
        let (hs, vs) = match &self.planes {
            ReconPlanes::I16 {
                space: I16ColorSpace::YCbCr { subsampling, .. },
                ..
            } if plane_idx > 0 => match subsampling {
                Subsampling::S444 => (1usize, 1usize),
                Subsampling::S422 => (2, 1),
                Subsampling::S440 => (1, 2),
                Subsampling::S420 => (2, 2),
            },
            ReconPlanes::I16 {
                space:
                    I16ColorSpace::QYbr {
                        by_subsampled: true,
                        ..
                    },
                ..
            }
            | ReconPlanes::Xyb {
                b_subsampled: true, ..
            } if plane_idx == 2 => (2, 2),
            _ => (1, 1),
        };
        let (x0, x1) = if hs == 2 {
            ((bx * 16).saturating_sub(1), (bx * 16 + 17).min(self.width))
        } else {
            (bx * 8, (bx * 8 + 8).min(self.width))
        };
        let (y0, y1) = if vs == 2 {
            ((by * 16).saturating_sub(1), (by * 16 + 17).min(self.height))
        } else {
            (by * 8, (by * 8 + 8).min(self.height))
        };
        PixelRect::new(
            x0 as u32,
            y0 as u32,
            x1.saturating_sub(x0) as u32,
            y1.saturating_sub(y0) as u32,
        )
    }

    pub(super) fn save_block(&self, plane_idx: usize, bx: usize, by: usize) -> SavedBlock {
        let mut saved = SavedBlock {
            i16_blk: [0; DCT_BLOCK_SIZE],
            f32_blk: [0.0; DCT_BLOCK_SIZE],
        };
        match &self.planes {
            ReconPlanes::I16 { data, dims, .. } => {
                saved.i16_blk = read_block_i16(&data[plane_idx], dims[plane_idx].0 * 8, bx, by);
            }
            ReconPlanes::Xyb { data, dims, .. } => {
                saved.f32_blk = read_block_f32(&data[plane_idx], dims[plane_idx].0 * 8, bx, by);
            }
        }
        saved
    }

    pub(super) fn restore_block(
        &mut self,
        plane_idx: usize,
        bx: usize,
        by: usize,
        saved: SavedBlock,
    ) {
        match &mut self.planes {
            ReconPlanes::I16 { data, dims, .. } => {
                write_block_i16(
                    &mut data[plane_idx],
                    dims[plane_idx].0 * 8,
                    bx,
                    by,
                    &saved.i16_blk,
                );
            }
            ReconPlanes::Xyb { data, dims, .. } => {
                write_block_f32(
                    &mut data[plane_idx],
                    dims[plane_idx].0 * 8,
                    bx,
                    by,
                    &saved.f32_blk,
                );
            }
        }
    }

    pub(super) fn write_block(
        &mut self,
        plane_idx: usize,
        bx: usize,
        by: usize,
        zigzag: &[i16; DCT_BLOCK_SIZE],
        qvals_natural: &[u16; DCT_BLOCK_SIZE],
    ) {
        match &mut self.planes {
            ReconPlanes::I16 { data, dims, q3, .. } => {
                let blk = idct_zigzag_i16(zigzag, qvals_natural, *q3);
                write_block_i16(&mut data[plane_idx], dims[plane_idx].0 * 8, bx, by, &blk);
            }
            ReconPlanes::Xyb { data, dims, .. } => {
                let blk = idct_zigzag_f32(zigzag, qvals_natural);
                write_block_f32(&mut data[plane_idx], dims[plane_idx].0 * 8, bx, by, &blk);
            }
        }
    }

    pub(super) fn render_rect_rgb8(&self, rect: PixelRect, out: &mut [u8]) {
        let rx0 = rect.x as usize;
        let ry0 = rect.y as usize;
        let rw = rect.width as usize;
        let rh = rect.height as usize;

        match &self.planes {
            ReconPlanes::I16 {
                data,
                dims,
                space:
                    I16ColorSpace::YCbCr {
                        subsampling,
                        cw,
                        ch,
                    },
                ..
            } => {
                let ys = dims[0].0 * 8;
                let cs = dims[1].0 * 8;
                let (y, cb, cr) = (&data[0], &data[1], &data[2]);
                let mut di = 0usize;
                for py in ry0..ry0 + rh {
                    let y_row = &y[py * ys..];
                    for px in rx0..rx0 + rw {
                        let yv = y_row[px].clamp(0, 255) as u8;
                        let (cbv, crv) = match subsampling {
                            Subsampling::S444 => {
                                let off = py * cs + px;
                                (cb[off].clamp(0, 255) as u8, cr[off].clamp(0, 255) as u8)
                            }
                            Subsampling::S420 => (
                                sample_h2v2_i16(cb, cs, *cw, *ch, px, py).clamp(0, 255) as u8,
                                sample_h2v2_i16(cr, cs, *cw, *ch, px, py).clamp(0, 255) as u8,
                            ),
                            Subsampling::S422 => (
                                sample_h2v1_i16(cb, cs, *cw, px, py).clamp(0, 255) as u8,
                                sample_h2v1_i16(cr, cs, *cw, px, py).clamp(0, 255) as u8,
                            ),
                            Subsampling::S440 => (
                                sample_h1v2_i16(cb, cs, *ch, px, py).clamp(0, 255) as u8,
                                sample_h1v2_i16(cr, cs, *ch, px, py).clamp(0, 255) as u8,
                            ),
                        };
                        let (r, g, b) = ycbcr_to_rgb(yv, cbv, crv);
                        out[di] = r;
                        out[di + 1] = g;
                        out[di + 2] = b;
                        di += 3;
                    }
                }
            }
            ReconPlanes::I16 {
                data,
                dims,
                space:
                    I16ColorSpace::QYbr {
                        by_subsampled,
                        bw,
                        bh,
                    },
                ..
            } => {
                let ys = dims[0].0 * 8;
                let bs = dims[2].0 * 8;
                let (y, rg, by) = (&data[0], &data[1], &data[2]);
                let mut di = 0usize;
                for py in ry0..ry0 + rh {
                    let y_row = &y[py * ys..];
                    let rg_row = &rg[py * ys..];
                    for px in rx0..rx0 + rw {
                        let c2 = if *by_subsampled {
                            sample_h2v2_i16(by, bs, *bw, *bh, px, py) as i16
                        } else {
                            by[py * bs + px]
                        };
                        let rgb = qybr_i16_to_rgb_u8(y_row[px], rg_row[px], c2);
                        out[di] = rgb[0];
                        out[di + 1] = rgb[1];
                        out[di + 2] = rgb[2];
                        di += 3;
                    }
                }
            }
            ReconPlanes::I16 {
                data,
                dims,
                space: I16ColorSpace::Gray,
                ..
            } => {
                let ys = dims[0].0 * 8;
                let y = &data[0];
                let mut di = 0usize;
                for py in ry0..ry0 + rh {
                    let y_row = &y[py * ys..];
                    for px in rx0..rx0 + rw {
                        let g = y_row[px].clamp(0, 255) as u8;
                        out[di] = g;
                        out[di + 1] = g;
                        out[di + 2] = g;
                        di += 3;
                    }
                }
            }
            ReconPlanes::I16 {
                data,
                dims,
                space: I16ColorSpace::Rgb,
                ..
            } => {
                let ys = dims[0].0 * 8;
                let (r, g, b) = (&data[0], &data[1], &data[2]);
                let mut di = 0usize;
                for py in ry0..ry0 + rh {
                    let row = py * ys;
                    for px in rx0..rx0 + rw {
                        out[di] = r[row + px].clamp(0, 255) as u8;
                        out[di + 1] = g[row + px].clamp(0, 255) as u8;
                        out[di + 2] = b[row + px].clamp(0, 255) as u8;
                        di += 3;
                    }
                }
            }
            ReconPlanes::Xyb {
                data,
                dims,
                b_subsampled,
                bw,
                bh,
                ..
            } => {
                let ys = dims[0].0 * 8;
                let bs = dims[2].0 * 8;
                let (x, y, b) = (&data[0], &data[1], &data[2]);
                let inv_255 = 1.0f32 / 255.0;
                let mut di = 0usize;
                for py in ry0..ry0 + rh {
                    let x_row = &x[py * ys..];
                    let y_row = &y[py * ys..];
                    for px in rx0..rx0 + rw {
                        let sx = (x_row[px] + 128.0).clamp(0.0, 255.0) * inv_255;
                        let sy = (y_row[px] + 128.0).clamp(0.0, 255.0) * inv_255;
                        let sb_raw = if *b_subsampled {
                            sample_h2v2_f32(b, bs, *bw, *bh, px, py)
                        } else {
                            b[py * bs + px]
                        };
                        let sb = (sb_raw + 128.0).clamp(0.0, 255.0) * inv_255;
                        let (r, g, bl) = scaled_xyb_to_srgb(sx, sy, sb);
                        out[di] = r;
                        out[di + 1] = g;
                        out[di + 2] = bl;
                        di += 3;
                    }
                }
            }
        }
    }
}

#[inline]
fn sample_h2v2_i16(plane: &[i16], stride: usize, cw: usize, ch: usize, x: usize, y: usize) -> i32 {
    let cx0 = (x >> 1).min(cw - 1);
    let cx1 = if (x & 1) == 0 {
        cx0.saturating_sub(1)
    } else {
        (cx0 + 1).min(cw - 1)
    };
    let cy0 = (y >> 1).min(ch - 1);
    let cy1 = if (y & 1) == 0 {
        cy0.saturating_sub(1)
    } else {
        (cy0 + 1).min(ch - 1)
    };
    let r0 = cy0 * stride;
    let r1 = cy1 * stride;
    let bias = if (x & 1) == 0 { 7 } else { 8 };
    (9 * i32::from(plane[r0 + cx0])
        + 3 * i32::from(plane[r0 + cx1])
        + 3 * i32::from(plane[r1 + cx0])
        + i32::from(plane[r1 + cx1])
        + bias)
        >> 4
}

#[inline]
fn sample_h2v1_i16(plane: &[i16], stride: usize, cw: usize, x: usize, y: usize) -> i32 {
    let cx0 = (x >> 1).min(cw - 1);
    let cx1 = if (x & 1) == 0 {
        cx0.saturating_sub(1)
    } else {
        (cx0 + 1).min(cw - 1)
    };
    let row = y * stride;
    (3 * i32::from(plane[row + cx0]) + i32::from(plane[row + cx1]) + 1 + (x & 1) as i32) >> 2
}

#[inline]
fn sample_h1v2_i16(plane: &[i16], stride: usize, ch: usize, x: usize, y: usize) -> i32 {
    let cy0 = (y >> 1).min(ch - 1);
    let cy1 = if (y & 1) == 0 {
        cy0.saturating_sub(1)
    } else {
        (cy0 + 1).min(ch - 1)
    };
    (3 * i32::from(plane[cy0 * stride + x])
        + i32::from(plane[cy1 * stride + x])
        + 1
        + (y & 1) as i32)
        >> 2
}

#[inline]
fn sample_h2v2_f32(plane: &[f32], stride: usize, cw: usize, ch: usize, x: usize, y: usize) -> f32 {
    let cx0 = (x >> 1).min(cw - 1);
    let cx1 = if (x & 1) == 0 {
        cx0.saturating_sub(1)
    } else {
        (cx0 + 1).min(cw - 1)
    };
    let cy0 = (y >> 1).min(ch - 1);
    let cy1 = if (y & 1) == 0 {
        cy0.saturating_sub(1)
    } else {
        (cy0 + 1).min(ch - 1)
    };
    let r0 = cy0 * stride;
    let r1 = cy1 * stride;
    (9.0 * plane[r0 + cx0] + 3.0 * plane[r0 + cx1] + 3.0 * plane[r1 + cx0] + plane[r1 + cx1])
        * 0.0625
}

fn idct_zigzag_i16(
    zigzag: &[i16; DCT_BLOCK_SIZE],
    qvals_natural: &[u16; DCT_BLOCK_SIZE],
    q3: bool,
) -> [i16; DCT_BLOCK_SIZE] {
    let mut coeffs = [0i32; DCT_BLOCK_SIZE];
    for (nat, &zz) in JPEG_ZIGZAG_ORDER.iter().enumerate() {
        let q = zigzag[zz as usize];
        if q != 0 {
            coeffs[nat] = i32::from(q) * i32::from(qvals_natural[nat]);
        }
    }
    let mut out = [0i16; DCT_BLOCK_SIZE];
    if q3 {
        idct_int_q3_auto(&coeffs, &mut out, 8);
    } else {
        idct_int_libjpeg_auto(&mut coeffs, &mut out, 8);
    }
    out
}

fn idct_zigzag_f32(
    zigzag: &[i16; DCT_BLOCK_SIZE],
    qvals_natural: &[u16; DCT_BLOCK_SIZE],
) -> [f32; DCT_BLOCK_SIZE] {
    let mut natural = [0.0f32; DCT_BLOCK_SIZE];
    for (nat, &zz) in JPEG_ZIGZAG_ORDER.iter().enumerate() {
        let q = zigzag[zz as usize];
        if q != 0 {
            natural[nat] = f32::from(q) * f32::from(qvals_natural[nat]);
        }
    }
    inverse_dct_8x8(&natural)
}

fn fill_i16_plane(
    plane: &mut [i16],
    bw: usize,
    bh: usize,
    blocks: &[[i16; DCT_BLOCK_SIZE]],
    qvals: &[u16; DCT_BLOCK_SIZE],
    q3: bool,
) {
    let stride = bw * 8;
    for by in 0..bh {
        for bx in 0..bw {
            let blk = idct_zigzag_i16(&blocks[by * bw + bx], qvals, q3);
            write_block_i16(plane, stride, bx, by, &blk);
        }
    }
}

fn fill_f32_plane(
    plane: &mut [f32],
    bw: usize,
    bh: usize,
    blocks: &[[i16; DCT_BLOCK_SIZE]],
    qvals: &[u16; DCT_BLOCK_SIZE],
) {
    let stride = bw * 8;
    for by in 0..bh {
        for bx in 0..bw {
            let blk = idct_zigzag_f32(&blocks[by * bw + bx], qvals);
            write_block_f32(plane, stride, bx, by, &blk);
        }
    }
}

fn read_block_i16(plane: &[i16], stride: usize, bx: usize, by: usize) -> [i16; DCT_BLOCK_SIZE] {
    let mut blk = [0i16; DCT_BLOCK_SIZE];
    let (x0, y0) = (bx * 8, by * 8);
    for r in 0..8 {
        let src = (y0 + r) * stride + x0;
        blk[r * 8..r * 8 + 8].copy_from_slice(&plane[src..src + 8]);
    }
    blk
}

fn write_block_i16(
    plane: &mut [i16],
    stride: usize,
    bx: usize,
    by: usize,
    blk: &[i16; DCT_BLOCK_SIZE],
) {
    let (x0, y0) = (bx * 8, by * 8);
    for r in 0..8 {
        let dst = (y0 + r) * stride + x0;
        plane[dst..dst + 8].copy_from_slice(&blk[r * 8..r * 8 + 8]);
    }
}

fn read_block_f32(plane: &[f32], stride: usize, bx: usize, by: usize) -> [f32; DCT_BLOCK_SIZE] {
    let mut blk = [0.0f32; DCT_BLOCK_SIZE];
    let (x0, y0) = (bx * 8, by * 8);
    for r in 0..8 {
        let src = (y0 + r) * stride + x0;
        blk[r * 8..r * 8 + 8].copy_from_slice(&plane[src..src + 8]);
    }
    blk
}

fn write_block_f32(
    plane: &mut [f32],
    stride: usize,
    bx: usize,
    by: usize,
    blk: &[f32; DCT_BLOCK_SIZE],
) {
    let (x0, y0) = (bx * 8, by * 8);
    for r in 0..8 {
        let dst = (y0 + r) * stride + x0;
        plane[dst..dst + 8].copy_from_slice(&blk[r * 8..r * 8 + 8]);
    }
}

fn try_zeroed<T: Copy + Default>(len: usize, ctx: &'static str) -> Result<Vec<T>> {
    let mut v = try_with_capacity(len, ctx)?;
    v.resize(len, T::default());
    Ok(v)
}
