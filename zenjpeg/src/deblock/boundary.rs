//! H.264-style 4-tap boundary deblocking filter.
//!
//! Operates in the pixel domain, on f32 planes or interleaved u8 rows. At
//! every 8-pixel block boundary,
//! applies a [1, 3, 3, 1]/8 weighted average to the two pixels straddling the
//! boundary, subject to a discontinuity threshold and maximum delta clamp.
//!
//! The filter runs two passes: vertical boundaries (columns at multiples of 8)
//! then horizontal boundaries (rows at multiples of 8).

/// Configuration for boundary deblocking strength.
#[derive(Debug, Clone, Copy)]
pub struct BoundaryStrength {
    /// Maximum pixel adjustment magnitude. Derived from DC quantization step.
    pub max_delta: f32,
    /// Discontinuity threshold below which no filtering occurs.
    pub threshold: f32,
}

impl BoundaryStrength {
    /// Compute strength from the DC quantization value of the component's quant table.
    ///
    /// Formula: `strength = dc_quant * 0.25`, capped at 12.0.
    /// Threshold: `strength * 0.4`.
    #[must_use]
    pub fn from_dc_quant(dc_quant: u16) -> Self {
        let strength = (dc_quant as f32 * 0.25).min(12.0);
        Self {
            max_delta: strength,
            threshold: strength * 0.4,
        }
    }
}

/// Apply 4-tap boundary deblocking to a single f32 plane in-place.
///
/// The plane is `width * height` contiguous f32 values in row-major order,
/// representing pixel values in the range [0, 255]. Block boundaries occur
/// at every 8th column and row.
///
/// # Arguments
/// * `plane` — Mutable pixel data, length must be >= `width * height`
/// * `width` — Plane width in pixels (must be >= 16 for any filtering)
/// * `height` — Plane height in pixels (must be >= 16 for any filtering)
/// * `strength` — Filter strength parameters
///
/// # Panics
/// Panics if `plane.len() < width * height`.
pub fn filter_plane_boundary_4tap(
    plane: &mut [f32],
    width: usize,
    height: usize,
    strength: BoundaryStrength,
) {
    debug_assert!(plane.len() >= width * height);

    if strength.skips(width, height) {
        return;
    }

    filter_vertical_boundaries(plane, width, height, &strength);
    filter_horizontal_boundaries(plane, width, height, &strength);
}

/// Filter vertical boundaries (columns at multiples of 8).
///
/// For each boundary column, processes all rows. Vertical boundaries have strided
/// memory access (stride = width), so we process one row at a time with the
/// compiler's autovectorizer handling the simple arithmetic.
#[inline(never)]
fn filter_vertical_boundaries(
    plane: &mut [f32],
    width: usize,
    height: usize,
    strength: &BoundaryStrength,
) {
    let thresh = strength.threshold;
    let max_d = strength.max_delta;

    let num_boundaries = width / 8;

    for bx in 1..num_boundaries {
        let col = bx * 8;
        if col + 1 >= width || col < 2 {
            continue;
        }

        for y in 0..height {
            let base = y * width;
            let p1 = plane[base + col - 2];
            let p0 = plane[base + col - 1];
            let q0 = plane[base + col];
            let q1 = plane[base + col + 1];

            let disc = (p0 - q0).abs();
            if disc < thresh {
                continue;
            }

            // 4-tap: [1, 3, 3, 1] / 8 weighted average across boundary
            let avg = (p1 + 3.0 * p0 + 3.0 * q0 + q1) * 0.125;
            let delta_p = (avg - p0).clamp(-max_d, max_d);
            let delta_q = (avg - q0).clamp(-max_d, max_d);

            plane[base + col - 1] = (p0 + delta_p).clamp(0.0, 255.0);
            plane[base + col] = (q0 + delta_q).clamp(0.0, 255.0);
        }
    }
}

/// Filter horizontal boundaries (rows at multiples of 8).
///
/// For each boundary row, processes all columns. Horizontal boundaries have
/// contiguous memory access within each row, allowing efficient vectorization.
/// Processes columns with autovectorizable scalar loop.
#[inline(never)]
fn filter_horizontal_boundaries(
    plane: &mut [f32],
    width: usize,
    height: usize,
    strength: &BoundaryStrength,
) {
    let max_d = strength.max_delta;
    let thresh = strength.threshold;
    let num_boundaries = height / 8;

    for by in 1..num_boundaries {
        let row = by * 8;
        if row + 1 >= height || row < 2 {
            continue;
        }

        let off_p1 = (row - 2) * width;
        let off_p0 = (row - 1) * width;
        let off_q0 = row * width;
        let off_q1 = (row + 1) * width;

        for x in 0..width {
            let p0 = plane[off_p0 + x];
            let q0 = plane[off_q0 + x];

            let disc = (p0 - q0).abs();
            if disc < thresh {
                continue;
            }

            let p1 = plane[off_p1 + x];
            let q1 = plane[off_q1 + x];

            let avg = (p1 + 3.0 * p0 + 3.0 * q0 + q1) * 0.125;
            let delta_p = (avg - p0).clamp(-max_d, max_d);
            let delta_q = (avg - q0).clamp(-max_d, max_d);

            plane[off_p0 + x] = (p0 + delta_p).clamp(0.0, 255.0);
            plane[off_q0 + x] = (q0 + delta_q).clamp(0.0, 255.0);
        }
    }
}

/// Apply 4-tap boundary deblocking to interleaved u8 pixel data in-place.
///
/// Operates on packed multi-channel data (e.g., RGB or RGBA) by filtering each
/// channel independently at 8-pixel block boundaries. This is the post-decode
/// variant for the streaming path where pixel data is already in interleaved u8
/// format rather than per-component f32 planes.
///
/// The filter runs two passes: vertical boundaries (columns at multiples of 8)
/// then horizontal boundaries (rows at multiples of 8). Within each pass, all
/// channels at a given boundary pixel are processed independently.
///
/// # Arguments
/// * `pixels` — Mutable pixel data in row-major, channel-interleaved order
///   (e.g., `[R,G,B, R,G,B, ...]`). Length must be >= `width * height * channels`.
/// * `width` — Image width in pixels (not bytes)
/// * `height` — Image height in pixels
/// * `channels` — Number of channels per pixel (e.g., 3 for RGB, 4 for RGBA)
/// * `strength` — Filter strength parameters (derived from DC quantization value)
///
/// # Panics
/// Panics if `pixels.len() < width * height * channels`.
pub fn filter_interleaved_u8_boundary_4tap(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    channels: usize,
    strength: BoundaryStrength,
) {
    debug_assert!(pixels.len() >= width * height * channels);

    if strength.skips(width, height) || channels == 0 {
        return;
    }

    let taps = Taps::new(&strength);
    let stride = width * channels;
    for row in pixels[..stride * height].chunks_exact_mut(stride) {
        filter_row_vertical_u8(row, width, channels, &taps);
    }
    for edge in (8..height / 8 * 8).step_by(8) {
        let rows = &mut pixels[(edge - 2) * stride..(edge + 2) * stride];
        let (p, q) = rows.split_at_mut(2 * stride);
        let (p1, p0) = p.split_at_mut(stride);
        let (q0, q1) = q.split_at_mut(stride);
        filter_rows_horizontal_u8(p1, p0, q0, q1, &taps);
    }
}

impl BoundaryStrength {
    /// Whether the interleaved filter leaves a `width` x `height` image as is:
    /// a step under half a level, or no block boundary inside one of the axes.
    pub(crate) fn skips(&self, width: usize, height: usize) -> bool {
        // Incomparable (NaN) strengths skip too.
        self.max_delta
            .partial_cmp(&0.5)
            .is_none_or(core::cmp::Ordering::is_lt)
            || width < 16
            || height < 16
    }
}

/// [`BoundaryStrength`] for u8 samples, in eighths of a level.
///
/// Every value of the `[1, 3, 3, 1] / 8` average is a whole number of eighths,
/// so the integer filter equals the float one exactly (for any strength
/// [`BoundaryStrength::from_dc_quant`] returns) and vectorizes as 16-bit lanes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Taps {
    /// Pairs at least this far apart are filtered: `ceil(threshold)`.
    min_step: i16,
    /// Largest move up, `floor(8 * max_delta)` eighths.
    up: i16,
    /// Largest move down, `8 * ceil(max_delta)` eighths: truncation rounds a
    /// fractional move down by a whole level.
    down: i16,
}

impl Taps {
    pub(crate) fn new(strength: &BoundaryStrength) -> Self {
        let eighths = |v: f32| (v.max(0.0) * 8.0).min(2040.0) as i16;
        let m = strength.max_delta;
        Self {
            min_step: strength.threshold.ceil().clamp(0.0, 256.0) as i16,
            up: eighths(m),
            down: eighths(m.ceil()),
        }
    }
}

/// The filter of one sample pair across an edge: both samples move toward the
/// `[1, 3, 3, 1] / 8` average, by at most the strength, and truncate; pairs
/// closer than the threshold stay. Branch-free so the row loops vectorize.
#[inline(always)]
fn tap(p1: u8, p0: u8, q0: u8, q1: u8, taps: &Taps) -> (u8, u8) {
    let (p1, p0, q0, q1) = (p1 as i16, p0 as i16, q0 as i16, q1 as i16);
    let sum = p1 + 3 * p0 + 3 * q0 + q1;
    let moved = |x: i16| {
        let target = 8 * x + (sum - 8 * x).clamp(-taps.down, taps.up);
        (target.clamp(0, 2040) >> 3) as u8
    };
    let filter = (p0 - q0).abs() >= taps.min_step;
    (
        if filter { moved(p0) } else { p0 as u8 },
        if filter { moved(q0) } else { q0 as u8 },
    )
}

/// The vertical edges (columns 8, 16, ... below the last whole block) of one
/// interleaved u8 row. Rows are independent, so a strip reader can filter
/// each row as it converts it.
///
/// The samples around each edge are gathered into four contiguous columns, so
/// the vertical edges use the vectorized horizontal kernel.
pub(crate) fn filter_row_vertical_u8(row: &mut [u8], width: usize, channels: usize, taps: &Taps) {
    fn edges<const C: usize>(row: &mut [u8], width: usize, taps: &Taps) {
        const BATCH: usize = 64;
        let px = row.as_chunks_mut::<C>().0;
        let end = width / 8 * 8;
        let mut col = 8;
        while col < end {
            let n = ((end - col) / 8).min(BATCH);
            let mut side = [[[0u8; C]; BATCH]; 4];
            for (k, x) in (col..col + 8 * n).step_by(8).enumerate() {
                for (s, column) in side.iter_mut().enumerate() {
                    column[k] = px[x + s - 2];
                }
            }
            let [p1, p0, q0, q1] = &mut side;
            let len = n * C;
            filter_rows_horizontal_u8(
                &p1.as_flattened()[..len],
                &mut p0.as_flattened_mut()[..len],
                &mut q0.as_flattened_mut()[..len],
                &q1.as_flattened()[..len],
                taps,
            );
            for (k, x) in (col..col + 8 * n).step_by(8).enumerate() {
                px[x - 1] = p0[k];
                px[x] = q0[k];
            }
            col += 8 * n;
        }
    }
    match channels {
        1 => edges::<1>(row, width, taps),
        3 => edges::<3>(row, width, taps),
        4 => edges::<4>(row, width, taps),
        _ => {
            for col in (8..width / 8 * 8).step_by(8) {
                for c in 0..channels {
                    let at = |x: usize| x * channels + c;
                    (row[at(col - 1)], row[at(col)]) = tap(
                        row[at(col - 2)],
                        row[at(col - 1)],
                        row[at(col)],
                        row[at(col + 1)],
                        taps,
                    );
                }
            }
        }
    }
}

/// One horizontal edge: `p1`, `p0` are the two rows above it, `q0`, `q1`
/// the two below, all the same length.
pub(crate) fn filter_rows_horizontal_u8(
    p1: &[u8],
    p0: &mut [u8],
    q0: &mut [u8],
    q1: &[u8],
    taps: &Taps,
) {
    let n = p0.len();
    let (p1, q0, q1) = (&p1[..n], &mut q0[..n], &q1[..n]);
    for i in 0..n {
        (p0[i], q0[i]) = tap(p1[i], p0[i], q0[i], q1[i], taps);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_filter_without_channels_is_a_no_op() {
        let image: Vec<u8> = (0..32 * 32).map(|i| (i / 8 % 7 * 30) as u8).collect();
        let mut pixels = image.clone();
        let strength = BoundaryStrength::from_dc_quant(64);
        filter_interleaved_u8_boundary_4tap(&mut pixels, 32, 32, 0, strength);
        assert_eq!(pixels, image);
    }

    #[test]
    fn test_no_filter_below_threshold() {
        // Smooth plane — no discontinuities
        let mut plane = vec![128.0f32; 32 * 32];
        let strength = BoundaryStrength::from_dc_quant(20);
        filter_plane_boundary_4tap(&mut plane, 32, 32, strength);
        assert!(plane.iter().all(|&v| (v - 128.0).abs() < 0.001));
    }

    #[test]
    fn test_filter_at_boundary() {
        // 32x32 plane with sharp step at column 8
        let mut plane = vec![0.0f32; 32 * 32];
        for y in 0..32 {
            for x in 0..32 {
                plane[y * 32 + x] = if x < 8 { 50.0 } else { 200.0 };
            }
        }

        let strength = BoundaryStrength::from_dc_quant(20);
        filter_plane_boundary_4tap(&mut plane, 32, 32, strength);

        // Pixels at boundary should be pulled toward each other
        let p0 = plane[2 * 32 + 7]; // col 7
        let q0 = plane[2 * 32 + 8]; // col 8
        assert!(p0 > 50.0, "p0 should increase: {p0}");
        assert!(q0 < 200.0, "q0 should decrease: {q0}");
    }

    #[test]
    fn test_horizontal_boundary() {
        // 32x32 plane with sharp step at row 8
        let mut plane = vec![0.0f32; 32 * 32];
        for y in 0..32 {
            for x in 0..32 {
                plane[y * 32 + x] = if y < 8 { 50.0 } else { 200.0 };
            }
        }

        let strength = BoundaryStrength::from_dc_quant(20);
        filter_plane_boundary_4tap(&mut plane, 32, 32, strength);

        // Pixels at boundary should be pulled toward each other
        let p0 = plane[7 * 32 + 5]; // row 7
        let q0 = plane[8 * 32 + 5]; // row 8
        assert!(p0 > 50.0, "p0 should increase: {p0}");
        assert!(q0 < 200.0, "q0 should decrease: {q0}");
    }

    #[test]
    fn test_strength_from_dc_quant() {
        let s = BoundaryStrength::from_dc_quant(40);
        assert!((s.max_delta - 10.0).abs() < 0.001);
        assert!((s.threshold - 4.0).abs() < 0.001);

        // Capped at 12
        let s = BoundaryStrength::from_dc_quant(100);
        assert!((s.max_delta - 12.0).abs() < 0.001);
    }

    /// The interleaved filter before it was split into row kernels, verbatim:
    /// branchy, vertical boundaries outer and rows inner.
    fn reference_u8(px: &mut [u8], w: usize, h: usize, ch: usize, s: BoundaryStrength) {
        if s.max_delta < 0.5 || w < 16 || h < 16 || ch == 0 {
            return;
        }
        let (t, m, stride) = (s.threshold, s.max_delta, w * ch);
        let mut tap = |i0: usize, i1: usize, i2: usize, i3: usize| {
            let [p1, p0, q0, q1] = [i0, i1, i2, i3].map(|i| px[i] as f32);
            if (p0 - q0).abs() < t {
                return;
            }
            let avg = (p1 + 3.0 * p0 + 3.0 * q0 + q1) * 0.125;
            px[i1] = (p0 + (avg - p0).clamp(-m, m)).clamp(0.0, 255.0) as u8;
            px[i2] = (q0 + (avg - q0).clamp(-m, m)).clamp(0.0, 255.0) as u8;
        };
        for bx in 1..w / 8 {
            let col = bx * 8;
            for y in 0..h {
                for c in 0..ch {
                    let at = |x: usize| y * stride + x * ch + c;
                    tap(at(col - 2), at(col - 1), at(col), at(col + 1));
                }
            }
        }
        for by in 1..h / 8 {
            let row = by * 8;
            for x in 0..w * ch {
                tap(
                    (row - 2) * stride + x,
                    (row - 1) * stride + x,
                    row * stride + x,
                    (row + 1) * stride + x,
                );
            }
        }
    }

    /// The row kernels (vectorizable, rows outer) change no output: random
    /// blocky images of every size class, 1 to 5 channels, every DC strength
    /// from below the cut-off to the cap, and the 0/255 clamps.
    #[test]
    fn interleaved_filter_matches_the_reference_bit_for_bit() {
        let mut state = 0x2545_f491_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut cases = 0;
        for (w, h) in [
            (16usize, 16usize),
            (17, 23),
            (64, 48),
            (77, 61),
            (15, 40),
            (40, 15),
            (130, 9),
        ] {
            for ch in 1..=5 {
                let custom = |max_delta, threshold| BoundaryStrength {
                    max_delta,
                    threshold,
                };
                let strengths = [1u16, 2, 3, 8, 20, 47, 100]
                    .map(BoundaryStrength::from_dc_quant)
                    .into_iter()
                    .chain([
                        custom(3.3, 1.7),
                        custom(3.05, 1.0),
                        custom(0.6, 0.0),
                        custom(2.875, -1.0),
                        custom(7.0, f32::NAN),
                        custom(12.5, 300.0),
                        custom(255.0, 0.2),
                    ]);
                for s in strengths {
                    let levels: Vec<u8> = (0..w * h * ch).map(|_| next() as u8).collect();
                    let px: Vec<u8> = (0..w * h * ch)
                        .map(|i| {
                            let (x, y, c) = ((i / ch) % w, i / ch / w, i % ch);
                            let level = levels[((y / 8) * w.div_ceil(8) + x / 8) * ch + c];
                            match next() % 16 {
                                0 => 0,
                                1 => 255,
                                n => level.saturating_add(n as u8 * 3),
                            }
                        })
                        .collect();
                    let (mut a, mut b) = (px.clone(), px.clone());
                    reference_u8(&mut a, w, h, ch, s);
                    filter_interleaved_u8_boundary_4tap(&mut b, w, h, ch, s);
                    assert_eq!(a, b, "{w}x{h} x{ch} {s:?}");
                    cases += usize::from(a != px);
                    let mut c = px.clone();
                    filter_interleaved_u8_boundary_4tap(&mut c, w, h, ch, custom(f32::NAN, 1.0));
                    assert_eq!(c, px, "a NaN strength changes nothing");
                }
            }
        }
        assert!(cases > 100, "the filter changed only {cases} images");
    }

    #[test]
    fn test_small_plane_skipped() {
        let mut plane = vec![128.0f32; 8 * 8];
        let strength = BoundaryStrength::from_dc_quant(20);
        filter_plane_boundary_4tap(&mut plane, 8, 8, strength);
        assert!(plane.iter().all(|&v| (v - 128.0).abs() < 0.001));
    }

    #[test]
    fn test_nan_max_delta_skipped_on_f32_plane() {
        let orig: Vec<f32> = (0..16 * 16).map(|i| (i % 256) as f32).collect();
        let mut plane = orig.clone();
        filter_plane_boundary_4tap(
            &mut plane,
            16,
            16,
            BoundaryStrength {
                max_delta: f32::NAN,
                threshold: 1.0,
            },
        );
        assert_eq!(plane, orig);
    }
}
