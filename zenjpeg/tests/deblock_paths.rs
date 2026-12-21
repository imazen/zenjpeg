//! `Boundary4Tap` filters decoded 8-bit pixels at the 8 x 8 grid of the full
//! image, so scanline rows must equal one-shot decoding byte for byte: for
//! every 8-bit layout, crop and read batch, across MCU-row boundaries.
use enough::Unstoppable;
use imgref::ImgRefMut;
use std::sync::atomic::{AtomicU64, Ordering};
use zenjpeg::deblock::{BoundaryStrength, filter_interleaved_u8_boundary_4tap};
use zenjpeg::decoder::{CropRegion, DeblockMode, Decoder, PixelFormat};
use zenjpeg::encoder::{ChromaSubsampling as Sub, EncoderConfig, PixelLayout, XybSubsampling};

#[path = "support/jpeg_writer.rs"]
#[allow(dead_code)]
mod jpeg_writer;
use jpeg_writer::{Comp, Segment, Spec, app14, jfif};

/// Flat 8 x 8 levels plus mild noise: low quality leaves block edges for the
/// filter to act on, and the noise keeps every block's AC terms alive.
fn blocky(w: u32, h: u32, channels: usize, seed: u32) -> Vec<u8> {
    let mut state = seed;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let levels: Vec<u8> = (0..(w.div_ceil(8) * h.div_ceil(8)) as usize * channels)
        .map(|_| 40 + (next() % 170) as u8)
        .collect();
    let mut px = Vec::with_capacity(w as usize * h as usize * channels);
    for y in 0..h as usize {
        for x in 0..w as usize {
            let block = (y / 8) * w.div_ceil(8) as usize + x / 8;
            for c in 0..channels {
                px.push(levels[block * channels + c].wrapping_add((next() % 9) as u8));
            }
        }
    }
    px
}

#[derive(Clone, Copy)]
enum Kind {
    YCbCr(Sub),
    Gray,
    Xyb,
}

fn encode(w: u32, h: u32, kind: Kind, progressive: bool) -> Vec<u8> {
    let (channels, layout, config) = match kind {
        Kind::YCbCr(sub) => (3, PixelLayout::Rgb8Srgb, EncoderConfig::ycbcr(20, sub)),
        Kind::Gray => (
            1,
            PixelLayout::Gray8Srgb,
            EncoderConfig::ycbcr(20, Sub::None),
        ),
        Kind::Xyb => (
            3,
            PixelLayout::Rgb8Srgb,
            EncoderConfig::xyb(20, XybSubsampling::Full),
        ),
    };
    config
        .progressive(progressive)
        .encode_bytes(&blocky(w, h, channels, w * 31 + h), w, h, layout)
        .expect("encode")
}

const LAYOUTS: [(PixelFormat, &str, usize); 5] = [
    (PixelFormat::Rgb, "rgb8", 3),
    (PixelFormat::Rgba, "rgba8", 4),
    (PixelFormat::Bgr, "bgr8", 3),
    (PixelFormat::Bgra, "bgra8", 4),
    (PixelFormat::Gray, "gray8", 1),
];

fn decoder(deblock: DeblockMode, crop: Option<CropRegion>) -> Decoder {
    let d = Decoder::new().deblock(deblock);
    match crop {
        Some(c) => d.crop(c),
        None => d,
    }
}

fn one_shot(
    jpeg: &[u8],
    format: PixelFormat,
    deblock: DeblockMode,
    crop: Option<CropRegion>,
) -> Vec<u8> {
    try_one_shot(jpeg, format, deblock, crop).expect("decode")
}

fn try_one_shot(
    jpeg: &[u8],
    format: PixelFormat,
    deblock: DeblockMode,
    crop: Option<CropRegion>,
) -> Result<Vec<u8>, String> {
    let result = decoder(deblock, crop)
        .with_output(format)
        .decode(jpeg, Unstoppable)
        .map_err(|e| e.to_string())?;
    result.into_pixels_u8().ok_or_else(|| "no u8 pixels".into())
}

fn scanline(
    jpeg: &[u8],
    read: &str,
    bpp: usize,
    deblock: DeblockMode,
    crop: Option<CropRegion>,
) -> Vec<u8> {
    try_scanline(jpeg, read, bpp, deblock, crop).expect("scanline")
}

/// Reads in uneven batches through a padded stride.
fn try_scanline(
    jpeg: &[u8],
    read: &str,
    bpp: usize,
    deblock: DeblockMode,
    crop: Option<CropRegion>,
) -> Result<Vec<u8>, String> {
    use zenjpeg::decoder::Rows;
    let mut reader = decoder(deblock, crop)
        .with_output(match read {
            "rgb8" => Rows::Rgb8,
            "rgba8" => Rows::Rgba8,
            "bgr8" => Rows::Bgr8,
            "bgra8" => Rows::Bgra8,
            "gray8" => Rows::Gray8,
            _ => unreachable!(),
        })
        .scanline_reader(jpeg)
        .map_err(|e| e.to_string())?;
    let (w, h) = (reader.width() as usize, reader.height() as usize);
    let (row, stride) = (w * bpp, w * bpp + 3);
    let mut out = Vec::with_capacity(row * h);
    let mut buf = vec![0u8; stride * 16];
    for batch in [1, 7, 3, 16, 2].into_iter().cycle() {
        let view = ImgRefMut::new_stride(&mut buf[..], row, batch, stride);
        let n = match read {
            "rgb8" => reader.read_rows_rgb8(view),
            "rgba8" => reader.read_rows_rgba8(view),
            "bgr8" => reader.read_rows_bgr8(view),
            "bgra8" => reader.read_rows_bgra8(view),
            "gray8" => reader.read_rows_gray8(view),
            _ => unreachable!(),
        }
        .map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        for r in buf.chunks(stride).take(n) {
            out.extend_from_slice(&r[..row]);
        }
    }
    assert_eq!(out.len(), row * h, "{read}: rows delivered");
    Ok(out)
}

#[test]
fn scanline_rows_equal_one_shot_under_boundary4tap() {
    let mut failures = Vec::new();
    let mut filtered = 0;
    for (label, kind, progressive) in [
        ("baseline 4:2:0", Kind::YCbCr(Sub::Quarter), false),
        ("baseline 4:2:2", Kind::YCbCr(Sub::HalfHorizontal), false),
        ("baseline 4:4:0", Kind::YCbCr(Sub::HalfVertical), false),
        ("baseline 4:4:4", Kind::YCbCr(Sub::None), false),
        ("progressive 4:2:0", Kind::YCbCr(Sub::Quarter), true),
        ("baseline gray", Kind::Gray, false),
        ("baseline xyb", Kind::Xyb, false),
    ] {
        for (w, h) in [(77u32, 61u32), (64, 48), (16, 16), (40, 15), (130, 97)] {
            let jpeg = encode(w, h, kind, progressive);
            let mut crops = vec![None];
            for (x, y, cw, ch) in [
                (3, 5, 43, 47),
                (9, 8, 30, 33),
                (0, 15, 50, 40),
                (5, 16, 60, 41),
                (1, 17, 70, 30),
                (0, 1, 64, 47),
            ] {
                if x + cw <= w && y + ch <= h {
                    crops.push(Some(CropRegion::pixels(x, y, cw, ch)));
                }
            }
            for (crop, mode) in crops
                .into_iter()
                .flat_map(|c| [(c, DeblockMode::Boundary4Tap), (c, DeblockMode::Auto)])
            {
                for (format, read, bpp) in LAYOUTS {
                    let expected = one_shot(&jpeg, format, mode, crop);
                    if mode == DeblockMode::Auto {
                        // 8-bit Auto is Boundary4Tap at every quality.
                        let b4t = one_shot(&jpeg, format, DeblockMode::Boundary4Tap, crop);
                        if expected != b4t {
                            failures.push(format!("{label} {w}x{h} {read}: one-shot Auto"));
                        }
                    } else if crop.is_none()
                        && expected != one_shot(&jpeg, format, DeblockMode::Off, None)
                    {
                        filtered += 1;
                    }
                    let got = scanline(&jpeg, read, bpp, mode, crop);
                    let diff = expected.iter().zip(&got).filter(|(a, b)| a != b).count()
                        + expected.len().abs_diff(got.len());
                    if diff > 0 {
                        let first = expected.iter().zip(&got).position(|(a, b)| a != b);
                        failures.push(format!(
                            "{label} {w}x{h} {mode:?} crop {crop:?} {read}: {diff} of {} bytes differ, first at byte {first:?}",
                            got.len()
                        ));
                    }
                }
            }
        }
    }
    // 7 frames x 4 filterable sizes x 5 layouts; 40x15 is too short to filter.
    assert!(
        filtered >= 7 * 4 * 5,
        "the filter changed only {filtered} decodes"
    );
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Frames outside the encoder's four layouts, most of which the scanline
/// reader serves from buffered pixels: CMYK and YCCK, two components, 4:1:1,
/// fractional and asymmetric sampling, oversampled gray, RGB. On each path,
/// `Boundary4Tap` rows are that path's unfiltered image filtered whole in the
/// read's domain (RGB or gray), then cropped, so the paths agree wherever
/// their unfiltered rows do.
#[test]
fn crafted_frames_filter_whole_image_rows_in_the_read_domain() {
    let block = |c: usize, bx: usize, by: usize| {
        let mut b = [0i16; 64];
        b[0] = ((c * 37 + bx * 53 + by * 91) % 120) as i16 - 60;
        b[1] = ((bx + by + c) % 5) as i16 - 2;
        b[2] = ((bx * 3 + by) % 3) as i16 - 1;
        b
    };
    let (mut failures, mut changed) = (Vec::new(), 0);
    for (label, ids, samp, marker, dri) in [
        (
            "rgb",
            &b"RGB"[..],
            &[(1, 1), (1, 1), (1, 1)][..],
            Some(0),
            false,
        ),
        (
            "asym rgb",
            b"RGB",
            &[(2, 2), (2, 2), (1, 1)],
            Some(0),
            false,
        ),
        ("4:1:1", &[1, 2, 3], &[(4, 1), (1, 1), (1, 1)], None, false),
        (
            "3x1 over 2x1",
            &[1, 2, 3],
            &[(3, 1), (2, 1), (2, 1)],
            None,
            false,
        ),
        (
            "4:4:0 dri",
            &[1, 2, 3],
            &[(1, 2), (1, 1), (1, 1)],
            None,
            true,
        ),
        ("cmyk", &[1, 2, 3, 4], &[(1, 1); 4], Some(0), false),
        (
            "ycck",
            &[1, 2, 3, 4],
            &[(2, 2), (1, 1), (1, 1), (2, 2)],
            Some(2),
            false,
        ),
        ("two components", &[1, 2], &[(1, 1), (1, 1)], None, false),
        ("oversampled gray", &[1], &[(2, 2)], None, false),
    ] {
        let mut spec = Spec {
            width: 77,
            height: 61,
            comps: ids
                .iter()
                .zip(samp)
                .map(|(&id, &(h, v))| Comp { id, h, v })
                .collect(),
            block: &block,
            restart_interval: 0,
            quant: 16,
            segments: vec![Segment::PreFrame(match marker {
                Some(t) => app14(t),
                None => jfif(),
            })],
        };
        if dri {
            spec.restart_interval = spec.mcu_cols() as u16;
        }
        let jpeg = jpeg_writer::write(&spec);
        let strength = BoundaryStrength::from_dc_quant(16);
        for (format, read, bpp) in LAYOUTS {
            // Each path's filtered rows are its own unfiltered image, filtered
            // whole in the read's domain, then cropped.
            let paths: [(
                &str,
                &dyn Fn(DeblockMode, Option<CropRegion>) -> Result<Vec<u8>, String>,
            ); 2] = [
                ("one-shot", &|mode, crop| {
                    try_one_shot(&jpeg, format, mode, crop)
                }),
                ("scanline", &|mode, crop| {
                    try_scanline(&jpeg, read, bpp, mode, crop)
                }),
            ];
            for (path, decode) in paths {
                let off = decode(DeblockMode::Off, None);
                for crop in [None, Some(CropRegion::pixels(3, 5, 43, 47))] {
                    let on = decode(DeblockMode::Boundary4Tap, crop);
                    let note = match (&off, &on) {
                        (Ok(off), Ok(on)) => {
                            let mut whole = off.clone();
                            filter_interleaved_u8_boundary_4tap(&mut whole, 77, 61, bpp, strength);
                            let expected = match crop {
                                None => whole,
                                Some(_) => (5..52)
                                    .flat_map(|y| &whole[(y * 77 + 3) * bpp..(y * 77 + 46) * bpp])
                                    .copied()
                                    .collect(),
                            };
                            changed += usize::from(crop.is_none() && on != off);
                            if *on == expected {
                                continue;
                            }
                            let diff = expected.iter().zip(on).filter(|(a, b)| a != b).count();
                            format!("{diff} of {} bytes differ", on.len())
                        }
                        (Err(_), Err(_)) => continue,
                        (off, on) => format!("off {:?}, filtered {:?}", off.is_ok(), on.is_ok()),
                    };
                    failures.push(format!("{label} {path} crop {crop:?} {read}: {note}"));
                }
            }
        }
    }
    // 7 decodable frames x 2 paths x 4 RGB-family reads, plus gray reads.
    assert!(
        changed >= 7 * 2 * 4,
        "the filter changed only {changed} decodes"
    );
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Counts reported rows; times out from the `cancel_at`-th check on.
struct RowPulse {
    checks: AtomicU64,
    rows: AtomicU64,
    cancel_at: u64,
}
impl RowPulse {
    fn new(cancel_at: u64) -> Self {
        let (checks, rows) = (AtomicU64::new(0), AtomicU64::new(0));
        Self {
            checks,
            rows,
            cancel_at,
        }
    }
}
impl enough::Stop for RowPulse {
    fn check(&self) -> Result<(), enough::StopReason> {
        if self.checks.fetch_add(1, Ordering::Relaxed) >= self.cancel_at {
            return Err(enough::StopReason::TimedOut);
        }
        Ok(())
    }
}
impl how_far::Report for RowPulse {
    fn advance(&self, n: u64) {
        self.rows.fetch_add(n, Ordering::Relaxed);
    }
}
impl how_far::Pulse for RowPulse {
    fn split(
        &self,
        _: how_far::Execution,
        _: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        Err(how_far::PlanError::Unsupported)
    }
}

/// What a filtering reader serves and refuses. Every pixel read derives from
/// the same filtered rows: 16-bit and float reads widen them, RGB-family reads
/// share one reader, gray and colour reads do not. Native planes stay
/// unfiltered; raw components are refused, never served half-filtered.
#[test]
fn deblocked_reader_contract() {
    use zenjpeg::decoder::ErrorKind;
    let jpeg = encode(77, 61, Kind::YCbCr(Sub::Quarter), false);
    use zenjpeg::decoder::Rows;
    let reader = |mode, rows: Rows| {
        decoder(mode, None)
            .with_output(rows)
            .num_threads(1)
            .scanline_reader(&jpeg)
            .expect("scanline_reader")
    };
    let rgb8 = scanline(&jpeg, "rgb8", 3, DeblockMode::Boundary4Tap, None);
    let gray8 = scanline(&jpeg, "gray8", 1, DeblockMode::Boundary4Tap, None);
    let row = 77 * 3;

    // Compare separately declared 16-bit, float and 8-bit readers.
    let mut r = reader(DeblockMode::Boundary4Tap, Rows::Rgb16);
    let mut rgb16 = vec![rgb::RGB::<u16>::default(); 77 * 2];
    assert_eq!(
        r.read_rows_rgb16(ImgRefMut::new(&mut rgb16, 77, 2))
            .unwrap(),
        2
    );
    let widened: Vec<u16> = rgb8[..2 * row].iter().map(|&v| v as u16).collect();
    let got: Vec<u16> = rgb16.iter().flat_map(|p| [p.r, p.g, p.b]).collect();
    assert_eq!(
        got, widened,
        "rgb16 holds the filtered rows at 8-bit precision"
    );
    let mut r = reader(DeblockMode::Boundary4Tap, Rows::Bgra8);
    assert_eq!(
        r.read_rows_bgra8(ImgRefMut::new(&mut [0; 77 * 4 * 2], 77 * 4, 2))
            .unwrap(),
        2
    );
    let mut bgra = vec![0u8; 77 * 4 * 3];
    assert_eq!(
        r.read_rows_bgra8(ImgRefMut::new(&mut bgra, 77 * 4, 3))
            .unwrap(),
        3
    );
    for (i, px) in bgra.chunks(4).enumerate() {
        let p = &rgb8[2 * row + i * 3..2 * row + i * 3 + 3];
        assert_eq!(
            px,
            [p[2], p[1], p[0], 255],
            "bgra8 after two rows, pixel {i}"
        );
    }
    let err = r
        .read_rows_gray8(ImgRefMut::new(&mut [0u8; 77], 77, 1))
        .unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::InvalidState { .. }),
        "{err}"
    );

    let mut r = reader(DeblockMode::Boundary4Tap, Rows::GrayF32);
    let mut gray_f32 = vec![0f32; 77 * 4];
    assert_eq!(
        r.read_rows_gray_f32(ImgRefMut::new(&mut gray_f32, 77, 4))
            .unwrap(),
        4
    );
    let mut r = reader(DeblockMode::Boundary4Tap, Rows::Gray16);
    assert_eq!(
        r.read_rows_gray16(ImgRefMut::new(&mut [0; 77 * 4], 77, 4))
            .unwrap(),
        4
    );
    let mut gray16 = vec![0u16; 77];
    assert_eq!(
        r.read_rows_gray16(ImgRefMut::new(&mut gray16, 77, 1))
            .unwrap(),
        1
    );
    for (i, &v) in gray_f32.iter().enumerate() {
        assert_eq!(v, gray8[i] as f32 / 255.0, "gray f32 sample {i}");
    }
    let expected16: Vec<u16> = gray8[4 * 77..5 * 77].iter().map(|&v| v as u16).collect();
    assert_eq!(
        gray16, expected16,
        "gray16 holds the filtered rows at 8-bit precision"
    );

    // Native planes are the decoder's own samples: unfiltered, before or
    // without pixel reads, and not after them.
    let planes = |r: &mut zenjpeg::decoder::ScanlineReader<'_>| {
        let (mut y, mut cb, mut cr) = (
            vec![0i16; 80 * 64],
            vec![0i16; 40 * 32],
            vec![0i16; 40 * 32],
        );
        r.read_rows_ycbcr_native_i16(&mut y, 80, &mut cb, &mut cr, 40, 4)
            .map(|n| (n, y, cb, cr))
    };
    let unfiltered = planes(&mut reader(DeblockMode::Off, Rows::NativeI16)).expect("native planes");
    let mut r = reader(DeblockMode::Boundary4Tap, Rows::NativeI16);
    assert_eq!(planes(&mut r).expect("native planes"), unfiltered);
    let err = r
        .read_rows_rgb8(ImgRefMut::new(&mut vec![0u8; row], row, 1))
        .unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::InvalidState { .. }),
        "{err}"
    );
    let mut r = reader(DeblockMode::Boundary4Tap, Rows::Rgb8);
    r.read_rows_rgb8(ImgRefMut::new(&mut vec![0u8; row], row, 1))
        .unwrap();
    let err = planes(&mut r).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::InvalidState { .. }),
        "{err}"
    );
    assert!(
        r.next_native_strip().is_err(),
        "native lending after filtered rows"
    );
    // A read of no rows starts filtering too.
    let mut r = reader(DeblockMode::Boundary4Tap, Rows::Rgb8);
    assert_eq!(
        r.read_rows_rgb8(ImgRefMut::new(&mut [], row, 0)).unwrap(),
        0
    );
    assert!(
        r.next_native_strip().is_err(),
        "native lending after an empty filtered read"
    );

    // Progress counts delivered rows, and a stop interrupts a filtering read.
    let pulse = RowPulse::new(u64::MAX);
    let mut r = decoder(DeblockMode::Boundary4Tap, None)
        .num_threads(1)
        .scanline_reader_with_pulse(&jpeg, Some(&pulse))
        .unwrap();
    let mut all = vec![0u8; row * 61];
    assert_eq!(
        r.read_rows_rgb8(ImgRefMut::new(&mut all, row, 61)).unwrap(),
        61
    );
    assert_eq!(all, rgb8);
    assert_eq!(pulse.rows.load(Ordering::Relaxed), 61);
    let pulse = RowPulse::new(5);
    let mut r = decoder(DeblockMode::Boundary4Tap, None)
        .num_threads(1)
        .scanline_reader_with_pulse(&jpeg, Some(&pulse))
        .unwrap();
    let err = r
        .read_rows_rgb8(ImgRefMut::new(&mut all, row, 61))
        .unwrap_err();
    assert!(
        matches!(
            err.kind(),
            ErrorKind::Cancelled(enough::StopReason::TimedOut)
        ),
        "{err}"
    );
    assert!(pulse.rows.load(Ordering::Relaxed) < 61);

    let mut components = vec![[0u16; 3]; 77];
    let err = reader(DeblockMode::Boundary4Tap, Rows::Components16)
        .read_rows_components16(ImgRefMut::new(&mut components, 77, 1))
        .unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::UnsupportedFeature { .. }),
        "{err}"
    );

    // Fresh deblocked readers must refuse native planar lending before any row read,
    // rather than silently dropping deblocking and emitting unfiltered YCbCr strips.
    for mode in [
        DeblockMode::Auto,
        DeblockMode::AutoStreamable,
        DeblockMode::Boundary4Tap,
    ] {
        let err = decoder(mode, None)
            .with_output(Rows::NativeStrip)
            .scanline_reader(&jpeg)
            .err()
            .unwrap();
        assert!(
            matches!(err.kind(), ErrorKind::UnsupportedFeature { .. }),
            "fresh {mode:?} reader admitted native strip output: {err}"
        );
    }

    // Stopping at the top of read_deblocked_rows (triggered by progress after
    // row 0 inside a multi-row read) preserves deblocked state so resuming
    // after disarming produces bit-exact rows.
    struct PauseAfterRow {
        stop: std::sync::atomic::AtomicBool,
        arm: std::sync::atomic::AtomicBool,
    }
    impl enough::Stop for PauseAfterRow {
        fn check(&self) -> Result<(), enough::StopReason> {
            if self.stop.load(Ordering::SeqCst) {
                Err(enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }
    }
    impl how_far::Report for PauseAfterRow {
        fn advance(&self, _: u64) {
            if self.arm.swap(false, Ordering::SeqCst) {
                self.stop.store(true, Ordering::SeqCst);
            }
        }
    }
    impl how_far::Pulse for PauseAfterRow {
        fn split(
            &self,
            _: how_far::Execution,
            _: &[how_far::PhaseSpec<'_>],
        ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
            Err(how_far::PlanError::Unsupported)
        }
    }
    let pulse = PauseAfterRow {
        stop: std::sync::atomic::AtomicBool::new(false),
        arm: std::sync::atomic::AtomicBool::new(true),
    };
    let mut resumable = Decoder::new()
        .deblock(DeblockMode::Boundary4Tap)
        .num_threads(1)
        .scanline_reader_with_pulse(&jpeg, Some(&pulse))
        .unwrap();
    let mut resumed = vec![0u8; row * 61];
    let stop_err = resumable
        .read_rows_rgb8(ImgRefMut::new(&mut resumed, row, 61))
        .unwrap_err();
    assert!(
        matches!(stop_err.kind(), ErrorKind::Cancelled(_)),
        "expected Cancelled at top of read_deblocked_rows, got {stop_err}"
    );
    assert_eq!(resumable.current_row(), 1);
    pulse.stop.store(false, Ordering::SeqCst);
    assert_eq!(
        resumable
            .read_rows_rgb8(ImgRefMut::new(&mut resumed[row..], row, 60))
            .unwrap(),
        60
    );
    assert_eq!(resumed, rgb8);

    // A row-0 failure inside deblocked row production must poison the deblock state
    // so retrying refuses with InvalidState instead of re-entering start_deblocked_rows.
    let sos = jpeg.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
    let sos_len = u16::from_be_bytes([jpeg[sos + 2], jpeg[sos + 3]]) as usize;
    let truncated = &jpeg[..sos + 2 + sos_len + 2];
    let mut strict_reader = Decoder::new()
        .deblock(DeblockMode::Boundary4Tap)
        .strictness(zenjpeg::decoder::Strictness::Strict)
        .num_threads(1)
        .scanline_reader(truncated)
        .expect("header parses");
    let mut row_buf = vec![0u8; row * 16];
    let first_err = strict_reader
        .read_rows_rgb8(ImgRefMut::new(&mut row_buf, row, 16))
        .unwrap_err();
    assert_eq!(strict_reader.current_row(), 0);
    assert!(
        !matches!(first_err.kind(), ErrorKind::InvalidState { .. }),
        "expected truncated scan error on first read, got {first_err}"
    );
    let retry_err = strict_reader
        .read_rows_rgb8(ImgRefMut::new(&mut row_buf, row, 1))
        .unwrap_err();
    assert!(
        matches!(retry_err.kind(), ErrorKind::InvalidState { .. }),
        "retrying after row-0 deblock error should return InvalidState, got {retry_err}"
    );
}
