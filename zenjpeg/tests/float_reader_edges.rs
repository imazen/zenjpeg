//! Float-target scanline readers through every entry point: identity,
//! component reads, strict end markers, cancellation and thread count.
use enough::{Stop, StopReason, Unstoppable};
use imgref::ImgRefMut;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use zenjpeg::decoder::{DeblockMode, DecodeConfig, Decoder, ErrorKind, OutputTarget, Strictness};
use zenjpeg::encoder::{ChromaSubsampling as Sub, EncoderConfig, PixelLayout};
use zenjpeg::lossless::LosslessTransform as Transform;

/// Baseline YCbCr with a different luminance in every 8-row band, so a
/// skipped or repeated band is visible in any read.
fn banded(w: u32, h: u32, sub: Sub, restart_mcu_rows: u16) -> Vec<u8> {
    banded_with_exact_restart(w, h, sub, restart_mcu_rows, false)
}

fn banded_with_exact_restart(
    w: u32,
    h: u32,
    sub: Sub,
    restart_mcu_rows: u16,
    exact: bool,
) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let base = 20 + (y / 8 % 8) as u8 * 25;
            let n = ((x * 7 + y * 13) % 11) as u8;
            pixels.extend_from_slice(&[base + n, base, base + 2 * n]);
        }
    }
    let cfg = EncoderConfig::ycbcr(90.0, sub).progressive(false);
    let cfg = if exact {
        cfg.restart_mcu_rows_exact(restart_mcu_rows)
    } else {
        cfg.restart_mcu_rows(restart_mcu_rows)
    };
    let mut encoder = cfg.encode_from_bytes(w, h, PixelLayout::Rgb8Srgb).unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    encoder.finish().unwrap()
}

fn float(transform: Transform) -> DecodeConfig {
    Decoder::new()
        .transform(transform)
        .deblock(DeblockMode::Off)
        .output_target(OutputTarget::LinearF32)
}

/// Frame component identifiers, read from SOF.
fn sof_ids(jpeg: &[u8]) -> Vec<u8> {
    let at = jpeg.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    let count = jpeg[at + 9] as usize;
    (0..count).map(|i| jpeg[at + 10 + 3 * i]).collect()
}

#[test]
fn oriented_float_readers_report_frame_component_ids() {
    let jpeg = banded(16, 32, Sub::None, 0);
    let ids = sof_ids(&jpeg);
    assert_eq!(ids.len(), 3);
    for transform in [Transform::None, Transform::Rotate90] {
        let borrowed = float(transform).scanline_reader(&jpeg).unwrap();
        assert_eq!(borrowed.component_ids(), ids, "{transform:?}");
        let owned = float(transform)
            .scanline_reader_cow(jpeg.clone().into())
            .unwrap();
        assert_eq!(owned.component_ids(), ids, "{transform:?} owned");
    }
}

/// Raw component rows from a float-target reader are the integer reader's.
#[test]
fn component_reads_of_float_target_readers_match_integer_readers() {
    let jpeg = banded(16, 32, Sub::None, 0);
    for transform in [Transform::None, Transform::Rotate90] {
        let mut integer = float(transform)
            .output_target(OutputTarget::Srgb8)
            .scanline_reader(&jpeg)
            .unwrap();
        let w = integer.width() as usize;
        let h = integer.height() as usize;
        let mut want = vec![[0u16; 3]; w * h];
        let rows = integer.read_rows_components16::<3>(ImgRefMut::new(&mut want, w, h));
        let mut reader = float(transform).scanline_reader(&jpeg).unwrap();
        let mut got = vec![[0u16; 3]; w * h];
        let read = reader.read_rows_components16::<3>(ImgRefMut::new(&mut got, w, h));
        match (rows, read) {
            (Ok(a), Ok(b)) => {
                assert_eq!((a, b), (h, h), "{transform:?}");
                assert_eq!(want, got, "{transform:?}");
            }
            (Err(_), Err(_)) => {}
            (a, b) => panic!("{transform:?}: integer {a:?}, float target {b:?}"),
        }
    }
}

/// After a float row, every other read refuses rather than resuming the
/// entropy decoder past the float reader's lookahead.
#[test]
fn reads_after_float_rows_refuse_to_switch() {
    let jpeg = banded(32, 64, Sub::None, 0);
    let mut reader = float(Transform::None).scanline_reader(&jpeg).unwrap();
    let w = reader.width() as usize;
    let mut rgba = vec![0f32; w * 4];
    assert_eq!(
        reader
            .read_rows_rgba_f32(ImgRefMut::new(&mut rgba, w * 4, 1))
            .unwrap(),
        1
    );
    let mut components = vec![[0u16; 3]; w];
    assert!(
        reader
            .read_rows_components16::<3>(ImgRefMut::new(&mut components, w, 1))
            .is_err()
    );
    let mut rgb16 = vec![rgb::RGB::<u16>::default(); w];
    assert!(
        reader
            .read_rows_rgb16(ImgRefMut::new(&mut rgb16, w, 1))
            .is_err()
    );
    let mut gray16 = vec![0u16; w];
    assert!(
        reader
            .read_rows_gray16(ImgRefMut::new(&mut gray16, w, 1))
            .is_err()
    );
    let (mut y, mut cb, mut cr) = (vec![0f32; w], vec![0f32; w], vec![0f32; w]);
    assert!(
        reader
            .read_rows_ycbcr_f32(&mut y, &mut cb, &mut cr, w, 1)
            .is_err()
    );
}

/// Strict reads of a scan cut where EOI belongs fail on the last row,
/// float or integer.
#[test]
fn strict_float_rows_require_the_end_marker() {
    let jpeg = banded(32, 48, Sub::Quarter, 0);
    assert_eq!(&jpeg[jpeg.len() - 2..], [0xFF, 0xD9]);
    let cut = &jpeg[..jpeg.len() - 2];
    let strict = float(Transform::None)
        .strictness(Strictness::Strict)
        .num_threads(1);
    let mut integer = strict
        .clone()
        .output_target(OutputTarget::Srgb8)
        .scanline_reader(cut)
        .unwrap();
    let (w, h) = (integer.width() as usize, integer.height() as usize);
    let mut bytes = vec![0u8; w * 3 * h];
    assert!(
        integer
            .read_rows_rgb8(ImgRefMut::new(&mut bytes, w * 3, h))
            .is_err()
    );
    let mut reader = strict.scanline_reader(cut).unwrap();
    let mut rgba = vec![0f32; w * 4 * h];
    assert!(
        reader
            .read_rows_rgba_f32(ImgRefMut::new(&mut rgba, w * 4, h))
            .is_err(),
        "float rows accepted a scan with no end marker"
    );
    // The complete file reads.
    let mut reader = float(Transform::None)
        .strictness(Strictness::Strict)
        .num_threads(1)
        .scanline_reader(&jpeg)
        .unwrap();
    assert_eq!(
        reader
            .read_rows_rgba_f32(ImgRefMut::new(&mut rgba, w * 4, h))
            .unwrap(),
        h
    );
}

/// Counts checks; reports cancellation from check `fire` on. With `arm`
/// set, the first progress report cancels.
struct CountingStop {
    checks: AtomicUsize,
    fire: AtomicUsize,
    arm: AtomicBool,
}
impl CountingStop {
    fn new() -> Self {
        Self {
            checks: AtomicUsize::new(0),
            fire: AtomicUsize::new(usize::MAX),
            arm: AtomicBool::new(false),
        }
    }
}
impl Stop for CountingStop {
    fn check(&self) -> Result<(), StopReason> {
        let n = self.checks.fetch_add(1, Ordering::SeqCst) + 1;
        if n >= self.fire.load(Ordering::SeqCst) {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}
impl how_far::Report for CountingStop {
    fn advance(&self, _: u64) {
        if self.arm.load(Ordering::SeqCst) {
            self.fire.store(0, Ordering::SeqCst);
        }
    }
}
impl how_far::Pulse for CountingStop {
    fn split(
        &self,
        _: how_far::Execution,
        _: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        Err(how_far::PlanError::Unsupported)
    }
}

/// A reader cancelled after construction stops at its first read, without
/// first decoding the whole image for an integer read of a float target.
#[test]
fn cancelled_oriented_float_readers_stop_before_integer_fallback() {
    let jpeg = banded(256, 256, Sub::Quarter, 0);
    let pulse = CountingStop::new();
    let mut reader = float(Transform::Rotate90)
        .scanline_reader_with_pulse(&jpeg, Some(&pulse))
        .unwrap();
    pulse
        .fire
        .store(pulse.checks.load(Ordering::SeqCst) + 1, Ordering::SeqCst);
    let after_construction = pulse.checks.load(Ordering::SeqCst);
    let w = reader.width() as usize;
    let mut bytes = vec![0u8; w * 3];
    let err = reader
        .read_rows_rgb8(ImgRefMut::new(&mut bytes, w * 3, 1))
        .unwrap_err();
    assert!(matches!(err.kind(), ErrorKind::Cancelled(_)), "{err:?}");
    assert_eq!(
        pulse.checks.load(Ordering::SeqCst),
        after_construction + 1,
        "the read did work after a cancelled check"
    );
}

/// Like integer reads, float reads check the stop before each row they emit:
/// a cancellation reported from a row's progress ends the batch.
#[test]
fn float_batches_stop_between_rows() {
    let jpeg = banded(32, 16, Sub::Quarter, 0);
    for float_rows in [false, true] {
        let pulse = CountingStop::new();
        let cfg = if float_rows {
            float(Transform::None)
        } else {
            float(Transform::None).output_target(OutputTarget::Srgb8)
        };
        let mut reader = cfg.scanline_reader_with_pulse(&jpeg, Some(&pulse)).unwrap();
        let (w, h) = (reader.width() as usize, reader.height() as usize);
        pulse.arm.store(true, Ordering::SeqCst);
        let read = if float_rows {
            let mut rgba = vec![0f32; w * 4 * h];
            reader.read_rows_rgba_f32(ImgRefMut::new(&mut rgba, w * 4, h))
        } else {
            let mut bytes = vec![0u8; w * 3 * h];
            reader.read_rows_rgb8(ImgRefMut::new(&mut bytes, w * 3, h))
        };
        assert!(read.is_err(), "float_rows={float_rows}: {read:?}");
    }
}

/// The smallest `max_memory` that admits `run`.
fn least_budget(mut run: impl FnMut(u64) -> bool) -> u64 {
    let (mut lo, mut hi) = (1u64, 1u64 << 31);
    assert!(run(hi));
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if run(mid) { hi = mid } else { lo = mid + 1 }
    }
    lo
}

/// Rotated Precise rows charge the whole-image bias history beside the
/// coefficients: 512 MCU rows keep 129 checkpoints of 768 bytes.
#[test]
fn rotated_precise_rows_charge_their_bias_history() {
    let mut pixels = Vec::new();
    for i in 0..8 * 4096u32 {
        pixels.push((i.wrapping_mul(2_654_435_761) >> 24) as u8);
    }
    let mut encoder = EncoderConfig::ycbcr(85.0, Sub::None)
        .progressive(true)
        .encode_from_bytes(8, 4096, PixelLayout::Gray8Srgb)
        .unwrap();
    encoder.push_packed(&pixels, Unstoppable).unwrap();
    let jpeg = encoder.finish().unwrap();
    let budget = least_budget(|max| {
        let Ok(mut reader) = float(Transform::Rotate90)
            .output_target(OutputTarget::LinearF32Precise)
            .max_memory(max)
            .scanline_reader(&jpeg)
        else {
            return false;
        };
        let w = reader.width() as usize;
        let mut gray = vec![0f32; w];
        reader
            .read_rows_gray_f32(ImgRefMut::new(&mut gray, w, 1))
            .is_ok()
    });
    let coefficients = 512 * 128;
    let checkpoints = 129 * 768;
    assert!(budget >= coefficients + checkpoints, "admitted at {budget}");
}

/// Float gray of an RGB-coded frame charges its RGB intermediate: the source
/// planes, the RGB image and the gray output coexist.
#[test]
fn float_gray_of_rgb_frames_charges_the_rgb_image() {
    use jpeg_writer::{Comp, Segment, Spec, app14, dc_block};
    let (w, h) = (256usize, 256usize);
    let jpeg = jpeg_writer::write(&Spec {
        width: w as u32,
        height: h as u32,
        comps: b"RGB".iter().map(|&id| Comp { id, h: 1, v: 1 }).collect(),
        block: &|c, x, y| {
            let mut block = dc_block(32 + (c * 68 + x + y) as u8);
            block[2] = -5;
            block
        },
        restart_interval: 0,
        quant: 8,
        segments: vec![Segment::PreFrame(app14(0))],
    });
    let decode = |max| {
        Decoder::new()
            .deblock(DeblockMode::Off)
            .output_target(OutputTarget::SrgbF32)
            .output_format(zenjpeg::decoder::PixelFormat::Gray)
            .max_memory(max)
            .decode(&jpeg, Unstoppable)
            .is_ok()
    };
    let budget = least_budget(decode) as usize;
    let live = w * h * 4 * (3 + 3 + 1);
    assert!(budget >= live, "admitted at {budget}, buffers {live}");
    let estimate = zenjpeg::heuristics::estimate_decode(
        w as u32,
        h as u32,
        zenjpeg::decoder::PixelFormat::GrayF32,
    );
    assert!(estimate.peak_memory_bytes_max >= budget as u64);
}

#[allow(dead_code)]
#[path = "support/jpeg_writer.rs"]
mod jpeg_writer;

/// Precise float rows do not depend on the thread count.
#[cfg(feature = "parallel")]
#[test]
fn precise_float_rows_are_independent_of_threads() {
    let jpeg = banded(512, 512, Sub::Quarter, 1);
    let read = |threads: usize| {
        let mut reader = Decoder::new()
            .deblock(DeblockMode::Off)
            .chroma_upsampling(zenjpeg::decoder::ChromaUpsampling::NearestNeighbor)
            .output_target(OutputTarget::LinearF32Precise)
            .num_threads(threads)
            .scanline_reader(&jpeg)
            .unwrap();
        let (w, h) = (reader.width() as usize, reader.height() as usize);
        let mut rgba = vec![0f32; w * 4 * h];
        let mut done = 0;
        while done < h {
            done += reader
                .read_rows_rgba_f32(ImgRefMut::new(&mut rgba[done * w * 4..], w * 4, h - done))
                .unwrap();
        }
        rgba
    };
    let one = read(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let auto = pool.install(|| read(0));
    assert!(
        one.iter()
            .zip(&auto)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "Precise rows differ between one thread and automatic threading"
    );
}

/// Oriented float readers reject DNL frames (height=0 in SOF) up front as
/// UnsupportedFeature, matching `classify_scanline_route`, before charging
/// bias-checkpoint memory.
#[test]
fn oriented_float_reader_rejects_dnl_height_zero() {
    let mut jpeg = banded(16, 16, Sub::None, 0);
    let sof = jpeg.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap();
    // SOF0 height field sits at sof + 5..7.
    jpeg[sof + 5] = 0;
    jpeg[sof + 6] = 0;
    let err = match float(Transform::Rotate90)
        .output_target(OutputTarget::LinearF32Precise)
        .max_memory(512)
        .scanline_reader(&jpeg)
    {
        Err(err) => err,
        Ok(_) => panic!("expected DNL height=0 to fail"),
    };
    assert!(
        matches!(err.kind(), ErrorKind::UnsupportedFeature { .. }),
        "expected UnsupportedFeature for DNL height=0, got {err:?}"
    );
}

/// If `leave_float_rows` fails mid-fallback (e.g. cancelled inside the fallback
/// scanline reader construction), retrying a read must return `InvalidState`
/// instead of operating on the emptied reader state.
#[test]
fn interrupted_integer_fallback_refuses_retry() {
    let jpeg = banded(64, 64, Sub::Quarter, 0);
    let pulse = CountingStop::new();
    let mut reader = float(Transform::Rotate90)
        .scanline_reader_with_pulse(&jpeg, Some(&pulse))
        .unwrap();
    // Allow leave_float_rows' initial stop.check() to pass, then cancel inside
    // config.scanline_reader_stopped(...).
    let after_construction = pulse.checks.load(Ordering::SeqCst);
    pulse.fire.store(after_construction + 2, Ordering::SeqCst);
    let w = reader.width() as usize;
    let mut bytes = vec![0u8; w * 3];
    let first = reader
        .read_rows_rgb8(ImgRefMut::new(&mut bytes, w * 3, 1))
        .unwrap_err();
    assert!(matches!(first.kind(), ErrorKind::Cancelled(_)), "{first:?}");

    // Disarm cancellation and retry both integer and float reads.
    pulse.fire.store(usize::MAX, Ordering::SeqCst);
    let retry_int = reader
        .read_rows_rgb8(ImgRefMut::new(&mut bytes, w * 3, 1))
        .unwrap_err();
    assert!(
        matches!(retry_int.kind(), ErrorKind::InvalidState { .. }),
        "expected InvalidState after failed fallback, got {retry_int:?}"
    );
    let mut rgba = vec![0f32; w * 4];
    let retry_f32 = reader
        .read_rows_rgba_f32(ImgRefMut::new(&mut rgba, w * 4, 1))
        .unwrap_err();
    assert!(
        matches!(retry_f32.kind(), ErrorKind::InvalidState { .. }),
        "expected InvalidState on float read after failed fallback, got {retry_f32:?}"
    );

    // Also exercise Cow::Owned integer fallback on an oriented float reader.
    let mut owned_reader = float(Transform::Rotate90)
        .scanline_reader_cow(std::borrow::Cow::Owned(jpeg.clone()))
        .unwrap();
    let mut owned_row = vec![0u8; w * 3];
    assert_eq!(
        owned_reader
            .read_rows_rgb8(ImgRefMut::new(&mut owned_row, w * 3, 1))
            .unwrap(),
        1
    );
}

/// Mixing `read_rows_ycbcr_native_i16` and RGB row reads on a Triangle 4:2:0
/// DRI reader with parallel wave state attached must match `num_threads(1)`
/// bit-for-bit across single-MCU-row and multi-MCU-row restart intervals.
#[cfg(feature = "parallel")]
#[test]
fn mixed_planar_wave_and_rgb_reads_match_single_thread() {
    for restart_mcu_rows in [1u16, 2u16] {
        // 517x515 -> 33x33 = 1089 MCUs (>= 1024 wave threshold), non-MCU-aligned.
        // Use restart_mcu_rows_exact so MCU rows really cross RST0 and later RST markers.
        let jpeg = banded_with_exact_restart(517, 515, Sub::Quarter, restart_mcu_rows, true);
        let run = |threads: usize, mid_row_first: bool| {
            let mut reader = Decoder::new()
                .chroma_upsampling(zenjpeg::decoder::ChromaUpsampling::Triangle)
                .num_threads(threads)
                .scanline_reader(&jpeg)
                .unwrap();
            let w = reader.width() as usize;
            let h = reader.height() as usize;
            let cw = reader.chroma_width() as usize;
            let mut rgb_out = Vec::new();
            let mut planar_out = Vec::new();

            if mid_row_first {
                // Read 3 RGB rows inside MCU row 0 first.
                let mut head = vec![0u8; w * 3 * 3];
                assert_eq!(
                    reader
                        .read_rows_rgb8(ImgRefMut::new(&mut head, w * 3, 3))
                        .unwrap(),
                    3
                );
                rgb_out.extend_from_slice(&head);
            }

            // Read 1 MCU row as native i16 planes (triggers wave planar when parallel).
            let mut y_buf = vec![0i16; w * 16];
            let mut cb_buf = vec![0i16; cw * 8];
            let mut cr_buf = vec![0i16; cw * 8];
            let (ly, lc) = reader
                .read_rows_ycbcr_native_i16(&mut y_buf, w, &mut cb_buf, &mut cr_buf, cw, 1)
                .unwrap();
            assert_eq!((ly, lc), (16, 8));
            planar_out.extend_from_slice(&y_buf);
            planar_out.extend_from_slice(&cb_buf);
            planar_out.extend_from_slice(&cr_buf);

            // Switch to RGB rows for 20 rows (crosses MCU row boundary + vertical chroma fixup).
            let mut mid = vec![0u8; w * 3 * 20];
            assert_eq!(
                reader
                    .read_rows_rgb8(ImgRefMut::new(&mut mid, w * 3, 20))
                    .unwrap(),
                20
            );
            rgb_out.extend_from_slice(&mid);

            // Switch back to native i16 planes for 2 MCU rows.
            let mut y2 = vec![0i16; w * 32];
            let mut cb2 = vec![0i16; cw * 16];
            let mut cr2 = vec![0i16; cw * 16];
            let (ly2, lc2) = reader
                .read_rows_ycbcr_native_i16(&mut y2, w, &mut cb2, &mut cr2, cw, 2)
                .unwrap();
            assert_eq!((ly2, lc2), (32, 16));
            planar_out.extend_from_slice(&y2);
            planar_out.extend_from_slice(&cb2);
            planar_out.extend_from_slice(&cr2);

            // Finish remaining rows as RGB8.
            let rem = h - reader.current_row();
            let mut tail = vec![0u8; w * 3 * rem];
            let got = reader
                .read_rows_rgb8(ImgRefMut::new(&mut tail, w * 3, rem))
                .unwrap();
            assert_eq!(got, rem);
            rgb_out.extend_from_slice(&tail);
            assert!(reader.is_finished());
            (planar_out, rgb_out)
        };

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for mid_row_first in [false, true] {
            let (want_p, want_rgb) = run(1, mid_row_first);
            let (got_p, got_rgb) = pool.install(|| run(0, mid_row_first));
            assert_eq!(
                got_p, want_p,
                "planar mismatch ri_rows={restart_mcu_rows} mid={mid_row_first}"
            );
            assert_eq!(
                got_rgb, want_rgb,
                "rgb mismatch ri_rows={restart_mcu_rows} mid={mid_row_first}"
            );
        }

        // Reading all MCU rows via wave planar followed by an RGB read at EOF returns 0 cleanly.
        let mut eof_reader = pool.install(|| {
            Decoder::new()
                .chroma_upsampling(zenjpeg::decoder::ChromaUpsampling::Triangle)
                .num_threads(0)
                .scanline_reader(&jpeg)
                .unwrap()
        });
        let w = eof_reader.width() as usize;
        let h = eof_reader.height() as usize;
        let cw = eof_reader.chroma_width() as usize;
        let ch = eof_reader.chroma_height() as usize;
        let total_mcu_rows = h.div_ceil(16);
        let mut y_all = vec![0i16; w * h];
        let mut cb_all = vec![0i16; cw * ch];
        let mut cr_all = vec![0i16; cw * ch];
        let (ly, lc) = eof_reader
            .read_rows_ycbcr_native_i16(&mut y_all, w, &mut cb_all, &mut cr_all, cw, total_mcu_rows)
            .unwrap();
        assert_eq!((ly, lc), (h, ch));
        let mut extra = vec![0u8; w * 3];
        assert_eq!(
            eof_reader
                .read_rows_rgb8(ImgRefMut::new(&mut extra, w * 3, 1))
                .unwrap(),
            0
        );
    }

    // 4:4:4 (no vertical upsampling) mixed planar-wave + RGB matches single-thread.
    let jpeg_444 = banded_with_exact_restart(260, 260, Sub::None, 1, true);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let run_444 = |threads: usize| {
        let mut r = Decoder::new()
            .chroma_upsampling(zenjpeg::decoder::ChromaUpsampling::Triangle)
            .num_threads(threads)
            .scanline_reader(&jpeg_444)
            .unwrap();
        let (w, h, cw) = (
            r.width() as usize,
            r.height() as usize,
            r.chroma_width() as usize,
        );
        let (mut y, mut cb, mut cr) = (vec![0i16; w * 8], vec![0i16; cw * 8], vec![0i16; cw * 8]);
        assert_eq!(
            r.read_rows_ycbcr_native_i16(&mut y, w, &mut cb, &mut cr, cw, 1)
                .unwrap(),
            (8, 8)
        );
        let mut rest = vec![0u8; w * 3 * (h - 8)];
        assert_eq!(
            r.read_rows_rgb8(ImgRefMut::new(&mut rest, w * 3, h - 8))
                .unwrap(),
            h - 8
        );
        (y, rest)
    };
    assert_eq!(pool.install(|| run_444(0)), run_444(1));
}
