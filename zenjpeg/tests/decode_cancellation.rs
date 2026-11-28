//! #190 behavioural gate: every public decode entry point is a thin
//! `impl Stop` shim over a non-generic `&dyn Stop` body. The shims must
//! still deliver cancellation from the caller's concrete token through the
//! `dyn` boundary, and a token that never fires must be indistinguishable
//! from `Unstoppable`.

use core::sync::atomic::{AtomicUsize, Ordering};

use enough::{Stop, StopReason, Unstoppable};
use zenjpeg::decoder::{Decoder, ErrorKind, PixelFormat};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout};

/// Fires `Cancelled` on the `fire_at`-th `check()`; counts every check.
struct CountingStop {
    checks: AtomicUsize,
    fire_at: usize,
}

impl CountingStop {
    fn firing_at(fire_at: usize) -> Self {
        Self {
            checks: AtomicUsize::new(0),
            fire_at,
        }
    }
    fn never() -> Self {
        Self::firing_at(usize::MAX)
    }
    fn checks(&self) -> usize {
        self.checks.load(Ordering::Relaxed)
    }
}

impl Stop for CountingStop {
    fn check(&self) -> Result<(), StopReason> {
        let n = self.checks.fetch_add(1, Ordering::Relaxed) + 1;
        if n >= self.fire_at {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

fn test_jpeg(progressive: bool) -> (Vec<u8>, u32, u32) {
    let (w, h) = (256u32, 192u32);
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    let mut seed = 0x1234_5678u32;
    for px in rgb.as_chunks_mut::<3>().0 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        px[0] = (seed >> 24) as u8;
        px[1] = (seed >> 16) as u8;
        px[2] = (seed >> 8) as u8;
    }
    // Restart markers give the baseline streaming path its per-segment
    // cancellation checks.
    let cfg = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(progressive)
        .restart_mcu_rows(4);
    let mut enc = cfg
        .encode_from_bytes(w, h, PixelLayout::Rgb8Srgb)
        .expect("encoder");
    enc.push_packed(&rgb, Unstoppable).expect("push");
    (enc.finish().expect("finish"), w, h)
}

fn is_cancelled<T>(r: &Result<T, zenjpeg::decoder::Error>) -> bool {
    matches!(r, Err(e) if matches!(e.kind(), ErrorKind::Cancelled(_)))
}

#[test]
fn never_firing_token_matches_unstoppable_and_is_consulted() {
    for progressive in [false, true] {
        let (jpeg, _, _) = test_jpeg(progressive);
        let stop = CountingStop::never();
        let a = Decoder::new()
            .decode(&jpeg, &stop)
            .expect("decode with token");
        let b = Decoder::new()
            .decode(&jpeg, Unstoppable)
            .expect("decode unstoppable");
        assert_eq!(a.pixels_u8(), b.pixels_u8(), "progressive={progressive}");
        assert!(
            stop.checks() > 0,
            "the caller's token was never consulted through the dyn boundary (progressive={progressive})"
        );
    }
}

#[test]
fn cancellation_reaches_every_entry_point() {
    for progressive in [false, true] {
        let (jpeg, w, h) = test_jpeg(progressive);
        let fire = 1;

        let r = Decoder::new().decode(&jpeg, CountingStop::firing_at(fire));
        assert!(is_cancelled(&r), "decode progressive={progressive}: {r:?}");

        let mut dst = vec![0u8; (w * h * 3) as usize];
        let r = Decoder::new().decode_into(
            &jpeg,
            PixelFormat::Rgb,
            &mut dst,
            CountingStop::firing_at(fire),
        );
        assert!(
            is_cancelled(&r),
            "decode_into progressive={progressive}: {r:?}"
        );

        let r = Decoder::new().decode_rows(
            &jpeg,
            PixelFormat::Rgb,
            |_| Ok(()),
            CountingStop::firing_at(fire),
        );
        assert!(
            is_cancelled(&r),
            "decode_rows progressive={progressive}: {r:?}"
        );

        let r = Decoder::new().decode_rows_f32(
            &jpeg,
            PixelFormat::RgbaF32,
            |_| Ok(()),
            CountingStop::firing_at(fire),
        );
        assert!(
            is_cancelled(&r),
            "decode_rows_f32 progressive={progressive}: {r:?}"
        );

        let r = Decoder::new().decode_coefficients(&jpeg, CountingStop::firing_at(fire));
        assert!(
            is_cancelled(&r),
            "decode_coefficients progressive={progressive}: {r:?}"
        );

        let r = Decoder::new().decode_to_ycbcr_f32(&jpeg, CountingStop::firing_at(fire));
        assert!(
            is_cancelled(&r),
            "decode_to_ycbcr_f32 progressive={progressive}: {r:?}"
        );

        // Auto-orient path (decode_upright_then_orient) is a separate route.
        let r = Decoder::new()
            .auto_orient(true)
            .decode(&jpeg, CountingStop::firing_at(fire));
        assert!(
            is_cancelled(&r),
            "decode(auto_orient) progressive={progressive}: {r:?}"
        );
    }
}

#[test]
fn decode_into_direct_cancels_in_progressive_entropy_and_pixel_reconstruction() {
    const SENTINEL: u8 = 0xA5;

    // 1. Fast-integer progressive 3-channel YCbCr (4:2:0 and 4:4:4): prove partial destination
    //    progress during reconstruction (early MCU rows written == expected, tail untouched).
    for (subsampling, mcu_h) in [
        (ChromaSubsampling::Quarter, 16usize),
        (ChromaSubsampling::None, 8usize),
    ] {
        let (w, h) = (256u32, 192u32);
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        let mut seed = 0x55AA_1234u32;
        for px in rgb.as_chunks_mut::<3>().0 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            px[0] = (seed >> 24) as u8;
            px[1] = (seed >> 16) as u8;
            px[2] = (seed >> 8) as u8;
        }
        let cfg = EncoderConfig::ycbcr(85.0, subsampling).progressive(true);
        let mut enc = cfg
            .encode_from_bytes(w, h, PixelLayout::Rgb8Srgb)
            .expect("encoder");
        enc.push_packed(&rgb, Unstoppable).expect("push");
        let jpeg = enc.finish().expect("finish");

        let total_stop = CountingStop::never();
        let mut expected = vec![0u8; (w * h * 3) as usize];
        Decoder::new()
            .auto_orient(false)
            .preserve_no_metadata()
            .num_threads(1)
            .decode_into(&jpeg, PixelFormat::Rgb, &mut expected, &total_stop)
            .expect("decode_into");
        let total_checks = total_stop.checks();
        let mcu_rows = (h as usize).div_ceil(mcu_h);

        // Cancel strictly inside pixel reconstruction, 3 MCU rows before the end: early rows MUST
        // already match `expected` and tail rows MUST remain untouched SENTINEL.
        let mid_recon = total_checks - 3;
        let mut dst = vec![SENTINEL; expected.len()];
        let recon_stop = CountingStop::firing_at(mid_recon);
        let r_recon = Decoder::new()
            .auto_orient(false)
            .preserve_no_metadata()
            .num_threads(1)
            .decode_into(&jpeg, PixelFormat::Rgb, &mut dst, &recon_stop);
        assert!(
            is_cancelled(&r_recon),
            "expected cancellation during fast_integer reconstruction ({subsampling:?}): {r_recon:?}"
        );
        assert_eq!(recon_stop.checks(), mid_recon);
        let strip_bytes = mcu_h * (w as usize) * 3;
        assert_eq!(
            &dst[..strip_bytes],
            &expected[..strip_bytes],
            "expected first MCU strip rendered before mid-reconstruction cancellation ({subsampling:?})"
        );
        assert!(
            dst[dst.len() - strip_bytes..]
                .iter()
                .all(|&b| b == SENTINEL),
            "expected final MCU strip untouched after mid-reconstruction cancellation ({subsampling:?})"
        );

        // Cancel strictly inside progressive entropy decoding (well before the final `mcu_rows`
        // reconstruction polls): destination MUST remain 100% untouched SENTINEL.
        let mid_entropy = (total_checks - mcu_rows - 4) / 2;
        assert!(mid_entropy > 8);
        let mut dst_entropy = vec![SENTINEL; expected.len()];
        let entropy_stop = CountingStop::firing_at(mid_entropy);
        let r_entropy = Decoder::new()
            .auto_orient(false)
            .preserve_no_metadata()
            .num_threads(1)
            .decode_into(&jpeg, PixelFormat::Rgb, &mut dst_entropy, &entropy_stop);
        assert!(
            is_cancelled(&r_entropy),
            "expected cancellation during progressive entropy decode: {r_entropy:?}"
        );
        assert_eq!(entropy_stop.checks(), mid_entropy);
        assert!(
            dst_entropy.iter().all(|&b| b == SENTINEL),
            "entropy cancellation must happen before any pixel reconstruction writes to dst"
        );
    }

    // 2. f32 progressive grayscale 1-channel (256x256 = 65,536 px = 4 batches of 16,384 px):
    //    prove cancellation inside BOTH f32 plane conversion/clip AND chunked dst relayout/copy.
    let (w, h) = (256u32, 256u32);
    let mut gray = vec![0u8; (w * h) as usize];
    for (i, b) in gray.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(37) ^ (i >> 3)) & 0xFF) as u8;
    }
    let cfg = EncoderConfig::grayscale(85.0).progressive(true);
    let mut enc = cfg
        .encode_from_bytes(w, h, PixelLayout::Gray8Srgb)
        .expect("gray encoder");
    enc.push_packed(&gray, Unstoppable).expect("push gray");
    let prog_gray_jpg = enc.finish().expect("finish gray");

    let total_stop = CountingStop::never();
    let mut expected_gray = vec![0u8; (w * h) as usize];
    Decoder::new()
        .auto_orient(false)
        .preserve_no_metadata()
        .num_threads(1)
        .decode_into(
            &prog_gray_jpg,
            PixelFormat::Gray,
            &mut expected_gray,
            &total_stop,
        )
        .expect("decode_into prog gray");
    let total_gray_checks = total_stop.checks();

    // Cancel at `total_gray_checks - 2`: strictly inside chunked `relayout_u8_stopped` into `dst`
    // (batch 0 already copied into `dst`, last batch still untouched SENTINEL).
    let mid_copy = total_gray_checks - 2;
    let mut dst_gray = vec![SENTINEL; expected_gray.len()];
    let copy_stop = CountingStop::firing_at(mid_copy);
    let r_copy = Decoder::new()
        .auto_orient(false)
        .preserve_no_metadata()
        .num_threads(1)
        .decode_into(&prog_gray_jpg, PixelFormat::Gray, &mut dst_gray, &copy_stop);
    assert!(
        is_cancelled(&r_copy),
        "expected cancellation mid-f32-relayout on prog gray: {r_copy:?}"
    );
    assert_eq!(copy_stop.checks(), mid_copy);
    assert_eq!(
        &dst_gray[..16_384],
        &expected_gray[..16_384],
        "expected first 16,384-pixel batch copied to dst before cancellation"
    );
    assert!(
        dst_gray[dst_gray.len() - 16_384..]
            .iter()
            .all(|&b| b == SENTINEL),
        "expected final 16,384-pixel batch untouched after mid-copy cancellation"
    );

    // Cancel strictly inside f32 plane conversion (`total_gray_checks - 6`, before the 4 dst copy
    // batches start): returns Cancelled with `dst` 100% untouched.
    let mid_f32_conv = total_gray_checks - 6;
    let mut dst_conv = vec![SENTINEL; expected_gray.len()];
    let conv_stop = CountingStop::firing_at(mid_f32_conv);
    let r_conv = Decoder::new()
        .auto_orient(false)
        .preserve_no_metadata()
        .num_threads(1)
        .decode_into(&prog_gray_jpg, PixelFormat::Gray, &mut dst_conv, &conv_stop);
    assert!(
        is_cancelled(&r_conv),
        "expected cancellation inside f32 conversion on prog gray: {r_conv:?}"
    );
    assert_eq!(conv_stop.checks(), mid_f32_conv);
    assert!(
        dst_conv.iter().all(|&b| b == SENTINEL),
        "f32 conversion cancellation must occur before copying into dst"
    );

    // 3. Baseline single-pass `write_pixels_into` relayout (256x256 RGB): prove chunked copy into
    //    `dst` makes partial progress before cancelling.
    let mut base_rgb = vec![0u8; (w * h * 3) as usize];
    for (i, b) in base_rgb.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(19) ^ (i >> 4)) & 0xFF) as u8;
    }
    let mut enc_base = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .encode_from_bytes(w, h, PixelLayout::Rgb8Srgb)
        .expect("base encoder");
    enc_base.push_packed(&base_rgb, Unstoppable).expect("push");
    let base_jpg = enc_base.finish().expect("finish");

    let base_total_stop = CountingStop::never();
    let mut expected_base = vec![0u8; (w * h * 3) as usize];
    Decoder::new()
        .auto_orient(false)
        .preserve_no_metadata()
        .num_threads(1)
        .decode_into(
            &base_jpg,
            PixelFormat::Rgb,
            &mut expected_base,
            &base_total_stop,
        )
        .expect("decode_into base");
    let base_total_checks = base_total_stop.checks();

    let mid_base_copy = base_total_checks - 2;
    let mut dst_base = vec![SENTINEL; expected_base.len()];
    let base_copy_stop = CountingStop::firing_at(mid_base_copy);
    let r_base = Decoder::new()
        .auto_orient(false)
        .preserve_no_metadata()
        .num_threads(1)
        .decode_into(&base_jpg, PixelFormat::Rgb, &mut dst_base, &base_copy_stop);
    assert!(
        is_cancelled(&r_base),
        "expected cancellation mid-single-pass relayout: {r_base:?}"
    );
    assert_eq!(base_copy_stop.checks(), mid_base_copy);
    assert_eq!(
        &dst_base[..16_384 * 3],
        &expected_base[..16_384 * 3],
        "expected first 16,384-pixel single-pass batch copied to dst"
    );
    assert!(
        dst_base[dst_base.len() - 16_384 * 3..]
            .iter()
            .all(|&b| b == SENTINEL),
        "expected final 16,384-pixel single-pass batch untouched"
    );
}
