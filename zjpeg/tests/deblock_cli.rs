use std::path::PathBuf;
use std::process::Command;
use zenjpeg::decoder::{DeblockMode, DecodeConfig};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("zjpeg-deblock-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn encode_rgb(w: u32, h: u32, quality: f32, sub: ChromaSubsampling, pixels: &[u8]) -> Vec<u8> {
    EncoderConfig::ycbcr(quality, sub)
        .progressive(false)
        .encode_bytes(pixels, w, h, PixelLayout::Rgb8Srgb)
        .unwrap()
}

fn decode_rgb8(jpeg: &[u8]) -> (u32, u32, Vec<u8>) {
    let res = DecodeConfig::new()
        .decode(jpeg, enough::Unstoppable)
        .unwrap();
    (res.width(), res.height(), res.into_pixels_u8().unwrap())
}

/// Reproduces BOTH failure modes of passing [0, 1] linear f32 pixels to
/// `filter_plane_boundary_4tap` (which expects [0, 255]):
/// 1. At high quality (2 <= dc_quant < 10 -> 0.2 <= thresh < 1.0), a hard
///    0->255 edge has linear disc=1.0 >= thresh and max_delta >= 0.5, so the
///    4-tap filter smears the edge by ~0.375 linear (~164/255 sRGB) instead of
///    clamping to at most `max_delta` (~1-2/255).
/// 2. At low quality (dc_quant >= 10 -> thresh >= 1.0), every [0, 1] pixel pair
///    has disc <= 1.0 < thresh, so deblocking becomes a complete no-op on
///    blocky seams.
#[test]
fn deblock_uses_correct_sample_scale_on_high_and_low_quality() {
    let dir = temp_dir("scale");
    let (w, h) = (48u32, 32u32);

    // 1. High-quality (Q82, dc_quant in [3, 9]) hard 0->255 step at x=16.
    let hard_input = dir.join("hard_q82.jpg");
    let mut hard = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let v = if x < 16 { 0 } else { 255 };
            let off = ((y * w + x) * 3) as usize;
            hard[off..off + 3].copy_from_slice(&[v, v, v]);
        }
    }
    let hard_src = encode_rgb(w, h, 82.0, ChromaSubsampling::Quarter, &hard);
    let probe_hq = zenjpeg::detect::probe(&hard_src).unwrap();
    let dc_q_hq = probe_hq.dqt_tables[0].values[0];
    assert!(
        (2..10).contains(&dc_q_hq),
        "fixture requires 2 <= dc_quant < 10 so 0.2 <= thresh < 1.0, got {dc_q_hq}"
    );
    std::fs::write(&hard_input, &hard_src).unwrap();

    // 2. Low-quality (Q25, dc_quant >= 10 -> thresh >= 1.0) gentle 12-level seam at x=16.
    let seam_input = dir.join("seam_q25.jpg");
    let mut seam = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let v = if x < 16 { 116 } else { 128 };
            let off = ((y * w + x) * 3) as usize;
            seam[off..off + 3].copy_from_slice(&[v, v, v]);
        }
    }
    let seam_src = encode_rgb(w, h, 25.0, ChromaSubsampling::Quarter, &seam);
    let probe_lq = zenjpeg::detect::probe(&seam_src).unwrap();
    let dc_q_lq = probe_lq.dqt_tables[0].values[0];
    assert!(
        dc_q_lq >= 10,
        "fixture requires dc_quant >= 10 so thresh >= 1.0, got {dc_q_lq}"
    );
    std::fs::write(&seam_input, &seam_src).unwrap();
    let (_, _, raw_seam) = decode_rgb8(&seam_src);
    let row = 16 * w as usize * 3;
    let raw_gap = (raw_seam[row + 16 * 3] as i32 - raw_seam[row + 15 * 3] as i32).abs();

    for (tag, args) in [
        (
            "process-boundary",
            vec!["process", "--deblock", "boundary", "--quality", "98"],
        ),
        (
            "process-on",
            vec!["process", "--deblock", "on", "--quality", "98"],
        ),
        (
            "optimize-boundary",
            vec!["optimize", "--deblock-boundary", "--quality", "98"],
        ),
        (
            "optimize-on",
            vec!["optimize", "--deblock", "--quality", "98"],
        ),
    ] {
        // High-Q hard edge must NOT be smeared by ~160/255.
        let hq_out = dir.join(format!("{tag}-hq.jpg"));
        let out = Command::new(env!("CARGO_BIN_EXE_zjpeg"))
            .args(&args)
            .arg(&hard_input)
            .arg("--output")
            .arg(&hq_out)
            .arg("--force")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{tag} hq failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (ow, oh, rgb) = decode_rgb8(&std::fs::read(&hq_out).unwrap());
        assert_eq!((ow, oh), (w, h), "{tag} hq");
        let left = rgb[row + 15 * 3];
        let right = rgb[row + 16 * 3];
        assert!(
            left <= 15 && right >= 240,
            "{tag}: high-Q hard edge at x=16 was smeared (left={left}, right={right})"
        );

        // Low-Q gentle seam MUST actually be smoothed (not a no-op).
        let lq_out = dir.join(format!("{tag}-lq.jpg"));
        let out = Command::new(env!("CARGO_BIN_EXE_zjpeg"))
            .args(&args)
            .arg(&seam_input)
            .arg("--output")
            .arg(&lq_out)
            .arg("--force")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{tag} lq failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (_, _, lq_rgb) = decode_rgb8(&std::fs::read(&lq_out).unwrap());
        let deb_gap = (lq_rgb[row + 16 * 3] as i32 - lq_rgb[row + 15 * 3] as i32).abs();
        assert!(
            deb_gap + 2 <= raw_gap,
            "{tag}: low-Q seam at x=16 was not smoothed (raw_gap={raw_gap}, deb_gap={deb_gap})"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Deblocking must run on the source JPEG's 8x8 block grid BEFORE layout crop
/// and resize, not on the post-crop/post-resize image where 8x8 boundaries
/// have shifted.
#[test]
fn deblock_runs_before_crop_and_resize() {
    let dir = temp_dir("order");
    let input = dir.join("seam.jpg");
    let (w, h) = (48u32, 32u32);
    let mut pixels = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let v = if x < 16 { 116 } else { 128 };
            let off = ((y * w + x) * 3) as usize;
            pixels[off..off + 3].copy_from_slice(&[v, v, v]);
        }
    }
    let src = encode_rgb(w, h, 25.0, ChromaSubsampling::Quarter, &pixels);
    std::fs::write(&input, &src).unwrap();

    let raw_dec = DecodeConfig::new()
        .deblock(DeblockMode::Off)
        .decode(&src, enough::Unstoppable)
        .unwrap()
        .into_pixels_u8()
        .unwrap();
    let deb_dec = DecodeConfig::new()
        .deblock(DeblockMode::Boundary4Tap)
        .decode(&src, enough::Unstoppable)
        .unwrap()
        .into_pixels_u8()
        .unwrap();
    let row0 = 16 * w as usize * 3;
    let raw_gap = (raw_dec[row0 + 16 * 3] as i32 - raw_dec[row0 + 15 * 3] as i32).abs();
    let deb_gap = (deb_dec[row0 + 16 * 3] as i32 - deb_dec[row0 + 15 * 3] as i32).abs();
    assert!(
        deb_gap + 2 <= raw_gap,
        "fixture must show measurable smoothing at x=16 (raw_gap={raw_gap}, deb_gap={deb_gap})"
    );

    // Non-8-aligned crop starting at x=3 moves the true seam from x=16 to x=13.
    let cropped_out = dir.join("cropped.jpg");
    let status = Command::new(env!("CARGO_BIN_EXE_zjpeg"))
        .args([
            "process",
            "--deblock",
            "boundary",
            "--crop",
            "3,0,32,32",
            "--quality",
            "98",
        ])
        .arg(&input)
        .arg("--output")
        .arg(&cropped_out)
        .arg("--force")
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "crop+deblock failed: {}",
        String::from_utf8_lossy(&status.stderr)
    );
    let (cw, ch, cropped) = decode_rgb8(&std::fs::read(&cropped_out).unwrap());
    assert_eq!((cw, ch), (32, 32));
    let crow = 16 * cw as usize * 3;
    let cropped_gap = (cropped[crow + 13 * 3] as i32 - cropped[crow + 12 * 3] as i32).abs();
    assert!(
        cropped_gap + 2 <= raw_gap,
        "source seam shifted to x=13 by --crop 3,0,32,32 was not smoothed \
         (raw_gap={raw_gap}, cropped_gap={cropped_gap}; left={}, right={})",
        cropped[crow + 12 * 3],
        cropped[crow + 13 * 3],
    );

    // Resize 48->64 on the Q82 hard edge (x=24 maps to x=32, an 8px multiple
    // in the resized image too): compare `--deblock boundary --width 64`
    // against `--deblock off --width 64` (exact same Mitchell resize oracle).
    // Pre-resize true-scale deblocking changes a Q82 hard edge by <= ~5/255,
    // whereas post-resize wrong-scale deblocking smears x=31/32 by >80/255.
    let hard_input = dir.join("hard_q82.jpg");
    let mut hard = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let v = if x < 24 { 0 } else { 255 };
            let off = ((y * w + x) * 3) as usize;
            hard[off..off + 3].copy_from_slice(&[v, v, v]);
        }
    }
    std::fs::write(
        &hard_input,
        encode_rgb(w, h, 82.0, ChromaSubsampling::Quarter, &hard),
    )
    .unwrap();
    let resized_off_out = dir.join("resized_off.jpg");
    let resized_deb_out = dir.join("resized_deb.jpg");
    for (mode, out_path) in [("off", &resized_off_out), ("boundary", &resized_deb_out)] {
        let rstatus = Command::new(env!("CARGO_BIN_EXE_zjpeg"))
            .args([
                "process",
                "--deblock",
                mode,
                "--width",
                "64",
                "--quality",
                "98",
            ])
            .arg(&hard_input)
            .arg("--output")
            .arg(out_path)
            .arg("--force")
            .output()
            .unwrap();
        assert!(
            rstatus.status.success(),
            "resize+deblock({mode}) failed: {}",
            String::from_utf8_lossy(&rstatus.stderr)
        );
    }
    let (rw, rh, resized_off) = decode_rgb8(&std::fs::read(&resized_off_out).unwrap());
    let (rw2, rh2, resized_deb) = decode_rgb8(&std::fs::read(&resized_deb_out).unwrap());
    assert_eq!((rw, rh), (rw2, rh2));
    assert_eq!(rw, 64);
    let rrow = (rh as usize / 2) * rw as usize * 3;
    let diff_left = (resized_deb[rrow + 31 * 3] as i32 - resized_off[rrow + 31 * 3] as i32).abs();
    let diff_right = (resized_deb[rrow + 32 * 3] as i32 - resized_off[rrow + 32 * 3] as i32).abs();
    assert!(
        diff_left <= 10 && diff_right <= 10,
        "resized hard edge at x=32 diverged from resize oracle \
         (off=({}, {}), deb=({}, {}))",
        resized_off[rrow + 31 * 3],
        resized_off[rrow + 32 * 3],
        resized_deb[rrow + 31 * 3],
        resized_deb[rrow + 32 * 3],
    );

    let _ = std::fs::remove_dir_all(&dir);
}
