//! Integration tests for `zenpsy_api::PatchSession`-driven perceptual block RDO,
//! `ZenpsyScorer`, `target_quality::encode_rgb8_with_zenpsy`, and unified
//! `AutoPick` + `PatchRdo` encoding.

use std::sync::atomic::{AtomicBool, Ordering};

use enough::{Stop, StopReason, Unstoppable};
use zenjpeg::decoder::Decoder;
use zenjpeg::encoder::auto_pick::{
    CandidateSet, PickObjective, PreparedScorer, QualityScorer, ZenpsyScorer, default_rd_lambda,
};
use zenjpeg::encoder::patch_rdo::{PatchRdo, PatchRdoConfig};
use zenjpeg::encoder::{
    ChromaSubsampling, ColorMode, EncoderConfig, HuffmanStrategy, OptimizationPreset, PixelLayout,
    QYbrSubsampling, XybSubsampling,
};
use zenjpeg::target_quality::{TargetOptions, encode_rgb8_with_zenpsy};
use zensim::ZensimProfile;
use zensim::zenpsy::ZenpsyMetric;

fn make_photo_like(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    let mut s = 0x9E37_79B9u32;
    for y in 0..h {
        let fy = y as f32 / h.max(1) as f32;
        for x in 0..w {
            let fx = x as f32 / w.max(1) as f32;
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let grain = (((s >> 24) as i32 - 128) as f32) * 0.08;
            let base =
                128.0 + (fx * 11.0 + fy * 7.0).sin() * 58.0 + (fy * 29.0).cos() * 20.0 + grain;
            // Add a sharp edge block + textured region to give RDO clear contrast across blocks.
            let edge = if x > w / 3 && x < w * 2 / 3 && y > h / 3 && y < h * 2 / 3 {
                if ((x / 4) + (y / 4)) % 2 == 0 {
                    35.0
                } else {
                    -35.0
                }
            } else {
                0.0
            };
            let r = (base + edge + (fx * 5.0).cos() * 45.0).clamp(0.0, 255.0) as u8;
            let g = (base + edge * 0.5 + (fy * 7.0).sin() * 30.0).clamp(0.0, 255.0) as u8;
            let b =
                (base - edge * 0.7 - (fx * 4.0 + fy * 5.0).sin() * 50.0).clamp(0.0, 255.0) as u8;
            let i = (y * w + x) * 3;
            rgb[i] = r;
            rgb[i + 1] = g;
            rgb[i + 2] = b;
        }
    }
    rgb
}

fn score_decoded_zensim_b(metric: &ZenpsyMetric, orig: &[u8], jpeg: &[u8], w: u32, h: u32) -> f64 {
    let dec = Decoder::new()
        .auto_orient(false)
        .decode(jpeg, Unstoppable)
        .expect("decode JPEG");
    let dec_rgb = match dec.format() {
        zenjpeg::decoder::PixelFormat::Rgb => dec.into_pixels_u8().unwrap(),
        zenjpeg::decoder::PixelFormat::Gray => dec
            .into_pixels_u8()
            .unwrap()
            .into_iter()
            .flat_map(|g| [g, g, g])
            .collect(),
        other => panic!("unexpected decoded format {other:?}"),
    };
    let scorer = ZenpsyScorer::new(metric);
    let prep = scorer.prepare(orig, w, h).expect("prepare zensim");
    prep.score(&dec_rgb).expect("score zensim")
}

struct FlagStop(AtomicBool);

impl Stop for FlagStop {
    fn check(&self) -> core::result::Result<(), StopReason> {
        if self.0.load(Ordering::Relaxed) {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn patch_rdo_zensim_b_all_color_modes_and_decoder_parity() {
    let (w, h) = (128u32, 96u32);
    let rgb = make_photo_like(w as usize, h as usize);
    let metric = ZenpsyMetric::for_rdo(ZensimProfile::B);

    let configs: &[(&str, EncoderConfig)] = &[
        (
            "ycbcr_420_prog",
            EncoderConfig::ycbcr(72.0, ChromaSubsampling::Quarter)
                .optimization(OptimizationPreset::HybridMaxCompression),
        ),
        (
            "ycbcr_444_seq",
            EncoderConfig::ycbcr(72.0, ChromaSubsampling::None)
                .progressive(false)
                .optimization(OptimizationPreset::HybridBaseline),
        ),
        (
            "ycbcr_422_prog",
            EncoderConfig::ycbcr(72.0, ChromaSubsampling::HalfHorizontal),
        ),
        (
            "ycbcr_440_prog",
            EncoderConfig::ycbcr(72.0, ChromaSubsampling::HalfVertical),
        ),
        (
            "qybr_byquarter_prog",
            EncoderConfig::qybr(72.0, QYbrSubsampling::ByQuarter)
                .optimization(OptimizationPreset::HybridMaxCompression),
        ),
        (
            "qybr_full_prog",
            EncoderConfig::qybr(72.0, QYbrSubsampling::Full)
                .optimization(OptimizationPreset::HybridMaxCompression),
        ),
        (
            "xyb_bquarter_prog",
            EncoderConfig::xyb(72.0, XybSubsampling::BQuarter)
                .optimization(OptimizationPreset::HybridMaxCompression),
        ),
        (
            "xyb_full_prog",
            EncoderConfig::xyb(72.0, XybSubsampling::Full)
                .optimization(OptimizationPreset::HybridMaxCompression),
        ),
        (
            "grayscale_seq_restart",
            EncoderConfig::grayscale(72.0)
                .progressive(false)
                .restart_mcu_rows(2),
        ),
        (
            "rgb_fixed_huffman_upgrade",
            EncoderConfig::ycbcr(72.0, ChromaSubsampling::None)
                .color_mode(ColorMode::Rgb)
                .progressive(false)
                .huffman(HuffmanStrategy::Fixed),
        ),
    ];

    for (name, cfg) in configs {
        let res = cfg
            .clone()
            .patch_rdo()
            .passes(1)
            .max_probes_per_block(6)
            .encode_rgb8(&rgb, w, h, &metric, Unstoppable)
            .unwrap_or_else(|e| panic!("patch_rdo failed for {name}: {e}"));

        // Verify valid JPEG decode + exact dimensions
        let dec = Decoder::new()
            .auto_orient(false)
            .decode(res.jpeg(), Unstoppable)
            .unwrap_or_else(|e| panic!("decode failed for {name}: {e}"));
        assert_eq!((dec.width(), dec.height()), (w, h), "{name} dims");

        // Compare internal refined_score against true decoded score of the emitted JPEG:
        // confirms PlaneReconstructor matches Decoder::new() accurately!
        let true_refined = score_decoded_zensim_b(&metric, &rgb, res.jpeg(), w, h);
        let drift = (res.refined_score() - true_refined).abs();
        assert!(
            drift < 0.25,
            "{name}: PlaneReconstructor drift {drift:.4} (internal={:.4}, decoded={:.4})",
            res.refined_score(),
            true_refined
        );

        let lam = default_rd_lambda(72.0);
        let base_u = res.baseline_score() - lam * (res.baseline_bytes() as f64).ln();
        let ref_u = true_refined - lam * (res.refined_bytes() as f64).ln();
        assert!(
            res.patches_probed() > 0 && res.blocks_visited() > 0,
            "{name}: expected probes > 0"
        );
        // Allow small Huffman table re-estimation wiggle on tiny 128x96 images, while
        // verifying internal Lagrangian objective never decreases.
        let int_u = res.refined_score() - lam * (res.refined_bytes() as f64).ln();
        eprintln!(
            "{name:26} base={:5}B ({:6.2}) -> ref={:5}B ({:6.2}, true={:6.2}, drift={:.4}) commits={}/{} dU={:+.3}",
            res.baseline_bytes(),
            res.baseline_score(),
            res.refined_bytes(),
            res.refined_score(),
            true_refined,
            drift,
            res.patches_committed(),
            res.patches_probed(),
            ref_u - base_u
        );
        assert!(
            int_u >= base_u - 0.5,
            "{name}: internal utility regressed unexpectedly: base={base_u:.3} int={int_u:.3}"
        );
    }
}

#[test]
fn auto_pick_and_target_quality_with_zenpsy_and_patch_rdo() {
    let (w, h) = (128u32, 96u32);
    let rgb = make_photo_like(w as usize, h as usize);
    let metric = ZenpsyMetric::for_rdo(ZensimProfile::B);

    // 1. target_quality::encode_rgb8_with_zenpsy
    let tq = encode_rgb8_with_zenpsy(
        &EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter),
        &rgb,
        w,
        h,
        78.0,
        &TargetOptions {
            tolerance: 1.0,
            max_encodes: 8,
            ..Default::default()
        },
        &metric,
        Unstoppable,
    )
    .expect("encode_rgb8_with_zenpsy");
    assert!(tq.search.converged);
    assert!(tq.search.score >= 77.0);
    assert!(!tq.data.is_empty());

    // 2. AutoPick::encode_rgb8_zenpsy + encode_bytes_zenpsy (all 3 objectives)
    let rd = EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .candidates(CandidateSet::fast_decode())
        .encode_rgb8_zenpsy(&rgb, w, h, &metric, Unstoppable)
        .expect("encode_rgb8_zenpsy RD");
    assert_eq!(rd.candidates().len(), 4);
    assert!(rd.chosen_score() > 50.0);

    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for px in rgb.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    let rd_rgba = EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .candidates(CandidateSet::ycbcr_only())
        .encode_bytes_zenpsy(&rgba, w, h, PixelLayout::Rgba8Srgb, &metric, Unstoppable)
        .expect("encode_bytes_zenpsy");
    assert!(!rd_rgba.jpeg().is_empty());

    // 3. Unified AutoPick + PatchRdo reusing ONE prepared reference!
    let pr_cfg = PatchRdoConfig::new().passes(1).max_probes_per_block(4);
    let rd_pr = EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .candidates(CandidateSet::ycbcr_only())
        .encode_rgb8_zenpsy_patch_rdo(&rgb, w, h, &metric, pr_cfg, Unstoppable)
        .expect("AutoPick + PatchRdo RD");
    assert!(rd_pr.target_met());

    let ts_pr = EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .candidates(CandidateSet::ycbcr_only())
        .objective(PickObjective::target_score(75.0))
        .encode_rgb8_zenpsy_patch_rdo(&rgb, w, h, &metric, pr_cfg, Unstoppable)
        .expect("AutoPick + PatchRdo TargetScore");
    assert!(ts_pr.target_met());
    assert!(ts_pr.chosen_score() >= 75.0);

    let budget = (rd.jpeg().len() * 11) / 10;
    let mb_pr = EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .candidates(CandidateSet::ycbcr_only())
        .objective(PickObjective::max_bytes(budget))
        .encode_bytes_zenpsy_patch_rdo(
            &rgba,
            w,
            h,
            PixelLayout::Rgba8Srgb,
            &metric,
            pr_cfg,
            Unstoppable,
        )
        .expect("AutoPick + PatchRdo MaxBytes");
    assert!(mb_pr.target_met());
    assert!(mb_pr.jpeg().len() <= budget);

    // 4. PatchRdo validation & cancellation errors
    let base = || PatchRdo::new(EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter));
    assert!(
        base()
            .encode_rgb8(&rgb, 0, h, &metric, Unstoppable)
            .is_err()
    );
    assert!(
        base()
            .encode_rgb8(&rgb, w, 0, &metric, Unstoppable)
            .is_err()
    );
    assert!(
        base()
            .encode_rgb8(&rgb[..3], w, h, &metric, Unstoppable)
            .is_err()
    );
    assert!(
        base()
            .lambda(f64::NAN)
            .encode_rgb8(&rgb, w, h, &metric, Unstoppable)
            .is_err()
    );
    assert!(
        base()
            .lambda(-1.0)
            .encode_rgb8(&rgb, w, h, &metric, Unstoppable)
            .is_err()
    );
    assert!(
        base()
            .passes(0)
            .encode_rgb8(&rgb, w, h, &metric, Unstoppable)
            .is_err()
    );
    assert!(
        base()
            .max_probes_per_block(0)
            .encode_rgb8(&rgb, w, h, &metric, Unstoppable)
            .is_err()
    );
    assert!(
        base()
            .config(PatchRdoConfig::new().min_gain(-0.1))
            .encode_rgb8(&rgb, w, h, &metric, Unstoppable)
            .is_err()
    );
    assert!(
        base()
            .encode_rgb8(&rgb, w, h, &metric, FlagStop(AtomicBool::new(true)))
            .is_err()
    );
    // High min_gain exercises zero-commit fast path
    let zero_commit = base()
        .config(
            PatchRdoConfig::new()
                .min_gain(1_000.0)
                .optimize_chroma(false)
                .optimize_dc(false)
                .max_probes_per_block(2),
        )
        .encode_rgb8(&rgb, w, h, &metric, Unstoppable)
        .expect("zero-commit fast path");
    assert_eq!(zero_commit.patches_committed(), 0);
    assert_eq!(zero_commit.baseline_bytes(), zero_commit.refined_bytes());
    assert!(!zero_commit.into_jpeg().is_empty());
}

/// Empirical cross-metric BD-rate evaluation on CID22-512 training images
/// (never touches frozen `imazen-26/splits/test/`).
/// Run with: `cargo test -p zenjpeg --release --test patch_rdo eval_patch_rdo_cid22_training -- --ignored --nocapture`
#[test]
#[ignore]
fn eval_patch_rdo_cid22_training() {
    use std::path::PathBuf;
    use std::time::Instant;

    let home = std::env::var("HOME").expect("HOME");
    let dir = PathBuf::from(home).join("work/codec-corpus/CID22/CID22-512/training");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("CID22 training dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "png"))
        .collect();
    paths.sort();
    paths.truncate(8);

    let images: Vec<(String, u32, u32, Vec<u8>)> = paths
        .into_iter()
        .map(|p| {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            let file = std::fs::File::open(&p).unwrap();
            let decoder = png::Decoder::new(std::io::BufReader::new(file));
            let mut reader = decoder.read_info().unwrap();
            let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
            let info = reader.next_frame(&mut buf).unwrap();
            let raw = &buf[..info.buffer_size()];
            let rgb = match info.color_type {
                png::ColorType::Rgb => raw.to_vec(),
                png::ColorType::Rgba => raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|c| [c[0], c[1], c[2]])
                    .collect(),
                other => panic!("unsupported png color {other:?}"),
            };
            (name, info.width, info.height, rgb)
        })
        .collect();

    let metric = ZenpsyMetric::for_rdo(ZensimProfile::B);
    let qualities = [55.0f32, 68.0, 78.0, 86.0, 92.0];

    let eval_curve = |label: &str, mode: ColorMode, pr_cfg: Option<PatchRdoConfig>| {
        let mut total_ms = 0.0f64;
        let mut curves: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::new();
        for (_name, w, h, rgb) in &images {
            let mut bpps = Vec::new();
            let mut zs_scores = Vec::new();
            let mut s2_scores = Vec::new();
            let mut ba_scores = Vec::new();

            let orig_s2 = fast_ssim2::PixelView::new(
                rgb,
                *w,
                *h,
                *w as usize * 3,
                fast_ssim2::PixelFormat::RGB8_SRGB,
            )
            .unwrap();
            let orig_ba = imgref::Img::new(
                rgb.as_chunks::<3>()
                    .0
                    .iter()
                    .map(|c| rgb::RGB8::new(c[0], c[1], c[2]))
                    .collect::<Vec<_>>(),
                *w as usize,
                *h as usize,
            );

            let scorer = ZenpsyScorer::new(&metric);
            let zs_prep = scorer.prepare(rgb, *w, *h).unwrap();

            for &q in &qualities {
                let cfg = EncoderConfig::ycbcr(q, ChromaSubsampling::Quarter)
                    .color_mode(mode)
                    .optimization(OptimizationPreset::HybridMaxCompression);
                let t0 = Instant::now();
                let jpeg = if let Some(pc) = pr_cfg {
                    cfg.patch_rdo()
                        .config(pc)
                        .encode_rgb8(rgb, *w, *h, &metric, Unstoppable)
                        .unwrap()
                        .into_jpeg()
                } else {
                    let mut enc = cfg
                        .encode_from_bytes(*w, *h, PixelLayout::Rgb8Srgb)
                        .unwrap();
                    enc.push_packed(rgb, Unstoppable).unwrap();
                    enc.finish().unwrap()
                };
                total_ms += t0.elapsed().as_secs_f64() * 1000.0;

                let dec = Decoder::new()
                    .auto_orient(false)
                    .decode(&jpeg, Unstoppable)
                    .unwrap()
                    .into_pixels_u8()
                    .unwrap();

                let bpp = (jpeg.len() as f64 * 8.0) / (*w as f64 * *h as f64);
                let zs = zs_prep.score(&dec).unwrap();
                let s2_img = fast_ssim2::PixelView::new(
                    &dec,
                    *w,
                    *h,
                    *w as usize * 3,
                    fast_ssim2::PixelFormat::RGB8_SRGB,
                )
                .unwrap();
                let s2 = fast_ssim2::compute_ssimulacra2(&orig_s2, &s2_img).unwrap();
                let dec_ba = imgref::Img::new(
                    dec.as_chunks::<3>()
                        .0
                        .iter()
                        .map(|c| rgb::RGB8::new(c[0], c[1], c[2]))
                        .collect::<Vec<_>>(),
                    *w as usize,
                    *h as usize,
                );
                let ba = butteraugli::butteraugli(
                    orig_ba.as_ref(),
                    dec_ba.as_ref(),
                    &butteraugli::ButteraugliParams::default(),
                )
                .unwrap()
                .score;

                bpps.push(bpp);
                zs_scores.push(zs);
                s2_scores.push(s2);
                ba_scores.push(-ba); // negate so higher = better for BD-rate
            }
            curves.push((bpps, zs_scores, s2_scores, ba_scores));
        }
        let avg_ms = total_ms / (images.len() * qualities.len()) as f64;
        eprintln!("{label:36} avg={avg_ms:6.1} ms/img");
        curves
    };

    fn bd_rate_pct(r1: &[f64], q1: &[f64], r2: &[f64], q2: &[f64]) -> f64 {
        // Simple piecewise-linear log-rate integral over overlapping quality range.
        let q_lo = q1
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .max(q2.iter().copied().fold(f64::INFINITY, f64::min));
        let q_hi = q1
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .min(q2.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        if q_hi <= q_lo {
            return f64::NAN;
        }
        let interp_ln_r = |rs: &[f64], qs: &[f64], q: f64| -> f64 {
            for i in 0..qs.len() - 1 {
                if q >= qs[i] && q <= qs[i + 1] {
                    let t = (q - qs[i]) / (qs[i + 1] - qs[i]).max(1e-12);
                    return rs[i].ln() + t * (rs[i + 1].ln() - rs[i].ln());
                }
            }
            rs[0].ln()
        };
        let n = 200;
        let dq = (q_hi - q_lo) / n as f64;
        let mut sum = 0.0;
        for i in 0..n {
            let q = q_lo + (i as f64 + 0.5) * dq;
            sum += interp_ln_r(r2, q2, q) - interp_ln_r(r1, q1, q);
        }
        let avg_diff = sum / n as f64;
        (avg_diff.exp() - 1.0) * 100.0
    }

    let report_bd = |name: &str,
                     base: &[(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)],
                     test: &[(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)]| {
        let mut zs_bds = Vec::new();
        let mut s2_bds = Vec::new();
        let mut ba_bds = Vec::new();
        for (b, t) in base.iter().zip(test) {
            zs_bds.push(bd_rate_pct(&b.0, &b.1, &t.0, &t.1));
            s2_bds.push(bd_rate_pct(&b.0, &b.2, &t.0, &t.2));
            ba_bds.push(bd_rate_pct(&b.0, &b.3, &t.0, &t.3));
        }
        let mean = |v: &[f64]| v.iter().copied().sum::<f64>() / v.len() as f64;
        eprintln!(
            "  BD-rate {name:30}: zensim-b={:+.2}%  ssim2={:+.2}%  butteraugli={:+.2}%",
            mean(&zs_bds),
            mean(&s2_bds),
            mean(&ba_bds)
        );
    };

    for (mname, mode) in [
        (
            "YCbCr-420",
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::Quarter,
            },
        ),
        (
            "QYbr-ByQuarter",
            ColorMode::QYbr {
                subsampling: QYbrSubsampling::ByQuarter,
            },
        ),
        (
            "XYB-BQuarter",
            ColorMode::Xyb {
                subsampling: XybSubsampling::BQuarter,
            },
        ),
    ] {
        eprintln!("\n=== {mname} (CID22-512 training, n={}) ===", images.len());
        let base = eval_curve(&format!("{mname} HybridMax baseline"), mode, None);
        let res = eval_curve(
            &format!("{mname} PatchRdo default (1p cap=1.30)"),
            mode,
            Some(PatchRdoConfig::default()),
        );
        report_bd("default (1p cap=1.30)", &base, &res);
    }

    // Unified 6-way AutoPick vs AutoPick + PatchRdo (reusing ONE prepared zensim-b reference)
    eprintln!(
        "\n=== AutoPick 6-way vs AutoPick+PatchRdo (CID22-512 training, n={}) ===",
        images.len()
    );
    let eval_autopick = |label: &str, with_patch_rdo: bool| {
        let mut total_ms = 0.0f64;
        let mut curves: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::new();
        for (_name, w, h, rgb) in &images {
            let mut bpps = Vec::new();
            let mut zs_scores = Vec::new();
            let mut s2_scores = Vec::new();
            let mut ba_scores = Vec::new();
            let orig_s2 = fast_ssim2::PixelView::new(
                rgb,
                *w,
                *h,
                *w as usize * 3,
                fast_ssim2::PixelFormat::RGB8_SRGB,
            )
            .unwrap();
            let orig_ba = imgref::Img::new(
                rgb.as_chunks::<3>()
                    .0
                    .iter()
                    .map(|c| rgb::RGB8::new(c[0], c[1], c[2]))
                    .collect::<Vec<_>>(),
                *w as usize,
                *h as usize,
            );
            let scorer = ZenpsyScorer::new(&metric);
            let zs_prep = scorer.prepare(rgb, *w, *h).unwrap();
            for &q in &qualities {
                let cfg = EncoderConfig::ycbcr(q, ChromaSubsampling::Quarter)
                    .optimization(OptimizationPreset::HybridMaxCompression);
                let t0 = Instant::now();
                let picked = if with_patch_rdo {
                    cfg.auto_pick()
                        .encode_rgb8_zenpsy_patch_rdo(
                            rgb,
                            *w,
                            *h,
                            &metric,
                            PatchRdoConfig::default(),
                            Unstoppable,
                        )
                        .unwrap()
                } else {
                    cfg.auto_pick()
                        .encode_rgb8_zenpsy(rgb, *w, *h, &metric, Unstoppable)
                        .unwrap()
                };
                total_ms += t0.elapsed().as_secs_f64() * 1000.0;
                let jpeg = picked.into_jpeg();
                let dec = Decoder::new()
                    .auto_orient(false)
                    .decode(&jpeg, Unstoppable)
                    .unwrap()
                    .into_pixels_u8()
                    .unwrap();
                let bpp = (jpeg.len() as f64 * 8.0) / (*w as f64 * *h as f64);
                let zs = zs_prep.score(&dec).unwrap();
                let s2_img = fast_ssim2::PixelView::new(
                    &dec,
                    *w,
                    *h,
                    *w as usize * 3,
                    fast_ssim2::PixelFormat::RGB8_SRGB,
                )
                .unwrap();
                let s2 = fast_ssim2::compute_ssimulacra2(&orig_s2, &s2_img).unwrap();
                let dec_ba = imgref::Img::new(
                    dec.as_chunks::<3>()
                        .0
                        .iter()
                        .map(|c| rgb::RGB8::new(c[0], c[1], c[2]))
                        .collect::<Vec<_>>(),
                    *w as usize,
                    *h as usize,
                );
                let ba = butteraugli::butteraugli(
                    orig_ba.as_ref(),
                    dec_ba.as_ref(),
                    &butteraugli::ButteraugliParams::default(),
                )
                .unwrap()
                .score;
                bpps.push(bpp);
                zs_scores.push(zs);
                s2_scores.push(s2);
                ba_scores.push(-ba);
            }
            curves.push((bpps, zs_scores, s2_scores, ba_scores));
        }
        let avg_ms = total_ms / (images.len() * qualities.len()) as f64;
        eprintln!("{label:36} avg={avg_ms:6.1} ms/img");
        curves
    };
    let y420_base = eval_curve(
        "YCbCr-420 HybridMax baseline",
        ColorMode::YCbCr {
            subsampling: ChromaSubsampling::Quarter,
        },
        None,
    );
    let ap_only = eval_autopick("AutoPick 6-way (zensim-b)", false);
    let ap_pr = eval_autopick("AutoPick 6-way + PatchRdo", true);
    report_bd("AutoPick vs YCbCr-420", &y420_base, &ap_only);
    report_bd("AutoPick+PatchRdo vs YCbCr-420", &y420_base, &ap_pr);
    report_bd("AutoPick+PatchRdo vs AutoPick", &ap_only, &ap_pr);
}

#[test]
fn map_aq_and_auto_lambda_with_zensim_and_independent_decode() {
    use zenjpeg::encoder::map_aq::{MapAqConfig, MapBlockPool, MapCenterMode};
    use zenpsy_api::{EvalOpts, FrameView};

    let (w, h) = (128u32, 96u32);
    let rgb = make_photo_like(w as usize, h as usize);
    let metric = ZenpsyMetric::for_rdo(ZensimProfile::B);

    // YCbCr 4:2:0 MapAq verified with independent zune-jpeg decode
    let map_res = EncoderConfig::ycbcr(72.0, ChromaSubsampling::Quarter)
        .optimization(OptimizationPreset::HybridMaxCompression)
        .map_aq()
        .config(
            MapAqConfig::new()
                .strength(0.6)
                .iterations(2)
                .pool(MapBlockPool::Rms)
                .center(MapCenterMode::ActiveGeomMean)
                .preserve_geom_mean(true),
        )
        .encode_rgb8(&rgb, w, h, &metric, Unstoppable)
        .expect("map_aq ycbcr");
    let mut zune = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(map_res.jpeg()));
    let zune_rgb = zune.decode().expect("zune-jpeg decode map_aq output");
    assert_eq!(zune_rgb.len(), rgb.len());

    // QYbr & XYB MapAq + chained PatchRdo with auto_lambda(true)
    let ref_view = FrameView::Packed(
        zenpixels::PixelView::new(&rgb, w, h, w as usize * 3, &zenpixels::formats::RGB8_SRGB)
            .unwrap(),
    );
    let mut prep =
        zenpsy_api::prepare_reference(&metric, &ref_view, EvalOpts::new()).expect("prepare zensim");
    for cfg in [
        EncoderConfig::qybr(72.0, QYbrSubsampling::ByQuarter)
            .optimization(OptimizationPreset::HybridMaxCompression),
        EncoderConfig::xyb(72.0, XybSubsampling::BQuarter)
            .optimization(OptimizationPreset::HybridMaxCompression),
    ] {
        let chained = cfg
            .map_aq()
            .encode_rgb8_with_prepared_and_patch_rdo(
                &rgb,
                w,
                h,
                &mut prep,
                PatchRdoConfig::new().auto_lambda(true),
                Unstoppable,
            )
            .expect("chained map_aq + patch_rdo");
        let dec = Decoder::new()
            .auto_orient(false)
            .decode(chained.jpeg(), Unstoppable)
            .expect("decode chained output");
        assert_eq!((dec.width(), dec.height()), (w, h));
    }

    // AutoPick + PatchRdo with auto_lambda(true)
    let picked = EncoderConfig::ycbcr(72.0, ChromaSubsampling::Quarter)
        .optimization(OptimizationPreset::HybridMaxCompression)
        .auto_pick()
        .candidates(CandidateSet::subsampled())
        .objective(PickObjective::rate_distortion())
        .encode_rgb8_zenpsy_patch_rdo(
            &rgb,
            w,
            h,
            &metric,
            PatchRdoConfig::new().auto_lambda(true),
            Unstoppable,
        )
        .expect("auto_pick + auto_lambda patch_rdo");
    let dec = Decoder::new()
        .auto_orient(false)
        .decode(picked.jpeg(), Unstoppable)
        .expect("decode auto_pick output");
    assert_eq!((dec.width(), dec.height()), (w, h));
}
