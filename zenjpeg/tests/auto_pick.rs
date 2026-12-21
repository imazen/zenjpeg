//! Integration tests for 3x2 `(YCbCr / XYB / QYbr) × (subsampled / full)` auto-pick encoding.

use std::sync::atomic::{AtomicBool, Ordering};

use enough::{Stop, StopReason, Unstoppable};
use zenjpeg::decoder::{Decoder, IdctMethod, Output, PixelFormat, Reconstruction, Rows};
use zenjpeg::encoder::auto_pick::{AutoPick, CandidateSet, FnScorer, PickObjective};
use zenjpeg::encoder::{ChromaSubsampling, ColorMode, EncoderConfig, PixelLayout, QYbrSubsampling};

fn make_photo_like(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    let mut s = 0x9E37_79B9u32;
    for y in 0..h {
        let fy = y as f32 / h.max(1) as f32;
        for x in 0..w {
            let fx = x as f32 / w.max(1) as f32;
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let grain = (((s >> 24) as i32 - 128) as f32) * 0.06;
            let base =
                128.0 + (fx * 9.0 + fy * 6.0).sin() * 55.0 + (fy * 23.0).cos() * 18.0 + grain;
            let r = (base + (fx * 5.0).cos() * 45.0).clamp(0.0, 255.0) as u8;
            let g = (base + (fy * 7.0).sin() * 30.0).clamp(0.0, 255.0) as u8;
            let b = (base - (fx * 4.0 + fy * 5.0).sin() * 50.0).clamp(0.0, 255.0) as u8;
            let i = (y * w + x) * 3;
            rgb[i] = r;
            rgb[i + 1] = g;
            rgb[i + 2] = b;
        }
    }
    rgb
}

/// High-saturation sharp red/blue checkerboard-and-lines graphic where 4:2:0 suffers heavy chroma blur.
fn make_sharp_chroma_graphic(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let stripe = ((x / 2) + (y / 2)) % 2 == 0;
            if stripe {
                rgb[i] = 235;
                rgb[i + 1] = 25;
                rgb[i + 2] = 35;
            } else {
                rgb[i] = 25;
                rgb[i + 1] = 40;
                rgb[i + 2] = 235;
            }
        }
    }
    rgb
}

/// Simple deterministic PSNR-based scorer (0..100 scale) requiring zero external metric crates.
fn psnr_scorer()
-> FnScorer<impl Fn(&[u8], &[u8], u32, u32) -> zenjpeg::encoder::Result<f64> + Send + Sync> {
    FnScorer::new(|orig: &[u8], dec: &[u8], _w: u32, _h: u32| {
        assert_eq!(orig.len(), dec.len());
        let mut mse = 0.0f64;
        for (&a, &b) in orig.iter().zip(dec.iter()) {
            let d = f64::from(a) - f64::from(b);
            mse += d * d;
        }
        mse /= orig.len().max(1) as f64;
        if mse <= 1e-12 {
            return Ok(100.0);
        }
        let psnr = 10.0 * (255.0 * 255.0 / mse).log10();
        // Map roughly 20..50 dB -> 40..100 so default lambda scale is reasonable.
        Ok((psnr * 2.0).clamp(0.0, 100.0))
    })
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
fn auto_pick_all_objectives_with_closure_scorer() {
    let (w, h) = (160u32, 120u32);
    let rgb = make_photo_like(w as usize, h as usize);
    let scorer = psnr_scorer();

    // 1. RateDistortion (1 pass across all 6 modes)
    let rd = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .objective(PickObjective::rate_distortion())
        .encode_rgb8(&rgb, w, h, &scorer, Unstoppable)
        .expect("RD auto_pick");
    assert_eq!(rd.candidates().len(), 6);
    assert_eq!(rd.total_encodes(), 6);
    assert!(rd.target_met());
    assert!(rd.candidates().iter().all(|c| c.rd_utility().is_some()));

    // Verify winning JPEG decodes cleanly and matches expected best RD utility.
    let best_util = rd
        .candidates()
        .iter()
        .map(|c| c.rd_utility().unwrap())
        .fold(f64::NEG_INFINITY, f64::max);
    let chosen_cand = rd
        .candidates()
        .iter()
        .find(|c| c.color_mode() == rd.chosen())
        .unwrap();
    assert!((chosen_cand.rd_utility().unwrap() - best_util).abs() < 1e-9);
    let dec = Decoder::new()
        .decode(rd.jpeg(), Unstoppable)
        .expect("decode RD winner");
    assert_eq!((dec.width(), dec.height()), (w, h));

    // 2. TargetScore: find smallest file reaching target score
    let target = 76.0;
    let ts = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .objective(PickObjective::target_score(target))
        .encode_rgb8(&rgb, w, h, &scorer, Unstoppable)
        .expect("TargetScore auto_pick");
    assert_eq!(ts.candidates().len(), 6);
    assert!(ts.target_met(), "expected target {target} to be achievable");
    assert!(ts.chosen_score() >= target);
    for c in ts.candidates().iter().filter(|c| c.target_met()) {
        assert!(
            ts.jpeg().len() <= c.bytes(),
            "winner {}B > feasible {:?} {}B",
            ts.jpeg().len(),
            c.color_mode(),
            c.bytes()
        );
    }

    // 3. TargetScore unachievable (> scorer ceiling 100.0) -> returns best-effort with target_met == false
    let unachievable = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .candidates(CandidateSet::ycbcr_only())
        .objective(PickObjective::TargetScore {
            min_score: 105.0,
            tolerance: 0.1,
            max_iters: 4,
        })
        .encode_rgb8(&rgb, w, h, &scorer, Unstoppable)
        .expect("unachievable target best-effort");
    assert!(!unachievable.target_met());
    assert_eq!(unachievable.candidates().len(), 2);

    // 4. MaxBytes: fit within budget and pick highest score
    let budget = (rd.jpeg().len() * 8) / 10;
    let mb = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .objective(PickObjective::max_bytes(budget))
        .encode_rgb8(&rgb, w, h, &scorer, Unstoppable)
        .expect("MaxBytes auto_pick");
    assert!(mb.target_met(), "budget {budget}B should be achievable");
    assert!(mb.jpeg().len() <= budget);
    for c in mb.candidates().iter().filter(|c| c.target_met()) {
        assert!(
            mb.chosen_score() + 1e-9 >= c.score(),
            "winner score {} < feasible {:?} score {}",
            mb.chosen_score(),
            c.color_mode(),
            c.score()
        );
    }
}

#[test]
fn auto_pick_candidate_presets_layouts_decoder_override_and_cancellation() {
    let (w, h) = (96u32, 64u32);
    let rgb = make_sharp_chroma_graphic(w as usize, h as usize);
    let scorer = psnr_scorer();

    assert_eq!(CandidateSet::all().len(), 6);
    assert_eq!(CandidateSet::subsampled().len(), 3);
    assert_eq!(CandidateSet::full().len(), 3);
    assert_eq!(CandidateSet::ycbcr_only().len(), 2);
    assert_eq!(CandidateSet::fast_decode().len(), 4);
    assert_eq!(
        CandidateSet::custom([
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::Quarter,
            },
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::Quarter,
            },
            ColorMode::QYbr {
                subsampling: QYbrSubsampling::Full,
            },
        ])
        .len(),
        2
    );

    // Sharp red/blue graphic: full-resolution mode must beat 4:2:0!
    let res = AutoPick::new(EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter))
        .candidates(CandidateSet::fast_decode())
        .objective(PickObjective::rate_distortion())
        .encode_rgb8(&rgb, w, h, &scorer, Unstoppable)
        .expect("sharp graphic fast_decode");
    assert_eq!(res.candidates().len(), 4);
    assert!(
        matches!(
            res.chosen(),
            ColorMode::YCbCr {
                subsampling: ChromaSubsampling::None
            } | ColorMode::QYbr {
                subsampling: QYbrSubsampling::Full
            }
        ),
        "expected full-chroma mode to win on sharp red/blue graphic, got {:?}",
        res.chosen()
    );

    // Decoder override with IdctMethod::Fractional works cleanly on YCbCr + QYbr + XYB.
    let frac_dec = Decoder::new().with_output(Output::Source {
        format: Rows::Rgb8,
        via: Reconstruction::Integer(IdctMethod::Fractional),
    });
    let res_frac = AutoPick::new(EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter))
        .candidates(CandidateSet::all())
        .decoder(frac_dec)
        .encode_rgb8(&rgb, w, h, &scorer, Unstoppable)
        .expect("fractional decoder override");
    assert_eq!(res_frac.candidates().len(), 6);

    // Invalid non-RGB decoder override fails closed.
    let bad_dec = Decoder::new().with_output(Output::Pixels {
        format: Some(PixelFormat::Bgr),
        target: zenjpeg::decoder::OutputTarget::Srgb8,
    });
    assert!(
        AutoPick::new(EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter))
            .candidates(CandidateSet::ycbcr_only())
            .decoder(bad_dec)
            .encode_rgb8(&rgb, w, h, &scorer, Unstoppable)
            .is_err()
    );

    // RGBA / BGR layout conversion matches RGB8 exactly.
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    let mut bgr = Vec::with_capacity((w * h * 3) as usize);
    for px in rgb.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        bgr.extend_from_slice(&[px[2], px[1], px[0]]);
    }
    let pick = AutoPick::new(EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter))
        .candidates(CandidateSet::ycbcr_only());
    let r_rgb = pick
        .encode_bytes(&rgb, w, h, PixelLayout::Rgb8Srgb, &scorer, Unstoppable)
        .unwrap();
    let r_rgba = pick
        .encode_bytes(&rgba, w, h, PixelLayout::Rgba8Srgb, &scorer, Unstoppable)
        .unwrap();
    let r_bgr = pick
        .encode_bytes(&bgr, w, h, PixelLayout::Bgr8Srgb, &scorer, Unstoppable)
        .unwrap();
    assert_eq!(r_rgb.jpeg(), r_rgba.jpeg());
    assert_eq!(r_rgb.jpeg(), r_bgr.jpeg());

    // Cooperative cancellation stops cleanly.
    let stop = FlagStop(AtomicBool::new(true));
    assert!(
        AutoPick::new(EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter))
            .encode_rgb8(&rgb, w, h, &scorer, stop)
            .is_err()
    );

    // Validation errors: empty candidates, bad quality bounds, bad max_bytes, NaN score.
    assert!(
        AutoPick::new(EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter))
            .candidates(CandidateSet::custom([]))
            .encode_rgb8(&rgb, w, h, &scorer, Unstoppable)
            .is_err()
    );
    assert!(
        AutoPick::new(EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter))
            .quality_bounds(90.0, 80.0)
            .encode_rgb8(&rgb, w, h, &scorer, Unstoppable)
            .is_err()
    );
    assert!(
        AutoPick::new(EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter))
            .objective(PickObjective::max_bytes(0))
            .encode_rgb8(&rgb, w, h, &scorer, Unstoppable)
            .is_err()
    );
    let nan_scorer = FnScorer::new(|_, _, _, _| Ok(f64::NAN));
    assert!(
        AutoPick::new(EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter))
            .candidates(CandidateSet::ycbcr_only())
            .encode_rgb8(&rgb, w, h, &nan_scorer, Unstoppable)
            .is_err()
    );
}

#[cfg(feature = "auto-pick")]
#[test]
fn auto_pick_zensim_builtin_scorer_all_objectives() {
    use zenjpeg::encoder::XybSubsampling;
    use zenjpeg::encoder::auto_pick::ZensimScorer;

    let (w, h) = (192u32, 128u32);
    let photo = make_photo_like(w as usize, h as usize);

    // 1. 1-pass RateDistortion across all 6 modes with ZensimScorer
    let rd = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .encode_rgb8_zensim(&photo, w, h, Unstoppable)
        .expect("zensim RD");
    assert_eq!(rd.candidates().len(), 6);
    assert_eq!(rd.total_encodes(), 6);
    assert!(rd.chosen_score() > 50.0);
    assert!(rd.target_met());

    // Verify all 6 candidate modes were evaluated and decoded cleanly
    let expected_modes = [
        ColorMode::YCbCr {
            subsampling: ChromaSubsampling::Quarter,
        },
        ColorMode::YCbCr {
            subsampling: ChromaSubsampling::None,
        },
        ColorMode::Xyb {
            subsampling: XybSubsampling::BQuarter,
        },
        ColorMode::Xyb {
            subsampling: XybSubsampling::Full,
        },
        ColorMode::QYbr {
            subsampling: QYbrSubsampling::ByQuarter,
        },
        ColorMode::QYbr {
            subsampling: QYbrSubsampling::Full,
        },
    ];
    for (c, &exp) in rd.candidates().iter().zip(&expected_modes) {
        assert_eq!(c.color_mode(), exp);
        assert!(c.bytes() > 100);
        assert!(c.score().is_finite());
    }

    // 2. TargetScore with explicit ZensimScorer
    let target_score = 80.0;
    let ts = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .objective(PickObjective::target_score(target_score))
        .encode_rgb8(&photo, w, h, &ZensimScorer::new(), Unstoppable)
        .expect("zensim TargetScore");
    assert!(ts.target_met());
    assert!(ts.chosen_score() >= target_score);
    for c in ts.candidates().iter().filter(|c| c.target_met()) {
        assert!(ts.jpeg().len() <= c.bytes());
    }

    // 3. MaxBytes with ZensimScorer
    let budget = (rd.jpeg().len() * 85) / 100;
    let mb = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .objective(PickObjective::max_bytes(budget))
        .encode_rgb8_zensim(&photo, w, h, Unstoppable)
        .expect("zensim MaxBytes");
    assert!(mb.target_met());
    assert!(mb.jpeg().len() <= budget);

    // 4. Sharp chroma graphic with ZensimScorer picks full-resolution over YCbCr 4:2:0
    let graphic = make_sharp_chroma_graphic(w as usize, h as usize);
    let gr = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .auto_pick()
        .encode_rgb8_zensim(&graphic, w, h, Unstoppable)
        .expect("zensim sharp graphic");
    let y420_score = gr.candidates()[0].score();
    assert!(
        gr.chosen_score() > y420_score + 5.0,
        "expected auto_pick to beat YCbCr 4:2:0 ({y420_score:.2}) on sharp graphic, got {:?} ({:.2})",
        gr.chosen(),
        gr.chosen_score()
    );
}
