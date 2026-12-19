//! Encoder regression tests: dispatch parity, quality floor, size bounds, content tracking.
//!
//! Replaces the old byte-exact SHA256 locked hash approach with four
//! independent property tests that are robust to legitimate SIMD rounding
//! differences across architectures.
//!
//! 1. **Dispatch parity**: output identical regardless of SIMD token tier
//! 2. **Quality floor**: zensim score vs source must exceed threshold
//! 3. **Size bounds**: encoded size within +0.3% of stored baseline
//! 4. **Content tracking**: zensim-regress checksums on decoded output

use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
use enough::Unstoppable;
use zenjpeg::decoder::Decoder;
use zenjpeg::encoder::{
    ChromaSubsampling, DownsamplingMethod, EncoderConfig, OptimizationPreset, PixelLayout,
    XybSubsampling,
};

// =============================================================================
// Test image
// =============================================================================

fn load_frymire() -> (Vec<u8>, u32, u32) {
    let img = zenjpeg_bench_utils::load_png(std::path::Path::new("tests/images/frymire.png"))
        .expect("frymire.png not found");
    let (buf, w, h) = img.into_contiguous_buf();
    let bytes: Vec<u8> = buf.iter().flat_map(|p| [p.r, p.g, p.b]).collect();
    (bytes, w as u32, h as u32)
}

// =============================================================================
// Encoder configs
// =============================================================================

struct Config {
    name: &'static str,
    progressive: bool,
    subsampling: ChromaSubsampling,
    optimize_huffman: bool,
    #[allow(dead_code)]
    downsampling: DownsamplingMethod,
}

impl Config {
    fn encode(&self, rgb: &[u8], w: u32, h: u32, quality: f32) -> Vec<u8> {
        let cfg = EncoderConfig::ycbcr(quality, self.subsampling)
            .progressive(self.progressive)
            .downsampling_method(self.downsampling)
            .optimize_huffman(self.optimize_huffman);
        let mut enc = cfg.encode_from_bytes(w, h, PixelLayout::Rgb8Srgb).unwrap();
        enc.push_packed(rgb, Unstoppable).unwrap();
        let jpeg = enc.finish().unwrap();
        // Cross-tier byte comparisons pass even when EVERY tier is corrupt —
        // each compared stream must also decode (2026-08-26 fixed-table audit).
        let decoded = zenjpeg::decoder::Decoder::new()
            .decode(&jpeg, Unstoppable)
            .unwrap_or_else(|e| panic!("{}: encoded stream does not decode: {e}", self.name));
        assert_eq!((decoded.width(), decoded.height()), (w, h), "{}", self.name);
        jpeg
    }
}

const CONFIGS: &[Config] = &[
    Config {
        name: "baseline_444_opt",
        progressive: false,
        subsampling: ChromaSubsampling::None,
        optimize_huffman: true,
        downsampling: DownsamplingMethod::Box,
    },
    Config {
        name: "baseline_420_opt",
        progressive: false,
        subsampling: ChromaSubsampling::Quarter,
        optimize_huffman: true,
        downsampling: DownsamplingMethod::Box,
    },
    Config {
        name: "progressive_444_opt",
        progressive: true,
        subsampling: ChromaSubsampling::None,
        optimize_huffman: true,
        downsampling: DownsamplingMethod::Box,
    },
    Config {
        name: "progressive_420_opt",
        progressive: true,
        subsampling: ChromaSubsampling::Quarter,
        optimize_huffman: true,
        downsampling: DownsamplingMethod::Box,
    },
];

const QUALITY_LEVELS: &[u8] = &[50, 75, 90];

// =============================================================================
// 1. Dispatch parity: all token permutations produce identical output
// =============================================================================

/// Verifies that all archmage SIMD dispatch tiers produce byte-identical
/// encoder output. This catches rounding divergence between SIMD backends.
#[test]
fn test_dispatch_parity() {
    let (rgb, w, h) = load_frymire();

    for config in CONFIGS {
        for &q in QUALITY_LEVELS {
            let mut reference: Option<Vec<u8>> = None;

            let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
                let jpeg = config.encode(&rgb, w, h, q as f32);

                match &reference {
                    None => {
                        reference = Some(jpeg);
                    }
                    Some(ref_jpeg) => assert!(
                        jpeg == *ref_jpeg,
                        "{} Q{}: output at {perm} differs from the first permutation \
                         ({} vs {} bytes, first difference at byte {})",
                        config.name,
                        q,
                        jpeg.len(),
                        ref_jpeg.len(),
                        first_difference(&jpeg, ref_jpeg),
                    ),
                }
            });

            let size = reference.as_ref().map(|r| r.len()).unwrap_or(0);
            eprintln!(
                "{} Q{}: {} permutations, all identical ({} bytes)",
                config.name, q, report.permutations_run, size
            );
        }
    }
}

/// Index of the first byte where two encodes differ (the shorter length if one is a prefix).
fn first_difference(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .unwrap_or(a.len().min(b.len()))
}

/// Noise over a flat patch, the image that exposed the XYB trellis divergence.
fn patterned_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            if x < w / 3 && y < h / 3 {
                rgb.extend_from_slice(&[136, 144, 152]);
            } else {
                let hash = (((x as u32).wrapping_mul(31337) ^ (y as u32).wrapping_mul(7919))
                    .wrapping_mul(2654435761)
                    >> 24) as u8;
                let r = ((x * 255 / w) as u8).saturating_add(hash & 0x3F);
                let g = ((y * 255 / h) as u8).saturating_add((hash >> 2) & 0x3F);
                let b = (((x + y) * 127 / (w + h)) as u8).saturating_add((hash >> 4) & 0x3F);
                rgb.extend_from_slice(&[r, g, b]);
            }
        }
    }
    rgb
}

/// Every SIMD tier writes the same bytes for trellis, XYB and the other
/// float-heavy configurations, on an odd-sized photo crop and a synthetic image.
///
/// The tiers once rounded differently: the generic forward DCT (scalar, NEON,
/// WASM) multiplied and added where the x86 AVX2 DCT fuses, and `mul_add_relaxed`
/// fused only where the hardware does. A few ULPs moved coefficients across
/// quantization and trellis decisions.
#[test]
fn encodes_are_identical_on_every_simd_tier() {
    let (full, fw, _) = load_frymire();
    let (cw, ch) = (517usize, 389usize);
    let crop: Vec<u8> = (0..ch)
        .flat_map(|y| full[y * fw as usize * 3..][..cw * 3].iter().copied())
        .collect();
    let images = [
        ("frymire 517x389", crop, cw as u32, ch as u32),
        ("patterned 256x160", patterned_rgb(256, 160), 256, 160),
    ];
    let max = OptimizationPreset::HybridMaxCompression;
    let configs = [
        (
            "ycbcr 4:2:0 hybrid max",
            EncoderConfig::ycbcr(75.0, ChromaSubsampling::Quarter).optimization(max),
        ),
        (
            "ycbcr 4:4:4 progressive q90",
            EncoderConfig::ycbcr(90.0, ChromaSubsampling::None).progressive(true),
        ),
        (
            "ycbcr 4:2:0 progressive q50",
            EncoderConfig::ycbcr(50.0, ChromaSubsampling::Quarter).progressive(true),
        ),
        (
            "xyb b-quarter",
            EncoderConfig::xyb(75.0, XybSubsampling::BQuarter),
        ),
        (
            "xyb full q90",
            EncoderConfig::xyb(90.0, XybSubsampling::Full),
        ),
        (
            "xyb b-quarter hybrid max",
            EncoderConfig::xyb(75.0, XybSubsampling::BQuarter).optimization(max),
        ),
        ("grayscale", EncoderConfig::grayscale(75.0)),
    ];
    let to_layout = |rgb: &[u8], layout: PixelLayout| -> Vec<u8> {
        match layout {
            PixelLayout::Rgb8Srgb => rgb.to_vec(),
            PixelLayout::Rgba8Srgb => rgb
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2], 255])
                .collect(),
            PixelLayout::Bgra8Srgb => rgb
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|p| [p[2], p[1], p[0], 255])
                .collect(),
            _ => unreachable!(),
        }
    };

    for (image, rgb, w, h) in &images {
        for (name, config) in &configs {
            // The XYB converter has separate RGB, RGBA and BGRA kernels.
            let layouts: &[PixelLayout] = if name.starts_with("xyb b-quarter") {
                &[
                    PixelLayout::Rgb8Srgb,
                    PixelLayout::Rgba8Srgb,
                    PixelLayout::Bgra8Srgb,
                ]
            } else {
                &[PixelLayout::Rgb8Srgb]
            };
            for &layout in layouts {
                let pixels = to_layout(rgb, layout);
                let mut reference: Option<Vec<u8>> = None;
                let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
                    let jpeg = config
                        .encode_bytes(&pixels, *w, *h, layout)
                        .unwrap_or_else(|e| panic!("{image}, {name}, {layout:?}: {e}"));
                    match &reference {
                        None => reference = Some(jpeg),
                        Some(first) => assert!(
                            jpeg == *first,
                            "{image}, {name}, {layout:?}: output at {perm} differs from the \
                             first permutation ({} vs {} bytes, first difference at byte {})",
                            jpeg.len(),
                            first.len(),
                            first_difference(&jpeg, first),
                        ),
                    }
                });
            }
        }
    }
}

/// Small images whose last block row or column is partial encode the same way
/// on every SIMD tier.
///
/// Adaptive quantization's x86 kernel reads the edge-replicated rows below the
/// image, as jpegli does; the generic kernel (scalar, NEON, WASM) once skipped
/// them and summed in a different order. Every row and column count from 1 to 16
/// is covered, with detail in the last row and column so the padding rows carry
/// horizontal differences.
#[test]
fn edge_blocks_encode_identically_on_every_simd_tier() {
    let geometries: Vec<(u32, u32)> = (1..=16u32)
        .map(|r| (r, (r * 7) % 16 + 1))
        .chain([(33, 1), (31, 33), (129, 50)])
        .collect();
    let configs = [
        (
            "ycbcr 4:2:0 q40",
            EncoderConfig::ycbcr(40.0, ChromaSubsampling::Quarter)
                .optimization(OptimizationPreset::JpegliProgressive)
                .progressive(false),
        ),
        (
            "ycbcr 4:4:4 q40 progressive",
            EncoderConfig::ycbcr(40.0, ChromaSubsampling::None)
                .optimization(OptimizationPreset::JpegliProgressive),
        ),
        ("grayscale q40", EncoderConfig::grayscale(40.0)),
    ];
    for &(w, h) in &geometries {
        let (wu, hu) = (w as usize, h as usize);
        let rgb: Vec<u8> = (0..hu)
            .flat_map(|y| {
                (0..wu).flat_map(move |x| {
                    let edge = x == wu - 1 || y == hu - 1;
                    [
                        (x * 43 + y * 71) as u8,
                        (x * 79 + y * 19 + 37) as u8,
                        if edge { 251 } else { 32 },
                    ]
                })
            })
            .collect();
        for (name, config) in &configs {
            let mut reference: Option<Vec<u8>> = None;
            let _ = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
                let jpeg = config
                    .encode_bytes(&rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap_or_else(|e| panic!("{w}x{h}, {name}: {e}"));
                match &reference {
                    None => reference = Some(jpeg),
                    Some(first) => assert!(
                        jpeg == *first,
                        "{w}x{h}, {name}: output at {perm} differs from the first permutation \
                         ({} vs {} bytes, first difference at byte {})",
                        jpeg.len(),
                        first.len(),
                        first_difference(&jpeg, first),
                    ),
                }
            });
        }
    }
}

// =============================================================================
// 2. Quality floor: zensim score vs source must exceed threshold
// =============================================================================

/// Per-(subsampling, quality) zensim floor against the frymire source.
///
/// **Recalibrated 2026-05-31 for the `ZensimProfile::codec_target()` (= `A`)
/// bake** — the canonical codec-target metric (zensim git rev 9d8f73a5).
/// The earlier single-floor-per-quality table was calibrated against the old
/// crates.io zensim 0.2.x default, whose score scale differs substantially
/// from `A`. The `A` bake deliberately remaps the low-quality region (its docs
/// note "scores below 55 are clamped flat" and that codec consumers operate in
/// the 60–90 band), so 4:2:0 and 4:4:4 now diverge far more than before and
/// need separate floors. Floors sit a few points under the measured `A` scores
/// (frymire, this encoder) to catch real regressions without flapping on
/// rounding. Measured `A` values are in the trailing comments.
fn min_zensim_score(config_name: &str, quality: u8) -> f64 {
    let is_420 = config_name.contains("420");
    match (is_420, quality) {
        (true, 50) => 30.0,  // measured A: 34.0
        (true, 75) => 41.0,  // measured A: 45.1
        (true, 90) => 48.0,  // measured A: 52.2
        (false, 50) => 47.0, // measured A: 50.9
        (false, 75) => 60.0, // measured A: 63.9
        (false, 90) => 72.0, // measured A: 76.2
        _ => 30.0,
    }
}

#[test]
fn test_quality_floor() {
    // Lock prevents test_dispatch_parity's token permutation from changing
    // SIMD dispatch tiers mid-encode on a concurrent thread.
    let _lock = archmage::testing::lock_token_testing();
    let (rgb, w, h) = load_frymire();

    // These stored floors were measured with Profile A, not the moving codec target.
    #[allow(deprecated)]
    let zensim = zensim::Zensim::new(zensim::ZensimProfile::A).with_parallel(false);
    let source_pixels: &[[u8; 3]] = bytemuck::cast_slice(&rgb);
    let source = zensim::RgbSlice::new(source_pixels, w as usize, h as usize);

    for config in CONFIGS {
        for &q in QUALITY_LEVELS {
            let jpeg = config.encode(&rgb, w, h, q as f32);
            let decoded = Decoder::new()
                .auto_orient(false)
                .decode(&jpeg, Unstoppable)
                .unwrap();
            let dec_pixels = decoded.pixels_u8().unwrap();
            let dec_w = decoded.width() as usize;
            let dec_h = decoded.height() as usize;

            let dist_pixels: &[[u8; 3]] = bytemuck::cast_slice(dec_pixels);
            let distorted = zensim::RgbSlice::new(dist_pixels, dec_w, dec_h);
            let result = zensim.compute(&source, &distorted).unwrap();
            let score = result.score();
            let threshold = min_zensim_score(config.name, q);

            assert!(
                score >= threshold,
                "{} Q{}: zensim {:.1} below floor {:.1}",
                config.name,
                q,
                score,
                threshold
            );
        }
    }
}

// =============================================================================
// 3. Size bounds: encoded size within +0.3% of baseline
// =============================================================================

// Expected sizes per (config, quality). Platform-independent — minor SIMD
// rounding differences are well within the 0.3% tolerance.
// Updated 2026-11-26: Re-locked for optimal Zen defaults (HybridProgressive +
// QuantTableConfig::Zen + AqMode::Zen).
// To regenerate: run with --nocapture, copy the "actual" values.
const EXPECTED_SIZES: &[(&str, u8, usize)] = &[
    ("baseline_444_opt", 50, 323694),
    ("baseline_444_opt", 75, 479647),
    ("baseline_444_opt", 90, 735673),
    ("baseline_420_opt", 50, 261132),
    ("baseline_420_opt", 75, 396794),
    ("baseline_420_opt", 90, 593720),
    ("progressive_444_opt", 50, 312214),
    ("progressive_444_opt", 75, 461755),
    ("progressive_444_opt", 90, 711784),
    ("progressive_420_opt", 50, 253041),
    ("progressive_420_opt", 75, 377870),
    ("progressive_420_opt", 90, 568028),
];

#[test]
fn test_size_regression() {
    let _lock = archmage::testing::lock_token_testing();
    let (rgb, w, h) = load_frymire();

    for &(config_name, quality, expected_size) in EXPECTED_SIZES {
        let config = CONFIGS
            .iter()
            .find(|c| c.name == config_name)
            .unwrap_or_else(|| panic!("unknown config: {config_name}"));

        let jpeg = config.encode(&rgb, w, h, quality as f32);
        let actual = jpeg.len();

        // Size increases above 0.3% are regressions. Decreases are always welcome.
        let max_allowed = expected_size + expected_size * 3 / 1000;

        let delta_pct = 100.0 * (actual as f64 - expected_size as f64) / expected_size as f64;
        eprintln!(
            "{} Q{}: {} bytes ({:+.2}% vs baseline {})",
            config_name, quality, actual, delta_pct, expected_size
        );

        if actual > max_allowed {
            panic!(
                "{} Q{}: size regression! {} bytes > {} (+0.3% of {})\n\
                 Update EXPECTED_SIZES: (\"{}\", {}, {}),",
                config_name,
                quality,
                actual,
                max_allowed,
                expected_size,
                config_name,
                quality,
                actual
            );
        }
    }
}

// =============================================================================
// 4. Content tracking: zensim-regress checksums on decoded output
// =============================================================================

#[test]
fn test_content_checksums() {
    let _lock = archmage::testing::lock_token_testing();
    let checksums_dir = std::path::Path::new("tests/checksums");
    std::fs::create_dir_all(checksums_dir).ok();

    let mgr = zensim_regress::checksums::ChecksumManager::new(checksums_dir);
    let (rgb, w, h) = load_frymire();

    for config in CONFIGS {
        for &q in QUALITY_LEVELS {
            let jpeg = config.encode(&rgb, w, h, q as f32);
            let decoded = Decoder::new()
                .auto_orient(false)
                .decode(&jpeg, Unstoppable)
                .unwrap();
            let dec_pixels = decoded.pixels_u8().unwrap();
            let dec_w = decoded.width();
            let dec_h = decoded.height();

            // Convert RGB to RGBA for zensim-regress
            let rgba: Vec<u8> = dec_pixels
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|px| [px[0], px[1], px[2], 255])
                .collect();

            let detail = format!("Q{q}");
            let result = mgr
                .check_pixels(
                    "encoder_regression",
                    config.name,
                    &detail,
                    &rgba,
                    dec_w,
                    dec_h,
                    None,
                )
                .unwrap();

            eprintln!(
                "{} Q{}: checksum {}",
                config.name,
                q,
                if result.passed() { "ok" } else { "CHANGED" }
            );
        }
    }
}
