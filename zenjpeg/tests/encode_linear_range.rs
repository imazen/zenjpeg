//! Linear float input outside [0, 1].
//!
//! `PixelLayout::*F32Linear` describes SDR linear light in [0, 1]. Finite
//! samples outside `[0, 1]` saturate to white/black on every route: one-shot
//! and row pushes, every subsampling, box and gamma-aware chroma downsampling,
//! and every SIMD tier. Non-finite samples (`NaN`, `±infinity`) in active
//! channels are rejected at the encode boundary (undefined padding in
//! `RgbxF32Linear` lane 3 and row stride padding are ignored).

use std::sync::{Mutex, PoisonError};

use enough::Unstoppable;
use zenjpeg::decoder::Decoder;
use zenjpeg::encoder::{ChromaSubsampling, DownsamplingMethod, EncoderConfig, PixelLayout};

/// Token permutations change process-wide dispatch; every test here takes this
/// lock so no encode runs while another test has tiers disabled.
static DISPATCH: Mutex<()> = Mutex::new(());

const W: usize = 67;
const H: usize = 45;

/// Finite values outside the layout's range, placed in patches over noise.
const OUTSIDE: [f32; 7] = [1.000_000_1, 1.5, 3.0, 1.0e30, f32::MAX, -0.5, -0.0];

fn clamp_sample(x: f32) -> f32 {
    // NaN fails the comparison and becomes black.
    if x > 0.0 { x.min(1.0) } else { 0.0 }
}

/// Noise in [0, 1] with 6x5 patches of each out-of-range value, one channel
/// at a time and all channels together, so both luma and chroma see them.
fn samples(channels: usize) -> Vec<f32> {
    let mut state = 0x2545_f491_u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut v: Vec<f32> = (0..W * H * channels).map(|_| next()).collect();
    for (i, &value) in OUTSIDE.iter().enumerate() {
        for (k, which) in [Some(0usize), Some(channels - 1), None]
            .into_iter()
            .enumerate()
        {
            let x0 = (i * 6) % (W - 6);
            let y0 = k * 14 + (i * 6) / (W - 6) * 5;
            for y in y0..(y0 + 5).min(H) {
                for x in x0..x0 + 6 {
                    let px = (y * W + x) * channels;
                    match which {
                        Some(c) => v[px + c] = value,
                        None => v[px..px + channels].fill(value),
                    }
                }
            }
        }
    }
    v
}

fn channels(layout: PixelLayout) -> usize {
    match layout {
        PixelLayout::RgbF32Linear => 3,
        PixelLayout::RgbxF32Linear | PixelLayout::RgbaF32Linear => 4,
        PixelLayout::GrayF32Linear => 1,
        other => unreachable!("{other:?}"),
    }
}

fn encode(config: &EncoderConfig, v: &[f32], layout: PixelLayout, rows: Option<usize>) -> Vec<u8> {
    let bytes: &[u8] = bytemuck::cast_slice(v);
    match rows {
        None => config
            .encode_bytes(bytes, W as u32, H as u32, layout)
            .unwrap(),
        Some(n) => {
            let row = W * channels(layout) * 4;
            let mut enc = config
                .encode_from_bytes(W as u32, H as u32, layout)
                .unwrap();
            for chunk in bytes.chunks(row * n) {
                enc.push_packed(chunk, Unstoppable).unwrap();
            }
            enc.finish().unwrap()
        }
    }
}

fn configs() -> Vec<(String, EncoderConfig, PixelLayout)> {
    let mut out = Vec::new();
    for layout in [
        PixelLayout::RgbF32Linear,
        PixelLayout::RgbxF32Linear,
        PixelLayout::RgbaF32Linear,
    ] {
        for sub in [
            ChromaSubsampling::None,
            ChromaSubsampling::Quarter,
            ChromaSubsampling::HalfHorizontal,
        ] {
            for method in [
                DownsamplingMethod::Box,
                DownsamplingMethod::GammaAware,
                DownsamplingMethod::GammaAwareIterative,
            ] {
                let config = EncoderConfig::ycbcr(90, sub).downsampling_method(method);
                out.push((format!("{layout:?} {sub:?} {method:?}"), config, layout));
            }
        }
    }
    out.push((
        "GrayF32Linear grayscale".into(),
        EncoderConfig::grayscale(90),
        PixelLayout::GrayF32Linear,
    ));
    out
}

fn check_all(context: &str) -> Vec<String> {
    let mut failures = Vec::new();
    for (name, config, layout) in configs() {
        let raw = samples(channels(layout));
        let clamped: Vec<f32> = raw.iter().map(|&x| clamp_sample(x)).collect();
        for rows in [None, Some(7)] {
            let got = encode(&config, &raw, layout, rows);
            let want = encode(&config, &clamped, layout, rows);
            if got != want {
                let at = got.iter().zip(&want).position(|(a, b)| a != b);
                failures.push(format!(
                    "{context}: {name} rows={rows:?}: first byte diff {at:?}"
                ));
            }
        }
    }
    failures
}

#[test]
fn linear_float_outside_unit_range_encodes_as_clamped() {
    let _guard = DISPATCH.lock().unwrap_or_else(PoisonError::into_inner);
    let failures = check_all("native");
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn linear_float_clamp_holds_on_every_simd_tier() {
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
    let _guard = DISPATCH.lock().unwrap_or_else(PoisonError::into_inner);
    let mut failures = Vec::new();
    let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
        failures.extend(check_all(&format!("{perm}")));
    });
    assert!(report.permutations_run >= 2, "{report}");
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// White is continuous: the smallest float above 1.0 decodes like 1.0.
#[test]
fn just_above_white_decodes_as_white() {
    let _guard = DISPATCH.lock().unwrap_or_else(PoisonError::into_inner);
    for value in [1.0f32, 1.000_000_1, 2.5] {
        let v = vec![value; W * H * 3];
        let jpeg = encode(
            &EncoderConfig::ycbcr(90, ChromaSubsampling::None),
            &v,
            PixelLayout::RgbF32Linear,
            None,
        );
        let img = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
        let px = img.pixels_u8().unwrap();
        let min = px.iter().copied().min().unwrap();
        assert!(min >= 254, "linear {value} decoded to {min}");
    }
}

/// Non-finite float inputs (`NaN`, `±infinity`) in active channels are rejected
/// at the encode boundary, while undefined padding (`RgbxF32Linear` lane 3) and
/// row stride padding are ignored.
#[test]
fn non_finite_linear_float_is_rejected_and_padding_is_ignored() {
    let _guard = DISPATCH.lock().unwrap_or_else(PoisonError::into_inner);
    let config = EncoderConfig::ycbcr(90, ChromaSubsampling::Quarter);
    let gray_cfg = EncoderConfig::grayscale(90);

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for (layout, cfg) in [
            (PixelLayout::RgbF32Linear, &config),
            (PixelLayout::RgbaF32Linear, &config),
            (PixelLayout::RgbxF32Linear, &config),
            (PixelLayout::GrayF32Linear, &gray_cfg),
        ] {
            let ch = channels(layout);
            let mut buf = vec![0.5f32; 8 * 8 * ch];
            buf[ch * 5] = bad; // channel 0 active
            assert!(
                cfg.encode_bytes(bytemuck::cast_slice(&buf), 8, 8, layout)
                    .is_err(),
                "{layout:?} must reject active {bad:?}"
            );
        }

        // RgbaF32Linear checks alpha channel too
        let mut rgba = vec![0.5f32; 8 * 8 * 4];
        rgba[3] = bad;
        assert!(
            config
                .encode_bytes(
                    bytemuck::cast_slice(&rgba),
                    8,
                    8,
                    PixelLayout::RgbaF32Linear
                )
                .is_err(),
            "RgbaF32Linear must reject alpha {bad:?}"
        );

        // RgbxF32Linear ignores undefined lane 3 and row stride padding
        let stride_floats = 8 * 4 + 3;
        let mut rgbx_strided = vec![bad; stride_floats * 8];
        for row in 0..8 {
            for x in 0..8 {
                let px = row * stride_floats + x * 4;
                rgbx_strided[px] = 0.5;
                rgbx_strided[px + 1] = 0.5;
                rgbx_strided[px + 2] = 0.5;
                // px + 3 stays `bad` (undefined padding)
            }
        }
        let mut enc = config
            .encode_from_bytes(8, 8, PixelLayout::RgbxF32Linear)
            .unwrap();
        enc.push(
            bytemuck::cast_slice(&rgbx_strided),
            8,
            stride_floats * 4,
            Unstoppable,
        )
        .unwrap();
        enc.finish().unwrap();
    }
}
