//! XYB encoding of linear float input far above white.
//!
//! XYB keeps linear samples above 1.0, but a JPEG coefficient is bounded: the
//! encoder clamps finite linear samples to [0, 256], where XYB's scaled samples
//! still fit the 16383 DC limit of its SOF1 frames at every quantizer. Larger
//! finite values encode exactly like the cap, negative finite values like 0,
//! and non-finite values (`NaN`, `±infinity`) are rejected at the encode
//! boundary. Before the clamp, 1e30 and f32::MAX quantized to i16::MIN, a
//! category-16 coefficient no JPEG can hold, and so did (-531, 256, 0).

use enough::Unstoppable;
use zenjpeg::decoder::Decoder;
use zenjpeg::encoder::{EncoderConfig, PixelLayout, TrellisConfig, XybSubsampling};

const W: usize = 67;
const H: usize = 45;
const CAP: f32 = 256.0;

/// Linear noise in [0, 1], with 6x5 patches of `value` in one channel at a
/// time and in all channels together.
fn samples(channels: usize, value: f32) -> Vec<f32> {
    let mut state = 0x2545_f491_u32;
    let mut v: Vec<f32> = (0..W * H * channels)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 8) as f32 / (1u32 << 24) as f32
        })
        .collect();
    for (k, which) in [Some(0usize), Some(1), Some(2), None]
        .into_iter()
        .enumerate()
    {
        for y in k * 9..k * 9 + 5 {
            for x in 10..16 {
                let px = (y * W + x) * channels;
                match which {
                    Some(c) => v[px + c] = value,
                    None => v[px..px + 3].fill(value),
                }
            }
        }
    }
    v
}

fn encode(config: &EncoderConfig, v: &[f32], layout: PixelLayout, rows: Option<usize>) -> Vec<u8> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
    match rows {
        None => config
            .encode_bytes(&bytes, W as u32, H as u32, layout)
            .unwrap(),
        Some(n) => {
            let mut enc = config
                .encode_from_bytes(W as u32, H as u32, layout)
                .unwrap();
            for chunk in bytes.chunks(bytes.len() / H * n) {
                enc.push_packed(chunk, Unstoppable).unwrap();
            }
            enc.finish().unwrap()
        }
    }
}

fn cases() -> Vec<(String, EncoderConfig, PixelLayout, Option<usize>)> {
    let mut out = Vec::new();
    for quality in [100, 90] {
        for sub in [XybSubsampling::Full, XybSubsampling::BQuarter] {
            // Trellis requantizes retained DCT blocks whose i16 storage
            // saturates on its own; without it the quantizer's output is the
            // file's coefficients.
            for trellis in [true, false] {
                for layout in [PixelLayout::RgbF32Linear, PixelLayout::RgbaF32Linear] {
                    for rows in [None, Some(7)] {
                        let mut config = EncoderConfig::xyb(quality, sub);
                        if !trellis {
                            config = config.trellis(TrellisConfig::disabled());
                        }
                        let name = format!(
                            "q{quality} {sub:?} trellis {trellis} {layout:?} rows {rows:?}"
                        );
                        out.push((name, config, layout, rows));
                    }
                }
            }
        }
    }
    out
}

fn channels(layout: PixelLayout) -> usize {
    if layout == PixelLayout::RgbF32Linear {
        3
    } else {
        4
    }
}

#[test]
fn xyb_linear_input_above_the_cap_encodes_as_the_cap() {
    let mut bad = Vec::new();
    for (name, config, layout, rows) in cases() {
        let want = encode(&config, &samples(channels(layout), CAP), layout, rows);
        for value in [300.0, 1.0e3, 1.0e6, 1.0e30, f32::MAX] {
            let got = encode(&config, &samples(channels(layout), value), layout, rows);
            if got != want {
                bad.push(format!("{name}: {value:e}"));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} cases differ from the cap: {bad:#?}",
        bad.len()
    );
}

/// Negative linear samples encode as 0. Beside a large sample in another
/// channel they once overflowed: (-531, 256, 0) saturated X's DC to
/// i16::MIN (a debug panic in the entropy coder, an unreadable file in
/// release).
#[test]
fn xyb_negative_linear_input_encodes_as_zero() {
    let patches = |neg: f32, ch: usize| {
        let mut v = samples(ch, 0.5);
        for (k, px) in [
            [neg, CAP, 0.0],
            [CAP, neg, 0.0],
            [0.0, CAP, neg],
            [neg, neg, CAP],
        ]
        .into_iter()
        .enumerate()
        {
            for y in k * 9 + 2..k * 9 + 7 {
                for x in 30..38 {
                    v[(y * W + x) * ch..][..3].copy_from_slice(&px);
                }
            }
        }
        v
    };
    let mut bad = Vec::new();
    for (name, config, layout, rows) in cases() {
        let ch = channels(layout);
        let want = encode(&config, &patches(0.0, ch), layout, rows);
        for value in [-1.0e-3, -1.0, -531.0, -1.0e30, f32::MIN] {
            let got = encode(&config, &patches(value, ch), layout, rows);
            if got != want {
                bad.push(format!("{name}: {value:e}"));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} cases differ from 0: {bad:#?}",
        bad.len()
    );
}

/// At the cap, every DC coefficient stays within 16383 and no coefficient is
/// i16::MIN, so no DC difference needs a category above 15. Non-finite inputs
/// (`NaN`, `±infinity`) are rejected at the encode boundary.
#[test]
fn xyb_extreme_linear_input_stays_within_coefficient_limits() {
    for (name, config, layout, rows) in cases() {
        let jpeg = encode(&config, &samples(channels(layout), CAP), layout, rows);
        let coeffs = Decoder::new()
            .decode_coefficients(&jpeg, Unstoppable)
            .unwrap_or_else(|e| panic!("{name} {CAP:e}: zenjpeg: {e}"));
        for c in &coeffs.components {
            let dc = c.coeffs.iter().step_by(64).map(|v| v.unsigned_abs());
            let max_dc = dc.max().unwrap();
            assert!(max_dc <= 16383, "{name} {CAP:e}: DC {max_dc}");
            assert!(!c.coeffs.contains(&i16::MIN), "{name} {CAP:e}: i16::MIN");
        }
        Decoder::new()
            .decode(&jpeg, Unstoppable)
            .unwrap_or_else(|e| panic!("{name} {CAP:e}: zenjpeg: {e}"));
        zune_jpeg::JpegDecoder::new(zune_core::bytestream::ZCursor::new(&jpeg))
            .decode()
            .unwrap_or_else(|e| panic!("{name} {CAP:e}: zune-jpeg: {e:?}"));

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let v = samples(channels(layout), bad);
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_ne_bytes()).collect();
            assert!(
                config
                    .encode_bytes(&bytes, W as u32, H as u32, layout)
                    .is_err(),
                "{name}: expected error for {bad:?}"
            );
        }
    }
}
