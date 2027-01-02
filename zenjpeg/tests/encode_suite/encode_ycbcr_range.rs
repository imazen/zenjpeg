//! Pre-converted YCbCr samples outside the 8-bit range.
//!
//! JPEG stores 8-bit samples. Full-range BT.601 conversion of 8-bit RGB gives
//! Y from 0 to 255 and Cb, Cr from 0.5 to 255.5, so the encoder clamps finite
//! pre-converted samples to [0, 255.5] and rejects non-finite samples (`NaN`,
//! `±infinity`). An out-of-range finite sample encodes exactly like its clamped
//! value and every file stays within baseline coefficient limits. Covers
//! interleaved `YCbCrF32` and the planar encoder (samples centred on 0) with
//! full-resolution and pre-downsampled chroma, in one push and in 7-row pushes,
//! with trellis on and off.

use enough::Unstoppable;
use zenjpeg::decoder::Decoder;
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout, TrellisConfig, YCbCrPlanes};

const W: usize = 67;
const H: usize = 45;

const OUTSIDE: [f32; 8] = [255.6, 300.0, 1.0e3, 1.0e5, 1.0e30, f32::MAX, -0.5, -1.0e5];

fn clamp_sample(v: f32) -> f32 {
    if v > 0.0 { v.min(255.5) } else { 0.0 }
}

/// Integer noise (exact after centring) in a `w` x `h` plane, with `value`
/// over each `[rows, cols]` region.
fn plane(w: usize, h: usize, seed: u32, value: f32, regions: &[[(usize, usize); 2]]) -> Vec<f32> {
    let mut state = seed;
    let mut v: Vec<f32> = (0..w * h)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state >> 24) as f32
        })
        .collect();
    for &[(y0, y1), (x0, x1)] in regions {
        for y in y0..y1.min(h) {
            v[y * w + x0..y * w + x1.min(w)].fill(value);
        }
    }
    v
}

/// Y, Cb and Cr with `value` over whole blocks of each plane alone and of all
/// three together. `hf`, `vf` are the pushed chroma planes' subsampling.
/// Chroma rows 0..8 hold `value`, so 7-row pushes of pre-downsampled 4:2:0
/// chroma re-supply a row containing it.
fn planes(value: f32, cw: usize, ch: usize, hf: usize, vf: usize) -> [Vec<f32>; 3] {
    let all = [(16 / vf, 32 / vf), (32 / hf, 48 / hf)];
    [
        plane(
            W,
            H,
            0x2545_f491,
            value,
            &[[(0, 16), (16, 32)], [(16, 32), (32, 48)]],
        ),
        plane(cw, ch, 0x9e37_79b9, value, &[[(0, 8), (0, 16)], all]),
        plane(cw, ch, 0x7f4a_7c15, value, &[[(8, 16), (0, 16)], all]),
    ]
}

#[derive(Clone, Copy, Debug)]
enum Route {
    Interleaved,
    Planar,
    PlanarSubsampled,
}

/// Chroma plane width, height and subsampling factors as pushed.
fn chroma_dims(sub: ChromaSubsampling, route: Route) -> (usize, usize, usize, usize) {
    match (route, sub) {
        (Route::PlanarSubsampled, ChromaSubsampling::Quarter) => {
            (W.div_ceil(2), H.div_ceil(2), 2, 2)
        }
        (Route::PlanarSubsampled, _) => (W.div_ceil(2), H, 2, 1),
        _ => (W, H, 1, 1),
    }
}

fn encode(
    config: &EncoderConfig,
    route: Route,
    sub: ChromaSubsampling,
    value: f32,
    rows: usize,
) -> Vec<u8> {
    let (cw, ch, hf, vf) = chroma_dims(sub, route);
    let p = planes(value, cw, ch, hf, vf);
    match route {
        Route::Interleaved => {
            let bytes: Vec<u8> = (0..W * H)
                .flat_map(|i| [p[0][i], p[1][i], p[2][i]])
                .flat_map(f32::to_ne_bytes)
                .collect();
            let mut enc = config
                .encode_from_bytes(W as u32, H as u32, PixelLayout::YCbCrF32)
                .unwrap();
            for chunk in bytes.chunks(W * 12 * rows) {
                enc.push_packed(chunk, Unstoppable).unwrap();
            }
            enc.finish().unwrap()
        }
        Route::Planar | Route::PlanarSubsampled => {
            let c: Vec<Vec<f32>> = p
                .iter()
                .map(|v| v.iter().map(|s| s - 128.0).collect())
                .collect();
            let mut enc = config.encode_from_ycbcr_planar(W as u32, H as u32).unwrap();
            let mut y0 = 0;
            while y0 < H {
                let n = rows.min(H - y0);
                let c0 = y0 / vf * cw;
                let planes = YCbCrPlanes {
                    y: &c[0][y0 * W..],
                    y_stride: W,
                    cb: &c[1][c0..],
                    cb_stride: cw,
                    cr: &c[2][c0..],
                    cr_stride: cw,
                };
                match route {
                    Route::Planar => enc.push(&planes, n, Unstoppable).unwrap(),
                    _ => enc.push_subsampled(&planes, n, Unstoppable).unwrap(),
                }
                y0 += n;
            }
            enc.finish().unwrap()
        }
    }
}

fn cases() -> Vec<(String, EncoderConfig, Route, ChromaSubsampling, usize)> {
    use ChromaSubsampling::{HalfHorizontal, None as Full, Quarter};
    let mut out = Vec::new();
    for quality in [100, 90] {
        for (route, subs) in [
            (Route::Interleaved, &[Full, Quarter, HalfHorizontal][..]),
            (Route::Planar, &[Full, Quarter][..]),
            (Route::PlanarSubsampled, &[Quarter, HalfHorizontal][..]),
        ] {
            for &sub in subs {
                // Trellis caps the coefficients it writes; without it the
                // quantizer's own output reaches the file.
                for trellis in [true, false] {
                    for rows in [H, 7] {
                        let mut config = EncoderConfig::ycbcr(quality, sub);
                        if !trellis {
                            config = config.trellis(TrellisConfig::disabled());
                        }
                        let name =
                            format!("q{quality} {route:?} {sub:?} trellis {trellis} rows {rows}");
                        out.push((name, config, route, sub, rows));
                    }
                }
            }
        }
    }
    out
}

#[test]
fn out_of_range_ycbcr_samples_encode_as_clamped() {
    let mut bad = Vec::new();
    for (name, config, route, sub, rows) in cases() {
        for value in OUTSIDE {
            let want = encode(&config, route, sub, clamp_sample(value), rows);
            if encode(&config, route, sub, value, rows) != want {
                bad.push(format!("{name}: {value:e}"));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} cases differ from clamped input: {bad:#?}",
        bad.len()
    );
}

/// Every coefficient fits 8-bit JPEG: DC from -1024 to 1023, so no DC
/// difference needs a category above 11, and AC within 1023 (category 10).
/// jpeg-decoder reads every file too.
#[test]
fn out_of_range_ycbcr_samples_stay_within_baseline_limits() {
    for (name, config, route, sub, rows) in cases() {
        for value in OUTSIDE {
            let jpeg = encode(&config, route, sub, value, rows);
            let coeffs = Decoder::new()
                .decode_coefficients(&jpeg, Unstoppable)
                .unwrap_or_else(|e| panic!("{name} {value:e}: zenjpeg: {e}"));
            for c in &coeffs.components {
                for block in c.coeffs.chunks(64) {
                    let dc = block[0];
                    assert!((-1024..=1023).contains(&dc), "{name} {value:e}: DC {dc}");
                    let ac = block[1..].iter().map(|v| v.unsigned_abs()).max().unwrap();
                    assert!(ac <= 1023, "{name} {value:e}: AC {ac}");
                }
            }
            jpeg_decoder::Decoder::new(std::io::Cursor::new(&jpeg))
                .decode()
                .unwrap_or_else(|e| panic!("{name} {value:e}: jpeg-decoder: {e}"));
        }
    }
}

#[test]
fn non_finite_ycbcr_samples_are_rejected() {
    let config = EncoderConfig::ycbcr(90, ChromaSubsampling::Quarter);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        // Interleaved YCbCrF32
        let mut inter = vec![128.0f32; 8 * 8 * 3];
        inter[7] = bad;
        assert!(
            config
                .encode_bytes(bytemuck::cast_slice(&inter), 8, 8, PixelLayout::YCbCrF32)
                .is_err(),
            "YCbCrF32 must reject {bad:?}"
        );

        // Planar full-res and subsampled
        for subsampled in [false, true] {
            let mut enc = config.encode_from_ycbcr_planar(8, 8).unwrap();
            let (cw, ch) = if subsampled { (4, 4) } else { (8, 8) };
            let y = vec![0.0f32; 8 * 8];
            let mut cb = vec![0.0f32; cw * ch];
            let cr = vec![0.0f32; cw * ch];
            cb[3] = bad;
            let p = YCbCrPlanes {
                y: &y,
                y_stride: 8,
                cb: &cb,
                cb_stride: cw,
                cr: &cr,
                cr_stride: cw,
            };
            let res = if subsampled {
                enc.push_subsampled(&p, 8, Unstoppable)
            } else {
                enc.push(&p, 8, Unstoppable)
            };
            assert!(
                res.is_err(),
                "planar (sub={subsampled}) must reject {bad:?}"
            );
        }
    }
}
