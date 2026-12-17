//! Regression for #299. A restart can still be in the input when the
//! arithmetic decoder finishes the last decision in the interval.
#![cfg(feature = "extended-jpeg")]

use enough::Unstoppable;
use zenjpeg::decoder::{Decoder, PixelFormat};

// Two gray 8x8 blocks at 96 and 192, one MCU per interval. The entropy
// bytes come from libjpeg-turbo 3.2.1 cjpeg -arithmetic -quality 88
// -restart 1B. Only the DC quantizer (4) matters. djpeg gives exactly
// the same raster with and without the two zero termination bytes.
fn frame(sof: u8, channels: u8) -> Vec<u8> {
    let mut data = vec![0xff, 0xd8, 0xff, 0xdb, 0, 67, 0];
    data.extend([4; 64]);
    data.extend([0xff, sof, 0, 8 + channels * 3, 8, 0, 8, 0, 16, channels]);
    for id in 1..=channels {
        data.extend([id, 0x11, 0]);
    }
    data.extend([
        0xff, 0xcc, 0, 6, 0, 0x10, 0x10, 5, // DAC
        0xff, 0xdd, 0, 4, 0, 1, // DRI
    ]);
    data
}

fn gray_pair(boundary: &[u8]) -> Vec<u8> {
    let mut data = frame(0xc9, 1);
    data.extend([
        0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0, // SOS
        0xff, 0, 0x80, // DC -64
    ]);
    data.extend_from_slice(boundary);
    data.extend([0xd2, 0xb0, 0xff, 0xd9]); // DC +128 and EOI
    data
}

#[test]
fn arithmetic_restart_consumes_exactly_one_marker() {
    let decoder = Decoder::new().output_format(PixelFormat::Gray);
    for tail in [&[][..], &[0], &[0, 0], &[0, 0, 0, 0xff, 0, 0xff]] {
        let data = gray_pair(&[tail, &[0xff, 0xd0]].concat());
        let coeffs = decoder.decode_coefficients(&data, Unstoppable).unwrap();
        for (i, dc) in [-64, 128].into_iter().enumerate() {
            let mut block = [0; 64];
            block[0] = dc;
            assert_eq!(coeffs.components[0].block(i), block, "tail {tail:?}");
        }
        let decoded = decoder.decode(&data, Unstoppable).unwrap();
        let row = [[96; 8], [192; 8]].concat();
        assert_eq!(decoded.pixels_u8().unwrap(), row.repeat(8));
    }
}

#[test]
fn arithmetic_restart_requires_a_restart_marker() {
    let decoder = Decoder::new().strict();
    for boundary in [&[0xff, 0xd9][..], &[0, 0, 0xff, 0xd9], &[0, 0, 0xff, 0xda]] {
        assert!(decoder.decode(&gray_pair(boundary), Unstoppable).is_err());
    }
    let mut truncated = gray_pair(&[0, 0]);
    truncated.truncate(truncated.len() - 4);
    assert!(decoder.decode(&truncated, Unstoppable).is_err());
}

// Same two patches, with neutral chroma for the interleaved scans. Each
// progressive scan transmits one bit of refinement. The gray DC refinement
// even has empty intervals, so consuming a second marker would lose the scan.
#[test]
fn arithmetic_restart_across_scan_types() {
    let mut color = frame(0xc9, 3);
    color.extend([
        0xff, 0xda, 0, 12, 3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0, 0xff, 0, 0x82, 0, 0, 0xff, 0xd0,
        0xd2, 0xb1, 0xff, 0xd9,
    ]);
    let progressive = |n| {
        let mut data = frame(0xca, n);
        for refine in [false, true] {
            let bits = if refine { 0x10 } else { 1 };
            data.extend([0xff, 0xda, 0, 6 + 2 * n, n]);
            for id in 1..=n {
                data.extend([id, if id == 1 || refine { 0 } else { 0x10 }]);
            }
            data.extend([0, 0, bits]);
            if !refine {
                data.extend([
                    0xff,
                    0,
                    0,
                    0,
                    0xff,
                    0xd0,
                    0xd2,
                    if n == 1 { 0x80 } else { 0x78 },
                ]);
            } else if n == 1 {
                data.extend([0xff, 0xd0]);
            } else {
                data.extend([0x60, 0xff, 0xd0, 0x60]);
            }
            for id in 1..=n {
                data.extend([
                    0xff,
                    0xda,
                    0,
                    8,
                    1,
                    id,
                    u8::from(id != 1),
                    1,
                    63,
                    bits,
                    0xc0,
                    0,
                    0,
                    0xff,
                    0xd0,
                    0xc0,
                ]);
            }
        }
        data.extend([0xff, 0xd9]);
        data
    };
    let expected = [[96; 24], [192; 24]].concat().repeat(8);
    for data in [color, progressive(1), progressive(3)] {
        let pixels = Decoder::new()
            .output_format(PixelFormat::Rgb)
            .decode(&data, Unstoppable)
            .unwrap();
        assert_eq!(pixels.pixels_u8().unwrap(), expected);
    }
}

// Real encoder output: libjpeg-turbo 3.2.1 arithmetic files with restart
// intervals, each paired with its lossless jpegtran Huffman transcode (an
// independent reading of the same coefficients). See
// tests/testdata/arithmetic_restart/generate.sh.
//
// libjpeg-turbo's encoder never leaves termination bytes before RSTn, so the
// files alone cannot reach #299. Zero bytes before a marker equal the zeros a
// decoder supplies after it, and FF fill bytes may precede any marker
// (T.81 B.1.1.2), so padding every RSTn must not change one coefficient.
// libjpeg-turbo 3.2.1 decodes 960 such padded variants to identical pixels.
const ORACLE_FIXTURES: [&str; 8] = [
    "16x16_2x2_r1B_seq_q95",
    "37x29_2x2_r1B_seq_q95",
    "37x29_2x2_r3B_prog_q95",
    "37x29_4x1_r1_seq_q95",
    "37x29_gray_r7B_prog_q50",
    "64x48_1x1_r2B_prog_q95",
    "64x48_1x2_r3B_seq_q50",
    "200x9_2x2_r1_prog_q95",
];

fn oracle_fixture(name: &str) -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/testdata/arithmetic_restart")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Copies a JPEG, inserting `pad` before every RSTn in entropy-coded data.
/// Returns the copy and the number of markers padded.
fn pad_restart_markers(data: &[u8], pad: &[u8]) -> (Vec<u8>, usize) {
    let mut out = data[..2].to_vec();
    let (mut i, mut padded) = (2, 0);
    while data[i + 1] != 0xd9 {
        let len = usize::from(u16::from_be_bytes([data[i + 2], data[i + 3]]));
        out.extend_from_slice(&data[i..i + 2 + len]);
        let is_sos = data[i + 1] == 0xda;
        i += 2 + len;
        if !is_sos {
            continue;
        }
        loop {
            match (data[i], data[i + 1]) {
                (0xff, 0xd0..=0xd7) => {
                    out.extend_from_slice(pad);
                    out.extend_from_slice(&data[i..i + 2]);
                    padded += 1;
                    i += 2;
                }
                (0xff, 0x00) => {
                    out.extend_from_slice(&data[i..i + 2]);
                    i += 2;
                }
                (0xff, 0xff) | (0..=0xfe, _) => {
                    out.push(data[i]);
                    i += 1;
                }
                (0xff, _) => break,
            }
        }
    }
    out.extend_from_slice(&data[i..]);
    (out, padded)
}

#[test]
fn arithmetic_restart_matches_libjpeg_turbo_with_padded_markers() {
    let decoders = [
        Decoder::new().strict(),
        Decoder::new(),
        Decoder::new().permissive(),
    ];
    for name in ORACLE_FIXTURES {
        let arith = oracle_fixture(&format!("{name}.arith.jpg"));
        let huff = oracle_fixture(&format!("{name}.huff.jpg"));
        let oracle = Decoder::new()
            .strict()
            .decode_coefficients(&huff, Unstoppable)
            .unwrap();
        let h_max = oracle.components.iter().map(|c| c.h_samp).max().unwrap();
        let v_max = oracle.components.iter().map(|c| c.v_samp).max().unwrap();
        let format = if oracle.components.len() == 1 {
            PixelFormat::Gray
        } else {
            PixelFormat::Rgb
        };
        let oracle_pixels = Decoder::new()
            .output_format(format)
            .decode(&huff, Unstoppable)
            .unwrap();
        for pad in [&[][..], &[0], &[0, 0, 0], &[0xff, 0xff], &[0, 0, 0xff]] {
            let (data, padded) = pad_restart_markers(&arith, pad);
            assert!(padded > 0 || name.starts_with("16x16"), "{name}: no RSTn");
            for decoder in &decoders {
                let what = format!("{name} pad {pad:02x?} {:?}", decoder.get_strictness());
                let coeffs = decoder
                    .decode_coefficients(&data, Unstoppable)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                for (ci, (got, want)) in
                    coeffs.components.iter().zip(&oracle.components).enumerate()
                {
                    // Compare the visible grid, ceil(ceil(X * H / Hmax) / 8)
                    // blocks wide; padding blocks of non-interleaved scans
                    // are not coded and jpegtran may rewrite them.
                    let bw = (oracle.width as usize * usize::from(want.h_samp))
                        .div_ceil(usize::from(h_max))
                        .div_ceil(8);
                    let bh = (oracle.height as usize * usize::from(want.v_samp))
                        .div_ceil(usize::from(v_max))
                        .div_ceil(8);
                    for by in 0..bh {
                        for bx in 0..bw {
                            assert_eq!(
                                got.block_at(bx, by),
                                want.block_at(bx, by),
                                "{what}: component {ci} block ({bx}, {by})"
                            );
                        }
                    }
                }
                let pixels = decoder
                    .clone()
                    .output_format(format)
                    .decode(&data, Unstoppable)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    pixels.pixels_u8() == oracle_pixels.pixels_u8(),
                    "{what}: pixels"
                );
            }
        }
    }
}
