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
