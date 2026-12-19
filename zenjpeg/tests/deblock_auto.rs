//! Auto uses the same filter as Boundary4Tap on every decoder entry point.
use enough::Unstoppable;
use imgref::ImgRefMut;
use zenjpeg::decoder::DeblockMode::{Auto, Boundary4Tap};
use zenjpeg::decoder::{DeblockMode, Decoder, OutputTarget};
use zenjpeg::encoder::{ChromaSubsampling as Sub, EncoderConfig, PixelLayout};

const W: usize = 97;
const H: usize = 65;

fn fixture(quality: u8, sub: Sub) -> Vec<u8> {
    let mut seed = 17u32;
    let pixels: Vec<u8> = (0..W * H * 3)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect();
    EncoderConfig::ycbcr(quality, sub)
        .progressive(false)
        .encode_bytes(&pixels, W as u32, H as u32, PixelLayout::Rgb8Srgb)
        .unwrap()
}

fn rows(jpeg: &[u8], mode: DeblockMode) -> Vec<u8> {
    let mut reader = Decoder::new().deblock(mode).scanline_reader(jpeg).unwrap();
    let mut pixels = vec![0; W * H * 3];
    for batch in pixels.chunks_mut(W * 3 * 7) {
        let height = batch.len() / (W * 3);
        let view = ImgRefMut::new(batch, W * 3, height);
        assert_eq!(reader.read_rows_rgb8(view).unwrap(), height);
    }
    pixels
}

#[test]
fn auto_matches_boundary_on_pixels_and_rows() {
    let mut differences = Vec::new();
    for sub in [Sub::Quarter, Sub::None] {
        for quality in [15, 85] {
            let jpeg = fixture(quality, sub);
            let decode = |mode, target| {
                Decoder::new()
                    .deblock(mode)
                    .output_target(target)
                    .decode(&jpeg, Unstoppable)
                    .unwrap()
            };
            let expected = decode(Boundary4Tap, OutputTarget::Srgb8)
                .into_pixels_u8()
                .unwrap();
            assert!(decode(Auto, OutputTarget::Srgb8).pixels_u8().unwrap() == expected);
            for mode in [Auto, Boundary4Tap] {
                assert!(rows(&jpeg, mode) == expected, "{sub:?} Q{quality} {mode:?}");
            }
            for target in [OutputTarget::SrgbF32, OutputTarget::LinearF32] {
                let bits = |mode| {
                    decode(mode, target)
                        .into_pixels_f32()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                };
                if !bits(Auto).eq(bits(Boundary4Tap)) {
                    differences.push((sub, quality, target));
                }
            }
        }
    }
    assert!(differences.is_empty(), "float mismatches: {differences:?}");
}

#[cfg(feature = "zencodec")]
#[test]
fn auto_matches_boundary_in_zencodec() {
    use std::borrow::Cow;
    use zencodec::decode::*;
    use zenjpeg::JpegDecoderConfig;
    use zenpixels::PixelFormat;

    let mut differences = Vec::new();
    for sub in [Sub::Quarter, Sub::None] {
        for quality in [15, 85] {
            let jpeg = fixture(quality, sub);
            let expected = rows(&jpeg, Boundary4Tap);
            for mode in [Auto, Boundary4Tap] {
                let config = JpegDecoderConfig::new().with_deblock(mode);
                let formats = [PixelFormat::RGB8_SRGB];
                let data = Cow::Borrowed(jpeg.as_slice());
                let full = config
                    .clone()
                    .job()
                    .decoder(data.clone(), &formats)
                    .unwrap()
                    .decode()
                    .unwrap();
                let mut sink = zencodec_io::CollectSink::new();
                config
                    .job()
                    .push_decoder(data, &mut sink, &formats)
                    .unwrap();
                for (path, view) in [
                    ("decode", full.pixels()),
                    ("push", sink.as_pixel_view().unwrap()),
                ] {
                    assert_eq!((view.width(), view.height()), (W as u32, H as u32));
                    assert_eq!(view.format(), &formats[0]);
                    if let Some(y) = (0..H)
                        .find(|&y| view.row(y as u32) != &expected[y * W * 3..(y + 1) * W * 3])
                    {
                        differences.push((sub, quality, mode, path, y));
                    }
                }
            }
        }
    }
    assert!(
        differences.is_empty(),
        "zencodec mismatches: {differences:?}"
    );
}
