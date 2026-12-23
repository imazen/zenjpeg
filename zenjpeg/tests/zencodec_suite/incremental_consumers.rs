#![cfg(feature = "zencodec")]

use zencodec::{
    decode::{Decode, DecodeJob, DecoderConfig},
    encode::EncoderConfig,
};
use zenjpeg::{JpegDecoderConfig, JpegEncoderConfig};

fn generate_test_jpeg(width: u32, height: u32) -> Vec<u8> {
    let pixels: Vec<u8> = (0..width * height * 3).map(|i| (i % 256) as u8).collect();
    let fmt = zenpixels::PixelFormat::RGB8_SRGB;
    let slice =
        zenpixels::PixelView::new(&pixels, width, height, width as usize * 3, &fmt).unwrap();
    JpegEncoderConfig::new().encode(slice).unwrap().into_vec()
}

fn expected(bytes: &[u8]) -> Vec<u8> {
    let output = JpegDecoderConfig::new()
        .job()
        .decoder(std::borrow::Cow::Borrowed(bytes), &[])
        .unwrap()
        .decode()
        .unwrap();
    let pixels = output.pixels();
    (0..pixels.height())
        .flat_map(|y| pixels.row(y).to_vec())
        .collect()
}

#[test]
fn test_zenjpeg_stdio_consumer_pixel_parity() {
    let bytes = generate_test_jpeg(64, 64);
    let mut decoder = JpegDecoderConfig::new()
        .job()
        .into_incremental_decoder(&[])
        .unwrap();
    let mut sink = zencodec_io::CollectSink::new();
    let info = zencodec_io::pump_read_to_sink(
        std::io::Cursor::new(&bytes),
        &mut decoder,
        &mut sink,
        None,
        256,
        bytes.len().max(4096),
    )
    .unwrap();
    assert_eq!((info.width, info.height), (64, 64));
    assert!(sink.finished());
    let reference = expected(&bytes);
    assert_eq!(sink.bytes().len(), reference.len());
    assert_eq!(sink.bytes(), reference);
}

#[test]
fn ordinary_multiscan_incremental_decode_remains_supported() {
    let bytes = include_bytes!("../testdata/non_interleaved/ni420_88x54.jpg");
    let reference = expected(bytes);
    let mut independent = jpeg_decoder::Decoder::new(std::io::Cursor::new(bytes));
    assert_eq!(independent.decode().unwrap().len(), 88 * 54 * 3);
    let oracle_info = independent.info().unwrap();
    assert_eq!((oracle_info.width, oracle_info.height), (88, 54));
    for chunk in [1, 97, bytes.len()] {
        let mut decoder = JpegDecoderConfig::new()
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[])
            .unwrap();
        let mut sink = zencodec_io::CollectSink::new();
        let info = zencodec_io::pump_read_to_sink(
            std::io::Cursor::new(bytes),
            &mut decoder,
            &mut sink,
            None,
            chunk,
            bytes.len().max(4096),
        )
        .unwrap();
        assert_eq!((info.width, info.height), (88, 54));
        assert!(sink.finished());
        assert_eq!(sink.bytes(), reference, "chunk={chunk}");
    }
}

#[test]
fn native_crop_buffers_and_matches_the_one_shot_crop() {
    let bytes = generate_test_jpeg(96, 80);
    let config = || {
        let mut config = JpegDecoderConfig::new();
        *config.inner_mut() = config
            .inner()
            .clone()
            .crop(zenjpeg::decoder::CropRegion::pixels(8, 16, 40, 24));
        config
    };
    let output = config()
        .job()
        .decoder(std::borrow::Cow::Borrowed(&bytes[..]), &[])
        .unwrap()
        .decode()
        .unwrap();
    let pixels = output.pixels();
    assert_eq!((pixels.width(), pixels.height()), (40, 24));
    let reference: Vec<u8> = (0..pixels.height())
        .flat_map(|y| pixels.row(y).to_vec())
        .collect();
    for chunk in [1, 97, bytes.len()] {
        let mut decoder = config()
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[])
            .unwrap();
        let mut sink = zencodec_io::CollectSink::new();
        let info = zencodec_io::pump_read_to_sink(
            std::io::Cursor::new(&bytes),
            &mut decoder,
            &mut sink,
            None,
            chunk,
            bytes.len().max(4096),
        )
        .unwrap();
        assert_eq!((info.width, info.height), (40, 24), "chunk={chunk}");
        assert!(sink.finished());
        assert_eq!(sink.bytes(), reference, "chunk={chunk}");
    }
}

// Ported from the public sansio branch ed93870e. Both collector modes
// exercise the same current Tokio driver and exact one-shot pixel oracle.
#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn tokio_async_read_source_preserves_decoder_pixels() {
    use zencodec_io::tokio_io::{AsyncReadSource, Inline, decode_async};

    let bytes = generate_test_jpeg(64, 64);
    let reference = expected(&bytes);
    for opt_in in [false, true] {
        let decoder = JpegDecoderConfig::new()
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[])
            .unwrap();
        let mut source = AsyncReadSource::new(bytes.as_slice());
        let mut sink = zencodec_io::CollectSink::new();
        if opt_in {
            sink = sink.with_deferred_color().unwrap();
        }
        let (info, sink) = decode_async(
            decoder,
            sink,
            &mut source,
            Inline,
            zencodec_io::DriveOptions::new(0, 512),
            None,
        )
        .await
        .unwrap();
        assert_eq!((info.width, info.height), (64, 64));
        assert!(sink.finished());
        assert_eq!(sink.pixel_format().as_ref(), Some(&info.native_format));
        assert_eq!(sink.bytes(), reference);
    }
}
