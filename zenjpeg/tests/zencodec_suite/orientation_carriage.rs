//! A field-only orientation (`Metadata::orientation` with no EXIF blob, as
//! formats whose orientation is a container property and callers produce)
//! must survive JPEG encoding: JPEG carries orientation only in EXIF, so the
//! encoder writes a minimal EXIF holding the tag. A policy that forbids EXIF
//! refuses before any output instead of displaying the pixels re-oriented.
#![cfg(feature = "zencodec")]

use std::borrow::Cow;

use zencodec::decode::{Decode, DecodeJob, DecoderConfig};
use zencodec::encode::{EncodeJob, EncodePolicy, Encoder, EncoderConfig};
use zencodec::{At, CodecError, Metadata, MetadataPolicy, Orientation, OrientationHint};
use zenjpeg::{JpegDecoderConfig, JpegEncoderConfig};
use zenpixels::PixelView;

const W: u32 = 24;
const H: u32 = 16;

fn encode(meta: Metadata, policy: Option<EncodePolicy>) -> Result<Vec<u8>, At<CodecError>> {
    let data: Vec<u8> = (0..W * H * 3).map(|i| (i * 13 % 251) as u8).collect();
    let pixels =
        PixelView::new(&data, W, H, W as usize * 3, &zenpixels::formats::RGB8_SRGB).unwrap();
    let mut job =
        JpegEncoderConfig::new()
            .job()
            .with_unfiltered_metadata(zenmeta::metadata::filter(
                &meta,
                &MetadataPolicy::PreserveExact,
            ));
    if let Some(policy) = policy {
        job = job.try_with_policy(policy).unwrap();
    }
    Ok(job.encoder()?.encode(pixels)?.into_vec())
}

/// The EXIF Orientation tag as two independent readers see it: jpeg-decoder
/// extracts the APP1 TIFF payload and kamadak-exif parses it.
fn exif_orientation(jpeg: &[u8]) -> Option<u32> {
    let mut decoder = jpeg_decoder::Decoder::new(jpeg);
    decoder.decode().unwrap();
    let tiff = decoder.exif_data()?.to_vec();
    let exif = exif::Reader::new().read_raw(tiff).unwrap();
    exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY)?
        .value
        .get_uint(0)
}

fn stored_orientation(jpeg: &[u8]) -> Orientation {
    JpegDecoderConfig::new()
        .job()
        .with_orientation(OrientationHint::Preserve)
        .decoder(Cow::Borrowed(jpeg), &[])
        .unwrap()
        .decode()
        .unwrap()
        .info()
        .orientation
}

#[test]
fn a_field_only_orientation_is_written_as_exif() {
    for value in 2..=8u8 {
        let orientation = Orientation::from_exif(value).unwrap();
        let jpeg = encode(Metadata::none().with_orientation(orientation), None).unwrap();
        assert_eq!(
            exif_orientation(&jpeg),
            Some(u32::from(value)),
            "{orientation:?}"
        );
        assert_eq!(stored_orientation(&jpeg), orientation);
    }
}

#[test]
fn identity_without_exif_writes_no_exif() {
    let jpeg = encode(Metadata::none(), None).unwrap();
    assert_eq!(exif_orientation(&jpeg), None);
    assert_eq!(stored_orientation(&jpeg), Orientation::Identity);
}

#[test]
fn metadata_policy_controls_field_only_orientation_retention() {
    // Checked PreserveExact retains field-only orientation as minimal EXIF.
    let data: Vec<u8> = (0..W * H * 3).map(|i| (i * 13 % 251) as u8).collect();
    let pixels =
        PixelView::new(&data, W, H, W as usize * 3, &zenpixels::formats::RGB8_SRGB).unwrap();
    let kept = JpegEncoderConfig::new()
        .job()
        .try_with_metadata_policy(
            Metadata::none().with_orientation(Orientation::Rotate90),
            MetadataPolicy::PreserveExact,
        )
        .unwrap()
        .encoder()
        .unwrap()
        .encode(pixels.clone())
        .unwrap()
        .into_vec();
    assert_eq!(exif_orientation(&kept), Some(6));
    assert_eq!(stored_orientation(&kept), Orientation::Rotate90);

    // Stripping EXIF orientation via MetadataPolicy drops the tag cleanly.
    let mut fields = MetadataPolicy::ColorAndRotation.fields();
    fields.exif.orientation = zencodec::exif::Retention::Discard;
    let stripped = JpegEncoderConfig::new()
        .job()
        .try_with_metadata_policy(
            Metadata::none().with_orientation(Orientation::Rotate90),
            MetadataPolicy::Custom(fields),
        )
        .unwrap()
        .encoder()
        .unwrap()
        .encode(pixels.clone())
        .unwrap()
        .into_vec();
    assert_eq!(exif_orientation(&stripped), None);
    assert_eq!(stored_orientation(&stripped), Orientation::Identity);
}
