//! Exercises the zencodec `resolve_color_emit` color/metadata path wired into
//! the `JpegEncoder` trait chain (`with_metadata_policy` →
//! `build_request_from` → `resolve_color_emit`). The existing `encode_api` /
//! `encode_request_guide` tests drive the low-level `config.request()` builder
//! directly and so bypass the color-emit resolver; these tests go through the
//! full `EncoderConfig::job().with_metadata_policy().encoder().encode()` chain
//! so the [`zencodec::ColorEmitPlan`] actually drives ICC / EXIF emission.

#![cfg(feature = "zencodec")]

use zencodec::encode::{EncodeJob as _, Encoder as _, EncoderConfig as _};
use zencodec::{Metadata, MetadataPolicy};
use zenjpeg::JpegEncoderConfig;
use zenpixels::{Orientation as ZpOrientation, PixelView};

/// 4×4 RGB8 checkerboard, tightly packed.
fn rgb_4x4() -> Vec<u8> {
    let mut v = Vec::with_capacity(4 * 4 * 3);
    for y in 0..4 {
        for x in 0..4 {
            let on = (x + y) % 2 == 0;
            let (r, g, b) = if on { (200, 40, 40) } else { (40, 40, 200) };
            v.extend_from_slice(&[r, g, b]);
        }
    }
    v
}

fn encode_with_meta(meta: Metadata) -> Vec<u8> {
    let pixels = rgb_4x4();
    let slice =
        PixelView::new(&pixels, 4, 4, 4 * 3, &zenpixels::formats::RGB8_SRGB).expect("pixel slice");
    let enc = JpegEncoderConfig::new()
        .job()
        .with_unfiltered_metadata(zenmeta::metadata::filter(
            &meta,
            &MetadataPolicy::PreserveExact,
        ))
        .encoder()
        .expect("encoder build");
    enc.encode(slice).expect("encode").into_vec()
}

fn has_marker(jpeg: &[u8], needle: &[u8]) -> bool {
    jpeg.windows(needle.len()).any(|w| w == needle)
}

/// A non-sRGB ICC profile present in the metadata must be embedded
/// (`IccDisposition::KeepSource`) via the color-emit plan.
#[test]
fn emit_embeds_source_icc() {
    let icc = zenpixels_convert::icc_profiles::DISPLAY_P3_V4;
    let meta = Metadata::none().with_icc(icc);
    let jpeg = encode_with_meta(meta);
    assert!(
        has_marker(&jpeg, b"ICC_PROFILE\0"),
        "color-emit plan should have embedded the source ICC via APP2"
    );
}

/// An sRGB-tagged CICP with no ICC: JPEG has no CICP carrier and sRGB is the
/// assumed default, so the plan synthesizes nothing — no ICC marker, encode
/// still valid.
#[test]
fn emit_srgb_cicp_no_icc_marker() {
    let meta = Metadata::none().with_cicp(zencodec::Cicp::SRGB);
    let jpeg = encode_with_meta(meta);
    assert!(jpeg.starts_with(&[0xFF, 0xD8]), "valid JPEG SOI");
    assert!(
        !has_marker(&jpeg, b"ICC_PROFILE\0"),
        "sRGB default must not synthesize a redundant ICC"
    );
}

/// A CICP-only Display-P3 source must synthesize an embedded ICC
/// (`IccDisposition::SynthesizeFrom` lowered via zenpixels-convert's
/// `SynthesizedIcc::for_cicp`): JPEG has no CICP carrier, so an embedded ICC is
/// the only way the wide-gamut description survives — otherwise the file is
/// silently relabeled sRGB. The oracle is what the embedded profile says: its
/// `cicp` tag names Display P3 with the sRGB transfer. (It was the curated
/// `DISPLAY_P3_V4`, which carries no `cicp` tag and which libultrahdr does not
/// recognise as Display P3; zenpixels#87.)
#[test]
fn emit_cicp_only_display_p3_synthesizes_icc() {
    let meta = Metadata::none().with_cicp(zencodec::Cicp::DISPLAY_P3);
    let jpeg = encode_with_meta(meta);
    assert!(
        has_marker(&jpeg, b"ICC_PROFILE\0"),
        "CICP-only Display-P3 source must synthesize an embedded ICC"
    );
    let icc = zenjpeg::decoder::Decoder::new()
        .decode(&jpeg, enough::Unstoppable)
        .unwrap()
        .extras()
        .and_then(|e| e.icc_profile().map(<[u8]>::to_vec))
        .expect("embedded ICC");
    assert_eq!(
        zenpixels::Cicp::from_icc(&icc),
        Some(zenpixels::Cicp::new(12, 13, 0, true)),
        "embedded ICC should name Display P3 with the sRGB transfer"
    );
}

#[test]
fn emit_rgb_cicp_preserves_the_exact_transfer_code() {
    let cicp = zencodec::Cicp::new(12, 6, 0, true);
    let jpeg = encode_with_meta(Metadata::none().with_cicp(cicp));
    let mut oracle = jpeg_decoder::Decoder::new(jpeg.as_slice());
    oracle.decode().unwrap();
    let icc = oracle.icc_profile().expect("ICC-only JPEG color carrier");
    assert_eq!(zenpixels::Cicp::from_icc(&icc), Some(cicp));
}

/// A CICP-only source on a grayscale encode must NOT synthesize an RGB ICC —
/// an RGB profile over gray pixels would recolor them (the resolver's
/// grayscale terminal state).
#[test]
fn emit_gray_cicp_only_synthesizes_nothing() {
    let pixels: Vec<u8> = (0..16u8).map(|i| i * 16).collect();
    let slice =
        PixelView::new(&pixels, 4, 4, 4, &zenpixels::formats::GRAY8_SRGB).expect("pixel slice");
    let meta = Metadata::none().with_cicp(zencodec::Cicp::DISPLAY_P3);
    let enc = JpegEncoderConfig::new()
        .job()
        .with_unfiltered_metadata(zenmeta::metadata::filter(
            &meta,
            &MetadataPolicy::PreserveExact,
        ))
        .encoder()
        .expect("encoder build");
    let jpeg = enc.encode(slice).expect("encode").into_vec();
    assert!(jpeg.starts_with(&[0xFF, 0xD8]), "valid JPEG SOI");
    assert!(
        !has_marker(&jpeg, b"ICC_PROFILE\0"),
        "grayscale encode must not synthesize an RGB ICC from CICP"
    );
}

/// A PQ (BT.2100) CICP-only source synthesizes a real ICC from the icc-db
/// blob (always carried by the `zencodec` feature) and the encode succeeds
/// with an APP2 marker. JPEG has no CICP carrier, so the embedded ICC is the
/// only way this color survives — emitting without it would misrepresent the
/// image as sRGB.
#[test]
fn emit_cicp_pq_synthesizes_icc() {
    let meta = Metadata::none().with_cicp(zencodec::Cicp::BT2100_PQ_RGB);
    let jpeg = encode_with_meta(meta);
    let mut oracle = jpeg_decoder::Decoder::new(jpeg.as_slice());
    oracle
        .decode()
        .expect("independent decode of PQ-tagged JPEG");
    let icc = oracle.icc_profile().expect("embedded PQ profile");
    assert_eq!(&icc[12..16], b"mntr", "ICC display-device class");
    assert_eq!(&icc[16..20], b"RGB ", "ICC data colour space");
    assert_eq!(
        zenpixels::Cicp::from_icc(&icc),
        Some(zenpixels::Cicp::BT2100_PQ_RGB)
    );
    let id = zenpixels::icc::IccIdentification::from_icc(&icc).expect("identify PQ ICC");
    assert_eq!(
        (id.primaries(), id.transfer()),
        (zenpixels::Primaries::Bt2020, zenpixels::Transfer::Pq)
    );

    // Confirm the actual r/g/b tone curves against ST 2084, using the code
    // coordinate in each sampled ICC curve rather than relying on its label.
    let be_u32 = |bytes: &[u8]| u32::from_be_bytes(bytes.try_into().unwrap()) as usize;
    let count = be_u32(&icc[128..132]);
    for signature in [b"rTRC", b"gTRC", b"bTRC"] {
        let entry = icc[132..132 + count * 12]
            .as_chunks::<12>()
            .0
            .iter()
            .find(|entry| &entry[..4] == signature)
            .expect("RGB transfer curve");
        let offset = be_u32(&entry[4..8]);
        let size = be_u32(&entry[8..12]);
        let curve = &icc[offset..offset + size];
        assert_eq!(&curve[..4], b"curv");
        let samples = be_u32(&curve[8..12]);
        assert!(samples >= 256);
        for i in [samples / 4, samples / 2, 3 * samples / 4] {
            let encoded = i as f64 / (samples - 1) as f64;
            let p = encoded.powf(32.0 / 2523.0);
            let expected = ((p - 3424.0 / 4096.0).max(0.0) / (2413.0 / 128.0 - 2392.0 / 128.0 * p))
                .powf(16384.0 / 2610.0);
            let actual = u16::from_be_bytes(curve[12 + i * 2..14 + i * 2].try_into().unwrap());
            assert!((f64::from(actual) - expected * 65535.0).abs() <= 1.0);
        }
    }
}

/// A CICP outside the assigned H.273 grid (reserved code points) cannot be
/// expressed as an ICC at all. That is an encode ERROR, not a silent skip —
/// refusing beats shipping an untagged file that decoders assume is sRGB.
#[test]
fn emit_cicp_offgrid_unsynthesizable_is_an_encode_error() {
    let pixels = rgb_4x4();
    let slice =
        PixelView::new(&pixels, 4, 4, 4 * 3, &zenpixels::formats::RGB8_SRGB).expect("pixel slice");
    // Primaries 3 / transfer 3 are "reserved" in H.273 — never assigned, so
    // no profile exists in the bundled consts or the icc-db blob.
    let meta = Metadata::none().with_cicp(zencodec::Cicp::new(3, 3, 0, true));
    let enc = JpegEncoderConfig::new()
        .job()
        .with_unfiltered_metadata(zenmeta::metadata::filter(
            &meta,
            &MetadataPolicy::PreserveExact,
        ))
        .encoder()
        .expect("encoder build");
    let err = enc
        .encode(slice)
        .expect_err("off-grid CICP must refuse, not mislabel");
    let msg = format!("{err}");
    assert!(
        msg.contains("H.273"),
        "error must explain the CICP is outside the assigned grid: {msg}"
    );
}

/// EXIF (including an orientation tag) provided via metadata must be carried
/// through to an APP1 Exif segment.
#[test]
fn emit_carries_exif_with_orientation() {
    // Build a metadata with an EXIF blob whose orientation tag is Rotate90 (6).
    let exif = exif_orientation_blob(6);
    let meta = Metadata::none().with_exif(exif);
    assert_eq!(meta.orientation, ZpOrientation::Rotate90);
    let jpeg = encode_with_meta(meta);
    assert!(
        has_marker(&jpeg, b"Exif\0\0"),
        "EXIF blob should be carried via APP1"
    );
}

/// ICC + EXIF together both survive the color-emit-driven encode.
#[test]
fn emit_icc_and_exif_together() {
    let icc = zenpixels_convert::icc_profiles::DISPLAY_P3_V4;
    let exif = exif_orientation_blob(1);
    let meta = Metadata::none().with_icc(icc).with_exif(exif);
    let jpeg = encode_with_meta(meta);
    assert!(has_marker(&jpeg, b"ICC_PROFILE\0"), "ICC embedded");
    assert!(has_marker(&jpeg, b"Exif\0\0"), "EXIF carried");
}

/// Minimal little-endian TIFF with a single Orientation (0x0112) SHORT entry.
fn exif_orientation_blob(value: u16) -> Vec<u8> {
    let mut v = b"II".to_vec();
    v.extend_from_slice(&42u16.to_le_bytes()); // magic
    v.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
    v.extend_from_slice(&1u16.to_le_bytes()); // entry count
    v.extend_from_slice(&0x0112u16.to_le_bytes()); // tag = Orientation
    v.extend_from_slice(&3u16.to_le_bytes()); // type = SHORT
    v.extend_from_slice(&1u32.to_le_bytes()); // count
    v.extend_from_slice(&value.to_le_bytes()); // value
    v.extend_from_slice(&0u16.to_le_bytes()); // value padding
    v.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    v
}
