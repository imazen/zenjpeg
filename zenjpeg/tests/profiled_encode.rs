//! Profile-tagged bytes keep their original interpretation through the adapter.
#![cfg(feature = "zencodec")]
use std::{io::Cursor, sync::Arc};
use zencodec::color::{CicpEmission, ColorEmitFields};
use zencodec::decode::{DecodeJob, DecoderConfig};
use zencodec::encode::{
    EncodeDeclaration, EncodeJob, EncodePolicy, Encoder, EncoderConfig, RowEncoder,
};
use zencodec::{ColorEmitPolicy, IccRetention, Metadata, MetadataPolicy};
use zenjpeg::{JpegDecoderConfig, JpegEncoderConfig};
use zenpixels::{ColorSpace, PixelFormat, PixelView, Primaries, Transfer};
use zenpixels_convert::icc_profiles::{ADOBE_RGB, DISPLAY_P3_V4};

fn descriptor(base: PixelFormat, profile: &[u8]) -> PixelFormat {
    let (p, t) = zenpixels::icc::IccIdentification::from_icc(profile)
        .map_or((Primaries::Unknown, Transfer::Unknown), |id| {
            (id.primaries(), id.transfer())
        });
    base.with_primaries(p).unwrap().with_transfer(t).unwrap()
}
fn active_icc(spec: PixelFormat, profile: impl Into<Arc<[u8]>>) -> PixelFormat {
    let alpha = spec.color().alpha();
    PixelFormat::new(
        spec.layout(),
        ColorSpace::Icc {
            profile: profile.into(),
            color_channels: 3,
            alpha,
            intent: zenpixels::RenderingIntent::RelativeColorimetric,
        },
    )
    .unwrap()
}

#[test]
fn profile_tagged_bytes_match_legacy_packing_and_strided_rows_exactly() {
    for base in [
        PixelFormat::RGB8_SRGB,
        PixelFormat::RGBA8_SRGB,
        PixelFormat::BGRA8_SRGB,
        PixelFormat::RGBX8_SRGB,
        PixelFormat::BGRX8_SRGB,
    ] {
        let width = 97;
        let height = 65;
        let bpp = base.layout().bytes_per_pixel();
        let stride = width as usize * bpp + 7 * bpp;
        let mut raw = vec![0xa5; stride * height as usize];
        for y in 0..height as usize {
            for x in 0..width as usize {
                let pixel = &mut raw[y * stride + x * bpp..][..bpp];
                pixel[..3].copy_from_slice(&[(x * 7) as u8, (y * 11) as u8, ((x + y) * 3) as u8]);
                if bpp == 4 {
                    pixel[3] = 255;
                }
            }
        }
        let profile: Arc<[u8]> = Arc::from(ADOBE_RGB);
        let desc = active_icc(base.clone(), profile.clone());
        let pixels = || PixelView::new(&raw, width, height, stride, &desc).unwrap();
        for progressive in [false, true] {
            for huffman in [false, true] {
                let config = JpegEncoderConfig::new()
                    .with_calibrated_quality(87.0)
                    .with_progressive(progressive)
                    .with_huffman(huffman);
                let job = || {
                    config
                        .clone()
                        .job()
                        .with_unfiltered_metadata(zenmeta::metadata::filter(
                            &Metadata::none().with_icc(profile.clone()),
                            &MetadataPolicy::PreserveExact,
                        ))
                };
                let legacy = job()
                    .encoder()
                    .unwrap()
                    .encode(PixelView::new(&raw, width, height, stride, &base).unwrap())
                    .unwrap();
                let direct = job().encoder().unwrap().encode(pixels()).unwrap();
                assert_eq!(direct.data(), legacy.data());
                for strip in [1, 7, 16, 31, 65] {
                    let decl = EncodeDeclaration::new(width, height, desc.clone());
                    let mut encoder = job().row_encoder(&decl).unwrap();
                    for y in (0..height).step_by(strip as usize) {
                        encoder
                            .push_rows(pixels().sub_rows(y, strip.min(height - y)).unwrap())
                            .unwrap();
                    }
                    let output = encoder.finish().unwrap();
                    assert_eq!(
                        output.data(),
                        direct.data(),
                        "{base:?} progressive={progressive} huffman={huffman} strip={strip}"
                    );
                }
                let mut oracle = jpeg_decoder::Decoder::new(Cursor::new(direct.data()));
                let decoded = oracle
                    .decode()
                    .expect("independent JPEG entropy/geometry decode");
                assert_eq!(decoded.len(), width as usize * height as usize * 3);
                assert_eq!(
                    JpegDecoderConfig::new()
                        .job()
                        .probe_full(direct.data())
                        .unwrap()
                        .source_color
                        .icc_profile
                        .as_deref(),
                    Some(profile.as_ref())
                );
            }
        }
    }
}

#[test]
fn profile_tagged_bytes_refuse_missing_discarded_and_conflicting_interpretation() {
    let desc = descriptor(PixelFormat::RGB8_SRGB, ADOBE_RGB);
    let raw = [17, 31, 61].repeat(16);
    let pixels = |d| {
        PixelView::new_with_format_cow(&raw, 4, 4, 12, zenpixels::FormatCow::from_owned(d)).unwrap()
    };
    let job = || {
        JpegEncoderConfig::new()
            .job()
            .with_unfiltered_metadata(zenmeta::metadata::filter(
                &Metadata::none().with_icc(ADOBE_RGB),
                &MetadataPolicy::PreserveExact,
            ))
    };
    assert!(
        JpegEncoderConfig::new()
            .encode(pixels(desc.clone()))
            .is_err()
    );
    let drop_icc = EncodePolicy::none().with_color(ColorEmitPolicy::Custom(ColorEmitFields::new(
        IccRetention::Drop,
        CicpEmission::WhereValidCarrier,
    )));
    assert!(
        job()
            .try_with_policy(drop_icc)
            .unwrap()
            .encoder()
            .unwrap()
            .encode(pixels(desc.clone()))
            .is_err()
    );
    let conflicting = pixels(active_icc(desc.clone(), DISPLAY_P3_V4));
    assert!(job().encoder().unwrap().encode(conflicting).is_err());
    assert!(
        job()
            .encoder()
            .unwrap()
            .encode(pixels(desc.clone().with_transfer(Transfer::Pq).unwrap()))
            .is_err()
    );
    assert!(
        job()
            .encoder()
            .unwrap()
            .encode(pixels(
                desc.clone().with_transfer(Transfer::Linear).unwrap()
            ))
            .is_err()
    );
    assert!(
        job()
            .encoder()
            .unwrap()
            .encode(pixels(
                desc.clone()
                    .with_range(zenpixels::SignalRange::Narrow)
                    .unwrap()
            ))
            .is_err()
    );
    let mut xyb = JpegEncoderConfig::new();
    *xyb.inner_mut() =
        zenjpeg::encode::EncoderConfig::xyb(87.0, zenjpeg::encode::XybSubsampling::Full);
    assert!(
        xyb.job()
            .with_unfiltered_metadata(zenmeta::metadata::filter(
                &Metadata::none().with_icc(ADOBE_RGB),
                &MetadataPolicy::PreserveExact,
            ))
            .encoder()
            .unwrap()
            .encode(pixels(desc.clone()))
            .is_err()
    );
    let mut wrong_channels = ADOBE_RGB.to_vec();
    wrong_channels[16..20].copy_from_slice(b"GRAY");
    assert!(
        JpegEncoderConfig::new()
            .job()
            .with_unfiltered_metadata(zenmeta::metadata::filter(
                &Metadata::none().with_icc(wrong_channels),
                &MetadataPolicy::PreserveExact,
            ))
            .encoder()
            .unwrap()
            .encode(pixels(desc.clone()))
            .is_err()
    );
    // A failed row_encoder on a cloned job does not poison a subsequent valid row_encoder.
    let bad_decl = EncodeDeclaration::new(4, 4, desc.clone().with_transfer(Transfer::Pq).unwrap());
    assert!(job().row_encoder(&bad_decl).is_err());
    let good_decl = EncodeDeclaration::new(4, 4, desc.clone());
    let mut encoder = job().row_encoder(&good_decl).unwrap();
    encoder.push_rows(pixels(desc.clone())).unwrap();
    assert!(!encoder.finish().unwrap().data().is_empty());
}

#[test]
fn checked_verbatim_color_keeps_profile_across_erasure_and_rows() {
    use zencodec::{CodecSet, ColorEmitPolicy, ImageFormat, UnsupportedOperation};
    let policy = EncodePolicy::none().with_color(ColorEmitPolicy::Verbatim);
    for icc in [ADOBE_RGB, DISPLAY_P3_V4] {
        let raw = [17, 31, 61, 7, 11, 13, 0xee, 0xee, 0xee].repeat(9);
        let desc = active_icc(PixelFormat::RGB8_SRGB, icc);
        let pixels = || PixelView::new(&raw, 2, 9, 9, &desc).unwrap();
        for progressive in [false, true] {
            let config = JpegEncoderConfig::new().with_progressive(progressive);
            let metadata = Metadata::none().with_icc(icc);
            let mut job = config
                .clone()
                .job()
                .with_unfiltered_metadata(zenmeta::metadata::filter(
                    &metadata,
                    &MetadataPolicy::PreserveExact,
                ))
                .try_with_policy(policy)
                .unwrap();
            for refused in [
                policy.with_strict(true),
                policy.with_strict(false),
                EncodePolicy::none().with_strict(true),
            ] {
                assert_eq!(
                    job.try_set_policy(refused),
                    Err(UnsupportedOperation::EncodePolicy)
                );
            }
            job.try_set_policy(EncodePolicy::none()).unwrap();
            let direct = job.encoder().unwrap().encode(pixels()).unwrap();
            let registry = CodecSet::new().with_send_encoder(config);
            let mut job = registry.encode_job(ImageFormat::Jpeg).unwrap();
            job.try_set_policy(policy).unwrap();
            job.set_unfiltered_metadata(zenmeta::metadata::filter(
                &metadata,
                &MetadataPolicy::PreserveExact,
            ));
            let decl = EncodeDeclaration::new(2, 9, desc.clone());
            let mut rows = job.into_row_encoder(&decl).unwrap();
            for y in 0..9 {
                rows.push_rows(pixels().sub_rows(y, 1).unwrap()).unwrap();
            }
            let output = rows.finish().unwrap();
            assert_eq!(output.data(), direct.data());
            let info = JpegDecoderConfig::new()
                .job()
                .probe_full(output.data())
                .unwrap();
            assert_eq!(info.source_color.icc_profile.as_deref(), Some(icc));
            assert_eq!(
                info.source_color.color_origin().icc().map(AsRef::as_ref),
                Some(icc)
            );
            let mut oracle = jpeg_decoder::Decoder::new(Cursor::new(output.data()));
            assert_eq!(oracle.decode().unwrap().len(), 2 * 9 * 3);
        }
    }
}

#[test]
fn profile_descriptor_admission_checks_each_interpretation_guard() {
    let known = descriptor(PixelFormat::RGB8_SRGB, ADOBE_RGB);
    let unknown = known
        .clone()
        .with_primaries(Primaries::Unknown)
        .unwrap()
        .with_transfer(Transfer::Unknown)
        .unwrap();
    let mut opaque = vec![0u8; 132];
    opaque[..4].copy_from_slice(&132u32.to_be_bytes());
    opaque[12..16].copy_from_slice(b"mntr");
    opaque[16..20].copy_from_slice(b"RGB ");
    opaque[20..24].copy_from_slice(b"XYZ ");
    opaque[36..40].copy_from_slice(b"acsp");
    assert!(zenpixels::icc::IccIdentification::from_icc(&opaque).is_none());
    for (profile, desc, accepted) in [
        (ADOBE_RGB, unknown.clone(), true),
        (
            ADOBE_RGB,
            known.clone().with_transfer(Transfer::Unknown).unwrap(),
            true,
        ),
        (
            ADOBE_RGB,
            known.clone().with_primaries(Primaries::Bt709).unwrap(),
            false,
        ),
        (opaque.as_slice(), unknown.clone(), true),
        (
            opaque.as_slice(),
            known.clone().with_transfer(Transfer::Unknown).unwrap(),
            false,
        ),
        (
            opaque.as_slice(),
            unknown.clone().with_transfer(Transfer::AdobeRgb).unwrap(),
            false,
        ),
        (
            ADOBE_RGB,
            descriptor(PixelFormat::RGBA8_SRGB, ADOBE_RGB)
                .with_alpha(zenpixels::AlphaMode::Premultiplied)
                .unwrap(),
            false,
        ),
        (
            ADOBE_RGB,
            descriptor(PixelFormat::RGBF32_LINEAR, ADOBE_RGB),
            false,
        ),
        (
            ADOBE_RGB,
            descriptor(PixelFormat::GRAY8_SRGB, ADOBE_RGB),
            false,
        ),
    ] {
        let job =
            JpegEncoderConfig::new()
                .job()
                .with_unfiltered_metadata(zenmeta::metadata::filter(
                    &Metadata::none().with_icc(profile),
                    &MetadataPolicy::PreserveExact,
                ));
        let decl = EncodeDeclaration::new(4, 4, desc.clone());
        assert_eq!(job.row_encoder(&decl).is_ok(), accepted, "{desc:?}");
    }
    let job = JpegEncoderConfig::new()
        .job()
        .with_unfiltered_metadata(zenmeta::metadata::filter(
            &Metadata::none(),
            &MetadataPolicy::PreserveExact,
        ));
    assert!(
        job.row_encoder(&EncodeDeclaration::new(4, 4, known))
            .is_err()
    );
}

#[test]
fn profile_bytes_refuse_color_carrier_removal_and_cicp_override() {
    let desc = descriptor(PixelFormat::RGB8_SRGB, ADOBE_RGB);
    let job = || {
        JpegEncoderConfig::new()
            .job()
            .with_unfiltered_metadata(zenmeta::metadata::filter(
                &Metadata::none().with_icc(ADOBE_RGB),
                &MetadataPolicy::PreserveExact,
            ))
    };
    let decl = EncodeDeclaration::new(4, 4, desc.clone());
    assert!(
        job()
            .try_with_policy(EncodePolicy::none().with_color(ColorEmitPolicy::Custom(
                ColorEmitFields::new(IccRetention::Drop, CicpEmission::Never,)
            )),)
            .unwrap()
            .row_encoder(&decl)
            .is_err()
    );
    let raw = [17, 31, 61].repeat(16);
    let spec = active_icc(desc, DISPLAY_P3_V4);
    let pixels = PixelView::new(&raw, 4, 4, 12, &spec).unwrap();
    assert!(job().encoder().unwrap().encode(pixels).is_err());
}

/// Regression test for issue #241: `ChannelOrder::Rgbx` and `ChannelOrder::Bgrx`
/// with unknown primaries/transfer + retained metadata ICC must be admitted and
/// preserve the ICC profile (previously matched `Rgba`/`Bgra` with padding check,
/// which became dead code when `zenpixels 0.5` split `Rgbx`/`Bgrx` variants).
#[test]
fn profile_tagged_unknown_rgbx_and_bgrx_encode_with_retained_icc() {
    let color = ColorSpace::Rgb {
        primaries: Primaries::Unknown,
        transfer: Transfer::Unknown,
        range: zenpixels::SignalRange::Full,
        alpha: zenpixels::AlphaMode::Undefined,
        diffuse_white: None,
    };
    let meta = zenmeta::metadata::filter(
        &Metadata::none().with_icc(ADOBE_RGB),
        &MetadataPolicy::PreserveExact,
    );
    let raw = [17u8, 31, 61, 0xA5].repeat(64);
    for (label, layout) in [
        ("RGBX8", zenpixels::SampleLayout::RGBX8),
        ("BGRX8", zenpixels::SampleLayout::BGRX8),
    ] {
        let format = PixelFormat::new(layout, color.clone()).unwrap();
        let view = PixelView::new(&raw, 8, 8, 8 * 4, &format).unwrap();
        let encoded = JpegEncoderConfig::new()
            .with_calibrated_quality(85.0)
            .job()
            .with_unfiltered_metadata(meta.clone())
            .encoder()
            .unwrap()
            .encode(view)
            .unwrap_or_else(|e| panic!("profile-tagged {label} must encode: {e}"));
        let info = JpegDecoderConfig::new()
            .job()
            .probe_full(encoded.data())
            .unwrap();
        assert_eq!(
            info.source_color.icc_profile.as_deref(),
            Some(ADOBE_RGB),
            "{label} must retain Adobe RGB ICC profile"
        );
    }
}
