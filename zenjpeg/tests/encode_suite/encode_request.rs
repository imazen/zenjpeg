use enough::Unstoppable;
use zencodec::errors::LimitKind;
use zenjpeg::encoder::{
    ChromaSubsampling, EncoderConfig, EncoderSegments, ErrorKind, Exif, Limits, PixelLayout,
    XybSubsampling, YCbCrPlanes,
};

const RGB: [u8; 16 * 16 * 3] = [74; 16 * 16 * 3];
const LAYOUT: PixelLayout = PixelLayout::Rgb8Srgb;

fn config() -> EncoderConfig {
    EncoderConfig::ycbcr(90, ChromaSubsampling::Quarter)
}

#[test]
fn admission_checks_before_allocating() {
    let cfg = config();
    let err = cfg
        .request()
        .limits(Limits::default().max_pixels(255))
        .encode_from_bytes(16, 16, LAYOUT)
        .err()
        .unwrap();
    assert!(matches!(
        err.kind(),
        ErrorKind::ImageTooLarge {
            pixels: 256,
            limit: 255
        }
    ));
    let bytes = cfg.estimate_memory_ceiling(16, 16) as u64;
    for (planar, peak) in [(false, bytes), (true, bytes + 16 * 16 * 12)] {
        let admit = |memory| {
            let req = cfg
                .request()
                .limits(Limits::default().max_pixels(256).max_memory(memory));
            if planar {
                req.encode_from_ycbcr_planar(16, 16).map(drop)
            } else {
                req.encode_from_bytes(16, 16, LAYOUT).map(drop)
            }
        };
        assert!(
            matches!(admit(peak-1).unwrap_err().kind(), ErrorKind::ResourceLimitExceeded {kind: LimitKind::Memory, actual, limit} if *actual==peak && *limit==peak-1)
        );
        admit(peak).unwrap();
    }
    let reject = |w, h| {
        cfg.request()
            .limits(Limits::default().max_memory(bytes))
            .icc_profile(&[1; 128])
            .encode_from_rgb::<rgb::RGB8>(w, h)
    };
    assert!(reject(16, 16).is_err());
    assert!(
        cfg.request()
            .limits(Limits::default().max_memory(bytes))
            .exif(Exif::build().orientation(zenjpeg::encoder::Orientation::Rotate90))
            .encode_from_bytes(16, 16, LAYOUT)
            .is_err()
    );
    assert!(reject(u32::MAX, u32::MAX).is_err());
}

#[test]
fn final_size_includes_metadata_and_never_leaks_partial_output() {
    let cfg = config();
    let req = |max| {
        cfg.request()
            .xmp(b"extra")
            .limits(Limits::default().max_output(max))
    };
    let full = req(u64::MAX).encode_bytes(&RGB, 16, 16, LAYOUT).unwrap();
    let size = full.len() as u64;
    let mut out = vec![0x55];
    let err = req(size - 1)
        .encode_bytes_into(&RGB, 16, 16, LAYOUT, &mut out)
        .unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::ResourceLimitExceeded { kind: LimitKind::OutputSize, actual, limit } if *actual==size && *limit==size-1)
    );
    assert_eq!(out, [0x55]);
    for max in [size - 1, size] {
        let mut enc = req(max).encode_from_rgb::<rgb::RGB8>(16, 16).unwrap();
        enc.push_packed(&[rgb::RGB8::new(74, 74, 74); 256], Unstoppable)
            .unwrap();
        let result = enc.finish_to(&mut out);
        if max == size {
            result.unwrap();
            assert_eq!(out[1..], full);
        } else {
            assert!(result.is_err());
            assert_eq!(out, [0x55]);
        }
        let mut enc = req(max).encode_from_bytes(16, 16, LAYOUT).unwrap();
        enc.push_packed(&RGB, Unstoppable).unwrap();
        let result = enc.finish_with_huffman_frequencies();
        if max == size {
            assert_eq!(result.unwrap().0, full);
        } else {
            assert!(result.is_err());
        }
    }
}

#[test]
fn packed_and_planar_metadata_precedence_and_offsets() {
    let secondary = config()
        .request()
        .encode_bytes(&RGB, 16, 16, LAYOUT)
        .unwrap();
    let profile = vec![19; 70000];
    for mpf in [false, true] {
        let mut bulk = EncoderSegments::new()
            .set_icc(b"obsolete".to_vec())
            .set_exif(b"obsolete".to_vec())
            .set_xmp("obsolete");
        if mpf {
            bulk = bulk.add_mpf_image(secondary.clone(), zenjpeg::decoder::MpfImageType::Undefined);
        }
        let cfg = config().with_segments(bulk);
        for planar in [false, true] {
            let encode = |max| {
                let req = cfg
                    .request()
                    .limits(Limits::default().max_memory(2_000_000).max_output(max))
                    .exif(Exif::raw(b"Exif\0\0new-exif"))
                    .icc_profile(&profile)
                    .xmp(b"new-xmp");
                if !planar {
                    return req.encode_bytes(&RGB, 16, 16, LAYOUT);
                }
                let planes = YCbCrPlanes {
                    y: &[74.; 256],
                    y_stride: 16,
                    cb: &[128.; 256],
                    cb_stride: 16,
                    cr: &[128.; 256],
                    cr_stride: 16,
                };
                let mut enc = req.encode_from_ycbcr_planar(16, 16)?;
                enc.push(&planes, 16, Unstoppable)?;
                enc.finish()
            };
            let jpeg = encode(u64::MAX).unwrap();
            let count = |pattern: &[u8]| {
                jpeg.windows(pattern.len())
                    .filter(|&v| v == pattern)
                    .count()
            };
            assert_eq!(count(b"obsolete"), 0);
            assert_eq!(count(b"Exif\0\0new-exif"), 1);
            assert_eq!(count(b"new-xmp"), 1);
            assert_eq!(count(b"ICC_PROFILE\0"), 2);
            assert_eq!(count(b"ICC_PROFILE\0\x01\x02"), 1);
            assert_eq!(count(b"ICC_PROFILE\0\x02\x02"), 1);
            if mpf {
                let tiff = jpeg.windows(4).position(|v| v == b"MPF\0").unwrap() + 4;
                let word =
                    |pos| u32::from_le_bytes(jpeg[pos..pos + 4].try_into().unwrap()) as usize;
                let entries = tiff + word(tiff + 10 + 2 * 12 + 8);
                let offset = tiff + word(entries + 16 + 8);
                assert_eq!(word(entries + 4), offset);
                assert_eq!(&jpeg[offset..], secondary);
            }
            assert_eq!(encode(jpeg.len() as u64).unwrap(), jpeg);
            assert!(encode(jpeg.len() as u64 - 1).is_err());
        }
    }
}

#[test]
fn xyb_replaces_every_caller_profile_and_invalid_xmp_fails_early() {
    let cfg = EncoderConfig::xyb(90, XybSubsampling::Full);
    let reference = cfg.request().encode_bytes(&RGB, 16, 16, LAYOUT).unwrap();
    let result = cfg
        .request()
        .icc_profile(b"incorrect")
        .segments(EncoderSegments::new().set_icc(vec![17; 70000]))
        .encode_bytes(&RGB, 16, 16, LAYOUT)
        .unwrap();
    assert_eq!(result, reference);
    assert!(
        config()
            .request()
            .xmp(&[0xff])
            .encode_from_bytes(16, 16, LAYOUT)
            .is_err()
    );
}

#[test]
fn empty_metadata_keeps_existing_markers_and_mpf_offsets() {
    let bare = config().encode_bytes(&RGB, 16, 16, LAYOUT).unwrap();
    let bulk = EncoderSegments::new()
        .set_icc(b"original profile".to_vec())
        .set_exif(b"original exif".to_vec())
        .set_xmp("original xmp");
    let mpf = bulk
        .clone()
        .add_mpf_image(bare.clone(), zenjpeg::decoder::MpfImageType::Undefined);
    for cfg in [
        config(),
        config().with_segments(bulk),
        config().with_segments(mpf),
    ] {
        for planar in [false, true] {
            let encode = |empty: bool| {
                let mut req = cfg.request();
                if empty {
                    req = req.exif(Exif::raw(b"Exif\0\0")).xmp(b"").icc_profile(&[]);
                }
                if !planar {
                    return req.encode_bytes(&RGB, 16, 16, LAYOUT).unwrap();
                }
                let mut enc = req.encode_from_ycbcr_planar(16, 16).unwrap();
                enc.push(
                    &YCbCrPlanes {
                        y: &[74.; 256],
                        y_stride: 16,
                        cb: &[128.; 256],
                        cb_stride: 16,
                        cr: &[128.; 256],
                        cr_stride: 16,
                    },
                    16,
                    Unstoppable,
                )
                .unwrap();
                enc.finish().unwrap()
            };
            let original = encode(false);
            let with_empty = encode(true);
            assert_eq!(with_empty.len(), original.len(), "planar={planar}");
            assert_eq!(with_empty, original);
        }
    }
}

#[test]
fn zero_dimensions_precede_resource_limits() {
    let cfg = config();
    for (width, height) in [(0, 16), (16, 0)] {
        let err = cfg
            .request()
            .limits(Limits::default().max_memory(100))
            .encode_from_ycbcr_planar(width, height)
            .err()
            .unwrap();
        assert!(matches!(err.kind(), ErrorKind::InvalidDimensions { .. }));
    }
}

#[test]
fn memory_budget_charges_only_selected_segments() {
    let cfg = config();
    let budget = cfg.estimate_memory_ceiling(16, 16) as u64;
    let expected = cfg.encode_bytes(&RGB, 16, 16, LAYOUT).unwrap();
    let inherited = cfg.add_mpf_image(expected.clone(), zenjpeg::decoder::MpfImageType::Undefined);
    let request = || {
        inherited
            .request()
            .limits(Limits::default().max_memory(budget))
    };
    assert!(request().encode_from_bytes(16, 16, LAYOUT).is_err());
    let actual = request()
        .segments(EncoderSegments::new())
        .encode_bytes(&RGB, 16, 16, LAYOUT)
        .unwrap();
    assert_eq!(actual, expected);
    assert!(inherited.get_segments().unwrap().has_mpf_images());
}
