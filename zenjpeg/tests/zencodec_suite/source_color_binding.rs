//! The colour carrier written by the zencodec adapter must describe the samples
//! the encoder actually stores.
//!
//! When the caller supplies no colour metadata (the checked `EncodeRequest`
//! path supplies none), the current pixel interpretation (descriptor primaries
//! and transfer plus the `PixelView` colour context) is the only description
//! of the pixels. JPEG has no CICP carrier, so a non-sRGB interpretation needs
//! an ICC profile; anything else is a silent relabel. Native transforms change
//! the interpretation: linear input is stored sRGB-encoded, so a profile that
//! described the linear samples no longer applies.
//!
//! Every output is read back with `jpeg-decoder`, an independent reader, for
//! both the samples and the embedded ICC profile.
#![cfg(feature = "zencodec")]

use std::io::Cursor;
use std::sync::Arc;

use zencodec::color::{CicpEmission, ColorEmitFields};
use zencodec::encode::{
    EncodeDeclaration, EncodeJob as _, EncodePolicy, Encoder as _, EncoderConfig as _,
    RowEncoder as _,
};
use zencodec::operation::EncodeOptions;
use zencodec::{CodecSet, ColorEmitPolicy, IccRetention, ImageFormat, Metadata, MetadataPolicy};
use zenjpeg::JpegEncoderConfig;
use zenpixels::{Cicp, ColorSpace, PixelFormat, PixelView, Primaries, RenderingIntent};
use zenpixels_convert::icc_profiles::{DISPLAY_P3_V4, SynthesizedIcc};

const W: u32 = 48;
const H: u32 = 32;
const PATCH: u32 = 16;

/// One flat 16x16 patch per colour, so 4:2:0 chroma is flat within each patch
/// and the decoded patch centre tracks the stored sample closely.
const COLOURS: [[u8; 3]; 6] = [
    [200, 40, 40],
    [40, 190, 60],
    [50, 60, 210],
    [128, 128, 128],
    [230, 180, 30],
    [90, 160, 210],
];

fn colour_at(x: u32, y: u32) -> [u8; 3] {
    COLOURS[((y / PATCH) * (W / PATCH) + x / PATCH) as usize]
}

fn quality() -> JpegEncoderConfig {
    JpegEncoderConfig::new().with_calibrated_quality(95.0)
}

/// A strided raster: every row carries whole padding pixels, and the first
/// sample is aligned for its channel type.
struct Raster {
    buf: Vec<u8>,
    start: usize,
    stride: usize,
}

impl Raster {
    fn new(bytes_per_pixel: usize, padding_pixels: usize, fill: u8) -> Self {
        let stride = (W as usize + padding_pixels) * bytes_per_pixel;
        let buf = vec![fill; stride * H as usize + 16];
        let start = buf.as_ptr().align_offset(16);
        Self { buf, start, stride }
    }

    fn row(&mut self, y: u32) -> &mut [u8] {
        let at = self.start + y as usize * self.stride;
        &mut self.buf[at..at + self.stride]
    }

    fn slice(&self, descriptor: PixelFormat) -> PixelView<'_> {
        PixelView::new(&self.buf[self.start..], W, H, self.stride, descriptor).unwrap()
    }
}

/// 8-bit RGB raster of the patch image.
fn rgb8() -> Raster {
    let mut raster = Raster::new(3, 3, 0xa5);
    for y in 0..H {
        for x in 0..W {
            raster.row(y)[x as usize * 3..][..3].copy_from_slice(&colour_at(x, y));
        }
    }
    raster
}

/// 16-bit RGB raster holding the same sRGB-encoded values (v * 257).
fn rgb16() -> Raster {
    let mut raster = Raster::new(6, 2, 0x5a);
    for y in 0..H {
        for x in 0..W {
            for (c, v) in colour_at(x, y).into_iter().enumerate() {
                let value = (u16::from(v) * 257).to_ne_bytes();
                raster.row(y)[x as usize * 6 + c * 2..][..2].copy_from_slice(&value);
            }
        }
    }
    raster
}

/// Linear-light f32 RGB raster whose sRGB encoding is the patch image.
fn rgbf32_linear() -> Raster {
    let mut raster = Raster::new(12, 1, 0);
    for y in 0..H {
        for x in 0..W {
            for (c, v) in colour_at(x, y).into_iter().enumerate() {
                let linear = srgb_to_linear(f32::from(v) / 255.0).to_ne_bytes();
                raster.row(y)[x as usize * 12 + c * 4..][..4].copy_from_slice(&linear);
            }
        }
    }
    raster
}

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn p3(base: PixelFormat) -> PixelFormat {
    base.with_primaries(Primaries::DisplayP3).unwrap()
}

fn with_icc(spec: PixelFormat, profile: impl Into<Arc<[u8]>>) -> PixelFormat {
    let color = ColorSpace::from_icc(
        profile.into(),
        spec.color().alpha(),
        RenderingIntent::RelativeColorimetric,
    )
    .unwrap();
    PixelFormat::new(spec.layout(), color).unwrap()
}

fn synthesized(cicp: Cicp) -> Vec<u8> {
    match SynthesizedIcc::for_cicp(cicp) {
        SynthesizedIcc::Profile(bytes) => bytes.into_owned(),
        other => panic!("the zencodec feature's icc-db must synthesize {cicp:?}: {other:?}"),
    }
}

/// Decode with the independent reader: RGB24 samples and the embedded ICC.
fn oracle(jpeg: &[u8]) -> (Vec<u8>, Option<Vec<u8>>) {
    let mut decoder = jpeg_decoder::Decoder::new(Cursor::new(jpeg));
    let samples = decoder.decode().expect("independent JPEG decode");
    let info = decoder.info().expect("decoded info");
    assert_eq!((u32::from(info.width), u32::from(info.height)), (W, H));
    assert_eq!(info.pixel_format, jpeg_decoder::PixelFormat::RGB24);
    (samples, decoder.icc_profile())
}

/// Every patch centre decodes to the stored sample value within `tolerance`.
fn assert_samples(samples: &[u8], tolerance: u8, what: &str) {
    for py in 0..H / PATCH {
        for px in 0..W / PATCH {
            let (x, y) = (px * PATCH + PATCH / 2, py * PATCH + PATCH / 2);
            let at = (y * W + x) as usize * 3;
            let got = &samples[at..at + 3];
            let want = colour_at(x, y);
            for c in 0..3 {
                assert!(
                    got[c].abs_diff(want[c]) <= tolerance,
                    "{what}: patch ({px},{py}) decoded {got:?}, stored samples are {want:?}"
                );
            }
        }
    }
}

fn checked(pixels: PixelView<'_>, policy: Option<EncodePolicy>) -> Result<Vec<u8>, String> {
    let codecs = CodecSet::new().with_encoder(quality());
    let mut request = EncodeOptions::new(ImageFormat::Jpeg);
    if let Some(policy) = policy {
        request = request.require_policy(policy);
    }
    request
        .encode(&codecs, pixels)
        .map(|outcome| outcome.into_output().into_vec())
        .map_err(|error| format!("{error:?}"))
}

fn with_metadata(meta: Metadata, pixels: PixelView<'_>) -> Result<Vec<u8>, String> {
    quality()
        .job()
        .with_unfiltered_metadata(zenmeta::metadata::filter(
            &meta,
            &MetadataPolicy::PreserveExact,
        ))
        .encoder()
        .and_then(|encoder| encoder.encode(pixels))
        .map(|output| output.into_vec())
        .map_err(|error| format!("{error:?}"))
}

/// Issue 154: Display P3 pixels through the checked request carry no job
/// metadata. The current interpretation must produce the P3 carrier: the
/// pixels' own ICC verbatim, or a synthesized Display P3 profile when the
/// interpretation is CICP or descriptor only. The samples are not converted.
#[test]
fn checked_request_binds_display_p3_from_the_current_pixels() {
    let raster = rgb8();
    let desc = p3(PixelFormat::RGB8_SRGB);
    let p3_synth = synthesized(Cicp::DISPLAY_P3);
    for (what, spec, expected_icc) in [
        (
            "active ICC",
            with_icc(desc.clone(), DISPLAY_P3_V4),
            DISPLAY_P3_V4,
        ),
        ("active Display P3", desc, p3_synth.as_slice()),
    ] {
        let pixels = raster.slice(spec);
        let jpeg = checked(pixels, None).unwrap_or_else(|e| panic!("{what}: {e}"));
        let (samples, icc) = oracle(&jpeg);
        assert_eq!(
            icc.as_deref(),
            Some(expected_icc),
            "{what}: the written carrier must describe Display P3"
        );
        assert_samples(&samples, 4, what);
    }
}

/// `RGB16_SRGB` is advertised as an encode descriptor. Its samples are
/// sRGB-encoded and must decode to the same values as the 8-bit encode; the
/// native 16-bit layouts hold linear light, so the advertised linear 16-bit
/// descriptor decodes to the same values from linear samples.
#[test]
fn sixteen_bit_samples_decode_to_their_stored_values() {
    let srgb16 = rgb16();
    let jpeg = checked(srgb16.slice(PixelFormat::RGB16_SRGB), None)
        .expect("RGB16_SRGB is a supported descriptor");
    let (samples, icc) = oracle(&jpeg);
    assert_eq!(icc, None, "sRGB needs no carrier");
    assert_samples(&samples, 4, "RGB16_SRGB");

    let linear16 = JpegEncoderConfig::supported_pixel_formats()
        .iter()
        .find(|d| {
            d.layout().sample() == zenpixels::SampleType::U16
                && d.layout().order() == zenpixels::ChannelOrder::Rgb
                && matches!(
                    d.color(),
                    ColorSpace::Rgb {
                        transfer: zenpixels::Transfer::Linear,
                        ..
                    }
                )
        })
        .cloned()
        .expect("a linear 16-bit RGB descriptor is advertised");
    let mut raster = Raster::new(6, 2, 0x5a);
    for y in 0..H {
        for x in 0..W {
            for (c, v) in colour_at(x, y).into_iter().enumerate() {
                let linear = (srgb_to_linear(f32::from(v) / 255.0) * 65535.0).round() as u16;
                raster.row(y)[x as usize * 6 + c * 2..][..2].copy_from_slice(&linear.to_ne_bytes());
            }
        }
    }
    let jpeg = checked(raster.slice(linear16), None).expect("advertised descriptor");
    let (samples, icc) = oracle(&jpeg);
    assert_eq!(icc, None, "sRGB needs no carrier");
    assert_samples(&samples, 4, "linear 16-bit");
}

/// One-shot 16-bit sRGB encodes decode and push one strip at a time. The bytes
/// must equal row encodes of the same strided pixels in any batch size, with
/// or without a declared image, for every advertised 16-bit sRGB layout, a
/// height ending in a partial strip, and a streaming configuration.
#[test]
fn sixteen_bit_one_shot_bytes_equal_row_encodes() {
    let (width, height) = (37u32, 53u32);
    let configs = [
        ("default", quality()),
        (
            "sequential fixed tables",
            quality().with_progressive(false).with_huffman(false),
        ),
    ];
    for (descriptor, channels) in [
        (PixelFormat::RGB16_SRGB, 3),
        (PixelFormat::RGBA16_SRGB, 4),
        (PixelFormat::GRAY16_SRGB, 1),
    ] {
        let stride = (width as usize + 3) * channels * 2;
        let mut buf = vec![0x5a; stride * height as usize + 16];
        let start = buf.as_ptr().align_offset(16);
        for y in 0..height as usize {
            for s in 0..width as usize * channels {
                let v = ((s * 7919 + y * 104_729) ^ (s * y * 31)) as u16;
                let at = start + y * stride + s * 2;
                buf[at..at + 2].copy_from_slice(&v.to_ne_bytes());
            }
        }
        let pixels = || PixelView::new(&buf[start..], width, height, stride, &descriptor).unwrap();
        for (what, config) in &configs {
            let one_shot = config
                .clone()
                .job()
                .encoder()
                .unwrap()
                .encode(pixels())
                .unwrap();
            for batch in [1, 7, 16, 53] {
                let decl = EncodeDeclaration::new(width, height, descriptor.clone());
                let mut rows = config.clone().job().row_encoder(&decl).unwrap();
                let mut file = Vec::new();
                for y in (0..height).step_by(batch) {
                    rows.push_rows(
                        pixels()
                            .sub_rows(y, (batch as u32).min(height - y))
                            .unwrap(),
                    )
                    .unwrap();
                    rows.take_output(&mut file);
                }
                file.extend_from_slice(rows.finish().unwrap().data());
                assert!(
                    file == one_shot.data(),
                    "{descriptor:?} {what}: rows in batches of {batch} \
                     differ from the one-shot encode"
                );
            }
        }
    }
}

/// Linear input is stored sRGB-encoded. A profile describing the linear
/// samples would be a stale carrier after that transform; the written carrier
/// must describe P3 primaries with the sRGB transfer instead.
#[test]
fn linear_input_writes_the_carrier_of_the_stored_samples() {
    let raster = rgbf32_linear();
    let desc = p3(PixelFormat::RGBF32_LINEAR);
    let linear_p3 = synthesized(Cicp::new(12, 8, 0, true));
    let p3_synth = synthesized(Cicp::DISPLAY_P3);
    #[cfg(any(feature = "cms-lcms", feature = "cms-moxcms"))]
    let cases = [
        (
            "active linear ICC",
            with_icc(desc.clone(), linear_p3.clone()),
        ),
        ("active linear P3", desc.clone()),
    ];
    #[cfg(not(any(feature = "cms-lcms", feature = "cms-moxcms")))]
    let cases = [("active linear P3", desc.clone())];
    for (what, spec) in cases {
        let pixels = raster.slice(spec);
        let jpeg = checked(pixels, None).unwrap_or_else(|e| panic!("{what}: {e}"));
        let (samples, icc) = oracle(&jpeg);
        assert_ne!(
            icc.as_deref(),
            Some(linear_p3.as_slice()),
            "{what}: stale carrier"
        );
        assert_eq!(icc.as_deref(), Some(p3_synth.as_slice()), "{what}");
        assert_samples(&samples, 4, what);
    }
    // Post-transform sRGB-transfer metadata describes the stored samples.
    let encoded = with_metadata(
        Metadata::none().with_icc(p3_synth.clone()),
        raster.slice(desc.clone()),
    )
    .unwrap();
    let (samples, icc) = oracle(&encoded);
    assert_eq!(icc.as_deref(), Some(p3_synth.as_slice()));
    assert_samples(&samples, 4, "post-transform ICC metadata");
    // The same pre-transform profile supplied explicitly as metadata is a
    // request to describe samples the encoder does not store: refuse.
    let pixels = raster.slice(desc.clone());
    assert!(with_metadata(Metadata::none().with_icc(linear_p3.clone()), pixels).is_err());
    // An unidentifiable profile cannot be carried across the transform.
    let mut opaque = vec![0u8; 132];
    opaque[..4].copy_from_slice(&132u32.to_be_bytes());
    opaque[12..16].copy_from_slice(b"mntr");
    opaque[16..20].copy_from_slice(b"RGB ");
    opaque[20..24].copy_from_slice(b"XYZ ");
    opaque[36..40].copy_from_slice(b"acsp");
    let pixels = raster.slice(with_icc(desc.clone(), opaque));
    assert!(checked(pixels, None).is_err());
}

/// Verbatim emission derives nothing, and JPEG cannot carry CICP. A source
/// described only by CICP or by its descriptor cannot be written verbatim:
/// refuse instead of writing an untagged (sRGB-assumed) file.
#[test]
fn verbatim_policy_refuses_to_drop_the_only_colour_description() {
    let raster = rgb8();
    let desc = p3(PixelFormat::RGB8_SRGB);
    let verbatim = Some(EncodePolicy::none().with_color(ColorEmitPolicy::Verbatim));
    let descriptor_only = raster.slice(desc.clone());
    assert!(checked(descriptor_only, verbatim).is_err());
    let with_icc = raster.slice(with_icc(desc.clone(), DISPLAY_P3_V4));
    let jpeg = checked(with_icc, verbatim).expect("ICC context is carried verbatim");
    assert_eq!(oracle(&jpeg).1.as_deref(), Some(DISPLAY_P3_V4));
}

/// Job metadata that contradicts an explicit current interpretation is a
/// stale carrier (for example a source profile kept after a conversion).
/// Refuse rather than relabel. Agreement keeps the metadata carrier.
#[test]
fn metadata_contradicting_the_current_context_refuses() {
    let raster = rgb8();
    let p3_now = || raster.slice(with_icc(PixelFormat::RGB8_SRGB, DISPLAY_P3_V4));
    assert!(with_metadata(Metadata::none().with_cicp(Cicp::SRGB), p3_now()).is_err());

    let agreed = with_metadata(Metadata::none().with_icc(DISPLAY_P3_V4), p3_now()).unwrap();
    let (samples, icc) = oracle(&agreed);
    assert_eq!(icc.as_deref(), Some(DISPLAY_P3_V4));
    assert_samples(&samples, 4, "agreeing metadata");
}

/// A policy that forbids the only possible carrier cannot be honoured for a
/// non-sRGB interpretation.
#[test]
fn forbidding_the_icc_carrier_refuses_wide_gamut_pixels() {
    let raster = rgb8();
    let pixels = raster.slice(p3(PixelFormat::RGB8_SRGB));
    let drop_icc = EncodePolicy::none().with_color(ColorEmitPolicy::Custom(ColorEmitFields::new(
        IccRetention::Drop,
        CicpEmission::WhereValidCarrier,
    )));
    let encoder = quality()
        .job()
        .try_with_policy(drop_icc)
        .unwrap()
        .encoder()
        .unwrap();
    assert!(encoder.encode(pixels).is_err());
}

/// XYB converts through a fixed sRGB-primaries transform and writes its own
/// profile. It must not accept pixels with another interpretation.
#[test]
fn xyb_refuses_a_non_srgb_interpretation() {
    let raster = rgb8();
    let xyb = || {
        let mut config = quality();
        *config.inner_mut() =
            zenjpeg::encode::EncoderConfig::xyb(90.0, zenjpeg::encode::XybSubsampling::Full);
        config
    };
    let encode = |pixels| xyb().job().encoder().unwrap().encode(pixels);
    let described = raster.slice(p3(PixelFormat::RGB8_SRGB));
    assert!(encode(described).is_err());
    let context = raster.slice(with_icc(PixelFormat::RGB8_SRGB, DISPLAY_P3_V4));
    assert!(encode(context).is_err());
    let srgb = raster.slice(PixelFormat::RGB8_SRGB);
    assert!(encode(srgb).is_ok());
}

/// Default sRGB pixels with no colour description keep their exact bytes
/// whether they arrive one-shot, as an explicit sRGB context, or row by row.
#[test]
fn default_srgb_bytes_are_identical_across_routes() {
    let raster = rgb8();
    let pixels = || raster.slice(PixelFormat::RGB8_SRGB);
    let plain = checked(pixels(), None).unwrap();
    let explicit = with_metadata(Metadata::none().with_cicp(Cicp::SRGB), pixels()).unwrap();
    assert_eq!(plain, explicit);
    let decl = EncodeDeclaration::new(W, H, PixelFormat::RGB8_SRGB);
    let mut rows = quality().job().row_encoder(&decl).unwrap();
    for y in (0..H).step_by(7) {
        rows.push_rows(pixels().sub_rows(y, 7.min(H - y)).unwrap())
            .unwrap();
    }
    assert_eq!(rows.finish().unwrap().into_vec(), plain);
    assert_eq!(oracle(&plain).1, None);
}

#[test]
fn profile_metadata_must_agree_with_explicit_primaries() {
    use zencodec::errors::{ErrorCategory, RequestError};
    let raster = rgb8();
    let job = || {
        quality()
            .job()
            .try_with_metadata_policy(
                Metadata::none().with_icc(DISPLAY_P3_V4),
                MetadataPolicy::PreserveExact,
            )
            .unwrap()
    };
    let jpeg = job()
        .encoder()
        .unwrap()
        .encode(raster.slice(p3(PixelFormat::RGB8_SRGB)))
        .unwrap();
    let (samples, icc) = oracle(jpeg.data());
    assert_eq!(icc.as_deref(), Some(DISPLAY_P3_V4));
    assert_samples(&samples, 4, "Display P3 ICC on Display P3 samples");

    let bt2020 = PixelFormat::RGB8_SRGB
        .with_primaries(Primaries::Bt2020)
        .unwrap();
    let error = job()
        .encoder()
        .unwrap()
        .encode(raster.slice(bt2020.clone()))
        .unwrap_err();
    assert_eq!(
        error.error().category(),
        ErrorCategory::Request(RequestError::CmsRequired)
    );
    let error = job()
        .row_encoder(&EncodeDeclaration::new(W, H, bt2020))
        .unwrap_err();
    assert_eq!(
        error.error().category(),
        ErrorCategory::Request(RequestError::CmsRequired)
    );
}

/// The authoritative ICC conversion must precede native transfer encoding on
/// every row-feeding path. Strided, odd-sized RGB/RGBA inputs keep byte identity.
#[cfg(any(feature = "cms-lcms", feature = "cms-moxcms"))]
#[test]
fn linear_icc_one_shot_matches_every_row_feeding_path() {
    use zencodec::encode::EncodeDeclaration;
    let (width, height) = (47, 31);
    let mut cases = 0;
    for descriptor in [
        PixelFormat::RGBF32_LINEAR,
        PixelFormat::RGBAF32_LINEAR,
        PixelFormat::RGB16_SRGB
            .with_transfer(zenpixels::Transfer::Linear)
            .unwrap(),
        PixelFormat::RGBA16_SRGB
            .with_transfer(zenpixels::Transfer::Linear)
            .unwrap(),
        PixelFormat::GRAYF32_LINEAR,
        PixelFormat::GRAY16_SRGB
            .with_transfer(zenpixels::Transfer::Linear)
            .unwrap(),
    ] {
        let gray = descriptor.layout().order().channels() == 1;
        let descriptor = if gray { descriptor } else { p3(descriptor) };
        let icc = if gray {
            match SynthesizedIcc::for_gray_cicp(Cicp::new(1, 8, 0, true)) {
                SynthesizedIcc::Profile(bytes) => bytes.into_owned(),
                other => panic!("gray linear ICC fixture: {other:?}"),
            }
        } else {
            synthesized(Cicp::new(12, 8, 0, true))
        };
        let context = with_icc(descriptor.clone(), icc);
        let bpp = descriptor.layout().bytes_per_pixel();
        let channels = descriptor.layout().order().channels();
        let sample_bytes = bpp / channels;
        let mut raster = Raster::new(bpp, 3, 0xA5);
        for y in 0..H {
            for x in 0..W {
                for c in 0..channels {
                    let v = if c == 3 {
                        1.0
                    } else {
                        srgb_to_linear(f32::from(colour_at(x, y)[c]) / 255.0)
                    };
                    let at = x as usize * bpp + c * sample_bytes;
                    if sample_bytes == 4 {
                        raster.row(y)[at..at + 4].copy_from_slice(&v.to_ne_bytes());
                    } else {
                        raster.row(y)[at..at + 2]
                            .copy_from_slice(&((v * 65535.0).round() as u16).to_ne_bytes());
                    }
                }
            }
        }
        let pixels = |spec| {
            PixelView::new(
                &raster.buf[raster.start..],
                width,
                height,
                raster.stride,
                spec,
            )
            .unwrap()
        };
        let ColorSpace::Icc { profile, .. } = context.color() else {
            panic!("ICC context expected");
        };
        let separate_owner = with_icc(context.clone(), Arc::<[u8]>::from(profile.as_ref()));
        let origin = zenpixels::ColorOrigin::from_cicp(Cicp::SRGB);
        for config in [
            quality(),
            quality().with_progressive(false).with_huffman(false),
        ] {
            let expected = config
                .clone()
                .job()
                .encoder()
                .unwrap()
                .encode(pixels(context.clone()))
                .unwrap()
                .into_vec();
            for with_canvas in [false, true] {
                for batch in [1, 7, 16, 31] {
                    for contexts in 0..3 {
                        let job = if with_canvas {
                            config.clone().job().with_canvas_size(width, height)
                        } else {
                            config.clone().job()
                        };
                        let decl = EncodeDeclaration::new(width, height, context.clone());
                        let mut rows = job.row_encoder(&decl).unwrap();
                        let mut file = Vec::new();
                        for y in (0..height).step_by(batch as usize) {
                            let spec = if contexts == 1 {
                                separate_owner.clone()
                            } else {
                                context.clone()
                            };
                            let part = pixels(spec).sub_rows(y, batch.min(height - y)).unwrap();
                            let part = if contexts == 2 {
                                part.with_origin(&origin)
                            } else {
                                part
                            };
                            rows.push_rows(part).unwrap_or_else(|e| panic!("{descriptor:?} canvas={with_canvas} batch={batch} contexts={contexts} y={y}: {e}"));
                            rows.take_output(&mut file);
                        }
                        file.extend_from_slice(rows.finish().unwrap().data());
                        assert_eq!(
                            file, expected,
                            "{descriptor:?} canvas={with_canvas} batch={batch} context={contexts}"
                        );
                        cases += 1;
                    }
                }
            }
        }
    }
    assert_eq!(cases, 288);
}

#[cfg(any(feature = "cms-lcms", feature = "cms-moxcms"))]
#[test]
fn linear_icc_rejected_batches_leave_the_row_state_usable() {
    let raster = rgbf32_linear();
    let descriptor = with_icc(
        PixelFormat::RGBF32_LINEAR,
        synthesized(Cicp::new(12, 8, 0, true)),
    );
    let pixels = || raster.slice(descriptor.clone());
    let expected = quality()
        .job()
        .encoder()
        .unwrap()
        .encode(pixels())
        .unwrap()
        .into_vec();
    let decl = EncodeDeclaration::new(W, H, descriptor.clone());
    let mut rows = quality().job().row_encoder(&decl).unwrap();
    rows.push_rows(pixels().sub_rows(0, 7).unwrap()).unwrap();
    let narrow = PixelView::new(
        &raster.buf[raster.start..],
        W - 1,
        1,
        raster.stride,
        &descriptor,
    )
    .unwrap();
    assert!(rows.push_rows(narrow).is_err());
    let wrong = raster.slice(PixelFormat::RGBF32_LINEAR);
    assert!(rows.push_rows(wrong.sub_rows(7, 1).unwrap()).is_err());
    rows.push_rows(pixels().sub_rows(7, H - 7).unwrap())
        .unwrap();
    assert_eq!(rows.finish().unwrap().data(), expected);
    // A narrow-range declaration cannot be treated as a full-range ICC source.
    assert!(
        PixelFormat::RGBF32_LINEAR
            .with_range(zenpixels::SignalRange::Narrow)
            .is_err()
    );
}

#[cfg(feature = "parallel")]
#[test]
fn linear_icc_row_encoder_refuses_native_planes_and_batches_atomically() {
    use zenpixels::{PlanarBuf, PlaneFormat, PlaneRole, SampleType};

    let raster = rgbf32_linear();
    let descriptor = with_icc(
        PixelFormat::RGBF32_LINEAR,
        synthesized(Cicp::new(12, 8, 0, true)),
    );
    let declaration = EncodeDeclaration::new(W, H, descriptor.clone());
    let mut encoder = quality().job().row_encoder(&declaration).unwrap();
    let packed = || raster.slice(descriptor.clone());
    let expected = quality().job().encoder().unwrap().encode(packed()).unwrap();
    let planar = PlanarBuf::new_zeroed(
        W,
        16,
        &[PlaneFormat::new(PlaneRole::Y, SampleType::U8)],
        zenpixels::RowAlign::Tight,
    )
    .unwrap()
    .with_color(descriptor.color().clone());
    assert_eq!(planar.as_view().width(), W);
    assert_eq!(planar.as_view().color(), Some(descriptor.color()));

    let before = encoder.pending_output().to_vec();
    let single = encoder.push_planar(planar.as_view()).unwrap_err();
    assert_eq!(encoder.pending_output(), before);
    let batch = encoder
        .push_planar_batch(&[planar.as_view()], 2)
        .unwrap_err();
    assert_eq!(encoder.pending_output(), before);
    for (error, expected_reason) in [
        (single, "native planes disagree with declared JPEG color"),
        (batch, "native batch disagrees with declared color"),
    ] {
        assert!(
            matches!(
                zencodec::find_cause::<zenjpeg::encoder::ErrorKind>(&error),
                Some(zenjpeg::encoder::ErrorKind::UnsupportedFeature { feature })
                    if *feature == expected_reason
            ),
            "{error}"
        );
    }
    encoder.push_rows(packed()).unwrap();
    let output = encoder.finish().unwrap();
    assert_eq!(output.data(), expected.data());
    let mut independent = jpeg_decoder::Decoder::new(output.data());
    assert_eq!(independent.decode().unwrap().len(), (W * H * 3) as usize);
    let info = independent.info().unwrap();
    assert_eq!((u32::from(info.width), u32::from(info.height)), (W, H));
}

#[test]
fn linear_icc_one_shot_propagates_cms_and_native_start_refusals() {
    let raster = rgbf32_linear();
    let nonlinear = raster.slice(with_icc(
        PixelFormat::RGBF32_LINEAR,
        zenpixels_convert::icc_profiles::ADOBE_RGB,
    ));
    assert!(
        quality()
            .job()
            .encoder()
            .unwrap()
            .encode(nonlinear)
            .is_err()
    );
    let raster = rgb16();
    let narrow = raster.slice(
        PixelFormat::RGB16_SRGB
            .with_range(zenpixels::SignalRange::Narrow)
            .unwrap(),
    );
    assert!(quality().job().encoder().unwrap().encode(narrow).is_err());
}

#[test]
fn linear_icc_limits_and_geometry_precede_cms_preparation() {
    let raster = rgbf32_linear();
    let desc = with_icc(
        PixelFormat::RGBF32_LINEAR,
        synthesized(Cicp::new(12, 8, 0, true)),
    );
    let pixels = || raster.slice(desc.clone());
    let limited = || {
        quality()
            .job()
            .with_limits(zencodec::ResourceLimits::none().with_max_pixels(1))
    };
    let error = limited().encoder().unwrap().encode(pixels()).unwrap_err();
    assert!(error.to_string().contains("image too large"), "{error}");
    let error = limited()
        .row_encoder(&EncodeDeclaration::new(W, H, desc.clone()))
        .unwrap_err();
    assert!(error.to_string().contains("image too large"), "{error}");

    // A nonempty view satisfies the shared buffer contract. JPEG itself must
    // refuse the width before allocating or preparing its CMS row.
    let width = 65_536;
    let row = vec![0.0f32; width as usize * 3];
    let oversized = || PixelView::from_samples(&row, width, 1, &desc).unwrap();
    let error = quality()
        .job()
        .encoder()
        .unwrap()
        .encode(oversized())
        .unwrap_err();
    assert!(error.to_string().contains("invalid dimensions"), "{error}");
    let declaration = EncodeDeclaration::new(width, 1, desc.clone());
    let job = quality().job();
    let error = job.plan_encode(&declaration).unwrap_err();
    assert!(error.to_string().contains("invalid dimensions"), "{error}");
    let too_tall = EncodeDeclaration::new(1, width, desc.clone());
    let error = job.plan_encode(&too_tall).unwrap_err();
    assert!(error.to_string().contains("invalid dimensions"), "{error}");
    let error = quality().job().row_encoder(&declaration).unwrap_err();
    assert!(error.to_string().contains("invalid dimensions"), "{error}");
    let error = quality()
        .job()
        .with_canvas_size(width, 1)
        .row_encoder(&declaration)
        .unwrap_err();
    assert!(error.to_string().contains("invalid dimensions"), "{error}");
}
