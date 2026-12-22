//! Four-component CMYK/YCCK zencodec contract tests across collected decode,
//! streaming pull, push, and `output_info()`.
#![cfg(feature = "zencodec")]

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use zencodec::decode::{
    Decode, DecodeJob, DecodeOutput, DecodeRowSink, DecoderConfig, RowStrip, SinkError,
    StreamingDecode,
};
use zencodec::errors::{ErrorCategory, LimitKind, ResourceError};
use zencodec::{OrientationHint, ResourceLimits};
use zenjpeg::decoder::DeblockMode;
use zenjpeg::{CmykHandling, JpegDecodeJob, JpegDecoderConfig};
use zenpixels::{AlphaMode, ColorSpace, PixelFormat as P, PixelRect, PixelViewMut, SampleLayout};

const SEEDS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fuzz/seeds/native/");
fn seed(name: &str) -> Vec<u8> {
    std::fs::read(format!("{SEEDS}{name}.jpg")).unwrap()
}
fn job() -> JpegDecodeJob {
    JpegDecoderConfig::new().job()
}
fn cmyk_fmt(layout: SampleLayout) -> P {
    P::new(layout, ColorSpace::cmyk(true, AlphaMode::None, None)).unwrap()
}
fn push_seg(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(payload);
}
fn minimal_cmyk_icc() -> Vec<u8> {
    let mut icc = vec![0u8; 132];
    icc[0..4].copy_from_slice(&(132u32).to_be_bytes());
    icc[12..16].copy_from_slice(b"prtr");
    icc[16..20].copy_from_slice(b"CMYK");
    icc[20..24].copy_from_slice(b"XYZ ");
    icc[36..40].copy_from_slice(b"acsp");
    icc
}
fn inject_markers(jpeg: &[u8], icc: &[u8]) -> Vec<u8> {
    assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);
    let app1 = b"Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
    let mut app2 = b"ICC_PROFILE\0\x01\x01".to_vec();
    app2.extend_from_slice(icc);
    let mut out = vec![0xFF, 0xD8];
    push_seg(&mut out, 0xE1, app1);
    push_seg(&mut out, 0xE2, &app2);
    out.extend_from_slice(&jpeg[2..]);
    out
}

struct FlagStop(Arc<AtomicBool>);
impl enough::Stop for FlagStop {
    fn check(&self) -> Result<(), enough::StopReason> {
        if self.0.load(Ordering::SeqCst) {
            Err(enough::StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}
fn pulse_for(flag: &Arc<AtomicBool>) -> zencodec::how_far::SharedPulse {
    zencodec::how_far::SharedPulse::new(zencodec::how_far::StopOnly::new(FlagStop(flag.clone())))
}

struct CancelSink {
    flag: Arc<AtomicBool>,
    buf: Vec<u8>,
}
impl DecodeRowSink for CancelSink {
    fn max_buffer_rows(&self) -> core::num::NonZeroU32 {
        core::num::NonZeroU32::new(8).unwrap()
    }
    fn begin(&mut self, _: u32, _: u32, _: P) -> Result<(), SinkError> {
        Ok(())
    }
    fn provide_next_buffer(
        &mut self,
        strip: RowStrip,
        desc: &P,
    ) -> Result<PixelViewMut<'_>, SinkError> {
        let rb = strip.width as usize * desc.layout().bytes_per_pixel();
        self.buf.resize(rb * strip.height as usize, 0);
        self.flag.store(true, Ordering::SeqCst);
        Ok(PixelViewMut::new(&mut self.buf, strip.width, strip.height, rb, desc.clone()).unwrap())
    }
    fn finish(&mut self) -> Result<(), SinkError> {
        Ok(())
    }
}

fn flatten_view(px: &zenpixels::PixelView<'_>) -> Vec<u8> {
    let cap = px.width() as usize * px.height() as usize * px.format().layout().bytes_per_pixel();
    let mut flat = Vec::with_capacity(cap);
    for y in 0..px.height() {
        flat.extend_from_slice(px.row(y));
    }
    flat
}
fn flatten(out: &DecodeOutput) -> Vec<u8> {
    flatten_view(&out.pixels())
}

fn assert_cmyk_icc(fmt: &P, expected: Option<&[u8]>, label: &str) {
    match fmt.color() {
        ColorSpace::Cmyk {
            inverted: true,
            icc,
            ..
        } => assert_eq!(icc.as_deref(), expected, "{label}: CMYK ICC"),
        other => panic!("{label}: expected inverted CMYK, got {other:?}"),
    }
}

/// Assert `decode()`, `streaming_decoder()`, `push_decoder()`, and default
/// `output_info()` agree bit-for-bit on format, bytes, and metadata.
fn check_paths(
    label: &str,
    data: &[u8],
    pref: &[P],
    exp: (SampleLayout, Option<&[u8]>, bool),
    make_job: impl Fn() -> JpegDecodeJob,
) -> DecodeOutput {
    let (layout, icc, prog) = exp;
    let full = make_job()
        .decoder(Cow::Borrowed(data), pref)
        .unwrap_or_else(|e| panic!("{label}: decoder: {e}"))
        .decode()
        .unwrap_or_else(|e| panic!("{label}: decode: {e}"));
    let fmt = full.pixels().format().clone();
    let bytes = flatten(&full);
    assert_eq!(fmt.layout(), layout, "{label}: layout");
    assert_eq!(full.info().source_color.icc_profile.as_deref(), icc);

    if pref.is_empty() {
        let info = make_job().output_info(data).unwrap();
        assert_eq!(info.native_format, fmt, "{label}: output_info format");
        if info.crop_applied.is_none() {
            assert_eq!(
                (info.width, info.height),
                (full.pixels().width(), full.pixels().height()),
                "{label}: output_info dims"
            );
        }
    }

    let mut pull = make_job()
        .streaming_decoder(Cow::Borrowed(data), pref)
        .unwrap_or_else(|e| panic!("{label}: pull open: {e}"));
    let (pi, fi) = (pull.info(), full.info());
    assert_eq!(pi.is_progressive, prog, "{label}: pull prog");
    assert_eq!(pi.has_alpha, fi.has_alpha, "{label}: pull alpha");
    assert_eq!(pi.source_color.channel_count, fi.source_color.channel_count);
    assert_eq!(pi.source_color.icc_profile.as_deref(), icc);
    let mut pulled = Vec::with_capacity(bytes.len());
    let mut pull_y = 0u32;
    while let Some((y, batch)) = pull
        .next_batch()
        .unwrap_or_else(|e| panic!("{label}: pull: {e}"))
    {
        assert_eq!((y, batch.format()), (pull_y, &fmt), "{label}: pull");
        pulled.extend_from_slice(&flatten_view(&batch));
        pull_y += batch.height();
    }
    assert_eq!(pull_y, full.pixels().height(), "{label}: pull h");
    assert_eq!(pulled, bytes, "{label}: pull bytes");

    let mut sink = zencodec_io::CollectSink::new();
    let push = make_job()
        .push_decoder(Cow::Borrowed(data), &mut sink, pref)
        .unwrap_or_else(|e| panic!("{label}: push: {e}"));
    let view = sink.as_pixel_view().unwrap();
    assert_eq!((view.format(), &push.native_format), (&fmt, &fmt));
    assert_eq!(flatten_view(&view), bytes, "{label}: push bytes");
    full
}

#[test]
fn passthrough_eight_bit_preserves_inks_and_icc_across_paths() {
    let base = seed("15-p8-c4-sof30-mode0-s1");
    let icc = minimal_cmyk_icc();
    let with_icc_rot = inject_markers(&base, &icc);
    let raw_oracle = zenjpeg::decoder::Decoder::new()
        .with_output(zenjpeg::decoder::PixelFormat::Cmyk)
        .decode(&base, enough::Unstoppable)
        .unwrap()
        .into_pixels_u8()
        .unwrap();

    let cmyk8 = cmyk_fmt(SampleLayout::CMYK8_INVERTED);
    let prefs: &[&[P]] = &[
        &[],
        &[P::RGB8_SRGB],
        &[P::RGBA8_SRGB],
        &[P::RGBF32_LINEAR],
        &[P::RGBAF32_LINEAR],
        &[P::RGB16_SRGB],
        JpegDecoderConfig::supported_pixel_formats(),
        core::slice::from_ref(&cmyk8),
    ];

    let exp0 = (SampleLayout::CMYK8_INVERTED, None, false);
    for deblock in [DeblockMode::Off, DeblockMode::Auto] {
        for (i, pref) in prefs.iter().enumerate() {
            let label = format!("8bit {deblock:?} pref#{i}");
            let out = check_paths(&label, &base, pref, exp0, || {
                JpegDecoderConfig::new().with_deblock(deblock).job()
            });
            assert!(!out.info().has_alpha && out.info().source_color.channel_count == Some(4));
            assert_cmyk_icc(out.pixels().format(), None, &label);
            if deblock == DeblockMode::Off {
                assert_eq!(flatten(&out), raw_oracle);
            }
        }
    }

    // Embedded CMYK ICC + EXIF rotation + crop hint across all paths.
    let exp_icc = (SampleLayout::CMYK8_INVERTED, Some(icc.as_slice()), false);
    for hint in [OrientationHint::Preserve, OrientationHint::Correct] {
        for pref in [&[][..], &[P::RGBF32_LINEAR][..]] {
            let label = format!("8bit icc+rot {hint:?}");
            let out = check_paths(&label, &with_icc_rot, pref, exp_icc, || {
                job().with_orientation(hint)
            });
            assert_cmyk_icc(out.pixels().format(), Some(&icc), &label);
        }
    }
    let crop = PixelRect::new(1, 2, 5, 4);
    let cropped = check_paths("8bit crop", &with_icc_rot, &[P::RGB8_SRGB], exp_icc, || {
        job()
            .with_orientation(OrientationHint::Correct)
            .with_crop_hint(crop)
    });
    assert_eq!(
        (cropped.pixels().width(), cropped.pixels().height()),
        (5, 4)
    );

    // Multi-strip 600x397 cymk.jpg: next_strip(), native_planar, limits, cancellation.
    let big = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/testdata/cymk.jpg"
    ))
    .unwrap();
    let big_full = check_paths("cymk.jpg", &big, &[P::RGBF32_LINEAR], exp0, job);
    let mut sdec = job()
        .streaming_decoder(Cow::Borrowed(&big), &[P::RGB8_SRGB])
        .unwrap();
    let mut sy = 0u32;
    while let Some(entry) = sdec.next_strip().unwrap() {
        let zenpixels::Strip::Packed(band) = entry.strip else {
            panic!("expected packed strip");
        };
        assert_eq!(entry.start_y, sy);
        for r in 0..band.height() {
            assert_eq!(band.row(r), big_full.pixels().row(sy + r));
        }
        sy += band.height();
    }
    assert_eq!(sy, big_full.pixels().height());
    let np_err = job()
        .streaming_decoder(Cow::Borrowed(&base), &[])
        .unwrap()
        .with_native_planar()
        .unwrap_err();
    assert!(np_err.to_string().contains("native"), "{np_err}");

    for (lim, kind) in [
        (
            ResourceLimits::none().with_max_memory(64),
            LimitKind::Memory,
        ),
        (
            ResourceLimits::none().with_max_output(64),
            LimitKind::OutputSize,
        ),
    ] {
        let cat = ErrorCategory::Resource(ResourceError::Limits(kind));
        let j = || job().with_limits(lim);
        let d = Cow::Borrowed(big.as_slice());
        let e1 = j().decoder(d.clone(), &[]).unwrap().decode().unwrap_err();
        let e2 = j().streaming_decoder(d.clone(), &[]).unwrap_err();
        let mut sink = zencodec_io::CollectSink::new();
        let e3 = j().push_decoder(d, &mut sink, &[]).unwrap_err();
        assert_eq!(e1.error().category(), cat);
        assert_eq!(e2.error().category(), cat);
        assert_eq!(e3.error().category(), cat);
    }

    let cancel = ErrorCategory::Stopped(enough::StopReason::Cancelled);
    let flag = Arc::new(AtomicBool::new(false));
    let mut pull = job()
        .with_pulse(pulse_for(&flag))
        .streaming_decoder(Cow::Borrowed(&big), &[P::RGB8_SRGB])
        .unwrap();
    assert!(pull.next_batch().unwrap().is_some());
    flag.store(true, Ordering::SeqCst);
    assert_eq!(pull.next_batch().unwrap_err().error().category(), cancel);
    let pflag = Arc::new(AtomicBool::new(false));
    let mut csink = CancelSink {
        flag: pflag.clone(),
        buf: Vec::new(),
    };
    let perr = job()
        .with_pulse(pulse_for(&pflag))
        .push_decoder(Cow::Borrowed(&big), &mut csink, &[P::RGB8_SRGB])
        .unwrap_err();
    assert_eq!(perr.error().category(), cancel);
}

#[cfg(feature = "extended-jpeg")]
#[test]
fn passthrough_deep_preserves_f32_inks_icc_and_cmyk8_narrowing() {
    use zenpixels::{ChannelOrder, SampleType};
    let f32_l = SampleLayout::new(SampleType::F32, ChannelOrder::CmykInverted);
    let cmyk8 = cmyk_fmt(SampleLayout::CMYK8_INVERTED);
    let both = [cmyk8.clone(), cmyk_fmt(f32_l)];
    let rgb_cmyk8 = [P::RGB8_SRGB, cmyk8.clone()];
    let f32_prefs: &[&[P]] = &[
        &[],
        &[P::RGB8_SRGB],
        &[P::RGBF32_LINEAR],
        &[P::RGBAF32_LINEAR],
        JpegDecoderConfig::supported_pixel_formats(),
        &both,
    ];

    for (name, bits, prog) in [
        ("16-p12-c4-sof30-mode0-s1", 12u32, false),
        ("17-p12-c4-sof30-mode1-s1", 12, true),
        ("44-p12-c4-sof30-mode0-s2", 12, false),
        ("33-p16-c4-sof31-mode0-s1", 16, false),
        ("43-p16-c4-sof31-mode0-s1", 16, false),
    ] {
        let data = seed(name);
        use zenjpeg::decoder::{Decoder, OutputTarget, PixelFormat as Pf};
        let dec = Decoder::new()
            .with_output(zenjpeg::decoder::Output::Pixels {
                format: Some(Pf::Cmyk),
                target: OutputTarget::Native16,
            })
            .decode(&data, enough::Unstoppable)
            .unwrap();
        let codes = dec.pixels_u16().unwrap();
        let max_f = ((1u64 << bits) - 1) as f32;
        let max_u = (1u32 << bits) - 1;
        let exp_f32: Vec<u8> = codes
            .iter()
            .flat_map(|&c| (f32::from(c) / max_f).to_ne_bytes())
            .collect();
        let exp_u8: Vec<u8> = codes
            .iter()
            .map(|&c| ((u32::from(c) * 255 + max_u / 2) / max_u) as u8)
            .collect();

        for (i, pref) in f32_prefs.iter().enumerate() {
            let out = check_paths(
                &format!("{name} f32#{i}"),
                &data,
                pref,
                (f32_l, None, prog),
                job,
            );
            assert_eq!(flatten(&out), exp_f32, "{name} f32#{i}");
        }
        for (i, pref) in [core::slice::from_ref(&cmyk8), &rgb_cmyk8[..]]
            .iter()
            .enumerate()
        {
            let exp = (SampleLayout::CMYK8_INVERTED, None, prog);
            let out = check_paths(&format!("{name} u8#{i}"), &data, pref, exp, job);
            assert_eq!(flatten(&out), exp_u8, "{name} u8#{i}");
        }
    }

    // Deep 12-bit CMYK with embedded ICC + EXIF rotation + crop + 16 vs 4 bpp output limit.
    let icc = minimal_cmyk_icc();
    let deep = inject_markers(&seed("16-p12-c4-sof30-mode0-s1"), &icc);
    let exp_f = (f32_l, Some(icc.as_slice()), false);
    let out = check_paths("12bit icc+rot", &deep, &[], exp_f, || {
        job().with_orientation(OrientationHint::Correct)
    });
    assert_cmyk_icc(out.pixels().format(), Some(&icc), "12bit icc+rot");

    let crop = PixelRect::new(1, 1, 5, 4);
    check_paths("12bit crop", &deep, &[P::RGBF32_LINEAR], exp_f, || {
        job()
            .with_orientation(OrientationHint::Correct)
            .with_crop_hint(crop)
    });

    // 9x9 deep CMYK: 1296B as F32 (>512B), 324B narrowed to CMYK8 (<=512B).
    let lim = ResourceLimits::none().with_max_output(512);
    let err = job()
        .with_limits(lim)
        .streaming_decoder(Cow::Borrowed(&deep), &[])
        .unwrap_err();
    assert_eq!(
        err.error().category(),
        ErrorCategory::Resource(ResourceError::Limits(LimitKind::OutputSize))
    );
    let exp_n = (SampleLayout::CMYK8_INVERTED, Some(icc.as_slice()), false);
    check_paths("12bit narrow 512B", &deep, &[cmyk8], exp_n, || {
        job().with_limits(lim)
    });
}

#[cfg(feature = "extended-jpeg")]
fn lossless_8bit_cmyk_fixture() -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    // Adobe APP14 transform=0 (CMYK), SOF3 8-bit 4x4 4-component.
    push_seg(&mut out, 0xEE, b"Adobe\0\x64\0\0\0\0\0");
    let frame = [
        8, 0, 4, 0, 4, 4, b'C', 0x11, 0, b'M', 0x11, 0, b'Y', 0x11, 0, b'K', 0x11, 0,
    ];
    push_seg(&mut out, 0xC3, &frame);
    // DC codes 0 (no difference) and 10 (four magnitude bits) leave 11 unused.
    let mut dht = vec![0, 1, 1];
    dht.extend_from_slice(&[0; 14]);
    dht.extend_from_slice(&[0, 4]);
    push_seg(&mut out, 0xC4, &dht);
    push_seg(
        &mut out,
        0xDA,
        &[4, b'C', 0, b'M', 0, b'Y', 0, b'K', 0, 1, 0, 0],
    );
    // First pixel has four distinct differences. The remaining 15 pixels
    // have 60 zero differences, followed by four one bits for byte padding.
    out.extend_from_slice(&[0xaa, 0x3b, 0x25]);
    out.extend_from_slice(&[0; 7]);
    out.push(0x0f);
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

#[test]
fn badrgb_f32_and_advertised_support_consistent_across_paths() {
    let adv = JpegDecoderConfig::supported_pixel_formats();
    for fmt in [
        P::RGB8_SRGB,
        P::RGBA8_SRGB.with_alpha(AlphaMode::Opaque).unwrap(),
        P::GRAY8_SRGB,
        P::RGB16_SRGB,
        P::RGBA16_SRGB.with_alpha(AlphaMode::Opaque).unwrap(),
        P::GRAY16_SRGB,
        P::RGBF32_LINEAR,
        P::RGBAF32_LINEAR.with_alpha(AlphaMode::Opaque).unwrap(),
        P::GRAYF32_LINEAR,
    ] {
        assert!(adv.contains(&fmt), "missing {fmt:?}");
    }

    let eight = seed("15-p8-c4-sof30-mode0-s1");
    let bad = |d| {
        JpegDecoderConfig::new()
            .with_cmyk_handling(CmykHandling::BadRgb)
            .with_deblock(d)
            .job()
    };

    // 8-bit DCT BadRgb: skip unsupported F32 RGB(A), pick next supported pref or canonical RGB8.
    let dct_cases: &[(&[P], SampleLayout)] = &[
        (&[], SampleLayout::RGB8),
        (&[P::RGB8_SRGB], SampleLayout::RGB8),
        (&[P::RGBA8_SRGB], SampleLayout::RGBA8),
        (&[P::RGBF32_LINEAR], SampleLayout::RGB8),
        (&[P::RGBAF32_LINEAR], SampleLayout::RGB8),
        (&[P::RGBF32_LINEAR, P::RGBA8_SRGB], SampleLayout::RGBA8),
        (
            &[P::RGBAF32_LINEAR, P::BGRA8_SRGB, P::RGB8_SRGB],
            SampleLayout::BGRA8,
        ),
        (&[P::RGBF32_LINEAR, P::RGB16_SRGB], SampleLayout::RGB16),
    ];
    for deblock in [DeblockMode::Off, DeblockMode::Auto] {
        for (i, &(pref, layout)) in dct_cases.iter().enumerate() {
            let label = format!("8bit DCT BadRgb {deblock:?} #{i}");
            check_paths(&label, &eight, pref, (layout, None, false), || bad(deblock));
        }
    }

    // Deep 12-bit DCT & 16-bit lossless BadRgb keep F32 RGB(A) and preserve deep precision.
    #[cfg(feature = "extended-jpeg")]
    {
        let deep_cases: &[(&[P], SampleLayout)] = &[
            (&[], SampleLayout::RGB16),
            (&[P::RGBF32_LINEAR], SampleLayout::RGBF32),
            (&[P::RGBAF32_LINEAR], SampleLayout::RGBAF32),
            (&[P::RGB8_SRGB, P::RGBF32_LINEAR], SampleLayout::RGBF32),
        ];
        for name in [
            "16-p12-c4-sof30-mode0-s1",
            "44-p12-c4-sof30-mode0-s2",
            "33-p16-c4-sof31-mode0-s1",
        ] {
            let data = seed(name);
            for (i, &(pref, layout)) in deep_cases.iter().enumerate() {
                check_paths(
                    &format!("{name} BadRgb #{i}"),
                    &data,
                    pref,
                    (layout, None, false),
                    || bad(DeblockMode::Off),
                );
            }
        }

        // 8-bit lossless 4-component (SOF3) renders via native integer rows:
        // Passthrough stays CMYK8, while BadRgb keeps F32 RGB(A) on all three paths.
        let ll8 = lossless_8bit_cmyk_fixture();
        for (i, pref) in [&[][..], &[P::RGB8_SRGB][..], &[P::RGBF32_LINEAR][..]]
            .iter()
            .enumerate()
        {
            let exp = (SampleLayout::CMYK8_INVERTED, None, false);
            check_paths(&format!("8bit SOF3 Passthrough #{i}"), &ll8, pref, exp, job);
        }
        for (i, &(pref, layout)) in [
            (&[][..], SampleLayout::RGB8),
            (&[P::RGBF32_LINEAR][..], SampleLayout::RGBF32),
            (&[P::RGBAF32_LINEAR][..], SampleLayout::RGBAF32),
        ]
        .iter()
        .enumerate()
        {
            check_paths(
                &format!("8bit SOF3 BadRgb #{i}"),
                &ll8,
                pref,
                (layout, None, false),
                || bad(DeblockMode::Off),
            );
        }
    }
}

#[test]
fn cmyk_tag_on_rgb_or_gray_is_source_metadata_only() {
    let icc = minimal_cmyk_icc();
    let mut app2 = b"ICC_PROFILE\0\x01\x01".to_vec();
    app2.extend_from_slice(&icc);
    for (name, layout, pref) in [
        ("00-p8-c1-sof30-mode0-s1", SampleLayout::GRAY8, vec![]),
        ("10-p8-c3-sof30-mode0-s1", SampleLayout::RGB8, vec![]),
        (
            "10-p8-c3-sof30-mode0-s1",
            SampleLayout::RGBA8,
            vec![P::RGBA8_SRGB],
        ),
    ] {
        let base = seed(name);
        let mut tagged = base[..2].to_vec();
        push_seg(&mut tagged, 0xE2, &app2);
        tagged.extend_from_slice(&base[2..]);

        let plain = check_paths(name, &base, &pref, (layout, None, false), job);
        let decoded = check_paths(name, &tagged, &pref, (layout, Some(&icc), false), job);
        assert_eq!(flatten(&decoded), flatten(&plain));
        let pixels = decoded.pixels();
        assert_eq!(pixels.origin().unwrap().icc().unwrap().as_ref(), icc);
        assert_eq!(pixels.format().alpha(), plain.pixels().format().alpha());
        assert_eq!(
            pixels.format().transfer(),
            Some(zenpixels::Transfer::Unknown)
        );
        if layout != SampleLayout::GRAY8 {
            assert_eq!(
                pixels.format().primaries(),
                Some(zenpixels::Primaries::Unknown)
            );
        }
    }
}

#[test]
fn converted_four_component_jpeg_cannot_relabel_cmyk_icc_as_rgb() {
    let tagged = inject_markers(&seed("15-p8-c4-sof30-mode0-s1"), &minimal_cmyk_icc());
    let config = JpegDecoderConfig::new().with_cmyk_handling(CmykHandling::BadRgb);
    assert!(config.job().output_info(&tagged).is_err());
}
