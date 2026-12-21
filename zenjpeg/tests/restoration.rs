//! Integration tests for optional `zensr` neural JPEG artifact restoration
//! (`fast-restoration` and strictly additive `smart-restoration`).

use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use enough::{Stop, StopReason, Unstoppable};
use how_far::{Pulse, Report};
use imgref::ImgRefMut;
use zenjpeg::decoder::{
    CropRegion, DeblockMode, DecodePool, Decoder, ErrorKind, OutputTarget, PixelFormat, Restoration,
};
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout, XybSubsampling};
use zenjpeg::restoration::{Consistency, Intent, NotProjected, SkipReason, Status};

struct AtomicStop(AtomicBool);

impl Stop for AtomicStop {
    fn check(&self) -> Result<(), StopReason> {
        if self.0.load(Ordering::Relaxed) {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

struct CountingPulse {
    ticks: AtomicU64,
    cancel: AtomicBool,
}

impl CountingPulse {
    fn new(cancel: bool) -> Self {
        Self {
            ticks: AtomicU64::new(0),
            cancel: AtomicBool::new(cancel),
        }
    }
}

impl Stop for CountingPulse {
    fn check(&self) -> Result<(), StopReason> {
        if self.cancel.load(Ordering::Relaxed) {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

impl Report for CountingPulse {
    fn advance(&self, delta: u64) {
        self.ticks.fetch_add(delta, Ordering::Relaxed);
    }
}

impl Pulse for CountingPulse {
    fn split(
        &self,
        _: how_far::Execution,
        _: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        Err(how_far::PlanError::Unsupported)
    }
}

/// Deterministic natural-like RGB pattern with edges, gradients, and texture
/// so low-quality JPEG encoding produces realistic block & ringing artifacts.
fn make_test_rgb(w: u32, h: u32) -> Vec<u8> {
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            let edge = if ((x + y) / 13) % 2 == 0 { 36.0 } else { -28.0 };
            let wave = ((x as f32 * 0.31).sin() * (y as f32 * 0.23).cos()) * 42.0;
            let r = (120.0 + 70.0 * fx + edge + wave).clamp(0.0, 255.0) as u8;
            let g = (95.0 + 85.0 * fy - 0.5 * edge + 0.7 * wave).clamp(0.0, 255.0) as u8;
            let b =
                (140.0 - 60.0 * fx + 45.0 * fy + 0.4 * edge - 0.6 * wave).clamp(0.0, 255.0) as u8;
            let idx = (y * w as usize + x) * 3;
            rgb[idx] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }
    rgb
}

fn encode_rgb_jpeg(
    w: u32,
    h: u32,
    rgb: &[u8],
    quality: f32,
    subsampling: ChromaSubsampling,
) -> Vec<u8> {
    let cfg = EncoderConfig::ycbcr(quality, subsampling).progressive(false);
    let mut enc = cfg
        .encode_from_bytes(w, h, PixelLayout::Rgb8Srgb)
        .expect("create encoder");
    enc.push_packed(rgb, Unstoppable).expect("push rgb");
    enc.finish().expect("finish jpeg")
}

fn encode_gray_jpeg(w: u32, h: u32, quality: f32) -> Vec<u8> {
    let mut gray = vec![0u8; (w * h) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let v = ((x * 5 + y * 3) % 256) as f32
                + if (x / 9 + y / 7) % 2 == 0 {
                    25.0
                } else {
                    -25.0
                };
            gray[y * w as usize + x] = v.clamp(0.0, 255.0) as u8;
        }
    }
    let cfg = EncoderConfig::grayscale(quality).progressive(false);
    let mut enc = cfg
        .encode_from_bytes(w, h, PixelLayout::Gray8Srgb)
        .expect("create gray encoder");
    enc.push_packed(&gray, Unstoppable).expect("push gray");
    enc.finish().expect("finish gray jpeg")
}

/// Encode a minimal valid 4-component Adobe YCCK/CMYK baseline JPEG for
/// testing 4-component passthrough and `SkipReason::UnsupportedColorModel`.
fn make_cmyk_jpeg(w: u32, h: u32) -> Vec<u8> {
    // Reuse a valid 3-component baseline JPEG and patch it? Simpler: encode
    // with `mozjpeg_sys` or check if zenjpeg tests ship a CMYK fixture.
    // Build a tiny valid 8x8 4-component baseline JPEG directly from markers.
    assert_eq!((w, h), (8, 8));
    let mut out = Vec::new();
    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);
    // APP14 Adobe (transform = 0 -> CMYK)
    out.extend_from_slice(&[
        0xFF, 0xEE, 0x00, 0x0E, b'A', b'd', b'o', b'b', b'e', 0x00, 0x64, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ]);
    // DQT table 0 (all 16s)
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&[16u8; 64]);
    // SOF0: 8-bit, 8x8, 4 components (ids 1..4, 1x1 sampling, qt 0)
    out.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 0x14, 8, 0, 8, 0, 8, 4, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0, 4, 0x11, 0,
    ]);
    // DHT DC table 0: 1 symbol of length 1 -> symbol 0 (code '0')
    out.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
    ]);
    // DHT AC table 0: 1 symbol of length 1 -> symbol 0x00 EOB (code '0')
    out.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
    ]);
    // SOS: 4 components using DC0/AC0, Ss=0 Se=63 AhAl=0
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0E, 4, 1, 0x00, 2, 0x00, 3, 0x00, 4, 0x00, 0x00, 0x3F, 0x00,
    ]);
    // Entropy-coded data: 4 blocks * (DC=0 ('0') + AC=EOB ('0')) = 8 zero bits = 0x00
    out.push(0x00);
    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

/// Minimal valid 32×32 baseline 3-component JFIF YCbCr JPEG with asymmetric
/// chroma sampling (`Y=2×2, Cb=1×1, Cr=2×2` -> `ChromaLayout::Other`, which
/// header-only probe classifies as S420 from comp 0/1) and coarse quantization
/// (all 64s) to verify projection refuses asymmetric chroma shapes.
fn make_asymmetric_ycbcr_jpeg() -> Vec<u8> {
    let mut out = Vec::new();
    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);
    // APP0 JFIF (14-byte payload -> forces ColorModel::YCbCr)
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 1, 1, 0, 0, 1, 0, 1, 0, 0,
    ]);
    // DQT table 0 (coarse quant = 64)
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&[64u8; 64]);
    // SOF0: 8-bit, 32x32, 3 components: Y=2x2 (0x22), Cb=1x1 (0x11), Cr=2x2 (0x22)
    out.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 0x11, 8, 0, 32, 0, 32, 3, 1, 0x22, 0, 2, 0x11, 0, 3, 0x22, 0,
    ]);
    // DHT DC table 0: 1 symbol of length 1 -> symbol 0 (code '0')
    out.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
    ]);
    // DHT AC table 0: 1 symbol of length 1 -> symbol 0x00 EOB (code '0')
    out.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
    ]);
    // SOS: 3 components using DC0/AC0
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0x00, 0x3F, 0x00,
    ]);
    // 2x2 MCUs = 4 MCUs, each has 4+1+4 = 9 blocks = 36 blocks * 2 zero bits = 72 zero bits = 9 bytes.
    out.extend_from_slice(&[0u8; 9]);
    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

/// Minimal valid 8×8 baseline 3-component JFIF YCbCr JPEG with non-unit 3×1
/// sampling on all three components (`3+3+3 = 9` blocks per MCU = 1,152 bytes)
/// to verify dimension-only memory ceilings admit non-unit sampling layouts.
fn make_3x1_ycbcr_jpeg() -> Vec<u8> {
    let mut out = Vec::new();
    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);
    // APP0 JFIF (14-byte payload -> ColorModel::YCbCr)
    out.extend_from_slice(&[
        0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 1, 1, 0, 0, 1, 0, 1, 0, 0,
    ]);
    // DQT table 0 (mid-low quality ~Q25 quant = 32)
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    out.extend_from_slice(&[32u8; 64]);
    // SOF0: 8-bit, 8x8, 3 components: all 3x1 (0x31) -> 9 blocks/MCU
    out.extend_from_slice(&[
        0xFF, 0xC0, 0x00, 0x11, 8, 0, 8, 0, 8, 3, 1, 0x31, 0, 2, 0x31, 0, 3, 0x31, 0,
    ]);
    // DHT DC table 0: 1 symbol of length 1 -> symbol 0 (code '0')
    out.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x00, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
    ]);
    // DHT AC table 0: 1 symbol of length 1 -> symbol 0x00 EOB (code '0')
    out.extend_from_slice(&[
        0xFF, 0xC4, 0x00, 0x14, 0x10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00,
    ]);
    // SOS: 3 components using DC0/AC0
    out.extend_from_slice(&[
        0xFF, 0xDA, 0x00, 0x0C, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0x00, 0x3F, 0x00,
    ]);
    // 1x1 MCU = 9 blocks * 2 zero bits = 18 zero bits -> 3 bytes.
    out.extend_from_slice(&[0u8; 3]);
    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

/// Saturated 4:2:0 color pattern where BT.601 luma of upsampled RGB diverges
/// strongly from the JPEG's stored Y plane.
fn make_saturated_rgb(w: u32, h: u32) -> Vec<u8> {
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let idx = (y * w as usize + x) * 3;
            match ((x / 4) + (y / 4)) % 4 {
                0 => {
                    rgb[idx] = 255;
                    rgb[idx + 1] = 0;
                    rgb[idx + 2] = 220;
                }
                1 => {
                    rgb[idx] = 0;
                    rgb[idx + 1] = 255;
                    rgb[idx + 2] = 40;
                }
                2 => {
                    rgb[idx] = 20;
                    rgb[idx + 1] = 40;
                    rgb[idx + 2] = 255;
                }
                _ => {
                    rgb[idx] = 255;
                    rgb[idx + 1] = 230;
                    rgb[idx + 2] = 0;
                }
            }
        }
    }
    rgb
}

/// Insert a minimal valid EXIF APP1 segment carrying `orientation` (1..=8)
/// right after the JPEG SOI marker.
fn inject_exif_orientation(jpeg: &[u8], orientation: u16) -> Vec<u8> {
    assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);
    let mut app1_payload = Vec::new();
    app1_payload.extend_from_slice(b"Exif\0\0");
    // Little-endian TIFF header ("II", 42, IFD0 offset = 8)
    app1_payload.extend_from_slice(b"II");
    app1_payload.extend_from_slice(&42u16.to_le_bytes());
    app1_payload.extend_from_slice(&8u32.to_le_bytes());
    // IFD0: 1 entry -> Orientation tag (0x0112), SHORT (3), count 1, value
    app1_payload.extend_from_slice(&1u16.to_le_bytes());
    app1_payload.extend_from_slice(&0x0112u16.to_le_bytes());
    app1_payload.extend_from_slice(&3u16.to_le_bytes());
    app1_payload.extend_from_slice(&1u32.to_le_bytes());
    app1_payload.extend_from_slice(&orientation.to_le_bytes());
    app1_payload.extend_from_slice(&0u16.to_le_bytes());
    // Next IFD offset = 0
    app1_payload.extend_from_slice(&0u32.to_le_bytes());

    let seg_len = (app1_payload.len() + 2) as u16;
    let mut out = Vec::with_capacity(jpeg.len() + 4 + app1_payload.len());
    out.extend_from_slice(&jpeg[..2]);
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&seg_len.to_be_bytes());
    out.extend_from_slice(&app1_payload);
    out.extend_from_slice(&jpeg[2..]);
    out
}

#[test]
fn fast_restoration_restores_low_q_skips_high_q_and_can_be_disabled() {
    let rgb = make_test_rgb(64, 64);

    let low_q = encode_rgb_jpeg(64, 64, &rgb, 25.0, ChromaSubsampling::Quarter);
    let plain_low = Decoder::new().decode(&low_q, Unstoppable).unwrap();
    // 4. `get_restoration()` mirrors configured state.
    assert!(Decoder::new().get_restoration().is_none());
    let dec_fast = Decoder::new().restoration(Restoration::fast());
    assert_eq!(dec_fast.get_restoration(), Some(Restoration::fast()));
    let restored_low = dec_fast.decode(&low_q, Unstoppable).unwrap();
    let summary_low = restored_low
        .restoration()
        .expect("restoration summary present");
    assert!(
        summary_low.applied(),
        "expected q25 4:2:0 to be restored, got: {}",
        summary_low
    );
    assert_ne!(
        plain_low.pixels_u8().unwrap(),
        restored_low.pixels_u8().unwrap(),
        "restored q25 output should differ from plain decode"
    );

    // Passing None disables restoration on a cloned decoder.
    let disabled = dec_fast
        .clone()
        .restoration(None)
        .decode(&low_q, Unstoppable)
        .unwrap();
    assert!(disabled.restoration().is_none());
    assert_eq!(
        disabled.pixels_u8().unwrap(),
        plain_low.pixels_u8().unwrap()
    );

    // Near-pristine high-Q bypasses bit-identically.
    let high_q = encode_rgb_jpeg(64, 64, &rgb, 98.0, ChromaSubsampling::None);
    let plain_high = Decoder::new().decode(&high_q, Unstoppable).unwrap();
    let restored_high = dec_fast.decode(&high_q, Unstoppable).unwrap();
    let summary_high = restored_high
        .restoration()
        .expect("restoration summary present");
    assert!(
        !summary_high.applied(),
        "expected q98 4:4:4 to be bypassed, got: {}",
        summary_high
    );
    assert!(
        matches!(
            summary_high.status,
            Status::Unchanged(SkipReason::NearPristine | SkipReason::NotWorthIt { .. })
        ),
        "unexpected high-Q skip status: {:?}",
        summary_high.status
    );
    assert_eq!(
        plain_high.pixels_u8().unwrap(),
        restored_high.pixels_u8().unwrap(),
        "bypassed q98 output must be bit-identical to plain decode"
    );

    // Very low-Q Annex-K exercises the Knusperli deblocked source preparation path.
    let moz_enc = mozjpeg_rs::Encoder::new(mozjpeg_rs::Preset::BaselineFastest)
        .quality(6)
        .subsampling(mozjpeg_rs::Subsampling::S420);
    let very_low_q = moz_enc.encode_rgb(&rgb, 64, 64).expect("mozjpeg q6");
    let restored_q6 = dec_fast.decode(&very_low_q, Unstoppable).unwrap();
    assert!(restored_q6.restoration().unwrap().applied());

    // Strict additivity: fast() never triggers smart analysis offers even when
    // `smart-restoration` is compiled in.
    #[cfg(feature = "smart-restoration")]
    assert!(
        restored_low.analysis_offers().is_empty(),
        "Restoration::fast() must never silently run smart routing"
    );
}

#[test]
fn fast_restoration_intent_and_require_projection() {
    let rgb = make_test_rgb(64, 64);
    let jpeg = encode_rgb_jpeg(64, 64, &rgb, 25.0, ChromaSubsampling::Quarter);

    let conservative = Decoder::new()
        .restoration(Restoration::fast().intent(Intent::Conservative))
        .decode(&jpeg, Unstoppable)
        .unwrap();
    assert!(conservative.restoration().is_some());

    // Grayscale cannot run 3-component projection -> ConsistencyUnavailable when required.
    let gray_jpeg = encode_gray_jpeg(48, 48, 25.0);
    let gray_plain = Decoder::new()
        .with_output(PixelFormat::Gray)
        .decode(&gray_jpeg, Unstoppable)
        .unwrap();
    let gray_req = Decoder::new()
        .restoration(Restoration::fast().require_projection(true))
        .with_output(PixelFormat::Gray)
        .decode(&gray_jpeg, Unstoppable)
        .unwrap();
    let summary = gray_req.restoration().expect("summary present");
    assert_eq!(
        summary.status,
        Status::Unchanged(SkipReason::ConsistencyUnavailable(
            NotProjected::ChromaGeometry
        ))
    );
    assert_eq!(
        gray_req.pixels_u8().unwrap().len(),
        gray_plain.pixels_u8().unwrap().len()
    );
}

#[test]
fn fast_restoration_supports_u8_layouts_and_f32_targets() {
    let rgb = make_test_rgb(48, 40);
    let jpeg = encode_rgb_jpeg(48, 40, &rgb, 25.0, ChromaSubsampling::Quarter);

    let res_rgb = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(PixelFormat::Rgb)
        .decode(&jpeg, Unstoppable)
        .unwrap();
    let rgb_px = res_rgb.pixels_u8().unwrap();
    let npix = 48 * 40;

    let res_rgba = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(PixelFormat::Rgba)
        .decode(&jpeg, Unstoppable)
        .unwrap();
    let rgba_px = res_rgba.pixels_u8().unwrap();
    assert_eq!(rgba_px.len(), npix * 4);
    for i in 0..npix {
        assert_eq!(
            &rgba_px[i * 4..i * 4 + 4],
            &[rgb_px[i * 3], rgb_px[i * 3 + 1], rgb_px[i * 3 + 2], 255]
        );
    }

    let res_bgra = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(PixelFormat::Bgra)
        .decode(&jpeg, Unstoppable)
        .unwrap();
    let bgra_px = res_bgra.pixels_u8().unwrap();
    for i in 0..npix {
        assert_eq!(
            &bgra_px[i * 4..i * 4 + 4],
            &[rgb_px[i * 3 + 2], rgb_px[i * 3 + 1], rgb_px[i * 3], 255]
        );
    }

    let res_bgr = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(PixelFormat::Bgr)
        .decode(&jpeg, Unstoppable)
        .unwrap();
    let bgr_px = res_bgr.pixels_u8().unwrap();
    for i in 0..npix {
        assert_eq!(
            &bgr_px[i * 3..i * 3 + 3],
            &[rgb_px[i * 3 + 2], rgb_px[i * 3 + 1], rgb_px[i * 3]]
        );
    }

    let res_gray = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(PixelFormat::Gray)
        .decode(&jpeg, Unstoppable)
        .unwrap();
    assert_eq!(res_gray.pixels_u8().unwrap().len(), npix);

    let res_f32 = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(zenjpeg::decoder::Output::Pixels {
            format: None,
            target: OutputTarget::SrgbF32,
        })
        .decode(&jpeg, Unstoppable)
        .unwrap();
    assert!(res_f32.restoration().unwrap().applied());
    let f32_px = res_f32.pixels_f32().unwrap();
    assert_eq!(f32_px.len(), npix * 3);
    for (&u, &f) in rgb_px.iter().zip(f32_px.iter()) {
        let q = (f * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        assert_eq!(u, q);
    }

    let res_f32_gray = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(zenjpeg::decoder::Output::Pixels {
            format: Some(PixelFormat::Gray),
            target: OutputTarget::SrgbF32,
        })
        .decode(&jpeg, Unstoppable)
        .unwrap();
    assert_eq!(res_f32_gray.pixels_f32().unwrap().len(), npix);

    let res_linear = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(zenjpeg::decoder::Output::Pixels {
            format: None,
            target: OutputTarget::LinearF32,
        })
        .decode(&jpeg, Unstoppable)
        .unwrap();
    assert_eq!(res_linear.pixels_f32().unwrap().len(), npix * 3);

    // Unsupported pixel formats reject cleanly.
    let bad_f32 = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(zenjpeg::decoder::Output::Pixels {
            format: Some(PixelFormat::Rgba),
            target: OutputTarget::SrgbF32,
        })
        .decode(&jpeg, Unstoppable)
        .unwrap_err();
    assert!(matches!(
        bad_f32.kind(),
        ErrorKind::UnsupportedPixelFormat { .. }
    ));

    let bad_u8 = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(PixelFormat::RgbF32)
        .decode(&jpeg, Unstoppable)
        .unwrap_err();
    assert!(matches!(
        bad_u8.kind(),
        ErrorKind::UnsupportedPixelFormat { .. }
    ));
}

#[test]
fn fast_restoration_orientation_crop_and_pulse_parity() {
    let rgb = make_test_rgb(64, 48);
    let upright_jpeg = encode_rgb_jpeg(64, 48, &rgb, 25.0, ChromaSubsampling::Quarter);
    let oriented_jpeg = inject_exif_orientation(&upright_jpeg, 6); // Rotate90 CW -> 48x64

    let dec = Decoder::new().restoration(Restoration::fast());
    let oriented = dec.decode(&oriented_jpeg, Unstoppable).unwrap();
    assert_eq!(oriented.dimensions(), (48, 64));
    assert!(
        oriented
            .restoration()
            .expect("summary preserved across orientation")
            .applied()
    );

    // Plain decode_with_pulse (without restoration) still splits phases normally.
    let plain_pulse = CountingPulse::new(false);
    let plain_res = Decoder::new()
        .decode_with_pulse(&upright_jpeg, Some(&plain_pulse))
        .unwrap();
    assert!(plain_res.restoration().is_none());

    // decode_with_pulse forwards observer through both upright and oriented routes.
    let upright_pulse = CountingPulse::new(false);
    let upright_res = dec
        .decode_with_pulse(&upright_jpeg, Some(&upright_pulse))
        .unwrap();
    assert!(upright_res.restoration().unwrap().applied());
    assert!(upright_pulse.ticks.load(Ordering::Relaxed) > 0);

    let oriented_pulse = CountingPulse::new(false);
    let oriented_res = dec
        .decode_with_pulse(&oriented_jpeg, Some(&oriented_pulse))
        .unwrap();
    assert_eq!(
        oriented_res.pixels_u8().unwrap(),
        oriented.pixels_u8().unwrap()
    );
    assert!(oriented_pulse.ticks.load(Ordering::Relaxed) > 0);

    let cancel_pulse = CountingPulse::new(true);
    let cancelled = dec
        .decode_with_pulse(&oriented_jpeg, Some(&cancel_pulse))
        .unwrap_err();
    assert!(matches!(cancelled.kind(), ErrorKind::Cancelled(_)));

    let cropped = dec
        .clone()
        .crop(CropRegion::pixels(8, 12, 24, 32))
        .decode(&oriented_jpeg, Unstoppable)
        .unwrap();
    assert_eq!(cropped.dimensions(), (24, 32));
    let full_px = oriented.pixels_u8().unwrap();
    let crop_px = cropped.pixels_u8().unwrap();
    for y in 0..32usize {
        let src_start = ((12 + y) * 48 + 8) * 3;
        let dst_start = y * 24 * 3;
        assert_eq!(
            &crop_px[dst_start..dst_start + 24 * 3],
            &full_px[src_start..src_start + 24 * 3]
        );
    }

    // Direct upright crop (without EXIF transform).
    let upright_crop = dec
        .clone()
        .crop(CropRegion::pixels(8, 8, 24, 24))
        .decode(&upright_jpeg, Unstoppable)
        .unwrap();
    assert_eq!(upright_crop.dimensions(), (24, 24));
    assert!(upright_crop.restoration().unwrap().applied());
}

#[test]
fn fast_restoration_path_parity_decode_into_scanline_reader_and_pool() {
    let rgb = make_test_rgb(64, 48);
    let jpeg = encode_rgb_jpeg(64, 48, &rgb, 25.0, ChromaSubsampling::Quarter);
    let dec = Decoder::new().restoration(Restoration::fast());

    let expected_rgb = dec.decode(&jpeg, Unstoppable).unwrap();
    let expected_rgb_px = expected_rgb.pixels_u8().unwrap();

    // DecodeRequest + DecodePool (parallel & sequential) + explicit num_threads.
    let pool_par = DecodePool::new();
    let via_pool_par = dec.request(&jpeg).pool(&pool_par).decode().unwrap();
    assert_eq!(via_pool_par.pixels_u8().unwrap(), expected_rgb_px);

    let pool_seq = DecodePool::new().parallel_threshold(0);
    let via_pool_seq = dec.request(&jpeg).pool(&pool_seq).decode().unwrap();
    assert_eq!(via_pool_seq.pixels_u8().unwrap(), expected_rgb_px);

    let fixed_threads = dec
        .clone()
        .num_threads(2)
        .decode(&jpeg, Unstoppable)
        .unwrap();
    assert_eq!(fixed_threads.pixels_u8().unwrap(), expected_rgb_px);

    // decode_into RGB & BGRA
    let mut into_rgb = vec![0u8; 64 * 48 * 3];
    let n = dec
        .decode_into(&jpeg, PixelFormat::Rgb, &mut into_rgb, Unstoppable)
        .unwrap();
    assert_eq!(n, into_rgb.len());
    assert_eq!(into_rgb, expected_rgb_px);

    let expected_bgra = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(PixelFormat::Bgra)
        .decode(&jpeg, Unstoppable)
        .unwrap();
    let mut into_bgra = vec![0u8; 64 * 48 * 4];
    let n = dec
        .decode_into(&jpeg, PixelFormat::Bgra, &mut into_bgra, Unstoppable)
        .unwrap();
    assert_eq!(n, into_bgra.len());
    assert_eq!(into_bgra, expected_bgra.pixels_u8().unwrap());

    // scanline_reader (borrowed, including via DecodeRequest)
    let mut reader = dec
        .request(&jpeg)
        .pool(&pool_par)
        .scanline_reader()
        .unwrap();
    let mut scan_rgb = vec![0u8; 64 * 48 * 3];
    let mut rows = 0usize;
    while !reader.is_finished() {
        let rem = 48 - rows;
        let out = ImgRefMut::new(&mut scan_rgb[rows * 64 * 3..], 64 * 3, rem);
        rows += reader.read_rows_rgb8(out).unwrap();
    }
    assert_eq!(rows, 48);
    assert_eq!(scan_rgb, expected_rgb_px);

    // scanline_reader_cow (owned)
    let mut owned_reader = dec.scanline_reader_cow(Cow::Owned(jpeg.clone())).unwrap();
    let mut owned_rgb = vec![0u8; 64 * 48 * 3];
    let mut rows = 0usize;
    while !owned_reader.is_finished() {
        let rem = 48 - rows;
        let out = ImgRefMut::new(&mut owned_rgb[rows * 64 * 3..], 64 * 3, rem);
        rows += owned_reader.read_rows_rgb8(out).unwrap();
    }
    assert_eq!(rows, 48);
    assert_eq!(owned_rgb, expected_rgb_px);

    // Plain DecodeRequest::scanline_reader (without restoration) works and honors stop.
    let cancel = AtomicStop(AtomicBool::new(true));
    let plain_dec = Decoder::new();
    assert!(plain_dec.request(&jpeg).scanline_reader().is_ok());
    let plain_cancelled = plain_dec.request(&jpeg).stop(&cancel).scanline_reader();
    assert!(matches!(
        plain_cancelled.err().unwrap().kind(),
        ErrorKind::Cancelled(_)
    ));

    // Knusperli and oriented Boundary4Tap+f32 scanline_reader_cow remain unaffected.
    let knusp = Decoder::new().deblock(DeblockMode::Knusperli);
    assert!(knusp.scanline_reader(&jpeg).is_ok());
    assert!(knusp.scanline_reader_cow(Cow::Owned(jpeg.clone())).is_ok());
    let oriented_jpeg = inject_exif_orientation(&jpeg, 6);
    assert!(
        Decoder::new()
            .deblock(DeblockMode::Boundary4Tap)
            .with_output(zenjpeg::decoder::Output::Pixels {
                format: None,
                target: OutputTarget::SrgbF32
            })
            .scanline_reader_cow(Cow::Owned(oriented_jpeg))
            .is_ok()
    );
}

#[test]
fn fast_restoration_cmyk_limits_cancellation_and_validation() {
    let gray_jpeg = encode_gray_jpeg(48, 48, 25.0);
    let gray_res = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(PixelFormat::Gray)
        .decode(&gray_jpeg, Unstoppable)
        .unwrap();
    assert_eq!(gray_res.dimensions(), (48, 48));
    assert!(gray_res.restoration().is_some());

    // 4-component CMYK: returns ordinary decoded pixels with UnsupportedColorModel summary.
    let cmyk_jpeg = make_cmyk_jpeg(8, 8);
    let cmyk_rgb = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(PixelFormat::Rgb)
        .decode(&cmyk_jpeg, Unstoppable)
        .unwrap();
    assert_eq!(cmyk_rgb.dimensions(), (8, 8));
    assert_eq!(
        cmyk_rgb.restoration().expect("CMYK RGB summary").status,
        Status::Unchanged(SkipReason::UnsupportedColorModel)
    );

    let cmyk_raw = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(PixelFormat::Cmyk)
        .decode(&cmyk_jpeg, Unstoppable)
        .unwrap();
    assert_eq!(cmyk_raw.dimensions(), (8, 8));
    assert_eq!(cmyk_raw.pixels_u8().unwrap().len(), 8 * 8 * 4);
    assert_eq!(
        cmyk_raw.restoration().expect("CMYK raw summary").status,
        Status::Unchanged(SkipReason::UnsupportedColorModel)
    );

    let rgb = make_test_rgb(64, 64);
    let jpeg = encode_rgb_jpeg(64, 64, &rgb, 25.0, ChromaSubsampling::Quarter);

    // Order-independent config conflicts fail on decode, scanline_reader, and scanline_reader_cow.
    for bad_cfg in [
        Decoder::new()
            .restoration(Restoration::fast())
            .deblock(DeblockMode::Boundary4Tap),
        Decoder::new()
            .deblock(DeblockMode::Auto)
            .restoration(Restoration::fast()),
        Decoder::new().restoration(Restoration::fast()).with_output(
            zenjpeg::decoder::Output::Pixels {
                format: None,
                target: OutputTarget::SrgbF32Precise,
            },
        ),
        Decoder::new().restoration(Restoration::fast()).with_output(
            zenjpeg::decoder::Output::Pixels {
                format: None,
                target: zenjpeg::decoder::OutputTarget::SrgbF32Precise,
            },
        ),
    ] {
        assert!(matches!(
            bad_cfg.decode(&jpeg, Unstoppable).unwrap_err().kind(),
            ErrorKind::InvalidConfig(_)
        ));
        assert!(matches!(
            bad_cfg.scanline_reader(&jpeg).err().unwrap().kind(),
            ErrorKind::InvalidConfig(_)
        ));
        assert!(matches!(
            bad_cfg
                .scanline_reader_cow(Cow::Owned(jpeg.clone()))
                .err()
                .unwrap()
                .kind(),
            ErrorKind::InvalidConfig(_)
        ));
    }

    // Native16 output target and SOF3 lossless frames are rejected consistently.
    let native16_err = Decoder::new()
        .restoration(Restoration::fast())
        .with_output(zenjpeg::decoder::Output::Pixels {
            format: None,
            target: OutputTarget::Native16,
        })
        .decode(&jpeg, Unstoppable)
        .unwrap_err();
    assert!(matches!(
        native16_err.kind(),
        ErrorKind::UnsupportedFeature { .. }
    ));

    // Minimal SOF3 (lossless) header triggers native_frame refusal.
    let sof3 = [
        0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x0B, 8, 0, 8, 0, 8, 1, 1, 0x11, 0, 0xFF, 0xD9,
    ];
    let sof3_err = Decoder::new()
        .restoration(Restoration::fast())
        .decode(&sof3, Unstoppable)
        .unwrap_err();
    assert!(matches!(
        sof3_err.kind(),
        ErrorKind::UnsupportedFeature { .. }
    ));

    // Truncated scan body under Strict mode propagates source's typed decode error.
    let mut trunc_scan = jpeg.clone();
    trunc_scan.truncate(jpeg.len() - 40);
    let strict_err = Decoder::new()
        .strictness(zenjpeg::decoder::Strictness::Strict)
        .restoration(Restoration::fast())
        .decode(&trunc_scan, Unstoppable)
        .unwrap_err();
    assert!(
        matches!(
            strict_err.kind(),
            ErrorKind::TruncatedData { .. }
                | ErrorKind::InvalidJpegData { .. }
                | ErrorKind::DecodeError(_)
        ),
        "unexpected strict truncated scan error: {:?}",
        strict_err.kind()
    );

    // Pre-cancelled AND mid-run cancelled stop tokens return ErrorKind::Cancelled
    // (mid-run cancels inside zensr so map_restore_error maps RestoreError::Stopped).
    let cancel = AtomicStop(AtomicBool::new(true));
    let cancelled = Decoder::new()
        .restoration(Restoration::fast())
        .decode(&jpeg, &cancel)
        .unwrap_err();
    assert!(matches!(cancelled.kind(), ErrorKind::Cancelled(_)));

    struct CountingStop(std::sync::atomic::AtomicUsize, usize);
    impl Stop for CountingStop {
        fn check(&self) -> Result<(), StopReason> {
            let n = self.0.fetch_add(1, Ordering::Relaxed);
            if n >= self.1 {
                Err(StopReason::TimedOut)
            } else {
                Ok(())
            }
        }
    }
    let measure = CountingStop(std::sync::atomic::AtomicUsize::new(0), usize::MAX);
    let _ = Decoder::new()
        .restoration(Restoration::fast())
        .decode(&jpeg, &measure)
        .unwrap();
    let total_checks = measure.0.load(Ordering::Relaxed);
    assert!(total_checks > 3);
    let mid_cancel = CountingStop(
        std::sync::atomic::AtomicUsize::new(0),
        total_checks.saturating_sub(2),
    );
    let mid_err = Decoder::new()
        .restoration(Restoration::fast())
        .decode(&jpeg, &mid_cancel)
        .unwrap_err();
    assert!(matches!(
        mid_err.kind(),
        ErrorKind::Cancelled(StopReason::TimedOut)
    ));

    // max_pixels DoS limit preserves typed ErrorKind::ImageTooLarge.
    let too_large = Decoder::new()
        .restoration(Restoration::fast())
        .max_pixels(100)
        .decode(&jpeg, Unstoppable)
        .unwrap_err();
    assert!(matches!(too_large.kind(), ErrorKind::ImageTooLarge { .. }));

    // max_memory DoS limit triggers combined preflight ResourceLimitExceeded.
    let oom_limit = Decoder::new()
        .restoration(Restoration::fast())
        .max_memory(1024)
        .decode(&jpeg, Unstoppable)
        .unwrap_err();
    assert!(matches!(
        oom_limit.kind(),
        ErrorKind::ResourceLimitExceeded { .. }
    ));

    // Zero sentinels mean unlimited (must NOT reject).
    let unlimited = Decoder::new()
        .restoration(Restoration::fast())
        .max_pixels(0)
        .max_memory(0)
        .decode(&jpeg, Unstoppable)
        .unwrap();
    assert!(unlimited.restoration().unwrap().applied());

    // Non-JPEG input preserves typed ErrorKind::NotAJpegFile.
    let not_jpeg = Decoder::new()
        .restoration(Restoration::fast())
        .decode(b"not a jpeg", Unstoppable)
        .unwrap_err();
    assert!(matches!(not_jpeg.kind(), ErrorKind::NotAJpegFile));

    // Truncated JPEG header (mid-DQT segment) preserves typed ErrorKind::TruncatedData.
    let trunc = Decoder::new()
        .restoration(Restoration::fast())
        .decode(
            &[0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00, 16, 16],
            Unstoppable,
        )
        .unwrap_err();
    assert!(
        matches!(trunc.kind(), ErrorKind::TruncatedData { .. }),
        "expected TruncatedData, got {:?}",
        trunc.kind()
    );

    // SOI with no DQT preserves typed ErrorKind::InvalidJpegData.
    let no_dqt = Decoder::new()
        .restoration(Restoration::fast())
        .decode(&[0xFF, 0xD8], Unstoppable)
        .unwrap_err();
    assert!(matches!(no_dqt.kind(), ErrorKind::InvalidJpegData { .. }));

    // Debug formatting on DecodeConfig and DecodeResult works cleanly.
    let dbg_cfg = format!("{:?}", Decoder::new().restoration(Restoration::fast()));
    assert!(dbg_cfg.contains("restoration"));
    let dbg_res = format!("{:?}", unlimited);
    assert!(dbg_res.contains("has_restoration"));
}

#[cfg(feature = "smart-restoration")]
#[test]
fn smart_restoration_exposes_reuses_and_validates_zenanalyze_offers() {
    use zenjpeg::restoration::{
        AnalysisOfferRef, WindowOfferRef, smart_routing_request, smart_routing_windows,
    };

    let rgb = make_test_rgb(64, 64);
    let jpeg = encode_rgb_jpeg(64, 64, &rgb, 30.0, ChromaSubsampling::Quarter);

    let req = smart_routing_request();
    let windows = smart_routing_windows(64, 64);
    assert_eq!(windows.len(), 1);
    assert_eq!(
        (
            windows[0].x(),
            windows[0].y(),
            windows[0].width(),
            windows[0].height()
        ),
        (0, 0, 64, 64)
    );

    // 1. Fresh smart decode computes and exposes outbound WindowOffer.
    let smart_dec = Decoder::new().restoration(Restoration::smart());
    let mut smart = smart_dec.decode(&jpeg, Unstoppable).unwrap();
    assert!(smart.restoration().is_some());
    assert_eq!(smart.analysis_offers().len(), 1);
    let offer0 = &smart.analysis_offers()[0];
    assert_eq!(offer0.window(), windows[0]);
    assert!(offer0.offer().satisfies(&req));
    assert!(AnalysisOfferRef::from(offer0.offer()).satisfies_smart_routing());

    // Tuning .intent(Intent::Conservative) preserves smart routing.
    let smart_cons = Decoder::new()
        .restoration(Restoration::smart().intent(Intent::Conservative))
        .decode(&jpeg, Unstoppable)
        .unwrap();
    assert_eq!(smart_cons.analysis_offers().len(), 1);

    // 2. Borrowed window-offer reuse via DecodeRequest::analysis_offers:
    //    bit-identical pixels & summary, zero newly computed outbound offers.
    let refs = [WindowOfferRef::new(offer0.window(), offer0.offer())];
    let reused_windows = smart_dec
        .request(&jpeg)
        .analysis_offers(&refs)
        .stop(&Unstoppable)
        .decode()
        .unwrap();
    assert_eq!(
        reused_windows.pixels_u8().unwrap(),
        smart.pixels_u8().unwrap()
    );
    assert_eq!(
        reused_windows.restoration().unwrap().applied(),
        smart.restoration().unwrap().applied()
    );
    assert!(
        reused_windows.analysis_offers().is_empty(),
        "reused offers should not be re-emitted as newly computed"
    );

    // 3. Borrowed single-offer shorthand via DecodeRequest::analysis_offer:
    let reused_single = smart_dec
        .request(&jpeg)
        .analysis_offer(offer0.offer())
        .decode()
        .unwrap();
    assert_eq!(
        reused_single.pixels_u8().unwrap(),
        smart.pixels_u8().unwrap()
    );
    assert!(reused_single.analysis_offers().is_empty());

    // 4. Borrowed offers also work via DecodeRequest::scanline_reader():
    let mut reader = smart_dec
        .request(&jpeg)
        .analysis_offers(&refs)
        .scanline_reader()
        .unwrap();
    let mut scan_px = vec![0u8; 64 * 64 * 3];
    let mut rows = 0usize;
    while !reader.is_finished() {
        let out = ImgRefMut::new(&mut scan_px[rows * 64 * 3..], 64 * 3, 64 - rows);
        rows += reader.read_rows_rgb8(out).unwrap();
    }
    assert_eq!(scan_px, smart.pixels_u8().unwrap());
    drop(reader);

    // 5. Explicit refusal when passing non-empty offers without Restoration::smart().
    for dec in [
        Decoder::new(),
        Decoder::new().restoration(Restoration::fast()),
    ] {
        let err_single = dec
            .request(&jpeg)
            .analysis_offer(offer0.offer())
            .decode()
            .unwrap_err();
        assert!(matches!(err_single.kind(), ErrorKind::InvalidConfig(_)));

        let err_windows = dec
            .request(&jpeg)
            .analysis_offers(&refs)
            .decode()
            .unwrap_err();
        assert!(matches!(err_windows.kind(), ErrorKind::InvalidConfig(_)));

        let err_scan = dec
            .request(&jpeg)
            .analysis_offer(offer0.offer())
            .scanline_reader();
        assert!(matches!(
            err_scan.err().unwrap().kind(),
            ErrorKind::InvalidConfig(_)
        ));

        // Empty window slice is a harmless no-op.
        assert!(dec.request(&jpeg).analysis_offers(&[]).decode().is_ok());
    }

    // 6. take_analysis_offers moves offers out without cloning.
    let owned_offers = smart.take_analysis_offers();
    assert_eq!(owned_offers.len(), 1);
    assert!(smart.analysis_offers().is_empty());

    // 7. EXIF-oriented smart decode preserves offers and supports inbound reuse.
    let oriented_jpeg = inject_exif_orientation(&jpeg, 6);
    let oriented_smart = smart_dec.decode(&oriented_jpeg, Unstoppable).unwrap();
    assert_eq!(oriented_smart.dimensions(), (64, 64));
    assert_eq!(oriented_smart.analysis_offers().len(), 1);
    let o_ref = [oriented_smart.analysis_offers()[0].as_ref()];
    let oriented_reused = smart_dec
        .request(&oriented_jpeg)
        .analysis_offers(&o_ref)
        .decode()
        .unwrap();
    assert_eq!(
        oriented_reused.pixels_u8().unwrap(),
        oriented_smart.pixels_u8().unwrap()
    );
    assert!(oriented_reused.analysis_offers().is_empty());
}

#[cfg(feature = "zencodec")]
#[test]
fn zencodec_paths_honor_restoration_extras_and_estimates() {
    use zencodec::CodecErrorExt as _;
    use zencodec::decode::{DecodeJob as _, DecoderConfig as _, StreamingDecode as _};
    use zencodec::estimate::{ComputeEnvironment, ImageCharacteristics};
    use zenjpeg::JpegDecoderConfig;
    use zenjpeg::restoration::Summary;

    let rgb = make_test_rgb(64, 48);
    let jpeg = encode_rgb_jpeg(64, 48, &rgb, 25.0, ChromaSubsampling::Quarter);

    let expected = Decoder::new()
        .restoration(Restoration::fast())
        .decode(&jpeg, Unstoppable)
        .unwrap();
    let expected_px = expected.pixels_u8().unwrap();

    // 1. zencodec one-shot decode() + Summary extra
    let cfg = JpegDecoderConfig::new().with_restoration(Restoration::fast());
    let out = cfg.clone().decode(&jpeg).unwrap();
    let summary = out
        .extras::<Summary>()
        .expect("zencodec DecodeOutput should carry restoration Summary extra");
    assert!(summary.applied());

    let mut flat = Vec::with_capacity(expected_px.len());
    let view = out.pixels();
    for y in 0..view.height() {
        flat.extend_from_slice(view.row(y));
    }
    assert_eq!(flat, expected_px, "zencodec decode() mismatch");

    // 2. zencodec streaming_decoder() (u8 AND f32) and push_decoder() (u8 AND f32)
    let mut stream = cfg
        .clone()
        .job()
        .streaming_decoder(Cow::Borrowed(&jpeg), &[])
        .unwrap();
    let mut streamed = Vec::with_capacity(expected_px.len());
    while let Some((_y, batch)) = stream.next_batch().unwrap() {
        for r in 0..batch.height() {
            streamed.extend_from_slice(batch.row(r));
        }
    }
    assert_eq!(
        streamed, expected_px,
        "zencodec streaming_decoder() mismatch"
    );

    let mut stream_f32 = cfg
        .clone()
        .job()
        .streaming_decoder(
            Cow::Borrowed(&jpeg),
            &[zenpixels::PixelFormat::RGBF32_LINEAR],
        )
        .unwrap();
    let mut f32_rows = 0u32;
    while let Some((_y, batch)) = stream_f32.next_batch().unwrap() {
        f32_rows += batch.height();
    }
    assert_eq!(f32_rows, 48);

    // Also exercise plain streaming_decoder (no restoration) and push_decoder (u8 & f32).
    let mut plain_stream = JpegDecoderConfig::new()
        .job()
        .streaming_decoder(Cow::Borrowed(&jpeg), &[zenpixels::PixelFormat::RGB8_SRGB])
        .unwrap();
    while plain_stream.next_batch().unwrap().is_some() {}

    struct NullSink {
        width: u32,
        buf: Vec<u8>,
        format: Option<zenpixels::PixelFormat>,
    }
    impl NullSink {
        fn new() -> Self {
            Self {
                width: 0,
                buf: Vec::new(),
                format: None,
            }
        }
    }
    impl zencodec::decode::DecodeRowSink for NullSink {
        fn max_buffer_rows(&self) -> core::num::NonZeroU32 {
            core::num::NonZeroU32::new(u32::MAX).unwrap()
        }
        fn begin(
            &mut self,
            width: u32,
            height: u32,
            format: zenpixels::PixelFormat,
        ) -> Result<(), zencodec::decode::SinkError> {
            self.width = width;
            self.buf =
                vec![0u8; width as usize * height as usize * format.layout().bytes_per_pixel()];
            self.format = Some(format);
            Ok(())
        }
        fn provide_next_buffer(
            &mut self,
            strip: zencodec::decode::RowStrip,
            _format: &zenpixels::PixelFormat,
        ) -> Result<zenpixels::PixelViewMut<'_>, zencodec::decode::SinkError> {
            let format = self.format.as_ref().unwrap();
            let stride = self.width as usize * format.layout().bytes_per_pixel();
            let start = strip.y as usize * stride;
            let len = strip.height as usize * stride;
            zenpixels::PixelViewMut::new(
                &mut self.buf[start..start + len],
                strip.width,
                strip.height,
                stride,
                format,
            )
            .map_err(zencodec::decode::SinkError::from)
        }
        fn finish(&mut self) -> Result<(), zencodec::decode::SinkError> {
            Ok(())
        }
    }

    let mut sink_u8 = NullSink::new();
    cfg.clone()
        .job()
        .push_decoder(
            Cow::Borrowed(&jpeg),
            &mut sink_u8,
            &[zenpixels::PixelFormat::RGB8_SRGB],
        )
        .unwrap();
    assert_eq!(
        sink_u8.buf, expected_px,
        "zencodec push_decoder(u8) mismatch"
    );

    let mut sink_f32 = NullSink::new();
    cfg.clone()
        .job()
        .push_decoder(
            Cow::Borrowed(&jpeg),
            &mut sink_f32,
            &[zenpixels::PixelFormat::RGBF32_LINEAR],
        )
        .unwrap();
    assert_eq!(sink_f32.buf.len(), 64 * 48 * 3 * 4);

    let mut sink_plain_f32 = NullSink::new();
    JpegDecoderConfig::new()
        .job()
        .push_decoder(
            Cow::Borrowed(&jpeg),
            &mut sink_plain_f32,
            &[zenpixels::PixelFormat::RGBF32_LINEAR],
        )
        .unwrap();
    assert_eq!(sink_plain_f32.buf.len(), 64 * 48 * 3 * 4);

    let mut sink_deblock_f32 = NullSink::new();
    JpegDecoderConfig::new()
        .with_deblock(DeblockMode::Boundary4Tap)
        .job()
        .push_decoder(
            Cow::Borrowed(&jpeg),
            &mut sink_deblock_f32,
            &[zenpixels::PixelFormat::RGBF32_LINEAR],
        )
        .unwrap();
    assert_eq!(sink_deblock_f32.buf.len(), 64 * 48 * 3 * 4);

    // Also exercise sans-I/O incremental decoder with restoration (buffers and matches bit-identically).
    {
        use zencodec::advanced::{IncrementalDecode as _, Input};
        use zencodec::decode::Event;
        let mut inc = cfg
            .clone()
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[zenpixels::PixelFormat::RGB8_SRGB])
            .unwrap();
        let mut inc_sink = NullSink::new();
        let mut offset = 0usize;
        loop {
            let input =
                Input::new(offset as u64, &jpeg[offset..]).with_total_len(jpeg.len() as u64);
            let p = inc.step(input, &mut inc_sink, None).unwrap();
            offset += p.consumed;
            if matches!(p.event, Event::Done(_)) {
                break;
            }
        }
        assert_eq!(
            inc_sink.buf, expected_px,
            "zencodec incremental decoder mismatch"
        );
    }

    // 3. estimate_decode_resources reflects restoration overhead and threading
    let img = ImageCharacteristics::new(512, 512, zenpixels::PixelFormat::RGB8_SRGB);
    let env = ComputeEnvironment::default();
    let est_plain = JpegDecoderConfig::new().estimate_decode_resources(&img, &env);
    let est_restored = cfg.estimate_decode_resources(&img, &env);
    assert!(
        est_restored.peak_memory_bytes_est() > est_plain.peak_memory_bytes_est(),
        "restoration resource estimate must include engine working memory"
    );
    let mut serial_cfg = JpegDecoderConfig::new().with_restoration(Restoration::fast());
    *serial_cfg.inner_mut() = Decoder::new()
        .restoration(Restoration::fast())
        .num_threads(1);
    let est_serial = serial_cfg.estimate_decode_resources(&img, &env);
    assert!(est_serial.peak_memory_bytes_est() > est_plain.peak_memory_bytes_est());

    // 4. smart-restoration attaches both Summary and Vec<WindowOffer> extras
    #[cfg(feature = "smart-restoration")]
    {
        use zenjpeg::restoration::WindowOffer;
        let smart_out = JpegDecoderConfig::new()
            .with_restoration(Restoration::smart())
            .decode(&jpeg)
            .unwrap();
        assert!(smart_out.extras::<Summary>().is_some());
        let offers = smart_out
            .extras::<Vec<WindowOffer>>()
            .expect("zencodec smart decode should attach Vec<WindowOffer> extra");
        assert_eq!(offers.len(), 1);
    }

    // 5. controlled-decode refuses configured restoration cleanly
    #[cfg(feature = "controlled-decode")]
    {
        use zencodec::decode::ControlError;
        use zencodec::storage::StorageBudget;
        let res = cfg
            .clone()
            .job()
            .dyn_controlled_decoder(&[], StorageBudget::new(64 * 1024 * 1024, 1024));
        let err = res
            .err()
            .expect("controlled decode must reject restoration");
        assert!(
            err.to_string().contains("NotControlled")
                || format!("{err:?}").contains("NotControlled")
                || err.downcast_ref::<whereat::At<ControlError>>().is_some(),
            "expected NotControlled error, got: {err}"
        );
    }

    // 6. GainMapRender::ReconstructHdr refuses restoration explicitly across
    //    one-shot, streaming (u8 & f32), push (u8 & f32, before sink.begin),
    //    and incremental routes.
    {
        let hdr_mode = zencodec::gainmap::GainMapRender::ReconstructHdr {
            target_headroom: None,
        };
        let assert_hdr_rejected = |err: whereat::At<zencodec::CodecError>, route: &str| {
            assert!(
                err.error().unsupported_operation().is_some()
                    || err.to_string().contains("ReconstructHdr"),
                "expected unsupported ReconstructHdr error on {route}, got: {err}"
            );
        };

        assert_hdr_rejected(
            cfg.clone()
                .job()
                .with_gain_map_render(hdr_mode)
                .decoder(Cow::Borrowed(&jpeg), &[])
                .expect_err("decoder() must reject ReconstructHdr + restoration"),
            "decoder",
        );
        for pref in [
            &[][..],
            &[zenpixels::PixelFormat::RGB8_SRGB][..],
            &[zenpixels::PixelFormat::RGBF32_LINEAR][..],
        ] {
            assert_hdr_rejected(
                cfg.clone()
                    .job()
                    .with_gain_map_render(hdr_mode)
                    .streaming_decoder(Cow::Borrowed(&jpeg), pref)
                    .expect_err("streaming_decoder must reject ReconstructHdr + restoration"),
                "streaming_decoder",
            );
            let mut sink = NullSink::new();
            assert_hdr_rejected(
                cfg.clone()
                    .job()
                    .with_gain_map_render(hdr_mode)
                    .push_decoder(Cow::Borrowed(&jpeg), &mut sink, pref)
                    .expect_err("push_decoder must reject ReconstructHdr + restoration"),
                "push_decoder",
            );
            assert!(
                sink.format.is_none(),
                "push_decoder must refuse ReconstructHdr before sink.begin()"
            );
        }
        assert_hdr_rejected(
            cfg.clone()
                .job()
                .with_gain_map_render(hdr_mode)
                .into_incremental_decoder(&[zenpixels::PixelFormat::RGB8_SRGB])
                .expect_err("incremental decoder must reject ReconstructHdr + restoration"),
            "incremental",
        );
    }

    // 7. Buffered U8 zencodec streaming_decoder & push_decoder honor caller
    //    cancellation during construction and before sink.begin().
    {
        use std::sync::atomic::AtomicUsize;

        struct TimedOutStop;
        impl Stop for TimedOutStop {
            fn check(&self) -> Result<(), StopReason> {
                Err(StopReason::TimedOut)
            }
        }

        struct CancelAfterChecks(AtomicUsize);
        impl Stop for CancelAfterChecks {
            fn check(&self) -> Result<(), StopReason> {
                let mut cur = self.0.load(Ordering::Relaxed);
                loop {
                    if cur == 0 {
                        return Err(StopReason::TimedOut);
                    }
                    match self.0.compare_exchange_weak(
                        cur,
                        cur - 1,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => return Ok(()),
                        Err(next) => cur = next,
                    }
                }
            }
        }

        struct TrackingSink {
            inner: NullSink,
            begun: bool,
        }
        impl TrackingSink {
            fn new() -> Self {
                Self {
                    inner: NullSink::new(),
                    begun: false,
                }
            }
        }
        impl zencodec::decode::DecodeRowSink for TrackingSink {
            fn max_buffer_rows(&self) -> core::num::NonZeroU32 {
                self.inner.max_buffer_rows()
            }
            fn begin(
                &mut self,
                width: u32,
                height: u32,
                format: zenpixels::PixelFormat,
            ) -> Result<(), zencodec::decode::SinkError> {
                self.begun = true;
                self.inner.begin(width, height, format)
            }
            fn provide_next_buffer(
                &mut self,
                strip: zencodec::decode::RowStrip,
                format: &zenpixels::PixelFormat,
            ) -> Result<zenpixels::PixelViewMut<'_>, zencodec::decode::SinkError> {
                self.inner.provide_next_buffer(strip, format)
            }
            fn finish(&mut self) -> Result<(), zencodec::decode::SinkError> {
                self.inner.finish()
            }
        }

        let timed_out =
            || zencodec::how_far::SharedPulse::new(zencodec::how_far::StopOnly::new(TimedOutStop));

        // Pre-timed-out streaming_decoder rejects immediately (both Borrowed & Owned, RGB & Gray/plane-reads).
        for (data, pref) in [
            (
                Cow::Borrowed(jpeg.as_slice()),
                &[zenpixels::PixelFormat::RGB8_SRGB][..],
            ),
            (
                Cow::Owned(jpeg.clone()),
                &[zenpixels::PixelFormat::RGB8_SRGB][..],
            ),
            (
                Cow::Owned(jpeg.clone()),
                &[zenpixels::PixelFormat::GRAY8_SRGB][..],
            ),
        ] {
            let err = cfg
                .clone()
                .job()
                .with_pulse(timed_out())
                .streaming_decoder(data, pref)
                .expect_err("pre-timed-out streaming_decoder must fail during construction");
            assert_eq!(
                err.error().category(),
                zencodec::ErrorCategory::Stopped(StopReason::TimedOut),
                "expected exact StopReason::TimedOut, got: {err}"
            );
        }

        // Pre-timed-out AND mid-restoration-timed-out push_decoder reject BEFORE sink.begin().
        for (pulse, pref) in [
            (timed_out(), &[zenpixels::PixelFormat::RGB8_SRGB][..]),
            (
                zencodec::how_far::SharedPulse::new(zencodec::how_far::StopOnly::new(
                    CancelAfterChecks(AtomicUsize::new(2)),
                )),
                &[zenpixels::PixelFormat::RGB8_SRGB][..],
            ),
            (
                zencodec::how_far::SharedPulse::new(zencodec::how_far::StopOnly::new(
                    CancelAfterChecks(AtomicUsize::new(2)),
                )),
                &[zenpixels::PixelFormat::GRAY8_SRGB][..],
            ),
        ] {
            let mut sink = TrackingSink::new();
            let err = cfg
                .clone()
                .job()
                .with_pulse(pulse)
                .push_decoder(Cow::Borrowed(&jpeg), &mut sink, pref)
                .unwrap_err();
            assert_eq!(
                err.error().category(),
                zencodec::ErrorCategory::Stopped(StopReason::TimedOut),
                "expected exact StopReason::TimedOut push_decoder cancellation, got: {err}"
            );
            assert!(
                !sink.begun,
                "push_decoder must check cancellation before calling sink.begin()"
            );
        }
    }

    // 8. Incremental buffered fallback deducts retained input capacity from
    //    effective_max_memory (and still succeeds when max_memory is unlimited).
    {
        use zencodec::advanced::{IncrementalDecode as _, Input};
        use zencodec::decode::Event;

        let cap = jpeg.len() as u64 + 4096;
        let mut tight_inc = cfg
            .clone()
            .job()
            .with_limits(zencodec::ResourceLimits::none().with_max_memory(cap))
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[zenpixels::PixelFormat::RGB8_SRGB])
            .unwrap();
        let mut sink = NullSink::new();
        let input = Input::new(0, &jpeg).with_total_len(jpeg.len() as u64);
        let err = tight_inc
            .step(input, &mut sink, None)
            .expect_err("tight memory cap must reject retained input + restoration");
        assert!(
            !matches!(err, zencodec::decode::StepError::Cancelled(_)),
            "expected memory limit error, got: {err:?}"
        );

        let mut unlimited_cfg = JpegDecoderConfig::new().with_restoration(Restoration::fast());
        *unlimited_cfg.inner_mut() = Decoder::new()
            .restoration(Restoration::fast())
            .max_memory(0);
        let mut unl_inc = unlimited_cfg
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[zenpixels::PixelFormat::RGB8_SRGB])
            .unwrap();
        let mut unl_sink = NullSink::new();
        let mut off = 0usize;
        loop {
            let inp = Input::new(off as u64, &jpeg[off..]).with_total_len(jpeg.len() as u64);
            let p = unl_inc.step(inp, &mut unl_sink, None).unwrap();
            off += p.consumed;
            if matches!(p.event, Event::Done(_)) {
                break;
            }
        }
        assert_eq!(unl_sink.buf, expected_px);
    }
}

#[test]
fn fast_restoration_color_models_projection_and_subsampling_accounting() {
    let rgb = make_test_rgb(64, 64);

    // 1. RGB JPEG must NEVER claim YCbCr DCT projection (Blocking 1).
    let rgb_cfg = EncoderConfig::rgb(12.0).progressive(false);
    let mut rgb_enc = rgb_cfg
        .encode_from_bytes(64, 64, PixelLayout::Rgb8Srgb)
        .expect("rgb encoder");
    rgb_enc.push_packed(&rgb, Unstoppable).unwrap();
    let rgb_jpeg = rgb_enc.finish().unwrap();

    let rgb_req_proj = Decoder::new()
        .restoration(Restoration::fast().require_projection(true))
        .decode(&rgb_jpeg, Unstoppable)
        .unwrap();
    assert_eq!(
        rgb_req_proj.restoration().unwrap().status,
        Status::Unchanged(SkipReason::ConsistencyUnavailable(
            NotProjected::MissingCoefficients
        )),
        "RGB JPEG with require_projection(true) must refuse YCbCr projection"
    );
    let rgb_plain = Decoder::new().decode(&rgb_jpeg, Unstoppable).unwrap();
    assert_eq!(
        rgb_req_proj.pixels_u8().unwrap(),
        rgb_plain.pixels_u8().unwrap()
    );

    let rgb_opt_proj = Decoder::new()
        .restoration(Restoration::fast())
        .decode(&rgb_jpeg, Unstoppable)
        .unwrap();
    assert_eq!(
        rgb_opt_proj.restoration().unwrap().status,
        Status::Restored(Consistency::NotEnforced(NotProjected::MissingCoefficients)),
        "RGB JPEG without require_projection must not claim Projected"
    );

    // 1b. Very-low-Q (q=6, triggers Knusperli deblocking first) RGB JPEG with
    //     require_projection(true) falls back to `Unchanged` AND returns the
    //     plain (non-deblocked) RGB8 buffer bit-identically (Codex witness #1).
    let moz_q6_444 = mozjpeg_rs::Encoder::new(mozjpeg_rs::Preset::BaselineFastest)
        .quality(6)
        .subsampling(mozjpeg_rs::Subsampling::S444)
        .encode_rgb(&rgb, 64, 64)
        .expect("mozjpeg q6 4:4:4");
    // Convert JFIF APP0 -> Adobe APP14 transform=0 so decoder resolves ColorModel::Rgb
    // while preserving the Mozjpeg Q6 quantization tables (q <= 9.5 -> deblock_policy).
    let mut rgb_q6 = Vec::with_capacity(moz_q6_444.len());
    rgb_q6.extend_from_slice(&[0xFF, 0xD8]);
    rgb_q6.extend_from_slice(&[
        0xFF, 0xEE, 0x00, 0x0E, b'A', b'd', b'o', b'b', b'e', 0x00, 0x64, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ]);
    // Skip SOI + JFIF APP0 segment (0xFF 0xE0 <len_hi> <len_lo> ...)
    assert_eq!(&moz_q6_444[0..4], &[0xFF, 0xD8, 0xFF, 0xE0]);
    let app0_len = u16::from_be_bytes([moz_q6_444[4], moz_q6_444[5]]) as usize;
    rgb_q6.extend_from_slice(&moz_q6_444[4 + app0_len..]);

    let rgb_q6_plain = Decoder::new().decode(&rgb_q6, Unstoppable).unwrap();
    let rgb_q6_refused = Decoder::new()
        .restoration(Restoration::fast().require_projection(true))
        .decode(&rgb_q6, Unstoppable)
        .unwrap();
    let q6_summary = rgb_q6_refused.restoration().unwrap();
    assert_eq!(
        q6_summary.status,
        Status::Unchanged(SkipReason::ConsistencyUnavailable(
            NotProjected::MissingCoefficients
        ))
    );
    assert!(!q6_summary.report.deblocked);
    assert_eq!(
        rgb_q6_refused.pixels_u8().unwrap(),
        rgb_q6_plain.pixels_u8().unwrap(),
        "projection refusal after deblocked attempt must return plain RGB8 bit-identically"
    );

    // 2. XYB JPEG must NEVER claim YCbCr DCT projection (Blocking 1).
    let xyb_cfg = EncoderConfig::xyb(12.0, XybSubsampling::BQuarter).progressive(false);
    let mut xyb_enc = xyb_cfg
        .encode_from_bytes(64, 64, PixelLayout::Rgb8Srgb)
        .expect("xyb encoder");
    xyb_enc.push_packed(&rgb, Unstoppable).unwrap();
    let xyb_jpeg = xyb_enc.finish().unwrap();

    let xyb_req_proj = Decoder::new()
        .restoration(Restoration::fast().require_projection(true))
        .decode(&xyb_jpeg, Unstoppable)
        .unwrap();
    assert_ne!(
        xyb_req_proj.restoration().unwrap().status,
        Status::Restored(Consistency::Projected),
        "XYB JPEG must never claim YCbCr Projected"
    );
    assert!(
        !xyb_req_proj.restoration().unwrap().applied(),
        "XYB JPEG with require_projection(true) must remain Unchanged"
    );

    // 3. Asymmetric YCbCr (`ChromaLayout::Other`) refuses projection honestly.
    let asym_jpeg = make_asymmetric_ycbcr_jpeg();
    let asym_res = Decoder::new()
        .restoration(Restoration::fast().require_projection(true))
        .decode(&asym_jpeg, Unstoppable)
        .unwrap();
    assert_eq!(
        asym_res.restoration().unwrap().status,
        Status::Unchanged(SkipReason::ConsistencyUnavailable(
            NotProjected::MissingCoefficients
        ))
    );

    // 4. 4:2:2 and 4:4:0 subsampling exercise all `coeff_grid_bytes` arms.
    for sub in [
        ChromaSubsampling::HalfHorizontal,
        ChromaSubsampling::HalfVertical,
    ] {
        let sub_jpeg = encode_rgb_jpeg(64, 64, &rgb, 25.0, sub);
        let res = Decoder::new()
            .restoration(Restoration::fast())
            .decode(&sub_jpeg, Unstoppable)
            .unwrap();
        assert!(res.restoration().is_some());
    }

    // 5. CMYK (both raw and RGB) bypasses neural preflight under tight memory cap (Blocking 5).
    let cmyk_jpeg = make_cmyk_jpeg(8, 8);
    let cmyk_tight = Decoder::new()
        .restoration(Restoration::fast())
        .max_memory(8192)
        .with_output(PixelFormat::Rgb)
        .decode(&cmyk_jpeg, Unstoppable)
        .unwrap();
    assert_eq!(
        cmyk_tight.restoration().unwrap().status,
        Status::Unchanged(SkipReason::UnsupportedColorModel)
    );

    // 6. `estimate_memory_usage` includes restoration overhead and admits
    //    decoding at the exact estimated cap across small/odd dimensions and
    //    all standard subsampling layouts (Codex witness #2: 8×8, 17×8, 8×17).
    let plain_est = Decoder::new().estimate_memory_usage(256, 256);
    let rest_est = Decoder::new()
        .restoration(Restoration::fast())
        .estimate_memory_usage(256, 256);
    assert!(
        rest_est > plain_est,
        "estimate_memory_usage must include neural restoration peak ({rest_est} vs {plain_est})"
    );
    for (w, h) in [(8u32, 8u32), (17, 8), (8, 17)] {
        let px = make_test_rgb(w, h);
        for sub in [
            ChromaSubsampling::Quarter,
            ChromaSubsampling::HalfHorizontal,
            ChromaSubsampling::HalfVertical,
            ChromaSubsampling::None,
        ] {
            let small_jpeg = encode_rgb_jpeg(w, h, &px, 25.0, sub);
            let serial_dec = Decoder::new()
                .restoration(Restoration::fast())
                .num_threads(1);
            let cap = serial_dec.estimate_memory_usage(w, h) as u64;
            let ok = serial_dec
                .max_memory(cap)
                .decode(&small_jpeg, Unstoppable)
                .unwrap_or_else(|e| {
                    panic!(
                        "{w}x{h} {sub:?} failed at its own estimate_memory_usage cap ({cap}): {e}"
                    )
                });
            assert!(ok.restoration().is_some());
        }
    }
    // Non-unit 3×1 YCbCr (9 blocks/MCU = 1,152 bytes at 8×8) must also decode
    // cleanly at the exact `estimate_memory_usage(8, 8)` cap.
    {
        let non_unit = make_3x1_ycbcr_jpeg();
        let serial_dec = Decoder::new()
            .restoration(Restoration::fast())
            .num_threads(1);
        let cap = serial_dec.estimate_memory_usage(8, 8) as u64;
        let ok = serial_dec
            .max_memory(cap)
            .decode(&non_unit, Unstoppable)
            .unwrap_or_else(|e| {
                panic!("8x8 3x1 non-unit YCbCr failed at estimate_memory_usage cap ({cap}): {e}")
            });
        assert_eq!(
            ok.restoration().unwrap().status,
            Status::Restored(Consistency::Projected)
        );
    }
    // Explicit u64::MAX sentinel also runs cleanly (unlimited).
    let jpeg_low = encode_rgb_jpeg(64, 64, &rgb, 25.0, ChromaSubsampling::Quarter);
    let max_u64 = Decoder::new()
        .restoration(Restoration::fast())
        .max_memory(u64::MAX)
        .decode(&jpeg_low, Unstoppable)
        .unwrap();
    assert!(max_u64.restoration().unwrap().applied());
}

#[test]
fn fast_restoration_unchanged_outputs_and_scanline_admission_parity() {
    // 1. Unchanged/skipped saturated 64x64 Q98 4:2:0 must be 0-diff bit-identical
    //    to ordinary decode across Gray8 (decode + scanline_reader + scanline_reader_cow),
    //    SrgbF32 (RGB & Gray), and LinearF32 (RGB) (Blocking 5).
    let sat = make_saturated_rgb(64, 64);
    let q98_420 = encode_rgb_jpeg(64, 64, &sat, 98.0, ChromaSubsampling::Quarter);
    let dec = Decoder::new().restoration(Restoration::fast());

    let plain_gray = Decoder::new()
        .with_output(PixelFormat::Gray)
        .decode(&q98_420, Unstoppable)
        .unwrap();
    let skip_gray = dec
        .clone()
        .with_output(PixelFormat::Gray)
        .decode(&q98_420, Unstoppable)
        .unwrap();
    assert!(
        !skip_gray.restoration().unwrap().applied(),
        "expected Q98 4:2:0 to skip, got: {}",
        skip_gray.restoration().unwrap()
    );
    assert_eq!(
        skip_gray.pixels_u8().unwrap(),
        plain_gray.pixels_u8().unwrap(),
        "skipped Gray8 must match ordinary Y-plane decode bit-for-bit"
    );

    // Borrowed and owned scanline_reader Gray8 on skipped frame must also match Y-plane 0-diff!
    for mut reader in [
        dec.clone()
            .with_output(zenjpeg::decoder::Rows::Gray8)
            .scanline_reader(&q98_420)
            .unwrap(),
        dec.clone()
            .with_output(zenjpeg::decoder::Rows::Gray8)
            .scanline_reader_cow(Cow::Owned(q98_420.clone()))
            .unwrap(),
    ] {
        let mut scan_gray = vec![0u8; 64 * 64];
        let mut rows = 0usize;
        while !reader.is_finished() {
            let rem = 64 - rows;
            let out = ImgRefMut::new(&mut scan_gray[rows * 64..], 64, rem);
            rows += reader.read_rows_gray8(out).unwrap();
        }
        assert_eq!(
            scan_gray,
            plain_gray.pixels_u8().unwrap(),
            "skipped scanline_reader Gray8 must match ordinary Y-plane decode bit-for-bit"
        );
    }

    // Skipped f32 (SrgbF32 RGB, SrgbF32 Gray, LinearF32 RGB) must match ordinary float IDCT bit-for-bit!
    for (target, fmt) in [
        (OutputTarget::SrgbF32, PixelFormat::Rgb),
        (OutputTarget::SrgbF32, PixelFormat::Gray),
        (OutputTarget::LinearF32, PixelFormat::Rgb),
    ] {
        let plain = Decoder::new()
            .with_output(zenjpeg::decoder::Output::Pixels {
                format: Some(fmt),
                target,
            })
            .decode(&q98_420, Unstoppable)
            .unwrap();
        let skipped = dec
            .clone()
            .with_output(zenjpeg::decoder::Output::Pixels {
                format: Some(fmt),
                target,
            })
            .decode(&q98_420, Unstoppable)
            .unwrap();
        assert!(!skipped.restoration().unwrap().applied());
        assert_eq!(
            skipped.pixels_f32().unwrap(),
            plain.pixels_f32().unwrap(),
            "skipped {target:?}/{fmt:?} must match ordinary float decode bit-for-bit"
        );
    }

    // 2. Scanline admission consistency across borrowed and owned inputs (Blocking 3):
    //    Native16, f32 targets, and SOF3 lossless frames (with and without EXIF)
    //    are rejected consistently by decode(), scanline_reader(), and scanline_reader_cow().
    let rgb = make_test_rgb(64, 48);
    let jpeg = encode_rgb_jpeg(64, 48, &rgb, 25.0, ChromaSubsampling::Quarter);
    let oriented_jpeg = inject_exif_orientation(&jpeg, 6);

    for bad_target in [
        OutputTarget::Native16,
        OutputTarget::SrgbF32,
        OutputTarget::LinearF32,
    ] {
        let bad = Decoder::new().restoration(Restoration::fast()).with_output(
            zenjpeg::decoder::Output::Pixels {
                format: None,
                target: bad_target,
            },
        );
        for data in [&jpeg, &oriented_jpeg] {
            assert!(matches!(
                bad.scanline_reader(data).err().unwrap().kind(),
                ErrorKind::UnsupportedFeature { .. }
            ));
            assert!(matches!(
                bad.scanline_reader_cow(Cow::Owned(data.clone()))
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::UnsupportedFeature { .. }
            ));
        }
    }

    // SOF3 lossless JPEG (both upright and EXIF-oriented) rejected by all three entry points.
    let sof3 = vec![
        0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x0B, 8, 0, 8, 0, 8, 1, 1, 0x11, 0, 0xFF, 0xD9,
    ];
    let oriented_sof3 = inject_exif_orientation(&sof3, 6);
    for data in [&sof3, &oriented_sof3] {
        assert!(matches!(
            dec.decode(data, Unstoppable).unwrap_err().kind(),
            ErrorKind::UnsupportedFeature { .. }
        ));
        assert!(matches!(
            dec.scanline_reader(data).err().unwrap().kind(),
            ErrorKind::UnsupportedFeature { .. }
        ));
        assert!(matches!(
            dec.scanline_reader_cow(Cow::Owned(data.clone()))
                .err()
                .unwrap()
                .kind(),
            ErrorKind::UnsupportedFeature { .. }
        ));
    }

    // 3. Explicit num_threads(1) works through DecodeRequest with an idle DecodePool.
    let idle_pool = DecodePool::new();
    let serial_dec = Decoder::new()
        .restoration(Restoration::fast())
        .num_threads(1);
    let serial_res = serial_dec.request(&jpeg).pool(&idle_pool).decode().unwrap();
    assert!(serial_res.restoration().unwrap().applied());
    let mut serial_reader = serial_dec
        .request(&jpeg)
        .pool(&idle_pool)
        .scanline_reader()
        .unwrap();
    let mut serial_px = vec![0u8; 64 * 48 * 3];
    let mut rows = 0usize;
    while !serial_reader.is_finished() {
        let rem = 48 - rows;
        let out = ImgRefMut::new(&mut serial_px[rows * 64 * 3..], 64 * 3, rem);
        rows += serial_reader.read_rows_rgb8(out).unwrap();
    }
    assert_eq!(serial_px, serial_res.pixels_u8().unwrap());

    // Restored Gray8 scanline_reader also matches restored decode(Gray) bit-for-bit.
    let restored_gray = dec
        .clone()
        .with_output(PixelFormat::Gray)
        .decode(&jpeg, Unstoppable)
        .unwrap();
    let mut r_gray = dec
        .clone()
        .with_output(zenjpeg::decoder::Rows::Gray8)
        .scanline_reader(&jpeg)
        .unwrap();
    let mut scan_r_gray = vec![0u8; 64 * 48];
    let mut rows = 0usize;
    while !r_gray.is_finished() {
        let rem = 48 - rows;
        let out = ImgRefMut::new(&mut scan_r_gray[rows * 64..], 64, rem);
        rows += r_gray.read_rows_gray8(out).unwrap();
    }
    assert_eq!(scan_r_gray, restored_gray.pixels_u8().unwrap());
}
