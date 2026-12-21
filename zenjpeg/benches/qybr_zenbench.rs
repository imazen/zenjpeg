//! End-to-end encode, decode, and color-kernel benchmark comparing QYbr against XYB and YCbCr.
//!
//! Run (AVX-512 on Zen 4, never with `-C target-cpu=native`):
//! ```bash
//! cargo bench -p zenjpeg --bench qybr_zenbench --features "parallel,__dev"
//! ```
//! Force AVX2 V3 using the identical binary:
//! ```bash
//! ZENJPEG_FORCE_AVX2=1 cargo bench -p zenjpeg --bench qybr_zenbench --features "parallel,__dev"
//! ```
//! Optional real photo fixture (recommended for realistic entropy density):
//! ```bash
//! ZENJPEG_BENCH_PNG=/path/to/photo_1920x1080.png cargo bench -p zenjpeg --bench qybr_zenbench --features "parallel,__dev"
//! ```

#[cfg(target_arch = "x86_64")]
use archmage::SimdToken;
use enough::Unstoppable;
use std::path::Path;
use zenbench::prelude::*;
use zenjpeg::decoder::Decoder;
use zenjpeg::encoder::{
    ChromaSubsampling, EncoderConfig, PixelLayout, QYbrSubsampling, XybSubsampling,
};

#[cfg(feature = "parallel")]
use zenjpeg::encoder::ParallelEncoding;

fn load_png_rgb(path: &Path) -> Option<(Vec<u8>, u32, u32)> {
    let file = std::fs::File::open(path).ok()?;
    let dec = png::Decoder::new(std::io::BufReader::new(file));
    let mut reader = dec.read_info().ok()?;
    let mut buf = vec![0u8; reader.output_buffer_size()?];
    let info = reader.next_frame(&mut buf).ok()?;
    let rgb = match info.color_type {
        png::ColorType::Rgb => buf[..info.buffer_size()].to_vec(),
        png::ColorType::Rgba => {
            let src = &buf[..info.buffer_size()];
            let mut rgb = Vec::with_capacity((info.width * info.height * 3) as usize);
            for c in src.as_chunks::<4>().0 {
                rgb.extend_from_slice(&c[..3]);
            }
            rgb
        }
        _ => return None,
    };
    Some((rgb, info.width, info.height))
}

/// Realistic multi-frequency photographic-like fallback (smooth gradients + fine texture)
/// so entropy density resembles natural photos when `ZENJPEG_BENCH_PNG` is unset.
fn synthetic_photo(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    let mut s = 0x1234_5678u32;
    for y in 0..h {
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let fx = x as f32 / w as f32;
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let grain = (((s >> 24) as i32 - 128) as f32) * 0.08;
            let wave1 = (fx * 11.0 + fy * 7.0).sin() * 48.0;
            let wave2 = (fx * 37.0 - fy * 29.0).cos() * 20.0;
            let base = 128.0 + (fy - 0.5) * 90.0 + wave1 + wave2 + grain;
            let r = (base + (fx * 5.0).cos() * 42.0).clamp(0.0, 255.0) as u8;
            let g = (base + (fy * 6.0).sin() * 28.0).clamp(0.0, 255.0) as u8;
            let b = (base - (fx * 4.0 + fy * 3.0).sin() * 46.0).clamp(0.0, 255.0) as u8;
            let i = (y * w + x) * 3;
            rgb[i] = r;
            rgb[i + 1] = g;
            rgb[i + 2] = b;
        }
    }
    rgb
}

fn configure_simd_tier() -> &'static str {
    #[cfg(all(target_arch = "x86_64", feature = "__dev"))]
    {
        if std::env::var("ZENJPEG_FORCE_AVX2").as_deref() == Ok("1") {
            let _ = archmage::X64V4xToken::dangerously_disable_token_process_wide(true);
            let _ = archmage::X64V4Token::dangerously_disable_token_process_wide(true);
            return "AVX2 (V3, V4/V4x disabled)";
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if archmage::X64V4xToken::summon().is_some() {
            "AVX-512 V4x"
        } else if archmage::X64V4Token::summon().is_some() {
            "AVX-512 V4"
        } else if archmage::X64V3Token::summon().is_some() {
            "AVX2 V3"
        } else {
            "scalar"
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        "NEON"
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "portable"
    }
}

fn bench_qybr(suite: &mut Suite) {
    let tier = configure_simd_tier();
    let (rgb_vec, w, h, src_label) = match std::env::var("ZENJPEG_BENCH_PNG") {
        Ok(p) => match load_png_rgb(Path::new(&p)) {
            Some((v, w, h)) => (v, w, h, format!("{p} ({w}x{h})")),
            None => (
                synthetic_photo(1920, 1080),
                1920,
                1080,
                "synthetic_photo (1920x1080)".to_string(),
            ),
        },
        Err(_) => (
            synthetic_photo(1920, 1080),
            1920,
            1080,
            "synthetic_photo (1920x1080)".to_string(),
        ),
    };
    let pixels = (w as u64) * (h as u64);
    let rgb: &'static [u8] = Box::leak(rgb_vec.into_boxed_slice());

    let enc = |cfg: EncoderConfig| -> &'static [u8] {
        Box::leak(
            cfg.encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                .expect("encode fixture")
                .into_boxed_slice(),
        )
    };

    // Pre-encoded Q85 fixtures (progressive and baseline+DRI) for decode benchmarks
    let ycc420_p = enc(EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter));
    let xyb_bq_p = enc(EncoderConfig::xyb(85.0, XybSubsampling::BQuarter));
    let qybr_bq_p = enc(EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter));
    let ycc444_p = enc(EncoderConfig::ycbcr(85.0, ChromaSubsampling::None));
    let xyb_f_p = enc(EncoderConfig::xyb(85.0, XybSubsampling::Full));
    let qybr_f_p = enc(EncoderConfig::qybr(85.0, QYbrSubsampling::Full));

    let ycc420_b = enc(EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
        .progressive(false)
        .restart_mcu_rows(4));
    let xyb_bq_b = enc(EncoderConfig::xyb(85.0, XybSubsampling::BQuarter)
        .progressive(false)
        .restart_mcu_rows(4));
    let qybr_bq_b = enc(EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
        .progressive(false)
        .restart_mcu_rows(4));
    let ycc444_b = enc(EncoderConfig::ycbcr(85.0, ChromaSubsampling::None)
        .progressive(false)
        .restart_mcu_rows(4));
    let xyb_f_b = enc(EncoderConfig::xyb(85.0, XybSubsampling::Full)
        .progressive(false)
        .restart_mcu_rows(4));
    let qybr_f_b = enc(EncoderConfig::qybr(85.0, QYbrSubsampling::Full)
        .progressive(false)
        .restart_mcu_rows(4));

    eprintln!("[qybr_zenbench] tier={tier} image={src_label}");
    eprintln!(
        "[qybr_zenbench] Q85 prog bytes: ycc420={} xyb_bq={} qybr_bq={} | ycc444={} xyb_full={} qybr_full={}",
        ycc420_p.len(),
        xyb_bq_p.len(),
        qybr_bq_p.len(),
        ycc444_p.len(),
        xyb_f_p.len(),
        qybr_f_p.len()
    );
    eprintln!(
        "[qybr_zenbench] Q85 base bytes: ycc420={} xyb_bq={} qybr_bq={} | ycc444={} xyb_full={} qybr_full={}",
        ycc420_b.len(),
        xyb_bq_b.len(),
        qybr_bq_b.len(),
        ycc444_b.len(),
        xyb_f_b.len(),
        qybr_f_b.len()
    );

    // 1. Encode 1T Progressive
    suite.group("encode_q85_prog_1t", |g| {
        g.throughput(Throughput::Elements(pixels));
        g.bench("ycbcr_420", move |b| {
            b.iter(|| {
                EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
                    .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap()
            })
        });
        g.bench("xyb_bquarter", move |b| {
            b.iter(|| {
                EncoderConfig::xyb(85.0, XybSubsampling::BQuarter)
                    .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap()
            })
        });
        g.bench("qybr_byquarter", move |b| {
            b.iter(|| {
                EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
                    .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap()
            })
        });
        g.bench("ycbcr_444", move |b| {
            b.iter(|| {
                EncoderConfig::ycbcr(85.0, ChromaSubsampling::None)
                    .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap()
            })
        });
        g.bench("xyb_full", move |b| {
            b.iter(|| {
                EncoderConfig::xyb(85.0, XybSubsampling::Full)
                    .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap()
            })
        });
        g.bench("qybr_full", move |b| {
            b.iter(|| {
                EncoderConfig::qybr(85.0, QYbrSubsampling::Full)
                    .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap()
            })
        });
    });

    // 2. Encode 1T Baseline
    suite.group("encode_q85_base_1t", |g| {
        g.throughput(Throughput::Elements(pixels));
        g.bench("ycbcr_420", move |b| {
            b.iter(|| {
                EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
                    .progressive(false)
                    .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap()
            })
        });
        g.bench("xyb_bquarter", move |b| {
            b.iter(|| {
                EncoderConfig::xyb(85.0, XybSubsampling::BQuarter)
                    .progressive(false)
                    .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap()
            })
        });
        g.bench("qybr_byquarter", move |b| {
            b.iter(|| {
                EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
                    .progressive(false)
                    .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap()
            })
        });
        g.bench("ycbcr_444", move |b| {
            b.iter(|| {
                EncoderConfig::ycbcr(85.0, ChromaSubsampling::None)
                    .progressive(false)
                    .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap()
            })
        });
        g.bench("xyb_full", move |b| {
            b.iter(|| {
                EncoderConfig::xyb(85.0, XybSubsampling::Full)
                    .progressive(false)
                    .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap()
            })
        });
        g.bench("qybr_full", move |b| {
            b.iter(|| {
                EncoderConfig::qybr(85.0, QYbrSubsampling::Full)
                    .progressive(false)
                    .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                    .unwrap()
            })
        });
    });

    // 3. Encode MT (parallel) Progressive + Baseline
    #[cfg(feature = "parallel")]
    {
        suite.group("encode_q85_prog_mt", |g| {
            g.throughput(Throughput::Elements(pixels));
            g.bench("ycbcr_420", move |b| {
                b.iter(|| {
                    EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
                        .parallel(ParallelEncoding::Auto)
                        .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                        .unwrap()
                })
            });
            g.bench("xyb_bquarter", move |b| {
                b.iter(|| {
                    EncoderConfig::xyb(85.0, XybSubsampling::BQuarter)
                        .parallel(ParallelEncoding::Auto)
                        .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                        .unwrap()
                })
            });
            g.bench("qybr_byquarter", move |b| {
                b.iter(|| {
                    EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
                        .parallel(ParallelEncoding::Auto)
                        .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                        .unwrap()
                })
            });
            g.bench("ycbcr_444", move |b| {
                b.iter(|| {
                    EncoderConfig::ycbcr(85.0, ChromaSubsampling::None)
                        .parallel(ParallelEncoding::Auto)
                        .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                        .unwrap()
                })
            });
            g.bench("xyb_full", move |b| {
                b.iter(|| {
                    EncoderConfig::xyb(85.0, XybSubsampling::Full)
                        .parallel(ParallelEncoding::Auto)
                        .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                        .unwrap()
                })
            });
            g.bench("qybr_full", move |b| {
                b.iter(|| {
                    EncoderConfig::qybr(85.0, QYbrSubsampling::Full)
                        .parallel(ParallelEncoding::Auto)
                        .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                        .unwrap()
                })
            });
        });

        suite.group("encode_q85_base_mt", |g| {
            g.throughput(Throughput::Elements(pixels));
            g.bench("ycbcr_420", move |b| {
                b.iter(|| {
                    EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
                        .progressive(false)
                        .parallel(ParallelEncoding::Auto)
                        .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                        .unwrap()
                })
            });
            g.bench("xyb_bquarter", move |b| {
                b.iter(|| {
                    EncoderConfig::xyb(85.0, XybSubsampling::BQuarter)
                        .progressive(false)
                        .parallel(ParallelEncoding::Auto)
                        .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                        .unwrap()
                })
            });
            g.bench("qybr_byquarter", move |b| {
                b.iter(|| {
                    EncoderConfig::qybr(85.0, QYbrSubsampling::ByQuarter)
                        .progressive(false)
                        .parallel(ParallelEncoding::Auto)
                        .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                        .unwrap()
                })
            });
            g.bench("ycbcr_444", move |b| {
                b.iter(|| {
                    EncoderConfig::ycbcr(85.0, ChromaSubsampling::None)
                        .progressive(false)
                        .parallel(ParallelEncoding::Auto)
                        .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                        .unwrap()
                })
            });
            g.bench("xyb_full", move |b| {
                b.iter(|| {
                    EncoderConfig::xyb(85.0, XybSubsampling::Full)
                        .progressive(false)
                        .parallel(ParallelEncoding::Auto)
                        .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                        .unwrap()
                })
            });
            g.bench("qybr_full", move |b| {
                b.iter(|| {
                    EncoderConfig::qybr(85.0, QYbrSubsampling::Full)
                        .progressive(false)
                        .parallel(ParallelEncoding::Auto)
                        .encode_bytes(rgb, w, h, PixelLayout::Rgb8Srgb)
                        .unwrap()
                })
            });
        });
    }

    // 4. Decode 1T Progressive
    suite.group("decode_q85_prog_1t", |g| {
        g.throughput(Throughput::Elements(pixels));
        g.bench("ycbcr_420", move |b| {
            b.iter(|| {
                Decoder::new()
                    .num_threads(1)
                    .decode(ycc420_p, Unstoppable)
                    .unwrap()
            })
        });
        g.bench("xyb_bquarter", move |b| {
            b.iter(|| {
                Decoder::new()
                    .num_threads(1)
                    .decode(xyb_bq_p, Unstoppable)
                    .unwrap()
            })
        });
        g.bench("qybr_byquarter", move |b| {
            b.iter(|| {
                Decoder::new()
                    .num_threads(1)
                    .decode(qybr_bq_p, Unstoppable)
                    .unwrap()
            })
        });
        g.bench("ycbcr_444", move |b| {
            b.iter(|| {
                Decoder::new()
                    .num_threads(1)
                    .decode(ycc444_p, Unstoppable)
                    .unwrap()
            })
        });
        g.bench("xyb_full", move |b| {
            b.iter(|| {
                Decoder::new()
                    .num_threads(1)
                    .decode(xyb_f_p, Unstoppable)
                    .unwrap()
            })
        });
        g.bench("qybr_full", move |b| {
            b.iter(|| {
                Decoder::new()
                    .num_threads(1)
                    .decode(qybr_f_p, Unstoppable)
                    .unwrap()
            })
        });
    });

    // 5. Decode 1T Baseline (DRI)
    suite.group("decode_q85_base_dri_1t", |g| {
        g.throughput(Throughput::Elements(pixels));
        g.bench("ycbcr_420", move |b| {
            b.iter(|| {
                Decoder::new()
                    .num_threads(1)
                    .decode(ycc420_b, Unstoppable)
                    .unwrap()
            })
        });
        g.bench("xyb_bquarter", move |b| {
            b.iter(|| {
                Decoder::new()
                    .num_threads(1)
                    .decode(xyb_bq_b, Unstoppable)
                    .unwrap()
            })
        });
        g.bench("qybr_byquarter", move |b| {
            b.iter(|| {
                Decoder::new()
                    .num_threads(1)
                    .decode(qybr_bq_b, Unstoppable)
                    .unwrap()
            })
        });
        g.bench("ycbcr_444", move |b| {
            b.iter(|| {
                Decoder::new()
                    .num_threads(1)
                    .decode(ycc444_b, Unstoppable)
                    .unwrap()
            })
        });
        g.bench("xyb_full", move |b| {
            b.iter(|| {
                Decoder::new()
                    .num_threads(1)
                    .decode(xyb_f_b, Unstoppable)
                    .unwrap()
            })
        });
        g.bench("qybr_full", move |b| {
            b.iter(|| {
                Decoder::new()
                    .num_threads(1)
                    .decode(qybr_f_b, Unstoppable)
                    .unwrap()
            })
        });
    });

    // 6. Decode MT (parallel) Progressive + Baseline DRI (fused_parallel)
    #[cfg(feature = "parallel")]
    {
        suite.group("decode_q85_prog_mt", |g| {
            g.throughput(Throughput::Elements(pixels));
            g.bench("ycbcr_420", move |b| {
                b.iter(|| Decoder::new().decode(ycc420_p, Unstoppable).unwrap())
            });
            g.bench("xyb_bquarter", move |b| {
                b.iter(|| Decoder::new().decode(xyb_bq_p, Unstoppable).unwrap())
            });
            g.bench("qybr_byquarter", move |b| {
                b.iter(|| Decoder::new().decode(qybr_bq_p, Unstoppable).unwrap())
            });
            g.bench("ycbcr_444", move |b| {
                b.iter(|| Decoder::new().decode(ycc444_p, Unstoppable).unwrap())
            });
            g.bench("xyb_full", move |b| {
                b.iter(|| Decoder::new().decode(xyb_f_p, Unstoppable).unwrap())
            });
            g.bench("qybr_full", move |b| {
                b.iter(|| Decoder::new().decode(qybr_f_p, Unstoppable).unwrap())
            });
        });

        suite.group("decode_q85_base_dri_mt", |g| {
            g.throughput(Throughput::Elements(pixels));
            g.bench("ycbcr_420", move |b| {
                b.iter(|| Decoder::new().decode(ycc420_b, Unstoppable).unwrap())
            });
            g.bench("xyb_bquarter", move |b| {
                b.iter(|| Decoder::new().decode(xyb_bq_b, Unstoppable).unwrap())
            });
            g.bench("qybr_byquarter", move |b| {
                b.iter(|| Decoder::new().decode(qybr_bq_b, Unstoppable).unwrap())
            });
            g.bench("ycbcr_444", move |b| {
                b.iter(|| Decoder::new().decode(ycc444_b, Unstoppable).unwrap())
            });
            g.bench("xyb_full", move |b| {
                b.iter(|| Decoder::new().decode(xyb_f_b, Unstoppable).unwrap())
            });
            g.bench("qybr_full", move |b| {
                b.iter(|| Decoder::new().decode(qybr_f_b, Unstoppable).unwrap())
            });
        });
    }
}

zenbench::main!(bench_qybr);
