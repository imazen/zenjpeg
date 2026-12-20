//! Decode peak-memory probe — one decode per process, report measured peak RSS (VmHWM).
//!
//! The DECODE counterpart to `mem_probe_encode.rs`. Built to answer a specific
//! question from the #187 coefficient-centric unification: the strip path
//! retains `DecodedCoefficients` (`Vec<i16>`, ~2 bytes/sample) where the older
//! buffered path retained packed RGB (`Vec<u8>`, 3 bytes/px). For 4:4:4 that is
//! ~6 bytes/px vs 3 — so the unification could plausibly *raise* peak memory.
//! This measures it instead of reasoning about it.
//!
//!   cargo build -p zenjpeg --release --example mem_probe_decode
//!   ./target/release/examples/mem_probe_decode gen /tmp/x.jpg 4096 4096 444 prog
//!   ./target/release/examples/mem_probe_decode /tmp/x.jpg scanline
//!   heaptrack ./target/release/examples/mem_probe_decode /tmp/x.jpg scanline
//!
//! One decode per process — VmHWM is a per-process high-water mark, so the JPEG
//! must come from a cheap file read, never an in-process encode (whose own peak
//! would pollute VmHWM above the decode peak). That is why `gen` is a separate
//! mode you invoke as its own process.
//!
//! `scanline` consumes rows into a small reusable batch buffer and discards
//! them, so the probe's own footprint stays ~one batch and the reported marginal
//! is dominated by what the DECODER retains internally. `full` uses `decode()`,
//! which materializes the whole image, so its marginal includes that output.
//! `into-rgba [threads]` allocates and touches the caller's RGBA buffer
//! *before* the baseline RSS sample and then calls
//! `decode_into(PixelFormat::Rgba)`, so its marginal is the decoder's own
//! working set without the output. Build with `--features parallel`, generate
//! with `dri` and pass threads 0 to measure the fused path.
//!
//! `full-f32` and `scanline-f32` checksum every linear RGB sample as bits.
//! The latter also checks alpha and consumes a reusable 16-row RGBA batch.
//!
//! `estimate width height` prints the serial layout models separately, in
//! KiB (typical, upper). The row model covers RGB8 only.
//!
//! Decode TSV row:
//!   mode  file_bytes  w  h  pixels  pre_rss_kb  vmhwm_kb  marginal_kb  bytes_per_px  checksum

use enough::Unstoppable;
use std::hint::black_box;
use zenjpeg::decode::Decoder;
use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout, XybSubsampling};

/// A `/proc/self/status` field in KiB (e.g. `VmRSS:`, `VmHWM:`).
fn status_kb(field: &str) -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(field))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
        })
        .unwrap_or(0)
}

/// Block-banded RGB with a high-frequency ramp — realistic coefficient spread,
/// not a gradient (gradients quantize to degenerate 0/±1 coefficients).
fn test_image(w: usize, h: usize) -> Vec<u8> {
    let mut d = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            d[i] = if (y / 8) % 2 == 0 { 255 } else { 0 };
            d[i + 1] = ((x * 3 + y * 7) % 200) as u8;
            d[i + 2] = ((x * 5 + y * 11) % 240) as u8;
        }
    }
    d
}

fn gen_jpeg(args: &[String]) {
    if args.len() < 7 {
        eprintln!(
            "usage: mem_probe_decode gen <out.jpg> <w> <h> <444|422|420|440|xyb> <prog|base> [dri]"
        );
        std::process::exit(2);
    }
    let out_path = &args[2];
    let w: u32 = args[3].parse().expect("w");
    let h: u32 = args[4].parse().expect("h");
    // `xyb`: an XYB encode (B at quarter resolution), which decodes through
    // the per-component path rather than a single-pass or fast integer one.
    let xyb = args[5] == "xyb";
    let sub = match args[5].as_str() {
        "444" | "xyb" => ChromaSubsampling::None,
        "422" => ChromaSubsampling::HalfHorizontal,
        "420" => ChromaSubsampling::Quarter,
        "440" => ChromaSubsampling::HalfVertical,
        other => panic!("subsamp must be 444|422|420|440|xyb, got {other}"),
    };
    let progressive = match args[6].as_str() {
        "prog" => true,
        "base" => false,
        other => panic!("mode must be prog|base, got {other}"),
    };
    // `dri`: a restart marker every MCU row, which the fused parallel decode
    // and the wave-parallel scanline reader need.
    let dri = args.get(7).map(String::as_str) == Some("dri");

    let px = test_image(w as usize, h as usize);
    let config = if xyb {
        EncoderConfig::xyb(85.0, XybSubsampling::BQuarter)
    } else {
        EncoderConfig::ycbcr(85.0, sub)
    };
    let mut enc = config
        .progressive(progressive)
        .restart_mcu_rows(if dri { 1 } else { 0 })
        .encode_from_bytes(w, h, PixelLayout::Rgb8Srgb)
        .expect("encoder setup");
    enc.push_packed(&px, Unstoppable).expect("push");
    let jpeg = enc.finish().expect("encode");
    std::fs::write(out_path, &jpeg).expect("write jpeg");
    println!("wrote {out_path} ({} bytes) {w}x{h}", jpeg.len());
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 2 {
        eprintln!(
            "usage: mem_probe_decode <in.jpg> <scanline|full|scanline-f32|full-f32|into-rgba [threads]>"
        );
        eprintln!(
            "       mem_probe_decode gen <out.jpg> <w> <h> <444|422|420|440|xyb> <prog|base> [dri]"
        );
        eprintln!("       mem_probe_decode estimate <w> <h>");
        std::process::exit(2);
    }
    if a[1] == "estimate" {
        use zenjpeg::decode::PixelFormat;
        use zenjpeg::heuristics::{estimate_decode, estimate_decode_streaming};
        let w = a[2].parse().expect("width");
        let h = a[3].parse().expect("height");
        for (mode, model) in [
            ("scanline", estimate_decode_streaming(w, h)),
            ("full", estimate_decode(w, h, PixelFormat::Rgb)),
            ("full-f32", estimate_decode(w, h, PixelFormat::RgbF32)),
        ] {
            println!(
                "{mode}\t{w}\t{h}\t{}\t{}",
                model.peak_memory_bytes.div_ceil(1024),
                model.peak_memory_bytes_max.div_ceil(1024)
            );
        }
        return;
    }
    if a[1] == "gen" {
        gen_jpeg(&a);
        return;
    }

    let path = &a[1];
    let mode = a.get(2).map(String::as_str).unwrap_or("scanline");
    let data = std::fs::read(path).expect("read jpeg");
    let file_bytes = data.len();

    // `into-rgba`: the caller's output buffer exists (and is resident) before
    // the baseline sample, as it would in a buffer-pool caller.
    let mut rgba = Vec::new();
    if mode == "into-rgba" {
        let info = Decoder::new().read_info(&data).expect("read_info");
        rgba = vec![1u8; info.dimensions().width as usize * info.dimensions().height as usize * 4];
        black_box(&mut rgba);
    }

    // Baseline RSS: process + libs + the compressed `data` we hold. Marginal =
    // VmHWM − pre isolates the decode's own working set.
    let pre = status_kb("VmRSS:");

    let (w, h, checksum) = match mode {
        "full-f32" | "scanline-f32" => {
            let decoder = Decoder::new()
                .auto_orient(false)
                .num_threads(1)
                .with_output(zenjpeg::decoder::Output::Pixels {
                    format: None,
                    target: zenjpeg::decode::OutputTarget::LinearF32,
                });
            let mut sum = 0u64;
            let mut sample = |v: f32| sum = sum.rotate_left(5) ^ u64::from(v.to_bits());
            if mode == "full-f32" {
                let image = decoder.decode(&data, Unstoppable).unwrap();
                let size = (image.width() as usize, image.height() as usize);
                let rgb = image.into_pixels_f32().unwrap();
                for &v in &rgb {
                    sample(v);
                }
                (size.0, size.1, sum)
            } else {
                let mut reader = decoder
                    .clone()
                    .with_output(zenjpeg::decoder::Rows::RgbaF32)
                    .scanline_reader(&data)
                    .unwrap();
                let (w, h) = (reader.width() as usize, reader.height() as usize);
                let mut rgba = vec![0.0; w * 4 * 16];
                let mut total = 0;
                while total < h {
                    let rows = reader
                        .read_rows_rgba_f32(imgref::ImgRefMut::new(&mut rgba, w * 4, 16))
                        .unwrap();
                    assert!(rows > 0);
                    for pixel in rgba[..rows * w * 4].as_chunks::<4>().0 {
                        assert_eq!(pixel[3], 1.0);
                        for &v in &pixel[..3] {
                            sample(v);
                        }
                    }
                    total += rows;
                }
                assert_eq!(total, h);
                (w, h, sum)
            }
        }
        "scanline" => {
            let mut r = Decoder::new()
                .auto_orient(false)
                .num_threads(1)
                .scanline_reader(&data)
                .expect("scanline_reader");
            let (w, h) = (r.width() as usize, r.height() as usize);
            let stride = w * 3;
            // Small reusable batch — the probe's own footprint stays ~16 rows,
            // so `marginal` reflects what the DECODER retains, not our output.
            const BATCH: usize = 16;
            let mut buf = vec![0u8; stride * BATCH];
            let mut sum = 0u64;
            let mut total = 0usize;
            while !r.is_finished() {
                let rows = BATCH.min(h - total);
                let out = imgref::ImgRefMut::new(&mut buf[..stride * rows], stride, rows);
                let got = r.read_rows_rgb8(out).expect("read_rows_rgb8");
                if got == 0 {
                    break;
                }
                for &b in &buf[..stride * got] {
                    sum = sum.wrapping_add(b as u64);
                }
                total += got;
            }
            assert_eq!(total, h, "scanline didn't read all rows");
            (w, h, sum)
        }
        "full" => {
            let img = Decoder::new()
                .auto_orient(false)
                .num_threads(1)
                .decode(&data, Unstoppable)
                .expect("decode");
            let (w, h) = (img.width() as usize, img.height() as usize);
            let px = img.into_pixels_u8().expect("u8");
            let sum = px.iter().fold(0u64, |s, &b| s.wrapping_add(b as u64));
            black_box(&px);
            (w, h, sum)
        }
        "into-rgba" => {
            let info = Decoder::new().read_info(&data).expect("read_info");
            let (w, h) = (
                info.dimensions().width as usize,
                info.dimensions().height as usize,
            );
            // Optional thread count (default 1); 0 lets a `parallel` build
            // take the fused path on a `dri` file.
            let threads = a.get(3).map_or(1, |t| t.parse().expect("threads"));
            Decoder::new()
                .auto_orient(false)
                .num_threads(threads)
                .decode_into(
                    &data,
                    zenjpeg::decode::PixelFormat::Rgba,
                    &mut rgba,
                    Unstoppable,
                )
                .expect("decode_into");
            let sum = rgba.iter().fold(0u64, |s, &b| s.wrapping_add(b as u64));
            (w, h, sum)
        }
        other => panic!("mode must be scanline|full|scanline-f32|full-f32|into-rgba, got {other}"),
    };

    // VmHWM is monotonic, so reading it after the decode reflects the peak
    // *during* the decode.
    let peak = status_kb("VmHWM:");
    let marginal = peak.saturating_sub(pre);
    let pixels = (w as u64) * (h as u64);
    println!(
        "{mode}\t{file_bytes}\t{w}\t{h}\t{pixels}\t{pre}\t{peak}\t{marginal}\t{:.2}\t{checksum}",
        (marginal * 1024) as f64 / pixels as f64
    );
}
