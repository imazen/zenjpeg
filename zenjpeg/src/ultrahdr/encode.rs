//! UltraHDR encoding workflow helpers.
//!
//! Provides high-level functions for encoding UltraHDR JPEGs from HDR
//! source images. Inputs are [`zenpixels::PixelBuf`] (re-exported here
//! as [`super::UhdrRawImage`] for back-compat).

use crate::container::xmp::{create_xmp_app1_marker, generate_gainmap_xmp, generate_primary_xmp};
use crate::decode::SegmentType;
use crate::encode::extras::EncoderSegments;
use crate::encoder::{EncoderConfig, PixelLayout};
use crate::error::{Error, Result};
use alloc::borrow::Cow;
use enough::{Stop, Unstoppable};
use ultrahdr_core::{
    ColorPrimaries, GainMap, GainMapChannel, GainMapEncodingFormat, GainMapMetadata,
    LumaGainMapSplitter, LumaToneMap, PixelBuffer, PixelFormat, SplitConfig, SplitStats,
    TransferFunction,
    color::tonemap::{AdaptiveTonemapper, ToneMapConfig, tonemap_image_to_srgb8},
    gainmap::{GainMapConfig, RowEncoder, compute_gain_row, compute_gainmap},
    pixel_buffer_from_vec,
};
use whereat::at;
use zenmeta::gainmap::{
    ISO_21496_1_PRIMARY_APP2_BODY, Iso21496Format,
    serialize_iso21496_metadata as serialize_iso21496_fmt,
};
use zentone::Bt2446C;

/// Encode an HDR image as UltraHDR JPEG.
///
/// Performs the full UltraHDR encoding workflow:
/// 1. Tonemap HDR to SDR via `ultrahdr_core::color::tonemap::tonemap_image_to_srgb8`
/// 2. Compute gain map from HDR/SDR pair
/// 3. Encode SDR base image with jpegli
/// 4. Encode gain map as grayscale JPEG
/// 5. Generate XMP metadata
/// 6. Assemble final UltraHDR JPEG with MPF structure
///
/// `tonemap_config` is currently a no-op placeholder — `tonemap_image_to_srgb8`
/// uses `ToneMapConfig::default()` internally. Issue #71 will replace this
/// signature with one that takes `&dyn LumaToneMap` for full curve choice.
pub fn encode_ultrahdr(
    hdr: &PixelBuffer,
    gainmap_config: &GainMapConfig,
    _tonemap_config: &ToneMapConfig,
    encoder_config: &EncoderConfig,
    gainmap_quality: f32,
    stop: impl Stop,
) -> Result<Vec<u8>> {
    let sdr = tonemap_to_pixel_buffer(hdr, ColorPrimaries::Bt709)?;
    stop.check()?;

    let (gainmap, metadata) =
        compute_gainmap(hdr, &sdr, gainmap_config, &stop).map_err(ultrahdr_to_zenjpeg_error)?;
    stop.check()?;

    encode_with_gainmap(
        &sdr,
        &gainmap,
        &metadata,
        encoder_config,
        gainmap_quality,
        stop,
    )
}

/// Encode UltraHDR using a pre-learned adaptive tonemapper.
///
/// Use this when re-encoding edited HDR content to preserve the original
/// HDR→SDR relationship. The adaptive tonemapper learns the curve from an
/// existing pair and reproduces it for modified content.
pub fn encode_ultrahdr_with_tonemapper(
    hdr: &PixelBuffer,
    tonemapper: &AdaptiveTonemapper,
    gainmap_config: &GainMapConfig,
    encoder_config: &EncoderConfig,
    gainmap_quality: f32,
    stop: impl Stop,
) -> Result<Vec<u8>> {
    let sdr = tonemapper.apply(hdr).map_err(ultrahdr_to_zenjpeg_error)?;
    stop.check()?;

    let (gainmap, metadata) =
        compute_gainmap(hdr, &sdr, gainmap_config, &stop).map_err(ultrahdr_to_zenjpeg_error)?;
    stop.check()?;

    encode_with_gainmap(
        &sdr,
        &gainmap,
        &metadata,
        encoder_config,
        gainmap_quality,
        stop,
    )
}

/// Create a streaming gain map computer for row-by-row processing.
///
/// More memory-efficient than the full-image [`compute_gainmap`] for large
/// images. Inputs are linear f32 RGB for both HDR and SDR.
pub fn create_gainmap_computer(
    width: u32,
    height: u32,
    config: &GainMapConfig,
    hdr_gamut: ColorPrimaries,
) -> Result<RowEncoder> {
    RowEncoder::new(
        width,
        height,
        config.clone(),
        hdr_gamut,
        ColorPrimaries::Bt709,
    )
    .map_err(ultrahdr_to_zenjpeg_error)
}

/// Encode an HDR image as Ultra HDR JPEG using a caller-supplied tone curve.
///
/// Closes #71's "wire `LumaToneMap` into encode_ultrahdr". Derives the SDR
/// base via zentone's [`LumaGainMapSplitter`] (luma-only,
/// chromaticity-preserving) around the supplied curve, then computes the
/// gain map from the resulting (HDR, SDR) pair via
/// [`compute_gainmap`]. Accepts any `LumaToneMap` from zentone
/// (`Bt2446A` / `Bt2446B` / `Bt2446C`, `Bt2408Yrgb`, `CompiledFilmicSpline`,
/// `HableFilmic`, …).
///
/// `gainmap_config.multi_channel` MUST be `false` (the splitter is
/// single-channel by design). Multi-channel callers use
/// [`encode_ultrahdr`] with the tone-mapped SDR baked into the
/// `ToneMapConfig` path instead.
pub fn encode_ultrahdr_with_curve<C: LumaToneMap>(
    hdr: &PixelBuffer,
    curve: &C,
    gainmap_config: &GainMapConfig,
    encoder_config: &EncoderConfig,
    gainmap_quality: f32,
    stop: impl Stop,
) -> Result<Vec<u8>> {
    if gainmap_config.multi_channel {
        return Err(Error::unsupported_feature(
            "encode_ultrahdr_with_curve does not support multi-channel gain maps; \
             use encode_ultrahdr with separate HDR/SDR images instead",
        ));
    }

    // Single-pass: walk HDR rows once, splitting into SDR and quantizing
    // gain-map bytes inline via ultrahdr-core's `compute_gain_row`. Saves a
    // full second pixel walk + materialization vs the previous two-pass flow.
    let (sdr_linear, gainmap, metadata) =
        split_and_compute_gainmap(hdr, curve, gainmap_config, &stop)?;
    stop.check()?;

    // The splitter emits SDR as RgbaF32 / Linear. Encode wants Rgba8 / Srgb.
    let sdr_rgba8 = linear_f32_to_srgb_rgba8(&sdr_linear)?;
    stop.check()?;

    encode_with_gainmap(
        &sdr_rgba8,
        &gainmap,
        &metadata,
        encoder_config,
        gainmap_quality,
        stop,
    )
}

/// Single-pass fused splitter + gain-map quantization.
///
/// Walks each HDR row once: zentone's [`LumaGainMapSplitter`] writes the SDR
/// output, and on the subset of rows that map to a gain-map row,
/// `compute_gain_row` from ultrahdr-core quantizes gain-map bytes from the
/// (HDR, SDR) row pair. Replaces the prior two-pass flow that ran
/// `split_hdr_to_sdr_via_curve` followed by `compute_gainmap` — about 2× the
/// memory bandwidth on encode at typical 4K resolutions.
///
/// Sampling matches `compute_gainmap_slice`: each gain-map cell `(gx, gy)`
/// reads the source pixel at `(gx*scale + scale/2, gy*scale + scale/2)`,
/// clamped to image bounds. `compute_gain_row`'s `observed_min_max`
/// accumulator is tracked across the same pixels, but the declared metadata
/// range is the CONFIG grid the bytes were quantized on — the accumulator
/// only widens the alternate headroom (see [`build_gainmap_metadata`]).
fn split_and_compute_gainmap<C: LumaToneMap>(
    hdr: &PixelBuffer,
    curve: &C,
    gainmap_config: &GainMapConfig,
    stop: &impl Stop,
) -> Result<(PixelBuffer, GainMap, GainMapMetadata)> {
    let width = hdr.width();
    let height = hdr.height();
    let hdr_gamut = primaries(hdr.format());

    let split_cfg = SplitConfig {
        luma_weights: luma_weights_for(hdr_gamut),
        base_offset: gainmap_config.base_offset,
        alternate_offset: gainmap_config.alternate_offset,
        min_log2: gainmap_config.min_boost.log2(),
        max_log2: gainmap_config.max_boost.log2(),
        ..SplitConfig::default()
    };

    let splitter = LumaGainMapSplitter::new(curve, split_cfg);

    let mut sdr_buffer = ultrahdr_core::new_pixel_buffer(
        width,
        height,
        PixelFormat::RGBAF32,
        hdr_gamut,
        TransferFunction::Linear,
    )
    .map_err(ultrahdr_to_zenjpeg_error)?;

    let w = width as usize;
    let scale = gainmap_config.scale_factor.max(1) as u32;
    let gm_width = width.div_ceil(scale);
    let gm_height = height.div_ceil(scale);
    let gm_w = gm_width as usize;

    let mut gainmap = GainMap::new(gm_width, gm_height).map_err(ultrahdr_to_zenjpeg_error)?;

    let mut hdr_row = vec![0.0_f32; w * 4];
    let mut sdr_row = vec![0.0_f32; w * 4];
    let mut gain_row = vec![0.0_f32; w];
    let mut stats = SplitStats::default();

    // Subsampled HDR + SDR rows fed to compute_gain_row at gain-map resolution.
    let mut hdr_gm_row = vec![0.0_f32; gm_w * 4];
    let mut sdr_gm_row = vec![0.0_f32; gm_w * 4];

    let mut min_max = (f32::MAX, f32::MIN);
    // Reverse-map: which HDR row index does each gain-map row pull from?
    // Matches compute_gainmap_slice's center-pixel sampling policy.
    let gm_row_for_y: Vec<u32> = (0..gm_height)
        .map(|gy| (gy * scale + scale / 2).min(height - 1))
        .collect();
    // Forward-map for fast lookup during the row walk.
    let mut gy_for_y: Vec<Option<u32>> = vec![None; height as usize];
    for (gy, &y) in gm_row_for_y.iter().enumerate() {
        gy_for_y[y as usize] = Some(gy as u32);
    }

    for y in 0..height {
        stop.check()?;
        // Linearize one HDR row into interleaved RGBA f32. Mirrors the
        // retired `extract_linear_row_rgba` helper from ultrahdr-core 0.4.
        extract_hdr_row_rgba_linear(hdr, y, &mut hdr_row);

        splitter.split_row(&hdr_row, &mut sdr_row, &mut gain_row, 4, &mut stats);

        // Copy the splitter's SDR row into the RgbaF32 output buffer. Stride
        // is exactly width*16 here (new_pixel_buffer hands back tight rows),
        // but go through row_mut to stay generic over future stride changes.
        let mut sdr_slice = sdr_buffer.as_view_mut();
        let dst = sdr_slice.row_mut(y);
        let row_bytes: &[u8] = bytemuck::cast_slice(&sdr_row[..w * 4]);
        dst[..row_bytes.len()].copy_from_slice(row_bytes);

        // If this y maps to a gain-map row, subsample columns and quantize.
        if let Some(gy) = gy_for_y[y as usize] {
            for gx in 0..gm_w {
                let x = ((gx as u32 * scale + scale / 2).min(width - 1)) as usize;
                let src_off = x * 4;
                let dst_off = gx * 4;
                hdr_gm_row[dst_off] = hdr_row[src_off];
                hdr_gm_row[dst_off + 1] = hdr_row[src_off + 1];
                hdr_gm_row[dst_off + 2] = hdr_row[src_off + 2];
                hdr_gm_row[dst_off + 3] = hdr_row[src_off + 3];
                sdr_gm_row[dst_off] = sdr_row[src_off];
                sdr_gm_row[dst_off + 1] = sdr_row[src_off + 1];
                sdr_gm_row[dst_off + 2] = sdr_row[src_off + 2];
                sdr_gm_row[dst_off + 3] = sdr_row[src_off + 3];
            }
            let row_start = gy as usize * gm_w;
            let row_end = row_start + gm_w;
            // SDR is in the HDR's gamut here (LumaGainMapSplitter is
            // chromaticity-preserving), so both primaries match.
            compute_gain_row(
                &hdr_gm_row,
                &sdr_gm_row,
                4,
                hdr_gamut,
                hdr_gamut,
                &mut gainmap.data[row_start..row_end],
                gainmap_config,
                &mut min_max,
            );
        }
    }

    let metadata = build_gainmap_metadata(gainmap_config, min_max);
    Ok((sdr_buffer, gainmap, metadata))
}

/// Build the [`GainMapMetadata`] that matches gain-map bytes quantized by
/// `compute_gain_row` on `config`'s boost grid.
///
/// **Contract (zenjpeg #193, ultrahdr #33): the declared per-channel
/// `min`/`max` ARE the dequantization grid.** `compute_gain_row` normalizes
/// each byte over `log(config.min_boost) ..= log(config.max_boost)`, and
/// every conformant reader reconstructs
/// `gain = 2^(min + byte/255 · (max − min))` from the declared range — so
/// the metadata must declare exactly that grid. Declaring the content's
/// observed range instead (what this function did before #193) made every
/// reader dequantize on a narrower grid than the bytes were written on,
/// reconstructing under-boosted HDR whenever the content's gain range was
/// narrower than the configured one.
///
/// `min_max` — the `(min, max)` gain accumulator `compute_gain_row` fills
/// across the image — does not feed the declared range. Its `max` only
/// widens `alternate_hdr_headroom` so full gain application stays reachable
/// when the content exceeds the configured headroom; a non-finite or
/// non-positive value (no pixel observed) falls back to the grid top.
///
/// Mirrors ultrahdr-core's `pub(crate) metadata_for_config_grid`
/// (`a09478f0bfaa`), replicated here because it is not exported.
fn build_gainmap_metadata(config: &GainMapConfig, min_max: (f32, f32)) -> GainMapMetadata {
    let observed_max = min_max.1;
    let observed = if observed_max.is_finite() && observed_max > 0.0 {
        observed_max.clamp(config.min_boost, config.max_boost)
    } else {
        config.max_boost
    };
    let sf = |v: f64| {
        let f = zenmeta::gainmap::Fraction::from_f64_cf(v);
        zenpixels::SignedFraction::try_new(f.numerator, f.denominator)
            .unwrap_or(zenpixels::SignedFraction::ZERO)
    };
    let uf = |v: f64| {
        let u = zenmeta::gainmap::UFraction::from_f64_cf(v.max(0.0));
        zenpixels::UnsignedFraction::try_new(u.numerator, u.denominator)
            .unwrap_or(zenpixels::UnsignedFraction::ZERO)
    };
    let lo = sf((config.min_boost as f64).log2());
    let hi = sf((config.max_boost as f64).log2());
    let hi = if lo.cmp_rational(hi).is_gt() { lo } else { hi };
    let gamma = uf(config.gamma as f64);
    let gamma = if gamma.numerator == 0 {
        zenpixels::UnsignedFraction::ONE
    } else {
        gamma
    };
    let channel = GainMapChannel::new(
        lo,
        hi,
        gamma,
        sf(config.base_offset as f64),
        sf(config.alternate_offset as f64),
    )
    .expect("valid gain-map component");
    GainMapMetadata::new(
        zenpixels::GainMapChannels::Shared(channel),
        uf((config.base_hdr_headroom as f64).log2()),
        uf((config.alternate_hdr_headroom.max(observed) as f64).log2()),
        zenpixels::GainMapColorSpace::Base,
    )
    .expect("valid gain-map metadata")
}

/// Map a [`ColorPrimaries`] to the matching luma-weights triplet expected
/// by [`SplitConfig::luma_weights`]. Falls back to BT.709 for unknown
/// primaries (matches what `rgb_to_luminance` does internally).
fn luma_weights_for(primaries: ColorPrimaries) -> [f32; 3] {
    match primaries {
        ColorPrimaries::Bt2020 => zentone::LUMA_BT2020,
        ColorPrimaries::DisplayP3 => zentone::LUMA_P3,
        _ => zentone::LUMA_BT709,
    }
}

/// Read one HDR row, linearize via the descriptor's transfer function, and
/// emit interleaved RGBA f32 (alpha forced to 1.0 — the gain map flow is
/// alpha-agnostic). Supports the formats `compute_gainmap` already accepts:
/// `Rgba8`, `Rgb8`, `RgbaF32`, `RgbaF16`, `RgbF16`, `Gray8`.
fn extract_hdr_row_rgba_linear(hdr: &PixelBuffer, y: u32, out: &mut [f32]) {
    use ultrahdr_core::color::transfer::{hlg_eotf, pq_eotf, srgb_eotf};

    let slice = hdr.as_view();
    let desc = slice.format();
    let format = desc.layout();
    let transfer = transfer(desc);
    let data = slice.row(y);
    let width = slice.width() as usize;
    let row_off = 0usize;

    let linearize = |c: f32| -> f32 {
        match transfer {
            TransferFunction::Srgb => srgb_eotf(c),
            TransferFunction::Linear => c,
            TransferFunction::Pq => pq_eotf(c),
            // HLG with default display peak (1000 nits) — same fallback as
            // ultrahdr-core's `apply_transfer_to_linear`.
            TransferFunction::Hlg(_) => hlg_eotf(c, 1000.0),
            _ => srgb_eotf(c),
        }
    };

    for x in 0..width {
        let (r, g, b) = match format {
            PixelFormat::RGBA8 => {
                let i = row_off + x * 4;
                (
                    data[i] as f32 / 255.0,
                    data[i + 1] as f32 / 255.0,
                    data[i + 2] as f32 / 255.0,
                )
            }
            PixelFormat::RGB8 => {
                let i = row_off + x * 3;
                (
                    data[i] as f32 / 255.0,
                    data[i + 1] as f32 / 255.0,
                    data[i + 2] as f32 / 255.0,
                )
            }
            PixelFormat::RGBAF32 => {
                let i = row_off + x * 16;
                (
                    f32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]),
                    f32::from_le_bytes([data[i + 4], data[i + 5], data[i + 6], data[i + 7]]),
                    f32::from_le_bytes([data[i + 8], data[i + 9], data[i + 10], data[i + 11]]),
                )
            }
            PixelFormat::RGBAF16 => {
                let i = row_off + x * 8;
                (
                    zenpixels::F16Sample::from_le_bytes([data[i], data[i + 1]]).to_f32(),
                    zenpixels::F16Sample::from_le_bytes([data[i + 2], data[i + 3]]).to_f32(),
                    zenpixels::F16Sample::from_le_bytes([data[i + 4], data[i + 5]]).to_f32(),
                )
            }
            PixelFormat::RGBF16 => {
                let i = row_off + x * 6;
                (
                    zenpixels::F16Sample::from_le_bytes([data[i], data[i + 1]]).to_f32(),
                    zenpixels::F16Sample::from_le_bytes([data[i + 2], data[i + 3]]).to_f32(),
                    zenpixels::F16Sample::from_le_bytes([data[i + 4], data[i + 5]]).to_f32(),
                )
            }
            PixelFormat::GRAY8 => {
                let i = row_off + x;
                let v = data[i] as f32 / 255.0;
                (v, v, v)
            }
            _ => (0.0, 0.0, 0.0),
        };

        let (lr, lg, lb) = match format {
            // f32/f16 paths already store linear (or PQ/HLG/sRGB-encoded
            // float values) — apply the transfer if present.
            PixelFormat::RGBAF32 | PixelFormat::RGBAF16 | PixelFormat::RGBF16 => {
                (linearize(r), linearize(g), linearize(b))
            }
            // 8-bit paths: 8-bit linear isn't really a thing in practice; if
            // transfer says linear, trust it; otherwise apply sRGB EOTF.
            _ => match transfer {
                TransferFunction::Linear => (r, g, b),
                _ => (srgb_eotf(r), srgb_eotf(g), srgb_eotf(b)),
            },
        };

        let i = x * 4;
        out[i] = lr;
        out[i + 1] = lg;
        out[i + 2] = lb;
        out[i + 3] = 1.0;
    }
}

/// Idiot-proof one-call Ultra HDR encode for the most basic case:
/// **luma-only gain map, default-correct, no config to assemble**.
///
/// Picks `Bt2446C` as the default tone curve (ITU-R BT.2446 Method C —
/// exact algebraic inverse, sensible default for general HDR10 content).
/// Uses [`GainMapConfig::default`] (single-channel gain map) and
/// reasonable JPEG defaults (Q=85 base, Q=75 gain map, 4:2:0 subsampling).
///
/// The HDR input's `descriptor().primaries` chooses the luma weights; the
/// `descriptor().transfer()` selects the EOTF (PQ / HLG / Linear / sRGB).
///
/// Mirrors the libultrahdr default-mode shape (pass HDR pixels, get bytes).
/// For per-curve choice use [`encode_ultrahdr_with_curve`]; for the full
/// matrix of knobs use [`encode_ultrahdr`].
pub fn encode_ultrahdr_luma(hdr: &PixelBuffer) -> Result<Vec<u8>> {
    use crate::encoder::ChromaSubsampling;
    // BT.2446 Method C over the content's MEASURED light (appendix AA):
    // the curve consumes the pixels' own luminance per sample, so the two
    // constructor constants must state FACTS, never an assumed content
    // peak. `Bt2446C::new(input_scale, sdr_ref)`:
    //
    // - `input_scale` is the INPUT NORMALIZATION — "what luma 1.0 means,
    //   in nits" (the zentone `LumaToneMap` contract). It must state the
    //   unit convention of the rows the fused splitter feeds, which
    //   depends on the input transfer (`curve_input_scale_nits`). The
    //   previous `1000.0` asserted a nominal HDR10 content peak instead —
    //   config, not measurement (and the old doc advice of `10000.0` for
    //   PQ content compounded it).
    // - `sdr_ref = 100.0` is the curve's CALIBRATED SDR reference —
    //   BT.2446-1 is specified against a ~100-nit SDR display ("typically
    //   100, or 120 for Method C's super-whites" per zentone's docs),
    //   under which SDR diffuse white (203 nits in) tone-maps to white
    //   (~0.91), not mid-gray. The previous `203.0` pasted BT.2408's
    //   HDR-terms diffuse white into the SDR-reference slot.
    //
    // Current zentone uses these physical-unit parameters. The white/transfer
    // controls below pin the linear, sRGB, PQ and HLG normalization conventions.
    let scale = curve_input_scale_nits(hdr);
    encode_ultrahdr_with_curve(
        hdr,
        &Bt2446C::new(scale, 100.0),
        &GainMapConfig::default(),
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
        75.0,
        Unstoppable,
    )
}

/// What luma value `1.0` means, in cd/m², for the linearized rows
/// [`extract_hdr_row_rgba_linear`] produces from this input — i.e. the
/// [`LumaToneMap`] input normalization that makes a tone curve see the
/// content's TRUE (measured) luminance:
///
/// - Linear float and 8-bit sRGB rows are SDR-white-relative
///   (BT.2408: `1.0` = 203 cd/m² — the crate's `LinearFloat` convention).
/// - PQ rows come out of `pq_eotf` PQ-normalized (`1.0` = 10 000 cd/m²).
/// - HLG rows come out of `hlg_eotf(·, 1000.0)` in absolute display nits
///   at the BT.2100 1000-nit reference (scale `1.0`).
fn curve_input_scale_nits(hdr: &PixelBuffer) -> f32 {
    match transfer(hdr.format()) {
        TransferFunction::Pq => 10_000.0,
        TransferFunction::Hlg(_) => 1.0,
        _ => 203.0,
    }
}

/// Convert a linear-light f32 RGBA `PixelBuffer` to an sRGB-encoded
/// Rgba8 `PixelBuffer`. Uses the `linear-srgb` crate's OETF directly so
/// we don't need a private duplicate (#71).
fn linear_f32_to_srgb_rgba8(sdr_linear: &PixelBuffer) -> Result<PixelBuffer> {
    let slice = sdr_linear.as_view();
    let width = slice.width();
    let height = slice.height();

    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        let bytes = slice.row(y);
        let row_start = 0usize;
        for x in 0..width as usize {
            let idx = row_start + x * 16;
            let r =
                f32::from_le_bytes([bytes[idx], bytes[idx + 1], bytes[idx + 2], bytes[idx + 3]]);
            let g = f32::from_le_bytes([
                bytes[idx + 4],
                bytes[idx + 5],
                bytes[idx + 6],
                bytes[idx + 7],
            ]);
            let b = f32::from_le_bytes([
                bytes[idx + 8],
                bytes[idx + 9],
                bytes[idx + 10],
                bytes[idx + 11],
            ]);
            // Saturate to [0, 1] then sRGB OETF + quantize.
            out.push(
                (linear_srgb::default::linear_to_srgb(r.clamp(0.0, 1.0)) * 255.0).round() as u8,
            );
            out.push(
                (linear_srgb::default::linear_to_srgb(g.clamp(0.0, 1.0)) * 255.0).round() as u8,
            );
            out.push(
                (linear_srgb::default::linear_to_srgb(b.clamp(0.0, 1.0)) * 255.0).round() as u8,
            );
            out.push(0xFF);
        }
    }
    pixel_buffer_from_vec(
        out,
        width,
        height,
        PixelFormat::RGBA8,
        primaries(sdr_linear.format()),
        TransferFunction::Srgb,
    )
    .map_err(ultrahdr_to_zenjpeg_error)
}

/// Encode SDR image with pre-computed gain map.
///
/// Uses [`GainMapEncodingFormat::Both`] for maximum compatibility.
pub fn encode_with_gainmap(
    sdr: &PixelBuffer,
    gainmap: &GainMap,
    metadata: &GainMapMetadata,
    encoder_config: &EncoderConfig,
    gainmap_quality: f32,
    stop: impl Stop,
) -> Result<Vec<u8>> {
    encode_with_gainmap_format(
        sdr,
        gainmap,
        metadata,
        encoder_config,
        gainmap_quality,
        GainMapEncodingFormat::Both,
        stop,
    )
}

/// Encode SDR image with pre-computed gain map and metadata format control.
///
/// `metadata_format` picks the gain-map metadata the file carries:
/// - [`GainMapEncodingFormat::Xmp`]: Ultra HDR `hdrgm` XMP, in the primary
///   image (version and GContainer directory) and in the gain-map image (the
///   parameters).
/// - [`GainMapEncodingFormat::Iso21496`]: ISO 21496-1 only: the version
///   record in the primary image and the full record in the gain-map image,
///   no XMP.
/// - [`GainMapEncodingFormat::Both`]: both forms, as the Ultra HDR Image
///   Format v1.1 recommends for encoders.
///
/// Every format locates the gain map with an MPF directory.
pub fn encode_with_gainmap_format(
    sdr: &PixelBuffer,
    gainmap: &GainMap,
    metadata: &GainMapMetadata,
    encoder_config: &EncoderConfig,
    gainmap_quality: f32,
    metadata_format: GainMapEncodingFormat,
    stop: impl Stop,
) -> Result<Vec<u8>> {
    let gainmap_jpeg = encode_gainmap_jpeg(gainmap, gainmap_quality, &stop)?;
    stop.check()?;

    let metadata_markers = build_gainmap_metadata_markers(metadata, metadata_format)
        .map_err(ultrahdr_to_zenjpeg_error)?;
    let mut gainmap_final = gainmap_jpeg;
    for marker in metadata_markers.iter().rev() {
        gainmap_final = inject_marker_after_soi(&gainmap_final, marker)?;
    }

    let include_xmp = matches!(
        metadata_format,
        GainMapEncodingFormat::Xmp | GainMapEncodingFormat::Both
    );
    let gainmap_len = gainmap_final.len();
    let mut segments = EncoderSegments::new().add_mpf_image(
        gainmap_final,
        crate::encode::extras::MpfImageType::Undefined,
    );
    if include_xmp {
        segments = segments.set_xmp(&generate_primary_xmp(gainmap_len));
    }

    let include_iso = matches!(
        metadata_format,
        GainMapEncodingFormat::Iso21496 | GainMapEncodingFormat::Both
    );
    if include_iso {
        segments = segments.add_raw(0xE2, ISO_21496_1_PRIMARY_APP2_BODY.to_vec());
    }

    encode_sdr_base(sdr, encoder_config, segments, stop)
}

/// Assemble pre-encoded JPEGs into an Ultra HDR container without recompression.
///
/// The primary gets a GContainer directory, the supplied ICC profile, and
/// an MPF index. The secondary receives the selected gain-map metadata.
pub fn assemble_ultrahdr_jpeg(
    base_jpeg: &[u8],
    gainmap_jpeg: &[u8],
    metadata: &GainMapMetadata,
    icc: Vec<u8>,
    format: GainMapEncodingFormat,
) -> ultrahdr_core::Result<Vec<u8>> {
    use crate::container::mpf::create_mpf_header;
    use ultrahdr_core::Error;

    let soi = [0xFF, 0xD8];
    let base = base_jpeg
        .strip_prefix(&soi)
        .ok_or_else(|| at!(Error::JpegDecode("Not a valid JPEG".into())))?;
    let gain = gainmap_jpeg
        .strip_prefix(&soi)
        .ok_or_else(|| at!(Error::JpegDecode("Not a valid JPEG".into())))?;

    let gain_markers = build_gainmap_metadata_markers(metadata, format)?;
    let gain_markers_len: usize = gain_markers.iter().map(Vec::len).sum();
    let gain_len = check_ultrahdr_gain_len(gainmap_jpeg.len(), gain_markers_len)?;
    let xmp = create_xmp_app1_marker(&generate_primary_xmp(gain_len));
    let iso = matches!(
        format,
        GainMapEncodingFormat::Iso21496 | GainMapEncodingFormat::Both
    )
    .then(|| wrap_app2(ISO_21496_1_PRIMARY_APP2_BODY));
    // ICC chunk indexes are one byte and each chunk carries 65,519 data bytes.
    if icc.len() > 255 * 65_519 {
        return Err(at!(Error::LimitExceeded(
            "ICC exceeds JPEG APP2 chunk limits".into()
        )));
    }
    let segments = EncoderSegments::new().set_icc(icc);
    let icc_len = segments
        .segments()
        .iter()
        .map(|segment| segment.data.len() + 4)
        .sum::<usize>();
    let insert_pos = soi.len();
    let mpf_len = create_mpf_header(0, 0, Some(insert_pos)).len();
    let header_len = xmp.len() + iso.as_ref().map_or(0, Vec::len) + icc_len + mpf_len;
    let (base_len, total_len) = check_ultrahdr_total_len(base_jpeg.len(), header_len, gain_len)?;
    let mut result = try_reserve_ultrahdr_output(total_len)?;
    result.extend_from_slice(&soi);
    result.extend_from_slice(&create_mpf_header(base_len, gain_len, Some(insert_pos)));
    for segment in segments.segments().iter().rev() {
        result.extend_from_slice(&wrap_app2(&segment.data));
    }
    if let Some(iso) = iso {
        result.extend_from_slice(&iso);
    }
    result.extend_from_slice(&xmp);
    result.extend_from_slice(base);
    result.extend_from_slice(&soi);
    for marker in gain_markers {
        result.extend_from_slice(&marker);
    }
    result.extend_from_slice(gain);
    Ok(result)
}

/// Encode a precomputed gain map while applying an explicit source-metadata policy.
///
/// Required gain-map XMP/ISO/MPF is regenerated independently of source XMP.
/// Retained source XMP refuses (merging arbitrary RDF cannot preserve it exactly).
/// EXIF and ICC are emitted after filtering. CICP/HDR luminance fields this JPEG
/// path cannot serialize refuse instead of silently losing display information.
/// The supplied metadata must describe the supplied base pixels; color conversion
/// and orientation baking remain explicit caller operations.
#[allow(clippy::too_many_arguments)]
pub fn encode_with_gainmap_metadata(
    sdr: &PixelBuffer,
    gainmap: &GainMap,
    metadata: &GainMapMetadata,
    encoder_config: &EncoderConfig,
    gainmap_quality: f32,
    metadata_format: GainMapEncodingFormat,
    source: &zencodec::Metadata,
    policy: &zencodec::MetadataPolicy,
    stop: impl Stop,
) -> Result<Vec<u8>> {
    let mut retained = zenmeta::display::filter_for_gain_map(source, metadata, policy)
        .map_err(ultrahdr_to_zenjpeg_error)?;
    if retained.xmp.is_some()
        || retained.content_light_level.is_some()
        || retained.mastering_display.is_some()
        || retained
            .diffuse_white
            .is_some_and(|w| w != zenpixels::hdr::DiffuseWhite::BT2408)
    {
        return Err(Error::unsupported_feature(
            "gain-map JPEG cannot preserve source XMP/HDR fields; resolve them explicitly before encoding",
        ));
    }
    if metadata.backward_direction() == Some(true)
        || metadata.application_space() != zenpixels::GainMapColorSpace::Base
    {
        return Err(Error::unsupported_feature(
            "gain-map XMP requires SDR base and base color space",
        ));
    }
    // JPEG has no CICP carrier. Reuse the same profile synthesizer as the
    // ordinary zencodec adapter, with no pixel conversion or pixel scan.
    if let Some(cicp) = retained.cicp
        && (cicp.matrix_coefficients != 0
            || !cicp.full_range
            || cicp.transfer_characteristics != 13)
    {
        return Err(Error::unsupported_feature(
            "SDR gain-map base requires full-range RGB with sRGB transfer",
        ));
    }
    if retained.icc_profile.is_none() {
        let cicp = if let Some(cicp) = retained.cicp {
            cicp
        } else {
            let primaries = primaries(sdr.format()).to_cicp().ok_or_else(|| {
                Error::unsupported_feature("unknown base primaries require an ICC profile")
            })?;
            zencodec::Cicp::new(primaries, 13, 0, true)
        };
        use zenpixels_convert::icc_profiles::SynthesizedIcc;
        match SynthesizedIcc::for_cicp(cicp) {
            SynthesizedIcc::Profile(icc) => retained.icc_profile = Some(icc.as_ref().into()),
            SynthesizedIcc::NotNeeded => {}
            _ => {
                return Err(Error::unsupported_feature(
                    "cannot represent base color without an ICC profile",
                ));
            }
        }
    }
    // JPEG needs an EXIF carrier even when orientation existed only as a field.
    // Filtering reconciles existing tags; author a missing tag at this boundary.
    if retained.orientation != zencodec::Orientation::Identity {
        let mut exif = match retained.exif.as_deref() {
            Some(bytes) => zenmeta::exif::Exif::parse(bytes).ok_or_else(|| {
                Error::unsupported_feature("cannot preserve orientation in malformed EXIF")
            })?,
            None => zenmeta::exif::Exif::default(),
        };
        if exif.orientation() != Some(retained.orientation) {
            exif.set_orientation(retained.orientation);
            retained.exif = Some(zenmeta::exif::serialize(&exif).into());
        }
    }
    let mut segments = EncoderSegments::new();
    if let Some(icc) = retained.icc_profile {
        segments = segments.set_icc(icc.to_vec());
    }
    if let Some(exif) = retained.exif {
        segments = segments.set_exif(exif.to_vec());
    }
    let config = encoder_config.clone().with_segments(segments);
    encode_with_gainmap_format(
        sdr,
        gainmap,
        metadata,
        &config,
        gainmap_quality,
        metadata_format,
        stop,
    )
}

/// Tonemap HDR to a Bt709/Srgb `PixelBuffer`. Centralizes the conversion to
/// the pattern ultrahdr-rs uses (`tonemap_image_to_srgb8` + `pixel_buffer_from_vec`).
fn tonemap_to_pixel_buffer(hdr: &PixelBuffer, target_gamut: ColorPrimaries) -> Result<PixelBuffer> {
    let bytes = tonemap_image_to_srgb8(hdr, target_gamut).map_err(ultrahdr_to_zenjpeg_error)?;
    pixel_buffer_from_vec(
        bytes,
        hdr.width(),
        hdr.height(),
        PixelFormat::RGBA8,
        target_gamut,
        TransferFunction::Srgb,
    )
    .map_err(ultrahdr_to_zenjpeg_error)
}

/// Build the gain-map secondary's metadata APP markers (XMP APP1 and/or
/// ISO 21496-1 APP2) in canonical order. Mirrors ultrahdr-rs's local helper
/// since `ultrahdr_core::metadata::xmp::build_gainmap_metadata_markers` was
/// retired in 0.5.
fn build_gainmap_metadata_markers(
    metadata: &GainMapMetadata,
    format: GainMapEncodingFormat,
) -> ultrahdr_core::Result<Vec<Vec<u8>>> {
    use ultrahdr_core::Error;
    let mut markers = Vec::with_capacity(2);
    if matches!(
        format,
        GainMapEncodingFormat::Xmp | GainMapEncodingFormat::Both
    ) {
        let xmp =
            generate_gainmap_xmp(metadata).map_err(|err| at!(Error::XmpParse(err.to_string())))?;
        markers.push(create_xmp_app1_marker(&xmp));
    }
    if matches!(
        format,
        GainMapEncodingFormat::Iso21496 | GainMapEncodingFormat::Both
    ) {
        let iso_body = serialize_iso21496_fmt(metadata, Iso21496Format::JpegApp2BodyWithUrn)
            .map_err(map_iso_serialize_err)?;
        markers.push(wrap_app2(&iso_body));
    }
    Ok(markers)
}

fn check_ultrahdr_gain_len(
    gainmap_len: usize,
    gain_markers_len: usize,
) -> ultrahdr_core::Result<usize> {
    gainmap_len.checked_add(gain_markers_len).ok_or_else(|| {
        at!(ultrahdr_core::Error::LimitExceeded(
            "Ultra HDR gain map size overflow".into()
        ))
    })
}

fn check_ultrahdr_total_len(
    base_jpeg_len: usize,
    header_len: usize,
    gain_len: usize,
) -> ultrahdr_core::Result<(usize, usize)> {
    let base_len = base_jpeg_len.checked_add(header_len).ok_or_else(|| {
        at!(ultrahdr_core::Error::LimitExceeded(
            "Ultra HDR base JPEG size overflow".into()
        ))
    })?;
    if base_len > u32::MAX as usize || gain_len > u32::MAX as usize {
        return Err(at!(ultrahdr_core::Error::LimitExceeded(
            "Ultra HDR JPEG exceeds MPF limits".into()
        )));
    }
    let total_len = check_ultrahdr_gain_len(base_len, gain_len)?;
    Ok((base_len, total_len))
}

fn try_reserve_ultrahdr_output(total_len: usize) -> ultrahdr_core::Result<Vec<u8>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(total_len)
        .map_err(|_| at!(ultrahdr_core::Error::AllocationFailed(total_len)))?;
    Ok(result)
}

fn map_iso_serialize_err(
    err: zenmeta::gainmap::GainMapParseError,
) -> whereat::At<ultrahdr_core::Error> {
    at!(ultrahdr_core::Error::IsoParse(err.to_string()))
}

/// Wrap a body in a JPEG APP2 marker (`FF E2` + big-endian length-with-self
/// + body). Mirrors ultrahdr-rs's local `wrap_app2`.
fn wrap_app2(body: &[u8]) -> Vec<u8> {
    let total_length = 2 + body.len();
    let mut marker = Vec::with_capacity(4 + body.len());
    marker.extend_from_slice(&[
        0xFF,
        0xE2,
        ((total_length >> 8) & 0xFF) as u8,
        (total_length & 0xFF) as u8,
    ]);
    marker.extend_from_slice(body);
    marker
}

/// Inject a complete JPEG marker segment after SOI.
fn inject_marker_after_soi(jpeg: &[u8], marker: &[u8]) -> Result<Vec<u8>> {
    if jpeg.len() < 2 || jpeg[0] != 0xFF || jpeg[1] != 0xD8 {
        // `jpeg` here is always our own freshly-`encode_gainmap_jpeg`-produced
        // buffer (see the sole call site), never caller-supplied — a missing
        // SOI means this encoder's own output is broken, an internal
        // invariant violation, not an unsupported feature (caterr Pattern-B
        // follow-up finding #1 investigation).
        return Err(Error::internal(
            "gain map JPEG missing SOI (internal encoder invariant)",
        ));
    }
    let mut result = Vec::with_capacity(jpeg.len() + marker.len());
    result.extend_from_slice(&jpeg[..2]); // SOI
    result.extend_from_slice(marker); // marker segment
    result.extend_from_slice(&jpeg[2..]); // rest of JPEG
    Ok(result)
}

/// Encode an 8-bit gain map as JPEG. RGB gain maps use 4:4:4 to preserve
/// independent channel gains at full resolution.
pub fn encode_gainmap_jpeg(gainmap: &GainMap, quality: f32, stop: &impl Stop) -> Result<Vec<u8>> {
    use crate::encoder::ChromaSubsampling;

    let (config, layout) = if gainmap.channels == 3 {
        (
            EncoderConfig::ycbcr(quality, ChromaSubsampling::None),
            PixelLayout::Rgb8Srgb,
        )
    } else {
        (EncoderConfig::grayscale(quality), PixelLayout::Gray8Srgb)
    };
    let mut encoder = config.encode_from_bytes(gainmap.width, gainmap.height, layout)?;
    encoder.push_packed(&gainmap.data, stop)?;
    encoder.finish()
}

/// Encode the SDR base image. The SDR `PixelBuffer` must be `Rgba8` or `Rgb8`.
///
/// `gainmap_segments` (the gain-map image, its XMP and ISO 21496-1 records)
/// are added to the segments the caller set on `config`, which are kept: an
/// ICC profile, EXIF, IPTC, comments. The Ultra HDR XMP, when there is one,
/// replaces the caller's XMP (a JPEG holds one standard XMP packet), and the
/// gain map replaces any MPF images or ISO 21496-1 records of the caller's.
/// Without a caller ICC profile, a base whose primaries are not BT.709 gets
/// one (see [`base_icc_profile`]): JPEG has no other colour carrier, and an
/// untagged base is read as sRGB.
fn encode_sdr_base(
    sdr: &PixelBuffer,
    config: &EncoderConfig,
    gainmap_segments: EncoderSegments,
    stop: impl Stop,
) -> Result<Vec<u8>> {
    let format = sdr.format().layout();
    let layout = match format {
        PixelFormat::RGBA8 => PixelLayout::Rgba8Srgb,
        PixelFormat::RGB8 => PixelLayout::Rgb8Srgb,
        _ => {
            return Err(Error::unsupported_feature(
                "SDR PixelBuffer must be Rgba8 or Rgb8 for UltraHDR encoding",
            ));
        }
    };

    // The caller's segments, without what the gain map replaces (their MPF
    // images are not copied at all). A caller XMP that signals a gain map
    // (hdrgm properties or a GContainer directory, as one preserved from an
    // Ultra HDR source does) describes a map this file does not carry: it is
    // dropped even when the format writes no XMP of its own.
    let replaces_xmp =
        gainmap_segments.has(SegmentType::Xmp) || caller_xmp_signals_a_gain_map(config);
    let mut segments = EncoderSegments::new();
    for seg in config.segments.iter().flat_map(EncoderSegments::segments) {
        let replaced = seg.data.starts_with(zenmeta::gainmap::ISO_21496_1_URN)
            || (replaces_xmp
                && matches!(
                    seg.segment_type,
                    SegmentType::Xmp | SegmentType::XmpExtended
                ));
        if !replaced {
            segments = segments.add(seg.marker, seg.data.clone(), seg.segment_type);
        }
    }
    for seg in gainmap_segments.segments() {
        segments = segments.add(seg.marker, seg.data.clone(), seg.segment_type);
    }
    for image in gainmap_segments.mpf_images() {
        segments = segments.add_mpf_image(image.data.clone(), image.image_type);
    }
    let xyb = matches!(
        config.color_mode,
        crate::encode::encoder_types::ColorMode::Xyb { .. }
    );
    if xyb {
        // XYB writes its own ICC profile (the XYB transform) and converts
        // its input as sRGB: another profile would be a second, conflicting
        // ICC set, and non-sRGB pixels would be converted wrongly.
        if segments.has(SegmentType::Icc) || base_icc_profile(sdr)?.is_some() {
            return Err(Error::unsupported_feature(
                "an XYB UltraHDR SDR base takes sRGB pixels and no caller ICC profile \
                 (XYB writes its own); convert the base to sRGB or encode it as YCbCr",
            ));
        }
    } else if !segments.has(SegmentType::Icc)
        && let Some(icc) = base_icc_profile(sdr)?
    {
        segments = segments.set_icc(icc.into_owned());
    }

    let config_with_segments = config.clone().with_segments(segments);
    let mut encoder = config_with_segments.encode_from_bytes(sdr.width(), sdr.height(), layout)?;

    let view = sdr.as_view();
    for band in view.bands() {
        encoder.push(
            band.as_bytes(),
            band.height() as usize,
            band.stride_bytes(),
            &stop,
        )?;
    }
    encoder.finish()
}

fn primaries(spec: &zenpixels::PixelFormat) -> ColorPrimaries {
    match spec.color() {
        zenpixels::ColorSpace::Rgb { primaries, .. } => *primaries,
        _ => ColorPrimaries::Unknown,
    }
}

fn transfer(spec: &zenpixels::PixelFormat) -> TransferFunction {
    match spec.color() {
        zenpixels::ColorSpace::Rgb { transfer, .. }
        | zenpixels::ColorSpace::Gray { transfer, .. } => *transfer,
        _ => TransferFunction::Unknown,
    }
}

/// The ICC profile an SDR base needs so readers do not take it for sRGB:
/// none for BT.709 primaries with the sRGB transfer (the colour every reader
/// assumes for an untagged JPEG) or unknown primaries (nothing to state); a
/// bundled profile otherwise, including BT.709 primaries with the BT.709
/// transfer, whose curve differs from sRGB's; an error when none exists, since
/// the base would be mislabelled. A caller with another colour supplies its
/// profile in the `EncoderConfig` segments instead.
fn base_icc_profile(sdr: &PixelBuffer) -> Result<Option<Cow<'static, [u8]>>> {
    use zenpixels_convert::icc_profiles::SynthesizedIcc;
    let desc = sdr.format();
    if let zenpixels::ColorSpace::Icc {
        profile,
        color_channels: 3,
        ..
    } = &desc.color()
    {
        return Ok(Some(Cow::Owned(profile.to_vec())));
    }
    // Untagged means sRGB to every reader: right for BT.709 primaries with
    // the sRGB (or unstated) transfer, and for unknown primaries (nothing to
    // state). BT.709 primaries with another transfer (BT.709, linear, gamma
    // 2.2, PQ, HLG) need a profile like any other colour: the BT.709 OETF is
    // not the sRGB curve (zenpixels#88).
    let srgb_like_transfer = matches!(
        transfer(desc),
        TransferFunction::Srgb | TransferFunction::Unknown
    );
    if primaries(desc) == ColorPrimaries::Unknown
        || (primaries(desc) == ColorPrimaries::Bt709 && srgb_like_transfer)
    {
        return Ok(None);
    }
    let synthesized = desc.color().to_cicp_lossy().map(SynthesizedIcc::for_cicp);
    match synthesized {
        Some(SynthesizedIcc::Profile(icc)) => Ok(Some(icc)),
        Some(SynthesizedIcc::NotNeeded) => Ok(None),
        _ => Err(Error::icc_error(alloc::format!(
            "UltraHDR SDR base in {:?} primaries with {:?} transfer: no ICC profile \
             describes it here; supply one in the EncoderConfig's segments (an APP2 \
             ICC_PROFILE segment)",
            primaries(desc),
            transfer(desc)
        ))),
    }
}

/// Whether `config`'s XMP (from its segments) signals a gain map: Ultra HDR
/// `hdrgm` properties or a GContainer directory with a secondary item.
fn caller_xmp_signals_a_gain_map(config: &EncoderConfig) -> bool {
    const XMP_NS: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
    let Some(segments) = config.segments.as_ref() else {
        return false;
    };
    segments.segments().iter().any(|seg| {
        seg.segment_type == SegmentType::Xmp
            && seg
                .data
                .strip_prefix(XMP_NS)
                .and_then(|x| core::str::from_utf8(x).ok())
                .is_some_and(|xmp| {
                    let (params, items) = crate::container::parse_xmp_full(xmp);
                    params.is_some()
                        || items
                            .iter()
                            .any(|i| i.semantic != crate::container::ItemSemantic::Primary)
                        || xmp.contains("http://ns.adobe.com/hdr-gain-map/1.0/")
                })
    })
}

/// Convert an ultrahdr_core error to a zenjpeg Error.
///
/// Generic over `Display` so it accepts both bare `ultrahdr_core::Error` and
/// the `At<Error>` location wrapper (ultrahdr-core #31).
fn ultrahdr_to_zenjpeg_error(e: impl core::fmt::Display) -> Error {
    Error::decode_error(e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buf_with_transfer(transfer: TransferFunction) -> PixelBuffer {
        let px: [f32; 4] = [0.5, 0.5, 0.5, 1.0];
        let bytes: Vec<u8> = px.iter().flat_map(|f| f.to_ne_bytes()).collect();
        let desc = zenpixels::PixelFormat::RGBAF32_LINEAR
            .with_transfer(transfer)
            .unwrap();
        PixelBuffer::from_bytes(bytes, 1, 1, desc).expect("fixture")
    }

    /// BT.709 primaries: the sRGB transfer stays untagged (every reader
    /// assumes it); the BT.709 transfer gets a profile that says so, since
    /// its curve is not sRGB's (zenpixels#88). It was untagged.
    #[test]
    fn bt709_base_is_tagged_only_when_its_curve_is_not_srgb() {
        let base = |transfer| {
            let desc = zenpixels::PixelFormat::RGBA8_SRGB
                .with_primaries(ColorPrimaries::Bt709)
                .unwrap()
                .with_transfer(transfer)
                .unwrap();
            PixelBuffer::from_bytes(alloc::vec![128u8; 4], 1, 1, desc).expect("fixture")
        };
        assert!(
            base_icc_profile(&base(TransferFunction::Srgb))
                .unwrap()
                .is_none()
        );
        let icc = base_icc_profile(&base(TransferFunction::Bt709))
            .unwrap()
            .expect("a BT.709-transfer base needs a profile");
        assert_eq!(
            zenpixels::Cicp::from_icc(&icc),
            Some(zenpixels::Cicp::new(1, 1, 0, true))
        );
    }

    /// Appendix AA: the tone curve's input normalization states the ROW
    /// convention (what the linearizer's `1.0` means in nits), never an
    /// assumed content peak. Linear/sRGB rows are SDR-white-relative (203),
    /// PQ rows PQ-normalized (10 000), HLG rows absolute nits (1.0). The
    /// old configured `1000.0` matched none of them.
    #[test]
    fn curve_input_scale_matches_row_convention() {
        assert_eq!(
            curve_input_scale_nits(&buf_with_transfer(TransferFunction::Linear)),
            203.0
        );
        assert_eq!(
            curve_input_scale_nits(&buf_with_transfer(TransferFunction::Srgb)),
            203.0
        );
        assert_eq!(
            curve_input_scale_nits(&buf_with_transfer(TransferFunction::Pq)),
            10_000.0
        );
        assert_eq!(
            curve_input_scale_nits(&buf_with_transfer(TransferFunction::Hlg(
                zenpixels::HlgMode::Scene
            ))),
            1.0
        );
    }

    /// Pin the physical-unit contract of current zentone main.
    #[test]
    fn bt2446c_current_main_white_and_transfer_scale_controls() {
        use ultrahdr_core::color::transfer::{hlg_ootf_inv, pq_oetf};
        use zentone::LumaToneMap as _;
        let curve = Bt2446C::new(203.0, 100.0);
        let white = curve.map_luma(1.0);
        assert!((white - 0.9).abs() < 0.02, "SDR diffuse white: {white}");
        let hlg_white = linear_srgb::default::linear_to_hlg(hlg_ootf_inv(203.0, 1000.0));
        for (transfer, encoded) in [
            (TransferFunction::Linear, 1.0),
            (TransferFunction::Srgb, 1.0),
            (TransferFunction::Pq, pq_oetf(203.0 / 10_000.0)),
            (TransferFunction::Hlg(zenpixels::HlgMode::Scene), hlg_white),
        ] {
            let samples = [encoded, encoded, encoded, 1.0];
            let bytes = samples.iter().flat_map(|f| f.to_ne_bytes()).collect();
            let desc = zenpixels::PixelFormat::RGBAF32_LINEAR
                .with_transfer(transfer)
                .unwrap();
            let hdr = PixelBuffer::from_bytes(bytes, 1, 1, desc).unwrap();
            let mut row = [0.0; 4];
            extract_hdr_row_rgba_linear(&hdr, 0, &mut row);
            let scale = curve_input_scale_nits(&hdr);
            assert!(
                (row[0] * scale - 203.0).abs() < 0.02,
                "{transfer:?}: {row:?}"
            );
            let mapped = Bt2446C::new(scale, 100.0).map_luma(row[0]);
            assert!(
                (mapped - white).abs() < 2e-4,
                "{transfer:?}: {mapped} vs {white}"
            );
        }
        for nits in [0.0, 1.0, 10.0, 69.81, 100.0, 203.0, 1000.0] {
            let back = curve.inverse_tone_curve(curve.tone_curve(nits));
            assert!((back - nits).abs() < 1e-2, "{nits} -> {back}");
        }
        assert!(curve.map_luma(4.0) > white);
        assert!((curve.map_luma(0.05) - Bt2446C::new(1000.0, 203.0).map_luma(0.05)).abs() > 0.1);
    }
}

#[cfg(test)]
mod banded_ultrahdr_tests {
    use super::*;
    use crate::encoder::ChromaSubsampling;

    #[test]
    fn banded_hdr_and_sdr_encode_matches_single_slab() {
        let (w, h) = (16u32, 16u32);
        let fmt = zenpixels::PixelFormat::RGBAF32_LINEAR;
        let mut hdr_slab = PixelBuffer::new(w, h, fmt.clone()).unwrap();
        let mut hdr_banded =
            PixelBuffer::new_banded(w, h, fmt, zenpixels::BandSizing::RowsPerBand(5)).unwrap();
        assert!(hdr_banded.as_strided().is_none());
        for y in 0..h {
            let mut row = Vec::with_capacity((w as usize) * 16);
            for x in 0..w {
                let r = (x as f32 / 15.0) * 2.5;
                let g = (y as f32 / 15.0) * 1.5;
                let b = 0.25f32;
                let a = 1.0f32;
                for v in [r, g, b, a] {
                    row.extend_from_slice(&v.to_le_bytes());
                }
            }
            hdr_slab.as_view_mut().row_mut(y).copy_from_slice(&row);
            hdr_banded.as_view_mut().row_mut(y).copy_from_slice(&row);
        }

        // Exercise encode_ultrahdr (calls linear_f32_to_srgb_rgba8 + encode_with_gainmap)
        let enc_cfg = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
        let gm_cfg = GainMapConfig::default();
        let tm_cfg = ToneMapConfig::default();
        let j_slab =
            encode_ultrahdr(&hdr_slab, &gm_cfg, &tm_cfg, &enc_cfg, 75.0, Unstoppable).unwrap();
        let j_band =
            encode_ultrahdr(&hdr_banded, &gm_cfg, &tm_cfg, &enc_cfg, 75.0, Unstoppable).unwrap();
        assert_eq!(j_slab, j_band);

        // Exercise encode_ultrahdr_luma (calls extract_hdr_row_rgba_linear)
        let l_slab = encode_ultrahdr_luma(&hdr_slab).unwrap();
        let l_band = encode_ultrahdr_luma(&hdr_banded).unwrap();
        assert_eq!(l_slab, l_band);

        // Exercise linear_f32_to_srgb_rgba8 + encode_sdr_base directly on banded buffers
        let sdr_from_band = linear_f32_to_srgb_rgba8(&hdr_banded).unwrap();
        let mut sdr_banded = PixelBuffer::new_banded(
            w,
            h,
            sdr_from_band.format().clone(),
            zenpixels::BandSizing::RowsPerBand(5),
        )
        .unwrap();
        sdr_banded
            .as_view_mut()
            .copy_from(sdr_from_band.as_view())
            .unwrap();
        assert!(sdr_banded.as_strided().is_none());
        let (gm, meta) = compute_gainmap(&hdr_banded, &sdr_banded, &gm_cfg, Unstoppable).unwrap();
        let w_slab =
            encode_with_gainmap(&sdr_from_band, &gm, &meta, &enc_cfg, 75.0, Unstoppable).unwrap();
        let w_band =
            encode_with_gainmap(&sdr_banded, &gm, &meta, &enc_cfg, 75.0, Unstoppable).unwrap();
        assert_eq!(w_slab, w_band);
    }

    #[test]
    fn assemble_ultrahdr_jpeg_formats_icc_rgb_gainmap_and_bounds() {
        use super::{
            GainMap, GainMapEncodingFormat, assemble_ultrahdr_jpeg, check_ultrahdr_gain_len,
            check_ultrahdr_total_len, encode_gainmap_jpeg, map_iso_serialize_err,
            try_reserve_ultrahdr_output,
        };
        use crate::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout};
        use enough::Unstoppable;

        let base = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
            .encode_bytes(&[120u8; 8 * 8 * 3], 8, 8, PixelLayout::Rgb8Srgb)
            .unwrap();
        let rgb_gm = GainMap {
            data: vec![128u8; 4 * 4 * 3],
            width: 4,
            height: 4,
            channels: 3,
        };
        let gm_jpeg = encode_gainmap_jpeg(&rgb_gm, 80.0, &Unstoppable).unwrap();
        let meta = ultrahdr_core::GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap();

        // Xmp-only (no ISO primary marker) and no ICC.
        let xmp_only = assemble_ultrahdr_jpeg(
            &base,
            &gm_jpeg,
            &meta,
            Vec::new(),
            GainMapEncodingFormat::Xmp,
        )
        .unwrap();
        assert!(xmp_only.starts_with(&[0xFF, 0xD8]));

        // Both XMP + ISO with an ICC payload.
        let with_icc = assemble_ultrahdr_jpeg(
            &base,
            &gm_jpeg,
            &meta,
            vec![0xAA; 32],
            GainMapEncodingFormat::Both,
        )
        .unwrap();
        assert!(with_icc.len() > xmp_only.len());

        // Missing SOI rejected on base and gainmap.
        assert!(
            assemble_ultrahdr_jpeg(
                b"nope",
                &gm_jpeg,
                &meta,
                Vec::new(),
                GainMapEncodingFormat::Xmp
            )
            .is_err()
        );
        assert!(
            assemble_ultrahdr_jpeg(
                &base,
                b"nope",
                &meta,
                Vec::new(),
                GainMapEncodingFormat::Xmp
            )
            .is_err()
        );

        // Oversized ICC rejected.
        assert!(
            assemble_ultrahdr_jpeg(
                &base,
                &gm_jpeg,
                &meta,
                vec![0u8; 255 * 65_519 + 1],
                GainMapEncodingFormat::Iso21496,
            )
            .is_err()
        );

        // Overflow, MPF limit, allocation failure, and ISO serialize error helpers.
        assert!(check_ultrahdr_gain_len(usize::MAX, 1).is_err());
        assert!(check_ultrahdr_total_len(usize::MAX, 1, 10).is_err());
        assert!(check_ultrahdr_total_len(u32::MAX as usize, 1, 10).is_err());
        assert!(check_ultrahdr_total_len(10, 0, u32::MAX as usize + 1).is_err());
        assert!(try_reserve_ultrahdr_output(usize::MAX).is_err());
        let iso_err = map_iso_serialize_err(zenmeta::gainmap::GainMapParseError::Allocation);
        assert!(iso_err.to_string().contains("allocation") || !iso_err.to_string().is_empty());
    }
}
