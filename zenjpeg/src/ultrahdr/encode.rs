//! UltraHDR encoding workflow helpers.
//!
//! Provides high-level functions for encoding UltraHDR JPEGs from HDR
//! source images. Inputs are [`zenpixels::PixelBuf`] (re-exported here
//! as [`super::UhdrRawImage`] for back-compat).

use super::{GainMap, GainMapConfig, GainMapEncodingFormat, pixel_buf_from_vec, pixel_format_for};
use crate::container::xmp::{create_xmp_app1_marker, generate_gainmap_xmp, generate_primary_xmp};
use crate::decode::SegmentType;
use crate::encode::extras::EncoderSegments;
use crate::encoder::{EncoderConfig, PixelLayout};
use crate::error::{Error, Result};
use alloc::borrow::Cow;
use enough::{Stop, Unstoppable};
use zenmeta::gainmap::{
    ISO_21496_1_PRIMARY_APP2_BODY, Iso21496Format,
    serialize_iso21496_metadata as serialize_iso21496_fmt,
};
use zenpixels::{GainMapMetadata, Nits, PixelBuf, Primaries, SampleLayout, Transfer};
use zenpixels_convert::gainmap::{
    GainMapDownsample, GainMapExtractConfig, GainMapRowExtractor, LinearInputChannels,
    extract_gain_map_only,
};
use zentone::Bt2446C;
use zentone::gainmap::{LumaGainMapSplitter, LumaToneMap, SplitConfig, SplitStats};

fn to_extract_config(config: &GainMapConfig) -> GainMapExtractConfig {
    GainMapExtractConfig::default()
        .with_scale_factor(config.scale_factor())
        .with_downsample(GainMapDownsample::Point)
        .with_multi_channel(config.multi_channel())
        .with_boost_range_linear(config.min_boost(), config.max_boost())
        .with_gamma(config.gamma())
        .with_offsets(config.base_offset(), config.alternate_offset())
        .with_headroom_boost_linear(config.base_hdr_headroom(), config.alternate_hdr_headroom())
}

/// Compute an 8-bit gain map and its ISO 21496-1 metadata from an `(hdr, sdr)` pair.
pub fn compute_gainmap(
    hdr: &PixelBuf,
    sdr: &PixelBuf,
    config: &GainMapConfig,
    stop: impl Stop,
) -> Result<(GainMap, GainMapMetadata)> {
    let extract_cfg = to_extract_config(config);
    let pulse = how_far::StopOnly::borrowed(&stop);
    let (gm_buf, metadata) =
        extract_gain_map_only(&sdr.as_view(), &hdr.as_view(), &extract_cfg, Some(&pulse)).map_err(
            |e| {
                if let Some(reason) = how_far::AsStopReason::as_stop_reason(e.error()) {
                    Error::from(reason)
                } else {
                    Error::decode_error(e.to_string())
                }
            },
        )?;
    let width = gm_buf.width();
    let height = gm_buf.height();
    let channels = if config.multi_channel() { 3 } else { 1 };
    let view = gm_buf.as_view();
    let mut data = Vec::with_capacity(width as usize * height as usize * usize::from(channels));
    for y in 0..height {
        data.extend_from_slice(view.row(y));
    }
    Ok((
        GainMap {
            width,
            height,
            channels,
            data,
        },
        metadata,
    ))
}

/// Encode an HDR image as UltraHDR JPEG.
///
/// Accepts HDR inputs directly in linear/PQ/HLG `RGBF32`, `RGBAF32`, `RGBF16`,
/// `RGBAF16`, or 8-bit layouts without requiring callers to pad 3-channel RGB
/// inputs to RGBA.
///
/// Performs the full UltraHDR encoding workflow:
/// 1. Tonemap HDR to BT.709 sRGB8 via ITU-R BT.2446 Method A (`zenpixels-convert`)
/// 2. Compute gain map from HDR/SDR pair
/// 3. Encode SDR base image with jpegli
/// 4. Encode gain map as JPEG
/// 5. Generate XMP and ISO 21496-1 metadata
/// 6. Assemble final UltraHDR JPEG with MPF structure
pub fn encode_ultrahdr(
    hdr: &PixelBuf,
    gainmap_config: &GainMapConfig,
    encoder_config: &EncoderConfig,
    gainmap_quality: f32,
    stop: impl Stop,
) -> Result<Vec<u8>> {
    let sdr = tonemap_to_pixel_buffer(hdr, Primaries::Bt709)?;
    stop.check()?;

    let (gainmap, metadata) = compute_gainmap(hdr, &sdr, gainmap_config, &stop)?;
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

/// Encode an HDR image as Ultra HDR JPEG using a caller-supplied tone curve.
///
/// Derives the SDR base via zentone's [`LumaGainMapSplitter`] (luma-only,
/// chromaticity-preserving) around the supplied curve, then quantizes the
/// gain map inline via `zenpixels-convert`. Accepts any [`LumaToneMap`] from
/// `zentone` (`Bt2446B` / `Bt2446C`, `Bt2408`, `FilmicSpline`, `Mobius`, …).
///
/// `gainmap_config.multi_channel()` MUST be `false` (the splitter is
/// single-channel by design). Multi-channel callers use [`encode_ultrahdr`].
pub fn encode_ultrahdr_with_curve<C: LumaToneMap>(
    hdr: &PixelBuf,
    curve: &C,
    gainmap_config: &GainMapConfig,
    encoder_config: &EncoderConfig,
    gainmap_quality: f32,
    stop: impl Stop,
) -> Result<Vec<u8>> {
    if gainmap_config.multi_channel() {
        return Err(Error::unsupported_feature(
            "encode_ultrahdr_with_curve does not support multi-channel gain maps; \
             use encode_ultrahdr with separate HDR/SDR images instead",
        ));
    }

    let (sdr_linear, gainmap, metadata) =
        split_and_compute_gainmap(hdr, curve, gainmap_config, &stop)?;
    stop.check()?;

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
/// [`GainMapRowExtractor`] quantizes gain-map bytes from the `(SDR, HDR)` pair.
fn split_and_compute_gainmap<C: LumaToneMap>(
    hdr: &PixelBuf,
    curve: &C,
    gainmap_config: &GainMapConfig,
    stop: &impl Stop,
) -> Result<(PixelBuf, GainMap, GainMapMetadata)> {
    let width = hdr.width();
    let height = hdr.height();
    let hdr_gamut = primaries(hdr.format());

    let split_cfg = SplitConfig::new()
        .with_primaries(hdr_gamut)
        .with_offsets(
            gainmap_config.base_offset(),
            gainmap_config.alternate_offset(),
        )
        .with_gain_bounds(
            gainmap_config.min_boost().log2(),
            gainmap_config.max_boost().log2(),
        );

    let splitter = LumaGainMapSplitter::new(curve, split_cfg);

    let sdr_fmt = pixel_format_for(SampleLayout::RGBAF32, hdr_gamut, Transfer::Linear)?;
    let mut sdr_buffer =
        PixelBuf::new(width, height, sdr_fmt).map_err(ultrahdr_to_zenjpeg_error)?;

    let w = width as usize;
    let scale = u32::from(gainmap_config.scale_factor().max(1));
    let gm_width = width.div_ceil(scale);
    let gm_height = height.div_ceil(scale);
    let gm_w = gm_width as usize;

    let mut gainmap = GainMap::new(gm_width, gm_height)?;
    let extract_cfg = to_extract_config(gainmap_config);
    let mut extractor = GainMapRowExtractor::from_config(&extract_cfg, hdr_gamut)
        .map_err(ultrahdr_to_zenjpeg_error)?;

    let mut hdr_row = vec![0.0_f32; w * 4];
    let mut sdr_row = vec![0.0_f32; w * 4];
    let mut gain_row = vec![0.0_f32; w];
    let mut stats = SplitStats::default();

    // Subsampled HDR + SDR rows fed to GainMapRowExtractor at gain-map resolution.
    let mut hdr_gm_row = vec![0.0_f32; gm_w * 4];
    let mut sdr_gm_row = vec![0.0_f32; gm_w * 4];

    // Reverse-map: which HDR row index does each gain-map row pull from?
    let mut gy_for_y: Vec<Option<u32>> = vec![None; height as usize];
    for gy in 0..gm_height {
        let y = (gy * scale + scale / 2).min(height - 1);
        gy_for_y[y as usize] = Some(gy);
    }

    for y in 0..height {
        stop.check()?;
        extract_hdr_row_rgba_linear(hdr, y, &mut hdr_row);

        splitter.split_row(&hdr_row, &mut sdr_row, &mut gain_row, 4, &mut stats);

        let mut sdr_slice = sdr_buffer.as_view_mut();
        let dst = sdr_slice.row_mut(y);
        let row_bytes: &[u8] = bytemuck::cast_slice(&sdr_row[..w * 4]);
        dst[..row_bytes.len()].copy_from_slice(row_bytes);

        if let Some(gy) = gy_for_y[y as usize] {
            for gx in 0..gm_w {
                let x = ((gx as u32 * scale + scale / 2).min(width - 1)) as usize;
                let src_off = x * 4;
                let dst_off = gx * 4;
                hdr_gm_row[dst_off..dst_off + 4].copy_from_slice(&hdr_row[src_off..src_off + 4]);
                sdr_gm_row[dst_off..dst_off + 4].copy_from_slice(&sdr_row[src_off..src_off + 4]);
            }
            let row_start = gy as usize * gm_w;
            let row_end = row_start + gm_w;
            extractor
                .encode_row_linear_f32(
                    &sdr_gm_row,
                    &hdr_gm_row,
                    LinearInputChannels::Rgba,
                    SampleLayout::GRAY8,
                    &mut gainmap.data[row_start..row_end],
                )
                .map_err(ultrahdr_to_zenjpeg_error)?;
        }
    }

    let metadata = extractor.build_metadata_widening_headroom();
    Ok((sdr_buffer, gainmap, metadata))
}

#[inline]
fn hlg_eotf_1000(c: f32) -> f32 {
    1000.0 * linear_srgb::default::hlg_to_linear(c).max(0.0).powf(1.2)
}

/// Read one HDR row, linearize via the descriptor's transfer function, and
/// emit interleaved RGBA f32 (alpha forced to 1.0 — the gain map flow is
/// alpha-agnostic). Supports `RGBA8`, `RGB8`, `RGBAF32`, `RGBF32`, `RGBAF16`, `RGBF16`, `GRAY8`.
fn extract_hdr_row_rgba_linear(hdr: &PixelBuf, y: u32, out: &mut [f32]) {
    use linear_srgb::default::{pq_to_linear, srgb_to_linear};

    let slice = hdr.as_view();
    let desc = slice.format();
    let format = desc.layout();
    let trc = transfer(desc);
    let data = slice.row(y);
    let width = slice.width() as usize;

    let linearize = |c: f32| -> f32 {
        match trc {
            Transfer::Srgb => srgb_to_linear(c),
            Transfer::Linear => c,
            Transfer::Pq => pq_to_linear(c),
            Transfer::Hlg(_) => hlg_eotf_1000(c),
            _ => srgb_to_linear(c),
        }
    };

    for x in 0..width {
        let (r, g, b) = match format {
            SampleLayout::RGBA8 => {
                let i = x * 4;
                (
                    data[i] as f32 / 255.0,
                    data[i + 1] as f32 / 255.0,
                    data[i + 2] as f32 / 255.0,
                )
            }
            SampleLayout::RGB8 => {
                let i = x * 3;
                (
                    data[i] as f32 / 255.0,
                    data[i + 1] as f32 / 255.0,
                    data[i + 2] as f32 / 255.0,
                )
            }
            SampleLayout::RGBAF32 => {
                let i = x * 16;
                (
                    f32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]),
                    f32::from_le_bytes([data[i + 4], data[i + 5], data[i + 6], data[i + 7]]),
                    f32::from_le_bytes([data[i + 8], data[i + 9], data[i + 10], data[i + 11]]),
                )
            }
            SampleLayout::RGBF32 => {
                let i = x * 12;
                (
                    f32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]),
                    f32::from_le_bytes([data[i + 4], data[i + 5], data[i + 6], data[i + 7]]),
                    f32::from_le_bytes([data[i + 8], data[i + 9], data[i + 10], data[i + 11]]),
                )
            }
            SampleLayout::RGBAF16 => {
                let i = x * 8;
                (
                    zenpixels::F16Sample::from_le_bytes([data[i], data[i + 1]]).to_f32(),
                    zenpixels::F16Sample::from_le_bytes([data[i + 2], data[i + 3]]).to_f32(),
                    zenpixels::F16Sample::from_le_bytes([data[i + 4], data[i + 5]]).to_f32(),
                )
            }
            SampleLayout::RGBF16 => {
                let i = x * 6;
                (
                    zenpixels::F16Sample::from_le_bytes([data[i], data[i + 1]]).to_f32(),
                    zenpixels::F16Sample::from_le_bytes([data[i + 2], data[i + 3]]).to_f32(),
                    zenpixels::F16Sample::from_le_bytes([data[i + 4], data[i + 5]]).to_f32(),
                )
            }
            SampleLayout::GRAY8 => {
                let v = data[x] as f32 / 255.0;
                (v, v, v)
            }
            _ => (0.0, 0.0, 0.0),
        };

        let (lr, lg, lb) = match format {
            SampleLayout::RGBAF32
            | SampleLayout::RGBF32
            | SampleLayout::RGBAF16
            | SampleLayout::RGBF16 => (linearize(r), linearize(g), linearize(b)),
            _ => match trc {
                Transfer::Linear => (r, g, b),
                _ => (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b)),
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
pub fn encode_ultrahdr_luma(hdr: &PixelBuf) -> Result<Vec<u8>> {
    use crate::encoder::ChromaSubsampling;
    let scale = curve_input_scale_nits(hdr);
    encode_ultrahdr_with_curve(
        hdr,
        &Bt2446C::new(
            Nits::new_positive_or_panic(scale),
            Nits::new_positive_or_panic(100.0),
        ),
        &GainMapConfig::default(),
        &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
        75.0,
        Unstoppable,
    )
}

/// What luma value `1.0` means, in cd/m², for the linearized rows
/// [`extract_hdr_row_rgba_linear`] produces from this input:
///
/// - Linear float and 8-bit sRGB rows are SDR-white-relative (`1.0` = 203 cd/m²).
/// - PQ rows come out of `pq_to_linear` PQ-normalized (`1.0` = 10 000 cd/m²).
/// - HLG rows come out of `hlg_eotf_1000` in absolute display nits (scale `1.0`).
fn curve_input_scale_nits(hdr: &PixelBuf) -> f32 {
    match transfer(hdr.format()) {
        Transfer::Pq => 10_000.0,
        Transfer::Hlg(_) => 1.0,
        _ => 203.0,
    }
}

/// Convert a linear-light f32 RGBA `PixelBuf` to an sRGB-encoded RGBA8 `PixelBuf`.
fn linear_f32_to_srgb_rgba8(sdr_linear: &PixelBuf) -> Result<PixelBuf> {
    let slice = sdr_linear.as_view();
    let width = slice.width();
    let height = slice.height();

    let mut out = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for y in 0..height {
        let bytes = slice.row(y);
        for x in 0..width as usize {
            let idx = x * 16;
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
    pixel_buf_from_vec(
        out,
        width,
        height,
        SampleLayout::RGBA8,
        primaries(sdr_linear.format()),
        Transfer::Srgb,
    )
}

/// Encode SDR image with pre-computed gain map.
///
/// Uses [`GainMapEncodingFormat::Both`] for maximum compatibility.
pub fn encode_with_gainmap(
    sdr: &PixelBuf,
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
    sdr: &PixelBuf,
    gainmap: &GainMap,
    metadata: &GainMapMetadata,
    encoder_config: &EncoderConfig,
    gainmap_quality: f32,
    metadata_format: GainMapEncodingFormat,
    stop: impl Stop,
) -> Result<Vec<u8>> {
    let gainmap_jpeg = encode_gainmap_jpeg(gainmap, gainmap_quality, &stop)?;
    stop.check()?;

    let metadata_markers = build_gainmap_metadata_markers(metadata, metadata_format)?;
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
) -> Result<Vec<u8>> {
    use crate::container::mpf::create_mpf_header;

    let soi = [0xFF, 0xD8];
    let base = base_jpeg
        .strip_prefix(&soi)
        .ok_or_else(|| Error::decode_error("Not a valid JPEG".into()))?;
    let gain = gainmap_jpeg
        .strip_prefix(&soi)
        .ok_or_else(|| Error::decode_error("Not a valid JPEG".into()))?;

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
        return Err(Error::decode_error(
            "ICC exceeds JPEG APP2 chunk limits".into(),
        ));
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
    sdr: &PixelBuf,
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

/// Tonemap HDR to a target-gamut sRGB8 `PixelBuf` via `zenpixels-convert` BT.2446A.
fn tonemap_to_pixel_buffer(hdr: &PixelBuf, target_gamut: Primaries) -> Result<PixelBuf> {
    use zenpixels_convert::{Bt2446A, ConvertPolicy, PixelConvertExt as _};
    let dst_fmt = super::pixel_format_for(SampleLayout::RGBA8, target_gamut, Transfer::Srgb)?;
    let policy = ConvertPolicy::display_sdr_bt2408()
        .with_tone_mapper(alloc::sync::Arc::new(Bt2446A::pipeline_managed()));
    hdr.convert_to(&dst_fmt, &policy)
        .map_err(ultrahdr_to_zenjpeg_error)
}

/// Build the gain-map secondary's metadata APP markers (XMP APP1 and/or
/// ISO 21496-1 APP2) in canonical order.
fn build_gainmap_metadata_markers(
    metadata: &GainMapMetadata,
    format: GainMapEncodingFormat,
) -> Result<Vec<Vec<u8>>> {
    let mut markers = Vec::with_capacity(2);
    if matches!(
        format,
        GainMapEncodingFormat::Xmp | GainMapEncodingFormat::Both
    ) {
        let xmp =
            generate_gainmap_xmp(metadata).map_err(|err| Error::decode_error(err.to_string()))?;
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

fn check_ultrahdr_gain_len(gainmap_len: usize, gain_markers_len: usize) -> Result<usize> {
    gainmap_len
        .checked_add(gain_markers_len)
        .ok_or_else(|| Error::size_overflow("Ultra HDR gain map size overflow"))
}

fn check_ultrahdr_total_len(
    base_jpeg_len: usize,
    header_len: usize,
    gain_len: usize,
) -> Result<(usize, usize)> {
    let base_len = base_jpeg_len
        .checked_add(header_len)
        .ok_or_else(|| Error::size_overflow("Ultra HDR base JPEG size overflow"))?;
    if base_len > u32::MAX as usize || gain_len > u32::MAX as usize {
        return Err(Error::decode_error(
            "Ultra HDR JPEG exceeds MPF limits".into(),
        ));
    }
    let total_len = check_ultrahdr_gain_len(base_len, gain_len)?;
    Ok((base_len, total_len))
}

fn try_reserve_ultrahdr_output(total_len: usize) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(total_len)
        .map_err(|_| Error::allocation_failed(total_len, "Ultra HDR assembly output"))?;
    Ok(result)
}

fn map_iso_serialize_err(err: zenmeta::gainmap::GainMapParseError) -> Error {
    Error::decode_error(err.to_string())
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
    sdr: &PixelBuf,
    config: &EncoderConfig,
    gainmap_segments: EncoderSegments,
    stop: impl Stop,
) -> Result<Vec<u8>> {
    let format = sdr.format().layout();
    let layout = match format {
        SampleLayout::RGBA8 => PixelLayout::Rgba8Srgb,
        SampleLayout::RGB8 => PixelLayout::Rgb8Srgb,
        _ => {
            return Err(Error::unsupported_feature(
                "SDR PixelBuf must be RGBA8 or RGB8 for UltraHDR encoding",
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
    for seg in config
        .get_segments()
        .into_iter()
        .flat_map(EncoderSegments::segments)
    {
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
    let self_tagged_color = matches!(
        config.color_mode,
        crate::encode::encoder_types::ColorMode::Xyb { .. }
            | crate::encode::encoder_types::ColorMode::QYbr { .. }
    );
    if self_tagged_color {
        // XYB / QYbr write their own ICC profile and convert their input as sRGB:
        // another profile would be a second, conflicting ICC set.
        if segments.has(SegmentType::Icc) || base_icc_profile(sdr)?.is_some() {
            return Err(Error::unsupported_feature(
                "an XYB/QYbr UltraHDR SDR base takes sRGB pixels and no caller ICC profile \
                 (it writes its own); convert the base to sRGB or encode it as YCbCr",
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

fn primaries(spec: &zenpixels::PixelFormat) -> Primaries {
    match spec.color() {
        zenpixels::ColorSpace::Rgb { primaries, .. } => *primaries,
        _ => Primaries::Unknown,
    }
}

fn transfer(spec: &zenpixels::PixelFormat) -> Transfer {
    match spec.color() {
        zenpixels::ColorSpace::Rgb { transfer, .. }
        | zenpixels::ColorSpace::Gray { transfer, .. } => *transfer,
        _ => Transfer::Unknown,
    }
}

/// The ICC profile an SDR base needs so readers do not take it for sRGB:
/// none for BT.709 primaries with the sRGB transfer (the colour every reader
/// assumes for an untagged JPEG) or unknown primaries (nothing to state); a
/// bundled profile otherwise, including BT.709 primaries with the BT.709
/// transfer, whose curve differs from sRGB's; an error when none exists, since
/// the base would be mislabelled. A caller with another colour supplies its
/// profile in the `EncoderConfig` segments instead.
fn base_icc_profile(sdr: &PixelBuf) -> Result<Option<Cow<'static, [u8]>>> {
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
    let srgb_like_transfer = matches!(transfer(desc), Transfer::Srgb | Transfer::Unknown);
    if primaries(desc) == Primaries::Unknown
        || (primaries(desc) == Primaries::Bt709 && srgb_like_transfer)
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

    fn buf_with_transfer(transfer: Transfer) -> PixelBuf {
        let px: [f32; 4] = [0.5, 0.5, 0.5, 1.0];
        let bytes: Vec<u8> = px.iter().flat_map(|f| f.to_ne_bytes()).collect();
        let desc = zenpixels::PixelFormat::RGBAF32_LINEAR
            .with_transfer(transfer)
            .unwrap();
        PixelBuf::from_bytes(bytes, 1, 1, desc).expect("fixture")
    }

    #[test]
    fn bt709_base_is_tagged_only_when_its_curve_is_not_srgb() {
        let base = |transfer| {
            let desc = zenpixels::PixelFormat::RGBA8_SRGB
                .with_primaries(Primaries::Bt709)
                .unwrap()
                .with_transfer(transfer)
                .unwrap();
            PixelBuf::from_bytes(alloc::vec![128u8; 4], 1, 1, desc).expect("fixture")
        };
        assert!(base_icc_profile(&base(Transfer::Srgb)).unwrap().is_none());
        let icc = base_icc_profile(&base(Transfer::Bt709))
            .unwrap()
            .expect("a BT.709-transfer base needs a profile");
        assert_eq!(
            zenpixels::Cicp::from_icc(&icc),
            Some(zenpixels::Cicp::new(1, 1, 0, true))
        );
    }

    #[test]
    fn curve_input_scale_matches_row_convention() {
        assert_eq!(
            curve_input_scale_nits(&buf_with_transfer(Transfer::Linear)),
            203.0
        );
        assert_eq!(
            curve_input_scale_nits(&buf_with_transfer(Transfer::Srgb)),
            203.0
        );
        assert_eq!(
            curve_input_scale_nits(&buf_with_transfer(Transfer::Pq)),
            10_000.0
        );
        assert_eq!(
            curve_input_scale_nits(&buf_with_transfer(Transfer::Hlg(zenpixels::HlgMode::Scene))),
            1.0
        );
    }

    /// Pin the physical-unit contract of zentone 0.3.
    #[test]
    fn bt2446c_current_main_white_and_transfer_scale_controls() {
        use zentone::gainmap::LumaToneMap as _;
        let nits = |v: f32| Nits::new_positive_or_panic(v);
        let curve = Bt2446C::new(nits(203.0), nits(100.0));
        let white = curve.map_luma(1.0);
        assert!((white - 0.9).abs() < 0.02, "SDR diffuse white: {white}");
        let hlg_white = linear_srgb::default::linear_to_hlg((203.0_f32 / 1000.0).powf(1.0 / 1.2));
        for (trc, encoded) in [
            (Transfer::Linear, 1.0),
            (Transfer::Srgb, 1.0),
            (
                Transfer::Pq,
                linear_srgb::default::linear_to_pq(203.0 / 10_000.0),
            ),
            (Transfer::Hlg(zenpixels::HlgMode::Scene), hlg_white),
        ] {
            let samples = [encoded, encoded, encoded, 1.0];
            let bytes = samples.iter().flat_map(|f| f.to_ne_bytes()).collect();
            let desc = zenpixels::PixelFormat::RGBAF32_LINEAR
                .with_transfer(trc)
                .unwrap();
            let hdr = PixelBuf::from_bytes(bytes, 1, 1, desc).unwrap();
            let mut row = [0.0; 4];
            extract_hdr_row_rgba_linear(&hdr, 0, &mut row);
            let scale = curve_input_scale_nits(&hdr);
            assert!((row[0] * scale - 203.0).abs() < 0.02, "{trc:?}: {row:?}");
            let mapped = Bt2446C::new(nits(scale), nits(100.0)).map_luma(row[0]);
            assert!(
                (mapped - white).abs() < 2e-4,
                "{trc:?}: {mapped} vs {white}"
            );
        }
        for v in [0.0, 1.0, 10.0, 69.81, 100.0, 203.0, 1000.0] {
            let back = curve.unmap_nits(curve.map_nits(v));
            assert!((back - v).abs() < 1e-2, "{v} -> {back}");
        }
        assert!(curve.map_luma(4.0) > white);
        assert!(
            (curve.map_luma(0.05) - Bt2446C::new(nits(1000.0), nits(203.0)).map_luma(0.05)).abs()
                > 0.1
        );

        // Exercise every layout and transfer arm of extract_hdr_row_rgba_linear.
        let mut row = [0.0_f32; 4];
        for (layout, trc) in [
            (SampleLayout::RGBA8, Transfer::Srgb),
            (SampleLayout::RGBA8, Transfer::Linear),
            (SampleLayout::RGB8, Transfer::Srgb),
            (SampleLayout::GRAY8, Transfer::Srgb),
            (SampleLayout::RGBF32, Transfer::Linear),
            (SampleLayout::RGBAF16, Transfer::Linear),
            (SampleLayout::RGBF16, Transfer::Bt709),
            (SampleLayout::BGRA8, Transfer::Srgb),
        ] {
            let bpp = layout.bytes_per_pixel();
            let buf =
                pixel_buf_from_vec(vec![0u8; bpp], 1, 1, layout, Primaries::Bt709, trc).unwrap();
            extract_hdr_row_rgba_linear(&buf, 0, &mut row);
            assert_eq!(row[3], 1.0);
        }
    }
}

#[cfg(test)]
mod banded_ultrahdr_tests {
    use super::*;
    use crate::encoder::ChromaSubsampling;

    #[test]
    fn banded_hdr_and_sdr_encode_matches_single_slab() {
        // Compare storage layouts under one backend, even during dispatch permutation tests.
        let _guard = archmage::testing::lock_token_testing();
        let (w, h) = (16u32, 16u32);
        let fmt = zenpixels::PixelFormat::RGBAF32_LINEAR;
        let mut hdr_slab = PixelBuf::new(w, h, fmt.clone()).unwrap();
        let mut hdr_banded =
            PixelBuf::new_banded(w, h, fmt, zenpixels::BandSizing::RowsPerBand(5)).unwrap();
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

        // Exercise encode_ultrahdr
        let enc_cfg = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
        let gm_cfg = GainMapConfig::default();
        let j_slab = encode_ultrahdr(&hdr_slab, &gm_cfg, &enc_cfg, 75.0, Unstoppable).unwrap();
        let j_band = encode_ultrahdr(&hdr_banded, &gm_cfg, &enc_cfg, 75.0, Unstoppable).unwrap();
        assert_eq!(j_slab, j_band);

        // Exercise encode_ultrahdr_luma (calls extract_hdr_row_rgba_linear)
        let l_slab = encode_ultrahdr_luma(&hdr_slab).unwrap();
        let l_band = encode_ultrahdr_luma(&hdr_banded).unwrap();
        assert_eq!(l_slab, l_band);

        // Exercise linear_f32_to_srgb_rgba8 + encode_sdr_base directly on banded buffers
        let sdr_from_band = linear_f32_to_srgb_rgba8(&hdr_banded).unwrap();
        let mut sdr_banded = PixelBuf::new_banded(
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
        let meta = GainMapMetadata::sdr_to_hdr_stops(2.0).unwrap();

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

        // Exercise compute_gainmap stop, multi-channel compute_gainmap, and encode_ultrahdr_with_curve rejection.
        struct AlwaysStop;
        impl Stop for AlwaysStop {
            fn check(&self) -> core::result::Result<(), enough::StopReason> {
                Err(enough::StopReason::Cancelled)
            }
        }
        let hdr = PixelBuf::new(4, 4, zenpixels::PixelFormat::RGBAF32_LINEAR).unwrap();
        let sdr = PixelBuf::new(4, 4, zenpixels::PixelFormat::RGBA8_SRGB).unwrap();
        let mc_cfg = GainMapConfig::new().with_multi_channel(true);
        let (mc_gm, _) = compute_gainmap(&hdr, &sdr, &mc_cfg, Unstoppable).unwrap();
        assert_eq!(mc_gm.channels, 3);
        assert!(compute_gainmap(&hdr, &sdr, &mc_cfg, AlwaysStop).is_err());
        let bad_sdr = PixelBuf::new(2, 2, zenpixels::PixelFormat::RGBA8_SRGB).unwrap();
        assert!(compute_gainmap(&hdr, &bad_sdr, &mc_cfg, Unstoppable).is_err());
        let curve = Bt2446C::new(
            Nits::new_positive_or_panic(203.0),
            Nits::new_positive_or_panic(100.0),
        );
        assert!(
            encode_ultrahdr_with_curve(
                &hdr,
                &curve,
                &mc_cfg,
                &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
                75.0,
                Unstoppable,
            )
            .is_err()
        );

        // Non-RGBA8/RGB8 SDR base is rejected by encode_sdr_base.
        let gray_sdr = PixelBuf::new(4, 4, zenpixels::PixelFormat::GRAY8_SRGB).unwrap();
        assert!(
            encode_with_gainmap(
                &gray_sdr,
                &mc_gm,
                &meta,
                &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
                75.0,
                Unstoppable,
            )
            .is_err()
        );

        // primaries() and transfer() return Unknown for non-RGB / untagged color spaces.
        assert_eq!(
            primaries(&zenpixels::PixelFormat::GRAY8_SRGB),
            Primaries::Unknown
        );
        let untagged_fmt = zenpixels::PixelFormat::new(
            SampleLayout::RGB8,
            zenpixels::ColorSpace::untagged(3, zenpixels::AlphaMode::None),
        )
        .unwrap();
        assert_eq!(primaries(&untagged_fmt), Primaries::Unknown);
        assert_eq!(transfer(&untagged_fmt), Transfer::Unknown);
        let untagged_sdr = PixelBuf::new(4, 4, untagged_fmt).unwrap();
        assert!(base_icc_profile(&untagged_sdr).unwrap().is_none());

        // QYbr UltraHDR SDR base succeeds with sRGB pixels + no ICC, and rejects caller ICC.
        let srgb_sdr = PixelBuf::new(16, 16, zenpixels::PixelFormat::RGB8_SRGB).unwrap();
        let qcfg = EncoderConfig::qybr(85.0, crate::encoder::QYbrSubsampling::ByQuarter);
        let ok = encode_sdr_base(&srgb_sdr, &qcfg, EncoderSegments::new(), Unstoppable);
        assert!(
            ok.is_ok(),
            "QYbr SDR base without ICC should succeed: {ok:?}"
        );
        let with_icc = EncoderSegments::new().set_icc(vec![0u8; 64]);
        let err = encode_sdr_base(&srgb_sdr, &qcfg, with_icc, Unstoppable);
        assert!(err.is_err(), "QYbr SDR base with caller ICC must fail");
    }

    #[test]
    fn encode_ultrahdr_direct_rgbf32_matches_rgbaf32() {
        let _guard = archmage::testing::lock_token_testing();
        let (w, h) = (16u32, 16u32);

        for gamut in [Primaries::Bt709, Primaries::DisplayP3, Primaries::Bt2020] {
            let mut rgb_bytes = Vec::with_capacity((w * h) as usize * 12);
            let mut rgba_bytes = Vec::with_capacity((w * h) as usize * 16);
            for y in 0..h {
                for x in 0..w {
                    let r = (x as f32 / 15.0) * 3.0;
                    let g = (y as f32 / 15.0) * 2.0;
                    let b = 0.4_f32;
                    for v in [r, g, b] {
                        rgb_bytes.extend_from_slice(&v.to_le_bytes());
                        rgba_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    rgba_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
                }
            }
            let hdr_rgb = pixel_buf_from_vec(
                rgb_bytes,
                w,
                h,
                SampleLayout::RGBF32,
                gamut,
                Transfer::Linear,
            )
            .unwrap();
            let hdr_rgba = pixel_buf_from_vec(
                rgba_bytes,
                w,
                h,
                SampleLayout::RGBAF32,
                gamut,
                Transfer::Linear,
            )
            .unwrap();

            let enc_cfg = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
            let gm_cfg = GainMapConfig::default();

            let jpeg_rgb = encode_ultrahdr(&hdr_rgb, &gm_cfg, &enc_cfg, 75.0, Unstoppable).unwrap();
            let jpeg_rgba =
                encode_ultrahdr(&hdr_rgba, &gm_cfg, &enc_cfg, 75.0, Unstoppable).unwrap();
            assert_eq!(
                jpeg_rgb, jpeg_rgba,
                "encode_ultrahdr RGBF32 must match RGBAF32 (a=1.0) for {gamut:?}"
            );

            let luma_rgb = encode_ultrahdr_luma(&hdr_rgb).unwrap();
            let luma_rgba = encode_ultrahdr_luma(&hdr_rgba).unwrap();
            assert_eq!(
                luma_rgb, luma_rgba,
                "encode_ultrahdr_luma RGBF32 must match RGBAF32 (a=1.0) for {gamut:?}"
            );
        }
    }
}
