//! UltraHDR decoding workflow helpers.
//!
//! This module provides high-level functions for decoding UltraHDR JPEGs
//! and reconstructing HDR content.

use super::{GainMap, HdrOutputFormat};
use crate::container::xmp::parse_xmp;
use crate::container::{iso21496_from_gainmap_jpeg, iso21496_record};
use crate::decode::DecodedExtras;
use crate::decoder::Decoder;
use crate::error::{Error, Result};
use crate::types::PixelFormat as JpegPixelFormat;
use enough::{Stop, Unstoppable};
use zenpixels::{GainMapMetadata, PixelBuf, Primaries, SampleLayout, Transfer};

/// Extension trait for [`DecodedExtras`] to check for UltraHDR content.
///
/// This trait provides methods to detect UltraHDR images and extract
/// their gain map metadata without fully decoding the gain map.
pub trait UltraHdrExtras {
    /// Check if this JPEG contains UltraHDR gain map metadata.
    ///
    /// Returns `true` if the XMP contains HDR gain map attributes
    /// (`hdrgm:Version` or `hdrgm:GainMapMax`), or an ISO 21496-1 APP2 exists.
    fn is_ultrahdr(&self) -> bool;

    /// Read gain-map parameters, preferring the secondary image's ISO 21496-1
    /// APP2 record over XMP. Invalid ISO falls back to XMP; without XMP its
    /// parse error is returned.
    ///
    /// Returns `None` if neither supported metadata form is present.
    /// Ordinary XMP without gain-map properties returns `None`.
    /// Returns `Some(Err(...))` if gain-map metadata is present but invalid.
    fn ultrahdr_metadata(&self) -> Option<Result<(GainMapMetadata, Option<usize>)>>;

    /// Decode the gain map JPEG from MPF secondary images.
    ///
    /// Returns `None` if no gain map is present.
    /// Returns `Some(Err(...))` if gain map is present but decoding fails.
    fn decode_gainmap(&self) -> Option<Result<GainMap>>;
}

impl UltraHdrExtras for DecodedExtras {
    fn is_ultrahdr(&self) -> bool {
        self.ultrahdr_metadata()
            .is_some_and(|result| result.is_ok())
            || self.xmp().is_some_and(|xmp| {
                xmp.contains("hdrgm:Version") || xmp.contains("hdrgm:GainMapMax")
            })
            || self
                .segments_by_marker(0xE2)
                .any(|seg| seg.data.starts_with(zenmeta::gainmap::ISO_21496_1_URN))
            || self
                .gainmap()
                .is_some_and(|jpeg| iso21496_record(jpeg).is_some())
    }

    fn ultrahdr_metadata(&self) -> Option<Result<(GainMapMetadata, Option<usize>)>> {
        metadata_with_xmp(self, true)
    }

    fn decode_gainmap(&self) -> Option<Result<GainMap>> {
        decode_gainmap_with_xmp(self, true)
    }
}

/// ISO parameter arity and JPEG sample arity are independent. The legacy
/// XMP path also supports maps that store luma in a three-component JPEG.
pub(crate) fn decode_gainmap_with_xmp(
    extras: &DecodedExtras,
    allow_xmp: bool,
) -> Option<Result<GainMap>> {
    decode_gainmap_with_xmp_stop(extras, allow_xmp, &Unstoppable)
}

/// Like [`decode_gainmap_with_xmp`], propagating cooperative cancellation through
/// the auxiliary gain-map JPEG decode.
pub(crate) fn decode_gainmap_with_xmp_stop(
    extras: &DecodedExtras,
    allow_xmp: bool,
    stop: &dyn enough::Stop,
) -> Option<Result<GainMap>> {
    let jpeg = extras.gainmap()?;
    let iso = iso21496_from_gainmap_jpeg(jpeg).is_some_and(|record| record.is_ok());
    let xmp_channels = if iso {
        None
    } else {
        metadata_with_xmp(extras, allow_xmp)
            .and_then(core::result::Result::ok)
            .map(|(params, _)| !params.channels().is_multichannel())
    };
    Some(decode_gainmap_jpeg_with_stop(jpeg, xmp_channels, stop))
}

/// Resolve gain-map metadata without consulting XMP when extraction is denied.
pub(crate) fn metadata_with_xmp(
    extras: &DecodedExtras,
    allow_xmp: bool,
) -> Option<Result<(GainMapMetadata, Option<usize>)>> {
    let iso_error = match extras.gainmap().and_then(iso21496_from_gainmap_jpeg) {
        Some(Ok(metadata)) => return Some(Ok((metadata, None))),
        Some(Err(error)) => Some(error),
        None => None,
    };
    if allow_xmp {
        xmp_metadata(extras)
    } else {
        None
    }
    .or_else(|| iso_error.map(Err))
}

fn xmp_metadata(extras: &DecodedExtras) -> Option<Result<(GainMapMetadata, Option<usize>)>> {
    // First try primary XMP (legacy format: all metadata in primary).
    if let Some(found) = primary_xmp_gain_map(extras) {
        return Some(Ok(found));
    }

    // Then try gain map JPEG's XMP (modern format: metadata in secondary)
    if let Some(gainmap_jpeg) = extras.gainmap()
        && let Some(gm_xmp) = extract_xmp_from_jpeg(gainmap_jpeg)
        && let Some(metadata) = optional_gainmap_xmp(&gm_xmp)
    {
        return Some(metadata);
    }

    // Fall back to primary XMP even if values are all-default
    let xmp = extras.xmp()?;
    optional_gainmap_xmp(xmp)
}

/// The parser distinguishes absent gain-map properties from invalid ones.
/// Preserve that distinction through the optional metadata API.
fn optional_gainmap_xmp(xmp: &str) -> Option<Result<(GainMapMetadata, Option<usize>)>> {
    match parse_xmp(xmp) {
        Err(
            crate::container::xmp::XmpError::NotUltraHdr
            | crate::container::xmp::XmpError::ParametersAbsent,
        ) => None,
        result => Some(result.map_err(xmp_to_zenjpeg_error)),
    }
}

/// Streaming row-by-row HDR reconstructor for Ultra HDR JPEGs.
///
/// Accepts **linear f32 RGB** SDR rows and outputs **linear f32 RGBA** HDR rows
/// via `zenpixels-convert`'s streaming ISO 21496-1 gain-map applier.
pub struct HdrReconstructor {
    applier: zenpixels_convert::gainmap::GainMapApplier,
    gainmap: GainMap,
    gm_format: zenpixels::PixelFormat,
    primaries: Primaries,
    width: u32,
    height: u32,
    next_row: u32,
}

impl core::fmt::Debug for HdrReconstructor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HdrReconstructor")
            .field("primaries", &self.primaries)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("next_row", &self.next_row)
            .finish_non_exhaustive()
    }
}

impl HdrReconstructor {
    /// Working color primaries of the reconstructed linear HDR output.
    #[must_use]
    pub const fn gamut(&self) -> Primaries {
        self.primaries
    }
    /// Process `num_rows` consecutive linear-f32 RGB rows and return `num_rows`
    /// linear-f32 RGBA HDR rows (`width * num_rows * 4` floats).
    pub fn process_rows(&mut self, sdr_linear_rgb: &[f32], num_rows: u32) -> Result<Vec<f32>> {
        let remaining = self.height.saturating_sub(self.next_row);
        if num_rows > remaining {
            return Err(Error::decode_error(alloc::format!(
                "requested {num_rows} rows with only {remaining} remaining"
            )));
        }
        let row_in_floats = self.width as usize * 3;
        let need_in = row_in_floats * num_rows as usize;
        if sdr_linear_rgb.len() < need_in {
            return Err(Error::decode_error(alloc::format!(
                "input buffer too short: need {need_in} floats, got {}",
                sdr_linear_rgb.len()
            )));
        }
        let gm_stride = self.gainmap.width as usize * usize::from(self.gainmap.channels);
        let gm_view = zenpixels::PixelView::new(
            &self.gainmap.data,
            self.gainmap.width,
            self.gainmap.height,
            gm_stride,
            &self.gm_format,
        )
        .map_err(ultrahdr_to_zenjpeg_error)?;

        let row_out_floats = self.width as usize * 4;
        let mut out = alloc::vec![0.0_f32; row_out_floats * num_rows as usize];
        for r in 0..num_rows as usize {
            let in_slice = &sdr_linear_rgb[r * row_in_floats..(r + 1) * row_in_floats];
            let out_slice = &mut out[r * row_out_floats..(r + 1) * row_out_floats];
            self.applier
                .apply_row(
                    self.next_row,
                    bytemuck::cast_slice(in_slice),
                    &gm_view,
                    bytemuck::cast_slice_mut(out_slice),
                )
                .map_err(ultrahdr_to_zenjpeg_error)?;
            self.next_row += 1;
        }
        Ok(out)
    }
}

/// Create a streaming HDR reconstructor for row-by-row processing.
///
/// The reconstructor accepts **linear f32 RGB** input and produces **linear f32 RGBA**
/// output. The caller must color-manage the decoded base into linear RGB in
/// the identified working primaries before calling [`HdrReconstructor::process_rows`].
/// For an untagged sRGB base this is the ordinary sRGB EOTF.
pub fn create_hdr_reconstructor(
    width: u32,
    height: u32,
    extras: &DecodedExtras,
    display_boost: f32,
) -> Result<HdrReconstructor> {
    let (metadata, _) = extras
        .ultrahdr_metadata()
        .ok_or_else(|| Error::decode_error("Not an UltraHDR image".to_string()))??;
    let gainmap = extras
        .decode_gainmap()
        .ok_or_else(|| Error::decode_error("No gain map found".to_string()))??;
    let primaries = base_color(extras.icc_profile())?.0;

    let gm_layout = if gainmap.channels == 3 {
        SampleLayout::RGB8
    } else {
        SampleLayout::GRAY8
    };
    let gm_format = zenpixels::PixelFormat::new(
        gm_layout,
        zenpixels::ColorSpace::untagged(gainmap.channels, zenpixels::AlphaMode::None),
    )
    .map_err(ultrahdr_to_zenjpeg_error)?;
    let base_format = zenpixels::PixelFormat::RGBF32_LINEAR
        .with_primaries(primaries)
        .map_err(ultrahdr_to_zenjpeg_error)?;
    let dst_format = zenpixels::PixelFormat::RGBAF32_LINEAR
        .with_alpha(zenpixels::AlphaMode::Opaque)
        .map_err(ultrahdr_to_zenjpeg_error)?
        .with_primaries(primaries)
        .map_err(ultrahdr_to_zenjpeg_error)?;
    let policy = zenpixels_convert::ConvertPolicy::working_linear()
        .with_gamut(zenpixels_convert::GamutPolicy::PreserveExtended)
        .with_accelerators(zenpixels_convert::Accelerators::ALL.with_gainmap());
    let config = zenpixels_convert::gainmap::GainMapApplyConfig::from_display_boost_linear(
        display_boost.max(1.0),
    )
    .with_destination_format(dst_format)
    .with_policy(policy);
    let applier = zenpixels_convert::gainmap::GainMapApplier::new(
        zenpixels_convert::gainmap::GainMapLayer::new(base_format, width, height),
        zenpixels_convert::gainmap::GainMapLayer::new(
            gm_format.clone(),
            gainmap.width,
            gainmap.height,
        ),
        metadata,
        None,
        &config,
    )
    .map_err(ultrahdr_to_zenjpeg_error)?;

    Ok(HdrReconstructor {
        applier,
        gainmap,
        gm_format,
        primaries,
        width,
        height,
        next_row: 0,
    })
}

// ===========================================================================
// One-call convenience entry points (libultrahdr parity surface)
// ===========================================================================

/// Decode an Ultra HDR JPEG to its SDR base image.
///
/// One-call equivalent of libultrahdr's `uhdr_decode` followed by
/// `uhdr_get_decoded_image` with `display_boost = 1.0`. Returns the SDR
/// base image with its resolved primaries and transfer function. Unknown ICC
/// profiles remain unsupported here; recognized profiles that require a CMS
/// are converted into their identified working space. For HDR output, use
/// [`decode_ultrahdr_hdr`].
///
/// Works on any JPEG (Ultra HDR or not) since it returns the primary
/// rendition. Use `DecodeResult::extras().is_ultrahdr()` first if you
/// need to discriminate.
pub fn decode_ultrahdr(bytes: &[u8]) -> Result<PixelBuf> {
    let decoded = Decoder::new().decode(bytes, Unstoppable)?;
    decode_result_to_pixel_buffer(decoded)
}

/// Decode an Ultra HDR JPEG to HDR pixels using its gain map.
///
/// One-call equivalent of libultrahdr's `uhdr_decode` →
/// `uhdr_dec_set_out_max_display_boost` → `uhdr_get_decoded_image` flow.
///
/// `display_boost` is the linear HDR capacity:
/// - `1.0` = SDR (gain map ignored)
/// - `2.0` = 2× headroom
/// - `4.0` = typical HDR display
/// - `8.0`+ = full reconstruction at PQ peak
///
/// `format` picks the output pixel layout. See [`HdrOutputFormat`] —
/// `LinearFloat`/`LinearF16` produce linear HDR (1.0 = SDR white),
/// `Srgb8` clips to SDR for fallback rendering.
///
/// Returns an error if the input isn't an Ultra HDR image (no gain map
/// or metadata).
/// Single-rounded linear display boost for full reconstruction at the gain
/// map's encoded alternate headroom (`2^alternate_hdr_headroom`, clamped to
/// ≥ 1.0). Matches ISO 21496-1 without depending on `ultrahdr-core`.
#[cfg(feature = "zencodec")]
#[inline]
#[must_use]
pub(crate) fn full_reconstruction_boost(metadata: &GainMapMetadata) -> f32 {
    let stops = metadata.alternate_hdr_headroom().to_f64();
    let boost = (if stops <= 0.0 { 1.0 } else { stops.exp2() }) as f32;
    if boost > 1.0 { boost } else { 1.0 }
}

/// Apply an ISO 21496-1 / Ultra HDR gain map using `zenpixels-convert::gainmap`.
///
/// Handles SIMD gain-map resampling + reconstruction, optional target pixel
/// format / primaries conversion, orientation baking, and cooperative
/// cancellation in a single pipeline.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_gain_map_to_buf(
    base: &PixelBuf,
    gm_data: &[u8],
    gm_width: u32,
    gm_height: u32,
    gm_channels: u8,
    metadata: &GainMapMetadata,
    target_headroom: Option<f32>,
    destination_format: Option<zenpixels::PixelFormat>,
    orientation: zenpixels::Orientation,
    stop: &dyn enough::Stop,
) -> Result<PixelBuf> {
    let gm_layout = if gm_channels == 3 {
        zenpixels::SampleLayout::RGB8
    } else {
        zenpixels::SampleLayout::GRAY8
    };
    let gm_desc = zenpixels::PixelFormat::new(
        gm_layout,
        zenpixels::ColorSpace::untagged(gm_channels, zenpixels::AlphaMode::None),
    )
    .map_err(|error| Error::decode_error(alloc::format!("{error}")))?;
    let gm_stride = (gm_width as usize)
        .checked_mul(usize::from(gm_channels))
        .ok_or_else(|| Error::decode_error("gain-map stride overflow".to_string()))?;
    let gm_view = zenpixels::PixelView::new(gm_data, gm_width, gm_height, gm_stride, &gm_desc)
        .map_err(|error| Error::decode_error(alloc::format!("gain-map view: {error}")))?;
    let base_view = base.as_view().with_orientation(orientation);
    let gm_oriented = gm_view.with_orientation(orientation);
    let registration = if base_view.size() == gm_oriented.size() {
        zenpixels::GridRegistration::CoSited
    } else {
        zenpixels::GridRegistration::Proportional
    };
    let groups = [zenpixels::PlaneGroupView::new(
        zenpixels::GroupRole::gain_map(metadata.clone(), None),
        registration,
        gm_oriented,
    )];
    let image = zenpixels::ImageView::with_groups(base_view, &groups)
        .map_err(|error| Error::decode_error(alloc::format!("gain-map image view: {error}")))?;

    let policy = zenpixels_convert::ConvertPolicy::working_linear()
        .with_gamut(zenpixels_convert::GamutPolicy::PreserveExtended)
        .with_accelerators(zenpixels_convert::Accelerators::ALL.with_gainmap());
    let mut config = match target_headroom {
        Some(boost) => zenpixels_convert::gainmap::GainMapApplyConfig::from_display_boost_linear(
            boost.max(1.0),
        ),
        None => zenpixels_convert::gainmap::GainMapApplyConfig::alternate_rendition(),
    }
    .with_orientation(zenpixels_convert::gainmap::GainMapOrientation::Bake)
    .with_policy(policy);
    if let Some(dst) = destination_format {
        config = config.with_destination_format(dst);
    }

    let pulse = how_far::StopOnly::borrowed(stop);
    zenpixels_convert::gainmap::apply_gain_map_with(&image, &config, Some(&pulse)).map_err(|e| {
        if let Some(reason) = how_far::AsStopReason::as_stop_reason(e.error()) {
            Error::from(reason)
        } else {
            Error::icc_error(alloc::format!("gain-map apply failed: {e}"))
        }
    })
}

/// Apply an Ultra HDR gain map to an SDR base image at `display_boost`.
pub fn apply_gainmap(
    sdr: &PixelBuf,
    gainmap: &GainMap,
    metadata: &GainMapMetadata,
    display_boost: f32,
    format: HdrOutputFormat,
    stop: impl Stop,
) -> Result<PixelBuf> {
    let expanded;
    let base = if sdr.format().layout() == SampleLayout::GRAY8 {
        let gray = sdr.as_view();
        let mut rgba = Vec::with_capacity(sdr.width() as usize * sdr.height() as usize * 4);
        for y in 0..sdr.height() {
            for &v in gray.row(y) {
                rgba.extend_from_slice(&[v, v, v, 0xFF]);
            }
        }
        expanded = opaque_rgba8(
            rgba,
            sdr.width(),
            sdr.height(),
            Primaries::Bt709,
            Transfer::Srgb,
        )?;
        &expanded
    } else {
        sdr
    };
    let primaries = match base.format().color() {
        zenpixels::ColorSpace::Rgb { primaries, .. } => *primaries,
        _ => Primaries::Bt709,
    };
    let destination_format = match format {
        HdrOutputFormat::LinearFloat => None,
        HdrOutputFormat::LinearF16 => Some(
            super::pixel_format_for(SampleLayout::RGBAF16, primaries, Transfer::Linear)?
                .with_diffuse_white(zenpixels::DiffuseWhite::BT2408),
        ),
        HdrOutputFormat::Srgb8 => Some(super::pixel_format_for(
            SampleLayout::RGBA8,
            primaries,
            Transfer::Srgb,
        )?),
    };
    // Explicit destinations should retain the same opacity as the default
    // float output. A caller-supplied base may still carry live alpha.
    let destination_format = match destination_format {
        Some(dst) if base.format().alpha() == zenpixels::AlphaMode::Opaque => Some(
            dst.with_alpha(zenpixels::AlphaMode::Opaque)
                .map_err(ultrahdr_to_zenjpeg_error)?,
        ),
        other => other,
    };
    apply_gain_map_to_buf(
        base,
        &gainmap.data,
        gainmap.width,
        gainmap.height,
        gainmap.channels,
        metadata,
        Some(display_boost),
        destination_format,
        zenpixels::Orientation::Identity,
        &stop,
    )
}

pub fn decode_ultrahdr_hdr(
    bytes: &[u8],
    display_boost: f32,
    format: HdrOutputFormat,
) -> Result<PixelBuf> {
    let decoded = Decoder::new().decode(bytes, Unstoppable)?;
    let (metadata, _) = decoded
        .extras()
        .and_then(DecodedExtras::ultrahdr_metadata)
        .ok_or_else(|| Error::decode_error("not an Ultra HDR image".to_string()))??;
    let gainmap = decoded
        .extras()
        .and_then(DecodedExtras::decode_gainmap)
        .ok_or_else(|| Error::decode_error("not an Ultra HDR image".to_string()))??;

    let sdr = decode_result_to_pixel_buffer(decoded)?;
    apply_gainmap(
        &sdr,
        &gainmap,
        &metadata,
        display_boost,
        format,
        Unstoppable,
    )
}

fn opaque_rgba8(
    bytes: Vec<u8>,
    width: u32,
    height: u32,
    primaries: Primaries,
    transfer: Transfer,
) -> Result<PixelBuf> {
    let format = super::pixel_format_for(SampleLayout::RGBA8, primaries, transfer)?
        .with_alpha(zenpixels::AlphaMode::Opaque)
        .map_err(ultrahdr_to_zenjpeg_error)?;
    PixelBuf::from_bytes(bytes, width, height, format).map_err(ultrahdr_to_zenjpeg_error)
}

/// Convert a [`crate::decode::DecodeResult`] to a [`PixelBuf`], preserving
/// the decoded primaries and transfer. Expands 3-channel RGB to 4-channel RGBA8
/// when the codec returned packed RGB (the common case).
fn decode_result_to_pixel_buffer(decoded: crate::decode::DecodeResult) -> Result<PixelBuf> {
    let icc = decoded
        .extras()
        .and_then(DecodedExtras::icc_profile)
        .map(<[u8]>::to_vec);
    let (primaries, transfer) = base_color(icc.as_deref())?;
    let width = decoded.width;
    let height = decoded.height;
    let format = decoded.format;
    let (pixels_u8, _pixels_f32, _w, _h, _f, _extras) = decoded.into_parts();
    let data = pixels_u8.ok_or_else(|| {
        Error::unsupported_feature("decode_ultrahdr: decoder produced no u8 pixels")
    })?;

    let (bytes, zp_format) = match format {
        JpegPixelFormat::Rgb => (rgb_to_rgba8(&data), SampleLayout::RGBA8),
        JpegPixelFormat::Rgba => (data, SampleLayout::RGBA8),
        JpegPixelFormat::Gray => (data, SampleLayout::GRAY8),
        other => {
            return Err(Error::decode_error(format!(
                "decode_ultrahdr: codec returned {other:?}; expected Rgb / Rgba / Gray"
            )));
        }
    };
    let pixels = if zp_format == SampleLayout::RGBA8 {
        opaque_rgba8(bytes, width, height, primaries, transfer)?
    } else {
        super::pixel_buf_from_vec(bytes, width, height, zp_format, primaries, transfer)?
    };
    prepare_base_pixels(pixels, icc.as_deref())
}

// Describe the base's working color. Metadata-only identification chooses a
// destination; prepare_base_pixels applies the authoritative ICC before pixel math.
// HdrReconstructor callers already supply linearized, color-managed working-space rows.
pub(crate) fn base_color(icc: Option<&[u8]>) -> Result<(Primaries, Transfer)> {
    let Some(icc) = icc else {
        return Ok((Primaries::Bt709, Transfer::Srgb));
    };
    if crate::color::icc::is_xyb_profile(icc) || crate::color::icc::is_qybr_profile(icc) {
        return Ok((Primaries::Bt709, Transfer::Srgb));
    }
    zenpixels::icc::IccIdentification::from_icc(icc)
        .map(|id| (id.primaries(), id.transfer()))
        .ok_or_else(|| {
            Error::unsupported_feature("Ultra HDR base ICC requires color-managed conversion")
        })
}

/// Convert an ICC base that permits metadata identification only into its named
/// working space. Source ICC authority stays on the strided slice through CMS.
pub(crate) fn prepare_base_pixels(pixels: PixelBuf, icc: Option<&[u8]>) -> Result<PixelBuf> {
    prepare_base_pixels_with_stop(pixels, icc, &Unstoppable)
}

/// Like [`prepare_base_pixels`], checking `stop` per row during ICC conversion.
pub(crate) fn prepare_base_pixels_with_stop(
    pixels: PixelBuf,
    icc: Option<&[u8]>,
    stop: &dyn enough::Stop,
) -> Result<PixelBuf> {
    let Some(icc) = icc else { return Ok(pixels) };
    if crate::color::icc::is_xyb_profile(icc)
        || crate::color::icc::is_qybr_profile(icc)
        || zenpixels::icc::IccIdentification::from_icc_substitutable(icc).is_some()
    {
        return Ok(pixels);
    }
    let target = pixels.format();
    // The JPEG gain-map path converts packed RGB(A) base rows. Keep format
    // admission here so the CMS backend cannot widen that contract.
    if !matches!(target.layout(), SampleLayout::RGB8 | SampleLayout::RGBA8) {
        return Err(ultrahdr_to_zenjpeg_error(
            zenpixels_convert::ConvertError::UnsupportedRoute,
        ));
    }
    let source_spec = zenpixels::PixelFormat::new(
        target.layout(),
        zenpixels::ColorSpace::icc(
            alloc::sync::Arc::from(icc),
            3,
            target.color().alpha(),
            zenpixels::RenderingIntent::RelativeColorimetric,
        ),
    )
    .map_err(|error| Error::icc_error(alloc::format!("{error}")))?;
    let transform = crate::color::icc::build_cms_transform(&source_spec, target)?;
    let mut output = PixelBuf::new(pixels.width(), pixels.height(), target.clone()).map_err(
        crate::color::icc::pixel_buffer_error(
            (pixels.width() as usize)
                .saturating_mul(pixels.height() as usize)
                .saturating_mul(target.layout().bytes_per_pixel()),
            "Ultra HDR ICC output",
        ),
    )?;
    let source = pixels.as_view();
    let mut destination = output.as_view_mut();
    for y in 0..pixels.height() {
        stop.check()?;
        transform
            .transform_row(source.row(y), destination.row_mut(y), pixels.width())
            .map_err(ultrahdr_to_zenjpeg_error)?;
    }
    Ok(output)
}

/// Pad packed RGB bytes to RGBA8 with `A=0xFF`. Done in-place via Vec growth.
fn rgb_to_rgba8(rgb: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgb.len() / 3 * 4);
    for px in rgb.as_chunks::<3>().0 {
        out.extend_from_slice(px);
        out.push(0xFF);
    }
    out
}

/// Decode a gain map JPEG to GainMap struct (#152).
///
/// The SOF selects native sample arity unless legacy XMP explicitly asks
/// for the luma plane of a color JPEG. Native Gray keeps exact luma codes.
/// The map decodes in stored orientation; callers orient it to the base.
pub(crate) fn decode_gainmap_jpeg(jpeg_data: &[u8], xmp_channels: Option<bool>) -> Result<GainMap> {
    decode_gainmap_jpeg_with_stop(jpeg_data, xmp_channels, &Unstoppable)
}

/// Like [`decode_gainmap_jpeg`], propagating cooperative cancellation through
/// the auxiliary JPEG decode without swallowing cancellation into the RGB fallback.
pub(crate) fn decode_gainmap_jpeg_with_stop(
    jpeg_data: &[u8],
    xmp_channels: Option<bool>,
    stop: &dyn enough::Stop,
) -> Result<GainMap> {
    stop.check()?;
    let info = Decoder::new().read_info(jpeg_data)?;
    stop.check()?;
    let single_channel = match info.num_components {
        1 => true,
        3 => xmp_channels.unwrap_or(false),
        _ => {
            return Err(Error::unsupported_feature(
                "gain-map JPEG must contain one or three components",
            ));
        }
    };
    if single_channel {
        // Some color encodings can't produce Gray output ("unsupported color
        // conversion"); those fall through to the RGB path below, but
        // cancellation must always propagate immediately.
        match Decoder::new()
            .with_output(JpegPixelFormat::Gray)
            .auto_orient(false)
            .decode(jpeg_data, stop)
        {
            Ok(decoded) => {
                if let Some(px) = decoded.pixels_u8() {
                    return Ok(GainMap {
                        width: decoded.width(),
                        height: decoded.height(),
                        channels: 1,
                        data: px.to_vec(),
                    });
                }
            }
            Err(e) if matches!(e.kind(), crate::error::ErrorKind::Cancelled(_)) => {
                return Err(e);
            }
            Err(_) => {
                stop.check()?;
            }
        }
    }

    let decoded = Decoder::new()
        .with_output(JpegPixelFormat::Rgb)
        .auto_orient(false)
        .decode(jpeg_data, stop)?;
    let width = decoded.width();
    let height = decoded.height();
    let rgb = decoded
        .pixels_u8()
        .ok_or_else(|| Error::decode_error("gain-map decode produced no u8 pixels".into()))?
        .to_vec();
    let (data, channels) = if single_channel {
        // BT.709 luma — the same weighting the Gray decode applies.
        (
            rgb.as_chunks::<3>()
                .0
                .iter()
                .map(|px| {
                    (0.2126_f32 * f32::from(px[0])
                        + 0.7152 * f32::from(px[1])
                        + 0.0722 * f32::from(px[2]))
                    .clamp(0.0, 255.0) as u8
                })
                .collect(),
            1,
        )
    } else {
        (rgb, 3)
    };

    Ok(GainMap {
        width,
        height,
        channels,
        data,
    })
}

/// Extract XMP string from a JPEG's APP1 segment.
pub(crate) fn extract_xmp_from_jpeg(jpeg: &[u8]) -> Option<String> {
    let segment = xmp_segment_range(jpeg)?;
    let xmp_bytes = jpeg.get(segment.start + 4 + XMP_NS.len()..segment.end)?;
    String::from_utf8(xmp_bytes.to_vec()).ok()
}

const XMP_NS: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

/// The APP1 segment (marker included) that [`extract_xmp_from_jpeg`] reads:
/// the one around the first occurrence of the XMP namespace, when `FF E1`
/// and a length that covers the namespace precede it.
pub(crate) fn xmp_segment_range(jpeg: &[u8]) -> Option<core::ops::Range<usize>> {
    let idx = jpeg.windows(XMP_NS.len()).position(|w| w == XMP_NS)?;
    let xmp_start = idx + XMP_NS.len();
    // Find the APP1 marker to get the segment length
    // Walk backwards from idx to find FF E1
    let marker_pos = idx.checked_sub(4)?;
    if jpeg.get(marker_pos)? != &0xFF || jpeg.get(marker_pos + 1)? != &0xE1 {
        return None;
    }
    let length = u16::from_be_bytes([jpeg[marker_pos + 2], jpeg[marker_pos + 3]]) as usize;
    let xmp_end = marker_pos + 2 + length;
    jpeg.get(xmp_start..xmp_end)?;
    Some(marker_pos..xmp_end)
}

/// XMP fallback branch: gain-map parameters from the
/// primary XMP, when it carries non-default ones.
pub(crate) fn primary_xmp_gain_map(
    extras: &DecodedExtras,
) -> Option<(GainMapMetadata, Option<usize>)> {
    // Field shape changed in 0.5: gain ranges live on channel records now,
    // not on a flat `gain_map_max: [f32; 3]`.
    let (metadata, len) = parse_xmp(extras.xmp()?).ok()?;
    ((0..3).any(|c| metadata.channel(c).max_gain_stops().to_f64() != 0.0)
        || metadata.alternate_hdr_headroom().to_f64() != 0.0)
        .then_some((metadata, len))
}

/// Convert a core, CMS or orientation workflow error into a decoder error.
///
/// Generic over `Display` so it accepts both bare `ultrahdr_core::Error` and
/// the `At<Error>` location wrapper (ultrahdr-core #31) — zenjpeg stays
/// compatible across the ultrahdr-core error-type change without pinning.
pub(crate) fn ultrahdr_to_zenjpeg_error(e: impl core::fmt::Display) -> Error {
    Error::decode_error(e.to_string())
}

/// Convert XMP parse errors (from `crate::container::xmp::parse_xmp`) to a zenjpeg Error.
fn xmp_to_zenjpeg_error(e: crate::container::xmp::XmpError) -> Error {
    Error::decode_error(e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::SegmentType;

    fn p3_fixture_icc() -> Vec<u8> {
        let pixels = [0.5_f32, 0.5, 0.5, 1.0];
        let bytes = pixels.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let hdr = PixelBuf::from_bytes(
            bytes,
            1,
            1,
            zenpixels::PixelFormat::RGBAF32_LINEAR
                .with_primaries(Primaries::DisplayP3)
                .unwrap(),
        )
        .unwrap();
        let jpeg = crate::ultrahdr::encode_ultrahdr_luma(&hdr).unwrap();
        let decoded = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
        decoded.extras().unwrap().icc_profile().unwrap().to_vec()
    }

    #[cfg(any(feature = "cms-lcms", feature = "cms-moxcms"))]
    #[test]
    fn base_icc_cms_preserves_strided_rows_and_alpha() {
        use zenpixels::PixelFormat as ZenPixelFormat;
        let icc = p3_fixture_icc();
        assert_eq!(
            zenpixels::icc::IccIdentification::from_icc(&icc)
                .unwrap()
                .valid_use(),
            zenpixels::icc::IdentificationUse::MetadataOnly
        );
        for desc in [ZenPixelFormat::RGB8_SRGB, ZenPixelFormat::RGBA8_SRGB] {
            let desc = desc.with_primaries(Primaries::DisplayP3).unwrap();
            let bpp = desc.layout().bytes_per_pixel();
            let data: Vec<u8> = (0..6 * bpp).map(|i| (i * 37) as u8).collect();
            let mut parts = PixelBuf::from_bytes(data, 3, 2, desc.clone())
                .unwrap()
                .into_parts();
            parts.width = 2;
            let padded = PixelBuf::from_parts(parts).unwrap();
            let slice = padded.as_view();
            let packed: Vec<u8> = (0..2).flat_map(|y| slice.row(y).iter().copied()).collect();
            let tight = PixelBuf::from_bytes(packed.clone(), 2, 2, desc.clone()).unwrap();
            let actual = prepare_base_pixels(padded, Some(&icc)).unwrap();
            let expected = prepare_base_pixels(tight, Some(&icc)).unwrap();
            assert_eq!(actual.format().clone(), desc);
            assert_eq!(
                actual.as_view().as_contiguous_bytes().unwrap(),
                expected.as_view().as_contiguous_bytes().unwrap()
            );
            if bpp == 4 {
                for (before, after) in packed.as_chunks::<4>().0.iter().zip(
                    actual
                        .as_view()
                        .as_contiguous_bytes()
                        .unwrap()
                        .as_chunks::<4>()
                        .0
                        .iter(),
                ) {
                    assert_eq!(before[3], after[3], "CMS must carry alpha exactly");
                }
            }
        }
    }

    #[test]
    fn base_icc_fast_paths_and_failed_transforms() {
        use zenpixels::PixelFormat as ZenPixelFormat;
        let desc = ZenPixelFormat::RGBA8_DISPLAY_P3;
        let pixels = || PixelBuf::from_bytes(vec![10, 20, 30, 255], 1, 1, desc.clone()).unwrap();
        for icc in [
            None,
            Some(&crate::foundation::consts::XYB_ICC_PROFILE[..]),
            Some(zenpixels_convert::icc_profiles::DISPLAY_P3_V4),
        ] {
            assert_eq!(
                prepare_base_pixels(pixels(), icc)
                    .unwrap()
                    .as_view()
                    .as_contiguous_bytes()
                    .unwrap(),
                &[10, 20, 30, 255]
            );
        }
        assert!(base_color(Some(b"invalid ICC")).is_err());
        assert!(prepare_base_pixels(pixels(), Some(b"invalid ICC")).is_err());
        let icc = p3_fixture_icc();
        let unsupported = PixelBuf::from_bytes(
            vec![30, 20, 10, 255],
            1,
            1,
            ZenPixelFormat::BGRA8_SRGB
                .with_primaries(Primaries::DisplayP3)
                .unwrap(),
        )
        .unwrap();
        assert!(prepare_base_pixels(unsupported, Some(&icc)).is_err());
    }

    #[cfg(not(any(feature = "cms-lcms", feature = "cms-moxcms")))]
    #[test]
    fn base_icc_requires_cms_feature_for_non_substitutable_profile() {
        use zenpixels::PixelFormat as ZenPixelFormat;
        let icc = p3_fixture_icc();
        let desc = ZenPixelFormat::RGBA8_DISPLAY_P3;
        let pixels = PixelBuf::from_bytes(vec![10, 20, 30, 255], 1, 1, desc).unwrap();
        let err = prepare_base_pixels(pixels, Some(&icc)).unwrap_err();
        assert!(
            err.to_string().contains("cms-lcms"),
            "unexpected error: {err}"
        );
    }

    fn make_test_extras_with_xmp(xmp: &str) -> DecodedExtras {
        let mut extras = DecodedExtras::new();
        let xmp_data = format!("http://ns.adobe.com/xap/1.0/\0{}", xmp);
        extras.add_segment(0xE1, xmp_data.into_bytes(), SegmentType::Xmp);
        extras
    }

    #[test]
    fn test_is_ultrahdr_positive() {
        let extras = make_test_extras_with_xmp(
            r#"<x:xmpmeta><rdf:RDF><rdf:Description hdrgm:Version="1.0"/></rdf:RDF></x:xmpmeta>"#,
        );
        assert!(extras.is_ultrahdr());
    }

    #[test]
    fn test_is_ultrahdr_negative() {
        let extras = make_test_extras_with_xmp(
            r#"<x:xmpmeta><rdf:RDF><rdf:Description dc:creator="Test"/></rdf:RDF></x:xmpmeta>"#,
        );
        assert!(!extras.is_ultrahdr());
    }

    #[test]
    fn denied_xmp_is_not_used_for_gainmap_parameters() {
        let xmp = crate::container::xmp::generate_xmp(&metadata(2.0, 3.0), 12).unwrap();
        let extras = make_test_extras_with_xmp(&xmp);
        assert!(metadata_with_xmp(&extras, true).unwrap().is_ok());
        assert!(metadata_with_xmp(&extras, false).is_none());
        let secondary = {
            let mut jpeg = vec![0xff, 0xd8];
            jpeg.extend(crate::container::xmp::create_xmp_app1_marker(&xmp));
            jpeg.extend([0xff, 0xd9]);
            jpeg
        };
        let mut extras = DecodedExtras::new();
        extras.add_secondary_image(1, crate::decode::MpfImageType::Undefined, secondary);
        assert!(metadata_with_xmp(&extras, true).unwrap().is_ok());
        assert!(metadata_with_xmp(&extras, false).is_none());
    }

    #[test]
    fn test_is_ultrahdr_no_xmp() {
        let extras = DecodedExtras::new();
        assert!(!extras.is_ultrahdr());
    }
    fn metadata(max: f64, headroom: f64) -> GainMapMetadata {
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
        let c = zenpixels::GainMapComponent::new(
            zenpixels::SignedFraction::ZERO,
            sf(max),
            zenpixels::UnsignedFraction::ONE,
            zenpixels::SignedFraction::ONE_64TH,
            zenpixels::SignedFraction::ONE_64TH,
        )
        .unwrap();
        GainMapMetadata::new(
            zenpixels::GainMapChannels::Shared(c),
            zenpixels::UnsignedFraction::ZERO,
            uf(headroom),
            zenpixels::GainMapColorSpace::Base,
        )
        .unwrap()
    }

    /// A stand-in gain-map image: SOI, one APP2 with `body`, EOI. The
    /// metadata path reads its header only.
    fn gainmap_jpeg_with_app2(body: &[u8]) -> Vec<u8> {
        let len = u16::try_from(body.len() + 2).unwrap().to_be_bytes();
        [&[0xFF, 0xD8, 0xFF, 0xE2], &len[..], body, &[0xFF, 0xD9]].concat()
    }

    fn iso_body(m: &GainMapMetadata) -> Vec<u8> {
        zenmeta::gainmap::serialize_iso21496_metadata(
            m,
            zenmeta::gainmap::Iso21496Format::JpegApp2BodyWithUrn,
        )
        .unwrap()
    }

    /// What the ISO 21496-1 record of `m` decodes to (its fractions round).
    fn iso_round_trip(m: &GainMapMetadata) -> GainMapMetadata {
        zenmeta::gainmap::parse_iso21496_metadata(
            &iso_body(m),
            zenmeta::gainmap::Iso21496Format::JpegApp2BodyWithUrn,
        )
        .unwrap()
    }

    fn extras_with(
        primary_xmp: Option<&GainMapMetadata>,
        gainmap: Option<Vec<u8>>,
    ) -> DecodedExtras {
        let mut extras = DecodedExtras::new();
        if let Some(m) = primary_xmp {
            let xmp = crate::container::xmp::generate_gainmap_xmp(m).unwrap();
            extras.add_segment(
                0xE1,
                [&b"http://ns.adobe.com/xap/1.0/\0"[..], xmp.as_bytes()].concat(),
                SegmentType::Xmp,
            );
        }
        if let Some(jpeg) = gainmap {
            extras.add_secondary_image(1, crate::decode::MpfImageType::Undefined, jpeg);
        }
        extras
    }

    #[test]
    fn iso_only_gain_map_metadata_is_read() {
        // zenjpeg#216: no XMP at all, the ISO 21496-1 record in the gain-map
        // image.
        let iso = metadata(2.0, 2.0);
        let extras = extras_with(None, Some(gainmap_jpeg_with_app2(&iso_body(&iso))));
        assert!(extras.is_ultrahdr());
        let (got, len) = extras.ultrahdr_metadata().unwrap().unwrap();
        assert_eq!(got, iso_round_trip(&iso));
        assert_eq!(len, None);
    }

    #[test]
    fn iso_metadata_wins_over_disagreeing_xmp() {
        // Ultra HDR v1.1: prefer ISO 21496-1 when both are present.
        let xmp = metadata(1.0, 1.0);
        let iso = metadata(3.0, 3.0);
        let extras = extras_with(Some(&xmp), Some(gainmap_jpeg_with_app2(&iso_body(&iso))));
        let (got, _) = extras.ultrahdr_metadata().unwrap().unwrap();
        assert_eq!(got, iso_round_trip(&iso));
        assert_ne!(got.alternate_hdr_headroom(), xmp.alternate_hdr_headroom());
    }

    #[test]
    fn malformed_iso_record_falls_back_to_xmp_or_is_the_error() {
        // A version-only record (what the primary image carries) where the
        // gain-map image should hold the full metadata.
        let truncated = [zenmeta::gainmap::ISO_21496_1_URN, &[0u8, 0, 0, 0][..]].concat();
        let xmp = metadata(2.0, 2.0);
        let extras = extras_with(Some(&xmp), Some(gainmap_jpeg_with_app2(&truncated)));
        let (got, _) = extras.ultrahdr_metadata().unwrap().unwrap();
        assert_eq!(got.alternate_hdr_headroom(), xmp.alternate_hdr_headroom());
        let extras = extras_with(None, Some(gainmap_jpeg_with_app2(&truncated)));
        assert!(matches!(extras.ultrahdr_metadata(), Some(Err(_))));
        // Its presence still marks the file as a gain-map image.
        assert!(extras.is_ultrahdr());
    }

    #[test]
    fn xmp_only_gain_map_metadata_is_unchanged() {
        let xmp = metadata(2.0, 2.0);
        let extras = extras_with(Some(&xmp), Some(gainmap_jpeg_with_app2(b"not iso")));
        let (got, _) = extras.ultrahdr_metadata().unwrap().unwrap();
        assert_eq!(got.alternate_hdr_headroom(), xmp.alternate_hdr_headroom());
        assert_eq!(
            got.channel(0).max_gain_stops(),
            xmp.channel(0).max_gain_stops()
        );
    }

    #[test]
    fn gain_map_rejects_unavailable_alternate_color_with_matching_orientation() {
        use crate::error::ErrorKind;
        use zenpixels::{GainMapColorSpace, Orientation};

        let base = PixelBuf::from_bytes(
            vec![11, 80, 181, 162, 70, 23],
            2,
            1,
            zenpixels::PixelFormat::RGB8_SRGB,
        )
        .unwrap();
        let common = metadata(2.0, 2.0);
        let alternate = GainMapMetadata::new(
            common.channels().clone(),
            common.base_hdr_headroom(),
            common.alternate_hdr_headroom(),
            GainMapColorSpace::Alternate,
        )
        .unwrap();
        let apply = |metadata: &GainMapMetadata, orientation| {
            apply_gain_map_to_buf(
                &base,
                &[71, 175],
                2,
                1,
                1,
                metadata,
                None,
                Some(zenpixels::PixelFormat::RGBF32_LINEAR),
                orientation,
                &Unstoppable,
            )
        };
        let error = apply(&alternate, Orientation::Rotate90)
            .expect_err("alternate color requires a declared alternate color space");
        assert!(
            matches!(
                error.kind(),
                ErrorKind::DecodeError(reason) if reason.starts_with("gain-map image view:")
            ),
            "{error}"
        );
        let straight = apply(&common, Orientation::Identity).unwrap();
        let rotated = apply(&common, Orientation::Rotate90).unwrap();
        assert_eq!((straight.width(), straight.height()), (2, 1));
        assert_eq!((rotated.width(), rotated.height()), (1, 2));
        assert_eq!(rotated.format(), straight.format());
        assert_eq!(
            rotated.as_view().as_contiguous_bytes().unwrap(),
            straight.as_view().as_contiguous_bytes().unwrap()
        );
    }

    #[test]
    fn hdr_reconstructor_debug_errors_and_apply_gainmap_formats() {
        let hdr_px: Vec<u8> = [2.0_f32, 1.0, 0.5, 1.0]
            .iter()
            .cycle()
            .take(4 * 16)
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let hdr =
            PixelBuf::from_bytes(hdr_px, 4, 4, zenpixels::PixelFormat::RGBAF32_LINEAR).unwrap();
        let jpeg = crate::ultrahdr::encode_ultrahdr_luma(&hdr).unwrap();
        let decoded = Decoder::new().decode(&jpeg, Unstoppable).unwrap();
        let extras = decoded.extras().unwrap();

        let mut rec = create_hdr_reconstructor(4, 4, extras, 4.0).unwrap();
        assert!(format!("{rec:?}").contains("HdrReconstructor"));
        assert_eq!(rec.gamut(), Primaries::Bt709);
        assert!(rec.process_rows(&[0.5; 4 * 3], 5).is_err());
        assert!(rec.process_rows(&[0.5; 2], 1).is_err());
        let rows = rec.process_rows(&[0.5; 4 * 4 * 3], 4).unwrap();
        assert_eq!(rows.len(), 4 * 4 * 4);

        let f16_out = decode_ultrahdr_hdr(&jpeg, 4.0, HdrOutputFormat::LinearF16).unwrap();
        assert_eq!(f16_out.format().layout(), SampleLayout::RGBAF16);
        assert_eq!(f16_out.format().alpha(), zenpixels::AlphaMode::Opaque);
        let srgb_out = decode_ultrahdr_hdr(&jpeg, 4.0, HdrOutputFormat::Srgb8).unwrap();
        assert_eq!(srgb_out.format().layout(), SampleLayout::RGBA8);
        assert_eq!(srgb_out.format().alpha(), zenpixels::AlphaMode::Opaque);

        let gray_sdr =
            PixelBuf::from_bytes(vec![128u8; 16], 4, 4, zenpixels::PixelFormat::GRAY8_SRGB)
                .unwrap();
        let gm = extras.decode_gainmap().unwrap().unwrap();
        let (meta, _) = extras.ultrahdr_metadata().unwrap().unwrap();
        let from_gray = apply_gainmap(
            &gray_sdr,
            &gm,
            &meta,
            4.0,
            HdrOutputFormat::LinearFloat,
            Unstoppable,
        )
        .unwrap();
        assert_eq!((from_gray.width(), from_gray.height()), (4, 4));
        assert_eq!(from_gray.format().alpha(), zenpixels::AlphaMode::Opaque);

        // 3-channel RGB gain map through create_hdr_reconstructor
        let sdr_rgba =
            PixelBuf::from_bytes(vec![128u8; 64], 4, 4, zenpixels::PixelFormat::RGBA8_SRGB)
                .unwrap();
        // The public gain-map helper also accepts caller pixels with real alpha.
        let live = apply_gainmap(
            &sdr_rgba,
            &gm,
            &meta,
            4.0,
            HdrOutputFormat::Srgb8,
            Unstoppable,
        )
        .unwrap();
        assert_eq!(live.format().alpha(), zenpixels::AlphaMode::Straight);
        for y in 0..live.height() {
            assert!(live.row(y).as_chunks::<4>().0.iter().all(|p| p[3] == 128));
        }
        let mc_cfg = crate::ultrahdr::GainMapConfig::new().with_multi_channel(true);
        let (mc_gm, mc_meta) =
            crate::ultrahdr::compute_gainmap(&hdr, &sdr_rgba, &mc_cfg, Unstoppable).unwrap();
        let mc_jpeg = crate::ultrahdr::encode_with_gainmap(
            &sdr_rgba,
            &mc_gm,
            &mc_meta,
            &crate::encoder::EncoderConfig::ycbcr(85.0, crate::encoder::ChromaSubsampling::Quarter),
            75.0,
            Unstoppable,
        )
        .unwrap();
        let mc_dec = Decoder::new().decode(&mc_jpeg, Unstoppable).unwrap();
        let mut mc_rec = create_hdr_reconstructor(4, 4, mc_dec.extras().unwrap(), 4.0).unwrap();
        assert_eq!(mc_rec.process_rows(&[0.5; 4 * 3], 1).unwrap().len(), 16);

        // Non-RGB ColorSpace (untagged RGB8) falls back to BT.709 primaries in apply_gainmap.
        let untagged_fmt = zenpixels::PixelFormat::new(
            SampleLayout::RGB8,
            zenpixels::ColorSpace::untagged(3, zenpixels::AlphaMode::None),
        )
        .unwrap();
        let untagged_sdr = PixelBuf::from_bytes(vec![128u8; 48], 4, 4, untagged_fmt).unwrap();
        assert!(
            apply_gainmap(
                &untagged_sdr,
                &gm,
                &meta,
                4.0,
                HdrOutputFormat::LinearFloat,
                Unstoppable,
            )
            .is_err()
        );

        // decode_ultrahdr_hdr errors when metadata or secondary gainmap is absent.
        let plain_sdr =
            crate::encoder::EncoderConfig::ycbcr(85.0, crate::encoder::ChromaSubsampling::Quarter)
                .encode_bytes(
                    &[128u8; 4 * 4 * 3],
                    4,
                    4,
                    crate::encoder::PixelLayout::Rgb8Srgb,
                )
                .unwrap();
        assert!(decode_ultrahdr_hdr(&plain_sdr, 4.0, HdrOutputFormat::LinearFloat).is_err());

        let xmp_only_no_gm =
            crate::encoder::EncoderConfig::ycbcr(85.0, crate::encoder::ChromaSubsampling::Quarter)
                .with_segments(
                    crate::encoder::EncoderSegments::new()
                        .set_xmp(&crate::container::xmp::generate_gainmap_xmp(&meta).unwrap()),
                )
                .encode_bytes(
                    &[128u8; 4 * 4 * 3],
                    4,
                    4,
                    crate::encoder::PixelLayout::Rgb8Srgb,
                )
                .unwrap();
        assert!(decode_ultrahdr_hdr(&xmp_only_no_gm, 4.0, HdrOutputFormat::LinearFloat).is_err());

        // decode_result_to_pixel_buffer covers Rgba, Gray, and unsupported output formats.
        let dec_rgba = Decoder::new()
            .with_output(JpegPixelFormat::Rgba)
            .decode(&plain_sdr, Unstoppable)
            .unwrap();
        let buf_rgba = decode_result_to_pixel_buffer(dec_rgba).unwrap();
        assert_eq!(buf_rgba.format().layout(), SampleLayout::RGBA8);
        assert_eq!(buf_rgba.format().alpha(), zenpixels::AlphaMode::Opaque);

        let gray_jpeg = crate::encoder::EncoderConfig::grayscale(85.0)
            .encode_bytes(&[128u8; 16], 4, 4, crate::encoder::PixelLayout::Gray8Srgb)
            .unwrap();
        let dec_gray = Decoder::new()
            .with_output(JpegPixelFormat::Gray)
            .decode(&gray_jpeg, Unstoppable)
            .unwrap();
        let buf_gray = decode_result_to_pixel_buffer(dec_gray).unwrap();
        assert_eq!(buf_gray.format().layout(), SampleLayout::GRAY8);
        assert_eq!(buf_gray.format().alpha(), zenpixels::AlphaMode::None);

        // base_color and prepare_base_pixels map XYB and QYbr ICC profiles to BT.709 / sRGB.
        assert_eq!(
            base_color(Some(&crate::foundation::consts::XYB_ICC_PROFILE)).unwrap(),
            (Primaries::Bt709, Transfer::Srgb)
        );
        assert_eq!(
            base_color(Some(&crate::foundation::consts::QYBR_ICC_PROFILE)).unwrap(),
            (Primaries::Bt709, Transfer::Srgb)
        );
        let sdr = PixelBuf::new(4, 4, zenpixels::PixelFormat::RGB8_SRGB).unwrap();
        let prepared = prepare_base_pixels_with_stop(
            sdr,
            Some(&crate::foundation::consts::QYBR_ICC_PROFILE),
            &Unstoppable,
        )
        .unwrap();
        assert_eq!(prepared.width(), 4);
    }
}
