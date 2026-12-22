//! Shared helpers converting zenjpeg header info to zencodec types.

use zencodec::{ImageFormat, ImageInfo};
use zenpixels::PixelFormat;

use super::decode::{select_decode_descriptor, will_auto_orient};

// ── Helpers ─────────────────────────────────────────────────────────────────

/// Zero-allocation byte-slice substring check (`needle` in `haystack`).
#[inline]
fn bytes_contains(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

/// Fast, feature-independent substring check for UltraHDR / ISO 21496-1 gain-map
/// XMP markers (`hdrgm:` namespace or GContainer `Item:Semantic="GainMap"`).
pub(super) fn xmp_indicates_gain_map(xmp: &[u8]) -> bool {
    bytes_contains(xmp, b"hdrgm:")
        || bytes_contains(xmp, b"http://ns.adobe.com/hdr-gain-map/")
        || (bytes_contains(xmp, b"Item:Semantic") && bytes_contains(xmp, b"GainMap"))
}

/// Scan JPEG APP1 XMP segments before the first `SOS` (`0xFF 0xDA`) for gain-map
/// XMP markers using pure byte-slice substring matching.
///
/// Works in every feature configuration (including builds without `metadata`)
/// and even when `DecodePolicy` disables XMP preservation (`allow_xmp = false`).
pub(super) fn jpeg_headers_indicate_gain_map(data: &[u8]) -> bool {
    const XMP_STD_PREFIX: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
    const XMP_EXT_PREFIX: &[u8] = b"http://ns.adobe.com/xmp/extension/\0";

    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return false;
    }
    let mut i = 2usize;
    while i + 1 < data.len() {
        // Skip any non-marker fill bytes or padding 0xFF bytes.
        if data[i] != 0xFF {
            i += 1;
            continue;
        }
        while i < data.len() && data[i] == 0xFF {
            i += 1;
        }
        if i >= data.len() {
            break;
        }
        let marker = data[i];
        i += 1;
        // Stop at SOS (0xDA) or EOI (0xD9).
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        // Standalone markers (RST0..RST7, TEM, SOI) have no length field.
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if i + 2 > data.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
        if seg_len < 2 {
            break;
        }
        let payload_start = i + 2;
        let payload_end = payload_start.saturating_add(seg_len - 2).min(data.len());
        if marker == 0xE1 {
            let payload = &data[payload_start..payload_end];
            if let Some(xmp) = payload
                .strip_prefix(XMP_STD_PREFIX)
                .or_else(|| payload.strip_prefix(XMP_EXT_PREFIX))
                && xmp_indicates_gain_map(xmp)
            {
                return true;
            }
        }
        i = payload_end;
    }
    false
}

/// Convert JpegInfo to zc ImageInfo.
pub(super) fn to_image_info(info: &crate::decode::JpegInfo) -> ImageInfo {
    let mut img_info = ImageInfo::new(
        info.dimensions.width,
        info.dimensions.height,
        ImageFormat::Jpeg,
    )
    .with_bit_depth(info.precision)
    .with_channel_count(info.num_components);

    if let Some(ref icc) = info.icc_profile {
        img_info = img_info.with_icc_profile(icc.clone());
    }
    if let Some(ref exif) = info.exif {
        if let Some(orient) = crate::lossless::parse_exif_orientation(exif) {
            img_info = img_info
                .with_orientation(zencodec::Orientation::from_exif(orient).unwrap_or_default());
        }
        // The zencodec EXIF blob is the TIFF structure (module docs).
        img_info = img_info.with_exif(crate::encode::exif::strip_app1_exif_header(exif).to_vec());
    }
    if let Some(ref xmp) = info.xmp {
        img_info = img_info.with_xmp(xmp.as_bytes().to_vec());
        // Fast unconditional substring check works even without `feature = "metadata"`.
        if xmp_indicates_gain_map(xmp.as_bytes()) {
            img_info.supplements.gain_map = true;
            // When `metadata` is compiled in, also parse full numeric gain-map
            // parameters into `GainMapPresence::Available` without decoding pixels.
            #[cfg(feature = "metadata")]
            if let Ok((metadata, _item_len)) = crate::container::xmp::parse_xmp(xmp) {
                img_info.gain_map = zencodec::gainmap::GainMapPresence::Available(
                    alloc::boxed::Box::new(zencodec::gainmap::GainMapInfo::new(metadata, 0, 0, 0)),
                );
            }
        }
    }

    if let Some(ref jfif) = info.jfif
        && let Some(resolution) = jfif_to_resolution(jfif)
    {
        img_info = img_info.with_resolution(resolution);
    }

    img_info = img_info.with_progressive(matches!(
        info.mode,
        crate::types::JpegMode::Progressive | crate::types::JpegMode::ArithmeticProgressive
    ));

    img_info
}

/// Populate known JPEG auxiliary scope after full primary framing validation.
/// The existing container probe detects all top-level JPEG boundaries, MPF and
/// supported gain-map signals. SCAN_COUNT keeps discovery beyond the first SOS.
/// Recognized auxiliary content stays Unknown until its parameters are parsed;
/// it is never relabeled Absent just because pixel reconstruction was disabled.
pub(super) fn populate_complete_container_scope(data: &[u8], info: &mut ImageInfo) {
    use crate::container::{Wants, probe};
    let probe = probe(
        data,
        Wants::ULTRAHDR_DETECT | Wants::IMAGE_RANGES | Wants::SCAN_COUNT,
    );
    populate_probe_scope(&probe, info);
}

fn populate_probe_scope(probe: &crate::container::ContainerProbe, info: &mut ImageInfo) {
    use crate::container::GainMapPresence;
    let multiple = probe.image_ranges().len() > 1;
    let gain_map = probe.gainmap_presence() != GainMapPresence::None;
    let auxiliary = multiple || probe.mpf().is_some();
    info.supplements.gain_map |= gain_map;
    info.supplements.auxiliary |= auxiliary;
    if multiple {
        info.sequence = zencodec::ImageSequence::Multi {
            image_count: (probe.image_ranges().len() < 8)
                .then_some(probe.image_ranges().len() as u32),
            random_access: true,
        };
    }
    if !probe.truncated()
        && !gain_map
        && !auxiliary
        && probe.image_ranges().len() == 1
        && matches!(info.gain_map, zencodec::gainmap::GainMapPresence::Unknown)
    {
        info.gain_map = zencodec::gainmap::GainMapPresence::Absent;
    }
}

/// Build a [`SourceColor`] from a JPEG header for descriptor derivation.
pub(super) fn source_color_from_header(
    info: &crate::decode::JpegInfo,
) -> zencodec::decode::SourceColor {
    let mut sc = zencodec::decode::SourceColor::default().with_channel_count(info.num_components);
    if let Some(ref icc) = info.icc_profile {
        sc = sc.with_icc_profile(icc.clone());
    }
    sc
}

pub(super) fn pixel_color_error(error: whereat::At<zenpixels::ColorError>) -> crate::error::Error {
    crate::error::Error::icc_error(alloc::format!("{error}"))
}

/// Derive the correct [`PixelFormat`] for decoded JPEG pixels.
///
/// Uses the shared zencodec utility to map source color metadata to a
/// descriptor that accurately reflects the pixel data's color space.
pub(super) fn decode_descriptor(
    preferred: &[PixelFormat],
    header: &crate::decode::JpegInfo,
    cmyk_handling: super::decode::CmykHandling,
) -> Result<PixelFormat, crate::error::Error> {
    let base = select_decode_descriptor(
        preferred,
        header.num_components,
        header.precision,
        header.mode,
        cmyk_handling,
    );
    let sc = source_color_from_header(header);
    // XYB and QYbr inversion produce sRGB. Native float reconstruction returns linear values.
    decoded_pixel_spec(base, &sc, header.is_xyb || header.is_qybr())
}

pub(super) fn decoded_pixel_spec(
    base: PixelFormat,
    source: &zencodec::decode::SourceColor,
    xyb: bool,
) -> Result<PixelFormat, crate::error::Error> {
    use zenpixels::{Primaries, SampleType, Transfer};

    let format = if xyb {
        base
    } else if base.layout().sample() == SampleType::F32 && !base.layout().order().is_cmyk_family() {
        let origin = source.authoritative_origin();
        let primaries = if let Some(profile) = origin.icc() {
            zenpixels::icc::IccIdentification::from_icc(profile)
                .map_or(Primaries::Unknown, |id| id.primaries())
        } else if let Some(cicp) = origin.cicp() {
            Primaries::from_cicp(cicp.color_primaries).unwrap_or(Primaries::Unknown)
        } else {
            Primaries::Bt709
        };
        base.with_primaries(primaries)
            .and_then(|format| format.with_transfer(Transfer::Linear))
            .map_err(pixel_color_error)?
    } else if matches!(source.channel_count, Some(1 | 3))
        && source
            .icc_profile
            .as_deref()
            .and_then(zenpixels::IccColorSpace::from_icc)
            == Some(zenpixels::IccColorSpace::Cmyk)
    {
        // A CMYK profile cannot describe a one- or three-component JPEG.
        // Keep the bytes as provenance and leave the sample color unknown.
        // A converted four-component source still needs normal ICC validation.
        provisional_format(&base)?
    } else {
        zencodec::helpers::pixel_format_for_decoded_pixels(base.layout(), source, None)
            .map_err(pixel_color_error)?
    };
    // Generic layout and ICC helpers cannot know the decoder filled alpha.
    if format.order().has_alpha_slot() {
        format
            .with_alpha(zenpixels::AlphaMode::Opaque)
            .map_err(pixel_color_error)
    } else {
        Ok(format)
    }
}

/// Populate [`ImageInfo`] metadata (ICC / EXIF + orientation / XMP / JFIF
/// resolution) from decoded JPEG extras. Shared by the normal decode path and
/// the Ultra HDR reconstruction path.
pub(super) fn populate_info_from_jpeg_extras(
    mut info: ImageInfo,
    extras: &crate::decode::DecodedExtras,
    orientation: zencodec::OrientationHint,
) -> ImageInfo {
    if let Some(icc) = extras.icc_profile() {
        info = info.with_icc_profile(icc.to_vec());
    }
    if let Some(exif) = extras.exif() {
        if let Some(orient) = crate::lossless::parse_exif_orientation(exif) {
            // If auto-orient was applied, report Identity; else source
            if will_auto_orient(orientation) {
                info = info.with_orientation(zencodec::Orientation::Identity);
            } else {
                info = info
                    .with_orientation(zencodec::Orientation::from_exif(orient).unwrap_or_default());
            }
        }
        // The zencodec EXIF blob is the TIFF structure (module docs).
        info = info.with_exif(crate::encode::exif::strip_app1_exif_header(exif).to_vec());
    }
    if let Some(xmp) = extras.xmp() {
        info = info.with_xmp(xmp.as_bytes().to_vec());
    }
    // Populate resolution from JFIF APP0 density.
    if let Some(jfif) = extras.jfif()
        && let Some(resolution) = jfif_to_resolution(&jfif)
    {
        info = info.with_resolution(resolution);
    }
    // Ultra HDR container signal (cheap XMP check, no MPF decode) — adapter
    // parity with heic's `Supplements` population so callers can gate a
    // ReconstructHdr pass on the base decode's info alone.
    #[cfg(feature = "ultrahdr")]
    {
        use crate::ultrahdr::UltraHdrExtras;
        info.supplements.gain_map = extras.is_ultrahdr();
    }
    info
}

/// Convert JFIF density info to a zencodec [`Resolution`](zencodec::Resolution).
///
/// Retain non-square unknown-unit aspect separately from physical density.
/// Square unknown-unit pixels need no override of JPEG's ordinary square-pixel
/// interpretation. Zero density fields remain unavailable.
pub(super) fn jfif_to_resolution(
    jfif: &crate::encode::extras::JfifInfo,
) -> Option<zencodec::Resolution> {
    use crate::encode::extras::DensityUnits;
    use zencodec::ResolutionUnit;

    if jfif.x_density == 0 || jfif.y_density == 0 {
        return None;
    }

    let unit = match jfif.density_units {
        DensityUnits::PixelsPerInch => ResolutionUnit::Inch,
        DensityUnits::PixelsPerCm => ResolutionUnit::Centimeter,
        DensityUnits::None if jfif.x_density == jfif.y_density => return None,
        DensityUnits::None => ResolutionUnit::Unknown,
    };

    Some(zencodec::Resolution {
        x: jfif.x_density as f64,
        y: jfif.y_density as f64,
        unit,
    })
}

#[cfg(test)]
mod scope_tests {
    use super::*;

    #[test]
    fn incomplete_and_empty_containers_do_not_prove_gain_map_absence() {
        let truncated = crate::container::ContainerProbe {
            truncated: true,
            ..Default::default()
        };
        let mut info = ImageInfo::new(1, 1, ImageFormat::Jpeg);
        populate_probe_scope(&truncated, &mut info);
        assert_eq!(info.gain_map, zencodec::gainmap::GainMapPresence::Unknown);
        for data in [&[][..], &[0xff, 0xd8][..]] {
            let mut info = ImageInfo::new(1, 1, ImageFormat::Jpeg);
            populate_complete_container_scope(data, &mut info);
            assert_eq!(info.gain_map, zencodec::gainmap::GainMapPresence::Unknown);
            assert!(!info.supplements.auxiliary);
            assert!(!info.supplements.gain_map);
        }
    }
}

/// Keep the negotiated physical layout while source interpretation is unresolved.
pub(super) fn provisional_format(format: &PixelFormat) -> Result<PixelFormat, crate::error::Error> {
    use zenpixels::{ChannelOrder, ColorSpace, Primaries, SignalRange, Transfer};
    let alpha = format.color().alpha();
    let color = if format.layout().order() == ChannelOrder::Gray {
        ColorSpace::gray(Transfer::Unknown, SignalRange::Full, alpha, None)
    } else {
        ColorSpace::rgb(
            Primaries::Unknown,
            Transfer::Unknown,
            SignalRange::Full,
            alpha,
            None,
        )
    };
    PixelFormat::new(format.layout(), color)
        .map_err(|err| crate::error::Error::icc_error(alloc::format!("{err}")))
}

/// Validate the raw carrier set before exposing a header snapshot or final facts.
/// The convenience metadata projection alone can omit bad, duplicate or
/// unsupported records. Marker payloads are borrowed from the charged capture.
pub(super) fn validate_native_carriers(
    markers: &[u8],
    info: &ImageInfo,
    final_scan: bool,
    stop: &dyn enough::Stop,
) -> crate::error::Result<()> {
    use crate::container::marker::{MarkerKind, iter};
    use crate::error::Error;

    let invalid = || Error::invalid_jpeg_data("invalid or conflicting native JPEG metadata");
    let mut icc = [None; 256];
    let mut icc_count = None;
    let mut exif = None;
    let mut xmp = None;
    #[cfg(feature = "metadata")]
    let mut coding_record = false;
    let mut jfif = false;
    let mut adobe = false;
    let mut scans = 0;
    let mut eoi = false;
    for marker in iter(markers) {
        stop.check()?;
        let bytes = marker.payload;
        match marker.kind {
            MarkerKind::Sos => {
                scans += 1;
                if !final_scan {
                    break;
                }
            }
            MarkerKind::Eoi => eoi = true,
            MarkerKind::App(0)
                if scans == 0
                    && !jfif
                    && bytes.starts_with(b"JFIF\0")
                    && bytes.len() == 14
                    && bytes[12..] == [0, 0] =>
            {
                jfif = true;
            }
            MarkerKind::App(14)
                if scans == 0 && !adobe && bytes.starts_with(b"Adobe") && bytes.len() == 12 =>
            {
                adobe = true;
            }
            MarkerKind::App(1) if bytes.starts_with(b"Exif\0\0") => {
                let tiff = &bytes[6..];
                if exif.replace(tiff).is_some() || zenmeta::exif::Exif::parse(tiff).is_none() {
                    return Err(invalid());
                }
            }
            MarkerKind::App(1) if bytes.starts_with(b"http://ns.adobe.com/xap/1.0/\0") => {
                let xml = &bytes[b"http://ns.adobe.com/xap/1.0/\0".len()..];
                if xml.is_empty()
                    || core::str::from_utf8(xml).is_err()
                    || xmp.replace(xml).is_some()
                {
                    return Err(invalid());
                }
            }
            MarkerKind::App(2) if bytes.starts_with(b"ICC_PROFILE\0") => {
                let [seq, count, payload @ ..] = &bytes[12..] else {
                    return Err(invalid());
                };
                if *seq == 0
                    || seq > count
                    || payload.is_empty()
                    || icc_count.is_some_and(|old| old != *count)
                    || icc[usize::from(*seq)].replace(payload).is_some()
                {
                    return Err(invalid());
                }
                icc_count = Some(*count);
            }
            // The encoder's own validated parameter record describes the
            // encoded scan. Re-encoding generates a new coding record.
            #[cfg(feature = "metadata")]
            MarkerKind::App(15)
                if scans == 0
                    && !coding_record
                    && crate::detect::record::EncodeRecord::from_payload(bytes).is_some_and(
                        |mut record| {
                            record.verify_against(markers);
                            record.verified && record.to_payload() == bytes
                        },
                    ) =>
            {
                coding_record = true;
            }
            MarkerKind::App(_) | MarkerKind::Com => {
                return Err(Error::unsupported_feature(
                    "unsupported native JPEG ancillary record",
                ));
            }
            _ => {}
        }
    }
    if scans != 1
        || (final_scan && !eoi)
        || exif != info.embedded_metadata.exif.as_deref()
        || xmp != info.embedded_metadata.xmp.as_deref()
    {
        return Err(invalid());
    }
    match (icc_count, info.source_color.icc_profile.as_deref()) {
        (None, None) => {}
        (Some(count), Some(profile)) => {
            zenpixels::validate_icc_structure(profile).map_err(|_| invalid())?;
            let mut remaining = profile;
            for part in &icc[1..=usize::from(count)] {
                remaining = remaining
                    .strip_prefix(part.ok_or_else(invalid)?)
                    .ok_or_else(invalid)?;
            }
            if !remaining.is_empty() {
                return Err(invalid());
            }
        }
        _ => return Err(invalid()),
    }
    let probe = crate::container::probe(markers, crate::container::Wants::ULTRAHDR_DETECT);
    if probe.gainmap_presence() != crate::container::GainMapPresence::None {
        return Err(Error::unsupported_feature(
            "native JPEG cannot preserve a gain map",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod native_carrier_tests {
    use super::{to_image_info, validate_native_carriers};
    use crate::container::{MarkerKind, marker};
    use crate::decode::DecodeConfig;
    use crate::error::ErrorKind;

    fn segment(out: &mut Vec<u8>, mark: u8, prefix: &[u8], payload: &[u8]) {
        out.extend_from_slice(&[0xff, mark]);
        out.extend_from_slice(
            &u16::try_from(2 + prefix.len() + payload.len())
                .unwrap()
                .to_be_bytes(),
        );
        out.extend_from_slice(prefix);
        out.extend_from_slice(payload);
    }

    #[test]
    fn native_carrier_validator_checks_marker_and_info_agreement() {
        let base = include_bytes!("../../tests/testdata/non_interleaved/int420_88x54.jpg");
        let mut exif = zenmeta::exif::Exif::new(zenmeta::exif::TextEncoding::Ascii);
        exif.set_orientation(zencodec::Orientation::Rotate90);
        let exif_bytes = exif.to_bytes();
        let xmp = b"<x>native-carrier witness</x>";
        let zenpixels_convert::icc_profiles::SynthesizedIcc::Profile(profile) =
            zenpixels_convert::icc_profiles::SynthesizedIcc::for_cicp(zencodec::Cicp::new(
                12, 13, 0, true,
            ))
        else {
            panic!("expected an actual Display P3 profile");
        };
        let with_profile = |icc: &[u8]| {
            let mut data = base[..2].to_vec();
            segment(&mut data, 0xe1, b"Exif\0\0", &exif_bytes);
            segment(&mut data, 0xe1, b"http://ns.adobe.com/xap/1.0/\0", xmp);
            segment(&mut data, 0xe2, b"ICC_PROFILE\0\x01\x01", icc);
            data.extend_from_slice(&base[2..]);
            data
        };
        let data = with_profile(&profile);
        let info = to_image_info(&DecodeConfig::new().read_info(&data).unwrap());
        assert_eq!(
            info.embedded_metadata.exif.as_deref(),
            Some(exif_bytes.as_slice())
        );
        assert_eq!(info.embedded_metadata.xmp.as_deref(), Some(xmp.as_slice()));
        assert_eq!(
            info.source_color.icc_profile.as_deref(),
            Some(profile.as_ref())
        );
        validate_native_carriers(&data, &info, true, &enough::Unstoppable).unwrap();

        let sos = marker::iter(&data)
            .find(|span| span.kind == MarkerKind::Sos)
            .unwrap();
        let entropy_end = data.strip_suffix(&[0xff, 0xd9]).unwrap();
        let mut second_scan = entropy_end.to_vec();
        segment(&mut second_scan, 0xda, &[], sos.payload);
        second_scan.extend_from_slice(&[0xff, 0xd9]);
        let short_icc = with_profile(&profile[..profile.len() - 1]);
        exif.set_orientation(zencodec::Orientation::Rotate180);
        let other_exif = info.clone().with_exif(exif.to_bytes());
        let other_xmp = info.clone().with_xmp(b"<x>different XMP</x>".to_vec());

        // Only the fields passed to this private validator are changed.
        // These mismatches are not evidence of inconsistent parser output.
        for (case, markers, reported) in [
            ("additional SOS", second_scan.as_slice(), &info),
            ("missing EOI", entropy_end, &info),
            ("different EXIF", data.as_slice(), &other_exif),
            ("different XMP", data.as_slice(), &other_xmp),
            ("short matching ICC prefix", short_icc.as_slice(), &info),
        ] {
            let error = validate_native_carriers(markers, reported, true, &enough::Unstoppable)
                .unwrap_err();
            assert!(
                matches!(
                    error.kind(),
                    ErrorKind::InvalidJpegData {
                        reason: "invalid or conflicting native JPEG metadata"
                    }
                ),
                "{case}: {error}"
            );
        }

        // Non-gray, non-RGB layout fails ColorSpace/layout compatibility in provisional_format.
        let gray_alpha = zenpixels::PixelFormat::new(
            zenpixels::SampleLayout::GRAYA8,
            zenpixels::ColorSpace::gray(
                zenpixels::Transfer::Srgb,
                zenpixels::SignalRange::Full,
                zenpixels::AlphaMode::Straight,
                None,
            ),
        )
        .unwrap();
        let err = super::provisional_format(&gray_alpha).unwrap_err();
        assert!(matches!(err.kind(), ErrorKind::IccError { .. }), "{err}");
    }
}
