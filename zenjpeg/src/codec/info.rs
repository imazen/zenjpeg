//! Shared helpers converting zenjpeg header info to zencodec types.

use zencodec::{ImageFormat, ImageInfo};
use zenpixels::PixelFormat;

use super::decode::{select_decode_descriptor, will_auto_orient};

// ── Helpers ─────────────────────────────────────────────────────────────────

/// Convert JpegInfo to zc ImageInfo.
pub(super) fn to_image_info(info: &crate::decode::JpegInfo) -> ImageInfo {
    let mut img_info = ImageInfo::new(
        info.dimensions.width,
        info.dimensions.height,
        ImageFormat::Jpeg,
    )
    .with_bit_depth(info.precision)
    .with_channel_count(info.num_components);

    img_info = project_primary(
        img_info,
        info.icc_profile.as_deref(),
        info.exif.as_deref(),
        info.xmp.as_deref(),
        info.jfif.as_ref(),
        false,
    );

    img_info = img_info.with_progressive(matches!(
        info.mode,
        crate::types::JpegMode::Progressive | crate::types::JpegMode::ArithmeticProgressive
    ));

    img_info
}

/// Use zenmeta for RDF names and structure. An unresolved reference is
/// enough to prevent an ordinary single-image preservation claim.
#[cfg(feature = "metadata")]
fn xmp_signals(packet: &zenmeta::xmp::Packet<'_>) -> Result<(bool, bool), zenmeta::xmp::Error> {
    use crate::container::xmp;
    let hdr = packet.property(xmp::HDRGM_NAMESPACE, "Version")?.is_some()
        || packet
            .property(xmp::HDRGM_NAMESPACE, "GainMapMax")?
            .is_some();
    Ok((hdr, xmp::gain_map_items(packet)?.next().is_some()))
}

fn probe_xmp(xml: &[u8]) -> (bool, bool) {
    #[cfg(feature = "metadata")]
    if let Ok(text) = core::str::from_utf8(xml)
        && let Ok(packet) = zenmeta::xmp::Packet::parse(text)
    {
        // An ambiguous declaration cannot establish absence.
        return xmp_signals(&packet).unwrap_or((true, false));
    }
    // Preserve discovery of incomplete or malformed legacy XMP.
    crate::container::probe::xmp_fingerprint(xml)
}

/// Populate known JPEG auxiliary scope after full primary framing validation.
/// The existing container probe detects all top-level JPEG boundaries, MPF and
/// supported gain-map signals. SCAN_COUNT keeps discovery beyond the first SOS.
/// Recognized auxiliary content stays Unknown until its parameters are parsed;
/// it is never relabeled Absent just because pixel reconstruction was disabled.
pub(super) fn populate_complete_container_scope(data: &[u8], info: &mut ImageInfo) {
    use crate::container::{Wants, probe::probe_with_xmp};
    let probe = probe_with_xmp(
        data,
        Wants::ULTRAHDR_DETECT | Wants::IMAGE_RANGES | Wants::SCAN_COUNT,
        probe_xmp,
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
    if !probe.truncated() && !gain_map && !auxiliary && probe.image_ranges().len() == 1 {
        info.gain_map = zencodec::gainmap::GainMapPresence::Absent;
    }
}

/// Build a [`SourceColor`] from a JPEG header for descriptor derivation.
pub(super) fn source_color_from_header(
    info: &crate::decode::JpegInfo,
) -> zencodec::decode::SourceColor {
    let mut sc = zencodec::decode::SourceColor::default();
    if let Some(ref icc) = info.icc_profile {
        sc = sc.with_icc_profile(icc.clone());
    }
    sc
}

/// Whether reads for `descriptor` need the strip's planes (gray and f32
/// reads of YCbCr frames), which the wave-only scanline reader does not keep.
pub(super) fn needs_plane_reads(descriptor: &PixelFormat) -> bool {
    use zenpixels::{ChannelOrder, SampleType};
    descriptor.layout().sample() == SampleType::F32
        || descriptor.layout().order() == ChannelOrder::Gray
}

/// Derive the correct [`PixelFormat`] for decoded JPEG pixels.
///
/// Uses the shared zencodec utility to map source color metadata to a
/// descriptor that accurately reflects the pixel data's color space.
pub(super) fn decode_descriptor(
    preferred: &[PixelFormat],
    header: &crate::decode::JpegInfo,
    correct_color: Option<&crate::color::icc::TargetColorSpace>,
) -> Result<PixelFormat, crate::error::Error> {
    let base = select_decode_descriptor(preferred, header.num_components, header.precision);
    let sc = source_color_from_header(header);
    // XYB inversion produces sRGB. Native float reconstruction returns linear values.
    decoded_pixel_spec(base, &sc, header.is_xyb, correct_color)
}

pub(super) fn decoded_pixel_spec(
    base: PixelFormat,
    source: &zencodec::decode::SourceColor,
    xyb: bool,
    corrected: Option<&crate::color::icc::TargetColorSpace>,
) -> Result<PixelFormat, crate::error::Error> {
    use crate::color::icc::TargetColorSpace;
    use zenpixels::{Primaries, SampleType, Transfer};

    if xyb {
        return Ok(base);
    }
    if source.icc_profile.is_some() && base.layout().order().is_rgb_family() && corrected.is_some()
    {
        let primaries = match corrected {
            Some(TargetColorSpace::DisplayP3) => Primaries::DisplayP3,
            Some(TargetColorSpace::Rec2020) => Primaries::Bt2020,
            _ => Primaries::Bt709,
        };
        return base
            .with_primaries(primaries)
            .map_err(|error| crate::error::Error::icc_error(alloc::format!("{error}")));
    }
    if base.layout().sample() == SampleType::F32 {
        let origin = source.authoritative_origin();
        let primaries = if let Some(profile) = origin.icc() {
            zenpixels::icc::IccIdentification::from_icc(profile)
                .map_or(Primaries::Unknown, |id| id.primaries())
        } else if let Some(cicp) = origin.cicp() {
            Primaries::from_cicp(cicp.color_primaries).unwrap_or(Primaries::Unknown)
        } else {
            Primaries::Bt709
        };
        return base
            .with_primaries(primaries)
            .and_then(|format| format.with_transfer(Transfer::Linear))
            .map_err(|error| crate::error::Error::icc_error(alloc::format!("{error}")));
    }
    zencodec::helpers::pixel_format_for_decoded_pixels(base.layout(), source, None)
        .map_err(|error| crate::error::Error::icc_error(alloc::format!("{error}")))
}

/// Populate [`ImageInfo`] metadata (ICC / EXIF + orientation / XMP / JFIF
/// resolution) from decoded JPEG extras. Shared by the normal decode path and
/// the Ultra HDR reconstruction path.
pub(super) fn populate_info_from_jpeg_extras(
    info: ImageInfo,
    extras: &crate::decode::DecodedExtras,
    orientation: zencodec::OrientationHint,
) -> ImageInfo {
    let info = project_primary(
        info,
        extras.icc_profile(),
        extras.exif(),
        extras.xmp(),
        extras.jfif().as_ref(),
        will_auto_orient(orientation),
    );
    // Ultra HDR container signal (cheap XMP check, no MPF decode) — adapter
    // parity with heic's `Supplements` population so callers can gate a
    // ReconstructHdr pass on the base decode's info alone.
    #[cfg(feature = "ultrahdr")]
    {
        use crate::ultrahdr::UltraHdrExtras;
        let mut info = info;
        info.supplements.gain_map = extras.is_ultrahdr();
        info
    }
    #[cfg(not(feature = "ultrahdr"))]
    info
}

fn project_primary(
    mut info: ImageInfo,
    icc: Option<&[u8]>,
    exif: Option<&[u8]>,
    xmp: Option<&str>,
    jfif: Option<&crate::encode::extras::JfifInfo>,
    oriented: bool,
) -> ImageInfo {
    if let Some(icc) = icc {
        info = info.with_icc_profile(icc.to_vec());
    }
    if let Some(exif) = exif {
        if let Some(orient) = crate::lossless::parse_exif_orientation(exif) {
            info = info.with_orientation(if oriented {
                zencodec::Orientation::Identity
            } else {
                zencodec::Orientation::from_exif(orient).unwrap_or_default()
            });
        }
        info = info.with_exif(crate::encode::exif::strip_app1_exif_header(exif).to_vec());
    }
    if let Some(xmp) = xmp {
        info = info.with_xmp(xmp.as_bytes().to_vec());
    }
    if let Some(resolution) = jfif.and_then(jfif_to_resolution) {
        info = info.with_resolution(resolution);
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
    let mut icc = crate::container::chunks::IccChunks::new();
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
                let text = core::str::from_utf8(xml).map_err(|_| invalid())?;
                if text.is_empty() || xmp.replace(xml).is_some() {
                    return Err(invalid());
                }
                #[cfg(feature = "metadata")]
                let signals = zenmeta::xmp::Packet::parse(text)
                    .and_then(|packet| xmp_signals(&packet))
                    .map_err(|_| invalid())?;
                #[cfg(not(feature = "metadata"))]
                let signals = probe_xmp(xml);
                if signals != (false, false) {
                    return Err(Error::unsupported_feature(
                        "native JPEG cannot preserve a gain map",
                    ));
                }
            }
            MarkerKind::App(2) if bytes.starts_with(b"ICC_PROFILE\0") => {
                let [seq, count, payload @ ..] = &bytes[12..] else {
                    return Err(invalid());
                };
                if payload.is_empty() {
                    return Err(invalid());
                }
                icc.push(*seq, *count, payload).map_err(|_| invalid())?;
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
    let parts = icc.parts().map_err(|_| invalid())?;
    match (parts.is_empty(), info.source_color.icc_profile.as_deref()) {
        (true, None) => {}
        (false, Some(profile)) => {
            zenpixels::validate_icc_structure(profile).map_err(|_| invalid())?;
            let mut remaining = profile;
            for part in parts.iter().flatten() {
                remaining = remaining.strip_prefix(*part).ok_or_else(invalid)?;
            }
            if !remaining.is_empty() {
                return Err(invalid());
            }
        }
        _ => return Err(invalid()),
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

    #[cfg(feature = "metadata")]
    #[test]
    fn native_xmp_uses_namespaces_and_ignores_comments() {
        let base = include_bytes!("../../tests/testdata/non_interleaved/int420_88x54.jpg");
        let check = |xml: &str, gain: bool| {
            let mut data = base[..2].to_vec();
            segment(
                &mut data,
                0xe1,
                b"http://ns.adobe.com/xap/1.0/\0",
                xml.as_bytes(),
            );
            data.extend_from_slice(&base[2..]);
            let mut info = to_image_info(&DecodeConfig::new().read_info(&data).unwrap());
            if xml == "<x/>" {
                assert!(!crate::container::is_ultrahdr(&data));
            }
            assert_eq!(
                validate_native_carriers(&data, &info, true, &enough::Unstoppable).is_err(),
                gain,
                "{xml}"
            );
            super::populate_complete_container_scope(&data, &mut info);
            assert_eq!(info.supplements.gain_map, gain, "{xml}");
        };
        check("<x><!-- hdrgm:Version --></x>", false);
        check("<x/>", false);
        assert_eq!(super::probe_xmp(b"\xffhdrgm:Version"), (true, false));
        check(
            "<r:RDF xmlns:r='http://www.w3.org/1999/02/22-rdf-syntax-ns#'><r:Description xmlns:g='http://ns.adobe.com/hdr-gain-map/1.0/' g:Version='1'><g:Version>2</g:Version></r:Description></r:RDF>",
            true,
        );
        for property in ["g:Version='1.0'", "g:GainMapMax='2.0'"] {
            check(
                &format!(
                    "<r:RDF xmlns:r='http://www.w3.org/1999/02/22-rdf-syntax-ns#'><r:Description xmlns:g='http://ns.adobe.com/hdr-gain-map/1.0/' {property}/></r:RDF>"
                ),
                true,
            );
        }
        check(
            r#"<r:RDF xmlns:r="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
            <r:Description xmlns:c="http://ns.google.com/photos/1.0/container/"
                           xmlns:i="http://ns.google.com/photos/1.0/container/item/">
            <c:Directory><r:Seq><r:li r:parseType="Resource"><c:Item xmlns:other="urn:other" other:Semantic="GainMap" i:Semantic='GainMap'/>
            </r:li></r:Seq></c:Directory></r:Description></r:RDF>"#,
            true,
        );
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

        #[cfg(feature = "metadata")]
        {
            let mut malformed = data.clone();
            let at = malformed.windows(xmp.len()).position(|w| w == xmp).unwrap();
            malformed[at + xmp.len() - 2] = b'y';
            let projected = to_image_info(&DecodeConfig::new().read_info(&malformed).unwrap());
            assert!(
                validate_native_carriers(&malformed, &projected, true, &enough::Unstoppable)
                    .is_err()
            );
        }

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
