//! One-call decoding into any pixel layout and colour space, and encoding
//! from any pixel layout and colour space.
//!
//! The rest of zenjpeg returns pixels in the file's own colour space, with
//! its ICC profile beside them, and encodes the pixel layouts the encoder
//! supports natively. `easy` adds the conversions on both sides: colour
//! management (sRGB, Display P3, BT.2020 or any ICC profile, through pure-Rust
//! LCMS), layout and precision changes, orientation, and with the `ultrahdr`
//! feature, Ultra HDR gain maps.
//!
//! ```no_run
//! use zencodec::OrientationHint;
//! use zenjpeg::easy::{ColorTarget, Decode, Encode};
//! use zenpixels::SampleLayout;
//!
//! # fn run(jpeg: &[u8]) -> Result<(), whereat::At<zencodec::CodecError>> {
//! // Upright Display P3 RGBA, whatever profile and orientation the file has.
//! let image = Decode::new(jpeg)
//!     .with_layout(SampleLayout::RGBA8)
//!     .with_color(ColorTarget::DisplayP3)
//!     .with_orientation(OrientationHint::Correct)
//!     .decode()?;
//!
//! // Written as sRGB, 4:4:4, baseline.
//! let jpeg = Encode::new(85.0)
//!     .with_color(ColorTarget::Srgb)
//!     .with_subsampling(zenjpeg::encoder::ChromaSubsampling::None)
//!     .with_progressive(false)
//!     .encode(image.as_view())?;
//! # let _ = jpeg; Ok(()) }
//! ```
//!
//! Both sides hold the whole image: rotation needs the full frame, and the
//! conversion makes a second buffer unless the decoder already produced the
//! target. Use [`JpegDecoderConfig`] and [`JpegEncoderConfig`] directly to
//! stream rows.
//!
//! Colour conversion uses relative colorimetric rendering; SDR colours
//! outside the target gamut are clipped, while HDR keeps values above SDR
//! white. Precision and range may be reduced to reach
//! the target (for example 16-bit or float samples to 8-bit). JPEG stores no
//! alpha: decoded alpha is opaque, and the encoder ignores the alpha of its
//! input.

use alloc::borrow::Cow;
use alloc::sync::Arc;
use alloc::vec::Vec;

use whereat::At;
use zencodec::decode::{Decode as _, DecodeJob as _, DecoderConfig as _, SourceColor};
use zencodec::encode::{EncodeJob as _, Encoder as _, EncoderConfig as _};
use zencodec::{CodecError, Metadata, MetadataPolicy, OrientationHint, ResourceLimits};
use zenpixels::{
    AlphaMode, ColorSpace, DiffuseWhite, PixelBuf, PixelFormat, PixelView, PixelViewMut, Primaries,
    RenderingIntent, SampleLayout, SampleType, Transfer,
};
use zenpixels_convert::{ConvertExt as _, ConvertPolicy, GamutPolicy, Lcms};

use crate::encoder::{ChromaSubsampling, EncoderConfig};
use crate::error::Error;
use crate::{JpegDecoderConfig, JpegEncoderConfig};

/// A colour space for [`Decode`] to return or [`Encode`] to write.
///
/// 8- and 16-bit samples use the sRGB transfer curve (as sRGB and Display P3
/// define it), float samples hold linear light. HDR output from
/// [`Decode::with_gain_map`] uses PQ for 16-bit samples, and linear light
/// with 1.0 = SDR white (203 cd/m², ITU-R BT.2408) for float.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColorTarget {
    /// The source's colour space: the file's when decoding, the pixels'
    /// when encoding. Only the layout and precision change.
    Keep,
    /// sRGB: BT.709 primaries, D65 white.
    Srgb,
    /// Display P3: P3 primaries, D65 white.
    DisplayP3,
    /// BT.2020 primaries, D65 white.
    Bt2020,
    /// The colour space an ICC profile describes, for 8- and 16-bit SDR
    /// samples. The profile is embedded when encoding.
    Icc(Arc<[u8]>),
}

/// Decode a JPEG into a chosen pixel layout and colour space.
///
/// Defaults: [`SampleLayout::RGB8`], [`ColorTarget::Srgb`] and
/// [`OrientationHint::Correct`], which is what browsers show.
#[derive(Clone)]
#[must_use]
pub struct Decode<'a> {
    data: &'a [u8],
    layout: SampleLayout,
    color: ColorTarget,
    orientation: OrientationHint,
    #[cfg(feature = "ultrahdr")]
    gain_map: zencodec::gainmap::GainMapRender,
    limits: ResourceLimits,
    pulse: Option<how_far::SharedPulse>,
}

impl core::fmt::Debug for Decode<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut s = f.debug_struct("Decode");
        s.field("data_len", &self.data.len())
            .field("layout", &self.layout)
            .field("color", &self.color)
            .field("orientation", &self.orientation);
        #[cfg(feature = "ultrahdr")]
        s.field("gain_map", &self.gain_map);
        s.field("limits", &self.limits)
            .field("pulse", &self.pulse.is_some())
            .finish()
    }
}

impl<'a> Decode<'a> {
    /// Decode `data` to upright sRGB RGB8.
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            layout: SampleLayout::RGB8,
            color: ColorTarget::Srgb,
            orientation: OrientationHint::Correct,
            #[cfg(feature = "ultrahdr")]
            gain_map: zencodec::gainmap::GainMapRender::BaseOnly,
            limits: ResourceLimits::none(),
            pulse: None,
        }
    }

    /// The sample layout to return: any RGB, RGBA, BGRA, RGBX or gray
    /// layout zenpixels describes, 8-bit, 16-bit or float.
    pub fn with_layout(mut self, layout: SampleLayout) -> Self {
        self.layout = layout;
        self
    }

    /// The colour space to return.
    pub fn with_color(mut self, color: ColorTarget) -> Self {
        self.color = color;
        self
    }

    /// How to handle the file's EXIF orientation.
    ///
    /// With [`OrientationHint::Preserve`] the pixels keep the stored
    /// orientation and the returned buffer records it
    /// ([`PixelBuf::orientation`]).
    pub fn with_orientation(mut self, orientation: OrientationHint) -> Self {
        self.orientation = orientation;
        self
    }

    /// Whether to apply an Ultra HDR gain map (default
    /// [`BaseOnly`](zencodec::gainmap::GainMapRender::BaseOnly): the SDR
    /// image).
    ///
    /// With [`ReconstructHdr`](zencodec::gainmap::GainMapRender::ReconstructHdr)
    /// the output is HDR (see [`ColorTarget`]): request a 16-bit or float
    /// layout. A file without a gain map then decodes as SDR content in that
    /// HDR encoding. [`Components`](zencodec::gainmap::GainMapRender::Components)
    /// is refused: `easy` returns one image.
    #[cfg(feature = "ultrahdr")]
    pub fn with_gain_map(mut self, render: zencodec::gainmap::GainMapRender) -> Self {
        self.gain_map = render;
        self
    }

    /// Resource limits for the decode (dimensions, memory, input size).
    pub fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Cooperative cancellation and progress for the decode.
    pub fn with_pulse(mut self, pulse: how_far::SharedPulse) -> Self {
        self.pulse = Some(pulse);
        self
    }

    /// Decode into a new buffer in the chosen layout and colour space.
    pub fn decode(self) -> Result<PixelBuf, At<CodecError>> {
        let (layout, color, hdr) = (self.layout, self.color.clone(), self.hdr());
        let decoded = self.decode_for(layout)?;
        let target = target_format(layout, &color, decoded.format(), hdr)?;
        if decoded.format() == &target {
            return Ok(decoded);
        }
        let decoded = opaque_for(decoded, target.layout())?;
        let orientation = decoded.orientation();
        let mut converted = decoded
            .convert_to(&target, &policy(hdr))
            .map_err(conversion_error)?;
        converted.set_orientation(orientation);
        Ok(converted)
    }

    /// Decode into `dst`, converting to `dst`'s pixel format (layout and
    /// colour space). The layout and colour set on this builder are ignored.
    ///
    /// `dst` must have the output dimensions: the stored size, swapped when
    /// the applied orientation turns the image by 90 degrees.
    pub fn decode_into(self, dst: &mut PixelViewMut<'_>) -> Result<(), At<CodecError>> {
        let hdr = self.hdr();
        let decoded = opaque_for(
            self.decode_for(dst.format().layout())?,
            dst.format().layout(),
        )?;
        if (decoded.width(), decoded.height()) != (dst.width(), dst.height()) {
            return Err(Error::invalid_dimensions(
                dst.width(),
                dst.height(),
                "destination size differs from the decoded, oriented image",
            )
            .into());
        }
        decoded
            .as_view()
            .convert_into(dst, &policy(hdr))
            .map_err(conversion_error)
    }

    #[cfg(feature = "ultrahdr")]
    fn hdr(&self) -> bool {
        matches!(
            self.gain_map,
            zencodec::gainmap::GainMapRender::ReconstructHdr { .. }
        )
    }

    #[cfg(not(feature = "ultrahdr"))]
    fn hdr(&self) -> bool {
        false
    }

    /// Decode in the file's colour space, in the layout closest to `target`
    /// that the decoder labels exactly.
    fn decode_for(self, target: SampleLayout) -> Result<PixelBuf, At<CodecError>> {
        let hdr = self.hdr();
        let mut job = JpegDecoderConfig::new()
            .job()
            .with_limits(self.limits)
            .with_orientation(self.orientation);
        #[cfg(feature = "ultrahdr")]
        {
            if self.gain_map == zencodec::gainmap::GainMapRender::Components {
                return Err(Error::unsupported_feature(
                    "easy::Decode returns one image; use the zencodec decoder for gain-map components",
                )
                .into());
            }
            job = job.with_gain_map_render(self.gain_map);
        }
        if let Some(pulse) = self.pulse {
            job = job.with_pulse(pulse);
        }
        let info = job.probe(self.data)?;
        // Gain-map reconstruction produces linear float RGBA.
        let layout = if hdr {
            SampleLayout::RGBAF32
        } else {
            decode_layout(target, &info.source_color)
        };
        let request = zencodec::helpers::codec_spec(layout);
        let output = job
            .decoder(Cow::Borrowed(self.data), core::slice::from_ref(&request))?
            .decode()?;
        let stored = output.info().orientation;
        let mut pixels = output.into_buffer();
        // `Preserve` leaves the stored orientation for the caller; record it
        // so zenpixels-convert can bake it later. The other hints leave
        // nothing pending: the decoder applied what the caller asked for.
        if self.orientation == OrientationHint::Preserve {
            pixels.set_orientation(stored);
        }
        Ok(pixels)
    }
}

/// Encode pixels of any layout and colour space as a JPEG.
///
/// The colour space travels as an embedded ICC profile: the pixels' own
/// profile bytes, or one synthesised from their primaries.
/// [`with_color`](Self::with_color) converts to another colour space first.
/// HDR input (PQ, HLG) needs [`with_ultrahdr`](Self::with_ultrahdr).
#[derive(Clone, Debug)]
#[must_use]
pub struct Encode {
    config: JpegEncoderConfig,
    color: ColorTarget,
    metadata: Option<(Metadata, MetadataPolicy)>,
    #[cfg(feature = "ultrahdr")]
    ultrahdr: Option<crate::ultrahdr::GainMapConfig>,
    limits: ResourceLimits,
    pulse: Option<how_far::SharedPulse>,
}

impl Encode {
    /// Encode at `quality` (0-100) on zenjpeg's calibrated quality scale,
    /// with the default settings of [`JpegEncoderConfig`] (4:2:0, effort 1).
    pub fn new(quality: f32) -> Self {
        Self {
            config: JpegEncoderConfig::new().with_calibrated_quality(quality),
            color: ColorTarget::Keep,
            metadata: None,
            #[cfg(feature = "ultrahdr")]
            ultrahdr: None,
            limits: ResourceLimits::none(),
            pulse: None,
        }
    }

    /// Replace every encoder setting, quality included, with a native
    /// configuration: presets, trellis, quantization tables, scan scripts,
    /// XYB and the rest of [`EncoderConfig`]. Later `with_` calls on this
    /// builder adjust it.
    pub fn with_config(mut self, config: EncoderConfig) -> Self {
        let mut native = JpegEncoderConfig::new();
        *native.inner_mut() = config;
        self.config = native;
        self
    }

    /// Chroma subsampling (default 4:2:0).
    pub fn with_subsampling(mut self, subsampling: ChromaSubsampling) -> Self {
        self.config = self.config.with_subsampling(subsampling);
        self
    }

    /// Progressive (`true`) or baseline (`false`) scans.
    pub fn with_progressive(mut self, progressive: bool) -> Self {
        self.config = self.config.with_progressive(progressive);
        self
    }

    /// SharpYUV chroma downsampling, which keeps saturated edges sharper
    /// under 4:2:0.
    pub fn with_sharp_yuv(mut self, sharp_yuv: bool) -> Self {
        self.config = self.config.with_sharp_yuv(sharp_yuv);
        self
    }

    /// The colour space to write (default [`ColorTarget::Keep`]). Other
    /// targets convert the pixels first.
    pub fn with_color(mut self, color: ColorTarget) -> Self {
        self.color = color;
        self
    }

    /// EXIF, XMP and orientation to write, filtered by `policy`. The colour
    /// fields (ICC, CICP, HDR luminance) are ignored: the colour comes from
    /// the pixels and [`with_color`](Self::with_color). Ultra HDR files
    /// refuse XMP, which would collide with the gain map's own.
    pub fn with_metadata(mut self, metadata: Metadata, policy: MetadataPolicy) -> Self {
        self.metadata = Some((metadata, policy));
        self
    }

    /// Write HDR input as Ultra HDR: an SDR base plus a gain map that
    /// restores the HDR image on HDR displays.
    ///
    /// Applies to input with a PQ or HLG transfer, and to float input (linear
    /// light, 1.0 = SDR white, 203 cd/m²); other input is written as an
    /// ordinary JPEG. The base and the restored image share the primaries of
    /// [`with_color`](Self::with_color). The gain map is encoded at the same
    /// quality as the base, at the map's own resolution (a quarter by
    /// default), so a sharp edge between very different levels is restored
    /// softly.
    ///
    /// The default single-channel map tone-maps the base by luminance (ITU-R
    /// BT.2446 Method C) and restores luminance; a saturated highlight whose
    /// base clipped one channel returns at the right brightness but a paler
    /// hue. [`GainMapConfig::with_multi_channel`](crate::ultrahdr::GainMapConfig::with_multi_channel)
    /// tone-maps each channel (BT.2446 Method A) and restores the hue too,
    /// with three gain channels instead of one.
    #[cfg(feature = "ultrahdr")]
    pub fn with_ultrahdr(mut self, gain_map: crate::ultrahdr::GainMapConfig) -> Self {
        self.ultrahdr = Some(gain_map);
        self
    }

    /// Resource limits for the encode.
    pub fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Cooperative cancellation and progress for the encode.
    pub fn with_pulse(mut self, pulse: how_far::SharedPulse) -> Self {
        self.pulse = Some(pulse);
        self
    }

    /// Encode `pixels`, returning the JPEG file.
    ///
    /// The encoder holds float samples only as linear light and 8-bit
    /// samples only gamma-encoded: non-linear float input is converted to
    /// 16-bit and linear 8-bit input to float first, in the same colour
    /// space. Other layouts it lacks (BGR, gray with alpha, F16, 32-bit
    /// integers) become RGB or gray at the nearest precision.
    pub fn encode(&self, pixels: PixelView<'_>) -> Result<Vec<u8>, At<CodecError>> {
        let source = pixels.format();
        let hdr_transfer = matches!(source.transfer(), Some(Transfer::Pq | Transfer::Hlg(_)));
        #[cfg(feature = "ultrahdr")]
        if let Some(gain_map) = &self.ultrahdr
            && (hdr_transfer || is_float(source.layout().sample()))
        {
            return self.encode_ultrahdr(pixels, gain_map);
        }
        if hdr_transfer {
            return Err(Error::unsupported_feature(
                "PQ and HLG input needs Encode::with_ultrahdr (feature `ultrahdr`)",
            )
            .into());
        }
        let target = self.sdr_target(source)?;
        let converted;
        let pixels = match target {
            None => pixels,
            Some(target) => {
                converted = pixels
                    .convert_to(&target, &policy(false))
                    .map_err(conversion_error)?;
                converted.as_view()
            }
        };
        let mut job = self.config.clone().job().with_limits(self.limits);
        if let Some(pulse) = &self.pulse {
            job = job.with_pulse(pulse.clone());
        }
        if let Some((metadata, policy)) = &self.metadata {
            job = job
                .try_with_metadata_policy(colorless(metadata), *policy)
                .map_err(|error| match error.downcast::<At<CodecError>>() {
                    Ok(error) => *error,
                    Err(_) => Error::encode_policy_rejected("metadata policy refused").into(),
                })?;
        }
        let output = job.encoder()?.encode(pixels)?;
        Ok(output.into_vec())
    }

    /// The format to convert SDR `source` to before encoding, if any.
    fn sdr_target(&self, source: &PixelFormat) -> Result<Option<PixelFormat>, At<CodecError>> {
        let sample = source.layout().sample();
        let target = if self.color == ColorTarget::Keep {
            let linear = source.transfer() == Some(Transfer::Linear);
            let layout = encode_layout(source.layout(), encode_sample(sample, linear));
            if layout == source.layout() {
                return Ok(None);
            }
            source
                .with_layout_adapting_alpha(layout, AlphaMode::Opaque)
                .map_err(color_error)?
        } else {
            // Named spaces store floats linear; ICC profiles bring their own curve.
            let linear = is_float(sample) && !matches!(self.color, ColorTarget::Icc(_));
            let layout = encode_layout(source.layout(), encode_sample(sample, linear));
            target_format(layout, &self.color, source, false)?
        };
        Ok((&target != source).then_some(target))
    }

    #[cfg(feature = "ultrahdr")]
    fn encode_ultrahdr(
        &self,
        pixels: PixelView<'_>,
        gain_map: &crate::ultrahdr::GainMapConfig,
    ) -> Result<Vec<u8>, At<CodecError>> {
        let (width, height) = (pixels.width(), pixels.height());
        self.limits
            .check_dimensions(width, height)
            .map_err(|_| Error::invalid_dimensions(width, height, "exceeds the resource limits"))?;
        // HDR input, its SDR base and gain-map rows: about 40 bytes a pixel.
        let bytes = u64::from(width) * u64::from(height) * 40;
        self.limits.check_memory(bytes).map_err(|_| {
            Error::resource_limit_exceeded(
                zencodec::errors::LimitKind::Memory,
                bytes,
                self.limits.max_memory_bytes.unwrap_or(0),
            )
        })?;
        let target = target_format(SampleLayout::RGBAF32, &self.color, pixels.format(), true)?;
        let hdr = pixels
            .convert_to(&target, &policy(true))
            .map_err(conversion_error)?;
        let stop = self.pulse.clone();
        let stop: &dyn enough::Stop = match &stop {
            Some(pulse) => pulse,
            None => &enough::Unstoppable,
        };
        let (sdr, map, map_metadata) = crate::ultrahdr::split_hdr(&hdr, gain_map, &stop)?;
        drop(hdr);
        let native = self.config.native_config();
        let quality = native.get_quality().to_internal();
        let file = match &self.metadata {
            None => crate::ultrahdr::encode_with_gainmap(
                &sdr,
                &map,
                &map_metadata,
                &native,
                quality,
                stop,
            )?,
            Some((metadata, policy)) => crate::ultrahdr::encode_with_gainmap_metadata(
                &sdr,
                &map,
                &map_metadata,
                &native,
                quality,
                crate::ultrahdr::GainMapEncodingFormat::Both,
                &colorless(metadata),
                policy,
                stop,
            )?,
        };
        Ok(file)
    }
}

/// The policy for every `easy` conversion: the caller chose the target, so
/// rounding and range adaptation are allowed; colour goes through lcms.
/// HDR keeps linear values above SDR white, which gamut clipping would cut.
fn policy(hdr: bool) -> ConvertPolicy {
    let policy = ConvertPolicy::codec_fit().with_cms(Arc::new(Lcms));
    if hdr {
        policy.with_gamut(GamutPolicy::PreserveExtended)
    } else {
        policy
    }
}

fn conversion_error(error: At<zenpixels_convert::ConvertError>) -> At<CodecError> {
    Error::icc_error(alloc::format!("pixel conversion: {error}")).into()
}

fn color_error(error: At<zenpixels::ColorError>) -> At<CodecError> {
    Error::icc_error(alloc::format!("pixel format: {error}")).into()
}

/// JPEG pixels are opaque: say so when converting to a layout without
/// alpha, which zenpixels-convert otherwise refuses for straight alpha.
fn opaque_for(pixels: PixelBuf, target: SampleLayout) -> Result<PixelBuf, At<CodecError>> {
    if target.order().has_alpha_slot() || !pixels.format().layout().order().has_alpha_slot() {
        return Ok(pixels);
    }
    let color = pixels
        .format()
        .color()
        .clone()
        .with_alpha(AlphaMode::Opaque);
    pixels
        .relabel_color(color)
        .map_err(|error| Error::icc_error(alloc::format!("pixel format: {error}")).into())
}

fn is_float(sample: SampleType) -> bool {
    matches!(sample, SampleType::F16 | SampleType::F32 | SampleType::F64)
}

/// `metadata` without its colour fields, which the pixels supply.
fn colorless(metadata: &Metadata) -> Metadata {
    let mut metadata = metadata.clone();
    metadata.icc_profile = None;
    metadata.cicp = None;
    metadata.content_light_level = None;
    metadata.mastering_display = None;
    metadata.diffuse_white = None;
    metadata
}

/// `layout` in `color`. `source` supplies the colour for
/// [`ColorTarget::Keep`]; `hdr` selects PQ and extended linear light.
fn target_format(
    layout: SampleLayout,
    color: &ColorTarget,
    source: &PixelFormat,
    hdr: bool,
) -> Result<PixelFormat, At<CodecError>> {
    let sample = layout.sample();
    let gray = layout.order().is_gray_family();
    let transfer = if is_float(sample) {
        Transfer::Linear
    } else if !hdr {
        Transfer::Srgb
    } else if sample == SampleType::U8 {
        return Err(Error::unsupported_feature(
            "HDR output needs 16-bit or float samples; 8-bit PQ bands",
        )
        .into());
    } else {
        Transfer::Pq
    };
    let base = if gray {
        PixelFormat::GRAY8_SRGB
    } else {
        PixelFormat::RGB8_SRGB
    };
    let format = base
        .with_layout_adapting_alpha(layout, AlphaMode::Straight)
        .map_err(color_error)?;
    let profile = match color {
        ColorTarget::Icc(profile) => Some(profile.clone()),
        ColorTarget::Keep => match source.color() {
            ColorSpace::Icc { profile, .. } => Some(profile.clone()),
            _ => None,
        },
        _ => None,
    };
    if let Some(profile) = profile {
        if hdr || is_float(sample) {
            return Err(Error::unsupported_feature(
                "an ICC colour space needs 8- or 16-bit SDR samples; choose a named ColorTarget",
            )
            .into());
        }
        return format
            .with_icc(profile, RenderingIntent::RelativeColorimetric)
            .map_err(color_error);
    }
    let primaries = match color {
        ColorTarget::Srgb => Primaries::Bt709,
        ColorTarget::DisplayP3 => Primaries::DisplayP3,
        ColorTarget::Bt2020 => Primaries::Bt2020,
        _ => source.primaries().unwrap_or(Primaries::Bt709),
    };
    let mut format = format.with_transfer(transfer).map_err(color_error)?;
    if !gray {
        format = format.with_primaries(primaries).map_err(color_error)?;
    }
    if hdr {
        format = format.with_diffuse_white(DiffuseWhite::BT2408);
    }
    Ok(format)
}

/// The decoder layout to request for `target`.
///
/// The decoder labels its output with the file's colour, so any layout it
/// offers can be converted afterwards. It writes the target layout itself
/// when it can, which avoids the conversion when the colour already
/// matches. Otherwise it decodes RGB, or gray for a gray file, at the
/// target's precision (the decoder writes RGB for a colour file even when
/// asked for gray). Float output needs primaries the decoder can name, so a
/// file whose ICC profile zenpixels does not identify decodes to 16-bit
/// instead, and lcms reads the profile.
fn decode_layout(target: SampleLayout, source: &SourceColor) -> SampleLayout {
    let gray = source.channel_count == Some(1);
    let float_ok = source
        .icc_profile
        .as_deref()
        .is_none_or(|icc| zenpixels::icc::IccIdentification::from_icc(icc).is_some());
    let sample = match target.sample() {
        SampleType::U8 => SampleType::U8,
        SampleType::F16 | SampleType::F32 | SampleType::F64 if float_ok => SampleType::F32,
        _ => SampleType::U16,
    };
    if target.sample() == sample
        && target.order().is_gray_family() == gray
        && decoder_writes(target)
    {
        return target;
    }
    match (gray, sample) {
        (true, SampleType::U8) => SampleLayout::GRAY8,
        (true, SampleType::U16) => SampleLayout::GRAY16,
        (true, _) => SampleLayout::GRAYF32,
        (false, SampleType::U8) => SampleLayout::RGB8,
        (false, SampleType::U16) => SampleLayout::RGB16,
        (false, _) => SampleLayout::RGBF32,
    }
}

/// The sample type the encoder can hold `sample` in: float only as linear
/// light, 8-bit only gamma-encoded, everything else as 16-bit.
fn encode_sample(sample: SampleType, linear: bool) -> SampleType {
    match sample {
        SampleType::U8 if !linear => SampleType::U8,
        SampleType::U8 | SampleType::F16 | SampleType::F32 | SampleType::F64 if linear => {
            SampleType::F32
        }
        _ => SampleType::U16,
    }
}

/// `source`'s layout at `sample` when the encoder takes it, else RGB or gray
/// at `sample`, with alpha when the source has it.
fn encode_layout(source: SampleLayout, sample: SampleType) -> SampleLayout {
    if sample == source.sample() && encoder_takes(source) {
        return source;
    }
    let gray = source.order().is_gray_family();
    let alpha = source.order().has_alpha_slot();
    match (gray, alpha, sample) {
        (true, _, SampleType::U8) => SampleLayout::GRAY8,
        (true, _, SampleType::U16) => SampleLayout::GRAY16,
        (true, _, _) => SampleLayout::GRAYF32,
        (false, false, SampleType::U8) => SampleLayout::RGB8,
        (false, true, SampleType::U8) => SampleLayout::RGBA8,
        (false, false, SampleType::U16) => SampleLayout::RGB16,
        (false, true, SampleType::U16) => SampleLayout::RGBA16,
        (false, false, _) => SampleLayout::RGBF32,
        (false, true, _) => SampleLayout::RGBAF32,
    }
}

/// Whether the zencodec decoder writes `layout` directly.
fn decoder_writes(layout: SampleLayout) -> bool {
    JpegDecoderConfig::supported_pixel_formats()
        .iter()
        .any(|format| format.layout() == layout)
}

/// Whether the zencodec encoder takes `layout` directly.
fn encoder_takes(layout: SampleLayout) -> bool {
    JpegEncoderConfig::supported_pixel_formats()
        .iter()
        .any(|format| format.layout() == layout)
}
