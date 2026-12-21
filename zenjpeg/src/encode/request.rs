//! Intermediate request layer between config and encoder.
//!
//! [`EncodeRequest`] binds per-image metadata (ICC, EXIF, XMP) and controls
//! (stop token, limits) to a reusable [`EncoderConfig`] for a single encode
//! operation.
//!
//! # Usage
//!
//! ```rust,ignore
//! use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling, Exif, Orientation};
//!
//! let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter)
//!     .progressive(true);
//!
//! // One-shot with per-image metadata
//! let jpeg = config.request()
//!     .icc_profile(&srgb_icc)
//!     .exif(Exif::build().orientation(Orientation::Rotate90))
//!     .encode(&pixels, 1920, 1080)?;
//!
//! // Streaming with per-image metadata
//! let mut enc = config.request()
//!     .icc_profile(&srgb_icc)
//!     .encode_from_rgb::<rgb::RGB<u8>>(1920, 1080)?;
//! enc.push_packed(&pixels, Unstoppable)?;
//! let jpeg = enc.finish()?;
//! ```

extern crate alloc;
use alloc::borrow::Cow;

use super::byte_encoders::OutputPlan;
use super::byte_encoders::{BytesEncoder, Pixel, RgbEncoder, YCbCrPlanarEncoder};
use super::encoder_config::EncoderConfig;
use super::encoder_types::PixelLayout;
use super::exif::Exif;
use super::extras::EncoderSegments;
use crate::error::{Error, Result};
use crate::types::Limits;
use enough::Stop;

/// Per-image encode request: binds metadata and controls to a reusable config.
///
/// Created via [`EncoderConfig::request()`]. Metadata is consumed (cloned into
/// the encoder) at build time — no lifetime accumulation on streaming encoders.
///
/// # Examples
///
/// ```rust,ignore
/// use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling};
///
/// let config = EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter);
///
/// // Reuse config with different metadata per image
/// let jpeg1 = config.request()
///     .icc_profile(&srgb_bytes)
///     .encode(&pixels1, 1920, 1080)?;
///
/// let jpeg2 = config.request()
///     .icc_profile(&p3_bytes)
///     .encode(&pixels2, 3840, 2160)?;
/// ```
pub struct EncodeRequest<'a> {
    config: &'a EncoderConfig,
    icc_profile: Option<Cow<'a, [u8]>>,
    exif: Option<Exif>,
    xmp: Option<Cow<'a, [u8]>>,
    segments: Option<EncoderSegments>,
    stop: Option<&'a dyn Stop>,
    limits: Option<Limits>,
}

impl<'a> EncodeRequest<'a> {
    /// Create a new request from a config reference.
    pub(crate) fn new(config: &'a EncoderConfig) -> Self {
        Self {
            config,
            icc_profile: None,
            exif: None,
            xmp: None,
            segments: None,
            stop: None,
            limits: None,
        }
    }

    // === Metadata ===

    /// Attach an ICC color profile (borrowed).
    #[must_use]
    pub fn icc_profile(mut self, data: &'a [u8]) -> Self {
        self.icc_profile = Some(Cow::Borrowed(data));
        self
    }

    /// Attach an ICC color profile (owned).
    #[must_use]
    pub fn icc_profile_owned(mut self, data: alloc::vec::Vec<u8>) -> Self {
        self.icc_profile = Some(Cow::Owned(data));
        self
    }

    /// Attach EXIF metadata.
    ///
    /// Accepts [`Exif::raw()`][Exif::raw] for raw bytes or
    /// [`Exif::build()`][Exif::build] for field-based construction.
    #[must_use]
    pub fn exif(mut self, exif: impl Into<Exif>) -> Self {
        self.exif = Some(exif.into());
        self
    }

    /// Attach XMP metadata (borrowed).
    #[must_use]
    pub fn xmp(mut self, data: &'a [u8]) -> Self {
        self.xmp = Some(Cow::Borrowed(data));
        self
    }

    /// Attach XMP metadata (owned).
    #[must_use]
    pub fn xmp_owned(mut self, data: alloc::vec::Vec<u8>) -> Self {
        self.xmp = Some(Cow::Owned(data));
        self
    }

    /// Attach encoder segments (for metadata round-tripping from decoded images).
    #[must_use]
    pub fn segments(mut self, segments: EncoderSegments) -> Self {
        self.segments = Some(segments);
        self
    }

    // === Controls ===

    /// Set a cooperative cancellation token for one-shot encode methods.
    ///
    /// For streaming encoders, pass the stop token to each `push*()` call instead.
    #[must_use]
    pub fn stop(mut self, stop: &'a dyn Stop) -> Self {
        self.stop = Some(stop);
        self
    }

    /// Set resource limits for encoding.
    ///
    /// Pixel count and estimated peak workspace (including metadata and
    /// planar staging) are checked before building the encoder. The output
    /// limit covers the complete JPEG, including any secondary MPF images.
    /// An output limit stages the result before writing to a caller's buffer.
    #[must_use]
    pub fn limits(mut self, limits: Limits) -> Self {
        self.limits = Some(limits);
        self
    }

    // === Build Streaming Encoders ===

    #[cfg(feature = "zencodec")]
    pub(crate) fn planned_icc(&self) -> Option<&[u8]> {
        self.icc_profile.as_deref()
    }

    #[cfg(feature = "zencodec")]
    pub(crate) fn plan_byte_output(
        self,
        width: u32,
        height: u32,
        layout: PixelLayout,
    ) -> Result<Option<u32>> {
        let (config, output) = self.prepare(width, height, false)?;
        let lag = BytesEncoder::plan_output(&config, width, height, layout, None)?;
        Ok(lag.filter(|_| output.max_output.is_none()))
    }

    /// Create a streaming encoder from raw byte input with explicit pixel layout.
    ///
    /// Metadata from the request is passed to the encoder.
    pub fn encode_from_bytes(
        self,
        width: u32,
        height: u32,
        layout: PixelLayout,
    ) -> Result<BytesEncoder> {
        let (config, output) = self.prepare(width, height, false)?;
        BytesEncoder::new(config, width, height, layout, output)
    }

    /// Create a streaming encoder from `rgb` crate pixel types.
    ///
    /// Metadata from the request is passed to the encoder.
    pub fn encode_from_rgb<P: Pixel>(self, width: u32, height: u32) -> Result<RgbEncoder<P>> {
        let (config, output) = self.prepare(width, height, false)?;
        RgbEncoder::new(config, width, height, output)
    }

    /// Create a streaming encoder from planar YCbCr data.
    ///
    /// Metadata from the request is passed to the encoder.
    pub fn encode_from_ycbcr_planar(self, width: u32, height: u32) -> Result<YCbCrPlanarEncoder> {
        let (config, output) = self.prepare(width, height, true)?;
        YCbCrPlanarEncoder::new(config, width, height, output)
    }

    // === One-Shot Convenience ===

    /// Encode a complete image from `rgb` crate pixel types in one call.
    ///
    /// Uses the request's stop token (if set) for cooperative cancellation.
    /// Metadata (EXIF, ICC, XMP) from the request is included in the output.
    pub fn encode<P: Pixel>(
        self,
        pixels: &[P],
        width: u32,
        height: u32,
    ) -> Result<alloc::vec::Vec<u8>> {
        let stop = self.stop.unwrap_or(&enough::Unstoppable);
        let mut enc = self.encode_from_rgb::<P>(width, height)?;
        enc.push_packed(pixels, stop)?;
        enc.finish()
    }

    /// Encode a complete image into a caller-provided buffer.
    ///
    /// Uses the request's stop token (if set) for cooperative cancellation.
    /// Metadata (EXIF, ICC, XMP) from the request is included in the output.
    pub fn encode_into<P: Pixel>(
        self,
        pixels: &[P],
        width: u32,
        height: u32,
        output: &mut alloc::vec::Vec<u8>,
    ) -> Result<()> {
        let stop = self.stop.unwrap_or(&enough::Unstoppable);
        let mut enc = self.encode_from_rgb::<P>(width, height)?;
        enc.push_packed(pixels, stop)?;
        enc.finish_into(output)
    }

    /// Encode a complete image from raw byte data in one call.
    ///
    /// Uses the request's stop token (if set) for cooperative cancellation.
    /// Metadata (EXIF, ICC, XMP) from the request is included in the output.
    pub fn encode_bytes(
        self,
        data: &[u8],
        width: u32,
        height: u32,
        layout: PixelLayout,
    ) -> Result<alloc::vec::Vec<u8>> {
        let stop = self.stop.unwrap_or(&enough::Unstoppable);
        let mut enc = self.encode_from_bytes(width, height, layout)?;
        enc.push_packed(data, stop)?;
        enc.finish()
    }

    /// Encode a complete image from raw byte data into a caller-provided buffer.
    ///
    /// Uses the request's stop token (if set) for cooperative cancellation.
    /// Metadata (EXIF, ICC, XMP) from the request is included in the output.
    pub fn encode_bytes_into(
        self,
        data: &[u8],
        width: u32,
        height: u32,
        layout: PixelLayout,
        output: &mut alloc::vec::Vec<u8>,
    ) -> Result<()> {
        let stop = self.stop.unwrap_or(&enough::Unstoppable);
        let mut enc = self.encode_from_bytes(width, height, layout)?;
        enc.push_packed(data, stop)?;
        enc.finish_into(output)
    }

    // === Internal ===

    fn prepare(self, width: u32, height: u32, planar: bool) -> Result<(EncoderConfig, OutputPlan)> {
        use zencodec::errors::LimitKind;
        if width == 0 || height == 0 {
            return Err(Error::invalid_dimensions(
                width,
                height,
                "dimensions cannot be zero",
            ));
        }
        let limits = self.limits.unwrap_or_default();
        let pixels = u64::from(width) * u64::from(height);
        if let Some(max) = limits.max_pixels
            && pixels > max
        {
            return Err(Error::image_too_large(pixels, max));
        }
        if let Some(max) = limits.max_memory {
            // Keep the usize-based workspace estimate representable, even
            // on 32-bit targets, before evaluating any padded block sizes.
            if (u64::from(width) + 16).saturating_mul(u64::from(height) + 16)
                > usize::MAX as u64 / 64
            {
                return Err(Error::invalid_dimensions(
                    width,
                    height,
                    "workspace too large",
                ));
            }
            let mut bytes = self.config.estimate_memory_ceiling(width, height) as u64;
            if planar {
                // Three f32 strips, up to 16 rows per MCU.
                bytes += u64::from(width) * 16 * 12;
            }
            let mut metadata = self.icc_profile.as_deref().map_or(0, <[u8]>::len)
                + self.xmp.as_deref().map_or(0, <[u8]>::len)
                + match &self.exif {
                    Some(Exif::Raw(raw)) => raw.len(),
                    Some(fields) => fields.to_bytes().map_or(0, |data| data.len()),
                    None => 0,
                };
            if let Some(set) = self.segments.as_ref().or(self.config.get_segments()) {
                metadata += set
                    .segments()
                    .iter()
                    .map(|s| s.data.len() + 4)
                    .sum::<usize>();
                metadata += set
                    .mpf_images()
                    .iter()
                    .map(|image| image.data.len() + 16)
                    .sum::<usize>();
            }
            // Owned payloads, framed markers and their final copy.
            bytes = bytes.saturating_add((metadata as u64).saturating_mul(3));
            if bytes > max {
                return Err(Error::resource_limit_exceeded(
                    LimitKind::Memory,
                    bytes,
                    max,
                ));
            }
        }
        let mut config = self.config.clone();
        if let Some(segments) = self.segments {
            config = config.with_segments(segments);
        }
        let output = OutputPlan::new(
            &mut config,
            self.exif,
            self.xmp.as_deref(),
            self.icc_profile.map(Cow::into_owned),
            limits.max_output,
        )?;
        Ok((config, output))
    }
}

#[cfg(all(test, feature = "zencodec"))]
#[test]
fn planning_respects_output_staging() {
    let cfg = EncoderConfig::ycbcr(90, crate::encoder::ChromaSubsampling::Quarter)
        .progressive(false)
        .huffman(false);
    let layout = PixelLayout::Rgb8Srgb;
    assert!(
        cfg.request()
            .plan_byte_output(16, 16, layout)
            .unwrap()
            .is_some()
    );
    let limited = || cfg.request().limits(Limits::default().max_output(8192));
    assert_eq!(limited().plan_byte_output(16, 16, layout).unwrap(), None);
    assert!(
        !limited()
            .encode_from_bytes(16, 16, layout)
            .unwrap()
            .can_stream_output()
    );
}
