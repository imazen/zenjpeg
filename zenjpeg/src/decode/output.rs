//! Exact packed output requests. The legacy API leaves row selection open.
use super::{
    ColorSpace, DeblockMode, DecodeConfig, Error, IdctMethod, JpegMode, OutputTarget, PixelFormat,
    Result, Stop,
};
use zenpixels::{
    BitPacking, ChannelOrder, ColorSpace as Space, PixelFormat as Format, SampleLayout, SampleType,
};

/// Coefficient reconstruction for a floating-point IDCT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Dequantization {
    /// Use the center of each quantization interval.
    Midpoint,
    /// Estimate a bias from previously decoded coefficients.
    Laplacian,
}

/// How the decoder reconstructs bounded samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Reconstruction {
    /// Integer IDCT for eight-bit output.
    Integer(IdctMethod),
    /// Floating-point IDCT, clamped only at delivery.
    Float(Dequantization),
    /// Retain the source precision in a U16 word.
    Native,
}

/// Exact packed output, including transfer, packing and nominal range.
/// Unsupported combinations fail during preparation. No color management
/// or implicit precision conversion is performed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Output {
    /// Keep finite undershoot and overshoot on a floating-point route.
    Extended {
        /// Destination layout and color space.
        format: Format,
        /// Coefficient estimator.
        dequant: Dequantization,
    },
    /// Deliver nominal values, including the closed unit interval for floats.
    Bounded {
        /// Destination layout and color space.
        format: Format,
        /// Required reconstruction method.
        via: Reconstruction,
    },
}

impl Output {
    /// The exact format supplied by the caller.
    pub fn format(&self) -> &Format {
        match self {
            Self::Bounded { format, .. } | Self::Extended { format, .. } => format,
        }
    }

    fn reconstruction(&self) -> Reconstruction {
        match *self {
            Self::Bounded { via, .. } => via,
            Self::Extended { dequant, .. } => Reconstruction::Float(dequant),
        }
    }

    pub(super) fn bounded(&self) -> bool {
        matches!(self, Self::Bounded { .. })
    }
}

impl DecodeConfig {
    /// Fix the packed pixel format and reconstruction before decoding.
    ///
    /// Replaces any earlier request. Takes precedence over the legacy
    /// format, target, bias and IDCT setters regardless of setter order.
    /// The initial implementation accepts untagged gray, YCbCr and RGB
    /// frames. Gray uses JPEG Y, or BT.601 luma for RGB frames.
    ///
    /// Integer output supports sRGB RGB, BGR, RGBA, BGRA, BGRX and gray.
    /// Floating reconstruction supports sRGB or linear RGB, RGBA and gray with
    /// deblocking off. Native output accepts RGB or gray in U16, with
    /// right-aligned source codes for precisions below 16 bits.
    ///
    /// Use the matching read method on the prepared reader.
    /// ```
    /// use zenjpeg::decoder::{DecodeConfig, IdctMethod, Output, Reconstruction};
    /// let config = DecodeConfig::new().with_output(Output::Bounded {
    ///     format: zenpixels::PixelFormat::RGB8_SRGB,
    ///     via: Reconstruction::Integer(IdctMethod::Libjpeg),
    /// });
    /// ```
    pub fn with_output(mut self, output: Output) -> Self {
        self.output = Some(output);
        self
    }

    /// Keep negotiated layouts (including adapter-specific conversions)
    /// separate from the exact reconstruction guarantees of a public request.
    pub(crate) fn for_rows(&self, layout: SampleLayout) -> Self {
        let mut cfg = self.clone();
        cfg.row_layout = Some(layout);
        cfg
    }

    /// Resolve a complete request before any pixel allocation. Internal
    /// fallback decodes use the resolved fields without reapplying the request.
    pub(super) fn prepare_output(
        &self,
        output: &Output,
        data: &[u8],
        stop: &dyn Stop,
    ) -> Result<Self> {
        stop.check()?;
        let preserve = super::PreserveConfig::none().icc(super::IccPreserve::All);
        let mut parser = super::JpegParser::with_strictness(
            data,
            self.max_pixels,
            self.max_memory,
            Some(&preserve),
            self.strictness,
            self.alloc_pref,
        )?;
        parser.read_header_with_stop(stop)?;
        let info = parser.info();
        if info.has_icc_profile
            || !matches!(
                info.color_space,
                ColorSpace::Grayscale | ColorSpace::YCbCr | ColorSpace::Rgb
            )
        {
            return Err(Error::unsupported_feature(
                "exact output requires an untagged RGB, YCbCr or gray source",
            ));
        }
        let format = output.format();
        let layout = format.layout();
        let mut cfg = self.for_rows(layout);
        cfg.output = None;
        let dct8 = info.precision == 8 && info.mode != JpegMode::Lossless;
        let unsupported =
            || Error::unsupported_feature("unsupported JPEG reconstruction and destination format");
        let (target, pixel) = match output.reconstruction() {
            Reconstruction::Integer(idct) => {
                if !dct8 {
                    return Err(unsupported());
                }
                cfg.idct_method = Some(idct);
                let pixel = [
                    (Format::RGB8_SRGB, PixelFormat::Rgb),
                    (Format::BGR8_SRGB, PixelFormat::Bgr),
                    (Format::RGBA8_SRGB, PixelFormat::Rgba),
                    (Format::BGRA8_SRGB, PixelFormat::Bgra),
                    (Format::BGRX8_SRGB, PixelFormat::Bgrx),
                    (Format::GRAY8_SRGB, PixelFormat::Gray),
                ]
                .into_iter()
                .find(|(f, _)| f == format)
                .ok_or_else(unsupported)?
                .1;
                (OutputTarget::Srgb8, pixel)
            }
            Reconstruction::Float(dequant) => {
                if !dct8 || self.deblock_mode != DeblockMode::Off {
                    return Err(unsupported());
                }
                let (pixel, encoded, linear) = match layout {
                    SampleLayout::RGBF32 => (PixelFormat::Rgb, Space::SRGB, Space::LINEAR_SRGB),
                    SampleLayout::RGBAF32 => (
                        PixelFormat::Rgba,
                        Space::SRGB_ALPHA,
                        Space::LINEAR_SRGB_ALPHA,
                    ),
                    SampleLayout::GRAYF32 => {
                        (PixelFormat::Gray, Space::GRAY_SRGB, Space::GRAY_LINEAR)
                    }
                    _ => return Err(unsupported()),
                };
                if format.color() != &encoded && format.color() != &linear {
                    return Err(unsupported());
                }
                let target = match (format.color() == &linear, dequant) {
                    (false, Dequantization::Midpoint) => OutputTarget::SrgbF32,
                    (false, Dequantization::Laplacian) => OutputTarget::SrgbF32Precise,
                    (true, Dequantization::Midpoint) => OutputTarget::LinearF32,
                    (true, Dequantization::Laplacian) => OutputTarget::LinearF32Precise,
                };
                (target, pixel)
            }
            Reconstruction::Native => {
                let packing = if info.precision == 16 {
                    BitPacking::Full
                } else {
                    BitPacking::lsb(info.precision).ok_or_else(unsupported)?
                };
                if dct8 || layout.sample() != SampleType::U16 || layout.packing() != packing {
                    return Err(unsupported());
                }
                let pixel = match layout.order() {
                    ChannelOrder::Gray if format.color() == &Space::GRAY_SRGB => PixelFormat::Gray,
                    ChannelOrder::Rgb if format.color() == &Space::SRGB => PixelFormat::Rgb,
                    _ => return Err(unsupported()),
                };
                (OutputTarget::Native16, pixel)
            }
        };
        cfg.output_target = target;
        cfg.output_format = Some(pixel);
        Ok(cfg)
    }
}
