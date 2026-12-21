//! Output requests for packed pixels and source samples.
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
    /// Preserve integer IDCT overshoot in source planes until row conversion.
    /// Available for source rows only.
    Unclamped(IdctMethod),
    /// Floating-point IDCT, clamped only at delivery.
    Float(Dequantization),
    /// Retain the source precision in a U16 word.
    Native,
}

/// Typed row destinations without a color-space assertion. Use these to
/// preserve source values on tagged input, for native planes, or to request
/// integer reconstruction followed by conversion. RGB floats are linear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Rows {
    /// Use `read_rows_rgb8`.
    Rgb8,
    /// Use `read_rows_bgr8`.
    Bgr8,
    /// Use `read_rows_rgbx8`.
    Rgbx8,
    /// Use `read_rows_rgba8`.
    Rgba8,
    /// Use `read_rows_bgra8`.
    Bgra8,
    /// Use `read_rows_bgrx8`.
    Bgrx8,
    /// Use `read_rows_gray8`.
    Gray8,
    /// Use `read_rows_rgb16`.
    Rgb16,
    /// Use `read_rows_gray16`.
    Gray16,
    /// Use `read_rows_rgb_f32`.
    RgbF32,
    /// Use `read_rows_rgba_f32`.
    RgbaF32,
    /// Use `read_rows_gray_f32`.
    GrayF32,
    /// Use `read_rows_gray_linear_f32`.
    GrayLinearF32,
    /// Use `read_rows_ycbcr_f32`.
    YcbcrF32,
    /// Use `read_rows_ycbcr_native_i16`.
    NativeI16,
    /// Lend sequential MCU strips with `next_native_strip`.
    NativeStrip,
    /// Use `read_rows_components16`.
    Components16,
    /// Use `read_rows_cmyk16`.
    Cmyk16,
}

impl Rows {
    pub(super) fn layout(self) -> Option<SampleLayout> {
        match self {
            Self::Rgb8 => Some(SampleLayout::RGB8),
            Self::Bgr8 => Some(SampleLayout::BGR8),
            Self::Rgbx8 => Some(SampleLayout::RGBX8),
            Self::Rgba8 => Some(SampleLayout::RGBA8),
            Self::Bgra8 => Some(SampleLayout::BGRA8),
            Self::Bgrx8 => Some(SampleLayout::BGRX8),
            Self::Gray8 => Some(SampleLayout::GRAY8),
            Self::Rgb16 => Some(SampleLayout::RGB16),
            Self::Gray16 => Some(SampleLayout::GRAY16),
            Self::RgbF32 => Some(SampleLayout::RGBF32),
            Self::RgbaF32 => Some(SampleLayout::RGBAF32),
            Self::GrayF32 => Some(SampleLayout::GRAYF32),
            Self::GrayLinearF32 => Some(SampleLayout::GRAYF32),
            _ => None,
        }
    }

    pub(crate) fn packed(layout: SampleLayout) -> Self {
        match (layout.order(), layout.sample()) {
            (ChannelOrder::Rgb, SampleType::U8) => Self::Rgb8,
            (ChannelOrder::Bgr, SampleType::U8) => Self::Bgr8,
            (ChannelOrder::Rgbx, SampleType::U8) => Self::Rgbx8,
            (ChannelOrder::Rgba, SampleType::U8) => Self::Rgba8,
            (ChannelOrder::Bgra, SampleType::U8) => Self::Bgra8,
            (ChannelOrder::Bgrx, SampleType::U8) => Self::Bgrx8,
            (ChannelOrder::Gray, SampleType::U8) => Self::Gray8,
            (ChannelOrder::Rgb, SampleType::U16) => Self::Rgb16,
            (ChannelOrder::Gray, SampleType::U16) => Self::Gray16,
            (ChannelOrder::Rgb, SampleType::F32) => Self::RgbF32,
            (ChannelOrder::Rgba, SampleType::F32) => Self::RgbaF32,
            (ChannelOrder::Gray, SampleType::F32) => Self::GrayF32,
            _ => Self::Components16,
        }
    }

    pub(super) fn pixel(self) -> PixelFormat {
        match self {
            Self::Bgr8 => PixelFormat::Bgr,
            Self::Bgra8 => PixelFormat::Bgra,
            Self::Bgrx8 => PixelFormat::Bgrx,
            Self::Cmyk16 => PixelFormat::Cmyk,
            Self::Gray8 | Self::Gray16 | Self::GrayF32 | Self::GrayLinearF32 => PixelFormat::Gray,
            Self::Rgb8
            | Self::Rgb16
            | Self::RgbF32
            | Self::YcbcrF32
            | Self::NativeI16
            | Self::NativeStrip
            | Self::Components16 => PixelFormat::Rgb,
            Self::Rgbx8 | Self::Rgba8 | Self::RgbaF32 => PixelFormat::Rgba,
        }
    }
}

impl From<Rows> for Output {
    fn from(format: Rows) -> Self {
        Self::Source {
            format,
            via: Reconstruction::Integer(IdctMethod::Libjpeg),
        }
    }
}

/// Source samples or exact packed output, including transfer, packing and nominal range.
/// Unsupported combinations fail during preparation. No color management
/// or implicit precision conversion is performed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Output {
    /// Decode in the source color space, preserving embedded profiles.
    /// A missing layout uses the frame default for whole-image decode.
    /// Readers use RGB when no layout is specified.
    Pixels {
        /// Packed channel layout, including CMYK for unmanaged passthrough.
        format: Option<PixelFormat>,
        /// Sample precision, transfer and dequantization.
        target: OutputTarget,
    },
    /// Select one typed reader method, without asserting an untagged source.
    Source {
        /// Sample layout or native delivery method.
        format: Rows,
        /// Reconstruction to perform before delivery.
        via: Reconstruction,
    },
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

impl From<PixelFormat> for Output {
    fn from(format: PixelFormat) -> Self {
        Self::Pixels {
            format: Some(format),
            target: OutputTarget::Srgb8,
        }
    }
}

impl Output {
    /// The exact format supplied by the caller.
    pub fn format(&self) -> Option<&Format> {
        self.exact().map(|(format, _)| format)
    }

    fn exact(&self) -> Option<(&Format, Reconstruction)> {
        match self {
            Self::Bounded { format, via } => Some((format, *via)),
            Self::Extended { format, dequant } => Some((format, Reconstruction::Float(*dequant))),
            Self::Source { .. } | Self::Pixels { .. } => None,
        }
    }

    pub(super) fn bounded(&self) -> bool {
        matches!(self, Self::Bounded { .. })
    }
}

impl DecodeConfig {
    /// Fix the packed pixel format and reconstruction before decoding.
    ///
    /// Replaces any earlier request. Pass a [`Rows`] value directly for
    /// source samples using integer reconstruction. Exact packed output
    /// accepts untagged gray, YCbCr and RGB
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
    pub fn with_output(mut self, output: impl Into<Output>) -> Self {
        let output = output.into();
        self.row_layout = None;
        if let Output::Pixels { format, target } = output {
            self.output = None;
            self.output_target = target;
            self.idct_method = None;
            self.output_format = format;
            self.rows = match (format.unwrap_or(PixelFormat::Rgb), target) {
                (PixelFormat::Cmyk, _) => Rows::Cmyk16,
                (PixelFormat::Gray | PixelFormat::GrayF32, t) if t.is_f32() => {
                    if t.is_linear() {
                        Rows::GrayLinearF32
                    } else {
                        Rows::GrayF32
                    }
                }
                (PixelFormat::Rgba | PixelFormat::RgbaF32, t) if t.is_f32() => Rows::RgbaF32,
                (_, t) if t.is_f32() => Rows::RgbF32,
                (PixelFormat::Gray, OutputTarget::Native16) => Rows::Gray16,
                (_, OutputTarget::Native16) => Rows::Rgb16,
                (PixelFormat::Gray, _) => Rows::Gray8,
                (PixelFormat::Bgr, _) => Rows::Bgr8,
                (PixelFormat::Rgba, _) => Rows::Rgba8,
                (PixelFormat::Bgra, _) => Rows::Bgra8,
                (PixelFormat::Bgrx, _) => Rows::Bgrx8,
                _ => Rows::Rgb8,
            };
            return self;
        }

        self.idct_method = None;
        let (rows, via, linear) = if let Output::Source { format, via } = output {
            // Keep row-only and incompatible declarations for preparation.
            self.output = match (format, via) {
                (_, Reconstruction::Integer(_))
                | (
                    Rows::RgbF32 | Rows::RgbaF32 | Rows::GrayF32 | Rows::GrayLinearF32,
                    Reconstruction::Float(_),
                )
                | (
                    Rows::Rgb16
                    | Rows::Gray16
                    | Rows::Cmyk16
                    | Rows::Components16
                    | Rows::NativeI16,
                    Reconstruction::Native,
                ) => None,
                _ => Some(output),
            };
            (
                format,
                via,
                matches!(format, Rows::GrayLinearF32 | Rows::RgbF32 | Rows::RgbaF32),
            )
        } else {
            let (format, via) = output.exact().unwrap();
            let rows = Rows::packed(format.layout());
            let linear = [
                Space::GRAY_LINEAR,
                Space::LINEAR_SRGB,
                Space::LINEAR_SRGB_ALPHA,
            ]
            .contains(format.color());
            self.output = Some(output);
            (rows, via, linear)
        };
        self.rows = rows;
        self.output_format = Some(rows.pixel());
        self.output_target = match via {
            Reconstruction::Integer(method) | Reconstruction::Unclamped(method) => {
                self.idct_method = Some(method);
                OutputTarget::Srgb8
            }
            Reconstruction::Native => OutputTarget::Native16,
            Reconstruction::Float(dequant) => target(linear, dequant),
        };
        self
    }

    // Storage width is independent of native reconstruction. An RGB16 or
    // gray16 row may widen an ordinary filtered eight-bit image.
    pub(super) fn word_output(&self) -> bool {
        matches!(
            (self.output_target, self.rows),
            (OutputTarget::Native16, _) | (OutputTarget::Srgb8, Rows::Rgb16 | Rows::Gray16)
        )
    }

    #[cfg(any(feature = "ultrahdr", feature = "zencodec"))]
    pub(crate) fn for_rgb8(&self) -> Self {
        self.clone().with_output(Output::Source {
            format: Rows::Rgb8,
            via: Reconstruction::Integer(self.effective_idct_method()),
        })
    }

    #[cfg(feature = "zencodec")]
    pub(crate) fn for_adapter(&self, layout: SampleLayout, precision: u8) -> Self {
        let mut cfg = self.for_rows(layout);
        // Widening and opaque alpha are applied after the native row read.
        cfg.rows = match (layout.sample(), layout.order(), precision) {
            (SampleType::F32, ChannelOrder::Gray, _) => Rows::GrayLinearF32,
            (SampleType::U16, ChannelOrder::Gray, 8) => Rows::Gray8,
            (SampleType::U16, ChannelOrder::Rgb, 8) => Rows::Rgb8,
            (SampleType::U16, _, 8) => Rows::Rgba8,
            (SampleType::U16, ChannelOrder::Gray, _) => Rows::Gray16,
            (SampleType::U16, _, _) => Rows::Rgb16,
            _ => cfg.rows,
        };
        cfg
    }

    /// Keep negotiated layouts (including adapter-specific conversions)
    /// separate from the exact reconstruction guarantees of a public request.
    pub(crate) fn for_rows(&self, layout: SampleLayout) -> Self {
        let mut cfg = self.clone();
        cfg.row_layout = Some(layout);
        cfg.rows = Rows::packed(layout);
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
        let (format, via) = output.exact().ok_or_else(|| {
            Error::unsupported_feature("incompatible reconstruction or row-only output")
        })?;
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
        let layout = format.layout();
        let mut cfg = self.for_rows(layout);
        cfg.output = None;
        let dct8 = info.precision == 8 && info.mode != JpegMode::Lossless;
        let unsupported =
            || Error::unsupported_feature("unsupported JPEG reconstruction and destination format");
        let supported = match via {
            Reconstruction::Unclamped(_) => false,
            Reconstruction::Integer(_) => {
                dct8 && [
                    Format::RGB8_SRGB,
                    Format::BGR8_SRGB,
                    Format::RGBA8_SRGB,
                    Format::BGRA8_SRGB,
                    Format::BGRX8_SRGB,
                    Format::GRAY8_SRGB,
                ]
                .contains(format)
            }
            Reconstruction::Float(_) => {
                let colors = match layout {
                    SampleLayout::RGBF32 => [Space::SRGB, Space::LINEAR_SRGB],
                    SampleLayout::RGBAF32 => [Space::SRGB_ALPHA, Space::LINEAR_SRGB_ALPHA],
                    SampleLayout::GRAYF32 => [Space::GRAY_SRGB, Space::GRAY_LINEAR],
                    _ => return Err(unsupported()),
                };
                dct8 && self.deblock_mode == DeblockMode::Off && colors.contains(format.color())
            }
            Reconstruction::Native => {
                let packing = if info.precision == 16 {
                    BitPacking::Full
                } else {
                    BitPacking::lsb(info.precision).ok_or_else(unsupported)?
                };
                !dct8
                    && layout.sample() == SampleType::U16
                    && layout.packing() == packing
                    && match layout.order() {
                        ChannelOrder::Gray => format.color() == &Space::GRAY_SRGB,
                        ChannelOrder::Rgb => format.color() == &Space::SRGB,
                        _ => false,
                    }
            }
        };
        if !supported {
            return Err(unsupported());
        }
        Ok(cfg)
    }
}

fn target(linear: bool, dequant: Dequantization) -> OutputTarget {
    match (linear, dequant) {
        (false, Dequantization::Midpoint) => OutputTarget::SrgbF32,
        (false, Dequantization::Laplacian) => OutputTarget::SrgbF32Precise,
        (true, Dequantization::Midpoint) => OutputTarget::LinearF32,
        (true, Dequantization::Laplacian) => OutputTarget::LinearF32Precise,
    }
}
