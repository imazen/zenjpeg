//! UltraHDR (ISO 21496-1 / HDR gain map) support for zenjpeg.
//!
//! UltraHDR images pair an SDR base JPEG with a secondary gain map JPEG and
//! XMP / ISO 21496-1 metadata so HDR displays can reconstruct full HDR light
//! while standard JPEG decoders display the SDR base image unchanged.
//!
//! # Overview
//!
//! - **Encoding**: Tonemap HDR → compute gain map → encode base+gainmap → assemble
//! - **Decoding**: Decode base → extract gain map → apply boost → reconstruct HDR
//!
//! # Example: Encode UltraHDR from HDR source
//!
//! ```rust,ignore
//! use zenjpeg::ultrahdr::{
//!     encode_ultrahdr, GainMapConfig, UhdrRawImage, Unstoppable,
//! };
//! use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling};
//!
//! let jpeg = encode_ultrahdr(
//!     &hdr,
//!     &GainMapConfig::default(),
//!     &EncoderConfig::ycbcr(85.0, ChromaSubsampling::Quarter),
//!     75.0, // gain map quality
//!     Unstoppable,
//! )?;
//! ```
//!
//! # Example: Decode and reconstruct HDR (streaming)
//!
//! ```rust,ignore
//! use zenjpeg::ultrahdr::{create_hdr_reconstructor, UltraHdrExtras};
//!
//! let mut reconstructor = create_hdr_reconstructor(
//!     width, height, extras, 4.0,
//! )?;
//!
//! // Process rows (input: linear f32 RGB, output: linear f32 RGBA)
//! let hdr_batch = reconstructor.process_rows(&sdr_linear_f32, batch_height)?;
//! ```

mod decode;
pub(crate) use decode::decode_gainmap_jpeg;
#[cfg(feature = "zencodec")]
pub(crate) use decode::{
    apply_gain_map_to_buf, base_color, decode_gainmap_with_xmp_stop, full_reconstruction_boost,
    metadata_with_xmp, prepare_base_pixels_with_stop,
};

#[cfg(feature = "inventory")]
pub(crate) use decode::{primary_xmp_gain_map, xmp_segment_range};
mod encode;
#[cfg(feature = "easy")]
pub(crate) use encode::split_hdr;

use crate::error::{Error, Result};
use zenpixels::{
    AlphaMode, ColorSpace, PixelBuf, PixelFormat, Primaries, SampleLayout, SignalRange, Transfer,
};

/// Decoded or freshly-computed 8-bit gain map image (1-channel grayscale or
/// 3-channel RGB).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GainMap {
    /// Width of the gain map in pixels.
    pub width: u32,
    /// Height of the gain map in pixels.
    pub height: u32,
    /// Number of channels (`1` for luma-only, `3` for per-channel RGB).
    pub channels: u8,
    /// Tightly packed 8-bit sample bytes (`width * height * channels`).
    pub data: Vec<u8>,
}

impl GainMap {
    /// Allocate a zero-initialized single-channel gain map of `width × height`.
    pub fn new(width: u32, height: u32) -> Result<Self> {
        let len = (width as usize).saturating_mul(height as usize);
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| Error::allocation_failed(len, "gain map buffer"))?;
        data.resize(len, 0);
        Ok(Self {
            width,
            height,
            channels: 1,
            data,
        })
    }
}

/// Gain-map metadata wire format carried in Ultra HDR JPEGs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GainMapEncodingFormat {
    /// Ultra HDR `hdrgm` XMP only (primary GContainer directory + secondary parameters).
    Xmp,
    /// ISO 21496-1 APP2 binary records only (no XMP).
    Iso21496,
    /// Both XMP and ISO 21496-1 records (recommended by Ultra HDR v1.1).
    #[default]
    Both,
}

/// Target pixel layout for HDR reconstruction via [`decode_ultrahdr_hdr`] or [`apply_gainmap`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HdrOutputFormat {
    /// Linear-light `f32` RGBA (`1.0` = SDR diffuse white).
    #[default]
    LinearFloat,
    /// Linear-light IEEE 754 `f16` RGBA (`1.0` = SDR diffuse white).
    LinearF16,
    /// Clipped 8-bit sRGB RGBA for SDR fallback rendering.
    Srgb8,
}

/// Configuration for gain-map computation and quantization.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct GainMapConfig {
    scale_factor: u8,
    multi_channel: bool,
    min_boost: f32,
    max_boost: f32,
    gamma: f32,
    base_offset: f32,
    alternate_offset: f32,
    base_hdr_headroom: f32,
    alternate_hdr_headroom: f32,
}

impl Default for GainMapConfig {
    fn default() -> Self {
        Self {
            scale_factor: 4,
            multi_channel: false,
            // Luma curves render midtones brighter in SDR than in HDR
            // (BT.2446 Method C down to 0.6x), so the map must darken too.
            min_boost: 0.5,
            max_boost: 6.0,
            gamma: 1.0,
            base_offset: 1.0 / 64.0,
            alternate_offset: 1.0 / 64.0,
            base_hdr_headroom: 1.0,
            alternate_hdr_headroom: 6.0,
        }
    }
}

impl GainMapConfig {
    /// Create a default Ultra HDR gain-map configuration (¼-res, 1-channel, `1×..=6×` linear boost).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Gain-map downsampling factor (`>= 1`; `4` = ¼-res Ultra HDR default).
    #[must_use]
    pub const fn scale_factor(&self) -> u8 {
        self.scale_factor
    }

    /// Whether to compute a 3-channel RGB gain map (`false` = 1-channel luma).
    #[must_use]
    pub const fn multi_channel(&self) -> bool {
        self.multi_channel
    }

    /// Minimum linear boost ratio represented by code `0`.
    #[must_use]
    pub const fn min_boost(&self) -> f32 {
        self.min_boost
    }

    /// Maximum linear boost ratio represented by code `255`.
    #[must_use]
    pub const fn max_boost(&self) -> f32 {
        self.max_boost
    }

    /// Gain-map encoding gamma (`1.0` = linear log₂ quantization).
    #[must_use]
    pub const fn gamma(&self) -> f32 {
        self.gamma
    }

    /// Linear base offset (`k_base`, default `1/64`).
    #[must_use]
    pub const fn base_offset(&self) -> f32 {
        self.base_offset
    }

    /// Linear alternate offset (`k_alt`, default `1/64`).
    #[must_use]
    pub const fn alternate_offset(&self) -> f32 {
        self.alternate_offset
    }

    /// Base rendition HDR headroom as a linear boost ratio (`1.0` = SDR).
    #[must_use]
    pub const fn base_hdr_headroom(&self) -> f32 {
        self.base_hdr_headroom
    }

    /// Alternate rendition HDR headroom as a linear boost ratio (default `6.0`).
    #[must_use]
    pub const fn alternate_hdr_headroom(&self) -> f32 {
        self.alternate_hdr_headroom
    }

    /// Set the gain-map downsampling divisor (`>= 1`).
    #[must_use]
    pub fn with_scale_factor(mut self, scale_factor: u8) -> Self {
        self.scale_factor = scale_factor.max(1);
        self
    }

    /// Select 1-channel luma (`false`) or 3-channel RGB (`true`) gain map.
    #[must_use]
    pub const fn with_multi_channel(mut self, multi_channel: bool) -> Self {
        self.multi_channel = multi_channel;
        self
    }

    /// Set the `[min_boost, max_boost]` linear quantization range.
    #[must_use]
    pub const fn with_boost_range(mut self, min_boost: f32, max_boost: f32) -> Self {
        self.min_boost = min_boost;
        self.max_boost = max_boost;
        self
    }

    /// Set the gain-map encoding gamma.
    #[must_use]
    pub const fn with_gamma(mut self, gamma: f32) -> Self {
        self.gamma = gamma;
        self
    }

    /// Set the linear base and alternate offsets.
    #[must_use]
    pub const fn with_offsets(mut self, base_offset: f32, alternate_offset: f32) -> Self {
        self.base_offset = base_offset;
        self.alternate_offset = alternate_offset;
        self
    }

    /// Set the linear base and alternate HDR headrooms.
    #[must_use]
    pub const fn with_headrooms(
        mut self,
        base_hdr_headroom: f32,
        alternate_hdr_headroom: f32,
    ) -> Self {
        self.base_hdr_headroom = base_hdr_headroom;
        self.alternate_hdr_headroom = alternate_hdr_headroom;
        self
    }
}

pub(crate) fn pixel_format_for(
    layout: SampleLayout,
    primaries: Primaries,
    transfer: Transfer,
) -> Result<PixelFormat> {
    let color = if layout.channels() == 1 {
        ColorSpace::gray(transfer, SignalRange::Full, AlphaMode::None, None)
    } else {
        let alpha = if layout.order().has_alpha_slot() {
            AlphaMode::Straight
        } else {
            AlphaMode::None
        };
        ColorSpace::rgb(primaries, transfer, SignalRange::Full, alpha, None)
    };
    PixelFormat::new(layout, color).map_err(|e| Error::decode_error(e.to_string()))
}

pub(crate) fn pixel_buf_from_vec(
    data: Vec<u8>,
    width: u32,
    height: u32,
    layout: SampleLayout,
    primaries: Primaries,
    transfer: Transfer,
) -> Result<PixelBuf> {
    let fmt = pixel_format_for(layout, primaries, transfer)?;
    PixelBuf::from_bytes(data, width, height, fmt).map_err(|e| Error::decode_error(e.to_string()))
}

// Re-export the main workflow functions.
pub use decode::{
    HdrReconstructor, UltraHdrExtras, apply_gainmap, create_hdr_reconstructor, decode_ultrahdr,
    decode_ultrahdr_hdr,
};
pub use encode::{
    assemble_ultrahdr_jpeg, compute_gainmap, encode_gainmap_jpeg, encode_ultrahdr,
    encode_ultrahdr_luma, encode_ultrahdr_with_curve, encode_with_gainmap,
    encode_with_gainmap_format, encode_with_gainmap_metadata,
};

// Re-export core zenpixels / zenmeta / zentone / enough types used by the workflow.
pub use zenmeta::gainmap::{
    Iso21496Format, parse_iso21496_metadata as parse_iso21496_fmt,
    serialize_iso21496_metadata as serialize_iso21496_fmt,
};
pub use zenpixels::{
    GainMapMetadata, PixelBuf as UhdrRawImage, Primaries as UhdrColorGamut,
    SampleLayout as UhdrPixelFormat, Transfer as UhdrColorTransfer, UnsignedFraction,
};
pub use zentone::gainmap::LumaToneMap;

// XMP parse/generate helpers live in `crate::container::xmp`.
pub use crate::container::xmp::{
    generate_gainmap_xmp, generate_primary_xmp, generate_xmp, parse_xmp,
};

// Cooperative cancellation trait and no-op token.
pub use enough::{Stop, Unstoppable};

// Streaming UltraHDR reader types from decode module.
pub use crate::decode::{GainMapMemory, UltraHdrMode, UltraHdrReader, UltraHdrReaderConfig};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gainmap_config_builders_and_gainmap_new() {
        let cfg = GainMapConfig::new()
            .with_scale_factor(2)
            .with_multi_channel(true)
            .with_boost_range(0.5, 8.0)
            .with_gamma(1.2)
            .with_offsets(0.01, 0.02)
            .with_headrooms(1.0, 8.0);
        assert_eq!(cfg.scale_factor(), 2);
        assert!(cfg.multi_channel());
        assert_eq!(cfg.min_boost(), 0.5);
        assert_eq!(cfg.max_boost(), 8.0);
        assert_eq!(cfg.gamma(), 1.2);
        assert_eq!(cfg.base_offset(), 0.01);
        assert_eq!(cfg.alternate_offset(), 0.02);
        assert_eq!(cfg.base_hdr_headroom(), 1.0);
        assert_eq!(cfg.alternate_hdr_headroom(), 8.0);
        assert_eq!(GainMapConfig::new().with_scale_factor(0).scale_factor(), 1);

        let gm = GainMap::new(4, 3).unwrap();
        assert_eq!(
            (gm.width, gm.height, gm.channels, gm.data.len()),
            (4, 3, 1, 12)
        );
        assert!(GainMap::new(u32::MAX, u32::MAX).is_err());

        for layout in [SampleLayout::GRAY8, SampleLayout::RGB8, SampleLayout::RGBA8] {
            let buf = pixel_buf_from_vec(
                vec![0u8; layout.bytes_per_pixel()],
                1,
                1,
                layout,
                Primaries::Bt709,
                Transfer::Srgb,
            )
            .unwrap();
            assert_eq!(buf.format().layout(), layout);
        }
    }
}
