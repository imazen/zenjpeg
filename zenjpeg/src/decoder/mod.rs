//! JPEG Decoder - Public API.
//!
//! This module provides everything needed for JPEG decoding.
//!
//! # Quick Start
//!
//! ```rust,ignore
//! use zenjpeg::decoder::{Decoder, DecodeResult, Result};
//!
//! fn decode_jpeg(data: &[u8]) -> Result<DecodeResult> {
//!     Decoder::new().decode(data, enough::Unstoppable)
//! }
//! ```
//!
//! # Decode to specific format
//!
//! ```rust,ignore
//! use zenjpeg::decoder::{Decoder, OutputTarget, PixelFormat, Result};
//!
//! fn decode_f32(data: &[u8]) -> Result<Vec<f32>> {
//!     let result = Decoder::new()
//!         .output_target(OutputTarget::SrgbF32)
//!         .decode(data, enough::Unstoppable)?;
//!     Ok(result.into_pixels_f32().unwrap())
//! }
//! ```
//!
//! # Resource Limits and Cancellation
//!
//! Protect against malicious images and support cooperative cancellation:
//!
//! ```rust,ignore
//! use zenjpeg::decoder::Decoder;
//! use zenjpeg::types::Limits;
//! use enough::Unstoppable;
//!
//! // Set resource limits (DoS protection)
//! let decoder = Decoder::new()
//!     .max_pixels(120_000_000)      // 120 megapixels max (admits common ~108 MP camera photos)
//!     .max_memory(512_000_000);     // 512 MB max allocation
//!
//! // Or use Limits struct
//! let limits = Limits {
//!     max_pixels: Some(120_000_000),
//!     max_memory: Some(512_000_000),
//!     max_output: None,
//! };
//! let decoder = Decoder::new().limits(limits);
//!
//! // Custom stop token for cancellation
//! let result = decoder.decode(data, &my_cancel_token)?;
//! ```

// Note: Currently re-exporting internal error types since the decoder
// types we re-export from crate::decode use them internally.
// === Error types ===
/// Errors that can occur during JPEG decoding.
pub type DecodeError = crate::error::Error;
// Keep legacy aliases for backward compatibility
pub use crate::error::{Error, Result};
// `ErrorKind` is the inner kind returned by [`Error::kind()`]. Re-exported here
// so downstream callers (e.g. servers classifying decode failures into
// 400/413/500) can name and `match` the variants. `#[non_exhaustive]`, so
// adding variants later stays non-breaking.
pub use crate::error::ErrorKind;

// === Main decoder types ===
pub use crate::decode::{
    ChromaUpsampling, Cmyk16, CoefficientComparison, ComponentCoefficients, CropRegion,
    DeblockMode, DecodeConfig, DecodePool, DecodeRequest, DecodeResult, DecodeWarning,
    DecodedCoefficients, DecodedImage, DecodedImageF32, DecodedPixels, DecodedYCbCr, Decoder,
    GainMapHandling, GainMapResult, IdctMethod, JbrdMetadata, JbrdScanInfo, JpegInfo,
    OrientationHint, OutputTarget, OwnedDecodedPixels, ParallelStrategy, RowSlice, RowSliceF32,
    ScanlineInfo, ScanlineReader, Strictness,
};

// === Metadata preservation types ===
pub use crate::decode::{
    AdobeColorTransform, AdobeInfo, DecodedExtras, DensityUnits, IccPreserve, JfifInfo,
    MpfDirectory, MpfEntry, MpfImageType, MpfImageTypeExt, PreserveConfig, PreservedMpfImage,
    PreservedSegment, SegmentType, StandardProfile,
};

// === Depth map extraction types ===
pub use crate::decode::{
    DepthMapData, DepthSource, GDepthFormat, GDepthMeasureType, GDepthMetadata, GDepthUnits,
};

// === Types used in public structs ===
pub use crate::types::{ColorSpace, Dimensions, JpegMode, Limits, PixelFormat, Subsampling};
// Also re-export PixelLayout from encoder for easy conversion
pub use crate::encode::encoder_types::PixelLayout;

// === ICC profile support ===
pub use crate::color::icc::TargetColorSpace;

/// Recovery when a requested RGB correction cannot use an embedded profile.
/// Source metadata stays available for inspection, even after recovery.
#[cfg(any(feature = "lcms", feature = "moxcms"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum IccFallback {
    /// Report the failed correction.
    #[default]
    Reject,
    /// Interpret uncorrected RGB samples as sRGB before converting to the target.
    AssumeSrgb,
    /// Also allow the decoder's approximate CMYK/YCCK to RGB conversion,
    /// interpreting that RGB as sRGB. Raw CMYK output always preserves the inks.
    AssumeSrgbOrApproximateCmyk,
}

#[cfg(any(feature = "lcms", feature = "moxcms"))]
impl IccFallback {
    /// Only profile setup may recover. A row failure must stop the decode.
    pub(crate) fn permits_rgb(self, error: &zenpixels_convert::ConvertError) -> bool {
        use zenpixels_convert::ConvertError;
        self != Self::Reject
            && matches!(
                error,
                ConvertError::InvalidFormat(zenpixels::ColorError::InvalidIccProfile)
                    | ConvertError::CmsBackendFailed
                    | ConvertError::UnsupportedRoute
            )
    }
}

// `extract_icc_profile` only scans APP2 `ICC_PROFILE` markers and returns the raw
// bytes — it does no color management, so it is NOT gated behind `moxcms`. Gating
// it forced consumers that just need the source profile (e.g. transcoders) to pull
// the whole CMS.
pub use crate::color::icc::extract_icc_profile;
