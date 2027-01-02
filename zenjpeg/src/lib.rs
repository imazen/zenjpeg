#![forbid(unsafe_code)]
// std is unconditionally required — no viable no_std path (752 errors without it).

//! # zenjpeg
//!
//! Pure Rust JPEG encoder and decoder with perceptual optimizations.
//!
//! Provides enhanced compression quality compared to standard JPEG through
//! adaptive quantization, optional XYB color space, and other perceptual
//! optimizations.
//!
//! Both encoding (`zenjpeg::encoder`) and decoding (`zenjpeg::decoder`) are
//! enabled by default.
//!
//! Decoders return pixels in the file's colour space with its ICC profile;
//! zenjpeg does no colour management. See [Feature Flags](#feature-flags).
//!
//! ## Quick Start
//!
//! ```rust,ignore
//! use zenjpeg::encoder::{EncoderConfig, ChromaSubsampling, PixelLayout, Unstoppable};
//!
//! // Create reusable config (quality + color mode in constructor)
//! let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
//!     .progressive(true);
//!
//! // Encode from raw bytes
//! let mut enc = config.encode_from_bytes(1920, 1080, PixelLayout::Rgb8Srgb)?;
//! enc.push_packed(&rgb_bytes, Unstoppable)?;
//! let jpeg = enc.finish()?;
//! ```
//!
//! ## Encoder API
//!
//! All encoder types are in [`encoder`]:
//!
//! ```rust,ignore
//! use zenjpeg::encoder::{
//!     // Core types
//!     EncoderConfig,          // Builder for encoder configuration
//!     BytesEncoder,           // Encoder for raw byte buffers
//!     RgbEncoder,             // Encoder for rgb crate types
//!     YCbCrPlanarEncoder,     // Encoder for planar YCbCr
//!
//!     // Configuration
//!     Quality,                // Quality settings (ApproxJpegli, ApproxMozjpeg, etc.)
//!     PixelLayout,            // Pixel format for raw bytes
//!     ChromaSubsampling,      // 4:4:4, 4:2:0, 4:2:2, 4:4:0
//!     ColorMode,              // YCbCr, XYB, Grayscale
//!     DownsamplingMethod,     // Box, GammaAware, GammaAwareIterative
//!
//!     // Cancellation
//!     Stop,                   // Trait for cancellation tokens
//!     Unstoppable,            // Use when no cancellation needed
//!
//!     // Results
//!     Error, Result,          // Error handling
//! };
//! ```
//!
//! ### Three Entry Points
//!
//! | Method | Input Type | Use Case |
//! |--------|------------|----------|
//! | [`encoder::EncoderConfig::encode_from_bytes`] | `&[u8]` | Raw byte buffers |
//! | [`encoder::EncoderConfig::encode_from_rgb`] | `rgb` crate types | Type-safe pixels |
//! | [`encoder::EncoderConfig::encode_from_ycbcr_planar`] | [`YCbCrPlanes`](encoder::YCbCrPlanes) | Video pipelines |
//!
//! ### Configuration Options
//!
//! ```rust,ignore
//! // YCbCr mode (standard JPEG - most compatible)
//! let config = EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)
//!     .progressive(true)                        // Progressive JPEG (~3% smaller)
//!     .downsampling_method(zenjpeg::encoder::DownsamplingMethod::GammaAwareIterative)
//!     .icc_profile(bytes);                      // Attach ICC profile
//!
//! // XYB mode (perceptual color space - better quality)
//! let config = EncoderConfig::xyb(85, XybSubsampling::BQuarter)
//!     .progressive(true);
//!
//! // Grayscale mode
//! let config = EncoderConfig::grayscale(85);
//!
//! // Quality can also use enum variants:
//! let config = EncoderConfig::ycbcr(Quality::ApproxSsim2(90.0), ChromaSubsampling::None);
//! let config = EncoderConfig::ycbcr(Quality::ApproxButteraugli(1.0), ChromaSubsampling::Quarter);
//! ```
//!
//! ## Decoder API
//!
//! The decoder is in prerelease (always compiled; the API will have
//! breaking changes).
//!
//! ```rust
//! use zenjpeg::decoder::Decoder;
//! use zenjpeg::encoder::{ChromaSubsampling, EncoderConfig, PixelLayout, Unstoppable};
//!
//! # fn main() -> Result<(), Box<dyn core::error::Error>> {
//! // (Make a tiny JPEG to decode.)
//! let pixels = [128u8; 16 * 16 * 3];
//! let mut enc = EncoderConfig::ycbcr(80.0, ChromaSubsampling::Quarter)
//!     .encode_from_bytes(16, 16, PixelLayout::Rgb8Srgb)?;
//! enc.push_packed(&pixels, Unstoppable)?;
//! let jpeg_data: Vec<u8> = enc.finish()?;
//!
//! // Decode with DoS limits + a stop token. `Unstoppable` never cancels;
//! // pass any `&impl zenjpeg::encoder::Stop` for user-initiated cancellation.
//! let decoded = Decoder::new()
//!     .max_pixels(120_000_000) // reject decompression bombs
//!     .decode(&jpeg_data, Unstoppable)?;
//!
//! let (width, height) = decoded.dimensions();
//! let rgb: &[u8] = decoded.pixels_u8().expect("u8 output (default OutputTarget::Srgb8)");
//! assert_eq!((width, height), (16, 16));
//! assert_eq!(rgb.len(), 16 * 16 * 3);
//! # Ok(())
//! # }
//! ```
//!
//! Decode failures carry a [`decoder::ErrorKind`] you can `match` to classify
//! them (e.g. for HTTP status mapping in a server):
//!
//! ```rust
//! use zenjpeg::decoder::{Decoder, ErrorKind};
//! use zenjpeg::encoder::Unstoppable;
//!
//! let not_a_jpeg = [0u8; 8];
//! if let Err(e) = Decoder::new().decode(&not_a_jpeg, Unstoppable) {
//!     match e.kind() {
//!         ErrorKind::ImageTooLarge { .. } => { /* 413 Payload Too Large */ }
//!         ErrorKind::AllocationFailed { .. } => { /* 500 Internal Server Error */ }
//!         _ => { /* 400 Bad Request — corrupt / unsupported input */ }
//!     }
//! }
//! ```
//!
//! ## Feature Flags
//!
//! | Feature | Default | Adds |
//! |---------|---------|------|
//! | `extended-jpeg` | yes | Arithmetic coding, 12-bit DCT and lossless (SOF3) decoding |
//! | `metadata` | yes | XMP parsing: `container::xmp`, gain-map extraction, GContainer directories |
//! | `parallel` | no | Multi-threaded encoding and decoding via rayon |
//! | `zencodec` | no | `zencodec` trait adapters (pair with `cms-lcms` or `cms-moxcms` for non-substitutable ICC profiles) |
//! | `ultrahdr` | no | Ultra HDR gain-map encoding and decoding (pair with `cms-lcms` or `cms-moxcms` for non-substitutable ICC profiles) |
//! | `cms-lcms` | no | Pure safe-Rust ICC color management backend (`lcms` via `zenpixels-convert`; preferred when both CMS features are enabled) |
//! | `cms-moxcms` | no | Alternative ICC color management backend (`moxcms` via `zenpixels-convert`; uses unsafe SIMD) |
//! | `layout` | no | Lossless transforms and decode→resize→encode via zenresize |
//! | `recompress` | no | JPEG→JPEG recompression |
//! | `metadata-rewrite` | no | Lossless metadata rewriting |
//! | `extended-metadata` | no | Structural inspection and validated metadata reassembly |
//! | `inventory` | no | `zencodec` inventory: a byte-exact map of a file's parts |
//! | `controlled-decode` | no | `zencodec` controlled decoding within a storage budget |
//! | `fast-restoration` | no | Realtime ×1 neural JPEG artifact removal with DCT consistency projection |
//! | `smart-restoration` | no | Learned pixel+coefficient smart routing and `zenanalyze-api` offer reuse |
//! | `analyzer-offer` | no | YCbCr chroma-subsampling routing from a shared `zenanalyze-api` offer (`encoder::content_routing`) |
//!
//! Features whose names start with `__` are internal and unstable: tests,
//! benchmarks, research and diagnostics. They are not covered by semver.
//!
//! ### Common Configurations
//!
//! ```toml
//! # Decode + encode (most common)
//! zenjpeg = "0.9"
//!
//! # High-performance server
//! zenjpeg = { version = "0.9", features = ["parallel"] }
//!
//! # UltraHDR support
//! zenjpeg = { version = "0.9", features = ["ultrahdr"] }
//! ```
//!
//! ## Capabilities
//!
//! - **Baseline JPEG**: Standard 8-bit JPEG encoding
//! - **Progressive JPEG**: Multi-scan encoding (~3% smaller files)
//! - **XYB Color Space**: Perceptually optimized for better quality
//! - **Adaptive Quantization**: Content-aware bit allocation
//! - **16-bit / f32 Input**: High bit-depth source support
//! - **Streaming API**: Memory-efficient row-by-row encoding
//! - **Parallel Encoding**: Multi-threaded for large images

// Lint configuration is in workspace Cargo.toml [workspace.lints.clippy]
#![allow(missing_docs)]
#![allow(clippy::module_name_repetitions)]

extern crate alloc;

// Error tracing with location tracking
whereat::define_at_crate_info!(path = "zenjpeg/");

// ============================================================================
// Public API Modules
// ============================================================================

/// Fast Gaussian blur preprocessing for improved JPEG compression.
///
/// Applying a mild blur (σ=0.4) before encoding reduces file size ~5% with
/// negligible perceptual quality loss. This module provides zero-dependency
/// blur optimized for this use case.
pub mod blur;
pub mod streaming;

/// JPEG encoder - public API.
///
/// Contains: `EncoderConfig`, `BytesEncoder`, `RgbEncoder`, `Error`, `Result`, etc.
pub mod encoder;

/// Resource estimation heuristics for encoding and decoding.
///
/// Provides min/typical/max estimates for peak memory and time.
pub mod heuristics;

// Codec-analysis metrics (BBS block-boundary score, RD-curve and
// BD-rate harness, sweep orchestration) moved to the internal
// `zenjpeg-bench-utils` crate. They are benchmark infrastructure, not
// part of the shipped encoder library.

/// JPEG encoder detection and quality estimation.
///
/// Identifies which encoder produced a JPEG, estimates its quality level,
/// and extracts structural metadata from header-only parsing (~500 bytes).
#[cfg(feature = "metadata")]
pub mod detect;

/// JPEG decoder - public API.
///
/// Contains: `Decoder`, `DecodeResult`, `Error`, `Result`, etc.
///
/// **Note:** The decoder is in prerelease and the API will have breaking changes.
pub mod decoder;

/// UltraHDR support - HDR gain map encoding and decoding.
///
/// Provides ISO 21496-1 / Ultra HDR workflows powered by `zenpixels-convert`,
/// `zentone`, and `zenmeta`:
/// - HDR to SDR tonemapping (BT.2446A / BT.2446C / caller-supplied `LumaToneMap`)
/// - Gain map computation and application
/// - XMP and ISO 21496-1 metadata generation and parsing
/// - Streaming row-by-row HDR reconstruction
///
/// Enable with the `ultrahdr` feature flag.
#[cfg(feature = "ultrahdr")]
pub mod ultrahdr;

/// Public JPEG container primitives: zero-copy marker iteration, image
/// boundary detection, and (incrementally, in follow-up commits) MPF
/// parsing, XMP helpers, and the ISO 21496-1 JPEG APP2 envelope.
///
/// This is the single canonical source for "walk a JPEG marker stream";
/// prior scattered implementations in `ultrahdr-core`, `ultrahdr-rs`,
/// and this crate's internal `detect::scanner` consolidate on top of it.
///
/// See [`container::marker`] for the iterator and helpers.
pub mod container;

// ============================================================================
// Internal Implementation Modules
// ============================================================================

// Internal encoder implementation (exposed via test-utils for benchmarks)
#[cfg(feature = "__test-utils")]
pub mod encode;
#[cfg(not(feature = "__test-utils"))]
pub(crate) mod encode;

// Internal decoder implementation
#[cfg(feature = "__test-utils")]
pub mod decode;
#[cfg(not(feature = "__test-utils"))]
pub(crate) mod decode;

// Internal shared error type (encoder/decoder have their own public errors)
pub(crate) mod error;

// Internal modules (exposed via test-utils for debugging tools and benchmarks)
#[cfg(feature = "__test-utils")]
pub mod color;
#[cfg(not(feature = "__test-utils"))]
pub(crate) mod color;

pub(crate) mod encode_simd;

#[cfg(feature = "__test-utils")]
pub mod entropy;
#[cfg(not(feature = "__test-utils"))]
pub(crate) mod entropy;

#[cfg(feature = "__test-utils")]
pub mod foundation;
#[cfg(not(feature = "__test-utils"))]
pub(crate) mod foundation;

#[cfg(feature = "__test-utils")]
pub mod huffman;
#[cfg(not(feature = "__test-utils"))]
pub(crate) mod huffman;

// Make quant accessible for benchmarks when test-utils enabled
#[cfg(feature = "__test-utils")]
#[doc(hidden)]
pub mod quant;
#[cfg(not(feature = "__test-utils"))]
pub(crate) mod quant;

#[cfg(feature = "__test-utils")]
pub mod types;
#[cfg(not(feature = "__test-utils"))]
pub(crate) mod types;

// Test utilities - only compiled when feature enabled (requires std)
#[cfg(feature = "__test-utils")]
pub mod test_utils;

// Post-decode deblocking filters
pub mod deblock;

// Lossless JPEG transforms
pub mod lossless;

// Layout pipeline: lossless transforms + lossy decode→resize→encode
#[cfg(feature = "layout")]
pub mod layout;

// Profiling instrumentation (zero-cost when disabled)
pub mod profile;

// JPEG→JPEG recompression to a target perceptual (zensim Profile A)
// quality with no size regression. Moved in from the standalone
// `zenjpeg-recompress` crate (2026-05-29); reaches the codec's
// `pub(crate)` internals directly. Behind the `recompress` feature so
// base builds are unaffected. Measured IQA refinement is deferred.
#[cfg(feature = "recompress")]
pub mod recompress;
pub mod target_quality;

// zencodec trait implementations
#[cfg(feature = "zencodec")]
mod codec;
#[cfg(feature = "zencodec")]
pub use codec::{
    CmykHandling, JpegDecodeJob, JpegDecoder, JpegDecoderConfig, JpegEncodeJob, JpegEncoder,
    JpegEncoderConfig, JpegHeaderBoundNativeEncoder, JpegIncrementalDecoder, JpegRowEncoder,
    JpegStreamingDecoder,
};
#[cfg(feature = "zencodec")]
pub use streaming::StreamThreadConfig;

// zennode pipeline node definitions (EncodeJpeg, DecodeJpeg)
// #[cfg(feature = "zennode")]
// pub mod zennode_defs;

#[cfg(feature = "metadata-rewrite")]
pub mod metadata;

/// Neural JPEG artifact removal powered by `zensr`.
///
/// Enable with `fast-restoration` (embeds the 86 KiB realtime model with
/// header/coefficient routing via [`decoder::Restoration::fast`]) or
/// `smart-restoration` (strictly additive: adds [`decoder::Restoration::smart`]
/// and two-way `zenanalyze-api` offer reuse on [`decoder::DecodeRequest`] and
/// [`decoder::DecodeResult`] without changing [`decoder::Restoration::fast`]).
#[cfg(feature = "fast-restoration")]
pub mod restoration;
