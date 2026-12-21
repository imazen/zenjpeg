//! Decoder configuration types.
//!
//! This module contains the configuration enums and structs used to control
//! JPEG decoding behavior.

use crate::foundation::alloc::{DEFAULT_MAX_MEMORY, DEFAULT_MAX_PIXELS};
use crate::lossless::LosslessTransform;
use crate::types::Dimensions;
use zenpixels::Orientation;

use super::extras::{DecodedExtras, PreserveConfig};

/// How the decoder should handle image orientation.
///
/// Combines EXIF auto-orientation and explicit transforms into a single enum,
/// allowing the decoder to coalesce operations (the combined transform is
/// applied as a single lossless pixel permutation of the decoded image).
///
/// Matches [`zencodec::OrientationHint`] when the `zencodec` feature is enabled.
///
/// # Examples
///
/// ```
/// use zenjpeg::decoder::{DecodeConfig, OrientationHint};
/// use zenpixels::Orientation;
///
/// // Auto-correct EXIF orientation (default)
/// let cfg = DecodeConfig::new();
///
/// // Preserve raw orientation (for lossless re-encoding)
/// let cfg = DecodeConfig::new().orientation(OrientationHint::Preserve);
///
/// // Auto-correct EXIF, then rotate 90° more
/// let cfg = DecodeConfig::new()
///     .orientation(OrientationHint::CorrectAndTransform(Orientation::Rotate90));
///
/// // Ignore EXIF, apply exact transform
/// let cfg = DecodeConfig::new()
///     .orientation(OrientationHint::ExactTransform(Orientation::FlipH));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OrientationHint {
    /// Don't touch orientation. Report intrinsic orientation in output metadata.
    Preserve,

    /// Resolve EXIF/container orientation to identity (default).
    ///
    /// The decoder applies the orientation as a lossless pixel permutation
    /// of the decoded image — identical to decoding upright and reorienting
    /// afterwards. The output will have correct visual orientation.
    #[default]
    Correct,

    /// Resolve EXIF orientation, then apply an additional transform.
    ///
    /// The decoder coalesces the combined operation when possible.
    /// For example, if EXIF says Rotate90 and the hint says Rotate180,
    /// the decoder applies Rotate270 in a single step.
    CorrectAndTransform(Orientation),

    /// Ignore EXIF orientation. Apply exactly this transform.
    ///
    /// The EXIF orientation is not consulted. The given transform is
    /// applied literally.
    ExactTransform(Orientation),
}

/// Chroma upsampling method for subsampled JPEG images (4:2:0, 4:2:2, 4:4:0).
///
/// This controls how chroma (Cb/Cr) channels are upsampled to match luma (Y)
/// resolution during decoding. Different methods produce slightly different
/// pixel values, which matters for exact decoder matching.
///
/// # Compatibility
///
/// | Method | Matches |
/// |--------|---------|
/// | `Triangle` | libjpeg-turbo/mozjpeg/djpeg within ±1 (default; see below) |
/// | `NearestNeighbor` | fastest, lowest quality |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ChromaUpsampling {
    /// Pixel replication (box filter). Fastest, lowest quality.
    ///
    /// Each chroma sample is duplicated to fill the corresponding output pixels.
    /// No interpolation is performed. Typically 5-10% faster than [`Triangle`](Self::Triangle)
    /// with minimal perceptual quality difference on photographic content.
    NearestNeighbor,

    /// Fused 2D triangle filter with alternating rounding bias (default).
    ///
    /// The same fused 9:3:3:1 filter as libjpeg-turbo's fancy upsampling.
    /// 4:2:2 (h2v1) and 4:4:0 (h1v2) are bit-identical to libjpeg-turbo;
    /// 4:2:0 (h2v2) row-alternates the `+8`/`+7` rounding bias where turbo
    /// keeps it fixed, so odd output rows differ from turbo by ±1 on the
    /// rounding-boundary cases (~3% of pixels; even rows bit-identical).
    /// Both schemes are equally accurate vs the exact filter (max err 0.5,
    /// ~zero bias).
    ///
    /// With the default [`IdctMethod::Libjpeg`] IDCT, all three stages are
    /// turbo's — the islow IDCT, the h2v2 fixed upsampling biases, AND the
    /// 16-bit YCbCr→RGB tables — so decoded RGB is BYTE-FOR-BYTE identical to
    /// mozjpeg/djpeg (max_diff == 0), verified over sizes × qualities × 4:2:0 by
    /// `test_idct_method_libjpeg_fancy_matches_mozjpeg_exact` (`__ffi-tests`).
    /// That is the out-of-the-box behavior.
    ///
    /// Opting into [`IdctMethod::Jpegli`] keeps this upsampler's alternating
    /// bias and the f32 YCbCr→RGB path, so decoded RGB then matches
    /// libjpeg-turbo/mozjpeg only within max_diff <= 3 (the IDCT precision
    /// differs), in exchange for ~3% faster decode
    /// (`benches/decode_zenbench.rs`).
    #[default]
    Triangle,
}

/// Integer IDCT algorithm selection.
///
/// Controls which fixed-point IDCT implementation is used during decoding.
/// Different algorithms produce slightly different rounding, which matters
/// when comparing output against reference decoders.
///
/// | Method | Precision | Matches |
/// |--------|-----------|---------|
/// | `Jpegli` | 12-bit fixed-point | stb / zune-jpeg (NOT jpegli — see below) |
/// | `Libjpeg` | 13-bit Loeffler | libjpeg-turbo, mozjpeg, djpeg (default) |
/// | `LibjpegFast` | AAN 8-bit, 16-bit lanes | libjpeg-turbo `JDCT_IFAST` (`djpeg -dct fast`, TensorFlow `INTEGER_FAST`) |
///
/// The default is `Libjpeg` (since 2026-07-15): it is both the more accurate
/// integer kernel and byte-exact with libjpeg-turbo/mozjpeg/djpeg. Set
/// `Reconstruction::Integer(IdctMethod::Jpegli)` to opt into the faster 12-bit
/// kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum IdctMethod {
    /// 12-bit fixed-point IDCT (stb/zune-derived).
    ///
    /// Uses AVX2 or portable wide SIMD with 12-bit precision. Roughly 3% faster
    /// to decode than [`Libjpeg`](Self::Libjpeg) (the islow kernel's two
    /// overflow guards), at the cost of accuracy and reference-exactness.
    /// Max diff vs libjpeg-turbo: 2-3 levels.
    ///
    /// **The name is a misnomer** kept for API stability: this is *not* what
    /// the C++ jpegli decoder uses. jpegli decodes with a float IDCT
    /// (`lib/jpegli/idct.cc`) — zenjpeg's f32 path, which is what XYB and
    /// `dequant_bias` route to. Both integer kernels here are the same Loeffler
    /// islow butterfly, differing only in fixed-point precision (12 vs 13 bit),
    /// rounding-bias placement, and intermediate width.
    ///
    /// **Less accurate than [`Libjpeg`](Self::Libjpeg)**: measured over 10k
    /// random blocks per config against an f64 reference, this kernel carries a
    /// systematic **+0.002..+0.004 bias** (from the extra `+512` in its pass-2
    /// `SCALE_BITS`; 512/2^17 = +0.0039, which dominates at small coefficients),
    /// where islow is unbiased (mean ≈ ±2e-4). See
    /// `test_idct_accuracy_stats_vs_reference` in `idct_int.rs`.
    ///
    /// Note 1-component (grayscale) sources always use
    /// [`Libjpeg`](Self::Libjpeg) regardless of this setting (#154) — the gray
    /// plane must be identical across decode paths, and with no chroma there is
    /// nothing for the 12-bit tuning to trade against.
    Jpegli,

    /// 13-bit Loeffler IDCT (libjpeg-turbo compatible). **Default.**
    ///
    /// Uses the Loeffler, Ligtenberg, Moschytz algorithm with 13-bit
    /// fixed-point constants, matching libjpeg-turbo's `jpeg_idct_islow`.
    /// Also selects libjpeg-turbo's fixed h2v2 fancy-upsampling rounding
    /// biases (see [`ChromaUpsampling::Triangle`]) and its 16-bit YCbCr→RGB
    /// tables, so all three decode stages are bit-exact with mozjpeg/djpeg:
    /// decoded RGB is byte-for-byte identical (max_diff == 0), verified
    /// against libjpeg-turbo by the `__ffi-tests` parity tests
    /// (`test_idct_method_libjpeg_fancy_matches_mozjpeg_exact`).
    ///
    /// Paired with the default [`ChromaUpsampling::Triangle`] this makes the
    /// out-of-the-box decode byte-exact with mozjpeg/djpeg. It is also the more
    /// accurate integer kernel (unbiased; see [`Jpegli`](Self::Jpegli)), which
    /// is why it is the default despite costing ~3% of decode wall time.
    ///
    /// The islow kernel is SIMD (guarded, bit-exact with its scalar kernel:
    /// inputs and pass-1 outputs must fit `[-32768, 32767]`, else it falls back
    /// to scalar — honest 8-bit imagery peaks around |4096| and never trips it).
    ///
    /// Honored identically (byte-for-byte) on every u8 decode path — streaming
    /// `decode()`, `scanline_reader()`, and the parallel path — across all
    /// subsampling modes and baseline/progressive (see
    /// `tests/libjpeg_idct_all_paths_parity.rs`).
    #[default]
    Libjpeg,

    /// libjpeg-turbo's fast-integer IDCT (`JDCT_IFAST`), as its x86-64 SSE2
    /// kernel computes it.
    ///
    /// The AAN 8-bit integer IDCT in 16-bit lanes (`jidctfst-sse2.asm`): the
    /// kernel every x86-64 libjpeg-turbo build runs for `JDCT_IFAST`, and the
    /// decode TensorFlow's `decode_jpeg(dct_method="INTEGER_FAST")` produces.
    /// Paired with libjpeg-turbo's h2v2 fancy-upsampling biases and 16-bit
    /// YCbCr→RGB tables like [`Libjpeg`](Self::Libjpeg), so the whole decode is
    /// byte-exact with `djpeg -dct fast` (verified against mozjpeg-sys on every
    /// u8 decode path by `tests/libjpeg_fast_idct_parity.rs`, `__ffi-tests`).
    ///
    /// Less accurate than [`Libjpeg`](Self::Libjpeg): the point of this method
    /// is to reproduce the fast decoder's pixels, rounding included. The C
    /// kernel (`jidctfst.c`) differs from the SIMD one only where a 16-bit
    /// intermediate overflows (corrupt or extreme blocks); zenjpeg follows the
    /// SIMD kernel. Applies to 1-component sources too, as libjpeg-turbo's
    /// does. 12-bit sources decode with the islow kernel under every integer
    /// method (libjpeg-turbo has no 12-bit `JDCT_IFAST`), and the f32 output
    /// targets receive the same saturated 8-bit samples (there is no unclamped
    /// fast-integer kernel).
    LibjpegFast,

    /// 13-bit Loeffler IDCT retaining 3 fractional bits (`Q.3` centered:
    /// `round((sample - 128) * 8)`, clamped `[-2047, 2047]`) into chroma
    /// upsampling and YCbCr→RGB conversion instead of truncating each
    /// component to 8-bit integers after IDCT.
    ///
    /// Eliminates intermediate 8-bit quantization between IDCT and color
    /// conversion, matching floating-point `SrgbF32` decode within ~0.02%
    /// BD-rate (~2.4% smaller equivalent bitrate on YCbCr 4:4:4 and ~1.6% on
    /// YCbCr 4:2:0 versus default [`Libjpeg`](Self::Libjpeg)) while staying on
    /// the integer SIMD decode paths (zero float planes, ~same throughput).
    ///
    /// Output differs from libjpeg-turbo by ±1 where fractional chroma or luma
    /// rounds more accurately. Applies to 8-bit YCbCr frames; 1-component
    /// grayscale, RGB identity, 12-bit, and raw native-i16 planar reads use
    /// [`Libjpeg`](Self::Libjpeg).
    Fractional,

    /// Automatically pick the most accurate integer IDCT per frame from the
    /// JPEG's SOF sampling factors and luma quantization table.
    ///
    /// Selects [`Fractional`](Self::Fractional) (`Q.3`) on every 8-bit YCbCr
    /// frame except `4:4:4` frames whose luma quantization table is all `<= 1`
    /// (Q100 near-lossless tables, including both `cjpeg -quality 100` and
    /// `zenjpeg` Q100), where [`Libjpeg`](Self::Libjpeg) avoids fractional
    /// over-rounding. 1-component grayscale, non-YCbCr, 12-bit, and raw
    /// native-i16 planar reads resolve to [`Libjpeg`](Self::Libjpeg).
    ///
    /// Combines additively with [`DeblockMode::Boundary4Tap`] and neural
    /// artifact [`Restoration`](crate::decoder::Restoration) (both restored
    /// frames and bypassed high-quality frames share the same resolved IDCT).
    Auto,
}

impl IdctMethod {
    /// The method a frame with `num_components` components decodes with:
    /// 1-component frames never use [`Jpegli`](Self::Jpegli) (#154),
    /// [`Fractional`](Self::Fractional), or [`Auto`](Self::Auto) (with no
    /// chroma upsampling or color matrix, `Q.3` rounded to `u8` would
    /// double-round) — they take [`Libjpeg`](Self::Libjpeg), so the gray plane
    /// is identical on every path; [`LibjpegFast`](Self::LibjpegFast) applies
    /// to gray as libjpeg-turbo's does. Every consumer of the requested method
    /// (`decode()`, the scanline strips, the wave reader) goes through this.
    pub(crate) fn for_components(self, num_components: usize) -> Self {
        if num_components == 1
            && matches!(
                self,
                IdctMethod::Jpegli | IdctMethod::Fractional | IdctMethod::Auto
            )
        {
            IdctMethod::Libjpeg
        } else {
            self
        }
    }

    /// Resolve [`IdctMethod::Auto`] for a concrete parsed frame from its bit
    /// precision, color model, `4:4:4` flag, and luma quantization table.
    /// Non-`Auto` variants normalize through [`Self::for_components`].
    pub(crate) fn resolve_for_frame(
        self,
        precision: u8,
        num_components: usize,
        color_model: super::color_model::ColorModel,
        is_444: bool,
        luma_quant: Option<&[u16; crate::foundation::consts::DCT_BLOCK_SIZE]>,
    ) -> Self {
        if self != Self::Auto {
            return self.for_components(num_components);
        }
        if precision != 8 || color_model != super::color_model::ColorModel::YCbCr {
            return Self::Libjpeg;
        }
        let luma_all_ones = luma_quant.is_some_and(|t| t.iter().all(|&q| q <= 1));
        if is_444 && luma_all_ones {
            Self::Libjpeg
        } else {
            Self::Fractional
        }
    }

    /// Whether the decode uses libjpeg-turbo's fixed `(8, 7)` h2v2 fancy
    /// upsampling rounding bias: [`Libjpeg`](Self::Libjpeg),
    /// [`LibjpegFast`](Self::LibjpegFast), [`Fractional`](Self::Fractional),
    /// and [`Auto`](Self::Auto).
    #[inline]
    pub(crate) fn uses_turbo_h2v2_bias(self) -> bool {
        matches!(
            self,
            IdctMethod::Libjpeg
                | IdctMethod::LibjpegFast
                | IdctMethod::Fractional
                | IdctMethod::Auto
        )
    }
}

/// Post-decode deblocking mode.
///
/// Controls whether and how deblocking filters are applied after JPEG decoding
/// to reduce 8x8 block boundary artifacts. Deblocking is most effective at low
/// quality levels (Q5-Q50) where blocking artifacts are most visible.
///
/// # Strategies
///
/// | Mode | Description | Best for |
/// |------|-------------|----------|
/// | `Off` | No deblocking (default) | Fastest, pixel-exact decode |
/// | `Auto` | Same as `Boundary4Tap` on every output | General use |
/// | `Boundary4Tap` | H.264-style pixel-domain filter | All quality levels |
/// | `Knusperli` | DCT-domain boundary correction | Low quality (Q5-Q30) |
///
/// # Performance and decode paths
///
/// Boundary 4-tap filters 8-bit output rows as they are converted, so it
/// works in streaming mode; at 2048x1360 4:2:0 it adds about 1.3 ms, 13-30%
/// of a sequential 8-bit decode. Knusperli adds ~20-40% and forces the
/// buffered coefficient decode path (no streaming) since it needs raw DCT
/// coefficients. `Auto` and `AutoStreamable` stream on 8-bit output.
///
/// # Example
///
/// ```rust,ignore
/// use zenjpeg::decoder::{Decoder, DeblockMode};
///
/// let result = Decoder::new()
///     .deblock(DeblockMode::Auto)
///     .decode(&jpeg_data, enough::Unstoppable)?;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum DeblockMode {
    /// No deblocking (default). Fastest, pixel-exact decode output.
    #[default]
    Off,
    /// Equivalent to [`Boundary4Tap`](Self::Boundary4Tap) on every output.
    /// Request [`Knusperli`](Self::Knusperli) explicitly for DCT-domain correction.
    Auto,
    /// Like [`Auto`](Self::Auto), but only picks strategies that work in streaming
    /// mode. Never falls back to coefficient-based decoding.
    ///
    /// Currently equivalent to [`Boundary4Tap`](Self::Boundary4Tap), but future
    /// streaming-compatible filters will be eligible for selection.
    AutoStreamable,
    /// Always apply H.264-style 4-tap boundary filter.
    ///
    /// Operates in the pixel domain at the 8x8 block boundaries of the full
    /// image, using the luma DC quantizer for strength. 8-bit output is
    /// filtered after colour conversion, on the RGB (or gray) rows, and
    /// [`decode()`](super::DecodeConfig::decode) and
    /// [`scanline_reader()`](super::DecodeConfig::scanline_reader) return the
    /// same rows, cropped or not. f32 output filters each component plane
    /// before upsampling instead. Effective across all quality levels; see
    /// [`DeblockMode`] for its cost.
    Boundary4Tap,
    /// Always apply Knusperli DCT-domain correction.
    ///
    /// Analytically computes boundary discontinuities and distributes corrections
    /// across low-frequency DCT coefficients. Best at low quality (Q5-Q30);
    /// may slightly hurt at high quality levels.
    ///
    /// Requires coefficient access. In [`scanline_reader()`](super::DecodeConfig::scanline_reader),
    /// transparently falls back to coefficient-based decoding (buffers full image).
    Knusperli,
}

/// Controls how restart segments are mapped to rayon tasks during parallel decode.
///
/// When DRI is MCU-row-aligned, the decoder can parallelize across restart
/// segments. This enum controls the grouping strategy — how many segments
/// each rayon task processes sequentially.
///
/// # Strategies
///
/// | Strategy | Tasks | Cache behavior |
/// |----------|-------|----------------|
/// | `PerSegment` | One per RST segment | High parallelism, scattered access |
/// | `Grouped` | `threads × groups_per_thread` | Contiguous strips per thread |
/// | `FixedStride(n)` | `ceil(segments / n)` | Explicit control for benchmarking |
/// | `Auto` | Adaptive | PerSegment for small, Grouped for large |
///
/// Only affects baseline images with MCU-row-aligned DRI and `--features parallel`.
/// Progressive images and sequential decode are unaffected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ParallelStrategy {
    /// One rayon task per restart segment. Current/legacy behavior.
    PerSegment,

    /// Group segments so each thread gets contiguous vertical strips.
    /// `groups_per_thread` controls oversubscription (2 = 2× tasks per thread).
    Grouped {
        /// Number of task groups per thread. Higher values give better load
        /// balancing at the cost of more task overhead. Typical: 1–4.
        groups_per_thread: usize,
    },

    /// Explicit segments per group (for benchmarking).
    FixedStride(usize),

    /// Auto-select: PerSegment for ≤16 segments, Grouped { groups_per_thread: 2 } otherwise.
    #[default]
    Auto,
}

/// Controls how the decoder handles non-fatal errors.
///
/// The default is [`Strictness::Balanced`], which matches mozjpeg/libjpeg-turbo
/// behavior: data errors (truncation, missing padding, DNL conflicts) recover
/// gracefully, and missing DHT falls back to standard tables (for MJPEG compat).
///
/// Use [`Strictness::Strict`] for validation/conformance testing,
/// [`Strictness::Lenient`] for maximum compatibility.
///
/// # Behavior matrix
///
/// | Situation | ITU-T T.81 spec | mozjpeg | Strict | Balanced | Lenient | Permissive |
/// |---|---|---|---|---|---|---|
/// | Truncated scan data | Invalid | JWRN_HIT_MARKER (fill 0) | Error | Fill zeros | Fill zeros | Fill zeros |
/// | Missing padding blocks | Invalid (MCUs required) | Implicit zero fill | Error | Speculative+zero | Speculative+zero | Speculative+zero |
/// | DNL conflicts with SOF | Invalid (B.2.5) | Ignored entirely | Error | Ignored | Ignored | Ignored |
/// | Bad Huffman at end-of-scan | Invalid | JWRN_HUFF_BAD_CODE (use 0) | Error | EndOfScan | EndOfScan | EndOfScan |
/// | Missing DHT before scan | Invalid (B.2.4.2) | std_huff_tables() fallback | Error | Std tables | Std tables | Std tables |
/// | Progressive scan truncated | Invalid | JWRN_HIT_MARKER (fill 0) | Error | Fill zeros | Fill zeros | Fill zeros |
/// | Arith spectral/mag overflow | Invalid | JWRN_ARITH_BAD_CODE (EOS) | Error | EndOfScan | EndOfScan | EndOfScan |
/// | AC index overflow | Invalid | ERREXIT (fatal) | Error | Error | Treat as EOB | Treat as EOB |
/// | Invalid Huffman mid-scan | Invalid | ERREXIT (fatal) | Error | Error | Treat as EOB | Treat as EOB |
/// | Zero quant value in DQT | Invalid | ERREXIT (fatal) | Error | Clamp to 1 | Clamp to 1 | Clamp to 1 |
/// | Malformed segment length | Invalid | ERREXIT (fatal) | Error | Error | Error | Skip segment |
/// | RST marker mismatch | Invalid | jpeg_resync_to_restart | Error | Error | Error | Accept any RST |
/// | Bad DQT/DHT structure | Invalid | ERREXIT (fatal) | Error | Error | Error | Error |
/// | Bad component ID in SOS | Invalid (B.2.3) | ERREXIT (fatal) | Error | Error | Error | Error |
///
/// "Speculative+zero" means: attempt to decode the block; if the data is
/// missing or invalid, restore decoder state and fill with zeros.
///
/// Note on missing DHT: mozjpeg calls `std_huff_tables()` in `jinit_huff_decoder()`
/// before decode begins, automatically filling any missing tables with ITU-T T.81
/// section K.3 standard tables. This is specifically for MJPEG/AVI1 compatibility.
/// Balanced matches this behavior. Only Strict rejects missing DHT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Strictness {
    /// Fail on any spec violation, truncation, or recoverable error.
    ///
    /// Stricter than mozjpeg. Errors on everything mozjpeg would warn about.
    ///
    /// Use for:
    /// - Validation/conformance testing
    /// - When partial results are worse than no result
    /// - Quality assurance pipelines
    Strict,

    /// Match mozjpeg/libjpeg-turbo error handling behavior (default).
    ///
    /// Recovers from data errors (like mozjpeg's WARNMS):
    /// - Truncated scan data (fills remaining with zeros)
    /// - Missing padding blocks (speculative decode, zero fill)
    /// - DNL marker conflicts with SOF height (ignored)
    /// - End-of-scan fill bits that don't form valid Huffman codes
    /// - Missing DHT markers (falls back to ITU-T T.81 K.3 standard tables)
    /// - Zero quantization values (clamped to 1, matching libjpeg-turbo)
    ///
    /// Errors on structural violations (like mozjpeg's ERREXIT):
    /// - Bad DQT/DHT table structure
    /// - Bad component ID in SOS
    ///
    /// Use for:
    /// - General image processing
    /// - Production pipelines expecting mozjpeg-compatible behavior
    /// - MJPEG streams (which often omit DHT markers)
    #[default]
    Balanced,

    /// Recover from all errors when possible.
    ///
    /// Goes beyond mozjpeg's error handling with additional recovery:
    /// - AC coefficient index overflow (treated as end-of-block)
    /// - Invalid Huffman codes mid-scan (treated as end-of-block)
    ///
    /// Use for:
    /// - Corrupt file recovery
    /// - Forensic analysis of damaged files
    Lenient,

    /// Maximum compatibility: accept anything libjpeg-turbo accepts.
    ///
    /// Includes all Lenient recovery, plus:
    /// - Malformed segment lengths (skipped)
    /// - Restart marker sequence mismatches (resynced)
    ///
    /// Use for:
    /// - Processing images from unknown/untrusted sources
    /// - Web crawlers and image scrapers
    /// - Maximum libjpeg-turbo compatibility
    Permissive,
}

impl Strictness {
    /// Strict mode: every recoverable data error is fatal.
    #[inline]
    pub(crate) fn is_strict(self) -> bool {
        self == Self::Strict
    }

    /// Recover from data errors instead of failing — truncated scan data
    /// (zero fill), DNL/SOF height conflicts, missing DHT (K.3 fallback),
    /// zero quant values (clamp to 1). All levels except Strict.
    #[inline]
    pub(crate) fn recovers_data_errors(self) -> bool {
        self != Self::Strict
    }

    /// Lenient and Permissive: enable the entropy decoder's lenient
    /// recovery and warn (rather than error) on bad restart counts.
    #[inline]
    pub(crate) fn lenient_entropy_recovery(self) -> bool {
        matches!(self, Self::Lenient | Self::Permissive)
    }

    /// Permissive only: skip malformed header segments, resync
    /// out-of-sequence restart markers, clamp bad Huffman table indices.
    #[inline]
    pub(crate) fn is_permissive(self) -> bool {
        self == Self::Permissive
    }
}

/// Issues discovered during JPEG decoding.
///
/// In [`Strictness::Strict`] mode, any issue triggers an immediate error
/// (the variant is embedded in the error message for programmatic matching).
///
/// In [`Strictness::Balanced`] and [`Strictness::Lenient`] modes, issues are
/// collected as warnings and accessible via [`DecodeResult::warnings()`].
///
/// This allows the same enum to serve as both warning data and error context.
///
/// # Example
///
/// ```rust,ignore
/// use zenjpeg::decoder::{Decoder, DecodeWarning};
///
/// let result = Decoder::new().decode(&data, enough::Unstoppable)?;
/// for warning in result.warnings() {
///     match warning {
///         DecodeWarning::MissingHuffmanTables => eprintln!("MJPEG: used standard tables"),
///         DecodeWarning::TruncatedScan { .. } => eprintln!("Scan data was truncated"),
///         _ => {}
///     }
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
// New variants may be added in minor releases as decoder hardening expands.
#[non_exhaustive]
pub enum DecodeWarning {
    /// No DHT markers found; standard Huffman tables (ITU-T T.81 K.3) were used.
    ///
    /// Common in MJPEG/AVI1 frames which omit DHT to save space.
    /// mozjpeg handles this via `std_huff_tables()` in `jinit_huff_decoder()`.
    MissingHuffmanTables,

    /// Scan data was truncated mid-scan; remaining blocks filled with zeros.
    ///
    /// The image may have partial content. `blocks_decoded` and `blocks_expected`
    /// indicate how much data was recovered. Both are always real counts — a
    /// truncation with no partial scan to describe reports
    /// [`TruncatedBetweenScans`](Self::TruncatedBetweenScans) instead.
    TruncatedScan {
        /// Number of MCU blocks successfully decoded before truncation.
        blocks_decoded: u32,
        /// Total number of MCU blocks expected for this scan.
        blocks_expected: u32,
    },

    /// The stream ended between scans — after a complete scan, before the
    /// next one's entropy data: at a marker boundary (a missing EOI, a file
    /// cut between scans) or inside a table / metadata segment (DHT, DQT,
    /// DRI, APPn, COM) that precedes the next scan.
    ///
    /// Every scan that was started also finished, so unlike
    /// [`TruncatedScan`](Self::TruncatedScan) there is no partially-decoded scan
    /// to report block counts for. For a baseline JPEG the image is complete; for
    /// a progressive one it is decoded to `scans_decoded` scans of refinement,
    /// which is a valid (if lower-quality) image.
    TruncatedBetweenScans {
        /// Number of scans fully decoded before the stream ended.
        scans_decoded: u32,
    },

    /// Padding blocks beyond image boundary couldn't be decoded; filled with zeros.
    ///
    /// When the image dimensions aren't MCU-aligned, padding blocks are needed.
    /// If the entropy data doesn't contain valid padding, zeros are used.
    PaddingBlockError,

    /// DNL marker height conflicts with SOF header height; DNL value ignored.
    ///
    /// Per ITU-T T.81, DNL is only valid when SOF height is 0. mozjpeg ignores
    /// DNL entirely (skip_variable).
    DnlHeightConflict {
        /// Height from the SOF marker.
        sof_height: u32,
        /// Height from the DNL marker (ignored).
        dnl_height: u32,
    },

    /// Progressive scan data was truncated; remaining coefficients filled with zeros.
    TruncatedProgressiveScan,

    /// AC coefficient index exceeded block bounds; treated as end-of-block.
    ///
    /// Indicates malformed run-length data where the run + position would
    /// exceed the 64-coefficient block. Tolerated (with this warning) under
    /// `Balanced`, `Lenient` and `Permissive` on every decode path — the
    /// value bits are consumed and the block ends, as libjpeg-turbo does —
    /// and rejected under `Strict`.
    AcIndexOverflow,

    /// Invalid Huffman code encountered; treated as end-of-block.
    ///
    /// Only recovered in Lenient mode. Indicates corrupted entropy data
    /// where a bit sequence doesn't match any valid Huffman code.
    InvalidHuffmanCode,

    /// Zero quantization value clamped to 1.
    ///
    /// Only recovered in Permissive mode. Zero values are invalid per spec
    /// (division by zero during dequantization).
    ZeroQuantValue {
        /// Which quantization table contained the zero value.
        table_idx: u8,
    },

    /// Malformed segment with invalid length was skipped.
    ///
    /// Only recovered in Permissive mode. Segments must have length >= 2.
    MalformedSegmentSkipped,

    /// Restart marker sequence mismatch was resynced.
    ///
    /// Recovered in Balanced, Lenient, and Permissive modes. The decoder
    /// accepted a wrong RST number or forward-scanned to find the next
    /// valid RST marker and continued decoding.
    RestartMarkerResync {
        /// Number of RST marker resyncs during this scan.
        count: u32,
    },

    /// Extraneous bytes between markers were skipped.
    ///
    /// Non-0xFF bytes found where a marker was expected. These indicate
    /// file corruption or non-standard padding. In Strict mode this is
    /// an error; in Balanced/Lenient mode the bytes are skipped with a warning.
    ExtraneousBytesSkipped {
        /// Number of non-0xFF bytes skipped before a valid marker was found.
        count: u32,
    },

    /// Arithmetic coding overflow (bad code) recovered.
    ///
    /// Matches libjpeg-turbo's `JWRN_ARITH_BAD_CODE` warning. The arithmetic
    /// decoder encountered a spectral overflow (AC coefficient index exceeded
    /// spectral selection range) or magnitude overflow (decoded magnitude
    /// exceeded valid range). Remaining coefficients in the affected block
    /// are left as-is and subsequent blocks return immediately (end-of-scan).
    ///
    /// Recovered in Balanced, Lenient, and Permissive modes.
    ArithmeticBadCode,

    /// An interleaved scan's MCU has more than the 10 blocks ITU-T T.81
    /// allows (B.2.3: the sum of `H × V` over the scan's components is at
    /// most 10).
    ///
    /// Rejected under `Strict`, as libjpeg-turbo and jpegli reject it under
    /// every setting; decoded normally under `Balanced`, `Lenient` and
    /// `Permissive`. A scan holding a single component is not limited.
    InterleavedMcuTooLarge {
        /// Blocks in one MCU of the offending scan.
        blocks_per_mcu: u32,
    },
}

impl core::fmt::Display for DecodeWarning {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::MissingHuffmanTables => {
                write!(f, "missing DHT markers; standard Huffman tables used")
            }
            Self::TruncatedScan {
                blocks_decoded,
                blocks_expected,
            } => write!(
                f,
                "scan truncated at block {}/{}; remaining filled with zeros",
                blocks_decoded, blocks_expected
            ),
            Self::TruncatedBetweenScans { scans_decoded } => write!(
                f,
                "stream ended after {} complete scan(s); no EOI",
                scans_decoded
            ),
            Self::PaddingBlockError => {
                write!(f, "padding block decode failed; filled with zeros")
            }
            Self::DnlHeightConflict {
                sof_height,
                dnl_height,
            } => write!(
                f,
                "DNL height {} conflicts with SOF height {}; DNL ignored",
                dnl_height, sof_height
            ),
            Self::TruncatedProgressiveScan => {
                write!(
                    f,
                    "progressive scan truncated; remaining coefficients are zero"
                )
            }
            Self::AcIndexOverflow => {
                write!(f, "AC index overflow; treated as end-of-block")
            }
            Self::InvalidHuffmanCode => {
                write!(f, "invalid Huffman code; treated as end-of-block")
            }
            Self::ZeroQuantValue { table_idx } => {
                write!(
                    f,
                    "zero quantization value in table {}; clamped to 1",
                    table_idx
                )
            }
            Self::MalformedSegmentSkipped => {
                write!(f, "malformed segment with invalid length; skipped")
            }
            Self::RestartMarkerResync { count } => {
                write!(f, "{} restart marker resync(s) during scan", count)
            }
            Self::ExtraneousBytesSkipped { count } => {
                write!(f, "{} extraneous byte(s) skipped between markers", count)
            }
            Self::ArithmeticBadCode => {
                write!(
                    f,
                    "arithmetic coding overflow (bad code); treated as end-of-scan"
                )
            }
            Self::InterleavedMcuTooLarge { blocks_per_mcu } => write!(
                f,
                "interleaved scan has {} blocks per MCU; T.81 allows at most 10",
                blocks_per_mcu
            ),
        }
    }
}

// ============================================================================
// OutputTarget — pixel format + transfer function + precision
// ============================================================================

/// Controls the output pixel format, precision, and transfer function.
///
/// This determines the IDCT variant used, whether the output is u8 or f32,
/// and whether sRGB linearization is applied.
///
/// # Variants
///
/// For 8-bit DCT images, collected float output uses a floating-point IDCT.
/// The Precise variants additionally apply Laplacian bias to full-resolution
/// components, except XYB. Linear targets convert sRGB to linear light after
/// reconstruction. Native-depth integer reconstruction has separate limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum OutputTarget {
    /// u8 sRGB output with clamped integer IDCT. Fastest path. Default.
    ///
    /// Values are clamped to \[0, 255\]. This is the standard decode path
    /// matching libjpeg-turbo / zune-jpeg behavior.
    #[default]
    Srgb8,

    /// Integer samples in the JPEG frame's native range (0–4095 for 12-bit).
    /// RGB retains the source primaries and transfer function; no range expansion.
    Native16,

    /// Gamma-encoded sRGB from the f32 IDCT, without Laplacian bias.
    /// Samples may extend outside the nominal range of 0 to 1.
    SrgbF32,

    /// Linear-light RGB from the f32 IDCT, without Laplacian bias.
    LinearF32,

    /// f32 sRGB output with Laplacian dequantization biases (Price & Rabbani 2000).
    ///
    /// Uses f32 IDCT with per-coefficient biases computed from DCT statistics.
    /// Bias estimates update every four MCU rows. Their benefit depends on the image.
    SrgbF32Precise,

    /// f32 linear light output with Laplacian dequantization biases.
    ///
    /// Combines the quality benefits of `SrgbF32Precise` with linear-light output.
    LinearF32Precise,
}

impl OutputTarget {
    /// Returns `true` if output is f32.
    #[inline]
    #[must_use]
    pub fn is_f32(self) -> bool {
        !matches!(self, Self::Srgb8 | Self::Native16)
    }

    /// Returns `true` if output is in linear light.
    #[inline]
    #[must_use]
    pub fn is_linear(self) -> bool {
        matches!(self, Self::LinearF32 | Self::LinearF32Precise)
    }

    /// Returns `true` if using Laplacian dequantization biases.
    #[inline]
    #[must_use]
    pub fn is_precise(self) -> bool {
        matches!(self, Self::SrgbF32Precise | Self::LinearF32Precise)
    }

    /// Returns `true` if the IDCT should skip [0, 255] clamping.
    #[inline]
    pub(crate) fn needs_unclamped_idct(self) -> bool {
        // f32 output benefits from unclamped IDCT to preserve ringing precision.
        // Precise variants use f32 IDCT entirely (not integer), so this is only
        // relevant for SrgbF32 and LinearF32.
        matches!(self, Self::SrgbF32 | Self::LinearF32)
    }

    /// Returns `true` if this target uses dequant biases (same as `is_precise`).
    #[inline]
    pub(crate) fn uses_dequant_bias(self) -> bool {
        self.is_precise()
    }
}

// ============================================================================
// GainMapHandling — UltraHDR gain map control
// ============================================================================

/// Controls how UltraHDR gain maps are handled during decoding.
///
/// Regular JPEGs without gain maps are unaffected by this setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum GainMapHandling {
    /// Ignore any gain map data. Default.
    #[default]
    Discard,

    /// Preserve the raw gain map JPEG bytes and parsed XMP metadata.
    ///
    /// The gain map JPEG is extracted but not decoded to pixels.
    /// Use this when you need to re-embed or forward the gain map.
    PreserveRaw,

    /// Decode the gain map to pixel data in addition to preserving raw bytes.
    ///
    /// This is the most expensive option — it decodes both the base image
    /// and the gain map JPEG.
    Decode,
}

/// Decoded gain map from an UltraHDR image.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GainMapResult {
    /// Raw gain map JPEG bytes.
    pub(crate) jpeg: Vec<u8>,
    /// Decoded gain map pixels (RGB u8). Only present if [`GainMapHandling::Decode`].
    pub(crate) pixels: Option<Vec<u8>>,
    /// Gain map width in pixels.
    pub(crate) width: u32,
    /// Gain map height in pixels.
    pub(crate) height: u32,
}

impl GainMapResult {
    /// Raw gain map JPEG bytes.
    #[must_use]
    pub fn jpeg(&self) -> &[u8] {
        &self.jpeg
    }

    /// Consume and return the raw gain map JPEG bytes.
    #[must_use]
    pub fn into_jpeg(self) -> Vec<u8> {
        self.jpeg
    }

    /// Decoded gain map pixels (RGB u8), when decoded via [`GainMapHandling::Decode`].
    #[must_use]
    pub fn pixels(&self) -> Option<&[u8]> {
        self.pixels.as_deref()
    }

    /// Consume and return the decoded gain map pixels (RGB u8), if present.
    #[must_use]
    pub fn into_pixels(self) -> Option<Vec<u8>> {
        self.pixels
    }

    /// Gain map width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Gain map height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }
}

// ============================================================================
// CropRegion — crop-on-decode
// ============================================================================

/// A region to crop during decoding.
///
/// When set on [`DecodeConfig`], the decoder will skip IDCT/upsampling for
/// MCU rows outside the crop region, significantly reducing decode cost for
/// small crops of large images.
///
/// Entropy decoding still runs for the full image (the DC predictor chain
/// requires it), but IDCT — the heavier operation — is skipped for rows
/// outside the crop.
///
/// Coordinates are in output space (after any `auto_orient` or `transform`).
///
/// # Example
///
/// ```rust,ignore
/// use zenjpeg::decoder::{Decoder, CropRegion};
///
/// // Crop a 100x100 region starting at (50, 50)
/// let result = Decoder::new()
///     .crop(CropRegion::pixels(50, 50, 100, 100))
///     .decode(&jpeg_data, enough::Unstoppable)?;
/// assert_eq!(result.width(), 100);
/// assert_eq!(result.height(), 100);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum CropRegion {
    /// Crop specified in pixel coordinates.
    Pixels {
        /// X offset of the crop region (left edge).
        x: u32,
        /// Y offset of the crop region (top edge).
        y: u32,
        /// Width of the crop region.
        width: u32,
        /// Height of the crop region.
        height: u32,
    },
    /// Crop specified as fractions of image dimensions (0.0–1.0).
    Percent {
        /// X offset as a fraction of image width.
        x: f32,
        /// Y offset as a fraction of image height.
        y: f32,
        /// Width as a fraction of image width.
        width: f32,
        /// Height as a fraction of image height.
        height: f32,
    },
}

impl CropRegion {
    /// Create a pixel-coordinate crop region.
    #[must_use]
    pub fn pixels(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self::Pixels {
            x,
            y,
            width,
            height,
        }
    }

    /// Create a percentage-based crop region (values in 0.0–1.0).
    #[must_use]
    pub fn percent(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self::Percent {
            x,
            y,
            width,
            height,
        }
    }

    /// Resolve to absolute pixel coordinates given image dimensions.
    pub(crate) fn resolve(
        self,
        img_w: u32,
        img_h: u32,
        mcu_height: usize,
    ) -> crate::error::Result<ResolvedCrop> {
        let (x, y, w, h) = match self {
            CropRegion::Pixels {
                x,
                y,
                width,
                height,
            } => (x, y, width, height),
            CropRegion::Percent {
                x,
                y,
                width,
                height,
            } => {
                if !(0.0..=1.0).contains(&x)
                    || !(0.0..=1.0).contains(&y)
                    || !(0.0..=1.0).contains(&width)
                    || !(0.0..=1.0).contains(&height)
                {
                    return Err(crate::error::Error::invalid_jpeg_data(
                        "crop percentages must be in 0.0..=1.0",
                    ));
                }
                let px = (x * img_w as f32).round() as u32;
                let py = (y * img_h as f32).round() as u32;
                let pw = (width * img_w as f32).round() as u32;
                let ph = (height * img_h as f32).round() as u32;
                (px, py, pw, ph)
            }
        };

        if w == 0 || h == 0 {
            return Err(crate::error::Error::invalid_jpeg_data(
                "crop region must have non-zero width and height",
            ));
        }
        if x.saturating_add(w) > img_w || y.saturating_add(h) > img_h {
            return Err(crate::error::Error::invalid_jpeg_data(
                "crop region extends beyond image bounds",
            ));
        }

        let crop_end_y = (y + h) as usize;
        let mcu_row_start = y as usize / mcu_height;
        let mcu_row_end = (crop_end_y + mcu_height - 1) / mcu_height;

        Ok(ResolvedCrop {
            x,
            y,
            width: w,
            height: h,
            mcu_row_start,
            mcu_row_end,
        })
    }
}

/// Resolved crop region with precomputed MCU row range.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResolvedCrop {
    /// X offset in pixels.
    pub x: u32,
    /// Y offset in pixels.
    pub y: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// First MCU row overlapping the crop (inclusive).
    pub mcu_row_start: usize,
    /// First MCU row past the crop (exclusive).
    pub mcu_row_end: usize,
}

// ============================================================================
// Decoder — replaces the old Decoder struct
// ============================================================================

/// JPEG decode configuration.
///
/// This is the main entry point for decoding. Create a `DecodeConfig`, configure
/// it with builder methods, then call [`decode()`](DecodeConfig::decode) or
/// [`scanline_reader()`](DecodeConfig::scanline_reader).
///
/// # Example
///
/// ```rust,ignore
/// use zenjpeg::decoder::Decoder;
///
/// // Default (u8 sRGB, fastest)
/// let result = Decoder::new().decode(&jpeg_data, enough::Unstoppable)?;
/// let pixels: &[u8] = result.pixels_u8().unwrap();
///
/// // f32 sRGB with unclamped IDCT
/// let result = Decoder::new()
///     .with_output(zenjpeg::decoder::Output::Pixels { format: None, target: zenjpeg::decoder::OutputTarget::SrgbF32 })
///     .decode(&jpeg_data, enough::Unstoppable)?;
/// let pixels: &[f32] = result.pixels_f32().unwrap();
/// ```
#[derive(Clone)]
#[must_use]
pub struct DecodeConfig {
    /// Output pixel format (None = use source format)
    pub(crate) output_format: Option<crate::types::PixelFormat>,
    /// Output target controlling precision, transfer function, and IDCT variant.
    pub(crate) output_target: OutputTarget,
    /// How to handle UltraHDR gain maps.
    pub(crate) gain_map: GainMapHandling,
    /// Chroma upsampling method for subsampled images
    pub(crate) chroma_upsampling: ChromaUpsampling,
    /// Maximum pixels allowed (for DoS protection).
    /// Default is 120 megapixels (admits common ~108 MP camera photos). Set to 0 for unlimited.
    /// Use `max_pixels()` method to set.
    pub(crate) max_pixels: u64,
    /// Maximum total memory for allocations (for DoS protection).
    /// Default is 512 MB. Set to 0 for unlimited.
    /// Use `max_memory()` method to set.
    pub(crate) max_memory: u64,
    /// What metadata and secondary images to preserve during decode.
    pub(crate) preserve: PreserveConfig,
    /// How to handle recoverable errors (truncation, minor spec violations).
    /// Default is [`Strictness::Balanced`].
    pub(crate) strictness: Strictness,
    /// Whether to automatically correct EXIF orientation during decode.
    ///
    /// When enabled, the decoder reads the EXIF orientation tag and applies
    /// the corresponding transform in DCT-coefficient space before IDCT.
    /// The output pixels will have correct visual orientation.
    ///
    /// Default: `false`.
    pub(crate) auto_orient: bool,
    /// Explicit lossless transform to apply during decode.
    ///
    /// Applied in DCT-coefficient space before IDCT, so there is no
    /// quality loss from the transform itself. When combined with
    /// `auto_orient`, the EXIF correction is applied first, then this
    /// transform.
    ///
    /// Default: `None`.
    pub(crate) decode_transform: Option<LosslessTransform>,
    /// Crop region to decode (skip IDCT for MCU rows outside the crop).
    pub(crate) crop_region: Option<CropRegion>,
    /// Thread control for parallel decode paths.
    /// 0 = auto (default, uses rayon global pool), 1 = force sequential.
    pub(crate) num_threads: usize,
    /// How restart segments are mapped to rayon tasks during parallel decode.
    pub(crate) parallel_strategy: ParallelStrategy,
    /// Integer IDCT algorithm override.
    ///
    /// When `None` (default), `IdctMethod::Libjpeg` is used for colour frames
    /// and 1-component grayscale frames (which always use `Libjpeg` at the
    /// parser level, `#154`). Set to `IdctMethod::Jpegli` for the 12-bit
    /// fixed-point IDCT on colour frames.
    pub(crate) idct_method: Option<IdctMethod>,
    /// Post-decode deblocking mode.
    ///
    /// Default: [`DeblockMode::Off`]. When set to a non-Off mode, forces
    /// coefficient decode path (no streaming) since deblocking needs access
    /// to quantization tables and/or raw DCT coefficients.
    pub(crate) deblock_mode: DeblockMode,

    /// Caller preference for allocation fallibility, applied per call site.
    ///
    /// Internal carrier (`pub(crate)`): the zencodec decode path sets it from
    /// [`ResourceLimits::prefer_fallible_allocations`](zencodec::ResourceLimits::prefer_fallible_allocations)
    /// in `codec::build_decode_config`; the direct [`DecodeConfig`] API leaves
    /// it [`CodecDefault`](zencodec::resources::AllocPreference::CodecDefault), so each
    /// decode allocation site keeps its own default (big untrusted output /
    /// coefficient buffers fallible, small bounded MCU scratch infallible).
    /// See [`crate::foundation::alloc`].
    pub(crate) alloc_pref: zencodec::resources::AllocPreference,

    pub(super) output: Option<super::Output>,
    pub(crate) rows: super::Rows,
    pub(super) row_layout: Option<zenpixels::SampleLayout>,
    #[cfg(feature = "fast-restoration")]
    pub(crate) restoration: Option<crate::restoration::Restoration>,
}

impl core::fmt::Debug for DecodeConfig {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut s = f.debug_struct("DecodeConfig");
        s.field("output_format", &self.output_format)
            .field("output_target", &self.output_target)
            .field("gain_map", &self.gain_map)
            .field("chroma_upsampling", &self.chroma_upsampling)
            .field("max_pixels", &self.max_pixels)
            .field("max_memory", &self.max_memory)
            .field("preserve", &self.preserve)
            .field("strictness", &self.strictness)
            .field("auto_orient", &self.auto_orient)
            .field("decode_transform", &self.decode_transform)
            .field("crop_region", &self.crop_region)
            .field("num_threads", &self.num_threads)
            .field("parallel_strategy", &self.parallel_strategy)
            .field("idct_method", &self.idct_method)
            .field("deblock_mode", &self.deblock_mode)
            .field("alloc_pref", &self.alloc_pref)
            .field("output", &self.output);
        #[cfg(feature = "fast-restoration")]
        s.field("restoration", &self.restoration);
        s.finish()
    }
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            output_format: None,
            output_target: OutputTarget::default(),
            gain_map: GainMapHandling::default(),
            chroma_upsampling: ChromaUpsampling::default(),
            max_pixels: DEFAULT_MAX_PIXELS,
            max_memory: DEFAULT_MAX_MEMORY,
            preserve: PreserveConfig::default(),
            strictness: Strictness::default(),
            auto_orient: true,
            decode_transform: None,
            crop_region: None,
            num_threads: 0,
            parallel_strategy: ParallelStrategy::default(),
            idct_method: None,
            deblock_mode: DeblockMode::default(),
            alloc_pref: zencodec::resources::AllocPreference::CodecDefault,
            output: None,
            rows: super::Rows::Rgb8,
            row_layout: None,
            #[cfg(feature = "fast-restoration")]
            restoration: None,
        }
    }
}

// ============================================================================
// DecodedPixels — type-safe pixel access
// ============================================================================

/// Borrowed pixel data from a [`DecodeResult`], with format encoded in the variant.
///
/// Returned by [`DecodeResult::pixels()`]. Eliminates the need to call
/// `pixels_u8()` / `pixels_f32()` and handle `Option` when you don't know
/// the output target at compile time.
///
/// ```rust,ignore
/// use zenjpeg::decoder::DecodedPixels;
///
/// let result = decoder.decode(&jpeg_data, Unstoppable)?;
/// match result.pixels() {
///     DecodedPixels::U8(data) => process_u8(data),
///     DecodedPixels::U16(data) => process_u16(data),
///     DecodedPixels::F32(data) => process_f32(data),
///     _ => {}
/// }
/// ```
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum DecodedPixels<'a> {
    /// 8-bit pixel data (from [`OutputTarget::Srgb8`]).
    U8(&'a [u8]),
    /// Native-range integer samples.
    U16(&'a [u16]),
    /// 32-bit float pixel data (from [`OutputTarget::SrgbF32`], [`OutputTarget::LinearF32`], etc.).
    F32(&'a [f32]),
}

/// Owned pixel data from a [`DecodeResult`], with format encoded in the variant.
///
/// Returned by [`DecodeResult::into_pixels()`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum OwnedDecodedPixels {
    /// 8-bit pixel data.
    U8(Vec<u8>),
    /// Native-range integer samples.
    U16(Vec<u16>),
    /// 32-bit float pixel data.
    F32(Vec<f32>),
}

// ============================================================================
// DecodeResult — unified output type
// ============================================================================

/// Unified decode result for every [`OutputTarget`].
///
/// Contains decoded pixel data in u8, native-range u16, or f32 format depending
/// on the [`OutputTarget`]. Use [`Self::pixels`] for a typed view, or the
/// corresponding [`Self::pixels_u8`], [`Self::pixels_u16`] or [`Self::pixels_f32`].
#[derive(Clone)]
#[non_exhaustive]
pub struct DecodeResult {
    /// Image width in pixels.
    pub(crate) width: u32,
    /// Image height in pixels.
    pub(crate) height: u32,
    /// Pixel format of the decoded data.
    pub(crate) format: crate::types::PixelFormat,
    output_target: OutputTarget,
    pixels_u8: Option<Vec<u8>>,
    pub(super) pixels_f32: Option<Vec<f32>>,
    pixels_u16: Option<Vec<u16>>,
    sample_precision: u8,
    /// Gain map from UltraHDR images. `None` for regular JPEGs or Discard mode.
    pub(crate) gain_map: Option<GainMapResult>,
    pub(crate) extras: Option<DecodedExtras>,
    pub(crate) warnings: Vec<DecodeWarning>,
    #[cfg(feature = "fast-restoration")]
    pub(crate) restoration: Option<crate::restoration::Summary>,
    #[cfg(feature = "smart-restoration")]
    pub(crate) analysis_offers: Vec<crate::restoration::WindowOffer>,
}

impl core::fmt::Debug for DecodeResult {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let mut s = f.debug_struct("DecodeResult");
        s.field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
            .field("output_target", &self.output_target)
            .field("pixels_u8_len", &self.pixels_u8.as_ref().map(|v| v.len()))
            .field("pixels_f32_len", &self.pixels_f32.as_ref().map(|v| v.len()))
            .field("has_gain_map", &self.gain_map.is_some())
            .field("has_extras", &self.extras.is_some());
        #[cfg(feature = "fast-restoration")]
        s.field("has_restoration", &self.restoration.is_some());
        #[cfg(feature = "smart-restoration")]
        s.field("analysis_offers_len", &self.analysis_offers.len());
        s.finish()
    }
}

impl DecodeResult {
    /// Create a new u8 result.
    pub(crate) fn new_u8(
        width: u32,
        height: u32,
        format: crate::types::PixelFormat,
        output_target: OutputTarget,
        pixels: Vec<u8>,
        extras: Option<DecodedExtras>,
        warnings: Vec<DecodeWarning>,
    ) -> Self {
        Self {
            width,
            height,
            format,
            output_target,
            pixels_u8: Some(pixels),
            pixels_f32: None,
            pixels_u16: None,
            sample_precision: 8,
            gain_map: None,
            extras,
            warnings,
            #[cfg(feature = "fast-restoration")]
            restoration: None,
            #[cfg(feature = "smart-restoration")]
            analysis_offers: Vec::new(),
        }
    }

    /// Create a new f32 result.
    pub(crate) fn new_f32(
        width: u32,
        height: u32,
        format: crate::types::PixelFormat,
        output_target: OutputTarget,
        pixels: Vec<f32>,
        extras: Option<DecodedExtras>,
        warnings: Vec<DecodeWarning>,
    ) -> Self {
        Self {
            width,
            height,
            format,
            output_target,
            pixels_u8: None,
            pixels_f32: Some(pixels),
            pixels_u16: None,
            sample_precision: 8,
            gain_map: None,
            extras,
            warnings,
            #[cfg(feature = "fast-restoration")]
            restoration: None,
            #[cfg(feature = "smart-restoration")]
            analysis_offers: Vec::new(),
        }
    }

    /// Samples in the JPEG frame's native integer range, with the layout in `format`.
    pub fn pixels_u16(&self) -> Option<&[u16]> {
        self.pixels_u16.as_deref()
    }

    /// Sample precision declared by the source JPEG frame.
    pub fn sample_precision(&self) -> u8 {
        self.sample_precision
    }

    pub(crate) fn set_sample_precision(&mut self, precision: u8) {
        self.sample_precision = precision;
    }

    pub(crate) fn new_u16(
        width: u32,
        height: u32,
        format: crate::types::PixelFormat,
        precision: u8,
        pixels: Vec<u16>,
        extras: Option<DecodedExtras>,
        warnings: Vec<DecodeWarning>,
    ) -> Self {
        let mut result = Self::new_u8(
            width,
            height,
            format,
            OutputTarget::Native16,
            Vec::new(),
            extras,
            warnings,
        );
        result.pixels_u8 = None;
        result.pixels_u16 = Some(pixels);
        result.sample_precision = precision;
        result
    }

    /// Set the gain map result.
    pub(crate) fn set_gain_map(&mut self, gain_map: Option<GainMapResult>) {
        self.gain_map = gain_map;
    }

    /// Apply an orientation transform to the decoded pixels in place.
    ///
    /// Pure pixel permutation (no resampling, no precision loss) on whichever
    /// buffer is present (u8 or f32), swapping `width`/`height` for
    /// dimension-swapping transforms. Used by the pixel-domain orientation
    /// fallback for images where the DCT-domain transform is not exact
    /// (subsampled chroma with non-MCU-aligned dimensions, issue #149).
    pub(crate) fn apply_pixel_transform(&mut self, transform: LosslessTransform) {
        if transform == LosslessTransform::None {
            return;
        }
        let w = self.width as usize;
        let h = self.height as usize;
        if let Some(px) = self.pixels_u8.take() {
            // Interleaved u8: stride unit is bytes_per_pixel (4 for Bgrx).
            let ch = self.format.bytes_per_pixel();
            self.pixels_u8 = Some(permute_interleaved(&px, w, h, ch, transform));
        }
        if let Some(px) = self.pixels_f32.take() {
            // f32 buffers are packed with one element per channel.
            let ch = self.format.stored_channels();
            self.pixels_f32 = Some(permute_interleaved(&px, w, h, ch, transform));
        }
        if let Some(px) = self.pixels_u16.take() {
            self.pixels_u16 = Some(permute_interleaved(
                &px,
                w,
                h,
                self.format.stored_channels(),
                transform,
            ));
        }
        if transform.swaps_dimensions() {
            core::mem::swap(&mut self.width, &mut self.height);
        }
    }

    /// Crop the decoded pixels in place to the given rectangle.
    ///
    /// Coordinates are in the current (post-transform) output space and must
    /// be fully inside the image.
    pub(crate) fn crop_in_place(&mut self, x: u32, y: u32, new_w: u32, new_h: u32) {
        let w = self.width as usize;
        let (x, y) = (x as usize, y as usize);
        let (new_w, new_h) = (new_w as usize, new_h as usize);
        if let Some(px) = self.pixels_u8.take() {
            let ch = self.format.bytes_per_pixel();
            self.pixels_u8 = Some(crop_interleaved(&px, w, x, y, new_w, new_h, ch));
        }
        if let Some(px) = self.pixels_f32.take() {
            let ch = self.format.stored_channels();
            self.pixels_f32 = Some(crop_interleaved(&px, w, x, y, new_w, new_h, ch));
        }
        if let Some(px) = self.pixels_u16.take() {
            self.pixels_u16 = Some(crop_interleaved(
                &px,
                w,
                x,
                y,
                new_w,
                new_h,
                self.format.stored_channels(),
            ));
        }
        self.width = new_w as u32;
        self.height = new_h as u32;
    }

    /// Image width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Image height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Image dimensions as (width, height).
    #[must_use]
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Pixel format of the decoded data.
    #[must_use]
    pub fn format(&self) -> crate::types::PixelFormat {
        self.format
    }

    /// The output target that was used for decoding.
    #[must_use]
    pub fn output_target(&self) -> OutputTarget {
        self.output_target
    }

    /// Returns u8 pixel data, or `None` if output target is f32.
    #[must_use]
    pub fn pixels_u8(&self) -> Option<&[u8]> {
        self.pixels_u8.as_deref()
    }

    /// Returns f32 pixel data, or `None` if output target is u8.
    #[must_use]
    pub fn pixels_f32(&self) -> Option<&[f32]> {
        self.pixels_f32.as_deref()
    }

    /// Takes ownership of u8 pixel data.
    #[must_use]
    pub fn into_pixels_u8(self) -> Option<Vec<u8>> {
        self.pixels_u8
    }

    /// Takes ownership of native-range u16 pixel data (from [`OutputTarget::Native16`]).
    #[must_use]
    pub fn into_pixels_u16(self) -> Option<Vec<u16>> {
        self.pixels_u16
    }

    /// Takes ownership of f32 pixel data.
    #[must_use]
    pub fn into_pixels_f32(self) -> Option<Vec<f32>> {
        self.pixels_f32
    }

    /// Returns the decoded pixel data as a [`DecodedPixels`] enum.
    ///
    /// This is the preferred way to access pixels when you don't know the
    /// output target at compile time. The variant tells you whether the data
    /// is `U8`, native-range `U16` (check [`Self::sample_precision()`]), or `F32`.
    ///
    /// # Panics
    ///
    /// Panics if the result contains no pixel data (should not happen for
    /// successful decodes).
    #[must_use]
    pub fn pixels(&self) -> DecodedPixels<'_> {
        if let Some(ref data) = self.pixels_u8 {
            DecodedPixels::U8(data)
        } else if let Some(ref data) = self.pixels_f32 {
            DecodedPixels::F32(data)
        } else if let Some(ref data) = self.pixels_u16 {
            DecodedPixels::U16(data)
        } else {
            panic!("DecodeResult contains no pixel data")
        }
    }

    /// Takes ownership of the decoded pixel data as an `OwnedDecodedPixels` enum.
    ///
    /// # Panics
    ///
    /// Panics if the result contains no pixel data.
    #[must_use]
    pub fn into_pixels(self) -> OwnedDecodedPixels {
        if let Some(data) = self.pixels_u8 {
            OwnedDecodedPixels::U8(data)
        } else if let Some(data) = self.pixels_f32 {
            OwnedDecodedPixels::F32(data)
        } else if let Some(data) = self.pixels_u16 {
            OwnedDecodedPixels::U16(data)
        } else {
            panic!("DecodeResult contains no pixel data")
        }
    }

    /// Number of bytes per pixel for this image's format (u8 path).
    #[must_use]
    pub fn bytes_per_pixel(&self) -> usize {
        self.format.bytes_per_pixel()
    }

    /// Stride (elements per row) of the image.
    ///
    /// For u8: bytes per row. For u16/f32: samples per row.
    #[must_use]
    pub fn stride(&self) -> usize {
        self.width as usize * self.format.stored_channels()
    }

    /// Access preserved extras (metadata and secondary images).
    #[must_use]
    pub fn extras(&self) -> Option<&DecodedExtras> {
        self.extras.as_ref()
    }

    /// Take ownership of preserved extras.
    #[must_use]
    pub fn take_extras(&mut self) -> Option<DecodedExtras> {
        self.extras.take()
    }

    /// Gain map from UltraHDR images, when preserved or decoded.
    #[must_use]
    pub fn gain_map(&self) -> Option<&GainMapResult> {
        self.gain_map.as_ref()
    }

    /// Take ownership of the decoded/preserved gain map.
    #[must_use]
    pub fn take_gain_map(&mut self) -> Option<GainMapResult> {
        self.gain_map.take()
    }

    /// Warnings collected during decode.
    #[must_use]
    pub fn warnings(&self) -> &[DecodeWarning] {
        &self.warnings
    }

    /// Returns true if any warnings were collected.
    #[must_use]
    pub fn has_warnings(&self) -> bool {
        !self.warnings.is_empty()
    }

    /// Summary from `zensr` neural artifact restoration, when enabled on the
    /// decoder for this frame.
    #[cfg(feature = "fast-restoration")]
    #[must_use]
    pub fn restoration(&self) -> Option<&crate::restoration::Summary> {
        self.restoration.as_ref()
    }

    /// `zenanalyze-api` analysis offers computed during
    /// [`Restoration::smart`](crate::restoration::Restoration::smart), retained
    /// for downstream consumers such as `zensally`, content classifiers, or
    /// encoder pickers.
    ///
    /// Offers are computed over the pre-restoration plain decoded RGB8 pixels in
    /// the coded upright JPEG frame (before any EXIF orientation transform or crop).
    /// Window `0` is always the center window (the whole image when
    /// `width <= 512 && height <= 512`). Empty when smart routing did not run or
    /// when all windows were satisfied by caller-supplied offers.
    #[cfg(feature = "smart-restoration")]
    #[must_use]
    pub fn analysis_offers(&self) -> &[crate::restoration::WindowOffer] {
        &self.analysis_offers
    }

    /// Move out any `zenanalyze-api` analysis offers computed during smart
    /// routing without cloning.
    #[cfg(feature = "smart-restoration")]
    #[must_use]
    pub fn take_analysis_offers(&mut self) -> Vec<crate::restoration::WindowOffer> {
        core::mem::take(&mut self.analysis_offers)
    }

    /// Converts f32 pixel data to 16-bit integer format.
    ///
    /// Values are scaled from 0.0-1.0 to 0-65535 and clamped.
    /// Returns `None` if the result doesn't contain f32 data.
    #[must_use]
    pub fn to_u16(&self) -> Option<Vec<u16>> {
        let data = self.pixels_f32.as_ref()?;
        let len = data.len();
        let mut result = vec![0u16; len];
        for i in 0..len {
            result[i] = (data[i] * 65535.0).round().clamp(0.0, 65535.0) as u16;
        }
        Some(result)
    }

    /// Decompose into parts: (pixels_u8, pixels_f32, width, height, format, extras).
    /// Native integer samples are normalized into the f32 slot. Use
    /// [`Self::into_pixels`] to retain native integer samples without conversion.
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (
        Option<Vec<u8>>,
        Option<Vec<f32>>,
        u32,
        u32,
        crate::types::PixelFormat,
        Option<DecodedExtras>,
    ) {
        let floats = self.pixels_f32.or_else(|| {
            self.pixels_u16.map(|samples| {
                let max = ((1u32 << self.sample_precision) - 1) as f32;
                samples.into_iter().map(|v| v as f32 / max).collect()
            })
        });
        (
            self.pixels_u8,
            floats,
            self.width,
            self.height,
            self.format,
            self.extras,
        )
    }
}

/// Apply an orientation transform to an interleaved pixel buffer.
///
/// `src` is `h` rows of `w` pixels with `ch` elements per pixel (tightly
/// packed). Returns a new buffer in the transformed geometry (dimensions
/// swap for Transpose/Rotate90/Rotate270/Transverse). Pure permutation —
/// every output pixel is copied verbatim from exactly one input pixel.
/// Permute an interleaved `w × h` buffer of `ch`-element pixels by
/// `transform`, returning the oriented buffer.
///
/// With the `zencodec` feature this delegates to
/// `zenpixels_convert::PixelSliceConvertExt::oriented_into` (#150): one permute
/// implementation for the ecosystem, cache-tiled and SIMD (`fast-transpose`:
/// AVX2 / NEON kernels for every pixel width from 1 to 16 bytes) where it
/// pays. The scalar gather [`transform_interleaved`] stays as the fallback
/// for builds without `zencodec` and for any pixel width the delegate has no
/// descriptor for; the two are held byte-identical by
/// `permute_delegation_matches_scalar_gather`.
pub(crate) fn permute_interleaved<T: Copy + bytemuck::Pod>(
    src: &[T],
    w: usize,
    h: usize,
    ch: usize,
    transform: LosslessTransform,
) -> Vec<T> {
    #[cfg(feature = "zencodec")]
    if let Some(out) = permute_via_zenpixels_convert(src, w, h, ch, transform) {
        return out;
    }
    transform_interleaved(src, w, h, ch, transform)
}

/// The `zenpixels_convert` delegate behind [`permute_interleaved`]. `None`
/// when no descriptor matches the pixel width or the delegate declines —
/// the caller then takes the scalar path. Orientation is a pure whole-pixel
/// permutation, so only the descriptor's bytes-per-pixel matters; the
/// channel semantics it carries are irrelevant.
#[cfg(feature = "zencodec")]
fn permute_via_zenpixels_convert<T: Copy + bytemuck::Pod>(
    src: &[T],
    w: usize,
    h: usize,
    ch: usize,
    transform: LosslessTransform,
) -> Option<Vec<T>> {
    use zenpixels::{PixelFormat, PixelView, PixelViewMut};
    if w == 0 || h == 0 || src.len() != w * h * ch {
        return None;
    }
    let bpp = ch * core::mem::size_of::<T>();
    let descriptor = match bpp {
        1 => PixelFormat::GRAY8_SRGB,
        3 => PixelFormat::RGB8_SRGB,
        4 => PixelFormat::RGBA8_SRGB,
        12 => PixelFormat::RGBF32_LINEAR,
        16 => PixelFormat::RGBAF32_LINEAR,
        _ => return None,
    };
    let (ow, oh) = if transform.swaps_dimensions() {
        (h, w)
    } else {
        (w, h)
    };
    let (w32, h32, ow32, oh32) = (
        u32::try_from(w).ok()?,
        u32::try_from(h).ok()?,
        u32::try_from(ow).ok()?,
        u32::try_from(oh).ok()?,
    );
    let src_slice =
        PixelView::new(bytemuck::cast_slice(src), w32, h32, w * bpp, &descriptor).ok()?;
    let mut dst: Vec<T> = vec![T::zeroed(); src.len()];
    let mut dst_slice = PixelViewMut::new(
        bytemuck::cast_slice_mut(&mut dst),
        ow32,
        oh32,
        ow * bpp,
        &descriptor,
    )
    .ok()?;
    zenpixels_convert::apply_orientation_into(
        &src_slice,
        transform.as_orientation(),
        &mut dst_slice,
    )
    .ok()?;
    Some(dst)
}

/// Scalar output-sequential gather: the reference permutation and the
/// fallback for [`permute_interleaved`].
pub(crate) fn transform_interleaved<T: Copy>(
    src: &[T],
    w: usize,
    h: usize,
    ch: usize,
    transform: LosslessTransform,
) -> Vec<T> {
    debug_assert_eq!(src.len(), w * h * ch);
    let (ow, oh) = if transform.swaps_dimensions() {
        (h, w)
    } else {
        (w, h)
    };
    let mut dst = Vec::with_capacity(src.len());
    for oy in 0..oh {
        for ox in 0..ow {
            // Source pixel for output (ox, oy). All transforms follow EXIF
            // display semantics (Rotate90 = 90° clockwise, EXIF 6).
            let (sx, sy) = match transform {
                LosslessTransform::None => (ox, oy),
                LosslessTransform::FlipHorizontal => (w - 1 - ox, oy),
                LosslessTransform::FlipVertical => (ox, h - 1 - oy),
                LosslessTransform::Rotate180 => (w - 1 - ox, h - 1 - oy),
                LosslessTransform::Transpose => (oy, ox),
                LosslessTransform::Rotate90 => (oy, h - 1 - ox),
                LosslessTransform::Rotate270 => (w - 1 - oy, ox),
                LosslessTransform::Transverse => (w - 1 - oy, h - 1 - ox),
            };
            let s = (sy * w + sx) * ch;
            dst.extend_from_slice(&src[s..s + ch]);
        }
    }
    dst
}

/// Copy a sub-rectangle out of an interleaved pixel buffer.
fn crop_interleaved<T: Copy>(
    src: &[T],
    src_w: usize,
    x: usize,
    y: usize,
    new_w: usize,
    new_h: usize,
    ch: usize,
) -> Vec<T> {
    let mut dst = Vec::with_capacity(new_w * new_h * ch);
    for row in 0..new_h {
        let start = ((y + row) * src_w + x) * ch;
        dst.extend_from_slice(&src[start..start + new_w * ch]);
    }
    dst
}

// ============================================================================
// JpegInfo
// ============================================================================

/// Information about a decoded JPEG.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct JpegInfo {
    /// Image dimensions
    pub(crate) dimensions: Dimensions,
    /// Color space
    pub(crate) color_space: crate::types::ColorSpace,
    /// Sample precision (8 or 12 for DCT; 2–16 for predictive lossless).
    pub(crate) precision: u8,
    /// Number of components
    pub(crate) num_components: u8,
    /// Encoding mode
    pub(crate) mode: crate::types::JpegMode,
    /// Chroma subsampling mode
    pub(crate) subsampling: crate::types::Subsampling,
    /// Whether an ICC profile is embedded
    pub(crate) has_icc_profile: bool,
    /// Whether the ICC profile is an XYB profile
    pub(crate) is_xyb: bool,
    /// Whether `PathPlan::strip()` admits this frame on `ScanlineReader`'s
    /// strip/coefficient float reconstruction path.
    #[cfg(feature = "zencodec")]
    pub(crate) strip_capable: bool,
    /// ICC color profile (if embedded). Extracted during header parsing.
    pub(crate) icc_profile: Option<Vec<u8>>,
    /// EXIF metadata (raw bytes for external parsing). Extracted during header parsing.
    pub(crate) exif: Option<Vec<u8>>,
    /// XMP metadata string. Extracted during header parsing.
    pub(crate) xmp: Option<String>,
    /// JFIF density info (resolution/DPI). Extracted during header parsing.
    pub(crate) jfif: Option<crate::encode::extras::JfifInfo>,
}

impl JpegInfo {
    /// Image dimensions in pixels.
    #[must_use]
    pub fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    /// Decoded color space.
    #[must_use]
    pub fn color_space(&self) -> crate::types::ColorSpace {
        self.color_space
    }

    /// Sample precision (8 or 12 for DCT; 2–16 for predictive lossless).
    #[must_use]
    pub fn precision(&self) -> u8 {
        self.precision
    }

    /// Number of color components.
    #[must_use]
    pub fn num_components(&self) -> u8 {
        self.num_components
    }

    /// Encoding mode (baseline, progressive, etc.).
    #[must_use]
    pub fn mode(&self) -> crate::types::JpegMode {
        self.mode
    }

    /// Chroma subsampling mode.
    #[must_use]
    pub fn subsampling(&self) -> crate::types::Subsampling {
        self.subsampling
    }

    /// Whether an ICC profile is embedded (independent of whether payload bytes were retained).
    #[must_use]
    pub fn has_icc_profile(&self) -> bool {
        self.has_icc_profile
    }

    /// Whether the embedded ICC profile is an XYB profile.
    #[must_use]
    pub fn is_xyb(&self) -> bool {
        self.is_xyb
    }

    /// Whether the embedded ICC profile is zenjpeg's sRGB QYbr profile.
    #[must_use]
    pub fn is_qybr(&self) -> bool {
        self.color_space == crate::types::ColorSpace::QYbr
    }

    /// Embedded ICC color profile bytes, if present and retained.
    #[must_use]
    pub fn icc_profile(&self) -> Option<&[u8]> {
        self.icc_profile.as_deref()
    }

    /// Raw EXIF APP1 payload bytes, if present and retained.
    #[must_use]
    pub fn exif(&self) -> Option<&[u8]> {
        self.exif.as_deref()
    }

    /// XMP metadata string, if present and retained.
    #[must_use]
    pub fn xmp(&self) -> Option<&str> {
        self.xmp.as_deref()
    }

    /// JFIF density info (resolution/DPI), if present.
    #[must_use]
    pub fn jfif(&self) -> Option<&crate::encode::extras::JfifInfo> {
        self.jfif.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #150: the `zenpixels_convert` delegate must be byte-identical to the
    /// scalar gather for every transform, every pixel width the decoder
    /// emits (u8 ×1/3/4, f32 ×1/3/4), and shapes that hit partial tiles.
    #[cfg(feature = "zencodec")]
    #[test]
    fn permute_delegation_matches_scalar_gather() {
        use crate::lossless::LosslessTransform as T;
        let transforms = [
            T::FlipHorizontal,
            T::FlipVertical,
            T::Rotate180,
            T::Transpose,
            T::Rotate90,
            T::Rotate270,
            T::Transverse,
        ];
        let shapes = [
            (1, 1),
            (1, 9),
            (9, 1),
            (7, 5),
            (33, 17),
            (64, 48),
            (70, 130),
        ];
        let mut delegated = 0usize;
        for &(w, h) in &shapes {
            for &ch in &[1usize, 3, 4] {
                let n = w * h * ch;
                let src_u8: Vec<u8> = (0..n).map(|i| (i * 31 % 251) as u8).collect();
                let src_f32: Vec<f32> = (0..n).map(|i| (i as f32) * 0.37 - 5.0).collect();
                for &t in &transforms {
                    let d = permute_via_zenpixels_convert(&src_u8, w, h, ch, t)
                        .unwrap_or_else(|| panic!("u8 ch={ch} {w}x{h} {t:?}: delegate declined"));
                    assert_eq!(
                        d,
                        transform_interleaved(&src_u8, w, h, ch, t),
                        "u8 ch={ch} {w}x{h} {t:?}"
                    );
                    let d = permute_via_zenpixels_convert(&src_f32, w, h, ch, t)
                        .unwrap_or_else(|| panic!("f32 ch={ch} {w}x{h} {t:?}: delegate declined"));
                    assert_eq!(
                        d,
                        transform_interleaved(&src_f32, w, h, ch, t),
                        "f32 ch={ch} {w}x{h} {t:?}"
                    );
                    delegated += 2;
                }
            }
        }
        assert_eq!(delegated, shapes.len() * 3 * transforms.len() * 2);
        // Unsupported width falls back (None), never panics.
        let odd: Vec<u8> = vec![0; 5 * 4 * 5];
        assert!(permute_via_zenpixels_convert(&odd, 4, 5, 5, T::Rotate90).is_none());
    }

    #[test]
    fn resolve_crop_basic() {
        let crop = CropRegion::pixels(10, 20, 100, 50);
        let resolved = crop.resolve(640, 480, 16).unwrap();
        assert_eq!(resolved.x, 10);
        assert_eq!(resolved.y, 20);
        assert_eq!(resolved.width, 100);
        assert_eq!(resolved.height, 50);
        assert_eq!(resolved.mcu_row_start, 1); // 20 / 16
        assert_eq!(resolved.mcu_row_end, 5); // ceil(70 / 16)
    }

    #[test]
    fn resolve_crop_percent() {
        let crop = CropRegion::percent(0.25, 0.25, 0.5, 0.5);
        let resolved = crop.resolve(640, 480, 16).unwrap();
        assert_eq!(resolved.x, 160);
        assert_eq!(resolved.y, 120);
        assert_eq!(resolved.width, 320);
        assert_eq!(resolved.height, 240);
    }

    #[test]
    fn resolve_crop_out_of_bounds() {
        let crop = CropRegion::pixels(600, 0, 100, 100);
        assert!(crop.resolve(640, 480, 16).is_err());
    }

    #[test]
    fn idct_method_auto_resolve_for_frame_edge_cases() {
        use super::super::color_model::ColorModel;
        let ones = [1u16; crate::foundation::consts::DCT_BLOCK_SIZE];
        let mut mixed = ones;
        mixed[63] = 2;

        // Non-8-bit (12-bit) -> Libjpeg
        assert_eq!(
            IdctMethod::Auto.resolve_for_frame(12, 3, ColorModel::YCbCr, false, Some(&ones)),
            IdctMethod::Libjpeg
        );
        // Non-YCbCr -> Libjpeg
        assert_eq!(
            IdctMethod::Auto.resolve_for_frame(8, 3, ColorModel::Rgb, false, Some(&ones)),
            IdctMethod::Libjpeg
        );
        // 4:4:4 all-1s luma -> Libjpeg
        assert_eq!(
            IdctMethod::Auto.resolve_for_frame(8, 3, ColorModel::YCbCr, true, Some(&ones)),
            IdctMethod::Libjpeg
        );
        // 4:4:4 missing luma table -> Fractional
        assert_eq!(
            IdctMethod::Auto.resolve_for_frame(8, 3, ColorModel::YCbCr, true, None),
            IdctMethod::Fractional
        );
        // 4:4:4 luma with any q > 1 -> Fractional
        assert_eq!(
            IdctMethod::Auto.resolve_for_frame(8, 3, ColorModel::YCbCr, true, Some(&mixed)),
            IdctMethod::Fractional
        );
        // Subsampled all-1s (4:2:0 Q100) -> Fractional
        assert_eq!(
            IdctMethod::Auto.resolve_for_frame(8, 3, ColorModel::YCbCr, false, Some(&ones)),
            IdctMethod::Fractional
        );
        assert!(IdctMethod::Auto.uses_turbo_h2v2_bias());
        assert_eq!(IdctMethod::Auto.for_components(1), IdctMethod::Libjpeg);
        assert_eq!(IdctMethod::Auto.for_components(3), IdctMethod::Auto);
    }
}

#[cfg(test)]
mod native_result_guards {
    use super::*;
    #[test]
    #[cfg(panic = "unwind")]
    fn absent_pixels_are_an_internal_error() {
        let mut result = DecodeResult::new_u8(
            0,
            0,
            crate::types::PixelFormat::Gray,
            OutputTarget::Srgb8,
            Vec::new(),
            None,
            Vec::new(),
        );
        result.pixels_u8 = None;
        assert!(std::panic::catch_unwind(|| result.pixels()).is_err());
        assert!(std::panic::catch_unwind(|| result.into_pixels()).is_err());
    }
}
