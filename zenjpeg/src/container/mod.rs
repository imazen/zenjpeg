//! Public JPEG container primitives shared across zen crates.
//!
//! This module owns the JPEG **structural** concerns — marker iteration,
//! image boundary detection, and the parsers/emitters for metadata
//! containers that live in JPEG APP segments (MPF, XMP). Deeper JPEG
//! codec concerns (DCT, Huffman, upsampling) stay in other zenjpeg
//! modules; this module never decompresses pixel data.
//!
//! # Scope
//!
//! - [`crate::container::marker`] iterates over JPEG markers without copying.
//!   It uses [`memchr::memchr`] for SIMD byte search in entropy-coded scan
//!   data and in the gaps between concatenated images in multi-image
//!   files. Provides [`crate::container::marker::primary_bounds`] and
//!   [`crate::container::marker::find_jpeg_boundaries`] as convenience helpers.
//! - [`crate::container::mpf`] reads and writes MPF APP2 segments.
//! - `container::xmp` reads and writes XMP APP1 segments with the `metadata` feature.
//! - [`crate::container::types`] defines shared types such as `ContainerItem` and `MpfEntry`.
//! - [`mod@crate::container::probe`] collects the requested information in one marker walk.
//!
//! The ISO 21496-1 JPEG APP2 envelope is not a separate module —
//! [`zenmeta::gainmap::ISO_21496_1_URN`] and [`zenmeta::gainmap::ISO_21496_1_PRIMARY_APP2_BODY`]
//! provide the namespace bytes, and `marker::append_app_segment` emits the
//! `FF E2 + length` framing around them. Ultra HDR writers/readers assemble
//! the envelope directly from those primitives.
//!
//! # Performance contract
//!
//! The marker iterator MUST stay within 3% of the naive byte-scan on
//! entropy-heavy inputs and SHOULD beat it by using memchr on inputs
//! with long pre-SOI padding, long inter-image padding (multi-image
//! JPEGs), or low-FF-density entropy streams. See
//! `benches/container_scan.rs` and
//! `benchmarks/container_scan_2026-04-20.{csv,md}`.

pub mod marker;
pub mod metadata;
pub mod mpf;
pub mod probe;
pub mod types;
#[cfg(feature = "metadata")]
pub mod xmp;

pub use marker::{MarkerIter, MarkerKind, MarkerSpan, find_jpeg_boundaries, iter, primary_bounds};
pub use mpf::{MpfError, create_mpf_header, create_mpf_header_typed, parse_mpf, parse_mpf_segment};
pub use probe::{ContainerProbe, GainMapPresence, ProbeSof, Wants, is_ultrahdr, probe};
#[cfg(feature = "metadata")]
pub use types::generate_container_directory;
pub use types::{ContainerItem, ItemSemantic, MpImageType, MpfEntry, parse_container_items};
#[cfg(feature = "metadata")]
pub use xmp::{
    CONTAINER_NAMESPACE, HDRGM_NAMESPACE, ITEM_NAMESPACE, MAX_XMP_LENGTH, XmpError,
    create_xmp_app1_marker, generate_gainmap_xmp, generate_primary_xmp,
    generate_primary_xmp_with_items, generate_xmp, generate_xmp_with_items, parse_xmp,
    parse_xmp_full,
};

#[cfg(feature = "metadata")]
mod gainmap;
#[cfg(feature = "metadata")]
pub(crate) use gainmap::iso21496_from_gainmap_jpeg;
#[cfg(feature = "ultrahdr")]
pub(crate) use gainmap::iso21496_record;

pub(crate) mod chunks;
