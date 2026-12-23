//! Consolidated integration test binary for lossless transforms, restructuring,
//! and recompress paths.
//!
//! Each submodule retains its own `#![cfg(...)]` feature gates so feature-off
//! builds compile the module as empty without weakening assertions or lints.

#[path = "lossless_suite/lossless_coefficient_range.rs"]
mod lossless_coefficient_range;
#[path = "lossless_suite/lossless_edges.rs"]
mod lossless_edges;
#[path = "lossless_suite/lossless_matrix.rs"]
mod lossless_matrix;
#[path = "lossless_suite/lossless_mpf.rs"]
mod lossless_mpf;
#[path = "lossless_suite/lossless_sampling_layouts.rs"]
mod lossless_sampling_layouts;
#[path = "lossless_suite/recompress_api.rs"]
mod recompress_api;
#[path = "lossless_suite/recompress_metadata.rs"]
mod recompress_metadata;
