//! Consolidated integration test binary for container metadata limits, MPF
//! bounds, JBRD metadata API, and UltraHDR gain-map grid paths.
//!
//! Each submodule retains its own `#![cfg(...)]` feature gates so feature-off
//! builds compile the module as empty without weakening assertions or lints.

#[path = "metadata_suite/jbrd_metadata_api.rs"]
mod jbrd_metadata_api;
#[path = "metadata_suite/metadata_limits.rs"]
mod metadata_limits;
#[path = "metadata_suite/mpf_bounds.rs"]
mod mpf_bounds;
#[path = "metadata_suite/ultrahdr_gainmap_grid.rs"]
mod ultrahdr_gainmap_grid;
