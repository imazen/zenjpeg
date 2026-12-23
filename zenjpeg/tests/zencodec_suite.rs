//! Consolidated integration test binary for `zencodec` adapter, row planning,
//! streaming encode/decode, operating points, color binding, and pixel interchange.
//!
//! Each submodule retains its own `#![cfg(...)]` feature gates so feature-off
//! builds compile the module as empty without weakening assertions or lints.
#![cfg(feature = "zencodec")]

#[allow(dead_code)]
#[path = "support/jpeg_writer.rs"]
mod jpeg_writer;

#[path = "zencodec_suite/checked_metadata.rs"]
mod checked_metadata;
#[path = "zencodec_suite/encode_carrier_policy.rs"]
mod encode_carrier_policy;
#[path = "zencodec_suite/encode_stop_reasons.rs"]
mod encode_stop_reasons;
#[path = "zencodec_suite/incremental_consumers.rs"]
mod incremental_consumers;
#[path = "zencodec_suite/native_streaming.rs"]
mod native_streaming;
#[path = "zencodec_suite/operating_points.rs"]
mod operating_points;
#[path = "zencodec_suite/orientation_carriage.rs"]
mod orientation_carriage;
#[path = "zencodec_suite/pixel_interchange.rs"]
mod pixel_interchange;
#[path = "zencodec_suite/profiled_encode.rs"]
mod profiled_encode;
#[path = "zencodec_suite/row_planning.rs"]
mod row_planning;
#[path = "zencodec_suite/sansio.rs"]
mod sansio;
#[path = "zencodec_suite/source_color_binding.rs"]
mod source_color_binding;
#[path = "zencodec_suite/streaming_encode.rs"]
mod streaming_encode;
#[path = "zencodec_suite/target_quality_real.rs"]
mod target_quality_real;
