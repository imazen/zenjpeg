//! Consolidated integration test binary for core decoder, IDCT, reader,
//! truncation, cancellation, progress, deblocking, and native hardening paths.
//!
//! Each submodule retains its own `#![cfg(...)]` feature gates so feature-off
//! builds compile the module as empty without weakening assertions or lints.

#[allow(dead_code)]
#[path = "support/jpeg_writer.rs"]
mod jpeg_writer;

#[path = "decode_suite/arithmetic_restart.rs"]
mod arithmetic_restart;
#[path = "decode_suite/deblock_paths.rs"]
mod deblock_paths;
#[path = "decode_suite/decode_cancellation.rs"]
mod decode_cancellation;
#[path = "decode_suite/decode_into_parity.rs"]
mod decode_into_parity;
#[path = "decode_suite/decode_memory_limit.rs"]
mod decode_memory_limit;
#[path = "decode_suite/decode_truncation.rs"]
mod decode_truncation;
#[path = "decode_suite/error_kind_public.rs"]
mod error_kind_public;
#[path = "decode_suite/float_icc_paths.rs"]
mod float_icc_paths;
#[path = "decode_suite/float_reader_edges.rs"]
mod float_reader_edges;
#[path = "decode_suite/grayscale_from_colour.rs"]
mod grayscale_from_colour;
#[path = "decode_suite/libjpeg_fast_idct_parity.rs"]
mod libjpeg_fast_idct_parity;
#[path = "decode_suite/libjpeg_idct_all_paths_parity.rs"]
mod libjpeg_idct_all_paths_parity;
#[path = "decode_suite/native_hardening.rs"]
mod native_hardening;
#[path = "decode_suite/non_interleaved_scans.rs"]
mod non_interleaved_scans;
#[path = "decode_suite/progressive_drain_hang_regression.rs"]
mod progressive_drain_hang_regression;
#[path = "decode_suite/pulse_progress.rs"]
mod pulse_progress;
#[path = "decode_suite/reader_output.rs"]
mod reader_output;
#[path = "decode_suite/restart_markers.rs"]
mod restart_markers;
