//! Consolidated integration test binary for core encoder, Huffman, DQT,
//! chroma/sharp-YUV, range, QYbr, boundary-RD, diagnostics, and scan paths.
//!
//! Each submodule retains its own `#![cfg(...)]` feature gates so feature-off
//! builds compile the module as empty without weakening assertions or lints.

#[path = "encode_suite/boundary_rd_hash_lock.rs"]
mod boundary_rd_hash_lock;
#[path = "encode_suite/boundary_rd_integration.rs"]
mod boundary_rd_integration;
#[path = "encode_suite/chroma_distance_scale.rs"]
mod chroma_distance_scale;
#[path = "encode_suite/chroma_quality_mozjpeg.rs"]
mod chroma_quality_mozjpeg;
#[path = "encode_suite/cmyk_ycck_encode.rs"]
mod cmyk_ycck_encode;
#[path = "encode_suite/diagnostics_capture.rs"]
mod diagnostics_capture;
#[path = "encode_suite/dqt_downgrade.rs"]
mod dqt_downgrade;
#[path = "encode_suite/encode_jfif_colour_mode.rs"]
mod encode_jfif_colour_mode;
#[path = "encode_suite/encode_record.rs"]
mod encode_record;
#[path = "encode_suite/encode_request.rs"]
mod encode_request;
#[path = "encode_suite/encode_xyb_range.rs"]
mod encode_xyb_range;
#[path = "encode_suite/encode_ycbcr_range.rs"]
mod encode_ycbcr_range;
#[path = "encode_suite/huffman_consistency.rs"]
mod huffman_consistency;
#[path = "encode_suite/huffman_table_reuse.rs"]
mod huffman_table_reuse;
#[path = "encode_suite/piecewise_v4.rs"]
mod piecewise_v4;
#[path = "encode_suite/qybr_roundtrip.rs"]
mod qybr_roundtrip;
#[path = "encode_suite/sharp_yuv_jpeg_roundtrip.rs"]
mod sharp_yuv_jpeg_roundtrip;
#[path = "encode_suite/sharp_yuv_sweep.rs"]
mod sharp_yuv_sweep;
#[path = "encode_suite/smallest_scan.rs"]
mod smallest_scan;
#[path = "encode_suite/tiny_file_mode.rs"]
mod tiny_file_mode;
#[path = "encode_suite/yuv_roundtrip_quality.rs"]
mod yuv_roundtrip_quality;
