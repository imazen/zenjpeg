//! Run the qualified sequential codec witnesses in the package's coverage scope.
//!
//! The shared library contains only the forwarding sink, independent decoder
//! oracles and codec witnesses. The HTTP benchmark binary is not compiled here.
//! Keep one source for its exact samples, strides and assertions.
#![cfg(all(feature = "zencodec", feature = "parallel"))]
#![forbid(unsafe_code)]

#[path = "../../../tools/seq-http-stream/src/lib.rs"]
mod witnesses;

#[path = "native_streaming/failures.rs"]
mod failures;

#[path = "native_streaming/color.rs"]
mod color;

#[test]
fn adaptive_policy_rejects_zero_geometry_and_nonpositive_throughput() {
    use core::time::Duration;
    use zenjpeg::streaming::AdaptiveStreamThreads;

    // These finite values reach the constructor's nonpositive operand, unlike
    // the existing NaN witness, which stops at the preceding is_finite check.
    for throughput in [0.0, -1.0] {
        let mut policy = AdaptiveStreamThreads::new(6, throughput);
        policy.observe_arrival(1000, Duration::from_secs(1));
        assert_eq!(policy.incoming_bytes_per_sec(), 1000.0);
        assert_eq!(policy.decode_workers(1, 1, 6, 0), 1);
    }

    let policy = AdaptiveStreamThreads::new(6, 100.0);
    assert_eq!(policy.decode_workers(1, 0, 6, 6), 1);
    assert_eq!(policy.encode_workers(0, 1, 6, 6, true), 1);
    assert_eq!(policy.encode_workers(2, 3, 6, 6, true), 1);
}

#[test]
fn incremental_stream_controls_refuse_invalid_bounds_and_late_changes() {
    use zencodec::decode::{DecodeJob, DecoderConfig, IncrementalDecode, Input};
    use zenjpeg::JpegDecoderConfig;

    let decoder = || {
        JpegDecoderConfig::new()
            .job()
            .with_orientation(zencodec::OrientationHint::Preserve)
            .into_incremental_decoder(&[])
            .unwrap()
    };
    for (threads, rows) in [(0, 1), (65, 1), (1, 0), (1, 9)] {
        let error = decoder()
            .with_stream_threads(
                zenjpeg::StreamThreadConfig::new(threads)
                    .with_single_thread_bytes_per_sec(100.0)
                    .with_output_dri_rows(rows),
            )
            .expect_err("invalid stream bounds must refuse before input");
        assert!(
            error
                .to_string()
                .contains("stream thread/batch bound invalid")
        );
    }
    for native_selection in [false, true] {
        let mut decoder = decoder();
        let mut sink = witnesses::TranscodeSink::new(witnesses::config(
            82.0,
            zenjpeg::encoder::ChromaSubsampling::Quarter,
            1,
        ));
        let progress = decoder
            .step(Input::new(0, &[0xff, 0xd8]), &mut sink, None)
            .unwrap();
        assert_eq!(progress.consumed, 2);
        assert!(sink.encoder.is_none(), "SOI alone must not publish a frame");
        let error = if native_selection {
            decoder.with_native_planar()
        } else {
            decoder.with_stream_threads(
                zenjpeg::StreamThreadConfig::new(1).with_single_thread_bytes_per_sec(100.0),
            )
        }
        .expect_err("stream controls cannot change after accepted input");
        assert!(error.to_string().contains(if native_selection {
            "native planar streaming requires an untransformed sequential job"
        } else {
            "stream thread/batch bound invalid or input already accepted"
        }));
    }
}
