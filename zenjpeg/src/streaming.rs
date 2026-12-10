//! Scheduling policy for byte-fed sequential JPEG streams.
//!
//! Clocks and transports stay in the caller. Report arrival intervals and a
//! measured single-worker compressed-byte throughput in the same byte domain.
//! Use `JpegIncrementalDecoder::with_stream_threads` to install this policy in
//! a decoder; that method validates 1..=64 workers and 1..=8 output MCU rows.
//! The throughput unit is compressed **input JPEG bytes/sec**, never decoded
//! RGB MiB/s. Calibrate for the actual machine/settings; 15_000_000.0 through
//! 50_000_000.0 are illustrative initial scales, not measured guarantees.
//! Invalid/nonpositive throughput disables rate-based scaling conservatively;
//! arrived backlog can still request workers. No DRI or unaligned DRI means
//! one entropy worker while native planar strip delivery remains available.
//!
//! ```rust
//! use core::time::Duration;
//! use zenjpeg::streaming::AdaptiveStreamThreads;
//! let mut policy = AdaptiveStreamThreads::new(6, 20_000_000.0);
//! policy.observe_arrival(16_384, Duration::from_millis(1));
//! assert_eq!(policy.decode_workers(0, 120, 6, 6), 1); // no restart independence
//! let workers = policy.encode_workers(120, 120, 6, 6, true);
//! assert!((1..=6).contains(&workers));
//! ```
use core::time::Duration;

/// Configuration for bounded parallel batching in [`JpegIncrementalDecoder::with_stream_threads`](crate::JpegIncrementalDecoder::with_stream_threads).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct StreamThreadConfig {
    max_threads: usize,
    single_thread_bytes_per_sec: f64,
    output_dri_rows: usize,
}

impl StreamThreadConfig {
    /// Create a stream-thread configuration capped at `max_threads` (`1..=64`),
    /// with rate-driven scaling disabled (`f64::INFINITY`) and `output_dri_rows = 1`.
    #[must_use]
    pub const fn new(max_threads: usize) -> Self {
        Self {
            max_threads,
            single_thread_bytes_per_sec: f64::INFINITY,
            output_dri_rows: 1,
        }
    }

    /// Set the measured single-worker compressed-input JPEG throughput in bytes/sec.
    ///
    /// Calibrate locally; values around `15_000_000.0..50_000_000.0` illustrate the
    /// intended unit/scale. Nonpositive/nonfinite values disable rate-driven scaling
    /// conservatively while still allowing backlog-driven parallelism.
    #[must_use]
    pub const fn with_single_thread_bytes_per_sec(mut self, bytes_per_sec: f64) -> Self {
        self.single_thread_bytes_per_sec = bytes_per_sec;
        self
    }

    /// Set the output restart-interval batch cadence in MCU rows (`1..=8`).
    #[must_use]
    pub const fn with_output_dri_rows(mut self, output_dri_rows: usize) -> Self {
        self.output_dri_rows = output_dri_rows;
        self
    }

    /// Configured maximum worker threads (`1..=64`).
    #[must_use]
    pub const fn max_threads(&self) -> usize {
        self.max_threads
    }

    /// Configured measured single-worker compressed-input throughput in bytes/sec.
    #[must_use]
    pub const fn single_thread_bytes_per_sec(&self) -> f64 {
        self.single_thread_bytes_per_sec
    }

    /// Configured output restart-interval cadence in MCU rows (`1..=8`).
    #[must_use]
    pub const fn output_dri_rows(&self) -> usize {
        self.output_dri_rows
    }
}

/// Select workers from complete restart segments, ingress speed and backlog.
/// This policy never makes a non-restart entropy stream independently decodable.
#[derive(Clone, Debug)]
pub struct AdaptiveStreamThreads {
    max_threads: usize,
    single_thread_bytes_per_sec: f64,
    incoming_bytes_per_sec: f64,
    observed: bool,
}
impl AdaptiveStreamThreads {
    /// Construct a controller with a positive measured single-worker throughput.
    /// Invalid throughput is treated conservatively as infinite capacity.
    pub fn new(max_threads: usize, single_thread_bytes_per_sec: f64) -> Self {
        Self {
            max_threads: max_threads.max(1),
            single_thread_bytes_per_sec: if single_thread_bytes_per_sec.is_finite()
                && single_thread_bytes_per_sec > 0.0
            {
                single_thread_bytes_per_sec
            } else {
                f64::MAX
            },
            incoming_bytes_per_sec: 0.0,
            observed: false,
        }
    }
    /// Record new transport bytes over a nonzero elapsed interval.
    /// A quarter-weight EWMA damps chunk/timer jitter; zero intervals do nothing.
    pub fn observe_arrival(&mut self, bytes: usize, elapsed: Duration) {
        if elapsed.is_zero() {
            return;
        }
        let rate = bytes as f64 / elapsed.as_secs_f64();
        self.incoming_bytes_per_sec = if self.observed {
            self.incoming_bytes_per_sec * 0.75 + rate * 0.25
        } else {
            rate
        };
        self.observed = true;
    }
    /// Smoothed transport bytes per second.
    pub fn incoming_bytes_per_sec(&self) -> f64 {
        self.incoming_bytes_per_sec
    }
    fn choose(&self, ready: usize, queued: usize) -> usize {
        if ready < 2
            || (queued < 2 && self.incoming_bytes_per_sec <= self.single_thread_bytes_per_sec)
        {
            return 1;
        }
        // ceil without libm, bounded before converting to usize (no_std).
        let ratio = (self.incoming_bytes_per_sec / self.single_thread_bytes_per_sec)
            .min(self.max_threads as f64);
        let floor = ratio as usize;
        let rate_workers = floor + usize::from(ratio > floor as f64);
        ready
            .min(rate_workers.max(queued).max(1))
            .min(self.max_threads)
    }
    /// Decode only complete, MCU-row-aligned input restart intervals in parallel.
    pub fn decode_workers(
        &self,
        input_dri: usize,
        mcu_cols: usize,
        ready_segments: usize,
        queued: usize,
    ) -> usize {
        if input_dri == 0 || mcu_cols == 0 || input_dri % mcu_cols != 0 {
            return 1;
        }
        self.choose(ready_segments, queued)
    }
    /// Encode arrived restart segments independently only with fixed sequential tables.
    /// Input DRI does not constrain this stage after its pixels have been decoded.
    pub fn encode_workers(
        &self,
        output_dri: usize,
        mcu_cols: usize,
        ready_segments: usize,
        queued: usize,
        fixed_sequential: bool,
    ) -> usize {
        if !fixed_sequential || output_dri == 0 || mcu_cols == 0 || output_dri % mcu_cols != 0 {
            return 1;
        }
        self.choose(ready_segments, queued)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn network_rate_and_restart_admission_are_independent() {
        let cfg = StreamThreadConfig::new(6)
            .with_single_thread_bytes_per_sec(100.0)
            .with_output_dri_rows(2);
        assert_eq!(cfg.max_threads(), 6);
        assert_eq!(cfg.single_thread_bytes_per_sec(), 100.0);
        assert_eq!(cfg.output_dri_rows(), 2);
        let mut p =
            AdaptiveStreamThreads::new(cfg.max_threads(), cfg.single_thread_bytes_per_sec());
        p.observe_arrival(40, Duration::from_secs(1));
        assert_eq!(p.decode_workers(12, 12, 6, 0), 1);
        assert_eq!(p.decode_workers(12, 12, 6, 4), 4);
        assert_eq!(p.encode_workers(12, 12, 4, 4, true), 4);
        p.observe_arrival(1000, Duration::from_secs(1)); // EWMA 280 B/s
        assert_eq!(p.incoming_bytes_per_sec(), 280.0);
        assert_eq!(p.decode_workers(12, 12, 6, 0), 3);
        assert_eq!(p.decode_workers(0, 12, 6, 6), 1);
        assert_eq!(p.decode_workers(13, 12, 6, 6), 1);
        assert_eq!(p.encode_workers(12, 12, 6, 6, false), 1);
        assert_eq!(p.encode_workers(12, 12, 2, 6, true), 2);
        assert_eq!(p.encode_workers(12, 12, 10, 10, true), 6);
    }
    #[test]
    fn empty_and_invalid_measurements_remain_bounded() {
        let mut p = AdaptiveStreamThreads::new(0, f64::NAN);
        p.observe_arrival(usize::MAX, Duration::ZERO);
        assert_eq!(p.incoming_bytes_per_sec(), 0.0);
        assert_eq!(p.decode_workers(1, 1, 0, usize::MAX), 1);
        assert_eq!(p.encode_workers(1, 0, 10, 10, true), 1);
    }
}
