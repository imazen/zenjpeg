//! Per-job decode request binding data, stop token, and pool.
//!
//! [`DecodeRequest`] is the per-request type that binds JPEG data with
//! a cancellation token and optional [`DecodePool`] for adaptive threading.
//! Created via [`Decoder::request()`](super::DecodeConfig::request).

use super::DecodeConfig;
use super::config::DecodeResult;
use super::pool::{DecodePool, PoolGuard};
use super::scanline::ScanlineReader;
use crate::error::Result;
use enough::{Stop, Unstoppable};

/// Combine an explicit decoder `num_threads` setting with a pool guard.
///
/// A congested pool (`guard.num_threads == 1`) throttles the request to serial
/// execution; an idle pool (`guard.num_threads == 0`) preserves the caller's
/// explicit `num_threads` (so `num_threads(1)` stays serial).
#[inline]
fn effective_pool_threads(configured: usize, guard: Option<&PoolGuard<'_>>) -> usize {
    if let Some(g) = guard
        && g.num_threads == 1
    {
        1
    } else {
        configured
    }
}

/// A per-job decode request binding data with stop token and pool.
///
/// Created via [`Decoder::request()`](DecodeConfig::request). Holds references
/// to the shared config and data, plus optional pool for adaptive threading.
///
/// # Example
///
/// ```ignore
/// use zenjpeg::decode::{Decoder, DecodePool};
///
/// let decoder = Decoder::new();
/// let pool = DecodePool::new();
///
/// // Full-buffer decode with pool
/// let result = decoder.request(&jpeg_data)
///     .pool(&pool)
///     .stop(&cancel_token)
///     .decode()?;
///
/// // Streaming decode with pool
/// let reader = decoder.request(&jpeg_data)
///     .pool(&pool)
///     .scanline_reader()?;
/// ```
pub struct DecodeRequest<'a, S: Stop = Unstoppable> {
    pub(super) config: &'a DecodeConfig,
    pub(super) data: &'a [u8],
    pub(super) pool: Option<&'a DecodePool>,
    pub(super) stop: S,
    pub(super) inbound_offers: super::RequestOffers<'a>,
}

impl<'a> DecodeRequest<'a, Unstoppable> {
    /// Creates a new decode request with default stop (Unstoppable).
    pub(super) fn new(config: &'a DecodeConfig, data: &'a [u8]) -> Self {
        Self {
            config,
            data,
            pool: None,
            stop: Unstoppable,
            inbound_offers: super::EMPTY_REQUEST_OFFERS,
        }
    }
}

impl<'a, S: Stop> DecodeRequest<'a, S> {
    /// Attaches a [`DecodePool`] for adaptive threading under concurrent load.
    ///
    /// When a pool is attached and congested, the decode is throttled to
    /// sequential mode (`num_threads = 1`) to prevent tail latency blowup from
    /// thread pool contention. When the pool is idle, the config's `num_threads`
    /// setting is preserved (so explicit `num_threads(1)` stays serial, while
    /// the default `0` uses parallel mode).
    ///
    /// Without a pool, uses the config's `num_threads` setting directly.
    #[must_use]
    pub fn pool(mut self, pool: &'a DecodePool) -> Self {
        self.pool = Some(pool);
        self
    }

    /// Sets the cancellation token for this decode.
    ///
    /// The stop token is checked periodically during decoding. If it signals
    /// stop, the decode returns early with a cancellation error.
    #[must_use]
    pub fn stop<S2: Stop>(self, stop: S2) -> DecodeRequest<'a, S2> {
        DecodeRequest {
            config: self.config,
            data: self.data,
            pool: self.pool,
            stop,
            inbound_offers: self.inbound_offers,
        }
    }

    /// Supply a borrowed `zenanalyze-api` offer for single-window
    /// [`Restoration::smart`](crate::restoration::Restoration::smart) routing
    /// (`width <= 512 && height <= 512`), avoiding pixel re-scanning without
    /// cloning the offer.
    ///
    /// Accepts either a borrowed `zenanalyze_api::Offer<'a>` by value or
    /// `&zenanalyze_api::OwnedOffer` (via `Into<AnalysisOfferRef<'a>>`). Offers
    /// must be computed on the same unoriented, uncropped, pre-restoration RGB8
    /// frame. Returns an invalid-config error if the decoder does not have
    /// [`Restoration::smart`](crate::restoration::Restoration::smart) enabled.
    #[cfg(feature = "smart-restoration")]
    #[must_use]
    pub fn analysis_offer(
        mut self,
        offer: impl Into<crate::restoration::AnalysisOfferRef<'a>>,
    ) -> Self {
        self.inbound_offers = crate::restoration::InboundOffers::Single(offer.into());
        self
    }

    /// Supply borrowed `zenanalyze-api` offers keyed by native-resolution
    /// [`AnalysisWindow`](crate::restoration::AnalysisWindow)s matching
    /// [`smart_routing_windows`](crate::restoration::smart_routing_windows) and
    /// [`smart_routing_request`](crate::restoration::smart_routing_request).
    ///
    /// Windows satisfied by `offers` are reused with zero `zenanalyze` work and
    /// omitted from [`DecodeResult::analysis_offers`]; missing or version-drifted
    /// windows fall back to `zensr`'s own scan and are returned in
    /// [`DecodeResult::analysis_offers`]. Replaces any previously attached offer
    /// on this request. An empty slice clears any earlier offer and is ignored
    /// when [`Restoration::smart`](crate::restoration::Restoration::smart) is not
    /// active; passing a non-empty slice requires `Restoration::smart()` on the
    /// decoder.
    #[cfg(feature = "smart-restoration")]
    #[must_use]
    pub fn analysis_offers(mut self, offers: &'a [crate::restoration::WindowOfferRef<'a>]) -> Self {
        self.inbound_offers = crate::restoration::InboundOffers::Windows(offers);
        self
    }

    /// Decodes the JPEG into a full-buffer result.
    ///
    /// This is equivalent to [`Decoder::decode()`](DecodeConfig::decode) but
    /// with pool-aware adaptive threading.
    pub fn decode(self) -> Result<DecodeResult> {
        let guard = self.pool.map(DecodePool::acquire);
        let mut config = self.config.clone();
        config.num_threads = effective_pool_threads(config.num_threads, guard.as_ref());
        config.decode_with_inbound_offers(self.data, &self.stop, self.inbound_offers)
        // guard drops here, releasing pool slot
    }

    /// Creates a pull-based scanline reader.
    ///
    /// This is equivalent to [`Decoder::scanline_reader()`](DecodeConfig::scanline_reader)
    /// but with pool-aware adaptive threading. The pool slot is held for the
    /// lifetime of the reader and released when the reader is dropped.
    ///
    /// When neural artifact restoration is enabled, the full upright 8-bit
    /// frame is decoded and restored into memory upfront (not streamed), f32
    /// and `Native16` targets are rejected, and restoration `Summary` / smart
    /// `analysis_offers` are not exposed; use [`Self::decode`] when you need
    /// those outcomes or float output.
    pub fn scanline_reader(self) -> Result<ScanlineReader<'a>> {
        let guard = self.pool.map(DecodePool::acquire);
        let mut config = self.config.clone();
        config.num_threads = effective_pool_threads(config.num_threads, guard.as_ref());
        let mut reader = config.scanline_reader_with_inbound_offers(
            self.data,
            &self.stop,
            self.inbound_offers,
        )?;
        reader.pool_guard = guard;
        Ok(reader)
        // guard ownership moved to reader — released when reader drops
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_preserves_explicit_serial_and_throttles_when_congested() {
        let idle = DecodePool::new();
        let busy = DecodePool::new().parallel_threshold(0);
        let idle_guard = idle.acquire();
        let busy_guard = busy.acquire();

        assert_eq!(effective_pool_threads(0, None), 0);
        assert_eq!(effective_pool_threads(0, Some(&idle_guard)), 0);
        assert_eq!(effective_pool_threads(0, Some(&busy_guard)), 1);
        assert_eq!(effective_pool_threads(1, Some(&idle_guard)), 1);
        assert_eq!(effective_pool_threads(1, Some(&busy_guard)), 1);
        assert_eq!(effective_pool_threads(2, Some(&idle_guard)), 2);
        assert_eq!(effective_pool_threads(2, Some(&busy_guard)), 1);

        let cfg = DecodeConfig::new();
        let req = cfg.request(&[]).pool(&idle).stop(Unstoppable);
        assert!(req.decode().is_err());
    }
}
