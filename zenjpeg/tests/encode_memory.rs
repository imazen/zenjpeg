//! Peak heap of encodes, counted by this binary's own global allocator. Tests
//! here take `SERIAL`, so no other test allocates while one measures.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use std::sync::{Mutex, PoisonError};

use zenjpeg::encoder::{
    ChromaSubsampling, EncoderConfig, OptimizationPreset, PixelLayout, ProgressiveScanMode,
};

static SERIAL: Mutex<()> = Mutex::new(());

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grow(n: usize) {
    PEAK.fetch_max(LIVE.fetch_add(n, SeqCst) + n, SeqCst);
}

// SAFETY: every call forwards to `System` with the caller's arguments; the
// counters only observe sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grow(layout.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grow(layout.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
        LIVE.fetch_sub(layout.size(), SeqCst);
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, layout, size) };
        if !q.is_null() {
            // Old and new blocks may both be live during the copy.
            grow(size);
            LIVE.fetch_sub(layout.size(), SeqCst);
        }
        q
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Peak heap above what was live when `f` started.
fn peak_of(f: impl FnOnce()) -> usize {
    let live = LIVE.load(SeqCst);
    PEAK.store(live, SeqCst);
    f();
    PEAK.load(SeqCst) - live
}

/// Noise over flat patches: busy blocks next to flat ones, as in photos.
fn pixels(w: usize, h: usize) -> Vec<u8> {
    let mut state = 0x2545_f491_u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            let patch = ((x / 24) * 7 + (y / 24) * 13) as u32;
            let noise = next();
            if patch % 3 == 0 {
                [(patch * 40) as u8, (patch * 90) as u8, (patch * 20) as u8]
            } else {
                [noise as u8, (noise >> 8) as u8, (noise >> 16) as u8]
            }
        })
        .collect()
}

/// The scan search prices each candidate script by its symbol counts.
/// Storing every candidate's tokens until the cheapest was known took the
/// search to 1.8-4.0x the peak heap of a fixed script at 1 MP; counting
/// instead leaves only the winner's tokens, stored for emission (1.0-1.9x).
#[test]
fn scan_search_stores_no_tokens_for_the_scripts_it_prices() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let (w, h) = (1024, 768);
    let src = pixels(w, h);
    let peak = |config: &EncoderConfig| {
        peak_of(|| {
            let jpeg = config
                .encode_bytes(&src, w as u32, h as u32, PixelLayout::Rgb8Srgb)
                .unwrap();
            assert!(jpeg.len() > 100);
        })
    };
    let modes = [
        ("420", EncoderConfig::ycbcr(85, ChromaSubsampling::Quarter)),
        ("444", EncoderConfig::ycbcr(85, ChromaSubsampling::None)),
        ("gray", EncoderConfig::grayscale(85)),
    ];
    let mut report = Vec::new();
    for (mode, base) in modes {
        use OptimizationPreset as P;
        use ProgressiveScanMode as S;
        for (fixed, searched) in [
            (
                base.clone().progressive(S::Progressive),
                base.clone().progressive(S::ProgressiveSearch),
            ),
            (
                base.clone().optimization(P::HybridProgressive),
                base.clone().optimization(P::HybridMaxCompression),
            ),
        ] {
            let (fixed, searched) = (peak(&fixed), peak(&searched));
            let ratio = searched as f64 / fixed as f64;
            report.push(format!(
                "{mode}: searched {searched} vs fixed {fixed} ({ratio:.2}x)"
            ));
            assert!(ratio <= 2.0, "{}", report.join("\n"));
        }
    }
    eprintln!("{}", report.join("\n"));
}
