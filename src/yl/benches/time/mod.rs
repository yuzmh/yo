//! Timing and allocation counting for the benchmarks.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

static COUNT: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);

/// The system allocator with counters.
struct Counting;

// SAFETY: every request goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT.fetch_add(1, Relaxed);
        BYTES.fetch_add(layout.size(), Relaxed);

        // SAFETY: the caller upholds the contract of `alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller upholds the contract of `dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        COUNT.fetch_add(1, Relaxed);
        BYTES.fetch_add(size.saturating_sub(layout.size()), Relaxed);

        // SAFETY: the caller upholds the contract of `realloc`.
        unsafe { System.realloc(ptr, layout, size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// Returns the allocations and allocated bytes of `f`.
pub fn allocs<R>(f: impl FnOnce() -> R) -> (usize, usize) {
    let (count, bytes) = (COUNT.load(Relaxed), BYTES.load(Relaxed));
    let out = f();

    let spent = (COUNT.load(Relaxed) - count, BYTES.load(Relaxed) - bytes);
    drop(out);

    spent
}

/// Returns the median nanoseconds of `f` for each of `n` items.
pub fn median<R>(n: usize, mut f: impl FnMut() -> R) -> f64 {
    let samples = (4_000_000 / n.max(1)).clamp(9, 401);

    let mut times: Vec<f64> = (0..samples)
        .map(|_| {
            let start = Instant::now();
            let out = std::hint::black_box(f());
            let time = start.elapsed().as_nanos() as f64;

            // Freeing the result does not count.
            drop(out);

            time
        })
        .collect();

    times.sort_by(f64::total_cmp);

    times[samples / 2] / n as f64
}

/// A small deterministic generator.
pub struct Rng(pub u64);

impl Rng {
    /// Returns the next number.
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;

        self.0
    }

    /// Returns a number below `n`.
    pub fn below(&mut self, n: usize) -> usize {
        ((u128::from(self.next()) * n as u128) >> 64) as usize
    }
}
