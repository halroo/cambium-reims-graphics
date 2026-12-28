// SPDX-License-Identifier: MIT
//! Process-wide diagnostic counters. Read the private ELF symbols with a debugger.
//! Each pair is sampled independently. Bytes count logical allocation sizes, not traffic.
//! Hits and misses cover initial lookups. Import attempts and acceptances precede plane
//! validation. Only published buffers enter SHARED or MIRRORS, never race losers.

use std::sync::atomic::{AtomicU64, Ordering};

#[repr(C)]
pub(crate) struct Counter {
    calls: AtomicU64,
    bytes: AtomicU64,
}

impl Counter {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        }
    }

    pub(crate) fn record(&self, bytes: u64) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
    }
}

pub(crate) static HITS: Counter = Counter::new();
pub(crate) static MISSES: Counter = Counter::new();
pub(crate) static DMA_ATTEMPTS: Counter = Counter::new();
pub(crate) static DMA_ACCEPTED: Counter = Counter::new();
pub(crate) static HOST_ATTEMPTS: Counter = Counter::new();
pub(crate) static MIRRORS: Counter = Counter::new();
pub(crate) static SHARED: Counter = Counter::new();
pub(crate) static RACES: Counter = Counter::new();

// At the point of trimming the driver's strong reference, the hold is either
// unique or shared with another owner. Neither count implies a physical free.
pub(crate) static TRIM_LAST: Counter = Counter::new();
pub(crate) static TRIM_SHARED: Counter = Counter::new();
