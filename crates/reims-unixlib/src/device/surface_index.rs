// SPDX-License-Identifier: MIT
//! Weak index of imported IOSurface buffers, independent of the bounded strong cache.

use std::collections::HashMap;
use std::sync::{Arc, Weak};

/// A surface ID may be reused. Include both the mapping and the exported file's identity.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(crate) struct SurfaceKey {
    pub surface_id: u32,
    pub dev_ino: Option<(u64, u64)>,
    pub base_addr: u64,
    pub alloc_size: u64,
}

const MIN_INTERVAL: usize = 256;

pub(super) struct SurfaceIndex<T> {
    entries: HashMap<SurfaceKey, Weak<T>>,
    until_sweep: usize,
}

impl<T> Default for SurfaceIndex<T> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            until_sweep: MIN_INTERVAL,
        }
    }
}

impl<T> SurfaceIndex<T> {
    pub(super) fn lookup(&self, key: SurfaceKey) -> Option<Arc<T>> {
        self.entries.get(&key)?.upgrade()
    }

    pub(super) fn insert(&mut self, key: SurfaceKey, hold: &Arc<T>) {
        if self.until_sweep == 0 {
            self.sweep(None);
        }
        self.until_sweep -= 1;
        self.entries.insert(key, Arc::downgrade(hold));
    }

    pub(super) fn evict(&mut self, surface_id: u32) {
        self.sweep(Some(surface_id));
    }

    fn sweep(&mut self, evict: Option<u32>) {
        self.entries
            .retain(|key, weak| Some(key.surface_id) != evict && weak.strong_count() != 0);
        // Scanning on every miss once a fixed number of imports stays live makes
        // publishing a batch quadratic under the device lock. Charge the next
        // scan to at least one publication per survivor. Count replacements too,
        // so a stable set of reused keys still reclaims unrelated dead entries.
        self.until_sweep = self.entries.len().max(MIN_INTERVAL);
        // HashMap::retain visits capacity, even after most of the entries died.
        if self.entries.capacity() / 4 > self.until_sweep {
            self.entries.shrink_to(self.until_sweep);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: u32) -> SurfaceKey {
        SurfaceKey {
            surface_id: id,
            dev_ino: Some((1, u64::from(id))),
            base_addr: u64::from(id) << 16,
            alloc_size: 4096,
        }
    }

    #[test]
    fn same_id_distinguishes_mappings_and_eviction_forgets_all_of_them() {
        let mut index = SurfaceIndex::default();
        let original = key(7);
        let keys = [
            original,
            SurfaceKey {
                dev_ino: None,
                ..original
            },
            SurfaceKey {
                base_addr: 0,
                ..original
            },
            SurfaceKey {
                alloc_size: 8192,
                ..original
            },
            key(8),
        ];
        let holds = keys.map(|_| Arc::new(()));
        for (k, hold) in keys.into_iter().zip(&holds) {
            index.insert(k, hold);
        }
        for (k, hold) in keys.into_iter().zip(&holds) {
            assert!(Arc::ptr_eq(&index.lookup(k).unwrap(), hold));
            assert_eq!(Arc::strong_count(hold), 1);
        }
        index.evict(7);
        assert!(keys[..4].iter().all(|&k| index.lookup(k).is_none()));
        assert!(Arc::ptr_eq(&index.lookup(key(8)).unwrap(), &holds[4]));
    }

    #[test]
    fn sweeps_are_amortized_and_reclaim_dead_imports_even_on_replacement() {
        let mut index = SurfaceIndex::default();
        let hold = Arc::new(());
        let mut scanned = 0;
        for id in 0..4097 {
            if index.until_sweep == 0 {
                scanned += index.entries.len();
            }
            index.insert(key(id), &hold);
        }
        assert!(scanned < 2 * 4097);
        assert!(Arc::ptr_eq(&index.lookup(key(0)).unwrap(), &hold));
        let capacity = index.entries.capacity();
        drop(hold);
        assert!(index.lookup(key(0)).is_none());
        let replacement = Arc::new(());
        assert!(index.until_sweep > 0);
        for _ in 0..=index.until_sweep {
            index.insert(key(1), &replacement);
        }
        assert_eq!(index.entries.len(), 1);
        assert!(index.entries.capacity() < capacity);
        assert!(Arc::ptr_eq(&index.lookup(key(1)).unwrap(), &replacement));
    }
}
