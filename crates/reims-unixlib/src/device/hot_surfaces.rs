// SPDX-License-Identifier: MIT
//! Bounded strong references for recently reused IOSurface imports.
//! Only the weak index can resolve a full surface key to an existing buffer.

use std::collections::VecDeque;
use std::sync::Arc;

use super::SurfaceKey;

const MAX_BYTES: u64 = 36 * 1024 * 1024;
const MAX_ENTRIES: usize = 32;
const MAX_FIRST_USE: usize = 8;
const WINDOW: usize = 64;

struct Entry<T> {
    hold: Arc<T>,
    id: u32,
    bytes: u64,
    last_use: u64,
    first_use: bool,
    touched: bool,
}

pub(super) struct HotSurfaces<T> {
    entries: VecDeque<Entry<T>>,
    bytes: u64,
    // IDs only guide retention. Never reuse a mapping on the strength of an ID.
    recent: VecDeque<u32>,
    clock: u64,
}

impl<T> Default for HotSurfaces<T> {
    fn default() -> Self {
        Self {
            entries: VecDeque::new(),
            bytes: 0,
            recent: VecDeque::new(),
            clock: 0,
        }
    }
}

impl<T> HotSurfaces<T> {
    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    // Hits and publications move to the back. After a full quiet interval
    // the untouched prefix can give up its strong pins. Live textures still
    // own their imports and remain discoverable in the full-key weak index.
    pub(super) fn trim(&mut self, retired: &mut Vec<Arc<T>>) {
        while let Some(front) = self.entries.front() {
            if front.touched {
                break;
            }
            #[cfg(feature = "surface-stats")]
            if Arc::strong_count(&front.hold) == 1 {
                super::surface_stats::TRIM_LAST.record(front.bytes);
            } else {
                super::surface_stats::TRIM_SHARED.record(front.bytes);
            }
            self.retire(0, retired);
        }
        for entry in &mut self.entries {
            entry.touched = false;
        }
        if self.entries.is_empty() {
            self.recent.clear();
        }
    }

    fn record(&mut self, id: u32) {
        if self.recent.len() == WINDOW {
            self.recent.pop_front();
        }
        self.recent.push_back(id);
        self.clock = self.clock.wrapping_add(1);
    }

    pub(super) fn touch(&mut self, id: u32, hold: &Arc<T>) {
        self.record(id);
        // A weak-only hit may refer to an older mapping of this ID.
        if let Some(pos) = self.entries.iter().position(|e| Arc::ptr_eq(&e.hold, hold))
            && let Some(mut entry) = self.entries.remove(pos)
        {
            entry.first_use = false;
            entry.touched = true;
            entry.last_use = self.clock;
            self.entries.push_back(entry);
        }
    }

    // Buffer destruction can invoke callbacks. The caller drops retired references
    // after releasing the device's surface lock.
    fn retire(&mut self, pos: usize, retired: &mut Vec<Arc<T>>) {
        if let Some(entry) = self.entries.remove(pos) {
            self.bytes -= entry.bytes;
            retired.push(entry.hold);
        }
    }

    fn remove_id(&mut self, id: u32, retired: &mut Vec<Arc<T>>) {
        if let Some(pos) = self.entries.iter().position(|e| e.id == id) {
            self.retire(pos, retired);
        }
    }

    pub(super) fn evict(&mut self, id: u32, retired: &mut Vec<Arc<T>>) {
        self.recent.retain(|&seen| seen != id);
        self.remove_id(id, retired);
    }

    pub(super) fn insert(&mut self, key: SurfaceKey, hold: &Arc<T>, retired: &mut Vec<Arc<T>>) {
        let id = key.surface_id;
        let first_use = !self.recent.contains(&id);
        self.record(id);
        self.remove_id(id, retired);
        // A stream of single-use imports must eventually release old promoted entries.
        while self
            .entries
            .front()
            .is_some_and(|e| self.clock.wrapping_sub(e.last_use) > WINDOW as u64)
        {
            self.retire(0, retired);
        }
        if key.alloc_size > MAX_BYTES {
            return;
        }
        if first_use
            && self.entries.iter().filter(|e| e.first_use).count() >= MAX_FIRST_USE
            && let Some(pos) = self.entries.iter().position(|e| e.first_use)
        {
            self.retire(pos, retired);
        }
        while self.entries.len() >= MAX_ENTRIES || self.bytes + key.alloc_size > MAX_BYTES {
            self.retire(0, retired);
        }
        self.bytes += key.alloc_size;
        self.entries.push_back(Entry {
            hold: Arc::clone(hold),
            id,
            bytes: key.alloc_size,
            last_use: self.clock,
            first_use,
            touched: true,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::SurfaceIndex;

    fn key(id: u32, bytes: u64) -> SurfaceKey {
        SurfaceKey {
            surface_id: id,
            dev_ino: Some((1, u64::from(id))),
            base_addr: 0,
            alloc_size: bytes,
        }
    }

    #[test]
    fn a_repeated_ring_warms_up_without_pinning_the_first_pass() {
        let mut hot = HotSurfaces::default();
        let mut live = SurfaceIndex::default();
        for lap in 0..3 {
            let mut hits = 0;
            for id in 0..16 {
                let k = key(id, 4096);
                if let Some(hold) = live.lookup(k) {
                    hot.touch(id, &hold);
                    hits += 1;
                } else {
                    let hold = Arc::new(());
                    live.insert(k, &hold);
                    hot.insert(k, &hold, &mut Vec::new());
                }
            }
            if lap == 0 {
                assert_eq!(hot.entries.len(), MAX_FIRST_USE);
                assert!(hot.entries.iter().map(|e| e.id).eq(8..16));
            }
            if lap == 2 {
                assert_eq!(hits, 16);
            }
        }
        for id in 16..100 {
            hot.insert(key(id, 4096), &Arc::new(()), &mut Vec::new());
        }
        assert_eq!(hot.entries.len(), MAX_FIRST_USE);
        assert_eq!(hot.bytes, 8 * 4096);
        assert!(live.lookup(key(15, 4096)).is_none());
    }

    #[test]
    fn replacement_and_invalidation_retire_only_the_right_import() {
        let mut hot = HotSurfaces::default();
        let mut retired = Vec::new();
        let old = Arc::new(());
        let current = Arc::new(());
        hot.insert(key(1, 4096), &old, &mut retired);
        hot.insert(key(1, 8192), &current, &mut retired);
        hot.insert(key(2, 4096), &Arc::new(()), &mut retired);
        hot.touch(1, &old);
        assert_eq!(hot.entries[0].id, 1);
        assert_eq!(retired.len(), 1);
        assert!(Arc::ptr_eq(&retired[0], &old));
        hot.evict(1, &mut retired);
        assert_eq!(retired.len(), 2);
        assert!(Arc::ptr_eq(&retired[1], &current));
        assert_eq!(hot.bytes, 4096);
        hot.insert(key(1, 4096), &old, &mut retired);
        assert!(hot.entries[1].first_use);
    }

    #[test]
    fn count_and_byte_limits_apply_to_promoted_entries() {
        let mut hot = HotSurfaces::default();
        for id in 0..40 {
            let hold = Arc::new(());
            hot.insert(key(id, 4096), &hold, &mut Vec::new());
            hot.touch(id, &hold);
        }
        assert_eq!(hot.entries.len(), MAX_ENTRIES);
        hot.insert(key(100, u64::MAX), &Arc::new(()), &mut Vec::new());
        assert_eq!(hot.entries.len(), MAX_ENTRIES);
        hot.insert(key(101, MAX_BYTES), &Arc::new(()), &mut Vec::new());
        assert_eq!(hot.entries.len(), 1);
        assert_eq!(hot.bytes, MAX_BYTES);
        hot.insert(key(102, 4096), &Arc::new(()), &mut Vec::new());
        assert_eq!(hot.bytes, 4096);
    }

    #[test]
    fn trimming_only_drops_idle_pins_and_preserves_live_views() {
        let mut hot = HotSurfaces::default();
        let mut live = SurfaceIndex::default();
        let mut retired = Vec::new();
        let mut add = |id| {
            let hold = Arc::new(id);
            live.insert(key(id, 4096), &hold);
            hot.insert(key(id, 4096), &hold, &mut retired);
            hold
        };
        let active = add(1);
        let view = add(2);
        drop(add(3));
        hot.trim(&mut retired);
        assert!(retired.is_empty());
        hot.touch(1, &active);
        hot.trim(&mut retired);
        assert_eq!(retired.len(), 2);
        assert_eq!(hot.bytes, 4096);
        assert!(live.lookup(key(3, 4096)).is_some());
        drop(retired);
        assert!(live.lookup(key(3, 4096)).is_none());
        assert!(Arc::ptr_eq(&live.lookup(key(2, 4096)).unwrap(), &view));
        drop(view);
        assert!(live.lookup(key(2, 4096)).is_none());
        hot.trim(&mut Vec::new());
        assert!(hot.is_empty());
        assert!(hot.recent.is_empty());
        assert_eq!(hot.bytes, 0);
        assert_eq!(Arc::strong_count(&active), 1);
    }
}
