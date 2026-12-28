// SPDX-License-Identifier: MIT
//! The guest dispatcher already waits here for completions and deallocators.
//! Give it a deadline only while there are cached imports to reclaim.

use std::collections::VecDeque;
use std::time::Duration;

use parking_lot::{Condvar, Mutex};
use reims_vgpu_vulkan::core::platform::os::{Clock, Deadline, MonoTime};
use reims_vgpu_vulkan::os::OsClock;

use crate::ffi_types::M2vCallbackEvent;

const TRIM_INTERVAL: Duration = Duration::from_secs(1);

struct Pending {
    events: VecDeque<M2vCallbackEvent>,
    shutdown: bool,
    trim_at: Option<MonoTime>,
}

/// Callback channel shared by a device, no-copy buffers, commands and listeners.
pub struct CallbackQueue {
    pending: Mutex<Pending>,
    ready: Condvar,
}

impl CallbackQueue {
    pub(super) fn new() -> Self {
        Self {
            pending: Mutex::new(Pending {
                events: VecDeque::with_capacity(64),
                shutdown: false,
                trim_at: None,
            }),
            ready: Condvar::new(),
        }
    }

    pub fn push(&self, ev: M2vCallbackEvent) {
        let mut q = self.pending.lock();
        if q.shutdown {
            return;
        }
        q.events.push_back(ev);
        drop(q);
        self.ready.notify_one();
    }

    pub fn shutdown(&self) {
        self.pending.lock().shutdown = true;
        self.ready.notify_all();
    }

    pub(super) fn schedule_trim(&self) {
        let mut q = self.pending.lock();
        if q.trim_at.is_none() && !q.shutdown {
            q.trim_at = Some(OsClock::new().now_mono().saturating_add(TRIM_INTERVAL));
            drop(q);
            self.ready.notify_one();
        }
    }

    pub(super) fn wait(
        &self,
        out: &mut [M2vCallbackEvent],
        timeout_ms: i32,
        mut trim: impl FnMut() -> bool,
    ) -> i32 {
        if out.is_empty() {
            return 0;
        }
        // Keep the caller's original deadline across maintenance and spurious wakes.
        let clock = OsClock::new();
        let deadline = u64::try_from(timeout_ms)
            .ok()
            .map(|ms| clock.now_mono().saturating_add(Duration::from_millis(ms)));
        let mut q = self.pending.lock();
        loop {
            if !q.shutdown && q.trim_at.is_some_and(|at| clock.now_mono() >= at) {
                q.trim_at = None;
                drop(q);
                if trim() {
                    self.schedule_trim();
                }
                q = self.pending.lock();
                continue;
            }
            if !q.events.is_empty() {
                let count = out.len().min(q.events.len()).min(i32::MAX as usize);
                for (slot, event) in out.iter_mut().zip(q.events.drain(..count)) {
                    *slot = event;
                }
                return i32::try_from(count).unwrap_or(i32::MAX);
            }
            if q.shutdown {
                return -1;
            }
            if deadline.is_some_and(|end| clock.now_mono() >= end) {
                return 0;
            }
            if let Some(next) = deadline.into_iter().chain(q.trim_at).min() {
                clock.wait_until(&self.ready, &mut q, Deadline::Mono(next));
            } else {
                clock.wait(&self.ready, &mut q);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maintenance_can_enqueue_a_release_without_losing_order() {
        let q = CallbackQueue::new();
        let mut out = [M2vCallbackEvent::default(); 2];
        let event = |cookie| M2vCallbackEvent {
            cookie,
            ..Default::default()
        };
        q.push(event(1));
        q.pending.lock().trim_at = Some(MonoTime::default());
        assert_eq!(
            q.wait(&mut out, 0, || {
                q.push(event(2));
                q.push(event(3));
                false
            }),
            2
        );
        assert_eq!([out[0].cookie, out[1].cookie], [1, 2]);
        q.shutdown();
        q.push(event(4));
        assert_eq!(q.wait(&mut out, -1, || unreachable!()), 1);
        assert_eq!(out[0].cookie, 3);
        assert_eq!(q.wait(&mut out, -1, || unreachable!()), -1);
    }

    #[test]
    fn maintenance_does_not_return_a_spurious_timeout() {
        let q = CallbackQueue::new();
        let mut out = [M2vCallbackEvent::default()];
        let mut passes = 0;
        q.pending.lock().trim_at = Some(MonoTime::default());
        assert_eq!(
            q.wait(&mut out, -1, || {
                passes += 1;
                if passes == 1 {
                    q.pending.lock().trim_at = Some(MonoTime::default());
                    true
                } else {
                    q.shutdown();
                    false
                }
            }),
            -1
        );
        assert_eq!(passes, 2);
    }
}
