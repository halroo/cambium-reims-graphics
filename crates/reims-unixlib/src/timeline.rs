// SPDX-License-Identifier: MIT
//! Cross-process `MTLSharedEvent` / `IOSurfaceSharedEvent` kernel timeline (`reims_event_file` FD)
//! and per-device `epoll` watcher waking `metal2vulkan_runtime::SharedEvent::poke_external()`.

use std::collections::HashMap;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::ptr::{self, NonNull};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use metal2vulkan_runtime as rt;
use parking_lot::Mutex;

use crate::ffi_types::{
    MACHO_REIMS_EVENT_SIGNAL, MACHO_REIMS_EVENT_WAIT, MachoReimsEventWaitReq,
};

const PAGE_BYTES: usize = 4096;
const STOP_TOKEN: u64 = u64::MAX;

/// Monotonic shared event timeline backed by a `reims_event_file` descriptor.
pub struct UnixTimeline {
    fd: OwnedFd,
    value: NonNull<AtomicU64>,
}

// SAFETY: `value` points to a kernel-owned shared read-only atomic page valid for `self`'s life,
// and `fd` ioctls are synchronized inside the kernel's `reims_event`.
unsafe impl Send for UnixTimeline {}
// SAFETY: concurrent atomic loads and ioctls on `fd` are thread-safe.
unsafe impl Sync for UnixTimeline {}

impl UnixTimeline {
    /// Maps the read-only canonical 64-bit value page of `fd`.
    pub fn from_fd(fd: OwnedFd) -> io::Result<Self> {
        // SAFETY: `reims_event_file` exposes a 4 KiB shmem page with an `AtomicU64` at offset 0.
        let page = unsafe {
            libc::mmap(
                ptr::null_mut(),
                PAGE_BYTES,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                0,
            )
        };
        if page == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let Some(value) = NonNull::new(page.cast::<AtomicU64>()) else {
            // SAFETY: unmapping a valid mapping returned by `mmap`.
            unsafe {
                libc::munmap(page, PAGE_BYTES);
            }
            return Err(io::Error::other("null mmap address for reims_event_file"));
        };
        Ok(Self { fd, value })
    }

    /// Duplicates the underlying FD for registration in `EventPoller`.
    pub fn try_clone_fd(&self) -> io::Result<OwnedFd> {
        // SAFETY: `F_DUPFD_CLOEXEC` duplicates a live owned file descriptor.
        let dup = unsafe { libc::fcntl(self.fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
        if dup < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `dup` is a freshly created owned FD.
        Ok(unsafe { OwnedFd::from_raw_fd(dup) })
    }
}

impl rt::SharedEventTimeline for UnixTimeline {
    fn value(&self) -> u64 {
        // SAFETY: `self.value` remains mapped for `self`'s lifetime.
        unsafe { self.value.as_ref().load(Ordering::Acquire) }
    }

    fn publish(&self, value: u64) -> io::Result<()> {
        // SAFETY: `MACHO_REIMS_EVENT_SIGNAL` reads one `u64` from `&value`.
        let rc = unsafe { libc::ioctl(self.fd.as_raw_fd(), MACHO_REIMS_EVENT_SIGNAL, &raw const value) };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn wait(&self, target: u64, timeout: Duration) -> Option<bool> {
        if self.value() >= target {
            return Some(true);
        }
        // The ioctl takes whole milliseconds. Round the last fraction up so a short
        // remainder of the caller's deadline cannot turn into a busy loop.
        let timeout_ms = u64::try_from(timeout.as_nanos().div_ceil(1_000_000)).unwrap_or(u64::MAX);
        if timeout_ms == 0 {
            return Some(self.value() >= target);
        }
        let req = MachoReimsEventWaitReq {
            target_value: target,
            timeout_ms,
        };
        // SAFETY: the event file reads the request before the ioctl returns.
        let rc =
            unsafe { libc::ioctl(self.fd.as_raw_fd(), MACHO_REIMS_EVENT_WAIT, &raw const req) };
        if rc == 0 {
            return Some(true);
        }
        // The runtime owns the absolute deadline and checks for a lost pending
        // signal. Retrying here would restart the full interval on each interrupt.
        match io::Error::last_os_error().raw_os_error() {
            Some(libc::EINTR | libc::ETIMEDOUT) => Some(self.value() >= target),
            _ => None,
        }
    }
}

impl Drop for UnixTimeline {
    fn drop(&mut self) {
        // SAFETY: `self.value` was mapped with `PAGE_BYTES` in `from_fd`.
        unsafe {
            libc::munmap(self.value.as_ptr().cast(), PAGE_BYTES);
        }
    }
}

struct WatchedEntry {
    fd: OwnedFd,
    weak: rt::WeakSharedEvent,
}

/// Lazy per-device `epoll` watcher that wakes `rt::SharedEvent::poke_external()` whenever any
/// cross-process `reims_event_file` signals `EPOLLIN`.
pub struct EventPoller {
    epfd: OwnedFd,
    wake_fd: OwnedFd,
    stop: Arc<AtomicBool>,
    entries: Arc<Mutex<HashMap<u64, WatchedEntry>>>,
    next_token: AtomicU64,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl EventPoller {
    /// Creates a new `EventPoller` (its worker thread spawns lazily on the first watched event).
    pub fn new() -> io::Result<Self> {
        // SAFETY: `epoll_create1` with `EPOLL_CLOEXEC` creates a new epoll instance.
        let ep = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
        if ep < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `ep` is a valid new FD.
        let epfd = unsafe { OwnedFd::from_raw_fd(ep) };

        // SAFETY: `eventfd` creates a nonblocking wakeup descriptor.
        let wf = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
        if wf < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `wf` is a valid new FD.
        let wake_fd = unsafe { OwnedFd::from_raw_fd(wf) };

        let mut ev = libc::epoll_event {
            events: libc::EPOLLIN as u32,
            u64: STOP_TOKEN,
        };
        // SAFETY: both `epfd` and `wake_fd` are valid open descriptors.
        let rc = unsafe {
            libc::epoll_ctl(
                epfd.as_raw_fd(),
                libc::EPOLL_CTL_ADD,
                wake_fd.as_raw_fd(),
                &raw mut ev,
            )
        };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }

        Ok(Self {
            epfd,
            wake_fd,
            stop: Arc::new(AtomicBool::new(false)),
            entries: Arc::new(Mutex::new(HashMap::new())),
            next_token: AtomicU64::new(1),
            thread: Mutex::new(None),
        })
    }

    fn ensure_started(&self, device: rt::Device) {
        let mut guard = self.thread.lock();
        if guard.is_some() {
            return;
        }
        let ep_raw: RawFd = self.epfd.as_raw_fd();
        let wake_raw: RawFd = self.wake_fd.as_raw_fd();
        let stop = Arc::clone(&self.stop);
        let entries = Arc::clone(&self.entries);
        if let Ok(handle) = thread::Builder::new()
            .name("m2v-event-epoll".to_owned())
            .spawn(move || Self::run_loop(ep_raw, wake_raw, stop, entries, device))
        {
            *guard = Some(handle);
        }
    }

    /// Registers an externally-backed `rt::SharedEvent` and its `reims_event_file` FD.
    pub fn watch(&self, device: &rt::Device, fd: OwnedFd, event: &rt::SharedEvent) {
        self.ensure_started(device.clone());
        // Make non-blocking so `.read()` drains `last_seen` inside `reims_event_file` cleanly.
        // SAFETY: `fd` is a valid open descriptor.
        unsafe {
            let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFL, 0);
            if flags >= 0 {
                let _ = libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK);
            }
        }
        let token = self.next_token.fetch_add(1, Ordering::Relaxed);
        let raw_fd = fd.as_raw_fd();
        {
            let mut map = self.entries.lock();
            if map.len() >= 64 {
                let ep_raw = self.epfd.as_raw_fd();
                map.retain(|_, entry| {
                    if entry.weak.is_live() {
                        true
                    } else {
                        // SAFETY: removing dead FD before dropping `OwnedFd`.
                        let _ = unsafe {
                            libc::epoll_ctl(
                                ep_raw,
                                libc::EPOLL_CTL_DEL,
                                entry.fd.as_raw_fd(),
                                ptr::null_mut(),
                            )
                        };
                        false
                    }
                });
            }
            map.insert(
                token,
                WatchedEntry {
                    fd,
                    weak: event.downgrade(),
                },
            );
        }
        let mut ev = libc::epoll_event {
            events: libc::EPOLLIN as u32,
            u64: token,
        };
        // SAFETY: `self.epfd` and `raw_fd` are valid open descriptors.
        let rc = unsafe {
            libc::epoll_ctl(
                self.epfd.as_raw_fd(),
                libc::EPOLL_CTL_ADD,
                raw_fd,
                &raw mut ev,
            )
        };
        if rc < 0 {
            self.entries.lock().remove(&token);
        }
    }

    fn run_loop(
        ep_raw: RawFd,
        wake_raw: RawFd,
        stop: Arc<AtomicBool>,
        entries: Arc<Mutex<HashMap<u64, WatchedEntry>>>,
        device: rt::Device,
    ) {
        let mut events = [libc::epoll_event { events: 0, u64: 0 }; 32];
        while !stop.load(Ordering::Acquire) {
            // SAFETY: `ep_raw` stays open until `Drop` joins this thread, and `shutdown` writes to
            // `wake_fd` (`STOP_TOKEN`) to wake `epoll_wait` immediately.
            let n = unsafe {
                libc::epoll_wait(
                    ep_raw,
                    events.as_mut_ptr(),
                    events.len() as i32,
                    -1,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if err == libc::EINTR {
                    continue;
                }
                break;
            }
            let count = usize::try_from(n).unwrap_or(0);
            for ev in &events[..count] {
                if ev.u64 == STOP_TOKEN {
                    let mut sink = 0u64;
                    // SAFETY: reading 8 bytes from nonblocking `eventfd`.
                    let _ = unsafe {
                        libc::read(
                            wake_raw,
                            (&raw mut sink).cast(),
                            size_of::<u64>(),
                        )
                    };
                    continue;
                }
                let token = ev.u64;
                let upgraded = {
                    let mut map = entries.lock();
                    if let Some(entry) = map.get(&token) {
                        let mut val = 0u64;
                        // Drain `reims_event_file.last_seen` so level-triggered `EPOLLIN` re-arms!
                        // SAFETY: reading 8 bytes into `val` from `reims_event_file`.
                        let _ = unsafe {
                            libc::read(
                                entry.fd.as_raw_fd(),
                                (&raw mut val).cast(),
                                size_of::<u64>(),
                            )
                        };
                        if let Some(se) = entry.weak.upgrade(&device) {
                            Some(se)
                        } else {
                            // Event was dropped and has no in-flight GPU references left.
                            // SAFETY: removing dead FD before dropping `OwnedFd`.
                            let _ = unsafe {
                                libc::epoll_ctl(
                                    ep_raw,
                                    libc::EPOLL_CTL_DEL,
                                    entry.fd.as_raw_fd(),
                                    ptr::null_mut(),
                                )
                            };
                            map.remove(&token);
                            None
                        }
                    } else {
                        None
                    }
                };
                if let Some(se) = upgraded {
                    se.poke_external();
                }
            }

            // Periodic sweep of dead weak entries when idle.
            if count == 0 {
                let mut map = entries.lock();
                map.retain(|_, entry| {
                    if entry.weak.is_live() {
                        true
                    } else {
                        // SAFETY: removing dead FD before dropping `OwnedFd`.
                        let _ = unsafe {
                            libc::epoll_ctl(
                                ep_raw,
                                libc::EPOLL_CTL_DEL,
                                entry.fd.as_raw_fd(),
                                ptr::null_mut(),
                            )
                        };
                        false
                    }
                });
            }
        }
    }

    /// Stops and joins the `epoll` watcher thread.
    pub fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        let one = 1u64;
        // SAFETY: writing 8 bytes to `eventfd` wakes `epoll_wait`.
        let _ = unsafe {
            libc::write(
                self.wake_fd.as_raw_fd(),
                (&raw const one).cast(),
                size_of::<u64>(),
            )
        };
        if let Some(handle) = self.thread.lock().take() {
            let _ = handle.join();
        }
        self.entries.lock().clear();
    }
}

impl Drop for EventPoller {
    fn drop(&mut self) {
        self.shutdown();
    }
}
