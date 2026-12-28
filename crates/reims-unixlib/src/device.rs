// SPDX-License-Identifier: MIT
//! Per-process `M2vDevice` state, async callback queue, and lock-free `M2vObject`
//! pointer handles.

use std::collections::HashMap;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

mod callbacks;
mod hot_surfaces;
mod surface_index;
#[cfg(feature = "surface-stats")]
pub(crate) mod surface_stats;
pub use callbacks::CallbackQueue;
use hot_surfaces::HotSurfaces;
use surface_index::SurfaceIndex;
pub(crate) use surface_index::SurfaceKey;

use metal2vulkan_runtime as rt;
use parking_lot::{MappedRwLockReadGuard, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use reims_vgpu_graphics::managed::LinearLayout;
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::platform::command::EscapedCopies;
use reims_vgpu_vulkan::core::platform::resource::Buffer as _;
use reims_vgpu_vulkan::rt_platform::{
    RtBuffer, RtComputePipeline, RtDevice, RtFunctionHandle, RtFunctionTable, RtHeap,
    RtIcb, RtLibrary, RtObj, RtQueue, RtRenderPipeline, RtSampler, RtTexture,
};

use crate::ffi_types::{
    M2vCallbackEvent, MACHO_REIMS_SURFACE_SYNC_AFTER_WRITE, MACHO_REIMS_SURFACE_SYNC_BATCH,
    MACHO_REIMS_SURFACE_SYNC_BEFORE_READ, MACHO_REIMS_SURFACE_SYNC_BEGIN_DEFERRED_WRITE,
    MACHO_REIMS_SURFACE_SYNC_BEGIN_WRITE, MACHO_REIMS_SURFACE_SYNC_CANCEL_WRITE,
    MACHO_REIMS_SURFACE_SYNC_FINISH_WRITE, MACHO_REIMS_SURFACE_SYNC_IOCTL,
    MachoReimsSurfaceSyncBatch, MachoReimsSurfaceSyncReq,
};
use crate::timeline::EventPoller;

/// Process-wide `RtPlatform` singleton (one per process, per `RtPlatform::new` contract D17).
pub fn global_platform() -> &'static RtPlatform {
    static PLATFORM: OnceLock<RtPlatform> = OnceLock::new();
    PLATFORM.get_or_init(RtPlatform::new)
}

// Only the first use of a wrapper and an uncached capability query acquire a
// lease. Keep the admission lock out of all drawing and completion paths.
// Serializing the final let-go with admission prevents a new caller from
// reviving the device while the platform waits for its last handles.
static DEVICE_USERS: Mutex<usize> = Mutex::new(0);

pub struct DeviceLease {
    // The watcher holds the runtime device it first saw. Join it before release.
    pub(crate) poller: OnceLock<Option<EventPoller>>,
    pub(crate) device: RtObj<RtDevice>,
    // Fields drop in declaration order. Give up our handle before waiting.
    _release: ReleaseDevice,
}

impl std::ops::Deref for DeviceLease {
    type Target = RtObj<RtDevice>;

    fn deref(&self) -> &Self::Target {
        &self.device
    }
}

struct ReleaseDevice;

impl DeviceLease {
    pub(crate) fn acquire() -> Option<Self> {
        let mut users = DEVICE_USERS.lock();
        let platform = global_platform();
        let mut device = platform.system_default_device()?;
        if device.is_lost() {
            // Existing clients must keep their original device and its error.
            // A previous last release may have timed out on a retained handle.
            // Retry only when the platform and this local handle are all that's left.
            if *users != 0 || device.downgrade().strong_count() > 2 {
                return None;
            }
            drop(device);
            platform
                .let_go_of_device(std::time::Duration::from_secs(5))
                .ok()?;
            device = platform.system_default_device()?;
            if device.is_lost() {
                return None;
            }
        }
        *users += 1;
        Some(Self {
            device,
            poller: OnceLock::new(),
            _release: ReleaseDevice,
        })
    }
}

impl Drop for ReleaseDevice {
    fn drop(&mut self) {
        let mut users = DEVICE_USERS.lock();
        *users -= 1;
        if *users == 0
            && let Err(held) = global_platform().let_go_of_device(std::time::Duration::from_secs(5))
        {
            log::warn!("Vulkan teardown incomplete: {held}");
        }
    }
}

/// Monotonic synthetic non-zero resource ID generator for render-only textures that shaders never
/// sample (where `RtTexture::gpu_resource_id()` is 0, while Objective-C `MTLTexture` expects non-zero).
pub fn next_synthetic_resource_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    (1u64 << 63) | NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Textures and their views share one backing. Only the bounded hot list pins idle imports.
pub struct HostSurfaceHold {
    buffer: RtObj<RtBuffer>,
    escaped: Option<(EscapedCopies, Arc<dyn std::any::Any + Send + Sync>)>,
}

#[derive(Default)]
struct SurfaceCache {
    live: SurfaceIndex<HostSurfaceHold>,
    hot: HotSurfaces<HostSurfaceHold>,
}

impl SurfaceCache {
    fn lookup(&mut self, key: SurfaceKey) -> Option<Arc<HostSurfaceHold>> {
        let hold = self.live.lookup(key)?;
        self.hot.touch(key.surface_id, &hold);
        Some(hold)
    }
}

impl Drop for HostSurfaceHold {
    fn drop(&mut self) {
        if let Some((copies, esc)) = self.escaped.take() {
            copies.remove(&esc);
        }
    }
}

/// Backing metadata for a two-copy `Managed` texture (`cpu_buffer` -> `RtTexture`).
pub struct ManagedTextureBacking {
    pub cpu_buffer: RtObj<RtBuffer>,
    pub layout: LinearLayout,
}

/// Buffer wrapper tracking optional `EscapedCopies` registration on drop.
pub struct M2vBufferObj {
    pub rt: RtObj<RtBuffer>,
    pub escaped: Mutex<Option<(EscapedCopies, Arc<dyn std::any::Any + Send + Sync>)>>,
}

impl Drop for M2vBufferObj {
    fn drop(&mut self) {
        if let Some((copies, esc)) = self.escaped.get_mut().take() {
            copies.remove(&esc);
        }
    }
}

/// Heap wrapper tracking optional `EscapedCopies` registration on drop.
pub struct M2vHeapObj {
    pub rt: RtObj<RtHeap>,
    pub escaped: Option<(EscapedCopies, Arc<dyn std::any::Any + Send + Sync>)>,
}

impl Drop for M2vHeapObj {
    fn drop(&mut self) {
        if let Some((copies, esc)) = self.escaped.take() {
            copies.remove(&esc);
        }
    }
}

/// Texture wrapper carrying optional `IOSurface` ID / shared backing (propagated to views) and `Managed` backing.
pub struct M2vTextureObj {
    pub rt: RtObj<RtTexture>,
    pub iosurface_id: Option<u32>,
    pub shader_writable: bool,
    pub managed: Option<Arc<ManagedTextureBacking>>,
    pub surface_hold: Option<Arc<HostSurfaceHold>>,
}

/// Polymorphic in-process GPU object pointed to directly by `RgfxResource._objId` (`uint64_t`).
pub enum M2vObject {
    Queue(RtObj<RtQueue>),
    Heap(M2vHeapObj),
    Buffer(M2vBufferObj),
    Texture(M2vTextureObj),
    Sampler(RtObj<RtSampler>),
    DepthStencil(RtObj<rt::DepthStencilState>),
    Library(RtObj<RtLibrary>),
    RenderPipeline(RtObj<RtRenderPipeline>),
    ComputePipeline(RtObj<RtComputePipeline>),
    FunctionHandle(RtObj<RtFunctionHandle>),
    FunctionTable(RtObj<RtFunctionTable>),
    Icb(RtObj<RtIcb>),
    Event(RtObj<rt::Event>),
    Fence(RtObj<rt::Fence>),
    SharedEvent(RtObj<rt::SharedEvent>),
}

// All Unix devices in a process share one platform slot. Some exported objects
// (events and fences in particular) do not themselves retain the RtDevice.
static EXPORTED: AtomicUsize = AtomicUsize::new(0);

/// Boxes `obj` onto the heap and returns its non-zero 64-bit pointer handle.
#[inline]
pub fn box_handle(obj: M2vObject) -> u64 {
    EXPORTED.fetch_add(1, Ordering::Relaxed);
    Box::into_raw(Box::new(obj)).addr() as u64
}

/// # Safety
/// The nonzero handle was returned by box_handle and has no further users.
pub(crate) unsafe fn destroy_handle(handle: u64) {
    let ptr = std::ptr::with_exposed_provenance_mut::<M2vObject>(handle as usize);
    // SAFETY: this consumes the caller's unique ownership of the boxed handle.
    drop(unsafe { Box::from_raw(ptr) });
    EXPORTED.fetch_sub(1, Ordering::Release);
}

/// Borrows `&M2vObject` from a 64-bit pointer handle (`0` -> `None`).
///
/// # Safety
/// `handle` must be `0` or a live handle returned by [`box_handle`] not yet destroyed.
#[inline]
pub unsafe fn borrow_handle<'a>(handle: u64) -> Option<&'a M2vObject> {
    if handle == 0 {
        None
    } else {
        let ptr = std::ptr::with_exposed_provenance::<M2vObject>(handle as usize);
        // SAFETY: caller guarantees `ptr` is a live `Box<M2vObject>`.
        Some(unsafe { &*ptr })
    }
}

/// One `IOSurface` write reservation tracked across commit -> post-merge / completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceWriteEntry {
    pub sid: u32,
    pub deferred: bool,
    pub token: Option<u32>,
}

const SYNC_BATCH_STACK_CAP: usize = 16;

/// Kernel `sync_fd` wrapper for `MACHO_REIMS_SURFACE_SYNC_BATCH` (with `ENOTTY` fallback to
/// per-entry `MACHO_REIMS_SURFACE_SYNC_IOCTL`).
pub struct SurfaceSyncFd {
    fd: Option<OwnedFd>,
    batch_unsupported: AtomicBool,
}

impl SurfaceSyncFd {
    pub fn from_raw(fd: i32) -> Self {
        if fd < 0 {
            Self {
                fd: None,
                batch_unsupported: AtomicBool::new(false),
            }
        } else {
            // SAFETY: caller transfers ownership of `fd` from `REIMS_IOGPU_OPEN_SYNC_FD` (`0x207`).
            Self {
                fd: Some(unsafe { OwnedFd::from_raw_fd(fd) }),
                batch_unsupported: AtomicBool::new(false),
            }
        }
    }

    #[inline]
    pub fn is_open(&self) -> bool {
        self.fd.is_some()
    }

    #[inline]
    fn sync(&self, surface_id: u32, mode: u32) -> Result<i32, std::io::Error> {
        let Some(fd) = &self.fd else {
            return Err(std::io::Error::from_raw_os_error(libc::EBADF));
        };
        let req = MachoReimsSurfaceSyncReq { surface_id, mode };
        // SAFETY: `MACHO_REIMS_SURFACE_SYNC_IOCTL` reads 8-byte `MachoReimsSurfaceSyncReq`.
        let rc = unsafe {
            libc::ioctl(
                fd.as_raw_fd(),
                MACHO_REIMS_SURFACE_SYNC_IOCTL,
                &raw const req,
            )
        };
        if rc < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(rc)
        }
    }

    #[inline]
    fn sync_batch_raw(&self, entries: &mut [MachoReimsSurfaceSyncReq]) -> std::io::Result<()> {
        let Some(fd) = &self.fd else {
            return Ok(());
        };
        let count = u32::try_from(entries.len())
            .map_err(|_| std::io::Error::from_raw_os_error(libc::EINVAL))?;
        let mut batch = MachoReimsSurfaceSyncBatch {
            entries_ptr: entries.as_mut_ptr().addr() as u64,
            count,
            failed_index: 0,
        };
        // SAFETY: `MACHO_REIMS_SURFACE_SYNC_BATCH` reads/writes `batch` and mutates `entries`
        // in-place for `count` elements during this synchronous ioctl.
        let rc = unsafe {
            libc::ioctl(
                fd.as_raw_fd(),
                MACHO_REIMS_SURFACE_SYNC_BATCH,
                &raw mut batch,
            )
        };
        if rc < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    pub fn begin_write(&self, surface_id: u32, deferred: bool) -> std::io::Result<Option<u32>> {
        if self.fd.is_none() {
            return Ok(None);
        }
        let mode = if deferred {
            MACHO_REIMS_SURFACE_SYNC_BEGIN_DEFERRED_WRITE
        } else {
            MACHO_REIMS_SURFACE_SYNC_BEGIN_WRITE
        };
        Self::parse_begin_write(self.sync(surface_id, mode))
    }

    #[inline]
    fn parse_begin_write(res: Result<i32, std::io::Error>) -> std::io::Result<Option<u32>> {
        match res {
            Ok(rc) if rc > 0 => Ok(Some(rc as u32)),
            Ok(_) => Err(std::io::Error::from_raw_os_error(libc::EPROTO)),
            Err(error) => match error.raw_os_error() {
                Some(libc::EINVAL | libc::ENOTTY) => Ok(None),
                _ => Err(error),
            },
        }
    }

    pub fn end_write(&self, token: u32, publish: bool) {
        if self.fd.is_none() {
            return;
        }
        let mode = if publish {
            MACHO_REIMS_SURFACE_SYNC_FINISH_WRITE
        } else {
            MACHO_REIMS_SURFACE_SYNC_CANCEL_WRITE
        };
        if let Err(err) = self.sync(token, mode) {
            // The kernel consumes the token even if publishing the seed fails.
            log::error!("IOSurface write retirement failed: {err}");
        }
    }

    #[inline]
    pub fn sync_after_write(&self, surface_id: u32) {
        let _ = self.sync(surface_id, MACHO_REIMS_SURFACE_SYNC_AFTER_WRITE);
    }

    /// Batches `BEFORE_READ` for `read_only_sids` and `BEGIN_WRITE` / `BEGIN_DEFERRED_WRITE` for
    /// `writes` into **1** `MACHO_REIMS_SURFACE_SYNC_BATCH` syscall, storing returned write tokens
    /// into `writes[i].token`. Falls back to per-entry `MACHO_REIMS_SURFACE_SYNC_IOCTL` ONLY on
    /// `ENOTTY`.
    pub fn commit_sync(
        &self,
        read_only_sids: &[u32],
        writes: &mut [SurfaceWriteEntry],
    ) -> std::io::Result<()> {
        if self.fd.is_none() || (read_only_sids.is_empty() && writes.is_empty()) {
            return Ok(());
        }
        Self::commit_sync_with(
            &self.batch_unsupported,
            read_only_sids,
            writes,
            |entries| self.sync_batch_raw(entries),
            |sid, mode| self.sync(sid, mode),
        )
    }

    /// Batches all `FINISH_WRITE` or `CANCEL_WRITE` tokens into **1**
    /// `MACHO_REIMS_SURFACE_SYNC_BATCH` syscall (falling back to per-token ioctl ONLY on `ENOTTY`).
    pub fn retire_tokens_batch(&self, tokens: &[u32], publish: bool) {
        if self.fd.is_none() || tokens.is_empty() {
            return;
        }
        Self::retire_tokens_with(
            &self.batch_unsupported,
            tokens,
            publish,
            |entries| self.sync_batch_raw(entries),
            |sid, mode| self.sync(sid, mode),
        );
    }

    fn commit_sync_with(
        batch_unsupported: &AtomicBool,
        read_only_sids: &[u32],
        writes: &mut [SurfaceWriteEntry],
        mut run_batch: impl FnMut(&mut [MachoReimsSurfaceSyncReq]) -> std::io::Result<()>,
        mut run_single: impl FnMut(u32, u32) -> std::io::Result<i32>,
    ) -> std::io::Result<()> {
        if !batch_unsupported.load(Ordering::Relaxed) {
            let total = read_only_sids.len() + writes.len();
            let mut stack = [MachoReimsSurfaceSyncReq::default(); SYNC_BATCH_STACK_CAP];
            let mut heap = Vec::new();
            let buf: &mut [MachoReimsSurfaceSyncReq] = if total <= SYNC_BATCH_STACK_CAP {
                &mut stack[..total]
            } else {
                heap.resize(total, MachoReimsSurfaceSyncReq::default());
                &mut heap[..]
            };
            for (dst, &sid) in buf[..read_only_sids.len()].iter_mut().zip(read_only_sids) {
                *dst = MachoReimsSurfaceSyncReq {
                    surface_id: sid,
                    mode: MACHO_REIMS_SURFACE_SYNC_BEFORE_READ,
                };
            }
            for (dst, w) in buf[read_only_sids.len()..].iter_mut().zip(writes.iter()) {
                *dst = MachoReimsSurfaceSyncReq {
                    surface_id: w.sid,
                    mode: if w.deferred {
                        MACHO_REIMS_SURFACE_SYNC_BEGIN_DEFERRED_WRITE
                    } else {
                        MACHO_REIMS_SURFACE_SYNC_BEGIN_WRITE
                    },
                };
            }
            match run_batch(buf) {
                Ok(()) => {
                    for (req, w) in buf[read_only_sids.len()..].iter().zip(writes.iter_mut()) {
                        if req.surface_id == 0 {
                            return Err(std::io::Error::from_raw_os_error(libc::EPROTO));
                        }
                        w.token = Some(req.surface_id);
                    }
                    return Ok(());
                }
                Err(err) if err.raw_os_error() == Some(libc::ENOTTY) => {
                    batch_unsupported.store(true, Ordering::Relaxed);
                }
                Err(err) => return Err(err),
            }
        }

        // ENOTTY fallback to per-entry MACHO_REIMS_SURFACE_SYNC_IOCTL.
        for sid in read_only_sids
            .iter()
            .copied()
            .chain(writes.iter().map(|w| w.sid))
        {
            if let Err(err) = run_single(sid, MACHO_REIMS_SURFACE_SYNC_BEFORE_READ)
                && err.raw_os_error() != Some(libc::ENOTTY)
            {
                return Err(err);
            }
        }
        for i in 0..writes.len() {
            let mode = if writes[i].deferred {
                MACHO_REIMS_SURFACE_SYNC_BEGIN_DEFERRED_WRITE
            } else {
                MACHO_REIMS_SURFACE_SYNC_BEGIN_WRITE
            };
            match Self::parse_begin_write(run_single(writes[i].sid, mode)) {
                Ok(tok) => writes[i].token = tok,
                Err(err) => {
                    for prev in &mut writes[..i] {
                        if let Some(tok) = prev.token.take() {
                            let _ = run_single(tok, MACHO_REIMS_SURFACE_SYNC_CANCEL_WRITE);
                        }
                    }
                    return Err(err);
                }
            }
        }
        Ok(())
    }

    fn retire_tokens_with(
        batch_unsupported: &AtomicBool,
        tokens: &[u32],
        publish: bool,
        mut run_batch: impl FnMut(&mut [MachoReimsSurfaceSyncReq]) -> std::io::Result<()>,
        mut run_single: impl FnMut(u32, u32) -> std::io::Result<i32>,
    ) {
        let mode = if publish {
            MACHO_REIMS_SURFACE_SYNC_FINISH_WRITE
        } else {
            MACHO_REIMS_SURFACE_SYNC_CANCEL_WRITE
        };
        if !batch_unsupported.load(Ordering::Relaxed) {
            let total = tokens.len();
            let mut stack = [MachoReimsSurfaceSyncReq::default(); SYNC_BATCH_STACK_CAP];
            let mut heap = Vec::new();
            let buf: &mut [MachoReimsSurfaceSyncReq] = if total <= SYNC_BATCH_STACK_CAP {
                &mut stack[..total]
            } else {
                heap.resize(total, MachoReimsSurfaceSyncReq::default());
                &mut heap[..]
            };
            for (dst, &tok) in buf.iter_mut().zip(tokens) {
                *dst = MachoReimsSurfaceSyncReq {
                    surface_id: tok,
                    mode,
                };
            }
            match run_batch(buf) {
                Ok(()) => return,
                Err(err) if err.raw_os_error() == Some(libc::ENOTTY) => {
                    batch_unsupported.store(true, Ordering::Relaxed);
                }
                Err(err) => {
                    log::error!("IOSurface batched write retirement failed: {err}");
                    return;
                }
            }
        }

        for &tok in tokens {
            if let Err(err) = run_single(tok, mode) {
                log::error!("IOSurface write retirement failed: {err}");
            }
        }
    }
}

/// Per-`RgfxMetalDevice` state in `libm2v_unix.so`.
///
/// Note that `rt_device` is opened **lazily** on the first GPU object/queue call, so processes
/// that only call `MTLCreateSystemDefaultDevice()` to inspect capability flags pay zero Vulkan
/// instance/device initialization overhead!
pub struct M2vDevice {
    pub sync_fd: Arc<SurfaceSyncFd>,
    pub callbacks: Arc<CallbackQueue>,
    pub escapes: EscapedCopies,
    surfaces: Mutex<SurfaceCache>,
    pub library_cache: Mutex<HashMap<([u8; 32], u64), RtObj<RtLibrary>>>,
    // Poller, surfaces, libraries and their GPU handles must go first.
    rt_device: RwLock<Option<DeviceLease>>,
}

impl M2vDevice {
    pub fn new(sync_fd: i32) -> Option<Self> {
        let callbacks = Arc::new(CallbackQueue::new());
        Some(Self {
            sync_fd: Arc::new(SurfaceSyncFd::from_raw(sync_fd)),
            callbacks,
            escapes: EscapedCopies::default(),
            surfaces: Mutex::new(SurfaceCache::default()),
            library_cache: Mutex::new(HashMap::new()),
            rt_device: RwLock::new(None),
        })
    }

    /// Resource creation pins this generation until it publishes the handle.
    /// Encoders and completion handlers operate on their own objects without this lock.
    #[inline]
    pub fn ensure_rt(&self) -> Option<MappedRwLockReadGuard<'_, DeviceLease>> {
        if let Ok(lease) = RwLockReadGuard::try_map(self.rt_device.read(), Option::as_ref) {
            return Some(lease);
        }
        let mut slot = self.rt_device.write();
        if slot.is_none() {
            *slot = Some(DeviceLease::acquire()?);
        }
        RwLockReadGuard::try_map(RwLockWriteGuard::downgrade(slot), Option::as_ref).ok()
    }

    /// Metal can cache the public device after every client queue has gone.
    /// Never attach a replacement queue to objects from a lost Vulkan device.
    pub(crate) fn queue_device(&self) -> Option<MappedRwLockReadGuard<'_, DeviceLease>> {
        let current = self.ensure_rt()?;
        if !current.is_lost() {
            return Some(current);
        }
        drop(current);
        let mut slot = self.rt_device.try_write()?;
        if let Some(old) = slot.as_ref()
            && old.is_lost()
        {
            if EXPORTED.load(Ordering::Acquire) != 0 {
                return None;
            }
            // Drop idle imports outside the cache lock. An in-flight command buffer
            // or a second wrapper still pins the device beyond this slot and the platform.
            let retired = std::mem::take(&mut *self.surfaces.lock());
            drop(retired);
            self.library_cache.lock().clear();
            if old.downgrade().strong_count() != 2 {
                return None;
            }
            drop(slot.take());
        }
        drop(slot);
        self.ensure_rt()
    }

    /// Import and validate a plane outside the cache lock. A concurrent creator can win
    /// publication while the driver runs. In that case remake our plane over its buffer so
    /// both views share the same hazard tracking and, for a mirror, the same storage.
    pub(crate) fn surface_texture(
        &self,
        key: SurfaceKey,
        import: impl FnOnce() -> Option<RtObj<RtBuffer>>,
        plane: impl Fn(&RtObj<RtBuffer>) -> Option<RtObj<RtTexture>>,
    ) -> Option<(Arc<HostSurfaceHold>, RtObj<RtTexture>)> {
        let cached = self.surfaces.lock().lookup(key);
        if let Some(hold) = cached {
            #[cfg(feature = "surface-stats")]
            surface_stats::HITS.record(key.alloc_size);
            let tex = plane(&hold.buffer)?;
            return Some((hold, tex));
        }

        #[cfg(feature = "surface-stats")]
        surface_stats::MISSES.record(key.alloc_size);
        let buffer = import()?;
        let tex = plane(&buffer)?;
        let escaped = buffer.escaped_copy();
        let mut retired = Vec::new();
        let mut cache = self.surfaces.lock();
        if let Some(winner) = cache.lookup(key) {
            drop(cache);
            #[cfg(feature = "surface-stats")]
            surface_stats::RACES.record(key.alloc_size);
            drop(tex);
            drop(buffer);
            let tex = plane(&winner.buffer)?;
            return Some((winner, tex));
        }

        #[cfg(feature = "surface-stats")]
        if escaped.is_some() {
            surface_stats::MIRRORS.record(key.alloc_size);
        } else {
            surface_stats::SHARED.record(key.alloc_size);
        }
        let escaped = escaped.map(|esc| {
            self.escapes.add(&esc);
            (self.escapes.clone(), esc)
        });
        let hold = Arc::new(HostSurfaceHold { buffer, escaped });
        cache.live.insert(key, &hold);
        let was_empty = cache.hot.is_empty();
        cache.hot.insert(key, &hold, &mut retired);
        let schedule = was_empty && !cache.hot.is_empty();
        drop(cache);
        if schedule {
            self.callbacks.schedule_trim();
        }
        Some((hold, tex))
    }

    pub(crate) fn wait_callbacks(&self, out: &mut [M2vCallbackEvent], timeout_ms: i32) -> i32 {
        self.callbacks.wait(out, timeout_ms, || {
            let mut retired = Vec::new();
            let mut cache = self.surfaces.lock();
            cache.hot.trim(&mut retired);
            let remaining = !cache.hot.is_empty();
            drop(cache);
            // The last reference may enqueue a deallocator on this same channel.
            drop(retired);
            remaining
        })
    }

    pub fn evict_surface(&self, surface_id: u32) {
        let mut retired = Vec::new();
        let mut cache = self.surfaces.lock();
        cache.live.evict(surface_id);
        cache.hot.evict(surface_id, &mut retired);
        drop(cache);
    }
}

impl Drop for M2vDevice {
    fn drop(&mut self) {
        self.callbacks.shutdown();
        self.surfaces.get_mut().hot = HotSurfaces::default();
        self.library_cache.lock().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_sync_batch_commits_and_retires_in_one_call_each() {
        let unsupported = AtomicBool::new(false);
        let mut batch_calls = 0usize;
        let mut single_calls = 0usize;
        let reads = [11u32, 22u32];
        let mut writes = [
            SurfaceWriteEntry {
                sid: 33,
                deferred: false,
                token: None,
            },
            SurfaceWriteEntry {
                sid: 44,
                deferred: true,
                token: None,
            },
        ];
        SurfaceSyncFd::commit_sync_with(
            &unsupported,
            &reads,
            &mut writes,
            |entries| {
                batch_calls += 1;
                assert_eq!(
                    entries,
                    &mut [
                        MachoReimsSurfaceSyncReq {
                            surface_id: 11,
                            mode: MACHO_REIMS_SURFACE_SYNC_BEFORE_READ
                        },
                        MachoReimsSurfaceSyncReq {
                            surface_id: 22,
                            mode: MACHO_REIMS_SURFACE_SYNC_BEFORE_READ
                        },
                        MachoReimsSurfaceSyncReq {
                            surface_id: 33,
                            mode: MACHO_REIMS_SURFACE_SYNC_BEGIN_WRITE
                        },
                        MachoReimsSurfaceSyncReq {
                            surface_id: 44,
                            mode: MACHO_REIMS_SURFACE_SYNC_BEGIN_DEFERRED_WRITE
                        },
                    ]
                );
                entries[2].surface_id = 5001;
                entries[3].surface_id = 5002;
                Ok(())
            },
            |_, _| {
                single_calls += 1;
                Ok(0)
            },
        )
        .unwrap();
        assert_eq!(batch_calls, 1);
        assert_eq!(single_calls, 0);
        assert!(!unsupported.load(Ordering::Relaxed));
        assert_eq!(writes[0].token, Some(5001));
        assert_eq!(writes[1].token, Some(5002));

        let mut retire_batches = 0usize;
        SurfaceSyncFd::retire_tokens_with(
            &unsupported,
            &[5001, 5002],
            true,
            |entries| {
                retire_batches += 1;
                assert_eq!(
                    entries,
                    &mut [
                        MachoReimsSurfaceSyncReq {
                            surface_id: 5001,
                            mode: MACHO_REIMS_SURFACE_SYNC_FINISH_WRITE
                        },
                        MachoReimsSurfaceSyncReq {
                            surface_id: 5002,
                            mode: MACHO_REIMS_SURFACE_SYNC_FINISH_WRITE
                        },
                    ]
                );
                Ok(())
            },
            |_, _| {
                single_calls += 1;
                Ok(0)
            },
        );
        assert_eq!(retire_batches, 1);
        assert_eq!(single_calls, 0);
    }

    #[test]
    fn surface_sync_batch_falls_back_cleanly_on_enotty() {
        let unsupported = AtomicBool::new(false);
        let mut batch_calls = 0usize;
        let mut singles = Vec::new();
        let reads = [7u32];
        let mut writes = [
            SurfaceWriteEntry {
                sid: 8,
                deferred: false,
                token: None,
            },
            SurfaceWriteEntry {
                sid: 9,
                deferred: true,
                token: None,
            },
        ];
        SurfaceSyncFd::commit_sync_with(
            &unsupported,
            &reads,
            &mut writes,
            |_| {
                batch_calls += 1;
                Err(std::io::Error::from_raw_os_error(libc::ENOTTY))
            },
            |sid, mode| {
                singles.push((sid, mode));
                match mode {
                    MACHO_REIMS_SURFACE_SYNC_BEGIN_WRITE => Ok(801),
                    MACHO_REIMS_SURFACE_SYNC_BEGIN_DEFERRED_WRITE => Ok(902),
                    _ => Ok(0),
                }
            },
        )
        .unwrap();
        assert_eq!(batch_calls, 1);
        assert!(unsupported.load(Ordering::Relaxed));
        assert_eq!(writes[0].token, Some(801));
        assert_eq!(writes[1].token, Some(902));
        assert_eq!(
            singles,
            vec![
                (7, MACHO_REIMS_SURFACE_SYNC_BEFORE_READ),
                (8, MACHO_REIMS_SURFACE_SYNC_BEFORE_READ),
                (9, MACHO_REIMS_SURFACE_SYNC_BEFORE_READ),
                (8, MACHO_REIMS_SURFACE_SYNC_BEGIN_WRITE),
                (9, MACHO_REIMS_SURFACE_SYNC_BEGIN_DEFERRED_WRITE),
            ]
        );

        singles.clear();
        SurfaceSyncFd::retire_tokens_with(
            &unsupported,
            &[801, 902],
            false,
            |_| {
                batch_calls += 1;
                Ok(())
            },
            |sid, mode| {
                singles.push((sid, mode));
                Ok(0)
            },
        );
        // Cached ENOTTY skips further wasted batch attempts.
        assert_eq!(batch_calls, 1);
        assert_eq!(
            singles,
            vec![
                (801, MACHO_REIMS_SURFACE_SYNC_CANCEL_WRITE),
                (902, MACHO_REIMS_SURFACE_SYNC_CANCEL_WRITE),
            ]
        );
    }

    #[test]
    fn surface_read_failure_stops_submission_before_reserving_outputs() {
        for legacy in [false, true] {
            for read_only in [false, true] {
                let mut writes = [SurfaceWriteEntry {
                    sid: 8,
                    deferred: false,
                    token: None,
                }];
                let error = SurfaceSyncFd::commit_sync_with(
                    &AtomicBool::new(legacy),
                    &[7],
                    if read_only { &mut [] } else { &mut writes },
                    |entries| {
                        assert!(!legacy);
                        assert_eq!(entries[0].mode, MACHO_REIMS_SURFACE_SYNC_BEFORE_READ);
                        Err(std::io::Error::from_raw_os_error(libc::ETIMEDOUT))
                    },
                    |sid, mode| {
                        assert!(legacy);
                        assert_eq!((sid, mode), (7, MACHO_REIMS_SURFACE_SYNC_BEFORE_READ));
                        Err(std::io::Error::from_raw_os_error(libc::ETIMEDOUT))
                    },
                )
                .unwrap_err();
                assert_eq!(error.raw_os_error(), Some(libc::ETIMEDOUT));
                assert!(writes[0].token.is_none());
            }
        }
    }

    #[test]
    fn real_pipe_fd_enotty_fallback_never_errors() {
        let mut fds = [-1i32; 2];
        // SAFETY: `pipe` initializes `fds` with two valid descriptors.
        assert_eq!(unsafe { libc::pipe(fds.as_mut_ptr()) }, 0);
        // SAFETY: close unused write end immediately.
        unsafe {
            libc::close(fds[1]);
        }
        let sync_fd = SurfaceSyncFd::from_raw(fds[0]);
        let mut writes = [SurfaceWriteEntry {
            sid: 100,
            deferred: false,
            token: None,
        }];
        sync_fd.commit_sync(&[99], &mut writes).unwrap();
        assert_eq!(writes[0].token, None);
    }

    #[test]
    #[ignore = "requires a supported Vulkan GPU and exclusive use of the process device"]
    fn last_user_tears_down_the_shared_device_and_allows_reopening() {
        let lazy = M2vDevice::new(-1).unwrap();
        assert!(lazy.rt_device.read().is_none());
        for _ in 0..2 {
            let first = M2vDevice::new(-1).unwrap();
            let rt = first.ensure_rt().unwrap();
            let weak = rt.downgrade();
            let counters = rt.rt().counters();
            drop(rt);
            let peer = std::thread::spawn(|| {
                let other = M2vDevice::new(-1).unwrap();
                drop(other.ensure_rt().unwrap());
                other
            })
            .join()
            .unwrap();
            assert!(weak.ptr_eq(&peer.ensure_rt().unwrap().downgrade()));
            drop(first);
            assert!(weak.ptr_eq(&peer.ensure_rt().unwrap().downgrade()));
            drop(peer);
            assert_eq!(weak.strong_count(), 0);
            assert_eq!(counters.gauges(), rt::Gauges::default());
        }

        // The first failed admission must not poison the lazy wrapper. Old
        // clients still observe the loss until they give up their handles.
        let first = M2vDevice::new(-1).unwrap();
        let peer = M2vDevice::new(-1).unwrap();
        let old = first.ensure_rt().unwrap();
        let weak = old.downgrade();
        let counters = old.rt().counters();
        assert!(weak.ptr_eq(&peer.ensure_rt().unwrap().downgrade()));
        old.rt().report_loss(rt::DeviceLoss {
            call: "vkQueuePresentKHR",
            result: ash::vk::Result::ERROR_DEVICE_LOST,
            fault: None,
        });
        drop(old);
        assert!(lazy.ensure_rt().is_none());
        drop(first);
        assert!(peer.ensure_rt().unwrap().is_lost());
        assert!(lazy.ensure_rt().is_none());
        drop(peer);
        assert_eq!(weak.strong_count(), 0);
        assert_eq!(counters.gauges(), rt::Gauges::default());
        let fresh = lazy.ensure_rt().unwrap();
        assert!(!fresh.is_lost());
        assert!(!weak.ptr_eq(&fresh.downgrade()));
    }

    #[test]
    #[ignore = "requires a supported Vulkan GPU and exclusive use of the process device"]
    fn a_cached_device_reopens_only_after_its_old_objects_are_gone() {
        let dev = M2vDevice::new(-1).unwrap();
        let old = dev.ensure_rt().unwrap();
        let weak = old.downgrade();
        let counters = old.rt().counters();
        let event = old.rt().new_shared_event().unwrap();
        let handle = box_handle(M2vObject::SharedEvent(RtObj::new(event)));
        old.rt().report_loss(rt::DeviceLoss {
            call: "vkQueueSubmit2",
            result: ash::vk::Result::ERROR_DEVICE_LOST,
            fault: None,
        });
        drop(old);
        assert!(dev.queue_device().is_none());
        assert!(weak.ptr_eq(&dev.ensure_rt().unwrap().downgrade()));
        // SAFETY: the test owns the sole exported handle and has no borrowers.
        unsafe { destroy_handle(handle) };
        let new = dev.queue_device().unwrap();
        assert_eq!(weak.strong_count(), 0);
        assert_eq!(counters.gauges(), rt::Gauges::default());
        assert!(!new.is_lost());
        assert!(!weak.ptr_eq(&new.downgrade()));
    }
}
