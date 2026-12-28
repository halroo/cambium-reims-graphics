// SPDX-License-Identifier: MIT
//! Direct in-process command buffer, render encoder, compute encoder, and blit encoder FFI calls
//! over `RtPlatform`, with zero RGFX op-stream serialization, zero per-command encoder locks,
//! zero `EncoderNames` tracking, and zero `RenderCmd`/`ComputeCmd`/`BlitCmd` enum boxing.

use std::sync::Arc;

use parking_lot::Mutex;
use reims_vgpu_graphics::ops::compute::{
    RgfxComputeBufferBinding, RgfxComputeBufferStrideBinding, RgfxComputeHeapBinding,
    RgfxComputeResourceRef, RgfxComputeSamplerBinding, RgfxComputeSamplerLodBinding,
    RgfxComputeTextureBinding, RgfxComputeVisibleFunctionTableBinding,
};
use reims_vgpu_graphics::ops::render::{
    RgfxBufferBinding, RgfxBufferStrideBinding, RgfxHeapBinding, RgfxResourceBinding,
    RgfxSamplerBinding, RgfxSamplerLodBinding, RgfxScissorRectElem, RgfxTextureBinding,
    RgfxViewMapping, RgfxViewportElem,
};
use reims_vgpu_graphics::ops::{
    RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT, RGFX_PASS_FLAG_RT_ARRAY_LENGTH,
    RGFX_PASS_FLAG_RT_SIZE, RGFX_PASS_MAX_SAMPLE_POSITIONS, RgfxRenderPassColorAttachment,
    RgfxRenderPassDesc, RgfxRenderPassSamplePositions, RgfxRenderPassVisibility,
};
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::platform::Platform as _;
use reims_vgpu_vulkan::core::platform::blit::ResourceRef;
use reims_vgpu_vulkan::core::platform::command::{CommandBuffer as _, CommandQueue as _};
use reims_vgpu_vulkan::core::platform::descriptor::RenderPassDescriptor as _;
use reims_vgpu_vulkan::core::platform::event::EventRef;
use reims_vgpu_vulkan::core::platform::render::VertexDraw;
use reims_vgpu_vulkan::core::platform::types::{
    ClearColor, MtlOrigin, MtlRegion, MtlSamplePosition, MtlScissorRect, MtlSize, MtlViewport,
    NsRange,
};
use reims_vgpu_vulkan::core::platform::values::{
    ColorAttachmentSet, DepthAttachmentSet, PassSet, StencilAttachmentSet,
};
use reims_vgpu_vulkan::core::raise::OnFault;
use reims_vgpu_vulkan::rt_platform::{
    RtBlitEncoder, RtBuffer, RtCommandBuffer, RtComputeEncoder, RtHeap, RtObj, RtRenderEncoder,
    RtSampler,
};

use crate::device::{
    CallbackQueue, M2vDevice, M2vObject, M2vTextureObj, SurfaceSyncFd, SurfaceWriteEntry,
    borrow_handle, global_platform,
};
use crate::ffi_types::{
    M2V_CB_COMPLETED, M2V_CB_SCHEDULED, M2V_STAGE_FRAGMENT, M2V_STAGE_MESH, M2V_STAGE_OBJECT,
    M2V_STAGE_TILE, M2V_STAGE_VERTEX, M2vCallbackEvent, M2vVertexDraw,
};

/// Lock-free inline storage for unique `IOSurface` IDs touched during single-threaded command
/// buffer encoding (zero heap allocation up to 8 distinct surfaces).
#[derive(Clone, Debug)]
pub struct InlineSurfaces {
    inline: [u32; 8],
    inline_len: u8,
    overflow: Vec<u32>,
}

impl Default for InlineSurfaces {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl InlineSurfaces {
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [0; 8],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inline_len == 0
    }

    #[inline]
    pub fn len(&self) -> usize {
        usize::from(self.inline_len) + self.overflow.len()
    }

    #[inline]
    pub fn contains(&self, id: u32) -> bool {
        let n = usize::from(self.inline_len);
        self.inline[..n].contains(&id) || (n == 8 && self.overflow.contains(&id))
    }

    #[inline]
    pub fn insert(&mut self, id: u32) {
        if self.contains(id) {
            return;
        }
        let n = usize::from(self.inline_len);
        if n < 8 {
            self.inline[n] = id;
            self.inline_len += 1;
        } else {
            self.overflow.push(id);
        }
    }

    #[inline]
    pub fn remove(&mut self, id: u32) -> bool {
        let n = usize::from(self.inline_len);
        if let Some(pos) = self.inline[..n].iter().position(|&x| x == id) {
            if let Some(promoted) = self.overflow.pop() {
                self.inline[pos] = promoted;
            } else {
                self.inline[pos] = self.inline[n - 1];
                self.inline_len -= 1;
            }
            return true;
        }
        if n == 8
            && let Some(pos) = self.overflow.iter().position(|&x| x == id)
        {
            self.overflow.swap_remove(pos);
            return true;
        }
        false
    }

    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        self.overflow.clear();
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.inline[..usize::from(self.inline_len)]
            .iter()
            .copied()
            .chain(self.overflow.iter().copied())
    }

    #[inline]
    fn with_slice<R>(&self, f: impl FnOnce(&[u32]) -> R) -> R {
        let n = usize::from(self.inline_len);
        if self.overflow.is_empty() {
            f(&self.inline[..n])
        } else {
            let mut all = Vec::with_capacity(n + self.overflow.len());
            all.extend_from_slice(&self.inline[..n]);
            all.extend_from_slice(&self.overflow);
            f(&all)
        }
    }
}

/// Direct command buffer state owned by `RgfxCommandBuffer` / `RgfxEncoder`.
pub struct M2vCmdBuf {
    pub rt: RtObj<RtCommandBuffer>,
    pub sync_fd: Arc<SurfaceSyncFd>,
    pub callbacks: Arc<CallbackQueue>,
    pub read_surfaces: InlineSurfaces,
    written_surfaces: InlineSurfaces,
    ever_wrote_surfaces: InlineSurfaces,
    pending_writes: Option<Arc<Mutex<PendingWrites>>>,
    behind_external_wait: bool,
}

// A surface becomes readable at its first publication. Keeping a second
// reservation through a later event wait could block the consumer producing
// that event. Subsequent prefixes still publish their own seed and damage.
struct PendingWrites {
    fd: Arc<SurfaceSyncFd>,
    entries: Vec<SurfaceWriteEntry>,
}

impl PendingWrites {
    fn commit_sync(&mut self, read_only: &InlineSurfaces) -> std::io::Result<()> {
        read_only.with_slice(|reads| self.fd.commit_sync(reads, &mut self.entries))
    }

    fn publish_batch(&mut self, sids: &InlineSurfaces) {
        let mut stack_tokens = [0u32; 16];
        let mut stack_len = 0usize;
        let mut overflow_tokens = Vec::new();
        for sid in sids.iter() {
            if let Some(index) = self.entries.iter().position(|entry| entry.sid == sid)
                && let Some(token) = self.entries.swap_remove(index).token
            {
                if stack_len < stack_tokens.len() {
                    stack_tokens[stack_len] = token;
                    stack_len += 1;
                } else {
                    if overflow_tokens.is_empty() {
                        overflow_tokens.extend_from_slice(&stack_tokens);
                    }
                    overflow_tokens.push(token);
                }
            } else {
                // Includes kernels predating write reservations or second publications after an
                // intermediate external signal already retired the initial reservation token.
                self.fd.sync_after_write(sid);
            }
        }
        if !overflow_tokens.is_empty() {
            self.fd.retire_tokens_batch(&overflow_tokens, true);
        } else if stack_len > 0 {
            self.fd.retire_tokens_batch(&stack_tokens[..stack_len], true);
        }
    }

    fn cancel(&mut self) {
        if self.entries.is_empty() {
            return;
        }
        let mut stack_tokens = [0u32; 16];
        let mut stack_len = 0usize;
        let mut overflow_tokens = Vec::new();
        for entry in self.entries.drain(..) {
            if let Some(token) = entry.token {
                if stack_len < stack_tokens.len() {
                    stack_tokens[stack_len] = token;
                    stack_len += 1;
                } else {
                    if overflow_tokens.is_empty() {
                        overflow_tokens.extend_from_slice(&stack_tokens);
                    }
                    overflow_tokens.push(token);
                }
            }
        }
        if !overflow_tokens.is_empty() {
            self.fd.retire_tokens_batch(&overflow_tokens, false);
        } else if stack_len > 0 {
            self.fd
                .retire_tokens_batch(&stack_tokens[..stack_len], false);
        }
    }
}

impl Drop for PendingWrites {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl M2vCmdBuf {
    #[inline]
    pub fn note_read(&mut self, sid: Option<u32>) {
        let Some(id) = sid else {
            return;
        };
        if !self.ever_wrote_surfaces.contains(id) {
            self.read_surfaces.insert(id);
        }
    }

    #[inline]
    pub fn note_write(&mut self, sid: Option<u32>) {
        let Some(id) = sid else {
            return;
        };
        self.read_surfaces.remove(id);
        self.ever_wrote_surfaces.insert(id);
        self.written_surfaces.insert(id);
    }

    // A following external signal must publish this prefix only. Writes to the
    // same surface after the signal belong to a new visibility interval.
    fn seal_surface_writes(&mut self) {
        if self.written_surfaces.is_empty() {
            return;
        }
        let writes = std::mem::take(&mut self.written_surfaces);
        // CPU locks still need publication. A future producer can depend
        // on current scanout, so exclude deferred writes from that wait.
        let deferred = self.behind_external_wait;
        let pending = self
            .pending_writes
            .get_or_insert_with(|| {
                Arc::new(Mutex::new(PendingWrites {
                    fd: Arc::clone(&self.sync_fd),
                    entries: Vec::with_capacity(writes.len()),
                }))
            })
            .clone();
        {
            let mut state = pending.lock();
            for sid in writes.iter() {
                if !state.entries.iter().any(|entry| entry.sid == sid) {
                    state.entries.push(SurfaceWriteEntry {
                        sid,
                        deferred,
                        token: None,
                    });
                }
            }
        }
        self.rt.add_post_merge_sync(move || {
            pending.lock().publish_batch(&writes);
        });
    }

    #[inline]
    pub fn note_tex_bound(&mut self, tex: &M2vTextureObj) {
        if tex.shader_writable {
            self.note_write(tex.iosurface_id);
        } else {
            self.note_read(tex.iosurface_id);
        }
    }
}

/// Active direct unboxed render encoder handle.
pub struct M2vRenderEnc {
    pub rt: RtRenderEncoder,
    pub cb: *mut M2vCmdBuf,
}

/// Active direct unboxed compute encoder handle.
pub struct M2vComputeEnc {
    pub rt: RtComputeEncoder,
    pub cb: *mut M2vCmdBuf,
}

/// Active direct unboxed blit encoder handle.
pub struct M2vBlitEnc {
    pub rt: RtBlitEncoder,
    pub cb: *mut M2vCmdBuf,
}

#[inline]
unsafe fn get_buffer<'a>(h: u64) -> Option<&'a RtObj<RtBuffer>> {
    match unsafe { borrow_handle(h) } {
        Some(M2vObject::Buffer(b)) => Some(&b.rt),
        _ => None,
    }
}

#[inline]
unsafe fn get_texture_obj<'a>(h: u64) -> Option<&'a M2vTextureObj> {
    match unsafe { borrow_handle(h) } {
        Some(M2vObject::Texture(t)) => Some(t),
        _ => None,
    }
}

#[inline]
unsafe fn get_sampler<'a>(h: u64) -> Option<&'a RtObj<RtSampler>> {
    match unsafe { borrow_handle(h) } {
        Some(M2vObject::Sampler(s)) => Some(s),
        _ => None,
    }
}

#[inline]
unsafe fn get_heap<'a>(h: u64) -> Option<&'a RtObj<RtHeap>> {
    match unsafe { borrow_handle(h) } {
        Some(M2vObject::Heap(hp)) => Some(&hp.rt),
        _ => None,
    }
}

#[inline]
unsafe fn note_resource_surface(h: u64, cb: &mut M2vCmdBuf, usage: u64) {
    if let Some(M2vObject::Texture(t)) = unsafe { borrow_handle(h) } {
        if usage & 0x2 != 0 {
            cb.note_write(t.iosurface_id);
        } else {
            cb.note_read(t.iosurface_id);
        }
    }
}

#[inline]
unsafe fn get_resource_ref_pure<'a>(h: u64) -> Option<ResourceRef<'a, RtPlatform>> {
    match unsafe { borrow_handle(h) }? {
        M2vObject::Buffer(b) => Some(ResourceRef::Buffer(&b.rt)),
        M2vObject::Texture(t) => Some(ResourceRef::Texture(&t.rt)),
        M2vObject::Icb(icb) => Some(ResourceRef::Icb(icb)),
        _ => None,
    }
}

#[inline]
unsafe fn inline_bytes_slice<'a>(bytes: *const libc::c_void, length: u64) -> Option<&'a [u8]> {
    if length == 0 {
        return Some(&[]);
    }
    if bytes.is_null() {
        return None;
    }
    let len = usize::try_from(length).ok()?;
    // SAFETY: caller provides `bytes..bytes + len` live for this synchronous FFI call.
    Some(unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), len) })
}

/* --- Command Buffer Lifecycle & Sync --- */

pub unsafe extern "C" fn cmdbuf_create(dev: *mut M2vDevice, queue_handle: u64) -> *mut M2vCmdBuf {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return std::ptr::null_mut();
    };
    let Some(M2vObject::Queue(q)) = (unsafe { borrow_handle(queue_handle) }) else {
        return std::ptr::null_mut();
    };
    let Ok(Some(cb)) = q.command_buffer(OnFault::Return) else {
        return std::ptr::null_mut();
    };
    if reims_vgpu_vulkan::rt_platform::copied::live_count() != 0 {
        cb.reaches_escaped(&dev.escapes);
    }
    Box::into_raw(Box::new(M2vCmdBuf {
        rt: cb,
        sync_fd: Arc::clone(&dev.sync_fd),
        callbacks: Arc::clone(&dev.callbacks),
        read_surfaces: InlineSurfaces::new(),
        written_surfaces: InlineSurfaces::new(),
        ever_wrote_surfaces: InlineSurfaces::new(),
        pending_writes: None,
        behind_external_wait: false,
    }))
}

pub unsafe extern "C" fn cmdbuf_destroy(cb: *mut M2vCmdBuf) {
    if !cb.is_null() {
        // SAFETY: `cb` was created by `cmdbuf_create` and is destroyed once.
        drop(unsafe { Box::from_raw(cb) });
    }
}

pub unsafe extern "C" fn cmdbuf_signal_event(cb: *mut M2vCmdBuf, event_handle: u64, value: u64) {
    let Some(cb) = (unsafe { cb.as_mut() }) else {
        return;
    };
    let ev_ref: Option<EventRef<'_, RtPlatform>> = match unsafe { borrow_handle(event_handle) } {
        Some(M2vObject::Event(e)) => Some(EventRef::Event(e)),
        Some(M2vObject::SharedEvent(se)) => Some(EventRef::Shared(se)),
        _ => None,
    };
    if let Some(EventRef::Shared(event)) = &ev_ref
        && metal2vulkan_runtime::SharedEvent::has_external_timeline(event)
    {
        cb.seal_surface_writes();
    }
    let _ = cb.rt.encode_signal(ev_ref, value);
}

pub unsafe extern "C" fn cmdbuf_wait_event(cb: *mut M2vCmdBuf, event_handle: u64, value: u64) {
    let Some(cb) = (unsafe { cb.as_mut() }) else {
        return;
    };
    let ev_ref: Option<EventRef<'_, RtPlatform>> = match unsafe { borrow_handle(event_handle) } {
        Some(M2vObject::Event(e)) => Some(EventRef::Event(e)),
        Some(M2vObject::SharedEvent(se)) => Some(EventRef::Shared(se)),
        _ => None,
    };
    if let Some(EventRef::Shared(event)) = &ev_ref
        && metal2vulkan_runtime::SharedEvent::has_external_timeline(event)
        && metal2vulkan_runtime::SharedEvent::signaled_value(event) < value
    {
        cb.behind_external_wait = true;
    }
    let _ = cb.rt.encode_wait(ev_ref, value);
}

pub unsafe extern "C" fn cmdbuf_add_scheduled_cookie(cb: *mut M2vCmdBuf, cookie: u64) {
    let Some(cb) = (unsafe { cb.as_ref() }) else {
        return;
    };
    if cookie == 0 {
        return;
    }
    let cbq = Arc::clone(&cb.callbacks);
    let _ = cb.rt.add_scheduled_handler(
        OnFault::Return,
        Box::new(move || {
            cbq.push(M2vCallbackEvent {
                kind: M2V_CB_SCHEDULED,
                status: 3,
                cookie,
                value: 0,
                gpu_start_ns: 0,
                gpu_end_ns: 0,
            });
        }),
    );
}

pub unsafe extern "C" fn cmdbuf_add_completed_cookie(cb: *mut M2vCmdBuf, cookie: u64) {
    let Some(cb) = (unsafe { cb.as_ref() }) else {
        return;
    };
    if cookie == 0 {
        return;
    }
    let cbq = Arc::clone(&cb.callbacks);
    let _ = cb.rt.add_completed_handler(
        OnFault::Return,
        Box::new(move |info| {
            let err_code = info
                .error
                .as_ref()
                .and_then(|e| u64::try_from(e.code).ok())
                .unwrap_or(0);
            let (gpu_start_ns, gpu_end_ns) = info.gpu_times_ns.unwrap_or((0, 0));
            cbq.push(M2vCallbackEvent {
                kind: M2V_CB_COMPLETED,
                status: u32::try_from(info.status.0).unwrap_or(4),
                cookie,
                value: err_code,
                gpu_start_ns,
                gpu_end_ns,
            });
        }),
    );
}

pub unsafe extern "C" fn cmdbuf_note_surface_write(cb: *mut M2vCmdBuf, surface_id: u32) {
    if let Some(cb) = unsafe { cb.as_mut() }
        && surface_id != 0
    {
        cb.note_write(Some(surface_id));
    }
}

pub unsafe extern "C" fn cmdbuf_commit(cb: *mut M2vCmdBuf) -> i32 {
    let Some(cb) = (unsafe { cb.as_mut() }) else {
        return 0;
    };
    use metal2vulkan_runtime::CommandBufferStatus::{Enqueued, NotEnqueued};
    // Zero-IOSurface fast path: 0 allocations, 0 locks, 0 syscalls.
    if cb.read_surfaces.is_empty()
        && cb.written_surfaces.is_empty()
        && cb.pending_writes.is_none()
    {
        if cb.rt.commit(OnFault::Return).is_err()
            || matches!(cb.rt.rt().status(), NotEnqueued | Enqueued)
        {
            return 0;
        }
        return 1;
    }

    cb.seal_surface_writes();
    // Arm only at commit, before any scheduled handler can request scanout.
    let pending = cb.pending_writes.take();
    if let Some(writes) = &pending {
        let mut writes = writes.lock();
        if writes.commit_sync(&cb.read_surfaces).is_err() {
            writes.cancel();
            cb.read_surfaces.clear();
            return 0;
        }
    } else if cb
        .read_surfaces
        .with_slice(|reads| cb.sync_fd.commit_sync(reads, &mut []))
        .is_err()
    {
        // The producer may still be writing the shared pixels. A read-only
        // command must honor the same dependency as one with output surfaces.
        cb.read_surfaces.clear();
        return 0;
    }
    cb.read_surfaces.clear();

    // Ordinary platform commits can count a refusal without returning an
    // error. No handler will retire those reservations. An asynchronous
    // Error, however, belongs to an accepted submission.
    if cb.rt.commit(OnFault::Return).is_err()
        || matches!(cb.rt.rt().status(), NotEnqueued | Enqueued)
    {
        if let Some(writes) = pending {
            writes.lock().cancel();
        }
        return 0;
    }
    1
}

pub unsafe extern "C" fn cmdbuf_wait_scheduled(cb: *mut M2vCmdBuf) {
    if let Some(cb) = unsafe { cb.as_ref() } {
        let _ = cb.rt.wait_until_scheduled();
    }
}

fn read_cb_status_times(cb: &M2vCmdBuf) -> (u32, u64, u64, u64) {
    let st = u32::try_from(cb.rt.status().0).unwrap_or(0);
    let err_code = cb
        .rt
        .error()
        .and_then(|e| u64::try_from(e.code).ok())
        .unwrap_or(0);
    let raw = cb.rt.rt();
    let (s, e) = (raw.gpu_start_time(), raw.gpu_end_time());
    let (gs, ge) = if s != 0 && e >= s { (s, e) } else { (0, 0) };
    (st, err_code, gs, ge)
}

pub unsafe extern "C" fn cmdbuf_wait_completed(
    cb: *mut M2vCmdBuf,
    out_status: *mut u32,
    out_err_code: *mut u64,
    out_gpu_start_ns: *mut u64,
    out_gpu_end_ns: *mut u64,
) {
    let Some(cb) = (unsafe { cb.as_ref() }) else {
        return;
    };
    let _ = cb.rt.wait_until_completed(OnFault::Return);
    let (st, err, gs, ge) = read_cb_status_times(cb);
    if !out_status.is_null() {
        // SAFETY: `out_status` is non-null.
        unsafe {
            *out_status = st;
        }
    }
    if !out_err_code.is_null() {
        // SAFETY: `out_err_code` is non-null.
        unsafe {
            *out_err_code = err;
        }
    }
    if !out_gpu_start_ns.is_null() {
        // SAFETY: `out_gpu_start_ns` is non-null.
        unsafe {
            *out_gpu_start_ns = gs;
        }
    }
    if !out_gpu_end_ns.is_null() {
        // SAFETY: `out_gpu_end_ns` is non-null.
        unsafe {
            *out_gpu_end_ns = ge;
        }
    }
}

pub unsafe extern "C" fn cmdbuf_status(
    cb: *mut M2vCmdBuf,
    out_err_code: *mut u64,
    out_gpu_start_ns: *mut u64,
    out_gpu_end_ns: *mut u64,
) -> u32 {
    let Some(cb) = (unsafe { cb.as_ref() }) else {
        return 0;
    };
    let (st, err, gs, ge) = read_cb_status_times(cb);
    if !out_err_code.is_null() {
        // SAFETY: `out_err_code` is non-null.
        unsafe {
            *out_err_code = err;
        }
    }
    if !out_gpu_start_ns.is_null() {
        // SAFETY: `out_gpu_start_ns` is non-null.
        unsafe {
            *out_gpu_start_ns = gs;
        }
    }
    if !out_gpu_end_ns.is_null() {
        // SAFETY: `out_gpu_end_ns` is non-null.
        unsafe {
            *out_gpu_end_ns = ge;
        }
    }
    st
}

/* --- Encoder Framing --- */

fn clear_color(bits: [u64; 4]) -> ClearColor {
    ClearColor {
        red: f64::from_bits(bits[0]),
        green: f64::from_bits(bits[1]),
        blue: f64::from_bits(bits[2]),
        alpha: f64::from_bits(bits[3]),
    }
}

pub unsafe extern "C" fn cmdbuf_begin_render(
    cb_ptr: *mut M2vCmdBuf,
    desc: *const RgfxRenderPassDesc,
    colors: *const RgfxRenderPassColorAttachment,
    color_count: u32,
    positions: *const RgfxRenderPassSamplePositions,
    visibility: *const RgfxRenderPassVisibility,
) -> *mut M2vRenderEnc {
    let (Some(cb), Some(desc)) = (unsafe { cb_ptr.as_mut() }, unsafe { desc.as_ref() }) else {
        return std::ptr::null_mut();
    };
    let pass = global_platform().new_render_pass_descriptor();
    let mut set = PassSet::default();
    if desc.flags & RGFX_PASS_FLAG_RT_ARRAY_LENGTH != 0 {
        set.render_target_array_length = Some(u64::from(desc.render_target_array_length));
    }
    if desc.flags & RGFX_PASS_FLAG_RT_SIZE != 0 {
        set.render_target_width = Some(u64::from(desc.render_target_width));
        set.render_target_height = Some(u64::from(desc.render_target_height));
    }
    if desc.flags & RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT != 0 {
        set.default_raster_sample_count = Some(u64::from(desc.default_raster_sample_count));
    }
    pass.set_pass(&set);

    if color_count > 0 && !colors.is_null() {
        // SAFETY: caller provides `color_count` colour attachment records.
        let slice = unsafe { std::slice::from_raw_parts(colors, (color_count as usize).min(8)) };
        for (i, a) in slice.iter().enumerate() {
            if a.texture_obj_id == 0 {
                continue;
            }
            let Some(tex) = (unsafe { get_texture_obj(a.texture_obj_id) }) else {
                continue;
            };
            cb.note_write(tex.iosurface_id);
            let resolve = unsafe { get_texture_obj(a.resolve_texture_obj_id) };
            if let Some(res_tex) = resolve {
                cb.note_write(res_tex.iosurface_id);
            }
            let aset = ColorAttachmentSet {
                texture: Some(Some(&tex.rt)),
                resolve_texture: resolve.map(|r| Some(&r.rt)),
                level: Some(u64::from(a.level)),
                slice: Some(u64::from(a.slice)),
                depth_plane: Some(u64::from(a.depth_plane)),
                resolve_level: resolve.map(|_| u64::from(a.resolve_level)),
                resolve_slice: resolve.map(|_| u64::from(a.resolve_slice)),
                resolve_depth_plane: resolve.map(|_| u64::from(a.resolve_depth_plane)),
                load_action: Some(u64::from(a.load_action)),
                store_action: Some(u64::from(a.store_action)),
                store_action_options: Some(u64::from(a.store_action_options)),
                clear_color: Some(clear_color(a.clear_color_bits)),
            };
            let _ = pass.set_color_attachment(OnFault::Return, i as u64, &aset);
        }
    }

    if let Some(p) = unsafe { positions.as_ref() }
        && p.count <= RGFX_PASS_MAX_SAMPLE_POSITIONS
    {
        let mut samples = [MtlSamplePosition { x: 0.0, y: 0.0 }; RGFX_PASS_MAX_SAMPLE_POSITIONS as usize];
        let count = p.count as usize;
        for (dst, &[x, y]) in samples[..count].iter_mut().zip(&p.position_bits[..count]) {
            *dst = MtlSamplePosition {
                x: f32::from_bits(x),
                y: f32::from_bits(y),
            };
        }
        let _ = pass.set_sample_positions(&samples[..count]);
    }

    if let Some(v) = unsafe { visibility.as_ref() }
        && let Some(buf) = unsafe { get_buffer(v.buffer_obj_id) }
    {
        pass.set_pass(&PassSet {
            visibility_result_buffer: Some(Some(buf)),
            visibility_result_type: Some(u64::from(v.result_type)),
            ..PassSet::default()
        });
    }

    if desc.depth.texture_obj_id != 0
        && let Some(tex) = unsafe { get_texture_obj(desc.depth.texture_obj_id) }
    {
        let d = &desc.depth;
        cb.note_write(tex.iosurface_id);
        let resolve = unsafe { get_texture_obj(d.resolve_texture_obj_id) };
        if let Some(res_tex) = resolve {
            cb.note_write(res_tex.iosurface_id);
        }
        pass.set_depth_attachment(&DepthAttachmentSet {
            texture: Some(Some(&tex.rt)),
            resolve_texture: resolve.map(|r| Some(&r.rt)),
            level: Some(u64::from(d.level)),
            slice: Some(u64::from(d.slice)),
            depth_plane: Some(u64::from(d.depth_plane)),
            resolve_level: resolve.map(|_| u64::from(d.resolve_level)),
            resolve_slice: resolve.map(|_| u64::from(d.resolve_slice)),
            resolve_depth_plane: resolve.map(|_| u64::from(d.resolve_depth_plane)),
            load_action: Some(u64::from(d.load_action)),
            store_action: Some(u64::from(d.store_action)),
            store_action_options: Some(u64::from(d.store_action_options)),
            clear_depth: Some(f64::from_bits(d.clear_depth_bits)),
            depth_resolve_filter: Some(u64::from(d.depth_resolve_filter)),
        });
    }

    if desc.stencil.texture_obj_id != 0
        && let Some(tex) = unsafe { get_texture_obj(desc.stencil.texture_obj_id) }
    {
        let s = &desc.stencil;
        cb.note_write(tex.iosurface_id);
        let resolve = unsafe { get_texture_obj(s.resolve_texture_obj_id) };
        if let Some(res_tex) = resolve {
            cb.note_write(res_tex.iosurface_id);
        }
        pass.set_stencil_attachment(&StencilAttachmentSet {
            texture: Some(Some(&tex.rt)),
            resolve_texture: resolve.map(|r| Some(&r.rt)),
            level: Some(u64::from(s.level)),
            slice: Some(u64::from(s.slice)),
            depth_plane: Some(u64::from(s.depth_plane)),
            resolve_level: resolve.map(|_| u64::from(s.resolve_level)),
            resolve_slice: resolve.map(|_| u64::from(s.resolve_slice)),
            resolve_depth_plane: resolve.map(|_| u64::from(s.resolve_depth_plane)),
            load_action: Some(u64::from(s.load_action)),
            store_action: Some(u64::from(s.store_action)),
            store_action_options: Some(u64::from(s.store_action_options)),
            clear_stencil: Some(s.clear_stencil),
            stencil_resolve_filter: Some(u64::from(s.stencil_resolve_filter)),
        });
    }

    let Some(enc) = cb.rt.new_render_encoder_direct(&pass) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(M2vRenderEnc {
        rt: enc,
        cb: cb_ptr,
    }))
}

pub unsafe extern "C" fn cmdbuf_end_render(enc: *mut M2vRenderEnc) {
    if !enc.is_null() {
        // SAFETY: `enc` was created by `cmdbuf_begin_render` and ends once.
        let mut boxed = unsafe { Box::from_raw(enc) };
        boxed.rt.direct_end_encoding();
    }
}

pub unsafe extern "C" fn cmdbuf_begin_compute(
    cb_ptr: *mut M2vCmdBuf,
    has_dispatch_type: i32,
    dispatch_type: u32,
) -> *mut M2vComputeEnc {
    let Some(cb) = (unsafe { cb_ptr.as_ref() }) else {
        return std::ptr::null_mut();
    };
    let Some(enc) = cb
        .rt
        .new_compute_encoder_direct(has_dispatch_type != 0, dispatch_type)
    else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(M2vComputeEnc {
        rt: enc,
        cb: cb_ptr,
    }))
}

pub unsafe extern "C" fn cmdbuf_end_compute(enc: *mut M2vComputeEnc) {
    if !enc.is_null() {
        // SAFETY: `enc` was created by `cmdbuf_begin_compute` and ends once.
        let mut boxed = unsafe { Box::from_raw(enc) };
        boxed.rt.direct_end_encoding();
    }
}

pub unsafe extern "C" fn cmdbuf_begin_blit(cb_ptr: *mut M2vCmdBuf) -> *mut M2vBlitEnc {
    let Some(cb) = (unsafe { cb_ptr.as_ref() }) else {
        return std::ptr::null_mut();
    };
    let Some(enc) = cb.rt.new_blit_encoder_direct() else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(M2vBlitEnc {
        rt: enc,
        cb: cb_ptr,
    }))
}

pub unsafe extern "C" fn cmdbuf_end_blit(enc: *mut M2vBlitEnc) {
    if !enc.is_null() {
        // SAFETY: `enc` was created by `cmdbuf_begin_blit` and ends once.
        let mut boxed = unsafe { Box::from_raw(enc) };
        boxed.rt.direct_end_encoding();
    }
}

/* --- Render Encoder Ops --- */

pub unsafe extern "C" fn render_set_pipeline(enc: *mut M2vRenderEnc, pipeline: u64) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let ps = match unsafe { borrow_handle(pipeline) } {
        Some(M2vObject::RenderPipeline(p)) => Some(p),
        _ => None,
    };
    enc.rt.direct_set_pipeline(ps);
}

pub unsafe extern "C" fn render_set_vertex_buffer(
    enc: *mut M2vRenderEnc,
    buffer: u64,
    offset: u64,
    index: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    enc.rt
        .direct_set_vertex_buffer(unsafe { get_buffer(buffer) }, offset, index);
}

pub unsafe extern "C" fn render_set_fragment_buffer(
    enc: *mut M2vRenderEnc,
    buffer: u64,
    offset: u64,
    index: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    enc.rt
        .direct_set_fragment_buffer(unsafe { get_buffer(buffer) }, offset, index);
}

pub unsafe extern "C" fn render_set_fragment_bytes(
    enc: *mut M2vRenderEnc,
    bytes: *const libc::c_void,
    length: u64,
    index: u64,
) {
    let (Some(enc), Some(slice)) = (
        unsafe { enc.as_mut() },
        unsafe { inline_bytes_slice(bytes, length) },
    ) else {
        return;
    };
    enc.rt.direct_set_fragment_bytes(slice, index);
}

pub unsafe extern "C" fn render_set_object_bytes(
    enc: *mut M2vRenderEnc,
    bytes: *const libc::c_void,
    length: u64,
    index: u64,
) {
    let (Some(enc), Some(slice)) = (
        unsafe { enc.as_mut() },
        unsafe { inline_bytes_slice(bytes, length) },
    ) else {
        return;
    };
    enc.rt.direct_set_object_bytes(slice, index);
}

pub unsafe extern "C" fn render_set_mesh_bytes(
    enc: *mut M2vRenderEnc,
    bytes: *const libc::c_void,
    length: u64,
    index: u64,
) {
    let (Some(enc), Some(slice)) = (
        unsafe { enc.as_mut() },
        unsafe { inline_bytes_slice(bytes, length) },
    ) else {
        return;
    };
    enc.rt.direct_set_mesh_bytes(slice, index);
}

pub unsafe extern "C" fn render_set_fragment_texture(
    enc: *mut M2vRenderEnc,
    texture: u64,
    index: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let tex = unsafe { get_texture_obj(texture) };
    if let (Some(cb), Some(t)) = (unsafe { enc.cb.as_mut() }, tex) {
        cb.note_tex_bound(t);
    }
    enc.rt.direct_set_fragment_texture(tex.map(|t| &t.rt), index);
}

pub unsafe extern "C" fn render_set_viewport(
    enc: *mut M2vRenderEnc,
    ox: f64,
    oy: f64,
    w: f64,
    h: f64,
    znear: f64,
    zfar: f64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    enc.rt.direct_set_viewport(MtlViewport {
        origin_x: ox,
        origin_y: oy,
        width: w,
        height: h,
        znear,
        zfar,
    });
}

pub unsafe extern "C" fn render_set_scissor_rect(
    enc: *mut M2vRenderEnc,
    x: u64,
    y: u64,
    w: u64,
    h: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    enc.rt.direct_set_scissor_rect(MtlScissorRect {
        x,
        y,
        width: w,
        height: h,
    });
}

/// Bind and draw in order, with the platform's usual per-command refusals.
///
/// # Safety
/// The encoder, the array of `count` entries and each nonzero buffer handle
/// must stay live for this call. No pointer into the array escapes it.
pub unsafe extern "C" fn render_vertex_draws(
    enc: *mut M2vRenderEnc,
    draws: *const M2vVertexDraw,
    count: usize,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || draws.is_null() {
        return;
    }
    // SAFETY: the caller supplies the live entries and their buffer handles.
    let entries = unsafe { std::slice::from_raw_parts(draws, count) };
    // Keep a full RgfxVertexDraws upload run together for offset coalescing.
    let mut batch = [VertexDraw::<RtPlatform> {
        buffer: None,
        offset: 0,
        index: 0,
        primitive_type: 0,
        vertex_start: 0,
        vertex_count: 0,
    }; 32];
    for chunk in entries.chunks(batch.len()) {
        for (dst, src) in batch.iter_mut().zip(chunk) {
            *dst = VertexDraw {
                // SAFETY: as for render_set_vertex_buffer, borrowed for this call.
                buffer: unsafe { get_buffer(src.buffer) },
                offset: src.offset,
                index: src.index,
                primitive_type: src.primitive_type,
                vertex_start: src.vertex_start,
                vertex_count: src.vertex_count,
            };
        }
        enc.rt.direct_vertex_draws(&batch[..chunk.len()]);
    }
}

pub unsafe extern "C" fn render_draw_primitives(
    enc: *mut M2vRenderEnc,
    prim_type: u64,
    vstart: u64,
    vcount: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_draw_primitives(prim_type, vstart, vcount);
    }
}

pub unsafe extern "C" fn render_draw_indexed_primitives(
    enc: *mut M2vRenderEnc,
    prim_type: u64,
    icount: u64,
    itype: u64,
    ibuf: u64,
    ioffset: u64,
) {
    let (Some(enc), Some(index_buffer)) = (unsafe { enc.as_mut() }, unsafe { get_buffer(ibuf) })
    else {
        return;
    };
    enc.rt
        .direct_draw_indexed_primitives(prim_type, icount, itype, index_buffer, ioffset);
}

pub unsafe extern "C" fn render_draw_primitives_instances(
    enc: *mut M2vRenderEnc,
    prim_type: u64,
    vstart: u64,
    vcount: u64,
    instances: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt
            .direct_draw_primitives_instances(prim_type, vstart, vcount, instances);
    }
}

pub unsafe extern "C" fn render_draw_primitives_base(
    enc: *mut M2vRenderEnc,
    prim_type: u64,
    vstart: u64,
    vcount: u64,
    instances: u64,
    base_inst: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt
            .direct_draw_primitives_base(prim_type, vstart, vcount, instances, base_inst);
    }
}

pub unsafe extern "C" fn render_draw_primitives_indirect(
    enc: *mut M2vRenderEnc,
    prim_type: u64,
    ind_buf: u64,
    ind_offset: u64,
) {
    let (Some(enc), Some(indirect_buffer)) =
        (unsafe { enc.as_mut() }, unsafe { get_buffer(ind_buf) })
    else {
        return;
    };
    enc.rt
        .direct_draw_primitives_indirect(prim_type, indirect_buffer, ind_offset);
}

pub unsafe extern "C" fn render_draw_indexed_primitives_instances(
    enc: *mut M2vRenderEnc,
    prim_type: u64,
    icount: u64,
    itype: u64,
    ibuf: u64,
    ioffset: u64,
    instances: u64,
) {
    let (Some(enc), Some(index_buffer)) = (unsafe { enc.as_mut() }, unsafe { get_buffer(ibuf) })
    else {
        return;
    };
    enc.rt.direct_draw_indexed_primitives_instances(
        prim_type,
        icount,
        itype,
        index_buffer,
        ioffset,
        instances,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn render_draw_indexed_primitives_base(
    enc: *mut M2vRenderEnc,
    prim_type: u64,
    icount: u64,
    itype: u64,
    ibuf: u64,
    ioffset: u64,
    instances: u64,
    base_vertex: i64,
    base_inst: u64,
) {
    let (Some(enc), Some(index_buffer)) = (unsafe { enc.as_mut() }, unsafe { get_buffer(ibuf) })
    else {
        return;
    };
    enc.rt.direct_draw_indexed_primitives_base(
        prim_type,
        icount,
        itype,
        index_buffer,
        ioffset,
        instances,
        base_vertex,
        base_inst,
    );
}

pub unsafe extern "C" fn render_draw_indexed_primitives_indirect(
    enc: *mut M2vRenderEnc,
    prim_type: u64,
    itype: u64,
    ibuf: u64,
    ioffset: u64,
    ind_buf: u64,
    ind_offset: u64,
) {
    let (Some(enc), Some(index_buffer), Some(indirect_buffer)) = (
        unsafe { enc.as_mut() },
        unsafe { get_buffer(ibuf) },
        unsafe { get_buffer(ind_buf) },
    ) else {
        return;
    };
    enc.rt.direct_draw_indexed_primitives_indirect(
        prim_type,
        itype,
        index_buffer,
        ioffset,
        indirect_buffer,
        ind_offset,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn render_draw_patches(
    enc: *mut M2vRenderEnc,
    cp_count: u64,
    pstart: u64,
    pcount: u64,
    pidx_buf: u64,
    pidx_off: u64,
    instances: u64,
    base_inst: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    enc.rt.direct_draw_patches(
        cp_count,
        pstart,
        pcount,
        unsafe { get_buffer(pidx_buf) },
        pidx_off,
        instances,
        base_inst,
    );
}

pub unsafe extern "C" fn render_draw_patches_indirect(
    enc: *mut M2vRenderEnc,
    cp_count: u64,
    pidx_buf: u64,
    pidx_off: u64,
    ind_buf: u64,
    ind_off: u64,
) {
    let (Some(enc), Some(indirect_buffer)) =
        (unsafe { enc.as_mut() }, unsafe { get_buffer(ind_buf) })
    else {
        return;
    };
    enc.rt.direct_draw_patches_indirect(
        cp_count,
        unsafe { get_buffer(pidx_buf) },
        pidx_off,
        indirect_buffer,
        ind_off,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn render_draw_indexed_patches(
    enc: *mut M2vRenderEnc,
    cp_count: u64,
    pstart: u64,
    pcount: u64,
    pidx_buf: u64,
    pidx_off: u64,
    cpidx_buf: u64,
    cpidx_off: u64,
    instances: u64,
    base_inst: u64,
) {
    let (Some(enc), Some(control_point_index_buffer)) =
        (unsafe { enc.as_mut() }, unsafe { get_buffer(cpidx_buf) })
    else {
        return;
    };
    enc.rt.direct_draw_indexed_patches(
        cp_count,
        pstart,
        pcount,
        unsafe { get_buffer(pidx_buf) },
        pidx_off,
        control_point_index_buffer,
        cpidx_off,
        instances,
        base_inst,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn render_draw_indexed_patches_indirect(
    enc: *mut M2vRenderEnc,
    cp_count: u64,
    pidx_buf: u64,
    pidx_off: u64,
    cpidx_buf: u64,
    cpidx_off: u64,
    ind_buf: u64,
    ind_off: u64,
) {
    let (Some(enc), Some(control_point_index_buffer), Some(indirect_buffer)) = (
        unsafe { enc.as_mut() },
        unsafe { get_buffer(cpidx_buf) },
        unsafe { get_buffer(ind_buf) },
    ) else {
        return;
    };
    enc.rt.direct_draw_indexed_patches_indirect(
        cp_count,
        unsafe { get_buffer(pidx_buf) },
        pidx_off,
        control_point_index_buffer,
        cpidx_off,
        indirect_buffer,
        ind_off,
    );
}

pub unsafe extern "C" fn render_dispatch_threads_per_tile(
    enc: *mut M2vRenderEnc,
    _w: u64,
    _h: u64,
    _d: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_unbuilt_cmd("dispatchThreadsPerTile:");
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn render_dispatch_threads_per_tile_in_region(
    enc: *mut M2vRenderEnc,
    _w: u64,
    _h: u64,
    _d: u64,
    _ox: u64,
    _oy: u64,
    _oz: u64,
    _rw: u64,
    _rh: u64,
    _rd: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt
            .direct_unbuilt_cmd("dispatchThreadsPerTile:inRegion:");
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn render_dispatch_threads_per_tile_in_region_index(
    enc: *mut M2vRenderEnc,
    _w: u64,
    _h: u64,
    _d: u64,
    _ox: u64,
    _oy: u64,
    _oz: u64,
    _rw: u64,
    _rh: u64,
    _rd: u64,
    _rt_index: u32,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt
            .direct_unbuilt_cmd("dispatchThreadsPerTile:inRegion:withRenderTargetArrayIndex:");
    }
}

pub unsafe extern "C" fn render_execute_commands_in_buffer(
    enc: *mut M2vRenderEnc,
    icb: u64,
    loc: u64,
    len: u64,
) {
    let (Some(enc), Some(M2vObject::Icb(indirect_command_buffer))) =
        (unsafe { enc.as_mut() }, unsafe { borrow_handle(icb) })
    else {
        return;
    };
    enc.rt
        .direct_execute_commands_in_buffer(indirect_command_buffer, NsRange::new(loc, len));
}

pub unsafe extern "C" fn render_execute_commands_indirect(
    enc: *mut M2vRenderEnc,
    icb: u64,
    ind_buf: u64,
    ind_off: u64,
) {
    let (Some(enc), Some(M2vObject::Icb(indirect_commandbuffer)), Some(indirect_range_buffer)) = (
        unsafe { enc.as_mut() },
        unsafe { borrow_handle(icb) },
        unsafe { get_buffer(ind_buf) },
    ) else {
        return;
    };
    enc.rt.direct_execute_commands_indirect(
        indirect_commandbuffer,
        indirect_range_buffer,
        ind_off,
    );
}

pub unsafe extern "C" fn render_memory_barrier_scope(
    enc: *mut M2vRenderEnc,
    _scope: u64,
    _after: u64,
    _before: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_memory_barrier();
    }
}

pub unsafe extern "C" fn render_update_fence(enc: *mut M2vRenderEnc, fence: u64, _stages: u64) {
    let (Some(enc), Some(M2vObject::Fence(fence))) =
        (unsafe { enc.as_mut() }, unsafe { borrow_handle(fence) })
    else {
        return;
    };
    enc.rt.direct_update_fence(fence);
}

pub unsafe extern "C" fn render_wait_for_fence(enc: *mut M2vRenderEnc, fence: u64, _stages: u64) {
    let (Some(enc), Some(M2vObject::Fence(fence))) =
        (unsafe { enc.as_mut() }, unsafe { borrow_handle(fence) })
    else {
        return;
    };
    enc.rt.direct_wait_for_fence(fence);
}

pub unsafe extern "C" fn render_set_cull_mode(enc: *mut M2vRenderEnc, mode: u64) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_cull_mode(mode);
    }
}

pub unsafe extern "C" fn render_set_front_facing_winding(enc: *mut M2vRenderEnc, winding: u64) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_front_facing_winding(winding);
    }
}

pub unsafe extern "C" fn render_set_triangle_fill_mode(enc: *mut M2vRenderEnc, mode: u64) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_triangle_fill_mode(mode);
    }
}

pub unsafe extern "C" fn render_set_depth_clip_mode(enc: *mut M2vRenderEnc, mode: u64) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_depth_clip_mode(mode);
    }
}

pub unsafe extern "C" fn render_set_provoking_vertex_mode(enc: *mut M2vRenderEnc, _mode: u64) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_unbuilt_cmd("setProvokingVertexMode:");
    }
}

pub unsafe extern "C" fn render_set_depth_store_action(enc: *mut M2vRenderEnc, action: u64) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_depth_store_action(action);
    }
}

pub unsafe extern "C" fn render_set_stencil_store_action(enc: *mut M2vRenderEnc, action: u64) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_stencil_store_action(action);
    }
}

pub unsafe extern "C" fn render_set_stencil_store_action_options(
    enc: *mut M2vRenderEnc,
    _opts: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_noop("setStencilStoreActionOptions:");
    }
}

pub unsafe extern "C" fn render_set_depth_store_action_options(enc: *mut M2vRenderEnc, _opts: u64) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_noop("setDepthStoreActionOptions:");
    }
}

pub unsafe extern "C" fn render_set_color_store_action(
    enc: *mut M2vRenderEnc,
    action: u64,
    index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_color_store_action(action, index);
    }
}

pub unsafe extern "C" fn render_set_color_store_action_options(
    enc: *mut M2vRenderEnc,
    _opts: u64,
    _index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_noop("setColorStoreActionOptions:atIndex:");
    }
}

pub unsafe extern "C" fn render_set_visibility_result_mode(
    enc: *mut M2vRenderEnc,
    mode: u64,
    offset: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_visibility_result_mode(mode, offset);
    }
}

pub unsafe extern "C" fn render_set_vertex_amplification_mode(
    enc: *mut M2vRenderEnc,
    _mode: u64,
    _value: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt
            .direct_unbuilt_cmd("setVertexAmplificationMode:value:");
    }
}

pub unsafe extern "C" fn render_set_vertex_buffer_offset(
    enc: *mut M2vRenderEnc,
    offset: u64,
    index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_vertex_buffer_offset(offset, index);
    }
}

pub unsafe extern "C" fn render_set_fragment_buffer_offset(
    enc: *mut M2vRenderEnc,
    offset: u64,
    index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_fragment_buffer_offset(offset, index);
    }
}

pub unsafe extern "C" fn render_set_tile_buffer_offset(
    enc: *mut M2vRenderEnc,
    _offset: u64,
    _index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_noop("setTileBufferOffset:atIndex:");
    }
}

pub unsafe extern "C" fn render_set_vertex_buffer_offset_stride(
    enc: *mut M2vRenderEnc,
    offset: u64,
    stride: u64,
    index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt
            .direct_set_vertex_buffer_offset_stride(offset, stride, index);
    }
}

pub unsafe extern "C" fn render_set_threadgroup_memory_length(
    enc: *mut M2vRenderEnc,
    _length: u64,
    _offset: u64,
    _index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt
            .direct_noop("setThreadgroupMemoryLength:offset:atIndex:");
    }
}

pub unsafe extern "C" fn render_set_alpha_test_ref(enc: *mut M2vRenderEnc, ref_val: f32) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_alpha_test_ref(ref_val);
    }
}

pub unsafe extern "C" fn render_set_line_width(enc: *mut M2vRenderEnc, width: f32) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_line_width(width);
    }
}

pub unsafe extern "C" fn render_set_point_size(enc: *mut M2vRenderEnc, _size: f32) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_unbuilt_cmd("setPointSize:");
    }
}

pub unsafe extern "C" fn render_set_tessellation_scale(enc: *mut M2vRenderEnc, scale: f32) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_tessellation_scale(scale);
    }
}

pub unsafe extern "C" fn render_set_blend_color(
    enc: *mut M2vRenderEnc,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_blend_color(r, g, b, a);
    }
}

pub unsafe extern "C" fn render_set_depth_bias(
    enc: *mut M2vRenderEnc,
    bias: f32,
    slope: f32,
    clamp: f32,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_depth_bias(bias, slope, clamp);
    }
}

pub unsafe extern "C" fn render_set_viewport_transform_enabled(
    enc: *mut M2vRenderEnc,
    enabled: i32,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_viewport_transform_enabled(enabled != 0);
    }
}

pub unsafe extern "C" fn render_set_primitive_restart_enabled(
    enc: *mut M2vRenderEnc,
    _index: u64,
    enabled: i32,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_primitive_restart_enabled(enabled != 0);
    }
}

pub unsafe extern "C" fn render_set_stencil_reference_values(
    enc: *mut M2vRenderEnc,
    front: u32,
    back: u32,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_stencil_reference_values(front, back);
    }
}

pub unsafe extern "C" fn render_set_depth_cleared(enc: *mut M2vRenderEnc) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_unbuilt_cmd("setDepthCleared");
    }
}

pub unsafe extern "C" fn render_set_stencil_cleared(enc: *mut M2vRenderEnc) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_unbuilt_cmd("setStencilCleared");
    }
}

pub unsafe extern "C" fn render_set_depth_stencil_state(enc: *mut M2vRenderEnc, state: u64) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let ds = match unsafe { borrow_handle(state) } {
        Some(M2vObject::DepthStencil(d)) => Some(d),
        _ => None,
    };
    enc.rt.direct_set_depth_stencil_state(ds);
}

pub unsafe extern "C" fn render_set_color_resolve_texture(
    enc: *mut M2vRenderEnc,
    tex: u64,
    _slice: u64,
    _dp: u64,
    _level: u64,
    _index: u64,
    _y_invert: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let t = unsafe { get_texture_obj(tex) };
    if let (Some(cb), Some(t)) = (unsafe { enc.cb.as_mut() }, t) {
        cb.note_write(t.iosurface_id);
    }
    enc.rt.direct_set_resolve_texture(
        "setColorResolveTexture:slice:depthPlane:level:yInvert:atIndex:",
        t.is_none(),
    );
}

pub unsafe extern "C" fn render_set_depth_resolve_texture(
    enc: *mut M2vRenderEnc,
    tex: u64,
    _slice: u64,
    _dp: u64,
    _level: u64,
    _y_invert: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let t = unsafe { get_texture_obj(tex) };
    if let (Some(cb), Some(t)) = (unsafe { enc.cb.as_mut() }, t) {
        cb.note_write(t.iosurface_id);
    }
    enc.rt.direct_set_resolve_texture(
        "setDepthResolveTexture:slice:depthPlane:level:yInvert:",
        t.is_none(),
    );
}

pub unsafe extern "C" fn render_set_stencil_resolve_texture(
    enc: *mut M2vRenderEnc,
    tex: u64,
    _slice: u64,
    _dp: u64,
    _level: u64,
    _y_invert: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let t = unsafe { get_texture_obj(tex) };
    if let (Some(cb), Some(t)) = (unsafe { enc.cb.as_mut() }, t) {
        cb.note_write(t.iosurface_id);
    }
    enc.rt.direct_set_resolve_texture(
        "setStencilResolveTexture:slice:depthPlane:level:yInvert:",
        t.is_none(),
    );
}

pub unsafe extern "C" fn render_set_tessellation_factor_buffer(
    enc: *mut M2vRenderEnc,
    buf: u64,
    off: u64,
    stride: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    enc.rt
        .direct_set_tessellation_factor_buffer(unsafe { get_buffer(buf) }, off, stride);
}

pub unsafe extern "C" fn render_set_buffers(
    enc: *mut M2vRenderEnc,
    stage: u32,
    loc: u64,
    bindings: *const RgfxBufferBinding,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || bindings.is_null() {
        return;
    }
    // SAFETY: caller provides `count` `RgfxBufferBinding` elements.
    let slice = unsafe { std::slice::from_raw_parts(bindings, count as usize) };
    let iter = slice
        .iter()
        .map(|b| (unsafe { get_buffer(b.buffer_obj_id) }, b.offset));
    match stage {
        M2V_STAGE_VERTEX => enc.rt.direct_set_vertex_buffers(loc, count, iter),
        M2V_STAGE_FRAGMENT => enc.rt.direct_set_fragment_buffers(loc, count, iter),
        M2V_STAGE_TILE => enc.rt.direct_noop("setTileBuffers:offsets:withRange:"),
        M2V_STAGE_OBJECT => enc.rt.direct_noop("setObjectBuffers:offsets:withRange:"),
        M2V_STAGE_MESH => enc.rt.direct_noop("setMeshBuffers:offsets:withRange:"),
        _ => {}
    }
}

pub unsafe extern "C" fn render_set_vertex_buffers_strides(
    enc: *mut M2vRenderEnc,
    loc: u64,
    bindings: *const RgfxBufferStrideBinding,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || bindings.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(bindings, count as usize) };
    let iter = slice
        .iter()
        .map(|b| (unsafe { get_buffer(b.buffer_obj_id) }, b.offset, b.stride));
    enc.rt.direct_set_vertex_buffers_strides(loc, count, iter);
}

pub unsafe extern "C" fn render_set_textures(
    enc: *mut M2vRenderEnc,
    stage: u32,
    loc: u64,
    textures: *const RgfxTextureBinding,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || textures.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(textures, count as usize) };
    if let Some(cb) = unsafe { enc.cb.as_mut() } {
        for t in slice {
            if let Some(o) = unsafe { get_texture_obj(t.texture_obj_id) } {
                cb.note_tex_bound(o);
            }
        }
    }
    let iter = slice
        .iter()
        .map(|t| (unsafe { get_texture_obj(t.texture_obj_id) }).map(|o| &o.rt));
    match stage {
        M2V_STAGE_VERTEX => enc.rt.direct_set_vertex_textures(loc, count, iter),
        M2V_STAGE_FRAGMENT => enc.rt.direct_set_fragment_textures(loc, count, iter),
        M2V_STAGE_TILE => enc.rt.direct_noop("setTileTextures:withRange:"),
        M2V_STAGE_OBJECT => enc.rt.direct_noop("setObjectTextures:withRange:"),
        M2V_STAGE_MESH => enc.rt.direct_noop("setMeshTextures:withRange:"),
        _ => {}
    }
}

pub unsafe extern "C" fn render_set_samplers(
    enc: *mut M2vRenderEnc,
    stage: u32,
    loc: u64,
    samplers: *const RgfxSamplerBinding,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || samplers.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(samplers, count as usize) };
    let iter = slice
        .iter()
        .map(|s| unsafe { get_sampler(s.sampler_obj_id) });
    match stage {
        M2V_STAGE_VERTEX => enc.rt.direct_set_vertex_samplers(loc, count, iter),
        M2V_STAGE_FRAGMENT => enc.rt.direct_set_fragment_samplers(loc, count, iter),
        M2V_STAGE_TILE => enc.rt.direct_noop("setTileSamplerStates:withRange:"),
        M2V_STAGE_OBJECT => enc.rt.direct_noop("setObjectSamplerStates:withRange:"),
        M2V_STAGE_MESH => enc.rt.direct_noop("setMeshSamplerStates:withRange:"),
        _ => {}
    }
}

pub unsafe extern "C" fn render_set_samplers_lod(
    enc: *mut M2vRenderEnc,
    stage: u32,
    loc: u64,
    samplers: *const RgfxSamplerLodBinding,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || samplers.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(samplers, count as usize) };
    let iter = slice.iter().map(|s| {
        (
            unsafe { get_sampler(s.sampler_obj_id) },
            f32::from_bits(s.lod_min_clamp_bits),
            f32::from_bits(s.lod_max_clamp_bits),
        )
    });
    match stage {
        M2V_STAGE_VERTEX => enc.rt.direct_set_vertex_samplers_lod(loc, count, iter),
        M2V_STAGE_FRAGMENT => enc.rt.direct_set_fragment_samplers_lod(loc, count, iter),
        M2V_STAGE_TILE => enc
            .rt
            .direct_noop("setTileSamplerStates:lodMinClamps:lodMaxClamps:withRange:"),
        M2V_STAGE_OBJECT => enc
            .rt
            .direct_noop("setObjectSamplerStates:lodMinClamps:lodMaxClamps:withRange:"),
        M2V_STAGE_MESH => enc
            .rt
            .direct_noop("setMeshSamplerStates:lodMinClamps:lodMaxClamps:withRange:"),
        _ => {}
    }
}

pub unsafe extern "C" fn render_set_object_buffer_offset(
    enc: *mut M2vRenderEnc,
    _offset: u64,
    _index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_noop("setObjectBufferOffset:atIndex:");
    }
}

pub unsafe extern "C" fn render_set_mesh_buffer_offset(
    enc: *mut M2vRenderEnc,
    _offset: u64,
    _index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_noop("setMeshBufferOffset:atIndex:");
    }
}

pub unsafe extern "C" fn render_set_object_threadgroup_memory_length(
    enc: *mut M2vRenderEnc,
    _length: u64,
    _index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt
            .direct_noop("setObjectThreadgroupMemoryLength:atIndex:");
    }
}

pub unsafe extern "C" fn render_draw_mesh_threadgroups(
    enc: *mut M2vRenderEnc,
    groups: *const u64,
    obj_threads: *const u64,
    mesh_threads: *const u64,
) {
    if groups.is_null() || obj_threads.is_null() || mesh_threads.is_null() {
        return;
    }
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_unbuilt_cmd(
            "drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:",
        );
    }
}

pub unsafe extern "C" fn render_draw_mesh_threads(
    enc: *mut M2vRenderEnc,
    threads: *const u64,
    obj_threads: *const u64,
    mesh_threads: *const u64,
) {
    if threads.is_null() || obj_threads.is_null() || mesh_threads.is_null() {
        return;
    }
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_unbuilt_cmd(
            "drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:",
        );
    }
}

pub unsafe extern "C" fn render_draw_mesh_threadgroups_indirect(
    enc: *mut M2vRenderEnc,
    ind_buf: u64,
    _ind_off: u64,
    obj_threads: *const u64,
    mesh_threads: *const u64,
) {
    if obj_threads.is_null() || mesh_threads.is_null() {
        return;
    }
    let (Some(enc), Some(_indirect_buffer)) =
        (unsafe { enc.as_mut() }, unsafe { get_buffer(ind_buf) })
    else {
        return;
    };
    enc.rt.direct_unbuilt_cmd(
        "drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:",
    );
}

pub unsafe extern "C" fn render_set_scissor_rects(
    enc: *mut M2vRenderEnc,
    rects: *const RgfxScissorRectElem,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || rects.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(rects, count as usize) };
    if slice.len() <= 16 {
        let mut stack = [MtlScissorRect {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        }; 16];
        for (dst, r) in stack.iter_mut().zip(slice) {
            *dst = MtlScissorRect {
                x: r.x,
                y: r.y,
                width: r.width,
                height: r.height,
            };
        }
        enc.rt.direct_set_scissor_rects(&stack[..slice.len()]);
    } else {
        let vec: Vec<MtlScissorRect> = slice
            .iter()
            .map(|r| MtlScissorRect {
                x: r.x,
                y: r.y,
                width: r.width,
                height: r.height,
            })
            .collect();
        enc.rt.direct_set_scissor_rects(&vec);
    }
}

pub unsafe extern "C" fn render_set_viewports(
    enc: *mut M2vRenderEnc,
    viewports: *const RgfxViewportElem,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || viewports.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(viewports, count as usize) };
    if slice.len() <= 16 {
        let mut stack = [MtlViewport {
            origin_x: 0.0,
            origin_y: 0.0,
            width: 0.0,
            height: 0.0,
            znear: 0.0,
            zfar: 0.0,
        }; 16];
        for (dst, v) in stack.iter_mut().zip(slice) {
            *dst = MtlViewport {
                origin_x: f64::from_bits(v.origin_x_bits),
                origin_y: f64::from_bits(v.origin_y_bits),
                width: f64::from_bits(v.width_bits),
                height: f64::from_bits(v.height_bits),
                znear: f64::from_bits(v.znear_bits),
                zfar: f64::from_bits(v.zfar_bits),
            };
        }
        enc.rt.direct_set_viewports(&stack[..slice.len()]);
    } else {
        let vec: Vec<MtlViewport> = slice
            .iter()
            .map(|v| MtlViewport {
                origin_x: f64::from_bits(v.origin_x_bits),
                origin_y: f64::from_bits(v.origin_y_bits),
                width: f64::from_bits(v.width_bits),
                height: f64::from_bits(v.height_bits),
                znear: f64::from_bits(v.znear_bits),
                zfar: f64::from_bits(v.zfar_bits),
            })
            .collect();
        enc.rt.direct_set_viewports(&vec);
    }
}

pub unsafe extern "C" fn render_set_vertex_amplification_count(
    enc: *mut M2vRenderEnc,
    mappings: *const RgfxViewMapping,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let effective = if count == 0 || mappings.is_null() {
        0
    } else {
        count as usize
    };
    enc.rt.direct_set_vertex_amplification_count(effective);
}

pub unsafe extern "C" fn render_use_heaps(
    enc: *mut M2vRenderEnc,
    heaps: *const RgfxHeapBinding,
    count: u32,
    has_stages: i32,
    _stages: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || heaps.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(heaps, count as usize) };
    let sel = if has_stages != 0 {
        "useHeaps:count:stages:"
    } else {
        "useHeaps:count:"
    };
    enc.rt
        .direct_use_heaps(sel, slice.iter().map(|h| unsafe { get_heap(h.heap_obj_id) }));
}

pub unsafe extern "C" fn render_use_resources(
    enc: *mut M2vRenderEnc,
    resources: *const RgfxResourceBinding,
    count: u32,
    usage: u64,
    has_stages: i32,
    _stages: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || resources.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(resources, count as usize) };
    if let Some(cb) = unsafe { enc.cb.as_mut() } {
        for r in slice {
            unsafe { note_resource_surface(r.obj_id, cb, usage) };
        }
    }
    let sel = if has_stages != 0 {
        "useResources:count:usage:stages:"
    } else {
        "useResources:count:usage:"
    };
    enc.rt.direct_use_resources(
        sel,
        usage,
        slice.iter().map(|r| unsafe { get_resource_ref_pure(r.obj_id) }),
    );
}

/* --- Compute Encoder Ops --- */

pub unsafe extern "C" fn compute_set_pipeline(enc: *mut M2vComputeEnc, pipeline: u64) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let state = match unsafe { borrow_handle(pipeline) } {
        Some(M2vObject::ComputePipeline(p)) => Some(p),
        _ => None,
    };
    enc.rt.direct_set_pipeline(state);
}

pub unsafe extern "C" fn compute_set_buffer_offset(
    enc: *mut M2vComputeEnc,
    offset: u64,
    index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_buffer_offset(offset, index);
    }
}

pub unsafe extern "C" fn compute_set_buffer_offset_stride(
    enc: *mut M2vComputeEnc,
    offset: u64,
    stride: u64,
    index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_buffer_offset_stride(offset, stride, index);
    }
}

pub unsafe extern "C" fn compute_set_buffers(
    enc: *mut M2vComputeEnc,
    loc: u64,
    bindings: *const RgfxComputeBufferBinding,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || bindings.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(bindings, count as usize) };
    let iter = slice
        .iter()
        .map(|b| (unsafe { get_buffer(b.buffer_obj_id) }, b.offset));
    enc.rt.direct_set_buffers(loc, count, iter);
}

pub unsafe extern "C" fn compute_set_buffers_strides(
    enc: *mut M2vComputeEnc,
    loc: u64,
    bindings: *const RgfxComputeBufferStrideBinding,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || bindings.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(bindings, count as usize) };
    let iter = slice
        .iter()
        .map(|b| (unsafe { get_buffer(b.buffer_obj_id) }, b.offset, b.stride));
    enc.rt.direct_set_buffers_strides(loc, count, iter);
}

pub unsafe extern "C" fn compute_set_bytes(
    enc: *mut M2vComputeEnc,
    bytes: *const libc::c_void,
    length: u64,
    index: u64,
) {
    let (Some(enc), Some(slice)) = (
        unsafe { enc.as_mut() },
        unsafe { inline_bytes_slice(bytes, length) },
    ) else {
        return;
    };
    enc.rt.direct_set_bytes(slice, index);
}

pub unsafe extern "C" fn compute_set_bytes_stride(
    enc: *mut M2vComputeEnc,
    bytes: *const libc::c_void,
    length: u64,
    stride: u64,
    index: u64,
) {
    let (Some(enc), Some(slice)) = (
        unsafe { enc.as_mut() },
        unsafe { inline_bytes_slice(bytes, length) },
    ) else {
        return;
    };
    enc.rt.direct_set_bytes_stride(slice, stride, index);
}

pub unsafe extern "C" fn compute_set_texture(enc: *mut M2vComputeEnc, texture: u64, index: u64) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let tex = unsafe { get_texture_obj(texture) };
    if let (Some(cb), Some(t)) = (unsafe { enc.cb.as_mut() }, tex) {
        cb.note_tex_bound(t);
    }
    enc.rt.direct_set_texture(tex.map(|t| &t.rt), index);
}

pub unsafe extern "C" fn compute_set_textures(
    enc: *mut M2vComputeEnc,
    loc: u64,
    textures: *const RgfxComputeTextureBinding,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || textures.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(textures, count as usize) };
    if let Some(cb) = unsafe { enc.cb.as_mut() } {
        for t in slice {
            if let Some(o) = unsafe { get_texture_obj(t.texture_obj_id) } {
                cb.note_tex_bound(o);
            }
        }
    }
    let iter = slice
        .iter()
        .map(|t| (unsafe { get_texture_obj(t.texture_obj_id) }).map(|o| &o.rt));
    enc.rt.direct_set_textures(loc, count, iter);
}

pub unsafe extern "C" fn compute_set_samplers(
    enc: *mut M2vComputeEnc,
    loc: u64,
    samplers: *const RgfxComputeSamplerBinding,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || samplers.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(samplers, count as usize) };
    let iter = slice
        .iter()
        .map(|s| unsafe { get_sampler(s.sampler_obj_id) });
    enc.rt.direct_set_samplers(loc, count, iter);
}

pub unsafe extern "C" fn compute_set_samplers_lod(
    enc: *mut M2vComputeEnc,
    loc: u64,
    samplers: *const RgfxComputeSamplerLodBinding,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || samplers.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(samplers, count as usize) };
    let iter = slice.iter().map(|s| {
        (
            unsafe { get_sampler(s.sampler_obj_id) },
            f32::from_bits(s.lod_min_clamp_bits),
            f32::from_bits(s.lod_max_clamp_bits),
        )
    });
    enc.rt.direct_set_samplers_lod(loc, count, iter);
}

pub unsafe extern "C" fn compute_set_visible_function_table(
    enc: *mut M2vComputeEnc,
    table: u64,
    index: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let ft = match unsafe { borrow_handle(table) } {
        Some(M2vObject::FunctionTable(t)) => Some(t),
        _ => None,
    };
    enc.rt.direct_set_visible_function_table(ft, index);
}

pub unsafe extern "C" fn compute_set_visible_function_tables(
    enc: *mut M2vComputeEnc,
    loc: u64,
    tables: *const RgfxComputeVisibleFunctionTableBinding,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || tables.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(tables, count as usize) };
    let iter = slice.iter().map(|t| match unsafe { borrow_handle(t.table_obj_id) } {
        Some(M2vObject::FunctionTable(ft)) => Some(ft),
        _ => None,
    });
    enc.rt.direct_set_visible_function_tables(loc, count, iter);
}

pub unsafe extern "C" fn compute_set_threadgroup_memory_length(
    enc: *mut M2vComputeEnc,
    length: u64,
    index: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_threadgroup_memory_length(length, index);
    }
}

pub unsafe extern "C" fn compute_set_stage_in_region(
    enc: *mut M2vComputeEnc,
    ox: u64,
    oy: u64,
    oz: u64,
    w: u64,
    h: u64,
    d: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt
            .direct_set_stage_in_region(MtlRegion::new(MtlOrigin::new(ox, oy, oz), MtlSize::new(w, h, d)));
    }
}

pub unsafe extern "C" fn compute_set_stage_in_region_indirect(
    enc: *mut M2vComputeEnc,
    ind_buf: u64,
    ind_off: u64,
) {
    let (Some(enc), Some(indirect_buffer)) =
        (unsafe { enc.as_mut() }, unsafe { get_buffer(ind_buf) })
    else {
        return;
    };
    enc.rt
        .direct_set_stage_in_region_indirect(indirect_buffer, ind_off);
}

pub unsafe extern "C" fn compute_set_imageblock_width(enc: *mut M2vComputeEnc, w: u64, h: u64) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_set_imageblock_width(w, h);
    }
}

pub unsafe extern "C" fn compute_dispatch_threadgroups(
    enc: *mut M2vComputeEnc,
    gw: u64,
    gh: u64,
    gd: u64,
    tw: u64,
    th: u64,
    td: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt
            .direct_dispatch_threadgroups(MtlSize::new(gw, gh, gd), MtlSize::new(tw, th, td));
    }
}

pub unsafe extern "C" fn compute_dispatch_threadgroups_indirect(
    enc: *mut M2vComputeEnc,
    ind_buf: u64,
    ind_off: u64,
    tw: u64,
    th: u64,
    td: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_dispatch_threadgroups_indirect(
            unsafe { get_buffer(ind_buf) },
            ind_off,
            MtlSize::new(tw, th, td),
        );
    }
}

pub unsafe extern "C" fn compute_dispatch_threads(
    enc: *mut M2vComputeEnc,
    gw: u64,
    gh: u64,
    gd: u64,
    tw: u64,
    th: u64,
    td: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt
            .direct_dispatch_threads(MtlSize::new(gw, gh, gd), MtlSize::new(tw, th, td));
    }
}

pub unsafe extern "C" fn compute_dispatch_threads_indirect(
    enc: *mut M2vComputeEnc,
    ind_buf: u64,
    _ind_off: u64,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt
            .direct_dispatch_threads_indirect(unsafe { get_buffer(ind_buf) });
    }
}

pub unsafe extern "C" fn compute_use_resources(
    enc: *mut M2vComputeEnc,
    resources: *const RgfxComputeResourceRef,
    count: u32,
    usage: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || resources.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(resources, count as usize) };
    if let Some(cb) = unsafe { enc.cb.as_mut() } {
        for r in slice {
            unsafe { note_resource_surface(r.obj_id, cb, usage) };
        }
    }
    enc.rt.direct_use_resources(
        usage,
        slice.iter().map(|r| unsafe { get_resource_ref_pure(r.obj_id) }),
    );
}

pub unsafe extern "C" fn compute_use_heaps(
    enc: *mut M2vComputeEnc,
    heaps: *const RgfxComputeHeapBinding,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || heaps.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(heaps, count as usize) };
    enc.rt
        .direct_use_heaps(slice.iter().map(|h| unsafe { get_heap(h.heap_obj_id) }));
}

pub unsafe extern "C" fn compute_memory_barrier_resources(
    enc: *mut M2vComputeEnc,
    resources: *const RgfxComputeResourceRef,
    count: u32,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    if count == 0 || resources.is_null() {
        return;
    }
    // SAFETY: caller provides `count` elements.
    let slice = unsafe { std::slice::from_raw_parts(resources, count as usize) };
    if let Some(cb) = unsafe { enc.cb.as_mut() } {
        for r in slice {
            unsafe { note_resource_surface(r.obj_id, cb, 0) };
        }
    }
    enc.rt
        .direct_memory_barrier("memoryBarrierWithResources:count:");
}

pub unsafe extern "C" fn compute_memory_barrier_scope(enc: *mut M2vComputeEnc, _scope: u64) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_memory_barrier("memoryBarrierWithScope:");
    }
}

pub unsafe extern "C" fn compute_update_fence(enc: *mut M2vComputeEnc, fence: u64) {
    let (Some(enc), Some(M2vObject::Fence(fence))) =
        (unsafe { enc.as_mut() }, unsafe { borrow_handle(fence) })
    else {
        return;
    };
    enc.rt.direct_update_fence(fence);
}

pub unsafe extern "C" fn compute_wait_for_fence(enc: *mut M2vComputeEnc, fence: u64) {
    let (Some(enc), Some(M2vObject::Fence(fence))) =
        (unsafe { enc.as_mut() }, unsafe { borrow_handle(fence) })
    else {
        return;
    };
    enc.rt.direct_wait_for_fence(fence);
}

pub unsafe extern "C" fn compute_execute_commands_indirect(
    enc: *mut M2vComputeEnc,
    icb: u64,
    ind_buf: u64,
    ind_off: u64,
) {
    let (Some(enc), Some(M2vObject::Icb(indirect_commandbuffer)), Some(indirect_range_buffer)) = (
        unsafe { enc.as_mut() },
        unsafe { borrow_handle(icb) },
        unsafe { get_buffer(ind_buf) },
    ) else {
        return;
    };
    enc.rt.direct_execute_commands_indirect(
        indirect_commandbuffer,
        indirect_range_buffer,
        ind_off,
    );
}

pub unsafe extern "C" fn compute_execute_commands_in_buffer(
    enc: *mut M2vComputeEnc,
    icb: u64,
    loc: u64,
    len: u64,
) {
    let (Some(enc), Some(M2vObject::Icb(indirect_command_buffer))) =
        (unsafe { enc.as_mut() }, unsafe { borrow_handle(icb) })
    else {
        return;
    };
    enc.rt
        .direct_execute_commands_in_buffer(indirect_command_buffer, NsRange::new(loc, len));
}

pub unsafe extern "C" fn compute_encode_start_if(
    enc: *mut M2vComputeEnc,
    buf: u64,
    _off: u64,
    _cmp: u64,
    _ref_val: u32,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_predication_start(
            "encodeStartIf:offset:comparison:referenceValue:",
            unsafe { get_buffer(buf) },
        );
    }
}

pub unsafe extern "C" fn compute_encode_start_while(
    enc: *mut M2vComputeEnc,
    buf: u64,
    _off: u64,
    _cmp: u64,
    _ref_val: u32,
) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_predication_start(
            "encodeStartWhile:offset:comparison:referenceValue:",
            unsafe { get_buffer(buf) },
        );
    }
}

pub unsafe extern "C" fn compute_encode_start_else(enc: *mut M2vComputeEnc) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_predication_start("encodeStartElse", None);
    }
}

pub unsafe extern "C" fn compute_encode_start_do_while(enc: *mut M2vComputeEnc) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_predication_start("encodeStartDoWhile", None);
    }
}

pub unsafe extern "C" fn compute_compressed_texture_flush(enc: *mut M2vComputeEnc) {
    if let Some(enc) = unsafe { enc.as_mut() } {
        enc.rt.direct_compressed_texture_flush();
    }
}

/* --- Blit Encoder Ops --- */

pub unsafe extern "C" fn blit_copy_buffer_to_buffer(
    enc: *mut M2vBlitEnc,
    src_buf: u64,
    dst_buf: u64,
    src_off: u64,
    dst_off: u64,
    size: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    enc.rt.direct_copy_buffer_to_buffer(
        unsafe { get_buffer(src_buf) },
        src_off,
        unsafe { get_buffer(dst_buf) },
        dst_off,
        size,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn blit_copy_buffer_to_texture(
    enc: *mut M2vBlitEnc,
    src_buf: u64,
    dst_tex: u64,
    src_off: u64,
    src_bpr: u64,
    src_bpi: u64,
    sw: u64,
    sh: u64,
    sd: u64,
    dst_slice: u64,
    dst_level: u64,
    dx: u64,
    dy: u64,
    dz: u64,
    has_opts: i32,
    opts: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let buf = unsafe { get_buffer(src_buf) };
    let tex = unsafe { get_texture_obj(dst_tex) };
    if let (Some(cb), Some(t)) = (unsafe { enc.cb.as_mut() }, tex) {
        cb.note_write(t.iosurface_id);
    }
    if has_opts == 0 && (buf.is_none() || tex.is_none()) {
        return;
    }
    enc.rt.direct_copy_buffer_to_texture(
        buf,
        src_off,
        src_bpr,
        src_bpi,
        MtlSize::new(sw, sh, sd),
        tex.map(|t| &t.rt),
        dst_slice,
        dst_level,
        MtlOrigin::new(dx, dy, dz),
        has_opts != 0,
        opts,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn blit_copy_texture_to_buffer(
    enc: *mut M2vBlitEnc,
    src_tex: u64,
    dst_buf: u64,
    src_slice: u64,
    src_level: u64,
    sx: u64,
    sy: u64,
    sz: u64,
    sw: u64,
    sh: u64,
    sd: u64,
    dst_off: u64,
    dst_bpr: u64,
    dst_bpi: u64,
    has_opts: i32,
    opts: u64,
) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let tex = unsafe { get_texture_obj(src_tex) };
    let buf = unsafe { get_buffer(dst_buf) };
    if let (Some(cb), Some(t)) = (unsafe { enc.cb.as_mut() }, tex) {
        cb.note_read(t.iosurface_id);
    }
    if has_opts == 0 && (tex.is_none() || buf.is_none()) {
        return;
    }
    enc.rt.direct_copy_texture_to_buffer(
        tex.map(|t| &t.rt),
        src_slice,
        src_level,
        MtlOrigin::new(sx, sy, sz),
        MtlSize::new(sw, sh, sd),
        buf,
        dst_off,
        dst_bpr,
        dst_bpi,
        has_opts != 0,
        opts,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn blit_copy_texture_region(
    enc: *mut M2vBlitEnc,
    src_tex: u64,
    dst_tex: u64,
    src_slice: u64,
    src_level: u64,
    sx: u64,
    sy: u64,
    sz: u64,
    sw: u64,
    sh: u64,
    sd: u64,
    dst_slice: u64,
    dst_level: u64,
    dx: u64,
    dy: u64,
    dz: u64,
    has_opts: i32,
    opts: u64,
) {
    let (Some(enc), Some(st), Some(dt)) = (
        unsafe { enc.as_mut() },
        unsafe { get_texture_obj(src_tex) },
        unsafe { get_texture_obj(dst_tex) },
    ) else {
        return;
    };
    if let Some(cb) = unsafe { enc.cb.as_mut() } {
        cb.note_read(st.iosurface_id);
        cb.note_write(dt.iosurface_id);
    }
    enc.rt.direct_copy_texture_region(
        &st.rt,
        src_slice,
        src_level,
        MtlOrigin::new(sx, sy, sz),
        MtlSize::new(sw, sh, sd),
        &dt.rt,
        dst_slice,
        dst_level,
        MtlOrigin::new(dx, dy, dz),
        has_opts != 0,
        opts,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn blit_copy_texture_slices(
    enc: *mut M2vBlitEnc,
    src_tex: u64,
    dst_tex: u64,
    src_slice: u64,
    src_level: u64,
    dst_slice: u64,
    dst_level: u64,
    slice_count: u64,
    level_count: u64,
) {
    let (Some(enc), Some(st), Some(dt)) = (
        unsafe { enc.as_mut() },
        unsafe { get_texture_obj(src_tex) },
        unsafe { get_texture_obj(dst_tex) },
    ) else {
        return;
    };
    if let Some(cb) = unsafe { enc.cb.as_mut() } {
        cb.note_read(st.iosurface_id);
        cb.note_write(dt.iosurface_id);
    }
    enc.rt.direct_copy_texture_slices(
        &st.rt,
        src_slice,
        src_level,
        &dt.rt,
        dst_slice,
        dst_level,
        slice_count,
        level_count,
    );
}

pub unsafe extern "C" fn blit_copy_icb(
    enc: *mut M2vBlitEnc,
    src_icb: u64,
    dst_icb: u64,
    _loc: u64,
    _len: u64,
    _dst_idx: u64,
) {
    let (Some(enc), Some(M2vObject::Icb(_)), Some(M2vObject::Icb(_))) = (
        unsafe { enc.as_mut() },
        unsafe { borrow_handle(src_icb) },
        unsafe { borrow_handle(dst_icb) },
    ) else {
        return;
    };
    enc.rt.direct_copy_icb();
}

pub unsafe extern "C" fn blit_fill_buffer(
    enc: *mut M2vBlitEnc,
    buf: u64,
    loc: u64,
    len: u64,
    val: u8,
) {
    let (Some(enc), Some(buffer)) = (unsafe { enc.as_mut() }, unsafe { get_buffer(buf) }) else {
        return;
    };
    enc.rt
        .direct_fill_buffer(buffer, NsRange::new(loc, len), val);
}

pub unsafe extern "C" fn blit_fill_buffer_pattern4(
    enc: *mut M2vBlitEnc,
    buf: u64,
    loc: u64,
    len: u64,
    pattern: u32,
) {
    let (Some(enc), Some(buffer)) = (unsafe { enc.as_mut() }, unsafe { get_buffer(buf) }) else {
        return;
    };
    enc.rt
        .direct_fill_buffer_pattern4(buffer, NsRange::new(loc, len), pattern);
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn blit_fill_texture(
    enc: *mut M2vBlitEnc,
    tex: u64,
    _level: u64,
    _slice: u64,
    _ox: u64,
    _oy: u64,
    _oz: u64,
    _sw: u64,
    _sh: u64,
    _sd: u64,
    bytes: *const libc::c_void,
    _length: u64,
) {
    if bytes.is_null() {
        return;
    }
    let (Some(enc), Some(t)) = (unsafe { enc.as_mut() }, unsafe { get_texture_obj(tex) }) else {
        return;
    };
    if let Some(cb) = unsafe { enc.cb.as_mut() } {
        cb.note_write(t.iosurface_id);
    }
    enc.rt.direct_fill_texture(&t.rt);
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn blit_fill_texture_color(
    enc: *mut M2vBlitEnc,
    tex: u64,
    _level: u64,
    _slice: u64,
    _ox: u64,
    _oy: u64,
    _oz: u64,
    _sw: u64,
    _sh: u64,
    _sd: u64,
    _r: f64,
    _g: f64,
    _b: f64,
    _a: f64,
    _pixel_format: u64,
) {
    let (Some(enc), Some(t)) = (unsafe { enc.as_mut() }, unsafe { get_texture_obj(tex) }) else {
        return;
    };
    if let Some(cb) = unsafe { enc.cb.as_mut() } {
        cb.note_write(t.iosurface_id);
    }
    enc.rt.direct_fill_texture_color(&t.rt);
}

pub unsafe extern "C" fn blit_generate_mipmaps(enc: *mut M2vBlitEnc, tex: u64) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    let t = unsafe { get_texture_obj(tex) };
    if let (Some(cb), Some(t)) = (unsafe { enc.cb.as_mut() }, t) {
        cb.note_write(t.iosurface_id);
    }
    enc.rt.direct_generate_mipmaps(t.map(|x| &x.rt));
}

pub unsafe extern "C" fn blit_invalidate_compressed_texture(
    enc: *mut M2vBlitEnc,
    tex: u64,
    has_slice: i32,
    _slice: u64,
    _level: u64,
) {
    let (Some(enc), Some(_t)) = (unsafe { enc.as_mut() }, unsafe { get_texture_obj(tex) }) else {
        return;
    };
    let sel = if has_slice != 0 {
        "invalidateCompressedTexture:slice:level:"
    } else {
        "invalidateCompressedTexture:"
    };
    enc.rt.direct_noop(sel);
}

pub unsafe extern "C" fn blit_optimize_for_cpu(
    enc: *mut M2vBlitEnc,
    tex: u64,
    has_slice: i32,
    _slice: u64,
    _level: u64,
) {
    let (Some(enc), Some(_t)) = (unsafe { enc.as_mut() }, unsafe { get_texture_obj(tex) }) else {
        return;
    };
    let sel = if has_slice != 0 {
        "optimizeContentsForCPUAccess:slice:level:"
    } else {
        "optimizeContentsForCPUAccess:"
    };
    enc.rt.direct_noop(sel);
}

pub unsafe extern "C" fn blit_optimize_for_gpu(
    enc: *mut M2vBlitEnc,
    tex: u64,
    has_slice: i32,
    _slice: u64,
    _level: u64,
) {
    let (Some(enc), Some(_t)) = (unsafe { enc.as_mut() }, unsafe { get_texture_obj(tex) }) else {
        return;
    };
    let sel = if has_slice != 0 {
        "optimizeContentsForGPUAccess:slice:level:"
    } else {
        "optimizeContentsForGPUAccess:"
    };
    enc.rt.direct_noop(sel);
}

pub unsafe extern "C" fn blit_optimize_icb(
    enc: *mut M2vBlitEnc,
    icb: u64,
    loc: u64,
    len: u64,
) {
    let (Some(enc), Some(M2vObject::Icb(indirect_command_buffer))) =
        (unsafe { enc.as_mut() }, unsafe { borrow_handle(icb) })
    else {
        return;
    };
    enc.rt
        .direct_optimize_icb(indirect_command_buffer, NsRange::new(loc, len));
}

pub unsafe extern "C" fn blit_reset_icb(enc: *mut M2vBlitEnc, icb: u64, loc: u64, len: u64) {
    let (Some(enc), Some(M2vObject::Icb(buffer))) =
        (unsafe { enc.as_mut() }, unsafe { borrow_handle(icb) })
    else {
        return;
    };
    enc.rt.direct_reset_icb(buffer, NsRange::new(loc, len));
}

fn sync_managed_slice(enc: &mut M2vBlitEnc, t: &M2vTextureObj, slice: u64, level: u64) -> bool {
    let Some(managed) = &t.managed else {
        return false;
    };
    let Some(lv) = managed.layout.level(level) else {
        return false;
    };
    if slice >= managed.layout.slices() {
        return false;
    }
    let dst_off = lv.offset + slice * lv.bytes_per_slice;
    enc.rt.direct_copy_texture_to_buffer(
        Some(&t.rt),
        slice,
        level,
        MtlOrigin::new(0, 0, 0),
        MtlSize::new(lv.size[0], lv.size[1], lv.size[2]),
        Some(&managed.cpu_buffer),
        dst_off,
        lv.bytes_per_row,
        lv.bytes_per_image,
        false,
        0,
    );
    true
}

pub unsafe extern "C" fn blit_synchronize_resource(enc: *mut M2vBlitEnc, resource: u64) {
    let Some(enc) = (unsafe { enc.as_mut() }) else {
        return;
    };
    match unsafe { borrow_handle(resource) } {
        Some(M2vObject::Buffer(b)) => {
            enc.rt
                .direct_synchronize_resource(Some(ResourceRef::Buffer(&b.rt)));
        }
        Some(M2vObject::Texture(t)) => {
            if let Some(managed) = &t.managed {
                let slices = managed.layout.slices();
                let levels = managed.layout.levels().len() as u64;
                for lv in 0..levels {
                    for sl in 0..slices {
                        let _ = sync_managed_slice(enc, t, sl, lv);
                    }
                }
            } else {
                enc.rt
                    .direct_synchronize_resource(Some(ResourceRef::Texture(&t.rt)));
            }
        }
        Some(M2vObject::Icb(icb)) => {
            enc.rt
                .direct_synchronize_resource(Some(ResourceRef::Icb(icb)));
        }
        _ => {}
    }
}

pub unsafe extern "C" fn blit_synchronize_texture(
    enc: *mut M2vBlitEnc,
    tex: u64,
    slice: u64,
    level: u64,
) {
    let (Some(enc), Some(t)) = (unsafe { enc.as_mut() }, unsafe { get_texture_obj(tex) }) else {
        return;
    };
    if !sync_managed_slice(enc, t, slice, level) {
        enc.rt.direct_synchronize_texture(&t.rt);
    }
}

pub unsafe extern "C" fn blit_update_fence(enc: *mut M2vBlitEnc, fence: u64) {
    let (Some(enc), Some(M2vObject::Fence(fence))) =
        (unsafe { enc.as_mut() }, unsafe { borrow_handle(fence) })
    else {
        return;
    };
    enc.rt.direct_update_fence(fence);
}

pub unsafe extern "C" fn blit_wait_for_fence(enc: *mut M2vBlitEnc, fence: u64) {
    let (Some(enc), Some(M2vObject::Fence(fence))) =
        (unsafe { enc.as_mut() }, unsafe { borrow_handle(fence) })
    else {
        return;
    };
    enc.rt.direct_wait_for_fence(fence);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_surfaces_deduplicates_overflows_and_promotes_on_remove() {
        let mut set = InlineSurfaces::new();
        assert!(set.is_empty());
        for id in 1..=12 {
            set.insert(id);
            set.insert(id);
        }
        assert_eq!(set.len(), 12);
        for id in 1..=12 {
            assert!(set.contains(id));
        }
        assert!(set.remove(3));
        assert!(!set.contains(3));
        assert_eq!(set.len(), 11);
        assert!(set.remove(11));
        assert!(!set.contains(11));
        assert_eq!(set.len(), 10);

        let mut collected = Vec::new();
        set.with_slice(|s| collected.extend_from_slice(s));
        collected.sort_unstable();
        assert_eq!(collected, vec![1, 2, 4, 5, 6, 7, 8, 9, 10, 12]);

        set.clear();
        assert!(set.is_empty());
        assert_eq!(set.len(), 0);
    }
}
