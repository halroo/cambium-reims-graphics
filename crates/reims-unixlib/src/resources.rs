// SPDX-License-Identifier: MIT
//! FFI resource lifecycle: queues, heaps, buffers, textures, `IOSurface` zero-copy `DMA-BUF` +
//! Venus host-memory fallback, samplers, depth-stencil states, events, fences, and shared events.

use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::Path;
use std::sync::Arc;

use reims_vgpu_graphics::managed::LinearLayout;
use reims_vgpu_graphics::wire::{
    RGFX_MANAGED_TEXTURE_LINEAR, RGFX_QUEUE_UNSHARED, RGFX_TEXTURE_VIEW_SUBRANGE,
    RGFX_TEXTURE_VIEW_SWIZZLE, RGFX_YCBCR_MATRIX_DCI_P3, RGFX_YCBCR_MATRIX_ITU_R_601_4,
    RGFX_YCBCR_MATRIX_ITU_R_709_2, RGFX_YCBCR_MATRIX_ITU_R_2020, RGFX_YCBCR_MATRIX_NONE,
    RGFX_YCBCR_MATRIX_P3_D65, RGFX_YCBCR_MATRIX_SMPTE_240M_1995, RgfxDeviceInfo,
    RgfxStencilDescriptor, RgfxSurfaceFacts, RgfxTextureDescriptor, RgfxTextureView,
};
use reims_vgpu_vulkan::core::host::HostPtr;
use reims_vgpu_vulkan::core::platform::device::{GpuDevice, NoCopyDeallocator};
use reims_vgpu_vulkan::core::platform::event::SharedEvent as _;
use reims_vgpu_vulkan::core::platform::host_range::HostRange;
use reims_vgpu_vulkan::core::platform::resource::{
    Buffer as _, GpuResource as _, Heap as _, SamplerState as _, Texture as _,
};
use reims_vgpu_vulkan::core::platform::types::{MtlOrigin, MtlRegion, MtlSize, NsRange, Swizzle};
use reims_vgpu_vulkan::core::platform::values::{
    BufferDesc, DepthStencilDesc, HeapDesc, OptionSet, SamplerDesc, StencilDesc, SurfaceFacts,
    SurfaceMatrix, SurfacePlane, TextureDesc,
};
use reims_vgpu_vulkan::core::platform::{Handle as _, Platform as _};
use reims_vgpu_vulkan::core::raise::OnFault;
use reims_vgpu_vulkan::rt_platform::{RtDevice, RtObj, RtTexture};

use crate::caps::{CAPS_CACHE_PATH, build_device_info, read_cached_caps};
use crate::device::{
    CallbackQueue, DeviceLease, M2vBufferObj, M2vDevice, M2vHeapObj, M2vObject, M2vTextureObj,
    ManagedTextureBacking, SurfaceKey, borrow_handle, box_handle, destroy_handle, global_platform,
    next_synthetic_resource_id,
};
use crate::ffi_types::{
    M2V_CB_DEALLOCATOR, M2V_CB_SHARED_EVENT, M2vCallbackEvent, M2vSamplerParams,
};
use crate::timeline::UnixTimeline;

const STORAGE_MODE_SHIFT: u32 = 4;
const STORAGE_MODE_MASK: u64 = 0xf << STORAGE_MODE_SHIFT;
const TEXTURE_TYPE_2D: u32 = 2;
const TEXTURE_TYPE_2D_ARRAY: u32 = 3;
const USAGE_SHADER_WRITE: u32 = 0x2;
const USAGE_SHADER_ATOMIC: u32 = 0x20;
const USAGE_UNKNOWN: u32 = 0;

#[inline]
pub fn to_texture_desc(d: &RgfxTextureDescriptor) -> TextureDesc {
    TextureDesc {
        texture_type: u64::from(d.texture_type),
        pixel_format: u64::from(d.pixel_format),
        width: u64::from(d.width),
        height: u64::from(d.height),
        depth: u64::from(d.depth),
        mipmap_level_count: u64::from(d.mipmap_level_count),
        sample_count: u64::from(d.sample_count),
        array_length: u64::from(d.array_length),
        usage: u64::from(d.usage),
        resource_options: Some(u64::from(d.options)),
        swizzle: (d.swizzle != 0).then(|| unpack_swizzle(d.swizzle)),
        resource_index: None,
        ..TextureDesc::default()
    }
}

#[inline]
pub fn unpack_swizzle(packed: u32) -> Swizzle {
    let [red, green, blue, alpha] = packed.to_le_bytes();
    Swizzle {
        red,
        green,
        blue,
        alpha,
    }
}

#[inline]
fn effective_resource_id(tex: &RtObj<RtTexture>) -> u64 {
    let rid = tex.gpu_resource_id();
    if rid != 0 {
        rid
    } else {
        next_synthetic_resource_id()
    }
}

#[inline]
fn desc_shader_writable(usage: u32) -> bool {
    usage == USAGE_UNKNOWN || (usage & (USAGE_SHADER_WRITE | USAGE_SHADER_ATOMIC)) != 0
}

fn make_deallocator(callbacks: &Arc<CallbackQueue>, cookie: u64) -> Option<NoCopyDeallocator> {
    if cookie == 0 {
        return None;
    }
    let cbq = Arc::clone(callbacks);
    Some(Box::new(move || {
        cbq.push(M2vCallbackEvent {
            kind: M2V_CB_DEALLOCATOR,
            status: 0,
            cookie,
            value: 0,
            gpu_start_ns: 0,
            gpu_end_ns: 0,
        });
    }))
}

struct AlwaysFireDealloc {
    callbacks: Arc<CallbackQueue>,
    cookie: u64,
}

impl Drop for AlwaysFireDealloc {
    fn drop(&mut self) {
        if self.cookie != 0 {
            self.callbacks.push(M2vCallbackEvent {
                kind: M2V_CB_DEALLOCATOR,
                status: 0,
                cookie: self.cookie,
                value: 0,
                gpu_start_ns: 0,
                gpu_end_ns: 0,
            });
            self.cookie = 0;
        }
    }
}

fn described_pixel_format(device: &RtObj<RtDevice>, pixel_format: u64) -> bool {
    let info = device.pixel_format_info(pixel_format);
    let empty = info.flags == 0
        && info.cast_class == 0
        && info.block_bytes == 0
        && info.block_width == 0
        && info.block_height == 0
        && info.block_depth == 0;
    let named_invalid = info
        .name
        .as_deref()
        .is_none_or(|n| n == "MTLPixelFormatInvalid");
    !(empty && named_invalid)
}

fn convert_surface_facts(raw: &RgfxSurfaceFacts) -> SurfaceFacts {
    let ycbcr_matrix = match raw.ycbcr_matrix {
        RGFX_YCBCR_MATRIX_NONE => None,
        RGFX_YCBCR_MATRIX_ITU_R_601_4 => Some(SurfaceMatrix::Itu601),
        RGFX_YCBCR_MATRIX_ITU_R_709_2 => Some(SurfaceMatrix::Itu709),
        RGFX_YCBCR_MATRIX_ITU_R_2020 => Some(SurfaceMatrix::Itu2020),
        RGFX_YCBCR_MATRIX_SMPTE_240M_1995 => Some(SurfaceMatrix::Smpte240M1995),
        RGFX_YCBCR_MATRIX_DCI_P3 => Some(SurfaceMatrix::DciP3),
        RGFX_YCBCR_MATRIX_P3_D65 => Some(SurfaceMatrix::P3D65),
        _ => Some(SurfaceMatrix::Other),
    };
    SurfaceFacts {
        pixel_format: raw.surface_pixel_format,
        plane_count: u64::from(raw.plane_count),
        width: u64::from(raw.width),
        height: u64::from(raw.height),
        chroma_offset: raw.chroma_offset,
        chroma_bytes_per_row: raw.chroma_bytes_per_row,
        ycbcr_matrix,
    }
}

pub unsafe extern "C" fn query_device_caps(out_info: *mut RgfxDeviceInfo) -> i32 {
    if out_info.is_null() {
        return -1;
    }
    if let Some(cached) = read_cached_caps(Path::new(CAPS_CACHE_PATH)) {
        // SAFETY: `out_info` is non-null and aligned for `RgfxDeviceInfo`.
        unsafe {
            *out_info = cached;
        }
        return 0;
    }
    let Some(lease) = DeviceLease::acquire() else {
        return -2;
    };
    let info = build_device_info(&lease.device);
    // SAFETY: `out_info` is non-null and aligned for `RgfxDeviceInfo`.
    unsafe {
        *out_info = info;
    }
    0
}

pub unsafe extern "C" fn device_create(sync_fd: i32) -> *mut M2vDevice {
    match M2vDevice::new(sync_fd) {
        Some(dev) => Box::into_raw(Box::new(dev)),
        None => std::ptr::null_mut(),
    }
}

pub unsafe extern "C" fn device_destroy(dev: *mut M2vDevice) {
    if !dev.is_null() {
        // SAFETY: `dev` was created by `device_create` and is destroyed once.
        drop(unsafe { Box::from_raw(dev) });
    }
}

pub unsafe extern "C" fn device_is_venus(dev: *mut M2vDevice) -> i32 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    i32::from(rt_dev.is_venus())
}

pub unsafe extern "C" fn device_has_unified_memory(dev: *mut M2vDevice) -> i32 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    i32::from(rt_dev.rt().has_unified_memory())
}

pub unsafe extern "C" fn device_wait_callbacks(
    dev: *mut M2vDevice,
    out_events: *mut M2vCallbackEvent,
    max_events: u32,
    timeout_ms: i32,
) -> i32 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return -1;
    };
    if out_events.is_null() || max_events == 0 {
        return 0;
    }
    // SAFETY: caller provides an `out_events` buffer of at least `max_events` elements.
    let slice = unsafe { std::slice::from_raw_parts_mut(out_events, max_events as usize) };
    dev.wait_callbacks(slice, timeout_ms)
}

pub unsafe extern "C" fn device_shutdown_callbacks(dev: *mut M2vDevice) {
    if let Some(dev) = unsafe { dev.as_ref() } {
        dev.callbacks.shutdown();
    }
}

pub unsafe extern "C" fn object_destroy(_dev: *mut M2vDevice, handle: u64) {
    if handle != 0 {
        // SAFETY: the owner destroys each live handle once.
        unsafe { destroy_handle(handle) };
    }
}

pub unsafe extern "C" fn heap_texture_size_and_align(
    dev: *mut M2vDevice,
    desc: *const RgfxTextureDescriptor,
    out_size: *mut u64,
    out_align: *mut u64,
) -> i32 {
    let (Some(dev), Some(desc)) = (unsafe { dev.as_ref() }, unsafe { desc.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    if !described_pixel_format(&rt_dev, u64::from(desc.pixel_format)) {
        return 0;
    }
    let td = global_platform().texture_descriptor(&to_texture_desc(desc));
    let Ok(sa) = rt_dev.heap_texture_size_and_align(&td) else {
        return 0;
    };
    if sa.size == 0 || sa.align == 0 {
        return 0;
    }
    if !out_size.is_null() {
        // SAFETY: `out_size` is valid when non-null.
        unsafe {
            *out_size = sa.size;
        }
    }
    if !out_align.is_null() {
        // SAFETY: `out_align` is valid when non-null.
        unsafe {
            *out_align = sa.align;
        }
    }
    1
}

pub unsafe extern "C" fn queue_create(dev: *mut M2vDevice, flags: u32) -> u64 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.queue_device() else {
        return 0;
    };
    let made = if flags & RGFX_QUEUE_UNSHARED != 0 {
        rt_dev.new_command_queue_unshared()
    } else {
        rt_dev.new_command_queue()
    };
    made.map_or(0, |q| box_handle(M2vObject::Queue(q)))
}

/// RgfxHeap owns automatic suballocation and returns ranges when resources become
/// aliasable or die. Both guest heap types therefore send explicit offsets over
/// this ABI. Keep the public type in the guest and give its allocator a placement
/// backing. Sparse and unknown types still go through the runtime's validation.
fn backing_heap_desc(size: u64, options: u32, heap_type: i32) -> HeapDesc {
    const AUTOMATIC: i32 = 0;
    const PLACEMENT: i32 = 1;
    let backing = match heap_type {
        AUTOMATIC => PLACEMENT,
        other => other,
    };
    HeapDesc {
        size,
        heap_type: i64::from(backing),
        options: vec![OptionSet::ResourceOptions(u64::from(options))],
        pinned_gpu_address: None,
        pin_block: None,
    }
}

pub unsafe extern "C" fn heap_create(
    dev: *mut M2vDevice,
    size_bytes: u64,
    options: u32,
    heap_type: i32,
    out_gpu_addr: *mut u64,
    out_contents: *mut *mut libc::c_void,
    out_size: *mut u64,
) -> u64 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    let desc = backing_heap_desc(size_bytes, options, heap_type);
    let Ok(made) = rt_dev.new_heap(&desc) else {
        return 0;
    };
    let Some(heap) = made.heap else {
        return 0;
    };
    let gpu_addr = heap.gpu_address();
    let ptr = heap.contents_ptr();
    let sz = heap.size_bytes();
    if !out_gpu_addr.is_null() {
        // SAFETY: `out_gpu_addr` is non-null.
        unsafe {
            *out_gpu_addr = gpu_addr;
        }
    }
    if !out_contents.is_null() {
        // SAFETY: `out_contents` is non-null.
        unsafe {
            *out_contents = ptr.cast();
        }
    }
    if !out_size.is_null() {
        // SAFETY: `out_size` is non-null.
        unsafe {
            *out_size = sz;
        }
    }
    let escaped = heap.escaped_copy().map(|esc| {
        dev.escapes.add(&esc);
        (dev.escapes.clone(), esc)
    });
    box_handle(M2vObject::Heap(M2vHeapObj { rt: heap, escaped }))
}

pub unsafe extern "C" fn heap_create_nocopy(
    dev: *mut M2vDevice,
    ptr: *mut libc::c_void,
    size_bytes: u64,
    options: u32,
    heap_type: i32,
    dealloc_cookie: u64,
    out_gpu_addr: *mut u64,
) -> u64 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    if ptr.is_null() || size_bytes == 0 {
        return 0;
    }
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    let desc = backing_heap_desc(size_bytes, options, heap_type);
    let dealloc = make_deallocator(&dev.callbacks, dealloc_cookie);
    // SAFETY: caller keeps `ptr..ptr + size_bytes` mapped until `dealloc_cookie` fires.
    let range = unsafe { HostRange::new(HostPtr::from_ptr(ptr.cast::<u8>()), size_bytes) };
    let Ok(made) = rt_dev.new_heap_over_host_memory(range, &desc, dealloc) else {
        return 0;
    };
    let Some(heap) = made.heap else {
        return 0;
    };
    if !out_gpu_addr.is_null() {
        // SAFETY: `out_gpu_addr` is non-null.
        unsafe {
            *out_gpu_addr = heap.gpu_address();
        }
    }
    let escaped = heap.escaped_copy().map(|esc| {
        dev.escapes.add(&esc);
        (dev.escapes.clone(), esc)
    });
    box_handle(M2vObject::Heap(M2vHeapObj { rt: heap, escaped }))
}

pub unsafe extern "C" fn heap_set_purgeable(
    _dev: *mut M2vDevice,
    heap_handle: u64,
    state: u64,
) -> u64 {
    let Some(M2vObject::Heap(h)) = (unsafe { borrow_handle(heap_handle) }) else {
        return 2;
    };
    h.rt.set_purgeable_state(state).unwrap_or(2)
}

pub unsafe extern "C" fn buffer_create(
    dev: *mut M2vDevice,
    length: u64,
    options: u32,
    out_gpu_addr: *mut u64,
    out_contents: *mut *mut libc::c_void,
) -> u64 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    let Ok(Some(buf)) = rt_dev.new_buffer_of_length(OnFault::Return, length, u64::from(options))
    else {
        return 0;
    };
    if !out_gpu_addr.is_null() {
        // SAFETY: `out_gpu_addr` is non-null.
        unsafe {
            *out_gpu_addr = buf.gpu_address();
        }
    }
    if !out_contents.is_null() {
        // SAFETY: `out_contents` is non-null.
        unsafe {
            *out_contents = buf.contents().as_ptr::<u8>().cast();
        }
    }
    box_handle(M2vObject::Buffer(M2vBufferObj {
        rt: buf,
        escaped: parking_lot::Mutex::new(None),
    }))
}

pub unsafe extern "C" fn buffer_create_nocopy(
    dev: *mut M2vDevice,
    ptr: *mut libc::c_void,
    length: u64,
    options: u32,
    zero_from: u64,
    dealloc_cookie: u64,
    out_gpu_addr: *mut u64,
) -> u64 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    if ptr.is_null() || length == 0 {
        return 0;
    }
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    // SAFETY: caller keeps `ptr..ptr + length` mapped until `dealloc_cookie` fires.
    let range = unsafe { HostRange::new(HostPtr::from_ptr(ptr.cast::<u8>()), length) };
    let cbq = Arc::clone(&dev.callbacks);
    let dealloc = (dealloc_cookie != 0).then(
        || -> Box<dyn FnOnce(HostPtr, u64) + Send> {
            Box::new(move |_ptr, _len| {
                cbq.push(M2vCallbackEvent {
                    kind: M2V_CB_DEALLOCATOR,
                    status: 0,
                    cookie: dealloc_cookie,
                    value: 0,
                    gpu_start_ns: 0,
                    gpu_end_ns: 0,
                });
            })
        },
    );
    let desc = BufferDesc {
        length,
        options: vec![OptionSet::ResourceOptions(u64::from(options))],
        pinned_gpu_address: None,
        pin_block: None,
        contents: Some(range),
        no_copy: true,
        deallocator: dealloc,
        zero_from: (zero_from < length).then_some(zero_from),
    };
    let Ok(Some(buf)) = rt_dev.new_buffer(desc) else {
        return 0;
    };
    if !out_gpu_addr.is_null() {
        // SAFETY: `out_gpu_addr` is non-null.
        unsafe {
            *out_gpu_addr = buf.gpu_address();
        }
    }
    box_handle(M2vObject::Buffer(M2vBufferObj {
        rt: buf,
        escaped: parking_lot::Mutex::new(None),
    }))
}

pub unsafe extern "C" fn buffer_create_in_heap(
    _dev: *mut M2vDevice,
    heap_handle: u64,
    offset: u64,
    length: u64,
    options: u32,
    out_gpu_addr: *mut u64,
    out_contents: *mut *mut libc::c_void,
) -> u64 {
    let Some(M2vObject::Heap(h)) = (unsafe { borrow_handle(heap_handle) }) else {
        return 0;
    };
    let Ok(Some(buf)) = h.rt.new_buffer_of_length(length, u64::from(options), offset) else {
        return 0;
    };
    if !out_gpu_addr.is_null() {
        // SAFETY: `out_gpu_addr` is non-null.
        unsafe {
            *out_gpu_addr = buf.gpu_address();
        }
    }
    if !out_contents.is_null() {
        // SAFETY: `out_contents` is non-null.
        unsafe {
            *out_contents = buf.contents().as_ptr::<u8>().cast();
        }
    }
    box_handle(M2vObject::Buffer(M2vBufferObj {
        rt: buf,
        escaped: parking_lot::Mutex::new(None),
    }))
}

pub unsafe extern "C" fn buffer_did_modify_range(
    _dev: *mut M2vDevice,
    buf_handle: u64,
    location: u64,
    length: u64,
) {
    if let Some(M2vObject::Buffer(b)) = unsafe { borrow_handle(buf_handle) } {
        let _ = b
            .rt
            .did_modify_range(OnFault::Return, NsRange::new(location, length));
    }
}

pub unsafe extern "C" fn buffer_note_escaped(dev: *mut M2vDevice, buf_handle: u64) {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return;
    };
    let Some(M2vObject::Buffer(b)) = (unsafe { borrow_handle(buf_handle) }) else {
        return;
    };
    if let Some(esc) = b.rt.escaped_copy() {
        let mut slot = b.escaped.lock();
        if slot.is_none() {
            dev.escapes.add(&esc);
            *slot = Some((dev.escapes.clone(), esc));
        }
    }
}

pub unsafe extern "C" fn buffer_set_purgeable(
    _dev: *mut M2vDevice,
    buf_handle: u64,
    state: u64,
) -> u64 {
    let Some(M2vObject::Buffer(b)) = (unsafe { borrow_handle(buf_handle) }) else {
        return 2;
    };
    b.rt.set_purgeable_state(state).unwrap_or(2)
}

pub unsafe extern "C" fn texture_create(
    dev: *mut M2vDevice,
    desc: *const RgfxTextureDescriptor,
    heap_handle: u64,
    heap_offset: u64,
    out_resource_id: *mut u64,
) -> u64 {
    let (Some(dev), Some(desc)) = (unsafe { dev.as_ref() }, unsafe { desc.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    if !described_pixel_format(&rt_dev, u64::from(desc.pixel_format)) {
        return 0;
    }
    let td = global_platform().texture_descriptor(&to_texture_desc(desc));
    let made = if heap_handle != 0 {
        let Some(M2vObject::Heap(h)) = (unsafe { borrow_handle(heap_handle) }) else {
            return 0;
        };
        h.rt.new_texture(&td, heap_offset).ok().flatten()
    } else {
        rt_dev.new_texture(OnFault::Return, &td).ok().flatten()
    };
    let Some(tex) = made else {
        return 0;
    };
    let rid = effective_resource_id(&tex);
    if !out_resource_id.is_null() {
        // SAFETY: `out_resource_id` is non-null.
        unsafe {
            *out_resource_id = rid;
        }
    }
    box_handle(M2vObject::Texture(M2vTextureObj {
        rt: tex,
        iosurface_id: None,
        shader_writable: desc_shader_writable(desc.usage),
        managed: None,
        surface_hold: None,
    }))
}

pub unsafe extern "C" fn texture_create_managed(
    dev: *mut M2vDevice,
    desc: *const RgfxTextureDescriptor,
    cpu_buf_handle: u64,
    bytes_per_block: u32,
    block_width: u32,
    block_height: u32,
    flags: u32,
    out_resource_id: *mut u64,
) -> u64 {
    let (Some(dev), Some(desc)) = (unsafe { dev.as_ref() }, unsafe { desc.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    if !described_pixel_format(&rt_dev, u64::from(desc.pixel_format)) {
        return 0;
    }
    let Some(M2vObject::Buffer(cpu_buf)) = (unsafe { borrow_handle(cpu_buf_handle) }) else {
        return 0;
    };
    let Some(layout) = LinearLayout::new(desc, bytes_per_block, block_width, block_height) else {
        return 0;
    };
    if cpu_buf.rt.length() < layout.size() {
        return 0;
    }

    // On unified-memory GPUs, try placing linear 1-level 2D/2DArray uncompressed Managed textures
    // directly over `cpu_buf` in-place first, falling back to two-copy `ManagedTextureBacking`.
    let linear_shape = (flags & RGFX_MANAGED_TEXTURE_LINEAR != 0)
        && block_width == 1
        && block_height == 1
        && desc.mipmap_level_count == 1
        && desc.sample_count == 1
        && (desc.texture_type == TEXTURE_TYPE_2D
            || (desc.texture_type == TEXTURE_TYPE_2D_ARRAY && desc.array_length == 1));
    if rt_dev.rt().has_unified_memory()
        && linear_shape
        && let Some(lv0) = layout.level(0)
    {
        let mut shared_desc = to_texture_desc(desc);
        shared_desc.resource_options = Some(u64::from(desc.options) & !STORAGE_MODE_MASK);
        let td = global_platform().texture_descriptor(&shared_desc);
        let over = if desc.texture_type == TEXTURE_TYPE_2D_ARRAY {
            cpu_buf
                .rt
                .new_linear_texture(&td, 0, lv0.bytes_per_row, lv0.bytes_per_slice)
                .ok()
                .flatten()
        } else {
            cpu_buf
                .rt
                .new_texture(OnFault::Return, &td, 0, lv0.bytes_per_row)
                .ok()
                .flatten()
        };
        if let Some(tex) = over {
            let rid = effective_resource_id(&tex);
            if !out_resource_id.is_null() {
                // SAFETY: `out_resource_id` is non-null.
                unsafe {
                    *out_resource_id = rid;
                }
            }
            return box_handle(M2vObject::Texture(M2vTextureObj {
                rt: tex,
                iosurface_id: None,
                shader_writable: desc_shader_writable(desc.usage),
                managed: None,
                surface_hold: None,
            }));
        }
    }

    let td = global_platform().texture_descriptor(&to_texture_desc(desc));
    let Ok(Some(tex)) = rt_dev.new_texture(OnFault::Return, &td) else {
        return 0;
    };
    let rid = effective_resource_id(&tex);
    if !out_resource_id.is_null() {
        // SAFETY: `out_resource_id` is non-null.
        unsafe {
            *out_resource_id = rid;
        }
    }
    box_handle(M2vObject::Texture(M2vTextureObj {
        rt: tex,
        iosurface_id: None,
        shader_writable: desc_shader_writable(desc.usage),
        managed: Some(Arc::new(ManagedTextureBacking {
            cpu_buffer: cpu_buf.rt.clone_ref(),
            layout,
        })),
        surface_hold: None,
    }))
}

pub unsafe extern "C" fn texture_replace_region_managed(
    _dev: *mut M2vDevice,
    tex_handle: u64,
    level: u32,
    slice: u32,
    origin: *const u32,
    size: *const u32,
) {
    if origin.is_null() || size.is_null() {
        return;
    }
    let Some(M2vObject::Texture(t)) = (unsafe { borrow_handle(tex_handle) }) else {
        return;
    };
    let Some(managed) = &t.managed else {
        // In-place unified memory Managed texture: CPU writes in `cpu_buffer` are already visible!
        return;
    };
    // SAFETY: `origin` and `size` point to 3 `u32`s each.
    let orig = unsafe { [u64::from(*origin), u64::from(*origin.add(1)), u64::from(*origin.add(2))] };
    // SAFETY: `size` points to 3 `u32`s.
    let sz = unsafe { [u64::from(*size), u64::from(*size.add(1)), u64::from(*size.add(2))] };
    let (Some(lv), Some((offset, span))) = (
        managed.layout.level(u64::from(level)),
        managed
            .layout
            .region(u64::from(level), u64::from(slice), orig, sz),
    ) else {
        return;
    };
    let base = managed.cpu_buffer.contents().as_ptr::<u8>();
    if base.is_null() {
        return;
    }
    // SAFETY: `offset + span <= managed.layout.size() <= managed.cpu_buffer.length()`.
    let src_ptr = unsafe { base.add(offset as usize) };
    // SAFETY: `src_ptr..src_ptr + span` stays mapped inside `managed.cpu_buffer` for this call.
    let range = unsafe { HostRange::new(HostPtr::from_ptr(src_ptr), span) };
    let region = MtlRegion::new(
        MtlOrigin::new(orig[0], orig[1], orig[2]),
        MtlSize::new(sz[0], sz[1], sz[2]),
    );
    let _ = t.rt.replace_region(
        region,
        u64::from(level),
        u64::from(slice),
        range,
        lv.bytes_per_row,
        lv.bytes_per_image,
    );
}

fn texture_copy_span(
    dev: *mut M2vDevice,
    t: &M2vTextureObj,
    sz: [u32; 3],
    bytes_per_row: u64,
    bytes_per_image: u64,
) -> Option<u64> {
    let rt_dev = (unsafe { dev.as_ref() })?.ensure_rt()?;
    let info = rt_dev.pixel_format_info(t.rt.pixel_format());
    if info.block_bytes == 0 {
        return None;
    }
    let bw = u64::from(info.block_width.max(1));
    let bh = u64::from(info.block_height.max(1));
    let row = u64::from(sz[0]).div_ceil(bw).checked_mul(u64::from(info.block_bytes))?;
    let rows = u64::from(sz[1]).div_ceil(bh);
    let images = u64::from(sz[2]);
    let image_span = rows
        .saturating_sub(1)
        .checked_mul(bytes_per_row)?
        .checked_add(row)?;
    images
        .saturating_sub(1)
        .checked_mul(bytes_per_image)?
        .checked_add(image_span)
}

pub unsafe extern "C" fn texture_replace_region_bytes(
    dev: *mut M2vDevice,
    tex_handle: u64,
    level: u32,
    slice: u32,
    origin: *const u32,
    size: *const u32,
    bytes: *const libc::c_void,
    bytes_per_row: u64,
    bytes_per_image: u64,
) -> i32 {
    if origin.is_null() || size.is_null() || bytes.is_null() {
        return 0;
    }
    let Some(M2vObject::Texture(t)) = (unsafe { borrow_handle(tex_handle) }) else {
        return 0;
    };
    // SAFETY: `origin` and `size` point to 3 `u32`s each.
    let orig = unsafe { [*origin, *origin.add(1), *origin.add(2)] };
    // SAFETY: `size` points to 3 `u32`s.
    let sz = unsafe { [*size, *size.add(1), *size.add(2)] };
    if sz[0] == 0 || sz[1] == 0 || sz[2] == 0 {
        return 1;
    }
    let Some(span) = texture_copy_span(dev, t, sz, bytes_per_row, bytes_per_image) else {
        return 0;
    };
    let Ok(span_usize) = usize::try_from(span) else {
        return 0;
    };
    // SAFETY: caller provides `bytes` covering `span_usize` bytes for this synchronous call.
    let src = unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), span_usize) };
    let region = metal2vulkan_runtime::Region {
        origin: orig,
        size: sz,
    };
    i32::from(
        t.rt.rt()
            .replace_region(
                region,
                level,
                slice,
                metal2vulkan_runtime::HostBytes::from(src),
                bytes_per_row,
                bytes_per_image,
            )
            .is_ok(),
    )
}

pub unsafe extern "C" fn texture_get_bytes(
    dev: *mut M2vDevice,
    tex_handle: u64,
    level: u32,
    slice: u32,
    origin: *const u32,
    size: *const u32,
    out_bytes: *mut libc::c_void,
    bytes_per_row: u64,
    bytes_per_image: u64,
) -> i32 {
    if origin.is_null() || size.is_null() || out_bytes.is_null() {
        return 0;
    }
    let Some(M2vObject::Texture(t)) = (unsafe { borrow_handle(tex_handle) }) else {
        return 0;
    };
    // SAFETY: `origin` and `size` point to 3 `u32`s each.
    let orig = unsafe { [*origin, *origin.add(1), *origin.add(2)] };
    // SAFETY: `size` points to 3 `u32`s.
    let sz = unsafe { [*size, *size.add(1), *size.add(2)] };
    if sz[0] == 0 || sz[1] == 0 || sz[2] == 0 {
        return 1;
    }
    let Some(span) = texture_copy_span(dev, t, sz, bytes_per_row, bytes_per_image) else {
        return 0;
    };
    let Ok(span_usize) = usize::try_from(span) else {
        return 0;
    };
    // SAFETY: caller provides `out_bytes` covering `span_usize` bytes.
    let dst = unsafe { std::slice::from_raw_parts_mut(out_bytes.cast::<u8>(), span_usize) };
    let region = metal2vulkan_runtime::Region {
        origin: orig,
        size: sz,
    };
    i32::from(
        t.rt.rt()
            .get_bytes(dst, bytes_per_row, bytes_per_image, region, level, slice)
            .is_ok(),
    )
}

pub unsafe extern "C" fn texture_create_view(
    dev: *mut M2vDevice,
    view: *const RgfxTextureView,
    out_resource_id: *mut u64,
) -> u64 {
    let (Some(dev), Some(m)) = (unsafe { dev.as_ref() }, unsafe { view.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    let subrange = m.flags & RGFX_TEXTURE_VIEW_SUBRANGE != 0;
    let swizzled = m.flags & RGFX_TEXTURE_VIEW_SWIZZLE != 0;
    if m.flags & !(RGFX_TEXTURE_VIEW_SUBRANGE | RGFX_TEXTURE_VIEW_SWIZZLE) != 0
        || (swizzled && !subrange)
    {
        return 0;
    }
    if !described_pixel_format(&rt_dev, u64::from(m.pixel_format)) {
        return 0;
    }
    let Some(M2vObject::Texture(parent)) = (unsafe { borrow_handle(m.parent_obj_id) }) else {
        return 0;
    };
    let format = u64::from(m.pixel_format);
    let texture_type = u64::from(m.texture_type);
    let levels = NsRange::new(u64::from(m.level_start), u64::from(m.level_count));
    let slices = NsRange::new(u64::from(m.slice_start), u64::from(m.slice_count));
    let made = match (subrange, swizzled) {
        (false, _) => parent.rt.new_texture_view(format).ok().flatten(),
        (true, false) => parent
            .rt
            .new_texture_subview(format, texture_type, levels, slices)
            .ok()
            .flatten(),
        (true, true) => parent
            .rt
            .new_swizzled_texture_subview(
                format,
                texture_type,
                levels,
                slices,
                unpack_swizzle(m.swizzle),
            )
            .ok()
            .flatten(),
    };
    let Some(tex) = made else {
        return 0;
    };
    let rid = effective_resource_id(&tex);
    if !out_resource_id.is_null() {
        // SAFETY: `out_resource_id` is non-null.
        unsafe {
            *out_resource_id = rid;
        }
    }
    box_handle(M2vObject::Texture(M2vTextureObj {
        rt: tex,
        iosurface_id: parent.iosurface_id,
        shader_writable: parent.shader_writable,
        managed: parent.managed.clone(),
        surface_hold: parent.surface_hold.clone(),
    }))
}

pub unsafe extern "C" fn texture_create_from_buffer(
    dev: *mut M2vDevice,
    buf_handle: u64,
    offset: u64,
    bytes_per_row: u64,
    bytes_per_image: u64,
    is_linear_spi: i32,
    desc: *const RgfxTextureDescriptor,
    out_resource_id: *mut u64,
) -> u64 {
    let (Some(dev), Some(desc)) = (unsafe { dev.as_ref() }, unsafe { desc.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    if !described_pixel_format(&rt_dev, u64::from(desc.pixel_format)) {
        return 0;
    }
    let Some(M2vObject::Buffer(b)) = (unsafe { borrow_handle(buf_handle) }) else {
        return 0;
    };
    let td = global_platform().texture_descriptor(&to_texture_desc(desc));
    let made = if is_linear_spi != 0 {
        b.rt.new_linear_texture(&td, offset, bytes_per_row, bytes_per_image)
            .ok()
            .flatten()
    } else if desc.mipmap_level_count > 1 {
        b.rt.new_tiled_texture(&td, offset, bytes_per_row)
            .ok()
            .flatten()
    } else {
        b.rt.new_texture(OnFault::Return, &td, offset, bytes_per_row)
            .ok()
            .flatten()
    };
    let Some(tex) = made else {
        return 0;
    };
    let rid = effective_resource_id(&tex);
    if !out_resource_id.is_null() {
        // SAFETY: `out_resource_id` is non-null.
        unsafe {
            *out_resource_id = rid;
        }
    }
    box_handle(M2vObject::Texture(M2vTextureObj {
        rt: tex,
        iosurface_id: None,
        shader_writable: desc_shader_writable(desc.usage),
        managed: None,
        surface_hold: None,
    }))
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn texture_create_iosurface(
    dev: *mut M2vDevice,
    dmabuf_fd: i32,
    alloc_size: u64,
    base_ptr: *mut libc::c_void,
    surface_id: u32,
    plane: u32,
    plane_offset: u64,
    bytes_per_row: u64,
    facts: *const RgfxSurfaceFacts,
    desc: *const RgfxTextureDescriptor,
    dealloc_cookie: u64,
    out_resource_id: *mut u64,
) -> u64 {
    let owned_dmabuf = if dmabuf_fd >= 0 {
        // SAFETY: caller transfers ownership of `dmabuf_fd` from `REIMS_IOGPU_SURFACE_GET_DMABUF`.
        Some(unsafe { OwnedFd::from_raw_fd(dmabuf_fd) })
    } else {
        None
    };

    let dev_ref = unsafe { dev.as_ref() };
    let cookie_guard = dev_ref.and_then(|d| {
        (dealloc_cookie != 0).then(|| AlwaysFireDealloc {
            callbacks: Arc::clone(&d.callbacks),
            cookie: dealloc_cookie,
        })
    });

    let (Some(dev), Some(desc)) = (dev_ref, unsafe { desc.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    if alloc_size == 0 || !described_pixel_format(&rt_dev, u64::from(desc.pixel_format)) {
        return 0;
    }

    let dev_ino = owned_dmabuf.as_ref().and_then(|fd| {
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `fstat` initializes `st` on return 0.
        if unsafe { libc::fstat(fd.as_raw_fd(), st.as_mut_ptr()) } == 0 {
            // SAFETY: `fstat` succeeded.
            let info = unsafe { st.assume_init() };
            Some((info.st_dev as u64, info.st_ino as u64))
        } else {
            None
        }
    });

    let facts_val = unsafe { facts.as_ref() }.map(convert_surface_facts);
    let planar = facts_val.is_some_and(|f| f.plane_count > 0);
    let surface_plane = SurfacePlane {
        plane: u64::from(plane),
        offset: plane_offset,
        bytes_per_row,
        planar,
        facts: facts_val,
    };

    let mut td_val = to_texture_desc(desc);
    // IOSurface-backed textures use Shared storage over the surface's backing buffer.
    td_val.resource_options = Some(u64::from(desc.options) & !STORAGE_MODE_MASK);
    let td = global_platform().texture_descriptor(&td_val);

    let base_addr = base_ptr.addr() as u64;

    let key = SurfaceKey {
        surface_id,
        dev_ino,
        base_addr,
        alloc_size,
    };
    let import = || {
        // A failed DMA-BUF import can drop its release closure immediately or retire it
        // asynchronously. Keep our own reference until the fallback has taken ownership.
        let guard = cookie_guard.map(Arc::new);
        let release = || {
            guard.as_ref().map(|guard| -> NoCopyDeallocator {
                let guard = Arc::clone(guard);
                Box::new(move || drop(guard))
            })
        };
        #[cfg(feature = "surface-stats")]
        if !rt_dev.is_venus() && owned_dmabuf.is_some() {
            crate::device::surface_stats::DMA_ATTEMPTS.record(alloc_size);
        }
        if !rt_dev.is_venus()
            && let Some(fd) = owned_dmabuf
            && let Some(buffer) =
                reims_vgpu_vulkan::rt_platform::buffer::over_external_dma_buf_with_release(
                    &rt_dev,
                    fd,
                    base_addr,
                    alloc_size,
                    release(),
                )
        {
            #[cfg(feature = "surface-stats")]
            crate::device::surface_stats::DMA_ACCEPTED.record(alloc_size);
            return Some(buffer);
        }

        if base_ptr.is_null() {
            return None;
        }
        #[cfg(feature = "surface-stats")]
        crate::device::surface_stats::HOST_ATTEMPTS.record(alloc_size);
        // SAFETY: the retained IOSurface keeps these bytes mapped until the last release.
        let range = unsafe { HostRange::new(HostPtr::from_ptr(base_ptr.cast::<u8>()), alloc_size) };
        rt_dev
            .new_buffer_over_host_memory(OnFault::Return, range, 0, release())
            .ok()?
    };
    // Only import failures can fall back. A rejected plane must remain a refusal.
    let Some((hold, tex)) = dev.surface_texture(key, import, |buffer| {
        buffer
            .new_texture_over_surface_plane(OnFault::Return, &td, surface_plane)
            .ok()?
    }) else {
        return 0;
    };
    let rid = effective_resource_id(&tex);
    if !out_resource_id.is_null() {
        // SAFETY: `out_resource_id` is non-null.
        unsafe {
            *out_resource_id = rid;
        }
    }
    box_handle(M2vObject::Texture(M2vTextureObj {
        rt: tex,
        iosurface_id: Some(surface_id),
        shader_writable: desc_shader_writable(desc.usage),
        managed: None,
        surface_hold: Some(hold),
    }))
}

pub unsafe extern "C" fn texture_did_modify_data(_dev: *mut M2vDevice, tex_handle: u64) {
    if let Some(M2vObject::Texture(t)) = unsafe { borrow_handle(tex_handle) } {
        t.rt.did_modify_data();
    }
}

pub unsafe extern "C" fn texture_set_purgeable(
    dev: *mut M2vDevice,
    tex_handle: u64,
    state: u64,
) -> u64 {
    let Some(M2vObject::Texture(t)) = (unsafe { borrow_handle(tex_handle) }) else {
        return 2;
    };
    // Evict cached DMA-BUF import when an IOSurface texture goes Volatile (3) or Empty (4).
    if (state == 3 || state == 4)
        && let (Some(dev), Some(sid)) = (unsafe { dev.as_ref() }, t.iosurface_id)
    {
        dev.evict_surface(sid);
    }
    t.rt.set_purgeable_state(state).unwrap_or(2)
}

pub unsafe extern "C" fn evict_iosurface_cache(dev: *mut M2vDevice, surface_id: u32) {
    if let Some(dev) = unsafe { dev.as_ref() } {
        dev.evict_surface(surface_id);
    }
}

pub unsafe extern "C" fn sampler_create(
    dev: *mut M2vDevice,
    params: *const M2vSamplerParams,
    out_resource_id: *mut u64,
) -> u64 {
    let (Some(dev), Some(p)) = (unsafe { dev.as_ref() }, unsafe { params.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    let desc = SamplerDesc {
        min_filter: Some(u64::from(p.min_filter)),
        mag_filter: Some(u64::from(p.mag_filter)),
        lod_average: Some(p.flags & (1 << 1) != 0),
        compare_function: Some(u64::from(p.compare_function)),
        s_address_mode: Some(u64::from(p.s_address_mode)),
        t_address_mode: Some(u64::from(p.t_address_mode)),
        r_address_mode: Some(u64::from(p.r_address_mode)),
        mip_filter: Some(u64::from(p.mip_filter)),
        max_anisotropy: Some(u64::from(p.max_anisotropy)),
        normalized_coordinates: Some(p.flags & (1 << 0) != 0),
        support_argument_buffers: Some(p.flags & (1 << 2) != 0),
        reduction_mode: Some(u64::from(p.reduction_mode)),
        lod_min_clamp: Some(p.lod_min_clamp),
        lod_max_clamp: Some(p.lod_max_clamp),
        lod_bias: Some(p.lod_bias),
        border_color: Some(u64::from(p.border_color)),
        resource_index: None,
    };
    let Ok(Some(sampler)) = rt_dev.new_sampler_state(&desc) else {
        return 0;
    };
    if !out_resource_id.is_null() {
        // SAFETY: `out_resource_id` is non-null.
        unsafe {
            *out_resource_id = sampler.gpu_resource_id();
        }
    }
    box_handle(M2vObject::Sampler(sampler))
}

fn to_stencil_desc(s: &RgfxStencilDescriptor) -> StencilDesc {
    StencilDesc {
        stencil_compare_function: u64::from(s.stencil_compare),
        stencil_failure_operation: u64::from(s.stencil_fail_op),
        depth_failure_operation: u64::from(s.depth_fail_op),
        depth_stencil_pass_operation: u64::from(s.pass_op),
        read_mask: s.read_mask,
        write_mask: s.write_mask,
    }
}

pub unsafe extern "C" fn depth_stencil_create(
    dev: *mut M2vDevice,
    depth_compare: u32,
    depth_write_enabled: i32,
    front: *const RgfxStencilDescriptor,
    back: *const RgfxStencilDescriptor,
) -> u64 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    let desc = DepthStencilDesc {
        depth_compare_function: Some(u64::from(depth_compare)),
        depth_write_enabled: Some(depth_write_enabled != 0),
        front: unsafe { front.as_ref() }.map(to_stencil_desc),
        back: unsafe { back.as_ref() }.map(to_stencil_desc),
    };
    let Ok(Some(ds)) = rt_dev.new_depth_stencil_state(&desc) else {
        return 0;
    };
    box_handle(M2vObject::DepthStencil(ds))
}

pub unsafe extern "C" fn event_create(dev: *mut M2vDevice) -> u64 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    let Ok(Some(ev)) = rt_dev.new_event(OnFault::Return) else {
        return 0;
    };
    box_handle(M2vObject::Event(ev))
}

pub unsafe extern "C" fn fence_create(dev: *mut M2vDevice) -> u64 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    let Ok(Some(fence)) = rt_dev.new_fence() else {
        return 0;
    };
    box_handle(M2vObject::Fence(fence))
}

pub unsafe extern "C" fn shared_event_create(
    dev: *mut M2vDevice,
    initial_value: u64,
    event_fd: i32,
    out_current_value: *mut u64,
) -> u64 {
    let owned_fd = if event_fd >= 0 {
        // SAFETY: caller transfers ownership of `event_fd` from `0x205`/`0x206`.
        Some(unsafe { OwnedFd::from_raw_fd(event_fd) })
    } else {
        None
    };
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };

    if let Some(fd) = owned_fd {
        let Ok(timeline) = UnixTimeline::from_fd(fd) else {
            return 0;
        };
        let poll_fd = timeline.try_clone_fd().ok();
        let timeline_arc: Arc<dyn metal2vulkan_runtime::SharedEventTimeline> = Arc::new(timeline);
        let Ok(se_raw) = rt_dev.rt().shared_event_with_timeline(timeline_arc) else {
            return 0;
        };
        if let Some(pfd) = poll_fd
            && let Some(poller) = rt_dev
                .poller
                .get_or_init(|| crate::timeline::EventPoller::new().ok())
        {
            poller.watch(rt_dev.rt(), pfd, &se_raw);
        }
        let se = RtObj::new(se_raw);
        if initial_value > 0 {
            let _ = se.set_signaled_value(initial_value);
        }
        let cur = se.signaled_value();
        if !out_current_value.is_null() {
            // SAFETY: `out_current_value` is non-null.
            unsafe {
                *out_current_value = cur;
            }
        }
        box_handle(M2vObject::SharedEvent(se))
    } else {
        let Some(se) = rt_dev.new_shared_event() else {
            return 0;
        };
        if initial_value > 0 {
            let _ = se.set_signaled_value(initial_value);
        }
        if !out_current_value.is_null() {
            // SAFETY: `out_current_value` is non-null.
            unsafe {
                *out_current_value = se.signaled_value();
            }
        }
        box_handle(M2vObject::SharedEvent(se))
    }
}

pub unsafe extern "C" fn shared_event_signaled_value(
    _dev: *mut M2vDevice,
    se_handle: u64,
) -> u64 {
    let Some(M2vObject::SharedEvent(se)) = (unsafe { borrow_handle(se_handle) }) else {
        return 0;
    };
    se.signaled_value()
}

pub unsafe extern "C" fn shared_event_set_signaled_value(
    _dev: *mut M2vDevice,
    se_handle: u64,
    value: u64,
) {
    if let Some(M2vObject::SharedEvent(se)) = unsafe { borrow_handle(se_handle) } {
        let _ = se.set_signaled_value(value);
    }
}

pub unsafe extern "C" fn shared_event_wait(
    _dev: *mut M2vDevice,
    se_handle: u64,
    value: u64,
    timeout_ms: u64,
) -> i32 {
    let Some(M2vObject::SharedEvent(se)) = (unsafe { borrow_handle(se_handle) }) else {
        return 0;
    };
    i32::from(se.wait_until_signaled_value(value, timeout_ms))
}

pub unsafe extern "C" fn shared_event_notify(
    dev: *mut M2vDevice,
    se_handle: u64,
    value: u64,
    cookie: u64,
) {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return;
    };
    let Some(M2vObject::SharedEvent(se)) = (unsafe { borrow_handle(se_handle) }) else {
        return;
    };
    let cbq = Arc::clone(&dev.callbacks);
    // The runtime stores this closure on the event until its threshold is met.
    // Capture only the destination, so abandoned thresholds cannot form a cycle.
    se.notify_reached(value, move |reached| {
        cbq.push(M2vCallbackEvent {
            kind: M2V_CB_SHARED_EVENT,
            status: 0,
            cookie,
            value: reached,
            gpu_start_ns: 0,
            gpu_end_ns: 0,
        });
    });
}

#[cfg(test)]
mod event_tests;
#[cfg(test)]
mod heap_tests;
