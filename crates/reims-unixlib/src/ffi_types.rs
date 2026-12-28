// SPDX-License-Identifier: MIT
//! Flat C ABI struct definitions shared with `include/m2v_unix_ffi.h` and Linux kernel ioctls.

#![allow(missing_docs)]

use std::ffi::c_char;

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
    RgfxRenderPassColorAttachment, RgfxRenderPassDesc, RgfxRenderPassSamplePositions,
    RgfxRenderPassVisibility,
};
use reims_vgpu_graphics::wire::{
    RgfxArgumentDescriptor, RgfxColorAttachmentDesc, RgfxDeviceInfo, RgfxFunctionConstant,
    RgfxFunctionPointerState, RgfxIcbCreate, RgfxMeshPipelineReflection, RgfxPipelineReflection,
    RgfxRenderPipelinePrivateState, RgfxStencilDescriptor, RgfxSurfaceFacts,
    RgfxTextureDescriptor, RgfxTextureView, RgfxVertexAttribute, RgfxVertexBufferLayout,
};

use crate::commands::{M2vBlitEnc, M2vCmdBuf, M2vComputeEnc, M2vRenderEnc};
use crate::device::M2vDevice;

pub const M2V_ABI_VERSION: u32 = 4;

pub const M2V_CB_SCHEDULED: u32 = 1;
pub const M2V_CB_COMPLETED: u32 = 2;
pub const M2V_CB_SHARED_EVENT: u32 = 3;
pub const M2V_CB_DEALLOCATOR: u32 = 4;

pub const M2V_STAGE_VERTEX: u32 = 0;
pub const M2V_STAGE_FRAGMENT: u32 = 1;
pub const M2V_STAGE_TILE: u32 = 2;
pub const M2V_STAGE_OBJECT: u32 = 3;
pub const M2V_STAGE_MESH: u32 = 4;

/* Kernel ioctl constants from linux/include/uapi/linux/{macho_reims.h,macho_unixlib.h} */
pub const MACHO_REIMS_EVENT_SIGNAL: libc::c_ulong = 0x4008_520a;
pub const MACHO_REIMS_PUBLISH_DIRECT: libc::c_ulong = 0x40a0_520f;
pub const MACHO_REIMS_EVENT_WAIT: libc::c_ulong = 0x4010_5210;
pub const MACHO_REIMS_SURFACE_SYNC_IOCTL: libc::c_ulong = 0x4008_5211;
pub const MACHO_REIMS_SURFACE_SYNC_BATCH: libc::c_ulong = 0xc010_5212;
pub const DARWIN_UNIXLIB_SET_ROOT: libc::c_ulong = 0x4108_5500;

pub const MACHO_REIMS_SURFACE_SYNC_BEFORE_READ: u32 = 0;
pub const MACHO_REIMS_SURFACE_SYNC_AFTER_WRITE: u32 = 1;
pub const MACHO_REIMS_SURFACE_SYNC_BEGIN_WRITE: u32 = 3;
pub const MACHO_REIMS_SURFACE_SYNC_FINISH_WRITE: u32 = 4;
pub const MACHO_REIMS_SURFACE_SYNC_CANCEL_WRITE: u32 = 5;
pub const MACHO_REIMS_SURFACE_SYNC_BEGIN_DEFERRED_WRITE: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MachoReimsEventWaitReq {
    pub target_value: u64,
    pub timeout_ms: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MachoReimsSurfaceSyncReq {
    pub surface_id: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MachoReimsSurfaceSyncBatch {
    pub entries_ptr: u64,
    pub count: u32,
    pub failed_index: u32,
}

const _: () = assert!(size_of::<MachoReimsSurfaceSyncBatch>() == 16);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MachoReimsDirectPublish {
    pub abi_version: u32,
    pub render_fd: i32,
    pub shared_memory: u64,
    pub dedicated_memory: u64,
    pub pci_vendor: u32,
    pub pci_device: u32,
    pub name: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DarwinUnixlibRootReq {
    pub abi_version: u32,
    pub flags: u32,
    pub path: [u8; 256],
}

const _: () = assert!(size_of::<MachoReimsEventWaitReq>() == 16);
const _: () = assert!(size_of::<MachoReimsSurfaceSyncReq>() == 8);
const _: () = assert!(size_of::<MachoReimsDirectPublish>() == 160);
const _: () = assert!(size_of::<DarwinUnixlibRootReq>() == 264);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct M2vCallbackEvent {
    pub kind: u32,
    pub status: u32,
    pub cookie: u64,
    pub value: u64,
    pub gpu_start_ns: u64,
    pub gpu_end_ns: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct M2vSamplerParams {
    pub min_filter: u32,
    pub mag_filter: u32,
    pub mip_filter: u32,
    pub s_address_mode: u32,
    pub t_address_mode: u32,
    pub r_address_mode: u32,
    pub border_color: u32,
    pub compare_function: u32,
    pub max_anisotropy: u32,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub flags: u32,
    pub reduction_mode: u32,
    pub lod_bias: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct M2vFunctionRef {
    pub library: u64,
    pub entry_point: *const c_char,
    pub constants: *const RgfxFunctionConstant,
    pub constant_count: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct M2vLinkedFunctionRef {
    pub function: M2vFunctionRef,
    pub list: u32,
    pub options: u32,
    pub group: *const c_char,
    pub specialized_name: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct M2vPipelineLibraryRef {
    pub library: u64,
    pub install_name: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2vRenderPipelineParams {
    pub vertex: M2vFunctionRef,
    pub fragment: M2vFunctionRef,
    pub label: *const c_char,
    pub raster_sample_count: u32,
    pub color_attachment_count: u32,
    pub colors: [RgfxColorAttachmentDesc; 8],
    pub depth_pixel_format: u32,
    pub stencil_pixel_format: u32,
    pub vertex_layouts: *const RgfxVertexBufferLayout,
    pub vertex_layout_count: u32,
    pub reserved0: u32,
    pub vertex_attributes: *const RgfxVertexAttribute,
    pub vertex_attribute_count: u32,
    pub flags: u32,
    pub input_primitive_topology: u32,
    pub max_vertex_amplification_count: u32,
    pub vertex_linked: *const M2vLinkedFunctionRef,
    pub vertex_linked_count: u32,
    pub reserved1: u32,
    pub fragment_linked: *const M2vLinkedFunctionRef,
    pub fragment_linked_count: u32,
    pub reserved2: u32,
    pub private_state: *const RgfxRenderPipelinePrivateState,
    pub tessellation_partition_mode: u32,
    pub max_tessellation_factor: u32,
    pub tessellation_factor_format: u32,
    pub tessellation_control_point_index_type: u32,
    pub tessellation_factor_step_function: u32,
    pub tessellation_output_winding_order: u32,
    pub max_vertex_call_stack_depth: u32,
    pub max_fragment_call_stack_depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2vMeshRenderPipelineParams {
    pub object: M2vFunctionRef,
    pub mesh: M2vFunctionRef,
    pub fragment: M2vFunctionRef,
    pub label: *const c_char,
    pub raster_sample_count: u32,
    pub color_attachment_count: u32,
    pub colors: [RgfxColorAttachmentDesc; 8],
    pub depth_pixel_format: u32,
    pub stencil_pixel_format: u32,
    pub flags: u32,
    pub max_total_threads_per_object_threadgroup: u32,
    pub max_total_threads_per_mesh_threadgroup: u32,
    pub max_total_threadgroups_per_mesh_grid: u32,
    pub payload_memory_length: u32,
    pub max_vertex_amplification_count: u32,
    pub required_threads_per_object_threadgroup: [u32; 3],
    pub required_threads_per_mesh_threadgroup: [u32; 3],
    pub object_linked: *const M2vLinkedFunctionRef,
    pub object_linked_count: u32,
    pub reserved0: u32,
    pub mesh_linked: *const M2vLinkedFunctionRef,
    pub mesh_linked_count: u32,
    pub reserved1: u32,
    pub fragment_linked: *const M2vLinkedFunctionRef,
    pub fragment_linked_count: u32,
    pub reserved2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2vComputePipelineParams {
    pub function: M2vFunctionRef,
    pub flags: u32,
    pub max_total_threads_per_threadgroup: u32,
    pub max_call_stack_depth: u32,
    pub reserved0: u32,
    pub stage_input_layouts: *const RgfxVertexBufferLayout,
    pub stage_input_layout_count: u32,
    pub reserved1: u32,
    pub stage_input_attributes: *const RgfxVertexAttribute,
    pub stage_input_attribute_count: u32,
    pub stage_input_index_type: u32,
    pub stage_input_index_buffer_index: u32,
    pub reserved2: u32,
    pub linked: *const M2vLinkedFunctionRef,
    pub linked_count: u32,
    pub reserved3: u32,
    pub libraries: *const M2vPipelineLibraryRef,
    pub library_count: u32,
    pub reserved4: u32,
}

/// One vertex buffer binding and its following non-indexed draw.
#[repr(C)]
pub struct M2vVertexDraw {
    pub buffer: u64,
    pub offset: u64,
    pub index: u64,
    pub primitive_type: u64,
    pub vertex_start: u64,
    pub vertex_count: u64,
}

#[repr(C)]
pub struct M2vApi {
    pub abi_version: u32,

    pub query_device_caps: unsafe extern "C" fn(out_info: *mut RgfxDeviceInfo) -> i32,
    pub device_create: unsafe extern "C" fn(sync_fd: i32) -> *mut M2vDevice,
    pub device_destroy: unsafe extern "C" fn(dev: *mut M2vDevice),
    pub device_is_venus: unsafe extern "C" fn(dev: *mut M2vDevice) -> i32,
    pub device_has_unified_memory: unsafe extern "C" fn(dev: *mut M2vDevice) -> i32,
    pub device_wait_callbacks: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        out_events: *mut M2vCallbackEvent,
        max_events: u32,
        timeout_ms: i32,
    ) -> i32,
    pub device_shutdown_callbacks: unsafe extern "C" fn(dev: *mut M2vDevice),
    pub object_destroy: unsafe extern "C" fn(dev: *mut M2vDevice, handle: u64),

    pub heap_texture_size_and_align: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        desc: *const RgfxTextureDescriptor,
        out_size: *mut u64,
        out_align: *mut u64,
    ) -> i32,
    pub argument_layout_descriptors: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        descs: *const RgfxArgumentDescriptor,
        count: u32,
        out_buf: *mut libc::c_void,
        buf_cap: u64,
        out_needed: *mut u64,
    ) -> u32,
    pub argument_layout_function: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        lib_handle: u64,
        entry_point: *const c_char,
        constants: *const RgfxFunctionConstant,
        constant_count: u32,
        buffer_index: u32,
        out_buf: *mut libc::c_void,
        buf_cap: u64,
        out_needed: *mut u64,
    ) -> u32,

    pub queue_create: unsafe extern "C" fn(dev: *mut M2vDevice, flags: u32) -> u64,

    pub heap_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        size_bytes: u64,
        options: u32,
        heap_type: i32,
        out_gpu_addr: *mut u64,
        out_contents: *mut *mut libc::c_void,
        out_size: *mut u64,
    ) -> u64,
    pub heap_create_nocopy: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        ptr: *mut libc::c_void,
        size_bytes: u64,
        options: u32,
        heap_type: i32,
        dealloc_cookie: u64,
        out_gpu_addr: *mut u64,
    ) -> u64,
    pub heap_set_purgeable:
        unsafe extern "C" fn(dev: *mut M2vDevice, heap_handle: u64, state: u64) -> u64,

    pub buffer_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        length: u64,
        options: u32,
        out_gpu_addr: *mut u64,
        out_contents: *mut *mut libc::c_void,
    ) -> u64,
    pub buffer_create_nocopy: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        ptr: *mut libc::c_void,
        length: u64,
        options: u32,
        zero_from: u64,
        dealloc_cookie: u64,
        out_gpu_addr: *mut u64,
    ) -> u64,
    pub buffer_create_in_heap: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        heap_handle: u64,
        offset: u64,
        length: u64,
        options: u32,
        out_gpu_addr: *mut u64,
        out_contents: *mut *mut libc::c_void,
    ) -> u64,
    pub buffer_did_modify_range:
        unsafe extern "C" fn(dev: *mut M2vDevice, buf_handle: u64, location: u64, length: u64),
    pub buffer_note_escaped: unsafe extern "C" fn(dev: *mut M2vDevice, buf_handle: u64),
    pub buffer_set_purgeable:
        unsafe extern "C" fn(dev: *mut M2vDevice, buf_handle: u64, state: u64) -> u64,

    pub texture_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        desc: *const RgfxTextureDescriptor,
        heap_handle: u64,
        heap_offset: u64,
        out_resource_id: *mut u64,
    ) -> u64,
    pub texture_create_managed: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        desc: *const RgfxTextureDescriptor,
        cpu_buf_handle: u64,
        bytes_per_block: u32,
        block_width: u32,
        block_height: u32,
        flags: u32,
        out_resource_id: *mut u64,
    ) -> u64,
    pub texture_replace_region_managed: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        tex_handle: u64,
        level: u32,
        slice: u32,
        origin: *const u32,
        size: *const u32,
    ),
    pub texture_replace_region_bytes: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        tex_handle: u64,
        level: u32,
        slice: u32,
        origin: *const u32,
        size: *const u32,
        bytes: *const libc::c_void,
        bytes_per_row: u64,
        bytes_per_image: u64,
    ) -> i32,
    pub texture_get_bytes: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        tex_handle: u64,
        level: u32,
        slice: u32,
        origin: *const u32,
        size: *const u32,
        out_bytes: *mut libc::c_void,
        bytes_per_row: u64,
        bytes_per_image: u64,
    ) -> i32,
    pub texture_create_view: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        view: *const RgfxTextureView,
        out_resource_id: *mut u64,
    ) -> u64,
    pub texture_create_from_buffer: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        buf_handle: u64,
        offset: u64,
        bytes_per_row: u64,
        bytes_per_image: u64,
        is_linear_spi: i32,
        desc: *const RgfxTextureDescriptor,
        out_resource_id: *mut u64,
    ) -> u64,
    pub texture_create_iosurface: unsafe extern "C" fn(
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
    ) -> u64,
    pub texture_did_modify_data: unsafe extern "C" fn(dev: *mut M2vDevice, tex_handle: u64),
    pub texture_set_purgeable:
        unsafe extern "C" fn(dev: *mut M2vDevice, tex_handle: u64, state: u64) -> u64,
    pub evict_iosurface_cache: unsafe extern "C" fn(dev: *mut M2vDevice, surface_id: u32),

    pub sampler_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        params: *const M2vSamplerParams,
        out_resource_id: *mut u64,
    ) -> u64,
    pub depth_stencil_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        depth_compare: u32,
        depth_write_enabled: i32,
        front: *const RgfxStencilDescriptor,
        back: *const RgfxStencilDescriptor,
    ) -> u64,
    pub library_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        bytes: *const libc::c_void,
        byte_len: u64,
        key32: *const u8,
        out_status: *mut u32,
    ) -> u64,
    pub library_lookup:
        unsafe extern "C" fn(dev: *mut M2vDevice, key32: *const u8, slice_size: u64) -> u64,
    pub render_pipeline_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        params: *const M2vRenderPipelineParams,
        out_refl: *mut RgfxPipelineReflection,
    ) -> u64,
    pub mesh_render_pipeline_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        params: *const M2vMeshRenderPipelineParams,
        out_refl: *mut RgfxPipelineReflection,
        out_mesh: *mut RgfxMeshPipelineReflection,
    ) -> u64,
    pub compute_pipeline_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        params: *const M2vComputePipelineParams,
        out_refl: *mut RgfxPipelineReflection,
    ) -> u64,
    pub function_handle_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        pipeline_handle: u64,
        func: *const M2vLinkedFunctionRef,
        out_status: *mut u32,
    ) -> u64,
    pub function_table_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        pipeline_handle: u64,
        count: u64,
        out_state: *mut RgfxFunctionPointerState,
    ) -> u64,
    pub function_table_set: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        table_handle: u64,
        first: u64,
        handles: *const u64,
        count: u64,
    ) -> i32,
    pub icb_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        desc: *const RgfxIcbCreate,
        out_resource_id: *mut u64,
    ) -> u64,

    pub event_create: unsafe extern "C" fn(dev: *mut M2vDevice) -> u64,
    pub fence_create: unsafe extern "C" fn(dev: *mut M2vDevice) -> u64,
    pub shared_event_create: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        initial_value: u64,
        event_fd: i32,
        out_current_value: *mut u64,
    ) -> u64,
    pub shared_event_signaled_value:
        unsafe extern "C" fn(dev: *mut M2vDevice, se_handle: u64) -> u64,
    pub shared_event_set_signaled_value:
        unsafe extern "C" fn(dev: *mut M2vDevice, se_handle: u64, value: u64),
    pub shared_event_wait: unsafe extern "C" fn(
        dev: *mut M2vDevice,
        se_handle: u64,
        value: u64,
        timeout_ms: u64,
    ) -> i32,
    pub shared_event_notify:
        unsafe extern "C" fn(dev: *mut M2vDevice, se_handle: u64, value: u64, cookie: u64),

    pub cmdbuf_create: unsafe extern "C" fn(dev: *mut M2vDevice, queue_handle: u64) -> *mut M2vCmdBuf,
    pub cmdbuf_destroy: unsafe extern "C" fn(cb: *mut M2vCmdBuf),
    pub cmdbuf_signal_event: unsafe extern "C" fn(cb: *mut M2vCmdBuf, event_handle: u64, value: u64),
    pub cmdbuf_wait_event: unsafe extern "C" fn(cb: *mut M2vCmdBuf, event_handle: u64, value: u64),
    pub cmdbuf_add_scheduled_cookie: unsafe extern "C" fn(cb: *mut M2vCmdBuf, cookie: u64),
    pub cmdbuf_add_completed_cookie: unsafe extern "C" fn(cb: *mut M2vCmdBuf, cookie: u64),
    pub cmdbuf_note_surface_write: unsafe extern "C" fn(cb: *mut M2vCmdBuf, surface_id: u32),
    pub cmdbuf_commit: unsafe extern "C" fn(cb: *mut M2vCmdBuf) -> i32,
    pub cmdbuf_wait_scheduled: unsafe extern "C" fn(cb: *mut M2vCmdBuf),
    pub cmdbuf_wait_completed: unsafe extern "C" fn(
        cb: *mut M2vCmdBuf,
        out_status: *mut u32,
        out_err_code: *mut u64,
        out_gpu_start_ns: *mut u64,
        out_gpu_end_ns: *mut u64,
    ),
    pub cmdbuf_status: unsafe extern "C" fn(
        cb: *mut M2vCmdBuf,
        out_err_code: *mut u64,
        out_gpu_start_ns: *mut u64,
        out_gpu_end_ns: *mut u64,
    ) -> u32,

    pub cmdbuf_begin_render: unsafe extern "C" fn(
        cb: *mut M2vCmdBuf,
        desc: *const RgfxRenderPassDesc,
        colors: *const RgfxRenderPassColorAttachment,
        color_count: u32,
        positions: *const RgfxRenderPassSamplePositions,
        visibility: *const RgfxRenderPassVisibility,
    ) -> *mut M2vRenderEnc,
    pub cmdbuf_end_render: unsafe extern "C" fn(enc: *mut M2vRenderEnc),
    pub cmdbuf_begin_compute: unsafe extern "C" fn(
        cb: *mut M2vCmdBuf,
        has_dispatch_type: i32,
        dispatch_type: u32,
    ) -> *mut M2vComputeEnc,
    pub cmdbuf_end_compute: unsafe extern "C" fn(enc: *mut M2vComputeEnc),
    pub cmdbuf_begin_blit: unsafe extern "C" fn(cb: *mut M2vCmdBuf) -> *mut M2vBlitEnc,
    pub cmdbuf_end_blit: unsafe extern "C" fn(enc: *mut M2vBlitEnc),

    /* Render encoder ops */
    pub render_set_pipeline: unsafe extern "C" fn(enc: *mut M2vRenderEnc, pipeline: u64),
    pub render_set_vertex_buffer:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, buffer: u64, offset: u64, index: u64),
    pub render_set_fragment_buffer:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, buffer: u64, offset: u64, index: u64),
    pub render_set_fragment_texture:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, texture: u64, index: u64),
    pub render_set_viewport: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        ox: f64,
        oy: f64,
        w: f64,
        h: f64,
        znear: f64,
        zfar: f64,
    ),
    pub render_set_scissor_rect:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, x: u64, y: u64, w: u64, h: u64),
    pub render_draw_primitives:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, prim_type: u64, vstart: u64, vcount: u64),
    pub render_draw_indexed_primitives: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        prim_type: u64,
        icount: u64,
        itype: u64,
        ibuf: u64,
        ioffset: u64,
    ),
    pub render_draw_primitives_instances: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        prim_type: u64,
        vstart: u64,
        vcount: u64,
        instances: u64,
    ),
    pub render_draw_primitives_base: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        prim_type: u64,
        vstart: u64,
        vcount: u64,
        instances: u64,
        base_inst: u64,
    ),
    pub render_draw_primitives_indirect:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, prim_type: u64, ind_buf: u64, ind_offset: u64),
    pub render_draw_indexed_primitives_instances: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        prim_type: u64,
        icount: u64,
        itype: u64,
        ibuf: u64,
        ioffset: u64,
        instances: u64,
    ),
    pub render_draw_indexed_primitives_base: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        prim_type: u64,
        icount: u64,
        itype: u64,
        ibuf: u64,
        ioffset: u64,
        instances: u64,
        base_vertex: i64,
        base_inst: u64,
    ),
    pub render_draw_indexed_primitives_indirect: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        prim_type: u64,
        itype: u64,
        ibuf: u64,
        ioffset: u64,
        ind_buf: u64,
        ind_offset: u64,
    ),
    pub render_draw_patches: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        cp_count: u64,
        pstart: u64,
        pcount: u64,
        pidx_buf: u64,
        pidx_off: u64,
        instances: u64,
        base_inst: u64,
    ),
    pub render_draw_patches_indirect: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        cp_count: u64,
        pidx_buf: u64,
        pidx_off: u64,
        ind_buf: u64,
        ind_off: u64,
    ),
    pub render_draw_indexed_patches: unsafe extern "C" fn(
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
    ),
    pub render_draw_indexed_patches_indirect: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        cp_count: u64,
        pidx_buf: u64,
        pidx_off: u64,
        cpidx_buf: u64,
        cpidx_off: u64,
        ind_buf: u64,
        ind_off: u64,
    ),
    pub render_dispatch_threads_per_tile:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, w: u64, h: u64, d: u64),
    pub render_dispatch_threads_per_tile_in_region: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        w: u64,
        h: u64,
        d: u64,
        ox: u64,
        oy: u64,
        oz: u64,
        rw: u64,
        rh: u64,
        rd: u64,
    ),
    pub render_dispatch_threads_per_tile_in_region_index: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        w: u64,
        h: u64,
        d: u64,
        ox: u64,
        oy: u64,
        oz: u64,
        rw: u64,
        rh: u64,
        rd: u64,
        rt_index: u32,
    ),
    pub render_execute_commands_in_buffer:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, icb: u64, loc: u64, len: u64),
    pub render_execute_commands_indirect:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, icb: u64, ind_buf: u64, ind_off: u64),
    pub render_memory_barrier_scope:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, scope: u64, after: u64, before: u64),
    pub render_update_fence:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, fence: u64, stages: u64),
    pub render_wait_for_fence:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, fence: u64, stages: u64),
    pub render_set_cull_mode: unsafe extern "C" fn(enc: *mut M2vRenderEnc, mode: u64),
    pub render_set_front_facing_winding: unsafe extern "C" fn(enc: *mut M2vRenderEnc, winding: u64),
    pub render_set_triangle_fill_mode: unsafe extern "C" fn(enc: *mut M2vRenderEnc, mode: u64),
    pub render_set_depth_clip_mode: unsafe extern "C" fn(enc: *mut M2vRenderEnc, mode: u64),
    pub render_set_provoking_vertex_mode: unsafe extern "C" fn(enc: *mut M2vRenderEnc, mode: u64),
    pub render_set_depth_store_action: unsafe extern "C" fn(enc: *mut M2vRenderEnc, action: u64),
    pub render_set_stencil_store_action: unsafe extern "C" fn(enc: *mut M2vRenderEnc, action: u64),
    pub render_set_stencil_store_action_options:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, opts: u64),
    pub render_set_depth_store_action_options:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, opts: u64),
    pub render_set_color_store_action:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, action: u64, index: u64),
    pub render_set_color_store_action_options:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, opts: u64, index: u64),
    pub render_set_visibility_result_mode:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, mode: u64, offset: u64),
    pub render_set_vertex_amplification_mode:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, mode: u64, value: u64),
    pub render_set_vertex_buffer_offset:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, offset: u64, index: u64),
    pub render_set_fragment_buffer_offset:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, offset: u64, index: u64),
    pub render_set_tile_buffer_offset:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, offset: u64, index: u64),
    pub render_set_vertex_buffer_offset_stride:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, offset: u64, stride: u64, index: u64),
    pub render_set_threadgroup_memory_length:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, length: u64, offset: u64, index: u64),
    pub render_set_alpha_test_ref: unsafe extern "C" fn(enc: *mut M2vRenderEnc, ref_val: f32),
    pub render_set_line_width: unsafe extern "C" fn(enc: *mut M2vRenderEnc, width: f32),
    pub render_set_point_size: unsafe extern "C" fn(enc: *mut M2vRenderEnc, size: f32),
    pub render_set_tessellation_scale: unsafe extern "C" fn(enc: *mut M2vRenderEnc, scale: f32),
    pub render_set_blend_color:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, r: f32, g: f32, b: f32, a: f32),
    pub render_set_depth_bias:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, bias: f32, slope: f32, clamp: f32),
    pub render_set_viewport_transform_enabled:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, enabled: i32),
    pub render_set_primitive_restart_enabled:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, index: u64, enabled: i32),
    pub render_set_stencil_reference_values:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, front: u32, back: u32),
    pub render_set_depth_cleared: unsafe extern "C" fn(enc: *mut M2vRenderEnc),
    pub render_set_stencil_cleared: unsafe extern "C" fn(enc: *mut M2vRenderEnc),
    pub render_set_depth_stencil_state: unsafe extern "C" fn(enc: *mut M2vRenderEnc, state: u64),
    pub render_set_color_resolve_texture: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        tex: u64,
        slice: u64,
        dp: u64,
        level: u64,
        index: u64,
        y_invert: u32,
    ),
    pub render_set_depth_resolve_texture: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        tex: u64,
        slice: u64,
        dp: u64,
        level: u64,
        y_invert: u32,
    ),
    pub render_set_stencil_resolve_texture: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        tex: u64,
        slice: u64,
        dp: u64,
        level: u64,
        y_invert: u32,
    ),
    pub render_set_tessellation_factor_buffer:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, buf: u64, off: u64, stride: u64),
    pub render_set_buffers: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        stage: u32,
        loc: u64,
        bindings: *const RgfxBufferBinding,
        count: u32,
    ),
    pub render_set_vertex_buffers_strides: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        loc: u64,
        bindings: *const RgfxBufferStrideBinding,
        count: u32,
    ),
    pub render_set_textures: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        stage: u32,
        loc: u64,
        textures: *const RgfxTextureBinding,
        count: u32,
    ),
    pub render_set_samplers: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        stage: u32,
        loc: u64,
        samplers: *const RgfxSamplerBinding,
        count: u32,
    ),
    pub render_set_samplers_lod: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        stage: u32,
        loc: u64,
        samplers: *const RgfxSamplerLodBinding,
        count: u32,
    ),
    pub render_set_object_buffer_offset:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, offset: u64, index: u64),
    pub render_set_mesh_buffer_offset:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, offset: u64, index: u64),
    pub render_set_object_threadgroup_memory_length:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, length: u64, index: u64),
    pub render_draw_mesh_threadgroups: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        groups: *const u64,
        obj_threads: *const u64,
        mesh_threads: *const u64,
    ),
    pub render_draw_mesh_threads: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        threads: *const u64,
        obj_threads: *const u64,
        mesh_threads: *const u64,
    ),
    pub render_draw_mesh_threadgroups_indirect: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        ind_buf: u64,
        ind_off: u64,
        obj_threads: *const u64,
        mesh_threads: *const u64,
    ),
    pub render_set_scissor_rects: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        rects: *const RgfxScissorRectElem,
        count: u32,
    ),
    pub render_set_viewports: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        viewports: *const RgfxViewportElem,
        count: u32,
    ),
    pub render_set_vertex_amplification_count: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        mappings: *const RgfxViewMapping,
        count: u32,
    ),
    pub render_use_heaps: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        heaps: *const RgfxHeapBinding,
        count: u32,
        has_stages: i32,
        stages: u64,
    ),
    pub render_use_resources: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        resources: *const RgfxResourceBinding,
        count: u32,
        usage: u64,
        has_stages: i32,
        stages: u64,
    ),

    /* Compute encoder ops */
    pub compute_set_pipeline: unsafe extern "C" fn(enc: *mut M2vComputeEnc, pipeline: u64),
    pub compute_set_buffer_offset:
        unsafe extern "C" fn(enc: *mut M2vComputeEnc, offset: u64, index: u64),
    pub compute_set_buffer_offset_stride:
        unsafe extern "C" fn(enc: *mut M2vComputeEnc, offset: u64, stride: u64, index: u64),
    pub compute_set_buffers: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        loc: u64,
        bindings: *const RgfxComputeBufferBinding,
        count: u32,
    ),
    pub compute_set_buffers_strides: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        loc: u64,
        bindings: *const RgfxComputeBufferStrideBinding,
        count: u32,
    ),
    pub compute_set_texture:
        unsafe extern "C" fn(enc: *mut M2vComputeEnc, texture: u64, index: u64),
    pub compute_set_textures: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        loc: u64,
        textures: *const RgfxComputeTextureBinding,
        count: u32,
    ),
    pub compute_set_samplers: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        loc: u64,
        samplers: *const RgfxComputeSamplerBinding,
        count: u32,
    ),
    pub compute_set_samplers_lod: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        loc: u64,
        samplers: *const RgfxComputeSamplerLodBinding,
        count: u32,
    ),
    pub compute_set_visible_function_table:
        unsafe extern "C" fn(enc: *mut M2vComputeEnc, table: u64, index: u64),
    pub compute_set_visible_function_tables: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        loc: u64,
        tables: *const RgfxComputeVisibleFunctionTableBinding,
        count: u32,
    ),
    pub compute_set_threadgroup_memory_length:
        unsafe extern "C" fn(enc: *mut M2vComputeEnc, length: u64, index: u64),
    pub compute_set_stage_in_region: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        ox: u64,
        oy: u64,
        oz: u64,
        w: u64,
        h: u64,
        d: u64,
    ),
    pub compute_set_stage_in_region_indirect:
        unsafe extern "C" fn(enc: *mut M2vComputeEnc, ind_buf: u64, ind_off: u64),
    pub compute_set_imageblock_width:
        unsafe extern "C" fn(enc: *mut M2vComputeEnc, w: u64, h: u64),
    pub compute_dispatch_threadgroups: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        gw: u64,
        gh: u64,
        gd: u64,
        tw: u64,
        th: u64,
        td: u64,
    ),
    pub compute_dispatch_threadgroups_indirect: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        ind_buf: u64,
        ind_off: u64,
        tw: u64,
        th: u64,
        td: u64,
    ),
    pub compute_dispatch_threads: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        gw: u64,
        gh: u64,
        gd: u64,
        tw: u64,
        th: u64,
        td: u64,
    ),
    pub compute_dispatch_threads_indirect:
        unsafe extern "C" fn(enc: *mut M2vComputeEnc, ind_buf: u64, ind_off: u64),
    pub compute_use_resources: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        resources: *const RgfxComputeResourceRef,
        count: u32,
        usage: u64,
    ),
    pub compute_use_heaps: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        heaps: *const RgfxComputeHeapBinding,
        count: u32,
    ),
    pub compute_memory_barrier_resources: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        resources: *const RgfxComputeResourceRef,
        count: u32,
    ),
    pub compute_memory_barrier_scope: unsafe extern "C" fn(enc: *mut M2vComputeEnc, scope: u64),
    pub compute_update_fence: unsafe extern "C" fn(enc: *mut M2vComputeEnc, fence: u64),
    pub compute_wait_for_fence: unsafe extern "C" fn(enc: *mut M2vComputeEnc, fence: u64),
    pub compute_execute_commands_indirect:
        unsafe extern "C" fn(enc: *mut M2vComputeEnc, icb: u64, ind_buf: u64, ind_off: u64),
    pub compute_execute_commands_in_buffer:
        unsafe extern "C" fn(enc: *mut M2vComputeEnc, icb: u64, loc: u64, len: u64),
    pub compute_encode_start_if: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        buf: u64,
        off: u64,
        cmp: u64,
        ref_val: u32,
    ),
    pub compute_encode_start_while: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        buf: u64,
        off: u64,
        cmp: u64,
        ref_val: u32,
    ),
    pub compute_encode_start_else: unsafe extern "C" fn(enc: *mut M2vComputeEnc),
    pub compute_encode_start_do_while: unsafe extern "C" fn(enc: *mut M2vComputeEnc),
    pub compute_compressed_texture_flush: unsafe extern "C" fn(enc: *mut M2vComputeEnc),

    /* Blit encoder ops */
    pub blit_copy_buffer_to_buffer: unsafe extern "C" fn(
        enc: *mut M2vBlitEnc,
        src_buf: u64,
        dst_buf: u64,
        src_off: u64,
        dst_off: u64,
        size: u64,
    ),
    pub blit_copy_buffer_to_texture: unsafe extern "C" fn(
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
    ),
    pub blit_copy_texture_to_buffer: unsafe extern "C" fn(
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
    ),
    pub blit_copy_texture_region: unsafe extern "C" fn(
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
    ),
    pub blit_copy_texture_slices: unsafe extern "C" fn(
        enc: *mut M2vBlitEnc,
        src_tex: u64,
        dst_tex: u64,
        src_slice: u64,
        src_level: u64,
        dst_slice: u64,
        dst_level: u64,
        slice_count: u64,
        level_count: u64,
    ),
    pub blit_copy_icb: unsafe extern "C" fn(
        enc: *mut M2vBlitEnc,
        src_icb: u64,
        dst_icb: u64,
        loc: u64,
        len: u64,
        dst_idx: u64,
    ),
    pub blit_fill_buffer:
        unsafe extern "C" fn(enc: *mut M2vBlitEnc, buf: u64, loc: u64, len: u64, val: u8),
    pub blit_fill_buffer_pattern4:
        unsafe extern "C" fn(enc: *mut M2vBlitEnc, buf: u64, loc: u64, len: u64, pattern: u32),
    pub blit_fill_texture: unsafe extern "C" fn(
        enc: *mut M2vBlitEnc,
        tex: u64,
        level: u64,
        slice: u64,
        ox: u64,
        oy: u64,
        oz: u64,
        sw: u64,
        sh: u64,
        sd: u64,
        bytes: *const libc::c_void,
        length: u64,
    ),
    pub blit_fill_texture_color: unsafe extern "C" fn(
        enc: *mut M2vBlitEnc,
        tex: u64,
        level: u64,
        slice: u64,
        ox: u64,
        oy: u64,
        oz: u64,
        sw: u64,
        sh: u64,
        sd: u64,
        r: f64,
        g: f64,
        b: f64,
        a: f64,
        pixel_format: u64,
    ),
    pub blit_generate_mipmaps: unsafe extern "C" fn(enc: *mut M2vBlitEnc, tex: u64),
    pub blit_invalidate_compressed_texture: unsafe extern "C" fn(
        enc: *mut M2vBlitEnc,
        tex: u64,
        has_slice: i32,
        slice: u64,
        level: u64,
    ),
    pub blit_optimize_for_cpu: unsafe extern "C" fn(
        enc: *mut M2vBlitEnc,
        tex: u64,
        has_slice: i32,
        slice: u64,
        level: u64,
    ),
    pub blit_optimize_for_gpu: unsafe extern "C" fn(
        enc: *mut M2vBlitEnc,
        tex: u64,
        has_slice: i32,
        slice: u64,
        level: u64,
    ),
    pub blit_optimize_icb:
        unsafe extern "C" fn(enc: *mut M2vBlitEnc, icb: u64, loc: u64, len: u64),
    pub blit_reset_icb: unsafe extern "C" fn(enc: *mut M2vBlitEnc, icb: u64, loc: u64, len: u64),
    pub blit_synchronize_resource: unsafe extern "C" fn(enc: *mut M2vBlitEnc, resource: u64),
    pub blit_synchronize_texture:
        unsafe extern "C" fn(enc: *mut M2vBlitEnc, tex: u64, slice: u64, level: u64),
    pub blit_update_fence: unsafe extern "C" fn(enc: *mut M2vBlitEnc, fence: u64),
    pub blit_wait_for_fence: unsafe extern "C" fn(enc: *mut M2vBlitEnc, fence: u64),

    pub render_vertex_draws:
        unsafe extern "C" fn(enc: *mut M2vRenderEnc, draws: *const M2vVertexDraw, count: usize),

    pub render_set_fragment_bytes: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        bytes: *const libc::c_void,
        length: u64,
        index: u64,
    ),
    pub render_set_object_bytes: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        bytes: *const libc::c_void,
        length: u64,
        index: u64,
    ),
    pub render_set_mesh_bytes: unsafe extern "C" fn(
        enc: *mut M2vRenderEnc,
        bytes: *const libc::c_void,
        length: u64,
        index: u64,
    ),
    pub compute_set_bytes: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        bytes: *const libc::c_void,
        length: u64,
        index: u64,
    ),
    pub compute_set_bytes_stride: unsafe extern "C" fn(
        enc: *mut M2vComputeEnc,
        bytes: *const libc::c_void,
        length: u64,
        stride: u64,
        index: u64,
    ),
}
