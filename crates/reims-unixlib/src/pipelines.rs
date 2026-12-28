// SPDX-License-Identifier: MIT
//! FFI shader libraries, argument-buffer layouts, render/mesh/compute pipelines, function handles,
//! visible function tables, and indirect command buffers.

use std::ffi::{CStr, c_char};

use reims_vgpu_graphics::wire::{
    RGFX_ARGUMENT_ACCELERATION_STRUCTURE, RGFX_ARGUMENT_BUFFER, RGFX_ARGUMENT_COMPUTE_PIPELINE,
    RGFX_ARGUMENT_CONSTANT, RGFX_ARGUMENT_DEPTH_STENCIL, RGFX_ARGUMENT_INDIRECT_COMMAND_BUFFER,
    RGFX_ARGUMENT_INTERSECTION_FUNCTION_TABLE, RGFX_ARGUMENT_NO_LAYOUT,
    RGFX_ARGUMENT_RENDER_PIPELINE, RGFX_ARGUMENT_SAMPLER, RGFX_ARGUMENT_STRUCT,
    RGFX_ARGUMENT_TEXTURE, RGFX_ARGUMENT_VISIBLE_FUNCTION_TABLE,
    RGFX_COMPUTE_PIPELINE_OPENCL_MODE, RGFX_COMPUTE_PIPELINE_SUPPORT_ICB,
    RGFX_COMPUTE_PIPELINE_TG_MULTIPLE_OF_EXEC_WIDTH, RGFX_ICB_INHERIT_BLEND_COLOR,
    RGFX_ICB_INHERIT_BUFFERS, RGFX_ICB_INHERIT_CULL_MODE, RGFX_ICB_INHERIT_DEPTH_BIAS,
    RGFX_ICB_INHERIT_DEPTH_CLIP_MODE, RGFX_ICB_INHERIT_DEPTH_STENCIL_STATE,
    RGFX_ICB_INHERIT_DEPTH_TEST_BOUNDS, RGFX_ICB_INHERIT_FRONT_FACING_WINDING,
    RGFX_ICB_INHERIT_PIPELINE_STATE, RGFX_ICB_INHERIT_SCISSOR_RECTS,
    RGFX_ICB_INHERIT_STENCIL_REFERENCE_VALUES, RGFX_ICB_INHERIT_TRIANGLE_FILL_MODE,
    RGFX_ICB_INHERIT_VIEWPORTS, RGFX_ICB_SUPPORT_DYNAMIC_ATTRIBUTE_STRIDE,
    RGFX_ICB_SUPPORT_RAY_TRACING, RGFX_LINKED_BINARY_FUNCTIONS, RGFX_LINKED_FUNCTIONS,
    RGFX_LINKED_GROUP, RGFX_LINKED_PRIVATE_FUNCTIONS,
    RGFX_MESH_PIPELINE_MESH_TG_MULTIPLE_OF_EXEC_WIDTH,
    RGFX_MESH_PIPELINE_OBJECT_TG_MULTIPLE_OF_EXEC_WIDTH, RGFX_PIPELINE_KIND_COMPUTE,
    RGFX_PIPELINE_KIND_RENDER, RGFX_PIPELINE_OK, RGFX_PIPELINE_REFLECT_SUPPORT_ICB,
    RGFX_PIPELINE_REFLECT_THREADGROUP_MATCHES_TILE, RGFX_PIPELINE_REFUSED,
    RGFX_RENDER_PIPELINE_ALPHA_TO_COVERAGE, RGFX_RENDER_PIPELINE_ALPHA_TO_ONE,
    RGFX_RENDER_PIPELINE_PRIVATE_STATE, RGFX_RENDER_PIPELINE_RASTERIZATION_ENABLED,
    RGFX_RENDER_PIPELINE_SUPPORT_ICB, RGFX_RENDER_PIPELINE_TESSELLATION_FACTOR_SCALE,
    RGFX_STATUS_INVALID_ARGUMENT, RGFX_STATUS_NOT_FOUND, RGFX_STATUS_OK, RGFX_STATUS_REFUSED,
    RGFX_STATUS_TOO_SMALL, RgfxArgumentDescriptor, RgfxArgumentLayoutRecord,
    RgfxArgumentLayoutReply, RgfxArgumentMemberRecord, RgfxColorAttachmentDesc,
    RgfxFunctionConstant, RgfxFunctionPointerState, RgfxIcbCreate, RgfxMeshPipelineReflection,
    RgfxPipelineReflection, RgfxVertexAttribute, RgfxVertexBufferLayout,
};
use reims_vgpu_vulkan::RtPlatform;
use reims_vgpu_vulkan::core::platform::Handle as _;
use reims_vgpu_vulkan::core::platform::device::GpuDevice as _;
use reims_vgpu_vulkan::core::platform::function_table::VisibleFunctionTable as _;
use reims_vgpu_vulkan::core::platform::icb::IndirectCommandBuffer as _;
use reims_vgpu_vulkan::core::platform::resource::{
    ComputePipeline as _, FunctionConstant, Library as _, RenderPipeline as _,
};
use reims_vgpu_vulkan::core::platform::types::{ArgumentKind, ArgumentLayout, MtlSize, NsRange};
use reims_vgpu_vulkan::core::platform::values::{
    ArgumentDesc, AttributeDesc, BufferLayoutDesc, ColorAttachmentDesc, DynamicLibrariesDesc,
    FullComputePipelineDesc, FullMeshRenderPipelineDesc, FullRenderPipelineDesc, IcbDesc,
    LinkedFunctionsDesc, PrivateRenderDesc, StageInputDesc, TessellationDesc, VertexDesc,
};
use reims_vgpu_vulkan::core::raise::OnFault;
use reims_vgpu_vulkan::rt_platform::{RtFunction, RtFunctionHandle, RtLibrary, RtObj};
use zerocopy::IntoBytes;

use crate::device::{M2vDevice, M2vObject, borrow_handle, box_handle};
use crate::ffi_types::{
    M2vComputePipelineParams, M2vFunctionRef, M2vLinkedFunctionRef, M2vMeshRenderPipelineParams,
    M2vRenderPipelineParams,
};

#[inline]
unsafe fn cstr_opt<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: caller passes a NUL-terminated C string valid for the call.
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

unsafe fn convert_constants(
    ptr: *const RgfxFunctionConstant,
    count: u32,
) -> Option<Vec<FunctionConstant>> {
    if count == 0 {
        return Some(Vec::new());
    }
    if ptr.is_null() {
        return None;
    }
    // SAFETY: caller provides `count` `RgfxFunctionConstant` elements.
    let slice = unsafe { std::slice::from_raw_parts(ptr, count as usize) };
    let mut out = Vec::with_capacity(slice.len());
    for c in slice {
        out.push(FunctionConstant {
            index: c.index,
            data_type: c.data_type,
            value: c.value,
        });
    }
    Some(out)
}

unsafe fn resolve_function(fref: &M2vFunctionRef) -> Option<RtObj<RtFunction>> {
    if fref.library == 0 || fref.entry_point.is_null() {
        return None;
    }
    let Some(M2vObject::Library(lib)) = (unsafe { borrow_handle(fref.library) }) else {
        return None;
    };
    let name = unsafe { cstr_opt(fref.entry_point) }?;
    let constants = unsafe { convert_constants(fref.constants, fref.constant_count) }?;
    if constants.is_empty() {
        lib.new_function(OnFault::Return, name).ok().flatten()
    } else {
        lib.new_function_with_constants(OnFault::Return, name, &constants)
            .ok()
            .flatten()
    }
}

unsafe fn resolve_one_linked(lref: &M2vLinkedFunctionRef) -> Option<RtObj<RtFunction>> {
    let Some(M2vObject::Library(lib)) = (unsafe { borrow_handle(lref.function.library) }) else {
        return None;
    };
    let name = unsafe { cstr_opt(lref.function.entry_point) }?;
    let constants =
        unsafe { convert_constants(lref.function.constants, lref.function.constant_count) }?;
    let spec_name = unsafe { cstr_opt(lref.specialized_name) };
    if lref.options != 0 || spec_name.is_some() {
        lib.new_function_with_options(
            OnFault::Return,
            name,
            &constants,
            u64::from(lref.options),
            spec_name,
        )
        .ok()
        .flatten()
    } else if constants.is_empty() {
        lib.new_function(OnFault::Return, name).ok().flatten()
    } else {
        lib.new_function_with_constants(OnFault::Return, name, &constants)
            .ok()
            .flatten()
    }
}

unsafe fn resolve_linked_list(
    ptr: *const M2vLinkedFunctionRef,
    count: u32,
) -> Option<LinkedFunctionsDesc<RtPlatform>> {
    let mut desc = LinkedFunctionsDesc::default();
    if count == 0 {
        return Some(desc);
    }
    if ptr.is_null() {
        return None;
    }
    // SAFETY: caller provides `count` `M2vLinkedFunctionRef` records.
    let refs = unsafe { std::slice::from_raw_parts(ptr, count as usize) };
    for r in refs {
        let func = unsafe { resolve_one_linked(r) }?;
        match r.list {
            RGFX_LINKED_FUNCTIONS => desc.functions.push(func),
            RGFX_LINKED_PRIVATE_FUNCTIONS => desc.private_functions.push(func),
            RGFX_LINKED_BINARY_FUNCTIONS => desc.binary_functions.push(func),
            RGFX_LINKED_GROUP => {
                let gname = unsafe { cstr_opt(r.group) }?.to_owned();
                if let Some((_, list)) = desc.groups.iter_mut().find(|(n, _)| *n == gname) {
                    list.push(func);
                } else {
                    desc.groups.push((gname, vec![func]));
                }
            }
            _ => return None,
        }
    }
    desc.groups.sort_by(|a, b| a.0.cmp(&b.0));
    Some(desc)
}

fn convert_colors(
    colors: &[RgfxColorAttachmentDesc; 8],
    count: u32,
) -> Vec<(u64, ColorAttachmentDesc)> {
    let n = (count as usize).min(colors.len());
    let mut out = Vec::with_capacity(n);
    for (idx, c) in colors[..n].iter().enumerate() {
        out.push((
            idx as u64,
            ColorAttachmentDesc {
                pixel_format: u64::from(c.pixel_format),
                blending_enabled: c.blending_enabled != 0,
                source_rgb_blend_factor: u64::from(c.source_rgb_blend_factor),
                destination_rgb_blend_factor: u64::from(c.destination_rgb_blend_factor),
                rgb_blend_operation: u64::from(c.rgb_blend_operation),
                source_alpha_blend_factor: u64::from(c.source_alpha_blend_factor),
                destination_alpha_blend_factor: u64::from(c.destination_alpha_blend_factor),
                alpha_blend_operation: u64::from(c.alpha_blend_operation),
                write_mask: u64::from(c.write_mask),
            },
        ));
    }
    out
}

unsafe fn convert_layouts_attrs(
    layouts_ptr: *const RgfxVertexBufferLayout,
    layout_count: u32,
    attrs_ptr: *const RgfxVertexAttribute,
    attr_count: u32,
) -> Option<(Vec<BufferLayoutDesc>, Vec<AttributeDesc>)> {
    let mut layouts = Vec::with_capacity(layout_count as usize);
    if layout_count > 0 {
        if layouts_ptr.is_null() {
            return None;
        }
        // SAFETY: caller provides `layout_count` elements.
        let slice = unsafe { std::slice::from_raw_parts(layouts_ptr, layout_count as usize) };
        for l in slice {
            layouts.push(BufferLayoutDesc {
                buffer_index: u64::from(l.buffer_index),
                stride: u64::from(l.stride),
                step_function: u64::from(l.step_function),
                step_rate: u64::from(l.step_rate),
            });
        }
    }
    let mut attrs = Vec::with_capacity(attr_count as usize);
    if attr_count > 0 {
        if attrs_ptr.is_null() {
            return None;
        }
        // SAFETY: caller provides `attr_count` elements.
        let slice = unsafe { std::slice::from_raw_parts(attrs_ptr, attr_count as usize) };
        for a in slice {
            attrs.push(AttributeDesc {
                attribute_index: u64::from(a.attribute_index),
                format: u64::from(a.format),
                offset: u64::from(a.offset),
                buffer_index: u64::from(a.buffer_index),
            });
        }
    }
    Some((layouts, attrs))
}

/* --- Argument buffer layout flattening (identical record layout to RgfxArgumentLayoutReply) --- */

#[derive(Default)]
struct FlatArgLayout {
    layouts: Vec<RgfxArgumentLayoutRecord>,
    members: Vec<RgfxArgumentMemberRecord>,
}

fn arg_kind_wire(kind: ArgumentKind) -> u32 {
    match kind {
        ArgumentKind::Buffer => RGFX_ARGUMENT_BUFFER,
        ArgumentKind::Texture => RGFX_ARGUMENT_TEXTURE,
        ArgumentKind::Sampler => RGFX_ARGUMENT_SAMPLER,
        ArgumentKind::Constant => RGFX_ARGUMENT_CONSTANT,
        ArgumentKind::IndirectCommandBuffer => RGFX_ARGUMENT_INDIRECT_COMMAND_BUFFER,
        ArgumentKind::ComputePipelineState => RGFX_ARGUMENT_COMPUTE_PIPELINE,
        ArgumentKind::RenderPipelineState => RGFX_ARGUMENT_RENDER_PIPELINE,
        ArgumentKind::VisibleFunctionTable => RGFX_ARGUMENT_VISIBLE_FUNCTION_TABLE,
        ArgumentKind::IntersectionFunctionTable => RGFX_ARGUMENT_INTERSECTION_FUNCTION_TABLE,
        ArgumentKind::AccelerationStructure => RGFX_ARGUMENT_ACCELERATION_STRUCTURE,
        ArgumentKind::DepthStencilState => RGFX_ARGUMENT_DEPTH_STENCIL,
        ArgumentKind::Struct => RGFX_ARGUMENT_STRUCT,
    }
}

fn push_arg_layout(flat: &mut FlatArgLayout, layout: &ArgumentLayout) -> Option<u32> {
    let index = u32::try_from(flat.layouts.len()).ok()?;
    let first = flat.members.len();
    flat.layouts.push(RgfxArgumentLayoutRecord {
        encoded_length: layout.encoded_length,
        alignment: layout.alignment,
        first_member: u32::try_from(first).ok()?,
        member_count: u32::try_from(layout.members.len()).ok()?,
    });
    for m in &layout.members {
        flat.members.push(RgfxArgumentMemberRecord {
            id: m.id,
            count: m.count,
            ids_per_element: m.ids_per_element,
            kind: arg_kind_wire(m.kind),
            offset: m.offset,
            stride: m.stride,
            size: m.size,
            layout: RGFX_ARGUMENT_NO_LAYOUT,
            reserved_2c: 0,
        });
    }
    for (i, m) in layout.members.iter().enumerate() {
        if let Some(nested) = &m.layout {
            flat.members[first + i].layout = push_arg_layout(flat, nested)?;
        }
    }
    Some(index)
}

fn flatten_arg_layout_bytes(layout: &ArgumentLayout) -> Option<Vec<u8>> {
    let mut flat = FlatArgLayout::default();
    push_arg_layout(&mut flat, layout)?;
    let layout_count = u32::try_from(flat.layouts.len()).ok()?;
    let member_count = u32::try_from(flat.members.len()).ok()?;
    let needed = size_of::<RgfxArgumentLayoutReply>()
        + flat.layouts.len() * size_of::<RgfxArgumentLayoutRecord>()
        + flat.members.len() * size_of::<RgfxArgumentMemberRecord>();
    let head = RgfxArgumentLayoutReply {
        needed: needed as u64,
        layout_count,
        member_count,
    };
    let mut bytes = Vec::with_capacity(needed);
    bytes.extend_from_slice(head.as_bytes());
    for l in &flat.layouts {
        bytes.extend_from_slice(l.as_bytes());
    }
    for m in &flat.members {
        bytes.extend_from_slice(m.as_bytes());
    }
    Some(bytes)
}

unsafe fn write_arg_layout_output(
    layout: Option<ArgumentLayout>,
    out_buf: *mut libc::c_void,
    buf_cap: u64,
    out_needed: *mut u64,
) -> u32 {
    let Some(bytes) = layout.as_ref().and_then(flatten_arg_layout_bytes) else {
        return RGFX_STATUS_REFUSED;
    };
    let needed = bytes.len() as u64;
    if !out_needed.is_null() {
        // SAFETY: `out_needed` is non-null.
        unsafe {
            *out_needed = needed;
        }
    }
    if needed > buf_cap {
        if !out_buf.is_null() && buf_cap >= 8 {
            // SAFETY: `out_buf` has at least 8 bytes for `needed`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    needed.to_le_bytes().as_ptr(),
                    out_buf.cast::<u8>(),
                    8,
                );
            }
        }
        return RGFX_STATUS_TOO_SMALL;
    }
    if out_buf.is_null() {
        return RGFX_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: `out_buf` has capacity `buf_cap >= bytes.len()`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf.cast::<u8>(), bytes.len());
    }
    RGFX_STATUS_OK
}

pub unsafe extern "C" fn argument_layout_descriptors(
    dev: *mut M2vDevice,
    descs: *const RgfxArgumentDescriptor,
    count: u32,
    out_buf: *mut libc::c_void,
    buf_cap: u64,
    out_needed: *mut u64,
) -> u32 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return RGFX_STATUS_INVALID_ARGUMENT;
    };
    if count > 0 && descs.is_null() {
        return RGFX_STATUS_INVALID_ARGUMENT;
    }
    let Some(rt_dev) = dev.ensure_rt() else {
        return RGFX_STATUS_REFUSED;
    };
    let slice = if count == 0 {
        &[][..]
    } else {
        // SAFETY: `descs` is non-null with `count` elements.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let args: Vec<ArgumentDesc> = slice
        .iter()
        .map(|d| ArgumentDesc {
            data_type: u64::from(d.data_type),
            index: u64::from(d.index),
            array_length: u64::from(d.array_length),
            access: u64::from(d.access),
            texture_type: u64::from(d.texture_type),
            constant_block_alignment: u64::from(d.constant_block_alignment),
        })
        .collect();
    let Ok(layout) = rt_dev.argument_layout(&args) else {
        return RGFX_STATUS_REFUSED;
    };
    unsafe { write_arg_layout_output(layout, out_buf, buf_cap, out_needed) }
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn argument_layout_function(
    dev: *mut M2vDevice,
    lib_handle: u64,
    entry_point: *const c_char,
    constants: *const RgfxFunctionConstant,
    constant_count: u32,
    buffer_index: u32,
    out_buf: *mut libc::c_void,
    buf_cap: u64,
    out_needed: *mut u64,
) -> u32 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return RGFX_STATUS_INVALID_ARGUMENT;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return RGFX_STATUS_REFUSED;
    };
    let Some(M2vObject::Library(_)) = (unsafe { borrow_handle(lib_handle) }) else {
        return RGFX_STATUS_NOT_FOUND;
    };
    let fref = M2vFunctionRef {
        library: lib_handle,
        entry_point,
        constants,
        constant_count,
        reserved: 0,
    };
    let Some(func) = (unsafe { resolve_function(&fref) }) else {
        return RGFX_STATUS_REFUSED;
    };
    let Ok(layout) = rt_dev.function_argument_layout(&func, u64::from(buffer_index)) else {
        return RGFX_STATUS_REFUSED;
    };
    unsafe { write_arg_layout_output(layout, out_buf, buf_cap, out_needed) }
}

pub unsafe extern "C" fn library_create(
    dev: *mut M2vDevice,
    bytes: *const libc::c_void,
    byte_len: u64,
    key32: *const u8,
    out_status: *mut u32,
) -> u64 {
    let set_status = |st: u32| {
        if !out_status.is_null() {
            // SAFETY: `out_status` is non-null.
            unsafe {
                *out_status = st;
            }
        }
    };
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        set_status(RGFX_STATUS_INVALID_ARGUMENT);
        return 0;
    };
    if bytes.is_null() || byte_len == 0 {
        set_status(RGFX_STATUS_INVALID_ARGUMENT);
        return 0;
    }
    let Ok(len_usize) = usize::try_from(byte_len) else {
        set_status(RGFX_STATUS_INVALID_ARGUMENT);
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        set_status(RGFX_STATUS_REFUSED);
        return 0;
    };

    let key_opt: Option<[u8; 32]> = if key32.is_null() {
        None
    } else {
        let mut k = [0u8; 32];
        // SAFETY: `key32` points to a 32-byte content key.
        unsafe {
            std::ptr::copy_nonoverlapping(key32, k.as_mut_ptr(), 32);
        }
        Some(k)
    };

    if let Some(k) = key_opt
        && let Some(cached) = dev.library_cache.lock().get(&(k, byte_len)).map(RtObj::clone_ref)
    {
        set_status(RGFX_STATUS_OK);
        return box_handle(M2vObject::Library(cached));
    }

    // SAFETY: caller provides `bytes` of `len_usize` bytes valid for this call.
    let data = unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), len_usize) };
    let Ok(Ok(Some(lib))) = rt_dev.new_library(data) else {
        set_status(RGFX_STATUS_REFUSED);
        return 0;
    };
    if let Some(k) = key_opt {
        let mut cache = dev.library_cache.lock();
        if cache.len() >= 256 {
            cache.clear();
        }
        cache.insert((k, byte_len), lib.clone_ref());
    }
    set_status(RGFX_STATUS_OK);
    box_handle(M2vObject::Library(lib))
}

pub unsafe extern "C" fn library_lookup(
    dev: *mut M2vDevice,
    key32: *const u8,
    slice_size: u64,
) -> u64 {
    let Some(dev) = (unsafe { dev.as_ref() }) else {
        return 0;
    };
    if key32.is_null() {
        return 0;
    }
    let mut k = [0u8; 32];
    // SAFETY: `key32` points to 32 bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(key32, k.as_mut_ptr(), 32);
    }
    let found: Option<RtObj<RtLibrary>> = dev
        .library_cache
        .lock()
        .get(&(k, slice_size))
        .map(RtObj::clone_ref);
    found.map_or(0, |lib| box_handle(M2vObject::Library(lib)))
}

fn empty_reflection(kind: u32, status: u32) -> RgfxPipelineReflection {
    RgfxPipelineReflection {
        status,
        kind,
        ..RgfxPipelineReflection::default()
    }
}

pub unsafe extern "C" fn render_pipeline_create(
    dev: *mut M2vDevice,
    params: *const M2vRenderPipelineParams,
    out_refl: *mut RgfxPipelineReflection,
) -> u64 {
    let write_refused = || {
        if !out_refl.is_null() {
            // SAFETY: `out_refl` is non-null.
            unsafe {
                *out_refl = empty_reflection(RGFX_PIPELINE_KIND_RENDER, RGFX_PIPELINE_REFUSED);
            }
        }
    };
    let (Some(dev), Some(p)) = (unsafe { dev.as_ref() }, unsafe { params.as_ref() }) else {
        write_refused();
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        write_refused();
        return 0;
    };
    let Some(vertex) = (unsafe { resolve_function(&p.vertex) }) else {
        write_refused();
        return 0;
    };
    let fragment = if p.fragment.library != 0 && !p.fragment.entry_point.is_null() {
        let Some(f) = (unsafe { resolve_function(&p.fragment) }) else {
            write_refused();
            return 0;
        };
        Some(f)
    } else {
        None
    };
    let Some((v_layouts, v_attrs)) = (unsafe {
        convert_layouts_attrs(
            p.vertex_layouts,
            p.vertex_layout_count,
            p.vertex_attributes,
            p.vertex_attribute_count,
        )
    }) else {
        write_refused();
        return 0;
    };
    let vertex_descriptor = (!v_layouts.is_empty() || !v_attrs.is_empty()).then_some(VertexDesc {
        layouts: v_layouts,
        attributes: v_attrs,
    });
    let (Some(vertex_linked), Some(fragment_linked)) = (
        unsafe { resolve_linked_list(p.vertex_linked, p.vertex_linked_count) },
        unsafe { resolve_linked_list(p.fragment_linked, p.fragment_linked_count) },
    ) else {
        write_refused();
        return 0;
    };
    let private_state = if (p.flags & RGFX_RENDER_PIPELINE_PRIVATE_STATE != 0)
        && !p.private_state.is_null()
        && rt_dev.takes_private_render_state()
    {
        // SAFETY: `p.private_state` is non-null.
        let ps = unsafe { &*p.private_state };
        Some(PrivateRenderDesc {
            open_gl_mode_enabled: ps.flags & (1 << 0) != 0,
            sample_mask: ps.sample_mask,
            sample_coverage: f32::from_bits(ps.sample_coverage),
            sample_coverage_invert: ps.flags & (1 << 1) != 0,
            logic_operation_enabled: ps.flags & (1 << 2) != 0,
            logic_operation: u64::from(ps.logic_operation),
            depth_stencil_write_disabled: ps.flags & (1 << 3) != 0,
        })
    } else {
        None
    };

    let desc = FullRenderPipelineDesc::<RtPlatform> {
        label: unsafe { cstr_opt(p.label) },
        vertex: &vertex,
        fragment: fragment.as_ref(),
        vertex_descriptor,
        colors: convert_colors(&p.colors, p.color_attachment_count),
        depth_pixel_format: u64::from(p.depth_pixel_format),
        stencil_pixel_format: u64::from(p.stencil_pixel_format),
        raster_sample_count: u64::from(p.raster_sample_count.max(1)),
        alpha_to_coverage: p.flags & RGFX_RENDER_PIPELINE_ALPHA_TO_COVERAGE != 0,
        alpha_to_one: p.flags & RGFX_RENDER_PIPELINE_ALPHA_TO_ONE != 0,
        rasterization_enabled: p.flags & RGFX_RENDER_PIPELINE_RASTERIZATION_ENABLED != 0,
        input_primitive_topology: u64::from(p.input_primitive_topology),
        max_vertex_amplification_count: u64::from(p.max_vertex_amplification_count.max(1)),
        support_indirect_command_buffers: p.flags & RGFX_RENDER_PIPELINE_SUPPORT_ICB != 0,
        vertex_linked,
        fragment_linked,
        private_state,
        tessellation: TessellationDesc {
            partition_mode: u64::from(p.tessellation_partition_mode),
            max_factor: if p.max_tessellation_factor == 0 {
                16
            } else {
                u64::from(p.max_tessellation_factor)
            },
            factor_scale_enabled: p.flags & RGFX_RENDER_PIPELINE_TESSELLATION_FACTOR_SCALE != 0,
            factor_format: u64::from(p.tessellation_factor_format),
            control_point_index_type: u64::from(p.tessellation_control_point_index_type),
            factor_step_function: u64::from(p.tessellation_factor_step_function),
            output_winding: u64::from(p.tessellation_output_winding_order),
        },
        max_vertex_call_stack_depth: u64::from(p.max_vertex_call_stack_depth.max(1)),
        max_fragment_call_stack_depth: u64::from(p.max_fragment_call_stack_depth.max(1)),
    };

    let Ok(Some(pipeline)) = rt_dev.new_render_pipeline_state_full(&desc) else {
        write_refused();
        return 0;
    };
    let _ = pipeline.finish();

    let mut rflags = 0u32;
    if pipeline.support_indirect_command_buffers() {
        rflags |= RGFX_PIPELINE_REFLECT_SUPPORT_ICB;
    }
    if pipeline.threadgroup_size_matches_tile_size() {
        rflags |= RGFX_PIPELINE_REFLECT_THREADGROUP_MATCHES_TILE;
    }
    let gpu_rid = pipeline.gpu_resource_id();
    let uid = pipeline.guest_unique_identifier();
    let max_tg = pipeline.max_total_threads_per_threadgroup();
    let img_len = u32::try_from(pipeline.imageblock_sample_length()).unwrap_or(0);
    let r_idx = u32::try_from(pipeline.resource_index()).unwrap_or(0);
    let handle = box_handle(M2vObject::RenderPipeline(pipeline));

    if !out_refl.is_null() {
        // SAFETY: `out_refl` is non-null.
        unsafe {
            *out_refl = RgfxPipelineReflection {
                obj_id: handle,
                gpu_resource_id: gpu_rid,
                unique_identifier: uid,
                max_total_threads_per_threadgroup: max_tg,
                static_threadgroup_memory_length: 0,
                thread_execution_width: 0,
                imageblock_sample_length: img_len,
                resource_index: r_idx,
                status: RGFX_PIPELINE_OK,
                kind: RGFX_PIPELINE_KIND_RENDER,
                flags: rflags,
            };
        }
    }
    handle
}

pub unsafe extern "C" fn mesh_render_pipeline_create(
    dev: *mut M2vDevice,
    params: *const M2vMeshRenderPipelineParams,
    out_refl: *mut RgfxPipelineReflection,
    out_mesh: *mut RgfxMeshPipelineReflection,
) -> u64 {
    let write_refused = || {
        if !out_refl.is_null() {
            // SAFETY: `out_refl` is non-null.
            unsafe {
                *out_refl = empty_reflection(RGFX_PIPELINE_KIND_RENDER, RGFX_PIPELINE_REFUSED);
            }
        }
    };
    let (Some(dev), Some(p)) = (unsafe { dev.as_ref() }, unsafe { params.as_ref() }) else {
        write_refused();
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        write_refused();
        return 0;
    };
    let object = if p.object.library != 0 && !p.object.entry_point.is_null() {
        let Some(f) = (unsafe { resolve_function(&p.object) }) else {
            write_refused();
            return 0;
        };
        Some(f)
    } else {
        None
    };
    let Some(mesh) = (unsafe { resolve_function(&p.mesh) }) else {
        write_refused();
        return 0;
    };
    let fragment = if p.fragment.library != 0 && !p.fragment.entry_point.is_null() {
        let Some(f) = (unsafe { resolve_function(&p.fragment) }) else {
            write_refused();
            return 0;
        };
        Some(f)
    } else {
        None
    };
    let (Some(object_linked), Some(mesh_linked), Some(fragment_linked)) = (
        unsafe { resolve_linked_list(p.object_linked, p.object_linked_count) },
        unsafe { resolve_linked_list(p.mesh_linked, p.mesh_linked_count) },
        unsafe { resolve_linked_list(p.fragment_linked, p.fragment_linked_count) },
    ) else {
        write_refused();
        return 0;
    };

    let desc = FullMeshRenderPipelineDesc::<RtPlatform> {
        label: unsafe { cstr_opt(p.label) },
        object: object.as_ref(),
        mesh: &mesh,
        fragment: fragment.as_ref(),
        colors: convert_colors(&p.colors, p.color_attachment_count),
        depth_pixel_format: u64::from(p.depth_pixel_format),
        stencil_pixel_format: u64::from(p.stencil_pixel_format),
        raster_sample_count: u64::from(p.raster_sample_count.max(1)),
        alpha_to_coverage: p.flags & RGFX_RENDER_PIPELINE_ALPHA_TO_COVERAGE != 0,
        alpha_to_one: p.flags & RGFX_RENDER_PIPELINE_ALPHA_TO_ONE != 0,
        rasterization_enabled: p.flags & RGFX_RENDER_PIPELINE_RASTERIZATION_ENABLED != 0,
        max_total_threads_per_object_threadgroup: u64::from(
            p.max_total_threads_per_object_threadgroup,
        ),
        max_total_threads_per_mesh_threadgroup: u64::from(
            p.max_total_threads_per_mesh_threadgroup,
        ),
        max_total_threadgroups_per_mesh_grid: u64::from(p.max_total_threadgroups_per_mesh_grid),
        object_threadgroup_size_is_multiple_of_execution_width: p.flags
            & RGFX_MESH_PIPELINE_OBJECT_TG_MULTIPLE_OF_EXEC_WIDTH
            != 0,
        mesh_threadgroup_size_is_multiple_of_execution_width: p.flags
            & RGFX_MESH_PIPELINE_MESH_TG_MULTIPLE_OF_EXEC_WIDTH
            != 0,
        payload_memory_length: u64::from(p.payload_memory_length),
        max_vertex_amplification_count: u64::from(p.max_vertex_amplification_count.max(1)),
        required_threads_per_object_threadgroup: MtlSize::new(
            u64::from(p.required_threads_per_object_threadgroup[0]),
            u64::from(p.required_threads_per_object_threadgroup[1]),
            u64::from(p.required_threads_per_object_threadgroup[2]),
        ),
        required_threads_per_mesh_threadgroup: MtlSize::new(
            u64::from(p.required_threads_per_mesh_threadgroup[0]),
            u64::from(p.required_threads_per_mesh_threadgroup[1]),
            u64::from(p.required_threads_per_mesh_threadgroup[2]),
        ),
        support_indirect_command_buffers: p.flags & RGFX_RENDER_PIPELINE_SUPPORT_ICB != 0,
        object_linked,
        mesh_linked,
        fragment_linked,
    };

    let Ok(Some(pipeline)) = rt_dev.new_mesh_render_pipeline_state_full(&desc) else {
        write_refused();
        return 0;
    };
    let _ = pipeline.finish();

    let u32_sat = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    if !out_mesh.is_null() {
        // SAFETY: `out_mesh` is non-null.
        unsafe {
            *out_mesh = RgfxMeshPipelineReflection {
                max_total_threads_per_object_threadgroup: u32_sat(
                    pipeline.max_total_threads_per_object_threadgroup(),
                ),
                max_total_threads_per_mesh_threadgroup: u32_sat(
                    pipeline.max_total_threads_per_mesh_threadgroup(),
                ),
                object_thread_execution_width: u32_sat(pipeline.object_thread_execution_width()),
                mesh_thread_execution_width: u32_sat(pipeline.mesh_thread_execution_width()),
                max_total_threadgroups_per_mesh_grid: u32_sat(
                    pipeline.max_total_threadgroups_per_mesh_grid(),
                ),
                reserved_14: 0,
            };
        }
    }

    let mut rflags = 0u32;
    if pipeline.support_indirect_command_buffers() {
        rflags |= RGFX_PIPELINE_REFLECT_SUPPORT_ICB;
    }
    if pipeline.threadgroup_size_matches_tile_size() {
        rflags |= RGFX_PIPELINE_REFLECT_THREADGROUP_MATCHES_TILE;
    }
    let gpu_rid = pipeline.gpu_resource_id();
    let uid = pipeline.guest_unique_identifier();
    let max_tg = pipeline.max_total_threads_per_threadgroup();
    let img_len = u32::try_from(pipeline.imageblock_sample_length()).unwrap_or(0);
    let r_idx = u32::try_from(pipeline.resource_index()).unwrap_or(0);
    let handle = box_handle(M2vObject::RenderPipeline(pipeline));

    if !out_refl.is_null() {
        // SAFETY: `out_refl` is non-null.
        unsafe {
            *out_refl = RgfxPipelineReflection {
                obj_id: handle,
                gpu_resource_id: gpu_rid,
                unique_identifier: uid,
                max_total_threads_per_threadgroup: max_tg,
                static_threadgroup_memory_length: 0,
                thread_execution_width: 0,
                imageblock_sample_length: img_len,
                resource_index: r_idx,
                status: RGFX_PIPELINE_OK,
                kind: RGFX_PIPELINE_KIND_RENDER,
                flags: rflags,
            };
        }
    }
    handle
}

pub unsafe extern "C" fn compute_pipeline_create(
    dev: *mut M2vDevice,
    params: *const M2vComputePipelineParams,
    out_refl: *mut RgfxPipelineReflection,
) -> u64 {
    let write_refused = || {
        if !out_refl.is_null() {
            // SAFETY: `out_refl` is non-null.
            unsafe {
                *out_refl = empty_reflection(RGFX_PIPELINE_KIND_COMPUTE, RGFX_PIPELINE_REFUSED);
            }
        }
    };
    let (Some(dev), Some(p)) = (unsafe { dev.as_ref() }, unsafe { params.as_ref() }) else {
        write_refused();
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        write_refused();
        return 0;
    };
    let Some(function) = (unsafe { resolve_function(&p.function) }) else {
        write_refused();
        return 0;
    };
    let Some((s_layouts, s_attrs)) = (unsafe {
        convert_layouts_attrs(
            p.stage_input_layouts,
            p.stage_input_layout_count,
            p.stage_input_attributes,
            p.stage_input_attribute_count,
        )
    }) else {
        write_refused();
        return 0;
    };
    let stage_input = (!s_layouts.is_empty() || !s_attrs.is_empty()).then_some(StageInputDesc {
        layouts: s_layouts,
        attributes: s_attrs,
        index_type: u64::from(p.stage_input_index_type),
        index_buffer_index: u64::from(p.stage_input_index_buffer_index),
    });
    let Some(linked) = (unsafe { resolve_linked_list(p.linked, p.linked_count) }) else {
        write_refused();
        return 0;
    };

    let desc = FullComputePipelineDesc::<RtPlatform> {
        label: None,
        function: &function,
        threadgroup_size_is_multiple_of_execution_width: p.flags
            & RGFX_COMPUTE_PIPELINE_TG_MULTIPLE_OF_EXEC_WIDTH
            != 0,
        max_total_threads_per_threadgroup: u64::from(p.max_total_threads_per_threadgroup),
        max_call_stack_depth: u64::from(p.max_call_stack_depth.max(1)),
        support_indirect_command_buffers: p.flags & RGFX_COMPUTE_PIPELINE_SUPPORT_ICB != 0,
        stage_input,
        linked,
        libraries: DynamicLibrariesDesc::default(),
        open_cl_mode: (p.flags & RGFX_COMPUTE_PIPELINE_OPENCL_MODE != 0)
            && rt_dev.makes_opencl_mode_pipelines(),
    };

    let Ok(Some(pipeline)) = rt_dev.new_compute_pipeline_state_full(&desc) else {
        write_refused();
        return 0;
    };
    let _ = pipeline.finish();

    let mut rflags = 0u32;
    if pipeline.support_indirect_command_buffers() {
        rflags |= RGFX_PIPELINE_REFLECT_SUPPORT_ICB;
    }
    let gpu_rid = pipeline.gpu_resource_id();
    let uid = pipeline.guest_unique_identifier();
    let max_tg = pipeline.max_total_threads_per_threadgroup();
    let static_tg_mem = pipeline.static_threadgroup_memory_length();
    let exec_w = u32::try_from(pipeline.thread_execution_width()).unwrap_or(0);
    let r_idx = u32::try_from(pipeline.resource_index()).unwrap_or(0);
    let handle = box_handle(M2vObject::ComputePipeline(pipeline));

    if !out_refl.is_null() {
        // SAFETY: `out_refl` is non-null.
        unsafe {
            *out_refl = RgfxPipelineReflection {
                obj_id: handle,
                gpu_resource_id: gpu_rid,
                unique_identifier: uid,
                max_total_threads_per_threadgroup: max_tg,
                static_threadgroup_memory_length: static_tg_mem,
                thread_execution_width: exec_w,
                imageblock_sample_length: 0,
                resource_index: r_idx,
                status: RGFX_PIPELINE_OK,
                kind: RGFX_PIPELINE_KIND_COMPUTE,
                flags: rflags,
            };
        }
    }
    handle
}

pub unsafe extern "C" fn function_handle_create(
    _dev: *mut M2vDevice,
    pipeline_handle: u64,
    func: *const M2vLinkedFunctionRef,
    out_status: *mut u32,
) -> u64 {
    let set_status = |st: u32| {
        if !out_status.is_null() {
            // SAFETY: `out_status` is non-null.
            unsafe {
                *out_status = st;
            }
        }
    };
    let Some(fref) = (unsafe { func.as_ref() }) else {
        set_status(RGFX_STATUS_INVALID_ARGUMENT);
        return 0;
    };
    if fref.list != RGFX_LINKED_FUNCTIONS {
        set_status(RGFX_STATUS_INVALID_ARGUMENT);
        return 0;
    }
    let Some(M2vObject::ComputePipeline(pipeline)) = (unsafe { borrow_handle(pipeline_handle) })
    else {
        set_status(RGFX_STATUS_NOT_FOUND);
        return 0;
    };
    let Some(function) = (unsafe { resolve_one_linked(fref) }) else {
        set_status(RGFX_STATUS_REFUSED);
        return 0;
    };
    let Ok(Some(handle)) = pipeline.function_handle(&function) else {
        set_status(RGFX_STATUS_NOT_FOUND);
        return 0;
    };
    set_status(RGFX_STATUS_OK);
    box_handle(M2vObject::FunctionHandle(handle))
}

pub unsafe extern "C" fn function_table_create(
    _dev: *mut M2vDevice,
    pipeline_handle: u64,
    count: u64,
    out_state: *mut RgfxFunctionPointerState,
) -> u64 {
    let write_state = |status: u32, gpu_resource_id: u64, allocated_size: u64, opts: u64| {
        if !out_state.is_null() {
            // SAFETY: `out_state` is non-null.
            unsafe {
                *out_state = RgfxFunctionPointerState {
                    status,
                    reserved_14: 0,
                    gpu_resource_id,
                    allocated_size,
                    resource_options: opts,
                };
            }
        }
    };
    let Some(M2vObject::ComputePipeline(pipeline)) = (unsafe { borrow_handle(pipeline_handle) })
    else {
        write_state(RGFX_STATUS_NOT_FOUND, 0, 0, 0);
        return 0;
    };
    let Ok(Some(table)) = pipeline.new_visible_function_table(count) else {
        write_state(RGFX_STATUS_REFUSED, 0, 0, 0);
        return 0;
    };
    write_state(
        RGFX_STATUS_OK,
        table.gpu_resource_id(),
        table.allocated_size(),
        table.resource_options(),
    );
    box_handle(M2vObject::FunctionTable(table))
}

pub unsafe extern "C" fn function_table_set(
    _dev: *mut M2vDevice,
    table_handle: u64,
    first: u64,
    handles: *const u64,
    count: u64,
) -> i32 {
    if count == 0 {
        return 1;
    }
    if handles.is_null() {
        return 0;
    }
    let Ok(count_usize) = usize::try_from(count) else {
        return 0;
    };
    let Some(M2vObject::FunctionTable(table)) = (unsafe { borrow_handle(table_handle) }) else {
        return 0;
    };
    // SAFETY: caller provides `count_usize` 64-bit handles.
    let raw = unsafe { std::slice::from_raw_parts(handles, count_usize) };
    let mut resolved: Vec<Option<&RtObj<RtFunctionHandle>>> = Vec::with_capacity(count_usize);
    for &h in raw {
        if h == 0 {
            resolved.push(None);
        } else if let Some(M2vObject::FunctionHandle(fh)) = unsafe { borrow_handle(h) } {
            resolved.push(Some(fh));
        } else {
            return 0;
        }
    }
    i32::from(
        table
            .set_functions(&resolved, NsRange::new(first, count))
            .is_ok(),
    )
}

pub unsafe extern "C" fn icb_create(
    dev: *mut M2vDevice,
    desc: *const RgfxIcbCreate,
    out_resource_id: *mut u64,
) -> u64 {
    let (Some(dev), Some(d)) = (unsafe { dev.as_ref() }, unsafe { desc.as_ref() }) else {
        return 0;
    };
    let Some(rt_dev) = dev.ensure_rt() else {
        return 0;
    };
    let flags = d.flags;
    let icb_desc = IcbDesc {
        command_types: u64::from(d.command_types),
        max_vertex_buffer_bind_count: u64::from(d.max_vertex_buffer_bind_count),
        max_fragment_buffer_bind_count: u64::from(d.max_fragment_buffer_bind_count),
        max_kernel_buffer_bind_count: u64::from(d.max_kernel_buffer_bind_count),
        max_object_buffer_bind_count: u64::from(d.max_object_buffer_bind_count),
        max_mesh_buffer_bind_count: u64::from(d.max_mesh_buffer_bind_count),
        max_kernel_threadgroup_memory_bind_count: u64::from(
            d.max_kernel_threadgroup_memory_bind_count,
        ),
        max_object_threadgroup_memory_bind_count: u64::from(
            d.max_object_threadgroup_memory_bind_count,
        ),
        inherit_pipeline_state: flags & RGFX_ICB_INHERIT_PIPELINE_STATE != 0,
        inherit_buffers: flags & RGFX_ICB_INHERIT_BUFFERS != 0,
        support_ray_tracing: flags & RGFX_ICB_SUPPORT_RAY_TRACING != 0,
        support_dynamic_attribute_stride: flags & RGFX_ICB_SUPPORT_DYNAMIC_ATTRIBUTE_STRIDE != 0,
        max_scissor_rect_count: u64::from(d.max_scissor_rect_count),
        max_viewport_count: u64::from(d.max_viewport_count),
        inherit_stencil_reference_values: flags & RGFX_ICB_INHERIT_STENCIL_REFERENCE_VALUES != 0,
        inherit_depth_test_bounds: flags & RGFX_ICB_INHERIT_DEPTH_TEST_BOUNDS != 0,
        inherit_scissor_rects: flags & RGFX_ICB_INHERIT_SCISSOR_RECTS != 0,
        inherit_viewports: flags & RGFX_ICB_INHERIT_VIEWPORTS != 0,
        inherit_blend_color: flags & RGFX_ICB_INHERIT_BLEND_COLOR != 0,
        allow_override_render_states: i64::from(d.allow_override_render_states),
        inherit_depth_stencil_state: flags & RGFX_ICB_INHERIT_DEPTH_STENCIL_STATE != 0,
        inherit_depth_bias: flags & RGFX_ICB_INHERIT_DEPTH_BIAS != 0,
        inherit_depth_clip_mode: flags & RGFX_ICB_INHERIT_DEPTH_CLIP_MODE != 0,
        inherit_cull_mode: flags & RGFX_ICB_INHERIT_CULL_MODE != 0,
        inherit_front_facing_winding: flags & RGFX_ICB_INHERIT_FRONT_FACING_WINDING != 0,
        inherit_triangle_fill_mode: flags & RGFX_ICB_INHERIT_TRIANGLE_FILL_MODE != 0,
        resource_index: None,
    };
    let Ok(Some(icb)) =
        rt_dev.new_indirect_command_buffer(&icb_desc, d.max_command_count, d.options)
    else {
        return 0;
    };
    if !out_resource_id.is_null() {
        // SAFETY: `out_resource_id` is non-null.
        unsafe {
            *out_resource_id = icb.gpu_resource_id();
        }
    }
    box_handle(M2vObject::Icb(icb))
}
