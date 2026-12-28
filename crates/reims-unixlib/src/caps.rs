// SPDX-License-Identifier: MIT
//! Builds and caches `RgfxDeviceInfo` directly from `RtDevice`'s `DeviceCaps` & `IdentityCaps`.

use std::fs;
use std::path::Path;

use reims_vgpu_graphics::wire::{
    RGFX_DEVICE_INFO_IDENTITY_FLAGS, RGFX_DEVICE_INFO_SIZES, RGFX_DEVICE_INFO_VERSION,
    RgfxDeviceInfo, RgfxFormatAnswers,
};
use reims_vgpu_vulkan::core::platform::caps::{
    DeviceCaps, FAMILIES, FEATURE_SETS, Flags, FormatAnswers, IdentityCaps, SDK_FAMILIES,
    feature_set_family,
};
use reims_vgpu_vulkan::core::platform::device::GpuDevice;
use reims_vgpu_vulkan::core::raise::RaiseResult;
use reims_vgpu_vulkan::rt_platform::{RtDevice, RtObj};
use zerocopy::{FromBytes, IntoBytes};

/// Default path inside `/reims-unixroot` where `reims-publish` caches probed Vulkan capabilities.
pub const CAPS_CACHE_PATH: &str = "/reims/cache/device_caps.bin";

const MTL_GPU_FAMILY_METAL3: i64 = 5001;
const MTL_GPU_FAMILY_METAL4: i64 = 5002;
const BUFFER_LENGTH_CAP: u64 = 1 << 31;
const PAGE: u64 = 16 << 10;

fn bit(answer: &RaiseResult<bool>) -> u8 {
    u8::from(matches!(answer, Ok(true)))
}

fn known(answer: Option<bool>) -> u8 {
    u8::from(answer == Some(true))
}

fn put_text(out: &mut [u8], text: &str) -> u32 {
    let mut len = text.len().min(out.len());
    while !text.is_char_boundary(len) {
        len -= 1;
    }
    out[..len].copy_from_slice(&text.as_bytes()[..len]);
    u32::try_from(len).unwrap_or(0)
}

fn format_answers(answers: &FormatAnswers) -> RgfxFormatAnswers {
    let mut out = RgfxFormatAnswers {
        format: u32::try_from(answers.format).unwrap_or(0),
        texture_buffer_alignment: answers
            .texture_buffer_alignment
            .and_then(|a| u32::try_from(a).ok())
            .unwrap_or(0),
        linear_alignment: answers
            .linear_alignment
            .and_then(|a| u16::try_from(a).ok())
            .unwrap_or(0),
        ..RgfxFormatAnswers::default()
    };
    if let Some(tiles) = answers.sparse_tiles {
        for (slot, tile) in out.sparse_tiles.iter_mut().zip(tiles) {
            if let (Ok(w), Ok(h), Ok(d)) = (
                u16::try_from(tile[0]),
                u16::try_from(tile[1]),
                u16::try_from(tile[2]),
            ) {
                *slot = [w, h, d];
            }
        }
    }
    out
}

fn family_index(family: i64) -> Option<usize> {
    SDK_FAMILIES.iter().position(|&f| f == family)
}

/// Returns total physical system RAM in bytes from `sysconf`, if available.
pub fn host_ram_bytes() -> Option<u64> {
    // SAFETY: `sysconf` takes an integer selector with no side effects.
    let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
    // SAFETY: `sysconf` takes an integer selector with no side effects.
    let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if pages > 0 && page_sz > 0 {
        u64::try_from(pages)
            .ok()?
            .checked_mul(u64::try_from(page_sz).ok()?)
    } else {
        None
    }
}

fn host_logical_cpus() -> u64 {
    // SAFETY: `sysconf` takes an integer selector with no side effects.
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    u64::try_from(n).ok().filter(|&c| c > 0).unwrap_or(4)
}

fn working_set(platform: Option<u64>, unified: bool, ram: Option<u64>) -> Option<u64> {
    match (platform, ram) {
        (Some(set), Some(total)) if unified => Some(set.min(total / 4 * 3 / PAGE * PAGE)),
        (set, _) => set,
    }
}

fn max_buffer_length(platform: Option<u64>, set: Option<u64>) -> Option<u64> {
    let len = match (platform, set) {
        (Some(l), Some(s)) => Some(l.min(s / 4 * 3 / PAGE * PAGE)),
        (l, _) => l,
    };
    len.map(|l| l.min(BUFFER_LENGTH_CAP))
}

fn x86_flags(mut flags: Flags) -> Flags {
    flags.is_framebuffer_read_supported = false;
    flags.supports_tile_shaders = false;
    flags.supports_non_square_tile_shaders = false;
    flags.supports_image_blocks = false;
    flags
}

/// Whether `identity` supports `MTLGPUFamilyMetal3` (and thus mesh shading).
pub fn supports_mesh_pipelines(identity: &IdentityCaps) -> bool {
    family_index(MTL_GPU_FAMILY_METAL3).is_some_and(|idx| identity.families[idx] == Some(true))
}

unsafe extern "C" {
    fn reims_device_model(host: *const u8, length: u32, out: *mut u8, capacity: usize) -> usize;
}

/// The caps hold the input to the Metal formatter. The registry holds its output.
/// Shorten the input only if necessary so both paths agree even at the ioctl limit.
fn set_device_name(info: &mut RgfxDeviceInfo, host: &str) -> [u8; 128] {
    let mut model = [0; 128];
    let host = host.split_once('\0').map_or(host, |(prefix, _)| prefix);
    let mut name = &host[..host.floor_char_boundary(info.name.len())];
    loop {
        let len = name.len() as u32;
        // SAFETY: the formatter reads at most len bytes and only copies the
        // complete NUL-terminated result when it fits in the output slice.
        let needed =
            unsafe { reims_device_model(name.as_ptr(), len, model.as_mut_ptr(), model.len()) };
        if needed <= model.len() {
            info.name[..name.len()].copy_from_slice(name.as_bytes());
            info.name_len = len;
            return model;
        }
        name = &name[..name.floor_char_boundary(name.len() - (needed - model.len()))];
    }
}

/// Builds `RgfxDeviceInfo` for an x86_64 macOS 27 userland from `RtDevice` capabilities.
pub fn build_device_info(device: &RtObj<RtDevice>) -> RgfxDeviceInfo {
    build_device_info_and_model(device).0
}

/// Capture the registry model and the Metal capability cache from the same device.
pub fn build_device_info_and_model(device: &RtObj<RtDevice>) -> (RgfxDeviceInfo, [u8; 128]) {
    let caps = device.caps();
    let identity = device.identity_caps();
    build_from_caps(&caps, identity, host_logical_cpus(), host_ram_bytes())
}

fn build_from_caps(
    caps: &DeviceCaps,
    mut identity: IdentityCaps,
    compile_threads: u64,
    ram: Option<u64>,
) -> (RgfxDeviceInfo, [u8; 128]) {
    // x86_64 Mac GPUs answer no Apple1..Apple11 families and no iOS feature sets.
    for apple_family in 1001..=1011 {
        if let Some(idx) = family_index(apple_family) {
            identity.families[idx] = Some(false);
        }
    }
    for (answer, &set) in identity.feature_sets.iter_mut().zip(&FEATURE_SETS) {
        if feature_set_family(set).is_some_and(|fam| (1001..=1011).contains(&fam)) {
            *answer = Some(false);
        }
    }
    if let Some(idx) = family_index(MTL_GPU_FAMILY_METAL4) {
        identity.families[idx] = Some(false);
    }

    let g = &mut identity.flags;
    g.supports_raytracing = Some(false);
    g.supports_raytracing_from_render = Some(false);
    g.supports_primitive_motion_blur = Some(false);
    g.supports_function_pointers_from_render = Some(false);
    g.supports_render_dynamic_libraries = Some(false);
    g.supports_placement_sparse = Some(false);

    identity.counter_sampling = [Some(false); 5];
    identity.sizes.maximum_concurrent_compilation_task_count = Some(compile_threads);
    let unified = identity.flags.has_unified_memory == Some(true);
    let z = &mut identity.sizes;
    z.recommended_max_working_set_size =
        working_set(z.recommended_max_working_set_size, unified, ram);
    z.max_buffer_length =
        max_buffer_length(z.max_buffer_length, z.recommended_max_working_set_size);

    let mut info = RgfxDeviceInfo {
        version: RGFX_DEVICE_INFO_VERSION,
        registry_id: caps.registry_id,
        gpu_core_count: caps.gpu_core_count.unwrap_or(0),
        max_vertex_amplification_count: caps.max_vertex_amplification_count,
        heap_buffer_page_private: match &caps.heap_buffer_page_private {
            Ok(sa) => [sa.size, sa.align],
            Err(_) => [0, 0],
        },
        min_linear_alignment_bgra8: *caps.min_linear_alignment_bgra8.as_ref().unwrap_or(&0),
        ..RgfxDeviceInfo::default()
    };
    let model = set_device_name(&mut info, caps.name.as_deref().unwrap_or(""));
    info.architecture_name_len = put_text(
        &mut info.architecture_name,
        identity.architecture_name.as_deref().unwrap_or(""),
    );
    let t = caps.max_threads_per_threadgroup;
    info.max_threads_per_threadgroup = [t.width, t.height, t.depth];

    let l = &caps.limits;
    info.limits = [
        l.device_linear_texture_alignment_bytes,
        l.iosurface_read_only_texture_alignment_bytes,
        l.iosurface_texture_alignment_bytes,
        l.linear_texture_alignment_bytes,
        l.max_compute_buffers,
        l.max_compute_local_memory_sizes,
        l.max_compute_samplers,
        l.max_compute_textures,
        l.max_compute_threadgroup_memory,
        l.max_compute_threadgroup_memory_alignment_bytes,
        l.max_fragment_buffers,
        l.max_fragment_samplers,
        l.max_fragment_textures,
        l.max_predicated_nesting_depth,
        l.max_rasterization_rate_layer_count,
        l.max_texture_height_2d,
        l.max_texture_layers,
        l.max_texture_width_2d,
        l.max_threadgroup_memory_length,
        l.max_tile_buffers,
        l.max_tile_samplers,
        l.max_tile_textures,
        l.max_total_compute_threads_per_threadgroup,
        l.max_vertex_buffers,
        l.max_vertex_samplers,
        l.max_vertex_textures,
        l.max_viewport_count,
    ];

    let z = &identity.sizes;
    let sizes: [Option<u64>; RGFX_DEVICE_INFO_SIZES] = [
        z.recommended_max_working_set_size,
        z.location,
        z.location_number,
        z.max_transfer_rate,
        z.peer_group_id,
        z.peer_index,
        z.peer_count,
        z.max_buffer_length,
        z.max_argument_buffer_sampler_count,
        z.argument_buffers_support,
        z.read_write_texture_support,
        z.sparse_tile_size_in_bytes,
        z.maximum_concurrent_compilation_task_count,
        z.largest_vertex_amplification_count,
        z.largest_rasterization_rate_map_layer_count,
        z.feature_profile,
        z.half_fp_config,
        z.single_fp_config,
        z.double_fp_config,
    ];
    info.sizes = sizes.map(|s| s.unwrap_or(0));

    let families = SDK_FAMILIES
        .iter()
        .zip(identity.families)
        .map(|(&f, ans)| (f, known(ans)))
        .chain(std::iter::once((FAMILIES[6], bit(&caps.families[6]))));
    let mut family_count = 0usize;
    for (k, (family, ans)) in families.enumerate() {
        info.family_values[k] = family;
        info.family_answers[k] = ans;
        family_count = k + 1;
    }
    info.family_count = u32::try_from(family_count).unwrap_or(0);

    for (k, (&set, ans)) in FEATURE_SETS.iter().zip(identity.feature_sets).enumerate() {
        info.feature_set_values[k] = set;
        info.feature_set_answers[k] = known(ans);
    }
    info.feature_set_count = u32::try_from(FEATURE_SETS.len()).unwrap_or(0);

    info.sample_counts = caps.sample_counts.each_ref().map(bit);
    info.primitive_types = caps.primitive_types.each_ref().map(bit);
    info.write_rounding_modes = caps.write_rounding_modes.each_ref().map(bit);

    let f = x86_flags(caps.flags);
    info.flags = [
        f.are_raster_order_groups_supported,
        f.is_depth24_stencil8_pixel_format_supported,
        f.is_framebuffer_read_supported,
        f.is_large_mrt_supported,
        f.is_rgb10a2_gamma_supported,
        f.supports_buffer_with_address_ranges,
        f.supports_buffer_with_iosurface,
        f.supports_command_buffer_jump,
        f.supports_compute_compressed_texture_write,
        f.supports_conditional_load_store,
        f.supports_dynamic_attribute_stride,
        f.supports_extended_xr10_formats,
        f.supports_float16_bcubic_filtering,
        f.supports_heap_with_address_ranges,
        f.supports_image_blocks,
        f.supports_memory_order_atomics,
        f.supports_native_hardware_fp16,
        f.supports_non_square_tile_shaders,
        f.supports_programmable_sample_positions,
        f.supports_resource_detach_backing,
        f.supports_shared_texture_handles,
        f.supports_simd_reduction,
        f.supports_simd_shuffle_and_fill,
        f.supports_texture_2d_multisample_array,
        f.supports_tile_shaders,
    ]
    .map(u8::from);

    let g = &identity.flags;
    let id_flags: [Option<bool>; RGFX_DEVICE_INFO_IDENTITY_FLAGS] = [
        g.is_low_power,
        g.is_headless,
        g.is_removable,
        g.has_unified_memory,
        g.supports_32bit_float_filtering,
        g.supports_32bit_msaa,
        g.supports_query_texture_lod,
        g.supports_bc_texture_compression,
        g.supports_pull_model_interpolation,
        g.are_barycentric_coords_supported,
        g.supports_shader_barycentric_coordinates,
        g.supports_dynamic_libraries,
        g.supports_render_dynamic_libraries,
        g.supports_raytracing,
        g.supports_function_pointers,
        g.supports_function_pointers_from_render,
        g.supports_raytracing_from_render,
        g.supports_primitive_motion_blur,
        g.supports_placement_sparse,
    ];
    info.identity_flags = id_flags.map(known);
    info.counter_sampling = identity.counter_sampling.map(known);

    let mut format_count = 0u32;
    for (out, ans) in info.formats.iter_mut().zip(&identity.formats) {
        *out = format_answers(ans);
        format_count += 1;
    }
    info.format_count = format_count;
    (info, model)
}

/// Writes `info` atomically to `path`.
pub fn write_cached_caps(path: &Path, info: &RgfxDeviceInfo) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(path, info.as_bytes())
}

/// Reads a cached `RgfxDeviceInfo` from `path` if present and version-matched.
pub fn read_cached_caps(path: &Path) -> Option<RgfxDeviceInfo> {
    let bytes = fs::read(path).ok()?;
    let info = RgfxDeviceInfo::read_from_bytes(&bytes).ok()?;
    (info.version == RGFX_DEVICE_INFO_VERSION).then_some(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn registry_model_matches_the_x86_metal_name() {
        for (host, expected) in [
            ("", "AMD - reims-graphics"),
            ("AMD Radeon 780M", "AMD Radeon 780M"),
            ("Intel(R) Iris Xe", "AMD - Iris Xe"),
            ("Virtio-GPU (Intel UHD)", "AMD - Virtio-GPU (UHD)"),
            ("NVIDIA GeForce\0unused", "AMD - GeForce"),
        ] {
            let mut info = RgfxDeviceInfo::default();
            let model = set_device_name(&mut info, host);
            assert_eq!(
                CStr::from_bytes_until_nul(&model).map(CStr::to_bytes),
                Ok(expected.as_bytes())
            );
            assert_eq!(
                &info.name[..info.name_len as usize],
                host.split('\0').next().unwrap_or("").as_bytes()
            );
        }
    }

    #[test]
    fn registry_limit_preserves_utf8_and_the_cached_input() {
        for input in [
            "X".repeat(121),
            "é".repeat(128),
            "AMD ".to_owned() + &"X".repeat(290),
        ] {
            let mut info = RgfxDeviceInfo::default();
            let model = set_device_name(&mut info, &input);
            let shown = CStr::from_bytes_until_nul(&model).map(CStr::to_bytes);
            let prefix = if input.starts_with("AMD ") {
                ""
            } else {
                "AMD - "
            };
            let count = input.floor_char_boundary(127 - prefix.len());
            assert_eq!(shown, Ok(format!("{prefix}{}", &input[..count]).as_bytes()));
            assert_eq!(info.name_len as usize, count);
            assert_eq!(&info.name[..count], &input.as_bytes()[..count]);
        }
    }
}
