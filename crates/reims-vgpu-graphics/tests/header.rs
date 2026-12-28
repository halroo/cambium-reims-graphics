//! Verifies `include/reims_graphics_wire.h` as C11 and C++17 with `-Wall -Wextra -Werror -pedantic`,
//! checking record sizes, field offsets, and 100% struct coverage against `src/{wire,ops}.rs`.

#![allow(clippy::unwrap_used)]

use std::path::PathBuf;
use std::process::Command;

const CHECKS: &str = r#"
#include "reims_graphics_wire.h"
#include <stddef.h>
#ifdef __cplusplus
#define CHECK(e) static_assert(e, #e)
#else
#define CHECK(e) _Static_assert(e, #e)
#endif
CHECK(RGFX_VERSION == 4);
CHECK(RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS == (1 << 12));
CHECK(RGFX_FEATURE_MESH_PIPELINES == (1 << 25));
CHECK(RGFX_FEATURE_OPENCL_MODE == (1 << 27));
CHECK(RGFX_FEATURE_PRIVATE_RENDER_STATE == (1 << 28));
CHECK(RGFX_FEATURE_TEXTURE_DID_MODIFY_DATA == 0x1000000000ULL);
CHECK(RGFX_FEATURE_RATE_MAPS == 0x4000000000ULL);
CHECK(RGFX_FEATURE_FUNCTION_POINTERS == 0x8000000000ULL);
CHECK(RGFX_FEATURE_BUFFER_ESCAPED == (1ULL << 56));
CHECK(RGFX_BUFFER_ESCAPED_GPU_ADDRESS == 0 && RGFX_BUFFER_ESCAPED_RESIDENCY_SET == 3);
CHECK(RGFX_STATUS_OK == 0 && RGFX_STATUS_TOO_SMALL == 6);
CHECK(RGFX_QUEUE_UNSHARED == (1 << 3));

CHECK(sizeof(RgfxTextureDescriptor) == 48);
CHECK(sizeof(RgfxTextureView) == 56);
CHECK(offsetof(RgfxTextureView, pixel_format) == 24);
CHECK(offsetof(RgfxTextureView, swizzle) == 52);
CHECK(RGFX_TEXTURE_VIEW_SUBRANGE == 1 && RGFX_TEXTURE_VIEW_SWIZZLE == 2);

CHECK(sizeof(RgfxIcbCreate) == 72);
CHECK(offsetof(RgfxIcbCreate, command_types) == 24);
CHECK(offsetof(RgfxIcbCreate, allow_override_render_states) == 68);

CHECK(sizeof(RgfxRateMapState) == 88);
CHECK(offsetof(RgfxRateMapState, status) == 0);
CHECK(offsetof(RgfxRateMapState, screen_width) == 8);
CHECK(offsetof(RgfxRateMapState, granularity_width) == 32);
CHECK(offsetof(RgfxRateMapState, layer_count) == 56);
CHECK(offsetof(RgfxRateMapState, parameter_size) == 72);

CHECK(sizeof(RgfxFunctionPointerState) == 32);
CHECK(offsetof(RgfxFunctionPointerState, status) == 0);
CHECK(offsetof(RgfxFunctionPointerState, gpu_resource_id) == 8);
CHECK(offsetof(RgfxFunctionPointerState, allocated_size) == 16);
CHECK(offsetof(RgfxFunctionPointerState, resource_options) == 24);

CHECK(sizeof(RgfxArgumentDescriptor) == 24);
CHECK(sizeof(RgfxArgumentLayoutReply) == 16);
CHECK(sizeof(RgfxArgumentLayoutRecord) == 24);
CHECK(sizeof(RgfxArgumentMemberRecord) == 48);
CHECK(offsetof(RgfxArgumentMemberRecord, layout) == 0x28);
CHECK(RGFX_ARGUMENT_STRUCT == 11);

CHECK(sizeof(RgfxSurfaceFacts) == 40);
CHECK(offsetof(RgfxSurfaceFacts, chroma_offset) == 0x10);
CHECK(offsetof(RgfxSurfaceFacts, ycbcr_matrix) == 0x20);
CHECK(RGFX_YCBCR_MATRIX_OTHER == 7);

CHECK(sizeof(RgfxStencilDescriptor) == 24);
CHECK(offsetof(RgfxDeviceInfo, features_lo) == 0x451);
CHECK(offsetof(RgfxDeviceInfo, sampler_reduction_support) == 0x452);
CHECK(offsetof(RgfxDeviceInfo, linear_row_alignment) == 0x454);

CHECK(RGFX_PIPELINE_KIND_MESH == 2);
CHECK(RGFX_RENDER_PIPELINE_PRIVATE_STATE == (1 << 6));
CHECK(RGFX_RENDER_PIPELINE_TESSELLATION_FACTOR_SCALE == (1 << 8));
CHECK(sizeof(RgfxFunctionConstant) == 40);
CHECK(sizeof(RgfxColorAttachmentDesc) == 40);
CHECK(sizeof(RgfxVertexBufferLayout) == 16);
CHECK(sizeof(RgfxVertexAttribute) == 16);
CHECK(sizeof(RgfxRenderPipelinePrivateState) == 24);
CHECK(offsetof(RgfxRenderPipelinePrivateState, sample_coverage) == 8);
CHECK(offsetof(RgfxRenderPipelinePrivateState, logic_operation) == 12);
CHECK(offsetof(RgfxRenderPipelinePrivateState, flags) == 16);
CHECK(sizeof(RgfxMeshPipelineReflection) == 24);
CHECK(sizeof(RgfxPipelineReflection) == 64);
CHECK(offsetof(RgfxPipelineReflection, obj_id) == 0);
CHECK(offsetof(RgfxPipelineReflection, flags) == 60);

CHECK(RGFX_PASS_FLAG_SAMPLE_POSITIONS == 8);
CHECK(sizeof(RgfxRenderPassColorAttachment) == 88);
CHECK(sizeof(RgfxRenderPassDepthAttachment) == 64);
CHECK(sizeof(RgfxRenderPassStencilAttachment) == 64);
CHECK(sizeof(RgfxRenderPassDesc) == 152);
CHECK(sizeof(RgfxRenderPassSamplePositions) == 136);
CHECK(offsetof(RgfxRenderPassSamplePositions, position_bits) == 8);
CHECK(RGFX_PASS_FLAG_VISIBILITY_RESULT == 16);
CHECK(sizeof(RgfxRenderPassVisibility) == 16);
CHECK(offsetof(RgfxRenderPassVisibility, result_type) == 8);
CHECK(RGFX_PASS_FLAG_RATE_MAP == 32);
CHECK(sizeof(RgfxRenderPassRateMap) == 8);

CHECK(sizeof(RgfxBufferBinding) == 16);
CHECK(sizeof(RgfxBufferStrideBinding) == 24);
CHECK(sizeof(RgfxTextureBinding) == 8);
CHECK(sizeof(RgfxSamplerBinding) == 8);
CHECK(sizeof(RgfxSamplerLodBinding) == 16);
CHECK(sizeof(RgfxScissorRectElem) == 32);
CHECK(sizeof(RgfxViewportElem) == 48);
CHECK(sizeof(RgfxViewMapping) == 8);
CHECK(sizeof(RgfxHeapBinding) == 8);
CHECK(sizeof(RgfxResourceBinding) == 16);

CHECK(sizeof(RgfxComputeBufferBinding) == 16);
CHECK(sizeof(RgfxComputeBufferStrideBinding) == 24);
CHECK(sizeof(RgfxComputeTextureBinding) == 8);
CHECK(sizeof(RgfxComputeSamplerBinding) == 8);
CHECK(sizeof(RgfxComputeSamplerLodBinding) == 16);
CHECK(sizeof(RgfxComputeResourceRef) == 16);
CHECK(sizeof(RgfxComputeHeapBinding) == 8);
CHECK(sizeof(RgfxComputeVisibleFunctionTableBinding) == 8);
int main(void) { return 0; }
"#;

fn compile(language: &str, std: &str) {
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let tmp = std::env::temp_dir().join(format!("rgfx-wire-{}-{language}.c", std::process::id()));
    std::fs::write(&tmp, CHECKS).unwrap();
    let out = Command::new("cc")
        .args([
            "-x",
            language,
            std,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-fsyntax-only",
        ])
        .arg("-I")
        .arg(dir.join("include"))
        .arg(&tmp)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&tmp);
    assert!(
        out.status.success(),
        "{language}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn the_wire_header_compiles_as_c11() {
    compile("c", "-std=c11");
}

#[test]
fn the_wire_header_compiles_as_cxx17() {
    compile("c++", "-std=c++17");
}

#[test]
fn every_wire_record_is_in_the_header() {
    let dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let read = |path: PathBuf| std::fs::read_to_string(path).unwrap();
    let header = read(dir.join("include/reims_graphics_wire.h"));
    let config = read(dir.join("cbindgen.toml"));
    let excluded: Vec<&str> = config
        .lines()
        .find_map(|l| l.strip_prefix("exclude = ["))
        .unwrap()
        .split('"')
        .skip(1)
        .step_by(2)
        .collect();
    let mut sources = vec![dir.join("src/wire.rs"), dir.join("src/ops.rs")];
    for entry in std::fs::read_dir(dir.join("src/ops")).unwrap() {
        sources.push(entry.unwrap().path());
    }
    let mut missing = Vec::new();
    let mut records = 0;
    for source in sources {
        let text = read(source);
        let lines: Vec<&str> = text.lines().collect();
        for (n, line) in lines.iter().enumerate() {
            let Some(name) = line
                .strip_prefix("pub struct ")
                .and_then(|rest| rest.split([' ', '{', '<']).next())
            else {
                continue;
            };
            let attributes = lines[..n]
                .iter()
                .rev()
                .take_while(|l| !l.starts_with("///") && !l.trim().is_empty());
            if !attributes.into_iter().any(|l| *l == "#[repr(C)]") {
                continue;
            }
            records += 1;
            if !excluded.contains(&name) && !header.contains(&format!("}} {name};")) {
                missing.push(name.to_owned());
            }
        }
    }
    assert_eq!(records, 45, "expected 45 ABI records, found {records}");
    assert!(missing.is_empty(), "not in the header: {missing:?}");
}
