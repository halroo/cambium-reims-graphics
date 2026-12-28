//! Shared `#[repr(C)]` C/Rust ABI constants and descriptor/reflection records between
//! `reims-graphics.bundle` and `reims-unixlib` (`include/reims_graphics_wire.h`).
//!
//! Every struct is laid out with explicit alignment padding so `size_of` is a multiple of its
//! widest field's alignment and `zerocopy` derives hold with zero implicit padding.

use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

/// Protocol / bundle resource wire-marker version (`Contents/Resources/wire-version-4`).
pub const RGFX_VERSION: u32 = 4;

// ---------------------------------------------------------------------------
// Feature capability bits queried by `guest/bundle` (`RgfxCaps` / `RgfxMetalDevice`)
// ---------------------------------------------------------------------------

/// `FEATURES_LO` bit 12: indirect command buffers (`newIndirectCommandBufferWithDescriptor:`).
pub const RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS: u32 = 1 << 12;
/// `FEATURES_LO` bit 25: mesh render pipelines (`MTLMeshRenderPipelineDescriptor`).
pub const RGFX_FEATURE_MESH_PIPELINES: u32 = 1 << 25;
/// `FEATURES_LO` bit 27: `MTLComputePipelineDescriptor`'s `openCLModeEnabled` (SPI).
pub const RGFX_FEATURE_OPENCL_MODE: u32 = 1 << 27;
/// `FEATURES_LO` bit 28: `MTLRenderPipelineDescriptor`'s private state (SPI).
pub const RGFX_FEATURE_PRIVATE_RENDER_STATE: u32 = 1 << 28;
/// `FEATURES` bit 36: `didModifyData` on mipmapped tiled buffer-backed textures.
pub const RGFX_FEATURE_TEXTURE_DID_MODIFY_DATA: u64 = 0x10_0000_0000;
/// `FEATURES` bit 38: rasterization rate maps (`newRasterizationRateMapWithDescriptor:`).
pub const RGFX_FEATURE_RATE_MAPS: u64 = 0x40_0000_0000;
/// `FEATURES` bit 39: visible function tables and function handles.
pub const RGFX_FEATURE_FUNCTION_POINTERS: u64 = 0x80_0000_0000;
/// `FEATURES` bit 56: `buffer_escaped` notification when a buffer's GPU address or resource ID is
/// observed for indirect access.
pub const RGFX_FEATURE_BUFFER_ESCAPED: u64 = 0x100_0000_0000_0000;

// ---------------------------------------------------------------------------
// Status & queue flags
// ---------------------------------------------------------------------------

/// Operation succeeded.
pub const RGFX_STATUS_OK: u32 = 0;
/// Malformed or out-of-range argument.
pub const RGFX_STATUS_INVALID_ARGUMENT: u32 = 3;
/// Referenced object handle does not exist.
pub const RGFX_STATUS_NOT_FOUND: u32 = 4;
/// Operation refused by the runtime or underlying Vulkan device.
pub const RGFX_STATUS_REFUSED: u32 = 5;
/// Caller-supplied output buffer is smaller than required.
pub const RGFX_STATUS_TOO_SMALL: u32 = 6;

/// `queue_create` flag: queue carries no cross-process shared-event / surface ordering overhead.
pub const RGFX_QUEUE_UNSHARED: u32 = 1 << 3;

// ---------------------------------------------------------------------------
// Texture descriptor, managed linear layout constants & texture views
// ---------------------------------------------------------------------------

/// Texture shape and creation attributes (`MTLTextureDescriptor`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxTextureDescriptor {
    /// `MTLPixelFormat`.
    pub pixel_format: u32,
    /// `MTLTextureType`.
    pub texture_type: u32,
    /// Pixels per row.
    pub width: u32,
    /// Rows.
    pub height: u32,
    /// Slices for a 3D texture; 1 otherwise.
    pub depth: u32,
    /// Mip levels.
    pub mipmap_level_count: u32,
    /// Array elements for an array texture; 1 otherwise.
    pub array_length: u32,
    /// Samples per pixel for a multisample texture; 1 otherwise.
    pub sample_count: u32,
    /// `MTLTextureUsage`.
    pub usage: u32,
    /// `MTLResourceOptions`: storage, CPU cache, and hazard-tracking modes.
    pub options: u32,
    /// Packed `MTLTextureSwizzle` channels, one byte each, red in the low byte.
    pub swizzle: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_2c: u32,
}

/// Row byte alignment of a `Managed` texture's linear CPU copy.
pub const RGFX_MANAGED_ROW_ALIGN: u64 = 256;
/// `texture_create_managed` flag: pixel format supports linear buffer-backed layout.
pub const RGFX_MANAGED_TEXTURE_LINEAR: u32 = 1;

/// [`RgfxTextureView::flags`]: view specifies explicit `texture_type`, `levels`, and `slices`.
pub const RGFX_TEXTURE_VIEW_SUBRANGE: u32 = 1;
/// [`RgfxTextureView::flags`]: view specifies `swizzle` as well (requires
/// [`RGFX_TEXTURE_VIEW_SUBRANGE`]).
pub const RGFX_TEXTURE_VIEW_SWIZZLE: u32 = 2;

/// Parameters for `texture_create_view` (`newTextureViewWithPixelFormat:...`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxTextureView {
    /// Guest-assigned view ID (unused by direct FFI handle table; 0).
    pub obj_id: u64,
    /// Parent texture handle.
    pub parent_obj_id: u64,
    /// Guest-assigned resource ID (unused by direct FFI; 0).
    pub resource_id: u64,
    /// `MTLPixelFormat`.
    pub pixel_format: u32,
    /// `RGFX_TEXTURE_VIEW_*` flags.
    pub flags: u32,
    /// `MTLTextureType`, with [`RGFX_TEXTURE_VIEW_SUBRANGE`]; 0 without it.
    pub texture_type: u32,
    /// First mip level, with [`RGFX_TEXTURE_VIEW_SUBRANGE`]; 0 without it.
    pub level_start: u32,
    /// Level count, with [`RGFX_TEXTURE_VIEW_SUBRANGE`]; 0 without it.
    pub level_count: u32,
    /// First slice, with [`RGFX_TEXTURE_VIEW_SUBRANGE`]; 0 without it.
    pub slice_start: u32,
    /// Slice count, with [`RGFX_TEXTURE_VIEW_SUBRANGE`]; 0 without it.
    pub slice_count: u32,
    /// Packed `MTLTextureSwizzle` channels, with [`RGFX_TEXTURE_VIEW_SWIZZLE`]; 0 without it.
    pub swizzle: u32,
}

// ---------------------------------------------------------------------------
// Indirect command buffers (`MTLIndirectCommandBufferDescriptor`)
// ---------------------------------------------------------------------------

/// [`RgfxIcbCreate::flags`]: `inheritPipelineState`.
pub const RGFX_ICB_INHERIT_PIPELINE_STATE: u32 = 1 << 0;
/// [`RgfxIcbCreate::flags`]: `inheritBuffers`.
pub const RGFX_ICB_INHERIT_BUFFERS: u32 = 1 << 1;
/// [`RgfxIcbCreate::flags`]: `supportRayTracing`.
pub const RGFX_ICB_SUPPORT_RAY_TRACING: u32 = 1 << 2;
/// [`RgfxIcbCreate::flags`]: `supportDynamicAttributeStride`.
pub const RGFX_ICB_SUPPORT_DYNAMIC_ATTRIBUTE_STRIDE: u32 = 1 << 3;
/// [`RgfxIcbCreate::flags`]: `supportColorAttachmentMapping`.
pub const RGFX_ICB_SUPPORT_COLOR_ATTACHMENT_MAPPING: u32 = 1 << 4;
/// [`RgfxIcbCreate::flags`]: `inheritDepthStencilState`.
pub const RGFX_ICB_INHERIT_DEPTH_STENCIL_STATE: u32 = 1 << 5;
/// [`RgfxIcbCreate::flags`]: `inheritDepthBias`.
pub const RGFX_ICB_INHERIT_DEPTH_BIAS: u32 = 1 << 6;
/// [`RgfxIcbCreate::flags`]: `inheritDepthClipMode`.
pub const RGFX_ICB_INHERIT_DEPTH_CLIP_MODE: u32 = 1 << 7;
/// [`RgfxIcbCreate::flags`]: `inheritCullMode`.
pub const RGFX_ICB_INHERIT_CULL_MODE: u32 = 1 << 8;
/// [`RgfxIcbCreate::flags`]: `inheritFrontFacingWinding`.
pub const RGFX_ICB_INHERIT_FRONT_FACING_WINDING: u32 = 1 << 9;
/// [`RgfxIcbCreate::flags`]: `inheritTriangleFillMode`.
pub const RGFX_ICB_INHERIT_TRIANGLE_FILL_MODE: u32 = 1 << 10;
/// [`RgfxIcbCreate::flags`]: `inheritStencilReferenceValues` (SPI).
pub const RGFX_ICB_INHERIT_STENCIL_REFERENCE_VALUES: u32 = 1 << 11;
/// [`RgfxIcbCreate::flags`]: `inheritDepthTestBounds` (SPI).
pub const RGFX_ICB_INHERIT_DEPTH_TEST_BOUNDS: u32 = 1 << 12;
/// [`RgfxIcbCreate::flags`]: `inheritScissorRects` (SPI).
pub const RGFX_ICB_INHERIT_SCISSOR_RECTS: u32 = 1 << 13;
/// [`RgfxIcbCreate::flags`]: `inheritViewports` (SPI).
pub const RGFX_ICB_INHERIT_VIEWPORTS: u32 = 1 << 14;
/// [`RgfxIcbCreate::flags`]: `inheritBlendColor` (SPI).
pub const RGFX_ICB_INHERIT_BLEND_COLOR: u32 = 1 << 15;

/// Descriptor for `icb_create` (`newIndirectCommandBufferWithDescriptor:maxCommandCount:options:`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxIcbCreate {
    /// Unused guest ID slot; 0.
    pub obj_id: u64,
    /// `maxCommandCount`.
    pub max_command_count: u64,
    /// `MTLResourceOptions`.
    pub options: u64,
    /// `MTLIndirectCommandType` bits.
    pub command_types: u32,
    /// `RGFX_ICB_*` bits.
    pub flags: u32,
    /// `maxVertexBufferBindCount`.
    pub max_vertex_buffer_bind_count: u32,
    /// `maxFragmentBufferBindCount`.
    pub max_fragment_buffer_bind_count: u32,
    /// `maxKernelBufferBindCount`.
    pub max_kernel_buffer_bind_count: u32,
    /// `maxKernelThreadgroupMemoryBindCount`.
    pub max_kernel_threadgroup_memory_bind_count: u32,
    /// `maxObjectBufferBindCount`.
    pub max_object_buffer_bind_count: u32,
    /// `maxMeshBufferBindCount`.
    pub max_mesh_buffer_bind_count: u32,
    /// `maxObjectThreadgroupMemoryBindCount`.
    pub max_object_threadgroup_memory_bind_count: u32,
    /// `maxScissorRectCount` (SPI).
    pub max_scissor_rect_count: u32,
    /// `maxViewportCount` (SPI).
    pub max_viewport_count: u32,
    /// `allowOverrideRenderStates` (SPI).
    pub allow_override_render_states: u32,
}

// ---------------------------------------------------------------------------
// Escaped buffer kinds, rasterization rate maps & function pointer state
// ---------------------------------------------------------------------------

/// `buffer_escaped` kind: `MTLBuffer.gpuAddress` was read.
pub const RGFX_BUFFER_ESCAPED_GPU_ADDRESS: u32 = 0;
/// `buffer_escaped` kind: buffer was written into an argument encoder (`setBuffer:offset:atIndex:`).
pub const RGFX_BUFFER_ESCAPED_ARGUMENT_ENCODER: u32 = 1;
/// `buffer_escaped` kind: `MTLTexture.gpuResourceID` of a buffer-backed texture was read.
pub const RGFX_BUFFER_ESCAPED_RESOURCE_ID: u32 = 2;
/// `buffer_escaped` kind: buffer or texture over it was added to an `MTLResidencySet`.
pub const RGFX_BUFFER_ESCAPED_RESIDENCY_SET: u32 = 3;

/// Rasterization rate map properties returned on creation/reset.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxRateMapState {
    /// An `RGFX_STATUS_*`.
    pub status: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_14: u32,
    /// `screenSize.width`.
    pub screen_width: u64,
    /// `screenSize.height`.
    pub screen_height: u64,
    /// `screenSize.depth`.
    pub screen_depth: u64,
    /// `physicalGranularity.width`.
    pub granularity_width: u64,
    /// `physicalGranularity.height`.
    pub granularity_height: u64,
    /// `physicalGranularity.depth`.
    pub granularity_depth: u64,
    /// `layerCount`.
    pub layer_count: u64,
    /// `mutability` (`MTLMutability`, SPI).
    pub mutability: u64,
    /// `parameterBufferSizeAndAlign.size`.
    pub parameter_size: u64,
    /// `parameterBufferSizeAndAlign.align`.
    pub parameter_align: u64,
}

/// Rate-map query: `physicalSizeForLayer:`.
pub const RGFX_RATE_MAP_QUERY_PHYSICAL_SIZE: u32 = 0;
/// Rate-map query: `mapScreenToPhysicalCoordinates:forLayer:`.
pub const RGFX_RATE_MAP_QUERY_SCREEN_TO_PHYSICAL: u32 = 1;
/// Rate-map query: `mapPhysicalToScreenCoordinates:forLayer:`.
pub const RGFX_RATE_MAP_QUERY_PHYSICAL_TO_SCREEN: u32 = 2;
/// Rate-map query: `copyParameterDataToBuffer:offset:`.
pub const RGFX_RATE_MAP_QUERY_COPY_PARAMETER_DATA: u32 = 3;

/// Visible function table state returned by `function_table_create`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxFunctionPointerState {
    /// An `RGFX_STATUS_*`.
    pub status: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_14: u32,
    /// Table `gpuResourceID`.
    pub gpu_resource_id: u64,
    /// Table `allocatedSize`.
    pub allocated_size: u64,
    /// Table `resourceOptions`.
    pub resource_options: u64,
}

// ---------------------------------------------------------------------------
// Argument buffer layout records (`MTLArgumentEncoder`)
// ---------------------------------------------------------------------------

/// One `MTLArgumentDescriptor` passed to `argument_layout_from_descriptors`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxArgumentDescriptor {
    /// `dataType` (`MTLDataType`).
    pub data_type: u32,
    /// `index`.
    pub index: u32,
    /// `arrayLength`.
    pub array_length: u32,
    /// `access` (`MTLBindingAccess`).
    pub access: u32,
    /// `textureType` (`MTLTextureType`).
    pub texture_type: u32,
    /// `constantBlockAlignment`.
    pub constant_block_alignment: u32,
}

/// [`RgfxArgumentMemberRecord::kind`]: buffer GPU address (optionally pointing to nested layout).
pub const RGFX_ARGUMENT_BUFFER: u32 = 0;
/// [`RgfxArgumentMemberRecord::kind`]: texture resource ID.
pub const RGFX_ARGUMENT_TEXTURE: u32 = 1;
/// [`RgfxArgumentMemberRecord::kind`]: sampler state resource ID.
pub const RGFX_ARGUMENT_SAMPLER: u32 = 2;
/// [`RgfxArgumentMemberRecord::kind`]: inline constant bytes (`constantDataAtIndex:`).
pub const RGFX_ARGUMENT_CONSTANT: u32 = 3;
/// [`RgfxArgumentMemberRecord::kind`]: indirect command buffer resource ID.
pub const RGFX_ARGUMENT_INDIRECT_COMMAND_BUFFER: u32 = 4;
/// [`RgfxArgumentMemberRecord::kind`]: compute pipeline state resource ID.
pub const RGFX_ARGUMENT_COMPUTE_PIPELINE: u32 = 5;
/// [`RgfxArgumentMemberRecord::kind`]: render pipeline state resource ID.
pub const RGFX_ARGUMENT_RENDER_PIPELINE: u32 = 6;
/// [`RgfxArgumentMemberRecord::kind`]: visible function table resource ID.
pub const RGFX_ARGUMENT_VISIBLE_FUNCTION_TABLE: u32 = 7;
/// [`RgfxArgumentMemberRecord::kind`]: intersection function table resource ID.
pub const RGFX_ARGUMENT_INTERSECTION_FUNCTION_TABLE: u32 = 8;
/// [`RgfxArgumentMemberRecord::kind`]: acceleration structure resource ID.
pub const RGFX_ARGUMENT_ACCELERATION_STRUCTURE: u32 = 9;
/// [`RgfxArgumentMemberRecord::kind`]: depth/stencil state.
pub const RGFX_ARGUMENT_DEPTH_STENCIL: u32 = 10;
/// [`RgfxArgumentMemberRecord::kind`]: nested struct whose members follow `layout`.
pub const RGFX_ARGUMENT_STRUCT: u32 = 11;
/// [`RgfxArgumentMemberRecord::layout`]: no nested layout.
pub const RGFX_ARGUMENT_NO_LAYOUT: u32 = 0xffff_ffff;

/// Header written at the start of an argument-layout reply buffer, followed by `layout_count`
/// [`RgfxArgumentLayoutRecord`]s and `member_count` [`RgfxArgumentMemberRecord`]s.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxArgumentLayoutReply {
    /// Total bytes required for the reply; written even on [`RGFX_STATUS_TOO_SMALL`].
    pub needed: u64,
    /// Number of [`RgfxArgumentLayoutRecord`]s.
    pub layout_count: u32,
    /// Total number of [`RgfxArgumentMemberRecord`]s across all layouts.
    pub member_count: u32,
}

/// One argument-buffer or struct-element layout in an [`RgfxArgumentLayoutReply`].
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxArgumentLayoutRecord {
    /// `encodedLength` in bytes.
    pub encoded_length: u64,
    /// `alignment` in bytes (1 for a struct element).
    pub alignment: u64,
    /// Index of its first member in the reply's member array.
    pub first_member: u32,
    /// Number of members in layout order.
    pub member_count: u32,
}

/// One member (or array of arguments) within an [`RgfxArgumentLayoutRecord`].
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxArgumentMemberRecord {
    /// Argument index (`[[id(n)]]`) of element 0.
    pub id: u32,
    /// Element count (1 for a scalar argument).
    pub count: u32,
    /// Argument indices consumed per element (1, or a struct's span).
    pub ids_per_element: u32,
    /// `RGFX_ARGUMENT_*` kind.
    pub kind: u32,
    /// Byte offset of element 0.
    pub offset: u64,
    /// Byte stride from one element to the next.
    pub stride: u64,
    /// Byte size of one element.
    pub size: u64,
    /// Nested layout index for [`RGFX_ARGUMENT_BUFFER`] / [`RGFX_ARGUMENT_STRUCT`], or
    /// [`RGFX_ARGUMENT_NO_LAYOUT`].
    pub layout: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_2c: u32,
}

// ---------------------------------------------------------------------------
// IOSurface plane / YCbCr metadata & Stencil descriptor
// ---------------------------------------------------------------------------

/// `IOSurface` geometry and YCbCr plane metadata accompanying `texture_from_iosurface`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxSurfaceFacts {
    /// `IOSurfaceGetPixelFormat` (`OSType`, big-endian fourCC).
    pub surface_pixel_format: u32,
    /// `IOSurfaceGetPlaneCount` (0 for non-planar surfaces).
    pub plane_count: u32,
    /// `IOSurfaceGetWidth` (plane 0 width).
    pub width: u32,
    /// `IOSurfaceGetHeight` (plane 0 height).
    pub height: u32,
    /// Plane 1 byte offset in the backing buffer (0 when fewer than 2 planes).
    pub chroma_offset: u64,
    /// Plane 1 row pitch in bytes (0 when fewer than 2 planes).
    pub chroma_bytes_per_row: u64,
    /// YCbCr matrix (`RGFX_YCBCR_MATRIX_*`).
    pub ycbcr_matrix: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_24: u32,
}

/// [`RgfxSurfaceFacts::ycbcr_matrix`]: no `IOSurfaceYCbCrMatrix` property set.
pub const RGFX_YCBCR_MATRIX_NONE: u32 = 0;
/// [`RgfxSurfaceFacts::ycbcr_matrix`]: `ITU_R_601_4`.
pub const RGFX_YCBCR_MATRIX_ITU_R_601_4: u32 = 1;
/// [`RgfxSurfaceFacts::ycbcr_matrix`]: `ITU_R_709_2`.
pub const RGFX_YCBCR_MATRIX_ITU_R_709_2: u32 = 2;
/// [`RgfxSurfaceFacts::ycbcr_matrix`]: `ITU_R_2020`.
pub const RGFX_YCBCR_MATRIX_ITU_R_2020: u32 = 3;
/// [`RgfxSurfaceFacts::ycbcr_matrix`]: `SMPTE_240M_1995`.
pub const RGFX_YCBCR_MATRIX_SMPTE_240M_1995: u32 = 4;
/// [`RgfxSurfaceFacts::ycbcr_matrix`]: `DCI_P3`.
pub const RGFX_YCBCR_MATRIX_DCI_P3: u32 = 5;
/// [`RgfxSurfaceFacts::ycbcr_matrix`]: `P3_D65`.
pub const RGFX_YCBCR_MATRIX_P3_D65: u32 = 6;
/// [`RgfxSurfaceFacts::ycbcr_matrix`]: unrecognized matrix value.
pub const RGFX_YCBCR_MATRIX_OTHER: u32 = 7;

/// Per-face stencil state (`MTLStencilDescriptor`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxStencilDescriptor {
    /// `MTLCompareFunction`.
    pub stencil_compare: u32,
    /// `MTLStencilOperation` on stencil test failure.
    pub stencil_fail_op: u32,
    /// `MTLStencilOperation` on depth test failure.
    pub depth_fail_op: u32,
    /// `MTLStencilOperation` when both tests pass.
    pub pass_op: u32,
    /// Read mask.
    pub read_mask: u32,
    /// Write mask.
    pub write_mask: u32,
}

// ---------------------------------------------------------------------------
// Static `MTLDevice` capability snapshot (`RgfxDeviceInfo`)
// ---------------------------------------------------------------------------

/// Version of the [`RgfxDeviceInfo`] layout populated by `device_get_caps`.
pub const RGFX_DEVICE_INFO_VERSION: u32 = 3;
/// Maximum UTF-8 bytes of `RgfxDeviceInfo::name` (`VK_MAX_PHYSICAL_DEVICE_NAME_SIZE`).
pub const RGFX_DEVICE_NAME_LEN: usize = 256;
/// Maximum UTF-8 bytes of `RgfxDeviceInfo::architecture_name`.
pub const RGFX_DEVICE_ARCHITECTURE_NAME_LEN: usize = 64;
/// Maximum `MTLGPUFamily` entries in [`RgfxDeviceInfo`].
pub const RGFX_DEVICE_INFO_FAMILIES: usize = 32;
/// Maximum `MTLFeatureSet` entries in [`RgfxDeviceInfo`].
pub const RGFX_DEVICE_INFO_FEATURE_SETS: usize = 32;
/// Number of integer identity entries in [`RgfxDeviceInfo::sizes`].
pub const RGFX_DEVICE_INFO_SIZES: usize = 19;
/// Index of `maxBufferLength` inside [`RgfxDeviceInfo::sizes`].
pub const RGFX_DEVICE_INFO_MAX_BUFFER_LENGTH: usize = 7;
/// Number of boolean identity flags in [`RgfxDeviceInfo::identity_flags`].
pub const RGFX_DEVICE_INFO_IDENTITY_FLAGS: usize = 19;
/// Number of counter sampling points in [`RgfxDeviceInfo::counter_sampling`].
pub const RGFX_DEVICE_INFO_COUNTER_POINTS: usize = 5;
/// Maximum pixel format capability records in [`RgfxDeviceInfo::formats`].
pub const RGFX_DEVICE_INFO_FORMATS: usize = 160;
/// Number of sparse-tile entries per pixel format (sample counts 1, 2, 4 x 16, 64, 256 KiB).
pub const RGFX_DEVICE_INFO_SPARSE_TILES: usize = 9;

/// Per-`MTLPixelFormat` alignment and sparse-tile answers inside [`RgfxDeviceInfo`].
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxFormatAnswers {
    /// Raw `MTLPixelFormat`.
    pub format: u32,
    /// `minimumTextureBufferAlignmentForPixelFormat:` (0 if unsupported).
    pub texture_buffer_alignment: u32,
    /// `sparseTileSizeWithTextureType:pixelFormat:sampleCount:sparsePageSize:`.
    pub sparse_tiles: [[u16; 3]; RGFX_DEVICE_INFO_SPARSE_TILES],
    /// `minimumLinearTextureAlignmentForPixelFormat:` in bytes (0 if unsupported or > 65535).
    pub linear_alignment: u16,
}

/// Static capability table for `MTLDevice` populated once per device via `device_get_caps`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout)]
pub struct RgfxDeviceInfo {
    /// [`RGFX_DEVICE_INFO_VERSION`].
    pub version: u32,
    /// Active bytes in `name`, at most [`RGFX_DEVICE_NAME_LEN`].
    pub name_len: u32,
    /// Active bytes in `architecture_name`, at most [`RGFX_DEVICE_ARCHITECTURE_NAME_LEN`].
    pub architecture_name_len: u32,
    /// Active entries in `family_values` / `family_answers`.
    pub family_count: u32,
    /// Active entries in `feature_set_values` / `feature_set_answers`.
    pub feature_set_count: u32,
    /// Active entries in `formats`.
    pub format_count: u32,
    /// `registryID`.
    pub registry_id: u64,
    /// `gpuCoreCount`, or 0 when unreported.
    pub gpu_core_count: u64,
    /// `maxThreadsPerThreadgroup`: width, height, depth.
    pub max_threads_per_threadgroup: [u64; 3],
    /// `maxVertexAmplificationCount`.
    pub max_vertex_amplification_count: u64,
    /// `heapBufferSizeAndAlignWithLength:options:`(`vm_page_size`, Private): `[size, align]`.
    pub heap_buffer_page_private: [u64; 2],
    /// `minimumLinearTextureAlignmentForPixelFormat:`(BGRA8Unorm).
    pub min_linear_alignment_bgra8: u64,
    /// The 27 `NSUInteger` device limits in host `Limits` field order.
    pub limits: [u64; 27],
    /// Integer identity sizes in host `IdentitySizes` field order.
    pub sizes: [u64; RGFX_DEVICE_INFO_SIZES],
    /// Raw `MTLGPUFamily` values answered by `family_answers`.
    pub family_values: [i64; RGFX_DEVICE_INFO_FAMILIES],
    /// Raw `MTLFeatureSet` values answered by `feature_set_answers`.
    pub feature_set_values: [u64; RGFX_DEVICE_INFO_FEATURE_SETS],
    /// `supportsFamily:` answers (1 or 0).
    pub family_answers: [u8; RGFX_DEVICE_INFO_FAMILIES],
    /// `supportsFeatureSet:` answers (1 or 0).
    pub feature_set_answers: [u8; RGFX_DEVICE_INFO_FEATURE_SETS],
    /// `supportsTextureSampleCount:` for 1, 2, 4, 8.
    pub sample_counts: [u8; 4],
    /// `supportsPrimitiveType:` for 0..10.
    pub primitive_types: [u8; 10],
    /// `supportsTextureWriteRoundingMode:` for 1, 2.
    pub write_rounding_modes: [u8; 2],
    /// The 25 `BOOL` properties in host `Flags` field order.
    pub flags: [u8; 25],
    /// Boolean identity answers in host `IdentityFlags` field order.
    pub identity_flags: [u8; RGFX_DEVICE_INFO_IDENTITY_FLAGS],
    /// `supportsCounterSampling:` for stage, draw, dispatch, tile, and blit boundaries.
    pub counter_sampling: [u8; RGFX_DEVICE_INFO_COUNTER_POINTS],
    /// Low byte of `FEATURES_LO`.
    pub features_lo: u8,
    /// `samplerReductionModeSupport`.
    pub sampler_reduction_support: u8,
    /// 1 when the Vulkan physical device is `INTEGRATED_GPU`, 0 otherwise.
    pub integrated: u8,
    /// Linear BGRA8 row alignment in bytes for zero-copy `IOSurface` textures.
    pub linear_row_alignment: u32,
    /// UTF-8 device `name` (`name_len` bytes active).
    pub name: [u8; RGFX_DEVICE_NAME_LEN],
    /// UTF-8 `architecture.name` (`architecture_name_len` bytes active).
    pub architecture_name: [u8; RGFX_DEVICE_ARCHITECTURE_NAME_LEN],
    /// Per-format alignment and sparse-tile records (`format_count` active).
    pub formats: [RgfxFormatAnswers; RGFX_DEVICE_INFO_FORMATS],
}

impl Default for RgfxDeviceInfo {
    fn default() -> Self {
        <Self as zerocopy::FromZeros>::new_zeroed()
    }
}

// ---------------------------------------------------------------------------
// Pipeline creation flags, vertex/color/constant descriptors & reflection
// ---------------------------------------------------------------------------

/// Pipeline reflection status: pipeline created.
pub const RGFX_PIPELINE_OK: u32 = 0;
/// Pipeline reflection status: pipeline creation refused.
pub const RGFX_PIPELINE_REFUSED: u32 = 1;

/// Pipeline reflection kind: render pipeline.
pub const RGFX_PIPELINE_KIND_RENDER: u32 = 0;
/// Pipeline reflection kind: compute pipeline.
pub const RGFX_PIPELINE_KIND_COMPUTE: u32 = 1;
/// Pipeline reflection kind: mesh render pipeline.
pub const RGFX_PIPELINE_KIND_MESH: u32 = 2;

/// [`RgfxPipelineReflection::flags`]: `supportIndirectCommandBuffers`.
pub const RGFX_PIPELINE_REFLECT_SUPPORT_ICB: u32 = 1 << 0;
/// [`RgfxPipelineReflection::flags`]: `threadgroupSizeMatchesTileSize`.
pub const RGFX_PIPELINE_REFLECT_THREADGROUP_MATCHES_TILE: u32 = 1 << 1;

/// Render pipeline flag: `alphaToCoverageEnabled`.
pub const RGFX_RENDER_PIPELINE_ALPHA_TO_COVERAGE: u32 = 1 << 0;
/// Render pipeline flag: `alphaToOneEnabled`.
pub const RGFX_RENDER_PIPELINE_ALPHA_TO_ONE: u32 = 1 << 1;
/// Render pipeline flag: `rasterizationEnabled`.
pub const RGFX_RENDER_PIPELINE_RASTERIZATION_ENABLED: u32 = 1 << 2;
/// Render pipeline flag: `supportIndirectCommandBuffers`.
pub const RGFX_RENDER_PIPELINE_SUPPORT_ICB: u32 = 1 << 3;
/// Render pipeline flag: `private_state` pointer is populated (`RGFX_FEATURE_PRIVATE_RENDER_STATE`).
pub const RGFX_RENDER_PIPELINE_PRIVATE_STATE: u32 = 1 << 6;
/// Render pipeline flag: `tessellationFactorScaleEnabled`.
pub const RGFX_RENDER_PIPELINE_TESSELLATION_FACTOR_SCALE: u32 = 1 << 8;

/// [`RgfxRenderPipelinePrivateState::flags`]: `openGLModeEnabled`.
pub const RGFX_PRIVATE_RENDER_OPENGL_MODE: u32 = 1 << 0;
/// [`RgfxRenderPipelinePrivateState::flags`]: `sampleCoverageInvert`.
pub const RGFX_PRIVATE_RENDER_SAMPLE_COVERAGE_INVERT: u32 = 1 << 1;
/// [`RgfxRenderPipelinePrivateState::flags`]: `logicOperationEnabled`.
pub const RGFX_PRIVATE_RENDER_LOGIC_OPERATION: u32 = 1 << 2;
/// [`RgfxRenderPipelinePrivateState::flags`]: `depthStencilWriteDisabled`.
pub const RGFX_PRIVATE_RENDER_DEPTH_STENCIL_WRITE_DISABLED: u32 = 1 << 3;

/// Mesh render pipeline flag: `objectThreadgroupSizeIsMultipleOfThreadExecutionWidth`.
pub const RGFX_MESH_PIPELINE_OBJECT_TG_MULTIPLE_OF_EXEC_WIDTH: u32 = 1 << 4;
/// Mesh render pipeline flag: `meshThreadgroupSizeIsMultipleOfThreadExecutionWidth`.
pub const RGFX_MESH_PIPELINE_MESH_TG_MULTIPLE_OF_EXEC_WIDTH: u32 = 1 << 5;

/// Compute pipeline flag: `threadGroupSizeIsMultipleOfThreadExecutionWidth`.
pub const RGFX_COMPUTE_PIPELINE_TG_MULTIPLE_OF_EXEC_WIDTH: u32 = 1 << 0;
/// Compute pipeline flag: `supportIndirectCommandBuffers`.
pub const RGFX_COMPUTE_PIPELINE_SUPPORT_ICB: u32 = 1 << 1;
/// Compute pipeline flag: `openCLModeEnabled` (SPI).
pub const RGFX_COMPUTE_PIPELINE_OPENCL_MODE: u32 = 1 << 2;

/// Byte capacity of [`RgfxFunctionConstant::value`] (widest Metal constant: `long4` / `ulong4`).
pub const RGFX_FUNCTION_CONSTANT_VALUE_BYTES: usize = 32;

/// One specialized function constant value (`MTLFunctionConstantValues`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxFunctionConstant {
    /// `[[function_constant(index)]]`.
    pub index: u32,
    /// `MTLDataType`.
    pub data_type: u32,
    /// Packed constant bytes; unused trailing bytes are zero.
    pub value: [u8; RGFX_FUNCTION_CONSTANT_VALUE_BYTES],
}

/// Render pipeline colour attachment descriptor (`MTLRenderPipelineColorAttachmentDescriptor`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxColorAttachmentDesc {
    /// `MTLPixelFormat` (0 for unused).
    pub pixel_format: u32,
    /// Whether blending is enabled (0 = off).
    pub blending_enabled: u32,
    /// `MTLBlendFactor` for source RGB.
    pub source_rgb_blend_factor: u32,
    /// `MTLBlendFactor` for destination RGB.
    pub destination_rgb_blend_factor: u32,
    /// `MTLBlendOperation` for RGB.
    pub rgb_blend_operation: u32,
    /// `MTLBlendFactor` for source alpha.
    pub source_alpha_blend_factor: u32,
    /// `MTLBlendFactor` for destination alpha.
    pub destination_alpha_blend_factor: u32,
    /// `MTLBlendOperation` for alpha.
    pub alpha_blend_operation: u32,
    /// `MTLColorWriteMask`.
    pub write_mask: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_24: u32,
}

/// Vertex / stage-input buffer layout descriptor (`MTLVertexBufferLayoutDescriptor`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxVertexBufferLayout {
    /// Buffer binding index.
    pub buffer_index: u32,
    /// Element stride in bytes.
    pub stride: u32,
    /// `MTLVertexStepFunction` / `MTLStepFunction`.
    pub step_function: u32,
    /// Step rate.
    pub step_rate: u32,
}

/// Vertex / stage-input attribute descriptor (`MTLVertexAttributeDescriptor`).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxVertexAttribute {
    /// Attribute index.
    pub attribute_index: u32,
    /// `MTLVertexFormat` / `MTLAttributeFormat`.
    pub format: u32,
    /// Byte offset within the buffer element.
    pub offset: u32,
    /// Buffer binding index read by this attribute.
    pub buffer_index: u32,
}

/// Linked function list tag: `MTLLinkedFunctions.functions`.
pub const RGFX_LINKED_FUNCTIONS: u32 = 0;
/// Linked function list tag: `MTLLinkedFunctions.privateFunctions`.
pub const RGFX_LINKED_PRIVATE_FUNCTIONS: u32 = 1;
/// Linked function list tag: `MTLLinkedFunctions.binaryFunctions`.
pub const RGFX_LINKED_BINARY_FUNCTIONS: u32 = 2;
/// Linked function list tag: `MTLLinkedFunctions.groups`.
pub const RGFX_LINKED_GROUP: u32 = 3;

/// Private OpenGL-renderer pipeline state (`RGFX_RENDER_PIPELINE_PRIVATE_STATE`, Apple SPI).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxRenderPipelinePrivateState {
    /// `sampleMask`.
    pub sample_mask: u64,
    /// `sampleCoverage` as `f32` bits.
    pub sample_coverage: u32,
    /// Raw logic operation code.
    pub logic_operation: u32,
    /// `RGFX_PRIVATE_RENDER_*` flags.
    pub flags: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_14: u32,
}

/// Mesh-stage pipeline reflection properties written alongside [`RgfxPipelineReflection`] by
/// `mesh_render_pipeline_create`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxMeshPipelineReflection {
    /// `maxTotalThreadsPerObjectThreadgroup`.
    pub max_total_threads_per_object_threadgroup: u32,
    /// `maxTotalThreadsPerMeshThreadgroup`.
    pub max_total_threads_per_mesh_threadgroup: u32,
    /// `objectThreadExecutionWidth`.
    pub object_thread_execution_width: u32,
    /// `meshThreadExecutionWidth`.
    pub mesh_thread_execution_width: u32,
    /// `maxTotalThreadgroupsPerMeshGrid` (`u32::MAX` saturated).
    pub max_total_threadgroups_per_mesh_grid: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_14: u32,
}

/// Pipeline state properties returned synchronously by `render_pipeline_create`,
/// `mesh_render_pipeline_create`, and `compute_pipeline_create`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxPipelineReflection {
    /// Created pipeline handle (or 0 on refusal).
    pub obj_id: u64,
    /// `gpuResourceID` (`MTLResourceID._impl`).
    pub gpu_resource_id: u64,
    /// `uniqueIdentifier`.
    pub unique_identifier: u64,
    /// `maxTotalThreadsPerThreadgroup`.
    pub max_total_threads_per_threadgroup: u64,
    /// `staticThreadgroupMemoryLength` (compute; 0 for render).
    pub static_threadgroup_memory_length: u64,
    /// `threadExecutionWidth` (compute; 0 for render).
    pub thread_execution_width: u32,
    /// `imageblockSampleLength` (render; 0 for compute).
    pub imageblock_sample_length: u32,
    /// `resourceIndex`.
    pub resource_index: u32,
    /// `RGFX_PIPELINE_*` status.
    pub status: u32,
    /// `RGFX_PIPELINE_KIND_*`.
    pub kind: u32,
    /// `RGFX_PIPELINE_REFLECT_*` flags.
    pub flags: u32,
}

const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(size_of::<RgfxTextureDescriptor>() == 48);
    assert!(size_of::<RgfxTextureView>() == 56);
    assert!(size_of::<RgfxIcbCreate>() == 72);
    assert!(size_of::<RgfxRateMapState>() == 88);
    assert!(size_of::<RgfxFunctionPointerState>() == 32);
    assert!(size_of::<RgfxArgumentDescriptor>() == 24);
    assert!(size_of::<RgfxArgumentLayoutReply>() == 16);
    assert!(size_of::<RgfxArgumentLayoutRecord>() == 24);
    assert!(size_of::<RgfxArgumentMemberRecord>() == 48);
    assert!(size_of::<RgfxSurfaceFacts>() == 40);
    assert!(size_of::<RgfxStencilDescriptor>() == 24);
    assert!(size_of::<RgfxFormatAnswers>() == 64);
    assert!(offset_of!(RgfxDeviceInfo, features_lo) == 0x451);
    assert!(offset_of!(RgfxDeviceInfo, sampler_reduction_support) == 0x452);
    assert!(offset_of!(RgfxDeviceInfo, linear_row_alignment) == 0x454);
    assert!(size_of::<RgfxFunctionConstant>() == 40);
    assert!(size_of::<RgfxColorAttachmentDesc>() == 40);
    assert!(size_of::<RgfxVertexBufferLayout>() == 16);
    assert!(size_of::<RgfxVertexAttribute>() == 16);
    assert!(size_of::<RgfxRenderPipelinePrivateState>() == 24);
    assert!(size_of::<RgfxMeshPipelineReflection>() == 24);
    assert!(size_of::<RgfxPipelineReflection>() == 64);
};

#[cfg(test)]
mod tests {
    use super::*;
    use zerocopy::{FromBytes, IntoBytes};

    #[test]
    fn device_info_and_reflection_round_trip() {
        let mut info = RgfxDeviceInfo::default();
        info.version = RGFX_DEVICE_INFO_VERSION;
        info.registry_id = 0x1234_5678;
        assert_eq!(
            RgfxDeviceInfo::read_from_bytes(info.as_bytes()).unwrap(),
            info
        );

        let refl = RgfxPipelineReflection {
            obj_id: 11,
            gpu_resource_id: 22,
            unique_identifier: 33,
            max_total_threads_per_threadgroup: 1024,
            static_threadgroup_memory_length: 0,
            thread_execution_width: 32,
            imageblock_sample_length: 0,
            resource_index: 1,
            status: RGFX_PIPELINE_OK,
            kind: RGFX_PIPELINE_KIND_COMPUTE,
            flags: RGFX_PIPELINE_REFLECT_SUPPORT_ICB,
        };
        assert_eq!(
            RgfxPipelineReflection::read_from_bytes(refl.as_bytes()).unwrap(),
            refl
        );
    }
}
