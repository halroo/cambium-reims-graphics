//! Render-pass descriptor records, resource-kind tags, and batch-binding element modules shared
//! across the C/Rust FFI boundary between `reims-graphics.bundle` and `reims-unixlib`.

use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

pub mod compute;
pub mod render;

/// A pass's `render_target_array_length` is set (else Metal's default stands).
pub const RGFX_PASS_FLAG_RT_ARRAY_LENGTH: u32 = 1 << 0;
/// A pass's `render_target_width` and `render_target_height` are set.
pub const RGFX_PASS_FLAG_RT_SIZE: u32 = 1 << 1;
/// A pass's `default_raster_sample_count` is set.
pub const RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT: u32 = 1 << 2;
/// A pass's sample positions (`setSamplePositions:count:`) are set in a
/// [`RgfxRenderPassSamplePositions`].
pub const RGFX_PASS_FLAG_SAMPLE_POSITIONS: u32 = 1 << 3;
/// The most sample positions a pass holds: Metal's largest sample count.
pub const RGFX_PASS_MAX_SAMPLE_POSITIONS: u32 = 16;
/// A pass's visibility result buffer (`visibilityResultBuffer`) and `visibilityResultType` are
/// set in a [`RgfxRenderPassVisibility`].
pub const RGFX_PASS_FLAG_VISIBILITY_RESULT: u32 = 1 << 4;
/// A pass's rasterization rate map (`rasterizationRateMap`) is set in a [`RgfxRenderPassRateMap`].
pub const RGFX_PASS_FLAG_RATE_MAP: u32 = 1 << 5;

/// One colour attachment of a render pass (`colorAttachments[i]`). Absent when `texture_obj_id` is
/// 0.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxRenderPassColorAttachment {
    /// The attachment's texture, or 0 for an absent attachment.
    pub texture_obj_id: u64,
    /// The resolve texture, or 0 for none.
    pub resolve_texture_obj_id: u64,
    /// `MTLClearColor` as the bits of its four `f64` (red, green, blue, alpha).
    pub clear_color_bits: [u64; 4],
    /// `MTLLoadAction`.
    pub load_action: u32,
    /// `MTLStoreAction`.
    pub store_action: u32,
    /// `MTLStoreActionOptions`.
    pub store_action_options: u32,
    /// The mip level.
    pub level: u32,
    /// The slice.
    pub slice: u32,
    /// The depth plane.
    pub depth_plane: u32,
    /// The resolve texture's mip level.
    pub resolve_level: u32,
    /// The resolve texture's slice.
    pub resolve_slice: u32,
    /// The resolve texture's depth plane.
    pub resolve_depth_plane: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_54: u32,
}

/// A render pass's depth attachment (`depthAttachment`). Absent when `texture_obj_id` is 0.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxRenderPassDepthAttachment {
    /// The attachment's texture, or 0 for none.
    pub texture_obj_id: u64,
    /// The resolve texture, or 0 for none.
    pub resolve_texture_obj_id: u64,
    /// The clear depth as the bits of its `f64`.
    pub clear_depth_bits: u64,
    /// `MTLLoadAction`.
    pub load_action: u32,
    /// `MTLStoreAction`.
    pub store_action: u32,
    /// `MTLStoreActionOptions`.
    pub store_action_options: u32,
    /// The mip level.
    pub level: u32,
    /// The slice.
    pub slice: u32,
    /// The depth plane.
    pub depth_plane: u32,
    /// The resolve texture's mip level.
    pub resolve_level: u32,
    /// The resolve texture's slice.
    pub resolve_slice: u32,
    /// The resolve texture's depth plane.
    pub resolve_depth_plane: u32,
    /// `MTLMultisampleDepthResolveFilter`.
    pub depth_resolve_filter: u32,
}

/// A render pass's stencil attachment (`stencilAttachment`). Absent when `texture_obj_id` is 0.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxRenderPassStencilAttachment {
    /// The attachment's texture, or 0 for none.
    pub texture_obj_id: u64,
    /// The resolve texture, or 0 for none.
    pub resolve_texture_obj_id: u64,
    /// `MTLLoadAction`.
    pub load_action: u32,
    /// `MTLStoreAction`.
    pub store_action: u32,
    /// `MTLStoreActionOptions`.
    pub store_action_options: u32,
    /// The mip level.
    pub level: u32,
    /// The slice.
    pub slice: u32,
    /// The depth plane.
    pub depth_plane: u32,
    /// The resolve texture's mip level.
    pub resolve_level: u32,
    /// The resolve texture's slice.
    pub resolve_slice: u32,
    /// The resolve texture's depth plane.
    pub resolve_depth_plane: u32,
    /// `MTLMultisampleStencilResolveFilter`.
    pub stencil_resolve_filter: u32,
    /// The clear stencil value.
    pub clear_stencil: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_3c: u32,
}

/// Fixed render-pass properties and depth/stencil attachments passed to `render_encoder_begin`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxRenderPassDesc {
    /// The colour attachment records accompanying this descriptor.
    pub color_count: u32,
    /// An `RGFX_PASS_FLAG_*` set: which optional pass properties are set.
    pub flags: u32,
    /// `renderTargetArrayLength`, when [`RGFX_PASS_FLAG_RT_ARRAY_LENGTH`] is set.
    pub render_target_array_length: u32,
    /// `renderTargetWidth`, when [`RGFX_PASS_FLAG_RT_SIZE`] is set.
    pub render_target_width: u32,
    /// `renderTargetHeight`, when [`RGFX_PASS_FLAG_RT_SIZE`] is set.
    pub render_target_height: u32,
    /// `defaultRasterSampleCount`, when [`RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT`] is set.
    pub default_raster_sample_count: u32,
    /// The depth attachment (absent when its `texture_obj_id` is 0).
    pub depth: RgfxRenderPassDepthAttachment,
    /// The stencil attachment (absent when its `texture_obj_id` is 0).
    pub stencil: RgfxRenderPassStencilAttachment,
}

/// Sample positions (`getSamplePositions:count:`) for a pass with
/// [`RGFX_PASS_FLAG_SAMPLE_POSITIONS`], each coordinate as `f32` bits.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxRenderPassSamplePositions {
    /// The positions set, at most [`RGFX_PASS_MAX_SAMPLE_POSITIONS`].
    pub count: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_04: u32,
    /// Each position's `x` then `y`, as `f32` bits.
    pub position_bits: [[u32; 2]; RGFX_PASS_MAX_SAMPLE_POSITIONS as usize],
}

/// Visibility result buffer for a pass with [`RGFX_PASS_FLAG_VISIBILITY_RESULT`].
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxRenderPassVisibility {
    /// The buffer each `setVisibilityResultMode:offset:` writes its 64-bit result into.
    pub buffer_obj_id: u64,
    /// `MTLVisibilityResultType`: 0 `Reset`, 1 `Accumulate`.
    pub result_type: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_0c: u32,
}

/// Rasterization rate map for a pass with [`RGFX_PASS_FLAG_RATE_MAP`].
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxRenderPassRateMap {
    /// The map handle.
    pub map_obj_id: u64,
}

/// A resource reference that names nothing (a nil entry; `obj_id` is ignored).
pub const RGFX_RESOURCE_KIND_NONE: u32 = 0;
/// A resource reference whose `obj_id` names an `id<MTLBuffer>`.
pub const RGFX_RESOURCE_KIND_BUFFER: u32 = 1;
/// A resource reference whose `obj_id` names an `id<MTLTexture>`.
pub const RGFX_RESOURCE_KIND_TEXTURE: u32 = 2;
/// A resource reference whose `obj_id` names an `id<MTLIndirectCommandBuffer>`.
pub const RGFX_RESOURCE_KIND_ICB: u32 = 3;

const _: () = {
    use core::mem::size_of;
    assert!(size_of::<RgfxRenderPassColorAttachment>() == 88);
    assert!(size_of::<RgfxRenderPassDepthAttachment>() == 64);
    assert!(size_of::<RgfxRenderPassStencilAttachment>() == 64);
    assert!(size_of::<RgfxRenderPassDesc>() == 152);
    assert!(size_of::<RgfxRenderPassSamplePositions>() == 136);
    assert!(size_of::<RgfxRenderPassVisibility>() == 16);
    assert!(size_of::<RgfxRenderPassRateMap>() == 8);
};

#[cfg(test)]
mod tests {
    use super::*;
    use zerocopy::{FromBytes, IntoBytes};

    #[test]
    fn render_pass_schema_round_trips() {
        let desc = RgfxRenderPassDesc {
            color_count: 1,
            flags: RGFX_PASS_FLAG_RT_SIZE,
            render_target_width: 1920,
            render_target_height: 1080,
            depth: RgfxRenderPassDepthAttachment {
                texture_obj_id: 5,
                clear_depth_bits: 1.0f64.to_bits(),
                load_action: 2,
                store_action: 1,
                ..RgfxRenderPassDepthAttachment::default()
            },
            ..RgfxRenderPassDesc::default()
        };
        assert_eq!(
            RgfxRenderPassDesc::read_from_bytes(desc.as_bytes()).unwrap(),
            desc
        );
        assert_eq!(f64::from_bits(desc.depth.clear_depth_bits), 1.0);

        let color = RgfxRenderPassColorAttachment {
            texture_obj_id: 7,
            clear_color_bits: [
                0.0f64.to_bits(),
                0.25f64.to_bits(),
                0.5f64.to_bits(),
                1.0f64.to_bits(),
            ],
            load_action: 2,
            store_action: 1,
            ..RgfxRenderPassColorAttachment::default()
        };
        assert_eq!(
            RgfxRenderPassColorAttachment::read_from_bytes(color.as_bytes()).unwrap(),
            color
        );

        let visibility = RgfxRenderPassVisibility {
            buffer_obj_id: 9,
            result_type: 1,
            reserved_0c: 0,
        };
        assert_eq!(
            RgfxRenderPassVisibility::read_from_bytes(visibility.as_bytes()).unwrap(),
            visibility
        );
    }
}
