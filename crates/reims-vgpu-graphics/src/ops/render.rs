//! Render encoder batch-binding element records shared across the C/Rust FFI boundary between
//! `reims-graphics.bundle` and `reims-unixlib`.

use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

/// One element of a buffer-binding array: a buffer (`0` = nil) and its offset.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxBufferBinding {
    /// The buffer, or 0 for nil.
    pub buffer_obj_id: u64,
    /// The offset into the buffer.
    pub offset: u64,
}

/// One element of an attribute-stride buffer-binding array: a buffer (`0` = nil), its offset, and
/// its attribute stride.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxBufferStrideBinding {
    /// The buffer, or 0 for nil.
    pub buffer_obj_id: u64,
    /// The offset into the buffer.
    pub offset: u64,
    /// The attribute stride.
    pub stride: u64,
}

/// One element of a texture-binding array: a texture (`0` = nil).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxTextureBinding {
    /// The texture, or 0 for nil.
    pub texture_obj_id: u64,
}

/// One element of a sampler-binding array: a sampler (`0` = nil).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxSamplerBinding {
    /// The sampler, or 0 for nil.
    pub sampler_obj_id: u64,
}

/// One element of a sampler-with-LOD-clamps array: a sampler (`0` = nil) and its LOD clamps, which
/// travel as their `f32` bits.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxSamplerLodBinding {
    /// The sampler, or 0 for nil.
    pub sampler_obj_id: u64,
    /// `lodMinClamp` as `f32` bits.
    pub lod_min_clamp_bits: u32,
    /// `lodMaxClamp` as `f32` bits.
    pub lod_max_clamp_bits: u32,
}

/// One element of a scissor-rect array: an `MTLScissorRect`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxScissorRectElem {
    /// `x`.
    pub x: u64,
    /// `y`.
    pub y: u64,
    /// `width`.
    pub width: u64,
    /// `height`.
    pub height: u64,
}

/// One element of a viewport array: an `MTLViewport`, its `f64` fields as bits.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxViewportElem {
    /// `originX` as `f64` bits.
    pub origin_x_bits: u64,
    /// `originY` as `f64` bits.
    pub origin_y_bits: u64,
    /// `width` as `f64` bits.
    pub width_bits: u64,
    /// `height` as `f64` bits.
    pub height_bits: u64,
    /// `znear` as `f64` bits.
    pub znear_bits: u64,
    /// `zfar` as `f64` bits.
    pub zfar_bits: u64,
}

/// One element of a vertex-amplification view-mapping array: an
/// `MTLVertexAmplificationViewMapping`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxViewMapping {
    /// `viewportArrayIndexOffset`.
    pub viewport_array_index_offset: u32,
    /// `renderTargetArrayIndexOffset`.
    pub render_target_array_index_offset: u32,
}

/// One element of a heap array: a heap (`0` = nil).
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxHeapBinding {
    /// The heap, or 0 for nil.
    pub heap_obj_id: u64,
}

/// One element of a resource array: a resource (`0` = nil) and its `RGFX_RESOURCE_KIND_*`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxResourceBinding {
    /// The resource, or 0 for nil.
    pub obj_id: u64,
    /// `RGFX_RESOURCE_KIND_*`: whether a buffer, a texture, or an indirect command buffer.
    pub kind: u32,
    /// Pads to a multiple of 8; 0.
    pub reserved_0c: u32,
}

const _: () = {
    use core::mem::size_of;
    assert!(size_of::<RgfxBufferBinding>() == 16);
    assert!(size_of::<RgfxBufferStrideBinding>() == 24);
    assert!(size_of::<RgfxTextureBinding>() == 8);
    assert!(size_of::<RgfxSamplerBinding>() == 8);
    assert!(size_of::<RgfxSamplerLodBinding>() == 16);
    assert!(size_of::<RgfxScissorRectElem>() == 32);
    assert!(size_of::<RgfxViewportElem>() == 48);
    assert!(size_of::<RgfxViewMapping>() == 8);
    assert!(size_of::<RgfxHeapBinding>() == 8);
    assert!(size_of::<RgfxResourceBinding>() == 16);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::RGFX_RESOURCE_KIND_BUFFER;
    use zerocopy::{FromBytes, IntoBytes};

    #[test]
    fn render_bindings_round_trip() {
        let vp = RgfxViewportElem {
            origin_x_bits: 0.0f64.to_bits(),
            origin_y_bits: 0.0f64.to_bits(),
            width_bits: 1280.0f64.to_bits(),
            height_bits: 720.0f64.to_bits(),
            znear_bits: 0.0f64.to_bits(),
            zfar_bits: 1.0f64.to_bits(),
        };
        assert_eq!(
            RgfxViewportElem::read_from_bytes(vp.as_bytes()).unwrap(),
            vp
        );

        let res = RgfxResourceBinding {
            obj_id: 42,
            kind: RGFX_RESOURCE_KIND_BUFFER,
            reserved_0c: 0,
        };
        assert_eq!(
            RgfxResourceBinding::read_from_bytes(res.as_bytes()).unwrap(),
            res
        );
    }
}
