//! Compute encoder batch-binding element records shared across the C/Rust FFI boundary between
//! `reims-graphics.bundle` and `reims-unixlib`.

use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout};

/// One `setBuffers:offsets:withRange:` binding.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxComputeBufferBinding {
    /// The buffer, or 0 for nil.
    pub buffer_obj_id: u64,
    /// The offset into the buffer.
    pub offset: u64,
}

/// One `setBuffers:offsets:attributeStrides:withRange:` binding.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxComputeBufferStrideBinding {
    /// The buffer, or 0 for nil.
    pub buffer_obj_id: u64,
    /// The offset into the buffer.
    pub offset: u64,
    /// The attribute stride.
    pub stride: u64,
}

/// One `setTextures:withRange:` binding.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxComputeTextureBinding {
    /// The texture, or 0 for nil.
    pub texture_obj_id: u64,
}

/// One `setSamplerStates:withRange:` binding.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxComputeSamplerBinding {
    /// The sampler, or 0 for nil.
    pub sampler_obj_id: u64,
}

/// One `setSamplerStates:lodMinClamps:lodMaxClamps:withRange:` binding. The LOD clamps travel as
/// the bits of their `f32`.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxComputeSamplerLodBinding {
    /// The sampler, or 0 for nil.
    pub sampler_obj_id: u64,
    /// `lodMinClamp` as `f32` bits.
    pub lod_min_clamp_bits: u32,
    /// `lodMaxClamp` as `f32` bits.
    pub lod_max_clamp_bits: u32,
}

/// One resource reference of `useResources:count:usage:` or `memoryBarrierWithResources:count:`.
/// `kind` picks the resolver `obj_id` is resolved through (`RGFX_RESOURCE_KIND_*`);
/// `RGFX_RESOURCE_KIND_NONE` is a nil entry.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxComputeResourceRef {
    /// The kind of resource (`RGFX_RESOURCE_KIND_*`).
    pub kind: u32,
    /// Padding, 0.
    pub reserved_04: u32,
    /// The resource, resolved through the kind's resolver.
    pub obj_id: u64,
}

/// One `useHeaps:count:` heap.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxComputeHeapBinding {
    /// The heap, or 0 for nil.
    pub heap_obj_id: u64,
}

/// One `setVisibleFunctionTables:withBufferRange:` binding.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, FromBytes, IntoBytes, Immutable, KnownLayout,
)]
pub struct RgfxComputeVisibleFunctionTableBinding {
    /// The table, or 0 for nil.
    pub table_obj_id: u64,
}

const _: () = {
    use core::mem::size_of;
    assert!(size_of::<RgfxComputeBufferBinding>() == 16);
    assert!(size_of::<RgfxComputeBufferStrideBinding>() == 24);
    assert!(size_of::<RgfxComputeTextureBinding>() == 8);
    assert!(size_of::<RgfxComputeSamplerBinding>() == 8);
    assert!(size_of::<RgfxComputeSamplerLodBinding>() == 16);
    assert!(size_of::<RgfxComputeResourceRef>() == 16);
    assert!(size_of::<RgfxComputeHeapBinding>() == 8);
    assert!(size_of::<RgfxComputeVisibleFunctionTableBinding>() == 8);
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::RGFX_RESOURCE_KIND_TEXTURE;
    use zerocopy::{FromBytes, IntoBytes};

    #[test]
    fn compute_bindings_round_trip() {
        let bind = RgfxComputeBufferBinding {
            buffer_obj_id: 9,
            offset: 256,
        };
        assert_eq!(
            RgfxComputeBufferBinding::read_from_bytes(bind.as_bytes()).unwrap(),
            bind
        );

        let lod = RgfxComputeSamplerLodBinding {
            sampler_obj_id: 5,
            lod_min_clamp_bits: 0.0f32.to_bits(),
            lod_max_clamp_bits: 8.0f32.to_bits(),
        };
        assert_eq!(
            RgfxComputeSamplerLodBinding::read_from_bytes(lod.as_bytes()).unwrap(),
            lod
        );
        assert_eq!(f32::from_bits(lod.lod_max_clamp_bits), 8.0);

        let res = RgfxComputeResourceRef {
            kind: RGFX_RESOURCE_KIND_TEXTURE,
            reserved_04: 0,
            obj_id: 12,
        };
        assert_eq!(
            RgfxComputeResourceRef::read_from_bytes(res.as_bytes()).unwrap(),
            res
        );
    }
}
