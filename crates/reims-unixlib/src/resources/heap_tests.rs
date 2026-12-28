// SPDX-License-Identifier: MIT
//! Follow the same explicit-offset ABI as RgfxHeap's automatic range allocator.

use super::{RgfxTextureDescriptor, TEXTURE_TYPE_2D, backing_heap_desc};
use crate::M2V_API as API;
use std::ptr::null_mut;

#[test]
fn only_automatic_heaps_change_backing_type() {
    for (requested, backing) in [(0, 1), (1, 1), (2, 2), (-1, -1)] {
        assert_eq!(backing_heap_desc(4096, 0x20, requested).heap_type, backing);
    }
}

#[test]
#[ignore = "requires a Vulkan device supported by metal2vulkan on Linux"]
fn automatic_and_placement_heaps_accept_guest_offsets_on_vulkan() {
    const PRIVATE: u32 = 2 << 4;
    let desc = RgfxTextureDescriptor {
        pixel_format: 80, // BGRA8Unorm
        texture_type: TEXTURE_TYPE_2D,
        width: 128,
        height: 128,
        depth: 1,
        mipmap_level_count: 1,
        sample_count: 1,
        array_length: 1,
        usage: 5, // ShaderRead | RenderTarget
        options: PRIVATE,
        ..Default::default()
    };
    // SAFETY: -1 requests no sync fd. All output pointers refer to locals or
    // are optional. The device and heap outlive both of their subresources.
    unsafe {
        let dev = (API.device_create)(-1);
        assert!(!dev.is_null());
        let (mut bytes, mut align) = (0, 0);
        assert_ne!(
            (API.heap_texture_size_and_align)(dev, &desc, &mut bytes, &mut align),
            0
        );
        assert!(bytes > 0 && align.is_power_of_two());
        let offset = 4096_u64.next_multiple_of(align);
        for kind in [0, 1] {
            let (mut base, mut address, mut id) = (0, 0, 0);
            let heap = (API.heap_create)(
                dev,
                offset + bytes,
                PRIVATE,
                kind,
                &mut base,
                null_mut(),
                null_mut(),
            );
            assert_ne!(heap, 0);
            let buffer =
                (API.buffer_create_in_heap)(dev, heap, 0, 4096, PRIVATE, &mut address, null_mut());
            assert_ne!(buffer, 0);
            assert_eq!(address, base);
            let texture = (API.texture_create)(dev, &desc, heap, offset, &mut id);
            assert_ne!(texture, 0);
            assert_ne!(id, 0);
            (API.object_destroy)(dev, texture);
            (API.object_destroy)(dev, buffer);
            (API.object_destroy)(dev, heap);
        }
        (API.device_destroy)(dev);
    }
}
