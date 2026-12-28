/*
 * RgfxObjectModel: opaque 64-bit object handle (*mut M2vObject, 0 = nil) for the
 * in-process dual-ABI GPUBundle <-> libm2v_unix.so runtime.
 */

#ifndef RGFX_OBJECT_MODEL_HPP_
#define RGFX_OBJECT_MODEL_HPP_

#include <cstdint>

typedef uint64_t RgfxObjId;
static constexpr RgfxObjId RGFX_OBJ_NONE = 0;

#endif // RGFX_OBJECT_MODEL_HPP_
