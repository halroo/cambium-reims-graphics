/*
 * RgfxMetalDevice: direct in-process dual-ABI MTLDevice / MTLDeviceSPI implementation
 * subclassing IOGPUMetalDevice and calling libm2v_unix.so directly on the calling thread.
 */

#ifndef RGFX_METAL_DEVICE_H_
#define RGFX_METAL_DEVICE_H_

#import "RgfxMetalPrivate.h"
#import "RgfxStateCache.h"
#import "RgfxTexture.h" // RgfxLinearAlignmentSource

#include "RgfxCaps.hpp"
#include "RgfxObjectModel.hpp"

#ifdef __cplusplus
#include <memory>

class RgfxSerializer;
class RgfxSlabs;
#endif

NS_ASSUME_NONNULL_BEGIN

@interface RgfxMetalDevice : IOGPUMetalDevice <MTLDevice, MTLDeviceSPI,
                                               RgfxLinearAlignmentSource, RgfxAllocationCountHolder>

- (nullable instancetype)initWithAcceleratorPort:(mach_port_t)port;

// --- accessors the category slices route through -----------------------------

- (nullable RgfxSerializer *)serializer;
- (nullable RgfxStateCache *)stateCache;
- (const RgfxCaps *)caps;
- (BOOL)rgfxMakesMeshPipelines;
- (BOOL)rgfxMakesOpenCLModePipelines;
- (nullable RgfxSlabs *)slabs;

@end

NS_ASSUME_NONNULL_END

#endif // RGFX_METAL_DEVICE_H_
