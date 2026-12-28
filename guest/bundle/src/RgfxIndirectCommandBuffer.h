/*
 * RgfxIndirectCommandBuffer: direct in-process dual-ABI MTLIndirectCommandBuffer wrapper.
 */

#ifndef RGFX_INDIRECT_COMMAND_BUFFER_H_
#define RGFX_INDIRECT_COMMAND_BUFFER_H_

#import <Metal/Metal.h>

#import "RgfxResource.h"

#ifdef __cplusplus
#include "reims_graphics_wire.h"
#endif

NS_ASSUME_NONNULL_BEGIN

@interface RgfxIndirectCommandBuffer : RgfxResource <MTLIndirectCommandBuffer>

+ (nullable instancetype)icbWithDescriptor:(MTLIndirectCommandBufferDescriptor *)descriptor
                           maxCommandCount:(NSUInteger)maxCount
                                   options:(MTLResourceOptions)options
                                    device:(nullable id<MTLDevice>)device
                                serializer:(nullable RgfxSerializer *)serializer;

- (NSRange)rgfxClampRange:(NSRange)range;

@end

@interface RgfxIndirectRenderCommand : NSObject <MTLIndirectRenderCommand>
@end

@interface RgfxIndirectComputeCommand : NSObject <MTLIndirectComputeCommand>
@end

#ifdef __cplusplus
RgfxIcbCreate RgfxIcbCreateOf(MTLIndirectCommandBufferDescriptor *descriptor, NSUInteger maxCount,
                              MTLResourceOptions options);
NSRange RgfxIcbClamp(id _Nullable icb, NSRange range);
#endif

NS_ASSUME_NONNULL_END

#endif // RGFX_INDIRECT_COMMAND_BUFFER_H_
