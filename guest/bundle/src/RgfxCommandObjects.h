/*
 * RgfxCommandObjects: direct in-process dual-ABI command queue, command buffer, and
 * render/compute/blit/parallel-render command encoders over libm2v_unix.so.
 */

#ifndef RGFX_COMMAND_OBJECTS_H_
#define RGFX_COMMAND_OBJECTS_H_

#import <Metal/Metal.h>

#import "RgfxResource.h"

#ifdef __cplusplus
#include <functional>
#include <memory>

#include "reims_graphics_wire.h"

class RgfxSerializer;
class RgfxEncoder;
class RgfxSlabs;
#endif

NS_ASSUME_NONNULL_BEGIN

@class RgfxCmdBuffer;

// --- the command queue -------------------------------------------------------

@interface RgfxCommandQueue : RgfxResource <MTLCommandQueue>

+ (nullable instancetype)queueWithMaxCount:(NSUInteger)maxCount
                                    device:(nullable id<MTLDevice>)device
                                serializer:(nullable RgfxSerializer *)serializer;

- (instancetype)initWithObjId:(uint64_t)objId
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_UNAVAILABLE;

- (void)rgfxTakeDescriptor:(MTLCommandQueueDescriptor *)descriptor;

@property(nonatomic, nullable) RgfxSlabs *slabs;
@property(nonatomic) BOOL uploadsManaged;
@property(nonatomic, readonly) NSUInteger maxCommandBufferCount;

@end

// --- the command buffer ------------------------------------------------------

@interface RgfxCmdBuffer : RgfxResource <MTLCommandBuffer>

- (void)commitAndHold;

+ (nullable instancetype)commandBufferForQueue:(RgfxCommandQueue *)queue
                                      retained:(BOOL)retained
                                        device:(nullable id<MTLDevice>)device
                                    serializer:(nullable RgfxSerializer *)serializer;

- (instancetype)initWithObjId:(uint64_t)objId
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_UNAVAILABLE;

- (void)rgfxSetErrorOptions:(MTLCommandBufferErrorOption)options;

@end

// --- the encoders ------------------------------------------------------------

@protocol RgfxMeshPipelineDevice
- (BOOL)rgfxMakesMeshPipelines;
@end

@interface RgfxRenderCommandEncoder : NSObject <MTLRenderCommandEncoder>
- (void)setDepthCleared;
- (void)setStencilCleared;
- (instancetype)initWithEncoder:(RgfxEncoder *)enc
                        emitEnd:(BOOL)emitEnd
                         device:(nullable id<MTLDevice>)device NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;
- (void)rgfxSetMeshPipelines:(BOOL)meshes;
@end

@interface RgfxComputeCommandEncoder : NSObject <MTLComputeCommandEncoder>
- (instancetype)initWithEncoder:(RgfxEncoder *)enc
                         device:(nullable id<MTLDevice>)device NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;
@end

@interface RgfxBlitCommandEncoder : NSObject <MTLBlitCommandEncoder>
- (instancetype)initWithEncoder:(RgfxEncoder *)enc
                         device:(nullable id<MTLDevice>)device NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;
@end

@interface RgfxParallelRenderCommandEncoder : NSObject <MTLParallelRenderCommandEncoder>
- (instancetype)initWithEncoder:(RgfxEncoder *)enc
                         device:(nullable id<MTLDevice>)device NS_DESIGNATED_INITIALIZER;
- (instancetype)init NS_UNAVAILABLE;
@end

NS_ASSUME_NONNULL_END

#endif // RGFX_COMMAND_OBJECTS_H_
