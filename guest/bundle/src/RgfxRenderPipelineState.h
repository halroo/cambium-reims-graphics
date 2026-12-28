/*
 * RgfxRenderPipelineState: the reims-graphics bundle's MTLRenderPipelineState
 * wrapper. The factory maps an MTLRenderPipelineDescriptor into the serialiser's
 * RgfxRenderPipelineParams (functions, colour attachments, vertex descriptor,
 * flags, formats) and routes an RGFX_CMD_RENDER_PIPELINE_CREATE; the guest picks
 * the objId. The create is answered by the host with an RgfxPipelineReflection on
 * the queue's completion ring, matched by the create's `seqno` — but the reply-ring
 * reader is a LATER transport piece, so the wrapper holds objId + seqno and its
 * reflection getters (maxTotalThreadsPerThreadgroup, gpuResourceID, …) answer
 * documented placeholders until that reader lands. A mesh render pipeline
 * (MTLMeshRenderPipelineDescriptor, RGFX_CMD_MESH_RENDER_PIPELINE_CREATE) is one of these too:
 * its answer carries its object and mesh stages' limits after the reflection.
 *
 * Our own ObjC++: it conforms to MTLRenderPipelineState but subclasses only NSObject
 * (via RgfxResource), so it instantiates and is unit-tested on the Mac.
 */

#ifndef RGFX_RENDER_PIPELINE_STATE_H_
#define RGFX_RENDER_PIPELINE_STATE_H_

#import <Metal/Metal.h>

#import "RgfxResource.h"

#ifdef __cplusplus
#include <memory>

#include "RgfxAirArguments.hpp"

class RgfxSerializer;

/// A render pipeline's four stages' function arguments (RgfxRenderPipelineState's
/// rgfxStageArguments), borrowed from the pipeline state: each null where they are unknown.
struct RgfxStageArguments {
	const RgfxAirFunction *_Nullable vertex;
	const RgfxAirFunction *_Nullable fragment;
	const RgfxAirFunction *_Nullable object;
	const RgfxAirFunction *_Nullable mesh;
};
#endif

NS_ASSUME_NONNULL_BEGIN

@interface RgfxRenderPipelineState : RgfxResource <MTLRenderPipelineState>

+ (nullable instancetype)renderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                                    device:(nullable id<MTLDevice>)device
                                                serializer:(nullable RgfxSerializer *)serializer
                                                     error:(__autoreleasing NSError *_Nullable *_Nullable)
                                                               error;

#ifdef __cplusplus
+ (void)rgfxEndAtInvalidMeshDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor;

+ (nullable instancetype)meshRenderPipelineStateWithDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                                        device:(nullable id<MTLDevice>)device
                                                    serializer:(nullable RgfxSerializer *)serializer
                                               maxTotalThreads:(NSUInteger)maxTotalThreads
                                                         error:(__autoreleasing NSError *_Nullable *_Nullable)
                                                                   error;
#endif

- (instancetype)initWithObjId:(uint64_t)objId
                        seqno:(uint64_t)seqno
                        label:(nullable NSString *)label
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_DESIGNATED_INITIALIZER;

- (instancetype)initWithObjId:(uint64_t)objId
                       device:(nullable id<MTLDevice>)device
                   serializer:(nullable RgfxSerializer *)serializer NS_UNAVAILABLE;

@property(nonatomic, readonly) uint64_t rgfxSeqno;
@property(nonatomic, readonly) BOOL rgfxRefused;
@property(nonatomic, readonly) BOOL rgfxDeferred;

#ifdef __cplusplus
/// The arguments of the pipeline's vertex and fragment functions, as their library read them
/// (RgfxFunction's rgfxAirFunction): which textures a draw writes at each stage. A stage with no
/// function has none; null where they are unknown.
- (std::shared_ptr<const RgfxAirFunction>)rgfxVertexAirFunction;
- (std::shared_ptr<const RgfxAirFunction>)rgfxFragmentAirFunction;
/// The same, of a mesh render pipeline's object and mesh functions: none for a vertex and
/// fragment pipeline, which has neither stage.
- (std::shared_ptr<const RgfxAirFunction>)rgfxObjectAirFunction;
- (std::shared_ptr<const RgfxAirFunction>)rgfxMeshAirFunction;
/// The four stages' arguments as the four getters above answer them, borrowed: the pipeline
/// state holds them for as long as it lives, so an encoder that holds the state reads them
/// without a reference count's two atomic operations each, at every setRenderPipelineState:.
- (RgfxStageArguments)rgfxStageArguments;
#endif

@end

NS_ASSUME_NONNULL_END

#endif // RGFX_RENDER_PIPELINE_STATE_H_
