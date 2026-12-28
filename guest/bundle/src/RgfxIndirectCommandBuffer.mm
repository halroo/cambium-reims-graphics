/*
 * RgfxIndirectCommandBuffer: direct in-process dual-ABI MTLIndirectCommandBuffer wrapper.
 */

#import "RgfxIndirectCommandBuffer.h"
#import "RgfxInterop.h"
#import "RgfxMetalError.h"
#import "RgfxResource.h"
#import "RgfxUnsupported.h"

#include <objc/message.h>

#include <algorithm>

#include "RgfxLog.hpp"
#include "RgfxLogOnce.hpp"
#include "RgfxSerializer.hpp"

namespace {

constexpr uint64_t kRenderTypes = MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeDrawIndexed |
                                  MTLIndirectCommandTypeDrawPatches |
                                  MTLIndirectCommandTypeDrawIndexedPatches |
                                  MTLIndirectCommandTypeDrawMeshThreadgroups |
                                  MTLIndirectCommandTypeDrawMeshThreads;
constexpr uint64_t kComputeTypes =
    MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads;

constexpr uint64_t kCommandBytes = 64;
constexpr uint64_t kPageBytes = 4096;

constexpr const char *kMesh =
    "mesh shading in indirect command buffers (no mesh pipeline supports them)";
constexpr const char *kCpuEncode = "CPU encoding into indirect command buffers";
constexpr const char *kReadBack = "reading back what an indirect command was given";

NSUInteger spi(MTLIndirectCommandBufferDescriptor *d, const char *name, NSUInteger fallback)
{
	SEL sel = sel_registerName(name);
	if (![d respondsToSelector:sel])
		return fallback;
	return ((NSUInteger (*)(id, SEL))objc_msgSend)(d, sel);
}

inline uint32_t u32(NSUInteger v)
{
	return static_cast<uint32_t>(v);
}

} // namespace

RgfxIcbCreate RgfxIcbCreateOf(MTLIndirectCommandBufferDescriptor *d, NSUInteger maxCount,
                              MTLResourceOptions options)
{
	RgfxIcbCreate m = {};
	m.max_command_count = maxCount;
	m.options = options;
	m.command_types = static_cast<uint32_t>(d.commandTypes);
	uint32_t f = 0;
	f |= d.inheritPipelineState ? RGFX_ICB_INHERIT_PIPELINE_STATE : 0;
	f |= d.inheritBuffers ? RGFX_ICB_INHERIT_BUFFERS : 0;
	f |= spi(d, "supportRayTracing", NO) ? RGFX_ICB_SUPPORT_RAY_TRACING : 0;
	f |= spi(d, "supportDynamicAttributeStride", NO) ? RGFX_ICB_SUPPORT_DYNAMIC_ATTRIBUTE_STRIDE
	                                                 : 0;
	f |= spi(d, "supportColorAttachmentMapping", NO) ? RGFX_ICB_SUPPORT_COLOR_ATTACHMENT_MAPPING
	                                                 : 0;
	f |= spi(d, "inheritDepthStencilState", NO) ? RGFX_ICB_INHERIT_DEPTH_STENCIL_STATE : 0;
	f |= spi(d, "inheritDepthBias", NO) ? RGFX_ICB_INHERIT_DEPTH_BIAS : 0;
	f |= spi(d, "inheritDepthClipMode", NO) ? RGFX_ICB_INHERIT_DEPTH_CLIP_MODE : 0;
	f |= spi(d, "inheritCullMode", NO) ? RGFX_ICB_INHERIT_CULL_MODE : 0;
	f |= spi(d, "inheritFrontFacingWinding", NO) ? RGFX_ICB_INHERIT_FRONT_FACING_WINDING : 0;
	f |= spi(d, "inheritTriangleFillMode", NO) ? RGFX_ICB_INHERIT_TRIANGLE_FILL_MODE : 0;
	f |= spi(d, "inheritStencilReferenceValues", YES) ? RGFX_ICB_INHERIT_STENCIL_REFERENCE_VALUES
	                                                  : 0;
	f |= spi(d, "inheritDepthTestBounds", YES) ? RGFX_ICB_INHERIT_DEPTH_TEST_BOUNDS : 0;
	f |= spi(d, "inheritScissorRects", YES) ? RGFX_ICB_INHERIT_SCISSOR_RECTS : 0;
	f |= spi(d, "inheritViewports", YES) ? RGFX_ICB_INHERIT_VIEWPORTS : 0;
	f |= spi(d, "inheritBlendColor", YES) ? RGFX_ICB_INHERIT_BLEND_COLOR : 0;
	m.flags = f;
	m.max_vertex_buffer_bind_count = u32(d.maxVertexBufferBindCount);
	m.max_fragment_buffer_bind_count = u32(d.maxFragmentBufferBindCount);
	m.max_kernel_buffer_bind_count = u32(d.maxKernelBufferBindCount);
	m.max_kernel_threadgroup_memory_bind_count =
	    u32(spi(d, "maxKernelThreadgroupMemoryBindCount", 0));
	m.max_object_buffer_bind_count = u32(spi(d, "maxObjectBufferBindCount", 0));
	m.max_mesh_buffer_bind_count = u32(spi(d, "maxMeshBufferBindCount", 0));
	m.max_object_threadgroup_memory_bind_count =
	    u32(spi(d, "maxObjectThreadgroupMemoryBindCount", 0));
	m.max_scissor_rect_count = u32(spi(d, "maxScissorRectCount", 1));
	m.max_viewport_count = u32(spi(d, "maxViewportCount", 1));
	m.allow_override_render_states = spi(d, "allowOverrideRenderStates", NO) ? 1 : 0;
	return m;
}

NSRange RgfxIcbClamp(id icb, NSRange range)
{
	if (![icb isKindOfClass:[RgfxIndirectCommandBuffer class]])
		return range;
	return [(RgfxIndirectCommandBuffer *)icb rgfxClampRange:range];
}

@interface RgfxIndirectRenderCommand () {
@package
	RgfxIndirectCommandBuffer *_icb;
	uint32_t _index;
}
@end

@interface RgfxIndirectComputeCommand () {
@package
	RgfxIndirectCommandBuffer *_icb;
	uint32_t _index;
}
@end

@implementation RgfxIndirectCommandBuffer {
	NSUInteger _size;
	MTLResourceOptions _options;
	uint64_t _types;
	uint64_t _resourceId;
}

- (void)dealloc
{
	[self rgfxRetireThen:nullptr];
}

+ (instancetype)icbWithDescriptor:(MTLIndirectCommandBufferDescriptor *)descriptor
                  maxCommandCount:(NSUInteger)maxCount
                          options:(MTLResourceOptions)options
                           device:(id<MTLDevice>)device
                       serializer:(RgfxSerializer *)serializer
{
	const NSUInteger storage =
	    (options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift;
	if (storage == MTLStorageModeMemoryless) {
		RgfxMetalAssertionFailed(
		    "-[MTLDevice newIndirectCommandBufferWithDescriptor:maxCommandCount:options:]",
		    @"an indirect command buffer cannot be Memoryless (storageMode 3)");
	}
	if (serializer == nullptr || descriptor == nil)
		return nil;
	RgfxCreated created = serializer->createIcb(RgfxIcbCreateOf(descriptor, maxCount, options));
	if (serializer->refused(created) || created.status != RGFX_STATUS_OK) {
		static char site;
		if (rgfxLogFirst(&site, created.status))
			rgfxLogLine(
			    @"RGFX: newIndirectCommandBufferWithDescriptor: no buffer of %lu commands "
			    @"(status 0x%x)",
			    (unsigned long)maxCount, created.status);
		return nil;
	}
	RgfxIndirectCommandBuffer *icb =
	    [[RgfxIndirectCommandBuffer alloc] initWithObjId:created.obj_id
	                                              device:device
	                                          serializer:serializer];
	if (icb) {
		icb->_rgfxTracksInFlight = 1;
		icb->_size = maxCount;
		icb->_options = options;
		icb->_types = descriptor.commandTypes;
		icb->_resourceId = created.resource_id;
	}
	return icb;
}

- (NSRange)rgfxClampRange:(NSRange)range
{
	const NSUInteger location = std::min<NSUInteger>(range.location, _size);
	return NSMakeRange(location, std::min<NSUInteger>(range.length, _size - location));
}

- (NSUInteger)size
{
	return _size;
}

- (MTLResourceID)gpuResourceID
{
	MTLResourceID rid;
	rid._impl = _resourceId;
	return rid;
}

- (uint64_t)resourceIndex
{
	return _resourceId;
}

- (uint64_t)gpuHandle
{
	return [self resourceIndex];
}

- (uint64_t)uniqueIdentifier
{
	return [self resourceIndex];
}

- (uint64_t)gpuAddress
{
	return 0;
}

- (void)getHeader:(void **)header headerSize:(uint64_t *)headerSize
{
	RGFX_UNSUPPORTED("an indirect command buffer's driver header");
	if (header != nullptr)
		*header = nullptr;
	if (headerSize != nullptr)
		*headerSize = 0;
}

- (void)resetWithRange:(NSRange)range
{
	range = [self rgfxClampRange:range];
	if (range.length == 0)
		return;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)commandIndex
{
	if (commandIndex >= _size || (_types & kRenderTypes) == 0)
		return nil;
	RgfxIndirectRenderCommand *c = [RgfxIndirectRenderCommand new];
	c->_icb = self;
	c->_index = u32(commandIndex);
	return c;
}

- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)commandIndex
{
	if (commandIndex >= _size || (_types & kComputeTypes) == 0)
		return nil;
	RgfxIndirectComputeCommand *c = [RgfxIndirectComputeCommand new];
	c->_icb = self;
	c->_index = u32(commandIndex);
	return c;
}

- (MTLResourceOptions)resourceOptions
{
	return RgfxResolveHazardTracking(_options, MTLResourceHazardTrackingModeTracked);
}

- (MTLResourceOptions)unfilteredResourceOptions
{
	return _options;
}

RGFX_RESOURCE_SPI

- (MTLStorageMode)storageMode
{
	return static_cast<MTLStorageMode>((self.resourceOptions & MTLResourceStorageModeMask) >>
	                                   MTLResourceStorageModeShift);
}

- (MTLCPUCacheMode)cpuCacheMode
{
	return static_cast<MTLCPUCacheMode>((self.resourceOptions & MTLResourceCPUCacheModeMask) >>
	                                    MTLResourceCPUCacheModeShift);
}

- (MTLHazardTrackingMode)hazardTrackingMode
{
	return static_cast<MTLHazardTrackingMode>(
	    (self.resourceOptions & MTLResourceHazardTrackingModeMask) >>
	    MTLResourceHazardTrackingModeShift);
}

- (NSUInteger)allocatedSize
{
	const uint64_t commands = std::min<uint64_t>(_size, UINT64_MAX / kCommandBytes - kPageBytes);
	const uint64_t bytes = (commands * kCommandBytes + kPageBytes - 1) / kPageBytes * kPageBytes;
	return static_cast<NSUInteger>(std::max(bytes, kPageBytes));
}

@end

@implementation RgfxIndirectRenderCommand
RGFX_LOG_UNRECOGNIZED

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState
{
	(void)pipelineState;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	(void)buffer;
	(void)offset;
	(void)index;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	(void)buffer;
	(void)offset;
	(void)index;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)setVertexBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index
{
	(void)buffer;
	(void)offset;
	(void)stride;
	(void)index;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
                                patchStart:(NSUInteger)patchStart
                                patchCount:(NSUInteger)patchCount
                          patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
                    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
                             instanceCount:(NSUInteger)instanceCount
                              baseInstance:(NSUInteger)baseInstance
                  tessellationFactorBuffer:(id<MTLBuffer>)buffer
            tessellationFactorBufferOffset:(NSUInteger)offset
    tessellationFactorBufferInstanceStride:(NSUInteger)instanceStride
{
	(void)numberOfPatchControlPoints;
	(void)patchStart;
	(void)patchCount;
	(void)patchIndexBuffer;
	(void)patchIndexBufferOffset;
	(void)instanceCount;
	(void)baseInstance;
	(void)buffer;
	(void)offset;
	(void)instanceStride;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                                patchStart:(NSUInteger)patchStart
                                patchCount:(NSUInteger)patchCount
                          patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
                    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
                   controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
             controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
                             instanceCount:(NSUInteger)instanceCount
                              baseInstance:(NSUInteger)baseInstance
                  tessellationFactorBuffer:(id<MTLBuffer>)buffer
            tessellationFactorBufferOffset:(NSUInteger)offset
    tessellationFactorBufferInstanceStride:(NSUInteger)instanceStride
{
	(void)numberOfPatchControlPoints;
	(void)patchStart;
	(void)patchCount;
	(void)patchIndexBuffer;
	(void)patchIndexBufferOffset;
	(void)controlPointIndexBuffer;
	(void)controlPointIndexBufferOffset;
	(void)instanceCount;
	(void)baseInstance;
	(void)buffer;
	(void)offset;
	(void)instanceStride;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance
{
	(void)primitiveType;
	(void)vertexStart;
	(void)vertexCount;
	(void)instanceCount;
	(void)baseInstance;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance
{
	(void)primitiveType;
	(void)indexCount;
	(void)indexType;
	(void)indexBuffer;
	(void)indexBufferOffset;
	(void)instanceCount;
	(void)baseVertex;
	(void)baseInstance;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)setBarrier
{
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)clearBarrier
{
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)reset
{
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index
{
	(void)length;
	(void)index;
	RGFX_UNSUPPORTED(kMesh);
}

- (void)setObjectBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	(void)buffer;
	(void)offset;
	(void)index;
	RGFX_UNSUPPORTED(kMesh);
}

- (void)setMeshBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	(void)buffer;
	(void)offset;
	(void)index;
	RGFX_UNSUPPORTED(kMesh);
}

- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
    threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
      threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup
{
	(void)threadgroupsPerGrid;
	(void)threadsPerObjectThreadgroup;
	(void)threadsPerMeshThreadgroup;
	RGFX_UNSUPPORTED(kMesh);
}

- (void)drawMeshThreads:(MTLSize)threadsPerGrid
    threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
      threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup
{
	(void)threadsPerGrid;
	(void)threadsPerObjectThreadgroup;
	(void)threadsPerMeshThreadgroup;
	RGFX_UNSUPPORTED(kMesh);
}

- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState
{
	(void)depthStencilState;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp
{
	(void)depthBias;
	(void)slopeScale;
	(void)clamp;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode
{
	(void)depthClipMode;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setCullMode:(MTLCullMode)cullMode
{
	(void)cullMode;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding
{
	(void)frontFacingWinding;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode
{
	(void)fillMode;
	[self doesNotRecognizeSelector:_cmd];
}

- (nullable id)drawArguments
{
	RGFX_UNSUPPORTED(kReadBack);
	return nil;
}

- (nullable id)drawIndexedArguments
{
	RGFX_UNSUPPORTED(kReadBack);
	return nil;
}

- (nullable id)drawPatchesArguments
{
	RGFX_UNSUPPORTED(kReadBack);
	return nil;
}

- (nullable id)drawIndexedPatchesArguments
{
	RGFX_UNSUPPORTED(kReadBack);
	return nil;
}

- (nullable id)getTessellationFactorArguments
{
	RGFX_UNSUPPORTED(kReadBack);
	return nil;
}

- (uint64_t)getCommandType
{
	RGFX_UNSUPPORTED(kReadBack);
	return 0;
}

- (uint64_t)getOptimizedStatus
{
	RGFX_UNSUPPORTED(kReadBack);
	return 0;
}

- (uint64_t)getPipelineStateUniqueIdentifier
{
	RGFX_UNSUPPORTED(kReadBack);
	return 0;
}

- (BOOL)hasBarrier
{
	RGFX_UNSUPPORTED(kReadBack);
	return NO;
}

- (void *)getVertexBufferAtIndex:(NSUInteger)index
{
	(void)index;
	RGFX_UNSUPPORTED(kReadBack);
	return nullptr;
}

- (uint64_t)getVertexBufferAddressAtIndex:(NSUInteger)index
{
	(void)index;
	RGFX_UNSUPPORTED(kReadBack);
	return 0;
}

- (uint64_t)getVertexAttributeStrideAtIndex:(NSUInteger)index
{
	(void)index;
	RGFX_UNSUPPORTED(kReadBack);
	return 0;
}

- (void *)getFragmentBufferAtIndex:(NSUInteger)index
{
	(void)index;
	RGFX_UNSUPPORTED(kReadBack);
	return nullptr;
}

- (uint64_t)getFragmentBufferAddressAtIndex:(NSUInteger)index
{
	(void)index;
	RGFX_UNSUPPORTED(kReadBack);
	return 0;
}

- (nullable id)getBlendColor
{
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

- (uint64_t)getCullMode
{
	[self doesNotRecognizeSelector:_cmd];
	return 0;
}

- (nullable id)getDepthBiasInfo
{
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

- (uint64_t)getDepthClipMode
{
	[self doesNotRecognizeSelector:_cmd];
	return 0;
}

- (nullable id)getDepthStencilState
{
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

- (uint64_t)getDepthStencilStateUniqueIdentifier
{
	[self doesNotRecognizeSelector:_cmd];
	return 0;
}

- (nullable id)getDepthTestBounds
{
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

- (uint64_t)getFrontFacingWinding
{
	[self doesNotRecognizeSelector:_cmd];
	return 0;
}

- (nullable id)getScissorRects
{
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

- (nullable id)getStencilReferenceValues
{
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

- (uint64_t)getTriangleFillMode
{
	[self doesNotRecognizeSelector:_cmd];
	return 0;
}

- (nullable id)getViewports
{
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

- (nullable id)drawMeshThreadgroupsArguments
{
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

- (nullable id)drawMeshThreadsArguments
{
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

- (uint64_t)getMeshBufferAddressAtIndex:(NSUInteger)index
{
	(void)index;
	[self doesNotRecognizeSelector:_cmd];
	return 0;
}

- (uint64_t)getObjectBufferAddressAtIndex:(NSUInteger)index
{
	(void)index;
	[self doesNotRecognizeSelector:_cmd];
	return 0;
}

- (uint64_t)getObjectThreadgroupMemoryLengthAtIndex:(NSUInteger)index
{
	(void)index;
	[self doesNotRecognizeSelector:_cmd];
	return 0;
}

- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha
{
	(void)red;
	(void)green;
	(void)blue;
	(void)alpha;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setDepthTestMinBound:(float)minBound maxBound:(float)maxBound
{
	(void)minBound;
	(void)maxBound;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setScissorRect:(MTLScissorRect)rect
{
	(void)rect;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count
{
	(void)scissorRects;
	(void)count;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setStencilReferenceValue:(uint32_t)referenceValue
{
	(void)referenceValue;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue
                   backReferenceValue:(uint32_t)backReferenceValue
{
	(void)frontReferenceValue;
	(void)backReferenceValue;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer
                          atIndex:(NSUInteger)index
                           stages:(NSUInteger)stages
{
	(void)buffer;
	(void)index;
	(void)stages;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setViewport:(MTLViewport)viewport
{
	(void)viewport;
	[self doesNotRecognizeSelector:_cmd];
}

- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count
{
	(void)viewports;
	(void)count;
	[self doesNotRecognizeSelector:_cmd];
}

@end

@implementation RgfxIndirectComputeCommand
RGFX_LOG_UNRECOGNIZED

- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipelineState
{
	(void)pipelineState;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	(void)buffer;
	(void)offset;
	(void)index;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)setKernelBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index
{
	(void)buffer;
	(void)offset;
	(void)stride;
	(void)index;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)concurrentDispatchThreadgroups:(MTLSize)threadgroupsPerGrid
                 threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
	(void)threadgroupsPerGrid;
	(void)threadsPerThreadgroup;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)concurrentDispatchThreads:(MTLSize)threadsPerGrid
            threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
	(void)threadsPerGrid;
	(void)threadsPerThreadgroup;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)setBarrier
{
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)clearBarrier
{
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height
{
	(void)width;
	(void)height;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)reset
{
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index
{
	(void)length;
	(void)index;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (void)setStageInRegion:(MTLRegion)region
{
	(void)region;
	RGFX_UNSUPPORTED(kCpuEncode);
}

- (nullable id)dispatchThreadgroupsArguments
{
	RGFX_UNSUPPORTED(kReadBack);
	return nil;
}

- (nullable id)dispatchThreadsArguments
{
	RGFX_UNSUPPORTED(kReadBack);
	return nil;
}

- (nullable id)getImageBlockSize
{
	RGFX_UNSUPPORTED(kReadBack);
	return nil;
}

- (uint64_t)getCommandType
{
	RGFX_UNSUPPORTED(kReadBack);
	return 0;
}

- (uint64_t)getOptimizedStatus
{
	RGFX_UNSUPPORTED(kReadBack);
	return 0;
}

- (uint64_t)getPipelineStateUniqueIdentifier
{
	RGFX_UNSUPPORTED(kReadBack);
	return 0;
}

- (BOOL)hasBarrier
{
	RGFX_UNSUPPORTED(kReadBack);
	return NO;
}

- (MTLRegion)getStageInRegion
{
	RGFX_UNSUPPORTED(kReadBack);
	return MTLRegionMake3D(0, 0, 0, 0, 0, 0);
}

- (void *)getKernelBufferAtIndex:(NSUInteger)index
{
	(void)index;
	RGFX_UNSUPPORTED(kReadBack);
	return nullptr;
}

- (uint64_t)getKernelBufferAddressAtIndex:(NSUInteger)index
{
	(void)index;
	RGFX_UNSUPPORTED(kReadBack);
	return 0;
}

- (uint64_t)getKernelAttributeStrideAtIndex:(NSUInteger)index
{
	(void)index;
	RGFX_UNSUPPORTED(kReadBack);
	return 0;
}

- (uint64_t)getThreadgroupMemoryLengthAtIndex:(NSUInteger)index
{
	(void)index;
	RGFX_UNSUPPORTED(kReadBack);
	return 0;
}

@end
