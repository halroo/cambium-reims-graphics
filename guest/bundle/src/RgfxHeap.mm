/*
 * RgfxHeap: direct in-process dual-ABI MTLHeap wrapper (RgfxHeap.h).
 */

#import "RgfxHeap.h"

#import "RgfxBuffer.h"
#import "RgfxInterop.h"
#import "RgfxMetalError.h"
#import "RgfxMetalPrivate.h"
#import "RgfxProtectionAsks.h"
#import "RgfxTexture.h"
#import "RgfxUnsupported.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <mutex>

#include "RgfxHeapRanges.hpp"
#include "RgfxHeapSizes.hpp"
#include "RgfxLog.hpp"
#include "RgfxSerializer.hpp"

static constexpr uint64_t kHeapPage = 0x4000;

MTLSizeAndAlign rgfxHeapTextureSizeAndAlign(RgfxSerializer *serializer,
                                            MTLTextureDescriptor *descriptor, Class cls, SEL cmd)
{
	if (descriptor == nil)
		return {0, 0};
	uint64_t size = 0, align = 0;
	if (serializer != nullptr &&
	    serializer->heapTextureSizeAndAlign(rgfxTextureDescriptorFromMTL(descriptor), &size,
	                                        &align)) {
		return {static_cast<NSUInteger>(size), static_cast<NSUInteger>(align)};
	}
	RgfxLogUnsupported(cls, cmd,
	                   "the host's heap texture size (no answer came back): a bound of Metal's is "
	                   "answered");
	RgfxHeapSizeAlign sa = {};
	rgfxHeapTextureBound(static_cast<uint32_t>(descriptor.pixelFormat),
	                     static_cast<uint32_t>(descriptor.textureType), descriptor.width,
	                     descriptor.height, descriptor.depth,
	                     static_cast<uint32_t>(descriptor.mipmapLevelCount),
	                     descriptor.arrayLength, descriptor.sampleCount, &sa);
	return {static_cast<NSUInteger>(sa.size), static_cast<NSUInteger>(sa.align)};
}

@interface RgfxHeap () <RgfxMetalHeapInternals>
- (nullable RgfxBuffer *)rgfxBufferAt:(uint64_t)offset
                               length:(NSUInteger)length
                              options:(MTLResourceOptions)options NS_RETURNS_RETAINED;
- (nullable RgfxBuffer *)rgfxPlaceBufferOfLength:(NSUInteger)length
                                         options:(MTLResourceOptions)options
                                       alignment:(uint64_t)alignment NS_RETURNS_RETAINED;
@end

@implementation RgfxHeap {
	uint64_t _size;
	MTLResourceOptions _options;
	MTLHeapType _type;
	uint64_t _gpuAddress;
	uint8_t *_contents;
	std::unique_ptr<RgfxHeapRanges> _ranges;
	std::mutex _rangesLock;
	uint64_t _traceId;
}

- (uint64_t)globalTraceObjectID
{
	return _traceId;
}

- (void)dealloc
{
	[self rgfxRetireThen:nullptr];
}

+ (instancetype)heapWithDescriptor:(MTLHeapDescriptor *)descriptor
                            device:(id<MTLDevice>)device
                        serializer:(RgfxSerializer *)serializer
{
	if (serializer == nullptr || descriptor == nil || descriptor.size == 0)
		return nil;
	RgfxCreated created = serializer->createHeap(
	    static_cast<uint64_t>(descriptor.size), static_cast<uint32_t>(descriptor.resourceOptions),
	    static_cast<int32_t>(descriptor.type));
	if (serializer->refused(created))
		return nil;
	RgfxHeap *heap = [[RgfxHeap alloc] initWithObjId:created.obj_id
	                                          device:device
	                                      serializer:serializer];
	if (heap) {
		heap->_traceId = RgfxNextTraceObjectId();
		[heap rgfxTakeDescriptor:descriptor gpuAddress:created.gpu_address];
		heap->_contents = static_cast<uint8_t *>(created.contents);
	}
	return heap;
}

+ (instancetype)heapForDeviceWithDescriptor:(MTLHeapDescriptor *)descriptor
                                  maxLength:(NSUInteger)maxLength
                                     device:(id<MTLDevice>)device
                                 serializer:(RgfxSerializer *)serializer
{
	rgfxNoteProtectionAsk(RgfxProtectionMake::heap, descriptor);
	const bool apple = rgfxAppleGPU(device);
	if (descriptor != nil && descriptor.storageMode == MTLStorageModeShared && !apple)
		RgfxMetalAssertionFailed("-[MTLHeapDescriptorInternal validateWithDevice:]",
		                         @"Heap Descriptor Validation\nShared storage mode disallowed\n");
	if (descriptor == nil || descriptor.size == 0 ||
	    (maxLength != 0 && descriptor.size > maxLength))
		return nil;
	return [RgfxHeap heapWithDescriptor:descriptor device:device serializer:serializer];
}

- (void)rgfxTakeDescriptor:(MTLHeapDescriptor *)descriptor gpuAddress:(uint64_t)gpuAddress
{
	const uint64_t size = static_cast<uint64_t>(descriptor.size);
	_size = size + (kHeapPage - size % kHeapPage) % kHeapPage;
	_options = descriptor.resourceOptions;
	_type = descriptor.type;
	_gpuAddress = gpuAddress;
	if (_type == MTLHeapTypeAutomatic)
		_ranges = std::make_unique<RgfxHeapRanges>(_size);
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state
{
	if (_serializer != nullptr && _objId != RGFX_OBJ_NONE)
		_serializer->setHeapPurgeable(_objId, static_cast<uint64_t>(state));
	return [super setPurgeableState:state];
}

// --- MTLHeap shape -----------------------------------------------------------

- (NSUInteger)size
{
	return static_cast<NSUInteger>(_size);
}

- (MTLHeapType)type
{
	return _type;
}

- (MTLResourceOptions)resourceOptions
{
	return RgfxResolveHazardTracking(_options, MTLResourceHazardTrackingModeUntracked);
}

- (MTLResourceOptions)unfilteredResourceOptions
{
	return self.resourceOptions;
}

- (uint64_t)gpuAddress
{
	return _gpuAddress;
}

- (MTLStorageMode)storageMode
{
	return static_cast<MTLStorageMode>((_options & MTLResourceStorageModeMask) >>
	                                   MTLResourceStorageModeShift);
}

- (MTLCPUCacheMode)cpuCacheMode
{
	return static_cast<MTLCPUCacheMode>((_options & MTLResourceCPUCacheModeMask) >>
	                                    MTLResourceCPUCacheModeShift);
}

- (MTLHazardTrackingMode)hazardTrackingMode
{
	return static_cast<MTLHazardTrackingMode>(
	    (self.resourceOptions & MTLResourceHazardTrackingModeMask) >>
	    MTLResourceHazardTrackingModeShift);
}

- (NSUInteger)usedSize
{
	if (_ranges == nullptr)
		return 0;
	std::lock_guard<std::mutex> hold(_rangesLock);
	return static_cast<NSUInteger>(_ranges->used());
}

- (void *)rgfxContents
{
	return _contents;
}

- (NSUInteger)currentAllocatedSize
{
	return static_cast<NSUInteger>(_size);
}

- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment
{
	if (_ranges == nullptr)
		return 0;
	std::lock_guard<std::mutex> hold(_rangesLock);
	return static_cast<NSUInteger>(_ranges->maxAvailable(alignment));
}

- (void)rgfxGiveRangeAt:(uint64_t)offset size:(uint64_t)size
{
	if (_ranges == nullptr)
		return;
	std::lock_guard<std::mutex> hold(_rangesLock);
	_ranges->give(offset, size);
}

- (BOOL)rgfxTakeRange:(uint64_t)size align:(uint64_t)align offset:(uint64_t *)offset
{
	if (_ranges == nullptr)
		return NO;
	std::lock_guard<std::mutex> hold(_rangesLock);
	return _ranges->take(size, align, offset);
}

static bool rgfxPlacedPastHeap(const char *creator, uint64_t offset, uint64_t size,
                               uint64_t heapSize)
{
	if (offset <= heapSize && size <= heapSize - offset)
		return false;
	char asked[128];
	snprintf(asked, sizeof(asked), "%llu bytes at offset %llu of a heap of %llu",
	         static_cast<unsigned long long>(size), static_cast<unsigned long long>(offset),
	         static_cast<unsigned long long>(heapSize));
	rgfxNoteNil(creator, "past the heap's size", asked);
	return true;
}

- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                             options:(MTLResourceOptions)options
                              offset:(NSUInteger)offset
{
	if (_type != MTLHeapTypePlacement)
		return nil;
	if (rgfxPlacedPastHeap("MTLHeap newBufferWithLength:options:offset:", offset, length, _size))
		return nil;
	RgfxBuffer *buffer = [self rgfxBufferAt:offset length:length options:options];
	[buffer rgfxSetHeapOffset:offset];
	return buffer;
}

- (RgfxBuffer *)rgfxBufferAt:(uint64_t)offset
                      length:(NSUInteger)length
                     options:(MTLResourceOptions)options
{
	RgfxSerializer *ser = [self serializer];
	if (ser == nullptr)
		return nil;
	if (_contents != nullptr && (offset > _size || length > _size - offset))
		return nil;
	RgfxCreated created = ser->createBufferAtOffset([self rgfxObjId], offset, length,
	                                                static_cast<uint32_t>(options));
	if (ser->refused(created))
		return nil;
	void *bufContents = created.contents != nullptr
	                        ? created.contents
	                        : (_contents != nullptr ? _contents + offset : nullptr);
	const uint64_t address = created.gpu_address != 0 ? created.gpu_address : (_gpuAddress + offset);
	RgfxBuffer *buffer = [[RgfxBuffer alloc] initWithObjId:created.obj_id
	                                            gpuAddress:address
	                                                length:length
	                                               options:options
	                                              contents:bufContents
	                                           deallocator:nil
	                                                device:self.device
	                                            serializer:ser];
	[buffer rgfxSetHeap:self];
	return buffer;
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                    offset:(NSUInteger)offset
{
	rgfxNoteProtectionAsk(RgfxProtectionMake::texture, descriptor);
	if (_type != MTLHeapTypePlacement)
		return nil;
	rgfxEndAtInvalidTextureDescriptor(descriptor, self.device);
	rgfxEndAtHeapStorageMismatch(descriptor, self.storageMode, self.device);
	if (rgfxDeviceMakesNoTextureOf(descriptor, self.device))
		return nil;
	RgfxSerializer *ser = [self serializer];
	uint64_t bytes = 0, align = 0;
	const bool memoryless = descriptor.storageMode == MTLStorageModeMemoryless;
	if (!memoryless && ser != nullptr &&
	    ser->heapTextureSizeAndAlign(rgfxTextureDescriptorFromMTL(descriptor), &bytes, &align) &&
	    rgfxPlacedPastHeap("MTLHeap newTextureWithDescriptor:offset:", offset, bytes, _size))
		return nil;
	RgfxTexture *texture = [RgfxTexture textureWithDescriptor:descriptor
	                                                     heap:[self rgfxObjId]
	                                               heapOffset:memoryless ? 0 : offset
	                                                   device:self.device
	                                               serializer:ser];
	[texture rgfxSetHeap:self];
	[texture rgfxSetHeapOffset:memoryless ? 0 : offset];
	return texture;
}

- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options
{
	return [self rgfxPlaceBufferOfLength:length options:options alignment:1];
}

- (id<MTLBuffer>)newBufferWithDescriptor:(id)descriptor
{
	id<RgfxMetalBufferDescriptor> d = descriptor;
	if (d == nil || _ranges == nullptr || ![d respondsToSelector:@selector(length)] ||
	    d.length == 0)
		return nil;
	const bool ownMemory =
	    ([d respondsToSelector:@selector(contents)] && d.contents != nullptr) ||
	    ([d respondsToSelector:@selector(iosurface)] && d.iosurface != nullptr) ||
	    ([d respondsToSelector:@selector(noCopy)] && d.noCopy) ||
	    ([d respondsToSelector:@selector(addressRanges)] && d.addressRanges != nil) ||
	    ([d respondsToSelector:@selector(pinnedGPUAddress)] && d.pinnedGPUAddress != 0) ||
	    ([d respondsToSelector:@selector(parentGPUAddress)] && d.parentGPUAddress != 0) ||
	    ([d respondsToSelector:@selector(placementSparsePageSize)] &&
	     d.placementSparsePageSize != 0);
	if (ownMemory) {
		RGFX_UNSUPPORTED("buffers over memory of their own");
		return nil;
	}
	const uint64_t alignment = [d respondsToSelector:@selector(alignment)] ? d.alignment : 1;
	return [self rgfxPlaceBufferOfLength:d.length options:_options alignment:alignment];
}

- (RgfxBuffer *)rgfxPlaceBufferOfLength:(NSUInteger)length
                                options:(MTLResourceOptions)options
                              alignment:(uint64_t)alignment
{
	id<MTLDevice> device = self.device;
	const uint64_t hostAlign =
	    device != nil ? [device heapBufferSizeAndAlignWithLength:length options:options].align : 0;
	const uint64_t align =
	    std::max<uint64_t>(hostAlign != 0 ? hostAlign : kRgfxHeapBufferAlign, alignment);
	uint64_t offset = 0;
	if ([self serializer] == nullptr || ![self rgfxTakeRange:length align:align offset:&offset])
		return nil;
	RgfxBuffer *buffer = [self rgfxBufferAt:offset length:length options:options];
	if (buffer == nil) {
		[self rgfxGiveRangeAt:offset size:length];
		return nil;
	}
	[buffer rgfxHoldHeapRange:offset size:length];
	return buffer;
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
{
	// A diagnostic of an ask for protection options; the make answers as without them.
	rgfxNoteProtectionAsk(RgfxProtectionMake::texture, descriptor);
	RgfxSerializer *ser = [self serializer];
	if (ser == nullptr || descriptor == nil || _ranges == nullptr)
		return nil;
	rgfxEndAtInvalidTextureDescriptor(descriptor, self.device);
	rgfxEndAtHeapStorageMismatch(descriptor, self.storageMode, self.device);
	if (rgfxDeviceMakesNoTextureOf(descriptor, self.device))
		return nil;
	if (descriptor.storageMode == MTLStorageModeMemoryless) {
		RgfxTexture *texture = [RgfxTexture textureWithDescriptor:descriptor
		                                                     heap:[self rgfxObjId]
		                                               heapOffset:0
		                                                   device:self.device
		                                               serializer:ser];
		[texture rgfxSetHeap:self]; // the texture keeps the heap alive
		return texture;
	}
	const MTLSizeAndAlign sa = rgfxHeapTextureSizeAndAlign(ser, descriptor, [self class], _cmd);
	uint64_t offset = 0;
	if (![self rgfxTakeRange:sa.size align:sa.align offset:&offset])
		return nil;
	RgfxTexture *texture = [RgfxTexture textureWithDescriptor:descriptor
	                                                     heap:[self rgfxObjId]
	                                               heapOffset:offset
	                                                   device:self.device
	                                               serializer:ser];
	if (texture == nil) {
		[self rgfxGiveRangeAt:offset size:sa.size];
		return nil;
	}
	[texture rgfxSetHeap:self];
	[texture rgfxHoldHeapRange:offset size:sa.size];
	return texture;
}

- (NSUInteger)allocatedSize
{
	return static_cast<NSUInteger>(_size);
}

- (uint64_t)memoryPoolId
{
	return 0;
}

- (BOOL)detachBacking
{
	[self doesNotRecognizeSelector:_cmd];
	return NO;
}

- (BOOL)replaceBackingWithRanges:(id)ranges readOnly:(BOOL)readOnly
{
	(void)ranges;
	(void)readOnly;
	[self doesNotRecognizeSelector:_cmd];
	return NO;
}

- (NSString *)formattedDescription:(NSUInteger)indent
{
	using Words = NSString *(*)(NSUInteger);
	static const Words hazardWords =
	    reinterpret_cast<Words>(dlsym(RTLD_DEFAULT, "MTLHazardTrackingModeString"));
	static const Words optionWords =
	    reinterpret_cast<Words>(dlsym(RTLD_DEFAULT, "MTLResourceOptionsString"));
	NSString *pad = [@"\n" stringByPaddingToLength:indent + 4 withString:@" " startingAtIndex:0];
	NSString *type = _type == MTLHeapTypeAutomatic   ? @"MTLHeapTypeAutomatic"
	                 : _type == MTLHeapTypePlacement ? @"MTLHeapTypePlacement"
	                                                 : @"Invalid";
	const MTLCPUCacheMode cache = self.cpuCacheMode;
	NSString *cacheWords = cache == MTLCPUCacheModeDefaultCache    ? @"MTLCPUCacheModeDefaultCache"
	                       : cache == MTLCPUCacheModeWriteCombined ? @"MTLCPUCacheModeWriteCombined"
	                                                               : @"Invalid";
	NSString *storage =
	    self.storageMode == MTLStorageModePrivate ? @"MTLStorageModePrivate" : @"Invalid";
	const MTLHazardTrackingMode hazard = self.hazardTrackingMode;
	const MTLResourceOptions options = self.resourceOptions;
	NSString *hazardText = hazardWords != nullptr ? hazardWords(hazard) : @(hazard).stringValue;
	NSString *optionText = optionWords != nullptr ? optionWords(options) : @(options).stringValue;
	NSArray *fields = @[
		pad, @"label =", self.label ?: @"<none>", pad, @"type =", type, pad, @"size =",
		@(self.size), pad, @"usedSize =", @(self.usedSize), pad, @"cpuCacheMode =", cacheWords,
		pad, @"storageMode =", storage, pad, @"hazardTrackingMode =", hazardText ?: @"", pad,
		@"resourceOptions =", optionText ?: @""
	];
	return [NSString
	    stringWithFormat:@"%@%@", [super description], [fields componentsJoinedByString:@" "]];
}

- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size
{
	(void)size;
	RGFX_UNSUPPORTED("ray tracing");
	return nil;
}

- (id<MTLAccelerationStructure>)newAccelerationStructureWithDescriptor:
    (MTLAccelerationStructureDescriptor *)descriptor
{
	(void)descriptor;
	RGFX_UNSUPPORTED("ray tracing");
	return nil;
}

- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size
                                                          offset:(NSUInteger)offset
{
	(void)size;
	(void)offset;
	RGFX_UNSUPPORTED("ray tracing");
	return nil;
}

- (id<MTLAccelerationStructure>)newAccelerationStructureWithDescriptor:
                                    (MTLAccelerationStructureDescriptor *)descriptor
                                                                offset:(NSUInteger)offset
{
	(void)descriptor;
	(void)offset;
	RGFX_UNSUPPORTED("ray tracing");
	return nil;
}

- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size
                                                   resourceIndex:(NSUInteger)index
{
	(void)size;
	(void)index;
	RGFX_UNSUPPORTED("ray tracing");
	return nil;
}

@end
