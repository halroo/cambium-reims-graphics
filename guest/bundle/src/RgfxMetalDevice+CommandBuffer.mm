/*
 * RgfxMetalDevice (CommandBuffer): direct in-process dual-ABI command queue factory.
 */

#import "RgfxMetalDevice+CommandBuffer.h"

#import "RgfxCommandObjects.h"

#include "RgfxSerializer.hpp"
#include "RgfxSlabs.hpp"

@implementation RgfxMetalDevice (CommandBuffer)

- (nullable id<MTLCommandQueue>)newCommandQueue
{
	return [self newCommandQueueWithMaxCommandBufferCount:0];
}

- (nullable id<MTLCommandQueue>)newCommandQueueWithDescriptor:(MTLCommandQueueDescriptor *)descriptor
{
	id<MTLCommandQueue> queue =
	    [self newCommandQueueWithMaxCommandBufferCount:descriptor.maxCommandBufferCount];
	if (queue != nil)
		[(RgfxCommandQueue *)queue rgfxTakeDescriptor:descriptor];
	return queue;
}

- (nullable id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:
    (NSUInteger)maxCommandBufferCount
{
	RgfxSerializer *ser = [self serializer];
	if (ser == nullptr)
		return nil;
	RgfxCommandQueue *queue = [RgfxCommandQueue queueWithMaxCount:maxCommandBufferCount
	                                                       device:self
	                                                   serializer:ser];
	// Idle placement heaps can be the last resources of a lost device.
	// Reclaim only unused slabs and retry once if that released memory.
	if (queue == nil && [self slabs] != nullptr && [self slabs]->reclaim())
		queue = [RgfxCommandQueue queueWithMaxCount:maxCommandBufferCount
		                                     device:self
		                                 serializer:ser];
	if (queue == nil)
		return nil;
	queue.slabs = [self slabs];
	const RgfxCaps *caps = [self caps];
	queue.uploadsManaged = caps != nullptr && caps->valid() && ![self hasUnifiedMemory];
	return queue;
}

@end
