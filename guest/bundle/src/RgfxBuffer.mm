/*
 * RgfxBuffer: direct in-process dual-ABI MTLBuffer wrapper (RgfxBuffer.h).
 */

#import "RgfxBuffer.h"
#import "RgfxMetalError.h"
#import "RgfxMetalPrivate.h"
#import "RgfxProtectionAsks.h"
#import "RgfxTexture.h"
#import "RgfxUnsupported.h"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <os/lock.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

#include "RgfxLog.hpp"
#include "RgfxManagedLayout.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxSlabs.hpp"

namespace {

constexpr uint64_t kRgfxGuestPage = 0x1000;
constexpr MTLResourceOptions kBit24 = 1u << 24;

NSUInteger rgfxPagesSpanned(const void *pointer, NSUInteger length)
{
	const uint64_t start = reinterpret_cast<uintptr_t>(pointer) & (kRgfxGuestPage - 1);
	return static_cast<NSUInteger>((start + length + kRgfxGuestPage - 1) & ~(kRgfxGuestPage - 1));
}

// Metal's validation of a texture over a buffer's bytes, by the public form and the linear SPI
// alike, ends the process at more than one level, with these words, on the AMD 5300M, the Intel
// 630 and the M3 Max (dgpu-oracle.md, Q11 and Q52), and so does the bundle, sending nothing.
void rgfxEndAtLinearLevels(MTLTextureDescriptor *descriptor)
{
	if (descriptor == nil || descriptor.mipmapLevelCount <= 1)
		return;
	RgfxMetalAssertionFailed(
	    "_mtlValidateStrideTextureParameters",
	    [NSString stringWithFormat:@"Texture Descriptor Validation\nLinear texture: cannot be "
	                               @"mipmapped, mipmapLevelCount (%lu) disallowed\n",
	                               (unsigned long)descriptor.mipmapLevelCount]);
}

// Metal's validation of a texture over a buffer's bytes ends the process at rows of fewer bytes
// than its texels', 0 among them, with these words: at a texture buffer on the AMD 5300M, the
// Intel 630 and the M3 Max; at a 2D texture, by the public form and the linear SPI, and at a
// linear 2D array on the Intel and the M3, where the AMD answers nil (`oracle_aborts`,
// dgpu-oracle.md Q52). The bundle ends the process at each, an answer inside the three's on
// either guest, sending nothing. A format of blocks of more than one texel goes on (answered on
// its own).
void rgfxEndAtShortRows(MTLTextureDescriptor *descriptor, NSUInteger bytesPerRow)
{
	RgfxFormatBlock block = {};
	if (descriptor == nil ||
	    !rgfxPixelFormatBlock(static_cast<uint32_t>(descriptor.pixelFormat), &block) || !block.linear)
		return;
	const uint64_t rowBytes = static_cast<uint64_t>(descriptor.width) * block.bytes;
	if (bytesPerRow >= rowBytes)
		return;
	RgfxMetalAssertionFailed(
	    "_mtlValidateStrideTextureParameters",
	    [NSString stringWithFormat:@"Texture Descriptor Validation\nLinear texture: bytesPerRow (%lu) "
	                               @"must be greater or equal to (%llu) bytes\n",
	                               (unsigned long)bytesPerRow, (unsigned long long)rowBytes]);
}

bool rgfxMappedReadable(const void *p, size_t length, bool *writable)
{
	*writable = true;
	mach_vm_address_t at = reinterpret_cast<uintptr_t>(p);
	const mach_vm_address_t end = at + length;
	if (end < at)
		return false;
	while (at < end) {
		mach_vm_address_t base = at;
		mach_vm_size_t size = 0;
		vm_region_basic_info_data_64_t info = {};
		mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
		mach_port_t object = MACH_PORT_NULL;
		kern_return_t kr = mach_vm_region(mach_task_self(), &base, &size, VM_REGION_BASIC_INFO_64,
		                                  reinterpret_cast<vm_region_info_t>(&info), &count,
		                                  &object);
		if (object != MACH_PORT_NULL)
			mach_port_deallocate(mach_task_self(), object);
		if (kr != KERN_SUCCESS || base > at || (info.protection & VM_PROT_READ) == 0)
			return false;
		if ((info.protection & VM_PROT_WRITE) == 0)
			*writable = false;
		at = base + size;
	}
	return true;
}

bool rgfxCpuStorage(MTLResourceOptions options)
{
	const NSUInteger mode = (options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift;
	return mode == MTLStorageModeShared || mode == MTLStorageModeManaged;
}

NSString *rgfxLinearTypeName(MTLTextureType type)
{
	switch (type) {
	case MTLTextureType1D:
		return @"MTLTextureType1D";
	case MTLTextureType1DArray:
		return @"MTLTextureType1DArray";
	case MTLTextureType2DArray:
		return @"MTLTextureType2DArray";
	case MTLTextureType2DMultisample:
		return @"MTLTextureType2DMultisample";
	case MTLTextureTypeCube:
		return @"MTLTextureTypeCube";
	case MTLTextureTypeCubeArray:
		return @"MTLTextureTypeCubeArray";
	case MTLTextureType3D:
		return @"MTLTextureType3D";
	case MTLTextureType2DMultisampleArray:
		return @"MTLTextureType2DMultisampleArray";
	default:
		return nil;
	}
}

[[noreturn]] void rgfxLinearTypeDies(MTLTextureDescriptor *descriptor, NSString *type,
                                     NSString *allowed)
{
	NSMutableString *words = [NSMutableString stringWithString:@"Texture Descriptor Validation\n"];
	if (descriptor.depth != 1) {
		[words appendFormat:@"Linear texture: must have depth == 1, depth (%lu) disallowed\n",
		                    (unsigned long)descriptor.depth];
	}
	[words appendFormat:@"Linear texture: must be of type %@, textureType (%@) disallowed\n",
	                    allowed, type];
	RgfxMetalAssertionFailed("_mtlValidateStrideTextureParameters", words);
}

constexpr uint64_t kRgfxAllocationGranule = 16384;
constexpr uint64_t kRgfxApplePool = 131072;

bool rgfxTexelsPastAllocation(uint64_t length, uint64_t offset, uint64_t bytesPerRow,
                              uint64_t height, uint64_t rowBytes, uint64_t slices, bool array,
                              uint64_t hostAllocation, uint64_t appleAllocation)
{
	using wide = unsigned __int128;
	const wide rows = std::max<uint64_t>(1, height);
	const wide count = std::max<uint64_t>(1, slices);
	const wide image = static_cast<wide>(bytesPerRow) * rows;
	const wide pitch = array ? (image + 127) / 128 * 128 : image;
	const wide texelsEnd = offset + pitch * (count - 1) + bytesPerRow * (rows - 1) + rowBytes;
	const wide end = array ? offset + pitch * count : texelsEnd;
	if (appleAllocation != 0 && end > appleAllocation)
		return true;
	if (texelsEnd <= length || length < kRgfxAllocationGranule)
		return false;
	return end > hostAllocation;
}

void rgfxOwesEscapeNote(RgfxBuffer *buffer, MTLResourceOptions options, RgfxSerializer *serializer)
{
	if (buffer != nil &&
	    (options & MTLResourceStorageModeMask) != MTLResourceStorageModeManaged &&
	    serializer->carriesBufferEscaped())
		__atomic_store_n(&buffer->_rgfxEscape, 1, __ATOMIC_RELAXED);
}

} // namespace

@interface RgfxBuffer () <RgfxMetalBufferInternals>
@end

@implementation RgfxBuffer {
	uint64_t _gpuAddress;
	NSUInteger _length;
	MTLResourceOptions _options;
	void *_contents;
	void (^_hostDeallocator)(void);
	NSUInteger _allocatedSize;
	BOOL _noCopy;
	os_unfair_lock _escapeLock;
}

+ (instancetype)bufferWithLength:(NSUInteger)length
                         options:(MTLResourceOptions)options
                          device:(id<MTLDevice>)device
                      serializer:(RgfxSerializer *)serializer
{
	if (serializer == nullptr || length == 0)
		return nil;
	RgfxCreated created = serializer->createBuffer(length, static_cast<uint32_t>(options));
	if (serializer->refused(created))
		return nil;
	RgfxBuffer *buffer = [[RgfxBuffer alloc] initWithObjId:created.obj_id
	                                            gpuAddress:created.gpu_address
	                                                length:length
	                                               options:options
	                                              contents:created.contents
	                                           deallocator:nil
	                                                device:device
	                                            serializer:serializer];
	if (buffer != nil)
		buffer->_allocatedSize = rgfxPagesSpanned(nullptr, length);
	return buffer;
}

+ (instancetype)bufferForDeviceWithLength:(NSUInteger)length
                                  options:(MTLResourceOptions)options
                                    bytes:(const void *)bytes
                                maxLength:(NSUInteger)maxLength
                                    slabs:(RgfxSlabs *)slabs
                                   device:(id<MTLDevice>)device
                               serializer:(RgfxSerializer *)serializer
{
	if (length == 0 || (maxLength != 0 && length > maxLength) || RgfxMakesNoResourceOf(options) ||
	    serializer == nullptr)
		return nil;
	if (!rgfxCpuStorage(options)) {
		if (bytes != nullptr)
			return nil;
		return [RgfxBuffer bufferWithLength:length
		                            options:options
		                             device:device
		                         serializer:serializer];
	}

	const NSUInteger storage =
	    (options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift;
	if (slabs != nullptr && storage == MTLStorageModeShared) {
		const uint32_t resolved = static_cast<uint32_t>(
		    RgfxResolveHazardTracking(options, MTLResourceHazardTrackingModeTracked));
		RgfxSlabs::Range range;
		if (slabs->take(length, resolved, bytes != nullptr ? length : 0, &range)) {
			if (bytes != nullptr)
				std::memcpy(range.contents, bytes, length);
			RgfxSlabSource::Made made;
			if (!slabs->makeBuffer(range, length, static_cast<uint32_t>(options), &made)) {
				slabs->give(range);
				return nil;
			}
			RgfxBuffer *buffer = [[RgfxBuffer alloc] initWithObjId:made.objId
			                                            gpuAddress:made.gpuAddress
			                                                length:length
			                                               options:options
			                                              contents:range.contents
			                                           deallocator:^{ slabs->give(range); }
			                                                device:device
			                                            serializer:serializer];
			if (buffer != nil)
				buffer->_allocatedSize = range.size;
			return buffer;
		}
	}

	// Direct allocation from M2vApi::buffer_create (Managed buffers and Shared buffers > 1 MiB).
	RgfxCreated created = serializer->createBuffer(length, static_cast<uint32_t>(options));
	if (serializer->refused(created) || created.contents == nullptr) {
		if (created.obj_id != RGFX_OBJ_NONE)
			serializer->destroy(created.obj_id);
		return nil;
	}
	if (bytes != nullptr) {
		std::memcpy(created.contents, bytes, length);
		if (storage == MTLStorageModeManaged)
			serializer->bufferDidModifyRange(created.obj_id, 0, length);
	}
	RgfxBuffer *buffer = [[RgfxBuffer alloc] initWithObjId:created.obj_id
	                                            gpuAddress:created.gpu_address
	                                                length:length
	                                               options:options
	                                              contents:created.contents
	                                           deallocator:nil
	                                                device:device
	                                            serializer:serializer];
	if (buffer != nil)
		buffer->_allocatedSize = rgfxPagesSpanned(nullptr, length);
	return buffer;
}

+ (instancetype)bufferWithBytesNoCopy:(void *)pointer
                               length:(NSUInteger)length
                              options:(MTLResourceOptions)options
                          deallocator:(void (^)(void *, NSUInteger))deallocator
                            maxLength:(NSUInteger)maxLength
                                slabs:(RgfxSlabs *)slabs
                               device:(id<MTLDevice>)device
                           serializer:(RgfxSerializer *)serializer
{
	if (length == 0 || (maxLength != 0 && length > maxLength) || !rgfxCpuStorage(options) ||
	    serializer == nullptr)
		return nil;

	void (^appDeallocator)(void *, NSUInteger) = [deallocator copy];

	if (pointer == nullptr) {
		RgfxBuffer *owned = [RgfxBuffer bufferForDeviceWithLength:length
		                                                  options:options
		                                                    bytes:nullptr
		                                                maxLength:maxLength
		                                                    slabs:slabs
		                                                   device:device
		                                               serializer:serializer];
		if (owned != nil) {
			owned->_noCopy = YES;
			if (appDeallocator != nil) {
				void (^prev)(void) = owned->_hostDeallocator;
				owned->_hostDeallocator = ^{
					if (prev != nil)
						prev();
					appDeallocator(nullptr, length);
				};
			}
		}
		return owned;
	}

	bool writable = true;
	if (!rgfxMappedReadable(pointer, length, &writable))
		return nil;

	const MTLResourceOptions hostOptions = writable ? options : (options | kBit24);
	std::function<void()> deallocFn;
	if (appDeallocator != nil) {
		deallocFn = [appDeallocator, pointer, length]() { appDeallocator(pointer, length); };
	}

	RgfxCreated created =
	    serializer->createBufferNoCopy(pointer, length, static_cast<uint32_t>(hostOptions),
	                                   UINT64_MAX, std::move(deallocFn));
	if (serializer->refused(created))
		return nil;

	RgfxBuffer *buffer = [[RgfxBuffer alloc] initWithObjId:created.obj_id
	                                            gpuAddress:created.gpu_address
	                                                length:length
	                                               options:options
	                                              contents:pointer
	                                           deallocator:nil
	                                                device:device
	                                            serializer:serializer];
	if (buffer != nil) {
		buffer->_allocatedSize = rgfxPagesSpanned(pointer, length);
		buffer->_noCopy = YES;
		rgfxOwesEscapeNote(buffer, options, serializer);
	}
	return buffer;
}

- (instancetype)initWithObjId:(uint64_t)objId
                   gpuAddress:(uint64_t)gpuAddress
                       length:(NSUInteger)length
                      options:(MTLResourceOptions)options
                     contents:(void *)contents
                  deallocator:(void (^)(void))deallocator
                       device:(id<MTLDevice>)device
                   serializer:(RgfxSerializer *)serializer
{
	self = [super initWithObjId:objId device:device serializer:serializer];
	if (self) {
		_rgfxTracksInFlight = 1;
		_gpuAddress = gpuAddress;
		_length = length;
		_options = options;
		_contents = contents;
		_hostDeallocator = [deallocator copy];
		_escapeLock = OS_UNFAIR_LOCK_INIT;
	}
	return self;
}

- (void)dealloc
{
	void (^deallocator)(void) = _hostDeallocator;
	if (deallocator == nil) {
		[self rgfxRetireThen:nullptr];
		return;
	}
	[self rgfxRetireThen:[deallocator] { deallocator(); }];
}

// --- MTLBuffer ---------------------------------------------------------------

- (void *)contents
{
	return _contents;
}

- (NSUInteger)length
{
	return _length;
}

- (NSUInteger)allocatedSize
{
	return _allocatedSize != 0 ? _allocatedSize : _length;
}

- (uint64_t)gpuAddress
{
	RgfxEscapes(self, RGFX_BUFFER_ESCAPED_GPU_ADDRESS);
	return __atomic_load_n(&_gpuAddress, __ATOMIC_RELAXED);
}

- (BOOL)rgfxNoteEscape:(uint32_t)kind
{
	os_unfair_lock_lock(&_escapeLock);
	bool gone = __atomic_load_n(&_rgfxEscape, __ATOMIC_RELAXED) == 0;
	if (!gone && _serializer != nullptr && _serializer->bufferEscaped(_objId, kind)) {
		__atomic_store_n(&_rgfxEscape, 0, __ATOMIC_RELEASE);
		gone = true;
	}
	os_unfair_lock_unlock(&_escapeLock);
	return gone ? YES : NO;
}

- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state
{
	if (_noCopy || self.heap != nil)
		return MTLPurgeableStateNonVolatile;
	if (_serializer != nullptr && _objId != RGFX_OBJ_NONE)
		_serializer->setBufferPurgeable(_objId, static_cast<uint64_t>(state));
	return [super setPurgeableState:state];
}

- (MTLResourceOptions)resourceOptions
{
	id<MTLHeap> heap = self.heap;
	const MTLResourceOptions modes = MTLResourceCPUCacheModeMask | MTLResourceStorageModeMask |
	                                 MTLResourceHazardTrackingModeMask;
	return heap != nil
	           ? heap.resourceOptions
	           : RgfxResolveHazardTracking(_options & modes, MTLResourceHazardTrackingModeTracked);
}

- (MTLResourceOptions)unfilteredResourceOptions
{
	id<MTLHeap> heap = self.heap;
	return heap != nil ? heap.resourceOptions : _options;
}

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

RGFX_RESOURCE_SPI

- (void *)virtualAddress
{
	if (_contents == nullptr && self.heap != nil)
		return reinterpret_cast<void *>(static_cast<uintptr_t>(self.rgfxHeapPlacement));
	return _contents;
}

- (void)didModifyRange:(NSRange)range
{
	if ([self storageMode] != MTLStorageModeManaged || _serializer == nullptr || range.length == 0)
		return;
	_serializer->bufferDidModifyRange([self rgfxObjId], range.location, range.length);
}

- (uint64_t)rgfxRangeObjId
{
	if ([self storageMode] != MTLStorageModeManaged || _serializer == nullptr)
		return 0;
	return [self rgfxObjId];
}

- (BOOL)rgfxOverCallerBytes
{
	return _noCopy;
}

- (uint64_t)rgfxHostAllocation
{
	id<MTLHeap> heap = self.heap;
	if (heap != nil)
		return heap.size;
	const uint64_t g = kRgfxAllocationGranule;
	return (_length + g - 1) / g * g;
}

- (uint64_t)rgfxAppleAllocation
{
	id<MTLHeap> heap = self.heap;
	if (heap != nil)
		return heap.size;
	const uint64_t g = kRgfxAllocationGranule;
	if (_noCopy) {
		const uint64_t start = reinterpret_cast<uintptr_t>(_contents) & (g - 1);
		return (start + _length + g - 1) / g * g;
	}
	return _length < g ? kRgfxApplePool : (_length + g - 1) / g * g;
}

- (BOOL)rgfxPastAllocation:(MTLTextureDescriptor *)descriptor
                    offset:(NSUInteger)offset
               bytesPerRow:(NSUInteger)bytesPerRow
{
	RgfxFormatBlock block = {};
	if (descriptor == nil ||
	    !rgfxPixelFormatBlock(static_cast<uint32_t>(descriptor.pixelFormat), &block) ||
	    !block.linear)
		return NO;
	const bool array = descriptor.textureType == MTLTextureType2DArray;
	const uint64_t rowBytes = static_cast<uint64_t>(descriptor.width) * block.bytes;
	const uint64_t apple = rgfxAppleGPU(self.device) ? [self rgfxAppleAllocation] : 0;
	if (!rgfxTexelsPastAllocation([self length], offset, bytesPerRow, descriptor.height, rowBytes,
	                              array ? descriptor.arrayLength : 1, array,
	                              [self rgfxHostAllocation], apple))
		return NO;
	static std::atomic<bool> logged{false};
	if (!logged.exchange(true)) {
		rgfxLogLine(@"RGFX: a texture of type %lu over buffer 0x%llx of %lu bytes past its "
		            @"allocation (offset %lu, %lu bytes a row, %lu x %lu%s): answered nil",
		            (unsigned long)descriptor.textureType, (unsigned long long)[self rgfxObjId],
		            (unsigned long)[self length], (unsigned long)offset, (unsigned long)bytesPerRow,
		            (unsigned long)descriptor.width, (unsigned long)descriptor.height,
		            apple != 0 ? ", an Apple GPU's rules" : "");
	}
	return YES;
}

- (BOOL)rgfxAtLinearAlignment:(MTLTextureDescriptor *)descriptor
                       offset:(NSUInteger)offset
                  bytesPerRow:(NSUInteger)bytesPerRow
{
	if (descriptor == nil || descriptor.textureType == MTLTextureTypeTextureBuffer)
		return YES;
	id<MTLDevice> device = self.device;
	const NSUInteger alignment =
	    [device respondsToSelector:@selector(rgfxLinearTextureAlignmentForPixelFormat:)]
	        ? [(id<RgfxLinearAlignmentSource>)device
	              rgfxLinearTextureAlignmentForPixelFormat:descriptor.pixelFormat]
	        : [device minimumLinearTextureAlignmentForPixelFormat:descriptor.pixelFormat];
	if (alignment <= 1 || (offset % alignment == 0 && bytesPerRow % alignment == 0))
		return YES;
	os_log_debug(rgfxLog(),
	             "RGFX: a texture over buffer 0x%llx at offset %lu, %lu bytes a row (format %lu): "
	             "not at the device's linear texture alignment, %lu: answered nil",
	             (unsigned long long)[self rgfxObjId], (unsigned long)offset,
	             (unsigned long)bytesPerRow, (unsigned long)descriptor.pixelFormat,
	             (unsigned long)alignment);
	return NO;
}

- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                    offset:(NSUInteger)offset
                               bytesPerRow:(NSUInteger)bytesPerRow
{
	rgfxNoteProtectionAsk(RgfxProtectionMake::texture, descriptor);
	rgfxEndAtInvalidTextureDescriptor(descriptor, self.device);
	rgfxEndAtLinearDepthStencil(descriptor, self.device);
	rgfxEndAtLinearLevels(descriptor);
	if (descriptor != nil && descriptor.textureType != MTLTextureType2D &&
	    descriptor.textureType != MTLTextureTypeTextureBuffer) {
		NSString *type = rgfxLinearTypeName(descriptor.textureType);
		if (type != nil)
			rgfxLinearTypeDies(descriptor, type, @"MTLTextureType2D");
		return nil;
	}
	if (descriptor != nil) {
		const uint64_t f = descriptor.pixelFormat;
		if (rgfxBlockCompressedFormat(f, self.device) ||
		    rgfxDeviceMakesNoTextureOf(descriptor, self.device, /*overBuffer=*/true))
			return nil;
	}
	rgfxEndAtShortRows(descriptor, bytesPerRow);
	if ([self rgfxPastAllocation:descriptor offset:offset bytesPerRow:bytesPerRow])
		return nil;
	if (![self rgfxAtLinearAlignment:descriptor offset:offset bytesPerRow:bytesPerRow])
		return nil;
	return [RgfxTexture textureWithDescriptor:descriptor
	                                   buffer:self
	                                   offset:offset
	                              bytesPerRow:bytesPerRow
	                                   device:self.device
	                               serializer:[self serializer]];
}

- (id<MTLTexture>)newTiledTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                         offset:(NSUInteger)offset
                                    bytesPerRow:(NSUInteger)bytesPerRow
{
	if (descriptor == nil)
		return nil;
	rgfxEndAtInvalidTextureDescriptor(descriptor, self.device);
	if (descriptor.storageMode != MTLStorageModeManaged &&
	    descriptor.storageMode != MTLStorageModeShared &&
	    descriptor.storageMode != MTLStorageModePrivate)
		return nil;
	const MTLStorageMode under = [self storageMode];
	if (under != MTLStorageModeShared &&
	    !(under == MTLStorageModeManaged && [self.device hasUnifiedMemory]))
		return nil;
	if (descriptor.textureType != MTLTextureType2D)
		return nil;
	RgfxFormatBlock block = {};
	if (rgfxPixelFormatBlock(static_cast<uint32_t>(descriptor.pixelFormat), &block) &&
	    block.linear && descriptor.height > 0) {
		const unsigned __int128 needs =
		    static_cast<unsigned __int128>(offset) +
		    static_cast<unsigned __int128>(bytesPerRow) * (descriptor.height - 1) +
		    static_cast<unsigned __int128>(descriptor.width) * block.bytes;
		if (needs > [self length])
			return nil;
	}
	MTLTextureDescriptor *ofBuffer = [descriptor copy];
	ofBuffer.storageMode = under;
	return [RgfxTexture textureWithDescriptor:ofBuffer
	                                   buffer:self
	                                   offset:offset
	                              bytesPerRow:bytesPerRow
	                                   device:self.device
	                               serializer:[self serializer]];
}

- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bytesPerRow
                                   bytesPerImage:(NSUInteger)bytesPerImage
{
	if (descriptor == nil)
		return nil;
	rgfxEndAtInvalidTextureDescriptor(descriptor, self.device);
	rgfxEndAtLinearDepthStencil(descriptor, self.device);
	const MTLTextureType type = descriptor.textureType;
	const bool made = type == MTLTextureType2D || type == MTLTextureType2DArray ||
	                  type == MTLTextureTypeTextureBuffer;
	if (!made && rgfxLinearTypeName(type) != nil) {
		rgfxLinearTypeDies(descriptor, rgfxLinearTypeName(type),
		                   @"MTLTextureType2D or linear MTLTextureType2DArray");
	}
	if (!made)
		return nil;
	rgfxEndAtLinearLevels(descriptor);
	rgfxEndAtShortRows(descriptor, bytesPerRow);
	if ([self rgfxPastAllocation:descriptor offset:offset bytesPerRow:bytesPerRow])
		return nil;
	if (![self rgfxAtLinearAlignment:descriptor offset:offset bytesPerRow:bytesPerRow])
		return nil;
	return [RgfxTexture linearTextureWithDescriptor:descriptor
	                                         buffer:self
	                                         offset:offset
	                                    bytesPerRow:bytesPerRow
	                                  bytesPerImage:bytesPerImage
	                                         device:self.device
	                                     serializer:[self serializer]];
}

- (uint64_t)resourceSize
{
	id<MTLHeap> heap = self.heap;
	return heap != nil ? heap.size : self.allocatedSize;
}

- (IOSurfaceRef)iosurface
{
	return nullptr;
}

- (IOSurfaceRef)_aneIOSurface
{
	return nullptr;
}

- (MTLBufferSparseTier)sparseBufferTier
{
	return MTLBufferSparseTierNone;
}

- (id<MTLBuffer>)remoteStorageBuffer
{
	return nil;
}

- (void)addDebugMarker:(NSString *)marker range:(NSRange)range
{
	(void)marker;
	(void)range;
}

- (void)removeAllDebugMarkers
{
}

- (id<MTLBuffer>)newRemoteBufferViewForDevice:(id<MTLDevice>)device
{
	(void)device;
	RGFX_UNSUPPORTED("remote buffer views");
	return nil;
}

- (id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor
                                  offset:(NSUInteger)offset
                                   error:(__autoreleasing NSError **)error
{
	(void)descriptor;
	(void)offset;
	RGFX_UNSUPPORTED_ERROR(error, "tensors");
	return nil;
}

// Inside the class's implementation, for its _contents, which -contents answers: no message, so
// ARC neither retains nor autoreleases the buffer (RgfxBuffer.h). Another object's -contents is
// sent through a variable of precise lifetime, which ARC does not extend either.
void *RgfxBufferContents(__unsafe_unretained id<MTLBuffer> buffer)
{
	if (buffer == nil)
		return nullptr;
	if ([buffer isKindOfClass:[RgfxBuffer class]])
		return ((RgfxBuffer *)buffer)->_contents;
	NS_VALID_UNTIL_END_OF_SCOPE id<MTLBuffer> held = buffer;
	return [held contents];
}

@end
