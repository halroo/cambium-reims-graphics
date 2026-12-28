/*
 * RgfxIOSurface: see RgfxIOSurface.h. Direct in-process dual-ABI implementation.
 */

#import "RgfxIOSurface.h"

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "RgfxEncoder.hpp"
#include "RgfxLog.hpp"
#include "RgfxLogOnce.hpp"
#include "RgfxManagedLayout.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxUnixRuntime.hpp"

// Process-wide, one word per field in declaration order. With the process stopped,
// use LLDB's "image lookup -s rgfxIOSurfaceLifetime", then "memory write -s 8 <addr> 1"
// to count new calls and "memory read -f unsigned -s 8 -c 7 <addr>" to sample.
// Writing 0 stops adding new calls. Existing holds still count their releases. Take
// deltas across samples instead of clearing the counters while releases can arrive.
// These count direct texture calls (including cache hits), not distinct backings.
struct RgfxIOSurfaceLifetime {
	std::atomic<uint64_t> enabled{0};
	std::atomic<uint64_t> importRetains{0};
	std::atomic<uint64_t> importReleases{0}; // Includes synchronous cleanup on registration failure.
	std::atomic<uint64_t> wrapperRetains{0};
	std::atomic<uint64_t> wrapperReleases{0};
	std::atomic<uint64_t> createRefused{0};
	std::atomic<uint64_t> wrapperInitFailed{0};
};
static_assert(std::atomic<uint64_t>::is_always_lock_free);
static_assert(sizeof(RgfxIOSurfaceLifetime) == 7 * sizeof(uint64_t));

extern "C" {
alignas(64) __attribute__((visibility("default"))) RgfxIOSurfaceLifetime rgfxIOSurfaceLifetime;
size_t IOSurfaceGetOffsetOfPlane(IOSurfaceRef buffer, size_t planeIndex);
}

namespace {

// IOSurfaceGetBaseAddress(s) returns the plane-0 data pointer (vma_base + plane0_offset).
// Plane offsets, allocSize, and DMA-BUF offsets are all measured from the unadjusted VMA base.
void *unadjustedSurfaceBase(IOSurfaceRef s, uint64_t allocSize)
{
	void *p0 = IOSurfaceGetBaseAddress(s);
	if (p0 == nullptr)
		return nullptr;
	const uint64_t off0 = static_cast<uint64_t>(IOSurfaceGetOffsetOfPlane(s, 0));
	const uintptr_t addr0 = reinterpret_cast<uintptr_t>(p0);
	if (off0 == 0 || off0 > allocSize || addr0 <= off0)
		return p0;
	return reinterpret_cast<void *>(addr0 - static_cast<uintptr_t>(off0));
}

struct PlaneShape {
	uint64_t rowBytes = 0;
	uint64_t rows = 0;
	uint64_t bytesPerElement = 0;
	uint64_t elementWidth = 0;
	uint64_t elementHeight = 0;
	uint64_t offset = 0;
};

bool planeShape(IOSurfaceRef s, size_t plane, uintptr_t baseAddr, uint64_t allocSize,
                PlaneShape *out)
{
	const size_t planes = IOSurfaceGetPlaneCount(s);
	size_t height = 0;
	void *planePtr = nullptr;
	if (planes == 0) {
		if (plane != 0)
			return false;
		out->rowBytes = IOSurfaceGetBytesPerRow(s);
		height = IOSurfaceGetHeight(s);
		out->bytesPerElement = IOSurfaceGetBytesPerElement(s);
		out->elementWidth = IOSurfaceGetElementWidth(s);
		out->elementHeight = IOSurfaceGetElementHeight(s);
		planePtr = IOSurfaceGetBaseAddress(s);
	} else {
		if (plane >= planes)
			return false;
		out->rowBytes = IOSurfaceGetBytesPerRowOfPlane(s, plane);
		height = IOSurfaceGetHeightOfPlane(s, plane);
		out->bytesPerElement = IOSurfaceGetBytesPerElementOfPlane(s, plane);
		out->elementWidth = IOSurfaceGetElementWidthOfPlane(s, plane);
		out->elementHeight = IOSurfaceGetElementHeightOfPlane(s, plane);
		planePtr = IOSurfaceGetBaseAddressOfPlane(s, plane);
	}
	const uintptr_t at = reinterpret_cast<uintptr_t>(planePtr);
	if (baseAddr == 0 || at < baseAddr)
		return false;
	out->offset = static_cast<uint64_t>(at - baseAddr);
	const uint64_t eh = std::max<uint64_t>(out->elementHeight, 1);
	out->rows = (height + eh - 1) / eh;
	if (out->rowBytes == 0 || out->rows == 0)
		return false;
	if (out->offset > allocSize || out->rowBytes * out->rows > allocSize - out->offset)
		return false;
	return true;
}

struct SurfaceCpuSpan {
	uint64_t row;
	uint64_t byte;
	uint64_t rows;
	uint64_t bytes;
};

bool cpuSpan(MTLPixelFormat format, const PlaneShape &s, MTLRegion region, SurfaceCpuSpan *span)
{
	RgfxFormatBlock b = {};
	if (!rgfxPixelFormatBlock(static_cast<uint32_t>(format), &b))
		return false;
	const uint64_t x = region.origin.x / b.width;
	const uint64_t y = region.origin.y / b.height;
	const uint64_t across = (region.origin.x + region.size.width + b.width - 1) / b.width - x;
	const uint64_t down = (region.origin.y + region.size.height + b.height - 1) / b.height - y;
	if (y + down > s.rows || (x + across) * b.bytes > s.rowBytes)
		return false;
	*span = {y, x * b.bytes, down, across * b.bytes};
	return true;
}

uint32_t ycbcrMatrix(IOSurfaceRef s)
{
	CFTypeRef value = IOSurfaceCopyValue(s, CFSTR("IOSurfaceYCbCrMatrix"));
	if (value == nullptr)
		return RGFX_YCBCR_MATRIX_NONE;
	static const struct {
		CFStringRef name;
		uint32_t code;
	} kMatrices[] = {
	    {CFSTR("ITU_R_601_4"), RGFX_YCBCR_MATRIX_ITU_R_601_4},
	    {CFSTR("ITU_R_709_2"), RGFX_YCBCR_MATRIX_ITU_R_709_2},
	    {CFSTR("ITU_R_2020"), RGFX_YCBCR_MATRIX_ITU_R_2020},
	    {CFSTR("SMPTE_240M_1995"), RGFX_YCBCR_MATRIX_SMPTE_240M_1995},
	    {CFSTR("DCI_P3"), RGFX_YCBCR_MATRIX_DCI_P3},
	    {CFSTR("P3_D65"), RGFX_YCBCR_MATRIX_P3_D65},
	};
	uint32_t code = RGFX_YCBCR_MATRIX_OTHER;
	if (CFGetTypeID(value) == CFStringGetTypeID()) {
		for (const auto &m : kMatrices) {
			if (CFEqual(value, m.name)) {
				code = m.code;
				break;
			}
		}
	}
	CFRelease(value);
	return code;
}

RgfxTextureDescriptor wireDescriptor(MTLTextureDescriptor *d)
{
	RgfxTextureDescriptor out = {};
	out.pixel_format = static_cast<uint32_t>(d.pixelFormat);
	out.texture_type = static_cast<uint32_t>(d.textureType);
	out.width = static_cast<uint32_t>(d.width);
	out.height = static_cast<uint32_t>(d.height);
	out.depth = static_cast<uint32_t>(d.depth);
	out.mipmap_level_count = static_cast<uint32_t>(d.mipmapLevelCount);
	out.array_length = static_cast<uint32_t>(d.arrayLength);
	out.sample_count = static_cast<uint32_t>(d.sampleCount);
	out.usage = static_cast<uint32_t>(d.usage);
	out.options = static_cast<uint32_t>(d.resourceOptions);
	const MTLTextureSwizzleChannels sw = d.swizzle;
	out.swizzle = static_cast<uint32_t>(sw.red) | (static_cast<uint32_t>(sw.green) << 8) |
	              (static_cast<uint32_t>(sw.blue) << 16) | (static_cast<uint32_t>(sw.alpha) << 24);
	return out;
}

inline RgfxIOSurfaceTexture *rgfxSurfaceRootOf(__unsafe_unretained id resource)
{
	if (!RgfxIsResource(resource))
		return nil;
	__unsafe_unretained RgfxResource *r = (RgfxResource *)resource;
	return (RgfxIOSurfaceTexture *)r->_rgfxSurfaceRoot;
}

} // namespace

@interface RgfxIOSurfaceTexture ()
- (uint64_t)rgfxOffsetInPlane;
- (const std::vector<PlaneShape> &)rgfxPlanes;
@end

@implementation RgfxIOSurfaceTexture {
	IOSurfaceRef _surface;
	uint32_t _surfaceId;
	bool _countLifetime;
	NSUInteger _plane;
	uint64_t _offset;
	std::vector<PlaneShape> _planes;
}

- (void)dealloc
{
	if (_surface != nullptr) {
		CFRelease(_surface);
		_surface = nullptr;
		if (_countLifetime)
			rgfxIOSurfaceLifetime.wrapperReleases.fetch_add(1, std::memory_order_relaxed);
	}
}

+ (instancetype)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                            iosurface:(IOSurfaceRef)surface
                                plane:(NSUInteger)plane
                               device:(id<MTLDevice>)device
                           serializer:(RgfxSerializer *)serializer
{
	return [self textureWithDescriptor:descriptor
	                         iosurface:surface
	                             plane:plane
	                            origin:MTLOriginMake(0, 0, 0)
	                            device:device
	                        serializer:serializer];
}

+ (instancetype)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                            iosurface:(IOSurfaceRef)surface
                                plane:(NSUInteger)plane
                               origin:(MTLOrigin)origin
                               device:(id<MTLDevice>)device
                           serializer:(RgfxSerializer *)serializer
{
	if (descriptor == nil || surface == nullptr || serializer == nullptr)
		return nil;
	const size_t planeCount = std::max<size_t>(IOSurfaceGetPlaneCount(surface), 1);
	if (plane >= planeCount)
		return nil;

	const uint64_t allocSize = IOSurfaceGetAllocSize(surface);
	void *basePtr = unadjustedSurfaceBase(surface, allocSize);
	if (basePtr == nullptr || allocSize == 0)
		return nil;

	const uintptr_t baseAddr = reinterpret_cast<uintptr_t>(basePtr);
	std::vector<PlaneShape> planes(planeCount);
	for (size_t k = 0; k < planeCount; k++) {
		if (!planeShape(surface, k, baseAddr, allocSize, &planes[k]))
			return nil;
	}

	const PlaneShape &p = planes[plane];
	const uint64_t offset = origin.y * p.rowBytes + origin.x * p.bytesPerElement;
	const uint64_t width = descriptor.width;
	const uint64_t height = descriptor.height;
	if (offset != 0 &&
	    (width == 0 || height == 0 || p.elementWidth != 1 || p.elementHeight != 1 ||
	     origin.y + height > p.rows ||
	     (origin.x + width) * p.bytesPerElement > p.rowBytes)) {
		return nil;
	}

	RgfxSurfaceFacts facts = {};
	facts.surface_pixel_format = IOSurfaceGetPixelFormat(surface);
	facts.plane_count = static_cast<uint32_t>(IOSurfaceGetPlaneCount(surface));
	facts.width = static_cast<uint32_t>(IOSurfaceGetWidth(surface));
	facts.height = static_cast<uint32_t>(IOSurfaceGetHeight(surface));
	if (planes.size() >= 2) {
		facts.chroma_offset = planes[1].offset;
		facts.chroma_bytes_per_row = planes[1].rowBytes;
	}
	facts.ycbcr_matrix = ycbcrMatrix(surface);

	RgfxTextureDescriptor desc = wireDescriptor(descriptor);
	RgfxTextureDescriptor hostDesc = desc;
	hostDesc.options = (hostDesc.options & ~static_cast<uint32_t>(MTLResourceStorageModeMask)) |
	                   static_cast<uint32_t>(MTLResourceStorageModeShared);

	const uint32_t surfaceId = IOSurfaceGetID(surface);
	int32_t dmabufFd = -1;
	if (!serializer->isVenus() && serializer->iogpuConn() != IO_OBJECT_NULL) {
		RgfxSurfaceDmabufInfo dmabuf = {};
		if (rgfxSurfaceGetDmabuf(serializer->iogpuConn(), surfaceId, &dmabuf))
			dmabufFd = dmabuf.dmabuf_fd;
	}

	const bool count = rgfxIOSurfaceLifetime.enabled.load(std::memory_order_relaxed) != 0;
	CFRetain(surface);
	if (count)
		rgfxIOSurfaceLifetime.importRetains.fetch_add(1, std::memory_order_relaxed);
	auto dealloc = [surface, count]() {
		CFRelease(surface);
		if (count)
			rgfxIOSurfaceLifetime.importReleases.fetch_add(1, std::memory_order_relaxed);
	};
	// Keep the callback within libc++'s inline storage, including when copied for registration.
	static_assert(sizeof(dealloc) <= 2 * sizeof(void *) &&
	              std::is_trivially_copyable_v<decltype(dealloc)>);
	RgfxCreated created = serializer->createTextureFromIOSurfaceDirect(
	    dmabufFd, allocSize, basePtr, surfaceId, static_cast<uint32_t>(plane),
	    p.offset + offset, p.rowBytes, facts, hostDesc, dealloc);
	if (created.resource_id == 0 || serializer->refused(created)) {
		if (count)
			rgfxIOSurfaceLifetime.createRefused.fetch_add(1, std::memory_order_relaxed);
		if (created.obj_id != RGFX_OBJ_NONE)
			serializer->destroy(created.obj_id);
		static char site;
		const uint32_t fmt = IOSurfaceGetPixelFormat(surface);
		if (rgfxLogFirst(&site, fmt ^ static_cast<uint32_t>(descriptor.pixelFormat))) {
			rgfxLogLine(@"RGFX: IOSurface %u (0x%08x %zux%zu plane %lu): texture create refused",
			            surfaceId, fmt, IOSurfaceGetWidth(surface), IOSurfaceGetHeight(surface),
			            static_cast<unsigned long>(plane));
		}
		return nil;
	}

	RgfxIOSurfaceTexture *t = [[RgfxIOSurfaceTexture alloc] initWithObjId:created.obj_id
	                                                           gpuAddress:0
	                                                           resourceId:created.resource_id
	                                                           descriptor:desc
	                                                               device:device
	                                                           serializer:serializer];
	if (t == nil) {
		if (count)
			rgfxIOSurfaceLifetime.wrapperInitFailed.fetch_add(1, std::memory_order_relaxed);
		serializer->destroy(created.obj_id);
		return nil;
	}
	CFRetain(surface);
	t->_countLifetime = count;
	if (count)
		rgfxIOSurfaceLifetime.wrapperRetains.fetch_add(1, std::memory_order_relaxed);
	t->_surface = surface;
	t->_surfaceId = surfaceId;
	t->_plane = plane;
	t->_offset = offset;
	t->_planes = std::move(planes);
	t->_rgfxSurfaceRoot = t;
	[t rgfxTakeDescriptor:descriptor];
	return t;
}

- (uint32_t)rgfxSurfaceId
{
	return _surfaceId;
}

- (IOSurfaceRef)iosurface
{
	return _surface;
}

- (NSUInteger)iosurfacePlane
{
	return _plane;
}

- (uint64_t)rgfxOffsetInPlane
{
	return _offset;
}

- (const std::vector<PlaneShape> &)rgfxPlanes
{
	return _planes;
}

- (uint64_t)gpuAddress
{
	return 0;
}

- (NSUInteger)allocatedSize
{
	return _surface != nullptr ? IOSurfaceGetAllocSize(_surface) : 0;
}

- (void)getBytes:(void *)pixelBytes
      bytesPerRow:(NSUInteger)bytesPerRow
    bytesPerImage:(NSUInteger)bytesPerImage
       fromRegion:(MTLRegion)region
      mipmapLevel:(NSUInteger)level
            slice:(NSUInteger)slice
{
	(void)bytesPerImage;
	if (pixelBytes == nullptr || _surface == nullptr || _offset != 0 || level != 0 || slice != 0 ||
	    _plane >= _planes.size())
		return;
	SurfaceCpuSpan span = {};
	const PlaneShape &p = _planes[_plane];
	if (!cpuSpan(self.pixelFormat, p, region, &span))
		return;

	uint32_t seed = 0;
	const bool locked = IOSurfaceLock(_surface, kIOSurfaceLockReadOnly, &seed) == kIOReturnSuccess;
	const uint8_t *base = static_cast<const uint8_t *>(
	    unadjustedSurfaceBase(_surface, IOSurfaceGetAllocSize(_surface)));
	if (base != nullptr) {
		const uint8_t *rows = base + p.offset;
		for (uint64_t r = 0; r < span.rows; r++) {
			std::memcpy(static_cast<uint8_t *>(pixelBytes) + r * bytesPerRow,
			            rows + (span.row + r) * p.rowBytes + span.byte, span.bytes);
		}
	}
	if (locked)
		IOSurfaceUnlock(_surface, kIOSurfaceLockReadOnly, &seed);
}

- (void)getBytes:(void *)pixelBytes
     bytesPerRow:(NSUInteger)bytesPerRow
      fromRegion:(MTLRegion)region
     mipmapLevel:(NSUInteger)level
{
	[self getBytes:pixelBytes
	      bytesPerRow:bytesPerRow
	    bytesPerImage:0
	       fromRegion:region
	      mipmapLevel:level
	            slice:0];
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
        bytesPerImage:(NSUInteger)bytesPerImage
{
	(void)bytesPerImage;
	if (pixelBytes == nullptr || _surface == nullptr || _offset != 0 || level != 0 || slice != 0 ||
	    _plane >= _planes.size())
		return;
	SurfaceCpuSpan span = {};
	const PlaneShape &p = _planes[_plane];
	if (!cpuSpan(self.pixelFormat, p, region, &span))
		return;

	uint32_t seed = 0;
	const bool locked = IOSurfaceLock(_surface, 0, &seed) == kIOReturnSuccess;
	uint8_t *base = static_cast<uint8_t *>(
	    unadjustedSurfaceBase(_surface, IOSurfaceGetAllocSize(_surface)));
	if (base != nullptr) {
		uint8_t *rows = base + p.offset;
		for (uint64_t r = 0; r < span.rows; r++) {
			std::memcpy(rows + (span.row + r) * p.rowBytes + span.byte,
			            static_cast<const uint8_t *>(pixelBytes) + r * bytesPerRow, span.bytes);
		}
	}
	if (locked)
		IOSurfaceUnlock(_surface, 0, &seed);
	if (_serializer != nullptr)
		_serializer->textureDidModifyData(self.rgfxObjId);
}

- (void)replaceRegion:(MTLRegion)region
          mipmapLevel:(NSUInteger)level
            withBytes:(const void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
{
	[self replaceRegion:region
	        mipmapLevel:level
	              slice:0
	          withBytes:pixelBytes
	        bytesPerRow:bytesPerRow
	      bytesPerImage:0];
}

@end

uint64_t rgfxPlaneRowsHeld(const uint64_t *offsets, size_t count, size_t plane, uint64_t pitch,
                           uint64_t end)
{
	if (plane >= count || pitch == 0)
		return 0;
	const uint64_t first = offsets[plane];
	for (size_t k = 0; k < count; k++) {
		if (offsets[k] > first && offsets[k] < end)
			end = offsets[k];
	}
	return end > first ? (end - first) / pitch : 0;
}

uint64_t rgfxIOSurfaceRowsHeld(__unsafe_unretained id texture)
{
	RgfxIOSurfaceTexture *root = rgfxSurfaceRootOf(texture);
	if (root == nil || root != texture || [root rgfxOffsetInPlane] != 0)
		return 0;
	IOSurfaceRef surface = root.iosurface;
	if (surface == nullptr)
		return 0;
	const std::vector<PlaneShape> &planes = [root rgfxPlanes];
	const size_t plane = root.iosurfacePlane;
	if (plane >= planes.size())
		return 0;
	std::vector<uint64_t> offsets;
	offsets.reserve(planes.size());
	for (const PlaneShape &p : planes)
		offsets.push_back(p.offset);
	return rgfxPlaneRowsHeld(offsets.data(), offsets.size(), plane, planes[plane].rowBytes,
	                         IOSurfaceGetAllocSize(surface));
}

void rgfxIOSurfaceNoteWrite(RgfxEncoder *enc, __unsafe_unretained id texture)
{
	if (enc == nullptr)
		return;
	RgfxIOSurfaceTexture *root = rgfxSurfaceRootOf(texture);
	if (root != nil)
		enc->noteSurfaceWriteId(root.rgfxSurfaceId);
}

void RgfxSurfaceBindings::rebind(NSUInteger index, __unsafe_unretained id texture, bool overSurface)
{
	const uint32_t slot = static_cast<uint32_t>(index);
	auto it = std::find_if(m_bound.begin(), m_bound.end(),
	                       [slot](const Bound &b) { return b.slot == slot; });
	RgfxIOSurfaceTexture *root = overSurface ? rgfxSurfaceRootOf(texture) : nil;
	const uint32_t surfaceId = root != nil ? root.rgfxSurfaceId : 0;
	if (surfaceId == 0) {
		if (it != m_bound.end())
			m_bound.erase(it);
		return;
	}
	const MTLTextureUsage usage = [(id<MTLTexture>)texture usage];
	const bool writableUsage =
	    usage == MTLTextureUsageUnknown || (usage & MTLTextureUsageShaderWrite) != 0;
	if (it == m_bound.end()) {
		m_bound.push_back({slot, surfaceId, writableUsage, false});
		m_changed = true;
	} else if (it->surfaceId != surfaceId || it->writableUsage != writableUsage) {
		it->surfaceId = surfaceId;
		it->writableUsage = writableUsage;
		it->noted = false;
		m_changed = true;
	}
}

void RgfxSurfaceBindings::resident(__unsafe_unretained id resource, NSUInteger usage)
{
	RgfxIOSurfaceTexture *root = rgfxSurfaceRootOf(resource);
	const uint32_t surfaceId = root != nil ? root.rgfxSurfaceId : 0;
	if (surfaceId == 0)
		return;
	for (Resident &r : m_resident) {
		if (r.surfaceId == surfaceId) {
			r.usage |= usage;
			return;
		}
	}
	m_resident.push_back({surfaceId, usage, false});
	m_changed = true;
}

void RgfxSurfaceBindings::noteChangedWrites(RgfxEncoder *enc, const RgfxAirFunction *fn)
{
	m_changed = false;
	m_lastFn = fn;
	if (enc == nullptr || (m_bound.empty() && m_resident.empty()))
		return;
	const bool anywhere = fn != nullptr && rgfxAirWritesTextureAnywhere(*fn);
	for (Bound &b : m_bound) {
		if (b.noted)
			continue;
		bool writes = fn != nullptr && rgfxAirWritesTexture(*fn, b.slot);
		if (!writes && (fn == nullptr || anywhere))
			writes = b.writableUsage;
		if (writes) {
			enc->noteSurfaceWriteId(b.surfaceId);
			b.noted = true;
		}
	}
	if (m_resident.empty())
		return;
	bool writesTextures = fn == nullptr;
	if (fn != nullptr) {
		for (const RgfxAirArgument &a : fn->arguments) {
			if (a.kind == RgfxAirKind::IndirectBuffer && a.writesTextures) {
				writesTextures = true;
				break;
			}
		}
	}
	if (!writesTextures)
		return;
	for (Resident &r : m_resident) {
		if (r.noted)
			continue;
		enc->noteSurfaceWriteId(r.surfaceId);
		r.noted = true;
	}
}
