/*
 * RgfxIOSurface: direct in-process dual-ABI IOSurface-backed MTLTexture wrapper.
 *
 * Exports the kernel IOSurface's zero-copy DMA-BUF (`REIMS_IOGPU_SURFACE_GET_DMABUF`, 0x202)
 * on bare-metal GPUs (Tier 1) or attaches an in-process `Copied` host-memory mirror on
 * unaligned planes / non-DMA-BUF backends (Tier 2), with zero BAR region or bounce shadow buffers.
 */

#ifndef RGFX_IOSURFACE_H_
#define RGFX_IOSURFACE_H_

#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>

#import "RgfxTexture.h"

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "RgfxAirArguments.hpp"

class RgfxEncoder;
class RgfxSerializer;
#endif

NS_ASSUME_NONNULL_BEGIN

@interface RgfxIOSurfaceTexture : RgfxTexture

@property(nonatomic, readonly) uint32_t rgfxSurfaceId;

+ (nullable instancetype)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                     iosurface:(IOSurfaceRef)surface
                                         plane:(NSUInteger)plane
                                        device:(nullable id<MTLDevice>)device
                                    serializer:(nullable RgfxSerializer *)serializer;

+ (nullable instancetype)textureWithDescriptor:(MTLTextureDescriptor *)descriptor
                                     iosurface:(IOSurfaceRef)surface
                                         plane:(NSUInteger)plane
                                        origin:(MTLOrigin)origin
                                        device:(nullable id<MTLDevice>)device
                                    serializer:(nullable RgfxSerializer *)serializer;

@end

NS_ASSUME_NONNULL_END

#ifdef __cplusplus
class RgfxAskUncachedScope {
public:
	RgfxAskUncachedScope() {}
	~RgfxAskUncachedScope() {}
	RgfxAskUncachedScope(const RgfxAskUncachedScope &) = delete;
	RgfxAskUncachedScope &operator=(const RgfxAskUncachedScope &) = delete;
};

inline bool rgfxIOSurfaceKeepReclaim(void)
{
	return false;
}

uint64_t rgfxPlaneRowsHeld(const uint64_t *_Nonnull offsets, size_t count, size_t plane,
                           uint64_t pitch, uint64_t end);
uint64_t rgfxIOSurfaceRowsHeld(__unsafe_unretained id _Nullable texture);

void rgfxIOSurfaceNoteWrite(RgfxEncoder *_Nullable enc, __unsafe_unretained id _Nullable texture);

inline void rgfxIOSurfaceNoteUse(RgfxEncoder *_Nullable, __unsafe_unretained id _Nullable) {}

class RgfxSurfaceBindings {
public:
	bool empty() const { return m_bound.empty() && m_resident.empty(); }

	void bind(NSUInteger index, __unsafe_unretained id _Nullable texture, bool overSurface)
	{
		if (m_bound.empty() && !overSurface)
			return;
		rebind(index, texture, overSurface);
	}

	void resident(__unsafe_unretained id _Nullable resource, NSUInteger usage);

	void noteWrites(RgfxEncoder *_Nullable enc, const RgfxAirFunction *_Nullable fn)
	{
		if (empty())
			return;
		if (m_changed || fn != m_lastFn)
			noteChangedWrites(enc, fn);
	}

	void pipelineChanged()
	{
		if (!empty())
			m_changed = true;
	}

	void clear()
	{
		m_bound.clear();
		m_resident.clear();
		m_changed = true;
	}

private:
	void rebind(NSUInteger index, __unsafe_unretained id _Nullable texture, bool overSurface);
	void noteChangedWrites(RgfxEncoder *_Nullable enc, const RgfxAirFunction *_Nullable fn);

	struct Bound {
		uint32_t slot;
		uint32_t surfaceId;
		bool writableUsage;
		bool noted;
	};
	struct Resident {
		uint32_t surfaceId;
		NSUInteger usage;
		bool noted;
	};
	static_assert(std::is_trivially_copyable_v<Bound>, "Bound must not hold ObjC ARC pointers");
	static_assert(std::is_trivially_copyable_v<Resident>,
	              "Resident must not hold ObjC ARC pointers");

	std::vector<Bound> m_bound;
	std::vector<Resident> m_resident;
	bool m_changed = true;
	const RgfxAirFunction *_Nullable m_lastFn = nullptr;
};
#endif

#endif // RGFX_IOSURFACE_H_
