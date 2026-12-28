/*
 * RgfxUploads: lock-free per-encoder 256-byte inline constant upload arena
 * (`set*Bytes:length:atIndex:`) backed by 64 KiB Shared/Managed RgfxBuffers.
 */

#ifndef RGFX_UPLOADS_H_
#define RGFX_UPLOADS_H_

#import <Metal/Metal.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <os/lock.h>
#include <vector>

#include "RgfxEncoder.hpp"

class RgfxSerializer;
class RgfxSlabs;

struct RgfxUploadChunk {
	id<MTLBuffer> buffer;
	uint8_t *bytes;
	uint64_t size;
	uint64_t written = 0;
};

class RgfxUploadPool {
public:
	RgfxUploadPool(RgfxSerializer *serializer, id<MTLDevice> device, RgfxSlabs *slabs = nullptr,
	               bool managed = false);

	bool take(uint64_t size, RgfxUploadChunk *chunk);
	void giveBack(std::vector<RgfxUploadChunk> &chunks);
	uint64_t made() const;
	bool managed() const { return m_managed; }

private:
	RgfxSerializer *m_serializer;
	RgfxSlabs *m_slabs;
	const bool m_managed;
	__weak id<MTLDevice> m_device;
	mutable std::mutex m_lock;
	std::vector<RgfxUploadChunk> m_free;
	uint64_t m_made = 0;
};

struct RgfxUploadCursor {
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint8_t *bytes = nullptr;
	uint64_t size = 0;
	uint64_t at = 0;
	uint64_t generation = 0;
	size_t chunk = 0;
};

class RgfxUploadArena {
public:
	explicit RgfxUploadArena(std::shared_ptr<RgfxUploadPool> pool);
	~RgfxUploadArena();
	RgfxUploadArena(const RgfxUploadArena &) = delete;
	RgfxUploadArena &operator=(const RgfxUploadArena &) = delete;

	bool put(RgfxUploadCursor &cursor, const void *bytes, uint64_t length,
	         __unsafe_unretained id<MTLBuffer> *buffer, uint64_t *offset)
	{
		const uint64_t at = alignUp(cursor.at);
		if (__builtin_expect(cursor.bytes != nullptr && at <= cursor.size &&
		                         length <= cursor.size - at &&
		                         cursor.generation == m_generation.load(std::memory_order_relaxed),
		                     1)) {
			if (length > 0 && bytes != nullptr)
				std::memcpy(cursor.bytes + at, bytes, static_cast<size_t>(length));
			cursor.at = at + length;
			*buffer = cursor.buffer;
			*offset = at;
			return true;
		}
		return refill(cursor, bytes, length, buffer, offset);
	}

	void release(RgfxUploadCursor &cursor);
	void tellWritten();
	void giveBack();
	bool failed() const { return m_failed.load(std::memory_order_acquire); }

	static const uint64_t kUploadAlign = 256;
	static const uint64_t kUploadChunkSize = 0x10000;

private:
	static uint64_t alignUp(uint64_t v) { return (v + kUploadAlign - 1) & ~(kUploadAlign - 1); }
	bool refill(RgfxUploadCursor &cursor, const void *bytes, uint64_t length,
	            __unsafe_unretained id<MTLBuffer> *buffer, uint64_t *offset);
	void noteWritten(const RgfxUploadCursor &cursor);

	std::shared_ptr<RgfxUploadPool> m_pool;
	os_unfair_lock m_lock = OS_UNFAIR_LOCK_INIT;
	std::vector<RgfxUploadChunk> m_chunks;
	RgfxUploadCursor m_spare;
	std::atomic<uint64_t> m_generation{1};
	std::atomic<bool> m_failed{false};
};

#endif // RGFX_UPLOADS_H_
