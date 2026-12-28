/*
 * RgfxUploads: see RgfxUploads.h. Our own ObjC++.
 */

#import "RgfxUploads.h"

#import "RgfxBuffer.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include "RgfxSerializer.hpp"
#include "RgfxSlabs.hpp"

namespace {

uint64_t alignUp(uint64_t v, uint64_t a)
{
	return (v + a - 1) & ~(a - 1);
}

} // namespace

RgfxUploadPool::RgfxUploadPool(RgfxSerializer *serializer, id<MTLDevice> device, RgfxSlabs *slabs,
                               bool managed)
    : m_serializer(serializer), m_slabs(slabs), m_managed(managed), m_device(device)
{
}

bool RgfxUploadPool::take(uint64_t size, RgfxUploadChunk *chunk)
{
	{
		std::lock_guard<std::mutex> hold(m_lock);
		for (size_t i = 0; i < m_free.size(); i++) {
			if (m_free[i].size >= size) {
				*chunk = m_free[i];
				m_free.erase(m_free.begin() + static_cast<std::ptrdiff_t>(i));
				return true;
			}
		}
	}
	if (m_serializer == nullptr)
		return false;

	const uint64_t bytes =
	    alignUp(size > RgfxUploadArena::kUploadChunkSize ? size : RgfxUploadArena::kUploadChunkSize,
	            0x1000);
	const MTLResourceOptions options =
	    m_managed ? MTLResourceStorageModeManaged : MTLResourceStorageModeShared;

	RgfxBuffer *buffer = [RgfxBuffer bufferForDeviceWithLength:static_cast<NSUInteger>(bytes)
	                                                   options:options
	                                                     bytes:nullptr
	                                                 maxLength:0
	                                                     slabs:m_slabs
	                                                    device:m_device
	                                                serializer:m_serializer];
	if (buffer == nil || RgfxBufferContents(buffer) == nullptr)
		return false;

	{
		std::lock_guard<std::mutex> hold(m_lock);
		m_made++;
	}
	chunk->buffer = buffer;
	chunk->bytes = static_cast<uint8_t *>(RgfxBufferContents(buffer));
	chunk->size = bytes;
	return true;
}

void RgfxUploadPool::giveBack(std::vector<RgfxUploadChunk> &chunks)
{
	std::lock_guard<std::mutex> hold(m_lock);
	for (RgfxUploadChunk &c : chunks) {
		c.written = 0;
		m_free.push_back(c);
	}
	chunks.clear();
}

uint64_t RgfxUploadPool::made() const
{
	std::lock_guard<std::mutex> hold(m_lock);
	return m_made;
}

RgfxUploadArena::RgfxUploadArena(std::shared_ptr<RgfxUploadPool> pool) : m_pool(std::move(pool))
{
}

RgfxUploadArena::~RgfxUploadArena()
{
	giveBack();
}

bool RgfxUploadArena::refill(RgfxUploadCursor &cursor, const void *bytes, uint64_t length,
                             __unsafe_unretained id<MTLBuffer> *buffer, uint64_t *offset)
{
	if (m_pool == nullptr) {
		m_failed.store(true, std::memory_order_release);
		return false;
	}
	os_unfair_lock_lock(&m_lock);
	const uint64_t generation = m_generation.load(std::memory_order_relaxed);
	if (cursor.bytes == nullptr || cursor.generation != generation) {
		cursor = m_spare;
		m_spare = {};
	}
	uint64_t at = alignUp(cursor.at);
	if (cursor.bytes == nullptr || at > cursor.size || length > cursor.size - at) {
		noteWritten(cursor);
		RgfxUploadChunk chunk = {};
		if (!m_pool->take(length == 0 ? 1 : length, &chunk)) {
			cursor = {};
			os_unfair_lock_unlock(&m_lock);
			m_failed.store(true, std::memory_order_release);
			return false;
		}
		m_chunks.push_back(chunk);
		cursor.buffer = chunk.buffer;
		cursor.bytes = chunk.bytes;
		cursor.size = chunk.size;
		cursor.generation = generation;
		cursor.chunk = m_chunks.size() - 1;
		at = 0;
	}
	os_unfair_lock_unlock(&m_lock);
	if (length > 0 && bytes != nullptr)
		std::memcpy(cursor.bytes + at, bytes, static_cast<size_t>(length));
	cursor.at = at + length;
	*buffer = cursor.buffer;
	*offset = at;
	return true;
}

void RgfxUploadArena::release(RgfxUploadCursor &cursor)
{
	if (cursor.bytes == nullptr)
		return;
	auto room = [](const RgfxUploadCursor &c) {
		const uint64_t at = alignUp(c.at);
		return at < c.size ? c.size - at : 0;
	};
	os_unfair_lock_lock(&m_lock);
	noteWritten(cursor);
	if (cursor.generation == m_generation.load(std::memory_order_relaxed) &&
	    (m_spare.bytes == nullptr || room(cursor) > room(m_spare)))
		m_spare = cursor;
	os_unfair_lock_unlock(&m_lock);
	cursor = {};
}

void RgfxUploadArena::noteWritten(const RgfxUploadCursor &cursor)
{
	if (cursor.bytes == nullptr ||
	    cursor.generation != m_generation.load(std::memory_order_relaxed) ||
	    cursor.chunk >= m_chunks.size())
		return;
	RgfxUploadChunk &chunk = m_chunks[cursor.chunk];
	chunk.written = std::max(chunk.written, std::min(cursor.at, chunk.size));
}

void RgfxUploadArena::tellWritten()
{
	if (m_pool == nullptr || !m_pool->managed())
		return;
	std::vector<std::pair<id<MTLBuffer>, uint64_t>> written;
	os_unfair_lock_lock(&m_lock);
	written.reserve(m_chunks.size());
	for (const RgfxUploadChunk &c : m_chunks) {
		if (c.written != 0)
			written.emplace_back(c.buffer, c.written);
	}
	os_unfair_lock_unlock(&m_lock);
	for (const auto &[buffer, length] : written)
		[buffer didModifyRange:NSMakeRange(0, static_cast<NSUInteger>(length))];
}

void RgfxUploadArena::giveBack()
{
	std::vector<RgfxUploadChunk> chunks;
	os_unfair_lock_lock(&m_lock);
	chunks.swap(m_chunks);
	m_spare = {};
	m_generation.fetch_add(1, std::memory_order_relaxed);
	os_unfair_lock_unlock(&m_lock);
	if (m_pool != nullptr && !chunks.empty())
		m_pool->giveBack(chunks);
}
