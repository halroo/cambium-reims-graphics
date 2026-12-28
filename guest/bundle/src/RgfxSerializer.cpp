/*
 * RgfxSerializer: direct in-process dual-ABI bridge between Mach-O GPUBundle
 * and /reims/libm2v_unix.so (RgfxSerializer.hpp).
 */

#include "RgfxSerializer.hpp"
#include "RgfxLog.hpp"

#include <cstring>

namespace {

constexpr size_t kKeptSizes = 4096;

M2vFunctionRef toM2vFunc(const RgfxFunctionRef &f)
{
	M2vFunctionRef out = {};
	out.library = f.library;
	out.entry_point = f.entry_point;
	out.constants = f.constants;
	out.constant_count = f.constant_count;
	return out;
}

M2vLinkedFunctionRef toM2vLinked(const RgfxLinkedFunctionRef &f)
{
	M2vLinkedFunctionRef out = {};
	out.function = toM2vFunc(f.function);
	out.list = f.list;
	out.options = f.options;
	out.group = f.group;
	out.specialized_name = f.specialized_name;
	return out;
}

std::vector<M2vLinkedFunctionRef> toM2vLinkedVec(const RgfxLinkedFunctionRef *src, uint32_t count)
{
	std::vector<M2vLinkedFunctionRef> vec;
	if (src == nullptr || count == 0)
		return vec;
	vec.reserve(count);
	for (uint32_t i = 0; i < count; i++)
		vec.push_back(toM2vLinked(src[i]));
	return vec;
}

std::vector<M2vPipelineLibraryRef> toM2vLibrariesVec(const RgfxPipelineLibraryRef *src,
                                                     uint32_t count)
{
	std::vector<M2vPipelineLibraryRef> vec;
	if (src == nullptr || count == 0)
		return vec;
	vec.reserve(count);
	for (uint32_t i = 0; i < count; i++) {
		M2vPipelineLibraryRef item = {};
		item.library = src[i].library;
		item.install_name = src[i].install_name;
		vec.push_back(item);
	}
	return vec;
}

} // namespace

// --- RgfxRetireGate ----------------------------------------------------------

uint64_t RgfxRetireGate::committed()
{
	std::lock_guard<std::mutex> hold(m_lock);
	const uint64_t serial = ++m_last;
	const uint64_t cap = static_cast<uint64_t>(m_doneRing.size()) * 64;
	if (__builtin_expect(serial - m_oldest >= cap, 0)) {
		const size_t oldWords = m_doneRing.size();
		const size_t newWords = oldWords * 2;
		std::vector<uint64_t> grown(newWords, 0);
		const uint64_t firstWord = m_oldest >> 6;
		const uint64_t lastWord = (serial - 1) >> 6;
		for (uint64_t w = firstWord; w <= lastWord; w++) {
			grown[w & (newWords - 1)] = m_doneRing[w & (oldWords - 1)];
		}
		m_doneRing.swap(grown);
	}
	return serial;
}

void RgfxRetireGate::completed(uint64_t serial)
{
	std::vector<std::function<void()>> run;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		if (serial >= m_oldest && serial <= m_last) {
			const size_t maskWords = m_doneRing.size() - 1;
			if (serial == m_oldest) {
				m_oldest++;
			} else {
				m_doneRing[(serial >> 6) & maskWords] |= (1ULL << (serial & 63));
			}
			while (m_oldest <= m_last) {
				const size_t idx = (m_oldest >> 6) & maskWords;
				const uint64_t bit = 1ULL << (m_oldest & 63);
				if ((m_doneRing[idx] & bit) == 0)
					break;
				m_doneRing[idx] &= ~bit;
				m_oldest++;
			}
		}
		if (m_held.empty())
			return;
		const uint64_t oldest = (m_oldest > m_last) ? UINT64_MAX : m_oldest;
		auto end = m_held.lower_bound(oldest);
		if (end == m_held.begin())
			return;
		for (auto it = m_held.begin(); it != end; ++it)
			run.push_back(std::move(it->second));
		m_held.erase(m_held.begin(), end);
	}
	for (auto &after : run) {
		if (after)
			after();
	}
}

uint64_t RgfxRetireGate::stamp() const
{
	std::lock_guard<std::mutex> hold(m_lock);
	return m_last;
}

void RgfxRetireGate::release(uint64_t stamp, std::function<void()> after)
{
	if (!after)
		return;
	bool waits = false;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		waits = !m_closed && (m_oldest <= m_last) && (m_oldest <= stamp);
		if (waits) {
			m_held.emplace(stamp, std::move(after));
			if (m_held.size() > m_peak)
				m_peak = m_held.size();
		}
	}
	if (!waits && after)
		after();
}

void RgfxRetireGate::close()
{
	std::multimap<uint64_t, std::function<void()>> run;
	{
		std::lock_guard<std::mutex> hold(m_lock);
		if (m_closed)
			return;
		m_closed = true;
		run.swap(m_held);
	}
	for (auto &held : run) {
		if (held.second)
			held.second();
	}
}

size_t RgfxRetireGate::held() const
{
	std::lock_guard<std::mutex> hold(m_lock);
	return m_held.size();
}

size_t RgfxRetireGate::peak() const
{
	std::lock_guard<std::mutex> hold(m_lock);
	return m_peak;
}

// --- RgfxSerializer ----------------------------------------------------------

RgfxSerializer::RgfxSerializer(M2vDevice *dev, io_connect_t iogpuConn)
    : m_dev(dev),
      m_iogpuConn(iogpuConn),
      m_callbacks(std::make_unique<RgfxCallbackDispatcher>(dev))
{
}

const RgfxSerializer::MemoryProperties &RgfxSerializer::memoryProperties() const
{
	// Both queries open the Vulkan device. Capability-only Metal clients can
	// use the published device info without starting the runtime workers.
	std::call_once(m_memoryOnce, [this] {
		if (const M2vApi *api = rgfxM2vApi(); api != nullptr && m_dev != nullptr) {
			m_memory.unified = api->device_has_unified_memory(m_dev) != 0;
			m_memory.venus = api->device_is_venus(m_dev) != 0;
		}
	});
	return m_memory;
}

RgfxSerializer::~RgfxSerializer()
{
	m_retires.close();
	if (m_callbacks)
		m_callbacks->shutdown();
}

uint64_t RgfxSerializer::registerCallback(RgfxCallbackDispatcher::CallbackFn fn)
{
	if (!fn || !m_callbacks)
		return 0;
	return m_callbacks->registerOneShot(std::move(fn));
}

void RgfxSerializer::cancelCallback(uint64_t cookie)
{
	if (cookie != 0 && m_callbacks)
		m_callbacks->cancel(cookie);
}

RgfxCreated RgfxSerializer::createQueue(uint32_t flags)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;
	out.obj_id = api->queue_create(m_dev, flags);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

void RgfxSerializer::destroyQueue(RgfxObjId obj_id)
{
	destroy(obj_id);
}

size_t RgfxSerializer::SizeKeyHash::operator()(const SizeKey &key) const
{
	uint64_t h = 1469598103934665603ull;
	for (uint8_t b : key) {
		h ^= b;
		h *= 1099511628211ull;
	}
	return static_cast<size_t>(h);
}

bool RgfxSerializer::heapTextureSizeAndAlign(const RgfxTextureDescriptor &desc, uint64_t *size,
                                             uint64_t *align)
{
	SizeKey key;
	std::memcpy(key.data(), &desc, sizeof(desc));
	{
		std::lock_guard<std::mutex> guard(m_sizesLock);
		auto it = m_sizes.find(key);
		if (it != m_sizes.end()) {
			*size = it->second.size;
			*align = it->second.align;
			return true;
		}
	}
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return false;
	uint64_t s = 0, a = 0;
	if (api->heap_texture_size_and_align(m_dev, &desc, &s, &a) == 0)
		return false;
	*size = s;
	*align = a;
	std::lock_guard<std::mutex> guard(m_sizesLock);
	if (m_sizes.size() >= kKeptSizes)
		m_sizes.clear();
	m_sizes[key] = {s, a};
	return true;
}

uint32_t RgfxSerializer::queryArgumentLayoutOfDescriptors(
    const RgfxArgumentDescriptor *descriptors, uint32_t count, std::vector<uint8_t> &outBytes)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return kRgfxNoAnswer;
	uint64_t cap = 4096;
	for (int attempt = 0; attempt < 2; attempt++) {
		outBytes.resize(static_cast<size_t>(cap));
		uint64_t needed = 0;
		const uint32_t status = api->argument_layout_descriptors(m_dev, descriptors, count,
		                                                         outBytes.data(), cap, &needed);
		if (status == RGFX_STATUS_OK) {
			if (needed > 0 && needed <= cap)
				outBytes.resize(static_cast<size_t>(needed));
			return RGFX_STATUS_OK;
		}
		if (status == RGFX_STATUS_TOO_SMALL && needed > cap) {
			cap = needed;
			continue;
		}
		return status;
	}
	return RGFX_STATUS_TOO_SMALL;
}

uint32_t RgfxSerializer::queryArgumentLayoutOfFunction(RgfxObjId library, const char *entry_point,
                                                       const RgfxFunctionConstant *constants,
                                                       uint32_t constant_count,
                                                       uint32_t buffer_index,
                                                       std::vector<uint8_t> &outBytes)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return kRgfxNoAnswer;
	uint64_t cap = 4096;
	for (int attempt = 0; attempt < 2; attempt++) {
		outBytes.resize(static_cast<size_t>(cap));
		uint64_t needed = 0;
		const uint32_t status = api->argument_layout_function(
		    m_dev, library, entry_point, constants, constant_count, buffer_index, outBytes.data(),
		    cap, &needed);
		if (status == RGFX_STATUS_OK) {
			if (needed > 0 && needed <= cap)
				outBytes.resize(static_cast<size_t>(needed));
			return RGFX_STATUS_OK;
		}
		if (status == RGFX_STATUS_TOO_SMALL && needed > cap) {
			cap = needed;
			continue;
		}
		return status;
	}
	return RGFX_STATUS_TOO_SMALL;
}

RgfxCreated RgfxSerializer::createHeap(uint64_t size_bytes, uint32_t options, int32_t heap_type,
                                       uint64_t /*align*/)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;
	out.obj_id = api->heap_create(m_dev, size_bytes, RgfxHostResourceOptions(options), heap_type,
	                              &out.gpu_address, &out.contents, &out.size_bytes);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

RgfxCreated RgfxSerializer::createHeapNoCopy(void *ptr, uint64_t size_bytes, uint32_t options,
                                             int32_t heap_type, std::function<void()> dealloc)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || ptr == nullptr || size_bytes == 0)
		return out;
	const uint64_t cookie =
	    dealloc ? registerCallback([fn = std::move(dealloc)](const M2vCallbackEvent &) { fn(); })
	            : 0;
	out.obj_id = api->heap_create_nocopy(m_dev, ptr, size_bytes, RgfxHostResourceOptions(options),
	                                     heap_type, cookie, &out.gpu_address);
	if (out.obj_id == RGFX_OBJ_NONE) {
		cancelCallback(cookie);
		return {};
	}
	out.contents = ptr;
	out.size_bytes = size_bytes;
	out.posted = true;
	return out;
}

uint64_t RgfxSerializer::setHeapPurgeable(RgfxObjId heap, uint64_t state)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || heap == RGFX_OBJ_NONE)
		return 2; // MTLPurgeableStateNonVolatile
	return api->heap_set_purgeable(m_dev, heap, state);
}

RgfxCreated RgfxSerializer::createBuffer(uint64_t length, uint32_t options, uint64_t /*align*/)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;
	out.obj_id = api->buffer_create(m_dev, length, RgfxHostResourceOptions(options),
	                                &out.gpu_address, &out.contents);
	out.size_bytes = length;
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

RgfxCreated RgfxSerializer::createBufferNoCopy(void *ptr, uint64_t length, uint32_t options,
                                               uint64_t zero_from, std::function<void()> dealloc)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || ptr == nullptr || length == 0)
		return out;
	const uint64_t cookie =
	    dealloc ? registerCallback([fn = std::move(dealloc)](const M2vCallbackEvent &) { fn(); })
	            : 0;
	out.obj_id = api->buffer_create_nocopy(m_dev, ptr, length, RgfxHostResourceOptions(options),
	                                       zero_from, cookie, &out.gpu_address);
	if (out.obj_id == RGFX_OBJ_NONE) {
		cancelCallback(cookie);
		return {};
	}
	out.contents = ptr;
	out.size_bytes = length;
	out.posted = true;
	return out;
}

RgfxCreated RgfxSerializer::createBufferAtOffset(RgfxObjId heap, uint64_t offset, uint64_t length,
                                                 uint32_t options)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || heap == RGFX_OBJ_NONE)
		return out;
	out.obj_id = api->buffer_create_in_heap(m_dev, heap, offset, length,
	                                        RgfxHostResourceOptions(options), &out.gpu_address,
	                                        &out.contents);
	out.size_bytes = length;
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

bool RgfxSerializer::bufferDidModifyRange(RgfxObjId buffer, uint64_t location, uint64_t length)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || buffer == RGFX_OBJ_NONE)
		return false;
	api->buffer_did_modify_range(m_dev, buffer, location, length);
	return true;
}

bool RgfxSerializer::textureDidModifyData(RgfxObjId texture)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || texture == RGFX_OBJ_NONE)
		return false;
	api->texture_did_modify_data(m_dev, texture);
	return true;
}

bool RgfxSerializer::bufferEscaped(RgfxObjId buffer, uint32_t /*kind*/)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || buffer == RGFX_OBJ_NONE)
		return false;
	api->buffer_note_escaped(m_dev, buffer);
	return true;
}

uint64_t RgfxSerializer::setBufferPurgeable(RgfxObjId buffer, uint64_t state)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || buffer == RGFX_OBJ_NONE)
		return 2; // MTLPurgeableStateNonVolatile
	return api->buffer_set_purgeable(m_dev, buffer, state);
}

RgfxCreated RgfxSerializer::createTexture(const RgfxTextureDescriptor &desc, RgfxObjId heap,
                                          uint64_t heap_offset, uint64_t /*align*/,
                                          uint64_t /*span*/)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;
	out.obj_id = api->texture_create(m_dev, &desc, heap, heap_offset, &out.resource_id);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

RgfxCreated RgfxSerializer::createManagedTexture(const RgfxTextureDescriptor &desc,
                                                 RgfxObjId cpu_buffer, uint32_t bytes_per_block,
                                                 uint32_t block_width, uint32_t block_height,
                                                 uint32_t flags, uint64_t /*align*/,
                                                 uint64_t /*span*/)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || cpu_buffer == RGFX_OBJ_NONE)
		return out;
	out.obj_id = api->texture_create_managed(m_dev, &desc, cpu_buffer, bytes_per_block, block_width,
	                                         block_height, flags, &out.resource_id);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

bool RgfxSerializer::textureReplaceRegion(RgfxObjId texture, uint32_t level, uint32_t slice,
                                          const uint32_t origin[3], const uint32_t size[3])
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || texture == RGFX_OBJ_NONE)
		return false;
	api->texture_replace_region_managed(m_dev, texture, level, slice, origin, size);
	return true;
}

bool RgfxSerializer::textureReplaceRegionBytes(RgfxObjId texture, uint32_t level, uint32_t slice,
                                               const uint32_t origin[3], const uint32_t size[3],
                                               const void *bytes, uint64_t bytes_per_row,
                                               uint64_t bytes_per_image)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || texture == RGFX_OBJ_NONE || bytes == nullptr)
		return false;
	return api->texture_replace_region_bytes(m_dev, texture, level, slice, origin, size, bytes,
	                                         bytes_per_row, bytes_per_image) != 0;
}

bool RgfxSerializer::textureGetBytes(RgfxObjId texture, uint32_t level, uint32_t slice,
                                     const uint32_t origin[3], const uint32_t size[3],
                                     void *out_bytes, uint64_t bytes_per_row,
                                     uint64_t bytes_per_image)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || texture == RGFX_OBJ_NONE || out_bytes == nullptr)
		return false;
	return api->texture_get_bytes(m_dev, texture, level, slice, origin, size, out_bytes,
	                              bytes_per_row, bytes_per_image) != 0;
}

RgfxCreated RgfxSerializer::createTextureView(const RgfxTextureView &view)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;
	out.obj_id = api->texture_create_view(m_dev, &view, &out.resource_id);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

RgfxCreated RgfxSerializer::createTextureFromBuffer(RgfxObjId buffer, uint64_t offset,
                                                    uint64_t bytes_per_row,
                                                    const RgfxTextureDescriptor &desc)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || buffer == RGFX_OBJ_NONE)
		return out;
	out.obj_id = api->texture_create_from_buffer(m_dev, buffer, offset, bytes_per_row, 0, 0, &desc,
	                                             &out.resource_id);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

RgfxCreated RgfxSerializer::createLinearTextureFromBuffer(RgfxObjId buffer, uint64_t offset,
                                                          uint64_t bytes_per_row,
                                                          uint64_t bytes_per_image,
                                                          const RgfxTextureDescriptor &desc)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || buffer == RGFX_OBJ_NONE)
		return out;
	out.obj_id = api->texture_create_from_buffer(m_dev, buffer, offset, bytes_per_row,
	                                             bytes_per_image, 1, &desc, &out.resource_id);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

RgfxCreated RgfxSerializer::createTextureFromIOSurfaceDirect(
    int32_t dmabuf_fd, uint64_t alloc_size, void *base_ptr, uint32_t surface_id, uint32_t plane,
    uint64_t plane_offset, uint64_t bytes_per_row, const RgfxSurfaceFacts &facts,
    const RgfxTextureDescriptor &desc, std::function<void()> dealloc)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	// Keep ownership here until registration succeeds. The host can retain the
	// backing past texture destruction, so it needs a working release callback.
	uint64_t cookie = 0;
	if (api != nullptr && m_dev != nullptr && dealloc)
		cookie = registerCallback([fn = dealloc](const M2vCallbackEvent &) { fn(); });
	if (api == nullptr || m_dev == nullptr || (dealloc && cookie == 0)) {
		if (dmabuf_fd >= 0)
			::close(dmabuf_fd);
		if (dealloc)
			dealloc();
		return out;
	}
	// Note: `texture_create_iosurface` takes ownership of both `dmabuf_fd` and `cookie`
	// (pushing `M2V_CB_DEALLOCATOR` even on creation failure).
	out.obj_id = api->texture_create_iosurface(m_dev, dmabuf_fd, alloc_size, base_ptr, surface_id,
	                                           plane, plane_offset, bytes_per_row, &facts, &desc,
	                                           cookie, &out.resource_id);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

uint64_t RgfxSerializer::setTexturePurgeable(RgfxObjId texture, uint64_t state)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || texture == RGFX_OBJ_NONE)
		return 2; // MTLPurgeableStateNonVolatile
	return api->texture_set_purgeable(m_dev, texture, state);
}

void RgfxSerializer::evictIOSurfaceCache(uint32_t surface_id)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || surface_id == 0)
		return;
	api->evict_iosurface_cache(m_dev, surface_id);
}

RgfxCreated RgfxSerializer::createSampler(const RgfxSamplerParams &params)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr) {
		out.status = kRgfxNoAnswer;
		return out;
	}
	out.obj_id = api->sampler_create(m_dev, reinterpret_cast<const M2vSamplerParams *>(&params),
	                                 &out.resource_id);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	out.status = out.posted ? RGFX_STATUS_OK : RGFX_STATUS_REFUSED;
	return out;
}

RgfxCreated RgfxSerializer::createDepthStencil(uint32_t depth_compare, bool depth_write_enabled,
                                               const RgfxStencilDescriptor *front,
                                               const RgfxStencilDescriptor *back)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;
	out.obj_id =
	    api->depth_stencil_create(m_dev, depth_compare, depth_write_enabled ? 1 : 0, front, back);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

RgfxCreated RgfxSerializer::createLibrary(const void *bytes, uint64_t byte_length,
                                          const uint8_t *key)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || bytes == nullptr || byte_length == 0) {
		out.status = kRgfxNoAnswer;
		return out;
	}
	uint32_t status = RGFX_STATUS_REFUSED;
	out.obj_id = api->library_create(m_dev, bytes, byte_length, key, &status);
	out.status = status;
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

RgfxCreated RgfxSerializer::lookupLibrary(const uint8_t *key, uint64_t slice_size)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || key == nullptr) {
		out.status = kRgfxNoAnswer;
		return out;
	}
	out.obj_id = api->library_lookup(m_dev, key, slice_size);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	out.status = out.posted ? RGFX_STATUS_OK : RGFX_STATUS_NOT_FOUND;
	return out;
}

RgfxCreated RgfxSerializer::createDynamicLibrary(RgfxObjId /*library*/)
{
	RgfxCreated out = {};
	out.status = kRgfxNoAnswer;
	return out;
}

RgfxCreated RgfxSerializer::createRenderPipelineDirect(const RgfxRenderPipelineParams &p,
                                                       RgfxPipelineReflection *outRefl)
{
	RgfxCreated out = {};
	if (outRefl)
		std::memset(outRefl, 0, sizeof(*outRefl));
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;

	auto vLinked = toM2vLinkedVec(p.vertex_linked, p.vertex_linked_count);
	auto fLinked = toM2vLinkedVec(p.fragment_linked, p.fragment_linked_count);

	M2vRenderPipelineParams mp = {};
	mp.vertex = toM2vFunc(p.vertex);
	mp.fragment = toM2vFunc(p.fragment);
	mp.label = p.label;
	mp.raster_sample_count = p.raster_sample_count;
	mp.color_attachment_count = p.color_attachment_count;
	std::memcpy(mp.colors, p.colors, sizeof(mp.colors));
	mp.depth_pixel_format = p.depth_pixel_format;
	mp.stencil_pixel_format = p.stencil_pixel_format;
	mp.vertex_layouts = p.vertex_layouts;
	mp.vertex_layout_count = p.vertex_layout_count;
	mp.vertex_attributes = p.vertex_attributes;
	mp.vertex_attribute_count = p.vertex_attribute_count;
	mp.flags = p.flags;
	mp.input_primitive_topology = p.input_primitive_topology;
	mp.max_vertex_amplification_count = p.max_vertex_amplification_count;
	mp.vertex_linked = vLinked.empty() ? nullptr : vLinked.data();
	mp.vertex_linked_count = static_cast<uint32_t>(vLinked.size());
	mp.fragment_linked = fLinked.empty() ? nullptr : fLinked.data();
	mp.fragment_linked_count = static_cast<uint32_t>(fLinked.size());
	mp.private_state = p.private_state;
	mp.tessellation_partition_mode = p.tessellation_partition_mode;
	mp.max_tessellation_factor = p.max_tessellation_factor;
	mp.tessellation_factor_format = p.tessellation_factor_format;
	mp.tessellation_control_point_index_type = p.tessellation_control_point_index_type;
	mp.tessellation_factor_step_function = p.tessellation_factor_step_function;
	mp.tessellation_output_winding_order = p.tessellation_output_winding_order;
	mp.max_vertex_call_stack_depth = p.max_vertex_call_stack_depth;
	mp.max_fragment_call_stack_depth = p.max_fragment_call_stack_depth;

	RgfxPipelineReflection refl = {};
	out.obj_id = api->render_pipeline_create(m_dev, &mp, &refl);
	if (outRefl)
		*outRefl = refl;
	out.resource_id = refl.gpu_resource_id;
	out.status = refl.status;
	out.posted = out.obj_id != RGFX_OBJ_NONE && refl.status == RGFX_PIPELINE_OK;
	return out;
}

RgfxCreated RgfxSerializer::createMeshRenderPipelineDirect(const RgfxMeshRenderPipelineParams &p,
                                                           RgfxPipelineReflection *outRefl,
                                                           RgfxMeshPipelineReflection *outMesh)
{
	RgfxCreated out = {};
	if (outRefl)
		std::memset(outRefl, 0, sizeof(*outRefl));
	if (outMesh)
		std::memset(outMesh, 0, sizeof(*outMesh));
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;

	auto oLinked = toM2vLinkedVec(p.object_linked, p.object_linked_count);
	auto mLinked = toM2vLinkedVec(p.mesh_linked, p.mesh_linked_count);
	auto fLinked = toM2vLinkedVec(p.fragment_linked, p.fragment_linked_count);

	M2vMeshRenderPipelineParams mp = {};
	mp.object = toM2vFunc(p.object);
	mp.mesh = toM2vFunc(p.mesh);
	mp.fragment = toM2vFunc(p.fragment);
	mp.label = p.label;
	mp.raster_sample_count = p.raster_sample_count;
	mp.color_attachment_count = p.color_attachment_count;
	std::memcpy(mp.colors, p.colors, sizeof(mp.colors));
	mp.depth_pixel_format = p.depth_pixel_format;
	mp.stencil_pixel_format = p.stencil_pixel_format;
	mp.flags = p.flags;
	mp.max_total_threads_per_object_threadgroup = p.max_total_threads_per_object_threadgroup;
	mp.max_total_threads_per_mesh_threadgroup = p.max_total_threads_per_mesh_threadgroup;
	mp.max_total_threadgroups_per_mesh_grid = p.max_total_threadgroups_per_mesh_grid;
	mp.payload_memory_length = p.payload_memory_length;
	mp.max_vertex_amplification_count = p.max_vertex_amplification_count;
	std::memcpy(mp.required_threads_per_object_threadgroup,
	            p.required_threads_per_object_threadgroup,
	            sizeof(mp.required_threads_per_object_threadgroup));
	std::memcpy(mp.required_threads_per_mesh_threadgroup, p.required_threads_per_mesh_threadgroup,
	            sizeof(mp.required_threads_per_mesh_threadgroup));
	mp.object_linked = oLinked.empty() ? nullptr : oLinked.data();
	mp.object_linked_count = static_cast<uint32_t>(oLinked.size());
	mp.mesh_linked = mLinked.empty() ? nullptr : mLinked.data();
	mp.mesh_linked_count = static_cast<uint32_t>(mLinked.size());
	mp.fragment_linked = fLinked.empty() ? nullptr : fLinked.data();
	mp.fragment_linked_count = static_cast<uint32_t>(fLinked.size());

	RgfxPipelineReflection refl = {};
	RgfxMeshPipelineReflection mesh = {};
	out.obj_id = api->mesh_render_pipeline_create(m_dev, &mp, &refl, &mesh);
	if (outRefl)
		*outRefl = refl;
	if (outMesh)
		*outMesh = mesh;
	out.resource_id = refl.gpu_resource_id;
	out.status = refl.status;
	out.posted = out.obj_id != RGFX_OBJ_NONE && refl.status == RGFX_PIPELINE_OK;
	return out;
}

RgfxCreated RgfxSerializer::createComputePipelineDirect(const RgfxComputePipelineParams &p,
                                                        RgfxPipelineReflection *outRefl)
{
	RgfxCreated out = {};
	if (outRefl)
		std::memset(outRefl, 0, sizeof(*outRefl));
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;

	auto linked = toM2vLinkedVec(p.linked, p.linked_count);
	auto libs = toM2vLibrariesVec(p.libraries, p.library_count);

	M2vComputePipelineParams mp = {};
	mp.function = toM2vFunc(p.function);
	mp.flags = p.flags;
	mp.max_total_threads_per_threadgroup = p.max_total_threads_per_threadgroup;
	mp.max_call_stack_depth = p.max_call_stack_depth;
	mp.stage_input_layouts = p.stage_input_layouts;
	mp.stage_input_layout_count = p.stage_input_layout_count;
	mp.stage_input_attributes = p.stage_input_attributes;
	mp.stage_input_attribute_count = p.stage_input_attribute_count;
	mp.stage_input_index_type = p.stage_input_index_type;
	mp.stage_input_index_buffer_index = p.stage_input_index_buffer_index;
	mp.linked = linked.empty() ? nullptr : linked.data();
	mp.linked_count = static_cast<uint32_t>(linked.size());
	mp.libraries = libs.empty() ? nullptr : libs.data();
	mp.library_count = static_cast<uint32_t>(libs.size());

	RgfxPipelineReflection refl = {};
	out.obj_id = api->compute_pipeline_create(m_dev, &mp, &refl);
	if (outRefl)
		*outRefl = refl;
	out.resource_id = refl.gpu_resource_id;
	out.status = refl.status;
	out.posted = out.obj_id != RGFX_OBJ_NONE && refl.status == RGFX_PIPELINE_OK;
	return out;
}

RgfxCreated RgfxSerializer::createFunctionHandle(RgfxObjId pipeline,
                                                 const RgfxLinkedFunctionRef &function,
                                                 RgfxFunctionPointerState *state)
{
	RgfxCreated out = {};
	if (state)
		std::memset(state, 0, sizeof(*state));
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || pipeline == RGFX_OBJ_NONE) {
		out.status = kRgfxNoAnswer;
		return out;
	}
	M2vLinkedFunctionRef mf = toM2vLinked(function);
	uint32_t status = RGFX_STATUS_REFUSED;
	out.obj_id = api->function_handle_create(m_dev, pipeline, &mf, &status);
	out.status = status;
	out.posted = out.obj_id != RGFX_OBJ_NONE && status == RGFX_STATUS_OK;
	if (state)
		state->status = status;
	return out;
}

RgfxCreated RgfxSerializer::createFunctionTable(RgfxObjId pipeline, uint64_t count,
                                                RgfxFunctionPointerState *state)
{
	RgfxCreated out = {};
	RgfxFunctionPointerState local = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || pipeline == RGFX_OBJ_NONE) {
		out.status = kRgfxNoAnswer;
		if (state)
			*state = local;
		return out;
	}
	out.obj_id = api->function_table_create(m_dev, pipeline, count, &local);
	if (state)
		*state = local;
	out.resource_id = local.gpu_resource_id;
	out.status = local.status;
	out.posted = out.obj_id != RGFX_OBJ_NONE && local.status == RGFX_STATUS_OK;
	return out;
}

bool RgfxSerializer::setFunctionTable(RgfxObjId table, uint64_t first, const RgfxObjId *handles,
                                      uint64_t count)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || table == RGFX_OBJ_NONE)
		return false;
	return api->function_table_set(m_dev, table, first, handles, count) != 0;
}

RgfxCreated RgfxSerializer::createIcb(const RgfxIcbCreate &desc)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr) {
		out.status = kRgfxNoAnswer;
		return out;
	}
	out.obj_id = api->icb_create(m_dev, &desc, &out.resource_id);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	out.status = out.posted ? RGFX_STATUS_OK : RGFX_STATUS_REFUSED;
	return out;
}

RgfxCreated RgfxSerializer::createRateMap(const RgfxRateMapShape &, RgfxRateMapState *)
{
	RgfxCreated out = {};
	out.status = kRgfxNoAnswer;
	return out;
}

uint32_t RgfxSerializer::resetRateMap(RgfxObjId, const RgfxRateMapShape &, RgfxRateMapState *)
{
	return kRgfxNoAnswer;
}

uint32_t RgfxSerializer::queryRateMap(RgfxObjId, uint32_t, uint64_t, RgfxObjId, float, float,
                                      uint64_t values[3])
{
	if (values) {
		values[0] = 0;
		values[1] = 0;
		values[2] = 0;
	}
	return kRgfxNoAnswer;
}

RgfxCreated RgfxSerializer::createEvent()
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;
	out.obj_id = api->event_create(m_dev);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

RgfxCreated RgfxSerializer::createFence()
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;
	out.obj_id = api->fence_create(m_dev);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

RgfxCreated RgfxSerializer::createSharedEvent(uint64_t initial_value)
{
	RgfxCreated out = {};
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;
	out.obj_id = api->shared_event_create(m_dev, initial_value, -1, nullptr);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

RgfxCreated RgfxSerializer::bindSurfaceEvent(uint32_t port)
{
	RgfxCreated out = {};
	if (port == 0 || m_iogpuConn == IO_OBJECT_NULL)
		return out;
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return out;
	int32_t fd = -1;
	uint64_t curVal = 0;
	if (!rgfxEventOpenFd(m_iogpuConn, port, &fd, &curVal) || fd < 0)
		return out;
	// `shared_event_create` adopts ownership of `fd`.
	out.obj_id = api->shared_event_create(m_dev, curVal, fd, nullptr);
	out.posted = out.obj_id != RGFX_OBJ_NONE;
	return out;
}

bool RgfxSerializer::setSharedEventValue(RgfxObjId event, uint64_t value)
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr || event == RGFX_OBJ_NONE)
		return false;
	api->shared_event_set_signaled_value(m_dev, event, value);
	return true;
}

bool RgfxSerializer::destroy(RgfxObjId obj_id, std::function<void()> after, bool /*atOnce*/)
{
	if (obj_id != RGFX_OBJ_NONE && m_dev != nullptr) {
		if (const M2vApi *api = rgfxM2vApi())
			api->object_destroy(m_dev, obj_id);
	}
	if (after)
		m_retires.release(m_retires.stamp(), std::move(after));
	return true;
}
