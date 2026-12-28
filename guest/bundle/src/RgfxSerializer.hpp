/*
 * RgfxSerializer: direct in-process dual-ABI bridge between Mach-O GPUBundle
 * (reims-graphics.bundle) and the Linux ELF Vulkan runtime (/reims/libm2v_unix.so).
 *
 * All resource lifecycle and query calls execute directly on the calling thread via
 * M2vApi with zero RGFX wire serialization, zero ring buffers, zero BAR bounce memory,
 * and zero integer handle tables.
 */

#ifndef RGFX_SERIALIZER_HPP_
#define RGFX_SERIALIZER_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_map>
#include <vector>

#include "RgfxObjectModel.hpp"
#include "RgfxUnixRuntime.hpp"
#include "reims_graphics_wire.h"

static constexpr uint32_t kRgfxNoAnswer = UINT32_MAX;

/// The MTLResourceOptions bits forwarded to RtPlatform: CPU cache mode (0-3),
/// storage mode (4-7), hazard tracking mode (8-9), and Metal private read-only bit 24.
constexpr uint32_t kRgfxHostResourceOptions = 0xfu | (0xfu << 4) | (0x3u << 8) | (1u << 24);

constexpr uint32_t RgfxHostResourceOptions(uint32_t options)
{
	return options & kRgfxHostResourceOptions;
}

struct RgfxSamplerParams {
	uint32_t min_filter;
	uint32_t mag_filter;
	uint32_t mip_filter;
	uint32_t s_address_mode;
	uint32_t t_address_mode;
	uint32_t r_address_mode;
	uint32_t border_color;
	uint32_t compare_function;
	uint32_t max_anisotropy;
	float lod_min_clamp;
	float lod_max_clamp;
	uint32_t flags;
	uint32_t reduction_mode;
	float lod_bias;
};
static_assert(sizeof(RgfxSamplerParams) == sizeof(M2vSamplerParams),
              "RgfxSamplerParams matches M2vSamplerParams");

struct RgfxFunctionRef {
	RgfxObjId library;
	const char *entry_point;
	const RgfxFunctionConstant *constants;
	uint32_t constant_count;
};

struct RgfxLinkedFunctionRef {
	RgfxFunctionRef function;
	uint32_t list;
	uint32_t options;
	const char *group;
	const char *specialized_name;
};

struct RgfxPipelineLibraryRef {
	RgfxObjId library;
	const char *install_name;
};

struct RgfxRenderPipelineParams {
	RgfxFunctionRef vertex;
	RgfxFunctionRef fragment;
	const char *label;
	uint32_t raster_sample_count;
	uint32_t color_attachment_count;
	RgfxColorAttachmentDesc colors[8];
	uint32_t depth_pixel_format;
	uint32_t stencil_pixel_format;
	const RgfxVertexBufferLayout *vertex_layouts;
	uint32_t vertex_layout_count;
	const RgfxVertexAttribute *vertex_attributes;
	uint32_t vertex_attribute_count;
	uint32_t flags;
	uint32_t input_primitive_topology;
	uint32_t max_vertex_amplification_count;
	const RgfxLinkedFunctionRef *vertex_linked;
	uint32_t vertex_linked_count;
	const RgfxLinkedFunctionRef *fragment_linked;
	uint32_t fragment_linked_count;
	const RgfxRenderPipelinePrivateState *private_state;
	uint32_t tessellation_partition_mode;
	uint32_t max_tessellation_factor;
	uint32_t tessellation_factor_format;
	uint32_t tessellation_control_point_index_type;
	uint32_t tessellation_factor_step_function;
	uint32_t tessellation_output_winding_order;
	uint32_t max_vertex_call_stack_depth;
	uint32_t max_fragment_call_stack_depth;
};

struct RgfxMeshRenderPipelineParams {
	RgfxFunctionRef object;
	RgfxFunctionRef mesh;
	RgfxFunctionRef fragment;
	const char *label;
	uint32_t raster_sample_count;
	uint32_t color_attachment_count;
	RgfxColorAttachmentDesc colors[8];
	uint32_t depth_pixel_format;
	uint32_t stencil_pixel_format;
	uint32_t flags;
	uint32_t max_total_threads_per_object_threadgroup;
	uint32_t max_total_threads_per_mesh_threadgroup;
	uint32_t max_total_threadgroups_per_mesh_grid;
	uint32_t payload_memory_length;
	uint32_t max_vertex_amplification_count;
	uint32_t required_threads_per_object_threadgroup[3];
	uint32_t required_threads_per_mesh_threadgroup[3];
	const RgfxLinkedFunctionRef *object_linked;
	uint32_t object_linked_count;
	const RgfxLinkedFunctionRef *mesh_linked;
	uint32_t mesh_linked_count;
	const RgfxLinkedFunctionRef *fragment_linked;
	uint32_t fragment_linked_count;
};

struct RgfxComputePipelineParams {
	RgfxFunctionRef function;
	uint32_t flags;
	uint32_t max_total_threads_per_threadgroup;
	uint32_t max_call_stack_depth;
	const RgfxVertexBufferLayout *stage_input_layouts;
	uint32_t stage_input_layout_count;
	const RgfxVertexAttribute *stage_input_attributes;
	uint32_t stage_input_attribute_count;
	uint32_t stage_input_index_type;
	uint32_t stage_input_index_buffer_index;
	const RgfxLinkedFunctionRef *linked;
	uint32_t linked_count;
	const RgfxPipelineLibraryRef *libraries;
	uint32_t library_count;
};

struct RgfxCreated {
	RgfxObjId obj_id = RGFX_OBJ_NONE;
	uint64_t gpu_address = 0;
	uint64_t resource_id = 0;
	uint64_t seqno = 0;
	bool posted = false;
	uint32_t status = 0;
	void *contents = nullptr;
	uint64_t size_bytes = 0;
	bool sharesAddress = false;
};

struct RgfxRateMapShape {
	struct Layer {
		uint32_t horizontal_count = 0;
		uint32_t vertical_count = 0;
		std::vector<float> samples;
	};
	uint64_t screen_width = 0;
	uint64_t screen_height = 0;
	uint64_t screen_depth = 0;
	bool mutability_set = false;
	uint32_t mutability = 0;
	std::vector<Layer> layers;
};

/// Holds destroy give-backs (such as slab subrange releases) until all command buffers
/// committed before the destroy have completed on the GPU.
class RgfxRetireGate {
public:
	RgfxRetireGate() : m_doneRing(8, 0) {}
	RgfxRetireGate(const RgfxRetireGate &) = delete;
	RgfxRetireGate &operator=(const RgfxRetireGate &) = delete;

	uint64_t committed();
	void completed(uint64_t serial);
	uint64_t stamp() const;
	void release(uint64_t stamp, std::function<void()> after);
	void close();
	size_t held() const;
	size_t peak() const;

private:
	mutable std::mutex m_lock;
	uint64_t m_last = 0;
	uint64_t m_oldest = 1;
	std::vector<uint64_t> m_doneRing;
	std::multimap<uint64_t, std::function<void()>> m_held;
	size_t m_peak = 0;
	bool m_closed = false;
};

class RgfxSerializer {
public:
	RgfxSerializer(M2vDevice *dev, io_connect_t iogpuConn);
	~RgfxSerializer();

	RgfxSerializer(const RgfxSerializer &) = delete;
	RgfxSerializer &operator=(const RgfxSerializer &) = delete;

	M2vDevice *m2vDevice() const { return m_dev; }
	io_connect_t iogpuConn() const { return m_iogpuConn; }
	RgfxCallbackDispatcher *callbacks() const { return m_callbacks.get(); }
	bool isUnifiedMemory() const { return memoryProperties().unified; }
	bool isVenus() const { return memoryProperties().venus; }

	uint64_t registerCallback(RgfxCallbackDispatcher::CallbackFn fn);
	void cancelCallback(uint64_t cookie);

	// --- feature capabilities -------------------------------------------------
	bool sharesEvents() const { return m_iogpuConn != IO_OBJECT_NULL; }
	bool carriesPrivateRenderState() const { return true; }
	bool carriesTextureDidModifyData() const { return true; }
	bool carriesBufferEscaped() const { return true; }
	bool carriesFunctionPointers() const { return true; }
	bool carriesRateMaps() const { return false; }
	bool carriesDynamicLibraries() const { return false; }
	bool sharesPipelines() const { return false; }
	bool managedAtCopy() const { return isUnifiedMemory(); }

	// --- queues ---------------------------------------------------------------
	RgfxCreated createQueue(uint32_t flags = 0);
	void destroyQueue(RgfxObjId obj_id);

	// --- device queries -------------------------------------------------------
	bool heapTextureSizeAndAlign(const RgfxTextureDescriptor &desc, uint64_t *size,
	                             uint64_t *align);
	uint32_t queryArgumentLayoutOfDescriptors(const RgfxArgumentDescriptor *descriptors,
	                                          uint32_t count, std::vector<uint8_t> &outBytes);
	uint32_t queryArgumentLayoutOfFunction(RgfxObjId library, const char *entry_point,
	                                       const RgfxFunctionConstant *constants,
	                                       uint32_t constant_count, uint32_t buffer_index,
	                                       std::vector<uint8_t> &outBytes);

	// --- heaps & buffers ------------------------------------------------------
	RgfxCreated createHeap(uint64_t size_bytes, uint32_t options, int32_t heap_type,
	                       uint64_t align = kDefaultAddressAlign);
	RgfxCreated createHeapNoCopy(void *ptr, uint64_t size_bytes, uint32_t options,
	                             int32_t heap_type, std::function<void()> dealloc = {});
	uint64_t setHeapPurgeable(RgfxObjId heap, uint64_t state);

	RgfxCreated createBuffer(uint64_t length, uint32_t options,
	                         uint64_t align = kDefaultAddressAlign);
	RgfxCreated createBufferNoCopy(void *ptr, uint64_t length, uint32_t options,
	                               uint64_t zero_from = UINT64_MAX,
	                               std::function<void()> dealloc = {});
	RgfxCreated createBufferAtOffset(RgfxObjId heap, uint64_t offset, uint64_t length,
	                                 uint32_t options);

	bool bufferDidModifyRange(RgfxObjId buffer, uint64_t location, uint64_t length);
	bool textureDidModifyData(RgfxObjId texture);
	bool bufferEscaped(RgfxObjId buffer, uint32_t kind = 0);
	uint64_t setBufferPurgeable(RgfxObjId buffer, uint64_t state);

	// --- textures & IOSurface -------------------------------------------------
	void releaseResourceId(uint64_t) {}
	void releaseAddress(uint64_t) {}
	bool refused(const RgfxCreated &created) const
	{
		return !created.posted || created.obj_id == RGFX_OBJ_NONE;
	}

	RgfxCreated createTexture(const RgfxTextureDescriptor &desc, RgfxObjId heap = RGFX_OBJ_NONE,
	                          uint64_t heap_offset = 0, uint64_t align = kDefaultAddressAlign,
	                          uint64_t span = 1);
	RgfxCreated createManagedTexture(const RgfxTextureDescriptor &desc, RgfxObjId cpu_buffer,
	                                 uint32_t bytes_per_block, uint32_t block_width,
	                                 uint32_t block_height, uint32_t flags,
	                                 uint64_t align = kDefaultAddressAlign, uint64_t span = 1);
	bool textureReplaceRegion(RgfxObjId texture, uint32_t level, uint32_t slice,
	                          const uint32_t origin[3], const uint32_t size[3]);
	bool textureReplaceRegionBytes(RgfxObjId texture, uint32_t level, uint32_t slice,
	                               const uint32_t origin[3], const uint32_t size[3],
	                               const void *bytes, uint64_t bytes_per_row,
	                               uint64_t bytes_per_image);
	bool textureGetBytes(RgfxObjId texture, uint32_t level, uint32_t slice,
	                     const uint32_t origin[3], const uint32_t size[3], void *out_bytes,
	                     uint64_t bytes_per_row, uint64_t bytes_per_image);
	RgfxCreated createTextureView(const RgfxTextureView &view);
	RgfxCreated createTextureFromBuffer(RgfxObjId buffer, uint64_t offset, uint64_t bytes_per_row,
	                                    const RgfxTextureDescriptor &desc);
	RgfxCreated createLinearTextureFromBuffer(RgfxObjId buffer, uint64_t offset,
	                                          uint64_t bytes_per_row, uint64_t bytes_per_image,
	                                          const RgfxTextureDescriptor &desc);
	RgfxCreated createTextureFromIOSurfaceDirect(int32_t dmabuf_fd, uint64_t alloc_size,
	                                             void *base_ptr, uint32_t surface_id,
	                                             uint32_t plane, uint64_t plane_offset,
	                                             uint64_t bytes_per_row,
	                                             const RgfxSurfaceFacts &facts,
	                                             const RgfxTextureDescriptor &desc,
	                                             std::function<void()> dealloc = {});
	uint64_t setTexturePurgeable(RgfxObjId texture, uint64_t state);
	void evictIOSurfaceCache(uint32_t surface_id);

	// --- state objects, shaders, pipelines & ICB ------------------------------
	RgfxCreated createSampler(const RgfxSamplerParams &params);
	RgfxCreated createDepthStencil(uint32_t depth_compare, bool depth_write_enabled,
	                               const RgfxStencilDescriptor *front,
	                               const RgfxStencilDescriptor *back);
	RgfxCreated createLibrary(const void *bytes, uint64_t byte_length,
	                          const uint8_t *key = nullptr);
	RgfxCreated lookupLibrary(const uint8_t *key, uint64_t slice_size);
	void setLibraryKey(RgfxObjId, const uint8_t *) {}
	RgfxCreated createDynamicLibrary(RgfxObjId library);

	RgfxCreated createRenderPipelineDirect(const RgfxRenderPipelineParams &params,
	                                       RgfxPipelineReflection *outRefl);
	RgfxCreated createMeshRenderPipelineDirect(const RgfxMeshRenderPipelineParams &params,
	                                           RgfxPipelineReflection *outRefl,
	                                           RgfxMeshPipelineReflection *outMesh);
	RgfxCreated createComputePipelineDirect(const RgfxComputePipelineParams &params,
	                                        RgfxPipelineReflection *outRefl);

	RgfxCreated createFunctionHandle(RgfxObjId pipeline, const RgfxLinkedFunctionRef &function,
	                                 RgfxFunctionPointerState *state);
	RgfxCreated createFunctionTable(RgfxObjId pipeline, uint64_t count,
	                                RgfxFunctionPointerState *state);
	bool setFunctionTable(RgfxObjId table, uint64_t first, const RgfxObjId *handles,
	                      uint64_t count);
	RgfxCreated createIcb(const RgfxIcbCreate &desc);

	RgfxCreated createRateMap(const RgfxRateMapShape &shape, RgfxRateMapState *state);
	uint32_t resetRateMap(RgfxObjId map, const RgfxRateMapShape &shape, RgfxRateMapState *state);
	uint32_t queryRateMap(RgfxObjId map, uint32_t query, uint64_t at, RgfxObjId buffer, float x,
	                      float y, uint64_t values[3]);

	// --- sync objects ---------------------------------------------------------
	RgfxCreated createEvent();
	RgfxCreated createFence();
	RgfxCreated createSharedEvent(uint64_t initial_value);
	RgfxCreated bindSurfaceEvent(uint32_t port);
	bool setSharedEventValue(RgfxObjId event, uint64_t value);

	// --- command buffers in flight & retirement -------------------------------
	uint64_t commandBufferCommitted() { return m_retires.committed(); }
	void commandBufferDone(uint64_t serial) { m_retires.completed(serial); }
	size_t heldGiveBacks() const { return m_retires.held(); }
	size_t heldGiveBacksPeak() const { return m_retires.peak(); }

	bool destroy(RgfxObjId obj_id, std::function<void()> after = {}, bool atOnce = false);

	static constexpr uint64_t kDefaultAddressAlign = 256;
	static constexpr uint64_t kHeapAddressAlign = 0x40000;

private:
	M2vDevice *m_dev = nullptr;
	io_connect_t m_iogpuConn = IO_OBJECT_NULL;
	std::unique_ptr<RgfxCallbackDispatcher> m_callbacks;

	struct MemoryProperties {
		bool unified = false;
		bool venus = false;
	};
	const MemoryProperties &memoryProperties() const;
	mutable std::once_flag m_memoryOnce;
	mutable MemoryProperties m_memory;

	typedef std::array<uint8_t, sizeof(RgfxTextureDescriptor)> SizeKey;
	struct SizeKeyHash {
		size_t operator()(const SizeKey &key) const;
	};
	struct SizeAnswer {
		uint64_t size;
		uint64_t align;
	};
	std::mutex m_sizesLock;
	std::unordered_map<SizeKey, SizeAnswer, SizeKeyHash> m_sizes;

	RgfxRetireGate m_retires;
};

#endif // RGFX_SERIALIZER_HPP_
