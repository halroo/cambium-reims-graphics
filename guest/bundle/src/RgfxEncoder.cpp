/*
 * RgfxEncoder: direct in-process dual-ABI command buffer and encoder execution
 * over /reims/libm2v_unix.so (RgfxEncoder.hpp).
 */

#include "RgfxEncoder.hpp"

#include <array>
#include <atomic>
#include <cstring>

namespace {

std::atomic<uint64_t> g_nextKeepStamp{1};

template <typename T>
std::vector<T> copyVec(const T *elems, uint32_t count)
{
	if (elems == nullptr || count == 0)
		return {};
	return std::vector<T>(elems, elems + count);
}

std::array<uint64_t, 3> copyArr3(const uint64_t a[3])
{
	if (a == nullptr)
		return {0, 0, 0};
	return {a[0], a[1], a[2]};
}

} // namespace

RgfxEncoder::RgfxEncoder(M2vDevice *dev, RgfxObjId queue_obj_id)
    : m_isSegment(false),
      m_keepStamp(g_nextKeepStamp.fetch_add(1, std::memory_order_relaxed))
{
	if (const M2vApi *api = rgfxM2vApi();
	    api != nullptr && dev != nullptr && queue_obj_id != RGFX_OBJ_NONE) {
		m_cmdbuf = api->cmdbuf_create(dev, queue_obj_id);
	}
}

RgfxEncoder::RgfxEncoder(SegmentOf of)
    : m_isSegment(true),
      m_keepStamp(of.parent.m_keepStamp),
      m_keep(of.parent.m_keepLocked != nullptr ? of.parent.m_keepLocked : of.parent.m_keep),
      m_keepLocked(of.parent.m_keepLocked),
      m_keepContext(of.parent.m_keepContext)
{
}

RgfxEncoder::~RgfxEncoder()
{
	endEncoder();
	if (m_cmdbuf != nullptr) {
		if (const M2vApi *api = rgfxM2vApi())
			api->cmdbuf_destroy(m_cmdbuf);
		m_cmdbuf = nullptr;
	}
}

void RgfxEncoder::noteSurfaceWriteId(uint32_t surfaceId)
{
	if (surfaceId == 0)
		return;
	if (__builtin_expect(m_isSegment, 0)) {
		if (m_segmentSurfaceWrites.empty() || m_segmentSurfaceWrites.back() != surfaceId)
			m_segmentSurfaceWrites.push_back(surfaceId);
		return;
	}
	if (m_cmdbuf != nullptr) {
		if (const M2vApi *api = rgfxM2vApi())
			api->cmdbuf_note_surface_write(m_cmdbuf, surfaceId);
	}
}

// --- framing ----------------------------------------------------------------

void RgfxEncoder::beginRenderPass(RgfxRenderPassDesc desc,
                                  const RgfxRenderPassColorAttachment *colors, uint32_t color_count,
                                  const RgfxRenderPassSamplePositions *positions,
                                  const RgfxRenderPassVisibility *visibility,
                                  const RgfxRenderPassRateMap * /*rate_map*/)
{
	endEncoder();
	m_encoderOpen = true;
	if (m_cmdbuf == nullptr)
		return;
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr)
		return;
	desc.color_count = color_count;
	desc.flags &= ~(RGFX_PASS_FLAG_SAMPLE_POSITIONS | RGFX_PASS_FLAG_VISIBILITY_RESULT |
	                RGFX_PASS_FLAG_RATE_MAP);
	if (positions != nullptr)
		desc.flags |= RGFX_PASS_FLAG_SAMPLE_POSITIONS;
	if (visibility != nullptr)
		desc.flags |= RGFX_PASS_FLAG_VISIBILITY_RESULT;
	m_renderEnc = api->cmdbuf_begin_render(m_cmdbuf, &desc, colors, color_count, positions,
	                                       visibility);
}

void RgfxEncoder::beginComputePass()
{
	endEncoder();
	m_encoderOpen = true;
	if (m_cmdbuf == nullptr)
		return;
	if (const M2vApi *api = rgfxM2vApi())
		m_computeEnc = api->cmdbuf_begin_compute(m_cmdbuf, 0, 0);
}

void RgfxEncoder::beginComputePass(uint32_t dispatch_type)
{
	endEncoder();
	m_encoderOpen = true;
	if (m_cmdbuf == nullptr)
		return;
	if (const M2vApi *api = rgfxM2vApi())
		m_computeEnc = api->cmdbuf_begin_compute(m_cmdbuf, 1, dispatch_type);
}

void RgfxEncoder::beginBlitPass()
{
	endEncoder();
	m_encoderOpen = true;
	if (m_cmdbuf == nullptr)
		return;
	if (const M2vApi *api = rgfxM2vApi())
		m_blitEnc = api->cmdbuf_begin_blit(m_cmdbuf);
}

void RgfxEncoder::endEncoder()
{
	m_encoderOpen = false;
	const M2vApi *api = rgfxM2vApi();
	if (m_renderEnc != nullptr) {
		if (api) {
			m_uploadDraws.flush(api, m_renderEnc);
			api->cmdbuf_end_render(m_renderEnc);
		} else {
			m_uploadDraws.clear();
		}
		m_renderEnc = nullptr;
	}
	if (m_computeEnc != nullptr) {
		if (api)
			api->cmdbuf_end_compute(m_computeEnc);
		m_computeEnc = nullptr;
	}
	if (m_blitEnc != nullptr) {
		if (api)
			api->cmdbuf_end_blit(m_blitEnc);
		m_blitEnc = nullptr;
	}
}

void RgfxEncoder::signalEvent(RgfxObjId event, uint64_t value)
{
	if (m_cmdbuf == nullptr || event == RGFX_OBJ_NONE)
		return;
	if (const M2vApi *api = rgfxM2vApi()) {
		if (m_renderEnc != nullptr)
			m_uploadDraws.flush(api, m_renderEnc);
		api->cmdbuf_signal_event(m_cmdbuf, event, value);
	}
}

void RgfxEncoder::waitEvent(RgfxObjId event, uint64_t value)
{
	if (m_cmdbuf == nullptr || event == RGFX_OBJ_NONE)
		return;
	if (const M2vApi *api = rgfxM2vApi()) {
		if (m_renderEnc != nullptr)
			m_uploadDraws.flush(api, m_renderEnc);
		api->cmdbuf_wait_event(m_cmdbuf, event, value);
	}
}

// --- render ops -------------------------------------------------------------

const M2vApi *RgfxEncoder::renderApi()
{
	if (m_renderEnc == nullptr)
		return nullptr;
	const M2vApi *api = rgfxM2vApi();
	if (api != nullptr)
		m_uploadDraws.flush(api, m_renderEnc);
	return api;
}

void RgfxEncoder::renderSetVertexUpload(RgfxObjId buffer, uint64_t offset, uint64_t index)
{
	if (m_isSegment || buffer == RGFX_OBJ_NONE) {
		renderSetVertexBuffer(buffer, offset, index);
		return;
	}
	if (m_renderEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			m_uploadDraws.bind(api, m_renderEnc, buffer, offset, index);
}

void RgfxEncoder::renderSetRenderPipelineState(RgfxObjId pipeline)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetRenderPipelineState(pipeline); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_pipeline(m_renderEnc, pipeline);
}

void RgfxEncoder::renderSetVertexBuffer(RgfxObjId buffer, uint64_t offset, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetVertexBuffer(buffer, offset, index); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_vertex_buffer(m_renderEnc, buffer, offset, index);
}

void RgfxEncoder::renderSetFragmentBuffer(RgfxObjId buffer, uint64_t offset, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetFragmentBuffer(buffer, offset, index); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_fragment_buffer(m_renderEnc, buffer, offset, index);
}

void RgfxEncoder::renderSetFragmentBytes(const void *bytes, uint64_t length, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		std::vector<uint8_t> copy = copyVec(static_cast<const uint8_t *>(bytes),
		                                    static_cast<uint32_t>(length));
		const bool nonNull = bytes != nullptr;
		recordSegmentOp([copy = std::move(copy), length, index, nonNull](RgfxEncoder &e) {
			const void *ptr = !copy.empty() ? static_cast<const void *>(copy.data())
			                                : (nonNull ? static_cast<const void *>("") : nullptr);
			e.renderSetFragmentBytes(ptr, length, index);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_fragment_bytes(m_renderEnc, bytes, length, index);
}

void RgfxEncoder::renderSetObjectBytes(const void *bytes, uint64_t length, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		std::vector<uint8_t> copy = copyVec(static_cast<const uint8_t *>(bytes),
		                                    static_cast<uint32_t>(length));
		const bool nonNull = bytes != nullptr;
		recordSegmentOp([copy = std::move(copy), length, index, nonNull](RgfxEncoder &e) {
			const void *ptr = !copy.empty() ? static_cast<const void *>(copy.data())
			                                : (nonNull ? static_cast<const void *>("") : nullptr);
			e.renderSetObjectBytes(ptr, length, index);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_object_bytes(m_renderEnc, bytes, length, index);
}

void RgfxEncoder::renderSetMeshBytes(const void *bytes, uint64_t length, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		std::vector<uint8_t> copy = copyVec(static_cast<const uint8_t *>(bytes),
		                                    static_cast<uint32_t>(length));
		const bool nonNull = bytes != nullptr;
		recordSegmentOp([copy = std::move(copy), length, index, nonNull](RgfxEncoder &e) {
			const void *ptr = !copy.empty() ? static_cast<const void *>(copy.data())
			                                : (nonNull ? static_cast<const void *>("") : nullptr);
			e.renderSetMeshBytes(ptr, length, index);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_mesh_bytes(m_renderEnc, bytes, length, index);
}

void RgfxEncoder::renderSetFragmentTexture(RgfxObjId texture, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetFragmentTexture(texture, index); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_fragment_texture(m_renderEnc, texture, index);
}

void RgfxEncoder::renderSetViewport(double origin_x, double origin_y, double width, double height,
                                    double znear, double zfar)
{
	m_renderStateSet |= kRgfxRenderStateViewport;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderSetViewport(origin_x, origin_y, width, height, znear, zfar);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_viewport(m_renderEnc, origin_x, origin_y, width, height, znear, zfar);
}

void RgfxEncoder::renderSetScissorRect(uint64_t x, uint64_t y, uint64_t width, uint64_t height)
{
	m_renderStateSet |= kRgfxRenderStateScissor;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetScissorRect(x, y, width, height); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_scissor_rect(m_renderEnc, x, y, width, height);
}

void RgfxEncoder::renderDrawPrimitives(uint64_t primitive_type, uint64_t vertex_start,
                                       uint64_t vertex_count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp(
		    [=](RgfxEncoder &e) { e.renderDrawPrimitives(primitive_type, vertex_start, vertex_count); });
		return;
	}
	if (m_renderEnc == nullptr)
		return;
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_uploadDraws.draw(api, m_renderEnc, primitive_type, vertex_start, vertex_count))
		return;
	m_uploadDraws.flush(api, m_renderEnc);
	api->render_draw_primitives(m_renderEnc, primitive_type, vertex_start, vertex_count);
}

void RgfxEncoder::renderDrawIndexedPrimitives(uint64_t primitive_type, uint64_t index_count,
                                              uint64_t index_type, RgfxObjId index_buffer,
                                              uint64_t index_buffer_offset)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawIndexedPrimitives(primitive_type, index_count, index_type, index_buffer,
			                              index_buffer_offset);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_indexed_primitives(m_renderEnc, primitive_type, index_count,
		                                    index_type, index_buffer, index_buffer_offset);
}

void RgfxEncoder::renderDrawPrimitivesInstances(uint64_t primitive_type, uint64_t vertex_start,
                                                uint64_t vertex_count, uint64_t instance_count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawPrimitivesInstances(primitive_type, vertex_start, vertex_count,
			                                instance_count);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_primitives_instances(m_renderEnc, primitive_type, vertex_start,
		                                      vertex_count, instance_count);
}

void RgfxEncoder::renderDrawPrimitivesBase(uint64_t primitive_type, uint64_t vertex_start,
                                           uint64_t vertex_count, uint64_t instance_count,
                                           uint64_t base_instance)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawPrimitivesBase(primitive_type, vertex_start, vertex_count, instance_count,
			                           base_instance);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_primitives_base(m_renderEnc, primitive_type, vertex_start,
		                                 vertex_count, instance_count, base_instance);
}

void RgfxEncoder::renderDrawPrimitivesIndirect(uint64_t primitive_type, RgfxObjId indirect_buffer,
                                               uint64_t indirect_buffer_offset)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawPrimitivesIndirect(primitive_type, indirect_buffer, indirect_buffer_offset);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_primitives_indirect(m_renderEnc, primitive_type, indirect_buffer,
		                                     indirect_buffer_offset);
}

void RgfxEncoder::renderDrawIndexedPrimitivesInstances(uint64_t primitive_type,
                                                       uint64_t index_count, uint64_t index_type,
                                                       RgfxObjId index_buffer,
                                                       uint64_t index_buffer_offset,
                                                       uint64_t instance_count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawIndexedPrimitivesInstances(primitive_type, index_count, index_type,
			                                       index_buffer, index_buffer_offset,
			                                       instance_count);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_indexed_primitives_instances(
		    m_renderEnc, primitive_type, index_count, index_type, index_buffer,
		    index_buffer_offset, instance_count);
}

void RgfxEncoder::renderDrawIndexedPrimitivesBase(uint64_t primitive_type, uint64_t index_count,
                                                  uint64_t index_type, RgfxObjId index_buffer,
                                                  uint64_t index_buffer_offset,
                                                  uint64_t instance_count, int64_t base_vertex,
                                                  uint64_t base_instance)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawIndexedPrimitivesBase(primitive_type, index_count, index_type, index_buffer,
			                                  index_buffer_offset, instance_count, base_vertex,
			                                  base_instance);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_indexed_primitives_base(
		    m_renderEnc, primitive_type, index_count, index_type, index_buffer,
		    index_buffer_offset, instance_count, base_vertex, base_instance);
}

void RgfxEncoder::renderDrawIndexedPrimitivesIndirect(uint64_t primitive_type, uint64_t index_type,
                                                      RgfxObjId index_buffer,
                                                      uint64_t index_buffer_offset,
                                                      RgfxObjId indirect_buffer,
                                                      uint64_t indirect_buffer_offset)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawIndexedPrimitivesIndirect(primitive_type, index_type, index_buffer,
			                                      index_buffer_offset, indirect_buffer,
			                                      indirect_buffer_offset);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_indexed_primitives_indirect(
		    m_renderEnc, primitive_type, index_type, index_buffer, index_buffer_offset,
		    indirect_buffer, indirect_buffer_offset);
}

void RgfxEncoder::renderDrawPatches(uint64_t number_of_patch_control_points, uint64_t patch_start,
                                    uint64_t patch_count, RgfxObjId patch_index_buffer,
                                    uint64_t patch_index_buffer_offset, uint64_t instance_count,
                                    uint64_t base_instance)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawPatches(number_of_patch_control_points, patch_start, patch_count,
			                    patch_index_buffer, patch_index_buffer_offset, instance_count,
			                    base_instance);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_patches(m_renderEnc, number_of_patch_control_points, patch_start,
		                         patch_count, patch_index_buffer, patch_index_buffer_offset,
		                         instance_count, base_instance);
}

void RgfxEncoder::renderDrawPatchesIndirect(uint64_t number_of_patch_control_points,
                                            RgfxObjId patch_index_buffer,
                                            uint64_t patch_index_buffer_offset,
                                            RgfxObjId indirect_buffer,
                                            uint64_t indirect_buffer_offset)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawPatchesIndirect(number_of_patch_control_points, patch_index_buffer,
			                            patch_index_buffer_offset, indirect_buffer,
			                            indirect_buffer_offset);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_patches_indirect(
		    m_renderEnc, number_of_patch_control_points, patch_index_buffer,
		    patch_index_buffer_offset, indirect_buffer, indirect_buffer_offset);
}

void RgfxEncoder::renderDrawIndexedPatches(uint64_t number_of_patch_control_points,
                                           uint64_t patch_start, uint64_t patch_count,
                                           RgfxObjId patch_index_buffer,
                                           uint64_t patch_index_buffer_offset,
                                           RgfxObjId control_point_index_buffer,
                                           uint64_t control_point_index_buffer_offset,
                                           uint64_t instance_count, uint64_t base_instance)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawIndexedPatches(number_of_patch_control_points, patch_start, patch_count,
			                           patch_index_buffer, patch_index_buffer_offset,
			                           control_point_index_buffer,
			                           control_point_index_buffer_offset, instance_count,
			                           base_instance);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_indexed_patches(
		    m_renderEnc, number_of_patch_control_points, patch_start, patch_count,
		    patch_index_buffer, patch_index_buffer_offset, control_point_index_buffer,
		    control_point_index_buffer_offset, instance_count, base_instance);
}

void RgfxEncoder::renderDrawIndexedPatchesIndirect(
    uint64_t number_of_patch_control_points, RgfxObjId patch_index_buffer,
    uint64_t patch_index_buffer_offset, RgfxObjId control_point_index_buffer,
    uint64_t control_point_index_buffer_offset, RgfxObjId indirect_buffer,
    uint64_t indirect_buffer_offset)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawIndexedPatchesIndirect(
			    number_of_patch_control_points, patch_index_buffer, patch_index_buffer_offset,
			    control_point_index_buffer, control_point_index_buffer_offset, indirect_buffer,
			    indirect_buffer_offset);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_indexed_patches_indirect(
		    m_renderEnc, number_of_patch_control_points, patch_index_buffer,
		    patch_index_buffer_offset, control_point_index_buffer,
		    control_point_index_buffer_offset, indirect_buffer, indirect_buffer_offset);
}

void RgfxEncoder::renderDispatchThreadsPerTile(uint64_t width, uint64_t height, uint64_t depth)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderDispatchThreadsPerTile(width, height, depth); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_dispatch_threads_per_tile(m_renderEnc, width, height, depth);
}

void RgfxEncoder::renderDispatchThreadsPerTileInRegion(uint64_t width, uint64_t height,
                                                       uint64_t depth, uint64_t origin_x,
                                                       uint64_t origin_y, uint64_t origin_z,
                                                       uint64_t region_width,
                                                       uint64_t region_height,
                                                       uint64_t region_depth)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDispatchThreadsPerTileInRegion(width, height, depth, origin_x, origin_y,
			                                       origin_z, region_width, region_height,
			                                       region_depth);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_dispatch_threads_per_tile_in_region(
		    m_renderEnc, width, height, depth, origin_x, origin_y, origin_z, region_width,
		    region_height, region_depth);
}

void RgfxEncoder::renderDispatchThreadsPerTileInRegionIndex(
    uint64_t width, uint64_t height, uint64_t depth, uint64_t origin_x, uint64_t origin_y,
    uint64_t origin_z, uint64_t region_width, uint64_t region_height, uint64_t region_depth,
    uint32_t render_target_array_index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDispatchThreadsPerTileInRegionIndex(
			    width, height, depth, origin_x, origin_y, origin_z, region_width, region_height,
			    region_depth, render_target_array_index);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_dispatch_threads_per_tile_in_region_index(
		    m_renderEnc, width, height, depth, origin_x, origin_y, origin_z, region_width,
		    region_height, region_depth, render_target_array_index);
}

void RgfxEncoder::renderExecuteCommandsInBuffer(RgfxObjId indirect_command_buffer,
                                                uint64_t range_location, uint64_t range_length)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderExecuteCommandsInBuffer(indirect_command_buffer, range_location, range_length);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_execute_commands_in_buffer(m_renderEnc, indirect_command_buffer,
		                                       range_location, range_length);
}

void RgfxEncoder::renderExecuteCommandsIndirect(RgfxObjId indirect_command_buffer,
                                                RgfxObjId indirect_range_buffer,
                                                uint64_t indirect_buffer_offset)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderExecuteCommandsIndirect(indirect_command_buffer, indirect_range_buffer,
			                                indirect_buffer_offset);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_execute_commands_indirect(m_renderEnc, indirect_command_buffer,
		                                      indirect_range_buffer, indirect_buffer_offset);
}

void RgfxEncoder::renderMemoryBarrierWithScope(uint64_t scope, uint64_t after, uint64_t before)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderMemoryBarrierWithScope(scope, after, before); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_memory_barrier_scope(m_renderEnc, scope, after, before);
}

void RgfxEncoder::renderUpdateFence(RgfxObjId fence, uint64_t stages)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderUpdateFence(fence, stages); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_update_fence(m_renderEnc, fence, stages);
}

void RgfxEncoder::renderWaitForFence(RgfxObjId fence, uint64_t stages)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderWaitForFence(fence, stages); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_wait_for_fence(m_renderEnc, fence, stages);
}

void RgfxEncoder::renderSetCullMode(uint64_t cull_mode)
{
	m_renderStateSet |= kRgfxRenderStateCullMode;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetCullMode(cull_mode); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_cull_mode(m_renderEnc, cull_mode);
}

void RgfxEncoder::renderSetFrontFacingWinding(uint64_t winding)
{
	m_renderStateSet |= kRgfxRenderStateFrontFacing;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetFrontFacingWinding(winding); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_front_facing_winding(m_renderEnc, winding);
}

void RgfxEncoder::renderSetTriangleFillMode(uint64_t fill_mode)
{
	m_renderStateSet |= kRgfxRenderStateFillMode;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetTriangleFillMode(fill_mode); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_triangle_fill_mode(m_renderEnc, fill_mode);
}

void RgfxEncoder::renderSetDepthClipModeSpi(uint64_t mode)
{
	m_renderStateSet |= kRgfxRenderStateDepthClipMode;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetDepthClipModeSpi(mode); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_depth_clip_mode(m_renderEnc, mode);
}

void RgfxEncoder::renderSetProvokingVertexMode(uint64_t mode)
{
	m_renderStateSet |= kRgfxRenderStateProvokingVertex;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetProvokingVertexMode(mode); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_provoking_vertex_mode(m_renderEnc, mode);
}

void RgfxEncoder::renderSetDepthStoreAction(uint64_t store_action)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetDepthStoreAction(store_action); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_depth_store_action(m_renderEnc, store_action);
}

void RgfxEncoder::renderSetStencilStoreAction(uint64_t store_action)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetStencilStoreAction(store_action); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_stencil_store_action(m_renderEnc, store_action);
}

void RgfxEncoder::renderSetStencilStoreActionOptions(uint64_t store_action_options)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp(
		    [=](RgfxEncoder &e) { e.renderSetStencilStoreActionOptions(store_action_options); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_stencil_store_action_options(m_renderEnc, store_action_options);
}

void RgfxEncoder::renderSetDepthStoreActionOptions(uint64_t store_action_options)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp(
		    [=](RgfxEncoder &e) { e.renderSetDepthStoreActionOptions(store_action_options); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_depth_store_action_options(m_renderEnc, store_action_options);
}

void RgfxEncoder::renderSetColorStoreAction(uint64_t store_action, uint64_t color_attachment_index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderSetColorStoreAction(store_action, color_attachment_index);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_color_store_action(m_renderEnc, store_action, color_attachment_index);
}

void RgfxEncoder::renderSetColorStoreActionOptions(uint64_t store_action_options,
                                                   uint64_t color_attachment_index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderSetColorStoreActionOptions(store_action_options, color_attachment_index);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_color_store_action_options(m_renderEnc, store_action_options,
		                                           color_attachment_index);
}

void RgfxEncoder::renderSetVisibilityResultMode(uint64_t mode, uint64_t offset)
{
	m_renderStateSet |= kRgfxRenderStateVisibility;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetVisibilityResultMode(mode, offset); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_visibility_result_mode(m_renderEnc, mode, offset);
}

void RgfxEncoder::renderSetVertexAmplificationMode(uint64_t mode, uint64_t value)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetVertexAmplificationMode(mode, value); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_vertex_amplification_mode(m_renderEnc, mode, value);
}

void RgfxEncoder::renderSetVertexBufferOffset(uint64_t offset, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetVertexBufferOffset(offset, index); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_vertex_buffer_offset(m_renderEnc, offset, index);
}

void RgfxEncoder::renderSetFragmentBufferOffset(uint64_t offset, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetFragmentBufferOffset(offset, index); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_fragment_buffer_offset(m_renderEnc, offset, index);
}

void RgfxEncoder::renderSetTileBufferOffset(uint64_t offset, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetTileBufferOffset(offset, index); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_tile_buffer_offset(m_renderEnc, offset, index);
}

void RgfxEncoder::renderSetVertexBufferOffsetAttributeStride(uint64_t offset, uint64_t stride,
                                                             uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp(
		    [=](RgfxEncoder &e) { e.renderSetVertexBufferOffsetAttributeStride(offset, stride, index); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_vertex_buffer_offset_stride(m_renderEnc, offset, stride, index);
}

void RgfxEncoder::renderSetThreadgroupMemoryLength(uint64_t length, uint64_t offset, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp(
		    [=](RgfxEncoder &e) { e.renderSetThreadgroupMemoryLength(length, offset, index); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_threadgroup_memory_length(m_renderEnc, length, offset, index);
}

void RgfxEncoder::renderSetAlphaTestReferenceValue(float reference_value)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetAlphaTestReferenceValue(reference_value); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_alpha_test_ref(m_renderEnc, reference_value);
}

void RgfxEncoder::renderSetLineWidth(float line_width)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetLineWidth(line_width); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_line_width(m_renderEnc, line_width);
}

void RgfxEncoder::renderSetPointSize(float point_size)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetPointSize(point_size); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_point_size(m_renderEnc, point_size);
}

void RgfxEncoder::renderSetTessellationFactorScale(float scale)
{
	m_renderStateSet |= kRgfxRenderStateTessellationScale;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetTessellationFactorScale(scale); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_tessellation_scale(m_renderEnc, scale);
}

void RgfxEncoder::renderSetBlendColor(float red, float green, float blue, float alpha)
{
	m_renderStateSet |= kRgfxRenderStateBlendColor;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetBlendColor(red, green, blue, alpha); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_blend_color(m_renderEnc, red, green, blue, alpha);
}

void RgfxEncoder::renderSetDepthBias(float depth_bias, float slope_scale, float clamp)
{
	m_renderStateSet |= kRgfxRenderStateDepthBias;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetDepthBias(depth_bias, slope_scale, clamp); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_depth_bias(m_renderEnc, depth_bias, slope_scale, clamp);
}

void RgfxEncoder::renderSetViewportTransformEnabled(bool enabled)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetViewportTransformEnabled(enabled); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_viewport_transform_enabled(m_renderEnc, enabled ? 1 : 0);
}

void RgfxEncoder::renderSetPrimitiveRestartEnabled(uint64_t index, bool enabled)
{
	m_renderStateSet |= kRgfxRenderStatePrimitiveRestart;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetPrimitiveRestartEnabled(index, enabled); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_primitive_restart_enabled(m_renderEnc, index, enabled ? 1 : 0);
}

void RgfxEncoder::renderSetStencilReferenceValues(uint32_t front_reference_value,
                                                  uint32_t back_reference_value)
{
	m_renderStateSet |= kRgfxRenderStateStencilReference;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderSetStencilReferenceValues(front_reference_value, back_reference_value);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_stencil_reference_values(m_renderEnc, front_reference_value,
		                                         back_reference_value);
}

void RgfxEncoder::renderSetDepthCleared()
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([](RgfxEncoder &e) { e.renderSetDepthCleared(); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_depth_cleared(m_renderEnc);
}

void RgfxEncoder::renderSetStencilCleared()
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([](RgfxEncoder &e) { e.renderSetStencilCleared(); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_stencil_cleared(m_renderEnc);
}

void RgfxEncoder::renderSetDepthStencilState(RgfxObjId depth_stencil_state)
{
	m_renderStateSet |= kRgfxRenderStateDepthStencil;
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetDepthStencilState(depth_stencil_state); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_depth_stencil_state(m_renderEnc, depth_stencil_state);
}

void RgfxEncoder::renderSetColorResolveTexture(RgfxObjId texture, uint64_t slice,
                                               uint64_t depth_plane, uint64_t level, uint64_t index,
                                               uint32_t y_invert)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderSetColorResolveTexture(texture, slice, depth_plane, level, index, y_invert);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_color_resolve_texture(m_renderEnc, texture, slice, depth_plane, level,
		                                      index, y_invert);
}

void RgfxEncoder::renderSetDepthResolveTexture(RgfxObjId texture, uint64_t slice,
                                               uint64_t depth_plane, uint64_t level,
                                               uint32_t y_invert)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderSetDepthResolveTexture(texture, slice, depth_plane, level, y_invert);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_depth_resolve_texture(m_renderEnc, texture, slice, depth_plane, level,
		                                      y_invert);
}

void RgfxEncoder::renderSetStencilResolveTexture(RgfxObjId texture, uint64_t slice,
                                                 uint64_t depth_plane, uint64_t level,
                                                 uint32_t y_invert)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderSetStencilResolveTexture(texture, slice, depth_plane, level, y_invert);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_stencil_resolve_texture(m_renderEnc, texture, slice, depth_plane, level,
		                                        y_invert);
}

void RgfxEncoder::renderSetTessellationFactorBuffer(RgfxObjId buffer, uint64_t offset,
                                                    uint64_t instance_stride)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderSetTessellationFactorBuffer(buffer, offset, instance_stride);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_tessellation_factor_buffer(m_renderEnc, buffer, offset,
		                                           instance_stride);
}

void RgfxEncoder::renderSetVertexBuffers(uint64_t range_location, const RgfxBufferBinding *bindings,
                                         uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(bindings, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetVertexBuffers(range_location, v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_buffers(m_renderEnc, M2V_STAGE_VERTEX, range_location, bindings, count);
}

void RgfxEncoder::renderSetFragmentBuffers(uint64_t range_location,
                                           const RgfxBufferBinding *bindings, uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(bindings, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetFragmentBuffers(range_location, v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_buffers(m_renderEnc, M2V_STAGE_FRAGMENT, range_location, bindings,
		                        count);
}

void RgfxEncoder::renderSetTileBuffers(uint64_t range_location, const RgfxBufferBinding *bindings,
                                       uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(bindings, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetTileBuffers(range_location, v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_buffers(m_renderEnc, M2V_STAGE_TILE, range_location, bindings, count);
}

void RgfxEncoder::renderSetVertexBuffersAttributeStrides(uint64_t range_location,
                                                         const RgfxBufferStrideBinding *bindings,
                                                         uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(bindings, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetVertexBuffersAttributeStrides(range_location, v.data(),
			                                         static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_vertex_buffers_strides(m_renderEnc, range_location, bindings, count);
}

void RgfxEncoder::renderSetVertexTextures(uint64_t range_location,
                                          const RgfxTextureBinding *textures, uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(textures, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetVertexTextures(range_location, v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_textures(m_renderEnc, M2V_STAGE_VERTEX, range_location, textures,
		                         count);
}

void RgfxEncoder::renderSetFragmentTextures(uint64_t range_location,
                                            const RgfxTextureBinding *textures, uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(textures, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetFragmentTextures(range_location, v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_textures(m_renderEnc, M2V_STAGE_FRAGMENT, range_location, textures,
		                         count);
}

void RgfxEncoder::renderSetTileTextures(uint64_t range_location, const RgfxTextureBinding *textures,
                                        uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(textures, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetTileTextures(range_location, v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_textures(m_renderEnc, M2V_STAGE_TILE, range_location, textures, count);
}

void RgfxEncoder::renderSetVertexSamplerStates(uint64_t range_location,
                                               const RgfxSamplerBinding *samplers, uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(samplers, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetVertexSamplerStates(range_location, v.data(),
			                               static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_samplers(m_renderEnc, M2V_STAGE_VERTEX, range_location, samplers,
		                         count);
}

void RgfxEncoder::renderSetFragmentSamplerStates(uint64_t range_location,
                                                 const RgfxSamplerBinding *samplers, uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(samplers, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetFragmentSamplerStates(range_location, v.data(),
			                                 static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_samplers(m_renderEnc, M2V_STAGE_FRAGMENT, range_location, samplers,
		                         count);
}

void RgfxEncoder::renderSetTileSamplerStates(uint64_t range_location,
                                             const RgfxSamplerBinding *samplers, uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(samplers, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetTileSamplerStates(range_location, v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_samplers(m_renderEnc, M2V_STAGE_TILE, range_location, samplers, count);
}

void RgfxEncoder::renderSetVertexSamplerStatesLodClamps(uint64_t range_location,
                                                        const RgfxSamplerLodBinding *samplers,
                                                        uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(samplers, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetVertexSamplerStatesLodClamps(range_location, v.data(),
			                                        static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_samplers_lod(m_renderEnc, M2V_STAGE_VERTEX, range_location, samplers,
		                             count);
}

void RgfxEncoder::renderSetFragmentSamplerStatesLodClamps(uint64_t range_location,
                                                          const RgfxSamplerLodBinding *samplers,
                                                          uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(samplers, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetFragmentSamplerStatesLodClamps(range_location, v.data(),
			                                          static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_samplers_lod(m_renderEnc, M2V_STAGE_FRAGMENT, range_location, samplers,
		                             count);
}

void RgfxEncoder::renderSetTileSamplerStatesLodClamps(uint64_t range_location,
                                                      const RgfxSamplerLodBinding *samplers,
                                                      uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(samplers, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetTileSamplerStatesLodClamps(range_location, v.data(),
			                                      static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_samplers_lod(m_renderEnc, M2V_STAGE_TILE, range_location, samplers,
		                             count);
}

void RgfxEncoder::renderSetObjectBuffers(uint64_t range_location, const RgfxBufferBinding *bindings,
                                         uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(bindings, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetObjectBuffers(range_location, v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_buffers(m_renderEnc, M2V_STAGE_OBJECT, range_location, bindings, count);
}

void RgfxEncoder::renderSetObjectBufferOffset(uint64_t offset, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetObjectBufferOffset(offset, index); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_object_buffer_offset(m_renderEnc, offset, index);
}

void RgfxEncoder::renderSetObjectTextures(uint64_t range_location,
                                          const RgfxTextureBinding *textures, uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(textures, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetObjectTextures(range_location, v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_textures(m_renderEnc, M2V_STAGE_OBJECT, range_location, textures,
		                         count);
}

void RgfxEncoder::renderSetObjectSamplerStates(uint64_t range_location,
                                               const RgfxSamplerBinding *samplers, uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(samplers, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetObjectSamplerStates(range_location, v.data(),
			                               static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_samplers(m_renderEnc, M2V_STAGE_OBJECT, range_location, samplers,
		                         count);
}

void RgfxEncoder::renderSetObjectSamplerStatesLodClamps(uint64_t range_location,
                                                        const RgfxSamplerLodBinding *samplers,
                                                        uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(samplers, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetObjectSamplerStatesLodClamps(range_location, v.data(),
			                                        static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_samplers_lod(m_renderEnc, M2V_STAGE_OBJECT, range_location, samplers,
		                             count);
}

void RgfxEncoder::renderSetMeshBuffers(uint64_t range_location, const RgfxBufferBinding *bindings,
                                       uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(bindings, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetMeshBuffers(range_location, v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_buffers(m_renderEnc, M2V_STAGE_MESH, range_location, bindings, count);
}

void RgfxEncoder::renderSetMeshBufferOffset(uint64_t offset, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp([=](RgfxEncoder &e) { e.renderSetMeshBufferOffset(offset, index); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_mesh_buffer_offset(m_renderEnc, offset, index);
}

void RgfxEncoder::renderSetMeshTextures(uint64_t range_location, const RgfxTextureBinding *textures,
                                        uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(textures, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetMeshTextures(range_location, v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_textures(m_renderEnc, M2V_STAGE_MESH, range_location, textures, count);
}

void RgfxEncoder::renderSetMeshSamplerStates(uint64_t range_location,
                                             const RgfxSamplerBinding *samplers, uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(samplers, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetMeshSamplerStates(range_location, v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_samplers(m_renderEnc, M2V_STAGE_MESH, range_location, samplers, count);
}

void RgfxEncoder::renderSetMeshSamplerStatesLodClamps(uint64_t range_location,
                                                      const RgfxSamplerLodBinding *samplers,
                                                      uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(samplers, count);
		recordSegmentOp([range_location, v = std::move(v)](RgfxEncoder &e) {
			e.renderSetMeshSamplerStatesLodClamps(range_location, v.data(),
			                                      static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_samplers_lod(m_renderEnc, M2V_STAGE_MESH, range_location, samplers,
		                             count);
}

void RgfxEncoder::renderSetObjectThreadgroupMemoryLength(uint64_t length, uint64_t index)
{
	if (__builtin_expect(m_isSegment, 0)) {
		recordSegmentOp(
		    [=](RgfxEncoder &e) { e.renderSetObjectThreadgroupMemoryLength(length, index); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_object_threadgroup_memory_length(m_renderEnc, length, index);
}

void RgfxEncoder::renderDrawMeshThreadgroups(const uint64_t threadgroups_per_grid[3],
                                             const uint64_t threads_per_object_threadgroup[3],
                                             const uint64_t threads_per_mesh_threadgroup[3])
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto g = copyArr3(threadgroups_per_grid);
		auto o = copyArr3(threads_per_object_threadgroup);
		auto m = copyArr3(threads_per_mesh_threadgroup);
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawMeshThreadgroups(g.data(), o.data(), m.data());
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_mesh_threadgroups(m_renderEnc, threadgroups_per_grid,
		                                   threads_per_object_threadgroup,
		                                   threads_per_mesh_threadgroup);
}

void RgfxEncoder::renderDrawMeshThreads(const uint64_t threads_per_grid[3],
                                        const uint64_t threads_per_object_threadgroup[3],
                                        const uint64_t threads_per_mesh_threadgroup[3])
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto t = copyArr3(threads_per_grid);
		auto o = copyArr3(threads_per_object_threadgroup);
		auto m = copyArr3(threads_per_mesh_threadgroup);
		recordSegmentOp(
		    [=](RgfxEncoder &e) { e.renderDrawMeshThreads(t.data(), o.data(), m.data()); });
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_mesh_threads(m_renderEnc, threads_per_grid,
		                              threads_per_object_threadgroup,
		                              threads_per_mesh_threadgroup);
}

void RgfxEncoder::renderDrawMeshThreadgroupsIndirect(
    RgfxObjId indirect_buffer, uint64_t indirect_buffer_offset,
    const uint64_t threads_per_object_threadgroup[3],
    const uint64_t threads_per_mesh_threadgroup[3])
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto o = copyArr3(threads_per_object_threadgroup);
		auto m = copyArr3(threads_per_mesh_threadgroup);
		recordSegmentOp([=](RgfxEncoder &e) {
			e.renderDrawMeshThreadgroupsIndirect(indirect_buffer, indirect_buffer_offset, o.data(),
			                                     m.data());
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_draw_mesh_threadgroups_indirect(
		    m_renderEnc, indirect_buffer, indirect_buffer_offset,
		    threads_per_object_threadgroup, threads_per_mesh_threadgroup);
}

void RgfxEncoder::renderSetScissorRects(const RgfxScissorRectElem *rects, uint32_t count)
{
	m_renderStateSet |= kRgfxRenderStateScissor;
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(rects, count);
		recordSegmentOp([v = std::move(v)](RgfxEncoder &e) {
			e.renderSetScissorRects(v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_scissor_rects(m_renderEnc, rects, count);
}

void RgfxEncoder::renderSetViewports(const RgfxViewportElem *viewports, uint32_t count)
{
	m_renderStateSet |= kRgfxRenderStateViewport;
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(viewports, count);
		recordSegmentOp([v = std::move(v)](RgfxEncoder &e) {
			e.renderSetViewports(v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_viewports(m_renderEnc, viewports, count);
}

void RgfxEncoder::renderSetVertexAmplificationCount(const RgfxViewMapping *mappings, uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(mappings, count);
		recordSegmentOp([v = std::move(v)](RgfxEncoder &e) {
			e.renderSetVertexAmplificationCount(v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_set_vertex_amplification_count(m_renderEnc, mappings, count);
}

void RgfxEncoder::renderUseHeaps(const RgfxHeapBinding *heaps, uint32_t count)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(heaps, count);
		recordSegmentOp([v = std::move(v)](RgfxEncoder &e) {
			e.renderUseHeaps(v.data(), static_cast<uint32_t>(v.size()));
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_use_heaps(m_renderEnc, heaps, count, 0, 0);
}

void RgfxEncoder::renderUseHeapsStages(const RgfxHeapBinding *heaps, uint32_t count,
                                       uint64_t stages)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(heaps, count);
		recordSegmentOp([stages, v = std::move(v)](RgfxEncoder &e) {
			e.renderUseHeapsStages(v.data(), static_cast<uint32_t>(v.size()), stages);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_use_heaps(m_renderEnc, heaps, count, 1, stages);
}

void RgfxEncoder::renderUseResources(const RgfxResourceBinding *resources, uint32_t count,
                                     uint64_t usage)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(resources, count);
		recordSegmentOp([usage, v = std::move(v)](RgfxEncoder &e) {
			e.renderUseResources(v.data(), static_cast<uint32_t>(v.size()), usage);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_use_resources(m_renderEnc, resources, count, usage, 0, 0);
}

void RgfxEncoder::renderUseResourcesStages(const RgfxResourceBinding *resources, uint32_t count,
                                           uint64_t usage, uint64_t stages)
{
	if (__builtin_expect(m_isSegment, 0)) {
		auto v = copyVec(resources, count);
		recordSegmentOp([usage, stages, v = std::move(v)](RgfxEncoder &e) {
			e.renderUseResourcesStages(v.data(), static_cast<uint32_t>(v.size()), usage, stages);
		});
		return;
	}
	if (const M2vApi *api = renderApi())
		api->render_use_resources(m_renderEnc, resources, count, usage, 1, stages);
}

// --- compute ops ------------------------------------------------------------

void RgfxEncoder::computeSetComputePipelineState(RgfxObjId pipeline)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_pipeline(m_computeEnc, pipeline);
}

void RgfxEncoder::computeSetBufferOffset(uint64_t offset, uint64_t index)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_buffer_offset(m_computeEnc, offset, index);
}

void RgfxEncoder::computeSetBufferOffsetAttributeStride(uint64_t offset, uint64_t stride,
                                                        uint64_t index)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_buffer_offset_stride(m_computeEnc, offset, stride, index);
}

void RgfxEncoder::computeSetBuffers(uint64_t location, const RgfxComputeBufferBinding *bindings,
                                    uint32_t count)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_buffers(m_computeEnc, location, bindings, count);
}

void RgfxEncoder::computeSetBuffersAttributeStrides(uint64_t location,
                                                    const RgfxComputeBufferStrideBinding *bindings,
                                                    uint32_t count)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_buffers_strides(m_computeEnc, location, bindings, count);
}

void RgfxEncoder::computeSetBytes(const void *bytes, uint64_t length, uint64_t index)
{
	if (m_computeEnc == nullptr)
		return;
	if (const M2vApi *api = rgfxM2vApi())
		api->compute_set_bytes(m_computeEnc, bytes, length, index);
}

void RgfxEncoder::computeSetBytesAttributeStride(const void *bytes, uint64_t length,
                                                 uint64_t stride, uint64_t index)
{
	if (m_computeEnc == nullptr)
		return;
	if (const M2vApi *api = rgfxM2vApi())
		api->compute_set_bytes_stride(m_computeEnc, bytes, length, stride, index);
}

void RgfxEncoder::computeSetTexture(RgfxObjId texture, uint64_t index)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_texture(m_computeEnc, texture, index);
}

void RgfxEncoder::computeSetTextures(uint64_t location, const RgfxComputeTextureBinding *textures,
                                     uint32_t count)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_textures(m_computeEnc, location, textures, count);
}

void RgfxEncoder::computeSetSamplerStates(uint64_t location,
                                          const RgfxComputeSamplerBinding *samplers, uint32_t count)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_samplers(m_computeEnc, location, samplers, count);
}

void RgfxEncoder::computeSetSamplerStatesLodClamps(uint64_t location,
                                                   const RgfxComputeSamplerLodBinding *samplers,
                                                   uint32_t count)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_samplers_lod(m_computeEnc, location, samplers, count);
}

void RgfxEncoder::computeSetVisibleFunctionTable(RgfxObjId table, uint64_t index)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_visible_function_table(m_computeEnc, table, index);
}

void RgfxEncoder::computeSetVisibleFunctionTables(
    uint64_t location, const RgfxComputeVisibleFunctionTableBinding *tables, uint32_t count)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_visible_function_tables(m_computeEnc, location, tables, count);
}

void RgfxEncoder::computeSetThreadgroupMemoryLength(uint64_t length, uint64_t index)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_threadgroup_memory_length(m_computeEnc, length, index);
}

void RgfxEncoder::computeSetStageInRegion(uint64_t origin_x, uint64_t origin_y, uint64_t origin_z,
                                          uint64_t width, uint64_t height, uint64_t depth)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_stage_in_region(m_computeEnc, origin_x, origin_y, origin_z, width,
			                                 height, depth);
}

void RgfxEncoder::computeSetStageInRegionIndirect(RgfxObjId indirect_buffer,
                                                  uint64_t indirect_buffer_offset)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_stage_in_region_indirect(m_computeEnc, indirect_buffer,
			                                          indirect_buffer_offset);
}

void RgfxEncoder::computeSetImageblockWidth(uint64_t width, uint64_t height)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_set_imageblock_width(m_computeEnc, width, height);
}

void RgfxEncoder::computeDispatchThreadgroups(uint64_t threadgroups_width,
                                              uint64_t threadgroups_height,
                                              uint64_t threadgroups_depth, uint64_t threads_width,
                                              uint64_t threads_height, uint64_t threads_depth)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_dispatch_threadgroups(m_computeEnc, threadgroups_width,
			                                   threadgroups_height, threadgroups_depth,
			                                   threads_width, threads_height, threads_depth);
}

void RgfxEncoder::computeDispatchThreadgroupsIndirect(RgfxObjId indirect_buffer,
                                                      uint64_t indirect_buffer_offset,
                                                      uint64_t threads_width,
                                                      uint64_t threads_height,
                                                      uint64_t threads_depth)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_dispatch_threadgroups_indirect(
			    m_computeEnc, indirect_buffer, indirect_buffer_offset, threads_width,
			    threads_height, threads_depth);
}

void RgfxEncoder::computeDispatchThreads(uint64_t grid_width, uint64_t grid_height,
                                         uint64_t grid_depth, uint64_t threads_width,
                                         uint64_t threads_height, uint64_t threads_depth)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_dispatch_threads(m_computeEnc, grid_width, grid_height, grid_depth,
			                              threads_width, threads_height, threads_depth);
}

void RgfxEncoder::computeDispatchThreadsIndirect(RgfxObjId indirect_buffer,
                                                 uint64_t indirect_buffer_offset)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_dispatch_threads_indirect(m_computeEnc, indirect_buffer,
			                                       indirect_buffer_offset);
}

void RgfxEncoder::computeUseResources(const RgfxComputeResourceRef *resources, uint32_t count,
                                      uint64_t usage)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_use_resources(m_computeEnc, resources, count, usage);
}

void RgfxEncoder::computeUseHeaps(const RgfxComputeHeapBinding *heaps, uint32_t count)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_use_heaps(m_computeEnc, heaps, count);
}

void RgfxEncoder::computeMemoryBarrierResources(const RgfxComputeResourceRef *resources,
                                                uint32_t count)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_memory_barrier_resources(m_computeEnc, resources, count);
}

void RgfxEncoder::computeMemoryBarrierScope(uint64_t scope)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_memory_barrier_scope(m_computeEnc, scope);
}

void RgfxEncoder::computeUpdateFence(RgfxObjId fence)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_update_fence(m_computeEnc, fence);
}

void RgfxEncoder::computeWaitForFence(RgfxObjId fence)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_wait_for_fence(m_computeEnc, fence);
}

void RgfxEncoder::computeExecuteCommandsIndirect(RgfxObjId indirect_command_buffer,
                                                 RgfxObjId indirect_range_buffer,
                                                 uint64_t indirect_buffer_offset)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_execute_commands_indirect(m_computeEnc, indirect_command_buffer,
			                                       indirect_range_buffer, indirect_buffer_offset);
}

void RgfxEncoder::computeExecuteCommandsInBuffer(RgfxObjId indirect_command_buffer,
                                                 uint64_t location, uint64_t length)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_execute_commands_in_buffer(m_computeEnc, indirect_command_buffer, location,
			                                        length);
}

void RgfxEncoder::computeEncodeStartIf(RgfxObjId buffer, uint64_t offset, uint64_t comparison,
                                       uint32_t reference_value)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_encode_start_if(m_computeEnc, buffer, offset, comparison, reference_value);
}

void RgfxEncoder::computeEncodeStartWhile(RgfxObjId buffer, uint64_t offset, uint64_t comparison,
                                          uint32_t reference_value)
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_encode_start_while(m_computeEnc, buffer, offset, comparison,
			                                reference_value);
}

void RgfxEncoder::computeEncodeStartElse()
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_encode_start_else(m_computeEnc);
}

void RgfxEncoder::computeEncodeStartDoWhile()
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_encode_start_do_while(m_computeEnc);
}

void RgfxEncoder::computeCompressedTextureReinterpretationFlush()
{
	if (m_computeEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->compute_compressed_texture_flush(m_computeEnc);
}

// --- blit ops ---------------------------------------------------------------

void RgfxEncoder::blitCopyBufferToBuffer(RgfxObjId source_buffer, RgfxObjId destination_buffer,
                                         uint64_t source_offset, uint64_t destination_offset,
                                         uint64_t size)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_copy_buffer_to_buffer(m_blitEnc, source_buffer, destination_buffer,
			                                source_offset, destination_offset, size);
}

void RgfxEncoder::blitCopyBufferToTexture(RgfxObjId source_buffer, RgfxObjId destination_texture,
                                          uint64_t source_offset, uint64_t source_bytes_per_row,
                                          uint64_t source_bytes_per_image,
                                          uint64_t source_size_width, uint64_t source_size_height,
                                          uint64_t source_size_depth, uint64_t destination_slice,
                                          uint64_t destination_level, uint64_t destination_origin_x,
                                          uint64_t destination_origin_y,
                                          uint64_t destination_origin_z)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_copy_buffer_to_texture(
			    m_blitEnc, source_buffer, destination_texture, source_offset, source_bytes_per_row,
			    source_bytes_per_image, source_size_width, source_size_height, source_size_depth,
			    destination_slice, destination_level, destination_origin_x, destination_origin_y,
			    destination_origin_z, 0, 0);
}

void RgfxEncoder::blitCopyBufferToTextureOptions(
    RgfxObjId source_buffer, RgfxObjId destination_texture, uint64_t source_offset,
    uint64_t source_bytes_per_row, uint64_t source_bytes_per_image, uint64_t source_size_width,
    uint64_t source_size_height, uint64_t source_size_depth, uint64_t destination_slice,
    uint64_t destination_level, uint64_t destination_origin_x, uint64_t destination_origin_y,
    uint64_t destination_origin_z, uint64_t options)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_copy_buffer_to_texture(
			    m_blitEnc, source_buffer, destination_texture, source_offset, source_bytes_per_row,
			    source_bytes_per_image, source_size_width, source_size_height, source_size_depth,
			    destination_slice, destination_level, destination_origin_x, destination_origin_y,
			    destination_origin_z, 1, options);
}

void RgfxEncoder::blitCopyTextureToBuffer(RgfxObjId source_texture, RgfxObjId destination_buffer,
                                          uint64_t source_slice, uint64_t source_level,
                                          uint64_t source_origin_x, uint64_t source_origin_y,
                                          uint64_t source_origin_z, uint64_t source_size_width,
                                          uint64_t source_size_height, uint64_t source_size_depth,
                                          uint64_t destination_offset,
                                          uint64_t destination_bytes_per_row,
                                          uint64_t destination_bytes_per_image)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_copy_texture_to_buffer(
			    m_blitEnc, source_texture, destination_buffer, source_slice, source_level,
			    source_origin_x, source_origin_y, source_origin_z, source_size_width,
			    source_size_height, source_size_depth, destination_offset,
			    destination_bytes_per_row, destination_bytes_per_image, 0, 0);
}

void RgfxEncoder::blitCopyTextureToBufferOptions(
    RgfxObjId source_texture, RgfxObjId destination_buffer, uint64_t source_slice,
    uint64_t source_level, uint64_t source_origin_x, uint64_t source_origin_y,
    uint64_t source_origin_z, uint64_t source_size_width, uint64_t source_size_height,
    uint64_t source_size_depth, uint64_t destination_offset, uint64_t destination_bytes_per_row,
    uint64_t destination_bytes_per_image, uint64_t options)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_copy_texture_to_buffer(
			    m_blitEnc, source_texture, destination_buffer, source_slice, source_level,
			    source_origin_x, source_origin_y, source_origin_z, source_size_width,
			    source_size_height, source_size_depth, destination_offset,
			    destination_bytes_per_row, destination_bytes_per_image, 1, options);
}

void RgfxEncoder::blitCopyTextureRegion(RgfxObjId source_texture, RgfxObjId destination_texture,
                                        uint64_t source_slice, uint64_t source_level,
                                        uint64_t source_origin_x, uint64_t source_origin_y,
                                        uint64_t source_origin_z, uint64_t source_size_width,
                                        uint64_t source_size_height, uint64_t source_size_depth,
                                        uint64_t destination_slice, uint64_t destination_level,
                                        uint64_t destination_origin_x,
                                        uint64_t destination_origin_y,
                                        uint64_t destination_origin_z)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_copy_texture_region(
			    m_blitEnc, source_texture, destination_texture, source_slice, source_level,
			    source_origin_x, source_origin_y, source_origin_z, source_size_width,
			    source_size_height, source_size_depth, destination_slice, destination_level,
			    destination_origin_x, destination_origin_y, destination_origin_z, 0, 0);
}

void RgfxEncoder::blitCopyTextureRegionOptions(
    RgfxObjId source_texture, RgfxObjId destination_texture, uint64_t source_slice,
    uint64_t source_level, uint64_t source_origin_x, uint64_t source_origin_y,
    uint64_t source_origin_z, uint64_t source_size_width, uint64_t source_size_height,
    uint64_t source_size_depth, uint64_t destination_slice, uint64_t destination_level,
    uint64_t destination_origin_x, uint64_t destination_origin_y, uint64_t destination_origin_z,
    uint64_t options)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_copy_texture_region(
			    m_blitEnc, source_texture, destination_texture, source_slice, source_level,
			    source_origin_x, source_origin_y, source_origin_z, source_size_width,
			    source_size_height, source_size_depth, destination_slice, destination_level,
			    destination_origin_x, destination_origin_y, destination_origin_z, 1, options);
}

void RgfxEncoder::blitCopyTextureSlices(RgfxObjId source_texture, RgfxObjId destination_texture,
                                        uint64_t source_slice, uint64_t source_level,
                                        uint64_t destination_slice, uint64_t destination_level,
                                        uint64_t slice_count, uint64_t level_count)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_copy_texture_slices(m_blitEnc, source_texture, destination_texture,
			                              source_slice, source_level, destination_slice,
			                              destination_level, slice_count, level_count);
}

void RgfxEncoder::blitCopyIndirectCommandBuffer(RgfxObjId source, RgfxObjId destination,
                                                uint64_t source_range_location,
                                                uint64_t source_range_length,
                                                uint64_t destination_index)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_copy_icb(m_blitEnc, source, destination, source_range_location,
			                   source_range_length, destination_index);
}

void RgfxEncoder::blitFillBuffer(RgfxObjId buffer, uint64_t range_location, uint64_t range_length,
                                 uint8_t value)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_fill_buffer(m_blitEnc, buffer, range_location, range_length, value);
}

void RgfxEncoder::blitFillBufferPattern4(RgfxObjId buffer, uint64_t range_location,
                                         uint64_t range_length, uint32_t pattern)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_fill_buffer_pattern4(m_blitEnc, buffer, range_location, range_length,
			                               pattern);
}

void RgfxEncoder::blitFillTexture(RgfxObjId texture, uint64_t level, uint64_t slice,
                                  uint64_t region_origin_x, uint64_t region_origin_y,
                                  uint64_t region_origin_z, uint64_t region_size_width,
                                  uint64_t region_size_height, uint64_t region_size_depth,
                                  const void *bytes, uint64_t length)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_fill_texture(m_blitEnc, texture, level, slice, region_origin_x,
			                       region_origin_y, region_origin_z, region_size_width,
			                       region_size_height, region_size_depth, bytes, length);
}

void RgfxEncoder::blitFillTextureColor(RgfxObjId texture, uint64_t level, uint64_t slice,
                                       uint64_t region_origin_x, uint64_t region_origin_y,
                                       uint64_t region_origin_z, uint64_t region_size_width,
                                       uint64_t region_size_height, uint64_t region_size_depth,
                                       double red, double green, double blue, double alpha,
                                       uint64_t pixel_format)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_fill_texture_color(m_blitEnc, texture, level, slice, region_origin_x,
			                             region_origin_y, region_origin_z, region_size_width,
			                             region_size_height, region_size_depth, red, green, blue,
			                             alpha, pixel_format);
}

void RgfxEncoder::blitGenerateMipmaps(RgfxObjId texture)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_generate_mipmaps(m_blitEnc, texture);
}

void RgfxEncoder::blitInvalidateCompressedTexture(RgfxObjId texture)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_invalidate_compressed_texture(m_blitEnc, texture, 0, 0, 0);
}

void RgfxEncoder::blitInvalidateCompressedTextureSlice(RgfxObjId texture, uint64_t slice,
                                                       uint64_t level)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_invalidate_compressed_texture(m_blitEnc, texture, 1, slice, level);
}

void RgfxEncoder::blitOptimizeForCpu(RgfxObjId texture)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_optimize_for_cpu(m_blitEnc, texture, 0, 0, 0);
}

void RgfxEncoder::blitOptimizeForCpuSlice(RgfxObjId texture, uint64_t slice, uint64_t level)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_optimize_for_cpu(m_blitEnc, texture, 1, slice, level);
}

void RgfxEncoder::blitOptimizeForGpu(RgfxObjId texture)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_optimize_for_gpu(m_blitEnc, texture, 0, 0, 0);
}

void RgfxEncoder::blitOptimizeForGpuSlice(RgfxObjId texture, uint64_t slice, uint64_t level)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_optimize_for_gpu(m_blitEnc, texture, 1, slice, level);
}

void RgfxEncoder::blitOptimizeIndirectCommandBuffer(RgfxObjId icb, uint64_t range_location,
                                                    uint64_t range_length)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_optimize_icb(m_blitEnc, icb, range_location, range_length);
}

void RgfxEncoder::blitResetCommandsInBuffer(RgfxObjId icb, uint64_t range_location,
                                            uint64_t range_length)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_reset_icb(m_blitEnc, icb, range_location, range_length);
}

void RgfxEncoder::blitSynchronizeResource(RgfxObjId resource, uint32_t /*resource_kind*/)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_synchronize_resource(m_blitEnc, resource);
}

void RgfxEncoder::blitSynchronizeTexture(RgfxObjId texture, uint64_t slice, uint64_t level)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_synchronize_texture(m_blitEnc, texture, slice, level);
}

void RgfxEncoder::blitUpdateFence(RgfxObjId fence)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_update_fence(m_blitEnc, fence);
}

void RgfxEncoder::blitWaitForFence(RgfxObjId fence)
{
	if (m_blitEnc != nullptr)
		if (const M2vApi *api = rgfxM2vApi())
			api->blit_wait_for_fence(m_blitEnc, fence);
}

// --- parallel render passes -------------------------------------------------

void RgfxEncoder::appendSegment(RgfxEncoder &segment, uint32_t reset,
                                const RgfxRenderTargetSize &target)
{
	if (reset & kRgfxRenderStateCullMode)
		renderSetCullMode(0);
	if (reset & kRgfxRenderStateFrontFacing)
		renderSetFrontFacingWinding(0);
	if (reset & kRgfxRenderStateFillMode)
		renderSetTriangleFillMode(0);
	if (reset & kRgfxRenderStateDepthClipMode)
		renderSetDepthClipModeSpi(0);
	if (reset & kRgfxRenderStateDepthBias)
		renderSetDepthBias(0, 0, 0);
	if (reset & kRgfxRenderStateBlendColor)
		renderSetBlendColor(0, 0, 0, 0);
	if (reset & kRgfxRenderStateStencilReference)
		renderSetStencilReferenceValues(0, 0);
	if (reset & kRgfxRenderStateViewport)
		renderSetViewport(0, 0, static_cast<double>(target.width),
		                  static_cast<double>(target.height), 0, 1);
	if (reset & kRgfxRenderStateScissor)
		renderSetScissorRect(0, 0, target.width, target.height);
	if (reset & kRgfxRenderStateDepthStencil)
		renderSetDepthStencilState(0);
	if (reset & kRgfxRenderStateVisibility)
		renderSetVisibilityResultMode(0, 0);
	if (reset & kRgfxRenderStateTessellationScale)
		renderSetTessellationFactorScale(1.0f);
	if (reset & kRgfxRenderStatePrimitiveRestart)
		renderSetPrimitiveRestartEnabled(kRgfxRestartAtAllOnes, false);
	if (reset & kRgfxRenderStateProvokingVertex)
		renderSetProvokingVertexMode(0);

	for (auto &op : segment.m_segmentOps)
		op(*this);
	segment.m_segmentOps.clear();

	for (uint32_t sid : segment.m_segmentSurfaceWrites)
		noteSurfaceWriteId(sid);
	segment.m_segmentSurfaceWrites.clear();
}
