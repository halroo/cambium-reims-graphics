/*
 * RgfxEncoder: direct in-process dual-ABI command buffer and encoder wrapper over
 * /reims/libm2v_unix.so's M2vCmdBuf, M2vRenderEnc, M2vComputeEnc, and M2vBlitEnc.
 *
 * Eliminates the RGFX op-stream byte buffer, RgfxOpHeader serialization, ring buffers,
 * and BAR message blocks; every encoder call executes directly on the calling thread.
 */

#ifndef RGFX_ENCODER_HPP_
#define RGFX_ENCODER_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "RgfxObjectModel.hpp"
#include "RgfxUnixRuntime.hpp"
#include "RgfxVertexDraws.hpp"
#include "reims_graphics_wire.h"

enum : uint32_t {
	kRgfxRenderStateCullMode = 1u << 0,
	kRgfxRenderStateFrontFacing = 1u << 1,
	kRgfxRenderStateFillMode = 1u << 2,
	kRgfxRenderStateDepthClipMode = 1u << 3,
	kRgfxRenderStateDepthBias = 1u << 4,
	kRgfxRenderStateBlendColor = 1u << 5,
	kRgfxRenderStateStencilReference = 1u << 6,
	kRgfxRenderStateViewport = 1u << 7,
	kRgfxRenderStateScissor = 1u << 8,
	kRgfxRenderStateDepthStencil = 1u << 9,
	kRgfxRenderStateVisibility = 1u << 10,
	kRgfxRenderStateTessellationScale = 1u << 11,
	kRgfxRenderStatePrimitiveRestart = 1u << 12,
	kRgfxRenderStateProvokingVertex = 1u << 13
};

constexpr uint64_t kRgfxRestartAtAllOnes = 0xffffffffu;

struct RgfxRenderTargetSize {
	uint64_t width;
	uint64_t height;
};

class RgfxEncoder {
public:
	RgfxEncoder(M2vDevice *dev, RgfxObjId queue_obj_id);

	struct SegmentOf {
		const RgfxEncoder &parent;
	};
	explicit RgfxEncoder(SegmentOf of);

	~RgfxEncoder();
	RgfxEncoder(const RgfxEncoder &) = delete;
	RgfxEncoder &operator=(const RgfxEncoder &) = delete;

	M2vCmdBuf *cmdBuf() const { return m_cmdbuf; }
	bool valid() const { return m_isSegment || m_cmdbuf != nullptr; }

	// --- framing --------------------------------------------------------------
	void beginRenderPass(RgfxRenderPassDesc desc, const RgfxRenderPassColorAttachment *colors,
	                     uint32_t color_count,
	                     const RgfxRenderPassSamplePositions *positions = nullptr,
	                     const RgfxRenderPassVisibility *visibility = nullptr,
	                     const RgfxRenderPassRateMap *rate_map = nullptr);
	void beginComputePass();
	void beginComputePass(uint32_t dispatch_type);
	void beginBlitPass();
	void endEncoder();
	bool encoderOpen() const { return m_encoderOpen; }
	void signalEvent(RgfxObjId event, uint64_t value);
	void waitEvent(RgfxObjId event, uint64_t value);

	// --- render ops -----------------------------------------------------------
	void renderSetRenderPipelineState(RgfxObjId pipeline);
	void renderSetVertexUpload(RgfxObjId buffer, uint64_t offset, uint64_t index);
	void renderSetVertexBuffer(RgfxObjId buffer, uint64_t offset, uint64_t index);
	void renderSetFragmentBuffer(RgfxObjId buffer, uint64_t offset, uint64_t index);
	void renderSetFragmentBytes(const void *bytes, uint64_t length, uint64_t index);
	void renderSetObjectBytes(const void *bytes, uint64_t length, uint64_t index);
	void renderSetMeshBytes(const void *bytes, uint64_t length, uint64_t index);
	void renderSetFragmentTexture(RgfxObjId texture, uint64_t index);
	void renderSetViewport(double origin_x, double origin_y, double width, double height,
	                       double znear, double zfar);
	void renderSetScissorRect(uint64_t x, uint64_t y, uint64_t width, uint64_t height);
	void renderDrawPrimitives(uint64_t primitive_type, uint64_t vertex_start,
	                          uint64_t vertex_count);
	void renderDrawIndexedPrimitives(uint64_t primitive_type, uint64_t index_count,
	                                 uint64_t index_type, RgfxObjId index_buffer,
	                                 uint64_t index_buffer_offset);
	void renderDrawPrimitivesInstances(uint64_t primitive_type, uint64_t vertex_start,
	                                   uint64_t vertex_count, uint64_t instance_count);
	void renderDrawPrimitivesBase(uint64_t primitive_type, uint64_t vertex_start,
	                              uint64_t vertex_count, uint64_t instance_count,
	                              uint64_t base_instance);
	void renderDrawPrimitivesIndirect(uint64_t primitive_type, RgfxObjId indirect_buffer,
	                                  uint64_t indirect_buffer_offset);
	void renderDrawIndexedPrimitivesInstances(uint64_t primitive_type, uint64_t index_count,
	                                          uint64_t index_type, RgfxObjId index_buffer,
	                                          uint64_t index_buffer_offset,
	                                          uint64_t instance_count);
	void renderDrawIndexedPrimitivesBase(uint64_t primitive_type, uint64_t index_count,
	                                     uint64_t index_type, RgfxObjId index_buffer,
	                                     uint64_t index_buffer_offset, uint64_t instance_count,
	                                     int64_t base_vertex, uint64_t base_instance);
	void renderDrawIndexedPrimitivesIndirect(uint64_t primitive_type, uint64_t index_type,
	                                         RgfxObjId index_buffer, uint64_t index_buffer_offset,
	                                         RgfxObjId indirect_buffer,
	                                         uint64_t indirect_buffer_offset);
	void renderDrawPatches(uint64_t number_of_patch_control_points, uint64_t patch_start,
	                       uint64_t patch_count, RgfxObjId patch_index_buffer,
	                       uint64_t patch_index_buffer_offset, uint64_t instance_count,
	                       uint64_t base_instance);
	void renderDrawPatchesIndirect(uint64_t number_of_patch_control_points,
	                               RgfxObjId patch_index_buffer, uint64_t patch_index_buffer_offset,
	                               RgfxObjId indirect_buffer, uint64_t indirect_buffer_offset);
	void renderDrawIndexedPatches(uint64_t number_of_patch_control_points, uint64_t patch_start,
	                              uint64_t patch_count, RgfxObjId patch_index_buffer,
	                              uint64_t patch_index_buffer_offset,
	                              RgfxObjId control_point_index_buffer,
	                              uint64_t control_point_index_buffer_offset,
	                              uint64_t instance_count, uint64_t base_instance);
	void renderDrawIndexedPatchesIndirect(uint64_t number_of_patch_control_points,
	                                      RgfxObjId patch_index_buffer,
	                                      uint64_t patch_index_buffer_offset,
	                                      RgfxObjId control_point_index_buffer,
	                                      uint64_t control_point_index_buffer_offset,
	                                      RgfxObjId indirect_buffer,
	                                      uint64_t indirect_buffer_offset);
	void renderDispatchThreadsPerTile(uint64_t width, uint64_t height, uint64_t depth);
	void renderDispatchThreadsPerTileInRegion(uint64_t width, uint64_t height, uint64_t depth,
	                                          uint64_t origin_x, uint64_t origin_y,
	                                          uint64_t origin_z, uint64_t region_width,
	                                          uint64_t region_height, uint64_t region_depth);
	void renderDispatchThreadsPerTileInRegionIndex(uint64_t width, uint64_t height, uint64_t depth,
	                                               uint64_t origin_x, uint64_t origin_y,
	                                               uint64_t origin_z, uint64_t region_width,
	                                               uint64_t region_height, uint64_t region_depth,
	                                               uint32_t render_target_array_index);
	void renderExecuteCommandsInBuffer(RgfxObjId indirect_command_buffer, uint64_t range_location,
	                                   uint64_t range_length);
	void renderExecuteCommandsIndirect(RgfxObjId indirect_command_buffer,
	                                   RgfxObjId indirect_range_buffer,
	                                   uint64_t indirect_buffer_offset);
	void renderMemoryBarrierWithScope(uint64_t scope, uint64_t after, uint64_t before);
	void renderUpdateFence(RgfxObjId fence, uint64_t stages);
	void renderWaitForFence(RgfxObjId fence, uint64_t stages);
	void renderSetCullMode(uint64_t cull_mode);
	void renderSetFrontFacingWinding(uint64_t winding);
	void renderSetTriangleFillMode(uint64_t fill_mode);
	void renderSetDepthClipModeSpi(uint64_t mode);
	void renderSetProvokingVertexMode(uint64_t mode);
	void renderSetDepthStoreAction(uint64_t store_action);
	void renderSetStencilStoreAction(uint64_t store_action);
	void renderSetStencilStoreActionOptions(uint64_t store_action_options);
	void renderSetDepthStoreActionOptions(uint64_t store_action_options);
	void renderSetColorStoreAction(uint64_t store_action, uint64_t color_attachment_index);
	void renderSetColorStoreActionOptions(uint64_t store_action_options,
	                                      uint64_t color_attachment_index);
	void renderSetVisibilityResultMode(uint64_t mode, uint64_t offset);
	void renderSetVertexAmplificationMode(uint64_t mode, uint64_t value);
	void renderSetVertexBufferOffset(uint64_t offset, uint64_t index);
	void renderSetFragmentBufferOffset(uint64_t offset, uint64_t index);
	void renderSetTileBufferOffset(uint64_t offset, uint64_t index);
	void renderSetVertexBufferOffsetAttributeStride(uint64_t offset, uint64_t stride,
	                                                uint64_t index);
	void renderSetThreadgroupMemoryLength(uint64_t length, uint64_t offset, uint64_t index);
	void renderSetAlphaTestReferenceValue(float reference_value);
	void renderSetLineWidth(float line_width);
	void renderSetPointSize(float point_size);
	void renderSetTessellationFactorScale(float scale);
	void renderSetBlendColor(float red, float green, float blue, float alpha);
	void renderSetDepthBias(float depth_bias, float slope_scale, float clamp);
	void renderSetViewportTransformEnabled(bool enabled);
	void renderSetPrimitiveRestartEnabled(uint64_t index, bool enabled);
	void renderSetStencilReferenceValues(uint32_t front_reference_value,
	                                     uint32_t back_reference_value);
	void renderSetDepthCleared();
	void renderSetStencilCleared();
	void renderSetDepthStencilState(RgfxObjId depth_stencil_state);
	void renderSetColorResolveTexture(RgfxObjId texture, uint64_t slice, uint64_t depth_plane,
	                                  uint64_t level, uint64_t index, uint32_t y_invert);
	void renderSetDepthResolveTexture(RgfxObjId texture, uint64_t slice, uint64_t depth_plane,
	                                  uint64_t level, uint32_t y_invert);
	void renderSetStencilResolveTexture(RgfxObjId texture, uint64_t slice, uint64_t depth_plane,
	                                    uint64_t level, uint32_t y_invert);
	void renderSetTessellationFactorBuffer(RgfxObjId buffer, uint64_t offset,
	                                       uint64_t instance_stride);
	void renderSetVertexBuffers(uint64_t range_location, const RgfxBufferBinding *bindings,
	                            uint32_t count);
	void renderSetFragmentBuffers(uint64_t range_location, const RgfxBufferBinding *bindings,
	                              uint32_t count);
	void renderSetTileBuffers(uint64_t range_location, const RgfxBufferBinding *bindings,
	                          uint32_t count);
	void renderSetVertexBuffersAttributeStrides(uint64_t range_location,
	                                            const RgfxBufferStrideBinding *bindings,
	                                            uint32_t count);
	void renderSetVertexTextures(uint64_t range_location, const RgfxTextureBinding *textures,
	                             uint32_t count);
	void renderSetFragmentTextures(uint64_t range_location, const RgfxTextureBinding *textures,
	                               uint32_t count);
	void renderSetTileTextures(uint64_t range_location, const RgfxTextureBinding *textures,
	                           uint32_t count);
	void renderSetVertexSamplerStates(uint64_t range_location, const RgfxSamplerBinding *samplers,
	                                  uint32_t count);
	void renderSetFragmentSamplerStates(uint64_t range_location, const RgfxSamplerBinding *samplers,
	                                    uint32_t count);
	void renderSetTileSamplerStates(uint64_t range_location, const RgfxSamplerBinding *samplers,
	                                uint32_t count);
	void renderSetVertexSamplerStatesLodClamps(uint64_t range_location,
	                                           const RgfxSamplerLodBinding *samplers,
	                                           uint32_t count);
	void renderSetFragmentSamplerStatesLodClamps(uint64_t range_location,
	                                             const RgfxSamplerLodBinding *samplers,
	                                             uint32_t count);
	void renderSetTileSamplerStatesLodClamps(uint64_t range_location,
	                                         const RgfxSamplerLodBinding *samplers, uint32_t count);
	void renderSetObjectBuffers(uint64_t range_location, const RgfxBufferBinding *bindings,
	                            uint32_t count);
	void renderSetObjectBufferOffset(uint64_t offset, uint64_t index);
	void renderSetObjectTextures(uint64_t range_location, const RgfxTextureBinding *textures,
	                             uint32_t count);
	void renderSetObjectSamplerStates(uint64_t range_location, const RgfxSamplerBinding *samplers,
	                                  uint32_t count);
	void renderSetObjectSamplerStatesLodClamps(uint64_t range_location,
	                                           const RgfxSamplerLodBinding *samplers, uint32_t count);
	void renderSetMeshBuffers(uint64_t range_location, const RgfxBufferBinding *bindings,
	                          uint32_t count);
	void renderSetMeshBufferOffset(uint64_t offset, uint64_t index);
	void renderSetMeshTextures(uint64_t range_location, const RgfxTextureBinding *textures,
	                           uint32_t count);
	void renderSetMeshSamplerStates(uint64_t range_location, const RgfxSamplerBinding *samplers,
	                                uint32_t count);
	void renderSetMeshSamplerStatesLodClamps(uint64_t range_location,
	                                         const RgfxSamplerLodBinding *samplers, uint32_t count);
	void renderSetObjectThreadgroupMemoryLength(uint64_t length, uint64_t index);
	void renderDrawMeshThreadgroups(const uint64_t threadgroups_per_grid[3],
	                                const uint64_t threads_per_object_threadgroup[3],
	                                const uint64_t threads_per_mesh_threadgroup[3]);
	void renderDrawMeshThreads(const uint64_t threads_per_grid[3],
	                           const uint64_t threads_per_object_threadgroup[3],
	                           const uint64_t threads_per_mesh_threadgroup[3]);
	void renderDrawMeshThreadgroupsIndirect(RgfxObjId indirect_buffer,
	                                        uint64_t indirect_buffer_offset,
	                                        const uint64_t threads_per_object_threadgroup[3],
	                                        const uint64_t threads_per_mesh_threadgroup[3]);
	void renderSetScissorRects(const RgfxScissorRectElem *rects, uint32_t count);
	void renderSetViewports(const RgfxViewportElem *viewports, uint32_t count);
	void renderSetVertexAmplificationCount(const RgfxViewMapping *mappings, uint32_t count);
	void renderUseHeaps(const RgfxHeapBinding *heaps, uint32_t count);
	void renderUseHeapsStages(const RgfxHeapBinding *heaps, uint32_t count, uint64_t stages);
	void renderUseResources(const RgfxResourceBinding *resources, uint32_t count, uint64_t usage);
	void renderUseResourcesStages(const RgfxResourceBinding *resources, uint32_t count,
	                              uint64_t usage, uint64_t stages);

	// --- compute ops ----------------------------------------------------------
	void computeSetComputePipelineState(RgfxObjId pipeline);
	void computeSetBufferOffset(uint64_t offset, uint64_t index);
	void computeSetBufferOffsetAttributeStride(uint64_t offset, uint64_t stride, uint64_t index);
	void computeSetBuffers(uint64_t location, const RgfxComputeBufferBinding *bindings,
	                       uint32_t count);
	void computeSetBuffersAttributeStrides(uint64_t location,
	                                       const RgfxComputeBufferStrideBinding *bindings,
	                                       uint32_t count);
	void computeSetBytes(const void *bytes, uint64_t length, uint64_t index);
	void computeSetBytesAttributeStride(const void *bytes, uint64_t length, uint64_t stride,
	                                    uint64_t index);
	void computeSetTexture(RgfxObjId texture, uint64_t index);
	void computeSetTextures(uint64_t location, const RgfxComputeTextureBinding *textures,
	                        uint32_t count);
	void computeSetSamplerStates(uint64_t location, const RgfxComputeSamplerBinding *samplers,
	                             uint32_t count);
	void computeSetSamplerStatesLodClamps(uint64_t location,
	                                      const RgfxComputeSamplerLodBinding *samplers,
	                                      uint32_t count);
	void computeSetVisibleFunctionTable(RgfxObjId table, uint64_t index);
	void computeSetVisibleFunctionTables(uint64_t location,
	                                     const RgfxComputeVisibleFunctionTableBinding *tables,
	                                     uint32_t count);
	void computeSetThreadgroupMemoryLength(uint64_t length, uint64_t index);
	void computeSetStageInRegion(uint64_t origin_x, uint64_t origin_y, uint64_t origin_z,
	                             uint64_t width, uint64_t height, uint64_t depth);
	void computeSetStageInRegionIndirect(RgfxObjId indirect_buffer,
	                                     uint64_t indirect_buffer_offset);
	void computeSetImageblockWidth(uint64_t width, uint64_t height);
	void computeDispatchThreadgroups(uint64_t threadgroups_width, uint64_t threadgroups_height,
	                                 uint64_t threadgroups_depth, uint64_t threads_width,
	                                 uint64_t threads_height, uint64_t threads_depth);
	void computeDispatchThreadgroupsIndirect(RgfxObjId indirect_buffer,
	                                         uint64_t indirect_buffer_offset, uint64_t threads_width,
	                                         uint64_t threads_height, uint64_t threads_depth);
	void computeDispatchThreads(uint64_t grid_width, uint64_t grid_height, uint64_t grid_depth,
	                            uint64_t threads_width, uint64_t threads_height,
	                            uint64_t threads_depth);
	void computeDispatchThreadsIndirect(RgfxObjId indirect_buffer, uint64_t indirect_buffer_offset);
	void computeUseResources(const RgfxComputeResourceRef *resources, uint32_t count,
	                         uint64_t usage);
	void computeUseHeaps(const RgfxComputeHeapBinding *heaps, uint32_t count);
	void computeMemoryBarrierResources(const RgfxComputeResourceRef *resources, uint32_t count);
	void computeMemoryBarrierScope(uint64_t scope);
	void computeUpdateFence(RgfxObjId fence);
	void computeWaitForFence(RgfxObjId fence);
	void computeExecuteCommandsIndirect(RgfxObjId indirect_command_buffer,
	                                    RgfxObjId indirect_range_buffer,
	                                    uint64_t indirect_buffer_offset);
	void computeExecuteCommandsInBuffer(RgfxObjId indirect_command_buffer, uint64_t location,
	                                    uint64_t length);
	void computeEncodeStartIf(RgfxObjId buffer, uint64_t offset, uint64_t comparison,
	                          uint32_t reference_value);
	void computeEncodeStartWhile(RgfxObjId buffer, uint64_t offset, uint64_t comparison,
	                             uint32_t reference_value);
	void computeEncodeStartElse();
	void computeEncodeStartDoWhile();
	void computeCompressedTextureReinterpretationFlush();

	// --- blit ops -------------------------------------------------------------
	void blitCopyBufferToBuffer(RgfxObjId source_buffer, RgfxObjId destination_buffer,
	                            uint64_t source_offset, uint64_t destination_offset, uint64_t size);
	void blitCopyBufferToTexture(RgfxObjId source_buffer, RgfxObjId destination_texture,
	                             uint64_t source_offset, uint64_t source_bytes_per_row,
	                             uint64_t source_bytes_per_image, uint64_t source_size_width,
	                             uint64_t source_size_height, uint64_t source_size_depth,
	                             uint64_t destination_slice, uint64_t destination_level,
	                             uint64_t destination_origin_x, uint64_t destination_origin_y,
	                             uint64_t destination_origin_z);
	void blitCopyBufferToTextureOptions(
	    RgfxObjId source_buffer, RgfxObjId destination_texture, uint64_t source_offset,
	    uint64_t source_bytes_per_row, uint64_t source_bytes_per_image, uint64_t source_size_width,
	    uint64_t source_size_height, uint64_t source_size_depth, uint64_t destination_slice,
	    uint64_t destination_level, uint64_t destination_origin_x, uint64_t destination_origin_y,
	    uint64_t destination_origin_z, uint64_t options);
	void blitCopyTextureToBuffer(RgfxObjId source_texture, RgfxObjId destination_buffer,
	                             uint64_t source_slice, uint64_t source_level,
	                             uint64_t source_origin_x, uint64_t source_origin_y,
	                             uint64_t source_origin_z, uint64_t source_size_width,
	                             uint64_t source_size_height, uint64_t source_size_depth,
	                             uint64_t destination_offset, uint64_t destination_bytes_per_row,
	                             uint64_t destination_bytes_per_image);
	void blitCopyTextureToBufferOptions(
	    RgfxObjId source_texture, RgfxObjId destination_buffer, uint64_t source_slice,
	    uint64_t source_level, uint64_t source_origin_x, uint64_t source_origin_y,
	    uint64_t source_origin_z, uint64_t source_size_width, uint64_t source_size_height,
	    uint64_t source_size_depth, uint64_t destination_offset, uint64_t destination_bytes_per_row,
	    uint64_t destination_bytes_per_image, uint64_t options);
	void blitCopyTextureRegion(RgfxObjId source_texture, RgfxObjId destination_texture,
	                           uint64_t source_slice, uint64_t source_level, uint64_t source_origin_x,
	                           uint64_t source_origin_y, uint64_t source_origin_z,
	                           uint64_t source_size_width, uint64_t source_size_height,
	                           uint64_t source_size_depth, uint64_t destination_slice,
	                           uint64_t destination_level, uint64_t destination_origin_x,
	                           uint64_t destination_origin_y, uint64_t destination_origin_z);
	void blitCopyTextureRegionOptions(
	    RgfxObjId source_texture, RgfxObjId destination_texture, uint64_t source_slice,
	    uint64_t source_level, uint64_t source_origin_x, uint64_t source_origin_y,
	    uint64_t source_origin_z, uint64_t source_size_width, uint64_t source_size_height,
	    uint64_t source_size_depth, uint64_t destination_slice, uint64_t destination_level,
	    uint64_t destination_origin_x, uint64_t destination_origin_y, uint64_t destination_origin_z,
	    uint64_t options);
	void blitCopyTextureSlices(RgfxObjId source_texture, RgfxObjId destination_texture,
	                           uint64_t source_slice, uint64_t source_level,
	                           uint64_t destination_slice, uint64_t destination_level,
	                           uint64_t slice_count, uint64_t level_count);
	void blitCopyIndirectCommandBuffer(RgfxObjId source, RgfxObjId destination,
	                                   uint64_t source_range_location, uint64_t source_range_length,
	                                   uint64_t destination_index);
	void blitFillBuffer(RgfxObjId buffer, uint64_t range_location, uint64_t range_length,
	                    uint8_t value);
	void blitFillBufferPattern4(RgfxObjId buffer, uint64_t range_location, uint64_t range_length,
	                            uint32_t pattern);
	void blitFillTexture(RgfxObjId texture, uint64_t level, uint64_t slice, uint64_t region_origin_x,
	                     uint64_t region_origin_y, uint64_t region_origin_z,
	                     uint64_t region_size_width, uint64_t region_size_height,
	                     uint64_t region_size_depth, const void *bytes, uint64_t length);
	void blitFillTextureColor(RgfxObjId texture, uint64_t level, uint64_t slice,
	                          uint64_t region_origin_x, uint64_t region_origin_y,
	                          uint64_t region_origin_z, uint64_t region_size_width,
	                          uint64_t region_size_height, uint64_t region_size_depth,
	                          double red, double green, double blue, double alpha,
	                          uint64_t pixel_format);
	void blitGenerateMipmaps(RgfxObjId texture);
	void blitInvalidateCompressedTexture(RgfxObjId texture);
	void blitInvalidateCompressedTextureSlice(RgfxObjId texture, uint64_t slice, uint64_t level);
	void blitOptimizeForCpu(RgfxObjId texture);
	void blitOptimizeForCpuSlice(RgfxObjId texture, uint64_t slice, uint64_t level);
	void blitOptimizeForGpu(RgfxObjId texture);
	void blitOptimizeForGpuSlice(RgfxObjId texture, uint64_t slice, uint64_t level);
	void blitOptimizeIndirectCommandBuffer(RgfxObjId icb, uint64_t range_location,
	                                       uint64_t range_length);
	void blitResetCommandsInBuffer(RgfxObjId icb, uint64_t range_location, uint64_t range_length);
	void blitSynchronizeResource(RgfxObjId resource, uint32_t resource_kind);
	void blitSynchronizeTexture(RgfxObjId texture, uint64_t slice, uint64_t level);
	void blitUpdateFence(RgfxObjId fence);
	void blitWaitForFence(RgfxObjId fence);

	// --- IOSurface write tracking & retained object keeping -------------------
	void noteSurfaceWriteId(uint32_t surfaceId);

	using KeepFn = void (*)(void *context, const void *object, bool tracksInFlight);

	void setKeeper(KeepFn keep, KeepFn keepLocked, void *context)
	{
		m_keep = keep;
		m_keepLocked = keepLocked;
		m_keepContext = context;
	}
	// An unretained buffer tracks uses without populating either pointer
	// cache. A resource wrapper can disappear and its address be reused.
	void setUsageTracker(void *context) { m_keepContext = context; }
	void *usageTracker() const { return m_keepContext; }
	bool isSegment() const { return m_isSegment; }
	bool hasKeeper() const { return m_keep != nullptr; }
	void keep(const void *object, bool tracksInFlight)
	{
		if (m_keep == nullptr || object == nullptr || object == m_lastKept)
			return;
		m_lastKept = object;
		m_keep(m_keepContext, object, tracksInFlight);
	}
	uint64_t keepStamp() const { return m_keepStamp; }

	bool namedBefore(const void *object, uint64_t *id) const
	{
		const Named &n = m_named[namedSlot(object)];
		if (n.object != object)
			return false;
		*id = n.id;
		return true;
	}
	void namedNote(const void *object, uint64_t id)
	{
		if (m_keep != nullptr)
			m_named[namedSlot(object)] = {object, id};
	}

	// --- parallel render passes -----------------------------------------------
	uint32_t renderStateSet() const { return m_renderStateSet; }
	void appendSegment(RgfxEncoder &segment, uint32_t reset, const RgfxRenderTargetSize &target);

private:
	struct Named {
		const void *object;
		uint64_t id;
	};
	static constexpr size_t kNamedSlots = 32;
	static size_t namedSlot(const void *object)
	{
		return static_cast<size_t>((reinterpret_cast<uint64_t>(object) * 0x9e3779b97f4a7c15ull) >> 59);
	}

	void recordSegmentOp(std::function<void(RgfxEncoder &)> fn)
	{
		m_segmentOps.push_back(std::move(fn));
	}

	M2vCmdBuf *m_cmdbuf = nullptr;
	// Drain earlier draws before every other render operation.
	const M2vApi *renderApi();
	M2vRenderEnc *m_renderEnc = nullptr;
	RgfxVertexDraws m_uploadDraws;
	M2vComputeEnc *m_computeEnc = nullptr;
	M2vBlitEnc *m_blitEnc = nullptr;
	bool m_encoderOpen = false;
	bool m_isSegment = false;

	uint32_t m_renderStateSet = 0;
	uint64_t m_keepStamp = 0;
	std::vector<std::function<void(RgfxEncoder &)>> m_segmentOps;
	std::vector<uint32_t> m_segmentSurfaceWrites;

	KeepFn m_keep = nullptr;
	KeepFn m_keepLocked = nullptr;
	void *m_keepContext = nullptr;
	const void *m_lastKept = nullptr;
	Named m_named[kNamedSlots] = {};
};

#endif // RGFX_ENCODER_HPP_
