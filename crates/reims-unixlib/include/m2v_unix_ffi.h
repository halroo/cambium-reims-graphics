/* SPDX-License-Identifier: MIT */
/*
 * m2v_unix_ffi.h: Flat C ABI between Mach-O GPUBundle (reims-graphics.bundle)
 * and the in-process Linux ELF Vulkan runtime (/reims/libm2v_unix.so).
 *
 * Dual-ABI invariants:
 *  - Mach-O threads keep Darwin pthread TLS on %gs and attach a glibc TCB on %fs
 *    via M2vHostHandshake::attach_tls before calling any M2vApi function.
 *  - Linux threads inside libm2v_unix.so (m2v-submit, m2v-complete, epoll) have
 *    NO Darwin %gs TLS and never invoke Mach-O/Objective-C callbacks directly;
 *    async completion/scheduled/shared-event/deallocator callbacks push small POD
 *    M2vCallbackEvent records drained by one lazy Darwin pthread per device.
 *  - Object handles (uint64_t) are opaque Rust heap pointers (*mut M2vObject,
 *    0 = nil), eliminating RGFX wire serialization, ring buffers, BAR bounce
 *    buffers, integer handle tables, and broker/worker daemons.
 */

#ifndef M2V_UNIX_FFI_H_
#define M2V_UNIX_FFI_H_

#include <stddef.h>
#include <stdint.h>

#include "reims_graphics_wire.h"

#ifdef __cplusplus
extern "C" {
#endif

#define M2V_ABI_VERSION 4u

typedef struct M2vDevice M2vDevice;
typedef struct M2vCmdBuf M2vCmdBuf;
typedef struct M2vRenderEnc M2vRenderEnc;
typedef struct M2vComputeEnc M2vComputeEnc;
typedef struct M2vBlitEnc M2vBlitEnc;
struct M2vApi;

/* Handshake block passed on the stack from Mach-O bootstrap to m2v-unix-host. */
typedef struct M2vHostHandshake {
	uint64_t saved_rsp;
	uint64_t saved_rbp;
	uint64_t saved_rbx;
	uint64_t saved_r12;
	uint64_t saved_r13;
	uint64_t saved_r14;
	uint64_t saved_r15;
	uint64_t return_rip;
	uint32_t abi_version;
	int32_t status;
	void *main_tcb;
	void *(*attach_tls)(void);
	void (*recycle_tls)(void *tcb);
	const struct M2vApi *api;
	char error[256];
} M2vHostHandshake;

enum M2vCallbackKind {
	M2V_CB_SCHEDULED = 1,
	M2V_CB_COMPLETED = 2,
	M2V_CB_SHARED_EVENT = 3,
	M2V_CB_DEALLOCATOR = 4,
};

typedef struct M2vCallbackEvent {
	uint32_t kind;
	uint32_t status;
	uint64_t cookie;
	uint64_t value;
	uint64_t gpu_start_ns;
	uint64_t gpu_end_ns;
} M2vCallbackEvent;

typedef struct M2vSamplerParams {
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
} M2vSamplerParams;

typedef struct M2vFunctionRef {
	uint64_t library;
	const char *entry_point;
	const RgfxFunctionConstant *constants;
	uint32_t constant_count;
	uint32_t reserved;
} M2vFunctionRef;

typedef struct M2vLinkedFunctionRef {
	M2vFunctionRef function;
	uint32_t list;
	uint32_t options;
	const char *group;
	const char *specialized_name;
} M2vLinkedFunctionRef;

typedef struct M2vPipelineLibraryRef {
	uint64_t library;
	const char *install_name;
} M2vPipelineLibraryRef;

typedef struct M2vRenderPipelineParams {
	M2vFunctionRef vertex;
	M2vFunctionRef fragment;
	const char *label;
	uint32_t raster_sample_count;
	uint32_t color_attachment_count;
	RgfxColorAttachmentDesc colors[8];
	uint32_t depth_pixel_format;
	uint32_t stencil_pixel_format;
	const RgfxVertexBufferLayout *vertex_layouts;
	uint32_t vertex_layout_count;
	uint32_t reserved0;
	const RgfxVertexAttribute *vertex_attributes;
	uint32_t vertex_attribute_count;
	uint32_t flags;
	uint32_t input_primitive_topology;
	uint32_t max_vertex_amplification_count;
	const M2vLinkedFunctionRef *vertex_linked;
	uint32_t vertex_linked_count;
	uint32_t reserved1;
	const M2vLinkedFunctionRef *fragment_linked;
	uint32_t fragment_linked_count;
	uint32_t reserved2;
	const RgfxRenderPipelinePrivateState *private_state;
	uint32_t tessellation_partition_mode;
	uint32_t max_tessellation_factor;
	uint32_t tessellation_factor_format;
	uint32_t tessellation_control_point_index_type;
	uint32_t tessellation_factor_step_function;
	uint32_t tessellation_output_winding_order;
	uint32_t max_vertex_call_stack_depth;
	uint32_t max_fragment_call_stack_depth;
} M2vRenderPipelineParams;

typedef struct M2vMeshRenderPipelineParams {
	M2vFunctionRef object;
	M2vFunctionRef mesh;
	M2vFunctionRef fragment;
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
	const M2vLinkedFunctionRef *object_linked;
	uint32_t object_linked_count;
	uint32_t reserved0;
	const M2vLinkedFunctionRef *mesh_linked;
	uint32_t mesh_linked_count;
	uint32_t reserved1;
	const M2vLinkedFunctionRef *fragment_linked;
	uint32_t fragment_linked_count;
	uint32_t reserved2;
} M2vMeshRenderPipelineParams;

typedef struct M2vComputePipelineParams {
	M2vFunctionRef function;
	uint32_t flags;
	uint32_t max_total_threads_per_threadgroup;
	uint32_t max_call_stack_depth;
	uint32_t reserved0;
	const RgfxVertexBufferLayout *stage_input_layouts;
	uint32_t stage_input_layout_count;
	uint32_t reserved1;
	const RgfxVertexAttribute *stage_input_attributes;
	uint32_t stage_input_attribute_count;
	uint32_t stage_input_index_type;
	uint32_t stage_input_index_buffer_index;
	uint32_t reserved2;
	const M2vLinkedFunctionRef *linked;
	uint32_t linked_count;
	uint32_t reserved3;
	const M2vPipelineLibraryRef *libraries;
	uint32_t library_count;
	uint32_t reserved4;
} M2vComputePipelineParams;

/* Each entry is a vertex buffer binding followed by a non-indexed draw.
 * The caller keeps the handles alive through render_vertex_draws. */
typedef struct M2vVertexDraw {
	uint64_t buffer, offset, index;
	uint64_t primitive_type, vertex_start, vertex_count;
} M2vVertexDraw;

typedef struct M2vApi {
	uint32_t abi_version;

	/* Device, capabilities & callback queue */
	int32_t (*query_device_caps)(RgfxDeviceInfo *out_info);
	M2vDevice *(*device_create)(int32_t sync_fd);
	void (*device_destroy)(M2vDevice *dev);
	int32_t (*device_is_venus)(M2vDevice *dev);
	int32_t (*device_has_unified_memory)(M2vDevice *dev);
	int32_t (*device_wait_callbacks)(M2vDevice *dev, M2vCallbackEvent *out_events,
	                                 uint32_t max_events, int32_t timeout_ms);
	void (*device_shutdown_callbacks)(M2vDevice *dev);
	void (*object_destroy)(M2vDevice *dev, uint64_t handle);

	/* Device queries */
	int32_t (*heap_texture_size_and_align)(M2vDevice *dev, const RgfxTextureDescriptor *desc,
	                                       uint64_t *out_size, uint64_t *out_align);
	uint32_t (*argument_layout_descriptors)(M2vDevice *dev, const RgfxArgumentDescriptor *descs,
	                                        uint32_t count, void *out_buf, uint64_t buf_cap,
	                                        uint64_t *out_needed);
	uint32_t (*argument_layout_function)(M2vDevice *dev, uint64_t lib_handle,
	                                     const char *entry_point,
	                                     const RgfxFunctionConstant *constants,
	                                     uint32_t constant_count, uint32_t buffer_index,
	                                     void *out_buf, uint64_t buf_cap, uint64_t *out_needed);

	/* Command queues */
	uint64_t (*queue_create)(M2vDevice *dev, uint32_t flags);

	/* The guest owns automatic heap ranges. Both automatic and placement
	 * heaps receive explicit subresource offsets through this table. */
	uint64_t (*heap_create)(M2vDevice *dev, uint64_t size_bytes, uint32_t options,
	                        int32_t heap_type, uint64_t *out_gpu_addr, void **out_contents,
	                        uint64_t *out_size);
	uint64_t (*heap_create_nocopy)(M2vDevice *dev, void *ptr, uint64_t size_bytes, uint32_t options,
	                               int32_t heap_type, uint64_t dealloc_cookie,
	                               uint64_t *out_gpu_addr);
	uint64_t (*heap_set_purgeable)(M2vDevice *dev, uint64_t heap_handle, uint64_t state);

	uint64_t (*buffer_create)(M2vDevice *dev, uint64_t length, uint32_t options,
	                          uint64_t *out_gpu_addr, void **out_contents);
	uint64_t (*buffer_create_nocopy)(M2vDevice *dev, void *ptr, uint64_t length, uint32_t options,
	                                 uint64_t zero_from, uint64_t dealloc_cookie,
	                                 uint64_t *out_gpu_addr);
	uint64_t (*buffer_create_in_heap)(M2vDevice *dev, uint64_t heap_handle, uint64_t offset,
	                                  uint64_t length, uint32_t options, uint64_t *out_gpu_addr,
	                                  void **out_contents);
	void (*buffer_did_modify_range)(M2vDevice *dev, uint64_t buf_handle, uint64_t location,
	                                uint64_t length);
	void (*buffer_note_escaped)(M2vDevice *dev, uint64_t buf_handle);
	uint64_t (*buffer_set_purgeable)(M2vDevice *dev, uint64_t buf_handle, uint64_t state);

	/* Textures & IOSurface */
	uint64_t (*texture_create)(M2vDevice *dev, const RgfxTextureDescriptor *desc,
	                           uint64_t heap_handle, uint64_t heap_offset,
	                           uint64_t *out_resource_id);
	uint64_t (*texture_create_managed)(M2vDevice *dev, const RgfxTextureDescriptor *desc,
	                                   uint64_t cpu_buf_handle, uint32_t bytes_per_block,
	                                   uint32_t block_width, uint32_t block_height, uint32_t flags,
	                                   uint64_t *out_resource_id);
	void (*texture_replace_region_managed)(M2vDevice *dev, uint64_t tex_handle, uint32_t level,
	                                       uint32_t slice, const uint32_t origin[3],
	                                       const uint32_t size[3]);
	int32_t (*texture_replace_region_bytes)(M2vDevice *dev, uint64_t tex_handle, uint32_t level,
	                                        uint32_t slice, const uint32_t origin[3],
	                                        const uint32_t size[3], const void *bytes,
	                                        uint64_t bytes_per_row, uint64_t bytes_per_image);
	int32_t (*texture_get_bytes)(M2vDevice *dev, uint64_t tex_handle, uint32_t level,
	                             uint32_t slice, const uint32_t origin[3], const uint32_t size[3],
	                             void *out_bytes, uint64_t bytes_per_row, uint64_t bytes_per_image);
	uint64_t (*texture_create_view)(M2vDevice *dev, const RgfxTextureView *view,
	                                uint64_t *out_resource_id);
	uint64_t (*texture_create_from_buffer)(M2vDevice *dev, uint64_t buf_handle, uint64_t offset,
	                                       uint64_t bytes_per_row, uint64_t bytes_per_image,
	                                       int32_t is_linear_spi, const RgfxTextureDescriptor *desc,
	                                       uint64_t *out_resource_id);
	uint64_t (*texture_create_iosurface)(M2vDevice *dev, int32_t dmabuf_fd, uint64_t alloc_size,
	                                     void *base_ptr, uint32_t surface_id, uint32_t plane,
	                                     uint64_t plane_offset, uint64_t bytes_per_row,
	                                     const RgfxSurfaceFacts *facts,
	                                     const RgfxTextureDescriptor *desc, uint64_t dealloc_cookie,
	                                     uint64_t *out_resource_id);
	void (*texture_did_modify_data)(M2vDevice *dev, uint64_t tex_handle);
	uint64_t (*texture_set_purgeable)(M2vDevice *dev, uint64_t tex_handle, uint64_t state);
	void (*evict_iosurface_cache)(M2vDevice *dev, uint32_t surface_id);

	/* State objects, shaders, pipelines & ICB */
	uint64_t (*sampler_create)(M2vDevice *dev, const M2vSamplerParams *params,
	                           uint64_t *out_resource_id);
	uint64_t (*depth_stencil_create)(M2vDevice *dev, uint32_t depth_compare,
	                                 int32_t depth_write_enabled,
	                                 const RgfxStencilDescriptor *front,
	                                 const RgfxStencilDescriptor *back);
	uint64_t (*library_create)(M2vDevice *dev, const void *bytes, uint64_t byte_len,
	                           const uint8_t *key32, uint32_t *out_status);
	uint64_t (*library_lookup)(M2vDevice *dev, const uint8_t *key32, uint64_t slice_size);
	uint64_t (*render_pipeline_create)(M2vDevice *dev, const M2vRenderPipelineParams *params,
	                                   RgfxPipelineReflection *out_refl);
	uint64_t (*mesh_render_pipeline_create)(M2vDevice *dev,
	                                        const M2vMeshRenderPipelineParams *params,
	                                        RgfxPipelineReflection *out_refl,
	                                        RgfxMeshPipelineReflection *out_mesh);
	uint64_t (*compute_pipeline_create)(M2vDevice *dev, const M2vComputePipelineParams *params,
	                                    RgfxPipelineReflection *out_refl);
	uint64_t (*function_handle_create)(M2vDevice *dev, uint64_t pipeline_handle,
	                                   const M2vLinkedFunctionRef *func, uint32_t *out_status);
	uint64_t (*function_table_create)(M2vDevice *dev, uint64_t pipeline_handle, uint64_t count,
	                                  RgfxFunctionPointerState *out_state);
	int32_t (*function_table_set)(M2vDevice *dev, uint64_t table_handle, uint64_t first,
	                              const uint64_t *handles, uint64_t count);
	uint64_t (*icb_create)(M2vDevice *dev, const RgfxIcbCreate *desc, uint64_t *out_resource_id);

	/* Sync objects */
	uint64_t (*event_create)(M2vDevice *dev);
	uint64_t (*fence_create)(M2vDevice *dev);
	uint64_t (*shared_event_create)(M2vDevice *dev, uint64_t initial_value, int32_t event_fd,
	                                uint64_t *out_current_value);
	uint64_t (*shared_event_signaled_value)(M2vDevice *dev, uint64_t se_handle);
	void (*shared_event_set_signaled_value)(M2vDevice *dev, uint64_t se_handle, uint64_t value);
	int32_t (*shared_event_wait)(M2vDevice *dev, uint64_t se_handle, uint64_t value,
	                             uint64_t timeout_ms);
	void (*shared_event_notify)(M2vDevice *dev, uint64_t se_handle, uint64_t value,
	                            uint64_t cookie);

	/* Command buffers */
	M2vCmdBuf *(*cmdbuf_create)(M2vDevice *dev, uint64_t queue_handle);
	void (*cmdbuf_destroy)(M2vCmdBuf *cb);
	void (*cmdbuf_signal_event)(M2vCmdBuf *cb, uint64_t event_handle, uint64_t value);
	void (*cmdbuf_wait_event)(M2vCmdBuf *cb, uint64_t event_handle, uint64_t value);
	void (*cmdbuf_add_scheduled_cookie)(M2vCmdBuf *cb, uint64_t cookie);
	void (*cmdbuf_add_completed_cookie)(M2vCmdBuf *cb, uint64_t cookie);
	void (*cmdbuf_note_surface_write)(M2vCmdBuf *cb, uint32_t surface_id);
	int32_t (*cmdbuf_commit)(M2vCmdBuf *cb);
	void (*cmdbuf_wait_scheduled)(M2vCmdBuf *cb);
	void (*cmdbuf_wait_completed)(M2vCmdBuf *cb, uint32_t *out_status, uint64_t *out_err_code,
	                              uint64_t *out_gpu_start_ns, uint64_t *out_gpu_end_ns);
	uint32_t (*cmdbuf_status)(M2vCmdBuf *cb, uint64_t *out_err_code, uint64_t *out_gpu_start_ns,
	                          uint64_t *out_gpu_end_ns);

	/* Encoder framing */
	M2vRenderEnc *(*cmdbuf_begin_render)(M2vCmdBuf *cb, const RgfxRenderPassDesc *desc,
	                                     const RgfxRenderPassColorAttachment *colors,
	                                     uint32_t color_count,
	                                     const RgfxRenderPassSamplePositions *positions,
	                                     const RgfxRenderPassVisibility *visibility);
	void (*cmdbuf_end_render)(M2vRenderEnc *enc);
	M2vComputeEnc *(*cmdbuf_begin_compute)(M2vCmdBuf *cb, int32_t has_dispatch_type,
	                                       uint32_t dispatch_type);
	void (*cmdbuf_end_compute)(M2vComputeEnc *enc);
	M2vBlitEnc *(*cmdbuf_begin_blit)(M2vCmdBuf *cb);
	void (*cmdbuf_end_blit)(M2vBlitEnc *enc);

	/* Render encoder ops */
	void (*render_set_pipeline)(M2vRenderEnc *enc, uint64_t pipeline);
	void (*render_set_vertex_buffer)(M2vRenderEnc *enc, uint64_t buffer, uint64_t offset,
	                                 uint64_t index);
	void (*render_set_fragment_buffer)(M2vRenderEnc *enc, uint64_t buffer, uint64_t offset,
	                                   uint64_t index);
	void (*render_set_fragment_texture)(M2vRenderEnc *enc, uint64_t texture, uint64_t index);
	void (*render_set_viewport)(M2vRenderEnc *enc, double ox, double oy, double w, double h,
	                            double znear, double zfar);
	void (*render_set_scissor_rect)(M2vRenderEnc *enc, uint64_t x, uint64_t y, uint64_t w,
	                                uint64_t h);
	void (*render_draw_primitives)(M2vRenderEnc *enc, uint64_t prim_type, uint64_t vstart,
	                               uint64_t vcount);
	void (*render_draw_indexed_primitives)(M2vRenderEnc *enc, uint64_t prim_type, uint64_t icount,
	                                       uint64_t itype, uint64_t ibuf, uint64_t ioffset);
	void (*render_draw_primitives_instances)(M2vRenderEnc *enc, uint64_t prim_type, uint64_t vstart,
	                                         uint64_t vcount, uint64_t instances);
	void (*render_draw_primitives_base)(M2vRenderEnc *enc, uint64_t prim_type, uint64_t vstart,
	                                    uint64_t vcount, uint64_t instances, uint64_t base_inst);
	void (*render_draw_primitives_indirect)(M2vRenderEnc *enc, uint64_t prim_type, uint64_t ind_buf,
	                                        uint64_t ind_offset);
	void (*render_draw_indexed_primitives_instances)(M2vRenderEnc *enc, uint64_t prim_type,
	                                                 uint64_t icount, uint64_t itype, uint64_t ibuf,
	                                                 uint64_t ioffset, uint64_t instances);
	void (*render_draw_indexed_primitives_base)(M2vRenderEnc *enc, uint64_t prim_type,
	                                            uint64_t icount, uint64_t itype, uint64_t ibuf,
	                                            uint64_t ioffset, uint64_t instances,
	                                            int64_t base_vertex, uint64_t base_inst);
	void (*render_draw_indexed_primitives_indirect)(M2vRenderEnc *enc, uint64_t prim_type,
	                                                uint64_t itype, uint64_t ibuf, uint64_t ioffset,
	                                                uint64_t ind_buf, uint64_t ind_offset);
	void (*render_draw_patches)(M2vRenderEnc *enc, uint64_t cp_count, uint64_t pstart,
	                            uint64_t pcount, uint64_t pidx_buf, uint64_t pidx_off,
	                            uint64_t instances, uint64_t base_inst);
	void (*render_draw_patches_indirect)(M2vRenderEnc *enc, uint64_t cp_count, uint64_t pidx_buf,
	                                     uint64_t pidx_off, uint64_t ind_buf, uint64_t ind_off);
	void (*render_draw_indexed_patches)(M2vRenderEnc *enc, uint64_t cp_count, uint64_t pstart,
	                                    uint64_t pcount, uint64_t pidx_buf, uint64_t pidx_off,
	                                    uint64_t cpidx_buf, uint64_t cpidx_off, uint64_t instances,
	                                    uint64_t base_inst);
	void (*render_draw_indexed_patches_indirect)(M2vRenderEnc *enc, uint64_t cp_count,
	                                             uint64_t pidx_buf, uint64_t pidx_off,
	                                             uint64_t cpidx_buf, uint64_t cpidx_off,
	                                             uint64_t ind_buf, uint64_t ind_off);
	void (*render_dispatch_threads_per_tile)(M2vRenderEnc *enc, uint64_t w, uint64_t h, uint64_t d);
	void (*render_dispatch_threads_per_tile_in_region)(M2vRenderEnc *enc, uint64_t w, uint64_t h,
	                                                   uint64_t d, uint64_t ox, uint64_t oy,
	                                                   uint64_t oz, uint64_t rw, uint64_t rh,
	                                                   uint64_t rd);
	void (*render_dispatch_threads_per_tile_in_region_index)(M2vRenderEnc *enc, uint64_t w,
	                                                         uint64_t h, uint64_t d, uint64_t ox,
	                                                         uint64_t oy, uint64_t oz, uint64_t rw,
	                                                         uint64_t rh, uint64_t rd,
	                                                         uint32_t rt_index);
	void (*render_execute_commands_in_buffer)(M2vRenderEnc *enc, uint64_t icb, uint64_t loc,
	                                          uint64_t len);
	void (*render_execute_commands_indirect)(M2vRenderEnc *enc, uint64_t icb, uint64_t ind_buf,
	                                         uint64_t ind_off);
	void (*render_memory_barrier_scope)(M2vRenderEnc *enc, uint64_t scope, uint64_t after,
	                                    uint64_t before);
	void (*render_update_fence)(M2vRenderEnc *enc, uint64_t fence, uint64_t stages);
	void (*render_wait_for_fence)(M2vRenderEnc *enc, uint64_t fence, uint64_t stages);
	void (*render_set_cull_mode)(M2vRenderEnc *enc, uint64_t mode);
	void (*render_set_front_facing_winding)(M2vRenderEnc *enc, uint64_t winding);
	void (*render_set_triangle_fill_mode)(M2vRenderEnc *enc, uint64_t mode);
	void (*render_set_depth_clip_mode)(M2vRenderEnc *enc, uint64_t mode);
	void (*render_set_provoking_vertex_mode)(M2vRenderEnc *enc, uint64_t mode);
	void (*render_set_depth_store_action)(M2vRenderEnc *enc, uint64_t action);
	void (*render_set_stencil_store_action)(M2vRenderEnc *enc, uint64_t action);
	void (*render_set_stencil_store_action_options)(M2vRenderEnc *enc, uint64_t opts);
	void (*render_set_depth_store_action_options)(M2vRenderEnc *enc, uint64_t opts);
	void (*render_set_color_store_action)(M2vRenderEnc *enc, uint64_t action, uint64_t index);
	void (*render_set_color_store_action_options)(M2vRenderEnc *enc, uint64_t opts, uint64_t index);
	void (*render_set_visibility_result_mode)(M2vRenderEnc *enc, uint64_t mode, uint64_t offset);
	void (*render_set_vertex_amplification_mode)(M2vRenderEnc *enc, uint64_t mode, uint64_t value);
	void (*render_set_vertex_buffer_offset)(M2vRenderEnc *enc, uint64_t offset, uint64_t index);
	void (*render_set_fragment_buffer_offset)(M2vRenderEnc *enc, uint64_t offset, uint64_t index);
	void (*render_set_tile_buffer_offset)(M2vRenderEnc *enc, uint64_t offset, uint64_t index);
	void (*render_set_vertex_buffer_offset_stride)(M2vRenderEnc *enc, uint64_t offset,
	                                               uint64_t stride, uint64_t index);
	void (*render_set_threadgroup_memory_length)(M2vRenderEnc *enc, uint64_t length,
	                                             uint64_t offset, uint64_t index);
	void (*render_set_alpha_test_ref)(M2vRenderEnc *enc, float ref_val);
	void (*render_set_line_width)(M2vRenderEnc *enc, float width);
	void (*render_set_point_size)(M2vRenderEnc *enc, float size);
	void (*render_set_tessellation_scale)(M2vRenderEnc *enc, float scale);
	void (*render_set_blend_color)(M2vRenderEnc *enc, float r, float g, float b, float a);
	void (*render_set_depth_bias)(M2vRenderEnc *enc, float bias, float slope, float clamp);
	void (*render_set_viewport_transform_enabled)(M2vRenderEnc *enc, int32_t enabled);
	void (*render_set_primitive_restart_enabled)(M2vRenderEnc *enc, uint64_t index,
	                                             int32_t enabled);
	void (*render_set_stencil_reference_values)(M2vRenderEnc *enc, uint32_t front, uint32_t back);
	void (*render_set_depth_cleared)(M2vRenderEnc *enc);
	void (*render_set_stencil_cleared)(M2vRenderEnc *enc);
	void (*render_set_depth_stencil_state)(M2vRenderEnc *enc, uint64_t state);
	void (*render_set_color_resolve_texture)(M2vRenderEnc *enc, uint64_t tex, uint64_t slice,
	                                         uint64_t dp, uint64_t level, uint64_t index,
	                                         uint32_t y_invert);
	void (*render_set_depth_resolve_texture)(M2vRenderEnc *enc, uint64_t tex, uint64_t slice,
	                                         uint64_t dp, uint64_t level, uint32_t y_invert);
	void (*render_set_stencil_resolve_texture)(M2vRenderEnc *enc, uint64_t tex, uint64_t slice,
	                                           uint64_t dp, uint64_t level, uint32_t y_invert);
	void (*render_set_tessellation_factor_buffer)(M2vRenderEnc *enc, uint64_t buf, uint64_t off,
	                                              uint64_t stride);
	void (*render_set_buffers)(M2vRenderEnc *enc, uint32_t stage, uint64_t loc,
	                           const RgfxBufferBinding *bindings, uint32_t count);
	void (*render_set_vertex_buffers_strides)(M2vRenderEnc *enc, uint64_t loc,
	                                          const RgfxBufferStrideBinding *bindings,
	                                          uint32_t count);
	void (*render_set_textures)(M2vRenderEnc *enc, uint32_t stage, uint64_t loc,
	                            const RgfxTextureBinding *textures, uint32_t count);
	void (*render_set_samplers)(M2vRenderEnc *enc, uint32_t stage, uint64_t loc,
	                            const RgfxSamplerBinding *samplers, uint32_t count);
	void (*render_set_samplers_lod)(M2vRenderEnc *enc, uint32_t stage, uint64_t loc,
	                                const RgfxSamplerLodBinding *samplers, uint32_t count);
	void (*render_set_object_buffer_offset)(M2vRenderEnc *enc, uint64_t offset, uint64_t index);
	void (*render_set_mesh_buffer_offset)(M2vRenderEnc *enc, uint64_t offset, uint64_t index);
	void (*render_set_object_threadgroup_memory_length)(M2vRenderEnc *enc, uint64_t length,
	                                                    uint64_t index);
	void (*render_draw_mesh_threadgroups)(M2vRenderEnc *enc, const uint64_t groups[3],
	                                      const uint64_t obj_threads[3],
	                                      const uint64_t mesh_threads[3]);
	void (*render_draw_mesh_threads)(M2vRenderEnc *enc, const uint64_t threads[3],
	                                 const uint64_t obj_threads[3],
	                                 const uint64_t mesh_threads[3]);
	void (*render_draw_mesh_threadgroups_indirect)(M2vRenderEnc *enc, uint64_t ind_buf,
	                                               uint64_t ind_off, const uint64_t obj_threads[3],
	                                               const uint64_t mesh_threads[3]);
	void (*render_set_scissor_rects)(M2vRenderEnc *enc, const RgfxScissorRectElem *rects,
	                                 uint32_t count);
	void (*render_set_viewports)(M2vRenderEnc *enc, const RgfxViewportElem *viewports,
	                             uint32_t count);
	void (*render_set_vertex_amplification_count)(M2vRenderEnc *enc,
	                                              const RgfxViewMapping *mappings, uint32_t count);
	void (*render_use_heaps)(M2vRenderEnc *enc, const RgfxHeapBinding *heaps, uint32_t count,
	                         int32_t has_stages, uint64_t stages);
	void (*render_use_resources)(M2vRenderEnc *enc, const RgfxResourceBinding *resources,
	                             uint32_t count, uint64_t usage, int32_t has_stages,
	                             uint64_t stages);

	/* Compute encoder ops */
	void (*compute_set_pipeline)(M2vComputeEnc *enc, uint64_t pipeline);
	void (*compute_set_buffer_offset)(M2vComputeEnc *enc, uint64_t offset, uint64_t index);
	void (*compute_set_buffer_offset_stride)(M2vComputeEnc *enc, uint64_t offset, uint64_t stride,
	                                         uint64_t index);
	void (*compute_set_buffers)(M2vComputeEnc *enc, uint64_t loc,
	                            const RgfxComputeBufferBinding *bindings, uint32_t count);
	void (*compute_set_buffers_strides)(M2vComputeEnc *enc, uint64_t loc,
	                                    const RgfxComputeBufferStrideBinding *bindings,
	                                    uint32_t count);
	void (*compute_set_texture)(M2vComputeEnc *enc, uint64_t texture, uint64_t index);
	void (*compute_set_textures)(M2vComputeEnc *enc, uint64_t loc,
	                             const RgfxComputeTextureBinding *textures, uint32_t count);
	void (*compute_set_samplers)(M2vComputeEnc *enc, uint64_t loc,
	                             const RgfxComputeSamplerBinding *samplers, uint32_t count);
	void (*compute_set_samplers_lod)(M2vComputeEnc *enc, uint64_t loc,
	                                 const RgfxComputeSamplerLodBinding *samplers, uint32_t count);
	void (*compute_set_visible_function_table)(M2vComputeEnc *enc, uint64_t table, uint64_t index);
	void (*compute_set_visible_function_tables)(
	    M2vComputeEnc *enc, uint64_t loc, const RgfxComputeVisibleFunctionTableBinding *tables,
	    uint32_t count);
	void (*compute_set_threadgroup_memory_length)(M2vComputeEnc *enc, uint64_t length,
	                                              uint64_t index);
	void (*compute_set_stage_in_region)(M2vComputeEnc *enc, uint64_t ox, uint64_t oy, uint64_t oz,
	                                    uint64_t w, uint64_t h, uint64_t d);
	void (*compute_set_stage_in_region_indirect)(M2vComputeEnc *enc, uint64_t ind_buf,
	                                             uint64_t ind_off);
	void (*compute_set_imageblock_width)(M2vComputeEnc *enc, uint64_t w, uint64_t h);
	void (*compute_dispatch_threadgroups)(M2vComputeEnc *enc, uint64_t gw, uint64_t gh, uint64_t gd,
	                                      uint64_t tw, uint64_t th, uint64_t td);
	void (*compute_dispatch_threadgroups_indirect)(M2vComputeEnc *enc, uint64_t ind_buf,
	                                               uint64_t ind_off, uint64_t tw, uint64_t th,
	                                               uint64_t td);
	void (*compute_dispatch_threads)(M2vComputeEnc *enc, uint64_t gw, uint64_t gh, uint64_t gd,
	                                 uint64_t tw, uint64_t th, uint64_t td);
	void (*compute_dispatch_threads_indirect)(M2vComputeEnc *enc, uint64_t ind_buf,
	                                          uint64_t ind_off);
	void (*compute_use_resources)(M2vComputeEnc *enc, const RgfxComputeResourceRef *resources,
	                              uint32_t count, uint64_t usage);
	void (*compute_use_heaps)(M2vComputeEnc *enc, const RgfxComputeHeapBinding *heaps,
	                          uint32_t count);
	void (*compute_memory_barrier_resources)(M2vComputeEnc *enc,
	                                         const RgfxComputeResourceRef *resources,
	                                         uint32_t count);
	void (*compute_memory_barrier_scope)(M2vComputeEnc *enc, uint64_t scope);
	void (*compute_update_fence)(M2vComputeEnc *enc, uint64_t fence);
	void (*compute_wait_for_fence)(M2vComputeEnc *enc, uint64_t fence);
	void (*compute_execute_commands_indirect)(M2vComputeEnc *enc, uint64_t icb, uint64_t ind_buf,
	                                          uint64_t ind_off);
	void (*compute_execute_commands_in_buffer)(M2vComputeEnc *enc, uint64_t icb, uint64_t loc,
	                                           uint64_t len);
	void (*compute_encode_start_if)(M2vComputeEnc *enc, uint64_t buf, uint64_t off, uint64_t cmp,
	                                uint32_t ref_val);
	void (*compute_encode_start_while)(M2vComputeEnc *enc, uint64_t buf, uint64_t off, uint64_t cmp,
	                                   uint32_t ref_val);
	void (*compute_encode_start_else)(M2vComputeEnc *enc);
	void (*compute_encode_start_do_while)(M2vComputeEnc *enc);
	void (*compute_compressed_texture_flush)(M2vComputeEnc *enc);

	/* Blit encoder ops */
	void (*blit_copy_buffer_to_buffer)(M2vBlitEnc *enc, uint64_t src_buf, uint64_t dst_buf,
	                                   uint64_t src_off, uint64_t dst_off, uint64_t size);
	void (*blit_copy_buffer_to_texture)(M2vBlitEnc *enc, uint64_t src_buf, uint64_t dst_tex,
	                                    uint64_t src_off, uint64_t src_bpr, uint64_t src_bpi,
	                                    uint64_t sw, uint64_t sh, uint64_t sd, uint64_t dst_slice,
	                                    uint64_t dst_level, uint64_t dx, uint64_t dy, uint64_t dz,
	                                    int32_t has_opts, uint64_t opts);
	void (*blit_copy_texture_to_buffer)(M2vBlitEnc *enc, uint64_t src_tex, uint64_t dst_buf,
	                                    uint64_t src_slice, uint64_t src_level, uint64_t sx,
	                                    uint64_t sy, uint64_t sz, uint64_t sw, uint64_t sh,
	                                    uint64_t sd, uint64_t dst_off, uint64_t dst_bpr,
	                                    uint64_t dst_bpi, int32_t has_opts, uint64_t opts);
	void (*blit_copy_texture_region)(M2vBlitEnc *enc, uint64_t src_tex, uint64_t dst_tex,
	                                 uint64_t src_slice, uint64_t src_level, uint64_t sx,
	                                 uint64_t sy, uint64_t sz, uint64_t sw, uint64_t sh,
	                                 uint64_t sd, uint64_t dst_slice, uint64_t dst_level,
	                                 uint64_t dx, uint64_t dy, uint64_t dz, int32_t has_opts,
	                                 uint64_t opts);
	void (*blit_copy_texture_slices)(M2vBlitEnc *enc, uint64_t src_tex, uint64_t dst_tex,
	                                 uint64_t src_slice, uint64_t src_level, uint64_t dst_slice,
	                                 uint64_t dst_level, uint64_t slice_count,
	                                 uint64_t level_count);
	void (*blit_copy_icb)(M2vBlitEnc *enc, uint64_t src_icb, uint64_t dst_icb, uint64_t loc,
	                      uint64_t len, uint64_t dst_idx);
	void (*blit_fill_buffer)(M2vBlitEnc *enc, uint64_t buf, uint64_t loc, uint64_t len,
	                         uint8_t val);
	void (*blit_fill_buffer_pattern4)(M2vBlitEnc *enc, uint64_t buf, uint64_t loc, uint64_t len,
	                                  uint32_t pattern);
	void (*blit_fill_texture)(M2vBlitEnc *enc, uint64_t tex, uint64_t level, uint64_t slice,
	                          uint64_t ox, uint64_t oy, uint64_t oz, uint64_t sw, uint64_t sh,
	                          uint64_t sd, const void *bytes, uint64_t length);
	void (*blit_fill_texture_color)(M2vBlitEnc *enc, uint64_t tex, uint64_t level, uint64_t slice,
	                                uint64_t ox, uint64_t oy, uint64_t oz, uint64_t sw, uint64_t sh,
	                                uint64_t sd, double r, double g, double b, double a,
	                                uint64_t pixel_format);
	void (*blit_generate_mipmaps)(M2vBlitEnc *enc, uint64_t tex);
	void (*blit_invalidate_compressed_texture)(M2vBlitEnc *enc, uint64_t tex, int32_t has_slice,
	                                           uint64_t slice, uint64_t level);
	void (*blit_optimize_for_cpu)(M2vBlitEnc *enc, uint64_t tex, int32_t has_slice, uint64_t slice,
	                              uint64_t level);
	void (*blit_optimize_for_gpu)(M2vBlitEnc *enc, uint64_t tex, int32_t has_slice, uint64_t slice,
	                              uint64_t level);
	void (*blit_optimize_icb)(M2vBlitEnc *enc, uint64_t icb, uint64_t loc, uint64_t len);
	void (*blit_reset_icb)(M2vBlitEnc *enc, uint64_t icb, uint64_t loc, uint64_t len);
	void (*blit_synchronize_resource)(M2vBlitEnc *enc, uint64_t resource);
	void (*blit_synchronize_texture)(M2vBlitEnc *enc, uint64_t tex, uint64_t slice, uint64_t level);
	void (*blit_update_fence)(M2vBlitEnc *enc, uint64_t fence);
	void (*blit_wait_for_fence)(M2vBlitEnc *enc, uint64_t fence);

	void (*render_vertex_draws)(M2vRenderEnc *enc, const M2vVertexDraw *draws, size_t count);

	void (*render_set_fragment_bytes)(M2vRenderEnc *enc, const void *bytes, uint64_t length,
	                                  uint64_t index);
	void (*render_set_object_bytes)(M2vRenderEnc *enc, const void *bytes, uint64_t length,
	                                uint64_t index);
	void (*render_set_mesh_bytes)(M2vRenderEnc *enc, const void *bytes, uint64_t length,
	                              uint64_t index);
	void (*compute_set_bytes)(M2vComputeEnc *enc, const void *bytes, uint64_t length,
	                          uint64_t index);
	void (*compute_set_bytes_stride)(M2vComputeEnc *enc, const void *bytes, uint64_t length,
	                                 uint64_t stride, uint64_t index);
} M2vApi;

/* Render stage tags for render_set_{buffers,textures,samplers,samplers_lod}. */
enum M2vRenderStage {
	M2V_STAGE_VERTEX = 0,
	M2V_STAGE_FRAGMENT = 1,
	M2V_STAGE_TILE = 2,
	M2V_STAGE_OBJECT = 3,
	M2V_STAGE_MESH = 4,
};

const M2vApi *m2v_get_api(void);

#ifdef __cplusplus
}
#endif

#endif /* M2V_UNIX_FFI_H_ */
