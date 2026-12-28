//! The rt platform's render encoders ([`RtRenderEncoder`]): rt's, one rendering of the pass its
//! descriptor keeps (`super::descriptor`), begun as the encoder is made, into which each draw
//! records at once: a dynamic rendering, or, on a device without the attachment feedback loop, a
//! render pass object's.
//!
//! - **Each command is rt's call.** A list (`set*Buffers:offsets:withRange:`,
//!   `set*Textures:withRange:`, `set*SamplerStates:withRange:` and its form with LOD clamps) is one
//!   call per entry, in its order; the shorter draw forms are the longest one with one instance and
//!   bases of 0.
//! - **A run of vertex draws** ([`RtRenderEncoder::direct_vertex_draws`]: a vertex buffer's bind,
//!   then a draw of primitives, for each) is rt's calls in their order, folding constant-stride
//!   runs via `draw_primitives_with_offsets` and noting each buffer's copy as it binds
//!   (`super::copied`); where the encoder ended or has no pipeline state set, the commands go one
//!   at a time.
//! - **A pipeline state's sampler lease is kept by its command buffer** until the command buffer
//!   completes ([`Kept`]), as the compute encoder's are (`super::compute`).
//! - **Indirect draws** of primitives, indexed primitives and patches are rt's: the GPU reads the
//!   draw's arguments (`MTLDrawPrimitivesIndirectArguments`,
//!   `MTLDrawIndexedPrimitivesIndirectArguments`, `MTLDrawPatchIndirectArguments`) from the
//!   buffer at the offset as the draw runs, so arguments of no vertices, indices or patches draw
//!   nothing, and rt's command buffer keeps the buffer until it retires. An offset not a multiple
//!   of 4 is Metal's refusal (`Refusal::IndirectOffset`, whose basis is Metal's documented rule),
//!   counted as Metal's; one without the arguments' 16 or 20 bytes after it in the buffer is rt's
//!   refusal on a rule of its own (`Refusal::IndirectArgumentsPastEnd`), counted
//!   (`rt-refused-ours`).
//! - **Patch draws** (`drawPatches:...`) and **indexed patch draws** (`drawIndexedPatches:...`),
//!   each direct and indirect, are rt's, through a state whose vertex function is
//!   post-tessellation, with the encoder's tessellation factor buffer: each patch reads its
//!   factors at its position, and, through a patch index buffer, takes its `[[patch_id]]` from the
//!   `uint` at its position there (the position itself without one). An indexed patch draw's
//!   control point `j` of that patch is the vertex the index at `patch_id * N + j` of its
//!   control-point index buffer names, `N` the function's control points per patch, each index
//!   of the state's control-point index type. Metal's refusals, each drawing nothing, counted
//!   (`rt-refused-metal`): a patch index buffer offset that is not a multiple of 4
//!   (`Refusal::PatchIndexBufferOffset`), a control-point index buffer offset that is not a
//!   multiple of the index size (`Refusal::ControlPointIndexBufferOffset`), a patch draw through
//!   a state whose control-point index type is not `None` (`Refusal::PatchDrawWithIndexType`),
//!   and an indexed patch draw through one whose type is `None`
//!   (`Refusal::IndexedPatchDrawWithoutIndexType`).
//! - **Attribute strides** (`setVertexBufferOffset:attributeStride:atIndex:`,
//!   `setVertexBuffers:offsets:attributeStrides:withRange:`) are rt's stride-taking binds, which
//!   keep the stride with the binding: a layout of `MTLBufferLayoutStrideDynamic` at the slot
//!   draws at it, and a layout of a stride of its own at its own, as Metal draws. A plain bind of
//!   the slot binds a stride of 0 for such a layout, as an M3 Max reads it (metal2vulkan's case
//!   `vertex-stride-plain-binds`). A fixed-function draw at a stride Vulkan's vertex input does
//!   not fetch at (past the device's `maxVertexInputBindingStride`, not a multiple of an
//!   attribute's component size, or other than 0 below where an attribute ends) is rt's gap
//!   (`DrawKind::VertexStride`), where Metal draws it.
//! - **Executions of an indirect command buffer** (`executeCommandsInBuffer:withRange:`, and
//!   `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:` of a range the GPU reads from
//!   the buffer as the execution runs) are rt's (`super::icb`): each command draws with the
//!   encoder's pipeline state and render states. Triangle commands may inherit its buffers or
//!   bind their own. The command buffer retains the records and range buffer until retirement. Without
//!   a pipeline state set it is Metal's refusal, as a draw is; rt refuses a range past the
//!   buffer's commands and a range buffer's offset that is not a multiple of 4 or without 8
//!   bytes after it (`Refusal::CommandRange`), counted (`rt-refused-metal`), and a state made
//!   without `supportIndirectCommandBuffers` or one whose commands carry more buffer slots than
//!   rt's push range holds or the device's tokens take (`Gap::IndirectCommandBuffers`, the
//!   module `super::icb`'s "The commands' slots"), counted (`rt-refused-gap`), each drawing
//!   nothing. The first line of each kind of rt's refusals of an execution names the buffer's
//!   bind counts and the device's tokens (`super::icb::ExecutionDetail`).
//! - **`useResources:`** in each form is rt's `use_resource` of each resource it names but nil, as
//!   the compute encoder's is (`super::compute`): the command buffer keeps the resource until it
//!   retires, and rt records nothing. A tiled texture the platform takes itself that it names is
//!   a use of it (`super::tiled`).
//!   Of usage 0 it declares nothing, and is no refusal, as the compute encoder's (its docs, "No
//!   usage").
//!   After a usage that writes a texture made for shader writes with no storage element, each
//!   draw of the encoder whose vertex or fragment function may reach a texture beyond its slots
//!   (an argument buffer's `access::write` or `access::read_write` texture, a resource ID) is rt's
//!   refusal (`Gap::StorageElement`), encoding nothing, counted (`rt-refused-gap`), as the
//!   compute encoder's dispatch is: Metal writes such a texture there, and Vulkan would drop the
//!   writes.
//! - **`useHeaps:`** in each form is rt's `use_heap` of each heap it names but nil, as the compute
//!   encoder's is (`super::compute`): the command buffer keeps the heap's block until it retires,
//!   and rt records nothing and reads no stages (rt's pass orders every earlier command before it
//!   and itself before every later one, and every resource is resident). On a device whose Shared
//!   memory type is not host-coherent, rt flushes the Shared memory of every heap a command buffer
//!   uses before its submission, and flushes then invalidates it before the host can see the
//!   command buffer's progress (rt's README, "Shared memory's coherence"), so the host's writes to
//!   the heap's resources reach a draw that reaches them only through an argument buffer or a
//!   resource ID, and the draw's writes reach the host: rt flushes only what the consumer
//!   declares. On a device whose Shared type is host-coherent rt makes neither call.
//! - **Nothing to record**: the store action options (the one option is custom sample positions,
//!   which rt's pass keeps none of: `super::descriptor`); the object, mesh and tile functions'
//!   buffers, textures, samplers and threadgroup memory, and the tile threadgroup memory length
//!   (rt makes no state with such functions); and, each at Metal's default, a resolve texture of
//!   nil, a line width of 1, primitive restart enabled, the viewport transform enabled, one vertex
//!   amplification view and a tessellation factor scale of 1.
//! - **The visibility result mode** is rt's: `Boolean` and `Counting` count the encoder's later
//!   draws, to the next mode set, and rt's pass writes the count at the mode's offset of its
//!   visibility result buffer as it ends; `Disabled`, at any offset, ends the count. Metal's
//!   refusals, each encoding nothing, counted (`rt-refused-metal`): such a mode in a pass without
//!   a visibility result buffer, at an offset that is not a multiple of 8 or whose 8 bytes run
//!   past the buffer, or at an offset the encoder took before. A command that ends the pass's
//!   rendering while a count runs (rt's docs list them) splits the count, which rt sums into the
//!   mode's word (rt's `Metrics::visibility_queries_split` and `visibility_results_summed`). A
//!   pass whose `visibilityResultType` is `Accumulate` adds each `Counting` result into the
//!   word's low 32 bits, its high 32 bits kept, and ORs each `Boolean` one into the word, as
//!   Metal on an Apple M3 Max does; Metal on a Radeon Pro 5300M and a UHD Graphics 630 writes it
//!   in place of the word, as a `Reset` pass does (rt's docs, measured there;
//!   docs/accuracy-ledger.md).
//! - **The alpha test's reference** (`setAlphaTestReferenceValue:`) is rt's, which a state of
//!   rt's private alpha test reads at its draws. No state of the platform's has that test
//!   (`super::render_pipeline`'s private state has none), so no draw reads the reference.
//! - **Unbuilt** ([`Unbuilt::RenderCommand`]), each encoding nothing, counted: mesh draws, tile
//!   dispatches, a resolve texture, and the private settings of other than Metal's default rt has
//!   none of (a point size, the provoking vertex, primitive restart disabled, the viewport
//!   transform disabled, vertex amplification, and an attachment marked cleared). So is a line
//!   width other than 1, which is set nowhere, so the encoder's later lines draw 1 pixel wide: rt
//!   keeps such a width but refuses each draw of lines under it (`Gap::Draw` of `LineWidth`),
//!   which would draw them not at all. `tileWidth` and `tileHeight` answer 0, counted under
//!   [`Unbuilt::RenderPass`]: rt's pass has no tiles. A tessellation factor scale other than 1
//!   is counted under [`Unbuilt::TessellationFactorScale`]: rt has no call of it, and the
//!   encoder's later patch draws read their factors unscaled.
//! - **Metal's refusals**, each encoding nothing, counted (`rt-refused-metal`): a draw with no
//!   pipeline state set, or with nil set since; a value no Metal enumeration has (a primitive,
//!   index or fill type, a cull mode, a winding, a depth clip mode, a store action, a visibility
//!   result mode, a resource usage with a bit past sample); an index, a count or a base past rt's
//!   32 bits, and a range of commands past them; a list of another length than its range; and a
//!   command after `endEncoding`.
//!
//! A command rt refuses encodes nothing, counted under the refusal's kind; in a list, the entries
//! before the refused one are bound. The first line of each kind of rt's refusals of a draw of
//! primitives or patches, and of an unbuilt one, names the vertex and fragment functions of the
//! pipeline state set (`super::unbuilt::naming_functions`). The first line of each of rt's draw
//! gaps names the draw's primitive type and the state's rasterization fields; a state of other
//! formats than its pass's (`Draw-AttachmentFormats`), the state's colour, depth and stencil
//! formats and raster sample count beside the pass's attachments' formats and sample counts; and a
//! viewport rt refused where it is set (`Draw-Viewport`), its six values ([`DrawDetail`]). A draw
//! rt refuses under a viewport depth range past `[0, 1]` (`Draw-Viewport` too, refused at the
//! draw where its pass has a depth attachment or its fragment function may read `[[position]]`'s
//! z or w) is named as a draw.

use metal2vulkan::metal::{
    CullMode, DepthClipMode, IndexType, PrimitiveType, TriangleFillMode, Winding,
};
use metal2vulkan_runtime as rt;

use crate::core::platform::blit::ResourceRef;
use crate::core::platform::render::VertexDraw;
use crate::core::platform::types::{MtlScissorRect, MtlViewport, NsRange};
use crate::core::platform::{Handle, ObjId};

use super::blit::{Stop, report};
use super::command::Kept;
use super::compute::{declared, resource_usage, slot_range, small};
use super::diag::{self, Bound, Point, Target, Use};
use super::render_pipeline::{Formats, Raster, RtRenderPipeline};
use super::texture::RtTexture;
use super::unbuilt::{Named, Unbuilt, naming_functions, refuse};
use super::{RtBuffer, RtObj, RtPlatform};

/// A count, a base or an index past rt's 32 bits.
const WIDE: Stop = Stop::Metal("a count, a base or an index past 32 bits");

/// `id<MTLRenderCommandEncoder>` on metal2vulkan-runtime, stored directly by value with zero locks.
pub struct RtRenderEncoder {
    /// rt's encoder and what the encoder set.
    open: Open,
    /// What its command buffer keeps until it completes.
    kept: Kept,
    /// Its pass's targets, for the boot diagnostics (`diag::attachment_read`,
    /// `diag::fetched_attachment`) and the first line of rt's refusals of a draw of a state of
    /// other formats ([`FormatsDetail`]).
    targets: Vec<Target>,
    /// Its pass's `defaultRasterSampleCount`, the samples of a pass with no attachment, for that
    /// line.
    default_samples: u32,
}

/// An encoder's rt encoder, until `endEncoding` ends it, and its pipeline state.
struct Open {
    /// rt's encoder.
    rt: Option<rt::RenderCommandEncoder>,
    /// The pipeline state set last: none before one is set, or once nil is.
    pipeline: Option<ObjId>,
    /// What the boot diagnostics read of a draw rt refuses (`diag::attachment_read`).
    seen: Seen,
    #[cfg(test)]
    refused: u32,
}

/// What an encoder set that the boot diagnostics read of a refused draw: the textures bound, the
/// pipeline state, and whether the depth stencil state writes depth.
#[derive(Default)]
struct Seen {
    bound: Bound,
    state: Option<RtObj<RtRenderPipeline>>,
    depth_write: bool,
}

#[inline]
fn bound_for(
    kept: &Kept,
    targets: &[Target],
    seen: &mut Seen,
    stage: usize,
    slot: u32,
    texture: Option<&RtObj<RtTexture>>,
) {
    let made = texture.map(|t| t.made());
    seen.bound.set(stage, slot, made, targets);
    if let Some(t) = texture {
        kept.used(t, Use::DrawSlot);
    }
}

impl RtRenderEncoder {
    /// Direct unboxed encoder with zero per-op locks or `EncoderNames` allocation.
    #[inline]
    pub fn new_direct(
        encoder: rt::RenderCommandEncoder,
        kept: Kept,
        targets: Vec<Target>,
        default_samples: u32,
    ) -> RtRenderEncoder {
        RtRenderEncoder {
            open: Open {
                rt: Some(encoder),
                pipeline: None,
                seen: Seen::default(),
                #[cfg(test)]
                refused: 0,
            },
            kept,
            targets,
            default_samples,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn take_refused(&mut self) -> u32 {
        std::mem::take(&mut self.open.refused)
    }

    /// 0, counted ([`Unbuilt::RenderPass`]): rt's pass has no tiles.
    pub fn tile_height(&self) -> u64 {
        refuse(Unbuilt::RenderPass, "tileHeight");
        0
    }

    /// 0, counted ([`Unbuilt::RenderPass`]): rt's pass has no tiles.
    pub fn tile_width(&self) -> u64 {
        refuse(Unbuilt::RenderPass, "tileWidth");
        0
    }

    #[cold]
    fn report_direct_stop(
        &mut self,
        sel: &'static str,
        stop: Stop,
        draw: bool,
        primitive: Option<u64>,
        viewports: Option<Viewports<'_>>,
        icb_detail: Option<super::icb::ExecutionDetail>,
    ) {
        #[cfg(test)]
        {
            self.open.refused += 1;
        }
        let functions = {
            let functions = refusal_functions_of(
                &self.targets,
                self.default_samples,
                &self.open.seen,
                sel,
                &stop,
                draw,
                primitive,
                viewports,
            );
            if let (Stop::Rt(error), Some(what)) = (&stop, icb_detail)
                && matches!(
                    error,
                    rt::Error::Unsupported(rt::Gap::IndirectCommandBuffers { .. })
                )
            {
                super::unbuilt::refusal_detail(sel, error, Some(&what));
            }
            functions
        };
        naming_functions(functions, || report(sel, stop));
    }

    #[inline]
    fn run_direct(
        &mut self,
        sel: &'static str,
        f: impl FnOnce(
            &mut rt::RenderCommandEncoder,
            &mut Option<ObjId>,
            &mut Seen,
            &Kept,
            &[Target],
        ) -> Result<(), Stop>,
    ) {
        let res = match self.open.rt.as_mut() {
            Some(e) => f(
                e,
                &mut self.open.pipeline,
                &mut self.open.seen,
                &self.kept,
                &self.targets,
            ),
            None => Err(Stop::Metal("a command after endEncoding")),
        };
        if let Err(stop) = res {
            self.report_direct_stop(sel, stop, false, None, None, None);
        }
    }

    // Keep the draw arguments in the caller. An out-of-line closure
    // otherwise passes pointers to temporary copies on every draw.
    #[inline(always)]
    fn run_direct_draw(
        &mut self,
        sel: &'static str,
        primitive: Option<u64>,
        f: impl FnOnce(&mut rt::RenderCommandEncoder, Option<ObjId>) -> Result<(), Stop>,
    ) {
        let res = match self.open.rt.as_mut() {
            Some(e) => f(e, self.open.pipeline),
            None => Err(Stop::Metal("a command after endEncoding")),
        };
        if let Err(stop) = res {
            self.report_direct_stop(sel, stop, true, primitive, None, None);
        }
    }

    /// Ends encoding directly via `&mut self`.
    #[inline]
    pub fn direct_end_encoding(&mut self) {
        if let Some(e) = self.open.rt.take() {
            e.end_encoding();
            self.open.pipeline = None;
            self.open.seen = Seen::default();
        }
    }

    /// Direct `barrierAfterQueueStages:beforeStages:`.
    #[inline]
    pub fn direct_barrier_after_queue_stages(&mut self) {
        const SEL: &str = "barrierAfterQueueStages:beforeStages:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.barrier_after_queue_stages();
            Ok(())
        });
    }

    /// Direct `setRenderPipelineState:`.
    #[inline]
    pub fn direct_set_pipeline(&mut self, pipeline_state: Option<&RtObj<RtRenderPipeline>>) {
        const SEL: &str = "setRenderPipelineState:";
        self.run_direct(SEL, |e, pipeline, seen, kept, _| {
            let Some(state) = pipeline_state else {
                *pipeline = None;
                seen.state = None;
                return Ok(());
            };
            e.set_render_pipeline_state(state.rt())?;
            let id = state.id();
            if *pipeline != Some(id) {
                if let Some(lease) = state.lease() {
                    kept.keep_lease(lease);
                }
                *pipeline = Some(id);
                seen.state = Some(state.clone_ref());
            }
            Ok(())
        });
    }

    /// Direct `setVertexBuffer:offset:atIndex:`.
    #[inline]
    pub fn direct_set_vertex_buffer(
        &mut self,
        buffer: Option<&RtObj<RtBuffer>>,
        offset: u64,
        index: u64,
    ) {
        const SEL: &str = "setVertexBuffer:offset:atIndex:";
        if let Some(b) = buffer
            && b.copied().is_some()
        {
            self.kept.copies().buffer(b);
        }
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_vertex_buffer(buffer.map(|b| b.rt()), offset, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setFragmentBuffer:offset:atIndex:`.
    #[inline]
    pub fn direct_set_fragment_buffer(
        &mut self,
        buffer: Option<&RtObj<RtBuffer>>,
        offset: u64,
        index: u64,
    ) {
        const SEL: &str = "setFragmentBuffer:offset:atIndex:";
        if let Some(b) = buffer
            && b.copied().is_some()
        {
            self.kept.copies().buffer(b);
        }
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_fragment_buffer(buffer.map(|b| b.rt()), offset, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setFragmentBytes:length:atIndex:` into rt's inline constant ring.
    #[inline]
    pub fn direct_set_fragment_bytes(&mut self, bytes: &[u8], index: u64) {
        const SEL: &str = "setFragmentBytes:length:atIndex:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_fragment_bytes(bytes, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setObjectBytes:length:atIndex:` into rt's inline constant ring.
    #[inline]
    pub fn direct_set_object_bytes(&mut self, bytes: &[u8], index: u64) {
        const SEL: &str = "setObjectBytes:length:atIndex:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_object_bytes(bytes, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setMeshBytes:length:atIndex:` into rt's inline constant ring.
    #[inline]
    pub fn direct_set_mesh_bytes(&mut self, bytes: &[u8], index: u64) {
        const SEL: &str = "setMeshBytes:length:atIndex:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_mesh_bytes(bytes, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setFragmentTexture:atIndex:`.
    #[inline]
    pub fn direct_set_fragment_texture(
        &mut self,
        texture: Option<&RtObj<RtTexture>>,
        index: u64,
    ) {
        const SEL: &str = "setFragmentTexture:atIndex:";
        self.run_direct(SEL, |e, _, seen, kept, targets| {
            let idx = small(index)?;
            e.set_fragment_texture(texture.map(|t| t.rt()), idx)?;
            bound_for(kept, targets, seen, 1, idx, texture);
            Ok(())
        });
    }

    /// Direct `setViewport:`.
    #[inline]
    pub fn direct_set_viewport(&mut self, v: MtlViewport) {
        const SEL: &str = "setViewport:";
        let res = match self.open.rt.as_mut() {
            Some(e) => e.set_viewport(viewport(v)).map_err(Stop::from),
            None => Err(Stop::Metal("a command after endEncoding")),
        };
        if let Err(stop) = res {
            self.report_direct_stop(SEL, stop, false, None, Some(Viewports::One(v)), None);
        }
    }

    /// Direct `setViewports:count:` using stack storage for up to 16 viewports.
    #[inline]
    pub fn direct_set_viewports(&mut self, viewports: &[MtlViewport]) {
        const SEL: &str = "setViewports:count:";
        let res = match self.open.rt.as_mut() {
            Some(e) => {
                if viewports.len() <= NAMED_VIEWPORTS {
                    let mut stack = [rt::Viewport {
                        origin_x: 0.0,
                        origin_y: 0.0,
                        width: 0.0,
                        height: 0.0,
                        znear: 0.0,
                        zfar: 0.0,
                    }; NAMED_VIEWPORTS];
                    for (dst, &src) in stack.iter_mut().zip(viewports) {
                        *dst = viewport(src);
                    }
                    e.set_viewports(&stack[..viewports.len()]).map_err(Stop::from)
                } else {
                    let all: Vec<rt::Viewport> = viewports.iter().copied().map(viewport).collect();
                    e.set_viewports(&all).map_err(Stop::from)
                }
            }
            None => Err(Stop::Metal("a command after endEncoding")),
        };
        if let Err(stop) = res {
            self.report_direct_stop(
                SEL,
                stop,
                false,
                None,
                Some(Viewports::Many(viewports)),
                None,
            );
        }
    }

    /// Direct `setScissorRect:`.
    #[inline]
    pub fn direct_set_scissor_rect(&mut self, rect: MtlScissorRect) {
        const SEL: &str = "setScissorRect:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_scissor_rect(scissor(rect));
            Ok(())
        });
    }

    /// Direct `setScissorRects:count:` using stack storage for up to 16 scissor rects.
    #[inline]
    pub fn direct_set_scissor_rects(&mut self, scissor_rects: &[MtlScissorRect]) {
        const SEL: &str = "setScissorRects:count:";
        self.run_direct(SEL, |e, _, _, _, _| {
            if scissor_rects.len() <= NAMED_VIEWPORTS {
                let mut stack = [rt::ScissorRect {
                    x: 0,
                    y: 0,
                    width: 0,
                    height: 0,
                }; NAMED_VIEWPORTS];
                for (dst, &src) in stack.iter_mut().zip(scissor_rects) {
                    *dst = scissor(src);
                }
                e.set_scissor_rects(&stack[..scissor_rects.len()])?;
            } else {
                let rects: Vec<rt::ScissorRect> =
                    scissor_rects.iter().copied().map(scissor).collect();
                e.set_scissor_rects(&rects)?;
            }
            Ok(())
        });
    }

    /// Direct batched vertex bind + draw run via `&mut self` with zero locks, folding
    /// constant-stride runs via `draw_primitives_with_offsets`.
    #[inline]
    pub fn direct_vertex_draws(&mut self, draws: &[VertexDraw<'_, RtPlatform>]) {
        if draws.is_empty() {
            return;
        }
        let track_copies = super::copied::live_count() != 0;
        let (Some(encoder), Some(_)) = (self.open.rt.as_mut(), self.open.pipeline) else {
            for draw in draws {
                self.direct_set_vertex_buffer(draw.buffer, draw.offset, draw.index);
                self.direct_draw_primitives(
                    draw.primitive_type,
                    draw.vertex_start,
                    draw.vertex_count,
                );
            }
            return;
        };
        let mut sequence = encoder.vertex_draws();
        let used = self.kept.copies();
        let mut last = None;
        let mut buffer = None;
        let mut fallback_from: Option<(usize, Result<(), Stop>, Option<(u64, Stop)>)> = None;
        for (i, draw) in draws.iter().enumerate() {
            let key = draw.buffer.map(std::ptr::from_ref);
            if key != last {
                last = key;
                buffer = draw.buffer.map(|b| b.rt());
                if track_copies && let Some(b) = draw.buffer {
                    used.buffer(b);
                }
            }
            let bound = small(draw.index).and_then(|index| {
                sequence
                    .set_vertex_buffer(buffer, draw.offset, index)
                    .map_err(Stop::from)
            });
            if let Err(stop) = bound {
                fallback_from = Some((i, Err(stop), None));
                break;
            }
            let result =
                primitive_args(draw.primitive_type, draw.vertex_start, draw.vertex_count)
                    .and_then(|(ty, start, count)| {
                        if i == 0
                            && let Some((slot, stride, len)) = offset_run(draws)
                        {
                            return sequence
                                .draw_primitives_with_offsets(ty, start, count, slot, stride, len)
                                .map_err(Stop::from);
                        }
                        sequence
                            .draw_primitives(ty, start, count)
                            .map(|()| false)
                            .map_err(Stop::from)
                    });
            match result {
                Ok(true) => return,
                Ok(false) => {}
                Err(stop) => {
                    fallback_from = Some((i, Ok(()), Some((draw.primitive_type, stop))));
                    break;
                }
            }
        }
        if let Some((i, bind_err, draw_err)) = fallback_from {
            let draw = &draws[i];
            if let Err(stop) = bind_err {
                #[cfg(test)]
                {
                    self.open.refused += 1;
                }
                report("setVertexBuffer:offset:atIndex:", stop);
                self.direct_draw_primitives(
                    draw.primitive_type,
                    draw.vertex_start,
                    draw.vertex_count,
                );
            } else if let Some((prim, stop)) = draw_err {
                self.report_direct_stop(
                    "drawPrimitives:vertexStart:vertexCount:",
                    stop,
                    true,
                    Some(prim),
                    None,
                    None,
                );
            }
            for rest in &draws[i + 1..] {
                self.direct_set_vertex_buffer(rest.buffer, rest.offset, rest.index);
                self.direct_draw_primitives(
                    rest.primitive_type,
                    rest.vertex_start,
                    rest.vertex_count,
                );
            }
        }
    }

    /// Direct `drawPrimitives:vertexStart:vertexCount:`.
    #[inline]
    pub fn direct_draw_primitives(&mut self, prim_type: u64, vstart: u64, vcount: u64) {
        const SEL: &str = "drawPrimitives:vertexStart:vertexCount:";
        self.run_direct_draw(SEL, Some(prim_type), |e, pipeline| {
            set(pipeline)?;
            let (ty, start, count) = primitive_args(prim_type, vstart, vcount)?;
            e.draw_primitives(ty, start, count, 1, 0)?;
            Ok(())
        });
    }

    /// Direct `drawPrimitives:vertexStart:vertexCount:instanceCount:`.
    #[inline]
    pub fn direct_draw_primitives_instances(
        &mut self,
        prim_type: u64,
        vstart: u64,
        vcount: u64,
        instances: u64,
    ) {
        const SEL: &str = "drawPrimitives:vertexStart:vertexCount:instanceCount:";
        self.run_direct_draw(SEL, Some(prim_type), |e, pipeline| {
            set(pipeline)?;
            let (start, count) = (small(vstart)?, small(vcount)?);
            let inst = small(instances)?;
            e.draw_primitives(primitive(prim_type)?, start, count, inst, 0)?;
            Ok(())
        });
    }

    /// Direct `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:`.
    #[inline]
    pub fn direct_draw_primitives_base(
        &mut self,
        prim_type: u64,
        vstart: u64,
        vcount: u64,
        instances: u64,
        base_inst: u64,
    ) {
        const SEL: &str = "drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:";
        self.run_direct_draw(SEL, Some(prim_type), |e, pipeline| {
            set(pipeline)?;
            let (start, count) = (small(vstart)?, small(vcount)?);
            let (inst, base) = (small(instances)?, small(base_inst)?);
            e.draw_primitives(primitive(prim_type)?, start, count, inst, base)?;
            Ok(())
        });
    }

    /// Direct `drawPrimitives:indirectBuffer:indirectBufferOffset:`.
    #[inline]
    pub fn direct_draw_primitives_indirect(
        &mut self,
        prim_type: u64,
        indirect_buffer: &RtObj<RtBuffer>,
        indirect_buffer_offset: u64,
    ) {
        const SEL: &str = "drawPrimitives:indirectBuffer:indirectBufferOffset:";
        if super::copied::live_count() != 0 {
            self.kept.copies().buffer_read(indirect_buffer);
        }
        self.run_direct_draw(SEL, Some(prim_type), |e, pipeline| {
            set(pipeline)?;
            e.draw_primitives_indirect(
                primitive(prim_type)?,
                indirect_buffer.rt(),
                indirect_buffer_offset,
            )?;
            Ok(())
        });
    }

    /// Direct `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:`.
    #[inline]
    pub fn direct_draw_indexed_primitives(
        &mut self,
        prim_type: u64,
        icount: u64,
        itype: u64,
        index_buffer: &RtObj<RtBuffer>,
        ioffset: u64,
    ) {
        const SEL: &str =
            "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:";
        if super::copied::live_count() != 0 {
            self.kept.copies().buffer_read(index_buffer);
        }
        self.run_direct_draw(SEL, Some(prim_type), |e, pipeline| {
            set(pipeline)?;
            let idx = indices(index_buffer, ioffset, itype)?;
            let (kind, count) = (primitive(prim_type)?, small(icount)?);
            e.draw_indexed_primitives(kind, count, idx, 1, 0, 0)?;
            Ok(())
        });
    }

    /// Direct `drawIndexedPrimitives:...:instanceCount:`.
    #[inline]
    pub fn direct_draw_indexed_primitives_instances(
        &mut self,
        prim_type: u64,
        icount: u64,
        itype: u64,
        index_buffer: &RtObj<RtBuffer>,
        ioffset: u64,
        instances: u64,
    ) {
        const SEL: &str = "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:";
        if super::copied::live_count() != 0 {
            self.kept.copies().buffer_read(index_buffer);
        }
        self.run_direct_draw(SEL, Some(prim_type), |e, pipeline| {
            set(pipeline)?;
            let idx = indices(index_buffer, ioffset, itype)?;
            let (kind, count) = (primitive(prim_type)?, small(icount)?);
            let inst = small(instances)?;
            e.draw_indexed_primitives(kind, count, idx, inst, 0, 0)?;
            Ok(())
        });
    }

    /// Direct `drawIndexedPrimitives:...:baseVertex:baseInstance:`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn direct_draw_indexed_primitives_base(
        &mut self,
        prim_type: u64,
        icount: u64,
        itype: u64,
        index_buffer: &RtObj<RtBuffer>,
        ioffset: u64,
        instances: u64,
        base_vertex: i64,
        base_inst: u64,
    ) {
        const SEL: &str = "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:";
        if super::copied::live_count() != 0 {
            self.kept.copies().buffer_read(index_buffer);
        }
        self.run_direct_draw(SEL, Some(prim_type), |e, pipeline| {
            set(pipeline)?;
            let idx = indices(index_buffer, ioffset, itype)?;
            let (kind, count) = (primitive(prim_type)?, small(icount)?);
            let inst = small(instances)?;
            let bv = i32::try_from(base_vertex).map_err(|_| WIDE)?;
            let bi = small(base_inst)?;
            e.draw_indexed_primitives(kind, count, idx, inst, bv, bi)?;
            Ok(())
        });
    }

    /// Direct `drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:`.
    #[inline]
    pub fn direct_draw_indexed_primitives_indirect(
        &mut self,
        prim_type: u64,
        itype: u64,
        index_buffer: &RtObj<RtBuffer>,
        ioffset: u64,
        indirect_buffer: &RtObj<RtBuffer>,
        ind_offset: u64,
    ) {
        const SEL: &str = "drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:";
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            used.buffer_read(index_buffer);
            used.buffer_read(indirect_buffer);
        }
        self.run_direct_draw(SEL, Some(prim_type), |e, pipeline| {
            set(pipeline)?;
            let idx = indices(index_buffer, ioffset, itype)?;
            let kind = primitive(prim_type)?;
            e.draw_indexed_primitives_indirect(kind, idx, indirect_buffer.rt(), ind_offset)?;
            Ok(())
        });
    }

    /// Direct `drawPatches:...`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn direct_draw_patches(
        &mut self,
        cp_count: u64,
        pstart: u64,
        pcount: u64,
        patch_index_buffer: Option<&RtObj<RtBuffer>>,
        pidx_off: u64,
        instances: u64,
        base_inst: u64,
    ) {
        const SEL: &str = "drawPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:instanceCount:baseInstance:";
        if super::copied::live_count() != 0
            && let Some(b) = patch_index_buffer
        {
            self.kept.copies().buffer_read(b);
        }
        self.run_direct_draw(SEL, None, |e, pipeline| {
            set(pipeline)?;
            let points = small(cp_count)?;
            let (start, count) = (small(pstart)?, small(pcount)?);
            let patch_indices = patch_index_buffer.map(|b| (b.rt(), pidx_off));
            let (inst, base) = (small(instances)?, small(base_inst)?);
            e.draw_patches(points, start, count, patch_indices, inst, base)?;
            Ok(())
        });
    }

    /// Direct `drawPatches:patchIndexBuffer:patchIndexBufferOffset:indirectBuffer:indirectBufferOffset:`.
    #[inline]
    pub fn direct_draw_patches_indirect(
        &mut self,
        cp_count: u64,
        patch_index_buffer: Option<&RtObj<RtBuffer>>,
        pidx_off: u64,
        indirect_buffer: &RtObj<RtBuffer>,
        ind_off: u64,
    ) {
        const SEL: &str = "drawPatches:patchIndexBuffer:patchIndexBufferOffset:indirectBuffer:indirectBufferOffset:";
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            if let Some(b) = patch_index_buffer {
                used.buffer_read(b);
            }
            used.buffer_read(indirect_buffer);
        }
        self.run_direct_draw(SEL, None, |e, pipeline| {
            set(pipeline)?;
            let points = small(cp_count)?;
            let patch_indices = patch_index_buffer.map(|b| (b.rt(), pidx_off));
            e.draw_patches_indirect(points, patch_indices, indirect_buffer.rt(), ind_off)?;
            Ok(())
        });
    }

    /// Direct `drawIndexedPatches:...`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn direct_draw_indexed_patches(
        &mut self,
        cp_count: u64,
        pstart: u64,
        pcount: u64,
        patch_index_buffer: Option<&RtObj<RtBuffer>>,
        pidx_off: u64,
        control_point_index_buffer: &RtObj<RtBuffer>,
        cpidx_off: u64,
        instances: u64,
        base_inst: u64,
    ) {
        const SEL: &str = "drawIndexedPatches:patchStart:patchCount:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:instanceCount:baseInstance:";
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            if let Some(b) = patch_index_buffer {
                used.buffer_read(b);
            }
            used.buffer_read(control_point_index_buffer);
        }
        self.run_direct_draw(SEL, None, |e, pipeline| {
            set(pipeline)?;
            let points = small(cp_count)?;
            let (start, count) = (small(pstart)?, small(pcount)?);
            let idx = rt::PatchIndexBuffers {
                patches: patch_index_buffer.map(|b| (b.rt(), pidx_off)),
                control_points: (control_point_index_buffer.rt(), cpidx_off),
            };
            let (inst, base) = (small(instances)?, small(base_inst)?);
            e.draw_indexed_patches(points, start, count, idx, inst, base)?;
            Ok(())
        });
    }

    /// Direct `drawIndexedPatches:...indirectBuffer:indirectBufferOffset:`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn direct_draw_indexed_patches_indirect(
        &mut self,
        cp_count: u64,
        patch_index_buffer: Option<&RtObj<RtBuffer>>,
        pidx_off: u64,
        control_point_index_buffer: &RtObj<RtBuffer>,
        cpidx_off: u64,
        indirect_buffer: &RtObj<RtBuffer>,
        ind_off: u64,
    ) {
        const SEL: &str = "drawIndexedPatches:patchIndexBuffer:patchIndexBufferOffset:controlPointIndexBuffer:controlPointIndexBufferOffset:indirectBuffer:indirectBufferOffset:";
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            if let Some(b) = patch_index_buffer {
                used.buffer_read(b);
            }
            used.buffer_read(control_point_index_buffer);
            used.buffer_read(indirect_buffer);
        }
        self.run_direct_draw(SEL, None, |e, pipeline| {
            set(pipeline)?;
            let points = small(cp_count)?;
            let idx = rt::PatchIndexBuffers {
                patches: patch_index_buffer.map(|b| (b.rt(), pidx_off)),
                control_points: (control_point_index_buffer.rt(), cpidx_off),
            };
            e.draw_indexed_patches_indirect(points, idx, indirect_buffer.rt(), ind_off)?;
            Ok(())
        });
    }

    /// Direct unbuilt render command (`drawMesh*`, `dispatchThreadsPerTile*`, private settings).
    #[inline]
    pub fn direct_unbuilt_cmd(&mut self, sel: &'static str) {
        self.run_direct(sel, |_, _, _, _, _| Err(Stop::Unbuilt(Unbuilt::RenderCommand)));
    }

    /// Direct `executeCommandsInBuffer:withRange:`.
    #[inline]
    pub fn direct_execute_commands_in_buffer(
        &mut self,
        indirect_command_buffer: &RtObj<super::RtIcb>,
        execution_range: NsRange,
    ) {
        const SEL: &str = "executeCommandsInBuffer:withRange:";
        let res = match self.open.rt.as_mut() {
            Some(e) => set(self.open.pipeline).and_then(|()| {
                let range = super::icb::commands(execution_range)?;
                e.execute_commands_in_buffer(indirect_command_buffer.rt(), range)
                    .map_err(Stop::from)
            }),
            None => Err(Stop::Metal("a command after endEncoding")),
        };
        if let Err(stop) = res {
            self.report_direct_stop(
                SEL,
                stop,
                false,
                None,
                None,
                Some(*indirect_command_buffer.detail()),
            );
        }
    }

    /// Direct `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:`.
    #[inline]
    pub fn direct_execute_commands_indirect(
        &mut self,
        indirect_commandbuffer: &RtObj<super::RtIcb>,
        indirect_range_buffer: &RtObj<RtBuffer>,
        indirect_buffer_offset: u64,
    ) {
        const SEL: &str = "executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:";
        if super::copied::live_count() != 0 {
            self.kept.copies().buffer_read(indirect_range_buffer);
        }
        let res = match self.open.rt.as_mut() {
            Some(e) => set(self.open.pipeline).and_then(|()| {
                e.execute_commands_in_buffer_with_range(
                    indirect_commandbuffer.rt(),
                    indirect_range_buffer.rt(),
                    indirect_buffer_offset,
                )
                .map_err(Stop::from)
            }),
            None => Err(Stop::Metal("a command after endEncoding")),
        };
        if let Err(stop) = res {
            self.report_direct_stop(
                SEL,
                stop,
                false,
                None,
                None,
                Some(*indirect_commandbuffer.detail()),
            );
        }
    }

    /// Direct `memoryBarrierWithScope:afterStages:beforeStages:`.
    #[inline]
    pub fn direct_memory_barrier(&mut self) {
        const SEL: &str = "memoryBarrierWithScope:afterStages:beforeStages:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.memory_barrier()?;
            Ok(())
        });
    }

    /// Direct `updateFence:afterStages:`.
    #[inline]
    pub fn direct_update_fence(&mut self, fence: &rt::Fence) {
        const SEL: &str = "updateFence:afterStages:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.update_fence(fence)?;
            Ok(())
        });
    }

    /// Direct `waitForFence:beforeStages:`.
    #[inline]
    pub fn direct_wait_for_fence(&mut self, fence: &rt::Fence) {
        const SEL: &str = "waitForFence:beforeStages:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.wait_for_fence(fence)?;
            Ok(())
        });
    }

    /// Direct `setCullMode:`.
    #[inline]
    pub fn direct_set_cull_mode(&mut self, cull_mode: u64) {
        const SEL: &str = "setCullMode:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_cull_mode(named::<CullMode>(cull_mode, "a cull mode")?);
            Ok(())
        });
    }

    /// Direct `setFrontFacingWinding:`.
    #[inline]
    pub fn direct_set_front_facing_winding(&mut self, front_facing_winding: u64) {
        const SEL: &str = "setFrontFacingWinding:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_front_facing_winding(named::<Winding>(front_facing_winding, "a winding")?);
            Ok(())
        });
    }

    /// Direct `setTriangleFillMode:`.
    #[inline]
    pub fn direct_set_triangle_fill_mode(&mut self, fill_mode: u64) {
        const SEL: &str = "setTriangleFillMode:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_triangle_fill_mode(named::<TriangleFillMode>(fill_mode, "a fill mode")?)?;
            Ok(())
        });
    }

    /// Direct `setDepthClipModeSPI:`.
    #[inline]
    pub fn direct_set_depth_clip_mode(&mut self, mode: u64) {
        const SEL: &str = "setDepthClipModeSPI:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_depth_clip_mode(named::<DepthClipMode>(mode, "a depth clip mode")?)?;
            Ok(())
        });
    }

    /// Direct `setDepthStoreAction:`.
    #[inline]
    pub fn direct_set_depth_store_action(&mut self, store_action: u64) {
        const SEL: &str = "setDepthStoreAction:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_depth_store_action(store(store_action)?)?;
            Ok(())
        });
    }

    /// Direct `setStencilStoreAction:`.
    #[inline]
    pub fn direct_set_stencil_store_action(&mut self, store_action: u64) {
        const SEL: &str = "setStencilStoreAction:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_stencil_store_action(store(store_action)?)?;
            Ok(())
        });
    }

    /// Direct `setColorStoreAction:atIndex:`.
    #[inline]
    pub fn direct_set_color_store_action(&mut self, store_action: u64, index: u64) {
        const SEL: &str = "setColorStoreAction:atIndex:";
        self.run_direct(SEL, |e, _, _, _, _| {
            let idx = usize::try_from(index).map_err(|_| WIDE)?;
            e.set_color_store_action(store(store_action)?, idx)?;
            Ok(())
        });
    }

    /// Direct open-check no-op (store action options, tile/object/mesh unused binds).
    #[inline]
    pub fn direct_noop(&mut self, sel: &'static str) {
        self.run_direct(sel, |_, _, _, _, _| Ok(()));
    }

    /// Direct `setVisibilityResultMode:offset:`.
    #[inline]
    pub fn direct_set_visibility_result_mode(&mut self, mode: u64, offset: u64) {
        const SEL: &str = "setVisibilityResultMode:offset:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_visibility_result_mode(visibility_mode(mode)?, offset)?;
            Ok(())
        });
    }

    /// Direct `setVertexBufferOffset:atIndex:`.
    #[inline]
    pub fn direct_set_vertex_buffer_offset(&mut self, offset: u64, index: u64) {
        const SEL: &str = "setVertexBufferOffset:atIndex:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_vertex_buffer_offset(offset, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setFragmentBufferOffset:atIndex:`.
    #[inline]
    pub fn direct_set_fragment_buffer_offset(&mut self, offset: u64, index: u64) {
        const SEL: &str = "setFragmentBufferOffset:atIndex:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_fragment_buffer_offset(offset, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setVertexBufferOffset:attributeStride:atIndex:`.
    #[inline]
    pub fn direct_set_vertex_buffer_offset_stride(&mut self, offset: u64, stride: u64, index: u64) {
        const SEL: &str = "setVertexBufferOffset:attributeStride:atIndex:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_vertex_buffer_offset_with_attribute_stride(offset, stride, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setAlphaTestReferenceValue:`.
    #[inline]
    pub fn direct_set_alpha_test_ref(&mut self, reference_value: f32) {
        const SEL: &str = "setAlphaTestReferenceValue:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_alpha_test_reference_value(reference_value);
            Ok(())
        });
    }

    /// Direct `setLineWidth:`.
    #[inline]
    pub fn direct_set_line_width(&mut self, line_width: f32) {
        const SEL: &str = "setLineWidth:";
        self.run_direct(SEL, |_, _, _, _, _| unbuilt_unless(line_width == 1.0));
    }

    /// Direct `setTessellationFactorScale:`.
    #[inline]
    pub fn direct_set_tessellation_scale(&mut self, scale: f32) {
        const SEL: &str = "setTessellationFactorScale:";
        self.run_direct(SEL, |_, _, _, _, _| {
            if scale != 1.0 {
                return Err(Stop::Unbuilt(Unbuilt::TessellationFactorScale));
            }
            Ok(())
        });
    }

    /// Direct `setBlendColorRed:green:blue:alpha:`.
    #[inline]
    pub fn direct_set_blend_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        const SEL: &str = "setBlendColorRed:green:blue:alpha:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_blend_color(r, g, b, a);
            Ok(())
        });
    }

    /// Direct `setDepthBias:slopeScale:clamp:`.
    #[inline]
    pub fn direct_set_depth_bias(&mut self, bias: f32, slope: f32, clamp: f32) {
        const SEL: &str = "setDepthBias:slopeScale:clamp:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_depth_bias(bias, slope, clamp);
            Ok(())
        });
    }

    /// Direct `setViewportTransformEnabled:`.
    #[inline]
    pub fn direct_set_viewport_transform_enabled(&mut self, enabled: bool) {
        const SEL: &str = "setViewportTransformEnabled:";
        self.run_direct(SEL, |_, _, _, _, _| unbuilt_unless(enabled));
    }

    /// Direct `setPrimitiveRestartEnabled:index:`.
    #[inline]
    pub fn direct_set_primitive_restart_enabled(&mut self, enabled: bool) {
        const SEL: &str = "setPrimitiveRestartEnabled:index:";
        self.run_direct(SEL, |_, _, _, _, _| unbuilt_unless(enabled));
    }

    /// Direct `setStencilFrontReferenceValue:backReferenceValue:`.
    #[inline]
    pub fn direct_set_stencil_reference_values(&mut self, front: u32, back: u32) {
        const SEL: &str = "setStencilFrontReferenceValue:backReferenceValue:";
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_stencil_front_back_reference_value(front, back);
            Ok(())
        });
    }

    /// Direct `setDepthStencilState:`.
    #[inline]
    pub fn direct_set_depth_stencil_state(
        &mut self,
        depth_stencil_state: Option<&RtObj<rt::DepthStencilState>>,
    ) {
        const SEL: &str = "setDepthStencilState:";
        self.run_direct(SEL, |e, _, seen, _, _| {
            let state = depth_stencil_state.map(|s| &**s);
            e.set_depth_stencil_state(state)?;
            seen.depth_write = state.is_some_and(|s| s.descriptor().depth_write_enabled);
            Ok(())
        });
    }

    /// Direct `set*ResolveTexture:...`.
    #[inline]
    pub fn direct_set_resolve_texture(&mut self, sel: &'static str, is_none: bool) {
        self.run_direct(sel, |_, _, _, _, _| unbuilt_unless(is_none));
    }

    /// Direct `setTessellationFactorBuffer:offset:instanceStride:`.
    #[inline]
    pub fn direct_set_tessellation_factor_buffer(
        &mut self,
        buffer: Option<&RtObj<RtBuffer>>,
        offset: u64,
        instance_stride: u64,
    ) {
        const SEL: &str = "setTessellationFactorBuffer:offset:instanceStride:";
        if super::copied::live_count() != 0
            && let Some(b) = buffer
        {
            self.kept.copies().buffer_read(b);
        }
        self.run_direct(SEL, |e, _, _, _, _| {
            e.set_tessellation_factor_buffer(buffer.map(|b| b.rt()), offset, instance_stride)?;
            Ok(())
        });
    }

    /// Direct `setVertexBuffers:offsets:withRange:` with zero intermediate `Vec` allocations.
    #[inline]
    pub fn direct_set_vertex_buffers<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = (Option<&'a RtObj<RtBuffer>>, u64)> + Clone,
    ) {
        const SEL: &str = "setVertexBuffers:offsets:withRange:";
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            for (buf, _) in items.clone() {
                if let Some(b) = buf {
                    used.buffer(b);
                }
            }
        }
        self.run_direct(SEL, |e, _, _, _, _| {
            let at = slot_range(loc, count)?;
            for ((buffer, offset), index) in items.zip(at) {
                e.set_vertex_buffer(buffer.map(|b| b.rt()), offset, index)?;
            }
            Ok(())
        });
    }

    /// Direct `setFragmentBuffers:offsets:withRange:` with zero intermediate `Vec` allocations.
    #[inline]
    pub fn direct_set_fragment_buffers<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = (Option<&'a RtObj<RtBuffer>>, u64)> + Clone,
    ) {
        const SEL: &str = "setFragmentBuffers:offsets:withRange:";
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            for (buf, _) in items.clone() {
                if let Some(b) = buf {
                    used.buffer(b);
                }
            }
        }
        self.run_direct(SEL, |e, _, _, _, _| {
            let at = slot_range(loc, count)?;
            for ((buffer, offset), index) in items.zip(at) {
                e.set_fragment_buffer(buffer.map(|b| b.rt()), offset, index)?;
            }
            Ok(())
        });
    }

    /// Direct `setVertexBuffers:offsets:attributeStrides:withRange:` with zero `Vec`s.
    #[inline]
    pub fn direct_set_vertex_buffers_strides<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = (Option<&'a RtObj<RtBuffer>>, u64, u64)> + Clone,
    ) {
        const SEL: &str = "setVertexBuffers:offsets:attributeStrides:withRange:";
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            for (buf, _, _) in items.clone() {
                if let Some(b) = buf {
                    used.buffer(b);
                }
            }
        }
        self.run_direct(SEL, |e, _, _, _, _| {
            let at = slot_range(loc, count)?;
            for ((buffer, offset, stride), index) in items.zip(at) {
                e.set_vertex_buffer_with_attribute_stride(
                    buffer.map(|b| b.rt()),
                    offset,
                    stride,
                    index,
                )?;
            }
            Ok(())
        });
    }

    /// Direct `setVertexTextures:withRange:` with zero intermediate `Vec` allocations.
    #[inline]
    pub fn direct_set_vertex_textures<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = Option<&'a RtObj<RtTexture>>>,
    ) {
        const SEL: &str = "setVertexTextures:withRange:";
        self.run_direct(SEL, |e, _, seen, kept, targets| {
            let at = slot_range(loc, count)?;
            for (texture, index) in items.zip(at) {
                e.set_vertex_texture(texture.map(|t| t.rt()), index)?;
                bound_for(kept, targets, seen, 0, index, texture);
            }
            Ok(())
        });
    }

    /// Direct `setFragmentTextures:withRange:` with zero intermediate `Vec` allocations.
    #[inline]
    pub fn direct_set_fragment_textures<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = Option<&'a RtObj<RtTexture>>>,
    ) {
        const SEL: &str = "setFragmentTextures:withRange:";
        self.run_direct(SEL, |e, _, seen, kept, targets| {
            let at = slot_range(loc, count)?;
            for (texture, index) in items.zip(at) {
                e.set_fragment_texture(texture.map(|t| t.rt()), index)?;
                bound_for(kept, targets, seen, 1, index, texture);
            }
            Ok(())
        });
    }

    /// Direct `setVertexSamplerStates:withRange:` with zero intermediate `Vec` allocations.
    #[inline]
    pub fn direct_set_vertex_samplers<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = Option<&'a RtObj<super::RtSampler>>>,
    ) {
        const SEL: &str = "setVertexSamplerStates:withRange:";
        self.run_direct(SEL, |e, _, _, _, _| {
            let at = slot_range(loc, count)?;
            for (sampler, index) in items.zip(at) {
                e.set_vertex_sampler_state(sampler.map(|s| s.rt()), index)?;
            }
            Ok(())
        });
    }

    /// Direct `setFragmentSamplerStates:withRange:` with zero intermediate `Vec` allocations.
    #[inline]
    pub fn direct_set_fragment_samplers<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = Option<&'a RtObj<super::RtSampler>>>,
    ) {
        const SEL: &str = "setFragmentSamplerStates:withRange:";
        self.run_direct(SEL, |e, _, _, _, _| {
            let at = slot_range(loc, count)?;
            for (sampler, index) in items.zip(at) {
                e.set_fragment_sampler_state(sampler.map(|s| s.rt()), index)?;
            }
            Ok(())
        });
    }

    /// Direct `setVertexSamplerStates:lodMinClamps:lodMaxClamps:withRange:`.
    #[inline]
    pub fn direct_set_vertex_samplers_lod<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = (Option<&'a RtObj<super::RtSampler>>, f32, f32)>,
    ) {
        const SEL: &str = "setVertexSamplerStates:lodMinClamps:lodMaxClamps:withRange:";
        self.run_direct(SEL, |e, _, _, _, _| {
            let at = slot_range(loc, count)?;
            for ((sampler, min, max), index) in items.zip(at) {
                e.set_vertex_sampler_state_with_lod_clamps(
                    sampler.map(|s| s.rt()),
                    min,
                    max,
                    index,
                )?;
            }
            Ok(())
        });
    }

    /// Direct `setFragmentSamplerStates:lodMinClamps:lodMaxClamps:withRange:`.
    #[inline]
    pub fn direct_set_fragment_samplers_lod<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = (Option<&'a RtObj<super::RtSampler>>, f32, f32)>,
    ) {
        const SEL: &str = "setFragmentSamplerStates:lodMinClamps:lodMaxClamps:withRange:";
        self.run_direct(SEL, |e, _, _, _, _| {
            let at = slot_range(loc, count)?;
            for ((sampler, min, max), index) in items.zip(at) {
                e.set_fragment_sampler_state_with_lod_clamps(
                    sampler.map(|s| s.rt()),
                    min,
                    max,
                    index,
                )?;
            }
            Ok(())
        });
    }

    /// Direct `setVertexAmplificationCount:viewMappings:`.
    #[inline]
    pub fn direct_set_vertex_amplification_count(&mut self, count: usize) {
        const SEL: &str = "setVertexAmplificationCount:viewMappings:";
        self.run_direct(SEL, |_, _, _, _, _| unbuilt_unless(count <= 1));
    }

    /// Direct `useHeaps:count:` / `useHeaps:count:stages:` with zero `Vec` allocations.
    #[inline]
    pub fn direct_use_heaps<'a>(
        &mut self,
        sel: &'static str,
        items: impl Iterator<Item = Option<&'a RtObj<super::RtHeap>>> + Clone,
    ) {
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            for h in items.clone().flatten() {
                used.heap(h);
            }
        }
        self.run_direct(sel, |e, _, _, _, _| {
            for heap in items.flatten() {
                e.use_heap(heap.block_id())?;
            }
            Ok(())
        });
    }

    /// Direct `useResources:count:usage:` / `useResources:count:usage:stages:` with zero `Vec`s.
    #[inline]
    pub fn direct_use_resources<'a>(
        &mut self,
        sel: &'static str,
        usage: u64,
        items: impl Iterator<Item = Option<ResourceRef<'a, RtPlatform>>> + Clone,
    ) {
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            for r in items.clone().flatten() {
                used.resource(&r, usage);
            }
        }
        self.run_direct(sel, |e, _, _, kept, _| {
            if let Some(parsed) = resource_usage(usage)? {
                for resource in items.flatten() {
                    e.use_resource(declared(kept, &resource), parsed)?;
                }
            }
            Ok(())
        });
    }
}

#[cold]
#[allow(clippy::too_many_arguments)]
fn refusal_functions_of(
    targets: &[Target],
    default_samples: u32,
    seen: &Seen,
    sel: &'static str,
    stopped: &Stop,
    draw: bool,
    primitive: Option<u64>,
    viewports: Option<Viewports<'_>>,
) -> Named {
    let functions = match (stopped, &seen.state) {
        (Stop::Rt(_) | Stop::Unbuilt(_), Some(state)) if draw => state.functions(),
        _ => Vec::new(),
    };
    if let Stop::Rt(error @ rt::Error::Unsupported(rt::Gap::Draw { kind })) = stopped {
        let what = DrawDetail {
            primitive,
            raster: seen.state.as_ref().map(|state| state.raster()),
            formats: (*kind == rt::DrawKind::AttachmentFormats).then(|| FormatsDetail {
                state: seen.state.as_ref().map(|state| state.formats()),
                pass: targets.iter().map(|t| (t.point, t.format, t.samples)).collect(),
                default_samples,
            }),
            viewports,
        };
        naming_functions(functions.clone(), || {
            super::unbuilt::refusal_detail(sel, error, Some(&what));
        });
        match kind {
            rt::DrawKind::AttachmentRead { .. } => {
                if let Some(state) = &seen.state {
                    let vertex = state.rt().texture_accesses(rt::Stage::Vertex);
                    let fragment = state.rt().texture_accesses(rt::Stage::Fragment);
                    let accesses = [vertex.as_slice(), fragment.as_slice()];
                    diag::attachment_read(
                        state.id().0,
                        accesses,
                        &seen.bound,
                        targets,
                        seen.depth_write,
                    );
                }
            }
            rt::DrawKind::FetchedAttachment => {
                if let Some(state) = &seen.state {
                    diag::fetched_attachment(state.id().0, targets);
                }
            }
            _ => {}
        }
    }
    functions
}

/// `Ok` where a pipeline state is set ([`Open::pipeline`]); a draw without one is Metal's refusal.
fn set(pipeline: Option<ObjId>) -> Result<(), Stop> {
    match pipeline {
        Some(_) => Ok(()),
        None => Err(Stop::Metal("a draw with no pipeline state set")),
    }
}

/// Check both widths before the primitive type for direct and batched draws.
#[inline]
fn primitive_args(
    primitive_type: u64,
    vertex_start: u64,
    vertex_count: u64,
) -> Result<(PrimitiveType, u32, u32), Stop> {
    // Either upper half makes the combined value too wide for the runtime.
    small(vertex_start | vertex_count)?;
    Ok((
        primitive(primitive_type)?,
        vertex_start as u32,
        vertex_count as u32,
    ))
}

/// `Ok` where a setting rt has none of is at Metal's default (`at_default`); unbuilt otherwise.
fn unbuilt_unless(at_default: bool) -> Result<(), Stop> {
    match at_default {
        true => Ok(()),
        false => Err(Stop::Unbuilt(Unbuilt::RenderCommand)),
    }
}

/// The Metal enumeration `T`'s value of `raw`; one it has none of, which `what` names, is Metal's
/// refusal.
#[inline]
fn named<T: TryFrom<u32>>(raw: u64, what: &'static str) -> Result<T, Stop> {
    let value = u32::try_from(raw)
        .ok()
        .and_then(|raw| T::try_from(raw).ok());
    // Construct Stop only on failure. Eager ok_or also runs its drop glue
    // for every valid primitive in a draw.
    match value {
        Some(value) => Ok(value),
        None => Err(Stop::Metal(what)),
    }
}

/// What a draw asked of rt, for the process's first line of each kind of rt's refusals of it
/// (`super::unbuilt::refusal_detail`), as structure alone: its primitive type (Metal's number;
/// none for a command other than a draw of one) and the rasterization fields of the pipeline
/// state set (none before one is set); for a refusal of the state's formats
/// (`Draw-AttachmentFormats`), the state's attachment formats and raster sample count beside the
/// pass's attachments' ([`FormatsDetail`]); and for a command that sets viewports (`Draw-Viewport`,
/// `Draw-Viewports`), each viewport's six values ([`Viewports`]). Whether the state's vertex
/// function writes `[[point_size]]` is rt's to know (its translator's), which no call of rt's
/// answers here, so the line says it is not known.
struct DrawDetail<'a> {
    /// The draw's primitive type.
    primitive: Option<u64>,
    /// The rasterization fields of the pipeline state set.
    raster: Option<Raster>,
    /// The formats of the state set and of the pass, where rt refused the state's formats.
    formats: Option<FormatsDetail>,
    /// The viewports the command set, where it sets any.
    viewports: Option<Viewports<'a>>,
}

impl std::fmt::Display for DrawDetail<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.primitive {
            Some(primitive) => write!(f, "a draw of primitive type {primitive}")?,
            None => f.write_str("a command other than a draw of a primitive type")?,
        }
        match self.raster {
            Some(raster) => write!(
                f,
                ", the pipeline state's {raster}, its vertex function's point size write not known \
                 here"
            )?,
            None => f.write_str(", no pipeline state set")?,
        }
        if let Some(formats) = &self.formats {
            write!(f, "; {formats}")?;
        }
        if let Some(viewports) = &self.viewports {
            write!(f, "; {viewports}")?;
        }
        Ok(())
    }
}

/// The formats a draw rt refused as a state of other formats than its pass's asked of it
/// (`Draw-AttachmentFormats`, [`DrawDetail`]): the pipeline state's colour, depth and stencil
/// formats and raster sample count, and the pass's attachments' formats and sample counts, or,
/// for a pass with none, its `defaultRasterSampleCount`. rt compares the Vulkan formats it renders
/// them in, and the sample counts.
struct FormatsDetail {
    /// The state's, none before a state is set.
    state: Option<Formats>,
    /// Each attachment of the pass: which it is, its texture's pixel format and sample count.
    pass: Vec<(Point, rt::PixelFormat, u32)>,
    /// The pass's `defaultRasterSampleCount`.
    default_samples: u32,
}

impl std::fmt::Display for FormatsDetail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(state) = &self.state {
            write!(f, "the pipeline state's attachments: {state}; ")?;
        }
        f.write_str("the pass's:")?;
        if self.pass.is_empty() {
            let samples = self.default_samples;
            return write!(f, " no attachment, default raster sample count {samples}");
        }
        for (at, &(point, format, samples)) in self.pass.iter().enumerate() {
            let comma = if at == 0 { "" } else { "," };
            match point {
                Point::Color(index) => write!(f, "{comma} colour {index}")?,
                Point::Depth => write!(f, "{comma} depth")?,
                Point::Stencil => write!(f, "{comma} stencil")?,
            }
            write!(f, " {format:?} of {samples} samples")?;
        }
        Ok(())
    }
}

/// The viewports a command sets, for the first line of rt's refusals of one (`Draw-Viewport`,
/// `Draw-Viewports`, [`DrawDetail`]).
#[derive(Clone, Copy)]
enum Viewports<'a> {
    /// `setViewport:`'s.
    One(MtlViewport),
    /// `setViewports:count:`'s.
    Many(&'a [MtlViewport]),
}

/// The most viewports a line names: Metal's 16. A command of more names those and how many more.
const NAMED_VIEWPORTS: usize = 16;

impl std::fmt::Display for Viewports<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let all = match self {
            Viewports::One(viewport) => {
                f.write_str("the viewport set:")?;
                std::slice::from_ref(viewport)
            }
            Viewports::Many(viewports) => {
                write!(f, "the {} viewports set:", viewports.len())?;
                viewports
            }
        };
        for (at, v) in all.iter().take(NAMED_VIEWPORTS).enumerate() {
            let comma = if at == 0 { "" } else { "," };
            write!(
                f,
                "{comma} [originX {:?}, originY {:?}, width {:?}, height {:?}, znear {:?}, zfar \
                 {:?}]",
                v.origin_x, v.origin_y, v.width, v.height, v.znear, v.zfar
            )?;
        }
        match all.len().saturating_sub(NAMED_VIEWPORTS) {
            0 => Ok(()),
            more => write!(f, ", and {more} more"),
        }
    }
}

/// `MTLPrimitiveType` of `raw`.
#[inline]
fn primitive(raw: u64) -> Result<PrimitiveType, Stop> {
    named(raw, "a primitive type Metal has none of")
}

/// rt's visibility result mode of `MTLVisibilityResultMode` `raw`.
fn visibility_mode(raw: u64) -> Result<rt::VisibilityResultMode, Stop> {
    match raw {
        0 => Ok(rt::VisibilityResultMode::Disabled),
        1 => Ok(rt::VisibilityResultMode::Boolean),
        2 => Ok(rt::VisibilityResultMode::Counting),
        _ => Err(Stop::Metal("a visibility result mode Metal has none of")),
    }
}

/// rt's store action of `MTLStoreAction` `raw`.
fn store(raw: u64) -> Result<rt::StoreAction, Stop> {
    match raw {
        0 => Ok(rt::StoreAction::DontCare),
        1 => Ok(rt::StoreAction::Store),
        2 => Ok(rt::StoreAction::MultisampleResolve),
        3 => Ok(rt::StoreAction::StoreAndMultisampleResolve),
        4 => Ok(rt::StoreAction::Unknown),
        5 => Ok(rt::StoreAction::CustomSampleDepthStore),
        _ => Err(Stop::Metal("a store action Metal has none of")),
    }
}

/// The index buffer of an indexed draw: `buffer` at `offset`, of `MTLIndexType` `index_type`.
fn indices(
    buffer: &RtObj<RtBuffer>,
    offset: u64,
    index_type: u64,
) -> Result<rt::IndexBuffer<'_>, Stop> {
    Ok(rt::IndexBuffer {
        buffer: buffer.rt(),
        offset,
        index_type: named::<IndexType>(index_type, "an index type Metal has none of")?,
    })
}

/// rt's viewport of Metal's.
fn viewport(v: MtlViewport) -> rt::Viewport {
    rt::Viewport {
        origin_x: v.origin_x,
        origin_y: v.origin_y,
        width: v.width,
        height: v.height,
        znear: v.znear,
        zfar: v.zfar,
    }
}

/// rt's scissor rectangle of Metal's.
fn scissor(r: MtlScissorRect) -> rt::ScissorRect {
    rt::ScissorRect {
        x: r.x,
        y: r.y,
        width: r.width,
        height: r.height,
    }
}

// Only fold a whole batch. Compare the buffer handles themselves: adjacent
// device addresses do not imply the same allocation, lifetime or copy tracking.
fn offset_run(draws: &[VertexDraw<'_, RtPlatform>]) -> Option<(u32, u32, u32)> {
    let [first, second, ..] = draws else {
        return None;
    };
    let buffer = first.buffer?;
    let stride = second.offset.checked_sub(first.offset)?;
    if stride == 0 {
        return None;
    }
    let mut previous = first.offset;
    for draw in &draws[1..] {
        if !std::ptr::eq(draw.buffer?, buffer)
            || draw.index != first.index
            || draw.primitive_type != first.primitive_type
            || draw.vertex_start != first.vertex_start
            || draw.vertex_count != first.vertex_count
            || previous.checked_add(stride) != Some(draw.offset)
        {
            return None;
        }
        previous = draw.offset;
    }
    Some((
        first.index.try_into().ok()?,
        stride.try_into().ok()?,
        draws.len().try_into().ok()?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::num::ToU64 as _;
    use crate::core::platform::Platform as _;
    use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use crate::core::platform::descriptor::RenderPassDescriptor as _;
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::platform::icb::IndirectCommandBuffer as _;
    use crate::core::platform::resource::{Buffer as _, Library as _, Texture as _};
    use crate::core::platform::types::{ClearColor, CommandBufferStatus, MtlSize};
    use crate::core::platform::values::{
        AttributeDesc, BufferLayoutDesc, ColorAttachmentDesc, ColorAttachmentSet, DepthStencilDesc,
        FullRenderPipelineDesc, HeapDesc, IcbDesc, OptionSet, PassSet, SamplerDesc,
        TessellationDesc, TextureDesc, VertexDesc,
    };
    use crate::core::raise::OnFault;
    use crate::rt_platform::blit::RtBlitEncoder;
    use crate::rt_platform::unbuilt::RtRefusal;
    use crate::rt_platform::{
        PassFields, RtCommandBuffer, RtComputePipeline, RtDevice, RtFunction, RtIcb,
    };

    #[test]
    fn primitive_widths_are_checked_before_the_type() {
        let max = u64::from(u32::MAX);
        assert!(matches!(
            primitive_args(3, max, max),
            Ok((_, u32::MAX, u32::MAX))
        ));
        let wide = max + 1;
        let Err(Stop::Metal(expected)) = small(wide) else {
            panic!("expected a width error");
        };
        for (start, count) in [(wide, 1), (1, wide), (wide, wide)] {
            for ty in [3, u64::MAX] {
                assert!(matches!(
                    primitive_args(ty, start, count),
                    Err(Stop::Metal(reason)) if reason == expected
                ));
            }
        }
        assert!(matches!(
            primitive_args(u64::MAX, 0, 1),
            Err(Stop::Metal(reason)) if reason != expected
        ));
    }

    /// A vertex function fed through a vertex descriptor: attribute 0 a `float2` position, 1 a
    /// normalized `uchar4` colour.
    const VDESC: &[u8] = include_bytes!("../../../../tests/shaders/render_vdesc.metallib");

    /// A fragment function that returns the interpolated colour.
    const COLOR: &[u8] = include_bytes!("../../../../tests/shaders/render_color.metallib");

    /// A post-tessellation vertex function of triangle patches, `render_tess`, that reads each
    /// patch's three `float2` control points from buffer 0 at `3 * patch_id` and colours it
    /// opaque blue.
    const TESS: &[u8] = include_bytes!("../../../../tests/shaders/render_tess.metallib");

    /// Post-tessellation vertex functions of triangle patches that bend the edge from control
    /// point 0 to 1 by a bump, none at a tessellation factor of 1, among them
    /// `render_tess_bump_cp`, which reads the patch's three `float2` control points through
    /// `[[stage_in]]` (attribute 0); and a fragment function, `render_tess_facing`, that colours a
    /// triangle facing front opaque blue and one facing back opaque red.
    const BUMP: &[u8] = include_bytes!("../../../../tests/shaders/render_tess_bump.metallib");

    /// A fragment function that reaches a texture beyond its slots: it writes `(1, 0, 1, 1)` to
    /// texel `(0, 0)` of the texture whose resource ID the argument buffer at fragment buffer 0
    /// holds, and returns opaque green.
    const ARGWRITE: &[u8] = include_bytes!("../../../../tests/shaders/render_argwrite.metallib");

    /// A kernel that writes each texel of texture 0 its grid reaches (`tex_write`).
    const TEXWRITE: &[u8] = include_bytes!("../../../../tests/shaders/compute_texwrite.metallib");

    /// Kernels that encode indexed triangles into the indirect command buffer whose
    /// `gpuResourceID` buffer 0 holds, command `tid` drawing the three 16-bit indices of buffer 3
    /// from `3 * tid` with the `float4` positions of buffer 1 at vertex buffer 0 and its own
    /// `float4` colour of buffer 2 at fragment buffer 0 (`icb_encode`), and at vertex buffers 0 to
    /// 28 (`icb_encode_wide`); vertex functions that place each vertex at its position read from
    /// vertex buffer 0 (`icb_vertex`) or as the sum of buffers 0 to 27 (`icb_vertex_28`) or 0 to
    /// 28 (`icb_vertex_29`); and a fragment function that returns the colour at fragment buffer 0
    /// (`icb_fragment`).
    const ICB: &[u8] = include_bytes!("../../../../tests/shaders/icb_indexed.metallib");

    /// `MTLPrimitiveTypeTriangle`.
    const TRIANGLE: u64 = 3;

    fn counted(code: &str) -> u64 {
        (crate::answer::degradation_counts().into_iter())
            .find(|(c, _)| c == code)
            .map_or(0, |(_, n)| n)
    }

    /// Every refusal rt counted so far, under any `rt-refused-` or `rt-unbuilt-` code: what a
    /// command rt stopped counts (`blit::report`).
    fn refusals() -> u64 {
        (crate::answer::degradation_counts().into_iter())
            .filter(|(c, _)| c.starts_with("rt-refused-") || c.starts_with("rt-unbuilt-"))
            .map(|(_, n)| n)
            .sum()
    }

    /// A refused draw's detail names its primitive type and the rasterization fields of the
    /// pipeline state set, and no name, or that the command draws no primitive type, or that no
    /// state is set.
    #[test]
    fn a_refused_draw_s_detail_names_its_primitive_and_rasterization_fields() {
        let what = DrawDetail {
            primitive: Some(0),
            raster: Some(raster()),
            formats: None,
            viewports: None,
        };
        assert_eq!(
            what.to_string(),
            "a draw of primitive type 0, the pipeline state's rasterization enabled true, input \
             primitive topology Unspecified, raster sample count 1, alpha to coverage false, alpha \
             to one false, OpenGL mode true, its vertex function's point size write not known here"
        );
        let what = DrawDetail {
            primitive: None,
            raster: None,
            formats: None,
            viewports: None,
        };
        assert_eq!(
            what.to_string(),
            "a command other than a draw of a primitive type, no pipeline state set"
        );
    }

    /// The rasterization fields of a state of one sample, as a test's descriptor sets them.
    fn raster() -> Raster {
        Raster {
            enabled: true,
            topology: metal2vulkan::metal::PrimitiveTopologyClass::Unspecified,
            samples: 1,
            alpha_to_coverage: false,
            alpha_to_one: false,
            open_gl_mode: true,
        }
    }

    /// A draw rt refused as a state of other formats than its pass's (`Draw-AttachmentFormats`)
    /// names the state's colour, depth and stencil formats and raster sample count beside the
    /// pass's attachments' formats and sample counts, or a pass of no attachment's default raster
    /// sample count
    #[test]
    fn a_refused_draw_of_other_formats_names_the_state_s_formats_beside_the_pass_s() {
        use rt::PixelFormat;
        let mut colors = [None; 8];
        colors[0] = Some(PixelFormat::BGRA8Unorm);
        colors[2] = Some(PixelFormat::RGBA16Float);
        let state = Formats {
            colors,
            depth: Some(PixelFormat::Depth32Float),
            stencil: None,
            samples: 4,
        };
        let what = DrawDetail {
            primitive: Some(TRIANGLE),
            raster: Some(raster()),
            formats: Some(FormatsDetail {
                state: Some(state),
                pass: vec![
                    (Point::Color(0), PixelFormat::BGRA8UnormSRGB, 1),
                    (Point::Depth, PixelFormat::Depth32FloatStencil8, 1),
                    (Point::Stencil, PixelFormat::Depth32FloatStencil8, 1),
                ],
                default_samples: 0,
            }),
            viewports: None,
        };
        assert_eq!(
            what.to_string(),
            "a draw of primitive type 3, the pipeline state's rasterization enabled true, input \
             primitive topology Unspecified, raster sample count 1, alpha to coverage false, alpha \
             to one false, OpenGL mode true, its vertex function's point size write not known \
             here; the pipeline state's attachments: colour 0 BGRA8Unorm, colour 2 RGBA16Float, \
             depth Depth32Float, stencil none, raster sample count 4; the pass's: colour 0 \
             BGRA8UnormSRGB of 1 samples, depth Depth32FloatStencil8 of 1 samples, stencil \
             Depth32FloatStencil8 of 1 samples"
        );
        let none = FormatsDetail {
            state: Some(Formats {
                colors: [None; 8],
                depth: None,
                stencil: None,
                samples: 1,
            }),
            pass: Vec::new(),
            default_samples: 4,
        };
        assert_eq!(
            none.to_string(),
            "the pipeline state's attachments: no colour, depth none, stencil none, raster sample \
             count 1; the pass's: no attachment, default raster sample count 4"
        );
    }

    /// A viewport rt refused (`Draw-Viewport`) is named by its six values, as the guest set them;
    /// `setViewports:count:` names each, up to Metal's 16, and how many more
    #[test]
    fn a_refused_viewport_names_its_six_values() {
        let mirrored = MtlViewport {
            origin_x: 64.0,
            origin_y: 0.5,
            width: -64.0,
            height: 32.0,
            znear: 0.0,
            zfar: 1.25,
        };
        let what = DrawDetail {
            primitive: None,
            raster: Some(raster()),
            formats: None,
            viewports: Some(Viewports::One(mirrored)),
        };
        assert_eq!(
            what.to_string(),
            "a command other than a draw of a primitive type, the pipeline state's rasterization \
             enabled true, input primitive topology Unspecified, raster sample count 1, alpha to \
             coverage false, alpha to one false, OpenGL mode true, its vertex function's point \
             size write not known here; the viewport set: [originX 64.0, originY 0.5, width \
             -64.0, height 32.0, znear 0.0, zfar 1.25]"
        );
        let two = [MtlViewport::default(), mirrored];
        let named = Viewports::Many(&two).to_string();
        assert_eq!(
            named,
            "the 2 viewports set: [originX 0.0, originY 0.0, width 0.0, height 0.0, znear 0.0, \
             zfar 0.0], [originX 64.0, originY 0.5, width -64.0, height 32.0, znear 0.0, zfar \
             1.25]"
        );
        let many = [MtlViewport::default(); 18];
        let named = Viewports::Many(&many).to_string();
        assert!(
            named.starts_with("the 18 viewports set: [originX 0.0"),
            "{named}"
        );
        assert!(named.ends_with("zfar 0.0], and 2 more"), "{named}");
        assert_eq!(named.matches("originX").count(), 16, "{named}");
    }

    /// A pass of `texture` as colour attachment 0, of `load_action` (cleared to opaque red) and a
    /// `Store` store.
    fn pass(texture: &RtObj<RtTexture>, load_action: u64) -> RtObj<PassFields> {
        let red = ClearColor {
            red: 1.0,
            alpha: 1.0,
            ..ClearColor::default()
        };
        pass_cleared(texture, load_action, red)
    }

    /// A pass of `texture` as colour attachment 0, of `load_action` (cleared to `clear`) and a
    /// `Store` store.
    fn pass_cleared(
        texture: &RtObj<RtTexture>,
        load_action: u64,
        clear: ClearColor,
    ) -> RtObj<PassFields> {
        let pass = RtObj::new(PassFields::default());
        let set = ColorAttachmentSet {
            texture: Some(Some(texture)),
            load_action: Some(load_action),
            store_action: Some(1),
            clear_color: Some(clear),
            ..ColorAttachmentSet::default()
        };
        let set = pass.set_color_attachment(OnFault::Return, 0, &set);
        assert_eq!(set, Ok(()));
        pass
    }

    /// Encodes `encode` into one direct render encoder of `pass`, in a command buffer `made`, ends
    /// it, commits the command buffer and waits for it: its status then.
    fn run(
        made: &RtObj<RtCommandBuffer>,
        pass: &RtObj<PassFields>,
        encode: impl FnOnce(&mut RtRenderEncoder),
    ) -> CommandBufferStatus {
        let on = OnFault::Return;
        let mut encoder = made
            .new_render_encoder_direct(pass)
            .expect("a render encoder");
        encode(&mut encoder);
        encoder.direct_end_encoding();
        assert_eq!(made.commit(on), Ok(()));
        assert_eq!(made.wait_until_completed(on), Ok(()));
        made.status()
    }

    /// `barrierAfterQueueStages:beforeStages:` on a compute, a render and a blit encoder is rt's
    /// `barrier_after_queue_stages`, and each encoder after one sees what the encoders before it
    /// in the command buffer wrote: a blit fill, a compute step of the filled words, a render
    /// pass's clear, and a blit copy of the compute step's words, each encoder after the first
    /// beginning with the call. rt's call records nothing, as rt runs every encoder after the
    /// queue's work encoded before it, so the encoders run alike without it: no test of the
    /// platform's tells the call from no call (rt's own test counts the same submissions,
    /// passes, copies and barriers both ways). This one holds that each encoder takes it and
    /// that the order stands.
    #[test]
    fn a_queue_barrier_on_each_encoder_keeps_the_encoders_in_order_on_vulkan() {
        const ADD: &[u8] = include_bytes!("../../../../tests/shaders/compute_add.metallib");
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let buffer = || {
            let made = device.new_buffer_of_length(on, 16, 0);
            made.expect("never a raise").expect("a buffer")
        };
        let (filled, added, copied) = (buffer(), buffer(), buffer());
        let add = {
            let function = function(&device, ADD, "add_one");
            let made = device.new_compute_pipeline_state_for_function(Some(&function));
            made.expect("a compute state").expect("a compute state")
        };
        let target = device.new_texture(
            on,
            &platform.texture_descriptor(&TextureDesc {
                width: 4,
                height: 4,
                usage: 5,
                ..TextureDesc::default()
            }),
        );
        let target = target.expect("never a raise").expect("a texture");
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        {
            let mut encoder = made.new_blit_encoder_direct().expect("a blit encoder");
            encoder.direct_fill_buffer(&filled, NsRange::new(0, 16), 0x21);
            encoder.direct_end_encoding();
            assert_eq!(encoder.take_refused(), 0);
        }
        {
            let mut encoder = made
                .new_compute_encoder_direct(false, 0)
                .expect("a compute encoder");
            encoder.direct_barrier_after_queue_stages();
            encoder.direct_set_pipeline(Some(&add));
            encoder.direct_set_buffers(0, 2, [(Some(&added), 0), (Some(&filled), 0)].into_iter());
            encoder.direct_dispatch_threads(MtlSize::new(4, 1, 1), MtlSize::new(4, 1, 1));
            encoder.direct_end_encoding();
            assert_eq!(encoder.take_refused(), 0);
        }
        {
            let mut encoder = made
                .new_render_encoder_direct(&pass(&target, 2))
                .expect("a render encoder");
            encoder.direct_barrier_after_queue_stages();
            encoder.direct_end_encoding();
            assert_eq!(encoder.take_refused(), 0);
        }
        {
            let mut encoder = made.new_blit_encoder_direct().expect("a blit encoder");
            encoder.direct_barrier_after_queue_stages();
            encoder.direct_copy_buffer_to_buffer(Some(&added), 0, Some(&copied), 0, 16);
            encoder.direct_end_encoding();
            assert_eq!(encoder.take_refused(), 0);
        }
        assert_eq!(made.commit(on), Ok(()));
        assert_eq!(made.wait_until_completed(on), Ok(()));
        assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
        // SAFETY: a Shared buffer of 16 bytes, read after the command buffer completed.
        let words = unsafe { std::slice::from_raw_parts(copied.contents().as_ptr::<u32>(), 4) };
        assert_eq!(
            words, [0x2121_2122; 4],
            "the copy read the compute step's words"
        );
        let mut texels = [0u8; 64];
        target.read_pixels(&mut texels, 16);
        let red: [u8; 64] = std::array::from_fn(|i| [255, 0, 0, 255][i % 4]);
        assert_eq!(texels, red, "the pass cleared its target");
    }

    /// The function `name` of the metallib `bytes`, made on `device`.
    fn function(device: &RtObj<RtDevice>, bytes: &[u8], name: &str) -> RtObj<RtFunction> {
        let library = device.new_library(bytes).expect("never a raise");
        let library = library.expect("a metallib").expect("a library");
        let made = library.new_function(OnFault::Return, name);
        made.expect("never a raise")
            .expect("a function of the table")
    }

    /// The state of `render_vdesc` and `fragment` on `device`, into one `RGBA8Unorm` colour
    /// attachment: its vertex descriptor reads a `float2` position at byte 0 and a normalized
    /// `uchar4` colour at byte 8 of each 12 bytes of buffer 0.
    fn vdesc_state(
        device: &RtObj<RtDevice>,
        fragment: &RtObj<RtFunction>,
    ) -> RtObj<RtRenderPipeline> {
        vdesc_state_strided(device, fragment, 12)
    }

    /// [`vdesc_state`] with buffer 0's layout of the stride `stride`, Metal's raw value:
    /// `u64::MAX` is `MTLBufferLayoutStrideDynamic`, the stride its bind sets.
    fn vdesc_state_strided(
        device: &RtObj<RtDevice>,
        fragment: &RtObj<RtFunction>,
        stride: u64,
    ) -> RtObj<RtRenderPipeline> {
        let vdesc = function(device, VDESC, "render_vdesc");
        let mut desc = FullRenderPipelineDesc::new(&vdesc, Some(fragment));
        desc.vertex_descriptor = Some(VertexDesc {
            layouts: vec![BufferLayoutDesc {
                buffer_index: 0,
                stride,
                step_function: 1,
                step_rate: 1,
            }],
            attributes: vec![
                AttributeDesc {
                    attribute_index: 0,
                    format: 29,
                    offset: 0,
                    buffer_index: 0,
                },
                AttributeDesc {
                    attribute_index: 1,
                    format: 9,
                    offset: 8,
                    buffer_index: 0,
                },
            ],
        });
        desc.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 70,
                ..ColorAttachmentDesc::default()
            },
        )];
        let state = device.new_render_pipeline_state_full(&desc);
        state.expect("a render state").expect("a render state")
    }

    /// One opaque green triangle over the whole of a target, (-1, -1), (3, -1), (-1, 3), in a
    /// Shared buffer of `device` that [`vdesc_state`]'s vertex descriptor reads.
    fn triangle(device: &RtObj<RtDevice>) -> RtObj<RtBuffer> {
        shared(device, &vertices(&[[0, 255, 0, 255]]))
    }

    /// For each of `colours`, a triangle over the whole of a target, (-1, -1), (3, -1), (-1, 3),
    /// in that colour, as [`vdesc_state`]'s vertex descriptor reads them: three vertices each.
    fn vertices(colours: &[[u8; 4]]) -> Vec<u8> {
        let mut vertices = Vec::new();
        for colour in colours {
            for (x, y) in [(-1.0f32, -1.0f32), (3.0, -1.0), (-1.0, 3.0)] {
                vertices.extend_from_slice(&x.to_le_bytes());
                vertices.extend_from_slice(&y.to_le_bytes());
                vertices.extend_from_slice(colour);
            }
        }
        vertices
    }

    /// A Shared buffer of `device` that holds `bytes`.
    fn shared(device: &RtObj<RtDevice>, bytes: &[u8]) -> RtObj<RtBuffer> {
        let buffer = device.new_buffer_of_length(OnFault::Return, bytes.len().to_u64(), 0);
        let buffer = buffer.expect("never a raise").expect("a buffer");
        // SAFETY: the Shared buffer's contents are mapped, `bytes` long.
        unsafe {
            let at = buffer.contents().as_ptr::<u8>();
            at.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
        buffer
    }

    /// `words`' little-endian bytes.
    fn words(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// Each draw, including the draw after a refused bind, uses the binding it would see
    /// alone. The visibility result counts the draws even when a later one covers their pixels.
    #[test]
    fn draw_batches_match_individual_commands_on_vulkan() -> Result<(), &'static str> {
        check_draw_batch(DrawBatchCase::Existing)
    }

    /// A bind of no buffer between two binds of one: the draw after it is refused, counted once
    /// as rt's own refusal, and the next bind and draw go on, as the commands one at a time do.
    #[test]
    fn draw_batches_clear_and_rebind_a_vertex_buffer_on_vulkan() -> Result<(), &'static str> {
        check_draw_batch(DrawBatchCase::Unbind)
    }

    /// A draw rt refuses as its gap (a line of width 2) is reported once, and the draws after it
    /// go on: as the commands one at a time do.
    #[test]
    fn draw_batches_report_a_gap_and_continue_on_vulkan() -> Result<(), &'static str> {
        check_draw_batch(DrawBatchCase::Gap)
    }

    /// What [`check_draw_batch`] checks of a batch against the same draws one at a time.
    #[derive(PartialEq, Eq)]
    enum DrawBatchCase {
        /// Draws over the buffers bound before, refused binds and draws among them, with and
        /// without a pipeline state, in an encoder open and ended.
        Existing,
        /// A bind of no buffer between two of one.
        Unbind,
        /// A draw rt refuses as its gap between two it draws.
        Gap,
    }

    /// On the GPU the test holds: `case`'s draws into a 4x4 target, encoded as a batch and one
    /// at a time, leave the same pixels, visibility result and refusal counts, which are the ones
    /// `case` expects.
    fn check_draw_batch(case: DrawBatchCase) -> Result<(), &'static str> {
        let platform = RtPlatform::new();
        let device = platform.system_default_device().ok_or("no Vulkan device")?;
        let queue = device.new_command_queue().ok_or("no command queue")?;
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let (red, green, cyan, blue) = (
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 255, 255, 255],
            [0, 0, 255, 255],
        );
        let a = shared(&device, &vertices(&[green, cyan]));
        let b = shared(&device, &vertices(&[blue]));
        let results = shared(&device, &[0; 8]);
        let on = OnFault::Return;
        let Ok(Some(target)) = device.new_texture(
            on,
            &platform.texture_descriptor(&TextureDesc {
                width: 4,
                height: 4,
                usage: 5,
                ..TextureDesc::default()
            }),
        ) else {
            return Err("no render target");
        };
        let pass = pass(&target, 2);
        pass.set_pass(&PassSet {
            visibility_result_buffer: Some(Some(&results)),
            ..PassSet::default()
        });
        let draw_a = VertexDraw {
            buffer: Some(&a),
            offset: 0,
            index: 0,
            primitive_type: TRIANGLE,
            vertex_start: 0,
            vertex_count: 3,
        };
        let next_a = VertexDraw {
            offset: 36,
            ..draw_a
        };
        let draw_b = VertexDraw {
            buffer: Some(&b),
            ..draw_a
        };
        let bad_bind = VertexDraw {
            index: 31,
            ..draw_b
        };
        let bad_draw = VertexDraw {
            primitive_type: u64::MAX,
            ..draw_b
        };
        let third_a = VertexDraw {
            offset: 72,
            ..draw_a
        };
        assert_eq!(offset_run(&[draw_a, next_a, third_a]), Some((0, 36, 3)));
        for other in [
            VertexDraw {
                offset: 72,
                ..draw_b
            },
            VertexDraw {
                offset: 72,
                ..bad_bind
            },
            VertexDraw {
                offset: 72,
                ..bad_draw
            },
            VertexDraw {
                vertex_start: 1,
                ..third_a
            },
            VertexDraw {
                vertex_count: 4,
                ..third_a
            },
            VertexDraw {
                buffer: None,
                ..third_a
            },
            VertexDraw {
                offset: 73,
                ..third_a
            },
        ] {
            assert_eq!(offset_run(&[draw_a, next_a, other]), None);
        }
        assert_eq!(offset_run(&[next_a, draw_a]), None);
        assert_eq!(offset_run(&[draw_a, draw_a]), None);
        let codes = [RtRefusal::Refused, RtRefusal::Ours, RtRefusal::Gap].map(RtRefusal::code);
        let render = |draws: &[VertexDraw<'_, RtPlatform>],
                      batch: bool,
                      no_pipeline: bool,
                      ended: bool| {
            let Ok(Some(cb)) = queue.command_buffer(on) else {
                return Err("no command buffer");
            };
            let Some(mut encoder) = cb.new_render_encoder_direct(&pass) else {
                return Err("no render encoder");
            };
            if !no_pipeline {
                encoder.direct_set_pipeline(Some(&state));
            }
            encoder.direct_set_visibility_result_mode(2, 0);
            if case == DrawBatchCase::Gap {
                // Triangles still draw; the line in the middle hits rt's DrawKind::LineWidth.
                encoder
                    .open
                    .rt
                    .as_mut()
                    .ok_or("no rt encoder")?
                    .set_line_width(2.0);
            }
            if ended {
                encoder.direct_end_encoding();
            }
            assert_eq!(encoder.take_refused(), 0);
            let before = codes.map(counted);
            if batch {
                encoder.direct_vertex_draws(draws);
            } else {
                for draw in draws {
                    encoder.direct_set_vertex_buffer(draw.buffer, draw.offset, draw.index);
                    encoder.direct_draw_primitives(
                        draw.primitive_type,
                        draw.vertex_start,
                        draw.vertex_count,
                    );
                }
            }
            let answer = encoder.take_refused();
            let refused = std::array::from_fn(|i| counted(codes[i]) - before[i]);
            if !ended {
                encoder.direct_end_encoding();
                assert_eq!(encoder.take_refused(), 0);
            }
            assert_eq!(cb.commit(on), Ok(()));
            assert_eq!(cb.wait_until_completed(on), Ok(()));
            assert_eq!(cb.status(), CommandBufferStatus::COMPLETED);
            let mut pixels = [0; 64];
            target.read_pixels(&mut pixels, 16);
            // SAFETY: the Shared result buffer is mapped for eight bytes and the GPU has finished.
            let samples =
                u64::from_le_bytes(unsafe { results.contents().as_ptr::<[u8; 8]>().read() });
            Ok((pixels, samples, refused, answer))
        };

        if case != DrawBatchCase::Existing {
            let (draws, colour, samples, refused) = match case {
                DrawBatchCase::Unbind => (
                    vec![
                        draw_a,
                        VertexDraw {
                            buffer: None,
                            ..draw_a
                        },
                        next_a,
                    ],
                    cyan,
                    32,
                    [0, 1, 0],
                ),
                DrawBatchCase::Gap => (
                    vec![
                        draw_a,
                        VertexDraw {
                            primitive_type: 1,
                            vertex_count: 2,
                            ..draw_b
                        },
                        next_a,
                    ],
                    cyan,
                    32,
                    [0, 0, 1],
                ),
                DrawBatchCase::Existing => unreachable!("handled by the cases below"),
            };
            let batch = render(&draws, true, false, false)?;
            assert_eq!(batch, render(&draws, false, false, false)?);
            assert_eq!(
                batch,
                (std::array::from_fn(|i| colour[i % 4]), samples, refused, 1)
            );
            return Ok(());
        }

        for (draws, no_pipeline, ended, colour, samples, refusals) in [
            (&[][..], false, false, red, 0, 0),
            (&[draw_a, next_a][..], false, false, cyan, 32, 0),
            (&[draw_a, next_a, draw_b][..], false, false, blue, 48, 0),
            (
                &[draw_a, next_a, draw_b, draw_b][..],
                false,
                false,
                blue,
                64,
                0,
            ),
            (&[draw_a, bad_bind][..], false, false, green, 32, 1),
            (&[draw_a, bad_bind, next_a][..], false, false, cyan, 48, 1),
            (&[draw_a, bad_draw, bad_bind][..], false, false, blue, 32, 2),
            (&[draw_a, draw_b][..], true, false, red, 0, 2),
            (&[draw_a, draw_b][..], false, true, red, 0, 4),
            (&[][..], false, true, red, 0, 0),
        ] {
            let batch = render(draws, true, no_pipeline, ended)?;
            assert_eq!(batch, render(draws, false, no_pipeline, ended)?);
            assert_eq!(
                (batch.0, batch.1, batch.2[0], u64::from(batch.3)),
                (
                    std::array::from_fn(|i| colour[i % 4]),
                    samples,
                    refusals,
                    refusals,
                )
            );
        }
        Ok(())
    }

    /// On the GPU the test holds: a batch whose vertex buffer lies over a copy of host pages
    /// (`super::super::copied`) is taken as a batch, not one at a time, and its draw reads the
    /// bytes the CPU wrote into the pages before the commit, which the commit copied in.
    #[test]
    fn draw_batches_sync_a_copied_vertex_buffer_on_vulkan() -> Result<(), &'static str> {
        use crate::core::host::HostPtr;
        use crate::core::num::ToUsize as _;
        use crate::core::platform::HostRange;
        use std::alloc::{Layout, alloc_zeroed, dealloc};

        let platform = RtPlatform::new();
        let device = platform.system_default_device().ok_or("no Vulkan device")?;
        let queue = device.new_command_queue().ok_or("no command queue")?;
        let on = OnFault::Return;
        let page = device.facts().page_size;
        let layout =
            Layout::from_size_align(page.to_usize(), page.to_usize()).map_err(|_| "page layout")?;
        // SAFETY: the page layout has nonzero size.
        let memory = HostPtr::from_ptr(unsafe { alloc_zeroed(layout) });
        if memory == HostPtr::from_ptr(std::ptr::null_mut::<u8>()) {
            return Err("page allocation");
        }
        // SAFETY: the page lives until the buffer's deallocator runs.
        let bytes = unsafe { HostRange::new(memory, page) };
        let buffer = device
            .new_buffer_over_host_memory(
                on,
                bytes,
                super::super::buffer::READ_ONLY,
                // SAFETY: this frees the page once the copy and its users let it go.
                Some(Box::new(move || unsafe {
                    dealloc(memory.as_ptr(), layout)
                })),
            )
            .map_err(|_| "buffer creation raised")?
            .ok_or("no copied buffer")?;
        assert!(buffer.copied().is_some());
        assert!(super::super::copied::any());
        let green = [0, 255, 0, 255];
        let data = vertices(&[green]);
        // SAFETY: the vertices fit in the mapped page, and the copy was already initialized.
        unsafe {
            memory
                .as_ptr::<u8>()
                .copy_from_nonoverlapping(data.as_ptr(), data.len())
        };
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let target = device
            .new_texture(
                on,
                &platform.texture_descriptor(&TextureDesc {
                    width: 4,
                    height: 4,
                    usage: 5,
                    ..TextureDesc::default()
                }),
            )
            .map_err(|_| "texture creation raised")?
            .ok_or("no render target")?;
        let pass = pass(&target, 2);
        let commands = queue
            .command_buffer(on)
            .map_err(|_| "command buffer raised")?
            .ok_or("no command buffer")?;
        let mut encoder = commands
            .new_render_encoder_direct(&pass)
            .ok_or("no render encoder")?;
        encoder.direct_set_pipeline(Some(&state));
        let draws = [VertexDraw {
            buffer: Some(&buffer),
            offset: 0,
            index: 0,
            primitive_type: TRIANGLE,
            vertex_start: 0,
            vertex_count: 3,
        }];
        encoder.direct_vertex_draws(&draws);
        encoder.direct_end_encoding();
        assert_eq!(encoder.take_refused(), 0);
        assert_eq!(commands.commit(on), Ok(()));
        assert_eq!(commands.wait_until_completed(on), Ok(()));
        assert_eq!(commands.status(), CommandBufferStatus::COMPLETED);
        let mut pixels = [0; 64];
        target.read_pixels(&mut pixels, 16);
        assert_eq!(pixels, std::array::from_fn(|i| green[i % 4]));
        Ok(())
    }

    /// A state whose vertex layout's stride is set per bind (`MTLBufferLayoutStrideDynamic`)
    /// draws at the stride the bind sets, through each stride-taking bind
    /// (`setVertexBuffers:offsets:attributeStrides:withRange:`,
    /// `setVertexBufferOffset:attributeStride:atIndex:`), as a state of that stride of its own
    /// draws; after a plain bind of the slot it reads a stride of 0, as an M3 Max reads it
    /// (metal2vulkan's case `vertex-stride-plain-binds`), so each vertex is the first and the
    /// triangle covers no pixel. A state of a stride of its own draws at its own whatever the
    /// bind's, as Metal draws.
    #[test]
    fn a_stride_set_per_bind_draws_at_the_bind_s_stride_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let color = function(&device, COLOR, "render_color");
        let dynamic = vdesc_state_strided(&device, &color, u64::MAX);
        let fixed = vdesc_state(&device, &color);
        let buffer = triangle(&device);
        let target = device.new_texture(
            on,
            &platform.texture_descriptor(&TextureDesc {
                width: 4,
                height: 4,
                usage: 5,
                ..TextureDesc::default()
            }),
        );
        let target = target.expect("never a raise").expect("a render target");
        // Each draw in a pass cleared to red: the target's texels after it.
        let drawn = |state: &RtObj<RtRenderPipeline>, bind: &dyn Fn(&mut RtRenderEncoder)| {
            let status = run(&made(), &pass(&target, 2), |enc| {
                enc.direct_set_pipeline(Some(state));
                bind(enc);
                enc.direct_draw_primitives(TRIANGLE, 0, 3);
            });
            assert_eq!(status, CommandBufferStatus::COMPLETED);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (red, green) = ([255, 0, 0, 255], [0, 255, 0, 255]);
        let plain = |enc: &mut RtRenderEncoder| {
            enc.direct_set_vertex_buffer(Some(&buffer), 0, 0);
        };
        let strided = |stride: u64| {
            let buffer = &buffer;
            move |enc: &mut RtRenderEncoder| {
                enc.direct_set_vertex_buffers_strides(
                    0,
                    1,
                    std::iter::once((Some(buffer), 0, stride)),
                );
            }
        };

        // The fixed state of a stride of 12 draws the triangle.
        assert_eq!(drawn(&fixed, &plain), every(green));
        // The dynamic state at a bind's stride of 12 draws it the same.
        assert_eq!(drawn(&dynamic, &strided(12)), every(green));
        assert_eq!(
            drawn(&dynamic, &|enc| {
                plain(enc);
                enc.direct_set_vertex_buffer_offset_stride(0, 12, 0);
            }),
            every(green)
        );
        // A plain bind gives it a stride of 0: three equal vertices, no pixel covered.
        assert_eq!(drawn(&dynamic, &plain), every(red));
        // Both forms must reset a dynamic stride even when neither the
        // buffer nor the byte offset changed.
        assert_eq!(
            drawn(&dynamic, &|enc| {
                strided(12)(enc);
                plain(enc);
            }),
            every(red)
        );
        assert_eq!(
            drawn(&dynamic, &|enc| {
                strided(12)(enc);
                enc.direct_set_vertex_buffer_offset(0, 0);
            }),
            every(red)
        );
        // The fixed state fetches at its own stride whatever the bind's.
        assert_eq!(drawn(&fixed, &strided(24)), every(green));
    }

    /// Render encoders clear, load and store their pass's attachment, draw through a pipeline
    /// state and a vertex buffer bound to them, and write their draws' visibility results; what
    /// rt has no form of is counted as its piece, what Metal's validation stops as Metal's
    /// refusal, each such command counted as refused and every other recorded, and the command
    /// buffer still completes.
    #[test]
    fn render_encoders_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let done = CommandBufferStatus::COMPLETED;
        let metal = RtRefusal::Refused.code();
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let buffer = triangle(&device);
        let target = device.new_texture(
            on,
            &platform.texture_descriptor(&TextureDesc {
                width: 4,
                height: 4,
                usage: 5,
                ..TextureDesc::default()
            }),
        );
        let target = target.expect("never a raise").expect("a render target");
        let texels = || {
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (red, green) = ([255, 0, 0, 255], [0, 255, 0, 255]);

        // A cleared pass with no draw stores its clear colour.
        assert_eq!(run(&made(), &pass(&target, 2), |_| {}), done);
        assert_eq!(texels(), every(red));

        // A draw over the loaded target.
        assert_eq!(
            run(&made(), &pass(&target, 1), |enc| {
                encode_bound(enc, &state, &buffer, |enc| {
                    enc.direct_draw_primitives(TRIANGLE, 0, 3);
                });
            }),
            done
        );
        assert_eq!(texels(), every(green));

        // A loaded pass with no draw keeps what was stored.
        assert_eq!(run(&made(), &pass(&target, 1), |_| {}), done);
        assert_eq!(texels(), every(green));

        // A pass with a visibility result buffer, its set counted nowhere, draws over its cleared
        // target with no mode enabled, and the buffer's bytes stay as they were.
        let results = device.new_buffer_of_length(on, 16, 0);
        let results = results.expect("never a raise").expect("a buffer");
        // SAFETY: the Shared buffer's contents are mapped, 16 bytes long.
        unsafe { results.contents().as_ptr::<u8>().write_bytes(0xa5, 16) };
        let passes = counted(Unbuilt::RenderPass.code());
        let kept = pass(&target, 2);
        kept.set_pass(&PassSet {
            visibility_result_buffer: Some(Some(&results)),
            ..PassSet::default()
        });
        assert_eq!(counted(Unbuilt::RenderPass.code()), passes);
        let d = kept.rt_pass().expect("rt's descriptor");
        assert!(d.visibility_result_buffer.is_some());
        assert_eq!(
            run(&made(), &kept, |enc| {
                enc.direct_set_visibility_result_mode(0, 8);
                encode_bound(enc, &state, &buffer, |enc| {
                    enc.direct_draw_primitives(TRIANGLE, 0, 3);
                });
            }),
            done
        );
        assert_eq!(texels(), every(green));
        // SAFETY: as above; the command buffer has completed.
        let bytes = unsafe { std::slice::from_raw_parts(results.contents().as_ptr::<u8>(), 16) };
        assert_eq!(bytes, [0xa5; 16]);

        // `Counting` at offset 0 and `Boolean` at offset 8, each over a draw of the whole target,
        // 16 samples: the pass writes 16 at 0 and a value other than 0 at 8.
        let result = |at: usize| {
            // SAFETY: as above; the command buffer has completed.
            let bytes =
                unsafe { std::slice::from_raw_parts(results.contents().as_ptr::<u8>(), 16) };
            u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
        };
        let draws = |enc: &mut RtRenderEncoder| {
            enc.direct_set_pipeline(Some(&state));
            enc.direct_set_vertex_buffer(Some(&buffer), 0, 0);
            enc.direct_set_visibility_result_mode(2, 0);
            enc.direct_draw_primitives(TRIANGLE, 0, 3);
            enc.direct_set_visibility_result_mode(1, 8);
            enc.direct_draw_primitives(TRIANGLE, 0, 3);
        };
        assert_eq!(run(&made(), &kept, draws), done);
        assert_eq!(texels(), every(green));
        assert_eq!(result(0), 16);
        assert_ne!(result(8), 0);

        // A pass of `Accumulate` adds the `Counting` result into the low 32 bits of the word at
        // its offset, its high 32 bits kept, and ORs the `Boolean` one into its word, with no gap
        // counted; the draws draw.
        let held = [0x7_0000_0005_u64, 1 << 63];
        // SAFETY: as above; no command buffer is in flight, and the buffer holds 16 bytes.
        unsafe { (results.contents().as_ptr::<u64>()).copy_from_nonoverlapping(held.as_ptr(), 2) };
        let accumulated = pass(&target, 2);
        accumulated.set_pass(&PassSet {
            visibility_result_buffer: Some(Some(&results)),
            visibility_result_type: Some(1),
            ..PassSet::default()
        });
        let gaps = counted(RtRefusal::Gap.code());
        assert_eq!(run(&made(), &accumulated, draws), done);
        assert_eq!(counted(RtRefusal::Gap.code()), gaps);
        assert_eq!(texels(), every(green));
        assert_eq!(result(0), 0x7_0000_0005 + 16);
        assert_eq!(result(8) >> 63, 1, "the Boolean word's bit 63 kept");
        assert_ne!(result(8), 1 << 63, "the Boolean result ORed in");

        // A visibility result type Metal has none of: Metal's refusal at the encoder's creation,
        // nil, counted.
        let unknown = pass(&target, 2);
        unknown.set_pass(&PassSet {
            visibility_result_type: Some(2),
            ..PassSet::default()
        });
        let before = counted(metal);
        assert!(made().new_render_encoder_direct(&unknown).is_none());
        assert_eq!(counted(metal), before + 1);

        // Passes Metal refuses: an unknown load action, and a pass of no attachment at its
        // default size and sample count of 0. Nil, counted.
        let before = counted(metal);
        assert!(made().new_render_encoder_direct(&pass(&target, 7)).is_none());
        let empty = platform.new_render_pass_descriptor();
        assert!(made().new_render_encoder_direct(&empty).is_none());
        assert_eq!(counted(metal), before + 2);

        // A pass of no attachment with a size and a sample count runs, and leaves the target as
        // it was.
        empty.set_pass(&PassSet {
            render_target_width: Some(4),
            render_target_height: Some(4),
            default_raster_sample_count: Some(1),
            ..PassSet::default()
        });
        assert_eq!(run(&made(), &empty, |_| {}), done);
        assert_eq!(counted(metal), before + 2);
        assert_eq!(texels(), every(green));

        // What rt has no form of, what Metal's validation stops, and what records nothing; the
        // draws stopped draw nothing over the cleared target.
        let (unbuilt, pass_unbuilt) = (Unbuilt::RenderCommand.code(), Unbuilt::RenderPass.code());
        let (before, unbuilt_before, pass_before) =
            (counted(metal), counted(unbuilt), counted(pass_unbuilt));
        let scale = Unbuilt::TessellationFactorScale.code();
        let scale_before = counted(scale);
        let gap = RtRefusal::Gap.code();
        let gap_before = counted(gap);
        let commands = made();
        let mut encoder = commands
            .new_render_encoder_direct(&pass(&target, 2))
            .expect("a render encoder");
        assert_eq!(encoder.tile_width(), 0);
        assert_eq!(encoder.tile_height(), 0);
        let mut answers = Vec::new();
        macro_rules! step {
            ($call:expr) => {{
                $call;
                answers.push(encoder.take_refused());
            }};
        }
        step!(encoder.direct_draw_primitives(TRIANGLE, 0, 3));
        step!(encoder.direct_set_pipeline(Some(&state)));
        step!(encoder.direct_set_vertex_buffer(Some(&buffer), 0, 0));
        step!(encoder.direct_draw_primitives(9, 0, 3));
        step!(encoder.direct_draw_primitives_instances(TRIANGLE, 0, 3, 1 << 32));
        step!(encoder.direct_set_cull_mode(7));
        step!(encoder.direct_set_vertex_buffers(
            u64::MAX,
            1,
            std::iter::once((Some(&buffer), 0)),
        ));
        // In a pass without a visibility result buffer: Metal's refusal.
        step!(encoder.direct_set_visibility_result_mode(1, 0));
        step!(encoder.direct_set_line_width(2.0));
        step!(encoder.direct_set_alpha_test_ref(0.5));
        step!(encoder.direct_set_visibility_result_mode(0, 0));
        step!(encoder.direct_set_line_width(1.0));
        step!(encoder.direct_set_primitive_restart_enabled(true));
        step!(encoder.direct_use_resources(
            "useResources:count:usage:",
            1,
            std::iter::once(None),
        ));
        step!(encoder.direct_use_resources(
            "useResources:count:usage:stages:",
            8,
            std::iter::once(Some(ResourceRef::Buffer(&buffer))),
        ));
        step!(encoder.direct_set_tessellation_scale(2.0));
        step!(encoder.direct_set_tessellation_scale(1.0));
        step!(encoder.direct_set_pipeline(None));
        step!(encoder.direct_draw_primitives(TRIANGLE, 0, 3));
        step!(encoder.direct_end_encoding());
        step!(encoder.direct_set_blend_color(0.0, 0.0, 0.0, 0.0));
        assert_eq!(counted(metal), before + 9);
        assert_eq!(counted(unbuilt), unbuilt_before + 1);
        assert_eq!(counted(gap), gap_before);
        assert_eq!(counted(pass_unbuilt), pass_before + 2);
        assert_eq!(counted(scale), scale_before + 1);
        // Each command answers whether rt recorded it: refused where it stopped, each stop
        // counted above (the tile size's two are no commands'), recorded otherwise.
        let refused = answers.iter().filter(|&&n| n != 0).count();
        assert_eq!(refused, 9 + 1 + 1, "{answers:?}");
        assert_eq!(answers.iter().copied().sum::<u32>(), 9 + 1 + 1, "{answers:?}");
        let last = answers.len() - 1;
        assert_eq!(
            (answers[0], answers[1], answers[last - 1], answers[last]),
            (1, 0, 0, 1),
            "a draw with no pipeline state, the state, endEncoding, a command after it"
        );
        assert_eq!(commands.commit(on), Ok(()));
        assert_eq!(commands.wait_until_completed(on), Ok(()));
        assert_eq!(commands.status(), done);
        assert_eq!(texels(), every(red));
    }

    /// A declaration of no usage (`useResources:` of 0, in each form) declares nothing and is no
    /// refusal, as the compute encoder's (`super::compute`'s docs, "No usage"), where a usage
    /// with a bit past sample is Metal's refusal, counted; the draw after either draws, as does
    /// one after `useHeaps:` in each form, and the command buffer keeps a heap it uses until it
    /// retires.
    #[test]
    fn a_declaration_of_no_usage_is_no_refusal_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let done = CommandBufferStatus::COMPLETED;
        let metal = RtRefusal::Refused.code();
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let vertices = triangle(&device);
        let target = device.new_texture(
            on,
            &platform.texture_descriptor(&TextureDesc {
                width: 4,
                height: 4,
                usage: 5,
                ..TextureDesc::default()
            }),
        );
        let target = target.expect("never a raise").expect("a render target");
        let texels = || {
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let green: [u8; 64] = std::array::from_fn(|i| [0, 255, 0, 255][i % 4]);
        for (usage, refused) in [(0, 0), (8, 1)] {
            let before = counted(metal);
            // Cleared to red, then drawn green.
            let status = run(&made(), &pass(&target, 2), |enc| {
                enc.direct_use_resources(
                    "useResources:count:usage:",
                    usage,
                    std::iter::once(Some(ResourceRef::Buffer(&vertices))),
                );
                enc.direct_use_resources(
                    "useResources:count:usage:stages:",
                    usage,
                    std::iter::once(Some(ResourceRef::Buffer(&vertices))),
                );
                encode_bound(enc, &state, &vertices, |enc| {
                    enc.direct_draw_primitives(TRIANGLE, 0, 3);
                });
            });
            assert_eq!(status, done, "{usage}");
            assert_eq!(counted(metal), before + 2 * refused, "{usage}");
            assert_eq!(texels(), green, "{usage}");
        }
        // `useHeaps:` in each form is rt's `use_heap` of each heap but nil, which records nothing:
        // the draw after it draws, and nothing is refused.
        let placed = || device.rt().counters().gauges().shared_placed_bytes;
        let unheaped = placed();
        let heap = device.new_heap(&HeapDesc {
            size: 0x10000,
            heap_type: 0,
            options: vec![OptionSet::ResourceOptions(0)],
            pinned_gpu_address: None,
            pin_block: None,
        });
        let heap = heap.expect("never a raise").heap.expect("a heap");
        // The Shared block the heap holds.
        let len = placed() - unheaped;
        assert!(len >= 0x10000, "the heap's block is {len} bytes");
        let heaps = [Some(&heap), None];
        let before = counted(metal);
        let status = run(&made(), &pass(&target, 2), |enc| {
            enc.direct_use_heaps("useHeaps:count:", heaps.iter().copied());
            enc.direct_use_heaps("useHeaps:count:stages:", heaps.iter().copied());
            encode_bound(enc, &state, &vertices, |enc| {
                enc.direct_draw_primitives(TRIANGLE, 0, 3);
            });
        });
        assert_eq!(status, done);
        assert_eq!(counted(metal), before);
        assert_eq!(texels(), green);
        // A command buffer that uses the heap keeps its block until it retires, whatever reaches
        // the heap: held in flight behind a wait, it keeps the block once the heap is gone, and
        // gives it back as it completes.
        use crate::core::platform::event::{EventRef, SharedEvent as _};
        use crate::core::platform::os::clock::Clock as _;
        let shared = device.new_shared_event().expect("a shared event");
        let held = made();
        assert_eq!(held.encode_wait(Some(EventRef::Shared(&shared)), 1), Ok(()));
        let mut encoder = held
            .new_render_encoder_direct(&pass(&target, 2))
            .expect("a render encoder");
        encoder.direct_use_heaps("useHeaps:count:", heaps.iter().copied());
        encoder.direct_end_encoding();
        assert_eq!(encoder.take_refused(), 0);
        drop(encoder);
        assert_eq!(held.commit(on), Ok(()));
        let with_heap = placed();
        drop(heap);
        assert_eq!(
            placed(),
            with_heap,
            "the heap's block, kept by the command buffer in flight"
        );
        assert_eq!(shared.set_signaled_value(1), Ok(()));
        assert_eq!(held.wait_until_completed(on), Ok(()));
        let clock = crate::os::OsClock::new();
        let start = clock.now_mono();
        while placed() + len > with_heap {
            let waited = clock.now_mono().saturating_duration_since(start);
            assert!(
                waited.as_secs() < 10,
                "the heap's block given back at the end"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Sets `state`, `points` at vertex buffer 0 and `factors` as the tessellation factor buffer
    /// on `enc`, then runs `draw`.
    fn encode_patched(
        enc: &mut RtRenderEncoder,
        state: &RtObj<RtRenderPipeline>,
        points: &RtObj<RtBuffer>,
        factors: &RtObj<RtBuffer>,
        draw: impl FnOnce(&mut RtRenderEncoder),
    ) {
        enc.direct_set_pipeline(Some(state));
        enc.direct_set_vertex_buffer(Some(points), 0, 0);
        enc.direct_set_tessellation_factor_buffer(Some(factors), 0, 0);
        draw(enc);
    }

    /// Sets `state` and `vertices` at vertex buffer 0 on `enc`, then runs `draw`.
    fn encode_bound(
        enc: &mut RtRenderEncoder,
        state: &RtObj<RtRenderPipeline>,
        vertices: &RtObj<RtBuffer>,
        draw: impl FnOnce(&mut RtRenderEncoder),
    ) {
        enc.direct_set_pipeline(Some(state));
        enc.direct_set_vertex_buffer(Some(vertices), 0, 0);
        draw(enc);
    }

    /// Indirect draws of primitives, indexed primitives and patches each draw what the arguments
    /// written into their buffer say, read at the draw's offset as the draw runs: a vertex start,
    /// an index start and a base vertex, a patch start. Arguments of no vertices or patches draw
    /// nothing. Through a patch index buffer, the patch at the draw's position is the one the
    /// `uint` there names, read past the buffer's offset. An offset off a multiple of 4 is Metal's
    /// refusal (`Refusal::IndirectOffset`), and so is a patch index buffer's
    /// (`Refusal::PatchIndexBufferOffset`); one without the arguments' bytes after it is rt's
    /// refusal on a rule of its own (`Refusal::IndirectArgumentsPastEnd`); each is counted and
    /// draws nothing. None is counted unbuilt or as a gap.
    #[test]
    fn indirect_draws_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let done = CommandBufferStatus::COMPLETED;
        let (metal, gap) = (RtRefusal::Refused.code(), RtRefusal::Gap.code());
        let (unbuilt, ours) = (Unbuilt::RenderCommand.code(), RtRefusal::Ours.code());
        let before = (
            counted(metal),
            counted(gap),
            counted(unbuilt),
            counted(ours),
        );
        let target = device.new_texture(
            on,
            &platform.texture_descriptor(&TextureDesc {
                width: 4,
                height: 4,
                usage: 5,
                ..TextureDesc::default()
            }),
        );
        let target = target.expect("never a raise").expect("a render target");
        // Each draw's texels, in a pass of its own that clears the target to opaque red.
        let drawn = |encode: &dyn Fn(&mut RtRenderEncoder)| {
            assert_eq!(run(&made(), &pass(&target, 2), encode), done);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (red, green, blue) = ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]);

        // Vertices 0 to 2 a green triangle over the target, 3 to 5 a blue one; indices 5, 5, 5
        // (one vertex thrice, which draws no pixel), then 0, 1, 2.
        let color = function(&device, COLOR, "render_color");
        let state = &vdesc_state(&device, &color);
        let triangles = &shared(&device, &vertices(&[green, blue]));
        let index_bytes: Vec<u8> = [5u16, 5, 5, 0, 1, 2]
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        let indices = &shared(&device, &index_bytes);
        // A word no draw reads; at byte 4 `MTLDrawPrimitivesIndirectArguments` of 3 vertices from
        // vertex 3 (vertex count, instance count, vertex start, base instance); at byte 20 the
        // same of no vertices; at byte 36 `MTLDrawIndexedPrimitivesIndirectArguments` of 3
        // indices from index 3 with a base vertex of 3 (index count, instance count, index start,
        // base vertex, base instance). 56 bytes.
        let arguments = &shared(
            &device,
            &words(&[0xeeee_eeee, 3, 1, 3, 0, 0, 1, 0, 0, 3, 1, 3, 3, 0]),
        );
        let draw = move |offset: u64| {
            move |enc: &mut RtRenderEncoder| {
                encode_bound(enc, state, triangles, |enc| {
                    enc.direct_draw_primitives_indirect(TRIANGLE, arguments, offset);
                });
            }
        };
        assert_eq!(drawn(&draw(4)), every(blue));
        assert_eq!(drawn(&draw(20)), every(red));
        assert_eq!(
            drawn(&|enc| {
                encode_bound(enc, state, triangles, |enc| {
                    enc.direct_draw_indexed_primitives_indirect(
                        TRIANGLE, 0, indices, 0, arguments, 36,
                    );
                });
            }),
            every(blue)
        );
        assert_eq!(counted(metal), before.0);

        // An offset 2 bytes past a multiple of 4 (Metal's refusal), and one 12 bytes before the
        // buffer's end (rt's own).
        assert_eq!(counted(ours), before.3);
        assert_eq!(drawn(&draw(2)), every(red));
        assert_eq!(drawn(&draw(44)), every(red));
        assert_eq!(counted(ours), before.3 + 1);
        assert_eq!(counted(metal), before.0 + 1);

        // Patch 0's control points all (0, 0), which draws no pixel; patch 1's a triangle over
        // the target. Factors of 1 (`half`, edges and inside) for every patch, Metal's default
        // step function reading the first patch's for each.
        let tess = function(&device, TESS, "render_tess");
        let mut desc = FullRenderPipelineDesc::new(&tess, Some(&color));
        desc.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 70,
                ..ColorAttachmentDesc::default()
            },
        )];
        let patches = device.new_render_pipeline_state_full(&desc);
        let patches = &patches.expect("a render state").expect("a render state");
        let mut point_bytes = vec![0u8; 24];
        for (x, y) in [(-1.0f32, -1.0f32), (3.0, -1.0), (-1.0, 3.0)] {
            point_bytes.extend_from_slice(&x.to_le_bytes());
            point_bytes.extend_from_slice(&y.to_le_bytes());
        }
        let points = &shared(&device, &point_bytes);
        let factors = &shared(&device, &words(&[0x3c00_3c00, 0x3c00_3c00]));
        // A word no draw reads; at byte 4 `MTLDrawPatchIndirectArguments` of 1 patch from patch 1
        // (patch count, instance count, patch start, base instance); at byte 20 of no patches.
        let patch_arguments = &shared(&device, &words(&[0xeeee_eeee, 1, 1, 1, 0, 0, 1, 1, 0]));
        // Patch indices: a word no draw reads, then patch 0 and patch 1.
        let patch_indices = &shared(&device, &words(&[0xeeee_eeee, 0, 1]));
        // The draw of the arguments at `offset`, through the patch indices from byte `indexed`.
        let patch_draw = move |offset: u64, indexed: Option<u64>| {
            move |enc: &mut RtRenderEncoder| {
                encode_patched(enc, patches, points, factors, |enc| {
                    enc.direct_draw_patches_indirect(
                        3,
                        indexed.map(|_| patch_indices),
                        indexed.unwrap_or(0),
                        patch_arguments,
                        offset,
                    );
                });
            }
        };
        assert_eq!(drawn(&patch_draw(4, None)), every(blue));
        assert_eq!(drawn(&patch_draw(20, None)), every(red));
        // The patch at position 1 through the patch indices: the word at byte 4 names patch 0,
        // the one at byte 8 patch 1.
        assert_eq!(drawn(&patch_draw(4, Some(0))), every(red));
        assert_eq!(drawn(&patch_draw(4, Some(4))), every(blue));
        assert_eq!(counted(metal), before.0 + 1);
        // Patch indices at an offset off a multiple of 4.
        assert_eq!(drawn(&patch_draw(4, Some(2))), every(red));
        assert_eq!(counted(metal), before.0 + 2);
        assert_eq!(counted(gap), before.1);
        assert_eq!(counted(ours), before.3 + 1);
        assert_eq!(counted(unbuilt), before.2);
    }

    /// Indexed patch draws (`drawIndexedPatches:...`), direct and indirect, through a state of a
    /// control-point index type: control point `j` of a patch is the vertex the index at
    /// `patch_id * 3 + j` of the control-point index buffer names, read past the buffer's offset
    /// as the state's index type, and `patch_id` is the `uint` at the patch's position in the
    /// patch index buffer where the draw has one, its position where not. Each draws what a patch
    /// draw of the vertices so named draws. Metal's refusals, each counted and drawing nothing: an
    /// indexed patch draw through a state of no control-point index type, a patch draw through a
    /// state of one, and an index buffer at an offset off a multiple of its index's size, 4 for
    /// patch indices. None is counted unbuilt, as a gap or as rt's own refusal.
    #[test]
    fn indexed_patch_draws_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let done = CommandBufferStatus::COMPLETED;
        let (metal, gap) = (RtRefusal::Refused.code(), RtRefusal::Gap.code());
        let (unbuilt, ours) = (Unbuilt::RenderCommand.code(), RtRefusal::Ours.code());
        let before = [metal, gap, unbuilt, ours].map(counted);
        let target = device.new_texture(
            on,
            &platform.texture_descriptor(&TextureDesc {
                width: 4,
                height: 4,
                usage: 5,
                ..TextureDesc::default()
            }),
        );
        let target = target.expect("never a raise").expect("a render target");
        // Each draw's texels, in a pass of its own that clears the target to opaque black: blue
        // where a triangle facing front covers it, red where one facing back does.
        let opaque = ClearColor {
            alpha: 1.0,
            ..ClearColor::default()
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (black, red, blue) = ([0, 0, 0, 255], [255, 0, 0, 255], [0, 0, 255, 255]);

        // States of `render_tess_bump_cp` and `render_tess_facing` whose vertex descriptor reads
        // each control point's `float2` from vertex buffer 0, stepping per patch control point:
        // of the control-point index types `None`, `UInt16` and `UInt32`.
        let vertex = function(&device, BUMP, "render_tess_bump_cp");
        let facing = function(&device, BUMP, "render_tess_facing");
        let state = |control_point_index_type: u64| {
            let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&facing));
            desc.vertex_descriptor = Some(VertexDesc {
                layouts: vec![BufferLayoutDesc {
                    buffer_index: 0,
                    stride: 8,
                    step_function: 4,
                    step_rate: 1,
                }],
                attributes: vec![AttributeDesc {
                    attribute_index: 0,
                    format: 29,
                    offset: 0,
                    buffer_index: 0,
                }],
            });
            desc.colors = vec![(
                0,
                ColorAttachmentDesc {
                    pixel_format: 70,
                    ..ColorAttachmentDesc::default()
                },
            )];
            desc.tessellation = TessellationDesc {
                control_point_index_type,
                ..TessellationDesc::default()
            };
            let state = device.new_render_pipeline_state_full(&desc);
            state.expect("a render state").expect("a render state")
        };
        let (plain, short, long) = (&state(0), &state(1), &state(2));
        // Vertices 0 to 2 at (0, 0), which draw no pixel; 3 to 5 a triangle over the target.
        // Factors of 1 (`half`, edges and inside) for every patch, Metal's default step function
        // reading the first patch's for each.
        let mut point_bytes = vec![0u8; 24];
        for (x, y) in [(-1.0f32, -1.0f32), (3.0, -1.0), (-1.0, 3.0)] {
            point_bytes.extend_from_slice(&x.to_le_bytes());
            point_bytes.extend_from_slice(&y.to_le_bytes());
        }
        let points = &shared(&device, &point_bytes);
        let factors = &shared(&device, &words(&[0x3c00_3c00, 0x3c00_3c00]));
        // Control-point indices, an index no draw reads, then for patches 0, 1 and 2 vertices
        // 3, 4, 5; 0, 0, 0; and 3, 4, 5 again: 16-bit ones from byte 2, 32-bit ones from byte 4.
        let listed = [0u16, 3, 4, 5, 0, 0, 0, 3, 4, 5];
        let halves: Vec<u8> = listed.iter().flat_map(|i| i.to_le_bytes()).collect();
        let short_indices = &shared(&device, &halves);
        let long_indices = &shared(&device, &words(&listed.map(u32::from)));
        // Patch indices: patch 1, then patch 2.
        let patch_indices = &shared(&device, &words(&[1, 2]));
        let drawn = |s: &RtObj<RtRenderPipeline>, draw: &dyn Fn(&mut RtRenderEncoder)| {
            let status = run(&made(), &pass_cleared(&target, 2, opaque), |enc| {
                encode_patched(enc, s, points, factors, draw);
            });
            assert_eq!(status, done);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };

        // A patch draw of patch 1 through the state of no index type draws vertices 3 to 5, the
        // draw every other one is held to; one of patch 0 draws vertices 0 to 2, no pixel; and
        // one of the patch at position 0 through the patch indices draws patch 1.
        let patches = |patch_start: u64, through: bool| {
            move |enc: &mut RtRenderEncoder| {
                enc.direct_draw_patches(
                    3,
                    patch_start,
                    1,
                    through.then_some(patch_indices),
                    0,
                    1,
                    0,
                );
            }
        };
        let triangle = drawn(plain, &patches(1, false));
        assert!(
            triangle == every(blue) || triangle == every(red),
            "the triangle over the target, facing one way: {triangle:?}"
        );
        assert_eq!(drawn(plain, &patches(0, false)), every(black));
        assert_eq!(drawn(plain, &patches(0, true)), triangle);

        // Indexed patch draws of one patch from `patch_start`, through the 32-bit indices where
        // `long` (else the 16-bit ones) from byte `offset`, and the patch indices from byte
        // `patch_offset` where given.
        let indexed = |patch_start: u64, (long, offset): (bool, u64), patch_offset: Option<u64>| {
            move |enc: &mut RtRenderEncoder| {
                enc.direct_draw_indexed_patches(
                    3,
                    patch_start,
                    1,
                    patch_offset.map(|_| patch_indices),
                    patch_offset.unwrap_or(0),
                    if long { long_indices } else { short_indices },
                    offset,
                    1,
                    0,
                );
            }
        };
        let (shorts, longs) = ((false, 2), (true, 4));
        // Patch 0 through the indices is vertices 3 to 5, and patch 1 vertices 0 to 2.
        assert_eq!(drawn(short, &indexed(0, shorts, None)), triangle);
        assert_eq!(drawn(short, &indexed(1, shorts, None)), every(black));
        assert_eq!(drawn(long, &indexed(0, longs, None)), triangle);
        // Through the patch indices: the patch at position 0 is patch 1 (from byte 0) or patch 2
        // (from byte 4), and the one at position 1 patch 2 (from byte 0).
        assert_eq!(drawn(short, &indexed(0, shorts, Some(0))), every(black));
        assert_eq!(drawn(short, &indexed(0, shorts, Some(4))), triangle);
        assert_eq!(drawn(long, &indexed(1, longs, Some(0))), triangle);
        assert_eq!([metal, gap, unbuilt, ours].map(counted), before);

        // A word no draw reads; at byte 4 `MTLDrawPatchIndirectArguments` of 1 patch from patch 0
        // (patch count, instance count, patch start, base instance); at byte 20 of no patches.
        let arguments = &shared(&device, &words(&[0xeeee_eeee, 1, 1, 0, 0, 0, 1, 1, 0]));
        let indirect = |(long, offset): (bool, u64), patch_offset: Option<u64>, at: u64| {
            move |enc: &mut RtRenderEncoder| {
                enc.direct_draw_indexed_patches_indirect(
                    3,
                    patch_offset.map(|_| patch_indices),
                    patch_offset.unwrap_or(0),
                    if long { long_indices } else { short_indices },
                    offset,
                    arguments,
                    at,
                );
            }
        };
        assert_eq!(drawn(short, &indirect(shorts, None, 4)), triangle);
        assert_eq!(drawn(short, &indirect(shorts, None, 20)), every(black));
        assert_eq!(drawn(long, &indirect(longs, Some(0), 4)), every(black));
        assert_eq!(drawn(long, &indirect(longs, Some(4), 4)), triangle);
        assert_eq!([metal, gap, unbuilt, ours].map(counted), before);

        // Metal's refusals: indexed patch draws through the state of no index type, a patch draw
        // through a state of one, 16-bit indices from an odd byte, 32-bit ones from byte 2, and
        // patch indices from byte 2.
        let refused: [(&RtObj<RtRenderPipeline>, Box<dyn Fn(&mut RtRenderEncoder) + '_>); 6] = [
            (plain, Box::new(indexed(0, shorts, None))),
            (plain, Box::new(indirect(shorts, None, 4))),
            (short, Box::new(patches(1, false))),
            (short, Box::new(indexed(0, (false, 1), None))),
            (long, Box::new(indexed(0, (true, 2), None))),
            (long, Box::new(indirect(longs, Some(2), 4))),
        ];
        let n = refused.len().to_u64();
        for (s, draw) in refused {
            assert_eq!(drawn(s, &*draw), every(black));
        }
        let [m, g, u, o] = before;
        assert_eq!([metal, gap, unbuilt, ours].map(counted), [m + n, g, u, o]);
    }

    /// A pass of a render target array length of 2 from slice 0 of a 2D array texture of 2
    /// slices clears and stores both slices, and a draw whose vertex function writes no
    /// `[[render_target_array_index]]` renders into slice 0 alone. The length is counted nowhere.
    /// A length of 2 from the texture's last slice, which leaves the pass no second slice, is
    /// Metal's refusal (`Refusal::AttachmentPlace`, which Metal's validation layer refuses on an
    /// M3 Max, as metal2vulkan measured): nil, counted as Metal's, not as rt's own.
    #[test]
    fn a_layered_pass_renders_each_slice_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let done = CommandBufferStatus::COMPLETED;
        let (metal, ours, unbuilt) = (
            RtRefusal::Refused.code(),
            RtRefusal::Ours.code(),
            Unbuilt::RenderPass.code(),
        );
        let before = (counted(ours), counted(unbuilt), counted(metal));
        // `MTLTextureType2DArray` of 2 slices, `RGBA8Unorm`, shader read and render target usage.
        let target = device.new_texture(
            on,
            &platform.texture_descriptor(&TextureDesc {
                texture_type: 3,
                array_length: 2,
                width: 4,
                height: 4,
                usage: 5,
                ..TextureDesc::default()
            }),
        );
        let target = target.expect("never a raise").expect("a render target");
        let texels = |slice: u32| {
            let mut texels = [0u8; 64];
            let region = rt::Region {
                origin: [0; 3],
                size: [4, 4, 1],
            };
            let read = target.rt().get_bytes(&mut texels, 16, 64, region, 0, slice);
            read.expect("the slice's texels");
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (red, green, blue) = ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]);
        // A pass of `slice` of the target as colour attachment 0, cleared to `clear` and stored,
        // of render target array length `layers`.
        let layered = |slice: u64, clear: ClearColor, layers: u64| {
            let pass = RtObj::new(PassFields::default());
            let set = ColorAttachmentSet {
                texture: Some(Some(&target)),
                slice: Some(slice),
                load_action: Some(2),
                store_action: Some(1),
                clear_color: Some(clear),
                ..ColorAttachmentSet::default()
            };
            assert_eq!(pass.set_color_attachment(on, 0, &set), Ok(()));
            pass.set_pass(&PassSet {
                render_target_array_length: Some(layers),
                ..PassSet::default()
            });
            pass
        };
        let opaque = |red, green, blue| ClearColor {
            red,
            green,
            blue,
            alpha: 1.0,
        };

        // Slice 1 alone, cleared blue.
        assert_eq!(
            run(&made(), &layered(1, opaque(0.0, 0.0, 1.0), 0), |_| {}),
            done
        );
        assert_eq!(texels(1), every(blue));

        // Both slices from slice 0, cleared red, and a green triangle into slice 0.
        let state = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let buffer = triangle(&device);
        assert_eq!(
            run(&made(), &layered(0, opaque(1.0, 0.0, 0.0), 2), |enc| {
                encode_bound(enc, &state, &buffer, |enc| {
                    enc.direct_draw_primitives(TRIANGLE, 0, 3);
                });
            }),
            done
        );
        assert_eq!(texels(0), every(green));
        assert_eq!(texels(1), every(red));
        assert_eq!(counted(unbuilt), before.1);

        // Two slices from slice 1, the last.
        assert_eq!(counted(metal), before.2);
        assert!(
            made()
                .new_render_encoder_direct(&layered(1, opaque(1.0, 0.0, 0.0), 2))
                .is_none()
        );
        assert_eq!((counted(metal), counted(ours)), (before.2 + 1, before.0));
    }

    /// A pass whose colour attachment, a 4-sample texture, resolves into its resolve texture
    /// leaves the cleared colour there, as Metal's resolve does; one that resolves with no
    /// resolve texture is Metal's refusal, nil and counted.
    #[test]
    fn a_pass_resolves_into_its_resolve_texture_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let texture = |desc: TextureDesc| {
            let made = device.new_texture(on, &platform.texture_descriptor(&desc));
            made.expect("never a raise").expect("a texture")
        };
        // `MTLTextureType2DMultisample` of 4 samples, render target usage and Private storage.
        let samples = texture(TextureDesc {
            texture_type: 4,
            sample_count: 4,
            width: 4,
            height: 4,
            usage: 4,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        });
        let resolved = texture(TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        });
        // A cleared pass of `samples` with store action `store` (opaque red), resolving into
        // `into`.
        let pass = |store: u64, into: Option<&RtObj<RtTexture>>| {
            let pass = RtObj::new(PassFields::default());
            let set = ColorAttachmentSet {
                texture: Some(Some(&samples)),
                resolve_texture: Some(into),
                load_action: Some(2),
                store_action: Some(store),
                clear_color: Some(ClearColor {
                    red: 1.0,
                    alpha: 1.0,
                    ..ClearColor::default()
                }),
                ..ColorAttachmentSet::default()
            };
            assert_eq!(pass.set_color_attachment(on, 0, &set), Ok(()));
            pass
        };
        let resolve = 2;
        let done = CommandBufferStatus::COMPLETED;
        assert_eq!(
            run(&made(), &pass(resolve, Some(&resolved)), |_| {}),
            done
        );
        let mut texels = [0u8; 64];
        resolved.read_pixels(&mut texels, 16);
        let red: [u8; 64] = std::array::from_fn(|i| [255, 0, 0, 255][i % 4]);
        assert_eq!(texels, red);

        let metal = RtRefusal::Refused.code();
        let before = counted(metal);
        assert!(
            made()
                .new_render_encoder_direct(&pass(resolve, None))
                .is_none()
        );
        assert_eq!(counted(metal), before + 1);
    }

    /// The counts of rt's precision notes in the process's degradation counts, by code
    /// (`super::super::precision`).
    fn note_counts() -> Vec<(String, u64)> {
        (crate::answer::degradation_counts().into_iter())
            .filter(|(code, _)| code.starts_with("metal2vulkan-degrade-"))
            .collect()
    }

    /// What `after` counts more than `before` ([`note_counts`]), by code.
    fn rise(before: &[(String, u64)], after: &[(String, u64)]) -> Vec<(String, u64)> {
        (after.iter())
            .map(|(code, n)| {
                let was = (before.iter())
                    .find(|(c, _)| c == code)
                    .map_or(0, |&(_, n)| n);
                (code.clone(), n - was)
            })
            .filter(|&(_, n)| n > 0)
            .collect()
    }

    /// `make`'s object, whose make raised the note counts by its own notes (`notes` of it), one
    /// each, and by nothing else.
    fn made_with<T>(
        make: impl FnOnce() -> T,
        notes: impl FnOnce(&T) -> Vec<rt::PrecisionNote>,
    ) -> T {
        let before = note_counts();
        let made = make();
        let mut own: Vec<(String, u64)> = (notes(&made).into_iter())
            .map(|note| (note.code().to_owned(), 1))
            .collect();
        own.sort();
        own.dedup();
        assert_eq!(rise(&before, &note_counts()), own);
        made
    }

    /// rt's precision notes of what the device makes are counted at each make, each under rt's
    /// code of it, the first of each code with its line (`super::super::precision`), and none at
    /// a draw or a dispatch: a sampler state that reads an opaque-black border, a depth-stencil
    /// state that tests and writes depth, a render pipeline state, a compute pipeline state whose
    /// kernel writes a texture it does not read, and a block-compressed texture (where the device
    /// makes one) each count their own notes once, at their make; three draws under those states
    /// and three dispatches of that kernel count none, and the pass of the draws, which clears its
    /// RGBA8Unorm target, counts its note once, at its encoder's make; and a pass that clears and
    /// resolves counts both its notes at each encoder made of it.
    #[test]
    fn precision_notes_are_counted_at_each_make_and_never_at_a_draw_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let done = CommandBufferStatus::COMPLETED;
        let texture = |desc: TextureDesc| {
            let made = device.new_texture(on, &platform.texture_descriptor(&desc));
            made.expect("never a raise")
        };
        let texture_notes = |t: &Option<RtObj<RtTexture>>| -> Vec<rt::PrecisionNote> {
            t.iter().filter_map(|t| t.rt().precision_note()).collect()
        };

        // `MTLSamplerAddressModeClampToBorderColor` and `MTLSamplerBorderColorOpaqueBlack`.
        let border = SamplerDesc {
            s_address_mode: Some(5),
            border_color: Some(1),
            ..SamplerDesc::default()
        };
        let sampler = made_with(
            || {
                let made = device.new_sampler_state(&border).expect("never a raise");
                made.expect("a sampler state")
            },
            |s| s.rt().precision_note().into_iter().collect(),
        );
        let border = rt::PrecisionNote::SwizzledOpaqueBlackBorder;
        assert_eq!(sampler.rt().precision_note(), Some(border));
        // `MTLCompareFunctionLess`, writing depth.
        let tested = DepthStencilDesc {
            depth_compare_function: Some(1),
            depth_write_enabled: Some(true),
            ..DepthStencilDesc::default()
        };
        let depth = made_with(
            || {
                let made = device.new_depth_stencil_state(&tested);
                made.expect("never a raise").expect("a depth-stencil state")
            },
            |d| d.precision_note().into_iter().collect(),
        );
        let denormals = rt::PrecisionNote::DepthDenormals;
        assert_eq!(depth.precision_note(), Some(denormals));
        let fragment = function(&device, COLOR, "render_color");
        let state = made_with(
            || vdesc_state(&device, &fragment),
            |s| s.rt().precision_notes(),
        );
        let kernel = function(&device, TEXWRITE, "tex_write");
        let tex_write = made_with(
            || {
                let made = device.new_compute_pipeline_state_for_function(Some(&kernel));
                made.expect("a compute state").expect("a compute state")
            },
            |s| s.rt().precision_notes(),
        );
        let packs = rt::PrecisionNote::DevicePackConversion;
        assert!(tex_write.rt().precision_notes().contains(&packs));
        // `MTLPixelFormatBC1_RGBA`, which a device without BC formats refuses.
        let compressed = TextureDesc {
            pixel_format: 130,
            width: 4,
            height: 4,
            ..TextureDesc::default()
        };
        made_with(|| texture(compressed), texture_notes);
        let target = TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        };
        let target = made_with(|| texture(target), texture_notes).expect("a render target");
        let written = TextureDesc {
            usage: 3,
            ..TextureDesc::default()
        };
        let written = made_with(|| texture(written), texture_notes).expect("a written texture");
        for code in [border.code(), denormals.code(), packs.code()] {
            assert!(crate::rt_platform::precision::said(code), "{code}");
        }

        // Three draws under the states, bound, and three dispatches of the kernel, none refused.
        let vertices = triangle(&device);
        let (before, refused) = (note_counts(), refusals());
        assert_eq!(
            run(&made(), &pass(&target, 2), |enc| {
                enc.direct_set_pipeline(Some(&state));
                enc.direct_set_depth_stencil_state(Some(&depth));
                enc.direct_set_fragment_samplers(0, 1, std::iter::once(Some(&sampler)));
                enc.direct_set_vertex_buffer(Some(&vertices), 0, 0);
                for _ in 0..3 {
                    enc.direct_draw_primitives(TRIANGLE, 0, 3);
                }
            }),
            done
        );
        let commands = made();
        let mut encoder = commands
            .new_compute_encoder_direct(false, 0)
            .expect("a compute encoder");
        encoder.direct_set_pipeline(Some(&tex_write));
        encoder.direct_set_texture(Some(&written), 0);
        let one = MtlSize::new(1, 1, 1);
        for _ in 0..3 {
            encoder.direct_dispatch_threads(one, one);
        }
        encoder.direct_end_encoding();
        assert_eq!(encoder.take_refused(), 0);
        assert_eq!(commands.commit(on), Ok(()));
        assert_eq!(commands.wait_until_completed(on), Ok(()));
        assert_eq!(commands.status(), done);
        // The pass's `MTLLoadActionClear` of a unorm target: the device's conversion of the clear
        // colour, the pass's note, counted at its encoder's make alone.
        let clear = rt::PrecisionNote::DeviceColorConversion.code();
        assert_eq!(rise(&before, &note_counts()), [(clear.to_owned(), 1)]);
        assert_eq!(refusals(), refused);
        assert!(crate::rt_platform::precision::said(clear));

        // A pass that clears and resolves, its encoder made twice.
        // `MTLTextureType2DMultisample` of 4 samples, render target usage and Private storage.
        let samples = TextureDesc {
            texture_type: 4,
            sample_count: 4,
            width: 4,
            height: 4,
            usage: 4,
            resource_options: Some(0x20),
            ..TextureDesc::default()
        };
        let samples = made_with(|| texture(samples), texture_notes).expect("a 4-sample texture");
        let resolving = RtObj::new(PassFields::default());
        let set = ColorAttachmentSet {
            texture: Some(Some(&samples)),
            resolve_texture: Some(Some(&target)),
            load_action: Some(2),
            store_action: Some(2),
            ..ColorAttachmentSet::default()
        };
        assert_eq!(resolving.set_color_attachment(on, 0, &set), Ok(()));
        let resolve = rt::PrecisionNote::DeviceRoundedResolve.code();
        let before = note_counts();
        assert_eq!(run(&made(), &resolving, |_| {}), done);
        assert_eq!(run(&made(), &resolving, |_| {}), done);
        let both = [(clear.to_owned(), 2), (resolve.to_owned(), 2)];
        assert_eq!(rise(&before, &note_counts()), both);
        assert!(crate::rt_platform::precision::said(resolve));
    }

    /// Encodes a draw of `state` over the triangle at vertex buffer 0, with `argument` at
    /// fragment buffer 0.
    fn encode_arg_draw(
        enc: &mut RtRenderEncoder,
        state: &RtObj<RtRenderPipeline>,
        vertices: &RtObj<RtBuffer>,
        argument: &RtObj<RtBuffer>,
    ) {
        enc.direct_set_pipeline(Some(state));
        enc.direct_set_vertex_buffer(Some(vertices), 0, 0);
        enc.direct_set_fragment_buffer(Some(argument), 0, 0);
        enc.direct_draw_primitives(TRIANGLE, 0, 3);
    }

    /// Whether the device stores a kernel's write at a slot of the test's 8-bit sRGB texture of
    /// pixel format `format` through its UNORM twin, by its own Vulkan answers (`None` for a
    /// format of no twin): where the twin's optimal tiling holds the storage image and its writes
    /// without a format, the texture "takes the storage usage for those views
    /// (`VK_IMAGE_CREATE_EXTENDED_USAGE_BIT`), where the device's image format query makes that
    /// image with every usage, flag and sample count it makes the plain one with" (rt's README,
    /// Textures). Its plain usage: the transfers, sampling, and the colour attachment rt gives a
    /// one-sample colour texture for resolves.
    fn twin_stores(device: &RtObj<RtDevice>, format: u64) -> Option<bool> {
        use ash::vk::{
            self, FormatFeatureFlags2 as F, ImageCreateFlags as C, ImageUsageFlags as U,
        };
        let (srgb, unorm) = match format {
            71 => (vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM),
            81 => (vk::Format::B8G8R8A8_SRGB, vk::Format::B8G8R8A8_UNORM),
            _ => return None,
        };
        let raw = device.rt().raw();
        let (instance, physical) = (raw.instance, raw.physical_device);
        let mut features = vk::FormatProperties3::default();
        let mut asked = vk::FormatProperties2::default().push_next(&mut features);
        // SAFETY: the instance and physical device are rt's, read only, while `device` lives;
        // rt's instance is at Vulkan 1.3, where both structures are core.
        unsafe { instance.get_physical_device_format_properties2(physical, unorm, &mut asked) };
        let stored = (features.optimal_tiling_features)
            .contains(F::STORAGE_IMAGE | F::STORAGE_WRITE_WITHOUT_FORMAT);
        let formats = [srgb, unorm];
        let mut list = vk::ImageFormatListCreateInfo::default().view_formats(&formats);
        let usage =
            U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED | U::COLOR_ATTACHMENT | U::STORAGE;
        let info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(srgb)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .flags(C::MUTABLE_FORMAT | C::EXTENDED_USAGE)
            .push_next(&mut list);
        let mut properties = vk::ImageFormatProperties2::default();
        // SAFETY: as above.
        let made = unsafe {
            instance.get_physical_device_image_format_properties2(physical, &info, &mut properties)
        };
        Some(stored && made.is_ok())
    }

    /// A render encoder's `useResources:` reaches rt: once it declares a write of a texture with no
    /// storage element, a draw whose fragment function writes a texture beyond its slots (through
    /// an argument buffer) is rt's refusal, which draws nothing and is counted under
    /// `rt-refused-gap`, as the compute encoder's dispatch of a kernel that writes the same texture
    /// at a slot is, wherever that dispatch is, and also for an 8-bit sRGB texture and an `A8Unorm`
    /// one, whose write beyond the slots has no storage element on any device (rt's storage
    /// aliases, `StorageElementCase::SlotAlias`, where a slot's write is stored). A kernel's write
    /// of that texture at a slot is stored through its UNORM twin exactly where the device's own
    /// answers say so ([`twin_stores`]), and is rt's refusal, counted, elsewhere: a driver that
    /// makes no such extended image for an 8-bit sRGB texture made for shader writes leaves it no
    /// storage element (rt's known gaps of textures; Intel's Windows driver on the UHD 630 answers
    /// no). The same draw before the declaration, after a declaration for reading alone, and after
    /// a declared write of a texture with a storage element draws, and so does a draw of a function
    /// that reaches no texture beyond its slots after the declared write.
    #[test]
    fn a_draw_after_a_declared_write_of_a_texture_with_no_storage_element_is_refused_on_vulkan() {
        // `MTLResourceUsageRead` and `MTLResourceUsageWrite`.
        const READ: u64 = 1;
        const WRITE: u64 = 2;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let done = CommandBufferStatus::COMPLETED;
        let gap = RtRefusal::Gap.code();
        let texture = |desc: TextureDesc| {
            let made = device.new_texture(on, &platform.texture_descriptor(&desc));
            made.expect("never a raise").expect("a texture")
        };
        let writing = vdesc_state(&device, &function(&device, ARGWRITE, "render_argwrite"));
        let plain = vdesc_state(&device, &function(&device, COLOR, "render_color"));
        let tex_write = {
            let kernel = function(&device, TEXWRITE, "tex_write");
            let made = device.new_compute_pipeline_state_for_function(Some(&kernel));
            made.expect("a compute state").expect("a compute state")
        };
        let vertices = triangle(&device);
        let target = texture(TextureDesc {
            width: 4,
            height: 4,
            usage: 5,
            ..TextureDesc::default()
        });
        let drawn_into = || {
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (red, green) = (every([255, 0, 0, 255]), every([0, 255, 0, 255]));
        // A new 1 x 1 Shared `RGBA8Unorm` texture of shader-read and shader-write usage, which
        // reads zero, and a Shared argument buffer of its resource ID.
        let fresh = || {
            let written = texture(TextureDesc {
                usage: 3,
                resource_options: Some(0),
                ..TextureDesc::default()
            });
            let argument = device.new_buffer_of_length(on, 8, 0);
            let argument = argument.expect("never a raise").expect("a buffer");
            let id = written.gpu_resource_id().to_le_bytes();
            // SAFETY: the Shared buffer's contents are mapped, 8 bytes long.
            unsafe {
                let at = argument.contents().as_ptr::<u8>();
                at.copy_from_nonoverlapping(id.as_ptr(), id.len());
            }
            (written, argument)
        };
        let texel = |written: &RtObj<RtTexture>| {
            let mut texel = [0u8; 4];
            written.read_pixels(&mut texel, 4);
            texel
        };
        let magenta = [255, 0, 255, 255];
        // Whether the compute encoder's dispatch of `tex_write` with `t` at texture 0 is rt's
        // gap: a texture with no storage element.
        let stores_none = |t: &RtObj<RtTexture>| {
            let before = counted(gap);
            let commands = made();
            let mut encoder = commands
                .new_compute_encoder_direct(false, 0)
                .expect("a compute encoder");
            encoder.direct_set_pipeline(Some(&tex_write));
            encoder.direct_set_texture(Some(t), 0);
            let four = MtlSize::new(4, 1, 1);
            encoder.direct_dispatch_threads(four, four);
            encoder.direct_end_encoding();
            let refused_count = encoder.take_refused();
            assert_eq!(commands.commit(on), Ok(()));
            assert_eq!(commands.wait_until_completed(on), Ok(()));
            assert_eq!(commands.status(), done);
            match counted(gap) - before {
                0 => {
                    assert_eq!(refused_count, 0);
                    false
                }
                1 => {
                    assert_eq!(refused_count, 1);
                    true
                }
                n => panic!("{n} gaps counted for one dispatch"),
            }
        };

        // `RGBA8Unorm`, `RGBA8Unorm_sRGB`, `BGRA8Unorm_sRGB` and `A8Unorm`, 4 x 1, Private, of
        // shader-read and shader-write usage.
        let mut refused = Vec::new();
        for format in [70, 71, 81, 1] {
            let candidate = texture(TextureDesc {
                pixel_format: format,
                width: 4,
                usage: 3,
                resource_options: Some(0x20),
                ..TextureDesc::default()
            });
            let unstored = stores_none(&candidate);
            // `RGBA8Unorm_sRGB` and `BGRA8Unorm_sRGB`: stored at a slot through the UNORM twin
            // exactly where the device's answers say so, and no storage element beyond the
            // slots.
            let twin = twin_stores(&device, format);
            let srgb8 = twin.is_some();
            if let Some(stored) = twin {
                eprintln!("{format}: the device stores a slot's write through its twin: {stored}");
                assert_eq!(
                    !unstored, stored,
                    "{format}: whether a slot's write is stored"
                );
            }
            // An 8-bit sRGB texture and an `A8Unorm` one, which rt holds in red, have no storage
            // element at their resource IDs on any device, whether or not a slot's write is
            // stored (through rt's storage alias of the format, where the device has one).
            let declared_refused = unstored || srgb8 || format == 1;

            // A declared write, then the draw: rt's gap where the texture has no storage
            // element, drawing nothing and writing nothing; drawn elsewhere.
            let (written, argument) = fresh();
            let before = counted(gap);
            let status = run(&made(), &pass(&target, 2), |enc| {
                enc.direct_use_resources(
                    "useResources:count:usage:",
                    WRITE,
                    std::iter::once(Some(ResourceRef::Texture(&written))),
                );
                enc.direct_use_resources(
                    "useResources:count:usage:stages:",
                    WRITE,
                    std::iter::once(Some(ResourceRef::Texture(&candidate))),
                );
                encode_arg_draw(enc, &writing, &vertices, &argument);
            });
            assert_eq!(status, done);
            assert_eq!(
                counted(gap),
                before + u64::from(declared_refused),
                "{format}"
            );
            let (drawn_texels, written_texel) = match declared_refused {
                true => (red, [0; 4]),
                false => (green, magenta),
            };
            assert_eq!(drawn_into(), drawn_texels, "{format}");
            assert_eq!(texel(&written), written_texel, "{format}");

            // Declared for reading alone, beside a buffer: the draw draws.
            let (written, argument) = fresh();
            let read = [
                Some(ResourceRef::Buffer(&argument)),
                Some(ResourceRef::Texture(&candidate)),
            ];
            let before = counted(gap);
            let status = run(&made(), &pass(&target, 2), |enc| {
                enc.direct_use_resources(
                    "useResources:count:usage:",
                    WRITE,
                    std::iter::once(Some(ResourceRef::Texture(&written))),
                );
                enc.direct_use_resources("useResources:count:usage:", READ, read.iter().copied());
                encode_arg_draw(enc, &writing, &vertices, &argument);
            });
            assert_eq!(status, done);
            assert_eq!(counted(gap), before, "{format}");
            assert_eq!(drawn_into(), green, "{format}");
            assert_eq!(texel(&written), magenta, "{format}");

            // The draw before a declared write draws; the same draw after it is rt's gap where
            // the texture has no storage element.
            let (written, argument) = fresh();
            let before = counted(gap);
            let status = run(&made(), &pass(&target, 2), |enc| {
                enc.direct_use_resources(
                    "useResources:count:usage:",
                    WRITE,
                    std::iter::once(Some(ResourceRef::Texture(&written))),
                );
                encode_arg_draw(enc, &writing, &vertices, &argument);
                enc.direct_use_resources(
                    "useResources:count:usage:",
                    WRITE,
                    std::iter::once(Some(ResourceRef::Texture(&candidate))),
                );
                enc.direct_draw_primitives(TRIANGLE, 0, 3);
            });
            assert_eq!(status, done);
            assert_eq!(
                counted(gap),
                before + u64::from(declared_refused),
                "{format}"
            );
            assert_eq!(drawn_into(), green, "{format}");
            assert_eq!(texel(&written), magenta, "{format}");

            // After a declared write, a draw of a function that reaches no texture beyond its
            // slots draws.
            let before = counted(gap);
            let status = run(&made(), &pass(&target, 2), |enc| {
                enc.direct_use_resources(
                    "useResources:count:usage:",
                    WRITE,
                    std::iter::once(Some(ResourceRef::Texture(&candidate))),
                );
                encode_arg_draw(enc, &plain, &vertices, &argument);
            });
            assert_eq!(status, done);
            assert_eq!(counted(gap), before, "{format}");
            assert_eq!(drawn_into(), green, "{format}");
            if declared_refused {
                refused.push(format);
            }
        }
        eprintln!("the pixel formats a declared write refused draws after: {refused:?}");
    }

    /// `MTLIndirectCommandTypeDrawIndexed`.
    const DRAW_INDEXED: u64 = 2;

    /// `MTLIndirectCommandTypeConcurrentDispatch`.
    const CONCURRENT_DISPATCH: u64 = 1 << 5;

    /// A descriptor of indexed draws that inherit the pipeline state and bind `vertex` vertex
    /// buffers and one fragment buffer each.
    fn icb_desc(vertex: u64) -> IcbDesc {
        IcbDesc {
            command_types: DRAW_INDEXED,
            inherit_pipeline_state: true,
            max_vertex_buffer_bind_count: vertex,
            max_fragment_buffer_bind_count: 1,
            ..IcbDesc::default()
        }
    }

    /// `device`'s `maxIndirectCommandsTokenCount`, rt's floor's reading of it; `None` on a device
    /// without `VK_EXT_device_generated_commands`.
    fn tokens(device: &RtObj<RtDevice>) -> Option<u32> {
        device.facts().indirect_tokens
    }

    /// The state of `vertex` and `icb_fragment` on `device` into one `RGBA8Unorm` colour
    /// attachment, made for indirect command buffers where `flagged`.
    fn icb_state(device: &RtObj<RtDevice>, vertex: &str, flagged: bool) -> RtObj<RtRenderPipeline> {
        let vertex = function(device, ICB, vertex);
        let fragment = function(device, ICB, "icb_fragment");
        let mut desc = FullRenderPipelineDesc::new(&vertex, Some(&fragment));
        desc.colors = vec![(
            0,
            ColorAttachmentDesc {
                pixel_format: 70,
                ..ColorAttachmentDesc::default()
            },
        )];
        desc.support_indirect_command_buffers = flagged;
        let state = device.new_render_pipeline_state_full(&desc);
        state.expect("a render state").expect("a render state")
    }

    /// The buffers a kernel of [`ICB`] encodes commands of: for each of `colours`, a triangle over
    /// the whole of a target, (-1, -1), (3, -1), (-1, 3), as three `float4` positions, its three
    /// 16-bit indices and its colour as a `float4`.
    struct IcbScene {
        positions: RtObj<RtBuffer>,
        colours: RtObj<RtBuffer>,
        indices: RtObj<RtBuffer>,
    }

    impl IcbScene {
        fn new(device: &RtObj<RtDevice>, colours: &[[f32; 4]]) -> IcbScene {
            let floats = |values: &[f32]| -> Vec<u8> {
                values.iter().flat_map(|v| v.to_le_bytes()).collect()
            };
            let corner = [
                [-1.0f32, -1.0, 0.0, 1.0],
                [3.0, -1.0, 0.0, 1.0],
                [-1.0, 3.0, 0.0, 1.0],
            ];
            let positions: Vec<f32> = (colours.iter())
                .flat_map(|_| corner.iter().flatten().copied())
                .collect();
            let indices: Vec<u8> = (0..3 * colours.len())
                .flat_map(|i| u16::try_from(i).expect("a 16-bit index").to_le_bytes())
                .collect();
            let colours: Vec<f32> = colours.iter().flatten().copied().collect();
            IcbScene {
                positions: shared(device, &floats(&positions)),
                colours: shared(device, &floats(&colours)),
                indices: shared(device, &indices),
            }
        }

        /// `count` threads of `kernel` encode commands 0 to `count` of `icb`, declared written,
        /// in a command buffer `made` that completes.
        fn encode(
            &self,
            (device, made): (&RtObj<RtDevice>, &RtObj<RtCommandBuffer>),
            kernel: &RtObj<RtComputePipeline>,
            icb: &RtObj<RtIcb>,
            count: u64,
        ) {
            let on = OnFault::Return;
            let arguments = shared(device, &icb.gpu_resource_id().to_le_bytes());
            let mut encoder = made
                .new_compute_encoder_direct(false, 0)
                .expect("a compute encoder");
            let buffers = [
                (Some(&arguments), 0),
                (Some(&self.positions), 0),
                (Some(&self.colours), 0),
                (Some(&self.indices), 0),
            ];
            encoder.direct_set_pipeline(Some(kernel));
            encoder.direct_set_buffers(0, 4, buffers.into_iter());
            encoder.direct_use_resources(2, std::iter::once(Some(ResourceRef::Icb(icb))));
            let grid = MtlSize::new(count, 1, 1);
            encoder.direct_dispatch_threads(grid, grid);
            encoder.direct_end_encoding();
            assert_eq!(encoder.take_refused(), 0);
            assert_eq!(made.commit(on), Ok(()));
            assert_eq!(made.wait_until_completed(on), Ok(()));
            assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
        }
    }

    /// Sets `state` on `enc` and executes commands `location` to `location + length` of `icb`.
    fn encode_executed(
        enc: &mut RtRenderEncoder,
        state: &RtObj<RtRenderPipeline>,
        icb: &RtObj<RtIcb>,
        (location, length): (u64, u64),
    ) {
        enc.direct_set_pipeline(Some(state));
        enc.direct_execute_commands_in_buffer(icb, NsRange::new(location, length));
    }

    /// Both range forms execute inherited commands with the encoder's bindings.
    /// The fixture's per-command setters address absent slots in this zero-slot
    /// layout. They must not replace the encoder's green with command 1's blue.
    #[test]
    fn inherited_draws_on_vulkan() {
        let platform = RtPlatform::new();
        let device = platform.system_default_device().expect("an rt device");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            queue
                .command_buffer(on)
                .expect("never a raise")
                .expect("a command buffer")
        };
        let desc = IcbDesc {
            command_types: DRAW_INDEXED,
            inherit_pipeline_state: true,
            inherit_buffers: true,
            ..IcbDesc::default()
        };
        let icb = device
            .new_indirect_command_buffer(&desc, 2, 0)
            .expect("never a raise")
            .expect("inherited triangles");
        let target = device
            .new_texture(
                on,
                &platform.texture_descriptor(&TextureDesc {
                    width: 4,
                    height: 4,
                    usage: 5,
                    ..TextureDesc::default()
                }),
            )
            .expect("never a raise")
            .expect("a render target");
        let scene = IcbScene::new(&device, &[[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]);
        let kernel = function(&device, ICB, "icb_encode");
        let kernel = device
            .new_compute_pipeline_state_for_function(Some(&kernel))
            .expect("a compute state")
            .expect("a compute state");
        scene.encode((&device, &made()), &kernel, &icb, 2);
        let state = icb_state(&device, "icb_vertex", true);
        let ranges = shared(&device, &words(&[0, 1, 1, 2, 1]));
        for (offset, expected) in [
            (None, [0, 255, 0, 255]),
            (Some(4), [0, 255, 0, 255]),
            (Some(12), [255, 0, 0, 255]),
        ] {
            let status = run(&made(), &pass(&target, 2), |enc| {
                enc.direct_set_pipeline(Some(&state));
                enc.direct_set_vertex_buffer(Some(&scene.positions), 0, 0);
                enc.direct_set_fragment_buffer(Some(&scene.colours), 0, 0);
                match offset {
                    Some(offset) => enc.direct_execute_commands_indirect(&icb, &ranges, offset),
                    None => enc.direct_execute_commands_in_buffer(&icb, NsRange::new(1, 1)),
                }
            });
            assert_eq!(status, CommandBufferStatus::COMPLETED);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            assert_eq!(
                texels,
                std::array::from_fn(|i| expected[i % 4]),
                "range offset {offset:?}"
            );
        }
    }

    /// Indirect command buffers are rt's (`super::super::icb`): a buffer of indexed draws alone,
    /// of plain draws alone, or of both, that inherit the pipeline state is made with Metal's
    /// answers, a kernel encodes its commands
    /// through its `gpuResourceID`, and an execution of a range the CPU gives or a buffer holds
    /// draws those commands with the encoder's pipeline state, the last drawn on top; an empty
    /// range draws nothing. A blit's reset of a command leaves it drawing nothing until a kernel
    /// encodes it again, and an optimize and a synchronize record nothing. A range past the
    /// commands, a range buffer's offset off a multiple of 4 or without 8 bytes after it, and an
    /// execution with no pipeline state set or in a compute encoder are Metal's refusals; a state
    /// made without `supportIndirectCommandBuffers` and a buffer of draws and dispatches together,
    /// of commands that set their own pipeline state, of 32 vertex buffers or of no commands are
    /// rt's gaps;
    /// the CPU's encodes, reset and copies and a buffer of a resource index are unbuilt; each is
    /// counted and draws or makes nothing. On a device without
    /// `VK_EXT_device_generated_commands` the make answers nil, rt's gap, which the test prints
    /// and stops at.
    #[test]
    fn indirect_command_buffers_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let done = CommandBufferStatus::COMPLETED;
        let (metal, gap) = (RtRefusal::Refused.code(), RtRefusal::Gap.code());
        let unbuilt = Unbuilt::Icb.code();
        let before = (counted(metal), counted(gap), counted(unbuilt));
        let make = |desc: &IcbDesc, count: u64| {
            let made = device.new_indirect_command_buffer(desc, count, 0);
            made.expect("never a raise")
        };
        let Some(icb) = make(&icb_desc(1), 2) else {
            assert_eq!(
                tokens(&device),
                None,
                "a device of the extension made no buffer"
            );
            assert_eq!(counted(gap), before.1 + 1);
            println!("no VK_EXT_device_generated_commands: the make answers nil, rt's gap");
            return;
        };
        assert_eq!(icb.size(), 2);
        assert_ne!(icb.gpu_resource_id(), 0);
        assert_eq!(icb.resource_index(), 0);
        let other = make(&icb_desc(1), 1).expect("a second buffer");
        assert!(other.unique_identifier() > icb.unique_identifier());

        // Plain draws alone are made, and so are plain and indexed draws together. Plain draws
        // and dispatches together, commands that set their own pipeline state, 32 vertex buffers
        // and no commands: rt's gaps. A resource index: unbuilt.
        let plain = IcbDesc {
            command_types: 1,
            ..icb_desc(1)
        };
        assert_eq!(make(&plain, 2).expect("a buffer of plain draws").size(), 2);
        let both = IcbDesc {
            command_types: 1 | DRAW_INDEXED,
            ..icb_desc(1)
        };
        let both = make(&both, 2).expect("a buffer of plain and indexed draws");
        assert_eq!(both.size(), 2);
        let drawing = IcbDesc {
            command_types: 1 | CONCURRENT_DISPATCH,
            ..icb_desc(1)
        };
        let own_states = IcbDesc {
            inherit_pipeline_state: false,
            ..icb_desc(1)
        };
        let indexed = IcbDesc {
            resource_index: Some(0),
            ..icb_desc(1)
        };
        for (desc, count) in [(&drawing, 2), (&own_states, 2), (&icb_desc(32), 2)] {
            assert!(make(desc, count).is_none());
        }
        assert!(make(&icb_desc(1), 0).is_none());
        assert!(make(&indexed, 2).is_none());
        assert_eq!(counted(gap), before.1 + 4);
        assert_eq!(counted(unbuilt), before.2 + 1);

        let target = device.new_texture(
            on,
            &platform.texture_descriptor(&TextureDesc {
                width: 4,
                height: 4,
                usage: 5,
                ..TextureDesc::default()
            }),
        );
        let target = target.expect("never a raise").expect("a render target");
        // The texels of a pass of its own that clears the target to opaque red, then `encode`.
        let drawn = |encode: &dyn Fn(&mut RtRenderEncoder)| {
            assert_eq!(run(&made(), &pass(&target, 2), encode), done);
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            texels
        };
        let every = |texel: [u8; 4]| -> [u8; 64] { std::array::from_fn(|i| texel[i % 4]) };
        let (red, green, blue) = ([255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]);

        // Command 0 a green triangle over the target, command 1 a blue one.
        let scene = IcbScene::new(&device, &[[0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]);
        let kernel = function(&device, ICB, "icb_encode");
        let kernel = device.new_compute_pipeline_state_for_function(Some(&kernel));
        let kernel = kernel.expect("a compute state").expect("a compute state");
        scene.encode((&device, &made()), &kernel, &icb, 2);
        let state = &icb_state(&device, "icb_vertex", true);
        assert_eq!(
            drawn(&|enc| encode_executed(enc, state, &icb, (0, 2))),
            every(blue)
        );
        assert_eq!(
            drawn(&|enc| encode_executed(enc, state, &icb, (0, 1))),
            every(green)
        );
        assert_eq!(
            drawn(&|enc| encode_executed(enc, state, &icb, (1, 1))),
            every(blue)
        );
        assert_eq!(
            drawn(&|enc| encode_executed(enc, state, &icb, (0, 0))),
            every(red)
        );
        // A word no execution reads, then the ranges (0, 1) at byte 4 and (1, 1) at byte 12.
        let ranges = &shared(&device, &words(&[0xeeee_eeee, 0, 1, 1, 1]));
        let ranged = |offset: u64| {
            let icb = &icb;
            move |enc: &mut RtRenderEncoder| {
                enc.direct_set_pipeline(Some(state));
                enc.direct_execute_commands_indirect(icb, ranges, offset);
            }
        };
        assert_eq!(drawn(&ranged(4)), every(green));
        assert_eq!(drawn(&ranged(12)), every(blue));
        assert_eq!(counted(metal), before.0);
        assert_eq!(counted(gap), before.1 + 4);

        // Metal's refusals: a range past the commands and one past 32 bits, a range buffer's
        // offset off a multiple of 4 and one 4 bytes before its end, no pipeline state set.
        assert_eq!(
            drawn(&|enc| encode_executed(enc, state, &icb, (1, 2))),
            every(red)
        );
        assert_eq!(
            drawn(&|enc| encode_executed(enc, state, &icb, (u64::MAX, 2))),
            every(red)
        );
        assert_eq!(drawn(&ranged(2)), every(red));
        assert_eq!(drawn(&ranged(16)), every(red));
        assert_eq!(
            drawn(&|enc| enc.direct_execute_commands_in_buffer(&icb, NsRange::new(0, 2))),
            every(red)
        );
        assert_eq!(counted(metal), before.0 + 5);
        // rt's gap: a state made without `supportIndirectCommandBuffers`.
        let unflagged = &icb_state(&device, "icb_vertex", false);
        assert_eq!(
            drawn(&|enc| encode_executed(enc, unflagged, &icb, (0, 2))),
            every(red)
        );
        assert_eq!(counted(gap), before.1 + 5);

        // A blit's reset of command 1, an optimize and a synchronize: command 0 draws alone.
        let blit = |steps: &[&dyn Fn(&mut RtBlitEncoder)]| {
            let commands = made();
            let mut encoder = commands.new_blit_encoder_direct().expect("a blit encoder");
            // Each command answers refused exactly where rt counted its refusal.
            for step in steps {
                let before = refusals();
                step(&mut encoder);
                let refused = refusals() - before;
                assert_eq!(u64::from(encoder.take_refused()), refused);
            }
            encoder.direct_end_encoding();
            assert_eq!(encoder.take_refused(), 0);
            assert_eq!(commands.commit(on), Ok(()));
            assert_eq!(commands.wait_until_completed(on), Ok(()));
            assert_eq!(commands.status(), done);
        };
        blit(&[
            &|enc| enc.direct_reset_icb(&icb, NsRange::new(1, 1)),
            &|enc| enc.direct_optimize_icb(&icb, NsRange::new(0, 2)),
            &|enc| enc.direct_synchronize_resource(Some(ResourceRef::Icb(&icb))),
        ]);
        assert_eq!(
            drawn(&|enc| encode_executed(enc, state, &icb, (0, 2))),
            every(green)
        );
        assert_eq!(
            drawn(&|enc| encode_executed(enc, state, &icb, (1, 1))),
            every(red)
        );
        // A reset past the commands: Metal's refusal. A copy between buffers: unbuilt.
        blit(&[
            &|enc| enc.direct_reset_icb(&icb, NsRange::new(1, 2)),
            &|enc| enc.direct_copy_icb(),
        ]);
        assert_eq!(counted(metal), before.0 + 6);
        assert_eq!(counted(unbuilt), before.2 + 2);
        // The kernel encodes command 1 again.
        scene.encode((&device, &made()), &kernel, &icb, 2);
        assert_eq!(
            drawn(&|enc| encode_executed(enc, state, &icb, (0, 2))),
            every(blue)
        );

        // The CPU's encodes and reset: unbuilt.
        assert!(matches!(icb.render_command(0), Ok(None)));
        assert!(matches!(icb.compute_command(0), Ok(None)));
        assert_eq!(icb.reset_with_range(0, 2), Ok(()));
        assert_eq!(counted(unbuilt), before.2 + 5);
        assert_eq!(
            drawn(&|enc| encode_executed(enc, state, &icb, (0, 2))),
            every(blue)
        );

        // An execution in a compute encoder: Metal's refusal.
        let commands = made();
        let mut encoder = commands
            .new_compute_encoder_direct(false, 0)
            .expect("a compute encoder");
        encoder.direct_execute_commands_in_buffer(&icb, NsRange::new(0, 2));
        assert_eq!(encoder.take_refused(), 1);
        encoder.direct_end_encoding();
        assert_eq!(encoder.take_refused(), 0);
        assert_eq!(commands.commit(on), Ok(()));
        assert_eq!(commands.wait_until_completed(on), Ok(()));
        assert_eq!(commands.status(), done);
        assert_eq!(counted(metal), before.0 + 7);
        assert_eq!(counted(gap), before.1 + 5);
    }

    /// The most vertex buffer slots of a command that rt's push range holds: a 25th vertex slot
    /// falls past the state's 256 push bytes into its parameter block. The bound is on the vertex
    /// slots, not on a total: measured on an RTX 3090 and a Radeon RX 7900 XTX with a fragment
    /// function reading one slot more, and on the 3090 a state reading 25 vertex slots below the
    /// buffer's bind count is refused with a fragment bind count of 0 as of 1.
    const PUSHED_VERTEX_SLOTS: u32 = 24;

    /// An execution carries each buffer slot its state's functions read below the buffer's bind
    /// counts as a slot word of rt's push range, and takes a token of the device's for each and
    /// three more: one of a state of more slots than the push range holds is rt's gap
    /// (`IndirectCommandBuffers` of `DrawInput`), and one of more than the device's
    /// `maxIndirectCommandsTokenCount` leaves is too (of `Tokens`); each draws nothing and is
    /// counted. Commands of 24 to 30 slots (`icb_vertex_23` to `icb_vertex_29`, and the fragment
    /// function's one), each executed on its own: those whose vertex function reads at most
    /// [`PUSHED_VERTEX_SLOTS`] draw where the device's tokens take them.
    #[test]
    fn an_execution_of_more_slots_than_rt_carries_draws_nothing_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let Some(tokens) = tokens(&device) else {
            println!("no VK_EXT_device_generated_commands: no execution to measure");
            return;
        };
        let gap = RtRefusal::Gap.code();
        let made_icb = device.new_indirect_command_buffer(&icb_desc(29), 1, 0);
        let icb = made_icb
            .expect("never a raise")
            .expect("a buffer of 29 vertex buffers");
        let scene = IcbScene::new(&device, &[[0.0, 1.0, 0.0, 1.0]]);
        let kernel = function(&device, ICB, "icb_encode_wide");
        let kernel = device.new_compute_pipeline_state_for_function(Some(&kernel));
        let kernel = kernel.expect("a compute state").expect("a compute state");
        scene.encode((&device, &made()), &kernel, &icb, 1);
        let target = device.new_texture(
            on,
            &platform.texture_descriptor(&TextureDesc {
                width: 4,
                height: 4,
                usage: 5,
                ..TextureDesc::default()
            }),
        );
        let target = target.expect("never a raise").expect("a render target");
        let kinds = ["DrawInput", "Tokens"].map(|kind| format!("IndirectCommandBuffers-{kind}"));
        let named = || (kinds.each_ref()).map(|name| crate::rt_platform::diag::gaps_named(name));
        let (mut seen, mut wanted) = (Vec::new(), Vec::new());
        for vertex in 23..=29u32 {
            let slots = vertex + 1;
            let state = icb_state(&device, &format!("icb_vertex_{vertex}"), true);
            let before = (counted(gap), named());
            assert_eq!(
                run(&made(), &pass(&target, 2), |enc| {
                    encode_executed(enc, &state, &icb, (0, 1));
                }),
                CommandBufferStatus::COMPLETED
            );
            let mut texels = [0u8; 64];
            target.read_pixels(&mut texels, 16);
            let after = named();
            let drawn = texels.chunks(4).all(|texel| texel == [0, 255, 0, 255]);
            let red = texels.chunks(4).all(|texel| texel == [255, 0, 0, 255]);
            let kinds = [after[0] - before.1[0], after[1] - before.1[1]];
            seen.push((slots, drawn, red, counted(gap) - before.0, kinds));
            let pushed = vertex <= PUSHED_VERTEX_SLOTS;
            let taken = slots + 3 <= tokens;
            let kinds = [u64::from(!pushed), u64::from(pushed && !taken)];
            let fits = pushed && taken;
            wanted.push((slots, fits, !fits, u64::from(!fits), kinds));
        }
        // Each: slots, drawn, nothing drawn, gaps, and gaps of DrawInput and of Tokens.
        println!("{tokens} tokens: {seen:?}");
        assert_eq!(seen, wanted, "{tokens} tokens");
    }
}
