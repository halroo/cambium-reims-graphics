//! The rt platform's compute encoders ([`RtComputeEncoder`]): rt's, which records each dispatch
//! into its command buffer at once, with the barriers its hazards need.
//!
//! - **Each command is rt's call.** A list (`setBuffers:offsets:withRange:`,
//!   `setTextures:withRange:`, `setSamplerStates:withRange:` and its form with LOD clamps,
//!   `setVisibleFunctionTables:withBufferRange:`, `useResources:count:usage:`,
//!   `useHeaps:count:`) is one call per entry, in its order. A visible function table takes its
//!   buffer index as a buffer would (`super::function_table`), and a nil one unbinds it. The
//!   dispatch type is rt's: serial for `computeCommandEncoder`, the descriptor's for
//!   `computeCommandEncoderWithDescriptor:`.
//! - **A pipeline state the encoder sets is kept by its command buffer** until the command buffer
//!   completes ([`Kept`]), as rt keeps its own: the sampler indices a state numbers
//!   (`super::pipeline`) go back only once no work recorded with it can read them.
//! - **Attribute strides** (`setBufferOffset:attributeStride:atIndex:`,
//!   `setBuffers:offsets:attributeStrides:withRange:`, which the guest's
//!   `setBuffer:offset:attributeStride:atIndex:` and `setBytes:length:attributeStride:atIndex:`
//!   arrive as) are rt's calls with the stride: a `[[stage_in]]` attribute a kernel reads by thread
//!   position through a layout of `MTLBufferLayoutStrideDynamic` is fetched at the stride its
//!   buffer's last bind gave. A bind without one binds rt's stride of 0.
//! - **The stage-in region**: `setStageInRegion:` is rt's, the region the encoder's later
//!   dispatches fetch a kernel's `[[stage_in]]` attributes by.
//!   `setStageInRegionWithIndirectBuffer:indirectBufferOffset:` is rt's call too, which refuses it
//!   (`Gap::StageIn`, kind `IndirectRegion`; `StageIn-IndirectRegion` in the boot diagnostics),
//!   counted (`rt-refused-gap`): it encodes nothing, and the encoder's region stays the one set
//!   before it, or none.
//! - **Barriers**: `memoryBarrierWithScope:` and `memoryBarrierWithResources:count:` are rt's one
//!   global barrier, whatever the scope or the resources.
//! - **The imageblock size**: `setImageblockWidth:height:` is rt's, the size of the explicit
//!   imageblock each threadgroup of the encoder's later dispatches takes, direct or indirect; an
//!   encoder that sets none dispatches at 1 by 1, as Metal's does (`IMAGEBLOCK_UNSET`, core's
//!   `platform::compute`), and a kernel that reaches no imageblock reads none. rt refuses a width
//!   or a height that is not a power of two, 0 included, or more than 1024 cells
//!   (`Refusal::ImageblockSize`): sizes Metal's validation layer stops at the call (measured on
//!   the M3 Max, rt's `Refusal::ImageblockSize` docs), so the refusal is counted by its basis as
//!   Metal's (`rt-refused-metal`), and the encoder's later dispatches run at the size set before
//!   it. What Metal does with such a size without its validation layer is not measured.
//! - **Nothing to record**: `insertCompressedTextureReinterpretationFlush` (rt keeps no lossless
//!   compression).
//! - **Each dispatch rt encodes is counted by its form**, with one relaxed add, for the counts
//!   line, where rt counts none: direct (`dispatchThreads:threadsPerThreadgroup:` and
//!   `dispatchThreadgroups:threadsPerThreadgroup:`, [`DISPATCHES_DIRECT_CODE`]) and indirect
//!   (`dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:`,
//!   [`DISPATCHES_INDIRECT_CODE`]), amounts on the line ([`fold_dispatches`]). A dispatch counts
//!   once, however many threads or threadgroups it runs, as rt records it, after any wait for its
//!   stage's fill; one that records nothing (a refusal, a skip, a form rt has not built) counts
//!   none.
//! - **Unbuilt**: an indirect `dispatchThreads` ([`Unbuilt::ComputeCommand`]), and command
//!   predication (`encodeStart*`, `encodeEnd*`, [`Unbuilt::Predication`]): each encodes nothing,
//!   counted, and an `encodeEnd*` answers NO, as Metal's answers with nothing open.
//! - **No usage**: `useResources:count:usage:` of usage 0 declares nothing, and is no refusal: no
//!   line, no count (a nil resource of a concurrent encoder's is still Metal's refusal, below).
//!   Measured with `useResource:usage:` and the render encoder's `useResource:usage:stages:` on a
//!   Radeon Pro 5300M and a UHD 630 under macOS 26.7.1: Metal's API validation
//!   (`MTL_DEBUG_LAYER=1`) accepts usage 0 with no message and ends the process at usage 8
//!   ("usage (0x8) has an invalid value"), its GPU validation (`MTL_SHADER_VALIDATION=1`) finds
//!   the resources either names not resident, as with no declaration, and without validation both
//!   run as no declaration.
//! - **Metal's refusals**, each encoding nothing, counted (`rt-refused-metal`): a nil indirect
//!   buffer and a nil resource in a concurrent encoder's `useResources:count:usage:`, at each of
//!   which Metal ends the process; a dispatch with no pipeline state set, or with nil set since; a
//!   usage with a bit past sample (4); an index, a length or a size past rt's 32 bits; a list of
//!   another length than its range; and a command after `endEncoding`. A nil entry of a serial
//!   encoder's resources, or of a heap list, is skipped, as Metal skips it.
//! - **A stage's fill holds a dispatch.** Where rt refuses a dispatch for a stage whose compile is
//!   not in its store, counted (`super::stage`, `UNFILLED_AT_DISPATCH`), the dispatch waits for
//!   that stage's fill ([`held`]) and is made once more after the fill filled the store. After a
//!   fill that failed or breached it is skipped, encoding nothing, counted under its end's code
//!   (`super::stage::skipped`), and its command buffer fails with Metal's `Internal` (1)
//!   ([`Kept::fail_internal`]); after a cancelled fill it is rt's refusal.
//!
//! A command rt refuses encodes nothing, counted under the refusal's kind; in a list, the entries
//! before the refused one are bound. The first line of each kind of rt's refusals of a dispatch,
//! and of an unbuilt one, names the kernel of the pipeline state set
//! (`super::unbuilt::naming_functions`).

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use metal2vulkan_runtime as rt;

use crate::core::platform::blit::ResourceRef;
use crate::core::platform::stage::{Refused, StageFills, held};
use crate::core::platform::types::{MtlSize, NsRange};
use crate::core::platform::{Handle, ObjId};

use super::blit::{NIL, Stop, report};
use super::command::Kept;
use super::device::stage_fill::{StageKey, skipped, unfilled_at_dispatch};
use super::diag::{FunctionName, Use};
use super::unbuilt::{Unbuilt, naming_functions, refuse};
use super::{RtObj, RtPlatform};

/// An index, a length or a size past rt's 32 bits.
const WIDE: Stop = Stop::Metal("an index, a length or a size past 32 bits");

/// The code of the direct dispatches rt encoded, `dispatchThreads:threadsPerThreadgroup:` and
/// `dispatchThreadgroups:threadsPerThreadgroup:`, an amount on the counts line
/// ([`fold_dispatches`]).
pub const DISPATCHES_DIRECT_CODE: &str = "rt-dispatches-direct";

/// The code of the indirect dispatches rt encoded,
/// `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:`, an amount
/// on the counts line ([`fold_dispatches`]).
pub const DISPATCHES_INDIRECT_CODE: &str = "rt-dispatches-indirect";

/// The direct dispatches rt encoded since the last fold ([`fold_dispatches`]).
static DIRECT_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// The indirect dispatches rt encoded since the last fold ([`fold_dispatches`]).
static INDIRECT_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// Counts by code (`crate::answer::count_kind_by`) the dispatches rt encoded since the last fold,
/// direct ([`DISPATCHES_DIRECT_CODE`]) and indirect ([`DISPATCHES_INDIRECT_CODE`]), so the counts
/// line carries their totals; `super::device::fold_metrics` folds them.
pub(super) fn fold_dispatches() {
    let direct = DIRECT_DISPATCHES.swap(0, Ordering::Relaxed);
    let indirect = INDIRECT_DISPATCHES.swap(0, Ordering::Relaxed);
    crate::answer::count_kind_by(DISPATCHES_DIRECT_CODE, direct);
    crate::answer::count_kind_by(DISPATCHES_INDIRECT_CODE, indirect);
}

/// `id<MTLComputeCommandEncoder>` on metal2vulkan-runtime, stored directly by value with zero locks.
pub struct RtComputeEncoder {
    /// rt's encoder and what the encoder set.
    open: Open,
    /// What its command buffer keeps until it completes.
    kept: Kept,
    /// Whether its dispatch type is concurrent.
    concurrent: bool,
    /// Its device's stage fills, which its dispatches wait for.
    fills: Arc<StageFills<StageKey>>,
}

/// An encoder's rt encoder, until `endEncoding` ends it, and its pipeline state.
struct Open {
    /// rt's encoder.
    rt: Option<rt::ComputeCommandEncoder>,
    /// The pipeline state set last: none before one is set, or once nil is.
    pipeline: Option<ObjId>,
    /// The name of the kernel of the pipeline state set last, which the first line of each kind
    /// of rt's refusals of a dispatch names (`super::unbuilt::naming_functions`).
    kernel: Option<FunctionName>,
    #[cfg(test)]
    refused: u32,
}

impl RtComputeEncoder {
    /// Direct unboxed encoder with zero per-op locks or `EncoderNames` allocation.
    #[inline]
    pub fn new_direct(
        encoder: rt::ComputeCommandEncoder,
        kept: Kept,
        concurrent: bool,
        fills: Arc<StageFills<StageKey>>,
    ) -> RtComputeEncoder {
        RtComputeEncoder {
            open: Open {
                rt: Some(encoder),
                pipeline: None,
                kernel: None,
                #[cfg(test)]
                refused: 0,
            },
            kept,
            concurrent,
            fills,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn take_refused(&mut self) -> u32 {
        std::mem::take(&mut self.open.refused)
    }

    #[cold]
    fn report_direct_stop(
        &self,
        kernel: Option<&FunctionName>,
        sel: &'static str,
        dispatch: bool,
        stop: Stop,
    ) {
        let functions = match (&stop, kernel) {
            (Stop::Rt(_) | Stop::Unbuilt(_), Some(k)) if dispatch => {
                vec![("kernel", k.clone())]
            }
            _ => Vec::new(),
        };
        naming_functions(functions, || report(sel, stop));
    }

    #[inline]
    fn run_direct(
        &mut self,
        sel: &'static str,
        dispatch: bool,
        f: impl FnOnce(
            &mut rt::ComputeCommandEncoder,
            &mut Option<ObjId>,
            &mut Option<FunctionName>,
            &Kept,
            bool,
            &StageFills<StageKey>,
        ) -> Result<(), Stop>,
    ) {
        let res = match self.open.rt.as_mut() {
            Some(e) => f(
                e,
                &mut self.open.pipeline,
                &mut self.open.kernel,
                &self.kept,
                self.concurrent,
                &self.fills,
            ),
            None => Err(Stop::Metal("a command after endEncoding")),
        };
        if let Err(stop) = res {
            #[cfg(test)]
            {
                self.open.refused += 1;
            }
            let kernel = self.open.kernel.clone();
            self.report_direct_stop(kernel.as_ref(), sel, dispatch, stop);
        }
    }

    /// Ends encoding directly via `&mut self`.
    #[inline]
    pub fn direct_end_encoding(&mut self) {
        if let Some(e) = self.open.rt.take() {
            e.end_encoding();
            self.open.pipeline = None;
            self.open.kernel = None;
        }
    }

    /// Direct `barrierAfterQueueStages:beforeStages:`.
    #[inline]
    pub fn direct_barrier_after_queue_stages(&mut self) {
        const SEL: &str = "barrierAfterQueueStages:beforeStages:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            e.barrier_after_queue_stages();
            Ok(())
        });
    }

    /// Direct `setComputePipelineState:`.
    #[inline]
    pub fn direct_set_pipeline(&mut self, state: Option<&RtObj<super::RtComputePipeline>>) {
        const SEL: &str = "setComputePipelineState:";
        self.run_direct(SEL, false, |e, pipeline, kernel, kept, _, _| {
            let Some(state) = state else {
                *pipeline = None;
                *kernel = None;
                return Ok(());
            };
            e.set_compute_pipeline_state(state.rt())?;
            let id = state.id();
            if *pipeline != Some(id) {
                if let Some(lease) = state.lease() {
                    kept.keep_lease(lease);
                }
                *pipeline = Some(id);
                *kernel = state.kernel().cloned();
            }
            Ok(())
        });
    }

    /// Direct `setBufferOffset:atIndex:`.
    #[inline]
    pub fn direct_set_buffer_offset(&mut self, offset: u64, index: u64) {
        const SEL: &str = "setBufferOffset:atIndex:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            e.set_buffer_offset(offset, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setBufferOffset:attributeStride:atIndex:`.
    #[inline]
    pub fn direct_set_buffer_offset_stride(&mut self, offset: u64, stride: u64, index: u64) {
        const SEL: &str = "setBufferOffset:attributeStride:atIndex:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            e.set_buffer_offset_with_attribute_stride(offset, stride, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setBuffers:offsets:withRange:` with zero intermediate `Vec` allocations.
    #[inline]
    pub fn direct_set_buffers<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = (Option<&'a RtObj<super::RtBuffer>>, u64)> + Clone,
    ) {
        const SEL: &str = "setBuffers:offsets:withRange:";
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            for (buf, _) in items.clone() {
                if let Some(b) = buf {
                    used.buffer(b);
                }
            }
        }
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            let at = slot_range(loc, count)?;
            for ((buffer, offset), index) in items.zip(at) {
                e.set_buffer(buffer.map(|b| b.rt()), offset, index)?;
            }
            Ok(())
        });
    }

    /// Direct `setBuffers:offsets:attributeStrides:withRange:` with zero intermediate `Vec`s.
    #[inline]
    pub fn direct_set_buffers_strides<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = (Option<&'a RtObj<super::RtBuffer>>, u64, u64)> + Clone,
    ) {
        const SEL: &str = "setBuffers:offsets:attributeStrides:withRange:";
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            for (buf, _, _) in items.clone() {
                if let Some(b) = buf {
                    used.buffer(b);
                }
            }
        }
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            let at = slot_range(loc, count)?;
            for ((buffer, offset, stride), index) in items.zip(at) {
                e.set_buffer_with_attribute_stride(buffer.map(|b| b.rt()), offset, stride, index)?;
            }
            Ok(())
        });
    }

    /// Direct `setBytes:length:atIndex:` into rt's inline constant ring without bounce buffers.
    #[inline]
    pub fn direct_set_bytes(&mut self, bytes: &[u8], index: u64) {
        const SEL: &str = "setBytes:length:atIndex:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            e.set_bytes(bytes, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setBytes:length:attributeStride:atIndex:` into rt's inline constant ring.
    #[inline]
    pub fn direct_set_bytes_stride(&mut self, bytes: &[u8], stride: u64, index: u64) {
        const SEL: &str = "setBytes:length:attributeStride:atIndex:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            e.set_bytes_with_attribute_stride(bytes, stride, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setTexture:atIndex:`.
    #[inline]
    pub fn direct_set_texture(
        &mut self,
        texture: Option<&RtObj<super::RtTexture>>,
        index: u64,
    ) {
        const SEL: &str = "setTexture:atIndex:";
        self.run_direct(SEL, false, |e, _, _, kept, _, _| {
            e.set_texture(texture.map(|t| t.rt()), small(index)?)?;
            if let Some(t) = texture {
                kept.used(t, Use::DispatchSlot);
            }
            Ok(())
        });
    }

    /// Direct `setTextures:withRange:` with zero intermediate `Vec` allocations.
    #[inline]
    pub fn direct_set_textures<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = Option<&'a RtObj<super::RtTexture>>>,
    ) {
        const SEL: &str = "setTextures:withRange:";
        self.run_direct(SEL, false, |e, _, _, kept, _, _| {
            let at = slot_range(loc, count)?;
            for (texture, index) in items.zip(at) {
                e.set_texture(texture.map(|t| t.rt()), index)?;
                if let Some(t) = texture {
                    kept.used(t, Use::DispatchSlot);
                }
            }
            Ok(())
        });
    }

    /// Direct `setSamplerStates:withRange:` with zero intermediate `Vec` allocations.
    #[inline]
    pub fn direct_set_samplers<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = Option<&'a RtObj<super::RtSampler>>>,
    ) {
        const SEL: &str = "setSamplerStates:withRange:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            let at = slot_range(loc, count)?;
            for (sampler, index) in items.zip(at) {
                e.set_sampler_state(sampler.map(|s| s.rt()), index)?;
            }
            Ok(())
        });
    }

    /// Direct `setSamplerStates:lodMinClamps:lodMaxClamps:withRange:` with zero `Vec`s.
    #[inline]
    pub fn direct_set_samplers_lod<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = (Option<&'a RtObj<super::RtSampler>>, f32, f32)>,
    ) {
        const SEL: &str = "setSamplerStates:lodMinClamps:lodMaxClamps:withRange:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            let at = slot_range(loc, count)?;
            for ((sampler, min, max), index) in items.zip(at) {
                e.set_sampler_state_with_lod_clamps(sampler.map(|s| s.rt()), min, max, index)?;
            }
            Ok(())
        });
    }

    /// Direct `setVisibleFunctionTable:atBufferIndex:`.
    #[inline]
    pub fn direct_set_visible_function_table(
        &mut self,
        table: Option<&RtObj<super::RtFunctionTable>>,
        buffer_index: u64,
    ) {
        const SEL: &str = "setVisibleFunctionTable:atBufferIndex:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            e.set_visible_function_table(table.map(|t| t.rt()), small(buffer_index)?)?;
            Ok(())
        });
    }

    /// Direct `setVisibleFunctionTables:withBufferRange:` with zero intermediate `Vec`s.
    #[inline]
    pub fn direct_set_visible_function_tables<'a>(
        &mut self,
        loc: u64,
        count: u32,
        items: impl Iterator<Item = Option<&'a RtObj<super::RtFunctionTable>>>,
    ) {
        const SEL: &str = "setVisibleFunctionTables:withBufferRange:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            let at = slot_range(loc, count)?;
            for (table, index) in items.zip(at) {
                e.set_visible_function_table(table.map(|t| t.rt()), index)?;
            }
            Ok(())
        });
    }

    /// Direct `setThreadgroupMemoryLength:atIndex:`.
    #[inline]
    pub fn direct_set_threadgroup_memory_length(&mut self, length: u64, index: u64) {
        const SEL: &str = "setThreadgroupMemoryLength:atIndex:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            e.set_threadgroup_memory_length(small(length)?, small(index)?)?;
            Ok(())
        });
    }

    /// Direct `setStageInRegion:`.
    #[inline]
    pub fn direct_set_stage_in_region(
        &mut self,
        region: crate::core::platform::types::MtlRegion,
    ) {
        const SEL: &str = "setStageInRegion:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            let o = region.origin;
            e.set_stage_in_region(rt::Region {
                origin: [small(o.x)?, small(o.y)?, small(o.z)?],
                size: size(region.size)?,
            });
            Ok(())
        });
    }

    /// Direct `setStageInRegionWithIndirectBuffer:indirectBufferOffset:`.
    #[inline]
    pub fn direct_set_stage_in_region_indirect(
        &mut self,
        indirect_buffer: &RtObj<super::RtBuffer>,
        indirect_buffer_offset: u64,
    ) {
        const SEL: &str = "setStageInRegionWithIndirectBuffer:indirectBufferOffset:";
        if super::copied::live_count() != 0 {
            self.kept.copies().buffer_read(indirect_buffer);
        }
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            e.set_stage_in_region_with_indirect_buffer(
                indirect_buffer.rt(),
                indirect_buffer_offset,
            )?;
            Ok(())
        });
    }

    /// Direct `setImageblockWidth:height:`.
    #[inline]
    pub fn direct_set_imageblock_width(&mut self, width: u64, height: u64) {
        const SEL: &str = "setImageblockWidth:height:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            e.set_imageblock_size(small(width)?, small(height)?)?;
            Ok(())
        });
    }

    /// Direct `dispatchThreadgroups:threadsPerThreadgroup:`.
    #[inline]
    pub fn direct_dispatch_threadgroups(
        &mut self,
        threadgroups_per_grid: MtlSize,
        threads_per_threadgroup: MtlSize,
    ) {
        const SEL: &str = "dispatchThreadgroups:threadsPerThreadgroup:";
        self.run_direct(SEL, true, |e, pipeline, _, kept, _, fills| {
            set(*pipeline)?;
            let groups = size(threadgroups_per_grid)?;
            let threads = size(threads_per_threadgroup)?;
            let dispatch = || e.dispatch_threadgroups(groups, threads);
            held(fills, dispatch, unfilled_at_dispatch)
                .map_err(|refused| unmade_for(kept, SEL, refused))?;
            DIRECT_DISPATCHES.fetch_add(1, Ordering::Relaxed);
            Ok(())
        });
    }

    /// Direct `dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:`.
    #[inline]
    pub fn direct_dispatch_threadgroups_indirect(
        &mut self,
        indirect_buffer: Option<&RtObj<super::RtBuffer>>,
        indirect_buffer_offset: u64,
        threads_per_threadgroup: MtlSize,
    ) {
        const SEL: &str =
            "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:";
        if super::copied::live_count() != 0
            && let Some(b) = indirect_buffer
        {
            self.kept.copies().buffer_read(b);
        }
        self.run_direct(SEL, true, |e, pipeline, _, kept, _, fills| {
            let buffer = indirect_buffer.ok_or(NIL)?;
            set(*pipeline)?;
            let threads = size(threads_per_threadgroup)?;
            let dispatch = || {
                e.dispatch_threadgroups_with_indirect_buffer(
                    buffer.rt(),
                    indirect_buffer_offset,
                    threads,
                )
            };
            held(fills, dispatch, unfilled_at_dispatch)
                .map_err(|refused| unmade_for(kept, SEL, refused))?;
            INDIRECT_DISPATCHES.fetch_add(1, Ordering::Relaxed);
            Ok(())
        });
    }

    /// Direct `dispatchThreads:threadsPerThreadgroup:`.
    #[inline]
    pub fn direct_dispatch_threads(
        &mut self,
        threads_per_grid: MtlSize,
        threads_per_threadgroup: MtlSize,
    ) {
        const SEL: &str = "dispatchThreads:threadsPerThreadgroup:";
        self.run_direct(SEL, true, |e, pipeline, _, kept, _, fills| {
            set(*pipeline)?;
            let grid = size(threads_per_grid)?;
            let threads = size(threads_per_threadgroup)?;
            let dispatch = || e.dispatch_threads(grid, threads);
            held(fills, dispatch, unfilled_at_dispatch)
                .map_err(|refused| unmade_for(kept, SEL, refused))?;
            DIRECT_DISPATCHES.fetch_add(1, Ordering::Relaxed);
            Ok(())
        });
    }

    /// Direct `dispatchThreadsWithIndirectBuffer:indirectBufferOffset:` (unbuilt).
    #[inline]
    pub fn direct_dispatch_threads_indirect(
        &mut self,
        indirect_buffer: Option<&RtObj<super::RtBuffer>>,
    ) {
        const SEL: &str = "dispatchThreadsWithIndirectBuffer:indirectBufferOffset:";
        if super::copied::live_count() != 0
            && let Some(b) = indirect_buffer
        {
            self.kept.copies().buffer_read(b);
        }
        self.run_direct(SEL, true, |_, _, _, _, _, _| {
            Err(Stop::Unbuilt(Unbuilt::ComputeCommand))
        });
    }

    /// Direct `useResources:count:usage:` with zero intermediate `Vec` allocations.
    #[inline]
    pub fn direct_use_resources<'a>(
        &mut self,
        usage: u64,
        items: impl Iterator<Item = Option<ResourceRef<'a, RtPlatform>>> + Clone,
    ) {
        const SEL: &str = "useResources:count:usage:";
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            for r in items.clone().flatten() {
                used.resource(&r, usage);
            }
        }
        self.run_direct(SEL, false, |e, _, _, kept, concurrent, _| {
            let parsed = resource_usage(usage)?;
            if concurrent && items.clone().any(|r| r.is_none()) {
                return Err(Stop::Metal(
                    "a nil resource in a concurrent encoder, which ends Metal's process",
                ));
            }
            if let Some(parsed) = parsed {
                for resource in items.flatten() {
                    e.use_resource(declared(kept, &resource), parsed)?;
                }
            }
            Ok(())
        });
    }

    /// Direct `useHeaps:count:` with zero intermediate `Vec` allocations.
    #[inline]
    pub fn direct_use_heaps<'a>(
        &mut self,
        items: impl Iterator<Item = Option<&'a RtObj<super::RtHeap>>> + Clone,
    ) {
        const SEL: &str = "useHeaps:count:";
        if super::copied::live_count() != 0 {
            let used = self.kept.copies();
            for h in items.clone().flatten() {
                used.heap(h);
            }
        }
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            for heap in items.flatten() {
                e.use_heap(heap.block_id())?;
            }
            Ok(())
        });
    }

    /// Direct `memoryBarrierWithScope:` / `memoryBarrierWithResources:count:`.
    #[inline]
    pub fn direct_memory_barrier(&mut self, sel: &'static str) {
        self.run_direct(sel, false, |e, _, _, _, _, _| {
            e.memory_barrier();
            Ok(())
        });
    }

    /// Direct `updateFence:`.
    #[inline]
    pub fn direct_update_fence(&mut self, fence: &rt::Fence) {
        const SEL: &str = "updateFence:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            e.update_fence(fence)?;
            Ok(())
        });
    }

    /// Direct `waitForFence:`.
    #[inline]
    pub fn direct_wait_for_fence(&mut self, fence: &rt::Fence) {
        const SEL: &str = "waitForFence:";
        self.run_direct(SEL, false, |e, _, _, _, _, _| {
            e.wait_for_fence(fence)?;
            Ok(())
        });
    }

    /// Direct `executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:`.
    #[inline]
    pub fn direct_execute_commands_indirect(
        &mut self,
        indirect_commandbuffer: &RtObj<super::RtIcb>,
        indirect_range_buffer: &RtObj<super::RtBuffer>,
        indirect_buffer_offset: u64,
    ) {
        const SEL: &str = "executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:";
        if super::copied::live_count() != 0 {
            self.kept.copies().buffer_read(indirect_range_buffer);
        }
        self.run_direct(SEL, true, |e, pipeline, _, kept, _, fills| {
            set(*pipeline)?;
            let dispatch = || {
                e.execute_commands_in_buffer_with_range(
                    indirect_commandbuffer.rt(),
                    indirect_range_buffer.rt(),
                    indirect_buffer_offset,
                )
            };
            held(fills, dispatch, unfilled_at_dispatch)
                .map_err(|refused| unmade_for(kept, SEL, refused))?;
            Ok(())
        });
    }

    /// Direct `executeCommandsInBuffer:withRange:`.
    #[inline]
    pub fn direct_execute_commands_in_buffer(
        &mut self,
        indirect_command_buffer: &RtObj<super::RtIcb>,
        execution_range: NsRange,
    ) {
        const SEL: &str = "executeCommandsInBuffer:withRange:";
        self.run_direct(SEL, true, |e, pipeline, _, kept, _, fills| {
            set(*pipeline)?;
            let range = super::icb::commands(execution_range)?;
            let dispatch =
                || e.execute_commands_in_buffer(indirect_command_buffer.rt(), range.clone());
            held(fills, dispatch, unfilled_at_dispatch)
                .map_err(|refused| unmade_for(kept, SEL, refused))?;
            Ok(())
        });
    }

    /// Direct `encodeStart*` predication commands (unbuilt).
    #[inline]
    pub fn direct_predication_start(
        &mut self,
        sel: &'static str,
        buffer: Option<&RtObj<super::RtBuffer>>,
    ) {
        if super::copied::live_count() != 0
            && let Some(b) = buffer
        {
            self.kept.copies().buffer_read(b);
        }
        self.run_direct(sel, false, |_, _, _, _, _, _| {
            Err(Stop::Unbuilt(Unbuilt::Predication))
        });
    }

    /// Direct `encodeEnd*` predication commands (unbuilt: returns `false`).
    #[inline]
    pub fn direct_predication_end(&mut self, sel: &'static str) -> bool {
        refuse(Unbuilt::Predication, sel);
        false
    }

    /// Direct `insertCompressedTextureReinterpretationFlush` (no-op when open).
    #[inline]
    pub fn direct_compressed_texture_flush(&mut self) {
        const SEL: &str = "insertCompressedTextureReinterpretationFlush";
        self.run_direct(SEL, false, |_, _, _, _, _, _| Ok(()));
    }
}

/// `Ok` where a pipeline state is set ([`Open::pipeline`]); a dispatch without one is Metal's
/// refusal.
fn set(pipeline: Option<ObjId>) -> Result<(), Stop> {
    match pipeline {
        Some(_) => Ok(()),
        None => Err(Stop::Metal("a dispatch with no pipeline state set")),
    }
}

fn unmade_for(kept: &Kept, sel: &'static str, refused: Refused<rt::Error>) -> Stop {
    if let Some(end) = refused.fill
        && skipped(sel, end)
    {
        kept.fail_internal();
        return Stop::Counted;
    }
    Stop::Rt(refused.error)
}

/// Validates a 32-bit slot range `[loc .. loc + count]` directly without `Vec` slice lengths.
#[inline]
pub(super) fn slot_range(loc: u64, count: u32) -> Result<Range<u32>, Stop> {
    let end = loc.checked_add(u64::from(count)).ok_or(WIDE)?;
    Ok(small(loc)?..small(end)?)
}

/// `value` as rt's 32 bits.
#[inline]
pub(super) fn small(value: u64) -> Result<u32, Stop> {
    u32::try_from(value).map_err(|_| WIDE)
}

/// A grid's or a threadgroup's size as rt's.
fn size(size: MtlSize) -> Result<[u32; 3], Stop> {
    Ok([small(size.width)?, small(size.height)?, small(size.depth)?])
}

/// `MTLResourceUsage` as rt's: a value of read (1), write (2) and sample (4), or none for 0, which
/// declares nothing (the module's docs, "No usage"); a bit past sample is Metal's refusal. The
/// render encoder's `useResources:` takes it too (`super::render`).
pub(super) fn resource_usage(usage: u64) -> Result<Option<rt::ResourceUsage>, Stop> {
    if usage & !7 != 0 {
        return Err(Stop::Metal("a resource usage no Metal value is"));
    }
    let bits = [
        (1, rt::ResourceUsage::READ),
        (2, rt::ResourceUsage::WRITE),
        (4, rt::ResourceUsage::SAMPLE),
    ];
    Ok((bits.into_iter())
        .filter(|&(bit, _)| usage & bit != 0)
        .map(|(_, named)| named)
        .reduce(|a, b| a | b))
}

/// rt's resource of `resource`, which a compute or render encoder's `useResources:` declares to the
/// command buffer that keeps `kept`: a texture's declaration is a use of it where it is tiled
/// (`super::tiled`).
pub(super) fn declared<'r>(
    kept: &Kept,
    resource: &'r ResourceRef<'_, RtPlatform>,
) -> rt::Resource<'r> {
    match resource {
        ResourceRef::Buffer(b) => rt::Resource::Buffer(b.rt()),
        ResourceRef::Texture(t) => {
            if let Some(tiled) = t.tiled() {
                kept.takes().used_tiled(tiled);
            }
            rt::Resource::Texture(t.rt())
        }
        ResourceRef::Icb(icb) => rt::Resource::IndirectCommandBuffer(icb.rt()),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::core::num::ToU64 as _;
    use crate::core::platform::Platform as _;
    use crate::core::platform::command::{CommandBuffer as _, CommandQueue as _};
    use crate::core::platform::device::GpuDevice as _;
    use crate::core::platform::resource::{Buffer as _, Heap as _, Library as _};
    use crate::core::platform::types::{CommandBufferStatus, MtlOrigin, MtlRegion};
    use crate::core::platform::values::{
        ComputePassDesc, HeapDesc, OptionSet, SamplerDesc, TextureDesc,
    };
    use crate::core::raise::OnFault;
    use crate::rt_platform::diag::gaps_named;
    use crate::rt_platform::unbuilt::RtRefusal;
    use crate::rt_platform::{RtBuffer, RtComputePipeline, RtQueue};

    const ADD: &[u8] = include_bytes!("../../../../tests/shaders/compute_add.metallib");
    const TGMEM: &[u8] = include_bytes!("../../../../tests/shaders/compute_tgmem.metallib");
    const TEXWRITE: &[u8] = include_bytes!("../../../../tests/shaders/compute_texwrite.metallib");
    const SAMPLE: &[u8] = include_bytes!("../../../../tests/shaders/compute_sample.metallib");
    const STAGEIN: &[u8] = include_bytes!("../../../../tests/shaders/compute_stagein.metallib");
    /// `mutdec_imageblock.metal`'s kernel, of an explicit imageblock, whose thread 0 writes the
    /// imageblock's width and height to buffer 0.
    const IMAGEBLOCK: &[u8] =
        include_bytes!("../../../../tests/shaders/mutdec_imageblock.metallib");
    const NUMBERED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/numbered_samplers.metallib"));

    fn counted(code: &str) -> u64 {
        (crate::answer::degradation_counts().into_iter())
            .find(|(c, _)| c == code)
            .map_or(0, |(_, n)| n)
    }

    /// The first `n` words of the Shared `buffer`.
    fn words(buffer: &RtObj<RtBuffer>, n: usize) -> Vec<u32> {
        assert!((4 * n).to_u64() <= buffer.length());
        // SAFETY: a Shared buffer's contents are mapped, at least `n` words long.
        unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr::<u32>(), n) }.to_vec()
    }

    /// Runs `encode` on one compute encoder of a command buffer of `queue`, of `pass`'s
    /// dispatch type (serial where `None`), ends it, commits the command buffer and waits for
    /// it: its status then.
    fn run(
        queue: &RtObj<RtQueue>,
        pass: Option<&ComputePassDesc>,
        encode: impl FnOnce(&mut RtComputeEncoder),
    ) -> CommandBufferStatus {
        let on = OnFault::Return;
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        let mut encoder = match pass {
            Some(pass) => made.new_compute_encoder_for_pass_direct(pass),
            None => made.new_compute_encoder_direct(false, 0),
        }
        .expect("a compute encoder");
        encode(&mut encoder);
        encoder.direct_end_encoding();
        assert_eq!(made.commit(on), Ok(()));
        assert_eq!(made.wait_until_completed(on), Ok(()));
        made.status()
    }

    /// Dispatches a one-dimensional grid of `n` threads, in one threadgroup.
    fn threads(encoder: &mut RtComputeEncoder, n: u64) {
        encoder.direct_dispatch_threads(MtlSize::new(n, 1, 1), MtlSize::new(n, 1, 1));
    }

    /// Binds `buffers` from slot 0, each at offset 0.
    fn bind(encoder: &mut RtComputeEncoder, buffers: &[Option<&RtObj<RtBuffer>>]) {
        let count = u32::try_from(buffers.len()).expect("slot count");
        encoder.direct_set_buffers(0, count, buffers.iter().map(|&b| (b, 0)));
    }

    /// Both forms must reach rt even without the draw extension. A newly made ICB
    /// has only reset commands, so no invocation may change the output.
    #[test]
    fn compute_command_ranges_on_vulkan() {
        use crate::core::platform::icb::IndirectCommandBuffer as _;
        use crate::core::platform::values::{FullComputePipelineDesc, IcbDesc};
        let platform = RtPlatform::new();
        let device = platform.system_default_device().expect("an rt device");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a queue");
        let library = device
            .new_library(ADD)
            .expect("never a raise")
            .expect("a metallib")
            .expect("a library");
        let function = library
            .new_function(on, "add_one")
            .expect("never a raise")
            .expect("a kernel");
        let mut desc = FullComputePipelineDesc::new(&function);
        desc.support_indirect_command_buffers = true;
        let state = device
            .new_compute_pipeline_state_full(&desc)
            .expect("a compute state")
            .expect("a flagged state");
        let d = IcbDesc {
            command_types: 1 << 5,
            inherit_pipeline_state: true,
            inherit_buffers: true,
            ..IcbDesc::default()
        };
        let icb = device
            .new_indirect_command_buffer(&d, 3, 0)
            .expect("never a raise")
            .expect("compute commands");
        assert_ne!(icb.gpu_resource_id(), 0);
        let shared = || {
            device
                .new_buffer_of_length(on, 16, 0)
                .expect("never a raise")
                .expect("a buffer")
        };
        let (out, input, range) = (shared(), shared(), shared());
        // SAFETY: each Shared buffer is mapped for four words and no work is pending.
        unsafe {
            out.contents().as_ptr::<u32>().write(19);
            input.contents().as_ptr::<u32>().write(37);
            range.contents().as_ptr::<u32>().write(1);
            range.contents().as_ptr::<u32>().add(1).write(2);
        }
        let command = queue
            .command_buffer(on)
            .expect("never a raise")
            .expect("commands");
        let mut encoder = command
            .new_compute_encoder_direct(false, 0)
            .expect("encoder");
        let buffers = [Some(&out), Some(&input)];
        encoder.direct_set_pipeline(Some(&state));
        bind(&mut encoder, &buffers);
        encoder.direct_execute_commands_in_buffer(&icb, NsRange::new(0, 2));
        encoder.direct_execute_commands_indirect(&icb, &range, 0);
        encoder.direct_end_encoding();
        assert_eq!(encoder.take_refused(), 0);
        assert_eq!(command.commit(on), Ok(()));
        assert_eq!(command.wait_until_completed(on), Ok(()));
        assert_eq!(command.status(), CommandBufferStatus::COMPLETED);
        // SAFETY: the submitted work completed, and the mapped buffer still lives.
        assert_eq!(unsafe { out.contents().as_ptr::<u32>().read() }, 19);
    }

    /// Compute encoders run rt's dispatches in their order, serial ones with the barriers their
    /// hazards need and concurrent ones at their barriers, over buffers, threadgroup memory,
    /// textures and sampler states; their command buffers keep the pipeline states they set
    /// until they complete. What rt has no form of is counted as its piece, what rt refuses as
    /// its gap by its kind, what Metal's validation stops as Metal's refusal, each such command
    /// answering that it was refused and every other that it was recorded, and the command
    /// buffer still completes.
    #[test]
    fn compute_encoders_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let metal = RtRefusal::Refused.code();
        let buffer = |length: u64| {
            let made = device.new_buffer_of_length(on, length, 0);
            made.expect("never a raise").expect("a buffer")
        };
        let holding = |values: &[u32]| {
            let made = buffer(4 * values.len().to_u64());
            // SAFETY: the Shared buffer's contents are mapped, `values` long.
            unsafe {
                let at = made.contents().as_ptr::<u32>();
                at.copy_from_nonoverlapping(values.as_ptr(), values.len());
            }
            made
        };
        let state = |bytes: &[u8], name: &str| -> RtObj<RtComputePipeline> {
            let library = device.new_library(bytes).expect("never a raise");
            let library = library.expect("a metallib").expect("a library");
            let function = library.new_function(on, name).expect("never a raise");
            let function = function.expect("a function of the table");
            let made = device.new_compute_pipeline_state_for_function(Some(&function));
            made.expect("a compute state").expect("a compute state")
        };
        let add = state(ADD, "add_one");

        // Serial: the second dispatch reads what the first wrote; a heap's use declares nothing.
        let heap = device.new_heap(&HeapDesc {
            size: 0x10000,
            heap_type: 0,
            options: vec![OptionSet::ResourceOptions(0)],
            pinned_gpu_address: None,
            pin_block: None,
        });
        let heap = heap.expect("never a raise").heap.expect("a heap");
        let (input, once, twice) = (holding(&[7, 8, 9, 10]), buffer(16), buffer(16));
        let status = run(&queue, None, |enc| {
            enc.direct_use_heaps([Some(&heap), None].into_iter());
            enc.direct_set_pipeline(Some(&add));
            bind(enc, &[Some(&once), Some(&input)]);
            threads(enc, 4);
            bind(enc, &[Some(&twice), Some(&once)]);
            enc.direct_dispatch_threadgroups(MtlSize::new(2, 1, 1), MtlSize::new(2, 1, 1));
            assert_eq!(enc.take_refused(), 0);
        });
        assert_eq!(status, done);
        assert_eq!(words(&once, 4), [8, 9, 10, 11]);
        assert_eq!(words(&twice, 4), [9, 10, 11, 12]);

        // Concurrent, ordered at its barrier.
        let concurrent = ComputePassDesc {
            dispatch_type: Some(1),
        };
        let (first, second) = (buffer(16), buffer(16));
        let status = run(&queue, Some(&concurrent), |enc| {
            enc.direct_set_pipeline(Some(&add));
            bind(enc, &[Some(&first), Some(&input)]);
            threads(enc, 4);
            enc.direct_memory_barrier("memoryBarrierWithScope:");
            bind(enc, &[Some(&second), Some(&first)]);
            threads(enc, 4);
            assert_eq!(enc.take_refused(), 0);
        });
        assert_eq!(status, done);
        assert_eq!(words(&second, 4), [9, 10, 11, 12]);

        // Threadgroup memory of the encoder's length.
        let tg_rev = state(TGMEM, "tg_reverse");
        let reversed = buffer(16);
        let status = run(&queue, None, |enc| {
            enc.direct_set_pipeline(Some(&tg_rev));
            enc.direct_set_threadgroup_memory_length(16, 0);
            bind(enc, &[Some(&reversed)]);
            threads(enc, 4);
            assert_eq!(enc.take_refused(), 0);
        });
        assert_eq!(status, done);
        assert_eq!(words(&reversed, 4), [9, 6, 3, 0]);

        // A texture written, then sampled left of its edge through a clamping sampler state.
        let made = device.new_texture(
            on,
            &platform.texture_descriptor(&TextureDesc {
                width: 4,
                usage: 3,
                ..TextureDesc::default()
            }),
        );
        let texture = made.expect("never a raise").expect("a texture");
        let sampler = device.new_sampler_state(&SamplerDesc::default());
        let sampler = sampler.expect("never a raise").expect("a sampler state");
        let tex_write = state(TEXWRITE, "tex_write");
        let sample_k = state(SAMPLE, "sample_k");
        let sampled = buffer(16);
        let status = run(&queue, None, |enc| {
            enc.direct_set_pipeline(Some(&tex_write));
            enc.direct_set_texture(Some(&texture), 0);
            threads(enc, 4);
            enc.direct_set_pipeline(Some(&sample_k));
            enc.direct_set_textures(0, 1, std::iter::once(Some(&texture)));
            enc.direct_set_samplers(0, 1, std::iter::once(Some(&sampler)));
            bind(enc, &[Some(&sampled)]);
            threads(enc, 4);
            assert_eq!(enc.take_refused(), 0);
        });
        assert_eq!(status, done);
        let mut texels = [0; 16];
        texture.read_pixels(&mut texels, 16);
        assert_eq!(
            texels,
            [
                0, 0, 128, 255, 1, 0, 128, 255, 2, 0, 128, 255, 3, 0, 128, 255
            ]
        );
        assert_eq!(words(&sampled, 4), [0xff80_0000; 4]);

        // A command buffer keeps the state's sampler lease, and its sampler index, until it completes.
        let held = device.numbering().held();
        let numbered = state(NUMBERED, "numbered_sample");
        assert_eq!(device.numbering().held(), held + 1);
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        let mut encoder = made
            .new_compute_encoder_direct(false, 0)
            .expect("a compute encoder");
        encoder.direct_set_pipeline(Some(&numbered));
        encoder.direct_end_encoding();
        assert_eq!(encoder.take_refused(), 0);
        drop(numbered);
        assert_eq!(device.numbering().held(), held + 1);
        assert_eq!(made.commit(on), Ok(()));
        assert_eq!(made.wait_until_completed(on), Ok(()));
        for _ in 0..1000 {
            if device.numbering().held() == held {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(device.numbering().held(), held);

        // What rt has no form of, what Metal's validation stops, and what records nothing.
        let (unbuilt, predication) = (Unbuilt::ComputeCommand.code(), Unbuilt::Predication.code());
        let (before, unbuilt_before, predication_before) =
            (counted(metal), counted(unbuilt), counted(predication));
        let ours = (RtRefusal::Ours.code(), counted(RtRefusal::Ours.code()));
        let gap = (RtRefusal::Gap.code(), counted(RtRefusal::Gap.code()));
        let indirect_region = "StageIn-IndirectRegion";
        let indirect_region_before = gaps_named(indirect_region);
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        let mut encoder = made
            .new_compute_encoder_direct(false, 0)
            .expect("a compute encoder");
        let mut check = |f: &mut dyn FnMut(&mut RtComputeEncoder)| -> bool {
            f(&mut encoder);
            encoder.take_refused() == 0
        };
        let answers = vec![
            check(&mut |e| e.direct_dispatch_threads_indirect(Some(&input))),
            check(&mut |e| e.direct_set_stage_in_region_indirect(&input, 0)),
            check(&mut |e| {
                e.direct_predication_start(
                    "encodeStartIf:offset:comparison:referenceValue:",
                    None,
                );
            }),
            check(&mut |e| e.direct_predication_start("encodeStartElse", None)),
            check(&mut |e| threads(e, 4)),
            check(&mut |e| e.direct_set_pipeline(Some(&add))),
            check(&mut |e| e.direct_dispatch_threadgroups_indirect(None, 0, MtlSize::new(1, 1, 1))),
            check(&mut |e| e.direct_set_pipeline(None)),
            check(&mut |e| threads(e, 4)),
            check(&mut |e| {
                e.direct_set_buffers(u64::MAX, 1, std::iter::once((Some(&input), 0)));
            }),
            check(&mut |e| {
                e.direct_use_resources(8, std::iter::once(Some(ResourceRef::Buffer(&input))));
            }),
            check(&mut |e| e.direct_set_texture(None, u64::MAX)),
            check(&mut |e| e.direct_set_buffer_offset(0, 5)),
            check(&mut |e| {
                e.direct_use_resources(1, [None, Some(ResourceRef::Buffer(&input))].into_iter());
            }),
            check(&mut |e| e.direct_set_imageblock_width(16, 16)),
            check(&mut |e| e.direct_compressed_texture_flush()),
            check(&mut |e| e.direct_set_visible_function_table(None, 0)),
            check(&mut |e| {
                e.direct_set_stage_in_region(MtlRegion {
                    origin: MtlOrigin::default(),
                    size: MtlSize::new(4, 1, 1),
                });
            }),
        ];
        // Each command answers whether rt recorded it: refused where it stopped, each stop
        // counted below (the indirect dispatchThreads, the indirect stage-in region, the two
        // predication starts, six of Metal's refusals and rt's own), recorded otherwise.
        let refused = answers.iter().filter(|&&ok| !ok).count();
        assert_eq!(refused, 1 + 1 + 2 + 6 + 1, "{answers:?}");
        assert_eq!(
            (answers[0], answers[5], answers[answers.len() - 1]),
            (false, true, true),
            "the indirect dispatchThreads, a pipeline state, the stage-in region"
        );
        assert!(!encoder.direct_predication_end("encodeEndIf"));
        assert!(!encoder.direct_predication_end("encodeEndWhile"));
        assert!(
            !encoder.direct_predication_end("encodeEndDoWhile:offset:comparison:referenceValue:")
        );
        encoder.direct_end_encoding();
        encoder.direct_set_buffer_offset(0, 0);
        assert_eq!(encoder.take_refused(), 1);
        assert_eq!(made.commit(on), Ok(()));
        assert_eq!(made.wait_until_completed(on), Ok(()));
        assert_eq!(made.status(), done);
        // The indirect dispatchThreads alone; the indirect stage-in region is rt's gap, by its
        // kind.
        assert_eq!(counted(unbuilt), unbuilt_before + 1);
        assert_eq!(counted(gap.0), gap.1 + 1);
        assert_eq!(gaps_named(indirect_region), indirect_region_before + 1);
        assert_eq!(counted(predication), predication_before + 5);
        // A dispatch with none set, a nil indirect buffer, a dispatch with nil set, slot range
        // overflow, usage 8, an index past 32 bits, and a command after `endEncoding`; and rt's
        // refusal on a rule of its own of an empty slot's offset (`Refusal::NoBufferAtIndex`).
        assert_eq!(counted(metal), before + 7);
        assert_eq!(counted(ours.0), ours.1 + 1);

        // A nil resource of a concurrent encoder, and a dispatch type Metal names none of.
        let before = counted(metal);
        assert_eq!(
            run(&queue, Some(&concurrent), |enc| {
                enc.direct_use_resources(1, std::iter::once(None));
                assert_eq!(enc.take_refused(), 1);
            }),
            done
        );
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        let unknown = ComputePassDesc {
            dispatch_type: Some(7),
        };
        assert!(made.new_compute_encoder_for_pass_direct(&unknown).is_none());
        assert_eq!(counted(metal), before + 2);
        drop(made);
    }

    /// Each dispatch rt encodes moves its form's count on the counts line by one, as
    /// `fold_metrics` folds them: a direct `dispatchThreads` ([`DISPATCHES_DIRECT_CODE`]) and an
    /// indirect `dispatchThreadgroups` ([`DISPATCHES_INDIRECT_CODE`]), each running its grid; a
    /// dispatch with no pipeline state set, Metal's refusal, moves neither.
    #[test]
    fn each_dispatch_rt_encodes_counts_by_its_form_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let holding = |values: &[u32]| {
            let length = 4 * values.len().to_u64();
            let made = device.new_buffer_of_length(on, length, 0);
            let made = made.expect("never a raise").expect("a buffer");
            // SAFETY: the Shared buffer's contents are mapped, `values` long.
            unsafe {
                let at = made.contents().as_ptr::<u32>();
                at.copy_from_nonoverlapping(values.as_ptr(), values.len());
            }
            made
        };
        let library = device.new_library(ADD).expect("never a raise");
        let library = library.expect("a metallib").expect("a library");
        let kernel = library.new_function(on, "add_one");
        let kernel = kernel.expect("never a raise").expect("the kernel");
        let made = device.new_compute_pipeline_state_for_function(Some(&kernel));
        let add = made.expect("a compute state").expect("a compute state");
        let counts = || {
            crate::rt_platform::device::fold_metrics();
            [
                counted(DISPATCHES_DIRECT_CODE),
                counted(DISPATCHES_INDIRECT_CODE),
            ]
        };
        let (input, groups) = (holding(&[7, 8, 9, 10]), holding(&[2, 1, 1]));
        let (direct, indirect) = (holding(&[0; 4]), holding(&[0; 4]));
        let [direct_before, indirect_before] = counts();

        let status = run(&queue, None, |enc| {
            threads(enc, 4);
            assert_eq!(enc.take_refused(), 1);
            enc.direct_set_pipeline(Some(&add));
            bind(enc, &[Some(&direct), Some(&input)]);
            threads(enc, 4);
            assert_eq!(enc.take_refused(), 0);
        });
        assert_eq!(status, done);
        assert_eq!(words(&direct, 4), [8, 9, 10, 11]);
        assert_eq!(counts(), [direct_before + 1, indirect_before]);

        let status = run(&queue, None, |enc| {
            enc.direct_set_pipeline(Some(&add));
            bind(enc, &[Some(&indirect), Some(&input)]);
            enc.direct_dispatch_threadgroups_indirect(Some(&groups), 0, MtlSize::new(2, 1, 1));
            assert_eq!(enc.take_refused(), 0);
        });
        assert_eq!(status, done);
        assert_eq!(words(&indirect, 4), [8, 9, 10, 11]);
        assert_eq!(counts(), [direct_before + 1, indirect_before + 1]);
    }

    /// A kernel's explicit imageblock runs at the size `setImageblockWidth:height:` set last on
    /// its encoder, direct or indirect, and at 1 by 1 before the encoder sets one, as Metal's
    /// does: `mutdec_imageblock` writes the extent its imageblock answers. A size rt refuses (not
    /// a power of two, or more than 1024 cells), which Metal's validation layer stops, is counted
    /// as Metal's refusal, and so is a size past 32 bits; the dispatches after them run at the
    /// size set before, and the command buffer completes.
    #[test]
    fn a_kernel_s_imageblock_runs_at_its_encoder_s_size_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let metal = RtRefusal::Refused.code();
        let holding = |values: &[u32]| {
            let length = 4 * values.len().to_u64();
            let made = device.new_buffer_of_length(on, length, 0);
            let made = made.expect("never a raise").expect("a buffer");
            // SAFETY: the Shared buffer's contents are mapped, `values` long.
            unsafe {
                let at = made.contents().as_ptr::<u32>();
                at.copy_from_nonoverlapping(values.as_ptr(), values.len());
            }
            made
        };
        let library = device.new_library(IMAGEBLOCK).expect("never a raise");
        let library = library.expect("a metallib").expect("a library");
        let kernel = library.new_function(on, "mutdec_imageblock");
        let kernel = kernel.expect("never a raise").expect("the kernel");
        let made = device.new_compute_pipeline_state_for_function(Some(&kernel));
        let state = made.expect("a compute state").expect("a compute state");
        // Each dispatch's extent, in a buffer of its own that no dispatch wrote before.
        let guard = 0xdead_beef;
        let extents: Vec<_> = (0..4).map(|_| holding(&[guard; 2])).collect();
        let groups = holding(&[1, 1, 1]);
        // One threadgroup of `width` by `height` threads, each a cell of the imageblock.
        let one_group = |enc: &mut RtComputeEncoder, width, height| {
            enc.direct_dispatch_threadgroups(
                MtlSize::new(1, 1, 1),
                MtlSize::new(width, height, 1),
            );
        };
        let before = counted(metal);
        let status = run(&queue, None, |enc| {
            enc.direct_set_pipeline(Some(&state));
            bind(enc, &[Some(&extents[0])]);
            one_group(enc, 1, 1);
            enc.direct_set_imageblock_width(4, 2);
            bind(enc, &[Some(&extents[1])]);
            one_group(enc, 4, 2);
            enc.direct_set_imageblock_width(24, 1);
            enc.direct_set_imageblock_width(64, 32);
            enc.direct_set_imageblock_width(1 << 32, 1);
            assert_eq!(enc.take_refused(), 3);
            bind(enc, &[Some(&extents[2])]);
            one_group(enc, 4, 2);
            // 1024 cells, Metal's most, which rt takes.
            enc.direct_set_imageblock_width(1024, 1);
            enc.direct_set_imageblock_width(4, 4);
            bind(enc, &[Some(&extents[3])]);
            enc.direct_dispatch_threadgroups_indirect(Some(&groups), 0, MtlSize::new(4, 4, 1));
            assert_eq!(enc.take_refused(), 0);
        });
        assert_eq!(status, done);
        assert_eq!(words(&extents[0], 2), [1, 1]);
        assert_eq!(words(&extents[1], 2), [4, 2]);
        assert_eq!(words(&extents[2], 2), [4, 2]);
        assert_eq!(words(&extents[3], 2), [4, 4]);
        assert_eq!(counted(metal), before + 3);

        // A new encoder runs at 1 by 1 again.
        let fresh = holding(&[guard; 2]);
        let status = run(&queue, None, |enc| {
            enc.direct_set_pipeline(Some(&state));
            bind(enc, &[Some(&fresh)]);
            one_group(enc, 1, 1);
            assert_eq!(enc.take_refused(), 0);
        });
        assert_eq!(status, done);
        assert_eq!(words(&fresh, 2), [1, 1]);
    }

    /// A kernel's `[[stage_in]]` attribute of a fixed layout stride that steps by the thread's
    /// position in X is fetched by the encoder's stage-in region (`setStageInRegion:`): thread `x`
    /// reads element `origin + x / rate` (`stage_in_k` writes it plus `0x100`), at a step rate of
    /// 1 and of 2, and through an indexed step element `origin + index[x / rate]`, at a step rate
    /// of 3, every thread inside the region. A stage-in region read from a buffer is rt's gap,
    /// counted by its kind, and the dispatch after it fetches by the region set before it. A
    /// layout of `MTLBufferLayoutStrideDynamic` is fetched at the stride its buffer's bind gives
    /// (`setBuffers:offsets:attributeStrides:withRange:`, `setBufferOffset:attributeStride:atIndex:`).
    #[test]
    fn a_kernel_s_stage_in_is_fetched_by_the_stage_in_region_on_vulkan() {
        use crate::core::platform::values::{
            AttributeDesc, BufferLayoutDesc, FullComputePipelineDesc, StageInputDesc,
        };
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let holding = |values: &[u32]| {
            let length = 4 * values.len().to_u64();
            let made = device.new_buffer_of_length(on, length, 0);
            let made = made.expect("never a raise").expect("a buffer");
            // SAFETY: the Shared buffer's contents are mapped, `values` long.
            unsafe {
                let at = made.contents().as_ptr::<u32>();
                at.copy_from_nonoverlapping(values.as_ptr(), values.len());
            }
            made
        };
        let library = device.new_library(STAGEIN).expect("never a raise");
        let library = library.expect("a metallib").expect("a library");
        let kernel = library.new_function(on, "stage_in_k");
        let kernel = kernel.expect("never a raise").expect("the kernel");
        // Attribute 0, a `UInt` at offset 0 of buffer 1, whose one layout is `layout`.
        let stage_input = |layout: BufferLayoutDesc| StageInputDesc {
            layouts: vec![layout],
            attributes: vec![AttributeDesc {
                attribute_index: 0,
                format: 36,
                offset: 0,
                buffer_index: 1,
            }],
            index_type: 1,
            index_buffer_index: 2,
        };
        // A layout of buffer 1 of `stride` bytes, stepped by `step` (`MTLStepFunction`) at `rate`.
        let layout = |stride: u64, step: u64, rate: u64| BufferLayoutDesc {
            buffer_index: 1,
            stride,
            step_function: step,
            step_rate: rate,
        };
        let make = |layout: BufferLayoutDesc| {
            let desc = FullComputePipelineDesc {
                stage_input: Some(stage_input(layout)),
                ..FullComputePipelineDesc::new(&kernel)
            };
            device.new_compute_pipeline_state_full(&desc)
        };
        let made = |layout: BufferLayoutDesc| {
            let made = make(layout).map_err(|error| error.description);
            let made = made.expect("rt makes a stage input of a fixed stride");
            made.expect("a compute state")
        };
        // Element `e` of buffer 1 holds `0x10 + e`, and of buffer 2, the index buffer of an
        // indexed step (`index_buffer_index` 2, `UInt32`), `20 + 2e`.
        let elements: Vec<u32> = (0..32).map(|e| 0x10 + e).collect();
        let input = holding(&elements);
        let indices: Vec<u32> = (0..8).map(|e| 20 + 2 * e).collect();
        let index = holding(&indices);
        let region = |x: u64, width: u64| MtlRegion {
            origin: MtlOrigin { x, y: 0, z: 0 },
            size: MtlSize::new(width, 1, 1),
        };
        // `MTLStepFunctionThreadPositionInGridX` and `MTLStepFunctionThreadPositionInGridXIndexed`.
        let (by_x, by_x_indexed) = (5, 7);

        // Each thread's element is the region's origin plus its position over the step rate, and
        // through an indexed step the region's origin plus the index at its position over the step
        // rate, as an M3 Max answers (measured: metal2vulkan's recording of its case
        // `stage-in-region-clamps`, rows `x_o2_r4_g8`, `x_rate2_o1_r2_g8` and
        // `xi_rate3_o2_r4_g12`, whose buffers these are). Every thread here is inside the region:
        // Metal leaves a thread past it undefined. By row: the step function and rate, the
        // region's origin and size, and what each thread writes.
        let rows: [(u64, u64, u64, u64, &[u32]); 3] = [
            (by_x, 1, 2, 4, &[0x112, 0x113, 0x114, 0x115]),
            (
                by_x,
                2,
                1,
                8,
                &[0x111, 0x111, 0x112, 0x112, 0x113, 0x113, 0x114, 0x114],
            ),
            (
                by_x_indexed,
                3,
                2,
                4,
                &[
                    0x126, 0x126, 0x126, 0x128, 0x128, 0x128, 0x12a, 0x12a, 0x12a, 0x12c, 0x12c,
                    0x12c,
                ],
            ),
        ];
        for (step, rate, origin, width, expected) in rows {
            let state = made(layout(4, step, rate));
            let out = holding(&vec![0; expected.len()]);
            let status = run(&queue, None, |enc| {
                enc.direct_set_pipeline(Some(&state));
                bind(enc, &[Some(&out), Some(&input), Some(&index)]);
                enc.direct_set_stage_in_region(region(origin, width));
                threads(enc, expected.len().to_u64());
                assert_eq!(enc.take_refused(), 0);
            });
            assert_eq!(status, done, "step {step}, rate {rate}");
            let written = words(&out, expected.len());
            assert_eq!(written, expected, "step {step}, rate {rate}");
        }

        // A region read from a buffer (origin 0, size 4) is refused, counted, and the region set
        // before it (origin 2) is the one the dispatch fetches by.
        let state = made(layout(4, by_x, 1));
        let (out, indirect) = (holding(&[0; 4]), holding(&[0, 0, 0, 4, 1, 1]));
        let refused = gaps_named("StageIn-IndirectRegion");
        let status = run(&queue, None, |enc| {
            enc.direct_set_pipeline(Some(&state));
            bind(enc, &[Some(&out), Some(&input)]);
            enc.direct_set_stage_in_region(region(2, 4));
            enc.direct_set_stage_in_region_indirect(&indirect, 0);
            assert_eq!(enc.take_refused(), 1);
            threads(enc, 4);
            assert_eq!(enc.take_refused(), 0);
        });
        assert_eq!(status, done);
        assert_eq!(gaps_named("StageIn-IndirectRegion"), refused + 1);
        assert_eq!(words(&out, 4), [0x112, 0x113, 0x114, 0x115]);

        // A layout of `MTLBufferLayoutStrideDynamic` stepped by X, its stride the bind's: thread
        // `x` reads the word at byte `offset + stride * (origin + x)` of buffer 1, as Metal's docs
        // for the dynamic stride give. Bound at stride 8 from offset 0, then moved to offset 4 at
        // stride 12, each after a plain bind and over a region of origin 1.
        let state = made(layout(u64::MAX, by_x, 1));
        let out = holding(&[0; 4]);
        let bound = [Some(&out), Some(&input)];
        let fetched = |stride_bind: &dyn Fn(&mut RtComputeEncoder)| {
            let status = run(&queue, None, |enc| {
                enc.direct_set_pipeline(Some(&state));
                bind(enc, &bound);
                stride_bind(enc);
                enc.direct_set_stage_in_region(region(1, 4));
                threads(enc, 4);
                assert_eq!(enc.take_refused(), 0);
            });
            assert_eq!(status, done);
            words(&out, 4)
        };
        assert_eq!(
            fetched(&|enc| {
                enc.direct_set_buffers_strides(
                    0,
                    2,
                    [(Some(&out), 0, 0), (Some(&input), 0, 8)].into_iter(),
                );
            }),
            [0x112, 0x114, 0x116, 0x118]
        );
        assert_eq!(
            fetched(&|enc| enc.direct_set_buffer_offset_stride(4, 12, 1)),
            [0x114, 0x117, 0x11a, 0x11d]
        );
    }

    /// A declaration of no usage (`useResources:count:usage:` of 0) declares nothing and is no
    /// refusal, in a serial and in a concurrent encoder (the module's docs, "No usage"), where a
    /// usage with a bit past sample is Metal's refusal, counted; the dispatch after either runs.
    #[test]
    fn a_declaration_of_no_usage_is_no_refusal_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let done = CommandBufferStatus::COMPLETED;
        let metal = RtRefusal::Refused.code();
        let buffer = || {
            let made = device.new_buffer_of_length(on, 16, 0);
            made.expect("never a raise").expect("a buffer")
        };
        let library = device.new_library(ADD).expect("never a raise");
        let library = library.expect("a metallib").expect("a library");
        let function = library.new_function(on, "add_one").expect("never a raise");
        let function = function.expect("a function of the table");
        let add = device.new_compute_pipeline_state_for_function(Some(&function));
        let add = add.expect("a compute state").expect("a compute state");
        let concurrent = ComputePassDesc {
            dispatch_type: Some(1),
        };
        for (pass, kind) in [(None, "serial"), (Some(&concurrent), "concurrent")] {
            for (usage, refused) in [(0, 0), (8, 1)] {
                let (output, input) = (buffer(), buffer());
                // SAFETY: the Shared buffer's contents are mapped, 4 words long.
                unsafe {
                    let at = input.contents().as_ptr::<u32>();
                    at.copy_from_nonoverlapping([1, 2, 3, 4].as_ptr(), 4);
                }
                let declared = [
                    Some(ResourceRef::Buffer(&input)),
                    Some(ResourceRef::Buffer(&output)),
                ];
                let before = counted(metal);
                let status = run(&queue, pass, |enc| {
                    enc.direct_use_resources(usage, declared.into_iter());
                    assert_eq!(u64::from(enc.take_refused()), refused, "{kind} {usage}");
                    enc.direct_set_pipeline(Some(&add));
                    bind(enc, &[Some(&output), Some(&input)]);
                    threads(enc, 4);
                    assert_eq!(enc.take_refused(), 0);
                });
                assert_eq!(status, done, "{kind} {usage}");
                assert_eq!(counted(metal), before + refused, "{kind} {usage}");
                assert_eq!(words(&output, 4), [2, 3, 4, 5], "{kind} {usage}");
            }
        }
    }

    /// A placement heap's buffers are one resource to a serial encoder's hazards, as Metal tracks a
    /// heap's resources as one: a dispatch that reads one of its buffers after a dispatch wrote
    /// another, at other bytes, waits for it behind a barrier, where two buffers of no heap take
    /// none.
    #[test]
    fn a_heap_s_buffers_are_one_resource_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let buffer = || {
            let made = device.new_buffer_of_length(on, 16, 0);
            made.expect("never a raise").expect("a buffer")
        };
        let library = device.new_library(ADD).expect("never a raise");
        let library = library.expect("a metallib").expect("a library");
        let function = library.new_function(on, "add_one").expect("never a raise");
        let function = function.expect("a function of the table");
        let add = device.new_compute_pipeline_state_for_function(Some(&function));
        let add = add.expect("a compute state").expect("a compute state");
        // Tracked, so that Metal itself orders the heap's buffers.
        let heap = device.new_heap(&HeapDesc {
            size: 0x10000,
            heap_type: 1,
            options: vec![OptionSet::ResourceOptions(0x200)],
            pinned_gpu_address: None,
            pin_block: None,
        });
        let heap = heap.expect("never a raise").heap.expect("a placement heap");
        let placed = |offset| {
            let made = heap.new_buffer_of_length(16, 0, offset);
            made.expect("never a raise").expect("a buffer in the heap")
        };
        let input = buffer();
        let barriers = || {
            crate::rt_platform::device::metrics()
                .expect("rt's metrics")
                .barriers
        };
        // The barriers of one encoder that writes `written`, then reads `read` into a buffer of
        // its own.
        let barriers_between = |written: &RtObj<RtBuffer>, read: &RtObj<RtBuffer>| {
            let out = buffer();
            let before = barriers();
            let status = run(&queue, None, |enc| {
                enc.direct_set_pipeline(Some(&add));
                bind(enc, &[Some(written), Some(&input)]);
                threads(enc, 4);
                bind(enc, &[Some(&out), Some(read)]);
                threads(enc, 4);
                assert_eq!(enc.take_refused(), 0);
            });
            assert_eq!(status, CommandBufferStatus::COMPLETED);
            barriers() - before
        };
        let apart = barriers_between(&buffer(), &buffer());
        let in_heap = barriers_between(&placed(0), &placed(0x100));
        assert_eq!(in_heap, apart + 1);
    }
}
