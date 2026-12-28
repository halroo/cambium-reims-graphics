//! The rt platform's command buffers ([`RtCommandBuffer`]): rt's, each recorded as it is encoded
//! and handed to rt's submit thread at its commit.
//!
//! - **Handlers.** rt runs a command buffer's scheduled handlers on its submit thread before the
//!   submission goes to the driver (after it, for one that presents a drawable), one held at
//!   `Committed` for a shared event's value among them, once the submit thread stages it; and its
//!   completed handlers on its completion thread, each kind in the order added. Core's
//!   submission handlers run before its scheduled handlers, and its completion-seen handlers before
//!   its completed handlers, whatever the order they were added in: so the command buffer holds
//!   each kind until its commit, which hands rt one scheduled handler that runs the submission
//!   handlers and then the scheduled ones, and one completed handler that runs the completion-seen
//!   handlers and then the completed ones. A submission handler therefore runs on rt's submit
//!   thread, never inside the commit. A handler added after the commit is Metal's refusal
//!   (its validation stops it): counted (`rt-refused-metal`), and it never runs.
//! - **What a completed handler learns**: rt's status and error then, and its GPU times, in
//!   nanoseconds of rt's host clock (`metal2vulkan_runtime::host_time`); none where either is 0,
//!   as for a command buffer that ended with an error. rt's errors are Metal's
//!   `MTLCommandBufferErrorDomain` codes, as Metal answers its GPU's recovery (measured on the M3
//!   Max, macOS 27.0.1, the bundle's `rgfxCommandBufferError`): of the work a lost device ends,
//!   the hang `Timeout` (2) and its victims `Internal` (1). Metal's hang is the oldest command
//!   buffer not complete: here the earliest submitted of those rt ends as in flight
//!   (`DeviceLost { in_flight: true }`), which is the first of them it ends, as its completion
//!   thread ends the work in flight in its order of submission. It is answered as the hang, once
//!   for the device ([`RtDevice::loss`]); every other command buffer rt ends at the loss or after
//!   (in flight after it, held, not yet submitted or committed later) is a victim, so where none
//!   was in flight every one is. A command buffer rt ended without running (its device quiesced,
//!   its queue abandoned) is `Internal` (1) too. One rt failed for a command that used a texture
//!   of `Memoryless` storage as Metal fails it (rt's `InvalidResource`: a blit that reads or
//!   writes one, mipmaps of one past its first level, a draw or a dispatch whose function uses a
//!   texture slot that holds one, a `useResource:` of one, a pass that resolves into one) is
//!   `InvalidResource` (9), as Metal's is (metal2vulkan's probes `memoryless_uses.m` and
//!   `memoryless_bind.m`, an M3 Max under macOS 27.0.1). One rt ended because the submission of
//!   a part of it ran out of memory twice, its device kept (rt's `OutOfMemory`), is
//!   `OutOfMemory` (8), the code Metal names for it. Each command buffer's answer is made as it
//!   completes, by a completed handler its commit adds ahead of core's ([`Failure`]), and kept:
//!   its handlers and `error` read the same one.
//! - **A lost device's line.** rt writes nothing at a loss of this device generation:
//!   the first of its command buffers that fails with the device lost writes one line on stderr
//!   for the device, naming its GPU (name, PCI vendor and device IDs), the Vulkan call the device
//!   was first lost at and what it returned (rt's `Device::loss`, set before any command buffer
//!   ends with the device lost: rt's own call, or a window swapchain's that met the loss first,
//!   which the swapchain reports to rt, rt's `Device::report_loss`), and how many of its command
//!   buffers were committed and not complete then, the one failing among them ([`DeviceLoss`]).
//!   A line right after it says when the loss came against the GPU's last completion rt saw
//!   (rt's `Device::loss_timing`, set with `Device::loss`): how long before the loss the
//!   completion thread last saw the device's work complete, and how many command buffers were in
//!   flight then, or that it saw none complete; how long the failing call was inside the driver,
//!   where rt timed it (a submission, a GPU wait or a queue check), and,
//!   for a failing `vkQueueSubmit2`, whether one of rt's frees ran beside it; rt's frees in flight
//!   at the loss; and the ranges rt freed in the second before the loss, as a fault report names
//!   them (or that rt gave no time of the loss, which it gives for every loss it knows). Where rt
//!   named the call, the fault's lines follow
//!   (`super::fault`): the driver's report of the fault (rt's `DeviceLoss::fault`, or that rt
//!   read none, then rt's record of the last command buffers, read from the device), and each
//!   address it names placed among the decoders' live objects and the blocks the host sees, with
//!   the nearest below and above where none holds it, and among the tables' objects' ranges
//!   released before the loss. Two lines
//!   follow, whether rt named the call or not: the command buffers committed and
//!   not complete, the oldest committed first, each with its context, its commit's time and its
//!   encoders' kinds, and, for one of the host's own, what its encoders render into and bind and
//!   what its blits read and write, by the guest's ids and the host's roles (a window
//!   swapchain's image, the scanout's import, ...); and what the oldest's encoders name: its
//!   render passes' attachments, the heaps and resources they declare and the buffers they bind
//!   (`super::fault`'s docs, "The command buffers in flight"). Then, where the library set one
//!   ([`at_loss`]), a line of what the GPU's other users in the process answer, given the
//!   device's DXGI adapter: on Windows, why each Direct3D device the library's video holds on
//!   that adapter was removed, read there and nowhere else. Each commit adds its command buffer
//!   to its device's list before rt has it, and its first completed handler takes it off; a
//!   window swapchain's clear at its retire, which the swapchain commits on rt itself, is listed
//!   from before its commit until the swapchain's wait for it returns ([`DeviceLoss::listing`]).
//!   Each command buffer that fails with the device lost is counted, `rt-device-lost`, in the
//!   process's degradation counts (docs/conventions.md). Then each command buffer rt ends as in
//!   flight writes a line of its own, naming the work the guest knows it by, as its caller named
//!   it (`CommandBuffer::names_work`): the guest's command buffer, by its object id, and the
//!   object ids of the first compute and the first render pipeline state its encoders set, or
//!   `none`; one the caller named nothing for, the host's own, says so, with its encoders as its
//!   entry on the list names them (`super::fault::Flights::told`). A command buffer cut in
//!   parts writes one line however many of its parts are lost in flight. The first
//!   [`IN_FLIGHT_NAMED`] write theirs, and the next a line that the rest are counted only: each is
//!   counted, `rt-device-lost-in-flight`. The device is lost from rt's
//!   `Device::loss` on ([`RtDevice::is_lost`]): its swapchains make no Vulkan call on it but their
//!   ends' destroys (`super::swapchain`'s docs, "A lost device").
//!   One its caller failed for a deferred buffer's memory rt refused
//!   (`CommandBuffer::fail_out_of_memory`, `super::buffer`'s "Deferred memory") ends with
//!   `OutOfMemory` (8) where rt gave it no error of its own: its status, once rt's is completed,
//!   is an error, and its error, then, that one. One a dispatch of which its stage's fill skipped
//!   (`super::compute`, [`Kept::fail_internal`]), or that its caller failed for a command it added
//!   for itself that rt refused (`CommandBuffer::fail_internal`), ends so with `Internal` (1). The
//!   first set is the one it ends with.
//! - **Encoders**: blit encoders ([`super::blit`]), compute encoders ([`super::compute`]), of
//!   the serial dispatch type or the descriptor's (another value is Metal's refusal, nil), and
//!   render encoders ([`super::render`]) of the pass the descriptor keeps
//!   ([`super::descriptor`]): a pass Metal refuses, or rt does, is nil, counted.
//! - **Copies of host pages** (`super::copied`): its encoders note each copy they set or declare
//!   an object over, as Metal makes resident only those, and its commit adds its process's
//!   escaped copies, which the caller names before any encoder (`reaches_escaped`) and its parts
//!   take from it, when its commands may reach unbound memory (`rt::CommandBuffer::reads_unbound`
//!   or `writes_unbound`), declaring each escaped one to rt (`declare_read_block` when only
//!   `reads_unbound` holds, or `use_heap` in an encoder of rt's of its own with no dispatch when
//!   `writes_unbound` holds; `super::copied`'s docs, "Declared to rt"); before copying in,
//!   `refine_writes` demotes copies whose block `rt.wrote_block` proves no command wrote to
//!   read-only when `!writes_unbound`. Its commit copies the CPU's writes into those before rt is
//!   handed the command buffer, and where a use of one can still write it its first completed
//!   handler merges the GPU's writes back into their pages, before core's completion-seen
//!   handlers.
//! - **Handed on** ([`hand_on`]): the completed handlers of a command buffer whose first merges a
//!   copy back do not run on rt's completion thread, which retires every queue's work and would
//!   wait for the merge, but on the platform's queue of handlers handed on
//!   (`reims-vgpu.rt-handed-on`), one at a time, in the order rt's thread handed them on; and so
//!   do those of every command buffer rt completes while handlers handed on have not yet run, so
//!   each queue's completed handlers run in the order rt completes its command buffers, as
//!   before. `waitUntilCompleted` returns once they ran, as rt's does for those it runs; on that
//!   queue, as on rt's thread, it answers at once for a command buffer completed and is rt's
//!   refusal for one not yet completed (`WaitOnOwnThread`), which would wait for itself.
//! - **What it keeps**: the pipeline states its encoders set ([`Kept`]), from their set until it
//!   completes, released after its completed handlers ran. It keeps no texture or sampler state:
//!   an index of the platform's own their release gives back waits for every command buffer
//!   committed before the release, by the device's commit order (`super::texture`'s
//!   `OwnIndices`), which its first completed handler advances as it takes it off the device's
//!   command buffers in flight (`super::fault`'s `Flights`).
//! - **Tiled textures the platform takes itself** (`super::tiled`): its encoders note each such
//!   texture they use whose bytes are to take, and its commit takes them first, in a command
//!   buffer committed ahead of it.
//! - **A signal as it is scheduled** (`encodeSignalEventScheduled:value:`) sets the shared
//!   event's value in the scheduled handler, as Metal signals it once the command buffer is
//!   scheduled, in its order among the scheduled handlers.
//! - **Parts.** The parts are rt command buffers of one queue, with a shared logical-parts token.
//!   `part` makes an uncommitted candidate. `split` and `commit_part` commit a continuing part,
//!   and the final `commit` seals the token once any continuing part was accepted. Discarding an
//!   uncommitted candidate leaves no submission in the queue. A synchronous refusal of a part
//!   raises to the decoder, which finishes the guest buffer through its ordinary failure path.
//!   rt keeps each part's own completion, so `set_completion_joins_next` keeps the trait's default.
//!   A command buffer is kept whole ([`KeptWhole`], in its order) while an encoder is open, under
//!   protection options or once an encoder was made under them, once it signals an event as it
//!   is scheduled, and once committed. rt's indirect command buffers are read by the GPU as an
//!   execution runs, whichever part holds it (`super::icb`), and rt builds no rate map, residency
//!   or command predication, so no other reason holds; and it notes no way Metal's GPU fails a
//!   command buffer from an encoder on, so `commit_part` never answers [`PartCut::Fails`] and
//!   `fold`, the Vulkan platform's with nothing noted, lets the later part go. The guest buffer's
//!   status, error, GPU times and handlers are core's, from its parts. Each part's entry in its
//!   device's command buffers in flight says which part it is, by its number among the parts
//!   committed, and how many there are, or have been so far while the last is to come
//!   (`super::fault::CbParts`): a `split` or `commit_part` commits a part that is not the last.
//! - **Its tag**: each commit gives rt's command buffer the guest's command buffer's object id
//!   as its tag, by which rt's record of its queue's last command buffers names it
//!   (`super::fault`'s docs, "rt's record of the last command buffers"); one of the host's own
//!   keeps rt's 0.
//! - **Protection options** other than 0 are unbuilt ([`Unbuilt::Protection`]): rt protects no
//!   work, and the command buffer runs as one without them.
//! - **The trace** (`core::trace`), where it is on: each command buffer's completion writes the
//!   Vulkan platform's `cbdone`, with its commit's time and rt's submission and GPU times
//!   ([`trace_commit`]), so a traced walk splits a command buffer's wait at its submission's end
//!   and its GPU's start and end; each signal and wait of an event it encodes, as rt takes it,
//!   writes `evsignal` or `evwait`, and a shared event's signal at its scheduling `evsched`, with
//!   the command buffer, as its `cbdone` names it, the event and the value
//!   ([`trace_event_op`]), so a traced walk finds the command buffer that signals the value
//!   another waits for; and commits and completions write rt's metrics, first-use waits and
//!   lowerings among them, at most every 50 ms ([`trace_metrics`]).
//! - **The trip** (`core::trip`), where the host installed its clock: when rt's completed handler
//!   entered, on the thread that runs the decoder's handlers, and each commit's call into rt.
//!
//! Every call rt refuses answers as Metal's answers where it fails (nothing encoded, nil, no
//! wait), counted under the refusal's kind ([`rt_refused`]); never a death.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use metal2vulkan_runtime as rt;

use crate::core::platform::command::{
    CommandBuffer, CompletedHandler, CompletedInfo, EscapedCopies, ScheduledHandler, WorkNames,
    run_completed,
};
use crate::core::platform::event::EventRef;
use crate::core::platform::os::Clock as _;
use crate::core::platform::types::{CommandBufferStatus, NsErrorText};
use crate::core::platform::values::ComputePassDesc;
use crate::core::platform::{Handle, Platform};
use crate::core::raise::refusals;
use crate::core::raise::{OnFault, RaiseResult};
use crate::core::rt::{BlockEnv, SerialQueue};
use crate::core::sync::{Condvar, Mutex};
use crate::core::trace;

use super::blit::RtBlitEncoder;
use super::compute::RtComputeEncoder;
use super::device::RtDevice;
use super::diag::{Use, Uses};
use super::pipeline::Lease;
use super::render::RtRenderEncoder;
use super::texture::{RtTexture, refused_metal};
use super::tiled::Takes;
use super::unbuilt::{RtRefusal, Unbuilt, refuse, refused_as, rt_refused, rt_refused_create};
use super::{RtObj, RtPlatform};

/// `MTLCommandBufferErrorDomain`, the domain of a failed command buffer's error.
const ERROR_DOMAIN: &str = "MTLCommandBufferErrorDomain";

/// `MTLCommandBufferErrorInternal`.
const ERROR_INTERNAL: i64 = 1;

/// `MTLCommandBufferErrorTimeout`.
const ERROR_TIMEOUT: i64 = 2;

/// The degradation code of a command buffer that fails with its device lost (the module's docs,
/// "A lost device's line").
const DEVICE_LOST: &str = "rt-device-lost";

/// What [`at_loss`] sets: the line a device's loss adds after its own, of the lost device's DXGI
/// adapter's LUID.
type LossLine = fn(Option<[u8; 8]>) -> String;

/// The line a device's loss adds after its own, given the device's DXGI adapter's LUID
/// ([`at_loss`]); none where the library set none.
static AT_LOSS: OnceLock<LossLine> = OnceLock::new();

/// Sets the line a device's first loss writes after its own (the module's docs, "A lost device's
/// line"): what `line` answers, a whole line with its newline, given the lost device's DXGI
/// adapter's LUID (`HostGpu::luid`). The first set holds for the process. On Windows the
/// library's video sets it, to say why each Direct3D device it holds on that adapter was removed.
pub fn at_loss(line: fn(Option<[u8; 8]>) -> String) {
    let _ = AT_LOSS.set(line);
}

/// The degradation code of a command buffer rt ends as in flight at its device's loss, counted
/// once however many of its parts it ends so (the module's docs, "A lost device's line").
const DEVICE_LOST_IN_FLIGHT: &str = "rt-device-lost-in-flight";

/// How many command buffers lost in flight on a device write a line naming their work (the
/// module's docs, "A lost device's line"): the first few, of a loss that ends every command buffer
/// in flight, and the next writes that the rest are counted only.
const IN_FLIGHT_NAMED: usize = 8;

/// `MTLCommandBufferErrorOutOfMemory`.
const ERROR_OUT_OF_MEMORY: i64 = 8;

/// `MTLCommandBufferErrorInvalidResource`.
const ERROR_INVALID_RESOURCE: i64 = 9;

/// A handler as rt runs it.
type Handler = Box<dyn FnOnce(&rt::CommandBuffer) + Send>;

/// The number of the last commit the trace timed ([`trace_commit`]).
static TRACED_COMMITS: AtomicU64 = AtomicU64::new(0);

/// When the trace last wrote rt's metrics ([`trace_metrics`]), on its clock.
static METRICS_WRITTEN: AtomicU64 = AtomicU64::new(0);

/// The least time between two of the trace's `rtmetrics` lines, in nanoseconds: 50 ms.
const METRICS_EVERY: u64 = 50_000_000;

/// Where the trace is on (`core::trace`), a completed handler that writes `cb`'s `cbdone`, which
/// the commit runs before core's: the event and values the trace's readers read for each
/// command buffer; and rt's metrics, where
/// they are due ([`trace_metrics`]). The command buffer is named by its address, and numbered in
/// the order of the commits the trace timed. `cbdone`'s times are rt's (the module's docs, what
/// a completed handler learns), on rt's host clock (`metal2vulkan_runtime::host_time`:
/// `CLOCK_MONOTONIC` on Linux, `CLOCK_MONOTONIC_RAW` on macOS, the performance counter on
/// Windows), which is the trace's own clock wherever the platform installs it
/// (`crate::gpu::timing::trace_clock`): each is moved onto the trace's clock by the two clocks'
/// difference read at the handler, which is then only the time between those two reads; 0 stays
/// 0.
fn trace_commit(cb: &rt::CommandBuffer) -> Option<Handler> {
    if !trace::on() {
        return None;
    }
    let n = TRACED_COMMITS
        .fetch_add(1, Ordering::Relaxed)
        .wrapping_add(1);
    let id = address(cb);
    let at = trace::now();
    trace_metrics(at);
    Some(Box::new(move |made: &rt::CommandBuffer| {
        let host = rt::host_time();
        let now = trace::now();
        let on_trace = |t: u64| -> u64 {
            if t == 0 {
                return 0;
            }
            let moved = i128::from(t) + i128::from(now) - i128::from(host);
            u64::try_from(moved.max(0)).unwrap_or(u64::MAX)
        };
        // cbdone (timed at its handler): command buffer, commit number, then its commit, its
        // submission's start and end, its GPU's start and end, in the trace's nanoseconds
        let times = [
            made.kernel_start_time(),
            made.kernel_end_time(),
            made.gpu_start_time(),
            made.gpu_end_time(),
        ]
        .map(on_trace);
        let [kernel_start, kernel_end, gpu_start, gpu_end] = times;
        trace::event_at(
            now,
            "cbdone",
            &[id, n, at, kernel_start, kernel_end, gpu_start, gpu_end],
        );
        trace_metrics(now);
    }))
}

/// Writes rt's metrics (`rtmetrics`), and more of its counts with its gauges (`rtcounts`), to the
/// trace at `now`, its clock's time, where [`METRICS_EVERY`] has passed since the last write: a
/// commit and a completion call it, so a stall with neither has a line at most that long before
/// it and one at its end.
fn trace_metrics(now: u64) {
    let last = METRICS_WRITTEN.load(Ordering::Relaxed);
    if now.saturating_sub(last) < METRICS_EVERY
        || (METRICS_WRITTEN.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed))
            .is_err()
    {
        return;
    }
    let Some(m) = super::device::metrics() else {
        return;
    };
    // rtmetrics: rt's counts since its device was made: first-use waits, their nanoseconds and
    // the longest; the nanoseconds commits waited for the submission lock and the longest;
    // `VkSubmitInfo2`s and `vkQueueSubmit2` calls; `VkPipeline`s created; lowerings made and
    // lowerings read from the cache directory; submissions made while rt's block-maker thread was
    // inside a `vkFreeMemory`; that thread's `vkAllocateMemory` and `vkFreeMemory` calls, and those
    // of them that waited first for a `vkQueueSubmit2` call inside the driver; the states' main
    // pipelines their finishes made and the finishes' nanoseconds; and the first-use waits for a
    // main pipeline no finish had made, their nanoseconds and the longest. A value added goes at
    // the end, after those a reader of an older trace knows.
    trace::event_at(
        now,
        "rtmetrics",
        &[
            m.first_use_waits,
            m.first_use_wait_nanos,
            m.first_use_wait_max_nanos,
            m.commit_lock_wait_nanos,
            m.commit_lock_wait_max_nanos,
            m.submit_infos,
            m.submissions,
            m.pipelines_created,
            m.translations,
            m.translations_loaded,
            m.submissions_during_frees,
            m.maker_memory_calls,
            m.maker_yields,
            m.finished_pipelines,
            m.finished_pipeline_nanos,
            m.first_use_unfinished_waits,
            m.first_use_unfinished_wait_nanos,
            m.first_use_unfinished_wait_max_nanos,
        ],
    );
    trace::event_at(now, "rtcounts", &counts(&m));
}

/// How many values a trace's `rtcounts` event holds (`counts`).
pub(super) const COUNTS: usize = 24 + super::device::OVER_COPY_METRICS + 7;

/// The values of the `rtcounts` event of `m`, rt's metrics, with rt's gauges as they are now. A
/// value added goes at the end, after those a reader of an older trace knows.
fn counts(m: &rt::Metrics) -> Vec<u64> {
    let wall = crate::os::OsClock::new().now_wall().as_nanos();
    let g = super::device::gauges().unwrap_or_default();
    // rtcounts: the wall clock's nanoseconds since 1970, which line the trace up with a guest's
    // wall clock; then more of rt's counts since its device was made: the takes from its pool,
    // their bytes, their nanoseconds in all and the longest; the host's writes of zeros into
    // blocks, their bytes and nanoseconds, and the bytes zeroed in all; the blocks a GPU fill
    // zeroed and their bytes; new textures' images cleared, their bytes and the barriers after
    // them; textures' allocations of their own, then texture blocks' allocations, each the count
    // and the bytes; the `VkDeviceMemory` allocations made for blocks and their bytes; the waits
    // for the block-maker thread and the longest; the barriers and passes recorded; the
    // over-copies and their bytes, those over an imported block, then each cause's
    // (`device::over_copy_counts`); then rt's gauges now: its live textures, attachment views,
    // held descriptor slots, buffers and `VkDeviceMemory` allocations, then its compiled kernels
    // alive (a state's or only its map's) and the entries of its map of compiled contents,
    // compute and render
    let head = [
        wall,
        m.takes.count,
        m.takes.bytes,
        m.takes.total_nanos,
        m.takes.longest_nanos,
        m.zero_writes.count,
        m.zero_writes.bytes,
        m.zero_writes.total_nanos,
        m.bytes_zeroed,
        m.block_zero_fills,
        m.block_zero_fill_bytes,
        m.texture_clears,
        m.texture_clear_bytes,
        m.texture_clear_barriers,
        m.texture_allocations.count,
        m.texture_allocations.bytes,
        m.texture_block_allocations.count,
        m.texture_block_allocations.bytes,
        m.blocks_made,
        m.block_bytes_made,
        m.maker_waits,
        m.maker_wait_max_nanos,
        m.barriers,
        m.passes,
    ];
    let over = super::device::over_copy_counts(m).map(|(_, count)| count);
    let gauges = [
        g.textures,
        g.attachment_views,
        g.descriptor_slots,
        g.buffers,
        g.blocks,
        g.kernels,
        g.kernel_entries,
    ];
    let counts: Vec<u64> = head.into_iter().chain(over).chain(gauges).collect();
    debug_assert_eq!(counts.len(), COUNTS);
    counts
}

/// Writes to the trace, where it is on, an event op that `cb` encoded and rt took: `kind`, then
/// the command buffer, named as its `cbdone` names it, the event, by its object's address (one
/// shared event's signals and waits name the same), and the value.
fn trace_event_op(kind: &str, cb: &rt::CommandBuffer, event: &rt::Event, value: u64) {
    // evsignal, evwait: command buffer, event, value
    trace::event(kind, &[address(cb), address(event), value]);
}

/// `of`'s address, which names it in the trace.
fn address<T>(of: &T) -> u64 {
    u64::try_from(std::ptr::from_ref(of).addr()).unwrap_or_default()
}

/// The command buffers whose completed handlers rt's completion thread handed on ([`hand_on`])
/// and that have not yet run.
static HANDED: AtomicUsize = AtomicUsize::new(0);

/// The queue that runs the completed handlers handed on ([`hand_on`]), made at the first.
static HANDED_ON: OnceLock<SerialQueue> = OnceLock::new();

thread_local! {
    /// Whether this thread runs a command buffer's completed handlers handed on ([`hand_on`]).
    static RUNS_HANDED: Cell<bool> = const { Cell::new(false) };
}

/// Shared state between `RtCommandBuffer`, its encoders (`Kept`), and its single runtime
/// completion handler: allocated once per command buffer instead of five separate `Arc`s.
struct CbShared {
    failure: Failure,
    handed: Handed,
    /// Metal error code set by `fail_out_of_memory` / `fail_internal` (0 for none, first kept).
    failed: AtomicI64,
    /// Sampler leases kept until GPU completion (untouched when no numbered/constexpr samplers
    /// were bound).
    leases: Mutex<Vec<Arc<Lease>>>,
    has_leases: AtomicBool,
    uses: Uses,
    takes: Takes,
    copies: super::copied::Used,
}

impl CbShared {
    #[inline]
    fn failed_code(&self) -> Option<i64> {
        Some(self.failed.load(Ordering::Acquire)).filter(|&code| code != 0)
    }

    #[inline]
    fn is_failed(&self) -> bool {
        self.failed_code().is_some()
    }

    #[inline]
    fn fail(&self, code: i64) {
        let _ = self
            .failed
            .compare_exchange(0, code, Ordering::AcqRel, Ordering::Acquire);
    }
}

/// Whether a command buffer's completed handlers handed on ([`hand_on`]) are yet to run, which its
/// wait waits for after rt's.
#[derive(Default)]
struct Handed {
    /// Whether they were handed on and have not yet run.
    pending: Mutex<bool>,
    /// Woken once they ran.
    ran: Condvar,
}

impl Handed {
    /// Returns once no handlers handed on are yet to run.
    fn wait(&self) {
        let mut pending = self.pending.lock();
        while *pending {
            self.ran.wait(&mut pending);
        }
    }
}

/// A command buffer's number among its device's command buffers committed and not settled
/// (`super::fault::Flights`), from its commit until the last of its completed handlers has run
/// ([`hand_on`]), or rt refused its commit: 0 until it is listed.
struct SettleMark {
    /// Its device's command buffers committed.
    flights: Arc<super::fault::Flights>,
    /// Its number there, or 0.
    number: AtomicU64,
}

impl SettleMark {
    /// A mark not yet listed, on `flights`.
    fn new(flights: &Arc<super::fault::Flights>) -> Arc<SettleMark> {
        Arc::new(SettleMark {
            flights: Arc::clone(flights),
            number: AtomicU64::new(0),
        })
    }

    /// Settles it, once.
    fn settled(&self) {
        self.flights.settled(self.number.swap(0, Ordering::SeqCst));
    }
}

/// rt's completed handler that runs `handlers`, a command buffer's (the module's docs, "Handed
/// on"): on rt's completion thread, unless `merges` (the first of them merges a copy back) or
/// handlers handed on are yet to run, when it hands them on to [`HANDED_ON`], `shared.handed`
/// holding them yet to run until they ran. Once they ran, wherever they ran, the command buffer
/// settles (`settle`). Each run there is a step of the exit gate (`crate::exit_gate`), and parks
/// for good once the process's exit closed it. A run on rt's thread is timed
/// (`super::handler_times`). Its `card`'s record is made as it enters (`core::trip`).
fn hand_on(
    handlers: impl FnOnce(&rt::CommandBuffer, &CbShared) + Send + 'static,
    merges: bool,
    shared: Arc<CbShared>,
    card: Option<Arc<crate::core::trip::Card>>,
    settle: Arc<SettleMark>,
) -> impl FnOnce(&rt::CommandBuffer) + Send + 'static {
    move |made: &rt::CommandBuffer| {
        // rt's completion thread posts the guest's completions and raises its interrupt from the
        // handlers it runs: on the guest's wake path (`crate::os::ask_wake_slice`).
        crate::os::ask_wake_slice();
        // When it entered, and the GPU's idle before it and its end, for the decoder's handlers'
        // trip, and its record on the card (`core::trip`).
        let entered = crate::core::trip::stamp();
        let gpu = if entered != 0 {
            crate::core::trip::gpu_times(
                made.kernel_end_time(),
                made.gpu_start_time(),
                made.gpu_end_time(),
            )
        } else {
            None
        };
        let end = card.map_or(0, |card| {
            card.completed(
                entered,
                rt::host_time(),
                made.gpu_start_time(),
                made.gpu_end_time(),
            )
        });
        if !merges && HANDED.load(Ordering::SeqCst) == 0 {
            crate::core::trip::set_handler(entered, false, gpu, end);
            super::handler_times::time(|| handlers(made, &shared));
            crate::core::trip::set_handler(0, false, None, 0);
            settle.settled();
            return;
        }
        HANDED.fetch_add(1, Ordering::SeqCst);
        *shared.handed.pending.lock() = true;
        let made = made.clone();
        let queue = HANDED_ON.get_or_init(|| {
            SerialQueue::new(&crate::os::OsThreads::new(), "reims-vgpu.rt-handed-on")
        });
        queue.exec_async(move || {
            // The handlers handed on post the guest's completions and raise its interrupt: on
            // the guest's wake path (`crate::os::ask_wake_slice`), from whichever worker runs them.
            crate::os::ask_wake_slice();
            let Some(step) = crate::exit_gate::step() else {
                crate::exit_gate::stay()
            };
            let was = RUNS_HANDED.replace(true);
            crate::core::trip::set_handler(entered, true, gpu, end);
            handlers(&made, &shared);
            crate::core::trip::set_handler(0, false, None, 0);
            settle.settled();
            RUNS_HANDED.set(was);
            drop(made);
            *shared.handed.pending.lock() = false;
            shared.handed.ran.notify_all();
            // CbShared can own the last runtime device reference.
            drop(shared);
            drop(step);
            HANDED.fetch_sub(1, Ordering::SeqCst);
        });
    }
}

/// Whether rt's command buffer `cb` completed or ended.
fn finished(cb: &rt::CommandBuffer) -> bool {
    matches!(
        cb.status(),
        rt::CommandBufferStatus::Completed | rt::CommandBufferStatus::Error
    )
}

/// `id<MTLCommandBuffer>` on metal2vulkan-runtime.
pub struct RtCommandBuffer {
    /// rt's command buffer.
    rt: rt::CommandBuffer,
    abandonment: Option<Arc<dyn Fn() + Send + Sync>>,
    /// The device, which `device` answers.
    device: RtObj<RtDevice>,
    /// The handlers until the commit (the module's docs).
    held: Mutex<Held>,
    /// Shared recording, failure, and handoff state (one `Arc` allocation per command buffer).
    kept: Kept,
    /// Its process's escaped copies (`super::copied`), which its commit syncs when its commands
    /// may reach unbound memory, where the caller named them (`reaches_escaped`).
    escapes: OnceLock<EscapedCopies>,
    /// Its device's resets' begins and ends as it was made (`super::fault::Flights::resets`): its
    /// completion merges nothing back into the guest's pages once another came (`super::copied`'s
    /// docs, "Not after a reset").
    resets: u64,
}

/// A command buffer's error as Metal's (the module's docs, "What a completed handler learns"):
/// made at its first read, which a completed handler its commit adds ahead of core's makes, and
/// kept.
struct Failure {
    /// Its error as Metal's, once read.
    error: OnceLock<NsErrorText>,
    /// Its device's loss ([`RtDevice::loss`]).
    loss: Arc<DeviceLoss>,
    /// The guest's names for its work, which its line names where rt ends it as in flight at the
    /// loss, as its caller named them, or the command buffer it was cut from held them
    /// (`names_work`).
    work: OnceLock<Arc<WorkNames>>,
    /// Its number in its device's command buffers committed and not complete
    /// (`super::fault::Flights`), from its commit until its first completed handler runs; 0 for
    /// none.
    flight: AtomicU64,
}

impl Failure {
    /// The answer of rt's `error`, made at the first that is not `None` and kept.
    fn read(&self, error: Option<rt::CommandBufferError>) -> Option<NsErrorText> {
        let error = error?;
        let work = self.work.get().map(Arc::as_ref);
        let flight = self.flight.load(Ordering::SeqCst);
        Some(
            self.error
                .get_or_init(|| ns_error(error, &self.loss, work, flight))
                .clone(),
        )
    }

    /// Its first completed handler's part: reads its error, then takes it off its device's
    /// command buffers not complete ([`DeviceLoss`]), and their list (`super::fault::Flights`).
    fn completed(&self, error: Option<rt::CommandBufferError>) {
        drop(self.read(error));
        self.loss.open.fetch_sub(1, Ordering::SeqCst);
        let flight = self.flight.swap(0, Ordering::SeqCst);
        self.loss.flights.remove(flight);
    }
}

/// What rt says of a device's loss, which the loss's lines name (the module's docs, "A lost
/// device's line"), each `None` before the loss.
#[derive(Default)]
pub(super) struct LossCause {
    /// Its cause: the Vulkan call it came at, what that returned, and the fault's report (rt's
    /// `Device::loss`).
    pub(super) loss: Option<rt::DeviceLoss>,
    /// When it came against the last completion of the device's work rt saw (rt's
    /// `Device::loss_timing`).
    pub(super) timing: Option<rt::LossTiming>,
}

/// A device's loss as its command buffers see it (the module's docs, "What a completed handler
/// learns" and "A lost device's line"), which each of them keeps.
pub struct DeviceLoss {
    /// Read once for the device's first loss report. All submissions on
    /// this device share the same source, including split command buffers.
    cause: Box<dyn Fn() -> LossCause + Send + Sync>,
    /// The GPU, as the line names it: its name, and its PCI vendor and device IDs.
    gpu: String,
    /// Whether a command buffer in flight at the loss was answered as the hang.
    hung: AtomicBool,
    /// Whether the loss's line was written.
    said: AtomicBool,
    /// How many command buffers rt ended as in flight at the loss came to write their lines
    /// ([`Self::lost_in_flight`]).
    in_flight: AtomicUsize,
    /// Its command buffers committed and not complete: a commit adds one before rt has it (and
    /// takes it off where rt refuses it), and its first completed handler takes it off once its
    /// error is read, so a failing command buffer counts itself.
    open: AtomicI64,
    /// What the loss's fault is placed among (`super::fault`).
    watch: super::fault::FaultWatch,
    /// Its command buffers committed and not complete, which the loss's lines list
    /// (`super::fault`'s docs, "The command buffers in flight"), by their commit order, which the
    /// platform's own indices given back wait on (`super::texture`'s `OwnIndices`).
    flights: Arc<super::fault::Flights>,
    /// Its GPU's DXGI adapter's LUID (`HostGpu::luid`), which [`at_loss`]'s line is given; `None`
    /// where the device names none.
    luid: Option<[u8; 8]>,
}

impl DeviceLoss {
    /// The loss of a device of the GPU `gpu`, before any, its fault placed among nothing.
    pub fn new(gpu: String) -> DeviceLoss {
        DeviceLoss::watching(gpu, super::fault::FaultWatch::default())
    }

    /// The loss of a device of the GPU `gpu`, before any, its fault placed among what `watch`
    /// sees (`super::fault`).
    pub fn watching(gpu: String, watch: super::fault::FaultWatch) -> DeviceLoss {
        DeviceLoss {
            cause: Box::new(LossCause::default),
            gpu,
            hung: AtomicBool::new(false),
            said: AtomicBool::new(false),
            in_flight: AtomicUsize::new(0),
            open: AtomicI64::new(0),
            watch,
            flights: Arc::default(),
            luid: None,
        }
    }

    /// Supply the runtime's loss report without retaining the platform wrapper.
    pub(super) fn with_cause(
        mut self,
        cause: impl Fn() -> LossCause + Send + Sync + 'static,
    ) -> Self {
        self.cause = Box::new(cause);
        self
    }

    /// The loss of a device on the DXGI adapter of `luid` (`HostGpu::luid`), which [`at_loss`]'s
    /// line is given.
    pub fn on_adapter(self, luid: Option<[u8; 8]>) -> DeviceLoss {
        DeviceLoss { luid, ..self }
    }

    /// What its fault is placed among (`super::fault`).
    pub(super) fn watch(&self) -> &super::fault::FaultWatch {
        &self.watch
    }

    /// Its command buffers committed and not complete, by their commit order (`super::fault`'s
    /// docs, "The command buffers in flight").
    pub(super) fn flights(&self) -> &Arc<super::fault::Flights> {
        &self.flights
    }

    /// Lists `flight`, a command buffer of rt's that the platform commits on rt itself rather than
    /// rt ended a command buffer as in flight at the loss, the guest's names for its work `work`
    /// where its caller named them, else its number on the list of those in flight, `flight`:
    /// counted, once however many of its parts it ends so, and, of the first [`IN_FLIGHT_NAMED`],
    /// each writes a line naming them, or, for one of the host's own, its encoders as its entry
    /// on the list names them ([`super::fault::Flights::told`]); the next writes that the rest are
    /// counted only (the module's docs, "A lost device's line").
    fn lost_in_flight(&self, work: Option<&WorkNames>, flight: u64) {
        if work.is_some_and(|work| !work.first_told()) {
            return;
        }
        crate::answer::count_kind(DEVICE_LOST_IN_FLIGHT);
        let n = self.in_flight.fetch_add(1, Ordering::SeqCst);
        let line = match (n.cmp(&IN_FLIGHT_NAMED), work) {
            (std::cmp::Ordering::Greater, _) => return,
            (std::cmp::Ordering::Equal, _) => format!(
                "reims-vgpu: more command buffers were lost in flight on the rt platform's \
                 device on {}: the degradation counts give how many in all \
                 ({DEVICE_LOST_IN_FLIGHT})\n",
                self.gpu
            ),
            (std::cmp::Ordering::Less, Some(work)) => {
                let named = |id: u64| match id {
                    0 => "none".to_owned(),
                    id => format!("{id:#x}"),
                };
                let (compute, render) = work.firsts();
                format!(
                    "reims-vgpu: the guest's command buffer {:#x} was lost in flight on the rt \
                     platform's device on {}, its encoders' first compute pipeline state {} and \
                     first render pipeline state {} ({DEVICE_LOST_IN_FLIGHT})\n",
                    work.cb(),
                    self.gpu,
                    named(compute),
                    named(render)
                )
            }
            (std::cmp::Ordering::Less, None) => {
                let encoders = match self.flights.told(flight) {
                    Some(encoders) => format!(", {encoders}"),
                    None => String::new(),
                };
                format!(
                    "reims-vgpu: a command buffer of the host's own, which the guest does not \
                     number, was lost in flight on the rt platform's device on {}{encoders} \
                     ({DEVICE_LOST_IN_FLIGHT})\n",
                    self.gpu
                )
            }
        };
        say_lost(&line);
    }

    /// A command buffer failed with the device lost: counted, and the first writes the loss's
    /// line, with what rt says of it ([`LossCause`]), and the lines that
    /// follow it (the module's docs, "A lost device's line").
    fn lost(&self) {
        crate::answer::count_kind(DEVICE_LOST);
        if self.said.swap(true, Ordering::SeqCst) {
            return;
        }
        // The loss's time, as the host has it (`super::fault`'s docs).
        let when = super::fault::wall_now();
        let open = self.open.load(Ordering::SeqCst).max(0);
        let LossCause { loss, timing } = (self.cause)();
        let at = match &loss {
            Some(rt::DeviceLoss { call, result, .. }) => format!(" at {call} ({result:?})"),
            None => " with no call rt named".to_owned(),
        };
        say_lost(&format!(
            "reims-vgpu: the rt platform's device on {} was lost{at}, with {open} command buffers \
             committed and not complete: further command buffers on this device fail ({DEVICE_LOST})\n",
            self.gpu
        ));
        // When the loss came against the GPU's last completion rt saw.
        let timing = match timing {
            Some(timing) => timing.to_string(),
            None => "rt gave no time of the loss".to_owned(),
        };
        say_lost(&format!(
            "reims-vgpu: the rt platform's device on {} at its loss: {timing}\n",
            self.gpu
        ));
        // The driver's report of the fault, its addresses placed (`super::fault`).
        if let Some(loss) = &loss {
            for line in self.watch.lines(&self.gpu, loss.fault.as_deref(), when) {
                say_lost(&line);
            }
        }
        // The command buffers committed and not complete (`super::fault`).
        for line in self.flights.lines(&self.gpu, when) {
            say_lost(&line);
        }
        // What the GPU's other users answer, read here alone (`at_loss`).
        if let Some(line) = AT_LOSS.get() {
            say_lost(&line(self.luid));
        }
    }
}

/// The lost devices' lines the process wrote, on whichever thread: rt's completion thread runs
/// the completed handler that writes one (`Failure::completed`).
#[cfg(test)]
static SAID_LOST: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Writes a lost device's `line` on stderr, as the platform's other degradation lines
/// (`super::unbuilt`); a test reads them (`SAID_LOST`).
fn say_lost(line: &str) {
    super::unbuilt::say(line);
    #[cfg(test)]
    SAID_LOST.lock().push(line.to_owned());
}

type MergeHook = Box<dyn FnOnce() + Send>;

/// A hook recorded after N external signals becomes eligible at signal N+1.
/// A redundant timeline signal may be skipped by the submitter. The next
/// published signal (or retirement) must also drain any skipped prefixes.
#[derive(Default)]
struct MergeHooks(VecDeque<(usize, MergeHook)>);

impl MergeHooks {
    fn through(&mut self, count: usize) {
        while self.0.front().is_some_and(|(after, _)| *after < count) {
            if let Some((_, hook)) = self.0.pop_front() {
                hook();
            }
        }
    }
}

/// A command buffer's handlers until its commit hands them to rt, each kind in the order added.
#[derive(Default)]
struct Held {
    /// Whether the command buffer was committed: a handler added since is refused.
    committed: bool,
    /// Core's submission handlers.
    submission: Vec<Scheduled>,
    /// Core's scheduled handlers, and the scheduled signals.
    scheduled: Vec<Scheduled>,
    /// Core's completion-seen handlers.
    seen: Vec<Completion>,
    /// Core's completed handlers.
    completed: Vec<Completion>,
    /// Each externally backed signal and the writable mirror uses before it.
    signal_visibility: Vec<(rt::EventSignalVisibility, Vec<super::copied::CopyUse>)>,
    /// Optional host/kernel surface visibility sync run after host-page merges on external signals
    /// and before completion handlers / waiters observe completion.
    post_merge_sync: MergeHooks,
}

impl RtCommandBuffer {
    /// The command buffer over rt's `made`, of `device`.
    pub fn new(made: rt::CommandBuffer, device: RtObj<RtDevice>) -> RtCommandBuffer {
        let resets = device.loss().flights().resets();
        let failure = Failure {
            error: OnceLock::new(),
            loss: Arc::clone(device.loss()),
            work: OnceLock::new(),
            flight: AtomicU64::new(0),
        };
        let shared = Arc::new(CbShared {
            failure,
            handed: Handed::default(),
            failed: AtomicI64::new(0),
            leases: Mutex::new(Vec::new()),
            has_leases: AtomicBool::new(false),
            uses: Uses::default(),
            takes: Takes::default(),
            copies: super::copied::Used::default(),
        });
        RtCommandBuffer {
            rt: made,
            abandonment: None,
            device,
            held: Mutex::new(Held::default()),
            kept: Kept(shared),
            escapes: OnceLock::new(),
            resets,
        }
    }

    pub(super) fn with_abandonment(mut self, hook: Option<Arc<dyn Fn() + Send + Sync>>) -> Self {
        self.abandonment = hook;
        self
    }

    /// rt's command buffer.
    pub fn rt(&self) -> &rt::CommandBuffer {
        &self.rt
    }

    /// Registers a host/kernel surface visibility sync to run right after host-page merges on
    /// external shared-event signals and before completion handlers / waiters observe completion.
    pub fn add_post_merge_sync(&self, sync: impl FnOnce() + Send + 'static) {
        let mut held = self.held.lock();
        if !held.committed {
            let after = held.signal_visibility.len();
            held.post_merge_sync.0.push_back((after, Box::new(sync)));
        }
    }

    /// Adds `handler` to the list `list` picks, or refuses it, counted, once the command buffer
    /// was committed. Whether it was added.
    fn hold<T>(&self, sel: &'static str, list: fn(&mut Held) -> &mut Vec<T>, handler: T) -> bool {
        let mut held = self.held.lock();
        if held.committed {
            drop(held);
            rt_refused(sel, &rt::Error::Refused(rt::Refusal::Committed));
            return false;
        }
        let handlers = list(&mut held);
        // A single registered block needs one slot. Further registrations
        // grow geometrically as usual.
        if handlers.capacity() == 0 {
            handlers.reserve_exact(1);
        }
        handlers.push(handler);
        true
    }

    /// Creates a direct unboxed `RtRenderEncoder` with no `RtObj` (`Arc`) allocation and no
    /// `EncoderNames` tracking, for single-threaded native FFI encoding (`reims-unixlib`).
    pub fn new_render_encoder_direct(
        &self,
        render_pass_descriptor: &<RtPlatform as Platform>::RenderPassDescriptor,
    ) -> Option<RtRenderEncoder> {
        let sel = "renderCommandEncoderWithDescriptor:";
        let pass = match render_pass_descriptor.rt_pass() {
            Ok(pass) => pass,
            Err(why) => return refused_metal(sel, &why),
        };
        match self.rt.render_command_encoder(&pass) {
            Ok(encoder) => {
                super::precision::noted(sel, pass.precision_notes());
                let kept = self.kept.clone();
                let targets = render_pass_descriptor.targets();
                if super::diag::live_count() != 0 {
                    for target in &targets {
                        kept.uses().add_made(&target.made, Use::Rendered);
                    }
                }
                if super::copied::live_count() != 0 {
                    let blocks = targets.iter().filter_map(|t| t.made.block());
                    super::copied::store_outs(sel, blocks);
                    render_pass_descriptor.note_copies(kept.copies());
                }
                if super::tiled::live_count() != 0 {
                    for tiled in render_pass_descriptor.tiled() {
                        kept.takes().used_tiled(&tiled);
                    }
                }
                let default_samples = pass.default_raster_sample_count;
                Some(RtRenderEncoder::new_direct(
                    encoder,
                    kept,
                    targets,
                    default_samples,
                ))
            }
            Err(error) => {
                let what = render_pass_descriptor.detail(&pass);
                super::unbuilt::refusal_detail(sel, &error, Some(&what));
                rt_refused_create(sel, &error);
                None
            }
        }
    }

    /// Creates a direct unboxed `RtComputeEncoder` with no `RtObj` (`Arc`) allocation and no
    /// `EncoderNames` tracking, for single-threaded native FFI encoding (`reims-unixlib`).
    pub fn new_compute_encoder_direct(
        &self,
        has_dispatch_type: bool,
        dispatch_type: u32,
    ) -> Option<RtComputeEncoder> {
        let (sel, kind) = if has_dispatch_type {
            let sel = "computeCommandEncoderWithDescriptor:";
            let kind = match dispatch_type {
                0 => rt::DispatchType::Serial,
                1 => rt::DispatchType::Concurrent,
                other => return refused_metal(sel, &format!("MTLDispatchType {other}")),
            };
            (sel, kind)
        } else {
            ("computeCommandEncoder", rt::DispatchType::Serial)
        };
        match self.rt.compute_command_encoder(kind) {
            Ok(encoder) => {
                let concurrent = kind == rt::DispatchType::Concurrent;
                let kept = self.kept.clone();
                let fills = Arc::clone(self.device.stage_fills());
                Some(RtComputeEncoder::new_direct(
                    encoder, kept, concurrent, fills,
                ))
            }
            Err(error) => {
                rt_refused_create(sel, &error);
                None
            }
        }
    }

    /// Creates a direct unboxed `RtComputeEncoder` from a [`ComputePassDesc`].
    pub fn new_compute_encoder_for_pass_direct(
        &self,
        desc: &ComputePassDesc,
    ) -> Option<RtComputeEncoder> {
        match desc.dispatch_type {
            None => self.new_compute_encoder_direct(false, 0),
            Some(dt) => match u32::try_from(dt) {
                Ok(dt) => self.new_compute_encoder_direct(true, dt),
                Err(_) => refused_metal(
                    "computeCommandEncoderWithDescriptor:",
                    &format!("MTLDispatchType {dt}"),
                ),
            },
        }
    }

    /// Creates a direct unboxed `RtBlitEncoder` with no `RtObj` (`Arc`) allocation and no
    /// `EncoderNames` tracking, for single-threaded native FFI encoding (`reims-unixlib`).
    pub fn new_blit_encoder_direct(&self) -> Option<RtBlitEncoder> {
        match self.rt.blit_command_encoder() {
            Ok(encoder) => Some(RtBlitEncoder::new_direct(encoder, self.kept.clone())),
            Err(error) => {
                rt_refused_create("blitCommandEncoder", &error);
                None
            }
        }
    }
}

/// Shared recording handle between `RtCommandBuffer` and its open encoders: retains only non-empty
/// sampler [`Lease`]s (`Option<Arc<Lease>>`) until GPU completion (zero locks, hashing, or heap
/// allocation for pipelines without numbered/constexpr samplers), tracks diagnostic texture uses
/// when `diag::live_count() != 0`, tiled takes when `texture.tiled().is_some()`, and host-page
/// mirror copies when `copied::live_count() != 0`.
#[derive(Clone)]
pub struct Kept(Arc<CbShared>);

impl Kept {
    /// Its uses of textures over an imported block (`super::diag`).
    #[inline]
    pub fn uses(&self) -> &Uses {
        &self.0.uses
    }

    /// The tiled textures it used whose bytes are to take (`super::tiled`).
    #[inline]
    pub fn takes(&self) -> &Takes {
        &self.0.takes
    }

    /// The copies of host pages it used, to sync at its commit and completion (`super::copied`).
    #[inline]
    pub fn copies(&self) -> &super::copied::Used {
        &self.0.copies
    }

    /// An encoder of it used `texture` as `how` says.
    #[inline]
    pub fn used(&self, texture: &RtObj<RtTexture>, how: Use) {
        if super::diag::live_count() != 0 {
            self.0.uses.add(texture, how);
        }
        if let Some(tiled) = texture.tiled() {
            self.0.takes.used_tiled(tiled);
        }
        if super::copied::live_count() != 0 {
            let writes = match how {
                Use::DispatchSlot | Use::DrawSlot => texture.shader_writes(),
                Use::Blitted => false,
                Use::Rendered | Use::BlittedInto => true,
            };
            self.0.copies.texture(texture, writes);
        }
    }

    /// Fails the command buffer with `Internal` (1), unless it was failed already.
    #[inline]
    pub fn fail_internal(&self) {
        self.0.fail(ERROR_INTERNAL);
    }

    /// Retains a non-empty pipeline sampler [`Lease`] until GPU completion, deduplicating by
    /// `Arc::ptr_eq`.
    #[inline]
    pub(super) fn keep_lease(&self, lease: &Arc<Lease>) {
        let mut leases = self.0.leases.lock();
        if !leases.iter().any(|held| Arc::ptr_eq(held, lease)) {
            if leases.capacity() == 0 {
                leases.reserve_exact(2);
            }
            leases.push(Arc::clone(lease));
            self.0.has_leases.store(true, Ordering::Relaxed);
        }
    }

    /// Drains kept sampler leases at commit time without locking when none were kept.
    #[inline]
    fn take_leases(&self) -> Vec<Arc<Lease>> {
        if !self.0.has_leases.swap(false, Ordering::Relaxed) {
            return Vec::new();
        }
        std::mem::take(&mut *self.0.leases.lock())
    }
}

/// The block is already owned. Carry the callout context alongside it rather
/// than allocating a second closure per registration.
struct Callout<T> {
    block: T,
}

impl<T> Callout<T> {
    fn new(block: T) -> Self {
        Self { block }
    }

    fn run(self, invoke: impl FnOnce(T)) {
        // A callout on rt's thread: marked ours, so a panic here aborts.
        let _env = BlockEnv::foreign();
        invoke(self.block);
    }
}

/// A scheduled signal occupies its registration position among scheduled blocks.
enum Scheduled {
    Block(Callout<ScheduledHandler>),
    Signal(rt::SharedEvent, u64),
}

impl Scheduled {
    fn run(self) {
        match self {
            Self::Block(call) => call.run(|block| block()),
            Self::Signal(event, value) => event.set_signaled_value(value),
        }
    }
}

/// Refusal scopes belong to the registering thread. The command buffer's
/// failure state is shared by the entire completion, independent of block count.
struct Completion {
    call: Callout<CompletedHandler>,
    carried: refusals::Carried,
}

impl Completion {
    fn new(block: CompletedHandler) -> Self {
        Self {
            call: Callout::new(block),
            carried: refusals::carry(),
        }
    }

    fn run(self, made: &rt::CommandBuffer, shared: &CbShared) {
        self.call.run(|block| {
            run_completed(self.carried, || completed_info(made, shared), block);
        });
    }
}

/// What a completed handler learns of `made`, its error and failure state in `shared`.
fn completed_info(made: &rt::CommandBuffer, shared: &CbShared) -> CompletedInfo {
    let (start, end) = (made.gpu_start_time(), made.gpu_end_time());
    CompletedInfo {
        status: status_of(made, shared),
        error: error_of(made, shared),
        gpu_times_ns: (start != 0 && end >= start).then_some((start, end)),
    }
}

/// `made`'s status as Metal's, an error once completed where `shared` was failed.
fn status_of(made: &rt::CommandBuffer, shared: &CbShared) -> CommandBufferStatus {
    match made.status() {
        rt::CommandBufferStatus::Completed if shared.is_failed() => CommandBufferStatus::ERROR,
        other => status(other),
    }
}

/// `made`'s error as Metal's: rt's, as `shared.failure` answers it, else, once completed, the one
/// `shared.failed` holds.
fn error_of(made: &rt::CommandBuffer, shared: &CbShared) -> Option<NsErrorText> {
    if let Some(error) = shared.failure.read(made.error()) {
        return Some(error);
    }
    let completed = matches!(made.status(), rt::CommandBufferStatus::Completed);
    let code = shared.failed_code().filter(|_| completed)?;
    let description = match code {
        ERROR_OUT_OF_MEMORY => {
            "a buffer the command buffer used was refused its memory at that use"
        }
        _ => {
            "a dispatch of the command buffer was skipped, its stage's fill having failed or \
             breached, or a command its caller added for itself was refused"
        }
    };
    Some(NsErrorText {
        domain: ERROR_DOMAIN.to_owned(),
        code,
        description: description.to_owned(),
    })
}

/// rt's status as Metal's raw `MTLCommandBufferStatus`.
fn status(status: rt::CommandBufferStatus) -> CommandBufferStatus {
    match status {
        rt::CommandBufferStatus::NotEnqueued => CommandBufferStatus::NOT_ENQUEUED,
        rt::CommandBufferStatus::Enqueued => CommandBufferStatus::ENQUEUED,
        rt::CommandBufferStatus::Committed => CommandBufferStatus::COMMITTED,
        rt::CommandBufferStatus::Scheduled => CommandBufferStatus::SCHEDULED,
        rt::CommandBufferStatus::Completed => CommandBufferStatus::COMPLETED,
        rt::CommandBufferStatus::Error => CommandBufferStatus::ERROR,
    }
}

/// rt's error as Metal's `NSError` (the module's docs): `Timeout` for the first command buffer
/// lost in flight on the device whose loss is `loss`, `InvalidResource` for one a command failed
/// that used a texture of `Memoryless` storage, `OutOfMemory` for one rt ended because its
/// submission ran out of memory, its device kept, `Internal` for any other; a command buffer
/// that fails with its device lost tells `loss`, with what rt says of it
/// ([`LossCause`], [`DeviceLoss::lost`]), and one lost in flight the guest's names for its work,
/// `work`, where its caller named them, or its number on the device's list of command buffers in
/// flight, `flight`, 0 for none ([`DeviceLoss::lost_in_flight`]).
fn ns_error(
    error: rt::CommandBufferError,
    loss: &DeviceLoss,
    work: Option<&WorkNames>,
    flight: u64,
) -> NsErrorText {
    if let rt::CommandBufferError::DeviceLost { in_flight } = error {
        loss.lost();
        if in_flight {
            loss.lost_in_flight(work, flight);
        }
    }
    let code = match error {
        rt::CommandBufferError::DeviceLost { in_flight: true }
            if !loss.hung.swap(true, Ordering::SeqCst) =>
        {
            ERROR_TIMEOUT
        }
        rt::CommandBufferError::InvalidResource => ERROR_INVALID_RESOURCE,
        rt::CommandBufferError::OutOfMemory => ERROR_OUT_OF_MEMORY,
        _ => ERROR_INTERNAL,
    };
    NsErrorText {
        domain: ERROR_DOMAIN.to_owned(),
        code,
        description: format!("metal2vulkan-runtime's command buffer failed: {error:?}"),
    }
}

/// rt's event of `event`; `None`, counted as Metal's refusal at `sel`, for nil.
fn rt_event<'a>(
    sel: &'static str,
    event: Option<EventRef<'a, RtPlatform>>,
) -> Option<&'a rt::Event> {
    match event {
        Some(EventRef::Event(event)) => Some(event),
        Some(EventRef::Shared(event)) => Some(event.as_event()),
        None => {
            refused_as(sel, RtRefusal::Refused, &"a nil event");
            None
        }
    }
}

impl CommandBuffer<RtPlatform> for RtObj<RtCommandBuffer> {
    /// Held until the commit, behind the completion-seen handlers (the module's docs).
    fn add_completed_handler(&self, on: OnFault, block: CompletedHandler) -> RaiseResult<()> {
        let _ = on;
        let handler = Completion::new(block);
        self.hold("addCompletedHandler:", |h| &mut h.completed, handler);
        Ok(())
    }

    /// Held until the commit, behind the submission handlers (the module's docs).
    fn add_scheduled_handler(&self, on: OnFault, block: ScheduledHandler) -> RaiseResult<()> {
        let _ = on;
        let handler = Scheduled::Block(Callout::new(block));
        self.hold("addScheduledHandler:", |h| &mut h.scheduled, handler);
        Ok(())
    }

    /// Run first of the scheduled handlers, on rt's submit thread as the command buffer is
    /// scheduled: rt fixes its place in its queue's order at the commit.
    fn add_submission_handler(&self, on: OnFault, block: ScheduledHandler) -> RaiseResult<()> {
        let _ = on;
        let handler = Scheduled::Block(Callout::new(block));
        self.hold("addSubmissionHandler", |h| &mut h.submission, handler);
        Ok(())
    }

    /// Run first of the completed handlers, on rt's completion thread.
    fn add_completion_seen_handler(&self, on: OnFault, block: CompletedHandler) -> RaiseResult<()> {
        let _ = on;
        let handler = Completion::new(block);
        self.hold("addCompletionSeenHandler", |h| &mut h.seen, handler);
        Ok(())
    }

    /// Hands rt the held handlers (the module's docs), then commits, declaring its process's
    /// escaped copies to rt first when its commands may reach unbound memory, refining writes
    /// against `rt.wrote_block`, copying in the copies of host pages it used and any synced
    /// escaped ones, and merging back those a use of which can write them first of the completed
    /// handlers (`super::copied`), which are then handed on ([`hand_on`]), then the bytes of the
    /// tiled textures it used taken (`super::tiled`). A second commit is Metal's refusal, counted;
    /// a commit rt refuses is counted, and its handlers never run, as is one whose escaped copies'
    /// declaration rt refuses.
    fn commit(&self, on: OnFault) -> RaiseResult<()> {
        let _ = on;
        let sel = "commit";
        let refused = |error: rt::Error| {
            rt_refused(sel, &error);
            Ok(())
        };
        let (submission, scheduled, seen, completed, visibility, post_merge_sync) = {
            let mut held = self.held.lock();
            if held.committed {
                drop(held);
                return refused(rt::Error::Refused(rt::Refusal::Committed));
            }
            held.committed = true;
            use std::mem::take;
            (
                take(&mut held.submission),
                take(&mut held.scheduled),
                take(&mut held.seen),
                take(&mut held.completed),
                std::mem::take(&mut held.signal_visibility),
                std::mem::take(&mut held.post_merge_sync),
            )
        };
        let done = trace_commit(&self.rt);
        let abandonment = self.abandonment.clone();
        let first = post_merge_sync.0.front().map_or(usize::MAX, |(n, _)| *n);
        let hooks =
            (!post_merge_sync.0.is_empty()).then(|| Arc::new(Mutex::new(post_merge_sync)));
        let terminal = hooks
            .clone()
            .map(|pending| Box::new(move || pending.lock().through(usize::MAX)) as MergeHook);
        let shared_ref = &self.kept.0;
        let flights = &shared_ref.failure.loss.flights;
        let (
            writes_unbound,
            escaped,
            escaped_uses,
            copies,
            taken,
            merges,
            mirror_writes,
            restore,
        ) = if super::copied::live_count() != 0 {
            let (reads_unbound, writes_unbound) =
                (self.rt.reads_unbound(), self.rt.writes_unbound());
            let (escaped, escaped_uses) = match self.escapes.get() {
                Some(escapes) if reads_unbound || writes_unbound => {
                    self.kept.copies().escaped(escapes, writes_unbound)
                }
                _ => (Vec::new(), Vec::new()),
            };
            let mut copies = self.kept.copies().take();
            let taken = super::copied::take_named(&mut copies);
            super::copied::refine_writes(&mut copies, &self.rt, writes_unbound);
            let merges = super::copied::writes(&copies);
            let mirror_writes = super::copied::terminal_visibility(
                &copies,
                terminal,
                Arc::clone(flights),
                self.resets,
            );
            let restore =
                super::copied::restore_read_only(&copies, Arc::clone(flights), self.resets);
            (
                writes_unbound,
                escaped,
                escaped_uses,
                copies,
                taken,
                merges,
                mirror_writes,
                restore,
            )
        } else {
            let mirror_writes = if terminal.is_some() {
                super::copied::terminal_visibility(
                    &[],
                    terminal,
                    Arc::clone(flights),
                    self.resets,
                )
            } else {
                None
            };
            (
                false,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                super::copied::Taken::EMPTY,
                false,
                mirror_writes,
                None,
            )
        };
        let merge = mirror_writes.clone();
        self.kept.uses().submitted();
        let kept_leases = self.kept.take_leases();
        // Publish visibility before exposing completion. Keep each list in
        // registration order and move its storage directly to the handler.
        let finish = move |made: &rt::CommandBuffer, shared: &CbShared| {
            if let Some(merge) = merge
                && made.error().is_none()
            {
                merge.synchronize();
            }
            if let Some(restore) = restore {
                restore(made);
            }
            shared.failure.completed(made.error());
            if let Some(done) = done {
                done(made);
            }
            for handler in seen.into_iter().chain(completed) {
                handler.run(made, shared);
            }
            // In-flight work can outlive the guest's queue wrapper.
            drop(abandonment);
            drop(kept_leases);
        };
        let committed = || -> Result<(), rt::Error> {
            if !submission.is_empty() || !scheduled.is_empty() {
                self.rt.add_scheduled_handler(move |_| {
                    crate::os::ask_wake_slice();
                    for handler in submission.into_iter().chain(scheduled) {
                        handler.run();
                    }
                })?;
            }
            let shared = Arc::clone(&self.kept.0);
            let card = crate::core::trip::card();
            let settle = SettleMark::new(flights);
            self.rt.add_completed_handler(hand_on(
                finish,
                merges,
                shared,
                card.clone(),
                Arc::clone(&settle),
            ))?;
            if !escaped.is_empty() {
                super::copied::declare(&self.rt, &escaped, writes_unbound)?;
            }
            if !visibility.is_empty() {
                for (index, (slot, written)) in visibility.into_iter().enumerate() {
                    let prefix = hooks.as_ref().filter(|_| index >= first).map(|pending| {
                        let pending = Arc::clone(pending);
                        Box::new(move || pending.lock().through(index + 1)) as MergeHook
                    });
                    super::copied::signal_visibility(
                        slot,
                        written,
                        &escaped_uses,
                        prefix,
                        Arc::clone(flights),
                        self.resets,
                    );
                }
            }
            if !copies.is_empty() || mirror_writes.is_some() {
                super::copied::mirror_visibility(&self.rt, &copies, mirror_writes)?;
            }
            if !copies.is_empty() {
                super::copied::copy_in(&copies);
            }
            self.kept.takes().take(&self.device);
            // Not complete until its first completed handler runs, which a refusal never runs.
            let loss = &shared_ref.failure.loss;
            let work = shared_ref.failure.work.get();
            let number = loss.flights.add(super::fault::Flight {
                cb: work.map(|work| work.cb()),
                part: None,
                by: super::fault::CommittedBy::Platform,
                committed: super::fault::wall_now(),
                encoders: Vec::new(),
            });
            shared_ref.failure.flight.store(number, Ordering::SeqCst);
            settle.number.store(number, Ordering::SeqCst);
            loss.open.fetch_add(1, Ordering::SeqCst);
            if let Some(work) = work {
                self.rt.set_tag(work.cb());
            }
            let called = crate::core::trip::stamp();
            if let Some(card) = &card {
                card.commits();
            }
            let committed = self.rt.commit();
            if called != 0 {
                let ns = crate::core::trip::stamp().saturating_sub(called);
                crate::core::trip::set_commit(called, ns);
                if let Some(card) = &card {
                    card.returned(called + ns);
                }
            }
            if committed.is_err() {
                if let Some(card) = &card {
                    card.refused();
                }
                loss.open.fetch_sub(1, Ordering::SeqCst);
                let flight = shared_ref.failure.flight.swap(0, Ordering::SeqCst);
                loss.flights.remove(flight);
                settle.settled();
            }
            committed
        };
        committed().or_else(|error| {
            taken.give_back();
            refused(error)
        })
    }

    fn device(&self) -> Option<<RtPlatform as Platform>::Device> {
        Some(self.device.clone_ref())
    }

    /// rt's signal; nothing, counted, for a nil event or one rt refuses (an encoder open, the
    /// command buffer committed).
    fn encode_signal(
        &self,
        event: Option<EventRef<'_, RtPlatform>>,
        value: u64,
    ) -> RaiseResult<()> {
        let sel = "encodeSignalEvent:value:";
        let external = matches!(event, Some(EventRef::Shared(event))
            if rt::SharedEvent::has_external_timeline(event));
        if let Some(event) = rt_event(sel, event) {
            let encoded = if external {
                self.rt
                    .encode_external_signal_event(event, value)
                    .map(|visibility| {
                        let writes = if super::copied::live_count() != 0 {
                            self.kept.copies().signal_writes()
                        } else {
                            Vec::new()
                        };
                        self.held
                            .lock()
                            .signal_visibility
                            .push((visibility, writes));
                    })
            } else {
                self.rt.encode_signal_event(event, value)
            };
            match encoded {
                Ok(()) => trace_event_op("evsignal", &self.rt, event, value),
                Err(error) => {
                    rt_refused(sel, &error);
                }
            }
        }
        Ok(())
    }

    /// The event's value set in the scheduled handler (the module's docs); nothing, counted, for
    /// nil.
    fn encode_signal_when_scheduled(
        &self,
        signal_event_scheduled: Option<&<RtPlatform as Platform>::SharedEvent>,
        value: u64,
    ) -> RaiseResult<()> {
        let sel = "encodeSignalEventScheduled:value:";
        let Some(event) = signal_event_scheduled else {
            refused_as(sel, RtRefusal::Refused, &"a nil event");
            return Ok(());
        };
        let traced = address(event.as_event());
        let event = rt::SharedEvent::clone(event);
        let signal = Scheduled::Signal(event, value);
        if self.hold(sel, |h| &mut h.scheduled, signal) {
            // evsched: command buffer, event, value (as evsignal's, [`trace_event_op`])
            trace::event("evsched", &[address(&self.rt), traced, value]);
        }
        Ok(())
    }

    /// rt's wait; nothing, counted, for a nil event or one rt refuses.
    fn encode_wait(&self, event: Option<EventRef<'_, RtPlatform>>, value: u64) -> RaiseResult<()> {
        let sel = "encodeWaitForEvent:value:";
        if let Some(event) = rt_event(sel, event) {
            match self.rt.encode_wait_for_event(event, value) {
                Ok(()) => trace_event_op("evwait", &self.rt, event, value),
                Err(error) => {
                    rt_refused(sel, &error);
                }
            }
        }
        Ok(())
    }

    /// rt's error as Metal's, the one its completed handlers learn, or the caller's failure of it
    /// (the module's docs).
    fn error(&self) -> Option<NsErrorText> {
        error_of(&self.rt, &self.kept.0)
    }

    /// Nothing for 0; other options are unbuilt ([`Unbuilt::Protection`]), counted, and change
    /// nothing the GPU runs.
    fn set_protection_options(&self, on: OnFault, options: u64) -> RaiseResult<()> {
        let _ = on;
        if options != 0 {
            refuse(Unbuilt::Protection, "setProtectionOptions:");
        }
        Ok(())
    }

    /// rt's status as Metal's, or the caller's failure of it (the module's docs).
    fn status(&self) -> CommandBufferStatus {
        status_of(&self.rt, &self.kept.0)
    }

    /// Ends the command buffer with `OutOfMemory` (the module's docs, "What a completed handler
    /// learns").
    fn fail_out_of_memory(&self) {
        self.kept.0.fail(ERROR_OUT_OF_MEMORY);
    }

    /// Ends the command buffer with `Internal` (the module's docs, "What a completed handler
    /// learns").
    fn fail_internal(&self) {
        self.kept.0.fail(ERROR_INTERNAL);
    }

    /// rt's wait, then the wait for its completed handlers handed on ([`hand_on`]); none,
    /// counted, where rt refuses it (in a scheduled handler, or on rt's completion thread for a
    /// command buffer not yet completed, which it would never see), and so on the queue of
    /// handlers handed on, as on rt's thread (the module's docs, "Handed on").
    fn wait_until_completed(&self, on: OnFault) -> RaiseResult<()> {
        let _ = on;
        let handing = RUNS_HANDED.get();
        if handing && !finished(&self.rt) {
            let own = rt::Error::Refused(rt::Refusal::WaitOnOwnThread);
            rt_refused("waitUntilCompleted", &own);
            return Ok(());
        }
        match self.rt.wait_until_completed() {
            Ok(_) => {
                if !handing {
                    self.kept.0.handed.wait();
                }
            }
            Err(error) => {
                rt_refused("waitUntilCompleted", &error);
            }
        }
        Ok(())
    }

    /// rt's wait; none, counted, where rt refuses it, as for
    /// [`wait_until_completed`](CommandBuffer::wait_until_completed).
    fn wait_until_scheduled(&self) -> RaiseResult<()> {
        if let Err(error) = self.rt.wait_until_scheduled() {
            rt_refused("waitUntilScheduled", &error);
        }
        Ok(())
    }

    /// Keeps `escapes`, its process's escaped copies, which its commit syncs when its commands
    /// may reach unbound memory (`super::copied`, the module's docs); the first named alone is
    /// kept.
    fn reaches_escaped(&self, escapes: &EscapedCopies) {
        let _ = self.escapes.set(escapes.clone());
    }

    /// Keeps `names`, the guest's names for its work, which its line names where rt ends it as in
    /// flight at its device's loss (the module's docs, "A lost device's line"); the first named
    /// alone is kept.
    fn names_work(&self, names: &Arc<WorkNames>) {
        if self.kept.0.failure.work.set(Arc::clone(names)).is_ok() {
            self.rt.name_display_trace_work(names.trace_work());
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;

    use super::*;
    use crate::core::platform::command::CommandQueue as _;
    use crate::core::platform::device::{GpuDevice as _, SettleBounds};
    use crate::core::platform::event::SharedEvent as _;
    use crate::core::platform::resource::Buffer as _;
    use crate::core::platform::types::NsRange;
    use crate::rt_platform::{RtBuffer, RtQueue};

    fn counted(code: &str) -> u64 {
        (crate::answer::degradation_counts().into_iter())
            .find(|(c, _)| c == code)
            .map_or(0, |(_, n)| n)
    }

    fn kept_for_test() -> Kept {
        let failure = Failure {
            error: OnceLock::new(),
            loss: Arc::new(DeviceLoss::new("test".to_owned())),
            work: OnceLock::new(),
            flight: AtomicU64::new(0),
        };
        Kept(Arc::new(CbShared {
            failure,
            handed: Handed::default(),
            failed: AtomicI64::new(0),
            leases: Mutex::new(Vec::new()),
            has_leases: AtomicBool::new(false),
            uses: Uses::default(),
            takes: Takes::default(),
            copies: super::super::copied::Used::default(),
        }))
    }

    #[test]
    fn encoders_share_retention_until_commit_or_abandonment() {
        use crate::core::platform::resource::Library as _;
        const NUMBERED: &[u8] =
            include_bytes!(concat!(env!("OUT_DIR"), "/numbered_samplers.metallib"));

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let lib = device
            .new_library(NUMBERED)
            .expect("no raise")
            .expect("metallib")
            .expect("library");
        let fun = lib
            .new_function(on, "numbered_sample")
            .expect("no raise")
            .expect("function");
        let state = device
            .new_compute_pipeline_state_for_function(Some(&fun))
            .expect("ok")
            .expect("pipeline");
        let lease = Arc::clone(state.lease().expect("a non-empty sampler lease"));
        drop(state);
        assert_eq!(Arc::strong_count(&lease), 1);

        let kept = kept_for_test();
        let encoder = kept.clone();
        kept.keep_lease(&lease);
        encoder.keep_lease(&lease);
        assert_eq!(Arc::strong_count(&lease), 2);
        let committed = kept.take_leases();
        assert!(encoder.take_leases().is_empty());
        assert_eq!(Arc::strong_count(&lease), 2);
        drop(committed);
        assert_eq!(Arc::strong_count(&lease), 1);

        let abandoned = kept_for_test();
        let last = abandoned.clone();
        let shared = Arc::clone(&abandoned.0);
        last.keep_lease(&lease);
        drop(abandoned);
        assert_eq!(Arc::strong_count(&lease), 2);
        drop(last);
        assert!(!shared.is_failed());
        drop(shared);
        assert_eq!(Arc::strong_count(&lease), 1);
    }

    #[test]
    fn surface_visibility_only_publishes_finished_prefixes_once() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut hooks = MergeHooks::default();
        for (after, surface) in [(0, 7), (1, 9), (2, 7), (3, 11)] {
            let output = Arc::clone(&calls);
            hooks
                .0
                .push_back((after, Box::new(move || output.lock().push(surface))));
        }
        hooks.through(1);
        hooks.through(1);
        assert_eq!(*calls.lock(), [7]);
        // The second signal did not advance its timeline.
        hooks.through(3);
        assert_eq!(*calls.lock(), [7, 9, 7]);
        hooks.through(usize::MAX);
        hooks.through(usize::MAX);
        assert_eq!(*calls.lock(), [7, 9, 7, 11]);
    }

    /// rt's errors are Metal's, in Metal's command buffer domain, as Metal answers its GPU's
    /// recovery: of a lost device's work, the first command buffer lost in flight the hang,
    /// `Timeout` (2), once for the device, and every other its victim, `Internal` (1), as is a
    /// command buffer ended unrun; one a command failed that used a memoryless texture
    /// `InvalidResource` (9), and one rt ended because its submission ran out of memory
    /// `OutOfMemory` (8), neither of which takes anything of the device's hang; each command
    /// buffer keeps the answer of its first read. rt's statuses are Metal's values.
    #[test]
    fn rt_s_errors_and_statuses_are_metal_s() {
        use rt::CommandBufferError::{DeviceLost, InvalidResource, NotRun, OutOfMemory};
        let codes = |errors: &[rt::CommandBufferError]| {
            let loss = DeviceLoss::new("a GPU".to_owned());
            (errors.iter())
                .map(|&e| ns_error(e, &loss, None, 0))
                .inspect(|e| assert_eq!(e.domain, ERROR_DOMAIN))
                .map(|e| e.code)
                .collect::<Vec<_>>()
        };
        let in_flight = DeviceLost { in_flight: true };
        let held = DeviceLost { in_flight: false };
        assert_eq!(codes(&[in_flight, in_flight, held]), [2, 1, 1]);
        assert_eq!(codes(&[held, NotRun, in_flight, in_flight]), [1, 1, 2, 1]);
        assert_eq!(codes(&[NotRun, held]), [1, 1]);
        let codes_of_invalid = codes(&[InvalidResource, in_flight, InvalidResource, in_flight]);
        assert_eq!(codes_of_invalid, [9, 2, 9, 1]);
        assert_eq!(codes(&[OutOfMemory, in_flight, OutOfMemory]), [8, 2, 8]);
        // A command buffer keeps its answer; the device's next one lost in flight is a victim.
        let loss = Arc::new(DeviceLoss::new("a GPU".to_owned()));
        let failure = |loss: &Arc<DeviceLoss>| Failure {
            error: OnceLock::new(),
            loss: Arc::clone(loss),
            work: OnceLock::new(),
            flight: AtomicU64::new(0),
        };
        let (first, second) = (failure(&loss), failure(&loss));
        assert_eq!(first.read(None), None);
        let reads = [first.read(Some(in_flight)), second.read(Some(in_flight))];
        assert_eq!(reads.map(|e| e.map(|e| e.code)), [Some(2), Some(1)]);
        assert_eq!(first.read(Some(in_flight)).map(|e| e.code), Some(2));
        assert_eq!(second.read(Some(in_flight)).map(|e| e.code), Some(1));
        let statuses = [
            rt::CommandBufferStatus::NotEnqueued,
            rt::CommandBufferStatus::Enqueued,
            rt::CommandBufferStatus::Committed,
            rt::CommandBufferStatus::Scheduled,
            rt::CommandBufferStatus::Completed,
            rt::CommandBufferStatus::Error,
        ];
        assert_eq!(statuses.map(|s| status(s).0), [0, 1, 2, 3, 4, 5]);
    }

    /// A lost device writes one line, at the first of its command buffers that fails with it lost,
    /// naming its GPU, the Vulkan call rt names as its loss and what it returned, and how many of
    /// its command buffers were committed and not complete then, the failing one among them; each
    /// command buffer that fails so is counted, once however often its error is read (the
    /// module's docs, "A lost device's line"). The line right after it says when the loss came,
    /// here that rt gave no time of it, and the fault's lines follow, here the one that rt read
    /// no report (`super::fault`). Where rt names no call, the line says so, and no fault's line
    /// follows.
    #[test]
    fn a_lost_device_writes_one_line_and_counts_each_command_buffer() {
        use rt::CommandBufferError::{DeviceLost, NotRun};
        let said = |gpu: &str| said_lost(&format!(" on {gpu} was lost "));
        let before = counted(DEVICE_LOST);
        let loss = Arc::new(
            DeviceLoss::new("A GPU (1234:5678)".to_owned()).with_cause(|| LossCause {
                loss: Some(rt::DeviceLoss {
                    call: "vkQueueSubmit2",
                    result: ash::vk::Result::ERROR_DEVICE_LOST,
                    fault: None,
                }),
                timing: None,
            }),
        );
        let failure = || Failure {
            error: OnceLock::new(),
            loss: Arc::clone(&loss),
            work: OnceLock::new(),
            flight: AtomicU64::new(0),
        };
        let (first, second, third) = (failure(), failure(), failure());
        // Three committed (`RtCommandBuffer::commit`'s count).
        loss.open.fetch_add(3, Ordering::SeqCst);
        // A command buffer ended unrun is no loss.
        third.completed(Some(NotRun));
        assert_eq!(said("A GPU (1234:5678)"), Vec::<String>::new());
        assert_eq!(counted(DEVICE_LOST), before);
        first.completed(Some(DeviceLost { in_flight: true }));
        second.completed(Some(DeviceLost { in_flight: false }));
        // Read again, each keeps its answer and is not counted again.
        let reads = [first.read(Some(NotRun)), second.read(Some(NotRun))];
        assert_eq!(reads.map(|e| e.map(|e| e.code)), [Some(2), Some(1)]);
        assert_eq!(
            said("A GPU (1234:5678)"),
            [
                "reims-vgpu: the rt platform's device on A GPU (1234:5678) was lost at \
                 vkQueueSubmit2 (ERROR_DEVICE_LOST), with 2 command buffers committed and not \
                 complete: further command buffers on this device fail (rt-device-lost)\n"
            ]
        );
        assert_eq!(
            said_lost(" on A GPU (1234:5678) at its loss: "),
            [
                "reims-vgpu: the rt platform's device on A GPU (1234:5678) at its loss: rt gave no \
                 time of the loss\n"
            ]
        );
        assert_eq!(
            said_lost(" on A GPU (1234:5678) faulted: "),
            [
                "reims-vgpu: the rt platform's device on A GPU (1234:5678) faulted: rt read no \
                 report of the fault (the device has no VK_EXT_device_fault, the read failed, or a \
                 window's swapchain reported the loss)\n"
            ]
        );
        assert_eq!(counted(DEVICE_LOST), before + 2);
        assert_eq!(loss.open.load(Ordering::SeqCst), 0);
        // Another device, whose loss rt names no call for.
        let other = Arc::new(DeviceLoss::new("B GPU (1234:9abc)".to_owned()));
        other.open.fetch_add(1, Ordering::SeqCst);
        let unnamed = Failure {
            error: OnceLock::new(),
            loss: Arc::clone(&other),
            work: OnceLock::new(),
            flight: AtomicU64::new(0),
        };
        unnamed.completed(Some(DeviceLost { in_flight: true }));
        assert_eq!(
            said("B GPU (1234:9abc)"),
            [
                "reims-vgpu: the rt platform's device on B GPU (1234:9abc) was lost with no call \
                 rt named, with 1 command buffers committed and not complete: further command \
                 buffers on this device fail (rt-device-lost)\n"
            ]
        );
        assert_eq!(
            said_lost(" on B GPU (1234:9abc) faulted: "),
            Vec::<String>::new()
        );
    }

    /// Each command buffer rt ends as in flight at its device's loss writes a line after the
    /// device's, naming the guest's command buffer and the first compute and render pipeline
    /// states its encoders set, `none` for a kind it set none of, as its caller named them; one cut
    /// in parts, which share its names, writes one however many of them are lost in flight, and
    /// one its caller named nothing for says it is the host's own, with its encoders as its entry
    /// on the device's list of command buffers in flight names them, where it is on it. One rt
    /// ends held, not in flight, writes none. Of the first [`IN_FLIGHT_NAMED`] each writes its
    /// line, the next that the rest are counted only, and each is counted once (the module's
    /// docs, "A lost device's line").
    #[test]
    fn each_command_buffer_lost_in_flight_names_the_guest_s_work() {
        use super::super::diag::Point;
        use super::super::fault::{CommittedBy, EncoderKind, EncoderNames, Flight, Name, Role};
        use rt::CommandBufferError::DeviceLost;
        let gpu = "C GPU (1234:def0)";
        let before = counted(DEVICE_LOST_IN_FLIGHT);
        let loss = Arc::new(DeviceLoss::new(gpu.to_owned()));
        let failure = |work: Option<&Arc<WorkNames>>| {
            loss.open.fetch_add(1, Ordering::SeqCst);
            let failure = Failure {
                error: OnceLock::new(),
                loss: Arc::clone(&loss),
                work: OnceLock::new(),
                flight: AtomicU64::new(0),
            };
            if let Some(work) = work {
                let _ = failure.work.set(Arc::clone(work));
            }
            failure
        };
        let lost = |failure: Failure, in_flight: bool| {
            failure.completed(Some(DeviceLost { in_flight }));
        };
        let in_flight = || {
            (said_lost(&format!(" device on {gpu}")).into_iter())
                .filter(|line| line.contains(" in flight "))
                .collect::<Vec<_>>()
        };
        // Its encoders set compute pipeline states 0xb, then 0xc, and a render one, 0xd, after.
        let both = Arc::new(WorkNames::new(0x2a));
        both.note_firsts(0xb, 0);
        both.note_firsts(0xc, 0xd);
        assert_eq!(both.firsts(), (0xb, 0xd));
        // Its two parts lost in flight, one held, one that set neither, and one of the host's.
        lost(failure(Some(&both)), true);
        lost(failure(Some(&both)), true);
        lost(failure(Some(&Arc::new(WorkNames::new(0x2c)))), false);
        lost(failure(Some(&Arc::new(WorkNames::new(0x2b)))), true);
        lost(failure(None), true);
        // A window's frame of the host's own, on the list: a clear of a swapchain image, then a
        // blit into it from the scanout's import.
        let image = Name::of_role(Role::SwapchainImage);
        let clear = EncoderNames {
            attachments: vec![(Point::Color(0), image)],
            ..EncoderNames::new(EncoderKind::Render).naming_operands(true)
        };
        let mut blit = EncoderNames::new(EncoderKind::Blit).naming_operands(true);
        let operands = blit.operands.as_mut().expect("it names its operands");
        operands.reads.note(Name::of_role(Role::ScanoutImport));
        operands.writes.note(image);
        let frame = failure(None);
        let listed = loss.flights.add(Flight {
            cb: None,
            part: None,
            by: CommittedBy::Platform,
            committed: 0,
            encoders: vec![clear, blit],
        });
        frame.flight.store(listed, Ordering::SeqCst);
        lost(frame, true);
        assert!(loss.flights.is_empty());
        let named = [
            "reims-vgpu: the guest's command buffer 0x2a was lost in flight on the rt platform's \
             device on C GPU (1234:def0), its encoders' first compute pipeline state 0xb and first \
             render pipeline state 0xd (rt-device-lost-in-flight)\n",
            "reims-vgpu: the guest's command buffer 0x2b was lost in flight on the rt platform's \
             device on C GPU (1234:def0), its encoders' first compute pipeline state none and \
             first render pipeline state none (rt-device-lost-in-flight)\n",
            "reims-vgpu: a command buffer of the host's own, which the guest does not number, was \
             lost in flight on the rt platform's device on C GPU (1234:def0) \
             (rt-device-lost-in-flight)\n",
            "reims-vgpu: a command buffer of the host's own, which the guest does not number, was \
             lost in flight on the rt platform's device on C GPU (1234:def0), its encoders (2): \
             render into colour 0 a window's swapchain image, blit from the scanout's import into \
             a window's swapchain image (rt-device-lost-in-flight)\n",
        ];
        assert_eq!(in_flight(), named);
        assert_eq!(counted(DEVICE_LOST_IN_FLIGHT), before + 4);
        // Seven more: the first four write theirs, the fifth that the rest are counted only.
        for cb in 0x30..0x37 {
            lost(failure(Some(&Arc::new(WorkNames::new(cb)))), true);
        }
        let lines = in_flight();
        assert_eq!(lines.len(), IN_FLIGHT_NAMED + 1, "{lines:#?}");
        assert_eq!(lines[..4], named);
        assert!(lines[7].contains("command buffer 0x33 was lost in flight"));
        assert_eq!(
            lines[8],
            "reims-vgpu: more command buffers were lost in flight on the rt platform's device on \
             C GPU (1234:def0): the degradation counts give how many in all \
             (rt-device-lost-in-flight)\n"
        );
        assert_eq!(counted(DEVICE_LOST_IN_FLIGHT), before + 11);
    }

    /// The lost devices' lines the process wrote that hold `part`.
    fn said_lost(part: &str) -> Vec<String> {
        (SAID_LOST.lock().iter())
            .filter(|line| line.contains(part))
            .cloned()
            .collect()
    }

    /// On the GPU the test holds, a loss reported to rt (rt's `Device::report_loss`, as a window's
    /// swapchain reports one its own Vulkan call meets first) is the device's: it is lost, a
    /// command buffer committed after it ends with Metal's `MTLCommandBufferErrorInternal` (1),
    /// its status an error, as its completed handler is told, and the device's line names the
    /// reported call and result, the line right after it rt's timing of the loss (rt's
    /// `Device::loss_timing`; the module's docs, "A lost device's line").
    #[test]
    fn a_loss_reported_to_rt_is_the_device_s_and_its_line_names_the_call_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let reported = " was lost at vkQueuePresentKHR (ERROR_DEVICE_LOST), with ";
        assert!(!device.is_lost());
        device.rt().report_loss(rt::DeviceLoss {
            call: "vkQueuePresentKHR",
            result: ash::vk::Result::ERROR_DEVICE_LOST,
            fault: None,
        });
        assert!(device.is_lost(), "the reported loss is the device's");
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        let told = Arc::new(Mutex::new(None));
        let tell = Arc::clone(&told);
        let see: CompletedHandler = Box::new(move |info: CompletedInfo| {
            *tell.lock() = Some((info.status, info.error));
        });
        assert_eq!(made.add_completed_handler(on, see), Ok(()));
        assert_eq!(made.commit(on), Ok(()));
        assert_eq!(made.wait_until_completed(on), Ok(()));
        let answered = |e: Option<NsErrorText>| e.map(|e| (e.domain, e.code));
        let failed = (
            CommandBufferStatus::ERROR,
            Some((ERROR_DOMAIN.to_owned(), ERROR_INTERNAL)),
        );
        assert_eq!((made.status(), answered(made.error())), failed);
        let told = told.lock().take().expect("the completed handler ran");
        assert_eq!((told.0, answered(told.1)), failed);
        let lines = said_lost(reported);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let timing = device
            .rt()
            .loss_timing()
            .expect("rt's timing of the loss it was told");
        let said = SAID_LOST.lock().clone();
        let at = said.iter().position(|line| line.contains(reported));
        let next = said
            .get(at.expect("the loss's line") + 1)
            .expect("a line after the loss's");
        assert!(
            next.ends_with(&format!(" at its loss: {timing}\n")),
            "{next:?}"
        );
    }

    /// On the GPU the test holds, a command buffer whose blit reads a texture of `Memoryless`
    /// storage, which rt fails as Metal fails it (rt's `CommandBufferError::InvalidResource`),
    /// ends with Metal's `MTLCommandBufferErrorInvalidResource` (9), its status an error, as its
    /// completed handler is told. The blit's encode answers as recorded, as Metal's call takes it,
    /// and no refusal is counted.
    #[test]
    fn a_memoryless_texture_s_blit_fails_its_command_buffer_as_invalid_resource_on_vulkan() {
        use crate::core::platform::types::{MtlOrigin, MtlSize};
        use crate::core::platform::values::TextureDesc;

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let desc = TextureDesc {
            pixel_format: 70,
            width: 4,
            height: 4,
            usage: 0x4,
            // MTLResourceStorageModeMemoryless.
            resource_options: Some(0x30),
            ..TextureDesc::default()
        };
        let made = device.new_texture(on, &platform.texture_descriptor(&desc));
        let memoryless = made.expect("never a raise").expect("a memoryless texture");
        let out = device.new_buffer_of_length(on, 64, 0);
        let out = out.expect("never a raise").expect("a buffer");
        let refusals = RtRefusal::ALL.map(|kind| counted(kind.code()));
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        let told = Arc::new(Mutex::new(None));
        let tell = Arc::clone(&told);
        let see: CompletedHandler = Box::new(move |info: CompletedInfo| {
            *tell.lock() = Some((info.status, info.error));
        });
        assert_eq!(made.add_completed_handler(on, see), Ok(()));
        let mut blit = made.new_blit_encoder_direct().expect("a blit encoder");
        blit.direct_copy_texture_to_buffer(
            Some(&memoryless),
            0,
            0,
            MtlOrigin::default(),
            MtlSize::new(4, 4, 1),
            Some(&out),
            0,
            16,
            64,
            false,
            0,
        );
        blit.direct_end_encoding();
        assert_eq!(made.commit(on), Ok(()));
        assert_eq!(made.wait_until_completed(on), Ok(()));
        let answered = |e: Option<NsErrorText>| e.map(|e| (e.domain, e.code));
        let failed = (
            CommandBufferStatus::ERROR,
            Some((ERROR_DOMAIN.to_owned(), ERROR_INVALID_RESOURCE)),
        );
        assert_eq!((made.status(), answered(made.error())), failed);
        let told = told.lock().take().expect("the completed handler ran");
        assert_eq!((told.0, answered(told.1)), failed);
        assert_eq!(RtRefusal::ALL.map(|kind| counted(kind.code())), refusals);
    }

    /// On the GPU the test holds, the device's settle waits for a command buffer committed before
    /// it, held on the GPU by a shared event's wait, until it has completed and its completed
    /// handler, the last, has run; past its bound it answers that one had not, naming it. A
    /// settle over a command buffer of one fill, committed just before it, is timed: its time
    /// goes to the test's output.
    #[test]
    #[allow(clippy::disallowed_methods)] // a measurement, and real-time waits for the GPU's work
    fn a_settle_waits_for_a_command_buffer_and_its_handlers_on_vulkan() {
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let shared = device.new_shared_event().expect("a shared event");
        // What the device committed of its own as it was made is waited for first.
        // Bounds of a settle that waits at most `bound` in all, saying nothing.
        let within = |bound| SettleBounds {
            quiet: bound,
            ceiling: bound,
            notice: Duration::MAX,
        };
        assert!(
            device
                .settle(within(Duration::from_secs(10)), &mut |_| {})
                .is_ok()
        );
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        made.names_work(&Arc::new(WorkNames::new(0x500_0000_0009)));
        assert_eq!(made.encode_wait(Some(EventRef::Shared(&shared)), 1), Ok(()));
        let (go, gate) = std::sync::mpsc::channel::<()>();
        let ran = Arc::new(AtomicBool::new(false));
        let handled = Arc::clone(&ran);
        let handler: CompletedHandler = Box::new(move |_| {
            let _ = gate.recv();
            handled.store(true, Ordering::SeqCst);
        });
        assert_eq!(made.add_completed_handler(on, handler), Ok(()));
        assert_eq!(made.commit(on), Ok(()));
        let left = device.settle(within(Duration::from_millis(50)), &mut |_| {});
        let left = left.expect_err("held on the GPU");
        assert!(
            left.starts_with(
                "1 command buffers committed before it had not completed and run their completed \
                 handlers: the oldest, the guest's command buffer 0x50000000009 of context 5, \
                 committed at "
            ),
            "{left}"
        );
        let settling = {
            let device = device.clone_ref();
            std::thread::Builder::new()
                .spawn(move || device.settle(within(Duration::from_secs(10)), &mut |_| {}))
                .expect("a thread")
        };
        assert_eq!(shared.set_signaled_value(1), Ok(()));
        // Complete, its handler holding: not settled. (Its wait would wait for the handler.)
        let until = Instant::now() + Duration::from_secs(10);
        while made.status() != CommandBufferStatus::COMPLETED && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
        std::thread::sleep(Duration::from_millis(50));
        assert!(!settling.is_finished());
        go.send(()).expect("the handler waits");
        let settled = settling.join().expect("the settle ends");
        assert_eq!(settled.map(|s| s.waited), Ok(1));
        assert!(ran.load(Ordering::SeqCst));

        let buffer = device.new_buffer_of_length(on, 1 << 20, 0);
        let buffer = buffer.expect("never a raise").expect("a buffer");
        let fill = queue.command_buffer(on).expect("never a raise");
        let fill = fill.expect("a command buffer");
        let mut blit = fill.new_blit_encoder_direct().expect("a blit encoder");
        blit.direct_fill_buffer(&buffer, NsRange::new(0, 1 << 20), 1);
        blit.direct_end_encoding();
        assert_eq!(fill.commit(on), Ok(()));
        let began = Instant::now();
        let settled = device.settle(within(Duration::from_secs(10)), &mut |_| {});
        let took = began.elapsed();
        // The fill may have completed and run its handlers before the settle began.
        let settled = settled.map(|s| s.waited);
        assert!(matches!(settled, Ok(0..=2)), "{settled:?}");
        eprintln!(
            "a settle over a command buffer of one 1 MiB fill committed just before it took \
             {took:?}, waiting for {settled:?} command buffers"
        );
    }

    /// On the GPU the test holds, a command buffer committed and not complete is on its device's
    /// list of those in flight, by the guest's id and its context; once it completes, it is off
    /// the list.
    #[test]
    fn a_command_buffer_in_flight_is_listed_with_its_context_and_encoders_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let buffer = device.new_buffer_of_length(on, 64, 0);
        let buffer = buffer.expect("never a raise").expect("a buffer");
        super::super::fault::name_buffer(&buffer, 0x500_0000_0041);
        let shared = device.new_shared_event().expect("a shared event");
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        made.names_work(&Arc::new(WorkNames::new(0x500_0000_0009)));
        assert_eq!(made.encode_wait(Some(EventRef::Shared(&shared)), 1), Ok(()));
        let mut blit = made.new_blit_encoder_direct().expect("a blit encoder");
        blit.direct_fill_buffer(&buffer, NsRange::new(0, 16), 1);
        blit.direct_end_encoding();
        let mut compute = made
            .new_compute_encoder_direct(false, 0)
            .expect("a compute encoder");
        compute.direct_set_buffers(0, 2, [(Some(&buffer), 0), (None, 0)].into_iter());
        compute.direct_end_encoding();
        assert_eq!(made.commit(on), Ok(()));

        let flights = &device.loss().flights;
        let gpu = "GPU (1234:def0)";
        let lines = flights.lines(gpu, super::super::fault::wall_now());
        assert_eq!(lines.len(), 2, "{lines:#?}");
        assert!(
            lines[0].starts_with(
                "reims-vgpu: the rt platform's device on GPU (1234:def0), at its loss, had 1 \
                 command buffers committed and not complete, the oldest committed first: the \
                 guest's command buffer 0x50000000009 of context 5, committed at "
            ),
            "{}",
            lines[0]
        );
        assert!(
            lines[0].ends_with(" s before the loss), with no encoders\n"),
            "{}",
            lines[0]
        );
        assert_eq!(shared.set_signaled_value(1), Ok(()));
        assert_eq!(made.wait_until_completed(on), Ok(()));
        assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
        let mut waited = 0;
        while !flights.is_empty() && waited < 1000 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            waited += 1;
        }
        assert!(flights.is_empty(), "{:#?}", flights.lines(gpu, 0));
    }

    /// On the GPU the test holds, a command buffer of the host's own (its caller named it no work)
    /// committed and not complete is listed as the host's own until it completes.
    #[test]
    fn a_host_command_buffer_in_flight_is_listed_with_its_operands_on_vulkan() {
        use crate::core::platform::descriptor::RenderPassDescriptor as _;
        use crate::core::platform::types::{MtlOrigin, MtlSize};
        use crate::core::platform::values::{ColorAttachmentSet, TextureDesc};

        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let scanout = device.new_buffer_of_length(on, 64, 0);
        let scanout = scanout.expect("never a raise").expect("a buffer");
        let texture = |usage: u64| {
            let desc = TextureDesc {
                pixel_format: 80,
                width: 4,
                height: 4,
                usage,
                ..TextureDesc::default()
            };
            let made = device.new_texture(on, &platform.texture_descriptor(&desc));
            made.expect("never a raise").expect("a texture")
        };
        let image = texture(0x4 | 0x1);
        let surface = texture(0x1);
        let shared = device.new_shared_event().expect("a shared event");
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        assert_eq!(made.encode_wait(Some(EventRef::Shared(&shared)), 1), Ok(()));
        let mut blit = made.new_blit_encoder_direct().expect("a blit encoder");
        blit.direct_copy_buffer_to_texture(
            Some(&scanout),
            0,
            16,
            64,
            MtlSize::new(4, 4, 1),
            Some(&image),
            0,
            0,
            MtlOrigin::new(0, 0, 0),
            false,
            0,
        );
        blit.direct_end_encoding();
        let pass = platform.new_render_pass_descriptor();
        let clear = ColorAttachmentSet {
            texture: Some(Some(&image)),
            load_action: Some(2),
            store_action: Some(1),
            ..ColorAttachmentSet::default()
        };
        assert_eq!(pass.set_color_attachment(on, 0, &clear), Ok(()));
        let mut render = made
            .new_render_encoder_direct(&pass)
            .expect("a render encoder");
        for index in [0, 1] {
            render.direct_set_fragment_texture(Some(&surface), index);
        }
        render.direct_end_encoding();
        assert_eq!(made.commit(on), Ok(()));

        let flights = &device.loss().flights;
        let gpu = "GPU (1234:def0)";
        let lines = flights.lines(gpu, super::super::fault::wall_now());
        assert_eq!(lines.len(), 2, "{lines:#?}");
        assert!(
            lines[0].contains(
                ", the oldest committed first: a command buffer of the host's own, committed at "
            ),
            "{}",
            lines[0]
        );
        assert_eq!(shared.set_signaled_value(1), Ok(()));
        assert_eq!(made.wait_until_completed(on), Ok(()));
        assert_eq!(made.status(), CommandBufferStatus::COMPLETED);
        let mut waited = 0;
        while !flights.is_empty() && waited < 1000 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            waited += 1;
        }
        assert!(flights.is_empty(), "{:#?}", flights.lines(gpu, 0));
    }

    /// On the GPU the test holds: a command buffer its caller failed for a deferred buffer's
    /// memory ends with Metal's `MTLCommandBufferErrorOutOfMemory` (8) once rt completes it, its
    /// status an error, as its completed handlers are told; one not failed completes with none
    #[test]
    fn a_command_buffer_failed_out_of_memory_ends_with_metal_s_error_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        for failed in [false, true] {
            let made = queue.command_buffer(on).expect("never a raise");
            let made = made.expect("a command buffer");
            let told = Arc::new(Mutex::new(None));
            let tell = Arc::clone(&told);
            let see: CompletedHandler = Box::new(move |info: CompletedInfo| {
                *tell.lock() = Some((info.status, info.error));
            });
            assert_eq!(made.add_completed_handler(on, see), Ok(()));
            if failed {
                made.fail_out_of_memory();
            }
            assert_eq!(made.commit(on), Ok(()));
            assert_eq!(made.wait_until_completed(on), Ok(()));
            let (status, error) = match failed {
                true => (
                    CommandBufferStatus::ERROR,
                    Some((ERROR_DOMAIN.to_owned(), ERROR_OUT_OF_MEMORY)),
                ),
                false => (CommandBufferStatus::COMPLETED, None),
            };
            let answered = |e: Option<NsErrorText>| e.map(|e| (e.domain, e.code));
            assert_eq!(
                (made.status(), answered(made.error())),
                (status, error.clone())
            );
            let told = told.lock().take().expect("the completed handler ran");
            assert_eq!((told.0, answered(told.1)), (status, error));
        }
    }

    /// On the GPU the test holds: a command buffer a dispatch of which its stage's fill skipped
    /// ends with Metal's `MTLCommandBufferErrorInternal` (1) once rt completes it, its status an
    /// error; the first failure set is the one it ends with, though its caller fails it for a
    /// deferred buffer's memory after
    #[test]
    fn a_command_buffer_a_skipped_dispatch_failed_ends_with_internal_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        made.kept.fail_internal();
        made.fail_out_of_memory();
        assert_eq!(made.commit(on), Ok(()));
        assert_eq!(made.wait_until_completed(on), Ok(()));
        let failed = (
            CommandBufferStatus::ERROR,
            Some((ERROR_DOMAIN.to_owned(), ERROR_INTERNAL)),
        );
        let answered = |e: Option<NsErrorText>| e.map(|e| (e.domain, e.code));
        assert_eq!((made.status(), answered(made.error())), failed);
    }

    #[test]
    fn visibility_and_callbacks_retire_in_order_on_vulkan() {
        let platform = RtPlatform::new();
        let device = platform.system_default_device().expect("a device");
        let queue = device.new_command_queue().expect("a queue");
        let on = OnFault::Return;
        let cb = queue
            .command_buffer(on)
            .expect("no raise")
            .expect("a buffer");
        let calls = Arc::new(Mutex::new(Vec::new()));
        let note = |name| {
            let calls = Arc::clone(&calls);
            move || calls.lock().push(name)
        };
        let observe = |name| -> CompletedHandler {
            let push = note(name);
            Box::new(move |info| {
                assert_eq!(info.status, CommandBufferStatus::COMPLETED);
                push();
            })
        };
        cb.add_completed_handler(on, observe("complete one"))
            .expect("complete");
        cb.add_post_merge_sync(note("visible"));
        cb.add_completion_seen_handler(on, observe("seen"))
            .expect("seen");
        cb.add_completed_handler(on, observe("complete two"))
            .expect("complete");
        cb.commit(on).expect("commit");
        cb.wait_until_completed(on).expect("wait");
        assert_eq!(
            *calls.lock(),
            ["visible", "seen", "complete one", "complete two"]
        );
    }

    /// On the GPU the test holds: rt's submit and completion threads run a command buffer's
    /// scheduled and completed handlers, which post onto the guest's queues and raise its
    /// interrupt, so each runs them with the wake slice (`crate::os::ask_wake_slice`), under the
    /// name rt gives it, which the slice's lines know it by. A rename of rt's threads, a handler
    /// moved off them, or one run before the thread asked shows here.
    #[cfg(target_os = "linux")]
    #[test]
    fn rt_s_submit_and_completion_threads_run_handlers_with_the_wake_slice_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = queue.command_buffer(on).expect("never a raise");
        let made = made.expect("a command buffer");
        type Ran = Arc<Mutex<Vec<(&'static str, Option<String>, u64)>>>;
        let ran: Ran = Arc::new(Mutex::new(Vec::new()));
        let note = |ran: &Ran, handler: &'static str| {
            let name = std::thread::current().name().map(str::to_owned);
            ran.lock().push((handler, name, crate::os::own_slice()));
        };
        let (on_submit, on_complete) = (Arc::clone(&ran), Arc::clone(&ran));
        let scheduled: ScheduledHandler = Box::new(move || note(&on_submit, "scheduled"));
        let completed: CompletedHandler =
            Box::new(move |_: CompletedInfo| note(&on_complete, "completed"));
        assert_eq!(made.add_scheduled_handler(on, scheduled), Ok(()));
        assert_eq!(made.add_completed_handler(on, completed), Ok(()));
        assert_eq!(made.commit(on), Ok(()));
        assert_eq!(made.wait_until_completed(on), Ok(()));
        let wake = crate::os::WAKE_SLICE_NS;
        let thread = |name: &str| Some(name.to_owned());
        assert_eq!(
            *ran.lock(),
            [
                ("scheduled", thread("m2v-submit"), wake),
                ("completed", thread("m2v-complete"), wake),
            ]
        );
    }

    /// Command buffers on the GPU the test holds: handlers in core's order whatever the order
    /// added, each completed handler told the status and GPU times; a handler added after the
    /// commit, and a second commit, refused and counted; kept whole once committed, and while it
    /// signals as scheduled; signals and waits on an
    /// event and a shared event across queues; a signal as scheduled set before the scheduled
    /// handlers added after it; nil events refused and counted; compute and render encoders
    /// unbuilt, nil and counted; protection options other than 0 counted; a wait in a scheduled
    /// handler refused, counted, and returning.
    #[test]
    fn command_buffers_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = |queue: &RtObj<RtQueue>| {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let metal = RtRefusal::Refused.code();

        // Handlers.
        let first = made(&queue);
        assert_eq!(first.status(), CommandBufferStatus::NOT_ENQUEUED);
        assert!(first.device().is_some_and(|d| d.id() == device.id()));
        let ran = Arc::new(Mutex::new(Vec::new()));
        let note = |name: &'static str| -> ScheduledHandler {
            let ran = Arc::clone(&ran);
            Box::new(move || ran.lock().push((name, None)))
        };
        let see = |name: &'static str| -> CompletedHandler {
            let ran = Arc::clone(&ran);
            Box::new(move |info: CompletedInfo| ran.lock().push((name, Some(info))))
        };
        assert_eq!(first.add_completed_handler(on, see("completed")), Ok(()));
        assert_eq!(first.add_scheduled_handler(on, note("scheduled")), Ok(()));
        assert_eq!(first.add_completion_seen_handler(on, see("seen")), Ok(()));
        assert_eq!(first.add_submission_handler(on, note("submission")), Ok(()));
        let before = counted(metal);
        assert_eq!(first.commit(on), Ok(()));
        assert_eq!(first.add_completed_handler(on, see("late")), Ok(()));
        assert_eq!(first.commit(on), Ok(()));
        assert_eq!(counted(metal), before + 2);
        assert_eq!(first.wait_until_scheduled(), Ok(()));
        assert_eq!(first.wait_until_completed(on), Ok(()));
        assert_eq!(first.status(), CommandBufferStatus::COMPLETED);
        assert_eq!(first.error(), None);
        let order = ran.lock();
        let names: Vec<&str> = order.iter().map(|(name, _)| *name).collect();
        assert_eq!(names, ["submission", "scheduled", "seen", "completed"]);
        for (_, info) in order.iter().skip(2) {
            let info = info.as_ref().expect("a completed handler's info");
            assert_eq!(info.status, CommandBufferStatus::COMPLETED);
            assert_eq!(info.error, None);
            let (start, end) = info.gpu_times_ns.expect("GPU times");
            assert!(start != 0 && start <= end, "{start} {end}");
        }
        drop(order);

        // Events: the waits, on another queue, committed first.
        let event = device.new_event(on).expect("never a raise");
        let event = event.expect("an event");
        let shared = device.new_shared_event().expect("a shared event");
        let other = device.new_command_queue().expect("another command queue");
        let waits = made(&other);
        assert_eq!(waits.encode_wait(Some(EventRef::Event(&event)), 1), Ok(()));
        assert_eq!(
            waits.encode_wait(Some(EventRef::Shared(&shared)), 7),
            Ok(())
        );
        assert_eq!(waits.commit(on), Ok(()));
        let signals = made(&queue);
        assert_eq!(
            signals.encode_signal(Some(EventRef::Event(&event)), 1),
            Ok(())
        );
        assert_eq!(
            signals.encode_signal(Some(EventRef::Shared(&shared)), 5),
            Ok(())
        );
        assert_eq!(signals.commit(on), Ok(()));
        assert_eq!(signals.wait_until_completed(on), Ok(()));
        assert_eq!(signals.status(), CommandBufferStatus::COMPLETED);
        assert_eq!(shared.signaled_value(), 5);
        assert_ne!(waits.status(), CommandBufferStatus::COMPLETED);
        assert_eq!(shared.set_signaled_value(7), Ok(()));
        assert_eq!(waits.wait_until_completed(on), Ok(()));
        assert_eq!(waits.status(), CommandBufferStatus::COMPLETED);

        // A signal as scheduled, before the scheduled handler added after it.
        let at_scheduled = device.new_shared_event().expect("a shared event");
        let scheduled = made(&queue);
        assert_eq!(
            scheduled.encode_signal_when_scheduled(Some(&at_scheduled), 9),
            Ok(())
        );
        let saw = Arc::new(AtomicU64::new(0));
        let (seen, read) = (Arc::clone(&saw), at_scheduled.clone_ref());
        let look = move || seen.store(read.signaled_value(), Ordering::Release);
        assert_eq!(scheduled.add_scheduled_handler(on, Box::new(look)), Ok(()));
        assert_eq!(scheduled.commit(on), Ok(()));
        assert_eq!(scheduled.wait_until_completed(on), Ok(()));
        assert_eq!(saw.load(Ordering::Acquire), 9);

        // Nil events.
        let before = counted(metal);
        let nil = made(&queue);
        assert_eq!(nil.encode_signal(None, 1), Ok(()));
        assert_eq!(nil.encode_wait(None, 1), Ok(()));
        assert_eq!(nil.encode_signal_when_scheduled(None, 1), Ok(()));
        assert_eq!(counted(metal), before + 3);

        // A pass of no attachment at Metal's default sample count of 0, which Metal refuses, and
        // unbuilt protection options; the command buffer still runs.
        let refused = counted(metal);
        let protection = counted(Unbuilt::Protection.code());
        let pass = platform.new_render_pass_descriptor();
        assert!(nil.new_render_encoder_direct(&pass).is_none());
        assert_eq!(counted(metal), refused + 1);
        assert_eq!(nil.set_protection_options(on, 0), Ok(()));
        assert_eq!(counted(Unbuilt::Protection.code()), protection);
        assert_eq!(nil.set_protection_options(on, 1), Ok(()));
        assert_eq!(counted(Unbuilt::Protection.code()), protection + 1);
        assert_eq!(nil.commit(on), Ok(()));
        assert_eq!(nil.wait_until_completed(on), Ok(()));
        assert_eq!(nil.status(), CommandBufferStatus::COMPLETED);

        // A wait in a scheduled handler: rt's refusal on a rule of its own.
        let (ours, before) = (RtRefusal::Ours.code(), counted(metal));
        let ours_before = counted(ours);
        let waiter = made(&queue);
        let returned = Arc::new(AtomicBool::new(false));
        let (done, me) = (Arc::clone(&returned), waiter.clone_ref());
        let wait = move || {
            let waited = me.wait_until_completed(OnFault::Return);
            done.store(waited.is_ok(), Ordering::Release);
        };
        assert_eq!(waiter.add_scheduled_handler(on, Box::new(wait)), Ok(()));
        assert_eq!(waiter.commit(on), Ok(()));
        assert_eq!(waiter.wait_until_completed(on), Ok(()));
        assert!(returned.load(Ordering::Acquire));
        assert_eq!(counted(ours), ours_before + 1);
        assert_eq!(counted(metal), before);
    }

    /// On the GPU the test holds, with no fault: each commit gives rt's command buffer the
    /// guest's command buffer's object id as its tag (the module's docs, "Its tag"), and rt's
    /// record of its queue's last command buffers names it by that id; one its caller named no
    /// work for keeps rt's 0.
    #[test]
    fn a_commit_tags_rt_s_command_buffer_with_the_guest_s_id_on_vulkan() {
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let queue = device.new_command_queue().expect("a command queue");
        let made = || {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let id = 0x500_0000_0021;
        let first = made();
        first.names_work(&Arc::new(WorkNames::new(id)));
        assert_eq!(first.rt().tag(), 0, "tagged before its commit");
        assert_eq!(first.commit(on), Ok(()));
        assert_eq!(first.wait_until_completed(on), Ok(()));
        assert_eq!(first.rt().tag(), id);
        // The host's own.
        let host = made();
        assert_eq!(host.commit(on), Ok(()));
        assert_eq!(host.wait_until_completed(on), Ok(()));
        assert_eq!(host.rt().tag(), 0);
        // rt's record, read from the device as a loss with no fault report reads it.
        let recent = device.rt().recent_command_buffers();
        let tagged = recent.iter().filter(|recent| recent.tag == id).count();
        assert_eq!(tagged, 1, "{recent:?}");
    }

    #[test]
    fn work_committed_after_a_scheduling_runs_after_it_on_vulkan() {
        use crate::core::num::ToUsize as _;
        const HALF: u64 = 64 << 20;
        const READ: u64 = 4096;
        let platform = RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let on = OnFault::Return;
        let made = |queue: &RtObj<RtQueue>| {
            let made = queue.command_buffer(on).expect("never a raise");
            made.expect("a command buffer")
        };
        let buffer = |length: u64, options: u64| {
            let made = device.new_buffer_of_length(on, length, options);
            made.expect("never a raise").expect("a buffer")
        };
        let (slow, read, out) = (buffer(2 * HALF, 0x20), buffer(READ, 0), buffer(READ, 0));
        // SAFETY: a Shared buffer's contents are mapped, `READ` bytes long.
        let bytes = |buffer: &RtObj<RtBuffer>| unsafe {
            std::slice::from_raw_parts(buffer.contents().as_ptr::<u8>(), READ.to_usize()).to_vec()
        };
        // SAFETY: as `bytes`'s; no command buffer uses `read` yet.
        unsafe { std::ptr::write_bytes(read.contents().as_ptr::<u8>(), 0x11, READ.to_usize()) };

        let sink = device
            .new_command_queue_unshared()
            .expect("an unshared queue");
        let reader = made(&sink);
        let mut blit = reader.new_blit_encoder_direct().expect("a blit encoder");
        for n in 0..32u64 {
            blit.direct_copy_buffer_to_buffer(
                Some(&slow),
                n % 2 * HALF,
                Some(&slow),
                (n + 1) % 2 * HALF,
                HALF,
            );
        }
        blit.direct_copy_buffer_to_buffer(Some(&read), 0, Some(&out), 0, READ);
        blit.direct_end_encoding();
        let (scheduled, signal) = std::sync::mpsc::channel();
        let note = Box::new(move || scheduled.send(()).expect("the test waits"));
        assert_eq!(reader.add_scheduled_handler(on, note), Ok(()));
        assert_eq!(reader.commit(on), Ok(()));
        let patience = std::time::Duration::from_secs(10);
        signal.recv_timeout(patience).expect("the reader scheduled");

        let plain = device.new_command_queue().expect("a queue");
        let other = device
            .new_command_queue_unshared()
            .expect("an unshared queue");
        let fills = [(&plain, 0, 0xee), (&other, READ / 2, 0xdd)].map(|(queue, at, value)| {
            let fill = made(queue);
            let mut blit = fill.new_blit_encoder_direct().expect("a blit encoder");
            blit.direct_fill_buffer(&read, NsRange::new(at, READ / 2), value);
            blit.direct_end_encoding();
            assert_eq!(fill.commit(on), Ok(()));
            fill
        });
        for each in fills.iter().chain([&reader]) {
            assert_eq!(each.wait_until_completed(on), Ok(()));
            assert_eq!(each.status(), CommandBufferStatus::COMPLETED);
        }
        let half = READ.to_usize() / 2;
        let filled = [vec![0xee; half], vec![0xdd; half]].concat();
        assert_eq!(bytes(&read), filled, "the fills ran");
        let unfilled = vec![0x11; READ.to_usize()];
        assert_eq!(bytes(&out), unfilled, "the copy read before the fills");
    }
}
