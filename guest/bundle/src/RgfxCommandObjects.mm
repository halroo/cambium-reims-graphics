/*
 * RgfxCommandObjects: see RgfxCommandObjects.h for the object graph and conventions.
 * Each encoder selector is a thin forwarder to the matching RgfxEncoder op; the op
 * stream, its framing and the command-buffer header are RgfxEncoder's (RgfxEncoder.hpp),
 * which mirrors the host decoder crates/reims-vgpu/src/graphics/decode/{cmdbuf,render,
 * compute,blit}.rs. Our own ObjC++; no Apple private SPI.
 *
 * ARGUMENT HANDLES. Every resource/pipeline/state/event argument Metal hands an
 * encoder is one of our RgfxResource wrappers; `rgfxId` reads its host handle (0 for
 * nil), as the convention requires.
 *
 * SINGLE vs ARRAY ops. Where RgfxEncoder has only the array form of a binding op
 * (e.g. renderSetVertexBuffers but no single vertex-buffer op), the single Metal
 * selector (setVertexBuffer:offset:atIndex:) forwards a one-element array at the given
 * index, exactly as the host reads it.
 *
 * INLINE BYTES. setFragmentBytes:, setObjectBytes:, setMeshBytes:, and compute setBytes: pass
 * inline bytes directly through M2vApi into metal2vulkan-runtime's in-process constant ring.
 * setVertexBytes: uses RgfxUploads + renderSetVertexUpload so constant-stride draw loops fold
 * through render_vertex_draws -> draw_primitives_with_offsets.
 *
 * QUEUE BARRIERS. metal2vulkan-runtime executes encoders sequentially in queue submission order
 * with full barrier tracking, so barrierAfterQueueStages:beforeStages: requires no synthetic
 * Vulkan fences.
 *
 * The render SPI-only ops with no public selector (provoking-vertex, alpha-test ref, line width,
 * point size, viewport-transform, primitive-restart, depth/stencil "cleared", resolve textures,
 * tile-dispatch in-region, vertex-amplification mode), the compute encoder's GPU-side
 * conditionals and loops (encodeStartIf/While/Else/DoWhile), its compressed-texture flush and
 * computeDispatchThreadsIndirect, and the blit fill-texture, fill-buffer-pattern4 and
 * invalidate-compressed ops each have an RgfxEncoder op, which the host decodes. These classes
 * send three of them: line width, provoking vertex and primitive restart. They send none of the
 * rest: the depth/stencil "cleared" hints do nothing, as Metal's base encoders do; tile
 * dispatches over a region, vertex-amplification modes and GPU-side control flow are refused and
 * logged (RgfxUnsupported.h); the blit fills and the invalidations raise an unrecognized
 * selector, as Metal's x86 encoders do; and the others are absent, as from the x86 Macs'
 * encoders (tests/protocol_members.txt). Of the ops, rt builds the alpha-test reference value, a
 * line width of 1, an enabled primitive restart and viewport transform, no resolve texture, and a
 * buffer fill of one byte value; the compressed-texture flush and the invalidations do nothing;
 * the rest are Unbuilt (crates/reims-vgpu-vulkan's rt_platform render.rs, compute.rs and
 * blit.rs). The public members of features the device does not support
 * (function tables, acceleration structures, mesh and object stages, counters, tensors,
 * depth bounds, colour attachment maps, depth store-action options) do nothing on the wire
 * and are logged (RgfxUnsupported.h).
 */

#import "RgfxCommandObjects.h"
#include "RgfxLogOnce.hpp"
#import "RgfxBuffer.h"
#import "RgfxComputePipelineState.h"
#import "RgfxEvent.h"
#import "RgfxFence.h"
#import "RgfxSharedEvent.h"
#import "RgfxIOSurface.h"
#import "RgfxIndirectCommandBuffer.h"
#import "RgfxInterop.h"
#import "RgfxMetalError.h"
#import "RgfxMetalPrivate.h"
#import "RgfxRenderPipelineState.h"
#import "RgfxResidencySet.h"
#import "RgfxUnsupported.h"
#import "RgfxUploads.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mach/mach_time.h>
#include <mutex>
#include <os/lock.h>
#include <vector>

#include "RgfxEncoder.hpp"
#include "RgfxObjectModel.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxUnixRuntime.hpp"
#include "reims_graphics_wire.h"
#include "RgfxLog.hpp"

namespace {

// The guest's host time in seconds, the clock CACurrentMediaTime reads (mach_absolute_time).
CFTimeInterval rgfxHostTime()
{
	static mach_timebase_info_data_t timebase = [] {
		mach_timebase_info_data_t t = {};
		mach_timebase_info(&t);
		return t;
	}();
	return static_cast<CFTimeInterval>(mach_absolute_time()) * timebase.numer / timebase.denom /
	       1e9;
}

} // namespace

// The logs of a command buffer: none, as the device runs no shader that logs.
@interface RgfxLogContainer : NSObject <MTLLogContainer>
@end

@implementation RgfxLogContainer
RGFX_LOG_UNRECOGNIZED

- (NSUInteger)countByEnumeratingWithState:(NSFastEnumerationState *)state
                                  objects:(id __unsafe_unretained _Nullable[_Nonnull])buffer
                                    count:(NSUInteger)len
{
	return 0;
}
@end

namespace {

// What a mesh command answers where the host makes no mesh pipeline (RGFX_FEATURE_MESH_PIPELINES):
// no mesh pipeline can be made, so it draws nothing.
constexpr const char *kNoMeshes = "mesh shading (the host makes no mesh pipeline)";

/// Whether the `n`th (from 0) occurrence of a repeated log line is logged: the first alone, as
/// for every degradation (docs/conventions.md); `count` counts them all.
bool logEventOp(std::atomic<uint64_t> &count, uint64_t *n)
{
	*n = count.fetch_add(1, std::memory_order_relaxed);
	return *n == 0;
}

std::atomic<uint64_t> g_foreignEvents{0};
std::atomic<uint64_t> g_bytesDropped{0};

/// Puts an encoder's inline bytes (set*Bytes:length:atIndex:) in its command buffer's upload
/// chunks (RgfxUploads.h), answering the buffer and offset they lie at to bind; false, said in
/// the log, where no chunk could be had (the region has no room): the binding is not made, and
/// the command buffer fails with MTLCommandBufferErrorOutOfMemory when it completes.
bool rgfxPutBytes(RgfxUploadArena *uploads, RgfxUploadCursor &cursor, const void *bytes,
                  NSUInteger length, __unsafe_unretained id<MTLBuffer> *buffer, uint64_t *offset)
{
	if (uploads != nullptr && uploads->put(cursor, bytes, length, buffer, offset)) {
		return true;
	}
	uint64_t n = 0;
	if (logEventOp(g_bytesDropped, &n)) {
		rgfxLogLine(@"RGFX: %lu inline bytes have no upload chunk (no region room): their binding is "
		            @"not made, and the command buffer fails",
		            (unsigned long)length);
	}
	return false;
}

/// The host handle naming `obj` (0 = nil). Every Metal object the guest sees is one
/// of our RgfxResource wrappers. These helpers take their object unretained: their callers hold
/// it for the call.
uint64_t rgfxId(__unsafe_unretained id obj)
{
	return RgfxResourceId(obj);
}

/// Track submitted uses independently of whether the command buffer owns its objects.
/// Unretained buffers hold only counters shared by views and their backing storage.
/// - `resources` holds ONLY objects with `_rgfxTracksInFlight != 0` (buffers, textures, ICBs,
///   visible function tables) so `begin()`/`land()` update `_rgfxInFlightAt` directly with zero
///   dynamic ObjC/type checks and zero atomic traffic on pipelines, samplers, or states.
/// - `others` retains pipelines, samplers, depth-stencil states, heaps, events, fences, and
///   foreign objects until command buffer completion.
/// - Single-encoder non-parallel command buffers append via `rgfxKeep` with zero locks; parallel
///   render sub-encoders (`RgfxEncoder::SegmentOf`) append via `rgfxKeepLocked`.
struct RgfxKept {
	os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
	std::vector<RgfxResource *> resources;
	std::vector<id> others;
	std::vector<RgfxBorrowedFlight::Ref> borrowed;
	size_t inFlight = 0;
	bool begun = false;
	bool landed = false;

	void pushUnlocked(const void *object, bool tracksInFlight)
	{
		if (tracksInFlight)
			resources.push_back((__bridge RgfxResource *)const_cast<void *>(object));
		else
			others.push_back((__bridge id)object);
	}

	void track(__unsafe_unretained RgfxResource *resource, bool parallel)
	{
		auto use = resource->_rgfxInFlightAt->borrow();
		if (parallel)
			os_unfair_lock_lock(&lock);
		borrowed.push_back(std::move(use));
		if (parallel)
			os_unfair_lock_unlock(&lock);
	}

	/// Counts the resources kept so far in flight (RgfxInFlightBegin), once, and only before
	/// land: the buffer is submitted.
	void begin()
	{
		os_unfair_lock_lock(&lock);
		if (!begun && !landed) {
			for (__unsafe_unretained RgfxResource *r : resources)
				RgfxInFlightBegin(r->_rgfxInFlightAt->retained);
			for (const auto &use : borrowed)
				RgfxInFlightBegin(use->pending);
			inFlight = resources.size();
			begun = true;
		}
		os_unfair_lock_unlock(&lock);
	}

	/// Counts the resources begin counted out of flight (RgfxInFlightEnd), once: the buffer's
	/// results are where the CPU sees them, or it goes without them.
	void land()
	{
		os_unfair_lock_lock(&lock);
		if (begun && !landed) {
			for (size_t i = 0; i < inFlight; i++)
				RgfxInFlightEnd(resources[i]->_rgfxInFlightAt->retained);
			for (const auto &use : borrowed)
				RgfxInFlightEnd(use->pending);
		}
		landed = true;
		os_unfair_lock_unlock(&lock);
	}

	/// Lets every object go, outside the lock (a dealloc may run), landed first.
	void clear()
	{
		land();
		std::vector<RgfxResource *> goneResources;
		std::vector<id> goneOthers;
		std::vector<RgfxBorrowedFlight::Ref> goneBorrowed;
		os_unfair_lock_lock(&lock);
		goneResources.swap(resources);
		goneOthers.swap(others);
		goneBorrowed.swap(borrowed);
		os_unfair_lock_unlock(&lock);
	}
};

void rgfxKeep(void *context, const void *object, bool tracksInFlight)
{
	static_cast<RgfxKept *>(context)->pushUnlocked(object, tracksInFlight);
}

void rgfxKeepLocked(void *context, const void *object, bool tracksInFlight)
{
	RgfxKept *kept = static_cast<RgfxKept *>(context);
	os_unfair_lock_lock(&kept->lock);
	kept->pushUnlocked(object, tracksInFlight);
	os_unfair_lock_unlock(&kept->lock);
}

enum RgfxNaming { kRgfxNamed, kRgfxReads, kRgfxWrites, kRgfxBinds };

template <RgfxNaming how>
__attribute__((always_inline)) inline uint64_t rgfxNote(RgfxEncoder *enc, __unsafe_unretained id obj,
                                                        bool *overSurface = nullptr)
{
	uint64_t id = 0;
	if (enc != nullptr && enc->namedBefore((__bridge const void *)obj, &id))
		return id;
	if (!RgfxIsResource(obj)) {
		if (enc != nullptr && enc->hasKeeper() && obj != nil)
			enc->keep((__bridge const void *)obj, false);
		return 0;
	}
	__unsafe_unretained RgfxResource *r = (RgfxResource *)obj;
	const bool surface = r->_rgfxSurfaceRoot != nil;
	if (how != kRgfxNamed) {
		if (overSurface != nullptr)
			*overSurface = surface;
		if (surface)
			rgfxIOSurfaceNoteUse(enc, obj);
	}
	id = r->_objId;
	if (enc != nullptr && enc->usageTracker() && (enc->hasKeeper() || r->_rgfxTracksInFlight)) {
		const uint64_t stamp = enc->keepStamp();
		if (__atomic_load_n(&r->_rgfxKeptBy, __ATOMIC_RELAXED) != stamp) {
			__atomic_store_n(&r->_rgfxKeptBy, stamp, __ATOMIC_RELAXED);
			if (enc->hasKeeper())
				enc->keep((__bridge const void *)obj, r->_rgfxTracksInFlight != 0);
			else
				static_cast<RgfxKept *>(enc->usageTracker())->track(r, enc->isSegment());
		}
		if (enc->hasKeeper() && !surface)
			enc->namedNote((__bridge const void *)obj, id);
	}
	return id;
}

uint64_t rgfxNamed(RgfxEncoder *enc, __unsafe_unretained id obj)
{
	return rgfxNote<kRgfxNamed>(enc, obj);
}

uint64_t rgfxReads(RgfxEncoder *enc, __unsafe_unretained id obj)
{
	return rgfxNote<kRgfxReads>(enc, obj);
}

uint64_t rgfxWrites(RgfxEncoder *enc, __unsafe_unretained id obj)
{
	return rgfxNote<kRgfxWrites>(enc, obj);
}

uint64_t rgfxBinds(RgfxEncoder *enc, __unsafe_unretained id obj, bool *overSurface = nullptr)
{
	return rgfxNote<kRgfxBinds>(enc, obj, overSurface);
}

uint64_t rgfxUses(RgfxEncoder *enc, __unsafe_unretained id obj, MTLResourceUsage usage)
{
	const bool writes = (usage & MTLResourceUsageWrite) != 0;
	if (writes)
		rgfxIOSurfaceNoteWrite(enc, obj);
	rgfxIOSurfaceNoteUse(enc, obj);
	return rgfxNamed(enc, obj);
}

void rgfxNoteResident(RgfxSurfaceBindings &bindings, __unsafe_unretained id resource,
                      MTLResourceUsage usage)
{
	if ((usage & MTLResourceUsageWrite) == 0)
		bindings.resident(resource, usage);
}

/// The RGFX_RESOURCE_KIND_* of a Metal resource, for the resource-reference ops. A visible
/// function table is none: the host makes nothing resident, and its table is read through its
/// gpuResourceID, so a useResource: of one only keeps it while the command buffer runs.
uint32_t rgfxResourceKind(id<MTLResource> res)
{
	if ([res conformsToProtocol:@protocol(MTLBuffer)])
		return RGFX_RESOURCE_KIND_BUFFER;
	if ([res conformsToProtocol:@protocol(MTLTexture)])
		return RGFX_RESOURCE_KIND_TEXTURE;
	if ([res conformsToProtocol:@protocol(MTLIndirectCommandBuffer)])
		return RGFX_RESOURCE_KIND_ICB;
	return RGFX_RESOURCE_KIND_NONE;
}

/// The level of `t` whose size is `other`'s first level's, in `*level`; false where none is.
bool rgfxLevelMatching(id<MTLTexture> t, id<MTLTexture> other, NSUInteger *level)
{
	for (NSUInteger m = 0; m < t.mipmapLevelCount; m++) {
		if (std::max<NSUInteger>(1, t.width >> m) == other.width &&
		    std::max<NSUInteger>(1, t.height >> m) == other.height &&
		    std::max<NSUInteger>(1, t.depth >> m) == other.depth) {
			*level = m;
			return true;
		}
	}
	return false;
}

/// The slices a blit's whole-surface copy counts in `t`: its array length, six faces a cube.
NSUInteger rgfxSurfaceSlices(id<MTLTexture> t)
{
	NSUInteger slices = t.arrayLength != 0 ? t.arrayLength : 1;
	if (t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray)
		slices *= 6;
	return slices;
}

/// The f64 bits of `v`, as a clear-colour/viewport field travels on the wire.
uint64_t f64bits(double v)
{
	uint64_t bits;
	std::memcpy(&bits, &v, sizeof(bits));
	return bits;
}

/// Fills a colour attachment record from a Metal descriptor.
void fillColor(RgfxRenderPassColorAttachment *c, MTLRenderPassColorAttachmentDescriptor *d)
{
	*c = {};
	c->texture_obj_id = rgfxId(d.texture);
	c->resolve_texture_obj_id = rgfxId(d.resolveTexture);
	MTLClearColor cc = d.clearColor;
	c->clear_color_bits[0] = f64bits(cc.red);
	c->clear_color_bits[1] = f64bits(cc.green);
	c->clear_color_bits[2] = f64bits(cc.blue);
	c->clear_color_bits[3] = f64bits(cc.alpha);
	c->load_action = static_cast<uint32_t>(d.loadAction);
	c->store_action = static_cast<uint32_t>(d.storeAction);
	c->store_action_options = static_cast<uint32_t>(d.storeActionOptions);
	c->level = static_cast<uint32_t>(d.level);
	c->slice = static_cast<uint32_t>(d.slice);
	c->depth_plane = static_cast<uint32_t>(d.depthPlane);
	c->resolve_level = static_cast<uint32_t>(d.resolveLevel);
	c->resolve_slice = static_cast<uint32_t>(d.resolveSlice);
	c->resolve_depth_plane = static_cast<uint32_t>(d.resolveDepthPlane);
}

/// Translates an MTLRenderPassDescriptor into the wire pass descriptor and its colour
/// attachments, returning the colour count (highest set attachment index + 1, so
/// gaps stay as absent attachments). `colors` is filled with `count` records.
/// Records on `enc` the textures the pass `d` writes, its attachments and their resolve
/// targets: those over an IOSurface or over app memory (a no-copy buffer's), and every one as
/// the command buffer's to keep.
void noteRenderPassWrites(RgfxEncoder *enc, MTLRenderPassDescriptor *d)
{
	auto note = [enc](id<MTLTexture> t) {
		rgfxIOSurfaceNoteWrite(enc, t);
		(void)rgfxWrites(enc, t);
	};
	for (uint32_t i = 0; i < 8; i++) {
		note(d.colorAttachments[i].texture);
		note(d.colorAttachments[i].resolveTexture);
	}
	note(d.depthAttachment.texture);
	note(d.depthAttachment.resolveTexture);
	note(d.stencilAttachment.texture);
	note(d.stencilAttachment.resolveTexture);
}

/// The sample positions `d` holds (setSamplePositions:count:), as the pass's record carries them;
/// false where it holds none, so the pass keeps the device's default positions. Metal's descriptor
/// takes only counts of 2, 4 or 8 (measured on the M3 Max, macOS 27: any other count asserts in
/// setSamplePositions:count:), all within the record's sixteen.
bool fillSamplePositions(MTLRenderPassDescriptor *d, RgfxRenderPassSamplePositions *out)
{
	*out = {};
	const NSUInteger n = [d getSamplePositions:NULL count:0];
	if (n == 0 || n > RGFX_PASS_MAX_SAMPLE_POSITIONS)
		return false;
	MTLSamplePosition positions[RGFX_PASS_MAX_SAMPLE_POSITIONS];
	[d getSamplePositions:positions count:n];
	out->count = static_cast<uint32_t>(n);
	for (NSUInteger i = 0; i < n; i++) {
		std::memcpy(&out->position_bits[i][0], &positions[i].x, sizeof(uint32_t));
		std::memcpy(&out->position_bits[i][1], &positions[i].y, sizeof(uint32_t));
	}
	return true;
}

/// Whether `device` takes the sample positions `p` of a pass. Metal's render pass validation fails
/// an assertion at a count the device makes no texture of ("Custom sample positions were specified,
/// but the device does not support the number of samples supplied": measured on the M3 Max, macOS
/// 27, at 8), and takes any count it makes, whatever the attachments' sample count (4 positions on
/// a 2-sample pass, 2 on a 4-sample or a 1-sample one). The bundle answers no encoder for the pass
/// it refuses, sending nothing, and logs the first.
bool rgfxTakesSamplePositions(id<MTLDevice> device, const RgfxRenderPassSamplePositions &p)
{
	if ([device supportsTextureSampleCount:p.count])
		return true;
	static std::atomic<bool> logged{false};
	if (!logged.exchange(true))
		rgfxLogLine(@"RGFX: a render pass of %u sample positions, a sample count the device does not "
		            @"make: answered no encoder",
		            p.count);
	return false;
}

/// The visibility result buffer of pass `d` (visibilityResultBuffer) and its type
/// (visibilityResultType, macOS 26), as the pass's record carries them, the buffer's write noted
/// on `enc` as an attachment's is (noteRenderPassWrites); false where the pass has none of ours,
/// so it carries none. A pass of type Accumulate adds each Counting result to the word at its
/// offset and ORs each Boolean one into it, as Metal's docs promise and the M3 Max under macOS
/// 27 does; the AMD Radeon Pro 5300M and the Intel UHD 630 under macOS 26.7.1 reset it
/// (measured).
bool fillVisibility(RgfxEncoder *enc, MTLRenderPassDescriptor *d, RgfxRenderPassVisibility *out)
{
	*out = {};
	id<MTLBuffer> buffer = d.visibilityResultBuffer;
	if (buffer == nil)
		return false;
	rgfxIOSurfaceNoteWrite(enc, buffer);
	out->buffer_obj_id = rgfxWrites(enc, buffer);
	if (out->buffer_obj_id == 0)
		return false;
	static const bool typed =
	    [MTLRenderPassDescriptor instancesRespondToSelector:@selector(visibilityResultType)];
	if (typed)
		out->result_type = static_cast<uint32_t>(d.visibilityResultType);
	return true;
}

/// The rasterization rate map of pass `d` (rasterizationRateMap), named on `enc` so the command
/// buffer keeps it until it completes; false where the pass has none of ours, so it carries none.
bool fillRateMap(RgfxEncoder *enc, MTLRenderPassDescriptor *d, RgfxRenderPassRateMap *out)
{
	*out = {};
	id<MTLRasterizationRateMap> map = d.rasterizationRateMap;
	if (map == nil)
		return false;
	out->map_obj_id = rgfxNamed(enc, map);
	return out->map_obj_id != 0;
}

/// The size of the target of pass `d`, which Metal's default viewport and scissor rectangle
/// cover: the smallest of its attachments (ours, RgfxTexture) at their levels, else its
/// renderTargetWidth and renderTargetHeight where it has none.
RgfxRenderTargetSize rgfxTargetSize(MTLRenderPassDescriptor *d)
{
	RgfxRenderTargetSize size = {UINT64_MAX, UINT64_MAX};
	auto meet = [&size](MTLRenderPassAttachmentDescriptor *a) {
		id t = a.texture;
		if (![t isKindOfClass:[RgfxTexture class]])
			return;
		RgfxTexture *texture = t;
		size.width = std::min<uint64_t>(size.width, std::max<NSUInteger>(1, texture.width >> a.level));
		size.height =
		    std::min<uint64_t>(size.height, std::max<NSUInteger>(1, texture.height >> a.level));
	};
	for (uint32_t i = 0; i < 8; i++)
		meet(d.colorAttachments[i]);
	meet(d.depthAttachment);
	meet(d.stencilAttachment);
	if (size.width == UINT64_MAX)
		size = {d.renderTargetWidth, d.renderTargetHeight};
	return size;
}

/// The record of pass `d`: its colour attachments (`colors`, as many as up to its last of ours),
/// its size, depth and stencil. Its supportColorAttachmentMapping (macOS 26) is not carried, so
/// each fragment output lands in the attachment of its index: the device answers no Apple family,
/// and a colour attachment map the encoder is given is logged and dropped
/// (setColorAttachmentMap:). With it and no map, the M3 Max under macOS 27 draws so too, where
/// the AMD Radeon Pro 5300M and the Intel UHD 630 under macOS 26.7.1 draw no colour at all
/// (measured), and Metal's docs say neither: the lane takes the M3's.
uint32_t fillRenderPass(MTLRenderPassDescriptor *d, RgfxRenderPassDesc *desc,
                        std::vector<RgfxRenderPassColorAttachment> *colors)
{
	*desc = {};

	uint32_t count = 0;
	for (uint32_t i = 0; i < 8; i++) {
		if (rgfxId(d.colorAttachments[i].texture) != 0) {
			count = i + 1;
		}
	}
	colors->resize(count);
	for (uint32_t i = 0; i < count; i++) {
		fillColor(&(*colors)[i], d.colorAttachments[i]);
	}

	uint32_t flags = 0;
	if (d.renderTargetWidth != 0 || d.renderTargetHeight != 0) {
		flags |= RGFX_PASS_FLAG_RT_SIZE;
		desc->render_target_width = static_cast<uint32_t>(d.renderTargetWidth);
		desc->render_target_height = static_cast<uint32_t>(d.renderTargetHeight);
	}
	if (d.renderTargetArrayLength != 0) {
		flags |= RGFX_PASS_FLAG_RT_ARRAY_LENGTH;
		desc->render_target_array_length = static_cast<uint32_t>(d.renderTargetArrayLength);
	}
	if (d.defaultRasterSampleCount != 0) {
		flags |= RGFX_PASS_FLAG_DEFAULT_RASTER_SAMPLE_COUNT;
		desc->default_raster_sample_count = static_cast<uint32_t>(d.defaultRasterSampleCount);
	}
	desc->flags = flags;

	MTLRenderPassDepthAttachmentDescriptor *dep = d.depthAttachment;
	if (rgfxId(dep.texture) != 0) {
		desc->depth.texture_obj_id = rgfxId(dep.texture);
		desc->depth.resolve_texture_obj_id = rgfxId(dep.resolveTexture);
		desc->depth.clear_depth_bits = f64bits(dep.clearDepth);
		desc->depth.load_action = static_cast<uint32_t>(dep.loadAction);
		desc->depth.store_action = static_cast<uint32_t>(dep.storeAction);
		desc->depth.store_action_options = static_cast<uint32_t>(dep.storeActionOptions);
		desc->depth.level = static_cast<uint32_t>(dep.level);
		desc->depth.slice = static_cast<uint32_t>(dep.slice);
		desc->depth.depth_plane = static_cast<uint32_t>(dep.depthPlane);
		desc->depth.resolve_level = static_cast<uint32_t>(dep.resolveLevel);
		desc->depth.resolve_slice = static_cast<uint32_t>(dep.resolveSlice);
		desc->depth.resolve_depth_plane = static_cast<uint32_t>(dep.resolveDepthPlane);
		desc->depth.depth_resolve_filter = static_cast<uint32_t>(dep.depthResolveFilter);
	}

	MTLRenderPassStencilAttachmentDescriptor *st = d.stencilAttachment;
	if (rgfxId(st.texture) != 0) {
		desc->stencil.texture_obj_id = rgfxId(st.texture);
		desc->stencil.resolve_texture_obj_id = rgfxId(st.resolveTexture);
		desc->stencil.load_action = static_cast<uint32_t>(st.loadAction);
		desc->stencil.store_action = static_cast<uint32_t>(st.storeAction);
		desc->stencil.store_action_options = static_cast<uint32_t>(st.storeActionOptions);
		desc->stencil.level = static_cast<uint32_t>(st.level);
		desc->stencil.slice = static_cast<uint32_t>(st.slice);
		desc->stencil.depth_plane = static_cast<uint32_t>(st.depthPlane);
		desc->stencil.resolve_level = static_cast<uint32_t>(st.resolveLevel);
		desc->stencil.resolve_slice = static_cast<uint32_t>(st.resolveSlice);
		desc->stencil.resolve_depth_plane = static_cast<uint32_t>(st.resolveDepthPlane);
		desc->stencil.stencil_resolve_filter = static_cast<uint32_t>(st.stencilResolveFilter);
		desc->stencil.clear_stencil = static_cast<uint32_t>(st.clearStencil);
	}

	return count;
}

} // namespace

// =============================================================================
// RgfxCommandQueue
// =============================================================================

@interface RgfxCmdBuffer ()
- (void)rgfxHoldSlot:(dispatch_semaphore_t)slots;
- (BOOL)rgfxTakeEnqueue;
- (BOOL)rgfxReadyToPost;
- (void)rgfxPost;
- (uint32_t)rgfxPresentWaits;
@end

constexpr NSUInteger kRgfxDefaultQosLevel = 2;
constexpr NSUInteger kRgfxDefaultGpuPriority = 1;
constexpr NSUInteger kRgfxDefaultBackgroundGpuPriority = 2;

@interface RgfxCommandQueue ()
- (std::shared_ptr<RgfxUploadPool>)rgfxUploadPool;
- (void)rgfxDeliver:(dispatch_block_t)record here:(BOOL)here;
- (BOOL)rgfxEnqueue:(RgfxCmdBuffer *)cb;
- (void)rgfxPostReady:(nullable RgfxCmdBuffer *)committing;
- (void)rgfxPresentScheduled;
- (void)rgfxNotePresents;
- (BOOL)rgfxPresents;
- (dispatch_group_t)rgfxCommittedGroup;
- (BOOL)isProfilingEnabled;
- (nullable NSArray *)rgfxResidencySets;
@end

#if RgfxMakesResidencySets
static void rgfxRaiseAtNilSet(BOOL adding)
{
	NSCountedSet *scratch = [NSCountedSet set];
	id none = nil;
	if (adding)
		[scratch addObject:none];
	else
		[scratch removeObject:none];
}
#endif

@implementation RgfxCommandQueue {
	NSUInteger _maxCount;
	dispatch_semaphore_t _slots;
	NSString *_queueLabel;
	dispatch_queue_t _submissionQueue;
	std::mutex _completionQueueLock;
	dispatch_queue_t _completionQueue;
	dispatch_queue_t _ownCompletionQueue;
	std::atomic<uint32_t> _deliveriesInFlight;
	NSUInteger _gpuPriority;
	unsigned short _gpuPriorityOffset;
	NSUInteger _backgroundGpuPriority;
	unsigned short _backgroundGpuPriorityOffset;
	std::shared_ptr<RgfxUploadPool> _uploadPool;
	uint64_t _traceId;
	std::mutex _orderLock;
	std::deque<RgfxCmdBuffer *> _order;
	bool _postingFront;
	uint64_t _presentsOwed;
	uint64_t _presentsSignalled;
	std::atomic<bool> _presents;
	std::recursive_mutex _postLock;
	NSUInteger _qosLevel;
	dispatch_queue_t _commitQueue;
	BOOL _commitSynchronously;
	BOOL _commitsWithQoS;
	BOOL _disableCrossQueueHazardTracking;
	BOOL _openGLQueue;
	int _backgroundTrackingPID;
	BOOL _executionEnabled;
	BOOL _skipRender;
	BOOL _profilingEnabled;
	BOOL _statEnabled;
	NSUInteger _statOptions;
	NSUInteger _statLocations;
	NSUInteger _numRequestedCounters;
	NSUInteger _numInternalSampleCounters;
	std::mutex _counterInfoLock;
	NSMutableDictionary *_counterInfo;
	dispatch_group_t _committedGroup;
	NSCountedSet *_residencySets;
	std::mutex _stateLock;
}

@synthesize slabs = _slabs;
@synthesize uploadsManaged = _uploadsManaged;

+ (instancetype)queueWithMaxCount:(NSUInteger)maxCount
                           device:(id<MTLDevice>)device
                       serializer:(RgfxSerializer *)serializer
{
	if (serializer == nullptr)
		return nil;
	RgfxCreated created = serializer->createQueue(0);
	if (!created.posted)
		return nil;
	RgfxCommandQueue *q = [[RgfxCommandQueue alloc] initWithObjId:created.obj_id
	                                                       device:device
	                                                   serializer:serializer];
	if (q != nil) {
		q->_traceId = RgfxNextTraceObjectId();
		q->_maxCount = maxCount != 0 ? maxCount : 64;
		q->_slots = dispatch_semaphore_create(static_cast<long>(q->_maxCount));
#if RgfxMakesResidencySets
		q->_residencySets = [NSCountedSet set];
#endif
		q->_ownCompletionQueue = dispatch_queue_create(
		    "com.Metal.CompletionQueueDispatch",
		    dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,
		                                            QOS_CLASS_USER_INTERACTIVE, 0));
		q->_qosLevel = kRgfxDefaultQosLevel;
		q->_gpuPriority = kRgfxDefaultGpuPriority;
		q->_backgroundGpuPriority = kRgfxDefaultBackgroundGpuPriority;
		q->_backgroundTrackingPID = getpid();
		q->_executionEnabled = YES;
		q->_committedGroup = dispatch_group_create();
	}
	return q;
}

- (void)dealloc
{
	if (_serializer != nullptr)
		_serializer->destroyQueue(_objId);
}

- (NSUInteger)maxCommandBufferCount
{
	return _maxCount;
}

// --- MTLCommandQueue ---------------------------------------------------------

- (nullable id<MTLCommandBuffer>)commandBuffer
{
	return [self rgfxCommandBufferRetained:YES];
}

- (nullable id<MTLCommandBuffer>)commandBufferWithUnretainedReferences
{
	return [self rgfxCommandBufferRetained:NO];
}

- (nullable id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)descriptor
{
	BOOL retained = descriptor == nil || descriptor.retainedReferences;
	RgfxCmdBuffer *cb = [self rgfxCommandBufferRetained:retained];
	if (descriptor != nil)
		[cb rgfxSetErrorOptions:descriptor.errorOptions];
	return cb;
}

- (std::shared_ptr<RgfxUploadPool>)rgfxUploadPool
{
	RgfxSerializer *serializer = [self serializer];
	id<MTLDevice> device = self.device;
	RgfxSlabs *slabs = self.slabs;
	const bool managed = self.uploadsManaged;
	std::lock_guard<std::mutex> hold(_stateLock);
	if (_uploadPool == nullptr)
		_uploadPool = std::make_shared<RgfxUploadPool>(serializer, device, slabs, managed);
	return _uploadPool;
}

- (BOOL)rgfxEnqueue:(RgfxCmdBuffer *)cb
{
	std::lock_guard<std::mutex> hold(_orderLock);
	if (![cb rgfxTakeEnqueue])
		return NO;
	_order.push_back(cb);
	return YES;
}

- (void)rgfxPostReady:(RgfxCmdBuffer *)committing
{
	(void)committing;
	RgfxCommandQueue *keep = self;
	std::lock_guard<std::recursive_mutex> posting(keep->_postLock);
	for (;;) {
		RgfxCmdBuffer *next = nil;
		{
			std::lock_guard<std::mutex> hold(_orderLock);
			if (_postingFront || _order.empty() || ![_order.front() rgfxReadyToPost])
				return;
			if (_presentsOwed > _presentsSignalled)
				return;
			next = _order.front();
			_postingFront = true;
		}
		[next rgfxPost];
		{
			std::lock_guard<std::mutex> hold(_orderLock);
			_order.pop_front();
			_postingFront = false;
			_presentsOwed += [next rgfxPresentWaits];
		}
	}
}

- (void)rgfxPresentScheduled
{
	{
		std::lock_guard<std::mutex> hold(_orderLock);
		_presentsSignalled++;
		if (_presentsOwed > _presentsSignalled || _order.empty())
			return;
	}
	RgfxCommandQueue *queue = self;
	dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
		[queue rgfxPostReady:nil];
	});
}

- (void)rgfxNotePresents
{
	_presents.store(true, std::memory_order_release);
}

- (BOOL)rgfxPresents
{
	return _presents.load(std::memory_order_acquire);
}

- (RgfxCmdBuffer *)rgfxCommandBufferRetained:(BOOL)retained
{
	const bool slotted = [self serializer] != nullptr && _slots != nil;
	if (slotted)
		dispatch_semaphore_wait(_slots, DISPATCH_TIME_FOREVER);
	RgfxCmdBuffer *cb = [RgfxCmdBuffer commandBufferForQueue:self
	                                                retained:retained
	                                                  device:self.device
	                                              serializer:[self serializer]];
	if (slotted) {
		if (cb != nil)
			[cb rgfxHoldSlot:_slots];
		else
			dispatch_semaphore_signal(_slots);
	}
	return cb;
}

- (uint64_t)globalTraceObjectID
{
	return _traceId;
}

- (NSString *)label
{
	return _queueLabel;
}
- (void)setLabel:(NSString *)label
{
	_queueLabel = [label copy];
}

- (void)insertDebugCaptureBoundary
{
}

// --- RESIDENCY SETS ---------------------------------------------------------------------------
// The arm64 device's queue holds the sets it is given, each as many times as it was added, and
// lets one go once it is removed as many times, as Metal's queue counts them in an NSCountedSet
// (measured: the M3 Max, macOS 27.0.1, tools/oracle/oracle_residency's queue, retain and hold
// cases): the device keeps every allocation resident, so holding them is all a queue does, but
// that each buffer committed to it names the IOSurfaces they hold (rgfxNoteResidentSurfaces). The
// M3's queue lets a set go a moment after its last removal, on a thread of its own (held right
// after it, gone 100 ms later, with no buffer made); this one lets it go at that removal, as no
// correct use can depend on what a moment decides. A nil set
// raises the counted set's NSInvalidArgumentException, as Metal's queue does; a set never added
// is removed with nothing done. The x86 device makes no set (RgfxMakesResidencySets), and its
// queue logs one it is given.

- (void)addResidencySet:(id<MTLResidencySet>)residencySet
{
#if RgfxMakesResidencySets
	if (residencySet == nil) {
		rgfxRaiseAtNilSet(YES);
		return;
	}
	std::lock_guard<std::mutex> hold(_stateLock);
	[_residencySets addObject:residencySet];
#else
	if (residencySet != nil)
		RGFX_UNSUPPORTED("residency sets");
#endif
}
- (void)addResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count
{
#if RgfxMakesResidencySets
	NSUInteger i = 0;
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		for (; i < count && residencySets[i] != nil; i++)
			[_residencySets addObject:residencySets[i]];
	}
	if (i < count)
		rgfxRaiseAtNilSet(YES); // the sets before the nil one are added, as before it
#else
	if (count != 0)
		RGFX_UNSUPPORTED("residency sets");
#endif
}
- (void)removeResidencySet:(id<MTLResidencySet>)residencySet
{
#if RgfxMakesResidencySets
	if (residencySet == nil) {
		rgfxRaiseAtNilSet(NO);
		return;
	}
	// Kept past the lock: a set the queue held last goes after it.
	NS_VALID_UNTIL_END_OF_SCOPE id<MTLResidencySet> kept = residencySet;
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		[_residencySets removeObject:residencySet];
	}
#else
	if (residencySet != nil)
		RGFX_UNSUPPORTED("residency sets");
#endif
}
- (void)removeResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                      count:(NSUInteger)count
{
#if RgfxMakesResidencySets
	// Kept past the lock: the sets the queue held last go after it.
	std::vector<id> kept(residencySets, residencySets + count);
	NSUInteger i = 0;
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		for (; i < count && residencySets[i] != nil; i++)
			[_residencySets removeObject:residencySets[i]];
	}
	if (i < count)
		rgfxRaiseAtNilSet(NO); // the sets before the nil one are removed, as before it
#else
	if (count != 0)
		RGFX_UNSUPPORTED("residency sets");
#endif
}

- (NSArray *)rgfxResidencySets
{
#if RgfxMakesResidencySets
	std::lock_guard<std::mutex> hold(_stateLock);
	return _residencySets.count != 0 ? _residencySets.allObjects : nil;
#else
	return nil;
#endif
}

// --- dispatch queues and priority (MTLCommandQueue SPI WindowServer sets) -----------
// WindowServer hands its queues the dispatch queues Metal is to run submission and
// completion work on, and a GPU priority. The completion queue is where the queue's command
// buffers' scheduled and completed handlers run from then on, as Metal runs them there (measured
// on the M3 Max, an AMD 5300M and an Intel 630). Our queue submits on the caller's thread, and
// the host schedules every queue alike, so the submission queue and the priorities are kept and
// answered back, and change nothing the queue does.

- (void)setSubmissionQueue:(dispatch_queue_t)queue
{
	_submissionQueue = queue;
}

- (dispatch_queue_t)submissionQueue
{
	return _submissionQueue;
}

- (void)setCompletionQueue:(dispatch_queue_t)queue
{
	std::lock_guard<std::mutex> hold(_completionQueueLock);
	_completionQueue = queue;
}

- (dispatch_queue_t)completionQueue
{
	std::lock_guard<std::mutex> hold(_completionQueueLock);
	return _completionQueue;
}

// Runs one of its command buffers' records (the buffer's scheduling or completion, with its
// handlers) behind every record handed over before it, on the queue's completion queue: the one
// setCompletionQueue: gave, else its own serial queue. Where `here` and nothing waits on a
// dispatch queue, it runs at once on this thread instead: where no completion thread drives the
// ring, so the thread that took it off delivers, and for a buffer that runs nothing of the app's
// and writes nothing back (_deliversWhereSeen), whose waiters the thread that saw its completion
// then wakes itself, as Metal's does for a buffer with no completed handler (measured on the M3
// Max: the wait returned 3 to 10 us after the status read Completed), one wake where the queue's
// would be two; and for the scheduling of a buffer with no scheduled handler
// (_schedulesWhereSeen), which runs nothing of the app's either, so a buffer with only a completed
// handler pays the queue's wake for its completion alone.
- (void)rgfxDeliver:(dispatch_block_t)record here:(BOOL)here
{
	if (here && _deliveriesInFlight.load(std::memory_order_acquire) == 0) {
		record();
		return;
	}
	dispatch_queue_t target = nil;
	{
		std::lock_guard<std::mutex> hold(_completionQueueLock);
		target = _completionQueue != nil ? _completionQueue : _ownCompletionQueue;
	}
	_deliveriesInFlight.fetch_add(1, std::memory_order_acq_rel);
	RgfxCommandQueue *queue = self; // kept until the record has run
	dispatch_async(target, ^{
		record();
		queue->_deliveriesInFlight.fetch_sub(1, std::memory_order_acq_rel);
	});
}

// The runtime's setter answers whether the priority was taken (`c24@0:8Q16`): it always is.
- (BOOL)setGPUPriority:(NSUInteger)priority
{
	_gpuPriority = priority;
	return YES;
}

- (NSUInteger)GPUPriority
{
	return _gpuPriority;
}

// RenderBox reads the priority back as it sets up its queue (`Q16@0:8`), and the background
// priority with it; the rest of the family is the runtime's too (MTLCommandQueueSPI). A new queue
// reads 1 and 2 (kRgfxDefaultGpuPriority), and a GPU priority set reads back, with no offset, as
// on the AMD 5300M and the Intel 630 (measured, macOS 26.7.1, dgpu-oracle.md Q50). A background
// priority set reads back here too; Q50 set only 2, a new queue's own.
- (NSUInteger)getGPUPriority
{
	return _gpuPriority;
}

- (BOOL)setGPUPriority:(NSUInteger)priority offset:(unsigned short)offset
{
	_gpuPriority = priority;
	_gpuPriorityOffset = offset;
	return YES;
}

- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority
{
	_backgroundGpuPriority = priority;
	return YES;
}

- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority offset:(unsigned short)offset
{
	_backgroundGpuPriority = priority;
	_backgroundGpuPriorityOffset = offset;
	return YES;
}

- (NSUInteger)getBackgroundGPUPriority
{
	return _backgroundGpuPriority;
}

// --- what Core Image sends a queue beyond MTLCommandQueue (RgfxInterop.h) -------------
// Each as Metal's queue answers it, measured on the M3 Max (macOS 27).

// Metal's never called the handler after a command buffer completed; nor does this.
- (void)addPerfSampleHandler:(void (^)(id))handler
{
	(void)handler;
}

// -1 for every list tried (nil, empty, one counter).
- (int)requestCounters:(NSArray *)counters withIndex:(NSUInteger)index
{
	(void)counters;
	(void)index;
	return -1;
}

// Statistics: Metal keeps the settings, which its getters answer back (MTLCommandQueueSPI,
// below); on is logged here, as its statistics, whatever they are, are not gathered.
- (void)setStatEnabled:(BOOL)enabled
{
	if (enabled)
		RGFX_UNSUPPORTED("command statistics");
	_statEnabled = enabled;
}
- (void)setStatLocations:(NSUInteger)locations
{
	_statLocations = locations;
}
- (void)setStatOptions:(NSUInteger)options
{
	_statOptions = options;
}

// --- MTLCommandQueueSPI ----------------------------------------------------------------------
// The members of Metal's command-queue SPI that the AMD 5300M's and the Intel 630's queues both
// answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m),
// answered as Metal's base queue, _MTLCommandQueue, answers them (read from code, macOS 27.0.1);
// the getters of a fresh queue answer what those two GPUs' queues answer (measured:
// oracle_spi_members answers).

// What the descriptor the queue was made with names, as Metal's base queue takes it at its start:
// its quality of service, commit and completion queues, and switches. A guest's descriptor that
// lacks one of them leaves the queue's default.
- (void)rgfxTakeDescriptor:(MTLCommandQueueDescriptor *)descriptor
{
	id<RgfxMetalQueueDescriptorInternals> spi = (id<RgfxMetalQueueDescriptorInternals>)descriptor;
	if ([spi respondsToSelector:@selector(qosLevel)])
		_qosLevel = [spi qosLevel];
	if ([spi respondsToSelector:@selector(commitQueue)])
		_commitQueue = [spi commitQueue];
	if ([spi respondsToSelector:@selector(commitSynchronously)])
		_commitSynchronously = [spi commitSynchronously];
	if ([spi respondsToSelector:@selector(commitsWithQoS)])
		_commitsWithQoS = [spi commitsWithQoS];
	if ([spi respondsToSelector:@selector(disableCrossQueueHazardTracking)])
		_disableCrossQueueHazardTracking = [spi disableCrossQueueHazardTracking];
	if ([spi respondsToSelector:@selector(isOpenGLQueue)])
		_openGLQueue = [spi isOpenGLQueue];
	if ([spi respondsToSelector:@selector(completionQueue)]) {
		dispatch_queue_t completion = [spi completionQueue];
		if (completion != nil)
			[self setCompletionQueue:completion];
	}
}

- (NSUInteger)qosLevel
{
	return _qosLevel;
}

// The queue the descriptor named for Metal's commits, nil where none: the device's buffers post
// on the thread that commits them, which the guest's results do not see.
- (dispatch_queue_t)commitQueue
{
	return _commitQueue;
}

- (BOOL)commitSynchronously
{
	return _commitSynchronously;
}

- (BOOL)commitsWithQoS
{
	return _commitsWithQoS;
}

// Whether the descriptor asked for no tracking of hazards between queues: the device orders its
// queues' buffers by their commits either way (RgfxCommitOrder.hpp), which Metal's tracking does
// at most.
- (BOOL)disableCrossQueueHazardTracking
{
	return _disableCrossQueueHazardTracking;
}

- (BOOL)isOpenGLQueue
{
	return _openGLQueue;
}

- (int)backgroundTrackingPID
{
	return _backgroundTrackingPID;
}

- (void)setBackgroundTrackingPID:(int)pid
{
	_backgroundTrackingPID = pid;
}

- (BOOL)executionEnabled
{
	return _executionEnabled;
}

// Metal's queue completes the buffers committed while execution is off without running them;
// the device runs them.
- (void)setExecutionEnabled:(BOOL)enabled
{
	if (!enabled)
		RGFX_UNSUPPORTED("completing a queue's command buffers without running them");
	_executionEnabled = enabled;
}

- (BOOL)skipRender
{
	return _skipRender;
}

// Metal's buffers take the switch from their queue as they are made; the device's render
// passes run.
- (void)setSkipRender:(BOOL)skip
{
	if (skip)
		RGFX_UNSUPPORTED("skipping a queue's render work (setSkipRender:)");
	_skipRender = skip;
}

- (BOOL)isProfilingEnabled
{
	return _profilingEnabled;
}

// Its command buffers made from now on profile (RgfxCmdBuffer's profilingResults), as Metal's
// take the switch from their queue as they are made.
- (void)setProfilingEnabled:(BOOL)enabled
{
	_profilingEnabled = enabled;
}

- (BOOL)isStatEnabled
{
	return _statEnabled;
}

- (NSUInteger)StatOptions
{
	return _statOptions;
}

- (NSUInteger)getStatOptions
{
	return _statOptions;
}

- (NSUInteger)StatLocations
{
	return _statLocations;
}

- (NSUInteger)getStatLocations
{
	return _statLocations;
}

- (NSUInteger)numRequestedCounters
{
	return _numRequestedCounters;
}

- (void)setNumRequestedCounters:(NSUInteger)count
{
	_numRequestedCounters = count;
}

- (NSUInteger)numInternalSampleCounters
{
	return _numInternalSampleCounters;
}

- (void)setNumInternalSampleCounters:(NSUInteger)count
{
	_numInternalSampleCounters = count;
}

- (NSMutableDictionary *)counterInfo
{
	std::lock_guard<std::mutex> hold(_counterInfoLock);
	return _counterInfo;
}

- (void)setCounterInfo:(NSMutableDictionary *)info
{
	std::lock_guard<std::mutex> hold(_counterInfoLock);
	_counterInfo = info;
}

// The counters the queue's statistics can gather: the device gathers none (setStatEnabled: YES
// is unsupported) and samples none, where the AMD 5300M's and the Intel 630's queues list their
// GPUs' own (measured).
- (NSArray *)availableCounters
{
	return @[];
}

// The counters requested, none where none were: nil, as both GPUs' queues answer (measured).
- (NSArray *)getRequestedCounters
{
	return nil;
}

// -1, as requestCounters:withIndex: answers for every list tried (measured: M3 Max, macOS 27):
// the device samples no counters.
- (int)requestCounters:(NSArray *)counters
{
	(void)counters;
	return -1;
}

// The list in a list of its own, as Metal's base queue answers.
- (NSArray *)subdivideCounterList:(NSArray *)list
{
	NSMutableArray *lists = [[NSMutableArray alloc] init];
	[lists addObject:list];
	return lists;
}

// Metal's base queue delivers its notifications as they come, and does nothing here; so does
// this queue (rgfxDeliver:here:).
- (void)dispatchAvailableCompletionNotifications
{
}

// Returns once every command buffer committed to the queue before the call has completed and
// run its completed handlers, as Metal's waits on its buffers' group.
- (void)finish
{
	dispatch_group_wait(_committedGroup, DISPATCH_TIME_FOREVER);
}

- (dispatch_group_t)rgfxCommittedGroup
{
	return _committedGroup;
}

@end

// =============================================================================
// RgfxCmdBuffer
// =============================================================================

@interface RgfxCmdBuffer ()
- (void)rgfxOnCompletedStatus:(uint32_t)status
                    errorCode:(uint64_t)errorCode
                     gpuStart:(uint64_t)gpuStartNs
                       gpuEnd:(uint64_t)gpuEndNs;
- (void)rgfxDeliverCompletionStatus:(uint32_t)status errorCode:(uint64_t)errorCode;
- (void)rgfxNotifyCompletion;
- (void)rgfxGiveSubmissionMemoryBack;
- (void)rgfxReachScheduled;
- (void)rgfxReachScheduledNotifyWaiters:(BOOL)notifyWaiters;
- (void)rgfxReachSubmitted;
- (const std::shared_ptr<RgfxUploadArena> &)rgfxEnsureUploads;
@end

@interface RgfxRenderCommandEncoder ()
- (void)rgfxNoteDrawWrites __attribute__((objc_direct));
- (void)rgfxRefreshWritableSurface __attribute__((objc_direct));
- (void)rgfxSetCommandBuffer:(id<MTLCommandBuffer>)commandBuffer;
- (void)rgfxSetUploads:(std::shared_ptr<RgfxUploadArena>)uploads;
- (void)rgfxSetTileWidth:(NSUInteger)width height:(NSUInteger)height;
- (void)rgfxAdoptSegment:(std::unique_ptr<RgfxEncoder>)segment;
- (RgfxEncoder *)rgfxSegment;
@end
@interface RgfxComputeCommandEncoder ()
- (void)rgfxSetCommandBuffer:(id<MTLCommandBuffer>)commandBuffer;
- (void)rgfxSetDispatchType:(MTLDispatchType)dispatchType;
@end
@interface RgfxBlitCommandEncoder ()
- (void)rgfxSetCommandBuffer:(id<MTLCommandBuffer>)commandBuffer;
@end
@interface RgfxParallelRenderCommandEncoder ()
- (void)rgfxSetCommandBuffer:(id<MTLCommandBuffer>)commandBuffer;
- (void)rgfxSetUploads:(std::shared_ptr<RgfxUploadArena>)uploads;
- (void)rgfxSetTileWidth:(NSUInteger)width height:(NSUInteger)height;
- (void)rgfxSetPass:(MTLRenderPassDescriptor *)pass;
@end

namespace {

#if defined(__arm64__)
struct RgfxScheduledSignal {
	RgfxSharedEvent *event;
	uint64_t value;
	size_t waitsBefore;
};
#endif

std::atomic<uint64_t> gNextCbTraceId{1};

} // namespace

enum RgfxStage : unsigned {
	kRgfxStageCreation,
	kRgfxStageEnqueue,
	kRgfxStageCommit,
	kRgfxStageSubmitToKernel,
	kRgfxStageKernelScheduled,
	kRgfxStageSubmitToHW,
	kRgfxStageCompletionInterrupt,
	kRgfxStageKernelComplete,
	kRgfxStageCompletionHandlerEnqueue,
	kRgfxStageCompletionHandlerExecution,
	kRgfxStageCount,
};

@implementation RgfxCmdBuffer {
	RgfxCommandQueue *_queue;
	RgfxEncoder *_encoder;
	BOOL _retained;
	BOOL _committed;
	BOOL _waitsSubmitted;
	BOOL _enqueued;
	std::atomic<bool> _readyToPost;
	std::atomic<bool> _posted;
	std::atomic<bool> _hostDoneClaimed;
	std::atomic<uint32_t> _presentWaits;
	std::atomic<MTLCommandBufferStatus> _status;
	NSString *_cbLabel;
	NSMutableDictionary *_userDictionary;
	NSCountedSet *_residencySets;
	std::mutex _stateLock;
	uint64_t _protectionOptions;
	MTLCommandBufferErrorOption _errorOptions;
	std::atomic<CFTimeInterval> _kernelStart;
	std::atomic<CFTimeInterval> _kernelEnd;
	std::atomic<CFTimeInterval> _gpuStart;
	std::atomic<CFTimeInterval> _gpuEnd;
	NSError *_cbError;
	std::mutex _handlersLock;
	NSMutableArray *_completedHandlers;
	NSMutableArray *_scheduledHandlers;
	std::mutex _waitLock;
	std::condition_variable _waitCv;
	std::atomic<uint32_t> _waiters;
	std::atomic<bool> _hasFlightGate;
	std::atomic<bool> _doneNotified;
	std::atomic<bool> _left;
	dispatch_group_t _queueCommitted;
	uint64_t _flightSerial;
	std::atomic<bool> _flightLeft;
	std::atomic<bool> _submittedReached;
	std::atomic<bool> _scheduledReached;
	std::atomic<bool> _scheduledRan;
	std::atomic<bool> _scheduledWanted;
	dispatch_semaphore_t _slots;
	std::atomic<bool> _slotHeld;
	RgfxKept _kept;
#if defined(__arm64__)
	std::vector<std::pair<id, uint64_t>> _eventWaits;
	std::vector<std::pair<RgfxEvent *, uint64_t>> _plainSignals;
	std::vector<RgfxScheduledSignal> _scheduledSignals;
	size_t _scheduledSignalsSet;
	bool _invalidInput;
#endif
	bool _deliversWhereSeen;
	bool _schedulesWhereSeen;
	std::shared_ptr<RgfxUploadArena> _uploads;
	bool _uploadsFailed;
	uint64_t _traceId;
	id _privateData;
	NSUInteger _privateDataOffset;
	__unsafe_unretained id _privateLoggingBuffer;
	std::atomic<bool> _profilingEnabled;
	BOOL _sharedIndirectionTable;
	id _logs;
	NSMutableArray *_scheduledWaiters;
	NSMutableArray *_completedWaiters;
	bool _scheduledWaitersDone;
	bool _completedWaitersDone;
	std::atomic<uint64_t> _stageTimes[kRgfxStageCount];
}

+ (instancetype)commandBufferForQueue:(RgfxCommandQueue *)queue
                             retained:(BOOL)retained
                               device:(id<MTLDevice>)device
                           serializer:(RgfxSerializer *)serializer
{
	const uint64_t cbObjId = gNextCbTraceId.fetch_add(1, std::memory_order_relaxed);
	RgfxCmdBuffer *cb = [[RgfxCmdBuffer alloc] initWithObjId:cbObjId
	                                                  device:device
	                                              serializer:serializer];
	if (cb != nil) {
		cb->_traceId = RgfxNextTraceObjectId();
		cb->_queue = queue;
		cb->_retained = retained;
		cb->_status.store(MTLCommandBufferStatusNotEnqueued);
		cb->_stageTimes[kRgfxStageCreation].store(mach_absolute_time());
		cb->_profilingEnabled.store([queue isProfilingEnabled]);
		cb->_encoder = new RgfxEncoder(serializer != nullptr ? serializer->m2vDevice() : nullptr,
		                               queue.rgfxObjId);
		if (retained)
			cb->_encoder->setKeeper(&rgfxKeep, &rgfxKeepLocked, &cb->_kept);
		else
			cb->_encoder->setUsageTracker(&cb->_kept);
	}
	return cb;
}

- (const std::shared_ptr<RgfxUploadArena> &)rgfxEnsureUploads
{
	if (_uploads == nullptr)
		_uploads = std::make_shared<RgfxUploadArena>([_queue rgfxUploadPool]);
	return _uploads;
}

- (void)dealloc
{
	if (_queueCommitted != nil && !_left.exchange(true)) {
		dispatch_group_leave(_queueCommitted);
	}
	_kept.land();
	[self rgfxGiveSlotBack];
	[self rgfxLeaveFlight];
	delete _encoder;
}

// Out of the process's command buffers in flight, once: the destroys' give-backs that waited
// for it and no buffer still in flight go back (RgfxRetireGate).
- (void)rgfxLeaveFlight
{
	RgfxSerializer *serializer = [self serializer];
	if (_flightSerial != 0 && serializer != nullptr && !_flightLeft.exchange(true))
		serializer->commandBufferDone(_flightSerial);
}

- (void)rgfxHoldSlot:(dispatch_semaphore_t)slots
{
	_slots = slots;
	_slotHeld.store(true);
}

- (void)rgfxGiveSlotBack
{
	if (_slots != nil && _slotHeld.exchange(false))
		dispatch_semaphore_signal(_slots);
}

// --- vending the encoders ----------------------------------------------------

// An encoder made while one of this buffer is open ends the process with the M3 Max's words, as
// the M3 Max and the Intel 630 end it (measured: oracle_cmdbuf open_newblit_blit and
// open_newcompute_render), on every guest. The AMD 5300M makes the second encoder, where a compute
// encoder made in a render encoder fails the buffer (MTLCommandBufferErrorDomain 9); no guest is
// given that (docs/graphics-kext/dgpu-oracle.md, Q53). The words name the call made.
- (void)rgfxEndAtSecondEncoder:(const char *)maker
{
	if (_encoder == nullptr || !_encoder->encoderOpen())
		return;
	NSString *where = [NSString stringWithFormat:@"-[AGXG15XFamilyCommandBuffer %s]", maker];
	RgfxMetalAssertionFailed(where.UTF8String,
	                         @"A command encoder is already encoding to this command buffer");
}

- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor
{
	[self rgfxEndAtSecondEncoder:"renderCommandEncoderWithDescriptor:"];
	RgfxRenderPassDesc desc = {};
	std::vector<RgfxRenderPassColorAttachment> colors;
	uint32_t count = fillRenderPass(renderPassDescriptor, &desc, &colors);
	RgfxRenderPassSamplePositions positions;
	const bool programmed = fillSamplePositions(renderPassDescriptor, &positions);
	if (programmed && !rgfxTakesSamplePositions(self.device, positions))
		return nil;
	noteRenderPassWrites(_encoder, renderPassDescriptor);
	RgfxRenderPassVisibility visibility;
	const bool visible = fillVisibility(_encoder, renderPassDescriptor, &visibility);
	RgfxRenderPassRateMap rateMap;
	const bool mapped = fillRateMap(_encoder, renderPassDescriptor, &rateMap);
	_encoder->beginRenderPass(desc, colors.empty() ? nullptr : colors.data(), count,
	                          programmed ? &positions : nullptr, visible ? &visibility : nullptr,
	                          mapped ? &rateMap : nullptr);
	RgfxRenderCommandEncoder *enc = [[RgfxRenderCommandEncoder alloc] initWithEncoder:_encoder
	                                                                          emitEnd:YES
	                                                                           device:self.device];
	[enc rgfxSetCommandBuffer:self];
	[enc rgfxSetTileWidth:renderPassDescriptor.tileWidth height:renderPassDescriptor.tileHeight];
	return enc;
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoder
{
	[self rgfxEndAtSecondEncoder:"computeCommandEncoder"];
	_encoder->beginComputePass();
	RgfxComputeCommandEncoder *enc = [[RgfxComputeCommandEncoder alloc] initWithEncoder:_encoder
	                                                                             device:self.device];
	[enc rgfxSetCommandBuffer:self];
	return enc;
}

- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:
    (MTLComputePassDescriptor *)computePassDescriptor
{
	return [self computeCommandEncoderWithDispatchType:computePassDescriptor.dispatchType];
}

// The pass carries the dispatch type, which the encoder answers (dispatchType).
- (nullable id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:
    (MTLDispatchType)dispatchType
{
	[self rgfxEndAtSecondEncoder:"computeCommandEncoderWithDispatchType:"];
	_encoder->beginComputePass(static_cast<uint32_t>(dispatchType));
	RgfxComputeCommandEncoder *enc = [[RgfxComputeCommandEncoder alloc] initWithEncoder:_encoder
	                                                                             device:self.device];
	[enc rgfxSetCommandBuffer:self];
	[enc rgfxSetDispatchType:dispatchType];
	return enc;
}

- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoder
{
	[self rgfxEndAtSecondEncoder:"blitCommandEncoder"];
	_encoder->beginBlitPass();
	RgfxBlitCommandEncoder *enc = [[RgfxBlitCommandEncoder alloc] initWithEncoder:_encoder
	                                                                       device:self.device];
	[enc rgfxSetCommandBuffer:self];
	return enc;
}

- (nullable id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:
    (MTLBlitPassDescriptor *)blitPassDescriptor
{
	// The blit pass descriptor carries only sample-buffer attachments (diagnostics);
	// the op stream's blit pass has no body.
	return [self blitCommandEncoder];
}

- (nullable id<MTLParallelRenderCommandEncoder>)parallelRenderCommandEncoderWithDescriptor:
    (MTLRenderPassDescriptor *)renderPassDescriptor
{
	[self rgfxEndAtSecondEncoder:"parallelRenderCommandEncoderWithDescriptor:"];
	RgfxRenderPassDesc desc = {};
	std::vector<RgfxRenderPassColorAttachment> colors;
	uint32_t count = fillRenderPass(renderPassDescriptor, &desc, &colors);
	RgfxRenderPassSamplePositions positions;
	const bool programmed = fillSamplePositions(renderPassDescriptor, &positions);
	if (programmed && !rgfxTakesSamplePositions(self.device, positions))
		return nil;
	noteRenderPassWrites(_encoder, renderPassDescriptor);
	RgfxRenderPassVisibility visibility;
	const bool visible = fillVisibility(_encoder, renderPassDescriptor, &visibility);
	RgfxRenderPassRateMap rateMap;
	const bool mapped = fillRateMap(_encoder, renderPassDescriptor, &rateMap);
	_encoder->beginRenderPass(desc, colors.empty() ? nullptr : colors.data(), count,
	                          programmed ? &positions : nullptr, visible ? &visibility : nullptr,
	                          mapped ? &rateMap : nullptr);
	RgfxParallelRenderCommandEncoder *enc =
	    [[RgfxParallelRenderCommandEncoder alloc] initWithEncoder:_encoder device:self.device];
	[enc rgfxSetCommandBuffer:self];
	[enc rgfxSetUploads:[self rgfxEnsureUploads]];
	[enc rgfxSetTileWidth:renderPassDescriptor.tileWidth height:renderPassDescriptor.tileHeight];
	[enc rgfxSetPass:renderPassDescriptor];
	return enc;
}

// --- submission --------------------------------------------------------------

// Its place in its queue's order, which it runs in (ENQUEUE ORDER, above), once: a second
// enqueue, or one after the commit (which enqueues), ends the process with Metal's words, as
// Metal does on the M3 Max, an AMD 5300M and an Intel 630 (measured).
- (void)enqueue
{
	if (![_queue rgfxEnqueue:self])
		RgfxMetalAssertionFailed("-[_MTLCommandBuffer enqueue]",
		                         @"enqueue an already enqueued command buffer");
}

- (BOOL)rgfxTakeEnqueue
{
	if (_enqueued)
		return NO;
	_enqueued = YES;
	MTLCommandBufferStatus expected = MTLCommandBufferStatusNotEnqueued;
	_status.compare_exchange_strong(expected, MTLCommandBufferStatusEnqueued);
	[self rgfxNoteStage:kRgfxStageEnqueue];
	return YES;
}

- (BOOL)rgfxReadyToPost
{
	return _readyToPost.load(std::memory_order_acquire);
}

- (uint32_t)rgfxPresentWaits
{
	return _presentWaits.load(std::memory_order_acquire);
}

- (void)commitAndHold
{
	[self commit];
}

- (void)commit
{
	std::atomic_thread_fence(std::memory_order_acquire);
	{
		std::lock_guard<std::mutex> hold(_handlersLock);
		if (_committed)
			RgfxMetalAssertionFailed("-[IOGPUMetalCommandBuffer validate]",
			                         @"commit an already committed command buffer");
		if (_encoder != nullptr && _encoder->encoderOpen())
			RgfxMetalAssertionFailed(rgfxAppleGPU(self.device)
			                             ? "-[IOGPUMetalCommandBuffer validate]"
			                             : "-[MTLIOAccelCommandBuffer validate]",
			                         @"commit command buffer with uncommitted encoder");
		_committed = YES;
		_deliversWhereSeen = _completedHandlers.count == 0 && _scheduledHandlers.count == 0;
		_schedulesWhereSeen = _scheduledHandlers.count == 0;
	}
	[_queue rgfxEnqueue:self];
	_kernelStart.store(rgfxHostTime());
	[self rgfxNoteStage:kRgfxStageCommit];
#if RgfxMakesResidencySets
	[self rgfxNoteResidentSurfaces];
#endif
	if (_uploads != nullptr)
		_uploads->tellWritten();
	_status.store(MTLCommandBufferStatusCommitted);

	RgfxCommandQueue *queue = _queue;
	RgfxSerializer *serializer = [self serializer];
	if (serializer != nullptr) {
		_flightSerial = serializer->commandBufferCommitted();
		_queueCommitted = [queue rgfxCommittedGroup];
		dispatch_group_enter(_queueCommitted);
		_hasFlightGate.store(true, std::memory_order_release);
	}
	_readyToPost.store(true, std::memory_order_release);
	[queue rgfxPostReady:self];
}

- (void)rgfxPost
{
	_readyToPost.store(false, std::memory_order_relaxed);
	[self rgfxNoteStage:kRgfxStageSubmitToKernel];
	RgfxCommandQueue *queue = _queue;
	RgfxSerializer *serializer = [self serializer];
	const M2vApi *api = rgfxM2vApi();
	M2vCmdBuf *m2vCb = _encoder != nullptr ? _encoder->cmdBuf() : nullptr;

#if defined(__arm64__)
	[self rgfxSetScheduledSignalsAtPost];
#endif

	uint64_t schedCookie = 0;
	uint64_t compCookie = 0;
	if (serializer != nullptr && api != nullptr && m2vCb != nullptr) {
		RgfxCmdBuffer *strongSelf = self;
		const bool schedulesWhereSeen = _schedulesWhereSeen;
		const bool needSchedCookie =
		    !schedulesWhereSeen || _scheduledWanted.load(std::memory_order_acquire);
		if (needSchedCookie) {
			schedCookie = serializer->registerCallback(
			    [strongSelf, queue, schedulesWhereSeen](const M2vCallbackEvent &) {
				    [strongSelf rgfxReachSubmitted];
				    [queue rgfxDeliver:^{
					    @autoreleasepool {
						    [strongSelf rgfxReachScheduled];
					    }
				    }
				                  here:schedulesWhereSeen];
			    });
			api->cmdbuf_add_scheduled_cookie(m2vCb, schedCookie);
		}
		compCookie = serializer->registerCallback([strongSelf](const M2vCallbackEvent &ev) {
			[strongSelf rgfxOnCompletedStatus:ev.status
			                        errorCode:ev.value
			                         gpuStart:ev.gpu_start_ns
			                           gpuEnd:ev.gpu_end_ns];
		});
		api->cmdbuf_add_completed_cookie(m2vCb, compCookie);
	}

	[self rgfxReachSubmitted];
	const bool posted =
	    serializer != nullptr && api != nullptr && m2vCb != nullptr && api->cmdbuf_commit(m2vCb) != 0;
	CFTimeInterval unset = 0;
	_kernelEnd.compare_exchange_strong(unset, rgfxHostTime());

	if (posted) {
		_posted.store(true, std::memory_order_seq_cst);
		if (__builtin_expect(_waiters.load(std::memory_order_seq_cst) != 0, 0)) {
			std::lock_guard<std::mutex> hold(_waitLock);
			_waitCv.notify_all();
		}
		return;
	}

	if (serializer != nullptr) {
		if (schedCookie != 0)
			serializer->cancelCallback(schedCookie);
		if (compCookie != 0)
			serializer->cancelCallback(compCookie);
		[self rgfxOnCompletedStatus:MTLCommandBufferStatusError
		                  errorCode:MTLCommandBufferErrorInternal
		                   gpuStart:0
		                     gpuEnd:0];
	}
}

static NSError *rgfxCommandBufferError(NSInteger code)
{
	struct Known {
		NSInteger code;
		const char *description;
		bool underlying;
	};
	static const Known known[] = {
	    {MTLCommandBufferErrorInternal,
	     "Discarded (victim of GPU error/recovery) "
	     "(00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)",
	     false},
	    {MTLCommandBufferErrorTimeout,
	     "Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)", false},
	    {MTLCommandBufferErrorPageFault,
	     "Caused GPU Address Fault Error (0000000b:kIOGPUCommandBufferCallbackErrorPageFault)",
	     false},
	    {MTLCommandBufferErrorAccessRevoked,
	     "Ignored (for causing prior/excessive GPU errors) "
	     "(00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored)",
	     false},
	    {MTLCommandBufferErrorOutOfMemory,
	     "Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)", false},
	    {MTLCommandBufferErrorInvalidResource,
	     "Invalid Resource (00000009:kIOGPUCommandBufferCallbackErrorInvalidResource)", true},
	};
	for (const Known &k : known) {
		if (k.code != code)
			continue;
		NSMutableDictionary *info = [NSMutableDictionary
		    dictionaryWithObject:@(k.description)
		                  forKey:NSLocalizedDescriptionKey];
		if (k.underlying)
			info[NSUnderlyingErrorKey] = [NSError errorWithDomain:@"IOGPUCommandQueueErrorDomain"
			                                                 code:code
			                                             userInfo:nil];
		return [NSError errorWithDomain:MTLCommandBufferErrorDomain code:code userInfo:info];
	}
	return [NSError errorWithDomain:MTLCommandBufferErrorDomain code:code userInfo:nil];
}

#if defined(__arm64__)
static NSError *rgfxInvalidInputError()
{
	return [NSError
	    errorWithDomain:MTLCommandBufferErrorDomain
	               code:MTLCommandBufferErrorInternal
	           userInfo:@{
		           NSLocalizedDescriptionKey :
		               @"Invalid Input (0000000a:kIOGPUCommandBufferCallbackErrorInvalidInput)"
	           }];
}

- (BOOL)rgfxWaitsMetBefore:(size_t)count
{
	for (size_t i = 0; i < count && i < _eventWaits.size(); i++) {
		const auto &wait = _eventWaits[i];
		uint64_t now = 0;
		if ([wait.first isKindOfClass:[RgfxSharedEvent class]])
			now = [(RgfxSharedEvent *)wait.first signaledValue];
		else if ([wait.first isKindOfClass:[RgfxEvent class]])
			now = [(RgfxEvent *)wait.first rgfxSignalledValue];
		if (now < wait.second)
			return NO;
	}
	return YES;
}

- (void)rgfxSetScheduledSignalsAtPost
{
	if (_scheduledSignals.empty())
		return;
	while (_scheduledSignalsSet < _scheduledSignals.size() &&
	       [self rgfxWaitsMetBefore:_scheduledSignals[_scheduledSignalsSet].waitsBefore]) {
		[_scheduledSignals[_scheduledSignalsSet].event
		    setSignaledValue:_scheduledSignals[_scheduledSignalsSet].value];
		_scheduledSignalsSet++;
	}
	if (_scheduledSignalsSet < _scheduledSignals.size()) {
		_schedulesWhereSeen = false;
		_deliversWhereSeen = false;
	}
}
#endif

- (void)rgfxGiveSubmissionMemoryBack
{
	if (_uploads != nullptr)
		_uploads->giveBack();
}

- (void)rgfxNoteGPUTimesStart:(uint64_t)gpuStartNs end:(uint64_t)gpuEndNs
{
	CFTimeInterval end = rgfxHostTime();
	CFTimeInterval unset = 0;
	_kernelEnd.compare_exchange_strong(unset, end);
	CFTimeInterval start = end;
	if (gpuStartNs != 0 && gpuEndNs >= gpuStartNs) {
		start = end - static_cast<CFTimeInterval>(gpuEndNs - gpuStartNs) / 1e9;
		start = std::max(start, _kernelEnd.load());
	}
	_gpuStart.store(start);
	_gpuEnd.store(end);
}

- (void)rgfxOnCompletedStatus:(uint32_t)status
                    errorCode:(uint64_t)errorCode
                     gpuStart:(uint64_t)gpuStartNs
                       gpuEnd:(uint64_t)gpuEndNs
{
	if (_hostDoneClaimed.exchange(true, std::memory_order_acq_rel))
		return;
	[self rgfxNoteStage:kRgfxStageCompletionInterrupt];
	[self rgfxNoteStage:kRgfxStageKernelComplete];
	[self rgfxReachSubmitted];
#if defined(__arm64__)
	if (status == MTLCommandBufferStatusCompleted) {
		for (const auto &signal : _plainSignals)
			[signal.first rgfxNoteSignalled:signal.second];
	}
#endif
	_uploadsFailed = _uploads != nullptr && _uploads->failed();
	_kept.land();
	[self rgfxGiveSubmissionMemoryBack];
	[self rgfxGiveSlotBack];
	[self rgfxNoteGPUTimesStart:gpuStartNs end:gpuEndNs];
	[self rgfxLeaveFlight];

	RgfxCommandQueue *queue = _queue;
	RgfxCmdBuffer *strongSelf = self;
	const BOOL whereSeen = _deliversWhereSeen ? YES : NO;
	[queue rgfxDeliver:^{
		@autoreleasepool {
			[strongSelf rgfxDeliverCompletionStatus:status errorCode:errorCode];
		}
	}
	              here:whereSeen];
}

- (void)rgfxDeliverCompletionStatus:(uint32_t)status errorCode:(uint64_t)errorCode
{
	// Synthesize scheduled state without firing an intermediate wakeup before _doneNotified is set.
	[self rgfxReachScheduledNotifyWaiters:NO];
	_kept.land();
	const bool ok = status == MTLCommandBufferStatusCompleted;
#if defined(__arm64__)
	if (ok && _invalidInput) {
		_cbError = rgfxInvalidInputError();
		_status.store(MTLCommandBufferStatusError);
	} else
#endif
	if (ok && _uploadsFailed) {
		static char site;
		if (rgfxLogFirst(&site))
			rgfxLogLine(@"RGFX: a command buffer's inline bytes (set*Bytes:) found no room in the "
			            @"device's memory; it fails as out of memory");
		_cbError = rgfxCommandBufferError(MTLCommandBufferErrorOutOfMemory);
		_status.store(MTLCommandBufferStatusError);
	} else if (ok) {
		_status.store(MTLCommandBufferStatusCompleted);
	} else {
		const NSInteger code = errorCode != 0 ? static_cast<NSInteger>(errorCode)
		                                      : static_cast<NSInteger>(MTLCommandBufferErrorInternal);
		_cbError = rgfxCommandBufferError(code);
		_status.store(MTLCommandBufferStatusError);
	}
	[self rgfxNotifyCompletion];
}

- (void)rgfxNotifyCompletion
{
	[self rgfxNoteStage:kRgfxStageCompletionHandlerEnqueue];
	[self rgfxNoteStage:kRgfxStageCompletionHandlerExecution];
	if (_completedHandlers != nil) {
		for (MTLCommandBufferHandler block in _completedHandlers) {
			block(self);
		}
		[_completedHandlers removeAllObjects];
	}
	_kept.clear();
	[self rgfxLetResidencySetsGo];
	[self rgfxRunWaiters:_completedWaiters done:&_completedWaitersDone];
	if (_queueCommitted != nil && !_left.exchange(true)) {
		dispatch_group_leave(_queueCommitted);
	}
	_doneNotified.store(true, std::memory_order_seq_cst);
	if (__builtin_expect(_waiters.load(std::memory_order_seq_cst) != 0, 0)) {
		std::lock_guard<std::mutex> hold(_waitLock);
		_waitCv.notify_all();
	}
}

- (void)rgfxReachScheduled
{
	[self rgfxReachScheduledNotifyWaiters:YES];
}

- (void)rgfxReachScheduledNotifyWaiters:(BOOL)notifyWaiters
{
	if (_scheduledReached.exchange(true))
		return;
	[self rgfxReachSubmitted];
#if defined(__arm64__)
	while (_scheduledSignalsSet < _scheduledSignals.size()) {
		[_scheduledSignals[_scheduledSignalsSet].event
		    setSignaledValue:_scheduledSignals[_scheduledSignalsSet].value];
		_scheduledSignalsSet++;
	}
#endif
	MTLCommandBufferStatus committed = MTLCommandBufferStatusCommitted;
	_status.compare_exchange_strong(committed, MTLCommandBufferStatusScheduled);
	[self rgfxNoteStage:kRgfxStageSubmitToHW];
	if (_scheduledHandlers != nil) {
		for (MTLCommandBufferHandler block in _scheduledHandlers) {
			block(self);
		}
		[_scheduledHandlers removeAllObjects];
	}
	[self rgfxRunWaiters:_scheduledWaiters done:&_scheduledWaitersDone];
	_scheduledRan.store(true, std::memory_order_seq_cst);
	if (notifyWaiters && __builtin_expect(_waiters.load(std::memory_order_seq_cst) != 0, 0)) {
		std::lock_guard<std::mutex> hold(_waitLock);
		_waitCv.notify_all();
	}
}

- (void)rgfxReachSubmitted
{
	if (!_submittedReached.load(std::memory_order_acquire)) {
		_kept.begin();
		_submittedReached.store(true, std::memory_order_seq_cst);
		if (__builtin_expect(_waiters.load(std::memory_order_seq_cst) != 0, 0)) {
			std::lock_guard<std::mutex> hold(_waitLock);
			_waitCv.notify_all();
		}
	}
}

- (BOOL)rgfxFinished
{
	MTLCommandBufferStatus status = _status.load();
	return status == MTLCommandBufferStatusCompleted || status == MTLCommandBufferStatusError;
}

- (void)addCompletedHandler:(MTLCommandBufferHandler)block
{
	if (block == nil)
		return;
	std::lock_guard<std::mutex> hold(_handlersLock);
	if (_committed)
		RgfxMetalAssertionFailed("-[_MTLCommandBuffer addCompletedHandler:]",
		                         @"Completed handler provided after commit call");
	if (_completedHandlers == nil)
		_completedHandlers = [NSMutableArray array];
	[_completedHandlers addObject:[block copy]];
}

- (void)addScheduledHandler:(MTLCommandBufferHandler)block
{
	if (block == nil)
		return;
	std::lock_guard<std::mutex> hold(_handlersLock);
	if (_committed)
		RgfxMetalAssertionFailed("-[_MTLCommandBuffer addScheduledHandler:]",
		                         @"Scheduled handler provided after commit call");
	if (_scheduledHandlers == nil)
		_scheduledHandlers = [NSMutableArray array];
	[_scheduledHandlers addObject:[block copy]];
}

- (BOOL)commitAndWaitUntilSubmitted
{
	if (!_committed)
		_waitsSubmitted = YES;
	[self commit];
	if (_hasFlightGate.load(std::memory_order_acquire) &&
	    !_submittedReached.load(std::memory_order_acquire)) {
		std::unique_lock<std::mutex> hold(_waitLock);
		_waiters.fetch_add(1, std::memory_order_seq_cst);
		_waitCv.wait(hold, [self] {
			return _submittedReached.load(std::memory_order_seq_cst) ||
			       _doneNotified.load(std::memory_order_seq_cst);
		});
		_waiters.fetch_sub(1, std::memory_order_relaxed);
	}
	return self.status != MTLCommandBufferStatusError;
}

- (void)waitUntilScheduled
{
	if (!_hasFlightGate.load(std::memory_order_acquire) ||
	    _scheduledRan.load(std::memory_order_acquire))
		return;
	_scheduledWanted.store(true, std::memory_order_release);
	if (!_posted.load(std::memory_order_acquire) &&
	    !_scheduledRan.load(std::memory_order_acquire) &&
	    !_doneNotified.load(std::memory_order_acquire)) {
		std::unique_lock<std::mutex> hold(_waitLock);
		_waiters.fetch_add(1, std::memory_order_seq_cst);
		_waitCv.wait(hold, [self] {
			return _posted.load(std::memory_order_seq_cst) ||
			       _scheduledRan.load(std::memory_order_seq_cst) ||
			       _doneNotified.load(std::memory_order_seq_cst);
		});
		_waiters.fetch_sub(1, std::memory_order_relaxed);
	}
	if (_posted.load(std::memory_order_acquire) &&
	    !_scheduledRan.load(std::memory_order_acquire)) {
		const M2vApi *api = rgfxM2vApi();
		M2vCmdBuf *m2vCb = _encoder != nullptr ? _encoder->cmdBuf() : nullptr;
		if (api != nullptr && m2vCb != nullptr) {
			api->cmdbuf_wait_scheduled(m2vCb);
			if (_schedulesWhereSeen) {
				RgfxCmdBuffer *strongSelf = self;
				[_queue rgfxDeliver:^{
					@autoreleasepool {
						[strongSelf rgfxReachScheduled];
					}
				}
				              here:YES];
			}
		}
	}
	if (!_scheduledRan.load(std::memory_order_acquire) &&
	    !_doneNotified.load(std::memory_order_acquire)) {
		std::unique_lock<std::mutex> hold(_waitLock);
		_waiters.fetch_add(1, std::memory_order_seq_cst);
		_waitCv.wait(hold, [self] {
			return _scheduledRan.load(std::memory_order_seq_cst) ||
			       _doneNotified.load(std::memory_order_seq_cst);
		});
		_waiters.fetch_sub(1, std::memory_order_relaxed);
	}
}

- (void)waitUntilCompleted
{
	if (!_hasFlightGate.load(std::memory_order_acquire) ||
	    _doneNotified.load(std::memory_order_acquire))
		return;
	if (!_posted.load(std::memory_order_acquire) &&
	    !_doneNotified.load(std::memory_order_acquire)) {
		std::unique_lock<std::mutex> hold(_waitLock);
		_waiters.fetch_add(1, std::memory_order_seq_cst);
		_waitCv.wait(hold, [self] {
			return _posted.load(std::memory_order_seq_cst) ||
			       _doneNotified.load(std::memory_order_seq_cst);
		});
		_waiters.fetch_sub(1, std::memory_order_relaxed);
	}
	if (_posted.load(std::memory_order_acquire) && ![self rgfxFinished]) {
		const M2vApi *api = rgfxM2vApi();
		M2vCmdBuf *m2vCb = _encoder != nullptr ? _encoder->cmdBuf() : nullptr;
		if (api != nullptr && m2vCb != nullptr) {
			uint32_t st = MTLCommandBufferStatusCompleted;
			uint64_t errCode = 0;
			uint64_t gs = 0;
			uint64_t ge = 0;
			api->cmdbuf_wait_completed(m2vCb, &st, &errCode, &gs, &ge);
			[self rgfxOnCompletedStatus:st errorCode:errCode gpuStart:gs gpuEnd:ge];
		}
	}
	if (!_doneNotified.load(std::memory_order_acquire)) {
		std::unique_lock<std::mutex> hold(_waitLock);
		_waiters.fetch_add(1, std::memory_order_seq_cst);
		_waitCv.wait(hold, [self] { return _doneNotified.load(std::memory_order_seq_cst); });
		_waiters.fetch_sub(1, std::memory_order_relaxed);
	}
}

// The event of a command buffer's event op, which the buffer keeps while it runs: its id, or 0
// for an event no device of ours made (said in the log; the op is not carried).
- (uint64_t)rgfxEventOf:(id<MTLEvent>)event op:(const char *)op value:(uint64_t)value
{
	if ([(id)event isKindOfClass:[RgfxEvent class]] ||
	    [(id)event isKindOfClass:[RgfxSharedEvent class]])
		return rgfxNamed(_encoder, event);
	uint64_t n = 0;
	if (logEventOp(g_foreignEvents, &n)) {
		rgfxLogLine(@"RGFX: command buffer 0x%llx: %s an event %@ that no device of ours made, value "
		            @"%llu: not carried",
		            (unsigned long long)[self rgfxObjId], op, event, (unsigned long long)value);
	}
	return 0;
}

// An event call with an encoder of this buffer open ends the process with Metal's words, before
// anything of the event is read, as Metal does on the M3 Max, the AMD 5300M and the Intel 630 for
// a blit, compute, render or parallel render encoder, with an event or a shared event (measured:
// oracle_cmdbuf evsig_open_*, evwait_open_* and schedsig_open; docs/graphics-kext/dgpu-oracle.md,
// Q53). The words name the reference GPU's class: the M3's IOGPUMetalCommandBuffer, the x86
// Macs' MTLIOAccelCommandBuffer.
- (void)rgfxEndAtOpenEncoder:(const char *)call
{
	if (_encoder == nullptr || !_encoder->encoderOpen())
		return;
	const char *cls =
	    rgfxAppleGPU(self.device) ? "IOGPUMetalCommandBuffer" : "MTLIOAccelCommandBuffer";
	NSString *where = [NSString stringWithFormat:@"-[%s %s]", cls, call];
	RgfxMetalAssertionFailed(where.UTF8String,
	                         [NSString stringWithFormat:@"%s with uncommitted encoder", call]);
}

- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value
{
	[self rgfxEndAtOpenEncoder:"encodeWaitForEvent:value:"];
	// The work encoded after this waits, on the host's GPU, until the event reaches `value`:
	// signalled by another command buffer, or, for a shared event, set by the CPU.
	uint64_t obj = [self rgfxEventOf:event op:"encodeWaitForEvent" value:value];
	if (obj != 0 && _encoder != nullptr) {
		_encoder->waitEvent(obj, value);
#if defined(__arm64__)
		_eventWaits.emplace_back(event, value);
#endif
	}
}

- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value
{
	[self rgfxEndAtOpenEncoder:"encodeSignalEvent:value:"];
	uint64_t obj = [self rgfxEventOf:event op:"encodeSignalEvent" value:value];
	if (obj != 0 && _encoder != nullptr) {
		_encoder->signalEvent(obj, value);
#if defined(__arm64__)
		if ([(id)event isKindOfClass:[RgfxEvent class]])
			_plainSignals.emplace_back((RgfxEvent *)event, value);
#endif
	}
}

// A drawable's present, as MTLCommandBuffer.h describes it: `present` runs once this buffer is
// scheduled, from a scheduled handler added now, and only where the buffer has not failed by
// then, so the window server takes the frame as its work goes to the GPU. The drawable (a
// CAMetalLayer's) is then the layer's next frame: its presented handlers report the refresh that
// showed it, or 0 where a later frame took its place, and the layer gives it back to
// nextDrawable once the display is done with it. The block keeps the drawable until it runs.
// As Metal's base buffer does (read from code, macOS 27 Metal.framework), the buffer then owes
// its queue one present-scheduled signal, which the drawable gives once its present is scheduled
// (addPresentScheduledHandler:, asked of every drawable as Metal asks it): the queue posts
// nothing after the buffer until then, and the buffer, as each the queue commits from now on, asks
// for its submission (PRESENT HOLD). Where the buffer has failed by its
// scheduling, the scheduled handler gives the signal instead, as Metal's does; the bundle's
// buffers learn a failure at their completion, after their scheduled handlers, so they present.
- (void)rgfxPresent:(id<MTLDrawable>)drawable with:(void (^)(id<MTLDrawable>))present
{
	if (drawable == nil)
		return;
	RgfxCommandQueue *queue = _queue;
	[queue rgfxNotePresents];
	[self addScheduledHandler:^(id<MTLCommandBuffer> cb) {
		if (cb.error == nil)
			present(drawable);
		else
			[queue rgfxPresentScheduled];
	}];
	_presentWaits.fetch_add(1, std::memory_order_acq_rel);
	[(id<RgfxDrawablePresentScheduled>)drawable addPresentScheduledHandler:^(id<MTLDrawable> d) {
		(void)d;
		[queue rgfxPresentScheduled];
	}];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable
{
	[self rgfxPresent:drawable
	             with:^(id<MTLDrawable> d) {
		             [d present];
	             }];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)presentationTime
{
	[self rgfxPresent:drawable
	             with:^(id<MTLDrawable> d) {
		             [d presentAtTime:presentationTime];
	             }];
}

- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration
{
	[self rgfxPresent:drawable
	             with:^(id<MTLDrawable> d) {
		             [d presentAfterMinimumDuration:duration];
	             }];
}

// --- MTLCommandBuffer state --------------------------------------------------

- (id<MTLCommandQueue>)commandQueue
{
	return _queue;
}
- (BOOL)retainedReferences
{
	return _retained;
}
- (MTLCommandBufferStatus)status
{
	return _status.load();
}
- (NSError *)error
{
	return _cbError;
}
- (MTLCommandBufferErrorOption)errorOptions
{
	return _errorOptions;
}
- (void)rgfxSetErrorOptions:(MTLCommandBufferErrorOption)options
{
	_errorOptions = options;
}
// What setLogs: gave, else an empty container.
- (id<MTLLogContainer>)logs
{
	return _logs != nil ? _logs : [[RgfxLogContainer alloc] init];
}
// The times (rgfxNoteGPUTimes:), 0 until the buffer has them.
- (CFTimeInterval)kernelStartTime
{
	return _kernelStart.load();
}
- (CFTimeInterval)kernelEndTime
{
	return _kernelEnd.load();
}
- (CFTimeInterval)GPUStartTime
{
	return _gpuStart.load();
}
- (CFTimeInterval)GPUEndTime
{
	return _gpuEnd.load();
}
// Its trace id (RgfxInterop.h), taken as it was made.
- (uint64_t)globalTraceObjectID
{
	return _traceId;
}

- (NSString *)label
{
	return _cbLabel;
}
- (void)setLabel:(NSString *)label
{
	_cbLabel = [label copy];
}

// What the client asked of the buffer's content protection, as set.
- (uint64_t)protectionOptions
{
	return _protectionOptions;
}

// The command-buffer SPI WindowServer's CoreDisplay calls before it fills a display surface.
// The device protects no content, so the options are kept and change nothing; options asking
// for protection are logged once.
- (void)setProtectionOptions:(uint64_t)options
{
	_protectionOptions = options;
	static std::atomic<bool> logged{false};
	if (options != 0 && !logged.exchange(true)) {
		rgfxLogLine(@"RGFX: a command buffer asks for protection options 0x%llx; the device protects "
		            @"no content",
		            static_cast<unsigned long long>(options));
	}
}

- (void)pushDebugGroup:(NSString *)string
{
	(void)string;
}
- (void)popDebugGroup
{
}

// --- unsupported: the device answers NO for these features -----------------------
// No encoder of these kinds can be made: nil, as Metal answers a device without them.

- (nullable id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoder
{
	RGFX_UNSUPPORTED("ray tracing");
	return nil;
}
- (id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoderWithDescriptor:
    (MTLAccelerationStructurePassDescriptor *)descriptor
{
	RGFX_UNSUPPORTED("ray tracing");
	return nil;
}
- (nullable id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoder
{
	RGFX_UNSUPPORTED("sparse textures");
	return nil;
}
- (nullable id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoderWithDescriptor:
    (MTLResourceStatePassDescriptor *)resourceStatePassDescriptor
{
	RGFX_UNSUPPORTED("sparse textures");
	return nil;
}
// The arm64 device's buffer holds the residency sets it uses, each as many times as it was used,
// from the use until it completes, as Metal's buffer counts them in an NSCountedSet and lets
// them go at its completion (measured: the M3 Max, macOS 27.0.1, tools/oracle/oracle_residency's
// cb, retain and hold cases): the device keeps every allocation resident, so holding them is all
// a buffer does, but that it names at its commit the IOSurfaces they hold
// (rgfxNoteResidentSurfaces). A nil set raises the counted set's NSInvalidArgumentException, as Metal's
// buffer does, and a use after the commit is taken. The x86 device makes no set
// (RgfxMakesResidencySets), and its buffer logs one it is given.
- (void)useResidencySet:(id<MTLResidencySet>)residencySet
{
#if RgfxMakesResidencySets
	if (residencySet == nil) {
		rgfxRaiseAtNilSet(YES);
		return;
	}
	std::lock_guard<std::mutex> hold(_stateLock);
	if (_residencySets == nil)
		_residencySets = [NSCountedSet set];
	[_residencySets addObject:residencySet];
#else
	if (residencySet != nil)
		RGFX_UNSUPPORTED("residency sets");
#endif
}
- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count
{
#if RgfxMakesResidencySets
	NSUInteger i = 0;
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		if (_residencySets == nil)
			_residencySets = [NSCountedSet set];
		for (; i < count && residencySets[i] != nil; i++)
			[_residencySets addObject:residencySets[i]];
	}
	if (i < count)
		rgfxRaiseAtNilSet(YES); // the sets before the nil one are used, as before it
#else
	if (count != 0)
		RGFX_UNSUPPORTED("residency sets");
#endif
}

#if RgfxMakesResidencySets
// At its commit: names each texture over an IOSurface, or view of one, committed to a residency
// set it uses or its queue holds (RgfxResidencySet's rgfxSurfaces), as a resource it uses
// (rgfxIOSurfaceNoteUse): a cached surface is named to the host, and a copy synced, where the GPU
// may read it through the set with nothing it encodes naming it. As read only: a set says nothing
// of how the GPU uses its members.
- (void)rgfxNoteResidentSurfaces
{
	auto note = [enc = _encoder](NSArray *sets) {
		for (id set in sets) {
			if ([set isKindOfClass:[RgfxResidencySet class]]) {
				for (id surface in [(RgfxResidencySet *)set rgfxSurfaces])
					rgfxIOSurfaceNoteUse(enc, surface);
			}
		}
	};
	note([_queue rgfxResidencySets]);
	NSArray *own = nil;
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		if (_residencySets.count != 0)
			own = _residencySets.allObjects;
	}
	note(own);
}
#endif

// At its completion: the residency sets it used go, after the lock.
- (void)rgfxLetResidencySetsGo
{
	NS_VALID_UNTIL_END_OF_SCOPE NSCountedSet *used = nil;
	{
		std::lock_guard<std::mutex> hold(_stateLock);
		used = _residencySets;
		_residencySets = nil;
	}
}

// --- what Core Image and MPS send a command buffer beyond MTLCommandBuffer ------------
// Each as Metal's command buffer answers it, measured on the M3 Max (macOS 27).

// A mutable dictionary of the caller's, the same one each time.
- (NSMutableDictionary *)userDictionary
{
	std::lock_guard<std::mutex> hold(_stateLock);
	if (_userDictionary == nil)
		_userDictionary = [NSMutableDictionary dictionary];
	return _userDictionary;
}

// Metal signals the event for every agent mask tried (0, 1, 2, all ones): as
// encodeSignalEvent:value:.
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value agentMask:(uint64_t)agentMask
{
	(void)agentMask;
	[self encodeSignalEvent:event value:value];
}

#if defined(__arm64__)
// An Apple GPU's command buffer's SPI, which MPSGraph's Neural Engine region op sends with no
// respondsToSelector: check (read from code, macOS 27.0.1; dgpu-oracle.md, Q45); neither x86
// Mac's buffers answer it (%spi-neither), so an x86-64 guest's do not. The shared event takes `value` as its queue's submission reaches the
// call, where its GPU work has not begun (rgfxSetScheduledSignalsAtPost), and its value only
// rises, as Metal's (measured on the M3 Max, macOS 27.0.1, oracle_cmdbuf schedsig: an event at 5
// stays 5 after a scheduled signal of 3; of two, 6 and 8 in either order, 8). After the commit
// the call sets nothing; with an encoder open it ends the process (rgfxEndAtOpenEncoder:). A plain
// event ends the process with Metal's words, as Metal does; a nil event raises Metal's exception
// on a buffer that retains its references, and fails a buffer that retains none with Metal's error
// (measured, schedsig_plain, schedsig_late, schedsig_nil, schedsig_nil_unretained). An event no
// device of ours made is not carried (rgfxEventOf:).
- (void)encodeSignalEventScheduled:(id<MTLEvent>)event value:(uint64_t)value
{
	[self rgfxEndAtOpenEncoder:"encodeSignalEventScheduled:value:"];
	if ([(id)event isKindOfClass:[RgfxEvent class]]) {
		rgfxLogDeathLine(@"MTLEvent passed to API expecting MTLSharedEvent");
		abort();
	}
	if (event == nil && _retained)
		@throw [NSException
		    exceptionWithName:NSInvalidArgumentException
		               reason:@"*** -[__NSArrayM insertObject:atIndex:]: object cannot be nil"
		             userInfo:nil];
	std::lock_guard<std::mutex> hold(_handlersLock);
	if (_committed)
		return;
	if (event == nil) {
		_invalidInput = true;
		return;
	}
	if (![(id)event isKindOfClass:[RgfxSharedEvent class]]) {
		[self rgfxEventOf:event op:"encodeSignalEventScheduled" value:value];
		return;
	}
	_scheduledSignals.push_back({(RgfxSharedEvent *)event, value, _eventWaits.size()});
}
#endif

// Statistics, as the queue's.
- (void)setStatEnabled:(BOOL)enabled
{
	if (enabled)
		RGFX_UNSUPPORTED("command statistics");
}
- (void)setStatLocations:(NSUInteger)locations
{
	(void)locations;
}
- (void)setStatOptions:(NSUInteger)options
{
	(void)options;
}

// Returns with nothing changed, before commit and after completion.
- (void)validate
{
}

// --- MTLCommandBufferSPI ---------------------------------------------------------------------
// The members of Metal's command-buffer SPI that the AMD 5300M's and the Intel 630's buffers both
// answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m),
// answered as Metal's base command buffer answers them (read from code: _MTLCommandBuffer and
// MTLIOAccelCommandBuffer, macOS 27.0.1); the getters of a fresh buffer answer what those two
// GPUs' buffers answer (measured: oracle_spi_members answers).

// When the buffer reached `stage`: profilingResults' times, kept while profiling is enabled.
- (void)rgfxNoteStage:(RgfxStage)stage
{
	if (_profilingEnabled.load(std::memory_order_relaxed))
		_stageTimes[stage].store(mach_absolute_time(), std::memory_order_relaxed);
}

// Runs the blocks `waiters` holds with the buffer, after its handlers of the stage, as Metal
// runs its Swift waiters after its callbacks and before its waits return, and marks them run, so
// a block given later runs at once (__waitUntilScheduledAsync:, __waitUntilCompletedAsync:). A record runs on the
// completion thread only where it runs nothing of the app's (rgfxDeliver:here:), so there the
// blocks go to the queue's completion queue instead.
- (void)rgfxRunWaiters:(NSMutableArray *)waiters done:(bool *)done
{
	NSArray *blocks = nil;
	{
		std::lock_guard<std::mutex> hold(_handlersLock);
		*done = true;
		if (waiters.count == 0)
			return;
		blocks = [waiters copy];
		[waiters removeAllObjects];
	}
	RgfxCmdBuffer *buffer = self;
	dispatch_block_t run = ^{
		for (void (^block)(id<MTLCommandBuffer>) in blocks)
			block(buffer);
	};
	[_queue rgfxDeliver:run here:NO];
}

// The wait Metal's Swift overlay awaits (scheduled()): `block` runs with the buffer once it is
// scheduled and its scheduled handlers have run, at once where they have.
- (void)__waitUntilScheduledAsync:(void (^)(id<MTLCommandBuffer>))block
{
	if (block == nil)
		return;
	{
		std::lock_guard<std::mutex> hold(_handlersLock);
		if (!_scheduledWaitersDone) {
			if (_scheduledWaiters == nil)
				_scheduledWaiters = [NSMutableArray array];
			[_scheduledWaiters addObject:[block copy]];
			return;
		}
	}
	block(self);
}

// The same, once it has completed and its completed handlers have run (completed()).
- (void)__waitUntilCompletedAsync:(void (^)(id<MTLCommandBuffer>))block
{
	if (block == nil)
		return;
	{
		std::lock_guard<std::mutex> hold(_handlersLock);
		if (!_completedWaitersDone) {
			if (_completedWaiters == nil)
				_completedWaiters = [NSMutableArray array];
			[_completedWaiters addObject:[block copy]];
			return;
		}
	}
	block(self);
}

// Metal's IOAccel buffer hands the resources and heaps named here to its kernel to purge as the
// buffer runs; the device has no such command.
- (void)addPurgedResource:(id)resource
{
	(void)resource;
	RGFX_UNSUPPORTED("purging a resource as a command buffer runs");
}

- (void)addPurgedHeap:(id)heap
{
	(void)heap;
	RGFX_UNSUPPORTED("purging a heap as a command buffer runs");
}

// Metal's base buffer raises an unrecognized selector for a commit with a deadline (it sends
// itself doesNotRecognizeSelector:), and so does its wait for the submission, which commits so.
- (void)commitWithDeadline:(uint64_t)deadline
{
	(void)deadline;
	[self doesNotRecognizeSelector:_cmd];
}

- (BOOL)commitAndWaitUntilSubmittedWithDeadline:(uint64_t)deadline
{
	[self commitWithDeadline:deadline];
	return NO;
}

// Metal takes only the descriptor's log state here, and a descriptor of the device's has none:
// the device makes no log state (newLogStateWithDescriptor:error:).
- (void)configWithCommandBufferDescriptor:(MTLCommandBufferDescriptor *)descriptor
{
	(void)descriptor;
}

- (id)deadlineProfile
{
	return nil;
}

// No debug buffer: Metal's base answers none, of length 0.
- (void *)debugBufferContentsWithLength:(NSUInteger *)length
{
	if (length != nullptr)
		*length = 0;
	return nullptr;
}

// A tool's hook that corrupts the buffer's kernel commands on purpose.
- (void)doCorruptCBSPI:(NSUInteger)how
{
	(void)how;
	RGFX_UNSUPPORTED("corrupting a command buffer on purpose");
}

// Metal's IOAccel buffer encodes a kernel command that aborts it where the event is signalled.
- (void)encodeConditionalAbortEvent:(id<MTLEvent>)event
{
	(void)event;
	RGFX_UNSUPPORTED("aborting a command buffer on an event");
}

// Resource-group dashboards: Metal's base buffer fails each as unsupported on the device, with
// its words.
- (void)encodeDashboardTagForResourceGroup:(id)group
{
	(void)group;
	RgfxMetalAssertionFailed("-[_MTLCommandBuffer encodeDashboardTagForResourceGroup:]",
	                         @"-[_MTLCommandBuffer encodeDashboardTagForResourceGroup:] not "
	                         @"supported on this device");
}

- (void)encodeDashboardFinalizeForResourceGroup:(id)group
                                      dashboard:(NSUInteger)dashboard
                                          value:(uint64_t)value
                                       forIndex:(NSUInteger)index
{
	(void)group;
	(void)dashboard;
	(void)value;
	(void)index;
	RgfxMetalAssertionFailed(
	    "-[_MTLCommandBuffer encodeDashboardFinalizeForResourceGroup:dashboard:value:forIndex:]",
	    @"-[_MTLCommandBuffer encodeDashboardFinalizeForResourceGroup:dashboard:value:forIndex:] "
	    @"not supported on this device");
}

- (void)encodeDashboardFinalizeForResourceGroup:(id)group
                                      dashboard:(NSUInteger)dashboard
                                         values:(const uint64_t *)values
                                        indices:(const NSUInteger *)indices
                                          count:(NSUInteger)count
{
	(void)group;
	(void)dashboard;
	(void)values;
	(void)indices;
	(void)count;
	RgfxMetalAssertionFailed("-[_MTLCommandBuffer "
	                         "encodeDashboardFinalizeForResourceGroup:dashboard:values:indices:count:]",
	                         @"-[_MTLCommandBuffer "
	                         @"encodeDashboardFinalizeForResourceGroup:dashboard:values:indices:count:] "
	                         @"not supported on this device");
}

- (NSUInteger)getListIndex
{
	return 0;
}

- (BOOL)isProfilingEnabled
{
	return _profilingEnabled.load();
}

- (void)setProfilingEnabled:(BOOL)enabled
{
	_profilingEnabled.store(enabled);
}

// With profiling enabled, when the buffer reached each stage, in mach_absolute_time's units under
// Metal's keys, 0 for one it has not reached; nil without. The device's stages: its creation,
// enqueue and commit; its post to the device (submitted to the kernel, and done scheduling
// there); its scheduling (submitted to the hardware); the completion's record taken off the ring
// (the interrupt, and the kernel's completion); its delivery (its handlers' enqueue and run).
- (NSDictionary *)profilingResults
{
	if (!_profilingEnabled.load())
		return nil;
	static NSString *const keys[kRgfxStageCount] = {
	    @"MTLCommandBufferCreationTime",
	    @"MTLCommandBufferEnqueueTime",
	    @"MTLCommandBufferCommitTime",
	    @"MTLCommandBufferSubmitToKernelTime",
	    @"MTLCommandBufferKernelScheduledTime",
	    @"MTLCommandBufferSubmitToHWTime",
	    @"MTLCommandBufferCompletionInterruptTime",
	    @"MTLCommandBufferKernelCompleteTime",
	    @"MTLCommandBufferCompletionHandlerEnqueueTime",
	    @"MTLCommandBufferCompletionHandlerExecutionTime",
	};
	NSMutableDictionary *results = [NSMutableDictionary dictionaryWithCapacity:kRgfxStageCount];
	for (unsigned i = 0; i < kRgfxStageCount; i++) {
		uint64_t at = _stageTimes[i].load(std::memory_order_relaxed);
		if (i == kRgfxStageKernelScheduled)
			at = _stageTimes[kRgfxStageSubmitToKernel].load(std::memory_order_relaxed);
		results[keys[i]] = @(at);
	}
	return [results copy];
}

- (id)privateData
{
	return _privateData;
}

- (void)setPrivateData:(id)privateData
{
	_privateData = privateData;
}

- (NSUInteger)privateDataOffset
{
	return _privateDataOffset;
}

- (void)setPrivateDataOffset:(NSUInteger)offset
{
	_privateDataOffset = offset;
}

// Not retained, as Metal's base keeps it.
- (id)privateLoggingBuffer
{
	return _privateLoggingBuffer;
}

- (void)setPrivateLoggingBuffer:(id)buffer
{
	_privateLoggingBuffer = buffer;
}

- (void)setLogs:(id)logs
{
	_logs = logs;
}

// Which tasks the buffer's work is for, which Metal's IOAccel buffer takes and does nothing with.
- (void)setResponsibleTaskIDs:(const int *)taskIDs count:(NSUInteger)count
{
	(void)taskIDs;
	(void)count;
}

- (BOOL)sharedIndirectionTable
{
	return _sharedIndirectionTable;
}

- (void)setSharedIndirectionTable:(BOOL)shared
{
	_sharedIndirectionTable = shared;
}

// Encoders that sample counters into a program-info buffer: Metal's base buffer answers nil for
// each, and the device samples no counters.
- (id)sampledBlitCommandEncoder:(uintptr_t)programInfoBuffer capacity:(NSUInteger)capacity
{
	(void)programInfoBuffer;
	(void)capacity;
	return nil;
}

- (id)sampledBlitCommandEncoderWithDescriptor:(uintptr_t)descriptor
                            programInfoBuffer:(uintptr_t)programInfoBuffer
                                     capacity:(NSUInteger)capacity
{
	(void)descriptor;
	(void)programInfoBuffer;
	(void)capacity;
	return nil;
}

- (id)sampledComputeCommandEncoderWithProgramInfoBuffer:(uintptr_t)programInfoBuffer
                                               capacity:(NSUInteger)capacity
{
	(void)programInfoBuffer;
	(void)capacity;
	return nil;
}

- (id)sampledComputeCommandEncoderWithDescriptor:(uintptr_t)descriptor
                               programInfoBuffer:(uintptr_t)programInfoBuffer
                                        capacity:(NSUInteger)capacity
{
	(void)descriptor;
	(void)programInfoBuffer;
	(void)capacity;
	return nil;
}

- (id)sampledComputeCommandEncoderWithDispatchType:(NSUInteger)dispatchType
                                 programInfoBuffer:(uintptr_t)programInfoBuffer
                                          capacity:(NSUInteger)capacity
{
	(void)dispatchType;
	(void)programInfoBuffer;
	(void)capacity;
	return nil;
}

- (id)sampledRenderCommandEncoderWithDescriptor:(uintptr_t)descriptor
                              programInfoBuffer:(uintptr_t)programInfoBuffer
                                       capacity:(NSUInteger)capacity
{
	(void)descriptor;
	(void)programInfoBuffer;
	(void)capacity;
	return nil;
}

- (id)sampledAccelerationStructureCommandEncoder:(uintptr_t)programInfoBuffer
                                        capacity:(NSUInteger)capacity
{
	(void)programInfoBuffer;
	(void)capacity;
	return nil;
}

- (id)sampledAccelerationStructureCommandEncoderWithDescriptor:(uintptr_t)descriptor
                                             programInfoBuffer:(uintptr_t)programInfoBuffer
                                                      capacity:(NSUInteger)capacity
{
	(void)descriptor;
	(void)programInfoBuffer;
	(void)capacity;
	return nil;
}

// A residency set of Metal's own: Metal's base buffer uses it as one of the caller's
// (useResidencySet:, useResidencySets:count:; read from code, _MTLCommandBuffer, macOS 27.0.1),
// which both x86 Macs' buffers answer (measured with respondsToSelector:, macOS 26.7.1,
// tools/oracle/oracle_spi_members.m ask), and so does this.
- (void)useInternalResidencySet:(id<MTLResidencySet>)residencySet
{
	[self useResidencySet:residencySet];
}

- (void)useInternalResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                           count:(NSUInteger)count
{
	[self useResidencySets:residencySets count:count];
}

@end

// =============================================================================
// RgfxRenderCommandEncoder
// =============================================================================

namespace {

template <typename T, size_t InlineCap> struct RgfxInlineArray {
	T stack[InlineCap];
	std::vector<T> heap;
	T *ptr;

	explicit RgfxInlineArray(size_t n) : ptr(n <= InlineCap ? stack : nullptr)
	{
		if (__builtin_expect(n > InlineCap, 0)) {
			heap.resize(n);
			ptr = heap.data();
		}
	}

	T &operator[](size_t i) { return ptr[i]; }
	const T *data_or_null(size_t n) const { return n == 0 ? nullptr : ptr; }
};

constexpr size_t kRgfxStackBuffers = 31;
constexpr size_t kRgfxStackTextures = 128;
constexpr size_t kRgfxStackSamplers = 16;
constexpr size_t kRgfxStackViewports = 16;

} // namespace

// The encoders' methods take the objects they are given unretained, as Metal's do: the caller
// holds each for the call, which only names it (the command buffer keeps what it names), so no
// retain and release of each argument is spent on every call.
#pragma clang attribute push(__attribute__((objc_externally_retained)), apply_to = objc_method)

#if defined(REIMS_QA_DRAW_LABELS)
static bool qaDrawLabelsEnabled()
{
	static const bool enabled = [] {
		const char *value = getenv("REIMS_QA_DRAW_LABELS");
		return value && strcmp(value, "1") == 0;
	}();
	return enabled;
}
#endif

@implementation RgfxRenderCommandEncoder {
	RgfxEncoder *_enc; // borrowed: the command buffer's encoder, or the segment below
	// A parallel pass's sub-encoder's own stream, which the pass joins into its command buffer's
	// at its end (RgfxEncoder::SegmentOf); null for an encoder of its own pass.
	std::unique_ptr<RgfxEncoder> _segment;
	BOOL _emitEnd;
	id _pipeline; // the last pipeline set, whose functions' arguments are below
	__weak id<MTLDevice> _device;
	// Its command buffer, held from the encoder's making until its endEncoding, as Metal's encoders
	// hold theirs (measured on the M3 Max, an AMD 5300M and an Intel 630): `_enc` is the buffer's.
	// `_commandBuffer` answers commandBuffer, nil once an ended encoder's buffer is gone.
	__weak id<MTLCommandBuffer> _commandBuffer;
	id<MTLCommandBuffer> _commandBufferHold;
	uint64_t _traceId;
	NSString *_encLabel;
#if defined(REIMS_QA_DRAW_LABELS)
	NSMutableArray<NSString *> *_qaGroups;
	NSString *_qaSignpost;
#endif
	std::shared_ptr<RgfxUploadArena> _uploads; // lazily acquired for setVertexBytes:/setTileBytes:
	RgfxUploadCursor _uploadCursor;              // the run of it this encoder fills
	NSUInteger _tileWidth, _tileHeight;          // the pass descriptor's tile size
	RgfxSurfaceBindings _vertexSurfaces;         // the textures over IOSurfaces bound, by stage
	RgfxSurfaceBindings _fragmentSurfaces;
	RgfxSurfaceBindings _objectSurfaces;
	RgfxSurfaceBindings _meshSurfaces;
	BOOL _hasWritableSurface;
	// The pipeline's functions' arguments, by stage, borrowed from `_pipeline`, which holds them.
	RgfxStageArguments _air;
	// Whether the host makes mesh pipelines, so the object and mesh stages' commands are sent.
	BOOL _meshes;
	// The index the encoder's indexed strips restart at since setPrimitiveRestartEnabled:YES
	// index:, where `_restartSet` (else their index type's all-ones index, as before any call).
	BOOL _restartSet;
	NSUInteger _restartIndex;
}

- (void)rgfxRefreshWritableSurface
{
	_hasWritableSurface = !_vertexSurfaces.empty() || !_fragmentSurfaces.empty() ||
	                      !_objectSurfaces.empty() || !_meshSurfaces.empty();
}

- (void)rgfxNoteDrawWrites
{
#if defined(REIMS_QA_DRAW_LABELS)
	// Record the labels at a draw, independently of whether an IOSurface is bound.
	// Keep serialization and its per-encoder storage out of production builds.
	if (qaDrawLabelsEnabled()) {
		static std::atomic<uint64_t> seen{0};
		const auto ordinal = seen.fetch_add(1, std::memory_order_relaxed);
		if (ordinal < 16384) {
			@autoreleasepool {
				NSString *state = [(id<MTLRenderPipelineState>)_pipeline label];
				NSDictionary *detail = @{@"draw": @(ordinal), @"encoder": _encLabel ?: @"",
				                         @"pipeline": state ?: @"", @"groups": _qaGroups ?: @[],
				                         @"signpost": _qaSignpost ?: @""};
				NSData *json = [NSJSONSerialization dataWithJSONObject:detail options:0 error:nil];
				if (json && json.length < 4096)
					fprintf(stderr, "REIMS_QA_DRAW %.*s\n", (int)json.length, (const char *)json.bytes);
			}
		}
		_qaSignpost = nil;
	}
#endif
	if (__builtin_expect(!_hasWritableSurface, 1))
		return;
	_vertexSurfaces.noteWrites(_enc, _air.vertex);
	_fragmentSurfaces.noteWrites(_enc, _air.fragment);
	_objectSurfaces.noteWrites(_enc, _air.object);
	_meshSurfaces.noteWrites(_enc, _air.mesh);
}

- (void)rgfxSetUploads:(std::shared_ptr<RgfxUploadArena>)uploads
{
	_uploads = std::move(uploads);
}

- (RgfxUploadArena *)rgfxUploadsArena __attribute__((objc_direct))
{
	if (_uploads == nullptr && [_commandBuffer isKindOfClass:[RgfxCmdBuffer class]])
		_uploads = [(RgfxCmdBuffer *)_commandBuffer rgfxEnsureUploads];
	return _uploads.get();
}

- (void)rgfxSetTileWidth:(NSUInteger)width height:(NSUInteger)height
{
	_tileWidth = width;
	_tileHeight = height;
}

- (instancetype)initWithEncoder:(RgfxEncoder *)enc
                        emitEnd:(BOOL)emitEnd
                         device:(id<MTLDevice>)device
{
	self = [super init];
	if (self) {
		_enc = enc;
		_emitEnd = emitEnd;
		_device = device;
		_traceId = RgfxNextTraceObjectId();
		_meshes = [(id)device respondsToSelector:@selector(rgfxMakesMeshPipelines)] &&
		          [(id<RgfxMeshPipelineDevice>)device rgfxMakesMeshPipelines];
	}
	return self;
}

- (void)rgfxSetCommandBuffer:(id<MTLCommandBuffer>)commandBuffer
{
	_commandBuffer = commandBuffer;
	_commandBufferHold = commandBuffer;
}

// An encoder let go without its end ends the process with Metal's words, as Metal does on the M3
// Max, the AMD 5300M and the Intel 630 for a blit, compute and render encoder (measured:
// oracle_cmdbuf open_release_*; docs/graphics-kext/dgpu-oracle.md, Q53): the hold of its command
// buffer, taken as the buffer makes it, goes only at its end. A parallel pass's sub-encoder is held
// by its pass to the pass's end, so one let go without its end ends the process there, as on the
// M3 (open_release_sub; the x86 Macs end it at its release).
- (void)dealloc
{
	if (_commandBufferHold != nil)
		RgfxMetalAssertionFailed("-[_MTLCommandEncoder dealloc]",
		                         @"Command encoder released without endEncoding");
}

- (void)rgfxAdoptSegment:(std::unique_ptr<RgfxEncoder>)segment
{
	_segment = std::move(segment);
	_enc = _segment.get();
}

- (RgfxEncoder *)rgfxSegment
{
	return _segment.get();
}

// The command buffer that made the encoder, as Metal's encoders answer it (SPI, sent by MPS and
// SkyLight). A parallel pass's sub-encoder answers its pass's buffer: Metal's answers a buffer of
// its own on the same queue (measured on the M3 Max), which the bundle does not make.
- (id<MTLCommandBuffer>)commandBuffer
{
	return _commandBuffer;
}

// The encoder's trace id (RgfxInterop.h).
- (uint64_t)globalTraceObjectID
{
	return _traceId;
}

RGFX_LOG_UNRECOGNIZED

- (id<MTLDevice>)device
{
	return _device;
}
- (NSString *)label
{
	return _encLabel;
}
- (void)setLabel:(NSString *)label
{
	_encLabel = [label copy];
}
- (void)insertDebugSignpost:(NSString *)string
{
#if defined(REIMS_QA_DRAW_LABELS)
	if (qaDrawLabelsEnabled())
		_qaSignpost = [string copy];
#else
	(void)string;
#endif
}
- (void)pushDebugGroup:(NSString *)string
{
#if defined(REIMS_QA_DRAW_LABELS)
	if (qaDrawLabelsEnabled()) {
		if (!_qaGroups)
			_qaGroups = [NSMutableArray array];
		[_qaGroups addObject:[string copy] ?: @""];
	}
#else
	(void)string;
#endif
}
- (void)popDebugGroup
{
#if defined(REIMS_QA_DRAW_LABELS)
	if (_qaGroups.count)
		[_qaGroups removeLastObject];
#endif
}

- (void)endEncoding
{
	if (_emitEnd)
		_enc->endEncoder();
	_vertexSurfaces.clear();
	_fragmentSurfaces.clear();
	_objectSurfaces.clear();
	_meshSurfaces.clear();
	_hasWritableSurface = NO;
	// What is left of its run of the inline bytes' chunk, for the buffer's next encoder.
	if (_uploads != nullptr)
		_uploads->release(_uploadCursor);
	// Last: the buffer may go with it, and its RgfxEncoder with it.
	_commandBufferHold = nil;
}

// --- state -------------------------------------------------------------------

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState
{
	if (pipelineState != _pipeline) {
		_pipeline = pipelineState;
		if ([(id)pipelineState isKindOfClass:[RgfxRenderPipelineState class]])
			_air = [(RgfxRenderPipelineState *)pipelineState rgfxStageArguments];
		else
			_air = {};
		if (_hasWritableSurface) {
			_vertexSurfaces.pipelineChanged();
			_fragmentSurfaces.pipelineChanged();
			_objectSurfaces.pipelineChanged();
			_meshSurfaces.pipelineChanged();
		}
	}
	_enc->renderSetRenderPipelineState(rgfxNamed(_enc, pipelineState));
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState
{
	_enc->renderSetDepthStencilState(rgfxNamed(_enc, depthStencilState));
}
- (void)setViewport:(MTLViewport)viewport
{
	_enc->renderSetViewport(viewport.originX, viewport.originY, viewport.width, viewport.height,
	                        viewport.znear, viewport.zfar);
}
- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count
{
	RgfxInlineArray<RgfxViewportElem, kRgfxStackViewports> elems(count);
	for (NSUInteger i = 0; i < count; i++) {
		elems[i].origin_x_bits = f64bits(viewports[i].originX);
		elems[i].origin_y_bits = f64bits(viewports[i].originY);
		elems[i].width_bits = f64bits(viewports[i].width);
		elems[i].height_bits = f64bits(viewports[i].height);
		elems[i].znear_bits = f64bits(viewports[i].znear);
		elems[i].zfar_bits = f64bits(viewports[i].zfar);
	}
	_enc->renderSetViewports(elems.data_or_null(count), static_cast<uint32_t>(count));
}
- (void)setScissorRect:(MTLScissorRect)rect
{
	_enc->renderSetScissorRect(rect.x, rect.y, rect.width, rect.height);
}
- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count
{
	RgfxInlineArray<RgfxScissorRectElem, kRgfxStackViewports> elems(count);
	for (NSUInteger i = 0; i < count; i++) {
		elems[i].x = scissorRects[i].x;
		elems[i].y = scissorRects[i].y;
		elems[i].width = scissorRects[i].width;
		elems[i].height = scissorRects[i].height;
	}
	_enc->renderSetScissorRects(elems.data_or_null(count), static_cast<uint32_t>(count));
}
- (void)setCullMode:(MTLCullMode)cullMode
{
	_enc->renderSetCullMode(static_cast<uint64_t>(cullMode));
}
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding
{
	_enc->renderSetFrontFacingWinding(static_cast<uint64_t>(frontFacingWinding));
}
- (void)setDepthCleared
{
}
- (void)setStencilCleared
{
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode
{
	_enc->renderSetTriangleFillMode(static_cast<uint64_t>(fillMode));
}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode
{
	_enc->renderSetDepthClipModeSpi(static_cast<uint64_t>(depthClipMode));
}
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp
{
	_enc->renderSetDepthBias(depthBias, slopeScale, clamp);
}
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha
{
	_enc->renderSetBlendColor(red, green, blue, alpha);
}
- (void)setStencilReferenceValue:(uint32_t)referenceValue
{
	_enc->renderSetStencilReferenceValues(referenceValue, referenceValue);
}
- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue
                   backReferenceValue:(uint32_t)backReferenceValue
{
	_enc->renderSetStencilReferenceValues(frontReferenceValue, backReferenceValue);
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset
{
	_enc->renderSetVisibilityResultMode(static_cast<uint64_t>(mode), offset);
}
- (void)setVertexAmplificationCount:(NSUInteger)count
                       viewMappings:(const MTLVertexAmplificationViewMapping *)viewMappings
{
	uint32_t n = viewMappings != nullptr ? static_cast<uint32_t>(count) : 0;
	std::vector<RgfxViewMapping> elems(n);
	for (uint32_t i = 0; i < n; i++) {
		elems[i].viewport_array_index_offset = viewMappings[i].viewportArrayIndexOffset;
		elems[i].render_target_array_index_offset = viewMappings[i].renderTargetArrayIndexOffset;
	}
	_enc->renderSetVertexAmplificationCount(elems.empty() ? nullptr : elems.data(), n);
}

// --- store actions -----------------------------------------------------------

- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex
{
	_enc->renderSetColorStoreAction(static_cast<uint64_t>(storeAction), colorAttachmentIndex);
}
- (void)setDepthStoreAction:(MTLStoreAction)storeAction
{
	_enc->renderSetDepthStoreAction(static_cast<uint64_t>(storeAction));
}
- (void)setStencilStoreAction:(MTLStoreAction)storeAction
{
	_enc->renderSetStencilStoreAction(static_cast<uint64_t>(storeAction));
}
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions
                           atIndex:(NSUInteger)colorAttachmentIndex
{
	_enc->renderSetColorStoreActionOptions(static_cast<uint64_t>(storeActionOptions),
	                                       colorAttachmentIndex);
}
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions
{
	_enc->renderSetStencilStoreActionOptions(static_cast<uint64_t>(storeActionOptions));
}
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions
{
	_enc->renderSetDepthStoreActionOptions(static_cast<uint64_t>(storeActionOptions));
}

// --- vertex bindings ---------------------------------------------------------

- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	_enc->renderSetVertexBuffer(rgfxBinds(_enc, buffer), offset, index);
}
- (void)setVertexBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	_enc->renderSetVertexBufferOffset(offset, index);
}
- (void)setVertexBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
                 offsets:(const NSUInteger *)offsets
               withRange:(NSRange)range
{
	RgfxInlineArray<RgfxBufferBinding, kRgfxStackBuffers> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		b[i].buffer_obj_id = rgfxBinds(_enc, buffers[i]);
		b[i].offset = offsets[i];
	}
	_enc->renderSetVertexBuffers(range.location, b.data_or_null(range.length),
	                             static_cast<uint32_t>(range.length));
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index
{
	RgfxBufferStrideBinding e = {};
	e.buffer_obj_id = rgfxBinds(_enc, buffer);
	e.offset = offset;
	e.stride = stride;
	_enc->renderSetVertexBuffersAttributeStrides(index, &e, 1);
}
- (void)setVertexBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
                 offsets:(const NSUInteger *)offsets
        attributeStrides:(const NSUInteger *)strides
               withRange:(NSRange)range
{
	RgfxInlineArray<RgfxBufferStrideBinding, kRgfxStackBuffers> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		b[i].buffer_obj_id = rgfxBinds(_enc, buffers[i]);
		b[i].offset = offsets[i];
		b[i].stride = strides[i];
	}
	_enc->renderSetVertexBuffersAttributeStrides(range.location, b.data_or_null(range.length),
	                                             static_cast<uint32_t>(range.length));
}
- (void)setVertexBufferOffset:(NSUInteger)offset
              attributeStride:(NSUInteger)stride
                      atIndex:(NSUInteger)index
{
	_enc->renderSetVertexBufferOffsetAttributeStride(offset, stride, index);
}
- (void)setVertexTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	bool overSurface = false;
	RgfxTextureBinding e = {};
	e.texture_obj_id = rgfxBinds(_enc, texture, &overSurface);
	_vertexSurfaces.bind(index, texture, overSurface);
	if (__builtin_expect(overSurface || _hasWritableSurface, 0))
		[self rgfxRefreshWritableSurface];
	_enc->renderSetVertexTextures(index, &e, 1);
}
- (void)setVertexTextures:(const id<MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range
{
	RgfxInlineArray<RgfxTextureBinding, kRgfxStackTextures> t(range.length);
	bool anySurface = false;
	for (NSUInteger i = 0; i < range.length; i++) {
		bool overSurface = false;
		t[i].texture_obj_id = rgfxBinds(_enc, textures[i], &overSurface);
		_vertexSurfaces.bind(range.location + i, textures[i], overSurface);
		anySurface |= overSurface;
	}
	if (__builtin_expect(anySurface || _hasWritableSurface, 0))
		[self rgfxRefreshWritableSurface];
	_enc->renderSetVertexTextures(range.location, t.data_or_null(range.length),
	                              static_cast<uint32_t>(range.length));
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
	RgfxSamplerBinding e = {};
	e.sampler_obj_id = rgfxNamed(_enc, sampler);
	_enc->renderSetVertexSamplerStates(index, &e, 1);
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers
                     withRange:(NSRange)range
{
	RgfxInlineArray<RgfxSamplerBinding, kRgfxStackSamplers> s(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		s[i].sampler_obj_id = rgfxNamed(_enc, samplers[i]);
	}
	_enc->renderSetVertexSamplerStates(range.location, s.data_or_null(range.length),
	                                   static_cast<uint32_t>(range.length));
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)sampler
                  lodMinClamp:(float)lodMinClamp
                  lodMaxClamp:(float)lodMaxClamp
                      atIndex:(NSUInteger)index
{
	RgfxSamplerLodBinding e = {};
	e.sampler_obj_id = rgfxNamed(_enc, sampler);
	std::memcpy(&e.lod_min_clamp_bits, &lodMinClamp, 4);
	std::memcpy(&e.lod_max_clamp_bits, &lodMaxClamp, 4);
	_enc->renderSetVertexSamplerStatesLodClamps(index, &e, 1);
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers
                  lodMinClamps:(const float *)lodMinClamps
                  lodMaxClamps:(const float *)lodMaxClamps
                     withRange:(NSRange)range
{
	RgfxInlineArray<RgfxSamplerLodBinding, kRgfxStackSamplers> s(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		s[i].sampler_obj_id = rgfxNamed(_enc, samplers[i]);
		std::memcpy(&s[i].lod_min_clamp_bits, &lodMinClamps[i], 4);
		std::memcpy(&s[i].lod_max_clamp_bits, &lodMaxClamps[i], 4);
	}
	_enc->renderSetVertexSamplerStatesLodClamps(range.location, s.data_or_null(range.length),
	                                            static_cast<uint32_t>(range.length));
}

// --- fragment bindings -------------------------------------------------------

- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	_enc->renderSetFragmentBuffer(rgfxBinds(_enc, buffer), offset, index);
}
- (void)setFragmentBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	_enc->renderSetFragmentBufferOffset(offset, index);
}
- (void)setFragmentBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
                   offsets:(const NSUInteger *)offsets
                 withRange:(NSRange)range
{
	RgfxInlineArray<RgfxBufferBinding, kRgfxStackBuffers> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		b[i].buffer_obj_id = rgfxBinds(_enc, buffers[i]);
		b[i].offset = offsets[i];
	}
	_enc->renderSetFragmentBuffers(range.location, b.data_or_null(range.length),
	                               static_cast<uint32_t>(range.length));
}
- (void)setFragmentTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	bool overSurface = false;
	const uint64_t obj = rgfxBinds(_enc, texture, &overSurface);
	_fragmentSurfaces.bind(index, texture, overSurface);
	if (__builtin_expect(overSurface || _hasWritableSurface, 0))
		[self rgfxRefreshWritableSurface];
	_enc->renderSetFragmentTexture(obj, index);
}
- (void)setFragmentTextures:(const id<MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range
{
	RgfxInlineArray<RgfxTextureBinding, kRgfxStackTextures> t(range.length);
	bool anySurface = false;
	for (NSUInteger i = 0; i < range.length; i++) {
		bool overSurface = false;
		t[i].texture_obj_id = rgfxBinds(_enc, textures[i], &overSurface);
		_fragmentSurfaces.bind(range.location + i, textures[i], overSurface);
		anySurface |= overSurface;
	}
	if (__builtin_expect(anySurface || _hasWritableSurface, 0))
		[self rgfxRefreshWritableSurface];
	_enc->renderSetFragmentTextures(range.location, t.data_or_null(range.length),
	                                static_cast<uint32_t>(range.length));
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
	RgfxSamplerBinding e = {};
	e.sampler_obj_id = rgfxNamed(_enc, sampler);
	_enc->renderSetFragmentSamplerStates(index, &e, 1);
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers
                       withRange:(NSRange)range
{
	RgfxInlineArray<RgfxSamplerBinding, kRgfxStackSamplers> s(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		s[i].sampler_obj_id = rgfxNamed(_enc, samplers[i]);
	}
	_enc->renderSetFragmentSamplerStates(range.location, s.data_or_null(range.length),
	                                     static_cast<uint32_t>(range.length));
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)sampler
                    lodMinClamp:(float)lodMinClamp
                    lodMaxClamp:(float)lodMaxClamp
                        atIndex:(NSUInteger)index
{
	RgfxSamplerLodBinding e = {};
	e.sampler_obj_id = rgfxNamed(_enc, sampler);
	std::memcpy(&e.lod_min_clamp_bits, &lodMinClamp, 4);
	std::memcpy(&e.lod_max_clamp_bits, &lodMaxClamp, 4);
	_enc->renderSetFragmentSamplerStatesLodClamps(index, &e, 1);
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers
                    lodMinClamps:(const float *)lodMinClamps
                    lodMaxClamps:(const float *)lodMaxClamps
                       withRange:(NSRange)range
{
	RgfxInlineArray<RgfxSamplerLodBinding, kRgfxStackSamplers> s(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		s[i].sampler_obj_id = rgfxNamed(_enc, samplers[i]);
		std::memcpy(&s[i].lod_min_clamp_bits, &lodMinClamps[i], 4);
		std::memcpy(&s[i].lod_max_clamp_bits, &lodMaxClamps[i], 4);
	}
	_enc->renderSetFragmentSamplerStatesLodClamps(range.location, s.data_or_null(range.length),
	                                             static_cast<uint32_t>(range.length));
}

// --- tile bindings -----------------------------------------------------------

- (void)setTileBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	RgfxBufferBinding e = {};
	e.buffer_obj_id = rgfxBinds(_enc, buffer);
	e.offset = offset;
	_enc->renderSetTileBuffers(index, &e, 1);
}
- (void)setTileBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	_enc->renderSetTileBufferOffset(offset, index);
}
- (void)setTileBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
               offsets:(const NSUInteger *)offsets
             withRange:(NSRange)range
{
	RgfxInlineArray<RgfxBufferBinding, kRgfxStackBuffers> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		b[i].buffer_obj_id = rgfxBinds(_enc, buffers[i]);
		b[i].offset = offsets[i];
	}
	_enc->renderSetTileBuffers(range.location, b.data_or_null(range.length),
	                           static_cast<uint32_t>(range.length));
}
- (void)setTileTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	RgfxTextureBinding e = {};
	e.texture_obj_id = rgfxBinds(_enc, texture);
	_enc->renderSetTileTextures(index, &e, 1);
}
- (void)setTileTextures:(const id<MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range
{
	RgfxInlineArray<RgfxTextureBinding, kRgfxStackTextures> t(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		t[i].texture_obj_id = rgfxBinds(_enc, textures[i]);
	}
	_enc->renderSetTileTextures(range.location, t.data_or_null(range.length),
	                            static_cast<uint32_t>(range.length));
}
- (void)setTileSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
	RgfxSamplerBinding e = {};
	e.sampler_obj_id = rgfxNamed(_enc, sampler);
	_enc->renderSetTileSamplerStates(index, &e, 1);
}
- (void)setTileSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers withRange:(NSRange)range
{
	RgfxInlineArray<RgfxSamplerBinding, kRgfxStackSamplers> s(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		s[i].sampler_obj_id = rgfxNamed(_enc, samplers[i]);
	}
	_enc->renderSetTileSamplerStates(range.location, s.data_or_null(range.length),
	                                 static_cast<uint32_t>(range.length));
}
- (void)setTileSamplerState:(id<MTLSamplerState>)sampler
                lodMinClamp:(float)lodMinClamp
                lodMaxClamp:(float)lodMaxClamp
                    atIndex:(NSUInteger)index
{
	RgfxSamplerLodBinding e = {};
	e.sampler_obj_id = rgfxNamed(_enc, sampler);
	std::memcpy(&e.lod_min_clamp_bits, &lodMinClamp, 4);
	std::memcpy(&e.lod_max_clamp_bits, &lodMaxClamp, 4);
	_enc->renderSetTileSamplerStatesLodClamps(index, &e, 1);
}
- (void)setTileSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers
                lodMinClamps:(const float *)lodMinClamps
                lodMaxClamps:(const float *)lodMaxClamps
                   withRange:(NSRange)range
{
	RgfxInlineArray<RgfxSamplerLodBinding, kRgfxStackSamplers> s(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		s[i].sampler_obj_id = rgfxNamed(_enc, samplers[i]);
		std::memcpy(&s[i].lod_min_clamp_bits, &lodMinClamps[i], 4);
		std::memcpy(&s[i].lod_max_clamp_bits, &lodMaxClamps[i], 4);
	}
	_enc->renderSetTileSamplerStatesLodClamps(range.location, s.data_or_null(range.length),
	                                         static_cast<uint32_t>(range.length));
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length
                            offset:(NSUInteger)offset
                           atIndex:(NSUInteger)index
{
	_enc->renderSetThreadgroupMemoryLength(length, offset, index);
}
- (void)dispatchThreadsPerTile:(MTLSize)threadsPerTile
{
	_enc->renderDispatchThreadsPerTile(threadsPerTile.width, threadsPerTile.height,
	                                   threadsPerTile.depth);
}

// --- tessellation ------------------------------------------------------------

- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer
                             offset:(NSUInteger)offset
                     instanceStride:(NSUInteger)instanceStride
{
	_enc->renderSetTessellationFactorBuffer(rgfxReads(_enc, buffer), offset, instanceStride);
}
- (void)setTessellationFactorScale:(float)scale
{
	_enc->renderSetTessellationFactorScale(scale);
}

// --- draws -------------------------------------------------------------------

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
{
	[self rgfxNoteDrawWrites];
	_enc->renderDrawPrimitives(static_cast<uint64_t>(primitiveType), vertexStart, vertexCount);
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
{
	[self rgfxNoteDrawWrites];
	_enc->renderDrawPrimitivesInstances(static_cast<uint64_t>(primitiveType), vertexStart,
	                                    vertexCount, instanceCount);
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance
{
	[self rgfxNoteDrawWrites];
	_enc->renderDrawPrimitivesBase(static_cast<uint64_t>(primitiveType), vertexStart, vertexCount,
	                               instanceCount, baseInstance);
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
        indirectBuffer:(id<MTLBuffer>)indirectBuffer
  indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	[self rgfxNoteDrawWrites];
	_enc->renderDrawPrimitivesIndirect(static_cast<uint64_t>(primitiveType),
	                                   rgfxReads(_enc, indirectBuffer), indirectBufferOffset);
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
{
	[self rgfxNoteDrawWrites];
	_enc->renderDrawIndexedPrimitives(static_cast<uint64_t>(primitiveType), indexCount,
	                                  static_cast<uint64_t>(indexType), rgfxReads(_enc, indexBuffer),
	                                  indexBufferOffset);
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
{
	[self rgfxNoteDrawWrites];
	_enc->renderDrawIndexedPrimitivesInstances(static_cast<uint64_t>(primitiveType), indexCount,
	                                           static_cast<uint64_t>(indexType), rgfxReads(_enc, indexBuffer),
	                                           indexBufferOffset, instanceCount);
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance
{
	[self rgfxNoteDrawWrites];
	_enc->renderDrawIndexedPrimitivesBase(static_cast<uint64_t>(primitiveType), indexCount,
	                                      static_cast<uint64_t>(indexType), rgfxReads(_enc, indexBuffer),
	                                      indexBufferOffset, instanceCount,
	                                      static_cast<int64_t>(baseVertex), baseInstance);
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
               indirectBuffer:(id<MTLBuffer>)indirectBuffer
         indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	[self rgfxNoteDrawWrites];
	_enc->renderDrawIndexedPrimitivesIndirect(static_cast<uint64_t>(primitiveType),
	                                          static_cast<uint64_t>(indexType), rgfxReads(_enc, indexBuffer),
	                                          indexBufferOffset, rgfxReads(_enc, indirectBuffer),
	                                          indirectBufferOffset);
}

// --- patches -----------------------------------------------------------------

- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
                patchStart:(NSUInteger)patchStart
                patchCount:(NSUInteger)patchCount
          patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
             instanceCount:(NSUInteger)instanceCount
              baseInstance:(NSUInteger)baseInstance
{
	[self rgfxNoteDrawWrites];
	_enc->renderDrawPatches(numberOfPatchControlPoints, patchStart, patchCount,
	                        rgfxReads(_enc, patchIndexBuffer), patchIndexBufferOffset, instanceCount,
	                        baseInstance);
}
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
          patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
            indirectBuffer:(id<MTLBuffer>)indirectBuffer
      indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	[self rgfxNoteDrawWrites];
	_enc->renderDrawPatchesIndirect(numberOfPatchControlPoints, rgfxReads(_enc, patchIndexBuffer),
	                                patchIndexBufferOffset, rgfxReads(_enc, indirectBuffer),
	                                indirectBufferOffset);
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                     patchStart:(NSUInteger)patchStart
                     patchCount:(NSUInteger)patchCount
               patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
         patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
        controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
  controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
                  instanceCount:(NSUInteger)instanceCount
                   baseInstance:(NSUInteger)baseInstance
{
	[self rgfxNoteDrawWrites];
	_enc->renderDrawIndexedPatches(numberOfPatchControlPoints, patchStart, patchCount,
	                               rgfxReads(_enc, patchIndexBuffer), patchIndexBufferOffset,
	                               rgfxReads(_enc, controlPointIndexBuffer),
	                               controlPointIndexBufferOffset, instanceCount, baseInstance);
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
               patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
         patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
        controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
  controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
                 indirectBuffer:(id<MTLBuffer>)indirectBuffer
           indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	[self rgfxNoteDrawWrites];
	_enc->renderDrawIndexedPatchesIndirect(numberOfPatchControlPoints, rgfxReads(_enc, patchIndexBuffer),
	                                       patchIndexBufferOffset, rgfxReads(_enc, controlPointIndexBuffer),
	                                       controlPointIndexBufferOffset, rgfxReads(_enc, indirectBuffer),
	                                       indirectBufferOffset);
}

// --- fences / residency / ICB ------------------------------------------------

- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages
{
	_enc->renderUpdateFence(rgfxNamed(_enc, fence), static_cast<uint64_t>(stages));
}
- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages
{
	_enc->renderWaitForFence(rgfxNamed(_enc, fence), static_cast<uint64_t>(stages));
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage
{
	RgfxResourceBinding e = {};
	e.obj_id = rgfxUses(_enc, resource, usage);
	e.kind = rgfxResourceKind(resource);
	rgfxNoteResident(_vertexSurfaces, resource, usage);
	rgfxNoteResident(_fragmentSurfaces, resource, usage);
	rgfxNoteResident(_objectSurfaces, resource, usage);
	rgfxNoteResident(_meshSurfaces, resource, usage);
	if (usage & MTLResourceUsageWrite)
		[self rgfxRefreshWritableSurface];
	_enc->renderUseResources(&e, 1, static_cast<uint64_t>(usage));
}
- (void)useResources:(const id<MTLResource> __nonnull[__nonnull])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage
{
	std::vector<RgfxResourceBinding> r(count);
	for (NSUInteger i = 0; i < count; i++) {
		r[i].obj_id = rgfxUses(_enc, resources[i], usage);
		r[i].kind = rgfxResourceKind(resources[i]);
		rgfxNoteResident(_vertexSurfaces, resources[i], usage);
		rgfxNoteResident(_fragmentSurfaces, resources[i], usage);
		rgfxNoteResident(_objectSurfaces, resources[i], usage);
		rgfxNoteResident(_meshSurfaces, resources[i], usage);
	}
	if (usage & MTLResourceUsageWrite)
		[self rgfxRefreshWritableSurface];
	_enc->renderUseResources(r.empty() ? nullptr : r.data(), static_cast<uint32_t>(count),
	                         static_cast<uint64_t>(usage));
}
- (void)useResource:(id<MTLResource>)resource
              usage:(MTLResourceUsage)usage
             stages:(MTLRenderStages)stages
{
	RgfxResourceBinding e = {};
	e.obj_id = rgfxUses(_enc, resource, usage);
	e.kind = rgfxResourceKind(resource);
	if (stages & MTLRenderStageVertex)
		rgfxNoteResident(_vertexSurfaces, resource, usage);
	if (stages & MTLRenderStageFragment)
		rgfxNoteResident(_fragmentSurfaces, resource, usage);
	if (stages & MTLRenderStageObject)
		rgfxNoteResident(_objectSurfaces, resource, usage);
	if (stages & MTLRenderStageMesh)
		rgfxNoteResident(_meshSurfaces, resource, usage);
	if (usage & MTLResourceUsageWrite)
		[self rgfxRefreshWritableSurface];
	_enc->renderUseResourcesStages(&e, 1, static_cast<uint64_t>(usage),
	                               static_cast<uint64_t>(stages));
}
- (void)useResources:(const id<MTLResource> __nonnull[__nonnull])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage
              stages:(MTLRenderStages)stages
{
	std::vector<RgfxResourceBinding> r(count);
	for (NSUInteger i = 0; i < count; i++) {
		r[i].obj_id = rgfxUses(_enc, resources[i], usage);
		r[i].kind = rgfxResourceKind(resources[i]);
		if (stages & MTLRenderStageVertex)
			rgfxNoteResident(_vertexSurfaces, resources[i], usage);
		if (stages & MTLRenderStageFragment)
			rgfxNoteResident(_fragmentSurfaces, resources[i], usage);
		if (stages & MTLRenderStageObject)
			rgfxNoteResident(_objectSurfaces, resources[i], usage);
		if (stages & MTLRenderStageMesh)
			rgfxNoteResident(_meshSurfaces, resources[i], usage);
	}
	if (usage & MTLResourceUsageWrite)
		[self rgfxRefreshWritableSurface];
	_enc->renderUseResourcesStages(r.empty() ? nullptr : r.data(), static_cast<uint32_t>(count),
	                               static_cast<uint64_t>(usage), static_cast<uint64_t>(stages));
}
- (void)useHeap:(id<MTLHeap>)heap
{
	RgfxHeapBinding e = {};
	e.heap_obj_id = rgfxNamed(_enc, heap);
	_enc->renderUseHeaps(&e, 1);
}
- (void)useHeaps:(const id<MTLHeap> __nonnull[__nonnull])heaps count:(NSUInteger)count
{
	std::vector<RgfxHeapBinding> h(count);
	for (NSUInteger i = 0; i < count; i++) {
		h[i].heap_obj_id = rgfxNamed(_enc, heaps[i]);
	}
	_enc->renderUseHeaps(h.empty() ? nullptr : h.data(), static_cast<uint32_t>(count));
}
- (void)useHeap:(id<MTLHeap>)heap stages:(MTLRenderStages)stages
{
	RgfxHeapBinding e = {};
	e.heap_obj_id = rgfxNamed(_enc, heap);
	_enc->renderUseHeapsStages(&e, 1, static_cast<uint64_t>(stages));
}
- (void)useHeaps:(const id<MTLHeap> __nonnull[__nonnull])heaps
           count:(NSUInteger)count
          stages:(MTLRenderStages)stages
{
	std::vector<RgfxHeapBinding> h(count);
	for (NSUInteger i = 0; i < count; i++) {
		h[i].heap_obj_id = rgfxNamed(_enc, heaps[i]);
	}
	_enc->renderUseHeapsStages(h.empty() ? nullptr : h.data(), static_cast<uint32_t>(count),
	                           static_cast<uint64_t>(stages));
}
// The range within the buffer's commands (RgfxIcbClamp): past its size a Mac draws part of it,
// faults or draws nothing, and the lane draws the commands it has.
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                      withRange:(NSRange)executionRange
{
	executionRange = RgfxIcbClamp(indirectCommandBuffer, executionRange);
	_enc->renderExecuteCommandsInBuffer(rgfxNamed(_enc, indirectCommandBuffer), executionRange.location,
	                                    executionRange.length);
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandbuffer
                 indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer
           indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	_enc->renderExecuteCommandsIndirect(rgfxNamed(_enc, indirectCommandbuffer), rgfxReads(_enc, indirectRangeBuffer),
	                                    indirectBufferOffset);
}

// --- inline bytes ------------------------------------------------------------
// The wire carries no inline constant data: the bytes go to an upload chunk of the command
// buffer's (RgfxUploads.h), which is bound as a buffer at their offset there.

- (void)setVertexBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t offset = 0;
	if (rgfxPutBytes([self rgfxUploadsArena], _uploadCursor, bytes, length, &buffer, &offset))
		_enc->renderSetVertexUpload(rgfxBinds(_enc, buffer), offset, index);
}
- (void)setVertexBytes:(const void *)bytes
                length:(NSUInteger)length
       attributeStride:(NSUInteger)stride
               atIndex:(NSUInteger)index
{
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t offset = 0;
	if (rgfxPutBytes([self rgfxUploadsArena], _uploadCursor, bytes, length, &buffer, &offset))
		[self setVertexBuffer:buffer offset:offset attributeStride:stride atIndex:index];
}
- (void)setFragmentBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
	_enc->renderSetFragmentBytes(bytes, length, index);
}
- (void)setTileBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t offset = 0;
	if (rgfxPutBytes([self rgfxUploadsArena], _uploadCursor, bytes, length, &buffer, &offset))
		[self setTileBuffer:buffer offset:offset atIndex:index];
}

// --- barriers ------------------------------------------------------------------

- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
                   afterStages:(MTLRenderStages)after
                  beforeStages:(MTLRenderStages)before
{
	_enc->renderMemoryBarrierWithScope(static_cast<uint64_t>(scope), static_cast<uint64_t>(after),
	                                   static_cast<uint64_t>(before));
}

// The wire's render barrier names scopes, not resources: the barrier covers the scope of every
// kind among `resources` (buffers; textures, which also covers them as render targets), a
// superset of the resources, so everything that waited on them still waits.
- (void)memoryBarrierWithResources:(const id<MTLResource> __nonnull[__nonnull])resources
                             count:(NSUInteger)count
                       afterStages:(MTLRenderStages)after
                      beforeStages:(MTLRenderStages)before
{
	MTLBarrierScope scope = 0;
	for (NSUInteger i = 0; i < count; i++) {
		if ([resources[i] conformsToProtocol:@protocol(MTLTexture)])
			scope |= MTLBarrierScopeTextures | MTLBarrierScopeRenderTargets;
		else
			scope |= MTLBarrierScopeBuffers;
	}
	if (scope != 0)
		[self memoryBarrierWithScope:scope afterStages:after beforeStages:before];
}

// What the deprecated texture barrier is: the render targets' writes before later fragment reads.
- (void)textureBarrier
{
	[self memoryBarrierWithScope:MTLBarrierScopeRenderTargets
	                 afterStages:MTLRenderStageFragment
	                beforeStages:MTLRenderStageFragment];
}

// --- the pass's tile size --------------------------------------------------------
// The pass descriptor's, where it named one; where it left the choice to the device, which
// size the host GPU picks is not on the wire: answered 0 and logged.

- (NSUInteger)tileWidth
{
	if (_tileWidth == 0)
		RGFX_UNSUPPORTED("the device's own tile size (no host query on the wire)");
	return _tileWidth;
}
- (NSUInteger)tileHeight
{
	if (_tileHeight == 0)
		RGFX_UNSUPPORTED("the device's own tile size (no host query on the wire)");
	return _tileHeight;
}

// --- unsupported: the device answers NO for these features -----------------------
// A nil or default argument asks for nothing, so it is exact; any other is logged and dropped.

- (void)setDepthTestMinBound:(float)minBound maxBound:(float)maxBound
{
	if (minBound != 0.0f || maxBound != 1.0f)
		RGFX_UNSUPPORTED("depth bounds testing (no op on the wire)");
}
- (void)setColorAttachmentMap:(nullable MTLLogicalToPhysicalColorAttachmentMap *)mapping
{
	if (mapping != nil)
		RGFX_UNSUPPORTED("color attachment mapping (no op on the wire)");
}
// Waits for every encoder made before this one on the queue (QUEUE BARRIERS), whatever the
// stages: once is enough, as no earlier encoder is added after.
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages
{
	(void)afterQueueStages;
	(void)beforeStages;
}
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier
{
	RGFX_UNSUPPORTED("counter sampling");
}

// --- mesh shading ----------------------------------------------------------------------------
// The object and mesh stages' bindings and the mesh draws, where the host makes mesh pipelines
// (RGFX_FEATURE_MESH_PIPELINES; `_meshes`). Where it makes none, no mesh pipeline can be made
// (newRenderPipelineStateWithMeshDescriptor: refuses), so these draw nothing, and a host without
// the feature is sent none of them. A mesh draw notes the writes of the object, mesh and fragment
// stages' bound IOSurface textures, as a vertex draw notes its stages' (rgfxNoteDrawWrites).

- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
    threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
      threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup
{
	if (!_meshes) {
		RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	[self rgfxNoteDrawWrites];
	const uint64_t grid[3] = {threadgroupsPerGrid.width, threadgroupsPerGrid.height,
	                          threadgroupsPerGrid.depth};
	const uint64_t object[3] = {threadsPerObjectThreadgroup.width,
	                            threadsPerObjectThreadgroup.height,
	                            threadsPerObjectThreadgroup.depth};
	const uint64_t mesh[3] = {threadsPerMeshThreadgroup.width, threadsPerMeshThreadgroup.height,
	                          threadsPerMeshThreadgroup.depth};
	_enc->renderDrawMeshThreadgroups(grid, object, mesh);
}
- (void)drawMeshThreads:(MTLSize)threadsPerGrid
    threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
      threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup
{
	if (!_meshes) {
		RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	[self rgfxNoteDrawWrites];
	const uint64_t grid[3] = {threadsPerGrid.width, threadsPerGrid.height, threadsPerGrid.depth};
	const uint64_t object[3] = {threadsPerObjectThreadgroup.width,
	                            threadsPerObjectThreadgroup.height,
	                            threadsPerObjectThreadgroup.depth};
	const uint64_t mesh[3] = {threadsPerMeshThreadgroup.width, threadsPerMeshThreadgroup.height,
	                          threadsPerMeshThreadgroup.depth};
	_enc->renderDrawMeshThreads(grid, object, mesh);
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                   threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
                     threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup
{
	if (!_meshes) {
		RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	[self rgfxNoteDrawWrites];
	const uint64_t object[3] = {threadsPerObjectThreadgroup.width,
	                            threadsPerObjectThreadgroup.height,
	                            threadsPerObjectThreadgroup.depth};
	const uint64_t mesh[3] = {threadsPerMeshThreadgroup.width, threadsPerMeshThreadgroup.height,
	                          threadsPerMeshThreadgroup.depth};
	_enc->renderDrawMeshThreadgroupsIndirect(rgfxReads(_enc, indirectBuffer), indirectBufferOffset,
	                                         object, mesh);
}

- (void)setObjectBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	if (!_meshes) {
		if (buffer != nil)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxBufferBinding e = {};
	e.buffer_obj_id = rgfxBinds(_enc, buffer);
	e.offset = offset;
	_enc->renderSetObjectBuffers(index, &e, 1);
}
- (void)setObjectBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	if (!_meshes) {
		RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	_enc->renderSetObjectBufferOffset(offset, index);
}
- (void)setObjectBuffers:(const id<MTLBuffer> __nullable[__nonnull])buffers
                offsets:(const NSUInteger[__nonnull])offsets
              withRange:(NSRange)range
{
	if (!_meshes) {
		if (range.length != 0)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxInlineArray<RgfxBufferBinding, kRgfxStackBuffers> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		b[i].buffer_obj_id = rgfxBinds(_enc, buffers[i]);
		b[i].offset = offsets[i];
	}
	_enc->renderSetObjectBuffers(range.location, b.data_or_null(range.length),
	                             static_cast<uint32_t>(range.length));
}
- (void)setObjectBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
	if (!_meshes) {
		RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	_enc->renderSetObjectBytes(bytes, length, index);
}
- (void)setObjectSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
	if (!_meshes) {
		if (sampler != nil)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxSamplerBinding e = {};
	e.sampler_obj_id = rgfxNamed(_enc, sampler);
	_enc->renderSetObjectSamplerStates(index, &e, 1);
}
- (void)setObjectSamplerState:(nullable id<MTLSamplerState>)sampler
                  lodMinClamp:(float)lodMinClamp
                  lodMaxClamp:(float)lodMaxClamp
                      atIndex:(NSUInteger)index
{
	if (!_meshes) {
		if (sampler != nil)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxSamplerLodBinding e = {};
	e.sampler_obj_id = rgfxNamed(_enc, sampler);
	std::memcpy(&e.lod_min_clamp_bits, &lodMinClamp, 4);
	std::memcpy(&e.lod_max_clamp_bits, &lodMaxClamp, 4);
	_enc->renderSetObjectSamplerStatesLodClamps(index, &e, 1);
}
- (void)setObjectSamplerStates:(const id<MTLSamplerState> __nullable[__nonnull])samplers
                  lodMinClamps:(const float[__nonnull])lodMinClamps
                  lodMaxClamps:(const float[__nonnull])lodMaxClamps
                     withRange:(NSRange)range
{
	if (!_meshes) {
		if (range.length != 0)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxInlineArray<RgfxSamplerLodBinding, kRgfxStackSamplers> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		b[i].sampler_obj_id = rgfxNamed(_enc, samplers[i]);
		std::memcpy(&b[i].lod_min_clamp_bits, &lodMinClamps[i], 4);
		std::memcpy(&b[i].lod_max_clamp_bits, &lodMaxClamps[i], 4);
	}
	_enc->renderSetObjectSamplerStatesLodClamps(range.location, b.data_or_null(range.length),
	                                            static_cast<uint32_t>(range.length));
}
- (void)setObjectSamplerStates:(const id<MTLSamplerState> __nullable[__nonnull])samplers
                     withRange:(NSRange)range
{
	if (!_meshes) {
		if (range.length != 0)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxInlineArray<RgfxSamplerBinding, kRgfxStackSamplers> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++)
		b[i].sampler_obj_id = rgfxNamed(_enc, samplers[i]);
	_enc->renderSetObjectSamplerStates(range.location, b.data_or_null(range.length),
	                                   static_cast<uint32_t>(range.length));
}
- (void)setObjectTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	if (!_meshes) {
		if (texture != nil)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	bool overSurface = false;
	RgfxTextureBinding e = {};
	e.texture_obj_id = rgfxBinds(_enc, texture, &overSurface);
	_objectSurfaces.bind(index, texture, overSurface);
	if (__builtin_expect(overSurface || _hasWritableSurface, 0))
		[self rgfxRefreshWritableSurface];
	_enc->renderSetObjectTextures(index, &e, 1);
}
- (void)setObjectTextures:(const id<MTLTexture> __nullable[__nonnull])textures withRange:(NSRange)range
{
	if (!_meshes) {
		if (range.length != 0)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxInlineArray<RgfxTextureBinding, kRgfxStackTextures> t(range.length);
	bool anySurface = false;
	for (NSUInteger i = 0; i < range.length; i++) {
		bool overSurface = false;
		t[i].texture_obj_id = rgfxBinds(_enc, textures[i], &overSurface);
		_objectSurfaces.bind(range.location + i, textures[i], overSurface);
		anySurface |= overSurface;
	}
	if (__builtin_expect(anySurface || _hasWritableSurface, 0))
		[self rgfxRefreshWritableSurface];
	_enc->renderSetObjectTextures(range.location, t.data_or_null(range.length),
	                              static_cast<uint32_t>(range.length));
}
- (void)setMeshBuffer:(nullable id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	if (!_meshes) {
		if (buffer != nil)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxBufferBinding e = {};
	e.buffer_obj_id = rgfxBinds(_enc, buffer);
	e.offset = offset;
	_enc->renderSetMeshBuffers(index, &e, 1);
}
- (void)setMeshBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	if (!_meshes) {
		RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	_enc->renderSetMeshBufferOffset(offset, index);
}
- (void)setMeshBuffers:(const id<MTLBuffer> __nullable[__nonnull])buffers
                offsets:(const NSUInteger[__nonnull])offsets
              withRange:(NSRange)range
{
	if (!_meshes) {
		if (range.length != 0)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxInlineArray<RgfxBufferBinding, kRgfxStackBuffers> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		b[i].buffer_obj_id = rgfxBinds(_enc, buffers[i]);
		b[i].offset = offsets[i];
	}
	_enc->renderSetMeshBuffers(range.location, b.data_or_null(range.length),
	                           static_cast<uint32_t>(range.length));
}
- (void)setMeshBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
	if (!_meshes) {
		RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	_enc->renderSetMeshBytes(bytes, length, index);
}
- (void)setMeshSamplerState:(nullable id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
	if (!_meshes) {
		if (sampler != nil)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxSamplerBinding e = {};
	e.sampler_obj_id = rgfxNamed(_enc, sampler);
	_enc->renderSetMeshSamplerStates(index, &e, 1);
}
- (void)setMeshSamplerState:(nullable id<MTLSamplerState>)sampler
                  lodMinClamp:(float)lodMinClamp
                  lodMaxClamp:(float)lodMaxClamp
                      atIndex:(NSUInteger)index
{
	if (!_meshes) {
		if (sampler != nil)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxSamplerLodBinding e = {};
	e.sampler_obj_id = rgfxNamed(_enc, sampler);
	std::memcpy(&e.lod_min_clamp_bits, &lodMinClamp, 4);
	std::memcpy(&e.lod_max_clamp_bits, &lodMaxClamp, 4);
	_enc->renderSetMeshSamplerStatesLodClamps(index, &e, 1);
}
- (void)setMeshSamplerStates:(const id<MTLSamplerState> __nullable[__nonnull])samplers
                  lodMinClamps:(const float[__nonnull])lodMinClamps
                  lodMaxClamps:(const float[__nonnull])lodMaxClamps
                     withRange:(NSRange)range
{
	if (!_meshes) {
		if (range.length != 0)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxInlineArray<RgfxSamplerLodBinding, kRgfxStackSamplers> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		b[i].sampler_obj_id = rgfxNamed(_enc, samplers[i]);
		std::memcpy(&b[i].lod_min_clamp_bits, &lodMinClamps[i], 4);
		std::memcpy(&b[i].lod_max_clamp_bits, &lodMaxClamps[i], 4);
	}
	_enc->renderSetMeshSamplerStatesLodClamps(range.location, b.data_or_null(range.length),
	                                          static_cast<uint32_t>(range.length));
}
- (void)setMeshSamplerStates:(const id<MTLSamplerState> __nullable[__nonnull])samplers
                     withRange:(NSRange)range
{
	if (!_meshes) {
		if (range.length != 0)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxInlineArray<RgfxSamplerBinding, kRgfxStackSamplers> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++)
		b[i].sampler_obj_id = rgfxNamed(_enc, samplers[i]);
	_enc->renderSetMeshSamplerStates(range.location, b.data_or_null(range.length),
	                                 static_cast<uint32_t>(range.length));
}
- (void)setMeshTexture:(nullable id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	if (!_meshes) {
		if (texture != nil)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	bool overSurface = false;
	RgfxTextureBinding e = {};
	e.texture_obj_id = rgfxBinds(_enc, texture, &overSurface);
	_meshSurfaces.bind(index, texture, overSurface);
	if (__builtin_expect(overSurface || _hasWritableSurface, 0))
		[self rgfxRefreshWritableSurface];
	_enc->renderSetMeshTextures(index, &e, 1);
}
- (void)setMeshTextures:(const id<MTLTexture> __nullable[__nonnull])textures withRange:(NSRange)range
{
	if (!_meshes) {
		if (range.length != 0)
			RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	RgfxInlineArray<RgfxTextureBinding, kRgfxStackTextures> t(range.length);
	bool anySurface = false;
	for (NSUInteger i = 0; i < range.length; i++) {
		bool overSurface = false;
		t[i].texture_obj_id = rgfxBinds(_enc, textures[i], &overSurface);
		_meshSurfaces.bind(range.location + i, textures[i], overSurface);
		anySurface |= overSurface;
	}
	if (__builtin_expect(anySurface || _hasWritableSurface, 0))
		[self rgfxRefreshWritableSurface];
	_enc->renderSetMeshTextures(range.location, t.data_or_null(range.length),
	                            static_cast<uint32_t>(range.length));
}

- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index
{
	if (!_meshes) {
		RGFX_UNSUPPORTED(kNoMeshes);
		return;
	}
	_enc->renderSetObjectThreadgroupMemoryLength(length, index);
}

- (void)rgfxSetMeshPipelines:(BOOL)meshes
{
	_meshes = meshes;
}

// Ray tracing and function tables: the device makes no acceleration structure, intersection
// or visible function table, so only nil reaches these.
- (void)setVertexAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                       atBufferIndex:(NSUInteger)bufferIndex
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setVertexIntersectionFunctionTable:
            (nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                           atBufferIndex:(NSUInteger)bufferIndex
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setVertexIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                          withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setVertexVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                      atBufferIndex:(NSUInteger)bufferIndex
{
	if (functionTable != nil)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setVertexVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])functionTables
                     withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setFragmentAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                       atBufferIndex:(NSUInteger)bufferIndex
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setFragmentIntersectionFunctionTable:
            (nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                           atBufferIndex:(NSUInteger)bufferIndex
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setFragmentIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                          withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setFragmentVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                      atBufferIndex:(NSUInteger)bufferIndex
{
	if (functionTable != nil)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setFragmentVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])functionTables
                     withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setTileAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                       atBufferIndex:(NSUInteger)bufferIndex
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setTileIntersectionFunctionTable:
            (nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                           atBufferIndex:(NSUInteger)bufferIndex
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setTileIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                          withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setTileVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                      atBufferIndex:(NSUInteger)bufferIndex
{
	if (functionTable != nil)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setTileVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])functionTables
                     withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("function pointers");
}

// --- MTLRenderCommandEncoderSPI -----------------------------------------------------------
// The members of Metal's render-encoder SPI that the AMD 5300M's and the Intel 630's encoders both
// answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m).

// The object and mesh stages' acceleration structures and function tables, as the vertex,
// fragment and tile stages' (above): none bound is nothing to carry out.
- (void)setObjectAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                         atBufferIndex:(NSUInteger)bufferIndex
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setObjectIntersectionFunctionTable:
            (nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                             atBufferIndex:(NSUInteger)bufferIndex
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setObjectIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                            withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setObjectVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                        atBufferIndex:(NSUInteger)bufferIndex
{
	if (functionTable != nil)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setObjectVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])functionTables
                       withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setMeshAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                       atBufferIndex:(NSUInteger)bufferIndex
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setMeshIntersectionFunctionTable:
            (nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                           atBufferIndex:(NSUInteger)bufferIndex
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setMeshIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                          withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setMeshVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)functionTable
                      atBufferIndex:(NSUInteger)bufferIndex
{
	if (functionTable != nil)
		RGFX_UNSUPPORTED("function pointers");
}
- (void)setMeshVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])functionTables
                     withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("function pointers");
}

// The depth clip mode, as setDepthClipMode: sets it: Metal's IOAccel encoder sends itself that
// (read from code, MTLIOAccelRenderCommandEncoder, macOS 27.0.1).
- (void)setDepthClipModeSPI:(MTLDepthClipMode)depthClipMode
{
	[self setDepthClipMode:depthClipMode];
}

// NO, as Metal's IOAccel encoder answers (read from code, MTLIOAccelRenderCommandEncoder, macOS
// 27.0.1).
- (BOOL)isMemorylessRender
{
	return NO;
}

// Ends the encoding and answers no program address table, as Metal's base encoder does (read
// from code, _MTLCommandEncoder, macOS 27.0.1).
- (nullable id)endEncodingAndRetrieveProgramAddressTable
{
	[self endEncoding];
	return nil;
}

// Metal's base encoder raises an unrecognized selector for these (it sends itself
// doesNotRecognizeSelector:; read from code, _MTLCommandEncoder and MTLIOAccelRenderCommandEncoder,
// macOS 27.0.1), and so does this.
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer
                          atIndex:(NSUInteger)index
                           stages:(NSUInteger)stages
{
	(void)buffer;
	(void)index;
	(void)stages;
	[self doesNotRecognizeSelector:_cmd];
}
- (void)insertSplit
{
	[self doesNotRecognizeSelector:_cmd];
}

// A mode of vertex amplification beyond setVertexAmplificationCount:viewMappings:'s: none on the
// wire, so it is refused, and the draws amplify as that set them.
- (void)setVertexAmplificationMode:(NSUInteger)mode value:(NSUInteger)value
{
	(void)mode;
	(void)value;
	RGFX_UNSUPPORTED("a vertex amplification mode");
}

// A handler to call where the encoder's pass is split into several on the GPU: the device sends
// the pass to the host whole, so it reports no split and never calls one.
- (void)addSplitHandler:(void (^)(void))handler
{
	(void)handler;
}

// --- what QuartzCore, SkyLight and MPS send a render encoder beyond its protocol -----

// A fragment texture and its sampler, set together.
- (void)setFragmentTexture:(id<MTLTexture>)texture
            atTextureIndex:(NSUInteger)textureIndex
              samplerState:(id<MTLSamplerState>)sampler
            atSamplerIndex:(NSUInteger)samplerIndex
{
	[self setFragmentTexture:texture atIndex:textureIndex];
	[self setFragmentSamplerState:sampler atIndex:samplerIndex];
}

// The width of the lines drawn from here on, which the host's encoder sets. Metal draws a line
// whose width is not 1 as a band that many pixels wide along its minor axis (measured on the
// M3 Max: nothing at 0.5 along a pixel edge, 4 rows at 3.5).
- (void)setLineWidth:(float)width
{
	_enc->renderSetLineWidth(width);
}

// --- what the GL renderer (AppleMetalOpenGLRenderer) sends a render encoder beyond its protocol

// The index the encoder's indexed line and triangle strips restart at, as the Intel UHD 630's
// encoder answers it (measured, macOS 26.7.1; the AMD Radeon Pro 5300M's answers neither this nor
// setProvokingVertexMode:). Enabled, a strip drawn after it restarts at `index` alone, 16- and
// 32-bit alike, and draws its index type's all-ones index as a vertex; not enabled, at that
// all-ones index again, as with no call, whatever `index` is. The host draws the index the op
// carries in either case, so a call that is not enabled carries the all-ones index, and only where
// an enabled one came before it. The GL renderer sends this before its draws, not enabled on the
// 630 whatever GL's restart state, and restarts GL's strips itself; where an encoder answers
// neither, it writes "setPrimitiveRestartEnabled:index: unsupported!" to stderr once a process.
- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(NSUInteger)index
{
	if (enabled) {
		if (_restartSet && _restartIndex == index)
			return;
		_enc->renderSetPrimitiveRestartEnabled(index, true);
		_restartSet = YES;
		_restartIndex = index;
	} else if (_restartSet) {
		_enc->renderSetPrimitiveRestartEnabled(kRgfxRestartAtAllOnes, false);
		_restartSet = NO;
	}
}

// The vertex a primitive's flat inputs come from, which the host's encoder draws: mode 0 the
// first, as without a call, 1 the last (a triangle's third, strip triangle i's vertex i + 2, a
// line's second), as the Intel UHD 630's encoder answers it (measured, macOS 26.7.1).
- (void)setProvokingVertexMode:(NSUInteger)mode
{
	_enc->renderSetProvokingVertexMode(mode);
}

// A tile dispatch over part of the tiles. The wire has its op
// (DISPATCH_THREADS_PER_TILE_IN_REGION), but the bundle makes no tile pipeline to run one (a tile
// pipeline create is refused: the wire has none), and the host's runtime has no tile dispatch, so
// the bundle refuses it and sends nothing.
- (void)dispatchThreadsPerTile:(MTLSize)threadsPerTile inRegion:(MTLRegion)region
{
	(void)threadsPerTile;
	(void)region;
	RGFX_UNSUPPORTED("tile dispatches over a region");
}

// Metal's render and compute encoders take a residency set and nil (measured: the M3 Max, macOS
// 27.0.1, tools/oracle/oracle_residency's render-use and compute-use cases). The arm64 device's
// encoder has its command buffer hold a set it is given until the buffer completes (useResidencySet:
// there), which is all the device needs, as it keeps every allocation resident, and passes over
// nil. The x86 device makes no set (RgfxMakesResidencySets), and its encoder logs one it is given.
- (void)useResidencySet:(id<MTLResidencySet>)residencySet
{
#if RgfxMakesResidencySets
	if (residencySet != nil)
		[_commandBuffer useResidencySet:residencySet];
#else
	if (residencySet != nil)
		RGFX_UNSUPPORTED("residency sets");
#endif
}
- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count
{
#if RgfxMakesResidencySets
	for (NSUInteger i = 0; i < count; i++) {
		if (residencySets[i] != nil)
			[_commandBuffer useResidencySet:residencySets[i]];
	}
#else
	if (count != 0)
		RGFX_UNSUPPORTED("residency sets");
#endif
}

@end

// =============================================================================
// RgfxComputeCommandEncoder
// =============================================================================

@implementation RgfxComputeCommandEncoder {
	RgfxEncoder *_enc;
	__weak id<MTLDevice> _device;
	// Its command buffer, held from the encoder's making until its endEncoding, as Metal's encoders
	// hold theirs (measured on the M3 Max, an AMD 5300M and an Intel 630): `_enc` is the buffer's.
	// `_commandBuffer` answers commandBuffer, nil once an ended encoder's buffer is gone.
	__weak id<MTLCommandBuffer> _commandBuffer;
	id<MTLCommandBuffer> _commandBufferHold;
	uint64_t _traceId;
	NSString *_encLabel;
	MTLDispatchType _dispatchType;              // the pass's; Serial, Metal's default, unless set
	RgfxSurfaceBindings _surfaces;              // the textures over IOSurfaces bound
	id _pipeline;                                // the last pipeline set, whose arguments are _air
	std::shared_ptr<const RgfxAirFunction> _air; // the pipeline's function's arguments
}

- (void)rgfxSetDispatchType:(MTLDispatchType)dispatchType
{
	_dispatchType = dispatchType;
}

- (MTLDispatchType)dispatchType
{
	return _dispatchType;
}

- (instancetype)initWithEncoder:(RgfxEncoder *)enc device:(id<MTLDevice>)device
{
	self = [super init];
	if (self) {
		_enc = enc;
		_device = device;
		_traceId = RgfxNextTraceObjectId();
	}
	return self;
}

- (void)rgfxSetCommandBuffer:(id<MTLCommandBuffer>)commandBuffer
{
	_commandBuffer = commandBuffer;
	_commandBufferHold = commandBuffer;
}

// An encoder let go without its end ends the process with Metal's words, as the render encoder's
// dealloc says.
- (void)dealloc
{
	if (_commandBufferHold != nil)
		RgfxMetalAssertionFailed("-[_MTLCommandEncoder dealloc]",
		                         @"Command encoder released without endEncoding");
}

// The command buffer that made the encoder, as Metal's encoders answer it (SPI, sent by MPS and
// SkyLight). A parallel pass's sub-encoder answers its pass's buffer: Metal's answers a buffer of
// its own on the same queue (measured on the M3 Max), which the bundle does not make.
- (id<MTLCommandBuffer>)commandBuffer
{
	return _commandBuffer;
}

// The encoder's trace id (RgfxInterop.h).
- (uint64_t)globalTraceObjectID
{
	return _traceId;
}

RGFX_LOG_UNRECOGNIZED

- (id<MTLDevice>)device
{
	return _device;
}
- (NSString *)label
{
	return _encLabel;
}
- (void)setLabel:(NSString *)label
{
	_encLabel = [label copy];
}
- (void)insertDebugSignpost:(NSString *)string
{
	(void)string;
}
- (void)pushDebugGroup:(NSString *)string
{
	(void)string;
}
- (void)popDebugGroup
{
}
- (void)endEncoding
{
	_enc->endEncoder();
	_surfaces.clear();
	// Last: the buffer may go with it, and its RgfxEncoder with it.
	_commandBufferHold = nil;
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state
{
	if (state != _pipeline) {
		_pipeline = state;
		_air = [(id)state isKindOfClass:[RgfxComputePipelineState class]]
		           ? [(RgfxComputePipelineState *)state rgfxAirFunction]
		           : nullptr;
		_surfaces.pipelineChanged();
	}
	_enc->computeSetComputePipelineState(rgfxNamed(_enc, state));
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	RgfxComputeBufferBinding e = {};
	e.buffer_obj_id = rgfxBinds(_enc, buffer);
	e.offset = offset;
	_enc->computeSetBuffers(index, &e, 1);
}
- (void)setBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	_enc->computeSetBufferOffset(offset, index);
}
- (void)setBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
           offsets:(const NSUInteger *)offsets
         withRange:(NSRange)range
{
	RgfxInlineArray<RgfxComputeBufferBinding, kRgfxStackBuffers> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		b[i].buffer_obj_id = rgfxBinds(_enc, buffers[i]);
		b[i].offset = offsets[i];
	}
	_enc->computeSetBuffers(range.location, b.data_or_null(range.length),
	                        static_cast<uint32_t>(range.length));
}
- (void)setBuffer:(id<MTLBuffer>)buffer
          offset:(NSUInteger)offset
 attributeStride:(NSUInteger)stride
         atIndex:(NSUInteger)index
{
	RgfxComputeBufferStrideBinding e = {};
	e.buffer_obj_id = rgfxBinds(_enc, buffer);
	e.offset = offset;
	e.stride = stride;
	_enc->computeSetBuffersAttributeStrides(index, &e, 1);
}
- (void)setBuffers:(const id<MTLBuffer> __nullable [__nonnull])buffers
           offsets:(const NSUInteger *)offsets
  attributeStrides:(const NSUInteger *)strides
         withRange:(NSRange)range
{
	RgfxInlineArray<RgfxComputeBufferStrideBinding, kRgfxStackBuffers> b(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		b[i].buffer_obj_id = rgfxBinds(_enc, buffers[i]);
		b[i].offset = offsets[i];
		b[i].stride = strides[i];
	}
	_enc->computeSetBuffersAttributeStrides(range.location, b.data_or_null(range.length),
	                                        static_cast<uint32_t>(range.length));
}
- (void)setBufferOffset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index
{
	_enc->computeSetBufferOffsetAttributeStride(offset, stride, index);
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index
{
	bool overSurface = false;
	const uint64_t obj = rgfxBinds(_enc, texture, &overSurface);
	_surfaces.bind(index, texture, overSurface);
	_enc->computeSetTexture(obj, index);
}
- (void)setTextures:(const id<MTLTexture> __nullable [__nonnull])textures withRange:(NSRange)range
{
	RgfxInlineArray<RgfxComputeTextureBinding, kRgfxStackTextures> t(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		bool overSurface = false;
		t[i].texture_obj_id = rgfxBinds(_enc, textures[i], &overSurface);
		_surfaces.bind(range.location + i, textures[i], overSurface);
	}
	_enc->computeSetTextures(range.location, t.data_or_null(range.length),
	                         static_cast<uint32_t>(range.length));
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index
{
	RgfxComputeSamplerBinding e = {};
	e.sampler_obj_id = rgfxNamed(_enc, sampler);
	_enc->computeSetSamplerStates(index, &e, 1);
}
- (void)setSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers withRange:(NSRange)range
{
	RgfxInlineArray<RgfxComputeSamplerBinding, kRgfxStackSamplers> s(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		s[i].sampler_obj_id = rgfxNamed(_enc, samplers[i]);
	}
	_enc->computeSetSamplerStates(range.location, s.data_or_null(range.length),
	                              static_cast<uint32_t>(range.length));
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler
            lodMinClamp:(float)lodMinClamp
            lodMaxClamp:(float)lodMaxClamp
                atIndex:(NSUInteger)index
{
	RgfxComputeSamplerLodBinding e = {};
	e.sampler_obj_id = rgfxNamed(_enc, sampler);
	std::memcpy(&e.lod_min_clamp_bits, &lodMinClamp, 4);
	std::memcpy(&e.lod_max_clamp_bits, &lodMaxClamp, 4);
	_enc->computeSetSamplerStatesLodClamps(index, &e, 1);
}
- (void)setSamplerStates:(const id<MTLSamplerState> __nullable [__nonnull])samplers
            lodMinClamps:(const float *)lodMinClamps
            lodMaxClamps:(const float *)lodMaxClamps
               withRange:(NSRange)range
{
	RgfxInlineArray<RgfxComputeSamplerLodBinding, kRgfxStackSamplers> s(range.length);
	for (NSUInteger i = 0; i < range.length; i++) {
		s[i].sampler_obj_id = rgfxNamed(_enc, samplers[i]);
		std::memcpy(&s[i].lod_min_clamp_bits, &lodMinClamps[i], 4);
		std::memcpy(&s[i].lod_max_clamp_bits, &lodMaxClamps[i], 4);
	}
	_enc->computeSetSamplerStatesLodClamps(range.location, s.data_or_null(range.length),
	                                       static_cast<uint32_t>(range.length));
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index
{
	_enc->computeSetThreadgroupMemoryLength(length, index);
}
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height
{
	_enc->computeSetImageblockWidth(width, height);
}
- (void)setStageInRegion:(MTLRegion)region
{
	_enc->computeSetStageInRegion(region.origin.x, region.origin.y, region.origin.z,
	                              region.size.width, region.size.height, region.size.depth);
}
- (void)setStageInRegionWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                      indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	_enc->computeSetStageInRegionIndirect(rgfxReads(_enc, indirectBuffer), indirectBufferOffset);
}
- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid
       threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
	_surfaces.noteWrites(_enc, _air.get());
	_enc->computeDispatchThreadgroups(threadgroupsPerGrid.width, threadgroupsPerGrid.height,
	                                  threadgroupsPerGrid.depth, threadsPerThreadgroup.width,
	                                  threadsPerThreadgroup.height, threadsPerThreadgroup.depth);
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
	_surfaces.noteWrites(_enc, _air.get());
	_enc->computeDispatchThreadgroupsIndirect(rgfxReads(_enc, indirectBuffer), indirectBufferOffset,
	                                          threadsPerThreadgroup.width,
	                                          threadsPerThreadgroup.height,
	                                          threadsPerThreadgroup.depth);
}
- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
	_surfaces.noteWrites(_enc, _air.get());
	_enc->computeDispatchThreads(threadsPerGrid.width, threadsPerGrid.height, threadsPerGrid.depth,
	                             threadsPerThreadgroup.width, threadsPerThreadgroup.height,
	                             threadsPerThreadgroup.depth);
}
- (void)updateFence:(id<MTLFence>)fence
{
	_enc->computeUpdateFence(rgfxNamed(_enc, fence));
}
- (void)waitForFence:(id<MTLFence>)fence
{
	_enc->computeWaitForFence(rgfxNamed(_enc, fence));
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage
{
	RgfxComputeResourceRef e = {};
	e.obj_id = rgfxUses(_enc, resource, usage);
	e.kind = rgfxResourceKind(resource);
	rgfxNoteResident(_surfaces, resource, usage);
	_enc->computeUseResources(&e, 1, static_cast<uint64_t>(usage));
}
- (void)useResources:(const id<MTLResource> __nonnull[__nonnull])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage
{
	std::vector<RgfxComputeResourceRef> r(count);
	for (NSUInteger i = 0; i < count; i++) {
		r[i].obj_id = rgfxUses(_enc, resources[i], usage);
		r[i].kind = rgfxResourceKind(resources[i]);
		rgfxNoteResident(_surfaces, resources[i], usage);
	}
	_enc->computeUseResources(r.empty() ? nullptr : r.data(), static_cast<uint32_t>(count),
	                          static_cast<uint64_t>(usage));
}
- (void)useHeap:(id<MTLHeap>)heap
{
	RgfxComputeHeapBinding e = {};
	e.heap_obj_id = rgfxNamed(_enc, heap);
	_enc->computeUseHeaps(&e, 1);
}
- (void)useHeaps:(const id<MTLHeap> __nonnull[__nonnull])heaps count:(NSUInteger)count
{
	std::vector<RgfxComputeHeapBinding> h(count);
	for (NSUInteger i = 0; i < count; i++) {
		h[i].heap_obj_id = rgfxNamed(_enc, heaps[i]);
	}
	_enc->computeUseHeaps(h.empty() ? nullptr : h.data(), static_cast<uint32_t>(count));
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)scope
{
	_enc->computeMemoryBarrierScope(static_cast<uint64_t>(scope));
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __nonnull[__nonnull])resources
                             count:(NSUInteger)count
{
	std::vector<RgfxComputeResourceRef> r(count);
	for (NSUInteger i = 0; i < count; i++) {
		r[i].obj_id = rgfxNamed(_enc, resources[i]);
		r[i].kind = rgfxResourceKind(resources[i]);
	}
	_enc->computeMemoryBarrierResources(r.empty() ? nullptr : r.data(),
	                                    static_cast<uint32_t>(count));
}
// As the render encoder's.
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                      withRange:(NSRange)executionRange
{
	executionRange = RgfxIcbClamp(indirectCommandBuffer, executionRange);
	_enc->computeExecuteCommandsInBuffer(rgfxNamed(_enc, indirectCommandBuffer), executionRange.location,
	                                     executionRange.length);
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandbuffer
                 indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer
           indirectBufferOffset:(NSUInteger)indirectBufferOffset
{
	_enc->computeExecuteCommandsIndirect(rgfxNamed(_enc, indirectCommandbuffer), rgfxReads(_enc, indirectRangeBuffer),
	                                     indirectBufferOffset);
}

// --- inline bytes ------------------------------------------------------------
// Forwarded directly into metal2vulkan-runtime's inline constant ring without bounce buffers.

- (void)setBytes:(const void *)bytes length:(NSUInteger)length atIndex:(NSUInteger)index
{
	_enc->computeSetBytes(bytes, length, index);
}
- (void)setBytes:(const void *)bytes
             length:(NSUInteger)length
    attributeStride:(NSUInteger)stride
            atIndex:(NSUInteger)index
{
	_enc->computeSetBytesAttributeStride(bytes, length, stride, index);
}

// --- unsupported: the device answers NO for these features -----------------------
// The device makes no acceleration structure or intersection function table, so only nil
// reaches these.

- (void)setAccelerationStructure:(nullable id<MTLAccelerationStructure>)accelerationStructure
                   atBufferIndex:(NSUInteger)bufferIndex
{
	if (accelerationStructure != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setIntersectionFunctionTable:(nullable id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                       atBufferIndex:(NSUInteger)bufferIndex
{
	if (intersectionFunctionTable != nil)
		RGFX_UNSUPPORTED("ray tracing");
}
- (void)setIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[__nonnull])intersectionFunctionTables
                      withBufferRange:(NSRange)range
{
	if (range.length != 0)
		RGFX_UNSUPPORTED("ray tracing");
}

// --- function pointers ---------------------------------------------------------------
// A table of the pipeline's (RgfxVisibleFunctionTable) at a buffer index, which the command
// buffer keeps while it runs; nil unbinds the index. The host's table is read as the dispatch
// runs, so its entries are those set before the command buffer's commit.
- (void)setVisibleFunctionTable:(nullable id<MTLVisibleFunctionTable>)visibleFunctionTable
                  atBufferIndex:(NSUInteger)bufferIndex
{
	_enc->computeSetVisibleFunctionTable(rgfxNamed(_enc, visibleFunctionTable), bufferIndex);
}
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[__nonnull])visibleFunctionTables
                 withBufferRange:(NSRange)range
{
	if (range.length == 0)
		return;
	std::vector<RgfxComputeVisibleFunctionTableBinding> t(range.length);
	for (NSUInteger i = 0; i < range.length; i++)
		t[i].table_obj_id = rgfxNamed(_enc, visibleFunctionTables[i]);
	_enc->computeSetVisibleFunctionTables(range.location, t.data(),
	                                      static_cast<uint32_t>(range.length));
}
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier
{
	RGFX_UNSUPPORTED("counter sampling");
}
// Waits for every encoder made before this one on the queue (QUEUE BARRIERS).
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages
{
	(void)afterQueueStages;
	(void)beforeStages;
}

// --- what MPS sends a compute encoder beyond its protocol ----------------------------

// As the render encoder's.
- (void)useResidencySet:(id<MTLResidencySet>)residencySet
{
#if RgfxMakesResidencySets
	if (residencySet != nil)
		[_commandBuffer useResidencySet:residencySet];
#else
	if (residencySet != nil)
		RGFX_UNSUPPORTED("residency sets");
#endif
}
- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets
                   count:(NSUInteger)count
{
#if RgfxMakesResidencySets
	for (NSUInteger i = 0; i < count; i++) {
		if (residencySets[i] != nil)
			[_commandBuffer useResidencySet:residencySets[i]];
	}
#else
	if (count != 0)
		RGFX_UNSUPPORTED("residency sets");
#endif
}

// A loop the GPU runs while a value in `buffer` compares true. The wire has its op
// (ENCODE_START_WHILE), but the host's runtime has no command predication (the Vulkan platform
// encodes none of the ENCODE_START_* ops), so the bundle refuses it and sends nothing, and the
// encoder's work after it runs once.
- (void)encodeStartWhile:(id<MTLBuffer>)buffer
                  offset:(NSUInteger)offset
              comparison:(MTLCompareFunction)comparison
          referenceValue:(uint32_t)referenceValue
{
	(void)buffer;
	(void)offset;
	(void)comparison;
	(void)referenceValue;
	RGFX_UNSUPPORTED("GPU-side loops (the host's runtime has no command predication)");
}

// Metal answers YES closing a loop encodeStartWhile: opened, and NO with none open; no loop is
// ever open here.
- (BOOL)encodeEndWhile
{
	return NO;
}

// --- MTLComputeCommandEncoderSPI ----------------------------------------------------------
// The members of Metal's compute-encoder SPI that the AMD 5300M's and the Intel 630's encoders
// both answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m).

// A conditional the GPU evaluates on a value in `buffer`, and a loop that runs again while one
// compares true: the bundle refuses them and sends nothing, as for encodeStartWhile:, since the
// host's runtime has no command predication. The wire has ENCODE_START_IF, ENCODE_START_ELSE and
// ENCODE_START_DO_WHILE, and no op for a conditional's or a loop's end. The work of both branches
// runs, and a loop's once.
- (void)encodeStartIf:(id<MTLBuffer>)buffer
                offset:(NSUInteger)offset
            comparison:(MTLCompareFunction)comparison
        referenceValue:(uint32_t)referenceValue
{
	(void)buffer;
	(void)offset;
	(void)comparison;
	(void)referenceValue;
	RGFX_UNSUPPORTED("GPU-side conditionals (the host's runtime has no command predication)");
}
- (void)encodeStartElse
{
	RGFX_UNSUPPORTED("GPU-side conditionals (the host's runtime has no command predication)");
}
- (void)encodeStartDoWhile
{
	RGFX_UNSUPPORTED("GPU-side loops (the host's runtime has no command predication)");
}
- (BOOL)encodeEndDoWhile:(id<MTLBuffer>)buffer
                  offset:(NSUInteger)offset
              comparison:(MTLCompareFunction)comparison
          referenceValue:(uint32_t)referenceValue
{
	(void)buffer;
	(void)offset;
	(void)comparison;
	(void)referenceValue;
	RGFX_UNSUPPORTED("GPU-side loops (the host's runtime has no command predication)");
	return NO;
}
// NO, as for encodeEndWhile: no conditional is ever open here.
- (BOOL)encodeEndIf
{
	return NO;
}

// How the GPU spreads a dispatch's threadgroups over its cores: Metal's base encoder does
// nothing with either (read from code, _MTLCommandEncoder, macOS 27.0.1), and nor does this; the
// host's GPU spreads them.
- (void)setThreadgroupDistributionMode:(NSInteger)mode
{
	(void)mode;
}
- (void)setThreadgroupDistributionModeWithClusterGroupIndex:(uint32_t)index
{
	(void)index;
}

// Metal's base encoder raises an unrecognized selector for these (it sends itself
// doesNotRecognizeSelector:; read from code, _MTLCommandEncoder and MTLIOAccelComputeCommandEncoder,
// macOS 27.0.1), and so does this.
- (void)setThreadgroupPackingDisabled:(BOOL)disabled
{
	(void)disabled;
	[self doesNotRecognizeSelector:_cmd];
}
- (void)setToolsDispatchBufferSPI:(NSUInteger)buffer atIndex:(NSUInteger)index
{
	(void)buffer;
	(void)index;
	[self doesNotRecognizeSelector:_cmd];
}
- (void)insertSplit
{
	[self doesNotRecognizeSelector:_cmd];
}

// The debug info of the encoder's kernels: the device keeps none, so it answers nil.
- (nullable id)newKernelDebugInfo
{
	RGFX_UNSUPPORTED("a shader's debug info");
	return nil;
}

// Ends the encoding and answers no program address table, as Metal's base encoder does (read
// from code, _MTLCommandEncoder, macOS 27.0.1).
- (nullable id)endEncodingAndRetrieveProgramAddressTable
{
	[self endEncoding];
	return nil;
}

@end

// =============================================================================
// RgfxBlitCommandEncoder
// =============================================================================

// Metal's tensor slice (MTLBlitCommandEncoderSPI's copyFromTensor:sourceSlice:toTensor:
// destinationSlice:), which the device never reads: two objects, by its type encoding.
struct RgfxTensorSlice {
	__unsafe_unretained id field_00;
	__unsafe_unretained id field_08;
};

@implementation RgfxBlitCommandEncoder {
	RgfxEncoder *_enc;
	__weak id<MTLDevice> _device;
	// Its command buffer, held from the encoder's making until its endEncoding, as Metal's encoders
	// hold theirs (measured on the M3 Max, an AMD 5300M and an Intel 630): `_enc` is the buffer's.
	// `_commandBuffer` answers commandBuffer, nil once an ended encoder's buffer is gone.
	__weak id<MTLCommandBuffer> _commandBuffer;
	id<MTLCommandBuffer> _commandBufferHold;
	uint64_t _traceId;
	NSString *_encLabel;
}

- (instancetype)initWithEncoder:(RgfxEncoder *)enc device:(id<MTLDevice>)device
{
	self = [super init];
	if (self) {
		_enc = enc;
		_device = device;
		_traceId = RgfxNextTraceObjectId();
	}
	return self;
}

- (void)rgfxSetCommandBuffer:(id<MTLCommandBuffer>)commandBuffer
{
	_commandBuffer = commandBuffer;
	_commandBufferHold = commandBuffer;
}

// An encoder let go without its end ends the process with Metal's words, as the render encoder's
// dealloc says.
- (void)dealloc
{
	if (_commandBufferHold != nil)
		RgfxMetalAssertionFailed("-[_MTLCommandEncoder dealloc]",
		                         @"Command encoder released without endEncoding");
}

// The command buffer that made the encoder, as Metal's encoders answer it (SPI, sent by MPS and
// SkyLight). A parallel pass's sub-encoder answers its pass's buffer: Metal's answers a buffer of
// its own on the same queue (measured on the M3 Max), which the bundle does not make.
- (id<MTLCommandBuffer>)commandBuffer
{
	return _commandBuffer;
}

// The encoder's trace id (RgfxInterop.h).
- (uint64_t)globalTraceObjectID
{
	return _traceId;
}

RGFX_LOG_UNRECOGNIZED

- (id<MTLDevice>)device
{
	return _device;
}
- (NSString *)label
{
	return _encLabel;
}
- (void)setLabel:(NSString *)label
{
	_encLabel = [label copy];
}
- (void)insertDebugSignpost:(NSString *)string
{
	(void)string;
}
- (void)pushDebugGroup:(NSString *)string
{
	(void)string;
}
- (void)popDebugGroup
{
}
- (void)endEncoding
{
	_enc->endEncoder();
	// Last: the buffer may go with it, and its RgfxEncoder with it.
	_commandBufferHold = nil;
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size
{
	_enc->blitCopyBufferToBuffer(rgfxReads(_enc, sourceBuffer), rgfxWrites(_enc, destinationBuffer), sourceOffset,
	                             destinationOffset, size);
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
{
	rgfxIOSurfaceNoteWrite(_enc, destinationTexture);
	_enc->blitCopyBufferToTexture(rgfxReads(_enc, sourceBuffer), rgfxWrites(_enc, destinationTexture), sourceOffset,
	                              sourceBytesPerRow, sourceBytesPerImage, sourceSize.width,
	                              sourceSize.height, sourceSize.depth, destinationSlice,
	                              destinationLevel, destinationOrigin.x, destinationOrigin.y,
	                              destinationOrigin.z);
}
- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
               options:(MTLBlitOption)options
{
	rgfxIOSurfaceNoteWrite(_enc, destinationTexture);
	_enc->blitCopyBufferToTextureOptions(rgfxReads(_enc, sourceBuffer), rgfxWrites(_enc, destinationTexture),
	                                     sourceOffset, sourceBytesPerRow, sourceBytesPerImage,
	                                     sourceSize.width, sourceSize.height, sourceSize.depth,
	                                     destinationSlice, destinationLevel, destinationOrigin.x,
	                                     destinationOrigin.y, destinationOrigin.z,
	                                     static_cast<uint64_t>(options));
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
{
	_enc->blitCopyTextureToBuffer(rgfxReads(_enc, sourceTexture), rgfxWrites(_enc, destinationBuffer), sourceSlice,
	                              sourceLevel, sourceOrigin.x, sourceOrigin.y, sourceOrigin.z,
	                              sourceSize.width, sourceSize.height, sourceSize.depth,
	                              destinationOffset, destinationBytesPerRow,
	                              destinationBytesPerImage);
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
                options:(MTLBlitOption)options
{
	_enc->blitCopyTextureToBufferOptions(rgfxReads(_enc, sourceTexture), rgfxWrites(_enc, destinationBuffer),
	                                     sourceSlice, sourceLevel, sourceOrigin.x, sourceOrigin.y,
	                                     sourceOrigin.z, sourceSize.width, sourceSize.height,
	                                     sourceSize.depth, destinationOffset, destinationBytesPerRow,
	                                     destinationBytesPerImage, static_cast<uint64_t>(options));
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin
{
	rgfxIOSurfaceNoteWrite(_enc, destinationTexture);
	_enc->blitCopyTextureRegion(rgfxReads(_enc, sourceTexture), rgfxWrites(_enc, destinationTexture), sourceSlice,
	                            sourceLevel, sourceOrigin.x, sourceOrigin.y, sourceOrigin.z,
	                            sourceSize.width, sourceSize.height, sourceSize.depth,
	                            destinationSlice, destinationLevel, destinationOrigin.x,
	                            destinationOrigin.y, destinationOrigin.z);
}
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
             sliceCount:(NSUInteger)sliceCount
             levelCount:(NSUInteger)levelCount
{
	rgfxIOSurfaceNoteWrite(_enc, destinationTexture);
	_enc->blitCopyTextureSlices(rgfxReads(_enc, sourceTexture), rgfxWrites(_enc, destinationTexture), sourceSlice,
	                            sourceLevel, destinationSlice, destinationLevel, sliceCount,
	                            levelCount);
}
// As many whole surfaces as both textures have, as Metal computes them: the level of one
// texture whose size is the other's first level's lines the two up; then the levels both have
// from there, and the slices both have (a cube's six faces each).
- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture
{
	NSUInteger sourceLevel = 0, destinationLevel = 0;
	if (!rgfxLevelMatching(sourceTexture, destinationTexture, &sourceLevel)) {
		if (!rgfxLevelMatching(destinationTexture, sourceTexture, &destinationLevel))
			return; // no level of one is the other's size: Metal's validation refuses the copy
	}
	NSUInteger levels = std::min(sourceTexture.mipmapLevelCount - sourceLevel,
	                             destinationTexture.mipmapLevelCount - destinationLevel);
	NSUInteger slices = std::min(rgfxSurfaceSlices(sourceTexture), rgfxSurfaceSlices(destinationTexture));
	[self copyFromTexture:sourceTexture
	          sourceSlice:0
	          sourceLevel:sourceLevel
	            toTexture:destinationTexture
	     destinationSlice:0
	     destinationLevel:destinationLevel
	           sliceCount:slices
	           levelCount:levels];
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture
{
	rgfxIOSurfaceNoteWrite(_enc, texture);
	_enc->blitGenerateMipmaps(rgfxWrites(_enc, texture));
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value
{
	_enc->blitFillBuffer(rgfxWrites(_enc, buffer), range.location, range.length, value);
}
- (void)updateFence:(id<MTLFence>)fence
{
	_enc->blitUpdateFence(rgfxNamed(_enc, fence));
}
- (void)waitForFence:(id<MTLFence>)fence
{
	_enc->blitWaitForFence(rgfxNamed(_enc, fence));
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture
{
	_enc->blitOptimizeForGpu(rgfxNamed(_enc, texture));
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture
                               slice:(NSUInteger)slice
                               level:(NSUInteger)level
{
	_enc->blitOptimizeForGpuSlice(rgfxNamed(_enc, texture), slice, level);
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture
{
	_enc->blitOptimizeForCpu(rgfxNamed(_enc, texture));
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture
                               slice:(NSUInteger)slice
                               level:(NSUInteger)level
{
	_enc->blitOptimizeForCpuSlice(rgfxNamed(_enc, texture), slice, level);
}
// Each range within its buffer's commands (RgfxIcbClamp), as the encoders' executes; a copy
// takes no more commands than the destination has from its index.
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range
{
	range = RgfxIcbClamp(buffer, range);
	_enc->blitResetCommandsInBuffer(rgfxNamed(_enc, buffer), range.location, range.length);
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source
                      sourceRange:(NSRange)sourceRange
                      destination:(id<MTLIndirectCommandBuffer>)destination
                 destinationIndex:(NSUInteger)destinationIndex
{
	sourceRange = RgfxIcbClamp(source, sourceRange);
	const NSRange into = RgfxIcbClamp(destination, NSMakeRange(destinationIndex, sourceRange.length));
	_enc->blitCopyIndirectCommandBuffer(rgfxNamed(_enc, source), rgfxNamed(_enc, destination), sourceRange.location,
	                                    into.length, into.location);
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                            withRange:(NSRange)range
{
	range = RgfxIcbClamp(indirectCommandBuffer, range);
	_enc->blitOptimizeIndirectCommandBuffer(rgfxNamed(_enc, indirectCommandBuffer), range.location,
	                                        range.length);
}
- (void)synchronizeResource:(id<MTLResource>)resource
{
	_enc->blitSynchronizeResource(rgfxWrites(_enc, resource), rgfxResourceKind(resource));
}
- (void)synchronizeTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level
{
	_enc->blitSynchronizeTexture(rgfxWrites(_enc, texture), slice, level);
}

// --- unsupported: the device answers NO for these features -----------------------

- (void)resolveCounters:(id<MTLCounterSampleBuffer>)sampleBuffer
                inRange:(NSRange)range
      destinationBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
{
	RGFX_UNSUPPORTED("counter sampling");
}
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier
{
	RGFX_UNSUPPORTED("counter sampling");
}
// The device makes no tensor (newTensorWithDescriptor:error:), so these copy nothing.
- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
              sourceOrigin:(MTLTensorExtents *)sourceOrigin
          sourceDimensions:(MTLTensorExtents *)sourceDimensions
                  toTensor:(id<MTLTensor>)destinationTensor
         destinationOrigin:(MTLTensorExtents *)destinationOrigin
     destinationDimensions:(MTLTensorExtents *)destinationDimensions
{
	RGFX_UNSUPPORTED("tensors");
}
- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
              sourceOrigin:(MTLTensorExtents *)sourceOrigin
          sourceDimensions:(MTLTensorExtents *)sourceDimensions
               sourcePlane:(MTLTensorPlaneType)sourcePlane
                  toTensor:(id<MTLTensor>)destinationTensor
         destinationOrigin:(MTLTensorExtents *)destinationOrigin
     destinationDimensions:(MTLTensorExtents *)destinationDimensions
          destinationPlane:(MTLTensorPlaneType)destinationPlane
{
	RGFX_UNSUPPORTED("tensors");
}
// Waits for every encoder made before this one on the queue (QUEUE BARRIERS).
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages
{
	(void)afterQueueStages;
	(void)beforeStages;
}

// --- MTLBlitCommandEncoderSPI -------------------------------------------------------------
// The members of Metal's blit-encoder SPI that the AMD 5300M's and the Intel 630's encoders both
// answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m).

// A copy between slices of tensors: the device makes no tensor, as for the copies above.
- (void)copyFromTensor:(id)sourceTensor
           sourceSlice:(RgfxTensorSlice)sourceSlice
              toTensor:(id)destinationTensor
      destinationSlice:(RgfxTensorSlice)destinationSlice
{
	(void)sourceTensor;
	(void)sourceSlice;
	(void)destinationTensor;
	(void)destinationSlice;
	RGFX_UNSUPPORTED("tensors");
}

// Metal's base encoder raises an unrecognized selector for these (it sends itself
// doesNotRecognizeSelector:; read from code, _MTLCommandEncoder, macOS 27.0.1), and so does this.
- (void)invalidateCompressedTexture:(id<MTLTexture>)texture
{
	(void)texture;
	[self doesNotRecognizeSelector:_cmd];
}
- (void)invalidateCompressedTexture:(id<MTLTexture>)texture
                              slice:(NSUInteger)slice
                              level:(NSUInteger)level
{
	(void)texture;
	(void)slice;
	(void)level;
	[self doesNotRecognizeSelector:_cmd];
}
- (void)optimizeContentsForTexture:(id<MTLTexture>)texture
                 readAccessPattern:(NSInteger)readAccessPattern
                      readAccessor:(NSInteger)readAccessor
{
	(void)texture;
	(void)readAccessPattern;
	(void)readAccessor;
	[self doesNotRecognizeSelector:_cmd];
}
- (void)optimizeContentsForTexture:(id<MTLTexture>)texture
                 readAccessPattern:(NSInteger)readAccessPattern
                      readAccessor:(NSInteger)readAccessor
                             slice:(NSUInteger)slice
                             level:(NSUInteger)level
{
	(void)texture;
	(void)readAccessPattern;
	(void)readAccessor;
	(void)slice;
	(void)level;
	[self doesNotRecognizeSelector:_cmd];
}
// The fills of Metal's IOAccel blit encoder, which both x86 Macs' encoders are (read from code,
// MTLIOAccelBlitCommandEncoder, macOS 27.0.1): a buffer's and a texture's from bytes raise an
// unrecognized selector (it sends itself doesNotRecognizeSelector:), and a texture's from a color
// fills it from the color packed in the texture's own format, or in `pixelFormat`, which then
// raises. So do these; the bytes passed on are never read.
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern
{
	(void)buffer;
	(void)range;
	(void)pattern;
	[self doesNotRecognizeSelector:_cmd];
}
- (void)fillTexture:(id<MTLTexture>)texture
              level:(NSUInteger)level
              slice:(NSUInteger)slice
             region:(MTLRegion)region
              bytes:(const void *)bytes
             length:(NSUInteger)length
{
	(void)texture;
	(void)level;
	(void)slice;
	(void)region;
	(void)bytes;
	(void)length;
	[self doesNotRecognizeSelector:_cmd];
}
- (void)fillTexture:(id<MTLTexture>)texture
              level:(NSUInteger)level
              slice:(NSUInteger)slice
             region:(MTLRegion)region
              color:(MTLClearColor)color
{
	[self fillTexture:texture
	            level:level
	            slice:slice
	           region:region
	            color:color
	      pixelFormat:texture.pixelFormat];
}
- (void)fillTexture:(id<MTLTexture>)texture
              level:(NSUInteger)level
              slice:(NSUInteger)slice
             region:(MTLRegion)region
              color:(MTLClearColor)color
        pixelFormat:(MTLPixelFormat)pixelFormat
{
	(void)color;
	(void)pixelFormat;
	const uint8_t packed[16] = {};
	[self fillTexture:texture level:level slice:slice region:region bytes:packed length:sizeof packed];
}
- (void)insertSplit
{
	[self doesNotRecognizeSelector:_cmd];
}

// Ends the encoding and answers no program address table, as Metal's base encoder does (read
// from code, _MTLCommandEncoder, macOS 27.0.1).
- (nullable id)endEncodingAndRetrieveProgramAddressTable
{
	[self endEncoding];
	return nil;
}

@end

// =============================================================================
// RgfxParallelRenderCommandEncoder
// =============================================================================

@implementation RgfxParallelRenderCommandEncoder {
	RgfxEncoder *_enc;
	__weak id<MTLDevice> _device;
	// Its command buffer, held from the encoder's making until its endEncoding, as Metal's encoders
	// hold theirs (measured on the M3 Max, an AMD 5300M and an Intel 630): `_enc` is the buffer's.
	// `_commandBuffer` answers commandBuffer, nil once an ended encoder's buffer is gone.
	__weak id<MTLCommandBuffer> _commandBuffer;
	id<MTLCommandBuffer> _commandBufferHold;
	uint64_t _traceId;
	NSString *_encLabel;
	BOOL _ended;
	std::shared_ptr<RgfxUploadArena> _uploads; // the command buffer's, for its sub-encoders
	NSUInteger _tileWidth, _tileHeight;
	MTLRenderPassDescriptor *_pass; // a copy of the pass's descriptor
	// Its sub-encoders, in the order they were made, which is the order they run in; any
	// thread may make one.
	os_unfair_lock _subsLock;
	NSMutableArray<RgfxRenderCommandEncoder *> *_subs;
}

- (void)rgfxSetPass:(MTLRenderPassDescriptor *)pass
{
	_pass = [pass copy];
}

- (void)rgfxSetUploads:(std::shared_ptr<RgfxUploadArena>)uploads
{
	_uploads = std::move(uploads);
}

- (void)rgfxSetTileWidth:(NSUInteger)width height:(NSUInteger)height
{
	_tileWidth = width;
	_tileHeight = height;
}

- (instancetype)initWithEncoder:(RgfxEncoder *)enc device:(id<MTLDevice>)device
{
	self = [super init];
	if (self) {
		_enc = enc;
		_device = device;
		_traceId = RgfxNextTraceObjectId();
		_subsLock = OS_UNFAIR_LOCK_INIT;
		_subs = [NSMutableArray array];
	}
	return self;
}

- (void)rgfxSetCommandBuffer:(id<MTLCommandBuffer>)commandBuffer
{
	_commandBuffer = commandBuffer;
	_commandBufferHold = commandBuffer;
}

// The command buffer that made the encoder, as Metal's encoders answer it (SPI, sent by MPS and
// SkyLight). A parallel pass's sub-encoder answers its pass's buffer: Metal's answers a buffer of
// its own on the same queue (measured on the M3 Max), which the bundle does not make.
- (id<MTLCommandBuffer>)commandBuffer
{
	return _commandBuffer;
}

// The encoder's trace id (RgfxInterop.h).
- (uint64_t)globalTraceObjectID
{
	return _traceId;
}

RGFX_LOG_UNRECOGNIZED

- (id<MTLDevice>)device
{
	return _device;
}
- (NSString *)label
{
	return _encLabel;
}
- (void)setLabel:(NSString *)label
{
	_encLabel = [label copy];
}
- (void)insertDebugSignpost:(NSString *)string
{
	(void)string;
}
- (void)pushDebugGroup:(NSString *)string
{
	(void)string;
}
- (void)popDebugGroup
{
}

// Sub-encoders of a parallel pass share the one open render pass, and write no framing of their
// own: the pass writes the one RGFX_OP_ENCODER_END. Each writes a stream of its own (a segment
// of the command buffer's), so threads encode them at once, as Metal allows; the pass joins them
// at its end in the order they were made, which is the order Metal runs them in, each from
// Metal's default state (measured on the M3 Max, an AMD 5300M and an Intel 630: the second made,
// encoded first, draws last).
- (nullable id<MTLRenderCommandEncoder>)renderCommandEncoder
{
	RgfxRenderCommandEncoder *sub = [[RgfxRenderCommandEncoder alloc] initWithEncoder:_enc
	                                                                          emitEnd:NO
	                                                                           device:_device];
	[sub rgfxAdoptSegment:std::make_unique<RgfxEncoder>(RgfxEncoder::SegmentOf{*_enc})];
	[sub rgfxSetCommandBuffer:_commandBuffer];
	[sub rgfxSetUploads:_uploads];
	[sub rgfxSetTileWidth:_tileWidth height:_tileHeight];
	os_unfair_lock_lock(&_subsLock);
	[_subs addObject:sub];
	os_unfair_lock_unlock(&_subsLock);
	return sub;
}

- (void)endEncoding
{
	if (!_ended) {
		_ended = YES;
		os_unfair_lock_lock(&_subsLock);
		NSArray<RgfxRenderCommandEncoder *> *subs = [_subs copy];
		[_subs removeAllObjects];
		os_unfair_lock_unlock(&_subsLock);
		// Each sub-encoder's ops in turn, the render state the one before set back to Metal's
		// defaults first.
		uint32_t reset = 0;
		RgfxRenderTargetSize target = {};
		bool sized = false;
		for (RgfxRenderCommandEncoder *sub in subs) {
			RgfxEncoder *segment = [sub rgfxSegment];
			const uint32_t set = segment->renderStateSet();
			if (!sized && (reset & (kRgfxRenderStateViewport | kRgfxRenderStateScissor))) {
				target = rgfxTargetSize(_pass);
				sized = true;
			}
			_enc->appendSegment(*segment, reset, target);
			reset = set;
		}
		_enc->endEncoder();
	}
	// Last: the buffer may go with it, and its RgfxEncoder with it.
	_commandBufferHold = nil;
}

- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex
{
	_enc->renderSetColorStoreAction(static_cast<uint64_t>(storeAction), colorAttachmentIndex);
}
- (void)setDepthStoreAction:(MTLStoreAction)storeAction
{
	_enc->renderSetDepthStoreAction(static_cast<uint64_t>(storeAction));
}
- (void)setStencilStoreAction:(MTLStoreAction)storeAction
{
	_enc->renderSetStencilStoreAction(static_cast<uint64_t>(storeAction));
}
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions
                           atIndex:(NSUInteger)colorAttachmentIndex
{
	_enc->renderSetColorStoreActionOptions(static_cast<uint64_t>(storeActionOptions),
	                                       colorAttachmentIndex);
}
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions
{
	_enc->renderSetStencilStoreActionOptions(static_cast<uint64_t>(storeActionOptions));
}
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions
{
	_enc->renderSetDepthStoreActionOptions(static_cast<uint64_t>(storeActionOptions));
}
// Waits for every encoder made before this pass on the queue (QUEUE BARRIERS).
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages
{
	(void)afterQueueStages;
	(void)beforeStages;
}

// --- MTLParallelRenderCommandEncoderSPI ---------------------------------------------------
// The members of Metal's parallel-encoder SPI that the AMD 5300M's and the Intel 630's encoders
// both answer (measured with respondsToSelector:, macOS 26.7.1, tools/oracle/oracle_spi_members.m).

// A sub-encoder that samples the GPU's counters into `programInfoBuffer`: Metal's base parallel
// encoder asks its command buffer's sampledRenderCommandEncoderWithDescriptor:programInfoBuffer:
// capacity: for it (read from code, _MTLParallelRenderCommandEncoder, macOS 27.0.1), which
// answers nil on the device, which samples no counters; so does this.
- (nullable id)sampledRenderCommandEncoderWithProgramInfoBuffer:(void *)programInfoBuffer
                                                        capacity:(NSUInteger)capacity
{
	(void)programInfoBuffer;
	(void)capacity;
	return nil;
}

// Whether each sub-encoder's work is committed on its own: NO, and a set does nothing, as Metal's
// IOAccel parallel encoder answers (read from code, MTLIOAccelParallelRenderCommandEncoder, macOS
// 27.0.1). The sub-encoders' work goes to the host in the command buffer's.
- (BOOL)separateCommits
{
	return NO;
}
- (void)setSeparateCommits:(BOOL)separateCommits
{
	(void)separateCommits;
}

// Metal's base parallel encoder raises an unrecognized selector for this (it sends itself
// doesNotRecognizeSelector:; read from code, _MTLParallelRenderCommandEncoder, macOS 27.0.1), and
// so does this.
- (void)insertSplit
{
	[self doesNotRecognizeSelector:_cmd];
}

// Ends the encoding and answers no program address table, as Metal's base parallel encoder does
// (read from code, _MTLParallelRenderCommandEncoder, macOS 27.0.1).
- (nullable id)endEncodingAndRetrieveProgramAddressTable
{
	[self endEncoding];
	return nil;
}

@end

#pragma clang attribute pop
