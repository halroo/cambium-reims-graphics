/* SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later */
/*
 * RgfxUnixRuntime: in-process dual-ABI bootstrap (%fs glibc TCB + %gs Darwin pthread TLS),
 * direct IOGPU kernel helpers (DMA-BUF IOSurface, SharedEvent FD, SurfaceSync FD), and
 * per-device Darwin callback dispatcher for libm2v_unix.so.
 */

#ifndef RGFX_UNIX_RUNTIME_HPP_
#define RGFX_UNIX_RUNTIME_HPP_

#include <IOKit/IOKitLib.h>
#include <pthread.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <unordered_map>

#include "m2v_unix_ffi.h"

static constexpr uint32_t kReimsIOGPUClientType = 5;

static constexpr uint32_t kReimsIOGPUUnixlibBootstrap = 0x200;
static constexpr uint32_t kReimsIOGPUDeviceCaps = 0x201;
static constexpr uint32_t kReimsIOGPUSurfaceGetDmabuf = 0x202;
static constexpr uint32_t kReimsIOGPUSurfaceAttachGpuDmabuf = 0x203;
static constexpr uint32_t kReimsIOGPUSurfaceSync = 0x204;
static constexpr uint32_t kReimsIOGPUEventOpenFd = 0x206;
static constexpr uint32_t kReimsIOGPUOpenSyncFd = 0x207;

static constexpr uint32_t kReimsSurfaceSyncBeforeRead = 0;
static constexpr uint32_t kReimsSurfaceSyncAfterWrite = 1;
static constexpr uint32_t kReimsSurfaceSyncFlushShmem = 2;

struct RgfxIOGPUCaps {
	uint32_t abi_version;
	uint32_t flags;
	uint64_t registry_id;
	uint64_t shared_memory;
	uint64_t dedicated_memory;
	uint32_t pci_vendor;
	uint32_t pci_device;
	char name[128];
};
static_assert(sizeof(RgfxIOGPUCaps) == 168, "matches struct macho_reims_iogpu_caps");

struct RgfxSurfaceDmabufInfo {
	uint32_t surface_id;
	int32_t dmabuf_fd;
	uint64_t generation;
	uint64_t alloc_size;
	uint64_t drm_modifier;
	uint32_t width;
	uint32_t height;
	uint32_t bytes_per_row;
	uint32_t gpu_pitch;
	uint32_t pixel_format;
	uint32_t bytes_per_element;
	uint32_t element_width;
	uint32_t element_height;
	uint32_t flags;
	uint32_t reserved;
};
static_assert(sizeof(RgfxSurfaceDmabufInfo) == 72, "matches struct macho_reims_surface_dmabuf");

extern pthread_key_t g_rgfxUnixTlsKey;
extern M2vHostHandshake g_rgfxUnixHandshake;
extern std::atomic<bool> g_rgfxUnixReady;

/// Bootstraps `/reims/m2v-unix-host` and `/reims/libm2v_unix.so` once per process via `iogpuConn`.
bool rgfxUnixBootstrap(io_connect_t iogpuConn);

/// Attaches a pooled glibc `%fs` TCB to the current Darwin pthread on first entry.
inline bool rgfxEnsureUnixTls()
{
	if (__builtin_expect(!g_rgfxUnixReady.load(std::memory_order_acquire), 0))
		return false;
	if (__builtin_expect(pthread_getspecific(g_rgfxUnixTlsKey) != nullptr, 1))
		return true;
	if (__builtin_expect(g_rgfxUnixHandshake.attach_tls == nullptr, 0))
		return false;
	void *tcb = g_rgfxUnixHandshake.attach_tls();
	if (tcb == nullptr)
		return false;
	pthread_setspecific(g_rgfxUnixTlsKey, tcb);
	return true;
}

/// Ensures `%fs` Linux TLS is attached on the calling thread and returns the `M2vApi` vtable.
inline const M2vApi *rgfxM2vApi()
{
	if (__builtin_expect(!rgfxEnsureUnixTls(), 0))
		return nullptr;
	return g_rgfxUnixHandshake.api;
}

io_connect_t rgfxOpenIOGPU(mach_port_t acceleratorPort);
bool rgfxQueryIOGPUCaps(io_connect_t conn, RgfxIOGPUCaps *outCaps);
bool rgfxSurfaceGetDmabuf(io_connect_t conn, uint32_t surfaceId, RgfxSurfaceDmabufInfo *outInfo);
bool rgfxSurfaceSync(io_connect_t conn, uint32_t surfaceId, uint32_t mode);
bool rgfxEventOpenFd(io_connect_t conn, uint32_t port, int32_t *outFd, uint64_t *outVal);
int32_t rgfxOpenSyncFd(io_connect_t conn);

/// Drains `M2vCallbackEvent` records on a dedicated Darwin pthread so Objective-C blocks
/// and ARC releases always run with valid Darwin `%gs` pthread/libdispatch TLS.
class RgfxCallbackDispatcher {
public:
	using CallbackFn = std::function<void(const M2vCallbackEvent &)>;

	explicit RgfxCallbackDispatcher(M2vDevice *dev);
	~RgfxCallbackDispatcher();

	RgfxCallbackDispatcher(const RgfxCallbackDispatcher &) = delete;
	RgfxCallbackDispatcher &operator=(const RgfxCallbackDispatcher &) = delete;

	uint64_t registerOneShot(CallbackFn fn);
	void cancel(uint64_t cookie);
	void shutdown();

private:
	static void *threadEntry(void *arg);
	void runLoop();
	void ensureStartedLocked();

	M2vDevice *m_dev = nullptr;
	std::mutex m_lock;
	uint64_t m_nextCookie = 1;
	std::unordered_map<uint64_t, CallbackFn> m_callbacks;
	pthread_t m_thread = nullptr;
	bool m_started = false;
	bool m_stopping = false;
};

#endif // RGFX_UNIX_RUNTIME_HPP_
