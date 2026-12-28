// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
/*
 * RgfxUnixRuntime: see RgfxUnixRuntime.hpp.
 */

#include "RgfxUnixRuntime.hpp"

#include <mach/mach.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

#include "RgfxLog.hpp"

pthread_key_t g_rgfxUnixTlsKey = 0;
M2vHostHandshake g_rgfxUnixHandshake = {};
std::atomic<bool> g_rgfxUnixReady{false};

namespace {

struct DarwinUnixlibBoot {
	uint32_t abi_version;
	uint32_t reserved0;
	uint64_t interp_base;
	uint64_t interp_entry;
	uint64_t host_base;
	uint64_t host_entry;
	uint64_t host_phdr;
	uint16_t host_phent;
	uint16_t host_phnum;
	int32_t render_fd;
};
static_assert(sizeof(DarwinUnixlibBoot) == 56, "matches struct darwin_unixlib_boot");

enum : uint64_t {
	kAuxNull = 0,
	kAuxPhdr = 3,
	kAuxPhent = 4,
	kAuxPhnum = 5,
	kAuxPagesz = 6,
	kAuxBase = 7,
	kAuxEntry = 9,
	kAuxUid = 11,
	kAuxEuid = 12,
	kAuxGid = 13,
	kAuxEgid = 14,
	kAuxSecure = 23,
	kAuxRandom = 25,
};

std::mutex g_bootstrapMutex;

void unixTlsDestructor(void *tcb)
{
	if (tcb != nullptr && g_rgfxUnixHandshake.recycle_tls != nullptr)
		g_rgfxUnixHandshake.recycle_tls(tcb);
}

__attribute__((noinline))
void jumpToElfInterpreter(M2vHostHandshake *hs, uint64_t *initialSp, uint64_t interpEntry)
{
	register M2vHostHandshake *r_hs __asm__("rbx") = hs;
	register uint64_t *r_sp __asm__("r12") = initialSp;
	register uint64_t r_entry __asm__("r13") = interpEntry;
	__asm__ volatile(
	    "movq %%rsp, 0(%0)\n\t"
	    "movq %%rbp, 8(%0)\n\t"
	    "movq %%rbx, 16(%0)\n\t"
	    "movq %%r12, 24(%0)\n\t"
	    "movq %%r13, 32(%0)\n\t"
	    "movq %%r14, 40(%0)\n\t"
	    "movq %%r15, 48(%0)\n\t"
	    "leaq 1f(%%rip), %%rax\n\t"
	    "movq %%rax, 56(%0)\n\t"
	    "movq %1, %%rsp\n\t"
	    "xorl %%edx, %%edx\n\t"
	    "jmp *%2\n\t"
	    "1:\n\t"
	    : "+r"(r_hs), "+r"(r_sp), "+r"(r_entry)
	    :
	    : "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11",
	      "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
	      "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
	      "cc", "memory");
}

} // namespace

bool rgfxUnixBootstrap(io_connect_t iogpuConn)
{
	if (g_rgfxUnixReady.load(std::memory_order_acquire))
		return rgfxEnsureUnixTls();

	std::lock_guard<std::mutex> lock(g_bootstrapMutex);
	if (g_rgfxUnixReady.load(std::memory_order_relaxed))
		return rgfxEnsureUnixTls();

	if (iogpuConn == IO_OBJECT_NULL)
		return false;

	static constexpr char kHostRelPath[] = "reims/m2v-unix-host";
	DarwinUnixlibBoot boot = {};
	size_t outSize = sizeof(boot);
	kern_return_t kr = IOConnectCallStructMethod(iogpuConn, kReimsIOGPUUnixlibBootstrap,
	                                             kHostRelPath, sizeof(kHostRelPath) - 1, &boot,
	                                             &outSize);
	if (kr != KERN_SUCCESS || outSize != sizeof(boot) || boot.abi_version != 1 ||
	    boot.interp_entry == 0) {
		os_log_error(rgfxLog(),
		             "RGFX: REIMS_IOGPU_UNIXLIB_BOOTSTRAP failed kr=0x%x size=%zu abi=%u",
		             kr, outSize, boot.abi_version);
		return false;
	}

	// Keep the 64 KiB initial ELF stack mapped permanently: ld-linux and glibc retain
	// pointers into argv, environ, and AT_RANDOM stored on this initial stack frame.
	static constexpr size_t kElfStackSize = 65536;
	void *stackMem = mmap(nullptr, kElfStackSize, PROT_READ | PROT_WRITE,
	                      MAP_PRIVATE | MAP_ANON, -1, 0);
	if (stackMem == MAP_FAILED) {
		os_log_error(rgfxLog(), "RGFX: mmap(64 KiB ELF bootstrap stack) failed");
		return false;
	}

	std::memset(&g_rgfxUnixHandshake, 0, sizeof(g_rgfxUnixHandshake));
	g_rgfxUnixHandshake.status = -99;

	uint8_t *stackTop = static_cast<uint8_t *>(stackMem) + kElfStackSize;
	char *stringsArea = reinterpret_cast<char *>(stackTop - 256);
	char *arg0 = stringsArea;
	std::strcpy(arg0, "m2v-unix-host");
	char *arg1 = arg0 + 16;
	std::snprintf(arg1, 32, "0x%llx",
	              static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(&g_rgfxUnixHandshake)));
	char *env0 = arg1 + 32;
	std::strcpy(env0, "XDG_CACHE_HOME=/reims/cache");
	uint8_t *rand16 = reinterpret_cast<uint8_t *>(env0 + 32);
	for (int i = 0; i < 16; i++)
		rand16[i] = static_cast<uint8_t>(0x5a + i * 17);

	uint64_t *p = reinterpret_cast<uint64_t *>(
	    (reinterpret_cast<uintptr_t>(stringsArea) - 40 * sizeof(uint64_t)) & ~uintptr_t(15));
	int k = 0;
	p[k++] = 2; // argc
	p[k++] = reinterpret_cast<uint64_t>(arg0);
	p[k++] = reinterpret_cast<uint64_t>(arg1);
	p[k++] = 0;
	p[k++] = reinterpret_cast<uint64_t>(env0);
	p[k++] = 0;
	p[k++] = kAuxPhdr;   p[k++] = boot.host_phdr;
	p[k++] = kAuxPhent;  p[k++] = boot.host_phent;
	p[k++] = kAuxPhnum;  p[k++] = boot.host_phnum;
	p[k++] = kAuxPagesz; p[k++] = 4096;
	p[k++] = kAuxBase;   p[k++] = boot.interp_base;
	p[k++] = kAuxEntry;  p[k++] = boot.host_entry;
	p[k++] = kAuxUid;    p[k++] = static_cast<uint64_t>(getuid());
	p[k++] = kAuxEuid;   p[k++] = static_cast<uint64_t>(geteuid());
	p[k++] = kAuxGid;    p[k++] = static_cast<uint64_t>(getgid());
	p[k++] = kAuxEgid;   p[k++] = static_cast<uint64_t>(getegid());
	p[k++] = kAuxSecure; p[k++] = 0;
	p[k++] = kAuxRandom; p[k++] = reinterpret_cast<uint64_t>(rand16);
	p[k++] = kAuxNull;   p[k++] = 0;

	pthread_t selfBefore = pthread_self();
	jumpToElfInterpreter(&g_rgfxUnixHandshake, p, boot.interp_entry);

	if (pthread_self() != selfBefore || g_rgfxUnixHandshake.status != 0 ||
	    g_rgfxUnixHandshake.api == nullptr ||
	    g_rgfxUnixHandshake.api->abi_version != M2V_ABI_VERSION) {
		os_log_error(rgfxLog(),
		             "RGFX: m2v-unix-host handshake failed status=%d err=%s",
		             g_rgfxUnixHandshake.status, g_rgfxUnixHandshake.error);
		return false;
	}

	if (pthread_key_create(&g_rgfxUnixTlsKey, &unixTlsDestructor) != 0) {
		os_log_error(rgfxLog(), "RGFX: pthread_key_create(g_rgfxUnixTlsKey) failed");
		return false;
	}
	pthread_setspecific(g_rgfxUnixTlsKey, g_rgfxUnixHandshake.main_tcb);
	g_rgfxUnixReady.store(true, std::memory_order_release);
	return true;
}

io_connect_t rgfxOpenIOGPU(mach_port_t acceleratorPort)
{
	if (!MACH_PORT_VALID(acceleratorPort))
		return IO_OBJECT_NULL;
	io_connect_t conn = IO_OBJECT_NULL;
	kern_return_t kr = IOServiceOpen(acceleratorPort, mach_task_self(), kReimsIOGPUClientType, &conn);
	if (kr != KERN_SUCCESS)
		return IO_OBJECT_NULL;
	return conn;
}

bool rgfxQueryIOGPUCaps(io_connect_t conn, RgfxIOGPUCaps *outCaps)
{
	if (conn == IO_OBJECT_NULL || outCaps == nullptr)
		return false;
	size_t size = sizeof(*outCaps);
	kern_return_t kr = IOConnectCallStructMethod(conn, kReimsIOGPUDeviceCaps, nullptr, 0, outCaps,
	                                             &size);
	return kr == KERN_SUCCESS && size == sizeof(*outCaps);
}

bool rgfxSurfaceGetDmabuf(io_connect_t conn, uint32_t surfaceId, RgfxSurfaceDmabufInfo *outInfo)
{
	if (conn == IO_OBJECT_NULL || outInfo == nullptr)
		return false;
	uint64_t inScalar = surfaceId;
	size_t outSize = sizeof(*outInfo);
	kern_return_t kr = IOConnectCallMethod(conn, kReimsIOGPUSurfaceGetDmabuf, &inScalar, 1, nullptr,
	                                       0, nullptr, nullptr, outInfo, &outSize);
	return kr == KERN_SUCCESS && outSize == sizeof(*outInfo) && outInfo->dmabuf_fd >= 0;
}

bool rgfxSurfaceSync(io_connect_t conn, uint32_t surfaceId, uint32_t mode)
{
	if (conn == IO_OBJECT_NULL)
		return false;
	uint64_t inScalars[2] = {surfaceId, mode};
	return IOConnectCallScalarMethod(conn, kReimsIOGPUSurfaceSync, inScalars, 2, nullptr,
	                                 nullptr) == KERN_SUCCESS;
}

bool rgfxEventOpenFd(io_connect_t conn, uint32_t port, int32_t *outFd, uint64_t *outVal)
{
	if (conn == IO_OBJECT_NULL || outFd == nullptr)
		return false;
	uint64_t inScalar = port;
	uint64_t outScalars[2] = {};
	uint32_t outCount = 2;
	kern_return_t kr = IOConnectCallScalarMethod(conn, kReimsIOGPUEventOpenFd, &inScalar, 1,
	                                             outScalars, &outCount);
	if (kr != KERN_SUCCESS || outCount != 2)
		return false;
	*outFd = static_cast<int32_t>(outScalars[0]);
	if (outVal != nullptr)
		*outVal = outScalars[1];
	return *outFd >= 0;
}

int32_t rgfxOpenSyncFd(io_connect_t conn)
{
	if (conn == IO_OBJECT_NULL)
		return -1;
	uint64_t outScalar = 0;
	uint32_t outCount = 1;
	kern_return_t kr = IOConnectCallScalarMethod(conn, kReimsIOGPUOpenSyncFd, nullptr, 0,
	                                             &outScalar, &outCount);
	if (kr != KERN_SUCCESS || outCount != 1)
		return -1;
	return static_cast<int32_t>(outScalar);
}

// =============================================================================
// RgfxCallbackDispatcher
// =============================================================================

RgfxCallbackDispatcher::RgfxCallbackDispatcher(M2vDevice *dev) : m_dev(dev) {}

RgfxCallbackDispatcher::~RgfxCallbackDispatcher()
{
	shutdown();
}

void RgfxCallbackDispatcher::ensureStartedLocked()
{
	if (m_started || m_stopping || m_dev == nullptr)
		return;
	if (pthread_create(&m_thread, nullptr, &RgfxCallbackDispatcher::threadEntry, this) == 0)
		m_started = true;
}

uint64_t RgfxCallbackDispatcher::registerOneShot(CallbackFn fn)
{
	if (!fn || m_dev == nullptr)
		return 0;
	std::lock_guard<std::mutex> lock(m_lock);
	if (m_stopping)
		return 0;
	ensureStartedLocked();
	if (!m_started)
		return 0;
	const uint64_t cookie = m_nextCookie++;
	m_callbacks.emplace(cookie, std::move(fn));
	return cookie;
}

void RgfxCallbackDispatcher::cancel(uint64_t cookie)
{
	if (cookie == 0)
		return;
	CallbackFn dropped;
	{
		std::lock_guard<std::mutex> lock(m_lock);
		auto it = m_callbacks.find(cookie);
		if (it != m_callbacks.end()) {
			dropped = std::move(it->second);
			m_callbacks.erase(it);
		}
	}
}

void RgfxCallbackDispatcher::shutdown()
{
	pthread_t toJoin = nullptr;
	std::unordered_map<uint64_t, CallbackFn> leftover;
	{
		std::lock_guard<std::mutex> lock(m_lock);
		if (m_stopping)
			return;
		m_stopping = true;
		if (m_started) {
			toJoin = m_thread;
			m_started = false;
		}
		leftover.swap(m_callbacks);
	}
	if (const M2vApi *api = rgfxM2vApi(); api != nullptr && m_dev != nullptr)
		api->device_shutdown_callbacks(m_dev);
	if (toJoin != nullptr)
		pthread_join(toJoin, nullptr);
	leftover.clear();
}

void *RgfxCallbackDispatcher::threadEntry(void *arg)
{
	pthread_setname_np("com.reims.m2v-callbacks");
	static_cast<RgfxCallbackDispatcher *>(arg)->runLoop();
	return nullptr;
}

extern "C" {
void *objc_autoreleasePoolPush(void);
void objc_autoreleasePoolPop(void *pool);
}

void RgfxCallbackDispatcher::runLoop()
{
	const M2vApi *api = rgfxM2vApi();
	if (api == nullptr || m_dev == nullptr)
		return;

	M2vCallbackEvent events[32];
	for (;;) {
		const int32_t n = api->device_wait_callbacks(m_dev, events, 32, -1);
		if (n < 0)
			break;
		for (int32_t i = 0; i < n; i++) {
			void *pool = objc_autoreleasePoolPush();
			CallbackFn fn;
			{
				std::lock_guard<std::mutex> lock(m_lock);
				auto it = m_callbacks.find(events[i].cookie);
				if (it != m_callbacks.end()) {
					fn = std::move(it->second);
					m_callbacks.erase(it);
				}
			}
			if (fn)
				fn(events[i]);
			objc_autoreleasePoolPop(pool);
		}
	}
}
