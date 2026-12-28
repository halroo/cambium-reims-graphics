/*
 * RgfxMetalDevice: see RgfxMetalDevice.h for the class's role and the category
 * split. This file is slice 0: init, identity, and the limit/feature getters,
 * answered from RgfxCaps. The resource/pipeline/command-buffer/sync selectors live
 * in the category files the header names.
 *
 * Our own ObjC++; the only Apple-private names are the forward-declarations in
 * RgfxMetalPrivate.h.
 */

#import "RgfxMetalDevice.h"
#include "RgfxLog.hpp"
#include "RgfxLogOnce.hpp"

#import "RgfxBinaryArchive.h"
#import "RgfxBuffer.h"
#import "RgfxInterop.h"
#import "RgfxIOSurface.h"
#import "RgfxTexture.h"
#import "RgfxUnsupported.h"

#include <IOKit/IOKitLib.h>
#include <IOSurface/IOSurfaceRef.h>
#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <memory>
#include <mutex>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <vector>

extern "C" char **environ;

#include "RgfxAllocationCount.hpp"
#include "RgfxFeatureProfile.hpp"
#include "RgfxHeapSizes.hpp"
#include "RgfxSerializer.hpp"
#include "RgfxSlabs.hpp"
#include "RgfxUnixRuntime.hpp"

namespace {
static void rgfxLogSlabChurn(void *, const RgfxSlabs::Churn &c)
{
	struct timespec now = {};
	clock_gettime(CLOCK_REALTIME, &now);
	os_log(rgfxLog(),
	       "RGFX slab churn at %lld.%03ld s: small slabs made %llu (%llu KiB), emptied %llu, "
	       "refilled while kept %llu (%llu KiB), empty let go %llu; large slabs made %llu, taken "
	       "from the cache %llu (%llu KiB)",
	       static_cast<long long>(now.tv_sec), now.tv_nsec / 1000000, c.classMade,
	       c.classMadeBytes >> 10, c.emptied, c.refilled, c.refilledBytes >> 10,
	       c.emptyLetGo, c.dedicatedMade, c.dedicatedReused, c.dedicatedReusedBytes >> 10);
}
} // namespace

#if defined(__arm64__)
@interface RgfxMetalDevice () <RgfxAppleRulesDevice>
@end
#endif

// The device's `architecture`: Metal's class, whose name is the host's answer in the caps blob.
@interface RgfxArchitecture : MTLArchitecture
- (instancetype)initWithArchitectureName:(NSString *)name;
@end

@implementation RgfxArchitecture {
	NSString *_rgfxName;
}

RGFX_LOG_UNRECOGNIZED

- (instancetype)initWithArchitectureName:(NSString *)name
{
	self = [super init];
	if (self)
		_rgfxName = [name copy];
	return self;
}

- (NSString *)name
{
	return _rgfxName;
}

- (id)copyWithZone:(NSZone *)zone
{
	(void)zone;
	return self; // immutable
}
@end

namespace {

// The device's GPU compiler target, which `targetDeviceArchitecture` answers (it says why).
constexpr uint32_t kRgfxTargetCpuType = 0x0100'5247;
constexpr uint32_t kRgfxTargetSubType = 0;
constexpr uint64_t kRgfxTargetDriverVersion = 0x1'0000;

// Metal's MTLTargetDeviceArchVersion, `{MTLTargetDeviceArchVersion=SCC}` (measured: its setter's
// type on macOS 26.7.1 and 27.0.1): a 16-bit and two 8-bit fields, which its versionCombined
// answers as field_00 << 16 | field_02 << 8 | field_03 (tests/inherited_tests.mm reads it back).
struct RgfxTargetArchVersion {
	uint16_t field_00;
	uint8_t field_02;
	uint8_t field_03;
};
static_assert(sizeof(RgfxTargetArchVersion) == 4, "MTLTargetDeviceArchVersion is 4 bytes");

constexpr RgfxTargetArchVersion kRgfxTargetVersion = {1, 0, 0};

// Whether `cls` has the instance method `sel` of the type encoding `types`.
bool rgfxHasMethod(Class cls, SEL sel, const char *types)
{
	Method m = class_getInstanceMethod(cls, sel);
	return m != nullptr && std::strcmp(method_getTypeEncoding(m), types) == 0;
}

// An MTLTargetDeviceArchitecture naming the device's target; nil where the guest's Metal has no
// such class, or its setters are not the ones this sets.
id rgfxTargetDeviceArchitecture()
{
	Class cls = objc_getClass("MTLTargetDeviceArchitecture");
	if (cls == Nil || !rgfxHasMethod(cls, @selector(setCpuType:), "v20@0:8I16") ||
	    !rgfxHasMethod(cls, @selector(setSubType:), "v20@0:8I16") ||
	    !rgfxHasMethod(cls, @selector(setDriverVersion:), "v24@0:8Q16") ||
	    !rgfxHasMethod(cls, @selector(setVersion:), "v20@0:8{MTLTargetDeviceArchVersion=SCC}16")) {
		os_log_error(rgfxLog(), "RGFX: the guest's Metal has no MTLTargetDeviceArchitecture of the "
		                        "setters the device sets; targetDeviceArchitecture answers nil");
		return nil;
	}
	id a = [[cls alloc] init];
	((void (*)(id, SEL, uint32_t))objc_msgSend)(a, @selector(setCpuType:), kRgfxTargetCpuType);
	((void (*)(id, SEL, uint32_t))objc_msgSend)(a, @selector(setSubType:), kRgfxTargetSubType);
	((void (*)(id, SEL, uint64_t))objc_msgSend)(a, @selector(setDriverVersion:),
	                                            kRgfxTargetDriverVersion);
	((void (*)(id, SEL, RgfxTargetArchVersion))objc_msgSend)(a, @selector(setVersion:),
	                                                         kRgfxTargetVersion);
	return a;
}

struct RgfxPipeReqHeader {
	int32_t pluginId;
	uint32_t requestType;
	uint32_t requestSize;
};

struct RgfxPipeRepHeader {
	int32_t errorCode;
	uint32_t replySize;
	uint32_t errorSize;
};

bool rgfxReadExact(int fd, void *dst, size_t len)
{
	auto *p = static_cast<uint8_t *>(dst);
	size_t got = 0;
	while (got < len) {
		ssize_t n = ::read(fd, p + got, len - got);
		if (n == 0)
			return false;
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return false;
		}
		got += static_cast<size_t>(n);
	}
	return true;
}

bool rgfxWriteExact(int fd, const void *src, size_t len)
{
	const auto *p = static_cast<const uint8_t *>(src);
	size_t sent = 0;
	while (sent < len) {
		ssize_t n = ::write(fd, p + sent, len - sent);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return false;
		}
		sent += static_cast<size_t>(n);
	}
	return true;
}

bool rgfxCompilerHelperPath(char *out, size_t outSize)
{
	Dl_info info = {};
	if (dladdr(reinterpret_cast<const void *>(&rgfxCompilerHelperPath), &info) == 0 ||
	    info.dli_fname == nullptr)
		return false;
	const char *slash = std::strrchr(info.dli_fname, '/');
	if (slash == nullptr)
		return false;
	size_t dirLen = static_cast<size_t>(slash - info.dli_fname);
	int n = std::snprintf(out, outSize, "%.*s/reims-mtl-compiler", static_cast<int>(dirLen),
	                      info.dli_fname);
	if (n <= 0 || static_cast<size_t>(n) >= outSize)
		return false;
	return ::access(out, X_OK) == 0;
}

struct RgfxCompilerSession {
	int version = 0;
	void *manager = nullptr;
	void *const *origVtable = nullptr;
	void *vtableStorage[20] = {};

	std::mutex lock;
	pid_t childPid = -1;
	int toChild = -1;
	int fromChild = -1;
	bool spawnDenied = false;
	void *inprocService = nullptr;
	void (*inprocBuild)(void *, int, unsigned int, const void *, size_t,
	                    void (^)(int, const void *, size_t, const char *)) = nullptr;

	void stopWorkerLocked()
	{
		if (toChild >= 0) {
			::close(toChild);
			toChild = -1;
		}
		if (fromChild >= 0) {
			::close(fromChild);
			fromChild = -1;
		}
		if (childPid > 0) {
			int status = 0;
			while (::waitpid(childPid, &status, 0) < 0 && errno == EINTR) {
			}
			childPid = -1;
		}
	}

	bool ensureWorkerLocked()
	{
		if (childPid > 0 && toChild >= 0 && fromChild >= 0)
			return true;
		if (spawnDenied)
			return false;

		char helperPath[PATH_MAX];
		if (!rgfxCompilerHelperPath(helperPath, sizeof(helperPath))) {
			spawnDenied = true;
			return false;
		}

		int inPipe[2] = {-1, -1};
		int outPipe[2] = {-1, -1};
		if (::pipe(inPipe) != 0)
			return false;
		if (::pipe(outPipe) != 0) {
			::close(inPipe[0]);
			::close(inPipe[1]);
			return false;
		}
		for (int fd : {inPipe[0], inPipe[1], outPipe[0], outPipe[1]})
			::fcntl(fd, F_SETFD, FD_CLOEXEC);
#ifdef F_SETNOSIGPIPE
		::fcntl(inPipe[1], F_SETNOSIGPIPE, 1);
#endif

		posix_spawn_file_actions_t actions;
		posix_spawn_file_actions_init(&actions);
		posix_spawn_file_actions_adddup2(&actions, inPipe[0], STDIN_FILENO);
		posix_spawn_file_actions_adddup2(&actions, outPipe[1], STDOUT_FILENO);

		char verArg[32];
		std::snprintf(verArg, sizeof(verArg), "%d", version);
		char *argv[] = {helperPath, verArg, nullptr};

		pid_t pid = -1;
		int rc = ::posix_spawn(&pid, helperPath, &actions, nullptr, argv, environ);
		posix_spawn_file_actions_destroy(&actions);

		::close(inPipe[0]);
		::close(outPipe[1]);

		if (rc != 0 || pid <= 0) {
			::close(inPipe[1]);
			::close(outPipe[0]);
			if (rc == EPERM || rc == EACCES || rc == ENOENT)
				spawnDenied = true;
			return false;
		}

		childPid = pid;
		toChild = inPipe[1];
		fromChild = outPipe[0];
		return true;
	}

	bool compileInProcessLocked(uint32_t reqType, const void *buf, size_t len, int32_t *outErr,
	                            std::vector<uint8_t> *outReply, std::string *outErrStr)
	{
		if (inprocService == nullptr || inprocBuild == nullptr) {
			char compilerPath[PATH_MAX];
			std::snprintf(
			    compilerPath, sizeof(compilerPath),
			    "/System/Library/PrivateFrameworks/MTLCompiler.framework/Versions/%d/MTLCompiler",
			    version);
			void *h = dlopen(compilerPath, RTLD_LAZY | RTLD_LOCAL);
			if (h == nullptr)
				return false;
			using CreateFn = void *(*)(const std::string &);
			using BuildFn = void (*)(void *, int, unsigned int, const void *, size_t,
			                         void (^)(int, const void *, size_t, const char *));
			auto createFn = reinterpret_cast<CreateFn>(dlsym(h, "MTLCodeGenServiceCreate"));
			auto buildFn = reinterpret_cast<BuildFn>(dlsym(h, "MTLCodeGenServiceBuildRequest"));
			if (createFn == nullptr || buildFn == nullptr)
				return false;
			std::string svcName("com.apple.MTLCompilerService");
			inprocService = createFn(svcName);
			if (inprocService == nullptr)
				return false;
			inprocBuild = buildFn;
		}
		inprocBuild(inprocService, -1, reqType, buf, len,
		            ^(int err, const void *rep, size_t repLen, const char *errStr) {
			            *outErr = static_cast<int32_t>(err);
			            if (rep != nullptr && repLen > 0) {
				            const auto *b = static_cast<const uint8_t *>(rep);
				            outReply->assign(b, b + repLen);
			            }
			            if (errStr != nullptr)
				            outErrStr->assign(errStr);
		            });
		return true;
	}

	void compile(uint32_t reqType, const void *buf, size_t len, int32_t *outErr,
	             std::vector<uint8_t> *outReply, std::string *outErrStr)
	{
		std::lock_guard<std::mutex> hold(lock);
		for (int attempt = 0; attempt < 2; ++attempt) {
			if (!ensureWorkerLocked())
				break;
			RgfxPipeReqHeader req = {-1, reqType, static_cast<uint32_t>(len)};
			bool ok = rgfxWriteExact(toChild, &req, sizeof(req)) &&
			          (len == 0 || rgfxWriteExact(toChild, buf, len));
			RgfxPipeRepHeader rep = {};
			if (ok)
				ok = rgfxReadExact(fromChild, &rep, sizeof(rep));
			if (ok && rep.replySize <= (256u << 20) && rep.errorSize <= (16u << 20)) {
				outReply->resize(rep.replySize);
				if (rep.replySize > 0)
					ok = rgfxReadExact(fromChild, outReply->data(), rep.replySize);
				if (ok && rep.errorSize > 0) {
					outErrStr->resize(rep.errorSize);
					ok = rgfxReadExact(fromChild, &(*outErrStr)[0], rep.errorSize);
				}
				if (ok) {
					*outErr = rep.errorCode;
					return;
				}
			}
			outReply->clear();
			outErrStr->clear();
			stopWorkerLocked();
		}

		if (!compileInProcessLocked(reqType, buf, len, outErr, outReply, outErrStr)) {
			*outErr = 2;
			*outErrStr = "Unable to invoke Metal compiler helper or in-process MTLCompiler";
		}
	}

	~RgfxCompilerSession()
	{
		std::lock_guard<std::mutex> hold(lock);
		stopWorkerLocked();
	}
};

struct RgfxCompilerRegistry {
	std::mutex lock;
	std::vector<RgfxCompilerSession *> sessions;
};

RgfxCompilerRegistry &rgfxCompilerRegistry()
{
	static auto &reg = *new RgfxCompilerRegistry();
	return reg;
}

RgfxCompilerSession *rgfxFindCompilerSession(void *mgr)
{
	RgfxCompilerRegistry &reg = rgfxCompilerRegistry();
	std::lock_guard<std::mutex> hold(reg.lock);
	for (RgfxCompilerSession *s : reg.sessions) {
		if (s->manager == mgr)
			return s;
	}
	return nullptr;
}

void rgfxBuildRequestVt13(void *mgr, unsigned int flags, const void *spReq, bool sync, id task,
                          void (^cb)(int, dispatch_data_t, const char *))
{
	(void)flags;
	(void)sync;
	(void)task;
	RgfxCompilerSession *session = rgfxFindCompilerSession(mgr);
	void *req = spReq != nullptr ? *static_cast<void *const *>(spReq) : nullptr;
	if (session == nullptr || req == nullptr) {
		if (cb)
			cb(2, nullptr, "Invalid Metal compiler session or request");
		return;
	}

	auto *const *rvt = *static_cast<void *const *const *>(req);
	uint32_t reqType = 0;
	std::memcpy(&reqType, static_cast<const uint8_t *>(req) + 0xac, sizeof(reqType));

	const char *serErr = nullptr;
	using SerializeFn = void *(*)(void *, int, const char **);
	void *rawData = reinterpret_cast<SerializeFn>(rvt[8])(req, 0, &serErr);
	if (rawData == nullptr) {
		if (cb)
			cb(1, nullptr, serErr != nullptr ? serErr : "Failed to serialize Metal compiler request");
		return;
	}

	const void *buf = nullptr;
	size_t len = 0;
	dispatch_data_t mapped =
	    dispatch_data_create_map((__bridge dispatch_data_t)rawData, &buf, &len);

	int32_t outErr = 2;
	std::vector<uint8_t> outReply;
	std::string outErrStr;
	session->compile(reqType, buf, len, &outErr, &outReply, &outErrStr);
	(void)mapped;

	dispatch_data_t replyData =
	    !outReply.empty()
	        ? dispatch_data_create(outReply.data(), outReply.size(), nullptr,
	                               DISPATCH_DATA_DESTRUCTOR_DEFAULT)
	        : nullptr;
	if (cb)
		cb(outErr, replyData, outErrStr.empty() ? nullptr : outErrStr.c_str());
}

struct RgfxMonolithicCompilers {
	std::mutex lock;
	std::vector<std::unique_ptr<RgfxCompilerSession>> entries;

	~RgfxMonolithicCompilers()
	{
		for (auto &entry : entries) {
			if (entry && entry->manager != nullptr) {
				{
					RgfxCompilerRegistry &reg = rgfxCompilerRegistry();
					std::lock_guard<std::mutex> hold(reg.lock);
					auto &v = reg.sessions;
					v.erase(std::remove(v.begin(), v.end(), entry.get()), v.end());
				}
				if (entry->origVtable != nullptr) {
					*reinterpret_cast<void *const **>(entry->manager) = entry->origVtable;
					reinterpret_cast<void (*)(void *)>(entry->origVtable[1])(entry->manager);
				}
				entry->manager = nullptr;
			}
		}
	}
};

} // namespace

@implementation RgfxMetalDevice {
	RgfxCaps _caps;
	RgfxSerializer *_serializer;
	mach_port_t _acceleratorPort;
	io_connect_t _iogpuConn;
	M2vDevice *_m2vDevice;
	std::atomic<bool> _metalAssertions;
	std::atomic<bool> _maximizeCompilation;
	RgfxStateCache *_stateCache;
	std::unique_ptr<RgfxDirectSlabSource> _slabSource;
	std::unique_ptr<RgfxSlabs> _slabs;
	std::shared_ptr<RgfxAllocationCount> _allocationCount;
	RgfxMonolithicCompilers _monolithicCompilers;
}

RGFX_LOG_UNRECOGNIZED

- (instancetype)initWithAcceleratorPort:(mach_port_t)port
{
	self = [super initWithAcceleratorPort:port];
	if (self == nil) {
		os_log_error(rgfxLog(),
		             "RGFX: the IOGPU base declined the accelerator; no Metal device in this "
		             "process");
		return nil;
	}
	_acceleratorPort = port;
	_allocationCount = std::make_shared<RgfxAllocationCount>();
	_iogpuConn = IO_OBJECT_NULL;
	_m2vDevice = nullptr;
	_serializer = nullptr;

	_iogpuConn = rgfxOpenIOGPU(port);
	if (_iogpuConn == IO_OBJECT_NULL) {
		os_log_error(rgfxLog(),
		             "RGFX: IOServiceOpen(type=%u) failed; no Metal device in this process",
		             kReimsIOGPUClientType);
		return nil;
	}
	if (!rgfxUnixBootstrap(_iogpuConn)) {
		os_log_error(rgfxLog(),
		             "RGFX: dual-ABI unixlib bootstrap failed; no Metal device in this process");
		IOServiceClose(_iogpuConn);
		_iogpuConn = IO_OBJECT_NULL;
		return nil;
	}
	const M2vApi *api = rgfxM2vApi();
	RgfxDeviceInfo devInfo = {};
	if (api == nullptr || api->query_device_caps(&devInfo) != 0 || !_caps.load(devInfo)) {
		os_log_error(rgfxLog(),
		             "RGFX: query_device_caps failed (version=%u, expected=%u); no Metal device in "
		             "this process",
		             (unsigned)devInfo.version, (unsigned)RGFX_DEVICE_INFO_VERSION);
		IOServiceClose(_iogpuConn);
		_iogpuConn = IO_OBJECT_NULL;
		return nil;
	}
	uint64_t directFeatures = RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS |
	                          RGFX_FEATURE_FUNCTION_POINTERS |
	                          RGFX_FEATURE_OPENCL_MODE |
	                          RGFX_FEATURE_PRIVATE_RENDER_STATE |
	                          RGFX_FEATURE_TEXTURE_DID_MODIFY_DATA |
	                          RGFX_FEATURE_BUFFER_ESCAPED;
	if (_caps.supportsFamily(5001))
		directFeatures |= RGFX_FEATURE_MESH_PIPELINES;
	_caps.setDirectFeatures(directFeatures);

	const int32_t syncFd = rgfxOpenSyncFd(_iogpuConn);
	_m2vDevice = api->device_create(syncFd);
	if (_m2vDevice == nullptr) {
		if (syncFd >= 0)
			close(syncFd);
		os_log_error(rgfxLog(), "RGFX: M2vApi::device_create failed; no Metal device in this process");
		IOServiceClose(_iogpuConn);
		_iogpuConn = IO_OBJECT_NULL;
		return nil;
	}

	_serializer = new RgfxSerializer(_m2vDevice, _iogpuConn);
	_stateCache = [[RgfxStateCache alloc] initWithDevice:self serializer:_serializer];
	_slabSource =
	    std::make_unique<RgfxDirectSlabSource>(*_serializer, [NSProcessInfo processInfo].physicalMemory);
	_slabs = std::make_unique<RgfxSlabs>(*_slabSource);
	_slabs->setChurnLog(&rgfxLogSlabChurn, nullptr);
	if (!_slabs->start()) {
		os_log_error(rgfxLog(),
		             "RGFX: no slab thread; creates zero and frees let slabs go themselves");
	}
	return self;
}

- (void)dealloc
{
	_slabs.reset();
	_slabSource.reset();
	_stateCache = nil;
	delete _serializer;
	_serializer = nullptr;
	if (_m2vDevice != nullptr) {
		if (const M2vApi *api = rgfxM2vApi())
			api->device_destroy(_m2vDevice);
		_m2vDevice = nullptr;
	}
	if (_iogpuConn != IO_OBJECT_NULL) {
		IOServiceClose(_iogpuConn);
		_iogpuConn = IO_OBJECT_NULL;
	}
}

// --- accessors the category slices route through -----------------------------

- (RgfxSerializer *)serializer
{
	return _serializer;
}

- (RgfxStateCache *)stateCache
{
	return _stateCache;
}

- (const RgfxCaps *)caps
{
	return &_caps;
}

- (RgfxSlabs *)slabs
{
	return _slabs.get();
}

- (id<MTLTexture>)newTextureWithSurface:(NSUInteger)surfaceId buffer:(NSUInteger)buffer
{
	(void)surfaceId;
	(void)buffer;
	return nil;
}

// --- identity ----------------------------------------------------------------

// The host's name of its GPU, as the device info carries it, or "reims-graphics" where it
// carries none: the name an arm64 guest's device answers, and the one the arm64e kext states as
// the GPU's `model`, which System Information shows (the kext's RgfxDeviceName.hpp).
static NSString *rgfxHostNameOf(const RgfxCaps &caps)
{
	if (caps.valid() && caps.name()[0] != '\0') {
		return [NSString stringWithUTF8String:caps.name()];
	}
	return @"reims-graphics";
}

// On an x86-64 guest the x86-64 name, the kext's `model` there (rgfxMetalNameOf): "AMD - " and the
// host's name without "Intel" and "NVIDIA", on every type of GPU: "AMD - GeForce RTX 3090",
// "AMD - Iris(R) Xe Graphics (RPL-P)", and no prefix on a name that begins with the word AMD:
// "AMD Radeon 780M Graphics (RADV PHOENIX)". On an arm64 guest the host's name.
- (NSString *)name
{
#if defined(__x86_64__)
	const std::string name = rgfxMetalNameOf(_caps.name());
	return [NSString stringWithUTF8String:name.c_str()];
#else
	return rgfxHostNameOf(_caps);
#endif
}

// The MTLDeviceSPI family name, from the host's name (rgfxFamilyNameOf), on either guest:
// "GeForce RTX" for "NVIDIA GeForce RTX 5080 Laptop GPU". Metal's devices answer the name without
// the vendor and the model number, each its own, so the answer is the lane's choice inside what
// they give (dgpu-oracle.md class 2); the IOGPU base answered "", which no Mac does.
- (NSString *)familyName
{
	const std::string name = rgfxFamilyNameOf(rgfxHostNameOf(_caps).UTF8String);
	return [NSString stringWithUTF8String:name.c_str()];
}

// The MTLDeviceSPI vendor name, the vendor of the name the device answers (rgfxVendorNameOf): on
// an x86-64 guest "AMD" on every host, as its name says (rgfxMetalVendorNameOf); on an arm64 guest
// the host GPU's vendor, "NVIDIA" for "NVIDIA GeForce RTX 5080 Laptop GPU". The IOGPU base
// answered "Apple", on which the system's GL renderer ends every process that makes a GL context.
- (NSString *)vendorName
{
#if defined(__x86_64__)
	const std::string name = rgfxMetalVendorNameOf(_caps.name());
#else
	const std::string name = rgfxVendorNameOf(rgfxHostNameOf(_caps).UTF8String);
#endif
	return [NSString stringWithUTF8String:name.c_str()];
}

- (uint64_t)registryID
{
	// The guest's own accelerator's registry entry ID: WindowServer finds the Metal device
	// that drives a display by matching this against the accelerator the display's
	// framebuffer names, so the host GPU's ID would match no display. The host's ID is
	// the answer only where the accelerator has none.
	uint64_t entryId = 0;
	if (_acceleratorPort != MACH_PORT_NULL &&
	    IORegistryEntryGetRegistryEntryID(_acceleratorPort, &entryId) == KERN_SUCCESS && entryId != 0)
		return entryId;
	return _caps.valid() ? _caps.registryId() : 0;
}

- (MTLSize)maxThreadsPerThreadgroup
{
	if (_caps.valid()) {
		return MTLSizeMake(_caps.maxThreadsPerThreadgroup(0), _caps.maxThreadsPerThreadgroup(1),
		                   _caps.maxThreadsPerThreadgroup(2));
	}
	return MTLSizeMake(1024, 1024, 1024);
}

// Every identity and capability getter below answers the caps blob's value, which the host
// writes from its platform's answers (and the lane's, where its device can do less); 0 or NO
// where the blob is invalid or the host has no answer.

- (MTLArchitecture *)architecture
{
	if (_caps.valid() && _caps.architectureName()[0] != '\0') {
		NSString *name = [NSString stringWithUTF8String:_caps.architectureName()];
		return [[RgfxArchitecture alloc] initWithArchitectureName:name];
	}
	// No answer from the host: the base's own, where it has one, else an empty name.
	Class base = class_getSuperclass([RgfxMetalDevice class]);
	if (class_getInstanceMethod(base, @selector(architecture)) != nullptr) {
		struct objc_super sup = {self, base};
		return ((MTLArchitecture * (*)(struct objc_super *, SEL)) objc_msgSendSuper)(
		    &sup, @selector(architecture));
	}
	return [[RgfxArchitecture alloc] initWithArchitectureName:@""];
}

// The device's GPU compiler target, MTLDeviceSPI's `targetDeviceArchitecture`: an object of
// Metal's own class, MTLTargetDeviceArchitecture, as every Mac's device answers (measured:
// tools/oracle/oracle_archtype.m on the AMD 5300M, the Intel 630 and the M3 Max,
// docs/graphics-kext/dgpu-oracle.md Q42). nil, which the IOGPU base answered, is outside that:
// Metal's loader ends the process at it (+[MTLLoader sliceIDForDevice:legacyDriverVersion:
// airntDriverVersion:], read from macOS 27's Metal), and MTLAssetUpgraderD, which asks Metal's
// archive reader about every .metallib of an app it is told of for every device, ended with
// SIGABRT at each app installed in the guest. Each Mac's answer names its own compiler's
// target, so the device's names its own:
// - cpuType 0x01005247: CPU_ARCH_ABI64 with the device's PCI device id, 0x5247. No Metal slice
//   carries it (Apple's GPUs are 0x01000013, AMD's 0x01000014, Intel's 0x01000015, AIR
//   0x01000017), so no archive or dynamic library holds a slice Metal reads as this device's:
//   the device makes its pipelines from AIR on the host, and its archives are of its own format
//   (RgfxBinaryArchiveFile.hpp).
// - subType 0: the device has one target, whatever the host's GPU.
// - version 1.0.0, versionCombined 0x10000, and driverVersion 0x10000, the same value, as the M3
//   Max (0x30000) and the Intel 630 (0x1a0701) answer theirs.
// Where the guest's Metal has no such class, nil.
- (id)targetDeviceArchitecture
{
	static id answer = rgfxTargetDeviceArchitecture();
	return answer;
}

- (BOOL)hasUnifiedMemory
{
	return _caps.valid() && _caps.identityFlag(kRgfxIdentityHasUnifiedMemory);
}

- (BOOL)isLowPower
{
	return _caps.valid() && _caps.identityFlag(kRgfxIdentityIsLowPower);
}

- (BOOL)isHeadless
{
	return _caps.valid() && _caps.identityFlag(kRgfxIdentityIsHeadless);
}

- (BOOL)isRemovable
{
	return _caps.valid() && _caps.identityFlag(kRgfxIdentityIsRemovable);
}

- (MTLDeviceLocation)location
{
	return static_cast<MTLDeviceLocation>(_caps.size(kRgfxSizeLocation));
}

- (NSUInteger)locationNumber
{
	return _caps.size(kRgfxSizeLocationNumber);
}

- (uint64_t)maxTransferRate
{
	return _caps.size(kRgfxSizeMaxTransferRate);
}

- (uint64_t)peerGroupID
{
	return _caps.size(kRgfxSizePeerGroupId);
}

- (uint32_t)peerIndex
{
	return static_cast<uint32_t>(_caps.size(kRgfxSizePeerIndex));
}

- (uint32_t)peerCount
{
	return static_cast<uint32_t>(_caps.size(kRgfxSizePeerCount));
}

// The bytes the device's resources take in this process: each one it makes counts its
// allocatedSize while it lives, a heap its size (RgfxAllocationCount.hpp, RgfxCounted).
- (NSUInteger)currentAllocatedSize
{
	return _allocationCount ? static_cast<NSUInteger>(_allocationCount->bytes()) : 0;
}

- (std::shared_ptr<RgfxAllocationCount>)rgfxAllocationCount
{
	return _allocationCount;
}

- (uint64_t)recommendedMaxWorkingSetSize
{
	return _caps.size(kRgfxSizeRecommendedMaxWorkingSetSize);
}

// The guest's own logical processor count, at either state of
// shouldMaximizeConcurrentCompilation (rgfxConcurrentCompilationTaskCount, RgfxCaps.hpp, which
// says why), never the host's.
- (NSUInteger)maximumConcurrentCompilationTaskCount
{
	return static_cast<NSUInteger>(rgfxConcurrentCompilationTaskCount());
}

// NO in each new device, then what setShouldMaximizeConcurrentCompilation: set; the count above
// does not follow it.
- (BOOL)shouldMaximizeConcurrentCompilation
{
	return _maximizeCompilation.load(std::memory_order_relaxed);
}

// Kept per device, and passed on to _MTLDevice's setter where the base has it (MTLDevice's from
// macOS 13.3; RgfxMetalPrivate.h), which took every call before the device kept its own: whatever
// the base does with it, which is not measured, it still does. The device's source libraries
// compile through the base, in Metal's compiler service (RgfxCompileOverMetal).
- (void)setShouldMaximizeConcurrentCompilation:(BOOL)maximize
{
	_maximizeCompilation.store(maximize, std::memory_order_relaxed);
	if ([IOGPUMetalDevice instancesRespondToSelector:_cmd])
		[super setShouldMaximizeConcurrentCompilation:maximize];
}

// RgfxMetalDevice has no vendor XPC compiler service, and loading MTLCompiler.framework into the
// caller's own process collides via dyld weak-symbol coalescing with host applications that embed
// their own LLVM (such as Blender/OpenShadingLanguage). Route MTLCompilerConnectionManager's
// serialized buildRequest stream over an isolated out-of-process `reims-mtl-compiler` worker (with
// automatic in-process fallback when process spawning is denied by a tight sandbox).
- (void *)getCompilerConnectionManager:(int)llvmVersion
{
	{
		std::lock_guard<std::mutex> hold(_monolithicCompilers.lock);
		for (const auto &entry : _monolithicCompilers.entries) {
			if (entry && entry->version == llvmVersion)
				return entry->manager;
		}
		char compilerPath[PATH_MAX];
		std::snprintf(compilerPath, sizeof(compilerPath),
		              "/System/Library/PrivateFrameworks/MTLCompiler.framework/Versions/%d/MTLCompiler",
		              llvmVersion);
		using CreateManagerFn = void *(*)(id, int);
		static CreateManagerFn createManager = reinterpret_cast<CreateManagerFn>(
		    dlsym(RTLD_DEFAULT, "MTLCreateCompilerConnectionManager"));
		if (createManager != nullptr && dlopen_preflight(compilerPath)) {
			void *mgr = createManager(self, llvmVersion);
			if (mgr != nullptr) {
				auto *bytes = static_cast<uint8_t *>(mgr);
				int recordedVersion = 0;
				std::memcpy(&recordedVersion, bytes + 0x20, sizeof(recordedVersion));
				void *const *origVt = *reinterpret_cast<void *const *const *>(mgr);
				if (recordedVersion == llvmVersion && origVt != nullptr) {
					auto session = std::make_unique<RgfxCompilerSession>();
					session->version = llvmVersion;
					session->manager = mgr;
					session->origVtable = origVt;
					std::memcpy(session->vtableStorage, origVt - 2, 18 * sizeof(void *));
					void **customVt = session->vtableStorage + 2;
					customVt[13] = reinterpret_cast<void *>(&rgfxBuildRequestVt13);
					*reinterpret_cast<void ***>(mgr) = customVt;
					{
						RgfxCompilerRegistry &reg = rgfxCompilerRegistry();
						std::lock_guard<std::mutex> regHold(reg.lock);
						reg.sessions.push_back(session.get());
					}
					_monolithicCompilers.entries.push_back(std::move(session));
					return mgr;
				}
				reinterpret_cast<void (*)(void *)>(origVt[1])(mgr);
			}
		}
	}
	if ([IOGPUMetalDevice instancesRespondToSelector:_cmd])
		return [super getCompilerConnectionManager:llvmVersion];
	return nullptr;
}

// --- limits (RgfxCaps) -------------------------------------------------------

- (NSUInteger)maxBufferLength
{
	return _caps.size(kRgfxSizeMaxBufferLength);
}

- (NSUInteger)maxThreadgroupMemoryLength
{
	return _caps.valid() ? _caps.limit(kRgfxLimitMaxThreadgroupMemoryLength) : 32768;
}

// The SPI's threadgroup memory, from the device info, where Metal's base answered its feature
// profile's 65536 whatever the host takes: for an x86-64 guest the device's
// maxThreadgroupMemoryLength, as the AMD 5300M and the Intel 630 answer the two alike (65536
// each, macOS 26.7.1, oracle_caps); for an arm64 guest the M3 Max's 65536 against its 32768 (the
// host's device_info.rs, lane_limits).
- (NSUInteger)maxComputeThreadgroupMemory
{
	return _caps.valid() ? _caps.limit(kRgfxLimitMaxComputeThreadgroupMemory) : 32768;
}

- (NSUInteger)maxArgumentBufferSamplerCount
{
	return _caps.size(kRgfxSizeMaxArgumentBufferSamplerCount);
}

- (MTLArgumentBuffersTier)argumentBuffersSupport
{
	return static_cast<MTLArgumentBuffersTier>(_caps.size(kRgfxSizeArgumentBuffersSupport));
}

- (MTLReadWriteTextureTier)readWriteTextureSupport
{
	return static_cast<MTLReadWriteTextureTier>(_caps.size(kRgfxSizeReadWriteTextureSupport));
}

- (NSUInteger)sparseTileSizeInBytes
{
	return _caps.size(kRgfxSizeSparseTileSizeInBytes);
}

- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)format
{
	return _caps.textureBufferAlignment(static_cast<uint64_t>(format));
}

// The format's own linear alignment, the host GPU's (RgfxCaps::minimumLinearTextureAlignment),
// for the formats the x86-64 Macs answer (both answer 256 for each), or in an arm64 guest those
// the M3 Max answers (16 for each); Metal ends the process at every other
// (rgfxEndAtUnalignableLinearFormat). The bundle's own callers ask
// rgfxLinearTextureAlignmentForPixelFormat:, which ends nothing, as Metal's own texture creators
// over a buffer do not end it there.
- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format
{
	rgfxEndAtUnalignableLinearFormat(format, self);
	return [self rgfxLinearTextureAlignmentForPixelFormat:format];
}

- (NSUInteger)rgfxLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)format
{
	return _caps.minimumLinearTextureAlignment(static_cast<uint64_t>(format));
}

- (NSUInteger)linearTextureAlignmentBytes
{
	return _caps.limit(kRgfxLimitLinearTextureAlignmentBytes);
}

- (NSUInteger)deviceLinearTextureAlignmentBytes
{
	return _caps.limit(kRgfxLimitDeviceLinearTextureAlignmentBytes);
}

// Metal's 16 for both, never the host's answer (kRgfxIOSurfaceTextureAlignmentBytes says why):
// CoreAnimation makes no texture of a surface whose rows are not at a multiple of it, and other
// code's surfaces carry rows at IOSurface's own alignment, 64 bytes. CoreAnimation also rounds the
// rows of its own backing stores' IOSurfaces to iosurfaceTextureAlignmentBytes, to no less than 64
// bytes, so on a GPU that takes a linear image in place only at rows a multiple of 256 (RADV) many
// of them are the runtime's shadows: measured in a macOS 11.7.11 guest on a Radeon 780M, 1399
// textures over a cold boot and a 15 s Safari scroll, and 11 answering 512.
- (NSUInteger)iosurfaceTextureAlignmentBytes
{
	return kRgfxIOSurfaceTextureAlignmentBytes;
}

- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes
{
	return kRgfxIOSurfaceTextureAlignmentBytes;
}

- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount
                          sparsePageSize:(MTLSparsePageSize)sparsePageSize
{
	// The host answers one tile for every texture type, as Metal does.
	(void)textureType;
	uint64_t tile[3];
	_caps.sparseTile(static_cast<uint64_t>(pixelFormat), sampleCount,
	                 static_cast<int64_t>(sparsePageSize), tile);
	return MTLSizeMake(tile[0], tile[1], tile[2]);
}

- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount
{
	// Pages of 16 KiB, as Metal's query without a page size.
	return [self sparseTileSizeWithTextureType:textureType
	                               pixelFormat:pixelFormat
	                               sampleCount:sampleCount
	                            sparsePageSize:MTLSparsePageSize16];
}

// --- feature flags (RgfxCaps) ------------------------------------------------

- (BOOL)areProgrammableSamplePositionsSupported
{
	return _caps.valid() && _caps.flag(kRgfxFlagSupportsProgrammableSamplePositions);
}

- (BOOL)areRasterOrderGroupsSupported
{
	return _caps.valid() && _caps.flag(kRgfxFlagAreRasterOrderGroupsSupported);
}

- (BOOL)isDepth24Stencil8PixelFormatSupported
{
	return _caps.valid() && _caps.flag(kRgfxFlagIsDepth24Stencil8PixelFormatSupported);
}

- (BOOL)isFramebufferReadSupported
{
	return _caps.valid() && _caps.flag(kRgfxFlagIsFramebufferReadSupported);
}

// Programmable blending, a fragment function reading its own colour attachments, is answered as
// framebuffer reads are: Metal's devices give both the same answer, YES on the M3 Max and the
// Intel UHD 630 and NO on the AMD Radeon Pro 5300M (measured with respondsToSelector: and the
// method). So it follows the host's isFramebufferReadSupported flag, which the host gives an
// arm64 guest from its GPU and an x86-64 guest as NO.
- (BOOL)supportsProgrammableBlending
{
	return [self isFramebufferReadSupported];
}

- (BOOL)supportsTileShaders
{
	return _caps.valid() && _caps.flag(kRgfxFlagSupportsTileShaders);
}

- (BOOL)supportsNonSquareTileShaders
{
	return _caps.valid() && _caps.flag(kRgfxFlagSupportsNonSquareTileShaders);
}

- (BOOL)supportsImageBlocks
{
	return _caps.valid() && _caps.flag(kRgfxFlagSupportsImageBlocks);
}

- (BOOL)supports32BitFloatFiltering
{
	return _caps.identityFlag(kRgfxIdentitySupports32BitFloatFiltering);
}

- (BOOL)supports32BitMSAA
{
	return _caps.identityFlag(kRgfxIdentitySupports32BitMSAA);
}

- (BOOL)supportsQueryTextureLOD
{
	return _caps.identityFlag(kRgfxIdentitySupportsQueryTextureLOD);
}

- (BOOL)supportsBCTextureCompression
{
	return _caps.identityFlag(kRgfxIdentitySupportsBCTextureCompression);
}

- (BOOL)supportsPullModelInterpolation
{
	return _caps.identityFlag(kRgfxIdentitySupportsPullModelInterpolation);
}

- (BOOL)areBarycentricCoordsSupported
{
	return _caps.identityFlag(kRgfxIdentityAreBarycentricCoordsSupported);
}

- (BOOL)supportsShaderBarycentricCoordinates
{
	return _caps.identityFlag(kRgfxIdentitySupportsShaderBarycentricCoordinates);
}

- (BOOL)supportsDynamicLibraries
{
	return _caps.identityFlag(kRgfxIdentitySupportsDynamicLibraries);
}

- (BOOL)supportsRenderDynamicLibraries
{
	return _caps.identityFlag(kRgfxIdentitySupportsRenderDynamicLibraries);
}

- (BOOL)supportsRaytracing
{
	return _caps.identityFlag(kRgfxIdentitySupportsRaytracing);
}

// The host's answer, where it makes a compute pipeline's handles and tables (its
// FUNCTION_POINTERS feature taken).
- (BOOL)supportsFunctionPointers
{
	return (_caps.features() & RGFX_FEATURE_FUNCTION_POINTERS) != 0 &&
	       _caps.identityFlag(kRgfxIdentitySupportsFunctionPointers);
}

// NO: the bundle carries no render stage's handles or tables (a render pipeline's are
// RGFX_UNSUPPORTED), as the AMD Radeon Pro 5300M answers (measured: macOS 26.7.1, oracle_fnptr).
- (BOOL)supportsFunctionPointersFromRender
{
	return NO;
}

// The device's private compile of a visible function (`v40@0:8@16@24^@32`,
// `v48@0:8@16@24@32^@40`, `v40@0:8@16@24@?32`), as the AMD 5300M and the Intel 630 answer it
// (measured: macOS 26.7.1, tools/oracle/oracle_binfn.m; RgfxBinaryArchive's
// rgfxCompileVisibleFunction:descriptor:archive:): no error, whatever the function and the
// descriptor; the archive form keeps the function in the archive; the handler form calls its
// handler, of one argument, with nil on the caller's thread before it returns. Metal's library
// sends it for MTLFunctionOptionCompileToBinary, and Metal's own link of Core Image's kernels on
// macOS 12 and 13. Where the host makes no function pointers (supportsFunctionPointers NO), each
// answers the unsupported error as before.
- (void)compileVisibleFunction:(id<MTLFunction>)function
                withDescriptor:(id)descriptor
                         error:(NSError **)error
{
	if (![self supportsFunctionPointers]) {
		RGFX_UNSUPPORTED_ERROR(error, "function pointers, where the host makes none");
		return;
	}
	[RgfxBinaryArchive rgfxCompileVisibleFunction:function descriptor:descriptor archive:nil];
}

- (void)compileVisibleFunction:(id<MTLFunction>)function
                withDescriptor:(id)descriptor
      destinationBinaryArchive:(id<MTLBinaryArchive>)archive
                         error:(NSError **)error
{
	if (![self supportsFunctionPointers]) {
		RGFX_UNSUPPORTED_ERROR(error, "function pointers, where the host makes none");
		return;
	}
	[RgfxBinaryArchive rgfxCompileVisibleFunction:function descriptor:descriptor archive:archive];
}

- (void)compileVisibleFunction:(id<MTLFunction>)function
                withDescriptor:(id)descriptor
             completionHandler:(id)completionHandler
{
	NSError *error = nil;
	if (![self supportsFunctionPointers])
		RGFX_UNSUPPORTED_ERROR(&error, "function pointers, where the host makes none");
	else
		[RgfxBinaryArchive rgfxCompileVisibleFunction:function descriptor:descriptor archive:nil];
	if (completionHandler != nil)
		((void (^)(NSError *))completionHandler)(error);
}

// A function's handle of the device (macOS 26's functionHandleWithFunction:, and the SPI's at a
// resource index, `@32@0:8@16Q24`): the AMD 5300M's and the Intel 630's devices raise an
// unrecognized selector at each, answering respondsToSelector: YES (measured: macOS 26.7.1,
// tools/oracle/oracle_binfn.m), and so does this.
- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function
{
	(void)function;
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function
                                      resourceIndex:(NSUInteger)resourceIndex
{
	(void)function;
	(void)resourceIndex;
	[self doesNotRecognizeSelector:_cmd];
	return nil;
}

- (BOOL)supportsRaytracingFromRender
{
	return _caps.identityFlag(kRgfxIdentitySupportsRaytracingFromRender);
}

- (BOOL)supportsPrimitiveMotionBlur
{
	return _caps.identityFlag(kRgfxIdentitySupportsPrimitiveMotionBlur);
}

- (BOOL)supportsPlacementSparse
{
	return _caps.identityFlag(kRgfxIdentitySupportsPlacementSparse);
}

- (BOOL)supportsFamily:(MTLGPUFamily)gpuFamily
{
	// By raw value: the blob lists every family of the host's SDK and -1009, the device-info
	// bit the host reports among them; any other value names no family, and is no.
	return _caps.supportsFamily(static_cast<int64_t>(gpuFamily));
}

#if defined(__arm64__)
// In an arm64 guest, Metal's rules are an Apple GPU's (RgfxAppleRulesDevice): textures, over a
// surface too, views, Shared heaps and linear alignments (rgfxAppleGPU; dgpu-oracle.md, Q34).
- (BOOL)rgfxAppleRules
{
	return YES;
}
#endif

- (BOOL)supportsFeatureSet:(MTLFeatureSet)featureSet
{
	return _caps.supportsFeatureSet(static_cast<uint64_t>(featureSet));
}

- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)samplingPoint
{
	return _caps.supportsCounterSampling(static_cast<uint64_t>(samplingPoint));
}

- (BOOL)supportsVertexAmplificationCount:(NSUInteger)count
{
	// Metal takes every count from 0 up to its largest.
	uint64_t largest = _caps.valid() ? _caps.size(kRgfxSizeLargestVertexAmplificationCount) : 1;
	return count <= largest;
}

// The layer counts the host makes maps of, where it makes them (its RATE_MAPS feature taken).
- (BOOL)supportsRasterizationRateMapWithLayerCount:(NSUInteger)layerCount
{
	if ((_caps.features() & RGFX_FEATURE_RATE_MAPS) == 0)
		return NO;
	return layerCount >= 1 && layerCount <= _caps.size(kRgfxSizeLargestRasterizationRateMapLayerCount);
}

- (BOOL)supportsTextureSampleCount:(NSUInteger)sampleCount
{
	return _caps.valid() && _caps.supportsSampleCount(static_cast<uint32_t>(sampleCount));
}

// --- MTLDeviceSPI (overridden; forward-declared in RgfxMetalPrivate.h) --------

- (NSUInteger)maxVertexSamplers
{
	return _caps.valid() ? _caps.limit(kRgfxLimitMaxVertexSamplers) : 16;
}

- (NSUInteger)maxFragmentTextures
{
	return _caps.valid() ? _caps.limit(kRgfxLimitMaxFragmentTextures) : 128;
}

- (NSUInteger)maxComputeTextures
{
	return _caps.valid() ? _caps.limit(kRgfxLimitMaxComputeTextures) : 128;
}

- (NSUInteger)maxVertexAmplificationCount
{
	return _caps.valid() ? _caps.maxVertexAmplificationCount() : 1;
}

- (BOOL)supportsPrimitiveType:(NSUInteger)primitiveType
{
	return _caps.valid() && _caps.supportsPrimitiveType(static_cast<uint32_t>(primitiveType));
}

// --- MTLDeviceSPI feature queries ----------------------------------------------------------
// The IOGPU base answers each `supports*` query of MTLDeviceSPI from the IOGPU device info, which
// the kext gives all zero, so it answered NO to every one where the M3 Max, the AMD 5300M and the
// Intel UHD 630 all answer YES (measured, tools/base_answers_probe.m; aud-tests-04). The device
// answers those the lane carries out, from the host's answers (RgfxCaps::spiFeature says which
// and why), and leaves the others to the base's NO (tests/protocol_members.txt says why for each).

- (BOOL)supportsArgumentBuffers
{
	return _caps.spiFeature(kRgfxSpiArgumentBuffers);
}

- (BOOL)supportsBaseVertexInstanceDrawing
{
	return _caps.spiFeature(kRgfxSpiBaseVertexInstanceDrawing);
}

- (BOOL)supportsBinaryArchives
{
	return _caps.spiFeature(kRgfxSpiBinaryArchives);
}

- (BOOL)supportsBlackOrWhiteSamplerBorderColors
{
	return _caps.spiFeature(kRgfxSpiBlackOrWhiteSamplerBorderColors);
}

- (BOOL)supportsCombinedMSAAStoreAndResolveAction
{
	return _caps.spiFeature(kRgfxSpiCombinedMSAAStoreAndResolveAction);
}

- (BOOL)supportsComputeMemoryBarrier
{
	return _caps.spiFeature(kRgfxSpiComputeMemoryBarrier);
}

- (BOOL)supportsConcurrentComputeDispatch
{
	return _caps.spiFeature(kRgfxSpiConcurrentComputeDispatch);
}

- (BOOL)supportsCountingOcclusionQuery
{
	return _caps.spiFeature(kRgfxSpiCountingOcclusionQuery);
}

- (BOOL)supportsDepthClipMode
{
	return _caps.spiFeature(kRgfxSpiDepthClipMode);
}

// Render and compute indirect command buffers, where the host makes them, as Metal's devices
// answer YES (measured: M3 Max, AMD 5300M, Intel 630).
- (BOOL)supportsGFXIndirectCommandBuffers
{
	return (_caps.features() & RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS) != 0;
}

- (BOOL)supportsCMPIndirectCommandBuffers
{
	return (_caps.features() & RGFX_FEATURE_INDIRECT_COMMAND_BUFFERS) != 0;
}

// Whether the host makes mesh render pipelines and draws them (RgfxMeshPipelineDevice): its
// MESH_PIPELINES feature taken.
- (BOOL)rgfxMakesMeshPipelines
{
	return (_caps.features() & RGFX_FEATURE_MESH_PIPELINES) != 0;
}

- (BOOL)rgfxMakesOpenCLModePipelines
{
	return (_caps.features() & RGFX_FEATURE_OPENCL_MODE) != 0;
}

// Mesh shaders where the host makes mesh pipelines, as the M3 Max, the AMD 5300M and the Intel 630
// answer YES (measured, tools/base_answers_probe.m, 11-05). Their SPI's supportsMeshShadersInICB
// the x86 Macs answer NO and the M3 Max YES; the device leaves it to the base's NO, as no mesh
// pipeline of it supports indirect command buffers, and requiresMeshShaderEmulation, which the
// x86 Macs answer YES and the M3 Max NO, to the base's NO: the host's GPU draws mesh shaders.
- (BOOL)supportsMeshShaders
{
	return [self rgfxMakesMeshPipelines];
}

- (BOOL)supportsIndirectDrawAndDispatch
{
	return _caps.spiFeature(kRgfxSpiIndirectDrawAndDispatch);
}

- (BOOL)supportsIndirectStageInRegion
{
	return _caps.spiFeature(kRgfxSpiIndirectStageInRegion);
}

- (BOOL)supportsIndirectTessellation
{
	return _caps.spiFeature(kRgfxSpiIndirectTessellation);
}

- (BOOL)supportsLayeredRendering
{
	return _caps.spiFeature(kRgfxSpiLayeredRendering);
}

- (BOOL)supportsLinearTextureFromSharedBuffer
{
	return _caps.spiFeature(kRgfxSpiLinearTextureFromSharedBuffer);
}

- (BOOL)supportsMSAADepthResolve
{
	return _caps.spiFeature(kRgfxSpiMSAADepthResolve);
}

- (BOOL)supportsMSAADepthResolveFilter
{
	return _caps.spiFeature(kRgfxSpiMSAADepthResolveFilter);
}

- (BOOL)supportsMSAAStencilResolve
{
	return _caps.spiFeature(kRgfxSpiMSAAStencilResolve);
}

- (BOOL)supportsMSAAStencilResolveFilter
{
	return _caps.spiFeature(kRgfxSpiMSAAStencilResolveFilter);
}

- (BOOL)supportsMirrorClampToEdgeSamplerMode
{
	return _caps.spiFeature(kRgfxSpiMirrorClampToEdgeSamplerMode);
}

- (BOOL)supportsNonUniformThreadgroupSize
{
	return _caps.spiFeature(kRgfxSpiNonUniformThreadgroupSize);
}

- (BOOL)supportsRenderPassWithoutRenderTarget
{
	return _caps.spiFeature(kRgfxSpiRenderPassWithoutRenderTarget);
}

- (BOOL)supportsResourceHeaps
{
	return _caps.spiFeature(kRgfxSpiResourceHeaps);
}

// NO, as the AMD 5300M and the Intel 630 answer (measured: macOS 26.7.1, tools/base_answers_probe.m
// and oracle_caps), where the IOGPU base answered YES here (measured: the x86-64 guest's device,
// tools/base_answers_probe.m) and the M3 Max answers YES: the device's heaps neither detach nor
// replace their backing (RgfxHeap's detachBacking and replaceBackingWithRanges:readOnly: raise an
// unrecognized selector, as Metal's base heap), so a caller told YES that sends them would end.
- (BOOL)supportsResourceDetachBacking
{
	return NO;
}

- (BOOL)supportsSamplerCompareFunction
{
	return _caps.spiFeature(kRgfxSpiSamplerCompareFunction);
}

- (BOOL)supportsTessellation
{
	return _caps.spiFeature(kRgfxSpiTessellation);
}

- (BOOL)supportsTextureSwizzle
{
	return _caps.spiFeature(kRgfxSpiTextureSwizzle);
}

- (BOOL)supportsViewportAndScissorArray
{
	return _caps.spiFeature(kRgfxSpiViewportAndScissorArray);
}

- (BOOL)supportsArrayOfSamplers
{
	return _caps.spiFeature(kRgfxSpiArrayOfSamplers);
}

- (BOOL)supportsArrayOfTextures
{
	return _caps.spiFeature(kRgfxSpiArrayOfTextures);
}

- (BOOL)supportsFragmentBufferWrites
{
	return _caps.spiFeature(kRgfxSpiFragmentBufferWrites);
}

- (BOOL)supportsInt64
{
	return _caps.spiFeature(kRgfxSpiInt64);
}

- (BOOL)supportsInvariantVertexPosition
{
	return _caps.spiFeature(kRgfxSpiInvariantVertexPosition);
}

- (BOOL)supportsQuadGroup
{
	return _caps.spiFeature(kRgfxSpiQuadGroup);
}

- (BOOL)supportsQuadShufflesAndBroadcast
{
	return _caps.spiFeature(kRgfxSpiQuadShufflesAndBroadcast);
}

- (BOOL)supportsRenderTextureWrites
{
	return _caps.spiFeature(kRgfxSpiRenderTextureWrites);
}

- (BOOL)supportsSIMDGroup
{
	return _caps.spiFeature(kRgfxSpiSIMDGroup);
}

- (BOOL)supportsSIMDShufflesAndBroadcast
{
	return _caps.spiFeature(kRgfxSpiSIMDShufflesAndBroadcast);
}

- (BOOL)supportsShaderMinLODClamp
{
	return _caps.spiFeature(kRgfxSpiShaderMinLODClamp);
}

- (BOOL)supportsStencilFeedback
{
	return _caps.spiFeature(kRgfxSpiStencilFeedback);
}

- (BOOL)supportsTextureCubeArray
{
	return _caps.spiFeature(kRgfxSpiTextureCubeArray);
}

- (BOOL)supportsDynamicAttributeStride
{
	return _caps.spiFeature(kRgfxSpiDynamicAttributeStride);
}

- (BOOL)supportsRasterOrderGroups
{
	return _caps.spiFeature(kRgfxSpiRasterOrderGroups);
}

- (BOOL)supportsSIMDReduction
{
	return _caps.spiFeature(kRgfxSpiSIMDReduction);
}

- (BOOL)supportsTexture2DMultisampleArray
{
	return _caps.spiFeature(kRgfxSpiTexture2DMultisampleArray);
}

- (BOOL)supportsReadWriteTextureArguments
{
	return _caps.spiFeature(kRgfxSpiReadWriteTextureArguments);
}

// --- what Apple's frameworks send the device beyond MTLDevice (RgfxInterop.h) --------
// SkyLight, Core Image and MPS send these; each answers what Metal's device answers, measured
// on the M3 Max (macOS 27), unless it says otherwise.

// The feature profile is the x86 Macs' that the guest's Metal knows (RgfxFeatureProfile.hpp), on
// every host. The others are the host's answers, from the device info: its Metal device's own,
// or, where no Metal device stands for its GPU, the M3 Max's (the Vulkan platform's), and 0 for a
// Metal device that does not respond to one. Measured on the M3 Max (macOS 27): FP configs 0xe
// (half), 0x54 (single) and 0 (double), 40 cores.
- (NSUInteger)featureProfile
{
	static const bool metalHasArchitecture = objc_getClass("MTLArchitecture") != Nil;
	const uint64_t profile = rgfx_profile::forGuest(metalHasArchitecture);
	static std::atomic<bool> logged{false};
	if (!logged.exchange(true)) {
		rgfxLogLine(@"RGFX: feature profile %llu: the guest's Metal %s the MTLArchitecture class "
		            @"(logged once a process)",
		            (unsigned long long)profile, metalHasArchitecture ? "has" : "lacks");
	}
	return profile;
}

- (NSUInteger)halfFPConfig
{
	return _caps.size(kRgfxSizeHalfFpConfig);
}

- (NSUInteger)singleFPConfig
{
	return _caps.size(kRgfxSizeSingleFpConfig);
}

- (NSUInteger)doubleFPConfig
{
	return _caps.size(kRgfxSizeDoubleFpConfig);
}

// `unsigned int`, as Metal's (`I16@0:8`): the host's count, 0 where it has none, on an Apple GPU,
// an arm64 guest's device. Elsewhere, an x86-64 guest's, the device does not respond to it
// (rgfxAnswersGpuCoreCount), as the AMD 5300M's and the Intel 630's do not, and a call raises an
// unrecognized selector, as it does there.
- (unsigned int)gpuCoreCount
{
	if (!rgfxAnswersGpuCoreCount(self)) {
		[self doesNotRecognizeSelector:_cmd];
		return 0;
	}
	return static_cast<unsigned int>(_caps.gpuCoreCount());
}

- (BOOL)respondsToSelector:(SEL)selector
{
	if (selector == @selector(gpuCoreCount))
		return rgfxAnswersGpuCoreCount(self);
	return [super respondsToSelector:selector];
}

// As supportsTextureSampleCount: (the same for each count from 1 to 16).
- (BOOL)supportsSampleCount:(NSUInteger)sampleCount
{
	return [self supportsTextureSampleCount:sampleCount];
}

// NO until set, then what was set.
- (BOOL)metalAssertionsEnabled
{
	return _metalAssertions.load(std::memory_order_relaxed);
}

- (void)setMetalAssertionsEnabled:(BOOL)enabled
{
	_metalAssertions.store(enabled, std::memory_order_relaxed);
}

// A resource type's patching kind: Metal's answers for types 0 to 11, and 0 from 14 on. Types
// 12 and 13 answer values that look read from past the table; 0 here.
- (NSUInteger)resourcePatchingTypeForResourceType:(NSUInteger)resourceType
{
	static const uint8_t kPatching[] = {1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0};
	return resourceType < sizeof(kPatching) ? kPatching[resourceType] : 0;
}

// Metal's writes nothing to `indices` (types 0, 1 and 2 tried), and neither does this.
- (void)reserveResourceIndicesForResourceType:(NSUInteger)resourceType
                                      indices:(uint64_t *)indices
                                   indexCount:(NSUInteger)indexCount
{
	(void)resourceType;
	(void)indices;
	(void)indexCount;
}

// As the public query, whose page size this takes first.
- (MTLSize)tileSizeWithSparsePageSize:(MTLSparsePageSize)sparsePageSize
                          textureType:(MTLTextureType)textureType
                          pixelFormat:(MTLPixelFormat)pixelFormat
                          sampleCount:(NSUInteger)sampleCount
{
	return [self sparseTileSizeWithTextureType:textureType
	                               pixelFormat:pixelFormat
	                               sampleCount:sampleCount
	                            sparsePageSize:sparsePageSize];
}

// The IOSurface properties a surface backing a texture of `descriptor` needs, which SkyLight
// adds its own to: a mutable dictionary of its IOSurfaceAllocSize, the bytes the texture takes
// in the device's layout, as Metal answers in its own. The AMD 5300M and the Intel 630 under
// macOS 26.7.1 answer each a mutable dictionary of IOSurfaceAllocSize and keys of their drivers'
// own (kAMDMTL_*, kIntel*), which only their textures read: AMD's size its GPU's layout's, at a
// page; Intel's the texture's linear rows, with no padding past them (oracle_bundle iosurf.props
// and props2: 18 shapes, formats, usages, mipmaps and arrays). The device's textures read a
// surface's rows in place where they are multiples of the host's linear alignment
// (RgfxIOSurface.h), so its size is the texture's linear rows at that alignment
// (rgfxSurfaceTextureAllocSize). nil for no descriptor, or one no texture has.
- (NSDictionary *)copyIOSurfaceSharedTextureProperties:(MTLTextureDescriptor *)descriptor
{
	if (descriptor == nil)
		return nil;
	const uint64_t align = _caps.linearTextureAlignment();
	uint64_t size = 0;
	if (!rgfxSurfaceTextureAllocSize(static_cast<uint32_t>(descriptor.pixelFormat),
	                                 static_cast<uint32_t>(descriptor.textureType), descriptor.width,
	                                 descriptor.height, descriptor.depth,
	                                 static_cast<uint32_t>(descriptor.mipmapLevelCount),
	                                 descriptor.arrayLength, descriptor.sampleCount,
	                                 align != 0 ? align : 256, &size))
		return nil;
	return [NSMutableDictionary dictionaryWithObject:@(size)
	                                          forKey:(__bridge NSString *)kIOSurfaceAllocSize];
}

// No buffer over an IOSurface, as both x86 Macs answer: the AMD 5300M and the Intel 630 under
// macOS 26.7.1 answer nil for 64 x 64 and 100 x 7 BGRA surfaces and a two-plane 420v one
// (oracle_bundle iosurf.buffer). So no buffer of the device lies over a surface, and each
// answers iosurface NULL (RgfxBuffer).
- (id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)surface
{
	(void)surface;
	return nil;
}

// A buffer of the descriptor's length and options, its bytes copied from `contents` where it
// names some. What the device's buffers cannot be (a pinned or parent GPU address, address
// ranges, a pointer tag, sparse placement, an alignment past the GPU addresses' 32 KiB, an
// IOSurface, or no-copy contents, whose deallocator the descriptor does not answer) is refused.
- (id<MTLBuffer>)newBufferWithDescriptor:(id)descriptor
{
	id<RgfxBufferDescriptorFields> d = descriptor;
	if (d == nil)
		return nil;
	if (d.pinnedGPUAddress != 0 || d.parentGPUAddress != 0 || d.parentGPUSize != 0 ||
	    d.pointerTag != 0 || d.addressRanges != nil || d.placementSparsePageSize != 0) {
		RGFX_UNSUPPORTED("buffer descriptors placing a buffer at a GPU address");
		return nil;
	}
	if (d.alignment > 0x8000 || d.iosurface != nullptr || (d.contents != nullptr && d.noCopy)) {
		RGFX_UNSUPPORTED("buffer descriptors with an alignment past 32 KiB, an IOSurface or "
		                 "no-copy contents");
		return nil;
	}
	if (d.contents != nullptr)
		return [self newBufferWithBytes:d.contents length:d.length options:d.resourceOptions];
	return [self newBufferWithLength:d.length options:d.resourceOptions];
}

// As the public create, with the index range Metal's takes nothing from.
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:
                                    (MTLIndirectCommandBufferDescriptor *)descriptor
                                                              maxCount:(NSUInteger)maxCount
                                                               options:(MTLResourceOptions)options
{
	return [self newIndirectCommandBufferWithDescriptor:descriptor
	                                    maxCommandCount:maxCount
	                                            options:options];
}

// Nil, as Metal's answers.
- (id)newIndirectComputeCommandEncoderWithBuffer:(id<MTLBuffer>)buffer
{
	(void)buffer;
	RGFX_UNSUPPORTED("indirect command encoders (the bundle answers nil, as Metal's device does)");
	return nil;
}

- (id)newIndirectRenderCommandEncoderWithBuffer:(id<MTLBuffer>)buffer
{
	(void)buffer;
	RGFX_UNSUPPORTED("indirect command encoders (the bundle answers nil, as Metal's device does)");
	return nil;
}

- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:
    (MTLVisibleFunctionTableDescriptor *)descriptor
{
	(void)descriptor;
	RGFX_UNSUPPORTED("visible function tables (function pointers)");
	return nil;
}

// As the public creates, with no options.
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:
                                  (MTLTileRenderPipelineDescriptor *)descriptor
                                                                 error:(NSError **)error
{
	return [self newRenderPipelineStateWithTileDescriptor:descriptor
	                                              options:MTLPipelineOptionNone
	                                           reflection:nil
	                                                error:error];
}

- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                               completionHandler:
                                   (MTLNewRenderPipelineStateCompletionHandler)completionHandler
{
	[self newRenderPipelineStateWithTileDescriptor:descriptor
	                                       options:MTLPipelineOptionNone
	                             completionHandler:^(id<MTLRenderPipelineState> state,
	                                                 MTLRenderPipelineReflection *reflection,
	                                                 NSError *error) {
		  (void)reflection;
		  if (completionHandler)
			  completionHandler(state, error);
	  }];
}

// Metal answers objects of its GPU driver's own classes, which the device has no counterpart of.
- (id)newResourceGroupFromResources:(const id<MTLResource> _Nonnull *)resources
                              count:(NSUInteger)count
{
	(void)resources;
	(void)count;
	RGFX_UNSUPPORTED("resource groups");
	return nil;
}

- (id)newTextureLayoutWithDescriptor:(MTLTextureDescriptor *)descriptor
                isHeapOrBufferBacked:(BOOL)isHeapOrBufferBacked
{
	(void)descriptor;
	(void)isHeapOrBufferBacked;
	RGFX_UNSUPPORTED("texture layouts");
	return nil;
}

// Shader profiling's sample buffers: none.
- (BOOL)mapShaderSampleBufferWithBuffer:(void *)buffer
                               capacity:(NSUInteger)capacity
                                   size:(NSUInteger)size
{
	(void)buffer;
	(void)capacity;
	(void)size;
	RGFX_UNSUPPORTED("shader sample buffers (shader profiling)");
	return NO;
}

- (void)unmapShaderSampleBuffer
{
}

@end
