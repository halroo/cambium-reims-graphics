// SPDX-License-Identifier: GPL-2.0-or-later OR LGPL-3.0-or-later
/*
 * Out-of-process Metal source/AIR compiler helper (`reims-mtl-compiler`).
 *
 * Runs `MTLCompiler.framework` (`MTLCodeGenServiceCreate` / `MTLCodeGenServiceBuildRequest`) in a
 * clean helper address space over anonymous pipes so host applications that link their own LLVM
 * symbols (such as Blender's OpenShadingLanguage `liboslexec.dylib`) never collide with
 * `libGPUCompilerImplLazy.dylib` through dyld weak-symbol coalescing.
 */

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

struct ReqHeader {
	int32_t pluginId;
	uint32_t requestType;
	uint32_t requestSize;
};

struct RepHeader {
	int32_t errorCode;
	uint32_t replySize;
	uint32_t errorSize;
};

bool readExact(int fd, void *dst, size_t len)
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

bool writeExact(int fd, const void *src, size_t len)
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

} // namespace

int main(int argc, char **argv)
{
	if (argc < 2)
		return 2;

	std::signal(SIGPIPE, SIG_IGN);

	int maxFd = getdtablesize();
	if (maxFd <= 3 || maxFd > 4096)
		maxFd = 1024;
	for (int fd = 3; fd < maxFd; ++fd)
		::close(fd);

	int llvmVersion = std::atoi(argv[1]);
	if (llvmVersion <= 0)
		return 2;

	char compilerPath[PATH_MAX];
	std::snprintf(compilerPath, sizeof(compilerPath),
	              "/System/Library/PrivateFrameworks/MTLCompiler.framework/Versions/%d/MTLCompiler",
	              llvmVersion);

	void *handle = dlopen(compilerPath, RTLD_LAZY | RTLD_LOCAL);
	if (handle == nullptr)
		return 3;

	using CreateFn = void *(*)(const std::string &);
	using BuildFn = void (*)(void *, int, unsigned int, const void *, size_t,
	                         void (^)(int, const void *, size_t, const char *));

	auto createFn = reinterpret_cast<CreateFn>(dlsym(handle, "MTLCodeGenServiceCreate"));
	auto buildFn = reinterpret_cast<BuildFn>(dlsym(handle, "MTLCodeGenServiceBuildRequest"));
	if (createFn == nullptr || buildFn == nullptr)
		return 4;

	std::string serviceName("com.apple.MTLCompilerService");
	void *service = createFn(serviceName);
	if (service == nullptr)
		return 5;

	std::vector<uint8_t> reqBuf;
	for (;;) {
		ReqHeader req = {};
		if (!readExact(STDIN_FILENO, &req, sizeof(req)))
			break;
		if (req.requestSize > (256u << 20))
			return 6;
		reqBuf.resize(req.requestSize);
		if (req.requestSize > 0 && !readExact(STDIN_FILENO, reqBuf.data(), req.requestSize))
			break;

		int32_t outErr = 2;
		std::vector<uint8_t> outReply;
		std::string outErrStr;
		int32_t *pErr = &outErr;
		std::vector<uint8_t> *pReply = &outReply;
		std::string *pErrStr = &outErrStr;

		buildFn(service, req.pluginId, req.requestType,
		        req.requestSize > 0 ? reqBuf.data() : nullptr, req.requestSize,
		        ^(int err, const void *rep, size_t repLen, const char *errStr) {
			        *pErr = static_cast<int32_t>(err);
			        if (rep != nullptr && repLen > 0) {
				        const auto *bytes = static_cast<const uint8_t *>(rep);
				        pReply->assign(bytes, bytes + repLen);
			        }
			        if (errStr != nullptr)
				        pErrStr->assign(errStr);
		        });

		RepHeader rep = {
		    outErr,
		    static_cast<uint32_t>(outReply.size()),
		    static_cast<uint32_t>(outErrStr.size()),
		};
		if (!writeExact(STDOUT_FILENO, &rep, sizeof(rep)))
			break;
		if (!outReply.empty() && !writeExact(STDOUT_FILENO, outReply.data(), outReply.size()))
			break;
		if (!outErrStr.empty() && !writeExact(STDOUT_FILENO, outErrStr.data(), outErrStr.size()))
			break;
	}
	return 0;
}
