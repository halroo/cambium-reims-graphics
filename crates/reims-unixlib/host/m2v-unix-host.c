// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <asm/prctl.h>
#include <dirent.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "../include/m2v_unix_ffi.h"

extern void *_dl_allocate_tls(void *mem);
extern void _dl_deallocate_tls(void *tcb, int dealloc_tcb);
extern void __ctype_init(void);

#define TCB_POOL_CAP 128

static uint8_t *g_main_tcb;
static uint8_t *g_bootstrap_tcb;
static uint64_t g_stack_guard;
static uint64_t g_pointer_guard;
static ptrdiff_t g_tid_offset = -1;
static atomic_flag g_pool_lock = ATOMIC_FLAG_INIT;
static uint8_t *g_tcb_pool[TCB_POOL_CAP];
static size_t g_tcb_pool_count;

__attribute__((no_stack_protector))
static inline long raw_arch_prctl(int code, unsigned long addr)
{
	long ret;
	__asm__ volatile("syscall"
	                 : "=a"(ret)
	                 : "a"((long)SYS_arch_prctl), "D"((long)code), "S"(addr)
	                 : "rcx", "r11", "memory");
	return ret;
}

__attribute__((no_stack_protector))
static inline int32_t raw_gettid(void)
{
	long ret;
	__asm__ volatile("syscall"
	                 : "=a"(ret)
	                 : "a"((long)SYS_gettid)
	                 : "rcx", "r11", "memory");
	return (int32_t)ret;
}

__attribute__((no_stack_protector))
static inline void pool_lock(void)
{
	while (atomic_flag_test_and_set_explicit(&g_pool_lock, memory_order_acquire))
		__builtin_ia32_pause();
}

__attribute__((no_stack_protector))
static inline void pool_unlock(void)
{
	atomic_flag_clear_explicit(&g_pool_lock, memory_order_release);
}

static void *m2v_host_init_tls(void)
{
	uint64_t fs = 0;
	raw_arch_prctl(ARCH_GET_FS, (unsigned long)&fs);
	g_main_tcb = (uint8_t *)(uintptr_t)fs;
	*(int32_t *)(g_main_tcb + 0x18) = 1; /* header.multiple_threads = 1 */
	memcpy(&g_stack_guard, g_main_tcb + 0x28, 8);
	memcpy(&g_pointer_guard, g_main_tcb + 0x30, 8);

	g_bootstrap_tcb = (uint8_t *)_dl_allocate_tls(NULL);
	if (g_bootstrap_tcb) {
		*(void **)(g_bootstrap_tcb + 0x00) = g_bootstrap_tcb;
		*(void **)(g_bootstrap_tcb + 0x10) = g_bootstrap_tcb;
		*(int32_t *)(g_bootstrap_tcb + 0x18) = 1;
		memcpy(g_bootstrap_tcb + 0x28, &g_stack_guard, 8);
		memcpy(g_bootstrap_tcb + 0x30, &g_pointer_guard, 8);
	}

	int32_t my_tid = raw_gettid();
	for (size_t off = 0x80; off < 0x500; off += 4) {
		int32_t val = 0;
		memcpy(&val, g_main_tcb + off, 4);
		if (val == my_tid) {
			g_tid_offset = (ptrdiff_t)off;
			break;
		}
	}
	return g_main_tcb;
}

__attribute__((no_stack_protector))
static void *m2v_host_attach_tls(void)
{
	uint64_t cur_fs = 0;
	raw_arch_prctl(ARCH_GET_FS, (unsigned long)&cur_fs);
	if (cur_fs != 0)
		return (void *)(uintptr_t)cur_fs;

	int32_t tid = raw_gettid();
	uint8_t *tcb = NULL;
	int from_pool = 0;

	pool_lock();
	if (g_tcb_pool_count > 0) {
		tcb = g_tcb_pool[--g_tcb_pool_count];
		from_pool = 1;
	} else if (g_bootstrap_tcb) {
		raw_arch_prctl(ARCH_SET_FS, (unsigned long)g_bootstrap_tcb);
		tcb = (uint8_t *)_dl_allocate_tls(NULL);
		if (tcb) {
			*(void **)(tcb + 0x00) = tcb;
			*(void **)(tcb + 0x10) = tcb;
			*(int32_t *)(tcb + 0x18) = 1;
			memcpy(tcb + 0x28, &g_stack_guard, 8);
			memcpy(tcb + 0x30, &g_pointer_guard, 8);
		}
	}
	if (tcb) {
		*(int32_t *)(tcb + 0x18) = 1;
		if (g_tid_offset > 0)
			*(int32_t *)(tcb + g_tid_offset) = tid;
		raw_arch_prctl(ARCH_SET_FS, (unsigned long)tcb);
	} else {
		raw_arch_prctl(ARCH_SET_FS, 0UL);
	}
	pool_unlock();

	if (tcb && !from_pool)
		__ctype_init();
	return tcb;
}

__attribute__((no_stack_protector))
static void m2v_host_recycle_tls(void *ptr)
{
	uint8_t *tcb = (uint8_t *)ptr;
	if (!tcb || tcb == g_main_tcb || tcb == g_bootstrap_tcb)
		return;

	pool_lock();
	if (g_tcb_pool_count < TCB_POOL_CAP) {
		if (g_tid_offset > 0)
			*(int32_t *)(tcb + g_tid_offset) = 0;
		g_tcb_pool[g_tcb_pool_count++] = tcb;
		raw_arch_prctl(ARCH_SET_FS, 0UL);
	} else if (g_bootstrap_tcb) {
		raw_arch_prctl(ARCH_SET_FS, (unsigned long)g_bootstrap_tcb);
		_dl_deallocate_tls(tcb, 1);
		raw_arch_prctl(ARCH_SET_FS, 0UL);
	}
	pool_unlock();
}

static void setup_unixroot_env(void)
{
	unsigned int euid = (unsigned int)geteuid();
	char user_cache[128];
	char mesa_cache[128];
	snprintf(user_cache, sizeof(user_cache), "/reims/cache/u%u", euid);
	snprintf(mesa_cache, sizeof(mesa_cache), "/reims/cache/u%u/mesa", euid);
	(void)mkdir(user_cache, 0755);
	(void)mkdir(mesa_cache, 0755);

	setenv("HOME", "/reims", 0);
	setenv("REIMS_CACHE_DIR", user_cache, 1);
	setenv("XDG_CACHE_HOME", user_cache, 1);
	setenv("MESA_SHADER_CACHE_DIR", mesa_cache, 1);
	unsetenv("MESA_SHADER_CACHE_DISABLE");
	unsetenv("MESA_DISK_CACHE_SINGLE_FILE");
	setenv("MESA_DISK_CACHE_MULTI_FILE", "1", 0);

	/*
	 * Ask Venus for the result of vkQueueSubmit, not GPU completion.
	 * A one-way submit can turn DEVICE_LOST into a fatal renderer ring
	 * while the runtime only sees timeouts on an unchanged feedback slot.
	 * Leave explicit Venus settings and native Vulkan drivers alone.
	 */
	setenv("VN_PERF", "no_async_queue_submit", 0);

	if (!getenv("VK_DRIVER_FILES")) {
		DIR *d = opendir("/etc/vulkan/icd.d");
		if (d) {
			char icds[1024] = {0};
			size_t used = 0;
			struct dirent *ent;
			while ((ent = readdir(d)) != NULL) {
				size_t len = strlen(ent->d_name);
				if (len < 6 || strcmp(ent->d_name + len - 5, ".json") != 0)
					continue;
				int n = snprintf(icds + used, sizeof(icds) - used, "%s/etc/vulkan/icd.d/%s",
				                 used > 0 ? ":" : "", ent->d_name);
				if (n > 0 && used + (size_t)n < sizeof(icds))
					used += (size_t)n;
			}
			closedir(d);
			if (used > 0)
				setenv("VK_DRIVER_FILES", icds, 1);
		}
	}
}

__attribute__((noreturn))
static void return_to_caller(M2vHostHandshake *hs)
{
	__asm__ volatile("movq 0(%0), %%rsp\n\t"
	                 "movq 8(%0), %%rbp\n\t"
	                 "movq 16(%0), %%rbx\n\t"
	                 "movq 24(%0), %%r12\n\t"
	                 "movq 32(%0), %%r13\n\t"
	                 "movq 40(%0), %%r14\n\t"
	                 "movq 48(%0), %%r15\n\t"
	                 "jmp *56(%0)\n\t"
	                 :
	                 : "r"(hs)
	                 : "memory");
	__builtin_unreachable();
}

static void *noop_pthread_entry(void *arg)
{
	return arg;
}

/*
 * Darwin pthreads / libdispatch workers are created by Darwin's libsystem_pthread, not glibc's
 * pthread_create(). Spawning one dummy Linux pthread transitions glibc/ld-linux/libstdc++ out of
 * single-threaded mode (__libc_single_threaded = 0, arena mutexes & atomic refcounts enabled).
 */
static void force_glibc_multithreaded(void)
{
	pthread_t th;
	if (pthread_create(&th, NULL, noop_pthread_entry, NULL) == 0)
		pthread_join(th, NULL);
}

/*
 * Pre-load all Vulkan ICD shared objects declared in /etc/vulkan/icd.d/ JSON manifests before
 * allocating g_bootstrap_tcb so GLRO(dl_tls_static_size) and initial DTV slots already include
 * every ICD's static/dynamic TLS modules.
 */
static void preload_vulkan_icds(void)
{
	DIR *d = opendir("/etc/vulkan/icd.d");
	if (!d)
		return;
	struct dirent *ent;
	while ((ent = readdir(d)) != NULL) {
		size_t len = strlen(ent->d_name);
		if (len < 6 || strcmp(ent->d_name + len - 5, ".json") != 0)
			continue;
		char path[256];
		snprintf(path, sizeof(path), "/etc/vulkan/icd.d/%s", ent->d_name);
		FILE *fp = fopen(path, "r");
		if (!fp)
			continue;
		char buf[2048];
		size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
		fclose(fp);
		buf[n] = '\0';
		const char *key = strstr(buf, "\"library_path\"");
		if (!key)
			continue;
		const char *colon = strchr(key + 14, ':');
		if (!colon)
			continue;
		const char *q1 = strchr(colon + 1, '"');
		if (!q1)
			continue;
		const char *q2 = strchr(q1 + 1, '"');
		if (!q2 || (size_t)(q2 - (q1 + 1)) >= sizeof(path))
			continue;
		size_t plen = (size_t)(q2 - (q1 + 1));
		memcpy(path, q1 + 1, plen);
		path[plen] = '\0';
		(void)dlopen(path, RTLD_NOW | RTLD_LOCAL);
	}
	closedir(d);
}

int main(int argc, char **argv)
{
	if (argc < 2)
		_exit(99);
	uintptr_t addr = (uintptr_t)strtoull(argv[1], NULL, 16);
	M2vHostHandshake *hs = (M2vHostHandshake *)addr;

	setup_unixroot_env();
	force_glibc_multithreaded();

	void *handle = dlopen("/reims/libm2v_unix.so", RTLD_NOW | RTLD_GLOBAL);
	if (!handle) {
		const char *err = dlerror();
		snprintf(hs->error, sizeof(hs->error), "dlopen(/reims/libm2v_unix.so): %s",
		         err ? err : "unknown");
		hs->status = -1;
		return_to_caller(hs);
	}
	preload_vulkan_icds();

	const M2vApi *(*get_api)(void) = (const M2vApi *(*)(void))dlsym(handle, "m2v_get_api");
	if (!get_api) {
		const char *err = dlerror();
		snprintf(hs->error, sizeof(hs->error), "dlsym(m2v_get_api): %s", err ? err : "unknown");
		hs->status = -2;
		return_to_caller(hs);
	}

	/* Allocate main + bootstrap TCB AFTER dlopen so dynamic TLS covers libm2v_unix.so! */
	hs->main_tcb = m2v_host_init_tls();
	if (!g_bootstrap_tcb) {
		snprintf(hs->error, sizeof(hs->error), "_dl_allocate_tls failed");
		hs->status = -3;
		return_to_caller(hs);
	}

	const M2vApi *api = get_api();
	if (!api || api->abi_version != M2V_ABI_VERSION) {
		snprintf(hs->error, sizeof(hs->error), "m2v_get_api ABI mismatch");
		hs->status = -4;
		return_to_caller(hs);
	}

	hs->abi_version = M2V_ABI_VERSION;
	hs->attach_tls = m2v_host_attach_tls;
	hs->recycle_tls = m2v_host_recycle_tls;
	hs->api = api;
	hs->status = 0;
	return_to_caller(hs);
}
