# The reims-graphics Metal GPUBundle (`reims-graphics.bundle`): direct dual-ABI C++ core and
# Objective-C++ `IOGPUMetalDevice` / `MTLDevice` wrapper classes.
#
#   make            build the C++ core objects (x86_64)
#   make test       build + run bundle checks (AIR argument reader, base-class check,
#                   protocol members check, and static bundle checks)
#   make autorelease-check
#                   static autorelease-pointer check over the built bundle
#   make bundle     compile + bundle-link the x86_64 loadable bundle (`build/reims-graphics.bundle`)
#   make package    package and ad-hoc sign `reims-graphics.bundle`
#   make clean      remove build/
#
# Everything lands in build/, never committed.

SDK     ?= $(shell xcrun --sdk macosx --show-sdk-path)
# ARCH is the guest's arch (serialiser core, the bundle and its checks); NATIVE is this
# Mac's arch (the wire round trip against the host's library, and the native objects
# the bundle's sync check reads). No inline comments on these two: make keeps
# the spaces before a `#`, and a trailing space breaks the object paths below.
ARCH    ?= x86_64
NATIVE  ?= $(shell uname -m)
WIRE     = ../../crates/reims-vgpu-graphics/include
UNIXFFI  = ../../crates/reims-unixlib/include
BUILD    = build

CXX      = xcrun clang++

# Shared flags. The serialiser check already builds -Wall -Wextra -Werror; the
# shell holds to the same bar. The deployment target is macOS 11.0, the oldest
# release the guest kexts serve: every symbol the SDK marks newer is then a weak
# import, which dyld leaves NULL on a release that lacks it, where a strong one
# would make dyld refuse the whole bundle. A tool that sets its own
# -mmacosx-version-min later on its line overrides it.
CXXFLAGS = -isysroot $(SDK) -mmacosx-version-min=11.0 -std=c++17 -Os \
	-Wall -Wextra -Werror -Wno-unused-parameter \
	-I src -I $(WIRE) -I $(UNIXFFI)

# ObjC++ (.mm) also needs ARC and three warning suppressions (unguarded-availability-new:
# we target the running OS's SPI; deprecated-declarations: the device protocol has members
# Apple deprecated on macOS 27 — location/peer*/locationNumber/didModifyRange — that we still
# implement for MTLDevice/MTLBuffer conformance and older guests; objc-protocol-method-
# implementation: the device's category split implements MTLDevice protocol methods in
# categories whose primary class declares the conformance).
OBJCXXFLAGS = -fobjc-arc -Wno-unguarded-availability-new -Wno-deprecated-declarations \
	-Wno-objc-protocol-method-implementation
# The macOS 27 SDK's names the ObjC++ files use, declared ahead of each file on an older SDK
# (src/RgfxSdkCompat.h); compile lines only, as a link would take it as an unused argument.
SDK_COMPAT = -include src/RgfxSdkCompat.h
# The protocol-completeness diagnostics: a Metal protocol member a wrapper class leaves out is
# a warning, never an error, so what is left shows on every build of the file. A member the
# device does not support is not left out: it is marked RGFX_UNSUPPORTED (src/RgfxUnsupported.h),
# and the bundle's build prints how many there are. The device's own files (RgfxMetalDevice*.mm)
# keep them quiet: its members live in its categories and in the IOGPU base, which these
# diagnostics do not see, so they would list every member. tools/protocol_audit.m checks
# the device at run time instead, through the base.
PROTOCOL_WARN  = -Wprotocol -Wincomplete-implementation -Wobjc-protocol-property-synthesis \
	-Wno-error=protocol -Wno-error=incomplete-implementation \
	-Wno-error=objc-protocol-property-synthesis
PROTOCOL_QUIET = -Wno-protocol -Wno-incomplete-implementation \
	-Wno-objc-protocol-property-synthesis
PROTOCOL_FLAGS = $(PROTOCOL_WARN)
FRAMEWORKS  = -framework Metal -framework Foundation -framework IOKit -framework IOSurface
# The device shell subclasses IOGPUMetalDevice, whose ObjC class symbol
# (_OBJC_CLASS_$_IOGPUMetalDevice) is a hard link-time dependency. It lives in
# the private IOGPU framework, which the SDK ships a .tbd stub for. We link it
# TWO-LEVEL (not dynamic_lookup) so the bundle records an LC_LOAD_DYLIB for
# IOGPU and dyld auto-loads it at the bundle's load in the guest, resolving the
# superclass — exactly as Apple's AppleParavirtGPUMetalIOGPUFamily.bundle does.
# A flat-namespace dynamic_lookup of this symbol does NOT resolve when Metal
# dlopens the plugin (Metal's process is two-level; IOGPU's symbols aren't in
# the flat namespace), so the class never realises and MTLCopyAllDevices=0.
PRIVFW      = -F $(SDK)/System/Library/PrivateFrameworks -framework IOGPU

HEADERS      = $(wildcard src/*.hpp) $(wildcard src/*.h) $(UNIXFFI)/m2v_unix_ffi.h
TESTHEADERS  = $(wildcard tests/*.hpp)

# Direct dual-ABI core (C++).
CORE_SRCS = src/RgfxCaps.cpp src/RgfxUnixRuntime.cpp \
	src/RgfxSerializer.cpp src/RgfxEncoder.cpp \
	src/RgfxLibraryKey.cpp \
	src/RgfxFunctionConstants.cpp \
	src/RgfxBinaryArchiveFile.cpp src/RgfxAirArguments.cpp \
	src/RgfxSlabs.cpp \
	src/RgfxMetallibWriter.cpp src/RgfxGLLowering.cpp \
	src/RgfxClMode.cpp src/RgfxLog.cpp src/RgfxFiles.cpp

# The whole Metal shell (ObjC++): wrappers + the device. Goes in the bundle. Globbed
# so each later slice's wrappers + category are picked up with no Makefile edit.
SHELL_SRCS = $(wildcard src/*.mm)
# The NSObject-based wrappers alone: the device shell + its category slices subclass the
# Apple-private base, so they compile only into the bundle, never the shell unit test.
WRAP_SRCS  = $(filter-out $(wildcard src/RgfxMetalDevice*.mm),$(wildcard src/*.mm))

# Objects are kept per-arch (so the x86_64 and native builds never clobber) and
# split core/ (C++) vs shell/ (ObjC++) so each compile rule has a unique target
# directory — GNU make 3.81 mishandles two pattern rules sharing one target dir.
CORE_OBJ_ARCH  = $(CORE_SRCS:src/%.cpp=$(BUILD)/obj/$(ARCH)/core/%.o)
SHELL_OBJ_ARCH = $(SHELL_SRCS:src/%.mm=$(BUILD)/obj/$(ARCH)/shell/%.o)
WRAP_OBJ_ARCH  = $(WRAP_SRCS:src/%.mm=$(BUILD)/obj/$(ARCH)/shell/%.o)
CORE_OBJ_NAT   = $(CORE_SRCS:src/%.cpp=$(BUILD)/obj/$(NATIVE)/core/%.o)
WRAP_OBJ_NAT   = $(WRAP_SRCS:src/%.mm=$(BUILD)/obj/$(NATIVE)/shell/%.o)

AIR_TESTBIN   = $(BUILD)/air_arguments_test
INHERIT_TESTBIN = $(BUILD)/inherited_tests
MEMBERS_TESTBIN = $(BUILD)/protocol_members_tests
BUNDLEBIN     = $(BUILD)/reims-graphics.bundle
COMPILERBIN   = $(BUILD)/reims-mtl-compiler

all: $(CORE_OBJ_ARCH)

# --- compile rules (per arch; C++ and ObjC++) --------------------------------

$(BUILD)/obj/$(ARCH)/core/%.o: src/%.cpp $(HEADERS) $(WIRE)/reims_graphics_wire.h Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) -c $< -o $@

$(BUILD)/obj/$(ARCH)/shell/%.o: src/%.mm $(HEADERS) $(WIRE)/reims_graphics_wire.h Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) $(SDK_COMPAT) $(PROTOCOL_FLAGS) -c $< -o $@

$(BUILD)/obj/$(NATIVE)/core/%.o: src/%.cpp $(HEADERS) $(WIRE)/reims_graphics_wire.h Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(NATIVE) $(CXXFLAGS) -c $< -o $@

$(BUILD)/obj/$(NATIVE)/shell/%.o: src/%.mm $(HEADERS) $(WIRE)/reims_graphics_wire.h Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(NATIVE) $(CXXFLAGS) $(OBJCXXFLAGS) $(SDK_COMPAT) $(PROTOCOL_FLAGS) -c $< -o $@

# The device's files keep the protocol diagnostics quiet (above).
$(patsubst src/%.mm,$(BUILD)/obj/$(ARCH)/shell/%.o,$(wildcard src/RgfxMetalDevice*.mm)): \
	PROTOCOL_FLAGS = $(PROTOCOL_QUIET)

# --- the AIR argument reader's check (x86_64, Rosetta) ------------------------
# The reader (src/RgfxAirArguments.*) over a .metallib Apple's Metal compiler builds here from
# tests/air_arguments.metal, never committed; its function constants against the library's CNST
# tags (src/RgfxFunctionConstants.*). AIR_MODULE is the compiler's module of every function of the
# source, which `metallib` splits into the library's one module a function: the reader's answers
# for a module of several entry points.
AIR_LIB = $(BUILD)/air_arguments.metallib
AIR_MODULE = $(BUILD)/air_arguments.air
# The same library built for macOS 26, whose functions Metal's library reflection answers
# (tests/protocol_tests.mm, test_argument_encoders_of_bindings).
AIR_REFLECTED = $(BUILD)/air_arguments_reflected.metallib

$(AIR_REFLECTED): tests/air_arguments.metal Makefile
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -std=metal3.1 -mmacosx-version-min=26.0 tests/air_arguments.metal -o $@

$(AIR_LIB): tests/air_arguments.metal Makefile
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -c -std=metal3.1 -mmacosx-version-min=14.0 tests/air_arguments.metal \
		-o $(AIR_MODULE)
	xcrun -sdk macosx metallib $(AIR_MODULE) -o $@

# Pipelines' reflection (src/RgfxPipelineReflection.*) over the oracle probe's library
# (tools/oracle/oracle_reflection.metal), built for macOS 26 and Metal 3.0 as build.sh builds it,
# whose pipelines' reflection the x86 Macs' answers were measured over; never committed.
ORACLE_REFLECTION_LIB = $(BUILD)/oracle_reflection.metallib

$(ORACLE_REFLECTION_LIB): tools/oracle/oracle_reflection.metal Makefile
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -c -std=metal3.0 -mmacosx-version-min=26.0 tools/oracle/oracle_reflection.metal \
		-o $(BUILD)/oracle_reflection.air
	xcrun -sdk macosx metallib $(BUILD)/oracle_reflection.air -o $@

# The overlapping arguments' functions of the oracle probe oracle_overlap
# (tools/oracle/oracle_overlap.metal), built for macOS 26 and Metal 3.0 as build.sh builds it, whose
# specialisations the x86 Macs' and the M3 Max's answers were measured over; never committed.
ORACLE_OVERLAP_LIB = $(BUILD)/oracle_overlap.metallib

$(ORACLE_OVERLAP_LIB): tools/oracle/oracle_overlap.metal Makefile
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -c -std=metal3.0 -mmacosx-version-min=26.0 tools/oracle/oracle_overlap.metal \
		-o $(BUILD)/oracle_overlap.air
	xcrun -sdk macosx metallib $(BUILD)/oracle_overlap.air -o $@

# The stage input attributes' functions of the oracle probe oracle_fnreflect
# (tools/oracle/oracle_fnreflect.metal), built for macOS 26 and Metal 3.0 as build.sh builds it, whose
# functions' attributes the x86 Macs' and the M3 Max's answers were measured over, and the shell
# tests' own (tests/stage_attributes.metal); never committed.
ORACLE_FNREFLECT_LIB = $(BUILD)/oracle_fnreflect.metallib
STAGE_ATTRIBUTES_LIB = $(BUILD)/stage_attributes.metallib

$(ORACLE_FNREFLECT_LIB): tools/oracle/oracle_fnreflect.metal Makefile
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -c -std=metal3.0 -mmacosx-version-min=26.0 tools/oracle/oracle_fnreflect.metal \
		-o $(BUILD)/oracle_fnreflect.air
	xcrun -sdk macosx metallib $(BUILD)/oracle_fnreflect.air -o $@

$(STAGE_ATTRIBUTES_LIB): tests/stage_attributes.metal Makefile
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -c -std=metal3.1 -mmacosx-version-min=14.0 tests/stage_attributes.metal \
		-o $(BUILD)/stage_attributes.air
	xcrun -sdk macosx metallib $(BUILD)/stage_attributes.air -o $@

# The shell tests' functions of arguments under function constants (tests/predicated_arguments.metal),
# built for macOS 26 and Metal 3.0 as the oracle probe that measured them was; never committed.
PREDICATED_ARGUMENTS_LIB = $(BUILD)/predicated_arguments.metallib

$(PREDICATED_ARGUMENTS_LIB): tests/predicated_arguments.metal Makefile
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -c -std=metal3.0 -mmacosx-version-min=26.0 tests/predicated_arguments.metal \
		-o $(BUILD)/predicated_arguments.air
	xcrun -sdk macosx metallib $(BUILD)/predicated_arguments.air -o $@

# The shell tests' functions of arguments at locations function constants give
# (tests/undecided_locations.metal), built for macOS 26 and Metal 3.0; never committed.
UNDECIDED_LOCATIONS_LIB = $(BUILD)/undecided_locations.metallib

$(UNDECIDED_LOCATIONS_LIB): tests/undecided_locations.metal Makefile
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -c -std=metal3.0 -mmacosx-version-min=26.0 tests/undecided_locations.metal \
		-o $(BUILD)/undecided_locations.air
	xcrun -sdk macosx metallib $(BUILD)/undecided_locations.air -o $@

# The library of pipeline_reflection_check's c_atomic_texture case, of a language Metal 3.0 has not
# (tools/oracle/oracle_reflection_31.metal); never committed.
ORACLE_REFLECTION_31_LIB = $(BUILD)/oracle_reflection_31.metallib

$(ORACLE_REFLECTION_31_LIB): tools/oracle/oracle_reflection_31.metal Makefile
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -c -std=metal3.1 -mmacosx-version-min=26.0 tools/oracle/oracle_reflection_31.metal \
		-o $(BUILD)/oracle_reflection_31.air
	xcrun -sdk macosx metallib $(BUILD)/oracle_reflection_31.air -o $@

# The same reader over modules built for macOS 10.12, of LLVM 3.5's metadata nodes
# (tests/air_arguments_old.metal).
AIR_OLD_LIB = $(BUILD)/air_arguments_old.metallib

$(AIR_OLD_LIB): tests/air_arguments_old.metal Makefile
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -c -std=macos-metal1.2 -mmacosx-version-min=10.12 \
		tests/air_arguments_old.metal -o $(BUILD)/air_arguments_old.air
	xcrun -sdk macosx metallib $(BUILD)/air_arguments_old.air -o $@

# The same reader, and pipelines' reflection, over modules built for macOS 11, whose AIR names no
# air.address_space on a buffer argument (tests/air_arguments_11.metal).
AIR_11_LIB = $(BUILD)/air_arguments_11.metallib

$(AIR_11_LIB): tests/air_arguments_11.metal Makefile
	@mkdir -p $(@D)
	xcrun -sdk macosx metal -c -std=macos-metal2.3 -mmacosx-version-min=11.0 \
		tests/air_arguments_11.metal -o $(BUILD)/air_arguments_11.air
	xcrun -sdk macosx metallib $(BUILD)/air_arguments_11.air -o $@

# The repo's committed metallibs, which Apple's compiler built from our own sources: the reader
# finds every function of them (tests/air_arguments_test.cpp).
COMMITTED_METALLIBS = ../../tests/suite/fixtures/shaders:../../crates/reims-vgpu-vulkan/metallibs

AIR_TESTOBJS = $(BUILD)/obj/$(ARCH)/core/RgfxAirArguments.o \
	$(BUILD)/obj/$(ARCH)/core/RgfxFunctionConstants.o

$(AIR_TESTBIN): $(AIR_TESTOBJS) tests/air_arguments_test.cpp $(HEADERS) Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(AIR_TESTOBJS) tests/air_arguments_test.cpp -o $@

# --- the device's base-class check (x86_64, Rosetta) --------------------------
# Loads the bundle and checks, at run time, that every creator of the device's base classes is
# answered by the device or listed as left to the base (tests/inherited_tests.mm).

$(INHERIT_TESTBIN): tests/inherited_tests.mm Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) tests/inherited_tests.mm -framework Foundation \
		-o $@

# --- the protocol members' check (x86_64, Rosetta) ----------------------------
# Loads the bundle and checks every member of every Metal protocol its classes adopt, with each
# one's SPI counterpart and the members only older guests' protocols carry
# (tests/protocol_members_releases.txt), against the register tests/protocol_members.txt,
# reading the members' bodies from src/: a member the
# register does not list, or one listed as carried out whose body does nothing or answers a
# constant, fails (tests/protocol_members_tests.mm).

$(MEMBERS_TESTBIN): tests/protocol_members_tests.mm Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) tests/protocol_members_tests.mm \
		-framework Foundation -o $@

test: $(AIR_TESTBIN) $(AIR_LIB) $(AIR_OLD_LIB) $(AIR_11_LIB) $(ORACLE_REFLECTION_LIB) \
	$(INHERIT_TESTBIN) $(MEMBERS_TESTBIN) $(BUNDLEBIN) $(WRAP_OBJ_NAT) $(CORE_OBJ_NAT)
	bash tests/bundle_exit_check.sh $(BUNDLEBIN) $(CORE_OBJ_ARCH) $(SHELL_OBJ_ARCH)
	RGFX_AIR_ARGUMENTS=$(AIR_LIB) RGFX_AIR_MODULE=$(AIR_MODULE) RGFX_AIR_ARGUMENTS_OLD=$(AIR_OLD_LIB) \
		RGFX_AIR_ARGUMENTS_11=$(AIR_11_LIB) RGFX_ORACLE_REFLECTION=$(ORACLE_REFLECTION_LIB) \
		RGFX_COMMITTED_METALLIBS=$(COMMITTED_METALLIBS) arch -$(ARCH) $(AIR_TESTBIN)
	arch -$(ARCH) $(INHERIT_TESTBIN) $(BUNDLEBIN)
	arch -$(ARCH) $(MEMBERS_TESTBIN) $(BUNDLEBIN) tests/protocol_members.txt \
		tests/protocol_members_releases.txt src
	bash tests/bundle_files_check.sh $(BUNDLEBIN)
	bash tests/bundle_sync_check.sh $(BUNDLEBIN) src $(WRAP_OBJ_NAT) $(CORE_OBJ_NAT)
	bash tests/bundle_log_check.sh $(BUNDLEBIN) Info.plist src/RgfxLog.hpp
	python3 -I -B tests/bundle_autorelease_check.py --sources src $(BUNDLEBIN)

autorelease-check: $(BUNDLEBIN)
	python3 -I -B tests/bundle_autorelease_check.py $(BUNDLEBIN)

# --- the loadable bundle (x86_64, device shell included) ---------------------
# The IOGPUMetalDevice superclass is linked two-level against IOGPU (PRIVFW), so
# dyld auto-loads IOGPU and resolves the device shell's base class when Metal
# dlopens the plugin in the guest. The remaining private Metal SPI (instance
# methods, resolved via the base at runtime) stays -undefined dynamic_lookup.

bundle: $(BUNDLEBIN) $(COMPILERBIN)

# arm64e: the linker's message-send stubs (__objc_stubs) in their small form, which branch to
# objc_msgSend's own stub. In their default form each loads objc_msgSend from a slot of the
# authenticated GOT of its own, and ld (ld-27106.1) then makes two slots for objc_msgSend, one
# for those stubs and one for its call stub, and gives each its slot in either order from one
# link to the next: the bundle's bytes, and so RgfxGate's, alternated between two builds of one
# tree (measured on the M3 Max, 2026-11-08; docs/lessons.md). One slot, one build.
BUNDLE_LDFLAGS = $(if $(filter arm64e,$(ARCH)),-Wl$(comma)-objc_stubs_small)
comma := ,

$(BUNDLEBIN): $(CORE_OBJ_ARCH) $(SHELL_OBJ_ARCH) Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) $(BUNDLE_LDFLAGS) \
		-bundle -undefined dynamic_lookup $(FRAMEWORKS) $(PRIVFW) \
		$(CORE_OBJ_ARCH) $(SHELL_OBJ_ARCH) -o $@
	@echo "$(notdir $@): $$(cat src/*.mm | grep -o 'RGFX_UNSUPPORTED[A-Z_]*(' | wc -l | tr -d ' ')" \
	      "members marked RGFX_UNSUPPORTED (src/RgfxUnsupported.h)"

$(COMPILERBIN): tools/reims_mtl_compiler.cpp Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) -fblocks $(BUNDLE_LDFLAGS) tools/reims_mtl_compiler.cpp -o $@

# --- the installable bundle: the directory Metal loads from /Library/GPUBundles -----
# Contents/Info.plist and Contents/MacOS/reims-graphics, ad-hoc signed: WindowServer is a
# platform process, whose Library Validation refuses an unsigned bundle (dlopen error 71),
# whatever amfi_get_out_of_my_way says; an ad-hoc signature it takes. The tarball is the same
# directory, as the guest install takes it.
#
# Contents/Resources/wire-version-N, empty, names the wire's version the bundle speaks
# (RGFX_VERSION in the wire header): the kext registers its accelerator only for a bundle
# carrying the marker of its own version (guest/kext/src/RgfxBundlePaths.hpp; design.md, "The
# wire's version"). It lies under the signature, as every file of the bundle does.

PACKAGE    = $(BUILD)/package/reims-graphics.bundle
PACKAGETGZ = $(BUILD)/reims-graphics.bundle.tgz
WIRE_H       = ../../crates/reims-vgpu-graphics/include/reims_graphics_wire.h
WIRE_VERSION = $(shell sed -n 's/^\#define RGFX_VERSION \([0-9][0-9]*\)$$/\1/p' $(WIRE_H))

package: $(PACKAGETGZ)

# PACKAGE_ARCHS: the architectures the installable bundle's executable carries; one is ARCH's
# build itself, more are each built with ARCH set to it and joined with lipo. An arm64 guest
# runs arm64e system processes (WindowServer) and arm64 apps, and Metal loads the bundle into
# both, so its package is PACKAGE_ARCHS="arm64e arm64".
PACKAGE_ARCHS ?= $(ARCH)
ifeq ($(words $(PACKAGE_ARCHS)),1)
PACKAGEBIN = $(BUNDLEBIN)
else
PACKAGEBIN = $(BUILD)/reims-graphics.universal
PACKAGESLICES = $(foreach a,$(PACKAGE_ARCHS),$(BUILD)/reims-graphics-$(a).bundle)
.PHONY: package-slices
package-slices:
	@for a in $(PACKAGE_ARCHS); do \
		$(MAKE) ARCH=$$a PACKAGE_ARCHS=$$a BUILD=$(BUILD) BUNDLEBIN=$(BUILD)/reims-graphics-$$a.bundle bundle || exit 1; \
	done
$(PACKAGEBIN): package-slices
	lipo -create $(PACKAGESLICES) -output $@
endif

$(PACKAGETGZ): $(PACKAGEBIN) $(COMPILERBIN) Info.plist $(WIRE_H) Makefile
	@test -n "$(WIRE_VERSION)" || { echo "no RGFX_VERSION in $(WIRE_H)"; exit 1; }
	rm -rf $(PACKAGE)
	@mkdir -p $(PACKAGE)/Contents/MacOS $(PACKAGE)/Contents/Resources
	plutil -lint Info.plist > /dev/null
	cp Info.plist $(PACKAGE)/Contents/Info.plist
	cp $(PACKAGEBIN) $(PACKAGE)/Contents/MacOS/reims-graphics
	cp $(COMPILERBIN) $(PACKAGE)/Contents/MacOS/reims-mtl-compiler
	codesign --force --sign - $(PACKAGE)/Contents/MacOS/reims-mtl-compiler
	: > $(PACKAGE)/Contents/Resources/wire-version-$(WIRE_VERSION)
	codesign --force --sign - $(PACKAGE)
	codesign -v --strict $(PACKAGE)
	COPYFILE_DISABLE=1 tar -C $(dir $(PACKAGE)) -czf $@ reims-graphics.bundle
	@echo "$(notdir $@): $(PACKAGE), ad-hoc signed"

# --- the guest's correctness sweep (tools/sweep; sweep.m says what it checks) ----------------
# One binary for ARCH (x86_64, the guest's; ARCH=arm64 for an Apple-silicon Mac), run in a guest
# or on a Mac, never in `make test`: it needs the system frameworks on a real device.
SWEEP_SRCS = $(wildcard tools/sweep/*.m)
SWEEP_FW   = -framework Foundation -framework CoreGraphics -framework ImageIO -framework Metal \
	-framework MetalPerformanceShaders -framework CoreImage -framework AVFoundation \
	-framework CoreMedia -framework CoreVideo -framework VideoToolbox -framework Accelerate \
	-framework QuartzCore
SWEEPBIN   = $(BUILD)/sweep-$(ARCH)

sweep: $(SWEEPBIN)

$(SWEEPBIN): $(SWEEP_SRCS) $(wildcard tools/sweep/*.h) Makefile
	@mkdir -p $(@D)
	xcrun clang -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=14.0 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter $(SWEEP_SRCS) $(SWEEP_FW) -o $@

# --- the GPU benchmark (tools/bench; bench.m says what each case measures) ---------------------
# One binary for ARCH (x86_64, a guest's or an Intel Mac's; ARCH=arm64 for an Apple-silicon Mac),
# run on a real device, never in `make test`. Its shaders compile from source at run time.
BENCHBIN = $(BUILD)/bench-$(ARCH)

bench: $(BENCHBIN)

$(BENCHBIN): tools/bench/bench.m Makefile
	@mkdir -p $(@D)
	xcrun clang -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=14.0 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter tools/bench/bench.m -framework Foundation \
		-framework Metal -framework MetalPerformanceShaders -framework QuartzCore -framework AppKit -o $@

# --- what resources cost (tools/res; res.m says what each case measures) -----------------------
# One binary for ARCH (x86_64, a guest's or an Intel Mac's; ARCH=arm64 for an Apple-silicon Mac),
# run on a real device, never in `make test`.
RESBIN = $(BUILD)/res-$(ARCH)

res: $(RESBIN)

$(RESBIN): tools/res/res.m Makefile
	@mkdir -p $(@D)
	xcrun clang -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=14.0 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter tools/res/res.m -framework Foundation \
		-framework Metal -framework IOSurface -o $@

# --- the command buffer's fixed cost and latency (tools/submit_probe.m says what each case does) --
# One binary for ARCH (x86_64, a guest's or an Intel Mac's; ARCH=arm64 for an Apple-silicon Mac),
# run on a real device, never in `make test`.
SUBMITBIN = $(BUILD)/submit_probe-$(ARCH)

submit-probe: $(SUBMITBIN)

$(SUBMITBIN): tools/submit_probe.m Makefile
	@mkdir -p $(@D)
	xcrun clang -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=14.0 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter tools/submit_probe.m -framework Foundation \
		-framework Metal -o $@

# --- the uploads into Managed resources (tools/upload_probe.m says what each case measures) -------
# One binary for ARCH (x86_64, a guest's or an Intel Mac's; ARCH=arm64 for an Apple-silicon Mac),
# run on a real device, never in `make test`.
UPLOADBIN = $(BUILD)/upload_probe-$(ARCH)

upload-probe: $(UPLOADBIN)

$(UPLOADBIN): tools/upload_probe.m Makefile
	@mkdir -p $(@D)
	xcrun clang -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=14.0 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter tools/upload_probe.m -framework Foundation \
		-framework Metal -o $@

# --- Managed textures made and freed on a thread with no autorelease pool (tools/managed_loop.mm says
# what it checks). One binary for ARCH (x86_64, a guest's or an Intel Mac's; ARCH=arm64 for an
# Apple-silicon Mac), run on a real device, never in `make test`.
MANAGEDLOOPBIN = $(BUILD)/managed_loop-$(ARCH)

managed-loop: $(MANAGEDLOOPBIN)

$(MANAGEDLOOPBIN): tools/managed_loop.mm Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=14.0 -std=c++17 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter tools/managed_loop.mm -framework Foundation \
		-framework Metal -o $@

# --- a command buffer that names a buffer the host refused (tools/refused_probe.mm says what it
# checks). One binary for ARCH (x86_64, a guest's; ARCH=arm64 for an Apple-silicon Mac), run on a
# real device, never in `make test`.
REFUSEDPROBEBIN = $(BUILD)/refused_probe-$(ARCH)

refused-probe: $(REFUSEDPROBEBIN)

$(REFUSEDPROBEBIN): tools/refused_probe.mm Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=11.0 -std=c++17 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter tools/refused_probe.mm -framework Foundation \
		-framework Metal -o $@

# --- a texture shared across processes (tools/shtex_probe.m says what each case checks) -----------
# One binary for ARCH (x86_64, a guest's or an Intel Mac's; ARCH=arm64 for an Apple-silicon Mac),
# run on a real device, never in `make test`.
SHTEXBIN = $(BUILD)/shtex_probe-$(ARCH)

shtex-probe: $(SHTEXBIN)

$(SHTEXBIN): tools/shtex_probe.m Makefile
	@mkdir -p $(@D)
	xcrun clang -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=14.0 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter tools/shtex_probe.m -framework Foundation \
		-framework Metal -framework IOSurface -o $@

# --- the CPU's encodes into indirect command buffers and writes into IOSurfaces (tools/icb_probe.m
# says what each case measures). One binary for ARCH, run on a real device, never in `make test`.
ICBBIN = $(BUILD)/icb_probe-$(ARCH)

icb-probe: $(ICBBIN)

$(ICBBIN): tools/icb_probe.m Makefile
	@mkdir -p $(@D)
	xcrun clang -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=14.0 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter tools/icb_probe.m -framework Foundation \
		-framework Metal -framework IOSurface -o $@

# --- the hot encoder calls' cost (tools/encode_probe.m says what each case measures) -------------
# One binary for ARCH (x86_64, a guest's or an Intel Mac's; ARCH=arm64 for an Apple-silicon Mac),
# run on a real device, never in `make test`.
ENCODEBIN = $(BUILD)/encode_probe-$(ARCH)

encode-probe: $(ENCODEBIN)

$(ENCODEBIN): tools/encode_probe.m Makefile
	@mkdir -p $(@D)
	xcrun clang -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=14.0 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter tools/encode_probe.m -framework Foundation \
		-framework Metal -o $@

# --- the shader and pipeline costs (tools/pipelines; pipelines.m says what each case measures) --
# One binary for ARCH (x86_64, a guest's or an Intel Mac's; ARCH=arm64 for an Apple-silicon Mac),
# run on a real device, never in `make test`. Its source compiles in (pipelines_source.h, from
# pipelines.metal) for newLibraryWithSource:, and into PIPELINES_LIBS metallibs, one nonce each,
# for newLibraryWithData:. Their nonces come from PIPELINES_SEED (default: the build's clock), so
# a new build's metallibs are new to every cache. Built for macOS 14 and Metal 3.0, which a
# guest's Metal on macOS 26 takes.
PIPELINESBIN  = $(BUILD)/pipelines-$(ARCH)
PIPELINES_LIBDIR = $(BUILD)/pipelines-metallibs
PIPELINES_LIBS = 8
PIPELINES_SEED ?= $(shell expr $$(date +%s) % 1000000 + 1000000)

pipelines: $(PIPELINESBIN) $(PIPELINES_LIBDIR)/stamp

$(BUILD)/pipelines_source.h: tools/pipelines/pipelines.metal Makefile
	@mkdir -p $(@D)
	cd tools/pipelines && xxd -i -n pipelines_metal pipelines.metal > ../../$@

$(PIPELINESBIN): tools/pipelines/pipelines.m $(BUILD)/pipelines_source.h Makefile
	@mkdir -p $(@D)
	xcrun clang -arch $(ARCH) -isysroot $(SDK) -mmacosx-version-min=14.0 -fobjc-arc -O2 \
		-Wall -Wextra -Werror -Wno-unused-parameter -I $(BUILD) tools/pipelines/pipelines.m \
		-framework Foundation -framework Metal -o $@

$(PIPELINES_LIBDIR)/stamp: tools/pipelines/pipelines.metal Makefile
	@mkdir -p $(@D)
	rm -f $(@D)/pipelines-*.metallib $(@D)/*.air
	for i in $$(seq 0 $$(($(PIPELINES_LIBS) - 1))); do \
		n=$$(( $(PIPELINES_SEED) * 16 + i )); \
		xcrun -sdk macosx metal -c -std=metal3.0 -mmacosx-version-min=14.0 -DRGFX_NONCE=$${n}u \
			tools/pipelines/pipelines.metal -o $(@D)/p$$i.air && \
		xcrun -sdk macosx metallib $(@D)/p$$i.air -o $(@D)/pipelines-$$(printf %02d $$i).metallib || exit 1; \
	done
	rm -f $(@D)/*.air
	echo $(PIPELINES_SEED) > $@

# --- the stitchable reflection's check against Metal's own (tools/reflection_check.mm) ---------
# One binary for ARCH (x86_64, a guest's or an Intel Mac's; ARCH=arm64 for an Apple-silicon Mac),
# run on a real device, never in `make test`: it compares with Metal's own compiler's answers.
# Its library is the AIR reader's (AIR_LIB).
REFLECTBIN = $(BUILD)/reflection_check-$(ARCH)

reflection-check: $(REFLECTBIN) $(AIR_LIB)

$(REFLECTBIN): tools/reflection_check.mm src/RgfxReflection.mm src/RgfxAirArguments.cpp $(HEADERS) Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) -mmacosx-version-min=14.0 -x objective-c++ \
		tools/reflection_check.mm src/RgfxReflection.mm -x c++ src/RgfxAirArguments.cpp \
		-framework Foundation -framework Metal -o $@

# --- pipelines' reflection's check against Metal's own (tools/pipeline_reflection_check.mm) ------
# As reflection-check: one binary for ARCH, run on a real device (an x86 Mac's: the answers the
# bundle's are of), never in `make test`. Its library is ORACLE_REFLECTION_LIB.
PIPEREFLECTBIN = $(BUILD)/pipeline_reflection_check-$(ARCH)

pipeline-reflection-check: $(PIPEREFLECTBIN) $(ORACLE_REFLECTION_LIB) $(ORACLE_REFLECTION_31_LIB)

$(PIPEREFLECTBIN): tools/pipeline_reflection_check.mm tools/oracle/oracle_walk.h src/RgfxPipelineReflection.mm \
	src/RgfxAirArguments.cpp $(HEADERS) Makefile
	@mkdir -p $(@D)
	$(CXX) -arch $(ARCH) $(CXXFLAGS) $(OBJCXXFLAGS) -I tools -mmacosx-version-min=26.0 -x objective-c++ \
		tools/pipeline_reflection_check.mm src/RgfxPipelineReflection.mm -x c++ src/RgfxAirArguments.cpp \
		-framework Foundation -framework Metal -o $@

clean:
	rm -rf $(BUILD)

.PHONY: all test autorelease-check bundle package sweep bench pipelines res submit-probe upload-probe managed-loop \
	refused-probe \
	shtex-probe icb-probe encode-probe reflection-check pipeline-reflection-check clean

