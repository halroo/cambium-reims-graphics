# cambium-reims-graphics

`cambium-reims-graphics` (checked out at `reims-vgpu/` in the [`cambium`](https://github.com/halroo/cambium) superproject) is Cambium's same-kernel, Dual-ABI Metal-over-Vulkan graphics runtime and Mach-O GPU bundle for macOS userspace on Linux.

It is forked from [**`steelbrain/reims-vgpu`**](https://github.com/steelbrain/reims-vgpu) at commit `c8d1416fb76c9691df42765e8a6610e2d8111ff7` and paired with [`cambium-metal2vulkan`](https://github.com/halroo/cambium-metal2vulkan) (forked from [**`steelbrain/metal2vulkan`**](https://github.com/steelbrain/metal2vulkan) at commit `1d75f200c12d139ebdf0ed71e0e1db5debbe4f61`).

---

## Architecture in Cambium

Upstream `reims-vgpu` was built around a cross-VM virtual GPU transport. In Cambium, macOS Mach-O processes and Linux DRM/Vulkan drivers share the **same Linux kernel and process address space**, so `cambium-reims-graphics` replaces the VM boundary with an in-process Dual-ABI bridge:

- **`guest/bundle/` (`reims-graphics.bundle` & `reims-mtl-compiler`)**
  Mach-O `x86_64` user-mode Metal / `IOGPU` driver bundle loaded by unmodified macOS frameworks (`Metal.framework`, `WindowServer`, Quartz, WebKit/Safari). Encodes Metal device, command buffer, pipeline, argument buffer, and drawable calls into shared ABI records (`reims_graphics_wire.h` / `m2v_unix_ffi.h`).
- **`crates/reims-unixlib/` (`libm2v_unix.so`, `reims-publish`, `m2v-unix-host`)**
  Linux ELF `x86_64` Rust runtime loaded into the Mach-O process via Cambium's `core/unixlib.c` loader. Executes Vulkan 1.3 rendering and compute against the host Linux Mesa Vulkan ICD (such as Intel `ANV` on `/dev/dri/renderD128`), calls `cambium-metal2vulkan` for Apple AIR / `.metallib` → SPIR-V translation, imports `IOSurface` backing memory via `udmabuf` / PRIME DMA-BUF, and submits scanout buffers to Cambium's in-kernel DRM KMS client (`drm_macho_client`).
- **`crates/reims-vgpu-graphics/` & `crates/reims-vgpu-vulkan/`**
  Shared ABI record definitions, Metal state lowering, and the Vulkan `ash` device/queue/descriptor backend.

---

## Building & Packaging

`cambium-reims-graphics` is built and packaged from the `cambium` superproject root (using the pinned Rust toolchain in [`rust-toolchain.toml`](rust-toolchain.toml) and `sources/reims-gpu.json` in the superproject):

1. **Full A2251 OSS bundle build**:
   ```sh
   python3 tools/build-a2251-oss-bundle.py \
     --build-kernel release \
     --build-reims \
     --output-dir build/cambium-a2251-try
   ```
2. **Standalone component commands** (run from the `cambium` superproject root):
   - Check submodule ancestry and write Cargo path overrides for `cambium-metal2vulkan`:
     ```sh
     python3 tools/prepare-reims.py --cargo-config build/reims-cargo-config.toml
     ```
   - Build `libm2v_unix.so` and `reims-publish`:
     ```sh
     cargo --config build/reims-cargo-config.toml build \
       --manifest-path reims-vgpu/Cargo.toml \
       -p reims-unixlib --release
     ```
   - Cross-compile and ad-hoc sign `reims-graphics.bundle` + `reims-mtl-compiler` (`LLVM 23.1.6`, `MacOSX27.2.sdk`, `rcodesign 0.29.0`):
     ```sh
     python3 tools/reims-bundle-build.py reims-vgpu build/reims-unix-bundle
     ```
   - Stage `reims-runtime.cpio` together with the host Vulkan ICD runtime:
     ```sh
     python3 tools/reims-stage.py --icds intel build/reims-stage
     ```

See `docs/a2251.md` in the `cambium` superproject for host package and toolchain setup instructions.

---

## Licensing

`cambium-reims-graphics` retains upstream `reims-vgpu` licensing: **`GPL-2.0-or-later OR LGPL-3.0-or-later`**, at your option.

- See [`LICENSE`](LICENSE) and [`LICENSES/`](LICENSES) (`GPL-2.0-or-later.txt`, `LGPL-3.0-or-later.txt`, `GPL-3.0-or-later.txt`) for full license texts.
- Original source code in [`crates/reims-unixlib/`](crates/reims-unixlib) is licensed under **`MIT`** (see [`crates/reims-unixlib/LICENSE`](crates/reims-unixlib/LICENSE)); compiled binaries linking `reims-vgpu-*` and `cambium-metal2vulkan` remain governed by `GPL-2.0-or-later OR LGPL-3.0-or-later`.
- Individual files carrying separate upstream notices (such as Khronos MIT notices on SPIR-V headers) and external dependencies (`cambium-metal2vulkan` and Cargo crates) retain their own licenses.
