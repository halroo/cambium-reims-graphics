// SPDX-License-Identifier: MIT
//! One-shot brokerless publisher (`reims-publish`):
//! 1. Prepares the confined `/reims-unixroot` Linux runtime tree (verifying `/macos` is absent).
//! 2. Probes the host Vulkan GPU via `RtPlatform` and writes `/reims-unixroot/reims/cache/device_caps.bin`.
//! 3. Sets `/reims-unixroot` on `/dev/darwin-unixlib` (`DARWIN_UNIXLIB_SET_ROOT`).
//! 4. Publishes the live GPU + KMS display sink directly via `MACHO_REIMS_PUBLISH_DIRECT` on
//!    `/dev/macho-reims`, then exits `0` leaving **0 background daemons**.

#![allow(missing_docs)]

use std::env;
use std::ffi::CString;
use std::fs::{self, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use m2v_unix::caps::{build_device_info_and_model, write_cached_caps};
use m2v_unix::ffi_types::{
    DARWIN_UNIXLIB_SET_ROOT, MACHO_REIMS_PUBLISH_DIRECT, MachoReimsDirectPublish,
    DarwinUnixlibRootReq,
};
use reims_vgpu_vulkan::RtPlatform;

fn mkdir_mode(path: &Path, mode: u32) -> io::Result<()> {
    fs::create_dir_all(path)?;
    fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
    Ok(())
}

fn cstring(p: &Path) -> io::Result<CString> {
    CString::new(p.as_os_str().as_encoded_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains NUL"))
}

fn umount_detach(dst: &Path) {
    if let Ok(c) = cstring(dst) {
        // SAFETY: `c` is a NUL-terminated path.
        unsafe {
            let _ = libc::umount2(c.as_ptr(), libc::MNT_DETACH);
        }
    }
}

fn bind_dir_if_exists(src: &Path, dst: &Path) -> io::Result<()> {
    if !src.is_dir() {
        return Ok(());
    }
    mkdir_mode(dst, 0o755)?;
    umount_detach(dst);
    let src_c = cstring(src)?;
    let dst_c = cstring(dst)?;
    // SAFETY: valid NUL-terminated paths for `MS_BIND | MS_REC`.
    let rc = unsafe {
        libc::mount(
            src_c.as_ptr(),
            dst_c.as_ptr(),
            std::ptr::null(),
            libc::MS_BIND | libc::MS_REC,
            std::ptr::null(),
        )
    };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn bind_file_if_exists(src: &Path, dst: &Path) -> io::Result<()> {
    if !src.exists() {
        return Ok(());
    }
    if let Some(parent) = dst.parent() {
        mkdir_mode(parent, 0o755)?;
    }
    let _ = OpenOptions::new().create(true).write(true).open(dst)?;
    umount_detach(dst);
    let src_c = cstring(src)?;
    let dst_c = cstring(dst)?;
    // SAFETY: valid NUL-terminated paths for file `MS_BIND`.
    let rc = unsafe {
        libc::mount(
            src_c.as_ptr(),
            dst_c.as_ptr(),
            std::ptr::null(),
            libc::MS_BIND,
            std::ptr::null(),
        )
    };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn copy_exec(src: &Path, dst: &Path) -> io::Result<()> {
    let _ = fs::remove_file(dst);
    fs::copy(src, dst)?;
    fs::set_permissions(dst, fs::Permissions::from_mode(0o755))?;
    Ok(())
}

fn chmod_if_exists(path: &Path, mode: u32) {
    if path.exists() {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
    }
}

// Never attach the selected Vulkan device to another GPU's DRM lifetime.
// Older ICDs may have only PCI information, or no topology at all.
fn open_render_node(
    drm: Option<(u32, u32)>,
    pci: Option<(u32, u32, u32, u32)>,
) -> Result<(PathBuf, fs::File), String> {
    let mut candidates = Vec::new();
    let entries = fs::read_dir("/dev/dri").map_err(|e| format!("read /dev/dri: {e}"))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("read DRM node: {e}"))?;
        let name = entry.file_name();
        if !name.as_encoded_bytes().starts_with(b"renderD") {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = path.metadata() else { continue };
        if !meta.file_type().is_char_device() {
            continue;
        }
        if let Some((major, minor)) = drm {
            if (libc::major(meta.rdev()), libc::minor(meta.rdev())) != (major, minor) {
                continue;
            }
        } else if let Some((domain, bus, device, function)) = pci {
            let target = Path::new("/sys/class/drm").join(name).join("device");
            let expected = format!("{domain:04x}:{bus:02x}:{device:02x}.{function:x}");
            if !target.canonicalize().is_ok_and(|p| p.ends_with(expected)) {
                continue;
            }
        }
        candidates.push((path, meta.rdev()));
    }
    let [(path, rdev)] = candidates.as_slice() else {
        return Err(format!(
            "Vulkan device {drm:?} {pci:?} matches {} render nodes",
            candidates.len()
        ));
    };
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    if !file
        .metadata()
        .is_ok_and(|m| m.file_type().is_char_device() && m.rdev() == *rdev)
    {
        return Err("DRM node changed during Vulkan publication".to_owned());
    }
    Ok((path.clone(), file))
}

fn read_pci_ids_for_render_node(node: &Path) -> (u32, u32) {
    let Some(name) = node.file_name().and_then(|s| s.to_str()) else {
        return (0, 0);
    };
    let base = PathBuf::from(format!("/sys/class/drm/{name}/device"));
    let parse_hex = |p: PathBuf| -> u32 {
        fs::read_to_string(p)
            .ok()
            .and_then(|s| {
                let t = s.trim().trim_start_matches("0x").trim_start_matches("0X");
                u32::from_str_radix(t, 16).ok()
            })
            .unwrap_or(0)
    };
    (parse_hex(base.join("vendor")), parse_hex(base.join("device")))
}

fn setup_unixroot(src_dir: &Path, cache_src: Option<&Path>) -> Result<PathBuf, String> {
    let root = Path::new("/reims-unixroot");
    mkdir_mode(root, 0o755).map_err(|e| format!("mkdir /reims-unixroot: {e}"))?;
    mkdir_mode(&root.join("dev"), 0o755).map_err(|e| format!("mkdir dev: {e}"))?;
    mkdir_mode(&root.join("tmp"), 0o1777).map_err(|e| format!("mkdir tmp: {e}"))?;
    mkdir_mode(&root.join("reims"), 0o755).map_err(|e| format!("mkdir reims: {e}"))?;

    let unix_cache = root.join("reims/cache");
    mkdir_mode(&unix_cache, 0o1777).map_err(|e| format!("mkdir reims/cache: {e}"))?;
    if let Some(ext_cache) = cache_src
        && ext_cache.is_dir()
        && ext_cache != unix_cache
    {
        let _ = fs::set_permissions(ext_cache, fs::Permissions::from_mode(0o1777));
        bind_dir_if_exists(ext_cache, &unix_cache)
            .map_err(|e| format!("bind cache {}: {e}", ext_cache.display()))?;
    }
    mkdir_mode(&unix_cache.join("mesa"), 0o1777)
        .map_err(|e| format!("mkdir reims/cache/mesa: {e}"))?;

    if let Ok(entries) = fs::read_dir("/dev/dri") {
        for ent in entries.flatten() {
            let p = ent.path();
            if p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("renderD"))
            {
                chmod_if_exists(&p, 0o666);
            }
        }
    }
    chmod_if_exists(Path::new("/dev/udmabuf"), 0o666);

    for dir in [
        "/lib",
        "/lib64",
        "/usr",
        "/etc",
        "/sys",
        "/proc",
        "/dev/dri",
        "/dev/shm",
    ] {
        let rel = dir.trim_start_matches('/');
        bind_dir_if_exists(Path::new(dir), &root.join(rel))
            .map_err(|e| format!("bind {dir}: {e}"))?;
    }
    for dev in ["/dev/null", "/dev/zero", "/dev/urandom", "/dev/udmabuf"] {
        let rel = dev.trim_start_matches('/');
        bind_file_if_exists(Path::new(dev), &root.join(rel))
            .map_err(|e| format!("bind {dev}: {e}"))?;
    }

    copy_exec(&src_dir.join("m2v-unix-host"), &root.join("reims/m2v-unix-host"))
        .map_err(|e| format!("copy m2v-unix-host: {e}"))?;
    copy_exec(&src_dir.join("libm2v_unix.so"), &root.join("reims/libm2v_unix.so"))
        .map_err(|e| format!("copy libm2v_unix.so: {e}"))?;

    if root.join("macos").exists() {
        return Err("SECURITY VIOLATION: /macos exists inside /reims-unixroot".to_owned());
    }
    Ok(unix_cache)
}

fn run() -> Result<(), String> {
    let src_dir = env::args()
        .nth(1)
        .map_or_else(|| PathBuf::from("/reims"), PathBuf::from);
    let ext_cache = env::var_os("REIMS_CACHE_DIR").map(PathBuf::from);

    let unix_cache = setup_unixroot(&src_dir, ext_cache.as_deref())?;

    // Probe Vulkan via RtPlatform and cache RgfxDeviceInfo for zero-Vulkan-init caps reads.
    let platform = RtPlatform::new();
    let Some(device) = platform.system_default_device() else {
        return Err("RtPlatform::system_default_device() found no usable Vulkan GPU".to_owned());
    };
    let (info, model) = build_device_info_and_model(&device);
    let caps_path = unix_cache.join("device_caps.bin");
    write_cached_caps(&caps_path, &info)
        .map_err(|e| format!("write {}: {e}", caps_path.display()))?;
    let _ = fs::set_permissions(&caps_path, fs::Permissions::from_mode(0o644));

    let gpu_name = std::str::from_utf8(&info.name[..(info.name_len as usize).min(info.name.len())])
        .unwrap_or("reims-graphics")
        .to_owned();
    let working_set = info.sizes[0].max(512 << 20);
    let unified = info.identity_flags[3] != 0;
    let gpu = device.host_gpu();

    // Release probe Vulkan device cleanly before publishing to userland.
    drop(device);
    let _ = platform.let_go_of_device(std::time::Duration::from_secs(2));

    // 1. Register `/reims-unixroot` on `/dev/darwin-unixlib`.
    let unixlib_file = OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/darwin-unixlib")
        .map_err(|e| format!("open /dev/darwin-unixlib: {e}"))?;
    let mut root_req = DarwinUnixlibRootReq {
        abi_version: 1,
        flags: 0,
        path: [0u8; 256],
    };
    let root_bytes = b"/reims-unixroot";
    root_req.path[..root_bytes.len()].copy_from_slice(root_bytes);
    // SAFETY: `DARWIN_UNIXLIB_SET_ROOT` reads `DarwinUnixlibRootReq`.
    let rc = unsafe {
        libc::ioctl(
            unixlib_file.as_raw_fd(),
            DARWIN_UNIXLIB_SET_ROOT,
            &raw const root_req,
        )
    };
    if rc < 0 {
        return Err(format!(
            "DARWIN_UNIXLIB_SET_ROOT failed: {}",
            io::Error::last_os_error()
        ));
    }

    // 2. Open render node and publish brokerless direct dual-ABI device on `/dev/macho-reims`.
    let (render_file, node, pci_vendor, pci_device) = if gpu.software {
        (None, "software".to_owned(), 0, 0)
    } else {
        let (path, file) = open_render_node(gpu.render, gpu.pci)?;
        let (vendor, device) = read_pci_ids_for_render_node(&path);
        (Some(file), path.display().to_string(), vendor, device)
    };
    let reims_file = OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/macho-reims")
        .map_err(|e| format!("open /dev/macho-reims: {e}"))?;

    let pub_req = MachoReimsDirectPublish {
        abi_version: 1,
        render_fd: render_file.as_ref().map_or(-1, AsRawFd::as_raw_fd),
        shared_memory: if unified { working_set } else { 512 << 20 },
        dedicated_memory: if unified { 0 } else { working_set },
        pci_vendor,
        pci_device,
        name: model,
    };

    // SAFETY: `MACHO_REIMS_PUBLISH_DIRECT` reads `MachoReimsDirectPublish`.
    let rc = unsafe {
        libc::ioctl(
            reims_file.as_raw_fd(),
            MACHO_REIMS_PUBLISH_DIRECT,
            &raw const pub_req,
        )
    };
    if rc < 0 {
        return Err(format!(
            "MACHO_REIMS_PUBLISH_DIRECT failed: {}",
            io::Error::last_os_error()
        ));
    }

    println!(
        "reims-publish: ready gpu=\"{gpu_name}\" node={} pci={pci_vendor:04x}:{pci_device:04x} unified={unified} vram_mib={}",
        node,
        working_set >> 20
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("reims-publish: error: {err}");
            ExitCode::FAILURE
        }
    }
}
