//! The OS services on Linux: core's threads, clocks (`CLOCK_BOOTTIME`, `CLOCK_REALTIME`),
//! host VM over `mmap`, DMA-BUF helpers, cache directory lookup, and glibc heap trimming.

mod files;
mod home;
mod linux;

use linux as host_os;

use std::path::PathBuf;
use std::sync::Arc;

use home::cache_directory as host_cache_directory;

/// A graphics device's region in a shared mapping of a memfd of the library's, registered in the
/// backing table, so a device that takes no pointer to it imports dma-bufs of its pages, on Linux
/// (`os/linux/vm.rs`).
pub use host_os::RegionMemory;
#[cfg(test)]
pub(crate) use host_os::allocate_aliasable;
/// A compile-pool make ended after `took` of wall time: on Linux with glibc, a make of 250 ms or
/// more is followed by a trim of the heap on a thread of its own, which hands back to Linux the
/// memory the make's translation left free (`os/linux/heap_trim.rs`).
pub use host_os::make_ended;
/// The calling thread's CPU slice, for the tests of the threads that ask for the wake slice, on
/// Linux (`os/linux/hints.rs`).
#[cfg(test)]
pub(crate) use host_os::own_slice;
/// The calling thread, one on the guest's wake path, asks the scheduler for the shortest CPU slice
/// it grants, and one off it runs with the kernel's own slice in place of one it inherited, on
/// Linux (`os/linux/hints.rs`, "The wake slice"); and the slice the first asks.
pub use host_os::{WAKE_SLICE_NS, ask_wake_slice, keep_kernel_slice};
/// The views mapped from their files as more than one dma-buf holds, and the most runs of one, on
/// Linux (`os/linux/import.rs`).
pub(crate) use host_os::views_past_one_dma_buf;
/// Whether views are mapped from their files for the imports of their pages, and whether those
/// more than one dma-buf holds are, on Linux, and those settings cleared for a test while it
/// holds them (`os/linux/import.rs`).
#[cfg(test)]
pub(crate) use host_os::{FreshImports, imports_need_files, several_dma_bufs_refused};
pub use host_os::{
    GuestMemoryLease, OsClock, OsThreads, OsVm, default_driver_sizes, default_registry_id,
    install_process_services, lease_guest_memory,
};
/// Dma-bufs of host memory lent to a device outside the runtime, and that memory mapped from its
/// files for one that pins a pointer's pages, held so while it does, on Linux
/// (`os/linux/device_lend.rs`).
pub use host_os::{
    LendRefusal, LentDmaBuf, MappingsHeld, dma_buf_of_host, hold_mappings, map_for_pointer,
    mappings_held,
};
#[cfg(test)]
pub(crate) use host_os::{PAGE, mapped, writable};
/// Whether some of a range's pages lie in a view mapped through a dma-buf, which no kernel pin
/// takes, as the rt platform asks before it hands rt their pointer, and dma-bufs of a range's
/// pages cut for rt to bind behind one buffer where one dma-buf does not hold them, on Linux
/// (`os/linux/device_lend.rs`).
pub(crate) use host_os::{dma_bufs_of_host, through_dma_bufs};
/// The settings, from the rt platform's device as it is made and at rt's first refusal of a
/// view's one dma-buf, of views mapped from their files for the imports of their pages, on Linux
/// (`os/linux/import.rs`).
pub(crate) use host_os::{learn_dma_buf_granule, views_need_files};

/// The rt platform's instance with `extensions`: `rt::Instance::new` over the drivers the host's
/// loader finds.
pub(crate) fn rt_instance(
    extensions: &[&std::ffi::CStr],
) -> Result<metal2vulkan_runtime::Instance, metal2vulkan_runtime::Error> {
    metal2vulkan_runtime::Instance::new(extensions)
}

/// The user's cache directory (`.cache` under `HOME` on Linux, or `None` when `HOME` is unset).
/// In a test build, `TESTS_CACHE_DIRECTORY` overrides it when set.
pub fn user_cache_directory() -> Option<PathBuf> {
    #[cfg(test)]
    if let Some(dir) = std::env::var_os(TESTS_CACHE_DIRECTORY) {
        return Some(PathBuf::from(dir));
    }
    host_cache_directory()
}

/// The library's cache directory, [`CACHE`] in the user's cache directory
/// ([`user_cache_directory`]).
pub fn cache_directory() -> Option<PathBuf> {
    Some(user_cache_directory()?.join(CACHE))
}

/// The library's cache directory's name in the user's cache directory ([`cache_directory`]).
#[cfg(not(test))]
const CACHE: &str = "reims-vgpu-vulkan";

/// A test build's cache directory.
#[cfg(test)]
const CACHE: &str = "reims-vgpu-vulkan-tests";

/// The variable that names a test build's user cache directory ([`user_cache_directory`]).
#[cfg(test)]
pub const TESTS_CACHE_DIRECTORY: &str = "RVG_TESTS_CACHE_DIRECTORY";

/// A file of the host's that memory is a shared mapping of, as the library holds it: an open
/// descriptor on Linux.
pub type HostFile = std::os::fd::OwnedFd;

/// One range of the guest's RAM as the host maps it, and the file behind it: `length` bytes at
/// `host`, a shared mapping (`MAP_SHARED`; a view on Windows) of `file` from byte `offset`. A device's lease of the
/// guest's RAM ([`lease_guest_memory`]) is made of these.
#[derive(Clone, Debug)]
pub struct GuestRamFile {
    /// The host address of the range's first byte.
    pub host: u64,
    /// The guest physical address of the range's first byte.
    pub guest: u64,
    /// The range's length in bytes.
    pub length: u64,
    /// The file.
    pub file: Arc<HostFile>,
    /// The file offset of the range's first byte.
    pub offset: u64,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::core::platform::os::vm::HostVm as _;

    /// The tests' page is the host's
    #[test]
    fn the_tests_page_is_the_hosts() {
        assert_eq!(OsVm::new().page_size(), PAGE);
    }

    /// Each call takes whole pages as Mach's does, which this checks on macOS (measured on the M3
    /// Max, macOS 27.0.1): a fixed overwrite and a remap take their length rounded up to whole
    /// pages from the page of their address, a remap's source from the page of its first byte,
    /// though the bytes run into the next page, and the remap answers the target's page; a
    /// protect and a deallocate take every page the bytes touch; a call of no bytes off a page's
    /// start changes nothing, a remap's refused as an invalid argument
    #[test]
    fn the_vm_spans_its_calls_as_mach_does() {
        use crate::core::num::ToUsize as _;
        use crate::core::platform::os::vm::{HostAddr, KernReturn, VmProt};

        let vm = OsVm::new();
        let page = vm.page_size();
        let at = |base: HostAddr, i: u64| base.wrapping_add(i * page);
        // Four pages that a view can be made of, page `i` filled with `first + i`.
        let pages = |first: u8| {
            let base = allocate_aliasable(4 * page).unwrap();
            for (i, byte) in (0..4).zip(first..) {
                // SAFETY: the page just allocated, readable and writable.
                unsafe {
                    at(base, i)
                        .as_ptr::<u8>()
                        .write_bytes(byte, page.to_usize())
                };
            }
            base
        };
        // The first byte of each page.
        let bytes = |base: HostAddr| -> Vec<u8> {
            // SAFETY: the test's pages, mapped readable.
            (0..4)
                .map(|i| unsafe { at(base, i).as_ptr::<u8>().read_volatile() })
                .collect()
        };
        let near_the_end = page - 0x80;

        let zeroed = pages(0xa0);
        vm.allocate_fixed_overwrite(zeroed.wrapping_add(near_the_end), 0x100)
            .unwrap();
        assert_eq!(bytes(zeroed), [0, 0xa1, 0xa2, 0xa3], "a fixed overwrite");

        let (source, target) = (pages(0x10), pages(0xb0));
        let into_page_1 = at(target, 1).wrapping_add(near_the_end);
        let remapped =
            vm.remap_shared_overwrite(into_page_1, source.wrapping_add(near_the_end), page);
        assert_eq!(remapped, Ok(at(target, 1)));
        assert_eq!(
            bytes(target),
            [0xb0, 0x10, 0xb2, 0xb3],
            "a remap of a page's length"
        );
        let remapped =
            vm.remap_shared_overwrite(target, source.wrapping_add(near_the_end), page + 1);
        assert_eq!(remapped, Ok(target));
        assert_eq!(
            bytes(target),
            [0x10, 0x11, 0xb2, 0xb3],
            "and of a byte more"
        );

        vm.protect_max(target.wrapping_add(near_the_end), 0x100, VmProt::READ)
            .unwrap();
        let writable_pages: Vec<bool> = (0..4).map(|i| writable(at(target, i), page)).collect();
        assert_eq!(writable_pages, [false, false, true, true], "a protect");
        assert!(
            vm.deallocate(zeroed.wrapping_add(near_the_end), 0x100)
                .is_success()
        );
        let mapped_pages: Vec<bool> = (0..4).map(|i| mapped(at(zeroed, i))).collect();
        assert_eq!(mapped_pages, [false, false, true, true], "a deallocate");

        let off = at(target, 2).wrapping_add(0x80);
        assert_eq!(
            vm.remap_shared_overwrite(off, source, 0),
            Err(KernReturn(4))
        );
        vm.allocate_fixed_overwrite(off, 0).unwrap();
        vm.protect_max(off, 0, VmProt::NONE).unwrap();
        assert!(vm.deallocate(off, 0).is_success());
        assert_eq!(bytes(target)[2], 0xb2, "no bytes: the page as it was");
        assert!(mapped(at(target, 2)) && writable(at(target, 2), page));

        for base in [zeroed, source, target] {
            assert!(vm.deallocate(base, 4 * page).is_success());
        }
    }
}
