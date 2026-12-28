//! The library's build stamp: the commit it was built from ([`set_commit`]). The device's start
//! line names it (`rt_platform::device`'s `BuildLine`), along with the diagnostic counts header
//! ([`line()`]). A diagnostic: nothing decides on it.

use std::sync::OnceLock;

/// The commit [`set_commit`] was given.
static COMMIT: OnceLock<&'static str> = OnceLock::new();

/// The library was built from `commit`: kept for the process, the first given winning.
pub fn set_commit(commit: &'static str) {
    let _ = COMMIT.set(commit);
}

/// The commit the library was built from, as [`set_commit`] was given it; `unknown` before that
/// (a process that drives the library through the Rust API alone).
pub fn commit() -> &'static str {
    COMMIT.get().copied().unwrap_or("unknown")
}

/// The line a host's ask for the counts writes before them, with its newline: `reims-vgpu: build
/// <commit> on metal2vulkan <pin>`, the commit [`commit`]'s and the pin the metal2vulkan commit
/// the workspace's `Cargo.toml` names (`rt_platform::device`'s `metal2vulkan_pin`).
pub fn line() -> String {
    format!(
        "reims-vgpu: build {} on metal2vulkan {}\n",
        commit(),
        crate::rt_platform::device::metal2vulkan_pin()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ask's build line names the stamp and the pin, one word each.
    #[test]
    fn the_build_line_names_the_stamp_and_the_pin() {
        let line = line();
        let words: Vec<&str> = line.trim_end().split(' ').collect();
        assert_eq!(words.len(), 6, "{line:?}");
        assert_eq!(&words[..3], ["reims-vgpu:", "build", commit()], "{line:?}");
        assert_eq!(words[4], "metal2vulkan", "{line:?}");
        assert_eq!(words[5].len(), 40, "{line:?}");
        assert!(line.ends_with('\n'));
    }
}
