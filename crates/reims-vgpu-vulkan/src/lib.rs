//! The `Platform` implementation over metal2vulkan-runtime on Linux Vulkan (`RtPlatform`).
//!
//! - **Core** ([`core`]): platform traits, runtime primitives, raises and deaths, and host memory.
//! - **The platform** ([`rt_platform`]): each of core's objects over `metal2vulkan-runtime`.
//! - **The answer layer** ([`answer`]): degradation and refusal counts and diagnostics.
//! - **The OS services** ([`os`]): Linux clocks, threads, mmap VM, and DMA-BUF helpers.
//! - **metal2vulkan-runtime's seam** ([`seam`]): sampler IDs and blit option checks.
//! - **The device's choice** ([`device_choice`]) and the process's exit gate ([`exit_gate`]).

// The proof that the platform's types are `Send` and `Sync` nests deeper than rustc's default
// limit of 128 (E0275), as in the crates that build core over this platform.
#![recursion_limit = "256"]

pub mod answer;
pub mod core;
pub mod device_choice;
pub mod exit_gate;
pub mod gpu;
#[cfg(target_os = "linux")]
pub mod host_gpus;
pub mod os;
pub mod rt_platform;
pub mod seam;
pub mod stamp;

pub use rt_platform::RtPlatform;
