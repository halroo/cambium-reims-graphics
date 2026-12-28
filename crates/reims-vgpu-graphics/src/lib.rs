//! Shared `#[repr(C)]` C/Rust ABI layouts between `reims-graphics.bundle` and `reims-unixlib`:
//!
//! - [`wire`]: device capability (`RgfxDeviceInfo`), texture/sampler/pipeline descriptors, and
//!   reflection records (`include/reims_graphics_wire.h`).
//! - [`ops`]: render pass and batch-binding element records.
//! - [`managed`]: linear buffer-backed `Managed` texture layout rules.

pub mod managed;
pub mod ops;
pub mod wire;
