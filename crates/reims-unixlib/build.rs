// SPDX-License-Identifier: MIT
//! Share the bundle's header-only device model formatter with the Linux publisher.
fn main() {
    let bundle = "../../guest/bundle/src";
    let wire = "../reims-vgpu-graphics/include";
    println!("cargo:rerun-if-changed={bundle}/RgfxDeviceName.hpp");
    println!("cargo:rerun-if-changed={wire}/reims_graphics_wire.h");
    println!("cargo:rerun-if-changed=host/device-model.cpp");
    cc::Build::new()
        .cpp(true)
        .cpp_link_stdlib(None)
        .std("c++17")
        .flag("-fno-exceptions")
        .flag("-fno-rtti")
        .include(bundle)
        .include(wire)
        .file("host/device-model.cpp")
        .compile("reims_device_model");
}
