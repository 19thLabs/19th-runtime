fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        // A relocatable install name keeps the builder's output path out of the
        // delivered cdylib. Static Apple slices and other targets are unaffected.
        println!("cargo:rustc-link-arg-cdylib=-Wl,-install_name,@rpath/libtfp_sdk.dylib");
    }
}
