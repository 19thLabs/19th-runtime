use std::path::PathBuf;

fn main() {
    let root = std::env::var_os("TFP_NATIVE_ROOT").map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap()).parent().unwrap().to_owned());
    println!("cargo:rerun-if-env-changed=TFP_NATIVE_ROOT");
    println!("cargo:rustc-link-search=native={}", root.join("lib").display());
    println!("cargo:rustc-link-lib=dylib=tfp_sdk");
}
