//! Sets `cfg(tfp_avx512)` when rustc is 1.89 or newer: the AVX-512 intrinsics and `#[target_feature(enable =
//! "avx512f")]` are stable from 1.89. Older compilers (the SDK's 1.83 builds, the esp32 1.88 toolchain) build without
//! the AVX-512 kernels and x86 CPUs run the AVX2 ones: the same answers, bit for bit. No dependencies.
use std::process::Command;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(tfp_avx512)");
    println!("cargo:rerun-if-env-changed=RUSTC");
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    // "rustc 1.89.0 (29483883e 2025-08-04)" -> (1, 89)
    let version = Command::new(rustc).arg("--version").output().ok().and_then(|o| String::from_utf8(o.stdout).ok());
    let number = version.as_deref().and_then(|v| v.split_whitespace().nth(1)).unwrap_or("");
    let mut parts = number.split(|c: char| !c.is_ascii_digit()).map(|p| p.parse::<u32>().ok());
    let (major, minor) = (parts.next().flatten(), parts.next().flatten());
    if matches!((major, minor), (Some(ma), Some(mi)) if (ma, mi) >= (1, 89)) {
        println!("cargo:rustc-cfg=tfp_avx512");
    }
}
