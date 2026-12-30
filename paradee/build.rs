//! Locate and link the system `libespeak-ng` shared library.
//!
//! Works with or without the `-dev` package: prefers the unversioned `libespeak-ng.so`
//! symlink, falls back to the SONAME `libespeak-ng.so.1` that ships in the runtime package.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=ESPEAK_LIB_DIR");
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(d) = std::env::var("ESPEAK_LIB_DIR") {
        dirs.push(PathBuf::from(d));
    }
    if let Ok(target) = std::env::var("CARGO_CFG_TARGET_ARCH") {
        let triple_dir = match target.as_str() {
            "x86_64" => "/usr/lib/x86_64-linux-gnu",
            "aarch64" => "/usr/lib/aarch64-linux-gnu",
            _ => "/usr/lib",
        };
        dirs.push(PathBuf::from(triple_dir));
    }
    for d in [
        "/usr/lib",
        "/usr/lib64",
        "/usr/local/lib",
        "/usr/local/lib64",
    ] {
        dirs.push(PathBuf::from(d));
    }
    let names = ["libespeak-ng.so", "libespeak-ng.so.1"];
    for dir in &dirs {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                println!("cargo:rustc-link-arg={}", candidate.display());
                return;
            }
        }
    }
    panic!(
        "libespeak-ng not found in {:?}; install libespeak-ng1/libespeak-ng-dev or set ESPEAK_LIB_DIR",
        dirs
    );
}
