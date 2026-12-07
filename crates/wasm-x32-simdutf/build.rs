use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/simdutf.h");
    println!("cargo:rerun-if-changed=csrc/simdutf.cpp");
    println!("cargo:rerun-if-changed=csrc/shim.cpp");
    println!("cargo:rerun-if-env-changed=CXX");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_ptr_width = env::var("CARGO_CFG_TARGET_POINTER_WIDTH").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let is_x32 = target_arch == "x86_64" && target_ptr_width == "32";
    let is_musl = target_env == "musl";
    let is_crt_static = target_features.split(',').any(|f| f == "crt-static");

    let cxx = env::var("CXX").unwrap_or_else(|_| "g++".to_string());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());

    let mut base_flags: Vec<&str> = vec![
        "-std=c++17",
        "-O3",
        "-fno-exceptions",
        "-fno-rtti",
        "-fPIC",
        "-Icsrc",
    ];
    if is_x32 {
        base_flags.push("-mx32");
    }
    if is_musl {
        base_flags.push("-U_FORTIFY_SOURCE");
        base_flags.push("-D_FORTIFY_SOURCE=0");
        base_flags.push("-fno-stack-protector");
    }
    if is_musl || is_crt_static {
        base_flags.push("-fno-threadsafe-statics");
    }

    let simdutf_obj = out_dir.join("simdutf.o");
    let shim_obj = out_dir.join("shim.o");
    let archive = out_dir.join("libwasm_x32_simdutf_c.a");

    // Compile simdutf.cpp and shim.cpp (do not force -march=native so runtime ISA dispatch stays intact).
    for (src, obj) in [("csrc/simdutf.cpp", &simdutf_obj), ("csrc/shim.cpp", &shim_obj)] {
        let mut cmd = Command::new(&cxx);
        cmd.args(&base_flags)
            .arg("-c")
            .arg(src)
            .arg("-o")
            .arg(obj);
        let status = cmd
            .status()
            .unwrap_or_else(|e| panic!("failed to spawn {}: {}", cxx, e));
        assert!(status.success(), "{} failed compiling {}", cxx, src);
    }

    let status = Command::new(&ar)
        .arg("rcs")
        .arg(&archive)
        .arg(&simdutf_obj)
        .arg(&shim_obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn {}: {}", ar, e));
    assert!(status.success(), "{} failed archiving {:?}", ar, archive);

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=wasm_x32_simdutf_c");
    if !is_musl && !is_crt_static {
        println!("cargo:rustc-link-lib=stdc++");
    }
}
