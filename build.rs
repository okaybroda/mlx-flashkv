use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/metal_shim.mm");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("metal_shim.o");
    let lib_path = out_dir.join("libmetal_shim.a");

    let cc_status = Command::new("clang++")
        .args([
            "-O3",
            "-std=c++17",
            "-ObjC++",
            "-fobjc-arc",
            "-Wall",
            "-Wextra",
            "-c",
            "src/metal_shim.mm",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke clang++");

    assert!(cc_status.success(), "clang++ failed compiling metal_shim.mm");

    if lib_path.exists() {
        let _ = std::fs::remove_file(&lib_path);
    }

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");

    assert!(ar_status.success(), "ar failed archiving libmetal_shim.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=metal_shim");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=c++");
}
