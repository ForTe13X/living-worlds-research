use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=fortran/afterlight_gi.f90");
    println!("cargo:rerun-if-changed=asm/afterlight_simd_x64.S");
    println!("cargo:rerun-if-changed=specs/piscine_des_ormes.lisp");
    println!("cargo:rerun-if-changed=specs/piscine_sunset_storm.lisp");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let f90_src = manifest_dir.join("fortran").join("afterlight_gi.f90");
    let lib_name = if cfg!(windows) {
        "afterlight_gi.dll"
    } else if cfg!(target_os = "macos") {
        "libafterlight_gi.dylib"
    } else {
        "libafterlight_gi.so"
    };
    let out_lib = manifest_dir.join(lib_name);

    let gfortran = env::var_os("GFORTRAN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("gfortran"));
    let mut cmd = Command::new(&gfortran);
    cmd.args(["-O3", "-march=native", "-funroll-loops", "-fno-math-errno", "-fno-trapping-math", "-Wall", "-Wextra", "-Werror", "-shared"]);
    if cfg!(windows) { cmd.arg("-static"); } else { cmd.arg("-fPIC"); }
    cmd.arg(&f90_src).arg("-o").arg(&out_lib);

    match cmd.status() {
        Ok(s) if s.success() => println!("cargo:warning=AFTERLIGHT-HYPERION: compiled Fortran 2018 GI library -> {}", out_lib.display()),
        _ => println!("cargo:warning=AFTERLIGHT-HYPERION: gfortran not found (set GFORTRAN or add to PATH); using bit-exact pure-Rust GI fallback."),
    }
}
