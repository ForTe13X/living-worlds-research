use std::env;
use std::path::PathBuf;
use std::process::Command;

fn tool_or(env_key: &str, bare: &str) -> PathBuf {
    env::var_os(env_key).map(PathBuf::from).unwrap_or_else(|| PathBuf::from(bare))
}

fn main() {
    println!("cargo:rerun-if-changed=fortran/whiteout_arctic_pcg.f90");
    println!("cargo:rerun-if-changed=asm/rgba_pack_avx2.s");

    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let gfortran = tool_or("GFORTRAN", "gfortran");
    let f90_src = dir.join("fortran").join("whiteout_arctic_pcg.f90");
    let f90_lib = out_dir.join(if cfg!(windows) { "whiteout_pcg.dll" } else { "libwhiteout_pcg.so" });

    let mut c1 = Command::new(&gfortran);
    c1.args(["-O3", "-march=native", "-funroll-loops", "-fno-math-errno", "-Wall", "-Wextra", "-Werror", "-shared"]);
    if cfg!(windows) { c1.arg("-static"); } else { c1.arg("-fPIC"); }
    c1.arg(&f90_src).arg("-o").arg(&f90_lib);
    match c1.status() {
        Ok(s) if s.success() => println!("cargo:warning=WHITEOUT-HYPERION: compiled Fortran 2018 PCG library -> {}", f90_lib.display()),
        _ => println!("cargo:warning=WHITEOUT-HYPERION: gfortran unavailable (set GFORTRAN or add to PATH); skipping Fortran build."),
    }

    let gcc = tool_or("GCC_CC", "gcc");
    let asm_src = dir.join("asm").join("rgba_pack_avx2.s");
    let asm_lib = out_dir.join(if cfg!(windows) { "whiteout_avx2.dll" } else { "libwhiteout_avx2.so" });
    let mut c2 = Command::new(&gcc);
    c2.args(["-O3", "-mavx2", "-shared", "-nostdlib"]);
    if cfg!(windows) { c2.arg("-Wl,--export-all-symbols"); } else { c2.arg("-fPIC"); }
    c2.arg(&asm_src).arg("-o").arg(&asm_lib);
    match c2.status() {
        Ok(s) if s.success() => println!("cargo:warning=WHITEOUT-HYPERION: assembled x86-64 AVX2 SIMD library -> {}", asm_lib.display()),
        _ => println!("cargo:warning=WHITEOUT-HYPERION: gcc unavailable (set GCC_CC or add to PATH); skipping AVX2 ASM build."),
    }
}
