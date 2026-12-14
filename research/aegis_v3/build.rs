use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=fortran/aegis_pcg_gi.f90");
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = manifest_dir.join("fortran").join("aegis_pcg_gi.f90");
    let out_lib = manifest_dir.join(if cfg!(windows) { "aegis_pcg_gi.dll" } else { "libaegis_pcg_gi.so" });

    let gfortran = env::var_os("GFORTRAN").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("gfortran"));
    let mut cmd = Command::new(&gfortran);
    cmd.args(["-O3", "-march=native", "-funroll-loops", "-fno-math-errno", "-Wall", "-Wextra", "-Werror", "-shared"]);
    if cfg!(windows) { cmd.arg("-static"); } else { cmd.arg("-fPIC"); }
    cmd.arg(&src).arg("-o").arg(&out_lib);
    match cmd.status() {
        Ok(s) if s.success() => println!("cargo:warning=AEGIS-V3: compiled Fortran 2018 GI+PBR library -> {}", out_lib.display()),
        _ => println!("cargo:warning=AEGIS-V3: gfortran unavailable (set GFORTRAN or add to PATH); skipping Fortran build."),
    }
}
