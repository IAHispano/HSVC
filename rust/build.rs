use std::{env, path::PathBuf, process::Command};

fn libtorch_dir() -> Option<PathBuf> {
    if let Some(dir) = env::var_os("DEP_TCH_LIBTORCH_LIB") {
        return Some(dir.into());
    }
    if env::var_os("LIBTORCH_USE_PYTORCH").is_some() {
        let output = Command::new("python")
            .args([
                "-c",
                "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'lib')",
            ])
            .output()
            .ok()?;
        if output.status.success() {
            return Some(PathBuf::from(String::from_utf8(output.stdout).ok()?.trim()));
        }
    }
    env::var_os("LIBTORCH_LIB")
        .or_else(|| env::var_os("LIBTORCH"))
        .map(|p| PathBuf::from(p).join("lib"))
}

fn main() {
    for name in [
        "LIBTORCH",
        "LIBTORCH_LIB",
        "LIBTORCH_INCLUDE",
        "LIBTORCH_USE_PYTORCH",
        "VIRTUAL_ENV",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    if let Some(dir) = libtorch_dir() {
        if env::var_os("CARGO_CFG_UNIX").is_some() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
        }
        if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
            if let Some(packages) = dir.ancestors().nth(2) {
                for subdir in ["nvidia/cu13/lib", "nvidia/cuda_nvrtc/lib"] {
                    let path = packages.join(subdir);
                    if path.is_dir() {
                        println!(
                            "cargo:rustc-link-arg=-Wl,--disable-new-dtags,-rpath,{}",
                            path.display()
                        );
                    }
                }
            }
            println!("cargo:rustc-link-arg=-Wl,--no-as-needed,-ltorch,--as-needed");
        }
    }
}
