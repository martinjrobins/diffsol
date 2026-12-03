/// Compiles the `cuda` backend kernels (`src/cuda_kernels/all.cu`) to PTX in `$OUT_DIR`.
/// `src/context/cuda.rs` embeds that PTX in the crate with `include_str!`.
///
/// Environment variables:
/// - `DIFFSOL_CUDA_ARCH`: the target GPU architecture, as `sm_XY` (default `sm_86`).
/// - `DIFFSOL_SKIP_NVCC=1`: do not call nvcc, write an empty PTX file instead. Use it only to
///   type-check the Rust code on a machine without the CUDA toolkit: the kernels do not load.
#[cfg(feature = "cuda")]
fn cuda_main() -> Result<(), String> {
    use std::{env, fs, path::PathBuf, process::Command};

    let kernel_dir = PathBuf::from("src/cuda_kernels");
    // cargo scans a directory for changes to any file in it
    println!("cargo:rerun-if-changed={}", kernel_dir.display());
    println!("cargo:rerun-if-env-changed=DIFFSOL_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=DIFFSOL_SKIP_NVCC");

    let out_dir = PathBuf::from(env::var("OUT_DIR").map_err(|e| e.to_string())?);
    let ptx_file = out_dir.join("diffsol.ptx");

    if env::var("DIFFSOL_SKIP_NVCC").is_ok_and(|v| v == "1") {
        println!(
            "cargo:warning=DIFFSOL_SKIP_NVCC=1: the cuda kernels are not compiled, and the \
             `cuda` backend will fail at run time"
        );
        fs::write(&ptx_file, "").map_err(|e| e.to_string())?;
        return Ok(());
    }

    let code = env::var("DIFFSOL_CUDA_ARCH").unwrap_or_else(|_| "sm_86".to_string());
    let Some(arch_num) = code.strip_prefix("sm_") else {
        return Err(format!(
            "DIFFSOL_CUDA_ARCH must look like `sm_86`, got `{code}`"
        ));
    };
    let arch = format!("compute_{arch_num}");
    let input_file = kernel_dir.join("all.cu");
    let status = Command::new("nvcc")
        .arg("-ptx")
        .arg("-std=c++17")
        .arg("-O3")
        .arg(format!("-arch={arch}"))
        .arg(format!("-code={code}"))
        .arg(&input_file)
        .arg("-o")
        .arg(&ptx_file)
        .status()
        .map_err(|e| format!("Failed to run nvcc: {e}"))?;
    if !status.success() {
        return Err("Failed to compile the CUDA kernels to PTX".to_string());
    }
    Ok(())
}

fn main() -> Result<(), String> {
    println!("cargo:rerun-if-changed=build.rs");

    #[cfg(feature = "cuda")]
    cuda_main()?;

    Ok(())
}
