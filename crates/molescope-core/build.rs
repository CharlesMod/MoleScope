use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("../../shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-changed={}", shader_dir.display());

    if !shader_dir.exists() {
        return;
    }

    let compiler = find_compiler().expect(
        "glslangValidator not found in PATH or ~/.local/bin; install glslang >= 16.0 for Vulkan 1.4 shaders",
    );

    for entry in fs::read_dir(&shader_dir).unwrap() {
        let path = entry.unwrap().path();
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
        if ext == "comp" || ext == "glsl" {
            println!("cargo:rerun-if-changed={}", path.display());
        }
        if ext == "comp" {
            let stem = path.file_stem().unwrap().to_str().unwrap();
            let spv_path = out_dir.join(format!("{stem}.spv"));
            let output = Command::new(&compiler)
                .args([
                    "-V",
                    "--target-env",
                    "vulkan1.4",
                    &format!("-I{}", shader_dir.to_str().unwrap()),
                    path.to_str().unwrap(),
                    "-o",
                    spv_path.to_str().unwrap(),
                ])
                .output()
                .expect("failed to execute glslangValidator");
            if !output.status.success() {
                panic!(
                    "Shader compilation failed for {}:\nSTDOUT:\n{}\nSTDERR:\n{}",
                    path.display(),
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
        }
    }
}

fn find_compiler() -> Option<PathBuf> {
    if let Ok(path) = env::var("GLSLANG_VALIDATOR") {
        let p = PathBuf::from(path);
        if p.exists() {
            return Some(p);
        }
    }
    if Command::new("glslangValidator").arg("--version").output().is_ok() {
        return Some(PathBuf::from("glslangValidator"));
    }
    if let Ok(home) = env::var("HOME") {
        let candidate = Path::new(&home).join(".local/bin/glslangValidator");
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}
