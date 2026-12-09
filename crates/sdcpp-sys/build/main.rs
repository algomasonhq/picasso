//! Builds stable-diffusion.cpp (vendored submodule, pinned commit) as static
//! libraries with the GPU backend the enabled feature picks (see
//! `backend.rs`), links them, and generates bindings for its C API.
//! Our fixes to it live in `patches/` and are applied to the submodule first.

mod backend;

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const SOURCE: &str = "stable-diffusion.cpp";
const PATCHES: &str = "patches";

fn main() {
    let source = PathBuf::from(SOURCE);
    assert!(
        source.join("ggml/CMakeLists.txt").exists(),
        "stable-diffusion.cpp sources missing: run `git submodule update --init --recursive`"
    );
    apply_patches(&source);
    println!("cargo:rerun-if-changed={PATCHES}");
    println!("cargo:rerun-if-changed={SOURCE}/include/stable-diffusion.h");
    println!("cargo:rerun-if-changed={SOURCE}/ggml/include/ggml-backend.h");
    println!("cargo:rerun-if-changed={SOURCE}/src");
    let backend = backend::selected();
    for var in backend.map_or(&[][..], backend::Backend::watched_env) {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let out = build_library(&source, backend);
    let build = out.join("build");
    link_archives(&build);
    if let Some(backend) = backend {
        backend.link();
    }
    link_runtime();
    generate_bindings(&source);
}

/// Applies each `patches/*.patch` (in name order) unless it is already in.
fn apply_patches(source: &Path) {
    let mut patches: Vec<PathBuf> = std::fs::read_dir(PATCHES)
        .expect("patches folder missing")
        .map(|entry| entry.expect("cannot read patches folder").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "patch"))
        .collect();
    patches.sort();
    for patch in patches {
        // Not canonicalize: on Windows it gives `\\?\` paths, which git can't open.
        let patch = std::path::absolute(&patch).expect("cannot resolve patch path");
        if git_apply(source, &patch, &["--reverse", "--check"]).is_ok() {
            continue;
        }
        if let Err(why) = git_apply(source, &patch, &[]) {
            panic!(
                "cannot apply {}: the stable-diffusion.cpp submodule has other changes or moved \
                 to another commit\n{why}",
                patch.display()
            );
        }
    }
}

/// `git apply`; its error output when it fails.
fn git_apply(source: &Path, patch: &Path, flags: &[&str]) -> Result<(), String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(source)
        .arg("apply")
        .args(flags)
        .arg(patch)
        .output()
        .expect("git is needed to patch stable-diffusion.cpp");
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

fn build_library(source: &Path, backend: Option<&backend::Backend>) -> PathBuf {
    let mut cfg = cmake::Config::new(source);
    cfg.generator("Ninja")
        // A debug build of the GPU kernels is unusably slow; always optimise.
        .profile("Release")
        .no_default_flags(true)
        .build_target("stable-diffusion")
        .define("SD_BUILD_EXAMPLES", "OFF")
        .define("SD_OPENSSL", "OFF")
        .define("SD_WEBP", "OFF")
        .define("SD_WEBM", "OFF")
        .define("SD_BUILD_SHARED_LIBS", "OFF")
        // ggml's own thread pool instead of OpenMP: one less runtime library.
        .define("GGML_OPENMP", "OFF");
    portable_cpu(&mut cfg);
    if let Some(backend) = backend {
        backend.configure(&mut cfg);
    }
    cfg.build()
}

/// CPU code for any machine, not just the one building: ggml's default
/// (`-march=native`) could use instructions other CPUs lack. On x86-64 the
/// floor is x86-64-v3 (AVX2, FMA, F16C; Intel 2013 / AMD 2015 on), which every
/// PC with a supported GPU has. Apple Silicon builds keep the compiler's M1 floor.
fn portable_cpu(cfg: &mut cmake::Config) {
    cfg.define("GGML_NATIVE", "OFF");
    if env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|arch| arch == "x86_64") {
        for flag in ["SSE42", "AVX", "AVX2", "BMI2", "FMA", "F16C"] {
            cfg.define(format!("GGML_{flag}"), "ON");
        }
    }
}

/// Links every static archive the build made: stable-diffusion first,
/// ggml-base last (static archives must come before what they use).
fn link_archives(build: &Path) {
    let mut archives = Vec::new();
    collect_archives(build, &mut archives);
    let rank = |name: &str| match name {
        "stable-diffusion" => 0,
        "ggml" => 1,
        "ggml-base" => 3,
        _ => 2,
    };
    archives.sort_by_key(|(_, name)| rank(name));
    for (dir, name) in archives {
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static={name}");
    }
}

fn collect_archives(dir: &Path, out: &mut Vec<(PathBuf, String)>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if !path.ends_with("CMakeFiles") {
                collect_archives(&path, out);
            }
        } else if let Some(name) = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(archive_name)
        {
            out.push((dir.to_path_buf(), name.to_owned()));
        }
    }
}

/// `libggml.a` (Unix) or `ggml.lib` (MSVC) → `ggml`.
fn archive_name(file: &str) -> Option<&str> {
    file.strip_prefix("lib")
        .and_then(|n| n.strip_suffix(".a"))
        .or_else(|| file.strip_suffix(".lib"))
}

/// The C++ runtime (MSVC links its own). On macOS ggml's CPU code also uses
/// Accelerate for BLAS, whatever the GPU backend.
fn link_runtime() {
    let lib = match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => {
            println!("cargo:rustc-link-lib=framework=Accelerate");
            link_clang_builtins();
            "c++"
        }
        Ok("windows") => return,
        _ => "stdc++",
    };
    println!("cargo:rustc-link-lib=dylib={lib}");
}

/// Clang's builtins, which rustc leaves out (`-nodefaultlibs`): the Metal code's
/// `@available` checks call `__isPlatformVersionAtLeast` from them.
fn link_clang_builtins() {
    let out = Command::new("xcrun")
        .args(["clang", "-print-resource-dir"])
        .output()
        .expect("xcrun is needed (Xcode command line tools)");
    assert!(
        out.status.success(),
        "xcrun clang -print-resource-dir failed"
    );
    let dir = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join("lib/darwin");
    assert!(
        dir.join("libclang_rt.osx.a").exists(),
        "libclang_rt.osx.a not in {}",
        dir.display()
    );
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=clang_rt.osx");
}

fn generate_bindings(source: &Path) {
    let include = source.join("include");
    let ggml_include = source.join("ggml/include");
    // The sd.cpp API, plus ggml's device list (GPU names and memory for settings).
    let bindings = bindgen::Builder::default()
        .header_contents(
            "wrapper.h",
            "#include \"stable-diffusion.h\"\n#include \"ggml-backend.h\"\n",
        )
        .clang_arg(format!("-I{}", include.display()))
        .clang_arg(format!("-I{}", ggml_include.display()))
        .allowlist_function("sd_.*")
        .allowlist_type("sd_.*")
        .allowlist_var("SD_.*")
        .allowlist_function("ggml_backend_dev_(count|get|get_props)")
        .allowlist_function("ggml_log_set")
        .default_enum_style(bindgen::EnumVariation::Consts)
        .prepend_enum_name(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()))
        .generate()
        .expect("bindgen failed on stable-diffusion.h");
    let out = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    bindings
        .write_to_file(out.join("bindings.rs"))
        .expect("cannot write bindings");
}
