//! The GPU backend ggml is built with, chosen by one cargo feature.
//!
//! Each backend says which CMake switch turns it on and what it links from
//! the system. Toolkit locations come from each toolkit's standard variable
//! (`CUDACXX`, `ROCM_PATH`, `VULKAN_SDK`); nothing else is assumed.

use std::env;
use std::path::PathBuf;

/// A ggml backend.
pub struct Backend {
    /// Cargo feature that selects it.
    pub feature: &'static str,
    /// stable-diffusion.cpp's CMake switch.
    cmake_switch: &'static str,
    /// Shared libraries from the toolkit or system.
    system_libs: &'static [&'static str],
    /// macOS frameworks.
    frameworks: &'static [&'static str],
    /// Extra CMake settings and library folders.
    toolkit: Toolkit,
}

#[derive(Clone, Copy)]
enum Toolkit {
    None,
    Cuda,
    Rocm,
    Vulkan,
}

const BACKENDS: &[Backend] = &[
    Backend {
        feature: "cuda",
        cmake_switch: "SD_CUDA",
        // Linked statically (see `cuda::link`): only the driver is needed at run time.
        system_libs: &[],
        frameworks: &[],
        toolkit: Toolkit::Cuda,
    },
    Backend {
        feature: "rocm",
        cmake_switch: "SD_HIPBLAS",
        system_libs: &["hipblas", "rocblas", "amdhip64"],
        frameworks: &[],
        toolkit: Toolkit::Rocm,
    },
    Backend {
        feature: "vulkan",
        cmake_switch: "SD_VULKAN",
        system_libs: &["vulkan"],
        frameworks: &[],
        toolkit: Toolkit::Vulkan,
    },
    Backend {
        feature: "metal",
        cmake_switch: "SD_METAL",
        system_libs: &[],
        frameworks: &["Foundation", "Metal", "MetalKit"],
        toolkit: Toolkit::None,
    },
    Backend {
        feature: "opencl",
        cmake_switch: "SD_OPENCL",
        system_libs: &["OpenCL"],
        frameworks: &[],
        toolkit: Toolkit::None,
    },
];

/// The backend the enabled feature picks; `None` = CPU only (tests and CI
/// builds without a GPU toolkit).
///
/// # Panics
/// If more than one backend feature is on.
pub fn selected() -> Option<&'static Backend> {
    let on: Vec<&Backend> = BACKENDS
        .iter()
        .filter(|b| env::var_os(format!("CARGO_FEATURE_{}", b.feature.to_uppercase())).is_some())
        .collect();
    assert!(
        on.len() <= 1,
        "pick one GPU backend feature, not {}",
        on.iter().map(|b| b.feature).collect::<Vec<_>>().join(" + ")
    );
    on.first().copied()
}

impl Backend {
    /// Turns the backend on in the CMake build.
    pub fn configure(&self, cfg: &mut cmake::Config) {
        cfg.define(self.cmake_switch, "ON");
        match self.toolkit {
            Toolkit::Cuda => cuda::configure(cfg),
            Toolkit::None | Toolkit::Rocm | Toolkit::Vulkan => {}
        }
    }

    /// Environment variables that change the build.
    pub fn watched_env(&self) -> &'static [&'static str] {
        match self.toolkit {
            Toolkit::Cuda => &["CUDACXX", "CUDAARCHS", "CUDA_PATH"],
            Toolkit::Rocm => &["ROCM_PATH", "AMDGPU_TARGETS"],
            Toolkit::Vulkan => &["VULKAN_SDK"],
            Toolkit::None => &[],
        }
    }

    /// Links what the backend's static archives need from the system.
    pub fn link(&self) {
        if let Some(dir) = self.lib_dir() {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
        for lib in self.system_libs {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
        for framework in self.frameworks {
            println!("cargo:rustc-link-lib=framework={framework}");
        }
        if matches!(self.toolkit, Toolkit::Cuda) {
            cuda::link();
        }
    }

    fn lib_dir(&self) -> Option<PathBuf> {
        match self.toolkit {
            Toolkit::Cuda => cuda::lib_dir(),
            Toolkit::Rocm => {
                let root =
                    env::var_os("ROCM_PATH").map_or_else(|| "/opt/rocm".into(), PathBuf::from);
                Some(root.join("lib")).filter(|d| d.exists())
            }
            Toolkit::Vulkan => env::var_os("VULKAN_SDK")
                .map(|sdk| PathBuf::from(sdk).join("lib"))
                .filter(|d| d.exists()),
            Toolkit::None => None,
        }
    }
}

mod cuda {
    //! CUDA: `CUDACXX` (nvcc) and `CUDAARCHS` are read by CMake itself.
    //! Without them, nvcc is looked for in `/usr/local/cuda` and code is
    //! built for Ada (89) and Blackwell (120); `scripts/release.sh` builds for
    //! every card since Turing (75).
    //!
    //! On Linux the CUDA runtime and cuBLAS are linked statically and NCCL is
    //! left out, so the binary runs wherever an NVIDIA driver is installed (no
    //! toolkit needed). Multi-GPU split still works, without NCCL's speed-up.
    //! Windows has no static cuBLAS: the release ships cuBLAS's DLLs beside
    //! the program (`scripts/release-windows.ps1`); the toolkit is found
    //! through `CUDA_PATH`, which its installer sets.

    use std::env;
    use std::path::{Path, PathBuf};

    const DEFAULT_ARCHS: &str = "89;120";
    const DEFAULT_NVCC: &str = "/usr/local/cuda/bin/nvcc";

    pub fn configure(cfg: &mut cmake::Config) {
        cfg.define("GGML_CUDA_NCCL", "OFF");
        if env::var_os("CUDAARCHS").is_none() {
            cfg.define("CMAKE_CUDA_ARCHITECTURES", DEFAULT_ARCHS);
        }
        if env::var_os("CUDACXX").is_none() && Path::new(DEFAULT_NVCC).exists() {
            cfg.define("CMAKE_CUDA_COMPILER", DEFAULT_NVCC);
        }
    }

    fn windows() -> bool {
        env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows")
    }

    /// The toolkit: the folder above the nvcc CMake used (`CUDACXX`, else
    /// `/usr/local/cuda`, or `CUDA_PATH` on Windows).
    fn root() -> Option<PathBuf> {
        let nvcc = env::var_os("CUDACXX")
            .map(PathBuf::from)
            .or_else(|| (!windows()).then(|| PathBuf::from(DEFAULT_NVCC)));
        nvcc.as_deref()
            .and_then(|n| n.parent()?.parent())
            .map(Path::to_path_buf)
            .or_else(|| env::var_os("CUDA_PATH").map(PathBuf::from))
    }

    /// The toolkit's library folder.
    pub fn lib_dir() -> Option<PathBuf> {
        let root = root()?;
        let candidates = if windows() {
            vec![root.join("lib").join("x64")]
        } else {
            vec![root.join("lib64"), root.join("targets/x86_64-linux/lib")]
        };
        candidates.into_iter().find(|d| d.exists())
    }

    /// Static runtime and cuBLAS (Linux) or cuBLAS's import libraries
    /// (Windows). The driver is never linked: `shim/cuda_driver.c` loads it
    /// on first use, so the program starts (and says so) without it.
    pub fn link() {
        let root = root().expect("CUDA toolkit not found: set CUDACXX or CUDA_PATH");
        println!("cargo:rerun-if-changed=shim/cuda_driver.c");
        let mut shim = cc::Build::new();
        shim.file("shim/cuda_driver.c")
            .include(root.join("include"))
            .warnings_into_errors(true);
        if windows() {
            // cuda.h itself uses nameless unions, which MSVC warns about.
            shim.flag("/wd4201");
        }
        shim.compile("picasso_cuda_driver");
        if windows() {
            println!("cargo:rustc-link-lib=static=cudart_static");
            for lib in ["cublas", "cublasLt"] {
                println!("cargo:rustc-link-lib=dylib={lib}");
            }
            return;
        }
        for lib in [
            "cublas_static",
            "cublasLt_static",
            "cudart_static",
            "culibos",
        ] {
            println!("cargo:rustc-link-lib=static={lib}");
        }
        for lib in ["dl", "rt", "pthread"] {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
    }
}
