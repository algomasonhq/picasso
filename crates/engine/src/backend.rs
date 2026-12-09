//! The GPU backend this build was made with (a cargo feature).

/// Its name, for messages.
pub const BACKEND: &str = if cfg!(feature = "cuda") {
    "CUDA"
} else if cfg!(feature = "rocm") {
    "ROCm"
} else if cfg!(feature = "vulkan") {
    "Vulkan"
} else if cfg!(feature = "metal") {
    "Metal"
} else if cfg!(feature = "opencl") {
    "OpenCL"
} else {
    "CPU only"
};

/// What to check when the backend finds no GPU.
pub const DRIVER_HINT: &str = if cfg!(feature = "cuda") {
    "is the NVIDIA driver installed, version 570 or newer? (`nvidia-smi` lists the cards and the version)"
} else if cfg!(feature = "rocm") {
    "is ROCm installed with a supported AMD card? (`rocminfo` lists the cards)"
} else if cfg!(feature = "vulkan") {
    "is a Vulkan driver installed? (`vulkaninfo --summary` lists the cards)"
} else {
    "is the graphics driver installed?"
};
