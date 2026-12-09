//! The GPUs ggml can use, with names and memory.

use picasso_sdcpp_sys as sys;

use super::progress::text;

/// One GPU.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuInfo {
    /// sd.cpp backend name, e.g. `cuda0` or `vulkan1`.
    pub backend: String,
    /// Card name, e.g. `NVIDIA GeForce RTX 5090`.
    pub name: String,
    /// Memory in bytes.
    pub memory: u64,
    /// Memory free when listed (other programs use the rest).
    pub free: u64,
    /// PCI bus id, e.g. `0000:01:00.0`; empty when unknown.
    pub pci_bus: String,
}

/// Every GPU in PCI bus order, which is how the vendors' own tools number
/// them (CUDA's order, for one, puts the fastest card first).
#[must_use]
pub fn gpus() -> Vec<GpuInfo> {
    // The first device query prints the backend's startup lines; send them to the log.
    super::route_logs_to_tracing();
    // SAFETY: ggml's registry is initialised statically; these only read it.
    let count = unsafe { sys::ggml_backend_dev_count() };
    let mut gpus: Vec<GpuInfo> = (0..count)
        .filter_map(|i| {
            // SAFETY: i < count.
            let dev = unsafe { sys::ggml_backend_dev_get(i) };
            if dev.is_null() {
                return None;
            }
            // SAFETY: all-zero is a valid "empty" props struct (null pointers, zero sizes).
            let mut props: sys::ggml_backend_dev_props = unsafe { std::mem::zeroed() };
            // SAFETY: valid device; strings in `props` are owned by ggml and static.
            unsafe { sys::ggml_backend_dev_get_props(dev, &raw mut props) };
            if props.type_ != sys::GGML_BACKEND_DEVICE_TYPE_GPU {
                return None;
            }
            // SAFETY: NULL or NUL-terminated static strings.
            let (backend, name, pci_bus) = unsafe {
                (
                    text(props.name),
                    text(props.description),
                    text(props.device_id),
                )
            };
            Some(GpuInfo {
                backend: backend.to_ascii_lowercase(),
                name,
                memory: props.memory_total as u64,
                free: props.memory_free as u64,
                pci_bus,
            })
        })
        .collect();
    gpus.sort_by(|a, b| a.pci_bus.cmp(&b.pci_bus));
    gpus
}
