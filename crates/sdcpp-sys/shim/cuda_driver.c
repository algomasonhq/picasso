/*
 * The CUDA driver functions ggml and stable-diffusion.cpp call, forwarded to
 * the driver library loaded on first use instead of linked at build time.
 *
 * Linked directly, a machine without the NVIDIA driver can't even start the
 * program ("libcuda.so.1: cannot open shared object file" / "nvcuda.dll was
 * not found"). Loaded here, the calls fail with CUDA_ERROR_NO_DEVICE instead,
 * the CUDA backend reports no GPUs, and Picasso tells the user what to install.
 *
 * Each definition must match cuda.h's declaration, which the compiler checks.
 */
#include <cuda.h>

#ifdef _WIN32
#include <windows.h>
static void *open_driver(void) { return (void *)LoadLibraryA("nvcuda.dll"); }
static void *find(void *lib, const char *name) { return (void *)GetProcAddress((HMODULE)lib, name); }
#else
#include <dlfcn.h>
static void *open_driver(void) { return dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL); }
static void *find(void *lib, const char *name) { return dlsym(lib, name); }
#endif

static void *driver_symbol(const char *name) {
    /* Racing first calls both open the library; the loader returns one handle. */
    static void *lib;
    static int tried;
    if (!tried) {
        lib = open_driver();
        tried = 1;
    }
    return lib ? find(lib, name) : 0;
}

/* Two steps, so cuda.h's renaming macros (foo -> foo_v2) apply to the name. */
#define NAME(f) NAME_(f)
#define NAME_(f) #f
#define FORWARD(f, params, args)                                           \
    CUresult CUDAAPI f params {                                            \
        typedef CUresult(CUDAAPI * fn) params;                             \
        static fn real;                                                    \
        if (!real) real = (fn)driver_symbol(NAME(f));                      \
        return real ? real args : CUDA_ERROR_NO_DEVICE;                    \
    }

FORWARD(cuInit, (unsigned int flags), (flags))
FORWARD(cuDeviceGet, (CUdevice * device, int ordinal), (device, ordinal))
FORWARD(cuDeviceGetAttribute, (int *pi, CUdevice_attribute attrib, CUdevice dev), (pi, attrib, dev))
FORWARD(cuDeviceGetByPCIBusId, (CUdevice * dev, const char *bus_id), (dev, bus_id))
FORWARD(cuCtxGetCurrent, (CUcontext * ctx), (ctx))
FORWARD(cuCtxSetCurrent, (CUcontext ctx), (ctx))
FORWARD(cuMemAddressReserve,
        (CUdeviceptr * ptr, size_t size, size_t alignment, CUdeviceptr addr, unsigned long long flags),
        (ptr, size, alignment, addr, flags))
FORWARD(cuMemAddressFree, (CUdeviceptr ptr, size_t size), (ptr, size))
FORWARD(cuMemCreate,
        (CUmemGenericAllocationHandle * handle, size_t size, const CUmemAllocationProp *prop,
         unsigned long long flags),
        (handle, size, prop, flags))
FORWARD(cuMemRelease, (CUmemGenericAllocationHandle handle), (handle))
FORWARD(cuMemMap,
        (CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle,
         unsigned long long flags),
        (ptr, size, offset, handle, flags))
FORWARD(cuMemUnmap, (CUdeviceptr ptr, size_t size), (ptr, size))
FORWARD(cuMemSetAccess, (CUdeviceptr ptr, size_t size, const CUmemAccessDesc *desc, size_t count),
        (ptr, size, desc, count))
FORWARD(cuMemGetAllocationGranularity,
        (size_t * granularity, const CUmemAllocationProp *prop, CUmemAllocationGranularity_flags option),
        (granularity, prop, option))

CUresult CUDAAPI cuGetErrorString(CUresult error, const char **str) {
    typedef CUresult(CUDAAPI * fn)(CUresult, const char **);
    static fn real;
    if (!real) real = (fn)driver_symbol(NAME(cuGetErrorString));
    if (real) return real(error, str);
    *str = "the NVIDIA driver is not installed";
    return CUDA_SUCCESS;
}
