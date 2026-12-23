// chrono_dropin_shim.cpp — Lightweight Drop-In CUDA Driver + AMD HIP C-ABI Replacement Library
// SPDX-License-Identifier: MITNC-1.0
//
// Exports standard NVIDIA CUDA Driver API symbols (`cuInit`, `cuMemAlloc_v2`, `cuModuleLoad`,
// `cuModuleLoadData`, `cuLaunchKernel`, ...) AND standard AMD HIP symbols (`hipInit`, `hipMalloc`,
// `hipModuleLoadData`, `hipModuleLaunchKernel`, ...), routing transparently through Chrono's
// backend-agnostic `gpu_sim::GpuBackend` (with `ScopedWinHighResTimer` + WDDM 250 ms non-stall
// sync + `load_module_data`) onto AMD ROCm (`amdhip64_6.dll` ONLY), NVIDIA CUDA, or Apple Metal.
//
// Also exports `chrono_shim_backend_info`, `chrono_shim_vulkan_probe`,
// `chrono_shim_vulkan_compute_selftest`, and `chrono_shim_linux_baremetal_probe`.

#ifndef _CRT_SECURE_NO_WARNINGS
    #define _CRT_SECURE_NO_WARNINGS
#endif

#include "gpu_runtime.hpp"
#include "chrono_win_queue.hpp"
#include "chrono_baremetal_linux.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
    #define CHRONO_SHIM_API __declspec(dllexport)
#else
    #define CHRONO_SHIM_API __attribute__((visibility("default")))
#endif

namespace {

// Standard CUDA Driver API / HIP result codes (0 = success)
constexpr int kErrSuccess        = 0;
constexpr int kErrInvalidValue   = 1;
constexpr int kErrOutOfMemory    = 2;
constexpr int kErrNotInitialized = 3;
constexpr int kErrNoDevice       = 100;
constexpr int kErrInvalidImage   = 300;
constexpr int kErrNotFound       = 500;
constexpr int kErrUnknown        = 999;

struct ShimContext {
    int device_id = 0;
};

struct ShimState {
    std::mutex                                         mu;
    std::unique_ptr<gpu_sim::GpuBackend>               backend;
    std::vector<std::unique_ptr<gpu_sim::GpuBackend>>  retired_backends;
    std::atomic<gpu_sim::GpuBackend*>                  fast_backend{nullptr};
    chrono::winqueue::ScopedWinHighResTimer     hires_timer{0u}; // acquired on init
    bool                                        initialized = false;
    int                                         active_device = 0;
    int                                         device_count = 0;
    int                                         last_rt_error = 0;
    std::string                                 device_name;
    std::string                                 last_error;

    ShimState() {
        // Release default construction timer until explicit init so mere DLL load has zero side effects
        hires_timer.release();
    }
};

ShimState& shim_state() {
    static ShimState s;
    return s;
}

std::string get_env_str(const char* name) {
#ifdef _WIN32
    char buf[128] = {};
    DWORD n = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
    if (n > 0 && n < sizeof(buf)) return std::string(buf, n);
    return {};
#else
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
#endif
}

int query_rocm_device_count_if_loaded() {
#ifdef _WIN32
    HMODULE h = GetModuleHandleA("amdhip64_6.dll");
    if (h) {
        using Fn = int (*)(int*);
        auto fn = reinterpret_cast<Fn>(GetProcAddress(h, "hipGetDeviceCount"));
        int cnt = 0;
        if (fn && fn(&cnt) == 0 && cnt > 0) return cnt;
    }
#endif
    return 1;
}

int ensure_backend_locked(ShimState& st, int req_dev) {
    if (st.backend && st.initialized && (req_dev < 0 || req_dev == st.active_device)) {
        return kErrSuccess;
    }
    if (st.backend) {
        st.fast_backend.store(nullptr, std::memory_order_release);
        st.retired_backends.push_back(std::move(st.backend));
        st.initialized = false;
    }
    std::string pref = get_env_str("CHRONO_SHIM_BACKEND");
    if (pref.empty()) pref = get_env_str("CHRONO_BACKEND");
    if (pref.empty()) pref = "auto";

    int target_dev = req_dev;
    if (target_dev < 0) {
        std::string dev_env = get_env_str("CHRONO_SHIM_DEVICE");
        if (!dev_env.empty()) target_dev = std::atoi(dev_env.c_str());
    }

    std::string dev_name;
    std::string err;
    auto b = gpu_sim::create_gpu_backend(pref, target_dev, dev_name, err);
    if (!b) {
        st.last_error = err.empty() ? "No supported GPU backend available" : err;
        st.device_count = 0;
        return kErrNoDevice;
    }

    if (!st.hires_timer.active()) {
        st.hires_timer.acquire(1u);
    }

    st.backend = std::move(b);
    st.device_name = dev_name;
    st.active_device = (target_dev >= 0) ? target_dev : 0;
    st.initialized = true;
    st.last_error.clear();

    if (std::strcmp(st.backend->backend_name(), "rocm") == 0) {
        st.device_count = query_rocm_device_count_if_loaded();
    } else {
        st.device_count = 1;
    }
    st.fast_backend.store(st.backend.get(), std::memory_order_release);
    return kErrSuccess;
}

gpu_sim::GpuBackend* get_ready_backend() {
    ShimState& st = shim_state();
    // O(1) lock-free acquire fast path (eliminates per-launch mutex contention on hot path!)
    if (auto* b = st.fast_backend.load(std::memory_order_acquire)) {
        return b;
    }
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.backend) {
        if (ensure_backend_locked(st, -1) != kErrSuccess) return nullptr;
    }
    return st.backend.get();
}

} // namespace

// Plain C-ABI diagnostic struct returned by `chrono_shim_backend_info`
struct ChronoShimBackendInfo {
    int32_t  initialized;
    int32_t  device_id;
    int32_t  device_count;
    int32_t  num_multiprocessors;
    int32_t  wave_size;
    int32_t  high_res_timer_active;
    uint64_t total_vram_bytes;
    char     backend[32];
    char     device_name[128];
    char     arch_name[64];
    char     blas_name[64];
    char     last_error[128];
};

extern "C" {

// ============================================================================
// Standard NVIDIA CUDA Driver API C-ABI Exports
// ============================================================================

CHRONO_SHIM_API int cuInit(unsigned int flags) {
    if (flags != 0u) return kErrInvalidValue;
    ShimState& st = shim_state();
    std::lock_guard<std::mutex> lk(st.mu);
    return ensure_backend_locked(st, -1);
}

CHRONO_SHIM_API int cuDriverGetVersion(int* driverVersion) {
    if (!driverVersion) return kErrInvalidValue;
    *driverVersion = 12080; // CUDA 12.8 compatible driver ABI
    return kErrSuccess;
}

CHRONO_SHIM_API int cuDeviceGetCount(int* count) {
    if (!count) return kErrInvalidValue;
    ShimState& st = shim_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.initialized) {
        int rc = ensure_backend_locked(st, -1);
        if (rc != kErrSuccess) { *count = 0; return rc; }
    }
    *count = st.device_count;
    return kErrSuccess;
}

CHRONO_SHIM_API int cuDeviceGet(int* device, int ordinal) {
    if (!device) return kErrInvalidValue;
    ShimState& st = shim_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.initialized) {
        int rc = ensure_backend_locked(st, -1);
        if (rc != kErrSuccess) return rc;
    }
    if (ordinal < 0 || ordinal >= st.device_count) return kErrInvalidValue;
    *device = ordinal;
    return kErrSuccess;
}

CHRONO_SHIM_API int cuDeviceGetName(char* name, int len, int dev) {
    if (!name || len <= 0) return kErrInvalidValue;
    ShimState& st = shim_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.initialized) {
        int rc = ensure_backend_locked(st, dev);
        if (rc != kErrSuccess) return rc;
    }
    chrono::winqueue::copy_cstr(name, static_cast<size_t>(len), st.device_name.c_str());
    return kErrSuccess;
}

CHRONO_SHIM_API int cuCtxCreate_v2(void** pctx, unsigned int flags, int dev) {
    (void)flags;
    if (!pctx) return kErrInvalidValue;
    ShimState& st = shim_state();
    std::lock_guard<std::mutex> lk(st.mu);
    int rc = ensure_backend_locked(st, dev);
    if (rc != kErrSuccess) return rc;
    auto* ctx = new (std::nothrow) ShimContext{ st.active_device };
    if (!ctx) return kErrOutOfMemory;
    *pctx = ctx;
    return kErrSuccess;
}

CHRONO_SHIM_API int cuCtxCreate(void** pctx, unsigned int flags, int dev) {
    return cuCtxCreate_v2(pctx, flags, dev);
}

CHRONO_SHIM_API int cuCtxDestroy_v2(void* ctx) {
    if (!ctx) return kErrInvalidValue;
    delete static_cast<ShimContext*>(ctx);
    return kErrSuccess;
}

CHRONO_SHIM_API int cuCtxDestroy(void* ctx) {
    return cuCtxDestroy_v2(ctx);
}

CHRONO_SHIM_API int cuMemAlloc_v2(uint64_t* dptr, size_t bytesize) {
    if (!dptr || bytesize == 0u) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    void* p = nullptr;
    if (!b->malloc_dev(p, bytesize)) return kErrOutOfMemory;
    *dptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    return kErrSuccess;
}

CHRONO_SHIM_API int cuMemAlloc(uint64_t* dptr, size_t bytesize) {
    return cuMemAlloc_v2(dptr, bytesize);
}

CHRONO_SHIM_API int cuMemFree_v2(uint64_t dptr) {
    if (dptr == 0ull) return kErrSuccess;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    b->free_dev(reinterpret_cast<void*>(static_cast<uintptr_t>(dptr)));
    return kErrSuccess;
}

CHRONO_SHIM_API int cuMemFree(uint64_t dptr) {
    return cuMemFree_v2(dptr);
}

CHRONO_SHIM_API int cuMemcpyHtoD_v2(uint64_t dstDevice, const void* srcHost, size_t ByteCount) {
    if (ByteCount == 0u) return kErrSuccess;
    if (dstDevice == 0ull || !srcHost) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->memcpy_h2d(reinterpret_cast<void*>(static_cast<uintptr_t>(dstDevice)), srcHost, ByteCount)
               ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuMemcpyHtoD(uint64_t dstDevice, const void* srcHost, size_t ByteCount) {
    return cuMemcpyHtoD_v2(dstDevice, srcHost, ByteCount);
}

CHRONO_SHIM_API int cuMemcpyDtoH_v2(void* dstHost, uint64_t srcDevice, size_t ByteCount) {
    if (ByteCount == 0u) return kErrSuccess;
    if (!dstHost || srcDevice == 0ull) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->memcpy_d2h(dstHost, reinterpret_cast<const void*>(static_cast<uintptr_t>(srcDevice)), ByteCount)
               ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuMemcpyDtoH(void* dstHost, uint64_t srcDevice, size_t ByteCount) {
    return cuMemcpyDtoH_v2(dstHost, srcDevice, ByteCount);
}

CHRONO_SHIM_API int cuModuleLoad(void** module, const char* fname) {
    if (!module || !fname) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    void* mod = nullptr;
    if (!b->load_module(fname, mod) || !mod) return kErrInvalidImage;
    *module = mod;
    return kErrSuccess;
}

CHRONO_SHIM_API int cuModuleLoadData(void** module, const void* image) {
    if (!module || !image) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    void* mod = nullptr;
    if (!b->load_module_data(image, 0u, mod) || !mod) return kErrInvalidImage;
    *module = mod;
    return kErrSuccess;
}

CHRONO_SHIM_API int cuModuleLoadDataEx(
    void** module,
    const void* image,
    unsigned int numOptions,
    int* options,
    void** optionValues)
{
    (void)numOptions; (void)options; (void)optionValues;
    return cuModuleLoadData(module, image);
}

CHRONO_SHIM_API int cuModuleUnload(void* hmod) {
    if (!hmod) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    b->unload_module(hmod);
    return kErrSuccess;
}

CHRONO_SHIM_API int cuModuleGetFunction(void** hfunc, void* hmod, const char* name) {
    if (!hfunc || !hmod || !name) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    void* fn = nullptr;
    if (!b->get_function(hmod, name, fn) || !fn) return kErrNotFound;
    *hfunc = fn;
    return kErrSuccess;
}

CHRONO_SHIM_API int cuLaunchKernel(
    void* f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    void* hStream,
    void** kernelParams,
    void** extra)
{
    (void)extra;
    if (!f) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->launch(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                     sharedMemBytes, hStream, kernelParams)
               ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuStreamCreate(void** phStream, unsigned int flags) {
    (void)flags;
    if (!phStream) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    void* s = nullptr;
    if (!b->create_stream(s)) return kErrUnknown;
    *phStream = s;
    return kErrSuccess;
}

CHRONO_SHIM_API int cuStreamDestroy_v2(void* hStream) {
    if (!hStream) return kErrSuccess;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    b->destroy_stream(hStream);
    return kErrSuccess;
}

CHRONO_SHIM_API int cuStreamDestroy(void* hStream) {
    return cuStreamDestroy_v2(hStream);
}

CHRONO_SHIM_API int cuStreamSynchronize(void* hStream) {
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->sync_stream(hStream) ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuCtxSynchronize(void) {
    return cuStreamSynchronize(nullptr);
}

CHRONO_SHIM_API int cuDeviceTotalMem_v2(size_t* bytes, int dev) {
    (void)dev;
    if (!bytes) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    size_t free_b = 0u, total_b = 0u;
    if (b->get_mem_info(free_b, total_b) && total_b > 0u) {
        *bytes = total_b;
        return kErrSuccess;
    }
    *bytes = static_cast<size_t>(b->device_profile().total_vram_bytes);
    return kErrSuccess;
}

CHRONO_SHIM_API int cuDeviceTotalMem(size_t* bytes, int dev) {
    return cuDeviceTotalMem_v2(bytes, dev);
}

CHRONO_SHIM_API int cuDeviceGetAttribute(int* pi, int attrib, int dev) {
    (void)dev;
    if (!pi) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    const auto p = b->device_profile();
    switch (attrib) {
        case 1:  *pi = 1024; break;                        // MAX_THREADS_PER_BLOCK
        case 8:  *pi = p.shared_mem_per_blk; break;        // MAX_SHARED_MEMORY_PER_BLOCK
        case 10: *pi = p.wave_size; break;                 // WARP_SIZE
        case 16: *pi = p.num_multiprocessors; break;       // MULTIPROCESSOR_COUNT
        case 75: *pi = p.cc_major; break;                  // COMPUTE_CAPABILITY_MAJOR
        case 76: *pi = p.cc_minor; break;                  // COMPUTE_CAPABILITY_MINOR
        default: *pi = 0; break;
    }
    return kErrSuccess;
}

CHRONO_SHIM_API int cuMemAllocHost_v2(void** pp, size_t bytesize) {
    if (!pp || bytesize == 0u) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    void* p = nullptr;
    if (!b->malloc_pinned(p, bytesize)) return kErrOutOfMemory;
    *pp = p;
    return kErrSuccess;
}

CHRONO_SHIM_API int cuMemHostAlloc(void** pp, size_t bytesize, unsigned int flags) {
    (void)flags;
    return cuMemAllocHost_v2(pp, bytesize);
}

CHRONO_SHIM_API int cuMemFreeHost(void* p) {
    if (!p) return kErrSuccess;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    b->free_pinned(p);
    return kErrSuccess;
}

CHRONO_SHIM_API int cuMemcpyDtoD_v2(uint64_t dstDevice, uint64_t srcDevice, size_t ByteCount) {
    if (ByteCount == 0u) return kErrSuccess;
    if (dstDevice == 0ull || srcDevice == 0ull) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return (b->memcpy_d2d_async(
                reinterpret_cast<void*>(static_cast<uintptr_t>(dstDevice)),
                reinterpret_cast<const void*>(static_cast<uintptr_t>(srcDevice)),
                ByteCount, nullptr) &&
            b->sync_stream(nullptr))
               ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuMemcpyHtoDAsync_v2(uint64_t dstDevice, const void* srcHost, size_t ByteCount, void* hStream) {
    if (ByteCount == 0u) return kErrSuccess;
    if (dstDevice == 0ull || !srcHost) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->memcpy_h2d_async(reinterpret_cast<void*>(static_cast<uintptr_t>(dstDevice)), srcHost, ByteCount, hStream)
               ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuMemcpyDtoHAsync_v2(void* dstHost, uint64_t srcDevice, size_t ByteCount, void* hStream) {
    if (ByteCount == 0u) return kErrSuccess;
    if (!dstHost || srcDevice == 0ull) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->memcpy_d2h_async(dstHost, reinterpret_cast<const void*>(static_cast<uintptr_t>(srcDevice)), ByteCount, hStream)
               ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuMemcpyDtoDAsync_v2(uint64_t dstDevice, uint64_t srcDevice, size_t ByteCount, void* hStream) {
    if (ByteCount == 0u) return kErrSuccess;
    if (dstDevice == 0ull || srcDevice == 0ull) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->memcpy_d2d_async(
               reinterpret_cast<void*>(static_cast<uintptr_t>(dstDevice)),
               reinterpret_cast<const void*>(static_cast<uintptr_t>(srcDevice)),
               ByteCount, hStream)
               ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuMemsetD8Async(uint64_t dstDevice, unsigned char uc, size_t N, void* hStream) {
    if (N == 0u) return kErrSuccess;
    if (dstDevice == 0ull) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->memset_async(reinterpret_cast<void*>(static_cast<uintptr_t>(dstDevice)), static_cast<int>(uc), N, hStream)
               ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuMemsetD8_v2(uint64_t dstDevice, unsigned char uc, size_t N) {
    int rc = cuMemsetD8Async(dstDevice, uc, N, nullptr);
    if (rc != kErrSuccess) return rc;
    return cuStreamSynchronize(nullptr);
}

CHRONO_SHIM_API int cuEventCreate(void** phEvent, unsigned int flags) {
    (void)flags;
    if (!phEvent) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    void* ev = nullptr;
    if (!b->event_create(ev)) return kErrUnknown;
    *phEvent = ev;
    return kErrSuccess;
}

CHRONO_SHIM_API int cuEventDestroy_v2(void* hEvent) {
    if (!hEvent) return kErrSuccess;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    b->event_destroy(hEvent);
    return kErrSuccess;
}

CHRONO_SHIM_API int cuEventRecord(void* hEvent, void* hStream) {
    if (!hEvent) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->event_record(hEvent, hStream) ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuEventSynchronize(void* hEvent) {
    if (!hEvent) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->event_sync(hEvent) ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuEventElapsedTime(float* pMilliseconds, void* hStart, void* hEnd) {
    if (!pMilliseconds || !hStart || !hEnd) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->event_elapsed_ms(*pMilliseconds, hStart, hEnd) ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuStreamBeginCapture_v2(void* hStream, int mode) {
    (void)mode;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->stream_begin_capture(hStream) ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuStreamEndCapture(void* hStream, void** phGraph) {
    if (!phGraph) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    void* g = nullptr;
    if (!b->stream_end_capture(hStream, g) || !g) return kErrUnknown;
    *phGraph = g;
    return kErrSuccess;
}

CHRONO_SHIM_API int cuGraphInstantiate(void** phGraphExec, void* hGraph, void** phErrorNode, char* logBuffer, size_t bufferSize) {
    (void)phErrorNode; (void)logBuffer; (void)bufferSize;
    if (!phGraphExec || !hGraph) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    void* exec = nullptr;
    if (!b->graph_instantiate(exec, hGraph) || !exec) return kErrUnknown;
    *phGraphExec = exec;
    return kErrSuccess;
}

CHRONO_SHIM_API int cuGraphInstantiateWithFlags(void** phGraphExec, void* hGraph, uint64_t flags) {
    (void)flags;
    return cuGraphInstantiate(phGraphExec, hGraph, nullptr, nullptr, 0u);
}

CHRONO_SHIM_API int cuGraphLaunch(void* hGraphExec, void* hStream) {
    if (!hGraphExec) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->graph_launch(hGraphExec, hStream) ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int cuGraphExecDestroy(void* hGraphExec) {
    if (!hGraphExec) return kErrSuccess;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    b->graph_exec_destroy(hGraphExec);
    return kErrSuccess;
}

CHRONO_SHIM_API int cuGraphDestroy(void* hGraph) {
    if (!hGraph) return kErrSuccess;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    b->graph_destroy(hGraph);
    return kErrSuccess;
}

// ============================================================================
// Standard NVIDIA CUDA Runtime API (`libcudart`) Drop-In Exports
// ============================================================================

CHRONO_SHIM_API int cudaGetDeviceCount(int* count) { return cuDeviceGetCount(count); }
CHRONO_SHIM_API int cudaSetDevice(int dev) {
    if (dev < 0) return kErrInvalidValue;
    ShimState& st = shim_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.last_rt_error = ensure_backend_locked(st, dev);
    return st.last_rt_error;
}
CHRONO_SHIM_API int cudaGetDevice(int* dev) {
    if (!dev) return kErrInvalidValue;
    ShimState& st = shim_state();
    std::lock_guard<std::mutex> lk(st.mu);
    *dev = st.active_device;
    return kErrSuccess;
}
CHRONO_SHIM_API int cudaDeviceSynchronize(void) { return cuStreamSynchronize(nullptr); }
CHRONO_SHIM_API int cudaGetLastError(void) {
    ShimState& st = shim_state();
    std::lock_guard<std::mutex> lk(st.mu);
    int e = st.last_rt_error;
    st.last_rt_error = 0;
    return e;
}
CHRONO_SHIM_API int cudaMalloc(void** devPtr, size_t size) {
    if (!devPtr || size == 0u) return kErrInvalidValue;
    uint64_t p = 0ull;
    int rc = cuMemAlloc_v2(&p, size);
    if (rc == kErrSuccess) *devPtr = reinterpret_cast<void*>(static_cast<uintptr_t>(p));
    return rc;
}
CHRONO_SHIM_API int cudaFree(void* devPtr) {
    return cuMemFree_v2(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(devPtr)));
}
CHRONO_SHIM_API int cudaMallocHost(void** ptr, size_t size) { return cuMemAllocHost_v2(ptr, size); }
CHRONO_SHIM_API int cudaFreeHost(void* ptr) { return cuMemFreeHost(ptr); }
CHRONO_SHIM_API int cudaMemcpy(void* dst, const void* src, size_t count, int kind) {
    if (count == 0u) return kErrSuccess;
    if (!dst || !src) return kErrInvalidValue;
    if (kind == 1) return cuMemcpyHtoD_v2(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)), src, count);
    if (kind == 2) return cuMemcpyDtoH_v2(dst, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)), count);
    if (kind == 3) return cuMemcpyDtoD_v2(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)),
                                          static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)), count);
    std::memcpy(dst, src, count);
    return kErrSuccess;
}
CHRONO_SHIM_API int cudaMemcpyAsync(void* dst, const void* src, size_t count, int kind, void* stream) {
    if (count == 0u) return kErrSuccess;
    if (!dst || !src) return kErrInvalidValue;
    if (kind == 1) return cuMemcpyHtoDAsync_v2(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)), src, count, stream);
    if (kind == 2) return cuMemcpyDtoHAsync_v2(dst, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)), count, stream);
    if (kind == 3) return cuMemcpyDtoDAsync_v2(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)),
                                               static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)), count, stream);
    std::memcpy(dst, src, count);
    return kErrSuccess;
}
CHRONO_SHIM_API int cudaMemset(void* devPtr, int value, size_t count) {
    return cuMemsetD8_v2(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(devPtr)), static_cast<unsigned char>(value), count);
}
CHRONO_SHIM_API int cudaMemsetAsync(void* devPtr, int value, size_t count, void* stream) {
    return cuMemsetD8Async(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(devPtr)), static_cast<unsigned char>(value), count, stream);
}
CHRONO_SHIM_API int cudaStreamCreate(void** pStream) { return cuStreamCreate(pStream, 0u); }
CHRONO_SHIM_API int cudaStreamCreateWithFlags(void** pStream, unsigned int flags) { return cuStreamCreate(pStream, flags); }
CHRONO_SHIM_API int cudaStreamDestroy(void* stream) { return cuStreamDestroy_v2(stream); }
CHRONO_SHIM_API int cudaStreamSynchronize(void* stream) { return cuStreamSynchronize(stream); }
CHRONO_SHIM_API int cudaEventCreate(void** event) { return cuEventCreate(event, 0u); }
CHRONO_SHIM_API int cudaEventDestroy(void* event) { return cuEventDestroy_v2(event); }
CHRONO_SHIM_API int cudaEventRecord(void* event, void* stream) { return cuEventRecord(event, stream); }
CHRONO_SHIM_API int cudaEventSynchronize(void* event) { return cuEventSynchronize(event); }
CHRONO_SHIM_API int cudaEventElapsedTime(float* ms, void* start, void* end) { return cuEventElapsedTime(ms, start, end); }
CHRONO_SHIM_API int cudaStreamBeginCapture(void* stream, int mode) { return cuStreamBeginCapture_v2(stream, mode); }
CHRONO_SHIM_API int cudaStreamEndCapture(void* stream, void** pGraph) { return cuStreamEndCapture(stream, pGraph); }
CHRONO_SHIM_API int cudaGraphInstantiate(void** pGraphExec, void* graph, void** pErrNode, char* logBuf, size_t bufSz) {
    return cuGraphInstantiate(pGraphExec, graph, pErrNode, logBuf, bufSz);
}
CHRONO_SHIM_API int cudaGraphLaunch(void* graphExec, void* stream) { return cuGraphLaunch(graphExec, stream); }
CHRONO_SHIM_API int cudaGraphExecDestroy(void* graphExec) { return cuGraphExecDestroy(graphExec); }
CHRONO_SHIM_API int cudaGraphDestroy(void* graph) { return cuGraphDestroy(graph); }

// ============================================================================
// Standard AMD HIP C-ABI Exports
// ============================================================================

CHRONO_SHIM_API int hipInit(unsigned int flags) {
    return cuInit(flags);
}

CHRONO_SHIM_API int hipGetDeviceCount(int* count) {
    return cuDeviceGetCount(count);
}

CHRONO_SHIM_API int hipSetDevice(int deviceId) {
    if (deviceId < 0) return kErrInvalidValue;
    ShimState& st = shim_state();
    std::lock_guard<std::mutex> lk(st.mu);
    return ensure_backend_locked(st, deviceId);
}

CHRONO_SHIM_API int hipMalloc(void** ptr, size_t size) {
    if (!ptr || size == 0u) return kErrInvalidValue;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    void* p = nullptr;
    if (!b->malloc_dev(p, size)) return kErrOutOfMemory;
    *ptr = p;
    return kErrSuccess;
}

CHRONO_SHIM_API int hipFree(void* ptr) {
    if (!ptr) return kErrSuccess;
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    b->free_dev(ptr);
    return kErrSuccess;
}

CHRONO_SHIM_API int hipMemcpy(void* dst, const void* src, size_t sizeBytes, int kind) {
    if (sizeBytes == 0u) return kErrSuccess;
    if (!dst || !src) return kErrInvalidValue;
    if (kind == 0 /*hipMemcpyHostToHost*/) {
        std::memcpy(dst, src, sizeBytes);
        return kErrSuccess;
    }
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    if (kind == 1 /*hipMemcpyHostToDevice*/) {
        return b->memcpy_h2d(dst, src, sizeBytes) ? kErrSuccess : kErrUnknown;
    }
    if (kind == 2 /*hipMemcpyDeviceToHost*/) {
        return b->memcpy_d2h(dst, src, sizeBytes) ? kErrSuccess : kErrUnknown;
    }
    if (kind == 3 /*hipMemcpyDeviceToDevice*/) {
        if (!b->memcpy_d2d_async(dst, src, sizeBytes, nullptr)) return kErrUnknown;
        return b->sync_stream(nullptr) ? kErrSuccess : kErrUnknown;
    }
    return kErrInvalidValue;
}

CHRONO_SHIM_API int hipModuleLoad(void** module, const char* fname) {
    return cuModuleLoad(module, fname);
}

CHRONO_SHIM_API int hipModuleLoadData(void** module, const void* image) {
    return cuModuleLoadData(module, image);
}

CHRONO_SHIM_API int hipModuleUnload(void* module) {
    return cuModuleUnload(module);
}

CHRONO_SHIM_API int hipModuleGetFunction(void** function, void* module, const char* kname) {
    return cuModuleGetFunction(function, module, kname);
}

CHRONO_SHIM_API int hipModuleLaunchKernel(
    void* f,
    unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
    unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
    unsigned int sharedMemBytes,
    void* stream,
    void** kernelParams,
    void** extra)
{
    return cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
                          sharedMemBytes, stream, kernelParams, extra);
}

CHRONO_SHIM_API int hipStreamCreate(void** stream) {
    return cuStreamCreate(stream, 0u);
}

CHRONO_SHIM_API int hipStreamDestroy(void* stream) {
    return cuStreamDestroy_v2(stream);
}

CHRONO_SHIM_API int hipStreamSynchronize(void* stream) {
    return cuStreamSynchronize(stream);
}

CHRONO_SHIM_API int hipDeviceSynchronize(void) { return cuStreamSynchronize(nullptr); }
CHRONO_SHIM_API int hipHostMalloc(void** ptr, size_t size, unsigned int flags) { return cuMemHostAlloc(ptr, size, flags); }
CHRONO_SHIM_API int hipHostFree(void* ptr) { return cuMemFreeHost(ptr); }
CHRONO_SHIM_API int hipMemcpyAsync(void* dst, const void* src, size_t sizeBytes, int kind, void* stream) {
    return cudaMemcpyAsync(dst, src, sizeBytes, kind, stream);
}
CHRONO_SHIM_API int hipMemset(void* dst, int value, size_t sizeBytes) { return cudaMemset(dst, value, sizeBytes); }
CHRONO_SHIM_API int hipMemsetAsync(void* dst, int value, size_t sizeBytes, void* stream) {
    return cudaMemsetAsync(dst, value, sizeBytes, stream);
}
CHRONO_SHIM_API int hipEventCreate(void** event) { return cuEventCreate(event, 0u); }
CHRONO_SHIM_API int hipEventDestroy(void* event) { return cuEventDestroy_v2(event); }
CHRONO_SHIM_API int hipEventRecord(void* event, void* stream) { return cuEventRecord(event, stream); }
CHRONO_SHIM_API int hipEventSynchronize(void* event) { return cuEventSynchronize(event); }
CHRONO_SHIM_API int hipEventElapsedTime(float* ms, void* start, void* stop) { return cuEventElapsedTime(ms, start, stop); }
CHRONO_SHIM_API int hipStreamBeginCapture(void* stream, int mode) { return cuStreamBeginCapture_v2(stream, mode); }
CHRONO_SHIM_API int hipStreamEndCapture(void* stream, void** pGraph) { return cuStreamEndCapture(stream, pGraph); }
CHRONO_SHIM_API int hipGraphInstantiate(void** pGraphExec, void* graph, void** pErrNode, char* logBuf, size_t bufSz) {
    return cuGraphInstantiate(pGraphExec, graph, pErrNode, logBuf, bufSz);
}
CHRONO_SHIM_API int hipGraphLaunch(void* graphExec, void* stream) { return cuGraphLaunch(graphExec, stream); }
CHRONO_SHIM_API int hipGraphExecDestroy(void* graphExec) { return cuGraphExecDestroy(graphExec); }
CHRONO_SHIM_API int hipGraphDestroy(void* graph) { return cuGraphDestroy(graph); }

CHRONO_SHIM_API int chrono_shim_flush_stream(void* stream) {
    gpu_sim::GpuBackend* b = get_ready_backend();
    if (!b) return kErrNotInitialized;
    return b->flush_stream_nonblocking(stream) ? kErrSuccess : kErrUnknown;
}

CHRONO_SHIM_API int chrono_shim_parse_hsaco_elf(
    const void* image,
    size_t bytes,
    chrono::baremetal::HsacoElfSummary* out_summary)
{
    if (!out_summary) return kErrInvalidValue;
    std::memset(out_summary, 0, sizeof(*out_summary));
    chrono::baremetal::HsacoParsedImage parsed;
    std::string err;
    if (!chrono::baremetal::parse_hsaco_elf64(image, bytes, parsed, err)) {
        chrono::baremetal::copy_cstr(out_summary->error, sizeof(out_summary->error), err.c_str());
        return kErrInvalidImage;
    }
    out_summary->ok = 1;
    out_summary->e_flags = parsed.e_flags;
    out_summary->num_segments = static_cast<uint32_t>(parsed.load_segments.size());
    out_summary->num_kernels = static_cast<uint32_t>(parsed.kernels.size());
    out_summary->image_span_bytes = parsed.image_span_bytes();
    if (!parsed.kernels.empty()) {
        const auto& k0 = parsed.kernels[0];
        out_summary->first_lds_bytes = k0.kd.group_segment_fixed_size;
        out_summary->first_scratch_bytes = k0.kd.private_segment_fixed_size;
        out_summary->first_kernarg_size = k0.kd.kernarg_size;
        out_summary->first_wave32 = ((k0.kd.kernel_code_properties & (1u << 10)) != 0u) ? 1u : 0u;
        out_summary->first_kd_vaddr = k0.kd_vaddr;
        out_summary->first_entry_vaddr = k0.entry_vaddr;
        chrono::baremetal::copy_cstr(out_summary->first_kernel_name, sizeof(out_summary->first_kernel_name), k0.name.c_str());
    }
    return kErrSuccess;
}

// ============================================================================
// Chrono Shim Diagnostics, Vulkan Compute Queue & Linux Bare-Metal Probes
// ============================================================================

CHRONO_SHIM_API int chrono_shim_backend_info(ChronoShimBackendInfo* out_info) {
    if (!out_info) return kErrInvalidValue;
    std::memset(out_info, 0, sizeof(*out_info));
    ShimState& st = shim_state();
    std::lock_guard<std::mutex> lk(st.mu);
    out_info->initialized = st.initialized ? 1 : 0;
    out_info->device_id = st.active_device;
    out_info->device_count = st.device_count;
    out_info->high_res_timer_active = st.hires_timer.active() ? 1 : 0;
    chrono::winqueue::copy_cstr(out_info->last_error, sizeof(out_info->last_error), st.last_error.c_str());
    if (st.backend) {
        const auto p = st.backend->device_profile();
        out_info->num_multiprocessors = p.num_multiprocessors;
        out_info->wave_size = p.wave_size;
        out_info->total_vram_bytes = p.total_vram_bytes;
        chrono::winqueue::copy_cstr(out_info->backend, sizeof(out_info->backend), p.backend);
        chrono::winqueue::copy_cstr(out_info->device_name, sizeof(out_info->device_name), p.device_name);
        chrono::winqueue::copy_cstr(out_info->arch_name, sizeof(out_info->arch_name), p.arch_name);
        chrono::winqueue::copy_cstr(out_info->blas_name, sizeof(out_info->blas_name), p.blas_name);
    }
    return kErrSuccess;
}

CHRONO_SHIM_API int chrono_shim_vulkan_probe(chrono::winqueue::VulkanProbeResult* out_probe) {
    if (!out_probe) return kErrInvalidValue;
    *out_probe = chrono::winqueue::VulkanComputeProbe::probe();
    return (out_probe->available != 0) ? kErrSuccess : kErrNoDevice;
}

CHRONO_SHIM_API int chrono_shim_vulkan_compute_selftest(
    int requested_device,
    uint32_t count,
    float* out_max_err,
    double* out_ms,
    char* out_dev_name,
    size_t dev_name_cap,
    char* out_err,
    size_t err_cap)
{
    chrono::winqueue::VulkanComputeQueue q;
    std::string err;
    if (!q.init(requested_device, err)) {
        if (out_err && err_cap > 0u) chrono::winqueue::copy_cstr(out_err, err_cap, err.c_str());
        return kErrNoDevice;
    }
    if (out_dev_name && dev_name_cap > 0u) {
        chrono::winqueue::copy_cstr(out_dev_name, dev_name_cap, q.device_name().c_str());
    }
    float max_err = 0.0f;
    double elapsed_ms = 0.0;
    if (!q.run_affine_selftest(count, max_err, elapsed_ms, err)) {
        if (out_err && err_cap > 0u) chrono::winqueue::copy_cstr(out_err, err_cap, err.c_str());
        return kErrUnknown;
    }
    if (out_max_err) *out_max_err = max_err;
    if (out_ms) *out_ms = elapsed_ms;
    return kErrSuccess;
}

CHRONO_SHIM_API int chrono_shim_linux_baremetal_probe(
    chrono::baremetal::LinuxBaremetalProbeResult* out_probe)
{
    if (!out_probe) return kErrInvalidValue;
    *out_probe = chrono::baremetal::probe_linux_baremetal();
    return kErrSuccess;
}

CHRONO_SHIM_API int chrono_shim_baremetal_packet_selftest(void) {
    using namespace chrono::baremetal;
    // 1. Verify HSA AQL 64-byte packet formatting & lock-free ring + doorbell commit
    alignas(64) HsaKernelDispatchPacket ring[4]{};
    uint64_t write_ptr = 0ull;
    uint64_t read_ptr = 0ull;
    volatile uint64_t doorbell = 0xFFFFFFFFFFFFFFFFull;
    HsaSignalStruct sig{};
    sig.kind = 1;
    sig.value.store(0, std::memory_order_relaxed);

    KfdAqlQueue q;
    q.attach_ring(ring, 4u, &write_ptr, &read_ptr, &doorbell);
    const auto pkt = KfdAqlQueue::build_dispatch_packet(
        0x10000040ull, 0x20000000ull,
        4u, 1u, 1u,
        64u, 1u, 1u,
        1024u, 0u,
        reinterpret_cast<uint64_t>(&sig), true);
    if (!q.submit_aql_packet(pkt)) return 101;
    if ((ring[0].header & 0xFFu) != kHsaPacketTypeKernelDispatch) return 102;
    if (ring[0].grid_size_x != 256u || ring[0].workgroup_size_x != 64u) return 103;
    if (ring[0].kernel_object != 0x10000040ull || ring[0].kernarg_address != 0x20000000ull) return 104;
    if (write_ptr != 1ull || doorbell != 0ull) return 105;
    if (!KfdAqlQueue::wait_signal(&sig, 16ull)) return 106;

    // 2. Verify NVIDIA QMD v4 256-byte descriptor & GPFIFO/pushbuffer encoders
    NvQmdDispatchConfig cfg{};
    cfg.qmd_major_version = 4u;
    cfg.program_address = 0x00007F0012340000ull;
    cfg.const_buf0_address = 0x0000001000001000ull;
    cfg.const_buf0_size = 0x200u;
    cfg.grid_x = 8u; cfg.grid_y = 2u; cfg.grid_z = 1u;
    cfg.block_x = 128u; cfg.block_y = 1u; cfg.block_z = 1u;
    cfg.smem_bytes = 4096u;
    cfg.register_count = 48u;
    const NvQmdDescriptor qmd = NvQmdQueue::encode_qmd(cfg);
    if (qmd.get_bits(356u, 359u) != 4ull) return 201;
    if (qmd.get_bits(384u, 415u) != 8ull || qmd.get_bits(576u, 591u) != 128ull) return 202;
    if (qmd.get_bits(1536u, 1567u) != 0x12340000ull || qmd.get_bits(1568u, 1599u) != 0x00007F00ull) return 203;
    if (qmd.get_bits(448u, 465u) != 4096ull || qmd.get_bits(544u, 552u) != 48ull) return 204;

    uint32_t pb[4] = {};
    if (NvQmdQueue::encode_qmd_launch_pushbuf(0x0000000200001000ull, pb) != 4u) return 205;
    if (pb[1] != 0x02000010u || pb[3] != 9u) return 206;
    const NvGpfifoEntry gpe = NvGpfifoEntry::encode(0x0000000100002000ull, 4u);
    if (((gpe.raw >> 42) & 0x1FFFFFull) != 4ull) return 207;
    return kErrSuccess;
}

CHRONO_SHIM_API int chrono_shim_shutdown(void) {
    ShimState& st = shim_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.fast_backend.store(nullptr, std::memory_order_release);
    st.backend.reset();
    st.retired_backends.clear();
    st.hires_timer.release();
    st.initialized = false;
    st.device_count = 0;
    st.device_name.clear();
    return kErrSuccess;
}

} // extern "C"
