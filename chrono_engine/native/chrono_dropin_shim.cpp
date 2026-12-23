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

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>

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
    std::mutex                                  mu;
    std::unique_ptr<gpu_sim::GpuBackend>        backend;
    chrono::winqueue::ScopedWinHighResTimer     hires_timer{0u}; // acquired on init
    bool                                        initialized = false;
    int                                         active_device = 0;
    int                                         device_count = 0;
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
        st.backend.reset();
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
    return kErrSuccess;
}

gpu_sim::GpuBackend* get_ready_backend() {
    ShimState& st = shim_state();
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
    st.backend.reset();
    st.hires_timer.release();
    st.initialized = false;
    st.device_count = 0;
    st.device_name.clear();
    return kErrSuccess;
}

} // extern "C"
