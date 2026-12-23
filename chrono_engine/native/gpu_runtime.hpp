// gpu_runtime.hpp — Backend-Agnostic Dynamic GPU Runtime + Hardware Auto-Tuner
// (AMD ROCm/HIP 6.4 + NVIDIA CUDA Driver API + Apple Silicon Metal 3/4)
//
// Zero compile-time HIP or CUDA SDK dependency; zero OpenMP dependency.
//   - AMD ROCm: dynamically loads `C:\Windows\System32\amdhip64_6.dll` (Windows) or `libamdhip64.so` (Linux)
//     NEVER loads `amdhip64_7.dll`! Optional dynamic `librocblas.so` on Linux ONLY.
//   - NVIDIA CUDA: dynamically loads `nvcuda.dll` (Windows) or `libcuda.so.1` (Linux) + dynamic `libcublas`.
//   - Apple Silicon Metal: compiles `metal_backend.mm` on macOS (`__APPLE__`) with runtime `.metal` +
//     `MTLBinaryArchive` caching + `MPSMatrixMultiplication` + Unified Memory zero-copy.

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
    #include <immintrin.h>
#endif

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    using DynLibHandle = HMODULE;
    inline DynLibHandle dynlib_open(const char* name) { return LoadLibraryA(name); }
    inline void* dynlib_sym(DynLibHandle h, const char* sym) {
        return h ? reinterpret_cast<void*>(GetProcAddress(h, sym)) : nullptr;
    }
    inline void dynlib_close(DynLibHandle h) { if (h) FreeLibrary(h); }
#else
    #include <dlfcn.h>
    using DynLibHandle = void*;
    inline DynLibHandle dynlib_open(const char* name) { return dlopen(name, RTLD_NOW | RTLD_LOCAL); }
    inline void* dynlib_sym(DynLibHandle h, const char* sym) { return h ? dlsym(h, sym) : nullptr; }
    inline void dynlib_close(DynLibHandle h) { if (h) dlclose(h); }
#endif

namespace gpu_sim {

// Plain C-ABI hardware profile exposed directly to C++ host runtimes and Python SDKs.
struct GpuDeviceProfile {
    char     backend[32];
    char     device_name[128];
    char     arch_name[64];
    char     blas_name[64];
    int32_t  cc_major;
    int32_t  cc_minor;
    int32_t  num_multiprocessors;   // CUDA SMs / ROCm WGPs or CUs / Metal GPU cores
    int32_t  wave_size;             // 32 (CUDA / RDNA / Metal) or 64 (CDNA / GCN)
    int32_t  shared_mem_per_blk;    // bytes
    int32_t  clock_khz;
    uint64_t total_vram_bytes;
    int32_t  has_fp16_tc;           // 1 if hardware FP16 matrix/dot2 acceleration is optimal
    int32_t  has_bf16_tc;           // 1 if hardware BF16 matrix acceleration is optimal
    int32_t  has_vendor_blas;       // 1 if cuBLAS / Linux rocBLAS / Metal MPS is active
    int32_t  unified_memory;        // 1 on Apple Silicon / integrated APU
    uint32_t phys_block_size;       // auto-tuned threads/block for physics kernels
    uint32_t env_block_size;        // auto-tuned threads/block for env kernels
    uint32_t target_split_blocks;   // auto-tuned Split-K / Split-M saturation target
    uint32_t recommended_max_mb;    // auto-tuned PPO minibatch activation buffer cap
    uint32_t recommended_num_envs;  // auto-tuned default num_envs for VRAM & SM/CU count
};

inline void copy_str_field(char* dst, size_t cap, const char* src) {
    if (!dst || cap == 0) return;
    if (!src) { dst[0] = '\0'; return; }
    std::strncpy(dst, src, cap - 1);
    dst[cap - 1] = '\0';
}

// HyperSim v6.0 Per-Architecture Microarchitectural Tuning Matrix:
// Explicit silicon-level profiles for NVIDIA B100/B200/B300 (sm_100/103), RTX PRO 6000 / RTX 5090 (sm_120),
// H100 (sm_90), RTX 4090 & L4 (sm_89), A100 (sm_80), T4 (sm_75), AMD RX 6800S (gfx1032) & RDNA3/4/CDNA,
// and CPU Integrated GPUs (AMD 680M/780M/890M APU, Apple Silicon M1..M5 UMA, CUDA Tegra/Orin UMA).
struct GpuArchTuning {
    const char* arch_tag = "generic_gpu";
    uint32_t    phys_tile_envs = 4096u;
    uint32_t    ppo_micro_mb = 16384u;
    uint32_t    delspg_grid_mult = 1u;
    int32_t     recommended_fp8_mode = 0; // 0=BF16/FP16, 4=fp8_l0bf16
    bool        is_igpu = false;
    bool        prefer_graph = true;
    bool        has_fast_fp64 = false; // true ONLY on 1/2-rate FP64 datacenter silicon (sm_80/90/100, CDNA)
    size_t      l2_cache_bytes = 0u;
};

inline bool hs_env_flag_on(const char* name) {
#ifdef _WIN32
    char buf[16] = {};
    if (GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf))) > 0) {
        return buf[0] == '1' || buf[0] == 't' || buf[0] == 'T' || buf[0] == 'y' || buf[0] == 'Y';
    }
    return false;
#else
    const char* v = std::getenv(name);
    return (v != nullptr) && (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
#endif
}

inline GpuArchTuning query_arch_tuning(const GpuDeviceProfile& p, size_t l2_bytes = 0u) {
    GpuArchTuning t{};
    t.l2_cache_bytes = l2_bytes;
    const uint32_t mp = (p.num_multiprocessors > 0) ? static_cast<uint32_t>(p.num_multiprocessors) : 16u;
    const bool force_igpu = hs_env_flag_on("CHRONO_IGPU_MODE");
    const bool is_cuda  = (std::strcmp(p.backend, "cuda") == 0);
    const bool is_metal = (std::strcmp(p.backend, "metal") == 0);
    const bool is_rocm  = !is_cuda && !is_metal;

    // Detect CPU integrated GPUs (AMD Radeon 680M/780M/890M APU, Apple Silicon base/Pro UMA, CUDA integrated)
    const bool is_amd_apu = is_rocm && (
        p.unified_memory != 0 ||
        std::strncmp(p.arch_name, "gfx1035", 7) == 0 ||
        std::strncmp(p.arch_name, "gfx1103", 7) == 0 ||
        std::strncmp(p.arch_name, "gfx115",  6) == 0 ||
        std::strncmp(p.arch_name, "gfx90c",  6) == 0 ||
        std::strstr(p.device_name, "780M") != nullptr ||
        std::strstr(p.device_name, "680M") != nullptr ||
        std::strstr(p.device_name, "890M") != nullptr ||
        std::strstr(p.device_name, "Radeon Graphics") != nullptr);
    const bool is_apple_igpu = is_metal && (mp <= 20u);
    const bool is_cuda_igpu  = is_cuda && (p.unified_memory != 0);

    if (force_igpu || is_amd_apu || is_cuda_igpu) {
        t.arch_tag = is_amd_apu ? "amd_apu_igpu_turbo" : (is_cuda_igpu ? "cuda_uma_igpu_turbo" : "igpu_uma_turbo");
        t.is_igpu = true;
        // Tight L2-resident tiling keeps compressed physics + 2-byte FP16 PPO inside iGPU L2 (bypasses DDR5!);
        // High-CU APUs (e.g. Strix Halo gfx1151 40-CU) scale cleanly to 4096 envs.
        const bool is_strix_halo = (std::strncmp(p.arch_name, "gfx1151", 7) == 0) || (mp >= 24u);
        t.phys_tile_envs = is_strix_halo ? 4096u : ((l2_bytes >= 4u * 1024u * 1024u) ? 2048u : 1024u);
        t.ppo_micro_mb = is_strix_halo ? 4096u : 1024u;
        t.delspg_grid_mult = (is_rocm && p.wave_size == 32) ? 2u : 1u;
        t.recommended_fp8_mode = 0;
        t.prefer_graph = true;
        return t;
    }

    if (is_metal) {
        t.is_igpu = is_apple_igpu;
        t.arch_tag = is_apple_igpu ? "apple_silicon_uma_base" : "apple_silicon_uma_max";
        // Apple Silicon SLC (16-96 MB): keep working set strictly SLC-resident while keeping >=2 tg/core
        uint32_t pt = ((mp * 128u + 63u) / 64u) * 64u;
        t.phys_tile_envs = is_apple_igpu ? std::clamp(pt, 1024u, 2048u) : std::clamp(pt, 2048u, 8192u);
        t.ppo_micro_mb = is_apple_igpu ? 2048u : 4096u;
        t.delspg_grid_mult = 1u;
        t.recommended_fp8_mode = 0;
        t.prefer_graph = false;
        return t;
    }

    if (is_cuda) {
        // Occupancy-vs-L2 Roofline Principle:
        //   At 64 threads/block (2 warps/blk), saturating warp schedulers requires >= ~3-4 blks/SM (256*mp envs).
        //   Sub-batching PPO micro_mb only helps when L2 >= 32MB absorbs the 2-byte hidden pyramid; on small-L2
        //   GPUs (e.g. T4 4MB L2), full-MB GEMMs maximize Tensor Core tile utilization (+13% PPO TFLOPS).
        const int cc = p.cc_major * 10 + p.cc_minor;
        if (cc >= 120) {
            // NVIDIA RTX PRO 6000 (188 SMs, 128MB L2) & RTX 5090 (170 SMs, 96MB L2) Blackwell sm_120 (99KB SMEM/SM)
            const bool is_pro = (mp >= 180u || std::strstr(p.device_name, "PRO") != nullptr);
            t.arch_tag = is_pro ? "nvidia_rtx_pro_6000_sm120" : "nvidia_rtx_5090_sm120";
            t.phys_tile_envs = 32768u; // >=2.7 blks/SM across all 188/170 SMs while staying L2-hot
            t.ppo_micro_mb = is_pro ? 32768u : 16384u;
            t.recommended_fp8_mode = 4; // fp8_l0bf16
        } else if (cc >= 100) {
            // NVIDIA B100 / B200 / B300 Datacenter Blackwell (sm_100/103, 126MB L2, 8 TB/s HBM3e, 228KB SMEM)
            t.arch_tag = "nvidia_b100_b300_sm100";
            t.phys_tile_envs = 65536u;
            t.ppo_micro_mb = 32768u;
            t.recommended_fp8_mode = 4;
            t.has_fast_fp64 = true;
        } else if (cc >= 90) {
            // NVIDIA H100 / H200 Hopper (sm_90, 132 SMs, 50MB L2, 3.35 TB/s HBM3)
            t.arch_tag = "nvidia_h100_sm90";
            t.phys_tile_envs = 32768u; // 3.9 blks/SM across 132 SMs -> saturates 3.35 TB/s HBM3
            t.ppo_micro_mb = 16384u;
            t.recommended_fp8_mode = 4;
            t.has_fast_fp64 = true;
        } else if (cc >= 89) {
            // Ada Lovelace: RTX 4090 (128 SMs, 72MB L2, 1 TB/s) vs L4 (58 SMs, 48MB L2, 300 GB/s!)
            if (mp >= 96u) {
                t.arch_tag = "nvidia_rtx_4090_sm89";
                t.phys_tile_envs = 16384u; // 2.0 blks/SM across 128 SMs
                t.ppo_micro_mb = 16384u;
            } else {
                t.arch_tag = "nvidia_l4_sm89";
                t.phys_tile_envs = 8192u; // 2.2 blks/SM across 58 SMs + 46MB working set <= 48MB L2!
                t.ppo_micro_mb = 8192u;   // 27MB FP16/BF16 hidden pyramid <= 48MB L2 -> breaks 300 GB/s wall!
            }
            t.recommended_fp8_mode = 4;
        } else if (cc >= 80) {
            // NVIDIA A100 (sm_80, 108 SMs, 40MB L2, 1.56-2.04 TB/s HBM2e) & RTX 3090 (sm_86)
            t.arch_tag = (cc == 80) ? "nvidia_a100_sm80" : "nvidia_ampere_sm86";
            t.phys_tile_envs = (cc == 80) ? 32768u : 16384u;
            t.ppo_micro_mb = (cc == 80) ? 16384u : 8192u;
            t.recommended_fp8_mode = 0;
            t.has_fast_fp64 = (cc == 80);
        } else {
            // NVIDIA T4 Turing (sm_75, 40 SMs, 4MB L2, 300 GB/s GDDR6, direct 2-byte FP16 TC!)
            // 4MB L2 is smaller than 1 physics tile -> avoid splitting B=8192 (>=3.2 blks/SM) & use full-MB GEMMs!
            t.arch_tag = "nvidia_t4_sm75";
            t.phys_tile_envs = 16384u;
            t.ppo_micro_mb = 0u; // 0 = use full minibatch MB (up to max_mb) for peak Turing TC efficiency
            t.recommended_fp8_mode = 0;
        }
        t.delspg_grid_mult = 1u;
        t.prefer_graph = true;
        return t;
    }

    // AMD ROCm discrete GPUs (RX 6800S RDNA2 gfx1032, RDNA3/4 gfx11/12, CDNA MI250/MI300)
    const bool is_cdna = (std::strncmp(p.arch_name, "gfx9", 4) == 0);
    if (is_cdna) {
        t.arch_tag = "amd_cdna_wave64";
        t.phys_tile_envs = 16384u;
        t.ppo_micro_mb = 16384u;
        t.delspg_grid_mult = 1u;
        t.has_fast_fp64 = true;
    } else if (std::strncmp(p.arch_name, "gfx1032", 7) == 0 || std::strstr(p.device_name, "6800S") != nullptr) {
        // AMD RX 6800S (gfx1032, 16 WGP / 32 CUs, 32 MB Infinity Cache, 256 GB/s GDDR6, Wave32 DPP)
        t.arch_tag = "amd_rx_6800s_gfx1032";
        t.phys_tile_envs = 4096u; // 4096 compressed envs fit in 32MB Infinity Cache + 2 blks/CU at B=4096!
        t.ppo_micro_mb = 8192u;   // Direct FP16 hidden pyramid fits cleanly in 32MB Infinity Cache!
        t.delspg_grid_mult = 2u;
    } else {
        t.arch_tag = (std::strncmp(p.arch_name, "gfx11", 5) == 0 || std::strncmp(p.arch_name, "gfx12", 5) == 0)
                     ? "amd_rdna34_wave32" : "amd_rdna2_wave32";
        uint32_t pt = ((mp * 256u + 127u) / 128u) * 128u;
        t.phys_tile_envs = std::clamp(pt, 4096u, 16384u);
        t.ppo_micro_mb = 8192u;
        t.delspg_grid_mult = (p.wave_size == 32) ? 2u : 1u;
    }
    t.recommended_fp8_mode = 0;
    t.prefer_graph = true;
    return t;
}

inline void finalize_autotune_profile(GpuDeviceProfile& p, size_t l2_bytes = 0u) {
    const double gb = static_cast<double>(p.total_vram_bytes) / (1024.0 * 1024.0 * 1024.0);
    const int mp = (p.num_multiprocessors > 0) ? p.num_multiprocessors : 16;
    const GpuArchTuning tun = query_arch_tuning(p, l2_bytes);

    if (tun.is_igpu) {
        p.phys_block_size = 64u;
        p.env_block_size = 64u;
        uint32_t tsb = static_cast<uint32_t>(mp * (p.wave_size == 32 ? 6 : 4));
        p.target_split_blocks = std::clamp(tsb, 32u, 256u);
        if (gb >= 16.0)      { p.recommended_num_envs = 2048u; p.recommended_max_mb = 8192u; }
        else if (gb >= 8.0)  { p.recommended_num_envs = 1024u; p.recommended_max_mb = 4096u; }
        else                 { p.recommended_num_envs = 512u;  p.recommended_max_mb = 2048u; }
        return;
    }

    if (std::strcmp(p.backend, "cuda") == 0) {
        // 64 threads/block (2 warps/blk) -> <=128 regs/thread @ 8 blks/SM (16 warps/SM) with 0 spills sm_75..sm_120!
        p.phys_block_size = 64u;
        p.env_block_size = 128u;
        uint32_t tsb = static_cast<uint32_t>(mp * 4);
        p.target_split_blocks = std::clamp(tsb, 128u, 1024u);
        if (gb >= 70.0)      { p.recommended_num_envs = 32768u; p.recommended_max_mb = 131072u; }
        else if (gb >= 35.0) { p.recommended_num_envs = 16384u; p.recommended_max_mb = 65536u; }
        else if (gb >= 20.0) { p.recommended_num_envs = 12288u; p.recommended_max_mb = 32768u; }
        else if (gb >= 14.0) { p.recommended_num_envs = 8192u;  p.recommended_max_mb = 16384u; }
        else                 { p.recommended_num_envs = 4096u;  p.recommended_max_mb = 8192u; }
    } else if (std::strcmp(p.backend, "metal") == 0) {
        // Apple Silicon M1..M5+: SIMD width 32, high register-file occupancy at 64 threads/tg
        p.phys_block_size = 64u;
        p.env_block_size = 64u;
        uint32_t tsb = static_cast<uint32_t>(mp * 4);
        p.target_split_blocks = std::clamp(tsb, 64u, 512u);
        if (gb >= 48.0)      { p.recommended_num_envs = 8192u; p.recommended_max_mb = 32768u; }
        else if (gb >= 20.0) { p.recommended_num_envs = 4096u; p.recommended_max_mb = 16384u; }
        else if (gb >= 12.0) { p.recommended_num_envs = 2048u; p.recommended_max_mb = 8192u; }
        else                 { p.recommended_num_envs = 1024u; p.recommended_max_mb = 4096u; }
    } else {
        // AMD ROCm (RDNA2/3/4 Wave32 or CDNA Wave64; num_multiprocessors normalized to CU count)
        p.phys_block_size = (p.wave_size == 64) ? 128u : 64u;
        p.env_block_size = (p.wave_size == 64) ? 128u : 64u;
        uint32_t tsb = static_cast<uint32_t>(mp) * 4u;
        p.target_split_blocks = std::clamp(tsb, 128u, 1024u);
        if (gb >= 64.0)      { p.recommended_num_envs = 32768u; p.recommended_max_mb = 65536u; }
        else if (gb >= 20.0) { p.recommended_num_envs = 12288u; p.recommended_max_mb = 32768u; }
        else if (gb >= 12.0) { p.recommended_num_envs = 8192u;  p.recommended_max_mb = 16384u; }
        else                 { p.recommended_num_envs = 4096u;  p.recommended_max_mb = 8192u; }
    }
}

// Auto-tuned L2/Infinity-Cache/SLC physics substep batch tile size (Wave32-aligned, arch- & NB-aware!)
inline uint32_t recommended_phys_tile_envs(
    const GpuDeviceProfile& p,
    size_t l2_bytes = 0u,
    int32_t nb = 0,
    int32_t n_br_slots = 0)
{
    const char* env_t = nullptr;
#ifdef _WIN32
    char env_buf[32] = {};
    if (GetEnvironmentVariableA("CHRONO_PHYS_TILE", env_buf, static_cast<DWORD>(sizeof(env_buf))) > 0 || GetEnvironmentVariableA("HYPERSIM_PHYS_TILE", env_buf, static_cast<DWORD>(sizeof(env_buf))) > 0) {
        env_t = env_buf;
    }
#else
    env_t = std::getenv("CHRONO_PHYS_TILE"); if (!env_t) env_t = std::getenv("HYPERSIM_PHYS_TILE");
#endif
    if (env_t) {
        int v = std::atoi(env_t);
        if (v >= 128) return ((static_cast<uint32_t>(v) + 31u) / 32u) * 32u;
    }
    const auto tun = query_arch_tuning(p, l2_bytes);
    if (nb > 0 && !tun.is_igpu && l2_bytes >= 16u * 1024u * 1024u) {
        const uint32_t mp = (p.num_multiprocessors > 0) ? static_cast<uint32_t>(p.num_multiprocessors) : 16u;
        const int32_t nbr = (n_br_slots > 0 && n_br_slots <= nb) ? n_br_slots : nb;
        const size_t env_ws_bytes = static_cast<size_t>(nb * 30 + nbr * 33 + 128) * 4u;
        const size_t target_l2 = (l2_bytes * 82u) / 100u;
        uint32_t tile = static_cast<uint32_t>(target_l2 / (env_ws_bytes > 0u ? env_ws_bytes : 1u));
        // Clean power-of-two snaps near common RL batch sizes so B fits in minimal tiles while staying L2-hot
        if (tile >= 13500u && tile < 16384u)      tile = 16384u;
        else if (tile >= 6800u && tile < 8192u)   tile = 8192u;
        else if (tile >= 3400u && tile < 4096u)   tile = 4096u;
        else                                      tile = (tile / 512u) * 512u;
        const uint32_t min_sat = std::max(2048u, ((mp * 64u + 255u) / 256u) * 256u);
        // High-bandwidth HBM datacenter GPUs (H100/B100/B200/B300) prefer wider tiles for peak HBM saturation
        const bool is_hbm_dc = (std::strcmp(p.backend, "cuda") == 0) && ((p.cc_major * 10 + p.cc_minor) >= 90) && (mp >= 100u);
        if (is_hbm_dc) {
            return std::max(tun.phys_tile_envs, std::min(tile, 65536u));
        }
        return std::clamp(tile, min_sat, 65536u);
    }
    return tun.phys_tile_envs;
}

class GpuBackend {
public:
    virtual ~GpuBackend() = default;
    virtual const char* backend_name() const = 0;
    virtual bool init_device(int requested_device, std::string& out_device_name, std::string& out_err) = 0;
    virtual bool create_stream(void*& out_stream) = 0;
    virtual void destroy_stream(void* stream) = 0;
    virtual bool sync_stream(void* stream) = 0;
    virtual bool flush_stream_nonblocking(void* /*stream*/) { return true; }
    virtual bool load_module(const char* path, void*& out_mod) = 0;
    virtual bool load_module_data(const void* /*image*/, size_t /*bytes*/, void*& /*out_mod*/) { return false; }
    virtual void unload_module(void* mod) = 0;
    virtual bool get_function(void* mod, const char* name, void*& out_fn) = 0;
    virtual bool malloc_dev(void*& ptr, size_t bytes) = 0;
    virtual void free_dev(void* ptr) = 0;
    virtual bool malloc_pinned(void*& ptr, size_t bytes) = 0;
    virtual void free_pinned(void* ptr) = 0;
    virtual bool memset_async(void* dst, int val, size_t bytes, void* stream) = 0;
    virtual bool memcpy_h2d(void* dst, const void* src, size_t bytes) = 0;
    virtual bool memcpy_d2h(void* dst, const void* src, size_t bytes) = 0;
    virtual bool memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) = 0;
    virtual bool memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) = 0;
    virtual bool memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) = 0;
    virtual bool launch(
        void* fn,
        uint32_t gx, uint32_t gy, uint32_t gz,
        uint32_t bx, uint32_t by, uint32_t bz,
        uint32_t smem_bytes, void* stream, void** args) = 0;
    virtual bool get_mem_info(size_t& free_bytes, size_t& total_bytes) = 0;

    // Hardware GPU events (for exact kernel-level roofline profiling & DAG fork-join)
    virtual bool has_events() const = 0;
    virtual bool event_create(void*& out_ev) = 0;
    virtual void event_destroy(void* ev) = 0;
    virtual bool event_record(void* ev, void* stream) = 0;
    virtual bool event_sync(void* ev) = 0;
    virtual bool event_elapsed_ms(float& out_ms, void* start_ev, void* end_ev) = 0;
    virtual bool stream_wait_event(void* /*stream*/, void* /*ev*/) { return false; }

    // GPU Graph capture/replay (eliminates per-kernel host launch overhead)
    virtual bool has_graphs() const = 0;
    virtual bool stream_begin_capture(void* stream) = 0;
    virtual bool stream_end_capture(void* stream, void*& out_graph) = 0;
    virtual bool graph_instantiate(void*& out_exec, void* graph) = 0;
    virtual bool graph_launch(void* exec, void* stream) = 0;
    virtual void graph_destroy(void* graph) = 0;
    virtual void graph_exec_destroy(void* exec) = 0;

    // Optional Vendor Tensor/Matrix-Core BLAS (cuBLAS/cuBLASLt on CUDA, Linux hipBLASLt/rocBLAS on AMD, MPS on Metal)
    // dtype: 0=FP32, 1=FP16, 2=BF16 | compute: 0=FP32, 1=TF32
    // epilogue (blas_gemm_lt): 0=DEFAULT, 1=BIAS, 2=BGRADB, 3=BGRADA (bias_ptr is FP32)
    virtual bool has_blas() const { return false; }
    virtual bool has_blas_lt() const { return false; }
    virtual bool has_fp8_tc() const { return false; }
    virtual int  compute_cap_major() const { return 0; }
    virtual size_t l2_cache_bytes() const { return 0; }
    // Optional explicit L2 cache persistence window (CUDA sm_80+ cuStreamSetAttribute; clean no-op on ROCm/Metal)
    virtual bool set_l2_persistence_window(void* /*stream*/, void* /*ptr*/, size_t /*bytes*/, float /*hit_ratio*/) {
        return false;
    }
    virtual const char* blas_name() const { return "custom"; }
    virtual bool blas_set_stream(void* /*stream*/) { return false; }
    virtual bool blas_gemm_ex(
        bool /*transA*/, bool /*transB*/, int /*m*/, int /*n*/, int /*k*/,
        float /*alpha*/, const void* /*A*/, int /*dtypeA*/, int /*lda*/,
        const void* /*B*/, int /*dtypeB*/, int /*ldb*/,
        float /*beta*/, void* /*C*/, int /*dtypeC*/, int /*ldc*/,
        int /*compute_mode*/) { return false; }
    virtual bool blas_gemm_lt(
        bool /*transA*/, bool /*transB*/, int /*m*/, int /*n*/, int /*k*/,
        float /*alpha*/, const void* /*A*/, int /*dtypeA*/, int /*lda*/,
        const void* /*B*/, int /*dtypeB*/, int /*ldb*/,
        float /*beta*/, void* /*C*/, int /*dtypeC*/, int /*ldc*/,
        const void* /*bias_ptr*/, int /*epilogue*/, int /*compute_mode*/) { return false; }
    // Scaled FP8 cuBLASLt GEMM (Ada/Hopper/Blackwell TN layout):
    // dtypeA/B: 3=E4M3 (CUDA_R_8F_E4M3=28), 4=E5M2 (CUDA_R_8F_E5M2=29); dtypeC: 0=FP32, 1=FP16, 2=BF16.
    // scaleA_dev / scaleB_dev: device FP32 dequant scales (1 / quant_scale).
    virtual bool blas_gemm_lt_fp8(
        bool /*transA*/, bool /*transB*/, int /*m*/, int /*n*/, int /*k*/,
        float /*alpha*/, const void* /*A*/, int /*dtypeA*/, int /*lda*/, const float* /*scaleA_dev*/,
        const void* /*B*/, int /*dtypeB*/, int /*ldb*/, const float* /*scaleB_dev*/,
        float /*beta*/, void* /*C*/, int /*dtypeC*/, int /*ldc*/,
        const void* /*bias_ptr*/, int /*epilogue*/) { return false; }

    // Full hardware capability & auto-tuning profile
    virtual GpuDeviceProfile device_profile() const {
        GpuDeviceProfile p{};
        copy_str_field(p.backend, sizeof(p.backend), backend_name());
        copy_str_field(p.blas_name, sizeof(p.blas_name), blas_name());
        p.cc_major = compute_cap_major();
        p.wave_size = 32;
        p.num_multiprocessors = 16;
        p.has_vendor_blas = has_blas() ? 1 : 0;
        finalize_autotune_profile(p);
        return p;
    }
};

class HipBackend final : public GpuBackend {
    DynLibHandle dll_ = nullptr;
#ifndef _WIN32
    // Strictly Linux-only dynamic hipBLASLt + rocBLAS (NEVER compiled or loaded on Windows!)
    DynLibHandle hipblaslt_dll_ = nullptr;
    void* hipblaslt_handle_ = nullptr;
    void* hipblaslt_workspace_ = nullptr;
    size_t hipblaslt_workspace_bytes_ = 0;
    void* blas_stream_ = nullptr;
    int (*p_hblt_create)(void**) = nullptr;
    int (*p_hblt_destroy)(void*) = nullptr;
    int (*p_hblt_desc_create)(void**, int, int) = nullptr;
    int (*p_hblt_desc_destroy)(void*) = nullptr;
    int (*p_hblt_desc_set_attr)(void*, int, const void*, size_t) = nullptr;
    int (*p_hblt_layout_create)(void**, int, uint64_t, uint64_t, int64_t) = nullptr;
    int (*p_hblt_layout_destroy)(void*) = nullptr;
    int (*p_hblt_pref_create)(void**) = nullptr;
    int (*p_hblt_pref_destroy)(void*) = nullptr;
    int (*p_hblt_pref_set_attr)(void*, int, const void*, size_t) = nullptr;
    int (*p_hblt_get_heur)(void*, void*, void*, void*, void*, void*, void*, int, void*, int*) = nullptr;
    int (*p_hblt_matmul)(void*, void*, const void*, const void*, void*, const void*, void*,
                         const void*, const void*, void*, void*, void*, const void*,
                         void*, size_t, void*) = nullptr;

    struct HipBlasLtCacheKey {
        int m, n, k, lda, ldb, ldc, dtA, dtB, dtC, epi, opA, opB;
        bool operator==(const HipBlasLtCacheKey& o) const {
            return m == o.m && n == o.n && k == o.k && lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
                   dtA == o.dtA && dtB == o.dtB && dtC == o.dtC && epi == o.epi && opA == o.opA && opB == o.opB;
        }
    };
    struct HipBlasLtCacheKeyHash {
        size_t operator()(const HipBlasLtCacheKey& k) const {
            size_t h = static_cast<size_t>(k.m) * 1315423911ULL;
            h ^= static_cast<size_t>(k.n) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.k) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.lda ^ (k.ldb << 11) ^ (k.ldc << 21)) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>((k.dtA << 8) | (k.dtB << 6) | (k.dtC << 4) | (k.epi << 2) | (k.opA << 1) | k.opB);
            return h;
        }
    };
    struct HipBlasLtAlgoRaw { uint8_t bytes[64]; };
    struct HipBlasLtCacheEntry {
        void* op_desc = nullptr;
        void* ad = nullptr;
        void* bd = nullptr;
        void* cd = nullptr;
        HipBlasLtAlgoRaw algo{};
    };
    std::unordered_map<HipBlasLtCacheKey, HipBlasLtCacheEntry, HipBlasLtCacheKeyHash> hipblaslt_algo_cache_;

    DynLibHandle rocblas_dll_ = nullptr;
    void* rocblas_handle_ = nullptr;
    int (*p_rb_create)(void**) = nullptr;
    int (*p_rb_destroy)(void*) = nullptr;
    int (*p_rb_set_stream)(void*, void*) = nullptr;
    int (*p_rb_gemm_ex)(
        void*, int, int, int, int, int,
        const void*, const void*, int, int,
        const void*, int, int,
        const void*, const void*, int, int,
        void*, int, int,
        int, int, int32_t, uint32_t) = nullptr;
#endif
    GpuDeviceProfile prof_{};
    size_t l2_cache_bytes_ = 0;
    std::string blas_name_ = "RDNA-fdot2";

    using err_t = int;
    err_t (*p_init)(unsigned) = nullptr;
    err_t (*p_get_dev_cnt)(int*) = nullptr;
    err_t (*p_set_dev)(int) = nullptr;
    err_t (*p_get_props)(void*, int) = nullptr;
    err_t (*p_get_attr)(int*, int, int) = nullptr;
    err_t (*p_runtime_get_ver)(int*) = nullptr;
    err_t (*p_stream_create)(void**) = nullptr;
    err_t (*p_stream_create_flags)(void**, unsigned) = nullptr;
    err_t (*p_stream_destroy)(void*) = nullptr;
    bool   prefer_igpu_ = false;
    err_t (*p_stream_sync)(void*) = nullptr;
    err_t (*p_mod_load)(void**, const char*) = nullptr;
    err_t (*p_mod_load_data)(void**, const void*) = nullptr;
    err_t (*p_mod_unload)(void*) = nullptr;
    err_t (*p_mod_get_fn)(void**, void*, const char*) = nullptr;
    err_t (*p_malloc)(void**, size_t) = nullptr;
    err_t (*p_free)(void*) = nullptr;
    err_t (*p_host_malloc)(void**, size_t, unsigned) = nullptr;
    err_t (*p_host_free)(void*) = nullptr;
    err_t (*p_memset_async)(void*, int, size_t, void*) = nullptr;
    err_t (*p_memcpy)(void*, const void*, size_t, int) = nullptr;
    err_t (*p_memcpy_async)(void*, const void*, size_t, int, void*) = nullptr;
    err_t (*p_launch)(void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*, void**, void**) = nullptr;
    err_t (*p_mem_get_info)(size_t*, size_t*) = nullptr;
    err_t (*p_event_create)(void**) = nullptr;
    err_t (*p_event_destroy)(void*) = nullptr;
    err_t (*p_event_record)(void*, void*) = nullptr;
    err_t (*p_event_query)(void*) = nullptr;
    err_t (*p_event_sync)(void*) = nullptr;
    err_t (*p_event_elapsed)(float*, void*, void*) = nullptr;
    void* wddm_sync_ev_ = nullptr;
    std::mutex wddm_sync_mu_;
    bool  wddm_nonstall_sync_ = false;
    uint32_t wddm_watchdog_ms_ = 10000u;
    err_t (*p_stream_wait_ev)(void*, void*, unsigned) = nullptr;
    err_t (*p_begin_cap)(void*, int) = nullptr;
    err_t (*p_end_cap)(void*, void**) = nullptr;
    err_t (*p_graph_inst)(void**, void*, void**, char*, size_t) = nullptr;
    err_t (*p_graph_launch)(void*, void*) = nullptr;
    err_t (*p_graph_destroy)(void*) = nullptr;
    err_t (*p_graph_exec_destroy)(void*) = nullptr;
    err_t (*p_ctx_set_limit)(int, size_t) = nullptr;
    err_t (*p_stream_set_attr)(void*, int, const void*) = nullptr;

    template <typename T>
    bool load_sym(T& fn, const char* name) {
        fn = reinterpret_cast<T>(dynlib_sym(dll_, name));
        return fn != nullptr;
    }

#ifndef _WIN32
    template <typename T>
    bool load_hblt_sym(T& fn, const char* name) {
        fn = reinterpret_cast<T>(dynlib_sym(hipblaslt_dll_, name));
        return fn != nullptr;
    }

    template <typename T>
    bool load_rb_sym(T& fn, const char* name) {
        fn = reinterpret_cast<T>(dynlib_sym(rocblas_dll_, name));
        return fn != nullptr;
    }

    void try_init_hipblaslt_linux() {
        // Strictly Linux-only dynamic hipBLASLt (NEVER touched on Windows!)
        const char* cands[] = {
            "libhipblaslt.so",
            "libhipblaslt.so.0",
            "/opt/rocm/lib/libhipblaslt.so",
        };
        for (const char* c : cands) {
            hipblaslt_dll_ = dynlib_open(c);
            if (hipblaslt_dll_) break;
        }
        if (!hipblaslt_dll_) return;
        bool bok =
            load_hblt_sym(p_hblt_create, "hipblasLtCreate") &&
            load_hblt_sym(p_hblt_destroy, "hipblasLtDestroy") &&
            load_hblt_sym(p_hblt_desc_create, "hipblasLtMatmulDescCreate") &&
            load_hblt_sym(p_hblt_desc_destroy, "hipblasLtMatmulDescDestroy") &&
            load_hblt_sym(p_hblt_desc_set_attr, "hipblasLtMatmulDescSetAttribute") &&
            load_hblt_sym(p_hblt_layout_create, "hipblasLtMatrixLayoutCreate") &&
            load_hblt_sym(p_hblt_layout_destroy, "hipblasLtMatrixLayoutDestroy") &&
            load_hblt_sym(p_hblt_pref_create, "hipblasLtMatmulPreferenceCreate") &&
            load_hblt_sym(p_hblt_pref_destroy, "hipblasLtMatmulPreferenceDestroy") &&
            load_hblt_sym(p_hblt_pref_set_attr, "hipblasLtMatmulPreferenceSetAttribute") &&
            load_hblt_sym(p_hblt_get_heur, "hipblasLtMatmulAlgoGetHeuristic") &&
            load_hblt_sym(p_hblt_matmul, "hipblasLtMatmul");
        if (!bok || p_hblt_create(&hipblaslt_handle_) != 0 || !hipblaslt_handle_) {
            dynlib_close(hipblaslt_dll_);
            hipblaslt_dll_ = nullptr;
            hipblaslt_handle_ = nullptr;
        }
    }

    void try_init_rocblas_linux() {
        // Strictly Linux-only dynamic rocBLAS (never touched on Windows so amdhip64_7.dll is impossible!)
        const char* cands[] = {
            "librocblas.so",
            "librocblas.so.4",
            "/opt/rocm/lib/librocblas.so",
        };
        for (const char* c : cands) {
            rocblas_dll_ = dynlib_open(c);
            if (rocblas_dll_) break;
        }
        if (!rocblas_dll_) return;
        bool bok =
            load_rb_sym(p_rb_create, "rocblas_create_handle") &&
            load_rb_sym(p_rb_destroy, "rocblas_destroy_handle") &&
            load_rb_sym(p_rb_set_stream, "rocblas_set_stream") &&
            load_rb_sym(p_rb_gemm_ex, "rocblas_gemm_ex");
        if (!bok || p_rb_create(&rocblas_handle_) != 0 || !rocblas_handle_) {
            dynlib_close(rocblas_dll_);
            rocblas_dll_ = nullptr;
            rocblas_handle_ = nullptr;
        }
    }
#endif

public:
    ~HipBackend() override {
        if (wddm_sync_ev_ && p_event_destroy) {
            p_event_destroy(wddm_sync_ev_);
            wddm_sync_ev_ = nullptr;
        }
#ifndef _WIN32
        for (auto& kv : hipblaslt_algo_cache_) {
            if (kv.second.cd && p_hblt_layout_destroy) p_hblt_layout_destroy(kv.second.cd);
            if (kv.second.bd && p_hblt_layout_destroy) p_hblt_layout_destroy(kv.second.bd);
            if (kv.second.ad && p_hblt_layout_destroy) p_hblt_layout_destroy(kv.second.ad);
            if (kv.second.op_desc && p_hblt_desc_destroy) p_hblt_desc_destroy(kv.second.op_desc);
        }
        hipblaslt_algo_cache_.clear();
        if (hipblaslt_workspace_ && p_free) p_free(hipblaslt_workspace_);
        if (hipblaslt_handle_ && p_hblt_destroy) p_hblt_destroy(hipblaslt_handle_);
        if (hipblaslt_dll_) dynlib_close(hipblaslt_dll_);
        if (rocblas_handle_ && p_rb_destroy) p_rb_destroy(rocblas_handle_);
        if (rocblas_dll_) dynlib_close(rocblas_dll_);
        if (dll_) dynlib_close(dll_);
#endif
    }
    const char* backend_name() const override { return "rocm"; }
    const char* blas_name() const override { return blas_name_.c_str(); }
    size_t l2_cache_bytes() const override { return l2_cache_bytes_; }
    GpuDeviceProfile device_profile() const override { return prof_; }

    void set_prefer_igpu(bool v) { prefer_igpu_ = v; }

    bool load_library(std::string& err) {
#ifdef _WIN32
        const char* cands[] = { "C:\\Windows\\System32\\amdhip64_6.dll", "amdhip64_6.dll" };
#else
        const char* cands[] = { "libamdhip64.so", "libamdhip64.so.6", "/opt/rocm/lib/libamdhip64.so" };
#endif
        for (const char* c : cands) {
            dll_ = dynlib_open(c);
            if (dll_) break;
        }
        if (!dll_) { err = "Failed to load AMD HIP 6.x runtime library"; return false; }
        load_sym(p_get_props, "hipGetDevicePropertiesR0600") || load_sym(p_get_props, "hipGetDeviceProperties");
        bool ok =
            load_sym(p_init, "hipInit") &&
            load_sym(p_get_dev_cnt, "hipGetDeviceCount") &&
            load_sym(p_set_dev, "hipSetDevice") &&
            (p_get_props != nullptr) &&
            load_sym(p_stream_create, "hipStreamCreate") &&
            load_sym(p_stream_destroy, "hipStreamDestroy") &&
            load_sym(p_stream_sync, "hipStreamSynchronize") &&
            load_sym(p_mod_load, "hipModuleLoad") &&
            load_sym(p_mod_unload, "hipModuleUnload") &&
            load_sym(p_mod_get_fn, "hipModuleGetFunction") &&
            load_sym(p_malloc, "hipMalloc") &&
            load_sym(p_free, "hipFree") &&
            load_sym(p_host_malloc, "hipHostMalloc") &&
            load_sym(p_host_free, "hipHostFree") &&
            load_sym(p_memset_async, "hipMemsetAsync") &&
            load_sym(p_memcpy, "hipMemcpy") &&
            load_sym(p_memcpy_async, "hipMemcpyAsync") &&
            load_sym(p_launch, "hipModuleLaunchKernel");
        load_sym(p_mod_load_data, "hipModuleLoadData");
        load_sym(p_stream_create_flags, "hipStreamCreateWithFlags");
        load_sym(p_get_attr, "hipDeviceGetAttribute");
        load_sym(p_runtime_get_ver, "hipRuntimeGetVersion");
        load_sym(p_mem_get_info, "hipMemGetInfo");
        load_sym(p_event_create, "hipEventCreate");
        load_sym(p_event_destroy, "hipEventDestroy");
        load_sym(p_event_record, "hipEventRecord");
        load_sym(p_event_query, "hipEventQuery");
        load_sym(p_event_sync, "hipEventSynchronize");
        load_sym(p_event_elapsed, "hipEventElapsedTime");
        load_sym(p_stream_wait_ev, "hipStreamWaitEvent");
        load_sym(p_begin_cap, "hipStreamBeginCapture");
        load_sym(p_end_cap, "hipStreamEndCapture");
        load_sym(p_graph_inst, "hipGraphInstantiate");
        load_sym(p_graph_launch, "hipGraphLaunch");
        load_sym(p_graph_destroy, "hipGraphDestroy");
        load_sym(p_graph_exec_destroy, "hipGraphExecDestroy");
        if (!ok) { err = "Missing required HIP runtime symbols"; return false; }
        return true;
    }

    bool init_device(int requested_device, std::string& out_device_name, std::string& out_err) override {
        if (!dll_ && !load_library(out_err)) return false;
        if (p_init(0) != 0) { out_err = "hipInit(0) failed"; return false; }
        int cnt = 0;
        if (p_get_dev_cnt(&cnt) != 0 || cnt <= 0) { out_err = "No AMD HIP devices found"; return false; }

        int hip_rt_ver = 0;
        if (p_runtime_get_ver) p_runtime_get_ver(&hip_rt_ver);
        const int hip_major = (hip_rt_ver > 0) ? (hip_rt_ver / 10000000) : 6;
        const bool safe_rocm6_attrs = (p_get_attr != nullptr) && (hip_major < 7);

        int chosen = requested_device;
        std::vector<char> prop_buf(4096, 0);
        if (chosen < 0 || chosen >= cnt) {
            chosen = 0;
            int best_score = -1;
            for (int i = 0; i < cnt; ++i) {
                std::memset(prop_buf.data(), 0, prop_buf.size());
                int score = 0;
                int mp = 0, integ = 0;
                if (safe_rocm6_attrs) {
                    if (p_get_attr(&mp, 63, i) == 0 && mp > 0 && mp <= 512) score += mp * 10;
                    if (p_get_attr(&integ, 16, i) == 0) {
                        if (prefer_igpu_) score += (integ != 0) ? 5000 : -1000;
                        else              score += (integ == 0) ? 1000 : 0;
                    }
                }
                if (p_get_props(prop_buf.data(), i) == 0) {
                    const char* nm = prop_buf.data();
                    if (prefer_igpu_) {
                        if (std::strstr(nm, "680M") || std::strstr(nm, "780M") || std::strstr(nm, "890M") ||
                            std::strstr(nm, "8060S") || std::strstr(nm, "Radeon Graphics")) score += 4000;
                    } else {
                        if (std::strstr(nm, "MI3") || std::strstr(nm, "MI2")) score += 5000;
                        else if (std::strstr(nm, "9070") || std::strstr(nm, "7900") || std::strstr(nm, "6800") || std::strstr(nm, "RX ")) score += 2000;
                    }
                }
                if (score > best_score) { best_score = score; chosen = i; }
            }
        }
        if (p_set_dev(chosen) != 0) { out_err = "hipSetDevice failed"; return false; }
        std::memset(prop_buf.data(), 0, prop_buf.size());
        if (p_get_props(prop_buf.data(), chosen) == 0) out_device_name = prop_buf.data();
        else out_device_name = "AMD HIP GPU";

        // Populate exact hardware profile (ABI-safe hipDeviceGetAttribute + gcnArchName scan)
        std::memset(&prof_, 0, sizeof(prof_));
        copy_str_field(prof_.backend, sizeof(prof_.backend), "rocm");
        copy_str_field(prof_.device_name, sizeof(prof_.device_name), out_device_name.c_str());

        // Scan prop_buf[256..2048] for "gfx..." (covers both legacy offset 396 and R0600 offset 1160!)
        std::string gcn_arch = "gfx1032";
        for (size_t off = 256; off + 6 < 2048; ++off) {
            if (prop_buf[off] == 'g' && prop_buf[off + 1] == 'f' && prop_buf[off + 2] == 'x' &&
                prop_buf[off + 3] >= '0' && prop_buf[off + 3] <= '9') {
                std::string s;
                for (size_t k = off; k < off + 32 && prop_buf[k] != '\0' && prop_buf[k] != ':'; ++k) {
                    s.push_back(prop_buf[k]);
                }
                if (s.size() >= 6) { gcn_arch = s; break; }
            }
        }
        copy_str_field(prof_.arch_name, sizeof(prof_.arch_name), gcn_arch.c_str());

        const bool is_rdna = (gcn_arch.rfind("gfx10", 0) == 0 || gcn_arch.rfind("gfx11", 0) == 0 || gcn_arch.rfind("gfx12", 0) == 0);
        const bool is_cdna = (gcn_arch.rfind("gfx908", 0) == 0 || gcn_arch.rfind("gfx90a", 0) == 0 || gcn_arch.rfind("gfx94", 0) == 0 || gcn_arch.rfind("gfx95", 0) == 0);
        prof_.wave_size = is_rdna ? 32 : 64;
        prof_.num_multiprocessors = is_cdna ? 104 : 32;
        prof_.shared_mem_per_blk = 65536;
        if (safe_rocm6_attrs) {
            int v = 0;
            // On RDNA2/3/4 (gfx10/11/12), hipDeviceAttributeMultiprocessorCount (63) returns WGP count
            // (e.g. 16 on RX 6800S, 6 on 680M); normalize to physical CU count (2 CUs/WGP) for accurate tuning!
            if (p_get_attr(&v, 63, chosen) == 0 && v > 0 && v <= 512) {
                prof_.num_multiprocessors = (is_rdna && v <= 64) ? (v * 2) : v;
            }
            if (p_get_attr(&v, 87, chosen) == 0 && (v == 32 || v == 64)) prof_.wave_size = v; // hipDeviceAttributeWarpSize
            if (p_get_attr(&v, 74, chosen) == 0 && v >= 16384 && v <= 524288) prof_.shared_mem_per_blk = v; // hipDeviceAttributeMaxSharedMemoryPerBlock
            if (p_get_attr(&v, 5, chosen) == 0 && v > 100000 && v < 10000000) prof_.clock_khz = v; // hipDeviceAttributeClockRate
            if (p_get_attr(&v, 16, chosen) == 0 && (v == 0 || v == 1)) prof_.unified_memory = v; // hipDeviceAttributeIntegrated
            if (p_get_attr(&v, 23, chosen) == 0 && v > 0 && v <= 20) prof_.cc_major = v;
            if (p_get_attr(&v, 61, chosen) == 0 && v >= 0 && v <= 20) prof_.cc_minor = v;
            int l2 = 0;
            if (p_get_attr(&l2, 19, chosen) == 0 && l2 > 0) l2_cache_bytes_ = static_cast<size_t>(l2);
        }
        size_t fb = 0, tb = 0;
        if (get_mem_info(fb, tb)) prof_.total_vram_bytes = static_cast<uint64_t>(tb);

        prof_.has_fp16_tc = (is_rdna || is_cdna) ? 1 : 0;
        prof_.has_bf16_tc = (gcn_arch.rfind("gfx90a", 0) == 0 || gcn_arch.rfind("gfx94", 0) == 0 || gcn_arch.rfind("gfx95", 0) == 0) ? 1 : 0;

#ifndef _WIN32
        if (is_cdna || gcn_arch.rfind("gfx11", 0) == 0 || gcn_arch.rfind("gfx12", 0) == 0) {
            try_init_hipblaslt_linux();
            try_init_rocblas_linux();
        }
        if (hipblaslt_handle_ != nullptr) {
            prof_.has_vendor_blas = 1;
            blas_name_ = prof_.has_bf16_tc ? "hipBLASLt-BF16-MFMA" : "hipBLASLt-FP16";
        } else if (rocblas_handle_ != nullptr) {
            prof_.has_vendor_blas = 1;
            blas_name_ = prof_.has_bf16_tc ? "rocBLAS-BF16-MFMA" : "rocBLAS-FP16";
        } else
#endif
        {
            prof_.has_vendor_blas = 0;
            if (gcn_arch.rfind("gfx11", 0) == 0 || gcn_arch.rfind("gfx12", 0) == 0) blas_name_ = "RDNA3-fdot2-FP16";
            else if (is_rdna) blas_name_ = "RDNA2-fdot2-FP16";
            else blas_name_ = "ROCm-FP32";
        }
        copy_str_field(prof_.blas_name, sizeof(prof_.blas_name), blas_name_.c_str());
        finalize_autotune_profile(prof_, l2_cache_bytes_);
#ifdef _WIN32
        // Windows AMD WDDM safety guardrails:
        // 1. Warn if DirectML is already loaded in the same process on primary dGPU (amdkmdag.sys TDR risk).
        if (chosen == 0 && !hs_env_flag_on("CHRONO_ALLOW_MIXED_DML")) {
            if (GetModuleHandleA("DirectML.dll") != nullptr ||
                GetModuleHandleA("onnxruntime_providers_dml.dll") != nullptr) {
                std::fprintf(stderr,
                    "[Chrono WDDM Guard] WARNING: DirectML is already loaded in this process while "
                    "initializing ROCm HIP on device_id=0 (%s). Mixing DirectML and HIP on the same "
                    "AMD adapter can trigger amdkmdag.sys TDR resets; isolate onto device_id=1 (iGPU) "
                    "or separate processes.\n",
                    out_device_name.c_str());
            }
        }
        // 2. Enable WDDM non-stalling event-poll sync (hipEventQuery + SwitchToThread + watchdog)
        //    unless caller explicitly opted into blocking hipStreamSynchronize.
        wddm_nonstall_sync_ = !hs_env_flag_on("CHRONO_WDDM_BLOCKING_SYNC") &&
                              (p_event_create != nullptr) && (p_event_record != nullptr) && (p_event_query != nullptr);
        if (wddm_nonstall_sync_) {
            char wbuf[32] = {};
            if (GetEnvironmentVariableA("CHRONO_WDDM_WATCHDOG_MS", wbuf, static_cast<DWORD>(sizeof(wbuf))) > 0) {
                int v = std::atoi(wbuf);
                if (v >= 500 && v <= 600000) wddm_watchdog_ms_ = static_cast<uint32_t>(v);
            }
            if (p_event_create(&wddm_sync_ev_) != 0) {
                wddm_sync_ev_ = nullptr;
                wddm_nonstall_sync_ = false;
            }
        }
#endif
        return true;
    }

    bool create_stream(void*& s) override {
        if (p_stream_create_flags && p_stream_create_flags(&s, 1u /*hipStreamNonBlocking*/) == 0) return true;
        return p_stream_create(&s) == 0;
    }
    void destroy_stream(void* s) override { if (s) p_stream_destroy(s); }
    bool sync_stream(void* s) override {
#ifdef _WIN32
        if (wddm_nonstall_sync_ && wddm_sync_ev_ && p_event_record && p_event_query) {
            std::unique_lock<std::mutex> lk(wddm_sync_mu_, std::try_to_lock);
            void* ev = nullptr;
            bool owns_temp_ev = false;
            if (lk.owns_lock()) {
                ev = wddm_sync_ev_;
            } else if (p_event_create && p_event_destroy && p_event_create(&ev) == 0 && ev != nullptr) {
                owns_temp_ev = true;
            }
            if (ev != nullptr) {
                struct TempEvGuard {
                    err_t (*destroy_fn)(void*);
                    void* handle;
                    bool active;
                    ~TempEvGuard() { if (active && destroy_fn && handle) destroy_fn(handle); }
                } guard{p_event_destroy, ev, owns_temp_ev};
                if (p_event_record(ev, s) == 0) {
                    const auto t0 = std::chrono::steady_clock::now();
                    const int64_t watchdog_us = static_cast<int64_t>(wddm_watchdog_ms_) * 1000LL;
                    const bool is_dgpu = (prof_.unified_memory == 0);
                    for (;;) {
                        const err_t q = p_event_query(ev);
                        if (q == 0) return true; // hipSuccess
                        if (q != 600 /*hipErrorNotReady*/) {
                            return p_stream_sync(s) == 0;
                        }
                        const int64_t elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t0).count();
                        if (elapsed_us > watchdog_us) {
                            std::fprintf(stderr,
                                "[Chrono WDDM Guard] sync_stream watchdog exceeded %u ms; aborting wait to avoid TDR hang.\n",
                                wddm_watchdog_ms_);
                            return false;
                        }
                        // Two-stage WDDM low-jitter poll:
                        //  - dGPU < 6 ms: tight _mm_pause() spin avoids 0.3-0.7 ms Windows SwitchToThread() oversleep
                        //  - iGPU (0 ms) or dGPU 6..250 ms: SwitchToThread() avoids 15.625 ms Sleep() timer quantum
                        //  - > 250 ms: Sleep(1) keeps CPU cool during long kernels
                        if (is_dgpu && elapsed_us < 6000LL) {
#if defined(__x86_64__) || defined(_M_X64)
                            _mm_pause();
#endif
                        } else if (elapsed_us < 250000LL) {
                            SwitchToThread();
                        } else {
                            Sleep(1);
                        }
                    }
                }
            }
        }
#endif
        return p_stream_sync(s) == 0;
    }
    bool flush_stream_nonblocking(void* s) override {
#ifdef _WIN32
        if (wddm_sync_ev_ && p_event_record && p_event_query) {
            std::unique_lock<std::mutex> lk(wddm_sync_mu_, std::try_to_lock);
            if (lk.owns_lock() && p_event_record(wddm_sync_ev_, s) == 0) {
                (void)p_event_query(wddm_sync_ev_);
                return true;
            }
        }
#endif
        (void)s;
        return true;
    }
    bool load_module(const char* path, void*& m) override { return p_mod_load(&m, path) == 0; }
    bool load_module_data(const void* img, size_t /*bytes*/, void*& m) override {
        return (p_mod_load_data != nullptr) && (img != nullptr) && (p_mod_load_data(&m, img) == 0);
    }
    void unload_module(void* m) override { if (m) p_mod_unload(m); }
    bool get_function(void* m, const char* name, void*& fn) override { return p_mod_get_fn(&fn, m, name) == 0; }
    bool malloc_dev(void*& p, size_t n) override { return p_malloc(&p, n) == 0; }
    void free_dev(void* p) override { if (p) p_free(p); }
    bool malloc_pinned(void*& p, size_t n) override { return p_host_malloc(&p, n, 0) == 0; }
    void free_pinned(void* p) override { if (p) p_host_free(p); }
    bool memset_async(void* d, int v, size_t n, void* s) override { return p_memset_async(d, v, n, s) == 0; }
    bool memcpy_h2d(void* d, const void* s, size_t n) override { return p_memcpy(d, s, n, 1) == 0; }
    bool memcpy_d2h(void* d, const void* s, size_t n) override { return p_memcpy(d, s, n, 2) == 0; }
    bool memcpy_h2d_async(void* d, const void* s, size_t n, void* st) override { return p_memcpy_async(d, s, n, 1, st) == 0; }
    bool memcpy_d2h_async(void* d, const void* s, size_t n, void* st) override { return p_memcpy_async(d, s, n, 2, st) == 0; }
    bool memcpy_d2d_async(void* d, const void* s, size_t n, void* st) override { return p_memcpy_async(d, s, n, 3, st) == 0; }
    bool launch(void* fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz,
                uint32_t smem, void* s, void** args) override {
        err_t r = p_launch(fn, gx, gy, gz, bx, by, bz, smem, s, args, nullptr);
        if (r != 0) {
            std::fprintf(stderr, "[HipBackend] hipModuleLaunchKernel failed: hipError=%d (grid=%u,%u,%u blk=%u,%u,%u smem=%u)\n",
                         r, gx, gy, gz, bx, by, bz, smem);
            return false;
        }
        return true;
    }
    bool get_mem_info(size_t& free_bytes, size_t& total_bytes) override {
        if (!p_mem_get_info) { free_bytes = 0; total_bytes = 0; return false; }
        return p_mem_get_info(&free_bytes, &total_bytes) == 0;
    }
    bool has_events() const override {
        return p_event_create && p_event_destroy && p_event_record && p_event_sync && p_event_elapsed;
    }
    bool event_create(void*& out_ev) override { return p_event_create && p_event_create(&out_ev) == 0; }
    void event_destroy(void* ev) override { if (ev && p_event_destroy) p_event_destroy(ev); }
    bool event_record(void* ev, void* s) override { return p_event_record && p_event_record(ev, s) == 0; }
    bool event_sync(void* ev) override { return p_event_sync && p_event_sync(ev) == 0; }
    bool event_elapsed_ms(float& out_ms, void* s_ev, void* e_ev) override {
        if (!p_event_elapsed) { out_ms = 0.0f; return false; }
        return p_event_elapsed(&out_ms, s_ev, e_ev) == 0;
    }
    bool stream_wait_event(void* s, void* ev) override {
        return p_stream_wait_ev && p_stream_wait_ev(s, ev, 0u) == 0;
    }
    bool has_graphs() const override {
        return p_begin_cap && p_end_cap && p_graph_inst && p_graph_launch && p_graph_destroy && p_graph_exec_destroy;
    }
    bool stream_begin_capture(void* s) override { return p_begin_cap && p_begin_cap(s, 2) == 0; }
    bool stream_end_capture(void* s, void*& out_graph) override { return p_end_cap && p_end_cap(s, &out_graph) == 0; }
    bool graph_instantiate(void*& out_exec, void* graph) override {
        return p_graph_inst && p_graph_inst(&out_exec, graph, nullptr, nullptr, 0) == 0;
    }
    bool graph_launch(void* exec, void* s) override { return p_graph_launch && p_graph_launch(exec, s) == 0; }
    void graph_destroy(void* graph) override { if (graph && p_graph_destroy) p_graph_destroy(graph); }
    void graph_exec_destroy(void* exec) override { if (exec && p_graph_exec_destroy) p_graph_exec_destroy(exec); }

#ifndef _WIN32
    bool has_blas() const override {
        return (hipblaslt_handle_ != nullptr && p_hblt_matmul != nullptr) ||
               (rocblas_handle_ != nullptr && p_rb_gemm_ex != nullptr);
    }
    bool has_blas_lt() const override {
        return hipblaslt_handle_ != nullptr && p_hblt_matmul != nullptr;
    }
    bool blas_set_stream(void* s) override {
        blas_stream_ = s;
        bool ok = (hipblaslt_handle_ != nullptr);
        if (rocblas_handle_ && p_rb_set_stream) {
            ok = (p_rb_set_stream(rocblas_handle_, s) == 0) || ok;
        }
        return ok;
    }
    bool blas_gemm_lt(
        bool transA, bool transB, int m, int n, int k,
        float alpha, const void* A, int dtypeA, int lda,
        const void* B, int dtypeB, int ldb,
        float beta, void* C, int dtypeC, int ldc,
        const void* bias_ptr, int epilogue, int /*compute_mode*/) override
    {
        if (!hipblaslt_handle_ || !p_hblt_matmul || !p_hblt_get_heur) return false;
        if (epilogue != 0 && epilogue != 1) return false;
        if (epilogue == 1 && bias_ptr == nullptr) return false;
        if (!hipblaslt_workspace_ && hipblaslt_workspace_bytes_ == 0) {
            constexpr size_t kWs = 32ULL * 1024ULL * 1024ULL;
            if (malloc_dev(hipblaslt_workspace_, kWs)) {
                hipblaslt_workspace_bytes_ = kWs;
            } else if (malloc_dev(hipblaslt_workspace_, 4ULL * 1024ULL * 1024ULL)) {
                hipblaslt_workspace_bytes_ = 4ULL * 1024ULL * 1024ULL;
            }
        }
        // ROCm 6.x hipDataType: HIP_R_32F=0, HIP_R_16F=2, HIP_R_16BF=14
        auto map_dt = [](int d) -> int {
            if (d == 1) return 2;
            if (d == 2) return 14;
            return 0;
        };
        const int opA = transA ? 112 : 111; // HIPBLAS_OP_T=112, HIPBLAS_OP_N=111
        const int opB = transB ? 112 : 111;
        const int dtA = map_dt(dtypeA), dtB = map_dt(dtypeB), dtC = map_dt(dtypeC);
        const int epi_val = (epilogue == 1) ? 4 : 1; // HIPBLASLT_EPILOGUE_BIAS=4, DEFAULT=1

        HipBlasLtCacheKey key{m, n, k, lda, ldb, ldc, dtypeA, dtypeB, dtypeC, epilogue, transA ? 1 : 0, transB ? 1 : 0};
        auto it = hipblaslt_algo_cache_.find(key);
        HipBlasLtCacheEntry* ent = nullptr;
        if (it != hipblaslt_algo_cache_.end()) {
            ent = &it->second;
            if (epilogue == 1) {
                if (p_hblt_desc_set_attr(ent->op_desc, 3 /*BIAS_POINTER*/, &bias_ptr, sizeof(bias_ptr)) != 0) return false;
            }
        } else {
            HipBlasLtCacheEntry ne{};
            auto cleanup = [&]() {
                if (ne.cd) p_hblt_layout_destroy(ne.cd);
                if (ne.bd) p_hblt_layout_destroy(ne.bd);
                if (ne.ad) p_hblt_layout_destroy(ne.ad);
                if (ne.op_desc) p_hblt_desc_destroy(ne.op_desc);
            };
            // ROCm 6.2+ hipblasComputeType_t: HIPBLAS_COMPUTE_32F=2 (ROCm 5.x legacy=0); HIP_R_32F=0
            if (p_hblt_desc_create(&ne.op_desc, 2, 0) != 0 &&
                p_hblt_desc_create(&ne.op_desc, 0, 0) != 0) { cleanup(); return false; }
            if (p_hblt_desc_set_attr(ne.op_desc, 0 /*TRANSA*/, &opA, sizeof(opA)) != 0 ||
                p_hblt_desc_set_attr(ne.op_desc, 1 /*TRANSB*/, &opB, sizeof(opB)) != 0) { cleanup(); return false; }
            if (epilogue == 1) {
                if (p_hblt_desc_set_attr(ne.op_desc, 2 /*EPILOGUE*/, &epi_val, sizeof(epi_val)) != 0 ||
                    p_hblt_desc_set_attr(ne.op_desc, 3 /*BIAS_POINTER*/, &bias_ptr, sizeof(bias_ptr)) != 0) {
                    cleanup(); return false;
                }
            }
            const uint64_t rA = static_cast<uint64_t>(transA ? k : m), cA = static_cast<uint64_t>(transA ? m : k);
            const uint64_t rB = static_cast<uint64_t>(transB ? n : k), cB = static_cast<uint64_t>(transB ? k : n);
            if (p_hblt_layout_create(&ne.ad, dtA, rA, cA, static_cast<int64_t>(lda)) != 0 ||
                p_hblt_layout_create(&ne.bd, dtB, rB, cB, static_cast<int64_t>(ldb)) != 0 ||
                p_hblt_layout_create(&ne.cd, dtC, static_cast<uint64_t>(m), static_cast<uint64_t>(n), static_cast<int64_t>(ldc)) != 0) {
                cleanup(); return false;
            }
            void* pref = nullptr;
            if (p_hblt_pref_create(&pref) != 0) { cleanup(); return false; }
            p_hblt_pref_set_attr(pref, 1 /*MAX_WORKSPACE_BYTES*/, &hipblaslt_workspace_bytes_, sizeof(hipblaslt_workspace_bytes_));
            alignas(16) uint8_t heur_buf[256] = {};
            int ret_cnt = 0;
            int rc = p_hblt_get_heur(hipblaslt_handle_, ne.op_desc, ne.ad, ne.bd, ne.cd, ne.cd, pref, 1, heur_buf, &ret_cnt);
            p_hblt_pref_destroy(pref);
            if (rc != 0 || ret_cnt <= 0) { cleanup(); return false; }
            std::memcpy(ne.algo.bytes, heur_buf, sizeof(ne.algo.bytes));
            ent = &hipblaslt_algo_cache_.emplace(key, ne).first->second;
        }
        int mrc = p_hblt_matmul(
            hipblaslt_handle_, ent->op_desc, &alpha, A, ent->ad, B, ent->bd, &beta, C, ent->cd, C, ent->cd,
            ent->algo.bytes, hipblaslt_workspace_, hipblaslt_workspace_bytes_, blas_stream_);
        return mrc == 0;
    }
    bool blas_gemm_ex(
        bool transA, bool transB, int m, int n, int k,
        float alpha, const void* A, int dtypeA, int lda,
        const void* B, int dtypeB, int ldb,
        float beta, void* C, int dtypeC, int ldc,
        int compute_mode) override
    {
        if (hipblaslt_handle_ && blas_gemm_lt(transA, transB, m, n, k, alpha, A, dtypeA, lda,
                                              B, dtypeB, ldb, beta, C, dtypeC, ldc, nullptr, 0, compute_mode)) {
            return true;
        }
        if (!rocblas_handle_ || !p_rb_gemm_ex) return false;
        // rocblas_datatype: f16_r=150, f32_r=151, bf16_r=168
        auto map_dt = [](int d) -> int {
            if (d == 1) return 150;
            if (d == 2) return 168;
            return 151;
        };
        // rocblas_operation_none=111, rocblas_operation_transpose=112
        int opA = transA ? 112 : 111;
        int opB = transB ? 112 : 111;
        return p_rb_gemm_ex(
            rocblas_handle_, opA, opB, m, n, k,
            &alpha, A, map_dt(dtypeA), lda,
            B, map_dt(dtypeB), ldb,
            &beta, C, map_dt(dtypeC), ldc,
            C, map_dt(dtypeC), ldc,
            151, 0, 0, 0) == 0;
    }
#endif
};

class CudaBackend final : public GpuBackend {
    DynLibHandle dll_ = nullptr;
    DynLibHandle blas_dll_ = nullptr;
    DynLibHandle lt_dll_ = nullptr;
    void* cu_ctx_ = nullptr;
    int   cu_dev_ = -1;
    bool  using_primary_ctx_ = false;
    void* blas_handle_ = nullptr;
    void* lt_handle_ = nullptr;
    void* blas_stream_ = nullptr;
    void* lt_workspace_ = nullptr;
    size_t lt_workspace_bytes_ = 0;
    bool lt_workspace_tried_ = false;
    int cc_major_ = 0;
    int cc_minor_ = 0;
    size_t l2_cache_bytes_ = 0;
    size_t max_persist_l2_bytes_ = 0;
    size_t max_access_win_bytes_ = 0;
    size_t cur_persist_l2_bytes_ = 0;
    GpuDeviceProfile prof_{};
    std::string blas_name_ = "custom";
    using err_t = int;
    using devptr_t = uint64_t;

    struct CublasLtAlgo { uint64_t data[8]; };
    struct CublasLtHeuristicResult {
        CublasLtAlgo algo;
        size_t workspaceSize;
        int state;
        float wavesCount;
        int reserved[4];
    };
    struct CublasLtCacheKey {
        int m, n, k, lda, ldb, ldc, dtA, dtB, dtC, epi, cm, opA, opB;
        uintptr_t pA_sc, pB_sc, pBias;
        bool operator==(const CublasLtCacheKey& o) const {
            return m == o.m && n == o.n && k == o.k && lda == o.lda && ldb == o.ldb && ldc == o.ldc &&
                   dtA == o.dtA && dtB == o.dtB && dtC == o.dtC && epi == o.epi && cm == o.cm &&
                   opA == o.opA && opB == o.opB && pA_sc == o.pA_sc && pB_sc == o.pB_sc && pBias == o.pBias;
        }
    };
    struct CublasLtCacheKeyHash {
        size_t operator()(const CublasLtCacheKey& k) const {
            size_t h = static_cast<size_t>(k.m) * 1315423911ULL;
            h ^= static_cast<size_t>(k.n) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.k) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.lda ^ (k.ldb << 11) ^ (k.ldc << 21)) + 0x9e3779b9ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>((k.dtA << 12) | (k.dtB << 9) | (k.dtC << 6) | (k.epi << 3) | (k.cm << 2) | (k.opA << 1) | k.opB);
            h ^= static_cast<size_t>(k.pA_sc) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.pB_sc) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.pBias) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct CublasLtCacheEntry {
        void* op_desc = nullptr;
        void* ad = nullptr;
        void* bd = nullptr;
        void* cd = nullptr;
        CublasLtAlgo algo{};
    };
    std::unordered_map<CublasLtCacheKey, CublasLtCacheEntry, CublasLtCacheKeyHash> lt_algo_cache_;

    err_t (*p_init)(unsigned) = nullptr;
    err_t (*p_dev_cnt)(int*) = nullptr;
    err_t (*p_dev_get)(int*, int) = nullptr;
    err_t (*p_dev_name)(char*, int, int) = nullptr;
    err_t (*p_dev_get_attr)(int*, int, int) = nullptr;
    err_t (*p_dev_tot_mem)(size_t*, int) = nullptr;
    err_t (*p_ctx_create)(void**, unsigned, int) = nullptr;
    err_t (*p_ctx_destroy)(void*) = nullptr;
    err_t (*p_ctx_set_current)(void*) = nullptr;
    err_t (*p_primary_ctx_retain)(void**, int) = nullptr;
    err_t (*p_primary_ctx_release)(int) = nullptr;
    err_t (*p_stream_create)(void**, unsigned) = nullptr;
    err_t (*p_stream_destroy)(void*) = nullptr;
    err_t (*p_stream_sync)(void*) = nullptr;
    err_t (*p_mod_load)(void**, const char*) = nullptr;
    err_t (*p_mod_load_data)(void**, const void*) = nullptr;
    err_t (*p_mod_load_data_ex)(void**, const void*, unsigned, int*, void**) = nullptr;
    err_t (*p_mod_unload)(void*) = nullptr;
    err_t (*p_mod_get_fn)(void**, void*, const char*) = nullptr;
    err_t (*p_mem_alloc)(devptr_t*, size_t) = nullptr;
    err_t (*p_mem_free)(devptr_t) = nullptr;
    err_t (*p_host_alloc)(void**, size_t, unsigned) = nullptr;
    err_t (*p_host_free)(void*) = nullptr;
    err_t (*p_memset_d8_async)(devptr_t, unsigned char, size_t, void*) = nullptr;
    err_t (*p_h2d)(devptr_t, const void*, size_t) = nullptr;
    err_t (*p_d2h)(void*, devptr_t, size_t) = nullptr;
    err_t (*p_h2d_async)(devptr_t, const void*, size_t, void*) = nullptr;
    err_t (*p_d2h_async)(void*, devptr_t, size_t, void*) = nullptr;
    err_t (*p_d2d_async)(devptr_t, devptr_t, size_t, void*) = nullptr;
    err_t (*p_launch)(void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, void*, void**, void**) = nullptr;
    err_t (*p_mem_get_info)(size_t*, size_t*) = nullptr;
    err_t (*p_event_create)(void**, unsigned) = nullptr;
    err_t (*p_event_destroy)(void*) = nullptr;
    err_t (*p_event_record)(void*, void*) = nullptr;
    err_t (*p_event_sync)(void*) = nullptr;
    err_t (*p_event_elapsed)(float*, void*, void*) = nullptr;
    err_t (*p_stream_wait_ev)(void*, void*, unsigned) = nullptr;
    err_t (*p_begin_cap)(void*, int) = nullptr;
    err_t (*p_end_cap)(void*, void**) = nullptr;
    err_t (*p_graph_inst_flags)(void**, void*, uint64_t) = nullptr;
    err_t (*p_graph_inst_legacy)(void**, void*, void**, char*, size_t) = nullptr;
    err_t (*p_graph_launch)(void*, void*) = nullptr;
    err_t (*p_graph_destroy)(void*) = nullptr;
    err_t (*p_graph_exec_destroy)(void*) = nullptr;
    err_t (*p_ctx_set_limit)(int, size_t) = nullptr;
    err_t (*p_stream_set_attr)(void*, int, const void*) = nullptr;

    err_t (*p_blas_create)(void**) = nullptr;
    err_t (*p_blas_destroy)(void*) = nullptr;
    err_t (*p_blas_set_stream)(void*, void*) = nullptr;
    err_t (*p_blas_set_math)(void*, int) = nullptr;
    err_t (*p_blas_gemm_ex)(
        void*, int, int, int, int, int,
        const void*, const void*, int, int,
        const void*, int, int,
        const void*, void*, int, int,
        int, int) = nullptr;

    err_t (*p_lt_create)(void**) = nullptr;
    err_t (*p_lt_destroy)(void*) = nullptr;
    err_t (*p_lt_desc_create)(void**, int, int) = nullptr;
    err_t (*p_lt_desc_destroy)(void*) = nullptr;
    err_t (*p_lt_desc_set_attr)(void*, int, const void*, size_t) = nullptr;
    err_t (*p_lt_layout_create)(void**, int, uint64_t, uint64_t, int64_t) = nullptr;
    err_t (*p_lt_layout_destroy)(void*) = nullptr;
    err_t (*p_lt_pref_create)(void**) = nullptr;
    err_t (*p_lt_pref_destroy)(void*) = nullptr;
    err_t (*p_lt_pref_set_attr)(void*, int, const void*, size_t) = nullptr;
    err_t (*p_lt_get_heur)(void*, void*, void*, void*, void*, void*, void*, int, CublasLtHeuristicResult*, int*) = nullptr;
    err_t (*p_lt_matmul)(void*, void*, const void*, const void*, void*, const void*, void*,
                         const void*, const void*, void*, void*, void*, const CublasLtAlgo*,
                         void*, size_t, void*) = nullptr;

    template <typename T>
    bool load_sym(T& fn, const char* name) {
        fn = reinterpret_cast<T>(dynlib_sym(dll_, name));
        return fn != nullptr;
    }
    template <typename T>
    bool load_blas_sym(T& fn, const char* name) {
        fn = reinterpret_cast<T>(dynlib_sym(blas_dll_, name));
        return fn != nullptr;
    }
    template <typename T>
    bool load_lt_sym(T& fn, const char* name) {
        fn = reinterpret_cast<T>(dynlib_sym(lt_dll_, name));
        return fn != nullptr;
    }

public:
    ~CudaBackend() override {
        for (auto& kv : lt_algo_cache_) {
            if (kv.second.cd && p_lt_layout_destroy) p_lt_layout_destroy(kv.second.cd);
            if (kv.second.bd && p_lt_layout_destroy) p_lt_layout_destroy(kv.second.bd);
            if (kv.second.ad && p_lt_layout_destroy) p_lt_layout_destroy(kv.second.ad);
            if (kv.second.op_desc && p_lt_desc_destroy) p_lt_desc_destroy(kv.second.op_desc);
        }
        lt_algo_cache_.clear();
        if (lt_workspace_ && p_mem_free) p_mem_free(reinterpret_cast<devptr_t>(lt_workspace_));
        if (lt_handle_ && p_lt_destroy) p_lt_destroy(lt_handle_);
        if (blas_handle_ && p_blas_destroy) p_blas_destroy(blas_handle_);
        if (cu_ctx_) {
            if (using_primary_ctx_ && p_primary_ctx_release && cu_dev_ >= 0) p_primary_ctx_release(cu_dev_);
            else if (!using_primary_ctx_ && p_ctx_destroy) p_ctx_destroy(cu_ctx_);
        }
#ifndef _WIN32
        if (lt_dll_) dynlib_close(lt_dll_);
        if (blas_dll_) dynlib_close(blas_dll_);
        if (dll_) dynlib_close(dll_);
#endif
    }
    const char* backend_name() const override { return "cuda"; }
    GpuDeviceProfile device_profile() const override { return prof_; }

    bool load_library(std::string& err) {
#ifdef _WIN32
        const char* cands[] = { "nvcuda.dll" };
#else
        const char* cands[] = { "libcuda.so.1", "libcuda.so" };
#endif
        for (const char* c : cands) {
            dll_ = dynlib_open(c);
            if (dll_) break;
        }
        if (!dll_) { err = "Failed to load NVIDIA CUDA Driver library"; return false; }
        bool ok =
            load_sym(p_init, "cuInit") &&
            load_sym(p_dev_cnt, "cuDeviceGetCount") &&
            load_sym(p_dev_get, "cuDeviceGet") &&
            load_sym(p_dev_name, "cuDeviceGetName") &&
            (load_sym(p_ctx_create, "cuCtxCreate_v2") || load_sym(p_ctx_create, "cuCtxCreate")) &&
            (load_sym(p_ctx_destroy, "cuCtxDestroy_v2") || load_sym(p_ctx_destroy, "cuCtxDestroy")) &&
            load_sym(p_stream_create, "cuStreamCreate") &&
            (load_sym(p_stream_destroy, "cuStreamDestroy_v2") || load_sym(p_stream_destroy, "cuStreamDestroy")) &&
            load_sym(p_stream_sync, "cuStreamSynchronize") &&
            load_sym(p_mod_load, "cuModuleLoad") &&
            load_sym(p_mod_unload, "cuModuleUnload") &&
            load_sym(p_mod_get_fn, "cuModuleGetFunction") &&
            (load_sym(p_mem_alloc, "cuMemAlloc_v2") || load_sym(p_mem_alloc, "cuMemAlloc")) &&
            (load_sym(p_mem_free, "cuMemFree_v2") || load_sym(p_mem_free, "cuMemFree")) &&
            load_sym(p_host_alloc, "cuMemHostAlloc") &&
            load_sym(p_host_free, "cuMemFreeHost") &&
            load_sym(p_memset_d8_async, "cuMemsetD8Async") &&
            (load_sym(p_h2d, "cuMemcpyHtoD_v2") || load_sym(p_h2d, "cuMemcpyHtoD")) &&
            (load_sym(p_d2h, "cuMemcpyDtoH_v2") || load_sym(p_d2h, "cuMemcpyDtoH")) &&
            (load_sym(p_h2d_async, "cuMemcpyHtoDAsync_v2") || load_sym(p_h2d_async, "cuMemcpyHtoDAsync")) &&
            (load_sym(p_d2h_async, "cuMemcpyDtoHAsync_v2") || load_sym(p_d2h_async, "cuMemcpyDtoHAsync")) &&
            (load_sym(p_d2d_async, "cuMemcpyDtoDAsync_v2") || load_sym(p_d2d_async, "cuMemcpyDtoDAsync")) &&
            load_sym(p_launch, "cuLaunchKernel");
        (void)(load_sym(p_mem_get_info, "cuMemGetInfo_v2") || load_sym(p_mem_get_info, "cuMemGetInfo"));
        (void)(load_sym(p_dev_tot_mem, "cuDeviceTotalMem_v2") || load_sym(p_dev_tot_mem, "cuDeviceTotalMem"));
        load_sym(p_event_create, "cuEventCreate");
        (void)(load_sym(p_event_destroy, "cuEventDestroy_v2") || load_sym(p_event_destroy, "cuEventDestroy"));
        load_sym(p_event_record, "cuEventRecord");
        load_sym(p_event_sync, "cuEventSynchronize");
        load_sym(p_event_elapsed, "cuEventElapsedTime");
        load_sym(p_stream_wait_ev, "cuStreamWaitEvent");
        (void)(load_sym(p_begin_cap, "cuStreamBeginCapture_v2") || load_sym(p_begin_cap, "cuStreamBeginCapture"));
        load_sym(p_end_cap, "cuStreamEndCapture");
        load_sym(p_graph_inst_flags, "cuGraphInstantiateWithFlags");
        (void)(load_sym(p_graph_inst_legacy, "cuGraphInstantiate_v2") || load_sym(p_graph_inst_legacy, "cuGraphInstantiate"));
        load_sym(p_graph_launch, "cuGraphLaunch");
        load_sym(p_graph_destroy, "cuGraphDestroy");
        load_sym(p_graph_exec_destroy, "cuGraphExecDestroy");
        load_sym(p_dev_get_attr, "cuDeviceGetAttribute");
        load_sym(p_ctx_set_current, "cuCtxSetCurrent");
        load_sym(p_primary_ctx_retain, "cuDevicePrimaryCtxRetain");
        (void)(load_sym(p_primary_ctx_release, "cuDevicePrimaryCtxRelease_v2") || load_sym(p_primary_ctx_release, "cuDevicePrimaryCtxRelease"));
        load_sym(p_mod_load_data, "cuModuleLoadData");
        load_sym(p_mod_load_data_ex, "cuModuleLoadDataEx");
        load_sym(p_ctx_set_limit, "cuCtxSetLimit");
        load_sym(p_stream_set_attr, "cuStreamSetAttribute");
        if (!ok) { err = "Missing required CUDA Driver API symbols"; return false; }
        return true;
    }

    void try_init_cublaslt() {
#ifdef _WIN32
        const char* cands[] = { "cublasLt64_13.dll", "cublasLt64_12.dll", "cublasLt64_11.dll" };
#else
        const char* cands[] = {
            "libcublasLt.so.13",
            "libcublasLt.so.12",
            "libcublasLt.so.11",
            "libcublasLt.so",
            "/usr/local/cuda/lib64/libcublasLt.so.13",
            "/usr/local/cuda/lib64/libcublasLt.so.12",
            "/usr/local/cuda/lib64/libcublasLt.so",
        };
#endif
        for (const char* c : cands) {
            lt_dll_ = dynlib_open(c);
            if (lt_dll_) break;
        }
        if (!lt_dll_) return;
        bool bok =
            load_lt_sym(p_lt_create, "cublasLtCreate") &&
            load_lt_sym(p_lt_destroy, "cublasLtDestroy") &&
            load_lt_sym(p_lt_desc_create, "cublasLtMatmulDescCreate") &&
            load_lt_sym(p_lt_desc_destroy, "cublasLtMatmulDescDestroy") &&
            load_lt_sym(p_lt_desc_set_attr, "cublasLtMatmulDescSetAttribute") &&
            load_lt_sym(p_lt_layout_create, "cublasLtMatrixLayoutCreate") &&
            load_lt_sym(p_lt_layout_destroy, "cublasLtMatrixLayoutDestroy") &&
            load_lt_sym(p_lt_pref_create, "cublasLtMatmulPreferenceCreate") &&
            load_lt_sym(p_lt_pref_destroy, "cublasLtMatmulPreferenceDestroy") &&
            load_lt_sym(p_lt_pref_set_attr, "cublasLtMatmulPreferenceSetAttribute") &&
            load_lt_sym(p_lt_get_heur, "cublasLtMatmulAlgoGetHeuristic") &&
            load_lt_sym(p_lt_matmul, "cublasLtMatmul");
        if (!bok || p_lt_create(&lt_handle_) != 0 || !lt_handle_) {
            dynlib_close(lt_dll_);
            lt_dll_ = nullptr;
            lt_handle_ = nullptr;
        }
    }

    void try_init_cublas() {
        try_init_cublaslt();
#ifdef _WIN32
        const char* cands[] = { "cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll" };
#else
        const char* cands[] = {
            "libcublas.so.13",
            "libcublas.so.12",
            "libcublas.so.11",
            "libcublas.so",
            "/usr/local/cuda/lib64/libcublas.so.13",
            "/usr/local/cuda/lib64/libcublas.so.12",
            "/usr/local/cuda/lib64/libcublas.so",
        };
#endif
        for (const char* c : cands) {
            blas_dll_ = dynlib_open(c);
            if (blas_dll_) break;
        }
        if (blas_dll_) {
            bool bok =
                load_blas_sym(p_blas_create, "cublasCreate_v2") &&
                load_blas_sym(p_blas_destroy, "cublasDestroy_v2") &&
                load_blas_sym(p_blas_set_stream, "cublasSetStream_v2") &&
                load_blas_sym(p_blas_gemm_ex, "cublasGemmEx");
            load_blas_sym(p_blas_set_math, "cublasSetMathMode");
            if (!bok || p_blas_create(&blas_handle_) != 0 || !blas_handle_) {
                dynlib_close(blas_dll_);
                blas_dll_ = nullptr;
                blas_handle_ = nullptr;
            } else if (p_blas_set_math) {
                p_blas_set_math(blas_handle_, (cc_major_ >= 8) ? 3 : 0);
            }
        }
        if (lt_handle_) {
            if (cc_major_ >= 10) blas_name_ = "cuBLASLt-BF16-Blackwell";
            else if (cc_major_ == 9) blas_name_ = "cuBLASLt-BF16-Hopper";
            else if (cc_major_ == 8 && cc_minor_ >= 9) blas_name_ = "cuBLASLt-BF16-Ada";
            else if (cc_major_ == 8) blas_name_ = "cuBLASLt-BF16-Ampere";
            else blas_name_ = "cuBLASLt-FP16-TC";
        } else if (blas_handle_) {
            blas_name_ = (cc_major_ >= 8) ? "cuBLAS-BF16-TC" : "cuBLAS-FP16-TC";
        }
    }

    bool init_device(int requested_device, std::string& out_device_name, std::string& out_err) override {
        if (!dll_ && !load_library(out_err)) return false;
        if (p_init(0) != 0) { out_err = "cuInit(0) failed"; return false; }
        int cnt = 0;
        if (p_dev_cnt(&cnt) != 0 || cnt <= 0) { out_err = "No NVIDIA CUDA devices found"; return false; }
        int chosen = (requested_device >= 0 && requested_device < cnt) ? requested_device : 0;
        int dev = 0;
        if (p_dev_get(&dev, chosen) != 0) { out_err = "cuDeviceGet failed"; return false; }

        int sms = 40, warp = 32, smem = 49152, clk = 0, integ = 0, l2 = 0;
        if (p_dev_get_attr) {
            p_dev_get_attr(&cc_major_, 75, dev); // COMPUTE_CAPABILITY_MAJOR
            p_dev_get_attr(&cc_minor_, 76, dev); // COMPUTE_CAPABILITY_MINOR
            p_dev_get_attr(&sms, 16, dev);       // MULTIPROCESSOR_COUNT
            p_dev_get_attr(&warp, 10, dev);      // WARP_SIZE
            if (p_dev_get_attr(&smem, 97, dev) != 0 || smem <= 0) p_dev_get_attr(&smem, 8, dev);
            p_dev_get_attr(&clk, 13, dev);       // CLOCK_RATE
            p_dev_get_attr(&integ, 18, dev);     // INTEGRATED
            if (p_dev_get_attr(&l2, 38, dev) == 0 && l2 > 0) l2_cache_bytes_ = static_cast<size_t>(l2); // L2_CACHE_SIZE
            int max_pl2 = 0, max_win = 0;
            if (p_dev_get_attr(&max_pl2, 108, dev) == 0 && max_pl2 > 0) {
                max_persist_l2_bytes_ = static_cast<size_t>(max_pl2); // CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE
            }
            if (p_dev_get_attr(&max_win, 109, dev) == 0 && max_win > 0) {
                max_access_win_bytes_ = static_cast<size_t>(max_win); // CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE
            }
        }
        if (p_primary_ctx_retain && p_ctx_set_current && p_primary_ctx_retain(&cu_ctx_, dev) == 0 && p_ctx_set_current(cu_ctx_) == 0) {
            using_primary_ctx_ = true;
            cu_dev_ = dev;
        } else if (p_ctx_create(&cu_ctx_, 0, dev) != 0) {
            out_err = "cuCtxCreate failed"; return false;
        } else {
            using_primary_ctx_ = false;
            cu_dev_ = dev;
        }
        char nm[256] = {};
        if (p_dev_name(nm, sizeof(nm), dev) == 0) out_device_name = nm;
        else out_device_name = "NVIDIA CUDA GPU";
        try_init_cublas();

        std::memset(&prof_, 0, sizeof(prof_));
        copy_str_field(prof_.backend, sizeof(prof_.backend), "cuda");
        copy_str_field(prof_.device_name, sizeof(prof_.device_name), out_device_name.c_str());
        char arch[32];
        std::snprintf(arch, sizeof(arch), "sm_%d%d", cc_major_, cc_minor_);
        copy_str_field(prof_.arch_name, sizeof(prof_.arch_name), arch);
        copy_str_field(prof_.blas_name, sizeof(prof_.blas_name), blas_name_.c_str());
        prof_.cc_major = cc_major_;
        prof_.cc_minor = cc_minor_;
        prof_.num_multiprocessors = sms;
        prof_.wave_size = (warp > 0) ? warp : 32;
        prof_.shared_mem_per_blk = smem;
        prof_.clock_khz = clk;
        prof_.unified_memory = integ ? 1 : 0;
        size_t tot_mem = 0, free_mem = 0;
        if (p_dev_tot_mem && p_dev_tot_mem(&tot_mem, dev) == 0) prof_.total_vram_bytes = static_cast<uint64_t>(tot_mem);
        else if (get_mem_info(free_mem, tot_mem)) prof_.total_vram_bytes = static_cast<uint64_t>(tot_mem);
        prof_.has_fp16_tc = (cc_major_ >= 7) ? 1 : 0;
        prof_.has_bf16_tc = (cc_major_ >= 8) ? 1 : 0;
        prof_.has_vendor_blas = has_blas() ? 1 : 0;
        finalize_autotune_profile(prof_, l2_cache_bytes_);
        return true;
    }

    bool create_stream(void*& s) override {
        if (p_stream_create(&s, 1u /*CU_STREAM_NON_BLOCKING*/) == 0) return true;
        return p_stream_create(&s, 0u) == 0;
    }
    void destroy_stream(void* s) override { if (s) p_stream_destroy(s); }
    bool sync_stream(void* s) override { return p_stream_sync(s) == 0; }
    bool load_module(const char* path, void*& m) override { return p_mod_load(&m, path) == 0; }
    bool load_module_data(const void* img, size_t /*bytes*/, void*& m) override {
        if (!img) return false;
        if (p_mod_load_data_ex && p_mod_load_data_ex(&m, img, 0u, nullptr, nullptr) == 0) return true;
        return (p_mod_load_data != nullptr) && (p_mod_load_data(&m, img) == 0);
    }
    void unload_module(void* m) override { if (m) p_mod_unload(m); }
    bool get_function(void* m, const char* name, void*& fn) override { return p_mod_get_fn(&fn, m, name) == 0; }
    bool malloc_dev(void*& p, size_t n) override {
        devptr_t dp = 0;
        if (p_mem_alloc(&dp, n) != 0) return false;
        p = reinterpret_cast<void*>(dp);
        return true;
    }
    void free_dev(void* p) override { if (p) p_mem_free(reinterpret_cast<devptr_t>(p)); }
    bool malloc_pinned(void*& p, size_t n) override { return p_host_alloc(&p, n, 0) == 0; }
    void free_pinned(void* p) override { if (p) p_host_free(p); }
    bool memset_async(void* d, int v, size_t n, void* s) override {
        return p_memset_d8_async(reinterpret_cast<devptr_t>(d), static_cast<unsigned char>(v), n, s) == 0;
    }
    bool memcpy_h2d(void* d, const void* s, size_t n) override { return p_h2d(reinterpret_cast<devptr_t>(d), s, n) == 0; }
    bool memcpy_d2h(void* d, const void* s, size_t n) override { return p_d2h(d, reinterpret_cast<devptr_t>(s), n) == 0; }
    bool memcpy_h2d_async(void* d, const void* s, size_t n, void* st) override {
        return p_h2d_async(reinterpret_cast<devptr_t>(d), s, n, st) == 0;
    }
    bool memcpy_d2h_async(void* d, const void* s, size_t n, void* st) override {
        return p_d2h_async(d, reinterpret_cast<devptr_t>(s), n, st) == 0;
    }
    bool memcpy_d2d_async(void* d, const void* s, size_t n, void* st) override {
        return p_d2d_async(reinterpret_cast<devptr_t>(d), reinterpret_cast<devptr_t>(s), n, st) == 0;
    }
    bool launch(void* fn, uint32_t gx, uint32_t gy, uint32_t gz,
                uint32_t bx, uint32_t by, uint32_t bz,
                uint32_t smem, void* s, void** args) override {
        err_t r = p_launch(fn, gx, gy, gz, bx, by, bz, smem, s, args, nullptr);
        if (r != 0) {
            std::fprintf(stderr, "[CudaBackend] cuLaunchKernel failed: CUresult=%d (grid=%u,%u,%u blk=%u,%u,%u smem=%u)\n",
                         r, gx, gy, gz, bx, by, bz, smem);
            return false;
        }
        return true;
    }
    bool get_mem_info(size_t& free_bytes, size_t& total_bytes) override {
        if (!p_mem_get_info) { free_bytes = 0; total_bytes = 0; return false; }
        return p_mem_get_info(&free_bytes, &total_bytes) == 0;
    }
    bool has_events() const override {
        return p_event_create && p_event_destroy && p_event_record && p_event_sync && p_event_elapsed;
    }
    bool event_create(void*& out_ev) override { return p_event_create && p_event_create(&out_ev, 0) == 0; }
    void event_destroy(void* ev) override { if (ev && p_event_destroy) p_event_destroy(ev); }
    bool event_record(void* ev, void* s) override { return p_event_record && p_event_record(ev, s) == 0; }
    bool event_sync(void* ev) override { return p_event_sync && p_event_sync(ev) == 0; }
    bool event_elapsed_ms(float& out_ms, void* s_ev, void* e_ev) override {
        if (!p_event_elapsed) { out_ms = 0.0f; return false; }
        return p_event_elapsed(&out_ms, s_ev, e_ev) == 0;
    }
    bool stream_wait_event(void* s, void* ev) override {
        return p_stream_wait_ev && p_stream_wait_ev(s, ev, 0u) == 0;
    }
    bool has_graphs() const override {
        return p_begin_cap && p_end_cap && (p_graph_inst_flags || p_graph_inst_legacy) &&
               p_graph_launch && p_graph_destroy && p_graph_exec_destroy;
    }
    bool stream_begin_capture(void* s) override { return p_begin_cap && p_begin_cap(s, 2) == 0; }
    bool stream_end_capture(void* s, void*& out_graph) override { return p_end_cap && p_end_cap(s, &out_graph) == 0; }
    bool graph_instantiate(void*& out_exec, void* graph) override {
        if (p_graph_inst_flags) return p_graph_inst_flags(&out_exec, graph, 0ULL) == 0;
        if (p_graph_inst_legacy) return p_graph_inst_legacy(&out_exec, graph, nullptr, nullptr, 0) == 0;
        return false;
    }
    bool graph_launch(void* exec, void* s) override { return p_graph_launch && p_graph_launch(exec, s) == 0; }
    void graph_destroy(void* graph) override { if (graph && p_graph_destroy) p_graph_destroy(graph); }
    void graph_exec_destroy(void* exec) override { if (exec && p_graph_exec_destroy) p_graph_exec_destroy(exec); }

    bool has_blas() const override {
        return (lt_handle_ != nullptr && p_lt_matmul != nullptr) ||
               (blas_handle_ != nullptr && p_blas_gemm_ex != nullptr);
    }
    bool has_blas_lt() const override {
        return lt_handle_ != nullptr && p_lt_matmul != nullptr;
    }
    bool has_fp8_tc() const override {
        return lt_handle_ != nullptr && p_lt_matmul != nullptr &&
               ((cc_major_ > 8) || (cc_major_ == 8 && cc_minor_ >= 9));
    }
    int  compute_cap_major() const override { return cc_major_; }
    size_t l2_cache_bytes() const override { return l2_cache_bytes_; }
    bool set_l2_persistence_window(void* stream, void* ptr, size_t bytes, float hit_ratio) override {
        if (!stream || !p_ctx_set_limit || !p_stream_set_attr) return false;
        if (cc_major_ < 8 || l2_cache_bytes_ < (16u << 20) || max_persist_l2_bytes_ == 0u) return false;
        struct CuAccessPolicyWindow {
            void*  base_ptr;
            size_t num_bytes;
            float  hitRatio;
            int    hitProp;
            int    missProp;
            int    _pad;
        };
        union CuStreamAttrValue {
            CuAccessPolicyWindow accessPolicyWindow;
            uint64_t raw[8];
        };
        CuStreamAttrValue val{};
        if (!ptr || bytes == 0u || hit_ratio <= 0.0f) {
            val.accessPolicyWindow.base_ptr = nullptr;
            val.accessPolicyWindow.num_bytes = 0u;
            val.accessPolicyWindow.hitRatio = 0.0f;
            val.accessPolicyWindow.hitProp = 0;   // CU_ACCESS_PROPERTY_NORMAL
            val.accessPolicyWindow.missProp = 0;  // CU_ACCESS_PROPERTY_NORMAL
            return p_stream_set_attr(stream, 1 /*CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW*/, &val) == 0;
        }
        size_t win_bytes = bytes;
        if (max_access_win_bytes_ > 0u && win_bytes > max_access_win_bytes_) {
            win_bytes = max_access_win_bytes_;
        }
        size_t persist_bytes = (win_bytes < max_persist_l2_bytes_) ? win_bytes : max_persist_l2_bytes_;
        if (persist_bytes > cur_persist_l2_bytes_) {
            if (p_ctx_set_limit(6 /*CU_LIMIT_PERSISTING_L2_CACHE_SIZE*/, persist_bytes) == 0) {
                cur_persist_l2_bytes_ = persist_bytes;
            }
        }
        float hr = (hit_ratio > 1.0f) ? 1.0f : hit_ratio;
        val.accessPolicyWindow.base_ptr = ptr;
        val.accessPolicyWindow.num_bytes = win_bytes;
        val.accessPolicyWindow.hitRatio = hr;
        val.accessPolicyWindow.hitProp = 2;   // CU_ACCESS_PROPERTY_PERSISTING
        val.accessPolicyWindow.missProp = 0;  // CU_ACCESS_PROPERTY_NORMAL
        return p_stream_set_attr(stream, 1 /*CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW*/, &val) == 0;
    }
    const char* blas_name() const override { return blas_name_.c_str(); }
    bool blas_set_stream(void* s) override {
        blas_stream_ = s;
        bool ok = (lt_handle_ != nullptr);
        if (blas_handle_ && p_blas_set_stream) {
            ok = (p_blas_set_stream(blas_handle_, s) == 0) || ok;
        }
        return ok;
    }
    bool blas_gemm_lt(
        bool transA, bool transB, int m, int n, int k,
        float alpha, const void* A, int dtypeA, int lda,
        const void* B, int dtypeB, int ldb,
        float beta, void* C, int dtypeC, int ldc,
        const void* bias_ptr, int epilogue, int compute_mode) override
    {
        if (!lt_handle_ || !p_lt_matmul || !p_lt_get_heur) return false;
        if (epilogue != 0 && bias_ptr == nullptr) return false;
        if (!lt_workspace_tried_) {
            lt_workspace_tried_ = true;
            constexpr size_t kWs = 32ULL * 1024ULL * 1024ULL;
            if (malloc_dev(lt_workspace_, kWs)) {
                lt_workspace_bytes_ = kWs;
            } else if (malloc_dev(lt_workspace_, 4ULL * 1024ULL * 1024ULL)) {
                lt_workspace_bytes_ = 4ULL * 1024ULL * 1024ULL;
            }
        }
        auto map_dt = [](int d) -> int {
            if (d == 1) return 2;   // CUDA_R_16F
            if (d == 2) return 14;  // CUDA_R_16BF
            return 0;               // CUDA_R_32F
        };
        const int opA = transA ? 1 : 0; // CUBLAS_OP_T=1, CUBLAS_OP_N=0
        const int opB = transB ? 1 : 0;
        const int ct  = (compute_mode == 1) ? 77 : 68; // CUBLAS_COMPUTE_32F_FAST_TF32=77, CUBLAS_COMPUTE_32F=68
        const int dtA = map_dt(dtypeA), dtB = map_dt(dtypeB), dtC = map_dt(dtypeC);
        int epi_val = 1; // CUBLASLT_EPILOGUE_DEFAULT=1
        if (epilogue == 1) epi_val = 4;        // CUBLASLT_EPILOGUE_BIAS=4
        else if (epilogue == 2) epi_val = 512; // CUBLASLT_EPILOGUE_BGRADB=512
        else if (epilogue == 3) epi_val = 256; // CUBLASLT_EPILOGUE_BGRADA=256
        else if (epilogue == 4) epi_val = 6;   // CUBLASLT_EPILOGUE_RELU_BIAS=6
        else if (epilogue == 5) epi_val = 36;  // CUBLASLT_EPILOGUE_GELU_BIAS=36

        const uintptr_t bp_key = (epilogue != 0) ? reinterpret_cast<uintptr_t>(bias_ptr) : 0;
        CublasLtCacheKey key{m, n, k, lda, ldb, ldc, dtypeA, dtypeB, dtypeC, epilogue, compute_mode, opA, opB, 0, 0, bp_key};
        auto it = lt_algo_cache_.find(key);
        CublasLtCacheEntry* ent = nullptr;
        if (it != lt_algo_cache_.end()) {
            ent = &it->second;
        } else {
            CublasLtCacheEntry ne{};
            auto cleanup = [&]() {
                if (ne.cd) p_lt_layout_destroy(ne.cd);
                if (ne.bd) p_lt_layout_destroy(ne.bd);
                if (ne.ad) p_lt_layout_destroy(ne.ad);
                if (ne.op_desc) p_lt_desc_destroy(ne.op_desc);
            };
            if (p_lt_desc_create(&ne.op_desc, ct, 0 /*CUDA_R_32F*/) != 0) { cleanup(); return false; }
            if (p_lt_desc_set_attr(ne.op_desc, 3 /*TRANSA*/, &opA, sizeof(opA)) != 0 ||
                p_lt_desc_set_attr(ne.op_desc, 4 /*TRANSB*/, &opB, sizeof(opB)) != 0) {
                cleanup(); return false;
            }
            if (epilogue != 0) {
                if (p_lt_desc_set_attr(ne.op_desc, 7 /*EPILOGUE*/, &epi_val, sizeof(epi_val)) != 0 ||
                    p_lt_desc_set_attr(ne.op_desc, 8 /*BIAS_POINTER*/, &bias_ptr, sizeof(bias_ptr)) != 0) {
                    cleanup(); return false;
                }
            }
            const uint64_t rA = static_cast<uint64_t>(transA ? k : m), cA = static_cast<uint64_t>(transA ? m : k);
            const uint64_t rB = static_cast<uint64_t>(transB ? n : k), cB = static_cast<uint64_t>(transB ? k : n);
            if (p_lt_layout_create(&ne.ad, dtA, rA, cA, static_cast<int64_t>(lda)) != 0 ||
                p_lt_layout_create(&ne.bd, dtB, rB, cB, static_cast<int64_t>(ldb)) != 0 ||
                p_lt_layout_create(&ne.cd, dtC, static_cast<uint64_t>(m), static_cast<uint64_t>(n), static_cast<int64_t>(ldc)) != 0) {
                cleanup(); return false;
            }
            void* pref = nullptr;
            if (p_lt_pref_create(&pref) != 0) { cleanup(); return false; }
            p_lt_pref_set_attr(pref, 1 /*MAX_WORKSPACE_BYTES*/, &lt_workspace_bytes_, sizeof(lt_workspace_bytes_));
            CublasLtHeuristicResult heur{};
            int ret_cnt = 0;
            int rc = p_lt_get_heur(lt_handle_, ne.op_desc, ne.ad, ne.bd, ne.cd, ne.cd, pref, 1, &heur, &ret_cnt);
            p_lt_pref_destroy(pref);
            if (rc != 0 || ret_cnt <= 0 || heur.state != 0) { cleanup(); return false; }
            ne.algo = heur.algo;
            ent = &lt_algo_cache_.emplace(key, ne).first->second;
        }
        int mrc = p_lt_matmul(
            lt_handle_, ent->op_desc, &alpha, A, ent->ad, B, ent->bd, &beta, C, ent->cd, C, ent->cd,
            &ent->algo, lt_workspace_, lt_workspace_bytes_, blas_stream_);
        return mrc == 0;
    }
    bool blas_gemm_lt_fp8(
        bool transA, bool transB, int m, int n, int k,
        float alpha, const void* A, int dtypeA, int lda, const float* scaleA_dev,
        const void* B, int dtypeB, int ldb, const float* scaleB_dev,
        float beta, void* C, int dtypeC, int ldc,
        const void* bias_ptr, int epilogue) override
    {
        if (!has_fp8_tc() || !p_lt_get_heur || !scaleA_dev || !scaleB_dev) return false;
        // Ada/Hopper/Blackwell cuBLASLt FP8 strictly requires TN layout (opA=T, opB=N) & 16-aligned dims/lds
        if (!transA || transB) return false;
        if (m <= 0 || n <= 0 || k <= 0) return false;
        if ((m & 15) != 0 || (n & 15) != 0 || (k & 15) != 0 ||
            (lda & 15) != 0 || (ldb & 15) != 0 || (ldc & 15) != 0) return false;
        if (epilogue != 0 && bias_ptr == nullptr) return false;
        if (!lt_workspace_tried_) {
            lt_workspace_tried_ = true;
            constexpr size_t kWs = 32ULL * 1024ULL * 1024ULL;
            if (malloc_dev(lt_workspace_, kWs)) {
                lt_workspace_bytes_ = kWs;
            } else if (malloc_dev(lt_workspace_, 4ULL * 1024ULL * 1024ULL)) {
                lt_workspace_bytes_ = 4ULL * 1024ULL * 1024ULL;
            }
        }
        auto map_dt = [](int d) -> int {
            if (d == 1) return 2;   // CUDA_R_16F
            if (d == 2) return 14;  // CUDA_R_16BF
            if (d == 3) return 28;  // CUDA_R_8F_E4M3
            if (d == 4) return 29;  // CUDA_R_8F_E5M2
            return 0;               // CUDA_R_32F
        };
        const int opA = 1; // CUBLAS_OP_T
        const int opB = 0; // CUBLAS_OP_N
        const int dtA = map_dt(dtypeA), dtB = map_dt(dtypeB), dtC = map_dt(dtypeC);
        int epi_val = 1; // CUBLASLT_EPILOGUE_DEFAULT
        if (epilogue == 1) epi_val = 4; // CUBLASLT_EPILOGUE_BIAS

        const uintptr_t sa_key = reinterpret_cast<uintptr_t>(scaleA_dev);
        const uintptr_t sb_key = reinterpret_cast<uintptr_t>(scaleB_dev);
        const uintptr_t bp_key = (epilogue != 0) ? reinterpret_cast<uintptr_t>(bias_ptr) : 0;
        CublasLtCacheKey key{m, n, k, lda, ldb, ldc, dtypeA, dtypeB, dtypeC, epilogue, 2 /*fp8*/, opA, opB, sa_key, sb_key, bp_key};
        auto it = lt_algo_cache_.find(key);
        CublasLtCacheEntry* ent = nullptr;
        if (it != lt_algo_cache_.end()) {
            ent = &it->second;
        } else {
            CublasLtCacheEntry ne{};
            auto cleanup = [&]() {
                if (ne.cd) p_lt_layout_destroy(ne.cd);
                if (ne.bd) p_lt_layout_destroy(ne.bd);
                if (ne.ad) p_lt_layout_destroy(ne.ad);
                if (ne.op_desc) p_lt_desc_destroy(ne.op_desc);
            };
            if (p_lt_desc_create(&ne.op_desc, 68 /*CUBLAS_COMPUTE_32F*/, 0 /*CUDA_R_32F*/) != 0) { cleanup(); return false; }
            if (p_lt_desc_set_attr(ne.op_desc, 3 /*TRANSA*/, &opA, sizeof(opA)) != 0 ||
                p_lt_desc_set_attr(ne.op_desc, 4 /*TRANSB*/, &opB, sizeof(opB)) != 0 ||
                p_lt_desc_set_attr(ne.op_desc, 17 /*A_SCALE_POINTER*/, &scaleA_dev, sizeof(scaleA_dev)) != 0 ||
                p_lt_desc_set_attr(ne.op_desc, 18 /*B_SCALE_POINTER*/, &scaleB_dev, sizeof(scaleB_dev)) != 0) {
                cleanup(); return false;
            }
            if (epilogue != 0) {
                if (p_lt_desc_set_attr(ne.op_desc, 7 /*EPILOGUE*/, &epi_val, sizeof(epi_val)) != 0 ||
                    p_lt_desc_set_attr(ne.op_desc, 8 /*BIAS_POINTER*/, &bias_ptr, sizeof(bias_ptr)) != 0) {
                    cleanup(); return false;
                }
            }
            if (p_lt_layout_create(&ne.ad, dtA, static_cast<uint64_t>(k), static_cast<uint64_t>(m), static_cast<int64_t>(lda)) != 0 ||
                p_lt_layout_create(&ne.bd, dtB, static_cast<uint64_t>(k), static_cast<uint64_t>(n), static_cast<int64_t>(ldb)) != 0 ||
                p_lt_layout_create(&ne.cd, dtC, static_cast<uint64_t>(m), static_cast<uint64_t>(n), static_cast<int64_t>(ldc)) != 0) {
                cleanup(); return false;
            }
            void* pref = nullptr;
            if (p_lt_pref_create(&pref) != 0) { cleanup(); return false; }
            p_lt_pref_set_attr(pref, 1 /*MAX_WORKSPACE_BYTES*/, &lt_workspace_bytes_, sizeof(lt_workspace_bytes_));
            CublasLtHeuristicResult heur{};
            int ret_cnt = 0;
            int rc = p_lt_get_heur(lt_handle_, ne.op_desc, ne.ad, ne.bd, ne.cd, ne.cd, pref, 1, &heur, &ret_cnt);
            p_lt_pref_destroy(pref);
            if (rc != 0 || ret_cnt <= 0 || heur.state != 0 || heur.workspaceSize > lt_workspace_bytes_) {
                cleanup(); return false;
            }
            ne.algo = heur.algo;
            ent = &lt_algo_cache_.emplace(key, ne).first->second;
        }
        int mrc = p_lt_matmul(
            lt_handle_, ent->op_desc, &alpha, A, ent->ad, B, ent->bd, &beta, C, ent->cd, C, ent->cd,
            &ent->algo, lt_workspace_, lt_workspace_bytes_, blas_stream_);
        if (mrc != 0) {
            std::fprintf(stderr, "[cuBLASLt-FP8] matmul failed mrc=%d (m=%d n=%d k=%d dtA=%d dtB=%d dtC=%d epi=%d)\n",
                         mrc, m, n, k, dtypeA, dtypeB, dtypeC, epilogue);
        }
        return mrc == 0;
    }
    bool blas_gemm_ex(
        bool transA, bool transB, int m, int n, int k,
        float alpha, const void* A, int dtypeA, int lda,
        const void* B, int dtypeB, int ldb,
        float beta, void* C, int dtypeC, int ldc,
        int compute_mode) override
    {
        if (lt_handle_ && blas_gemm_lt(transA, transB, m, n, k, alpha, A, dtypeA, lda,
                                       B, dtypeB, ldb, beta, C, dtypeC, ldc, nullptr, 0, compute_mode)) {
            return true;
        }
        if (!blas_handle_ || !p_blas_gemm_ex) return false;
        auto map_dt = [](int d) -> int {
            if (d == 1) return 2;   // CUDA_R_16F
            if (d == 2) return 14;  // CUDA_R_16BF
            return 0;               // CUDA_R_32F
        };
        int opA = transA ? 1 : 0;
        int opB = transB ? 1 : 0;
        int ct  = (compute_mode == 1) ? 77 : 68; // CUBLAS_COMPUTE_32F_FAST_TF32=77, CUBLAS_COMPUTE_32F=68
        int algo = 99;                           // CUBLAS_GEMM_DEFAULT_TENSOR_OP
        return p_blas_gemm_ex(
            blas_handle_, opA, opB, m, n, k,
            &alpha, A, map_dt(dtypeA), lda,
            B, map_dt(dtypeB), ldb,
            &beta, C, map_dt(dtypeC), ldc,
            ct, algo) == 0;
    }
};

#ifdef __APPLE__
// Implemented in metal_backend.mm (Objective-C++ Metal 3/4 + MPSMatrixMultiplication + Unified Memory)
std::unique_ptr<GpuBackend> create_metal_backend();
#endif

inline std::unique_ptr<GpuBackend> create_gpu_backend(
    const std::string& pref, int req_dev, std::string& out_dev_name, std::string& out_err)
{
#ifdef __APPLE__
    auto try_metal = [&]() -> std::unique_ptr<GpuBackend> {
        auto b = create_metal_backend();
        if (!b) { out_err += "[metal: create_metal_backend returned null] "; return nullptr; }
        std::string e;
        if (b->init_device(req_dev, out_dev_name, e)) return b;
        out_err += "[metal: " + e + "] ";
        return nullptr;
    };
    if (pref == "metal" || pref == "auto" || pref.empty()) {
        if (auto m = try_metal()) return m;
    }
    if (pref == "metal") return nullptr;
#endif
    auto try_cuda = [&]() -> std::unique_ptr<GpuBackend> {
        auto b = std::make_unique<CudaBackend>();
        std::string e;
        if (b->init_device(req_dev, out_dev_name, e)) return b;
        out_err += "[cuda: " + e + "] ";
        return nullptr;
    };
    auto try_hip = [&](bool prefer_igpu) -> std::unique_ptr<GpuBackend> {
        auto b = std::make_unique<HipBackend>();
        b->set_prefer_igpu(prefer_igpu);
        std::string e;
        if (b->init_device(req_dev, out_dev_name, e)) return b;
        out_err += "[rocm: " + e + "] ";
        return nullptr;
    };
    if (pref == "cuda") return try_cuda();
    if (pref == "igpu") return try_hip(true);
    if (pref == "rocm" || pref == "hip") return try_hip(false);
    if (auto c = try_cuda()) return c;
    return try_hip(false);
}

// ============================================================================
// Chrono v4.2 Zero-Copy Contiguous VRAM Arena & Double-Buffered Pinned Pool
// ============================================================================

// Single contiguous 256-byte-aligned VRAM arena: packs weights/grads/activations
// into ONE device allocation to eliminate 2N per-tensor sync cliffs and keep
// L2 / Infinity Cache hot across graph launches.
class ChronoFlatArena {
    GpuBackend* gpu_ = nullptr;
    void*       base_ = nullptr;
    size_t      capacity_ = 0u;
    size_t      offset_ = 0u;
    static constexpr size_t kAlign = 256u;

public:
    ChronoFlatArena() = default;
    ~ChronoFlatArena() { release(); }
    ChronoFlatArena(const ChronoFlatArena&) = delete;
    ChronoFlatArena& operator=(const ChronoFlatArena&) = delete;

    bool init(GpuBackend* gpu, size_t bytes) {
        release();
        if (!gpu || bytes == 0u) return false;
        size_t aligned = ((bytes + kAlign - 1u) / kAlign) * kAlign;
        if (!gpu->malloc_dev(base_, aligned)) {
            base_ = nullptr;
            return false;
        }
        gpu_ = gpu;
        capacity_ = aligned;
        offset_ = 0u;
        return true;
    }

    void release() {
        if (gpu_ && base_) gpu_->free_dev(base_);
        base_ = nullptr;
        gpu_ = nullptr;
        capacity_ = 0u;
        offset_ = 0u;
    }

    void reset() { offset_ = 0u; }

    void* alloc(size_t bytes) {
        if (!base_ || bytes == 0u) return nullptr;
        size_t off = ((offset_ + kAlign - 1u) / kAlign) * kAlign;
        if (off + bytes > capacity_) return nullptr;
        offset_ = off + bytes;
        return static_cast<uint8_t*>(base_) + off;
    }

    void*  base()     const { return base_; }
    size_t capacity() const { return capacity_; }
    size_t used()     const { return offset_; }
};

// Reusable pinned host staging pool (13.8x faster D2H/H2D vs pageable!).
// Slot 0 = bump-allocated async H2D staging slab (safe for multiple back-to-back async uploads
//          before sync without overwriting in-flight DMA memory!).
// Slot 1 = dedicated D2H pinned readback slab.
class ChronoPinnedStagingPool {
    GpuBackend* gpu_ = nullptr;
    void*       slots_[2] = {nullptr, nullptr};
    size_t      slot_bytes_[2] = {0u, 0u};
    bool        is_pinned_[2] = {false, false};
    size_t      h2d_cursor_ = 0u;
    static constexpr size_t kAlign = 256u;

public:
    ChronoPinnedStagingPool() = default;
    ~ChronoPinnedStagingPool() { release(); }
    ChronoPinnedStagingPool(const ChronoPinnedStagingPool&) = delete;
    ChronoPinnedStagingPool& operator=(const ChronoPinnedStagingPool&) = delete;

    void attach(GpuBackend* gpu) {
        if (gpu_ != gpu) { release(); gpu_ = gpu; }
    }

    void reset_h2d_cursor() { h2d_cursor_ = 0u; }

    void* acquire(int slot, size_t min_bytes) {
        int s = slot & 1;
        if (min_bytes == 0u) min_bytes = 256u;
        if (slots_[s] != nullptr && slot_bytes_[s] >= min_bytes) {
            return slots_[s];
        }
        free_slot(s);
        size_t alloc_bytes = ((min_bytes + 4095u) / 4096u) * 4096u;
        void* ptr = nullptr;
        if (gpu_ && gpu_->malloc_pinned(ptr, alloc_bytes) && ptr != nullptr) {
            slots_[s] = ptr;
            slot_bytes_[s] = alloc_bytes;
            is_pinned_[s] = true;
            return ptr;
        }
        ptr = std::malloc(alloc_bytes);
        if (!ptr) return nullptr;
        slots_[s] = ptr;
        slot_bytes_[s] = alloc_bytes;
        is_pinned_[s] = false;
        return ptr;
    }

    // Bump-allocate an async H2D staging slice inside slot 0. If remaining space is
    // insufficient, waits on `stream` so prior in-flight DMAs finish before wrapping/growing!
    void* acquire_h2d_async(size_t bytes, void* stream) {
        if (bytes == 0u) bytes = 256u;
        size_t off = ((h2d_cursor_ + kAlign - 1u) / kAlign) * kAlign;
        if (slots_[0] == nullptr || (off + bytes) > slot_bytes_[0]) {
            if (gpu_ && stream && h2d_cursor_ > 0u) {
                gpu_->sync_stream(stream);
            }
            h2d_cursor_ = 0u;
            off = 0u;
            size_t need = std::max(bytes, std::max(slot_bytes_[0], size_t(4u * 1024u * 1024u)));
            if (slots_[0] == nullptr || slot_bytes_[0] < need) {
                if (!acquire(0, need)) return nullptr;
            }
        }
        h2d_cursor_ = off + bytes;
        return static_cast<uint8_t*>(slots_[0]) + off;
    }

    bool slot_is_pinned(int slot) const { return is_pinned_[slot & 1]; }
    size_t slot_capacity(int slot) const { return slot_bytes_[slot & 1]; }

    void free_slot(int slot) {
        int s = slot & 1;
        if (slots_[s]) {
            if (is_pinned_[s] && gpu_) gpu_->free_pinned(slots_[s]);
            else                       std::free(slots_[s]);
            slots_[s] = nullptr;
            slot_bytes_[s] = 0u;
            is_pinned_[s] = false;
        }
        if (s == 0) h2d_cursor_ = 0u;
    }

    void release() {
        free_slot(0);
        free_slot(1);
        gpu_ = nullptr;
    }
};

} // namespace gpu_sim
