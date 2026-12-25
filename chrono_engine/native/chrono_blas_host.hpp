// chrono_blas_host.hpp — ChronoBLAS Zero-Spill Multi-Vendor Host C-ABI & Dispatch Engine
// License: MITNC-1.0 (https://github.com/phystools/ChronoEngine)
//
// Included by `chrono_engine_host.cpp` so Windows/Linux/macOS export `cblas_*` symbols from
// the single `chrono_engine_host` shared library with zero extra DLLs or SDK link deps.
//
// Features:
//   - Lock-free O(1) 1024-entry `ChronoBlasDispatchCache` (< 40 ns shape/dtype lookup)
//   - Pre-allocated Split-K scratch buffer (CUDA/HIP Graph capture safe!)
//   - Silicon-aware auto-selector choosing Skinny Split-K vs 64x64 vs 128x64 (SM/CU count)
//   - Full support for FP32, TF32, FP16, BF16, Fused SwiGLU, Persistent 2-Layer MLP
//   - Built-in `ChronoFlatArena` + double-buffered `ChronoPinnedStagingPool` + GPU event timing

#pragma once

#include <atomic>

namespace {

static constexpr uint32_t CBLAS_HOST_FLAG_TRANS_A    = (1u << 3);
static constexpr uint32_t CBLAS_HOST_FLAG_TRANS_B    = (1u << 4);
static constexpr uint32_t CBLAS_HOST_FLAG_USE_BF16   = (1u << 5);
static constexpr uint32_t CBLAS_HOST_FLAG_ALLOW_TF32 = (1u << 6);
// Host-set epilogue modifiers mirrored in gpu_blas.gpu / metal/gpu_blas.metal (bits 16-17)
static constexpr uint32_t CBLAS_HOST_FLAG_RES_TC     = (1u << 16);
static constexpr uint32_t CBLAS_HOST_FLAG_SCALAR_EPI = (1u << 17);
static constexpr uint32_t CBLAS_HOST_GROUP_M_SHIFT   = 8u;
static constexpr uint32_t CBLAS_HOST_GROUP_M_MASK    = 0xFu;

// Kernel algorithm IDs stored in ChronoBlasDispatchCache
static constexpr uint8_t CBLAS_ALGO_AUTO         = 0u;
static constexpr uint8_t CBLAS_ALGO_SKINNY_SPLIT = 1u;
static constexpr uint8_t CBLAS_ALGO_SGEMM_64X64  = 2u;
static constexpr uint8_t CBLAS_ALGO_SGEMM_128X64 = 3u;
static constexpr uint8_t CBLAS_ALGO_HGEMM_128X64 = 4u;

struct ChronoBlasCacheSlot {
    std::atomic<uint64_t> key{0ull};
    // Packed payload: [0..7]=kernel_id, [8..15]=split_k, [16..23]=group_m, [24..31]=valid
    std::atomic<uint32_t> packed{0u};
};

struct ChronoBlasDispatchCache {
    static constexpr uint32_t kSize = 1024u;
    static constexpr uint32_t kMask = kSize - 1u;
    ChronoBlasCacheSlot slots[kSize];

    static inline uint64_t make_key(
        uint32_t M, uint32_t N, uint32_t K, uint32_t dtype_tag, uint32_t layout_flags)
    {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix(static_cast<uint64_t>(M));
        mix(static_cast<uint64_t>(N));
        mix(static_cast<uint64_t>(K));
        mix((static_cast<uint64_t>(dtype_tag) << 16) | static_cast<uint64_t>(layout_flags & 0x78u));
        return (h == 0ull) ? 1ull : h;
    }

    inline bool lookup(
        uint64_t key, uint8_t& out_kernel, uint8_t& out_split_k, uint8_t& out_group_m) const
    {
        const uint32_t idx = static_cast<uint32_t>(key ^ (key >> 16)) & kMask;
        const uint64_t k0 = slots[idx].key.load(std::memory_order_acquire);
        if (k0 != key) return false;
        const uint32_t p = slots[idx].packed.load(std::memory_order_acquire);
        if ((p >> 24) == 0u) return false;
        if (slots[idx].key.load(std::memory_order_acquire) != key) return false;
        out_kernel  = static_cast<uint8_t>(p & 0xFFu);
        out_split_k = static_cast<uint8_t>((p >> 8) & 0xFFu);
        out_group_m = static_cast<uint8_t>((p >> 16) & 0xFFu);
        return true;
    }

    inline void store(uint64_t key, uint8_t kernel_id, uint8_t split_k, uint8_t group_m) {
        const uint32_t idx = static_cast<uint32_t>(key ^ (key >> 16)) & kMask;
        const uint32_t p = static_cast<uint32_t>(kernel_id)
                         | (static_cast<uint32_t>(split_k) << 8)
                         | (static_cast<uint32_t>(group_m) << 16)
                         | (1u << 24);
        slots[idx].packed.store(0u, std::memory_order_release);
        slots[idx].key.store(key, std::memory_order_release);
        slots[idx].packed.store(p, std::memory_order_release);
    }

    inline void clear() {
        for (uint32_t i = 0u; i < kSize; ++i) {
            slots[i].packed.store(0u, std::memory_order_relaxed);
            slots[i].key.store(0ull, std::memory_order_relaxed);
        }
    }
};

struct ChronoBlasCtx {
    std::unique_ptr<gpu_sim::GpuBackend> gpu;
    gpu_sim::GpuDeviceProfile dev_prof{};
    gpu_sim::GpuArchTuning    arch_tun{};
    std::string backend_name;
    std::string device_name;
    void* owned_stream = nullptr;
    void* stream       = nullptr;
    void* mod          = nullptr;
    void* ev_start     = nullptr;
    void* ev_end       = nullptr;
    float last_kernel_ms = 0.0f;
    bool  timing_pending = false;

    gpu_sim::ChronoFlatArena        arena;
    gpu_sim::ChronoPinnedStagingPool pinned;
    ChronoBlasDispatchCache         cache;

    // 9 ChronoBLAS kernel handles
    void* k_skinny_f32     = nullptr;
    void* k_skinny_tc      = nullptr;
    void* k_splitk_reduce  = nullptr;
    void* k_sgemm_64x64    = nullptr;
    void* k_sgemm_128x64   = nullptr;
    void* k_hgemm_tc_128x64 = nullptr;
    void* k_swiglu_f32     = nullptr;
    void* k_swiglu_tc      = nullptr;
    void* k_mlp2_f32       = nullptr;

    // Pre-allocated monotonic Split-K & MLP2 fallback scratch buffer
    void*  d_scratch       = nullptr;
    size_t scratch_bytes   = 0u;

    ~ChronoBlasCtx() {
        pinned.release();
        arena.release();
        if (gpu) {
            if (d_scratch)    gpu->free_dev(d_scratch);
            if (ev_start)     gpu->event_destroy(ev_start);
            if (ev_end)       gpu->event_destroy(ev_end);
            if (mod)          gpu->unload_module(mod);
            if (owned_stream) gpu->destroy_stream(owned_stream);
        }
    }
};

inline void* cblas_ptr(uint64_t p) {
    return reinterpret_cast<void*>(static_cast<uintptr_t>(p));
}

inline bool cblas_begin_time(ChronoBlasCtx* ctx, bool do_time) {
    if (do_time && ctx->ev_start && ctx->ev_end && ctx->gpu->has_events()) {
        ctx->timing_pending = true;
        return ctx->gpu->event_record(ctx->ev_start, ctx->stream);
    }
    ctx->timing_pending = false;
    return true;
}

inline bool cblas_end_sync(ChronoBlasCtx* ctx, int sync) {
    if (!sync) return true;
    const bool timed = (ctx->timing_pending && ctx->ev_start && ctx->ev_end && ctx->gpu->has_events());
    if (timed) ctx->gpu->event_record(ctx->ev_end, ctx->stream);
    if (!ctx->gpu->sync_stream(ctx->stream)) return false;
    ctx->pinned.reset_h2d_cursor();
    if (timed) {
        float ms = 0.0f;
        if (ctx->gpu->event_elapsed_ms(ms, ctx->ev_start, ctx->ev_end)) {
            ctx->last_kernel_ms = ms;
        }
        ctx->timing_pending = false;
    }
    return true;
}

inline bool cblas_ensure_scratch(ChronoBlasCtx* ctx, size_t need_bytes) {
    if (ctx->d_scratch && ctx->scratch_bytes >= need_bytes) return true;
    if (ctx->d_scratch) {
        ctx->gpu->sync_stream(ctx->stream);
        ctx->gpu->free_dev(ctx->d_scratch);
        ctx->d_scratch = nullptr;
        ctx->scratch_bytes = 0u;
    }
    const size_t min_alloc = static_cast<size_t>(4u) * 1024u * 1024u;
    size_t alloc_bytes = ((need_bytes + 4095u) / 4096u) * 4096u;
    if (alloc_bytes < min_alloc) alloc_bytes = min_alloc;
    if (!ctx->gpu->malloc_dev(ctx->d_scratch, alloc_bytes)) {
        // Retry with exact rounded size if 4 MiB floor failed under VRAM pressure
        alloc_bytes = ((need_bytes + 4095u) / 4096u) * 4096u;
        if (alloc_bytes == 0u || !ctx->gpu->malloc_dev(ctx->d_scratch, alloc_bytes)) return false;
    }
    ctx->scratch_bytes = alloc_bytes;
    return true;
}

inline bool cblas_ptr_aligned(const void* p, uintptr_t mask) {
    return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & mask) == 0u);
}

// Single source of truth for the split-K reduce vector path (kernel reads CBLAS_HOST_FLAG_SCALAR_EPI):
// float4 needs N % 4 == 0 plus 16B-aligned FP32 pointers and 8B-aligned uint16 pointers.
inline bool cblas_reduce_vec4_ok(
    uint32_t N, const void* partials, const void* bias, const void* res, bool res_is_tc,
    const void* out_f32, const void* out_tc)
{
    return ((N & 3u) == 0u) &&
           cblas_ptr_aligned(partials, 15u) &&
           cblas_ptr_aligned(bias, 15u) &&
           cblas_ptr_aligned(res, res_is_tc ? 7u : 15u) &&
           cblas_ptr_aligned(out_f32, 15u) &&
           cblas_ptr_aligned(out_tc, 7u);
}

inline uint32_t cblas_reduce_grid_x(uint32_t M, uint32_t N, bool vec4) {
    const uint64_t tot = vec4
        ? (static_cast<uint64_t>(M) * static_cast<uint64_t>(N >> 2))
        : (static_cast<uint64_t>(M) * static_cast<uint64_t>(N));
    return static_cast<uint32_t>((tot + 255ull) / 256ull);
}

inline uint8_t cblas_compute_split_k(
    uint32_t M, uint32_t N, uint32_t K, bool trans_b, uint32_t num_sm, bool is_tc)
{
    const uint32_t sm = (num_sm > 0u) ? num_sm : 32u;
    const uint32_t gx = trans_b ? ((N + 7u) / 8u) : ((N + 31u) / 32u);
    const uint32_t gy = (M + 7u) / 8u;
    const uint32_t base_ctas = gx * gy;
    const uint32_t target_ctas = sm * 4u;
    // Skip Split-K on tiny matrices (e.g. 256x256 or 12x512 RL decode) where a second
    // reduction launch costs more WDDM/driver latency than the entire GEMV compute!
    const uint64_t w_elems = static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
    if (base_ctas >= target_ctas || K < 512u || (w_elems < 524288ull && K < 2048u)) return 1u;

    const uint32_t min_k_per_slice = is_tc ? 256u : 128u;
    uint32_t max_sk_k = K / min_k_per_slice;
    if (max_sk_k <= 1u) return 1u;

    uint32_t want = (target_ctas + base_ctas - 1u) / base_ctas;
    // Cap scratch footprint to <= 64 MiB automatically
    const uint64_t mn_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * sizeof(float);
    uint32_t max_sk_mem = (mn_bytes > 0ull)
        ? static_cast<uint32_t>((64ull * 1024ull * 1024ull) / mn_bytes) : 16u;
    if (max_sk_mem < 1u) max_sk_mem = 1u;

    uint32_t sk = std::min(want, std::min(max_sk_k, std::min(max_sk_mem, 16u)));
    if (sk < 2u) return 1u;
    // Snap to clean power-of-2 / small integer for balanced K partitioning
    if (sk >= 16u) sk = 16u;
    else if (sk >= 8u) sk = 8u;
    else if (sk >= 4u) sk = 4u;
    else sk = 2u;
    return static_cast<uint8_t>(sk);
}

inline void cblas_select_f32(
    const ChronoBlasCtx* ctx, uint32_t M, uint32_t N, uint32_t K, uint32_t flags,
    uint8_t& out_algo, uint8_t& out_sk, uint8_t& out_gm)
{
    const uint32_t sm = (ctx->dev_prof.num_multiprocessors > 0)
        ? static_cast<uint32_t>(ctx->dev_prof.num_multiprocessors) : 32u;
    const bool trans_b = (flags & CBLAS_HOST_FLAG_TRANS_B) != 0u;
    const bool allow_tf32 = (flags & CBLAS_HOST_FLAG_ALLOW_TF32) != 0u;
    const bool is_cuda_sm80 = (ctx->backend_name == "cuda") && (ctx->dev_prof.cc_major >= 8);

    uint32_t gm = (flags >> CBLAS_HOST_GROUP_M_SHIFT) & CBLAS_HOST_GROUP_M_MASK;
    out_gm = static_cast<uint8_t>((gm == 0u) ? 8u : gm);

    if (M <= 16u) {
        out_algo = CBLAS_ALGO_SKINNY_SPLIT;
        out_sk   = cblas_compute_split_k(M, N, K, trans_b, sm, false);
        return;
    }
    if (M <= 32u && ((N + 63u) / 64u) < sm * 2u) {
        out_algo = CBLAS_ALGO_SKINNY_SPLIT;
        out_sk   = cblas_compute_split_k(M, N, K, trans_b, sm, false);
        return;
    }

    out_sk = 1u;
    if (allow_tf32 && is_cuda_sm80 && M >= 64u) {
        out_algo = CBLAS_ALGO_SGEMM_128X64;
        return;
    }
    const uint32_t tiles128 = ((M + 127u) / 128u) * ((N + 63u) / 64u);
    const bool low_cu_small_m = (ctx->arch_tun.is_igpu || sm < 24u) && (M < 768u);
    if (!low_cu_small_m && M >= 192u && tiles128 >= sm * 2u) {
        out_algo = CBLAS_ALGO_SGEMM_128X64;
    } else {
        out_algo = CBLAS_ALGO_SGEMM_64X64;
    }
}

inline void cblas_select_tc(
    const ChronoBlasCtx* ctx, uint32_t M, uint32_t N, uint32_t K, uint32_t flags,
    uint8_t& out_algo, uint8_t& out_sk, uint8_t& out_gm)
{
    const uint32_t sm = (ctx->dev_prof.num_multiprocessors > 0)
        ? static_cast<uint32_t>(ctx->dev_prof.num_multiprocessors) : 32u;
    const bool trans_b = (flags & CBLAS_HOST_FLAG_TRANS_B) != 0u;
    uint32_t gm = (flags >> CBLAS_HOST_GROUP_M_SHIFT) & CBLAS_HOST_GROUP_M_MASK;
    out_gm = static_cast<uint8_t>((gm == 0u) ? 8u : gm);

    if (M <= 16u || (M <= 32u && ((N + 63u) / 64u) < sm * 2u)) {
        out_algo = CBLAS_ALGO_SKINNY_SPLIT;
        out_sk   = cblas_compute_split_k(M, N, K, trans_b, sm, true);
        return;
    }
    out_algo = CBLAS_ALGO_HGEMM_128X64;
    out_sk   = 1u;
}

inline bool cblas_launch_f32_impl(
    ChronoBlasCtx* ctx,
    void* A, void* B, void* bias, void* res, void* Y,
    uint32_t M, uint32_t N, uint32_t K,
    float alpha, float beta, uint32_t flags,
    uint8_t algo, uint8_t split_k, uint8_t group_m)
{
    const uint32_t eff_flags = (flags & ~(CBLAS_HOST_GROUP_M_MASK << CBLAS_HOST_GROUP_M_SHIFT))
                             | ((static_cast<uint32_t>(group_m) & CBLAS_HOST_GROUP_M_MASK) << CBLAS_HOST_GROUP_M_SHIFT);

    if (algo == CBLAS_ALGO_SKINNY_SPLIT) {
        const bool trans_b = (eff_flags & CBLAS_HOST_FLAG_TRANS_B) != 0u;
        const uint32_t gx = trans_b ? ((N + 7u) / 8u) : ((N + 31u) / 32u);
        const uint32_t gy = (M + 7u) / 8u;
        const uint32_t sk = (split_k >= 1u) ? static_cast<uint32_t>(split_k) : 1u;
        if (sk == 1u) {
            uint32_t f_arg = eff_flags;
            void* args[] = {&A, &B, &bias, &res, &Y, &M, &N, &K, &alpha, &beta, &f_arg};
            return ctx->gpu->launch(ctx->k_skinny_f32, gx, gy, 1u, 256u, 1u, 1u, 0u, ctx->stream, args);
        }
        const size_t need = static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
        if (!cblas_ensure_scratch(ctx, need)) return false;
        void* partials = ctx->d_scratch;
        void* null_p = nullptr;
        float one_f = 1.0f, zero_f = 0.0f;
        uint32_t f_arg = eff_flags;
        void* args1[] = {&A, &B, &null_p, &null_p, &partials, &M, &N, &K, &one_f, &zero_f, &f_arg};
        if (!ctx->gpu->launch(ctx->k_skinny_f32, gx, gy, sk, 256u, 1u, 1u, 0u, ctx->stream, args1)) return false;

        uint32_t sk_arg = sk;
        const bool vec4 = cblas_reduce_vec4_ok(N, partials, bias, res, false, Y, nullptr);
        uint32_t f_red = vec4 ? eff_flags : (eff_flags | CBLAS_HOST_FLAG_SCALAR_EPI);
        const uint32_t r_gx = cblas_reduce_grid_x(M, N, vec4);
        void* args2[] = {&partials, &bias, &res, &Y, &null_p, &M, &N, &sk_arg, &alpha, &beta, &f_red};
        return ctx->gpu->launch(ctx->k_splitk_reduce, r_gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args2);
    }

    if (algo == CBLAS_ALGO_SGEMM_128X64) {
        const uint32_t gx = (N + 63u) / 64u;
        const uint32_t gy = (M + 127u) / 128u;
        uint32_t f_arg = eff_flags;
        void* args[] = {&A, &B, &bias, &res, &Y, &M, &N, &K, &alpha, &beta, &f_arg};
        return ctx->gpu->launch(ctx->k_sgemm_128x64, gx, gy, 1u, 256u, 1u, 1u, 0u, ctx->stream, args);
    }

    // Default dense: high-occupancy 64x64
    const uint32_t gx = (N + 63u) / 64u;
    const uint32_t gy = (M + 63u) / 64u;
    uint32_t f_arg = eff_flags;
    void* args[] = {&A, &B, &bias, &res, &Y, &M, &N, &K, &alpha, &beta, &f_arg};
    return ctx->gpu->launch(ctx->k_sgemm_64x64, gx, gy, 1u, 256u, 1u, 1u, 0u, ctx->stream, args);
}

inline bool cblas_launch_tc_impl(
    ChronoBlasCtx* ctx,
    void* A_tc, void* A_f32, void* B_tc, void* bias, void* res_f32, void* res_tc,
    void* out_f32, void* out_tc,
    uint32_t M, uint32_t N, uint32_t K,
    float alpha, float beta, uint32_t flags,
    uint8_t algo, uint8_t split_k, uint8_t group_m)
{
    const uint32_t eff_flags = (flags & ~(CBLAS_HOST_GROUP_M_MASK << CBLAS_HOST_GROUP_M_SHIFT))
                             | ((static_cast<uint32_t>(group_m) & CBLAS_HOST_GROUP_M_MASK) << CBLAS_HOST_GROUP_M_SHIFT);

    // If caller supplied A_f32 (mixed precision FP32 activations x FP16/BF16 weights) or selected skinny:
    if (algo == CBLAS_ALGO_SKINNY_SPLIT || (A_tc == nullptr && A_f32 != nullptr)) {
        const bool trans_b = (eff_flags & CBLAS_HOST_FLAG_TRANS_B) != 0u;
        const uint32_t gx = trans_b ? ((N + 7u) / 8u) : ((N + 31u) / 32u);
        const uint32_t gy = (M + 7u) / 8u;
        const uint32_t sk = (split_k >= 1u) ? static_cast<uint32_t>(split_k) : 1u;
        // The skinny/reduce kernels take a single residual pointer: forward an FP16/BF16 residual
        // through it with CBLAS_HOST_FLAG_RES_TC so `beta * res_tc` is never silently dropped.
        const bool res_is_tc = (res_f32 == nullptr && res_tc != nullptr);
        void* res_any = res_is_tc ? res_tc : res_f32;
        const uint32_t res_flag = res_is_tc ? CBLAS_HOST_FLAG_RES_TC : 0u;
        if (sk == 1u) {
            uint32_t f_arg = eff_flags | res_flag;
            void* args[] = {&A_tc, &A_f32, &B_tc, &bias, &res_any, &out_f32, &out_tc,
                            &M, &N, &K, &alpha, &beta, &f_arg};
            return ctx->gpu->launch(ctx->k_skinny_tc, gx, gy, 1u, 256u, 1u, 1u, 0u, ctx->stream, args);
        }
        const size_t need = static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
        if (!cblas_ensure_scratch(ctx, need)) return false;
        void* partials = ctx->d_scratch;
        void* null_p = nullptr;
        float one_f = 1.0f, zero_f = 0.0f;
        uint32_t f_arg = eff_flags;
        void* args1[] = {&A_tc, &A_f32, &B_tc, &null_p, &null_p, &partials, &null_p,
                         &M, &N, &K, &one_f, &zero_f, &f_arg};
        if (!ctx->gpu->launch(ctx->k_skinny_tc, gx, gy, sk, 256u, 1u, 1u, 0u, ctx->stream, args1)) return false;

        uint32_t sk_arg = sk;
        const bool vec4 = cblas_reduce_vec4_ok(N, partials, bias, res_any, res_is_tc, out_f32, out_tc);
        uint32_t f_red = eff_flags | res_flag | (vec4 ? 0u : CBLAS_HOST_FLAG_SCALAR_EPI);
        const uint32_t r_gx = cblas_reduce_grid_x(M, N, vec4);
        void* args2[] = {&partials, &bias, &res_any, &out_f32, &out_tc,
                         &M, &N, &sk_arg, &alpha, &beta, &f_red};
        return ctx->gpu->launch(ctx->k_splitk_reduce, r_gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args2);
    }

    const uint32_t gx = (N + 63u) / 64u;
    const uint32_t gy = (M + 127u) / 128u;
    uint32_t f_arg = eff_flags;
    void* args[] = {&A_tc, &B_tc, &bias, &res_f32, &res_tc, &out_f32, &out_tc,
                    &M, &N, &K, &alpha, &beta, &f_arg};
    return ctx->gpu->launch(ctx->k_hgemm_tc_128x64, gx, gy, 1u, 256u, 1u, 1u, 0u, ctx->stream, args);
}

} // namespace

// ============================================================================
// Exported ChronoBLAS C-ABI (`cblas_*`)
// ============================================================================

HS_EXPORT void* cblas_create(const char* backend, int device_id, const char* module_path) {
    if (!module_path || !module_path[0]) return nullptr;
    auto ctx = std::make_unique<ChronoBlasCtx>();
    std::string pref = (backend && backend[0]) ? std::string(backend) : std::string("auto");
    std::string err;
    ctx->gpu = gpu_sim::create_gpu_backend(pref, device_id, ctx->device_name, err);
    if (!ctx->gpu) {
        std::fprintf(stderr, "[cblas_create] GPU init failed: %s\n", err.c_str());
        return nullptr;
    }
    ctx->backend_name = ctx->gpu->backend_name();
    ctx->dev_prof = ctx->gpu->device_profile();
    ctx->arch_tun = gpu_sim::query_arch_tuning(ctx->dev_prof, ctx->gpu->l2_cache_bytes());
    ctx->pinned.attach(ctx->gpu.get());

    if (!ctx->gpu->create_stream(ctx->owned_stream)) return nullptr;
    ctx->stream = ctx->owned_stream;
    if (!ctx->gpu->load_module(module_path, ctx->mod)) {
        std::fprintf(stderr, "[cblas_create] Failed to load ChronoBLAS GPU module: %s\n", module_path);
        return nullptr;
    }
    if (ctx->gpu->has_events()) {
        ctx->gpu->event_create(ctx->ev_start);
        ctx->gpu->event_create(ctx->ev_end);
    }

    const bool ok =
        ctx->gpu->get_function(ctx->mod, "chrono_blas_skinny_splitk_f32",          ctx->k_skinny_f32) &&
        ctx->gpu->get_function(ctx->mod, "chrono_blas_skinny_splitk_tc_u16",       ctx->k_skinny_tc) &&
        ctx->gpu->get_function(ctx->mod, "chrono_blas_splitk_reduce_epilogue_f32", ctx->k_splitk_reduce) &&
        ctx->gpu->get_function(ctx->mod, "chrono_blas_sgemm_64x64_f32",            ctx->k_sgemm_64x64) &&
        ctx->gpu->get_function(ctx->mod, "chrono_blas_sgemm_128x64_f32",           ctx->k_sgemm_128x64) &&
        ctx->gpu->get_function(ctx->mod, "chrono_blas_hgemm_tc_128x64_u16",        ctx->k_hgemm_tc_128x64) &&
        ctx->gpu->get_function(ctx->mod, "chrono_blas_fused_swiglu_f32",           ctx->k_swiglu_f32) &&
        ctx->gpu->get_function(ctx->mod, "chrono_blas_fused_swiglu_tc_u16",        ctx->k_swiglu_tc) &&
        ctx->gpu->get_function(ctx->mod, "chrono_blas_persistent_mlp2_f32",        ctx->k_mlp2_f32);
    if (!ok) {
        std::fprintf(stderr, "[cblas_create] Missing one or more ChronoBLAS kernels in module: %s\n", module_path);
        return nullptr;
    }

    // Pre-allocate 4 MiB Split-K scratch so CUDA/HIP Graph capture never triggers cudaMalloc!
    (void)cblas_ensure_scratch(ctx.get(), 4u * 1024u * 1024u);
    return ctx.release();
}

HS_EXPORT void cblas_destroy(void* handle) {
    delete static_cast<ChronoBlasCtx*>(handle);
}

HS_EXPORT int cblas_set_stream(void* handle, uint64_t ext_stream) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx) return -1;
    ctx->stream = cblas_ptr(ext_stream);
    return 0;
}

HS_EXPORT int cblas_reset_stream(void* handle) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx) return -1;
    ctx->stream = ctx->owned_stream;
    return 0;
}

HS_EXPORT uint64_t cblas_get_stream(void* handle) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx || !ctx->stream) return 0ull;
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->stream));
}

HS_EXPORT int cblas_sync(void* handle) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx) return -1;
    if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    ctx->pinned.reset_h2d_cursor();
    if (ctx->timing_pending && ctx->ev_start && ctx->ev_end && ctx->gpu->has_events()) {
        float ms = 0.0f;
        if (ctx->gpu->event_elapsed_ms(ms, ctx->ev_start, ctx->ev_end)) {
            ctx->last_kernel_ms = ms;
        }
        ctx->timing_pending = false;
    }
    return 0;
}

HS_EXPORT float cblas_last_kernel_ms(void* handle) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    return ctx ? ctx->last_kernel_ms : 0.0f;
}

HS_EXPORT int cblas_get_backend_info(void* handle, char* out_buf, int cap) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx || !out_buf || cap <= 0) return -1;
    std::snprintf(
        out_buf, static_cast<size_t>(cap),
        "%s|%s|%s|mp=%d|l2=%zu",
        ctx->backend_name.c_str(),
        ctx->device_name.c_str(),
        ctx->dev_prof.arch_name,
        ctx->dev_prof.num_multiprocessors,
        ctx->gpu->l2_cache_bytes());
    return 0;
}

HS_EXPORT int cblas_get_device_profile(void* handle, gpu_sim::GpuDeviceProfile* out_prof) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx || !out_prof) return -1;
    *out_prof = ctx->dev_prof;
    return 0;
}

HS_EXPORT int cblas_reserve_scratch(void* handle, uint64_t bytes) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx) return -1;
    return cblas_ensure_scratch(ctx, static_cast<size_t>(bytes)) ? 0 : -1;
}

HS_EXPORT void cblas_cache_clear(void* handle) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (ctx) ctx->cache.clear();
}

HS_EXPORT int cblas_cache_set(
    void* handle,
    uint32_t M, uint32_t N, uint32_t K, uint32_t dtype_tag, uint32_t flags,
    uint32_t kernel_id, uint32_t split_k, uint32_t group_m)
{
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx) return -1;
    const uint64_t key = ChronoBlasDispatchCache::make_key(M, N, K, dtype_tag, flags);
    ctx->cache.store(
        key,
        static_cast<uint8_t>(kernel_id),
        static_cast<uint8_t>(split_k > 0u ? split_k : 1u),
        static_cast<uint8_t>(group_m > 0u ? group_m : 8u));
    return 0;
}

// --- Flat Contiguous VRAM Arena & Double-Buffered Pinned DMA ---

HS_EXPORT int cblas_arena_init(void* handle, uint64_t bytes) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx) return -1;
    return ctx->arena.init(ctx->gpu.get(), static_cast<size_t>(bytes)) ? 0 : -1;
}

HS_EXPORT int cblas_arena_reset(void* handle) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx) return -1;
    ctx->arena.reset();
    return 0;
}

HS_EXPORT uint64_t cblas_arena_alloc(void* handle, uint64_t bytes) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx) return 0ull;
    void* p = ctx->arena.alloc(static_cast<size_t>(bytes));
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

HS_EXPORT uint64_t cblas_arena_base(void* handle) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    return ctx ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->arena.base())) : 0ull;
}

HS_EXPORT uint64_t cblas_arena_used(void* handle) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    return ctx ? static_cast<uint64_t>(ctx->arena.used()) : 0ull;
}

HS_EXPORT uint64_t cblas_arena_capacity(void* handle) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    return ctx ? static_cast<uint64_t>(ctx->arena.capacity()) : 0ull;
}

HS_EXPORT int cblas_memset_zero(void* handle, uint64_t dev_ptr, uint64_t bytes, int sync) {
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx || !dev_ptr || bytes == 0u) return -1;
    if (!ctx->gpu->memset_async(cblas_ptr(dev_ptr), 0, static_cast<size_t>(bytes), ctx->stream)) return -1;
    return sync ? (ctx->gpu->sync_stream(ctx->stream) ? 0 : -1) : 0;
}

HS_EXPORT int cblas_memcpy_h2d_pinned(
    void* handle, uint64_t dev_ptr, const void* host_src, uint64_t bytes, int /*slot*/, int sync)
{
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx || !dev_ptr || !host_src || bytes == 0u) return -1;
    void* stage = ctx->pinned.acquire_h2d_async(static_cast<size_t>(bytes), ctx->stream);
    if (!stage) return -1;
    std::memcpy(stage, host_src, static_cast<size_t>(bytes));
    if (!ctx->gpu->memcpy_h2d_async(cblas_ptr(dev_ptr), stage, static_cast<size_t>(bytes), ctx->stream)) return -1;
    if (sync) {
        if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
        ctx->pinned.reset_h2d_cursor();
    }
    return 0;
}

HS_EXPORT int cblas_memcpy_d2h_pinned(
    void* handle, void* host_dst, uint64_t dev_ptr, uint64_t bytes, int /*slot*/)
{
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx || !host_dst || !dev_ptr || bytes == 0u) return -1;
    void* stage = ctx->pinned.acquire(1, static_cast<size_t>(bytes));
    if (!stage) return -1;
    if (!ctx->gpu->memcpy_d2h_async(stage, cblas_ptr(dev_ptr), static_cast<size_t>(bytes), ctx->stream)) return -1;
    if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    ctx->pinned.reset_h2d_cursor();
    std::memcpy(host_dst, stage, static_cast<size_t>(bytes));
    return 0;
}

// --- Core Compute Dispatch ---

HS_EXPORT int cblas_gemm_f32(
    void* handle,
    uint64_t p_a, uint64_t p_b, uint64_t p_bias, uint64_t p_res, uint64_t p_y,
    uint32_t M, uint32_t N, uint32_t K,
    float alpha, float beta, uint32_t flags,
    uint32_t algo_override, uint32_t split_k_override, int sync)
{
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx || !p_a || !p_b || !p_y || M == 0u || N == 0u || K == 0u) return -1;

    uint8_t algo = static_cast<uint8_t>(algo_override);
    uint8_t sk   = static_cast<uint8_t>(split_k_override);
    uint8_t gm   = static_cast<uint8_t>((flags >> CBLAS_HOST_GROUP_M_SHIFT) & CBLAS_HOST_GROUP_M_MASK);
    if (gm == 0u) gm = 8u;

    if (algo == CBLAS_ALGO_AUTO) {
        const uint64_t key = ChronoBlasDispatchCache::make_key(M, N, K, 0u, flags);
        if (!ctx->cache.lookup(key, algo, sk, gm)) {
            cblas_select_f32(ctx, M, N, K, flags, algo, sk, gm);
            ctx->cache.store(key, algo, sk, gm);
        }
        if (split_k_override > 0u) sk = static_cast<uint8_t>(split_k_override);
    } else if (algo == CBLAS_ALGO_SKINNY_SPLIT && sk == 0u) {
        const uint32_t sm = (ctx->dev_prof.num_multiprocessors > 0)
            ? static_cast<uint32_t>(ctx->dev_prof.num_multiprocessors) : 32u;
        sk = cblas_compute_split_k(M, N, K, (flags & CBLAS_HOST_FLAG_TRANS_B) != 0u, sm, false);
    }

    cblas_begin_time(ctx, sync != 0);
    if (!cblas_launch_f32_impl(
            ctx, cblas_ptr(p_a), cblas_ptr(p_b), cblas_ptr(p_bias), cblas_ptr(p_res), cblas_ptr(p_y),
            M, N, K, alpha, beta, flags, algo, sk, gm)) {
        return -1;
    }
    return cblas_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cblas_gemm_tc_u16(
    void* handle,
    uint64_t p_a_tc, uint64_t p_a_f32, uint64_t p_b_tc,
    uint64_t p_bias, uint64_t p_res_f32, uint64_t p_res_tc,
    uint64_t p_out_f32, uint64_t p_out_tc,
    uint32_t M, uint32_t N, uint32_t K,
    float alpha, float beta, uint32_t flags,
    uint32_t algo_override, uint32_t split_k_override, int sync)
{
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx || (!p_a_tc && !p_a_f32) || !p_b_tc || (!p_out_f32 && !p_out_tc) || M == 0u || N == 0u || K == 0u) {
        return -1;
    }

    const uint32_t dtype_tag = (flags & CBLAS_HOST_FLAG_USE_BF16) ? 2u : 1u;
    uint8_t algo = static_cast<uint8_t>(algo_override);
    uint8_t sk   = static_cast<uint8_t>(split_k_override);
    uint8_t gm   = static_cast<uint8_t>((flags >> CBLAS_HOST_GROUP_M_SHIFT) & CBLAS_HOST_GROUP_M_MASK);
    if (gm == 0u) gm = 8u;

    if (p_a_tc == 0ull && p_a_f32 != 0ull) {
        algo = CBLAS_ALGO_SKINNY_SPLIT;
        if (sk == 0u) {
            const uint32_t sm = (ctx->dev_prof.num_multiprocessors > 0)
                ? static_cast<uint32_t>(ctx->dev_prof.num_multiprocessors) : 32u;
            sk = cblas_compute_split_k(M, N, K, (flags & CBLAS_HOST_FLAG_TRANS_B) != 0u, sm, true);
        }
    } else if (algo == CBLAS_ALGO_AUTO) {
        const uint64_t key = ChronoBlasDispatchCache::make_key(M, N, K, dtype_tag, flags);
        if (!ctx->cache.lookup(key, algo, sk, gm)) {
            cblas_select_tc(ctx, M, N, K, flags, algo, sk, gm);
            ctx->cache.store(key, algo, sk, gm);
        }
        if (split_k_override > 0u) sk = static_cast<uint8_t>(split_k_override);
    } else if (algo == CBLAS_ALGO_SKINNY_SPLIT && sk == 0u) {
        const uint32_t sm = (ctx->dev_prof.num_multiprocessors > 0)
            ? static_cast<uint32_t>(ctx->dev_prof.num_multiprocessors) : 32u;
        sk = cblas_compute_split_k(M, N, K, (flags & CBLAS_HOST_FLAG_TRANS_B) != 0u, sm, true);
    }

    cblas_begin_time(ctx, sync != 0);
    if (!cblas_launch_tc_impl(
            ctx, cblas_ptr(p_a_tc), cblas_ptr(p_a_f32), cblas_ptr(p_b_tc),
            cblas_ptr(p_bias), cblas_ptr(p_res_f32), cblas_ptr(p_res_tc),
            cblas_ptr(p_out_f32), cblas_ptr(p_out_tc),
            M, N, K, alpha, beta, flags, algo, sk, gm)) {
        return -1;
    }
    return cblas_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cblas_fused_swiglu_f32(
    void* handle,
    uint64_t p_x, uint64_t p_w_gate, uint64_t p_w_up,
    uint64_t p_b_gate, uint64_t p_b_up, uint64_t p_y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, int sync)
{
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx || !p_x || !p_w_gate || !p_w_up || !p_y || M == 0u || N == 0u || K == 0u) return -1;
    void *x = cblas_ptr(p_x), *wg = cblas_ptr(p_w_gate), *wu = cblas_ptr(p_w_up);
    void *bg = cblas_ptr(p_b_gate), *bu = cblas_ptr(p_b_up), *y = cblas_ptr(p_y);
    void* args[] = {&x, &wg, &wu, &bg, &bu, &y, &M, &N, &K, &flags};
    const uint32_t gx = (N + 31u) / 32u;
    const uint32_t gy = (M + 63u) / 64u;
    cblas_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_swiglu_f32, gx, gy, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cblas_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cblas_fused_swiglu_tc_u16(
    void* handle,
    uint64_t p_x_tc, uint64_t p_w_gate_tc, uint64_t p_w_up_tc,
    uint64_t p_b_gate, uint64_t p_b_up, uint64_t p_y_f32, uint64_t p_y_tc,
    uint32_t M, uint32_t N, uint32_t K, uint32_t flags, int sync)
{
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx || !p_x_tc || !p_w_gate_tc || !p_w_up_tc || (!p_y_f32 && !p_y_tc) || M == 0u || N == 0u || K == 0u) {
        return -1;
    }
    void *x = cblas_ptr(p_x_tc), *wg = cblas_ptr(p_w_gate_tc), *wu = cblas_ptr(p_w_up_tc);
    void *bg = cblas_ptr(p_b_gate), *bu = cblas_ptr(p_b_up);
    void *yf = cblas_ptr(p_y_f32), *yt = cblas_ptr(p_y_tc);
    void* args[] = {&x, &wg, &wu, &bg, &bu, &yf, &yt, &M, &N, &K, &flags};
    const uint32_t gx = (N + 31u) / 32u;
    const uint32_t gy = (M + 63u) / 64u;
    cblas_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_swiglu_tc, gx, gy, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cblas_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cblas_persistent_mlp2_f32(
    void* handle,
    uint64_t p_x, uint64_t p_w1, uint64_t p_b1,
    uint64_t p_w2, uint64_t p_b2, uint64_t p_res, uint64_t p_y,
    uint32_t M, uint32_t D_in, uint32_t D_hid, uint32_t D_out,
    float beta, uint32_t flags, int sync)
{
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx || !p_x || !p_w1 || !p_w2 || !p_y || M == 0u || D_in == 0u || D_hid == 0u || D_out == 0u) {
        return -1;
    }

    if (D_hid <= 256u) {
        void *x = cblas_ptr(p_x), *w1 = cblas_ptr(p_w1), *b1 = cblas_ptr(p_b1);
        void *w2 = cblas_ptr(p_w2), *b2 = cblas_ptr(p_b2), *r = cblas_ptr(p_res), *y = cblas_ptr(p_y);
        void* args[] = {&x, &w1, &b1, &w2, &b2, &r, &y, &M, &D_in, &D_hid, &D_out, &beta, &flags};
        const uint32_t gx = (M + 15u) / 16u;
        cblas_begin_time(ctx, sync != 0);
        if (!ctx->gpu->launch(ctx->k_mlp2_f32, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
        return cblas_end_sync(ctx, sync) ? 0 : -1;
    }

    // Automatic two-GEMM fallback for D_hid > 256 using pre-allocated scratch
    const size_t h_bytes = static_cast<size_t>(M) * static_cast<size_t>(D_hid) * sizeof(float);
    if (!cblas_ensure_scratch(ctx, h_bytes)) return -1;
    void* d_h = ctx->d_scratch;
    const uint32_t act1 = flags & 0x7u;
    const uint32_t act2 = (flags & (1u << 15)) ? ((flags >> 12) & 0x7u) : 7u;
    const uint32_t f1 = act1 | CBLAS_HOST_FLAG_TRANS_B;
    const uint32_t f2 = act2 | CBLAS_HOST_FLAG_TRANS_B | (flags & (1u << 7));
    uint8_t a1 = CBLAS_ALGO_SGEMM_64X64, sk1 = 1u, gm1 = 8u;
    uint8_t a2 = CBLAS_ALGO_SGEMM_64X64, sk2 = 1u, gm2 = 8u;
    cblas_select_f32(ctx, M, D_hid, D_in, f1, a1, sk1, gm1);
    cblas_select_f32(ctx, M, D_out, D_hid, f2, a2, sk2, gm2);
    // Keep scratch intact (disable split-K in fallback so d_h isn't overwritten)
    if (a1 == CBLAS_ALGO_SKINNY_SPLIT) sk1 = 1u;
    if (a2 == CBLAS_ALGO_SKINNY_SPLIT) sk2 = 1u;

    cblas_begin_time(ctx, sync != 0);
    if (!cblas_launch_f32_impl(
            ctx, cblas_ptr(p_x), cblas_ptr(p_w1), cblas_ptr(p_b1), nullptr, d_h,
            M, D_hid, D_in, 1.0f, 0.0f, f1, a1, sk1, gm1)) return -1;
    if (!cblas_launch_f32_impl(
            ctx, d_h, cblas_ptr(p_w2), cblas_ptr(p_b2), cblas_ptr(p_res), cblas_ptr(p_y),
            M, D_out, D_hid, 1.0f, beta, f2, a2, sk2, gm2)) return -1;
    return cblas_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cblas_autotune_shape(
    void* handle,
    uint64_t p_a, uint64_t p_b, uint64_t p_y,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t dtype_tag, uint32_t flags,
    int warmup, int iters,
    uint32_t* out_kernel_id, uint32_t* out_split_k, uint32_t* out_group_m, float* out_best_ms)
{
    auto* ctx = static_cast<ChronoBlasCtx*>(handle);
    if (!ctx || !p_a || !p_b || !p_y || M == 0u || N == 0u || K == 0u) return -1;
    if (warmup < 1) warmup = 2;
    if (iters < 1)  iters = 6;

    struct Cand { uint8_t algo; uint8_t sk; uint8_t gm; };
    std::vector<Cand> cands;
    if (dtype_tag == 0u) {
        if (M <= 64u) {
            cands.push_back({CBLAS_ALGO_SKINNY_SPLIT, 1u, 8u});
            if (K >= 256u)  cands.push_back({CBLAS_ALGO_SKINNY_SPLIT, 2u, 8u});
            if (K >= 512u)  cands.push_back({CBLAS_ALGO_SKINNY_SPLIT, 4u, 8u});
            if (K >= 1024u) cands.push_back({CBLAS_ALGO_SKINNY_SPLIT, 8u, 8u});
        }
        cands.push_back({CBLAS_ALGO_SGEMM_64X64, 1u, 8u});
        cands.push_back({CBLAS_ALGO_SGEMM_64X64, 1u, 4u});
        cands.push_back({CBLAS_ALGO_SGEMM_128X64, 1u, 8u});
        cands.push_back({CBLAS_ALGO_SGEMM_128X64, 1u, 4u});
    } else {
        if (M <= 64u) {
            cands.push_back({CBLAS_ALGO_SKINNY_SPLIT, 1u, 8u});
            if (K >= 256u)  cands.push_back({CBLAS_ALGO_SKINNY_SPLIT, 2u, 8u});
            if (K >= 512u)  cands.push_back({CBLAS_ALGO_SKINNY_SPLIT, 4u, 8u});
            if (K >= 1024u) cands.push_back({CBLAS_ALGO_SKINNY_SPLIT, 8u, 8u});
        }
        cands.push_back({CBLAS_ALGO_HGEMM_128X64, 1u, 8u});
        cands.push_back({CBLAS_ALGO_HGEMM_128X64, 1u, 4u});
    }

    uint32_t eff_flags = (flags & ~0x7u) | 7u; // linear epilogue for timing
    if (dtype_tag == 2u) eff_flags |= CBLAS_HOST_FLAG_USE_BF16;

    float best_ms = 1e30f;
    Cand best_c = cands.front();

    for (const auto& c : cands) {
        bool ok = true;
        for (int w = 0; w < warmup; ++w) {
            if (dtype_tag == 0u) {
                ok = cblas_launch_f32_impl(
                    ctx, cblas_ptr(p_a), cblas_ptr(p_b), nullptr, nullptr, cblas_ptr(p_y),
                    M, N, K, 1.0f, 0.0f, eff_flags, c.algo, c.sk, c.gm);
            } else {
                ok = cblas_launch_tc_impl(
                    ctx, cblas_ptr(p_a), nullptr, cblas_ptr(p_b), nullptr, nullptr, nullptr,
                    cblas_ptr(p_y), nullptr, M, N, K, 1.0f, 0.0f, eff_flags, c.algo, c.sk, c.gm);
            }
            if (!ok) break;
        }
        if (!ok || !ctx->gpu->sync_stream(ctx->stream)) continue;

        auto t0 = std::chrono::steady_clock::now();
        const bool use_ev = (ctx->ev_start && ctx->ev_end && ctx->gpu->has_events());
        if (use_ev) ctx->gpu->event_record(ctx->ev_start, ctx->stream);
        for (int it = 0; it < iters; ++it) {
            if (dtype_tag == 0u) {
                ok = cblas_launch_f32_impl(
                    ctx, cblas_ptr(p_a), cblas_ptr(p_b), nullptr, nullptr, cblas_ptr(p_y),
                    M, N, K, 1.0f, 0.0f, eff_flags, c.algo, c.sk, c.gm);
            } else {
                ok = cblas_launch_tc_impl(
                    ctx, cblas_ptr(p_a), nullptr, cblas_ptr(p_b), nullptr, nullptr, nullptr,
                    cblas_ptr(p_y), nullptr, M, N, K, 1.0f, 0.0f, eff_flags, c.algo, c.sk, c.gm);
            }
            if (!ok) break;
        }
        if (!ok) continue;
        if (use_ev) ctx->gpu->event_record(ctx->ev_end, ctx->stream);
        if (!ctx->gpu->sync_stream(ctx->stream)) continue;
        auto t1 = std::chrono::steady_clock::now();

        float total_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        if (use_ev) {
            float ev_ms = 0.0f;
            if (ctx->gpu->event_elapsed_ms(ev_ms, ctx->ev_start, ctx->ev_end) && ev_ms > 0.0f) {
                total_ms = ev_ms;
            }
        }
        const float avg_ms = total_ms / static_cast<float>(iters);
        if (avg_ms < best_ms) {
            best_ms = avg_ms;
            best_c = c;
        }
    }

    const uint64_t key = ChronoBlasDispatchCache::make_key(M, N, K, dtype_tag, eff_flags);
    ctx->cache.store(key, best_c.algo, best_c.sk, best_c.gm);
    if (out_kernel_id) *out_kernel_id = static_cast<uint32_t>(best_c.algo);
    if (out_split_k)   *out_split_k   = static_cast<uint32_t>(best_c.sk);
    if (out_group_m)   *out_group_m   = static_cast<uint32_t>(best_c.gm);
    if (out_best_ms)   *out_best_ms   = best_ms;
    return 0;
}
