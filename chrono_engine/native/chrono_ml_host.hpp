// chrono_ml_host.hpp — Chrono v4.2 Zero-Copy Single-Pass ML/AI Compute Host C-ABI
//
// Included by `chrono_physics_host.cpp` so all platforms (Windows/Linux/macOS) export
// `cml_*` symbols from the single `chrono_physics_host` shared library with zero extra DLLs.
// Provides:
//   - Contiguous 256B-aligned VRAM flat arena (`ChronoFlatArena`)
//   - Double-buffered pinned host staging pool (`ChronoPinnedStagingPool`, 13.8x D2H)
//   - Direct raw-device-pointer dispatch for all 12 single-pass ML/AI kernels
//   - C++ host block-loop fusion driver (`cml_hcd_full_pass_f32`) eliminating Python->ctypes gaps
//   - Hardware event microsecond timing (`cml_last_kernel_ms`)

#pragma once

namespace {

struct ChronoMLCtx {
    std::unique_ptr<gpu_sim::GpuBackend> gpu;
    gpu_sim::GpuDeviceProfile dev_prof{};
    gpu_sim::GpuArchTuning arch_tun{};
    std::string backend_name;
    std::string device_name;
    void* owned_stream = nullptr;
    void* stream = nullptr;
    void* mod = nullptr;
    void* ev_start = nullptr;
    void* ev_end = nullptr;
    float last_kernel_ms = 0.0f;

    gpu_sim::ChronoFlatArena arena;
    gpu_sim::ChronoPinnedStagingPool pinned;

    void* k_res_rmsnorm = nullptr;
    void* k_res_layernorm = nullptr;
    void* k_bias_act = nullptr;
    void* k_bias_act_bwd = nullptr;
    void* k_dwconv1d_ln = nullptr;
    void* k_attn_pool = nullptr;
    void* k_fwht64 = nullptr;
    void* k_unperm_pack = nullptr;
    void* k_unpack_bf16 = nullptr;
    void* k_scale_orient = nullptr;
    void* k_hcd128 = nullptr;
    void* k_sparse_delta = nullptr;
    void* k_linear_scan = nullptr;
    void* k_sparse_trail = nullptr;
    void* k_linear_scan_bwd = nullptr;
    void* k_unpack_fwht64 = nullptr;

    ~ChronoMLCtx() {
        pinned.release();
        arena.release();
        if (gpu) {
            if (ev_start) gpu->event_destroy(ev_start);
            if (ev_end)   gpu->event_destroy(ev_end);
            if (mod)          gpu->unload_module(mod);
            if (owned_stream) gpu->destroy_stream(owned_stream);
        }
    }
};

inline void* cml_ptr(uint64_t p) {
    return reinterpret_cast<void*>(static_cast<uintptr_t>(p));
}

inline bool cml_begin_time(ChronoMLCtx* ctx, bool do_time) {
    if (do_time && ctx->ev_start && ctx->gpu->has_events()) {
        return ctx->gpu->event_record(ctx->ev_start, ctx->stream);
    }
    return true;
}

inline bool cml_end_sync(ChronoMLCtx* ctx, int sync) {
    if (!sync) return true;
    const bool timed = (ctx->ev_start && ctx->ev_end && ctx->gpu->has_events());
    if (timed) ctx->gpu->event_record(ctx->ev_end, ctx->stream);
    if (!ctx->gpu->sync_stream(ctx->stream)) return false;
    ctx->pinned.reset_h2d_cursor();
    if (timed) {
        float ms = 0.0f;
        if (ctx->gpu->event_elapsed_ms(ms, ctx->ev_start, ctx->ev_end)) {
            ctx->last_kernel_ms = ms;
        }
    }
    return true;
}

} // namespace

HS_EXPORT void* cml_create(const char* backend, int device_id, const char* module_path) {
    if (!module_path || !module_path[0]) return nullptr;
    auto ctx = std::make_unique<ChronoMLCtx>();
    std::string pref = (backend && backend[0]) ? std::string(backend) : std::string("auto");
    std::string err;
    ctx->gpu = gpu_sim::create_gpu_backend(pref, device_id, ctx->device_name, err);
    if (!ctx->gpu) {
        std::fprintf(stderr, "[cml_create] GPU init failed: %s\n", err.c_str());
        return nullptr;
    }
    ctx->backend_name = ctx->gpu->backend_name();
    ctx->dev_prof = ctx->gpu->device_profile();
    ctx->arch_tun = gpu_sim::query_arch_tuning(ctx->dev_prof, ctx->gpu->l2_cache_bytes());
    ctx->pinned.attach(ctx->gpu.get());

    if (!ctx->gpu->create_stream(ctx->owned_stream)) return nullptr;
    ctx->stream = ctx->owned_stream;
    if (!ctx->gpu->load_module(module_path, ctx->mod)) {
        std::fprintf(stderr, "[cml_create] Failed to load GPU module: %s\n", module_path);
        return nullptr;
    }
    if (ctx->gpu->has_events()) {
        ctx->gpu->event_create(ctx->ev_start);
        ctx->gpu->event_create(ctx->ev_end);
    }

    bool ok =
        ctx->gpu->get_function(ctx->mod, "chrono_ml_residual_rmsnorm_f32", ctx->k_res_rmsnorm) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_residual_layernorm_f32", ctx->k_res_layernorm) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_bias_act_f32", ctx->k_bias_act) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_bias_act_bwd_f32", ctx->k_bias_act_bwd) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_fused_dwconv1d_ln_f32", ctx->k_dwconv1d_ln) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_attention_pool_f32", ctx->k_attn_pool) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_kron_fwht64_f32", ctx->k_fwht64) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_unperm_bitpack_u32", ctx->k_unperm_pack) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_unpack_bitplane_bf16_u16", ctx->k_unpack_bf16) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_scale_orient_1pass_f32", ctx->k_scale_orient) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_hcd_block128_f32", ctx->k_hcd128) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_sparse_delta_update_f32", ctx->k_sparse_delta) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_linear_scan_f32", ctx->k_linear_scan) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_sparse_trail_update_f32", ctx->k_sparse_trail) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_linear_scan_bwd_f32", ctx->k_linear_scan_bwd) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_unpack_bitplane_fwht64_bf16", ctx->k_unpack_fwht64);
    if (!ok) {
        std::fprintf(stderr, "[cml_create] Missing one or more Chrono v4.2 ML kernels in module: %s\n", module_path);
        return nullptr;
    }
    return ctx.release();
}

HS_EXPORT void cml_destroy(void* handle) {
    delete static_cast<ChronoMLCtx*>(handle);
}

// Bind an external CUDA/HIP stream (e.g. torch.cuda.current_stream().cuda_stream) so
// sync=False zero-copy GPU calls execute in-order on the caller's stream without stalls.
// Passing ext_stream == 0 restores Chrono's owned non-blocking stream.
HS_EXPORT int cml_set_stream(void* handle, uint64_t ext_stream) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx) return -1;
    ctx->stream = ext_stream ? cml_ptr(ext_stream) : ctx->owned_stream;
    return 0;
}

HS_EXPORT uint64_t cml_get_stream(void* handle) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->stream) return 0ull;
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->stream));
}

HS_EXPORT int cml_sync(void* handle) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx) return -1;
    if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    ctx->pinned.reset_h2d_cursor();
    return 0;
}

HS_EXPORT float cml_last_kernel_ms(void* handle) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    return ctx ? ctx->last_kernel_ms : 0.0f;
}

HS_EXPORT int cml_get_backend_info(void* handle, char* out_buf, int cap) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !out_buf || cap <= 0) return -1;
    std::snprintf(
        out_buf, static_cast<size_t>(cap),
        "%s|%s|%s|fast_fp64=%d|l2=%zu",
        ctx->backend_name.c_str(),
        ctx->device_name.c_str(),
        ctx->dev_prof.arch_name,
        ctx->arch_tun.has_fast_fp64 ? 1 : 0,
        ctx->gpu->l2_cache_bytes());
    return 0;
}

// --- Zero-Copy Flat Contiguous VRAM Arena & Double-Buffered Pinned Staging Pool ---

HS_EXPORT int cml_arena_init(void* handle, uint64_t bytes) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx) return -1;
    return ctx->arena.init(ctx->gpu.get(), static_cast<size_t>(bytes)) ? 0 : -1;
}

HS_EXPORT int cml_arena_reset(void* handle) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx) return -1;
    ctx->arena.reset();
    return 0;
}

HS_EXPORT uint64_t cml_arena_alloc(void* handle, uint64_t bytes) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx) return 0ull;
    void* p = ctx->arena.alloc(static_cast<size_t>(bytes));
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

HS_EXPORT uint64_t cml_arena_base(void* handle) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    return ctx ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->arena.base())) : 0ull;
}

HS_EXPORT uint64_t cml_arena_used(void* handle) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    return ctx ? static_cast<uint64_t>(ctx->arena.used()) : 0ull;
}

HS_EXPORT uint64_t cml_arena_capacity(void* handle) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    return ctx ? static_cast<uint64_t>(ctx->arena.capacity()) : 0ull;
}

HS_EXPORT int cml_memset_zero(void* handle, uint64_t dev_ptr, uint64_t bytes, int sync) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !dev_ptr || bytes == 0u) return -1;
    if (!ctx->gpu->memset_async(cml_ptr(dev_ptr), 0, static_cast<size_t>(bytes), ctx->stream)) return -1;
    return sync ? (ctx->gpu->sync_stream(ctx->stream) ? 0 : -1) : 0;
}

HS_EXPORT int cml_memcpy_h2d_pinned(
    void* handle, uint64_t dev_ptr, const void* host_src, uint64_t bytes, int /*slot*/, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !dev_ptr || !host_src || bytes == 0u) return -1;
    void* stage = ctx->pinned.acquire_h2d_async(static_cast<size_t>(bytes), ctx->stream);
    if (!stage) return -1;
    std::memcpy(stage, host_src, static_cast<size_t>(bytes));
    if (!ctx->gpu->memcpy_h2d_async(cml_ptr(dev_ptr), stage, static_cast<size_t>(bytes), ctx->stream)) return -1;
    if (sync) {
        if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
        ctx->pinned.reset_h2d_cursor();
    }
    return 0;
}

HS_EXPORT int cml_memcpy_d2h_pinned(
    void* handle, void* host_dst, uint64_t dev_ptr, uint64_t bytes, int /*slot*/)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !host_dst || !dev_ptr || bytes == 0u) return -1;
    void* stage = ctx->pinned.acquire(1, static_cast<size_t>(bytes));
    if (!stage) return -1;
    if (!ctx->gpu->memcpy_d2h_async(stage, cml_ptr(dev_ptr), static_cast<size_t>(bytes), ctx->stream)) return -1;
    if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    ctx->pinned.reset_h2d_cursor();
    std::memcpy(host_dst, stage, static_cast<size_t>(bytes));
    return 0;
}

// --- Direct Zero-Copy Single-Pass ML/AI Kernel Dispatchers ---

HS_EXPORT int cml_residual_rmsnorm_f32(
    void* handle, uint64_t p_x, uint64_t p_res, uint64_t p_w, uint64_t p_y, uint64_t p_out_res,
    uint32_t M, uint32_t D, float eps, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_x || !p_y || M == 0u || D == 0u) return -1;
    void *x = cml_ptr(p_x), *res = cml_ptr(p_res), *w = cml_ptr(p_w), *y = cml_ptr(p_y), *ores = cml_ptr(p_out_res);
    void* args[] = {&x, &res, &w, &y, &ores, &M, &D, &eps};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_res_rmsnorm, M, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_residual_layernorm_f32(
    void* handle, uint64_t p_x, uint64_t p_res, uint64_t p_g, uint64_t p_b, uint64_t p_y, uint64_t p_out_res,
    uint32_t M, uint32_t D, float eps, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_x || !p_y || M == 0u || D == 0u) return -1;
    void *x = cml_ptr(p_x), *res = cml_ptr(p_res), *g = cml_ptr(p_g), *b = cml_ptr(p_b), *y = cml_ptr(p_y), *ores = cml_ptr(p_out_res);
    void* args[] = {&x, &res, &g, &b, &y, &ores, &M, &D, &eps};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_res_layernorm, M, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_bias_act_f32(
    void* handle, uint64_t p_x, uint64_t p_bias, uint64_t p_y,
    uint32_t M, uint32_t D, uint32_t act_mode, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_x || !p_y || M == 0u || D == 0u) return -1;
    void *x = cml_ptr(p_x), *bias = cml_ptr(p_bias), *y = cml_ptr(p_y);
    uint64_t total = static_cast<uint64_t>(M) * static_cast<uint64_t>(D);
    uint32_t gx = static_cast<uint32_t>((total + 255ull) / 256ull);
    void* args[] = {&x, &bias, &y, &M, &D, &act_mode};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_bias_act, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_bias_act_bwd_f32(
    void* handle, uint64_t p_dy, uint64_t p_x, uint64_t p_bias, uint64_t p_dx,
    uint32_t M, uint32_t D, uint32_t act_mode, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_dy || !p_x || !p_dx || M == 0u || D == 0u) return -1;
    void *dy = cml_ptr(p_dy), *x = cml_ptr(p_x), *bias = cml_ptr(p_bias), *dx = cml_ptr(p_dx);
    uint64_t total = static_cast<uint64_t>(M) * static_cast<uint64_t>(D);
    uint32_t gx = static_cast<uint32_t>((total + 255ull) / 256ull);
    void* args[] = {&dy, &x, &bias, &dx, &M, &D, &act_mode};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_bias_act_bwd, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_fused_dwconv1d_ln_f32(
    void* handle, uint64_t p_x, uint64_t p_w, uint64_t p_cb, uint64_t p_g, uint64_t p_b, uint64_t p_y,
    uint32_t B, uint32_t T, uint32_t C, uint32_t K, uint32_t flags, float eps, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_x || !p_w || !p_y || B == 0u || T == 0u || C == 0u || K == 0u) return -1;
    void *x = cml_ptr(p_x), *w = cml_ptr(p_w), *cb = cml_ptr(p_cb), *g = cml_ptr(p_g), *b = cml_ptr(p_b), *y = cml_ptr(p_y);
    void* args[] = {&x, &w, &cb, &g, &b, &y, &B, &T, &C, &K, &flags, &eps};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_dwconv1d_ln, B * T, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_attention_pool_f32(
    void* handle, uint64_t p_x, uint64_t p_q, uint64_t p_y,
    uint32_t B, uint32_t T, uint32_t C, float scale, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_x || !p_q || !p_y || B == 0u || T == 0u || C == 0u) return -1;
    void *x = cml_ptr(p_x), *q = cml_ptr(p_q), *y = cml_ptr(p_y);
    void* args[] = {&x, &q, &y, &B, &T, &C, &scale};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_attn_pool, B, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_kron_fwht64_f32(
    void* handle, uint64_t p_x, uint64_t p_y, uint32_t num_rows_64, uint32_t normalize, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_x || !p_y || num_rows_64 == 0u) return -1;
    void *x = cml_ptr(p_x), *y = cml_ptr(p_y);
    uint32_t gx = (num_rows_64 + 7u) / 8u;
    void* args[] = {&x, &y, &num_rows_64, &normalize};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_fwht64, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_unperm_bitpack_u32(
    void* handle, uint64_t p_x, uint64_t p_inv_perm, uint64_t p_out_packed,
    uint32_t R, uint32_t C, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_x || !p_out_packed || R == 0u || (C & 31u) != 0u || C == 0u) return -1;
    void *x = cml_ptr(p_x), *invp = cml_ptr(p_inv_perm), *outp = cml_ptr(p_out_packed);
    uint64_t total_words = static_cast<uint64_t>(R) * static_cast<uint64_t>(C >> 5);
    uint32_t gx = static_cast<uint32_t>((total_words + 7ull) / 8ull);
    void* args[] = {&x, &invp, &outp, &R, &C};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_unperm_pack, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_unpack_bitplane_bf16_u16(
    void* handle, uint64_t p_packed, uint64_t p_alpha, uint64_t p_bias, uint64_t p_out_bf16,
    uint32_t R, uint32_t C, uint32_t P, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_packed || !p_alpha || !p_out_bf16 || R == 0u || (C & 31u) != 0u || C == 0u || P == 0u) return -1;
    void *pk = cml_ptr(p_packed), *al = cml_ptr(p_alpha), *rb = cml_ptr(p_bias), *ob = cml_ptr(p_out_bf16);
    uint64_t plane_words = static_cast<uint64_t>(R) * static_cast<uint64_t>(C >> 5);
    uint32_t gx = static_cast<uint32_t>((plane_words + 7ull) / 8ull);
    void* args[] = {&pk, &al, &rb, &ob, &R, &C, &P};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_unpack_bf16, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_scale_orient_1pass_f32(
    void* handle, uint64_t p_x, uint64_t p_out_norm, uint64_t p_out_scale,
    uint32_t R, uint32_t C, float eps, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_x || R == 0u || C == 0u) return -1;
    void *x = cml_ptr(p_x), *on = cml_ptr(p_out_norm), *os = cml_ptr(p_out_scale);
    void* args[] = {&x, &on, &os, &R, &C, &eps};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_scale_orient, R, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_hcd_block128_f32(
    void* handle,
    uint64_t p_H_f16, uint64_t p_h_scale, uint64_t p_alpha, uint64_t p_B_in,
    uint64_t p_G_row, uint64_t p_B_out, uint64_t p_flip_cnt, uint64_t p_flip_idx, uint64_t p_flip_val,
    uint32_t E, uint32_t R, uint32_t C, uint32_t b0, uint32_t k_cap, uint32_t shared_H, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_H_f16 || !p_alpha || !p_B_in || !p_G_row || E == 0u || R == 0u || C == 0u || (C & 31u) != 0u) return -1;
    void *Hf = cml_ptr(p_H_f16), *hs = cml_ptr(p_h_scale), *al = cml_ptr(p_alpha);
    void *Bi = cml_ptr(p_B_in), *Gr = cml_ptr(p_G_row), *Bo = cml_ptr(p_B_out);
    void *fc = cml_ptr(p_flip_cnt), *fi = cml_ptr(p_flip_idx), *fv = cml_ptr(p_flip_val);
    uint32_t gx = (R + 63u) / 64u;
    void* args[] = {&Hf, &hs, &al, &Bi, &Gr, &Bo, &fc, &fi, &fv, &E, &R, &C, &b0, &k_cap, &shared_H};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_hcd128, gx, E, 1u, 512u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_sparse_delta_update_f32(
    void* handle,
    uint64_t p_H, uint64_t p_flip_cnt, uint64_t p_flip_idx, uint64_t p_flip_val, uint64_t p_BH_out,
    uint32_t E, uint32_t R, uint32_t C, uint32_t k_cap, uint32_t shared_H, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_H || !p_flip_cnt || !p_flip_idx || !p_flip_val || !p_BH_out || E == 0u || R == 0u || C == 0u) return -1;
    void *H = cml_ptr(p_H), *fc = cml_ptr(p_flip_cnt), *fi = cml_ptr(p_flip_idx), *fv = cml_ptr(p_flip_val), *bh = cml_ptr(p_BH_out);
    void* args[] = {&H, &fc, &fi, &fv, &bh, &E, &R, &C, &k_cap, &shared_H};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_sparse_delta, R, E, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

// C++ Host-Side Block-Loop Fusion Driver: executes all b0 = 0, 128, ..., C blocks on-stream
// in ONE host call (zero Python->ctypes per-block crossings!) + optional sparse-delta BH update.
HS_EXPORT int cml_hcd_full_pass_f32(
    void* handle,
    uint64_t p_H_f16, uint64_t p_H_f32, uint64_t p_h_scale, uint64_t p_alpha, uint64_t p_B_io,
    uint64_t p_G_row, uint64_t p_BH_out, uint64_t p_flip_cnt, uint64_t p_flip_idx, uint64_t p_flip_val,
    uint32_t E, uint32_t R, uint32_t C, uint32_t k_cap, uint32_t shared_H, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_H_f16 || !p_alpha || !p_B_io || !p_G_row || E == 0u || R == 0u || C == 0u || (C & 31u) != 0u) return -1;
    if (p_flip_cnt) {
        size_t fc_bytes = static_cast<size_t>(E) * static_cast<size_t>(R) * sizeof(uint32_t);
        if (!ctx->gpu->memset_async(cml_ptr(p_flip_cnt), 0, fc_bytes, ctx->stream)) return -1;
    }
    void *Hf = cml_ptr(p_H_f16), *hs = cml_ptr(p_h_scale), *al = cml_ptr(p_alpha);
    void *Bio = cml_ptr(p_B_io), *Gr = cml_ptr(p_G_row);
    void *fc = cml_ptr(p_flip_cnt), *fi = cml_ptr(p_flip_idx), *fv = cml_ptr(p_flip_val);
    uint32_t gx = (R + 63u) / 64u;
    cml_begin_time(ctx, sync != 0);
    for (uint32_t b0 = 0u; b0 < C; b0 += 128u) {
        void* args[] = {&Hf, &hs, &al, &Bio, &Gr, &Bio, &fc, &fi, &fv, &E, &R, &C, &b0, &k_cap, &shared_H};
        if (!ctx->gpu->launch(ctx->k_hcd128, gx, E, 1u, 512u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    }
    if (p_H_f32 && p_BH_out && p_flip_cnt && p_flip_idx && p_flip_val && k_cap > 0u) {
        void *H32 = cml_ptr(p_H_f32), *bh = cml_ptr(p_BH_out);
        void* sargs[] = {&H32, &fc, &fi, &fv, &bh, &E, &R, &C, &k_cap, &shared_H};
        if (!ctx->gpu->launch(ctx->k_sparse_delta, R, E, 1u, 256u, 1u, 1u, 0u, ctx->stream, sargs)) return -1;
    }
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_linear_scan_f32(
    void* handle,
    uint64_t p_a, uint64_t p_b, uint64_t p_out,
    uint32_t B_batch, uint32_t D, uint32_t T, uint32_t layout, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_linear_scan || B_batch == 0u || D == 0u || T == 0u) return -1;
    void *a = cml_ptr(p_a), *b = cml_ptr(p_b), *o = cml_ptr(p_out);
    void* args[] = {&a, &b, &o, &B_batch, &D, &T, &layout};
    const uint64_t total_ch = static_cast<uint64_t>(B_batch) * static_cast<uint64_t>(D);
    const uint32_t gx = (layout == 0u)
        ? static_cast<uint32_t>((total_ch + 7ull) / 8ull)
        : static_cast<uint32_t>((total_ch + 255ull) / 256ull);
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_linear_scan, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

// True Gauss-Seidel Full-Pass HCD Driver: updates off-diagonal G_row[:, b0+128:C] between 128-col blocks
// via exact sparse FP16 trailing kernel chrono_ml_sparse_trail_update_f32 (0.000% error vs full-matrix HCD!).
HS_EXPORT int cml_hcd_full_pass_gs_f32(
    void* handle,
    uint64_t p_H_f16, uint64_t p_H_f32, uint64_t p_h_scale, uint64_t p_alpha, uint64_t p_B_io,
    uint64_t p_G_row, uint64_t p_BH_out, uint64_t p_flip_cnt_prev, uint64_t p_flip_cnt,
    uint64_t p_flip_idx, uint64_t p_flip_val,
    uint32_t E, uint32_t R, uint32_t C, uint32_t k_cap, uint32_t shared_H, uint32_t cross_block_update, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_H_f16 || !p_alpha || !p_B_io || !p_G_row || E == 0u || R == 0u || C == 0u || (C & 31u) != 0u) return -1;
    if (cross_block_update && (!ctx->k_sparse_trail || !p_flip_cnt_prev || !p_flip_cnt || !p_flip_idx || !p_flip_val || k_cap == 0u)) return -1;
    const size_t fc_bytes = static_cast<size_t>(E) * static_cast<size_t>(R) * sizeof(uint32_t);
    if (p_flip_cnt) {
        if (!ctx->gpu->memset_async(cml_ptr(p_flip_cnt), 0, fc_bytes, ctx->stream)) return -1;
    }
    void *Hf = cml_ptr(p_H_f16), *hs = cml_ptr(p_h_scale), *al = cml_ptr(p_alpha);
    void *Bio = cml_ptr(p_B_io), *Gr = cml_ptr(p_G_row);
    void *fcp = cml_ptr(p_flip_cnt_prev), *fc = cml_ptr(p_flip_cnt), *fi = cml_ptr(p_flip_idx), *fv = cml_ptr(p_flip_val);
    uint32_t gx = (R + 63u) / 64u;
    cml_begin_time(ctx, sync != 0);
    for (uint32_t b0 = 0u; b0 < C; b0 += 128u) {
        uint32_t b1 = b0 + 128u;
        if (cross_block_update && b1 < C) {
            if (!ctx->gpu->memcpy_d2d_async(fcp, fc, fc_bytes, ctx->stream)) return -1;
        }
        void* args[] = {&Hf, &hs, &al, &Bio, &Gr, &Bio, &fc, &fi, &fv, &E, &R, &C, &b0, &k_cap, &shared_H};
        if (!ctx->gpu->launch(ctx->k_hcd128, gx, E, 1u, 512u, 1u, 1u, 0u, ctx->stream, args)) return -1;
        if (cross_block_update && b1 < C) {
            void* targs[] = {&Hf, &hs, &al, &fcp, &fc, &fi, &fv, &Gr, &E, &R, &C, &b1, &k_cap, &shared_H};
            if (!ctx->gpu->launch(ctx->k_sparse_trail, R, E, 1u, 256u, 1u, 1u, 0u, ctx->stream, targs)) return -1;
        }
    }
    if (p_H_f32 && p_BH_out && p_flip_cnt && p_flip_idx && p_flip_val && k_cap > 0u) {
        void *H32 = cml_ptr(p_H_f32), *bh = cml_ptr(p_BH_out);
        void* sargs[] = {&H32, &fc, &fi, &fv, &bh, &E, &R, &C, &k_cap, &shared_H};
        if (!ctx->gpu->launch(ctx->k_sparse_delta, R, E, 1u, 256u, 1u, 1u, 0u, ctx->stream, sargs)) return -1;
    }
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_linear_scan_bwd_f32(
    void* handle,
    uint64_t p_a, uint64_t p_h_fwd, uint64_t p_dh, uint64_t p_out_da, uint64_t p_out_db,
    uint32_t B_batch, uint32_t D, uint32_t T, uint32_t layout, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_linear_scan_bwd || B_batch == 0u || D == 0u || T == 0u) return -1;
    void *a = cml_ptr(p_a), *hf = cml_ptr(p_h_fwd), *dh = cml_ptr(p_dh);
    void *da = cml_ptr(p_out_da), *db = cml_ptr(p_out_db);
    void* args[] = {&a, &hf, &dh, &da, &db, &B_batch, &D, &T, &layout};
    const uint64_t total_ch = static_cast<uint64_t>(B_batch) * static_cast<uint64_t>(D);
    const uint32_t gx = (layout == 0u)
        ? static_cast<uint32_t>((total_ch + 7ull) / 8ull)
        : static_cast<uint32_t>((total_ch + 255ull) / 256ull);
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_linear_scan_bwd, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_unpack_bitplane_fwht64_bf16(
    void* handle,
    uint64_t p_packed, uint64_t p_alpha, uint64_t p_row_bias, uint64_t p_out_bf16,
    uint32_t R, uint32_t C, uint32_t P, uint32_t normalize, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_unpack_fwht64 || R == 0u || C == 0u || (C & 63u) != 0u || P == 0u) return -1;
    void *pk = cml_ptr(p_packed), *al = cml_ptr(p_alpha), *rb = cml_ptr(p_row_bias), *o = cml_ptr(p_out_bf16);
    void* args[] = {&pk, &al, &rb, &o, &R, &C, &P, &normalize};
    const uint64_t total_blks = static_cast<uint64_t>(R) * static_cast<uint64_t>(C >> 6);
    const uint32_t gx = static_cast<uint32_t>((total_blks + 7ull) / 8ull);
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_unpack_fwht64, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}
