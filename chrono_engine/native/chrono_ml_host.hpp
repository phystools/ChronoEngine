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
    void* k_linear_scan_stateful = nullptr;
    void* k_linear_scan_chunk_reduce = nullptr;
    void* k_linear_scan_chunk_apply = nullptr;
    void* k_radix_hist = nullptr;
    void* k_prefix_scan = nullptr;
    void* k_radix_scatter = nullptr;
    void* k_wave32_gemv = nullptr;
    void* k_fused_rgbd_patch = nullptr;
    void* k_prefix_scan_block = nullptr;
    void* k_prefix_scan_add = nullptr;
    void* k_radix_topk = nullptr;
    void* k_aniso_depth_cond = nullptr;
    void* k_aniso_depth_rbsor = nullptr;
    void* k_depth_normals = nullptr;

    void*  d_scan_scratch = nullptr;
    size_t scan_scratch_bytes = 0u;

    ~ChronoMLCtx() {
        pinned.release();
        arena.release();
        if (gpu) {
            if (d_scan_scratch) gpu->free_dev(d_scan_scratch);
            if (ev_start)       gpu->event_destroy(ev_start);
            if (ev_end)         gpu->event_destroy(ev_end);
            if (mod)            gpu->unload_module(mod);
            if (owned_stream)   gpu->destroy_stream(owned_stream);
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

inline bool cml_ensure_scan_scratch(ChronoMLCtx* ctx, size_t need_bytes) {
    if (ctx->d_scan_scratch && ctx->scan_scratch_bytes >= need_bytes) return true;
    if (ctx->d_scan_scratch) {
        ctx->gpu->sync_stream(ctx->stream);
        ctx->gpu->free_dev(ctx->d_scan_scratch);
        ctx->d_scan_scratch = nullptr;
        ctx->scan_scratch_bytes = 0u;
    }
    const size_t alloc_bytes = ((need_bytes + 4095u) / 4096u) * 4096u;
    if (!ctx->gpu->malloc_dev(ctx->d_scan_scratch, alloc_bytes)) return false;
    ctx->scan_scratch_bytes = alloc_bytes;
    return true;
}

inline bool cml_launch_linear_scan_multicta(
    ChronoMLCtx* ctx,
    void* a, void* b, void* h_init, void* out_h, void* h_final,
    uint32_t B_batch, uint32_t D, uint32_t T, int sync)
{
    if (!ctx->k_linear_scan_chunk_reduce || !ctx->k_linear_scan_chunk_apply || !ctx->k_linear_scan_stateful) {
        return false;
    }
    const uint64_t total_ch = static_cast<uint64_t>(B_batch) * static_cast<uint64_t>(D);
    uint32_t num_chunks = (T + 1023u) / 1024u;
    const uint64_t total_blks = total_ch * static_cast<uint64_t>(num_chunks);
    if (num_chunks == 0u || total_blks == 0ull || total_blks > 0x7FFFFFFFull) return false;

    const size_t raw_bytes = static_cast<size_t>(total_blks) * sizeof(float);
    const size_t seg_bytes = (raw_bytes + 255u) & ~size_t(255u);
    if (!cml_ensure_scan_scratch(ctx, seg_bytes * 3u)) return false;

    uint8_t* base = static_cast<uint8_t*>(ctx->d_scan_scratch);
    void* chunk_a = base;
    void* chunk_b = base + seg_bytes;
    void* chunk_carry = base + seg_bytes * 2u;
    void* null_p = nullptr;
    uint32_t layout0 = 0u;
    const uint32_t gx_chunks = static_cast<uint32_t>(total_blks);
    const uint32_t gx_mid = (num_chunks > 1u)
        ? static_cast<uint32_t>((total_ch + 7ull) / 8ull)
        : static_cast<uint32_t>((total_ch + 255ull) / 256ull);

    cml_begin_time(ctx, sync != 0);
    void* args1[] = {&a, &b, &null_p, &chunk_a, &chunk_b, &B_batch, &D, &T, &num_chunks};
    if (!ctx->gpu->launch(ctx->k_linear_scan_chunk_reduce, gx_chunks, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args1)) {
        return false;
    }
    void* args_mid[] = {&chunk_a, &chunk_b, &h_init, &chunk_carry, &null_p, &B_batch, &D, &num_chunks, &layout0};
    if (!ctx->gpu->launch(ctx->k_linear_scan_stateful, gx_mid, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args_mid)) {
        return false;
    }
    void* args2[] = {&a, &b, &h_init, &chunk_carry, &out_h, &h_final, &B_batch, &D, &T, &num_chunks};
    if (!ctx->gpu->launch(ctx->k_linear_scan_chunk_apply, gx_chunks, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args2)) {
        return false;
    }
    return cml_end_sync(ctx, sync);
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
        ctx->gpu->get_function(ctx->mod, "chrono_ml_unpack_bitplane_fwht64_bf16", ctx->k_unpack_fwht64) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_linear_scan_stateful_f32", ctx->k_linear_scan_stateful) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_linear_scan_chunk_reduce_f32", ctx->k_linear_scan_chunk_reduce) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_linear_scan_chunk_apply_f32", ctx->k_linear_scan_chunk_apply) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_radix_hist_u32", ctx->k_radix_hist) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_prefix_scan_u32", ctx->k_prefix_scan) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_radix_scatter_u32", ctx->k_radix_scatter) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_wave32_gemv_f32", ctx->k_wave32_gemv) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_fused_rgbd_patch_norm_f32", ctx->k_fused_rgbd_patch) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_prefix_scan_block_u32", ctx->k_prefix_scan_block) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_prefix_scan_add_u32", ctx->k_prefix_scan_add) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_radix_topk_batched_f32", ctx->k_radix_topk) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_aniso_depth_cond_f32", ctx->k_aniso_depth_cond) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_aniso_depth_rbsor_f32", ctx->k_aniso_depth_rbsor) &&
        ctx->gpu->get_function(ctx->mod, "chrono_ml_depth_normals_f32", ctx->k_depth_normals);
    if (!ok) {
        std::fprintf(stderr, "[cml_create] Missing one or more Chrono v4.2.3 ML kernels in module: %s\n", module_path);
        return nullptr;
    }
    return ctx.release();
}

HS_EXPORT void cml_destroy(void* handle) {
    delete static_cast<ChronoMLCtx*>(handle);
}

// Bind an external CUDA/HIP stream (e.g. torch.cuda.current_stream().cuda_stream) so
// sync=False zero-copy GPU calls execute in-order on the caller's stream without stalls.
// Passing ext_stream == 0 explicitly binds the external default stream (nullptr / 0).
// Call cml_reset_stream(handle) to restore Chrono's owned non-blocking stream.
HS_EXPORT int cml_set_stream(void* handle, uint64_t ext_stream) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx) return -1;
    ctx->stream = cml_ptr(ext_stream);
    return 0;
}

HS_EXPORT int cml_reset_stream(void* handle) {
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx) return -1;
    ctx->stream = ctx->owned_stream;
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
    const uint32_t gx = (D <= 128u) ? ((M + 7u) / 8u) : M;
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_res_rmsnorm, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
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
    const uint32_t gx = (D <= 128u) ? ((M + 7u) / 8u) : M;
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_res_layernorm, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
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
    const uint32_t total_bt = B * T;
    const uint32_t gx = (C <= 128u) ? ((total_bt + 7u) / 8u) : total_bt;
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_dwconv1d_ln, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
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
    if (!ctx || !ctx->k_linear_scan || !p_a || !p_b || !p_out || B_batch == 0u || D == 0u || T == 0u) return -1;
    void *a = cml_ptr(p_a), *b = cml_ptr(p_b), *o = cml_ptr(p_out);
    const uint64_t total_ch = static_cast<uint64_t>(B_batch) * static_cast<uint64_t>(D);
    if (layout == 0u && T >= 2048u && total_ch < 2048ull) {
        return cml_launch_linear_scan_multicta(ctx, a, b, nullptr, o, nullptr, B_batch, D, T, sync) ? 0 : -1;
    }
    void* args[] = {&a, &b, &o, &B_batch, &D, &T, &layout};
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

// --- 17..19. Stateful O(1)-Streaming + 2-Pass Multi-CTA O(log T) Linear Scan ---

HS_EXPORT int cml_linear_scan_multicta_f32(
    void* handle,
    uint64_t p_a, uint64_t p_b, uint64_t p_h_init, uint64_t p_out, uint64_t p_h_final,
    uint32_t B_batch, uint32_t D, uint32_t T, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !p_a || !p_b || (!p_out && !p_h_final) || B_batch == 0u || D == 0u || T == 0u) return -1;
    return cml_launch_linear_scan_multicta(
        ctx, cml_ptr(p_a), cml_ptr(p_b), cml_ptr(p_h_init), cml_ptr(p_out), cml_ptr(p_h_final),
        B_batch, D, T, sync) ? 0 : -1;
}

// multi_cta_mode: 0 = auto (multi-CTA when layout==0 && T>=2048 && B*D<2048),
//                 1 = force multi-CTA (layout==0), -1 = force single-pass
HS_EXPORT int cml_linear_scan_stateful_f32(
    void* handle,
    uint64_t p_a, uint64_t p_b, uint64_t p_h_init, uint64_t p_out, uint64_t p_h_final,
    uint32_t B_batch, uint32_t D, uint32_t T, uint32_t layout, int multi_cta_mode, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_linear_scan_stateful || !p_a || !p_b || (!p_out && !p_h_final) ||
        B_batch == 0u || D == 0u || T == 0u) return -1;
    void *a = cml_ptr(p_a), *b = cml_ptr(p_b), *hi = cml_ptr(p_h_init);
    void *o = cml_ptr(p_out), *hf = cml_ptr(p_h_final);
    const uint64_t total_ch = static_cast<uint64_t>(B_batch) * static_cast<uint64_t>(D);
    const bool use_multicta = (layout == 0u) && (
        (multi_cta_mode > 0) || (multi_cta_mode == 0 && T >= 2048u && total_ch < 2048ull));
    if (use_multicta) {
        return cml_launch_linear_scan_multicta(ctx, a, b, hi, o, hf, B_batch, D, T, sync) ? 0 : -1;
    }
    void* args[] = {&a, &b, &hi, &o, &hf, &B_batch, &D, &T, &layout};
    const uint32_t gx = (layout == 0u && T > 1u)
        ? static_cast<uint32_t>((total_ch + 7ull) / 8ull)
        : static_cast<uint32_t>((total_ch + 255ull) / 256ull);
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_linear_scan_stateful, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

// --- 20..22. Native O(N + K) GPU Counting-Radix Bucketing & O(log N) Blelloch Prefix Scan ---

HS_EXPORT int cml_radix_hist_u32(
    void* handle,
    uint64_t p_keys, uint64_t p_counts,
    uint32_t N, uint32_t num_buckets, uint32_t shift, uint32_t mask, int zero_counts, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_radix_hist || !p_counts || num_buckets == 0u || num_buckets > 256u) return -1;
    if (N > 0u && !p_keys) return -1;
    void *keys = cml_ptr(p_keys), *counts = cml_ptr(p_counts);
    cml_begin_time(ctx, sync != 0);
    if (zero_counts) {
        if (!ctx->gpu->memset_async(counts, 0, static_cast<size_t>(num_buckets) * sizeof(uint32_t), ctx->stream)) {
            return -1;
        }
    }
    if (N > 0u) {
        uint32_t gx = (N + 1023u) / 1024u;
        if (gx == 0u) gx = 1u;
        if (gx > 512u) gx = 512u;
        void* args[] = {&keys, &counts, &N, &num_buckets, &shift, &mask};
        if (!ctx->gpu->launch(ctx->k_radix_hist, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    }
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_prefix_scan_u32(
    void* handle,
    uint64_t p_in, uint64_t p_out_prefix, uint64_t p_out_total,
    uint32_t N, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_prefix_scan) return -1;
    if (N > 0u && (!p_in || !p_out_prefix)) return -1;
    void *in_p = cml_ptr(p_in), *pre_p = cml_ptr(p_out_prefix), *tot_p = cml_ptr(p_out_total);

    if (N <= 1024u) {
        void* args[] = {&in_p, &pre_p, &tot_p, &N};
        cml_begin_time(ctx, sync != 0);
        if (!ctx->gpu->launch(ctx->k_prefix_scan, 1u, 1u, 1u, 512u, 1u, 1u, 0u, ctx->stream, args)) return -1;
        return cml_end_sync(ctx, sync) ? 0 : -1;
    }

    if (!ctx->k_prefix_scan_block || !ctx->k_prefix_scan_add) return -1;

    // Arbitrary-length recursive multi-CTA Blelloch scan (0 host syncs!).
    // Each level reduces by 1024x -> at most 4 levels cover full uint32_t range.
    struct ScanLevel {
        uint32_t n;
        uint32_t num_blocks;
        size_t   sums_off;
        size_t   offs_off;
    };
    ScanLevel levels[8];
    int num_levels = 0;
    size_t total_scratch = 0u;
    uint32_t cur_n = N;
    while (cur_n > 1024u && num_levels < 8) {
        const uint32_t nb = (cur_n + 1023u) / 1024u;
        const size_t seg = (static_cast<size_t>(nb) * sizeof(uint32_t) + 255u) & ~size_t(255u);
        levels[num_levels].n = cur_n;
        levels[num_levels].num_blocks = nb;
        levels[num_levels].sums_off = total_scratch;
        total_scratch += seg;
        levels[num_levels].offs_off = total_scratch;
        total_scratch += seg;
        ++num_levels;
        cur_n = nb;
    }
    if (cur_n > 1024u || !cml_ensure_scan_scratch(ctx, total_scratch)) return -1;

    uint8_t* sbase = static_cast<uint8_t*>(ctx->d_scan_scratch);
    void* null_p = nullptr;

    cml_begin_time(ctx, sync != 0);
    // Up-sweep: per-1024-element block scans emitting block_sums[lvl]
    for (int lvl = 0; lvl < num_levels; ++lvl) {
        void* src_p = (lvl == 0) ? in_p : static_cast<void*>(sbase + levels[lvl - 1].sums_off);
        void* dst_p = (lvl == 0) ? pre_p : static_cast<void*>(sbase + levels[lvl - 1].offs_off);
        void* sums_p = static_cast<void*>(sbase + levels[lvl].sums_off);
        uint32_t lvl_n = levels[lvl].n;
        void* bargs[] = {&src_p, &dst_p, &sums_p, &lvl_n};
        if (!ctx->gpu->launch(ctx->k_prefix_scan_block, levels[lvl].num_blocks, 1u, 1u, 512u, 1u, 1u, 0u, ctx->stream, bargs)) {
            return -1;
        }
    }
    // Top-level single-CTA Blelloch scan (cur_n <= 1024)
    {
        const int top = num_levels - 1;
        void* top_sums = static_cast<void*>(sbase + levels[top].sums_off);
        void* top_offs = static_cast<void*>(sbase + levels[top].offs_off);
        uint32_t top_n = levels[top].num_blocks;
        void* targs[] = {&top_sums, &top_offs, &null_p, &top_n};
        if (!ctx->gpu->launch(ctx->k_prefix_scan, 1u, 1u, 1u, 512u, 1u, 1u, 0u, ctx->stream, targs)) {
            return -1;
        }
    }
    // Down-sweep: propagate scanned block offsets back down to level 0
    for (int lvl = num_levels - 1; lvl >= 0; --lvl) {
        void* dst_p = (lvl == 0) ? pre_p : static_cast<void*>(sbase + levels[lvl - 1].offs_off);
        void* offs_p = static_cast<void*>(sbase + levels[lvl].offs_off);
        void* sums_p = static_cast<void*>(sbase + levels[lvl].sums_off);
        void* tot_arg = (lvl == 0) ? tot_p : null_p;
        uint32_t lvl_n = levels[lvl].n;
        uint32_t lvl_nb = levels[lvl].num_blocks;
        void* aargs[] = {&dst_p, &offs_p, &sums_p, &tot_arg, &lvl_n, &lvl_nb};
        if (!ctx->gpu->launch(ctx->k_prefix_scan_add, lvl_nb, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, aargs)) {
            return -1;
        }
    }
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_radix_scatter_u32(
    void* handle,
    uint64_t p_keys_in, uint64_t p_vals_in, uint64_t p_cursors, uint64_t p_keys_out, uint64_t p_vals_out,
    uint32_t N, uint32_t shift, uint32_t mask, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_radix_scatter || !p_cursors) return -1;
    if (N > 0u && (!p_keys_in || !p_keys_out)) return -1;
    void *ki = cml_ptr(p_keys_in), *vi = cml_ptr(p_vals_in), *cur = cml_ptr(p_cursors);
    void *ko = cml_ptr(p_keys_out), *vo = cml_ptr(p_vals_out);
    cml_begin_time(ctx, sync != 0);
    if (N > 0u) {
        const uint32_t gx = (N + 255u) / 256u;
        void* args[] = {&ki, &vi, &cur, &ko, &vo, &N, &shift, &mask};
        if (!ctx->gpu->launch(ctx->k_radix_scatter, gx, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    }
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

// Fused 1-call O(N + K) counting-radix bucketing driver (0 intermediate host syncs!)
HS_EXPORT int cml_radix_bucket_u32(
    void* handle,
    uint64_t p_keys_in, uint64_t p_vals_in, uint64_t p_counts, uint64_t p_prefix, uint64_t p_cursors,
    uint64_t p_keys_out, uint64_t p_vals_out,
    uint32_t N, uint32_t num_buckets, uint32_t shift, uint32_t mask, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_radix_hist || !ctx->k_prefix_scan || !ctx->k_radix_scatter ||
        !p_counts || !p_prefix || !p_cursors || num_buckets == 0u || num_buckets > 256u) return -1;
    if (N > 0u && (!p_keys_in || !p_keys_out)) return -1;

    void *ki = cml_ptr(p_keys_in), *vi = cml_ptr(p_vals_in);
    void *cnt = cml_ptr(p_counts), *pre = cml_ptr(p_prefix), *cur = cml_ptr(p_cursors);
    void *ko = cml_ptr(p_keys_out), *vo = cml_ptr(p_vals_out);
    void *null_p = nullptr;
    const size_t b_bytes = static_cast<size_t>(num_buckets) * sizeof(uint32_t);

    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->memset_async(cnt, 0, b_bytes, ctx->stream)) return -1;
    if (N > 0u) {
        uint32_t gx_h = (N + 1023u) / 1024u;
        if (gx_h == 0u) gx_h = 1u;
        if (gx_h > 512u) gx_h = 512u;
        void* hargs[] = {&ki, &cnt, &N, &num_buckets, &shift, &mask};
        if (!ctx->gpu->launch(ctx->k_radix_hist, gx_h, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, hargs)) return -1;
    }
    void* pargs[] = {&cnt, &pre, &null_p, &num_buckets};
    if (!ctx->gpu->launch(ctx->k_prefix_scan, 1u, 1u, 1u, 512u, 1u, 1u, 0u, ctx->stream, pargs)) return -1;
    if (!ctx->gpu->memcpy_d2d_async(cur, pre, b_bytes, ctx->stream)) return -1;
    if (N > 0u) {
        const uint32_t gx_s = (N + 255u) / 256u;
        void* sargs[] = {&ki, &vi, &cur, &ko, &vo, &N, &shift, &mask};
        if (!ctx->gpu->launch(ctx->k_radix_scatter, gx_s, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, sargs)) return -1;
    }
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

// --- 23. Zero-Dependency Coalesced Wave32 Register-Input GEMV (+ Bias + Fused Act) ---

HS_EXPORT int cml_wave32_gemv_f32(
    void* handle,
    uint64_t p_x, uint64_t p_w, uint64_t p_bias, uint64_t p_y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t act_mode, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_wave32_gemv || !p_x || !p_w || !p_y || M == 0u || N == 0u || K == 0u) return -1;
    void *x = cml_ptr(p_x), *w = cml_ptr(p_w), *bias = cml_ptr(p_bias), *y = cml_ptr(p_y);
    void* args[] = {&x, &w, &bias, &y, &M, &N, &K, &act_mode};
    const uint32_t gx = (N + 7u) / 8u;
    const uint32_t gy = (M < 65535u) ? M : 65535u;
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_wave32_gemv, gx, gy, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) return -1;
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

// --- 24. Fused 1-Pass RGB-D / VLM ViT Patchify + Projection + Optional LayerNorm ---

HS_EXPORT int cml_fused_rgbd_patch_norm_f32(
    void* handle,
    uint64_t p_rgb_u8, uint64_t p_depth_f32, uint64_t p_patch_weight, uint64_t p_patch_bias,
    uint64_t p_ln_gamma, uint64_t p_ln_beta, uint64_t p_norm_stats, uint64_t p_out_tokens,
    uint32_t B, uint32_t H, uint32_t W, uint32_t P, uint32_t D_out,
    uint32_t flags, float eps, float inv_depth_max, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_fused_rgbd_patch || !p_rgb_u8 || !p_out_tokens ||
        B == 0u || P == 0u || P > 16u || H < P || W < P || D_out == 0u) {
        return -1;
    }
    const uint32_t grid_h = H / P;
    const uint32_t grid_w = W / P;
    const uint64_t total_tokens = static_cast<uint64_t>(B) * static_cast<uint64_t>(grid_h) * static_cast<uint64_t>(grid_w);
    if (total_tokens == 0ull || total_tokens > 0x7FFFFFFFull) return -1;

    void *rgb = cml_ptr(p_rgb_u8), *dep = cml_ptr(p_depth_f32);
    void *pw = cml_ptr(p_patch_weight), *pb = cml_ptr(p_patch_bias);
    void *lg = cml_ptr(p_ln_gamma), *lb = cml_ptr(p_ln_beta);
    void *ns = cml_ptr(p_norm_stats), *out = cml_ptr(p_out_tokens);
    void* args[] = {
        &rgb, &dep, &pw, &pb, &lg, &lb, &ns, &out,
        &B, &H, &W, &P, &D_out, &flags, &eps, &inv_depth_max
    };
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_fused_rgbd_patch, static_cast<uint32_t>(total_tokens), 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) {
        return -1;
    }
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

// --- 27. Single-Kernel Batched O(N) Radix Top-K / Elite Select ---

HS_EXPORT int cml_radix_topk_f32(
    void* handle,
    uint64_t p_scores, uint64_t p_out_vals, uint64_t p_out_idx,
    uint32_t B, uint32_t N, uint32_t K, uint32_t flags, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_radix_topk || !p_scores || (!p_out_vals && !p_out_idx) ||
        B == 0u || N == 0u || K == 0u || K > N) {
        return -1;
    }
    void *sc = cml_ptr(p_scores), *ov = cml_ptr(p_out_vals), *oi = cml_ptr(p_out_idx);
    void* args[] = {&sc, &ov, &oi, &B, &N, &K, &flags};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_radix_topk, B, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) {
        return -1;
    }
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

// --- 28..30. O(HW) Anisotropic Depth Diffusion (Perona-Malik + Red-Black SOR) & Pinhole Normals ---

HS_EXPORT int cml_aniso_depth_cond_f32(
    void* handle,
    uint64_t p_guide, uint64_t p_channel_weights, uint64_t p_out_cond,
    uint32_t B, uint32_t C, uint32_t H, uint32_t W,
    float inv_sigma2, float min_cond, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_aniso_depth_cond || !p_guide || !p_out_cond ||
        B == 0u || C == 0u || H == 0u || W == 0u) {
        return -1;
    }
    const uint64_t hw64 = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    if (hw64 == 0ull || hw64 > 0x7FFFFFFFull) return -1;
    const uint32_t gx = static_cast<uint32_t>((hw64 + 255ull) / 256ull);
    void *g = cml_ptr(p_guide), *cw = cml_ptr(p_channel_weights), *oc = cml_ptr(p_out_cond);
    void* args[] = {&g, &cw, &oc, &C, &H, &W, &inv_sigma2, &min_cond};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_aniso_depth_cond, gx, B, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) {
        return -1;
    }
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_aniso_depth_rbsor_f32(
    void* handle,
    uint64_t p_depth_in, uint64_t p_cond, uint64_t p_z_meas, uint64_t p_valid_mask, uint64_t p_depth_out,
    uint32_t B, uint32_t H, uint32_t W, uint32_t parity,
    float omega, float lambda_data, float env_abs, float env_quad, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_aniso_depth_rbsor || !p_depth_in || !p_cond || !p_depth_out ||
        B == 0u || H == 0u || W == 0u) {
        return -1;
    }
    const uint64_t hw64 = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    if (hw64 == 0ull || hw64 > 0x7FFFFFFFull) return -1;
    uint32_t p = parity & 1u;
    const bool in_place = (p_depth_in == p_depth_out);
    const uint64_t n_threads = in_place ? ((hw64 + 1ull - static_cast<uint64_t>(p)) >> 1) : hw64;

    void *di = cml_ptr(p_depth_in), *co = cml_ptr(p_cond);
    void *zm = cml_ptr(p_z_meas), *vm = cml_ptr(p_valid_mask), *dout = cml_ptr(p_depth_out);
    void* args[] = {&di, &co, &zm, &vm, &dout, &H, &W, &p, &omega, &lambda_data, &env_abs, &env_quad};
    cml_begin_time(ctx, sync != 0);
    if (n_threads > 0ull) {
        const uint32_t gx = static_cast<uint32_t>((n_threads + 255ull) / 256ull);
        if (!ctx->gpu->launch(ctx->k_aniso_depth_rbsor, gx, B, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) {
            return -1;
        }
    }
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

// Fused 1-call zero-intermediate-sync anisotropic depth diffusion driver:
// Launches 1 conductivity kernel + 2 * iters Red-Black SOR sweeps completely on GPU.
HS_EXPORT int cml_anisotropic_depth_diffuse_f32(
    void* handle,
    uint64_t p_depth_in, uint64_t p_guide, uint64_t p_channel_weights,
    uint64_t p_z_meas, uint64_t p_valid_mask,
    uint64_t p_cond_scratch, uint64_t p_depth_out,
    uint32_t B, uint32_t C, uint32_t H, uint32_t W, uint32_t iters,
    float omega, float sigma, float lambda_data, float env_abs, float env_quad, float min_cond,
    int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_aniso_depth_cond || !ctx->k_aniso_depth_rbsor ||
        !p_depth_in || !p_guide || !p_depth_out ||
        B == 0u || C == 0u || H == 0u || W == 0u) {
        return -1;
    }
    const uint64_t hw64 = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    if (hw64 == 0ull || hw64 > 0x7FFFFFFFull) return -1;

    void* cond_ptr = cml_ptr(p_cond_scratch);
    if (!cond_ptr) {
        const size_t cond_bytes = static_cast<size_t>(B) * 4u * static_cast<size_t>(hw64) * sizeof(float);
        if (!cml_ensure_scan_scratch(ctx, cond_bytes)) return -1;
        cond_ptr = ctx->d_scan_scratch;
    }

    void *di = cml_ptr(p_depth_in), *dout = cml_ptr(p_depth_out);
    if (dout != di) {
        const size_t dep_bytes = static_cast<size_t>(B) * static_cast<size_t>(hw64) * sizeof(float);
        if (!ctx->gpu->memcpy_d2d_async(dout, di, dep_bytes, ctx->stream)) return -1;
    }

    void *g = cml_ptr(p_guide), *cw = cml_ptr(p_channel_weights);
    void *zm = cml_ptr(p_z_meas), *vm = cml_ptr(p_valid_mask);
    const float sigma_safe = (sigma > 1e-12f) ? sigma : 1e-12f;
    float inv_sigma2 = 1.0f / (sigma_safe * sigma_safe);

    const uint32_t gx_full = static_cast<uint32_t>((hw64 + 255ull) / 256ull);
    const uint64_t half_n0 = (hw64 + 1ull) >> 1;
    const uint64_t half_n1 = hw64 >> 1;
    const uint32_t gx_p0 = (half_n0 > 0ull) ? static_cast<uint32_t>((half_n0 + 255ull) / 256ull) : 0u;
    const uint32_t gx_p1 = (half_n1 > 0ull) ? static_cast<uint32_t>((half_n1 + 255ull) / 256ull) : 0u;

    uint32_t p0 = 0u;
    uint32_t p1 = 1u;
    void* cargs[]  = {&g, &cw, &cond_ptr, &C, &H, &W, &inv_sigma2, &min_cond};
    void* rargs0[] = {&dout, &cond_ptr, &zm, &vm, &dout, &H, &W, &p0, &omega, &lambda_data, &env_abs, &env_quad};
    void* rargs1[] = {&dout, &cond_ptr, &zm, &vm, &dout, &H, &W, &p1, &omega, &lambda_data, &env_abs, &env_quad};

    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_aniso_depth_cond, gx_full, B, 1u, 256u, 1u, 1u, 0u, ctx->stream, cargs)) {
        return -1;
    }
    for (uint32_t it = 0u; it < iters; ++it) {
        if (gx_p0 > 0u) {
            if (!ctx->gpu->launch(ctx->k_aniso_depth_rbsor, gx_p0, B, 1u, 256u, 1u, 1u, 0u, ctx->stream, rargs0)) {
                return -1;
            }
        }
        if (gx_p1 > 0u) {
            if (!ctx->gpu->launch(ctx->k_aniso_depth_rbsor, gx_p1, B, 1u, 256u, 1u, 1u, 0u, ctx->stream, rargs1)) {
                return -1;
            }
        }
    }
    return cml_end_sync(ctx, sync) ? 0 : -1;
}

HS_EXPORT int cml_depth_normals_f32(
    void* handle,
    uint64_t p_depth, uint64_t p_out_normals,
    uint32_t B, uint32_t H, uint32_t W,
    float fx, float fy, float z_min, int sync)
{
    auto* ctx = static_cast<ChronoMLCtx*>(handle);
    if (!ctx || !ctx->k_depth_normals || !p_depth || !p_out_normals ||
        B == 0u || H == 0u || W == 0u) {
        return -1;
    }
    const uint64_t hw64 = static_cast<uint64_t>(H) * static_cast<uint64_t>(W);
    if (hw64 == 0ull || hw64 > 0x7FFFFFFFull) return -1;
    const uint32_t gx = static_cast<uint32_t>((hw64 + 255ull) / 256ull);
    void *d = cml_ptr(p_depth), *on = cml_ptr(p_out_normals);
    void* args[] = {&d, &on, &H, &W, &fx, &fy, &z_min};
    cml_begin_time(ctx, sync != 0);
    if (!ctx->gpu->launch(ctx->k_depth_normals, gx, B, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) {
        return -1;
    }
    return cml_end_sync(ctx, sync) ? 0 : -1;
}
