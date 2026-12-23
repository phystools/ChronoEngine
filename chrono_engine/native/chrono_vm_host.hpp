// chrono_vm_host.hpp — Chrono Tier 2 Single-Launch Persistent Bytecode VM Host C-ABI
// License: MITNC-1.0 (Chrono — https://github.com/phystools/Chrono)
//
// Included at the bottom of `chrono_physics_host.cpp` (same pattern as `chrono_ml_host.hpp`)
// so all platforms (Windows/Linux/macOS) export `cvm_*` symbols from the single
// `chrono_physics_host` shared library with zero extra DLLs.
//
// Provides:
//   - Contiguous 256B-aligned VRAM flat arena (`cvm_arena_init`, `cvm_arena_reset`,
//     `cvm_arena_alloc`, `cvm_arena_base`)
//   - Pinned host DMA staging (`cvm_upload_pinned`, `cvm_download_pinned`)
//   - Compact 64B/op L2-resident bytecode upload (`cvm_upload_program`)
//   - Single-launch row-local persistent mega-kernel dispatch (`cvm_execute`)
//   - Hardware GPU event timing (`cvm_last_ms`)

#pragma once

namespace {

struct ChronoVMCtx {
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
    void* k_vm_exec = nullptr;

    gpu_sim::ChronoFlatArena arena;
    gpu_sim::ChronoPinnedStagingPool pinned;

    void*    d_prog = nullptr;
    size_t   prog_cap_bytes = 0u;
    uint32_t prog_num_ops = 0u;
    uint32_t prog_max_M = 0u;

    void*    d_sync_scratch = nullptr;
    float    last_ms = 0.0f;
    bool     timing_started = false;

    ~ChronoVMCtx() {
        pinned.release();
        arena.release();
        if (gpu) {
            if (d_prog)         gpu->free_dev(d_prog);
            if (d_sync_scratch) gpu->free_dev(d_sync_scratch);
            if (ev_start)       gpu->event_destroy(ev_start);
            if (ev_end)         gpu->event_destroy(ev_end);
            if (mod)            gpu->unload_module(mod);
            if (owned_stream)   gpu->destroy_stream(owned_stream);
        }
    }
};

inline void* cvm_ptr(uint64_t p) {
    return reinterpret_cast<void*>(static_cast<uintptr_t>(p));
}

} // namespace

HS_EXPORT void* cvm_create(const char* backend, int device_id, const char* module_path) {
    if (!module_path || !module_path[0]) return nullptr;
    auto ctx = std::make_unique<ChronoVMCtx>();
    std::string pref = (backend && backend[0]) ? std::string(backend) : std::string("auto");
    std::string err;
    ctx->gpu = gpu_sim::create_gpu_backend(pref, device_id, ctx->device_name, err);
    if (!ctx->gpu) {
        std::fprintf(stderr, "[cvm_create] GPU init failed: %s\n", err.c_str());
        return nullptr;
    }
    ctx->backend_name = ctx->gpu->backend_name();
    ctx->dev_prof = ctx->gpu->device_profile();
    ctx->arch_tun = gpu_sim::query_arch_tuning(ctx->dev_prof, ctx->gpu->l2_cache_bytes());
    ctx->pinned.attach(ctx->gpu.get());

    if (!ctx->gpu->create_stream(ctx->owned_stream)) return nullptr;
    ctx->stream = ctx->owned_stream;
    if (!ctx->gpu->load_module(module_path, ctx->mod)) {
        std::fprintf(stderr, "[cvm_create] Failed to load GPU module: %s\n", module_path);
        return nullptr;
    }
    if (ctx->gpu->has_events()) {
        ctx->gpu->event_create(ctx->ev_start);
        ctx->gpu->event_create(ctx->ev_end);
    }
    if (!ctx->gpu->get_function(ctx->mod, "chrono_vm_execute_f32", ctx->k_vm_exec)) {
        std::fprintf(stderr, "[cvm_create] Missing chrono_vm_execute_f32 in module: %s\n", module_path);
        return nullptr;
    }
    if (!ctx->gpu->malloc_dev(ctx->d_sync_scratch, 256u)) {
        std::fprintf(stderr, "[cvm_create] Failed to allocate sync_scratch\n");
        return nullptr;
    }
    ctx->gpu->memset_async(ctx->d_sync_scratch, 0, 256u, ctx->stream);
    ctx->gpu->sync_stream(ctx->stream);
    return ctx.release();
}

HS_EXPORT void cvm_destroy(void* handle) {
    delete static_cast<ChronoVMCtx*>(handle);
}

// Bind an external CUDA/HIP stream (passing ext_stream == 0 binds the external default stream nullptr/0).
// Call cvm_reset_stream(handle) to restore ChronoVM's owned non-blocking stream.
HS_EXPORT int cvm_set_stream(void* handle, uint64_t ext_stream) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx) return -1;
    ctx->stream = cvm_ptr(ext_stream);
    return 0;
}

HS_EXPORT int cvm_reset_stream(void* handle) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx) return -1;
    ctx->stream = ctx->owned_stream;
    return 0;
}

HS_EXPORT uint64_t cvm_get_stream(void* handle) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx || !ctx->stream) return 0ull;
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->stream));
}

HS_EXPORT int cvm_sync(void* handle) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx) return -1;
    if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    ctx->pinned.reset_h2d_cursor();
    ctx->timing_started = false;
    return 0;
}

HS_EXPORT float cvm_last_ms(void* handle) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    return ctx ? ctx->last_ms : 0.0f;
}

HS_EXPORT int cvm_get_backend_info(void* handle, char* out_buf, int cap) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx || !out_buf || cap <= 0) return -1;
    std::snprintf(
        out_buf, static_cast<size_t>(cap),
        "%s|%s|%s|l2=%zu",
        ctx->backend_name.c_str(),
        ctx->device_name.c_str(),
        ctx->dev_prof.arch_name,
        ctx->gpu->l2_cache_bytes());
    return 0;
}

// --- Zero-Copy Flat Contiguous VRAM Arena ---

HS_EXPORT int cvm_arena_init(void* handle, uint64_t bytes) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx) return -1;
    return ctx->arena.init(ctx->gpu.get(), static_cast<size_t>(bytes)) ? 0 : -1;
}

HS_EXPORT int cvm_arena_reset(void* handle) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx) return -1;
    ctx->arena.reset();
    return 0;
}

HS_EXPORT uint64_t cvm_arena_alloc(void* handle, uint64_t bytes) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx) return 0ull;
    void* p = ctx->arena.alloc(static_cast<size_t>(bytes));
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

HS_EXPORT uint64_t cvm_arena_base(void* handle) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    return ctx ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx->arena.base())) : 0ull;
}

HS_EXPORT uint64_t cvm_arena_used(void* handle) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    return ctx ? static_cast<uint64_t>(ctx->arena.used()) : 0ull;
}

HS_EXPORT uint64_t cvm_arena_capacity(void* handle) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    return ctx ? static_cast<uint64_t>(ctx->arena.capacity()) : 0ull;
}

// --- Pinned Host DMA Staging ---

HS_EXPORT int cvm_upload_pinned(
    void* handle, uint64_t dev_ptr, const void* host_src, uint64_t bytes, int sync)
{
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx || !dev_ptr || !host_src) return -1;
    if (bytes == 0u) return 0;
    void* stage = ctx->pinned.acquire_h2d_async(static_cast<size_t>(bytes), ctx->stream);
    if (!stage) return -1;
    std::memcpy(stage, host_src, static_cast<size_t>(bytes));
    if (!ctx->gpu->memcpy_h2d_async(cvm_ptr(dev_ptr), stage, static_cast<size_t>(bytes), ctx->stream)) return -1;
    if (sync) {
        if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
        ctx->pinned.reset_h2d_cursor();
    }
    return 0;
}

HS_EXPORT int cvm_download_pinned(
    void* handle, void* host_dst, uint64_t dev_ptr, uint64_t bytes)
{
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx || !host_dst || !dev_ptr) return -1;
    if (bytes == 0u) return 0;
    void* stage = ctx->pinned.acquire(1, static_cast<size_t>(bytes));
    if (!stage) return -1;
    if (!ctx->gpu->memcpy_d2h_async(stage, cvm_ptr(dev_ptr), static_cast<size_t>(bytes), ctx->stream)) return -1;
    if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    ctx->pinned.reset_h2d_cursor();
    std::memcpy(host_dst, stage, static_cast<size_t>(bytes));
    return 0;
}

// --- Compact Bytecode Program Upload & Single-Launch Execution ---

HS_EXPORT int cvm_upload_program(void* handle, const uint32_t* ops_words, uint32_t num_ops) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx || !ops_words || num_ops == 0u) return -1;

    const size_t bytes = static_cast<size_t>(num_ops) * 16u * sizeof(uint32_t);
    if (bytes > ctx->prog_cap_bytes || !ctx->d_prog) {
        if (ctx->d_prog) {
            ctx->gpu->sync_stream(ctx->stream);
            ctx->gpu->free_dev(ctx->d_prog);
            ctx->d_prog = nullptr;
            ctx->prog_cap_bytes = 0u;
        }
        const size_t alloc_bytes = ((bytes + 4095u) / 4096u) * 4096u;
        if (!ctx->gpu->malloc_dev(ctx->d_prog, alloc_bytes)) return -1;
        ctx->prog_cap_bytes = alloc_bytes;
    }

    uint32_t max_M = 0u;
    for (uint32_t pc = 0u; pc < num_ops; ++pc) {
        const uint32_t opcode = ops_words[static_cast<size_t>(pc) * 16u];
        if (opcode == 0u) break;
        const uint32_t om = ops_words[static_cast<size_t>(pc) * 16u + 2u];
        if (om > max_M) max_M = om;
    }

    void* stage = ctx->pinned.acquire_h2d_async(bytes, ctx->stream);
    if (!stage) return -1;
    std::memcpy(stage, ops_words, bytes);
    if (!ctx->gpu->memcpy_h2d_async(ctx->d_prog, stage, bytes, ctx->stream)) return -1;
    if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
    ctx->pinned.reset_h2d_cursor();

    ctx->prog_num_ops = num_ops;
    ctx->prog_max_M = max_M;
    return 0;
}

HS_EXPORT int cvm_execute_range(
    void* handle, uint32_t start_op, uint32_t count, uint32_t M_override, uint32_t max_blocks, int sync)
{
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx || !ctx->k_vm_exec || !ctx->arena.base() || !ctx->d_prog || ctx->prog_num_ops == 0u) {
        return -1;
    }
    if (start_op >= ctx->prog_num_ops) return -1;

    const uint32_t max_avail = ctx->prog_num_ops - start_op;
    const uint32_t nops = (count == 0u || count > max_avail) ? max_avail : count;
    const uint32_t M = (M_override > 0u) ? M_override : ctx->prog_max_M;
    if (M == 0u) return 0;
    const uint32_t cap = (max_blocks > 0u) ? max_blocks : 64u;
    const uint32_t grid_x = (M < cap) ? M : cap;

    void* arena_p = ctx->arena.base();
    void* prog_p = static_cast<uint8_t*>(ctx->d_prog) + static_cast<size_t>(start_op) * 64u;
    uint32_t nops_arg = nops;
    void* scratch_p = ctx->d_sync_scratch;
    void* args[] = {&arena_p, &prog_p, &nops_arg, &scratch_p};

    const bool has_ev = ctx->ev_start && ctx->ev_end && ctx->gpu->has_events();
    if (has_ev && !ctx->timing_started) {
        ctx->gpu->event_record(ctx->ev_start, ctx->stream);
        ctx->timing_started = true;
    }

    if (!ctx->gpu->launch(ctx->k_vm_exec, grid_x, 1u, 1u, 256u, 1u, 1u, 0u, ctx->stream, args)) {
        return -1;
    }

    if (sync != 0) {
        if (has_ev && ctx->timing_started) ctx->gpu->event_record(ctx->ev_end, ctx->stream);
        if (!ctx->gpu->sync_stream(ctx->stream)) return -1;
        ctx->pinned.reset_h2d_cursor();
        if (has_ev && ctx->timing_started) {
            float ms = 0.0f;
            if (ctx->gpu->event_elapsed_ms(ms, ctx->ev_start, ctx->ev_end)) {
                ctx->last_ms = ms;
            }
        }
        ctx->timing_started = false;
    }
    return 0;
}

HS_EXPORT int cvm_execute(void* handle, uint32_t M_override, uint32_t max_blocks, int sync) {
    auto* ctx = static_cast<ChronoVMCtx*>(handle);
    if (!ctx) return -1;
    return cvm_execute_range(handle, 0u, ctx->prog_num_ops, M_override, max_blocks, sync);
}
