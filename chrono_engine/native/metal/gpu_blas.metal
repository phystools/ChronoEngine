// metal/gpu_blas.metal — ChronoBLAS Apple Silicon Metal 3/4 Compute Suite (M1..M5+)
// License: MITNC-1.0 (https://github.com/phystools/ChronoEngine)
//
// Exact 1:1 9-kernel C-ABI mirror of `gpu_blas.gpu` matching `metal_backend.mm::lookup_kernel_arg_spec`.
// Zero C++ lambdas, zero 64-bit float types, <= 32,768 B threadgroup memory, pure LF.
// Uses Apple Silicon hardware `simdgroup_float8x8`, `simdgroup_half8x8`, and `simdgroup_bfloat8x8` (Apple9+).

#include "chrono_metal_common.h"

constant uint CBLAS_ACT_MASK        = 0x7u;
constant uint CBLAS_ACT_LINEAR      = 7u;
constant uint CBLAS_FLAG_TRANS_A    = (1u << 3);
constant uint CBLAS_FLAG_TRANS_B    = (1u << 4);
constant uint CBLAS_FLAG_USE_BF16   = (1u << 5);
constant uint CBLAS_FLAG_ALLOW_TF32 = (1u << 6);
constant uint CBLAS_FLAG_ACCUM_RES  = (1u << 7);
// Host-set epilogue modifiers (skinny_tc + splitk_reduce only; ABI-stable):
//   RES_TC     : `res`/`res_f32` holds FP16/BF16 (ushort) data instead of FP32.
//   SCALAR_EPI : host detected a non-16B-aligned bias/res/out (or 8B for TC) slice -> scalar path.
constant uint CBLAS_FLAG_RES_TC     = (1u << 16);
constant uint CBLAS_FLAG_SCALAR_EPI = (1u << 17);
constant uint CBLAS_GROUP_M_SHIFT   = 8u;
constant uint CBLAS_GROUP_M_MASK    = 0xFu;

inline float cblas_apply_act_mtl(float x, uint mode) {
    if (mode == CBLAS_ACT_LINEAR) return x;
    if (mode == 0u) return hs_gelu_tanh_f32(x);
    if (mode == 1u) return hs_silu_f32(x);
    if (mode == 2u) return hs_safe_softplus_f32(x);
    if (mode == 3u) return fmax(x, 0.0f);
    if (mode == 4u) return (x > 0.0f) ? x : (exp(x) - 1.0f);
    return x;
}

inline float cblas_tc_to_f32_mtl(ushort bits, bool use_bf16) {
    return use_bf16 ? hs_bf16_to_f32(bits) : hs_f16_to_f32(bits);
}

inline ushort cblas_f32_to_tc_mtl(float x, bool use_bf16) {
    return use_bf16 ? hs_f32_to_bf16_rne(x) : hs_f32_to_f16_rne(x);
}

inline uint cblas_pack_f32x2_tc_mtl(float a, float b, bool use_bf16) {
    const ushort h0 = cblas_f32_to_tc_mtl(a, use_bf16);
    const ushort h1 = cblas_f32_to_tc_mtl(b, use_bf16);
    return static_cast<uint>(h0) | (static_cast<uint>(h1) << 16);
}

inline half cblas_tc_to_half_mtl(ushort bits, bool use_bf16) {
    if (use_bf16) {
        return static_cast<half>(clamp(hs_bf16_to_f32(bits), -65504.0f, 65504.0f));
    }
    return as_type<half>(bits);
}

inline float cblas_dot_u32_pair_mtl(uint pa, uint pb, float acc, bool use_bf16) {
    if (use_bf16) {
        const float a0 = as_type<float>((pa & 0xFFFFu) << 16);
        const float a1 = as_type<float>(pa & 0xFFFF0000u);
        const float b0 = as_type<float>((pb & 0xFFFFu) << 16);
        const float b1 = as_type<float>(pb & 0xFFFF0000u);
        acc = fma(a0, b0, acc);
        acc = fma(a1, b1, acc);
        return acc;
    }
    const half2 ah = as_type<half2>(pa);
    const half2 bh = as_type<half2>(pb);
    acc = fma(static_cast<float>(ah.x), static_cast<float>(bh.x), acc);
    acc = fma(static_cast<float>(ah.y), static_cast<float>(bh.y), acc);
    return acc;
}

inline void cblas_swizzle_tile_mtl(uint flags, uint3 tgid, uint3 ntg, thread uint& tile_m, thread uint& tile_n) {
    const uint tiles_n = ntg.x;
    const uint tiles_m = ntg.y;
    uint group_m = (flags >> CBLAS_GROUP_M_SHIFT) & CBLAS_GROUP_M_MASK;
    if (group_m == 0u) group_m = 8u;
    if (group_m == 1u || tiles_m <= 1u || tiles_n <= 1u) {
        tile_m = tgid.y;
        tile_n = tgid.x;
        return;
    }
    const uint pid = tgid.y * tiles_n + tgid.x;
    const uint tiles_in_group = group_m * tiles_n;
    const uint group_id = pid / tiles_in_group;
    const uint first_m = group_id * group_m;
    const uint rem_m = tiles_m - first_m;
    const uint cur_gm = (rem_m < group_m) ? rem_m : group_m;
    const uint in_grp = pid - group_id * tiles_in_group;
    tile_m = first_m + (in_grp % cur_gm);
    tile_n = in_grp / cur_gm;
}

inline float cblas_load_a_f32_mtl(
    const device float* A, uint gm, uint gk, uint M, uint K, bool trans_a)
{
    if (gm >= M || gk >= K) return 0.0f;
    const ulong idx = trans_a
        ? (static_cast<ulong>(gk) * static_cast<ulong>(M) + static_cast<ulong>(gm))
        : (static_cast<ulong>(gm) * static_cast<ulong>(K) + static_cast<ulong>(gk));
    return A[idx];
}

inline float cblas_load_b_f32_mtl(
    const device float* B, uint gk, uint gn, uint K, uint N, bool trans_b)
{
    if (gk >= K || gn >= N) return 0.0f;
    const ulong idx = trans_b
        ? (static_cast<ulong>(gn) * static_cast<ulong>(K) + static_cast<ulong>(gk))
        : (static_cast<ulong>(gk) * static_cast<ulong>(N) + static_cast<ulong>(gn));
    return B[idx];
}

inline ushort cblas_load_a_u16_mtl(
    const device ushort* A, uint gm, uint gk, uint M, uint K, bool trans_a)
{
    if (gm >= M || gk >= K) return 0u;
    const ulong idx = trans_a
        ? (static_cast<ulong>(gk) * static_cast<ulong>(M) + static_cast<ulong>(gm))
        : (static_cast<ulong>(gm) * static_cast<ulong>(K) + static_cast<ulong>(gk));
    return A[idx];
}

inline ushort cblas_load_b_u16_mtl(
    const device ushort* B, uint gk, uint gn, uint K, uint N, bool trans_b)
{
    if (gk >= K || gn >= N) return 0u;
    const ulong idx = trans_b
        ? (static_cast<ulong>(gn) * static_cast<ulong>(K) + static_cast<ulong>(gk))
        : (static_cast<ulong>(gk) * static_cast<ulong>(N) + static_cast<ulong>(gn));
    return B[idx];
}

// ============================================================================
// 1. Skinny FP32 Split-K GEMV/GEMM ("PPPPPUUUUUU") — 4,096 B threadgroup mem
// ============================================================================
struct Args_chrono_blas_skinny_splitk_f32 {
    const device float* X;
    const device float* W;
    const device float* bias;
    const device float* res;
    device float*       out_or_partials;
    uint  M, N, K;
    float alpha, beta;
    uint  flags;
};

kernel void chrono_blas_skinny_splitk_f32(
    constant Args_chrono_blas_skinny_splitk_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    if (a.M == 0u || a.N == 0u || a.K == 0u) return;

    const uint lane32  = tid & 31u;
    const uint wid32   = tid >> 5;
    const uint row0    = tgid.y * 8u;
    if (row0 >= a.M) return;
    const uint m_cnt   = (a.M - row0 < 8u) ? (a.M - row0) : 8u;

    const uint split_k = ntg.z;
    const uint ks_id   = tgid.z;
    const uint k_per   = (((a.K + split_k - 1u) / split_k) + 15u) & ~15u;
    const uint k_beg   = ks_id * k_per;
    const uint k_end   = (k_beg < a.K) ? ((k_beg + k_per < a.K) ? (k_beg + k_per) : a.K) : k_beg;

    const bool trans_a   = (a.flags & CBLAS_FLAG_TRANS_A) != 0u;
    const bool trans_b   = (a.flags & CBLAS_FLAG_TRANS_B) != 0u;
    const bool accum_res = (a.flags & CBLAS_FLAG_ACCUM_RES) != 0u;
    const uint act_m     = a.flags & CBLAS_ACT_MASK;

    threadgroup float s_X[8][128];

    float acc[8];
    for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0f;
    const uint c4 = lane32 << 2;

    if (trans_b) {
        const uint gn = tgid.x * 8u + wid32;
        const bool n_ok = (gn < a.N);
        const device float* w_row = n_ok ? (a.W + static_cast<ulong>(gn) * static_cast<ulong>(a.K)) : a.W;

        for (uint k0 = k_beg; k0 < k_end; k0 += 128u) {
            const uint gk4 = k0 + c4;
            if (wid32 < m_cnt) {
                const uint gm = row0 + wid32;
                for (uint t = 0u; t < 4u; ++t) {
                    const uint gk = gk4 + t;
                    s_X[wid32][c4 + t] = (gk < k_end) ? cblas_load_a_f32_mtl(a.X, gm, gk, a.M, a.K, trans_a) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (n_ok) {
                float4 wv;
                wv.x = (gk4 + 0u < k_end) ? w_row[gk4 + 0u] : 0.0f;
                wv.y = (gk4 + 1u < k_end) ? w_row[gk4 + 1u] : 0.0f;
                wv.z = (gk4 + 2u < k_end) ? w_row[gk4 + 2u] : 0.0f;
                wv.w = (gk4 + 3u < k_end) ? w_row[gk4 + 3u] : 0.0f;
                for (uint r = 0u; r < m_cnt; ++r) {
                    const float4 xv = *reinterpret_cast<const threadgroup float4*>(&s_X[r][c4]);
                    acc[r] = fma(xv.x, wv.x, acc[r]);
                    acc[r] = fma(xv.y, wv.y, acc[r]);
                    acc[r] = fma(xv.z, wv.z, acc[r]);
                    acc[r] = fma(xv.w, wv.w, acc[r]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n_ok) {
            const float b_val = (split_k == 1u && a.bias != nullptr) ? a.bias[gn] : 0.0f;
            const ulong slice_off = static_cast<ulong>(ks_id) * static_cast<ulong>(a.M) * static_cast<ulong>(a.N);
            for (uint r = 0u; r < m_cnt; ++r) {
                const float sum = simd_sum(acc[r]);
                if (lane32 == 0u) {
                    const ulong idx = static_cast<ulong>(row0 + r) * static_cast<ulong>(a.N) + static_cast<ulong>(gn);
                    if (split_k == 1u) {
                        float val = a.alpha * sum + b_val;
                        if (a.beta != 0.0f) {
                            if (a.res != nullptr) val = fma(a.beta, a.res[idx], val);
                            else if (accum_res) val = fma(a.beta, a.out_or_partials[idx], val);
                        }
                        a.out_or_partials[idx] = cblas_apply_act_mtl(val, act_m);
                    } else {
                        a.out_or_partials[slice_off + idx] = sum;
                    }
                }
            }
        }
        return;
    }

    const uint gn = tgid.x * 32u + lane32;
    const bool n_ok = (gn < a.N);
    for (uint k0 = k_beg; k0 < k_end; k0 += 128u) {
        const uint gk4 = k0 + c4;
        if (wid32 < m_cnt) {
            const uint gm = row0 + wid32;
            for (uint t = 0u; t < 4u; ++t) {
                const uint gk = gk4 + t;
                s_X[wid32][c4 + t] = (gk < k_end) ? cblas_load_a_f32_mtl(a.X, gm, gk, a.M, a.K, trans_a) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_ok) {
            const uint k_lim = (k_end - k0 < 128u) ? (k_end - k0) : 128u;
            for (uint kk = wid32; kk < k_lim; kk += 8u) {
                const float bv = a.W[static_cast<ulong>(k0 + kk) * static_cast<ulong>(a.N) + static_cast<ulong>(gn)];
                for (uint r = 0u; r < m_cnt; ++r) {
                    acc[r] = fma(s_X[r][kk], bv, acc[r]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float b_val = (split_k == 1u && n_ok && a.bias != nullptr) ? a.bias[gn] : 0.0f;
    const ulong slice_off = static_cast<ulong>(ks_id) * static_cast<ulong>(a.M) * static_cast<ulong>(a.N);
    for (uint r = 0u; r < m_cnt; ++r) {
        s_X[wid32][lane32] = acc[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid32 == 0u && n_ok) {
            const float sum = s_X[0][lane32] + s_X[1][lane32] + s_X[2][lane32] + s_X[3][lane32]
                            + s_X[4][lane32] + s_X[5][lane32] + s_X[6][lane32] + s_X[7][lane32];
            const ulong idx = static_cast<ulong>(row0 + r) * static_cast<ulong>(a.N) + static_cast<ulong>(gn);
            if (split_k == 1u) {
                float val = a.alpha * sum + b_val;
                if (a.beta != 0.0f) {
                    if (a.res != nullptr) val = fma(a.beta, a.res[idx], val);
                    else if (accum_res) val = fma(a.beta, a.out_or_partials[idx], val);
                }
                a.out_or_partials[idx] = cblas_apply_act_mtl(val, act_m);
            } else {
                a.out_or_partials[slice_off + idx] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 2. Skinny FP16/BF16 Split-K GEMV/GEMM ("PPPPPPPUUUUUU") — 4,096 B TG mem
// ============================================================================
struct Args_chrono_blas_skinny_splitk_tc_u16 {
    const device ushort* X_tc;
    const device float*  X_f32;
    const device ushort* W_tc;
    const device float*  bias;
    const device float*  res_f32;
    device float*        out_f32;
    device ushort*       out_tc;
    uint  M, N, K;
    float alpha, beta;
    uint  flags;
};

kernel void chrono_blas_skinny_splitk_tc_u16(
    constant Args_chrono_blas_skinny_splitk_tc_u16& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    if (a.M == 0u || a.N == 0u || a.K == 0u) return;

    const uint lane32  = tid & 31u;
    const uint wid32   = tid >> 5;
    const uint row0    = tgid.y * 8u;
    if (row0 >= a.M) return;
    const uint m_cnt   = (a.M - row0 < 8u) ? (a.M - row0) : 8u;

    const uint split_k = ntg.z;
    const uint ks_id   = tgid.z;
    const uint k_per   = (((a.K + split_k - 1u) / split_k) + 15u) & ~15u;
    const uint k_beg   = ks_id * k_per;
    const uint k_end   = (k_beg < a.K) ? ((k_beg + k_per < a.K) ? (k_beg + k_per) : a.K) : k_beg;

    const bool trans_a   = (a.flags & CBLAS_FLAG_TRANS_A) != 0u;
    const bool trans_b   = (a.flags & CBLAS_FLAG_TRANS_B) != 0u;
    const bool use_bf16  = (a.flags & CBLAS_FLAG_USE_BF16) != 0u;
    const bool accum_res = (a.flags & CBLAS_FLAG_ACCUM_RES) != 0u;
    const bool res_is_tc = (a.flags & CBLAS_FLAG_RES_TC) != 0u;
    const uint act_m     = a.flags & CBLAS_ACT_MASK;

    threadgroup uint s_X[8][128];

    float acc[8];
    for (uint r = 0u; r < 8u; ++r) acc[r] = 0.0f;
    const uint p4 = lane32 << 2;

    if (trans_b) {
        const uint gn = tgid.x * 8u + wid32;
        const bool n_ok = (gn < a.N);
        const device ushort* w_row = n_ok ? (a.W_tc + static_cast<ulong>(gn) * static_cast<ulong>(a.K)) : a.W_tc;

        for (uint k0 = k_beg; k0 < k_end; k0 += 256u) {
            if (wid32 < m_cnt) {
                const uint gm = row0 + wid32;
                const uint gk8 = k0 + (lane32 << 3);
                for (uint t = 0u; t < 4u; ++t) {
                    const uint g0 = gk8 + t * 2u;
                    const uint g1 = g0 + 1u;
                    uint packed = 0u;
                    if (a.X_tc != nullptr) {
                        const ushort h0 = (g0 < k_end) ? cblas_load_a_u16_mtl(a.X_tc, gm, g0, a.M, a.K, trans_a) : 0u;
                        const ushort h1 = (g1 < k_end) ? cblas_load_a_u16_mtl(a.X_tc, gm, g1, a.M, a.K, trans_a) : 0u;
                        packed = static_cast<uint>(h0) | (static_cast<uint>(h1) << 16);
                    } else if (a.X_f32 != nullptr) {
                        const float v0 = (g0 < k_end) ? cblas_load_a_f32_mtl(a.X_f32, gm, g0, a.M, a.K, trans_a) : 0.0f;
                        const float v1 = (g1 < k_end) ? cblas_load_a_f32_mtl(a.X_f32, gm, g1, a.M, a.K, trans_a) : 0.0f;
                        packed = cblas_pack_f32x2_tc_mtl(v0, v1, use_bf16);
                    }
                    s_X[wid32][p4 + t] = packed;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (n_ok) {
                const uint gk8 = k0 + (lane32 << 3);
                uint wv[4];
                for (uint t = 0u; t < 4u; ++t) {
                    const uint g0 = gk8 + t * 2u;
                    const uint g1 = g0 + 1u;
                    const ushort h0 = (g0 < k_end) ? w_row[g0] : 0u;
                    const ushort h1 = (g1 < k_end) ? w_row[g1] : 0u;
                    wv[t] = static_cast<uint>(h0) | (static_cast<uint>(h1) << 16);
                }
                for (uint r = 0u; r < m_cnt; ++r) {
                    const uint4 xv = *reinterpret_cast<const threadgroup uint4*>(&s_X[r][p4]);
                    acc[r] = cblas_dot_u32_pair_mtl(xv.x, wv[0], acc[r], use_bf16);
                    acc[r] = cblas_dot_u32_pair_mtl(xv.y, wv[1], acc[r], use_bf16);
                    acc[r] = cblas_dot_u32_pair_mtl(xv.z, wv[2], acc[r], use_bf16);
                    acc[r] = cblas_dot_u32_pair_mtl(xv.w, wv[3], acc[r], use_bf16);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (n_ok) {
            const float b_val = (split_k == 1u && a.bias != nullptr) ? a.bias[gn] : 0.0f;
            const ulong slice_off = static_cast<ulong>(ks_id) * static_cast<ulong>(a.M) * static_cast<ulong>(a.N);
            for (uint r = 0u; r < m_cnt; ++r) {
                const float sum = simd_sum(acc[r]);
                if (lane32 == 0u) {
                    const ulong idx = static_cast<ulong>(row0 + r) * static_cast<ulong>(a.N) + static_cast<ulong>(gn);
                    if (split_k == 1u) {
                        float val = a.alpha * sum + b_val;
                        if (a.beta != 0.0f) {
                            if (a.res_f32 != nullptr) val = fma(a.beta, res_is_tc ? cblas_tc_to_f32_mtl(reinterpret_cast<const device ushort*>(a.res_f32)[idx], use_bf16) : a.res_f32[idx], val);
                            else if (accum_res && a.out_f32 != nullptr) val = fma(a.beta, a.out_f32[idx], val);
                            else if (accum_res && a.out_tc  != nullptr) val = fma(a.beta, cblas_tc_to_f32_mtl(a.out_tc[idx], use_bf16), val);
                        }
                        val = cblas_apply_act_mtl(val, act_m);
                        if (a.out_f32 != nullptr) a.out_f32[idx] = val;
                        if (a.out_tc  != nullptr) a.out_tc[idx]  = cblas_f32_to_tc_mtl(val, use_bf16);
                    } else if (a.out_f32 != nullptr) {
                        a.out_f32[slice_off + idx] = sum;
                    }
                }
            }
        }
        return;
    }

    const uint gn = tgid.x * 32u + lane32;
    const bool n_ok = (gn < a.N);
    for (uint k0 = k_beg; k0 < k_end; k0 += 256u) {
        if (wid32 < m_cnt) {
            const uint gm = row0 + wid32;
            const uint gk8 = k0 + (lane32 << 3);
            for (uint t = 0u; t < 4u; ++t) {
                const uint g0 = gk8 + t * 2u;
                const uint g1 = g0 + 1u;
                uint packed = 0u;
                if (a.X_tc != nullptr) {
                    const ushort h0 = (g0 < k_end) ? cblas_load_a_u16_mtl(a.X_tc, gm, g0, a.M, a.K, trans_a) : 0u;
                    const ushort h1 = (g1 < k_end) ? cblas_load_a_u16_mtl(a.X_tc, gm, g1, a.M, a.K, trans_a) : 0u;
                    packed = static_cast<uint>(h0) | (static_cast<uint>(h1) << 16);
                } else if (a.X_f32 != nullptr) {
                    const float v0 = (g0 < k_end) ? cblas_load_a_f32_mtl(a.X_f32, gm, g0, a.M, a.K, trans_a) : 0.0f;
                    const float v1 = (g1 < k_end) ? cblas_load_a_f32_mtl(a.X_f32, gm, g1, a.M, a.K, trans_a) : 0.0f;
                    packed = cblas_pack_f32x2_tc_mtl(v0, v1, use_bf16);
                }
                s_X[wid32][p4 + t] = packed;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_ok) {
            const uint k_pairs = ((k_end - k0 < 256u ? (k_end - k0) : 256u) + 1u) >> 1;
            for (uint kp = wid32; kp < k_pairs; kp += 8u) {
                const uint gk0 = k0 + (kp << 1);
                const uint gk1 = gk0 + 1u;
                const ushort b0 = (gk0 < k_end) ? a.W_tc[static_cast<ulong>(gk0) * static_cast<ulong>(a.N) + static_cast<ulong>(gn)] : 0u;
                const ushort b1 = (gk1 < k_end) ? a.W_tc[static_cast<ulong>(gk1) * static_cast<ulong>(a.N) + static_cast<ulong>(gn)] : 0u;
                const uint bp = static_cast<uint>(b0) | (static_cast<uint>(b1) << 16);
                for (uint r = 0u; r < m_cnt; ++r) {
                    acc[r] = cblas_dot_u32_pair_mtl(s_X[r][kp], bp, acc[r], use_bf16);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* s_red = reinterpret_cast<threadgroup float*>(&s_X[0][0]);
    const float b_val = (split_k == 1u && n_ok && a.bias != nullptr) ? a.bias[gn] : 0.0f;
    const ulong slice_off = static_cast<ulong>(ks_id) * static_cast<ulong>(a.M) * static_cast<ulong>(a.N);
    for (uint r = 0u; r < m_cnt; ++r) {
        s_red[wid32 * 32u + lane32] = acc[r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid32 == 0u && n_ok) {
            const float sum = s_red[0u * 32u + lane32] + s_red[1u * 32u + lane32]
                            + s_red[2u * 32u + lane32] + s_red[3u * 32u + lane32]
                            + s_red[4u * 32u + lane32] + s_red[5u * 32u + lane32]
                            + s_red[6u * 32u + lane32] + s_red[7u * 32u + lane32];
            const ulong idx = static_cast<ulong>(row0 + r) * static_cast<ulong>(a.N) + static_cast<ulong>(gn);
            if (split_k == 1u) {
                float val = a.alpha * sum + b_val;
                if (a.beta != 0.0f) {
                    if (a.res_f32 != nullptr) val = fma(a.beta, res_is_tc ? cblas_tc_to_f32_mtl(reinterpret_cast<const device ushort*>(a.res_f32)[idx], use_bf16) : a.res_f32[idx], val);
                    else if (accum_res && a.out_f32 != nullptr) val = fma(a.beta, a.out_f32[idx], val);
                    else if (accum_res && a.out_tc  != nullptr) val = fma(a.beta, cblas_tc_to_f32_mtl(a.out_tc[idx], use_bf16), val);
                }
                val = cblas_apply_act_mtl(val, act_m);
                if (a.out_f32 != nullptr) a.out_f32[idx] = val;
                if (a.out_tc  != nullptr) a.out_tc[idx]  = cblas_f32_to_tc_mtl(val, use_bf16);
            } else if (a.out_f32 != nullptr) {
                a.out_f32[slice_off + idx] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 3. Split-K Deterministic Reduction + Fused Epilogue ("PPPPPUUUUUU") — 0 B TG mem
// ============================================================================
struct Args_chrono_blas_splitk_reduce_epilogue_f32 {
    const device float* partials;
    const device float* bias;
    const device float* res;
    device float*       out_f32;
    device ushort*      out_tc;
    uint  M, N, split_k;
    float alpha, beta;
    uint  flags;
};

kernel void chrono_blas_splitk_reduce_epilogue_f32(
    constant Args_chrono_blas_splitk_reduce_epilogue_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    if (a.M == 0u || a.N == 0u || a.split_k == 0u) return;

    const bool use_bf16  = (a.flags & CBLAS_FLAG_USE_BF16) != 0u;
    const bool accum_res = (a.flags & CBLAS_FLAG_ACCUM_RES) != 0u;
    const bool res_is_tc = (a.flags & CBLAS_FLAG_RES_TC) != 0u;
    const uint act_m     = a.flags & CBLAS_ACT_MASK;

    const ulong tid64 = static_cast<ulong>(tgid.x) * 256ul + static_cast<ulong>(tid);
    const ulong total = static_cast<ulong>(a.M) * static_cast<ulong>(a.N);

    // Vector path requires N % 4 == 0 AND host-verified 16B (8B for ushort) pointer alignment.
    if (((a.N & 3u) == 0u) && ((a.flags & CBLAS_FLAG_SCALAR_EPI) == 0u)) {
        const ulong total4 = total >> 2;
        if (tid64 >= total4) return;
        const uint n4 = a.N >> 2;
        const uint col4 = static_cast<uint>(tid64 % static_cast<ulong>(n4));
        const device float4* p4 = reinterpret_cast<const device float4*>(a.partials);
        float4 s = float4(0.0f);
        for (uint z = 0u; z < a.split_k; ++z) {
            s += p4[static_cast<ulong>(z) * total4 + tid64];
        }
        s *= a.alpha;
        if (a.bias != nullptr) {
            s += reinterpret_cast<const device float4*>(a.bias)[col4];
        }
        if (a.beta != 0.0f) {
            if (a.res != nullptr && res_is_tc) {
                const ushort4 q4 = reinterpret_cast<const device ushort4*>(a.res)[tid64];
                s.x = fma(a.beta, cblas_tc_to_f32_mtl(q4.x, use_bf16), s.x);
                s.y = fma(a.beta, cblas_tc_to_f32_mtl(q4.y, use_bf16), s.y);
                s.z = fma(a.beta, cblas_tc_to_f32_mtl(q4.z, use_bf16), s.z);
                s.w = fma(a.beta, cblas_tc_to_f32_mtl(q4.w, use_bf16), s.w);
            } else if (a.res != nullptr) {
                s = fma(float4(a.beta), reinterpret_cast<const device float4*>(a.res)[tid64], s);
            } else if (accum_res && a.out_f32 != nullptr) {
                s = fma(float4(a.beta), reinterpret_cast<const device float4*>(a.out_f32)[tid64], s);
            } else if (accum_res && a.out_tc != nullptr) {
                const ushort4 r4 = reinterpret_cast<const device ushort4*>(a.out_tc)[tid64];
                s.x = fma(a.beta, cblas_tc_to_f32_mtl(r4.x, use_bf16), s.x);
                s.y = fma(a.beta, cblas_tc_to_f32_mtl(r4.y, use_bf16), s.y);
                s.z = fma(a.beta, cblas_tc_to_f32_mtl(r4.z, use_bf16), s.z);
                s.w = fma(a.beta, cblas_tc_to_f32_mtl(r4.w, use_bf16), s.w);
            }
        }
        s.x = cblas_apply_act_mtl(s.x, act_m);
        s.y = cblas_apply_act_mtl(s.y, act_m);
        s.z = cblas_apply_act_mtl(s.z, act_m);
        s.w = cblas_apply_act_mtl(s.w, act_m);
        if (a.out_f32 != nullptr) {
            reinterpret_cast<device float4*>(a.out_f32)[tid64] = s;
        }
        if (a.out_tc != nullptr) {
            reinterpret_cast<device ushort4*>(a.out_tc)[tid64] = ushort4(
                cblas_f32_to_tc_mtl(s.x, use_bf16),
                cblas_f32_to_tc_mtl(s.y, use_bf16),
                cblas_f32_to_tc_mtl(s.z, use_bf16),
                cblas_f32_to_tc_mtl(s.w, use_bf16));
        }
        return;
    }

    if (tid64 >= total) return;
    const uint gn = static_cast<uint>(tid64 % static_cast<ulong>(a.N));
    float s = 0.0f;
    for (uint z = 0u; z < a.split_k; ++z) {
        s += a.partials[static_cast<ulong>(z) * total + tid64];
    }
    float val = a.alpha * s + (a.bias != nullptr ? a.bias[gn] : 0.0f);
    if (a.beta != 0.0f) {
        if (a.res != nullptr) val = fma(a.beta, res_is_tc ? cblas_tc_to_f32_mtl(reinterpret_cast<const device ushort*>(a.res)[tid64], use_bf16) : a.res[tid64], val);
        else if (accum_res && a.out_f32 != nullptr) val = fma(a.beta, a.out_f32[tid64], val);
        else if (accum_res && a.out_tc  != nullptr) val = fma(a.beta, cblas_tc_to_f32_mtl(a.out_tc[tid64], use_bf16), val);
    }
    val = cblas_apply_act_mtl(val, act_m);
    if (a.out_f32 != nullptr) a.out_f32[tid64] = val;
    if (a.out_tc  != nullptr) a.out_tc[tid64]  = cblas_f32_to_tc_mtl(val, use_bf16);
}

// ============================================================================
// 4. High-Occupancy 64x64x16 FP32 SGEMM ("PPPPPUUUUUU") — 8,704 B TG mem
// ============================================================================
struct Args_chrono_blas_sgemm_64x64_f32 {
    const device float* A;
    const device float* B;
    const device float* bias;
    const device float* res;
    device float*       Y;
    uint  M, N, K;
    float alpha, beta;
    uint  flags;
};

kernel void chrono_blas_sgemm_64x64_f32(
    constant Args_chrono_blas_sgemm_64x64_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    if (a.M == 0u || a.N == 0u || a.K == 0u) return;

    uint tile_m = 0u, tile_n = 0u;
    cblas_swizzle_tile_mtl(a.flags, tgid, ntg, tile_m, tile_n);
    const uint row0 = tile_m * 64u;
    const uint col0 = tile_n * 64u;
    if (row0 >= a.M || col0 >= a.N) return;

    const uint tx = tid & 15u;
    const uint ty = tid >> 4u;
    const bool trans_a   = (a.flags & CBLAS_FLAG_TRANS_A) != 0u;
    const bool trans_b   = (a.flags & CBLAS_FLAG_TRANS_B) != 0u;
    const bool accum_res = (a.flags & CBLAS_FLAG_ACCUM_RES) != 0u;
    const uint act_m     = a.flags & CBLAS_ACT_MASK;

    threadgroup float sA[16][68];
    threadgroup float sB[16][68];

    float acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    const uint l_k4 = (tid & 3u) << 2;
    const uint l_mn = tid >> 2u;

    for (uint k0 = 0u; k0 < a.K; k0 += 16u) {
        const uint gm = row0 + l_mn;
        const uint gn = col0 + l_mn;
        for (uint t = 0u; t < 4u; ++t) {
            sA[l_k4 + t][l_mn] = cblas_load_a_f32_mtl(a.A, gm, k0 + l_k4 + t, a.M, a.K, trans_a);
            sB[l_k4 + t][l_mn] = cblas_load_b_f32_mtl(a.B, k0 + l_k4 + t, gn, a.K, a.N, trans_b);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; ++kk) {
            const float4 a0 = *reinterpret_cast<const threadgroup float4*>(&sA[kk][ty * 4u]);
            const float4 b0 = *reinterpret_cast<const threadgroup float4*>(&sB[kk][tx * 4u]);
            const float av[4] = {a0.x, a0.y, a0.z, a0.w};
            const float bv[4] = {b0.x, b0.y, b0.z, b0.w};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fma(av[i], bv[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gn0 = col0 + tx * 4u;
    float b_vec[4];
    for (int j = 0; j < 4; ++j) {
        const uint gn = gn0 + static_cast<uint>(j);
        b_vec[j] = (a.bias != nullptr && gn < a.N) ? a.bias[gn] : 0.0f;
    }
    for (int i = 0; i < 4; ++i) {
        const uint gm = row0 + ty * 4u + static_cast<uint>(i);
        if (gm < a.M) {
            const ulong roff = static_cast<ulong>(gm) * static_cast<ulong>(a.N);
            for (int j = 0; j < 4; ++j) {
                const uint gn = gn0 + static_cast<uint>(j);
                if (gn < a.N) {
                    float val = a.alpha * acc[i][j] + b_vec[j];
                    if (a.beta != 0.0f) {
                        if (a.res != nullptr) val = fma(a.beta, a.res[roff + gn], val);
                        else if (accum_res) val = fma(a.beta, a.Y[roff + gn], val);
                    }
                    a.Y[roff + gn] = cblas_apply_act_mtl(val, act_m);
                }
            }
        }
    }
}

// ============================================================================
// 5. Peak-AI 128x64 FP32 SGEMM with Apple Silicon simdgroup_float8x8 ("PPPPPUUUUUU")
//    16,384 B TG mem (<= 32 KB): sA[128][16] + sB[16][64] -> reused for epilogue staging!
// ============================================================================
struct Args_chrono_blas_sgemm_128x64_f32 {
    const device float* A;
    const device float* B;
    const device float* bias;
    const device float* res;
    device float*       Y;
    uint  M, N, K;
    float alpha, beta;
    uint  flags;
};

kernel void chrono_blas_sgemm_128x64_f32(
    constant Args_chrono_blas_sgemm_128x64_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    if (a.M == 0u || a.N == 0u || a.K == 0u) return;

    uint tile_m = 0u, tile_n = 0u;
    cblas_swizzle_tile_mtl(a.flags, tgid, ntg, tile_m, tile_n);
    const uint row0 = tile_m * 128u;
    const uint col0 = tile_n * 64u;
    if (row0 >= a.M || col0 >= a.N) return;

    const bool trans_a   = (a.flags & CBLAS_FLAG_TRANS_A) != 0u;
    const bool trans_b   = (a.flags & CBLAS_FLAG_TRANS_B) != 0u;
    const bool accum_res = (a.flags & CBLAS_FLAG_ACCUM_RES) != 0u;
    const uint act_m     = a.flags & CBLAS_ACT_MASK;

    // 16,384 B shared storage (4096 floats):
    //   Compute phase: sA[128 * 16] (8,192 B) + sB[16 * 64] (4,096 B) = 12,288 B
    //   Epilogue phase: 8 simdgroups x 8x32 float staging (8 * 256 * 4 = 8,192 B)
    threadgroup float s_raw[4096];
    threadgroup float* sA = s_raw;
    threadgroup float* sB = s_raw + 2048u;

    const uint sg_y = sgid >> 1u; // 0..3 (32 rows/sg)
    const uint sg_x = sgid & 1u;  // 0..1 (32 cols/sg)

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint l_k4  = (tid & 3u) << 2u;
    const uint l_r64 = tid >> 2u;

    for (uint k0 = 0u; k0 < a.K; k0 += 16u) {
        for (uint p = 0u; p < 2u; ++p) {
            const uint lm = l_r64 + p * 64u;
            const uint gm = row0 + lm;
            for (uint t = 0u; t < 4u; ++t) {
                sA[lm * 16u + l_k4 + t] = cblas_load_a_f32_mtl(a.A, gm, k0 + l_k4 + t, a.M, a.K, trans_a);
            }
        }
        {
            const uint gn = col0 + l_r64;
            for (uint t = 0u; t < 4u; ++t) {
                sB[(l_k4 + t) * 64u + l_r64] = cblas_load_b_f32_mtl(a.B, k0 + l_k4 + t, gn, a.K, a.N, trans_b);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 ma[4], mb[4];
            for (int i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], sA + (sg_y * 32u + static_cast<uint>(i) * 8u) * 16u + kk, 16u, ulong2(0, 0), false);
            }
            for (int j = 0; j < 4; ++j) {
                simdgroup_load(mb[j], sB + kk * 64u + (sg_x * 32u + static_cast<uint>(j) * 8u), 64u, ulong2(0, 0), false);
            }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* s_sg = s_raw + sgid * 256u; // 8 x 32 floats per simdgroup
    const uint gn = col0 + sg_x * 32u + lane;
    const bool col_ok = (gn < a.N);
    const float b_val = (col_ok && a.bias != nullptr) ? a.bias[gn] : 0.0f;

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], s_sg + static_cast<uint>(j) * 8u, 32u, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (col_ok) {
            for (uint r = 0u; r < 8u; ++r) {
                const uint gm = row0 + sg_y * 32u + static_cast<uint>(i) * 8u + r;
                if (gm < a.M) {
                    const ulong idx = static_cast<ulong>(gm) * static_cast<ulong>(a.N) + static_cast<ulong>(gn);
                    float v = a.alpha * s_sg[r * 32u + lane] + b_val;
                    if (a.beta != 0.0f) {
                        if (a.res != nullptr) v = fma(a.beta, a.res[idx], v);
                        else if (accum_res) v = fma(a.beta, a.Y[idx], v);
                    }
                    a.Y[idx] = cblas_apply_act_mtl(v, act_m);
                }
            }
        }
        if (i < 3) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 6. Hardware simdgroup_half8x8 / simdgroup_bfloat8x8 128x64 GEMM ("PPPPPPPUUUUUU")
//    12,288 B TG mem (<= 32 KB), FP32 accumulation + fused epilogue.
// ============================================================================
struct Args_chrono_blas_hgemm_tc_128x64_u16 {
    const device ushort* A_tc;
    const device ushort* B_tc;
    const device float*  bias;
    const device float*  res_f32;
    const device ushort* res_tc;
    device float*        out_f32;
    device ushort*       out_tc;
    uint  M, N, K;
    float alpha, beta;
    uint  flags;
};

kernel void chrono_blas_hgemm_tc_128x64_u16(
    constant Args_chrono_blas_hgemm_tc_128x64_u16& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    if (a.M == 0u || a.N == 0u || a.K == 0u) return;

    uint tile_m = 0u, tile_n = 0u;
    cblas_swizzle_tile_mtl(a.flags, tgid, ntg, tile_m, tile_n);
    const uint row0 = tile_m * 128u;
    const uint col0 = tile_n * 64u;
    if (row0 >= a.M || col0 >= a.N) return;

    const bool trans_a   = (a.flags & CBLAS_FLAG_TRANS_A) != 0u;
    const bool trans_b   = (a.flags & CBLAS_FLAG_TRANS_B) != 0u;
    const bool use_bf16  = (a.flags & CBLAS_FLAG_USE_BF16) != 0u;
    const bool accum_res = (a.flags & CBLAS_FLAG_ACCUM_RES) != 0u;
    const uint act_m     = a.flags & CBLAS_ACT_MASK;

    // 12,288 B shared storage: sA[128 * 32] (8,192 B) + sB[32 * 64] (4,096 B) -> reused as 8x8x32 float epilogue (8,192 B)
    threadgroup float4 s_raw_f4[768];
    threadgroup ushort* s_raw = reinterpret_cast<threadgroup ushort*>(s_raw_f4);
    threadgroup ushort* sA_u16 = s_raw;
    threadgroup ushort* sB_u16 = s_raw + 4096u;

    const uint sg_y = sgid >> 1u;
    const uint sg_x = sgid & 1u;

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint l_k8  = (tid & 3u) << 3u;
    const uint l_r64 = tid >> 2u;

    for (uint k0 = 0u; k0 < a.K; k0 += 32u) {
#if HS_HAS_BF16
        if (use_bf16) {
            for (uint p = 0u; p < 2u; ++p) {
                const uint lm = l_r64 + p * 64u;
                const uint gm = row0 + lm;
                for (uint t = 0u; t < 8u; ++t) {
                    sA_u16[lm * 32u + l_k8 + t] = cblas_load_a_u16_mtl(a.A_tc, gm, k0 + l_k8 + t, a.M, a.K, trans_a);
                }
            }
            {
                const uint gn = col0 + l_r64;
                for (uint t = 0u; t < 8u; ++t) {
                    sB_u16[(l_k8 + t) * 64u + l_r64] = cblas_load_b_u16_mtl(a.B_tc, k0 + l_k8 + t, gn, a.K, a.N, trans_b);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup bfloat* sA_bf = reinterpret_cast<threadgroup bfloat*>(sA_u16);
            threadgroup bfloat* sB_bf = reinterpret_cast<threadgroup bfloat*>(sB_u16);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_bfloat8x8 ma[4], mb[4];
                for (int i = 0; i < 4; ++i) {
                    simdgroup_load(ma[i], sA_bf + (sg_y * 32u + static_cast<uint>(i) * 8u) * 32u + kk, 32u, ulong2(0, 0), false);
                }
                for (int j = 0; j < 4; ++j) {
                    simdgroup_load(mb[j], sB_bf + kk * 64u + (sg_x * 32u + static_cast<uint>(j) * 8u), 64u, ulong2(0, 0), false);
                }
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
#endif
        threadgroup half* sA_h = reinterpret_cast<threadgroup half*>(sA_u16);
        threadgroup half* sB_h = reinterpret_cast<threadgroup half*>(sB_u16);
        for (uint p = 0u; p < 2u; ++p) {
            const uint lm = l_r64 + p * 64u;
            const uint gm = row0 + lm;
            for (uint t = 0u; t < 8u; ++t) {
                sA_h[lm * 32u + l_k8 + t] = cblas_tc_to_half_mtl(
                    cblas_load_a_u16_mtl(a.A_tc, gm, k0 + l_k8 + t, a.M, a.K, trans_a), use_bf16);
            }
        }
        {
            const uint gn = col0 + l_r64;
            for (uint t = 0u; t < 8u; ++t) {
                sB_h[(l_k8 + t) * 64u + l_r64] = cblas_tc_to_half_mtl(
                    cblas_load_b_u16_mtl(a.B_tc, k0 + l_k8 + t, gn, a.K, a.N, trans_b), use_bf16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma[4], mb[4];
            for (int i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], sA_h + (sg_y * 32u + static_cast<uint>(i) * 8u) * 32u + kk, 32u, ulong2(0, 0), false);
            }
            for (int j = 0; j < 4; ++j) {
                simdgroup_load(mb[j], sB_h + kk * 64u + (sg_x * 32u + static_cast<uint>(j) * 8u), 64u, ulong2(0, 0), false);
            }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* s_sg = reinterpret_cast<threadgroup float*>(s_raw_f4) + sgid * 256u;
    const uint gn = col0 + sg_x * 32u + lane;
    const bool col_ok = (gn < a.N);
    const float b_val = (col_ok && a.bias != nullptr) ? a.bias[gn] : 0.0f;

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], s_sg + static_cast<uint>(j) * 8u, 32u, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (col_ok) {
            for (uint r = 0u; r < 8u; ++r) {
                const uint gm = row0 + sg_y * 32u + static_cast<uint>(i) * 8u + r;
                if (gm < a.M) {
                    const ulong idx = static_cast<ulong>(gm) * static_cast<ulong>(a.N) + static_cast<ulong>(gn);
                    float v = a.alpha * s_sg[r * 32u + lane] + b_val;
                    if (a.beta != 0.0f) {
                        if (a.res_f32 != nullptr) v = fma(a.beta, a.res_f32[idx], v);
                        else if (a.res_tc != nullptr) v = fma(a.beta, cblas_tc_to_f32_mtl(a.res_tc[idx], use_bf16), v);
                        else if (accum_res && a.out_f32 != nullptr) v = fma(a.beta, a.out_f32[idx], v);
                        else if (accum_res && a.out_tc  != nullptr) v = fma(a.beta, cblas_tc_to_f32_mtl(a.out_tc[idx], use_bf16), v);
                    }
                    v = cblas_apply_act_mtl(v, act_m);
                    if (a.out_f32 != nullptr) a.out_f32[idx] = v;
                    if (a.out_tc  != nullptr) a.out_tc[idx]  = cblas_f32_to_tc_mtl(v, use_bf16);
                }
            }
        }
        if (i < 3) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 7. Fused Single-X-Load Dual-Projection SwiGLU FP32 ("PPPPPPUUUU") — 8,960 B TG mem
// ============================================================================
struct Args_chrono_blas_fused_swiglu_f32 {
    const device float* X;
    const device float* W_gate;
    const device float* W_up;
    const device float* b_gate;
    const device float* b_up;
    device float*       Y;
    uint M, N, K, flags;
};

kernel void chrono_blas_fused_swiglu_f32(
    constant Args_chrono_blas_fused_swiglu_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    if (a.M == 0u || a.N == 0u || a.K == 0u) return;

    uint tile_m = 0u, tile_n = 0u;
    cblas_swizzle_tile_mtl(a.flags, tgid, ntg, tile_m, tile_n);
    const uint row0 = tile_m * 64u;
    const uint col0 = tile_n * 32u;
    if (row0 >= a.M || col0 >= a.N) return;

    const uint tx = tid & 15u;
    const uint ty = tid >> 4u;
    const bool trans_b = (a.flags & CBLAS_FLAG_TRANS_B) != 0u;

    threadgroup float sX[16][68];
    threadgroup float sWg[16][36];
    threadgroup float sWu[16][36];

    float acc_g[4][2];
    float acc_u[4][2];
    for (int i = 0; i < 4; ++i) {
        acc_g[i][0] = 0.0f; acc_g[i][1] = 0.0f;
        acc_u[i][0] = 0.0f; acc_u[i][1] = 0.0f;
    }

    const uint l_k4  = (tid & 3u) << 2u;
    const uint l_m64 = tid >> 2u;
    const uint w_sel = tid >> 7u;
    const uint w_tid = tid & 127u;
    const uint w_n32 = w_tid >> 2u;
    const uint w_k4  = (w_tid & 3u) << 2u;

    for (uint k0 = 0u; k0 < a.K; k0 += 16u) {
        const uint gm = row0 + l_m64;
        for (uint t = 0u; t < 4u; ++t) {
            const uint gk = k0 + l_k4 + t;
            sX[l_k4 + t][l_m64] = (gm < a.M && gk < a.K) ? a.X[static_cast<ulong>(gm) * a.K + gk] : 0.0f;
        }
        const uint gn = col0 + w_n32;
        if (w_sel == 0u) {
            for (uint t = 0u; t < 4u; ++t) {
                sWg[w_k4 + t][w_n32] = cblas_load_b_f32_mtl(a.W_gate, k0 + w_k4 + t, gn, a.K, a.N, trans_b);
            }
        } else {
            for (uint t = 0u; t < 4u; ++t) {
                sWu[w_k4 + t][w_n32] = cblas_load_b_f32_mtl(a.W_up, k0 + w_k4 + t, gn, a.K, a.N, trans_b);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; ++kk) {
            const float4 x0 = *reinterpret_cast<const threadgroup float4*>(&sX[kk][ty * 4u]);
            const float2 g0 = *reinterpret_cast<const threadgroup float2*>(&sWg[kk][tx * 2u]);
            const float2 u0 = *reinterpret_cast<const threadgroup float2*>(&sWu[kk][tx * 2u]);
            const float xv[4] = {x0.x, x0.y, x0.z, x0.w};
            for (int i = 0; i < 4; ++i) {
                acc_g[i][0] = fma(xv[i], g0.x, acc_g[i][0]);
                acc_g[i][1] = fma(xv[i], g0.y, acc_g[i][1]);
                acc_u[i][0] = fma(xv[i], u0.x, acc_u[i][0]);
                acc_u[i][1] = fma(xv[i], u0.y, acc_u[i][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint gn0 = col0 + tx * 2u;
    const uint gn1 = gn0 + 1u;
    const float bg0 = (a.b_gate != nullptr && gn0 < a.N) ? a.b_gate[gn0] : 0.0f;
    const float bg1 = (a.b_gate != nullptr && gn1 < a.N) ? a.b_gate[gn1] : 0.0f;
    const float bu0 = (a.b_up   != nullptr && gn0 < a.N) ? a.b_up[gn0]   : 0.0f;
    const float bu1 = (a.b_up   != nullptr && gn1 < a.N) ? a.b_up[gn1]   : 0.0f;

    for (int i = 0; i < 4; ++i) {
        const uint gm = row0 + ty * 4u + static_cast<uint>(i);
        if (gm < a.M) {
            const ulong roff = static_cast<ulong>(gm) * static_cast<ulong>(a.N);
            if (gn0 < a.N) a.Y[roff + gn0] = hs_silu_f32(acc_g[i][0] + bg0) * (acc_u[i][0] + bu0);
            if (gn1 < a.N) a.Y[roff + gn1] = hs_silu_f32(acc_g[i][1] + bg1) * (acc_u[i][1] + bu1);
        }
    }
}

// ============================================================================
// 8. Fused Single-X-Load Dual-Projection SwiGLU FP16/BF16 TC ("PPPPPPPUUUU")
//    simdgroup_half8x8 / simdgroup_bfloat8x8, 16,384 B TG mem (<= 32 KB).
// ============================================================================
struct Args_chrono_blas_fused_swiglu_tc_u16 {
    const device ushort* X_tc;
    const device ushort* W_gate_tc;
    const device ushort* W_up_tc;
    const device float*  b_gate;
    const device float*  b_up;
    device float*        Y_f32;
    device ushort*       Y_tc;
    uint M, N, K, flags;
};

kernel void chrono_blas_fused_swiglu_tc_u16(
    constant Args_chrono_blas_fused_swiglu_tc_u16& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    if (a.M == 0u || a.N == 0u || a.K == 0u) return;

    uint tile_m = 0u, tile_n = 0u;
    cblas_swizzle_tile_mtl(a.flags, tgid, ntg, tile_m, tile_n);
    const uint row0 = tile_m * 64u;
    const uint col0 = tile_n * 32u;
    if (row0 >= a.M || col0 >= a.N) return;

    const bool trans_b  = (a.flags & CBLAS_FLAG_TRANS_B) != 0u;
    const bool use_bf16 = (a.flags & CBLAS_FLAG_USE_BF16) != 0u;

    // 16,384 B shared storage: compute needs 8,192 B (sX 4 KB + sWg 2 KB + sWu 2 KB);
    // epilogue uses 16,384 B (8 simdgroups x 2 x 16x16 floats for gate & up)!
    threadgroup float4 s_raw_f4[1024];
    threadgroup ushort* s_raw = reinterpret_cast<threadgroup ushort*>(s_raw_f4);
    threadgroup ushort* sX_u16  = s_raw;
    threadgroup ushort* sWg_u16 = s_raw + 2048u;
    threadgroup ushort* sWu_u16 = s_raw + 3072u;

    const uint sg_y = sgid >> 1u; // 0..3 (16 rows each = 64)
    const uint sg_x = sgid & 1u;  // 0..1 (16 cols each = 32)

    simdgroup_float8x8 acc_g[2][2];
    simdgroup_float8x8 acc_u[2][2];
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint l_k8  = (tid & 3u) << 3u;
    const uint l_m64 = tid >> 2u;
    const uint w_sel = tid >> 7u;
    const uint w_tid = tid & 127u;
    const uint w_n32 = w_tid >> 2u;
    const uint w_k8  = (w_tid & 3u) << 3u;

    for (uint k0 = 0u; k0 < a.K; k0 += 32u) {
#if HS_HAS_BF16
        if (use_bf16) {
            const uint gm = row0 + l_m64;
            for (uint t = 0u; t < 8u; ++t) {
                sX_u16[l_m64 * 32u + l_k8 + t] = cblas_load_a_u16_mtl(a.X_tc, gm, k0 + l_k8 + t, a.M, a.K, false);
            }
            const uint gn = col0 + w_n32;
            if (w_sel == 0u) {
                for (uint t = 0u; t < 8u; ++t) {
                    sWg_u16[(w_k8 + t) * 32u + w_n32] = cblas_load_b_u16_mtl(a.W_gate_tc, k0 + w_k8 + t, gn, a.K, a.N, trans_b);
                }
            } else {
                for (uint t = 0u; t < 8u; ++t) {
                    sWu_u16[(w_k8 + t) * 32u + w_n32] = cblas_load_b_u16_mtl(a.W_up_tc, k0 + w_k8 + t, gn, a.K, a.N, trans_b);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup bfloat* sX_bf  = reinterpret_cast<threadgroup bfloat*>(sX_u16);
            threadgroup bfloat* sWg_bf = reinterpret_cast<threadgroup bfloat*>(sWg_u16);
            threadgroup bfloat* sWu_bf = reinterpret_cast<threadgroup bfloat*>(sWu_u16);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_bfloat8x8 mx[2], mg[2], mu[2];
                for (int i = 0; i < 2; ++i) {
                    simdgroup_load(mx[i], sX_bf + (sg_y * 16u + static_cast<uint>(i) * 8u) * 32u + kk, 32u, ulong2(0, 0), false);
                }
                for (int j = 0; j < 2; ++j) {
                    simdgroup_load(mg[j], sWg_bf + kk * 32u + (sg_x * 16u + static_cast<uint>(j) * 8u), 32u, ulong2(0, 0), false);
                    simdgroup_load(mu[j], sWu_bf + kk * 32u + (sg_x * 16u + static_cast<uint>(j) * 8u), 32u, ulong2(0, 0), false);
                }
                for (int i = 0; i < 2; ++i) {
                    for (int j = 0; j < 2; ++j) {
                        simdgroup_multiply_accumulate(acc_g[i][j], mx[i], mg[j], acc_g[i][j]);
                        simdgroup_multiply_accumulate(acc_u[i][j], mx[i], mu[j], acc_u[i][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
#endif
        threadgroup half* sX_h  = reinterpret_cast<threadgroup half*>(sX_u16);
        threadgroup half* sWg_h = reinterpret_cast<threadgroup half*>(sWg_u16);
        threadgroup half* sWu_h = reinterpret_cast<threadgroup half*>(sWu_u16);
        const uint gm = row0 + l_m64;
        for (uint t = 0u; t < 8u; ++t) {
            sX_h[l_m64 * 32u + l_k8 + t] = cblas_tc_to_half_mtl(
                cblas_load_a_u16_mtl(a.X_tc, gm, k0 + l_k8 + t, a.M, a.K, false), use_bf16);
        }
        const uint gn = col0 + w_n32;
        if (w_sel == 0u) {
            for (uint t = 0u; t < 8u; ++t) {
                sWg_h[(w_k8 + t) * 32u + w_n32] = cblas_tc_to_half_mtl(
                    cblas_load_b_u16_mtl(a.W_gate_tc, k0 + w_k8 + t, gn, a.K, a.N, trans_b), use_bf16);
            }
        } else {
            for (uint t = 0u; t < 8u; ++t) {
                sWu_h[(w_k8 + t) * 32u + w_n32] = cblas_tc_to_half_mtl(
                    cblas_load_b_u16_mtl(a.W_up_tc, k0 + w_k8 + t, gn, a.K, a.N, trans_b), use_bf16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 mx[2], mg[2], mu[2];
            for (int i = 0; i < 2; ++i) {
                simdgroup_load(mx[i], sX_h + (sg_y * 16u + static_cast<uint>(i) * 8u) * 32u + kk, 32u, ulong2(0, 0), false);
            }
            for (int j = 0; j < 2; ++j) {
                simdgroup_load(mg[j], sWg_h + kk * 32u + (sg_x * 16u + static_cast<uint>(j) * 8u), 32u, ulong2(0, 0), false);
                simdgroup_load(mu[j], sWu_h + kk * 32u + (sg_x * 16u + static_cast<uint>(j) * 8u), 32u, ulong2(0, 0), false);
            }
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc_g[i][j], mx[i], mg[j], acc_g[i][j]);
                    simdgroup_multiply_accumulate(acc_u[i][j], mx[i], mu[j], acc_u[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sg_buf = reinterpret_cast<threadgroup float*>(s_raw_f4) + sgid * 512u;
    threadgroup float* sg_g = sg_buf;
    threadgroup float* sg_u = sg_buf + 256u;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            simdgroup_store(acc_g[i][j], sg_g + static_cast<uint>(i) * 128u + static_cast<uint>(j) * 8u, 16u, ulong2(0, 0), false);
            simdgroup_store(acc_u[i][j], sg_u + static_cast<uint>(i) * 128u + static_cast<uint>(j) * 8u, 16u, ulong2(0, 0), false);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint lc = lane & 15u;
    const uint gn = col0 + sg_x * 16u + lc;
    if (gn < a.N) {
        const float bg = (a.b_gate != nullptr) ? a.b_gate[gn] : 0.0f;
        const float bu = (a.b_up   != nullptr) ? a.b_up[gn]   : 0.0f;
        const uint r_base = (lane >> 4u) * 8u;
        for (uint r = 0u; r < 8u; ++r) {
            const uint lr = r_base + r;
            const uint gm = row0 + sg_y * 16u + lr;
            if (gm < a.M) {
                const float g = sg_g[lr * 16u + lc] + bg;
                const float u = sg_u[lr * 16u + lc] + bu;
                const float y = hs_silu_f32(g) * u;
                const ulong idx = static_cast<ulong>(gm) * static_cast<ulong>(a.N) + static_cast<ulong>(gn);
                if (a.Y_f32 != nullptr) a.Y_f32[idx] = y;
                if (a.Y_tc  != nullptr) a.Y_tc[idx]  = cblas_f32_to_tc_mtl(y, use_bf16);
            }
        }
    }
}

// ============================================================================
// 9. Persistent Zero-HBM 2-Layer Robotics MLP ("PPPPPPPUUUUUU") — 20,992 B TG mem
// ============================================================================
struct Args_chrono_blas_persistent_mlp2_f32 {
    const device float* X;
    const device float* W1;
    const device float* b1;
    const device float* W2;
    const device float* b2;
    const device float* res;
    device float*       Y;
    uint  M, D_in, D_hid, D_out;
    float beta;
    uint  flags;
};

kernel void chrono_blas_persistent_mlp2_f32(
    constant Args_chrono_blas_persistent_mlp2_f32& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    if (a.M == 0u || a.D_in == 0u || a.D_hid == 0u || a.D_hid > 256u || a.D_out == 0u) return;

    const uint row0 = tgid.x * 16u;
    if (row0 >= a.M) return;

    const uint act1 = a.flags & CBLAS_ACT_MASK;
    const uint act2 = (a.flags & (1u << 15)) ? ((a.flags >> 12) & CBLAS_ACT_MASK) : CBLAS_ACT_LINEAR;
    const bool accum_res = (a.flags & CBLAS_FLAG_ACCUM_RES) != 0u;

    threadgroup float s_main[16][260];
    threadgroup float s_aux[16][68];

    const uint ty1 = tid >> 6u;
    const uint tx1 = tid & 63u;

    float acc1[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc1[i][j] = 0.0f;

    const uint lx_m  = tid >> 4u;
    const uint lx_k  = tid & 15u;
    const uint lw_k4 = (tid & 3u) << 2u;
    const uint lw_h0 = tid >> 2u;

    for (uint k0 = 0u; k0 < a.D_in; k0 += 16u) {
        const uint gm_x = row0 + lx_m;
        const uint gk_x = k0 + lx_k;
        s_aux[lx_k][lx_m] = (gm_x < a.M && gk_x < a.D_in)
            ? a.X[static_cast<ulong>(gm_x) * a.D_in + gk_x] : 0.0f;

        const uint gk_w = k0 + lw_k4;
        for (uint p = 0u; p < 4u; ++p) {
            const uint lh = lw_h0 + p * 64u;
            if (lh < a.D_hid) {
                for (uint t = 0u; t < 4u; ++t) {
                    const uint gk = gk_w + t;
                    s_main[lw_k4 + t][lh] = (gk < a.D_in)
                        ? a.W1[static_cast<ulong>(lh) * a.D_in + gk] : 0.0f;
                }
            } else {
                s_main[lw_k4 + 0u][lh] = 0.0f;
                s_main[lw_k4 + 1u][lh] = 0.0f;
                s_main[lw_k4 + 2u][lh] = 0.0f;
                s_main[lw_k4 + 3u][lh] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; ++kk) {
            const float4 xv = *reinterpret_cast<const threadgroup float4*>(&s_aux[kk][ty1 * 4u]);
            const float4 wv = *reinterpret_cast<const threadgroup float4*>(&s_main[kk][tx1 * 4u]);
            const float xa[4] = {xv.x, xv.y, xv.z, xv.w};
            const float wa[4] = {wv.x, wv.y, wv.z, wv.w};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    acc1[i][j] = fma(xa[i], wa[j], acc1[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float b1_v[4];
    for (int j = 0; j < 4; ++j) {
        const uint h = tx1 * 4u + static_cast<uint>(j);
        b1_v[j] = (a.b1 != nullptr && h < a.D_hid) ? a.b1[h] : 0.0f;
    }
    for (int i = 0; i < 4; ++i) {
        const uint lm = ty1 * 4u + static_cast<uint>(i);
        for (int j = 0; j < 4; ++j) {
            const uint h = tx1 * 4u + static_cast<uint>(j);
            s_main[lm][h] = (h < a.D_hid) ? cblas_apply_act_mtl(acc1[i][j] + b1_v[j], act1) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ty2   = tid >> 5u;
    const uint tx2   = tid & 31u;
    const uint l2_k4 = (tid & 3u) << 2u;
    const uint l2_n  = tid >> 2u;

    for (uint n0 = 0u; n0 < a.D_out; n0 += 64u) {
        float acc2[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

        for (uint h0 = 0u; h0 < a.D_hid; h0 += 16u) {
            const uint gn_w = n0 + l2_n;
            const uint gh_w = h0 + l2_k4;
            for (uint t = 0u; t < 4u; ++t) {
                const uint gh = gh_w + t;
                s_aux[l2_k4 + t][l2_n] = (gn_w < a.D_out && gh < a.D_hid)
                    ? a.W2[static_cast<ulong>(gn_w) * a.D_hid + gh] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint hh = 0u; hh < 16u; ++hh) {
                const float h0v = s_main[ty2 * 2u + 0u][h0 + hh];
                const float h1v = s_main[ty2 * 2u + 1u][h0 + hh];
                const float2 wv = *reinterpret_cast<const threadgroup float2*>(&s_aux[hh][tx2 * 2u]);
                acc2[0][0] = fma(h0v, wv.x, acc2[0][0]);
                acc2[0][1] = fma(h0v, wv.y, acc2[0][1]);
                acc2[1][0] = fma(h1v, wv.x, acc2[1][0]);
                acc2[1][1] = fma(h1v, wv.y, acc2[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint gn0 = n0 + tx2 * 2u;
        const uint gn1 = gn0 + 1u;
        const float b20 = (a.b2 != nullptr && gn0 < a.D_out) ? a.b2[gn0] : 0.0f;
        const float b21 = (a.b2 != nullptr && gn1 < a.D_out) ? a.b2[gn1] : 0.0f;

        for (int i = 0; i < 2; ++i) {
            const uint gm = row0 + ty2 * 2u + static_cast<uint>(i);
            if (gm < a.M) {
                const ulong roff = static_cast<ulong>(gm) * static_cast<ulong>(a.D_out);
                if (gn0 < a.D_out) {
                    float v = acc2[i][0] + b20;
                    if (a.beta != 0.0f) {
                        if (a.res != nullptr) v = fma(a.beta, a.res[roff + gn0], v);
                        else if (accum_res) v = fma(a.beta, a.Y[roff + gn0], v);
                    }
                    a.Y[roff + gn0] = cblas_apply_act_mtl(v, act2);
                }
                if (gn1 < a.D_out) {
                    float v = acc2[i][1] + b21;
                    if (a.beta != 0.0f) {
                        if (a.res != nullptr) v = fma(a.beta, a.res[roff + gn1], v);
                        else if (accum_res) v = fma(a.beta, a.Y[roff + gn1], v);
                    }
                    a.Y[roff + gn1] = cblas_apply_act_mtl(v, act2);
                }
            }
        }
    }
}
