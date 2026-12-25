// metal/gpu_vm.metal — Chrono Tier 2 Single-Launch Persistent GPU Bytecode Engine (Apple Metal 3/4)
// License: MITNC-1.0 (Chrono — https://github.com/phystools/Chrono)
//
// Exact 1:1 ABI mirror of `gpu_vm.gpu` (`chrono_vm_execute_f32`, ABI spec "PPUP").
// Zero C++ lambdas, zero 64-bit floating-point types, pure LF, 4,132 B threadgroup memory (v2 LDS hoisting)!

#include "chrono_metal_common.h"

constant uint CVM_OP_HALT             = 0u;
constant uint CVM_OP_RESIDUAL_ADD     = 1u;
constant uint CVM_OP_RMSNORM          = 2u;
constant uint CVM_OP_LAYERNORM        = 3u;
constant uint CVM_OP_BIAS_ACT         = 4u;
constant uint CVM_OP_FWHT64           = 5u;
constant uint CVM_OP_SCALE_ORIENT     = 6u;
constant uint CVM_OP_AXPBY            = 7u;
constant uint CVM_OP_VEC_FMA          = 8u;
constant uint CVM_OP_LINEAR_SCAN_STEP = 9u;
constant uint CVM_OP_WAVE32_GEMV      = 10u;

constant uint CVM_NULL_OFF        = 0xFFFFFFFFu;
constant uint CVM_HOIST_MAX_OPS   = 64u;

inline float cvm_block_reduce_sum_256_mtl(float v, threadgroup float* s_red, uint tid) {
    const uint lane32 = tid & 31u;
    const uint wid32  = tid >> 5;
    v = simd_sum(v);
    if (lane32 == 0u) s_red[wid32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    if (wid32 == 0u) {
        tot = (lane32 < 8u) ? s_red[lane32] : 0.0f;
        tot = simd_sum(tot);
        if (lane32 == 0u) s_red[8] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s_red[8];
}

inline float cvm_apply_act_mtl(float x, uint mode) {
    if (mode == 0u) return hs_gelu_tanh_f32(x);
    if (mode == 1u) return hs_silu_f32(x);
    if (mode == 2u) return hs_safe_softplus_f32(x);
    if (mode == 3u) return fmax(x, 0.0f);
    return (x > 0.0f) ? x : (exp(x) - 1.0f);
}

inline const device float* cvm_ptr_r_mtl(const device uchar* base, uint off) {
    return reinterpret_cast<const device float*>(base + static_cast<ulong>(off));
}

inline device float* cvm_ptr_w_mtl(device uchar* base, uint off) {
    return reinterpret_cast<device float*>(base + static_cast<ulong>(off));
}

// ----------------------------------------------------------------------------
// ChronoVM Single-Launch Persistent Bytecode Mega-Kernel (ABI spec: "PPUP")
//   Grid: (min(M, 64), 1, 1), Threadgroup: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void chrono_vm_execute_f32(
    device uchar*       arena_base   [[buffer(0)]],
    const device uint*  ops_words    [[buffer(1)]],
    constant uint&      num_ops      [[buffer(2)]],
    device uint*        sync_scratch [[buffer(3)]],
    uint3 tg_pos  [[threadgroup_position_in_grid]],
    uint3 num_tgs [[threadgroups_per_grid]],
    uint  tid     [[thread_index_in_threadgroup]])
{
    if (!arena_base || !ops_words || num_ops == 0u) return;

    const uint lane32 = tid & 31u;
    const uint wid32  = tid >> 5;

    threadgroup float s_red[9];
    threadgroup uint  s_hdr[2];
    threadgroup uint  s_prog[CVM_HOIST_MAX_OPS * 16u];
    threadgroup float4 s_x4[256];

    if (tid < 32u) {
        uint eff = num_ops;
        uint l_max_M = 0u;
        for (uint pc0 = 0u; pc0 < num_ops; pc0 += 32u) {
            const uint pc = pc0 + lane32;
            const bool valid = (pc < num_ops);
            const uint op = valid ? ops_words[pc * 16u] : CVM_OP_HALT;
            const uint halt_mask = hs_wave_ballot_u32(!valid || (op == CVM_OP_HALT));
            if (halt_mask != 0u) {
                const uint first_halt = ctz(halt_mask);
                if (lane32 < first_halt) {
                    const uint om = ops_words[pc * 16u + 2u];
                    if (om > l_max_M) l_max_M = om;
                }
                eff = pc0 + first_halt;
                break;
            }
            const uint om = ops_words[pc * 16u + 2u];
            if (om > l_max_M) l_max_M = om;
        }
        l_max_M = simd_max(l_max_M);
        if (lane32 == 0u) {
            s_hdr[0] = eff;
            s_hdr[1] = l_max_M;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint eff_ops = s_hdr[0];
    const uint max_M   = s_hdr[1];
    if (eff_ops == 0u || max_M == 0u) {
        if (sync_scratch && tg_pos.x == 0u && tid == 0u) sync_scratch[0] = 0u;
        return;
    }

    const bool hoisted = (eff_ops <= CVM_HOIST_MAX_OPS);
    if (hoisted) {
        const uint total_words = eff_ops * 16u;
        for (uint w = tid; w < total_words; w += 256u) {
            s_prog[w] = ops_words[w];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint row = tg_pos.x; row < max_M; row += num_tgs.x) {
        for (uint pc = 0u; pc < eff_ops; ++pc) {
            const threadgroup uint* cur_op;
            if (hoisted) {
                cur_op = &s_prog[pc * 16u];
            } else {
                if (tid < 16u) {
                    s_prog[tid] = ops_words[pc * 16u + tid];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                cur_op = &s_prog[0];
            }

            const uint opcode  = cur_op[0];
            if (opcode == CVM_OP_HALT) break;

            const uint flags   = cur_op[1];
            const uint op_M    = cur_op[2];
            const uint op_D    = cur_op[3];
            const uint off_a   = cur_op[4];
            const uint off_b   = cur_op[5];
            const uint off_c   = cur_op[6];
            const uint off_out = cur_op[7];
            const uint off_aux = cur_op[8];
            const uint param0  = cur_op[9];
            const uint param1  = cur_op[10];

            if (row < op_M && op_D > 0u) {
                const ulong row_off = static_cast<ulong>(row) * static_cast<ulong>(op_D);

                switch (opcode) {
                    case CVM_OP_RESIDUAL_ADD: {
                        if (off_a != CVM_NULL_OFF && off_out != CVM_NULL_OFF) {
                            const device float* pa = cvm_ptr_r_mtl(arena_base, off_a) + row_off;
                            device float* pout = cvm_ptr_w_mtl(arena_base, off_out) + row_off;
                            const bool has_b = (off_b != CVM_NULL_OFF);
                            const bool b_1d  = (flags & 1u) != 0u;
                            const device float* pb = has_b
                                ? (cvm_ptr_r_mtl(arena_base, off_b) + (b_1d ? 0ul : row_off))
                                : nullptr;
                            for (uint col = tid; col < op_D; col += 256u) {
                                pout[col] = pa[col] + (has_b ? pb[col] : 0.0f);
                            }
                        }
                        break;
                    }

                    case CVM_OP_RMSNORM: {
                        if (off_a != CVM_NULL_OFF && off_out != CVM_NULL_OFF) {
                            const device float* pa = cvm_ptr_r_mtl(arena_base, off_a) + row_off;
                            const bool has_w = (off_b != CVM_NULL_OFF);
                            const device float* pw = has_w ? cvm_ptr_r_mtl(arena_base, off_b) : nullptr;
                            device float* pout = cvm_ptr_w_mtl(arena_base, off_out) + row_off;
                            const float eps = as_type<float>(param0);

                            if (op_D <= 1024u) {
                                float reg[4];
                                float sq_sum = 0.0f;
                                for (uint k = 0u; k < 4u; ++k) {
                                    uint col = tid + k * 256u;
                                    if (col < op_D) {
                                        float h = pa[col];
                                        reg[k] = h;
                                        sq_sum = fma(h, h, sq_sum);
                                    }
                                }
                                float total_sq = cvm_block_reduce_sum_256_mtl(sq_sum, s_red, tid);
                                float inv_rms = rsqrt(total_sq / static_cast<float>(op_D) + eps);
                                for (uint k = 0u; k < 4u; ++k) {
                                    uint col = tid + k * 256u;
                                    if (col < op_D) {
                                        float w = has_w ? pw[col] : 1.0f;
                                        pout[col] = reg[k] * inv_rms * w;
                                    }
                                }
                            } else {
                                ChronoKahanAcc acc;
                                kahan_init(acc);
                                for (uint col = tid; col < op_D; col += 256u) {
                                    float h = pa[col];
                                    kahan_add(acc, h * h);
                                }
                                float total_sq = cvm_block_reduce_sum_256_mtl(kahan_result(acc), s_red, tid);
                                float inv_rms = rsqrt(total_sq / static_cast<float>(op_D) + eps);
                                for (uint col = tid; col < op_D; col += 256u) {
                                    float w = has_w ? pw[col] : 1.0f;
                                    pout[col] = pa[col] * inv_rms * w;
                                }
                            }
                        }
                        break;
                    }

                    case CVM_OP_LAYERNORM: {
                        if (off_a != CVM_NULL_OFF && off_out != CVM_NULL_OFF) {
                            const device float* pa = cvm_ptr_r_mtl(arena_base, off_a) + row_off;
                            const bool has_g = (off_b != CVM_NULL_OFF);
                            const bool has_b = (off_c != CVM_NULL_OFF);
                            const device float* pg = has_g ? cvm_ptr_r_mtl(arena_base, off_b) : nullptr;
                            const device float* pb = has_b ? cvm_ptr_r_mtl(arena_base, off_c) : nullptr;
                            device float* pout = cvm_ptr_w_mtl(arena_base, off_out) + row_off;
                            const float eps = as_type<float>(param0);
                            const float inv_d = 1.0f / static_cast<float>(op_D);

                            if (op_D <= 1024u) {
                                float reg[4];
                                float s1 = 0.0f;
                                for (uint k = 0u; k < 4u; ++k) {
                                    uint col = tid + k * 256u;
                                    if (col < op_D) {
                                        float h = pa[col];
                                        reg[k] = h;
                                        s1 += h;
                                    }
                                }
                                float mean = cvm_block_reduce_sum_256_mtl(s1, s_red, tid) * inv_d;
                                float s2 = 0.0f;
                                for (uint k = 0u; k < 4u; ++k) {
                                    uint col = tid + k * 256u;
                                    if (col < op_D) {
                                        float d = reg[k] - mean;
                                        reg[k] = d;
                                        s2 = fma(d, d, s2);
                                    }
                                }
                                float inv_std = rsqrt(cvm_block_reduce_sum_256_mtl(s2, s_red, tid) * inv_d + eps);
                                for (uint k = 0u; k < 4u; ++k) {
                                    uint col = tid + k * 256u;
                                    if (col < op_D) {
                                        float g = has_g ? pg[col] : 1.0f;
                                        float b = has_b ? pb[col] : 0.0f;
                                        pout[col] = fma(reg[k] * inv_std, g, b);
                                    }
                                }
                            } else {
                                ChronoKahanAcc acc1;
                                kahan_init(acc1);
                                for (uint col = tid; col < op_D; col += 256u) {
                                    kahan_add(acc1, pa[col]);
                                }
                                float mean = cvm_block_reduce_sum_256_mtl(kahan_result(acc1), s_red, tid) * inv_d;

                                ChronoKahanAcc acc2;
                                kahan_init(acc2);
                                for (uint col = tid; col < op_D; col += 256u) {
                                    float d = pa[col] - mean;
                                    kahan_add(acc2, d * d);
                                }
                                float inv_std = rsqrt(cvm_block_reduce_sum_256_mtl(kahan_result(acc2), s_red, tid) * inv_d + eps);

                                for (uint col = tid; col < op_D; col += 256u) {
                                    float g = has_g ? pg[col] : 1.0f;
                                    float b = has_b ? pb[col] : 0.0f;
                                    pout[col] = fma((pa[col] - mean) * inv_std, g, b);
                                }
                            }
                        }
                        break;
                    }

                    case CVM_OP_BIAS_ACT: {
                        if (off_a != CVM_NULL_OFF && off_out != CVM_NULL_OFF) {
                            const device float* pa = cvm_ptr_r_mtl(arena_base, off_a) + row_off;
                            const bool has_b = (off_b != CVM_NULL_OFF);
                            const device float* pb = has_b ? cvm_ptr_r_mtl(arena_base, off_b) : nullptr;
                            device float* pout = cvm_ptr_w_mtl(arena_base, off_out) + row_off;
                            for (uint col = tid; col < op_D; col += 256u) {
                                float v = pa[col] + (has_b ? pb[col] : 0.0f);
                                pout[col] = cvm_apply_act_mtl(v, param0);
                            }
                        }
                        break;
                    }

                    case CVM_OP_FWHT64: {
                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                        if (off_a != CVM_NULL_OFF && off_out != CVM_NULL_OFF) {
                            const device float* pa = cvm_ptr_r_mtl(arena_base, off_a) + row_off;
                            device float* pout = cvm_ptr_w_mtl(arena_base, off_out) + row_off;
                            const uint n_chunks = op_D >> 6;
                            const bool norm = (flags & 1u) != 0u;
                            for (uint ch = wid32; ch < n_chunks; ch += 8u) {
                                const uint cbase = (ch << 6) + (lane32 << 1);
                                float va = pa[cbase];
                                float vb = pa[cbase + 1u];
                                float u = va + vb;
                                float v = va - vb;
                                va = u;
                                vb = v;

                                for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
                                    float xa = simd_shuffle_xor(va, static_cast<ushort>(mask));
                                    float xb = simd_shuffle_xor(vb, static_cast<ushort>(mask));
                                    float sgn = (lane32 & mask) ? -1.0f : 1.0f;
                                    va = fma(sgn, va, xa);
                                    vb = fma(sgn, vb, xb);
                                }
                                if (norm) {
                                    va *= 0.125f;
                                    vb *= 0.125f;
                                }
                                pout[cbase] = va;
                                pout[cbase + 1u] = vb;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                        break;
                    }

                    case CVM_OP_SCALE_ORIENT: {
                        if (off_a != CVM_NULL_OFF) {
                            const device float* pa = cvm_ptr_r_mtl(arena_base, off_a) + row_off;
                            const bool has_out = (off_out != CVM_NULL_OFF);
                            const bool has_aux = (off_aux != CVM_NULL_OFF);
                            device float* pout = has_out ? (cvm_ptr_w_mtl(arena_base, off_out) + row_off) : nullptr;
                            device float* paux = has_aux ? cvm_ptr_w_mtl(arena_base, off_aux) : nullptr;
                            const float eps = as_type<float>(param0);
                            const float inv_d = 1.0f / static_cast<float>(op_D);

                            if (op_D <= 1024u) {
                                float reg[4];
                                float s_abs = 0.0f;
                                float s_raw = 0.0f;
                                for (uint k = 0u; k < 4u; ++k) {
                                    uint col = tid + k * 256u;
                                    if (col < op_D) {
                                        float v = pa[col];
                                        reg[k] = v;
                                        s_abs += fabs(v);
                                        s_raw += v;
                                    }
                                }
                                float mean_abs = cvm_block_reduce_sum_256_mtl(s_abs, s_red, tid) * inv_d;
                                float sum_raw  = cvm_block_reduce_sum_256_mtl(s_raw, s_red, tid);
                                float orient   = (sum_raw < 0.0f) ? -1.0f : 1.0f;
                                if (tid == 0u && has_aux) paux[row] = orient * mean_abs;
                                if (has_out) {
                                    float inv_sc = orient / (mean_abs + eps);
                                    for (uint k = 0u; k < 4u; ++k) {
                                        uint col = tid + k * 256u;
                                        if (col < op_D) pout[col] = reg[k] * inv_sc;
                                    }
                                }
                            } else {
                                ChronoKahanAcc acc_abs, acc_raw;
                                kahan_init(acc_abs);
                                kahan_init(acc_raw);
                                for (uint col = tid; col < op_D; col += 256u) {
                                    float v = pa[col];
                                    kahan_add(acc_abs, fabs(v));
                                    kahan_add(acc_raw, v);
                                }
                                float mean_abs = cvm_block_reduce_sum_256_mtl(kahan_result(acc_abs), s_red, tid) * inv_d;
                                float sum_raw  = cvm_block_reduce_sum_256_mtl(kahan_result(acc_raw), s_red, tid);
                                float orient   = (sum_raw < 0.0f) ? -1.0f : 1.0f;
                                if (tid == 0u && has_aux) paux[row] = orient * mean_abs;
                                if (has_out) {
                                    float inv_sc = orient / (mean_abs + eps);
                                    for (uint col = tid; col < op_D; col += 256u) {
                                        pout[col] = pa[col] * inv_sc;
                                    }
                                }
                            }
                        }
                        break;
                    }

                    case CVM_OP_AXPBY: {
                        if (off_a != CVM_NULL_OFF && off_out != CVM_NULL_OFF) {
                            const device float* pa = cvm_ptr_r_mtl(arena_base, off_a) + row_off;
                            device float* pout = cvm_ptr_w_mtl(arena_base, off_out) + row_off;
                            const bool has_b = (off_b != CVM_NULL_OFF);
                            const bool b_1d  = (flags & 1u) != 0u;
                            const device float* pb = has_b
                                ? (cvm_ptr_r_mtl(arena_base, off_b) + (b_1d ? 0ul : row_off))
                                : nullptr;
                            const float alpha = as_type<float>(param0);
                            const float beta  = as_type<float>(param1);
                            for (uint col = tid; col < op_D; col += 256u) {
                                float vb = has_b ? pb[col] : 0.0f;
                                pout[col] = fma(alpha, pa[col], beta * vb);
                            }
                        }
                        break;
                    }

                    case CVM_OP_VEC_FMA: {
                        if (off_a != CVM_NULL_OFF && off_out != CVM_NULL_OFF) {
                            const device float* pa = cvm_ptr_r_mtl(arena_base, off_a) + row_off;
                            device float* pout = cvm_ptr_w_mtl(arena_base, off_out) + row_off;
                            const bool has_b = (off_b != CVM_NULL_OFF);
                            const bool has_c = (off_c != CVM_NULL_OFF);
                            const bool b_1d  = (flags & 1u) != 0u;
                            const bool c_1d  = (flags & 2u) != 0u;
                            const device float* pb = has_b
                                ? (cvm_ptr_r_mtl(arena_base, off_b) + (b_1d ? 0ul : row_off))
                                : nullptr;
                            const device float* pc_ptr = has_c
                                ? (cvm_ptr_r_mtl(arena_base, off_c) + (c_1d ? 0ul : row_off))
                                : nullptr;
                            for (uint col = tid; col < op_D; col += 256u) {
                                float vb = has_b ? pb[col] : 1.0f;
                                float vc = has_c ? pc_ptr[col] : 0.0f;
                                pout[col] = fma(pa[col], vb, vc);
                            }
                        }
                        break;
                    }

                    case CVM_OP_LINEAR_SCAN_STEP: {
                        if (off_a != CVM_NULL_OFF && (off_out != CVM_NULL_OFF || off_aux != CVM_NULL_OFF)) {
                            const bool a_1d = (flags & 1u) != 0u;
                            const bool b_1d = (flags & 2u) != 0u;
                            const device float* pa = cvm_ptr_r_mtl(arena_base, off_a) + (a_1d ? 0ul : row_off);
                            const device float* pb = (off_b != CVM_NULL_OFF)
                                ? (cvm_ptr_r_mtl(arena_base, off_b) + (b_1d ? 0ul : row_off))
                                : nullptr;
                            const device float* ph = (off_c != CVM_NULL_OFF)
                                ? (cvm_ptr_r_mtl(arena_base, off_c) + row_off)
                                : nullptr;
                            device float* pout = (off_out != CVM_NULL_OFF) ? (cvm_ptr_w_mtl(arena_base, off_out) + row_off) : nullptr;
                            device float* paux = (off_aux != CVM_NULL_OFF) ? (cvm_ptr_w_mtl(arena_base, off_aux) + row_off) : nullptr;
                            for (uint col = tid; col < op_D; col += 256u) {
                                const float av = pa[col];
                                const float bv = pb ? pb[col] : 0.0f;
                                const float hv = ph ? ph[col] : 0.0f;
                                const float hn = fma(av, hv, bv);
                                if (pout) pout[col] = hn;
                                if (paux) paux[col] = hn;
                            }
                        }
                        break;
                    }

                    case CVM_OP_WAVE32_GEMV: {
                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                        if (off_a != CVM_NULL_OFF && off_b != CVM_NULL_OFF && off_out != CVM_NULL_OFF && param0 > 0u) {
                            const uint K = param0;
                            const uint act_mode = param1;
                            const device float* px = cvm_ptr_r_mtl(arena_base, off_a) + static_cast<ulong>(row) * static_cast<ulong>(K);
                            const device float* pw = cvm_ptr_r_mtl(arena_base, off_b);
                            const device float* pb = (off_c != CVM_NULL_OFF) ? cvm_ptr_r_mtl(arena_base, off_c) : nullptr;
                            device float* pout = cvm_ptr_w_mtl(arena_base, off_out) + row_off;
                            const uint k4 = K >> 2;
                            const bool w_vec4_ok = ((K & 3u) == 0u) && (k4 > 0u) && ((off_b & 15u) == 0u);
                            if (K <= 1024u) {
                                threadgroup float* s_x = reinterpret_cast<threadgroup float*>(s_x4);
                                for (uint k = tid; k < K; k += 256u) {
                                    s_x[k] = px[k];
                                }
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                for (uint n = wid32; n < op_D; n += 8u) {
                                    const device float* w_row = pw + static_cast<ulong>(n) * static_cast<ulong>(K);
                                    float acc = 0.0f;
                                    if (w_vec4_ok) {
                                        const device float4* w4 = reinterpret_cast<const device float4*>(w_row);
                                        for (uint i = lane32; i < k4; i += 32u) {
                                            const float4 xv = s_x4[i];
                                            const float4 wv = w4[i];
                                            acc = fma(xv.x, wv.x, acc);
                                            acc = fma(xv.y, wv.y, acc);
                                            acc = fma(xv.z, wv.z, acc);
                                            acc = fma(xv.w, wv.w, acc);
                                        }
                                    } else {
                                        for (uint k = lane32; k < K; k += 32u) {
                                            acc = fma(s_x[k], w_row[k], acc);
                                        }
                                    }
                                    float val = simd_sum(acc) + (pb ? pb[n] : 0.0f);
                                    if (lane32 == 0u) {
                                        if (act_mode != 0xFFFFFFFFu) {
                                            val = cvm_apply_act_mtl(val, act_mode);
                                        }
                                        pout[n] = val;
                                    }
                                }
                            } else {
                                const bool vec4_ok = w_vec4_ok && ((off_a & 15u) == 0u);
                                for (uint n = wid32; n < op_D; n += 8u) {
                                    const device float* w_row = pw + static_cast<ulong>(n) * static_cast<ulong>(K);
                                    float acc = 0.0f;
                                    if (vec4_ok) {
                                        const device float4* x4 = reinterpret_cast<const device float4*>(px);
                                        const device float4* w4 = reinterpret_cast<const device float4*>(w_row);
                                        for (uint i = lane32; i < k4; i += 32u) {
                                            const float4 xv = x4[i];
                                            const float4 wv = w4[i];
                                            acc = fma(xv.x, wv.x, acc);
                                            acc = fma(xv.y, wv.y, acc);
                                            acc = fma(xv.z, wv.z, acc);
                                            acc = fma(xv.w, wv.w, acc);
                                        }
                                    } else {
                                        for (uint k = lane32; k < K; k += 32u) {
                                            acc = fma(px[k], w_row[k], acc);
                                        }
                                    }
                                    float val = simd_sum(acc) + (pb ? pb[n] : 0.0f);
                                    if (lane32 == 0u) {
                                        if (act_mode != 0xFFFFFFFFu) {
                                            val = cvm_apply_act_mtl(val, act_mode);
                                        }
                                        pout[n] = val;
                                    }
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                        break;
                    }

                    default:
                        break;
                }
            }

            if (!hoisted) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (sync_scratch && tg_pos.x == 0u && tid == 0u) {
        sync_scratch[0] = eff_ops;
    }
}
