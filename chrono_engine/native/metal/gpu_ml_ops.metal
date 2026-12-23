// metal/gpu_ml_ops.metal — Chrono v4.2 General-Purpose Single-Pass ML/AI Kernels (Apple Metal 3/4)
//
// Exact 1:1 ABI mirror of `gpu_ml_ops.gpu` (12 kernels).
// Zero C++ lambdas, zero `double` types, <= 32 KB threadgroup memory!

#include "chrono_metal_common.h"

inline float cml_block_reduce_sum_256_mtl(float v, threadgroup float* smem, uint tid) {
    const uint lane32 = tid & 31u;
    const uint wid32  = tid >> 5;
    v = simd_sum(v);
    if (lane32 == 0u) smem[wid32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    if (wid32 == 0u) {
        tot = (lane32 < 8u) ? smem[lane32] : 0.0f;
        tot = simd_sum(tot);
        if (lane32 == 0u) smem[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return smem[0];
}

inline float cml_apply_act_mtl(float x, uint mode) {
    if (mode == 0u) return hs_gelu_tanh_f32(x);
    if (mode == 1u) return hs_silu_f32(x);
    if (mode == 2u) return hs_safe_softplus_f32(x);
    if (mode == 3u) return fmax(x, 0.0f);
    return (x > 0.0f) ? x : (exp(x) - 1.0f);
}

inline float cml_apply_act_bwd_mtl(float x, uint mode) {
    if (mode == 0u) return hs_gelu_tanh_bwd_f32(x);
    if (mode == 1u) return hs_silu_bwd_f32(x);
    if (mode == 2u) return hs_safe_softplus_bwd_f32(x);
    if (mode == 3u) return (x > 0.0f) ? 1.0f : 0.0f;
    return (x > 0.0f) ? 1.0f : exp(x);
}

// 1. Single-Pass Fused Residual Add + RMSNorm
kernel void chrono_ml_residual_rmsnorm_f32(
    const device float* x       [[buffer(0)]],
    const device float* res     [[buffer(1)]],
    const device float* weight  [[buffer(2)]],
    device float*       out_y   [[buffer(3)]],
    device float*       out_res [[buffer(4)]],
    constant uint&      M       [[buffer(5)]],
    constant uint&      D       [[buffer(6)]],
    constant float&     eps     [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    if (tg_id >= M || D == 0u) return;
    const ulong base = static_cast<ulong>(tg_id) * static_cast<ulong>(D);
    threadgroup float smem[8];

    if (D <= 1024u) {
        float reg[4];
        float sq_sum = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            uint col = tid + k * 256u;
            if (col < D) {
                float h = x[base + col] + (res ? res[base + col] : 0.0f);
                reg[k] = h;
                if (out_res) out_res[base + col] = h;
                sq_sum = fma(h, h, sq_sum);
            }
        }
        float total_sq = cml_block_reduce_sum_256_mtl(sq_sum, smem, tid);
        float inv_rms = rsqrt(total_sq / static_cast<float>(D) + eps);
        for (uint k = 0u; k < 4u; ++k) {
            uint col = tid + k * 256u;
            if (col < D) {
                float w = weight ? weight[col] : 1.0f;
                out_y[base + col] = reg[k] * inv_rms * w;
            }
        }
        return;
    }

    ChronoKahanAcc acc;
    kahan_init(acc);
    for (uint col = tid; col < D; col += 256u) {
        float h = x[base + col] + (res ? res[base + col] : 0.0f);
        if (out_res) out_res[base + col] = h;
        kahan_add(acc, h * h);
    }
    float total_sq = cml_block_reduce_sum_256_mtl(kahan_result(acc), smem, tid);
    float inv_rms = rsqrt(total_sq / static_cast<float>(D) + eps);
    for (uint col = tid; col < D; col += 256u) {
        float h = out_res ? out_res[base + col] : (x[base + col] + (res ? res[base + col] : 0.0f));
        float w = weight ? weight[col] : 1.0f;
        out_y[base + col] = h * inv_rms * w;
    }
}

// 2. Single-Pass Fused Residual Add + LayerNorm
kernel void chrono_ml_residual_layernorm_f32(
    const device float* x       [[buffer(0)]],
    const device float* res     [[buffer(1)]],
    const device float* gamma   [[buffer(2)]],
    const device float* beta    [[buffer(3)]],
    device float*       out_y   [[buffer(4)]],
    device float*       out_res [[buffer(5)]],
    constant uint&      M       [[buffer(6)]],
    constant uint&      D       [[buffer(7)]],
    constant float&     eps     [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    if (tg_id >= M || D == 0u) return;
    const ulong base = static_cast<ulong>(tg_id) * static_cast<ulong>(D);
    const float inv_d = 1.0f / static_cast<float>(D);
    threadgroup float smem[8];

    if (D <= 1024u) {
        float reg[4];
        float s1 = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            uint col = tid + k * 256u;
            if (col < D) {
                float h = x[base + col] + (res ? res[base + col] : 0.0f);
                reg[k] = h;
                if (out_res) out_res[base + col] = h;
                s1 += h;
            }
        }
        float mean = cml_block_reduce_sum_256_mtl(s1, smem, tid) * inv_d;
        float s2 = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            uint col = tid + k * 256u;
            if (col < D) {
                float d = reg[k] - mean;
                reg[k] = d;
                s2 = fma(d, d, s2);
            }
        }
        float inv_std = rsqrt(cml_block_reduce_sum_256_mtl(s2, smem, tid) * inv_d + eps);
        for (uint k = 0u; k < 4u; ++k) {
            uint col = tid + k * 256u;
            if (col < D) {
                float g = gamma ? gamma[col] : 1.0f;
                float b = beta  ? beta[col]  : 0.0f;
                out_y[base + col] = fma(reg[k] * inv_std, g, b);
            }
        }
        return;
    }

    ChronoKahanAcc acc1;
    kahan_init(acc1);
    for (uint col = tid; col < D; col += 256u) {
        float h = x[base + col] + (res ? res[base + col] : 0.0f);
        if (out_res) out_res[base + col] = h;
        kahan_add(acc1, h);
    }
    float mean = cml_block_reduce_sum_256_mtl(kahan_result(acc1), smem, tid) * inv_d;

    ChronoKahanAcc acc2;
    kahan_init(acc2);
    for (uint col = tid; col < D; col += 256u) {
        float h = out_res ? out_res[base + col] : (x[base + col] + (res ? res[base + col] : 0.0f));
        float d = h - mean;
        kahan_add(acc2, d * d);
    }
    float inv_std = rsqrt(cml_block_reduce_sum_256_mtl(kahan_result(acc2), smem, tid) * inv_d + eps);

    for (uint col = tid; col < D; col += 256u) {
        float h = out_res ? out_res[base + col] : (x[base + col] + (res ? res[base + col] : 0.0f));
        float g = gamma ? gamma[col] : 1.0f;
        float b = beta  ? beta[col]  : 0.0f;
        out_y[base + col] = fma((h - mean) * inv_std, g, b);
    }
}

// 3. Single-Pass Fused Bias + Activation
kernel void chrono_ml_bias_act_f32(
    const device float* x        [[buffer(0)]],
    const device float* bias     [[buffer(1)]],
    device float*       y        [[buffer(2)]],
    constant uint&      M        [[buffer(3)]],
    constant uint&      D        [[buffer(4)]],
    constant uint&      act_mode [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    const ulong total = static_cast<ulong>(M) * static_cast<ulong>(D);
    const ulong idx = static_cast<ulong>(gid);
    if (idx >= total || D == 0u) return;
    const uint col = static_cast<uint>(idx % static_cast<ulong>(D));
    float v = x[idx] + (bias ? bias[col] : 0.0f);
    y[idx] = cml_apply_act_mtl(v, act_mode);
}

// 4. Single-Pass Fused Bias + Activation Backward
kernel void chrono_ml_bias_act_bwd_f32(
    const device float* dy       [[buffer(0)]],
    const device float* x        [[buffer(1)]],
    const device float* bias     [[buffer(2)]],
    device float*       dx       [[buffer(3)]],
    constant uint&      M        [[buffer(4)]],
    constant uint&      D        [[buffer(5)]],
    constant uint&      act_mode [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    const ulong total = static_cast<ulong>(M) * static_cast<ulong>(D);
    const ulong idx = static_cast<ulong>(gid);
    if (idx >= total || D == 0u) return;
    const uint col = static_cast<uint>(idx % static_cast<ulong>(D));
    float v = x[idx] + (bias ? bias[col] : 0.0f);
    dx[idx] = dy[idx] * cml_apply_act_bwd_mtl(v, act_mode);
}

// 5. Single-Pass Fused Depthwise Conv1D + Optional Residual + LayerNorm
kernel void chrono_ml_fused_dwconv1d_ln_f32(
    const device float* x         [[buffer(0)]],
    const device float* weight    [[buffer(1)]],
    const device float* conv_bias [[buffer(2)]],
    const device float* ln_gamma  [[buffer(3)]],
    const device float* ln_beta   [[buffer(4)]],
    device float*       out_y     [[buffer(5)]],
    constant uint&      B         [[buffer(6)]],
    constant uint&      T         [[buffer(7)]],
    constant uint&      C         [[buffer(8)]],
    constant uint&      K         [[buffer(9)]],
    constant uint&      flags     [[buffer(10)]],
    constant float&     eps       [[buffer(11)]],
    uint bt  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (bt >= B * T || T == 0u || C == 0u || K == 0u) return;
    const uint b = bt / T;
    const uint t = bt - b * T;
    const bool causal = (flags & 1u) != 0u;
    const bool add_res = (flags & 2u) != 0u;
    const int t_offset = causal ? (1 - static_cast<int>(K)) : (-static_cast<int>(K >> 1));
    const ulong seq_base = static_cast<ulong>(b) * static_cast<ulong>(T) * static_cast<ulong>(C);
    const ulong out_base = seq_base + static_cast<ulong>(t) * static_cast<ulong>(C);
    const float inv_c = 1.0f / static_cast<float>(C);
    threadgroup float smem[8];

    if (C <= 1024u) {
        float reg[4];
        float s1 = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            uint c = tid + j * 256u;
            if (c < C) {
                float acc = conv_bias ? conv_bias[c] : 0.0f;
                const ulong w_base = static_cast<ulong>(c) * static_cast<ulong>(K);
                for (uint k = 0u; k < K; ++k) {
                    int ts = static_cast<int>(t) + t_offset + static_cast<int>(k);
                    if (ts >= 0 && ts < static_cast<int>(T)) {
                        float xv = x[seq_base + static_cast<ulong>(ts) * static_cast<ulong>(C) + c];
                        acc = fma(xv, weight[w_base + k], acc);
                    }
                }
                if (add_res) acc += x[out_base + c];
                reg[j] = acc;
                s1 += acc;
            }
        }
        float mean = cml_block_reduce_sum_256_mtl(s1, smem, tid) * inv_c;
        float s2 = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            uint c = tid + j * 256u;
            if (c < C) {
                float d = reg[j] - mean;
                reg[j] = d;
                s2 = fma(d, d, s2);
            }
        }
        float inv_std = rsqrt(cml_block_reduce_sum_256_mtl(s2, smem, tid) * inv_c + eps);
        for (uint j = 0u; j < 4u; ++j) {
            uint c = tid + j * 256u;
            if (c < C) {
                float g = ln_gamma ? ln_gamma[c] : 1.0f;
                float bb = ln_beta ? ln_beta[c] : 0.0f;
                out_y[out_base + c] = fma(reg[j] * inv_std, g, bb);
            }
        }
        return;
    }

    float s1 = 0.0f;
    for (uint c = tid; c < C; c += 256u) {
        float acc = conv_bias ? conv_bias[c] : 0.0f;
        const ulong w_base = static_cast<ulong>(c) * static_cast<ulong>(K);
        for (uint k = 0u; k < K; ++k) {
            int ts = static_cast<int>(t) + t_offset + static_cast<int>(k);
            if (ts >= 0 && ts < static_cast<int>(T)) {
                acc = fma(x[seq_base + static_cast<ulong>(ts) * static_cast<ulong>(C) + c],
                          weight[w_base + k], acc);
            }
        }
        if (add_res) acc += x[out_base + c];
        out_y[out_base + c] = acc;
        s1 += acc;
    }
    float mean = cml_block_reduce_sum_256_mtl(s1, smem, tid) * inv_c;
    float s2 = 0.0f;
    for (uint c = tid; c < C; c += 256u) {
        float d = out_y[out_base + c] - mean;
        s2 = fma(d, d, s2);
    }
    float inv_std = rsqrt(cml_block_reduce_sum_256_mtl(s2, smem, tid) * inv_c + eps);
    for (uint c = tid; c < C; c += 256u) {
        float d = out_y[out_base + c] - mean;
        float g = ln_gamma ? ln_gamma[c] : 1.0f;
        float bb = ln_beta ? ln_beta[c] : 0.0f;
        out_y[out_base + c] = fma(d * inv_std, g, bb);
    }
}

// 6. Single-Pass Flash-Style Online Softmax Attention Pooling
kernel void chrono_ml_attention_pool_f32(
    const device float* x     [[buffer(0)]],
    const device float* query [[buffer(1)]],
    device float*       out_y [[buffer(2)]],
    constant uint&      B     [[buffer(3)]],
    constant uint&      T     [[buffer(4)]],
    constant uint&      C     [[buffer(5)]],
    constant float&     scale [[buffer(6)]],
    uint b   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (b >= B || T == 0u || C == 0u) return;
    const ulong seq_base = static_cast<ulong>(b) * static_cast<ulong>(T) * static_cast<ulong>(C);
    const ulong out_base = static_cast<ulong>(b) * static_cast<ulong>(C);
    threadgroup float smem[8];

    if (C <= 1024u) {
        float q_reg[4];
        float acc_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint j = 0u; j < 4u; ++j) {
            uint c = tid + j * 256u;
            q_reg[j] = (c < C) ? query[c] : 0.0f;
        }
        float m_max = -1e30f;
        float l_sum = 0.0f;
        for (uint t = 0u; t < T; ++t) {
            const ulong row_off = seq_base + static_cast<ulong>(t) * static_cast<ulong>(C);
            float xv[4];
            float dot_part = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                uint c = tid + j * 256u;
                if (c < C) {
                    float v = x[row_off + c];
                    xv[j] = v;
                    dot_part = fma(v, q_reg[j], dot_part);
                } else {
                    xv[j] = 0.0f;
                }
            }
            float score = cml_block_reduce_sum_256_mtl(dot_part, smem, tid) * scale;
            float m_new = fmax(m_max, score);
            float alpha = exp(m_max - m_new);
            float beta_w = exp(score - m_new);
            l_sum = fma(l_sum, alpha, beta_w);
            for (uint j = 0u; j < 4u; ++j) {
                acc_reg[j] = fma(acc_reg[j], alpha, beta_w * xv[j]);
            }
            m_max = m_new;
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            uint c = tid + j * 256u;
            if (c < C) out_y[out_base + c] = acc_reg[j] * inv_l;
        }
        return;
    }

    for (uint c = tid; c < C; c += 256u) out_y[out_base + c] = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    for (uint t = 0u; t < T; ++t) {
        const ulong row_off = seq_base + static_cast<ulong>(t) * static_cast<ulong>(C);
        float dot_part = 0.0f;
        for (uint c = tid; c < C; c += 256u) {
            dot_part = fma(x[row_off + c], query[c], dot_part);
        }
        float score = cml_block_reduce_sum_256_mtl(dot_part, smem, tid) * scale;
        float m_new = fmax(m_max, score);
        float alpha = exp(m_max - m_new);
        float beta_w = exp(score - m_new);
        l_sum = fma(l_sum, alpha, beta_w);
        for (uint c = tid; c < C; c += 256u) {
            out_y[out_base + c] = fma(out_y[out_base + c], alpha, beta_w * x[row_off + c]);
        }
        m_max = m_new;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (uint c = tid; c < C; c += 256u) {
        out_y[out_base + c] *= inv_l;
    }
}

// 7. Register-Resident 6-Stage SIMD-Shuffle Walsh-Hadamard Transform (FWHT-64)
kernel void chrono_ml_kron_fwht64_f32(
    const device float* x           [[buffer(0)]],
    device float*       y           [[buffer(1)]],
    constant uint&      num_rows_64 [[buffer(2)]],
    constant uint&      normalize   [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    const uint lane32 = tid & 31u;
    const uint subwarp_id = tg_id * 8u + (tid >> 5);
    if (subwarp_id >= num_rows_64) return;

    const ulong base = static_cast<ulong>(subwarp_id) * 64ul + static_cast<ulong>(lane32) * 2ul;
    float a = x[base];
    float b = x[base + 1ul];

    float u = a + b;
    float v = a - b;
    a = u;
    b = v;

    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        float pa = simd_shuffle_xor(a, static_cast<ushort>(mask));
        float pb = simd_shuffle_xor(b, static_cast<ushort>(mask));
        float sgn = (lane32 & mask) ? -1.0f : 1.0f;
        a = fma(sgn, a, pa);
        b = fma(sgn, b, pb);
    }
    if (normalize != 0u) {
        a *= 0.125f;
        b *= 0.125f;
    }
    y[base] = a;
    y[base + 1ul] = b;
}

// 8. Single-Pass Fused Unpermute + Zero-Atomic SIMD-Ballot 1-Bit Sign Pack
kernel void chrono_ml_unperm_bitpack_u32(
    const device float* x          [[buffer(0)]],
    const device int*   inv_perm   [[buffer(1)]],
    device uint*        out_packed [[buffer(2)]],
    constant uint&      R          [[buffer(3)]],
    constant uint&      C          [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    const uint words_per_row = C >> 5;
    if (words_per_row == 0u) return;
    const uint lane32 = tid & 31u;
    const uint word_global = tg_id * 8u + (tid >> 5);
    const ulong total_words = static_cast<ulong>(R) * static_cast<ulong>(words_per_row);
    if (static_cast<ulong>(word_global) >= total_words) return;

    const uint row = word_global / words_per_row;
    const uint w   = word_global - row * words_per_row;
    const uint out_col = (w << 5) + lane32;
    const uint src_col = inv_perm ? static_cast<uint>(inv_perm[out_col]) : out_col;
    const bool bit = (src_col < C) ? (x[static_cast<ulong>(row) * static_cast<ulong>(C) + src_col] >= 0.0f) : false;
    const uint mask = hs_wave_ballot_u32(bit);
    if (lane32 == 0u) {
        out_packed[word_global] = mask;
    }
}

// 9. Single-Pass Bit-Exact IEEE-754 RNE Multi-Plane Binary Unpack -> BF16
kernel void chrono_ml_unpack_bitplane_bf16_u16(
    const device uint*  packed   [[buffer(0)]],
    const device float* alpha    [[buffer(1)]],
    const device float* row_bias [[buffer(2)]],
    device ushort*      out_bf16 [[buffer(3)]],
    constant uint&      R        [[buffer(4)]],
    constant uint&      C        [[buffer(5)]],
    constant uint&      P        [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    const uint words_per_row = C >> 5;
    if (words_per_row == 0u || P == 0u) return;
    const uint lane32 = tid & 31u;
    const uint word_global = tg_id * 8u + (tid >> 5);
    const ulong plane_words = static_cast<ulong>(R) * static_cast<ulong>(words_per_row);
    if (static_cast<ulong>(word_global) >= plane_words) return;

    const uint row = word_global / words_per_row;
    const uint w   = word_global - row * words_per_row;
    const uint col = (w << 5) + lane32;

    float acc = row_bias ? row_bias[row] : 0.0f;
    const ulong a_base = static_cast<ulong>(row) * static_cast<ulong>(P);
    for (uint p = 0u; p < P; ++p) {
        uint bits = packed[static_cast<ulong>(p) * plane_words + static_cast<ulong>(word_global)];
        float sgn = ((bits >> lane32) & 1u) ? 1.0f : -1.0f;
        acc = fma(alpha[a_base + p], sgn, acc);
    }
    out_bf16[static_cast<ulong>(row) * static_cast<ulong>(C) + col] = hs_f32_to_bf16_rne(acc);
}

// 10. Single-Pass GPU Row Scale & Sign-Orientation Reduction
kernel void chrono_ml_scale_orient_1pass_f32(
    const device float* x         [[buffer(0)]],
    device float*       out_norm  [[buffer(1)]],
    device float*       out_scale [[buffer(2)]],
    constant uint&      R         [[buffer(3)]],
    constant uint&      C         [[buffer(4)]],
    constant float&     eps       [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (row >= R || C == 0u) return;
    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(C);
    const float inv_c = 1.0f / static_cast<float>(C);
    threadgroup float smem[8];

    if (C <= 1024u) {
        float reg[4];
        float s_abs = 0.0f;
        float s_raw = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            uint col = tid + k * 256u;
            if (col < C) {
                float v = x[base + col];
                reg[k] = v;
                s_abs += fabs(v);
                s_raw += v;
            }
        }
        float mean_abs = cml_block_reduce_sum_256_mtl(s_abs, smem, tid) * inv_c;
        float sum_raw  = cml_block_reduce_sum_256_mtl(s_raw, smem, tid);
        float orient   = (sum_raw < 0.0f) ? -1.0f : 1.0f;
        if (tid == 0u && out_scale) out_scale[row] = orient * mean_abs;
        float inv_sc = orient / (mean_abs + eps);
        if (out_norm) {
            for (uint k = 0u; k < 4u; ++k) {
                uint col = tid + k * 256u;
                if (col < C) out_norm[base + col] = reg[k] * inv_sc;
            }
        }
        return;
    }

    ChronoKahanAcc acc_abs, acc_raw;
    kahan_init(acc_abs);
    kahan_init(acc_raw);
    for (uint col = tid; col < C; col += 256u) {
        float v = x[base + col];
        kahan_add(acc_abs, fabs(v));
        kahan_add(acc_raw, v);
    }
    float mean_abs = cml_block_reduce_sum_256_mtl(kahan_result(acc_abs), smem, tid) * inv_c;
    float sum_raw  = cml_block_reduce_sum_256_mtl(kahan_result(acc_raw), smem, tid);
    float orient   = (sum_raw < 0.0f) ? -1.0f : 1.0f;
    if (tid == 0u && out_scale) out_scale[row] = orient * mean_abs;
    if (out_norm) {
        float inv_sc = orient / (mean_abs + eps);
        for (uint col = tid; col < C; col += 256u) {
            out_norm[base + col] = x[base + col] * inv_sc;
        }
    }
}

// 11. High-Reuse Tile-Amortized Threadgroup-Memory Block-CD Solver (128-col tile, exact 32 KB)
kernel void chrono_ml_hcd_block128_f32(
    const device ushort* H_f16    [[buffer(0)]],
    const device float*  h_scale  [[buffer(1)]],
    const device float*  alpha    [[buffer(2)]],
    const device uint*   B_in     [[buffer(3)]],
    device float*        G_row    [[buffer(4)]],
    device uint*         B_out    [[buffer(5)]],
    device uint*         flip_cnt [[buffer(6)]],
    device ushort*       flip_idx [[buffer(7)]],
    device float*        flip_val [[buffer(8)]],
    constant uint&       E        [[buffer(9)]],
    constant uint&       R        [[buffer(10)]],
    constant uint&       C        [[buffer(11)]],
    constant uint&       b0       [[buffer(12)]],
    constant uint&       k_cap    [[buffer(13)]],
    constant uint&       shared_H [[buffer(14)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]])
{
    const uint e = tg_pos.y;
    if (e >= E || b0 >= C) return;
    const uint b_len = ((C - b0) < 128u) ? (C - b0) : 128u;
    const uint lane32 = tid & 31u;
    const uint wid32  = tid >> 5;

    threadgroup ushort sH[128 * 128];

    const ulong h_mat_off = (shared_H != 0u) ? 0ul
                          : (static_cast<ulong>(e) * static_cast<ulong>(C) * static_cast<ulong>(C));
    for (uint idx = tid; idx < 16384u; idx += 512u) {
        uint hr = idx >> 7;
        uint hc = idx & 127u;
        if (hr < b_len && hc < b_len) {
            sH[idx] = H_f16[h_mat_off + static_cast<ulong>(b0 + hr) * static_cast<ulong>(C) + (b0 + hc)];
        } else {
            sH[idx] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float hsc = h_scale ? h_scale[e] : 1.0f;
    const uint words_per_row = C >> 5;
    const uint w_base = b0 >> 5;
    const uint r_start = tg_pos.x * 64u + wid32 * 4u;

    float g0[4], g1[4], g2[4], g3[4];
    float a_row[4];
    uint bits[4][4];
    uint fcnt[4];

    for (uint k = 0u; k < 4u; ++k) {
        const uint r = r_start + k;
        const bool valid_r = (r < R);
        const ulong er = static_cast<ulong>(e) * static_cast<ulong>(R) + static_cast<ulong>(r);
        a_row[k] = valid_r ? alpha[er] : 0.0f;
        fcnt[k]  = (valid_r && flip_cnt) ? flip_cnt[er] : 0u;

        const ulong g_base = er * static_cast<ulong>(C) + static_cast<ulong>(b0);
        const ulong b_word_base = er * static_cast<ulong>(words_per_row) + static_cast<ulong>(w_base);
        g0[k] = (valid_r && (lane32 +  0u) < b_len) ? G_row[g_base + lane32 +  0u] : 0.0f;
        g1[k] = (valid_r && (lane32 + 32u) < b_len) ? G_row[g_base + lane32 + 32u] : 0.0f;
        g2[k] = (valid_r && (lane32 + 64u) < b_len) ? G_row[g_base + lane32 + 64u] : 0.0f;
        g3[k] = (valid_r && (lane32 + 96u) < b_len) ? G_row[g_base + lane32 + 96u] : 0.0f;

        for (uint s = 0u; s < 4u; ++s) {
            bits[k][s] = (valid_r && (w_base + s) < words_per_row) ? B_in[b_word_base + s] : 0u;
        }
    }

    for (uint j = 0u; j < b_len; ++j) {
        const uint owner = j & 31u;
        const uint slot  = j >> 5;
        const float hjj = hs_f16_to_f32(sH[(j << 7) + j]) * hsc;

        float dq_arr[4];
        bool any_flip = false;

        for (uint k = 0u; k < 4u; ++k) {
            float gk_val = (slot == 0u) ? g0[k] : ((slot == 1u) ? g1[k] : ((slot == 2u) ? g2[k] : g3[k]));
            float gj = simd_broadcast(gk_val, static_cast<ushort>(owner));
            const uint old_bit = (bits[k][slot] >> owner) & 1u;
            const float old_sgn = old_bit ? 1.0f : -1.0f;
            const float a = a_row[k];
            const float target = fma(old_sgn * a, hjj, gj);
            const uint new_bit = (target >= 0.0f) ? 1u : 0u;
            float dq = 0.0f;
            if ((r_start + k) < R && new_bit != old_bit) {
                const float dsgn = new_bit ? 2.0f : -2.0f;
                dq = dsgn * a;
                bits[k][slot] ^= (1u << owner);
                any_flip = true;
                if (lane32 == 0u && flip_cnt && flip_idx && flip_val && fcnt[k] < k_cap) {
                    const ulong er = static_cast<ulong>(e) * static_cast<ulong>(R) + static_cast<ulong>(r_start + k);
                    const ulong fpos = er * static_cast<ulong>(k_cap) + static_cast<ulong>(fcnt[k]);
                    flip_idx[fpos] = static_cast<ushort>(b0 + j);
                    flip_val[fpos] = dsgn;
                    fcnt[k] += 1u;
                }
            }
            dq_arr[k] = dq;
        }

        if (!any_flip) continue;

        const uint hrow = j << 7;
        const float h0 = ((lane32 +  0u) < b_len) ? (hs_f16_to_f32(sH[hrow + lane32 +  0u]) * hsc) : 0.0f;
        const float h1 = ((lane32 + 32u) < b_len) ? (hs_f16_to_f32(sH[hrow + lane32 + 32u]) * hsc) : 0.0f;
        const float h2 = ((lane32 + 64u) < b_len) ? (hs_f16_to_f32(sH[hrow + lane32 + 64u]) * hsc) : 0.0f;
        const float h3 = ((lane32 + 96u) < b_len) ? (hs_f16_to_f32(sH[hrow + lane32 + 96u]) * hsc) : 0.0f;

        for (uint k = 0u; k < 4u; ++k) {
            float dq = dq_arr[k];
            if (dq != 0.0f) {
                g0[k] = fma(-dq, h0, g0[k]);
                g1[k] = fma(-dq, h1, g1[k]);
                g2[k] = fma(-dq, h2, g2[k]);
                g3[k] = fma(-dq, h3, g3[k]);
            }
        }
    }

    for (uint k = 0u; k < 4u; ++k) {
        const uint r = r_start + k;
        if (r >= R) continue;
        const ulong er = static_cast<ulong>(e) * static_cast<ulong>(R) + static_cast<ulong>(r);
        const ulong g_base = er * static_cast<ulong>(C) + static_cast<ulong>(b0);
        if ((lane32 +  0u) < b_len) G_row[g_base + lane32 +  0u] = g0[k];
        if ((lane32 + 32u) < b_len) G_row[g_base + lane32 + 32u] = g1[k];
        if ((lane32 + 64u) < b_len) G_row[g_base + lane32 + 64u] = g2[k];
        if ((lane32 + 96u) < b_len) G_row[g_base + lane32 + 96u] = g3[k];

        if (lane32 == 0u) {
            if (B_out) {
                const ulong b_word_base = er * static_cast<ulong>(words_per_row) + static_cast<ulong>(w_base);
                for (uint s = 0u; s < 4u; ++s) {
                    if ((w_base + s) < words_per_row) B_out[b_word_base + s] = bits[k][s];
                }
            }
            if (flip_cnt) flip_cnt[er] = fcnt[k];
        }
    }
}

// 12. Zero-Atomic Exact Sparse-Delta Projection Update
kernel void chrono_ml_sparse_delta_update_f32(
    const device float*  H        [[buffer(0)]],
    const device uint*   flip_cnt [[buffer(1)]],
    const device ushort* flip_idx [[buffer(2)]],
    const device float*  flip_val [[buffer(3)]],
    device float*        BH_out   [[buffer(4)]],
    constant uint&       E        [[buffer(5)]],
    constant uint&       R        [[buffer(6)]],
    constant uint&       C        [[buffer(7)]],
    constant uint&       k_cap    [[buffer(8)]],
    constant uint&       shared_H [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]])
{
    const uint r = tg_pos.x;
    const uint e = tg_pos.y;
    if (r >= R || e >= E) return;
    const ulong er = static_cast<ulong>(e) * static_cast<ulong>(R) + static_cast<ulong>(r);
    const uint raw_cnt = flip_cnt[er];
    if (raw_cnt == 0u) return;
    const uint cnt = (raw_cnt <= k_cap) ? raw_cnt : k_cap;

    threadgroup ushort s_idx[256];
    threadgroup float  s_val[256];

    const ulong h_mat_off = (shared_H != 0u) ? 0ul
                          : (static_cast<ulong>(e) * static_cast<ulong>(C) * static_cast<ulong>(C));
    const ulong bh_base = er * static_cast<ulong>(C);
    const ulong f_base  = er * static_cast<ulong>(k_cap);

    for (uint f0 = 0u; f0 < cnt; f0 += 256u) {
        const uint chunk = ((cnt - f0) < 256u) ? (cnt - f0) : 256u;
        if (tid < chunk) {
            s_idx[tid] = flip_idx[f_base + f0 + tid];
            s_val[tid] = flip_val[f_base + f0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = tid; c < C; c += 256u) {
            float acc = 0.0f;
            for (uint k = 0u; k < chunk; ++k) {
                uint hrow = static_cast<uint>(s_idx[k]);
                acc = fma(s_val[k], H[h_mat_off + static_cast<ulong>(hrow) * static_cast<ulong>(C) + c], acc);
            }
            BH_out[bh_base + c] += acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 13. Exact O(B*D*T) Linear-Time Parallel Associative Scan (Zero LDS, Zero Double)
kernel void chrono_ml_linear_scan_f32(
    const device float* a_in    [[buffer(0)]],
    const device float* b_in    [[buffer(1)]],
    device float*       out_h   [[buffer(2)]],
    constant uint&      B_batch [[buffer(3)]],
    constant uint&      D       [[buffer(4)]],
    constant uint&      T       [[buffer(5)]],
    constant uint&      layout  [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]])
{
    const ulong total_ch = static_cast<ulong>(B_batch) * static_cast<ulong>(D);
    if (layout == 0u) {
        const uint lane32 = tid & 31u;
        const ulong ch = static_cast<ulong>(tg_pos.x) * 8ul + static_cast<ulong>(tid >> 5);
        if (ch >= total_ch) return;
        const ulong base = ch * static_cast<ulong>(T);
        float h_carry = 0.0f;
        for (uint t0 = 0u; t0 < T; t0 += 32u) {
            const uint t = t0 + lane32;
            const bool valid = (t < T);
            float av = valid ? a_in[base + t] : 1.0f;
            float bv = valid ? b_in[base + t] : 0.0f;
            for (uint off = 1u; off < 32u; off <<= 1u) {
                const float ap = simd_shuffle_up(av, off);
                const float bp = simd_shuffle_up(bv, off);
                if (lane32 >= off) {
                    bv = fma(av, bp, bv);
                    av = av * ap;
                }
            }
            const float ht = fma(av, h_carry, bv);
            if (valid) out_h[base + t] = ht;
            h_carry = simd_broadcast(ht, 31);
        }
    } else {
        const ulong ch = static_cast<ulong>(tg_pos.x) * 256ul + static_cast<ulong>(tid);
        if (ch >= total_ch) return;
        const ulong b_idx = ch / static_cast<ulong>(D);
        const ulong d_idx = ch - b_idx * static_cast<ulong>(D);
        const ulong stride = static_cast<ulong>(D);
        ulong off = b_idx * static_cast<ulong>(T) * stride + d_idx;
        float h = 0.0f;
        for (uint t = 0u; t < T; ++t) {
            h = fma(a_in[off], h, b_in[off]);
            out_h[off] = h;
            off += stride;
        }
    }
}

// 14. Exact Gauss-Seidel Cross-Block Sparse Trailing Residual Update (Zero Double)
kernel void chrono_ml_sparse_trail_update_f32(
    const device ushort* H_f16         [[buffer(0)]],
    const device float*  h_scale       [[buffer(1)]],
    const device float*  alpha         [[buffer(2)]],
    const device uint*   flip_cnt_prev [[buffer(3)]],
    const device uint*   flip_cnt      [[buffer(4)]],
    const device ushort* flip_idx      [[buffer(5)]],
    const device float*  flip_val      [[buffer(6)]],
    device float*        G_row         [[buffer(7)]],
    constant uint&       E             [[buffer(8)]],
    constant uint&       R             [[buffer(9)]],
    constant uint&       C             [[buffer(10)]],
    constant uint&       b1            [[buffer(11)]],
    constant uint&       k_cap         [[buffer(12)]],
    constant uint&       shared_H      [[buffer(13)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]])
{
    const uint r = tg_pos.x;
    const uint e = tg_pos.y;
    if (r >= R || e >= E || b1 >= C) return;
    const ulong er = static_cast<ulong>(e) * static_cast<ulong>(R) + static_cast<ulong>(r);
    const uint raw_prev = flip_cnt_prev[er];
    const uint raw_cur  = flip_cnt[er];
    const uint f_start = (raw_prev <= k_cap) ? raw_prev : k_cap;
    const uint f_end   = (raw_cur  <= k_cap) ? raw_cur  : k_cap;
    if (f_end <= f_start) return;
    const uint cnt = f_end - f_start;

    threadgroup ushort s_idx[256];
    threadgroup float  s_val[256];

    const float neg_ah = -alpha[er] * (h_scale ? h_scale[e] : 1.0f);
    const ulong h_mat_off = (shared_H != 0u) ? 0ul
                          : (static_cast<ulong>(e) * static_cast<ulong>(C) * static_cast<ulong>(C));
    const ulong g_base = er * static_cast<ulong>(C);
    const ulong f_base = er * static_cast<ulong>(k_cap) + static_cast<ulong>(f_start);

    for (uint f0 = 0u; f0 < cnt; f0 += 256u) {
        const uint chunk = ((cnt - f0) < 256u) ? (cnt - f0) : 256u;
        if (tid < chunk) {
            s_idx[tid] = flip_idx[f_base + f0 + tid];
            s_val[tid] = neg_ah * flip_val[f_base + f0 + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = b1 + tid; c < C; c += 256u) {
            float acc = 0.0f;
            for (uint k = 0u; k < chunk; ++k) {
                uint hrow = static_cast<uint>(s_idx[k]);
                acc = fma(
                    s_val[k],
                    hs_f16_to_f32(H_f16[h_mat_off + static_cast<ulong>(hrow) * static_cast<ulong>(C) + c]),
                    acc);
            }
            G_row[g_base + c] += acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 15. Exact O(B*D*T) Reverse-Time Parallel Associative Linear Scan Backward (Zero LDS, Zero Double)
kernel void chrono_ml_linear_scan_bwd_f32(
    const device float* a_in    [[buffer(0)]],
    const device float* h_fwd   [[buffer(1)]],
    const device float* dh_in   [[buffer(2)]],
    device float*       out_da  [[buffer(3)]],
    device float*       out_db  [[buffer(4)]],
    constant uint&      B_batch [[buffer(5)]],
    constant uint&      D       [[buffer(6)]],
    constant uint&      T       [[buffer(7)]],
    constant uint&      layout  [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]])
{
    const ulong total_ch = static_cast<ulong>(B_batch) * static_cast<ulong>(D);
    if (layout == 0u) {
        const uint lane32 = tid & 31u;
        const ulong ch = static_cast<ulong>(tg_pos.x) * 8ul + static_cast<ulong>(tid >> 5);
        if (ch >= total_ch || T == 0u) return;

        const ulong base = ch * static_cast<ulong>(T);
        const uint n_chunks = (T + 31u) >> 5;
        float dh_carry = 0.0f;
        float a_next_boundary = 0.0f;
        for (int ci = static_cast<int>(n_chunks) - 1; ci >= 0; --ci) {
            const uint t0 = static_cast<uint>(ci) * 32u;
            const uint t = t0 + lane32;
            const bool valid = (t < T);
            const float a_cur = valid ? a_in[base + t] : 0.0f;
            const float h_cur = (valid && out_da) ? h_fwd[base + t] : 0.0f;
            float bv = valid ? dh_in[base + t] : 0.0f;

            const float a_shift = simd_shuffle_down(a_cur, 1);
            float av = (t + 1u < T) ? ((lane32 < 31u) ? a_shift : a_next_boundary) : (valid ? 0.0f : 1.0f);
            a_next_boundary = simd_broadcast(a_cur, 0);

            float h_prev = 0.0f;
            if (out_da) {
                const float h_shift = simd_shuffle_up(h_cur, 1);
                h_prev = (lane32 > 0u) ? h_shift : ((t0 > 0u) ? h_fwd[base + t0 - 1u] : 0.0f);
            }

            for (uint off = 1u; off < 32u; off <<= 1u) {
                const float an = simd_shuffle_down(av, off);
                const float bn = simd_shuffle_down(bv, off);
                if (lane32 + off < 32u) {
                    bv = fma(av, bn, bv);
                    av = av * an;
                }
            }
            const float dh_t = fma(av, dh_carry, bv);
            if (valid) {
                if (out_db) out_db[base + t] = dh_t;
                if (out_da) out_da[base + t] = dh_t * h_prev;
            }
            dh_carry = simd_broadcast(dh_t, 0);
        }
    } else {
        const ulong ch = static_cast<ulong>(tg_pos.x) * 256ul + static_cast<ulong>(tid);
        if (ch >= total_ch || T == 0u) return;
        const ulong b_idx = ch / static_cast<ulong>(D);
        const ulong d_idx = ch - b_idx * static_cast<ulong>(D);
        const ulong stride = static_cast<ulong>(D);
        const ulong base = b_idx * static_cast<ulong>(T) * stride + d_idx;
        float dh_acc = 0.0f;
        for (int t = static_cast<int>(T) - 1; t >= 0; --t) {
            const ulong off = base + static_cast<ulong>(t) * stride;
            const float a_next = (static_cast<uint>(t) + 1u < T) ? a_in[off + stride] : 0.0f;
            dh_acc = fma(a_next, dh_acc, dh_in[off]);
            if (out_db) out_db[off] = dh_acc;
            if (out_da) {
                const float h_prev = (t > 0) ? h_fwd[off - stride] : 0.0f;
                out_da[off] = dh_acc * h_prev;
            }
        }
    }
}

// 16. Single-Pass Fused Binary Unpack + Register-Resident FWHT-64 -> BF16 RNE (Zero LDS, Zero Double)
kernel void chrono_ml_unpack_bitplane_fwht64_bf16(
    const device uint*  packed    [[buffer(0)]],
    const device float* alpha     [[buffer(1)]],
    const device float* row_bias  [[buffer(2)]],
    device ushort*      out_bf16  [[buffer(3)]],
    constant uint&      R         [[buffer(4)]],
    constant uint&      C         [[buffer(5)]],
    constant uint&      P         [[buffer(6)]],
    constant uint&      normalize [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]])
{
    const uint blks_per_row = C >> 6;
    if (blks_per_row == 0u || P == 0u) return;
    const uint lane32 = tid & 31u;
    const uint blk_global = tg_pos.x * 8u + (tid >> 5);
    const ulong total_blks = static_cast<ulong>(R) * static_cast<ulong>(blks_per_row);
    if (static_cast<ulong>(blk_global) >= total_blks) return;

    const uint row = blk_global / blks_per_row;
    const uint blk = blk_global - row * blks_per_row;
    const uint words_per_row = C >> 5;
    const ulong plane_words = static_cast<ulong>(R) * static_cast<ulong>(words_per_row);
    const ulong word_off = static_cast<ulong>(row) * static_cast<ulong>(words_per_row)
                         + static_cast<ulong>((blk << 1) + (lane32 >> 4));
    const uint bit0 = (lane32 & 15u) << 1;

    const float rb = row_bias ? row_bias[row] : 0.0f;
    float a = rb;
    float b = rb;
    const ulong a_base = static_cast<ulong>(row) * static_cast<ulong>(P);
    for (uint p = 0u; p < P; ++p) {
        const uint bits = packed[static_cast<ulong>(p) * plane_words + word_off];
        const float al = alpha[a_base + p];
        const float sa = ((bits >> bit0) & 1u) ? 1.0f : -1.0f;
        const float sb = ((bits >> (bit0 + 1u)) & 1u) ? 1.0f : -1.0f;
        a = fma(al, sa, a);
        b = fma(al, sb, b);
    }

    {
        float u = a + b;
        float v = a - b;
        a = u;
        b = v;
    }
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        float pa = simd_shuffle_xor(a, mask);
        float pb = simd_shuffle_xor(b, mask);
        float sgn = (lane32 & mask) ? -1.0f : 1.0f;
        a = fma(sgn, a, pa);
        b = fma(sgn, b, pb);
    }
    if (normalize != 0u) {
        a *= 0.125f;
        b *= 0.125f;
    }

    const ulong out_base = static_cast<ulong>(row) * static_cast<ulong>(C)
                         + static_cast<ulong>(blk) * 64ul
                         + static_cast<ulong>(lane32) * 2ul;
    out_bf16[out_base]       = hs_f32_to_bf16_rne(a);
    out_bf16[out_base + 1ul] = hs_f32_to_bf16_rne(b);
}
