// metal/chrono_metal_common.h — ChronoEngine Pure Compute MSL 3.1+ Helpers (Apple Silicon M1..M5+)
// License: MITNC-1.0 (https://github.com/phystools/ChronoEngine)
// Zero C++ lambdas, zero 64-bit floating-point types, pure LF.

#pragma once

#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

#ifndef HS_APPLE_FAMILY
#define HS_APPLE_FAMILY 7
#endif
#ifndef HS_HAS_BF16
#define HS_HAS_BF16 0
#endif
#ifndef HS_HAS_METAL4
#define HS_HAS_METAL4 0
#endif
#ifndef HS_HAS_MPP_MATMUL
#define HS_HAS_MPP_MATMUL 0
#endif
#if HS_HAS_MPP_MATMUL
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;

#define CHRONO_FAST_FP64 0

inline float hs_clampf(float x, float lo, float hi) { return clamp(x, lo, hi); }
inline float hs_fmaf(float a, float b, float c)     { return fma(a, b, c); }
inline float hs_rsqrtf(float x)                     { return rsqrt(x); }
inline bool  hs_finite(float x)                     { return isfinite(x); }

inline float hs_wave_reduce_sum_f32(float v) { return simd_sum(v); }
inline float hs_wave_reduce_max_f32(float v) { return simd_max(v); }
inline uint  hs_wave_ballot_u32(bool pred)   { return static_cast<uint>(simd_ballot(pred)); }
inline bool  hs_wave_any(bool pred)          { return simd_any(pred); }
inline int   hs_readfirstlane(int v)         { return simd_broadcast_first(v); }

struct ChronoKahanAcc {
    float sum;
    float comp;
};

inline void kahan_init(thread ChronoKahanAcc& a) { a.sum = 0.0f; a.comp = 0.0f; }
inline void kahan_add(thread ChronoKahanAcc& a, float x) {
    float t = a.sum + x;
    if (fabs(a.sum) >= fabs(x)) a.comp += (a.sum - t) + x;
    else                        a.comp += (x - t) + a.sum;
    a.sum = t;
}
inline float kahan_result(thread const ChronoKahanAcc& a) { return a.sum + a.comp; }

inline float hs_safe_softplus_f32(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float hs_safe_softplus_bwd_f32(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return exp(x);
    return 1.0f / (1.0f + exp(-x));
}

inline float hs_gelu_tanh_f32(float x) {
    const float kSqrt2OverPi = 0.7978845608028654f;
    const float kCubic       = 0.044715f;
    float x3 = x * x * x;
    float t  = tanh(kSqrt2OverPi * fma(kCubic, x3, x));
    return 0.5f * x * (1.0f + t);
}

inline float hs_gelu_tanh_bwd_f32(float x) {
    const float kSqrt2OverPi = 0.7978845608028654f;
    const float kCubic       = 0.044715f;
    float x2    = x * x;
    float u     = kSqrt2OverPi * fma(kCubic, x2 * x, x);
    float t     = tanh(u);
    float sech2 = fma(-t, t, 1.0f);
    float du    = kSqrt2OverPi * fma(3.0f * kCubic, x2, 1.0f);
    return 0.5f * (1.0f + t) + 0.5f * x * sech2 * du;
}

inline float hs_silu_f32(float x) {
    float sig = 1.0f / (1.0f + exp(-x));
    return x * sig;
}

inline float hs_silu_bwd_f32(float x) {
    float sig = 1.0f / (1.0f + exp(-x));
    return sig * (1.0f + x * (1.0f - sig));
}

inline ushort hs_f32_to_bf16_rne(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<ushort>((u >> 16) | 0x0040u);
    uint rb = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<ushort>((u + rb) >> 16);
}

inline float hs_bf16_to_f32(ushort h) {
    return as_type<float>(static_cast<uint>(h) << 16);
}

inline ushort hs_f32_to_f16_rne(float x) {
    half h = static_cast<half>(clamp(x, -65504.0f, 65504.0f));
    return as_type<ushort>(h);
}

inline float hs_f16_to_f32(ushort h) {
    return static_cast<float>(as_type<half>(h));
}
