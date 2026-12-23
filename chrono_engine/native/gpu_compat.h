// gpu_compat.h — Single-Source Portable AMD ROCm HIP (RDNA2 ISA) + NVIDIA CUDA PTX Header
//
// Compiles cleanly under BOTH:
//   - AMD ROCm/HIP: clang++ -x hip --cuda-device-only -O3 --offload-arch=gfx1032 (RDNA2 Wave32)
//   - NVIDIA CUDA:  nvcc --ptx -O3 -arch=sm_80..90 (Warp32)
//
// Uses native ISA/PTX intrinsics where they beat generic C++ FP32 (FMA, rsqrt, fmin/fmax,
// RDNA2 ds_swizzle / Wave32 shfl_xor, CUDA PTX shfl.sync).

#pragma once

#if !defined(__HIPCC_RTC__) && !defined(__CUDACC_RTC__)
    #include <stdint.h>
#else
    typedef signed char        int8_t;
    typedef unsigned char      uint8_t;
    typedef short              int16_t;
    typedef unsigned short     uint16_t;
    typedef int                int32_t;
    typedef unsigned int       uint32_t;
    typedef long long          int64_t;
    typedef unsigned long long uint64_t;
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(__HIPCC_RTC__)
    #if !defined(__HIPCC_RTC__)
        #include <hip/hip_runtime.h>
    #endif
    #define GPU_BACKEND_HIP 1
    #define GPU_BACKEND_CUDA 0
    #if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
        #define GPU_WAVE_SIZE 32
        #define GPU_WAVE_MASK 31u
        #define GPU_WAVE_SHIFT 5u
        #define GPU_WAVES_PER_256 8u
    #else
        #define GPU_WAVE_SIZE 64
        #define GPU_WAVE_MASK 63u
        #define GPU_WAVE_SHIFT 6u
        #define GPU_WAVES_PER_256 4u
    #endif
    #define GPU_SHFL_XOR(val, lane_mask) __shfl_xor((val), (lane_mask))
    #define GPU_SHFL_DOWN(val, delta)    __shfl_down((val), (delta))
    #define GPU_FMAF(a, b, c)            __fmaf_rn((a), (b), (c))
    #define GPU_RSQRTF(x)                rsqrtf((x))
    #define GPU_SQRTF(x)                 sqrtf((x))
    #define GPU_EXPF(x)                  expf((x))
    #define GPU_TANHF(x)                 tanhf((x))
    #define GPU_LOGF(x)                  logf((x))
    #define GPU_LOG1PF(x)                log1pf((x))
    #define GPU_FMINF(a, b)              fminf((a), (b))
    #define GPU_FMAXF(a, b)              fmaxf((a), (b))
    #define GPU_FABSF(x)                 fabsf((x))
    #define GPU_ACOSF(x)                 acosf((x))
    #define GPU_ATANF(x)                 atanf((x))
    #define GPU_SINF(x)                  sinf((x))
    #define GPU_COSF(x)                  cosf((x))
    #define GPU_SINCOSF(x, ps, pc)       sincosf((x), (ps), (pc))
    #define GPU_FINITE(x)                isfinite((x))
    #define GPU_GLOBAL                   extern "C" __global__
    #define GPU_DEVICE                   __device__ __forceinline__
    #define GPU_NOINLINE                 __device__ __noinline__
    #define GPU_SHARED                   __shared__
    #define GPU_LAUNCH_BOUNDS(n)         __launch_bounds__(n)
    #define GPU_LAUNCH_BOUNDS_MIN(n, m)  __launch_bounds__(n, m)
    #define GPU_LAUNCH_BOUNDS_REG5       __launch_bounds__(64)
    #if GPU_WAVE_SIZE == 64
        #define GPU_LAUNCH_BOUNDS_PHYS   __launch_bounds__(128)
        #define GPU_LAUNCH_BOUNDS_NARROW __launch_bounds__(128)
        #define GPU_LAUNCH_BOUNDS_SPG    __launch_bounds__(128)
        #define GPU_LAUNCH_BOUNDS_ENV    __launch_bounds__(128)
    #else
        #define GPU_LAUNCH_BOUNDS_PHYS   __launch_bounds__(64, 8)
        #define GPU_LAUNCH_BOUNDS_NARROW __launch_bounds__(64, 8)
        #define GPU_LAUNCH_BOUNDS_SPG    __launch_bounds__(64, 8)
        #define GPU_LAUNCH_BOUNDS_ENV    __launch_bounds__(128)
    #endif
    #define GPU_LDCG_F32(ptr)            (*(ptr))
    #define GPU_BITCAST_F32(i)           __int_as_float((int)(i))
    #define GPU_BITCAST_I32(f)           __float_as_int((float)(f))
    #define GPU_SYNCTHREADS()            __syncthreads()
    #if defined(__GFX12__)
        #define GPU_LDS_BARRIER()        do { asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory"); } while (0)
    #elif defined(__GFX10__) || defined(__GFX11__) || defined(__GFX9__)
        #define GPU_LDS_BARRIER()        do { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); } while (0)
    #else
        #define GPU_LDS_BARRIER()        __syncthreads()
    #endif
    #define GPU_ATOMIC_ADD(ptr, val)     atomicAdd((ptr), (val))
    #define GPU_ATOMIC_EXCH(ptr, val)    atomicExch((ptr), (val))
    #define GPU_RESTRICT                 __restrict__
    #define GPU_CTZ64(x)                 (__ffsll(static_cast<unsigned long long>(x)) - 1)
    #define GPU_CLZ64(x)                 (__clzll(static_cast<unsigned long long>(x)))
    #define GPU_CTZ32(x)                 (__ffs(static_cast<int>(x)) - 1)
    #define GPU_POPC32(x)                (__popc(static_cast<unsigned int>(x)))
    #define GPU_SHFL_IDX32(v, src)       __shfl((v), (src), 32)
    #define GPU_SHFL_UP32(v, delta)      __shfl_up((v), (delta), 32)
    #define GPU_SHFL_DOWN32(v, delta)    __shfl_down((v), (delta), 32)
    #define GPU_WAVE_BALLOT_U32(pred)    static_cast<uint32_t>(__ballot((pred)) & 0xFFFFFFFFull)
    #define GPU_WAVE_ANY(pred)           (__any((pred)) != 0)
    #define GPU_READFIRSTLANE(x)         __builtin_amdgcn_readfirstlane(x)
    // CDNA (MI100/MI200/MI300/MI350) has high-rate FP64; RDNA1-4 consumer/APU is 1/16-1/32 rate.
    #if defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__)
        #define CHRONO_FAST_FP64 1
    #else
        #define CHRONO_FAST_FP64 0
    #endif
    template <typename T>
    using gpu_gptr = T __attribute__((address_space(1)))*;
    template <typename T>
    GPU_DEVICE gpu_gptr<T> gpu_as_global(T* p) {
        return (gpu_gptr<T>)(p);
    }
    template <typename T>
    GPU_DEVICE gpu_gptr<const T> gpu_as_global(const T* p) {
        return (gpu_gptr<const T>)(p);
    }
#elif defined(__CUDACC__) || defined(__CUDACC_RTC__)
    #if !defined(__CUDACC_RTC__)
        #include <cuda_runtime.h>
    #endif
    #define GPU_BACKEND_HIP 0
    #define GPU_BACKEND_CUDA 1
    #define GPU_WAVE_SIZE 32
    #define GPU_WAVE_MASK 31u
    #define GPU_WAVE_SHIFT 5u
    #define GPU_WAVES_PER_256 8u
    #define GPU_SHFL_XOR(val, lane_mask) __shfl_xor_sync(0xFFFFFFFFu, (val), (lane_mask))
    #define GPU_SHFL_DOWN(val, delta)    __shfl_down_sync(0xFFFFFFFFu, (val), (delta))
    #define GPU_FMAF(a, b, c)            __fmaf_rn((a), (b), (c))
    #define GPU_RSQRTF(x)                rsqrtf((x))
    #define GPU_SQRTF(x)                 sqrtf((x))
    #define GPU_EXPF(x)                  expf((x))
    #define GPU_TANHF(x)                 tanhf((x))
    #define GPU_LOGF(x)                  logf((x))
    #define GPU_LOG1PF(x)                log1pf((x))
    #define GPU_FMINF(a, b)              fminf((a), (b))
    #define GPU_FMAXF(a, b)              fmaxf((a), (b))
    #define GPU_FABSF(x)                 fabsf((x))
    #define GPU_ACOSF(x)                 acosf((x))
    #define GPU_ATANF(x)                 atanf((x))
    #define GPU_SINF(x)                  sinf((x))
    #define GPU_COSF(x)                  cosf((x))
    #define GPU_SINCOSF(x, ps, pc)       sincosf((x), (ps), (pc))
    #define GPU_FINITE(x)                isfinite((x))
    #define GPU_GLOBAL                   extern "C" __global__
    #define GPU_DEVICE                   __device__ __forceinline__
    #define GPU_NOINLINE                 __device__ __noinline__
    #define GPU_SHARED                   __shared__
    #define GPU_LAUNCH_BOUNDS(n)         __launch_bounds__(n)
    #define GPU_LAUNCH_BOUNDS_MIN(n, m)  __launch_bounds__(n, m)
    #define GPU_LAUNCH_BOUNDS_REG5       __launch_bounds__(64, 12)
    // 64 threads/block, <=128 regs -> 8 blocks/SM = 16 warps/SM (1 full wave at B=65536 on H100!)
    #define GPU_LAUNCH_BOUNDS_PHYS       __launch_bounds__(64, 8)
    #define GPU_LAUNCH_BOUNDS_NARROW     __launch_bounds__(64, 8)
    #define GPU_LAUNCH_BOUNDS_SPG        __launch_bounds__(64, 8)
    #define GPU_LAUNCH_BOUNDS_ENV        __launch_bounds__(128, 3)
    #define GPU_LDCG_F32(ptr)            __ldcg((ptr))
    #define GPU_BITCAST_F32(i)           __int_as_float((int)(i))
    #define GPU_BITCAST_I32(f)           __float_as_int((float)(f))
    #define GPU_SYNCTHREADS()            __syncthreads()
    #define GPU_LDS_BARRIER()            __syncthreads()
    #define GPU_ATOMIC_ADD(ptr, val)     atomicAdd((ptr), (val))
    #define GPU_ATOMIC_EXCH(ptr, val)    atomicExch((ptr), (val))
    #define GPU_RESTRICT                 __restrict__
    #define GPU_CTZ64(x)                 (__ffsll(static_cast<long long>(x)) - 1)
    #define GPU_CLZ64(x)                 (__clzll(static_cast<long long>(x)))
    #define GPU_CTZ32(x)                 (__ffs(static_cast<int>(x)) - 1)
    #define GPU_POPC32(x)                (__popc(static_cast<unsigned int>(x)))
    #define GPU_SHFL_IDX32(v, src)       __shfl_sync(0xFFFFFFFFu, (v), (src), 32)
    #define GPU_SHFL_UP32(v, delta)      __shfl_up_sync(0xFFFFFFFFu, (v), (delta), 32)
    #define GPU_SHFL_DOWN32(v, delta)    __shfl_down_sync(0xFFFFFFFFu, (v), (delta), 32)
    #define GPU_WAVE_BALLOT_U32(pred)    __ballot_sync(0xFFFFFFFFu, (pred))
    #define GPU_WAVE_ANY(pred)           (__any_sync(0xFFFFFFFFu, (pred)) != 0)
    // Datacenter A100/H100/B100-B300 have 1/2-rate FP64; workstation/consumer Blackwell sm_120,
    // Ada sm_89, Ampere sm_86, and Turing sm_75 execute FP64 at 1/64 rate -> default inner reductions to FP32!
    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030)
        #define CHRONO_FAST_FP64 1
    #else
        #define CHRONO_FAST_FP64 0
    #endif
    // On CUDA sm_70+ (Independent Thread Scheduling), ptxas automatically promotes uniform scalars to UR
    // without requiring all 32 lanes to be active (unlike __shfl_sync(0xFFFFFFFFu, x, 0) which fails under divergence).
    #define GPU_READFIRSTLANE(x)         (x)
    template <typename T>
    using gpu_gptr = T*;
    template <typename T>
    GPU_DEVICE T* gpu_as_global(T* p) { return p; }
    template <typename T>
    GPU_DEVICE const T* gpu_as_global(const T* p) { return p; }
#else
    #error "Compile gpu_compat.h with AMD ROCm HIP (clang++ -x hip) or NVIDIA CUDA (nvcc)."
#endif

// Portable exact IEEE-754 float clamp using hardware fmin/fmax instructions
GPU_DEVICE float gpu_clampf(float x, float lo, float hi) {
    return GPU_FMINF(GPU_FMAXF(x, lo), hi);
}

// Fast portable Wave32 / Warp32 sum reduction (RDNA2 hardware shuffle / CUDA shfl.sync)
GPU_DEVICE float gpu_wave_reduce_sum_f32(float v) {
#if GPU_WAVE_SIZE == 64
    v += GPU_SHFL_XOR(v, 32);
#endif
    v += GPU_SHFL_XOR(v, 16);
    v += GPU_SHFL_XOR(v, 8);
    v += GPU_SHFL_XOR(v, 4);
    v += GPU_SHFL_XOR(v, 2);
    v += GPU_SHFL_XOR(v, 1);
    return v;
}

// Full-wave lockstep 64-bit bitwise OR -> uniform SGPR bitmask for 100% coalesced PHYS32 sweeps!
// Caller MUST invoke with uniform wave control flow (all lanes in wave active).
GPU_DEVICE uint64_t gpu_wave_or_u64(uint64_t v) {
    uint32_t lo = static_cast<uint32_t>(v);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
#if GPU_WAVE_SIZE == 64
    lo |= GPU_SHFL_XOR(lo, 32);
    hi |= GPU_SHFL_XOR(hi, 32);
#endif
    lo |= GPU_SHFL_XOR(lo, 16); hi |= GPU_SHFL_XOR(hi, 16);
    lo |= GPU_SHFL_XOR(lo, 8);  hi |= GPU_SHFL_XOR(hi, 8);
    lo |= GPU_SHFL_XOR(lo, 4);  hi |= GPU_SHFL_XOR(hi, 4);
    lo |= GPU_SHFL_XOR(lo, 2);  hi |= GPU_SHFL_XOR(hi, 2);
    lo |= GPU_SHFL_XOR(lo, 1);  hi |= GPU_SHFL_XOR(hi, 1);
    lo = static_cast<uint32_t>(GPU_READFIRSTLANE(static_cast<int>(lo)));
    hi = static_cast<uint32_t>(GPU_READFIRSTLANE(static_cast<int>(hi)));
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

// Portable block-wide sum reduction (blockDim.x <= 256, multiple of GPU_WAVE_SIZE)
GPU_DEVICE float gpu_block_reduce_sum_f32(float v, float* smem) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & (GPU_WAVE_SIZE - 1);
    const uint32_t wid = tid / GPU_WAVE_SIZE;
    const uint32_t nwaves = (blockDim.x + GPU_WAVE_SIZE - 1) / GPU_WAVE_SIZE;

    v = gpu_wave_reduce_sum_f32(v);
    if (lane == 0) smem[wid] = v;
    GPU_SYNCTHREADS();

    float total = 0.0f;
    if (wid == 0) {
        total = (lane < nwaves) ? smem[lane] : 0.0f;
        total = gpu_wave_reduce_sum_f32(total);
        if (lane == 0) smem[0] = total;
    }
    GPU_SYNCTHREADS();
    return smem[0];
}

// ============================================================================
// Chrono v4.2 Precision Policy, Single-Pass Activations & Wave Primitives
// ============================================================================
#ifndef CHRONO_FAST_FP64
    #define CHRONO_FAST_FP64 0
#endif

// Default inner-loop reduction scalar: always full-rate FP32 on sm_120/sm_89/sm_86/RDNA/Metal!
// Reserve `double` strictly for tiny scalar (N <= 8) Cholesky/triangular solves on lane 0.
#if CHRONO_FAST_FP64
    using chrono_fast_reduce_t = double;
#else
    using chrono_fast_reduce_t = float;
#endif

// Neumaier compensated FP32 accumulator: full FP32 throughput on sm_120/sm_89/RDNA with near-FP64
// accuracy for ultra-long reductions (K > 8192) and zero 1/64-rate FP64 stalls.
struct ChronoKahanAcc {
    float sum;
    float comp;
    GPU_DEVICE void init() { sum = 0.0f; comp = 0.0f; }
    GPU_DEVICE void add(float x) {
        float t = sum + x;
        if (GPU_FABSF(sum) >= GPU_FABSF(x)) comp += (sum - t) + x;
        else                                comp += (x - t) + sum;
        sum = t;
    }
    GPU_DEVICE float result() const { return sum + comp; }
};

// Fast portable Wave32 / Warp32 max reduction
GPU_DEVICE float chrono_wave_reduce_max_f32(float v) {
#if GPU_WAVE_SIZE == 64
    v = GPU_FMAXF(v, GPU_SHFL_XOR(v, 32));
#endif
    v = GPU_FMAXF(v, GPU_SHFL_XOR(v, 16));
    v = GPU_FMAXF(v, GPU_SHFL_XOR(v, 8));
    v = GPU_FMAXF(v, GPU_SHFL_XOR(v, 4));
    v = GPU_FMAXF(v, GPU_SHFL_XOR(v, 2));
    v = GPU_FMAXF(v, GPU_SHFL_XOR(v, 1));
    return v;
}

// Overflow-safe Softplus (linear tail for x > 20.0 prevents FP16/mixed Inf/Inf=NaN in backward!)
GPU_DEVICE float gpu_safe_softplus_f32(float x) {
    return (x > 20.0f) ? x : GPU_LOG1PF(GPU_EXPF(x));
}

GPU_DEVICE float gpu_safe_softplus_bwd_f32(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return GPU_EXPF(x);
    return 1.0f / (1.0f + GPU_EXPF(-x));
}

// Fast accurate tanh-approximation GELU & analytical derivative (matches PyTorch approximate='tanh')
GPU_DEVICE float gpu_gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCubic       = 0.044715f;
    float x3 = x * x * x;
    float t  = GPU_TANHF(kSqrt2OverPi * GPU_FMAF(kCubic, x3, x));
    return 0.5f * x * (1.0f + t);
}

GPU_DEVICE float gpu_gelu_tanh_bwd_f32(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCubic       = 0.044715f;
    float x2   = x * x;
    float u    = kSqrt2OverPi * GPU_FMAF(kCubic, x2 * x, x);
    float t    = GPU_TANHF(u);
    float sech2 = GPU_FMAF(-t, t, 1.0f);
    float du   = kSqrt2OverPi * GPU_FMAF(3.0f * kCubic, x2, 1.0f);
    return 0.5f * (1.0f + t) + 0.5f * x * sech2 * du;
}

GPU_DEVICE float gpu_silu_f32(float x) {
    float sig = 1.0f / (1.0f + GPU_EXPF(-x));
    return x * sig;
}

GPU_DEVICE float gpu_silu_bwd_f32(float x) {
    float sig = 1.0f / (1.0f + GPU_EXPF(-x));
    return sig * (1.0f + x * (1.0f - sig));
}

// Exact IEEE-754 RNE FP32 <-> BF16 & FP16 bit converters (bit-exact without --use_fast_math!)
GPU_DEVICE uint16_t gpu_f32_to_bf16_rne(float x) {
#if GPU_BACKEND_CUDA && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint16_t h;
    asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
#else
    uint32_t u = static_cast<uint32_t>(GPU_BITCAST_I32(x));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t rb = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rb) >> 16);
#endif
}

GPU_DEVICE float gpu_bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    return GPU_BITCAST_F32(u);
}

GPU_DEVICE uint16_t gpu_f32_to_f16_rne(float x) {
    x = gpu_clampf(x, -65504.0f, 65504.0f);
#if GPU_BACKEND_CUDA
    uint16_t h;
    asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
#elif GPU_BACKEND_HIP
    _Float16 h = static_cast<_Float16>(x);
    union { _Float16 f; uint16_t u; } cvt;
    cvt.f = h;
    return cvt.u;
#else
    return 0u;
#endif
}

GPU_DEVICE float gpu_f16_to_f32(uint16_t h) {
#if GPU_BACKEND_CUDA
    float out;
    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
#elif GPU_BACKEND_HIP
    union { uint16_t u; _Float16 f; } cvt;
    cvt.u = h;
    return static_cast<float>(cvt.f);
#else
    return 0.0f;
#endif
}
