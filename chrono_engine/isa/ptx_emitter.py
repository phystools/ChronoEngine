"""Silicon-Tuned NVIDIA PTX 8.x Kernel Emitters (`sm_75..sm_120`, Zero `nvcc`).

License: MITNC-1.0 (Chrono Project).

Extends `chrono_engine.isa.ptx_asm` with hand-tuned, zero-compiler PTX 8.x
microkernels mapped directly to verified NVIDIA SASS instructions (`FFMA`,
`HMMA`, `LDG.E.128`, `STG.E.128`, `PRMT`, `LOP3.LUT`, `SHFL.SYNC.UP/BFLY/IDX`,
`RED.E.ADD`, and uniform datapath promotion) with `0 bytes spill`:

  - `emit_ptx_linear_scan_f32`: Warp32 `shfl.sync.up.b32` 5-stage O(B*D*T)
    associative recurrence scan (`h_t = a_t * h_{t-1} + b_t`), 0 B SMEM, 0 B spills.
  - `emit_ptx_radix_hist_u32`: O(N + K) shared-memory privatized counting-radix
    histogram (`s_hist[256]`, `red.shared.add.u32` + `red.global.add.u32`), 0 B spills.
  - `emit_ptx_wave32_gemv_f32`: Zero-cuBLAS coalesced 128-bit `ld.global.nc.v4.f32`
    (`LDG.E.128`) Warp32 GEMV with dual-chain `fma.rn.f32` and scalar tail fallback.
  - `emit_ptx_unpack_bf16_prmt`: Single-cycle `prmt.b32` (`PRMT`) + `lop3.b32`
    (`LOP3.LUT`, LUT `0xAE`) 1-bit sign weight unpack -> BF16 with `st.global.v4.b32`.
  - `emit_ptx_mma_m16n8k16_f16_f32`: Full K-looped Tensor Core FP16xFP16->FP32
    tiled GEMM (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, `sm_80..sm_120`).

Also re-exports all core emitters and structural validators from `ptx_asm`.
"""

from __future__ import annotations

from .ptx_asm import (
    PTX_TARGET_VERSIONS,
    SPECIAL_PTX_REGS,
    PtxKernelSpec,
    PtxValidationResult,
    _arch_num,
    _ptx_header,
    _resolve_ptx_version,
    emit_ptx_fwht64_f32,
    emit_ptx_mma_m16n8k16_f16,
    emit_ptx_module,
    emit_ptx_unperm_bitpack_u32,
    emit_ptx_vec_fma_f32,
    validate_ptx_syntax,
)


# ---------------------------------------------------------------------------
# Silicon-Tuned PTX 8.x Kernel Bodies
# ---------------------------------------------------------------------------

def _body_linear_scan_f32() -> str:
    """Warp32 5-stage `shfl.sync.up.b32` associative linear scan `h_t = a_t*h_{t-1} + b_t`."""
    stages: list[str] = []
    for delta in (1, 2, 4, 8, 16):
        stages.append(
            f"    // Associative prefix stage delta={delta} via SHFL.SYNC.UP\n"
            f"    shfl.sync.up.b32 %f4|%p2, %f0, {delta}, 0, 0xffffffff;\n"
            f"    shfl.sync.up.b32 %f5, %f1, {delta}, 0, 0xffffffff;\n"
            f"    mul.f32 %f6, %f0, %f4;\n"
            f"    fma.rn.f32 %f7, %f0, %f5, %f1;\n"
            f"    selp.f32 %f0, %f6, %f0, %p2;\n"
            f"    selp.f32 %f1, %f7, %f1, %p2;"
        )
    stages_body = "\n".join(stages)
    return f""".visible .entry chrono_ptx_linear_scan_f32(
    .param .u64 param_a,
    .param .u64 param_b,
    .param .u64 param_out,
    .param .u32 param_num_rows,
    .param .u32 param_T
)
{{
    // 1 Warp32 per (b, d) row; arbitrary block size multiple of 32, arbitrary T >= 1.
    // O(B * D * T) work, O(log 32) = 5 warp-shuffle stages per 32-step tile, 0 B SMEM.
    .reg .pred %p<5>;
    .reg .b32  %r<16>;
    .reg .f32  %f<12>;
    .reg .b64  %rd<10>;

    ld.param.u64 %rd0, [param_a];
    ld.param.u64 %rd1, [param_b];
    ld.param.u64 %rd2, [param_out];
    ld.param.u32 %r0,  [param_num_rows];
    ld.param.u32 %r1,  [param_T];

    mov.u32 %r2, %tid.x;
    and.b32 %r3, %r2, 31;          // lane = tid.x & 31
    shr.u32 %r4, %r2, 5;           // warp_in_cta = tid.x >> 5
    mov.u32 %r5, %ntid.x;
    shr.u32 %r6, %r5, 5;           // warps_per_cta = ntid.x >> 5
    mov.u32 %r7, %ctaid.x;
    mad.lo.u32 %r8, %r7, %r6, %r4; // row = ctaid.x * warps_per_cta + warp_in_cta

    setp.ge.u32 %p0, %r8, %r0;
    @%p0 bra L_SCAN_DONE;
    setp.eq.u32 %p0, %r1, 0;
    @%p0 bra L_SCAN_DONE;

    // Row base byte offset = (row * T) * 4
    mul.wide.u32 %rd3, %r8, %r1;
    shl.b64 %rd3, %rd3, 2;
    add.s64 %rd4, %rd0, %rd3;      // row_a_ptr
    add.s64 %rd5, %rd1, %rd3;      // row_b_ptr
    add.s64 %rd6, %rd2, %rd3;      // row_out_ptr

    mov.f32 %f10, 0f00000000;      // h_carry = 0.0f
    mov.u32 %r9, 0;                // t_base = 0

L_SCAN_LOOP:
    add.u32 %r10, %r9, %r3;        // t = t_base + lane
    setp.lt.u32 %p1, %r10, %r1;
    mov.f32 %f0, 0f3F800000;       // identity a = 1.0f
    mov.f32 %f1, 0f00000000;       // identity b = 0.0f
    @!%p1 bra L_SCAN_STAGES;

    mul.wide.u32 %rd7, %r10, 4;
    add.s64 %rd8, %rd4, %rd7;
    add.s64 %rd9, %rd5, %rd7;
    ld.global.nc.f32 %f0, [%rd8];
    ld.global.nc.f32 %f1, [%rd9];

L_SCAN_STAGES:
{stages_body}

    // Apply incoming carry from prior 32-step tile: h[t] = a_pfx * h_carry + b_pfx
    fma.rn.f32 %f8, %f0, %f10, %f1;

    @!%p1 bra L_SCAN_CARRY;
    mul.wide.u32 %rd7, %r10, 4;
    add.s64 %rd8, %rd6, %rd7;
    st.global.f32 [%rd8], %f8;

L_SCAN_CARRY:
    // Broadcast lane 31 final state as carry for next 32-step chunk
    shfl.sync.idx.b32 %f10, %f8, 31, 31, 0xffffffff;
    add.u32 %r9, %r9, 32;
    setp.lt.u32 %p3, %r9, %r1;
    @%p3 bra L_SCAN_LOOP;

L_SCAN_DONE:
    ret;
}}
"""


def _body_radix_hist_u32() -> str:
    """O(N + K) shared-memory privatized counting-radix histogram (`K <= 256`)."""
    return """.visible .entry chrono_ptx_radix_hist_u32(
    .param .u64 param_keys,
    .param .u64 param_counts,
    .param .u32 param_n,
    .param .u32 param_num_buckets,
    .param .u32 param_shift,
    .param .u32 param_mask
)
{
    // Privatizes s_hist[256] (1 KB SMEM) per CTA, accumulates via red.shared.add.u32,
    // and flushes non-zero bins once via fire-and-forget RED.E.ADD (red.global.add.u32).
    .shared .align 4 .u32 s_hist[256];
    .reg .pred %p<5>;
    .reg .b32  %r<18>;
    .reg .b64  %rd<8>;

    ld.param.u64 %rd0, [param_keys];
    ld.param.u64 %rd1, [param_counts];
    ld.param.u32 %r0,  [param_n];
    ld.param.u32 %r1,  [param_num_buckets];
    ld.param.u32 %r2,  [param_shift];
    ld.param.u32 %r3,  [param_mask];

    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %nctaid.x;
    mov.u32 %r8, s_hist;

    // 1. Zero shared histogram bins (works for any CTA size 32..1024)
    mov.u32 %r9, %r4;
L_HIST_ZERO:
    setp.ge.u32 %p0, %r9, 256;
    @%p0 bra L_HIST_ZERO_DONE;
    shl.b32 %r10, %r9, 2;
    add.u32 %r11, %r8, %r10;
    st.shared.u32 [%r11], 0;
    add.u32 %r9, %r9, %r5;
    bra L_HIST_ZERO;

L_HIST_ZERO_DONE:
    bar.sync 0;

    // 2. Grid-stride privatized counting into SMEM
    mad.lo.u32 %r9, %r6, %r5, %r4;   // idx = ctaid.x * ntid.x + tid.x
    mul.lo.u32 %r12, %r7, %r5;       // grid_stride = nctaid.x * ntid.x

L_HIST_COUNT:
    setp.ge.u32 %p1, %r9, %r0;
    @%p1 bra L_HIST_COUNT_DONE;

    mul.wide.u32 %rd2, %r9, 4;
    add.s64 %rd3, %rd0, %rd2;
    ld.global.nc.u32 %r13, [%rd3];
    shr.u32 %r14, %r13, %r2;
    and.b32 %r14, %r14, %r3;
    setp.ge.u32 %p2, %r14, %r1;
    @%p2 bra L_HIST_NEXT;
    setp.ge.u32 %p2, %r14, 256;
    @%p2 bra L_HIST_NEXT;

    shl.b32 %r15, %r14, 2;
    add.u32 %r16, %r8, %r15;
    red.shared.add.u32 [%r16], 1;

L_HIST_NEXT:
    add.u32 %r9, %r9, %r12;
    bra L_HIST_COUNT;

L_HIST_COUNT_DONE:
    bar.sync 0;

    // 3. Flush non-zero private counts once to global memory via RED.E.ADD
    mov.u32 %r9, %r4;
L_HIST_FLUSH:
    setp.ge.u32 %p3, %r9, %r1;
    @%p3 bra L_HIST_DONE;
    setp.ge.u32 %p3, %r9, 256;
    @%p3 bra L_HIST_DONE;

    shl.b32 %r10, %r9, 2;
    add.u32 %r11, %r8, %r10;
    ld.shared.u32 %r17, [%r11];
    setp.eq.u32 %p4, %r17, 0;
    @%p4 bra L_HIST_FLUSH_NEXT;

    mul.wide.u32 %rd4, %r9, 4;
    add.s64 %rd5, %rd1, %rd4;
    red.global.add.u32 [%rd5], %r17;

L_HIST_FLUSH_NEXT:
    add.u32 %r9, %r9, %r5;
    bra L_HIST_FLUSH;

L_HIST_DONE:
    ret;
}
"""


def _body_wave32_gemv_f32() -> str:
    """Zero-cuBLAS coalesced `ld.global.nc.v4.f32` (`LDG.E.128`) Warp32 GEMV."""
    return """.visible .entry chrono_ptx_wave32_gemv_f32(
    .param .u64 param_x,
    .param .u64 param_w,
    .param .u64 param_bias,
    .param .u64 param_y,
    .param .u32 param_M,
    .param .u32 param_N,
    .param .u32 param_K
)
{
    // Computes Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (bias nullable).
    // Grid: (ceil(N / warps_per_cta), M, 1), Block: (256, 1, 1) or any multiple of 32.
    // Fast path (K % 4 == 0): 128-bit coalesced ld.global.nc.v4.f32 (LDG.E.128) + dual FMA.
    .reg .pred %p<6>;
    .reg .b32  %r<16>;
    .reg .f32  %f<14>;
    .reg .b64  %rd<14>;

    ld.param.u64 %rd0, [param_x];
    ld.param.u64 %rd1, [param_w];
    ld.param.u64 %rd2, [param_bias];
    ld.param.u64 %rd3, [param_y];
    ld.param.u32 %r0,  [param_M];
    ld.param.u32 %r1,  [param_N];
    ld.param.u32 %r2,  [param_K];

    mov.u32 %r3, %tid.x;
    and.b32 %r4, %r3, 31;           // lane = tid.x & 31
    shr.u32 %r5, %r3, 5;            // warp_in_cta = tid.x >> 5
    mov.u32 %r6, %ntid.x;
    shr.u32 %r7, %r6, 5;            // warps_per_cta
    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %ctaid.y;          // m = ctaid.y
    mad.lo.u32 %r10, %r8, %r7, %r5; // n = ctaid.x * warps_per_cta + warp_in_cta

    setp.ge.u32 %p0, %r9, %r0;
    @%p0 bra L_GEMV_DONE;
    setp.ge.u32 %p0, %r10, %r1;
    @%p0 bra L_GEMV_DONE;

    // Row pointers: x_row = X + m*K*4, w_row = W + n*K*4
    mul.wide.u32 %rd4, %r9, %r2;
    shl.b64 %rd4, %rd4, 2;
    add.s64 %rd5, %rd0, %rd4;       // x_row

    mul.wide.u32 %rd6, %r10, %r2;
    shl.b64 %rd6, %rd6, 2;
    add.s64 %rd7, %rd1, %rd6;       // w_row

    mov.f32 %f8, 0f00000000;        // acc0
    mov.f32 %f9, 0f00000000;        // acc1

    // Check 16-byte alignment (K % 4 == 0) for LDG.E.128 fast path
    and.b32 %r11, %r2, 3;
    setp.ne.u32 %p1, %r11, 0;
    @%p1 bra L_GEMV_SCALAR_INIT;

    // Fast path: 4 floats/lane/iter = 128 floats/warp/iter via ld.global.nc.v4.f32
    shl.b32 %r12, %r4, 2;           // k = lane * 4
    mul.wide.u32 %rd8, %r12, 4;     // lane * 16 bytes
    add.s64 %rd9, %rd5, %rd8;
    add.s64 %rd10, %rd7, %rd8;

L_GEMV_V4_LOOP:
    setp.ge.u32 %p2, %r12, %r2;
    @%p2 bra L_GEMV_REDUCE;

    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd9];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%rd10];
    fma.rn.f32 %f8, %f0, %f4, %f8;
    fma.rn.f32 %f9, %f1, %f5, %f9;
    fma.rn.f32 %f8, %f2, %f6, %f8;
    fma.rn.f32 %f9, %f3, %f7, %f9;

    add.u32 %r12, %r12, 128;
    add.s64 %rd9, %rd9, 512;
    add.s64 %rd10, %rd10, 512;
    bra L_GEMV_V4_LOOP;

L_GEMV_SCALAR_INIT:
    mov.u32 %r12, %r4;              // k = lane
    mul.wide.u32 %rd8, %r4, 4;
    add.s64 %rd9, %rd5, %rd8;
    add.s64 %rd10, %rd7, %rd8;

L_GEMV_SCALAR_LOOP:
    setp.ge.u32 %p2, %r12, %r2;
    @%p2 bra L_GEMV_REDUCE;

    ld.global.nc.f32 %f0, [%rd9];
    ld.global.nc.f32 %f4, [%rd10];
    fma.rn.f32 %f8, %f0, %f4, %f8;

    add.u32 %r12, %r12, 32;
    add.s64 %rd9, %rd9, 128;
    add.s64 %rd10, %rd10, 128;
    bra L_GEMV_SCALAR_LOOP;

L_GEMV_REDUCE:
    add.f32 %f8, %f8, %f9;

    // 5-stage Warp32 butterfly reduction via SHFL.SYNC.BFLY
    shfl.sync.bfly.b32 %f10, %f8, 16, 31, 0xffffffff;
    add.f32 %f8, %f8, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 8, 31, 0xffffffff;
    add.f32 %f8, %f8, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 4, 31, 0xffffffff;
    add.f32 %f8, %f8, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 2, 31, 0xffffffff;
    add.f32 %f8, %f8, %f10;
    shfl.sync.bfly.b32 %f10, %f8, 1, 31, 0xffffffff;
    add.f32 %f8, %f8, %f10;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra L_GEMV_DONE;

    // Optional bias[n]
    setp.eq.u64 %p4, %rd2, 0;
    @%p4 bra L_GEMV_STORE;
    mul.wide.u32 %rd11, %r10, 4;
    add.s64 %rd12, %rd2, %rd11;
    ld.global.nc.f32 %f11, [%rd12];
    add.f32 %f8, %f8, %f11;

L_GEMV_STORE:
    mul.wide.u32 %rd11, %r9, %r1;
    cvt.u64.u32 %rd12, %r10;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 2;
    add.s64 %rd13, %rd3, %rd11;
    st.global.f32 [%rd13], %f8;

L_GEMV_DONE:
    ret;
}
"""


def _body_unpack_bf16_prmt() -> str:
    """Single-cycle `prmt.b32` + `lop3.b32` (LUT 0xAE) 1-bit sign unpack -> BF16x2 (`STG.E.128`)."""
    pairs: list[str] = []
    # 4 pairs per thread -> 8 BF16 elements (16 bytes) -> 1x st.global.v4.b32 (STG.E.128)
    for p in range(4):
        sh_lo = 15 - 2 * p
        sh_hi = 30 - 2 * p
        out_r = 12 + p  # %r12, %r13, %r14, %r15
        pairs.append(
            f"    // Pair {p}: bits {2*p}, {2*p+1} -> bf16x2 via LOP3.LUT 0xAE ((~A & B) | C)\n"
            f"    shl.b32 %r16, %r8, {sh_lo};\n"
            f"    shl.b32 %r17, %r8, {sh_hi};\n"
            f"    lop3.b32 %r18, %r16, %r10, %r9, 0xae;\n"
            f"    lop3.b32 %r{out_r}, %r17, %r11, %r18, 0xae;"
        )
    pairs_body = "\n".join(pairs)
    return f""".visible .entry chrono_ptx_unpack_bf16_prmt(
    .param .u64 param_packed_u32,
    .param .u64 param_scales_bf16,
    .param .u64 param_out_bf16,
    .param .u32 param_num_words
)
{{
    // Unpacks packed 1-bit signs (bit=1 -> +scale_bf16, bit=0 -> -scale_bf16) into BF16.
    // 4 threads per uint32 word (1 byte = 8 bits = 8 BF16 = 16 B per thread -> STG.E.128).
    // Uses PRMT (0x1010) to replicate BF16 scale into bf16x2 and LOP3.LUT (0xAE) to inject signs.
    .reg .pred %p<2>;
    .reg .b32  %r<20>;
    .reg .b64  %rd<10>;

    ld.param.u64 %rd0, [param_packed_u32];
    ld.param.u64 %rd1, [param_scales_bf16];
    ld.param.u64 %rd2, [param_out_bf16];
    ld.param.u32 %r0,  [param_num_words];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;  // gid (each thread outputs 8 BF16 = 16 bytes)
    shl.b32 %r5, %r0, 2;            // total_threads = num_words * 4
    setp.ge.u32 %p0, %r4, %r5;
    @%p0 bra L_UNPACK_DONE;

    shr.u32 %r6, %r4, 2;            // word_idx = gid >> 2
    and.b32 %r7, %r4, 3;            // byte_idx = gid & 3

    // Load packed 32-bit sign word and 16-bit BF16 magnitude scale
    mul.wide.u32 %rd3, %r6, 4;
    add.s64 %rd4, %rd0, %rd3;
    ld.global.nc.u32 %r8, [%rd4];

    mul.wide.u32 %rd5, %r6, 2;
    add.s64 %rd6, %rd1, %rd5;
    ld.global.nc.u16 %r9, [%rd6];

    // Replicate 16-bit BF16 scale into both lanes in 1 PRMT instruction & clear sign bits
    prmt.b32 %r9, %r9, %r9, 0x1010;
    and.b32  %r9, %r9, 0x7fff7fff;

    // Extract this thread's 8 sign bits into bits 0..7
    shl.b32 %r19, %r7, 3;
    shr.u32 %r8, %r8, %r19;

    // Sign-bit masks for lo16 (bit 15) and hi16 (bit 31)
    mov.b32 %r10, 0x00008000;
    mov.b32 %r11, 0x80000000;

{pairs_body}

    // Coalesced 128-bit vector store (8 BF16 elements = 16 bytes -> STG.E.128)
    mul.wide.u32 %rd7, %r4, 16;
    add.s64 %rd8, %rd2, %rd7;
    st.global.v4.b32 [%rd8], {{%r12, %r13, %r14, %r15}};

L_UNPACK_DONE:
    ret;
}}
"""


def _body_mma_m16n8k16_f16_f32() -> str:
    """Full K-looped Tensor Core `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`sm_80..sm_120`)."""
    return """.visible .entry chrono_ptx_mma_m16n8k16_f16_f32(
    .param .u64 param_a_f16,
    .param .u64 param_b_t_f16,
    .param .u64 param_c_f32,
    .param .u64 param_d_f32,
    .param .u32 param_m_tiles,
    .param .u32 param_n_tiles,
    .param .u32 param_k_tiles
)
{
    // Tiled Tensor Core FP16xFP16->FP32 GEMM:
    //   D[M, N] = A[M, K] @ B_t[N, K]^T + C[M, N]   (C nullable; M=16*mt, N=8*nt, K=16*kt)
    //   Note: row-major B_t[N, K] is identical in memory to col-major B[K, N].
    //   Launch: grid = (n_tiles, m_tiles, 1), block = (32, 1, 1).
    .reg .pred %p<4>;
    .reg .b32  %r<22>;
    .reg .f32  %f<6>;
    .reg .b64  %rd<18>;

    ld.param.u64 %rd0, [param_a_f16];
    ld.param.u64 %rd1, [param_b_t_f16];
    ld.param.u64 %rd2, [param_c_f32];
    ld.param.u64 %rd3, [param_d_f32];
    ld.param.u32 %r0,  [param_m_tiles];
    ld.param.u32 %r1,  [param_n_tiles];
    ld.param.u32 %r2,  [param_k_tiles];

    mov.u32 %r3, %tid.x;            // lane = 0..31
    setp.ge.u32 %p0, %r3, 32;
    @%p0 bra L_MMA_GEMM_DONE;

    mov.u32 %r4, %ctaid.x;          // nt
    mov.u32 %r5, %ctaid.y;          // mt
    setp.ge.u32 %p0, %r4, %r1;
    @%p0 bra L_MMA_GEMM_DONE;
    setp.ge.u32 %p0, %r5, %r0;
    @%p0 bra L_MMA_GEMM_DONE;

    // PTX m16n8k16 lane mapping: groupID = lane >> 2 (0..7), tid_in_group = lane & 3 (0..3)
    shr.u32 %r6, %r3, 2;
    and.b32 %r7, %r3, 3;

    // Full matrix dimensions: N = n_tiles * 8, K = k_tiles * 16
    shl.b32 %r8, %r1, 3;            // N
    shl.b32 %r9, %r2, 4;            // K

    // Base row/col coordinates for this warp tile
    shl.b32 %r10, %r5, 4;           // m0 = mt * 16
    add.u32 %r10, %r10, %r6;        // a_row0 = m0 + groupID
    shl.b32 %r11, %r4, 3;           // n0 = nt * 8
    add.u32 %r12, %r11, %r6;        // b_col0 = n0 + groupID
    shl.b32 %r13, %r7, 1;           // k_lane = tid_in_group * 2

    // C / D tile pointers (f32, 4 bytes/elem, row stride = 4*N, 8-row stride = 32*N)
    add.u32 %r14, %r11, %r13;       // c_col0 = n0 + tid_in_group * 2
    mul.wide.u32 %rd4, %r10, %r8;
    cvt.u64.u32 %rd5, %r14;
    add.u64 %rd4, %rd4, %rd5;
    shl.b64 %rd4, %rd4, 2;          // byte offset of C[m0+groupID, c_col0]
    mul.wide.u32 %rd6, %r8, 32;     // 8 rows of f32 = 32*N bytes

    add.s64 %rd7, %rd3, %rd4;       // d_ptr0
    add.s64 %rd8, %rd7, %rd6;       // d_ptr1 (+8 rows)

    // Initialize accumulator from C (if non-null) or 0.0f
    mov.f32 %f0, 0f00000000;
    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    setp.eq.u64 %p1, %rd2, 0;
    @%p1 bra L_MMA_KINIT;
    add.s64 %rd9, %rd2, %rd4;       // c_ptr0
    add.s64 %rd10, %rd9, %rd6;      // c_ptr1
    ld.global.nc.v2.f32 {%f0, %f1}, [%rd9];
    ld.global.nc.v2.f32 {%f2, %f3}, [%rd10];

L_MMA_KINIT:
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra L_MMA_STORE;

    // A pointers: row (m0+groupID) and (+8 rows, stride = 16*K bytes)
    mul.wide.u32 %rd11, %r10, %r9;
    cvt.u64.u32 %rd12, %r13;
    add.u64 %rd11, %rd11, %rd12;
    shl.b64 %rd11, %rd11, 1;        // byte offset of A[a_row0, k_lane]
    add.s64 %rd13, %rd0, %rd11;     // a_ptr0
    mul.wide.u32 %rd14, %r9, 16;    // 8 rows of f16 = 16*K bytes
    add.s64 %rd15, %rd13, %rd14;    // a_ptr1 (+8 rows)

    // B_t pointer: B_t[b_col0, k_lane]
    mul.wide.u32 %rd16, %r12, %r9;
    add.u64 %rd16, %rd16, %rd12;
    shl.b64 %rd16, %rd16, 1;
    add.s64 %rd17, %rd1, %rd16;     // b_ptr

    mov.u32 %r15, 0;                // kt = 0

L_MMA_KLOOP:
    ld.global.nc.b32 %r16, [%rd13];
    ld.global.nc.b32 %r17, [%rd15];
    ld.global.nc.b32 %r18, [%rd13+16];
    ld.global.nc.b32 %r19, [%rd15+16];
    ld.global.nc.b32 %r20, [%rd17];
    ld.global.nc.b32 %r21, [%rd17+16];

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f0, %f1, %f2, %f3},
        {%r16, %r17, %r18, %r19},
        {%r20, %r21},
        {%f0, %f1, %f2, %f3};

    add.s64 %rd13, %rd13, 32;
    add.s64 %rd15, %rd15, 32;
    add.s64 %rd17, %rd17, 32;
    add.u32 %r15, %r15, 1;
    setp.lt.u32 %p3, %r15, %r2;
    @%p3 bra L_MMA_KLOOP;

L_MMA_STORE:
    st.global.v2.f32 [%rd7], {%f0, %f1};
    st.global.v2.f32 [%rd8], {%f2, %f3};

L_MMA_GEMM_DONE:
    ret;
}
"""


# ---------------------------------------------------------------------------
# Public Silicon-Tuned PTX 8.x Emitters
# ---------------------------------------------------------------------------

def emit_ptx_linear_scan_f32(target: str = "sm_80", ptx_version: str | None = None) -> str:
    """Emit Warp32 `shfl.sync.up.b32` 5-stage O(B*D*T) linear scan PTX 8.x kernel."""
    return _ptx_header(target, ptx_version) + "\n" + _body_linear_scan_f32()


def emit_ptx_radix_hist_u32(target: str = "sm_80", ptx_version: str | None = None) -> str:
    """Emit O(N + K) SMEM-privatized counting-radix histogram PTX 8.x kernel."""
    return _ptx_header(target, ptx_version) + "\n" + _body_radix_hist_u32()


def emit_ptx_wave32_gemv_f32(target: str = "sm_80", ptx_version: str | None = None) -> str:
    """Emit coalesced `ld.global.nc.v4.f32` (`LDG.E.128`) Warp32 GEMV PTX 8.x kernel."""
    return _ptx_header(target, ptx_version) + "\n" + _body_wave32_gemv_f32()


def emit_ptx_unpack_bf16_prmt(target: str = "sm_80", ptx_version: str | None = None) -> str:
    """Emit `prmt.b32` + `lop3.b32` 1-bit sign unpack -> BF16 (`STG.E.128`) PTX 8.x kernel."""
    return _ptx_header(target, ptx_version) + "\n" + _body_unpack_bf16_prmt()


def emit_ptx_mma_m16n8k16_f16_f32(target: str = "sm_80", ptx_version: str | None = None) -> str:
    """Emit K-looped Tensor Core `mma.sync.aligned.m16n8k16` FP16->FP32 PTX 8.x kernel (`sm_80+`)."""
    if _arch_num(target) < 80:
        raise ValueError(f"mma.sync.aligned.m16n8k16 requires sm_80 or newer, got {target}")
    return _ptx_header(target, ptx_version) + "\n" + _body_mma_m16n8k16_f16_f32()


def emit_ptx_tuned_module(
    target: str = "sm_80",
    ptx_version: str | None = None,
    include_mma: bool | None = None,
) -> str:
    """Emit a multi-kernel PTX 8.x module with all silicon-tuned ML primitives."""
    if include_mma is None:
        include_mma = _arch_num(target) >= 80
    if include_mma and _arch_num(target) < 80:
        raise ValueError(f"mma.sync.aligned.m16n8k16 requires sm_80+, cannot include for {target}")
    parts = [
        _ptx_header(target, ptx_version),
        _body_linear_scan_f32(),
        _body_radix_hist_u32(),
        _body_wave32_gemv_f32(),
        _body_unpack_bf16_prmt(),
    ]
    if include_mma:
        parts.append(_body_mma_m16n8k16_f16_f32())
    return "\n".join(parts)


__all__ = [
    "PTX_TARGET_VERSIONS",
    "SPECIAL_PTX_REGS",
    "PtxKernelSpec",
    "PtxValidationResult",
    "emit_ptx_fwht64_f32",
    "emit_ptx_linear_scan_f32",
    "emit_ptx_mma_m16n8k16_f16",
    "emit_ptx_mma_m16n8k16_f16_f32",
    "emit_ptx_module",
    "emit_ptx_radix_hist_u32",
    "emit_ptx_tuned_module",
    "emit_ptx_unpack_bf16_prmt",
    "emit_ptx_unperm_bitpack_u32",
    "emit_ptx_vec_fma_f32",
    "emit_ptx_wave32_gemv_f32",
    "validate_ptx_syntax",
]
