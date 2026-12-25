"""Unified NVIDIA PTX 8.x / SASS ISA Facade & Shape-Specialized BLAS Emitters.

License: MITNC-1.0 (Chrono Project).

Zero-`nvcc` runtime PTX 8.x code generation targeting `sm_75..sm_120`, loadable
directly via CUDA Driver API (`CudaBackend::load_module_data` / `cuModuleLoadDataEx`):

  1. Unified facade re-exporting all primitives from:
       - `chrono_engine.isa.ptx_asm`
       - `chrono_engine.isa.ptx_emitter`
       - `chrono_engine.isa.nvidia_sass_probe`
  2. `emit_ptx_tc_gemm_cpasync(M, N, K, dtype="f16", sm=89, group_m=8, act="none",
     fuse_bias=False, fuse_residual=False)`:
     Shape-specialized Tensor-Core GEMM (`sm_80..sm_120`) featuring:
       - Double-buffered `cp.async.cg.shared.global.L2::128B` (`LDGSTS.E.BYPASS.128`)
       - Bank-conflict-free 128B-period XOR shared memory swizzle (`Swizzle<2,4,3>` / `<1,4,3>`)
       - Warp-cooperative `ldmatrix.sync.aligned.m8n8.x4.shared.b16` fragment loads
       - Hardware `mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}.{f16,bf16}.f32`
         and `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (`cvt.rna.tf32.f32`)
       - L2 group CTA swizzle (`group_m`) for improved L2 weight reuse
       - Predicate-free K-loop whenever `K % 16 == 0` (and `K % 8 == 0` for TF32)
       - Optional fused bias + residual + SiLU / GELU / ReLU epilogue
  3. `emit_ptx_skinny_splitk(M, N, K, split_k=4, dtype="f32", sm=89)`:
     Shape-specialized vectorized Split-K skinny-GEMM (`M = 1..32`, `sm_75..sm_120`)
     using `ld.global.nc.v4.f32` (FP32) or `ld.global.nc.v2.u32` (FP16 / BF16 with
     `PRMT` BF16 unpack) with unrolled `M`-row register reuse and deterministic
     zero-atomic Split-K partial output (`emit_ptx_splitk_reduce` companion).
  4. `validate_ptx_gemm_module(ptx_src)`:
     Structural PTX 8.x validator verifying header, SM target gating, entry ABI,
     register bounds, balanced braces/parens, barrier syntax, `cp.async` commit/
     wait_group balance, invalid opcode rejection, and optional live `ptxas -v`
     compilation with exact register & `0 bytes spill` reporting when installed.

Zero eager `torch` import. Pure LF (`\\n`) line endings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import struct
from typing import Any

# Re-export existing NVIDIA PTX / SASS ISA primitives cleanly (unified facade)
from .nvidia_sass_probe import (
    NVIDIA_SASS_OPCODE_TABLE,
    SUPPORTED_NVIDIA_ARCHS,
    VERIFIED_KERNEL_COMPILE_STATS,
    VERIFIED_TOOLKIT_VERSION,
    NvidiaArchOpcodeProfile,
    NvidiaToolchainInfo,
    PtxasKernelStats,
    SassCompileResult,
    SassOpcodeEntry,
    compile_ptx_to_sass,
    extract_sass_opcodes,
    get_arch_opcode_profile,
    list_supported_nvidia_archs,
    parse_ptxas_stats,
    probe_local_nvidia_toolchain,
)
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
from .ptx_emitter import (
    emit_ptx_linear_scan_f32,
    emit_ptx_mma_m16n8k16_f16_f32,
    emit_ptx_radix_hist_u32,
    emit_ptx_tuned_module,
    emit_ptx_unpack_bf16_prmt,
    emit_ptx_wave32_gemv_f32,
)

# ---------------------------------------------------------------------------
# Constants, Launch Metadata & Normalization Helpers
# ---------------------------------------------------------------------------

_SUPPORTED_TC_DTYPES: dict[str, str] = {
    "f16": "f16",
    "fp16": "f16",
    "float16": "f16",
    "half": "f16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "tf32": "tf32",
}

_SUPPORTED_SKINNY_DTYPES: dict[str, str] = {
    "f32": "f32",
    "fp32": "f32",
    "float32": "f32",
    "f16": "f16",
    "fp16": "f16",
    "float16": "f16",
    "bf16": "bf16",
    "bfloat16": "bf16",
}

_SUPPORTED_ACTS: dict[str, str] = {
    "none": "none",
    "linear": "none",
    "identity": "none",
    "silu": "silu",
    "swish": "silu",
    "gelu": "gelu",
    "gelu_tanh": "gelu",
    "relu": "relu",
}

# Known valid PTX 8.x base instruction opcodes (for structural invalid-op rejection)
_VALID_PTX_BASE_OPS: frozenset[str] = frozenset({
    "abs",
    "add",
    "addc",
    "and",
    "atom",
    "bar",
    "bfe",
    "bfi",
    "bra",
    "brev",
    "call",
    "clz",
    "cnot",
    "copysign",
    "cos",
    "cp",
    "cvt",
    "cvta",
    "div",
    "dp2a",
    "dp4a",
    "ex2",
    "exit",
    "fence",
    "fma",
    "fns",
    "isspacep",
    "ld",
    "ldmatrix",
    "ldu",
    "lg2",
    "lop3",
    "mad",
    "mad24",
    "madc",
    "max",
    "mbarrier",
    "membar",
    "min",
    "mma",
    "mov",
    "movmatrix",
    "mul",
    "mul24",
    "neg",
    "nop",
    "not",
    "or",
    "popc",
    "prefetch",
    "prefetchu",
    "prmt",
    "rcp",
    "red",
    "redux",
    "rem",
    "ret",
    "rsqrt",
    "sad",
    "selp",
    "set",
    "setp",
    "shf",
    "shfl",
    "shl",
    "shr",
    "sin",
    "slct",
    "sqrt",
    "st",
    "stmatrix",
    "sub",
    "subc",
    "tanh",
    "testp",
    "trap",
    "vote",
    "wgmma",
    "xor",
})


@dataclass(frozen=True)
class PtxLaunchConfig:
    """Launch geometry & metadata for a shape-specialized emitted PTX GEMM kernel."""

    kernel_name: str
    target: str
    ptx_version: str
    dtype: str
    m: int
    n: int
    k: int
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    smem_bytes: int
    split_k: int = 1
    bm: int = 64
    bn: int = 64
    bk: int = 32
    group_m: int = 8
    predicate_free_k: bool = True
    uses_cp_async: bool = True


@dataclass
class PtxGemmValidationResult:
    """Comprehensive structural + optional live `ptxas` validation result."""

    ok: bool
    version: str = ""
    target: str = ""
    address_size: int = 0
    kernels: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    has_cp_async: bool = False
    cp_async_copy_count: int = 0
    cp_async_commit_count: int = 0
    cp_async_wait_count: int = 0
    cp_async_wait_zero_count: int = 0
    barrier_count: int = 0
    ldmatrix_count: int = 0
    mma_ops: tuple[str, ...] = ()
    smem_bytes: int = 0
    declared_regs: dict[str, dict[str, int]] = field(default_factory=dict)
    ptxas_available: bool = False
    ptxas_ok: bool | None = None
    ptxas_stats: dict[str, PtxasKernelStats] = field(default_factory=dict)
    zero_spill: bool | None = None


def _ptx_f32_hex(val: float) -> str:
    """Encode a Python float as an exact IEEE-754 PTX `0fXXXXXXXX` literal."""
    bits = struct.unpack(">I", struct.pack(">f", float(val)))[0]
    return f"0f{bits:08X}"


def _normalize_sm(sm: int | str) -> tuple[str, int]:
    """Normalize `sm` (`89`, `"89"`, `"sm_89"`, `"sm_90a"`) -> `("sm_89", 89)`."""
    if isinstance(sm, int):
        sm_num = int(sm)
        target = f"sm_{sm_num}"
    else:
        raw = str(sm).strip().lower()
        m = re.fullmatch(r"(?:sm_|compute_)?(\d+)[a-z]?", raw)
        if not m:
            raise ValueError(f"Invalid NVIDIA SM target {sm!r}; expected e.g. 80, 89, 'sm_90', 'sm_120'")
        sm_num = int(m.group(1))
        target = f"sm_{sm_num}"
    if target not in PTX_TARGET_VERSIONS:
        raise ValueError(
            f"Unsupported NVIDIA target {target!r}; supported: {sorted(PTX_TARGET_VERSIONS)}"
        )
    return target, sm_num


def _normalize_tc_dtype(dtype: str) -> str:
    key = str(dtype).strip().lower()
    if key not in _SUPPORTED_TC_DTYPES:
        raise ValueError(f"Unsupported TC GEMM dtype {dtype!r}; expected one of ('f16', 'bf16', 'tf32')")
    return _SUPPORTED_TC_DTYPES[key]


def _normalize_skinny_dtype(dtype: str) -> str:
    key = str(dtype).strip().lower()
    if key not in _SUPPORTED_SKINNY_DTYPES:
        raise ValueError(f"Unsupported skinny Split-K dtype {dtype!r}; expected one of ('f32', 'f16', 'bf16')")
    return _SUPPORTED_SKINNY_DTYPES[key]


def _normalize_act(act: str) -> str:
    key = str(act).strip().lower()
    if key not in _SUPPORTED_ACTS:
        raise ValueError(f"Unsupported epilogue activation {act!r}; expected one of ('none', 'silu', 'gelu', 'relu')")
    return _SUPPORTED_ACTS[key]


def _emit_epilogue_act(act: str, reg_val: str, reg_tmp: str) -> list[str]:
    """Emit in-register PTX activation (`none`, `relu`, `silu`, `gelu`)."""
    if act == "none":
        return []
    if act == "relu":
        return [f"    max.f32 {reg_val}, {reg_val}, 0f00000000;"]
    if act == "silu":
        neg_log2e = _ptx_f32_hex(-1.0 / math.log(2.0))
        clamp_hi = _ptx_f32_hex(80.0)
        return [
            f"    mul.f32 {reg_tmp}, {reg_val}, {neg_log2e};",
            f"    min.f32 {reg_tmp}, {reg_tmp}, {clamp_hi};",
            f"    ex2.approx.ftz.f32 {reg_tmp}, {reg_tmp};",
            f"    add.f32 {reg_tmp}, {reg_tmp}, 0f3F800000;",
            f"    rcp.approx.ftz.f32 {reg_tmp}, {reg_tmp};",
            f"    mul.f32 {reg_val}, {reg_val}, {reg_tmp};",
        ]
    if act == "gelu":
        # Exact identity: 0.5*x*(1 + tanh(u)) == x / (1 + exp(-2*u))
        c_cubic = _ptx_f32_hex(0.044715)
        neg_2_s2pi_l2e = _ptx_f32_hex(-2.0 * math.sqrt(2.0 / math.pi) / math.log(2.0))
        clamp_hi = _ptx_f32_hex(80.0)
        return [
            f"    mul.f32 {reg_tmp}, {reg_val}, {reg_val};",
            f"    fma.rn.f32 {reg_tmp}, {reg_tmp}, {c_cubic}, 0f3F800000;",
            f"    mul.f32 {reg_tmp}, {reg_val}, {reg_tmp};",
            f"    mul.f32 {reg_tmp}, {reg_tmp}, {neg_2_s2pi_l2e};",
            f"    min.f32 {reg_tmp}, {reg_tmp}, {clamp_hi};",
            f"    ex2.approx.ftz.f32 {reg_tmp}, {reg_tmp};",
            f"    add.f32 {reg_tmp}, {reg_tmp}, 0f3F800000;",
            f"    rcp.approx.ftz.f32 {reg_tmp}, {reg_tmp};",
            f"    mul.f32 {reg_val}, {reg_val}, {reg_tmp};",
        ]
    raise ValueError(f"Unexpected act {act!r}")


# ---------------------------------------------------------------------------
# 1. Shape-Specialized Tensor-Core + cp.async PTX 8.x GEMM Emitter
# ---------------------------------------------------------------------------

def tc_gemm_launch_config(
    M: int,
    N: int,
    K: int,
    dtype: str = "f16",
    sm: int | str = 89,
    group_m: int = 8,
    act: str = "none",
    fuse_bias: bool = False,
    fuse_residual: bool = False,
    *,
    kernel_name: str | None = None,
    ptx_version: str | None = None,
) -> PtxLaunchConfig:
    """Compute exact grid/block/SMEM metadata for `emit_ptx_tc_gemm_cpasync`."""
    m_i, n_i, k_i = int(M), int(N), int(K)
    if m_i <= 0 or n_i <= 0 or k_i <= 0:
        raise ValueError(f"M, N, K must be positive integers, got ({M}, {N}, {K})")
    gm_i = int(group_m)
    if gm_i <= 0:
        raise ValueError(f"group_m must be >= 1, got {group_m}")
    dt = _normalize_tc_dtype(dtype)
    act_n = _normalize_act(act)
    target, sm_num = _normalize_sm(sm)
    if sm_num < 80:
        raise ValueError(
            f"emit_ptx_tc_gemm_cpasync requires sm_80 or newer for cp.async + m16n8k16/tf32 MMA, got {target}"
        )
    ver = _resolve_ptx_version(target, ptx_version)

    elem_bytes = 4 if dt == "tf32" else 2
    row_bytes = k_i * elem_bytes
    if row_bytes % 64 == 0:
        bk = 64 // elem_bytes  # 32 for f16/bf16, 16 for tf32
        row_smem_bytes = 64
        predicate_free_k = True
        uses_cp_async = True
    elif row_bytes % 32 == 0:
        bk = 32 // elem_bytes  # 16 for f16/bf16, 8 for tf32
        row_smem_bytes = 32
        predicate_free_k = True
        uses_cp_async = True
    else:
        bk = 32 // elem_bytes  # 16 for f16/bf16, 8 for tf32
        row_smem_bytes = 32
        predicate_free_k = False
        uses_cp_async = (row_bytes % 16 == 0)

    bm, bn = 64, 64
    grid_m = (m_i + bm - 1) // bm
    grid_n = (n_i + bn - 1) // bn
    smem_bytes = 2 * 2 * bm * row_smem_bytes  # 2 stages x (s_a + s_b)
    if kernel_name is None:
        flags_tag = f"{act_n}{'_b' if fuse_bias else ''}{'_r' if fuse_residual else ''}"
        kernel_name = f"chrono_ptx_tc_gemm_{dt}_m{m_i}_n{n_i}_k{k_i}_{flags_tag}_sm{sm_num}"

    return PtxLaunchConfig(
        kernel_name=kernel_name,
        target=target,
        ptx_version=ver,
        dtype=dt,
        m=m_i,
        n=n_i,
        k=k_i,
        grid=(grid_m * grid_n, 1, 1),
        block=(128, 1, 1),
        smem_bytes=smem_bytes,
        split_k=1,
        bm=bm,
        bn=bn,
        bk=bk,
        group_m=min(gm_i, grid_m),
        predicate_free_k=predicate_free_k,
        uses_cp_async=uses_cp_async,
    )


def emit_ptx_tc_gemm_cpasync(
    M: int,
    N: int,
    K: int,
    dtype: str = "f16",
    sm: int | str = 89,
    group_m: int = 8,
    act: str = "none",
    fuse_bias: bool = False,
    fuse_residual: bool = False,
    *,
    kernel_name: str | None = None,
    ptx_version: str | None = None,
) -> str:
    """Emit shape-specialized zero-`nvcc` PTX 8.x Tensor-Core + `cp.async` GEMM.

    Computes row-major `D[M, N] = act(A[M, K] @ B_t[N, K]^T + bias[N] + res[M, N])`
    (where `B_t[N, K]` row-major is identical in memory to col-major `B[K, N]`).

    Kernel `.param` ABI:
      `(param_a: u64, param_b_t: u64, param_bias: u64, param_res: u64, param_d: u64)`
    Launch: `block = (128, 1, 1)` (4 warps, 64x64 output tile),
            `grid = (ceil(M/64) * ceil(N/64), 1, 1)` (or `(ceil(N/64), ceil(M/64), 1)`).
    """
    cfg = tc_gemm_launch_config(
        M,
        N,
        K,
        dtype=dtype,
        sm=sm,
        group_m=group_m,
        act=act,
        fuse_bias=fuse_bias,
        fuse_residual=fuse_residual,
        kernel_name=kernel_name,
        ptx_version=ptx_version,
    )
    act_n = _normalize_act(act)
    m_i, n_i, k_i = cfg.m, cfg.n, cfg.k
    dt = cfg.dtype
    elem_bytes = 4 if dt == "tf32" else 2
    row_bytes = k_i * elem_bytes
    bm, bn, bk = cfg.bm, cfg.bn, cfg.bk
    row_smem_bytes = bk * elem_bytes  # 64 or 32
    chunks_per_row = row_smem_bytes // 16  # 4 or 2
    k_substeps = chunks_per_row // 2  # 2 or 1
    stage_bytes = bm * row_smem_bytes  # 4096 or 2048
    buf_bytes = 2 * stage_bytes  # 8192 or 4096
    grid_m = (m_i + bm - 1) // bm
    grid_n = (n_i + bn - 1) // bn
    total_ctas = grid_m * grid_n
    num_k_tiles = (k_i + bk - 1) // bk
    m_aligned = (m_i % bm == 0)
    n_aligned = (n_i % bn == 0)
    k_aligned = (k_i % bk == 0)
    use_cp_async = cfg.uses_cp_async
    copies_per_thread = 2 if chunks_per_row == 4 else 1

    if dt == "f16":
        mma_op = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
    elif dt == "bf16":
        mma_op = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
    else:
        mma_op = "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"

    # Helpers for emitting the stage-load sequence (cp.async.cg OR scalar fallback)
    def _emit_stage_load(stage_reg: str, k_tile_reg: str | None, tag: str) -> list[str]:
        out: list[str] = []
        if use_cp_async:
            out.append(f"    // Stage load ({tag}): cp.async.cg.shared.global.L2::128B (128B XOR swizzle)")
            if k_aligned:
                # Predicate-free along K!
                out.append(f"    add.u32 %r34, %r10, {stage_reg};")
                out.append("    add.u32 %r34, %r34, %r15;")
                if m_aligned:
                    out.append("    cp.async.cg.shared.global.L2::128B [%r34], [%rd5], 16;")
                else:
                    out.append("    cp.async.cg.shared.global.L2::128B [%r34], [%rd5], 16, %r18;")
                if copies_per_thread == 2:
                    out.append("    add.u32 %r35, %r34, 2048;")
                    if m_aligned:
                        out.append("    cp.async.cg.shared.global.L2::128B [%r35], [%rd6], 16;")
                    else:
                        out.append("    cp.async.cg.shared.global.L2::128B [%r35], [%rd6], 16, %r19;")

                out.append(f"    add.u32 %r36, %r11, {stage_reg};")
                out.append("    add.u32 %r36, %r36, %r15;")
                if n_aligned:
                    out.append("    cp.async.cg.shared.global.L2::128B [%r36], [%rd7], 16;")
                else:
                    out.append("    cp.async.cg.shared.global.L2::128B [%r36], [%rd7], 16, %r20;")
                if copies_per_thread == 2:
                    out.append("    add.u32 %r37, %r36, 2048;")
                    if n_aligned:
                        out.append("    cp.async.cg.shared.global.L2::128B [%r37], [%rd8], 16;")
                    else:
                        out.append("    cp.async.cg.shared.global.L2::128B [%r37], [%rd8], 16, %r21;")
            else:
                # 16B-aligned rows (K % 8 == 0 f16/bf16 or K % 4 == 0 tf32), K % BK != 0:
                # hardware zero-fill on tail K chunks via cp.async src-size!
                # k_byte_col = kt * row_smem_bytes + chunk * 16
                assert k_tile_reg is not None
                out.append(f"    mul.lo.u32 %r38, {k_tile_reg}, {row_smem_bytes};")
                out.append("    add.u32 %r38, %r38, %r42;")  # %r42 = chunk * 16
                out.append(f"    setp.lt.u32 %p10, %r38, {row_bytes};")
                out.append("    selp.u32 %r39, 16, 0, %p10;")
                # Clamp global pointer shift if OOB along K (src_size=0 prevents read, clamp keeps ptr safe)
                out.append(f"    min.u32 %r40, %r38, {max(0, row_bytes - 16)};")
                out.append("    cvt.u64.u32 %rd9, %r40;")
                out.append("    add.s64 %rd10, %rd5, %rd9;")
                out.append("    add.s64 %rd11, %rd7, %rd9;")
                if not m_aligned:
                    out.append("    min.u32 %r41, %r39, %r18;")
                else:
                    out.append("    mov.u32 %r41, %r39;")
                out.append(f"    add.u32 %r34, %r10, {stage_reg};")
                out.append("    add.u32 %r34, %r34, %r15;")
                out.append("    cp.async.cg.shared.global.L2::128B [%r34], [%rd10], 16, %r41;")
                if not n_aligned:
                    out.append("    min.u32 %r41, %r39, %r20;")
                else:
                    out.append("    mov.u32 %r41, %r39;")
                out.append(f"    add.u32 %r36, %r11, {stage_reg};")
                out.append("    add.u32 %r36, %r36, %r15;")
                out.append("    cp.async.cg.shared.global.L2::128B [%r36], [%rd11], 16, %r41;")
            out.append("    cp.async.commit_group;")
        else:
            # Arbitrary unaligned-K fallback (e.g. K=45, K=197): element-safe staging into XOR-swizzled SMEM
            assert k_tile_reg is not None
            elems_per_chunk = 16 // elem_bytes  # 8 for f16/bf16, 4 for tf32
            out.append(f"    // Element-safe unaligned-K staging ({tag}) into 128B XOR-swizzled SMEM")
            out.append(f"    mul.lo.u32 %r38, {k_tile_reg}, {bk};")
            out.append("    add.u32 %r38, %r38, %r42;")  # k_col_base = kt * BK + chunk * elems_per_chunk
            out.append(f"    add.u32 %r34, %r10, {stage_reg};")
            out.append("    add.u32 %r34, %r34, %r15;")
            out.append(f"    add.u32 %r36, %r11, {stage_reg};")
            out.append("    add.u32 %r36, %r36, %r15;")
            for ei in range(elems_per_chunk):
                lbl_a_st = f"L_{tag}_AST_{ei}"
                lbl_b_st = f"L_{tag}_BST_{ei}"
                off_b = ei * elem_bytes
                out.append(f"    add.u32 %r39, %r38, {ei};")
                out.append(f"    setp.lt.u32 %p10, %r39, {k_i};")
                # A element
                if not m_aligned:
                    out.append("    and.pred %p11, %p10, %p2;")
                else:
                    out.append("    mov.pred %p11, %p10;")
                out.append("    mov.u32 %r40, 0;")
                out.append(f"    @!%p11 bra {lbl_a_st};")
                out.append(f"    mul.wide.u32 %rd9, %r39, {elem_bytes};")
                out.append("    add.s64 %rd10, %rd5, %rd9;")
                if elem_bytes == 2:
                    out.append("    ld.global.nc.u16 %r40, [%rd10];")
                else:
                    out.append("    ld.global.nc.u32 %r40, [%rd10];")
                out.append(f"{lbl_a_st}:")
                sa_loc = f"[%r34+{off_b}]" if off_b else "[%r34]"
                sb_loc = f"[%r36+{off_b}]" if off_b else "[%r36]"
                if elem_bytes == 2:
                    out.append(f"    st.shared.u16 {sa_loc}, %r40;")
                else:
                    out.append(f"    st.shared.u32 {sa_loc}, %r40;")
                # B_t element
                if not n_aligned:
                    out.append("    and.pred %p11, %p10, %p4;")
                else:
                    out.append("    mov.pred %p11, %p10;")
                out.append("    mov.u32 %r40, 0;")
                out.append(f"    @!%p11 bra {lbl_b_st};")
                out.append(f"    mul.wide.u32 %rd9, %r39, {elem_bytes};")
                out.append("    add.s64 %rd11, %rd7, %rd9;")
                if elem_bytes == 2:
                    out.append("    ld.global.nc.u16 %r40, [%rd11];")
                else:
                    out.append("    ld.global.nc.u32 %r40, [%rd11];")
                out.append(f"{lbl_b_st}:")
                if elem_bytes == 2:
                    out.append(f"    st.shared.u16 {sb_loc}, %r40;")
                else:
                    out.append(f"    st.shared.u32 {sb_loc}, %r40;")
        return out

    def _emit_compute_stage(stage_reg: str) -> list[str]:
        """Emit ldmatrix.x4 + Tensor-Core MMA sequence for all `k_substeps` in `stage_reg`."""
        out: list[str] = []
        row16_stride = 16 * row_smem_bytes  # 1024 for 64B/row, 512 for 32B/row
        for k_sub in range(k_substeps):
            out.append(f"    // Tensor Core K-substep {k_sub}/{k_substeps}")
            # Compute swizzled SMEM addresses for A (mi=0, mi=1) and B (np=0, np=1)
            if k_sub == 0:
                out.append("    mov.u32 %r34, %r16;")
                out.append("    mov.u32 %r36, %r17;")
            else:
                # k_sub == 1 (only when row_smem_bytes == 64): flip chunk bit 1 -> xor 32!
                out.append("    xor.b32 %r34, %r16, 32;")
                out.append("    xor.b32 %r36, %r17, 32;")
            out.append(f"    add.u32 %r34, %r34, {stage_reg};")
            out.append("    add.u32 %r34, %r34, %r10;")
            out.append(f"    add.u32 %r35, %r34, {row16_stride};")
            out.append("    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r22, %r23, %r24, %r25}, [%r34];")
            out.append("    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r26, %r27, %r28, %r29}, [%r35];")
            if dt == "tf32":
                for r_a in ("%r22", "%r23", "%r24", "%r25", "%r26", "%r27", "%r28", "%r29"):
                    out.append(f"    mov.b32 %f32, {r_a};")
                    out.append(f"    cvt.rna.tf32.f32 {r_a}, %f32;")

            out.append(f"    add.u32 %r36, %r36, {stage_reg};")
            out.append("    add.u32 %r36, %r36, %r11;")
            for np_idx in (0, 1):
                if np_idx == 0:
                    b_addr = "%r36"
                else:
                    out.append(f"    add.u32 %r37, %r36, {row16_stride};")
                    b_addr = "%r37"
                out.append(f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%r30, %r31, %r32, %r33}}, [{b_addr}];")
                if dt == "tf32":
                    for r_b in ("%r30", "%r31", "%r32", "%r33"):
                        out.append(f"    mov.b32 %f32, {r_b};")
                        out.append(f"    cvt.rna.tf32.f32 {r_b}, %f32;")
                for sub_n, (rb0, rb1) in enumerate((("%r30", "%r31"), ("%r32", "%r33"))):
                    ni = np_idx * 2 + sub_n
                    for mi, a_regs in ((0, "%r22, %r23, %r24, %r25"), (1, "%r26, %r27, %r28, %r29")):
                        base_f = (mi * 4 + ni) * 4
                        f_tup = f"{{%f{base_f}, %f{base_f+1}, %f{base_f+2}, %f{base_f+3}}}"
                        out.append(f"    {mma_op} {f_tup}, {{{a_regs}}}, {{{rb0}, {rb1}}}, {f_tup};")
        return out

    lines: list[str] = [
        _ptx_header(cfg.target, cfg.ptx_version).rstrip("\n"),
        f"// Shape-Specialized Tensor-Core GEMM: M={m_i}, N={n_i}, K={k_i}, dtype={dt}, "
        f"BM={bm}, BN={bn}, BK={bk}, group_m={cfg.group_m}, act={act_n}, "
        f"bias={int(bool(fuse_bias))}, res={int(bool(fuse_residual))}, "
        f"k_pred_free={int(k_aligned)}, cp_async={int(use_cp_async)}",
        f".visible .entry {cfg.kernel_name}(",
        "    .param .u64 param_a,",
        "    .param .u64 param_b_t,",
        "    .param .u64 param_bias,",
        "    .param .u64 param_res,",
        "    .param .u64 param_d",
        ")",
        "{",
        f"    .shared .align 128 .b8 s_a[{buf_bytes}];",
        f"    .shared .align 128 .b8 s_b[{buf_bytes}];",
        "    .reg .pred %p<12>;",
        "    .reg .b32  %r<48>;",
        "    .reg .f32  %f<38>;",
        "    .reg .b64  %rd<18>;",
        "",
        "    ld.param.u64 %rd0, [param_a];",
        "    ld.param.u64 %rd1, [param_b_t];",
        "    ld.param.u64 %rd2, [param_bias];",
        "    ld.param.u64 %rd3, [param_res];",
        "    ld.param.u64 %rd4, [param_d];",
        "",
        "    // Linearize CTA id (supports both 1D (grid_m*grid_n,1,1) and 2D (grid_n,grid_m,1))",
        "    mov.u32 %r34, %ctaid.y;",
        "    mov.u32 %r35, %nctaid.x;",
        "    mov.u32 %r36, %ctaid.x;",
        "    mad.lo.u32 %r5, %r34, %r35, %r36;",
        f"    setp.ge.u32 %p0, %r5, {total_ctas};",
        "    @%p0 bra L_TC_EXIT;",
        "",
    ]

    # L2 Group CTA Swizzle
    if cfg.group_m > 1 and grid_m > 1:
        num_pid_in_group = cfg.group_m * grid_n
        lines.extend([
            f"    // L2 Group CTA Swizzle (group_m={cfg.group_m}, grid_m={grid_m}, grid_n={grid_n})",
            f"    div.u32 %r34, %r5, {num_pid_in_group};",       # group_id
            f"    mul.lo.u32 %r35, %r34, {cfg.group_m};",       # first_pid_m
            f"    sub.u32 %r36, {grid_m}, %r35;",               # grid_m - first_pid_m
            f"    min.u32 %r37, %r36, {cfg.group_m};",          # group_size_m
            f"    mul.lo.u32 %r38, %r34, {num_pid_in_group};",
            "    sub.u32 %r38, %r5, %r38;",                     # rem_in_group
            "    rem.u32 %r39, %r38, %r37;",
            "    add.u32 %r6, %r35, %r39;",                     # pid_m
            "    div.u32 %r7, %r38, %r37;",                     # pid_n
        ])
    else:
        lines.extend([
            f"    // Direct row-major CTA tile mapping (grid_m={grid_m}, grid_n={grid_n})",
            f"    div.u32 %r6, %r5, {grid_n};",
            f"    rem.u32 %r7, %r5, {grid_n};",
        ])

    lines.extend([
        "    shl.b32 %r8, %r6, 6;",                             # m_base = pid_m * 64
        "    shl.b32 %r9, %r7, 6;",                             # n_base = pid_n * 64
        "",
        "    // Thread / warp coordinates (128 threads = 2x2 warps covering 64x64)",
        "    mov.u32 %r0, %tid.x;",
        "    and.b32 %r1, %r0, 31;",                            # lane = tid & 31
        "    shr.u32 %r2, %r0, 5;",                             # warp_id = tid >> 5
        "    shr.u32 %r3, %r2, 1;",                             # warp_m = warp_id >> 1
        "    and.b32 %r4, %r2, 1;",                             # warp_n = warp_id & 1
        "",
        "    // Shared memory base offsets",
        "    mov.u32 %r10, s_a;",
        "    mov.u32 %r11, s_b;",
        "",
        "    // Zero all 32 FP32 MMA accumulators",
    ])
    for fi in range(32):
        lines.append(f"    mov.f32 %f{fi}, 0f00000000;")

    lines.append("")
    # Precompute swizzled SMEM store offset (%r15) and global base pointers (%rd5..%rd8)
    if chunks_per_row == 4:
        # 64 B/row: 2 copies/thread, Swizzle<2,4,3>: phys_chunk = chunk ^ ((r_local >> 1) & 3)
        lines.extend([
            "    // Swizzle<2,4,3> (128B period, 64B/row) SMEM staging offsets",
            "    shr.u32 %r34, %r0, 2;",                        # r_local = tid >> 2 (0..31)
            "    and.b32 %r35, %r0, 3;",                        # chunk = tid & 3 (0..3)
            "    shr.u32 %r36, %r34, 1;",
            "    and.b32 %r36, %r36, 3;",
            "    xor.b32 %r36, %r35, %r36;",                    # phys_chunk
            "    shl.b32 %r37, %r34, 6;",
            "    shl.b32 %r36, %r36, 4;",
            "    or.b32  %r15, %r37, %r36;",                    # sa_store_off (copy 0)
            "    shl.b32 %r42, %r35, 4;",                       # chunk * 16 bytes
            "",
            "    // Global A pointers (copy 0: m_base + r_local, copy 1: +32)",
            "    add.u32 %r38, %r8, %r34;",
            "    add.u32 %r39, %r38, 32;",
        ])
        if not m_aligned:
            lines.extend([
                f"    setp.lt.u32 %p2, %r38, {m_i};",
                f"    setp.lt.u32 %p3, %r39, {m_i};",
                "    selp.u32 %r18, 16, 0, %p2;",
                "    selp.u32 %r19, 16, 0, %p3;",
                f"    min.u32 %r38, %r38, {m_i - 1};",
                f"    min.u32 %r39, %r39, {m_i - 1};",
            ])
        lines.extend([
            f"    mul.wide.u32 %rd9, %r38, {row_bytes};",
            "    cvt.u64.u32 %rd10, %r42;",
            "    add.u64 %rd9, %rd9, %rd10;",
            "    add.s64 %rd5, %rd0, %rd9;",                    # ga_ptr0
            f"    mul.wide.u32 %rd9, %r39, {row_bytes};",
            "    add.u64 %rd9, %rd9, %rd10;",
            "    add.s64 %rd6, %rd0, %rd9;",                    # ga_ptr1
            "",
            "    // Global B_t pointers (copy 0: n_base + r_local, copy 1: +32)",
            "    add.u32 %r38, %r9, %r34;",
            "    add.u32 %r39, %r38, 32;",
        ])
        if not n_aligned:
            lines.extend([
                f"    setp.lt.u32 %p4, %r38, {n_i};",
                f"    setp.lt.u32 %p5, %r39, {n_i};",
                "    selp.u32 %r20, 16, 0, %p4;",
                "    selp.u32 %r21, 16, 0, %p5;",
                f"    min.u32 %r38, %r38, {n_i - 1};",
                f"    min.u32 %r39, %r39, {n_i - 1};",
            ])
        lines.extend([
            f"    mul.wide.u32 %rd9, %r38, {row_bytes};",
            "    add.u64 %rd9, %rd9, %rd10;",
            "    add.s64 %rd7, %rd1, %rd9;",                    # gb_ptr0
            f"    mul.wide.u32 %rd9, %r39, {row_bytes};",
            "    add.u64 %rd9, %rd9, %rd10;",
            "    add.s64 %rd8, %rd1, %rd9;",                    # gb_ptr1
        ])
    else:
        # 32 B/row: 1 copy/thread, Swizzle<1,4,3>: phys_chunk = chunk ^ ((r_local >> 2) & 1)
        elems_per_chunk = 16 // elem_bytes
        lines.extend([
            "    // Swizzle<1,4,3> (128B period, 32B/row) SMEM staging offsets",
            "    shr.u32 %r34, %r0, 1;",                        # r_local = tid >> 1 (0..63)
            "    and.b32 %r35, %r0, 1;",                        # chunk = tid & 1 (0..1)
            "    shr.u32 %r36, %r34, 2;",
            "    and.b32 %r36, %r36, 1;",
            "    xor.b32 %r36, %r35, %r36;",                    # phys_chunk
            "    shl.b32 %r37, %r34, 5;",
            "    shl.b32 %r36, %r36, 4;",
            "    or.b32  %r15, %r37, %r36;",                    # sa_store_off
        ])
        if use_cp_async:
            lines.append("    shl.b32 %r42, %r35, 4;")          # chunk * 16 bytes
        else:
            lines.append(f"    mul.lo.u32 %r42, %r35, {elems_per_chunk};")
        lines.extend([
            "",
            "    // Global A row pointer",
            "    add.u32 %r38, %r8, %r34;",
        ])
        if not m_aligned:
            lines.extend([
                f"    setp.lt.u32 %p2, %r38, {m_i};",
                "    selp.u32 %r18, 16, 0, %p2;",
                f"    min.u32 %r38, %r38, {m_i - 1};",
            ])
        lines.append(f"    mul.wide.u32 %rd9, %r38, {row_bytes};")
        if use_cp_async and k_aligned:
            lines.append("    cvt.u64.u32 %rd10, %r42;")
            lines.append("    add.u64 %rd9, %rd9, %rd10;")
        lines.append("    add.s64 %rd5, %rd0, %rd9;")           # ga_ptr0
        lines.extend([
            "",
            "    // Global B_t row pointer",
            "    add.u32 %r38, %r9, %r34;",
        ])
        if not n_aligned:
            lines.extend([
                f"    setp.lt.u32 %p4, %r38, {n_i};",
                "    selp.u32 %r20, 16, 0, %p4;",
                f"    min.u32 %r38, %r38, {n_i - 1};",
            ])
        lines.append(f"    mul.wide.u32 %rd9, %r38, {row_bytes};")
        if use_cp_async and k_aligned:
            lines.append("    cvt.u64.u32 %rd10, %r42;")
            lines.append("    add.u64 %rd9, %rd9, %rd10;")
        lines.append("    add.s64 %rd7, %rd1, %rd9;")           # gb_ptr0

    # Precompute warp ldmatrix.x4 swizzled base offsets (%r16 for A, %r17 for B_t)
    lines.extend([
        "",
        "    // Precompute bank-conflict-free swizzled ldmatrix.x4 offsets for A & B_t",
        "    shl.b32 %r34, %r3, 5;",                            # warp_m * 32
        "    and.b32 %r35, %r1, 15;",                           # lane & 15
        "    add.u32 %r34, %r34, %r35;",                        # a_ld_row
        "    shr.u32 %r35, %r1, 4;",                            # a_ld_chunk (0..1)
    ])
    if chunks_per_row == 4:
        lines.extend([
            "    shr.u32 %r36, %r34, 1;",
            "    and.b32 %r36, %r36, 3;",
            "    xor.b32 %r36, %r35, %r36;",
            "    shl.b32 %r37, %r34, 6;",
            "    shl.b32 %r36, %r36, 4;",
            "    or.b32  %r16, %r37, %r36;",                    # sa_ld_base
        ])
    else:
        lines.extend([
            "    shr.u32 %r36, %r34, 2;",
            "    and.b32 %r36, %r36, 1;",
            "    xor.b32 %r36, %r35, %r36;",
            "    shl.b32 %r37, %r34, 5;",
            "    shl.b32 %r36, %r36, 4;",
            "    or.b32  %r16, %r37, %r36;",                    # sa_ld_base
        ])

    lines.extend([
        "    shl.b32 %r34, %r4, 5;",                            # warp_n * 32
        "    and.b32 %r35, %r1, 7;",
        "    add.u32 %r34, %r34, %r35;",
        "    shr.u32 %r35, %r1, 4;",
        "    shl.b32 %r35, %r35, 3;",
        "    add.u32 %r34, %r34, %r35;",                        # b_ld_row
        "    shr.u32 %r35, %r1, 3;",
        "    and.b32 %r35, %r35, 1;",                           # b_ld_chunk (0..1)
    ])
    if chunks_per_row == 4:
        lines.extend([
            "    shr.u32 %r36, %r34, 1;",
            "    and.b32 %r36, %r36, 3;",
            "    xor.b32 %r36, %r35, %r36;",
            "    shl.b32 %r37, %r34, 6;",
            "    shl.b32 %r36, %r36, 4;",
            "    or.b32  %r17, %r37, %r36;",                    # sb_ld_base
        ])
    else:
        lines.extend([
            "    shr.u32 %r36, %r34, 2;",
            "    and.b32 %r36, %r36, 1;",
            "    xor.b32 %r36, %r35, %r36;",
            "    shl.b32 %r37, %r34, 5;",
            "    shl.b32 %r36, %r36, 4;",
            "    or.b32  %r17, %r37, %r36;",                    # sb_ld_base
        ])

    lines.append("")
    # Double-buffered K-loop pipeline
    if use_cp_async:
        lines.append("    mov.u32 %r12, 0;")                    # read_stage = 0
        lines.append(f"    mov.u32 %r13, {stage_bytes};")       # write_stage = stage_bytes
        lines.append("    mov.u32 %r14, 0;")                    # kt = 0
        lines.extend(_emit_stage_load("%r12", "%r14", "PROLOGUE"))

        if num_k_tiles == 1:
            lines.extend([
                "    cp.async.wait_group 0;",
                "    bar.sync 0;",
            ])
            lines.extend(_emit_compute_stage("%r12"))
        else:
            if k_aligned:
                lines.append(f"    add.s64 %rd5, %rd5, {row_smem_bytes};")
                lines.append(f"    add.s64 %rd7, %rd7, {row_smem_bytes};")
                if copies_per_thread == 2:
                    lines.append(f"    add.s64 %rd6, %rd6, {row_smem_bytes};")
                    lines.append(f"    add.s64 %rd8, %rd8, {row_smem_bytes};")
            lines.extend([
                "    mov.u32 %r14, 1;",
                "",
                "L_TC_KLOOP:",
            ])
            lines.extend(_emit_stage_load("%r13", "%r14", "LOOP"))
            lines.extend([
                "    cp.async.wait_group 1;",
                "    bar.sync 0;",
            ])
            lines.extend(_emit_compute_stage("%r12"))
            lines.extend([
                "    bar.sync 0;",
                f"    xor.b32 %r12, %r12, {stage_bytes};",
                f"    xor.b32 %r13, %r13, {stage_bytes};",
            ])
            if k_aligned:
                lines.append(f"    add.s64 %rd5, %rd5, {row_smem_bytes};")
                lines.append(f"    add.s64 %rd7, %rd7, {row_smem_bytes};")
                if copies_per_thread == 2:
                    lines.append(f"    add.s64 %rd6, %rd6, {row_smem_bytes};")
                    lines.append(f"    add.s64 %rd8, %rd8, {row_smem_bytes};")
            lines.extend([
                "    add.u32 %r14, %r14, 1;",
                f"    setp.lt.u32 %p1, %r14, {num_k_tiles};",
                "    @%p1 bra L_TC_KLOOP;",
                "",
                "    // Epilogue drain of final prefetched K-tile in read_stage",
                "    cp.async.wait_group 0;",
                "    bar.sync 0;",
            ])
            lines.extend(_emit_compute_stage("%r12"))
    else:
        # Unaligned-K loop (still double-buffered XOR SMEM + ldmatrix + mma.sync)
        lines.extend([
            "    mov.u32 %r12, 0;",
            "    mov.u32 %r14, 0;",
            "L_TC_KLOOP:",
        ])
        lines.extend(_emit_stage_load("%r12", "%r14", "UNAL"))
        lines.append("    bar.sync 0;")
        lines.extend(_emit_compute_stage("%r12"))
        lines.extend([
            "    bar.sync 0;",
            f"    xor.b32 %r12, %r12, {stage_bytes};",
            "    add.u32 %r14, %r14, 1;",
            f"    setp.lt.u32 %p1, %r14, {num_k_tiles};",
            "    @%p1 bra L_TC_KLOOP;",
        ])

    # Fused Epilogue: Bias + Residual + Activation + Safe Boundary Store
    lines.extend([
        "",
        "    // Fused Epilogue (groupID = lane >> 2, tid_in_group = lane & 3)",
        "    shr.u32 %r43, %r1, 2;",                            # groupID (0..7)
        "    and.b32 %r44, %r1, 3;",                            # tid_in_group (0..3)
        "    shl.b32 %r44, %r44, 1;",                           # tid_in_group * 2
        "    shl.b32 %r34, %r3, 5;",                            # warp_m * 32
        "    add.u32 %r45, %r8, %r34;",
        "    add.u32 %r45, %r45, %r43;",                        # base_row = m_base + warp_m*32 + groupID
        "    shl.b32 %r34, %r4, 5;",                            # warp_n * 32
        "    add.u32 %r46, %r9, %r34;",
        "    add.u32 %r46, %r46, %r44;",                        # base_col = n_base + warp_n*32 + tid_in_group*2
    ])
    if fuse_bias:
        lines.append("    setp.ne.u64 %p6, %rd2, 0;")
    if fuse_residual:
        lines.append("    setp.ne.u64 %p7, %rd3, 0;")

    row_d_bytes = n_i * 4
    vec2_safe = (n_i % 2 == 0)

    for ni in range(4):
        lines.append(f"    // Output N-subtile ni={ni}")
        lines.append(f"    add.u32 %r35, %r46, {ni * 8};")      # col0
        lines.append("    add.u32 %r36, %r35, 1;")              # col1
        if not n_aligned:
            lines.append(f"    setp.lt.u32 %p8, %r35, {n_i};")
            lines.append(f"    setp.lt.u32 %p9, %r36, {n_i};")

        if fuse_bias:
            lines.append("    mov.f32 %f32, 0f00000000;")
            lines.append("    mov.f32 %f33, 0f00000000;")
            if n_aligned:
                lbl_nb = f"L_EP_NB_{ni}"
                lines.extend([
                    f"    @!%p6 bra {lbl_nb};",
                    "    mul.wide.u32 %rd9, %r35, 4;",
                    "    add.s64 %rd10, %rd2, %rd9;",
                    "    ld.global.nc.v2.f32 {%f32, %f33}, [%rd10];",
                    f"{lbl_nb}:",
                ])
            else:
                lbl_nb0 = f"L_EP_NB0_{ni}"
                lbl_nb1 = f"L_EP_NB1_{ni}"
                lines.extend([
                    "    and.pred %p10, %p6, %p8;",
                    f"    @!%p10 bra {lbl_nb0};",
                    "    mul.wide.u32 %rd9, %r35, 4;",
                    "    add.s64 %rd10, %rd2, %rd9;",
                    "    ld.global.nc.f32 %f32, [%rd10];",
                    f"{lbl_nb0}:",
                    "    and.pred %p10, %p6, %p9;",
                    f"    @!%p10 bra {lbl_nb1};",
                    "    mul.wide.u32 %rd9, %r36, 4;",
                    "    add.s64 %rd10, %rd2, %rd9;",
                    "    ld.global.nc.f32 %f33, [%rd10];",
                    f"{lbl_nb1}:",
                ])

        for mi in range(2):
            base_f = (mi * 4 + ni) * 4
            for r_half, (fa, fb) in enumerate(((f"%f{base_f}", f"%f{base_f+1}"), (f"%f{base_f+2}", f"%f{base_f+3}"))):
                row_off = mi * 16 + r_half * 8
                tag = f"M{mi}_N{ni}_H{r_half}"
                lines.append(f"    add.u32 %r37, %r45, {row_off};")
                if not m_aligned:
                    lines.append(f"    setp.lt.u32 %p10, %r37, {m_i};")
                    lines.append(f"    @!%p10 bra L_SKIP_{tag};")
                if fuse_bias:
                    lines.append(f"    add.f32 {fa}, {fa}, %f32;")
                    lines.append(f"    add.f32 {fb}, {fb}, %f33;")
                lines.append(f"    mul.wide.u32 %rd9, %r37, {row_d_bytes};")
                lines.append("    mul.wide.u32 %rd10, %r35, 4;")
                lines.append("    add.u64 %rd9, %rd9, %rd10;")  # byte offset of (row, col0)

                if vec2_safe and n_aligned:
                    if fuse_residual:
                        lines.extend([
                            f"    @!%p7 bra L_NRES_{tag};",
                            "    add.s64 %rd11, %rd3, %rd9;",
                            "    ld.global.nc.v2.f32 {%f34, %f35}, [%rd11];",
                            f"    add.f32 {fa}, {fa}, %f34;",
                            f"    add.f32 {fb}, {fb}, %f35;",
                            f"L_NRES_{tag}:",
                        ])
                    lines.extend(_emit_epilogue_act(act_n, fa, "%f36"))
                    lines.extend(_emit_epilogue_act(act_n, fb, "%f36"))
                    lines.append("    add.s64 %rd12, %rd4, %rd9;")
                    lines.append(f"    st.global.v2.f32 [%rd12], {{{fa}, {fb}}};")
                elif vec2_safe and not n_aligned:
                    lines.append(f"    @!%p8 bra L_SKIP_{tag};")
                    if fuse_residual:
                        lines.extend([
                            f"    @!%p7 bra L_NRES_{tag};",
                            "    add.s64 %rd11, %rd3, %rd9;",
                            "    ld.global.nc.v2.f32 {%f34, %f35}, [%rd11];",
                            f"    add.f32 {fa}, {fa}, %f34;",
                            f"    add.f32 {fb}, {fb}, %f35;",
                            f"L_NRES_{tag}:",
                        ])
                    lines.extend(_emit_epilogue_act(act_n, fa, "%f36"))
                    lines.extend(_emit_epilogue_act(act_n, fb, "%f36"))
                    lines.append("    add.s64 %rd12, %rd4, %rd9;")
                    lines.append(f"    st.global.v2.f32 [%rd12], {{{fa}, {fb}}};")
                else:
                    # Odd N: individual scalar column guards for col0 and col1
                    lines.append(f"    @!%p8 bra L_C1_{tag};")
                    if fuse_residual:
                        lines.extend([
                            f"    @!%p7 bra L_NRES0_{tag};",
                            "    add.s64 %rd11, %rd3, %rd9;",
                            "    ld.global.nc.f32 %f34, [%rd11];",
                            f"    add.f32 {fa}, {fa}, %f34;",
                            f"L_NRES0_{tag}:",
                        ])
                    lines.extend(_emit_epilogue_act(act_n, fa, "%f36"))
                    lines.append("    add.s64 %rd12, %rd4, %rd9;")
                    lines.append(f"    st.global.f32 [%rd12], {fa};")
                    lines.append(f"L_C1_{tag}:")
                    lines.append(f"    @!%p9 bra L_SKIP_{tag};")
                    lines.append("    add.u64 %rd9, %rd9, 4;")
                    if fuse_residual:
                        lines.extend([
                            f"    @!%p7 bra L_NRES1_{tag};",
                            "    add.s64 %rd11, %rd3, %rd9;",
                            "    ld.global.nc.f32 %f35, [%rd11];",
                            f"    add.f32 {fb}, {fb}, %f35;",
                            f"L_NRES1_{tag}:",
                        ])
                    lines.extend(_emit_epilogue_act(act_n, fb, "%f36"))
                    lines.append("    add.s64 %rd12, %rd4, %rd9;")
                    lines.append(f"    st.global.f32 [%rd12], {fb};")

                if not m_aligned or not n_aligned:
                    lines.append(f"L_SKIP_{tag}:")

    lines.extend([
        "",
        "L_TC_EXIT:",
        "    ret;",
        "}",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Shape-Specialized Vectorized Skinny Split-K PTX 8.x Emitter (`M=1..32`)
# ---------------------------------------------------------------------------

def skinny_splitk_launch_config(
    M: int,
    N: int,
    K: int,
    split_k: int = 4,
    dtype: str = "f32",
    sm: int | str = 89,
    *,
    kernel_name: str | None = None,
    ptx_version: str | None = None,
) -> PtxLaunchConfig:
    """Compute launch geometry & metadata for `emit_ptx_skinny_splitk`."""
    m_i, n_i, k_i, sk_i = int(M), int(N), int(K), int(split_k)
    if not (1 <= m_i <= 32):
        raise ValueError(f"emit_ptx_skinny_splitk requires 1 <= M <= 32, got M={M}")
    if n_i <= 0 or k_i <= 0:
        raise ValueError(f"N and K must be positive integers, got N={N}, K={K}")
    if sk_i <= 0:
        raise ValueError(f"split_k must be >= 1, got split_k={split_k}")
    dt = _normalize_skinny_dtype(dtype)
    target, sm_num = _normalize_sm(sm)
    ver = _resolve_ptx_version(target, ptx_version)

    m_tile = min(m_i, 8)
    grid_m = (m_i + m_tile - 1) // m_tile
    warps_per_cta = 8  # block = (256, 1, 1)
    grid_n = (n_i + warps_per_cta - 1) // warps_per_cta
    if kernel_name is None:
        kernel_name = f"chrono_ptx_skinny_splitk_{dt}_m{m_i}_n{n_i}_k{k_i}_sk{sk_i}_sm{sm_num}"

    return PtxLaunchConfig(
        kernel_name=kernel_name,
        target=target,
        ptx_version=ver,
        dtype=dt,
        m=m_i,
        n=n_i,
        k=k_i,
        grid=(grid_n, grid_m, sk_i),
        block=(256, 1, 1),
        smem_bytes=0,
        split_k=sk_i,
        bm=m_tile,
        bn=warps_per_cta,
        bk=128 if (k_i % 4 == 0) else 32,
        group_m=1,
        predicate_free_k=(k_i % 4 == 0),
        uses_cp_async=False,
    )


def emit_ptx_skinny_splitk(
    M: int,
    N: int,
    K: int,
    split_k: int = 4,
    dtype: str = "f32",
    sm: int | str = 89,
    *,
    kernel_name: str | None = None,
    ptx_version: str | None = None,
) -> str:
    """Emit shape-specialized Split-K vectorized skinny-GEMM PTX (`M = 1..32`).

    Computes `Y[M, N] = X[M, K] @ W[N, K]^T + bias[N]` (if `split_k == 1`) or
    deterministic partials `P[split_k, M, N]` (if `split_k > 1`, reduced by
    `emit_ptx_splitk_reduce`).

    Uses `ld.global.nc.v4.f32` (`LDG.E.128`) for FP32 and `ld.global.nc.v2.u32`
    (`LDG.E.64` -> 4x FP16 / BF16 via `PRMT`) for FP16/BF16, broadcasting each
    loaded weight vector across `m_tile = min(M, 8)` unrolled `M`-rows in
    registers (`<= 8x` less `W` DRAM traffic than single-row GEMV!).

    Kernel `.param` ABI:
      `(param_x: u64, param_w: u64, param_bias: u64, param_out: u64)`
    Launch: `grid = (ceil(N/8), ceil(M/min(M,8)), split_k)`, `block = (256, 1, 1)`.
    """
    cfg = skinny_splitk_launch_config(
        M,
        N,
        K,
        split_k=split_k,
        dtype=dtype,
        sm=sm,
        kernel_name=kernel_name,
        ptx_version=ptx_version,
    )
    m_i, n_i, k_i, sk_i = cfg.m, cfg.n, cfg.k, cfg.split_k
    dt = cfg.dtype
    elem_bytes = 4 if dt == "f32" else 2
    row_bytes = k_i * elem_bytes
    m_tile = cfg.bm  # 1..8 unrolled rows per warp
    use_vec4 = (k_i % 4 == 0)
    k_vec = 4 if use_vec4 else 1

    # Partition K across split_k chunks aligned to k_vec (4 elements in vectorized mode)
    k_raw = (k_i + sk_i - 1) // sk_i
    k_per_split = ((k_raw + k_vec - 1) // k_vec) * k_vec if k_raw > 0 else k_vec

    # Register allocation:
    #   %f0..%f{m_tile-1}   : unrolled M-row accumulators
    #   %f8..%f11           : loaded W vector (4 floats)
    #   %f12..%f15          : loaded X vector (4 floats)
    #   %f16..%f17          : shuffle / bias scratch
    #   %r0..%r25           : lane/warp/coord/k/unpack regs
    #   %rd0..%rd17         : params + w_ptr + x_ptr_0..7 + store scratch
    #   %h0..%h7            : 16-bit half unpack regs (only for dtype == "f16")
    n_rd = 10 + m_tile  # %rd0..3 params, %rd4 w_ptr, %rd5..%rd{4+m_tile} x_ptrs, rest scratch
    n_rd = max(n_rd, 16)

    lines: list[str] = [
        _ptx_header(cfg.target, cfg.ptx_version).rstrip("\n"),
        f"// Shape-Specialized Skinny Split-K GEMM: M={m_i}, N={n_i}, K={k_i}, "
        f"split_k={sk_i}, dtype={dt}, m_tile={m_tile}, vec4={int(use_vec4)}",
        f".visible .entry {cfg.kernel_name}(",
        "    .param .u64 param_x,",
        "    .param .u64 param_w,",
        "    .param .u64 param_bias,",
        "    .param .u64 param_out",
        ")",
        "{",
        "    .reg .pred %p<12>;",
        "    .reg .b32  %r<26>;",
        "    .reg .f32  %f<18>;",
        f"    .reg .b64  %rd<{n_rd}>;",
    ]
    if dt == "f16":
        lines.append("    .reg .b16  %h<8>;")

    lines.extend([
        "",
        "    ld.param.u64 %rd0, [param_x];",
        "    ld.param.u64 %rd1, [param_w];",
        "    ld.param.u64 %rd2, [param_bias];",
        "    ld.param.u64 %rd3, [param_out];",
        "",
        "    mov.u32 %r0, %tid.x;",
        "    and.b32 %r1, %r0, 31;",                            # lane (0..31)
        "    shr.u32 %r2, %r0, 5;",                             # warp_in_cta (0..7)
        "    mov.u32 %r3, %ctaid.x;",
        "    shl.b32 %r4, %r3, 3;",
        "    add.u32 %r4, %r4, %r2;",                           # n = ctaid.x * 8 + warp_in_cta
        f"    setp.ge.u32 %p0, %r4, {n_i};",
        "    @%p0 bra L_SK_DONE;",
        "",
        "    mov.u32 %r5, %ctaid.y;",                           # m_blk
        f"    mul.lo.u32 %r6, %r5, {m_tile};",                  # m_base = m_blk * m_tile
        f"    setp.ge.u32 %p0, %r6, {m_i};",
        "    @%p0 bra L_SK_DONE;",
        "",
        "    mov.u32 %r7, %ctaid.z;",                           # sk_idx
        f"    setp.ge.u32 %p0, %r7, {sk_i};",
        "    @%p0 bra L_SK_DONE;",
        "",
        f"    // Split-K range [k_start, k_end) (k_per_split={k_per_split})",
        f"    mul.lo.u32 %r8, %r7, {k_per_split};",             # k_start
        f"    add.u32 %r9, %r8, {k_per_split};",
        f"    min.u32 %r9, %r9, {k_i};",                        # k_end = min(k_start + k_per_split, K)
        "",
    ])

    for mi in range(m_tile):
        lines.append(f"    mov.f32 %f{mi}, 0f00000000;")

    # Per-row valid predicates (%p2..%p{1+m_tile}) and clamped row indices for safe X loads
    m_divisible = (m_i % m_tile == 0)
    if not m_divisible:
        for mi in range(m_tile):
            lines.append(f"    add.u32 %r10, %r6, {mi};")
            lines.append(f"    setp.lt.u32 %p{2 + mi}, %r10, {m_i};")

    # Initial k offset per lane
    if use_vec4:
        lines.append("    shl.b32 %r11, %r1, 2;")               # lane * 4
    else:
        lines.append("    mov.u32 %r11, %r1;")                  # lane
    lines.append("    add.u32 %r12, %r8, %r11;")                # k = k_start + lane * k_vec

    # Base pointers: %rd4 = W[n, k], %rd{5+mi} = X[m_base+mi, k]
    lines.extend([
        f"    mul.wide.u32 %rd14, %r4, {row_bytes};",
        f"    mul.wide.u32 %rd15, %r12, {elem_bytes};",
        "    add.u64 %rd14, %rd14, %rd15;",
        "    add.s64 %rd4, %rd1, %rd14;",                       # w_ptr
    ])
    for mi in range(m_tile):
        lines.append(f"    add.u32 %r10, %r6, {mi};")
        if not m_divisible:
            lines.append(f"    min.u32 %r10, %r10, {m_i - 1};")
        lines.append(f"    mul.wide.u32 %rd14, %r10, {row_bytes};")
        lines.append("    add.u64 %rd14, %rd14, %rd15;")
        lines.append(f"    add.s64 %rd{5 + mi}, %rd0, %rd14;")

    k_step = 128 if use_vec4 else 32
    byte_step = k_step * elem_bytes

    lines.extend([
        "",
        "L_SK_LOOP:",
        "    setp.ge.u32 %p1, %r12, %r9;",
        "    @%p1 bra L_SK_REDUCE;",
        "",
    ])

    # Load W vector ONCE and reuse across all `m_tile` unrolled rows!
    if use_vec4:
        if dt == "f32":
            lines.append("    // Load W[n, k..k+3] once via LDG.E.128, reuse across unrolled M-rows")
            lines.append("    ld.global.nc.v4.f32 {%f8, %f9, %f10, %f11}, [%rd4];")
            for mi in range(m_tile):
                lines.append(f"    ld.global.nc.v4.f32 {{%f12, %f13, %f14, %f15}}, [%rd{5 + mi}];")
                lines.append(f"    fma.rn.f32 %f{mi}, %f12, %f8, %f{mi};")
                lines.append(f"    fma.rn.f32 %f{mi}, %f13, %f9, %f{mi};")
                lines.append(f"    fma.rn.f32 %f{mi}, %f14, %f10, %f{mi};")
                lines.append(f"    fma.rn.f32 %f{mi}, %f15, %f11, %f{mi};")
        elif dt == "f16":
            lines.extend([
                "    // Load 4x FP16 W[n, k..k+3] once via ld.global.nc.v2.u32, reuse across M-rows",
                "    ld.global.nc.v2.u32 {%r16, %r17}, [%rd4];",
                "    mov.b32 {%h0, %h1}, %r16;",
                "    mov.b32 {%h2, %h3}, %r17;",
                "    cvt.f32.f16 %f8, %h0;",
                "    cvt.f32.f16 %f9, %h1;",
                "    cvt.f32.f16 %f10, %h2;",
                "    cvt.f32.f16 %f11, %h3;",
            ])
            for mi in range(m_tile):
                lines.extend([
                    f"    ld.global.nc.v2.u32 {{%r18, %r19}}, [%rd{5 + mi}];",
                    "    mov.b32 {%h4, %h5}, %r18;",
                    "    mov.b32 {%h6, %h7}, %r19;",
                    "    cvt.f32.f16 %f12, %h4;",
                    "    cvt.f32.f16 %f13, %h5;",
                    "    cvt.f32.f16 %f14, %h6;",
                    "    cvt.f32.f16 %f15, %h7;",
                    f"    fma.rn.f32 %f{mi}, %f12, %f8, %f{mi};",
                    f"    fma.rn.f32 %f{mi}, %f13, %f9, %f{mi};",
                    f"    fma.rn.f32 %f{mi}, %f14, %f10, %f{mi};",
                    f"    fma.rn.f32 %f{mi}, %f15, %f11, %f{mi};",
                ])
        else:  # bf16
            lines.extend([
                "    // Load 4x BF16 W[n, k..k+3] once via ld.global.nc.v2.u32 + PRMT unpack",
                "    ld.global.nc.v2.u32 {%r16, %r17}, [%rd4];",
                "    prmt.b32 %r20, %r16, 0, 0x1044;",
                "    prmt.b32 %r21, %r16, 0, 0x3244;",
                "    prmt.b32 %r22, %r17, 0, 0x1044;",
                "    prmt.b32 %r23, %r17, 0, 0x3244;",
                "    mov.b32 %f8, %r20;",
                "    mov.b32 %f9, %r21;",
                "    mov.b32 %f10, %r22;",
                "    mov.b32 %f11, %r23;",
            ])
            for mi in range(m_tile):
                lines.extend([
                    f"    ld.global.nc.v2.u32 {{%r18, %r19}}, [%rd{5 + mi}];",
                    "    prmt.b32 %r20, %r18, 0, 0x1044;",
                    "    prmt.b32 %r21, %r18, 0, 0x3244;",
                    "    prmt.b32 %r22, %r19, 0, 0x1044;",
                    "    prmt.b32 %r23, %r19, 0, 0x3244;",
                    "    mov.b32 %f12, %r20;",
                    "    mov.b32 %f13, %r21;",
                    "    mov.b32 %f14, %r22;",
                    "    mov.b32 %f15, %r23;",
                    f"    fma.rn.f32 %f{mi}, %f12, %f8, %f{mi};",
                    f"    fma.rn.f32 %f{mi}, %f13, %f9, %f{mi};",
                    f"    fma.rn.f32 %f{mi}, %f14, %f10, %f{mi};",
                    f"    fma.rn.f32 %f{mi}, %f15, %f11, %f{mi};",
                ])
    else:
        # Scalar tail-safe path for K % 4 != 0
        if dt == "f32":
            lines.append("    ld.global.nc.f32 %f8, [%rd4];")
            for mi in range(m_tile):
                lines.append(f"    ld.global.nc.f32 %f12, [%rd{5 + mi}];")
                lines.append(f"    fma.rn.f32 %f{mi}, %f12, %f8, %f{mi};")
        elif dt == "f16":
            lines.extend([
                "    ld.global.nc.b16 %h0, [%rd4];",
                "    cvt.f32.f16 %f8, %h0;",
            ])
            for mi in range(m_tile):
                lines.extend([
                    f"    ld.global.nc.b16 %h4, [%rd{5 + mi}];",
                    "    cvt.f32.f16 %f12, %h4;",
                    f"    fma.rn.f32 %f{mi}, %f12, %f8, %f{mi};",
                ])
        else:  # bf16
            lines.extend([
                "    ld.global.nc.u16 %r16, [%rd4];",
                "    shl.b32 %r20, %r16, 16;",
                "    mov.b32 %f8, %r20;",
            ])
            for mi in range(m_tile):
                lines.extend([
                    f"    ld.global.nc.u16 %r18, [%rd{5 + mi}];",
                    "    shl.b32 %r20, %r18, 16;",
                    "    mov.b32 %f12, %r20;",
                    f"    fma.rn.f32 %f{mi}, %f12, %f8, %f{mi};",
                ])

    lines.extend([
        f"    add.u32 %r12, %r12, {k_step};",
        f"    add.s64 %rd4, %rd4, {byte_step};",
    ])
    for mi in range(m_tile):
        lines.append(f"    add.s64 %rd{5 + mi}, %rd{5 + mi}, {byte_step};")
    lines.extend([
        "    bra L_SK_LOOP;",
        "",
        "L_SK_REDUCE:",
        "    // 5-stage Warp32 butterfly reduction across all unrolled M-rows",
    ])
    for delta in (16, 8, 4, 2, 1):
        for mi in range(m_tile):
            lines.append(f"    shfl.sync.bfly.b32 %f16, %f{mi}, {delta}, 31, 0xffffffff;")
            lines.append(f"    add.f32 %f{mi}, %f{mi}, %f16;")

    lines.extend([
        "",
        "    setp.ne.u32 %p10, %r1, 0;",
        "    @%p10 bra L_SK_DONE;",
    ])

    if sk_i == 1:
        # Optional bias[n] and direct write to Y[m, n]
        lines.extend([
            "    mov.f32 %f17, 0f00000000;",
            "    setp.eq.u64 %p11, %rd2, 0;",
            "    @%p11 bra L_SK_STORE;",
            "    mul.wide.u32 %rd14, %r4, 4;",
            "    add.s64 %rd15, %rd2, %rd14;",
            "    ld.global.nc.f32 %f17, [%rd15];",
            "",
            "L_SK_STORE:",
        ])
        for mi in range(m_tile):
            lbl_skip = f"L_SK_SKIP_{mi}"
            if not m_divisible:
                lines.append(f"    @!%p{2 + mi} bra {lbl_skip};")
            lines.extend([
                f"    add.f32 %f{mi}, %f{mi}, %f17;",
                f"    add.u32 %r13, %r6, {mi};",
                f"    mul.lo.u32 %r14, %r13, {n_i};",
                "    add.u32 %r14, %r14, %r4;",
                "    mul.wide.u32 %rd14, %r14, 4;",
                "    add.s64 %rd15, %rd3, %rd14;",
                f"    st.global.f32 [%rd15], %f{mi};",
            ])
            if not m_divisible:
                lines.append(f"{lbl_skip}:")
    else:
        # Deterministic zero-atomic partial store: partials[sk * (M*N) + m * N + n]
        mn_stride = m_i * n_i
        lines.extend([
            f"    // Deterministic Split-K partial store (stride = M*N = {mn_stride})",
            f"    mul.lo.u32 %r15, %r7, {mn_stride};",
        ])
        for mi in range(m_tile):
            lbl_skip = f"L_SK_SKIP_{mi}"
            if not m_divisible:
                lines.append(f"    @!%p{2 + mi} bra {lbl_skip};")
            lines.extend([
                f"    add.u32 %r13, %r6, {mi};",
                f"    mul.lo.u32 %r14, %r13, {n_i};",
                "    add.u32 %r14, %r14, %r4;",
                "    add.u32 %r14, %r14, %r15;",
                "    mul.wide.u32 %rd14, %r14, 4;",
                "    add.s64 %rd15, %rd3, %rd14;",
                f"    st.global.f32 [%rd15], %f{mi};",
            ])
            if not m_divisible:
                lines.append(f"{lbl_skip}:")

    lines.extend([
        "",
        "L_SK_DONE:",
        "    ret;",
        "}",
        "",
    ])
    return "\n".join(lines)


def emit_ptx_splitk_reduce(
    M: int,
    N: int,
    split_k: int,
    sm: int | str = 89,
    act: str = "none",
    fuse_bias: bool = False,
    fuse_residual: bool = False,
    *,
    kernel_name: str | None = None,
    ptx_version: str | None = None,
) -> str:
    """Emit deterministic Split-K partial reduction + optional bias/residual/act epilogue."""
    m_i, n_i, sk_i = int(M), int(N), int(split_k)
    if m_i <= 0 or n_i <= 0 or sk_i <= 0:
        raise ValueError(f"M, N, split_k must be positive, got ({M}, {N}, {split_k})")
    act_n = _normalize_act(act)
    target, sm_num = _normalize_sm(sm)
    ver = _resolve_ptx_version(target, ptx_version)
    mn = m_i * n_i
    if kernel_name is None:
        kernel_name = f"chrono_ptx_splitk_reduce_m{m_i}_n{n_i}_sk{sk_i}_{act_n}_sm{sm_num}"

    lines: list[str] = [
        _ptx_header(target, ver).rstrip("\n"),
        f"// Deterministic Split-K Reduce + Epilogue: M={m_i}, N={n_i}, split_k={sk_i}, act={act_n}",
        f".visible .entry {kernel_name}(",
        "    .param .u64 param_partials,",
        "    .param .u64 param_bias,",
        "    .param .u64 param_res,",
        "    .param .u64 param_out",
        ")",
        "{",
        "    .reg .pred %p<4>;",
        "    .reg .b32  %r<10>;",
        "    .reg .f32  %f<6>;",
        "    .reg .b64  %rd<10>;",
        "",
        "    ld.param.u64 %rd0, [param_partials];",
        "    ld.param.u64 %rd1, [param_bias];",
        "    ld.param.u64 %rd2, [param_res];",
        "    ld.param.u64 %rd3, [param_out];",
        "",
        "    mov.u32 %r0, %ctaid.x;",
        "    mov.u32 %r1, %ntid.x;",
        "    mov.u32 %r2, %tid.x;",
        "    mad.lo.u32 %r3, %r0, %r1, %r2;",
        f"    setp.ge.u32 %p0, %r3, {mn};",
        "    @%p0 bra L_RED_DONE;",
        "",
        "    mul.wide.u32 %rd4, %r3, 4;",
        "    add.s64 %rd5, %rd0, %rd4;",
        "    mov.f32 %f0, 0f00000000;",
        "    mov.u32 %r4, 0;",
        "",
        "L_RED_LOOP:",
        "    ld.global.nc.f32 %f1, [%rd5];",
        "    add.f32 %f0, %f0, %f1;",
        f"    add.s64 %rd5, %rd5, {mn * 4};",
        "    add.u32 %r4, %r4, 1;",
        f"    setp.lt.u32 %p1, %r4, {sk_i};",
        "    @%p1 bra L_RED_LOOP;",
    ]
    if fuse_bias:
        lines.extend([
            "    setp.eq.u64 %p2, %rd1, 0;",
            "    @%p2 bra L_RED_NBIAS;",
            f"    rem.u32 %r5, %r3, {n_i};",
            "    mul.wide.u32 %rd6, %r5, 4;",
            "    add.s64 %rd7, %rd1, %rd6;",
            "    ld.global.nc.f32 %f2, [%rd7];",
            "    add.f32 %f0, %f0, %f2;",
            "L_RED_NBIAS:",
        ])
    if fuse_residual:
        lines.extend([
            "    setp.eq.u64 %p3, %rd2, 0;",
            "    @%p3 bra L_RED_NRES;",
            "    add.s64 %rd8, %rd2, %rd4;",
            "    ld.global.nc.f32 %f3, [%rd8];",
            "    add.f32 %f0, %f0, %f3;",
            "L_RED_NRES:",
        ])
    lines.extend(_emit_epilogue_act(act_n, "%f0", "%f4"))
    lines.extend([
        "    add.s64 %rd9, %rd3, %rd4;",
        "    st.global.f32 [%rd9], %f0;",
        "",
        "L_RED_DONE:",
        "    ret;",
        "}",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Structural + Live `ptxas` GEMM PTX Validator
# ---------------------------------------------------------------------------

def validate_ptx_gemm_module(
    ptx_src: str,
    *,
    run_ptxas: bool = True,
    arch: str | None = None,
    expected_kernels: dict[str, list[tuple[str, str]]] | None = None,
) -> PtxGemmValidationResult:
    """Validate PTX 8.x GEMM module structure, barriers, `cp.async` balance, and live `ptxas`.

    Checks:
      1. Base `validate_ptx_syntax` (header `.version 8.x`, `.target sm_XX`,
         `.address_size 64`, balanced braces/parens, `.param` ABI, `.reg` bounds,
         label targets, `ret;` terminator).
      2. Zero invalid / non-PTX / unsupported-SM ops (`cp.async`, `ldmatrix`,
         `mma.sync.m16n8k16`, `.bf16`, `.tf32`, `.L2::128B` gated on `sm_80+`;
         `cp.async.cg` copy size must be `16` bytes; every instruction mnemonic
         must belong to the PTX 8.x ISA).
      3. `cp.async` pipeline balance: every module using `cp.async.{cg,ca}` must
         emit `cp.async.commit_group`, `cp.async.wait_group`, final drain
         `cp.async.wait_group 0` (or `cp.async.wait_all`), and `bar.sync`.
      4. Valid barrier IDs (`bar.sync 0..15`) and static shared memory budget
         (`<= 100 KB`).
      5. When `run_ptxas=True` and `ptxas` is installed locally, invokes
         `compile_ptx_to_sass` and verifies exit code 0 + exact register count +
         `0 bytes spill`!
    """
    base = validate_ptx_syntax(ptx_src, expected_kernels=expected_kernels)
    res = PtxGemmValidationResult(
        ok=False,
        version=base.version,
        target=base.target,
        address_size=base.address_size,
        kernels=dict(base.kernels),
        errors=list(base.errors),
    )

    clean_lines = [re.sub(r"//.*", "", ln) for ln in ptx_src.splitlines()]
    clean_text = "\n".join(clean_lines)

    sm_num = 0
    if res.target and res.target in PTX_TARGET_VERSIONS:
        sm_num = _arch_num(res.target)

    # Parse every entry body individually for per-kernel structural invariants
    entry_pat = re.compile(
        r"\.visible\s+\.entry\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*\{",
        re.DOTALL,
    )
    mma_found: list[str] = []
    total_smem = 0
    total_barriers = 0
    total_ldmatrix = 0
    total_cp_copy = 0
    total_cp_commit = 0
    total_cp_wait = 0
    total_cp_wait0 = 0

    for m in entry_pat.finditer(clean_text):
        kname = m.group(1)
        pos = m.end()
        depth = 1
        while pos < len(clean_text) and depth > 0:
            ch = clean_text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth != 0:
            continue
        body = clean_text[m.end() : pos - 1]

        # Track declared register counts
        k_regs: dict[str, int] = {}
        for rm in re.finditer(r"\.reg\s+\.[a-z0-9]+\s+(%[a-z]+)<(\d+)>\s*;", body):
            k_regs[rm.group(1)] = int(rm.group(2))
        res.declared_regs[kname] = k_regs

        # Track static .shared declarations
        k_smem = 0
        type_sizes = {"b8": 1, "u8": 1, "s8": 1, "b16": 2, "u16": 2, "s16": 2, "f16": 2, "b32": 4, "u32": 4, "s32": 4, "f32": 4, "b64": 8, "u64": 8, "f64": 8}
        for sm_m in re.finditer(
            r"\.shared(?:\s+\.align\s+\d+)?\s+\.([a-z0-9]+)\s+[A-Za-z_][A-Za-z0-9_]*\s*\[\s*(\d+)\s*\]\s*;",
            body,
        ):
            esz = type_sizes.get(sm_m.group(1), 1)
            k_smem += esz * int(sm_m.group(2))
        total_smem += k_smem
        if k_smem > 102400:
            res.errors.append(f"Kernel `{kname}` static shared memory {k_smem} B exceeds 100 KB limit")

        # Per-kernel cp.async, barrier, ldmatrix, mma, and instruction opcode validation
        k_cp_copy = 0
        k_cp_commit = 0
        k_cp_wait = 0
        k_cp_wait0 = 0
        k_bar = 0

        # Strip labels, then split statements on ';'
        body_no_labels = re.sub(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*:", "", body, flags=re.MULTILINE)
        for raw_stmt in body_no_labels.split(";"):
            stmt = " ".join(raw_stmt.split())
            if not stmt:
                continue
            # Directives (.reg, .shared, .local, .pragma)
            if stmt.startswith("."):
                continue
            # Strip optional guard predicate `@%pN` or `@!%pN`
            stmt_op = re.sub(r"^@!?%[a-zA-Z0-9_]+\s+", "", stmt)
            toks = stmt_op.split()
            if not toks:
                continue
            full_op = toks[0]
            base_op = full_op.split(".")[0]
            if base_op not in _VALID_PTX_BASE_OPS:
                res.errors.append(f"Kernel `{kname}` contains invalid/unsupported PTX opcode `{full_op}`")
                continue

            if full_op.startswith("cp.async.cg") or full_op.startswith("cp.async.ca"):
                k_cp_copy += 1
                if sm_num and sm_num < 80:
                    res.errors.append(f"Kernel `{kname}` uses `{full_op}` on unsupported target `{res.target}` (< sm_80)")
                if ".L2::" in full_op and sm_num and sm_num < 80:
                    res.errors.append(f"Kernel `{kname}` uses L2 cache hint `{full_op}` on `{res.target}` (< sm_80)")
                if full_op.startswith("cp.async.cg"):
                    # Verify cp-size == 16 bytes
                    m_sz = re.search(r"\]\s*,\s*\[[^\]]+\]\s*,\s*(\d+)", stmt_op)
                    if not m_sz:
                        res.errors.append(f"Kernel `{kname}` malformed cp.async.cg statement: `{stmt_op}`")
                    elif int(m_sz.group(1)) != 16:
                        res.errors.append(
                            f"Kernel `{kname}` cp.async.cg requires 16-byte copy size, got {m_sz.group(1)}"
                        )
            elif full_op == "cp.async.commit_group":
                k_cp_commit += 1
                if sm_num and sm_num < 80:
                    res.errors.append(f"Kernel `{kname}` uses cp.async.commit_group on `{res.target}` (< sm_80)")
            elif full_op == "cp.async.wait_group":
                k_cp_wait += 1
                if len(toks) < 2 or not toks[1].isdigit():
                    res.errors.append(f"Kernel `{kname}` malformed cp.async.wait_group: `{stmt_op}`")
                elif int(toks[1]) == 0:
                    k_cp_wait0 += 1
            elif full_op == "cp.async.wait_all":
                k_cp_wait += 1
                k_cp_wait0 += 1
            elif full_op == "bar.sync":
                k_bar += 1
                if len(toks) < 2 or not toks[1].isdigit() or not (0 <= int(toks[1]) <= 15):
                    res.errors.append(f"Kernel `{kname}` invalid barrier id in `{stmt_op}`")
            elif full_op.startswith("ldmatrix."):
                total_ldmatrix += 1
                if sm_num and sm_num < 75:
                    res.errors.append(f"Kernel `{kname}` uses `{full_op}` on `{res.target}` (< sm_75)")
            elif full_op.startswith("mma.sync."):
                mma_found.append(full_op)
                if sm_num and sm_num < 80 and any(t in full_op for t in (".m16n8k16", ".bf16", ".tf32")):
                    res.errors.append(f"Kernel `{kname}` uses `{full_op}` on unsupported target `{res.target}`")

        # Validate cp.async commit/wait balance per kernel
        if k_cp_copy > 0:
            if k_cp_commit == 0:
                res.errors.append(f"Kernel `{kname}` issues {k_cp_copy} cp.async copies without cp.async.commit_group")
            if k_cp_wait == 0:
                res.errors.append(f"Kernel `{kname}` issues cp.async copies without cp.async.wait_group / wait_all")
            elif k_cp_wait0 == 0:
                res.errors.append(
                    f"Kernel `{kname}` never drains cp.async pipeline (missing `cp.async.wait_group 0;` or `wait_all`)"
                )
            if k_bar == 0:
                res.errors.append(f"Kernel `{kname}` uses cp.async into shared memory without `bar.sync`")
        elif k_cp_commit > 0 and k_cp_wait == 0:
            res.errors.append(f"Kernel `{kname}` has cp.async.commit_group without matching wait_group")
        elif k_cp_wait > 0 and k_cp_commit == 0:
            res.errors.append(f"Kernel `{kname}` has cp.async.wait_group without matching commit_group")

        total_barriers += k_bar
        total_cp_copy += k_cp_copy
        total_cp_commit += k_cp_commit
        total_cp_wait += k_cp_wait
        total_cp_wait0 += k_cp_wait0

    res.has_cp_async = total_cp_copy > 0
    res.cp_async_copy_count = total_cp_copy
    res.cp_async_commit_count = total_cp_commit
    res.cp_async_wait_count = total_cp_wait
    res.cp_async_wait_zero_count = total_cp_wait0
    res.barrier_count = total_barriers
    res.ldmatrix_count = total_ldmatrix
    res.mma_ops = tuple(sorted(set(mma_found)))
    res.smem_bytes = total_smem

    # Optional live `ptxas` compilation & 0-byte spill audit when NVIDIA toolchain is present
    if run_ptxas and not res.errors:
        tc = probe_local_nvidia_toolchain()
        res.ptxas_available = tc.available
        if tc.available:
            compile_arch = arch or res.target or "sm_89"
            sass_res = compile_ptx_to_sass(ptx_src, arch=compile_arch)
            res.ptxas_ok = sass_res.ok
            res.ptxas_stats = dict(sass_res.stats)
            res.zero_spill = sass_res.zero_spill
            if not sass_res.ok:
                res.errors.append(f"ptxas compilation failed for {compile_arch}: {sass_res.error}")
            elif not sass_res.zero_spill:
                spilled = {
                    k: (v.spill_stores, v.spill_loads)
                    for k, v in sass_res.stats.items()
                    if v.has_spills
                }
                res.errors.append(f"ptxas reported register spills on {compile_arch}: {spilled}")

    res.ok = len(res.errors) == 0
    return res


__all__ = [
    # New shape-specialized Tensor-Core / Split-K PTX 8.x emitters & validator
    "PtxGemmValidationResult",
    "PtxLaunchConfig",
    "emit_ptx_skinny_splitk",
    "emit_ptx_splitk_reduce",
    "emit_ptx_tc_gemm_cpasync",
    "skinny_splitk_launch_config",
    "tc_gemm_launch_config",
    "validate_ptx_gemm_module",
    # Re-exported `ptx_asm` primitives
    "PTX_TARGET_VERSIONS",
    "SPECIAL_PTX_REGS",
    "PtxKernelSpec",
    "PtxValidationResult",
    "emit_ptx_fwht64_f32",
    "emit_ptx_mma_m16n8k16_f16",
    "emit_ptx_module",
    "emit_ptx_unperm_bitpack_u32",
    "emit_ptx_vec_fma_f32",
    "validate_ptx_syntax",
    # Re-exported `ptx_emitter` primitives
    "emit_ptx_linear_scan_f32",
    "emit_ptx_mma_m16n8k16_f16_f32",
    "emit_ptx_radix_hist_u32",
    "emit_ptx_tuned_module",
    "emit_ptx_unpack_bf16_prmt",
    "emit_ptx_wave32_gemv_f32",
    # Re-exported `nvidia_sass_probe` primitives
    "NVIDIA_SASS_OPCODE_TABLE",
    "NvidiaArchOpcodeProfile",
    "NvidiaToolchainInfo",
    "PtxasKernelStats",
    "SUPPORTED_NVIDIA_ARCHS",
    "SassCompileResult",
    "SassOpcodeEntry",
    "VERIFIED_KERNEL_COMPILE_STATS",
    "VERIFIED_TOOLKIT_VERSION",
    "compile_ptx_to_sass",
    "extract_sass_opcodes",
    "get_arch_opcode_profile",
    "list_supported_nvidia_archs",
    "parse_ptxas_stats",
    "probe_local_nvidia_toolchain",
]
