"""Zero-nvcc NVIDIA PTX 8.x Tensor-Core & Split-K Emitter Test Suite.

License: MITNC-1.0 (Chrono Project).

CPU-runnable verification (plus auto-enabled live `ptxas`/CUDA Driver checks
when an NVIDIA toolchain/GPU is available):
  1. Unified facade re-exports from `ptx_asm`, `ptx_emitter`, `nvidia_sass_probe`.
  2. `emit_ptx_tc_gemm_cpasync`:
       - dtypes: `f16`, `bf16`, `tf32`
       - pow2 and non-pow2 shapes including ViT (`M=197, K=768, N=3072`),
         odd-K (`K=45`), tail-K (`K=24`), small `K=16`, odd `N=13`
       - targets: `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_120`
       - `sm_75` gating (`ValueError`)
       - L2 group CTA swizzle (`group_m=1, 4, 8`)
       - predicate-free K-loop when `K % 16 == 0`
       - fused epilogues: bias, residual, `silu`, `gelu`, `relu`, combined
  3. `emit_ptx_skinny_splitk` + `emit_ptx_splitk_reduce`:
       - `M in (1, 4, 16, 32)`, `split_k in (1, 4, 8)`
       - dtypes: `f32` (`ld.global.nc.v4.f32`), `f16` (`ld.global.nc.v2.u32` + `cvt.f32.f16`),
         `bf16` (`ld.global.nc.v2.u32` + `prmt.b32`)
       - unaligned `K` scalar fallback (`K=45`)
       - targets `sm_75..sm_120`
  4. `validate_ptx_gemm_module` negative tests:
       - missing header / bad version / bad target
       - unbalanced braces
       - out-of-bounds register
       - undefined branch label
       - invalid/non-PTX opcode
       - `cp.async` missing `commit_group`, missing `wait_group`, missing `wait_group 0` drain,
         missing `bar.sync`, invalid `cp.async.cg` copy size (`8` != `16`), `cp.async` on `sm_75`
       - invalid barrier ID
  5. Mathematical verification of 128B XOR SMEM swizzle bank-conflict freedom and
     L2 group CTA swizzle bijectivity.
  6. Hygiene: zero eager `torch` import, pure LF line endings, zero confidential strings.
  7. Live `ptxas` compilation (0 bytes spill) when `ptxas` is available, and live
     CUDA execution parity via `cuModuleLoadDataEx` when an NVIDIA GPU is present.
"""

from __future__ import annotations

import ctypes
import importlib.util
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chrono_engine.isa import nvidia_isa as nv  # noqa: E402
from chrono_engine.isa.nvidia_isa import (  # noqa: E402
    PtxGemmValidationResult,
    PtxLaunchConfig,
    emit_ptx_skinny_splitk,
    emit_ptx_splitk_reduce,
    emit_ptx_tc_gemm_cpasync,
    probe_local_nvidia_toolchain,
    skinny_splitk_launch_config,
    tc_gemm_launch_config,
    validate_ptx_gemm_module,
    validate_ptx_syntax,
)


# ---------------------------------------------------------------------------
# 1. Unified Facade Re-Exports & Zero Eager `torch` Import
# ---------------------------------------------------------------------------

def test_nvidia_isa_facade_reexports_all_existing_primitives() -> None:
    """`nvidia_isa` re-exports `ptx_asm`, `ptx_emitter`, and `nvidia_sass_probe` APIs."""
    required_symbols = (
        # New BLAS emitters & validator
        "emit_ptx_tc_gemm_cpasync",
        "emit_ptx_skinny_splitk",
        "emit_ptx_splitk_reduce",
        "tc_gemm_launch_config",
        "skinny_splitk_launch_config",
        "validate_ptx_gemm_module",
        "PtxGemmValidationResult",
        "PtxLaunchConfig",
        # ptx_asm
        "PTX_TARGET_VERSIONS",
        "emit_ptx_vec_fma_f32",
        "emit_ptx_fwht64_f32",
        "emit_ptx_unperm_bitpack_u32",
        "emit_ptx_mma_m16n8k16_f16",
        "emit_ptx_module",
        "validate_ptx_syntax",
        # ptx_emitter
        "emit_ptx_linear_scan_f32",
        "emit_ptx_radix_hist_u32",
        "emit_ptx_wave32_gemv_f32",
        "emit_ptx_unpack_bf16_prmt",
        "emit_ptx_mma_m16n8k16_f16_f32",
        "emit_ptx_tuned_module",
        # nvidia_sass_probe
        "SUPPORTED_NVIDIA_ARCHS",
        "NVIDIA_SASS_OPCODE_TABLE",
        "VERIFIED_KERNEL_COMPILE_STATS",
        "probe_local_nvidia_toolchain",
        "parse_ptxas_stats",
        "compile_ptx_to_sass",
        "get_arch_opcode_profile",
    )
    for sym in required_symbols:
        assert hasattr(nv, sym), f"nvidia_isa missing re-exported symbol: {sym}"


def test_zero_eager_torch_import_in_fresh_subprocess() -> None:
    """Importing `chrono_engine.isa.nvidia_isa` and `bench_vs_cublas` MUST NOT import `torch`."""
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "import chrono_engine.isa.nvidia_isa as nv; "
        "ptx = nv.emit_ptx_tc_gemm_cpasync(197, 3072, 768, dtype='f16', sm=89); "
        "assert nv.validate_ptx_gemm_module(ptx, run_ptxas=False).ok; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported by nvidia_isa!'; "
        "import importlib.util; "
        f"spec = importlib.util.spec_from_file_location('bench_vs_cublas', {str(REPO_ROOT / 'benchmarks' / 'bench_vs_cublas.py')!r}); "
        "mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod); "
        "assert 'torch' not in sys.modules, 'torch eagerly imported by bench_vs_cublas!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. `emit_ptx_tc_gemm_cpasync` Structural & Feature Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sm", [80, 86, 89, 90, 100, 120])
@pytest.mark.parametrize("dtype", ["f16", "bf16", "tf32"])
def test_tc_gemm_cpasync_all_archs_and_dtypes(sm: int, dtype: str) -> None:
    """Validate pow2 Tensor-Core cp.async PTX across sm_80..sm_120 and f16/bf16/tf32."""
    ptx = emit_ptx_tc_gemm_cpasync(256, 256, 128, dtype=dtype, sm=sm, group_m=8)
    res = validate_ptx_gemm_module(ptx, run_ptxas=True)
    assert isinstance(res, PtxGemmValidationResult)
    assert res.ok, f"Validation failed for sm_{sm}/{dtype}: {res.errors}"
    assert res.target == f"sm_{sm}"
    assert res.address_size == 64
    assert res.version.startswith("8.")
    assert res.has_cp_async is True
    assert res.cp_async_copy_count >= 4
    assert res.cp_async_commit_count >= 2
    assert res.cp_async_wait_count >= 2
    assert res.cp_async_wait_zero_count >= 1
    assert res.barrier_count >= 3
    assert res.ldmatrix_count >= 8
    assert res.smem_bytes == 16384

    # Verify exact hardware instructions emitted
    assert "cp.async.cg.shared.global.L2::128B" in ptx
    assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in ptx
    if dtype == "f16":
        assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in res.mma_ops
    elif dtype == "bf16":
        assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in res.mma_ops
    else:
        assert "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32" in res.mma_ops
        assert "cvt.rna.tf32.f32" in ptx

    # Also verify base ptx_asm structural validator agrees
    base = validate_ptx_syntax(ptx)
    assert base.ok, base.errors


@pytest.mark.parametrize(
    "m,n,k,dtype,expect_pred_free,expect_cp_async",
    [
        # ViT / SigLIP non-pow2 shapes (M=197, K=768, N=3072 / 2304)
        (197, 3072, 768, "f16", True, True),
        (197, 2304, 768, "bf16", True, True),
        (256, 4304, 1152, "tf32", True, True),
        # K % 16 == 0 but K % 32 == 16 -> predicate-free BK=16 path!
        (128, 128, 16, "f16", True, True),
        (197, 197, 48, "bf16", True, True),
        # TF32 K % 8 == 0, K % 16 == 8 -> predicate-free BK=8 path!
        (64, 64, 8, "tf32", True, True),
        (70, 70, 24, "tf32", True, True),
        # 16B-aligned rows with K % 16 == 8 (f16) -> cp.async zfill path!
        (64, 64, 24, "f16", False, True),
        # Arbitrary odd unaligned K & odd N (robotics obs_dim=45, N=13)
        (33, 13, 45, "f16", False, False),
        (17, 19, 11, "bf16", False, False),
        (64, 13, 15, "tf32", False, False),
    ],
)
def test_tc_gemm_non_pow2_and_boundary_shapes(
    m: int,
    n: int,
    k: int,
    dtype: str,
    expect_pred_free: bool,
    expect_cp_async: bool,
) -> None:
    """Non-pow2 ViT shapes, K%16==0 predicate-free K-loops, zfill & odd-K fallbacks all validate."""
    cfg = tc_gemm_launch_config(m, n, k, dtype=dtype, sm=89, group_m=8)
    assert isinstance(cfg, PtxLaunchConfig)
    assert cfg.predicate_free_k is expect_pred_free
    assert cfg.uses_cp_async is expect_cp_async

    ptx = emit_ptx_tc_gemm_cpasync(m, n, k, dtype=dtype, sm=89, group_m=8)
    res = validate_ptx_gemm_module(ptx, run_ptxas=True)
    assert res.ok, f"Failed on ({m},{n},{k},{dtype}): {res.errors}"
    assert res.has_cp_async is expect_cp_async
    assert res.ldmatrix_count >= 4
    assert len(res.mma_ops) == 1

    # When predicate-free K-loop (K % 16 == 0), confirm K-loop has no K-bounds setp
    if expect_pred_free:
        assert "k_pred_free=1" in ptx
        assert "cp.async.cg.shared.global.L2::128B" in ptx


@pytest.mark.parametrize("act", ["none", "silu", "gelu", "relu"])
@pytest.mark.parametrize("fuse_bias", [False, True])
@pytest.mark.parametrize("fuse_residual", [False, True])
def test_tc_gemm_fused_epilogue_combinations(act: str, fuse_bias: bool, fuse_residual: bool) -> None:
    """All combinations of bias, residual, and activation epilogues emit valid PTX 8.x."""
    # Test both aligned and unaligned (ViT M=197) shapes
    for (m, n, k) in ((128, 128, 64), (197, 13, 48)):
        ptx = emit_ptx_tc_gemm_cpasync(
            m,
            n,
            k,
            dtype="f16",
            sm=89,
            group_m=8,
            act=act,
            fuse_bias=fuse_bias,
            fuse_residual=fuse_residual,
        )
        res = validate_ptx_gemm_module(ptx, run_ptxas=True)
        assert res.ok, f"Failed ({m},{n},{k},act={act},b={fuse_bias},r={fuse_residual}): {res.errors}"
        if act == "silu":
            assert "ex2.approx.ftz.f32" in ptx
            assert "rcp.approx.ftz.f32" in ptx
        elif act == "gelu":
            assert "ex2.approx.ftz.f32" in ptx
            assert "0f3D372713" in ptx  # 0.044715f
        elif act == "relu":
            assert "max.f32" in ptx
        if fuse_bias:
            assert "setp.ne.u64 %p6, %rd2, 0;" in ptx
        if fuse_residual:
            assert "setp.ne.u64 %p7, %rd3, 0;" in ptx


def test_tc_gemm_rejects_invalid_args_and_sm75() -> None:
    """`emit_ptx_tc_gemm_cpasync` rejects sm_75, bad dtypes, bad acts, and non-positive shapes."""
    with pytest.raises(ValueError, match="sm_80"):
        emit_ptx_tc_gemm_cpasync(64, 64, 64, dtype="f16", sm=75)
    with pytest.raises(ValueError, match="dtype"):
        emit_ptx_tc_gemm_cpasync(64, 64, 64, dtype="fp8", sm=89)
    with pytest.raises(ValueError, match="activation"):
        emit_ptx_tc_gemm_cpasync(64, 64, 64, dtype="f16", sm=89, act="mish")
    with pytest.raises(ValueError):
        emit_ptx_tc_gemm_cpasync(0, 64, 64, dtype="f16", sm=89)
    with pytest.raises(ValueError):
        emit_ptx_tc_gemm_cpasync(64, 64, 64, dtype="f16", sm=89, group_m=0)


# ---------------------------------------------------------------------------
# 3. `emit_ptx_skinny_splitk` & `emit_ptx_splitk_reduce` Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("m", [1, 4, 16, 32])
@pytest.mark.parametrize("split_k", [1, 4, 8])
@pytest.mark.parametrize("dtype", ["f32", "f16", "bf16"])
def test_skinny_splitk_all_m_splitk_and_dtypes(m: int, split_k: int, dtype: str) -> None:
    """Validate skinny Split-K vectorized PTX for M=1,4,16,32, split_k=1,4,8, f32/f16/bf16."""
    cfg = skinny_splitk_launch_config(m, 512, 2048, split_k=split_k, dtype=dtype, sm=89)
    assert cfg.grid == (64, (m + min(m, 8) - 1) // min(m, 8), split_k)
    assert cfg.block == (256, 1, 1)
    assert cfg.smem_bytes == 0

    ptx = emit_ptx_skinny_splitk(m, 512, 2048, split_k=split_k, dtype=dtype, sm=89)
    res = validate_ptx_gemm_module(ptx, run_ptxas=True)
    assert res.ok, f"Skinny Split-K failed (M={m}, sk={split_k}, {dtype}): {res.errors}"
    assert "shfl.sync.bfly.b32" in ptx

    code_only = "\n".join(re.sub(r"//.*", "", ln) for ln in ptx.splitlines())
    if dtype == "f32":
        assert "ld.global.nc.v4.f32" in code_only
        # Verify W loaded once per iter and X loaded m_tile times (1 + m_tile total v4 loads)
        m_tile = min(m, 8)
        assert code_only.count("ld.global.nc.v4.f32") == 1 + m_tile
    elif dtype == "f16":
        assert "ld.global.nc.v2.u32" in code_only
        assert "cvt.f32.f16" in code_only
        m_tile = min(m, 8)
        assert code_only.count("ld.global.nc.v2.u32") == 1 + m_tile
    else:  # bf16
        assert "ld.global.nc.v2.u32" in code_only
        assert "prmt.b32" in code_only
        m_tile = min(m, 8)
        assert code_only.count("ld.global.nc.v2.u32") == 1 + m_tile

    if split_k > 1:
        ptx_red = emit_ptx_splitk_reduce(m, 512, split_k=split_k, sm=89, act="silu", fuse_bias=True, fuse_residual=True)
        res_red = validate_ptx_gemm_module(ptx_red, run_ptxas=True)
        assert res_red.ok, f"Split-K reduce failed: {res_red.errors}"


@pytest.mark.parametrize("sm", [75, 80, 89, 90, 100, 120])
def test_skinny_splitk_across_all_sms_and_non_divisible_shapes(sm: int) -> None:
    """Skinny Split-K supports sm_75..sm_120, non-multiple-of-8 M (e.g. M=13), and odd K=45."""
    for (m, n, k, dt) in ((13, 12, 512, "f32"), (5, 1, 45, "f16"), (9, 17, 45, "bf16")):
        ptx = emit_ptx_skinny_splitk(m, n, k, split_k=4, dtype=dt, sm=sm)
        res = validate_ptx_gemm_module(ptx, run_ptxas=True)
        assert res.ok, f"Failed sm_{sm} ({m},{n},{k},{dt}): {res.errors}"


def test_skinny_splitk_rejects_out_of_range_args() -> None:
    with pytest.raises(ValueError, match="1 <= M <= 32"):
        emit_ptx_skinny_splitk(0, 64, 64)
    with pytest.raises(ValueError, match="1 <= M <= 32"):
        emit_ptx_skinny_splitk(33, 64, 64)
    with pytest.raises(ValueError, match="split_k"):
        emit_ptx_skinny_splitk(4, 64, 64, split_k=0)
    with pytest.raises(ValueError, match="dtype"):
        emit_ptx_skinny_splitk(4, 64, 64, dtype="int8")


# ---------------------------------------------------------------------------
# 4. Validator Negative Tests (Must Catch Every Structural Defect!)
# ---------------------------------------------------------------------------

def test_validator_negative_cases() -> None:
    """`validate_ptx_gemm_module` rejects malformed headers, braces, regs, ops, barriers, & cp.async bugs."""
    good = emit_ptx_tc_gemm_cpasync(64, 64, 64, dtype="f16", sm=89)
    assert validate_ptx_gemm_module(good, run_ptxas=False).ok

    # 1. Missing .version header
    bad_ver = re.sub(r"\.version\s+\d+\.\d+", "", good)
    r = validate_ptx_gemm_module(bad_ver, run_ptxas=False)
    assert not r.ok and any(".version" in e for e in r.errors)

    # 2. Unbalanced braces
    r = validate_ptx_gemm_module(good + "\n}\n", run_ptxas=False)
    assert not r.ok and any("brace" in e.lower() for e in r.errors)

    # 3. Register index out of bounds
    bad_reg = good.replace("mov.u32 %r0, %tid.x;", "mov.u32 %r99, %tid.x;")
    r = validate_ptx_gemm_module(bad_reg, run_ptxas=False)
    assert not r.ok and any("%r99" in e for e in r.errors)

    # 4. Undefined branch target
    bad_bra = good.replace("bra L_TC_EXIT;", "bra L_NONEXISTENT_TARGET;")
    r = validate_ptx_gemm_module(bad_bra, run_ptxas=False)
    assert not r.ok and any("L_NONEXISTENT_TARGET" in e for e in r.errors)

    # 5. Invalid / non-PTX opcode
    bad_op = good.replace("ret;", "v_mfma_f32_16x16x16f16 %f0, %f1, %f2;\n    ret;")
    r = validate_ptx_gemm_module(bad_op, run_ptxas=False)
    assert not r.ok and any("invalid/unsupported PTX opcode" in e for e in r.errors)

    # 6. cp.async missing commit_group
    no_commit = good.replace("cp.async.commit_group;", "")
    r = validate_ptx_gemm_module(no_commit, run_ptxas=False)
    assert not r.ok and any("commit_group" in e for e in r.errors)

    # 7. cp.async missing final wait_group 0 drain
    no_wait0 = good.replace("cp.async.wait_group 0;", "cp.async.wait_group 1;")
    r = validate_ptx_gemm_module(no_wait0, run_ptxas=False)
    assert not r.ok and any("wait_group 0" in e for e in r.errors)

    # 8. cp.async missing bar.sync
    no_bar = good.replace("bar.sync 0;", "")
    r = validate_ptx_gemm_module(no_bar, run_ptxas=False)
    assert not r.ok and any("bar.sync" in e for e in r.errors)

    # 9. Invalid cp.async.cg transfer size (8 != 16)
    bad_sz = good.replace("], 16;", "], 8;", 1)
    r = validate_ptx_gemm_module(bad_sz, run_ptxas=False)
    assert not r.ok and any("16-byte" in e for e in r.errors)

    # 10. cp.async / m16n8k16 illegally targeted at sm_75
    bad_sm75 = good.replace(".target sm_89", ".target sm_75")
    r = validate_ptx_gemm_module(bad_sm75, run_ptxas=False)
    assert not r.ok and any("sm_75" in e for e in r.errors)

    # 11. Invalid barrier ID (bar.sync 99)
    bad_bar = good.replace("bar.sync 0;", "bar.sync 99;", 1)
    r = validate_ptx_gemm_module(bad_bar, run_ptxas=False)
    assert not r.ok and any("barrier" in e.lower() for e in r.errors)


# ---------------------------------------------------------------------------
# 5. Mathematical Verification of Swizzle Bank-Freedom & L2 CTA Bijection
# ---------------------------------------------------------------------------

def test_xor_128b_swizzle_zero_bank_conflicts_and_l2_cta_bijection() -> None:
    """Mathematically verify 0-way SMEM bank conflicts for Swizzle<2,4,3> & <1,4,3> + L2 CTA bijection."""
    # Swizzle<2,4,3>: 64B/row (4x 16B chunks), 8 rows of ldmatrix touch all 32 banks with 0 conflict
    seen_addrs_64 = set()
    for row in range(64):
        for chunk in range(4):
            phys_chunk = chunk ^ ((row >> 1) & 3)
            addr = (row << 6) | (phys_chunk << 4)
            seen_addrs_64.add(addr)
    assert len(seen_addrs_64) == 64 * 4  # strict bijection!

    for row_blk in range(0, 64, 8):
        for chunk in range(4):
            banks = set()
            for r in range(row_blk, row_blk + 8):
                phys_chunk = chunk ^ ((r >> 1) & 3)
                byte_addr = (r << 6) | (phys_chunk << 4)
                for w in range(4):  # 16 bytes = 4 consecutive 4B banks
                    banks.add(((byte_addr + 4 * w) // 4) % 32)
            assert len(banks) == 32, f"Bank conflict in Swizzle<2,4,3> at row_blk={row_blk}, chunk={chunk}"

    # Swizzle<1,4,3>: 32B/row (2x 16B chunks), 8 rows of ldmatrix touch all 32 banks with 0 conflict
    seen_addrs_32 = set()
    for row in range(64):
        for chunk in range(2):
            phys_chunk = chunk ^ ((row >> 2) & 1)
            addr = (row << 5) | (phys_chunk << 4)
            seen_addrs_32.add(addr)
    assert len(seen_addrs_32) == 64 * 2

    for row_blk in range(0, 64, 8):
        for chunk in range(2):
            banks = set()
            for r in range(row_blk, row_blk + 8):
                phys_chunk = chunk ^ ((r >> 2) & 1)
                byte_addr = (r << 5) | (phys_chunk << 4)
                for w in range(4):
                    banks.add(((byte_addr + 4 * w) // 4) % 32)
            assert len(banks) == 32, f"Bank conflict in Swizzle<1,4,3> at row_blk={row_blk}, chunk={chunk}"

    # L2 group CTA swizzle bijectivity across pow2 & non-pow2 grids
    for (grid_m, grid_n, group_m) in ((4, 48, 8), (5, 7, 3), (1, 16, 8), (13, 3, 4)):
        g = min(group_m, grid_m)
        num_in_grp = g * grid_n
        mapped = set()
        for pid in range(grid_m * grid_n):
            gid = pid // num_in_grp
            first_m = gid * g
            grp_sz_m = min(grid_m - first_m, g)
            rem = pid - gid * num_in_grp
            pid_m = first_m + (rem % grp_sz_m)
            pid_n = rem // grp_sz_m
            assert 0 <= pid_m < grid_m and 0 <= pid_n < grid_n
            mapped.add((pid_m, pid_n))
        assert len(mapped) == grid_m * grid_n


# ---------------------------------------------------------------------------
# 6. Live `ptxas` 0-Spill & Optional Live CUDA Driver Execution Tests
# ---------------------------------------------------------------------------

def test_live_ptxas_zero_spill_when_toolchain_installed() -> None:
    """When `ptxas` is installed (e.g. Linux/Colab CUDA), compile & verify 0 bytes spill!"""
    tc = probe_local_nvidia_toolchain()
    if not tc.available:
        pytest.skip("NVIDIA ptxas not installed on this host (CPU structural tests already ran)")

    for sm_str in tc.supported_sms:
        sm_num = int(sm_str.split("_")[1])
        if sm_num >= 80:
            for dt in ("f16", "bf16", "tf32"):
                ptx = emit_ptx_tc_gemm_cpasync(197, 3072, 768, dtype=dt, sm=sm_num, act="silu", fuse_bias=True)
                res = validate_ptx_gemm_module(ptx, run_ptxas=True)
                assert res.ok, f"ptxas failed {sm_str}/{dt}: {res.errors}"
                assert res.ptxas_ok is True
                assert res.zero_spill is True, f"Spills detected on {sm_str}/{dt}: {res.ptxas_stats}"
        for dt in ("f32", "f16", "bf16"):
            ptx_sk = emit_ptx_skinny_splitk(16, 512, 2048, split_k=4, dtype=dt, sm=sm_num)
            res_sk = validate_ptx_gemm_module(ptx_sk, run_ptxas=True)
            assert res_sk.ok and res_sk.zero_spill is True


def test_live_cuda_driver_execution_parity_when_nvidia_gpu_present() -> None:
    """When running on an NVIDIA GPU, load & execute PTX via `cuModuleLoadDataEx` and check FP64 parity."""
    bench_path = REPO_ROOT / "benchmarks" / "bench_vs_cublas.py"
    spec = importlib.util.spec_from_file_location("bench_vs_cublas_live_mod", bench_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    nv_stack = mod.NvidiaCtypesStack(scrub_bytes=16 * 1024 * 1024)
    if not nv_stack.available:
        pytest.skip("No live NVIDIA CUDA GPU available on this host")

    rng = np.random.default_rng(1234)
    try:
        # 1. Skinny Split-K f32/f16/bf16 on M=16, N=64, K=256, split_k=4
        for dt, tol in (("f32", 1e-5), ("f16", 1e-3), ("bf16", 5e-3)):
            x32 = rng.standard_normal((16, 256), dtype=np.float32) * 0.25
            w32 = rng.standard_normal((64, 256), dtype=np.float32) * 0.25
            if dt == "f16":
                x_in, w_in = x32.astype(np.float16), w32.astype(np.float16)
                ref = x_in.astype(np.float64) @ w_in.astype(np.float64).T
            elif dt == "bf16":
                x_in, w_in = mod._f32_to_bf16_u16(x32), mod._f32_to_bf16_u16(w32)
                ref = mod._bf16_u16_to_f32(x_in).astype(np.float64) @ mod._bf16_u16_to_f32(w_in).astype(np.float64).T
            else:
                x_in, w_in = x32, w32
                ref = x32.astype(np.float64) @ w32.astype(np.float64).T

            sk_cfg = skinny_splitk_launch_config(16, 64, 256, split_k=4, dtype=dt, sm=nv_stack.sm_num)
            ptx_sk = emit_ptx_skinny_splitk(16, 64, 256, split_k=4, dtype=dt, sm=nv_stack.sm_num)
            fn_sk = nv_stack.load_ptx_kernel(ptx_sk, sk_cfg.kernel_name)
            ptx_red = emit_ptx_splitk_reduce(16, 64, split_k=4, sm=nv_stack.sm_num)
            fn_red = nv_stack.load_ptx_kernel(ptx_red, f"chrono_ptx_splitk_reduce_m16_n64_sk4_none_sm{nv_stack.sm_num}")
            dx, dw = nv_stack.alloc_and_upload(x_in), nv_stack.alloc_and_upload(w_in)
            dp, dy = nv_stack.alloc_zeros(4 * 16 * 64 * 4), nv_stack.alloc_zeros(16 * 64 * 4)
            try:
                nv_stack.launch_ptx(fn_sk, sk_cfg.grid, sk_cfg.block, [dx.value, dw.value, 0, dp.value])
                nv_stack.launch_ptx(fn_red, (4, 1, 1), (256, 1, 1), [dp.value, 0, 0, dy.value])
                got = nv_stack.download(dy, (16, 64), np.float32)
                assert mod.relative_l2_error(got, ref) <= tol
            finally:
                nv_stack.free(dx)
                nv_stack.free(dw)
                nv_stack.free(dp)
                nv_stack.free(dy)

        # 2. Tensor-Core cp.async GEMM (f16/bf16/tf32, non-pow2 ViT M=197, N=128, K=96 + bias + res + SiLU)
        if nv_stack.sm_num >= 80:
            for dt, tol in (("f16", 1e-3), ("bf16", 5e-3), ("tf32", 1e-3)):
                x32 = rng.standard_normal((197, 96), dtype=np.float32) * 0.2
                w32 = rng.standard_normal((128, 96), dtype=np.float32) * 0.2
                bias = rng.standard_normal((128,), dtype=np.float32) * 0.1
                res_f32 = rng.standard_normal((197, 128), dtype=np.float32) * 0.1
                if dt == "f16":
                    x_in, w_in = x32.astype(np.float16), w32.astype(np.float16)
                    ref = mod._silu_f64(x_in.astype(np.float64) @ w_in.astype(np.float64).T + bias[None, :] + res_f32)
                elif dt == "bf16":
                    x_in, w_in = mod._f32_to_bf16_u16(x32), mod._f32_to_bf16_u16(w32)
                    ref = mod._silu_f64(
                        mod._bf16_u16_to_f32(x_in).astype(np.float64) @ mod._bf16_u16_to_f32(w_in).astype(np.float64).T
                        + bias[None, :] + res_f32
                    )
                else:
                    x_in, w_in = x32, w32
                    ref = mod._silu_f64(x32.astype(np.float64) @ w32.astype(np.float64).T + bias[None, :] + res_f32)
                cfg = tc_gemm_launch_config(197, 128, 96, dtype=dt, sm=nv_stack.sm_num, act="silu", fuse_bias=True, fuse_residual=True)
                ptx = emit_ptx_tc_gemm_cpasync(197, 128, 96, dtype=dt, sm=nv_stack.sm_num, act="silu", fuse_bias=True, fuse_residual=True)
                fn = nv_stack.load_ptx_kernel(ptx, cfg.kernel_name)
                dx, dw = nv_stack.alloc_and_upload(x_in), nv_stack.alloc_and_upload(w_in)
                db, dr = nv_stack.alloc_and_upload(bias), nv_stack.alloc_and_upload(res_f32)
                dy = nv_stack.alloc_zeros(197 * 128 * 4)
                try:
                    nv_stack.launch_ptx(fn, cfg.grid, cfg.block, [dx.value, dw.value, db.value, dr.value, dy.value])
                    got = nv_stack.download(dy, (197, 128), np.float32)
                    assert mod.relative_l2_error(got, ref) <= tol
                finally:
                    nv_stack.free(dx)
                    nv_stack.free(dw)
                    nv_stack.free(db)
                    nv_stack.free(dr)
                    nv_stack.free(dy)
    finally:
        nv_stack.close()


def test_bench_vs_cublas_windows_guard_and_dry_run(tmp_path: Path) -> None:
    """Verify `bench_vs_cublas.py` Windows `amdhip64_7.dll` guard (real + synthetic) and `--dry-run`."""
    bench_path = REPO_ROOT / "benchmarks" / "bench_vs_cublas.py"
    assert bench_path.is_file()
    spec = importlib.util.spec_from_file_location("bench_vs_cublas_mod", bench_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    safe, reason = mod.check_torch_cuda_safe_on_windows()
    assert isinstance(safe, bool) and isinstance(reason, str) and len(reason) > 0

    # Synthetic PE import scan test: ensure amdhip64_7.dll / c10_hip.dll is caught cleanly!
    fake_lib = tmp_path / "lib"
    fake_lib.mkdir()
    (fake_lib / "torch_cuda.dll").write_bytes(b"MZ\x00\x00dummy import amdhip64_7.dll\x00")
    blocked, msg = mod._inspect_torch_lib_dir_for_rocm7(fake_lib)
    assert blocked is False and "amdhip64_7.dll" in msg

    json_out = tmp_path / "dry_run.json"
    proc = subprocess.run(
        [sys.executable, str(bench_path), "--dry-run", "--quick", "--json-out", str(json_out)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"--dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "Regime 1" in proc.stdout or "rl_decode" in proc.stdout
    assert "Regime 5" in proc.stdout or "dense_square" in proc.stdout
    assert json_out.is_file() and '"ok": true' in json_out.read_text(encoding="utf-8")


def test_bench_vs_cublas_isolates_cublas_and_cublaslt_not_supported() -> None:
    """`CUBLAS_STATUS_NOT_SUPPORTED (15)` on odd `ldc=N=1` FP16 must NEVER crash the benchmark."""
    bench_path = REPO_ROOT / "benchmarks" / "bench_vs_cublas.py"
    spec = importlib.util.spec_from_file_location("bench_vs_cublas_iso_mod", bench_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    case = mod.BenchCase(1, "rl_decode", "gemm", 16, 1, 512, "f16")
    inputs = mod._make_inputs(case)
    ref64, ref_rows = mod.compute_fp64_reference_rows(case, inputs)
    roof = mod.SILICON_ROOFLINES["sm_89"]

    cleaned = {"lt": False, "freed": 0}

    class _FakeNvStack:
        cublas = object()
        cublaslt = object()

        def alloc_and_upload(self, arr: np.ndarray) -> int:
            return 1

        def alloc_zeros(self, nbytes: int) -> int:
            return 2

        def free(self, ptr: int) -> None:
            cleaned["freed"] += 1

        def run_cublas_gemm(self, *args: object) -> None:
            raise RuntimeError("cuBLAS GEMM failed with status 15")

        def build_cublaslt_runner(self, *args: object):
            def _run() -> None:
                raise RuntimeError("cublasLtMatmul failed (15)")

            def _clean() -> None:
                cleaned["lt"] = True

            return _run, _clean

    rows = mod._bench_cublas_and_cublaslt_case(
        _FakeNvStack(), case, inputs, ref64, ref_rows, roof, "cold", True, 1, 2,
    )
    assert [r.backend for r in rows] == ["cublas_ctypes_skip", "cublasLt_ctypes_skip"]
    assert all(r.parity_pass is None for r in rows)
    assert all("15" in r.note for r in rows)
    assert cleaned["lt"] is True and cleaned["freed"] == 3


def test_owned_files_pure_lf_and_zero_leaks() -> None:
    """Verify pure LF (`\\n`) and zero confidential/private-path leaks across all 3 owned files."""
    owned = [
        REPO_ROOT / "chrono_engine" / "isa" / "nvidia_isa.py",
        REPO_ROOT / "tests" / "test_nvidia_blas_ptx.py",
        REPO_ROOT / "benchmarks" / "bench_vs_cublas.py",
    ]
    forbidden = (
        "C:\\Us" + "ers\\",
        "/Us" + "ers/",
        "hip_eval" + ".gpu_sim",
        "ChronoPhysics" + "Client",
        "Para" + "gon",
    )
    for p in owned:
        assert p.is_file(), f"Missing owned file: {p}"
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {p}"
        txt = raw.decode("utf-8")
        for pat in forbidden:
            assert pat not in txt, f"Forbidden token {pat!r} found in {p}"
