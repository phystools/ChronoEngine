"""Chrono-ASM Pure-ISA Machine-Code, AMDGPU Assembly, and Direct PTX Test Suite.

License: MITNC-1.0 (Chrono Project).

Verifies:
  1. Pure-Python RDNA2 (`gfx1032`) binary machine-code & ELF64 `.hsaco` emitter
     (`rdna2_encoder.py`): `0 B` spill via `audit_hsaco_spills.py` and LIVE
     execution on AMD RX 6800S via `amdhip64_6.dll` (`N=1024`, `max_abs_diff == 0.0`).
  2. Hand-scheduled AMDGPU `.s` -> `llvm-mc` + `ld.lld` -> `.hsaco` emitter
     (`amdgpu_asm.py`): multi-arch zero-spill assembly across RDNA2/3/4 & CDNA
     (`gfx1032..gfx1201`, `gfx90a`, `gfx942`) and LIVE execution of
     `chrono_asm_fwht64_f32`, `chrono_asm_dot2_gemv_f16`, and
     `chrono_asm_bias_relu_vec4_f32` on RX 6800S (`N=1024`, `< 1e-6` parity).
  3. Direct NVIDIA PTX 8.x emitter (`ptx_asm.py`, zero `nvcc`): structural
     syntax, register-bound, branch-label, and exact `.param` ABI validation
     across `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_100`, and `sm_120`.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

from audit_hsaco_spills import _extract_amdgpu_metadata, audit_hsaco  # noqa: E402
from chrono_engine.isa import (  # noqa: E402
    AmdgpuIsaRunner,
    Rdna2Assembler,
    assemble_amdgpu_hsaco,
    build_amdgpu_asm_suite_hsaco,
    emit_asm_bias_relu_vec4_f32,
    emit_asm_dot2_gemv_f16,
    emit_asm_fwht64_f32,
    emit_ptx_fwht64_f32,
    emit_ptx_mma_m16n8k16_f16,
    emit_ptx_module,
    emit_ptx_unperm_bitpack_u32,
    emit_ptx_vec_fma_f32,
    emit_rdna2_axpby_relu_hsaco,
    emit_rdna2_ml_suite_hsaco,
    emit_rdna2_suite_hsaco,
    emit_rdna2_vec_fma_hsaco,
    find_rocm_llvm_tools,
    ref_axpby_relu_f32,
    ref_bias_relu_vec4_f32,
    ref_dot2_gemv_f16,
    ref_fwht64_f32,
    ref_vec_fma_f32,
    translate_ptx_to_rdna2_hsaco,
    validate_ptx_syntax,
)
from chrono_engine.isa.rdna2_encoder import (  # noqa: E402
    EF_AMDGPU_MACH_MAP,
    ELFOSABI_AMDGPU_HSA,
    EM_AMDGPU,
    SGPR_VCC_LO,
    imm_int,
    s_reg,
    v_reg,
)


def _try_open_gfx1032_runner() -> AmdgpuIsaRunner | None:
    try:
        runner = AmdgpuIsaRunner(target_arch="gfx1032")
    except Exception:
        return None
    if runner.arch_name != "gfx1032":
        runner.close()
        return None
    return runner


def _has_rocm_llvm_tools() -> bool:
    try:
        find_rocm_llvm_tools()
        return True
    except FileNotFoundError:
        return False


# ---------------------------------------------------------------------------
# 1. Pure-Python RDNA2 Binary Machine-Code & ELF64 `.hsaco` Tests
# ---------------------------------------------------------------------------

def test_rdna2_instruction_bit_encodings() -> None:
    """Verify exact RDNA2 Wave32 opcode words against ISA specification."""
    asm = Rdna2Assembler()
    asm.s_load_dwordx4(s_reg(0), s_reg(4), 0x00)
    asm.s_waitcnt(lgkmcnt=0)
    asm.s_waitcnt(vmcnt=0)
    asm.s_cmp_ge_u32(s_reg(6), s_reg(12))
    asm.s_cbranch_scc1("end")
    asm.v_lshlrev_b32(1, imm_int(2), 0)
    asm.v_add_co_u32(3, SGPR_VCC_LO, s_reg(0), v_reg(1))
    asm.v_add_co_ci_u32(4, s_reg(1), 2)
    asm.v_mad_u64_u32(3, SGPR_VCC_LO, v_reg(0), imm_int(4), s_reg(8))
    asm.global_load_dword(5, 3)
    asm.v_fma_f32(5, v_reg(5), v_reg(6), v_reg(7))
    asm.v_max_f32(5, imm_int(0), 5)
    asm.global_store_dword(3, 5)
    asm.label("end")
    asm.s_endpgm()

    words = struct.unpack(f"<{len(asm.finalize()) // 4}I", asm.finalize())
    assert words[0:2] == (0xF4080002, 0xFA000000)  # s_load_dwordx4 s[0:3], s[4:5], 0x0
    assert words[2] == 0xBF8CC07F                   # s_waitcnt lgkmcnt(0)
    assert words[3] == 0xBF8C3F70                   # s_waitcnt vmcnt(0)
    assert words[4] == 0xBF090C06                   # s_cmp_ge_u32 s6, s12
    assert (words[5] >> 16) == 0xBF85               # s_cbranch_scc1 <rel>
    assert words[-1] == 0xBF810000                  # s_endpgm


def test_rdna2_pure_python_hsaco_elf_and_zero_spills(tmp_path: Path) -> None:
    """Pure-Python `.hsaco` has valid AMDGPU ELF64 headers and 0 B spills."""
    for fname, blob, expected_names in (
        ("vec_fma.hsaco", emit_rdna2_vec_fma_hsaco("gfx1032"), {"chrono_isa_vec_fma_f32"}),
        ("axpby_relu.hsaco", emit_rdna2_axpby_relu_hsaco("gfx1032"), {"chrono_isa_axpby_relu_f32"}),
        ("suite.hsaco", emit_rdna2_suite_hsaco("gfx1032"), {"chrono_isa_vec_fma_f32", "chrono_isa_axpby_relu_f32"}),
    ):
        assert blob[:4] == b"\x7fELF"
        assert blob[4] == 2  # ELFCLASS64
        assert blob[7] == ELFOSABI_AMDGPU_HSA
        e_type, e_machine, _ver, _entry, _phoff, _shoff, e_flags = struct.unpack_from("<HHIQQQI", blob, 16)
        assert e_type == 3
        assert e_machine == EM_AMDGPU
        assert e_flags == EF_AMDGPU_MACH_MAP["gfx1032"]

        meta = _extract_amdgpu_metadata(blob)
        assert meta["amdhsa.target"] == "amdgcn-amd-amdhsa--gfx1032"
        names = {k[".name"] for k in meta["amdhsa.kernels"]}
        assert names == expected_names
        for k in meta["amdhsa.kernels"]:
            assert k[".private_segment_fixed_size"] == 0
            assert k[".group_segment_fixed_size"] == 0
            assert k[".wavefront_size"] == 32

        p = tmp_path / fname
        p.write_bytes(blob)
        assert audit_hsaco(p, fail_on_spill=True, show_all=True) == 0


def test_rdna2_pure_python_live_rx6800s_exact_bit_parity() -> None:
    """Execute pure-Python `.hsaco` LIVE on RX 6800S (`N=1024`) with 0.0 exact bit parity."""
    runner = _try_open_gfx1032_runner()
    if runner is None:
        pytest.skip("AMD RX 6800S (gfx1032) via amdhip64_6.dll not available on this host")

    rng = np.random.default_rng(2026)
    with runner:
        mod = runner.load_hsaco_bytes(emit_rdna2_suite_hsaco("gfx1032"))
        fn_fma = runner.get_function(mod, "chrono_isa_vec_fma_f32")
        fn_axp = runner.get_function(mod, "chrono_isa_axpby_relu_f32")

        # 1. Exact N=1024 parity for chrono_isa_vec_fma_f32
        n = 1024
        a = rng.standard_normal(n).astype(np.float32)
        b = rng.standard_normal(n).astype(np.float32)
        c = rng.standard_normal(n).astype(np.float32)
        da, db, dc = runner.upload(a), runner.upload(b), runner.upload(c)
        dout = runner.alloc_bytes(n * 4)

        runner.launch(fn_fma, grid=((n + 255) // 256, 1, 1), block=(256, 1, 1), args=[da, db, dc, dout, ctypes.c_uint32(n)])
        got_fma = runner.download(dout, (n,), np.float32)
        ref_fma = ref_vec_fma_f32(a, b, c)
        assert float(np.max(np.abs(got_fma - ref_fma))) == 0.0
        assert np.array_equal(got_fma.view(np.uint32), ref_fma.view(np.uint32))

        # 2. Exact N=1024 parity for chrono_isa_axpby_relu_f32
        alpha, beta = np.float32(1.75), np.float32(-0.875)
        runner.launch(
            fn_axp,
            grid=((n + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[da, db, dout, ctypes.c_float(float(alpha)), ctypes.c_float(float(beta)), ctypes.c_uint32(n)],
        )
        got_axp = runner.download(dout, (n,), np.float32)
        ref_axp = ref_axpby_relu_f32(a, b, float(alpha), float(beta))
        assert float(np.max(np.abs(got_axp - ref_axp))) == 0.0
        assert np.array_equal(got_axp.view(np.uint32), ref_axp.view(np.uint32))

        # 3. Tail bounds-check + whole-workgroup early-exit canary (N=333 inside 1024 buffer, launch 5 blocks)
        n_tail = 333
        canary = np.full(n, np.float32(12345.0), dtype=np.float32)
        dcan = runner.upload(canary)
        runner.launch(
            fn_fma,
            grid=(5, 1, 1),  # 5 * 256 = 1280 threads -> blocks 2..4 hit s_cmp_ge_u32 fast exit!
            block=(256, 1, 1),
            args=[da, db, dc, dcan, ctypes.c_uint32(n_tail)],
        )
        got_tail = runner.download(dcan, (n,), np.float32)
        assert float(np.max(np.abs(got_tail[:n_tail] - ref_fma[:n_tail]))) == 0.0
        assert np.all(got_tail[n_tail:] == np.float32(12345.0))


# ---------------------------------------------------------------------------
# 2. Hand-Scheduled AMDGPU Assembly (`llvm-mc` + `ld.lld`) Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ["gfx1032", "gfx1035", "gfx1100", "gfx1103", "gfx1200", "gfx1201", "gfx90a", "gfx942"])
def test_amdgpu_asm_multi_arch_zero_spill_assembly(tmp_path: Path, arch: str) -> None:
    """Assemble hand-scheduled AMDGPU suite across RDNA2/3/4 & CDNA with 0 B spills."""
    if not _has_rocm_llvm_tools():
        pytest.skip("ROCm llvm-mc / ld.lld not installed")

    hsaco = build_amdgpu_asm_suite_hsaco(arch)
    assert hsaco[:4] == b"\x7fELF"
    p = tmp_path / f"chrono_asm_{arch}.hsaco"
    p.write_bytes(hsaco)
    assert audit_hsaco(p, fail_on_spill=True, show_all=True) == 0

    meta = _extract_amdgpu_metadata(hsaco)
    names = {k[".name"] for k in meta["amdhsa.kernels"]}
    assert names == {
        "chrono_asm_fwht64_f32",
        "chrono_asm_dot2_gemv_f16",
        "chrono_asm_bias_relu_vec4_f32",
    }
    for k in meta["amdhsa.kernels"]:
        assert k[".private_segment_fixed_size"] == 0
        assert k[".group_segment_fixed_size"] == 0


def test_amdgpu_asm_individual_emitters_valid() -> None:
    """Individual AMDGPU assembly specs declare 0 B spill and 0 B LDS."""
    for spec in (
        emit_asm_fwht64_f32("gfx1032"),
        emit_asm_dot2_gemv_f16("gfx1032"),
        emit_asm_bias_relu_vec4_f32("gfx1032"),
    ):
        assert spec.spill_bytes == 0
        assert spec.lds_bytes == 0
        assert spec.wavefront_size == 32
        assert spec.name in spec.asm_source
        assert "s_waitcnt" in spec.asm_source


def test_amdgpu_asm_live_rx6800s_fwht64_dot2_vec4() -> None:
    """Assemble via `llvm-mc`+`ld.lld` and run FWHT64, DOT2-GEMV, and Vec4 BiasReLU LIVE on RX 6800S."""
    if not _has_rocm_llvm_tools():
        pytest.skip("ROCm llvm-mc / ld.lld not installed")
    runner = _try_open_gfx1032_runner()
    if runner is None:
        pytest.skip("AMD RX 6800S (gfx1032) via amdhip64_6.dll not available on this host")

    rng = np.random.default_rng(77)
    hsaco = build_amdgpu_asm_suite_hsaco("gfx1032")

    with runner:
        mod = runner.load_hsaco_bytes(hsaco)
        fn_fwht = runner.get_function(mod, "chrono_asm_fwht64_f32")
        fn_dot2 = runner.get_function(mod, "chrono_asm_dot2_gemv_f16")
        fn_vec4 = runner.get_function(mod, "chrono_asm_bias_relu_vec4_f32")

        # 1. Pure-ASM Wave32 FWHT-64 (N=1024 = 16 rows of 64, normalized) + involution check
        rows = 16
        x = rng.standard_normal((rows, 64)).astype(np.float32)
        dx = runner.upload(x)
        dy = runner.alloc_bytes(x.nbytes)
        dz = runner.alloc_bytes(x.nbytes)
        runner.launch(
            fn_fwht,
            grid=((rows + 7) // 8, 1, 1),
            block=(256, 1, 1),
            args=[dx, dy, ctypes.c_uint32(rows), ctypes.c_uint32(1)],
        )
        got_y = runner.download(dy, (rows, 64), np.float32)
        ref_y = ref_fwht64_f32(x, normalize=True)
        assert float(np.max(np.abs(got_y - ref_y))) < 1e-6

        # Involution: normalized FWHT64(FWHT64(x)) == x
        runner.launch(
            fn_fwht,
            grid=((rows + 7) // 8, 1, 1),
            block=(256, 1, 1),
            args=[dy, dz, ctypes.c_uint32(rows), ctypes.c_uint32(1)],
        )
        got_z = runner.download(dz, (rows, 64), np.float32)
        assert float(np.max(np.abs(got_z - x))) < 2e-6

        # Non-multiple-of-8 rows (rows=5, unnormalized)
        rows5 = 5
        x5 = rng.standard_normal((rows5, 64)).astype(np.float32)
        dx5 = runner.upload(x5)
        dy5 = runner.alloc_bytes(x5.nbytes)
        runner.launch(
            fn_fwht,
            grid=(1, 1, 1),
            block=(256, 1, 1),
            args=[dx5, dy5, ctypes.c_uint32(rows5), ctypes.c_uint32(0)],
        )
        got_y5 = runner.download(dy5, (rows5, 64), np.float32)
        ref_y5 = ref_fwht64_f32(x5, normalize=False)
        assert float(np.max(np.abs(got_y5 - ref_y5))) < 1e-5

        # 2. Hardware FP16x2 v_dot2c_f32_f16 GEMV (both fast 128-f16 loop and masked tail loop)
        for m, k in ((16, 128), (13, 198)):
            a16 = rng.uniform(-1.0, 1.0, size=(m, k)).astype(np.float16)
            x16 = rng.uniform(-1.0, 1.0, size=(k,)).astype(np.float16)
            da16, dx16 = runner.upload(a16), runner.upload(x16)
            dout32 = runner.alloc_bytes(m * 4)
            runner.launch(
                fn_dot2,
                grid=((m + 7) // 8, 1, 1),
                block=(256, 1, 1),
                args=[da16, dx16, dout32, ctypes.c_uint32(m), ctypes.c_uint32(k)],
            )
            got_d2 = runner.download(dout32, (m,), np.float32)
            ref_d2 = ref_dot2_gemv_f16(a16, x16)
            assert float(np.max(np.abs(got_d2 - ref_d2))) < 1e-4

        # 3. 128-bit vectorized global_load_dwordx4 fused bias + ReLU (N=1024 -> 256 vec4)
        num_v4 = 256
        xv = rng.standard_normal(num_v4 * 4).astype(np.float32)
        bv = rng.standard_normal(num_v4 * 4).astype(np.float32)
        dxv, dbv = runner.upload(xv), runner.upload(bv)
        dov = runner.alloc_bytes(xv.nbytes)
        runner.launch(
            fn_vec4,
            grid=((num_v4 + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[dxv, dbv, dov, ctypes.c_uint32(num_v4)],
        )
        got_v4 = runner.download(dov, (num_v4 * 4,), np.float32)
        ref_v4 = ref_bias_relu_vec4_f32(xv, bv)
        assert float(np.max(np.abs(got_v4 - ref_v4))) == 0.0


# ---------------------------------------------------------------------------
# 3. Direct NVIDIA PTX 8.x Emitter (`sm_75..sm_120`, zero `nvcc`) Tests
# ---------------------------------------------------------------------------

EXPECTED_PTX_ABI: dict[str, list[tuple[str, str]]] = {
    "chrono_ptx_vec_fma_f32": [
        (".u64", "param_a"),
        (".u64", "param_b"),
        (".u64", "param_c"),
        (".u64", "param_out"),
        (".u32", "param_n"),
    ],
    "chrono_ptx_fwht64_f32": [
        (".u64", "param_x"),
        (".u64", "param_y"),
        (".u32", "param_num_rows_64"),
        (".u32", "param_normalize"),
    ],
    "chrono_ptx_unperm_bitpack_u32": [
        (".u64", "param_x"),
        (".u64", "param_inv_perm"),
        (".u64", "param_out_packed"),
        (".u32", "param_R"),
        (".u32", "param_C"),
    ],
    "chrono_ptx_mma_m16n8k16_f16": [
        (".u64", "param_a_f16"),
        (".u64", "param_b_f16"),
        (".u64", "param_c_f32"),
        (".u64", "param_d_f32"),
    ],
}


@pytest.mark.parametrize("target", ["sm_80", "sm_89", "sm_90", "sm_100", "sm_120"])
def test_ptx_module_valid_sm80_to_sm120(target: str) -> None:
    """Emit & structurally validate complete 4-kernel PTX 8.x modules for sm_80..sm_120."""
    ptx = emit_ptx_module(target)
    res = validate_ptx_syntax(ptx, expected_kernels=EXPECTED_PTX_ABI)
    assert res.ok, f"PTX validation failed for {target}: {res.errors}"
    assert res.target == target
    assert res.address_size == 64
    assert res.version.startswith("8.")
    assert "fma.rn.f32" in ptx
    assert "shfl.sync.bfly.b32" in ptx
    assert "vote.sync.ballot.b32" in ptx
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in ptx


def test_ptx_sm75_and_individual_emitters() -> None:
    """sm_75 emits the 3 universal kernels and rejects sm_80+ m16n8k16 MMA."""
    ptx75 = emit_ptx_module("sm_75")
    exp75 = {k: v for k, v in EXPECTED_PTX_ABI.items() if k != "chrono_ptx_mma_m16n8k16_f16"}
    res75 = validate_ptx_syntax(ptx75, expected_kernels=exp75)
    assert res75.ok, res75.errors
    assert "chrono_ptx_mma_m16n8k16_f16" not in res75.kernels

    with pytest.raises(ValueError, match="sm_80"):
        emit_ptx_mma_m16n8k16_f16("sm_75")

    for ptx_single in (
        emit_ptx_vec_fma_f32("sm_89"),
        emit_ptx_fwht64_f32("sm_90"),
        emit_ptx_unperm_bitpack_u32("sm_120"),
        emit_ptx_mma_m16n8k16_f16("sm_120"),
    ):
        assert validate_ptx_syntax(ptx_single).ok


def test_ptx_validator_catches_errors() -> None:
    """Structural validator detects unbalanced braces, out-of-bounds regs, and bad labels."""
    good = emit_ptx_vec_fma_f32("sm_80")
    assert validate_ptx_syntax(good).ok

    bad_brace = good + "\n}\n"
    assert not validate_ptx_syntax(bad_brace).ok

    bad_reg = good.replace("%r4,", "%r99,", 1)
    r_reg = validate_ptx_syntax(bad_reg)
    assert not r_reg.ok and any("%r99" in e for e in r_reg.errors)

    bad_lbl = good.replace("bra L_FMA_DONE;", "bra L_MISSING;", 1)
    r_lbl = validate_ptx_syntax(bad_lbl)
    assert not r_lbl.ok and any("L_MISSING" in e for e in r_lbl.errors)


# ---------------------------------------------------------------------------
# 4. Pure-Python RDNA2 6-Kernel ML Suite & Clean-Room PTX -> RDNA2 Compiler
# ---------------------------------------------------------------------------

def test_rdna2_ml_suite_6_kernels_zero_spill_and_live_rx6800s(tmp_path: Path) -> None:
    """Pure-Python 6-kernel RDNA2 ML suite has 0 B spills/LDS and exact parity on RX 6800S."""
    blob = emit_rdna2_ml_suite_hsaco("gfx1032")
    assert blob[:4] == b"\x7fELF"
    meta = _extract_amdgpu_metadata(blob)
    expected = {
        "chrono_isa_vec_fma_f32",
        "chrono_isa_axpby_relu_f32",
        "chrono_isa_silu_f32",
        "chrono_isa_fwht64_f32",
        "chrono_isa_unperm_bitpack_u32",
        "chrono_isa_rmsnorm32_f32",
    }
    assert {k[".name"] for k in meta["amdhsa.kernels"]} == expected
    for k in meta["amdhsa.kernels"]:
        assert k[".private_segment_fixed_size"] == 0
        assert k[".group_segment_fixed_size"] == 0
        assert k[".wavefront_size"] == 32

    p = tmp_path / "rdna2_ml_suite.hsaco"
    p.write_bytes(blob)
    assert audit_hsaco(p, fail_on_spill=True, show_all=True) == 0

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    rng = np.random.default_rng(314)
    with runner:
        mod = runner.load_hsaco_bytes(blob)

        # 1. SiLU
        n = 1024
        x = rng.uniform(-6.0, 6.0, size=(n,)).astype(np.float32)
        dx = runner.upload(x)
        dy = runner.alloc_bytes(x.nbytes)
        runner.launch(
            runner.get_function(mod, "chrono_isa_silu_f32"),
            grid=((n + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[dx, dy, ctypes.c_uint32(n)],
        )
        got_silu = runner.download(dy, (n,), np.float32)
        ref_silu = (x / (1.0 + np.exp(-x))).astype(np.float32)
        assert float(np.max(np.abs(got_silu - ref_silu))) < 5e-6

        # 2. Register-resident Wave32 ds_swizzle FWHT-64 (0 B LDS!, block=(32,1,1), grid=(rows,1,1))
        rows = 16
        xf = rng.standard_normal((rows, 64)).astype(np.float32)
        dxf = runner.upload(xf)
        dyf = runner.alloc_bytes(xf.nbytes)
        runner.launch(
            runner.get_function(mod, "chrono_isa_fwht64_f32"),
            grid=(rows, 1, 1),
            block=(32, 1, 1),
            args=[dxf, dyf, ctypes.c_uint32(rows), ctypes.c_float(0.125)],
        )
        got_fwht = runner.download(dyf, (rows, 64), np.float32)
        ref_fwht = ref_fwht64_f32(xf, normalize=True)
        assert float(np.max(np.abs(got_fwht - ref_fwht))) < 1e-6

        # 3. Zero-atomic Wave32 ballot 1-bit sign packer (0 bit diffs!, block=(32,1,1), grid=(n_words,1,1))
        n_words = 64
        xp = rng.standard_normal((n_words, 32)).astype(np.float32)
        dxp = runner.upload(xp)
        dpk = runner.alloc_bytes(n_words * 4)
        runner.launch(
            runner.get_function(mod, "chrono_isa_unperm_bitpack_u32"),
            grid=(n_words, 1, 1),
            block=(32, 1, 1),
            args=[dxp, dpk, ctypes.c_uint32(n_words)],
        )
        got_pk = runner.download(dpk, (n_words,), np.uint32)
        bits = (xp >= 0.0).astype(np.uint32)
        ref_pk = np.sum(bits << np.arange(32, dtype=np.uint32)[None, :], axis=1, dtype=np.uint32)
        assert int(np.count_nonzero(got_pk != ref_pk)) == 0

        # 4. Zero-LDS Wave32 ds_swizzle RMSNorm-32 (block=(32,1,1), grid=(n_rows,1,1))
        xr = rng.standard_normal((32, 32)).astype(np.float32)
        wr = rng.uniform(0.5, 1.5, size=(32,)).astype(np.float32)
        dxr, dwr = runner.upload(xr), runner.upload(wr)
        dyr = runner.alloc_bytes(xr.nbytes)
        eps = 1e-5
        runner.launch(
            runner.get_function(mod, "chrono_isa_rmsnorm32_f32"),
            grid=(32, 1, 1),
            block=(32, 1, 1),
            args=[dxr, dwr, dyr, ctypes.c_uint32(32), ctypes.c_float(eps)],
        )
        got_rms = runner.download(dyr, (32, 32), np.float32)
        ref_rms = (xr / np.sqrt(np.mean(xr * xr, axis=-1, keepdims=True) + eps) * wr).astype(np.float32)
        assert float(np.max(np.abs(got_rms - ref_rms))) < 2e-6


def test_ptx_to_rdna2_clean_room_compiler_zero_spill_and_live_rx6800s(tmp_path: Path) -> None:
    """Compile raw NVIDIA PTX -> AMD RDNA2 .hsaco with ZERO compilers/graphics APIs and verify LIVE."""
    ptx_fma = emit_ptx_vec_fma_f32("sm_80")
    ptx_fwht = emit_ptx_fwht64_f32("sm_80")
    ptx_bp = emit_ptx_unperm_bitpack_u32("sm_80")

    blobs = {
        "fma": translate_ptx_to_rdna2_hsaco(ptx_fma, arch="gfx1032"),
        "fwht": translate_ptx_to_rdna2_hsaco(ptx_fwht, arch="gfx1032"),
        "bp": translate_ptx_to_rdna2_hsaco(ptx_bp, arch="gfx1032"),
    }
    for tag, blob in blobs.items():
        p = tmp_path / f"ptx_{tag}.hsaco"
        p.write_bytes(blob)
        assert audit_hsaco(p, fail_on_spill=True, show_all=True) == 0
        meta = _extract_amdgpu_metadata(blob)
        for k in meta["amdhsa.kernels"]:
            assert k[".private_segment_fixed_size"] == 0
            assert k[".group_segment_fixed_size"] == 0
            assert k[".wavefront_size"] == 32

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    rng = np.random.default_rng(4242)
    with runner:
        # 1. PTX vec_fma -> bit-exact on RX 6800S!
        n = 1024
        a = rng.standard_normal(n).astype(np.float32)
        b = rng.standard_normal(n).astype(np.float32)
        c = rng.standard_normal(n).astype(np.float32)
        mod_fma = runner.load_hsaco_bytes(blobs["fma"])
        da, db, dc = runner.upload(a), runner.upload(b), runner.upload(c)
        dout = runner.alloc_bytes(n * 4)
        runner.launch(
            runner.get_function(mod_fma, "chrono_ptx_vec_fma_f32"),
            grid=((n + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[da, db, dc, dout, ctypes.c_uint32(n)],
        )
        got_fma = runner.download(dout, (n,), np.float32)
        assert float(np.max(np.abs(got_fma - ref_vec_fma_f32(a, b, c)))) == 0.0

        # 2. PTX fwht64 (shfl.sync.bfly.b32 -> ds_swizzle_xor) -> exact on RX 6800S!
        rows = 16
        xf = rng.standard_normal((rows, 64)).astype(np.float32)
        mod_fwht = runner.load_hsaco_bytes(blobs["fwht"])
        dxf = runner.upload(xf)
        dyf = runner.alloc_bytes(xf.nbytes)
        runner.launch(
            runner.get_function(mod_fwht, "chrono_ptx_fwht64_f32"),
            grid=((rows + 7) // 8, 1, 1),
            block=(256, 1, 1),
            args=[dxf, dyf, ctypes.c_uint32(rows), ctypes.c_uint32(1)],
        )
        got_fwht = runner.download(dyf, (rows, 64), np.float32)
        assert float(np.max(np.abs(got_fwht - ref_fwht64_f32(xf, normalize=True)))) < 1e-6

        # 3. PTX unperm_bitpack (vote.sync.ballot.b32 -> Wave32 SGPR) -> 0 bit diffs!
        R, C = 16, 128
        xp = rng.standard_normal((R, C)).astype(np.float32)
        inv_perm = rng.permutation(C).astype(np.int32)
        mod_bp = runner.load_hsaco_bytes(blobs["bp"])
        dxp, dip = runner.upload(xp), runner.upload(inv_perm)
        dpk = runner.alloc_bytes(R * (C // 32) * 4)
        runner.launch(
            runner.get_function(mod_bp, "chrono_ptx_unperm_bitpack_u32"),
            grid=(R, (C // 32 + 7) // 8, 1),
            block=(256, 1, 1),
            args=[dxp, dip, dpk, ctypes.c_uint32(R), ctypes.c_uint32(C)],
        )
        got_pk = runner.download(dpk, (R, C // 32), np.uint32)
        from chrono_engine.ml_ops import ref_unperm_bitpack
        assert int(np.count_nonzero(got_pk != ref_unperm_bitpack(xp, inv_perm))) == 0


def test_ptx_to_rdna2_lds_shfl_bf16_fp16_and_atomics_live_rx6800s(tmp_path: Path) -> None:
    """Verify PTX->RDNA2 LDS (.shared + bar.sync), shfl.up/idx (ds_bpermute), BF16/FP16 cvt, and atomics LIVE."""
    # 1. LDS (.shared + ld/st.shared + bar.sync): reverse 32 floats inside shared memory!
    ptx_lds = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_lds_reverse32(
        .param .u64 p_in,
        .param .u64 p_out
    ) {
        .shared .align 4 .f32 sbuf[32];
        .reg .u32 %r<8>;
        .reg .u64 %rd<8>;
        .reg .f32 %f<4>;
        ld.param.u64 %rd0, [p_in];
        ld.param.u64 %rd1, [p_out];
        mov.u32 %r0, %tid.x;
        shl.b32 %r1, %r0, 2;
        cvt.u64.u32 %rd2, %r1;
        add.u64 %rd3, %rd0, %rd2;
        ld.global.f32 %f0, [%rd3];
        st.shared.f32 [sbuf + %r1], %f0;
        bar.sync 0;
        mov.u32 %r2, 31;
        sub.u32 %r3, %r2, %r0;
        shl.b32 %r4, %r3, 2;
        ld.shared.f32 %f1, [sbuf + %r4];
        add.u64 %rd4, %rd1, %rd2;
        st.global.f32 [%rd4], %f1;
        ret;
    }
    """
    # 2. Wave32 shfl.sync.up.b32 inclusive prefix sum + shfl.sync.idx.b32 lane-31 broadcast!
    ptx_shfl = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_prefix_sum32(
        .param .u64 p_in,
        .param .u64 p_out,
        .param .u64 p_tot
    ) {
        .reg .pred %p<4>;
        .reg .u32 %r<8>;
        .reg .u64 %rd<8>;
        .reg .f32 %f<8>;
        ld.param.u64 %rd0, [p_in];
        ld.param.u64 %rd1, [p_out];
        ld.param.u64 %rd2, [p_tot];
        mov.u32 %r0, %tid.x;
        shl.b32 %r1, %r0, 2;
        cvt.u64.u32 %rd3, %r1;
        add.u64 %rd4, %rd0, %rd3;
        ld.global.f32 %f0, [%rd4];
        shfl.sync.up.b32 %f1|%p0, %f0, 1, 0, 0xffffffff;
        add.f32 %f2, %f0, %f1;
        selp.f32 %f0, %f2, %f0, %p0;
        shfl.sync.up.b32 %f1|%p0, %f0, 2, 0, 0xffffffff;
        add.f32 %f2, %f0, %f1;
        selp.f32 %f0, %f2, %f0, %p0;
        shfl.sync.up.b32 %f1|%p0, %f0, 4, 0, 0xffffffff;
        add.f32 %f2, %f0, %f1;
        selp.f32 %f0, %f2, %f0, %p0;
        shfl.sync.up.b32 %f1|%p0, %f0, 8, 0, 0xffffffff;
        add.f32 %f2, %f0, %f1;
        selp.f32 %f0, %f2, %f0, %p0;
        shfl.sync.up.b32 %f1|%p0, %f0, 16, 0, 0xffffffff;
        add.f32 %f2, %f0, %f1;
        selp.f32 %f0, %f2, %f0, %p0;
        add.u64 %rd5, %rd1, %rd3;
        st.global.f32 [%rd5], %f0;
        shfl.sync.idx.b32 %f3, %f0, 31, 31, 0xffffffff;
        add.u64 %rd6, %rd2, %rd3;
        st.global.f32 [%rd6], %f3;
        ret;
    }
    """
    # 3. Exact IEEE-754 RNE BF16 + FP16 cvt + 16-bit global load/store!
    ptx_cvt = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_bf16_fp16_roundtrip(
        .param .u64 p_in,
        .param .u64 p_bf16,
        .param .u64 p_f16_rt,
        .param .u32 p_n
    ) {
        .reg .pred %p<2>;
        .reg .u32 %r<8>;
        .reg .u64 %rd<10>;
        .reg .f32 %f<4>;
        ld.param.u64 %rd0, [p_in];
        ld.param.u64 %rd1, [p_bf16];
        ld.param.u64 %rd2, [p_f16_rt];
        ld.param.u32 %r0, [p_n];
        mov.u32 %r1, %tid.x;
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mad.lo.u32 %r4, %r2, %r3, %r1;
        setp.ge.u32 %p0, %r4, %r0;
        @%p0 bra L_CVT_END;
        mul.wide.u32 %rd3, %r4, 4;
        mul.wide.u32 %rd4, %r4, 2;
        add.u64 %rd5, %rd0, %rd3;
        ld.global.f32 %f0, [%rd5];
        cvt.rn.bf16.f32 %r5, %f0;
        add.u64 %rd6, %rd1, %rd4;
        st.global.u16 [%rd6], %r5;
        cvt.rn.f16.f32 %r6, %f0;
        cvt.f32.f16 %f1, %r6;
        add.u64 %rd7, %rd2, %rd3;
        st.global.f32 [%rd7], %f1;
    L_CVT_END:
        ret;
    }
    """
    # 4. Contended global atomics: atom.global.add.u32 + atom.global.add.f32 (RDNA2 CAS loop!)
    ptx_atom = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_contended_atomics(
        .param .u64 p_in,
        .param .u64 p_sum_u32,
        .param .u64 p_sum_f32,
        .param .u32 p_n
    ) {
        .reg .pred %p<2>;
        .reg .u32 %r<8>;
        .reg .u64 %rd<8>;
        .reg .f32 %f<4>;
        ld.param.u64 %rd0, [p_in];
        ld.param.u64 %rd1, [p_sum_u32];
        ld.param.u64 %rd2, [p_sum_f32];
        ld.param.u32 %r0, [p_n];
        mov.u32 %r1, %tid.x;
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mad.lo.u32 %r4, %r2, %r3, %r1;
        setp.ge.u32 %p0, %r4, %r0;
        @%p0 bra L_ATOM_END;
        mul.wide.u32 %rd3, %r4, 4;
        add.u64 %rd4, %rd0, %rd3;
        ld.global.f32 %f0, [%rd4];
        atom.global.add.u32 %r5, [%rd1], 1;
        atom.global.add.f32 %f1, [%rd2], %f0;
    L_ATOM_END:
        ret;
    }
    """
    # Check _parse_shared_addr with [sbuf + %r1] -> wait, write standard `mov.u32 %r5, sbuf; add.u32` so it is standard PTX!
    ptx_lds = ptx_lds.replace(
        "st.shared.f32 [sbuf + %r1], %f0;",
        "mov.u32 %r5, sbuf;\n        add.u32 %r5, %r5, %r1;\n        st.shared.f32 [%r5], %f0;",
    ).replace(
        "ld.shared.f32 %f1, [sbuf + %r4];",
        "mov.u32 %r6, sbuf;\n        add.u32 %r6, %r6, %r4;\n        ld.shared.f32 %f1, [%r6];",
    )

    blobs = {
        "lds": translate_ptx_to_rdna2_hsaco(ptx_lds, arch="gfx1032", block_size=32),
        "shfl": translate_ptx_to_rdna2_hsaco(ptx_shfl, arch="gfx1032", block_size=32),
        "cvt": translate_ptx_to_rdna2_hsaco(ptx_cvt, arch="gfx1032", block_size=64),
        "atom": translate_ptx_to_rdna2_hsaco(ptx_atom, arch="gfx1032", block_size=64),
    }
    for tag, blob in blobs.items():
        p = tmp_path / f"ptx_ext_{tag}.hsaco"
        p.write_bytes(blob)
        assert audit_hsaco(p, fail_on_spill=True, show_all=True) == 0
    meta_lds = _extract_amdgpu_metadata(blobs["lds"])
    assert meta_lds["amdhsa.kernels"][0][".group_segment_fixed_size"] == 128

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    rng = np.random.default_rng(2027)
    with runner:
        # 1. LDS reverse
        x32 = rng.standard_normal(32).astype(np.float32)
        mod_lds = runner.load_hsaco_bytes(blobs["lds"])
        dx, dy = runner.upload(x32), runner.alloc_bytes(x32.nbytes)
        runner.launch(runner.get_function(mod_lds, "ptx_lds_reverse32"), (1, 1, 1), (32, 1, 1), [dx, dy])
        got_rev = runner.download(dy, (32,), np.float32)
        assert np.array_equal(got_rev, x32[::-1])

        # 2. Wave32 shfl.up inclusive prefix sum + shfl.idx lane-31 broadcast
        mod_shfl = runner.load_hsaco_bytes(blobs["shfl"])
        dtot = runner.alloc_bytes(x32.nbytes)
        runner.launch(runner.get_function(mod_shfl, "ptx_prefix_sum32"), (1, 1, 1), (32, 1, 1), [dx, dy, dtot])
        got_pre = runner.download(dy, (32,), np.float32)
        got_tot = runner.download(dtot, (32,), np.float32)
        ref_pre = np.cumsum(x32, dtype=np.float32)
        assert float(np.max(np.abs(got_pre - ref_pre))) < 1e-5
        assert float(np.max(np.abs(got_tot - ref_pre[-1]))) < 1e-5

        # 3. Exact RNE BF16 & FP16 cvt + 16-bit global store
        n_cvt = 256
        xc = rng.uniform(-10.0, 10.0, size=(n_cvt,)).astype(np.float32)
        mod_cvt = runner.load_hsaco_bytes(blobs["cvt"])
        dxc = runner.upload(xc)
        dbf = runner.alloc_bytes(n_cvt * 2)
        df16rt = runner.alloc_bytes(n_cvt * 4)
        runner.launch(
            runner.get_function(mod_cvt, "ptx_bf16_fp16_roundtrip"),
            ((n_cvt + 63) // 64, 1, 1),
            (64, 1, 1),
            [dxc, dbf, df16rt, ctypes.c_uint32(n_cvt)],
        )
        got_bf = runner.download(dbf, (n_cvt,), np.uint16)
        got_f16rt = runner.download(df16rt, (n_cvt,), np.float32)
        from chrono_engine.ml_ops import _f32_to_bf16_u16_ref
        assert int(np.count_nonzero(got_bf != _f32_to_bf16_u16_ref(xc))) == 0
        assert float(np.max(np.abs(got_f16rt - xc.astype(np.float16).astype(np.float32)))) == 0.0

        # 4. Contended atom.global.add.u32 + atom.global.add.f32 (CAS loop across 4 blocks = 256 threads!)
        n_at = 256
        xa = rng.uniform(-2.0, 2.0, size=(n_at,)).astype(np.float32)
        mod_at = runner.load_hsaco_bytes(blobs["atom"])
        dxa = runner.upload(xa)
        dsu = runner.upload(np.zeros((1,), dtype=np.uint32))
        dsf = runner.upload(np.zeros((1,), dtype=np.float32))
        runner.launch(
            runner.get_function(mod_at, "ptx_contended_atomics"),
            ((n_at + 63) // 64, 1, 1),
            (64, 1, 1),
            [dxa, dsu, dsf, ctypes.c_uint32(n_at)],
        )
        got_su = int(runner.download(dsu, (1,), np.uint32)[0])
        got_sf = float(runner.download(dsf, (1,), np.float32)[0])
        assert got_su == n_at
        assert abs(got_sf - float(np.sum(xa, dtype=np.float64))) < 1e-4
