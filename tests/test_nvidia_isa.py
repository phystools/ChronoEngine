"""NVIDIA CUDA PTX 8.x Silicon-Tuned Emitter & SASS Probe Test Suite.

License: MITNC-1.0 (Chrono Project).

Verifies:
  1. All 5 silicon-tuned PTX 8.x emitters in `chrono_engine.isa.ptx_emitter`
     (`linear_scan_f32`, `radix_hist_u32`, `wave32_gemv_f32`,
     `unpack_bf16_prmt`, `mma_m16n8k16_f16_f32`) across `sm_75..sm_120`:
     structural PTX syntax, register bounds, branch labels, exact `.param` ABI,
     `sm_75` MMA gating, and exact key PTX instruction presence.
  2. Bit-exact mathematical verification of the `PRMT` (`0x1010`, `0x1044`,
     `0x3244`) and `LOP3.LUT` (`0xAE`: `(~A & B) | C`) unpack arithmetic.
  3. Primary-source verified NVIDIA CUDA 12.9 SASS opcode tables, SM arch
     feature profiles (`sm_75..sm_120`), `parse_ptxas_stats()`,
     `extract_sass_opcodes()`, `probe_local_nvidia_toolchain()`, and
     `compile_ptx_to_sass()` (graceful on non-CUDA hosts, live compile if
     `ptxas` is installed).
  4. Pure LF (`\\n`) line endings and repository hygiene across owned files.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chrono_engine.isa import (  # noqa: E402
    NVIDIA_SASS_OPCODE_TABLE,
    SUPPORTED_NVIDIA_ARCHS,
    VERIFIED_KERNEL_COMPILE_STATS,
    VERIFIED_TOOLKIT_VERSION,
    NvidiaArchOpcodeProfile,
    NvidiaToolchainInfo,
    PtxasKernelStats,
    SassCompileResult,
    compile_ptx_to_sass,
    emit_ptx_linear_scan_f32,
    emit_ptx_mma_m16n8k16_f16_f32,
    emit_ptx_radix_hist_u32,
    emit_ptx_tuned_module,
    emit_ptx_unpack_bf16_prmt,
    emit_ptx_wave32_gemv_f32,
    extract_sass_opcodes,
    get_arch_opcode_profile,
    list_supported_nvidia_archs,
    parse_ptxas_stats,
    probe_local_nvidia_toolchain,
    validate_ptx_syntax,
)


EXPECTED_TUNED_PTX_ABI: dict[str, list[tuple[str, str]]] = {
    "chrono_ptx_linear_scan_f32": [
        (".u64", "param_a"),
        (".u64", "param_b"),
        (".u64", "param_out"),
        (".u32", "param_num_rows"),
        (".u32", "param_T"),
    ],
    "chrono_ptx_radix_hist_u32": [
        (".u64", "param_keys"),
        (".u64", "param_counts"),
        (".u32", "param_n"),
        (".u32", "param_num_buckets"),
        (".u32", "param_shift"),
        (".u32", "param_mask"),
    ],
    "chrono_ptx_wave32_gemv_f32": [
        (".u64", "param_x"),
        (".u64", "param_w"),
        (".u64", "param_bias"),
        (".u64", "param_y"),
        (".u32", "param_M"),
        (".u32", "param_N"),
        (".u32", "param_K"),
    ],
    "chrono_ptx_unpack_bf16_prmt": [
        (".u64", "param_packed_u32"),
        (".u64", "param_scales_bf16"),
        (".u64", "param_out_bf16"),
        (".u32", "param_num_words"),
    ],
    "chrono_ptx_mma_m16n8k16_f16_f32": [
        (".u64", "param_a_f16"),
        (".u64", "param_b_t_f16"),
        (".u64", "param_c_f32"),
        (".u64", "param_d_f32"),
        (".u32", "param_m_tiles"),
        (".u32", "param_n_tiles"),
        (".u32", "param_k_tiles"),
    ],
}


# ---------------------------------------------------------------------------
# 1. Silicon-Tuned PTX 8.x Emitter Validation (`sm_75..sm_120`)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("target", ["sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120"])
def test_tuned_ptx_module_valid_sm80_to_sm120(target: str) -> None:
    """All 5 silicon-tuned PTX 8.x kernels validate structurally across sm_80..sm_120."""
    ptx = emit_ptx_tuned_module(target)
    res = validate_ptx_syntax(ptx, expected_kernels=EXPECTED_TUNED_PTX_ABI)
    assert res.ok, f"PTX validation failed for {target}: {res.errors}"
    assert res.target == target
    assert res.address_size == 64
    assert res.version.startswith("8.")

    # Verify key silicon-tuned PTX opcodes are emitted
    assert "shfl.sync.up.b32" in ptx
    assert "shfl.sync.idx.b32" in ptx
    assert "red.shared.add.u32" in ptx
    assert "red.global.add.u32" in ptx
    assert "ld.global.nc.v4.f32" in ptx
    assert "shfl.sync.bfly.b32" in ptx
    assert "prmt.b32" in ptx
    assert "lop3.b32" in ptx
    assert "st.global.v4.b32" in ptx
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in ptx


def test_tuned_ptx_sm75_gating_and_individual_emitters() -> None:
    """sm_75 emits the 4 universal tuned kernels and rejects sm_80+ m16n8k16 MMA."""
    ptx75 = emit_ptx_tuned_module("sm_75")
    exp75 = {k: v for k, v in EXPECTED_TUNED_PTX_ABI.items() if k != "chrono_ptx_mma_m16n8k16_f16_f32"}
    res75 = validate_ptx_syntax(ptx75, expected_kernels=exp75)
    assert res75.ok, res75.errors
    assert "chrono_ptx_mma_m16n8k16_f16_f32" not in res75.kernels

    with pytest.raises(ValueError, match="sm_80"):
        emit_ptx_mma_m16n8k16_f16_f32("sm_75")
    with pytest.raises(ValueError, match="sm_80"):
        emit_ptx_tuned_module("sm_75", include_mma=True)

    for single in (
        emit_ptx_linear_scan_f32("sm_75"),
        emit_ptx_radix_hist_u32("sm_89"),
        emit_ptx_wave32_gemv_f32("sm_90"),
        emit_ptx_unpack_bf16_prmt("sm_100"),
        emit_ptx_mma_m16n8k16_f16_f32("sm_120"),
    ):
        r = validate_ptx_syntax(single)
        assert r.ok, r.errors


def test_prmt_and_lop3_0xae_bit_exact_unpack_math() -> None:
    """Verify exact bit semantics of PRMT (0x1010/0x1044/0x3244) and LOP3.LUT (0xAE)."""
    rng = np.random.default_rng(2026)

    def prmt_b32(a: int, b: int, sel: int) -> int:
        pool = [
            (a >> 0) & 0xFF, (a >> 8) & 0xFF, (a >> 16) & 0xFF, (a >> 24) & 0xFF,
            (b >> 0) & 0xFF, (b >> 8) & 0xFF, (b >> 16) & 0xFF, (b >> 24) & 0xFF,
        ]
        out = 0
        for i in range(4):
            idx = (sel >> (4 * i)) & 0x7
            out |= pool[idx] << (8 * i)
        return out

    def lop3_b32(a: int, b: int, c: int, lut: int) -> int:
        res = 0
        for bit in range(32):
            ia = (a >> bit) & 1
            ib = (b >> bit) & 1
            ic = (c >> bit) & 1
            out_bit = (lut >> ((ia << 2) | (ib << 1) | ic)) & 1
            res |= out_bit << bit
        return res

    # Verify LUT 0xAE == (~a & b) | c identically across 32 random triples
    for _ in range(32):
        a = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        b = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        c = int(rng.integers(0, 1 << 32, dtype=np.uint64))
        assert lop3_b32(a, b, c, 0xAE) == (((~a & 0xFFFFFFFF) & b) | c) & 0xFFFFFFFF

    # Simulate chrono_ptx_unpack_bf16_prmt on 16 random 32-bit sign words & BF16 scales
    packed = rng.integers(0, 1 << 32, size=(16,), dtype=np.uint32)
    scales_f32 = rng.uniform(0.125, 8.0, size=(16,)).astype(np.float32)
    scales_bf16 = (scales_f32.view(np.uint32) >> 16).astype(np.uint16)

    for w_idx in range(16):
        w = int(packed[w_idx])
        s16 = int(scales_bf16[w_idx])
        s2 = prmt_b32(s16, s16, 0x1010) & 0x7FFF7FFF
        unpacked = []
        for byte_idx in range(4):
            b8 = (w >> (byte_idx * 8)) & 0xFFFFFFFF
            for p in range(4):
                t0 = (b8 << (15 - 2 * p)) & 0xFFFFFFFF
                t1 = (b8 << (30 - 2 * p)) & 0xFFFFFFFF
                h = lop3_b32(t0, 0x00008000, s2, 0xAE)
                out_pair = lop3_b32(t1, 0x80000000, h, 0xAE)
                bf_lo = out_pair & 0xFFFF
                bf_hi = (out_pair >> 16) & 0xFFFF
                # Also verify zero-shift BF16x2 -> FP32 via PRMT 0x1044 & 0x3244
                assert prmt_b32(out_pair, 0, 0x1044) == (bf_lo << 16)
                assert prmt_b32(out_pair, 0, 0x3244) == (bf_hi << 16)
                unpacked.extend([bf_lo, bf_hi])

        mag = s16 & 0x7FFF
        expected = [mag if ((w >> bit) & 1) else (mag | 0x8000) for bit in range(32)]
        assert unpacked == expected


# ---------------------------------------------------------------------------
# 2. Primary-Source Verified NVIDIA SASS Profiles & Parsers
# ---------------------------------------------------------------------------

def test_arch_opcode_profiles_and_feature_gates() -> None:
    """Verify exact CUDA 12.9 SASS opcode tables and SM architecture feature gating."""
    archs = list_supported_nvidia_archs()
    assert archs == SUPPORTED_NVIDIA_ARCHS
    assert archs == ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100", "sm_120")
    assert "12.9" in VERIFIED_TOOLKIT_VERSION
    assert len(NVIDIA_SASS_OPCODE_TABLE) >= 12

    for arch in archs:
        prof = get_arch_opcode_profile(arch)
        assert isinstance(prof, NvidiaArchOpcodeProfile)
        assert prof.arch == arch
        assert prof.has_lop3 is True
        assert prof.has_prmt is True
        assert prof.has_uniform_datapath is True
        assert prof.lop3_mnemonic == "LOP3.LUT"
        assert prof.prmt_mnemonic == "PRMT"
        assert prof.imad_wide_mnemonic == "IMAD.WIDE.U32"
        assert "SHFL.UP" in prof.shfl_mnemonics
        assert "MUFU.EX2" in prof.mufu_mnemonics

    p75 = get_arch_opcode_profile("sm_75")
    assert p75.has_cp_async is False
    assert p75.has_mma_m16n8k16 is False
    assert p75.has_atoms_popc is False
    assert p75.hmma_mnemonic == "HMMA.1688.F32"
    assert p75.ldgsts_ca_mnemonic is None
    assert p75.atoms_inc_mnemonic == "ATOMS.ADD"

    p80 = get_arch_opcode_profile("80")  # alias normalization
    assert p80.arch == "sm_80"
    assert p80.has_cp_async is True
    assert p80.has_mma_m16n8k16 is True
    assert p80.has_atoms_popc is True
    assert p80.has_fast_fp64 is True
    assert p80.hfma2_mnemonic == "HFMA2.MMA"
    assert p80.ldgsts_cg_mnemonic == "LDGSTS.E.BYPASS.128"
    assert p80.atoms_inc_mnemonic == "ATOMS.POPC.INC.32"

    p89 = get_arch_opcode_profile("SM_89")
    assert p89.has_fast_fp64 is False
    assert p89.hfma2_mnemonic == "HFMA2"
    assert p89.red_global_mnemonic == "RED.E.ADD.STRONG.GPU"

    p90 = get_arch_opcode_profile("sm_90a")  # arch suffix normalization
    assert p90.arch == "sm_90"
    assert p90.hfma2_mnemonic == "HFMA2.MMA"
    assert p90.red_global_mnemonic == "REDG.E.ADD.STRONG.GPU"
    assert p90.param_cmem0_reported is False

    p100 = get_arch_opcode_profile("sm_100")
    assert p100.has_ldcu is True
    assert p100.has_reconvergent_bssy is True
    assert p100.uniform_load_mnemonic == "LDCU"
    assert p100.has_iadd64 is False

    p120 = get_arch_opcode_profile("sm_120")
    assert p120.has_ldcu is True
    assert p120.has_iadd64 is True
    assert p120.has_fast_fp64 is False
    assert p120.uniform_load_mnemonic == "LDCU"

    with pytest.raises(ValueError):
        get_arch_opcode_profile("sm_50")
    with pytest.raises(ValueError):
        get_arch_opcode_profile("gfx1032")


def test_verified_kernel_compile_stats_all_zero_spill() -> None:
    """Every embedded CUDA 12.9 kernel entry reports 0 bytes spill across all targets."""
    assert set(VERIFIED_KERNEL_COMPILE_STATS.keys()) == set(EXPECTED_TUNED_PTX_ABI.keys())
    for kname, by_arch in VERIFIED_KERNEL_COMPILE_STATS.items():
        expected_sms = SUPPORTED_NVIDIA_ARCHS if "mma" not in kname else SUPPORTED_NVIDIA_ARCHS[1:]
        assert set(by_arch.keys()) == set(expected_sms)
        for arch, st in by_arch.items():
            assert st["registers"] > 0 and st["registers"] <= 64, f"{kname}@{arch}: {st}"
            assert st["spill_stores"] == 0, f"Spill store in {kname}@{arch}"
            assert st["spill_loads"] == 0, f"Spill load in {kname}@{arch}"
            assert st["insns"] > 0


def test_parse_ptxas_stats_zero_spill_and_spill_detection() -> None:
    """`parse_ptxas_stats` accurately parses real CUDA 12.9 stderr (both 0 B and spilled)."""
    sample_stderr = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'chrono_ptx_radix_hist_u32' for 'sm_89'
ptxas info    : Function properties for chrono_ptx_radix_hist_u32
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 9 registers, 1024 bytes smem, 384 bytes cmem[0]
ptxas info    : Compiling entry function 'chrono_ptx_wave32_gemv_f32' for 'sm_120'
ptxas info    : Function properties for chrono_ptx_wave32_gemv_f32
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 42 registers
ptxas info    : Compiling entry function 'synthetic_spilled_kernel' for 'sm_89'
ptxas info    : Function properties for synthetic_spilled_kernel
    32 bytes stack frame, 16 bytes spill stores, 12 bytes spill loads
ptxas info    : Used 128 registers, 2048 bytes smem, 412 bytes cmem[0]
"""
    stats = parse_ptxas_stats(sample_stderr)
    assert set(stats.keys()) == {
        "chrono_ptx_radix_hist_u32",
        "chrono_ptx_wave32_gemv_f32",
        "synthetic_spilled_kernel",
    }

    h = stats["chrono_ptx_radix_hist_u32"]
    assert isinstance(h, PtxasKernelStats)
    assert h.registers == 9
    assert h.smem_bytes == 1024
    assert h.cmem0_bytes == 384
    assert h.zero_spill is True
    assert h.has_spills is False

    g = stats["chrono_ptx_wave32_gemv_f32"]
    assert g.registers == 42
    assert g.cmem0_bytes == 0
    assert g.zero_spill is True

    sp = stats["synthetic_spilled_kernel"]
    assert sp.registers == 128
    assert sp.stack_frame_bytes == 32
    assert sp.spill_stores == 16
    assert sp.spill_loads == 12
    assert sp.zero_spill is False
    assert sp.has_spills is True


def test_extract_sass_opcodes_parses_uniform_and_vector_ops() -> None:
    """`extract_sass_opcodes` extracts mnemonics, uniform datapath ops, and R/UR maxima."""
    sample_sass = """
        /*0000*/                   LDC R1, c[0x0][0x28] ;
        /*0010*/                   S2R R0, SR_TID.X ;
        /*0020*/                   S2UR UR4, SR_CTAID.X ;
        /*0030*/                   LDCU.64 UR6, c[0x0][0x360] ;
        /*0040*/                   USHF.L.U32 UR8, UR4, 0x2, URZ ;
        /*0050*/                   LDG.E.128.CONSTANT R4, [R2.64] ;
        /*0060*/                   PRMT R10, R9, 0x1010, R9 ;
        /*0070*/                   LOP3.LUT R12, R16, R10, R9, 0xae, !PT ;
        /*0080*/              @P0  HMMA.16816.F32 R4, R8, R12, R4 ;
        /*0090*/                   REDG.E.ADD.STRONG.GPU [R2.64], R12 ;
        /*00a0*/                   STG.E.128 [R14.64], R12 ;
        /*00b0*/                   EXIT ;
    """
    info = extract_sass_opcodes(sample_sass)
    assert info["insn_count"] == 12
    assert info["max_r_idx"] == 16
    assert info["max_ur_idx"] == 8
    assert "LDG.E.128.CONSTANT" in info["mnemonics"]
    assert "PRMT" in info["mnemonics"]
    assert "LOP3.LUT" in info["mnemonics"]
    assert "HMMA.16816.F32" in info["mnemonics"]
    assert "REDG.E.ADD.STRONG.GPU" in info["mnemonics"]
    assert "STG.E.128" in info["mnemonics"]
    assert set(info["uniform_ops"]) == {"LDCU.64", "S2UR", "USHF.L.U32"}


def test_probe_toolchain_and_compile_ptx_to_sass() -> None:
    """`probe_local_nvidia_toolchain` & `compile_ptx_to_sass` work cleanly with or without CUDA."""
    tc = probe_local_nvidia_toolchain()
    assert isinstance(tc, NvidiaToolchainInfo)

    ptx = emit_ptx_unpack_bf16_prmt("sm_89")
    res = compile_ptx_to_sass(ptx, arch="sm_89")
    assert isinstance(res, SassCompileResult)
    assert res.arch == "sm_89"

    if not tc.available:
        assert res.toolchain_available is False
        assert res.ok is False
        assert "ptxas" in res.error
    else:
        assert res.toolchain_available is True
        assert res.ok is True, res.error
        assert res.zero_spill is True
        assert "chrono_ptx_unpack_bf16_prmt" in res.stats


def test_owned_nvidia_isa_files_pure_lf_and_clean() -> None:
    """All NVIDIA ISA Python modules & tests use pure LF (`\\n`) line endings."""
    owned = [
        REPO_ROOT / "chrono_engine" / "isa" / "ptx_emitter.py",
        REPO_ROOT / "chrono_engine" / "isa" / "nvidia_sass_probe.py",
        REPO_ROOT / "chrono_engine" / "isa" / "__init__.py",
        REPO_ROOT / "tests" / "test_nvidia_isa.py",
    ]
    for p in owned:
        assert p.is_file(), f"Missing owned file: {p}"
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {p}"
