"""Documented AMDGPU Assembly (`.s` -> `llvm-mc` + `ld.lld` -> `.hsaco`) Emitter & HIP6 Runner.

License: MITNC-1.0 (Chrono Project).

Generates hand-scheduled AMDGPU assembly for RDNA2/3/4 (`gfx1032..gfx1201`) and
CDNA2/3 (`gfx90a`, `gfx942`) with explicit `s_waitcnt` / `s_wait_*cnt` software
pipelining, `0 B` LDS, and `0 B` register spills:
  - `chrono_asm_fwht64_f32`: 6-stage register-resident Walsh-Hadamard transform
    using single-instruction `ds_swizzle_b32` (`SWAP,1..16`) + pipelined wait
    counters + `v_add_f32`/`v_sub_f32`.
  - `chrono_asm_dot2_gemv_f16`: Hardware FP16x2 `v_dot2c_f32_f16` /
    `v_dot2acc_f32_f16` / `v_dot2_f32_f16` GEMV with 2x-unrolled 64-bit main
    loop, tail-safe fallback, and register-resident `ds_swizzle_b32` butterfly
    reduction.
  - `chrono_asm_bias_relu_vec4_f32`: 128-bit vectorized `global_load_dwordx4` /
    `global_load_b128` fused `bias + ReLU` with overlapped address generation.

Also provides `AmdgpuIsaRunner`, a lightweight direct ctypes loader that loads
raw in-memory `.hsaco` bytes via `amdhip64_6.dll` (`hipModuleLoadData` +
`hipModuleGetFunction` + `hipModuleLaunchKernel`) on Windows or
`libamdhip64.so` on Linux.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Multi-Generation AMDGPU ISA Dialect Table (RDNA2/3/4 & CDNA2/3)
# ---------------------------------------------------------------------------

SUPPORTED_AMDGPU_TARGETS: dict[str, dict[str, Any]] = {
    "gfx1032": {"wave": 32, "family": "rdna2", "wgp_mode": True},
    "gfx1035": {"wave": 32, "family": "rdna2", "wgp_mode": True},
    "gfx1100": {"wave": 32, "family": "rdna3", "wgp_mode": True},
    "gfx1103": {"wave": 32, "family": "rdna3", "wgp_mode": True},
    "gfx1200": {"wave": 32, "family": "rdna4", "wgp_mode": True},
    "gfx1201": {"wave": 32, "family": "rdna4", "wgp_mode": True},
    "gfx90a": {"wave": 64, "family": "cdna2", "wgp_mode": False},
    "gfx942": {"wave": 64, "family": "cdna3", "wgp_mode": False},
}


def _dialect(arch: str) -> dict[str, Any]:
    if arch not in SUPPORTED_AMDGPU_TARGETS:
        raise ValueError(f"Unsupported AMDGPU arch {arch!r}; choose from {sorted(SUPPORTED_AMDGPU_TARGETS)}")
    info = SUPPORTED_AMDGPU_TARGETS[arch]
    fam = info["family"]
    is_cdna = fam in ("cdna2", "cdna3")
    is_gfx11p = fam in ("rdna3", "rdna4")
    is_gfx12 = fam == "rdna4"
    return {
        "arch": arch,
        "family": fam,
        "wave": info["wave"],
        "is_cdna": is_cdna,
        "is_gfx11p": is_gfx11p,
        "is_gfx12": is_gfx12,
        "vcc": "vcc" if is_cdna else "vcc_lo",
        "exec": "exec" if is_cdna else "exec_lo",
        "saveexec": "s_and_saveexec_b64" if is_cdna else "s_and_saveexec_b32",
        "mov_exec": "s_mov_b64" if is_cdna else "s_mov_b32",
        "add_u32": "v_add_u32" if is_cdna else "v_add_nc_u32",
        "add_co_ci": "v_addc_co_u32" if is_cdna else "v_add_co_ci_u32",
        "sload1": "s_load_b32" if is_gfx11p else "s_load_dword",
        "sload2": "s_load_b64" if is_gfx11p else "s_load_dwordx2",
        "sload4": "s_load_b128" if is_gfx11p else "s_load_dwordx4",
        "gload1": "global_load_b32" if is_gfx11p else "global_load_dword",
        "gload2": "global_load_b64" if is_gfx11p else "global_load_dwordx2",
        "gload4": "global_load_b128" if is_gfx11p else "global_load_dwordx4",
        "gstore1": "global_store_b32" if is_gfx11p else "global_store_dword",
        "gstore2": "global_store_b64" if is_gfx11p else "global_store_dwordx2",
        "gstore4": "global_store_b128" if is_gfx11p else "global_store_dwordx4",
        "wait_km": (lambda n: f"s_wait_kmcnt {n}") if is_gfx12 else (lambda n: f"s_waitcnt lgkmcnt({n})"),
        "wait_ds": (lambda n: f"s_wait_dscnt {n}") if is_gfx12 else (lambda n: f"s_waitcnt lgkmcnt({n})"),
        "wait_vm": (lambda n: f"s_wait_loadcnt {n}") if is_gfx12 else (lambda n: f"s_waitcnt vmcnt({n})"),
    }


def _emit_dot2_fma(d: dict[str, Any], acc: str, a: str, b: str) -> str:
    fam = d["family"]
    if fam == "rdna4":
        return f"    v_dot2_f32_f16 {acc}, {a}, {b}, {acc}"
    if fam == "rdna3":
        return f"    v_dot2acc_f32_f16 {acc}, {a}, {b}"
    return f"    v_dot2c_f32_f16 {acc}, {a}, {b}"


def _emit_ptr_add_imm_stride(
    d: dict[str, Any], dst_lo: str, dst_hi: str, idx_v: str, shift: int, base_lo: str, base_hi: str, tmp_lo: str, tmp_hi: str
) -> str:
    """Compute 64-bit address `dst = base_sgpr_pair + (idx_v << shift)` portably across RDNA2/3/4 & CDNA."""
    vcc = d["vcc"]
    if not d["is_cdna"]:
        stride = 1 << shift
        return f"    v_mad_u64_u32 v[{dst_lo[1:]}:{dst_hi[1:]}], {vcc}, {idx_v}, {stride}, s[{base_lo[1:]}:{base_hi[1:]}]"
    return (
        f"    v_lshlrev_b32 {tmp_lo}, {shift}, {idx_v}\n"
        f"    v_mov_b32 {tmp_hi}, {base_hi}\n"
        f"    v_add_co_u32 {dst_lo}, {vcc}, {base_lo}, {tmp_lo}\n"
        f"    v_addc_co_u32 {dst_hi}, {vcc}, 0, {tmp_hi}, {vcc}"
    )


def _emit_ptr_add_vbase(
    d: dict[str, Any], dst_lo: str, dst_hi: str, base_lo: str, base_hi: str, off_v: str, zero_v: str
) -> str:
    vcc = d["vcc"]
    add_ci = d["add_co_ci"]
    return (
        f"    v_add_co_u32 {dst_lo}, {vcc}, {base_lo}, {off_v}\n"
        f"    {add_ci} {dst_hi}, {vcc}, {base_hi}, {zero_v}, {vcc}"
    )


@dataclass(frozen=True)
class AmdgpuAsmSpec:
    name: str
    arch: str
    asm_source: str
    vgpr_count: int
    sgpr_count: int
    lds_bytes: int = 0
    spill_bytes: int = 0
    wavefront_size: int = 32


# ---------------------------------------------------------------------------
# Zero-Hardcoded-Path ROCm LLVM Tool Discovery (`llvm-mc` + `ld.lld`)
# ---------------------------------------------------------------------------

def find_rocm_llvm_tools() -> tuple[Path, Path]:
    """Locate `llvm-mc` and `ld.lld` from env vars, `_rocm_sdk_core`, or system ROCm."""
    exe_suffix = ".exe" if sys.platform == "win32" else ""
    mc_name = f"llvm-mc{exe_suffix}"
    lld_name = f"ld.lld{exe_suffix}"

    roots: list[Path] = []
    for env_key in ("CHRONO_ROCM_CORE", "PINGTRACK_ROCM_CORE", "ROCM_PATH", "HIP_PATH"):
        val = os.environ.get(env_key)
        if val:
            roots.append(Path(val))

    try:
        import _rocm_sdk_core  # type: ignore[import-not-found]

        roots.append(Path(_rocm_sdk_core.__file__).resolve().parent)
    except Exception:
        pass

    if sys.platform == "win32":
        roots.extend([
            Path(r"C:\Program Files\AMD\ROCm\6.4"),
            Path(r"C:\Program Files\AMD\ROCm\6.2"),
        ])
    else:
        roots.extend([Path("/opt/rocm"), Path("/opt/rocm/llvm")])

    for root in roots:
        for sub in (Path("lib") / "llvm" / "bin", Path("llvm") / "bin", Path("bin")):
            mc = root / sub / mc_name
            lld = root / sub / lld_name
            if mc.is_file() and lld.is_file():
                return mc, lld

    mc_which = shutil.which(mc_name) or shutil.which("llvm-mc")
    lld_which = shutil.which(lld_name) or shutil.which("ld.lld")
    if mc_which and lld_which:
        return Path(mc_which), Path(lld_which)

    raise FileNotFoundError(
        "ROCm `llvm-mc` and `ld.lld` not found. Set CHRONO_ROCM_CORE or ROCM_PATH to a ROCm SDK."
    )


def assemble_amdgpu_hsaco(asm_source: str, arch: str = "gfx1032") -> bytes:
    """Assemble AMDGPU `.s` source via `llvm-mc` + `ld.lld` into raw ELF64 `.hsaco` bytes."""
    if arch not in SUPPORTED_AMDGPU_TARGETS:
        raise ValueError(f"Unsupported AMDGPU arch {arch!r}; choose from {sorted(SUPPORTED_AMDGPU_TARGETS)}")
    mc_path, lld_path = find_rocm_llvm_tools()
    with tempfile.TemporaryDirectory(prefix="chrono_asm_") as td:
        td_p = Path(td)
        src_p = td_p / "kernel.s"
        obj_p = td_p / "kernel.o"
        so_p = td_p / "kernel.hsaco"
        src_p.write_text(asm_source, encoding="utf-8", newline="\n")

        r_mc = subprocess.run(
            [
                str(mc_path),
                "-triple=amdgcn-amd-amdhsa",
                f"-mcpu={arch}",
                "-filetype=obj",
                str(src_p),
                "-o",
                str(obj_p),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if r_mc.returncode != 0:
            raise RuntimeError(f"llvm-mc failed for {arch}:\n{r_mc.stderr}\n{r_mc.stdout}")

        r_lld = subprocess.run(
            [str(lld_path), "-shared", str(obj_p), "-o", str(so_p)],
            capture_output=True,
            text=True,
            check=False,
        )
        if r_lld.returncode != 0:
            raise RuntimeError(f"ld.lld failed for {arch}:\n{r_lld.stderr}\n{r_lld.stdout}")
        return so_p.read_bytes()


# ---------------------------------------------------------------------------
# AMDGPU Descriptor & Metadata Helpers
# ---------------------------------------------------------------------------

def _kd_block(
    name: str,
    kernarg_size: int,
    vgpr_count: int,
    sgpr_count: int,
    arch: str = "gfx1032",
    lds_bytes: int = 0,
) -> str:
    d = _dialect(arch)
    extra: list[str] = []
    if d["wave"] == 32:
        extra.append("    .amdhsa_wavefront_size32 1")
    if SUPPORTED_AMDGPU_TARGETS[arch]["wgp_mode"]:
        extra.append("    .amdhsa_workgroup_processor_mode 1")
    if d["is_cdna"]:
        extra.append(f"    .amdhsa_accum_offset {max(4, ((vgpr_count + 3) // 4) * 4)}")
    if not d["is_gfx11p"]:
        extra.extend([
            "    .amdhsa_ieee_mode 1",
            "    .amdhsa_dx10_clamp 1",
            "    .amdhsa_float_round_mode_32 0",
            "    .amdhsa_float_round_mode_16_64 0",
            "    .amdhsa_float_denorm_mode_32 3",
            "    .amdhsa_float_denorm_mode_16_64 3",
        ])
    extra_txt = ("\n".join(extra) + "\n") if extra else ""
    return (
        f".rodata\n"
        f".p2align 6\n"
        f".amdhsa_kernel {name}\n"
        f"    .amdhsa_group_segment_fixed_size {lds_bytes}\n"
        f"    .amdhsa_private_segment_fixed_size 0\n"
        f"    .amdhsa_kernarg_size {kernarg_size}\n"
        f"    .amdhsa_user_sgpr_count 2\n"
        f"    .amdhsa_user_sgpr_kernarg_segment_ptr 1\n"
        f"    .amdhsa_system_sgpr_workgroup_id_x 1\n"
        f"    .amdhsa_system_vgpr_workitem_id 0\n"
        f"    .amdhsa_next_free_vgpr {vgpr_count}\n"
        f"    .amdhsa_next_free_sgpr {sgpr_count}\n"
        f"{extra_txt}"
        f".end_amdhsa_kernel\n"
    )


def _metadata_kernel_yaml(
    name: str,
    args: list[dict[str, Any]],
    kernarg_size: int,
    vgpr_count: int,
    sgpr_count: int,
    arch: str = "gfx1032",
    max_wg: int = 256,
    lds_bytes: int = 0,
) -> str:
    wave = SUPPORTED_AMDGPU_TARGETS[arch]["wave"]
    lines = ["  - .args:"]
    for a in args:
        first = True
        for k, v in a.items():
            prefix = "      - " if first else "        "
            first = False
            lines.append(f"{prefix}{k}: {v}")
    lines.extend([
        f"    .group_segment_fixed_size: {lds_bytes}",
        "    .kernarg_segment_align: 8",
        f"    .kernarg_segment_size: {kernarg_size}",
        f"    .max_flat_workgroup_size: {max_wg}",
        f"    .name: {name}",
        "    .private_segment_fixed_size: 0",
        f"    .sgpr_count: {sgpr_count}",
        f"    .symbol: {name}.kd",
        f"    .vgpr_count: {vgpr_count}",
        f"    .wavefront_size: {wave}",
    ])
    return "\n".join(lines)


def _wrap_metadata(kernel_yamls: list[str], arch: str = "gfx1032") -> str:
    joined = "\n".join(kernel_yamls)
    return (
        ".amdgpu_metadata\n"
        "---\n"
        "amdhsa.kernels:\n"
        f"{joined}\n"
        f"amdhsa.target: amdgcn-amd-amdhsa--{arch}\n"
        "amdhsa.version:\n"
        "  - 1\n"
        "  - 2\n"
        "...\n"
        ".end_amdgpu_metadata\n"
    )


# ---------------------------------------------------------------------------
# Hand-Scheduled AMDGPU Assembly Kernels
# Entry ABI (uniform across RDNA2/3/4 & CDNA):
#   s[0:1] = kernarg_segment_ptr, s2 = workgroup_id_x, v0 = workitem_id_x
# ---------------------------------------------------------------------------

def _fwht64_text_and_kd(arch: str = "gfx1032") -> tuple[str, str]:
    """Emit `.text` + `.rodata` KD and metadata YAML for `chrono_asm_fwht64_f32`."""
    d = _dialect(arch)
    vcc = d["vcc"]
    stages: list[str] = []
    for mask in (1, 2, 4, 8, 16):
        stages.append(
            f"    // FWHT Stage (XOR mask={mask}): ds_swizzle_b32 + pipelined wait\n"
            f"    ds_swizzle_b32 v8, v6 offset:swizzle(SWAP,{mask})\n"
            f"    ds_swizzle_b32 v9, v7 offset:swizzle(SWAP,{mask})\n"
            f"    v_and_b32 v10, {mask}, v2\n"
            f"    v_cmp_ne_u32 {vcc}, 0, v10\n"
            f"    {d['wait_ds'](1)}\n"
            f"    v_add_f32 v10, v8, v6\n"
            f"    v_sub_f32 v11, v8, v6\n"
            f"    v_cndmask_b32 v6, v10, v11, {vcc}\n"
            f"    {d['wait_ds'](0)}\n"
            f"    v_add_f32 v10, v9, v7\n"
            f"    v_sub_f32 v11, v9, v7\n"
            f"    v_cndmask_b32 v7, v10, v11, {vcc}"
        )
    stages_body = "\n".join(stages)
    addr_in = _emit_ptr_add_imm_stride(d, "v4", "v5", "v3", 3, "s4", "s5", "v12", "v13")
    addr_out = _emit_ptr_add_imm_stride(d, "v4", "v5", "v3", 3, "s6", "s7", "v12", "v13")

    code_and_kd = (
        ".text\n"
        ".globl chrono_asm_fwht64_f32\n"
        ".p2align 8\n"
        ".type chrono_asm_fwht64_f32,@function\n"
        "chrono_asm_fwht64_f32:\n"
        "    // ABI: s[0:1]=kernarg (x, y, num_rows_64, normalize), s2=blockIdx.x, v0=threadIdx.x\n"
        f"    {d['sload4']} s[4:7], s[0:1], 0x0\n"
        f"    {d['sload2']} s[8:9], s[0:1], 0x10\n"
        "    v_lshrrev_b32 v1, 5, v0\n"
        "    v_and_b32 v2, 31, v0\n"
        "    s_lshl_b32 s2, s2, 3\n"
        f"    {d['add_u32']} v1, s2, v1\n"
        f"    {d['wait_km'](0)}\n"
        f"    v_cmp_lt_u32 {vcc}, v1, s8\n"
        f"    {d['saveexec']} s[10:11], {vcc}\n" if d["is_cdna"] else
        ".text\n"
        ".globl chrono_asm_fwht64_f32\n"
        ".p2align 8\n"
        ".type chrono_asm_fwht64_f32,@function\n"
        "chrono_asm_fwht64_f32:\n"
        "    // ABI: s[0:1]=kernarg (x, y, num_rows_64, normalize), s2=blockIdx.x, v0=threadIdx.x\n"
        f"    {d['sload4']} s[4:7], s[0:1], 0x0\n"
        f"    {d['sload2']} s[8:9], s[0:1], 0x10\n"
        "    v_lshrrev_b32 v1, 5, v0\n"
        "    v_and_b32 v2, 31, v0\n"
        "    s_lshl_b32 s2, s2, 3\n"
        f"    {d['add_u32']} v1, s2, v1\n"
        f"    {d['wait_km'](0)}\n"
        f"    v_cmp_lt_u32 {vcc}, v1, s8\n"
        f"    {d['saveexec']} s10, {vcc}\n"
    ) + (
        "    s_cbranch_execz .Lfwht64_done\n"
        "    // 64-bit coalesced float2 load: elem2_idx = (row_id << 5) | lane32\n"
        "    v_lshlrev_b32 v3, 5, v1\n"
        "    v_or_b32 v3, v3, v2\n"
        f"{addr_in}\n"
        f"    {d['gload2']} v[6:7], v[4:5], off\n"
        "    // Overlap output address generation with global load latency\n"
        f"{addr_out}\n"
        f"    {d['wait_vm'](0)}\n"
        "    // Stage 0 (distance 1): pure in-register butterfly (0 shuffles, 0 LDS)\n"
        "    v_add_f32 v8, v6, v7\n"
        "    v_sub_f32 v7, v6, v7\n"
        "    v_mov_b32 v6, v8\n"
        f"{stages_body}\n"
        "    // Optional 1/sqrt(64) = 0.125f (0x3e000000) normalization\n"
        "    s_cmp_eq_u32 s9, 0\n"
        "    s_cbranch_scc1 .Lfwht64_store\n"
        "    s_mov_b32 s12, 0x3e000000\n"
        "    v_mul_f32 v6, s12, v6\n"
        "    v_mul_f32 v7, s12, v7\n"
        ".Lfwht64_store:\n"
        f"    {d['gstore2']} v[4:5], v[6:7], off\n"
        ".Lfwht64_done:\n"
        "    s_endpgm\n"
        ".Lfwht64_end:\n"
        "    .size chrono_asm_fwht64_f32, .Lfwht64_end-chrono_asm_fwht64_f32\n\n"
        + _kd_block("chrono_asm_fwht64_f32", kernarg_size=24, vgpr_count=16, sgpr_count=24, arch=arch)
    )

    meta_yaml = _metadata_kernel_yaml(
        name="chrono_asm_fwht64_f32",
        args=[
            {".address_space": "global", ".offset": 0, ".size": 8, ".value_kind": "global_buffer"},
            {".address_space": "global", ".offset": 8, ".size": 8, ".value_kind": "global_buffer"},
            {".offset": 16, ".size": 4, ".value_kind": "by_value"},
            {".offset": 20, ".size": 4, ".value_kind": "by_value"},
        ],
        kernarg_size=24,
        vgpr_count=16,
        sgpr_count=24,
        arch=arch,
        max_wg=256,
    )
    return code_and_kd, meta_yaml


def _dot2_gemv_text_and_kd(arch: str = "gfx1032") -> tuple[str, str]:
    """Emit `.text` + `.rodata` KD and metadata YAML for `chrono_asm_dot2_gemv_f16`."""
    d = _dialect(arch)
    vcc = d["vcc"]
    exec_reg = d["exec"]
    save_s = "s[16:17]" if d["is_cdna"] else "s16"
    save_m = "s[18:19]" if d["is_cdna"] else "s18"

    reduce_stages = "\n".join(
        f"    ds_swizzle_b32 v7, v6 offset:swizzle(SWAP,{mask})\n"
        f"    {d['wait_ds'](0)}\n"
        f"    v_add_f32 v6, v6, v7"
        for mask in (16, 8, 4, 2, 1)
    )
    if not d["is_cdna"]:
        row_base_calc = f"    v_mad_u64_u32 v[8:9], {vcc}, v1, s13, s[4:5]"
    else:
        row_base_calc = (
            "    v_mul_lo_u32 v10, v1, s13\n"
            "    v_mul_hi_u32 v11, v1, s13\n"
            f"    v_add_co_u32 v8, {vcc}, s4, v10\n"
            "    v_mov_b32 v9, s5\n"
            f"    v_addc_co_u32 v9, {vcc}, v9, v11, {vcc}"
        )

    addr_a_fast = _emit_ptr_add_vbase(d, "v10", "v11", "v8", "v9", "v4", "v5")
    addr_x_fast = _emit_ptr_add_imm_stride(d, "v10", "v11", "v3", 2, "s6", "s7", "v4", "v5")
    addr_a_tail = _emit_ptr_add_vbase(d, "v10", "v11", "v8", "v9", "v4", "v5")
    addr_x_tail = _emit_ptr_add_imm_stride(d, "v10", "v11", "v3", 2, "s6", "s7", "v4", "v5")
    addr_out = _emit_ptr_add_imm_stride(d, "v10", "v11", "v1", 2, "s8", "s9", "v4", "v5")

    code_and_kd = (
        ".text\n"
        ".globl chrono_asm_dot2_gemv_f16\n"
        ".p2align 8\n"
        ".type chrono_asm_dot2_gemv_f16,@function\n"
        "chrono_asm_dot2_gemv_f16:\n"
        "    // ABI: s[0:1]=kernarg (a_f16, x_f16, out_f32, M, K [even]), s2=blockIdx.x, v0=threadIdx.x\n"
        "    // 1 32-lane subwarp per output row m; block=(256,1,1) -> 8 rows/workgroup.\n"
        f"    {d['sload4']} s[4:7], s[0:1], 0x0\n"
        f"    {d['sload4']} s[8:11], s[0:1], 0x10\n"
        "    v_lshrrev_b32 v1, 5, v0\n"
        "    v_and_b32 v2, 31, v0\n"
        "    s_lshl_b32 s2, s2, 3\n"
        f"    {d['add_u32']} v1, s2, v1\n"
        f"    {d['wait_km'](0)}\n"
        "    // s[4:5]=a_f16, s[6:7]=x_f16, s[8:9]=out_f32, s10=M, s11=K\n"
        f"    v_cmp_lt_u32 {vcc}, v1, s10\n"
        f"    {d['saveexec']} {save_m}, {vcc}\n"
        "    s_cbranch_execz .Ldot2_done\n"
        "    // s13 = K_bytes = K * 2; s14 = K_pairs = K >> 1; s15 = k_pair_base = 0\n"
        "    s_lshl_b32 s13, s11, 1\n"
        "    s_lshr_b32 s14, s11, 1\n"
        "    s_mov_b32 s15, 0\n"
        f"{row_base_calc}\n"
        "    v_mov_b32 v6, 0\n"
        ".Ldot2_fast_check:\n"
        "    s_add_u32 s20, s15, 64\n"
        "    s_cmp_le_u32 s20, s14\n"
        "    s_cbranch_scc0 .Ldot2_tail_check\n"
        "    v_lshlrev_b32 v3, 1, v2\n"
        f"    {d['add_u32']} v3, s15, v3\n"
        "    v_lshlrev_b32 v4, 2, v3\n"
        "    v_mov_b32 v5, 0\n"
        f"{addr_a_fast}\n"
        f"    {d['gload2']} v[12:13], v[10:11], off\n"
        f"{addr_x_fast}\n"
        f"    {d['gload2']} v[14:15], v[10:11], off\n"
        "    s_add_u32 s15, s15, 64\n"
        f"    {d['wait_vm'](0)}\n"
        f"{_emit_dot2_fma(d, 'v6', 'v12', 'v14')}\n"
        f"{_emit_dot2_fma(d, 'v6', 'v13', 'v15')}\n"
        "    s_branch .Ldot2_fast_check\n"
        ".Ldot2_tail_check:\n"
        "    s_cmp_lt_u32 s15, s14\n"
        "    s_cbranch_scc0 .Ldot2_reduce\n"
        f"    {d['add_u32']} v3, s15, v2\n"
        f"    v_cmp_lt_u32 {vcc}, v3, s14\n"
        f"    {d['saveexec']} {save_s}, {vcc}\n"
        "    v_lshlrev_b32 v4, 2, v3\n"
        "    v_mov_b32 v5, 0\n"
        f"{addr_a_tail}\n"
        f"    {d['gload1']} v12, v[10:11], off\n"
        f"{addr_x_tail}\n"
        f"    {d['gload1']} v14, v[10:11], off\n"
        f"    {d['wait_vm'](0)}\n"
        f"{_emit_dot2_fma(d, 'v6', 'v12', 'v14')}\n"
        f"    {d['mov_exec']} {exec_reg}, {save_s}\n"
        "    s_add_u32 s15, s15, 32\n"
        "    s_branch .Ldot2_tail_check\n"
        ".Ldot2_reduce:\n"
        "    // Register-resident 32-lane butterfly sum reduction (0 B LDS)\n"
        f"{reduce_stages}\n"
        f"    v_cmp_eq_u32 {vcc}, 0, v2\n"
        f"    {d['saveexec']} {save_s}, {vcc}\n"
        f"{addr_out}\n"
        f"    {d['gstore1']} v[10:11], v6, off\n"
        ".Ldot2_done:\n"
        "    s_endpgm\n"
        ".Ldot2_end:\n"
        "    .size chrono_asm_dot2_gemv_f16, .Ldot2_end-chrono_asm_dot2_gemv_f16\n\n"
        + _kd_block("chrono_asm_dot2_gemv_f16", kernarg_size=32, vgpr_count=16, sgpr_count=28, arch=arch)
    )

    meta_yaml = _metadata_kernel_yaml(
        name="chrono_asm_dot2_gemv_f16",
        args=[
            {".address_space": "global", ".offset": 0, ".size": 8, ".value_kind": "global_buffer"},
            {".address_space": "global", ".offset": 8, ".size": 8, ".value_kind": "global_buffer"},
            {".address_space": "global", ".offset": 16, ".size": 8, ".value_kind": "global_buffer"},
            {".offset": 24, ".size": 4, ".value_kind": "by_value"},
            {".offset": 28, ".size": 4, ".value_kind": "by_value"},
        ],
        kernarg_size=32,
        vgpr_count=16,
        sgpr_count=28,
        arch=arch,
        max_wg=256,
    )
    return code_and_kd, meta_yaml


def _bias_relu_vec4_text_and_kd(arch: str = "gfx1032") -> tuple[str, str]:
    """Emit `.text` + `.rodata` KD and metadata YAML for `chrono_asm_bias_relu_vec4_f32`."""
    d = _dialect(arch)
    vcc = d["vcc"]
    save_s = "s[12:13]" if d["is_cdna"] else "s12"

    addr_x = _emit_ptr_add_imm_stride(d, "v2", "v3", "v0", 4, "s4", "s5", "v12", "v13")
    addr_b = _emit_ptr_add_imm_stride(d, "v2", "v3", "v0", 4, "s6", "s7", "v12", "v13")
    addr_o = _emit_ptr_add_imm_stride(d, "v2", "v3", "v0", 4, "s8", "s9", "v12", "v13")

    code_and_kd = (
        ".text\n"
        ".globl chrono_asm_bias_relu_vec4_f32\n"
        ".p2align 8\n"
        ".type chrono_asm_bias_relu_vec4_f32,@function\n"
        "chrono_asm_bias_relu_vec4_f32:\n"
        "    // ABI: s[0:1]=kernarg (x, bias, out, num_vec4), s2=blockIdx.x, v0=threadIdx.x\n"
        f"    {d['sload4']} s[4:7], s[0:1], 0x0\n"
        f"    {d['sload2']} s[8:9], s[0:1], 0x10\n"
        f"    {d['sload1']} s10, s[0:1], 0x18\n"
        "    s_lshl_b32 s2, s2, 8\n"
        f"    {d['wait_km'](0)}\n"
        "    s_cmp_ge_u32 s2, s10\n"
        "    s_cbranch_scc1 .Lvec4_done\n"
        f"    {d['add_u32']} v0, s2, v0\n"
        f"    v_cmp_lt_u32 {vcc}, v0, s10\n"
        f"    {d['saveexec']} {save_s}, {vcc}\n"
        "    s_cbranch_execz .Lvec4_done\n"
        f"{addr_x}\n"
        f"    {d['gload4']} v[4:7], v[2:3], off\n"
        f"{addr_b}\n"
        f"    {d['gload4']} v[8:11], v[2:3], off\n"
        "    // Overlap &out[gid] address calc with both 128-bit loads in flight\n"
        f"{addr_o}\n"
        f"    {d['wait_vm'](0)}\n"
        "    v_add_f32 v4, v4, v8\n"
        "    v_add_f32 v5, v5, v9\n"
        "    v_add_f32 v6, v6, v10\n"
        "    v_add_f32 v7, v7, v11\n"
        "    v_max_f32 v4, 0, v4\n"
        "    v_max_f32 v5, 0, v5\n"
        "    v_max_f32 v6, 0, v6\n"
        "    v_max_f32 v7, 0, v7\n"
        f"    {d['gstore4']} v[2:3], v[4:7], off\n"
        ".Lvec4_done:\n"
        "    s_endpgm\n"
        ".Lvec4_end:\n"
        "    .size chrono_asm_bias_relu_vec4_f32, .Lvec4_end-chrono_asm_bias_relu_vec4_f32\n\n"
        + _kd_block("chrono_asm_bias_relu_vec4_f32", kernarg_size=28, vgpr_count=16, sgpr_count=24, arch=arch)
    )

    meta_yaml = _metadata_kernel_yaml(
        name="chrono_asm_bias_relu_vec4_f32",
        args=[
            {".address_space": "global", ".offset": 0, ".size": 8, ".value_kind": "global_buffer"},
            {".address_space": "global", ".offset": 8, ".size": 8, ".value_kind": "global_buffer"},
            {".address_space": "global", ".offset": 16, ".size": 8, ".value_kind": "global_buffer"},
            {".offset": 24, ".size": 4, ".value_kind": "by_value"},
        ],
        kernarg_size=28,
        vgpr_count=16,
        sgpr_count=24,
        arch=arch,
        max_wg=256,
    )
    return code_and_kd, meta_yaml


def emit_asm_fwht64_f32(arch: str = "gfx1032") -> AmdgpuAsmSpec:
    """Return hand-scheduled AMDGPU `.s` source for `chrono_asm_fwht64_f32`."""
    body, meta = _fwht64_text_and_kd(arch)
    return AmdgpuAsmSpec(
        name="chrono_asm_fwht64_f32",
        arch=arch,
        asm_source=body + "\n" + _wrap_metadata([meta], arch),
        vgpr_count=16,
        sgpr_count=24,
        lds_bytes=0,
        spill_bytes=0,
        wavefront_size=SUPPORTED_AMDGPU_TARGETS[arch]["wave"],
    )


def emit_asm_dot2_gemv_f16(arch: str = "gfx1032") -> AmdgpuAsmSpec:
    """Return hand-scheduled AMDGPU `.s` source for `chrono_asm_dot2_gemv_f16`."""
    body, meta = _dot2_gemv_text_and_kd(arch)
    return AmdgpuAsmSpec(
        name="chrono_asm_dot2_gemv_f16",
        arch=arch,
        asm_source=body + "\n" + _wrap_metadata([meta], arch),
        vgpr_count=16,
        sgpr_count=28,
        lds_bytes=0,
        spill_bytes=0,
        wavefront_size=SUPPORTED_AMDGPU_TARGETS[arch]["wave"],
    )


def emit_asm_bias_relu_vec4_f32(arch: str = "gfx1032") -> AmdgpuAsmSpec:
    """Return hand-scheduled AMDGPU `.s` source for `chrono_asm_bias_relu_vec4_f32`."""
    body, meta = _bias_relu_vec4_text_and_kd(arch)
    return AmdgpuAsmSpec(
        name="chrono_asm_bias_relu_vec4_f32",
        arch=arch,
        asm_source=body + "\n" + _wrap_metadata([meta], arch),
        vgpr_count=16,
        sgpr_count=24,
        lds_bytes=0,
        spill_bytes=0,
        wavefront_size=SUPPORTED_AMDGPU_TARGETS[arch]["wave"],
    )


def build_amdgpu_asm_suite_hsaco(arch: str = "gfx1032") -> bytes:
    """Assemble all 3 hand-scheduled AMDGPU kernels into one `.hsaco` image."""
    b1, m1 = _fwht64_text_and_kd(arch)
    b2, m2 = _dot2_gemv_text_and_kd(arch)
    b3, m3 = _bias_relu_vec4_text_and_kd(arch)
    full_asm = b1 + "\n" + b2 + "\n" + b3 + "\n" + _wrap_metadata([m1, m2, m3], arch)
    return assemble_amdgpu_hsaco(full_asm, arch=arch)


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Functions
# ---------------------------------------------------------------------------

def ref_fwht64_f32(x: np.ndarray, normalize: bool = True) -> np.ndarray:
    """Exact 6-stage Walsh-Hadamard transform over the last axis of width 64."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.shape[-1] != 64:
        raise ValueError(f"Expected last dimension == 64, got {arr.shape}")
    out = arr.reshape(-1, 64).copy()
    step = 1
    while step < 64:
        v = out.reshape(-1, 64 // (2 * step), 2, step)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        step <<= 1
    if normalize:
        out = out * np.float32(0.125)
    return out.reshape(arr.shape)


def ref_dot2_gemv_f16(a_f16: np.ndarray, x_f16: np.ndarray) -> np.ndarray:
    """FP32-accumulated reference GEMV matching `chrono_asm_dot2_gemv_f16`."""
    a32 = np.asarray(a_f16, dtype=np.float16).astype(np.float32)
    x32 = np.asarray(x_f16, dtype=np.float16).astype(np.float32)
    return (a32 @ x32).astype(np.float32)


def ref_bias_relu_vec4_f32(x: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Exact FP32 reference matching `chrono_asm_bias_relu_vec4_f32`."""
    xx = np.ascontiguousarray(x, dtype=np.float32)
    bb = np.ascontiguousarray(bias, dtype=np.float32)
    return np.maximum(np.float32(0.0), xx + bb).astype(np.float32)


# ---------------------------------------------------------------------------
# Direct ctypes AMDGPU HIP6 In-Memory `.hsaco` Runner (`amdhip64_6.dll` ONLY!)
# ---------------------------------------------------------------------------

_HIP_MEMCPY_H2D = 1
_HIP_MEMCPY_D2H = 2


class AmdgpuIsaRunner:
    """Lightweight ctypes runner loading raw `.hsaco` bytes directly via HIP 6.x.

    Strictly loads `C:\\Windows\\System32\\amdhip64_6.dll` on Windows (or
    `libamdhip64.so` on Linux) — zero C++ compiler or PyTorch dependency.
    """

    def __init__(self, target_arch: str | None = "gfx1032", device_index: int | None = None) -> None:
        self._hip = self._load_hip_library()
        self._bind_prototypes()
        self._modules: list[ctypes.c_void_p] = []
        self._allocs: list[ctypes.c_void_p] = []
        self._stream = ctypes.c_void_p(0)

        self._check(self._hip.hipInit(0), "hipInit")
        cnt = ctypes.c_int(0)
        self._check(self._hip.hipGetDeviceCount(ctypes.byref(cnt)), "hipGetDeviceCount")
        if cnt.value <= 0:
            raise RuntimeError("No AMD HIP devices available")

        self.device_index, self.device_name, self.arch_name = self._select_device(
            cnt.value, target_arch=target_arch, requested_index=device_index
        )
        self._check(self._hip.hipSetDevice(self.device_index), "hipSetDevice")
        self._check(self._hip.hipStreamCreate(ctypes.byref(self._stream)), "hipStreamCreate")

    @staticmethod
    def _load_hip_library() -> ctypes.CDLL:
        if sys.platform == "win32":
            candidates = [r"C:\Windows\System32\amdhip64_6.dll", "amdhip64_6.dll"]
        else:
            candidates = ["libamdhip64.so", "libamdhip64.so.6", "/opt/rocm/lib/libamdhip64.so"]
        last_err: Exception | None = None
        for cand in candidates:
            try:
                return ctypes.CDLL(cand)
            except OSError as exc:
                last_err = exc
        raise RuntimeError(f"Failed to load AMD HIP 6.x runtime ({candidates}): {last_err}")

    def _bind_prototypes(self) -> None:
        h = self._hip
        h.hipInit.argtypes = [ctypes.c_uint]
        h.hipInit.restype = ctypes.c_int
        h.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        h.hipGetDeviceCount.restype = ctypes.c_int
        h.hipSetDevice.argtypes = [ctypes.c_int]
        h.hipSetDevice.restype = ctypes.c_int
        self._get_props = getattr(h, "hipGetDevicePropertiesR0600", None) or h.hipGetDeviceProperties
        self._get_props.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._get_props.restype = ctypes.c_int
        h.hipStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        h.hipStreamCreate.restype = ctypes.c_int
        h.hipStreamDestroy.argtypes = [ctypes.c_void_p]
        h.hipStreamDestroy.restype = ctypes.c_int
        h.hipStreamSynchronize.argtypes = [ctypes.c_void_p]
        h.hipStreamSynchronize.restype = ctypes.c_int
        h.hipModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        h.hipModuleLoadData.restype = ctypes.c_int
        h.hipModuleUnload.argtypes = [ctypes.c_void_p]
        h.hipModuleUnload.restype = ctypes.c_int
        h.hipModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        h.hipModuleGetFunction.restype = ctypes.c_int
        h.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        h.hipMalloc.restype = ctypes.c_int
        h.hipFree.argtypes = [ctypes.c_void_p]
        h.hipFree.restype = ctypes.c_int
        h.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        h.hipMemcpy.restype = ctypes.c_int
        h.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        h.hipModuleLaunchKernel.restype = ctypes.c_int

    @staticmethod
    def _check(rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"HIP call `{op}` failed with error code {rc}")

    def _probe_device(self, idx: int) -> tuple[str, str]:
        buf = ctypes.create_string_buffer(4096)
        self._check(self._get_props(buf, idx), "hipGetDeviceProperties")
        name = buf.value.decode("utf-8", errors="replace")
        raw = buf.raw
        arch = ""
        p = raw.find(b"gfx")
        if p >= 0:
            end = raw.find(b"\x00", p)
            arch = raw[p:end].decode("ascii", errors="replace").split(":")[0]
        return name, arch

    def _select_device(
        self, count: int, target_arch: str | None, requested_index: int | None
    ) -> tuple[int, str, str]:
        if requested_index is not None:
            name, arch = self._probe_device(requested_index)
            return requested_index, name, arch
        first_info: tuple[int, str, str] | None = None
        for idx in range(count):
            name, arch = self._probe_device(idx)
            if first_info is None:
                first_info = (idx, name, arch)
            if target_arch and arch == target_arch:
                return idx, name, arch
        assert first_info is not None
        return first_info

    def load_hsaco_bytes(self, hsaco_bytes: bytes) -> ctypes.c_void_p:
        """Load raw ELF64 `.hsaco` bytes directly from memory via `hipModuleLoadData`."""
        buf = ctypes.create_string_buffer(hsaco_bytes, len(hsaco_bytes))
        mod = ctypes.c_void_p(0)
        self._check(self._hip.hipModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p)), "hipModuleLoadData")
        self._modules.append(mod)
        return mod

    def get_function(self, module: ctypes.c_void_p, kernel_name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p(0)
        self._check(
            self._hip.hipModuleGetFunction(ctypes.byref(fn), module, kernel_name.encode("ascii")),
            f"hipModuleGetFunction({kernel_name})",
        )
        return fn

    def alloc_bytes(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p(0)
        self._check(self._hip.hipMalloc(ctypes.byref(ptr), max(1, int(nbytes))), "hipMalloc")
        self._allocs.append(ptr)
        return ptr

    def upload(self, arr: np.ndarray) -> ctypes.c_void_p:
        contig = np.ascontiguousarray(arr)
        ptr = self.alloc_bytes(contig.nbytes)
        self._check(
            self._hip.hipMemcpy(ptr, ctypes.c_void_p(contig.ctypes.data), contig.nbytes, _HIP_MEMCPY_H2D),
            "hipMemcpy(H2D)",
        )
        return ptr

    def download(self, dev_ptr: ctypes.c_void_p, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        self._check(
            self._hip.hipMemcpy(ctypes.c_void_p(out.ctypes.data), dev_ptr, out.nbytes, _HIP_MEMCPY_D2H),
            "hipMemcpy(D2H)",
        )
        return out

    def free(self, dev_ptr: ctypes.c_void_p) -> None:
        if dev_ptr and dev_ptr.value:
            self._hip.hipFree(dev_ptr)
            self._allocs = [p for p in self._allocs if p.value != dev_ptr.value]

    def launch(
        self,
        fn: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: Sequence[ctypes._SimpleCData],
        smem_bytes: int = 0,
    ) -> None:
        """Launch a loaded HIP kernel function and synchronize the stream."""
        c_args = list(args)
        ptr_arr = (ctypes.c_void_p * len(c_args))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in c_args))
        self._check(
            self._hip.hipModuleLaunchKernel(
                fn,
                int(grid[0]),
                int(grid[1]),
                int(grid[2]),
                int(block[0]),
                int(block[1]),
                int(block[2]),
                int(smem_bytes),
                self._stream,
                ptr_arr,
                None,
            ),
            "hipModuleLaunchKernel",
        )
        self._check(self._hip.hipStreamSynchronize(self._stream), "hipStreamSynchronize")

    def close(self) -> None:
        for ptr in reversed(self._allocs):
            if ptr and ptr.value:
                self._hip.hipFree(ptr)
        self._allocs.clear()
        for mod in reversed(self._modules):
            if mod and mod.value:
                self._hip.hipModuleUnload(mod)
        self._modules.clear()
        if self._stream and self._stream.value:
            self._hip.hipStreamDestroy(self._stream)
            self._stream = ctypes.c_void_p(0)

    def __enter__(self) -> AmdgpuIsaRunner:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
