"""Pure-Python RDNA2 (`gfx1032`) Machine-Code Assembler & ELF64 `.hsaco` Emitter.

License: MITNC-1.0 (Chrono Project).

Emits directly executable AMD RDNA2 (GFX10.3 / Wave32) GPU machine code,
64-byte `amdhsa_kernel_descriptor_t` descriptors, AMDGPU Code Object V5
MsgPack metadata (`NT_AMDGPU_METADATA`), and complete ELF64 `.hsaco` images
(with `.note`, `.dynsym`, `.gnu.hash`, `.hash`, `.dynstr`, `.rodata`, `.text`,
and `.dynamic`) in 100% pure Python — ZERO external compiler, assembler, or
linker binaries required!

Verified against ROCm/HIP 6.x (`amdhip64_6.dll`) `hipModuleLoadData` on
AMD Radeon RX 6800S (`gfx1032`) with `0 B` register spills.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import struct
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# AMDGPU ELF64 & RDNA2 Architectural Constants
# ---------------------------------------------------------------------------

EM_AMDGPU = 0xE0
ET_DYN = 3
ELFOSABI_AMDGPU_HSA = 0x40
ELFABIVERSION_AMDGPU_HSA_V5 = 0x04

EF_AMDGPU_MACH_MAP: dict[str, int] = {
    "gfx1030": 0x36,
    "gfx1031": 0x37,
    "gfx1032": 0x38,
    "gfx1034": 0x3E,
    "gfx1035": 0x3D,
    "gfx1036": 0x45,
}

# Program Header types & flags
PT_LOAD = 1
PT_DYNAMIC = 2
PT_NOTE = 4
PT_PHDR = 6
PT_GNU_STACK = 0x6474E551
PT_GNU_RELRO = 0x6474E552

PF_X = 0x1
PF_W = 0x2
PF_R = 0x4

# Section Header types & flags
SHT_NULL = 0
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_HASH = 5
SHT_DYNAMIC = 6
SHT_NOTE = 7
SHT_NOBITS = 8
SHT_DYNSYM = 11
SHT_GNU_HASH = 0x6FFFFFF6

SHF_WRITE = 0x1
SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4

# Dynamic table tags
DT_NULL = 0
DT_HASH = 4
DT_STRTAB = 5
DT_SYMTAB = 6
DT_STRSZ = 10
DT_SYMENT = 11
DT_GNU_HASH = 0x6FFFFEF5

# Symbol binding / type / visibility
STB_GLOBAL = 1
STT_OBJECT = 1
STT_FUNC = 2
STV_DEFAULT = 0
STV_PROTECTED = 3

NT_AMDGPU_METADATA = 32

# RDNA2 Special Operand Encodings (GFX10 ISA)
SGPR_VCC_LO = 106
SGPR_VCC_HI = 107
SGPR_M0 = 124
SGPR_NULL = 125
SGPR_EXEC_LO = 126
SGPR_EXEC_HI = 127
SRC_LITERAL = 255


def s_reg(idx: int) -> int:
    """Encode an SGPR operand (`s0..s105`) for RDNA2 scalar/vector slots."""
    if not (0 <= idx <= 105):
        raise ValueError(f"SGPR index out of range [0, 105]: {idx}")
    return idx


def v_reg(idx: int) -> int:
    """Encode a VGPR operand (`v0..v255`) for 9-bit `src0`/`VOP3` operand slots."""
    if not (0 <= idx <= 255):
        raise ValueError(f"VGPR index out of range [0, 255]: {idx}")
    return 256 + idx


def imm_int(val: int) -> int:
    """Encode a RDNA2 inline integer constant (`-16..64`)."""
    if 0 <= val <= 64:
        return 128 + val
    if -16 <= val <= -1:
        return 192 + (-val)
    raise ValueError(f"Inline integer constant out of range [-16, 64]: {val}")


def imm_f32(val: float) -> int:
    """Encode a RDNA2 inline FP32 constant (`0.0, ±0.5, ±1.0, ±2.0, ±4.0`)."""
    table = {
        0.0: 128,
        0.5: 240,
        -0.5: 241,
        1.0: 242,
        -1.0: 243,
        2.0: 244,
        -2.0: 245,
        4.0: 246,
        -4.0: 247,
    }
    if val not in table:
        raise ValueError(f"Unsupported inline float constant: {val}")
    return table[val]


# ---------------------------------------------------------------------------
# Pure-Python MsgPack Encoder (AMDGPU Metadata V3 / Code Object V5)
# ---------------------------------------------------------------------------

def encode_msgpack(obj: Any) -> bytes:
    """Encode Python primitives (`dict`, `list`, `str`, `int`, `bool`, `None`) to MsgPack."""
    out = bytearray()

    def _pack(v: Any) -> None:
        if v is None:
            out.append(0xC0)
        elif isinstance(v, bool):
            out.append(0xC3 if v else 0xC2)
        elif isinstance(v, int):
            if 0 <= v <= 0x7F:
                out.append(v)
            elif -32 <= v < 0:
                out.append(v & 0xFF)
            elif 0 <= v <= 0xFF:
                out.extend((0xCC, v))
            elif 0 <= v <= 0xFFFF:
                out.append(0xCD)
                out.extend(struct.pack(">H", v))
            elif 0 <= v <= 0xFFFFFFFF:
                out.append(0xCE)
                out.extend(struct.pack(">I", v))
            elif 0 <= v <= 0xFFFFFFFFFFFFFFFF:
                out.append(0xCF)
                out.extend(struct.pack(">Q", v))
            elif -128 <= v < 0:
                out.append(0xD0)
                out.extend(struct.pack(">b", v))
            elif -32768 <= v < 0:
                out.append(0xD1)
                out.extend(struct.pack(">h", v))
            elif -2147483648 <= v < 0:
                out.append(0xD2)
                out.extend(struct.pack(">i", v))
            else:
                out.append(0xD3)
                out.extend(struct.pack(">q", v))
        elif isinstance(v, float):
            out.append(0xCA)
            out.extend(struct.pack(">f", v))
        elif isinstance(v, str):
            raw = v.encode("utf-8")
            n = len(raw)
            if n <= 31:
                out.append(0xA0 | n)
            elif n <= 0xFF:
                out.extend((0xD9, n))
            elif n <= 0xFFFF:
                out.append(0xDA)
                out.extend(struct.pack(">H", n))
            else:
                out.append(0xDB)
                out.extend(struct.pack(">I", n))
            out.extend(raw)
        elif isinstance(v, (bytes, bytearray)):
            n = len(v)
            if n <= 0xFF:
                out.extend((0xC4, n))
            elif n <= 0xFFFF:
                out.append(0xC5)
                out.extend(struct.pack(">H", n))
            else:
                out.append(0xC6)
                out.extend(struct.pack(">I", n))
            out.extend(v)
        elif isinstance(v, (list, tuple)):
            n = len(v)
            if n <= 15:
                out.append(0x90 | n)
            elif n <= 0xFFFF:
                out.append(0xDC)
                out.extend(struct.pack(">H", n))
            else:
                out.append(0xDD)
                out.extend(struct.pack(">I", n))
            for item in v:
                _pack(item)
        elif isinstance(v, dict):
            n = len(v)
            if n <= 15:
                out.append(0x80 | n)
            elif n <= 0xFFFF:
                out.append(0xDE)
                out.extend(struct.pack(">H", n))
            else:
                out.append(0xDF)
                out.extend(struct.pack(">I", n))
            for k, val in v.items():
                _pack(k)
                _pack(val)
        else:
            raise TypeError(f"Unsupported MsgPack value type: {type(v)!r}")

    _pack(obj)
    return bytes(out)


# ---------------------------------------------------------------------------
# Pure-Python RDNA2 (GFX10.3 / Wave32) Instruction Binary Encoder
# ---------------------------------------------------------------------------

class Rdna2Assembler:
    """Bit-exact RDNA2 (`gfx1032`) Wave32 binary machine-code assembler.

    Supports forward/backward symbolic branch labels and encodes SMEM, SOPP,
    SOPC, SOP1, SOP2, VOP1, VOP2, VOP3/VOP3b, and FLAT/GLOBAL instructions
    directly into little-endian 32-bit instruction words.
    """

    def __init__(self) -> None:
        self._words: list[int] = []
        self._labels: dict[str, int] = {}
        self._fixups: list[tuple[int, int, str]] = []  # (word_idx, sopp_base_word, label)

    @property
    def byte_offset(self) -> int:
        return len(self._words) * 4

    def _emit32(self, w: int) -> None:
        self._words.append(w & 0xFFFFFFFF)

    def _emit64(self, dw0: int, dw1: int) -> None:
        self._words.append(dw0 & 0xFFFFFFFF)
        self._words.append(dw1 & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        """Bind a symbolic jump target at the current instruction position."""
        if name in self._labels:
            raise ValueError(f"Duplicate label: {name}")
        self._labels[name] = len(self._words)

    def finalize(self) -> bytes:
        """Resolve all symbolic branch offsets and return raw little-endian bytes."""
        words = list(self._words)
        for idx, base_word, target_name in self._fixups:
            if target_name not in self._labels:
                raise KeyError(f"Unresolved branch label: {target_name}")
            target_idx = self._labels[target_name]
            # RDNA2 SOPP branch offset: signed 16-bit DWORD delta from PC + 4
            delta = target_idx - (idx + 1)
            if not (-32768 <= delta <= 32767):
                raise ValueError(f"Branch delta out of int16 range for {target_name}: {delta}")
            words[idx] = (base_word & 0xFFFF0000) | (delta & 0xFFFF)
        return struct.pack(f"<{len(words)}I", *words)

    # --- SMEM (64-bit) ---
    def _smem_load(self, op: int, sdata: int, sbase: int, offset: int = 0, glc: int = 0, dlc: int = 0) -> None:
        if sbase & 1:
            raise ValueError(f"SMEM sbase must be even SGPR pair: s{sbase}")
        dw0 = (
            (0x3D << 26)
            | ((op & 0xFF) << 18)
            | ((glc & 1) << 16)
            | ((dlc & 1) << 14)
            | ((sdata & 0x7F) << 6)
            | ((sbase >> 1) & 0x3F)
        )
        dw1 = (SGPR_NULL << 25) | (offset & 0x1FFFFF)
        self._emit64(dw0, dw1)

    def s_load_dword(self, sdata: int, sbase: int, offset: int = 0) -> None:
        self._smem_load(0, sdata, sbase, offset)

    def s_load_dwordx2(self, sdata: int, sbase: int, offset: int = 0) -> None:
        self._smem_load(1, sdata, sbase, offset)

    def s_load_dwordx4(self, sdata: int, sbase: int, offset: int = 0) -> None:
        self._smem_load(2, sdata, sbase, offset)

    # --- SOPP (32-bit) ---
    def _sopp(self, op: int, simm16: int = 0) -> None:
        self._emit32((0x17F << 23) | ((op & 0x7F) << 16) | (simm16 & 0xFFFF))

    def _sopp_branch(self, op: int, label_name: str) -> None:
        base = (0x17F << 23) | ((op & 0x7F) << 16)
        self._fixups.append((len(self._words), base, label_name))
        self._emit32(base)

    def s_nop(self, count: int = 0) -> None:
        self._sopp(0, count & 0xF)

    def s_endpgm(self) -> None:
        self._sopp(1, 0)

    def s_barrier(self) -> None:
        self._sopp(10, 0)

    def s_branch(self, label_name: str) -> None:
        self._sopp_branch(2, label_name)

    def s_cbranch_scc0(self, label_name: str) -> None:
        self._sopp_branch(4, label_name)

    def s_cbranch_scc1(self, label_name: str) -> None:
        self._sopp_branch(5, label_name)

    def s_cbranch_vccz(self, label_name: str) -> None:
        self._sopp_branch(6, label_name)

    def s_cbranch_vccnz(self, label_name: str) -> None:
        self._sopp_branch(7, label_name)

    def s_cbranch_execz(self, label_name: str) -> None:
        self._sopp_branch(8, label_name)

    def s_cbranch_execnz(self, label_name: str) -> None:
        self._sopp_branch(9, label_name)

    def s_waitcnt(self, vmcnt: int = 0x3F, expcnt: int = 0x7, lgkmcnt: int = 0x3F) -> None:
        """Encode RDNA2 (GFX10) `s_waitcnt` bitfields (`vmcnt[5:4]` at [15:14])."""
        imm16 = (
            ((vmcnt & 0x30) << 10)
            | ((lgkmcnt & 0x3F) << 8)
            | ((expcnt & 0x7) << 4)
            | (vmcnt & 0xF)
        )
        self._sopp(12, imm16)

    # --- SOPC (32-bit) ---
    def _sopc(self, op: int, ssrc0: int, ssrc1: int) -> None:
        self._emit32((0x17E << 23) | ((op & 0x7F) << 16) | ((ssrc1 & 0xFF) << 8) | (ssrc0 & 0xFF))

    def s_cmp_eq_u32(self, ssrc0: int, ssrc1: int) -> None:
        self._sopc(6, ssrc0, ssrc1)

    def s_cmp_lg_u32(self, ssrc0: int, ssrc1: int) -> None:
        self._sopc(7, ssrc0, ssrc1)

    def s_cmp_gt_u32(self, ssrc0: int, ssrc1: int) -> None:
        self._sopc(8, ssrc0, ssrc1)

    def s_cmp_ge_u32(self, ssrc0: int, ssrc1: int) -> None:
        self._sopc(9, ssrc0, ssrc1)

    def s_cmp_lt_u32(self, ssrc0: int, ssrc1: int) -> None:
        self._sopc(10, ssrc0, ssrc1)

    def s_cmp_le_u32(self, ssrc0: int, ssrc1: int) -> None:
        self._sopc(11, ssrc0, ssrc1)

    # --- SOP1 (32-bit + optional literal) ---
    def _sop1(self, op: int, sdst: int, ssrc0: int, literal: int | None = None) -> None:
        self._emit32((0x17D << 23) | ((sdst & 0x7F) << 16) | ((op & 0xFF) << 8) | (ssrc0 & 0xFF))
        if literal is not None:
            self._emit32(literal)

    def s_mov_b32(self, sdst: int, ssrc0: int, literal: int | None = None) -> None:
        self._sop1(3, sdst, ssrc0, literal)

    def s_and_saveexec_b32(self, sdst: int, ssrc0: int) -> None:
        self._sop1(0x3C, sdst, ssrc0)

    # --- SOP2 (32-bit + optional literal) ---
    def _sop2(self, op: int, sdst: int, ssrc0: int, ssrc1: int, literal: int | None = None) -> None:
        self._emit32(
            (0x2 << 30)
            | ((op & 0x7F) << 23)
            | ((sdst & 0x7F) << 16)
            | ((ssrc1 & 0xFF) << 8)
            | (ssrc0 & 0xFF)
        )
        if literal is not None:
            self._emit32(literal)

    def s_add_u32(self, sdst: int, ssrc0: int, ssrc1: int) -> None:
        self._sop2(0, sdst, ssrc0, ssrc1)

    def s_sub_u32(self, sdst: int, ssrc0: int, ssrc1: int) -> None:
        self._sop2(1, sdst, ssrc0, ssrc1)

    def s_and_b32(self, sdst: int, ssrc0: int, ssrc1: int, literal: int | None = None) -> None:
        self._sop2(14, sdst, ssrc0, ssrc1, literal)

    def s_or_b32(self, sdst: int, ssrc0: int, ssrc1: int, literal: int | None = None) -> None:
        self._sop2(16, sdst, ssrc0, ssrc1, literal)

    def s_xor_b32(self, sdst: int, ssrc0: int, ssrc1: int, literal: int | None = None) -> None:
        self._sop2(18, sdst, ssrc0, ssrc1, literal)

    def s_andn2_b32(self, sdst: int, ssrc0: int, ssrc1: int) -> None:
        self._sop2(20, sdst, ssrc0, ssrc1)

    def s_lshl_b32(self, sdst: int, ssrc0: int, ssrc1: int) -> None:
        self._sop2(30, sdst, ssrc0, ssrc1)

    def s_lshr_b32(self, sdst: int, ssrc0: int, ssrc1: int) -> None:
        self._sop2(32, sdst, ssrc0, ssrc1)

    def s_mul_i32(self, sdst: int, ssrc0: int, ssrc1: int) -> None:
        self._sop2(38, sdst, ssrc0, ssrc1)

    # --- VOP1 (32-bit + optional literal) ---
    def _vop1(self, op: int, vdst: int, src0: int, literal: int | None = None) -> None:
        self._emit32((0x3F << 25) | ((vdst & 0xFF) << 17) | ((op & 0xFF) << 9) | (src0 & 0x1FF))
        if literal is not None:
            self._emit32(literal)

    def v_mov_b32(self, vdst: int, src0: int, literal: int | None = None) -> None:
        self._vop1(1, vdst, src0, literal)

    def v_readfirstlane_b32(self, sdst: int, vsrc0: int) -> None:
        self._vop1(2, sdst, v_reg(vsrc0) if vsrc0 < 256 else vsrc0)

    def v_cvt_f32_i32(self, vdst: int, src0: int) -> None:
        self._vop1(5, vdst, src0)

    def v_cvt_f32_u32(self, vdst: int, src0: int) -> None:
        self._vop1(6, vdst, src0)

    def v_cvt_u32_f32(self, vdst: int, src0: int) -> None:
        self._vop1(7, vdst, src0)

    def v_cvt_i32_f32(self, vdst: int, src0: int) -> None:
        self._vop1(8, vdst, src0)

    def v_cvt_f16_f32(self, vdst: int, src0: int) -> None:
        """Convert FP32 -> IEEE-754 FP16 in low 16 bits (`v_cvt_f16_f32_e32`)."""
        self._vop1(0x0A, vdst, src0)

    def v_cvt_f32_f16(self, vdst: int, src0: int) -> None:
        """Convert IEEE-754 FP16 (low 16 bits) -> FP32 (`v_cvt_f32_f16_e32`)."""
        self._vop1(0x0B, vdst, src0)

    def v_exp_f32(self, vdst: int, src0: int) -> None:
        """Base-2 exponential `2^src0` (`v_exp_f32_e32`)."""
        self._vop1(0x25, vdst, src0)

    def v_log_f32(self, vdst: int, src0: int) -> None:
        """Base-2 logarithm `log2(src0)` (`v_log_f32_e32`)."""
        self._vop1(0x27, vdst, src0)

    def v_rcp_f32(self, vdst: int, src0: int) -> None:
        """Reciprocal `1.0 / src0` (`v_rcp_f32_e32`)."""
        self._vop1(0x2A, vdst, src0)

    def v_rsq_f32(self, vdst: int, src0: int) -> None:
        """Reciprocal square root `1.0 / sqrt(src0)` (`v_rsq_f32_e32`)."""
        self._vop1(0x2E, vdst, src0)

    def v_sqrt_f32(self, vdst: int, src0: int) -> None:
        """Hardware square root `sqrt(src0)` (`v_sqrt_f32_e32`, verified vs hiprtc gfx1032)."""
        self._vop1(0x33, vdst, src0)

    def v_sin_f32(self, vdst: int, src0: int) -> None:
        """Hardware sine `sin(2*pi*src0)` (`v_sin_f32_e32`, verified vs hiprtc gfx1032)."""
        self._vop1(0x35, vdst, src0)

    def v_cos_f32(self, vdst: int, src0: int) -> None:
        """Hardware cosine `cos(2*pi*src0)` (`v_cos_f32_e32`, verified vs hiprtc gfx1032)."""
        self._vop1(0x36, vdst, src0)

    def v_not_b32(self, vdst: int, src0: int) -> None:
        self._vop1(0x37, vdst, src0)

    # --- VOP2 (32-bit + optional literal) ---
    def _vop2(self, op: int, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._emit32(((op & 0x3F) << 25) | ((vdst & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF))
        if literal is not None:
            self._emit32(literal)

    def v_cndmask_b32(self, vdst: int, src0: int, vsrc1: int) -> None:
        self._vop2(1, vdst, src0, vsrc1)

    def v_dot2c_f32_f16(self, vdst: int, src0: int, vsrc1: int) -> None:
        self._vop2(2, vdst, src0, vsrc1)

    def v_add_f32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(3, vdst, src0, vsrc1, literal)

    def v_sub_f32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(4, vdst, src0, vsrc1, literal)

    def v_subrev_f32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(5, vdst, src0, vsrc1, literal)

    def v_mul_f32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(8, vdst, src0, vsrc1, literal)

    def v_min_f32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(15, vdst, src0, vsrc1, literal)

    def v_max_f32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(16, vdst, src0, vsrc1, literal)

    def v_lshrrev_b32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(22, vdst, src0, vsrc1, literal)

    def v_ashrrev_i32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        """Arithmetic signed right shift `vsrc1 >> src0` (`v_ashrrev_i32_e32`, verified vs hiprtc gfx1032)."""
        self._vop2(24, vdst, src0, vsrc1, literal)

    def v_lshlrev_b32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(26, vdst, src0, vsrc1, literal)

    def v_and_b32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(27, vdst, src0, vsrc1, literal)

    def v_or_b32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(28, vdst, src0, vsrc1, literal)

    def v_xor_b32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(29, vdst, src0, vsrc1, literal)

    def v_add_nc_u32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(37, vdst, src0, vsrc1, literal)

    def v_sub_nc_u32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(38, vdst, src0, vsrc1, literal)

    def v_subrev_nc_u32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(39, vdst, src0, vsrc1, literal)

    def v_add_co_ci_u32(self, vdst: int, src0: int, vsrc1: int) -> None:
        """VOP2 `v_add_co_ci_u32_e32 vdst, vcc_lo, src0, vsrc1, vcc_lo`."""
        self._vop2(40, vdst, src0, vsrc1)

    def v_fmac_f32(self, vdst: int, src0: int, vsrc1: int, literal: int | None = None) -> None:
        self._vop2(43, vdst, src0, vsrc1, literal)

    # --- VOP3 / VOP3b (64-bit) ---
    def _vop3(
        self,
        op: int,
        vdst: int,
        src0: int,
        src1: int,
        src2: int = 0,
        sdst: int = 0,
        neg_mask: int = 0,
    ) -> None:
        dw0 = (0x35 << 26) | ((op & 0x3FF) << 16) | ((sdst & 0x7F) << 8) | (vdst & 0xFF)
        dw1 = ((neg_mask & 0x7) << 29) | ((src2 & 0x1FF) << 18) | ((src1 & 0x1FF) << 9) | (src0 & 0x1FF)
        self._emit64(dw0, dw1)

    def v_cmp_lt_f32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x001, sdst, src0, src1, 0, 0)

    def v_cmp_eq_f32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x002, sdst, src0, src1, 0, 0)

    def v_cmp_le_f32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x003, sdst, src0, src1, 0, 0)

    def v_cmp_gt_f32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x004, sdst, src0, src1, 0, 0)

    def v_cmp_ge_f32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x006, sdst, src0, src1, 0, 0)

    def v_cmp_neq_f32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x00D, sdst, src0, src1, 0, 0)

    def v_cmp_lt_i32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x081, sdst, src0, src1, 0, 0)

    def v_cmp_eq_i32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x082, sdst, src0, src1, 0, 0)

    def v_cmp_le_i32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x083, sdst, src0, src1, 0, 0)

    def v_cmp_gt_i32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x084, sdst, src0, src1, 0, 0)

    def v_cmp_ne_i32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x085, sdst, src0, src1, 0, 0)

    def v_cmp_ge_i32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x086, sdst, src0, src1, 0, 0)

    def v_cmp_lt_u32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x0C1, sdst, src0, src1, 0, 0)

    def v_cmp_eq_u32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x0C2, sdst, src0, src1, 0, 0)

    def v_cmp_le_u32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x0C3, sdst, src0, src1, 0, 0)

    def v_cmp_gt_u32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x0C4, sdst, src0, src1, 0, 0)

    def v_cmp_ne_u32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x0C5, sdst, src0, src1, 0, 0)

    def v_cmp_ge_u32_e64(self, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x0C6, sdst, src0, src1, 0, 0)

    def v_cndmask_b32_e64(self, vdst: int, src0: int, src1: int, ssrc2: int) -> None:
        """Select `src1` when predicate bit in `ssrc2` is 1, else `src0`."""
        self._vop3(0x101, vdst, src0, src1, ssrc2, 0)

    def v_add_co_u32(self, vdst: int, sdst: int, src0: int, src1: int) -> None:
        self._vop3(0x30F, vdst, src0, src1, 0, sdst)

    def v_add_co_ci_u32_e64(self, vdst: int, sdst: int, src0: int, src1: int, carry_in: int = SGPR_VCC_LO) -> None:
        self._vop3(0x128, vdst, src0, src1, carry_in, sdst)

    def v_fma_f32(self, vdst: int, src0: int, src1: int, src2: int, neg_mask: int = 0) -> None:
        self._vop3(0x14B, vdst, src0, src1, src2, 0, neg_mask=neg_mask)

    def v_mul_lo_u32(self, vdst: int, src0: int, src1: int) -> None:
        self._vop3(0x169, vdst, src0, src1, 0, 0)

    def v_mad_u64_u32(self, vdst_pair: int, sdst: int, src0: int, src1: int, src2_pair: int) -> None:
        self._vop3(0x176, vdst_pair, src0, src1, src2_pair, sdst)

    def v_readlane_b32(self, sdst: int, vsrc0: int, lane: int) -> None:
        self._vop3(0x360, sdst, v_reg(vsrc0) if vsrc0 < 256 else vsrc0, lane, 0, 0)

    def v_writelane_b32(self, vdst: int, ssrc0: int, lane: int) -> None:
        self._vop3(0x361, vdst, ssrc0, lane, 0, 0)

    def v_mbcnt_lo_u32_b32(self, vdst: int, src0: int, src1: int) -> None:
        self._vop3(0x365, vdst, src0, src1, 0, 0)

    # --- DS Wave32 Register Shuffle & LDS Memory Ops (Verified vs llvm-mc gfx1032) ---
    def ds_read_b32(self, vdst: int, vaddr: int, offset: int = 0) -> None:
        """Read 32-bit word from LDS (`ds_read_b32 vdst, vaddr offset:imm16`)."""
        dw0 = 0xD8D80000 | (offset & 0xFFFF)
        dw1 = ((vdst & 0xFF) << 24) | (vaddr & 0xFF)
        self._emit64(dw0, dw1)

    def ds_write_b32(self, vaddr: int, vdata: int, offset: int = 0) -> None:
        """Write 32-bit word to LDS (`ds_write_b32 vaddr, vdata offset:imm16`)."""
        dw0 = 0xD8340000 | (offset & 0xFFFF)
        dw1 = ((vdata & 0xFF) << 8) | (vaddr & 0xFF)
        self._emit64(dw0, dw1)

    def ds_read_b64(self, vdst_pair: int, vaddr: int, offset: int = 0) -> None:
        """Read 64-bit pair from LDS (`ds_read_b64 v[d:d+1], vaddr offset:imm16`, verified vs hiprtc)."""
        dw0 = 0xD9D80000 | (offset & 0xFFFF)
        dw1 = ((vdst_pair & 0xFF) << 24) | (vaddr & 0xFF)
        self._emit64(dw0, dw1)

    def ds_write_b64(self, vaddr: int, vdata_pair: int, offset: int = 0) -> None:
        """Write 64-bit pair to LDS (`ds_write_b64 vaddr, v[d:d+1] offset:imm16`, verified vs hiprtc)."""
        dw0 = 0xD9340000 | (offset & 0xFFFF)
        dw1 = ((vdata_pair & 0xFF) << 8) | (vaddr & 0xFF)
        self._emit64(dw0, dw1)

    def ds_bpermute_b32(self, vdst: int, vaddr_bytes: int, vdata: int) -> None:
        """Wave32 arbitrary cross-lane read (`vdst[i] = vdata[vaddr_bytes[i] >> 2]`, 0 B LDS)."""
        dw0 = 0xDACC0000
        dw1 = ((vdst & 0xFF) << 24) | ((vdata & 0xFF) << 8) | (vaddr_bytes & 0xFF)
        self._emit64(dw0, dw1)

    def ds_swizzle_b32(self, vdst: int, vsrc: int, swizzle_offset: int) -> None:
        """RDNA2 Wave32 hardware lane swizzle (`0 B` LDS, verified against llvm-mc gfx1032)."""
        dw0 = 0xD8D40000 | (swizzle_offset & 0xFFFF)
        dw1 = ((vdst & 0xFF) << 24) | (vsrc & 0xFF)
        self._emit64(dw0, dw1)

    def ds_swizzle_xor(self, vdst: int, vsrc: int, xor_mask: int) -> None:
        """Wave32 XOR butterfly shuffle `lane ^ xor_mask` (`xor_mask` in 0..31, 0 B LDS)."""
        if not (0 <= xor_mask <= 31):
            raise ValueError(f"Wave32 ds_swizzle_xor mask must be in [0, 31], got {xor_mask}")
        self.ds_swizzle_b32(vdst, vsrc, 0x001F | ((xor_mask & 0x1F) << 10))

    # --- FLAT / GLOBAL (64-bit) ---
    def _global_mem(
        self,
        op: int,
        vaddr: int,
        vdst: int = 0,
        vdata: int = 0,
        offset: int = 0,
        saddr: int = SGPR_NULL,
        glc: int = 0,
    ) -> None:
        dw0 = (0x37 << 26) | ((op & 0x7F) << 18) | ((glc & 1) << 16) | (2 << 14) | (offset & 0xFFF)
        dw1 = ((vdst & 0xFF) << 24) | ((saddr & 0x7F) << 16) | ((vdata & 0xFF) << 8) | (vaddr & 0xFF)
        self._emit64(dw0, dw1)

    def global_load_ubyte(self, vdst: int, vaddr_pair: int, offset: int = 0) -> None:
        """Zero-extending 8-bit global load (`global_load_ubyte`, verified vs hiprtc gfx1032)."""
        self._global_mem(8, vaddr_pair, vdst=vdst, offset=offset)

    def global_load_ushort(self, vdst: int, vaddr_pair: int, offset: int = 0) -> None:
        self._global_mem(10, vaddr_pair, vdst=vdst, offset=offset)

    def global_load_dword(self, vdst: int, vaddr_pair: int, offset: int = 0) -> None:
        self._global_mem(12, vaddr_pair, vdst=vdst, offset=offset)

    def global_store_byte(self, vaddr_pair: int, vdata: int, offset: int = 0) -> None:
        """8-bit global store (`global_store_byte`, verified vs hiprtc gfx1032)."""
        self._global_mem(24, vaddr_pair, vdata=vdata, offset=offset)

    def global_store_short(self, vaddr_pair: int, vdata: int, offset: int = 0) -> None:
        self._global_mem(26, vaddr_pair, vdata=vdata, offset=offset)

    def global_atomic_add_u32(
        self, vaddr_pair: int, vdata: int, vdst: int | None = None, offset: int = 0
    ) -> None:
        """Hardware 32-bit global atomic add (`global_atomic_add`, returns old value if `vdst` set)."""
        glc = 1 if vdst is not None else 0
        self._global_mem(50, vaddr_pair, vdst=(vdst or 0), vdata=vdata, offset=offset, glc=glc)

    def global_atomic_cmpswap_u32(
        self, vdst: int, vaddr_pair: int, vpair_new_exp: int, offset: int = 0
    ) -> None:
        """Hardware 32-bit CAS (`v[pair]=new_val, v[pair+1]=expected`; returns actual old in `vdst`)."""
        self._global_mem(49, vaddr_pair, vdst=vdst, vdata=vpair_new_exp, offset=offset, glc=1)

    def global_load_dwordx2(self, vdst_pair: int, vaddr_pair: int, offset: int = 0) -> None:
        self._global_mem(13, vaddr_pair, vdst=vdst_pair, offset=offset)

    def global_load_dwordx4(self, vdst_quad: int, vaddr_pair: int, offset: int = 0) -> None:
        self._global_mem(14, vaddr_pair, vdst=vdst_quad, offset=offset)

    def global_store_dword(self, vaddr_pair: int, vdata: int, offset: int = 0) -> None:
        self._global_mem(28, vaddr_pair, vdata=vdata, offset=offset)

    def global_store_dwordx2(self, vaddr_pair: int, vdata_pair: int, offset: int = 0) -> None:
        self._global_mem(29, vaddr_pair, vdata=vdata_pair, offset=offset)

    def global_store_dwordx4(self, vaddr_pair: int, vdata_quad: int, offset: int = 0) -> None:
        self._global_mem(30, vaddr_pair, vdata=vdata_quad, offset=offset)


# ---------------------------------------------------------------------------
# Pure-Python ELF64 `.hsaco` + `amdhsa_kernel_descriptor_t` Builder
# ---------------------------------------------------------------------------

@dataclass
class Rdna2KernelArg:
    offset: int
    size: int
    value_kind: str = "by_value"  # "global_buffer" or "by_value"
    address_space: str | None = None  # "global" when value_kind == "global_buffer"

    def to_metadata(self) -> dict[str, Any]:
        d: dict[str, Any] = {}
        if self.address_space is not None:
            d[".address_space"] = self.address_space
        d[".offset"] = int(self.offset)
        d[".size"] = int(self.size)
        d[".value_kind"] = self.value_kind
        return d


@dataclass
class Rdna2KernelSpec:
    name: str
    code: bytes
    args: list[Rdna2KernelArg]
    kernarg_size: int
    vgpr_count: int = 8
    sgpr_count: int = 24
    group_segment_fixed_size: int = 0
    private_segment_fixed_size: int = 0
    max_flat_workgroup_size: int = 256
    user_sgpr_count: int = 6
    enable_workgroup_id_x: bool = True
    enable_workgroup_id_y: bool = False
    enable_workgroup_id_z: bool = False
    tidig_comp_cnt: int = 0  # 0: v0=tx; 1: v0=tx,v1=ty; 2: v0=tx,v1=ty,v2=tz (RDNA2 GFX10 ABI)
    kernarg_align: int = 8

    def pack_kernel_descriptor(self, entry_byte_offset: int) -> bytes:
        """Pack the 64-byte `amdhsa_kernel_descriptor_t` for RDNA2 Wave32."""
        # Wave32 GFX10 VGPR granularity is 8 VGPRs per block: ceil(vgpr / 8) - 1
        vgpr_gran = max(0, (max(1, self.vgpr_count) + 7) // 8 - 1) & 0x3F
        # COMPUTE_PGM_RSRC1:
        #   fwd_progress(31) | mem_ordered(30) | wgp_mode(29) |
        #   ieee_mode(23) | dx10_clamp(21) | denorm_16_64=3(19:18) | denorm_32=3(17:16)
        rsrc1 = 0xE0AF0000 | vgpr_gran
        # COMPUTE_PGM_RSRC2:
        #   user_sgpr_count[5:1], workgroup_id_x(7), y(8), z(9), tidig_comp_cnt[12:11], lds_size[24:15]
        lds_blocks = (self.group_segment_fixed_size + 511) // 512 if self.group_segment_fixed_size > 0 else 0
        rsrc2 = (
            ((self.user_sgpr_count & 0x1F) << 1)
            | ((1 if self.enable_workgroup_id_x else 0) << 7)
            | ((1 if self.enable_workgroup_id_y else 0) << 8)
            | ((1 if self.enable_workgroup_id_z else 0) << 9)
            | ((self.tidig_comp_cnt & 0x3) << 11)
            | ((lds_blocks & 0x1FF) << 15)
        )
        rsrc3 = 0
        # kernel_code_properties:
        #   private_segment_buffer(0) | kernarg_segment_ptr(3) | wavefront_size32(10) = 0x0409
        kcp = 0x0409
        return struct.pack(
            "<IIIIq20xIIIHH4x",
            self.group_segment_fixed_size,
            self.private_segment_fixed_size,
            self.kernarg_size,
            0,
            entry_byte_offset,
            rsrc3,
            rsrc1,
            rsrc2,
            kcp,
            0,
        )

    def to_metadata(self) -> dict[str, Any]:
        return {
            ".args": [a.to_metadata() for a in self.args],
            ".group_segment_fixed_size": int(self.group_segment_fixed_size),
            ".kernarg_segment_align": int(self.kernarg_align),
            ".kernarg_segment_size": int(self.kernarg_size),
            ".max_flat_workgroup_size": int(self.max_flat_workgroup_size),
            ".name": self.name,
            ".private_segment_fixed_size": int(self.private_segment_fixed_size),
            ".sgpr_count": int(self.sgpr_count),
            ".symbol": f"{self.name}.kd",
            ".vgpr_count": int(self.vgpr_count),
            ".wavefront_size": 32,
        }


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def _sysv_hash(name: bytes) -> int:
    h = 0
    for b in name:
        h = ((h << 4) + b) & 0xFFFFFFFF
        g = h & 0xF0000000
        if g:
            h ^= g >> 24
        h &= ~g & 0xFFFFFFFF
    return h


def _gnu_hash(name: bytes) -> int:
    h = 5381
    for b in name:
        h = ((h << 5) + h + b) & 0xFFFFFFFF
    return h


def _build_sysv_hash_section(sym_names: list[bytes]) -> bytes:
    """Build SHT_HASH table (index 0 = STN_UNDEF, 1..N = exported symbols)."""
    nchain = len(sym_names) + 1
    nbucket = max(1, len(sym_names))
    buckets = [0] * nbucket
    chains = [0] * nchain
    for idx, nm in enumerate(sym_names, start=1):
        b = _sysv_hash(nm) % nbucket
        chains[idx] = buckets[b]
        buckets[b] = idx
    return struct.pack(f"<II{nbucket}I{nchain}I", nbucket, nchain, *buckets, *chains)


def _build_gnu_hash_section(sorted_sym_names: list[bytes], nbuckets: int) -> bytes:
    """Build ELF64 SHT_GNU_HASH table (symbols MUST already be sorted by hash % nbuckets)."""
    symoffset = 1
    bloom_size = 1
    bloom_shift = 26
    bloom = 0
    buckets = [0] * nbuckets
    chains: list[int] = []
    hashes = [_gnu_hash(nm) for nm in sorted_sym_names]
    for i, h in enumerate(hashes):
        bloom |= 1 << (h & 63)
        bloom |= 1 << ((h >> bloom_shift) & 63)
        b = h % nbuckets
        if buckets[b] == 0:
            buckets[b] = symoffset + i
    for i, h in enumerate(hashes):
        b = h % nbuckets
        is_last = (i + 1 == len(hashes)) or ((hashes[i + 1] % nbuckets) != b)
        chains.append((h & ~1) | (1 if is_last else 0))
    return (
        struct.pack("<IIIIQ", nbuckets, symoffset, bloom_size, bloom_shift, bloom)
        + struct.pack(f"<{nbuckets}I", *buckets)
        + struct.pack(f"<{len(chains)}I", *chains)
    )


class HsacoBuilder:
    """Pure-Python AMDGPU ELF64 Code Object V5 (`.hsaco`) builder."""

    def __init__(self, arch: str = "gfx1032") -> None:
        if arch not in EF_AMDGPU_MACH_MAP:
            raise ValueError(f"Unsupported RDNA2 arch {arch!r}; expected one of {sorted(EF_AMDGPU_MACH_MAP)}")
        self.arch = arch
        self.e_flags = EF_AMDGPU_MACH_MAP[arch]
        self._kernels: list[Rdna2KernelSpec] = []

    def add_kernel(self, spec: Rdna2KernelSpec) -> None:
        self._kernels.append(spec)

    def build(self) -> bytes:
        if not self._kernels:
            raise ValueError("HsacoBuilder requires at least one kernel")

        # 1. Build `.note` section (NT_AMDGPU_METADATA MsgPack)
        meta_obj = {
            "amdhsa.kernels": [k.to_metadata() for k in self._kernels],
            "amdhsa.target": f"amdgcn-amd-amdhsa--{self.arch}",
            "amdhsa.version": [1, 2],
        }
        mp_bytes = encode_msgpack(meta_obj)
        note_name = b"AMDGPU\x00"
        note_name_pad = note_name + b"\x00"  # 8 bytes (4-byte aligned)
        mp_pad = mp_bytes + (b"\x00" * ((4 - (len(mp_bytes) % 4)) % 4))
        note_data = struct.pack("<III", len(note_name), len(mp_bytes), NT_AMDGPU_METADATA) + note_name_pad + mp_pad

        # 2. Layout `.text` (256-byte aligned kernel entry points, padded with RDNA2 `s_nop 0`)
        text_buf = bytearray()
        kernel_text_rel: list[int] = []
        s_nop_bytes = struct.pack("<I", 0xBF800000)
        for k in self._kernels:
            aligned = _align_up(len(text_buf), 0x100)
            pad = aligned - len(text_buf)
            if pad:
                text_buf.extend(s_nop_bytes * (pad // 4))
                text_buf.extend(b"\x00" * (pad % 4))
            kernel_text_rel.append(len(text_buf))
            text_buf.extend(k.code)
        text_bytes = bytes(text_buf)

        # 3. Prepare exported dynamic symbols sorted by GNU hash bucket
        raw_exports: list[tuple[bytes, int, int, int, int, int]] = []
        # tuple: (name_bytes, st_info, st_other, kind_sec [0=rodata,1=text], rel_off, size)
        for idx, k in enumerate(self._kernels):
            raw_exports.append(
                (k.name.encode("ascii"), (STB_GLOBAL << 4) | STT_FUNC, STV_PROTECTED, 1, kernel_text_rel[idx], len(k.code))
            )
            raw_exports.append(
                (f"{k.name}.kd".encode("ascii"), (STB_GLOBAL << 4) | STT_OBJECT, STV_DEFAULT, 0, idx * 64, 64)
            )
        nbuckets = max(1, len(raw_exports) // 2)
        raw_exports.sort(key=lambda item: _gnu_hash(item[0]) % nbuckets)
        sym_names = [item[0] for item in raw_exports]

        # Build `.dynstr`
        dynstr = bytearray(b"\x00")
        sym_str_offsets: list[int] = []
        for nm in sym_names:
            sym_str_offsets.append(len(dynstr))
            dynstr.extend(nm)
            dynstr.append(0)
        dynstr_bytes = bytes(dynstr)

        gnu_hash_bytes = _build_gnu_hash_section(sym_names, nbuckets)
        sysv_hash_bytes = _build_sysv_hash_section(sym_names)
        dynsym_size = (len(raw_exports) + 1) * 24
        rodata_size = len(self._kernels) * 64

        # 4. Compute exact file offsets & virtual addresses (matching lld layout)
        # Program headers: PT_PHDR, PT_LOAD(RO), PT_LOAD(RX), PT_LOAD(RW),
        #                  PT_DYNAMIC, PT_GNU_RELRO, PT_GNU_STACK, PT_NOTE -> 8 PHDRs
        num_phdrs = 8
        ehdr_size = 64
        phdr_size = 56
        phoff = ehdr_size
        pos = ehdr_size + num_phdrs * phdr_size  # 64 + 448 = 512 (0x200)

        note_off = _align_up(pos, 4)
        note_va = note_off
        pos = note_off + len(note_data)

        dynsym_off = _align_up(pos, 8)
        dynsym_va = dynsym_off
        pos = dynsym_off + dynsym_size

        gnuhash_off = _align_up(pos, 8)
        gnuhash_va = gnuhash_off
        pos = gnuhash_off + len(gnu_hash_bytes)

        hash_off = _align_up(pos, 4)
        hash_va = hash_off
        pos = hash_off + len(sysv_hash_bytes)

        dynstr_off = pos
        dynstr_va = dynstr_off
        pos = dynstr_off + len(dynstr_bytes)

        rodata_off = _align_up(pos, 0x40)
        rodata_va = rodata_off
        ro_seg_end = rodata_off + rodata_size

        # PT_LOAD[1]: RX `.text` on next 4 KiB page while preserving offset % 0x1000 == va % 0x1000
        text_off = _align_up(ro_seg_end, 0x100)
        text_va = _align_up(ro_seg_end, 0x1000) + (text_off & 0xFFF)
        if text_va < _align_up(ro_seg_end, 0x1000):
            text_va += 0x1000
        text_end_off = text_off + len(text_bytes)
        text_end_va = text_va + len(text_bytes)

        # PT_LOAD[2]: RW `.dynamic` on next 4 KiB page
        dyn_entries = [
            (DT_SYMTAB, dynsym_va),
            (DT_SYMENT, 24),
            (DT_STRTAB, dynstr_va),
            (DT_STRSZ, len(dynstr_bytes)),
            (DT_GNU_HASH, gnuhash_va),
            (DT_HASH, hash_va),
            (DT_NULL, 0),
        ]
        dynamic_bytes = b"".join(struct.pack("<qQ", tag, val) for tag, val in dyn_entries)
        dyn_off = _align_up(text_end_off, 8)
        dyn_page_base = _align_up(text_end_va, 0x1000)
        dyn_va = dyn_page_base + (dyn_off & 0xFFF)
        if dyn_va < dyn_page_base:
            dyn_va += 0x1000
        dyn_memsz = _align_up(dyn_va + len(dynamic_bytes), 0x1000) - dyn_va

        # 5. Pack `.rodata` (64-byte KDs with exact entry_byte_offset = text_va - kd_va)
        rodata_buf = bytearray()
        for idx, k in enumerate(self._kernels):
            kd_va = rodata_va + idx * 64
            entry_va = text_va + kernel_text_rel[idx]
            rodata_buf.extend(k.pack_kernel_descriptor(entry_va - kd_va))
        rodata_bytes = bytes(rodata_buf)

        # 6. Pack `.dynsym` (shndx: 6 = .rodata, 7 = .text) and `.symtab` + `.strtab`
        dynsym_buf = bytearray(24)  # STN_UNDEF
        for i, (_, st_info, st_other, kind_sec, rel_off, size) in enumerate(raw_exports):
            shndx = 7 if kind_sec == 1 else 6
            st_value = (text_va + rel_off) if kind_sec == 1 else (rodata_va + rel_off)
            dynsym_buf.extend(struct.pack("<IBBHQQ", sym_str_offsets[i], st_info, st_other, shndx, st_value, size))
        dynsym_bytes = bytes(dynsym_buf)

        # Build `.symtab` & `.strtab` (required by ROCclr/PAL ELF symbol lookup on Windows)
        strtab_buf = bytearray(dynstr_bytes)
        dyn_sym_name_off = len(strtab_buf)
        strtab_buf.extend(b"_DYNAMIC\x00")
        strtab_bytes = bytes(strtab_buf)

        symtab_buf = bytearray(24)  # STN_UNDEF
        # Local hidden symbol `_DYNAMIC` (matching lld: info=0, other=STV_HIDDEN=2, shndx=8)
        symtab_buf.extend(struct.pack("<IBBHQQ", dyn_sym_name_off, 0, 2, 8, dyn_va, 0))
        # All global symbols mirrored from `.dynsym`
        symtab_buf.extend(dynsym_bytes[24:])
        symtab_bytes = bytes(symtab_buf)

        # 7. Build `.shstrtab`
        sec_names = [
            "",
            ".note",
            ".dynsym",
            ".gnu.hash",
            ".hash",
            ".dynstr",
            ".rodata",
            ".text",
            ".dynamic",
            ".relro_padding",
            ".symtab",
            ".shstrtab",
            ".strtab",
        ]
        shstrtab = bytearray()
        sh_name_offs: list[int] = []
        for sn in sec_names:
            sh_name_offs.append(len(shstrtab))
            shstrtab.extend(sn.encode("ascii") + b"\x00")
        shstrtab_bytes = bytes(shstrtab)

        relro_pad_va = dyn_va + len(dynamic_bytes)
        relro_pad_off = dyn_off + len(dynamic_bytes)
        relro_pad_sz = dyn_memsz - len(dynamic_bytes)

        symtab_off = _align_up(relro_pad_off, 8)
        shstrtab_off = symtab_off + len(symtab_bytes)
        strtab_off = shstrtab_off + len(shstrtab_bytes)
        shoff = _align_up(strtab_off + len(strtab_bytes), 8)

        # 8. Assemble ELF64 header, Program Headers, Payload, and Section Headers
        e_ident = struct.pack(
            "<4sBBBBB7x",
            b"\x7fELF",
            2,  # ELFCLASS64
            1,  # ELFDATA2LSB
            1,  # EV_CURRENT
            ELFOSABI_AMDGPU_HSA,
            ELFABIVERSION_AMDGPU_HSA_V5,
        )
        ehdr = e_ident + struct.pack(
            "<HHIQQQIHHHHHH",
            ET_DYN,
            EM_AMDGPU,
            1,
            0,  # e_entry
            phoff,
            shoff,
            self.e_flags,
            ehdr_size,
            phdr_size,
            num_phdrs,
            64,  # e_shentsize
            len(sec_names),
            11,  # e_shstrndx = .shstrtab
        )

        phdrs = [
            (PT_PHDR, PF_R, phoff, phoff, phoff, num_phdrs * phdr_size, num_phdrs * phdr_size, 8),
            (PT_LOAD, PF_R, 0, 0, 0, ro_seg_end, ro_seg_end, 0x1000),
            (PT_LOAD, PF_R | PF_X, text_off, text_va, text_va, len(text_bytes), len(text_bytes), 0x1000),
            (PT_LOAD, PF_R | PF_W, dyn_off, dyn_va, dyn_va, len(dynamic_bytes), dyn_memsz, 0x1000),
            (PT_DYNAMIC, PF_R | PF_W, dyn_off, dyn_va, dyn_va, len(dynamic_bytes), len(dynamic_bytes), 8),
            (PT_GNU_RELRO, PF_R, dyn_off, dyn_va, dyn_va, len(dynamic_bytes), dyn_memsz, 1),
            (PT_GNU_STACK, PF_R | PF_W, 0, 0, 0, 0, 0, 0),
            (PT_NOTE, PF_R, note_off, note_va, note_va, len(note_data), len(note_data), 4),
        ]
        phdr_bytes = b"".join(struct.pack("<IIQQQQQQ", *p) for p in phdrs)

        shdrs = [
            (sh_name_offs[0], SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0),
            (sh_name_offs[1], SHT_NOTE, SHF_ALLOC, note_va, note_off, len(note_data), 0, 0, 4, 0),
            (sh_name_offs[2], SHT_DYNSYM, SHF_ALLOC, dynsym_va, dynsym_off, len(dynsym_bytes), 5, 1, 8, 24),
            (sh_name_offs[3], SHT_GNU_HASH, SHF_ALLOC, gnuhash_va, gnuhash_off, len(gnu_hash_bytes), 2, 0, 8, 0),
            (sh_name_offs[4], SHT_HASH, SHF_ALLOC, hash_va, hash_off, len(sysv_hash_bytes), 2, 0, 4, 4),
            (sh_name_offs[5], SHT_STRTAB, SHF_ALLOC, dynstr_va, dynstr_off, len(dynstr_bytes), 0, 0, 1, 0),
            (sh_name_offs[6], SHT_PROGBITS, SHF_ALLOC, rodata_va, rodata_off, len(rodata_bytes), 0, 0, 0x40, 0),
            (sh_name_offs[7], SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, text_va, text_off, len(text_bytes), 0, 0, 0x100, 0),
            (sh_name_offs[8], SHT_DYNAMIC, SHF_WRITE | SHF_ALLOC, dyn_va, dyn_off, len(dynamic_bytes), 5, 0, 8, 16),
            (sh_name_offs[9], SHT_NOBITS, SHF_WRITE | SHF_ALLOC, relro_pad_va, relro_pad_off, relro_pad_sz, 0, 0, 1, 0),
            (sh_name_offs[10], SHT_SYMTAB, 0, 0, symtab_off, len(symtab_bytes), 12, 2, 8, 24),
            (sh_name_offs[11], SHT_STRTAB, 0, 0, shstrtab_off, len(shstrtab_bytes), 0, 0, 1, 0),
            (sh_name_offs[12], SHT_STRTAB, 0, 0, strtab_off, len(strtab_bytes), 0, 0, 1, 0),
        ]
        shdr_bytes = b"".join(struct.pack("<IIQQQQIIQQ", *s) for s in shdrs)

        total_size = shoff + len(shdr_bytes)
        img = bytearray(total_size)
        img[0:len(ehdr)] = ehdr
        img[phoff : phoff + len(phdr_bytes)] = phdr_bytes
        img[note_off : note_off + len(note_data)] = note_data
        img[dynsym_off : dynsym_off + len(dynsym_bytes)] = dynsym_bytes
        img[gnuhash_off : gnuhash_off + len(gnu_hash_bytes)] = gnu_hash_bytes
        img[hash_off : hash_off + len(sysv_hash_bytes)] = sysv_hash_bytes
        img[dynstr_off : dynstr_off + len(dynstr_bytes)] = dynstr_bytes
        img[rodata_off : rodata_off + len(rodata_bytes)] = rodata_bytes
        img[text_off : text_off + len(text_bytes)] = text_bytes
        img[dyn_off : dyn_off + len(dynamic_bytes)] = dynamic_bytes
        img[symtab_off : symtab_off + len(symtab_bytes)] = symtab_bytes
        img[shstrtab_off : shstrtab_off + len(shstrtab_bytes)] = shstrtab_bytes
        img[strtab_off : strtab_off + len(strtab_bytes)] = strtab_bytes
        img[shoff : shoff + len(shdr_bytes)] = shdr_bytes
        return bytes(img)


def build_rdna2_hsaco(kernels: list[Rdna2KernelSpec], arch: str = "gfx1032") -> bytes:
    """Build a standalone ELF64 `.hsaco` image from pure-Python `Rdna2KernelSpec` entries."""
    builder = HsacoBuilder(arch=arch)
    for k in kernels:
        builder.add_kernel(k)
    return builder.build()


# ---------------------------------------------------------------------------
# Hand-Encoded Pure-Python RDNA2 Kernels (`0 B` spill, `0 B` LDS)
# ---------------------------------------------------------------------------

def _block_shift_from_size(block_size: int) -> int:
    if block_size < 32 or block_size > 1024 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2 in [32, 1024], got {block_size}")
    return int(round(math.log2(block_size)))


def build_rdna2_vec_fma_spec(block_size: int = 256) -> Rdna2KernelSpec:
    """Assemble `chrono_isa_vec_fma_f32(a, b, c, out, n)` in pure Python.

    Computes `out[i] = fma(a[i], b[i], c[i])` using hardware `v_fma_f32`
    (IEEE-754 single-rounding FMA). Launch with `block = (block_size, 1, 1)`
    and `grid = ((n + block_size - 1) // block_size, 1, 1)`.
    """
    blk_shift = _block_shift_from_size(block_size)
    asm = Rdna2Assembler()

    # Entry ABI: s[4:5] = kernarg_ptr, s6 = workgroup_id_x, v0 = workitem_id_x
    # Kernarg: 0x00=a, 0x08=b, 0x10=c, 0x18=out, 0x20=n
    asm.s_load_dwordx4(s_reg(0), s_reg(4), 0x00)   # s[0:1]=a, s[2:3]=b
    asm.s_load_dwordx4(s_reg(8), s_reg(4), 0x10)   # s[8:9]=c, s[10:11]=out
    asm.s_load_dword(s_reg(12), s_reg(4), 0x20)    # s12=n
    asm.s_lshl_b32(s_reg(6), s_reg(6), imm_int(blk_shift))
    asm.s_waitcnt(lgkmcnt=0)

    # Whole-workgroup early exit if block_base >= n
    asm.s_cmp_ge_u32(s_reg(6), s_reg(12))
    asm.s_cbranch_scc1("done")

    # Per-lane bounds check: gid = block_base + threadIdx.x < n
    asm.v_add_nc_u32(0, s_reg(6), 0)
    asm.v_cmp_lt_u32_e64(SGPR_VCC_LO, v_reg(0), s_reg(12))
    asm.s_and_saveexec_b32(s_reg(13), SGPR_VCC_LO)
    asm.s_cbranch_execz("done")

    # Byte offset in v1 = gid << 2; v2 = 0 (hi32)
    asm.v_lshlrev_b32(1, imm_int(2), 0)
    asm.v_mov_b32(2, imm_int(0))

    # Load a[gid] via v_add_co_u32 + v_add_co_ci_u32
    asm.v_add_co_u32(3, SGPR_VCC_LO, s_reg(0), v_reg(1))
    asm.v_add_co_ci_u32(4, s_reg(1), 2)
    asm.global_load_dword(5, 3)

    # Load b[gid] via v_add_co_u32 + v_add_co_ci_u32
    asm.v_add_co_u32(3, SGPR_VCC_LO, s_reg(2), v_reg(1))
    asm.v_add_co_ci_u32(4, s_reg(3), 2)
    asm.global_load_dword(6, 3)

    # Load c[gid] via 64-bit v_mad_u64_u32 (supports >4 GiB arrays directly)
    asm.v_mad_u64_u32(3, SGPR_VCC_LO, v_reg(0), imm_int(4), s_reg(8))
    asm.global_load_dword(7, 3)

    # Overlap &out[gid] address computation while loads are in flight
    asm.v_mad_u64_u32(3, SGPR_VCC_LO, v_reg(0), imm_int(4), s_reg(10))

    asm.s_waitcnt(vmcnt=0)
    asm.v_fma_f32(5, v_reg(5), v_reg(6), v_reg(7))
    asm.global_store_dword(3, 5)

    asm.label("done")
    asm.s_endpgm()

    return Rdna2KernelSpec(
        name="chrono_isa_vec_fma_f32",
        code=asm.finalize(),
        args=[
            Rdna2KernelArg(0, 8, "global_buffer", "global"),
            Rdna2KernelArg(8, 8, "global_buffer", "global"),
            Rdna2KernelArg(16, 8, "global_buffer", "global"),
            Rdna2KernelArg(24, 8, "global_buffer", "global"),
            Rdna2KernelArg(32, 4, "by_value"),
        ],
        kernarg_size=40,
        vgpr_count=8,
        sgpr_count=24,
        group_segment_fixed_size=0,
        private_segment_fixed_size=0,
        max_flat_workgroup_size=block_size,
    )


def build_rdna2_axpby_relu_spec(block_size: int = 256) -> Rdna2KernelSpec:
    """Assemble `chrono_isa_axpby_relu_f32(x, y, out, alpha, beta, n)` in pure Python.

    Computes `out[i] = max(0.0f, alpha * x[i] + beta * y[i])` using exact IEEE-754
    `v_mul_f32`, `v_add_f32`, and `v_max_f32`.
    """
    blk_shift = _block_shift_from_size(block_size)
    asm = Rdna2Assembler()

    # Kernarg: 0x00=x, 0x08=y, 0x10=out, 0x18=alpha(f32), 0x1C=beta(f32), 0x20=n(u32)
    asm.s_load_dwordx4(s_reg(0), s_reg(4), 0x00)   # s[0:1]=x, s[2:3]=y
    asm.s_load_dwordx4(s_reg(8), s_reg(4), 0x10)   # s[8:9]=out, s10=alpha, s11=beta
    asm.s_load_dword(s_reg(12), s_reg(4), 0x20)    # s12=n
    asm.s_lshl_b32(s_reg(6), s_reg(6), imm_int(blk_shift))
    asm.s_waitcnt(lgkmcnt=0)

    asm.s_cmp_ge_u32(s_reg(6), s_reg(12))
    asm.s_cbranch_scc1("done")

    asm.v_add_nc_u32(0, s_reg(6), 0)
    asm.v_cmp_lt_u32_e64(SGPR_VCC_LO, v_reg(0), s_reg(12))
    asm.s_and_saveexec_b32(s_reg(13), SGPR_VCC_LO)
    asm.s_cbranch_execz("done")

    # Compute addresses & issue coalesced loads for x[gid] and y[gid]
    asm.v_mad_u64_u32(3, SGPR_VCC_LO, v_reg(0), imm_int(4), s_reg(0))
    asm.global_load_dword(5, 3)

    asm.v_mad_u64_u32(3, SGPR_VCC_LO, v_reg(0), imm_int(4), s_reg(2))
    asm.global_load_dword(6, 3)

    # Precompute &out[gid] while loads complete
    asm.v_mad_u64_u32(3, SGPR_VCC_LO, v_reg(0), imm_int(4), s_reg(8))

    asm.s_waitcnt(vmcnt=0)
    asm.v_mul_f32(5, s_reg(10), 5)        # alpha * x[gid]
    asm.v_mul_f32(6, s_reg(11), 6)        # beta * y[gid]
    asm.v_add_f32(5, v_reg(5), 6)         # alpha * x[gid] + beta * y[gid]
    asm.v_max_f32(5, imm_f32(0.0), 5)     # max(0.0f, ...)
    asm.global_store_dword(3, 5)

    asm.label("done")
    asm.s_endpgm()

    return Rdna2KernelSpec(
        name="chrono_isa_axpby_relu_f32",
        code=asm.finalize(),
        args=[
            Rdna2KernelArg(0, 8, "global_buffer", "global"),
            Rdna2KernelArg(8, 8, "global_buffer", "global"),
            Rdna2KernelArg(16, 8, "global_buffer", "global"),
            Rdna2KernelArg(24, 4, "by_value"),
            Rdna2KernelArg(28, 4, "by_value"),
            Rdna2KernelArg(32, 4, "by_value"),
        ],
        kernarg_size=40,
        vgpr_count=8,
        sgpr_count=24,
        group_segment_fixed_size=0,
        private_segment_fixed_size=0,
        max_flat_workgroup_size=block_size,
    )


def build_rdna2_silu_spec(block_size: int = 256) -> Rdna2KernelSpec:
    """Assemble `chrono_isa_silu_f32(x, out, n)` in pure Python (0 B LDS, 0 B spill).

    Computes `out[i] = x[i] / (1.0f + exp(-x[i]))` using hardware `v_exp_f32`
    (`2^(-log2(e) * x)`) and `v_rcp_f32`.
    """
    blk_shift = _block_shift_from_size(block_size)
    asm = Rdna2Assembler()
    neg_log2_e = struct.unpack("<I", struct.pack("<f", -1.4426950408889634))[0]

    # Kernarg: 0x00=x, 0x08=out, 0x10=n
    asm.s_load_dwordx4(s_reg(0), s_reg(4), 0x00)   # s[0:1]=x, s[2:3]=out
    asm.s_load_dword(s_reg(8), s_reg(4), 0x10)     # s8=n
    asm.s_lshl_b32(s_reg(6), s_reg(6), imm_int(blk_shift))
    asm.s_waitcnt(lgkmcnt=0)

    asm.s_cmp_ge_u32(s_reg(6), s_reg(8))
    asm.s_cbranch_scc1("done")

    asm.v_add_nc_u32(0, s_reg(6), 0)
    asm.v_cmp_lt_u32_e64(SGPR_VCC_LO, v_reg(0), s_reg(8))
    asm.s_and_saveexec_b32(s_reg(9), SGPR_VCC_LO)
    asm.s_cbranch_execz("done")

    asm.v_mad_u64_u32(2, SGPR_VCC_LO, v_reg(0), imm_int(4), s_reg(0))
    asm.global_load_dword(4, 2)
    asm.v_mad_u64_u32(2, SGPR_VCC_LO, v_reg(0), imm_int(4), s_reg(2))
    asm.s_waitcnt(vmcnt=0)

    # t = x * (-log2(e)); e = 2^t; sig = 1 / (1 + e); out = x * sig
    asm.v_mul_f32(5, SRC_LITERAL, 4, literal=neg_log2_e)
    asm.v_exp_f32(5, v_reg(5))
    asm.v_add_f32(5, imm_f32(1.0), 5)
    asm.v_rcp_f32(5, v_reg(5))
    asm.v_mul_f32(4, v_reg(4), 5)
    asm.global_store_dword(2, 4)

    asm.label("done")
    asm.s_endpgm()

    return Rdna2KernelSpec(
        name="chrono_isa_silu_f32",
        code=asm.finalize(),
        args=[
            Rdna2KernelArg(0, 8, "global_buffer", "global"),
            Rdna2KernelArg(8, 8, "global_buffer", "global"),
            Rdna2KernelArg(16, 4, "by_value"),
        ],
        kernarg_size=24,
        vgpr_count=8,
        sgpr_count=16,
        group_segment_fixed_size=0,
        private_segment_fixed_size=0,
        max_flat_workgroup_size=block_size,
    )


def build_rdna2_fwht64_spec() -> Rdna2KernelSpec:
    """Assemble register-resident 64-point FWHT `chrono_isa_fwht64_f32(x, out, n_rows, scale)` in pure Python!

    Launch with `block = (32, 1, 1)` and `grid = (n_rows, 1, 1)`.
    Each Wave32 workgroup holds all 64 floats across 32 lanes (2 floats/lane: `v4=x[lane]`,
    `v5=x[lane+32]`) and executes all 6 butterfly stages in registers via hardware
    `ds_swizzle_b32` XOR swaps (`0 B` LDS, `0 B` spills, `0` compilers!).
    """
    asm = Rdna2Assembler()

    # Entry ABI: s[4:5]=kernarg, s6=row_idx (workgroup_id_x), v0=lane (0..31)
    # Kernarg: 0x00=x, 0x08=out, 0x10=n_rows(u32), 0x14=scale(f32)
    asm.s_load_dwordx4(s_reg(0), s_reg(4), 0x00)   # s[0:1]=x, s[2:3]=out
    asm.s_load_dwordx2(s_reg(8), s_reg(4), 0x10)   # s8=n_rows, s9=scale
    asm.s_waitcnt(lgkmcnt=0)

    asm.s_cmp_ge_u32(s_reg(6), s_reg(8))
    asm.s_cbranch_scc1("done")

    # row_elem_base = row * 64; lane_idx = row*64 + lane
    asm.s_lshl_b32(s_reg(10), s_reg(6), imm_int(6))
    asm.v_add_nc_u32(1, s_reg(10), 0)  # v1 = row*64 + lane

    # Load v4 = x[row*64 + lane], v5 = x[row*64 + lane + 32] (offset +128 B)
    asm.v_mad_u64_u32(2, SGPR_VCC_LO, v_reg(1), imm_int(4), s_reg(0))
    asm.global_load_dword(4, 2, offset=0)
    asm.global_load_dword(5, 2, offset=128)
    # Precompute &out[row*64 + lane] while loads are in flight
    asm.v_mad_u64_u32(2, SGPR_VCC_LO, v_reg(1), imm_int(4), s_reg(2))
    asm.s_waitcnt(vmcnt=0)

    # Stages 1..5: Wave32 XOR butterflies (masks 1, 2, 4, 8, 16) via hardware ds_swizzle_b32!
    for mask in (1, 2, 4, 8, 16):
        asm.ds_swizzle_xor(6, 4, mask)
        asm.ds_swizzle_xor(7, 5, mask)
        asm.v_and_b32(8, imm_int(mask), 0)
        asm.v_cmp_ne_u32_e64(s_reg(11), v_reg(8), imm_int(0))  # s11 = ((lane & mask) != 0)
        asm.s_waitcnt(lgkmcnt=0)
        # If (lane & mask) == 0: val = val + peer; else: val = peer - val
        asm.v_add_f32(8, v_reg(4), 6)     # a_plus = v4 + peer4
        asm.v_sub_f32(9, v_reg(6), 4)     # a_minus = peer4 - v4
        asm.v_cndmask_b32_e64(4, v_reg(8), v_reg(9), s_reg(11))
        asm.v_add_f32(8, v_reg(5), 7)     # b_plus = v5 + peer5
        asm.v_sub_f32(9, v_reg(7), 5)     # b_minus = peer5 - v5
        asm.v_cndmask_b32_e64(5, v_reg(8), v_reg(9), s_reg(11))

    # Stage 6 (stride 32): exact in-lane cross butterfly (v4+v5, v4-v5)
    asm.v_add_f32(6, v_reg(4), 5)
    asm.v_sub_f32(7, v_reg(4), 5)

    # Apply normalization scale (e.g. 0.125f = 1/sqrt(64) or 1.0f)
    asm.v_mul_f32(6, s_reg(9), 6)
    asm.v_mul_f32(7, s_reg(9), 7)

    asm.global_store_dword(2, 6, offset=0)
    asm.global_store_dword(2, 7, offset=128)

    asm.label("done")
    asm.s_endpgm()

    return Rdna2KernelSpec(
        name="chrono_isa_fwht64_f32",
        code=asm.finalize(),
        args=[
            Rdna2KernelArg(0, 8, "global_buffer", "global"),
            Rdna2KernelArg(8, 8, "global_buffer", "global"),
            Rdna2KernelArg(16, 4, "by_value"),
            Rdna2KernelArg(20, 4, "by_value"),
        ],
        kernarg_size=24,
        vgpr_count=16,
        sgpr_count=16,
        group_segment_fixed_size=0,
        private_segment_fixed_size=0,
        max_flat_workgroup_size=32,
    )


def build_rdna2_unperm_bitpack_spec() -> Rdna2KernelSpec:
    """Assemble zero-atomic Wave32 1-bit sign packer `chrono_isa_unperm_bitpack_u32(x, out_u32, n_words)`!

    Launch with `block = (32, 1, 1)` and `grid = (n_words, 1, 1)`.
    Each Wave32 workgroup loads 32 floats and computes the exact 32-bit sign bitmask
    in ONE hardware instruction (`v_cmp_ge_f32_e64`), then lane 0 writes the `uint32` word!
    """
    asm = Rdna2Assembler()

    # Kernarg: 0x00=x(f32*), 0x08=out(u32*), 0x10=n_words(u32)
    asm.s_load_dwordx4(s_reg(0), s_reg(4), 0x00)   # s[0:1]=x, s[2:3]=out
    asm.s_load_dword(s_reg(8), s_reg(4), 0x10)     # s8=n_words
    asm.s_waitcnt(lgkmcnt=0)

    asm.s_cmp_ge_u32(s_reg(6), s_reg(8))
    asm.s_cbranch_scc1("done")

    # elem_idx = word_idx * 32 + lane
    asm.s_lshl_b32(s_reg(9), s_reg(6), imm_int(5))
    asm.v_add_nc_u32(1, s_reg(9), 0)
    asm.v_mad_u64_u32(2, SGPR_VCC_LO, v_reg(1), imm_int(4), s_reg(0))
    asm.global_load_dword(4, 2)
    asm.s_waitcnt(vmcnt=0)

    # ONE instruction Wave32 ballot: s10[lane] = (x[word*32 + lane] >= 0.0f)
    asm.v_cmp_ge_f32_e64(s_reg(10), v_reg(4), imm_f32(0.0))

    # Only lane 0 stores out[word_idx] = s10
    asm.v_cmp_eq_u32_e64(SGPR_VCC_LO, v_reg(0), imm_int(0))
    asm.s_and_saveexec_b32(s_reg(11), SGPR_VCC_LO)
    asm.s_cbranch_execz("done")

    asm.v_mov_b32(5, s_reg(6))
    asm.v_mad_u64_u32(2, SGPR_VCC_LO, v_reg(5), imm_int(4), s_reg(2))
    asm.v_mov_b32(6, s_reg(10))
    asm.global_store_dword(2, 6)

    asm.label("done")
    asm.s_endpgm()

    return Rdna2KernelSpec(
        name="chrono_isa_unperm_bitpack_u32",
        code=asm.finalize(),
        args=[
            Rdna2KernelArg(0, 8, "global_buffer", "global"),
            Rdna2KernelArg(8, 8, "global_buffer", "global"),
            Rdna2KernelArg(16, 4, "by_value"),
        ],
        kernarg_size=24,
        vgpr_count=8,
        sgpr_count=16,
        group_segment_fixed_size=0,
        private_segment_fixed_size=0,
        max_flat_workgroup_size=32,
    )


def build_rdna2_rmsnorm32_spec() -> Rdna2KernelSpec:
    """Assemble single-pass Wave32 RMSNorm `chrono_isa_rmsnorm32_f32(x, weight, out, n_rows, eps)`!

    Launch with `block = (32, 1, 1)` and `grid = (n_rows, 1, 1)`.
    Computes exact `out[r, c] = x[r, c] * rsqrt(mean(x[r]^2) + eps) * weight[c]` for `D = 32`
    using 5 hardware `ds_swizzle_xor` wave reductions + `v_rsq_f32` (`0 B` LDS, `0 B` spills).
    """
    asm = Rdna2Assembler()
    inv32_bits = struct.unpack("<I", struct.pack("<f", 1.0 / 32.0))[0]

    # Kernarg: 0x00=x, 0x08=weight, 0x10=out, 0x18=n_rows(u32), 0x1C=eps(f32)
    asm.s_load_dwordx4(s_reg(0), s_reg(4), 0x00)   # s[0:1]=x, s[2:3]=weight
    asm.s_load_dwordx4(s_reg(8), s_reg(4), 0x10)   # s[8:9]=out, s10=n_rows, s11=eps
    asm.s_waitcnt(lgkmcnt=0)

    asm.s_cmp_ge_u32(s_reg(6), s_reg(10))
    asm.s_cbranch_scc1("done")

    asm.s_lshl_b32(s_reg(12), s_reg(6), imm_int(5))  # row * 32
    asm.v_add_nc_u32(1, s_reg(12), 0)                # v1 = row*32 + lane

    asm.v_mad_u64_u32(2, SGPR_VCC_LO, v_reg(1), imm_int(4), s_reg(0))
    asm.global_load_dword(4, 2)                      # v4 = x[row, lane]
    asm.v_mad_u64_u32(2, SGPR_VCC_LO, v_reg(0), imm_int(4), s_reg(2))
    asm.global_load_dword(5, 2)                      # v5 = weight[lane]
    asm.v_mad_u64_u32(2, SGPR_VCC_LO, v_reg(1), imm_int(4), s_reg(8))
    asm.s_waitcnt(vmcnt=0)

    # Wave32 sum-of-squares reduction in registers via ds_swizzle_xor
    asm.v_mul_f32(6, v_reg(4), 4)                    # v6 = x^2
    for mask in (16, 8, 4, 2, 1):
        asm.ds_swizzle_xor(7, 6, mask)
        asm.s_waitcnt(lgkmcnt=0)
        asm.v_add_f32(6, v_reg(6), 7)

    # inv_rms = rsqrt(sum_sq * (1/32) + eps)
    asm.v_mul_f32(6, SRC_LITERAL, 6, literal=inv32_bits)
    asm.v_add_f32(6, s_reg(11), 6)
    asm.v_rsq_f32(6, v_reg(6))

    # out = x * inv_rms * weight
    asm.v_mul_f32(4, v_reg(4), 6)
    asm.v_mul_f32(4, v_reg(4), 5)
    asm.global_store_dword(2, 4)

    asm.label("done")
    asm.s_endpgm()

    return Rdna2KernelSpec(
        name="chrono_isa_rmsnorm32_f32",
        code=asm.finalize(),
        args=[
            Rdna2KernelArg(0, 8, "global_buffer", "global"),
            Rdna2KernelArg(8, 8, "global_buffer", "global"),
            Rdna2KernelArg(16, 8, "global_buffer", "global"),
            Rdna2KernelArg(24, 4, "by_value"),
            Rdna2KernelArg(28, 4, "by_value"),
        ],
        kernarg_size=32,
        vgpr_count=8,
        sgpr_count=16,
        group_segment_fixed_size=0,
        private_segment_fixed_size=0,
        max_flat_workgroup_size=32,
    )


def emit_rdna2_vec_fma_hsaco(arch: str = "gfx1032", block_size: int = 256) -> bytes:
    """Emit a standalone pure-Python `.hsaco` containing `chrono_isa_vec_fma_f32`."""
    return build_rdna2_hsaco([build_rdna2_vec_fma_spec(block_size=block_size)], arch=arch)


def emit_rdna2_axpby_relu_hsaco(arch: str = "gfx1032", block_size: int = 256) -> bytes:
    """Emit a standalone pure-Python `.hsaco` containing `chrono_isa_axpby_relu_f32`."""
    return build_rdna2_hsaco([build_rdna2_axpby_relu_spec(block_size=block_size)], arch=arch)


def emit_rdna2_suite_hsaco(arch: str = "gfx1032", block_size: int = 256) -> bytes:
    """Emit a combined pure-Python `.hsaco` containing vec_fma & axpby_relu kernels."""
    return build_rdna2_hsaco(
        [
            build_rdna2_vec_fma_spec(block_size=block_size),
            build_rdna2_axpby_relu_spec(block_size=block_size),
        ],
        arch=arch,
    )


def emit_rdna2_ml_suite_hsaco(arch: str = "gfx1032", block_size: int = 256) -> bytes:
    """Emit a 6-kernel pure-Python zero-compiler RDNA2 ML `.hsaco` (0 B spills, 0 B LDS)."""
    return build_rdna2_hsaco(
        [
            build_rdna2_vec_fma_spec(block_size=block_size),
            build_rdna2_axpby_relu_spec(block_size=block_size),
            build_rdna2_silu_spec(block_size=block_size),
            build_rdna2_fwht64_spec(),
            build_rdna2_unperm_bitpack_spec(),
            build_rdna2_rmsnorm32_spec(),
        ],
        arch=arch,
    )


# ---------------------------------------------------------------------------
# Bit-Exact IEEE-754 Reference Helpers (for 0.0 bit-parity verification)
# ---------------------------------------------------------------------------

def _exact_fma_f32_scalar(a: float, b: float, c: float) -> np.float32:
    """Compute exact IEEE-754 binary32 fused multiply-add (single RNE rounding)."""
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return np.float32(a * b + c)
    exact = Fraction.from_float(float(a)) * Fraction.from_float(float(b)) + Fraction.from_float(float(c))
    if exact == 0:
        return np.float32(0.0)
    # Round exact rational to IEEE-754 binary32 (24-bit significand, RNE)
    sign = -1.0 if exact < 0 else 1.0
    mag = abs(exact)
    num, den = mag.numerator, mag.denominator
    exp2 = num.bit_length() - den.bit_length()
    if exp2 >= 0:
        if num < (den << exp2):
            exp2 -= 1
    else:
        if (num << (-exp2)) < den:
            exp2 -= 1
    if exp2 > 127:
        return np.float32(math.copysign(math.inf, sign))
    if exp2 < -149:
        return np.float32(math.copysign(0.0, sign))
    # Subnormal vs normal significand scaling
    shift = 23 - exp2 if exp2 >= -126 else 149
    if shift >= 0:
        s_num = num << shift
        s_den = den
    else:
        s_num = num
        s_den = den << (-shift)
    q, r = divmod(s_num, s_den)
    twice_r = r << 1
    if twice_r > s_den or (twice_r == s_den and (q & 1)):
        q += 1
    val = math.ldexp(float(q), -shift)
    return np.float32(math.copysign(val, sign))


def ref_vec_fma_f32(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE-754 FMA reference matching hardware `v_fma_f32`."""
    aa = np.ascontiguousarray(a, dtype=np.float32)
    bb = np.ascontiguousarray(b, dtype=np.float32)
    cc = np.ascontiguousarray(c, dtype=np.float32)
    out = np.empty_like(aa)
    flat_a, flat_b, flat_c, flat_o = aa.ravel(), bb.ravel(), cc.ravel(), out.ravel()
    if hasattr(math, "fma"):
        # Note: math.fma is float64; for float32 inputs we still use exact binary32 RNE
        pass
    for i in range(flat_a.size):
        flat_o[i] = _exact_fma_f32_scalar(float(flat_a[i]), float(flat_b[i]), float(flat_c[i]))
    return out


def ref_axpby_relu_f32(x: np.ndarray, y: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Bit-exact IEEE-754 reference matching `chrono_isa_axpby_relu_f32`."""
    xx = np.ascontiguousarray(x, dtype=np.float32)
    yy = np.ascontiguousarray(y, dtype=np.float32)
    a32 = np.float32(alpha)
    b32 = np.float32(beta)
    return np.maximum(np.float32(0.0), a32 * xx + b32 * yy).astype(np.float32)
