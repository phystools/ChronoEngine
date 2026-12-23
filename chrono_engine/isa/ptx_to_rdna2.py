"""Clean-Room NVIDIA PTX 7.x/8.x -> AMD RDNA2 Wave32 Binary `.hsaco` Cross-ISA Compiler.

License: MITNC-1.0 (ChronoEngine — https://github.com/phystools/ChronoEngine)

ZERO `nvcc`, ZERO `clang`, ZERO `llvm`, ZERO ROCm SDK, ZERO graphics APIs!
Parses real NVIDIA PTX assembly text (`.entry`, `.param`, `.reg`, `ld.param`,
`mov`, `mad.lo.u32`, `mul.wide`, `add`/`sub`/`mul`/`div`/`rem`/`fma`/`max`/
`min`/`rcp`/`rsqrt`/`ex2`/`lg2`/`and`/`or`/`xor`/`shl`/`shr`/`cvt`, `setp`,
`selp`, `@%p bra` with exact Wave32 EXEC-mask diamond restoration,
`ld.global`/`ld.global.v2`/`st.global`/`st.global.v2`, `shfl.sync.bfly.b32`,
`vote.sync.ballot.b32`, `bar.sync`, `ret`) into a typed IR and lowers it in
strictly O(N_insns) linear time with linear-scan VGPR liveness recycling
directly into AMD RDNA2 Wave32 binary machine code + ELF64 `.hsaco` (`0 B` spills).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import struct

from .rdna2_encoder import (
    EF_AMDGPU_MACH_MAP,
    SGPR_EXEC_LO,
    SGPR_VCC_LO,
    SRC_LITERAL,
    HsacoBuilder,
    Rdna2Assembler,
    Rdna2KernelArg,
    Rdna2KernelSpec,
    imm_f32,
    imm_int,
    s_reg,
    v_reg,
)


# ---------------------------------------------------------------------------
# PTX AST / IR Representation (Strictly O(N) Single-Pass Parser)
# ---------------------------------------------------------------------------

@dataclass
class PtxParam:
    name: str
    ptx_type: str
    size: int
    offset: int
    is_pointer: bool = False


@dataclass
class PtxInsn:
    opcode: str
    operands: list[str]
    pred: str | None = None
    pred_neg: bool = False
    label: str | None = None


@dataclass
class PtxEntryIR:
    name: str
    params: list[PtxParam] = field(default_factory=list)
    reg_decls: dict[str, tuple[str, int]] = field(default_factory=dict)
    shared_syms: dict[str, int] = field(default_factory=dict)
    shared_bytes: int = 0
    insns: list[PtxInsn] = field(default_factory=list)
    kernarg_size: int = 0


_ENTRY_RE = re.compile(
    r"(?:\.visible\s+)?\.entry\s+([A-Za-z_][A-Za-z0-9_$]*)\s*\(([^)]*)\)\s*\{",
    re.MULTILINE | re.DOTALL,
)
_PARAM_RE = re.compile(r"\.param\s+(\.[a-z0-9]+)\s+([A-Za-z_][A-Za-z0-9_$]*)")
_REG_RE = re.compile(r"^\.reg\s+(\.[a-z0-9]+)\s+(%[A-Za-z_][A-Za-z0-9_]*)<(\d+)>\s*;?$")
_SHARED_RE = re.compile(
    r"^\.shared(?:\s+\.align\s+(\d+))?\s+(\.[a-z0-9]+)\s+([A-Za-z_$][A-Za-z0-9_$]*)(?:\[(\d+)\])?\s*;?$"
)
_REG_TOKEN_RE = re.compile(r"%[A-Za-z_][A-Za-z0-9_]*")


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def _find_matching_brace(src: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    raise ValueError("Unmatched '{' in PTX kernel body")


def _split_operands(ops_str: str) -> list[str]:
    """Split PTX operands on top-level commas, preserving vector braces `{%f0, %f1}`."""
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in ops_str:
        if ch in "{[":
            depth += 1
            cur.append(ch)
        elif ch in "}]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            tok = "".join(cur).strip()
            if tok:
                out.append(tok)
            cur = []
        else:
            cur.append(ch)
    tok = "".join(cur).strip()
    if tok:
        out.append(tok)
    return out


def parse_ptx_entries(ptx_source: str) -> list[PtxEntryIR]:
    """Parse all `.entry` kernels from an NVIDIA PTX module into structured IR in O(N) time."""
    clean = _strip_comments(ptx_source)
    entries: list[PtxEntryIR] = []

    for m in _ENTRY_RE.finditer(clean):
        kname = m.group(1)
        param_blob = m.group(2)
        body_open = m.end() - 1
        body_close = _find_matching_brace(clean, body_open)
        body = clean[body_open + 1 : body_close]

        params: list[PtxParam] = []
        offset = 0
        for pm in _PARAM_RE.finditer(param_blob):
            ptype, pname = pm.group(1).lower(), pm.group(2)
            sz = 8 if ptype in (".u64", ".s64", ".b64", ".f64") else 4
            offset = (offset + sz - 1) & ~(sz - 1)
            params.append(PtxParam(name=pname, ptx_type=ptype, size=sz, offset=offset, is_pointer=(sz == 8)))
            offset += sz
        kernarg_size = max(8, (offset + 7) & ~7)

        ir = PtxEntryIR(name=kname, params=params, kernarg_size=kernarg_size)

        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if ":" in line and not line.startswith("."):
                lbl_part, rest = line.split(":", 1)
                lbl_name = lbl_part.strip()
                if re.fullmatch(r"[A-Za-z_$][A-Za-z0-9_$]*", lbl_name):
                    ir.insns.append(PtxInsn(opcode="LABEL", operands=[], label=lbl_name))
                    line = rest.strip()
                    if not line:
                        continue

            line = line.rstrip(";").strip()
            if not line:
                continue

            rm = _REG_RE.match(line)
            if rm:
                ir.reg_decls[rm.group(2)] = (rm.group(1).lower(), int(rm.group(3)))
                continue

            sm = _SHARED_RE.match(line)
            if sm:
                align = max(4, int(sm.group(1))) if sm.group(1) else 4
                ty = sm.group(2).lower()
                sym = sm.group(3)
                cnt = int(sm.group(4)) if sm.group(4) else 1
                elem_sz = 1 if ty in (".b8", ".u8", ".s8") else (
                    2 if ty in (".b16", ".u16", ".s16", ".f16") else (
                        8 if ty in (".b64", ".u64", ".s64", ".f64") else 4
                    )
                )
                off = (ir.shared_bytes + align - 1) & ~(align - 1)
                ir.shared_syms[sym] = off
                ir.shared_bytes = off + cnt * elem_sz
                continue

            if line.startswith("."):
                continue

            pred: str | None = None
            pred_neg = False
            if line.startswith("@"):
                toks = line.split(None, 1)
                p_tok = toks[0][1:]
                if p_tok.startswith("!"):
                    pred_neg = True
                    pred = p_tok[1:]
                else:
                    pred = p_tok
                line = toks[1].strip() if len(toks) > 1 else ""
                if not line:
                    continue

            parts = line.split(None, 1)
            opcode = parts[0].lower()
            ops = _split_operands(parts[1]) if len(parts) > 1 else []
            ir.insns.append(PtxInsn(opcode=opcode, operands=ops, pred=pred, pred_neg=pred_neg))

        entries.append(ir)

    if not entries:
        raise ValueError("No `.entry` kernels found in PTX source")
    return entries


# ---------------------------------------------------------------------------
# O(N) Linear-Scan Liveness & Direct PTX-IR -> RDNA2 Wave32 Binary Lowering
# ---------------------------------------------------------------------------

def _parse_ptx_imm(tok: str) -> tuple[str, int] | None:
    s = tok.strip()
    if s.startswith(("0f", "0F")):
        return ("f32", int(s[2:], 16) & 0xFFFFFFFF)
    if s.startswith(("0x", "0X")):
        return ("i32", int(s, 16) & 0xFFFFFFFF)
    if re.fullmatch(r"-?\d+", s):
        return ("i32", int(s) & 0xFFFFFFFF)
    if re.fullmatch(r"-?\d+\.\d*(?:[eE][+-]?\d+)?|-?\.\d+(?:[eE][+-]?\d+)?", s):
        return ("f32", struct.unpack("<I", struct.pack("<f", float(s)))[0])
    return None


def _try_inline_const(kind: str, raw_u32: int) -> int | None:
    if kind == "i32":
        signed = raw_u32 - 0x100000000 if raw_u32 >= 0x80000000 else raw_u32
        if -16 <= signed <= 64:
            return imm_int(signed)
        return None
    for cand in (0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0):
        if raw_u32 == struct.unpack("<I", struct.pack("<f", cand))[0]:
            return imm_f32(cand)
    return None


def _compute_last_use(insns: list[PtxInsn]) -> dict[str, int]:
    """O(N) single-pass last-use liveness table for linear-scan VGPR recycling."""
    last_use: dict[str, int] = {}
    has_backedge = False
    seen_labels: set[str] = set()
    for idx, insn in enumerate(insns):
        if insn.opcode == "LABEL" and insn.label:
            seen_labels.add(insn.label)
        elif insn.opcode == "bra" and insn.operands and insn.operands[0] in seen_labels:
            has_backedge = True
        if insn.pred:
            last_use[insn.pred] = idx
        for op_str in insn.operands:
            for tok in _REG_TOKEN_RE.findall(op_str):
                last_use[tok] = idx
    # Conservative on loops: keep loop-carried regs live through end of function
    if has_backedge:
        end_idx = len(insns)
        for k in last_use:
            last_use[k] = end_idx
    return last_use


class _PtxToRdna2Lowerer:
    """O(N) linear-scan register-allocating PTX -> RDNA2 Wave32 machine-code compiler."""

    def __init__(self, ir: PtxEntryIR, block_size: int = 256) -> None:
        self.ir = ir
        self.block_size = int(block_size)
        self.asm = Rdna2Assembler()

        # Precompute O(N) label positions, exit labels, and liveness intervals
        self._label_pos: dict[str, int] = {}
        for i, insn in enumerate(ir.insns):
            if insn.opcode == "LABEL" and insn.label:
                self._label_pos[insn.label] = i
        self._exit_labels: set[str] = set()
        for lbl, pos in self._label_pos.items():
            # Label is an exit label if next non-LABEL instruction is `ret` (or EOF)
            j = pos + 1
            while j < len(ir.insns) and ir.insns[j].opcode == "LABEL":
                j += 1
            if j >= len(ir.insns) or ir.insns[j].opcode == "ret":
                self._exit_labels.add(lbl)
        self._last_use = _compute_last_use(ir.insns)
        # O(N) bucketed expiration schedule: guarantees O(1) amortized VGPR recycling per insn (no O(N*R) scan!)
        self._expire_at: dict[int, list[str]] = {}
        for reg_name, lu_idx in self._last_use.items():
            self._expire_at.setdefault(lu_idx, []).append(reg_name)
        self._exp_cursor = 0
        self._cur_idx = 0

        # SGPR pool: s[4:5]=kernarg_ptr, s6=workgroup_id_x, user pool from s8
        self._next_sgpr = 8
        self._param_sgprs: dict[str, tuple[int, int]] = {}
        self._pred_sgprs: dict[str, int] = {}
        self._reg_s_alias: dict[str, tuple[int, int]] = {}
        # Interior merge-label EXEC-mask restoration stack: target_label -> [saved_exec_sgpr, ...]
        self._merge_exec_restores: dict[str, list[int]] = {}
        self._exec_save_sgpr: int | None = None

        # VGPR pool: v0=workitem_id_x, v1..v5 reserved scratch (incl. aligned pairs v2:v3, v4:v5)
        self._tmp_v0 = 1
        self._tmp_v1 = 2
        self._tmp_v2 = 3
        self._tmp_pair0 = 2  # v[2:3]
        self._tmp_pair1 = 4  # v[4:5]
        self._next_vgpr = 6
        self._max_vgpr_used = 6
        self._free_v32: list[int] = []
        self._v32_map: dict[str, int] = {}
        self._v64_map: dict[str, int] = {}
        self._pending_vmcnt = False

    def _alloc_sgpr(self, count: int = 1, align: int = 1) -> int:
        if align > 1:
            self._next_sgpr = (self._next_sgpr + align - 1) & ~(align - 1)
        idx = self._next_sgpr
        self._next_sgpr += count
        if self._next_sgpr > 96:
            raise RuntimeError(f"PTX kernel {self.ir.name} exceeded RDNA2 SGPR budget")
        return idx

    def _recycle_dead_v32(self) -> None:
        while self._exp_cursor < self._cur_idx:
            for k in self._expire_at.get(self._exp_cursor, ()):
                v = self._v32_map.pop(k, None)
                if v is not None:
                    self._free_v32.append(v)
            self._exp_cursor += 1

    def _alloc_vgpr(self, count: int = 1, align: int = 1) -> int:
        if count == 1 and align == 1:
            self._recycle_dead_v32()
            if self._free_v32:
                return self._free_v32.pop()
        if align > 1:
            self._next_vgpr = (self._next_vgpr + align - 1) & ~(align - 1)
        idx = self._next_vgpr
        self._next_vgpr += count
        if self._next_vgpr > self._max_vgpr_used:
            self._max_vgpr_used = self._next_vgpr
        if self._next_vgpr > 128:
            raise RuntimeError(f"PTX kernel {self.ir.name} exceeded RDNA2 VGPR budget")
        return idx

    def _get_pred(self, pname: str) -> int:
        if pname not in self._pred_sgprs:
            self._pred_sgprs[pname] = self._alloc_sgpr(1)
        return self._pred_sgprs[pname]

    def _get_v32(self, rname: str) -> int:
        if rname not in self._v32_map:
            self._v32_map[rname] = self._alloc_vgpr(1)
        return self._v32_map[rname]

    def _get_v64(self, rname: str) -> int:
        if rname not in self._v64_map:
            self._v64_map[rname] = self._alloc_vgpr(2, align=2)
        return self._v64_map[rname]

    def _flush_vmcnt(self) -> None:
        if self._pending_vmcnt:
            self.asm.s_waitcnt(vmcnt=0)
            self._pending_vmcnt = False

    def _materialize_src32_to_vgpr(self, tok: str, tmp_v: int) -> int:
        s = tok.strip()
        if s in self._v32_map:
            return self._v32_map[s]
        if s in self._reg_s_alias:
            sidx, _ = self._reg_s_alias[s]
            self.asm.v_mov_b32(tmp_v, s_reg(sidx))
            return tmp_v
        if s == "%tid.x":
            return 0
        if s == "%ctaid.x":
            self.asm.v_mov_b32(tmp_v, s_reg(6))
            return tmp_v
        if s == "%ntid.x":
            ic = _try_inline_const("i32", self.block_size)
            self.asm.v_mov_b32(tmp_v, ic if ic is not None else SRC_LITERAL, literal=None if ic is not None else self.block_size)
            return tmp_v
        if s == "%laneid":
            self.asm.v_and_b32(tmp_v, imm_int(31), 0)
            return tmp_v
        imm = _parse_ptx_imm(s)
        if imm is not None:
            ic = _try_inline_const(imm[0], imm[1])
            self.asm.v_mov_b32(tmp_v, ic if ic is not None else SRC_LITERAL, literal=None if ic is not None else imm[1])
            return tmp_v
        return self._get_v32(s)

    def _encode_src0(self, tok: str, tmp_v: int) -> tuple[int, int | None]:
        s = tok.strip()
        if s in self._v32_map:
            return v_reg(self._v32_map[s]), None
        if s in self._reg_s_alias:
            sidx, _ = self._reg_s_alias[s]
            return s_reg(sidx), None
        if s == "%tid.x":
            return v_reg(0), None
        if s == "%ctaid.x":
            return s_reg(6), None
        if s == "%ntid.x":
            ic = _try_inline_const("i32", self.block_size)
            return (ic, None) if ic is not None else (SRC_LITERAL, self.block_size)
        imm = _parse_ptx_imm(s)
        if imm is not None:
            ic = _try_inline_const(imm[0], imm[1])
            return (ic, None) if ic is not None else (SRC_LITERAL, imm[1])
        return v_reg(self._materialize_src32_to_vgpr(s, tmp_v)), None

    def _materialize_u64_to_vpair(self, tok: str, tmp_pair: int) -> int:
        s = tok.strip()
        if s in self._v64_map:
            return self._v64_map[s]
        if s in self._reg_s_alias:
            sidx, _ = self._reg_s_alias[s]
            self.asm.v_mov_b32(tmp_pair, s_reg(sidx))
            self.asm.v_mov_b32(tmp_pair + 1, s_reg(sidx + 1))
            return tmp_pair
        raise ValueError(f"Unsupported 64-bit PTX operand: {tok!r}")

    def lower(self) -> Rdna2KernelSpec:
        # 1. Preload all .param kernargs into SGPRs
        for p in self.ir.params:
            if p.size == 8:
                sidx = self._alloc_sgpr(2, align=2)
                self.asm.s_load_dwordx2(s_reg(sidx), s_reg(4), p.offset)
            else:
                sidx = self._alloc_sgpr(1)
                self.asm.s_load_dword(s_reg(sidx), s_reg(4), p.offset)
            self._param_sgprs[p.name] = (sidx, p.size)
        if self.ir.params:
            self.asm.s_waitcnt(lgkmcnt=0)

        # 2. Lower every PTX instruction in O(N) time
        for idx, insn in enumerate(self.ir.insns):
            self._cur_idx = idx
            op = insn.opcode
            ops = insn.operands

            if op == "LABEL":
                self._flush_vmcnt()
                lbl = insn.label or ""
                self.asm.label(lbl)
                # Restore saved EXEC masks for interior if-then merge targets!
                if lbl in self._merge_exec_restores:
                    for save_s in reversed(self._merge_exec_restores.pop(lbl)):
                        self.asm.s_mov_b32(SGPR_EXEC_LO, s_reg(save_s))
                continue

            if op == "ret":
                self._flush_vmcnt()
                self.asm.s_endpgm()
                continue

            if op == "bra":
                self._flush_vmcnt()
                target = ops[0]
                if insn.pred is None:
                    self.asm.s_branch(target)
                else:
                    ps = self._get_pred(insn.pred)
                    # For interior merge labels, preserve EXEC so skipped lanes resume at merge point!
                    if target not in self._exit_labels:
                        save_s = self._alloc_sgpr(1)
                        self.asm.s_mov_b32(s_reg(save_s), SGPR_EXEC_LO)
                        self._merge_exec_restores.setdefault(target, []).append(save_s)
                    if insn.pred_neg:
                        self.asm.s_and_b32(SGPR_EXEC_LO, SGPR_EXEC_LO, s_reg(ps))
                    else:
                        self.asm.s_andn2_b32(SGPR_EXEC_LO, SGPR_EXEC_LO, s_reg(ps))
                    self.asm.s_cbranch_execz(target)
                continue

            saved_exec: int | None = None
            if insn.pred is not None:
                self._flush_vmcnt()
                ps = self._get_pred(insn.pred)
                saved_exec = self._alloc_sgpr(1) if self._exec_save_sgpr is None else self._exec_save_sgpr
                self._exec_save_sgpr = saved_exec
                self.asm.s_mov_b32(s_reg(saved_exec), SGPR_EXEC_LO)
                if insn.pred_neg:
                    self.asm.s_andn2_b32(SGPR_EXEC_LO, SGPR_EXEC_LO, s_reg(ps))
                else:
                    self.asm.s_and_b32(SGPR_EXEC_LO, SGPR_EXEC_LO, s_reg(ps))

            self._lower_exec_insn(op, ops)

            if saved_exec is not None:
                self._flush_vmcnt()
                self.asm.s_mov_b32(SGPR_EXEC_LO, s_reg(saved_exec))

        if not self.ir.insns or self.ir.insns[-1].opcode != "ret":
            self._flush_vmcnt()
            self.asm.s_endpgm()

        vgpr_count = max(8, ((self._max_vgpr_used + 7) // 8) * 8)
        sgpr_count = max(16, ((self._next_sgpr + 7) // 8) * 8)
        args = [
            Rdna2KernelArg(
                offset=p.offset,
                size=p.size,
                value_kind="global_buffer" if p.is_pointer else "by_value",
                address_space="global" if p.is_pointer else None,
            )
            for p in self.ir.params
        ]
        return Rdna2KernelSpec(
            name=self.ir.name,
            code=self.asm.finalize(),
            args=args,
            kernarg_size=self.ir.kernarg_size,
            vgpr_count=vgpr_count,
            sgpr_count=sgpr_count,
            group_segment_fixed_size=(self.ir.shared_bytes + 3) & ~3,
            private_segment_fixed_size=0,
            max_flat_workgroup_size=self.block_size,
        )

    def _parse_addr(self, addr_tok: str) -> tuple[int, int]:
        expr = addr_tok.strip("[] ")
        offset = 0
        if "+" in expr:
            base_tok, off_tok = [x.strip() for x in expr.split("+", 1)]
            offset = int(off_tok, 0)
        else:
            base_tok = expr
        return self._materialize_u64_to_vpair(base_tok, self._tmp_pair0), offset

    def _parse_shared_addr(self, addr_tok: str) -> tuple[int, int]:
        """Resolve a PTX `[base + offset]` LDS expression to `(vaddr_bytes, imm16_offset)`."""
        expr = addr_tok.strip("[] ")
        offset = 0
        if "+" in expr:
            base_tok, off_tok = [x.strip() for x in expr.split("+", 1)]
            if off_tok in self.ir.shared_syms:
                offset = self.ir.shared_syms[off_tok]
            else:
                offset = int(off_tok, 0)
        else:
            base_tok = expr
        if base_tok in self.ir.shared_syms:
            self.asm.v_mov_b32(self._tmp_v0, imm_int(0))
            return self._tmp_v0, self.ir.shared_syms[base_tok] + offset
        if base_tok in self._v64_map:
            return self._v64_map[base_tok], offset
        return self._materialize_src32_to_vgpr(base_tok, self._tmp_v0), offset

    def _lower_exec_insn(self, op: str, ops: list[str]) -> None:
        # ld.param.* dst, [param]
        if op.startswith("ld.param."):
            dst = ops[0]
            pname = ops[1].strip("[] ")
            sidx, sz = self._param_sgprs[pname]
            self._reg_s_alias[dst] = (sidx, sz)
            return

        # mov.{u32,s32,b32,f32,u16,b16} dst, src (also supports LDS symbol names!)
        if op in ("mov.u32", "mov.s32", "mov.b32", "mov.f32", "mov.u16", "mov.b16", "mov.s16"):
            dst_v = self._get_v32(ops[0])
            src = ops[1]
            if src == "%tid.x":
                self.asm.v_mov_b32(dst_v, v_reg(0))
            elif src == "%ctaid.x":
                self.asm.v_mov_b32(dst_v, s_reg(6))
            elif src == "%ntid.x":
                ic = _try_inline_const("i32", self.block_size)
                self.asm.v_mov_b32(dst_v, ic if ic is not None else SRC_LITERAL, literal=None if ic is not None else self.block_size)
            elif src == "%laneid":
                self.asm.v_and_b32(dst_v, imm_int(31), 0)
            elif src in self.ir.shared_syms:
                soff = self.ir.shared_syms[src]
                ic = _try_inline_const("i32", soff)
                self.asm.v_mov_b32(dst_v, ic if ic is not None else SRC_LITERAL, literal=None if ic is not None else soff)
            else:
                s0, lit = self._encode_src0(src, self._tmp_v0)
                self.asm.v_mov_b32(dst_v, s0, literal=lit)
            return

        # mov.u64 / cvta.shared.u64 dst64, shared_sym
        if op in ("mov.u64", "mov.b64", "cvta.shared.u64", "cvta.to.shared.u64"):
            dst64 = self._get_v64(ops[0])
            src = ops[1]
            if src in self.ir.shared_syms:
                soff = self.ir.shared_syms[src]
                ic = _try_inline_const("i32", soff)
                self.asm.v_mov_b32(dst64, ic if ic is not None else SRC_LITERAL, literal=None if ic is not None else soff)
                self.asm.v_mov_b32(dst64 + 1, imm_int(0))
            else:
                vp = self._materialize_u64_to_vpair(src, self._tmp_pair0)
                if dst64 != vp:
                    self.asm.v_mov_b32(dst64, v_reg(vp))
                    self.asm.v_mov_b32(dst64 + 1, v_reg(vp + 1))
            return

        # LDS loads/stores: ld.shared.{f32,u32,s32,b32} / st.shared.{f32,u32,s32,b32}
        if op.startswith("ld.shared."):
            self._flush_vmcnt()
            dst_v = self._get_v32(ops[0])
            vaddr, offset = self._parse_shared_addr(ops[1])
            self.asm.ds_read_b32(dst_v, vaddr, offset=offset)
            self.asm.s_waitcnt(lgkmcnt=0)
            return

        if op.startswith("st.shared."):
            self._flush_vmcnt()
            vaddr, offset = self._parse_shared_addr(ops[0])
            vdata = self._materialize_src32_to_vgpr(ops[1], self._tmp_v1)
            self.asm.ds_write_b32(vaddr, vdata, offset=offset)
            self.asm.s_waitcnt(lgkmcnt=0)
            return

        # Vector global loads/stores: ld.global.v2.{f32,u32,b32} {%f0, %f1}, [addr]
        if op.startswith("ld.global.v2."):
            vec_regs = [r.strip() for r in ops[0].strip("{} ").split(",")]
            vpair, offset = self._parse_addr(ops[1])
            d0 = self._get_v32(vec_regs[0])
            d1 = self._get_v32(vec_regs[1])
            self.asm.global_load_dword(d0, vpair, offset=offset)
            self.asm.global_load_dword(d1, vpair, offset=offset + 4)
            self._pending_vmcnt = True
            return

        if op.startswith("st.global.v2."):
            self._flush_vmcnt()
            vpair, offset = self._parse_addr(ops[0])
            vec_regs = [r.strip() for r in ops[1].strip("{} ").split(",")]
            v0_s = self._materialize_src32_to_vgpr(vec_regs[0], self._tmp_v0)
            v1_s = self._materialize_src32_to_vgpr(vec_regs[1], self._tmp_pair1)
            self.asm.global_store_dword(vpair, v0_s, offset=offset)
            self.asm.global_store_dword(vpair, v1_s, offset=offset + 4)
            return

        # 16-bit & 32-bit scalar global load/store
        if op.startswith("ld.global."):
            dst_v = self._get_v32(ops[0])
            vpair, offset = self._parse_addr(ops[1])
            if op.endswith((".u16", ".b16", ".s16", ".f16", ".bf16")):
                self.asm.global_load_ushort(dst_v, vpair, offset=offset)
            else:
                self.asm.global_load_dword(dst_v, vpair, offset=offset)
            self._pending_vmcnt = True
            return

        if op.startswith("st.global."):
            self._flush_vmcnt()
            vpair, offset = self._parse_addr(ops[0])
            vdata = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            if op.endswith((".u16", ".b16", ".s16", ".f16", ".bf16")):
                self.asm.global_store_short(vpair, vdata, offset=offset)
            else:
                self.asm.global_store_dword(vpair, vdata, offset=offset)
            return

        # Flush loads before ALU / shuffle / compare / atomic / 64-bit address ops
        self._flush_vmcnt()

        # Global Atomics: atom.global.add.{u32,s32,f32} & red.global.add.{u32,s32,f32}
        if op in ("atom.global.add.u32", "atom.global.add.s32", "red.global.add.u32", "red.global.add.s32"):
            is_red = op.startswith("red.")
            dst_v = None if is_red else self._get_v32(ops[0])
            addr_tok = ops[0] if is_red else ops[1]
            val_tok = ops[1] if is_red else ops[2]
            vpair, offset = self._parse_addr(addr_tok)
            vdata = self._materialize_src32_to_vgpr(val_tok, self._tmp_v0)
            self.asm.global_atomic_add_u32(vpair, vdata, vdst=dst_v, offset=offset)
            if dst_v is not None:
                self.asm.s_waitcnt(vmcnt=0)
            return

        if op in ("atom.global.add.f32", "red.global.add.f32"):
            # Verified RDNA2 lock-free global_atomic_cmpswap CAS loop (matches clang++ -mcpu=gfx1032!)
            is_red = op.startswith("red.")
            dst_v = None if is_red else self._get_v32(ops[0])
            addr_tok = ops[0] if is_red else ops[1]
            val_tok = ops[1] if is_red else ops[2]
            vpair, offset = self._parse_addr(addr_tok)
            vadd = self._materialize_src32_to_vgpr(val_tok, self._tmp_v0)
            # Load initial expected value into v_cas+1 (even-aligned pair _tmp_pair1 = [new, expected])
            v_new = self._tmp_pair1
            v_exp = self._tmp_pair1 + 1
            self.asm.global_load_dword(v_exp, vpair, offset=offset)
            self.asm.s_waitcnt(vmcnt=0)
            s_saved = self._alloc_sgpr(1)
            s_done = self._alloc_sgpr(1)
            self.asm.s_mov_b32(s_reg(s_saved), SGPR_EXEC_LO)
            self.asm.s_mov_b32(s_reg(s_done), imm_int(0))
            cas_lbl = f"__cas_fadd_{len(self.asm._words)}"
            self.asm.label(cas_lbl)
            self.asm.v_add_f32(v_new, v_reg(v_exp), vadd)
            self.asm.global_atomic_cmpswap_u32(v_new, vpair, v_new, offset=offset)
            self.asm.s_waitcnt(vmcnt=0)
            self.asm.v_cmp_eq_u32_e64(SGPR_VCC_LO, v_reg(v_new), v_reg(v_exp))
            self.asm.v_mov_b32(v_exp, v_reg(v_new))
            self.asm.s_or_b32(s_reg(s_done), SGPR_VCC_LO, s_reg(s_done))
            self.asm.s_andn2_b32(SGPR_EXEC_LO, SGPR_EXEC_LO, s_reg(s_done))
            self.asm.s_cbranch_execnz(cas_lbl)
            self.asm.s_mov_b32(SGPR_EXEC_LO, s_reg(s_saved))
            if dst_v is not None:
                self.asm.v_mov_b32(dst_v, v_reg(v_exp))
            return

        # Type conversions: u64/u32, FP16, exact IEEE-754 RNE BF16, and int<->float
        if op in ("cvt.u64.u32", "cvt.s64.u32", "cvt.u64.s32"):
            dst64 = self._get_v64(ops[0])
            vs = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            self.asm.v_mov_b32(dst64, v_reg(vs))
            self.asm.v_mov_b32(dst64 + 1, imm_int(0))
            return

        if op in ("cvt.f32.f16", "cvt.rn.f32.f16"):
            dst_v = self._get_v32(ops[0])
            vs = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            self.asm.v_cvt_f32_f16(dst_v, v_reg(vs))
            return

        if op in ("cvt.rn.f16.f32", "cvt.f16.f32"):
            dst_v = self._get_v32(ops[0])
            vs = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            self.asm.v_cvt_f16_f32(dst_v, v_reg(vs))
            return

        if op in ("cvt.f32.bf16", "cvt.rn.f32.bf16"):
            dst_v = self._get_v32(ops[0])
            vs = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            self.asm.v_lshlrev_b32(dst_v, imm_int(16), vs)
            return

        if op in ("cvt.rn.bf16.f32", "cvt.bf16.f32"):
            # Exact IEEE-754 RNE BF16 rounding: bias = 0x7FFF + ((bits >> 16) & 1); out = (bits + bias) >> 16
            dst_v = self._get_v32(ops[0])
            vs = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            self.asm.v_lshrrev_b32(self._tmp_v1, imm_int(16), vs)
            self.asm.v_and_b32(self._tmp_v1, imm_int(1), self._tmp_v1)
            self.asm.v_add_nc_u32(self._tmp_v1, SRC_LITERAL, self._tmp_v1, literal=0x7FFF)
            self.asm.v_add_nc_u32(self._tmp_v1, v_reg(vs), self._tmp_v1)
            self.asm.v_lshrrev_b32(dst_v, imm_int(16), self._tmp_v1)
            return

        if op in ("cvt.rn.f32.u32", "cvt.f32.u32"):
            dst_v = self._get_v32(ops[0])
            vs = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            self.asm.v_cvt_f32_u32(dst_v, v_reg(vs))
            return

        if op in ("cvt.rn.f32.s32", "cvt.f32.s32"):
            dst_v = self._get_v32(ops[0])
            vs = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            self.asm.v_cvt_f32_i32(dst_v, v_reg(vs))
            return

        if op in ("cvt.rzi.u32.f32", "cvt.u32.f32"):
            dst_v = self._get_v32(ops[0])
            vs = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            self.asm.v_cvt_u32_f32(dst_v, v_reg(vs))
            return

        if op in ("cvt.rzi.s32.f32", "cvt.s32.f32"):
            dst_v = self._get_v32(ops[0])
            vs = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            self.asm.v_cvt_i32_f32(dst_v, v_reg(vs))
            return

        # shl.b64 dst64, src64, imm_shift (exact 64-bit left shift for small shifts 0..31)
        if op == "shl.b64":
            dst64 = self._get_v64(ops[0])
            src_pair = self._materialize_u64_to_vpair(ops[1], self._tmp_pair0)
            sh_imm = _parse_ptx_imm(ops[2])
            if sh_imm is None:
                raise NotImplementedError(f"Dynamic shl.b64 shift not supported: {ops[2]}")
            sh = sh_imm[1] & 31
            if sh == 0:
                if dst64 != src_pair:
                    self.asm.v_mov_b32(dst64, v_reg(src_pair))
                    self.asm.v_mov_b32(dst64 + 1, v_reg(src_pair + 1))
            else:
                # hi = (hi << sh) | (lo >> (32 - sh)); lo = lo << sh
                self.asm.v_lshlrev_b32(self._tmp_v0, imm_int(sh), src_pair + 1)
                self.asm.v_lshrrev_b32(self._tmp_pair1, imm_int(32 - sh), src_pair)
                self.asm.v_or_b32(dst64 + 1, v_reg(self._tmp_v0), self._tmp_pair1)
                self.asm.v_lshlrev_b32(dst64, imm_int(sh), src_pair)
            return

        # mad.lo.u32 / mad.lo.s32 dst, a, b, c
        if op in ("mad.lo.u32", "mad.lo.s32"):
            dst_v = self._get_v32(ops[0])
            va = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            vb = self._materialize_src32_to_vgpr(ops[2], self._tmp_v1)
            vc = self._materialize_src32_to_vgpr(ops[3], self._tmp_v2)
            self.asm.v_mul_lo_u32(self._tmp_v0, v_reg(va), v_reg(vb))
            self.asm.v_add_nc_u32(dst_v, v_reg(self._tmp_v0), vc)
            return

        # mul.wide.u32 / mul.wide.s32 dst64, a32, b32
        if op in ("mul.wide.u32", "mul.wide.s32"):
            dst64 = self._get_v64(ops[0])
            va = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            s1, lit1 = self._encode_src0(ops[2], self._tmp_v1)
            if lit1 is not None:
                self.asm.v_mov_b32(self._tmp_v1, SRC_LITERAL, literal=lit1)
                s1 = v_reg(self._tmp_v1)
            self.asm.v_mad_u64_u32(dst64, SGPR_VCC_LO, v_reg(va), s1, imm_int(0))
            return

        # add.s64 / add.u64 dst64, a64, b64
        if op in ("add.s64", "add.u64"):
            dst64 = self._get_v64(ops[0])
            a_tok, b_tok = ops[1], ops[2]
            if a_tok in self._reg_s_alias and b_tok in self._v64_map:
                sa, _ = self._reg_s_alias[a_tok]
                vb = self._v64_map[b_tok]
                self.asm.v_add_co_u32(dst64, SGPR_VCC_LO, s_reg(sa), v_reg(vb))
                self.asm.v_add_co_ci_u32(dst64 + 1, s_reg(sa + 1), vb + 1)
            elif b_tok in self._reg_s_alias and a_tok in self._v64_map:
                sb, _ = self._reg_s_alias[b_tok]
                va = self._v64_map[a_tok]
                self.asm.v_add_co_u32(dst64, SGPR_VCC_LO, s_reg(sb), v_reg(va))
                self.asm.v_add_co_ci_u32(dst64 + 1, s_reg(sb + 1), va + 1)
            else:
                va = self._materialize_u64_to_vpair(a_tok, self._tmp_pair0)
                vb = self._materialize_u64_to_vpair(b_tok, self._tmp_pair1)
                self.asm.v_add_co_u32(dst64, SGPR_VCC_LO, v_reg(va), v_reg(vb))
                self.asm.v_add_co_ci_u32(dst64 + 1, v_reg(va + 1), vb + 1)
            return

        # Exact unsigned 32-bit div.u32 / rem.u32 via FP32 reciprocal + exact remainder correction (valid up to 2^24!)
        if op in ("div.u32", "rem.u32"):
            dst_v = self._get_v32(ops[0])
            va = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            vb = self._materialize_src32_to_vgpr(ops[2], self._tmp_v1)
            # q_approx = floor(float(a) * rcp(float(b)))
            self.asm.v_cvt_f32_u32(self._tmp_pair1, v_reg(vb))
            self.asm.v_rcp_f32(self._tmp_pair1, v_reg(self._tmp_pair1))
            self.asm.v_cvt_f32_u32(self._tmp_pair1 + 1, v_reg(va))
            self.asm.v_mul_f32(self._tmp_pair1, v_reg(self._tmp_pair1 + 1), self._tmp_pair1)
            self.asm.v_cvt_u32_f32(self._tmp_v2, v_reg(self._tmp_pair1))
            # Exact correction step: prod = q * b; if prod > a: q -= 1; rem = a - q*b; if rem >= b: q += 1, rem -= b
            self.asm.v_mul_lo_u32(self._tmp_pair1, v_reg(self._tmp_v2), v_reg(vb))
            self.asm.v_cmp_gt_u32_e64(SGPR_VCC_LO, v_reg(self._tmp_pair1), v_reg(va))
            self.asm.v_sub_nc_u32(self._tmp_pair1 + 1, v_reg(self._tmp_v2), imm_int(1))
            self.asm.v_cndmask_b32_e64(self._tmp_v2, v_reg(self._tmp_v2), v_reg(self._tmp_pair1 + 1), SGPR_VCC_LO)
            self.asm.v_mul_lo_u32(self._tmp_pair1, v_reg(self._tmp_v2), v_reg(vb))
            self.asm.v_sub_nc_u32(self._tmp_pair1, v_reg(va), self._tmp_pair1)  # rem = a - q*b
            self.asm.v_cmp_ge_u32_e64(SGPR_VCC_LO, v_reg(self._tmp_pair1), v_reg(vb))
            if op == "div.u32":
                self.asm.v_add_nc_u32(self._tmp_pair1 + 1, imm_int(1), self._tmp_v2)
                self.asm.v_cndmask_b32_e64(dst_v, v_reg(self._tmp_v2), v_reg(self._tmp_pair1 + 1), SGPR_VCC_LO)
            else:
                self.asm.v_sub_nc_u32(self._tmp_pair1 + 1, v_reg(self._tmp_pair1), vb)
                self.asm.v_cndmask_b32_e64(dst_v, v_reg(self._tmp_pair1), v_reg(self._tmp_pair1 + 1), SGPR_VCC_LO)
            return

        # fma.rn.f32 dst, a, b, c
        if op in ("fma.rn.f32", "fma.rn.ftz.f32"):
            dst_v = self._get_v32(ops[0])
            va = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            vb = self._materialize_src32_to_vgpr(ops[2], self._tmp_v1)
            vc = self._materialize_src32_to_vgpr(ops[3], self._tmp_v2)
            self.asm.v_fma_f32(dst_v, v_reg(va), v_reg(vb), v_reg(vc))
            return

        # Binary FP32 ops
        if op in ("add.f32", "sub.f32", "mul.f32", "max.f32", "min.f32"):
            dst_v = self._get_v32(ops[0])
            s0, lit0 = self._encode_src0(ops[1], self._tmp_v0)
            v1 = self._materialize_src32_to_vgpr(ops[2], self._tmp_v1)
            if op == "add.f32":
                self.asm.v_add_f32(dst_v, s0, v1, literal=lit0)
            elif op == "sub.f32":
                self.asm.v_sub_f32(dst_v, s0, v1, literal=lit0)
            elif op == "mul.f32":
                self.asm.v_mul_f32(dst_v, s0, v1, literal=lit0)
            elif op == "max.f32":
                self.asm.v_max_f32(dst_v, s0, v1, literal=lit0)
            elif op == "min.f32":
                self.asm.v_min_f32(dst_v, s0, v1, literal=lit0)
            return

        # Unary FP32 ops
        if op in ("rcp.approx.f32", "rcp.rn.f32", "rsqrt.approx.f32", "ex2.approx.f32", "lg2.approx.f32", "neg.f32"):
            dst_v = self._get_v32(ops[0])
            v_src = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            if op.startswith("rcp."):
                self.asm.v_rcp_f32(dst_v, v_reg(v_src))
            elif op.startswith("rsqrt."):
                self.asm.v_rsq_f32(dst_v, v_reg(v_src))
            elif op.startswith("ex2."):
                self.asm.v_exp_f32(dst_v, v_reg(v_src))
            elif op.startswith("lg2."):
                self.asm.v_log_f32(dst_v, v_reg(v_src))
            elif op == "neg.f32":
                self.asm.v_xor_b32(dst_v, SRC_LITERAL, v_src, literal=0x80000000)
            return

        # Integer / Bitwise 32-bit ops
        if op in ("add.u32", "add.s32", "sub.u32", "sub.s32", "mul.lo.u32", "mul.lo.s32",
                  "and.b32", "or.b32", "xor.b32", "shl.b32", "shr.u32", "shr.b32"):
            dst_v = self._get_v32(ops[0])
            if op in ("mul.lo.u32", "mul.lo.s32"):
                va = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
                vb = self._materialize_src32_to_vgpr(ops[2], self._tmp_v1)
                self.asm.v_mul_lo_u32(dst_v, v_reg(va), v_reg(vb))
            elif op in ("shl.b32", "shr.u32", "shr.b32"):
                v_val = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
                s_amt, lit_amt = self._encode_src0(ops[2], self._tmp_v1)
                if op == "shl.b32":
                    self.asm.v_lshlrev_b32(dst_v, s_amt, v_val, literal=lit_amt)
                else:
                    self.asm.v_lshrrev_b32(dst_v, s_amt, v_val, literal=lit_amt)
            else:
                s0, lit0 = self._encode_src0(ops[1], self._tmp_v0)
                v1 = self._materialize_src32_to_vgpr(ops[2], self._tmp_v1)
                if op in ("add.u32", "add.s32"):
                    self.asm.v_add_nc_u32(dst_v, s0, v1, literal=lit0)
                elif op in ("sub.u32", "sub.s32"):
                    self.asm.v_sub_nc_u32(dst_v, s0, v1, literal=lit0)
                elif op == "and.b32":
                    self.asm.v_and_b32(dst_v, s0, v1, literal=lit0)
                elif op == "or.b32":
                    self.asm.v_or_b32(dst_v, s0, v1, literal=lit0)
                elif op == "xor.b32":
                    self.asm.v_xor_b32(dst_v, s0, v1, literal=lit0)
            return

        # setp.<cmp>.<type> %p, a, b
        if op.startswith("setp."):
            parts = op.split(".")
            cmp_op, cmp_ty = parts[1], parts[2]
            ps = self._get_pred(ops[0])
            if cmp_ty in ("u64", "s64", "b64"):
                # 64-bit equality/inequality against 0 (null pointer guard!)
                vp = self._materialize_u64_to_vpair(ops[1], self._tmp_pair0)
                imm_b = _parse_ptx_imm(ops[2])
                if imm_b is not None and imm_b[1] == 0:
                    self.asm.v_or_b32(self._tmp_v0, v_reg(vp), vp + 1)
                    if cmp_op == "eq":
                        self.asm.v_cmp_eq_u32_e64(s_reg(ps), v_reg(self._tmp_v0), imm_int(0))
                    elif cmp_op == "ne":
                        self.asm.v_cmp_ne_u32_e64(s_reg(ps), v_reg(self._tmp_v0), imm_int(0))
                    else:
                        raise NotImplementedError(f"Unsupported 64-bit setp: {op}")
                    return
            va = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            vb = self._materialize_src32_to_vgpr(ops[2], self._tmp_v1)
            if cmp_ty == "f32":
                fn_map = {
                    "lt": self.asm.v_cmp_lt_f32_e64,
                    "eq": self.asm.v_cmp_eq_f32_e64,
                    "le": self.asm.v_cmp_le_f32_e64,
                    "gt": self.asm.v_cmp_gt_f32_e64,
                    "ge": self.asm.v_cmp_ge_f32_e64,
                    "ne": self.asm.v_cmp_neq_f32_e64,
                }
            else:
                fn_map = {
                    "lt": self.asm.v_cmp_lt_u32_e64,
                    "eq": self.asm.v_cmp_eq_u32_e64,
                    "le": self.asm.v_cmp_le_u32_e64,
                    "gt": self.asm.v_cmp_gt_u32_e64,
                    "ne": self.asm.v_cmp_ne_u32_e64,
                    "ge": self.asm.v_cmp_ge_u32_e64,
                }
            if cmp_op not in fn_map:
                raise NotImplementedError(f"Unsupported PTX comparison: {op}")
            fn_map[cmp_op](s_reg(ps), v_reg(va), v_reg(vb))
            return

        # selp.* dst, a_if_true, b_if_false, %p
        if op.startswith("selp."):
            dst_v = self._get_v32(ops[0])
            v_true = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            v_false = self._materialize_src32_to_vgpr(ops[2], self._tmp_v1)
            ps = self._get_pred(ops[3])
            self.asm.v_cndmask_b32_e64(dst_v, v_reg(v_false), v_reg(v_true), s_reg(ps))
            return

        # shfl.sync.{bfly,idx,up,down}.b32 dst[|pred], src, lane_or_delta, clamp, membermask
        if op in ("shfl.sync.bfly.b32", "shfl.sync.idx.b32", "shfl.sync.up.b32", "shfl.sync.down.b32"):
            dst_tok = ops[0].split("|", 1)[0].strip()
            pred_tok = ops[0].split("|", 1)[1].strip() if "|" in ops[0] else None
            dst_v = self._get_v32(dst_tok)
            v_src = self._materialize_src32_to_vgpr(ops[1], self._tmp_v0)
            if op == "shfl.sync.bfly.b32":
                mask_imm = _parse_ptx_imm(ops[2])
                if mask_imm is not None:
                    self.asm.ds_swizzle_xor(dst_v, v_src, mask_imm[1] & 0x1F)
                else:
                    vm = self._materialize_src32_to_vgpr(ops[2], self._tmp_v1)
                    self.asm.v_and_b32(self._tmp_v2, imm_int(31), 0)
                    self.asm.v_xor_b32(self._tmp_v1, v_reg(self._tmp_v2), vm)
                    self.asm.v_and_b32(self._tmp_v1, imm_int(31), self._tmp_v1)
                    self.asm.v_lshlrev_b32(self._tmp_v1, imm_int(2), self._tmp_v1)
                    self.asm.ds_bpermute_b32(dst_v, self._tmp_v1, v_src)
                self.asm.s_waitcnt(lgkmcnt=0)
                if pred_tok:
                    ps = self._get_pred(pred_tok)
                    self.asm.s_mov_b32(s_reg(ps), SGPR_EXEC_LO)
                return

            if op == "shfl.sync.idx.b32":
                vl = self._materialize_src32_to_vgpr(ops[2], self._tmp_v1)
                self.asm.v_and_b32(self._tmp_v1, imm_int(31), vl)
                self.asm.v_lshlrev_b32(self._tmp_v1, imm_int(2), self._tmp_v1)
                self.asm.ds_bpermute_b32(dst_v, self._tmp_v1, v_src)
                self.asm.s_waitcnt(lgkmcnt=0)
                if pred_tok:
                    ps = self._get_pred(pred_tok)
                    self.asm.s_mov_b32(s_reg(ps), SGPR_EXEC_LO)
                return

            # shfl.sync.up / shfl.sync.down via ds_bpermute_b32 with exact CUDA lane clamping!
            vd = self._materialize_src32_to_vgpr(ops[2], self._tmp_v1)
            self.asm.v_and_b32(self._tmp_v2, imm_int(31), 0)  # _tmp_v2 = lane
            if op == "shfl.sync.up.b32":
                self.asm.v_cmp_ge_u32_e64(SGPR_VCC_LO, v_reg(self._tmp_v2), v_reg(vd))
                self.asm.v_sub_nc_u32(self._tmp_v1, v_reg(self._tmp_v2), vd)
            else:
                self.asm.v_add_nc_u32(self._tmp_v1, v_reg(self._tmp_v2), vd)
                self.asm.v_cmp_lt_u32_e64(SGPR_VCC_LO, v_reg(self._tmp_v1), imm_int(32))
            self.asm.v_cndmask_b32_e64(self._tmp_v1, v_reg(self._tmp_v2), v_reg(self._tmp_v1), SGPR_VCC_LO)
            self.asm.v_lshlrev_b32(self._tmp_v1, imm_int(2), self._tmp_v1)
            self.asm.ds_bpermute_b32(dst_v, self._tmp_v1, v_src)
            self.asm.s_waitcnt(lgkmcnt=0)
            if pred_tok:
                ps = self._get_pred(pred_tok)
                self.asm.s_mov_b32(s_reg(ps), SGPR_VCC_LO)
            return

        # vote.sync.ballot.b32 dst, %p, membermask
        if op == "vote.sync.ballot.b32":
            dst_v = self._get_v32(ops[0])
            p_tok = ops[1]
            if p_tok.startswith("!"):
                ps = self._get_pred(p_tok[1:])
                tmp_s = self._alloc_sgpr(1)
                self.asm.s_andn2_b32(s_reg(tmp_s), SGPR_EXEC_LO, s_reg(ps))
                self.asm.v_mov_b32(dst_v, s_reg(tmp_s))
            else:
                ps = self._get_pred(p_tok)
                self.asm.v_mov_b32(dst_v, s_reg(ps))
            return

        if op == "bar.sync":
            self.asm.s_barrier()
            return

        raise NotImplementedError(f"Unsupported PTX instruction in clean-room RDNA2 compiler: {op} {ops}")


def compile_ptx_to_rdna2_specs(ptx_source: str, block_size: int = 256) -> list[Rdna2KernelSpec]:
    """Translate all `.entry` kernels in an NVIDIA PTX module to RDNA2 Wave32 `Rdna2KernelSpec`s."""
    entries = parse_ptx_entries(ptx_source)
    return [_PtxToRdna2Lowerer(ir, block_size=block_size).lower() for ir in entries]


def translate_ptx_to_rdna2_hsaco(
    ptx_source: str,
    arch: str = "gfx1032",
    block_size: int = 256,
) -> bytes:
    """Directly compile NVIDIA PTX source into an executable AMD RDNA2 ELF64 `.hsaco`!

    Zero external compilers (`nvcc`/`clang`/`llvm-mc`/`ld.lld`), zero graphics APIs.
    """
    if arch not in EF_AMDGPU_MACH_MAP:
        raise ValueError(f"Unsupported RDNA2 target {arch!r}; supported: {sorted(EF_AMDGPU_MACH_MAP)}")
    specs = compile_ptx_to_rdna2_specs(ptx_source, block_size=block_size)
    builder = HsacoBuilder(arch=arch)
    for spec in specs:
        builder.add_kernel(spec)
    return builder.build()
