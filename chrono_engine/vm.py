"""Chrono Tier 2 — Single-Launch Persistent GPU Mega-Kernel Bytecode Engine (`ChronoVM`).

License: MITNC-1.0 (Chrono — https://github.com/phystools/Chrono)

Compiles sequences of row-wise tensor ops into a compact 64-byte/op L2-resident bytecode
stream executed in ONE single kernel launch (`chrono_vm_execute_f32`) with:
  - Row-local persistent execution across disjoint threadblocks (`grid = min(M, 64), block = 256`)
  - 100% deadlock-free across Windows WDDM, Linux CUDA/ROCm, and Apple Silicon Metal 3/4
  - L1/L2 cache residency across chained ops and zero inter-op host launch overhead
  - Exact pure-NumPy reference bytecode interpreter (`run_vm_program_ref`) for parity testing

Zero hard PyTorch dependency at import time.
"""

from __future__ import annotations

import ctypes
from ctypes import c_char_p, c_float, c_int, c_uint32, c_uint64, c_void_p
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
import struct
from typing import Any

import numpy as np

from .autotune import resolve_gpu_module, shared_lib_path

VM_OP_WORDS: int = 16
VM_OP_BYTES: int = 64
VM_NULL_OFFSET: int = 0xFFFFFFFF

VM_ACT_MODE_MAP: dict[str, int] = {
    "gelu": 0,
    "gelu_tanh": 0,
    "silu": 1,
    "swish": 1,
    "safe_softplus": 2,
    "softplus": 2,
    "relu": 3,
    "elu": 4,
}


class VmOpCode(IntEnum):
    """Exact opcode table matching `gpu_vm.gpu` and `metal/gpu_vm.metal`."""

    HALT = 0
    RESIDUAL_ADD = 1
    RMSNORM = 2
    LAYERNORM = 3
    BIAS_ACT = 4
    FWHT64 = 5
    SCALE_ORIENT = 6
    AXPBY = 7
    VEC_FMA = 8
    LINEAR_SCAN_STEP = 9
    WAVE32_GEMV = 10


def f32_to_u32(val: float) -> int:
    """Bitcast an IEEE-754 float32 scalar to an unsigned 32-bit integer."""
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def u32_to_f32(bits: int) -> float:
    """Bitcast an unsigned 32-bit integer back to an IEEE-754 float32 scalar."""
    return float(struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0])


@dataclass(frozen=True)
class VmSlice:
    """256-byte-aligned tensor slice inside a ChronoVM flat arena."""

    offset: int
    ptr: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: np.dtype

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= int(s)
        return n

    @property
    def rows(self) -> int:
        if len(self.shape) == 0:
            return 1
        if len(self.shape) == 1:
            return 1
        r = 1
        for s in self.shape[:-1]:
            r *= int(s)
        return r

    @property
    def cols(self) -> int:
        return int(self.shape[-1]) if len(self.shape) > 0 else 1


def _resolve_off(slot: VmSlice | int | None) -> int:
    if slot is None:
        return VM_NULL_OFFSET
    if isinstance(slot, VmSlice):
        return int(slot.offset)
    return int(slot)


def _infer_md(
    a: VmSlice | int | None,
    M: int | None,
    D: int | None,
) -> tuple[int, int]:
    if M is not None and D is not None:
        return int(M), int(D)
    if isinstance(a, VmSlice):
        eff_M = a.rows if M is None else int(M)
        eff_D = a.cols if D is None else int(D)
        return eff_M, eff_D
    raise ValueError("M and D must be provided explicitly when `a` is not a VmSlice")


def _ranges_overlap(start_a: int, size_a: int, start_b: int, size_b: int) -> bool:
    return size_a > 0 and size_b > 0 and (start_a < start_b + size_b) and (start_b < start_a + size_a)


def _validate_wave32_gemv_aliasing(
    off_a: int,
    off_b: int,
    off_c: int,
    off_out: int,
    M: int,
    N: int,
    K: int,
) -> None:
    """Reject unsafe WAVE32_GEMV buffer overlaps; allow row-local LDS in-place when K <= 1024."""
    if off_a == VM_NULL_OFFSET or off_b == VM_NULL_OFFSET or off_out == VM_NULL_OFFSET:
        return
    if M <= 0 or N <= 0 or K <= 0:
        return
    x_bytes = M * K * 4
    w_bytes = N * K * 4
    out_bytes = M * N * 4
    if _ranges_overlap(off_a, x_bytes, off_out, out_bytes):
        in_place_ok = (off_a == off_out) and (K <= 1024) and (N == K or M == 1)
        if not in_place_ok:
            raise ValueError(
                f"WAVE32_GEMV unsafe x/out overlap (off_a={off_a}, off_out={off_out}, "
                f"M={M}, N={N}, K={K}): in-place aliasing requires off_a == off_out, "
                f"K <= 1024, and (N == K or M == 1); otherwise allocate a separate output slice."
            )
    if _ranges_overlap(off_b, w_bytes, off_out, out_bytes):
        raise ValueError(
            f"WAVE32_GEMV weight/out overlap (off_b={off_b}, off_out={off_out}, M={M}, N={N}, K={K})"
        )
    if off_c != VM_NULL_OFFSET and _ranges_overlap(off_c, N * 4, off_out, out_bytes):
        raise ValueError(
            f"WAVE32_GEMV bias/out overlap (off_c={off_c}, off_out={off_out}, M={M}, N={N}, K={K})"
        )


def _resolve_act_mode(act: str | int) -> int:
    if isinstance(act, int):
        if act < 0 or act > 4:
            raise ValueError(f"Unsupported activation mode id: {act}")
        return int(act)
    key = act.lower()
    if key not in VM_ACT_MODE_MAP:
        raise ValueError(f"Unsupported activation '{act}'. Expected one of {sorted(VM_ACT_MODE_MAP)}")
    return VM_ACT_MODE_MAP[key]


class VmProgram:
    """Fluent bytecode builder producing 16 x uint32 (64 B) ChronoVM instructions."""

    def __init__(self) -> None:
        self._ops: list[tuple[int, ...]] = []

    def __len__(self) -> int:
        return len(self._ops)

    @property
    def num_ops(self) -> int:
        return len(self._ops)

    @property
    def max_rows(self) -> int:
        m = 0
        for op in self._ops:
            if op[0] == int(VmOpCode.HALT):
                break
            if op[2] > m:
                m = op[2]
        return m

    def add_op(
        self,
        opcode: VmOpCode | int,
        M: int,
        D: int,
        *,
        flags: int = 0,
        a: VmSlice | int | None = None,
        b: VmSlice | int | None = None,
        c: VmSlice | int | None = None,
        out: VmSlice | int | None = None,
        aux: VmSlice | int | None = None,
        param0: int = 0,
        param1: int = 0,
        param2: int = 0,
    ) -> "VmProgram":
        off_a = _resolve_off(a) & 0xFFFFFFFF
        off_b = _resolve_off(b) & 0xFFFFFFFF
        off_c = _resolve_off(c) & 0xFFFFFFFF
        off_out = _resolve_off(out) & 0xFFFFFFFF
        off_aux = _resolve_off(aux) & 0xFFFFFFFF
        if int(opcode) == int(VmOpCode.WAVE32_GEMV):
            _validate_wave32_gemv_aliasing(off_a, off_b, off_c, off_out, int(M), int(D), int(param0))
        word = (
            int(opcode) & 0xFFFFFFFF,
            int(flags) & 0xFFFFFFFF,
            int(M) & 0xFFFFFFFF,
            int(D) & 0xFFFFFFFF,
            off_a,
            off_b,
            off_c,
            off_out,
            off_aux,
            int(param0) & 0xFFFFFFFF,
            int(param1) & 0xFFFFFFFF,
            int(param2) & 0xFFFFFFFF,
            0,
            0,
            0,
            0,
        )
        self._ops.append(word)
        return self

    def residual_add(
        self,
        a: VmSlice | int,
        b: VmSlice | int | None,
        out: VmSlice | int,
        *,
        M: int | None = None,
        D: int | None = None,
        b_1d: bool = False,
    ) -> "VmProgram":
        eff_M, eff_D = _infer_md(a, M, D)
        flags = 1 if b_1d else 0
        return self.add_op(VmOpCode.RESIDUAL_ADD, eff_M, eff_D, flags=flags, a=a, b=b, out=out)

    def rmsnorm(
        self,
        a: VmSlice | int,
        out: VmSlice | int,
        *,
        weight: VmSlice | int | None = None,
        eps: float = 1e-6,
        M: int | None = None,
        D: int | None = None,
    ) -> "VmProgram":
        eff_M, eff_D = _infer_md(a, M, D)
        return self.add_op(
            VmOpCode.RMSNORM,
            eff_M,
            eff_D,
            a=a,
            b=weight,
            out=out,
            param0=f32_to_u32(eps),
        )

    def layernorm(
        self,
        a: VmSlice | int,
        out: VmSlice | int,
        *,
        gamma: VmSlice | int | None = None,
        beta: VmSlice | int | None = None,
        eps: float = 1e-5,
        M: int | None = None,
        D: int | None = None,
    ) -> "VmProgram":
        eff_M, eff_D = _infer_md(a, M, D)
        return self.add_op(
            VmOpCode.LAYERNORM,
            eff_M,
            eff_D,
            a=a,
            b=gamma,
            c=beta,
            out=out,
            param0=f32_to_u32(eps),
        )

    def bias_act(
        self,
        a: VmSlice | int,
        out: VmSlice | int,
        *,
        bias: VmSlice | int | None = None,
        act: str | int = "gelu",
        M: int | None = None,
        D: int | None = None,
    ) -> "VmProgram":
        eff_M, eff_D = _infer_md(a, M, D)
        mode = _resolve_act_mode(act)
        return self.add_op(
            VmOpCode.BIAS_ACT,
            eff_M,
            eff_D,
            a=a,
            b=bias,
            out=out,
            param0=mode,
        )

    def fwht64(
        self,
        a: VmSlice | int,
        out: VmSlice | int,
        *,
        normalize: bool = True,
        M: int | None = None,
        D: int | None = None,
    ) -> "VmProgram":
        eff_M, eff_D = _infer_md(a, M, D)
        if eff_D == 0 or (eff_D & 63) != 0:
            raise ValueError(f"OP_FWHT64 requires D > 0 and D % 64 == 0, got D={eff_D}")
        flags = 1 if normalize else 0
        return self.add_op(VmOpCode.FWHT64, eff_M, eff_D, flags=flags, a=a, out=out)

    def scale_orient(
        self,
        a: VmSlice | int,
        out: VmSlice | int | None,
        aux: VmSlice | int | None = None,
        *,
        eps: float = 1e-8,
        M: int | None = None,
        D: int | None = None,
    ) -> "VmProgram":
        eff_M, eff_D = _infer_md(a, M, D)
        return self.add_op(
            VmOpCode.SCALE_ORIENT,
            eff_M,
            eff_D,
            a=a,
            out=out,
            aux=aux,
            param0=f32_to_u32(eps),
        )

    def axpby(
        self,
        a: VmSlice | int,
        b: VmSlice | int | None,
        out: VmSlice | int,
        *,
        alpha: float = 1.0,
        beta: float = 1.0,
        M: int | None = None,
        D: int | None = None,
        b_1d: bool = False,
    ) -> "VmProgram":
        eff_M, eff_D = _infer_md(a, M, D)
        flags = 1 if b_1d else 0
        return self.add_op(
            VmOpCode.AXPBY,
            eff_M,
            eff_D,
            flags=flags,
            a=a,
            b=b,
            out=out,
            param0=f32_to_u32(alpha),
            param1=f32_to_u32(beta),
        )

    def vec_fma(
        self,
        a: VmSlice | int,
        b: VmSlice | int | None,
        c: VmSlice | int | None,
        out: VmSlice | int,
        *,
        M: int | None = None,
        D: int | None = None,
        b_1d: bool = False,
        c_1d: bool = False,
    ) -> "VmProgram":
        eff_M, eff_D = _infer_md(a, M, D)
        flags = (1 if b_1d else 0) | (2 if c_1d else 0)
        return self.add_op(
            VmOpCode.VEC_FMA,
            eff_M,
            eff_D,
            flags=flags,
            a=a,
            b=b,
            c=c,
            out=out,
        )

    def linear_scan_step(
        self,
        a: VmSlice | int,
        b: VmSlice | int | None,
        h_prev: VmSlice | int | None,
        out: VmSlice | int,
        *,
        aux: VmSlice | int | None = None,
        M: int | None = None,
        D: int | None = None,
        a_1d: bool = False,
        b_1d: bool = False,
    ) -> "VmProgram":
        """O(1) stateful linear recurrence step: `out = a * h_prev + b` (optional copy to `aux`)."""
        ref_slot = out if isinstance(out, VmSlice) else (h_prev if isinstance(h_prev, VmSlice) else a)
        eff_M, eff_D = _infer_md(ref_slot, M, D)
        flags = (1 if a_1d else 0) | (2 if b_1d else 0)
        return self.add_op(
            VmOpCode.LINEAR_SCAN_STEP,
            eff_M,
            eff_D,
            flags=flags,
            a=a,
            b=b,
            c=h_prev,
            out=out,
            aux=aux,
        )

    def wave32_gemv(
        self,
        x: VmSlice | int,
        weight: VmSlice | int,
        out: VmSlice | int,
        *,
        bias: VmSlice | int | None = None,
        act: str | int | None = None,
        M: int | None = None,
        N: int | None = None,
        K: int | None = None,
    ) -> "VmProgram":
        """Row-local Wave32 GEMV: `out[M, N] = act(x[M, K] @ weight[N, K]^T + bias[N])`."""
        eff_M = int(M) if M is not None else (x.rows if isinstance(x, VmSlice) else (out.rows if isinstance(out, VmSlice) else 0))
        eff_K = int(K) if K is not None else (x.cols if isinstance(x, VmSlice) else (weight.cols if isinstance(weight, VmSlice) else 0))
        eff_N = int(N) if N is not None else (out.cols if isinstance(out, VmSlice) else (weight.rows if isinstance(weight, VmSlice) else 0))
        if eff_M <= 0 or eff_N <= 0 or eff_K <= 0:
            raise ValueError(f"wave32_gemv requires positive (M, N, K), got ({eff_M}, {eff_N}, {eff_K})")
        act_mode = 0xFFFFFFFF if act is None else _resolve_act_mode(act)
        return self.add_op(
            VmOpCode.WAVE32_GEMV,
            eff_M,
            eff_N,
            a=x,
            b=weight,
            c=bias,
            out=out,
            param0=eff_K,
            param1=act_mode,
        )

    def halt(self) -> "VmProgram":
        return self.add_op(VmOpCode.HALT, 0, 0)

    def to_u32_array(self, append_halt: bool = True) -> np.ndarray:
        ops = list(self._ops)
        if append_halt and (not ops or ops[-1][0] != int(VmOpCode.HALT)):
            ops.append((0,) * VM_OP_WORDS)
        if not ops:
            return np.zeros((0, VM_OP_WORDS), dtype=np.uint32)
        return np.ascontiguousarray(np.asarray(ops, dtype=np.uint32))


# ---------------------------------------------------------------------------
# Pure-NumPy Flat Arena & Exact Bytecode Reference Interpreter
# ---------------------------------------------------------------------------

class VmRefArena:
    """256-byte-aligned CPU flat byte arena matching ChronoFlatArena layout."""

    ALIGN = 256

    def __init__(self, nbytes: int) -> None:
        aligned = ((int(nbytes) + self.ALIGN - 1) // self.ALIGN) * self.ALIGN
        self.buffer = np.zeros(aligned, dtype=np.uint8)
        self._offset = 0

    @property
    def capacity(self) -> int:
        return int(self.buffer.size)

    @property
    def used(self) -> int:
        return int(self._offset)

    def reset(self) -> None:
        self._offset = 0

    def alloc_slice(self, shape: tuple[int, ...], dtype: Any = np.float32) -> VmSlice:
        dt = np.dtype(dtype)
        shp = tuple(int(s) for s in shape)
        nbytes = int(np.prod(shp)) * dt.itemsize if shp else dt.itemsize
        off = ((self._offset + self.ALIGN - 1) // self.ALIGN) * self.ALIGN
        alloc_sz = max(nbytes, 16)
        if off + alloc_sz > self.capacity:
            raise MemoryError(f"VmRefArena exhausted (need {alloc_sz} B at off={off}, cap={self.capacity})")
        self._offset = off + alloc_sz
        return VmSlice(offset=off, ptr=off, nbytes=nbytes, shape=shp, dtype=dt)

    def upload(self, arr: np.ndarray, dst: VmSlice) -> None:
        a = np.ascontiguousarray(arr, dtype=dst.dtype)
        if a.nbytes != dst.nbytes:
            raise ValueError(f"Upload size mismatch: array {a.nbytes} B vs slice {dst.nbytes} B")
        self.buffer[dst.offset : dst.offset + dst.nbytes] = a.view(np.uint8).ravel()

    def download(self, src: VmSlice) -> np.ndarray:
        raw = self.buffer[src.offset : src.offset + src.nbytes].copy()
        return raw.view(src.dtype).reshape(src.shape)


def _ref_apply_act_f32(v: np.ndarray, mode: int) -> np.ndarray:
    x = np.asarray(v, dtype=np.float32)
    if mode == 0:  # GELU (tanh)
        c = np.float32(0.7978845608028654)
        return (np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c * (x + np.float32(0.044715) * x * x * x)))).astype(np.float32)
    if mode == 1:  # SiLU
        return (x / (np.float32(1.0) + np.exp(-x))).astype(np.float32)
    if mode == 2:  # SafeSoftplus
        return np.where(x > np.float32(20.0), x, np.log1p(np.exp(np.minimum(x, np.float32(20.0))))).astype(np.float32)
    if mode == 3:  # ReLU
        return np.maximum(x, np.float32(0.0)).astype(np.float32)
    # ELU
    return np.where(x > np.float32(0.0), x, np.exp(np.minimum(x, np.float32(0.0))) - np.float32(1.0)).astype(np.float32)


def _ref_fwht64_f32(x: np.ndarray, normalize: bool) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32).reshape(-1, 64).copy()
    h = 1
    while h < 64:
        arr = arr.reshape(-1, 64 // (2 * h), 2, h)
        a = arr[:, :, 0, :].copy()
        b = arr[:, :, 1, :].copy()
        arr[:, :, 0, :] = a + b
        arr[:, :, 1, :] = a - b
        arr = arr.reshape(-1, 64)
        h *= 2
    if normalize:
        arr *= np.float32(0.125)
    return arr.reshape(x.shape).astype(np.float32)


def _read_f32(buf: np.ndarray, off: int, shape: tuple[int, ...]) -> np.ndarray:
    n = 1
    for s in shape:
        n *= int(s)
    nbytes = n * 4
    return buf[off : off + nbytes].view(np.float32).reshape(shape).copy()


def _write_f32(buf: np.ndarray, off: int, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    buf[off : off + a.nbytes] = a.view(np.uint8).ravel()


def run_vm_program_ref(
    arena: VmRefArena | np.ndarray | bytearray,
    program: VmProgram | np.ndarray,
) -> np.ndarray:
    """Exact pure-NumPy reference interpreter for ChronoVM bytecode.

    Executes the compiled 16-word `uint32` program directly against the byte-addressed
    arena (mutating `arena` in place and returning the `np.uint8` arena view).
    """
    if isinstance(arena, VmRefArena):
        buf = arena.buffer
    elif isinstance(arena, bytearray):
        buf = np.frombuffer(arena, dtype=np.uint8)
    else:
        buf = np.asarray(arena, dtype=np.uint8).ravel()

    ops = program.to_u32_array(append_halt=False) if isinstance(program, VmProgram) else np.asarray(program, dtype=np.uint32)
    if ops.ndim == 1:
        ops = ops.reshape(-1, VM_OP_WORDS)
    if ops.ndim != 2 or ops.shape[1] != VM_OP_WORDS:
        raise ValueError(f"Expected bytecode shape (N, {VM_OP_WORDS}), got {ops.shape}")

    for idx in range(ops.shape[0]):
        w = ops[idx]
        opcode = int(w[0])
        if opcode == int(VmOpCode.HALT):
            break

        flags = int(w[1])
        M = int(w[2])
        D = int(w[3])
        off_a = int(w[4])
        off_b = int(w[5])
        off_c = int(w[6])
        off_out = int(w[7])
        off_aux = int(w[8])
        param0 = int(w[9])
        param1 = int(w[10])

        if M == 0 or D == 0:
            continue

        if opcode == int(VmOpCode.RESIDUAL_ADD):
            if off_a != VM_NULL_OFFSET and off_out != VM_NULL_OFFSET:
                a = _read_f32(buf, off_a, (M, D))
                if off_b != VM_NULL_OFFSET:
                    b = _read_f32(buf, off_b, (D,))[None, :] if (flags & 1) else _read_f32(buf, off_b, (M, D))
                    out = (a + b).astype(np.float32)
                else:
                    out = a
                _write_f32(buf, off_out, out)

        elif opcode == int(VmOpCode.RMSNORM):
            if off_a != VM_NULL_OFFSET and off_out != VM_NULL_OFFSET:
                a = _read_f32(buf, off_a, (M, D))
                eps = np.float32(u32_to_f32(param0))
                inv_rms = (np.float32(1.0) / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + eps)).astype(np.float32)
                y = (a * inv_rms).astype(np.float32)
                if off_b != VM_NULL_OFFSET:
                    w_vec = _read_f32(buf, off_b, (D,))
                    y = (y * w_vec[None, :]).astype(np.float32)
                _write_f32(buf, off_out, y)

        elif opcode == int(VmOpCode.LAYERNORM):
            if off_a != VM_NULL_OFFSET and off_out != VM_NULL_OFFSET:
                a = _read_f32(buf, off_a, (M, D))
                eps = np.float32(u32_to_f32(param0))
                mean = np.mean(a, axis=-1, keepdims=True, dtype=np.float32)
                diff = (a - mean).astype(np.float32)
                var = np.mean(diff * diff, axis=-1, keepdims=True, dtype=np.float32)
                inv_std = (np.float32(1.0) / np.sqrt(var + eps)).astype(np.float32)
                y = (diff * inv_std).astype(np.float32)
                if off_b != VM_NULL_OFFSET:
                    gamma = _read_f32(buf, off_b, (D,))
                    y = (y * gamma[None, :]).astype(np.float32)
                if off_c != VM_NULL_OFFSET:
                    beta = _read_f32(buf, off_c, (D,))
                    y = (y + beta[None, :]).astype(np.float32)
                _write_f32(buf, off_out, y)

        elif opcode == int(VmOpCode.BIAS_ACT):
            if off_a != VM_NULL_OFFSET and off_out != VM_NULL_OFFSET:
                a = _read_f32(buf, off_a, (M, D))
                if off_b != VM_NULL_OFFSET:
                    bias = _read_f32(buf, off_b, (D,))
                    v = (a + bias[None, :]).astype(np.float32)
                else:
                    v = a
                _write_f32(buf, off_out, _ref_apply_act_f32(v, param0))

        elif opcode == int(VmOpCode.FWHT64):
            if off_a != VM_NULL_OFFSET and off_out != VM_NULL_OFFSET:
                n_chunks = D >> 6
                if n_chunks > 0:
                    a = _read_f32(buf, off_a, (M, D))
                    norm = (flags & 1) != 0
                    eff_cols = n_chunks * 64
                    y = a.copy()
                    y[:, :eff_cols] = _ref_fwht64_f32(a[:, :eff_cols], normalize=norm)
                    _write_f32(buf, off_out, y)

        elif opcode == int(VmOpCode.SCALE_ORIENT):
            if off_a != VM_NULL_OFFSET:
                a = _read_f32(buf, off_a, (M, D))
                eps = np.float32(u32_to_f32(param0))
                mean_abs = np.mean(np.abs(a), axis=-1, dtype=np.float32)
                orient = np.where(np.sum(a, axis=-1, dtype=np.float32) < np.float32(0.0), np.float32(-1.0), np.float32(1.0))
                signed_sc = (orient * mean_abs).astype(np.float32)
                if off_aux != VM_NULL_OFFSET:
                    _write_f32(buf, off_aux, signed_sc)
                if off_out != VM_NULL_OFFSET:
                    inv_sc = (orient / (mean_abs + eps)).astype(np.float32)
                    _write_f32(buf, off_out, (a * inv_sc[:, None]).astype(np.float32))

        elif opcode == int(VmOpCode.AXPBY):
            if off_a != VM_NULL_OFFSET and off_out != VM_NULL_OFFSET:
                a = _read_f32(buf, off_a, (M, D))
                alpha = np.float32(u32_to_f32(param0))
                beta = np.float32(u32_to_f32(param1))
                if off_b != VM_NULL_OFFSET:
                    b = _read_f32(buf, off_b, (D,))[None, :] if (flags & 1) else _read_f32(buf, off_b, (M, D))
                    out = (alpha * a + beta * b).astype(np.float32)
                else:
                    out = (alpha * a).astype(np.float32)
                _write_f32(buf, off_out, out)

        elif opcode == int(VmOpCode.VEC_FMA):
            if off_a != VM_NULL_OFFSET and off_out != VM_NULL_OFFSET:
                a = _read_f32(buf, off_a, (M, D))
                if off_b != VM_NULL_OFFSET:
                    b = _read_f32(buf, off_b, (D,))[None, :] if (flags & 1) else _read_f32(buf, off_b, (M, D))
                else:
                    b = np.float32(1.0)
                if off_c != VM_NULL_OFFSET:
                    c = _read_f32(buf, off_c, (D,))[None, :] if (flags & 2) else _read_f32(buf, off_c, (M, D))
                else:
                    c = np.float32(0.0)
                _write_f32(buf, off_out, (a * b + c).astype(np.float32))

        elif opcode == int(VmOpCode.LINEAR_SCAN_STEP):
            if off_a != VM_NULL_OFFSET and (off_out != VM_NULL_OFFSET or off_aux != VM_NULL_OFFSET):
                a = _read_f32(buf, off_a, (D,))[None, :] if (flags & 1) else _read_f32(buf, off_a, (M, D))
                if off_b != VM_NULL_OFFSET:
                    b = _read_f32(buf, off_b, (D,))[None, :] if (flags & 2) else _read_f32(buf, off_b, (M, D))
                else:
                    b = np.float32(0.0)
                h_prev = _read_f32(buf, off_c, (M, D)) if off_c != VM_NULL_OFFSET else np.float32(0.0)
                h_new = (a * h_prev + b).astype(np.float32)
                if off_out != VM_NULL_OFFSET:
                    _write_f32(buf, off_out, h_new)
                if off_aux != VM_NULL_OFFSET:
                    _write_f32(buf, off_aux, h_new)

        elif opcode == int(VmOpCode.WAVE32_GEMV):
            K = param0
            act_mode = param1
            if off_a != VM_NULL_OFFSET and off_b != VM_NULL_OFFSET and off_out != VM_NULL_OFFSET and K > 0:
                _validate_wave32_gemv_aliasing(off_a, off_b, off_c, off_out, M, D, K)
                x = _read_f32(buf, off_a, (M, K))
                w_mat = _read_f32(buf, off_b, (D, K))
                y = np.matmul(x, w_mat.T).astype(np.float32)
                if off_c != VM_NULL_OFFSET:
                    bias = _read_f32(buf, off_c, (D,))
                    y = (y + bias[None, :]).astype(np.float32)
                if act_mode != 0xFFFFFFFF:
                    y = _ref_apply_act_f32(y, act_mode)
                _write_f32(buf, off_out, y)

        else:
            raise ValueError(f"Unknown ChronoVM opcode {opcode} at instruction {idx}")

    return buf


def cvm_native_available() -> bool:
    """Return True iff `cvm_create` is exported by the built `chrono_physics_host` shared library."""
    lib_p = shared_lib_path("chrono_engine_host")
    if not lib_p.exists():
        return False
    try:
        lib = ctypes.CDLL(str(lib_p))
        return hasattr(lib, "cvm_create")
    except OSError:
        return False


class ChronoVM:
    """Single-launch persistent GPU mega-kernel bytecode execution engine."""

    def __init__(
        self,
        backend: str = "auto",
        device_id: int = -1,
        module_path: str | Path | None = None,
        arena_mb: float = 32.0,
    ) -> None:
        lib_p = shared_lib_path("chrono_engine_host")
        if not lib_p.exists():
            raise FileNotFoundError(
                f"Chrono native host library not found at {lib_p}. Run `chrono-engine-build` first."
            )
        self.lib = ctypes.CDLL(str(lib_p))
        if not hasattr(self.lib, "cvm_create"):
            raise RuntimeError(
                f"ChronoVM C-ABI symbol `cvm_create` not found in {lib_p}. Rebuild `chrono_physics_host`."
            )
        mod_p, eff_backend, profile = resolve_gpu_module(
            kind="all", backend=backend, module_path=module_path, device_id=device_id
        )
        self._bind_signatures()
        self.handle = self.lib.cvm_create(
            eff_backend.encode("utf-8"), int(device_id), str(mod_p).encode("utf-8")
        )
        if not self.handle:
            raise RuntimeError(
                f"Failed to initialize ChronoVM on backend={eff_backend} module={mod_p}"
            )
        self.backend_name = eff_backend
        self.module_path = mod_p
        self.profile = profile
        self._arena_bytes = 0
        self._arena_base = 0
        if arena_mb > 0:
            self.init_arena(int(arena_mb * 1024 * 1024))

    def _bind_signatures(self) -> None:
        L = self.lib
        L.cvm_create.argtypes = [c_char_p, c_int, c_char_p]
        L.cvm_create.restype = c_void_p
        L.cvm_destroy.argtypes = [c_void_p]
        L.cvm_destroy.restype = None
        L.cvm_arena_init.argtypes = [c_void_p, c_uint64]
        L.cvm_arena_init.restype = c_int
        L.cvm_arena_reset.argtypes = [c_void_p]
        L.cvm_arena_reset.restype = c_int
        L.cvm_arena_alloc.argtypes = [c_void_p, c_uint64]
        L.cvm_arena_alloc.restype = c_uint64
        L.cvm_arena_base.argtypes = [c_void_p]
        L.cvm_arena_base.restype = c_uint64
        L.cvm_upload_pinned.argtypes = [c_void_p, c_uint64, c_void_p, c_uint64, c_int]
        L.cvm_upload_pinned.restype = c_int
        L.cvm_download_pinned.argtypes = [c_void_p, c_void_p, c_uint64, c_uint64]
        L.cvm_download_pinned.restype = c_int
        L.cvm_upload_program.argtypes = [c_void_p, c_void_p, c_uint32]
        L.cvm_upload_program.restype = c_int
        L.cvm_execute.argtypes = [c_void_p, c_uint32, c_uint32, c_int]
        L.cvm_execute.restype = c_int
        L.cvm_last_ms.argtypes = [c_void_p]
        L.cvm_last_ms.restype = c_float

        if hasattr(L, "cvm_execute_range"):
            L.cvm_execute_range.argtypes = [c_void_p, c_uint32, c_uint32, c_uint32, c_uint32, c_int]
            L.cvm_execute_range.restype = c_int
        if hasattr(L, "cvm_sync"):
            L.cvm_sync.argtypes = [c_void_p]
            L.cvm_sync.restype = c_int
        if hasattr(L, "cvm_arena_used"):
            L.cvm_arena_used.argtypes = [c_void_p]
            L.cvm_arena_used.restype = c_uint64
        if hasattr(L, "cvm_arena_capacity"):
            L.cvm_arena_capacity.argtypes = [c_void_p]
            L.cvm_arena_capacity.restype = c_uint64
        if hasattr(L, "cvm_get_backend_info"):
            L.cvm_get_backend_info.argtypes = [c_void_p, c_char_p, c_int]
            L.cvm_get_backend_info.restype = c_int
        if hasattr(L, "cvm_set_stream"):
            L.cvm_set_stream.argtypes = [c_void_p, c_uint64]
            L.cvm_set_stream.restype = c_int
        if hasattr(L, "cvm_reset_stream"):
            L.cvm_reset_stream.argtypes = [c_void_p]
            L.cvm_reset_stream.restype = c_int
        if hasattr(L, "cvm_get_stream"):
            L.cvm_get_stream.argtypes = [c_void_p]
            L.cvm_get_stream.restype = c_uint64

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.cvm_destroy(self.handle)
            self.handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "ChronoVM":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @property
    def last_ms(self) -> float:
        return float(self.lib.cvm_last_ms(self.handle))

    @property
    def arena_base(self) -> int:
        return int(self._arena_base)

    def backend_info(self) -> str:
        if not hasattr(self.lib, "cvm_get_backend_info"):
            return self.backend_name
        buf = ctypes.create_string_buffer(256)
        self.lib.cvm_get_backend_info(self.handle, buf, 256)
        return buf.value.decode("utf-8", errors="replace")

    def sync(self) -> None:
        if hasattr(self.lib, "cvm_sync"):
            if self.lib.cvm_sync(self.handle) != 0:
                raise RuntimeError("ChronoVM sync failed")

    def set_stream(self, ext_stream: int = 0) -> None:
        """Bind an external CUDA/HIP stream (`ext_stream == 0` binds default stream `0`); call `reset_stream()` to restore."""
        if not hasattr(self.lib, "cvm_set_stream"):
            raise RuntimeError("cvm_set_stream not exported by chrono_engine_host")
        if self.lib.cvm_set_stream(self.handle, int(ext_stream)) != 0:
            raise RuntimeError("cvm_set_stream failed")

    def reset_stream(self) -> None:
        """Restore ChronoVM's owned non-blocking GPU stream."""
        if not hasattr(self.lib, "cvm_reset_stream"):
            raise RuntimeError("cvm_reset_stream not exported by chrono_engine_host")
        if self.lib.cvm_reset_stream(self.handle) != 0:
            raise RuntimeError("cvm_reset_stream failed")

    def get_stream(self) -> int:
        """Return the currently bound raw CUDA/HIP stream pointer (`0` when bound to default stream)."""
        if not hasattr(self.lib, "cvm_get_stream"):
            raise RuntimeError("cvm_get_stream not exported by chrono_engine_host")
        return int(self.lib.cvm_get_stream(self.handle))

    # --- Arena Management ---

    def init_arena(self, nbytes: int) -> None:
        if self.lib.cvm_arena_init(self.handle, int(nbytes)) != 0:
            raise RuntimeError(f"Failed to allocate {nbytes} bytes in ChronoVM arena")
        self._arena_base = int(self.lib.cvm_arena_base(self.handle))
        self._arena_bytes = (
            int(self.lib.cvm_arena_capacity(self.handle))
            if hasattr(self.lib, "cvm_arena_capacity")
            else int(nbytes)
        )

    def reset_arena(self) -> None:
        if self.lib.cvm_arena_reset(self.handle) != 0:
            raise RuntimeError("cvm_arena_reset failed")

    def alloc_slice(self, shape: tuple[int, ...], dtype: Any = np.float32) -> VmSlice:
        dt = np.dtype(dtype)
        shp = tuple(int(s) for s in shape)
        nbytes = int(np.prod(shp)) * dt.itemsize if shp else dt.itemsize
        ptr = int(self.lib.cvm_arena_alloc(self.handle, max(nbytes, 16)))
        if ptr == 0:
            raise MemoryError(f"ChronoVM arena exhausted while allocating {nbytes} B for shape {shp}")
        offset = ptr - self._arena_base
        if offset < 0 or offset >= VM_NULL_OFFSET:
            raise OverflowError(f"Arena slice offset out of 32-bit range: {offset}")
        return VmSlice(offset=offset, ptr=ptr, nbytes=nbytes, shape=shp, dtype=dt)

    def upload_pinned(self, arr: np.ndarray, dst: VmSlice, *, sync: bool = False) -> None:
        a = np.ascontiguousarray(arr, dtype=dst.dtype)
        if a.nbytes != dst.nbytes:
            raise ValueError(f"Upload size mismatch: array {a.nbytes} B vs slice {dst.nbytes} B")
        rc = self.lib.cvm_upload_pinned(self.handle, dst.ptr, a.ctypes.data, int(a.nbytes), int(bool(sync)))
        if rc != 0:
            raise RuntimeError("cvm_upload_pinned failed")

    def download_pinned(self, src: VmSlice) -> np.ndarray:
        out = np.empty(src.shape, dtype=src.dtype)
        rc = self.lib.cvm_download_pinned(self.handle, out.ctypes.data, src.ptr, int(src.nbytes))
        if rc != 0:
            raise RuntimeError("cvm_download_pinned failed")
        return out

    # --- Program Upload & Single-Launch Execution ---

    def upload_program(self, program: VmProgram | np.ndarray, *, append_halt: bool = True) -> int:
        words = (
            program.to_u32_array(append_halt=append_halt)
            if isinstance(program, VmProgram)
            else np.ascontiguousarray(program, dtype=np.uint32)
        )
        if words.ndim == 1:
            words = words.reshape(-1, VM_OP_WORDS)
        if words.ndim != 2 or words.shape[1] != VM_OP_WORDS or words.shape[0] == 0:
            raise ValueError(f"Invalid bytecode array shape: {words.shape}")
        for row_idx in range(int(words.shape[0])):
            op_id = int(words[row_idx, 0])
            if op_id == int(VmOpCode.HALT):
                break
            if op_id == int(VmOpCode.WAVE32_GEMV):
                _validate_wave32_gemv_aliasing(
                    int(words[row_idx, 4]),
                    int(words[row_idx, 5]),
                    int(words[row_idx, 6]),
                    int(words[row_idx, 7]),
                    int(words[row_idx, 2]),
                    int(words[row_idx, 3]),
                    int(words[row_idx, 9]),
                )
        nops = int(words.shape[0])
        rc = self.lib.cvm_upload_program(self.handle, words.ctypes.data, nops)
        if rc != 0:
            raise RuntimeError("cvm_upload_program failed")
        return nops

    def execute(self, *, M: int = 0, max_blocks: int = 64, sync: bool = True) -> float:
        rc = self.lib.cvm_execute(self.handle, int(M), int(max_blocks), int(bool(sync)))
        if rc != 0:
            raise RuntimeError("cvm_execute failed")
        return self.last_ms if sync else 0.0

    def execute_range(
        self,
        start_op: int,
        count: int,
        *,
        M: int = 0,
        max_blocks: int = 64,
        sync: bool = True,
    ) -> float:
        if not hasattr(self.lib, "cvm_execute_range"):
            raise RuntimeError("cvm_execute_range not exported by chrono_physics_host")
        rc = self.lib.cvm_execute_range(
            self.handle, int(start_op), int(count), int(M), int(max_blocks), int(bool(sync))
        )
        if rc != 0:
            raise RuntimeError("cvm_execute_range failed")
        return self.last_ms if sync else 0.0
