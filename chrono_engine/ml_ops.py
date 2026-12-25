"""Chrono v4.2 — General-Purpose Zero-Copy Single-Pass ML/AI Compute SDK.

Exposes all 12 single-pass, register/cache-resident GPU kernels compiled into
Chrono's unified `chrono_all` module across NVIDIA CUDA (`sm_75..sm_120`),
AMD ROCm HIP (`gfx1032..gfx942`), and Apple Silicon Metal 3/4 (`Apple7..Apple10`):

  - Single-pass fused `residual_rmsnorm` & `residual_layernorm` (register-cached `D <= 1024`)
  - Single-pass fused `bias_act` & `bias_act_bwd` (`gelu`, `silu`, `safe_softplus`, `relu`, `elu`)
  - Single-pass fused `dwconv1d_ln` (causal/centered depthwise Conv1D + residual + LayerNorm)
  - Single-pass Flash-style online-softmax `attention_pool` (zero `[B, T]` materialization)
  - Register-resident 6-stage warp-shuffle `kron_fwht64` (0 SMEM bank conflicts)
  - Single-pass fused `unperm_bitpack` (zero-atomic warp-ballot 1-bit sign pack)
  - Single-pass bit-exact IEEE-754 RNE `unpack_bitplane_bf16` (`0.0` `torch.equal` parity)
  - Single-pass `scale_orient_1pass` (GPU optimal binary scale + sign orientation)
  - High-reuse tile-amortized `hcd_block128` + `hcd_full_pass` (`64` rows per `32 KB` FP16 `sH`
    load, per-batch `h_scale[e]`, uniform `dq != 0` zero-skip, zero-atomic sparse flip log)
  - Exact zero-atomic `sparse_delta_update` (`BH_out += dB_sparse @ H`, `0.000%` error)

Zero hard PyTorch dependency: works seamlessly with NumPy arrays (via double-buffered
pinned host staging pool) OR true zero-copy PyTorch CUDA/ROCm tensors via `.data_ptr()`!
"""

from __future__ import annotations

import ctypes
from ctypes import c_char_p, c_float, c_int, c_uint32, c_uint64, c_void_p
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .autotune import resolve_gpu_module, shared_lib_path

ACT_MODE_MAP: dict[str, int] = {
    "gelu": 0,
    "gelu_tanh": 0,
    "silu": 1,
    "swish": 1,
    "safe_softplus": 2,
    "softplus": 2,
    "relu": 3,
    "elu": 4,
}


def _is_torch_gpu_tensor(x: Any) -> bool:
    return (
        x is not None
        and type(x).__module__.startswith("torch")
        and hasattr(x, "data_ptr")
        and hasattr(x, "is_cuda")
        and bool(x.is_cuda)
    )


def _as_contig_np(arr: np.ndarray, dtype: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=dtype)
    if not a.flags["C_CONTIGUOUS"]:
        a = np.ascontiguousarray(a)
    return a


def _f32_to_bf16_u16_ref(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 RNE FP32 -> BF16 (`uint16`) reference matching CUDA/ROCm/Metal."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rb = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    rounded = ((u + rb) >> np.uint32(16)).astype(np.uint16)
    nan_val = (((u >> np.uint32(16)) | np.uint32(0x0040)) & np.uint32(0xFFFF)).astype(np.uint16)
    return np.where(is_nan, nan_val, rounded)


def _bf16_u16_to_f32_ref(h: np.ndarray) -> np.ndarray:
    u = np.asarray(h, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u.view(np.float32)


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Implementations (CPU fallback & parity ground truth)
# ---------------------------------------------------------------------------

def ref_residual_rmsnorm(
    x: np.ndarray,
    res: np.ndarray | None = None,
    weight: np.ndarray | None = None,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(x, dtype=np.float32) + (np.asarray(res, dtype=np.float32) if res is not None else 0.0)
    rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + np.float32(eps))
    y = h / rms
    if weight is not None:
        y = y * np.asarray(weight, dtype=np.float32)
    return y.astype(np.float32), h.astype(np.float32)


def ref_residual_layernorm(
    x: np.ndarray,
    res: np.ndarray | None = None,
    gamma: np.ndarray | None = None,
    beta: np.ndarray | None = None,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    h = np.asarray(x, dtype=np.float32) + (np.asarray(res, dtype=np.float32) if res is not None else 0.0)
    mean = np.mean(h, axis=-1, keepdims=True)
    var = np.mean((h - mean) ** 2, axis=-1, keepdims=True)
    y = (h - mean) / np.sqrt(var + np.float32(eps))
    if gamma is not None:
        y = y * np.asarray(gamma, dtype=np.float32)
    if beta is not None:
        y = y + np.asarray(beta, dtype=np.float32)
    return y.astype(np.float32), h.astype(np.float32)


def ref_bias_act(x: np.ndarray, bias: np.ndarray | None = None, act: str = "gelu") -> np.ndarray:
    v = np.asarray(x, dtype=np.float32) + (np.asarray(bias, dtype=np.float32) if bias is not None else 0.0)
    mode = ACT_MODE_MAP[act.lower()]
    if mode == 0:  # gelu tanh
        c = np.float32(0.7978845608028654)
        return (0.5 * v * (1.0 + np.tanh(c * (v + np.float32(0.044715) * v * v * v)))).astype(np.float32)
    if mode == 1:  # silu
        return (v / (1.0 + np.exp(-v))).astype(np.float32)
    if mode == 2:  # safe_softplus
        return np.where(v > 20.0, v, np.log1p(np.exp(np.minimum(v, 20.0)))).astype(np.float32)
    if mode == 3:  # relu
        return np.maximum(v, np.float32(0.0)).astype(np.float32)
    return np.where(v > 0.0, v, np.exp(np.minimum(v, 0.0)) - 1.0).astype(np.float32)


def ref_bias_act_bwd(
    dy: np.ndarray,
    x: np.ndarray,
    bias: np.ndarray | None = None,
    act: str = "gelu",
) -> np.ndarray:
    v = np.asarray(x, dtype=np.float32) + (np.asarray(bias, dtype=np.float32) if bias is not None else 0.0)
    g = np.asarray(dy, dtype=np.float32)
    mode = ACT_MODE_MAP[act.lower()]
    if mode == 0:
        c = np.float32(0.7978845608028654)
        k = np.float32(0.044715)
        u = c * (v + k * v * v * v)
        t = np.tanh(u)
        sech2 = 1.0 - t * t
        du = c * (1.0 + 3.0 * k * v * v)
        deriv = 0.5 * (1.0 + t) + 0.5 * v * sech2 * du
    elif mode == 1:
        sig = 1.0 / (1.0 + np.exp(-v))
        deriv = sig * (1.0 + v * (1.0 - sig))
    elif mode == 2:
        deriv = np.where(
            v > 20.0,
            1.0,
            np.where(v < -20.0, np.exp(np.clip(v, -60.0, -20.0)), 1.0 / (1.0 + np.exp(-np.clip(v, -20.0, 20.0)))),
        )
    elif mode == 3:
        deriv = (v > 0.0).astype(np.float32)
    else:
        deriv = np.where(v > 0.0, 1.0, np.exp(np.minimum(v, 0.0)))
    return (g * deriv).astype(np.float32)


def ref_dwconv1d_ln(
    x: np.ndarray,
    weight: np.ndarray,
    conv_bias: np.ndarray | None = None,
    ln_gamma: np.ndarray | None = None,
    ln_beta: np.ndarray | None = None,
    *,
    causal: bool = True,
    add_residual: bool = False,
    eps: float = 1e-5,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(weight, dtype=np.float32)
    B, T, C = x.shape
    K = w.shape[1]
    t_off = (1 - K) if causal else -(K // 2)
    out = np.zeros_like(x, dtype=np.float32)
    if conv_bias is not None:
        out += np.asarray(conv_bias, dtype=np.float32)[None, None, :]
    for k in range(K):
        shift = t_off + k
        src_start = max(0, shift)
        src_end = min(T, T + shift)
        dst_start = max(0, -shift)
        dst_end = dst_start + (src_end - src_start)
        if src_end > src_start:
            out[:, dst_start:dst_end, :] += x[:, src_start:src_end, :] * w[None, None, :, k]
    if add_residual:
        out += x
    y, _ = ref_residual_layernorm(out, None, ln_gamma, ln_beta, eps=eps)
    return y


def ref_attention_pool(x: np.ndarray, query: np.ndarray, scale: float | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    q = np.asarray(query, dtype=np.float32)
    sc = float(scale) if scale is not None else float(1.0 / np.sqrt(x.shape[-1]))
    scores = np.einsum("btc,c->bt", x, q) * np.float32(sc)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    w = np.exp(scores)
    w = w / np.sum(w, axis=-1, keepdims=True)
    return np.einsum("bt,btc->bc", w, x).astype(np.float32)


def ref_kron_fwht64(x: np.ndarray, normalize: bool = True) -> np.ndarray:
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
    return arr.reshape(np.asarray(x).shape)


def ref_unperm_bitpack(x: np.ndarray, inv_perm: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if inv_perm is not None:
        arr = arr[:, np.asarray(inv_perm, dtype=np.int64)]
    R, C = arr.shape
    bits = (arr >= 0.0).reshape(R, C // 32, 32).astype(np.uint32)
    shifts = np.arange(32, dtype=np.uint32)[None, None, :]
    return np.bitwise_or.reduce(bits << shifts, axis=-1).astype(np.uint32)


def ref_unpack_bitplane_bf16(
    packed: np.ndarray,
    alpha: np.ndarray,
    row_bias: np.ndarray | None = None,
) -> np.ndarray:
    pk = np.asarray(packed, dtype=np.uint32)
    al = np.asarray(alpha, dtype=np.float32)
    P, R, W = pk.shape
    C = W * 32
    acc = np.zeros((R, C), dtype=np.float32)
    if row_bias is not None:
        acc += np.asarray(row_bias, dtype=np.float32)[:, None]
    shifts = np.arange(32, dtype=np.uint32)[None, None, :]
    for p in range(P):
        bits = ((pk[p][:, :, None] >> shifts) & np.uint32(1)).reshape(R, C)
        sgn = np.where(bits != 0, np.float32(1.0), np.float32(-1.0))
        acc += al[:, p : p + 1] * sgn
    return _f32_to_bf16_u16_ref(acc)


def ref_scale_orient_1pass(x: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float32)
    mean_abs = np.mean(np.abs(arr), axis=-1)
    orient = np.where(np.sum(arr, axis=-1) < 0.0, np.float32(-1.0), np.float32(1.0))
    scale = (orient * mean_abs).astype(np.float32)
    norm = (arr * (orient / (mean_abs + np.float32(eps)))[:, None]).astype(np.float32)
    return norm, scale


def ref_hcd_full_pass(
    H_f16: np.ndarray,
    h_scale: np.ndarray | None,
    alpha: np.ndarray,
    B_in: np.ndarray,
    G_row: np.ndarray,
    *,
    H_f32: np.ndarray | None = None,
    BH_out: np.ndarray | None = None,
    k_cap: int = 256,
    shared_H: bool = True,
    cross_block_update: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact CPU reference for `cml_hcd_full_pass[_gs]_f32` (tile-amortized HCD + sparse delta)."""
    E, R, C = G_row.shape
    H16_f32 = np.asarray(H_f16, dtype=np.float16).astype(np.float32)
    G = np.asarray(G_row, dtype=np.float32).copy()
    B_out = np.asarray(B_in, dtype=np.uint32).copy()
    al = np.asarray(alpha, dtype=np.float32)
    hs = np.ones((E,), dtype=np.float32) if h_scale is None else np.asarray(h_scale, dtype=np.float32)
    flip_cnt = np.zeros((E, R), dtype=np.uint32)
    flip_idx = np.zeros((E, R, k_cap), dtype=np.uint16)
    flip_val = np.zeros((E, R, k_cap), dtype=np.float32)

    for e in range(E):
        He = (H16_f32 if shared_H else H16_f32[e]) * hs[e]
        for b0 in range(0, C, 128):
            b1 = min(C, b0 + 128)
            fc_prev = flip_cnt[e].copy()
            for j in range(b0, b1):
                hjj = He[j, j]
                w_idx = j >> 5
                bit_pos = np.uint32(j & 31)
                for r in range(R):
                    old_bit = (B_out[e, r, w_idx] >> bit_pos) & np.uint32(1)
                    old_sgn = 1.0 if old_bit else -1.0
                    a = float(al[e, r])
                    target = float(G[e, r, j]) + old_sgn * a * float(hjj)
                    new_bit = np.uint32(1 if target >= 0.0 else 0)
                    if new_bit != old_bit:
                        dsgn = 2.0 if new_bit else -2.0
                        dq = dsgn * a
                        B_out[e, r, w_idx] ^= (np.uint32(1) << bit_pos)
                        G[e, r, b0:b1] -= dq * He[j, b0:b1]
                        c = int(flip_cnt[e, r])
                        if c < k_cap:
                            flip_idx[e, r, c] = np.uint16(j)
                            flip_val[e, r, c] = np.float32(dsgn)
                            flip_cnt[e, r] = np.uint32(c + 1)
            if cross_block_update and b1 < C:
                for r in range(R):
                    f0 = int(min(fc_prev[r], k_cap))
                    f1 = int(min(flip_cnt[e, r], k_cap))
                    if f1 > f0:
                        neg_a = -float(al[e, r])
                        for k in range(f0, f1):
                            hrow = int(flip_idx[e, r, k])
                            G[e, r, b1:C] += (neg_a * float(flip_val[e, r, k])) * He[hrow, b1:C]

    bh_res = None
    if H_f32 is not None and BH_out is not None:
        bh_res = np.asarray(BH_out, dtype=np.float32).copy()
        H32 = np.asarray(H_f32, dtype=np.float32)
        for e in range(E):
            He32 = H32 if shared_H else H32[e]
            for r in range(R):
                cnt = int(min(flip_cnt[e, r], k_cap))
                for k in range(cnt):
                    bh_res[e, r] += flip_val[e, r, k] * He32[int(flip_idx[e, r, k])]
    return G, B_out, flip_cnt, flip_idx, flip_val, bh_res


@dataclass(frozen=True)
class ChronoArenaSlice:
    """Handle to a 256-byte-aligned contiguous sub-allocation inside `ChronoFlatArena`."""

    ptr: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: np.dtype


class ChronoMLOps:
    """Zero-copy single-pass GPU ML/AI kernel dispatcher over Chrono's native C-ABI.

    Accepts either:
      - **PyTorch CUDA/ROCm GPU tensors** (true zero-copy via `.data_ptr()`; zero D2H/H2D!)
      - **NumPy CPU arrays** (staged cleanly through Chrono's reusable double-buffered
        pinned host pool + contiguous 256B-aligned VRAM flat arena)
      - **Raw 64-bit GPU pointers (`ChronoArenaSlice` or `int`)** for zero-overhead C-ABI pipelines.
    """

    def __init__(
        self,
        backend: str = "auto",
        device_id: int = -1,
        module_path: str | Path | None = None,
        arena_mb: float = 64.0,
    ) -> None:
        lib_p = shared_lib_path("chrono_engine_host")
        if not lib_p.exists():
            raise FileNotFoundError(
                f"Chrono native host library not found at {lib_p}. Run `chrono-engine-build` first."
            )
        mod_p, eff_backend, profile = resolve_gpu_module(
            kind="all", backend=backend, module_path=module_path, device_id=device_id
        )
        self.lib = ctypes.CDLL(str(lib_p))
        self._bind_signatures()
        self.handle = self.lib.cml_create(
            eff_backend.encode("utf-8"), int(device_id), str(mod_p).encode("utf-8")
        )
        if not self.handle:
            raise RuntimeError(
                f"Failed to initialize ChronoMLOps on backend={eff_backend} module={mod_p}"
            )
        self.backend_name = eff_backend
        self.module_path = mod_p
        self.profile = profile
        self._arena_bytes = 0
        if arena_mb > 0:
            self.init_arena(int(arena_mb * 1024 * 1024))

    def _bind_signatures(self) -> None:
        L = self.lib
        L.cml_create.argtypes = [c_char_p, c_int, c_char_p]
        L.cml_create.restype = c_void_p
        L.cml_destroy.argtypes = [c_void_p]
        L.cml_destroy.restype = None
        L.cml_sync.argtypes = [c_void_p]
        L.cml_sync.restype = c_int
        L.cml_set_stream.argtypes = [c_void_p, c_uint64]
        L.cml_set_stream.restype = c_int
        L.cml_reset_stream.argtypes = [c_void_p]
        L.cml_reset_stream.restype = c_int
        L.cml_get_stream.argtypes = [c_void_p]
        L.cml_get_stream.restype = c_uint64
        L.cml_last_kernel_ms.argtypes = [c_void_p]
        L.cml_last_kernel_ms.restype = c_float
        L.cml_get_backend_info.argtypes = [c_void_p, c_char_p, c_int]
        L.cml_get_backend_info.restype = c_int

        L.cml_arena_init.argtypes = [c_void_p, c_uint64]
        L.cml_arena_init.restype = c_int
        L.cml_arena_reset.argtypes = [c_void_p]
        L.cml_arena_reset.restype = c_int
        L.cml_arena_alloc.argtypes = [c_void_p, c_uint64]
        L.cml_arena_alloc.restype = c_uint64
        L.cml_arena_base.argtypes = [c_void_p]
        L.cml_arena_base.restype = c_uint64
        L.cml_arena_used.argtypes = [c_void_p]
        L.cml_arena_used.restype = c_uint64
        L.cml_arena_capacity.argtypes = [c_void_p]
        L.cml_arena_capacity.restype = c_uint64
        L.cml_memset_zero.argtypes = [c_void_p, c_uint64, c_uint64, c_int]
        L.cml_memset_zero.restype = c_int
        L.cml_memcpy_h2d_pinned.argtypes = [c_void_p, c_uint64, c_void_p, c_uint64, c_int, c_int]
        L.cml_memcpy_h2d_pinned.restype = c_int
        L.cml_memcpy_d2h_pinned.argtypes = [c_void_p, c_void_p, c_uint64, c_uint64, c_int]
        L.cml_memcpy_d2h_pinned.restype = c_int

        L.cml_residual_rmsnorm_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint32, c_uint32, c_float, c_int
        ]
        L.cml_residual_rmsnorm_f32.restype = c_int
        L.cml_residual_layernorm_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint32, c_uint32, c_float, c_int
        ]
        L.cml_residual_layernorm_f32.restype = c_int
        L.cml_bias_act_f32.argtypes = [c_void_p, c_uint64, c_uint64, c_uint64, c_uint32, c_uint32, c_uint32, c_int]
        L.cml_bias_act_f32.restype = c_int
        L.cml_bias_act_bwd_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint32, c_uint32, c_uint32, c_int
        ]
        L.cml_bias_act_bwd_f32.restype = c_int
        L.cml_fused_dwconv1d_ln_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_uint32, c_float, c_int,
        ]
        L.cml_fused_dwconv1d_ln_f32.restype = c_int
        L.cml_attention_pool_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint32, c_uint32, c_uint32, c_float, c_int
        ]
        L.cml_attention_pool_f32.restype = c_int
        L.cml_kron_fwht64_f32.argtypes = [c_void_p, c_uint64, c_uint64, c_uint32, c_uint32, c_int]
        L.cml_kron_fwht64_f32.restype = c_int
        L.cml_unperm_bitpack_u32.argtypes = [c_void_p, c_uint64, c_uint64, c_uint64, c_uint32, c_uint32, c_int]
        L.cml_unperm_bitpack_u32.restype = c_int
        L.cml_unpack_bitplane_bf16_u16.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint32, c_uint32, c_uint32, c_int
        ]
        L.cml_unpack_bitplane_bf16_u16.restype = c_int
        L.cml_scale_orient_1pass_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint32, c_uint32, c_float, c_int
        ]
        L.cml_scale_orient_1pass_f32.restype = c_int
        L.cml_hcd_block128_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_uint32, c_uint32, c_int,
        ]
        L.cml_hcd_block128_f32.restype = c_int
        L.cml_sparse_delta_update_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_uint32, c_int,
        ]
        L.cml_sparse_delta_update_f32.restype = c_int
        L.cml_hcd_full_pass_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_uint32, c_int,
        ]
        L.cml_hcd_full_pass_f32.restype = c_int
        L.cml_linear_scan_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_int,
        ]
        L.cml_linear_scan_f32.restype = c_int
        L.cml_hcd_full_pass_gs_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_uint32, c_uint32, c_int,
        ]
        L.cml_hcd_full_pass_gs_f32.restype = c_int
        L.cml_linear_scan_bwd_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_int,
        ]
        L.cml_linear_scan_bwd_f32.restype = c_int
        L.cml_unpack_bitplane_fwht64_bf16.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_int,
        ]
        L.cml_unpack_bitplane_fwht64_bf16.restype = c_int
        L.cml_linear_scan_stateful_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_int, c_int,
        ]
        L.cml_linear_scan_stateful_f32.restype = c_int
        L.cml_linear_scan_multicta_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_int,
        ]
        L.cml_linear_scan_multicta_f32.restype = c_int
        L.cml_radix_hist_u32.argtypes = [
            c_void_p, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_int, c_int,
        ]
        L.cml_radix_hist_u32.restype = c_int
        L.cml_prefix_scan_u32.argtypes = [c_void_p, c_uint64, c_uint64, c_uint64, c_uint32, c_int]
        L.cml_prefix_scan_u32.restype = c_int
        L.cml_radix_scatter_u32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_int,
        ]
        L.cml_radix_scatter_u32.restype = c_int
        L.cml_radix_bucket_u32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_int,
        ]
        L.cml_radix_bucket_u32.restype = c_int
        L.cml_wave32_gemv_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_int,
        ]
        L.cml_wave32_gemv_f32.restype = c_int
        L.cml_fused_rgbd_patch_norm_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_uint32,
            c_uint32, c_float, c_float, c_int,
        ]
        L.cml_fused_rgbd_patch_norm_f32.restype = c_int
        L.cml_radix_topk_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_int,
        ]
        L.cml_radix_topk_f32.restype = c_int
        L.cml_aniso_depth_cond_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32,
            c_float, c_float, c_int,
        ]
        L.cml_aniso_depth_cond_f32.restype = c_int
        L.cml_aniso_depth_rbsor_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32,
            c_float, c_float, c_float, c_float, c_int,
        ]
        L.cml_aniso_depth_rbsor_f32.restype = c_int
        L.cml_anisotropic_depth_diffuse_f32.argtypes = [
            c_void_p, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32, c_uint32, c_uint32,
            c_float, c_float, c_float, c_float, c_float, c_float, c_int,
        ]
        L.cml_anisotropic_depth_diffuse_f32.restype = c_int
        L.cml_depth_normals_f32.argtypes = [
            c_void_p, c_uint64, c_uint64,
            c_uint32, c_uint32, c_uint32,
            c_float, c_float, c_float, c_int,
        ]
        L.cml_depth_normals_f32.restype = c_int

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.cml_destroy(self.handle)
            self.handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "ChronoMLOps":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def set_stream(self, ext_stream: int = 0) -> None:
        """Bind an external CUDA/HIP stream (`ext_stream == 0` binds default stream `0`); call `reset_stream()` to restore."""
        if self.lib.cml_set_stream(self.handle, int(ext_stream)) != 0:
            raise RuntimeError("cml_set_stream failed")

    def reset_stream(self) -> None:
        """Restore ChronoMLOps's owned non-blocking GPU stream."""
        if self.lib.cml_reset_stream(self.handle) != 0:
            raise RuntimeError("cml_reset_stream failed")

    def get_stream(self) -> int:
        """Return the currently bound raw CUDA/HIP stream pointer (`0` when bound to default stream)."""
        return int(self.lib.cml_get_stream(self.handle))

    @property
    def last_kernel_ms(self) -> float:
        return float(self.lib.cml_last_kernel_ms(self.handle))

    def backend_info(self) -> str:
        buf = ctypes.create_string_buffer(256)
        self.lib.cml_get_backend_info(self.handle, buf, 256)
        return buf.value.decode("utf-8", errors="replace")

    def sync(self) -> None:
        if self.lib.cml_sync(self.handle) != 0:
            raise RuntimeError("ChronoMLOps sync failed")

    # --- Flat Contiguous VRAM Arena & Pinned DMA ---

    def init_arena(self, nbytes: int) -> None:
        rc = self.lib.cml_arena_init(self.handle, int(nbytes))
        if rc != 0:
            raise RuntimeError(f"Failed to allocate {nbytes} bytes in ChronoFlatArena")
        self._arena_bytes = int(self.lib.cml_arena_capacity(self.handle))

    def reset_arena(self) -> None:
        self.lib.cml_arena_reset(self.handle)

    def _ensure_arena(self, min_bytes: int) -> None:
        if self._arena_bytes < min_bytes:
            self.init_arena(max(min_bytes + 4 * 1024 * 1024, int(self._arena_bytes * 2)))

    def alloc_slice(self, shape: tuple[int, ...], dtype: Any = np.float32) -> ChronoArenaSlice:
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dt.itemsize
        ptr = int(self.lib.cml_arena_alloc(self.handle, max(nbytes, 16)))
        if ptr == 0:
            raise MemoryError(
                f"ChronoFlatArena exhausted (need {nbytes} B, used={self.lib.cml_arena_used(self.handle)} / "
                f"cap={self.lib.cml_arena_capacity(self.handle)})"
            )
        return ChronoArenaSlice(ptr=ptr, nbytes=nbytes, shape=tuple(int(s) for s in shape), dtype=dt)

    def upload_pinned(self, arr: np.ndarray, dst: ChronoArenaSlice | int, slot: int = 0, sync: bool = False) -> None:
        a = np.ascontiguousarray(arr)
        ptr = dst.ptr if isinstance(dst, ChronoArenaSlice) else int(dst)
        rc = self.lib.cml_memcpy_h2d_pinned(
            self.handle, ptr, a.ctypes.data, int(a.nbytes), int(slot), int(bool(sync))
        )
        if rc != 0:
            raise RuntimeError("cml_memcpy_h2d_pinned failed")

    def download_pinned(self, src: ChronoArenaSlice, slot: int = 0) -> np.ndarray:
        out = np.empty(src.shape, dtype=src.dtype)
        rc = self.lib.cml_memcpy_d2h_pinned(self.handle, out.ctypes.data, src.ptr, int(src.nbytes), int(slot))
        if rc != 0:
            raise RuntimeError("cml_memcpy_d2h_pinned failed")
        return out

    def _stage_np(self, arr: np.ndarray | None, dtype: Any, slot: int = 0) -> tuple[int, np.ndarray | None]:
        if arr is None:
            return 0, None
        a = _as_contig_np(arr, dtype)
        sl = self.alloc_slice(a.shape, a.dtype)
        self.upload_pinned(a, sl, slot=slot, sync=False)
        return sl.ptr, a

    # --- 1. Single-Pass Residual + RMSNorm ---

    def residual_rmsnorm(
        self,
        x: Any,
        res: Any = None,
        weight: Any = None,
        *,
        eps: float = 1e-6,
        return_res: bool = False,
        sync: bool = True,
    ) -> Any:
        if _is_torch_gpu_tensor(x):
            import torch
            xc = x.contiguous()
            M, D = int(xc.numel() // xc.shape[-1]), int(xc.shape[-1])
            rc_t = res.contiguous() if res is not None else None
            wc_t = weight.contiguous() if weight is not None else None
            y = torch.empty_like(xc)
            ores = torch.empty_like(xc) if return_res else None
            rc = self.lib.cml_residual_rmsnorm_f32(
                self.handle,
                int(xc.data_ptr()),
                int(rc_t.data_ptr()) if rc_t is not None else 0,
                int(wc_t.data_ptr()) if wc_t is not None else 0,
                int(y.data_ptr()),
                int(ores.data_ptr()) if ores is not None else 0,
                M, D, float(eps), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_residual_rmsnorm_f32 failed")
            return (y, ores) if return_res else y

        xa = _as_contig_np(x, np.float32)
        orig_shape = xa.shape
        D = int(xa.shape[-1])
        M = int(xa.size // D)
        self._ensure_arena(xa.nbytes * 5 + D * 16 + 4096)
        self.reset_arena()
        px, _ = self._stage_np(xa, np.float32, slot=0)
        pr, _ = self._stage_np(res, np.float32, slot=1)
        pw, _ = self._stage_np(weight, np.float32, slot=0)
        sy = self.alloc_slice(orig_shape, np.float32)
        sres = self.alloc_slice(orig_shape, np.float32) if return_res else None
        rc = self.lib.cml_residual_rmsnorm_f32(
            self.handle, px, pr, pw, sy.ptr, sres.ptr if sres else 0, M, D, float(eps), 1
        )
        if rc != 0:
            raise RuntimeError("cml_residual_rmsnorm_f32 failed")
        y = self.download_pinned(sy, slot=0)
        if return_res and sres is not None:
            return y, self.download_pinned(sres, slot=1)
        return y

    # --- 2. Single-Pass Residual + LayerNorm ---

    def residual_layernorm(
        self,
        x: Any,
        res: Any = None,
        gamma: Any = None,
        beta: Any = None,
        *,
        eps: float = 1e-5,
        return_res: bool = False,
        sync: bool = True,
    ) -> Any:
        if _is_torch_gpu_tensor(x):
            import torch
            xc = x.contiguous()
            M, D = int(xc.numel() // xc.shape[-1]), int(xc.shape[-1])
            rc_t = res.contiguous() if res is not None else None
            gc_t = gamma.contiguous() if gamma is not None else None
            bc_t = beta.contiguous() if beta is not None else None
            y = torch.empty_like(xc)
            ores = torch.empty_like(xc) if return_res else None
            rc = self.lib.cml_residual_layernorm_f32(
                self.handle,
                int(xc.data_ptr()),
                int(rc_t.data_ptr()) if rc_t is not None else 0,
                int(gc_t.data_ptr()) if gc_t is not None else 0,
                int(bc_t.data_ptr()) if bc_t is not None else 0,
                int(y.data_ptr()),
                int(ores.data_ptr()) if ores is not None else 0,
                M, D, float(eps), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_residual_layernorm_f32 failed")
            return (y, ores) if return_res else y

        xa = _as_contig_np(x, np.float32)
        orig_shape = xa.shape
        D = int(xa.shape[-1])
        M = int(xa.size // D)
        self._ensure_arena(xa.nbytes * 5 + D * 32 + 4096)
        self.reset_arena()
        px, _ = self._stage_np(xa, np.float32, slot=0)
        pr, _ = self._stage_np(res, np.float32, slot=1)
        pg, _ = self._stage_np(gamma, np.float32, slot=0)
        pb, _ = self._stage_np(beta, np.float32, slot=1)
        sy = self.alloc_slice(orig_shape, np.float32)
        sres = self.alloc_slice(orig_shape, np.float32) if return_res else None
        rc = self.lib.cml_residual_layernorm_f32(
            self.handle, px, pr, pg, pb, sy.ptr, sres.ptr if sres else 0, M, D, float(eps), 1
        )
        if rc != 0:
            raise RuntimeError("cml_residual_layernorm_f32 failed")
        y = self.download_pinned(sy, slot=0)
        if return_res and sres is not None:
            return y, self.download_pinned(sres, slot=1)
        return y

    # --- 3 & 4. Single-Pass Bias + Activation (Forward & Backward) ---

    def bias_act(self, x: Any, bias: Any = None, *, act: str = "gelu", sync: bool = True) -> Any:
        mode = ACT_MODE_MAP[act.lower()]
        if _is_torch_gpu_tensor(x):
            import torch
            xc = x.contiguous()
            D = int(xc.shape[-1])
            M = int(xc.numel() // D)
            bc = bias.contiguous() if bias is not None else None
            y = torch.empty_like(xc)
            rc = self.lib.cml_bias_act_f32(
                self.handle, int(xc.data_ptr()), int(bc.data_ptr()) if bc is not None else 0,
                int(y.data_ptr()), M, D, mode, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_bias_act_f32 failed")
            return y

        xa = _as_contig_np(x, np.float32)
        D = int(xa.shape[-1])
        M = int(xa.size // D)
        self._ensure_arena(xa.nbytes * 3 + D * 16 + 4096)
        self.reset_arena()
        px, _ = self._stage_np(xa, np.float32, slot=0)
        pb, _ = self._stage_np(bias, np.float32, slot=1)
        sy = self.alloc_slice(xa.shape, np.float32)
        if self.lib.cml_bias_act_f32(self.handle, px, pb, sy.ptr, M, D, mode, 1) != 0:
            raise RuntimeError("cml_bias_act_f32 failed")
        return self.download_pinned(sy, slot=0)

    def bias_act_bwd(self, dy: Any, x: Any, bias: Any = None, *, act: str = "gelu", sync: bool = True) -> Any:
        mode = ACT_MODE_MAP[act.lower()]
        if _is_torch_gpu_tensor(x):
            import torch
            xc = x.contiguous()
            dyc = dy.contiguous()
            D = int(xc.shape[-1])
            M = int(xc.numel() // D)
            bc = bias.contiguous() if bias is not None else None
            dx = torch.empty_like(xc)
            rc = self.lib.cml_bias_act_bwd_f32(
                self.handle, int(dyc.data_ptr()), int(xc.data_ptr()),
                int(bc.data_ptr()) if bc is not None else 0, int(dx.data_ptr()),
                M, D, mode, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_bias_act_bwd_f32 failed")
            return dx

        xa = _as_contig_np(x, np.float32)
        dya = _as_contig_np(dy, np.float32)
        D = int(xa.shape[-1])
        M = int(xa.size // D)
        self._ensure_arena(xa.nbytes * 4 + D * 16 + 4096)
        self.reset_arena()
        pdy, _ = self._stage_np(dya, np.float32, slot=0)
        px, _ = self._stage_np(xa, np.float32, slot=1)
        pb, _ = self._stage_np(bias, np.float32, slot=0)
        sdx = self.alloc_slice(xa.shape, np.float32)
        if self.lib.cml_bias_act_bwd_f32(self.handle, pdy, px, pb, sdx.ptr, M, D, mode, 1) != 0:
            raise RuntimeError("cml_bias_act_bwd_f32 failed")
        return self.download_pinned(sdx, slot=0)

    # --- 5. Single-Pass Fused dwConv1D + Residual + LayerNorm ---

    def dwconv1d_ln(
        self,
        x: Any,
        weight: Any,
        conv_bias: Any = None,
        ln_gamma: Any = None,
        ln_beta: Any = None,
        *,
        causal: bool = True,
        add_residual: bool = False,
        eps: float = 1e-5,
        sync: bool = True,
    ) -> Any:
        flags = (1 if causal else 0) | (2 if add_residual else 0)
        if _is_torch_gpu_tensor(x):
            import torch
            xc = x.contiguous()
            wc = weight.contiguous()
            B, T, C = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2])
            K = int(wc.shape[1])
            cb = conv_bias.contiguous() if conv_bias is not None else None
            lg = ln_gamma.contiguous() if ln_gamma is not None else None
            lb = ln_beta.contiguous() if ln_beta is not None else None
            y = torch.empty_like(xc)
            rc = self.lib.cml_fused_dwconv1d_ln_f32(
                self.handle, int(xc.data_ptr()), int(wc.data_ptr()),
                int(cb.data_ptr()) if cb is not None else 0,
                int(lg.data_ptr()) if lg is not None else 0,
                int(lb.data_ptr()) if lb is not None else 0,
                int(y.data_ptr()), B, T, C, K, flags, float(eps), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_fused_dwconv1d_ln_f32 failed")
            return y

        xa = _as_contig_np(x, np.float32)
        wa = _as_contig_np(weight, np.float32)
        B, T, C = xa.shape
        K = wa.shape[1]
        self._ensure_arena(xa.nbytes * 3 + wa.nbytes + C * 64 + 4096)
        self.reset_arena()
        px, _ = self._stage_np(xa, np.float32, slot=0)
        pw, _ = self._stage_np(wa, np.float32, slot=1)
        pcb, _ = self._stage_np(conv_bias, np.float32, slot=0)
        pg, _ = self._stage_np(ln_gamma, np.float32, slot=1)
        pb, _ = self._stage_np(ln_beta, np.float32, slot=0)
        sy = self.alloc_slice(xa.shape, np.float32)
        rc = self.lib.cml_fused_dwconv1d_ln_f32(
            self.handle, px, pw, pcb, pg, pb, sy.ptr, B, T, C, K, flags, float(eps), 1
        )
        if rc != 0:
            raise RuntimeError("cml_fused_dwconv1d_ln_f32 failed")
        return self.download_pinned(sy, slot=0)

    # --- 6. Single-Pass Online-Softmax Attention Pool ---

    def attention_pool(self, x: Any, query: Any, *, scale: float | None = None, sync: bool = True) -> Any:
        if _is_torch_gpu_tensor(x):
            import torch
            xc = x.contiguous()
            qc = query.contiguous()
            B, T, C = int(xc.shape[0]), int(xc.shape[1]), int(xc.shape[2])
            sc = float(scale) if scale is not None else float(1.0 / np.sqrt(C))
            y = torch.empty((B, C), device=xc.device, dtype=xc.dtype)
            rc = self.lib.cml_attention_pool_f32(
                self.handle, int(xc.data_ptr()), int(qc.data_ptr()), int(y.data_ptr()),
                B, T, C, sc, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_attention_pool_f32 failed")
            return y

        xa = _as_contig_np(x, np.float32)
        qa = _as_contig_np(query, np.float32)
        B, T, C = xa.shape
        sc = float(scale) if scale is not None else float(1.0 / np.sqrt(C))
        self._ensure_arena(xa.nbytes * 2 + qa.nbytes + B * C * 4 + 4096)
        self.reset_arena()
        px, _ = self._stage_np(xa, np.float32, slot=0)
        pq, _ = self._stage_np(qa, np.float32, slot=1)
        sy = self.alloc_slice((B, C), np.float32)
        if self.lib.cml_attention_pool_f32(self.handle, px, pq, sy.ptr, B, T, C, sc, 1) != 0:
            raise RuntimeError("cml_attention_pool_f32 failed")
        return self.download_pinned(sy, slot=0)

    # --- 7. Register-Resident 6-Stage Warp-Shuffle FWHT-64 ---

    def kron_fwht64(self, x: Any, *, normalize: bool = True, sync: bool = True) -> Any:
        if _is_torch_gpu_tensor(x):
            import torch
            xc = x.contiguous()
            if xc.numel() % 64 != 0:
                raise ValueError(f"kron_fwht64 requires total elements divisible by 64, got {xc.numel()}")
            y = torch.empty_like(xc)
            rc = self.lib.cml_kron_fwht64_f32(
                self.handle, int(xc.data_ptr()), int(y.data_ptr()),
                int(xc.numel() // 64), int(bool(normalize)), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_kron_fwht64_f32 failed")
            return y

        xa = _as_contig_np(x, np.float32)
        if xa.size % 64 != 0:
            raise ValueError(f"kron_fwht64 requires total elements divisible by 64, got {xa.size}")
        self._ensure_arena(xa.nbytes * 3 + 4096)
        self.reset_arena()
        px, _ = self._stage_np(xa, np.float32, slot=0)
        sy = self.alloc_slice(xa.shape, np.float32)
        if self.lib.cml_kron_fwht64_f32(self.handle, px, sy.ptr, int(xa.size // 64), int(bool(normalize)), 1) != 0:
            raise RuntimeError("cml_kron_fwht64_f32 failed")
        return self.download_pinned(sy, slot=0)

    # --- 8. Single-Pass Unpermute + Zero-Atomic Warp-Ballot 1-Bit Pack ---

    def unperm_bitpack(self, x: Any, inv_perm: Any = None, *, sync: bool = True) -> Any:
        if _is_torch_gpu_tensor(x):
            import torch
            xc = x.contiguous()
            R, C = int(xc.shape[0]), int(xc.shape[1])
            ip = inv_perm.contiguous() if inv_perm is not None else None
            out = torch.empty((R, C // 32), device=xc.device, dtype=torch.int32)
            rc = self.lib.cml_unperm_bitpack_u32(
                self.handle, int(xc.data_ptr()), int(ip.data_ptr()) if ip is not None else 0,
                int(out.data_ptr()), R, C, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_unperm_bitpack_u32 failed")
            return out

        xa = _as_contig_np(x, np.float32)
        R, C = xa.shape
        self._ensure_arena(xa.nbytes * 2 + C * 8 + 4096)
        self.reset_arena()
        px, _ = self._stage_np(xa, np.float32, slot=0)
        pip, _ = self._stage_np(inv_perm, np.int32, slot=1)
        so = self.alloc_slice((R, C // 32), np.uint32)
        if self.lib.cml_unperm_bitpack_u32(self.handle, px, pip, so.ptr, R, C, 1) != 0:
            raise RuntimeError("cml_unperm_bitpack_u32 failed")
        return self.download_pinned(so, slot=0)

    # --- 9. Single-Pass Bit-Exact IEEE-754 RNE Multi-Plane Unpack -> BF16 ---

    def unpack_bitplane_bf16(
        self,
        packed: Any,
        alpha: Any,
        row_bias: Any = None,
        *,
        sync: bool = True,
    ) -> Any:
        if _is_torch_gpu_tensor(packed):
            import torch
            pk = packed.contiguous()
            al = alpha.contiguous()
            rb = row_bias.contiguous() if row_bias is not None else None
            P, R, W = int(pk.shape[0]), int(pk.shape[1]), int(pk.shape[2])
            C = W * 32
            out = torch.empty((R, C), device=pk.device, dtype=torch.bfloat16)
            rc = self.lib.cml_unpack_bitplane_bf16_u16(
                self.handle, int(pk.data_ptr()), int(al.data_ptr()),
                int(rb.data_ptr()) if rb is not None else 0, int(out.data_ptr()),
                R, C, P, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_unpack_bitplane_bf16_u16 failed")
            return out

        pk = _as_contig_np(packed, np.uint32)
        al = _as_contig_np(alpha, np.float32)
        P, R, W = pk.shape
        C = W * 32
        self._ensure_arena(pk.nbytes + al.nbytes + R * C * 2 + R * 8 + 4096)
        self.reset_arena()
        ppk, _ = self._stage_np(pk, np.uint32, slot=0)
        pal, _ = self._stage_np(al, np.float32, slot=1)
        prb, _ = self._stage_np(row_bias, np.float32, slot=0)
        so = self.alloc_slice((R, C), np.uint16)
        if self.lib.cml_unpack_bitplane_bf16_u16(self.handle, ppk, pal, prb, so.ptr, R, C, P, 1) != 0:
            raise RuntimeError("cml_unpack_bitplane_bf16_u16 failed")
        return self.download_pinned(so, slot=0)

    # --- 10. Single-Pass GPU Scale & Sign Orientation ---

    def scale_orient_1pass(self, x: Any, *, eps: float = 1e-8, sync: bool = True) -> tuple[Any, Any]:
        if _is_torch_gpu_tensor(x):
            import torch
            xc = x.contiguous()
            R, C = int(xc.shape[0]), int(xc.shape[1])
            on = torch.empty_like(xc)
            os = torch.empty((R,), device=xc.device, dtype=xc.dtype)
            rc = self.lib.cml_scale_orient_1pass_f32(
                self.handle, int(xc.data_ptr()), int(on.data_ptr()), int(os.data_ptr()),
                R, C, float(eps), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_scale_orient_1pass_f32 failed")
            return on, os

        xa = _as_contig_np(x, np.float32)
        R, C = xa.shape
        self._ensure_arena(xa.nbytes * 3 + R * 8 + 4096)
        self.reset_arena()
        px, _ = self._stage_np(xa, np.float32, slot=0)
        sn = self.alloc_slice((R, C), np.float32)
        ss = self.alloc_slice((R,), np.float32)
        if self.lib.cml_scale_orient_1pass_f32(self.handle, px, sn.ptr, ss.ptr, R, C, float(eps), 1) != 0:
            raise RuntimeError("cml_scale_orient_1pass_f32 failed")
        return self.download_pinned(sn, slot=0), self.download_pinned(ss, slot=1)

    # --- 11 & 12. C++ Fused Full-Pass Tile-Amortized HCD + Exact Sparse-Delta BH Update ---

    def hcd_full_pass(
        self,
        H_f16: Any,
        alpha: Any,
        B_in: Any,
        G_row: Any,
        *,
        h_scale: Any = None,
        H_f32: Any = None,
        BH_out: Any = None,
        k_cap: int = 256,
        shared_H: bool = True,
        cross_block_update: bool = False,
        sync: bool = True,
    ) -> dict[str, Any]:
        """Run a full 128-col-tiled HCD pass in C++ (+ optional exact Gauss-Seidel cross-block & sparse-delta `BH_out` updates).

        Accepts either zero-copy PyTorch CUDA/ROCm GPU tensors (zero H2D/D2H bounce!) or NumPy arrays.
        """
        if _is_torch_gpu_tensor(G_row):
            import torch

            H16c = H_f16.contiguous()
            alc = alpha.contiguous()
            Bic = B_in.contiguous()
            Grc = G_row.contiguous()
            E, R, C = int(Grc.shape[0]), int(Grc.shape[1]), int(Grc.shape[2])
            H32c = H_f32.contiguous() if H_f32 is not None else None
            hsc = h_scale.contiguous() if h_scale is not None else None
            BHc = BH_out.contiguous() if BH_out is not None else None
            dev = Grc.device
            fc = torch.empty((E, R), device=dev, dtype=torch.int32)
            fi = torch.empty((E, R, int(k_cap)), device=dev, dtype=torch.int16)
            fv = torch.empty((E, R, int(k_cap)), device=dev, dtype=torch.float32)
            if cross_block_update:
                fc_prev = torch.empty((E, R), device=dev, dtype=torch.int32)
                rc = self.lib.cml_hcd_full_pass_gs_f32(
                    self.handle,
                    int(H16c.data_ptr()),
                    int(H32c.data_ptr()) if H32c is not None else 0,
                    int(hsc.data_ptr()) if hsc is not None else 0,
                    int(alc.data_ptr()),
                    int(Bic.data_ptr()),
                    int(Grc.data_ptr()),
                    int(BHc.data_ptr()) if BHc is not None else 0,
                    int(fc_prev.data_ptr()),
                    int(fc.data_ptr()),
                    int(fi.data_ptr()),
                    int(fv.data_ptr()),
                    E, R, C, int(k_cap), int(bool(shared_H)), 1, int(bool(sync)),
                )
            else:
                rc = self.lib.cml_hcd_full_pass_f32(
                    self.handle,
                    int(H16c.data_ptr()),
                    int(H32c.data_ptr()) if H32c is not None else 0,
                    int(hsc.data_ptr()) if hsc is not None else 0,
                    int(alc.data_ptr()),
                    int(Bic.data_ptr()),
                    int(Grc.data_ptr()),
                    int(BHc.data_ptr()) if BHc is not None else 0,
                    int(fc.data_ptr()),
                    int(fi.data_ptr()),
                    int(fv.data_ptr()),
                    E, R, C, int(k_cap), int(bool(shared_H)), int(bool(sync)),
                )
            if rc != 0:
                raise RuntimeError("cml_hcd_full_pass[_gs]_f32 failed")
            return {
                "G_row": Grc,
                "B_out": Bic,
                "flip_cnt": fc,
                "flip_idx": fi,
                "flip_val": fv,
                "BH_out": BHc,
                "kernel_ms": self.last_kernel_ms,
            }

        H16 = _as_contig_np(H_f16, np.float16).view(np.uint16)
        al = _as_contig_np(alpha, np.float32)
        Bi = _as_contig_np(B_in, np.uint32)
        Gr = _as_contig_np(G_row, np.float32)
        E, R, C = Gr.shape
        H32 = _as_contig_np(H_f32, np.float32) if H_f32 is not None else None
        BH = _as_contig_np(BH_out, np.float32) if BH_out is not None else None

        need = (
            H16.nbytes + al.nbytes + Bi.nbytes + Gr.nbytes
            + (H32.nbytes if H32 is not None else 0)
            + (BH.nbytes if BH is not None else 0)
            + E * R * (8 + k_cap * 6) + E * 16 + 16384
        )
        self._ensure_arena(need)
        self.reset_arena()

        pH16, _ = self._stage_np(H16, np.uint16, slot=0)
        pH32, _ = self._stage_np(H32, np.float32, slot=1)
        phs, _ = self._stage_np(h_scale, np.float32, slot=0)
        pal, _ = self._stage_np(al, np.float32, slot=1)
        sBio = self.alloc_slice(Bi.shape, np.uint32)
        self.upload_pinned(Bi, sBio, slot=0, sync=False)
        sG = self.alloc_slice(Gr.shape, np.float32)
        self.upload_pinned(Gr, sG, slot=1, sync=False)
        sBH = None
        if BH is not None:
            sBH = self.alloc_slice(BH.shape, np.float32)
            self.upload_pinned(BH, sBH, slot=0, sync=False)
        s_fc_prev = self.alloc_slice((E, R), np.uint32) if cross_block_update else None
        s_fc = self.alloc_slice((E, R), np.uint32)
        s_fi = self.alloc_slice((E, R, k_cap), np.uint16)
        s_fv = self.alloc_slice((E, R, k_cap), np.float32)

        if cross_block_update:
            rc = self.lib.cml_hcd_full_pass_gs_f32(
                self.handle,
                pH16, pH32, phs, pal, sBio.ptr, sG.ptr, sBH.ptr if sBH else 0,
                s_fc_prev.ptr, s_fc.ptr, s_fi.ptr, s_fv.ptr,
                E, R, C, int(k_cap), int(bool(shared_H)), 1, 1,
            )
        else:
            rc = self.lib.cml_hcd_full_pass_f32(
                self.handle,
                pH16, pH32, phs, pal, sBio.ptr, sG.ptr, sBH.ptr if sBH else 0,
                s_fc.ptr, s_fi.ptr, s_fv.ptr,
                E, R, C, int(k_cap), int(bool(shared_H)), 1,
            )
        if rc != 0:
            raise RuntimeError("cml_hcd_full_pass[_gs]_f32 failed")
        return {
            "G_row": self.download_pinned(sG, slot=0),
            "B_out": self.download_pinned(sBio, slot=1),
            "flip_cnt": self.download_pinned(s_fc, slot=0),
            "flip_idx": self.download_pinned(s_fi, slot=1),
            "flip_val": self.download_pinned(s_fv, slot=0),
            "BH_out": self.download_pinned(sBH, slot=1) if sBH is not None else None,
            "kernel_ms": self.last_kernel_ms,
        }

    # --- 13. Exact O(B*D*T) Linear-Time Parallel Associative Scan (Replaces O(T^2) Causal Attention!) ---

    def linear_scan(
        self,
        a: Any,
        b: Any,
        *,
        channel_first: bool = True,
        sync: bool = True,
    ) -> Any:
        """Exact O(B*D*T) parallel associative scan: `h[t] = a[t] * h[t-1] + b[t]`.

        Args:
            a, b: shape `(B, D, T)` if `channel_first=True` (`layout=0`, Wave32 `GPU_SHFL_UP32`
                  prefix scan), or `(B, T, D)` if `channel_first=False` (`layout=1`, coalesced D).
        """
        layout = 0 if channel_first else 1
        if _is_torch_gpu_tensor(a) and _is_torch_gpu_tensor(b):
            import torch
            ac = a.contiguous()
            bc = b.contiguous()
            if channel_first:
                B_b, D_b, T_b = int(ac.shape[0]), int(ac.shape[1]), int(ac.shape[2])
            else:
                B_b, T_b, D_b = int(ac.shape[0]), int(ac.shape[1]), int(ac.shape[2])
            out = torch.empty_like(ac)
            rc = self.lib.cml_linear_scan_f32(
                self.handle, int(ac.data_ptr()), int(bc.data_ptr()), int(out.data_ptr()),
                B_b, D_b, T_b, layout, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_linear_scan_f32 failed")
            return out

        aa = _as_contig_np(a, np.float32)
        bb = _as_contig_np(b, np.float32)
        if aa.ndim != 3 or bb.shape != aa.shape:
            raise ValueError(f"Expected matching 3D arrays for linear_scan, got {aa.shape} and {bb.shape}")
        if channel_first:
            B_b, D_b, T_b = aa.shape
        else:
            B_b, T_b, D_b = aa.shape
        self._ensure_arena(aa.nbytes * 3 + 4096)
        self.reset_arena()
        pa, _ = self._stage_np(aa, np.float32, slot=0)
        pb, _ = self._stage_np(bb, np.float32, slot=1)
        so = self.alloc_slice(aa.shape, np.float32)
        if self.lib.cml_linear_scan_f32(self.handle, pa, pb, so.ptr, B_b, D_b, T_b, layout, 1) != 0:
            raise RuntimeError("cml_linear_scan_f32 failed")
        return self.download_pinned(so, slot=0)

    # --- 15. Exact O(B*D*T) Reverse-Time Parallel Associative Linear Scan Backward ---

    def linear_scan_bwd(
        self,
        a: Any,
        h_fwd: Any,
        dh: Any,
        *,
        channel_first: bool = True,
        sync: bool = True,
    ) -> tuple[Any, Any]:
        """Exact reverse-time parallel associative scan backward returning `(da, db)`."""
        layout = 0 if channel_first else 1
        if _is_torch_gpu_tensor(a) and _is_torch_gpu_tensor(h_fwd) and _is_torch_gpu_tensor(dh):
            import torch
            ac = a.contiguous()
            hc = h_fwd.contiguous()
            dhc = dh.contiguous()
            if channel_first:
                B_b, D_b, T_b = int(ac.shape[0]), int(ac.shape[1]), int(ac.shape[2])
            else:
                B_b, T_b, D_b = int(ac.shape[0]), int(ac.shape[1]), int(ac.shape[2])
            da = torch.empty_like(ac)
            db = torch.empty_like(ac)
            rc = self.lib.cml_linear_scan_bwd_f32(
                self.handle, int(ac.data_ptr()), int(hc.data_ptr()), int(dhc.data_ptr()),
                int(da.data_ptr()), int(db.data_ptr()), B_b, D_b, T_b, layout, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_linear_scan_bwd_f32 failed")
            return da, db

        aa = _as_contig_np(a, np.float32)
        hh = _as_contig_np(h_fwd, np.float32)
        ddh = _as_contig_np(dh, np.float32)
        if aa.ndim != 3 or hh.shape != aa.shape or ddh.shape != aa.shape:
            raise ValueError(f"Expected matching 3D arrays for linear_scan_bwd, got {aa.shape}, {hh.shape}, {ddh.shape}")
        if channel_first:
            B_b, D_b, T_b = aa.shape
        else:
            B_b, T_b, D_b = aa.shape
        self._ensure_arena(aa.nbytes * 5 + 4096)
        self.reset_arena()
        pa, _ = self._stage_np(aa, np.float32, slot=0)
        ph, _ = self._stage_np(hh, np.float32, slot=1)
        pdh, _ = self._stage_np(ddh, np.float32, slot=0)
        sda = self.alloc_slice(aa.shape, np.float32)
        sdb = self.alloc_slice(aa.shape, np.float32)
        if self.lib.cml_linear_scan_bwd_f32(self.handle, pa, ph, pdh, sda.ptr, sdb.ptr, B_b, D_b, T_b, layout, 1) != 0:
            raise RuntimeError("cml_linear_scan_bwd_f32 failed")
        return self.download_pinned(sda, slot=0), self.download_pinned(sdb, slot=1)

    # --- 16. Single-Pass Fused Binary Bitplane Unpack + FWHT-64 -> BF16 RNE ---

    def unpack_bitplane_fwht64_bf16(
        self,
        packed: Any,
        alpha: Any,
        row_bias: Any = None,
        *,
        normalize: bool = True,
        sync: bool = True,
    ) -> Any:
        """Fused multi-plane binary unpack + register-resident FWHT-64 -> BF16 RNE (zero intermediate DRAM)."""
        if _is_torch_gpu_tensor(packed):
            import torch
            pk = packed.contiguous()
            al = alpha.contiguous()
            rb = row_bias.contiguous() if row_bias is not None else None
            P, R, W = int(pk.shape[0]), int(pk.shape[1]), int(pk.shape[2])
            C = W * 32
            if C % 64 != 0:
                raise ValueError(f"C={C} must be a multiple of 64 for unpack_bitplane_fwht64_bf16")
            out = torch.empty((R, C), device=pk.device, dtype=torch.bfloat16)
            rc = self.lib.cml_unpack_bitplane_fwht64_bf16(
                self.handle, int(pk.data_ptr()), int(al.data_ptr()),
                int(rb.data_ptr()) if rb is not None else 0, int(out.data_ptr()),
                R, C, P, int(bool(normalize)), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_unpack_bitplane_fwht64_bf16 failed")
            return out

        pk = _as_contig_np(packed, np.uint32)
        al = _as_contig_np(alpha, np.float32)
        P, R, W = pk.shape
        C = W * 32
        if C % 64 != 0:
            raise ValueError(f"C={C} must be a multiple of 64 for unpack_bitplane_fwht64_bf16")
        self._ensure_arena(pk.nbytes + al.nbytes + R * C * 2 + R * 8 + 4096)
        self.reset_arena()
        ppk, _ = self._stage_np(pk, np.uint32, slot=0)
        pal, _ = self._stage_np(al, np.float32, slot=1)
        prb, _ = self._stage_np(row_bias, np.float32, slot=0)
        so = self.alloc_slice((R, C), np.uint16)
        if self.lib.cml_unpack_bitplane_fwht64_bf16(
            self.handle, ppk, pal, prb, so.ptr, R, C, P, int(bool(normalize)), 1
        ) != 0:
            raise RuntimeError("cml_unpack_bitplane_fwht64_bf16 failed")
        return self.download_pinned(so, slot=0)

    # --- 17..19. Stateful O(1)-Streaming + 2-Pass Multi-CTA O(log T) Associative Linear Scan ---

    def linear_scan_stateful(
        self,
        a: Any,
        b: Any,
        h_init: Any = None,
        *,
        return_final: bool = False,
        channel_first: bool = True,
        multi_cta: bool | None = None,
        sync: bool = True,
    ) -> Any:
        """Stateful O(1)-streaming (`T=1`) & O(log T) multi-CTA associative scan:
        `h[t] = a[t] * h[t-1] + b[t]`, `h[-1] = h_init` (default 0).

        Args:
            a, b: shape `(B, D, T)` if `channel_first=True`, else `(B, T, D)`.
            h_init: optional initial state of shape `(B, D)`.
            return_final: if True, returns `(out_h, h_final)` where `h_final` has shape `(B, D)`.
            multi_cta: `None` (auto), `True` (force 2-pass multi-CTA when `channel_first`),
                       or `False` (force single-pass).
        """
        layout = 0 if channel_first else 1
        mc_mode = 0 if multi_cta is None else (1 if multi_cta else -1)
        if _is_torch_gpu_tensor(a) and _is_torch_gpu_tensor(b):
            import torch
            ac = a.contiguous()
            bc = b.contiguous()
            hi = h_init.contiguous() if h_init is not None else None
            if channel_first:
                B_b, D_b, T_b = int(ac.shape[0]), int(ac.shape[1]), int(ac.shape[2])
            else:
                B_b, T_b, D_b = int(ac.shape[0]), int(ac.shape[1]), int(ac.shape[2])
            out = torch.empty_like(ac)
            hf = torch.empty((B_b, D_b), device=ac.device, dtype=ac.dtype) if return_final else None
            rc = self.lib.cml_linear_scan_stateful_f32(
                self.handle,
                int(ac.data_ptr()),
                int(bc.data_ptr()),
                int(hi.data_ptr()) if hi is not None else 0,
                int(out.data_ptr()),
                int(hf.data_ptr()) if hf is not None else 0,
                B_b, D_b, T_b, layout, mc_mode, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_linear_scan_stateful_f32 failed")
            return (out, hf) if return_final else out

        aa = _as_contig_np(a, np.float32)
        bb = _as_contig_np(b, np.float32)
        if aa.ndim != 3 or bb.shape != aa.shape:
            raise ValueError(f"Expected matching 3D arrays for linear_scan_stateful, got {aa.shape} and {bb.shape}")
        if channel_first:
            B_b, D_b, T_b = aa.shape
        else:
            B_b, T_b, D_b = aa.shape
        hi_a = _as_contig_np(h_init, np.float32) if h_init is not None else None
        if hi_a is not None and hi_a.shape != (B_b, D_b):
            raise ValueError(f"Expected h_init shape {(B_b, D_b)}, got {hi_a.shape}")
        self._ensure_arena(aa.nbytes * 3 + B_b * D_b * 16 + 4096)
        self.reset_arena()
        pa, _ = self._stage_np(aa, np.float32, slot=0)
        pb, _ = self._stage_np(bb, np.float32, slot=1)
        phi, _ = self._stage_np(hi_a, np.float32, slot=0)
        so = self.alloc_slice(aa.shape, np.float32)
        shf = self.alloc_slice((B_b, D_b), np.float32) if return_final else None
        rc = self.lib.cml_linear_scan_stateful_f32(
            self.handle, pa, pb, phi, so.ptr, shf.ptr if shf else 0,
            B_b, D_b, T_b, layout, mc_mode, 1,
        )
        if rc != 0:
            raise RuntimeError("cml_linear_scan_stateful_f32 failed")
        out_h = self.download_pinned(so, slot=0)
        if return_final and shf is not None:
            return out_h, self.download_pinned(shf, slot=1)
        return out_h

    def eval_linear_scan_sequence(
        self,
        a: Any,
        b: Any,
        h_init: Any = None,
        *,
        chunk_size: int | None = None,
        return_final: bool = False,
        channel_first: bool = False,
        multi_cta: bool | None = None,
        sync: bool = True,
    ) -> Any:
        """Full-sequence parallel evaluation of a streaming linear recurrence `h[t] = a[t] * h[t-1] + b[t]`.

        Returns the entire `[B, T, D]` (default `channel_first=False`) or `[B, D, T]`
        (`channel_first=True`) sequence in a single `O(log T)` parallel scan (or chunked
        with exact state carry-over when `chunk_size` is specified), matching frame-by-frame
        streaming evaluation to float32 precision while avoiding Python per-step overhead.
        """
        if chunk_size is None:
            return self.linear_scan_stateful(
                a,
                b,
                h_init=h_init,
                return_final=return_final,
                channel_first=channel_first,
                multi_cta=multi_cta,
                sync=sync,
            )

        cs = int(chunk_size)
        if cs <= 0:
            raise ValueError(f"chunk_size must be positive, got {cs}")

        is_torch = _is_torch_gpu_tensor(a) and _is_torch_gpu_tensor(b)
        time_axis = 2 if channel_first else 1
        T = int(a.shape[time_axis])
        if cs >= T:
            return self.linear_scan_stateful(
                a,
                b,
                h_init=h_init,
                return_final=return_final,
                channel_first=channel_first,
                multi_cta=multi_cta,
                sync=sync,
            )

        chunks: list[Any] = []
        h_cur = h_init
        for t0 in range(0, T, cs):
            t1 = min(T, t0 + cs)
            if channel_first:
                a_c = a[:, :, t0:t1]
                b_c = b[:, :, t0:t1]
            else:
                a_c = a[:, t0:t1, :]
                b_c = b[:, t0:t1, :]
            y_c, h_cur = self.linear_scan_stateful(
                a_c,
                b_c,
                h_init=h_cur,
                return_final=True,
                channel_first=channel_first,
                multi_cta=multi_cta,
                sync=(sync and t1 >= T),
            )
            chunks.append(y_c)

        if is_torch:
            import torch
            out = torch.cat(chunks, dim=time_axis)
        else:
            out = np.concatenate(chunks, axis=time_axis)
        return (out, h_cur) if return_final else out

    # --- 20..22. Native O(log N) Blelloch Exclusive Prefix Scan & O(N + K) Counting-Radix Bucketing ---

    def prefix_scan_u32(
        self,
        vals: Any,
        *,
        return_total: bool = False,
        sync: bool = True,
    ) -> Any:
        """Exact arbitrary-length multi-CTA O(log N) Blelloch exclusive prefix scan (0 host syncs!)."""
        if _is_torch_gpu_tensor(vals):
            import torch
            vc = vals.contiguous().view(-1)
            N = int(vc.numel())
            out_pre = torch.empty_like(vc)
            out_tot = torch.empty((1,), device=vc.device, dtype=vc.dtype) if return_total else None
            rc = self.lib.cml_prefix_scan_u32(
                self.handle,
                int(vc.data_ptr()) if N > 0 else 0,
                int(out_pre.data_ptr()) if N > 0 else 0,
                int(out_tot.data_ptr()) if out_tot is not None else 0,
                N, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_prefix_scan_u32 failed")
            return (out_pre.view(vals.shape), out_tot) if return_total else out_pre.view(vals.shape)

        va_raw = _as_contig_np(vals, np.uint32)
        orig_shape = va_raw.shape
        va = va_raw.ravel()
        N = int(va.size)
        self._ensure_arena(max(N * 8 + 4096, 4096))
        self.reset_arena()
        pin = 0
        spre = None
        if N > 0:
            pin, _ = self._stage_np(va, np.uint32, slot=0)
            spre = self.alloc_slice((N,), np.uint32)
        stot = self.alloc_slice((1,), np.uint32) if return_total else None
        rc = self.lib.cml_prefix_scan_u32(
            self.handle, pin, spre.ptr if spre else 0, stot.ptr if stot else 0, N, 1
        )
        if rc != 0:
            raise RuntimeError("cml_prefix_scan_u32 failed")
        pre = self.download_pinned(spre, slot=0).reshape(orig_shape) if spre is not None else np.zeros(orig_shape, dtype=np.uint32)
        if return_total and stot is not None:
            tot = int(self.download_pinned(stot, slot=1)[0])
            return pre, tot
        return pre

    def radix_bucket(
        self,
        keys: Any,
        values: Any = None,
        *,
        num_buckets: int = 256,
        shift: int = 0,
        mask: int = 0xFF,
        sync: bool = True,
    ) -> dict[str, Any]:
        """Native O(N + K) GPU counting-radix bucketing (LDS histogram + Blelloch scan + scatter).

        Keys are bucketed by `b = (key >> shift) & mask` (`0 <= b < num_buckets <= 256`).
        Supports optional paired `values` (`uint32`/`int32`) and both PyTorch GPU & NumPy inputs.
        """
        nb = int(num_buckets)
        sh = int(shift) & 31
        mk = int(mask) & 0xFFFFFFFF
        if nb <= 0 or nb > 256:
            raise ValueError(f"radix_bucket requires 1 <= num_buckets <= 256, got {nb}")

        if _is_torch_gpu_tensor(keys):
            import torch
            kc = keys.contiguous().view(-1)
            N = int(kc.numel())
            vc = values.contiguous().view(-1) if values is not None else None
            if vc is not None and int(vc.numel()) != N:
                raise ValueError(f"keys length {N} != values length {int(vc.numel())}")
            dev = kc.device
            counts = torch.empty((nb,), device=dev, dtype=torch.int32)
            offsets = torch.empty((nb,), device=dev, dtype=torch.int32)
            cursors = torch.empty((nb,), device=dev, dtype=torch.int32)
            keys_out = torch.empty_like(kc)
            vals_out = torch.empty_like(vc) if vc is not None else None
            rc = self.lib.cml_radix_bucket_u32(
                self.handle,
                int(kc.data_ptr()) if N > 0 else 0,
                int(vc.data_ptr()) if (vc is not None and N > 0) else 0,
                int(counts.data_ptr()),
                int(offsets.data_ptr()),
                int(cursors.data_ptr()),
                int(keys_out.data_ptr()) if N > 0 else 0,
                int(vals_out.data_ptr()) if (vals_out is not None and N > 0) else 0,
                N, nb, sh, mk, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_radix_bucket_u32 failed")
            return {
                "keys": keys_out,
                "values": vals_out,
                "counts": counts,
                "offsets": offsets,
                "kernel_ms": self.last_kernel_ms,
            }

        ka = _as_contig_np(keys, np.uint32).ravel()
        N = int(ka.size)
        va = _as_contig_np(values, np.uint32).ravel() if values is not None else None
        if va is not None and int(va.size) != N:
            raise ValueError(f"keys length {N} != values length {int(va.size)}")
        self._ensure_arena(N * (16 if va is not None else 8) + nb * 16 + 8192)
        self.reset_arena()
        pki = 0
        pvi = 0
        sko = None
        svo = None
        if N > 0:
            pki, _ = self._stage_np(ka, np.uint32, slot=0)
            if va is not None:
                pvi, _ = self._stage_np(va, np.uint32, slot=1)
            sko = self.alloc_slice((N,), np.uint32)
            if va is not None:
                svo = self.alloc_slice((N,), np.uint32)
        scnt = self.alloc_slice((nb,), np.uint32)
        spre = self.alloc_slice((nb,), np.uint32)
        scur = self.alloc_slice((nb,), np.uint32)
        rc = self.lib.cml_radix_bucket_u32(
            self.handle, pki, pvi, scnt.ptr, spre.ptr, scur.ptr,
            sko.ptr if sko else 0, svo.ptr if svo else 0,
            N, nb, sh, mk, 1,
        )
        if rc != 0:
            raise RuntimeError("cml_radix_bucket_u32 failed")
        return {
            "keys": self.download_pinned(sko, slot=0) if sko is not None else np.zeros((0,), dtype=np.uint32),
            "values": self.download_pinned(svo, slot=1) if svo is not None else None,
            "counts": self.download_pinned(scnt, slot=0),
            "offsets": self.download_pinned(spre, slot=1),
            "kernel_ms": self.last_kernel_ms,
        }

    # --- 23. Zero-Dependency Coalesced Wave32 Register-Input GEMV (+ Bias + Fused Act) ---

    def wave32_gemv(
        self,
        x: Any,
        weight: Any,
        bias: Any = None,
        *,
        act: str | None = None,
        sync: bool = True,
    ) -> Any:
        """Zero-dependency coalesced Wave32 GEMV: `Y = act(X @ W^T + bias)` (`0` cuBLAS/rocBLAS/Torch deps).

        Args:
            x: shape `(..., K)` (1D `(K,)` or ND `(..., K)`).
            weight: shape `(N, K)`.
            bias: optional shape `(N,)`.
            act: `None` (linear) or one of `'gelu'`, `'silu'`, `'safe_softplus'`, `'relu'`, `'elu'`.
        """
        act_mode = 0xFFFFFFFF if act is None else ACT_MODE_MAP[act.lower()]
        if _is_torch_gpu_tensor(x) and _is_torch_gpu_tensor(weight):
            import torch
            xc = x.contiguous()
            wc = weight.contiguous()
            bc = bias.contiguous() if bias is not None else None
            if wc.ndim != 2:
                raise ValueError(f"weight must be 2D (N, K), got shape {tuple(wc.shape)}")
            N, K = int(wc.shape[0]), int(wc.shape[1])
            if int(xc.shape[-1]) != K:
                raise ValueError(f"x last dim {int(xc.shape[-1])} != weight K {K}")
            out_shape = tuple(xc.shape[:-1]) + (N,)
            M = int(xc.numel() // K)
            y = torch.empty(out_shape, device=xc.device, dtype=xc.dtype)
            rc = self.lib.cml_wave32_gemv_f32(
                self.handle,
                int(xc.data_ptr()),
                int(wc.data_ptr()),
                int(bc.data_ptr()) if bc is not None else 0,
                int(y.data_ptr()),
                M, N, K, act_mode, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_wave32_gemv_f32 failed")
            return y

        xa = _as_contig_np(x, np.float32)
        wa = _as_contig_np(weight, np.float32)
        if wa.ndim != 2:
            raise ValueError(f"weight must be 2D (N, K), got shape {wa.shape}")
        N, K = int(wa.shape[0]), int(wa.shape[1])
        if xa.ndim < 1 or int(xa.shape[-1]) != K:
            raise ValueError(f"x shape {xa.shape} incompatible with weight shape {wa.shape}")
        out_shape = xa.shape[:-1] + (N,)
        M = int(xa.size // K)
        ba = _as_contig_np(bias, np.float32) if bias is not None else None
        if ba is not None and ba.shape != (N,):
            raise ValueError(f"bias shape {ba.shape} != ({N},)")
        self._ensure_arena(xa.nbytes + wa.nbytes + (ba.nbytes if ba is not None else 0) + M * N * 4 + 8192)
        self.reset_arena()
        px, _ = self._stage_np(xa, np.float32, slot=0)
        pw, _ = self._stage_np(wa, np.float32, slot=1)
        pb, _ = self._stage_np(ba, np.float32, slot=0)
        sy = self.alloc_slice(out_shape, np.float32)
        rc = self.lib.cml_wave32_gemv_f32(self.handle, px, pw, pb, sy.ptr, M, N, K, act_mode, 1)
        if rc != 0:
            raise RuntimeError("cml_wave32_gemv_f32 failed")
        return self.download_pinned(sy, slot=0)

    # --- 24. Fused 1-Pass RGB-D / VLM ViT Patchify + Projection + Optional LayerNorm ---

    def fused_rgbd_patch_norm(
        self,
        rgb_u8: Any,
        depth_f32: Any = None,
        patch_weight: Any = None,
        patch_bias: Any = None,
        ln_gamma: Any = None,
        ln_beta: Any = None,
        norm_stats: Any = None,
        *,
        patch_size: int = 16,
        layernorm: bool = True,
        hwc_patch: bool = False,
        eps: float = 1e-5,
        depth_max: float = 10.0,
        sync: bool = True,
    ) -> Any:
        """Fused 1-pass RGB-D / VLM ViT patchify + linear projection + optional LayerNorm.

        Zero intermediate NCHW FP32 image VRAM allocation! Accepts `[B, H, W, 3]` (or `[H, W, 3]`)
        `uint8` RGB images, optional `[B, H, W]` `float32` depth, and optional `[D_out, C_in*P*P]`
        (or 4D `[D_out, C_in, P, P]`) patch projection weights.
        """
        P = int(patch_size)
        if P <= 0 or P > 16:
            raise ValueError(f"fused_rgbd_patch_norm requires 1 <= patch_size <= 16, got {P}")
        flags = (1 if layernorm else 0) | (2 if hwc_patch else 0)
        inv_depth_max = (1.0 / float(depth_max)) if (depth_max is not None and float(depth_max) > 0.0) else 0.0

        if _is_torch_gpu_tensor(rgb_u8):
            import torch
            rc_t = rgb_u8.contiguous()
            squeeze_b = (rc_t.ndim == 3)
            if squeeze_b:
                rc_t = rc_t.unsqueeze(0)
            if rc_t.ndim != 4 or int(rc_t.shape[3]) != 3:
                raise ValueError(f"rgb_u8 must have shape (B, H, W, 3) or (H, W, 3), got {tuple(rgb_u8.shape)}")
            B, H, W = int(rc_t.shape[0]), int(rc_t.shape[1]), int(rc_t.shape[2])
            if H < P or W < P:
                raise ValueError(f"Image ({H}, {W}) smaller than patch_size={P}")
            dc_t = depth_f32.contiguous() if depth_f32 is not None else None
            if dc_t is not None and dc_t.ndim == 2:
                dc_t = dc_t.unsqueeze(0)
            C_in = 4 if dc_t is not None else 3
            patch_dim = C_in * P * P
            pw_t = patch_weight.contiguous() if patch_weight is not None else None
            if pw_t is not None:
                if pw_t.ndim == 4:
                    pw_t = pw_t.reshape(int(pw_t.shape[0]), -1)
                if pw_t.ndim != 2 or int(pw_t.shape[1]) != patch_dim:
                    raise ValueError(f"patch_weight expected (*, {patch_dim}), got {tuple(patch_weight.shape)}")
                D_out = int(pw_t.shape[0])
            else:
                D_out = patch_dim
            pb_t = patch_bias.contiguous() if patch_bias is not None else None
            lg_t = ln_gamma.contiguous() if ln_gamma is not None else None
            lb_t = ln_beta.contiguous() if ln_beta is not None else None
            ns_t = norm_stats.contiguous() if norm_stats is not None else None
            n_patches = (H // P) * (W // P)
            out = torch.empty((B, n_patches, D_out), device=rc_t.device, dtype=torch.float32)
            rc = self.lib.cml_fused_rgbd_patch_norm_f32(
                self.handle,
                int(rc_t.data_ptr()),
                int(dc_t.data_ptr()) if dc_t is not None else 0,
                int(pw_t.data_ptr()) if pw_t is not None else 0,
                int(pb_t.data_ptr()) if pb_t is not None else 0,
                int(lg_t.data_ptr()) if lg_t is not None else 0,
                int(lb_t.data_ptr()) if lb_t is not None else 0,
                int(ns_t.data_ptr()) if ns_t is not None else 0,
                int(out.data_ptr()),
                B, H, W, P, D_out, flags, float(eps), float(inv_depth_max), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_fused_rgbd_patch_norm_f32 failed")
            return out[0] if squeeze_b else out

        rgb = _as_contig_np(rgb_u8, np.uint8)
        squeeze_b = (rgb.ndim == 3)
        if squeeze_b:
            rgb = rgb[None, ...]
        if rgb.ndim != 4 or rgb.shape[3] != 3:
            raise ValueError(f"rgb_u8 must have shape (B, H, W, 3) or (H, W, 3), got {rgb_u8.shape}")
        B, H, W, _ = rgb.shape
        if H < P or W < P:
            raise ValueError(f"Image ({H}, {W}) smaller than patch_size={P}")
        dep = _as_contig_np(depth_f32, np.float32) if depth_f32 is not None else None
        if dep is not None and dep.ndim == 2:
            dep = dep[None, ...]
        C_in = 4 if dep is not None else 3
        patch_dim = C_in * P * P
        pw = _as_contig_np(patch_weight, np.float32) if patch_weight is not None else None
        if pw is not None:
            if pw.ndim == 4:
                pw = np.ascontiguousarray(pw.reshape(pw.shape[0], -1))
            if pw.ndim != 2 or pw.shape[1] != patch_dim:
                raise ValueError(f"patch_weight expected (*, {patch_dim}), got {patch_weight.shape}")
            D_out = int(pw.shape[0])
        else:
            D_out = patch_dim
        pb = _as_contig_np(patch_bias, np.float32) if patch_bias is not None else None
        lg = _as_contig_np(ln_gamma, np.float32) if ln_gamma is not None else None
        lb = _as_contig_np(ln_beta, np.float32) if ln_beta is not None else None
        ns = _as_contig_np(norm_stats, np.float32).ravel() if norm_stats is not None else None
        if ns is not None and ns.size != 6:
            raise ValueError(f"norm_stats must have 6 floats [mean_rgb, inv_std_rgb], got {ns.size}")

        n_patches = (H // P) * (W // P)
        need = (
            rgb.nbytes
            + (dep.nbytes if dep is not None else 0)
            + (pw.nbytes if pw is not None else 0)
            + D_out * 16
            + B * n_patches * D_out * 4
            + 16384
        )
        self._ensure_arena(need)
        self.reset_arena()
        prgb, _ = self._stage_np(rgb, np.uint8, slot=0)
        pdep, _ = self._stage_np(dep, np.float32, slot=1)
        ppw, _ = self._stage_np(pw, np.float32, slot=0)
        ppb, _ = self._stage_np(pb, np.float32, slot=1)
        plg, _ = self._stage_np(lg, np.float32, slot=0)
        plb, _ = self._stage_np(lb, np.float32, slot=1)
        pns, _ = self._stage_np(ns, np.float32, slot=0)
        sout = self.alloc_slice((B, n_patches, D_out), np.float32)
        rc = self.lib.cml_fused_rgbd_patch_norm_f32(
            self.handle, prgb, pdep, ppw, ppb, plg, plb, pns, sout.ptr,
            B, H, W, P, D_out, flags, float(eps), float(inv_depth_max), 1,
        )
        if rc != 0:
            raise RuntimeError("cml_fused_rgbd_patch_norm_f32 failed")
        out = self.download_pinned(sout, slot=0)
        return out[0] if squeeze_b else out

    # --- 27. Single-Kernel Batched O(N) Radix Top-K / Elite Select ---

    def radix_topk(
        self,
        scores: Any,
        k: int,
        *,
        largest: bool = True,
        sorted: bool = True,
        sync: bool = True,
    ) -> tuple[Any, Any]:
        """Single-kernel batched O(N) radix top-K / elite select (`0` DRAM scratch writes!).

        Args:
            scores: shape `(..., N)` float32 tensor or ndarray.
            k: number of top elements to select (`1 <= k <= N`).
            largest: if True select largest K, else smallest K.
            sorted: if True return selected items in exact sorted order with deterministic
                    ascending-index tie-breaking; if False return exact top-K multiset in O(N).
        Returns:
            `(values, indices)` with shapes `(..., k)` (`float32`, `int32`).
        """
        K = int(k)
        flags = (1 if largest else 0) | (2 if sorted else 0)
        if _is_torch_gpu_tensor(scores):
            import torch
            sc = scores.contiguous()
            if sc.ndim < 1:
                raise ValueError(f"radix_topk requires at least 1D scores, got shape {tuple(sc.shape)}")
            N = int(sc.shape[-1])
            if K <= 0 or K > N:
                raise ValueError(f"radix_topk requires 1 <= k <= N ({N}), got k={K}")
            B = int(sc.numel() // N)
            out_shape = tuple(sc.shape[:-1]) + (K,)
            vals = torch.empty(out_shape, device=sc.device, dtype=torch.float32)
            idx = torch.empty(out_shape, device=sc.device, dtype=torch.int32)
            rc = self.lib.cml_radix_topk_f32(
                self.handle, int(sc.data_ptr()), int(vals.data_ptr()), int(idx.data_ptr()),
                B, N, K, flags, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_radix_topk_f32 failed")
            return vals, idx

        sa = _as_contig_np(scores, np.float32)
        if sa.ndim < 1:
            raise ValueError(f"radix_topk requires at least 1D scores, got shape {sa.shape}")
        N = int(sa.shape[-1])
        if K <= 0 or K > N:
            raise ValueError(f"radix_topk requires 1 <= k <= N ({N}), got k={K}")
        B = int(sa.size // N)
        out_shape = sa.shape[:-1] + (K,)
        self._ensure_arena(sa.nbytes + B * K * 8 + 8192)
        self.reset_arena()
        psc, _ = self._stage_np(sa, np.float32, slot=0)
        sval = self.alloc_slice(out_shape, np.float32)
        sidx = self.alloc_slice(out_shape, np.int32)
        rc = self.lib.cml_radix_topk_f32(
            self.handle, psc, sval.ptr, sidx.ptr, B, N, K, flags, 1,
        )
        if rc != 0:
            raise RuntimeError("cml_radix_topk_f32 failed")
        return self.download_pinned(sval, slot=0), self.download_pinned(sidx, slot=1)

    # --- 28..30. O(HW) Anisotropic Depth Diffusion & Outward Pinhole Surface Normals ---

    def aniso_depth_cond(
        self,
        guide: Any,
        channel_weights: Any = None,
        *,
        sigma: float = 0.1,
        min_cond: float = 0.0,
        sync: bool = True,
    ) -> Any:
        """Compute 4-neighbor Perona-Malik edge conductivities `cond[4, H, W]` (`N, S, E, W`) in VRAM.

        Args:
            guide: shape `(C, H, W)` or `(B, C, H, W)` (or `(H, W)` treated as `C=1`).
            channel_weights: optional shape `(C,)` per-channel positive weights.
            sigma: Perona-Malik edge scale (`c = exp(-||dg||^2 / sigma^2)`).
            min_cond: lower conductivity floor for in-bounds edges (borders stay `0.0`).
        """
        sigma_safe = max(float(sigma), 1e-12)
        inv_sigma2 = 1.0 / (sigma_safe * sigma_safe)

        if _is_torch_gpu_tensor(guide):
            import torch
            gc = guide.contiguous()
            squeeze_b = False
            if gc.ndim == 2:
                gc = gc.unsqueeze(0).unsqueeze(0)
                squeeze_b = True
            elif gc.ndim == 3:
                gc = gc.unsqueeze(0)
                squeeze_b = True
            elif gc.ndim != 4:
                raise ValueError(f"guide must be 2D/3D/4D, got shape {tuple(guide.shape)}")
            B, C, H, W = int(gc.shape[0]), int(gc.shape[1]), int(gc.shape[2]), int(gc.shape[3])
            cw = channel_weights.contiguous() if channel_weights is not None else None
            if cw is not None and int(cw.numel()) != C:
                raise ValueError(f"channel_weights expected {C} elements, got {int(cw.numel())}")
            out = torch.empty((B, 4, H, W), device=gc.device, dtype=torch.float32)
            rc = self.lib.cml_aniso_depth_cond_f32(
                self.handle,
                int(gc.data_ptr()),
                int(cw.data_ptr()) if cw is not None else 0,
                int(out.data_ptr()),
                B, C, H, W, float(inv_sigma2), float(min_cond), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_aniso_depth_cond_f32 failed")
            return out[0] if squeeze_b else out

        ga = _as_contig_np(guide, np.float32)
        squeeze_b = False
        if ga.ndim == 2:
            ga = ga[None, None, :, :]
            squeeze_b = True
        elif ga.ndim == 3:
            ga = ga[None, :, :, :]
            squeeze_b = True
        elif ga.ndim != 4:
            raise ValueError(f"guide must be 2D/3D/4D, got shape {ga.shape}")
        B, C, H, W = ga.shape
        cwa = _as_contig_np(channel_weights, np.float32).ravel() if channel_weights is not None else None
        if cwa is not None and cwa.size != C:
            raise ValueError(f"channel_weights expected {C} elements, got {cwa.size}")
        need = ga.nbytes + (cwa.nbytes if cwa is not None else 0) + B * 4 * H * W * 4 + 8192
        self._ensure_arena(need)
        self.reset_arena()
        pg, _ = self._stage_np(ga, np.float32, slot=0)
        pcw, _ = self._stage_np(cwa, np.float32, slot=1)
        sout = self.alloc_slice((B, 4, H, W), np.float32)
        rc = self.lib.cml_aniso_depth_cond_f32(
            self.handle, pg, pcw, sout.ptr, B, C, H, W, float(inv_sigma2), float(min_cond), 1,
        )
        if rc != 0:
            raise RuntimeError("cml_aniso_depth_cond_f32 failed")
        out = self.download_pinned(sout, slot=0)
        return out[0] if squeeze_b else out

    def aniso_depth_rbsor_step(
        self,
        depth: Any,
        cond: Any,
        z_meas: Any = None,
        valid_mask: Any = None,
        *,
        parity: int = 0,
        omega: float = 1.65,
        lambda_data: float = 0.25,
        env_abs: float = 0.0,
        env_quad: float = 0.0,
        in_place: bool = False,
        sync: bool = True,
    ) -> Any:
        """Execute one Red-Black SOR pass (`parity in {0, 1}`) over `depth` using `cond[4, H, W]`."""
        p = int(parity) & 1
        if _is_torch_gpu_tensor(depth) and _is_torch_gpu_tensor(cond):
            import torch
            dc = depth.contiguous() if not in_place else depth
            if in_place and not dc.is_contiguous():
                raise ValueError("in_place=True requires a contiguous depth tensor")
            squeeze_b = (dc.ndim == 2)
            dc_v = dc.unsqueeze(0) if squeeze_b else dc
            if dc_v.ndim != 3:
                raise ValueError(f"depth must be (H, W) or (B, H, W), got shape {tuple(depth.shape)}")
            B, H, W = int(dc_v.shape[0]), int(dc_v.shape[1]), int(dc_v.shape[2])
            cc = cond.contiguous()
            cc_v = cc.unsqueeze(0) if cc.ndim == 3 else cc
            if tuple(cc_v.shape) != (B, 4, H, W):
                raise ValueError(f"cond expected {(B, 4, H, W)}, got {tuple(cond.shape)}")
            zm_t = z_meas.contiguous() if z_meas is not None else None
            vm_t = valid_mask.contiguous() if valid_mask is not None else None
            out = dc_v if in_place else torch.empty_like(dc_v)
            rc = self.lib.cml_aniso_depth_rbsor_f32(
                self.handle,
                int(dc_v.data_ptr()),
                int(cc_v.data_ptr()),
                int(zm_t.data_ptr()) if zm_t is not None else 0,
                int(vm_t.data_ptr()) if vm_t is not None else 0,
                int(out.data_ptr()),
                B, H, W, p, float(omega), float(lambda_data), float(env_abs), float(env_quad), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_aniso_depth_rbsor_f32 failed")
            return out[0] if squeeze_b else out

        da = _as_contig_np(depth, np.float32)
        squeeze_b = (da.ndim == 2)
        if squeeze_b:
            da = da[None, :, :]
        if da.ndim != 3:
            raise ValueError(f"depth must be (H, W) or (B, H, W), got shape {depth.shape}")
        B, H, W = da.shape
        ca = _as_contig_np(cond, np.float32)
        if ca.ndim == 3:
            ca = ca[None, :, :, :]
        if ca.shape != (B, 4, H, W):
            raise ValueError(f"cond expected {(B, 4, H, W)}, got {cond.shape}")
        zma = _as_contig_np(z_meas, np.float32) if z_meas is not None else None
        if zma is not None and zma.ndim == 2:
            zma = zma[None, :, :]
        vma = _as_contig_np(valid_mask, np.float32) if valid_mask is not None else None
        if vma is not None and vma.ndim == 2:
            vma = vma[None, :, :]
        need = da.nbytes * (3 if not in_place else 2) + ca.nbytes + (zma.nbytes if zma is not None else 0) + (vma.nbytes if vma is not None else 0) + 8192
        self._ensure_arena(need)
        self.reset_arena()
        sd_in = self.alloc_slice(da.shape, np.float32)
        self.upload_pinned(da, sd_in, slot=0, sync=False)
        pc, _ = self._stage_np(ca, np.float32, slot=1)
        pzm, _ = self._stage_np(zma, np.float32, slot=0)
        pvm, _ = self._stage_np(vma, np.float32, slot=1)
        sd_out = sd_in if in_place else self.alloc_slice(da.shape, np.float32)
        rc = self.lib.cml_aniso_depth_rbsor_f32(
            self.handle,
            sd_in.ptr, pc, pzm, pvm, sd_out.ptr,
            B, H, W, p, float(omega), float(lambda_data), float(env_abs), float(env_quad), 1,
        )
        if rc != 0:
            raise RuntimeError("cml_aniso_depth_rbsor_f32 failed")
        out = self.download_pinned(sd_out, slot=0)
        return out[0] if squeeze_b else out

    def anisotropic_depth_diffuse(
        self,
        depth: Any,
        guide: Any,
        z_meas: Any = None,
        valid_mask: Any = None,
        iters: int = 16,
        omega: float = 1.65,
        sigma: float = 0.1,
        lambda_data: float = 0.25,
        env_abs: float = 0.0,
        env_quad: float = 0.0,
        *,
        channel_weights: Any = None,
        min_cond: float = 0.0,
        in_place: bool = False,
        sync: bool = True,
    ) -> Any:
        """Fused O(HW) anisotropic depth diffusion (`1` cond + `2 * iters` Red-Black SOR, `0` intermediate host syncs).

        Args:
            depth: initial depth `(H, W)` or `(B, H, W)` (`float32`).
            guide: multi-channel edge guide `(C, H, W)` or `(B, C, H, W)` (or `(H, W)` for `C=1`).
            z_meas: optional measured depth `(H, W)` or `(B, H, W)` for data fidelity & envelope clamp.
            valid_mask: optional validity/confidence mask `(H, W)` or `(B, H, W)` (defaults to `z_meas > 0`).
            iters: number of full Red+Black SOR iterations (`2 * iters` checkerboard passes).
            omega: SOR relaxation parameter (`1.65` default; converges for `0 < omega < 2`).
            sigma: Perona-Malik edge scale (`c = exp(-||dg||^2 / sigma^2)`).
            lambda_data: data fidelity weight toward `z_meas` on valid pixels.
            env_abs: additive quantization-envelope radius around valid `z_meas` (`0.0` disables if `env_quad == 0`).
            env_quad: quadratic quantization-envelope coefficient (`env = env_abs + env_quad * z_meas^2`).
        """
        n_iters = max(int(iters), 0)
        if _is_torch_gpu_tensor(depth) and _is_torch_gpu_tensor(guide):
            import torch
            dc = depth.contiguous() if not in_place else depth
            if in_place and not dc.is_contiguous():
                raise ValueError("in_place=True requires a contiguous depth tensor")
            squeeze_b = (dc.ndim == 2)
            dc_v = dc.unsqueeze(0) if squeeze_b else dc
            if dc_v.ndim != 3:
                raise ValueError(f"depth must be (H, W) or (B, H, W), got shape {tuple(depth.shape)}")
            B, H, W = int(dc_v.shape[0]), int(dc_v.shape[1]), int(dc_v.shape[2])
            gc = guide.contiguous()
            if squeeze_b and gc.ndim == 2:
                gc_v = gc.unsqueeze(0).unsqueeze(0)
            elif squeeze_b and gc.ndim == 3:
                gc_v = gc.unsqueeze(0)
            else:
                gc_v = gc
            if gc_v.ndim != 4 or int(gc_v.shape[0]) != B or int(gc_v.shape[2]) != H or int(gc_v.shape[3]) != W:
                raise ValueError(f"guide expected (B={B}, C, H={H}, W={W}), got {tuple(guide.shape)}")
            C = int(gc_v.shape[1])
            cw_t = channel_weights.contiguous() if channel_weights is not None else None
            zm_t = z_meas.contiguous() if z_meas is not None else None
            vm_t = valid_mask.contiguous() if valid_mask is not None else None
            out = dc_v if in_place else torch.empty_like(dc_v)
            rc = self.lib.cml_anisotropic_depth_diffuse_f32(
                self.handle,
                int(dc_v.data_ptr()),
                int(gc_v.data_ptr()),
                int(cw_t.data_ptr()) if cw_t is not None else 0,
                int(zm_t.data_ptr()) if zm_t is not None else 0,
                int(vm_t.data_ptr()) if vm_t is not None else 0,
                0,
                int(out.data_ptr()),
                B, C, H, W, n_iters,
                float(omega), float(sigma), float(lambda_data),
                float(env_abs), float(env_quad), float(min_cond),
                int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_anisotropic_depth_diffuse_f32 failed")
            return out[0] if squeeze_b else out

        da = _as_contig_np(depth, np.float32)
        squeeze_b = (da.ndim == 2)
        if squeeze_b:
            da = da[None, :, :]
        if da.ndim != 3:
            raise ValueError(f"depth must be (H, W) or (B, H, W), got shape {depth.shape}")
        B, H, W = da.shape
        ga = _as_contig_np(guide, np.float32)
        if squeeze_b and ga.ndim == 2:
            ga = ga[None, None, :, :]
        elif squeeze_b and ga.ndim == 3:
            ga = ga[None, :, :, :]
        if ga.ndim != 4 or ga.shape[0] != B or ga.shape[2] != H or ga.shape[3] != W:
            raise ValueError(f"guide expected (B={B}, C, H={H}, W={W}), got {guide.shape}")
        C = int(ga.shape[1])
        cwa = _as_contig_np(channel_weights, np.float32).ravel() if channel_weights is not None else None
        if cwa is not None and cwa.size != C:
            raise ValueError(f"channel_weights expected {C} elements, got {cwa.size}")
        zma = _as_contig_np(z_meas, np.float32) if z_meas is not None else None
        if zma is not None and zma.ndim == 2:
            zma = zma[None, :, :]
        if zma is not None and zma.shape != (B, H, W):
            raise ValueError(f"z_meas expected {(B, H, W)}, got {zma.shape}")
        vma = _as_contig_np(valid_mask, np.float32) if valid_mask is not None else None
        if vma is not None and vma.ndim == 2:
            vma = vma[None, :, :]
        if vma is not None and vma.shape != (B, H, W):
            raise ValueError(f"valid_mask expected {(B, H, W)}, got {vma.shape}")

        cond_bytes = B * 4 * H * W * 4
        need = (
            da.nbytes
            + ga.nbytes
            + (cwa.nbytes if cwa is not None else 0)
            + (zma.nbytes if zma is not None else 0)
            + (vma.nbytes if vma is not None else 0)
            + cond_bytes
            + 16384
        )
        self._ensure_arena(need)
        self.reset_arena()
        sd = self.alloc_slice(da.shape, np.float32)
        self.upload_pinned(da, sd, slot=0, sync=False)
        pg, _ = self._stage_np(ga, np.float32, slot=1)
        pcw, _ = self._stage_np(cwa, np.float32, slot=0)
        pzm, _ = self._stage_np(zma, np.float32, slot=1)
        pvm, _ = self._stage_np(vma, np.float32, slot=0)
        scond = self.alloc_slice((B, 4, H, W), np.float32)
        rc = self.lib.cml_anisotropic_depth_diffuse_f32(
            self.handle,
            sd.ptr, pg, pcw, pzm, pvm, scond.ptr, sd.ptr,
            B, C, H, W, n_iters,
            float(omega), float(sigma), float(lambda_data),
            float(env_abs), float(env_quad), float(min_cond),
            1,
        )
        if rc != 0:
            raise RuntimeError("cml_anisotropic_depth_diffuse_f32 failed")
        out = self.download_pinned(sd, slot=0)
        return out[0] if squeeze_b else out

    def depth_normals(
        self,
        depth: Any,
        fx: float,
        fy: float | None = None,
        *,
        z_min: float = 1e-3,
        sync: bool = True,
    ) -> Any:
        """Compute unit outward pinhole surface normals `normals[3, H, W]` from metric depth.

        Unified camera-facing sign convention: `n = normalize(+gx * fx / z, -gy * fy / z, -1.0f)`
        with central differences, one-sided boundary/void guards, and `(0, 0, -1)` fallback where `z <= z_min`.
        """
        eff_fy = float(fx) if fy is None else float(fy)
        if _is_torch_gpu_tensor(depth):
            import torch
            dc = depth.contiguous()
            squeeze_b = (dc.ndim == 2)
            dc_v = dc.unsqueeze(0) if squeeze_b else dc
            if dc_v.ndim != 3:
                raise ValueError(f"depth must be (H, W) or (B, H, W), got shape {tuple(depth.shape)}")
            B, H, W = int(dc_v.shape[0]), int(dc_v.shape[1]), int(dc_v.shape[2])
            out = torch.empty((B, 3, H, W), device=dc.device, dtype=torch.float32)
            rc = self.lib.cml_depth_normals_f32(
                self.handle, int(dc_v.data_ptr()), int(out.data_ptr()),
                B, H, W, float(fx), eff_fy, float(z_min), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cml_depth_normals_f32 failed")
            return out[0] if squeeze_b else out

        da = _as_contig_np(depth, np.float32)
        squeeze_b = (da.ndim == 2)
        if squeeze_b:
            da = da[None, :, :]
        if da.ndim != 3:
            raise ValueError(f"depth must be (H, W) or (B, H, W), got shape {depth.shape}")
        B, H, W = da.shape
        self._ensure_arena(da.nbytes + B * 3 * H * W * 4 + 8192)
        self.reset_arena()
        pd, _ = self._stage_np(da, np.float32, slot=0)
        sout = self.alloc_slice((B, 3, H, W), np.float32)
        rc = self.lib.cml_depth_normals_f32(
            self.handle, pd, sout.ptr, B, H, W, float(fx), eff_fy, float(z_min), 1,
        )
        if rc != 0:
            raise RuntimeError("cml_depth_normals_f32 failed")
        out = self.download_pinned(sout, slot=0)
        return out[0] if squeeze_b else out


def ref_linear_scan(a: np.ndarray, b: np.ndarray, *, channel_first: bool = True) -> np.ndarray:
    """Exact sequential reference for `h[t] = a[t] * h[t-1] + b[t]` (`O(B*D*T)`)."""
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    out = np.empty_like(aa, dtype=np.float32)
    if channel_first:
        h = np.zeros(aa.shape[:2], dtype=np.float32)
        for t in range(aa.shape[2]):
            h = aa[:, :, t] * h + bb[:, :, t]
            out[:, :, t] = h
    else:
        h = np.zeros((aa.shape[0], aa.shape[2]), dtype=np.float32)
        for t in range(aa.shape[1]):
            h = aa[:, t, :] * h + bb[:, t, :]
            out[:, t, :] = h
    return out


def ref_linear_scan_bwd(
    a: np.ndarray,
    h_fwd: np.ndarray,
    dh: np.ndarray,
    *,
    channel_first: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact reverse-time analytical gradient reference `(da, db)` for `linear_scan`."""
    aa = np.asarray(a, dtype=np.float32)
    hh = np.asarray(h_fwd, dtype=np.float32)
    ddh = np.asarray(dh, dtype=np.float32)
    da = np.empty_like(aa, dtype=np.float32)
    db = np.empty_like(aa, dtype=np.float32)
    if channel_first:
        T = aa.shape[2]
        dh_acc = np.zeros(aa.shape[:2], dtype=np.float32)
        for t in range(T - 1, -1, -1):
            a_next = aa[:, :, t + 1] if (t + 1 < T) else np.float32(0.0)
            dh_acc = a_next * dh_acc + ddh[:, :, t]
            db[:, :, t] = dh_acc
            h_prev = hh[:, :, t - 1] if t > 0 else np.float32(0.0)
            da[:, :, t] = dh_acc * h_prev
    else:
        T = aa.shape[1]
        dh_acc = np.zeros((aa.shape[0], aa.shape[2]), dtype=np.float32)
        for t in range(T - 1, -1, -1):
            a_next = aa[:, t + 1, :] if (t + 1 < T) else np.float32(0.0)
            dh_acc = a_next * dh_acc + ddh[:, t, :]
            db[:, t, :] = dh_acc
            h_prev = hh[:, t - 1, :] if t > 0 else np.float32(0.0)
            da[:, t, :] = dh_acc * h_prev
    return da, db


def ref_unpack_bitplane_fwht64_bf16(
    packed: np.ndarray,
    alpha: np.ndarray,
    row_bias: np.ndarray | None = None,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """Exact CPU reference for fused multi-plane binary unpack + FWHT-64 -> BF16 RNE (`uint16`)."""
    pk = np.asarray(packed, dtype=np.uint32)
    al = np.asarray(alpha, dtype=np.float32)
    P, R, W = pk.shape
    C = W * 32
    acc = np.zeros((R, C), dtype=np.float32)
    if row_bias is not None:
        acc += np.asarray(row_bias, dtype=np.float32)[:, None]
    shifts = np.arange(32, dtype=np.uint32)[None, None, :]
    for p in range(P):
        bits = ((pk[p, :, :, None] >> shifts) & np.uint32(1)).reshape(R, C)
        sgn = np.where(bits != 0, np.float32(1.0), np.float32(-1.0))
        acc += al[:, p : p + 1] * sgn
    rot = ref_kron_fwht64(acc, normalize=normalize)
    return _f32_to_bf16_u16_ref(rot)


def ref_linear_scan_stateful(
    a: np.ndarray,
    b: np.ndarray,
    h_init: np.ndarray | None = None,
    *,
    return_final: bool = False,
    channel_first: bool = True,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact sequential reference for stateful `h[t] = a[t] * h[t-1] + b[t]` with optional `h_init`."""
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    out = np.empty_like(aa, dtype=np.float32)
    if channel_first:
        h = (
            np.asarray(h_init, dtype=np.float32).copy()
            if h_init is not None
            else np.zeros(aa.shape[:2], dtype=np.float32)
        )
        for t in range(aa.shape[2]):
            h = aa[:, :, t] * h + bb[:, :, t]
            out[:, :, t] = h
    else:
        h = (
            np.asarray(h_init, dtype=np.float32).copy()
            if h_init is not None
            else np.zeros((aa.shape[0], aa.shape[2]), dtype=np.float32)
        )
        for t in range(aa.shape[1]):
            h = aa[:, t, :] * h + bb[:, t, :]
            out[:, t, :] = h
    if return_final:
        return out, h.astype(np.float32)
    return out


def ref_eval_linear_scan_sequence(
    a: np.ndarray,
    b: np.ndarray,
    h_init: np.ndarray | None = None,
    *,
    return_final: bool = False,
    channel_first: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact sequential CPU reference for full-sequence `[B, T, D]` (or `[B, D, T]`) scan eval."""
    return ref_linear_scan_stateful(
        a, b, h_init=h_init, return_final=return_final, channel_first=channel_first
    )


def ref_prefix_scan_u32(
    vals: np.ndarray,
    *,
    return_total: bool = False,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Exact CPU reference for exclusive `uint32` prefix scan."""
    va = np.asarray(vals, dtype=np.uint32).ravel()
    n = int(va.size)
    out = np.zeros((n,), dtype=np.uint32)
    if n > 1:
        out[1:] = np.cumsum(va[:-1], dtype=np.uint64).astype(np.uint32)
    if return_total:
        tot = int(np.sum(va, dtype=np.uint64) & np.uint64(0xFFFFFFFF)) if n > 0 else 0
        return out, tot
    return out


def ref_radix_bucket(
    keys: np.ndarray,
    values: np.ndarray | None = None,
    *,
    num_buckets: int = 256,
    shift: int = 0,
    mask: int = 0xFF,
) -> dict[str, Any]:
    """Exact O(N + K) CPU counting-radix bucketing reference."""
    ka = np.asarray(keys, dtype=np.uint32).ravel()
    va = np.asarray(values, dtype=np.uint32).ravel() if values is not None else None
    nb = int(num_buckets)
    sh = np.uint32(int(shift) & 31)
    mk = np.uint32(int(mask) & 0xFFFFFFFF)
    buckets = (ka >> sh) & mk
    valid = buckets < np.uint32(nb)
    counts = np.bincount(buckets[valid].astype(np.int64), minlength=nb)[:nb].astype(np.uint32)
    offsets = ref_prefix_scan_u32(counts, return_total=False)
    order = np.argsort(buckets, kind="stable")
    return {
        "keys": ka[order].astype(np.uint32),
        "values": va[order].astype(np.uint32) if va is not None else None,
        "counts": counts,
        "offsets": offsets,
    }


def ref_wave32_gemv(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    act: str | None = None,
) -> np.ndarray:
    """Exact FP32 CPU reference for `Y = act(X @ W^T + bias)`."""
    xa = np.asarray(x, dtype=np.float32)
    wa = np.asarray(weight, dtype=np.float32)
    y = np.matmul(xa, wa.T).astype(np.float32)
    if bias is not None:
        y = (y + np.asarray(bias, dtype=np.float32)).astype(np.float32)
    if act is not None:
        y = ref_bias_act(y, None, act=act)
    return y.astype(np.float32)


def ref_fused_rgbd_patch_norm(
    rgb_u8: np.ndarray,
    depth_f32: np.ndarray | None = None,
    patch_weight: np.ndarray | None = None,
    patch_bias: np.ndarray | None = None,
    ln_gamma: np.ndarray | None = None,
    ln_beta: np.ndarray | None = None,
    norm_stats: np.ndarray | None = None,
    *,
    patch_size: int = 16,
    layernorm: bool = True,
    hwc_patch: bool = False,
    eps: float = 1e-5,
    depth_max: float = 10.0,
) -> np.ndarray:
    """Exact pure-NumPy reference for `chrono_ml_fused_rgbd_patch_norm_f32`."""
    P = int(patch_size)
    rgb = np.asarray(rgb_u8, dtype=np.uint8)
    squeeze_b = (rgb.ndim == 3)
    if squeeze_b:
        rgb = rgb[None, ...]
    B, H, W, _ = rgb.shape
    gh, gw = H // P, W // P
    img_rgb = rgb[:, : gh * P, : gw * P, :].astype(np.float32) * np.float32(1.0 / 255.0)
    if norm_stats is not None:
        ns = np.asarray(norm_stats, dtype=np.float32).ravel()
        img_rgb = (img_rgb - ns[:3][None, None, None, :]) * ns[3:6][None, None, None, :]

    if depth_f32 is not None:
        dep = np.asarray(depth_f32, dtype=np.float32)
        if dep.ndim == 2:
            dep = dep[None, ...]
        dep = dep[:, : gh * P, : gw * P]
        inv_dm = (1.0 / float(depth_max)) if (depth_max is not None and float(depth_max) > 0.0) else 0.0
        finite = np.isfinite(dep)
        if inv_dm > 0.0:
            dep_n = np.where(finite, np.clip(dep * np.float32(inv_dm), np.float32(0.0), np.float32(1.0)), np.float32(0.0))
        else:
            dep_n = np.where(finite, dep, np.float32(0.0))
        img = np.concatenate([img_rgb, dep_n[..., None]], axis=-1).astype(np.float32)
    else:
        img = img_rgb.astype(np.float32)

    C_in = img.shape[-1]
    # Reshape [B, gh, P, gw, P, C_in] -> [B, gh*gw, P, P, C_in]
    patches = img.reshape(B, gh, P, gw, P, C_in).transpose(0, 1, 3, 2, 4, 5).reshape(B, gh * gw, P, P, C_in)
    if hwc_patch:
        flat = patches.reshape(B, gh * gw, P * P * C_in)
    else:
        # CHW Conv2d layout: [B, n_patches, C_in, P, P] -> [B, n_patches, C_in * P * P]
        flat = patches.transpose(0, 1, 4, 2, 3).reshape(B, gh * gw, C_in * P * P)

    if patch_weight is not None:
        pw = np.asarray(patch_weight, dtype=np.float32)
        if pw.ndim == 4:
            pw = pw.reshape(pw.shape[0], -1)
        tokens = np.matmul(flat, pw.T).astype(np.float32)
    else:
        tokens = flat.astype(np.float32)

    if patch_bias is not None:
        tokens = (tokens + np.asarray(patch_bias, dtype=np.float32)[None, None, :]).astype(np.float32)

    if layernorm:
        tokens, _ = ref_residual_layernorm(tokens, None, ln_gamma, ln_beta, eps=eps)

    return tokens[0] if squeeze_b else tokens


def ref_radix_topk(
    scores: np.ndarray,
    k: int,
    *,
    largest: bool = True,
    sorted: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact pure-NumPy reference for batched top-K selection with deterministic tie-breaking."""
    sa = np.asarray(scores, dtype=np.float32)
    K = int(k)
    N = int(sa.shape[-1])
    if K <= 0 or K > N:
        raise ValueError(f"ref_radix_topk requires 1 <= k <= N ({N}), got k={K}")
    orig_prefix = sa.shape[:-1]
    flat = sa.reshape(-1, N)
    B = flat.shape[0]
    out_vals = np.empty((B, K), dtype=np.float32)
    out_idx = np.empty((B, K), dtype=np.int32)
    for b in range(B):
        row = flat[b]
        u = np.ascontiguousarray(row, dtype=np.float32).view(np.uint32)
        is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
        u_canon = np.where(u == np.uint32(0x80000000), np.uint32(0), u)
        mask = np.where((u_canon & np.uint32(0x80000000)) != 0, np.uint32(0xFFFFFFFF), np.uint32(0x80000000))
        asc = u_canon ^ mask
        keys = (~asc) if largest else asc
        keys = np.where(is_nan, np.uint32(0xFFFFFFFF), keys)
        # Stable argsort breaks ties by smaller original index, matching GPU kernel!
        order = np.argsort(keys, kind="stable")[:K]
        out_idx[b] = order.astype(np.int32)
        out_vals[b] = row[order]
    return out_vals.reshape(orig_prefix + (K,)), out_idx.reshape(orig_prefix + (K,))


def ref_aniso_depth_cond(
    guide: np.ndarray,
    channel_weights: np.ndarray | None = None,
    *,
    sigma: float = 0.1,
    min_cond: float = 0.0,
) -> np.ndarray:
    """Exact FP64 pure-NumPy reference for `chrono_ml_aniso_depth_cond_f32` (`N, S, E, W`)."""
    g = np.asarray(guide, dtype=np.float64)
    squeeze_b = False
    if g.ndim == 2:
        g = g[None, None, :, :]
        squeeze_b = True
    elif g.ndim == 3:
        g = g[None, :, :, :]
        squeeze_b = True
    elif g.ndim != 4:
        raise ValueError(f"guide must be 2D/3D/4D, got shape {g.shape}")
    B, C, H, W = g.shape
    w = (
        np.asarray(channel_weights, dtype=np.float64).reshape(1, C, 1, 1)
        if channel_weights is not None
        else np.ones((1, C, 1, 1), dtype=np.float64)
    )
    sigma_safe = max(float(sigma), 1e-12)
    inv_s2 = 1.0 / (sigma_safe * sigma_safe)
    floor_c = max(float(min_cond), 0.0)
    cond = np.zeros((B, 4, H, W), dtype=np.float64)
    if H > 1:
        dn = g[:, :, 1:, :] - g[:, :, :-1, :]
        d2n = np.sum(w * (dn * dn), axis=1)
        cond[:, 0, 1:, :] = np.maximum(np.exp(-d2n * inv_s2), floor_c)
        cond[:, 1, :-1, :] = cond[:, 0, 1:, :]
    if W > 1:
        de = g[:, :, :, :-1] - g[:, :, :, 1:]
        d2e = np.sum(w * (de * de), axis=1)
        cond[:, 2, :, :-1] = np.maximum(np.exp(-d2e * inv_s2), floor_c)
        cond[:, 3, :, 1:] = cond[:, 2, :, :-1]
    out = cond.astype(np.float32)
    return out[0] if squeeze_b else out


def ref_aniso_depth_rbsor_step(
    depth: np.ndarray,
    cond: np.ndarray,
    z_meas: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    *,
    parity: int = 0,
    omega: float = 1.65,
    lambda_data: float = 0.25,
    env_abs: float = 0.0,
    env_quad: float = 0.0,
) -> np.ndarray:
    """Exact FP64 pure-NumPy reference for one checkerboard Red-Black SOR sweep."""
    d = np.asarray(depth, dtype=np.float64)
    squeeze_b = (d.ndim == 2)
    if squeeze_b:
        d = d[None, :, :]
    B, H, W = d.shape
    c = np.asarray(cond, dtype=np.float64)
    if c.ndim == 3:
        c = c[None, :, :, :]

    num = np.zeros((B, H, W), dtype=np.float64)
    den = np.zeros((B, H, W), dtype=np.float64)
    fin = np.isfinite(d)
    safe_d = np.where(fin, d, 0.0)
    if H > 1:
        fn = fin[:, :-1, :]
        cn = np.where(fn, c[:, 0, 1:, :], 0.0)
        num[:, 1:, :] += cn * safe_d[:, :-1, :]
        den[:, 1:, :] += cn
        fs = fin[:, 1:, :]
        cs = np.where(fs, c[:, 1, :-1, :], 0.0)
        num[:, :-1, :] += cs * safe_d[:, 1:, :]
        den[:, :-1, :] += cs
    if W > 1:
        fe = fin[:, :, 1:]
        ce = np.where(fe, c[:, 2, :, :-1], 0.0)
        num[:, :, :-1] += ce * safe_d[:, :, 1:]
        den[:, :, :-1] += ce
        fw = fin[:, :, :-1]
        cw = np.where(fw, c[:, 3, :, 1:], 0.0)
        num[:, :, 1:] += cw * safe_d[:, :, :-1]
        den[:, :, 1:] += cw

    zm = None
    vm = None
    z_ok = None
    if z_meas is not None:
        zm = np.asarray(z_meas, dtype=np.float64)
        if zm.ndim == 2:
            zm = zm[None, :, :]
        z_ok = np.isfinite(zm) & (zm > 0.0)
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=np.float64)
            if vm.ndim == 2:
                vm = vm[None, :, :]
            vm = np.maximum(vm, 0.0)
        else:
            vm = np.ones((B, H, W), dtype=np.float64)
        if float(lambda_data) > 0.0:
            active_data = z_ok & (vm > 0.0)
            lam = np.where(active_data, float(lambda_data) * vm, 0.0)
            safe_zm = np.where(active_data, zm, 0.0)
            num += lam * safe_zm
            den += lam

    has_den = den > 1e-12
    safe_den = np.where(has_den, den, 1.0)
    d_gs = np.where(has_den, num / safe_den, safe_d)
    d_new = np.where(has_den, np.where(fin, safe_d + float(omega) * (d_gs - safe_d), d_gs), safe_d)

    if zm is not None and (float(env_abs) > 0.0 or float(env_quad) > 0.0):
        env_mask = z_ok & (np.ones_like(z_ok) if valid_mask is None else (vm >= 0.5))
        safe_zm = np.where(env_mask, zm, 0.0)
        env = np.maximum(float(env_abs) + float(env_quad) * safe_zm * safe_zm, 0.0)
        clamped = np.clip(d_new, safe_zm - env, safe_zm + env)
        d_new = np.where(env_mask, clamped, d_new)

    yy, xx = np.indices((H, W))
    active = (((yy + xx) & 1) == (int(parity) & 1))[None, :, :]
    out = np.where(active, d_new, d).astype(np.float32)
    return out[0] if squeeze_b else out


def ref_anisotropic_depth_diffuse(
    depth: np.ndarray,
    guide: np.ndarray,
    z_meas: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
    iters: int = 16,
    omega: float = 1.65,
    sigma: float = 0.1,
    lambda_data: float = 0.25,
    env_abs: float = 0.0,
    env_quad: float = 0.0,
    *,
    channel_weights: np.ndarray | None = None,
    min_cond: float = 0.0,
) -> np.ndarray:
    """Exact FP64 pure-NumPy reference for `anisotropic_depth_diffuse` (`1` cond + `2 * iters` RB-SOR)."""
    d = np.asarray(depth, dtype=np.float64)
    squeeze_b = (d.ndim == 2)
    if squeeze_b:
        d = d[None, :, :]
    B, H, W = d.shape
    g = np.asarray(guide, dtype=np.float64)
    if squeeze_b and g.ndim == 2:
        g = g[None, None, :, :]
    elif squeeze_b and g.ndim == 3:
        g = g[None, :, :, :]

    # Compute conductivities in FP64
    C = g.shape[1]
    w = (
        np.asarray(channel_weights, dtype=np.float64).reshape(1, C, 1, 1)
        if channel_weights is not None
        else np.ones((1, C, 1, 1), dtype=np.float64)
    )
    sigma_safe = max(float(sigma), 1e-12)
    inv_s2 = 1.0 / (sigma_safe * sigma_safe)
    floor_c = max(float(min_cond), 0.0)
    c = np.zeros((B, 4, H, W), dtype=np.float64)
    if H > 1:
        dn = g[:, :, 1:, :] - g[:, :, :-1, :]
        d2n = np.sum(w * (dn * dn), axis=1)
        c[:, 0, 1:, :] = np.maximum(np.exp(-d2n * inv_s2), floor_c)
        c[:, 1, :-1, :] = c[:, 0, 1:, :]
    if W > 1:
        de = g[:, :, :, :-1] - g[:, :, :, 1:]
        d2e = np.sum(w * (de * de), axis=1)
        c[:, 2, :, :-1] = np.maximum(np.exp(-d2e * inv_s2), floor_c)
        c[:, 3, :, 1:] = c[:, 2, :, :-1]

    zm = None
    vm = None
    z_ok = None
    if z_meas is not None:
        zm = np.asarray(z_meas, dtype=np.float64)
        if zm.ndim == 2:
            zm = zm[None, :, :]
        z_ok = np.isfinite(zm) & (zm > 0.0)
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=np.float64)
            if vm.ndim == 2:
                vm = vm[None, :, :]
            vm = np.maximum(vm, 0.0)
        else:
            vm = np.ones((B, H, W), dtype=np.float64)

    yy, xx = np.indices((H, W))
    mask_p = [(((yy + xx) & 1) == 0)[None, :, :], (((yy + xx) & 1) == 1)[None, :, :]]
    has_env = (zm is not None) and (float(env_abs) > 0.0 or float(env_quad) > 0.0)
    if has_env:
        env_mask = z_ok & (np.ones_like(z_ok) if valid_mask is None else (vm >= 0.5))
        safe_zm_env = np.where(env_mask, zm, 0.0)
        env_rad = np.maximum(float(env_abs) + float(env_quad) * safe_zm_env * safe_zm_env, 0.0)
    else:
        env_mask = None
        safe_zm_env = None
        env_rad = None

    if zm is not None and float(lambda_data) > 0.0:
        active_data = z_ok & (vm > 0.0)
        lam_map = np.where(active_data, float(lambda_data) * vm, 0.0)
        lam_zm_map = lam_map * np.where(active_data, zm, 0.0)
    else:
        lam_map = None
        lam_zm_map = None

    cur = d.copy()
    for _ in range(max(int(iters), 0)):
        for p in (0, 1):
            num = np.zeros((B, H, W), dtype=np.float64)
            den = np.zeros((B, H, W), dtype=np.float64)
            fin = np.isfinite(cur)
            safe_cur = np.where(fin, cur, 0.0)
            if H > 1:
                fn = fin[:, :-1, :]
                cn = np.where(fn, c[:, 0, 1:, :], 0.0)
                num[:, 1:, :] += cn * safe_cur[:, :-1, :]
                den[:, 1:, :] += cn
                fs = fin[:, 1:, :]
                cs = np.where(fs, c[:, 1, :-1, :], 0.0)
                num[:, :-1, :] += cs * safe_cur[:, 1:, :]
                den[:, :-1, :] += cs
            if W > 1:
                fe = fin[:, :, 1:]
                ce = np.where(fe, c[:, 2, :, :-1], 0.0)
                num[:, :, :-1] += ce * safe_cur[:, :, 1:]
                den[:, :, :-1] += ce
                fw = fin[:, :, :-1]
                cw = np.where(fw, c[:, 3, :, 1:], 0.0)
                num[:, :, 1:] += cw * safe_cur[:, :, :-1]
                den[:, :, 1:] += cw
            if lam_map is not None:
                num += lam_zm_map
                den += lam_map
            has_den = den > 1e-12
            safe_den = np.where(has_den, den, 1.0)
            d_gs = np.where(has_den, num / safe_den, safe_cur)
            d_new = np.where(has_den, np.where(fin, safe_cur + float(omega) * (d_gs - safe_cur), d_gs), safe_cur)
            if has_env:
                clamped = np.clip(d_new, safe_zm_env - env_rad, safe_zm_env + env_rad)
                d_new = np.where(env_mask, clamped, d_new)
            cur = np.where(mask_p[p], d_new, cur)

    out = cur.astype(np.float32)
    return out[0] if squeeze_b else out


def ref_depth_normals(
    depth: np.ndarray,
    fx: float,
    fy: float | None = None,
    *,
    z_min: float = 1e-3,
) -> np.ndarray:
    """Exact FP64 pure-NumPy reference for `chrono_ml_depth_normals_f32`."""
    d = np.asarray(depth, dtype=np.float64)
    squeeze_b = (d.ndim == 2)
    if squeeze_b:
        d = d[None, :, :]
    B, H, W = d.shape
    eff_fy = float(fx) if fy is None else float(fy)
    z_floor = max(float(z_min), 0.0)
    valid = np.isfinite(d) & (d > z_floor)
    safe_d = np.where(valid, d, 0.0)

    has_l = np.zeros((B, H, W), dtype=bool)
    has_r = np.zeros((B, H, W), dtype=bool)
    zl = np.zeros((B, H, W), dtype=np.float64)
    zr = np.zeros((B, H, W), dtype=np.float64)
    if W > 1:
        has_l[:, :, 1:] = valid[:, :, :-1]
        has_r[:, :, :-1] = valid[:, :, 1:]
        zl[:, :, 1:] = safe_d[:, :, :-1]
        zr[:, :, :-1] = safe_d[:, :, 1:]
    gx = np.where(
        has_l & has_r,
        0.5 * (zr - zl),
        np.where(has_r, zr - safe_d, np.where(has_l, safe_d - zl, 0.0)),
    )

    has_u = np.zeros((B, H, W), dtype=bool)
    has_d = np.zeros((B, H, W), dtype=bool)
    zu = np.zeros((B, H, W), dtype=np.float64)
    zd = np.zeros((B, H, W), dtype=np.float64)
    if H > 1:
        has_u[:, 1:, :] = valid[:, :-1, :]
        has_d[:, :-1, :] = valid[:, 1:, :]
        zu[:, 1:, :] = safe_d[:, :-1, :]
        zd[:, :-1, :] = safe_d[:, 1:, :]
    gy = np.where(
        has_u & has_d,
        0.5 * (zd - zu),
        np.where(has_d, zd - safe_d, np.where(has_u, safe_d - zu, 0.0)),
    )

    safe_z = np.where(valid, d, 1.0)
    rx = gx * float(fx) / safe_z
    ry = -gy * eff_fy / safe_z
    inv_norm = 1.0 / np.sqrt(rx * rx + ry * ry + 1.0)
    nx = np.where(valid, rx * inv_norm, 0.0)
    ny = np.where(valid, ry * inv_norm, 0.0)
    nz = np.where(valid, -inv_norm, -1.0)
    out = np.stack([nx, ny, nz], axis=1).astype(np.float32)
    return out[0] if squeeze_b else out
