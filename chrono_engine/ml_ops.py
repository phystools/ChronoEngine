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
        """Exact O(log N) Blelloch work-efficient exclusive prefix scan in LDS (`N <= 1024`)."""
        if _is_torch_gpu_tensor(vals):
            import torch
            vc = vals.contiguous().view(-1)
            N = int(vc.numel())
            if N > 1024:
                raise ValueError(f"prefix_scan_u32 supports N <= 1024, got N={N}")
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

        va = _as_contig_np(vals, np.uint32).ravel()
        N = int(va.size)
        if N > 1024:
            raise ValueError(f"prefix_scan_u32 supports N <= 1024, got N={N}")
        self._ensure_arena(max(N * 12, 64) + 4096)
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
        pre = self.download_pinned(spre, slot=0) if spre is not None else np.zeros((0,), dtype=np.uint32)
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
