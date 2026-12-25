"""ChronoBLAS — Multi-Vendor Zero-Spill GEMM & Fused-GEMM Python SDK.

Provides direct Python bindings over ChronoEngine's 9-kernel standalone `chrono_blas`
GPU module across NVIDIA CUDA (`sm_75..sm_120`), AMD ROCm HIP (`gfx1032/1035/1103/gfx942`),
and Apple Silicon Metal 3/4 (`Apple7..Apple10+`):

  1. Skinny Split-K FP32 & FP16/BF16 GEMV/GEMM (`M = 1..64`, 8x weight reuse, zero atomics)
  2. Deterministic `float4` Split-K reduction + fused epilogue (`alpha`, `beta*res`, `bias`, `act`)
  3. High-occupancy `64x64` & peak-AI `128x64` FP32 / CUDA `sm_80+` TF32 Tensor-Core SGEMM
  4. Hardware Tensor-Core (`mma.sync` + `cp.async.cg` + `ldmatrix.x4`) / RDNA3 WMMA /
     RDNA2 `v_dot2c_f32_f16` / Apple `simdgroup_half8x8` FP16 & BF16 GEMM
  5. Single-`X`-load fused dual-projection `SwiGLU` (`0` intermediate HBM writes/reads!)
  6. Persistent zero-HBM 2-layer robotics MLP (`D_hid <= 256` resident in LDS/SMEM!)

Zero eager `torch` import: seamlessly accepts `ChronoArenaSlice`, zero-copy PyTorch CUDA/ROCm
tensors via `.data_ptr()`, or NumPy arrays via double-buffered pinned host staging.
"""

from __future__ import annotations

import ctypes
from ctypes import c_char_p, c_float, c_int, c_uint32, c_uint64, c_void_p
from pathlib import Path
from typing import Any

import numpy as np

from .autotune import (
    GemmTileConfig,
    GpuDeviceProfileC,
    GpuProfile,
    gemm_autotune_cache_path,
    load_gemm_autotune_cache,
    resolve_gpu_module,
    save_gemm_autotune_cache,
    shared_lib_path,
)
from .ml_ops import ChronoArenaSlice

BLAS_ACT_MAP: dict[str, int] = {
    "gelu": 0,
    "gelu_tanh": 0,
    "silu": 1,
    "swish": 1,
    "safe_softplus": 2,
    "softplus": 2,
    "relu": 3,
    "elu": 4,
    "linear": 7,
    "none": 7,
    "": 7,
}

BLAS_ALGO_MAP: dict[str, int] = {
    "auto": 0,
    "skinny": 1,
    "skinny_splitk": 1,
    "64x64": 2,
    "sgemm_64x64": 2,
    "128x64": 3,
    "sgemm_128x64": 3,
    "hgemm_128x64": 4,
    "tc_128x64": 4,
}

BLAS_ALGO_NAMES: dict[int, str] = {
    0: "auto",
    1: "skinny_splitk",
    2: "sgemm_64x64",
    3: "sgemm_128x64",
    4: "hgemm_tc_128x64",
}

CBLAS_FLAG_TRANS_A = 1 << 3
CBLAS_FLAG_TRANS_B = 1 << 4
CBLAS_FLAG_USE_BF16 = 1 << 5
CBLAS_FLAG_ALLOW_TF32 = 1 << 6
CBLAS_FLAG_ACCUM_RES = 1 << 7


def _is_torch_gpu_tensor(x: Any) -> bool:
    return (
        x is not None
        and type(x).__module__.startswith("torch")
        and hasattr(x, "data_ptr")
        and hasattr(x, "is_cuda")
        and bool(x.is_cuda)
    )


def _as_contig_np(arr: Any, dtype: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=dtype)
    if not a.flags["C_CONTIGUOUS"]:
        a = np.ascontiguousarray(a)
    return a


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE-754 RNE FP32 -> BF16 (`uint16`) converter."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rb = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    rounded = ((u + rb) >> np.uint32(16)).astype(np.uint16)
    nan_val = (((u >> np.uint32(16)) | np.uint32(0x0040)) & np.uint32(0xFFFF)).astype(np.uint16)
    return np.where(is_nan, nan_val, rounded)


def bf16_u16_to_f32(h: np.ndarray) -> np.ndarray:
    """Exact BF16 (`uint16`) -> FP32 converter."""
    u = np.asarray(h, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u.view(np.float32)


def f32_to_f16_u16(x: np.ndarray) -> np.ndarray:
    """FP32 -> IEEE-754 FP16 (`uint16`) bit pattern."""
    clamped = np.clip(np.asarray(x, dtype=np.float32), -65504.0, 65504.0)
    return np.ascontiguousarray(clamped.astype(np.float16)).view(np.uint16)


def f16_u16_to_f32(h: np.ndarray) -> np.ndarray:
    """FP16 (`uint16` or `float16`) -> FP32 converter."""
    arr = np.asarray(h)
    if arr.dtype == np.uint16:
        return arr.view(np.float16).astype(np.float32)
    return arr.astype(np.float32)


def _apply_act_f64(x: np.ndarray, act: str) -> np.ndarray:
    mode = BLAS_ACT_MAP[act.lower()]
    if mode == 7:
        return x
    if mode == 0:
        c = np.sqrt(2.0 / np.pi)
        return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))
    if mode == 1:
        return x / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))
    if mode == 2:
        return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))
    if mode == 3:
        return np.maximum(x, 0.0)
    return np.where(x > 0.0, x, np.exp(np.minimum(x, 0.0)) - 1.0)


def ref_gemm_f64(
    a: np.ndarray,
    b: np.ndarray,
    *,
    bias: np.ndarray | None = None,
    residual: np.ndarray | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    act: str = "linear",
    trans_a: bool = False,
    trans_b: bool = False,
) -> np.ndarray:
    """FP64 ground-truth GEMM + fused epilogue reference for numerical parity verification."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if trans_a:
        aa = aa.T
    if trans_b:
        bb = bb.T
    y = float(alpha) * (aa @ bb)
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float64)[None, :]
    if beta != 0.0 and residual is not None:
        y = y + float(beta) * np.asarray(residual, dtype=np.float64)
    return _apply_act_f64(y, act)


def ref_swiglu_f64(
    x: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    b_gate: np.ndarray | None = None,
    b_up: np.ndarray | None = None,
    *,
    trans_b: bool = True,
) -> np.ndarray:
    """FP64 ground-truth dual-projection SwiGLU reference."""
    xx = np.asarray(x, dtype=np.float64)
    wg = np.asarray(w_gate, dtype=np.float64)
    wu = np.asarray(w_up, dtype=np.float64)
    if trans_b:
        wg = wg.T
        wu = wu.T
    g = xx @ wg
    u = xx @ wu
    if b_gate is not None:
        g = g + np.asarray(b_gate, dtype=np.float64)[None, :]
    if b_up is not None:
        u = u + np.asarray(b_up, dtype=np.float64)[None, :]
    return _apply_act_f64(g, "silu") * u


def ref_mlp2_f64(
    x: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray | None,
    w2: np.ndarray,
    b2: np.ndarray | None,
    *,
    residual: np.ndarray | None = None,
    beta: float = 0.0,
    act: str = "silu",
    act2: str = "linear",
) -> np.ndarray:
    """FP64 ground-truth 2-layer MLP reference."""
    h = ref_gemm_f64(x, w1, bias=b1, act=act, trans_b=True)
    return ref_gemm_f64(h, w2, bias=b2, residual=residual, beta=beta, act=act2, trans_b=True)


def pack_blas_flags(
    *,
    act: str = "linear",
    trans_a: bool = False,
    trans_b: bool = False,
    use_bf16: bool = False,
    allow_tf32: bool = False,
    accum_residual: bool = False,
    group_m: int = 8,
    act2: str | None = None,
) -> int:
    """Encode ChronoBLAS unified 32-bit kernel flags."""
    f = BLAS_ACT_MAP[act.lower()] & 0x7
    if trans_a:
        f |= CBLAS_FLAG_TRANS_A
    if trans_b:
        f |= CBLAS_FLAG_TRANS_B
    if use_bf16:
        f |= CBLAS_FLAG_USE_BF16
    if allow_tf32:
        f |= CBLAS_FLAG_ALLOW_TF32
    if accum_residual:
        f |= CBLAS_FLAG_ACCUM_RES
    gm = max(1, min(15, int(group_m)))
    f |= (gm & 0xF) << 8
    if act2 is not None and act2.lower() not in ("linear", "none", ""):
        f |= ((BLAS_ACT_MAP[act2.lower()] & 0x7) << 12) | (1 << 15)
    return f


def _dtype_to_tc_u16_np(arr: Any, use_bf16: bool) -> np.ndarray:
    a = np.asarray(arr)
    if use_bf16:
        if a.dtype == np.uint16:
            return np.ascontiguousarray(a)
        return f32_to_bf16_u16(a.astype(np.float32))
    if a.dtype == np.float16:
        return np.ascontiguousarray(a).view(np.uint16)
    if a.dtype == np.uint16:
        return np.ascontiguousarray(a)
    return f32_to_f16_u16(a.astype(np.float32))


def _torch_is_bf16(t: Any) -> bool:
    return "bfloat16" in str(getattr(t, "dtype", ""))


def _torch_is_fp16(t: Any) -> bool:
    dt = str(getattr(t, "dtype", ""))
    return dt.endswith("float16") and "bfloat16" not in dt


def _configure_cblas_lib(lib: ctypes.CDLL) -> None:
    lib.cblas_create.argtypes = [c_char_p, c_int, c_char_p]
    lib.cblas_create.restype = c_void_p
    lib.cblas_destroy.argtypes = [c_void_p]
    lib.cblas_destroy.restype = None
    lib.cblas_set_stream.argtypes = [c_void_p, c_uint64]
    lib.cblas_set_stream.restype = c_int
    lib.cblas_reset_stream.argtypes = [c_void_p]
    lib.cblas_reset_stream.restype = c_int
    lib.cblas_get_stream.argtypes = [c_void_p]
    lib.cblas_get_stream.restype = c_uint64
    lib.cblas_sync.argtypes = [c_void_p]
    lib.cblas_sync.restype = c_int
    lib.cblas_last_kernel_ms.argtypes = [c_void_p]
    lib.cblas_last_kernel_ms.restype = c_float
    lib.cblas_get_backend_info.argtypes = [c_void_p, c_char_p, c_int]
    lib.cblas_get_backend_info.restype = c_int
    lib.cblas_get_device_profile.argtypes = [c_void_p, ctypes.POINTER(GpuDeviceProfileC)]
    lib.cblas_get_device_profile.restype = c_int
    lib.cblas_reserve_scratch.argtypes = [c_void_p, c_uint64]
    lib.cblas_reserve_scratch.restype = c_int
    lib.cblas_cache_clear.argtypes = [c_void_p]
    lib.cblas_cache_clear.restype = None
    lib.cblas_cache_set.argtypes = [
        c_void_p,
        c_uint32, c_uint32, c_uint32, c_uint32, c_uint32,
        c_uint32, c_uint32, c_uint32,
    ]
    lib.cblas_cache_set.restype = c_int

    lib.cblas_arena_init.argtypes = [c_void_p, c_uint64]
    lib.cblas_arena_init.restype = c_int
    lib.cblas_arena_reset.argtypes = [c_void_p]
    lib.cblas_arena_reset.restype = c_int
    lib.cblas_arena_alloc.argtypes = [c_void_p, c_uint64]
    lib.cblas_arena_alloc.restype = c_uint64
    lib.cblas_arena_base.argtypes = [c_void_p]
    lib.cblas_arena_base.restype = c_uint64
    lib.cblas_arena_used.argtypes = [c_void_p]
    lib.cblas_arena_used.restype = c_uint64
    lib.cblas_arena_capacity.argtypes = [c_void_p]
    lib.cblas_arena_capacity.restype = c_uint64
    lib.cblas_memset_zero.argtypes = [c_void_p, c_uint64, c_uint64, c_int]
    lib.cblas_memset_zero.restype = c_int
    lib.cblas_memcpy_h2d_pinned.argtypes = [c_void_p, c_uint64, c_void_p, c_uint64, c_int, c_int]
    lib.cblas_memcpy_h2d_pinned.restype = c_int
    lib.cblas_memcpy_d2h_pinned.argtypes = [c_void_p, c_void_p, c_uint64, c_uint64, c_int]
    lib.cblas_memcpy_d2h_pinned.restype = c_int

    lib.cblas_gemm_f32.argtypes = [
        c_void_p,
        c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
        c_uint32, c_uint32, c_uint32,
        c_float, c_float, c_uint32,
        c_uint32, c_uint32, c_int,
    ]
    lib.cblas_gemm_f32.restype = c_int

    lib.cblas_gemm_tc_u16.argtypes = [
        c_void_p,
        c_uint64, c_uint64, c_uint64,
        c_uint64, c_uint64, c_uint64,
        c_uint64, c_uint64,
        c_uint32, c_uint32, c_uint32,
        c_float, c_float, c_uint32,
        c_uint32, c_uint32, c_int,
    ]
    lib.cblas_gemm_tc_u16.restype = c_int

    lib.cblas_fused_swiglu_f32.argtypes = [
        c_void_p,
        c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
        c_uint32, c_uint32, c_uint32, c_uint32, c_int,
    ]
    lib.cblas_fused_swiglu_f32.restype = c_int

    lib.cblas_fused_swiglu_tc_u16.argtypes = [
        c_void_p,
        c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
        c_uint32, c_uint32, c_uint32, c_uint32, c_int,
    ]
    lib.cblas_fused_swiglu_tc_u16.restype = c_int

    lib.cblas_persistent_mlp2_f32.argtypes = [
        c_void_p,
        c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64, c_uint64,
        c_uint32, c_uint32, c_uint32, c_uint32,
        c_float, c_uint32, c_int,
    ]
    lib.cblas_persistent_mlp2_f32.restype = c_int

    lib.cblas_autotune_shape.argtypes = [
        c_void_p,
        c_uint64, c_uint64, c_uint64,
        c_uint32, c_uint32, c_uint32,
        c_uint32, c_uint32,
        c_int, c_int,
        ctypes.POINTER(c_uint32), ctypes.POINTER(c_uint32),
        ctypes.POINTER(c_uint32), ctypes.POINTER(c_float),
    ]
    lib.cblas_autotune_shape.restype = c_int


class ChronoBLAS:
    """High-throughput zero-spill multi-vendor GPU BLAS & fused-GEMM runtime."""

    def __init__(
        self,
        backend: str = "auto",
        device_id: int = -1,
        module_path: str | Path | None = None,
        arena_bytes: int = 16 * 1024 * 1024,
        arena_mb: float | None = None,
        mode: str = "chrono_only",
        cache_path: Path | None = None,
    ) -> None:
        if arena_mb is not None:
            arena_bytes = max(0, int(round(float(arena_mb) * 1024.0 * 1024.0)))
        self.mode = str(mode)
        lib_p = shared_lib_path("chrono_engine_host")
        if not lib_p.exists():
            raise FileNotFoundError(
                f"Native host library not found: {lib_p}. Build ChronoEngine native runtime first."
            )
        mod_p, eff_backend, _ = resolve_gpu_module(
            kind="blas", backend=backend, module_path=module_path, device_id=device_id
        )
        self.lib = ctypes.CDLL(str(lib_p))
        _configure_cblas_lib(self.lib)
        self.module_path = mod_p
        self.cache_path = cache_path or gemm_autotune_cache_path()
        self.handle = self.lib.cblas_create(
            eff_backend.encode("utf-8"),
            int(device_id),
            str(mod_p).encode("utf-8"),
        )
        if not self.handle:
            raise RuntimeError(
                f"cblas_create failed (backend={eff_backend}, device_id={device_id}, module={mod_p})"
            )

        prof_c = GpuDeviceProfileC()
        self._profile: GpuProfile | None = None
        if self.lib.cblas_get_device_profile(self.handle, ctypes.byref(prof_c)) == 0:
            self._profile = GpuProfile.from_ctype(prof_c)

        info_buf = ctypes.create_string_buffer(256)
        self.lib.cblas_get_backend_info(self.handle, info_buf, 256)
        self._backend_info_str = info_buf.value.decode("utf-8", errors="replace")
        parts = self._backend_info_str.split("|")
        self.backend_name = parts[0] if len(parts) > 0 else eff_backend
        self.device_name = parts[1] if len(parts) > 1 else "GPU"
        self.arch_name = parts[2] if len(parts) > 2 else (self._profile.arch_name if self._profile else "unknown")

        self._arena_bytes = 0
        if arena_bytes > 0:
            self.init_arena(arena_bytes)

        self._hydrate_cache_from_disk()

    def _hydrate_cache_from_disk(self) -> None:
        """Warm the lock-free C++ 1024-entry dispatch cache from `~/.cache/chrono/gemm_autotune.json`."""
        data = load_gemm_autotune_cache(self.cache_path)
        prefix = f"{self.arch_name.lower()}|"
        for key, entry in data.items():
            if not key.startswith(prefix) or not isinstance(entry, dict):
                continue
            if "cblas_kernel_id" not in entry:
                continue
            dims_part = key[len(prefix):].split("|")[0]
            parts = dims_part.split("x")
            if len(parts) != 3:
                continue
            try:
                m, n, k = int(parts[0]), int(parts[1]), int(parts[2])
                dtype_tag = int(entry.get("cblas_dtype_tag", 0))
                flags = int(entry.get("cblas_flags", 0))
                kid = int(entry["cblas_kernel_id"])
                sk = int(entry.get("cblas_split_k", 1))
                gm = int(entry.get("cblas_group_m", 8))
            except (TypeError, ValueError):
                continue
            self.lib.cblas_cache_set(self.handle, m, n, k, dtype_tag, flags, kid, sk, gm)

    def __enter__(self) -> "ChronoBLAS":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.cblas_destroy(self.handle)
            self.handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def profile(self) -> GpuProfile | None:
        return self._profile

    def backend_info(self) -> str:
        return self._backend_info_str

    @property
    def last_kernel_ms(self) -> float:
        return float(self.lib.cblas_last_kernel_ms(self.handle))

    # --- Stream & Scratch Control ---

    def set_stream(self, ext_stream: int) -> None:
        if self.lib.cblas_set_stream(self.handle, int(ext_stream)) != 0:
            raise RuntimeError("cblas_set_stream failed")

    def reset_stream(self) -> None:
        if self.lib.cblas_reset_stream(self.handle) != 0:
            raise RuntimeError("cblas_reset_stream failed")

    def get_stream(self) -> int:
        return int(self.lib.cblas_get_stream(self.handle))

    def sync(self) -> None:
        if self.lib.cblas_sync(self.handle) != 0:
            raise RuntimeError("cblas_sync failed")

    def reserve_scratch(self, nbytes: int) -> None:
        if self.lib.cblas_reserve_scratch(self.handle, int(nbytes)) != 0:
            raise RuntimeError(f"cblas_reserve_scratch({nbytes}) failed")

    def clear_cache(self) -> None:
        self.lib.cblas_cache_clear(self.handle)

    # --- Contiguous Flat VRAM Arena & Pinned DMA ---

    def init_arena(self, nbytes: int) -> None:
        if self.lib.cblas_arena_init(self.handle, int(nbytes)) != 0:
            raise RuntimeError(f"Failed to allocate {nbytes} bytes in ChronoBLAS arena")
        self._arena_bytes = int(self.lib.cblas_arena_capacity(self.handle))

    def reset_arena(self) -> None:
        self.lib.cblas_arena_reset(self.handle)

    def _ensure_arena(self, min_bytes: int) -> None:
        if self._arena_bytes < min_bytes:
            self.init_arena(max(min_bytes + 4 * 1024 * 1024, int(self._arena_bytes * 2)))

    def alloc_slice(self, shape: tuple[int, ...], dtype: Any = np.float32) -> ChronoArenaSlice:
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dt.itemsize
        ptr = int(self.lib.cblas_arena_alloc(self.handle, max(nbytes, 16)))
        if ptr == 0:
            raise MemoryError(
                f"ChronoBLAS arena exhausted (need {nbytes} B, used={self.lib.cblas_arena_used(self.handle)} / "
                f"cap={self.lib.cblas_arena_capacity(self.handle)})"
            )
        return ChronoArenaSlice(ptr=ptr, nbytes=nbytes, shape=tuple(int(s) for s in shape), dtype=dt)

    def memset_zero(self, dst: ChronoArenaSlice | int, nbytes: int | None = None, sync: bool = False) -> None:
        ptr = dst.ptr if isinstance(dst, ChronoArenaSlice) else int(dst)
        nb = dst.nbytes if (nbytes is None and isinstance(dst, ChronoArenaSlice)) else int(nbytes or 0)
        if nb <= 0:
            return
        if self.lib.cblas_memset_zero(self.handle, ptr, nb, int(bool(sync))) != 0:
            raise RuntimeError("cblas_memset_zero failed")

    def upload_pinned(self, arr: np.ndarray, dst: ChronoArenaSlice | int, slot: int = 0, sync: bool = False) -> None:
        a = np.ascontiguousarray(arr)
        ptr = dst.ptr if isinstance(dst, ChronoArenaSlice) else int(dst)
        if self.lib.cblas_memcpy_h2d_pinned(
            self.handle, ptr, a.ctypes.data, int(a.nbytes), int(slot), int(bool(sync))
        ) != 0:
            raise RuntimeError("cblas_memcpy_h2d_pinned failed")

    def download_pinned(self, src: ChronoArenaSlice, slot: int = 0) -> np.ndarray:
        out = np.empty(src.shape, dtype=src.dtype)
        if self.lib.cblas_memcpy_d2h_pinned(
            self.handle, out.ctypes.data, src.ptr, int(src.nbytes), int(slot)
        ) != 0:
            raise RuntimeError("cblas_memcpy_d2h_pinned failed")
        return out

    def _stage_np(self, arr: Any, dtype: Any, slot: int = 0) -> tuple[int, np.ndarray | None]:
        if arr is None:
            return 0, None
        a = _as_contig_np(arr, dtype)
        sl = self.alloc_slice(a.shape, a.dtype)
        self.upload_pinned(a, sl, slot=slot, sync=False)
        return sl.ptr, a

    def _stage_tc_np(self, arr: Any, use_bf16: bool, slot: int = 0) -> tuple[int, np.ndarray | None]:
        if arr is None:
            return 0, None
        u16 = _dtype_to_tc_u16_np(arr, use_bf16)
        sl = self.alloc_slice(u16.shape, np.uint16)
        self.upload_pinned(u16, sl, slot=slot, sync=False)
        return sl.ptr, u16

    # --- 1. FP32 / TF32 GEMM (Auto-Selects Skinny Split-K vs 64x64 vs 128x64) ---

    def gemm_f32(
        self,
        a: Any,
        b: Any,
        *,
        bias: Any = None,
        residual: Any = None,
        out: Any = None,
        alpha: float = 1.0,
        beta: float = 0.0,
        act: str = "linear",
        trans_a: bool = False,
        trans_b: bool = False,
        allow_tf32: bool = False,
        accum_residual: bool = False,
        group_m: int = 8,
        algo: str | int = "auto",
        split_k: int = 0,
        sync: bool = True,
    ) -> Any:
        algo_id = BLAS_ALGO_MAP[algo.lower()] if isinstance(algo, str) else int(algo)
        flags = pack_blas_flags(
            act=act,
            trans_a=trans_a,
            trans_b=trans_b,
            allow_tf32=allow_tf32,
            accum_residual=accum_residual,
            group_m=group_m,
        )

        # Path 1: Zero-copy ChronoArenaSlice
        if isinstance(a, ChronoArenaSlice) and isinstance(b, ChronoArenaSlice):
            if len(a.shape) != 2 or len(b.shape) != 2:
                raise ValueError(f"Expected 2D slices, got {a.shape} and {b.shape}")
            M = a.shape[1] if trans_a else a.shape[0]
            K = a.shape[0] if trans_a else a.shape[1]
            Kb = b.shape[1] if trans_b else b.shape[0]
            N = b.shape[0] if trans_b else b.shape[1]
            if K != Kb:
                raise ValueError(f"Inner dim mismatch: K_a={K} vs K_b={Kb}")
            out_sl = out if isinstance(out, ChronoArenaSlice) else self.alloc_slice((M, N), np.float32)
            p_bias = bias.ptr if isinstance(bias, ChronoArenaSlice) else (int(bias) if bias else 0)
            p_res = residual.ptr if isinstance(residual, ChronoArenaSlice) else (int(residual) if residual else 0)
            rc = self.lib.cblas_gemm_f32(
                self.handle, a.ptr, b.ptr, p_bias, p_res, out_sl.ptr,
                M, N, K, float(alpha), float(beta), flags, algo_id, int(split_k), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cblas_gemm_f32 failed")
            return out_sl

        # Path 2: Zero-copy PyTorch GPU tensor (.data_ptr())
        if _is_torch_gpu_tensor(a):
            import torch
            ac = a.contiguous()
            bc = b.contiguous()
            M = int(ac.shape[1] if trans_a else ac.shape[0])
            K = int(ac.shape[0] if trans_a else ac.shape[1])
            N = int(bc.shape[0] if trans_b else bc.shape[1])
            bias_c = bias.contiguous() if bias is not None else None
            res_c = residual.contiguous() if residual is not None else None
            yc = out.contiguous() if out is not None else torch.empty((M, N), device=ac.device, dtype=torch.float32)
            rc = self.lib.cblas_gemm_f32(
                self.handle,
                int(ac.data_ptr()),
                int(bc.data_ptr()),
                int(bias_c.data_ptr()) if bias_c is not None else 0,
                int(res_c.data_ptr()) if res_c is not None else 0,
                int(yc.data_ptr()),
                M, N, K, float(alpha), float(beta), flags, algo_id, int(split_k), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cblas_gemm_f32 failed")
            return yc

        # Path 3: NumPy host arrays staged via pinned DMA pool
        aa = _as_contig_np(a, np.float32)
        bb = _as_contig_np(b, np.float32)
        M = int(aa.shape[1] if trans_a else aa.shape[0])
        K = int(aa.shape[0] if trans_a else aa.shape[1])
        Kb = int(bb.shape[1] if trans_b else bb.shape[0])
        N = int(bb.shape[0] if trans_b else bb.shape[1])
        if K != Kb:
            raise ValueError(f"Inner dim mismatch: K_a={K} vs K_b={Kb}")
        need = aa.nbytes + bb.nbytes + M * N * 8 + N * 4 + 4096
        if residual is not None or accum_residual:
            need += M * N * 4
        self._ensure_arena(need)
        self.reset_arena()
        pa, _ = self._stage_np(aa, np.float32, slot=0)
        pb, _ = self._stage_np(bb, np.float32, slot=1)
        pbias, _ = self._stage_np(bias, np.float32, slot=0)
        pres, _ = self._stage_np(residual, np.float32, slot=1)
        if accum_residual and out is not None:
            out_arr = _as_contig_np(out, np.float32)
            sy = self.alloc_slice((M, N), np.float32)
            self.upload_pinned(out_arr, sy, slot=0, sync=False)
        else:
            sy = self.alloc_slice((M, N), np.float32)
        rc = self.lib.cblas_gemm_f32(
            self.handle, pa, pb, pbias, pres, sy.ptr,
            M, N, K, float(alpha), float(beta), flags, algo_id, int(split_k), 1,
        )
        if rc != 0:
            raise RuntimeError("cblas_gemm_f32 failed")
        return self.download_pinned(sy, slot=0)

    # --- 2. FP16 / BF16 Tensor-Core / WMMA / v_dot2c GEMM ---

    def gemm_tc(
        self,
        a: Any,
        b: Any,
        *,
        bias: Any = None,
        residual: Any = None,
        out: Any = None,
        dtype: str = "fp16",
        out_dtype: str = "f32",
        alpha: float = 1.0,
        beta: float = 0.0,
        act: str = "linear",
        trans_a: bool = False,
        trans_b: bool = False,
        accum_residual: bool = False,
        group_m: int = 8,
        algo: str | int = "auto",
        split_k: int = 0,
        sync: bool = True,
    ) -> Any:
        use_bf16 = dtype.lower() in ("bf16", "bfloat16")
        want_tc_out = out_dtype.lower() in ("fp16", "f16", "float16", "bf16", "bfloat16", "tc", "u16")
        algo_id = BLAS_ALGO_MAP[algo.lower()] if isinstance(algo, str) else int(algo)
        flags = pack_blas_flags(
            act=act,
            trans_a=trans_a,
            trans_b=trans_b,
            use_bf16=use_bf16,
            accum_residual=accum_residual,
            group_m=group_m,
        )

        # Path 1: Zero-copy ChronoArenaSlice
        if isinstance(a, ChronoArenaSlice) and isinstance(b, ChronoArenaSlice):
            M = a.shape[1] if trans_a else a.shape[0]
            K = a.shape[0] if trans_a else a.shape[1]
            N = b.shape[0] if trans_b else b.shape[1]
            a_is_f32 = (a.dtype == np.float32)
            pa_tc = 0 if a_is_f32 else a.ptr
            pa_f32 = a.ptr if a_is_f32 else 0
            out_dt = np.uint16 if want_tc_out else np.float32
            out_sl = out if isinstance(out, ChronoArenaSlice) else self.alloc_slice((M, N), out_dt)
            p_bias = bias.ptr if isinstance(bias, ChronoArenaSlice) else (int(bias) if bias else 0)
            p_res_f32 = 0
            p_res_tc = 0
            if isinstance(residual, ChronoArenaSlice):
                if residual.dtype == np.float32:
                    p_res_f32 = residual.ptr
                else:
                    p_res_tc = residual.ptr
            p_out_f32 = out_sl.ptr if not want_tc_out else 0
            p_out_tc = out_sl.ptr if want_tc_out else 0
            rc = self.lib.cblas_gemm_tc_u16(
                self.handle, pa_tc, pa_f32, b.ptr, p_bias, p_res_f32, p_res_tc, p_out_f32, p_out_tc,
                M, N, K, float(alpha), float(beta), flags, algo_id, int(split_k), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cblas_gemm_tc_u16 failed")
            return out_sl

        # Path 2: Zero-copy PyTorch GPU tensor (.data_ptr())
        if _is_torch_gpu_tensor(a):
            import torch
            ac = a.contiguous()
            bc = b.contiguous()
            if _torch_is_bf16(bc):
                use_bf16 = True
                flags |= CBLAS_FLAG_USE_BF16
            M = int(ac.shape[1] if trans_a else ac.shape[0])
            K = int(ac.shape[0] if trans_a else ac.shape[1])
            N = int(bc.shape[0] if trans_b else bc.shape[1])
            a_is_f32 = (ac.dtype == torch.float32)
            bias_c = bias.contiguous() if bias is not None else None
            res_c = residual.contiguous() if residual is not None else None
            p_res_f32 = int(res_c.data_ptr()) if (res_c is not None and res_c.dtype == torch.float32) else 0
            p_res_tc = int(res_c.data_ptr()) if (res_c is not None and res_c.dtype != torch.float32) else 0
            if out is not None:
                yc = out.contiguous()
                want_tc_out = (yc.dtype != torch.float32)
            else:
                tgt_dt = (torch.bfloat16 if use_bf16 else torch.float16) if want_tc_out else torch.float32
                yc = torch.empty((M, N), device=ac.device, dtype=tgt_dt)
            rc = self.lib.cblas_gemm_tc_u16(
                self.handle,
                0 if a_is_f32 else int(ac.data_ptr()),
                int(ac.data_ptr()) if a_is_f32 else 0,
                int(bc.data_ptr()),
                int(bias_c.data_ptr()) if bias_c is not None else 0,
                p_res_f32,
                p_res_tc,
                int(yc.data_ptr()) if not want_tc_out else 0,
                int(yc.data_ptr()) if want_tc_out else 0,
                M, N, K, float(alpha), float(beta), flags, algo_id, int(split_k), int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cblas_gemm_tc_u16 failed")
            return yc

        # Path 3: NumPy arrays staged via pinned pool
        au16 = _dtype_to_tc_u16_np(a, use_bf16)
        bu16 = _dtype_to_tc_u16_np(b, use_bf16)
        M = int(au16.shape[1] if trans_a else au16.shape[0])
        K = int(au16.shape[0] if trans_a else au16.shape[1])
        Kb = int(bu16.shape[1] if trans_b else bu16.shape[0])
        N = int(bu16.shape[0] if trans_b else bu16.shape[1])
        if K != Kb:
            raise ValueError(f"Inner dim mismatch: K_a={K} vs K_b={Kb}")
        need = au16.nbytes + bu16.nbytes + M * N * 8 + N * 4 + 4096
        if residual is not None or accum_residual:
            need += M * N * 4
        self._ensure_arena(need)
        self.reset_arena()
        pa, _ = self._stage_tc_np(au16, use_bf16, slot=0)
        pb, _ = self._stage_tc_np(bu16, use_bf16, slot=1)
        pbias, _ = self._stage_np(bias, np.float32, slot=0)
        res_np = None
        if residual is not None:
            res_np = np.asarray(residual)
            if res_np.dtype == np.uint16:
                # uint16 residuals are FP16/BF16 bit patterns: decode them, never integer-cast!
                res_np = bf16_u16_to_f32(res_np) if use_bf16 else f16_u16_to_f32(res_np)
        pres_f32, _ = self._stage_np(res_np, np.float32, slot=1)
        sy = self.alloc_slice((M, N), np.uint16 if want_tc_out else np.float32)
        if accum_residual and out is not None:
            # In-place `Y = act(alpha*A@B + bias + beta*Y)`: seed the output slice with the caller's `out`.
            out_arr = _dtype_to_tc_u16_np(out, use_bf16) if want_tc_out else _as_contig_np(out, np.float32)
            self.upload_pinned(np.ascontiguousarray(out_arr).reshape(M, N), sy, slot=0, sync=False)
        rc = self.lib.cblas_gemm_tc_u16(
            self.handle, pa, 0, pb, pbias, pres_f32, 0,
            sy.ptr if not want_tc_out else 0,
            sy.ptr if want_tc_out else 0,
            M, N, K, float(alpha), float(beta), flags, algo_id, int(split_k), 1,
        )
        if rc != 0:
            raise RuntimeError("cblas_gemm_tc_u16 failed")
        raw = self.download_pinned(sy, slot=0)
        if want_tc_out and not use_bf16:
            return raw.view(np.float16)
        return raw

    # --- Unified Convenience Wrappers (`gemm`, `linear`) ---

    def gemm(
        self,
        a: Any,
        b: Any,
        *,
        dtype: str = "auto",
        **kwargs: Any,
    ) -> Any:
        dt = dtype.lower()
        if dt == "auto":
            if isinstance(a, ChronoArenaSlice):
                dt = "fp32" if a.dtype == np.float32 else "fp16"
            elif _is_torch_gpu_tensor(a):
                if _torch_is_bf16(a):
                    dt = "bf16"
                elif _torch_is_fp16(a):
                    dt = "fp16"
                else:
                    dt = "fp32"
            else:
                arr = np.asarray(a)
                dt = "fp16" if arr.dtype == np.float16 else "fp32"
        if dt in ("fp32", "f32", "float32", "tf32"):
            if dt == "tf32":
                kwargs.setdefault("allow_tf32", True)
            kwargs.pop("out_dtype", None)
            return self.gemm_f32(a, b, **kwargs)
        return self.gemm_tc(a, b, dtype=dt, **kwargs)

    def linear(
        self,
        x: Any,
        weight: Any,
        bias: Any = None,
        *,
        residual: Any = None,
        beta: float = 0.0,
        act: str = "linear",
        dtype: str = "auto",
        **kwargs: Any,
    ) -> Any:
        """PyTorch-style `act(alpha * x @ weight^T + bias + beta * residual)`."""
        return self.gemm(
            x, weight, bias=bias, residual=residual, beta=beta, act=act,
            trans_a=False, trans_b=True, dtype=dtype, **kwargs,
        )

    # --- 3. Fused Single-X-Load Dual-Projection SwiGLU ---

    def fused_swiglu_f32(
        self,
        x: Any,
        w_gate: Any,
        w_up: Any,
        b_gate: Any = None,
        b_up: Any = None,
        *,
        out: Any = None,
        trans_b: bool = True,
        group_m: int = 8,
        sync: bool = True,
    ) -> Any:
        flags = pack_blas_flags(act="silu", trans_b=trans_b, group_m=group_m)

        if isinstance(x, ChronoArenaSlice) and isinstance(w_gate, ChronoArenaSlice) and isinstance(w_up, ChronoArenaSlice):
            M, K = x.shape
            N = w_gate.shape[0] if trans_b else w_gate.shape[1]
            out_sl = out if isinstance(out, ChronoArenaSlice) else self.alloc_slice((M, N), np.float32)
            p_bg = b_gate.ptr if isinstance(b_gate, ChronoArenaSlice) else (int(b_gate) if b_gate else 0)
            p_bu = b_up.ptr if isinstance(b_up, ChronoArenaSlice) else (int(b_up) if b_up else 0)
            rc = self.lib.cblas_fused_swiglu_f32(
                self.handle, x.ptr, w_gate.ptr, w_up.ptr, p_bg, p_bu, out_sl.ptr,
                M, N, K, flags, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cblas_fused_swiglu_f32 failed")
            return out_sl

        if _is_torch_gpu_tensor(x):
            import torch
            xc, wgc, wuc = x.contiguous(), w_gate.contiguous(), w_up.contiguous()
            M, K = int(xc.shape[0]), int(xc.shape[1])
            N = int(wgc.shape[0] if trans_b else wgc.shape[1])
            bgc = b_gate.contiguous() if b_gate is not None else None
            buc = b_up.contiguous() if b_up is not None else None
            yc = out.contiguous() if out is not None else torch.empty((M, N), device=xc.device, dtype=torch.float32)
            rc = self.lib.cblas_fused_swiglu_f32(
                self.handle,
                int(xc.data_ptr()), int(wgc.data_ptr()), int(wuc.data_ptr()),
                int(bgc.data_ptr()) if bgc is not None else 0,
                int(buc.data_ptr()) if buc is not None else 0,
                int(yc.data_ptr()), M, N, K, flags, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cblas_fused_swiglu_f32 failed")
            return yc

        xa = _as_contig_np(x, np.float32)
        wga = _as_contig_np(w_gate, np.float32)
        wua = _as_contig_np(w_up, np.float32)
        M, K = int(xa.shape[0]), int(xa.shape[1])
        N = int(wga.shape[0] if trans_b else wga.shape[1])
        need = xa.nbytes + wga.nbytes + wua.nbytes + M * N * 4 + N * 8 + 4096
        self._ensure_arena(need)
        self.reset_arena()
        px, _ = self._stage_np(xa, np.float32, slot=0)
        pwg, _ = self._stage_np(wga, np.float32, slot=1)
        pwu, _ = self._stage_np(wua, np.float32, slot=0)
        pbg, _ = self._stage_np(b_gate, np.float32, slot=1)
        pbu, _ = self._stage_np(b_up, np.float32, slot=0)
        sy = self.alloc_slice((M, N), np.float32)
        rc = self.lib.cblas_fused_swiglu_f32(
            self.handle, px, pwg, pwu, pbg, pbu, sy.ptr, M, N, K, flags, 1,
        )
        if rc != 0:
            raise RuntimeError("cblas_fused_swiglu_f32 failed")
        return self.download_pinned(sy, slot=0)

    def fused_swiglu_tc(
        self,
        x: Any,
        w_gate: Any,
        w_up: Any,
        b_gate: Any = None,
        b_up: Any = None,
        *,
        out: Any = None,
        dtype: str = "fp16",
        out_dtype: str = "f32",
        trans_b: bool = True,
        group_m: int = 8,
        sync: bool = True,
    ) -> Any:
        use_bf16 = dtype.lower() in ("bf16", "bfloat16")
        want_tc_out = out_dtype.lower() in ("fp16", "f16", "float16", "bf16", "bfloat16", "tc", "u16")
        flags = pack_blas_flags(act="silu", trans_b=trans_b, use_bf16=use_bf16, group_m=group_m)

        if isinstance(x, ChronoArenaSlice) and isinstance(w_gate, ChronoArenaSlice) and isinstance(w_up, ChronoArenaSlice):
            M, K = x.shape
            N = w_gate.shape[0] if trans_b else w_gate.shape[1]
            out_sl = out if isinstance(out, ChronoArenaSlice) else self.alloc_slice((M, N), np.uint16 if want_tc_out else np.float32)
            p_bg = b_gate.ptr if isinstance(b_gate, ChronoArenaSlice) else (int(b_gate) if b_gate else 0)
            p_bu = b_up.ptr if isinstance(b_up, ChronoArenaSlice) else (int(b_up) if b_up else 0)
            rc = self.lib.cblas_fused_swiglu_tc_u16(
                self.handle, x.ptr, w_gate.ptr, w_up.ptr, p_bg, p_bu,
                out_sl.ptr if not want_tc_out else 0,
                out_sl.ptr if want_tc_out else 0,
                M, N, K, flags, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cblas_fused_swiglu_tc_u16 failed")
            return out_sl

        if _is_torch_gpu_tensor(x):
            import torch
            xc, wgc, wuc = x.contiguous(), w_gate.contiguous(), w_up.contiguous()
            if _torch_is_bf16(xc):
                use_bf16 = True
                flags |= CBLAS_FLAG_USE_BF16
            M, K = int(xc.shape[0]), int(xc.shape[1])
            N = int(wgc.shape[0] if trans_b else wgc.shape[1])
            bgc = b_gate.contiguous() if b_gate is not None else None
            buc = b_up.contiguous() if b_up is not None else None
            if out is not None:
                yc = out.contiguous()
                want_tc_out = (yc.dtype != torch.float32)
            else:
                tgt_dt = (torch.bfloat16 if use_bf16 else torch.float16) if want_tc_out else torch.float32
                yc = torch.empty((M, N), device=xc.device, dtype=tgt_dt)
            rc = self.lib.cblas_fused_swiglu_tc_u16(
                self.handle,
                int(xc.data_ptr()), int(wgc.data_ptr()), int(wuc.data_ptr()),
                int(bgc.data_ptr()) if bgc is not None else 0,
                int(buc.data_ptr()) if buc is not None else 0,
                int(yc.data_ptr()) if not want_tc_out else 0,
                int(yc.data_ptr()) if want_tc_out else 0,
                M, N, K, flags, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cblas_fused_swiglu_tc_u16 failed")
            return yc

        xu16 = _dtype_to_tc_u16_np(x, use_bf16)
        wgu16 = _dtype_to_tc_u16_np(w_gate, use_bf16)
        wuu16 = _dtype_to_tc_u16_np(w_up, use_bf16)
        M, K = int(xu16.shape[0]), int(xu16.shape[1])
        N = int(wgu16.shape[0] if trans_b else wgu16.shape[1])
        need = xu16.nbytes + wgu16.nbytes + wuu16.nbytes + M * N * 4 + N * 8 + 4096
        self._ensure_arena(need)
        self.reset_arena()
        px, _ = self._stage_tc_np(xu16, use_bf16, slot=0)
        pwg, _ = self._stage_tc_np(wgu16, use_bf16, slot=1)
        pwu, _ = self._stage_tc_np(wuu16, use_bf16, slot=0)
        pbg, _ = self._stage_np(b_gate, np.float32, slot=1)
        pbu, _ = self._stage_np(b_up, np.float32, slot=0)
        sy = self.alloc_slice((M, N), np.uint16 if want_tc_out else np.float32)
        rc = self.lib.cblas_fused_swiglu_tc_u16(
            self.handle, px, pwg, pwu, pbg, pbu,
            sy.ptr if not want_tc_out else 0,
            sy.ptr if want_tc_out else 0,
            M, N, K, flags, 1,
        )
        if rc != 0:
            raise RuntimeError("cblas_fused_swiglu_tc_u16 failed")
        raw = self.download_pinned(sy, slot=0)
        if want_tc_out and not use_bf16:
            return raw.view(np.float16)
        return raw

    def fused_swiglu(
        self,
        x: Any,
        w_gate: Any,
        w_up: Any,
        b_gate: Any = None,
        b_up: Any = None,
        *,
        dtype: str = "auto",
        **kwargs: Any,
    ) -> Any:
        dt = dtype.lower()
        if dt == "auto":
            if isinstance(x, ChronoArenaSlice):
                dt = "fp32" if x.dtype == np.float32 else "fp16"
            elif _is_torch_gpu_tensor(x):
                dt = "bf16" if _torch_is_bf16(x) else ("fp16" if _torch_is_fp16(x) else "fp32")
            else:
                dt = "fp16" if np.asarray(x).dtype == np.float16 else "fp32"
        if dt in ("fp32", "f32", "float32"):
            kwargs.pop("out_dtype", None)
            return self.fused_swiglu_f32(x, w_gate, w_up, b_gate, b_up, **kwargs)
        return self.fused_swiglu_tc(x, w_gate, w_up, b_gate, b_up, dtype=dt, **kwargs)

    # --- 4. Persistent Zero-HBM 2-Layer Robotics MLP ---

    def persistent_mlp2_f32(
        self,
        x: Any,
        w1: Any,
        b1: Any,
        w2: Any,
        b2: Any,
        *,
        residual: Any = None,
        out: Any = None,
        beta: float = 0.0,
        act: str = "silu",
        act2: str = "linear",
        accum_residual: bool = False,
        sync: bool = True,
    ) -> Any:
        flags = pack_blas_flags(act=act, act2=act2, accum_residual=accum_residual)

        if isinstance(x, ChronoArenaSlice) and isinstance(w1, ChronoArenaSlice) and isinstance(w2, ChronoArenaSlice):
            M, D_in = x.shape
            D_hid = w1.shape[0]
            D_out = w2.shape[0]
            out_sl = out if isinstance(out, ChronoArenaSlice) else self.alloc_slice((M, D_out), np.float32)
            p_b1 = b1.ptr if isinstance(b1, ChronoArenaSlice) else (int(b1) if b1 else 0)
            p_b2 = b2.ptr if isinstance(b2, ChronoArenaSlice) else (int(b2) if b2 else 0)
            p_res = residual.ptr if isinstance(residual, ChronoArenaSlice) else (int(residual) if residual else 0)
            rc = self.lib.cblas_persistent_mlp2_f32(
                self.handle, x.ptr, w1.ptr, p_b1, w2.ptr, p_b2, p_res, out_sl.ptr,
                M, D_in, D_hid, D_out, float(beta), flags, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cblas_persistent_mlp2_f32 failed")
            return out_sl

        if _is_torch_gpu_tensor(x):
            import torch
            xc, w1c, w2c = x.contiguous(), w1.contiguous(), w2.contiguous()
            M, D_in = int(xc.shape[0]), int(xc.shape[1])
            D_hid, D_out = int(w1c.shape[0]), int(w2c.shape[0])
            b1c = b1.contiguous() if b1 is not None else None
            b2c = b2.contiguous() if b2 is not None else None
            rc_t = residual.contiguous() if residual is not None else None
            yc = out.contiguous() if out is not None else torch.empty((M, D_out), device=xc.device, dtype=torch.float32)
            rc = self.lib.cblas_persistent_mlp2_f32(
                self.handle,
                int(xc.data_ptr()), int(w1c.data_ptr()),
                int(b1c.data_ptr()) if b1c is not None else 0,
                int(w2c.data_ptr()),
                int(b2c.data_ptr()) if b2c is not None else 0,
                int(rc_t.data_ptr()) if rc_t is not None else 0,
                int(yc.data_ptr()), M, D_in, D_hid, D_out, float(beta), flags, int(bool(sync)),
            )
            if rc != 0:
                raise RuntimeError("cblas_persistent_mlp2_f32 failed")
            return yc

        xa = _as_contig_np(x, np.float32)
        w1a = _as_contig_np(w1, np.float32)
        w2a = _as_contig_np(w2, np.float32)
        M, D_in = int(xa.shape[0]), int(xa.shape[1])
        D_hid, D_out = int(w1a.shape[0]), int(w2a.shape[0])
        need = xa.nbytes + w1a.nbytes + w2a.nbytes + (D_hid + D_out) * 4 + M * D_out * 8 + 4096
        if residual is not None or accum_residual:
            need += M * D_out * 4
        self._ensure_arena(need)
        self.reset_arena()
        px, _ = self._stage_np(xa, np.float32, slot=0)
        pw1, _ = self._stage_np(w1a, np.float32, slot=1)
        pb1, _ = self._stage_np(b1, np.float32, slot=0)
        pw2, _ = self._stage_np(w2a, np.float32, slot=1)
        pb2, _ = self._stage_np(b2, np.float32, slot=0)
        pres, _ = self._stage_np(residual, np.float32, slot=1)
        sy = self.alloc_slice((M, D_out), np.float32)
        if accum_residual and out is not None:
            # In-place `Y = act2(H@W2^T + b2 + beta*Y)`: seed the output slice with the caller's `out`.
            self.upload_pinned(_as_contig_np(out, np.float32), sy, slot=0, sync=False)
        rc = self.lib.cblas_persistent_mlp2_f32(
            self.handle, px, pw1, pb1, pw2, pb2, pres, sy.ptr,
            M, D_in, D_hid, D_out, float(beta), flags, 1,
        )
        if rc != 0:
            raise RuntimeError("cblas_persistent_mlp2_f32 failed")
        return self.download_pinned(sy, slot=0)

    persistent_mlp2 = persistent_mlp2_f32

    # --- 5. Shape Autotuner + Persistent JSON Cache (~/.cache/chrono/gemm_autotune.json) ---

    def autotune_shape(
        self,
        m: int,
        n: int,
        k: int,
        *,
        dtype: str = "fp32",
        trans_a: bool = False,
        trans_b: bool = False,
        allow_tf32: bool = False,
        warmup: int = 3,
        iters: int = 10,
        save_cache: bool = True,
    ) -> dict[str, Any]:
        """Benchmark candidate ChronoBLAS kernels for `(M, N, K)` and cache the fastest config."""
        dt = dtype.lower()
        dtype_tag = 0 if dt in ("fp32", "f32", "float32", "tf32") else (2 if dt in ("bf16", "bfloat16") else 1)
        flags = pack_blas_flags(
            act="linear",
            trans_a=trans_a,
            trans_b=trans_b,
            use_bf16=(dtype_tag == 2),
            allow_tf32=(allow_tf32 or dt == "tf32"),
        )
        elem_b = 4 if dtype_tag == 0 else 2
        a_shape = (k, m) if trans_a else (m, k)
        b_shape = (n, k) if trans_b else (k, n)
        need = (m * k + k * n) * elem_b + m * n * 4 + 4096
        self._ensure_arena(need)
        self.reset_arena()
        sl_a = self.alloc_slice(a_shape, np.float32 if dtype_tag == 0 else np.uint16)
        sl_b = self.alloc_slice(b_shape, np.float32 if dtype_tag == 0 else np.uint16)
        sl_y = self.alloc_slice((m, n), np.float32)
        self.memset_zero(sl_a)
        self.memset_zero(sl_b)
        self.sync()

        out_kid = c_uint32(0)
        out_sk = c_uint32(1)
        out_gm = c_uint32(8)
        out_ms = c_float(0.0)
        rc = self.lib.cblas_autotune_shape(
            self.handle,
            sl_a.ptr, sl_b.ptr, sl_y.ptr,
            int(m), int(n), int(k),
            int(dtype_tag), int(flags),
            int(warmup), int(iters),
            ctypes.byref(out_kid), ctypes.byref(out_sk), ctypes.byref(out_gm), ctypes.byref(out_ms),
        )
        if rc != 0:
            raise RuntimeError(f"cblas_autotune_shape failed for {(m, n, k, dtype)}")

        best_ms = float(out_ms.value)
        tflops = (2.0 * float(m) * float(n) * float(k)) / (best_ms * 1e9) if best_ms > 0.0 else 0.0
        kid = int(out_kid.value)
        sk = int(out_sk.value)
        gm = int(out_gm.value)

        bm = 8 if kid == 1 else (64 if kid == 2 else 128)
        bn = (8 if trans_b else 32) if kid == 1 else 64
        bk = 128 if (kid == 1 and dtype_tag == 0) else (256 if kid == 1 else (32 if dtype_tag != 0 else 16))
        isa_path = (
            "v_dot2c_f32_f16" if (dtype_tag == 1 and self.arch_name.startswith("gfx10"))
            else ("wmma_f16" if (dtype_tag != 0 and self.arch_name.startswith("gfx11"))
                  else ("mma_sync_tc" if (self.backend_name == "cuda" and (dtype_tag != 0 or allow_tf32))
                        else ("simdgroup_f16" if self.backend_name == "metal" else "fp32")))
        )

        if save_cache:
            cfg = GemmTileConfig(
                bm=bm, bn=bn, bk=bk, lds_pad=4, vec_width=4,
                isa_path=isa_path, tflops_measured=round(tflops, 4),
            )
            save_gemm_autotune_cache(self.arch_name, m, n, k, cfg, path=self.cache_path)

        return {
            "arch": self.arch_name,
            "shape": (int(m), int(n), int(k)),
            "dtype": dt,
            "kernel_id": kid,
            "algo": BLAS_ALGO_NAMES.get(kid, f"algo_{kid}"),
            "split_k": sk,
            "group_m": gm,
            "best_ms": best_ms,
            "tflops": tflops,
            "isa_path": isa_path,
        }
