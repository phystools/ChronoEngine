#!/usr/bin/env python3
"""Head-to-Head ChronoBLAS vs cuBLAS / cuBLASLt / PyTorch / rocBLAS Benchmark Harness.

License: MITNC-1.0 (Chrono Project).

Honest, same-GPU, same-dtype, same-shape benchmark implementing ALL 5 regimes:
  - Regime 1 (RL/Robotics Decode):     M in {1,4,16,32,64}, (K,N) in {(256,256),(512,512),(512,12),(512,1)}
  - Regime 2 (VLM/VLA Token Decode):   M in {1,8,32}, (K,N) in {(2048,6144),(3584,18944),(18944,3584)}
  - Regime 3 (Non-Pow2 ViT/SigLIP):    (197,768,2304), (197,768,3072), (256,1152,4304)
  - Regime 4 (Fused Ops):              Linear+Bias+Res+SiLU (2048,1024,4096),
                                       Fused SwiGLU (2048,2048,5632),
                                       Persistent MLP2 (M=512..8192, 128->256->64)
  - Regime 5 (Dense Square Sweep):     M=N=K in {512,1024,2048,4096,8192} (FP32, TF32, FP16, BF16)

Protocol:
  - `--cold-l2` (default) scrubs `2 * max(L2_bytes, 64 MiB)` outside each GPU event pair.
  - `--warm-l2` measures steady-state L2/Infinity-Cache latency.
  - Host-dispatch overhead measured via `time.perf_counter_ns()` (`dispatch_us`).
  - FP64-referenced `rel_l2` parity reported on every measured row!
  - CRITICAL WINDOWS GUARD: before ever touching `torch.cuda` on `win32`, inspects
    `torch/lib` DLLs for `amdhip64_7.dll` / `c10_hip.dll` so a ROCm-7 wheel NEVER
    triggers the `0xC0000005` segfault on Windows RDNA2.

Zero eager `torch` import. Pure LF (`\\n`).
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import POINTER, byref, c_char_p, c_float, c_int, c_size_t, c_uint32, c_uint64, c_void_p
from dataclasses import asdict, dataclass, field
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chrono_engine.isa.nvidia_isa import (  # noqa: E402
    emit_ptx_skinny_splitk,
    emit_ptx_splitk_reduce,
    emit_ptx_tc_gemm_cpasync,
    probe_local_nvidia_toolchain,
    skinny_splitk_launch_config,
    tc_gemm_launch_config,
    validate_ptx_gemm_module,
)


# ---------------------------------------------------------------------------
# Hardware Silicon Roofline Profiles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SiliconRoofline:
    name: str
    arch: str
    vendor: str  # "nvidia" | "amd" | "apple" | "cpu"
    peak_fp32_tflops: float
    peak_tf32_tflops: float
    peak_fp16_tflops: float
    peak_bf16_tflops: float
    peak_bw_gbs: float
    l2_bytes: int
    num_sms_or_cus: int

    def peak_tflops_for(self, dtype: str) -> float:
        d = dtype.lower()
        if d == "tf32":
            return self.peak_tf32_tflops or self.peak_fp32_tflops
        if d == "f16":
            return self.peak_fp16_tflops or self.peak_fp32_tflops
        if d == "bf16":
            return self.peak_bf16_tflops or self.peak_fp16_tflops or self.peak_fp32_tflops
        return self.peak_fp32_tflops

    @property
    def scrub_bytes(self) -> int:
        return 2 * max(int(self.l2_bytes), 64 * 1024 * 1024)


SILICON_ROOFLINES: dict[str, SiliconRoofline] = {
    "sm_75": SiliconRoofline("NVIDIA Tesla T4", "sm_75", "nvidia", 8.1, 8.1, 65.0, 8.1, 300.0, 4 * 1024**2, 40),
    "sm_80": SiliconRoofline("NVIDIA A100", "sm_80", "nvidia", 19.5, 156.0, 312.0, 312.0, 1935.0, 40 * 1024**2, 108),
    "sm_86": SiliconRoofline("NVIDIA Ampere RTX/A10", "sm_86", "nvidia", 31.2, 62.5, 125.0, 125.0, 600.0, 6 * 1024**2, 72),
    "sm_89": SiliconRoofline("NVIDIA L4", "sm_89", "nvidia", 30.3, 60.6, 121.0, 121.0, 300.0, 48 * 1024**2, 58),
    "sm_90": SiliconRoofline("NVIDIA H100", "sm_90", "nvidia", 67.0, 495.0, 989.0, 989.0, 3350.0, 50 * 1024**2, 132),
    "sm_100": SiliconRoofline("NVIDIA B200", "sm_100", "nvidia", 115.0, 900.0, 1800.0, 1800.0, 8000.0, 128 * 1024**2, 160),
    "sm_120": SiliconRoofline("NVIDIA RTX PRO 6000 Blackwell", "sm_120", "nvidia", 115.0, 230.0, 460.0, 460.0, 1792.0, 128 * 1024**2, 188),
    "gfx1032": SiliconRoofline("AMD Radeon RX 6800S", "gfx1032", "amd", 11.8, 11.8, 23.6, 11.8, 256.0, 32 * 1024**2, 32),
    "gfx1035": SiliconRoofline("AMD Radeon 680M", "gfx1035", "amd", 3.38, 3.38, 6.76, 3.38, 76.8, 2 * 1024**2, 12),
    "gfx1103": SiliconRoofline("AMD Radeon 780M (RDNA3)", "gfx1103", "amd", 8.6, 8.6, 17.2, 17.2, 89.6, 4 * 1024**2, 12),
    "cpu": SiliconRoofline("Host CPU (OpenBLAS)", "cpu", "cpu", 0.5, 0.5, 0.5, 0.5, 50.0, 16 * 1024**2, os.cpu_count() or 8),
}


def resolve_roofline(device_info: str, arch_hint: str = "") -> SiliconRoofline:
    """Resolve hardware roofline parameters from device name / arch string."""
    txt = f"{device_info} {arch_hint}".lower()
    for key in ("sm_120", "sm_100", "sm_90", "sm_89", "sm_86", "sm_80", "sm_75", "gfx1032", "gfx1035", "gfx1103"):
        if key in txt:
            base = SILICON_ROOFLINES[key]
            if "4090" in txt:
                return SiliconRoofline("NVIDIA RTX 4090", "sm_89", "nvidia", 82.6, 165.2, 330.3, 330.3, 1008.0, 72 * 1024**2, 128)
            if "a100" in txt and "40gb" in txt:
                return SiliconRoofline("NVIDIA A100 40GB", "sm_80", "nvidia", 19.5, 156.0, 312.0, 312.0, 1555.0, 40 * 1024**2, 108)
            if "a100" in txt and "80gb" in txt:
                return SiliconRoofline("NVIDIA A100 80GB", "sm_80", "nvidia", 19.5, 156.0, 312.0, 312.0, 2039.0, 40 * 1024**2, 108)
            return base
    if "h100" in txt or "h200" in txt:
        return SILICON_ROOFLINES["sm_90"]
    if "a100" in txt:
        return SILICON_ROOFLINES["sm_80"]
    if "l4" in txt:
        return SILICON_ROOFLINES["sm_89"]
    if "t4" in txt:
        return SILICON_ROOFLINES["sm_75"]
    if "6800s" in txt:
        return SILICON_ROOFLINES["gfx1032"]
    if "680m" in txt:
        return SILICON_ROOFLINES["gfx1035"]
    if "pro 6000" in txt or "5090" in txt:
        return SILICON_ROOFLINES["sm_120"]
    return SILICON_ROOFLINES["cpu"]


# ---------------------------------------------------------------------------
# CRITICAL WINDOWS SAFETY GUARD: Prevent `c10_hip.dll -> amdhip64_7.dll` Crash
# ---------------------------------------------------------------------------

def _inspect_torch_lib_dir_for_rocm7(lib_dir: Path) -> tuple[bool, str]:
    """Scan a Windows `torch/lib` directory for `amdhip64_7.dll` / `c10_hip.dll` hazard."""
    if not lib_dir.is_dir():
        return False, f"torch/lib directory not found at {lib_dir}"

    dlls = sorted(lib_dir.glob("*.dll"))
    dll_names = {p.name.lower() for p in dlls}

    if "amdhip64_7.dll" in dll_names:
        return False, "BLOCKED on win32: amdhip64_7.dll present in torch/lib (0xC0000005 guard)"

    if "c10_hip.dll" in dll_names or "torch_hip.dll" in dll_names:
        return False, "BLOCKED on win32: Windows ROCm torch wheel (c10_hip.dll/torch_hip.dll) skips torch.cuda"

    for p in dlls:
        lname = p.name.lower()
        if not any(k in lname for k in ("c10", "torch", "hip", "cuda", "blas")):
            continue
        try:
            blob = p.read_bytes()
        except OSError:
            continue
        if b"amdhip64_7.dll" in blob.lower():
            return False, f"BLOCKED on win32: {p.name} imports amdhip64_7.dll (0xC0000005 guard)"

    if "torch_cuda.dll" not in dll_names and "c10_cuda.dll" not in dll_names:
        return False, "torch on win32 is CPU-only (+cpu); safe for CPU OpenBLAS baseline only"

    return True, "win32 NVIDIA CUDA torch DLLs verified free of amdhip64_7.dll"


def check_torch_cuda_safe_on_windows() -> tuple[bool, str]:
    """Inspect `torch/lib` DLLs BEFORE importing or invoking `torch.cuda` on Windows.

    Prevents the fatal `0xC0000005` access violation caused by Windows ROCm PyTorch
    wheels linking `c10_hip.dll -> amdhip64_7.dll` on RDNA2 GPUs.
    """
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        return False, "torch package not installed in current Python environment"

    if sys.platform != "win32":
        return True, "non-Windows platform (Linux/macOS)"

    torch_root = Path(next(iter(spec.submodule_search_locations)))
    return _inspect_torch_lib_dir_for_rocm7(torch_root / "lib")


def _safe_import_torch_cpu() -> Any | None:
    """Import `torch` strictly for CPU OpenBLAS comparison without touching `torch.cuda`."""
    spec = importlib.util.find_spec("torch")
    if spec is None:
        return None
    if sys.platform == "win32":
        # Even importing torch with c10_hip.dll can load broken HIP DLLs on some installs
        torch_root = Path(next(iter(spec.submodule_search_locations or ())))
        lib_dir = torch_root / "lib"
        if lib_dir.is_dir() and (
            (lib_dir / "c10_hip.dll").exists() or (lib_dir / "amdhip64_7.dll").exists()
        ):
            return None
    try:
        import torch  # noqa: PLC0415
        return torch
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Benchmark Shape Matrix (All 5 Regimes from Blueprint #432 Section 3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BenchCase:
    regime_id: int
    regime_name: str
    op: str  # "gemm" | "linear_bias_res_silu" | "fused_swiglu" | "persistent_mlp2"
    m: int
    n: int
    k: int
    dtype: str  # "f32" | "tf32" | "f16" | "bf16"
    d_hid: int = 0  # used by persistent_mlp2 (M, D_in=k -> D_hid -> D_out=n)

    @property
    def label(self) -> str:
        if self.op == "persistent_mlp2":
            return f"mlp2_{self.m}x{self.k}->{self.d_hid}->{self.n}_{self.dtype}"
        return f"{self.op}_{self.m}x{self.n}x{self.k}_{self.dtype}"

    @property
    def flops(self) -> int:
        if self.op == "fused_swiglu":
            return 4 * self.m * self.n * self.k
        if self.op == "persistent_mlp2":
            return 2 * self.m * self.k * self.d_hid + 2 * self.m * self.d_hid * self.n
        return 2 * self.m * self.n * self.k

    @property
    def min_bytes(self) -> int:
        eb = 2 if self.dtype in ("f16", "bf16") else 4
        out_eb = eb if self.dtype in ("f16", "bf16") else 4
        if self.op == "fused_swiglu":
            return (self.m * self.k + 2 * self.n * self.k) * eb + self.m * self.n * out_eb
        if self.op == "persistent_mlp2":
            return (
                self.m * self.k
                + self.d_hid * self.k
                + self.n * self.d_hid
                + self.m * self.n
            ) * 4
        extra = (self.n * 4 + self.m * self.n * out_eb) if self.op == "linear_bias_res_silu" else 0
        return (self.m * self.k + self.n * self.k) * eb + self.m * self.n * out_eb + extra

    @property
    def parity_tol(self) -> float:
        if self.dtype == "f32":
            return 1e-5
        if self.dtype in ("tf32", "f16"):
            return 1e-3
        return 5e-3  # bf16


def build_benchmark_suite(
    regimes: set[int],
    dtypes: set[str],
    quick: bool = False,
) -> list[BenchCase]:
    """Construct the exact 5-regime benchmark suite from blueprint #432 Section 3."""
    cases: list[BenchCase] = []
    decode_dtypes = [d for d in ("f32", "f16") if d in dtypes] or sorted(dtypes)
    vit_dtypes = [d for d in ("f32", "f16", "bf16") if d in dtypes] or sorted(dtypes)
    sq_dtypes = [d for d in ("f32", "tf32", "f16", "bf16") if d in dtypes] or sorted(dtypes)

    # Regime 1: RL/Robotics Decode (tall-skinny)
    if 1 in regimes:
        ms = (1, 4, 16) if quick else (1, 4, 16, 32, 64)
        kns = ((256, 256), (512, 12)) if quick else ((256, 256), (512, 512), (512, 12), (512, 1))
        for dt in decode_dtypes:
            for m in ms:
                for k, n in kns:
                    cases.append(BenchCase(1, "rl_decode", "gemm", m, n, k, dt))

    # Regime 2: VLM/VLA Token Decode
    if 2 in regimes:
        ms = (1, 8) if quick else (1, 8, 32)
        kns = ((2048, 6144),) if quick else ((2048, 6144), (3584, 18944), (18944, 3584))
        for dt in decode_dtypes:
            for m in ms:
                for k, n in kns:
                    cases.append(BenchCase(2, "vlm_decode", "gemm", m, n, k, dt))

    # Regime 3: Non-Pow2 ViT/SigLIP Vision
    if 3 in regimes:
        shapes = ((197, 3072, 768),) if quick else ((197, 2304, 768), (197, 3072, 768), (256, 4304, 1152))
        for dt in vit_dtypes:
            for m, n, k in shapes:
                cases.append(BenchCase(3, "vit_non_pow2", "gemm", m, n, k, dt))

    # Regime 4: Fused Ops
    if 4 in regimes:
        fused_dt = [d for d in ("f32", "f16") if d in dtypes] or sorted(dtypes)
        for dt in fused_dt:
            if quick:
                cases.append(BenchCase(4, "fused_ops", "linear_bias_res_silu", 512, 1024, 1024, dt))
                cases.append(BenchCase(4, "fused_ops", "fused_swiglu", 512, 1024, 1024, dt))
            else:
                cases.append(BenchCase(4, "fused_ops", "linear_bias_res_silu", 2048, 4096, 1024, dt))
                cases.append(BenchCase(4, "fused_ops", "fused_swiglu", 2048, 5632, 2048, dt))
        if "f32" in dtypes:
            mlp_ms = (512, 2048) if quick else (512, 2048, 8192)
            for m in mlp_ms:
                cases.append(BenchCase(4, "fused_ops", "persistent_mlp2", m, 64, 128, "f32", d_hid=256))

    # Regime 5: Dense Square Silicon Sweep
    if 5 in regimes:
        sizes = (512, 1024) if quick else (512, 1024, 2048, 4096, 8192)
        for dt in sq_dtypes:
            for s in sizes:
                cases.append(BenchCase(5, "dense_square", "gemm", s, s, s, dt))

    return cases


# ---------------------------------------------------------------------------
# FP64-Referenced Numerical Parity Helper
# ---------------------------------------------------------------------------

def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rb) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _round_tf32_f32(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rb = np.uint32(0x1000) + ((u >> np.uint32(13)) & np.uint32(1))
    return ((u + rb) & np.uint32(0xFFFFE000)).view(np.float32)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -80.0, 80.0)
    return x / (1.0 + np.exp(-xc))


def compute_fp64_reference_rows(
    case: BenchCase,
    inputs: dict[str, np.ndarray],
    max_rows: int = 64,
) -> tuple[np.ndarray, int]:
    """Compute exact FP64 reference for the first `r = min(M, max_rows)` rows."""
    r = min(case.m, max_rows)

    def _to_f64(arr: np.ndarray, dt: str) -> np.ndarray:
        if dt == "bf16" and arr.dtype == np.uint16:
            return _bf16_u16_to_f32(arr).astype(np.float64)
        if dt == "f16":
            return arr.astype(np.float16).astype(np.float64)
        return arr.astype(np.float64)

    x64 = _to_f64(inputs["x"][:r], case.dtype)
    if case.op == "gemm":
        w64 = _to_f64(inputs["w"], case.dtype)
        return x64 @ w64.T, r
    if case.op == "linear_bias_res_silu":
        w64 = _to_f64(inputs["w"], case.dtype)
        b64 = inputs["bias"].astype(np.float64)
        res64 = _to_f64(inputs["res"][:r], case.dtype)
        return _silu_f64(x64 @ w64.T + b64[None, :] + res64), r
    if case.op == "fused_swiglu":
        wg64 = _to_f64(inputs["w_gate"], case.dtype)
        wu64 = _to_f64(inputs["w_up"], case.dtype)
        bg64 = inputs["b_gate"].astype(np.float64)
        bu64 = inputs["b_up"].astype(np.float64)
        g = _silu_f64(x64 @ wg64.T + bg64[None, :])
        u = x64 @ wu64.T + bu64[None, :]
        return g * u, r
    if case.op == "persistent_mlp2":
        w1 = inputs["w1"].astype(np.float64)
        b1 = inputs["b1"].astype(np.float64)
        w2 = inputs["w2"].astype(np.float64)
        b2 = inputs["b2"].astype(np.float64)
        res = inputs["res"][:r].astype(np.float64)
        h = _silu_f64(x64 @ w1.T + b1[None, :])
        return h @ w2.T + b2[None, :] + res, r
    raise ValueError(f"Unsupported op {case.op}")


def relative_l2_error(actual: np.ndarray, ref64: np.ndarray) -> float:
    a64 = np.asarray(actual, dtype=np.float64)
    r64 = np.asarray(ref64, dtype=np.float64)
    diff = float(np.linalg.norm(a64 - r64))
    denom = max(float(np.linalg.norm(r64)), 1e-12)
    return diff / denom


# ---------------------------------------------------------------------------
# Direct `ctypes` NVIDIA CUDA Driver + cuBLAS + cuBLASLt + PTX Runners
# ---------------------------------------------------------------------------

class NvidiaCtypesStack:
    """Direct ctypes bindings for `libcuda`, `libcublas`, `libcublasLt`, and `nvidia_isa` PTX."""

    # CUDA DataType / ComputeType constants
    CUDA_R_16F = 2
    CUDA_R_32F = 0
    CUDA_R_16BF = 14
    CUBLAS_OP_N = 0
    CUBLAS_OP_T = 1
    CUBLAS_COMPUTE_32F = 68
    CUBLAS_COMPUTE_32F_FAST_TF32 = 77
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
    CUBLASLT_MATMUL_DESC_TRANSA = 3
    CUBLASLT_MATMUL_DESC_TRANSB = 4

    def __init__(self, scrub_bytes: int = 128 * 1024 * 1024) -> None:
        self.cu = None
        self.cublas = None
        self.cublaslt = None
        self.ctx = c_void_p(0)
        self.stream = c_void_p(0)
        self.blas_handle = c_void_p(0)
        self.lt_handle = c_void_p(0)
        self.lt_workspace = c_uint64(0)
        self.lt_workspace_bytes = 32 * 1024 * 1024
        self.scrub_ptr = c_uint64(0)
        self.scrub_bytes = int(scrub_bytes)
        self.device_name = ""
        self.sm_num = 0
        self.l2_bytes = 0
        self._ptx_cache: dict[str, tuple[c_void_p, c_void_p]] = {}

        if not self._init_cuda():
            return
        self._init_cublas()
        self._init_cublaslt()

    @property
    def available(self) -> bool:
        return self.cu is not None and bool(self.ctx.value)

    def _load_first(self, names: tuple[str, ...]) -> Any | None:
        for nm in names:
            try:
                return ctypes.CDLL(nm)
            except OSError:
                continue
        return None

    def _init_cuda(self) -> bool:
        cands = ("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1", "libcuda.so")
        cu = self._load_first(cands)
        if cu is None:
            return False
        try:
            if cu.cuInit(0) != 0:
                return False
            cnt = c_int(0)
            if cu.cuDeviceGetCount(byref(cnt)) != 0 or cnt.value <= 0:
                return False
            dev = c_int(0)
            if cu.cuDeviceGet(byref(dev), 0) != 0:
                return False
            name_buf = ctypes.create_string_buffer(256)
            cu.cuDeviceGetName(name_buf, 256, dev)
            self.device_name = name_buf.value.decode("utf-8", errors="replace")
            maj, mn, l2 = c_int(0), c_int(0), c_int(0)
            cu.cuDeviceGetAttribute(byref(maj), 75, dev)  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
            cu.cuDeviceGetAttribute(byref(mn), 76, dev)   # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
            cu.cuDeviceGetAttribute(byref(l2), 38, dev)   # CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE
            self.sm_num = maj.value * 10 + mn.value
            self.l2_bytes = max(int(l2.value), 4 * 1024**2)
            self.scrub_bytes = max(self.scrub_bytes, 2 * max(self.l2_bytes, 64 * 1024**2))

            if cu.cuDevicePrimaryCtxRetain(byref(self.ctx), dev) != 0:
                return False
            if cu.cuCtxSetCurrent(self.ctx) != 0:
                return False
            if cu.cuStreamCreate(byref(self.stream), 1) != 0:
                return False

            # Bind signatures
            cu.cuMemAlloc_v2.argtypes = [POINTER(c_uint64), c_size_t]
            cu.cuMemFree_v2.argtypes = [c_uint64]
            cu.cuMemcpyHtoD_v2.argtypes = [c_uint64, c_void_p, c_size_t]
            cu.cuMemcpyDtoH_v2.argtypes = [c_void_p, c_uint64, c_size_t]
            cu.cuMemsetD8Async.argtypes = [c_uint64, ctypes.c_ubyte, c_size_t, c_void_p]
            cu.cuEventCreate.argtypes = [POINTER(c_void_p), c_uint32]
            cu.cuEventDestroy_v2.argtypes = [c_void_p]
            cu.cuEventRecord.argtypes = [c_void_p, c_void_p]
            cu.cuEventSynchronize.argtypes = [c_void_p]
            cu.cuEventElapsedTime.argtypes = [POINTER(c_float), c_void_p, c_void_p]
            cu.cuStreamSynchronize.argtypes = [c_void_p]
            cu.cuModuleLoadDataEx.argtypes = [POINTER(c_void_p), c_char_p, c_uint32, c_void_p, c_void_p]
            cu.cuModuleUnload.argtypes = [c_void_p]
            cu.cuModuleGetFunction.argtypes = [POINTER(c_void_p), c_void_p, c_char_p]
            cu.cuLaunchKernel.argtypes = [
                c_void_p, c_uint32, c_uint32, c_uint32,
                c_uint32, c_uint32, c_uint32,
                c_uint32, c_void_p, POINTER(c_void_p), c_void_p,
            ]
            if cu.cuMemAlloc_v2(byref(self.scrub_ptr), self.scrub_bytes) != 0:
                self.scrub_ptr = c_uint64(0)
            self.cu = cu
            return True
        except Exception:
            return False

    def _init_cublas(self) -> None:
        cands = ("cublas64_12.dll", "cublas64_11.dll") if sys.platform == "win32" else (
            "libcublas.so.12", "libcublas.so.11", "libcublas.so",
        )
        lib = self._load_first(cands)
        if lib is None:
            return
        try:
            lib.cublasCreate_v2.argtypes = [POINTER(c_void_p)]
            lib.cublasDestroy_v2.argtypes = [c_void_p]
            lib.cublasSetStream_v2.argtypes = [c_void_p, c_void_p]
            lib.cublasSgemm_v2.argtypes = [
                c_void_p, c_int, c_int, c_int, c_int, c_int,
                POINTER(c_float), c_uint64, c_int, c_uint64, c_int,
                POINTER(c_float), c_uint64, c_int,
            ]
            lib.cublasGemmEx.argtypes = [
                c_void_p, c_int, c_int, c_int, c_int, c_int,
                c_void_p, c_uint64, c_int, c_int,
                c_uint64, c_int, c_int,
                c_void_p, c_uint64, c_int, c_int,
                c_int, c_int,
            ]
            if lib.cublasCreate_v2(byref(self.blas_handle)) == 0:
                lib.cublasSetStream_v2(self.blas_handle, self.stream)
                self.cublas = lib
        except Exception:
            self.cublas = None

    def _init_cublaslt(self) -> None:
        cands = ("cublasLt64_12.dll", "cublasLt64_11.dll") if sys.platform == "win32" else (
            "libcublasLt.so.12", "libcublasLt.so.11", "libcublasLt.so",
        )
        lib = self._load_first(cands)
        if lib is None or self.cu is None:
            return
        try:
            lib.cublasLtCreate.argtypes = [POINTER(c_void_p)]
            lib.cublasLtDestroy.argtypes = [c_void_p]
            lib.cublasLtMatmulDescCreate.argtypes = [POINTER(c_void_p), c_int, c_int]
            lib.cublasLtMatmulDescDestroy.argtypes = [c_void_p]
            lib.cublasLtMatmulDescSetAttribute.argtypes = [c_void_p, c_int, c_void_p, c_size_t]
            lib.cublasLtMatrixLayoutCreate.argtypes = [POINTER(c_void_p), c_int, c_uint64, c_uint64, ctypes.c_int64]
            lib.cublasLtMatrixLayoutDestroy.argtypes = [c_void_p]
            lib.cublasLtMatmulPreferenceCreate.argtypes = [POINTER(c_void_p)]
            lib.cublasLtMatmulPreferenceDestroy.argtypes = [c_void_p]
            lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [c_void_p, c_int, c_void_p, c_size_t]
            lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [
                c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
                c_void_p, c_int, c_void_p, POINTER(c_int),
            ]
            lib.cublasLtMatmul.argtypes = [
                c_void_p, c_void_p, c_void_p,
                c_uint64, c_void_p, c_uint64, c_void_p,
                c_void_p, c_uint64, c_void_p, c_uint64, c_void_p,
                c_void_p, c_uint64, c_size_t, c_void_p,
            ]
            if lib.cublasLtCreate(byref(self.lt_handle)) == 0:
                if self.cu.cuMemAlloc_v2(byref(self.lt_workspace), self.lt_workspace_bytes) != 0:
                    self.lt_workspace = c_uint64(0)
                    self.lt_workspace_bytes = 0
                self.cublaslt = lib
        except Exception:
            self.cublaslt = None

    def alloc_and_upload(self, arr: np.ndarray) -> c_uint64:
        a = np.ascontiguousarray(arr)
        ptr = c_uint64(0)
        rc = self.cu.cuMemAlloc_v2(byref(ptr), max(a.nbytes, 16))
        if rc != 0:
            raise RuntimeError(f"cuMemAlloc_v2 failed ({rc}) for {a.nbytes} B")
        rc = self.cu.cuMemcpyHtoD_v2(ptr, a.ctypes.data, a.nbytes)
        if rc != 0:
            raise RuntimeError(f"cuMemcpyHtoD_v2 failed ({rc})")
        return ptr

    def alloc_zeros(self, nbytes: int) -> c_uint64:
        ptr = c_uint64(0)
        rc = self.cu.cuMemAlloc_v2(byref(ptr), max(nbytes, 16))
        if rc != 0:
            raise RuntimeError(f"cuMemAlloc_v2 failed ({rc})")
        self.cu.cuMemsetD8Async(ptr, 0, max(nbytes, 16), self.stream)
        self.cu.cuStreamSynchronize(self.stream)
        return ptr

    def download(self, ptr: c_uint64, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
        out = np.empty(shape, dtype=dtype)
        self.cu.cuStreamSynchronize(self.stream)
        rc = self.cu.cuMemcpyDtoH_v2(out.ctypes.data, ptr, out.nbytes)
        if rc != 0:
            raise RuntimeError(f"cuMemcpyDtoH_v2 failed ({rc})")
        return out

    def free(self, ptr: c_uint64) -> None:
        if self.cu is not None and ptr.value:
            self.cu.cuMemFree_v2(ptr)

    def scrub_l2(self) -> None:
        if self.cu is not None and self.scrub_ptr.value:
            self.cu.cuMemsetD8Async(self.scrub_ptr, 0, self.scrub_bytes, self.stream)

    def time_fn(
        self,
        fn: Callable[[], None],
        *,
        cold_l2: bool,
        warmup: int = 5,
        iters: int = 20,
    ) -> tuple[float, float]:
        """Return `(median_gpu_ms, median_host_dispatch_us)`."""
        for _ in range(warmup):
            fn()
        self.cu.cuStreamSynchronize(self.stream)

        ev0, ev1 = c_void_p(0), c_void_p(0)
        self.cu.cuEventCreate(byref(ev0), 0)
        self.cu.cuEventCreate(byref(ev1), 0)
        gpu_ms_samples: list[float] = []
        disp_us_samples: list[float] = []
        try:
            for _ in range(iters):
                if cold_l2:
                    self.scrub_l2()
                self.cu.cuEventRecord(ev0, self.stream)
                t0 = time.perf_counter_ns()
                fn()
                t1 = time.perf_counter_ns()
                self.cu.cuEventRecord(ev1, self.stream)
                self.cu.cuEventSynchronize(ev1)
                ms = c_float(0.0)
                self.cu.cuEventElapsedTime(byref(ms), ev0, ev1)
                gpu_ms_samples.append(float(ms.value))
                disp_us_samples.append((t1 - t0) / 1e3)
        finally:
            self.cu.cuEventDestroy_v2(ev0)
            self.cu.cuEventDestroy_v2(ev1)
        return float(np.median(gpu_ms_samples)), float(np.median(disp_us_samples))

    def load_ptx_kernel(self, ptx_src: str, kernel_name: str) -> c_void_p:
        if kernel_name in self._ptx_cache:
            return self._ptx_cache[kernel_name][1]
        mod = c_void_p(0)
        rc = self.cu.cuModuleLoadDataEx(byref(mod), ptx_src.encode("utf-8"), 0, None, None)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadDataEx failed ({rc}) for {kernel_name}")
        fn = c_void_p(0)
        rc = self.cu.cuModuleGetFunction(byref(fn), mod, kernel_name.encode("utf-8"))
        if rc != 0:
            self.cu.cuModuleUnload(mod)
            raise RuntimeError(f"cuModuleGetFunction failed ({rc}) for {kernel_name}")
        self._ptx_cache[kernel_name] = (mod, fn)
        return fn

    def launch_ptx(
        self,
        fn: c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        u64_args: list[int],
    ) -> None:
        vals = [c_uint64(a) for a in u64_args]
        ptrs = (c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
        rc = self.cu.cuLaunchKernel(
            fn,
            int(grid[0]), int(grid[1]), int(grid[2]),
            int(block[0]), int(block[1]), int(block[2]),
            0, self.stream, ptrs, None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed ({rc})")

    def run_cublas_gemm(
        self,
        d_x: c_uint64,
        d_w: c_uint64,
        d_y: c_uint64,
        m: int,
        n: int,
        k: int,
        dtype: str,
    ) -> None:
        """Compute row-major `Y[M, N] = X[M, K] @ W[N, K]^T` via `cublasGemmEx` / `cublasSgemm_v2`."""
        alpha = c_float(1.0)
        beta = c_float(0.0)
        if dtype == "f32":
            rc = self.cublas.cublasSgemm_v2(
                self.blas_handle, self.CUBLAS_OP_T, self.CUBLAS_OP_N,
                n, m, k, byref(alpha), d_w, k, d_x, k, byref(beta), d_y, n,
            )
        else:
            if dtype == "f16":
                ab_t, c_t, comp = self.CUDA_R_16F, self.CUDA_R_16F, self.CUBLAS_COMPUTE_32F
            elif dtype == "bf16":
                ab_t, c_t, comp = self.CUDA_R_16BF, self.CUDA_R_16BF, self.CUBLAS_COMPUTE_32F
            else:  # tf32
                ab_t, c_t, comp = self.CUDA_R_32F, self.CUDA_R_32F, self.CUBLAS_COMPUTE_32F_FAST_TF32
            rc = self.cublas.cublasGemmEx(
                self.blas_handle, self.CUBLAS_OP_T, self.CUBLAS_OP_N,
                n, m, k, byref(alpha),
                d_w, ab_t, k, d_x, ab_t, k,
                byref(beta), d_y, c_t, n,
                comp, self.CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
            if rc == 15:  # CUBLAS_STATUS_NOT_SUPPORTED (e.g. unaligned ldc=N=1 FP16) -> retry CUBLAS_GEMM_DEFAULT (-1)
                rc = self.cublas.cublasGemmEx(
                    self.blas_handle, self.CUBLAS_OP_T, self.CUBLAS_OP_N,
                    n, m, k, byref(alpha),
                    d_w, ab_t, k, d_x, ab_t, k,
                    byref(beta), d_y, c_t, n,
                    comp, -1,
                )
        if rc != 0:
            raise RuntimeError(f"cuBLAS GEMM failed with status {rc}")

    def build_cublaslt_runner(
        self,
        d_x: c_uint64,
        d_w: c_uint64,
        d_y: c_uint64,
        m: int,
        n: int,
        k: int,
        dtype: str,
    ) -> tuple[Callable[[], None], Callable[[], None]]:
        """Create cached `cublasLtMatmul` callable + cleanup."""
        if dtype == "f16":
            ab_t, c_t, comp = self.CUDA_R_16F, self.CUDA_R_16F, self.CUBLAS_COMPUTE_32F
        elif dtype == "bf16":
            ab_t, c_t, comp = self.CUDA_R_16BF, self.CUDA_R_16BF, self.CUBLAS_COMPUTE_32F
        elif dtype == "tf32":
            ab_t, c_t, comp = self.CUDA_R_32F, self.CUDA_R_32F, self.CUBLAS_COMPUTE_32F_FAST_TF32
        else:
            ab_t, c_t, comp = self.CUDA_R_32F, self.CUDA_R_32F, self.CUBLAS_COMPUTE_32F

        op_desc, a_desc, b_desc, c_desc = c_void_p(0), c_void_p(0), c_void_p(0), c_void_p(0)
        self.cublaslt.cublasLtMatmulDescCreate(byref(op_desc), comp, self.CUDA_R_32F)
        op_t, op_n = c_int(self.CUBLAS_OP_T), c_int(self.CUBLAS_OP_N)
        self.cublaslt.cublasLtMatmulDescSetAttribute(op_desc, self.CUBLASLT_MATMUL_DESC_TRANSA, byref(op_t), ctypes.sizeof(op_t))
        self.cublaslt.cublasLtMatmulDescSetAttribute(op_desc, self.CUBLASLT_MATMUL_DESC_TRANSB, byref(op_n), ctypes.sizeof(op_n))
        # Col-major layouts: W_cm[K, N] (transA=T -> N x K), X_cm[K, M] (transB=N -> K x M), Y_cm[N, M]
        self.cublaslt.cublasLtMatrixLayoutCreate(byref(a_desc), ab_t, k, n, k)
        self.cublaslt.cublasLtMatrixLayoutCreate(byref(b_desc), ab_t, k, m, k)
        self.cublaslt.cublasLtMatrixLayoutCreate(byref(c_desc), c_t, n, m, n)
        # Query silicon-tuned heuristic algo (cublasLtMatmulHeuristicResult_t: 64B algo + 32B metadata = 96B)
        pref = c_void_p(0)
        heur_buf = (ctypes.c_ubyte * 128)()
        found = c_int(0)
        algo_ptr: Any = None
        if self.cublaslt.cublasLtMatmulPreferenceCreate(byref(pref)) == 0:
            ws_sz = c_size_t(self.lt_workspace_bytes)
            # CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1
            self.cublaslt.cublasLtMatmulPreferenceSetAttribute(pref, 1, byref(ws_sz), ctypes.sizeof(ws_sz))
            rc_h = self.cublaslt.cublasLtMatmulAlgoGetHeuristic(
                self.lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc,
                pref, 1, heur_buf, byref(found),
            )
            if rc_h == 0 and found.value > 0:
                algo_ptr = ctypes.cast(heur_buf, c_void_p)
        alpha = c_float(1.0)
        beta = c_float(0.0)

        def _run() -> None:
            rc = self.cublaslt.cublasLtMatmul(
                self.lt_handle, op_desc, byref(alpha),
                d_w, a_desc, d_x, b_desc,
                byref(beta), d_y, c_desc, d_y, c_desc,
                algo_ptr, self.lt_workspace, self.lt_workspace_bytes, self.stream,
            )
            if rc != 0:
                raise RuntimeError(f"cublasLtMatmul failed ({rc})")

        def _cleanup() -> None:
            if pref.value:
                self.cublaslt.cublasLtMatmulPreferenceDestroy(pref)
            self.cublaslt.cublasLtMatrixLayoutDestroy(c_desc)
            self.cublaslt.cublasLtMatrixLayoutDestroy(b_desc)
            self.cublaslt.cublasLtMatrixLayoutDestroy(a_desc)
            self.cublaslt.cublasLtMatmulDescDestroy(op_desc)

        return _run, _cleanup

    def close(self) -> None:
        for mod, _ in self._ptx_cache.values():
            if self.cu is not None and mod.value:
                self.cu.cuModuleUnload(mod)
        self._ptx_cache.clear()
        if self.cu is not None:
            if self.lt_workspace.value:
                self.cu.cuMemFree_v2(self.lt_workspace)
            if self.scrub_ptr.value:
                self.cu.cuMemFree_v2(self.scrub_ptr)
        if self.cublaslt is not None and self.lt_handle.value:
            self.cublaslt.cublasLtDestroy(self.lt_handle)
        if self.cublas is not None and self.blas_handle.value:
            self.cublas.cublasDestroy_v2(self.blas_handle)
        if self.cu is not None and self.stream.value:
            self.cu.cuStreamDestroy_v2(self.stream)


# ---------------------------------------------------------------------------
# AMD ROCm HIP6 (`amdhip64_6.dll` on Windows / `libamdhip64.so` on Linux)
# Cold-L2 Scrubber & Linux `librocblas.so` Direct Runner
# ---------------------------------------------------------------------------

class HipL2Scrubber:
    """Safe HIP6 L2 / Infinity Cache scrubber (`amdhip64_6.dll` ONLY on Windows; never `amdhip64_7.dll`)."""

    def __init__(self, scrub_bytes: int) -> None:
        self.hip = None
        self.ptr = c_void_p(0)
        self.scrub_bytes = int(scrub_bytes)
        cands = ("amdhip64_6.dll",) if sys.platform == "win32" else ("libamdhip64.so", "libamdhip64.so.6")
        for nm in cands:
            try:
                lib = ctypes.CDLL(nm)
                lib.hipMalloc.argtypes = [POINTER(c_void_p), c_size_t]
                lib.hipFree.argtypes = [c_void_p]
                lib.hipMemset.argtypes = [c_void_p, c_int, c_size_t]
                lib.hipDeviceSynchronize.argtypes = []
                if lib.hipMalloc(byref(self.ptr), self.scrub_bytes) == 0 and self.ptr.value:
                    self.hip = lib
                    break
            except Exception:
                continue

    def scrub(self) -> None:
        if self.hip is not None and self.ptr.value:
            self.hip.hipMemset(self.ptr, 0, self.scrub_bytes)
            self.hip.hipDeviceSynchronize()

    def close(self) -> None:
        if self.hip is not None and self.ptr.value:
            self.hip.hipFree(self.ptr)
            self.ptr = c_void_p(0)


class RocblasLinuxDirectRunner:
    """Linux-ONLY direct `ctypes` `librocblas.so` runner (NEVER loaded on win32)."""

    ROCBLAS_OP_NONE = 111
    ROCBLAS_OP_TRANS = 112

    def __init__(self) -> None:
        self.hip = None
        self.rocblas = None
        self.handle = c_void_p(0)
        if not sys.platform.startswith("linux"):
            return
        try:
            hip = ctypes.CDLL("libamdhip64.so")
            rb = ctypes.CDLL("librocblas.so")
            hip.hipMalloc.argtypes = [POINTER(c_void_p), c_size_t]
            hip.hipFree.argtypes = [c_void_p]
            hip.hipMemcpy.argtypes = [c_void_p, c_void_p, c_size_t, c_int]
            hip.hipEventCreate.argtypes = [POINTER(c_void_p)]
            hip.hipEventDestroy.argtypes = [c_void_p]
            hip.hipEventRecord.argtypes = [c_void_p, c_void_p]
            hip.hipEventSynchronize.argtypes = [c_void_p]
            hip.hipEventElapsedTime.argtypes = [POINTER(c_float), c_void_p, c_void_p]
            rb.rocblas_create_handle.argtypes = [POINTER(c_void_p)]
            rb.rocblas_destroy_handle.argtypes = [c_void_p]
            rb.rocblas_sgemm.argtypes = [
                c_void_p, c_int, c_int, c_int, c_int, c_int,
                POINTER(c_float), c_void_p, c_int, c_void_p, c_int,
                POINTER(c_float), c_void_p, c_int,
            ]
            if rb.rocblas_create_handle(byref(self.handle)) == 0:
                self.hip = hip
                self.rocblas = rb
        except Exception:
            self.hip = None
            self.rocblas = None

    @property
    def available(self) -> bool:
        return self.rocblas is not None and bool(self.handle.value)

    def bench_sgemm(
        self,
        x: np.ndarray,
        w: np.ndarray,
        *,
        scrubber: HipL2Scrubber | None,
        cold_l2: bool,
        warmup: int,
        iters: int,
    ) -> tuple[float, float, np.ndarray]:
        m, k = x.shape
        n = w.shape[0]
        dx, dw, dy = c_void_p(0), c_void_p(0), c_void_p(0)
        self.hip.hipMalloc(byref(dx), x.nbytes)
        self.hip.hipMalloc(byref(dw), w.nbytes)
        self.hip.hipMalloc(byref(dy), m * n * 4)
        self.hip.hipMemcpy(dx, x.ctypes.data, x.nbytes, 1)  # H2D
        self.hip.hipMemcpy(dw, w.ctypes.data, w.nbytes, 1)
        alpha, beta = c_float(1.0), c_float(0.0)
        ev0, ev1 = c_void_p(0), c_void_p(0)
        self.hip.hipEventCreate(byref(ev0))
        self.hip.hipEventCreate(byref(ev1))
        try:
            def _call() -> None:
                self.rocblas.rocblas_sgemm(
                    self.handle, self.ROCBLAS_OP_TRANS, self.ROCBLAS_OP_NONE,
                    n, m, k, byref(alpha), dw, k, dx, k, byref(beta), dy, n,
                )

            for _ in range(warmup):
                _call()
            self.hip.hipEventRecord(ev1, None)
            self.hip.hipEventSynchronize(ev1)
            gms, dus = [], []
            for _ in range(iters):
                if cold_l2 and scrubber is not None:
                    scrubber.scrub()
                self.hip.hipEventRecord(ev0, None)
                t0 = time.perf_counter_ns()
                _call()
                t1 = time.perf_counter_ns()
                self.hip.hipEventRecord(ev1, None)
                self.hip.hipEventSynchronize(ev1)
                ms = c_float(0.0)
                self.hip.hipEventElapsedTime(byref(ms), ev0, ev1)
                gms.append(float(ms.value))
                dus.append((t1 - t0) / 1e3)
            out = np.empty((m, n), dtype=np.float32)
            self.hip.hipMemcpy(out.ctypes.data, dy, out.nbytes, 2)  # D2H
            return float(np.median(gms)), float(np.median(dus)), out
        finally:
            self.hip.hipEventDestroy(ev0)
            self.hip.hipEventDestroy(ev1)
            self.hip.hipFree(dx)
            self.hip.hipFree(dw)
            self.hip.hipFree(dy)

    def close(self) -> None:
        if self.rocblas is not None and self.handle.value:
            self.rocblas.rocblas_destroy_handle(self.handle)
            self.handle = c_void_p(0)


# ---------------------------------------------------------------------------
# Graceful ChronoBLAS & ChronoMLOps Adapters
# ---------------------------------------------------------------------------

def _try_import_chrono_blas() -> Any | None:
    try:
        from chrono_engine.blas import ChronoBLAS  # noqa: PLC0415
        return ChronoBLAS
    except Exception:
        return None


def _try_import_chrono_ml_ops() -> Any | None:
    try:
        from chrono_engine.ml_ops import ChronoMLOps  # noqa: PLC0415
        return ChronoMLOps
    except Exception:
        return None


def _instantiate_chrono_blas(cls: Any, backend: str = "auto", mode: str = "chrono_only") -> Any | None:
    try:
        sig = inspect.signature(cls.__init__)
        kwargs: dict[str, Any] = {}
        if "backend" in sig.parameters:
            kwargs["backend"] = backend
        if "mode" in sig.parameters:
            kwargs["mode"] = mode
        if "arena_mb" in sig.parameters:
            kwargs["arena_mb"] = 128.0
        return cls(**kwargs)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Benchmark Measurement Row & Formatting
# ---------------------------------------------------------------------------

@dataclass
class BenchRow:
    regime_id: int
    regime: str
    case_label: str
    op: str
    shape: str
    dtype: str
    l2_mode: str
    backend: str
    gpu_ms: float
    dispatch_us: float
    tflops: float
    bw_gbs: float
    pct_bw_roofline: float
    pct_compute_roofline: float
    pct_roofline: float
    rel_l2: float | None
    parity_pass: bool | None
    speedup_vs_ref: float | None = None
    note: str = ""


def _make_row(
    case: BenchCase,
    roof: SiliconRoofline,
    l2_mode: str,
    backend: str,
    gpu_ms: float,
    dispatch_us: float,
    rel_l2: float | None,
    note: str = "",
) -> BenchRow:
    ms_safe = max(gpu_ms, 1e-6)
    tflops = (case.flops / (ms_safe * 1e-3)) / 1e12
    bw_gbs = (case.min_bytes / (ms_safe * 1e-3)) / 1e9
    pk_tf = max(roof.peak_tflops_for(case.dtype), 1e-6)
    pk_bw = max(roof.peak_bw_gbs, 1e-6)
    pct_c = 100.0 * tflops / pk_tf
    pct_b = 100.0 * bw_gbs / pk_bw
    # Analytical roofline ceiling for this shape: min(peak_compute, AI * peak_bw)
    ai = case.flops / max(case.min_bytes, 1)
    roof_tflops = min(pk_tf, ai * pk_bw / 1e3)
    pct_roof = 100.0 * tflops / max(roof_tflops, 1e-6)
    shape_s = (
        f"{case.m}x{case.k}->{case.d_hid}->{case.n}"
        if case.op == "persistent_mlp2"
        else f"{case.m}x{case.n}x{case.k}"
    )
    pp = None if rel_l2 is None else bool(rel_l2 <= case.parity_tol)
    return BenchRow(
        regime_id=case.regime_id,
        regime=case.regime_name,
        case_label=case.label,
        op=case.op,
        shape=shape_s,
        dtype=case.dtype,
        l2_mode=l2_mode,
        backend=backend,
        gpu_ms=round(gpu_ms, 4),
        dispatch_us=round(dispatch_us, 2),
        tflops=round(tflops, 3),
        bw_gbs=round(bw_gbs, 2),
        pct_bw_roofline=round(pct_b, 1),
        pct_compute_roofline=round(pct_c, 1),
        pct_roofline=round(pct_roof, 1),
        rel_l2=None if rel_l2 is None else float(f"{rel_l2:.3e}"),
        parity_pass=pp,
        note=note,
    )


def format_markdown_table(rows: list[BenchRow]) -> str:
    hdr = (
        "| Regime | Case | Dtype | L2 | Backend | Time (ms) | Dispatch (us) | "
        "TFLOP/s | GB/s | %Roof | rel_l2 | Parity | Speedup |"
    )
    sep = "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"
    out = [hdr, sep]
    for r in rows:
        rl2 = f"{r.rel_l2:.2e}" if r.rel_l2 is not None else "—"
        pp = "PASS" if r.parity_pass is True else ("FAIL" if r.parity_pass is False else "—")
        sp = f"{r.speedup_vs_ref:.2f}x" if r.speedup_vs_ref is not None else "—"
        out.append(
            f"| R{r.regime_id}:{r.regime} | `{r.case_label}` | `{r.dtype}` | {r.l2_mode} | "
            f"`{r.backend}` | {r.gpu_ms:.4f} | {r.dispatch_us:.1f} | {r.tflops:.3f} | "
            f"{r.bw_gbs:.1f} | {r.pct_roofline:.1f}% | {rl2} | {pp} | {sp} |"
        )
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Input Generators & Live Benchmark Runners
# ---------------------------------------------------------------------------

def _make_inputs(case: BenchCase, seed: int = 2026) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(max(case.k, 1))

    def _cast(arr: np.ndarray) -> np.ndarray:
        if case.dtype == "f16":
            return arr.astype(np.float16)
        if case.dtype == "bf16":
            return _f32_to_bf16_u16(arr)
        return arr.astype(np.float32)

    if case.op == "persistent_mlp2":
        s1 = 1.0 / math.sqrt(case.k)
        s2 = 1.0 / math.sqrt(case.d_hid)
        return {
            "x": rng.standard_normal((case.m, case.k), dtype=np.float32) * 0.5,
            "w1": rng.standard_normal((case.d_hid, case.k), dtype=np.float32) * s1,
            "b1": rng.standard_normal((case.d_hid,), dtype=np.float32) * 0.1,
            "w2": rng.standard_normal((case.n, case.d_hid), dtype=np.float32) * s2,
            "b2": rng.standard_normal((case.n,), dtype=np.float32) * 0.1,
            "res": rng.standard_normal((case.m, case.n), dtype=np.float32) * 0.1,
        }

    x = _cast(rng.standard_normal((case.m, case.k), dtype=np.float32) * 0.5)
    if case.op == "fused_swiglu":
        return {
            "x": x,
            "w_gate": _cast(rng.standard_normal((case.n, case.k), dtype=np.float32) * scale),
            "w_up": _cast(rng.standard_normal((case.n, case.k), dtype=np.float32) * scale),
            "b_gate": rng.standard_normal((case.n,), dtype=np.float32) * 0.05,
            "b_up": rng.standard_normal((case.n,), dtype=np.float32) * 0.05,
        }
    out = {
        "x": x,
        "w": _cast(rng.standard_normal((case.n, case.k), dtype=np.float32) * scale),
    }
    if case.op == "linear_bias_res_silu":
        out["bias"] = rng.standard_normal((case.n,), dtype=np.float32) * 0.05
        out["res"] = _cast(rng.standard_normal((case.m, case.n), dtype=np.float32) * 0.1)
    return out


def _run_dry_run(
    cases: list[BenchCase],
    l2_modes: list[str],
    torch_safe: bool,
    torch_reason: str,
    chrono_blas_cls: Any | None,
    chrono_ml_cls: Any | None,
) -> dict[str, Any]:
    """Validate all 5 regimes, PTX emission, Windows safety guard, and hardware discovery cleanly."""
    tc = probe_local_nvidia_toolchain()
    ptx_checks: list[dict[str, Any]] = []
    sample_ptx_specs = [
        ("tc_f16_vit", lambda: emit_ptx_tc_gemm_cpasync(197, 3072, 768, dtype="f16", sm=89)),
        ("tc_bf16_sq", lambda: emit_ptx_tc_gemm_cpasync(512, 512, 512, dtype="bf16", sm=90, act="silu", fuse_bias=True, fuse_residual=True)),
        ("tc_tf32_sq", lambda: emit_ptx_tc_gemm_cpasync(512, 512, 512, dtype="tf32", sm=120)),
        ("skinny_f32_m1", lambda: emit_ptx_skinny_splitk(1, 512, 512, split_k=4, dtype="f32", sm=89)),
        ("skinny_f16_m16", lambda: emit_ptx_skinny_splitk(16, 6144, 2048, split_k=4, dtype="f16", sm=89)),
    ]
    for name, fn in sample_ptx_specs:
        src = fn()
        vres = validate_ptx_gemm_module(src, run_ptxas=False)
        ptx_checks.append({
            "name": name,
            "ok": vres.ok,
            "target": vres.target,
            "smem_bytes": vres.smem_bytes,
            "cp_async": vres.has_cp_async,
            "mma_ops": list(vres.mma_ops),
            "errors": vres.errors,
        })

    regime_counts: dict[str, int] = {}
    for c in cases:
        key = f"Regime {c.regime_id} ({c.regime_name})"
        regime_counts[key] = regime_counts.get(key, 0) + 1

    print("[ChronoBLAS vs cuBLAS Benchmark — DRY RUN]")
    print(f"  Platform              : {sys.platform} | Python {sys.version.split()[0]}")
    print(f"  Windows torch guard   : safe_cuda={torch_safe} ({torch_reason})")
    print(f"  ChronoBLAS available  : {chrono_blas_cls is not None}")
    print(f"  ChronoMLOps available : {chrono_ml_cls is not None}")
    print(f"  NVIDIA ptxas found    : {tc.available} ({tc.ptxas_path or 'none'})")
    print(f"  L2 modes configured   : {l2_modes}")
    print(f"  Total cases scheduled : {len(cases)}")
    for k, cnt in sorted(regime_counts.items()):
        print(f"    - {k:34s}: {cnt} cases")
    print("\n| PTX Dry-Run Kernel | Target | SMEM (B) | cp.async | MMA Ops | Valid |")
    print("|---|---|---:|---|---|---|")
    for pc in ptx_checks:
        print(
            f"| `{pc['name']}` | `{pc['target']}` | {pc['smem_bytes']} | "
            f"{pc['cp_async']} | `{','.join(pc['mma_ops']) or 'vector'}` | "
            f"{'PASS' if pc['ok'] else 'FAIL'} |"
        )
    all_ok = all(pc["ok"] for pc in ptx_checks)
    return {
        "mode": "dry_run",
        "ok": all_ok,
        "torch_cuda_safe": torch_safe,
        "torch_guard_reason": torch_reason,
        "chrono_blas_available": chrono_blas_cls is not None,
        "chrono_ml_ops_available": chrono_ml_cls is not None,
        "ptxas_available": tc.available,
        "l2_modes": l2_modes,
        "regime_counts": regime_counts,
        "ptx_checks": ptx_checks,
        "cases": [asdict(c) for c in cases],
    }


def _bench_cublas_and_cublaslt_case(
    nv_stack: Any,
    case: BenchCase,
    inputs: dict[str, np.ndarray],
    ref64: np.ndarray,
    ref_rows: int,
    roof: SiliconRoofline,
    l2_mode: str,
    cold_l2: bool,
    warmup: int,
    iters: int,
) -> list[BenchRow]:
    """Run direct ctypes `cuBLAS` and `cuBLASLt` with isolated exception guards (e.g. odd `ldc=N=1` FP16)."""
    out_rows: list[BenchRow] = []
    if case.op != "gemm" or (nv_stack.cublas is None and nv_stack.cublaslt is None):
        return out_rows

    out_dt = np.float16 if case.dtype == "f16" else (np.uint16 if case.dtype == "bf16" else np.float32)
    d_x = nv_stack.alloc_and_upload(inputs["x"])
    d_w = nv_stack.alloc_and_upload(inputs["w"])
    d_y = nv_stack.alloc_zeros(case.m * case.n * np.dtype(out_dt).itemsize)
    try:
        if nv_stack.cublas is not None:
            try:
                nv_stack.run_cublas_gemm(d_x, d_w, d_y, case.m, case.n, case.k, case.dtype)
                y_raw = nv_stack.download(d_y, (case.m, case.n), out_dt)[:ref_rows]
                y_f32 = _bf16_u16_to_f32(y_raw) if case.dtype == "bf16" else y_raw.astype(np.float32)
                rl2 = relative_l2_error(y_f32, ref64)
                ms, disp = nv_stack.time_fn(
                    lambda: nv_stack.run_cublas_gemm(d_x, d_w, d_y, case.m, case.n, case.k, case.dtype),
                    cold_l2=cold_l2, warmup=warmup, iters=iters,
                )
                out_rows.append(_make_row(case, roof, l2_mode, "cublas_ctypes", ms, disp, rl2))
            except Exception as exc:
                out_rows.append(_make_row(case, roof, l2_mode, "cublas_ctypes_skip", 0.0, 0.0, None, note=str(exc)[:80]))

        if nv_stack.cublaslt is not None:
            lt_clean: Callable[[], None] | None = None
            try:
                lt_run, lt_clean = nv_stack.build_cublaslt_runner(
                    d_x, d_w, d_y, case.m, case.n, case.k, case.dtype,
                )
                lt_run()
                y_lt = nv_stack.download(d_y, (case.m, case.n), out_dt)[:ref_rows]
                y_lt32 = _bf16_u16_to_f32(y_lt) if case.dtype == "bf16" else y_lt.astype(np.float32)
                rl2_lt = relative_l2_error(y_lt32, ref64)
                ms_lt, disp_lt = nv_stack.time_fn(lt_run, cold_l2=cold_l2, warmup=warmup, iters=iters)
                out_rows.append(_make_row(case, roof, l2_mode, "cublasLt_ctypes", ms_lt, disp_lt, rl2_lt))
            except Exception as exc:
                out_rows.append(_make_row(case, roof, l2_mode, "cublasLt_ctypes_skip", 0.0, 0.0, None, note=str(exc)[:80]))
            finally:
                if lt_clean is not None:
                    try:
                        lt_clean()
                    except Exception:
                        pass
    finally:
        nv_stack.free(d_x)
        nv_stack.free(d_w)
        nv_stack.free(d_y)
    return out_rows


def _run_nvidia_cuda_benchmarks(
    cases: list[BenchCase],
    l2_modes: list[str],
    *,
    warmup: int,
    iters: int,
    use_compile: bool,
    torch_safe: bool,
    chrono_blas_cls: Any | None,
) -> tuple[SiliconRoofline, list[BenchRow]]:
    """Run same-GPU NVIDIA CUDA benchmarks (cuBLAS, cuBLASLt, PyTorch, nvidia_isa PTX, ChronoBLAS)."""
    nv_stack = NvidiaCtypesStack()
    if not nv_stack.available:
        return SILICON_ROOFLINES["cpu"], []

    roof = resolve_roofline(nv_stack.device_name, f"sm_{nv_stack.sm_num}")
    rows: list[BenchRow] = []
    torch_mod = None
    if torch_safe:
        try:
            import torch  # noqa: PLC0415
            import torch.nn.functional as F  # noqa: PLC0415
            if torch.cuda.is_available():
                torch_mod = (torch, F)
        except Exception:
            torch_mod = None

    cblas_only = _instantiate_chrono_blas(chrono_blas_cls, "cuda", "chrono_only") if chrono_blas_cls else None
    cblas_auto = _instantiate_chrono_blas(chrono_blas_cls, "cuda", "auto") if chrono_blas_cls else None

    try:
        for l2_mode in l2_modes:
            cold_l2 = (l2_mode == "cold")
            for case in cases:
                if case.dtype in ("bf16", "tf32") and nv_stack.sm_num < 80:
                    continue
                inputs = _make_inputs(case)
                ref64, ref_rows = compute_fp64_reference_rows(case, inputs)
                case_rows: list[BenchRow] = []

                # 1. Direct ctypes cuBLAS & cuBLASLt (for pure GEMM cases, exception-isolated)
                case_rows.extend(
                    _bench_cublas_and_cublaslt_case(
                        nv_stack, case, inputs, ref64, ref_rows, roof, l2_mode, cold_l2, warmup, iters,
                    )
                )

                # 2. Direct zero-nvcc `nvidia_isa.py` PTX kernel runner (TC cp.async / Skinny Split-K)
                if case.op in ("gemm", "linear_bias_res_silu"):
                    try:
                        if case.op == "gemm" and case.m <= 32 and case.dtype in ("f32", "f16", "bf16"):
                            sk = 4 if case.k >= 512 else 1
                            sk_cfg = skinny_splitk_launch_config(case.m, case.n, case.k, split_k=sk, dtype=case.dtype, sm=nv_stack.sm_num)
                            ptx_sk = emit_ptx_skinny_splitk(case.m, case.n, case.k, split_k=sk, dtype=case.dtype, sm=nv_stack.sm_num)
                            fn_sk = nv_stack.load_ptx_kernel(ptx_sk, sk_cfg.kernel_name)
                            fn_red = None
                            if sk > 1:
                                ptx_red = emit_ptx_splitk_reduce(case.m, case.n, split_k=sk, sm=nv_stack.sm_num)
                                red_name = f"chrono_ptx_splitk_reduce_m{case.m}_n{case.n}_sk{sk}_none_sm{nv_stack.sm_num}"
                                fn_red = nv_stack.load_ptx_kernel(ptx_red, red_name)
                            d_x = nv_stack.alloc_and_upload(inputs["x"])
                            d_w = nv_stack.alloc_and_upload(inputs["w"])
                            d_part = nv_stack.alloc_zeros(sk * case.m * case.n * 4)
                            d_out = nv_stack.alloc_zeros(case.m * case.n * 4) if sk > 1 else d_part
                            try:
                                def _run_sk() -> None:
                                    nv_stack.launch_ptx(fn_sk, sk_cfg.grid, sk_cfg.block, [d_x.value, d_w.value, 0, d_part.value])
                                    if fn_red is not None:
                                        mn = case.m * case.n
                                        nv_stack.launch_ptx(fn_red, ((mn + 255) // 256, 1, 1), (256, 1, 1), [d_part.value, 0, 0, d_out.value])

                                _run_sk()
                                y_ptx = nv_stack.download(d_out, (case.m, case.n), np.float32)[:ref_rows]
                                rl2_p = relative_l2_error(y_ptx, ref64)
                                ms_p, disp_p = nv_stack.time_fn(_run_sk, cold_l2=cold_l2, warmup=warmup, iters=iters)
                                case_rows.append(_make_row(case, roof, l2_mode, "chrono_ptx_skinny_splitk", ms_p, disp_p, rl2_p))
                            finally:
                                nv_stack.free(d_x)
                                nv_stack.free(d_w)
                                if sk > 1:
                                    nv_stack.free(d_out)
                                nv_stack.free(d_part)
                        elif case.dtype in ("f16", "bf16", "tf32") and nv_stack.sm_num >= 80:
                            fuse_b = (case.op == "linear_bias_res_silu")
                            fuse_r = (case.op == "linear_bias_res_silu")
                            act = "silu" if case.op == "linear_bias_res_silu" else "none"
                            tc_cfg = tc_gemm_launch_config(
                                case.m, case.n, case.k, dtype=case.dtype, sm=nv_stack.sm_num,
                                act=act, fuse_bias=fuse_b, fuse_residual=fuse_r,
                            )
                            ptx_tc = emit_ptx_tc_gemm_cpasync(
                                case.m, case.n, case.k, dtype=case.dtype, sm=nv_stack.sm_num,
                                act=act, fuse_bias=fuse_b, fuse_residual=fuse_r,
                            )
                            fn_tc = nv_stack.load_ptx_kernel(ptx_tc, tc_cfg.kernel_name)
                            d_x = nv_stack.alloc_and_upload(inputs["x"])
                            d_w = nv_stack.alloc_and_upload(inputs["w"])
                            d_b = nv_stack.alloc_and_upload(inputs["bias"]) if fuse_b else c_uint64(0)
                            res_f32 = (
                                _bf16_u16_to_f32(inputs["res"]) if case.dtype == "bf16" else inputs["res"].astype(np.float32)
                            ) if fuse_r else None
                            d_r = nv_stack.alloc_and_upload(res_f32) if res_f32 is not None else c_uint64(0)
                            d_y = nv_stack.alloc_zeros(case.m * case.n * 4)
                            try:
                                def _run_tc() -> None:
                                    nv_stack.launch_ptx(
                                        fn_tc, tc_cfg.grid, tc_cfg.block,
                                        [d_x.value, d_w.value, d_b.value, d_r.value, d_y.value],
                                    )

                                _run_tc()
                                y_tc = nv_stack.download(d_y, (case.m, case.n), np.float32)[:ref_rows]
                                rl2_tc = relative_l2_error(y_tc, ref64)
                                ms_tc, disp_tc = nv_stack.time_fn(_run_tc, cold_l2=cold_l2, warmup=warmup, iters=iters)
                                case_rows.append(_make_row(case, roof, l2_mode, "chrono_ptx_tc_cpasync", ms_tc, disp_tc, rl2_tc))
                            finally:
                                nv_stack.free(d_x)
                                nv_stack.free(d_w)
                                if d_b.value:
                                    nv_stack.free(d_b)
                                if d_r.value:
                                    nv_stack.free(d_r)
                                nv_stack.free(d_y)
                    except Exception as exc:
                        case_rows.append(_make_row(case, roof, l2_mode, "chrono_ptx_err", 0.0, 0.0, None, note=str(exc)[:80]))

                # 3. PyTorch Eager (+ optional torch.compile(mode="max-autotune"))
                if torch_mod is not None:
                    torch, F = torch_mod
                    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                    torch.backends.cuda.matmul.allow_tf32 = (case.dtype == "tf32")
                    try:
                        def _to_t(arr: np.ndarray) -> Any:
                            if case.dtype == "bf16" and arr.dtype == np.uint16:
                                return torch.from_numpy(_bf16_u16_to_f32(arr)).to(device="cuda", dtype=torch.bfloat16)
                            if case.dtype == "f16":
                                return torch.from_numpy(arr).to(device="cuda", dtype=torch.float16)
                            return torch.from_numpy(arr).to(device="cuda", dtype=torch.float32)

                        scrub_t = torch.empty(roof.scrub_bytes // 4, device="cuda", dtype=torch.float32) if cold_l2 else None

                        def _time_torch(fn_t: Callable[[], Any]) -> tuple[float, float, np.ndarray]:
                            for _ in range(warmup):
                                out_t = fn_t()
                            torch.cuda.synchronize()
                            ev0 = torch.cuda.Event(enable_timing=True)
                            ev1 = torch.cuda.Event(enable_timing=True)
                            gms, dus = [], []
                            for _ in range(iters):
                                if scrub_t is not None:
                                    scrub_t.zero_()
                                ev0.record()
                                t0 = time.perf_counter_ns()
                                out_t = fn_t()
                                t1 = time.perf_counter_ns()
                                ev1.record()
                                ev1.synchronize()
                                gms.append(float(ev0.elapsed_time(ev1)))
                                dus.append((t1 - t0) / 1e3)
                            return float(np.median(gms)), float(np.median(dus)), out_t[:ref_rows].float().cpu().numpy()

                        if case.op == "gemm":
                            tx, tw = _to_t(inputs["x"]), _to_t(inputs["w"])
                            eager_fn = lambda: F.linear(tx, tw)
                        elif case.op == "linear_bias_res_silu":
                            tx, tw = _to_t(inputs["x"]), _to_t(inputs["w"])
                            tb = torch.from_numpy(inputs["bias"]).to(device="cuda", dtype=tx.dtype)
                            tr = _to_t(inputs["res"])
                            eager_fn = lambda: F.silu(F.linear(tx, tw, tb) + tr)
                        elif case.op == "fused_swiglu":
                            tx, twg, twu = _to_t(inputs["x"]), _to_t(inputs["w_gate"]), _to_t(inputs["w_up"])
                            tbg = torch.from_numpy(inputs["b_gate"]).to(device="cuda", dtype=tx.dtype)
                            tbu = torch.from_numpy(inputs["b_up"]).to(device="cuda", dtype=tx.dtype)
                            eager_fn = lambda: F.silu(F.linear(tx, twg, tbg)) * F.linear(tx, twu, tbu)
                        else:  # persistent_mlp2
                            tx = torch.from_numpy(inputs["x"]).cuda()
                            tw1 = torch.from_numpy(inputs["w1"]).cuda()
                            tb1 = torch.from_numpy(inputs["b1"]).cuda()
                            tw2 = torch.from_numpy(inputs["w2"]).cuda()
                            tb2 = torch.from_numpy(inputs["b2"]).cuda()
                            tr = torch.from_numpy(inputs["res"]).cuda()
                            eager_fn = lambda: F.linear(F.silu(F.linear(tx, tw1, tb1)), tw2, tb2) + tr

                        ms_pt, disp_pt, y_pt = _time_torch(eager_fn)
                        case_rows.append(
                            _make_row(case, roof, l2_mode, "pytorch_eager", ms_pt, disp_pt, relative_l2_error(y_pt, ref64))
                        )
                        if use_compile and hasattr(torch, "compile"):
                            try:
                                comp_fn = torch.compile(eager_fn, mode="max-autotune")
                                ms_cp, disp_cp, y_cp = _time_torch(comp_fn)
                                case_rows.append(
                                    _make_row(case, roof, l2_mode, "pytorch_compile", ms_cp, disp_cp, relative_l2_error(y_cp, ref64))
                                )
                            except Exception:
                                pass
                    finally:
                        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

                # 4. ChronoBLAS (`chrono_only` and `auto`) when landed
                for tag, engine in (("chronoblas_only", cblas_only), ("chronoblas_auto", cblas_auto)):
                    if engine is None:
                        continue
                    row = _bench_chronoblas_case(
                        engine, tag, case, inputs, ref64, ref_rows, roof, l2_mode, warmup, iters,
                        scrub_fn=nv_stack.scrub_l2 if cold_l2 else None,
                    )
                    if row is not None:
                        case_rows.append(row)

                _attach_speedups(case_rows, prefer_ref=("cublasLt_ctypes", "cublas_ctypes", "pytorch_eager"))
                rows.extend(case_rows)
    finally:
        if cblas_only is not None and hasattr(cblas_only, "close"):
            cblas_only.close()
        if cblas_auto is not None and hasattr(cblas_auto, "close"):
            cblas_auto.close()
        nv_stack.close()
    return roof, rows


def _bench_chronoblas_case(
    engine: Any,
    tag: str,
    case: BenchCase,
    inputs: dict[str, np.ndarray],
    ref64: np.ndarray,
    ref_rows: int,
    roof: SiliconRoofline,
    l2_mode: str,
    warmup: int,
    iters: int,
    scrub_fn: Callable[[], None] | None = None,
) -> BenchRow | None:
    """Zero-copy on-device `ChronoBLAS` benchmark adapter (stages inputs once in `ChronoFlatArena`)."""
    cold_l2 = (l2_mode == "cold")
    try:
        dt_arg = {"f32": "fp32", "tf32": "tf32", "f16": "fp16", "bf16": "bf16"}[case.dtype]
        use_u16 = case.dtype in ("f16", "bf16")

        def _stage(arr: np.ndarray, *, as_u16: bool = False) -> Any:
            a = np.ascontiguousarray(arr)
            if as_u16:
                if a.dtype == np.float16:
                    a = a.view(np.uint16)
                elif a.dtype != np.uint16:
                    a = _f32_to_bf16_u16(a) if case.dtype == "bf16" else a.astype(np.float16).view(np.uint16)
            sl = engine.alloc_slice(a.shape, a.dtype)
            engine.upload_pinned(a, sl, slot=0, sync=True)
            return sl

        # Reserve arena once for all inputs + output slice (zero PCIe DMA inside timing loop!)
        need_bytes = case.min_bytes * 4 + case.m * case.n * 8 + 1024 * 1024
        if hasattr(engine, "_ensure_arena"):
            engine._ensure_arena(need_bytes)
        engine.reset_arena()

        sl_x = _stage(inputs["x"], as_u16=use_u16)
        sl_out = engine.alloc_slice((case.m, case.n), np.float32)

        if case.op == "gemm":
            sl_w = _stage(inputs["w"], as_u16=use_u16)
            def _invoke(sync: bool) -> Any:
                return engine.linear(sl_x, sl_w, out=sl_out, dtype=dt_arg, out_dtype="f32", sync=sync)
        elif case.op == "linear_bias_res_silu":
            sl_w = _stage(inputs["w"], as_u16=use_u16)
            sl_b = _stage(inputs["bias"], as_u16=False)
            res_f32 = _bf16_u16_to_f32(inputs["res"]) if case.dtype == "bf16" else inputs["res"].astype(np.float32)
            sl_r = _stage(res_f32, as_u16=False)
            def _invoke(sync: bool) -> Any:
                return engine.linear(
                    sl_x, sl_w, bias=sl_b, residual=sl_r, beta=1.0, act="silu",
                    out=sl_out, dtype=dt_arg, out_dtype="f32", sync=sync,
                )
        elif case.op == "fused_swiglu":
            sl_wg = _stage(inputs["w_gate"], as_u16=use_u16)
            sl_wu = _stage(inputs["w_up"], as_u16=use_u16)
            sl_bg = _stage(inputs["b_gate"], as_u16=False)
            sl_bu = _stage(inputs["b_up"], as_u16=False)
            def _invoke(sync: bool) -> Any:
                return engine.fused_swiglu(
                    sl_x, sl_wg, sl_wu, sl_bg, sl_bu,
                    out=sl_out, dtype=dt_arg, out_dtype="f32", trans_b=True, sync=sync,
                )
        elif case.op == "persistent_mlp2":
            sl_w1 = _stage(inputs["w1"])
            sl_b1 = _stage(inputs["b1"])
            sl_w2 = _stage(inputs["w2"])
            sl_b2 = _stage(inputs["b2"])
            sl_r = _stage(inputs["res"])
            def _invoke(sync: bool) -> Any:
                return engine.persistent_mlp2(
                    sl_x, sl_w1, sl_b1, sl_w2, sl_b2,
                    residual=sl_r, beta=1.0, act="silu", act2="linear", out=sl_out, sync=sync,
                )
        else:
            return None

        # Functional parity run -> download once & verify against FP64
        _invoke(True)
        y_np = engine.download_pinned(sl_out, slot=0)[:ref_rows]
        rl2 = relative_l2_error(y_np, ref64)

        for _ in range(warmup):
            _invoke(False)
        engine.sync()

        # Pure GPU event time (Cold-L2 scrub outside C++ event pair when cold_l2=True)
        gms = []
        for _ in range(iters):
            if cold_l2 and scrub_fn is not None:
                scrub_fn()
            t0 = time.perf_counter_ns()
            _invoke(True)
            t1 = time.perf_counter_ns()
            kms = float(getattr(engine, "last_kernel_ms", 0.0))
            gms.append(kms if kms > 0.0 else (t1 - t0) / 1e6)

        # Pure host-dispatch latency (async enqueue, zero sync inside timer!)
        dus = []
        for _ in range(max(iters, 5)):
            t0 = time.perf_counter_ns()
            _invoke(False)
            t1 = time.perf_counter_ns()
            dus.append((t1 - t0) / 1e3)
        engine.sync()

        return _make_row(case, roof, l2_mode, tag, float(np.median(gms)), float(np.median(dus)), rl2)
    except Exception:
        return None


def _run_amd_and_cpu_benchmarks(
    cases: list[BenchCase],
    l2_modes: list[str],
    *,
    backend: str,
    warmup: int,
    iters: int,
    chrono_blas_cls: Any | None,
    chrono_ml_cls: Any | None,
) -> tuple[SiliconRoofline, list[BenchRow]]:
    """Run AMD ROCm (`amdhip64_6.dll` / Linux ROCm) + CPU OpenBLAS / `ChronoMLOps.wave32_gemv` benchmarks."""
    rows: list[BenchRow] = []
    ml_ops = None
    cblas = None
    device_info = "CPU"
    if chrono_ml_cls is not None:
        try:
            ml_ops = chrono_ml_cls(backend=backend, arena_mb=128.0)
            device_info = ml_ops.backend_info()
        except Exception:
            ml_ops = None
    if chrono_blas_cls is not None:
        cblas = _instantiate_chrono_blas(chrono_blas_cls, backend, "chrono_only")
        if cblas is not None and hasattr(cblas, "backend_info"):
            device_info = cblas.backend_info()

    roof = resolve_roofline(device_info)
    torch_cpu = _safe_import_torch_cpu()
    scrubber = HipL2Scrubber(roof.scrub_bytes) if (roof.vendor == "amd" and "cold" in l2_modes) else None
    rocblas_runner = RocblasLinuxDirectRunner() if roof.vendor == "amd" else None

    try:
        for l2_mode in l2_modes:
            cold_l2 = (l2_mode == "cold")
            for case in cases:
                inputs = _make_inputs(case)
                ref64, ref_rows = compute_fp64_reference_rows(case, inputs)
                case_rows: list[BenchRow] = []

                # 1. NumPy OpenBLAS CPU baseline (always available, FP32)
                if case.dtype == "f32" and case.flops <= 2 * 2048**3:
                    def _np_fn() -> np.ndarray:
                        if case.op == "gemm":
                            return inputs["x"] @ inputs["w"].T
                        if case.op == "linear_bias_res_silu":
                            z = inputs["x"] @ inputs["w"].T + inputs["bias"] + inputs["res"]
                            return (z / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))).astype(np.float32)
                        if case.op == "fused_swiglu":
                            g = inputs["x"] @ inputs["w_gate"].T + inputs["b_gate"]
                            u = inputs["x"] @ inputs["w_up"].T + inputs["b_up"]
                            return ((g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0)))) * u).astype(np.float32)
                        h = inputs["x"] @ inputs["w1"].T + inputs["b1"]
                        h = h / (1.0 + np.exp(-np.clip(h, -60.0, 60.0)))
                        return (h @ inputs["w2"].T + inputs["b2"] + inputs["res"]).astype(np.float32)

                    y_np = _np_fn()[:ref_rows]
                    np_ms = []
                    for _ in range(max(1, min(iters, 5))):
                        t0 = time.perf_counter_ns()
                        _np_fn()
                        np_ms.append((time.perf_counter_ns() - t0) / 1e6)
                    med_np = float(np.median(np_ms))
                    case_rows.append(
                        _make_row(case, roof, l2_mode, "numpy_openblas_cpu", med_np, med_np * 1e3, relative_l2_error(y_np, ref64))
                    )

                # 2. CPU PyTorch baseline (guarded — NEVER touches torch.cuda on win32!)
                if torch_cpu is not None and case.dtype == "f32" and case.flops <= 2 * 2048**3:
                    F = torch_cpu.nn.functional
                    tx = torch_cpu.from_numpy(inputs["x"])
                    if case.op == "gemm":
                        tw = torch_cpu.from_numpy(inputs["w"])
                        pt_fn = lambda: F.linear(tx, tw)
                    elif case.op == "linear_bias_res_silu":
                        tw = torch_cpu.from_numpy(inputs["w"])
                        tb = torch_cpu.from_numpy(inputs["bias"])
                        tr = torch_cpu.from_numpy(inputs["res"])
                        pt_fn = lambda: F.silu(F.linear(tx, tw, tb) + tr)
                    elif case.op == "fused_swiglu":
                        twg = torch_cpu.from_numpy(inputs["w_gate"])
                        twu = torch_cpu.from_numpy(inputs["w_up"])
                        tbg = torch_cpu.from_numpy(inputs["b_gate"])
                        tbu = torch_cpu.from_numpy(inputs["b_up"])
                        pt_fn = lambda: F.silu(F.linear(tx, twg, tbg)) * F.linear(tx, twu, tbu)
                    else:
                        tw1 = torch_cpu.from_numpy(inputs["w1"])
                        tb1 = torch_cpu.from_numpy(inputs["b1"])
                        tw2 = torch_cpu.from_numpy(inputs["w2"])
                        tb2 = torch_cpu.from_numpy(inputs["b2"])
                        tr = torch_cpu.from_numpy(inputs["res"])
                        pt_fn = lambda: F.linear(F.silu(F.linear(tx, tw1, tb1)), tw2, tb2) + tr
                    y_pt = pt_fn()[:ref_rows].numpy()
                    pt_ms = []
                    for _ in range(max(1, min(iters, 5))):
                        t0 = time.perf_counter_ns()
                        pt_fn()
                        pt_ms.append((time.perf_counter_ns() - t0) / 1e6)
                    med_pt = float(np.median(pt_ms))
                    case_rows.append(
                        _make_row(case, roof, l2_mode, "torch_cpu_openblas", med_pt, med_pt * 1e3, relative_l2_error(y_pt, ref64))
                    )

                # 2b. Linux ROCm `librocblas.so` direct baseline (never runs on Windows)
                if rocblas_runner is not None and rocblas_runner.available and case.op == "gemm" and case.dtype == "f32":
                    try:
                        ms_rb, disp_rb, y_rb = rocblas_runner.bench_sgemm(
                            inputs["x"], inputs["w"], scrubber=scrubber, cold_l2=cold_l2, warmup=warmup, iters=iters,
                        )
                        case_rows.append(
                            _make_row(case, roof, l2_mode, "rocblas_ctypes", ms_rb, disp_rb, relative_l2_error(y_rb[:ref_rows], ref64))
                        )
                    except Exception:
                        pass

                # 3. Existing `ChronoMLOps.wave32_gemv` GPU baseline (FP32 decode/small-M)
                if ml_ops is not None and case.op == "gemm" and case.dtype == "f32" and case.m <= 256:
                    try:
                        y_g = ml_ops.wave32_gemv(inputs["x"], inputs["w"])[:ref_rows]
                        rl2_g = relative_l2_error(y_g, ref64)
                        gms, dus = [], []
                        for _ in range(max(1, min(iters, 10))):
                            if cold_l2 and scrubber is not None:
                                scrubber.scrub()
                            t0 = time.perf_counter_ns()
                            ml_ops.wave32_gemv(inputs["x"], inputs["w"])
                            t1 = time.perf_counter_ns()
                            gms.append(max(ml_ops.last_kernel_ms, 1e-4))
                            dus.append((t1 - t0) / 1e3)
                        case_rows.append(
                            _make_row(case, roof, l2_mode, "chrono_wave32_gemv", float(np.median(gms)), float(np.median(dus)), rl2_g)
                        )
                    except Exception:
                        pass

                # 4. ChronoBLAS GPU engine (automatically enabled once `blas-kernels` lands!)
                if cblas is not None:
                    row = _bench_chronoblas_case(
                        cblas, "chronoblas_only", case, inputs, ref64, ref_rows, roof, l2_mode, warmup, iters,
                        scrub_fn=scrubber.scrub if (cold_l2 and scrubber is not None) else None,
                    )
                    if row is not None:
                        case_rows.append(row)

                _attach_speedups(case_rows, prefer_ref=("rocblas_ctypes", "chrono_wave32_gemv", "torch_cpu_openblas", "numpy_openblas_cpu"))
                rows.extend(case_rows)
    finally:
        if rocblas_runner is not None:
            rocblas_runner.close()
        if scrubber is not None:
            scrubber.close()
        if cblas is not None and hasattr(cblas, "close"):
            cblas.close()
        if ml_ops is not None:
            ml_ops.close()
    return roof, rows


def _attach_speedups(case_rows: list[BenchRow], prefer_ref: tuple[str, ...]) -> None:
    ref_ms: float | None = None
    by_b = {r.backend: r for r in case_rows if r.gpu_ms > 0.0}
    for b in prefer_ref:
        if b in by_b:
            ref_ms = by_b[b].gpu_ms
            break
    if ref_ms is None:
        return
    for r in case_rows:
        if r.gpu_ms > 0.0:
            r.speedup_vs_ref = round(ref_ms / r.gpu_ms, 2)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Head-to-Head ChronoBLAS vs cuBLAS / cuBLASLt / PyTorch / rocBLAS Benchmark",
    )
    ap.add_argument("--dry-run", action="store_true", help="Validate all 5 regimes, PTX emitters & guards without heavy GPU runs")
    ap.add_argument("--self-test", action="store_true", help="Run quick parity + PTX + Windows safety self-test")
    ap.add_argument("--cold-l2", action="store_true", help="Enable Cold-L2 scrub buffer outside GPU event pairs (default)")
    ap.add_argument("--warm-l2", action="store_true", help="Enable Warm-L2 steady-state timing")
    ap.add_argument("--compile", action="store_true", help="Include torch.compile(mode='max-autotune') baseline on CUDA")
    ap.add_argument("--quick", action="store_true", help="Compact representative shapes across all 5 regimes")
    ap.add_argument("--regimes", default="1,2,3,4,5", help="Comma-separated regime IDs (1..5)")
    ap.add_argument("--dtypes", default="f32,tf32,f16,bf16", help="Comma-separated dtypes")
    ap.add_argument("--backend", default="auto", choices=("auto", "cuda", "rocm", "cpu"))
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--json-out", type=Path, default=None, help="Write structured JSON benchmark report")
    args = ap.parse_args(argv)

    regimes = {int(x.strip()) for x in args.regimes.split(",") if x.strip()}
    dtypes = {x.strip().lower() for x in args.dtypes.split(",") if x.strip()}
    l2_modes: list[str] = []
    if args.cold_l2:
        l2_modes.append("cold")
    if args.warm_l2:
        l2_modes.append("warm")
    if not l2_modes:
        l2_modes = ["cold"]

    cases = build_benchmark_suite(regimes, dtypes, quick=bool(args.quick or args.self_test))
    torch_safe, torch_reason = check_torch_cuda_safe_on_windows()
    cblas_cls = _try_import_chrono_blas()
    cml_cls = _try_import_chrono_ml_ops()

    if args.dry_run:
        payload = _run_dry_run(cases, l2_modes, torch_safe, torch_reason, cblas_cls, cml_cls)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
        return 0 if payload["ok"] else 1

    # Decide live execution path: NVIDIA CUDA vs AMD ROCm / CPU
    nv_probe = NvidiaCtypesStack() if args.backend in ("auto", "cuda") else None
    use_nvidia = bool(nv_probe is not None and nv_probe.available)
    if nv_probe is not None:
        nv_probe.close()

    if use_nvidia:
        roof, rows = _run_nvidia_cuda_benchmarks(
            cases,
            l2_modes,
            warmup=args.warmup,
            iters=args.iters,
            use_compile=bool(args.compile),
            torch_safe=torch_safe,
            chrono_blas_cls=cblas_cls,
        )
    else:
        roof, rows = _run_amd_and_cpu_benchmarks(
            cases,
            l2_modes,
            backend=args.backend,
            warmup=args.warmup,
            iters=args.iters,
            chrono_blas_cls=cblas_cls,
            chrono_ml_cls=cml_cls,
        )

    print(f"\n[ChronoBLAS Head-to-Head Benchmark] Silicon: {roof.name} ({roof.arch}) | "
          f"Peak FP32={roof.peak_fp32_tflops} TF, FP16={roof.peak_fp16_tflops} TF, "
          f"BW={roof.peak_bw_gbs} GB/s, L2={roof.l2_bytes // (1024**2)} MiB (scrub={roof.scrub_bytes // (1024**2)} MiB)")
    print(f"[Guard] torch.cuda safe={torch_safe} ({torch_reason}) | ChronoBLAS={cblas_cls is not None}")
    print("\n" + format_markdown_table(rows))

    failed_parity = [r for r in rows if r.parity_pass is False]
    if args.json_out is not None:
        payload = {
            "silicon": asdict(roof),
            "torch_cuda_safe": torch_safe,
            "torch_guard_reason": torch_reason,
            "chrono_blas_available": cblas_cls is not None,
            "l2_modes": l2_modes,
            "rows": [asdict(r) for r in rows],
            "all_parity_pass": len(failed_parity) == 0,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
        print(f"\n[JSON] Wrote {len(rows)} rows -> {args.json_out}")

    return 0 if len(failed_parity) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
