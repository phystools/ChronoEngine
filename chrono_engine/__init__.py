"""ChronoEngine — Bare-Metal Multi-Vendor Zero-Copy GPU Compute & ML/AI Engine.

The pure, physics-free compute core behind `phystools/Chrono` (MITNC-1.0):
  - `ChronoMLOps`: 23 single-pass & linearized zero-spill CUDA/ROCm/Metal ML/AI kernels
    (8-row/CTA Wave32 small-D norms & dwconv1d_ln, O(1) stateful & O(log T) multi-CTA
    linear scan, O(N+K) GPU radix bucketing, O(log N) Blelloch prefix scan, zero-BLAS Wave32 GEMV)
  - `ChronoVM` v2: LDS-hoisted single-launch persistent GPU bytecode mega-kernel (`0 us` inter-op dispatch)
  - `Chrono-ASM` (`chrono_engine.isa`): zero-compiler pure-Python RDNA2 binary `.hsaco`
    encoder (6 ML kernels, 0 B spills), clean-room O(N) NVIDIA PTX -> RDNA2 Wave32 cross-ISA
    compiler (2D/3D grids, loops, lazy lgkmcnt, -60% VGPRs), CUDA 12.9 `sm_75..sm_120` SASS/PTX
    opcode probe & silicon-tuned PTX 8.x emitters (`0 B` spills)
  - `ChronoHybridAutogradBridge`: flat-arena GPU backbone <-> PyTorch autograd head bridge
  - `DualGpuPipeline`, `AsyncLayerPipeline`, `PinnedRingPrefetcher`, `MemmapFP16Bank`,
    `check_wddm_vram_budget`, `safe_cuda_available`
  - `ChronoDropInShim` (lock-free pure-compute CUDA Driver + Runtime + HIP C-ABI drop-in
    with CUDA Graph capture/replay, direct PTX loading on AMD GPUs, and zero-dependency
    C++ ELF64 `.hsaco` KFD loader — zero graphics rendering APIs)
  - `verify_against_torch` & `run_ml_selftest`: one-line forward/backward gradcheck & parity

Zero hard `torch` import at module load time.
"""

from __future__ import annotations

from . import isa
from .blas import ChronoBLAS
from .autotune import (
    GemmTileConfig,
    GpuProfile,
    detect_apple_gpu_family,
    detect_gpu_profile,
    gemm_autotune_cache_path,
    get_recommended_gemm_tile,
    has_fast_fp64,
    load_gemm_autotune_cache,
    resolve_cuda_ptx_fallback_arch,
    resolve_gpu_module,
    save_gemm_autotune_cache,
    shared_lib_path,
)
from .build_cli import build_native, detect_build_backend
from .dropin import (
    ChronoDropInShim,
    HsacoElfInfo,
    probe_linux_baremetal,
    probe_vulkan_compute,
    run_vulkan_compute_selftest,
)
from .hybrid_bridge import ChronoHybridAutogradBridge, HybridStepStats, safe_softplus
from .isa import (
    AmdgpuIsaRunner,
    Rdna2Assembler,
    emit_ptx_module,
    emit_rdna2_ml_suite_hsaco,
    emit_rdna2_suite_hsaco,
    translate_ptx_to_rdna2_hsaco,
)
from .ml_ops import (
    ChronoArenaSlice,
    ChronoMLOps,
    ref_attention_pool,
    ref_bias_act,
    ref_bias_act_bwd,
    ref_dwconv1d_ln,
    ref_hcd_full_pass,
    ref_kron_fwht64,
    ref_linear_scan,
    ref_linear_scan_bwd,
    ref_linear_scan_stateful,
    ref_eval_linear_scan_sequence,
    ref_prefix_scan_u32,
    ref_radix_bucket,
    ref_residual_layernorm,
    ref_residual_rmsnorm,
    ref_scale_orient_1pass,
    ref_unpack_bitplane_bf16,
    ref_unpack_bitplane_fwht64_bf16,
    ref_unperm_bitpack,
    ref_wave32_gemv,
)
from .pipeline import (
    AsyncLayerPipeline,
    DualGpuPipeline,
    MemmapFP16Bank,
    PinnedRingPrefetcher,
    WddmSafetyReport,
    WddmVramBudgetReport,
    check_wddm_directml_safety,
    check_wddm_vram_budget,
    ensure_contiguous,
    safe_cuda_available,
)
from .verify import ParityReport, run_ml_selftest, verify_against_torch
from .vm import (
    ChronoVM,
    VmOpCode,
    VmProgram,
    VmRefArena,
    VmSlice,
    cvm_native_available,
    run_vm_program_ref,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AmdgpuIsaRunner",
    "AsyncLayerPipeline",
    "ChronoArenaSlice",
    "ChronoBLAS",
    "ChronoDropInShim",
    "ChronoHybridAutogradBridge",
    "ChronoMLOps",
    "ChronoVM",
    "DualGpuPipeline",
    "GemmTileConfig",
    "GpuProfile",
    "HsacoElfInfo",
    "HybridStepStats",
    "MemmapFP16Bank",
    "ParityReport",
    "PinnedRingPrefetcher",
    "Rdna2Assembler",
    "VmOpCode",
    "VmProgram",
    "VmRefArena",
    "VmSlice",
    "WddmSafetyReport",
    "WddmVramBudgetReport",
    "build_native",
    "check_wddm_directml_safety",
    "check_wddm_vram_budget",
    "cvm_native_available",
    "detect_apple_gpu_family",
    "detect_build_backend",
    "detect_gpu_profile",
    "emit_ptx_module",
    "emit_rdna2_ml_suite_hsaco",
    "emit_rdna2_suite_hsaco",
    "ensure_contiguous",
    "gemm_autotune_cache_path",
    "get_recommended_gemm_tile",
    "has_fast_fp64",
    "isa",
    "load_gemm_autotune_cache",
    "probe_linux_baremetal",
    "probe_vulkan_compute",
    "ref_attention_pool",
    "ref_bias_act",
    "ref_bias_act_bwd",
    "ref_dwconv1d_ln",
    "ref_hcd_full_pass",
    "ref_kron_fwht64",
    "ref_eval_linear_scan_sequence",
    "ref_linear_scan",
    "ref_linear_scan_bwd",
    "ref_linear_scan_stateful",
    "ref_prefix_scan_u32",
    "ref_radix_bucket",
    "ref_residual_layernorm",
    "ref_residual_rmsnorm",
    "ref_scale_orient_1pass",
    "ref_unpack_bitplane_bf16",
    "ref_unpack_bitplane_fwht64_bf16",
    "ref_unperm_bitpack",
    "ref_wave32_gemv",
    "resolve_cuda_ptx_fallback_arch",
    "resolve_gpu_module",
    "run_ml_selftest",
    "run_vm_program_ref",
    "run_vulkan_compute_selftest",
    "safe_cuda_available",
    "safe_softplus",
    "save_gemm_autotune_cache",
    "shared_lib_path",
    "translate_ptx_to_rdna2_hsaco",
    "verify_against_torch",
]
