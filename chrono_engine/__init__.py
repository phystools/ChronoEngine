"""ChronoEngine — Bare-Metal Multi-Vendor Zero-Copy GPU Compute & ML/AI Engine.

The pure, physics-free compute core behind `phystools/Chrono` (MITNC-1.0):
  - `ChronoMLOps`: 12 single-pass, minimal-R/W, zero-spill CUDA/ROCm/Metal ML/AI kernels
  - `ChronoVM`: single-launch persistent GPU bytecode mega-kernel (`0 us` inter-op dispatch)
  - `Chrono-ASM` (`chrono_engine.isa`): zero-compiler pure-Python RDNA2 binary `.hsaco`
    encoder, 8-arch hand-scheduled AMDGPU ASM (`llvm-mc`), and direct NVIDIA PTX 8.x emitter
  - `ChronoHybridAutogradBridge`: flat-arena GPU backbone <-> PyTorch autograd head bridge
  - `DualGpuPipeline`, `AsyncLayerPipeline`, `PinnedRingPrefetcher`, `MemmapFP16Bank`
  - `ChronoDropInShim` (`256.5 KB` CUDA/HIP drop-in C-ABI), Vulkan 1.4 compute queues,
    Linux `/dev/kfd` AQL & `/dev/nvidia*` QMD headers, and read-only Windows WDDM inspector
  - `verify_against_torch` & `run_ml_selftest`: one-line forward/backward gradcheck & parity

Zero hard `torch` import at module load time.
"""

from __future__ import annotations

from . import isa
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
    probe_linux_baremetal,
    probe_vulkan_compute,
    run_vulkan_compute_selftest,
)
from .hybrid_bridge import ChronoHybridAutogradBridge, HybridStepStats, safe_softplus
from .isa import (
    AmdgpuIsaRunner,
    Rdna2Assembler,
    emit_ptx_module,
    emit_rdna2_suite_hsaco,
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
    ref_residual_layernorm,
    ref_residual_rmsnorm,
    ref_scale_orient_1pass,
    ref_unpack_bitplane_bf16,
    ref_unperm_bitpack,
)
from .pipeline import (
    AsyncLayerPipeline,
    DualGpuPipeline,
    MemmapFP16Bank,
    PinnedRingPrefetcher,
    WddmSafetyReport,
    check_wddm_directml_safety,
    ensure_contiguous,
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

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AmdgpuIsaRunner",
    "AsyncLayerPipeline",
    "ChronoArenaSlice",
    "ChronoDropInShim",
    "ChronoHybridAutogradBridge",
    "ChronoMLOps",
    "ChronoVM",
    "DualGpuPipeline",
    "GemmTileConfig",
    "GpuProfile",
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
    "build_native",
    "check_wddm_directml_safety",
    "cvm_native_available",
    "detect_apple_gpu_family",
    "detect_build_backend",
    "detect_gpu_profile",
    "emit_ptx_module",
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
    "ref_residual_layernorm",
    "ref_residual_rmsnorm",
    "ref_scale_orient_1pass",
    "ref_unpack_bitplane_bf16",
    "ref_unperm_bitpack",
    "resolve_cuda_ptx_fallback_arch",
    "resolve_gpu_module",
    "run_ml_selftest",
    "run_vm_program_ref",
    "run_vulkan_compute_selftest",
    "safe_softplus",
    "save_gemm_autotune_cache",
    "shared_lib_path",
    "verify_against_torch",
]
