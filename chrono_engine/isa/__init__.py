"""Chrono-ASM: Pure-ISA Machine-Code, AMDGPU Assembly, and Direct PTX Emitters.

License: MITNC-1.0 (Chrono Project).

Modules:
  - `rdna2_encoder`: 100% pure-Python RDNA2 (`gfx1032`) binary machine-code
    assembler + ELF64 `.hsaco` + AMDGPU MsgPack v3 metadata emitter with zero
    external compiler dependencies.
  - `amdgpu_asm`: Hand-scheduled AMDGPU `.s` -> `llvm-mc` + `ld.lld` -> `.hsaco`
    emitter (RDNA2/3/4 & CDNA) plus direct ctypes `amdhip64_6.dll` in-memory
    runner (`AmdgpuIsaRunner`).
  - `ptx_asm`: Direct NVIDIA PTX 8.x (`sm_75..sm_120`, zero `nvcc`) emitter and
    structural PTX syntax/ABI validator.
  - `ptx_emitter`: Silicon-tuned NVIDIA PTX 8.x ML/AI microkernel emitters
    (`linear_scan`, `radix_hist`, `wave32_gemv`, `unpack_bf16_prmt`, `mma_m16n8k16_f16_f32`).
  - `nvidia_sass_probe`: Primary-source verified CUDA 12.9 (`sm_75..sm_120`)
    PTX -> SASS opcode tuning tables and offline `ptxas`/`cuobjdump` probe utilities.
"""

from __future__ import annotations

from .amdgpu_asm import (
    AmdgpuAsmSpec,
    AmdgpuIsaRunner,
    assemble_amdgpu_hsaco,
    build_amdgpu_asm_suite_hsaco,
    emit_asm_bias_relu_vec4_f32,
    emit_asm_dot2_gemv_f16,
    emit_asm_fwht64_f32,
    find_rocm_llvm_tools,
    ref_bias_relu_vec4_f32,
    ref_dot2_gemv_f16,
    ref_fwht64_f32,
)
from .nvidia_sass_probe import (
    NVIDIA_SASS_OPCODE_TABLE,
    SUPPORTED_NVIDIA_ARCHS,
    VERIFIED_KERNEL_COMPILE_STATS,
    VERIFIED_TOOLKIT_VERSION,
    NvidiaArchOpcodeProfile,
    NvidiaToolchainInfo,
    PtxasKernelStats,
    SassCompileResult,
    SassOpcodeEntry,
    compile_ptx_to_sass,
    extract_sass_opcodes,
    get_arch_opcode_profile,
    list_supported_nvidia_archs,
    parse_ptxas_stats,
    probe_local_nvidia_toolchain,
)
from .ptx_asm import (
    PtxKernelSpec,
    PtxValidationResult,
    emit_ptx_fwht64_f32,
    emit_ptx_mma_m16n8k16_f16,
    emit_ptx_module,
    emit_ptx_unperm_bitpack_u32,
    emit_ptx_vec_fma_f32,
    validate_ptx_syntax,
)
from .ptx_emitter import (
    emit_ptx_linear_scan_f32,
    emit_ptx_mma_m16n8k16_f16_f32,
    emit_ptx_radix_hist_u32,
    emit_ptx_tuned_module,
    emit_ptx_unpack_bf16_prmt,
    emit_ptx_wave32_gemv_f32,
)
from .ptx_to_rdna2 import (
    PtxEntryIR,
    PtxInsn,
    PtxParam,
    compile_ptx_to_rdna2_specs,
    parse_ptx_entries,
    translate_ptx_to_rdna2_hsaco,
)
from .rdna2_encoder import (
    HsacoBuilder,
    Rdna2Assembler,
    Rdna2KernelArg,
    Rdna2KernelSpec,
    build_rdna2_axpby_relu_spec,
    build_rdna2_fwht64_spec,
    build_rdna2_hsaco,
    build_rdna2_rmsnorm32_spec,
    build_rdna2_silu_spec,
    build_rdna2_unperm_bitpack_spec,
    build_rdna2_vec_fma_spec,
    emit_rdna2_axpby_relu_hsaco,
    emit_rdna2_ml_suite_hsaco,
    emit_rdna2_suite_hsaco,
    emit_rdna2_vec_fma_hsaco,
    encode_msgpack,
    ref_axpby_relu_f32,
    ref_vec_fma_f32,
)

__all__ = [
    # Pure-Python RDNA2 binary encoder & ELF64 HSACO builder
    "HsacoBuilder",
    "Rdna2Assembler",
    "Rdna2KernelArg",
    "Rdna2KernelSpec",
    "build_rdna2_axpby_relu_spec",
    "build_rdna2_fwht64_spec",
    "build_rdna2_hsaco",
    "build_rdna2_rmsnorm32_spec",
    "build_rdna2_silu_spec",
    "build_rdna2_unperm_bitpack_spec",
    "build_rdna2_vec_fma_spec",
    "emit_rdna2_axpby_relu_hsaco",
    "emit_rdna2_ml_suite_hsaco",
    "emit_rdna2_suite_hsaco",
    "emit_rdna2_vec_fma_hsaco",
    "encode_msgpack",
    "ref_axpby_relu_f32",
    "ref_vec_fma_f32",
    # Clean-room NVIDIA PTX -> AMD RDNA2 binary cross-ISA compiler
    "PtxEntryIR",
    "PtxInsn",
    "PtxParam",
    "compile_ptx_to_rdna2_specs",
    "parse_ptx_entries",
    "translate_ptx_to_rdna2_hsaco",
    # AMDGPU Assembly emitter & live HIP6 runner
    "AmdgpuAsmSpec",
    "AmdgpuIsaRunner",
    "assemble_amdgpu_hsaco",
    "build_amdgpu_asm_suite_hsaco",
    "emit_asm_bias_relu_vec4_f32",
    "emit_asm_dot2_gemv_f16",
    "emit_asm_fwht64_f32",
    "find_rocm_llvm_tools",
    "ref_bias_relu_vec4_f32",
    "ref_dot2_gemv_f16",
    "ref_fwht64_f32",
    # Direct NVIDIA PTX 8.x emitter & validator
    "PtxKernelSpec",
    "PtxValidationResult",
    "emit_ptx_fwht64_f32",
    "emit_ptx_linear_scan_f32",
    "emit_ptx_mma_m16n8k16_f16",
    "emit_ptx_mma_m16n8k16_f16_f32",
    "emit_ptx_module",
    "emit_ptx_radix_hist_u32",
    "emit_ptx_tuned_module",
    "emit_ptx_unpack_bf16_prmt",
    "emit_ptx_unperm_bitpack_u32",
    "emit_ptx_vec_fma_f32",
    "emit_ptx_wave32_gemv_f32",
    "validate_ptx_syntax",
    # Primary-source verified NVIDIA SASS probe & SM arch profiles
    "NVIDIA_SASS_OPCODE_TABLE",
    "NvidiaArchOpcodeProfile",
    "NvidiaToolchainInfo",
    "PtxasKernelStats",
    "SUPPORTED_NVIDIA_ARCHS",
    "SassCompileResult",
    "SassOpcodeEntry",
    "VERIFIED_KERNEL_COMPILE_STATS",
    "VERIFIED_TOOLKIT_VERSION",
    "compile_ptx_to_sass",
    "extract_sass_opcodes",
    "get_arch_opcode_profile",
    "list_supported_nvidia_archs",
    "parse_ptxas_stats",
    "probe_local_nvidia_toolchain",
]
