```text
 _________
|_________|
 \:::::::/     C H R O N O   E N G I N E
  \:::::/      Bare-Metal Multi-Vendor GPU Compute Core
   \:::/       Zero-Copy · Single-Pass · Pure-ISA · ChronoVM
    ):(
   / . \       CUDA (sm_75..sm_120) · ROCm · Metal 3/4 · Vulkan 1.4
  / .:. \      Zero Hard PyTorch Dependency · MITNC-1.0
 /:::::::\
|_________|
```

# ChronoEngine

**The standalone bare-metal GPU compute engine behind [`phystools/Chrono`](https://github.com/phystools/Chrono) — zero physics simulator bloat, built from first principles for zero-copy memory arenas, single-pass minimal-R/W fused ML/AI kernels, persistent mega-kernel execution, pure-ISA code generation, and lightweight drop-in runtime execution.**

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Backends: CUDA | ROCm | Metal | Vulkan](https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20Metal%20%7C%20Vulkan-10b981.svg)](#architecture)
[![Kernels: 13/13 Zero-Spill](https://img.shields.io/badge/Compute%20Kernels-13%2F13%20Zero--Spill-6366f1.svg)](#verified-live-silicon-results)
[![Companion Simulator: phystools/Chrono](https://img.shields.io/badge/Physics%20Simulator-phystools%2FChrono-f59e0b.svg)](https://github.com/phystools/Chrono)

---

## Architecture

**ChronoEngine** extracts the pure general-purpose GPU compute stack from `phystools/Chrono` into four tightly integrated, zero-bloat layers (zero hard `torch` import at module load time):

```mermaid
flowchart LR
    PY["Python SDK (chrono_engine)\nZero Hard PyTorch Import"] --> ML["ChronoMLOps\n12 Single-Pass Zero-Copy Kernels\nChronoFlatArena + Pinned Pool"]
    PY --> VM["ChronoVM\nSingle-Launch Persistent\nBytecode Mega-Kernel (96B LDS)"]
    PY --> ASM["Chrono-ASM (chrono_engine.isa)\nPure-Python RDNA2 Binary Encoder\n8-Arch AMDGPU ASM + Direct PTX 8.x"]
    PY --> PIPE["Hybrid & Zero-Stall Pipelines\nChronoHybridAutogradBridge\nDualGpu · AsyncLayer · PinnedRing · MemmapFP16"]
    ML & VM & ASM --> RT["Dynamic Multi-Vendor Runtime (gpu_runtime.hpp)\nCUDA · ROCm (amdhip64_6) · Apple Metal 3/4 · iGPU\nWDDM 250ms Non-Stall Sync · load_module_data"]
    PY --> SHIM["Drop-In & Direct Queues\n256.5 KB CUDA/HIP Shim · Vulkan 1.4 Compute\nLinux /dev/kfd AQL & /dev/nvidia* QMD"]
```

### 1. Single-Pass, Minimal-R/W ML/AI Compute Core (`ChronoMLOps`, 12 Zero-Spill Kernels)
- **Zero-Copy Flat Contiguous VRAM Arena (`ChronoFlatArena`) + Bump-Staged Pinned DMA (`ChronoPinnedStagingPool`):** Accepts raw PyTorch CUDA/ROCm `.data_ptr()` zero-copy, raw arena slices, or NumPy arrays without `2N` per-tensor PCIe sync cliffs.
- **12 Single-Pass Fused Kernels** (`gpu_ml_ops.gpu` + exact 1:1 `metal/gpu_ml_ops.metal` mirror):
  1. `chrono_ml_residual_rmsnorm_f32` — single-pass register-cached (`D <= 1024`) / Kahan streaming (`D > 1024`) `Residual + RMSNorm`
  2. `chrono_ml_residual_layernorm_f32` — single-pass register-cached centered-variance `Residual + LayerNorm`
  3. `chrono_ml_bias_act_f32` & 4. `chrono_ml_bias_act_bwd_f32` — `Bias + GELU / SiLU / SafeSoftplus (x>20 linear tail) / ReLU / ELU` fwd & bwd
  5. `chrono_ml_fused_dwconv1d_ln_f32` — single-pass causal/centered `dwConv1d + Residual + LayerNorm`
  6. `chrono_ml_attention_pool_f32` — Flash-style online-softmax attention pooling (`0` `[B, T]` VRAM allocation)
  7. `chrono_ml_kron_fwht64_f32` — register-resident 6-stage warp-shuffle `FWHT-64` (`0 B` SMEM, orthonormal involution)
  8. `chrono_ml_unperm_bitpack_u32` — single-pass unpermute + zero-atomic hardware warp-ballot 1-bit sign pack
  9. `chrono_ml_unpack_bitplane_bf16_u16` — bit-exact IEEE-754 RNE multi-plane binary unpack to BF16 (no `--use_fast_math`)
  10. `chrono_ml_scale_orient_1pass_f32` — single-pass GPU optimal binary scale + sign orientation
  11. `chrono_ml_hcd_block128_f32` — `16` warps × `4` rows/warp (`64` rows per exact **`32,768 B` FP16 `sH`** tile load, per-batch `h_scale[e]`, uniform `dq != 0` skip, zero-atomic sparse flip log)
  12. `chrono_ml_sparse_delta_update_f32` + C++ full-pass block-loop driver `cml_hcd_full_pass_f32` (`0.000%` error)
- **Precision & Driver Guardrails:** `CHRONO_FAST_FP64` (protects workstation Blackwell `sm_120`, Ada `sm_89`, `sm_86`, and RDNA from 1/64-rate `FP64` stalls), `ChronoKahanAcc`, Windows `250 ms` `SwitchToThread` WDDM non-stall sync + DirectML conflict guard, RDNA2/3/4 `2×` CU normalization, CDNA4 `gfx950`, `hipStreamNonBlocking`/`CU_STREAM_NON_BLOCKING`, first-class `backend="igpu"`, and persistent `~/.cache/chrono/gemm_autotune.json`.

### 2. `ChronoVM` — Single-Launch Persistent GPU Bytecode Mega-Kernel (`chrono_engine/vm.py`)
- Executes chained row-local ML pipelines (`OP_RESIDUAL_ADD`, `OP_RMSNORM`, `OP_LAYERNORM`, `OP_BIAS_ACT`, `OP_FWHT64`, `OP_SCALE_ORIENT`, `OP_AXPBY`, `OP_VEC_FMA`) inside **ONE kernel launch** from a compact 64B/op L2-resident bytecode buffer.
- Deadlock-free across Windows WDDM, Linux CUDA/ROCm, and Apple Metal (`46` VGPR, `96 B` LDS, **`0 B` spills**).

### 3. `Chrono-ASM` — Direct Pure-ISA Machine-Code & PTX Emitters (`chrono_engine/isa/`)
- **Pure-Python RDNA2 (`gfx1032`) Binary Assembler (`rdna2_encoder.py`):** Emits raw RDNA2 machine opcodes + Code Object V5 ELF64 `.hsaco` + MsgPack v3 directly from Python with **zero external compiler binary**, loading directly via `hipModuleLoadData`.
- **Hand-Scheduled AMDGPU ASM (`amdgpu_asm.py`):** Software-pipelined `.s → llvm-mc + ld.lld → .hsaco` (`ds_swizzle_b32` `FWHT-64`, `v_dot2c` GEMV, `dwordx4` `Bias+ReLU`) verified **`0 B` spills across all 8 AMD archs** (`gfx1032, gfx1035, gfx1100, gfx1103, gfx1200, gfx1201, gfx90a, gfx942`).
- **Direct NVIDIA PTX 8.x Emitter (`ptx_asm.py`):** Zero-`nvcc` PTX emitter + validator (`mma.sync.aligned.m16n8k16`, `shfl.sync.bfly.b32`, `vote.sync.ballot.b32`) across `sm_75..sm_120`.

### 4. Drop-In Runtime, Hardware Queues & Zero-Stall Pipelines
- **`chrono_dropin_shim` (`256.5 KB`):** Lightweight C-ABI drop-in exporting standard CUDA Driver API (`cuInit`..`cuLaunchKernel`) and HIP API (`hipInit`..`hipModuleLaunchKernel`) backed by ChronoEngine's runtime.
- **Zero-ROCm/CUDA/DirectML Vulkan 1.4 Compute Queue (`chrono_win_queue.hpp`):** Direct `vulkan-1.dll` compute queue + SPIR-V execution + `winmm.dll` `timeBeginPeriod(1)` scoped timer.
- **Linux Bare-Metal Headers (`chrono_baremetal_linux.hpp`):** Clean-room `/dev/kfd` HSA AQL 64-byte packet ring + MMIO doorbell and `/dev/nvidia*` QMD/GPFIFO descriptors.
- **Zero-Stall Pipelines & Verification:** `ChronoHybridAutogradBridge`, `DualGpuPipeline`, `AsyncLayerPipeline`, `PinnedRingPrefetcher`, `MemmapFP16Bank`, `verify_against_torch`, `run_ml_selftest`, and read-only `win_env_tune.py`.

---

## Verified Live Silicon Results

| Test / Benchmark | Hardware | Verified Result |
|---|---|---|
| **Static ABI & Hygiene Gate (`tests/audit_kernels.py`)** | CUDA / ROCm / Metal | **`13/13`** exact 3-way ABI parity, `0` Metal lambdas, `0` `double` in `.metal`, pure LF, `MITNC-1.0` |
| **Static AMDGPU Spill Audit (`tests/audit_hsaco_spills.py`)** | AMD `gfx1032` | **`13/13` kernels = `0 B` register spills** (`7–81` VGPRs; `hcd_block128` = `32,768 B` LDS; `ChronoVM` = `46` VGPR / `96 B` LDS) |
| **Pure-Python RDNA2 Binary `.hsaco` (Zero Compiler!)** | AMD RX 6800S (`gfx1032`) | `chrono_isa_vec_fma_f32` & `chrono_isa_axpby_relu_f32` (`8` VGPR, `0 B` spill): **`max_abs_diff = 0.0` (bit-exact)** |
| **Hand-Scheduled AMDGPU ASM (8 Targets `gfx1032..gfx942`)** | AMD RX 6800S (`gfx1032`) | `8/8` archs `0 B` spill; `FWHT-64` **`0.0`**, `Bias+ReLU vec4` **`0.0`**, `v_dot2c GEMV` `7.15e-7` |
| **`ChronoVM` Single-Launch 8-Op Pipeline** | AMD RX 6800S (`gfx1032`) | **`0.1352 ms` vs `0.1897 ms` (`1.40×` GPU / `1.37×` wall)**, `max_diff = 0.0` vs 8 separate launches |
| **`ChronoMLOps` 15-Case GPU Selftest** | AMD RX 6800S (`gfx1032`) | **`15/15` PASS** (`kron_fwht64` `0.0`, `pack_diff = 0`, `bf16_bit_diff = 0`, `hcd128 bit_diff = 0`) |
| **`256.5 KB` Drop-In CUDA Driver API on AMD** | AMD RX 6800S (`gfx1032`) | Standard `cuInit`..`cuLaunchKernel` live on RX 6800S: `0.0` ReLU / `< 1e-6` GELU & SiLU |
| **Zero-ROCm/CUDA Vulkan 1.4.315 Compute Queues** | RX 6800S & Radeon 680M | Live SPIR-V dispatch on **dGPU (`0.0` err, `2.29 ms`)** & **iGPU (`0.0` err, `0.93 ms`)** |

---

## Quickstart

```bash
git clone https://github.com/phystools/ChronoEngine.git
cd ChronoEngine
pip install -e .
chrono-engine-build --backend auto
```

```python
import numpy as np
import chrono_engine as ce

# 1. Single-pass zero-copy ML/AI kernels
with ce.ChronoMLOps() as ops:
    x = np.random.randn(16, 256).astype(np.float32)
    res = np.random.randn(16, 256).astype(np.float32)
    y = ops.residual_rmsnorm(x, res)

# 2. Zero-compiler pure-Python RDNA2 binary machine code
hsaco_bytes = ce.emit_rdna2_suite_hsaco()  # Raw ELF64 RDNA2 binary, 0 B spills!

# 3. Single-launch persistent bytecode mega-kernel
with ce.ChronoVM() as vm:
    ...
```

## License

Licensed under **[MITNC-1.0](LICENSE)** (MIT Non-Commercial License 1.0).
For the full GPU rigid-body, soft-body, cloth, and Render2Sim2Real physics simulator powered by ChronoEngine, see **[`phystools/Chrono`](https://github.com/phystools/Chrono)**.
