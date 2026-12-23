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
[![Backends: CUDA | ROCm | Metal | Pure-ISA](https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20Metal%20%7C%20Pure--ISA-10b981.svg)](#architecture)
[![Kernels: 17/17 Zero-Spill](https://img.shields.io/badge/Compute%20Kernels-17%2F17%20Zero--Spill-6366f1.svg)](#verified-live-silicon-results)
[![Companion Simulator: phystools/Chrono](https://img.shields.io/badge/Physics%20Simulator-phystools%2FChrono-f59e0b.svg)](https://github.com/phystools/Chrono)

---

## Architecture

**ChronoEngine** extracts the pure general-purpose GPU compute stack from `phystools/Chrono` into four tightly integrated, zero-bloat layers (zero hard `torch` import at module load time):

```mermaid
flowchart LR
    PY["Python SDK (chrono_engine)\nZero Hard PyTorch Import"] --> ML["ChronoMLOps\n16 Single-Pass Zero-Copy Kernels\nO(T) Scan Fwd+Bwd · Gauss-Seidel HCD · Fused Unpack-FWHT64"]
    PY --> VM["ChronoVM\nSingle-Launch Persistent\nBytecode Mega-Kernel (96B LDS)"]
    PY --> ASM["Chrono-ASM (chrono_engine.isa)\n6-Kernel RDNA2 Binary Encoder\nClean-Room PTX -> RDNA2 Compiler\n8-Arch AMDGPU ASM + Direct PTX 8.x"]
    PY --> PIPE["Hybrid & Zero-Stall Pipelines\nChronoHybridAutogradBridge\nDualGpu · AsyncLayer · PinnedRing · MemmapFP16"]
    ML & VM & ASM --> RT["Dynamic Pure-Compute Runtime (gpu_runtime.hpp)\nCUDA · ROCm (amdhip64_6) · Apple Metal 3/4 · iGPU\n2-Stage WDDM Poll · Non-Blocking Flush · External Streams"]
    PY --> SHIM["Pure-Compute CUDA/HIP Drop-In Shim\ncu* + cuda* + hip* + CUDA Graphs + PTX-on-AMD\nZero-Dep C++ ELF64 .hsaco KFD Loader"]
```

### 1. Single-Pass, Minimal-R/W ML/AI Compute Core (`ChronoMLOps`, 16 Zero-Spill Kernels)
- **Zero-Copy Flat Contiguous VRAM Arena (`ChronoFlatArena`), External Stream Binding (`set_stream`), & Bump-Staged Pinned DMA (`ChronoPinnedStagingPool`):** Accepts raw PyTorch CUDA/ROCm `.data_ptr()` zero-copy across ALL 16 kernels (including `hcd_full_pass`!), raw arena slices, or NumPy arrays without `2N` per-tensor PCIe sync cliffs.
- **16 Single-Pass Fused Kernels** (`gpu_ml_ops.gpu` + exact 1:1 `metal/gpu_ml_ops.metal` mirror, also zero-`clang++` `hiprtc`/`nvrtc`-ready via `gpu_compat.h`, 100% explicit `GPU_LAUNCH_BOUNDS`):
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
  12. `chrono_ml_sparse_delta_update_f32` & 13. `chrono_ml_sparse_trail_update_f32` — **true Gauss-Seidel cross-block HCD driver `cml_hcd_full_pass_gs_f32`** (`bit_diff = 0`, `BH_err = 0.0`, `14` VGPR, `0 B` spills!)
  14. `chrono_ml_linear_scan_f32` & 15. `chrono_ml_linear_scan_bwd_f32` — **exact $O(B \cdot D \cdot T)$ register-resident Wave32 associative linear scan forward + 128-byte aligned backward** (`0 B` LDS, `0 B` spills, `113.5 GB/s`, PyTorch autograd cosine `> 0.999999`)
  16. `chrono_ml_unpack_bitplane_fwht64_bf16` — **single-pass fused bitplane unpack + register-resident FWHT-64 -> BF16 RNE** (`15` VGPR, `0 B` LDS/spill, **`2.13×` faster** than 2-pass, `0` BF16 bit diffs!)
- **Precision & Driver Guardrails:** `CHRONO_FAST_FP64`, `ChronoKahanAcc`, **2-stage Windows WDDM dGPU low-jitter poll**, bidirectional **DirectML <-> ROCm WDDM safety guard**, non-blocking `flush_stream_nonblocking()`, **12-CU APU `cu_count` tile gate**, CDNA4 `gfx950`, and first-class `backend="igpu"`.

### 2. `ChronoVM` — Single-Launch Persistent GPU Bytecode Mega-Kernel (`chrono_engine/vm.py`)
- Executes chained row-local ML pipelines (`OP_RESIDUAL_ADD`, `OP_RMSNORM`, `OP_LAYERNORM`, `OP_BIAS_ACT`, `OP_FWHT64`, `OP_SCALE_ORIENT`, `OP_AXPBY`, `OP_VEC_FMA`) inside **ONE kernel launch** from a compact 64B/op L2-resident bytecode buffer.
- Deadlock-free across Windows WDDM, Linux CUDA/ROCm, and Apple Metal (`46` VGPR, `96 B` LDS, **`0 B` spills**).

### 3. `Chrono-ASM` — Zero-Compiler RDNA2 Binary Assembler & Clean-Room PTX -> RDNA2 Compiler (`chrono_engine/isa/`)
- **Pure-Python RDNA2 (`gfx1032`) Binary Assembler (`rdna2_encoder.py`):** Emits raw RDNA2 machine opcodes + Code Object V5 ELF64 `.hsaco` + MsgPack v3 directly from Python with **zero external compiler binary** and **zero graphics APIs** — 6 ML kernels (`vec_fma`, `axpby_relu`, `silu`, `ds_swizzle` `fwht64`, Wave32 ballot `unperm_bitpack`, `ds_swizzle` `rmsnorm32`; `8,304 B`, `0 B` spills, `0 B` LDS).
- **Clean-Room NVIDIA PTX 7.x/8.x -> AMD RDNA2 Wave32 Binary Compiler (`ptx_to_rdna2.py`):** Strictly $O(N)$ bucketed linear-scan VGPR compiler (`0.53–0.82 ms/kernel` at `16` kernels!) lowering raw NVIDIA PTX — including **`.shared` LDS (`ds_read/write_b32`, `bar.sync`)**, **`shfl.sync.{bfly,idx,up,down}.b32` (`ds_swizzle_xor` / `ds_bpermute_b32`)**, **exact IEEE-754 RNE `bf16`/`f16` `cvt` + 16-bit loads/stores**, **`vote.sync.ballot.b32`**, and **contended `atom.global.add.{u32,f32}` (`global_atomic_cmpswap` CAS loop)** — directly into zero-spill RDNA2 `.hsaco` with **zero `nvcc` / `clang` / `llvm`**.
- **Hand-Scheduled AMDGPU ASM (`amdgpu_asm.py`) & Direct NVIDIA PTX 8.x Emitter (`ptx_asm.py`):** Verified **`0 B` spills across all 8 AMD archs** (`gfx1032..gfx1201, gfx90a, gfx942`) and `sm_75..sm_120`.

### 4. Pure-Compute Drop-In CUDA/HIP Replacement & Linux Bare-Metal KFD ELF64 Loader
- **`chrono_dropin_shim` (`135 KB` Linux `.so` / `281 KB` static-CRT Windows `.dll`):** Pure-compute drop-in exporting **CUDA Driver API** (`cuInit`..`cuLaunchKernel`, `cuEvent*`, `cuStreamBeginCapture_v2`..`cuGraphLaunch`, `cuMemAllocHost_v2`), **CUDA Runtime API (`libcudart` drop-in)** (`cudaGetDeviceCount`, `cudaMalloc`, `cudaMemcpy`, `cudaMemset`, `cudaDeviceSynchronize`, `cudaGraph*`), **HIP C-ABI** (`hip*`), and **`cu_module_load_ptx()`** (auto-compiles & runs raw NVIDIA PTX on AMD GPUs with zero compilers and zero graphics APIs!).
- **Zero-Dependency C++ ELF64 `.hsaco` KFD Loader (`chrono_baremetal_linux.hpp`):** Parses Code Object V5 ELF64 `PT_LOAD` segments, 64-byte `AmdhsaKernelDescriptor`s, and builds an **`O(1)` `unordered_map` kernel symbol index** alongside clean-room `/dev/kfd` HSA AQL 64-byte packet ring + MMIO doorbell and `/dev/nvidia*` QMD/GPFIFO descriptors.
- **Zero-Stall Pipelines & Verification:** `ChronoHybridAutogradBridge`, `DualGpuPipeline`, `AsyncLayerPipeline`, `PinnedRingPrefetcher`, `MemmapFP16Bank`, `verify_against_torch`, `run_ml_selftest`, and read-only `win_env_tune.py`.

---

## Verified Live Silicon Results

| Test / Benchmark | Hardware | Verified Result |
|---|---|---|
| **Static ABI & Hygiene Gate (`tests/audit_kernels.py`)** | CUDA / ROCm / Metal | **`17/17`** exact 3-way ABI parity, `0` Metal lambdas, `0` unbounded kernels, pure LF (`.gitattributes`), `MITNC-1.0` |
| **Static AMDGPU Spill Audit (`tests/audit_hsaco_spills.py`)** | AMD `gfx1032` | **`17/17` kernels = `0 B` register spills** (`sparse_trail` `14` VGPR, `unpack_fwht64` `15` VGPR, `linear_scan` `18`/`29` VGPR, `0 B` LDS) |
| **Fused 1-Pass `unpack_bitplane_fwht64_bf16` vs 2-Pass** | AMD RX 6800S (`gfx1032`) | **`0.0993 ms` vs `0.2118 ms` (`2.13×` faster!)**, **`bf16_bit_diff = 0` (`max_abs_err = 0.0`)** |
| **True Gauss-Seidel Cross-Block HCD (`C=512`, `4×128`)** | AMD RX 6800S (`gfx1032`) | **`0.3095 ms`**, **`bit_diff = 0`**, `flip_cnt_diff = 0`, `G_err = 2.09e-7`, **`BH_err = 0.0`** |
| **Exact $O(T)$ `linear_scan` Forward + 128B-Aligned Backward** | AMD RX 6800S (`gfx1032`) | Fwd `T=1,024`: **`0.1117 ms` (`112.7 GB/s`)**; Bwd `T=1,024`: **`0.1847 ms` (`113.5 GB/s`, `1.35×` aligned)**; Bwd `T=4,096`: **`1.7537 ms` (`1.88×` aligned)**; Torch gradcheck `cos > 0.999999` |
| **Clean-Room PTX -> RDNA2 Compiler (Zero `nvcc`/`llvm`!)** | AMD RX 6800S (`gfx1032`) | Strictly $O(N)$ (`0.53–0.82 ms/kernel` @ 16 kernels, `0 B` spill): PTX `vec_fma` `0.0`, `fwht64`, `bitpack` `0` diff, **LDS reverse `0.0`**, **`shfl.up/idx` prefix sum**, **RNE `bf16`/`f16` `0` diff**, **256-thr `atom.global.add.{u32,f32}`** LIVE! |
| **8-Op Chain: Eager vs Drop-In `cuGraphLaunch` vs `ChronoVM`** | AMD RX 6800S (`gfx1032`) | Eager `0.2016 ms` -> **`cuGraphLaunch` `0.1238 ms` (`1.63×`)** -> **`ChronoVM` `0.1072 ms` (`1.88×` wall / `2.16×` GPU)** |
| **Live Blackwell `sm_120` Speedups vs PyTorch (`bench_ml_ops`)** | NVIDIA RTX PRO 6000 | `unpack_bitplane_bf16` **`13.82×`**, `scale_orient` **`6.35×`**, `attention_pool` **`6.18×`**, `rmsnorm` **`5.33×`**, `dwconv1d_ln` **`4.87×`** |
| **Pure-Compute Drop-In CUDA Driver + Runtime + Graphs on AMD** | AMD RX 6800S (`gfx1032`) | `cu*` + `cuda*` + `cuGraphLaunch` + `cu_module_load_ptx` + C++ ELF64 KFD loader (`40/40` pytest PASS, `0` skipped) |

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
