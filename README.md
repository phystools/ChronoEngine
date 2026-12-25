```text
 _________
|_________|
 \:::::::/     C H R O N O   E N G I N E
  \:::::/      Bare-Metal Multi-Vendor GPU Compute Core
   \:::/       Zero-Copy · Single-Pass · Pure-ISA · ChronoVM
    ):(
   / . \       CUDA (sm_75..sm_120) · ROCm · Metal 3/4 · Pure-ISA
  / .:. \      Zero Hard PyTorch Dependency · MITNC-1.0
 /:::::::\
|_________|
```

# ChronoEngine

**The standalone bare-metal GPU compute engine behind [`phystools/Chrono`](https://github.com/phystools/Chrono) — zero physics simulator bloat, built from first principles for zero-copy memory arenas, single-pass minimal-R/W fused ML/AI kernels, persistent mega-kernel execution, pure-ISA code generation, and lightweight drop-in runtime execution.**

[![Open In Colab: Bare-Metal ML Showcase](https://img.shields.io/badge/Colab-ChronoEngine%20Bare--Metal%20ML-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_engine_baremetal_ml_showcase.ipynb)
[![Open In Colab: Isaac Lab & Blackwell Showcase](https://img.shields.io/badge/Colab-Isaac%20Lab%20%26%20Blackwell%20Showcase-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/Chrono/blob/main/examples/chrono_isaac_lab_benchmark_showcase.ipynb)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Backends: CUDA | ROCm | Metal | Pure-ISA](https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20Metal%20%7C%20Pure--ISA-10b981.svg)](#architecture)
[![Kernels: 24/24 Zero-Spill](https://img.shields.io/badge/Compute%20Kernels-24%2F24%20Zero--Spill-6366f1.svg)](#verified-live-silicon-results)
[![Companion Simulator: phystools/Chrono](https://img.shields.io/badge/Physics%20Simulator-phystools%2FChrono-f59e0b.svg)](https://github.com/phystools/Chrono)

---

## Architecture

**ChronoEngine (`v0.1.4`)** extracts the pure general-purpose GPU compute stack from `phystools/Chrono` into four tightly integrated, zero-bloat layers (zero hard `torch` import at module load time):

```mermaid
flowchart LR
    PY["Python SDK (chrono_engine)\nZero Hard PyTorch Import"] --> ML["ChronoMLOps (23 Zero-Spill Kernels)\nSmall-D 8-Row Wave32 · O(1)/O(log T) Scan\nO(N+K) Radix Bucket · Blelloch Scan · Zero-BLAS GEMV"]
    PY --> VM["ChronoVM v2\nSingle-Launch Persistent Mega-Kernel\n4,096 B LDS Bytecode Hoisting"]
    PY --> ASM["Chrono-ASM (chrono_engine.isa)\nCUDA 12.9 SASS Probe · 5 Tuned PTX 8.x Emitters\nO(N) Loop-Liveness PTX -> RDNA2 Compiler"]
    PY --> PIPE["Hybrid & Zero-Stall Pipelines\nChronoHybridAutogradBridge\nDualGpu · AsyncLayer · PinnedRing · MemmapFP16"]
    ML & VM & ASM --> RT["Dynamic Pure-Compute Runtime (gpu_runtime.hpp)\nCUDA · ROCm (amdhip64_6) · Apple Metal 3/4 · iGPU\n2-Stage WDDM Poll · Non-Blocking Flush · External Streams"]
    PY --> SHIM["Lock-Free Pure-Compute CUDA/HIP Drop-In Shim\ncu* + cuda* + hip* + CUDA Graphs + PTX-on-AMD\nZero-Dep C++ ELF64 .hsaco KFD Loader (4.25 us/launch)"]
```

### 1. Single-Pass & Linearized ML/AI Compute Core (`ChronoMLOps`, 23 Zero-Spill Kernels)
- **Zero-Copy Flat Contiguous VRAM Arena (`ChronoFlatArena`), External Stream Binding (`set_stream` / `reset_stream`), & Bump-Staged Pinned DMA (`ChronoPinnedStagingPool`):** Accepts raw PyTorch CUDA/ROCm `.data_ptr()` zero-copy across ALL 23 kernels (including `set_stream(0)` default stream binding).
- **Small-`D` (`D <= 128`) 8-Row/CTA Zero-Barrier Wave32 Fast Paths:** Packs 8 rows per 256-thread CTA (1 Wave32/SIMD32 per row, `0` SMEM barriers!) in `residual_rmsnorm`, `residual_layernorm` (**`2.11×` faster at `211.9 GB/s`**), and `dwconv1d_ln` (**`2.87×` faster at `148.4 GB/s`**).
- **Algorithmic Linearizations (`O(1)`, `O(log T)`, `O(N+K)`, `O(log N)`, Zero-BLAS GEMV):**
  - `linear_scan_stateful` (`O(1)` `T=1` streaming in **`79.6 us`**), 2-pass multi-CTA `O(log T)` long-context `linear_scan` (**`2.57×` faster** at `T=65,536`, `118.0 GB/s`), `eval_linear_scan_sequence()` / `ref_eval_linear_scan_sequence()` batch sequence-parity helper + 128B-aligned `linear_scan_bwd` (`113.5 GB/s`, PyTorch autograd `cos > 0.999999`).
  - Native GPU `O(N+K)` counting-radix bucketing (`radix_bucket`: LDS-privatized 1 KB `s_hist[256]` + **`O(log N)` Blelloch `prefix_scan_u32`** + scatter — **`276.3×` faster** than `np.argsort` at `N=1M`, **`2.96 Gelem/s`**!).
  - Zero-BLAS coalesced 128-bit `float4` `wave32_gemv` (`bias + act`, **`0.1206 ms` / `139.3 GB/s`** at `2048×2048`, `0` cuBLAS/rocBLAS/Torch deps).
- **Full Single-Pass Suite:** `bias_act`/`bwd`, Flash-style `attention_pool`, register-resident `kron_fwht64`, warp-ballot `unperm_bitpack`, bit-exact IEEE-RNE `unpack_bitplane_bf16`, fused 1-pass `unpack_bitplane_fwht64_bf16` (**`2.13×`**, `0` bit diffs), `scale_orient_1pass`, and true Gauss-Seidel cross-block `hcd_full_pass` (`bit_diff = 0`, `BH_err = 0.0`).

### 2. `ChronoVM` v2 — LDS-Hoisted Persistent GPU Bytecode Mega-Kernel (`chrono_engine/vm.py`)
- Hoists up to `64` 64-byte bytecode instructions (**`4,096 B` LDS**) once per workgroup before the row loop (`O(P)` loads + 1 barrier total instead of `O(M * P)` loads), achieving **`1.61×` faster** GPU execution than `ChronoVM` v1 (`0.0839 ms` on 8-op chains, `0.0` bit diff) and **`1.63×`** wall speedup on 16-op chains (`0 B` spills, `set_stream`/`reset_stream` support).

### 3. `Chrono-ASM` — CUDA 12.9 SASS Probe, Tuned PTX 8.x Emitters & Clean-Room PTX -> RDNA2 Compiler (`chrono_engine/isa/`)
- **CUDA 12.9 `nvidia_sass_probe.py` & 5 Silicon-Tuned PTX 8.x Emitters (`ptx_emitter.py`):** Verified **`0 B` spills across all 7 NVIDIA targets (`sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120`)** for `linear_scan_f32`, `radix_hist_u32` (`ATOMS.POPC.INC.32` + `REDG.E.ADD`), `wave32_gemv_f32` (`LDG.E.128`), `unpack_bf16_prmt` (`PRMT` + `LOP3.LUT` `0xAE`), and `mma_m16n8k16_f16_f32` (`HMMA.16816.F32`) — documenting Blackwell `sm_120` native `IADD.64`/`LDCU` instruction reductions (`248 -> 208` GEMV, `176 -> 152` MMA).
- **Clean-Room $O(N)$ NVIDIA PTX 7.x/8.x -> AMD RDNA2 Wave32 Binary Compiler (`ptx_to_rdna2.py`):** Exact $O(N)$ per-loop-interval VGPR liveness cuts 2D 16×16 tiled LDS GEMM VGPRs **`80 -> 32` (`-60%`, `0 B` spills, `797.25 GFLOPS`)**, with 2D/3D grids (`block_size=(16,16,1)`/`(4,4,4)`), backward conditional loops, lazy `lgkmcnt` batching (`35 -> 18` waits), `sin/cos`, `abs.f32`, hardware `v_sqrt_f32` (`sqrt.approx.f32`), `div.approx.f32`, 64-bit immediate address offsets (`add.u64 %rd, %rd, 4`), `;`-separated multi-statement lines, `dot2.f32.f16`, `ld/st.global.u8`/`v4`, `ds_read/write_b64`, LDS + `bar.sync`, shuffles, IEEE-RNE `bf16`/`f16`, and contended `atom.global.add` — **zero `nvcc`/`clang`/`llvm`**.
- **In-Process Windows ROCm `hiprtc` Build Fallback (`build_rocm.ps1`):** Automatically falls back to in-process `hiprtc` `.gpu -> .hsaco` compilation if `clang++.exe` is permission-blocked in locked-down Windows environments.
- **Pure-Python RDNA2 Binary Assembler (`rdna2_encoder.py`) & 8-Arch AMDGPU ASM (`amdgpu_asm.py`):** `0 B` spills across `gfx1032..gfx1201, gfx90a, gfx942`.

### 4. Lock-Free Pure-Compute Drop-In CUDA/HIP Replacement & Linux Bare-Metal KFD ELF64 Loader
- **`chrono_dropin_shim` (`135 KB` Linux `.so` / `276 KB` static-CRT Windows `.dll`):** UAF-safe lock-free `fast_backend` CUDA Driver (`cu*`, **`4.25 us/launch`**), CUDA Runtime (`cuda*`), HIP (`hip*`), CUDA Graphs (`cuGraphLaunch`), and `cu_module_load_ptx()` (runs raw NVIDIA PTX directly on AMD GPUs!) + zero-dep C++ ELF64 `.hsaco` KFD loader (`chrono_baremetal_linux.hpp`).

---

## Verified Live Silicon Results (`v0.1.4`)

| Test / Benchmark | Hardware | Verified Result |
|---|---|---|
| **Static ABI & Spill Gates (`audit_kernels` / `audit_hsaco_spills`)** | CUDA 12.9 (`sm_75..sm_120`) / AMD (`gfx1032..1103`) / Metal | **`24/24`** exact 3-way ABI parity, **`0 B` spills** on 100% of targets, **`74` tests (`0` failed on RX 6800S; `65` passed, `9` optional `clang++` skipped)**, pure LF, `MITNC-1.0` |
| **Small-`D=96` 8-Row/CTA Wave32 Fast Path (`M=552,960`)** | AMD RX 6800S (`gfx1032`) | `dwconv1d_ln` **`2.87×`** (`2.863 ms`, `148.4 GB/s`); `residual_layernorm` **`2.11×`** (`3.006 ms`, `211.9 GB/s`); `residual_rmsnorm` `213.3 GB/s` |
| **`O(1)` Streaming & 2-Pass Multi-CTA `O(log T)` `linear_scan`** | AMD RX 6800S (`gfx1032`) | `T=1` stateful **`79.6 us`**; `T=65,536` 2-pass multi-CTA **`0.426 ms` (`2.57×`, `118.0 GB/s`, `diff=2.38e-7`)** |
| **Native GPU `O(N+K)` `radix_bucket` + Blelloch `prefix_scan_u32`** | AMD RX 6800S (`gfx1032`) | **`276.3×` faster** vs `np.argsort` at `N=1M` (**`0.354 ms`**, **`2.96 Gelem/s`**); `prefix_scan_u32`: **`62.8 us`** (`N=256`) |
| **Zero-BLAS `wave32_gemv` (`2048×2048` + bias + GELU)** | AMD RX 6800S (`gfx1032`) | **`0.1206 ms`** (**`139.3 GB/s`**, `err=1.07e-6`, `0` cuBLAS/rocBLAS/Torch deps) |
| **`ChronoVM` v2 (LDS-Hoisted `4,096 B`) & Lock-Free `ChronoDropInShim`** | AMD RX 6800S (`gfx1032`) | 8-op **`0.0839 ms` GPU (`1.61×` vs v1, `0.0` diff)**; 16-op **`1.63×` wall**; `cuLaunchKernel` **`4.25 us/launch`** |
| **Clean-Room `ptx_to_rdna2` `O(N)` Loop Liveness (2D `512²` GEMM)** | AMD RX 6800S (`gfx1032`) | VGPRs **`80 -> 32` (`-60%`, `0 B` spills)**, **`0.3367 ms` (`797.25 GFLOPS`, `+11.9%`)**, `9/9` pytest PASS |
| **CUDA 12.9 Direct PTX 8.x -> SASS (`ptx_emitter` + `nvidia_sass_probe`)** | NVIDIA `sm_75..sm_120` | 5/5 tuned kernels = **`0 B` spills** across all 7 SM archs (`sm_120` `IADD.64`/`LDCU` cuts GEMV `248->208` insns), `14/14` pytest PASS |
| **Live Blackwell `sm_120` Single-Pass Kernels vs PyTorch** | NVIDIA RTX PRO 6000 | `unpack_bitplane_bf16` **`13.82×`**, `scale_orient` **`6.35×`**, `attention_pool` **`6.18×`**, `rmsnorm` **`5.33×`**, `dwconv1d_ln` **`4.87×`** |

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
