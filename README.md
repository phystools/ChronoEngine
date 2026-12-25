```text
 _________
|_________|
 \:::::::/     C H R O N O L O G I C   E N G I N E
  \:::::/      Bare-Metal Multi-Vendor GPU Compute Core
   \:::/       Zero-Copy · Single-Pass · Pure-ISA · ChronoVM
    ):(
   / . \       CUDA (sm_75..sm_120) · ROCm · Metal 3/4 · Pure-ISA
  / .:. \      Zero Hard PyTorch Dependency · MITNC-1.0
 /:::::::\
|_________|
```

# ChronoLogic Engine

**The standalone bare-metal GPU compute engine behind [`phystools/ChronoLogic`](https://github.com/phystools/ChronoLogic) — zero physics simulator bloat, built from first principles for zero-copy memory arenas, single-pass minimal-R/W fused ML/AI kernels, persistent mega-kernel execution, pure-ISA code generation, and lightweight drop-in runtime execution.**

[![Open In Colab: Bare-Metal ML Showcase](https://img.shields.io/badge/Colab-ChronoLogic%20Engine%20Bare--Metal%20ML-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_engine_baremetal_ml_showcase.ipynb)
[![Open In Colab: Isaac Lab & Blackwell Showcase](https://img.shields.io/badge/Colab-Isaac%20Lab%20%26%20Blackwell%20Showcase-f9ab00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/phystools/ChronoLogic/blob/main/examples/chrono_isaac_lab_benchmark_showcase.ipynb)
[![Docs: ChronoLogic](https://img.shields.io/badge/Docs-phystools.github.io%2FChronoLogic-3b82f6.svg)](https://phystools.github.io/ChronoLogic/)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Backends: CUDA | ROCm | Metal | Pure-ISA](https://img.shields.io/badge/Backends-CUDA%20%7C%20ROCm%20%7C%20Metal%20%7C%20Pure--ISA-10b981.svg)](#architecture)
[![Kernels: 40/40 Zero-Spill](https://img.shields.io/badge/Compute%20Kernels-40%2F40%20Zero--Spill-6366f1.svg)](#verified-live-silicon-results)
[![ChronoBLAS: 9 Kernels](https://img.shields.io/badge/ChronoBLAS-9%20Zero--Spill%20Kernels-ec4899.svg)](#2-chronoblas--9-zero-spill-gemm--fused-mlp-kernels)
[![Companion Simulator: phystools/ChronoLogic](https://img.shields.io/badge/Physics%20Simulator-phystools%2FChronoLogic-f59e0b.svg)](https://github.com/phystools/ChronoLogic)

---

## Architecture

**ChronoLogic Engine (`v0.2.0`)** extracts the pure general-purpose GPU compute stack from `phystools/ChronoLogic` into five tightly integrated, zero-bloat layers (`40/40` 3-way CUDA/ROCm/Metal ABI parity, `120/120 = 0 B` spill across `gfx1032/1035/1103`, `317/317` pytest PASS, zero eager `torch` import at module load time):

```mermaid
flowchart LR
    PY["Python SDK (chronologic_engine / chrono_engine)\nZero Hard PyTorch Import"] --> BLAS["ChronoBLAS (9 Zero-Spill Kernels)\nSplit-K Skinny · 64x64/128x64 · TC\nFused SwiGLU · Persistent MLP2"]
    PY --> ML["ChronoMLOps (30 Zero-Spill Kernels)\nfused_rgbd_patch_norm · multi-CTA prefix_scan\nO(N) radix_topk · 8-Warp attn_pool · RB-SOR Depth"]
    PY --> VM["ChronoVM v2 (Ops 9/10)\nSingle-Launch Persistent Mega-Kernel\n4,096 B LDS Bytecode + LDS WAVE32_GEMV"]
    PY --> ASM["Chrono-ASM (chronologic_engine.isa)\nnvidia_isa.py PTX 8.x TC/cp.async Emitter\nO(L log L) + O(1) Bitmask PTX -> RDNA2"]
    PY --> PIPE["Hybrid & Zero-Stall Pipelines\nChronoHybridAutogradBridge\nDualGpu · AsyncLayer · PinnedRing · MemmapFP16"]
    BLAS & ML & VM & ASM --> RT["Dynamic Pure-Compute Runtime (gpu_runtime.hpp)\nCUDA · ROCm (amdhip64_6) · Apple Metal 3/4 · iGPU\n2-Stage WDDM Poll · Non-Blocking Flush · External Streams"]
    PY --> SHIM["Lock-Free Pure-Compute CUDA/HIP Drop-In Shim\ncu* + cuda* + hip* + CUDA Graphs + PTX-on-AMD\nZero-Dep C++ ELF64 .hsaco KFD Loader (4.25 us/launch)"]
```

### 1. Single-Pass, Linearized & RGB-D ML/AI Compute Core (`ChronoMLOps`, 30 Zero-Spill Kernels)
- **Zero-Copy Flat Contiguous VRAM Arena (`ChronoFlatArena`), External Stream Binding (`set_stream` / `reset_stream`), & Bump-Staged Pinned DMA (`ChronoPinnedStagingPool`):** Accepts raw PyTorch CUDA/ROCm `.data_ptr()` zero-copy across ALL 30 ML kernels (including `set_stream(0)` default stream binding).
- **New in `v0.2.0` (`fused_rgbd_patch_norm`, Multi-CTA `prefix_scan_u32`, Batched `O(N)` `radix_topk`, 8-Warp `attention_pool`, GPU RB-SOR Depth Diffusion):**
  - **`chrono_ml_fused_rgbd_patch_norm_f32` (`4,128 B` LDS, `0` NCHW VRAM):** 1-pass `float4` 4-row-unrolled Wave32 RGB-D / VLM ViT patchify + LayerNorm (`B=16, 224×224, P=16, D=768`: **`4.711 ms`** on RX 6800S = **`2.88×` vs scalar v1 / `37.4×` vs NumPy**, `< 1e-5` max abs diff).
  - **Arbitrary-Length Multi-CTA `O(log N)` `prefix_scan_u32` (`block` + `add`):** Removed `N <= 1024` cap via recursive `block → scan(sums) → add` with `0` host syncs (`N=2,000,000` in **`0.2392 ms`**, `66.9 GB/s`, `0` uint32 diff vs `np.cumsum`).
  - **Single-Kernel Batched `O(N)` `radix_topk` (`1,068 B` LDS, `0` DRAM scratch):** 4-pass 8-bit MSB radix narrow-down with monotone IEEE-754 bijection (canonical `-0/+0`, NaNs last) + deterministic ballot compaction (`B=64, N=65,536, K=64` in **`0.5665 ms`** = **`434.8×` vs `np.argsort`**, exact `0.0f` diff).
  - **8-Warp Parallel Online-Softmax `attention_pool` (`4,160 B` LDS):** `2*T → 1` barrier (`B=32, T=512, C=128`: **`2.72×`**; `B=32, T=2048, C=128`: **`4.07×`**; `B=16, T=4096, C=64`: **`0.4239 ms` = `5.90×`**).
  - **GPU Red-Black SOR Anisotropic Depth Diffusion & Outward Pinhole Normals (`0 B` LDS, `12–24` VGPR):** `aniso_depth_cond_f32` (`0.10–0.12 ms`) + `aniso_depth_rbsor_f32` (100%-active packed-parity Wave32, `NaN`/`Inf` guarded, quantization-envelope lock) = **`0.298–0.309 ms`** (`240×320, C=8`, `3,233–3,357 FPS`) / **`0.724–0.731 ms`** (`480×640, C=3/8`, `1,369–1,381 FPS`) for `1` cond + `32` RB-SOR passes with `0` intermediate syncs; `depth_normals_f32` (`(+gx*fx/z, -gy*fy/z, -1)`) in **`0.070–0.099 ms`** (FP64 max err `<= 2.38e-6`).
- **Small-`D` (`D <= 128`) 8-Row/CTA Zero-Barrier Wave32 Fast Paths:** `residual_rmsnorm` (`213.3 GB/s`), `residual_layernorm` (**`2.11×` @ `211.9 GB/s`**), `dwconv1d_ln` (**`2.87×` @ `148.4 GB/s`**).
- **Linear Scans & Single-Pass Suite:** `linear_scan_stateful` (`O(1)` **`79.6 us`**), 2-pass multi-CTA `O(log T)` `linear_scan` (**`2.57×`** @ `T=65,536`, `118.0 GB/s`), `eval_linear_scan_sequence()`, `radix_bucket` (**`276.3×`** @ `1M`), zero-BLAS `wave32_gemv` (`139.3 GB/s`), `bias_act`/`bwd`, `kron_fwht64`, `unperm_bitpack`, `unpack_bitplane_bf16`, `unpack_bitplane_fwht64_bf16` (**`2.13×`**), `scale_orient_1pass`, and true Gauss-Seidel `hcd_full_pass` (`bit_diff = 0`).

### 2. `ChronoBLAS` — 9 Zero-Spill GEMM & Fused-MLP Kernels (`chrono_engine/blas.py`)
Standalone `chrono_blas` module (`9/9` CUDA/ROCm/Metal ABI parity, `0 B` spills across `gfx1032/1035/1103`, static LDS `<= 25,600 B`, `127/127` BLAS parity tests vs FP64):
- **Skinny Split-K GEMV/GEMM (`M=1..64`, `chrono_blas_skinny_splitk_{f32,tc_u16}` + `splitk_reduce_epilogue_f32`):** Zero-atomic `float4` / `ushort4` deterministic reduction with `CBLAS_FLAG_RES_TC` & alignment-safe `CBLAS_FLAG_SCALAR_EPI`. On RX 6800S (`(M, 2048, 6144)` FP32 vs `wave32_gemv`): `M=1` **`0.432 ms` (`1.27×`)**, `M=8` **`0.379 ms` (`5.24×`)**, `M=16` **`0.396 ms` (`9.42×`, `128.6 GB/s`)**.
- **Tiled FP32/TF32 & Tensor-Core FP16/BF16 GEMM (`sgemm_64x64`, `sgemm_128x64`, `hgemm_tc_128x64`):** ViT `(197, 768, 3072)` cold-L2 FP32 **`0.610 ms` (`3.72×` vs `wave32_gemv`)** / warm FP16 **`0.371 ms` (`2.50 TF`)**; dense **`4096³`** FP32 **`26.09 ms` (`5.27 TF`, `44.6%` peak)** & FP16 **`13.74 ms` (`10.00 TF`, `42.4%` peak)** on RX 6800S (`gfx1032`).
- **Single-`X`-Load Fused `SwiGLU` (`fused_swiglu_{f32,tc_u16}`):** Zero intermediate gate/up HBM writes; `(2048, 2048, 5632)` FP32 **`23.38 ms` (`4.04 TF`)**, FP16 **`12.13 ms` (`7.79 TF`, `33.0%` peak)** on RX 6800S (`5.2×` uplift from hoisting `use_bf16` out of `v_dot2c`).
- **Zero-HBM Persistent 2-Layer MLP (`persistent_mlp2_f32`):** Keeps `D_hid <= 256` fully resident in LDS/SMEM (`0 B` mid-layer HBM); `(4096 × 128→256→64)` **`0.272 ms` (`1.48 TF`)** on RX 6800S (`12.61×` @ `M=512` cold-L2 vs CPU PyTorch).
- **Zero-`nvcc` PTX 8.x `nvidia_isa.py` & L2-Flushed `bench_vs_cublas.py`:** Pure-Python CUDA `sm_75/sm_80+` `cp.async`/`ldmatrix.x4`/`mma.sync` (`f16`, `bf16`, `tf32`) emitter (`96/96` structural/semantics tests PASS) + head-to-head cold/warm-L2 `cuBLAS`/`cuBLASLt`/`rocBLAS` benchmark harness ready for NVIDIA CUDA GPUs *(note: live CUDA/cuBLAS Colab run pending account GPU slot; zero NVIDIA numbers fabricated for `v0.2.0`)*.

### 3. `ChronoVM` v2 — LDS-Hoisted Persistent Mega-Kernel with Ops 9/10 (`chrono_engine/vm.py`)
- Hoists up to `64` 64-byte bytecode instructions (**`4,096 B` LDS**) once per workgroup + **1-warp (`tid < 32`) ballot+`ctz` header pre-scan** (`256×` redundant scan eliminated), **`CVM_OP_LINEAR_SCAN_STEP = 9u`**, and **`float4`-vectorized LDS-staged `CVM_OP_WAVE32_GEMV = 10u`**: **`1.61×` faster** than v1 (`0.0839 ms` on 8-op chains, `0.0` bit diff) and **`1.34×`** on 5-op SSM+GEMV chains (`0.1358 → 0.1014 ms`, `M=64, D=128`).

### 4. `Chrono-ASM` — `O(L log L)` + `O(1)` Bitmask PTX -> RDNA2 Compiler & Pure-ISA Emitters (`chrono_engine/isa/`)
- **Clean-Room `ptx_to_rdna2.py` (`v0.2.0`):** Replaced iterative `while changed:` in `_compute_last_use` with **`O(L log L)` laminar loop-interval merge + binary lifting** (`4.787 → 1.475 ms` = **`3.2×`** at `L=40`, 40/40 differential fuzz exact match) and replaced `sorted(free_set)` in `_alloc_vgpr` with a strict **`O(1)` 128-bit `_free_v_mask`** aligned 1/2/4-VGPR allocator — cutting 2D 16×16 tiled LDS GEMM VGPRs **`80 → 32` (`-60%`, `0 B` spills, `797.25 GFLOPS`)**.
- **Zero-`nvcc` PTX 8.x `nvidia_isa.py` + CUDA 12.9 `nvidia_sass_probe.py` & `ptx_emitter.py`:** `5` silicon-tuned PTX 8.x kernels verified `0 B` spills across `sm_75..sm_120`, plus new TC/`cp.async` emitters (`f16`/`bf16`/`tf32`) ready for CUDA GPUs.
- **In-Process Windows ROCm `hiprtc` Build Fallback (`build_rocm.ps1`)** + **Pure-Python RDNA2 Binary Assembler (`rdna2_encoder.py`)**.

### 5. Lock-Free Pure-Compute Drop-In CUDA/HIP Replacement & Linux Bare-Metal KFD ELF64 Loader
- **`chrono_dropin_shim` (`135 KB` Linux `.so` / `276 KB` static-CRT Windows `.dll`):** UAF-safe lock-free `fast_backend` CUDA Driver (`cu*`, **`4.25 us/launch`**), CUDA Runtime (`cuda*`), HIP (`hip*`), CUDA Graphs (`cuGraphLaunch`), and `cu_module_load_ptx()` + zero-dep C++ ELF64 `.hsaco` KFD loader (`chrono_baremetal_linux.hpp`).

---

## Verified Live Silicon Results (`v0.2.0`)

| Test / Benchmark | Hardware | Verified Result |
|---|---|---|
| **Static ABI, Spill & Test Gates (`audit_kernels` / `audit_hsaco_spills` / `pytest`)** | AMD (`gfx1032/1035/1103`) / Metal / CUDA-ready | **`40/40`** exact 3-way ABI parity, **`120/120` HSACOs = `0 B` spill**, **`317 passed, 2 skipped, 0 failed`**, pure LF, `MITNC-1.0`, zero eager `torch` |
| **`ChronoBLAS` Skinny Split-K FP32 `(M, 2048, 6144)` vs `wave32_gemv`** | AMD RX 6800S (`gfx1032`, ROCm) | `M=1` **`0.432 ms` (`1.27×`)**, `M=8` **`0.379 ms` (`5.24×`, `133.6 GB/s`)**, `M=16` **`0.396 ms` (`9.42×`, `128.6 GB/s`)** |
| **`ChronoBLAS` ViT `(197, 768, 3072)` & Dense `4096³`** | AMD RX 6800S (`gfx1032`, ROCm) | ViT FP32 **`0.610 ms` (`3.72×`)** / FP16 **`0.371 ms` (`2.50 TF`)**; **`4096³`** FP32 **`26.09 ms` (`5.27 TF`)** / FP16 **`13.74 ms` (`10.00 TF`)** |
| **`ChronoBLAS` Fused `SwiGLU` & Persistent `MLP2`** | AMD RX 6800S (`gfx1032`, ROCm) | SwiGLU `(2048, 2048, 5632)` FP16 **`12.13 ms` (`7.79 TF`)** / FP32 **`23.38 ms` (`4.04 TF`)**; MLP2 `(4096×128→256→64)` **`0.272 ms` (`1.48 TF`)** |
| **`fused_rgbd_patch_norm` (`B=16, 224×224, P=16, D=768`)** | AMD RX 6800S (`gfx1032`, ROCm) | **`4.7112 ms`** (`0` NCHW VRAM, `<1e-5` err) — **`2.88×` vs scalar GPU v1 / `37.4×` vs NumPy** |
| **Multi-CTA `prefix_scan_u32` (`N=2,000,000`)** | AMD RX 6800S (`gfx1032`, ROCm) | **`0.2392 ms`** (`66.9 GB/s`, `0` uint32 diff vs `np.cumsum`, removed `N<=1024` cap) |
| **Batched `O(N)` `radix_topk` (`B=64, N=65,536, K=64`)** | AMD RX 6800S (`gfx1032`, ROCm) | **`0.5665 ms`** (`0.0f` diff, `0` DRAM scratch) — **`434.8×` vs `np.argsort`** |
| **8-Warp `attention_pool` (Online Softmax, `1` Barrier)** | AMD RX 6800S (`gfx1032`, ROCm) | `(32,512,128)` **`2.72×`** (`0.153 ms`); `(32,2048,128)` **`4.07×`** (`0.339 ms`); `(16,4096,64)` **`5.90×`** (`0.424 ms`) |
| **GPU RB-SOR Anisotropic Depth Diffusion + `depth_normals`** | AMD RX 6800S (`gfx1032`, ROCm) | `240×320, C=8` **`0.298–0.309 ms`** (`~3,300 FPS`); `480×640, C=3/8` **`0.724–0.731 ms`** (`~1,375 FPS`); normals **`0.070–0.099 ms`** (FP64 err `<= 2.38e-6`) |
| **`ChronoVM` Ops 9/10 & `O(L log L)` `ptx_to_rdna2.py`** | AMD RX 6800S (`gfx1032`, ROCm) | 5-op SSM+GEMV **`0.1014 ms` (`1.34×`)**; `_compute_last_use` `L=40`: **`4.787 → 1.475 ms` (`3.2×`)**; `512²` GEMM **`797.25 GFLOPS`** (`-60%` VGPRs) |
| **Prior `v0.1.x` Baseline (Blackwell `sm_120` & RX 6800S)** | RTX PRO 6000 / RX 6800S | `unpack_bitplane_bf16` **`13.82×`**, `scale_orient` **`6.35×`**, `dwconv1d_ln` `2.87×`, `radix_bucket` **`276.3×`**, `ChronoDropInShim` **`4.25 us/launch`** |
| **CUDA `cuBLAS`/`cuBLASLt` & PTX 8.x Suite (`bench_vs_cublas.py`)** | NVIDIA CUDA (`sm_75..sm_120`) | **Ready for CUDA GPUs** (`96/96` structural tests PASS; live Colab run pending slot — zero numbers fabricated) |

---

## Quickstart

```bash
pip install chronologic-engine
```

Or build from source:

```bash
git clone https://github.com/phystools/ChronoLogicEngine.git
cd ChronoLogicEngine
pip install -e .
chronologic-engine-build --backend auto
```

```python
import numpy as np
import chronologic_engine as ce

# 1. Single-pass zero-copy ML/AI kernels
with ce.ChronoMLOps() as ops:
    x = np.random.randn(16, 256).astype(np.float32)
    res = np.random.randn(16, 256).astype(np.float32)
    y = ops.residual_rmsnorm(x, res)

# 2. ChronoBLAS — 9 zero-spill GEMM, fused SwiGLU & persistent zero-HBM MLP2 kernels
with ce.ChronoBLAS() as blas:
    a = np.random.randn(16, 2048).astype(np.float32)
    b = np.random.randn(6144, 2048).astype(np.float32)
    c = blas.linear(a, b, act="gelu", dtype="fp32")        # Skinny Split-K, 9.42x vs wave32_gemv!

# 3. Zero-compiler pure-Python RDNA2 binary machine code
hsaco_bytes = ce.emit_rdna2_suite_hsaco()  # Raw ELF64 RDNA2 binary, 0 B spills!

# 4. Single-launch persistent bytecode mega-kernel
with ce.ChronoVM() as vm:
    ...
```

> **Backwards Compatibility:** `import chrono_engine` (all `chrono_engine.*` submodules, plus the `chrono-engine-build` and `chrono-engine-bench` CLI entrypoints) remains 100% supported. `chronologic_engine` aliases `chrono_engine` with strict single-module identity, a single native runtime/DLL handle, and zero eager `torch` import.

## License

Licensed under **[MITNC-1.0](LICENSE)** (MIT Non-Commercial License 1.0).
For the full GPU rigid-body, soft-body, cloth, and Render2Sim2Real physics simulator powered by ChronoLogic Engine, see **[`phystools/ChronoLogic`](https://github.com/phystools/ChronoLogic)** and the **[ChronoLogic Documentation](https://phystools.github.io/ChronoLogic/)**.
