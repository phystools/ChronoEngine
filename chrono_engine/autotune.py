"""GPU Hardware Autodetection, Module Resolution & Auto-Tuning for Chrono.

Supports:
  - NVIDIA CUDA (`sm_70..sm_120+`): cuBLAS BF16/FP16 Tensor Cores + CUDA Driver API.
  - AMD ROCm (`gfx1032`/`gfx1035`/`gfx1100`/`gfx942`+): RDNA2/3/4 native FP16 `v_dot2c` / Linux rocBLAS MFMA.
  - Apple Silicon Metal (`Apple7..Apple10+`, M1–M5+): Metal 3/4 runtime `.metal` compilation +
    persistent `MTLBinaryArchive` caching + MPS / `simdgroup` / Metal 4 tensor ops + Unified Memory.

Zero task-specific or PyTorch dependencies.
"""

from __future__ import annotations

import ctypes
from ctypes import c_char, c_char_p, c_int, c_int32, c_uint32, c_uint64
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Sequence

NATIVE_DIR = Path(__file__).resolve().parent / "native"


class GpuDeviceProfileC(ctypes.Structure):
    """Exact C-ABI mirror of `gpu_sim::GpuDeviceProfile` in `gpu_runtime.hpp`."""

    _fields_ = [
        ("backend", c_char * 32),
        ("device_name", c_char * 128),
        ("arch_name", c_char * 64),
        ("blas_name", c_char * 64),
        ("cc_major", c_int32),
        ("cc_minor", c_int32),
        ("num_multiprocessors", c_int32),
        ("wave_size", c_int32),
        ("shared_mem_per_blk", c_int32),
        ("clock_khz", c_int32),
        ("total_vram_bytes", c_uint64),
        ("has_fp16_tc", c_int32),
        ("has_bf16_tc", c_int32),
        ("has_vendor_blas", c_int32),
        ("unified_memory", c_int32),
        ("phys_block_size", c_uint32),
        ("env_block_size", c_uint32),
        ("target_split_blocks", c_uint32),
        ("recommended_max_mb", c_uint32),
        ("recommended_num_envs", c_uint32),
    ]


@dataclass(frozen=True)
class GpuProfile:
    backend: str
    device_name: str
    arch_name: str
    blas_name: str
    cc_major: int
    cc_minor: int
    num_multiprocessors: int
    wave_size: int
    shared_mem_per_blk: int
    clock_khz: int
    total_vram_bytes: int
    has_fp16_tc: bool
    has_bf16_tc: bool
    has_vendor_blas: bool
    unified_memory: bool
    phys_block_size: int
    env_block_size: int
    target_split_blocks: int
    recommended_max_mb: int
    recommended_num_envs: int

    @property
    def vram_gb(self) -> float:
        return float(self.total_vram_bytes) / float(1024 ** 3)

    def summary(self) -> str:
        mem_kind = "Unified" if self.unified_memory else "VRAM"
        return (
            f"{self.backend.upper()} | {self.device_name} ({self.arch_name}) | "
            f"MP={self.num_multiprocessors} wave={self.wave_size} "
            f"{mem_kind}={self.vram_gb:.1f}GB | BLAS={self.blas_name} | "
            f"phys_blk={self.phys_block_size} split_tgt={self.target_split_blocks} "
            f"rec_envs={self.recommended_num_envs} rec_mb={self.recommended_max_mb}"
        )

    @classmethod
    def from_ctype(cls, c: GpuDeviceProfileC) -> "GpuProfile":
        return cls(
            backend=c.backend.decode("utf-8", errors="replace"),
            device_name=c.device_name.decode("utf-8", errors="replace"),
            arch_name=c.arch_name.decode("utf-8", errors="replace"),
            blas_name=c.blas_name.decode("utf-8", errors="replace"),
            cc_major=int(c.cc_major),
            cc_minor=int(c.cc_minor),
            num_multiprocessors=int(c.num_multiprocessors),
            wave_size=int(c.wave_size),
            shared_mem_per_blk=int(c.shared_mem_per_blk),
            clock_khz=int(c.clock_khz),
            total_vram_bytes=int(c.total_vram_bytes),
            has_fp16_tc=bool(c.has_fp16_tc),
            has_bf16_tc=bool(c.has_bf16_tc),
            has_vendor_blas=bool(c.has_vendor_blas),
            unified_memory=bool(c.unified_memory),
            phys_block_size=int(c.phys_block_size),
            env_block_size=int(c.env_block_size),
            target_split_blocks=int(c.target_split_blocks),
            recommended_max_mb=int(c.recommended_max_mb),
            recommended_num_envs=int(c.recommended_num_envs),
        )


def shared_lib_path(stem: str) -> Path:
    """Resolve platform-native shared library path (`.dll`, `.dylib`, or `.so`)."""
    if sys.platform == "win32":
        return NATIVE_DIR / f"{stem}.dll"
    if sys.platform == "darwin":
        return NATIVE_DIR / f"lib{stem}.dylib"
    return NATIVE_DIR / f"lib{stem}.so"


def detect_gpu_profile(backend: str = "auto", device_id: int = -1) -> GpuProfile | None:
    """Probe the live GPU via Chrono's native C++ hardware profiler."""
    probes = (
        ("chrono_engine_host", "ceng_probe_device_profile"),
    )
    for stem, sym in probes:
        lib_p = shared_lib_path(stem)
        if not lib_p.exists():
            continue
        try:
            lib = ctypes.CDLL(str(lib_p))
            fn = getattr(lib, sym, None)
            if fn is None:
                continue
            fn.argtypes = [c_char_p, c_int, ctypes.POINTER(GpuDeviceProfileC)]
            fn.restype = c_int
            out = GpuDeviceProfileC()
            rc = fn(backend.encode("utf-8"), int(device_id), ctypes.byref(out))
            if rc == 0:
                return GpuProfile.from_ctype(out)
        except OSError:
            continue
    return None


def detect_apple_gpu_family(
    profile: GpuProfile | None = None,
    arch_name: str = "",
) -> int | None:
    """Return Apple GPU family generation (`7`=M1, `8`=M2, `9`=M3/M4, `10`=M5+) if identifiable."""
    if profile is not None:
        if profile.backend == "metal" and profile.cc_major >= 7:
            return int(profile.cc_major)
        m = re.search(r"apple(\d+)", profile.arch_name, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
        m_chip = re.search(r"\bM(\d+)\b", profile.device_name, flags=re.IGNORECASE)
        if m_chip:
            gen = int(m_chip.group(1))
            if gen == 1:
                return 7
            if gen == 2:
                return 8
            if gen in (3, 4):
                return 9
            if gen >= 5:
                return 10
        if profile.backend == "metal" and profile.has_bf16_tc:
            return 9

    if arch_name:
        m = re.search(r"apple(\d+)", arch_name, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))

    if sys.platform == "darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
            ).strip()
            m_chip = re.search(r"\bM(\d+)\b", brand, flags=re.IGNORECASE)
            if m_chip:
                gen = int(m_chip.group(1))
                if gen == 1:
                    return 7
                if gen == 2:
                    return 8
                if gen in (3, 4):
                    return 9
                if gen >= 5:
                    return 10
        except Exception:
            pass
    return None


def _is_metallib_fresh(lib: Path, metal_dir: Path) -> bool:
    if not lib.exists():
        return False
    try:
        lib_mtime = lib.stat().st_mtime
        src_mtimes = [p.stat().st_mtime for p in metal_dir.glob("*.metal")] + [
            p.stat().st_mtime for p in metal_dir.glob("*.h")
        ]
        return (not src_mtimes) or (lib_mtime >= max(src_mtimes))
    except OSError:
        return True


def _pick_metal_module(
    kind: str,
    profile: GpuProfile | None = None,
    arch_name: str = "",
) -> Path:
    """Resolve optimal Metal shader source or family-matched `.metallib` (D4 fix).

    On Apple9+ silicon (M3/M4/M5+), avoids loading generic `Apple7`-only precompiled
    `.metallib` archives unless a matching family-tagged `.metallib` exists, letting
    runtime `.metal` JIT + `MTLBinaryArchive` unlock native BF16, Metal 4, and MPP matmul.
    """
    metal_dir = NATIVE_DIR / "metal"
    is_blas = (kind == "blas")
    prefix = "chrono_blas" if is_blas else "chrono_engine_all"
    src = metal_dir / ("gpu_blas.metal" if is_blas else "chrono_engine_all.metal")
    generic_lib = NATIVE_DIR / f"{prefix}_metal.metallib"

    apple_family = detect_apple_gpu_family(profile, arch_name)

    # 1. Prefer an exact family/arch-tagged precompiled .metallib if present and fresh
    family_cands: list[Path] = []
    if arch_name:
        family_cands.append(NATIVE_DIR / f"{prefix}_{arch_name}.metallib")
    if apple_family is not None:
        family_cands.append(NATIVE_DIR / f"{prefix}_apple{apple_family}.metallib")
        family_cands.append(NATIVE_DIR / f"{prefix}_metal_apple{apple_family}.metallib")
    for cand in family_cands:
        if _is_metallib_fresh(cand, metal_dir):
            return cand

    # 2. D4 fix: on Apple9+ (M3–M5+) or BF16-capable Metal GPUs, do NOT downgrade to an
    #    Apple7-only generic .metallib; prefer runtime .metal source JIT + MTLBinaryArchive.
    is_apple9_plus = (apple_family is not None and apple_family >= 9) or (
        profile is not None and profile.backend == "metal" and profile.has_bf16_tc
    )
    if is_apple9_plus:
        if src.exists():
            return src
        return generic_lib

    # 3. Apple7/Apple8 (M1/M2) or unknown offline fallback: use fresh generic .metallib if available
    if _is_metallib_fresh(generic_lib, metal_dir):
        return generic_lib
    if src.exists():
        return src
    return generic_lib


def _pick_cuda_module(kind: str, arch_name: str = "") -> Path:
    prefix = "chrono_blas" if kind == "blas" else "chrono_engine_all"
    cands: list[Path] = []
    if arch_name:
        cands.append(NATIVE_DIR / f"{prefix}_{arch_name}.cubin")
    cands.extend([
        NATIVE_DIR / f"{prefix}_cuda.fatbin",
        NATIVE_DIR / f"{prefix}_cuda.cubin",
        NATIVE_DIR / f"{prefix}_cuda.ptx",
    ])
    for p in cands:
        if p.exists():
            return p
    return cands[-1]


def _pick_rocm_module(kind: str, arch_name: str = "") -> Path:
    prefix = "chrono_blas" if kind == "blas" else "chrono_engine_all"
    cands: list[Path] = []
    if arch_name:
        cands.append(NATIVE_DIR / f"{prefix}_{arch_name}.hsaco")
    cands.extend([
        NATIVE_DIR / f"{prefix}_gfx1032.hsaco",
        NATIVE_DIR / f"{prefix}_gfx10-3-generic.hsaco",
        NATIVE_DIR / f"{prefix}_gfx1035.hsaco",
    ])
    for p in cands:
        if p.exists():
            return p
    globbed = sorted(NATIVE_DIR.glob(f"{prefix}_gfx*.hsaco"))
    if globbed:
        return globbed[0]
    return cands[0]


def resolve_gpu_module(
    kind: str = "all",
    backend: str = "auto",
    module_path: str | Path | None = None,
    device_id: int = -1,
) -> tuple[Path, str, GpuProfile | None]:
    """Resolve the optimal GPU module binary/source for the live hardware.

    Args:
        kind: `"all"` (full physics+env+PPO) or `"physics"` (standalone physics).
        backend: `"auto"`, `"cuda"`, `"rocm"`/`"hip"`, or `"metal"`.
        module_path: Explicit module override if provided.
        device_id: Requested GPU device index (`-1` for auto best-device selection).

    Returns:
        `(resolved_path, effective_backend, detected_profile_or_none)`
    """
    prof = detect_gpu_profile(backend, device_id)
    eff_backend = backend
    arch_name = prof.arch_name if prof is not None else ""
    if eff_backend in ("auto", ""):
        if prof is not None:
            eff_backend = prof.backend
        elif sys.platform == "darwin":
            eff_backend = "metal"
        else:
            cmod = _pick_cuda_module(kind)
            if cmod.exists():
                try:
                    ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
                    eff_backend = "cuda"
                except OSError:
                    eff_backend = "rocm"
            else:
                eff_backend = "rocm"
    elif eff_backend == "hip":
        eff_backend = "rocm"
    elif eff_backend == "igpu":
        eff_backend = "igpu"

    if module_path is not None:
        return Path(module_path), eff_backend, prof

    if eff_backend == "metal":
        mod = _pick_metal_module(kind, profile=prof, arch_name=arch_name)
    elif eff_backend == "cuda":
        mod = _pick_cuda_module(kind, arch_name)
    else:
        mod = _pick_rocm_module(kind, arch_name)

    if not mod.exists():
        raise FileNotFoundError(
            f"No compiled/source Chrono GPU module found for backend={eff_backend} "
            f"(arch={arch_name or 'unknown'}, expected={mod})"
        )
    return mod, eff_backend, prof


def recommend_training_config(profile: GpuProfile | None) -> dict[str, Any]:
    """Return auto-tuned training parameters based on detected GPU hardware."""
    if profile is None:
        return {"num_envs": 4096, "max_mb": 8192, "num_mini_batches": 4}
    return {
        "num_envs": profile.recommended_num_envs,
        "max_mb": profile.recommended_max_mb,
        "num_mini_batches": 4 if profile.recommended_num_envs <= 8192 else 8,
        "phys_block_size": profile.phys_block_size,
        "target_split_blocks": profile.target_split_blocks,
        "has_fast_fp64": has_fast_fp64(profile),
    }


# ---------------------------------------------------------------------------
# Chrono v4.2 Precision Policy, Blackwell PTX Fallback & GEMM Tile Cache
# ---------------------------------------------------------------------------

def has_fast_fp64(profile: GpuProfile | None) -> bool:
    """Return True ONLY on true 1/2-rate FP64 datacenter silicon (A100/H100/B100-B300, CDNA).

    Workstation/consumer Blackwell (`sm_120` RTX PRO 6000 / RTX 5090), Ada (`sm_89`),
    Ampere consumer (`sm_86`), RDNA2/3/4, and Apple Silicon execute FP64 at 1/64-1/16 rate
    and MUST default inner reductions to full-rate FP32 (`CHRONO_FAST_FP64=0`).
    """
    if profile is None:
        return False
    if profile.backend == "cuda":
        cc = profile.cc_major * 10 + profile.cc_minor
        return cc in (80, 90, 100, 103)
    if profile.backend == "rocm":
        a = profile.arch_name.lower()
        return a.startswith(("gfx908", "gfx90a", "gfx94"))
    return False


def resolve_cuda_ptx_fallback_arch(arch_name: str, supported_archs: Sequence[str]) -> str:
    """Select native SM target if supported, else safe forward-JIT PTX fallback (`sm_120 -> compute_90`)."""
    clean = arch_name.strip().lower()
    if clean.startswith("compute_"):
        sm = "sm_" + clean[len("compute_"):]
    elif clean.startswith("sm_"):
        sm = clean
    else:
        sm = f"sm_{clean}"
    sup = {s.strip().lower() for s in supported_archs}
    if sm in sup:
        return sm
    # Prefer highest supported compute capability below target (e.g., sm_120 -> compute_90 on CUDA 12.6!)
    try:
        target_num = int(sm.split("_")[1])
    except (IndexError, ValueError):
        target_num = 90
    best = 80
    for s in sup:
        m = re.match(r"^(?:sm|compute)_(\d+)$", s)
        if m:
            v = int(m.group(1))
            if v <= target_num and v > best:
                best = v
    return f"compute_{best}"


@dataclass(frozen=True)
class GemmTileConfig:
    """Per-architecture GEMM tile parameters persisted in `~/.cache/chrono/gemm_autotune.json`."""

    bm: int
    bn: int
    bk: int
    lds_pad: int
    vec_width: int
    isa_path: str  # "v_dot2c_f32_f16" | "wmma_f16" | "mma_sync_tc" | "simdgroup_f16" | "fp32"
    tflops_measured: float = 0.0


def gemm_autotune_cache_path() -> Path:
    base = Path(os.environ.get("CHRONO_CACHE_DIR", Path.home() / ".cache" / "chrono"))
    return base / "gemm_autotune.json"


def load_gemm_autotune_cache(path: Path | None = None) -> dict[str, dict[str, Any]]:
    p = path or gemm_autotune_cache_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_gemm_autotune_cache(
    arch_name: str,
    m: int,
    n: int,
    k: int,
    cfg: GemmTileConfig,
    path: Path | None = None,
) -> Path:
    p = path or gemm_autotune_cache_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    cache = load_gemm_autotune_cache(p)
    key = f"{arch_name.lower()}|{int(m)}x{int(n)}x{int(k)}"
    cache[key] = asdict(cfg)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)
    return p


def get_recommended_gemm_tile(
    arch_name: str,
    m: int,
    n: int,
    k: int,
    *,
    cu_count: int | None = None,
    cache_path: Path | None = None,
) -> GemmTileConfig:
    """Look up persisted autotuned GEMM tile for `(arch, M, N, K)` or return silicon-tuned default."""
    a = arch_name.lower()
    cache = load_gemm_autotune_cache(cache_path)
    key = f"{a}|{int(m)}x{int(n)}x{int(k)}"
    if key in cache:
        c = cache[key]
        return GemmTileConfig(
            bm=int(c["bm"]),
            bn=int(c["bn"]),
            bk=int(c["bk"]),
            lds_pad=int(c["lds_pad"]),
            vec_width=int(c["vec_width"]),
            isa_path=str(c["isa_path"]),
            tflops_measured=float(c.get("tflops_measured", 0.0)),
        )
    # Architecture-specific analytical defaults (RDNA2 v_dot2c, RDNA3/4 WMMA, CUDA Tensor Core, Apple SIMDGroup)
    # 12-CU APU gate (Pass 6): keep 64x64 tiles on <24 CU APUs when M < 768 (+11% measured on 680M B=2).
    low_cu_small_m = (cu_count is not None and cu_count < 24 and int(m) < 768)
    if a.startswith("gfx103"):
        # RDNA2 (RX 6800S / Radeon 680M): 32KB Infinity-friendly tile + LDS pad=8 avoids bank conflicts
        bm = 64 if (low_cu_small_m or int(m) < 512 or a.startswith("gfx1035")) else 128
        return GemmTileConfig(bm=bm, bn=64, bk=32, lds_pad=8, vec_width=4, isa_path="v_dot2c_f32_f16")
    if a.startswith(("gfx11", "gfx12")):
        bm = 64 if low_cu_small_m else 128
        return GemmTileConfig(bm=bm, bn=64, bk=32, lds_pad=8, vec_width=4, isa_path="wmma_f16")
    if a.startswith("gfx9"):
        return GemmTileConfig(bm=128, bn=128, bk=32, lds_pad=8, vec_width=4, isa_path="mfma_f16")
    if a.startswith("apple"):
        return GemmTileConfig(bm=64, bn=64, bk=32, lds_pad=4, vec_width=4, isa_path="simdgroup_f16")
    if a.startswith(("sm_90", "sm_100", "sm_103", "sm_120")):
        return GemmTileConfig(bm=128, bn=128, bk=64, lds_pad=8, vec_width=4, isa_path="mma_sync_tc")
    return GemmTileConfig(bm=128, bn=64, bk=32, lds_pad=8, vec_width=4, isa_path="mma_sync_tc")
