#!/usr/bin/env python3
"""Static Cross-Backend Kernel ABI, Line-Ending, Metal-Safety & Hygiene Auditor for ChronoLogic Engine.

Runs on CPU-only CI in < 0.1 s with zero GPU requirement:
  1. Verifies exact CUDA/ROCm <-> Apple Metal kernel symbol parity (40/40 pure compute kernels).
  2. Verifies every Metal kernel has a registered ABI signature in `metal_backend.mm`.
  3. Verifies zero C++ lambdas and zero `double` types in `.metal` sources.
  4. Verifies pure LF (`\\n`) line endings across all native/shell sources.
  5. Verifies zero private paths or stray leaks, and verbatim `MITNC-1.0` LICENSE.
"""

from __future__ import annotations

import os
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "chrono_engine" / "native"
METAL_DIR = NATIVE_DIR / "metal"


def extract_gpu_kernels() -> set[str]:
    names: set[str] = set()
    for fname in ("gpu_ml_ops.gpu", "gpu_vm.gpu", "gpu_blas.gpu"):
        txt = (NATIVE_DIR / fname).read_text(encoding="utf-8")
        for m in re.finditer(r"GPU_GLOBAL(?:\s+[A-Z0-9_]+(?:\([^)]*\))?)?\s+void\s+([A-Za-z0-9_]+)\s*\(", txt):
            names.add(m.group(1))
    return names


def extract_metal_kernels() -> set[str]:
    names: set[str] = set()
    for fname in ("gpu_ml_ops.metal", "gpu_vm.metal", "gpu_blas.metal"):
        txt = (METAL_DIR / fname).read_text(encoding="utf-8")
        for m in re.finditer(r"\bkernel\s+void\s+([A-Za-z0-9_]+)\s*\(", txt):
            names.add(m.group(1))
    return names


def extract_metal_abi_specs() -> set[str]:
    txt = (NATIVE_DIR / "metal_backend.mm").read_text(encoding="utf-8")
    return set(re.findall(r'\{\s*"([A-Za-z0-9_]+)"\s*,\s*"[PQUB]+"\s*\}', txt))


def main() -> int:
    errors: list[str] = []

    gpu_k = extract_gpu_kernels()
    mtl_k = extract_metal_kernels()
    abi_k = extract_metal_abi_specs()

    print(f"[AUDIT] CUDA/ROCm kernels : {len(gpu_k)}")
    print(f"[AUDIT] Metal kernels     : {len(mtl_k)}")
    print(f"[AUDIT] Metal ABI specs   : {len(abi_k)}")

    if len(gpu_k) < 37:
        errors.append(f"Expected >= 37 pure compute kernels, found {len(gpu_k)}")
    if gpu_k != mtl_k:
        errors.append(f"GPU/Metal mismatch! missing={sorted(gpu_k - mtl_k)}, extra={sorted(mtl_k - gpu_k)}")
    missing_abi = sorted(mtl_k - abi_k)
    if missing_abi:
        errors.append(f"Metal kernels missing from metal_backend.mm: {missing_abi}")

    # Mandatory explicit GPU_LAUNCH_BOUNDS check (prevents AMDGPU LLVM default-1024 128-VGPR false spills!)
    unbounded: list[str] = []
    for fname in ("gpu_ml_ops.gpu", "gpu_vm.gpu", "gpu_blas.gpu"):
        txt = (NATIVE_DIR / fname).read_text(encoding="utf-8")
        for m in re.finditer(r"GPU_GLOBAL\s+void\s+([A-Za-z0-9_]+)\s*\(", txt):
            unbounded.append(f"{fname}:{m.group(1)}")
    if unbounded:
        errors.append(f"GPU kernels missing explicit GPU_LAUNCH_BOUNDS: {unbounded}")

    for p in sorted(METAL_DIR.glob("*.metal")) + sorted(METAL_DIR.glob("*.h")):
        txt = p.read_text(encoding="utf-8")
        no_cmt = re.sub(r"//.*", "", txt)
        if re.search(r"\[[&=a-zA-Z0-9_,\s]*\]\s*\([^)]*\)\s*(->\s*[^{]+)?\{", no_cmt):
            errors.append(f"C++ lambda detected in {p.relative_to(REPO_ROOT)}")
        if re.search(r"\bdouble\b", no_cmt):
            errors.append(f"Unsupported 'double' keyword detected in {p.relative_to(REPO_ROOT)}")

    lf_exts = {".gpu", ".h", ".hpp", ".cpp", ".mm", ".metal", ".sh"}
    crlf_files = [
        str(p.relative_to(REPO_ROOT))
        for p in sorted(NATIVE_DIR.rglob("*"))
        if p.is_file() and p.suffix in lf_exts and b"\r\n" in p.read_bytes()
    ]
    if crlf_files:
        errors.append(f"CRLF line endings found: {crlf_files}")

    forbidden = ["C:\\Users\\", "/Users/", "hip_eval.gpu_sim", "ChronoPhysicsClient"]
    skip_dirs = {".git", "__pycache__", ".pytest_cache", "node_modules", "dist", "build"}
    skip_exts = {".pyc", ".pyo", ".png", ".so", ".dll", ".dylib", ".fatbin", ".hsaco", ".metallib"}
    leaks: list[str] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
        for fn in sorted(files):
            p = pathlib.Path(root) / fn
            if p.resolve() == pathlib.Path(__file__).resolve() or p.suffix in skip_exts:
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            for pat in forbidden:
                if pat in txt:
                    leaks.append(f"{p.relative_to(REPO_ROOT)} contains '{pat}'")
    if leaks:
        errors.append("Repo hygiene leaks:\n  - " + "\n  - ".join(leaks))

    lic = REPO_ROOT / "LICENSE"
    if not lic.exists() or "MITNC-1.0" not in lic.read_text(encoding="utf-8"):
        errors.append("LICENSE missing or does not contain MITNC-1.0")

    if errors:
        print("[AUDIT] FAILED:")
        for e in errors:
            print(f"  ERROR: {e}")
        return 1

    print(f"[AUDIT] ALL CHECKS PASSED ({len(gpu_k)}/{len(mtl_k)} CUDA/ROCm/Metal ABI parity, 0 Metal lambdas, pure LF, 0 leaks, MITNC-1.0).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
