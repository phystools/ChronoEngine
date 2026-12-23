"""One-command native GPU runtime builder CLI (`chrono-engine-build`)."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

NATIVE_DIR = Path(__file__).resolve().parent / "native"


def detect_build_backend() -> str:
    if sys.platform == "darwin":
        return "metal"
    if shutil.which("nvcc"):
        return "cuda"
    return "rocm"


def build_native(backend: str = "auto") -> int:
    eff = detect_build_backend() if backend in ("auto", "") else backend.lower()
    if eff == "metal":
        cmd = ["bash", str(NATIVE_DIR / "build_metal.sh")]
    elif eff == "cuda":
        cmd = ["bash", str(NATIVE_DIR / "build_cuda.sh")]
    elif sys.platform == "win32":
        cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(NATIVE_DIR / "build_rocm.ps1")]
    else:
        cmd = ["bash", str(NATIVE_DIR / "build_rocm.sh")]
    print(f"[chrono-engine-build] backend={eff} cmd={' '.join(cmd)}")
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build ChronoEngine native GPU compute libraries.")
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "metal"])
    args = ap.parse_args()
    return build_native(args.backend)


if __name__ == "__main__":
    raise SystemExit(main())
