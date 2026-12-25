#!/usr/bin/env bash
# Turnkey Linux NVIDIA CUDA build for ChronoEngine (sm_75..sm_120)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found in PATH." >&2
    exit 1
fi

SUPPORTED_ARCHS="$(nvcc --list-gpu-code 2>/dev/null || true)"
has_arch() {
    [ -n "$SUPPORTED_ARCHS" ] && echo "$SUPPORTED_ARCHS" | grep -qx "$1"
}

LIVE_CAP=""
if [ -z "${CUDA_ARCH:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
    LIVE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .')"
fi

GENCODES=()
PTX_ARCH="compute_80"
if [ -n "${CUDA_ARCH:-}" ]; then
    CAP_NUM="${CUDA_ARCH#sm_}"; CAP_NUM="${CAP_NUM#compute_}"
    if has_arch "sm_${CAP_NUM}"; then
        GENCODES+=(-gencode "arch=compute_${CAP_NUM},code=sm_${CAP_NUM}" -gencode "arch=compute_${CAP_NUM},code=compute_${CAP_NUM}")
        PTX_ARCH="compute_${CAP_NUM}"
    fi
fi
if [ ${#GENCODES[@]} -eq 0 ]; then
    if [ -n "$LIVE_CAP" ] && has_arch "sm_${LIVE_CAP}"; then
        GENCODES+=(-gencode "arch=compute_${LIVE_CAP},code=sm_${LIVE_CAP}" -gencode "arch=compute_${LIVE_CAP},code=compute_${LIVE_CAP}")
        PTX_ARCH="compute_${LIVE_CAP}"
    else
        HIGHEST="80"
        for cap in 75 80 86 89 90 100 103 120; do
            if has_arch "sm_${cap}"; then
                GENCODES+=(-gencode "arch=compute_${cap},code=sm_${cap}")
                HIGHEST="$cap"
            fi
        done
        if [ ${#GENCODES[@]} -eq 0 ]; then
            GENCODES+=(-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86)
        fi
        GENCODES+=(-gencode "arch=compute_${HIGHEST},code=compute_${HIGHEST}")
        PTX_ARCH="compute_${HIGHEST}"
    fi
fi

echo "Building ChronoEngine CUDA (${GENCODES[*]})..."
nvcc -x cu -std=c++17 --fatbin -O3 "${GENCODES[@]}" "$DIR/chrono_engine_all.gpu" -o "$DIR/chrono_engine_all_cuda.fatbin" &
p1=$!
nvcc -x cu -std=c++17 --ptx -O3 -arch="$PTX_ARCH" "$DIR/chrono_engine_all.gpu" -o "$DIR/chrono_engine_all_cuda.ptx" &
p2=$!
nvcc -x cu -std=c++17 --fatbin -O3 "${GENCODES[@]}" "$DIR/gpu_blas.gpu" -o "$DIR/chrono_blas_cuda.fatbin" &
p3=$!
nvcc -x cu -std=c++17 --ptx -O3 -arch="$PTX_ARCH" "$DIR/gpu_blas.gpu" -o "$DIR/chrono_blas_cuda.ptx" &
p4=$!
g++ -shared -fPIC -O3 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    "$DIR/chrono_engine_host.cpp" -ldl -o "$DIR/libchrono_engine_host.so" &
p5=$!
g++ -shared -fPIC -O3 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    "$DIR/chrono_dropin_shim.cpp" -ldl -o "$DIR/libchrono_dropin_shim.so" &
p6=$!

wait $p1 $p2 $p3 $p4 $p5 $p6
echo "Linux CUDA ChronoEngine build complete."
