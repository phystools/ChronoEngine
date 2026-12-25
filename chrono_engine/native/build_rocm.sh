#!/usr/bin/env bash
# Turnkey Linux AMD ROCm build for ChronoEngine (RDNA2/3/4, CDNA, APUs)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLANG="${ROCM_CLANG:-/opt/rocm/llvm/bin/clang++}"
if [ ! -x "$CLANG" ]; then CLANG="$(command -v clang++)"; fi

ARCHS="${CHRONO_ROCM_ARCHS:-gfx1032 gfx1035 gfx1100 gfx1103 gfx1200 gfx942}"
for arch in $ARCHS; do
    echo "Compiling chrono_engine_all.gpu -> chrono_engine_all_${arch}.hsaco ..."
    "$CLANG" -x hip -std=c++17 --cuda-device-only -O3 -ffp-contract=fast -fno-fast-math --offload-arch="$arch" \
        -Wall -Wextra -Wno-unused-parameter \
        "$DIR/chrono_engine_all.gpu" -o "$DIR/chrono_engine_all_${arch}.hsaco"
    echo "Compiling gpu_blas.gpu -> chrono_blas_${arch}.hsaco ..."
    "$CLANG" -x hip -std=c++17 --cuda-device-only -O3 -ffp-contract=fast -fno-fast-math --offload-arch="$arch" \
        -Wall -Wextra -Wno-unused-parameter \
        "$DIR/gpu_blas.gpu" -o "$DIR/chrono_blas_${arch}.hsaco"
done

g++ -shared -fPIC -O3 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    "$DIR/chrono_engine_host.cpp" -ldl -o "$DIR/libchrono_engine_host.so"
g++ -shared -fPIC -O3 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    "$DIR/chrono_dropin_shim.cpp" -ldl -o "$DIR/libchrono_dropin_shim.so"
echo "Linux ROCm ChronoEngine build complete."
