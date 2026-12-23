#!/usr/bin/env bash
# Turnkey macOS Apple Silicon Metal 3/4 build for ChronoEngine (M1..M5+)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

clang++ -shared -fPIC -O3 -std=c++20 -ObjC++ -fobjc-arc \
    -framework Metal -framework MetalPerformanceShaders -framework Foundation -framework IOKit \
    "$DIR/metal_backend.mm" "$DIR/chrono_engine_host.cpp" \
    -o "$DIR/libchrono_engine_host.dylib"

echo "macOS Apple Silicon Metal ChronoEngine build complete (runtime .metal + MTLBinaryArchive active)."
