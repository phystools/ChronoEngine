// chrono_engine_host.cpp — ChronoEngine Standalone Multi-Vendor GPU Compute Host Runtime
// License: MITNC-1.0 (https://github.com/phystools/ChronoEngine)
//
// Zero compile-time CUDA/HIP SDK dependency; zero OpenMP; never loads amdhip64_7.dll.
// Exports:
//   - `ceng_probe_device_profile` (hardware capability & auto-tuner probe)
//   - `cml_*`  (12 single-pass zero-copy minimal-R/W ML/AI kernels + ChronoFlatArena + PinnedPool)
//   - `cvm_*`  (ChronoVM single-launch persistent bytecode mega-kernel engine)

#define _CRT_SECURE_NO_WARNINGS
#include "gpu_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
    #define HS_EXPORT extern "C" __declspec(dllexport)
#else
    #define HS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

HS_EXPORT int ceng_probe_device_profile(
    const char* backend, int device_id, gpu_sim::GpuDeviceProfile* out_prof)
{
    if (!out_prof) return -1;
    std::string pref = (backend && backend[0]) ? std::string(backend) : std::string("auto");
    std::string dev_name, err;
    auto gpu = gpu_sim::create_gpu_backend(pref, device_id, dev_name, err);
    if (!gpu) return -1;
    *out_prof = gpu->device_profile();
    return 0;
}

#include "chrono_ml_host.hpp"
#include "chrono_vm_host.hpp"
#include "chrono_blas_host.hpp"
