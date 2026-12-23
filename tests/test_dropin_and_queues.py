"""Tests for Chrono Tier 3: Drop-In CUDA/HIP Shim, Vulkan Compute Queue, Linux Bare-Metal & Windows Dry-Run."""

from __future__ import annotations

import ctypes
from ctypes import byref, c_float, c_int, c_size_t, c_uint, c_uint32, c_uint64, c_void_p
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from chrono_engine.autotune import NATIVE_DIR
from chrono_engine.dropin import (
    ChronoDropInShim,
    default_shim_lib_path,
    probe_linux_baremetal,
    probe_vulkan_compute,
    run_vulkan_compute_selftest,
)
from chrono_engine.ml_ops import ref_bias_act
from chrono_engine.win_env_tune import (
    build_full_dry_run_report,
    generate_tuning_proposal,
    inspect_windows_gpu_env,
)


def test_dropin_shim_library_size_and_exports() -> None:
    lib_path = default_shim_lib_path()
    assert lib_path.is_file(), f"Missing built drop-in shim library: {lib_path}"
    size_bytes = lib_path.stat().st_size
    assert size_bytes < 512 * 1024, f"Drop-in shim is unexpectedly large: {size_bytes} bytes"

    shim = ChronoDropInShim(lib_path)
    required_cuda = [
        "cuInit",
        "cuDriverGetVersion",
        "cuDeviceGetCount",
        "cuDeviceGet",
        "cuDeviceGetName",
        "cuCtxCreate_v2",
        "cuCtxDestroy_v2",
        "cuMemAlloc_v2",
        "cuMemFree_v2",
        "cuMemcpyHtoD_v2",
        "cuMemcpyDtoH_v2",
        "cuModuleLoad",
        "cuModuleLoadData",
        "cuModuleLoadDataEx",
        "cuModuleUnload",
        "cuModuleGetFunction",
        "cuLaunchKernel",
        "cuStreamCreate",
        "cuStreamDestroy_v2",
        "cuStreamSynchronize",
        "cuCtxSynchronize",
        "cuDeviceTotalMem_v2",
        "cuDeviceGetAttribute",
        "cuMemAllocHost_v2",
        "cuMemFreeHost",
        "cuMemcpyDtoD_v2",
        "cuMemsetD8_v2",
        "cuEventCreate",
        "cuEventDestroy_v2",
        "cuEventRecord",
        "cuEventSynchronize",
        "cuEventElapsedTime",
        "cuStreamBeginCapture_v2",
        "cuStreamEndCapture",
        "cuGraphInstantiate",
        "cuGraphLaunch",
        "cuGraphExecDestroy",
        "cuGraphDestroy",
        "cudaGetDeviceCount",
        "cudaMalloc",
        "cudaFree",
        "cudaMemcpy",
        "cudaMemset",
        "cudaDeviceSynchronize",
    ]
    required_hip = [
        "hipInit",
        "hipGetDeviceCount",
        "hipSetDevice",
        "hipMalloc",
        "hipFree",
        "hipMemcpy",
        "hipModuleLoad",
        "hipModuleLoadData",
        "hipModuleUnload",
        "hipModuleGetFunction",
        "hipModuleLaunchKernel",
        "hipStreamCreate",
        "hipStreamDestroy",
        "hipStreamSynchronize",
    ]
    required_chrono = [
        "chrono_shim_backend_info",
        "chrono_shim_flush_stream",
        "chrono_shim_parse_hsaco_elf",
        "chrono_shim_vulkan_probe",
        "chrono_shim_vulkan_compute_selftest",
        "chrono_shim_linux_baremetal_probe",
        "chrono_shim_baremetal_packet_selftest",
        "chrono_shim_shutdown",
    ]
    for sym in required_cuda + required_hip + required_chrono:
        assert hasattr(shim.cdll, sym), f"Missing exported symbol: {sym}"


def test_cuda_driver_api_on_live_amd_gpu() -> None:
    hsaco_path = NATIVE_DIR / "chrono_engine_all_gfx1032.hsaco"
    if not hsaco_path.is_file():
        pytest.skip(f"Compiled ROCm module not present: {hsaco_path}")

    with ChronoDropInShim() as shim:
        cdll = shim.cdll

    # Execute strictly through standard NVIDIA CUDA Driver API C symbols!
    assert cdll.cuInit(c_uint(0)) == 0

    ver = c_int(0)
    assert cdll.cuDriverGetVersion(byref(ver)) == 0
    assert ver.value >= 12000

    dev_cnt = c_int(0)
    assert cdll.cuDeviceGetCount(byref(dev_cnt)) == 0
    assert dev_cnt.value >= 1

    dev = c_int(-1)
    assert cdll.cuDeviceGet(byref(dev), c_int(0)) == 0
    assert dev.value == 0

    name_buf = ctypes.create_string_buffer(128)
    assert cdll.cuDeviceGetName(name_buf, c_int(len(name_buf)), dev) == 0
    assert len(name_buf.value) > 0

    info = shim.backend_info()
    assert info.initialized
    if sys.platform == "win32":
        assert info.high_res_timer_active

    ctx = c_void_p(0)
    assert cdll.cuCtxCreate_v2(byref(ctx), c_uint(0), dev) == 0
    assert ctx.value

    stream = c_void_p(0)
    assert cdll.cuStreamCreate(byref(stream), c_uint(0)) == 0

    # Small safe shape (N=256) to keep RX 6800S WDDM latency sub-millisecond
    M, D = 16, 16
    N = M * D
    rng = np.random.default_rng(42)
    x = np.ascontiguousarray(rng.standard_normal((M, D), dtype=np.float32))
    bias = np.ascontiguousarray(rng.standard_normal((D,), dtype=np.float32))
    y_out = np.zeros((M, D), dtype=np.float32)

    d_x = c_uint64(0)
    d_b = c_uint64(0)
    d_y = c_uint64(0)
    assert cdll.cuMemAlloc_v2(byref(d_x), c_size_t(x.nbytes)) == 0
    assert cdll.cuMemAlloc_v2(byref(d_b), c_size_t(bias.nbytes)) == 0
    assert cdll.cuMemAlloc_v2(byref(d_y), c_size_t(y_out.nbytes)) == 0

    mod_file = c_void_p(0)
    mod_mem = c_void_p(0)
    try:
        assert cdll.cuMemcpyHtoD_v2(d_x, c_void_p(x.ctypes.data), c_size_t(x.nbytes)) == 0
        assert cdll.cuMemcpyHtoD_v2(d_b, c_void_p(bias.ctypes.data), c_size_t(bias.nbytes)) == 0

        # 1) Test cuModuleLoad (from file) with GELU (act_mode = 0)
        assert cdll.cuModuleLoad(byref(mod_file), str(hsaco_path).encode("utf-8")) == 0
        fn_file = c_void_p(0)
        assert cdll.cuModuleGetFunction(byref(fn_file), mod_file, b"chrono_ml_bias_act_f32") == 0

        p_x = c_uint64(d_x.value)
        p_b = c_uint64(d_b.value)
        p_y = c_uint64(d_y.value)
        p_m = c_uint32(M)
        p_d = c_uint32(D)
        p_act_gelu = c_uint32(0)
        args_t = c_void_p * 6
        kparams = args_t(
            ctypes.addressof(p_x),
            ctypes.addressof(p_b),
            ctypes.addressof(p_y),
            ctypes.addressof(p_m),
            ctypes.addressof(p_d),
            ctypes.addressof(p_act_gelu),
        )
        assert (
            cdll.cuLaunchKernel(
                fn_file,
                c_uint((N + 255) // 256), c_uint(1), c_uint(1),
                c_uint(256), c_uint(1), c_uint(1),
                c_uint(0),
                stream,
                kparams,
                None,
            )
            == 0
        )
        assert cdll.cuStreamSynchronize(stream) == 0
        assert cdll.cuMemcpyDtoH_v2(c_void_p(y_out.ctypes.data), d_y, c_size_t(y_out.nbytes)) == 0

        expected_gelu = ref_bias_act(x, bias, "gelu")
        max_diff_gelu = float(np.max(np.abs(y_out - expected_gelu)))
        assert max_diff_gelu < 1e-6, f"CUDA-shim GELU mismatch: {max_diff_gelu}"

        # 2) Test cuModuleLoadData (in-memory HSACO image) with ReLU (act_mode = 3)
        raw_img = hsaco_path.read_bytes()
        img_buf = ctypes.create_string_buffer(raw_img, len(raw_img))
        assert cdll.cuModuleLoadData(byref(mod_mem), ctypes.cast(img_buf, c_void_p)) == 0
        fn_mem = c_void_p(0)
        assert cdll.cuModuleGetFunction(byref(fn_mem), mod_mem, b"chrono_ml_bias_act_f32") == 0

        p_act_relu = c_uint32(3)
        kparams_relu = args_t(
            ctypes.addressof(p_x),
            ctypes.addressof(p_b),
            ctypes.addressof(p_y),
            ctypes.addressof(p_m),
            ctypes.addressof(p_d),
            ctypes.addressof(p_act_relu),
        )
        assert (
            cdll.cuLaunchKernel(
                fn_mem,
                c_uint((N + 255) // 256), c_uint(1), c_uint(1),
                c_uint(256), c_uint(1), c_uint(1),
                c_uint(0),
                stream,
                kparams_relu,
                None,
            )
            == 0
        )
        assert cdll.cuStreamSynchronize(stream) == 0
        assert cdll.cuMemcpyDtoH_v2(c_void_p(y_out.ctypes.data), d_y, c_size_t(y_out.nbytes)) == 0

        expected_relu = ref_bias_act(x, bias, "relu")
        max_diff_relu = float(np.max(np.abs(y_out - expected_relu)))
        assert max_diff_relu == 0.0, f"CUDA-shim ReLU mismatch: {max_diff_relu}"

        # 3) Test standard HIP C-ABI path (`hipMemcpy` + `hipModuleLaunchKernel`) with SiLU (act_mode = 1)
        p_act_silu = c_uint32(1)
        kparams_silu = args_t(
            ctypes.addressof(p_x),
            ctypes.addressof(p_b),
            ctypes.addressof(p_y),
            ctypes.addressof(p_m),
            ctypes.addressof(p_d),
            ctypes.addressof(p_act_silu),
        )
        assert (
            cdll.hipModuleLaunchKernel(
                fn_mem,
                c_uint((N + 255) // 256), c_uint(1), c_uint(1),
                c_uint(256), c_uint(1), c_uint(1),
                c_uint(0),
                stream,
                kparams_silu,
                None,
            )
            == 0
        )
        assert cdll.hipStreamSynchronize(stream) == 0
        assert cdll.hipMemcpy(c_void_p(y_out.ctypes.data), c_void_p(d_y.value), c_size_t(y_out.nbytes), c_int(2)) == 0

        expected_silu = ref_bias_act(x, bias, "silu")
        max_diff_silu = float(np.max(np.abs(y_out - expected_silu)))
        assert max_diff_silu < 1e-6, f"HIP-shim SiLU mismatch: {max_diff_silu}"
    finally:
        if mod_mem.value:
            cdll.cuModuleUnload(mod_mem)
        if mod_file.value:
            cdll.cuModuleUnload(mod_file)
        cdll.cuMemFree_v2(d_y)
        cdll.cuMemFree_v2(d_b)
        cdll.cuMemFree_v2(d_x)
        cdll.cuStreamDestroy_v2(stream)
        cdll.cuCtxDestroy_v2(ctx)


def test_vulkan_compute_queue_probe_and_live_spirv_dispatch() -> None:
    report = probe_vulkan_compute()
    if not sys.platform.startswith("win") and (not report.loader_loaded or not report.available):
        pytest.skip(f"Headless/non-GPU environment without Vulkan compute ICD: {report.error}")
    assert report.loader_loaded, f"Vulkan loader failed: {report.error}"
    assert report.available, f"No Vulkan compute devices found: {report.error}"
    assert len(report.devices) >= 1

    # Verify every enumerated GPU has a valid VK_QUEUE_COMPUTE_BIT queue family
    compute_devs = [d for d in report.devices if d.compute_queue_family >= 0 and d.compute_queue_count > 0]
    assert len(compute_devs) >= 1

    if sys.platform == "win32":
        names = [d.device_name for d in compute_devs]
        assert any("6800S" in n or "Radeon" in n or "AMD" in n or "NVIDIA" in n for n in names), (
            f"Unexpected Vulkan compute devices: {names}"
        )

    # Execute a live raw SPIR-V compute shader (`y[i] = 2*x[i] + 1`, N=256) on every discovered compute GPU!
    for dev in compute_devs:
        res = run_vulkan_compute_selftest(device_index=dev.device_index, count=256)
        assert res.ok, f"Vulkan compute self-test failed on {dev.device_name}: {res.error}"
        assert res.max_abs_err < 1e-6, f"Vulkan compute parity error on {dev.device_name}: {res.max_abs_err}"
        assert len(res.device_name) > 0


def test_linux_baremetal_probe_and_header_hygiene() -> None:
    rep = probe_linux_baremetal()
    assert rep.platform == sys.platform
    if not sys.platform.startswith("linux"):
        assert rep.kfd_available is False
        assert rep.nv_available is False
        assert "Linux" in rep.kfd_status
        assert "Linux" in rep.nv_status

    # Verify HSA AQL 64-byte packet ring + doorbell commit & NVIDIA QMD v4 + GPFIFO bitfield encoders
    shim = ChronoDropInShim()
    assert shim.cdll.chrono_shim_baremetal_packet_selftest() == 0

    # Verify pure LF on all three owned C++ native files
    for fname in ("chrono_baremetal_linux.hpp", "chrono_win_queue.hpp", "chrono_dropin_shim.cpp"):
        raw = (NATIVE_DIR / fname).read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {fname}"
        assert b"amdhip64_7.dll" not in raw, f"Forbidden amdhip64_7.dll reference in {fname}"


def test_win_env_tune_strict_readonly_dry_run() -> None:
    # 1) Direct Python API: strictly read-only dry-run (also supports device_id=1 iGPU!)
    insp = inspect_windows_gpu_env(device_id=0)
    insp1 = inspect_windows_gpu_env(device_id=1)
    assert insp1.dry_run is True and insp1.read_only_verified is True
    assert insp.dry_run is True
    assert insp.read_only_verified is True
    assert set(insp.graphics_drivers.keys()) == {"HwSchMode", "TdrDelay", "TdrDdiDelay", "TdrLevel"}
    assert "amdhip64_6.dll" in insp.runtime_dlls
    assert "vulkan-1.dll" in insp.runtime_dlls
    assert "d3d12.dll" in insp.runtime_dlls
    assert "nvcuda.dll" in insp.runtime_dlls

    prop = generate_tuning_proposal(insp)
    assert prop.dry_run is True
    assert "DRY-RUN" in prop.apply_script_ps1
    assert "Rollback" in prop.rollback_script_ps1

    full = build_full_dry_run_report()
    encoded = json.dumps(full)
    parsed = json.loads(encoded)
    assert parsed["inspection"]["read_only_verified"] is True
    assert parsed["proposal"]["dry_run"] is True

    # 2) CLI --dry-run --json exits cleanly and returns valid JSON
    proc = subprocess.run(
        [sys.executable, "-m", "chrono_engine.win_env_tune", "--dry-run", "--json"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"win_env_tune CLI failed: {proc.stderr}"
    cli_data = json.loads(proc.stdout)
    assert cli_data["inspection"]["dry_run"] is True
    assert cli_data["proposal"]["dry_run"] is True

    # 3) Safety interlock: non-interactive --apply-confirmed MUST refuse to mutate Windows!
    guard_proc = subprocess.run(
        [sys.executable, "-m", "chrono_engine.win_env_tune", "--apply-confirmed", "--json"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert guard_proc.returncode == 0
    assert "Refusing to apply Windows registry changes" in guard_proc.stderr
    assert json.loads(guard_proc.stdout)["proposal"]["dry_run"] is True


def test_dropin_elf_loader_cuda_runtime_graphs_and_ptx_on_amd() -> None:
    """Verify C++ ELF64 KFD loader, libcudart drop-in, CUDA Graphs, and raw PTX execution on AMD."""
    from chrono_engine.isa import (
        emit_ptx_vec_fma_f32,
        emit_rdna2_ml_suite_hsaco,
        ref_vec_fma_f32,
    )

    with ChronoDropInShim() as shim:
        cdll = shim.cdll

    # 1. Pure-C++ zero-dependency ELF64 .hsaco KFD loader check (works on ALL OSes / CPU-only CI!)
    suite_hsaco = emit_rdna2_ml_suite_hsaco("gfx1032")
    elf_info = shim.parse_hsaco_elf(suite_hsaco)
    assert elf_info.ok, f"ELF64 parse failed: {elf_info.error}"
    assert elf_info.num_kernels == 6
    assert elf_info.num_segments >= 2
    assert elf_info.image_span_bytes > 0
    assert elf_info.first_scratch_bytes == 0
    assert elf_info.first_wave32 == 1

    hsaco_path = NATIVE_DIR / "chrono_engine_all_gfx1032.hsaco"
    if not hsaco_path.is_file():
        return

    assert cdll.cuInit(c_uint(0)) == 0
    info = shim.backend_info()
    if not info.initialized:
        return

    # 2. CUDA Runtime API (libcudart drop-in: cudaMalloc / cudaMemset / cudaMemcpy / cudaDeviceSynchronize)
    cnt = c_int(0)
    assert cdll.cudaGetDeviceCount(byref(cnt)) == 0 and cnt.value >= 1
    d_buf = c_void_p(0)
    assert cdll.cudaMalloc(byref(d_buf), c_size_t(1024)) == 0
    try:
        assert cdll.cudaMemset(d_buf, c_int(0), c_size_t(1024)) == 0
        host_in = np.arange(256, dtype=np.float32)
        host_out = np.zeros(256, dtype=np.float32)
        assert cdll.cudaMemcpy(d_buf, c_void_p(host_in.ctypes.data), c_size_t(1024), c_int(1)) == 0
        assert cdll.cudaMemcpy(c_void_p(host_out.ctypes.data), d_buf, c_size_t(1024), c_int(2)) == 0
        assert cdll.cudaDeviceSynchronize() == 0
        assert np.array_equal(host_in, host_out)
    finally:
        cdll.cudaFree(d_buf)

    # 3. Raw NVIDIA PTX -> AMD RDNA2 direct loading through CUDA Driver API + CUDA Graph Capture/Replay!
    n = 1024
    rng = np.random.default_rng(999)
    a = np.ascontiguousarray(rng.standard_normal(n).astype(np.float32))
    b = np.ascontiguousarray(rng.standard_normal(n).astype(np.float32))
    c = np.ascontiguousarray(rng.standard_normal(n).astype(np.float32))
    out = np.zeros(n, dtype=np.float32)

    stream = c_void_p(0)
    ev0, ev1 = c_void_p(0), c_void_p(0)
    assert cdll.cuStreamCreate(byref(stream), c_uint(0)) == 0
    assert cdll.cuEventCreate(byref(ev0), c_uint(0)) == 0
    assert cdll.cuEventCreate(byref(ev1), c_uint(0)) == 0

    da, db, dc, dout = c_uint64(0), c_uint64(0), c_uint64(0), c_uint64(0)
    assert cdll.cuMemAlloc_v2(byref(da), c_size_t(a.nbytes)) == 0
    assert cdll.cuMemAlloc_v2(byref(db), c_size_t(b.nbytes)) == 0
    assert cdll.cuMemAlloc_v2(byref(dc), c_size_t(c.nbytes)) == 0
    assert cdll.cuMemAlloc_v2(byref(dout), c_size_t(out.nbytes)) == 0

    mod_ptx = 0
    graph = 0
    gexec = 0
    stream_int = int(stream.value or 0)
    try:
        assert cdll.cuMemcpyHtoD_v2(da, c_void_p(a.ctypes.data), c_size_t(a.nbytes)) == 0
        assert cdll.cuMemcpyHtoD_v2(db, c_void_p(b.ctypes.data), c_size_t(b.nbytes)) == 0
        assert cdll.cuMemcpyHtoD_v2(dc, c_void_p(c.ctypes.data), c_size_t(c.nbytes)) == 0

        mod_ptx = shim.cu_module_load_ptx(emit_ptx_vec_fma_f32("sm_80"))
        fn = shim.cu_module_get_function(mod_ptx, "chrono_ptx_vec_fma_f32")

        pa, pb, pc, po, pn = c_uint64(da.value), c_uint64(db.value), c_uint64(dc.value), c_uint64(dout.value), c_uint32(n)
        kparams = [pa, pb, pc, po, pn]

        # Capture a 2-launch CUDA Graph and replay it with event timing + nonblocking flush!
        shim.cu_stream_begin_capture(stream_int)
        for _ in range(2):
            shim.cu_launch_kernel(
                fn,
                grid=((n + 255) // 256, 1, 1),
                block=(256, 1, 1),
                kernel_params=kparams,
                stream=stream_int,
            )
        graph = shim.cu_stream_end_capture(stream_int)
        gexec = shim.cu_graph_instantiate(graph)

        assert cdll.cuEventRecord(ev0, stream) == 0
        shim.cu_graph_launch(gexec, stream_int)
        assert cdll.cuEventRecord(ev1, stream) == 0
        shim.flush_stream(stream_int)
        assert cdll.cuEventSynchronize(ev1) == 0

        ms = c_float(-1.0)
        assert cdll.cuEventElapsedTime(byref(ms), ev0, ev1) == 0
        assert ms.value >= 0.0

        assert cdll.cuMemcpyDtoH_v2(c_void_p(out.ctypes.data), dout, c_size_t(out.nbytes)) == 0
        assert float(np.max(np.abs(out - ref_vec_fma_f32(a, b, c)))) == 0.0
    finally:
        if gexec:
            shim.cu_graph_exec_destroy(gexec)
        if graph:
            shim.cu_graph_destroy(graph)
        if mod_ptx:
            shim.cu_module_unload(mod_ptx)
        cdll.cuMemFree_v2(dout)
        cdll.cuMemFree_v2(dc)
        cdll.cuMemFree_v2(db)
        cdll.cuMemFree_v2(da)
        cdll.cuEventDestroy_v2(ev1)
        cdll.cuEventDestroy_v2(ev0)
        cdll.cuStreamDestroy_v2(stream)
