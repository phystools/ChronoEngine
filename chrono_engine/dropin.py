"""Chrono Tier 3 — Lightweight Drop-In CUDA/HIP C-ABI Shim & Hardware Queue Probes.

SPDX-License-Identifier: MITNC-1.0

Provides:
  - `ChronoDropInShim`: Python wrapper over `chrono_dropin_shim` (`.dll`/`.so`/`.dylib`)
    exposing BOTH standard NVIDIA CUDA Driver API (`cuInit`, `cuMemAlloc_v2`,
    `cuModuleLoad`, `cuModuleLoadData`, `cuLaunchKernel`, ...) AND AMD HIP C-ABI
    (`hipInit`, `hipMalloc`, `hipModuleLoadData`, `hipModuleLaunchKernel`, ...),
    transparently routed through Chrono's `GpuBackend` (AMD ROCm via `amdhip64_6.dll`
    only, NVIDIA CUDA, or Apple Metal) with `ScopedWinHighResTimer` & WDDM non-stall sync.
  - `probe_vulkan_compute()` & `run_vulkan_compute_selftest()`:
    Sanctioned, zero-ROCm, zero-CUDA, zero-DirectML Vulkan 1.x hardware compute queue
    discovery and live SPIR-V dispatch via `vulkan-1.dll` / `libvulkan.so.1`.
  - `probe_linux_baremetal()`:
    Diagnostic probe for Linux bare-metal `/dev/kfd` HSA AQL and `/dev/nvidia*` QMD queues.
"""

from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    byref,
    c_char,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_int32,
    c_size_t,
    c_uint,
    c_uint32,
    c_uint64,
    c_void_p,
)
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from .autotune import shared_lib_path

_VK_DEVICE_TYPE_NAMES: dict[int, str] = {
    0: "OTHER",
    1: "INTEGRATED_GPU",
    2: "DISCRETE_GPU",
    3: "VIRTUAL_GPU",
    4: "CPU",
}


class _ChronoShimBackendInfoC(ctypes.Structure):
    _fields_ = [
        ("initialized", c_int32),
        ("device_id", c_int32),
        ("device_count", c_int32),
        ("num_multiprocessors", c_int32),
        ("wave_size", c_int32),
        ("high_res_timer_active", c_int32),
        ("total_vram_bytes", c_uint64),
        ("backend", c_char * 32),
        ("device_name", c_char * 128),
        ("arch_name", c_char * 64),
        ("blas_name", c_char * 64),
        ("last_error", c_char * 128),
    ]


class _VulkanDeviceInfoC(ctypes.Structure):
    _fields_ = [
        ("device_index", c_int32),
        ("vendor_id", c_uint32),
        ("device_id", c_uint32),
        ("device_type", c_uint32),
        ("api_version", c_uint32),
        ("driver_version", c_uint32),
        ("compute_queue_family", c_int32),
        ("compute_queue_count", c_uint32),
        ("has_dedicated_compute_queue", c_int32),
        ("device_local_vram_bytes", c_uint64),
        ("device_name", c_char * 128),
    ]


class _VulkanProbeResultC(ctypes.Structure):
    _fields_ = [
        ("available", c_int32),
        ("loader_loaded", c_int32),
        ("device_count", c_uint32),
        ("devices", _VulkanDeviceInfoC * 8),
        ("error", c_char * 128),
    ]


class _KfdProbeInfoC(ctypes.Structure):
    _fields_ = [
        ("available", c_int32),
        ("major_version", c_uint32),
        ("minor_version", c_uint32),
        ("topology_nodes", c_int32),
        ("drm_render_nodes", c_int32),
        ("status", c_char * 128),
    ]


class _NvProbeInfoC(ctypes.Structure):
    _fields_ = [
        ("available", c_int32),
        ("nvidiactl_present", c_int32),
        ("nvidia0_present", c_int32),
        ("nvidia_uvm_present", c_int32),
        ("open_rm_hint", c_int32),
        ("driver_version", c_char * 64),
        ("status", c_char * 128),
    ]


class _LinuxBaremetalProbeResultC(ctypes.Structure):
    _fields_ = [
        ("kfd", _KfdProbeInfoC),
        ("nv", _NvProbeInfoC),
    ]


class _HsacoElfSummaryC(ctypes.Structure):
    _fields_ = [
        ("ok", c_int32),
        ("e_flags", c_uint32),
        ("num_segments", c_uint32),
        ("num_kernels", c_uint32),
        ("image_span_bytes", c_uint64),
        ("first_lds_bytes", c_uint32),
        ("first_scratch_bytes", c_uint32),
        ("first_kernarg_size", c_uint32),
        ("first_wave32", c_uint32),
        ("first_kd_vaddr", c_uint64),
        ("first_entry_vaddr", c_uint64),
        ("first_kernel_name", c_char * 96),
        ("error", c_char * 128),
    ]


@dataclass(frozen=True)
class HsacoElfInfo:
    ok: bool
    e_flags: int
    num_segments: int
    num_kernels: int
    image_span_bytes: int
    first_lds_bytes: int
    first_scratch_bytes: int
    first_kernarg_size: int
    first_wave32: bool
    first_kd_vaddr: int
    first_entry_vaddr: int
    first_kernel_name: str
    error: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShimBackendInfo:
    initialized: bool
    backend: str
    device_name: str
    arch_name: str
    blas_name: str
    device_id: int
    device_count: int
    num_multiprocessors: int
    wave_size: int
    total_vram_bytes: int
    high_res_timer_active: bool
    last_error: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VulkanDeviceInfo:
    device_index: int
    vendor_id: int
    device_id: int
    device_type: int
    device_type_name: str
    api_version: int
    api_version_str: str
    driver_version: int
    compute_queue_family: int
    compute_queue_count: int
    has_dedicated_compute_queue: bool
    device_local_vram_bytes: int
    device_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VulkanProbeReport:
    available: bool
    loader_loaded: bool
    devices: tuple[VulkanDeviceInfo, ...]
    error: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["devices"] = [dev.to_dict() for dev in self.devices]
        return d


@dataclass(frozen=True)
class VulkanComputeSelftestResult:
    ok: bool
    device_name: str
    count: int
    max_abs_err: float
    elapsed_ms: float
    error: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LinuxBaremetalReport:
    platform: str
    kfd_available: bool
    kfd_major: int
    kfd_minor: int
    kfd_topology_nodes: int
    drm_render_nodes: int
    kfd_status: str
    nv_available: bool
    nv_nvidiactl: bool
    nv_nvidia0: bool
    nv_uvm: bool
    nv_open_rm_hint: bool
    nv_driver_version: str
    nv_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _decode_cstr(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace").rstrip("\x00")


def _format_vk_api_version(v: int) -> str:
    major = (v >> 22) & 0x7F
    minor = (v >> 12) & 0x3FF
    patch = v & 0xFFF
    return f"{major}.{minor}.{patch}"


def default_shim_lib_path() -> Path:
    return shared_lib_path("chrono_dropin_shim")


def _load_shim_cdll(lib_path: Path | str | None = None) -> tuple[Path, ctypes.CDLL]:
    p = Path(lib_path) if lib_path is not None else default_shim_lib_path()
    if not p.exists():
        raise FileNotFoundError(f"Chrono drop-in shim library not found: {p}")
    lib = ctypes.CDLL(str(p))
    return p, lib


def _bind_shim_prototypes(lib: ctypes.CDLL) -> None:
    # CUDA Driver API symbols
    lib.cuInit.argtypes = [c_uint]
    lib.cuInit.restype = c_int

    lib.cuDriverGetVersion.argtypes = [POINTER(c_int)]
    lib.cuDriverGetVersion.restype = c_int

    lib.cuDeviceGetCount.argtypes = [POINTER(c_int)]
    lib.cuDeviceGetCount.restype = c_int

    lib.cuDeviceGet.argtypes = [POINTER(c_int), c_int]
    lib.cuDeviceGet.restype = c_int

    lib.cuDeviceGetName.argtypes = [c_char_p, c_int, c_int]
    lib.cuDeviceGetName.restype = c_int

    lib.cuCtxCreate_v2.argtypes = [POINTER(c_void_p), c_uint, c_int]
    lib.cuCtxCreate_v2.restype = c_int

    lib.cuCtxDestroy_v2.argtypes = [c_void_p]
    lib.cuCtxDestroy_v2.restype = c_int

    lib.cuMemAlloc_v2.argtypes = [POINTER(c_uint64), c_size_t]
    lib.cuMemAlloc_v2.restype = c_int

    lib.cuMemFree_v2.argtypes = [c_uint64]
    lib.cuMemFree_v2.restype = c_int

    lib.cuMemcpyHtoD_v2.argtypes = [c_uint64, c_void_p, c_size_t]
    lib.cuMemcpyHtoD_v2.restype = c_int

    lib.cuMemcpyDtoH_v2.argtypes = [c_void_p, c_uint64, c_size_t]
    lib.cuMemcpyDtoH_v2.restype = c_int

    lib.cuModuleLoad.argtypes = [POINTER(c_void_p), c_char_p]
    lib.cuModuleLoad.restype = c_int

    lib.cuModuleLoadData.argtypes = [POINTER(c_void_p), c_void_p]
    lib.cuModuleLoadData.restype = c_int

    lib.cuModuleLoadDataEx.argtypes = [POINTER(c_void_p), c_void_p, c_uint, POINTER(c_int), POINTER(c_void_p)]
    lib.cuModuleLoadDataEx.restype = c_int

    lib.cuModuleUnload.argtypes = [c_void_p]
    lib.cuModuleUnload.restype = c_int

    lib.cuModuleGetFunction.argtypes = [POINTER(c_void_p), c_void_p, c_char_p]
    lib.cuModuleGetFunction.restype = c_int

    lib.cuLaunchKernel.argtypes = [
        c_void_p,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint, c_void_p, POINTER(c_void_p), POINTER(c_void_p),
    ]
    lib.cuLaunchKernel.restype = c_int

    lib.cuStreamCreate.argtypes = [POINTER(c_void_p), c_uint]
    lib.cuStreamCreate.restype = c_int

    lib.cuStreamDestroy_v2.argtypes = [c_void_p]
    lib.cuStreamDestroy_v2.restype = c_int

    lib.cuStreamSynchronize.argtypes = [c_void_p]
    lib.cuStreamSynchronize.restype = c_int

    # AMD HIP C-ABI symbols
    lib.hipInit.argtypes = [c_uint]
    lib.hipInit.restype = c_int

    lib.hipGetDeviceCount.argtypes = [POINTER(c_int)]
    lib.hipGetDeviceCount.restype = c_int

    lib.hipSetDevice.argtypes = [c_int]
    lib.hipSetDevice.restype = c_int

    lib.hipMalloc.argtypes = [POINTER(c_void_p), c_size_t]
    lib.hipMalloc.restype = c_int

    lib.hipFree.argtypes = [c_void_p]
    lib.hipFree.restype = c_int

    lib.hipMemcpy.argtypes = [c_void_p, c_void_p, c_size_t, c_int]
    lib.hipMemcpy.restype = c_int

    lib.hipModuleLoad.argtypes = [POINTER(c_void_p), c_char_p]
    lib.hipModuleLoad.restype = c_int

    lib.hipModuleLoadData.argtypes = [POINTER(c_void_p), c_void_p]
    lib.hipModuleLoadData.restype = c_int

    lib.hipModuleUnload.argtypes = [c_void_p]
    lib.hipModuleUnload.restype = c_int

    lib.hipModuleGetFunction.argtypes = [POINTER(c_void_p), c_void_p, c_char_p]
    lib.hipModuleGetFunction.restype = c_int

    lib.hipModuleLaunchKernel.argtypes = [
        c_void_p,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint, c_void_p, POINTER(c_void_p), POINTER(c_void_p),
    ]
    lib.hipModuleLaunchKernel.restype = c_int

    lib.hipStreamCreate.argtypes = [POINTER(c_void_p)]
    lib.hipStreamCreate.restype = c_int

    lib.hipStreamDestroy.argtypes = [c_void_p]
    lib.hipStreamDestroy.restype = c_int

    lib.hipStreamSynchronize.argtypes = [c_void_p]
    lib.hipStreamSynchronize.restype = c_int

    # Chrono shim diagnostics & probes
    lib.chrono_shim_backend_info.argtypes = [POINTER(_ChronoShimBackendInfoC)]
    lib.chrono_shim_backend_info.restype = c_int

    lib.chrono_shim_vulkan_probe.argtypes = [POINTER(_VulkanProbeResultC)]
    lib.chrono_shim_vulkan_probe.restype = c_int

    lib.chrono_shim_vulkan_compute_selftest.argtypes = [
        c_int, c_uint32, POINTER(c_float), POINTER(c_double),
        ctypes.c_char_p, c_size_t, ctypes.c_char_p, c_size_t,
    ]
    lib.chrono_shim_vulkan_compute_selftest.restype = c_int

    lib.chrono_shim_linux_baremetal_probe.argtypes = [POINTER(_LinuxBaremetalProbeResultC)]
    lib.chrono_shim_linux_baremetal_probe.restype = c_int

    lib.chrono_shim_baremetal_packet_selftest.argtypes = []
    lib.chrono_shim_baremetal_packet_selftest.restype = c_int

    lib.chrono_shim_shutdown.argtypes = []
    lib.chrono_shim_shutdown.restype = c_int

    # Extended CUDA Driver API (Graphs, Events, Async Memcpy, Pinned Host) + CUDA Runtime + ELF64 Parser
    if hasattr(lib, "cuStreamBeginCapture_v2"):
        lib.cuStreamBeginCapture_v2.argtypes = [c_void_p, c_int]
        lib.cuStreamBeginCapture_v2.restype = c_int
        lib.cuStreamEndCapture.argtypes = [c_void_p, POINTER(c_void_p)]
        lib.cuStreamEndCapture.restype = c_int
        lib.cuGraphInstantiate.argtypes = [POINTER(c_void_p), c_void_p, POINTER(c_void_p), c_char_p, c_size_t]
        lib.cuGraphInstantiate.restype = c_int
        lib.cuGraphLaunch.argtypes = [c_void_p, c_void_p]
        lib.cuGraphLaunch.restype = c_int
        lib.cuGraphExecDestroy.argtypes = [c_void_p]
        lib.cuGraphExecDestroy.restype = c_int
        lib.cuGraphDestroy.argtypes = [c_void_p]
        lib.cuGraphDestroy.restype = c_int
        lib.cuEventCreate.argtypes = [POINTER(c_void_p), c_uint]
        lib.cuEventCreate.restype = c_int
        lib.cuEventDestroy_v2.argtypes = [c_void_p]
        lib.cuEventDestroy_v2.restype = c_int
        lib.cuEventRecord.argtypes = [c_void_p, c_void_p]
        lib.cuEventRecord.restype = c_int
        lib.cuEventSynchronize.argtypes = [c_void_p]
        lib.cuEventSynchronize.restype = c_int
        lib.cuEventElapsedTime.argtypes = [POINTER(c_float), c_void_p, c_void_p]
        lib.cuEventElapsedTime.restype = c_int
        lib.cuMemAllocHost_v2.argtypes = [POINTER(c_void_p), c_size_t]
        lib.cuMemAllocHost_v2.restype = c_int
        lib.cuMemFreeHost.argtypes = [c_void_p]
        lib.cuMemFreeHost.restype = c_int
        lib.cuMemcpyHtoDAsync_v2.argtypes = [c_uint64, c_void_p, c_size_t, c_void_p]
        lib.cuMemcpyHtoDAsync_v2.restype = c_int
        lib.cuMemcpyDtoHAsync_v2.argtypes = [c_void_p, c_uint64, c_size_t, c_void_p]
        lib.cuMemcpyDtoHAsync_v2.restype = c_int
        lib.cuMemcpyDtoDAsync_v2.argtypes = [c_uint64, c_uint64, c_size_t, c_void_p]
        lib.cuMemcpyDtoDAsync_v2.restype = c_int
        lib.cuCtxSynchronize.argtypes = []
        lib.cuCtxSynchronize.restype = c_int
        lib.cudaMalloc.argtypes = [POINTER(c_void_p), c_size_t]
        lib.cudaMalloc.restype = c_int
        lib.cudaFree.argtypes = [c_void_p]
        lib.cudaFree.restype = c_int
        lib.cudaMemcpy.argtypes = [c_void_p, c_void_p, c_size_t, c_int]
        lib.cudaMemcpy.restype = c_int
        lib.cudaDeviceSynchronize.argtypes = []
        lib.cudaDeviceSynchronize.restype = c_int
        lib.chrono_shim_flush_stream.argtypes = [c_void_p]
        lib.chrono_shim_flush_stream.restype = c_int
        lib.chrono_shim_parse_hsaco_elf.argtypes = [c_void_p, c_size_t, POINTER(_HsacoElfSummaryC)]
        lib.chrono_shim_parse_hsaco_elf.restype = c_int


class ChronoDropInShim:
    """High-level Python interface to `chrono_dropin_shim` CUDA/HIP C-ABI replacement."""

    def __init__(self, lib_path: Path | str | None = None) -> None:
        self.lib_path, self.cdll = _load_shim_cdll(lib_path)
        _bind_shim_prototypes(self.cdll)

    @staticmethod
    def _check(rc: int, op: str) -> None:
        if rc != 0:
            raise RuntimeError(f"ChronoDropInShim.{op} failed with code {rc}")

    # --- CUDA Driver API wrappers ---

    def cu_init(self, flags: int = 0) -> None:
        self._check(int(self.cdll.cuInit(c_uint(flags))), "cuInit")

    def cu_driver_get_version(self) -> int:
        v = c_int(0)
        self._check(int(self.cdll.cuDriverGetVersion(byref(v))), "cuDriverGetVersion")
        return int(v.value)

    def cu_device_get_count(self) -> int:
        cnt = c_int(0)
        self._check(int(self.cdll.cuDeviceGetCount(byref(cnt))), "cuDeviceGetCount")
        return int(cnt.value)

    def cu_device_get(self, ordinal: int = 0) -> int:
        dev = c_int(0)
        self._check(int(self.cdll.cuDeviceGet(byref(dev), c_int(ordinal))), "cuDeviceGet")
        return int(dev.value)

    def cu_device_get_name(self, dev: int = 0) -> str:
        buf = ctypes.create_string_buffer(256)
        self._check(int(self.cdll.cuDeviceGetName(buf, c_int(len(buf)), c_int(dev))), "cuDeviceGetName")
        return buf.value.decode("utf-8", errors="replace")

    def cu_ctx_create(self, flags: int = 0, dev: int = 0) -> int:
        ctx = c_void_p(0)
        self._check(int(self.cdll.cuCtxCreate_v2(byref(ctx), c_uint(flags), c_int(dev))), "cuCtxCreate_v2")
        return int(ctx.value or 0)

    def cu_ctx_destroy(self, ctx: int) -> None:
        self._check(int(self.cdll.cuCtxDestroy_v2(c_void_p(ctx))), "cuCtxDestroy_v2")

    def cu_mem_alloc(self, nbytes: int) -> int:
        dptr = c_uint64(0)
        self._check(int(self.cdll.cuMemAlloc_v2(byref(dptr), c_size_t(nbytes))), "cuMemAlloc_v2")
        return int(dptr.value)

    def cu_mem_free(self, dptr: int) -> None:
        self._check(int(self.cdll.cuMemFree_v2(c_uint64(dptr))), "cuMemFree_v2")

    def cu_memcpy_htod(self, dst_dev: int, src_host_ptr: int, nbytes: int) -> None:
        self._check(
            int(self.cdll.cuMemcpyHtoD_v2(c_uint64(dst_dev), c_void_p(src_host_ptr), c_size_t(nbytes))),
            "cuMemcpyHtoD_v2",
        )

    def cu_memcpy_dtoh(self, dst_host_ptr: int, src_dev: int, nbytes: int) -> None:
        self._check(
            int(self.cdll.cuMemcpyDtoH_v2(c_void_p(dst_host_ptr), c_uint64(src_dev), c_size_t(nbytes))),
            "cuMemcpyDtoH_v2",
        )

    def cu_module_load(self, path: Path | str) -> int:
        mod = c_void_p(0)
        enc = str(path).encode("utf-8")
        self._check(int(self.cdll.cuModuleLoad(byref(mod), c_char_p(enc))), "cuModuleLoad")
        return int(mod.value or 0)

    def cu_module_load_data(self, image_bytes: bytes) -> int:
        mod = c_void_p(0)
        buf = ctypes.create_string_buffer(image_bytes, len(image_bytes))
        self._check(int(self.cdll.cuModuleLoadData(byref(mod), ctypes.cast(buf, c_void_p))), "cuModuleLoadData")
        return int(mod.value or 0)

    def cu_module_unload(self, mod: int) -> None:
        self._check(int(self.cdll.cuModuleUnload(c_void_p(mod))), "cuModuleUnload")

    def cu_module_get_function(self, mod: int, name: str) -> int:
        fn = c_void_p(0)
        self._check(
            int(self.cdll.cuModuleGetFunction(byref(fn), c_void_p(mod), c_char_p(name.encode("utf-8")))),
            "cuModuleGetFunction",
        )
        return int(fn.value or 0)

    def cu_launch_kernel(
        self,
        fn: int,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        kernel_params: Sequence[ctypes._SimpleCData],
        shared_mem_bytes: int = 0,
        stream: int = 0,
    ) -> None:
        arr_t = c_void_p * len(kernel_params)
        ptrs = arr_t(*(ctypes.addressof(p) for p in kernel_params))
        self._check(
            int(
                self.cdll.cuLaunchKernel(
                    c_void_p(fn),
                    c_uint(grid[0]), c_uint(grid[1]), c_uint(grid[2]),
                    c_uint(block[0]), c_uint(block[1]), c_uint(block[2]),
                    c_uint(shared_mem_bytes),
                    c_void_p(stream),
                    ptrs,
                    None,
                )
            ),
            "cuLaunchKernel",
        )

    def cu_stream_create(self, flags: int = 0) -> int:
        s = c_void_p(0)
        self._check(int(self.cdll.cuStreamCreate(byref(s), c_uint(flags))), "cuStreamCreate")
        return int(s.value or 0)

    def cu_stream_destroy(self, stream: int) -> None:
        self._check(int(self.cdll.cuStreamDestroy_v2(c_void_p(stream))), "cuStreamDestroy_v2")

    def cu_stream_synchronize(self, stream: int = 0) -> None:
        self._check(int(self.cdll.cuStreamSynchronize(c_void_p(stream))), "cuStreamSynchronize")

    def cu_ctx_synchronize(self) -> None:
        self._check(int(self.cdll.cuCtxSynchronize()), "cuCtxSynchronize")

    def cu_event_create(self, flags: int = 0) -> int:
        ev = c_void_p(0)
        self._check(int(self.cdll.cuEventCreate(byref(ev), c_uint(flags))), "cuEventCreate")
        return int(ev.value or 0)

    def cu_event_destroy(self, event: int) -> None:
        self._check(int(self.cdll.cuEventDestroy_v2(c_void_p(event))), "cuEventDestroy_v2")

    def cu_event_record(self, event: int, stream: int = 0) -> None:
        self._check(int(self.cdll.cuEventRecord(c_void_p(event), c_void_p(stream))), "cuEventRecord")

    def cu_event_synchronize(self, event: int) -> None:
        self._check(int(self.cdll.cuEventSynchronize(c_void_p(event))), "cuEventSynchronize")

    def cu_event_elapsed_time(self, start_event: int, stop_event: int) -> float:
        ms = c_float(0.0)
        self._check(
            int(self.cdll.cuEventElapsedTime(byref(ms), c_void_p(start_event), c_void_p(stop_event))),
            "cuEventElapsedTime",
        )
        return float(ms.value)

    def cu_mem_alloc_host(self, nbytes: int) -> int:
        p = c_void_p(0)
        self._check(int(self.cdll.cuMemAllocHost_v2(byref(p), c_size_t(nbytes))), "cuMemAllocHost_v2")
        return int(p.value or 0)

    def cu_mem_free_host(self, hptr: int) -> None:
        self._check(int(self.cdll.cuMemFreeHost(c_void_p(hptr))), "cuMemFreeHost")

    def cu_memcpy_htod_async(self, dst_dev: int, src_host_ptr: int, nbytes: int, stream: int = 0) -> None:
        self._check(
            int(
                self.cdll.cuMemcpyHtoDAsync_v2(
                    c_uint64(dst_dev), c_void_p(src_host_ptr), c_size_t(nbytes), c_void_p(stream)
                )
            ),
            "cuMemcpyHtoDAsync_v2",
        )

    def cu_memcpy_dtoh_async(self, dst_host_ptr: int, src_dev: int, nbytes: int, stream: int = 0) -> None:
        self._check(
            int(
                self.cdll.cuMemcpyDtoHAsync_v2(
                    c_void_p(dst_host_ptr), c_uint64(src_dev), c_size_t(nbytes), c_void_p(stream)
                )
            ),
            "cuMemcpyDtoHAsync_v2",
        )

    def cu_memcpy_dtod_async(self, dst_dev: int, src_dev: int, nbytes: int, stream: int = 0) -> None:
        self._check(
            int(
                self.cdll.cuMemcpyDtoDAsync_v2(
                    c_uint64(dst_dev), c_uint64(src_dev), c_size_t(nbytes), c_void_p(stream)
                )
            ),
            "cuMemcpyDtoDAsync_v2",
        )

    def flush_stream(self, stream: int = 0) -> None:
        self._check(int(self.cdll.chrono_shim_flush_stream(c_void_p(stream))), "chrono_shim_flush_stream")

    def cu_module_load_ptx(self, ptx_source: str, block_size: int | tuple[int, int, int] = 256) -> int:
        """Load raw NVIDIA PTX source on EITHER NVIDIA CUDA or AMD RDNA2 (via zero-compiler PTX->RDNA2)!"""
        info = self.backend_info()
        if not info.initialized:
            self.cu_init(0)
            info = self.backend_info()
        if info.backend == "rocm":
            from .isa.ptx_to_rdna2 import translate_ptx_to_rdna2_hsaco
            arch = info.arch_name.split(":")[0] if info.arch_name else "gfx1032"
            hsaco = translate_ptx_to_rdna2_hsaco(ptx_source, arch=arch, block_size=block_size)
            return self.cu_module_load_data(hsaco)
        ptx_bytes = ptx_source.encode("utf-8") + b"\x00"
        return self.cu_module_load_data(ptx_bytes)

    def cu_stream_begin_capture(self, stream: int = 0, mode: int = 0) -> None:
        self._check(int(self.cdll.cuStreamBeginCapture_v2(c_void_p(stream), c_int(mode))), "cuStreamBeginCapture_v2")

    def cu_stream_end_capture(self, stream: int = 0) -> int:
        g = c_void_p(0)
        self._check(int(self.cdll.cuStreamEndCapture(c_void_p(stream), byref(g))), "cuStreamEndCapture")
        return int(g.value or 0)

    def cu_graph_instantiate(self, graph: int) -> int:
        ex = c_void_p(0)
        self._check(int(self.cdll.cuGraphInstantiate(byref(ex), c_void_p(graph), None, None, c_size_t(0))), "cuGraphInstantiate")
        return int(ex.value or 0)

    def cu_graph_launch(self, graph_exec: int, stream: int = 0) -> None:
        self._check(int(self.cdll.cuGraphLaunch(c_void_p(graph_exec), c_void_p(stream))), "cuGraphLaunch")

    def cu_graph_exec_destroy(self, graph_exec: int) -> None:
        self._check(int(self.cdll.cuGraphExecDestroy(c_void_p(graph_exec))), "cuGraphExecDestroy")

    def cu_graph_destroy(self, graph: int) -> None:
        self._check(int(self.cdll.cuGraphDestroy(c_void_p(graph))), "cuGraphDestroy")

    def parse_hsaco_elf(self, hsaco_bytes: bytes) -> HsacoElfInfo:
        """Inspect a raw ELF64 `.hsaco` image via Chrono's zero-dependency C++ KFD ELF loader."""
        buf = ctypes.create_string_buffer(hsaco_bytes, len(hsaco_bytes))
        raw = _HsacoElfSummaryC()
        self.cdll.chrono_shim_parse_hsaco_elf(ctypes.cast(buf, c_void_p), c_size_t(len(hsaco_bytes)), byref(raw))
        return HsacoElfInfo(
            ok=bool(raw.ok),
            e_flags=int(raw.e_flags),
            num_segments=int(raw.num_segments),
            num_kernels=int(raw.num_kernels),
            image_span_bytes=int(raw.image_span_bytes),
            first_lds_bytes=int(raw.first_lds_bytes),
            first_scratch_bytes=int(raw.first_scratch_bytes),
            first_kernarg_size=int(raw.first_kernarg_size),
            first_wave32=bool(raw.first_wave32),
            first_kd_vaddr=int(raw.first_kd_vaddr),
            first_entry_vaddr=int(raw.first_entry_vaddr),
            first_kernel_name=_decode_cstr(raw.first_kernel_name),
            error=_decode_cstr(raw.error),
        )

    # --- Diagnostics ---

    def backend_info(self) -> ShimBackendInfo:
        info = _ChronoShimBackendInfoC()
        self._check(int(self.cdll.chrono_shim_backend_info(byref(info))), "chrono_shim_backend_info")
        return ShimBackendInfo(
            initialized=bool(info.initialized),
            backend=_decode_cstr(info.backend),
            device_name=_decode_cstr(info.device_name),
            arch_name=_decode_cstr(info.arch_name),
            blas_name=_decode_cstr(info.blas_name),
            device_id=int(info.device_id),
            device_count=int(info.device_count),
            num_multiprocessors=int(info.num_multiprocessors),
            wave_size=int(info.wave_size),
            total_vram_bytes=int(info.total_vram_bytes),
            high_res_timer_active=bool(info.high_res_timer_active),
            last_error=_decode_cstr(info.last_error),
        )

    def shutdown(self) -> None:
        self.cdll.chrono_shim_shutdown()

    def __enter__(self) -> "ChronoDropInShim":
        return self

    def __exit__(self, *_: Any) -> None:
        return None


def probe_vulkan_compute(lib_path: Path | str | None = None) -> VulkanProbeReport:
    """Probe sanctioned hardware Vulkan 1.x compute queues via `vulkan-1.dll` / `libvulkan.so.1`."""
    _, lib = _load_shim_cdll(lib_path)
    _bind_shim_prototypes(lib)
    raw = _VulkanProbeResultC()
    lib.chrono_shim_vulkan_probe(byref(raw))
    devices: list[VulkanDeviceInfo] = []
    for i in range(min(int(raw.device_count), 8)):
        d = raw.devices[i]
        devices.append(
            VulkanDeviceInfo(
                device_index=int(d.device_index),
                vendor_id=int(d.vendor_id),
                device_id=int(d.device_id),
                device_type=int(d.device_type),
                device_type_name=_VK_DEVICE_TYPE_NAMES.get(int(d.device_type), "UNKNOWN"),
                api_version=int(d.api_version),
                api_version_str=_format_vk_api_version(int(d.api_version)),
                driver_version=int(d.driver_version),
                compute_queue_family=int(d.compute_queue_family),
                compute_queue_count=int(d.compute_queue_count),
                has_dedicated_compute_queue=bool(d.has_dedicated_compute_queue),
                device_local_vram_bytes=int(d.device_local_vram_bytes),
                device_name=_decode_cstr(d.device_name),
            )
        )
    return VulkanProbeReport(
        available=bool(raw.available),
        loader_loaded=bool(raw.loader_loaded),
        devices=tuple(devices),
        error=_decode_cstr(raw.error),
    )


def run_vulkan_compute_selftest(
    device_index: int = -1,
    count: int = 256,
    lib_path: Path | str | None = None,
) -> VulkanComputeSelftestResult:
    """Execute a live raw SPIR-V compute shader (`y = 2*x + 1`) over Vulkan `VK_QUEUE_COMPUTE_BIT`."""
    _, lib = _load_shim_cdll(lib_path)
    _bind_shim_prototypes(lib)
    max_err = c_float(0.0)
    elapsed_ms = c_double(0.0)
    dev_buf = ctypes.create_string_buffer(128)
    err_buf = ctypes.create_string_buffer(256)
    rc = int(
        lib.chrono_shim_vulkan_compute_selftest(
            c_int(device_index),
            c_uint32(count),
            byref(max_err),
            byref(elapsed_ms),
            dev_buf,
            c_size_t(len(dev_buf)),
            err_buf,
            c_size_t(len(err_buf)),
        )
    )
    return VulkanComputeSelftestResult(
        ok=(rc == 0),
        device_name=dev_buf.value.decode("utf-8", errors="replace"),
        count=int(count),
        max_abs_err=float(max_err.value),
        elapsed_ms=float(elapsed_ms.value),
        error=err_buf.value.decode("utf-8", errors="replace"),
    )


def probe_linux_baremetal(lib_path: Path | str | None = None) -> LinuxBaremetalReport:
    """Probe Linux bare-metal `/dev/kfd` HSA AQL and `/dev/nvidia*` QMD hardware queues."""
    p = Path(lib_path) if lib_path is not None else default_shim_lib_path()
    if p.exists():
        _, lib = _load_shim_cdll(p)
        _bind_shim_prototypes(lib)
        raw = _LinuxBaremetalProbeResultC()
        lib.chrono_shim_linux_baremetal_probe(byref(raw))
        return LinuxBaremetalReport(
            platform=sys.platform,
            kfd_available=bool(raw.kfd.available),
            kfd_major=int(raw.kfd.major_version),
            kfd_minor=int(raw.kfd.minor_version),
            kfd_topology_nodes=int(raw.kfd.topology_nodes),
            drm_render_nodes=int(raw.kfd.drm_render_nodes),
            kfd_status=_decode_cstr(raw.kfd.status),
            nv_available=bool(raw.nv.available),
            nv_nvidiactl=bool(raw.nv.nvidiactl_present),
            nv_nvidia0=bool(raw.nv.nvidia0_present),
            nv_uvm=bool(raw.nv.nvidia_uvm_present),
            nv_open_rm_hint=bool(raw.nv.open_rm_hint),
            nv_driver_version=_decode_cstr(raw.nv.driver_version),
            nv_status=_decode_cstr(raw.nv.status),
        )

    # Pure-Python fallback when native shim library is not yet built
    if sys.platform.startswith("linux"):
        kfd_exists = os.path.exists("/dev/kfd")
        nv_ctl = os.path.exists("/dev/nvidiactl")
        nv_0 = os.path.exists("/dev/nvidia0")
        nv_uvm = os.path.exists("/dev/nvidia-uvm")
        drv_ver = ""
        ver_path = Path("/sys/module/nvidia/version")
        if ver_path.exists():
            drv_ver = ver_path.read_text(encoding="utf-8", errors="replace").strip()
        return LinuxBaremetalReport(
            platform=sys.platform,
            kfd_available=kfd_exists,
            kfd_major=0,
            kfd_minor=0,
            kfd_topology_nodes=len(list(Path("/sys/class/kfd/kfd/topology/nodes").glob("[0-9]*")))
            if Path("/sys/class/kfd/kfd/topology/nodes").exists()
            else 0,
            drm_render_nodes=len(list(Path("/dev/dri").glob("renderD*"))) if Path("/dev/dri").exists() else 0,
            kfd_status="Linux /dev/kfd present (build chrono_dropin_shim for ioctl version)"
            if kfd_exists
            else "/dev/kfd not present",
            nv_available=(nv_ctl and nv_0),
            nv_nvidiactl=nv_ctl,
            nv_nvidia0=nv_0,
            nv_uvm=nv_uvm,
            nv_open_rm_hint=False,
            nv_driver_version=drv_ver,
            nv_status="NVIDIA /dev/nvidia0 present" if (nv_ctl and nv_0) else "/dev/nvidia* not present",
        )

    return LinuxBaremetalReport(
        platform=sys.platform,
        kfd_available=False,
        kfd_major=0,
        kfd_minor=0,
        kfd_topology_nodes=0,
        drm_render_nodes=0,
        kfd_status="Linux /dev/kfd AQL queue requires Linux kernel with amdkfd",
        nv_available=False,
        nv_nvidiactl=False,
        nv_nvidia0=False,
        nv_uvm=False,
        nv_open_rm_hint=False,
        nv_driver_version="",
        nv_status="Linux /dev/nvidia* QMD queue requires Linux kernel with nvidia open-gpu-kernel-modules",
    )
