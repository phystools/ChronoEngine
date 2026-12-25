$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path

$clang = $null
$roots = @($env:CHRONO_ROCM_CORE, $env:ROCM_PATH, $env:HIP_PATH, "C:\Program Files\AMD\ROCm\6.4", "C:\Program Files\AMD\ROCm\6.2")
try {
    $pySdk = python -c "import _rocm_sdk_core, pathlib; print(pathlib.Path(_rocm_sdk_core.__file__).parent)" 2>$null
    if ($pySdk) { $roots += $pySdk.Trim() }
    $baseSdk = python -c "import sys, pathlib; p = pathlib.Path(sys.base_prefix)/'Lib'/'site-packages'/'_rocm_sdk_core'; print(p if p.exists() else '')" 2>$null
    if ($baseSdk) { $roots += $baseSdk.Trim() }
} catch {}

foreach ($r in $roots) {
    if (-not $r) { continue }
    foreach ($sub in @("lib\llvm\bin\clang++.exe", "bin\clang++.exe")) {
        $cand = Join-Path $r $sub
        if (Test-Path $cand) { $clang = $cand; break }
    }
    if ($clang) { break }
}
if (-not $clang) {
    $cmd = Get-Command clang++ -ErrorAction SilentlyContinue
    if ($cmd) { $clang = $cmd.Source }
}

function Invoke-HiprtcFallback {
    param(
        [string]$SrcPath,
        [string]$OutPath,
        [string]$Arch,
        [string]$IncDir
    )
    Write-Host "Using in-process Python hiprtc fallback: $(Split-Path -Leaf $SrcPath) -> $(Split-Path -Leaf $OutPath) ($Arch) ..."
    $tmpPy = Join-Path ([System.IO.Path]::GetTempPath()) ("chrono_hiprtc_" + [System.Guid]::NewGuid().ToString("N") + ".py")
    $pyCode = @'
import ctypes, os, pathlib, sys
src_p, out_p, arch, inc_d = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
dll_names = ["hiprtc0604.dll", "hiprtc0602.dll", "hiprtc0601.dll", "hiprtc.dll"]
hiprtc = None
search = [
    os.environ.get("CHRONO_ROCM_CORE", ""),
    os.environ.get("ROCM_PATH", ""),
    os.environ.get("HIP_PATH", ""),
    r"C:\Program Files\AMD\ROCm\6.4",
    r"C:\Program Files\AMD\ROCm\6.2",
    r"C:\Windows\System32",
]
try:
    import _rocm_sdk_core
    search.insert(0, str(pathlib.Path(_rocm_sdk_core.__file__).parent))
except Exception:
    pass
for d in search:
    if not d:
        continue
    p_dir = pathlib.Path(d)
    for sub in ("bin", "lib", ""):
        sub_dir = p_dir / sub if sub else p_dir
        if not sub_dir.exists():
            continue
        cands = [sub_dir / nm for nm in dll_names if (sub_dir / nm).exists()]
        for g in sorted(sub_dir.glob("hiprtc*.dll")):
            if "builtins" not in g.name.lower() and g not in cands:
                cands.append(g)
        for cand in cands:
            try:
                os.add_dll_directory(str(cand.parent))
            except Exception:
                pass
            try:
                hiprtc = ctypes.CDLL(str(cand))
                print(f"  [hiprtc] loaded {cand}")
                break
            except OSError:
                pass
        if hiprtc:
            break
    if hiprtc:
        break
if hiprtc is None:
    for nm in dll_names:
        try:
            hiprtc = ctypes.CDLL(nm)
            break
        except OSError:
            pass
if hiprtc is None:
    raise RuntimeError("Neither ROCm clang++.exe nor hiprtc DLL is accessible.")

inc_path = pathlib.Path(inc_d)
hdr_contents = []
hdr_names = []
for f in sorted(inc_path.iterdir()):
    if f.is_file() and f.suffix in (".h", ".hpp", ".gpu") and f.resolve() != pathlib.Path(src_p).resolve():
        hdr_contents.append(f.read_bytes())
        hdr_names.append(f.name.encode("utf-8"))
num_hdrs = len(hdr_names)
c_hdrs = (ctypes.c_char_p * num_hdrs)(*hdr_contents) if num_hdrs else None
c_hnames = (ctypes.c_char_p * num_hdrs)(*hdr_names) if num_hdrs else None

src_bytes = pathlib.Path(src_p).read_bytes()
prog = ctypes.c_void_p()
hiprtc.hiprtcCreateProgram.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
    ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
]
hiprtc.hiprtcCreateProgram.restype = ctypes.c_int
rc = hiprtc.hiprtcCreateProgram(
    ctypes.byref(prog), src_bytes, os.path.basename(src_p).encode("utf-8"),
    num_hdrs, c_hdrs, c_hnames,
)
if rc != 0:
    raise RuntimeError(f"hiprtcCreateProgram failed: {rc}")

opts = [
    f"--gpu-architecture={arch}".encode("utf-8"),
    b"-std=c++17",
    b"-O3",
    b"-ffp-contract=fast",
    b"-fno-fast-math",
    f"-I{inc_d}".encode("utf-8"),
]
c_opts = (ctypes.c_char_p * len(opts))(*opts)
hiprtc.hiprtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
hiprtc.hiprtcCompileProgram.restype = ctypes.c_int
rc = hiprtc.hiprtcCompileProgram(prog, len(opts), c_opts)
if rc != 0:
    log_sz = ctypes.c_size_t()
    hiprtc.hiprtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
    buf = ctypes.create_string_buffer(log_sz.value + 1)
    hiprtc.hiprtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    hiprtc.hiprtcGetProgramLog(prog, buf)
    hiprtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
    raise RuntimeError(f"hiprtcCompileProgram failed ({rc}):\n{buf.value.decode(errors='replace')}")

code_sz = ctypes.c_size_t()
hiprtc.hiprtcGetCodeSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(code_sz))
code_buf = ctypes.create_string_buffer(code_sz.value)
hiprtc.hiprtcGetCode.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
hiprtc.hiprtcGetCode(prog, code_buf)
pathlib.Path(out_p).write_bytes(code_buf.raw[:code_sz.value])
hiprtc.hiprtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
print(f"  [hiprtc] wrote {out_p} ({code_sz.value} bytes)")
'@
    Set-Content -Path $tmpPy -Value $pyCode -Encoding UTF8
    try {
        & python $tmpPy $SrcPath $OutPath $Arch $IncDir
        if ($LASTEXITCODE -ne 0) { throw "hiprtc fallback failed for $OutPath" }
    } finally {
        Remove-Item -Force -ErrorAction SilentlyContinue $tmpPy
    }
}

function Compile-GpuToHsaco {
    param([string]$SrcPath, [string]$OutPath, [string]$Arch)
    if ($clang) {
        try {
            & $clang -x hip -std=c++17 --cuda-device-only -O3 -ffp-contract=fast -fno-fast-math --offload-arch=$Arch `
                -Wall -Wextra -Wno-unused-parameter $SrcPath -o $OutPath
            if ($LASTEXITCODE -eq 0) { return }
            Write-Warning "clang++ exited with code $LASTEXITCODE; attempting in-process hiprtc fallback..."
        } catch {
            Write-Warning "clang++ unavailable ($($_.Exception.Message)); attempting in-process hiprtc fallback..."
        }
    }
    Invoke-HiprtcFallback -SrcPath $SrcPath -OutPath $OutPath -Arch $Arch -IncDir $dir
}

if ($clang) { Write-Host "Using ROCm clang++: $clang" } else { Write-Host "ROCm clang++ not found; will use in-process hiprtc fallback." }

$archs = if ($env:CHRONO_ROCM_ARCHS) { $env:CHRONO_ROCM_ARCHS -split "[,\s]+" } else { @("gfx1032", "gfx1035", "gfx1103") }
foreach ($arch in $archs) {
    if (-not $arch) { continue }
    Write-Host "Compiling chrono_engine_all.gpu -> chrono_engine_all_${arch}.hsaco ..."
    Compile-GpuToHsaco -SrcPath (Join-Path $dir "chrono_engine_all.gpu") -OutPath (Join-Path $dir "chrono_engine_all_${arch}.hsaco") -Arch $arch
    Write-Host "Compiling gpu_blas.gpu -> chrono_blas_${arch}.hsaco ..."
    Compile-GpuToHsaco -SrcPath (Join-Path $dir "gpu_blas.gpu") -OutPath (Join-Path $dir "chrono_blas_${arch}.hsaco") -Arch $arch
}

$vcvars = $null
foreach ($p in @(
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
)) {
    if (Test-Path $p) { $vcvars = $p; break }
}
if (-not $vcvars) { throw "MSVC vcvars64.bat not found" }

Write-Host "Compiling chrono_engine_host.cpp -> chrono_engine_host.dll ..."
$cmd1 = "`"$vcvars`" >nul && cl.exe /nologo /LD /O2 /arch:AVX2 /std:c++20 /EHsc /W3 /DNOMINMAX /Fe:`"$dir\chrono_engine_host.dll`" /Fo:`"$dir\chrono_engine_host.obj`" `"$dir\chrono_engine_host.cpp`""
cmd /c $cmd1
if ($LASTEXITCODE -ne 0) { throw "Failed to compile chrono_engine_host.dll" }

Write-Host "Compiling chrono_dropin_shim.cpp -> chrono_dropin_shim.dll ..."
$cmd2 = "`"$vcvars`" >nul && cl.exe /nologo /LD /O2 /arch:AVX2 /std:c++20 /EHsc /W3 /DNOMINMAX /Fe:`"$dir\chrono_dropin_shim.dll`" /Fo:`"$dir\chrono_dropin_shim.obj`" `"$dir\chrono_dropin_shim.cpp`" /link /OPT:REF /OPT:ICF"
cmd /c $cmd2
if ($LASTEXITCODE -ne 0) { throw "Failed to compile chrono_dropin_shim.dll" }

Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $dir "*.obj"), (Join-Path $dir "*.exp"), (Join-Path $dir "*.lib")
Write-Host "Windows ROCm ChronoEngine build complete."
