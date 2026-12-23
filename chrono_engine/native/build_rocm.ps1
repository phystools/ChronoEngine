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
if (-not $clang) {
    throw "ROCm clang++.exe not found. Set CHRONO_ROCM_CORE or ROCM_PATH."
}
Write-Host "Using ROCm clang++: $clang"

$archs = if ($env:CHRONO_ROCM_ARCHS) { $env:CHRONO_ROCM_ARCHS -split "[,\s]+" } else { @("gfx1032", "gfx1035", "gfx1103") }
foreach ($arch in $archs) {
    if (-not $arch) { continue }
    Write-Host "Compiling chrono_engine_all.gpu -> chrono_engine_all_${arch}.hsaco ..."
    & $clang -x hip -std=c++17 --cuda-device-only -O3 -ffp-contract=fast -fno-fast-math --offload-arch=$arch `
        -Wall -Wextra -Wno-unused-parameter `
        (Join-Path $dir "chrono_engine_all.gpu") -o (Join-Path $dir "chrono_engine_all_${arch}.hsaco")
    if ($LASTEXITCODE -ne 0) { throw "Failed to compile chrono_engine_all_${arch}.hsaco" }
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
