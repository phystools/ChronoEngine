"""Comprehensive tests for the first-class `chronologic_engine` alias package.

License: MITNC-1.0 (ChronoLogic Engine — https://github.com/phystools/ChronoLogicEngine)
"""

from __future__ import annotations

import importlib
import os
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

SUBMODULES = [
    "blas",
    "ml_ops",
    "vm",
    "autotune",
    "isa",
    "isa.nvidia_isa",
    "isa.ptx_to_rdna2",
    "isa.amdgpu_asm",
    "isa.nvidia_sass_probe",
    "isa.ptx_asm",
    "isa.ptx_emitter",
    "isa.rdna2_encoder",
    "dropin",
    "hybrid_bridge",
    "pipeline",
    "verify",
    "build_cli",
    "win_env_tune",
]


def _run_clean_python(code: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_top_level_import_version_and_backwards_compat() -> None:
    import chrono_engine
    import chronologic_engine

    assert chronologic_engine.__version__ == "0.2.0"
    assert chrono_engine.__version__ == "0.2.0"
    assert chronologic_engine.__version__ == chrono_engine.__version__

    assert chronologic_engine.ChronoBLAS is chrono_engine.ChronoBLAS
    assert chronologic_engine.ChronoMLOps is chrono_engine.ChronoMLOps
    assert chronologic_engine.ChronoVM is chrono_engine.ChronoVM
    assert chronologic_engine.ChronoDropInShim is chrono_engine.ChronoDropInShim
    assert (
        chronologic_engine.ChronoHybridAutogradBridge
        is chrono_engine.ChronoHybridAutogradBridge
    )
    assert chronologic_engine.isa is chrono_engine.isa

    for symbol in chrono_engine.__all__:
        assert symbol in chronologic_engine.__all__
        assert getattr(chronologic_engine, symbol) is getattr(chrono_engine, symbol)


@pytest.mark.parametrize("submod", SUBMODULES)
def test_submodule_single_identity(submod: str) -> None:
    alias_mod = importlib.import_module(f"chronologic_engine.{submod}")
    canon_mod = importlib.import_module(f"chrono_engine.{submod}")

    assert alias_mod is canon_mod
    assert sys.modules[f"chronologic_engine.{submod}"] is sys.modules[f"chrono_engine.{submod}"]
    assert alias_mod.__name__ == f"chrono_engine.{submod}"


def test_zero_eager_torch_in_clean_subprocess() -> None:
    code = (
        "import sys, chronologic_engine; "
        "assert chronologic_engine.__version__ == '0.2.0'; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'; "
        "import chronologic_engine.blas, chronologic_engine.ml_ops, "
        "chronologic_engine.vm, chronologic_engine.autotune, "
        "chronologic_engine.isa, chronologic_engine.isa.nvidia_isa, "
        "chronologic_engine.isa.ptx_to_rdna2; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported via submodule!'; "
        "print('OK')"
    )
    proc = _run_clean_python(code)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK"


def test_alias_first_deep_import_zero_double_execution_subprocess() -> None:
    code = (
        "import sys; "
        "import chronologic_engine.isa.nvidia_isa as a_nv; "
        "import chronologic_engine.isa.ptx_to_rdna2 as a_p2r; "
        "import chronologic_engine.blas as a_blas; "
        "import chronologic_engine.ml_ops as a_ml; "
        "import chronologic_engine.vm as a_vm; "
        "import chronologic_engine.autotune as a_at; "
        "import chrono_engine; "
        "import chrono_engine.isa.nvidia_isa as c_nv; "
        "import chrono_engine.isa.ptx_to_rdna2 as c_p2r; "
        "import chrono_engine.blas as c_blas; "
        "import chrono_engine.ml_ops as c_ml; "
        "import chrono_engine.vm as c_vm; "
        "import chrono_engine.autotune as c_at; "
        "assert a_nv is c_nv; "
        "assert a_p2r is c_p2r; "
        "assert a_blas is c_blas; "
        "assert a_ml is c_ml; "
        "assert a_vm is c_vm; "
        "assert a_at is c_at; "
        "assert a_blas.ChronoBLAS is chrono_engine.ChronoBLAS; "
        "assert sys.modules['chronologic_engine.isa'] is sys.modules['chrono_engine.isa']; "
        "assert sys.modules['chronologic_engine.isa.nvidia_isa'] is sys.modules['chrono_engine.isa.nvidia_isa']; "
        "assert 'torch' not in sys.modules; "
        "print('OK')"
    )
    proc = _run_clean_python(code)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK"


def test_from_import_submodules_subprocess() -> None:
    code = (
        "import sys; "
        "from chronologic_engine import blas, ml_ops, vm, autotune, isa, ChronoBLAS; "
        "from chronologic_engine.isa import nvidia_isa, ptx_to_rdna2; "
        "import chrono_engine; "
        "import chrono_engine.isa.nvidia_isa as c_nv; "
        "import chrono_engine.isa.ptx_to_rdna2 as c_p2r; "
        "assert blas is chrono_engine.blas; "
        "assert ml_ops is chrono_engine.ml_ops; "
        "assert vm is chrono_engine.vm; "
        "assert autotune is chrono_engine.autotune; "
        "assert isa is chrono_engine.isa; "
        "assert nvidia_isa is c_nv; "
        "assert ptx_to_rdna2 is c_p2r; "
        "assert ChronoBLAS is chrono_engine.ChronoBLAS; "
        "assert 'torch' not in sys.modules; "
        "print('OK')"
    )
    proc = _run_clean_python(code)
    assert proc.returncode == 0, f"stdout={proc.stdout!r}\nstderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK"


def test_lazy_getattr_delegation_and_missing_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chrono_engine
    import chronologic_engine

    sentinel = object()
    monkeypatch.setattr(chrono_engine, "_test_lazy_sentinel", sentinel, raising=False)
    assert chronologic_engine._test_lazy_sentinel is sentinel
    assert "_test_lazy_sentinel" in dir(chronologic_engine)

    with pytest.raises(AttributeError):
        _ = chronologic_engine._definitely_missing_attr_xyz

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("chronologic_engine._definitely_missing_submod_xyz")

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("chronologic_engine.isa._definitely_missing_submod_xyz")


def test_no_duplicate_meta_path_finder_on_reload() -> None:
    import chronologic_engine

    before = sum(
        1
        for f in sys.meta_path
        if getattr(f, "_chronologic_engine_alias_finder", False)
    )
    assert before == 1
    importlib.reload(chronologic_engine)
    after = sum(
        1
        for f in sys.meta_path
        if getattr(f, "_chronologic_engine_alias_finder", False)
    )
    assert after == 1


def test_pure_lf_on_rebrand_files() -> None:
    for rel in (
        "chronologic_engine/__init__.py",
        "pyproject.toml",
        "README.md",
        ".github/workflows/ci.yml",
        "tests/test_chronologic_engine_alias.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {rel}"
