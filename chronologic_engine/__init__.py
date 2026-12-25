"""ChronoLogic Engine — Bare-Metal Multi-Vendor Zero-Copy GPU Compute & ML/AI Engine.

First-class `chronologic_engine` namespace (`phystools/ChronoLogicEngine`, MITNC-1.0)
aliasing `chrono_engine` with strict single-module identity, single native DLL/HSACO
handle, zero double-execution, and zero eager `torch` import.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types
from typing import Any, Sequence

import chrono_engine as _target

_ALIAS_ROOT = "chronologic_engine"
_ALIAS_PREFIX = f"{_ALIAS_ROOT}."
_TARGET_ROOT = "chrono_engine"
_TARGET_PREFIX = f"{_TARGET_ROOT}."


class _SubmoduleAliasLoader(importlib.abc.Loader):
    """Loader aliasing `chronologic_engine.<submod>` directly to `chrono_engine.<submod>`."""

    def __init__(self, target_name: str) -> None:
        self._target_name = target_name

    def create_module(
        self, spec: importlib.machinery.ModuleSpec
    ) -> types.ModuleType | None:
        # Return None so importlib creates a throwaway placeholder and never mutates
        # __name__/__spec__/__path__ on the canonical `chrono_engine.*` module object.
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        real_mod = importlib.import_module(self._target_name)
        sys.modules[module.__name__] = real_mod


class _SubmoduleAliasFinder(importlib.abc.MetaPathFinder):
    """Meta-path finder resolving `chronologic_engine.*` -> `chrono_engine.*`."""

    _chronologic_engine_alias_finder = True

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith(_ALIAS_PREFIX):
            return None

        target_name = _TARGET_PREFIX + fullname[len(_ALIAS_PREFIX):]
        existing = sys.modules.get(target_name)
        if existing is not None:
            is_pkg = hasattr(existing, "__path__")
        else:
            try:
                target_spec = importlib.util.find_spec(target_name)
            except (ImportError, ValueError):
                return None
            if target_spec is None:
                return None
            is_pkg = target_spec.submodule_search_locations is not None

        return importlib.machinery.ModuleSpec(
            name=fullname,
            loader=_SubmoduleAliasLoader(target_name),
            is_package=is_pkg,
        )


def _install_alias_finder() -> None:
    if not any(
        getattr(finder, "_chronologic_engine_alias_finder", False)
        for finder in sys.meta_path
    ):
        sys.meta_path.insert(0, _SubmoduleAliasFinder())


_install_alias_finder()

__version__: str = _target.__version__
__all__: list[str] = list(getattr(_target, "__all__", ()))

for _sym in __all__:
    if _sym in _target.__dict__ and _sym not in ("__all__", "__version__"):
        _val = _target.__dict__[_sym]
        globals()[_sym] = _val
        if isinstance(_val, types.ModuleType):
            _mod_name = getattr(_val, "__name__", "")
            if _mod_name.startswith(_TARGET_PREFIX):
                sys.modules.setdefault(
                    _ALIAS_PREFIX + _mod_name[len(_TARGET_PREFIX):], _val
                )
del _sym
if "_val" in globals():
    del _val
if "_mod_name" in globals():
    del _mod_name


def __getattr__(name: str) -> Any:
    try:
        value = getattr(_target, name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    if isinstance(value, types.ModuleType):
        mod_name = getattr(value, "__name__", "")
        if mod_name.startswith(_TARGET_PREFIX):
            sys.modules.setdefault(
                _ALIAS_PREFIX + mod_name[len(_TARGET_PREFIX):], value
            )
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_target)))
