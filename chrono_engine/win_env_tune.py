"""Chrono Tier 3 — READ-ONLY Windows WDDM / HAGS / TDR / GPU Inspector & Dry-Run Proposal Generator.

SPDX-License-Identifier: MITNC-1.0

SAFETY POLICY (NON-NEGOTIABLE):
  - Default operation (`inspect_windows_gpu_env`, `generate_tuning_proposal`, CLI `--dry-run`)
    is 100% READ-ONLY. It NEVER modifies the Windows Registry, `bcdedit`, drivers, power plans,
    or system environment variables.
  - Only documented, OS-sanctioned Microsoft WDDM settings (`HwSchMode`, `TdrDelay`,
    `TdrDdiDelay`, `TdrLevel`, Windows Power Scheme, per-app `UserGpuPreferences`) are
    inspected and previewed as an auditable, reversible PowerShell script with matching rollback.
  - NEVER loads `amdhip64_7.dll` (checks file existence on disk strictly to warn against ABI drift).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from .pipeline import check_wddm_directml_safety

GRAPHICS_DRIVERS_SUBKEY = r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers"
GRAPHICS_DRIVERS_PS_PATH = r"HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers"
USER_GPU_PREFS_SUBKEY = r"Software\Microsoft\DirectX\UserGpuPreferences"


@dataclass(frozen=True)
class RegistryProposalItem:
    key_path: str
    value_name: str
    value_type: str
    current_value: int | str | None
    proposed_value: int | str
    reason: str
    requires_reboot: bool
    apply_ps_cmd: str
    rollback_ps_cmd: str


@dataclass(frozen=True)
class WindowsEnvInspection:
    platform: str
    dry_run: bool
    read_only_verified: bool
    graphics_drivers: dict[str, int | None]
    power_scheme: dict[str, str | None]
    runtime_dlls: dict[str, bool]
    directml_safety: dict[str, Any]
    user_gpu_preferences_count: int
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["warnings"] = list(self.warnings)
        return d


@dataclass(frozen=True)
class TuningProposal:
    dry_run: bool
    requires_reboot: bool
    items: tuple[RegistryProposalItem, ...]
    notes: tuple[str, ...]
    apply_script_ps1: str
    rollback_script_ps1: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "requires_reboot": self.requires_reboot,
            "items": [asdict(it) for it in self.items],
            "notes": list(self.notes),
            "apply_script_ps1": self.apply_script_ps1,
            "rollback_script_ps1": self.rollback_script_ps1,
        }


def _read_hklm_graphics_drivers() -> dict[str, int | None]:
    fields = ("HwSchMode", "TdrDelay", "TdrDdiDelay", "TdrLevel")
    out: dict[str, int | None] = {k: None for k in fields}
    if sys.platform != "win32":
        return out
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, GRAPHICS_DRIVERS_SUBKEY, 0, winreg.KEY_READ) as key:
            for name in fields:
                try:
                    val, _ = winreg.QueryValueEx(key, name)
                    out[name] = int(val)
                except FileNotFoundError:
                    out[name] = None
    except OSError:
        pass
    return out


def _read_user_gpu_preferences_count() -> int:
    if sys.platform != "win32":
        return 0
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, USER_GPU_PREFS_SUBKEY, 0, winreg.KEY_READ) as key:
            _, num_values, _ = winreg.QueryInfoKey(key)
            return int(num_values)
    except OSError:
        return 0


def _read_active_power_scheme() -> dict[str, str | None]:
    if sys.platform != "win32":
        return {"guid": None, "name": None, "raw": None}
    try:
        proc = subprocess.run(
            ["powercfg", "/getactivescheme"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        raw = (proc.stdout or "").strip()
        m = re.search(r"([0-9a-fA-F-]{36})\s*\(([^)]+)\)", raw)
        if m:
            return {"guid": m.group(1), "name": m.group(2).strip(), "raw": raw}
        return {"guid": None, "name": None, "raw": raw}
    except OSError as exc:
        return {"guid": None, "name": None, "raw": str(exc)}


def _inspect_system32_gpu_dlls() -> dict[str, bool]:
    dll_names = (
        "amdhip64_6.dll",
        "amdhip64_7.dll",
        "vulkan-1.dll",
        "d3d12.dll",
        "nvcuda.dll",
        "DirectML.dll",
    )
    if sys.platform != "win32":
        return {name: False for name in dll_names}
    sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    sys32 = sys_root / "System32"
    return {name: (sys32 / name).is_file() for name in dll_names}


def inspect_windows_gpu_env(device_id: int = 0) -> WindowsEnvInspection:
    """Strictly READ-ONLY inspection of Windows WDDM/HAGS/TDR, power scheme, and GPU runtimes."""
    gd = _read_hklm_graphics_drivers()
    pwr = _read_active_power_scheme()
    dlls = _inspect_system32_gpu_dlls()
    dml = check_wddm_directml_safety(device_id=device_id)
    gpu_prefs_cnt = _read_user_gpu_preferences_count()

    warnings: list[str] = []
    if sys.platform == "win32":
        if gd.get("TdrLevel") == 0:
            warnings.append(
                "TdrLevel=0 disables WDDM TDR recovery completely; restore TdrLevel=3 (Recover) to avoid hard freezes."
            )
        if dlls.get("amdhip64_7.dll"):
            warnings.append(
                "amdhip64_7.dll detected in System32; Chrono strictly binds amdhip64_6.dll only (NEVER load amdhip64_7.dll)."
            )
        if not dlls.get("amdhip64_6.dll") and not dlls.get("nvcuda.dll") and dlls.get("vulkan-1.dll"):
            warnings.append(
                "Neither amdhip64_6.dll nor nvcuda.dll found; Vulkan hardware compute queue (vulkan-1.dll) is available."
            )
        if not dml.safe_for_rocm_dgpu:
            warnings.append(dml.recommendation)
        scheme_name = (pwr.get("name") or "").lower()
        if "balanced" in scheme_name or "power saver" in scheme_name:
            warnings.append(
                f"Active power scheme is '{pwr.get('name')}'; High Performance reduces PCIe/GPU clock ramp latency."
            )

    return WindowsEnvInspection(
        platform=sys.platform,
        dry_run=True,
        read_only_verified=True,
        graphics_drivers=gd,
        power_scheme=pwr,
        runtime_dlls=dlls,
        directml_safety=asdict(dml),
        user_gpu_preferences_count=gpu_prefs_cnt,
        warnings=tuple(warnings),
    )


def _ps_dword_set_cmd(key_ps_path: str, name: str, val: int) -> str:
    return (
        f"New-ItemProperty -Path '{key_ps_path}' -Name '{name}' "
        f"-PropertyType DWord -Value {int(val)} -Force | Out-Null"
    )


def _ps_dword_rollback_cmd(key_ps_path: str, name: str, prev: int | None) -> str:
    if prev is None:
        return f"Remove-ItemProperty -Path '{key_ps_path}' -Name '{name}' -ErrorAction SilentlyContinue"
    return _ps_dword_set_cmd(key_ps_path, name, prev)


def generate_tuning_proposal(
    inspection: WindowsEnvInspection,
    *,
    target_tdr_delay: int = 10,
    target_tdr_ddi_delay: int = 10,
    propose_hags: bool = False,
) -> TuningProposal:
    """Build an auditable, reversible dry-run PowerShell proposal without touching the OS."""
    gd = inspection.graphics_drivers
    items: list[RegistryProposalItem] = []
    notes: list[str] = [
        "DRY-RUN ONLY: No Windows registry, bcdedit, driver, or power setting has been modified.",
        "Chrono already applies user-mode ScopedWinHighResTimer (winmm.dll timeBeginPeriod(1)) and "
        "WDDM 250 ms non-stalling hipEventQuery sync without requiring administrator privileges.",
    ]

    cur_tdr = gd.get("TdrDelay")
    if cur_tdr is None or cur_tdr < target_tdr_delay:
        items.append(
            RegistryProposalItem(
                key_path=GRAPHICS_DRIVERS_PS_PATH,
                value_name="TdrDelay",
                value_type="REG_DWORD",
                current_value=cur_tdr,
                proposed_value=int(target_tdr_delay),
                reason="Extend WDDM GPU compute timeout safely above Windows 2s default while preserving TDR recovery.",
                requires_reboot=True,
                apply_ps_cmd=_ps_dword_set_cmd(GRAPHICS_DRIVERS_PS_PATH, "TdrDelay", target_tdr_delay),
                rollback_ps_cmd=_ps_dword_rollback_cmd(GRAPHICS_DRIVERS_PS_PATH, "TdrDelay", cur_tdr),
            )
        )

    cur_ddi = gd.get("TdrDdiDelay")
    if cur_ddi is None or cur_ddi < target_tdr_ddi_delay:
        items.append(
            RegistryProposalItem(
                key_path=GRAPHICS_DRIVERS_PS_PATH,
                value_name="TdrDdiDelay",
                value_type="REG_DWORD",
                current_value=cur_ddi,
                proposed_value=int(target_tdr_ddi_delay),
                reason="Match DDI preemption grace period to TdrDelay to prevent premature WDDM driver resets.",
                requires_reboot=True,
                apply_ps_cmd=_ps_dword_set_cmd(GRAPHICS_DRIVERS_PS_PATH, "TdrDdiDelay", target_tdr_ddi_delay),
                rollback_ps_cmd=_ps_dword_rollback_cmd(GRAPHICS_DRIVERS_PS_PATH, "TdrDdiDelay", cur_ddi),
            )
        )

    cur_level = gd.get("TdrLevel")
    if cur_level != 3:
        items.append(
            RegistryProposalItem(
                key_path=GRAPHICS_DRIVERS_PS_PATH,
                value_name="TdrLevel",
                value_type="REG_DWORD",
                current_value=cur_level,
                proposed_value=3,
                reason="Keep documented Microsoft TdrLevel=3 (TdrLevelRecover) active; never disable TDR.",
                requires_reboot=True,
                apply_ps_cmd=_ps_dword_set_cmd(GRAPHICS_DRIVERS_PS_PATH, "TdrLevel", 3),
                rollback_ps_cmd=_ps_dword_rollback_cmd(GRAPHICS_DRIVERS_PS_PATH, "TdrLevel", cur_level),
            )
        )

    cur_hags = gd.get("HwSchMode")
    if propose_hags and cur_hags != 2:
        items.append(
            RegistryProposalItem(
                key_path=GRAPHICS_DRIVERS_PS_PATH,
                value_name="HwSchMode",
                value_type="REG_DWORD",
                current_value=cur_hags,
                proposed_value=2,
                reason="Enable Windows WDDM Hardware-Accelerated GPU Scheduling (HAGS) for lower submit latency.",
                requires_reboot=True,
                apply_ps_cmd=_ps_dword_set_cmd(GRAPHICS_DRIVERS_PS_PATH, "HwSchMode", 2),
                rollback_ps_cmd=_ps_dword_rollback_cmd(GRAPHICS_DRIVERS_PS_PATH, "HwSchMode", cur_hags),
            )
        )
    elif not propose_hags:
        notes.append(
            f"HwSchMode (HAGS) is currently {cur_hags!r} (OS default/unset). Left unchanged by default; "
            "pass --propose-hags to preview enabling HwSchMode=2 (requires reboot)."
        )

    requires_reboot = any(it.requires_reboot for it in items)

    apply_lines = [
        "# Chrono Windows WDDM Tuning Proposal — DRY-RUN PREVIEW (Reversible)",
        "# Requires an elevated PowerShell prompt ONLY if you explicitly choose to run it.",
        "$ErrorActionPreference = 'Stop'",
    ]
    rollback_lines = [
        "# Chrono Windows WDDM Tuning Rollback Script",
        "# Restores exact values captured prior to applying the proposal.",
        "$ErrorActionPreference = 'Stop'",
    ]
    if not items:
        apply_lines.append("Write-Host 'No registry changes recommended; current WDDM settings are already optimal.'")
        rollback_lines.append("Write-Host 'No registry rollback needed.'")
    else:
        for it in items:
            apply_lines.append(
                f"# {it.value_name}: {it.current_value!r} -> {it.proposed_value!r} ({it.reason})"
            )
            apply_lines.append(it.apply_ps_cmd)
            rollback_lines.append(
                f"# Restore {it.value_name} -> {it.current_value!r}"
            )
            rollback_lines.append(it.rollback_ps_cmd)
        if requires_reboot:
            apply_lines.append("Write-Host 'Reboot Windows for GraphicsDrivers registry changes to take effect.'")
            rollback_lines.append("Write-Host 'Reboot Windows for rolled-back GraphicsDrivers values to take effect.'")

    return TuningProposal(
        dry_run=True,
        requires_reboot=requires_reboot,
        items=tuple(items),
        notes=tuple(notes),
        apply_script_ps1="\n".join(apply_lines) + "\n",
        rollback_script_ps1="\n".join(rollback_lines) + "\n",
    )


def build_full_dry_run_report(
    *,
    device_id: int = 0,
    target_tdr_delay: int = 10,
    target_tdr_ddi_delay: int = 10,
    propose_hags: bool = False,
) -> dict[str, Any]:
    insp = inspect_windows_gpu_env(device_id=device_id)
    prop = generate_tuning_proposal(
        insp,
        target_tdr_delay=target_tdr_delay,
        target_tdr_ddi_delay=target_tdr_ddi_delay,
        propose_hags=propose_hags,
    )
    return {
        "inspection": insp.to_dict(),
        "proposal": prop.to_dict(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Chrono Read-Only Windows WDDM / HAGS / TDR Inspector & Reversible Dry-Run Script Generator"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Read-only inspection and PowerShell preview (default; never modifies Windows).",
    )
    parser.add_argument(
        "--apply-confirmed",
        action="store_true",
        default=False,
        help="Explicit opt-in gate (requires interactive confirmation + CHRONO_ALLOW_WIN_ENV_APPLY=1).",
    )
    parser.add_argument(
        "--propose-hags",
        action="store_true",
        default=False,
        help="Include HwSchMode=2 (HAGS) in the dry-run proposal preview.",
    )
    parser.add_argument(
        "--tdr-delay",
        type=int,
        default=10,
        help="Proposed TdrDelay seconds in dry-run preview (default: 10).",
    )
    parser.add_argument(
        "--tdr-ddi-delay",
        type=int,
        default=10,
        help="Proposed TdrDdiDelay seconds in dry-run preview (default: 10).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit machine-readable JSON report.",
    )
    args = parser.parse_args(argv)

    report = build_full_dry_run_report(
        target_tdr_delay=args.tdr_delay,
        target_tdr_ddi_delay=args.tdr_ddi_delay,
        propose_hags=args.propose_hags,
    )

    if args.apply_confirmed:
        # Double safety interlock: refuse automated / non-interactive mutation unconditionally!
        if os.environ.get("CHRONO_ALLOW_WIN_ENV_APPLY") != "1" or not sys.stdin.isatty():
            sys.stderr.write(
                "[Chrono Safety Guard] Refusing to apply Windows registry changes without BOTH "
                "interactive TTY confirmation and CHRONO_ALLOW_WIN_ENV_APPLY=1. Emitting dry-run preview instead.\n"
            )
        else:
            sys.stdout.write(report["proposal"]["apply_script_ps1"])
            ans = input("Type APPLY to execute the above reversible PowerShell commands (anything else cancels): ")
            if ans.strip() != "APPLY":
                sys.stdout.write("Cancelled. Zero Windows settings were modified.\n")
                return 0
            if sys.platform != "win32":
                sys.stderr.write("Not on Windows; nothing to apply.\n")
                return 1
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", report["proposal"]["apply_script_ps1"]],
                check=False,
            )
            return int(proc.returncode)

    if args.json:
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        return 0

    insp = report["inspection"]
    prop = report["proposal"]
    sys.stdout.write("=== Chrono Windows WDDM / GPU Environment Inspection (READ-ONLY DRY-RUN) ===\n")
    sys.stdout.write(f"Platform       : {insp['platform']}\n")
    sys.stdout.write(f"GraphicsDrivers: {insp['graphics_drivers']}\n")
    sys.stdout.write(f"Power Scheme   : {insp['power_scheme'].get('name')} ({insp['power_scheme'].get('guid')})\n")
    sys.stdout.write(f"Runtime DLLs   : {insp['runtime_dlls']}\n")
    sys.stdout.write(f"DirectML Guard : {insp['directml_safety']}\n")
    if insp["warnings"]:
        sys.stdout.write("Warnings:\n")
        for w in insp["warnings"]:
            sys.stdout.write(f"  - {w}\n")
    sys.stdout.write("\n--- Proposed Apply Script (DRY-RUN PREVIEW ONLY) ---\n")
    sys.stdout.write(prop["apply_script_ps1"])
    sys.stdout.write("\n--- Matching Rollback Script ---\n")
    sys.stdout.write(prop["rollback_script_ps1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
