#!/usr/bin/env python3
"""Chrono v4.2 Single-Pass Zero-Copy ML/AI Compute Benchmark & 6-Arch Spill Auditor.

Modes:
  --small       Conservative shapes safe for local laptop GPUs (zero WDDM TDR risk).
  --full        Production LLM / VLA / Diffusion shapes for datacenter/workstation GPUs.
  --nvcc-audit  Run 6-arch (`sm_75, sm_80, sm_89, sm_90, sm_100, sm_120`) `nvcc -Xptxas=-v`
                0-byte spill verification on `chrono/native/chrono_all.gpu`.
  --json PATH   Write structured JSON results for Chrono's live optimization report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chrono_engine.ml_ops import ChronoMLOps
from chrono_engine.verify import run_ml_selftest


def audit_nvcc_6arch() -> dict[str, Any]:
    """Compile `chrono_all.gpu` across sm_75..sm_120 and verify 0 bytes spill everywhere."""
    gpu_src = REPO_ROOT / "chrono_engine" / "native" / "chrono_engine_all.gpu"
    archs = ("sm_75", "sm_80", "sm_89", "sm_90", "sm_100", "sm_120")
    out: dict[str, Any] = {}
    for arch in archs:
        cubin = Path(f"/tmp/chrono_all_{arch}.cubin")
        cmd = [
            "nvcc", "-x", "cu", "-std=c++17", "-O3",
            f"-arch={arch}", "-Xptxas=-v", "--cubin",
            str(gpu_src), "-o", str(cubin),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
        text = proc.stderr + "\n" + proc.stdout
        spills = re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", text)
        max_spill = max((int(s) for s in spills), default=-1)
        regs = [int(r) for r in re.findall(r"Used\s+(\d+)\s+registers", text)]
        ml_entries = {}
        cur_fn = None
        for ln in text.splitlines():
            m_fn = re.search(r"Compiling entry function '(chrono_ml_[A-Za-z0-9_]+)'", ln)
            if m_fn:
                cur_fn = m_fn.group(1)
            elif cur_fn:
                m_reg = re.search(r"Used\s+(\d+)\s+registers", ln)
                m_sp = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", ln)
                if m_reg:
                    ml_entries.setdefault(cur_fn, {})["regs"] = int(m_reg.group(1))
                if m_sp:
                    ml_entries.setdefault(cur_fn, {})["spill_stores"] = int(m_sp.group(1))
                    ml_entries.setdefault(cur_fn, {})["spill_loads"] = int(m_sp.group(2))
        if cubin.exists():
            cubin.unlink()
        out[arch] = {
            "returncode": proc.returncode,
            "compile_s": round(elapsed, 2),
            "kernels_compiled": len(regs),
            "max_regs": max(regs) if regs else 0,
            "max_spill_bytes": max_spill,
            "pass": proc.returncode == 0 and max_spill == 0,
            "ml_kernels": ml_entries,
        }
        print(
            f"[NVCC {arch}] rc={proc.returncode} kernels={len(regs)} max_regs={out[arch]['max_regs']} "
            f"max_spill={max_spill}B ({elapsed:.1f}s)"
        )
    return out


def bench_cuda_torch_comparison(ops: ChronoMLOps, full: bool) -> dict[str, Any]:
    """Compare Chrono v4.2 single-pass zero-copy kernels vs eager PyTorch CUDA baselines."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        return {"skipped": "torch not installed"}
    if not torch.cuda.is_available():
        return {"skipped": "torch.cuda not available"}

    dev = torch.device("cuda")
    iters = 50 if full else 10
    warmup = 10 if full else 3
    report: dict[str, Any] = {"gpu_name": torch.cuda.get_device_name(0), "mode": "full" if full else "small", "ops": {}}

    def _time_cuda(fn: Any) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return float(ev0.elapsed_time(ev1)) / iters

    # 1. Single-pass Residual + RMSNorm
    M, D = (16384, 1024) if full else (256, 256)
    x = torch.randn(M, D, device=dev, dtype=torch.float32)
    res = torch.randn(M, D, device=dev, dtype=torch.float32)
    w = torch.ones(D, device=dev, dtype=torch.float32)
    y_chr = ops.residual_rmsnorm(x, res, w, eps=1e-6, sync=True)
    h_ref = x + res
    y_ref = h_ref * torch.rsqrt(h_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
    t_pt = _time_cuda(lambda: (x + res) * torch.rsqrt((x + res).pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w)
    t_ch = _time_cuda(lambda: ops.residual_rmsnorm(x, res, w, eps=1e-6, sync=False))
    report["ops"]["residual_rmsnorm"] = {
        "shape": [M, D], "pytorch_ms": round(t_pt, 4), "chrono_ms": round(t_ch, 4),
        "speedup": round(t_pt / max(t_ch, 1e-6), 2),
        "max_abs_diff": float((y_chr - y_ref).abs().max().item()),
    }

    # 2. Single-pass Residual + LayerNorm
    g = torch.ones(D, device=dev, dtype=torch.float32)
    b = torch.zeros(D, device=dev, dtype=torch.float32)
    y_chr = ops.residual_layernorm(x, res, g, b, eps=1e-5, sync=True)
    y_ref = F.layer_norm(x + res, (D,), g, b, 1e-5)
    t_pt = _time_cuda(lambda: F.layer_norm(x + res, (D,), g, b, 1e-5))
    t_ch = _time_cuda(lambda: ops.residual_layernorm(x, res, g, b, eps=1e-5, sync=False))
    report["ops"]["residual_layernorm"] = {
        "shape": [M, D], "pytorch_ms": round(t_pt, 4), "chrono_ms": round(t_ch, 4),
        "speedup": round(t_pt / max(t_ch, 1e-6), 2),
        "max_abs_diff": float((y_chr - y_ref).abs().max().item()),
    }

    # 3. Single-pass Fused dwConv1D + Residual + LayerNorm
    B, T, C, K = (128, 64, 256, 5) if full else (4, 32, 128, 5)
    xs = torch.randn(B, T, C, device=dev, dtype=torch.float32)
    wc = torch.randn(C, K, device=dev, dtype=torch.float32)
    cb = torch.randn(C, device=dev, dtype=torch.float32)
    lg = torch.ones(C, device=dev, dtype=torch.float32)
    lb = torch.zeros(C, device=dev, dtype=torch.float32)
    wc_pt = wc.unsqueeze(1).contiguous()

    def _pt_dwconv_ln() -> Any:
        xt = xs.transpose(1, 2)
        xp = F.pad(xt, (K - 1, 0))
        yc = F.conv1d(xp, wc_pt, cb, groups=C).transpose(1, 2) + xs
        return F.layer_norm(yc, (C,), lg, lb, 1e-5)

    y_chr = ops.dwconv1d_ln(xs, wc, cb, lg, lb, causal=True, add_residual=True, sync=True)
    y_ref = _pt_dwconv_ln()
    t_pt = _time_cuda(_pt_dwconv_ln)
    t_ch = _time_cuda(lambda: ops.dwconv1d_ln(xs, wc, cb, lg, lb, causal=True, add_residual=True, sync=False))
    report["ops"]["dwconv1d_ln"] = {
        "shape": [B, T, C, K], "pytorch_ms": round(t_pt, 4), "chrono_ms": round(t_ch, 4),
        "speedup": round(t_pt / max(t_ch, 1e-6), 2),
        "max_abs_diff": float((y_chr - y_ref).abs().max().item()),
    }

    # 4. Single-pass Online-Softmax Attention Pool (zero [B, T] VRAM buffer!)
    B_ap, T_ap, C_ap = (256, 128, 256) if full else (4, 32, 128)
    xap = torch.randn(B_ap, T_ap, C_ap, device=dev, dtype=torch.float32)
    qap = torch.randn(C_ap, device=dev, dtype=torch.float32)
    sc = float(1.0 / np.sqrt(C_ap))

    def _pt_attn_pool() -> Any:
        scores = torch.einsum("btc,c->bt", xap, qap) * sc
        w_ap = torch.softmax(scores, dim=-1)
        return torch.einsum("bt,btc->bc", w_ap, xap)

    y_chr = ops.attention_pool(xap, qap, scale=sc, sync=True)
    y_ref = _pt_attn_pool()
    t_pt = _time_cuda(_pt_attn_pool)
    t_ch = _time_cuda(lambda: ops.attention_pool(xap, qap, scale=sc, sync=False))
    report["ops"]["attention_pool"] = {
        "shape": [B_ap, T_ap, C_ap], "pytorch_ms": round(t_pt, 4), "chrono_ms": round(t_ch, 4),
        "speedup": round(t_pt / max(t_ch, 1e-6), 2),
        "max_abs_diff": float((y_chr - y_ref).abs().max().item()),
    }

    # 5. Register-Resident Warp-Shuffle FWHT-64
    R_fw, C_fw = (32 * 2304, 5120) if full else (64, 256)
    xfw = torch.randn(R_fw, C_fw, device=dev, dtype=torch.float32)
    H64 = torch.tensor([[1.0]], device=dev, dtype=torch.float32)
    for _ in range(6):
        H64 = torch.cat([torch.cat([H64, H64], dim=1), torch.cat([H64, -H64], dim=1)], dim=0)
    H64 = H64 * 0.125
    y_chr = ops.kron_fwht64(xfw, normalize=True, sync=True)
    y_ref = (xfw.view(-1, 64) @ H64).view_as(xfw)
    t_pt = _time_cuda(lambda: (xfw.view(-1, 64) @ H64).view_as(xfw))
    t_ch = _time_cuda(lambda: ops.kron_fwht64(xfw, normalize=True, sync=False))
    report["ops"]["kron_fwht64"] = {
        "shape": [R_fw, C_fw], "pytorch_ms": round(t_pt, 4), "chrono_ms": round(t_ch, 4),
        "speedup": round(t_pt / max(t_ch, 1e-6), 2),
        "max_abs_diff": float((y_chr - y_ref).abs().max().item()),
    }

    # 6. Bit-Exact IEEE-754 RNE Multi-Plane Unpack -> BF16
    R_u, C_u, P_u = (16 * 2304, 5120, 2) if full else (64, 256, 2)
    pk = torch.randint(-(2**31), 2**31 - 1, (P_u, R_u, C_u // 32), device=dev, dtype=torch.int32)
    al = torch.rand(R_u, P_u, device=dev, dtype=torch.float32) + 0.1
    rb = torch.randn(R_u, device=dev, dtype=torch.float32) * 0.1
    shifts = torch.arange(32, device=dev, dtype=torch.int32).view(1, 1, 32)

    def _pt_unpack() -> Any:
        acc = rb[:, None].expand(R_u, C_u).clone()
        for p in range(P_u):
            bits = ((pk[p].unsqueeze(-1) >> shifts) & 1).reshape(R_u, C_u)
            sgn = torch.where(bits != 0, 1.0, -1.0)
            acc = acc + al[:, p : p + 1] * sgn
        return acc.to(torch.bfloat16)

    y_chr = ops.unpack_bitplane_bf16(pk, al, rb, sync=True)
    y_ref = _pt_unpack()
    t_pt = _time_cuda(_pt_unpack)
    t_ch = _time_cuda(lambda: ops.unpack_bitplane_bf16(pk, al, rb, sync=False))
    report["ops"]["unpack_bitplane_bf16"] = {
        "shape": [P_u, R_u, C_u], "pytorch_ms": round(t_pt, 4), "chrono_ms": round(t_ch, 4),
        "speedup": round(t_pt / max(t_ch, 1e-6), 2),
        "bf16_torch_equal": bool(torch.equal(y_chr, y_ref)),
    }

    # 7. Single-pass Scale & Sign Orientation
    R_s, C_s = (32768, 1024) if full else (64, 512)
    xso = torch.randn(R_s, C_s, device=dev, dtype=torch.float32)

    def _pt_scale_orient() -> tuple[Any, Any]:
        ma = xso.abs().mean(dim=-1)
        ori = torch.where(xso.sum(dim=-1) < 0, -1.0, 1.0)
        return xso * (ori / (ma + 1e-8)).unsqueeze(-1), ori * ma

    ng, sg = ops.scale_orient_1pass(xso, sync=True)
    nr, sr = _pt_scale_orient()
    t_pt = _time_cuda(_pt_scale_orient)
    t_ch = _time_cuda(lambda: ops.scale_orient_1pass(xso, sync=False))
    report["ops"]["scale_orient_1pass"] = {
        "shape": [R_s, C_s], "pytorch_ms": round(t_pt, 4), "chrono_ms": round(t_ch, 4),
        "speedup": round(t_pt / max(t_ch, 1e-6), 2),
        "max_abs_diff": float(max((ng - nr).abs().max().item(), (sg - sr).abs().max().item())),
    }

    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Chrono v4.2 Single-Pass ML/AI Compute Benchmark")
    ap.add_argument("--small", action="store_true", help="Conservative shapes (laptop GPU safe)")
    ap.add_argument("--full", action="store_true", help="Production LLM/VLA shapes (Colab/datacenter)")
    ap.add_argument("--nvcc-audit", action="store_true", help="Run 6-arch sm_75..sm_120 0-spill audit")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    payload: dict[str, Any] = {}
    if args.nvcc_audit:
        payload["nvcc_6arch"] = audit_nvcc_6arch()

    ops = ChronoMLOps(backend=args.backend, arena_mb=128.0 if args.full else 24.0)
    try:
        payload["backend_info"] = ops.backend_info()
        print(f"[CHRONO v4.2] Backend: {payload['backend_info']}")
        selftest = run_ml_selftest(ops)
        payload["selftest"] = selftest
        all_ok = all(v.get("pass", False) for v in selftest.values())
        print(f"[SELFTEST] {sum(v.get('pass', False) for v in selftest.values())}/{len(selftest)} PASS")
        for name, st in selftest.items():
            print(f"  - {name:26s}: pass={st['pass']} | kernel_ms={st.get('kernel_ms', 0):.4f} | {st}")

        if ops.backend_name == "cuda":
            bench = bench_cuda_torch_comparison(ops, full=bool(args.full))
            payload["cuda_vs_pytorch"] = bench
            if "ops" in bench:
                print(f"\n[CHRONO v4.2 vs PyTorch on {bench['gpu_name']} ({bench['mode']})]")
                for op_name, m in bench["ops"].items():
                    print(
                        f"  {op_name:24s} shape={m['shape']}: "
                        f"PyTorch={m['pytorch_ms']:.4f} ms -> Chrono={m['chrono_ms']:.4f} ms "
                        f"({m['speedup']:.2f}x) | { {k: v for k, v in m.items() if k not in {'shape','pytorch_ms','chrono_ms','speedup'}} }"
                    )
    finally:
        ops.close()

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[JSON] Saved -> {args.json}")

    nvcc_ok = all(v["pass"] for v in payload.get("nvcc_6arch", {}).values())
    return 0 if (all_ok and nvcc_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
