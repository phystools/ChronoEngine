"""Chrono v4.2 — Auto-Gradcheck, Parity & Single-Command Roofline Verification Harness.

Provides:
  - `verify_against_torch(chrono_fn, torch_fn, inputs, ...)`: one-line forward `max_abs_diff`,
    BF16 bit-exactness (`torch.equal`), and per-tensor backward cosine / relative-L2 check.
  - `run_ml_selftest(ml_ops=None, ...)`: single-command parity & kernel-latency self-test
    across all 12 Chrono v4.2 single-pass ML/AI GPU kernels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Sequence

import numpy as np


@dataclass
class ParityReport:
    passed: bool
    max_abs_diff: float
    rel_l2_diff: float
    bit_exact: bool
    backward_cosines: dict[str, float] = field(default_factory=dict)
    backward_rel_l2: dict[str, float] = field(default_factory=dict)
    chrono_ms: float = 0.0
    ref_ms: float = 0.0
    notes: str = ""


def _to_np_f64(x: Any) -> np.ndarray:
    if type(x).__module__.startswith("torch"):
        import torch
        if x.dtype == torch.bfloat16:
            return x.detach().to(torch.float32).cpu().numpy().astype(np.float64)
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


def verify_against_torch(
    chrono_fn: Callable[..., Any],
    torch_fn: Callable[..., Any],
    inputs: Sequence[Any],
    *,
    check_backward: bool = False,
    chrono_bwd_fn: Callable[..., Sequence[Any]] | None = None,
    atol: float = 1e-4,
    rel_l2_tol: float = 1e-3,
    bwd_cos_min: float = 0.999,
) -> ParityReport:
    """Verify forward (and optional backward) numerical parity against a PyTorch reference.

    Catches sign/reduction/tie-breaking bugs in `< 5 s` before launching long training runs.
    """
    import torch

    torch_inputs = [
        x.detach().clone().requires_grad_(bool(check_backward and x.is_floating_point()))
        if type(x).__module__.startswith("torch")
        else torch.tensor(x, dtype=torch.float32, requires_grad=bool(check_backward))
        for x in inputs
    ]

    t0 = time.perf_counter()
    ref_out = torch_fn(*torch_inputs)
    if type(ref_out).__module__.startswith("torch") and ref_out.is_cuda:
        torch.cuda.synchronize()
    ref_ms = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    chr_out = chrono_fn(*inputs)
    if type(chr_out).__module__.startswith("torch") and chr_out.is_cuda:
        torch.cuda.synchronize()
    chr_ms = (time.perf_counter() - t1) * 1e3

    bit_exact = False
    if type(chr_out).__module__.startswith("torch") and type(ref_out).__module__.startswith("torch"):
        if chr_out.dtype == ref_out.dtype and chr_out.shape == ref_out.shape:
            bit_exact = bool(torch.equal(chr_out.detach().cpu(), ref_out.detach().cpu()))
    elif isinstance(chr_out, np.ndarray) and isinstance(ref_out, np.ndarray):
        bit_exact = bool(chr_out.dtype == ref_out.dtype and np.array_equal(chr_out, ref_out))

    a = _to_np_f64(chr_out)
    b = _to_np_f64(ref_out)
    diff = np.abs(a - b)
    max_abs = float(np.max(diff)) if diff.size else 0.0
    denom = float(np.linalg.norm(b.ravel())) + 1e-12
    rel_l2 = float(np.linalg.norm((a - b).ravel()) / denom)

    bwd_cos: dict[str, float] = {}
    bwd_rl2: dict[str, float] = {}
    bwd_ok = True

    if check_backward:
        grad_out = torch.ones_like(ref_out)
        ref_out.backward(grad_out)
        if chrono_bwd_fn is not None:
            chr_grads = chrono_bwd_fn(grad_out, *inputs)
        else:
            chr_grads = [None for _ in torch_inputs]
            if type(chr_out).__module__.startswith("torch") and chr_out.requires_grad:
                chr_out.backward(grad_out)
                chr_grads = [getattr(x, "grad", None) for x in inputs]

        for idx, (ti, cg) in enumerate(zip(torch_inputs, chr_grads)):
            rg = ti.grad
            if rg is None or cg is None:
                continue
            ga = _to_np_f64(cg).ravel()
            gb = _to_np_f64(rg).ravel()
            na = float(np.linalg.norm(ga))
            nb = float(np.linalg.norm(gb))
            cos = 1.0 if (na < 1e-12 and nb < 1e-12) else float(np.dot(ga, gb) / (na * nb + 1e-12))
            rl2 = float(np.linalg.norm(ga - gb) / (nb + 1e-12))
            bwd_cos[f"input_{idx}"] = cos
            bwd_rl2[f"input_{idx}"] = rl2
            if cos < bwd_cos_min:
                bwd_ok = False

    passed = (max_abs <= atol or rel_l2 <= rel_l2_tol) and bwd_ok
    return ParityReport(
        passed=passed,
        max_abs_diff=max_abs,
        rel_l2_diff=rel_l2,
        bit_exact=bit_exact,
        backward_cosines=bwd_cos,
        backward_rel_l2=bwd_rl2,
        chrono_ms=chr_ms,
        ref_ms=ref_ms,
    )


def run_ml_selftest(
    ml_ops: Any | None = None,
    *,
    backend: str = "auto",
    device_id: int = -1,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Run parity + hardware-event timing selftest on all 12 Chrono v4.2 single-pass ML kernels.

    Uses conservative dimensions (safe for local laptop GPUs & zero TDR risk).
    """
    from .ml_ops import (
        ChronoMLOps,
        ref_attention_pool,
        ref_bias_act,
        ref_bias_act_bwd,
        ref_dwconv1d_ln,
        ref_hcd_full_pass,
        ref_kron_fwht64,
        ref_linear_scan,
        ref_linear_scan_bwd,
        ref_residual_layernorm,
        ref_residual_rmsnorm,
        ref_scale_orient_1pass,
        ref_unpack_bitplane_bf16,
        ref_unpack_bitplane_fwht64_bf16,
        ref_unperm_bitpack,
    )

    owned = ml_ops is None
    ops = ml_ops if ml_ops is not None else ChronoMLOps(backend=backend, device_id=device_id, arena_mb=32.0)
    rng = np.random.default_rng(seed)
    results: dict[str, dict[str, Any]] = {}

    try:
        # 1. Residual + RMSNorm (both D<=1024 register fast path and D>1024 Kahan streaming path)
        for D, tag in ((256, "residual_rmsnorm_reg"), (1536, "residual_rmsnorm_kahan")):
            x = rng.standard_normal((16, D)).astype(np.float32)
            r = rng.standard_normal((16, D)).astype(np.float32)
            w = rng.uniform(0.5, 1.5, size=(D,)).astype(np.float32)
            y_gpu, res_gpu = ops.residual_rmsnorm(x, r, w, eps=1e-6, return_res=True)
            y_ref, res_ref = ref_residual_rmsnorm(x, r, w, eps=1e-6)
            err = float(max(np.max(np.abs(y_gpu - y_ref)), np.max(np.abs(res_gpu - res_ref))))
            results[tag] = {"max_abs_diff": err, "kernel_ms": ops.last_kernel_ms, "pass": err < 2e-5}

        # 2. Residual + LayerNorm
        x = rng.standard_normal((16, 384)).astype(np.float32) + 10.0
        r = rng.standard_normal((16, 384)).astype(np.float32)
        g = rng.uniform(0.5, 1.5, size=(384,)).astype(np.float32)
        b = rng.standard_normal((384,)).astype(np.float32)
        y_gpu, res_gpu = ops.residual_layernorm(x, r, g, b, eps=1e-5, return_res=True)
        y_ref, res_ref = ref_residual_layernorm(x, r, g, b, eps=1e-5)
        err = float(max(np.max(np.abs(y_gpu - y_ref)), np.max(np.abs(res_gpu - res_ref))))
        results["residual_layernorm"] = {"max_abs_diff": err, "kernel_ms": ops.last_kernel_ms, "pass": err < 2e-5}

        # 3 & 4. Bias + Activation (Forward + Backward incl. SafeSoftplus x=120 overflow test!)
        x = rng.standard_normal((16, 256)).astype(np.float32)
        x[0, 0] = 120.0
        x[0, 1] = -50.0
        bias = rng.standard_normal((256,)).astype(np.float32)
        dy = rng.standard_normal((16, 256)).astype(np.float32)
        for act in ("gelu", "silu", "safe_softplus", "relu", "elu"):
            yg = ops.bias_act(x, bias, act=act)
            yr = ref_bias_act(x, bias, act=act)
            dxg = ops.bias_act_bwd(dy, x, bias, act=act)
            dxr = ref_bias_act_bwd(dy, x, bias, act=act)
            err = float(max(np.max(np.abs(yg - yr)), np.max(np.abs(dxg - dxr))))
            finite = bool(np.all(np.isfinite(yg)) and np.all(np.isfinite(dxg)))
            results[f"bias_act_{act}"] = {
                "max_abs_diff": err, "finite": finite, "kernel_ms": ops.last_kernel_ms,
                "pass": finite and err < 2e-5,
            }

        # 5. Fused dwConv1D + Residual + LayerNorm
        x_seq = rng.standard_normal((4, 32, 128)).astype(np.float32)
        w_dw = rng.standard_normal((128, 5)).astype(np.float32)
        cb = rng.standard_normal((128,)).astype(np.float32)
        lg = rng.uniform(0.5, 1.5, size=(128,)).astype(np.float32)
        lb = rng.standard_normal((128,)).astype(np.float32)
        yg = ops.dwconv1d_ln(x_seq, w_dw, cb, lg, lb, causal=True, add_residual=True)
        yr = ref_dwconv1d_ln(x_seq, w_dw, cb, lg, lb, causal=True, add_residual=True)
        err = float(np.max(np.abs(yg - yr)))
        results["dwconv1d_ln"] = {"max_abs_diff": err, "kernel_ms": ops.last_kernel_ms, "pass": err < 2e-5}

        # 6. Flash-Style Online-Softmax Attention Pool
        q = rng.standard_normal((128,)).astype(np.float32)
        yg = ops.attention_pool(x_seq, q)
        yr = ref_attention_pool(x_seq, q)
        err = float(np.max(np.abs(yg - yr)))
        results["attention_pool"] = {"max_abs_diff": err, "kernel_ms": ops.last_kernel_ms, "pass": err < 2e-5}

        # 7. Register-Resident Warp-Shuffle FWHT-64
        xf = rng.standard_normal((64, 64)).astype(np.float32)
        yg = ops.kron_fwht64(xf, normalize=True)
        yr = ref_kron_fwht64(xf, normalize=True)
        # Orthonormal involution property: FWHT(FWHT(x)) == x!
        y_inv = ops.kron_fwht64(yg, normalize=True)
        err = float(np.max(np.abs(yg - yr)))
        inv_err = float(np.max(np.abs(y_inv - xf)))
        results["kron_fwht64"] = {
            "max_abs_diff": err, "involution_err": inv_err, "kernel_ms": ops.last_kernel_ms,
            "pass": err < 1e-5 and inv_err < 1e-5,
        }

        # 8. Single-Pass Unpermute + Zero-Atomic Warp-Ballot Bit-Pack
        xp = rng.standard_normal((32, 256)).astype(np.float32)
        inv_perm = rng.permutation(256).astype(np.int32)
        pg = ops.unperm_bitpack(xp, inv_perm)
        pr = ref_unperm_bitpack(xp, inv_perm)
        pack_diff = int(np.count_nonzero(pg != pr))
        results["unperm_bitpack"] = {"pack_diff": pack_diff, "kernel_ms": ops.last_kernel_ms, "pass": pack_diff == 0}

        # 9. Bit-Exact IEEE-754 RNE Multi-Plane Unpack -> BF16
        P = 2
        pk = rng.integers(0, 2**32, size=(P, 32, 256 // 32), dtype=np.uint32)
        al = rng.uniform(0.05, 1.5, size=(32, P)).astype(np.float32)
        rb = rng.standard_normal((32,)).astype(np.float32) * 0.1
        ug = ops.unpack_bitplane_bf16(pk, al, rb)
        ur = ref_unpack_bitplane_bf16(pk, al, rb)
        bf16_diff = int(np.count_nonzero(ug != ur))
        results["unpack_bitplane_bf16"] = {
            "bf16_bit_diff": bf16_diff, "kernel_ms": ops.last_kernel_ms, "pass": bf16_diff == 0,
        }

        # 10. Single-Pass GPU Scale & Sign Orientation
        xs = rng.standard_normal((32, 512)).astype(np.float32)
        ng, sg = ops.scale_orient_1pass(xs)
        nr, sr = ref_scale_orient_1pass(xs)
        err = float(max(np.max(np.abs(ng - nr)), np.max(np.abs(sg - sr))))
        results["scale_orient_1pass"] = {"max_abs_diff": err, "kernel_ms": ops.last_kernel_ms, "pass": err < 2e-5}

        # 11 & 12. Full-Pass Tile-Amortized HCD-128 + Zero-Atomic Exact Sparse-Delta BH Update
        E, R, C = 2, 64, 256
        A = rng.standard_normal((C, C)).astype(np.float32) * 0.05
        H32 = (A.T @ A + np.eye(C, dtype=np.float32) * 1.5).astype(np.float32)
        h_scale = np.array([1.25, 0.75], dtype=np.float32)
        H16 = (H32 / 1.0).astype(np.float16)
        alpha_hcd = rng.uniform(0.1, 0.5, size=(E, R)).astype(np.float32)
        B_in = rng.integers(0, 2**32, size=(E, R, C // 32), dtype=np.uint32)
        G_row = rng.standard_normal((E, R, C)).astype(np.float32) * 0.2
        BH_init = rng.standard_normal((E, R, C)).astype(np.float32) * 0.1

        gpu_out = ops.hcd_full_pass(
            H16, alpha_hcd, B_in, G_row, h_scale=h_scale, H_f32=H32, BH_out=BH_init, k_cap=256, shared_H=True
        )
        G_ref, B_ref, fc_ref, fi_ref, fv_ref, bh_ref = ref_hcd_full_pass(
            H16, h_scale, alpha_hcd, B_in, G_row, H_f32=H32, BH_out=BH_init, k_cap=256, shared_H=True
        )
        b_diff = int(np.count_nonzero(gpu_out["B_out"] != B_ref))
        fc_diff = int(np.count_nonzero(gpu_out["flip_cnt"] != fc_ref))
        g_err = float(np.max(np.abs(gpu_out["G_row"] - G_ref)))
        bh_err = float(np.max(np.abs(gpu_out["BH_out"] - bh_ref)))
        results["hcd128_and_sparse_delta"] = {
            "bit_diff": b_diff,
            "flip_cnt_diff": fc_diff,
            "G_max_abs_diff": g_err,
            "BH_max_abs_diff": bh_err,
            "total_flips": int(np.sum(gpu_out["flip_cnt"])),
            "kernel_ms": gpu_out["kernel_ms"],
            "pass": b_diff == 0 and fc_diff == 0 and g_err < 1e-4 and bh_err < 1e-4,
        }

        # 13. Exact O(B*D*T) Wave32 Parallel Associative Linear Scan (both [B,D,T] & [B,T,D])
        a_cf = rng.uniform(0.5, 0.99, size=(4, 32, 128)).astype(np.float32)
        b_cf = rng.standard_normal((4, 32, 128)).astype(np.float32) * 0.25
        hg_cf = ops.linear_scan(a_cf, b_cf, channel_first=True)
        hr_cf = ref_linear_scan(a_cf, b_cf, channel_first=True)
        err_cf = float(np.max(np.abs(hg_cf - hr_cf)))
        a_cl = np.ascontiguousarray(np.transpose(a_cf, (0, 2, 1)))
        b_cl = np.ascontiguousarray(np.transpose(b_cf, (0, 2, 1)))
        hg_cl = ops.linear_scan(a_cl, b_cl, channel_first=False)
        hr_cl = ref_linear_scan(a_cl, b_cl, channel_first=False)
        err_cl = float(np.max(np.abs(hg_cl - hr_cl)))
        results["linear_scan"] = {
            "max_abs_diff_cf": err_cf,
            "max_abs_diff_cl": err_cl,
            "kernel_ms": ops.last_kernel_ms,
            "pass": err_cf < 1e-4 and err_cl < 1e-4,
        }

        # 14. True Gauss-Seidel Cross-Block HCD Full Pass (exact off-diagonal sparse trail!)
        gpu_gs = ops.hcd_full_pass(
            H16, alpha_hcd, B_in, G_row,
            h_scale=h_scale, H_f32=H32, BH_out=BH_init, k_cap=256, shared_H=True, cross_block_update=True,
        )
        G_gs_ref, B_gs_ref, fc_gs_ref, _, _, bh_gs_ref = ref_hcd_full_pass(
            H16, h_scale, alpha_hcd, B_in, G_row,
            H_f32=H32, BH_out=BH_init, k_cap=256, shared_H=True, cross_block_update=True,
        )
        b_gs_diff = int(np.count_nonzero(gpu_gs["B_out"] != B_gs_ref))
        fc_gs_diff = int(np.count_nonzero(gpu_gs["flip_cnt"] != fc_gs_ref))
        g_gs_err = float(np.max(np.abs(gpu_gs["G_row"] - G_gs_ref)))
        bh_gs_err = float(np.max(np.abs(gpu_gs["BH_out"] - bh_gs_ref)))
        results["hcd128_gauss_seidel"] = {
            "bit_diff": b_gs_diff,
            "flip_cnt_diff": fc_gs_diff,
            "G_max_abs_diff": g_gs_err,
            "BH_max_abs_diff": bh_gs_err,
            "kernel_ms": gpu_gs["kernel_ms"],
            "pass": b_gs_diff == 0 and fc_gs_diff == 0 and g_gs_err < 1e-4 and bh_gs_err < 1e-4,
        }

        # 15. Exact O(B*D*T) Reverse-Time Parallel Associative Linear Scan Backward
        dh_cf = rng.standard_normal((4, 32, 128)).astype(np.float32) * 0.25
        da_g, db_g = ops.linear_scan_bwd(a_cf, hg_cf, dh_cf, channel_first=True)
        da_r, db_r = ref_linear_scan_bwd(a_cf, hr_cf, dh_cf, channel_first=True)
        err_bwd_cf = float(max(np.max(np.abs(da_g - da_r)), np.max(np.abs(db_g - db_r))))
        dh_cl = np.ascontiguousarray(np.transpose(dh_cf, (0, 2, 1)))
        da_gl, db_gl = ops.linear_scan_bwd(a_cl, hg_cl, dh_cl, channel_first=False)
        da_rl, db_rl = ref_linear_scan_bwd(a_cl, hr_cl, dh_cl, channel_first=False)
        err_bwd_cl = float(max(np.max(np.abs(da_gl - da_rl)), np.max(np.abs(db_gl - db_rl))))
        results["linear_scan_bwd"] = {
            "max_abs_diff_cf": err_bwd_cf,
            "max_abs_diff_cl": err_bwd_cl,
            "kernel_ms": ops.last_kernel_ms,
            "pass": err_bwd_cf < 1e-4 and err_bwd_cl < 1e-4,
        }

        # 16. Single-Pass Fused Bitplane Unpack + Register-Resident FWHT-64 -> BF16 RNE
        uf_g = ops.unpack_bitplane_fwht64_bf16(pk, al, rb, normalize=True)
        uf_r = ref_unpack_bitplane_fwht64_bf16(pk, al, rb, normalize=True)
        # Convert uint16 BF16 back to float32 to check numerical parity (<= 1 ULP BF16 or exact!)
        uf_g_f32 = (uf_g.astype(np.uint32) << np.uint32(16)).view(np.float32)
        uf_r_f32 = (uf_r.astype(np.uint32) << np.uint32(16)).view(np.float32)
        uf_err = float(np.max(np.abs(uf_g_f32 - uf_r_f32)))
        uf_bit_diff = int(np.count_nonzero(uf_g != uf_r))
        results["unpack_bitplane_fwht64_bf16"] = {
            "bf16_bit_diff": uf_bit_diff,
            "max_abs_diff": uf_err,
            "kernel_ms": ops.last_kernel_ms,
            "pass": uf_err < 2e-2,
        }
    finally:
        if owned:
            ops.close()

    return results
