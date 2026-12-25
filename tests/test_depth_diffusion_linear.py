"""Parity, Convergence, Quantization-Envelope & Geometry Tests for O(HW) RGB-D Depth Diffusion & Normals.

Verifies all 3 zero-spill O(HW) ChronoEngine RGB-D kernels:
  1. `chrono_ml_aniso_depth_cond_f32`  — 4-neighbor Perona-Malik conductivities (`N, S, E, W`) in VRAM
  2. `chrono_ml_aniso_depth_rbsor_f32` — Checkerboard Red-Black SOR diffusion + quadratic envelope lock
  3. `chrono_ml_depth_normals_f32`     — Outward unit pinhole surface normals `(+gx*fx/z, -gy*fy/z, -1)`
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from chrono_engine.ml_ops import (
    ChronoMLOps,
    ref_aniso_depth_cond,
    ref_aniso_depth_rbsor_step,
    ref_anisotropic_depth_diffuse,
    ref_depth_normals,
)


def _try_open_ml_ops(arena_mb: float = 48.0) -> ChronoMLOps:
    try:
        return ChronoMLOps(backend="auto", arena_mb=arena_mb)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"ChronoEngine GPU backend unavailable: {exc}")


# ---------------------------------------------------------------------------
# 1. Perona-Malik Edge Conductivity Kernel (`chrono_ml_aniso_depth_cond_f32`)
# ---------------------------------------------------------------------------

def test_aniso_depth_cond_fp64_parity_and_invariants() -> None:
    """Verify < 1e-5 parity vs FP64 CPU reference, border clamping == 0, floor, and exact N/S + E/W symmetry."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    rng = np.random.default_rng(202643)
    try:
        configs = [
            # (shape, with_weights, sigma, min_cond)
            ((1, 1, 1), False, 0.1, 0.0),
            ((1, 17, 23), False, 0.12, 0.0),
            ((3, 48, 64), False, 0.10, 1e-4),
            ((3, 65, 97), True, 0.15, 5e-4),
            ((8, 120, 160), False, 0.25, 1e-5),
            ((2, 8, 64, 80), True, 0.20, 1e-3),  # batched [B, C, H, W]
        ]
        for shape, with_w, sigma, min_cond in configs:
            guide = rng.standard_normal(shape).astype(np.float32) * 0.5
            C = shape[1] if len(shape) == 4 else shape[0]
            cw = rng.uniform(0.2, 2.5, size=(C,)).astype(np.float32) if with_w else None

            got = ops.aniso_depth_cond(guide, cw, sigma=sigma, min_cond=min_cond)
            ref = ref_aniso_depth_cond(guide, cw, sigma=sigma, min_cond=min_cond)

            assert got.shape == ref.shape
            assert got.dtype == np.float32
            assert np.all(np.isfinite(got))
            max_diff = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
            assert max_diff < 1e-5, f"cond diff={max_diff:.3e} on shape={shape}"

            # Check strict 0.0f out-of-bounds Neumann border clamping & exact interior symmetry
            c4 = got[None, ...] if got.ndim == 3 else got
            assert float(np.max(np.abs(c4[:, 0, 0, :]))) == 0.0
            assert float(np.max(np.abs(c4[:, 1, -1, :]))) == 0.0
            assert float(np.max(np.abs(c4[:, 2, :, -1]))) == 0.0
            assert float(np.max(np.abs(c4[:, 3, :, 0]))) == 0.0
            H, W = c4.shape[2], c4.shape[3]
            if H > 1:
                assert np.array_equal(c4[:, 0, 1:, :], c4[:, 1, :-1, :])
                assert float(np.min(c4[:, 0, 1:, :])) >= min_cond - 1e-7
            if W > 1:
                assert np.array_equal(c4[:, 2, :, :-1], c4[:, 3, :, 1:])
                assert float(np.min(c4[:, 2, :, :-1])) >= min_cond - 1e-7
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 2. Single-Pass RB-SOR Parity (In-Place Packed vs Out-of-Place, Even & Odd W)
# ---------------------------------------------------------------------------

def test_aniso_depth_rbsor_step_parity_even_odd_and_inplace() -> None:
    """Verify exact FP64 parity for parity 0/1, even/odd widths, in-place vs out-of-place, and NaN guards."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    rng = np.random.default_rng(202644)
    try:
        for shape in ((1, 1), (1, 9), (9, 1), (17, 23), (32, 48), (2, 33, 47), (2, 40, 64)):
            depth = rng.uniform(0.5, 4.5, size=shape).astype(np.float32)
            g_shape = (shape[0], 3, shape[1], shape[2]) if len(shape) == 3 else (3, shape[0], shape[1])
            guide = rng.standard_normal(g_shape).astype(np.float32) * 0.3
            cond = ref_aniso_depth_cond(guide, sigma=0.15, min_cond=1e-4)

            z_meas = rng.uniform(0.6, 4.2, size=shape).astype(np.float32)
            valid_mask = (rng.random(size=shape) > 0.25).astype(np.float32)
            # Inject adversarial NaN / Inf / negative values in masked-out slots of z_meas
            if z_meas.size >= 4:
                flat_z = z_meas.ravel()
                flat_v = valid_mask.ravel()
                flat_v[0] = 0.0
                flat_z[0] = np.nan
                flat_v[1] = 0.0
                flat_z[1] = np.inf
                flat_v[2] = 1.0
                flat_z[2] = -1.0

            for parity in (0, 1):
                for in_place in (False, True):
                    got = ops.aniso_depth_rbsor_step(
                        depth, cond, z_meas, valid_mask,
                        parity=parity, omega=1.65, lambda_data=0.35,
                        env_abs=0.015, env_quad=0.004, in_place=in_place,
                    )
                    ref = ref_aniso_depth_rbsor_step(
                        depth, cond, z_meas, valid_mask,
                        parity=parity, omega=1.65, lambda_data=0.35,
                        env_abs=0.015, env_quad=0.004,
                    )
                    assert got.shape == ref.shape
                    assert np.all(np.isfinite(got))
                    max_diff = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
                    assert max_diff < 1e-5, (
                        f"rbsor step diff={max_diff:.3e} on shape={shape}, parity={parity}, in_place={in_place}"
                    )
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 3. Fused 16-Iter Diffusion FP64 Parity, Convergence & Cross-Edge Isolation
# ---------------------------------------------------------------------------

def test_anisotropic_depth_diffuse_fp64_parity() -> None:
    """Verify fused 1-call `anisotropic_depth_diffuse` (`1 cond + 32 RB-SOR`) matches FP64 reference < 1e-5."""
    ops = _try_open_ml_ops(arena_mb=64.0)
    rng = np.random.default_rng(202645)
    try:
        cases = [
            # (depth_shape, C, iters, use_zmeas, use_mask, env_abs, env_quad)
            ((48, 64), 3, 16, True, True, 0.0, 0.0),
            ((48, 64), 8, 16, True, True, 0.014, 0.0038),
            ((35, 51), 3, 12, True, False, 0.02, 0.002),
            ((32, 48), 4, 8, False, False, 0.0, 0.0),
            ((2, 40, 56), 8, 16, True, True, 0.01, 0.003),
        ]
        for d_shape, C, iters, use_zm, use_vm, env_abs, env_quad in cases:
            H, W = d_shape[-2], d_shape[-1]
            yy, xx = np.indices((H, W), dtype=np.float32)
            # Structured multi-channel guide (piecewise-smooth surfaces + sharp edges + mild noise)
            g_shape = (d_shape[0], C, H, W) if len(d_shape) == 3 else (C, H, W)
            guide = rng.standard_normal(g_shape).astype(np.float32) * 0.03
            base_x = (xx / float(W)) * 0.4 + 0.5 * (xx >= W // 2).astype(np.float32)
            base_y = (yy / float(H)) * 0.4 + 0.3 * np.sin(yy * 0.15)
            for c_i in range(C):
                pat = base_x if (c_i % 2 == 0) else base_y
                if len(d_shape) == 3:
                    guide[:, c_i, :, :] += pat[None, :, :]
                else:
                    guide[c_i, :, :] += pat

            depth = (1.2 + 1.8 * (xx >= W // 2).astype(np.float32) + 0.3 * np.sin(xx * 0.1) * np.cos(yy * 0.1))
            if len(d_shape) == 3:
                depth = np.broadcast_to(depth[None, :, :], d_shape).copy()
            depth = (depth + rng.normal(0.0, 0.15, size=d_shape)).astype(np.float32)
            z_meas = (depth + rng.normal(0.0, 0.08, size=d_shape)).astype(np.float32) if use_zm else None
            valid_mask = (rng.random(size=d_shape) > 0.3).astype(np.float32) if (use_zm and use_vm) else None
            if z_meas is not None and valid_mask is None:
                # Zero out 20% to exercise `z_meas > 0` implicit validity path
                z_meas = np.where(rng.random(size=d_shape) > 0.2, np.maximum(z_meas, 0.2), 0.0).astype(np.float32)

            got = ops.anisotropic_depth_diffuse(
                depth, guide, z_meas=z_meas, valid_mask=valid_mask,
                iters=iters, omega=1.65, sigma=0.15, lambda_data=0.25,
                env_abs=env_abs, env_quad=env_quad,
            )
            ref = ref_anisotropic_depth_diffuse(
                depth, guide, z_meas=z_meas, valid_mask=valid_mask,
                iters=iters, omega=1.65, sigma=0.15, lambda_data=0.25,
                env_abs=env_abs, env_quad=env_quad,
            )
            assert got.shape == ref.shape
            assert np.all(np.isfinite(got))
            max_diff = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
            assert max_diff < 1e-5, f"diffuse diff={max_diff:.3e} on d_shape={d_shape}, C={C}"

        # Adversarial pure white-noise guide stress test: strict relative parity < 1e-5 even on isolated dimers
        d_adv = rng.uniform(0.8, 3.8, size=(48, 64)).astype(np.float32)
        g_adv = rng.standard_normal((3, 48, 64)).astype(np.float32) * 0.25
        zm_adv = (d_adv + rng.normal(0.0, 0.08, size=(48, 64))).astype(np.float32)
        vm_adv = (rng.random(size=(48, 64)) > 0.3).astype(np.float32)
        got_adv = ops.anisotropic_depth_diffuse(
            d_adv, g_adv, z_meas=zm_adv, valid_mask=vm_adv,
            iters=16, omega=1.65, sigma=0.15, lambda_data=0.25,
        )
        ref_adv = ref_anisotropic_depth_diffuse(
            d_adv, g_adv, z_meas=zm_adv, valid_mask=vm_adv,
            iters=16, omega=1.65, sigma=0.15, lambda_data=0.25,
        )
        abs_adv = np.abs(got_adv.astype(np.float64) - ref_adv.astype(np.float64))
        rel_adv = abs_adv / np.maximum(np.abs(ref_adv.astype(np.float64)), 1.0)
        assert float(np.max(rel_adv)) < 1e-5, f"white-noise rel diff={float(np.max(rel_adv)):.3e}"
        assert float(np.percentile(abs_adv, 99)) < 1e-5
    finally:
        ops.close()


def test_rbsor_16iter_convergence_and_edge_preservation() -> None:
    """Verify 16-iter RB-SOR (omega=1.65) fills an interior void smoothly without bleeding across a sharp edge."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    try:
        H, W = 64, 96
        # Left half: foreground plane at z=1.2 m (guide=0.0); Right half: background wall at z=3.6 m (guide=1.0)
        guide = np.zeros((3, H, W), dtype=np.float32)
        guide[:, :, W // 2 :] = 1.0

        z_true = np.full((H, W), 1.2, dtype=np.float32)
        z_true[:, W // 2 :] = 3.6

        # Carve a 10x10 void hole in the foreground right up against the sharp edge (x = W//2 - 10 .. W//2 - 1)
        valid = np.ones((H, W), dtype=np.float32)
        y0, y1 = 27, 37
        x0, x1 = W // 2 - 10, W // 2
        valid[y0:y1, x0:x1] = 0.0

        z_meas = np.where(valid > 0.5, z_true, 0.0).astype(np.float32)
        # Initialize depth with corrupted zero hole
        d_init = z_meas.copy()

        d_sor = ops.anisotropic_depth_diffuse(
            d_init, guide, z_meas=z_meas, valid_mask=valid,
            iters=16, omega=1.65, sigma=0.08, lambda_data=4.0,
        )
        d_gs = ops.anisotropic_depth_diffuse(
            d_init, guide, z_meas=z_meas, valid_mask=valid,
            iters=16, omega=1.0, sigma=0.08, lambda_data=4.0,
        )

        hole = valid < 0.5
        err_init = float(np.mean(np.abs(d_init[hole] - z_true[hole])))
        err_gs = float(np.mean(np.abs(d_gs[hole] - z_true[hole])))
        err_sor = float(np.mean(np.abs(d_sor[hole] - z_true[hole])))

        # 16-iter RB-SOR with omega=1.65 must dramatically converge AND outperform omega=1.0 Gauss-Seidel!
        assert err_sor < 0.02 * err_init, f"RB-SOR failed to fill void: err_sor={err_sor:.4f}, err_init={err_init:.4f}"
        assert err_sor < 0.25 * err_gs, f"omega=1.65 ({err_sor:.5f}) did not beat omega=1.0 ({err_gs:.5f})"

        # Zero cross-edge bleed from background (3.6 m) into foreground void (1.2 m)
        edge_col_max = float(np.max(d_sor[y0:y1, W // 2 - 1]))
        assert edge_col_max < 1.25, f"Cross-edge bleed detected at foreground edge: max={edge_col_max:.4f} m"
        # Background side remains locked at ~3.6 m
        bg_min = float(np.min(d_sor[:, W // 2 :]))
        assert bg_min > 3.55, f"Foreground bled into background: min={bg_min:.4f} m"
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 4. Strict Quantization-Envelope Lock Invariant
# ---------------------------------------------------------------------------

def test_quantization_envelope_strict_lock_invariant() -> None:
    """Verify 100% of valid pixels obey |d - z_meas| <= env_abs + env_quad * z_meas^2 while voids diffuse freely."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    rng = np.random.default_rng(202646)
    try:
        H, W = 64, 80
        yy, xx = np.indices((H, W), dtype=np.float32)
        z_meas = (1.0 + 2.5 * (xx / float(W)) + 0.8 * np.sin(yy * 0.08)).astype(np.float32)
        guide = np.ones((3, H, W), dtype=np.float32) * 0.5  # uniform guide -> maximal diffusion pull!

        valid = np.ones((H, W), dtype=np.float32)
        valid[24:40, 32:48] = 0.0  # 16x16 central void
        # Adversarial strongly warped initial depth (+0.75 m offset + high-freq noise)
        d_init = (z_meas + 0.75 + rng.normal(0.0, 0.3, size=(H, W))).astype(np.float32)
        d_init[valid < 0.5] = 0.2

        env_abs = 0.014
        env_quad = 0.00385
        d_out = ops.anisotropic_depth_diffuse(
            d_init, guide, z_meas=z_meas, valid_mask=valid,
            iters=16, omega=1.65, sigma=0.2, lambda_data=0.05,
            env_abs=env_abs, env_quad=env_quad,
        )

        # Strict quantization-envelope lock on 100% of valid pixels
        v_idx = valid >= 0.5
        allowed = env_abs + env_quad * (z_meas[v_idx] ** 2)
        actual_dev = np.abs(d_out[v_idx] - z_meas[v_idx])
        max_violation = float(np.max(actual_dev - allowed))
        assert max_violation <= 1e-6, f"Quantization envelope violated by {max_violation:.3e} m!"

        # Voids must NOT be clamped to z_meas and must smoothly diffuse well above initial 0.2 m
        void_mean = float(np.mean(d_out[~v_idx]))
        assert void_mean > 1.8, f"Void region failed to diffuse smoothly: mean={void_mean:.3f} m"
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 5. Outward Pinhole Surface Normals (`chrono_ml_depth_normals_f32`)
# ---------------------------------------------------------------------------

def test_depth_normals_sign_unit_norm_and_fp64_parity() -> None:
    """Verify exact outward pinhole sign `(+gx*fx/z, -gy*fy/z, -1)`, unit norm, fallbacks, and FP64 parity."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    rng = np.random.default_rng(202647)
    try:
        H, W = 64, 80
        fx, fy = 525.0, 520.0
        yy, xx = np.indices((H, W), dtype=np.float32)

        # (a) Flat fronto-parallel plane -> exact (0, 0, -1)
        d_flat = np.full((H, W), 2.5, dtype=np.float32)
        n_flat = ops.depth_normals(d_flat, fx=fx, fy=fy, z_min=0.05)
        assert n_flat.shape == (3, H, W)
        assert float(np.max(np.abs(n_flat[0]))) < 1e-6
        assert float(np.max(np.abs(n_flat[1]))) < 1e-6
        assert float(np.max(np.abs(n_flat[2] + 1.0))) < 1e-6

        # (b) X-sloped plane: z increases with +x (gx > 0) -> nx > 0, ny == 0, nz < 0
        gx_slope = 0.008
        d_xslope = (2.0 + gx_slope * xx).astype(np.float32)
        n_x = ops.depth_normals(d_xslope, fx=fx, fy=fy, z_min=0.05)
        ref_x = ref_depth_normals(d_xslope, fx=fx, fy=fy, z_min=0.05)
        assert float(np.max(np.abs(n_x - ref_x))) < 1e-5
        assert float(np.min(n_x[0])) > 0.0, "Positive gx must yield positive nx!"
        assert float(np.max(np.abs(n_x[1]))) < 1e-6
        assert float(np.max(n_x[2])) < 0.0

        # (c) Floor-like Y-sloped plane: z decreases downward (gy < 0) -> ny > 0 (+Y up!), nz < 0
        gy_slope = -0.010
        d_floor = (3.0 + gy_slope * yy).astype(np.float32)
        n_y = ops.depth_normals(d_floor, fx=fx, fy=fy, z_min=0.05)
        ref_y = ref_depth_normals(d_floor, fx=fx, fy=fy, z_min=0.05)
        assert float(np.max(np.abs(n_y - ref_y))) < 1e-5
        assert float(np.max(np.abs(n_y[0]))) < 1e-6
        assert float(np.min(n_y[1])) > 0.0, "Negative gy (floor closer at bottom) must yield positive ny (+Y up)!"
        assert float(np.max(n_y[2])) < 0.0

        # (d) Curved surface with voids, NaN, Inf, <= z_min, and batched [B, H, W]
        d_curv = (2.2 + 0.4 * np.sin(xx * 0.12) * np.cos(yy * 0.15) + rng.normal(0.0, 0.01, (H, W))).astype(np.float32)
        d_curv[10:15, 20:28] = 0.0
        d_curv[30, 40] = -0.5
        d_curv[31, 41] = np.nan
        d_curv[32, 42] = np.inf
        d_curv[0, 0] = 0.01  # <= z_min=0.05
        d_batch = np.stack([d_curv, d_xslope], axis=0)

        got = ops.depth_normals(d_batch, fx=fx, fy=fy, z_min=0.05)
        ref = ref_depth_normals(d_batch, fx=fx, fy=fy, z_min=0.05)
        assert got.shape == (2, 3, H, W)
        assert np.all(np.isfinite(got))
        max_diff = float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64))))
        assert max_diff < 1e-5, f"depth_normals FP64 diff={max_diff:.3e}"

        # Exact unit norm everywhere (valid + boundary + fallback!)
        norms = np.sqrt(np.sum(got.astype(np.float64) ** 2, axis=1))
        assert float(np.max(np.abs(norms - 1.0))) < 1e-5

        # Exact (0, 0, -1) fallback on all invalid / <= z_min pixels
        invalid = (~np.isfinite(d_batch)) | (d_batch <= 0.05)
        assert float(np.max(np.abs(got[:, 0][invalid]))) == 0.0
        assert float(np.max(np.abs(got[:, 1][invalid]))) == 0.0
        assert float(np.max(np.abs(got[:, 2][invalid] + 1.0))) == 0.0

        # Degenerate tiny shapes (1x1, 1x7, 7x1)
        for tiny_shape in ((1, 1), (1, 7), (7, 1)):
            dt = rng.uniform(0.5, 3.0, size=tiny_shape).astype(np.float32)
            gn = ops.depth_normals(dt, fx=fx, fy=fy, z_min=0.05)
            rn = ref_depth_normals(dt, fx=fx, fy=fy, z_min=0.05)
            assert float(np.max(np.abs(gn - rn))) < 1e-6
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 6. Zero Eager PyTorch Import Hygiene
# ---------------------------------------------------------------------------

def test_zero_eager_torch_import() -> None:
    """Confirm importing `chrono_engine.ml_ops` and running CPU refs never imports `torch`."""
    code = (
        "import sys, numpy as np\n"
        "from chrono_engine.ml_ops import (\n"
        "    ref_aniso_depth_cond, ref_aniso_depth_rbsor_step,\n"
        "    ref_anisotropic_depth_diffuse, ref_depth_normals,\n"
        ")\n"
        "d = np.ones((8, 8), dtype=np.float32)\n"
        "g = np.zeros((3, 8, 8), dtype=np.float32)\n"
        "_ = ref_anisotropic_depth_diffuse(d, g, iters=2)\n"
        "_ = ref_depth_normals(d, fx=500.0)\n"
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"


def test_rbsor_nan_inf_in_depth_in_heals_without_poisoning() -> None:
    """Regression (#455 2A): NaN/+Inf/-Inf in depth_in must never poison neighbors and must heal cleanly."""
    ops = _try_open_ml_ops(arena_mb=32.0)
    try:
        H, W = 16, 16
        guide = np.zeros((3, H, W), dtype=np.float32)
        depth_in = np.full((H, W), 2.0, dtype=np.float32)
        depth_in[8, 8] = np.nan
        depth_in[4, 4] = np.inf
        depth_in[4, 5] = -np.inf  # adjacent opposite-parity Inf pair!
        valid_mask = np.ones((H, W), dtype=np.float32)
        valid_mask[8, 8] = 0.0
        valid_mask[4, 4] = 0.0
        valid_mask[4, 5] = 0.0
        z_meas = np.where(valid_mask > 0.5, 2.0, 0.0).astype(np.float32)

        got = ops.anisotropic_depth_diffuse(
            depth_in, guide, z_meas=z_meas, valid_mask=valid_mask,
            iters=4, omega=1.65, sigma=0.1, lambda_data=0.25,
        )
        ref = ref_anisotropic_depth_diffuse(
            depth_in, guide, z_meas=z_meas, valid_mask=valid_mask,
            iters=4, omega=1.65, sigma=0.1, lambda_data=0.25,
        )
        assert np.all(np.isfinite(got)), f"Non-finite pixels leaked: {int(np.sum(~np.isfinite(got)))}/{got.size}"
        assert float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64)))) < 1e-5
        assert float(np.max(np.abs(got - 2.0))) < 1e-5

        # Completely isolated 1x1 NaN (den == 0) must heal cleanly to 0.0f
        d_iso = np.array([[np.nan]], dtype=np.float32)
        g_iso = np.zeros((3, 1, 1), dtype=np.float32)
        got_iso = ops.anisotropic_depth_diffuse(d_iso, g_iso, iters=1)
        ref_iso = ref_anisotropic_depth_diffuse(d_iso, g_iso, iters=1)
        assert np.all(np.isfinite(got_iso))
        assert float(got_iso[0, 0]) == 0.0 and float(ref_iso[0, 0]) == 0.0

        # Single out-of-place parity=0 step must also match FP64 ref on active pixels and keep all active finite
        cond = ref_aniso_depth_cond(guide, sigma=0.1)
        s0_got = ops.aniso_depth_rbsor_step(depth_in, cond, z_meas, valid_mask, parity=0, in_place=False)
        s0_ref = ref_aniso_depth_rbsor_step(depth_in, cond, z_meas, valid_mask, parity=0)
        yy, xx = np.indices((H, W))
        act0 = ((yy + xx) & 1) == 0
        assert np.all(np.isfinite(s0_got[act0]))
        assert float(np.max(np.abs(s0_got[act0].astype(np.float64) - s0_ref[act0].astype(np.float64)))) < 1e-5
    finally:
        ops.close()
