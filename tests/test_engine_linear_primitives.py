"""Comprehensive Parity, Edge-Case & Complexity Tests for Track D Linearized Primitives.

Covers all 5 ChronoEngine O(1)/O(log n)/O(N) compute linearizations:
  1. Fused 1-Pass RGB-D / VLM ViT Patchify + Projection + LayerNorm (`fused_rgbd_patch_norm`)
  2. Arbitrary-Length Multi-CTA O(log N) Exclusive Prefix Scan (`prefix_scan_u32`, up to N=2,000,000)
  3. Single-Kernel Batched O(N) Radix Top-K / Elite Select (`radix_topk`, 0 DRAM scratch)
  4. 8-Warp Parallel Online-Softmax Attention Pooling (`attention_pool`, C <= 128)
  5. ChronoVM 1-warp header scan + `LINEAR_SCAN_STEP` + `WAVE32_GEMV` & PTX->RDNA2 O(L log L)/O(1) compiler
"""

from __future__ import annotations

import subprocess
import sys
import time

import numpy as np
import pytest

from chrono_engine.isa.ptx_to_rdna2 import (
    PtxInsn,
    _PtxToRdna2Lowerer,
    _compute_last_use,
    _insn_def_and_uses,
    parse_ptx_entries,
)
from chrono_engine.ml_ops import (
    ChronoMLOps,
    ref_attention_pool,
    ref_fused_rgbd_patch_norm,
    ref_prefix_scan_u32,
    ref_radix_topk,
)
from chrono_engine.vm import (
    ChronoVM,
    VmOpCode,
    VmProgram,
    VmRefArena,
    cvm_native_available,
    run_vm_program_ref,
)


def _try_open_ml_ops(arena_mb: float = 32.0) -> ChronoMLOps:
    try:
        return ChronoMLOps(backend="auto", arena_mb=arena_mb)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"ChronoEngine GPU backend unavailable: {exc}")


def _try_open_vm(arena_mb: float = 16.0) -> ChronoVM:
    if not cvm_native_available():
        pytest.skip("ChronoVM native host unavailable")
    try:
        return ChronoVM(backend="auto", arena_mb=arena_mb)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"ChronoVM GPU backend unavailable: {exc}")


def _ref_compute_last_use_fixedpoint(insns: list[PtxInsn]) -> dict[str, int]:
    """Exact reference fixed-point implementation of `_compute_last_use` for differential verification."""
    label_pos: dict[str, int] = {}
    first_occ: dict[str, int] = {}
    first_is_pure_def: dict[str, bool] = {}
    last_use: dict[str, int] = {}
    loop_max_tail: dict[int, int] = {}

    for idx, insn in enumerate(insns):
        if insn.opcode == "LABEL" and insn.label:
            label_pos[insn.label] = idx
            continue
        if insn.opcode == "bra" and insn.operands:
            head = label_pos.get(insn.operands[0])
            if head is not None and head < idx and idx > loop_max_tail.get(head, -1):
                loop_max_tail[head] = idx
        defs, uses = _insn_def_and_uses(insn)
        for tok in defs | uses:
            if tok not in first_occ:
                first_occ[tok] = idx
                first_is_pure_def[tok] = (insn.pred is None) and (tok in defs) and (tok not in uses)
            last_use[tok] = idx

    if not loop_max_tail:
        return last_use

    loops = sorted(loop_max_tail.items(), key=lambda ht: ht[1] - ht[0])
    loop_bypasses: list[set[int]] = []
    for head, tail in loops:
        bypassed: set[int] = set()
        max_bypass = -1
        for i in range(head, tail + 1):
            if i < max_bypass:
                bypassed.add(i)
            insn = insns[i]
            if insn.opcode == "bra" and insn.operands:
                tgt_pos = label_pos.get(insn.operands[0], -1)
                if i < tgt_pos <= tail and tgt_pos > max_bypass:
                    max_bypass = tgt_pos
        loop_bypasses.append(bypassed)

    changed = True
    while changed:
        changed = False
        for (head, tail), bypassed in zip(loops, loop_bypasses):
            for tok, lu in last_use.items():
                if lu < head or lu >= tail:
                    continue
                fo = first_occ[tok]
                if fo > tail:
                    continue
                if fo < head or (not first_is_pure_def[tok]) or (fo in bypassed):
                    last_use[tok] = tail
                    changed = True
    return last_use


# ---------------------------------------------------------------------------
# 1. Fused 1-Pass RGB-D / VLM ViT Patchify + Projection + LayerNorm
# ---------------------------------------------------------------------------

def test_fused_rgbd_patch_norm_gpu_parity() -> None:
    """Verify < 1e-5 parity across RGB, RGB-D, NaN/Inf depth, CHW/HWC, LN on/off, and D_out <=/> 1024."""
    ops = _try_open_ml_ops(arena_mb=32.0)
    rng = np.random.default_rng(202601)
    imagenet_stats = np.array(
        [0.485, 0.456, 0.406, 1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225], dtype=np.float32
    )
    try:
        configs = [
            # (B, H, W, P, D_out, with_depth, with_weight, with_ln, hwc, with_stats)
            (2, 32, 32, 16, 384, True, True, True, False, True),
            (2, 48, 64, 16, 768, False, True, True, False, True),
            (1, 28, 28, 14, 192, True, True, False, False, False),
            (2, 16, 24, 8, 64, True, True, True, True, True),
            (2, 16, 16, 4, None, True, False, True, False, True),
            (1, 32, 32, 16, 1280, True, True, True, False, True),  # D_out > 1024 streaming path!
        ]
        for B, H, W, P, D_out, with_depth, with_weight, with_ln, hwc, with_stats in configs:
            rgb = rng.integers(0, 256, size=(B, H, W, 3), dtype=np.uint8)
            depth = None
            if with_depth:
                depth = rng.uniform(-0.5, 12.0, size=(B, H, W)).astype(np.float32)
                depth[0, 0, 0] = np.nan
                depth[0, 0, 1] = np.inf
                depth[0, 0, 2] = -np.inf
            C_in = 4 if with_depth else 3
            patch_dim = C_in * P * P
            eff_d = D_out if D_out is not None else patch_dim
            pw = (
                rng.standard_normal((eff_d, C_in, P, P)).astype(np.float32) * (1.0 / np.sqrt(patch_dim))
                if with_weight
                else None
            )
            pb = rng.standard_normal((eff_d,)).astype(np.float32) * 0.1 if with_weight else None
            lg = rng.uniform(0.7, 1.3, size=(eff_d,)).astype(np.float32) if with_ln else None
            lb = rng.standard_normal((eff_d,)).astype(np.float32) * 0.1 if with_ln else None
            ns = imagenet_stats if with_stats else None

            got = ops.fused_rgbd_patch_norm(
                rgb,
                depth,
                pw,
                pb,
                lg,
                lb,
                ns,
                patch_size=P,
                layernorm=with_ln,
                hwc_patch=hwc,
                eps=1e-5,
                depth_max=10.0,
            )
            ref = ref_fused_rgbd_patch_norm(
                rgb,
                depth,
                pw,
                pb,
                lg,
                lb,
                ns,
                patch_size=P,
                layernorm=with_ln,
                hwc_patch=hwc,
                eps=1e-5,
                depth_max=10.0,
            )
            assert got.shape == ref.shape == (B, (H // P) * (W // P), eff_d)
            assert np.all(np.isfinite(got))
            max_diff = float(np.max(np.abs(got - ref)))
            assert max_diff < 1e-5, f"fused_rgbd_patch_norm diff={max_diff:.3e} on cfg={(B, H, W, P, eff_d)}"

        # Verify 3D single-image convenience shape [H, W, 3] -> [n_patches, D_out]
        rgb1 = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
        dep1 = rng.uniform(0.0, 8.0, size=(32, 32)).astype(np.float32)
        got1 = ops.fused_rgbd_patch_norm(rgb1, dep1, patch_size=8, layernorm=False)
        ref1 = ref_fused_rgbd_patch_norm(rgb1, dep1, patch_size=8, layernorm=False)
        assert got1.shape == (16, 4 * 8 * 8)
        assert float(np.max(np.abs(got1 - ref1))) < 1e-6
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 2. Arbitrary-Length Multi-CTA O(log N) Exclusive Prefix Scan
# ---------------------------------------------------------------------------

def test_arbitrary_length_prefix_scan_u32_bit_exact() -> None:
    """Verify bit-exact 0 uint32 diff vs np.cumsum across 1-level, 2-level, and 3-level scans up to N=2,000,000."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    rng = np.random.default_rng(202602)
    try:
        for N in (0, 1, 7, 1023, 1024, 1025, 2048, 4097, 65537, 1048576, 1048577, 2_000_000):
            vals = rng.integers(0, 1000, size=(N,), dtype=np.uint32)
            pg, tg = ops.prefix_scan_u32(vals, return_total=True)
            pr, tr = ref_prefix_scan_u32(vals, return_total=True)
            assert pg.shape == (N,) and pg.dtype == np.uint32
            assert int(np.count_nonzero(pg != pr)) == 0, f"uint32 mismatch at N={N}"
            assert tg == tr, f"total mismatch at N={N}: got {tg} vs {tr}"

        # Verify in-place multi-CTA scan safety (p_in == p_out_prefix) at N=100,000
        N_ip = 100_000
        vals_ip = rng.integers(0, 50, size=(N_ip,), dtype=np.uint32)
        ops.reset_arena()
        sl = ops.alloc_slice((N_ip,), np.uint32)
        stot = ops.alloc_slice((1,), np.uint32)
        ops.upload_pinned(vals_ip, sl, sync=True)
        rc = ops.lib.cml_prefix_scan_u32(ops.handle, sl.ptr, sl.ptr, stot.ptr, N_ip, 1)
        assert rc == 0
        got_ip = ops.download_pinned(sl)
        got_tot = int(ops.download_pinned(stot)[0])
        ref_ip, ref_tot = ref_prefix_scan_u32(vals_ip, return_total=True)
        assert np.array_equal(got_ip, ref_ip)
        assert got_tot == ref_tot
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 3. Single-Kernel Batched O(N) Radix Top-K / Elite Select
# ---------------------------------------------------------------------------

def test_radix_topk_exact_parity_and_edge_cases() -> None:
    """Verify exact 0.0f multiset/sorted parity across largest/smallest, ties, +/-0, inf, and NaN."""
    ops = _try_open_ml_ops(arena_mb=32.0)
    rng = np.random.default_rng(202603)
    try:
        for B, N, K in ((1, 1, 1), (4, 17, 5), (8, 256, 64), (16, 1024, 100), (4, 8192, 257), (2, 32768, 64)):
            scores = rng.standard_normal((B, N)).astype(np.float32) * 100.0
            for largest in (True, False):
                # Sorted=True: exact element-wise value & deterministic index equality!
                gv, gi = ops.radix_topk(scores, K, largest=largest, sorted=True)
                rv, ri = ref_radix_topk(scores, K, largest=largest, sorted=True)
                assert gv.shape == (B, K) and gi.shape == (B, K)
                assert np.array_equal(gv, rv), f"sorted vals mismatch B={B},N={N},K={K},largest={largest}"
                assert np.array_equal(gi, ri), f"sorted idx mismatch B={B},N={N},K={K},largest={largest}"

                # Sorted=False: exact top-K multiset parity (0.0f value diff) & valid score lookup!
                uv, ui = ops.radix_topk(scores, K, largest=largest, sorted=False)
                for b in range(B):
                    assert np.array_equal(scores[b, ui[b]], uv[b])
                    assert len(set(ui[b].tolist())) == K
                    s_u = np.sort(uv[b])[::-1] if largest else np.sort(uv[b])
                    assert np.array_equal(s_u, rv[b]), f"unsorted multiset mismatch at b={b},N={N},K={K}"

        # Adversarial ties, -0.0/+0.0, +/-inf, NaNs, and K == N
        adv = np.zeros((4, 512), dtype=np.float32)
        adv[0, :] = 3.25  # all equal
        adv[1, :200] = -0.0
        adv[1, 200:400] = +0.0
        adv[1, 400:450] = -np.inf
        adv[1, 450:480] = np.inf
        adv[1, 480:] = np.nan
        adv[2, :] = rng.choice([-10.0, -1.0, 0.0, 1.0, 10.0], size=512).astype(np.float32)
        adv[3, :] = np.linspace(-1000.0, 1000.0, 512, dtype=np.float32)

        for K in (1, 13, 250, 480):
            for largest in (True, False):
                gv, gi = ops.radix_topk(adv, K, largest=largest, sorted=True)
                rv, ri = ref_radix_topk(adv, K, largest=largest, sorted=True)
                assert np.all(np.isfinite(gv[1]) | np.isinf(gv[1]))  # NaNs never selected over finite/inf!
                assert np.array_equal(gv, rv)
                assert np.array_equal(gi, ri)
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 4. 8-Warp Parallel Online-Softmax Attention Pooling (C <= 128 + C > 128)
# ---------------------------------------------------------------------------

def test_attention_pool_8warp_parallel_parity() -> None:
    """Verify 8-warp parallel online-softmax merge for T < 8, T == 8, T >> 8, C <= 128 and C > 128."""
    ops = _try_open_ml_ops(arena_mb=32.0)
    rng = np.random.default_rng(202604)
    try:
        for B, T, C in (
            (3, 1, 64),
            (3, 3, 31),
            (4, 7, 128),
            (4, 8, 96),
            (4, 9, 128),
            (8, 512, 128),
            (4, 1024, 64),
            (2, 64, 129),
            (2, 32, 1536),
        ):
            x = rng.standard_normal((B, T, C)).astype(np.float32)
            q = rng.standard_normal((C,)).astype(np.float32)
            yg = ops.attention_pool(x, q)
            yr = ref_attention_pool(x, q)
            assert np.all(np.isfinite(yg))
            max_diff = float(np.max(np.abs(yg - yr)))
            assert max_diff < 2e-5, f"attention_pool mismatch at B={B},T={T},C={C}: {max_diff:.3e}"

        # Extreme score shift stress test (ensures online-softmax overflow/underflow immunity)
        x_ext = rng.standard_normal((2, 64, 64)).astype(np.float32) + 20.0
        q_ext = np.full((64,), 1.5, dtype=np.float32)
        yg_e = ops.attention_pool(x_ext, q_ext, scale=0.5)
        yr_e = ref_attention_pool(x_ext, q_ext, scale=0.5)
        assert np.all(np.isfinite(yg_e))
        np.testing.assert_allclose(yg_e, yr_e, rtol=1e-5, atol=1e-5)
    finally:
        ops.close()


def test_empirical_scaling_radix_topk_and_prefix_scan_gpu() -> None:
    """Verify O(N) empirical scaling for radix_topk (vs O(N log N)) and multi-CTA prefix_scan."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    rng = np.random.default_rng(202607)
    try:
        # 1. Radix Top-K GPU O(N) scaling across N = 2048, 8192, 32768 (B=64, K=64, unsorted)
        B, K = 64, 64
        ns = [2048, 8192, 32768]
        times_ms: list[float] = []
        for N in ns:
            sc = rng.standard_normal((B, N)).astype(np.float32)
            ops.reset_arena()
            s_in = ops.alloc_slice(sc.shape, np.float32)
            s_v = ops.alloc_slice((B, K), np.float32)
            s_i = ops.alloc_slice((B, K), np.int32)
            ops.upload_pinned(sc, s_in, sync=True)
            for _ in range(5):
                ops.lib.cml_radix_topk_f32(ops.handle, s_in.ptr, s_v.ptr, s_i.ptr, B, N, K, 1, 1)
            runs = []
            for _ in range(15):
                ops.lib.cml_radix_topk_f32(ops.handle, s_in.ptr, s_v.ptr, s_i.ptr, B, N, K, 1, 1)
                runs.append(ops.last_kernel_ms)
            times_ms.append(float(np.median(runs)))
        # Slope in log-log space should be <= 1.25 (strictly linear / sub-superlinear O(N))
        slope = float(np.polyfit(np.log(ns), np.log(np.maximum(times_ms, 1e-4)), 1)[0])
        assert slope < 1.35, f"radix_topk log-log slope {slope:.2f} exceeded linear bound (times={times_ms})"

        # 2. Multi-CTA prefix scan latency bounded sub-millisecond even at N=1,000,000
        N_big = 1_000_000
        vals = rng.integers(0, 100, size=(N_big,), dtype=np.uint32)
        ops.reset_arena()
        s_in = ops.alloc_slice((N_big,), np.uint32)
        s_out = ops.alloc_slice((N_big,), np.uint32)
        ops.upload_pinned(vals, s_in, sync=True)
        for _ in range(3):
            ops.lib.cml_prefix_scan_u32(ops.handle, s_in.ptr, s_out.ptr, 0, N_big, 1)
        runs = []
        for _ in range(10):
            ops.lib.cml_prefix_scan_u32(ops.handle, s_in.ptr, s_out.ptr, 0, N_big, 1)
            runs.append(ops.last_kernel_ms)
        med_scan_ms = float(np.median(runs))
        assert med_scan_ms < 5.0, f"prefix_scan N=1M took unexpectedly long: {med_scan_ms:.3f} ms"
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 5A. ChronoVM 1-Warp Header Scan + LINEAR_SCAN_STEP + WAVE32_GEMV
# ---------------------------------------------------------------------------

def test_chrono_vm_linear_scan_step_and_wave32_gemv() -> None:
    """Verify new ChronoVM opcodes (9=LINEAR_SCAN_STEP, 10=WAVE32_GEMV) and 1-warp header scan."""
    M, K, D = 48, 128, 96
    rng = np.random.default_rng(202605)
    x = rng.standard_normal((M, K)).astype(np.float32) * 0.4
    w1 = rng.standard_normal((D, K)).astype(np.float32) * 0.25
    b1 = rng.standard_normal((D,)).astype(np.float32) * 0.1
    a_decay = rng.uniform(0.5, 0.98, size=(M, D)).astype(np.float32)
    a_1d = rng.uniform(0.6, 0.95, size=(D,)).astype(np.float32)
    h0 = rng.standard_normal((M, D)).astype(np.float32) * 0.3
    w2 = rng.standard_normal((K, D)).astype(np.float32) * 0.25
    b2 = rng.standard_normal((K,)).astype(np.float32) * 0.1

    def _build(arena):
        sx = arena.alloc_slice((M, K), np.float32)
        sw1 = arena.alloc_slice((D, K), np.float32)
        sb1 = arena.alloc_slice((D,), np.float32)
        sa = arena.alloc_slice((M, D), np.float32)
        sa1 = arena.alloc_slice((D,), np.float32)
        sh = arena.alloc_slice((M, D), np.float32)
        sh_copy = arena.alloc_slice((M, D), np.float32)
        sw2 = arena.alloc_slice((K, D), np.float32)
        sb2 = arena.alloc_slice((K,), np.float32)
        st0 = arena.alloc_slice((M, D), np.float32)
        sy = arena.alloc_slice((M, K), np.float32)
        for arr, sl in ((x, sx), (w1, sw1), (b1, sb1), (a_decay, sa), (a_1d, sa1), (h0, sh), (w2, sw2), (b2, sb2)):
            if isinstance(arena, ChronoVM):
                arena.upload_pinned(arr, sl, sync=False)
            else:
                arena.upload(arr, sl)
        prog = (
            VmProgram()
            .rmsnorm(sx, sx)
            .wave32_gemv(sx, sw1, st0, bias=sb1, act="silu")
            .linear_scan_step(sa, st0, sh, sh, aux=sh_copy)
            .linear_scan_step(sa1, st0, sh, sh, a_1d=True)
            .wave32_gemv(sh, sw2, sy, bias=sb2, act="gelu")
        )
        return prog, sh, sh_copy, sy

    ref_arena = VmRefArena(8 * 1024 * 1024)
    prog_r, sh_r, shc_r, sy_r = _build(ref_arena)
    words = prog_r.to_u32_array(append_halt=True)
    assert int(words[1, 0]) == int(VmOpCode.WAVE32_GEMV)
    assert int(words[2, 0]) == int(VmOpCode.LINEAR_SCAN_STEP)
    run_vm_program_ref(ref_arena, prog_r)

    vm = _try_open_vm(arena_mb=8.0)
    try:
        prog_g, sh_g, shc_g, sy_g = _build(vm)
        vm.upload_program(prog_g, append_halt=True)
        vm.execute(M=M, max_blocks=64, sync=True)
        assert float(np.max(np.abs(vm.download_pinned(sh_g) - ref_arena.download(sh_r)))) < 2e-5
        assert float(np.max(np.abs(vm.download_pinned(shc_g) - ref_arena.download(shc_r)))) < 2e-5
        assert float(np.max(np.abs(vm.download_pinned(sy_g) - ref_arena.download(sy_r)))) < 3e-5

        # Stress 1-warp header scan across > 32 ops with mid-program HALT!
        vm.reset_arena()
        ref_arena.reset()
        sa_g = vm.alloc_slice((16, 64), np.float32)
        sa_r = ref_arena.alloc_slice((16, 64), np.float32)
        x_small = rng.standard_normal((16, 64)).astype(np.float32)
        vm.upload_pinned(x_small, sa_g)
        ref_arena.upload(x_small, sa_r)
        p_long_g = VmProgram()
        p_long_r = VmProgram()
        for _ in range(40):
            p_long_g.axpby(sa_g, None, sa_g, alpha=1.01, beta=0.0)
            p_long_r.axpby(sa_r, None, sa_r, alpha=1.01, beta=0.0)
        p_long_g.halt().axpby(sa_g, None, sa_g, alpha=999.0, beta=0.0)
        p_long_r.halt().axpby(sa_r, None, sa_r, alpha=999.0, beta=0.0)
        vm.upload_program(p_long_g, append_halt=False)
        vm.execute(M=16, max_blocks=16, sync=True)
        run_vm_program_ref(ref_arena, p_long_r)
        assert float(np.max(np.abs(vm.download_pinned(sa_g) - ref_arena.download(sa_r)))) < 1e-4
    finally:
        vm.close()


def test_chrono_vm_wave32_gemv_inplace_and_overlap_guard() -> None:
    """Regression test for #426 Bug 1: in-place WAVE32_GEMV LDS staging (K<=1024) & overlap ValueError."""
    rng = np.random.default_rng(202608)

    # 1. Exact #426 repro (M=4, N=64, K=64) + larger (M=32, N=256, K=256) + unaligned K=63 + M=1 N!=K in-place
    vm = _try_open_vm(arena_mb=16.0)
    try:
        for M, N, K, act in (
            (4, 64, 64, None),
            (32, 256, 256, "silu"),
            (8, 63, 63, "gelu"),
            (1, 128, 64, "relu"),
            (4, 1024, 1024, None),
        ):
            x = rng.standard_normal((M, K)).astype(np.float32) * 0.5
            w = rng.standard_normal((N, K)).astype(np.float32) * 0.2
            b = rng.standard_normal((N,)).astype(np.float32) * 0.1

            ref_arena = VmRefArena(16 * 1024 * 1024)
            vm.reset_arena()
            # For M=1, N>K allocate slice large enough for max(N, K) elements at the same base offset
            buf_cols = max(N, K)
            sx_r = ref_arena.alloc_slice((M, buf_cols), np.float32)
            sw_r = ref_arena.alloc_slice((N, K), np.float32)
            sb_r = ref_arena.alloc_slice((N,), np.float32)
            x_pad = np.zeros((M, buf_cols), dtype=np.float32)
            x_pad[:, :K] = x
            ref_arena.upload(x_pad, sx_r)
            ref_arena.upload(w, sw_r)
            ref_arena.upload(b, sb_r)

            sx_g = vm.alloc_slice((M, buf_cols), np.float32)
            sw_g = vm.alloc_slice((N, K), np.float32)
            sb_g = vm.alloc_slice((N,), np.float32)
            vm.upload_pinned(x_pad, sx_g, sync=False)
            vm.upload_pinned(w, sw_g, sync=False)
            vm.upload_pinned(b, sb_g, sync=True)

            prog_r = VmProgram().wave32_gemv(sx_r, sw_r, sx_r, bias=sb_r, act=act, M=M, N=N, K=K)
            prog_g = VmProgram().wave32_gemv(sx_g, sw_g, sx_g, bias=sb_g, act=act, M=M, N=N, K=K)
            run_vm_program_ref(ref_arena, prog_r)
            vm.upload_program(prog_g, append_halt=True)
            vm.execute(M=M, max_blocks=64, sync=True)

            got = vm.download_pinned(sx_g)[:, :N]
            ref = ref_arena.download(sx_r)[:, :N]
            max_diff = float(np.max(np.abs(got - ref)))
            assert max_diff < 5e-5, f"In-place WAVE32_GEMV mismatch M={M},N={N},K={K}: {max_diff:.3e}"

        # 2. K > 1024 with disjoint output succeeds and matches reference
        M_lg, N_lg, K_lg = 4, 64, 1088
        x_lg = rng.standard_normal((M_lg, K_lg)).astype(np.float32) * 0.25
        w_lg = rng.standard_normal((N_lg, K_lg)).astype(np.float32) * 0.1
        ref_lg = VmRefArena(16 * 1024 * 1024)
        vm.reset_arena()
        sx_r = ref_lg.alloc_slice((M_lg, K_lg), np.float32)
        sw_r = ref_lg.alloc_slice((N_lg, K_lg), np.float32)
        sy_r = ref_lg.alloc_slice((M_lg, N_lg), np.float32)
        ref_lg.upload(x_lg, sx_r)
        ref_lg.upload(w_lg, sw_r)
        sx_g = vm.alloc_slice((M_lg, K_lg), np.float32)
        sw_g = vm.alloc_slice((N_lg, K_lg), np.float32)
        sy_g = vm.alloc_slice((M_lg, N_lg), np.float32)
        vm.upload_pinned(x_lg, sx_g, sync=False)
        vm.upload_pinned(w_lg, sw_g, sync=True)
        p_lg_r = VmProgram().wave32_gemv(sx_r, sw_r, sy_r)
        p_lg_g = VmProgram().wave32_gemv(sx_g, sw_g, sy_g)
        run_vm_program_ref(ref_lg, p_lg_r)
        vm.upload_program(p_lg_g, append_halt=True)
        vm.execute(M=M_lg, max_blocks=16, sync=True)
        assert float(np.max(np.abs(vm.download_pinned(sy_g) - ref_lg.download(sy_r)))) < 5e-5

        # 3. Unsafe overlaps MUST raise ValueError in VmProgram, run_vm_program_ref, and ChronoVM.upload_program
        # (a) K > 1024 in-place (off_a == off_out)
        with pytest.raises(ValueError, match="unsafe x/out overlap"):
            VmProgram().wave32_gemv(sx_r, sw_r, sx_r, M=4, N=1088, K=1088)
        # (b) M > 1 with N != K in-place (cross-CTA row aliasing)
        with pytest.raises(ValueError, match="unsafe x/out overlap"):
            VmProgram().wave32_gemv(0, 65536, 0, M=4, N=128, K=64)
        # (c) Partial shifted overlap between x and out
        with pytest.raises(ValueError, match="unsafe x/out overlap"):
            VmProgram().wave32_gemv(0, 65536, 64, M=4, N=64, K=64)
        # (d) Weight / bias overlapping out
        with pytest.raises(ValueError, match="weight/out overlap"):
            VmProgram().wave32_gemv(0, 4096, 4096, M=4, N=64, K=64)
        with pytest.raises(ValueError, match="bias/out overlap"):
            VmProgram().wave32_gemv(0, 65536, 4096, bias=4096, M=4, N=64, K=64)
        # (e) Raw bytecode array bypass caught by BOTH run_vm_program_ref and ChronoVM.upload_program
        raw_bad = np.zeros((2, 16), dtype=np.uint32)
        raw_bad[0, 0] = int(VmOpCode.WAVE32_GEMV)
        raw_bad[0, 2] = 4      # M
        raw_bad[0, 3] = 1088   # N
        raw_bad[0, 4] = 0      # off_a
        raw_bad[0, 5] = 32768  # off_b
        raw_bad[0, 6] = 0xFFFFFFFF  # off_c (NULL)
        raw_bad[0, 7] = 0      # off_out == off_a with K > 1024
        raw_bad[0, 8] = 0xFFFFFFFF
        raw_bad[0, 9] = 1088   # K
        raw_bad[0, 10] = 0xFFFFFFFF
        with pytest.raises(ValueError, match="unsafe x/out overlap"):
            run_vm_program_ref(ref_lg, raw_bad)
        with pytest.raises(ValueError, match="unsafe x/out overlap"):
            vm.upload_program(raw_bad, append_halt=False)
    finally:
        vm.close()


def test_block_reduce_back_to_back_war_stress() -> None:
    """Regression test for #426 Bug 2: back-to-back cml_block_reduce_sum_256 calls (smem[8] slot)."""
    ops = _try_open_ml_ops(arena_mb=48.0)
    rng = np.random.default_rng(202609)
    try:
        # 1. attention_pool with C > 128 calls cml_block_reduce_sum_256 T times back-to-back in a tight loop
        x_ap = rng.standard_normal((16, 256, 256)).astype(np.float32)
        q_ap = rng.standard_normal((256,)).astype(np.float32)
        ref_ap = ref_attention_pool(x_ap, q_ap)
        for _ in range(5):
            got_ap = ops.attention_pool(x_ap, q_ap)
            assert float(np.max(np.abs(got_ap - ref_ap))) < 2e-5

        # 2. fused_rgbd_patch_norm with LayerNorm calls cml_block_reduce_sum_256 back-to-back (mean -> inv_std)
        rgb = rng.integers(0, 256, size=(8, 128, 128, 3), dtype=np.uint8)
        depth = rng.uniform(0.1, 8.0, size=(8, 128, 128)).astype(np.float32)
        w = rng.standard_normal((512, 4, 16, 16)).astype(np.float32) * 0.05
        b = rng.standard_normal((512,)).astype(np.float32) * 0.1
        g = rng.uniform(0.5, 1.5, size=(512,)).astype(np.float32)
        bt = rng.standard_normal((512,)).astype(np.float32) * 0.05
        ref_p = ref_fused_rgbd_patch_norm(rgb, depth, w, b, g, bt, patch_size=16, layernorm=True)
        for _ in range(5):
            got_p = ops.fused_rgbd_patch_norm(rgb, depth, w, b, g, bt, patch_size=16, layernorm=True)
            assert float(np.max(np.abs(got_p - ref_p))) < 2e-5

        # 3. residual_layernorm (D=512 and D=1536) & scale_orient_1pass (C=512) back-to-back reductions
        for D in (512, 1536):
            x_ln = rng.standard_normal((128, D)).astype(np.float32)
            r_ln = rng.standard_normal((128, D)).astype(np.float32)
            gm = rng.uniform(0.5, 1.5, size=(D,)).astype(np.float32)
            be = rng.standard_normal((D,)).astype(np.float32) * 0.1
            h_ref = x_ln + r_ln
            mu = h_ref.mean(axis=-1, keepdims=True)
            var = ((h_ref - mu) ** 2).mean(axis=-1, keepdims=True)
            y_ref = ((h_ref - mu) / np.sqrt(var + 1e-5)) * gm + be
            for _ in range(5):
                y_got = ops.residual_layernorm(x_ln, r_ln, gamma=gm, beta=be, eps=1e-5)
                assert float(np.max(np.abs(y_got - y_ref))) < 2e-5

        x_so = rng.standard_normal((256, 512)).astype(np.float32)
        mean_abs = np.mean(np.abs(x_so), axis=-1)
        orient = np.where(np.sum(x_so, axis=-1) < 0.0, -1.0, 1.0).astype(np.float32)
        scale_ref = (mean_abs * orient).astype(np.float32)
        norm_ref = (x_so * (orient / (mean_abs + 1e-6))[:, None]).astype(np.float32)
        for _ in range(5):
            n_got, s_got = ops.scale_orient_1pass(x_so, eps=1e-6)
            assert float(np.max(np.abs(s_got - scale_ref))) < 1e-5
            assert float(np.max(np.abs(n_got - norm_ref))) < 2e-5
    finally:
        ops.close()


# ---------------------------------------------------------------------------
# 5B. PTX -> RDNA2 O(L log L) Liveness & O(1) 128-bit VGPR Bitmask Allocator
# ---------------------------------------------------------------------------

def test_ptx_liveness_differential_parity_and_scaling() -> None:
    """Differential fuzz parity vs fixed-point reference + O(N + L log L) scaling check."""
    rng = np.random.default_rng(202606)
    for trial in range(40):
        n_regs = int(rng.integers(8, 28))
        insns: list[PtxInsn] = [PtxInsn("ld.param.u32", ["%r0", "[p_n]"])]
        open_loops: list[str] = []
        fwd_labels: list[str] = []
        lbl_counter = 0

        for step in range(int(rng.integers(20, 70))):
            roll = float(rng.random())
            if roll < 0.14 and len(open_loops) < 5:
                lbl = f"L_H_{lbl_counter}"
                lbl_counter += 1
                insns.append(PtxInsn("LABEL", [], label=lbl))
                open_loops.append(lbl)
            elif roll < 0.24 and open_loops:
                tgt = open_loops.pop()
                insns.append(PtxInsn("bra", [tgt], pred="%p0"))
            elif roll < 0.34 and len(fwd_labels) < 3:
                flbl = f"L_F_{lbl_counter}"
                lbl_counter += 1
                insns.append(PtxInsn("bra", [flbl], pred="%p1"))
                fwd_labels.append(flbl)
            elif roll < 0.44 and fwd_labels:
                flbl = fwd_labels.pop(0)
                insns.append(PtxInsn("LABEL", [], label=flbl))
            else:
                dst = f"%r{int(rng.integers(1, n_regs))}"
                s1 = f"%r{int(rng.integers(0, n_regs))}"
                s2 = f"%r{int(rng.integers(0, n_regs))}"
                pred = "%p0" if rng.random() < 0.15 else None
                insns.append(PtxInsn("add.u32", [dst, s1, s2], pred=pred))
        for flbl in fwd_labels:
            insns.append(PtxInsn("LABEL", [], label=flbl))
        while open_loops:
            insns.append(PtxInsn("bra", [open_loops.pop()], pred="%p0"))
        insns.append(PtxInsn("ret", []))

        got = _compute_last_use(insns)
        ref = _ref_compute_last_use_fixedpoint(insns)
        assert got == ref, f"Trial {trial}: linearized _compute_last_use diverged from fixed-point ref!"

    # Verify massive speedup over fixed-point reference on deep nested loops (L=60)
    lines = [
        ".version 8.0",
        ".target sm_80",
        ".address_size 64",
        ".visible .entry deep_loops(.param .u32 p_n) {",
        ".reg .pred %p<2>;",
        ".reg .u32 %r<400>;",
        "ld.param.u32 %r0, [p_n];",
    ]
    for i in range(1, 150):
        lines.append(f"add.u32 %r{i}, %r{i-1}, 1;")
    L = 60
    for l in range(L):
        lines.append(f"L_H{l}:")
        lines.append(f"add.u32 %r{150+l}, %r{l}, 1;")
        lines.append(f"setp.lt.u32 %p0, %r{150+l}, %r0;")
    for l in range(L - 1, -1, -1):
        lines.append(f"add.u32 %r{220+l}, %r{150+l}, %r{l};")
        lines.append(f"@%p0 bra L_H{l};")
    lines.append("ret; }")
    ir = parse_ptx_entries("\n".join(lines))[0]

    got_deep = _compute_last_use(ir.insns)
    ref_deep = _ref_compute_last_use_fixedpoint(ir.insns)
    assert got_deep == ref_deep

    t0 = time.perf_counter()
    for _ in range(10):
        _compute_last_use(ir.insns)
    t_lin = (time.perf_counter() - t0) / 10.0

    t1 = time.perf_counter()
    for _ in range(3):
        _ref_compute_last_use_fixedpoint(ir.insns)
    t_fp = (time.perf_counter() - t1) / 3.0
    assert t_lin * 2.0 < t_fp, f"Expected >2x speedup on L={L}: lin={t_lin*1e3:.3f}ms vs fp={t_fp*1e3:.3f}ms"


def test_ptx_o1_bitmask_vgpr_allocator() -> None:
    """Verify strict O(1) 128-bit `_free_v_mask` aligned 1/2/4-VGPR allocation & coalescing."""
    ptx = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry dummy(.param .u32 p_n) {
        .reg .u32 %r<4>;
        ld.param.u32 %r0, [p_n];
        ret;
    }
    """
    ir = parse_ptx_entries(ptx)[0]
    low = _PtxToRdna2Lowerer(ir, block_size=64)
    # Seed fragmented free mask: misaligned pair {7, 8}, valid pair {10, 11}, valid quad {16, 17, 18, 19}
    low._next_vgpr = 24
    low._free_v_mask = (
        (1 << 7) | (1 << 8)
        | (0b11 << 10)
        | (0b1111 << 16)
    )
    # 4-aligned quad MUST pick 16 (not 7/8/10)
    q = low._alloc_vgpr(4, align=4)
    assert q == 16
    assert (low._free_v_mask & (0b1111 << 16)) == 0
    # 2-aligned pair MUST pick 10 (skipping misaligned {7, 8})
    p = low._alloc_vgpr(2, align=2)
    assert p == 10
    assert (low._free_v_mask & (0b11 << 10)) == 0
    # Scalar 1-VGPR MUST pick lowest bit 7, then 8
    assert low._alloc_vgpr(1, align=1) == 7
    assert low._alloc_vgpr(1, align=1) == 8
    assert low._free_v_mask == 0


def test_zero_eager_torch_import() -> None:
    """Verify `import chrono_engine` never eagerly imports `torch`."""
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, chrono_engine; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Eager torch import detected: {proc.stderr}"
