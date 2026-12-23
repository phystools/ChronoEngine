"""Tests for Chrono Tier 2 Single-Launch Persistent GPU Mega-Kernel Bytecode Engine (`ChronoVM`).

License: MITNC-1.0 (Chrono — https://github.com/phystools/Chrono)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest

from chrono_engine.ml_ops import (
    ref_bias_act,
    ref_kron_fwht64,
    ref_residual_layernorm,
    ref_residual_rmsnorm,
    ref_scale_orient_1pass,
)
from chrono_engine.vm import (
    VM_NULL_OFFSET,
    VM_OP_WORDS,
    ChronoVM,
    VmOpCode,
    VmProgram,
    VmRefArena,
    VmSlice,
    cvm_native_available,
    f32_to_u32,
    run_vm_program_ref,
    u32_to_f32,
)


def _build_chained_8op_fixture(
    arena: Any,
    M: int,
    D: int,
    seed: int = 42,
) -> tuple[VmProgram, dict[str, VmSlice], dict[str, np.ndarray]]:
    """Allocate arena slices, generate deterministic FP32 data, and build the 8-op pipeline:

    RESIDUAL_ADD -> RMSNORM -> BIAS_ACT(GELU) -> FWHT64 -> LAYERNORM
      -> SCALE_ORIENT -> BIAS_ACT(SiLU) -> AXPBY
    """
    rng = np.random.default_rng(seed)
    data = {
        "x": rng.standard_normal((M, D)).astype(np.float32),
        "res": (rng.standard_normal((M, D)) * 0.5).astype(np.float32),
        "rms_w": (0.8 + 0.4 * rng.random(D)).astype(np.float32),
        "bias1": (rng.standard_normal(D) * 0.25).astype(np.float32),
        "ln_g": (0.9 + 0.2 * rng.random(D)).astype(np.float32),
        "ln_b": (rng.standard_normal(D) * 0.1).astype(np.float32),
        "bias2": (rng.standard_normal(D) * 0.2).astype(np.float32),
        "skip": (rng.standard_normal((M, D)) * 0.3).astype(np.float32),
    }

    slices = {
        "x": arena.alloc_slice((M, D), np.float32),
        "res": arena.alloc_slice((M, D), np.float32),
        "rms_w": arena.alloc_slice((D,), np.float32),
        "bias1": arena.alloc_slice((D,), np.float32),
        "ln_g": arena.alloc_slice((D,), np.float32),
        "ln_b": arena.alloc_slice((D,), np.float32),
        "bias2": arena.alloc_slice((D,), np.float32),
        "skip": arena.alloc_slice((M, D), np.float32),
        "t0": arena.alloc_slice((M, D), np.float32),
        "t1": arena.alloc_slice((M, D), np.float32),
        "t2": arena.alloc_slice((M, D), np.float32),
        "t3": arena.alloc_slice((M, D), np.float32),
        "t4": arena.alloc_slice((M, D), np.float32),
        "t5": arena.alloc_slice((M, D), np.float32),
        "t6": arena.alloc_slice((M, D), np.float32),
        "out": arena.alloc_slice((M, D), np.float32),
        "scales": arena.alloc_slice((M,), np.float32),
    }

    prog = (
        VmProgram()
        .residual_add(slices["x"], slices["res"], slices["t0"])
        .rmsnorm(slices["t0"], slices["t1"], weight=slices["rms_w"], eps=1e-6)
        .bias_act(slices["t1"], slices["t2"], bias=slices["bias1"], act="gelu")
        .fwht64(slices["t2"], slices["t3"], normalize=True)
        .layernorm(slices["t3"], slices["t4"], gamma=slices["ln_g"], beta=slices["ln_b"], eps=1e-5)
        .scale_orient(slices["t4"], slices["t5"], aux=slices["scales"], eps=1e-8)
        .bias_act(slices["t5"], slices["t6"], bias=slices["bias2"], act="silu")
        .axpby(slices["t6"], slices["skip"], slices["out"], alpha=0.75, beta=0.25)
    )
    return prog, slices, data


def _try_open_vm(arena_mb: float = 16.0) -> ChronoVM:
    if not cvm_native_available():
        pytest.skip("ChronoVM C-ABI (`cvm_create`) not yet compiled into chrono_engine_host")
    try:
        return ChronoVM(backend="auto", arena_mb=arena_mb)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"ChronoVM GPU backend unavailable: {exc}")


def test_vm_bytecode_encoding_and_ref_interpreter() -> None:
    """CPU-only verification of bytecode format, every opcode, and the 8-op chained pipeline."""
    # 1. Float bitcast & bytecode word-layout check
    assert u32_to_f32(f32_to_u32(1e-6)) == pytest.approx(1e-6, rel=1e-7)
    assert u32_to_f32(f32_to_u32(-0.375)) == pytest.approx(-0.375, abs=0.0)

    M, D = 16, 128
    arena = VmRefArena(4 * 1024 * 1024)
    prog, sl, data = _build_chained_8op_fixture(arena, M, D, seed=7)
    for name, arr in data.items():
        arena.upload(arr, sl[name])

    words = prog.to_u32_array(append_halt=True)
    assert words.dtype == np.uint32
    assert words.shape == (9, VM_OP_WORDS)
    assert int(words[0, 0]) == int(VmOpCode.RESIDUAL_ADD)
    assert int(words[1, 0]) == int(VmOpCode.RMSNORM)
    assert int(words[2, 0]) == int(VmOpCode.BIAS_ACT)
    assert int(words[3, 0]) == int(VmOpCode.FWHT64)
    assert int(words[4, 0]) == int(VmOpCode.LAYERNORM)
    assert int(words[5, 0]) == int(VmOpCode.SCALE_ORIENT)
    assert int(words[6, 0]) == int(VmOpCode.BIAS_ACT)
    assert int(words[7, 0]) == int(VmOpCode.AXPBY)
    assert int(words[8, 0]) == int(VmOpCode.HALT)
    assert int(words[0, 6]) == VM_NULL_OFFSET  # unused c operand

    run_vm_program_ref(arena, words)

    # Independent step-by-step ground truth using chrono.ml_ops reference functions
    g0 = data["x"] + data["res"]
    g1, _ = ref_residual_rmsnorm(g0, None, data["rms_w"], eps=1e-6)
    g2 = ref_bias_act(g1, data["bias1"], act="gelu")
    g3 = ref_kron_fwht64(g2, normalize=True)
    g4, _ = ref_residual_layernorm(g3, None, data["ln_g"], data["ln_b"], eps=1e-5)
    g5, g_scales = ref_scale_orient_1pass(g4, eps=1e-8)
    g6 = ref_bias_act(g5, data["bias2"], act="silu")
    g_out = (np.float32(0.75) * g6 + np.float32(0.25) * data["skip"]).astype(np.float32)

    assert np.max(np.abs(arena.download(sl["out"]) - g_out)) < 1e-6
    assert np.max(np.abs(arena.download(sl["scales"]) - g_scales)) < 1e-6

    # 2. Verify VEC_FMA, remaining activations (SafeSoftplus, ReLU, ELU), and in-place aliasing
    arena.reset()
    sa = arena.alloc_slice((M, D), np.float32)
    sb = arena.alloc_slice((M, D), np.float32)
    sc = arena.alloc_slice((D,), np.float32)
    rng = np.random.default_rng(19)
    a_np = rng.standard_normal((M, D)).astype(np.float32)
    b_np = rng.standard_normal((M, D)).astype(np.float32)
    c_np = rng.standard_normal((D,)).astype(np.float32)
    arena.upload(a_np, sa)
    arena.upload(b_np, sb)
    arena.upload(c_np, sc)

    prog2 = (
        VmProgram()
        .vec_fma(sa, sb, sc, sa, c_1d=True)
        .bias_act(sa, sa, act="safe_softplus")
        .bias_act(sa, sa, act="relu")
        .bias_act(sa, sa, act="elu")
        .halt()
        .axpby(sa, sb, sa, alpha=999.0, beta=999.0)  # must be ignored after HALT!
    )
    run_vm_program_ref(arena, prog2)

    exp2 = (a_np * b_np + c_np[None, :]).astype(np.float32)
    exp2 = ref_bias_act(exp2, None, act="safe_softplus")
    exp2 = ref_bias_act(exp2, None, act="relu")
    exp2 = ref_bias_act(exp2, None, act="elu")
    assert np.max(np.abs(arena.download(sa) - exp2)) < 1e-6


@pytest.mark.parametrize("M,D", [(64, 256), (192, 256), (16, 1536)])
def test_chrono_vm_gpu_chained_8op_parity(M: int, D: int) -> None:
    """Single-launch GPU ChronoVM vs pure-NumPy bytecode reference across L1 & streaming paths."""
    vm = _try_open_vm(arena_mb=32.0)
    try:
        ref_arena = VmRefArena(32 * 1024 * 1024)
        vm.reset_arena()

        prog_gpu, sl_gpu, data = _build_chained_8op_fixture(vm, M, D, seed=101 + M)
        prog_ref, sl_ref, _ = _build_chained_8op_fixture(ref_arena, M, D, seed=101 + M)

        # Identical 256B-aligned offsets between GPU ChronoFlatArena and VmRefArena
        for k in sl_gpu:
            assert sl_gpu[k].offset == sl_ref[k].offset

        for name, arr in data.items():
            vm.upload_pinned(arr, sl_gpu[name], sync=False)
            ref_arena.upload(arr, sl_ref[name])

        vm.upload_program(prog_gpu, append_halt=True)
        vm.execute(M=M, max_blocks=64, sync=True)
        run_vm_program_ref(ref_arena, prog_ref)

        gpu_out = vm.download_pinned(sl_gpu["out"])
        ref_out = ref_arena.download(sl_ref["out"])
        gpu_scales = vm.download_pinned(sl_gpu["scales"])
        ref_scales = ref_arena.download(sl_ref["scales"])

        assert np.all(np.isfinite(gpu_out))
        assert np.all(np.isfinite(gpu_scales))
        max_diff_out = float(np.max(np.abs(gpu_out - ref_out)))
        max_diff_sc = float(np.max(np.abs(gpu_scales - ref_scales)))
        assert max_diff_out < 2e-5, f"M={M}, D={D}: out max_abs_diff={max_diff_out:.3e}"
        assert max_diff_sc < 2e-5, f"M={M}, D={D}: scales max_abs_diff={max_diff_sc:.3e}"
    finally:
        vm.close()


def test_chrono_vm_gpu_vec_fma_and_all_activations() -> None:
    """Verify OP_VEC_FMA, SafeSoftplus, ReLU, ELU, and in-place execution on live GPU."""
    vm = _try_open_vm(arena_mb=16.0)
    try:
        M, D = 32, 256
        ref_arena = VmRefArena(16 * 1024 * 1024)
        rng = np.random.default_rng(2026)

        a_np = rng.standard_normal((M, D)).astype(np.float32)
        b_np = rng.standard_normal((M, D)).astype(np.float32)
        c_np = rng.standard_normal((D,)).astype(np.float32)

        sa_g = vm.alloc_slice((M, D), np.float32)
        sb_g = vm.alloc_slice((M, D), np.float32)
        sc_g = vm.alloc_slice((D,), np.float32)
        sy_g = vm.alloc_slice((M, D), np.float32)

        sa_r = ref_arena.alloc_slice((M, D), np.float32)
        sb_r = ref_arena.alloc_slice((M, D), np.float32)
        sc_r = ref_arena.alloc_slice((D,), np.float32)
        sy_r = ref_arena.alloc_slice((M, D), np.float32)

        vm.upload_pinned(a_np, sa_g)
        vm.upload_pinned(b_np, sb_g)
        vm.upload_pinned(c_np, sc_g)
        ref_arena.upload(a_np, sa_r)
        ref_arena.upload(b_np, sb_r)
        ref_arena.upload(c_np, sc_r)

        def _make_prog(sa: VmSlice, sb: VmSlice, sc: VmSlice, sy: VmSlice) -> VmProgram:
            return (
                VmProgram()
                .vec_fma(sa, sb, sc, sy, c_1d=True)
                .bias_act(sy, sy, act="safe_softplus")
                .bias_act(sy, sy, act="elu")
                .bias_act(sy, sy, act="relu")
            )

        vm.upload_program(_make_prog(sa_g, sb_g, sc_g, sy_g))
        vm.execute(M=M, max_blocks=64, sync=True)
        run_vm_program_ref(ref_arena, _make_prog(sa_r, sb_r, sc_r, sy_r))

        diff = float(np.max(np.abs(vm.download_pinned(sy_g) - ref_arena.download(sy_r))))
        assert diff < 2e-5, f"VEC_FMA + activations max_abs_diff={diff:.3e}"
    finally:
        vm.close()


def test_chrono_vm_gpu_single_launch_vs_8_launches_latency() -> None:
    """Measure 1 single ChronoVM launch vs 8 separate GPU kernel launches at M=64, D=256."""
    vm = _try_open_vm(arena_mb=16.0)
    try:
        M, D = 64, 256
        prog_8op, sl, data = _build_chained_8op_fixture(vm, M, D, seed=314)
        for name, arr in data.items():
            vm.upload_pinned(arr, sl[name], sync=False)
        vm.sync()

        words_full = prog_8op.to_u32_array(append_halt=True)
        vm.upload_program(words_full, append_halt=False)

        # Clock-lock warmup across both paths before interleaved timing (eliminates WDDM boost-ramp bias)
        for _ in range(15):
            vm.execute(M=M, max_blocks=64, sync=True)
            for i in range(8):
                vm.execute_range(i, 1, M=M, max_blocks=64, sync=(i == 7))

        iters = 30
        gpu_ms_single: list[float] = []
        gpu_ms_sep: list[float] = []
        wall_ms_single: list[float] = []
        wall_ms_sep: list[float] = []

        for _ in range(iters):
            t0 = time.perf_counter()
            ms1 = vm.execute(M=M, max_blocks=64, sync=True)
            wall_ms_single.append((time.perf_counter() - t0) * 1e3)
            gpu_ms_single.append(ms1)

            t1 = time.perf_counter()
            ms8 = 0.0
            for i in range(8):
                ms8 = vm.execute_range(i, 1, M=M, max_blocks=64, sync=(i == 7))
            wall_ms_sep.append((time.perf_counter() - t1) * 1e3)
            gpu_ms_sep.append(ms8)

        # Exact numerical agreement between 1 fused launch and 8 separate launches
        vm.execute(M=M, max_blocks=64, sync=True)
        out_single = vm.download_pinned(sl["out"])
        for i in range(8):
            vm.execute_range(i, 1, M=M, max_blocks=64, sync=(i == 7))
        out_sep = vm.download_pinned(sl["out"])

        max_diff = float(np.max(np.abs(out_single - out_sep)))
        assert max_diff < 1e-5, f"1-launch vs 8-launch mismatch: {max_diff:.3e}"

        med_single_gpu = float(np.median(gpu_ms_single))
        med_sep_gpu = float(np.median(gpu_ms_sep))
        med_single_wall = float(np.median(wall_ms_single))
        med_sep_wall = float(np.median(wall_ms_sep))
        speedup_gpu = med_sep_gpu / max(med_single_gpu, 1e-6)
        speedup_wall = med_sep_wall / max(med_single_wall, 1e-6)
        print(
            f"\n[ChronoVM M={M}, D={D}] 1-launch: gpu={med_single_gpu:.4f} ms, wall={med_single_wall:.4f} ms | "
            f"8-launches: gpu={med_sep_gpu:.4f} ms, wall={med_sep_wall:.4f} ms | "
            f"gpu_speedup={speedup_gpu:.2f}x, wall_speedup={speedup_wall:.2f}x"
        )
        assert med_single_gpu >= 0.0
        assert med_sep_gpu >= 0.0
    finally:
        vm.close()


def test_chrono_vm_stream_binding() -> None:
    """Verify ChronoVM set_stream(0) binds default stream 0 and reset_stream() restores owned stream."""
    vm = _try_open_vm(arena_mb=8.0)
    try:
        s_owned = vm.get_stream()
        assert s_owned != 0
        vm.set_stream(0)
        assert vm.get_stream() == 0

        M, D = 16, 128
        ref_arena = VmRefArena(4 * 1024 * 1024)
        rng = np.random.default_rng(55)
        x = rng.standard_normal((M, D)).astype(np.float32)
        b = rng.standard_normal((D,)).astype(np.float32) * 0.2

        sx_g = vm.alloc_slice((M, D), np.float32)
        sb_g = vm.alloc_slice((D,), np.float32)
        sy_g = vm.alloc_slice((M, D), np.float32)
        sx_r = ref_arena.alloc_slice((M, D), np.float32)
        sb_r = ref_arena.alloc_slice((D,), np.float32)
        sy_r = ref_arena.alloc_slice((M, D), np.float32)

        vm.upload_pinned(x, sx_g)
        vm.upload_pinned(b, sb_g)
        ref_arena.upload(x, sx_r)
        ref_arena.upload(b, sb_r)

        prog_g = VmProgram().rmsnorm(sx_g, sy_g).bias_act(sy_g, sy_g, bias=sb_g, act="silu")
        prog_r = VmProgram().rmsnorm(sx_r, sy_r).bias_act(sy_r, sy_r, bias=sb_r, act="silu")
        vm.upload_program(prog_g)
        vm.execute(M=M, max_blocks=16, sync=True)
        run_vm_program_ref(ref_arena, prog_r)
        assert float(np.max(np.abs(vm.download_pinned(sy_g) - ref_arena.download(sy_r)))) < 2e-5

        vm.reset_stream()
        assert vm.get_stream() == s_owned
    finally:
        vm.close()


@pytest.mark.parametrize("num_ops", [16, 64, 72])
def test_chrono_vm_v2_lds_hoist_and_streaming_fallback(num_ops: int) -> None:
    """Verify ChronoVM v2 bytecode LDS hoisting (<= 64 ops, 0 inter-op barriers, back-to-back reductions)
    and seamless streaming fallback (> 64 ops) against exact reference interpreter."""
    vm = _try_open_vm(arena_mb=16.0)
    try:
        M, D = 64, 256
        ref_arena = VmRefArena(16 * 1024 * 1024)
        rng = np.random.default_rng(1000 + num_ops)
        x = rng.standard_normal((M, D)).astype(np.float32)
        res = rng.standard_normal((M, D)).astype(np.float32) * 0.15
        w = rng.uniform(0.8, 1.2, size=(D,)).astype(np.float32)
        bias = rng.standard_normal((D,)).astype(np.float32) * 0.1

        def _setup(ar: Any) -> tuple[VmProgram, VmSlice, VmSlice]:
            sx = ar.alloc_slice((M, D), np.float32)
            sr = ar.alloc_slice((M, D), np.float32)
            sw = ar.alloc_slice((D,), np.float32)
            sb = ar.alloc_slice((D,), np.float32)
            s0 = ar.alloc_slice((M, D), np.float32)
            s1 = ar.alloc_slice((M, D), np.float32)
            ssc = ar.alloc_slice((M,), np.float32)
            if isinstance(ar, ChronoVM):
                ar.upload_pinned(x, sx, sync=False)
                ar.upload_pinned(res, sr, sync=False)
                ar.upload_pinned(w, sw, sync=False)
                ar.upload_pinned(bias, sb, sync=False)
            else:
                ar.upload(x, sx)
                ar.upload(res, sr)
                ar.upload(w, sw)
                ar.upload(bias, sb)

            prog = VmProgram()
            cur, nxt = sx, s0
            for idx in range(num_ops):
                kind = idx % 8
                if kind == 0:
                    prog.residual_add(cur, sr, nxt)
                elif kind == 1:
                    prog.rmsnorm(cur, nxt, weight=sw, eps=1e-6)
                elif kind == 2:
                    # Immediate back-to-back reduction stresses race-free s_red[9]!
                    prog.layernorm(cur, nxt, gamma=sw, beta=sb, eps=1e-5)
                elif kind == 3:
                    prog.scale_orient(cur, nxt, aux=ssc, eps=1e-8)
                elif kind == 4:
                    prog.bias_act(cur, nxt, bias=sb, act="gelu")
                elif kind == 5:
                    prog.fwht64(cur, nxt, normalize=True)
                elif kind == 6:
                    prog.axpby(cur, sr, nxt, alpha=0.85, beta=0.15)
                else:
                    prog.vec_fma(cur, sw, sb, nxt, b_1d=True, c_1d=True)
                cur = nxt
                nxt = s1 if cur == s0 else s0
            return prog, cur, ssc

        prog_g, out_g, sc_g = _setup(vm)
        prog_r, out_r, sc_r = _setup(ref_arena)
        assert len(prog_g) == num_ops

        vm.upload_program(prog_g, append_halt=True)
        vm.execute(M=M, max_blocks=64, sync=True)
        run_vm_program_ref(ref_arena, prog_r)

        diff_out = float(np.max(np.abs(vm.download_pinned(out_g) - ref_arena.download(out_r))))
        diff_sc = float(np.max(np.abs(vm.download_pinned(sc_g) - ref_arena.download(sc_r))))
        assert diff_out < 5e-5, f"ChronoVM v2 num_ops={num_ops}: out max_abs_diff={diff_out:.3e}"
        assert diff_sc < 5e-5, f"ChronoVM v2 num_ops={num_ops}: scales max_abs_diff={diff_sc:.3e}"
    finally:
        vm.close()
