"""Tests for Chrono v4.2 General-Purpose Single-Pass Zero-Copy ML/AI Compute Stack."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

import chrono_engine as chrono
from chrono_engine.autotune import (
    GemmTileConfig,
    GpuProfile,
    get_recommended_gemm_tile,
    has_fast_fp64,
    resolve_cuda_ptx_fallback_arch,
    save_gemm_autotune_cache,
)
from chrono_engine.hybrid_bridge import ChronoHybridAutogradBridge, safe_softplus
from chrono_engine.ml_ops import (
    ChronoMLOps,
    ref_attention_pool,
    ref_bias_act,
    ref_dwconv1d_ln,
    ref_hcd_full_pass,
    ref_kron_fwht64,
    ref_linear_scan,
    ref_linear_scan_bwd,
    ref_linear_scan_stateful,
    ref_eval_linear_scan_sequence,
    ref_prefix_scan_u32,
    ref_radix_bucket,
    ref_residual_layernorm,
    ref_residual_rmsnorm,
    ref_scale_orient_1pass,
    ref_unpack_bitplane_bf16,
    ref_unpack_bitplane_fwht64_bf16,
    ref_unperm_bitpack,
    ref_wave32_gemv,
)
from chrono_engine.pipeline import (
    AsyncLayerPipeline,
    DualGpuPipeline,
    MemmapFP16Bank,
    PinnedRingPrefetcher,
    check_wddm_directml_safety,
    ensure_contiguous,
)
from chrono_engine.verify import run_ml_selftest, verify_against_torch


def _make_profile(backend: str, arch: str, cc_major: int = 0, cc_minor: int = 0) -> GpuProfile:
    return GpuProfile(
        backend=backend,
        device_name=f"Mock {arch}",
        arch_name=arch,
        blas_name="mock",
        cc_major=cc_major,
        cc_minor=cc_minor,
        num_multiprocessors=32,
        wave_size=32,
        shared_mem_per_blk=65536,
        clock_khz=2000000,
        total_vram_bytes=16 * 1024**3,
        has_fp16_tc=True,
        has_bf16_tc=True,
        has_vendor_blas=True,
        unified_memory=False,
        phys_block_size=64,
        env_block_size=128,
        target_split_blocks=128,
        recommended_max_mb=8192,
        recommended_num_envs=4096,
    )


def test_precision_policy_and_ptx_fallback(tmp_path: Path) -> None:
    # Workstation Blackwell sm_120, Ada sm_89, Ampere sm_86, RDNA2/3/4, Metal -> 1/64-rate FP64 -> False!
    assert has_fast_fp64(_make_profile("cuda", "sm_120", 12, 0)) is False
    assert has_fast_fp64(_make_profile("cuda", "sm_89", 8, 9)) is False
    assert has_fast_fp64(_make_profile("cuda", "sm_86", 8, 6)) is False
    assert has_fast_fp64(_make_profile("rocm", "gfx1032")) is False
    assert has_fast_fp64(_make_profile("metal", "apple9")) is False

    # Datacenter 1/2-rate FP64 -> True!
    assert has_fast_fp64(_make_profile("cuda", "sm_80", 8, 0)) is True
    assert has_fast_fp64(_make_profile("cuda", "sm_90", 9, 0)) is True
    assert has_fast_fp64(_make_profile("cuda", "sm_100", 10, 0)) is True
    assert has_fast_fp64(_make_profile("rocm", "gfx942")) is True

    # Safe Blackwell sm_120 -> compute_90 PTX fallback on older CUDA 12.x toolkits
    assert resolve_cuda_ptx_fallback_arch("sm_120", ["sm_75", "sm_80", "sm_89", "sm_90"]) == "compute_90"
    assert resolve_cuda_ptx_fallback_arch("sm_120", ["sm_80", "sm_90", "sm_120"]) == "sm_120"

    # Persistent per-arch GEMM tile autotuner JSON round-trip + 12-CU APU gate
    cache_p = tmp_path / "gemm_autotune.json"
    default_rdna2 = get_recommended_gemm_tile("gfx1032", 320, 256, 256, cache_path=cache_p)
    assert default_rdna2.isa_path == "v_dot2c_f32_f16"
    assert get_recommended_gemm_tile("gfx1032", 512, 256, 256, cu_count=12, cache_path=cache_p).bm == 64
    assert get_recommended_gemm_tile("gfx1032", 512, 256, 256, cu_count=32, cache_path=cache_p).bm == 128
    assert get_recommended_gemm_tile("gfx1035", 1024, 256, 256, cu_count=12, cache_path=cache_p).bm == 64
    custom = GemmTileConfig(bm=128, bn=64, bk=32, lds_pad=8, vec_width=4, isa_path="v_dot2c_f32_f16", tflops_measured=18.7)
    save_gemm_autotune_cache("gfx1032", 320, 256, 256, custom, path=cache_p)
    loaded = get_recommended_gemm_tile("gfx1032", 320, 256, 256, cache_path=cache_p)
    assert loaded == custom


def test_safe_softplus_and_pipeline_primitives(tmp_path: Path) -> None:
    # Overflow guard: x = 120.0 must stay exact & finite (no Inf/Inf = NaN!)
    x = np.array([-50.0, -1.0, 0.0, 5.0, 20.0, 120.0, 500.0], dtype=np.float32)
    y = safe_softplus(x)
    assert np.all(np.isfinite(y))
    assert np.isclose(y[-1], 500.0)
    assert np.isclose(y[-2], 120.0)

    # Contiguity guard against negative-stride views
    a = np.arange(32, dtype=np.float32).reshape(4, 8)[:, ::-1]
    assert not a.flags["C_CONTIGUOUS"]
    ac = ensure_contiguous(a)
    assert ac.flags["C_CONTIGUOUS"]
    assert np.array_equal(ac, a)

    # MemmapFP16Bank build + instant warm re-attach
    calls = {"n": 0}

    def _build() -> np.ndarray:
        calls["n"] += 1
        return np.arange(1024, dtype=np.float32).reshape(64, 16)

    bank_mgr = MemmapFP16Bank(tmp_path / "banks", {"version": "v42", "rows": 64})
    b1 = bank_mgr.load_or_build(_build, dtype=np.float16)
    b2 = bank_mgr.load_or_build(_build, dtype=np.float16)
    assert calls["n"] == 1
    assert b1.shape == (64, 16) and b1.dtype == np.float16
    batch = bank_mgr.sample_batch(b2, [0, 3, 7], out_dtype=np.float32)
    assert batch.flags["C_CONTIGUOUS"] and batch.dtype == np.float32

    # AsyncLayerPipeline: double-buffered L+1 prefetch + atomic L-1 upload
    uploaded: list[tuple[int, int]] = []
    with AsyncLayerPipeline(
        prefetch_fn=lambda i: (i, i * 10),
        upload_fn=lambda k, v: uploaded.append((k, v)),
    ) as pipe:
        seen = []
        for idx, payload in pipe.iter_layers(range(5)):
            seen.append((idx, payload))
            pipe.submit_upload(idx, payload[1] + 1)
    assert len(seen) == 5
    assert sorted(uploaded) == [(i, i * 10 + 1) for i in range(5)]

    # DualGpuPipeline async stream + bidirectional WDDM DirectML<->ROCm safety check
    rep = check_wddm_directml_safety(device_id=0)
    assert isinstance(rep.safe_for_rocm_dgpu, bool)
    assert isinstance(rep.rocm_hip_loaded, bool)
    assert isinstance(rep.safe_for_directml_dgpu, bool)
    rep1 = check_wddm_directml_safety(device_id=1)
    assert rep1.safe_for_rocm_dgpu is True
    assert rep1.safe_for_directml_dgpu is True
    with DualGpuPipeline(train_dev=0, aux_dev=1, queue_depth=2, enforce_wddm_guard=False) as dgp:
        aux_fut = dgp.submit_aux(lambda v: v * 2, 21)
        got = [b for _, b, _ in dgp.async_batch_stream(lambda s: np.full((4,), s, dtype=np.float32), num_steps=4)]
        assert len(got) == 4
        assert aux_fut.result() == 42

    # PinnedRingPrefetcher (2-slot bounded ring, zero upfront pin OOM)
    ring_sums: list[float] = []
    with PinnedRingPrefetcher(lambda idx: np.full((8,), float(idx + 1), dtype=np.float32), device="cpu") as ring:
        for idx, chunk in ring.iter_chunks(range(5)):
            ring_sums.append(float(np.sum(chunk)))
    assert ring_sums == [8.0, 16.0, 24.0, 32.0, 40.0]


def test_hybrid_bridge_and_verify_against_torch() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)

    # Verify overflow-safe softplus backward on extreme values (zero NaN!)
    x_ext = torch.tensor([-50.0, 0.0, 20.0, 120.0], dtype=torch.float32, requires_grad=True)
    y_ext = safe_softplus(x_ext)
    y_ext.sum().backward()
    assert torch.all(torch.isfinite(y_ext))
    assert torch.all(torch.isfinite(x_ext.grad))
    assert float(x_ext.grad[-1].item()) == pytest.approx(1.0, abs=1e-6)

    # Verify ChronoHybridAutogradBridge end-to-end gradient flow & loss descent
    W_bb = np.random.default_rng(7).standard_normal((16, 8)).astype(np.float32) * 0.1
    state: dict[str, np.ndarray] = {}

    def bb_fwd(x_np: np.ndarray) -> np.ndarray:
        xf = np.asarray(x_np, dtype=np.float32)
        state["x"] = xf
        return xf @ W_bb

    def bb_bwd(dh_np: np.ndarray) -> None:
        nonlocal W_bb
        dW = state["x"].T @ dh_np
        W_bb = W_bb - 0.05 * dW

    head = torch.nn.Linear(8, 4)
    opt = torch.optim.SGD(head.parameters(), lr=0.05)

    def head_loss(h_leaf: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.mse_loss(head(h_leaf), tgt)

    bridge = ChronoHybridAutogradBridge(
        backbone_fwd=bb_fwd,
        backbone_bwd=bb_bwd,
        head_loss_fn=head_loss,
        head_optimizer=opt,
        head_device="cpu",
        stage_fp16_inputs=True,
    )
    x_np = np.random.default_rng(1).standard_normal((12, 16)).astype(np.float32)
    tgt = torch.zeros((12, 4), dtype=torch.float32)
    s0 = bridge.step(x_np, tgt, head.parameters())
    for _ in range(15):
        s_last = bridge.step(x_np, tgt, head.parameters())
    assert s_last.loss_value < s0.loss_value
    assert s_last.dma_bytes > 0

    # Verify verify_against_torch forward + backward parity check
    x_t = torch.randn(8, 32, dtype=torch.float32)
    rep = verify_against_torch(
        chrono_fn=lambda a: ref_bias_act(a.detach().numpy(), act="silu"),
        torch_fn=lambda a: torch.nn.functional.silu(a),
        inputs=[x_t],
        check_backward=True,
        chrono_bwd_fn=lambda g, a: [
            chrono.ref_bias_act_bwd(g.detach().numpy(), a.detach().numpy(), act="silu")
        ],
        atol=1e-5,
    )
    assert rep.passed
    assert rep.max_abs_diff < 1e-5
    assert rep.backward_cosines["input_0"] > 0.99999


def test_gpu_ml_ops_selftest_all_12_kernels() -> None:
    """Runs all 12 single-pass ML/AI kernels on the live Chrono GPU backend (safe small dims)."""
    try:
        ops = ChronoMLOps(backend="auto", arena_mb=16.0)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"Chrono GPU backend unavailable for live ML ops test: {exc}")

    try:
        info = ops.backend_info()
        assert "|" in info
        results = run_ml_selftest(ops)
        failed = {k: v for k, v in results.items() if not v.get("pass", False)}
        assert not failed, f"Chrono v4.2 GPU ML ops selftest failures: {failed}"
        assert results["unperm_bitpack"]["pack_diff"] == 0
        assert results["unpack_bitplane_bf16"]["bf16_bit_diff"] == 0
        assert results["hcd128_and_sparse_delta"]["bit_diff"] == 0
        assert results["hcd128_and_sparse_delta"]["flip_cnt_diff"] == 0
        assert results["hcd128_gauss_seidel"]["bit_diff"] == 0
        assert results["hcd128_gauss_seidel"]["flip_cnt_diff"] == 0
        assert results["linear_scan"]["pass"] is True
        assert results["linear_scan_bwd"]["pass"] is True
        assert results["unpack_bitplane_fwht64_bf16"]["pass"] is True
        s0 = ops.get_stream()
        assert s0 != 0
        ops.set_stream(0)
        assert ops.get_stream() == 0
        ops.reset_stream()
        assert ops.get_stream() == s0
    finally:
        ops.close()


def test_linear_scan_multi_chunk_exact_parity_and_scaling() -> None:
    """Exact O(B*D*T) Wave32 parallel associative scan fwd & bwd parity + Torch gradcheck."""
    rng = np.random.default_rng(1234)
    # CPU reference sanity check: geometric series h[t] = a*h[t-1] + 1
    a0 = np.full((2, 4, 35), 0.5, dtype=np.float32)
    b0 = np.ones((2, 4, 35), dtype=np.float32)
    h0 = ref_linear_scan(a0, b0, channel_first=True)
    expected_last = float(2.0 * (1.0 - 0.5**35))
    assert float(h0[0, 0, -1]) == pytest.approx(expected_last, rel=1e-6)

    # PyTorch autograd verification of linear_scan_bwd analytical gradients
    torch = pytest.importorskip("torch")
    a_t = torch.empty((2, 8, 40), dtype=torch.float32).uniform_(0.4, 0.95).requires_grad_(True)
    b_t = torch.randn((2, 8, 40), dtype=torch.float32, requires_grad=True)

    def _torch_scan(at: torch.Tensor, bt: torch.Tensor) -> torch.Tensor:
        hs = []
        h = torch.zeros_like(at[:, :, 0])
        for t in range(at.shape[2]):
            h = at[:, :, t] * h + bt[:, :, t]
            hs.append(h)
        return torch.stack(hs, dim=2)

    rep = verify_against_torch(
        chrono_fn=lambda at, bt: ref_linear_scan(at.detach().numpy(), bt.detach().numpy(), channel_first=True),
        torch_fn=_torch_scan,
        inputs=[a_t, b_t],
        check_backward=True,
        chrono_bwd_fn=lambda g, at, bt: list(
            ref_linear_scan_bwd(
                at.detach().numpy(),
                ref_linear_scan(at.detach().numpy(), bt.detach().numpy(), channel_first=True),
                g.detach().numpy(),
                channel_first=True,
            )
        ),
        atol=1e-5,
    )
    assert rep.passed
    assert rep.backward_cosines["input_0"] > 0.999999
    assert rep.backward_cosines["input_1"] > 0.999999

    try:
        ops = ChronoMLOps(backend="auto", arena_mb=32.0)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"Chrono GPU backend unavailable: {exc}")

    try:
        for T in (17, 32, 64, 128, 300):
            a_cf = rng.uniform(0.4, 0.98, size=(4, 32, T)).astype(np.float32)
            b_cf = rng.standard_normal((4, 32, T)).astype(np.float32) * 0.2
            dh_cf = rng.standard_normal((4, 32, T)).astype(np.float32) * 0.2
            hg_cf = ops.linear_scan(a_cf, b_cf, channel_first=True)
            hr_cf = ref_linear_scan(a_cf, b_cf, channel_first=True)
            assert float(np.max(np.abs(hg_cf - hr_cf))) < 1e-4, f"channel_first mismatch at T={T}"

            da_g, db_g = ops.linear_scan_bwd(a_cf, hg_cf, dh_cf, channel_first=True)
            da_r, db_r = ref_linear_scan_bwd(a_cf, hr_cf, dh_cf, channel_first=True)
            assert float(np.max(np.abs(da_g - da_r))) < 1e-4, f"bwd da cf mismatch at T={T}"
            assert float(np.max(np.abs(db_g - db_r))) < 1e-4, f"bwd db cf mismatch at T={T}"

            a_cl = np.ascontiguousarray(np.transpose(a_cf, (0, 2, 1)))
            b_cl = np.ascontiguousarray(np.transpose(b_cf, (0, 2, 1)))
            dh_cl = np.ascontiguousarray(np.transpose(dh_cf, (0, 2, 1)))
            hg_cl = ops.linear_scan(a_cl, b_cl, channel_first=False)
            hr_cl = ref_linear_scan(a_cl, b_cl, channel_first=False)
            assert float(np.max(np.abs(hg_cl - hr_cl))) < 1e-4, f"channel_last mismatch at T={T}"

            da_gl, db_gl = ops.linear_scan_bwd(a_cl, hg_cl, dh_cl, channel_first=False)
            da_rl, db_rl = ref_linear_scan_bwd(a_cl, hr_cl, dh_cl, channel_first=False)
            assert float(np.max(np.abs(da_gl - da_rl))) < 1e-4, f"bwd da cl mismatch at T={T}"
            assert float(np.max(np.abs(db_gl - db_rl))) < 1e-4, f"bwd db cl mismatch at T={T}"

        # True Gauss-Seidel cross-block HCD verification on 3-block C=384 coupled Hessian
        E, R, C = 2, 32, 384
        A = rng.standard_normal((C, C)).astype(np.float32) * 0.08
        H32 = (A.T @ A + np.eye(C, dtype=np.float32) * 1.2).astype(np.float32)
        H16 = H32.astype(np.float16)
        h_sc = np.array([1.1, 0.9], dtype=np.float32)
        al = rng.uniform(0.15, 0.45, size=(E, R)).astype(np.float32)
        Bi = rng.integers(0, 2**32, size=(E, R, C // 32), dtype=np.uint32)
        Gr = rng.standard_normal((E, R, C)).astype(np.float32) * 0.25
        BH0 = np.zeros((E, R, C), dtype=np.float32)
        gs_gpu = ops.hcd_full_pass(
            H16, al, Bi, Gr, h_scale=h_sc, H_f32=H32, BH_out=BH0, k_cap=256, shared_H=True, cross_block_update=True
        )
        G_ref, B_ref, fc_ref, _, _, bh_ref = ref_hcd_full_pass(
            H16, h_sc, al, Bi, Gr, H_f32=H32, BH_out=BH0, k_cap=256, shared_H=True, cross_block_update=True
        )
        assert int(np.count_nonzero(gs_gpu["B_out"] != B_ref)) == 0
        assert int(np.count_nonzero(gs_gpu["flip_cnt"] != fc_ref)) == 0
        assert float(np.max(np.abs(gs_gpu["G_row"] - G_ref))) < 1e-4
        assert float(np.max(np.abs(gs_gpu["BH_out"] - bh_ref))) < 1e-4
    finally:
        ops.close()


def test_v013_cpu_refs_and_exports() -> None:
    """CPU-only verification of v0.2.0+ exports & pure-NumPy references."""
    assert tuple(int(p) for p in chrono.__version__.split(".")[:3]) >= (0, 2, 0)
    assert hasattr(chrono, "WddmVramBudgetReport")
    assert callable(chrono.check_wddm_vram_budget)
    assert callable(chrono.safe_cuda_available)
    vram_rep = chrono.check_wddm_vram_budget(64 * 1024 * 1024, total_vram_bytes=8 * 1024**3, free_vram_bytes=6 * 1024**3)
    assert isinstance(vram_rep, chrono.WddmVramBudgetReport)
    assert vram_rep.within_budget is True

    rng = np.random.default_rng(77)
    a = rng.uniform(0.5, 0.95, size=(2, 8, 40)).astype(np.float32)
    b = rng.standard_normal((2, 8, 40)).astype(np.float32)
    h0 = rng.standard_normal((2, 8)).astype(np.float32)
    full_h, full_f = ref_linear_scan_stateful(a, b, h0, return_final=True)
    h_p1, h_mid = ref_linear_scan_stateful(a[:, :, :17], b[:, :, :17], h0, return_final=True)
    h_p2, h_end = ref_linear_scan_stateful(a[:, :, 17:], b[:, :, 17:], h_mid, return_final=True)
    assert np.max(np.abs(np.concatenate([h_p1, h_p2], axis=2) - full_h)) < 1e-6
    assert np.max(np.abs(h_end - full_f)) < 1e-6

    pre, tot = ref_prefix_scan_u32(np.array([3, 1, 7, 2], dtype=np.uint32), return_total=True)
    assert np.array_equal(pre, np.array([0, 3, 4, 11], dtype=np.uint32))
    assert tot == 13

    keys = np.array([0x102, 0x201, 0x302, 0x400], dtype=np.uint32)
    vals = np.array([10, 20, 30, 40], dtype=np.uint32)
    rb = ref_radix_bucket(keys, vals, num_buckets=4, shift=0, mask=0x3)
    assert np.array_equal(rb["counts"], np.array([1, 1, 2, 0], dtype=np.uint32))
    assert np.array_equal(rb["offsets"], np.array([0, 1, 2, 4], dtype=np.uint32))
    assert np.array_equal(rb["keys"], np.array([0x400, 0x201, 0x102, 0x302], dtype=np.uint32))
    assert np.array_equal(rb["values"], np.array([40, 20, 10, 30], dtype=np.uint32))

    x = rng.standard_normal((3, 16)).astype(np.float32)
    w = rng.standard_normal((5, 16)).astype(np.float32)
    bias = rng.standard_normal((5,)).astype(np.float32)
    y_lin = ref_wave32_gemv(x, w, bias, act=None)
    assert np.max(np.abs(y_lin - (x @ w.T + bias))) < 1e-5
    y_relu = ref_wave32_gemv(x, w, bias, act="relu")
    assert np.max(np.abs(y_relu - np.maximum(x @ w.T + bias, 0.0))) < 1e-5


def test_small_d_wave32_fast_path_and_stream_binding() -> None:
    """Verify D <= 128 8-row/CTA zero-barrier Wave32 fast path & explicit stream 0 binding."""
    try:
        ops = ChronoMLOps(backend="auto", arena_mb=16.0)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"Chrono GPU backend unavailable: {exc}")

    rng = np.random.default_rng(2026)
    try:
        for M, D in ((13, 1), (13, 31), (16, 64), (64, 96), (25, 128), (17, 129)):
            x = rng.standard_normal((M, D)).astype(np.float32) + 2.5
            r = rng.standard_normal((M, D)).astype(np.float32) * 0.5
            w = rng.uniform(0.5, 1.5, size=(D,)).astype(np.float32)
            b = rng.standard_normal((D,)).astype(np.float32) * 0.25

            yg_rms, rg_rms = ops.residual_rmsnorm(x, r, w, eps=1e-6, return_res=True)
            yr_rms, rr_rms = ref_residual_rmsnorm(x, r, w, eps=1e-6)
            assert float(np.max(np.abs(yg_rms - yr_rms))) < 2e-5, f"rmsnorm mismatch at M={M}, D={D}"
            assert float(np.max(np.abs(rg_rms - rr_rms))) < 1e-6, f"rmsnorm res mismatch at M={M}, D={D}"

            yg_ln, rg_ln = ops.residual_layernorm(x, r, w, b, eps=1e-5, return_res=True)
            yr_ln, rr_ln = ref_residual_layernorm(x, r, w, b, eps=1e-5)
            assert float(np.max(np.abs(yg_ln - yr_ln))) < 2e-5, f"layernorm mismatch at M={M}, D={D}"
            assert float(np.max(np.abs(rg_ln - rr_ln))) < 1e-6, f"layernorm res mismatch at M={M}, D={D}"

        for B, T, C, K, causal, add_res in (
            (2, 7, 31, 3, True, True),
            (4, 16, 96, 5, True, True),
            (3, 11, 128, 7, False, True),
            (2, 8, 129, 5, True, False),
        ):
            xs = rng.standard_normal((B, T, C)).astype(np.float32)
            wd = rng.standard_normal((C, K)).astype(np.float32)
            cb = rng.standard_normal((C,)).astype(np.float32)
            lg = rng.uniform(0.5, 1.5, size=(C,)).astype(np.float32)
            lb = rng.standard_normal((C,)).astype(np.float32)
            yg = ops.dwconv1d_ln(xs, wd, cb, lg, lb, causal=causal, add_residual=add_res)
            yr = ref_dwconv1d_ln(xs, wd, cb, lg, lb, causal=causal, add_residual=add_res)
            assert float(np.max(np.abs(yg - yr))) < 2e-5, f"dwconv1d_ln mismatch at B={B},T={T},C={C}"

        # Explicit default-stream 0 binding + execution + restore owned stream
        s_owned = ops.get_stream()
        assert s_owned != 0
        ops.set_stream(0)
        assert ops.get_stream() == 0
        x0 = rng.standard_normal((16, 96)).astype(np.float32)
        y0 = ops.residual_rmsnorm(x0)
        y0_ref, _ = ref_residual_rmsnorm(x0)
        assert float(np.max(np.abs(y0 - y0_ref))) < 2e-5
        ops.reset_stream()
        assert ops.get_stream() == s_owned
    finally:
        ops.close()


def test_stateful_and_multicta_linear_scan_gpu() -> None:
    """Verify O(1) T=1 streaming, chunked BPTT, and 2-pass multi-CTA O(log T) linear scan."""
    try:
        ops = ChronoMLOps(backend="auto", arena_mb=32.0)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"Chrono GPU backend unavailable: {exc}")

    rng = np.random.default_rng(9001)
    try:
        # 1. Exact O(1) T=1 streaming step-by-step == full sequence
        B, D, T = 2, 64, 37
        a = rng.uniform(0.5, 0.96, size=(B, D, T)).astype(np.float32)
        b = rng.standard_normal((B, D, T)).astype(np.float32) * 0.2
        h_init = rng.standard_normal((B, D)).astype(np.float32) * 0.5
        ref_h, ref_f = ref_linear_scan_stateful(a, b, h_init, return_final=True, channel_first=True)

        h_state = h_init.copy()
        steps = []
        for t in range(T):
            ht, h_state = ops.linear_scan_stateful(
                a[:, :, t : t + 1], b[:, :, t : t + 1], h_state, return_final=True, channel_first=True
            )
            steps.append(ht)
        stream_h = np.concatenate(steps, axis=2)
        assert float(np.max(np.abs(stream_h - ref_h))) < 2e-5
        assert float(np.max(np.abs(h_state - ref_f))) < 2e-5

        # 2. Chunked BPTT equivalence in both layouts
        a_full = rng.uniform(0.5, 0.95, size=(3, 48, 132)).astype(np.float32)
        b_full = rng.standard_normal((3, 48, 132)).astype(np.float32) * 0.2
        h0 = rng.standard_normal((3, 48)).astype(np.float32) * 0.3
        for cf in (True, False):
            af = a_full if cf else np.ascontiguousarray(np.transpose(a_full, (0, 2, 1)))
            bf = b_full if cf else np.ascontiguousarray(np.transpose(b_full, (0, 2, 1)))
            hr, hrf = ref_linear_scan_stateful(af, bf, h0, return_final=True, channel_first=cf)
            if cf:
                c1, hm = ops.linear_scan_stateful(af[:, :, :53], bf[:, :, :53], h0, return_final=True, channel_first=True)
                c2, hf = ops.linear_scan_stateful(af[:, :, 53:], bf[:, :, 53:], hm, return_final=True, channel_first=True)
                cat = np.concatenate([c1, c2], axis=2)
            else:
                c1, hm = ops.linear_scan_stateful(af[:, :53, :], bf[:, :53, :], h0, return_final=True, channel_first=False)
                c2, hf = ops.linear_scan_stateful(af[:, 53:, :], bf[:, 53:, :], hm, return_final=True, channel_first=False)
                cat = np.concatenate([c1, c2], axis=1)
            assert float(np.max(np.abs(cat - hr))) < 1e-4
            assert float(np.max(np.abs(hf - hrf))) < 1e-4

        # 3. 2-pass multi-CTA O(log T) scan across tail, boundary, and long contexts
        for T_long in (17, 1024, 1025, 4096, 16384):
            a_l = rng.uniform(0.5, 0.96, size=(1, 32, T_long)).astype(np.float32)
            b_l = rng.standard_normal((1, 32, T_long)).astype(np.float32) * 0.15
            hi_l = rng.standard_normal((1, 32)).astype(np.float32) * 0.4
            hg_mc, hf_mc = ops.linear_scan_stateful(
                a_l, b_l, hi_l, return_final=True, channel_first=True, multi_cta=True
            )
            hr_mc, hrf_mc = ref_linear_scan_stateful(a_l, b_l, hi_l, return_final=True, channel_first=True)
            assert float(np.max(np.abs(hg_mc - hr_mc))) < 1e-4, f"multi_cta mismatch at T={T_long}"
            assert float(np.max(np.abs(hf_mc - hrf_mc))) < 1e-4, f"multi_cta h_final mismatch at T={T_long}"

        # 4. Auto-dispatch multi-CTA inside ops.linear_scan
        a_auto = rng.uniform(0.5, 0.96, size=(1, 64, 4096)).astype(np.float32)
        b_auto = rng.standard_normal((1, 64, 4096)).astype(np.float32) * 0.15
        hg_auto = ops.linear_scan(a_auto, b_auto, channel_first=True)
        hr_auto = ref_linear_scan(a_auto, b_auto, channel_first=True)
        assert float(np.max(np.abs(hg_auto - hr_auto))) < 1e-4
    finally:
        ops.close()


def test_prefix_scan_and_radix_bucket_gpu() -> None:
    """Verify O(log N) Blelloch prefix scan and O(N + K) counting-radix bucketing on live GPU."""
    try:
        ops = ChronoMLOps(backend="auto", arena_mb=16.0)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"Chrono GPU backend unavailable: {exc}")

    rng = np.random.default_rng(4242)
    try:
        for N in (1, 7, 32, 256, 513, 1024):
            vals = rng.integers(0, 500, size=(N,), dtype=np.uint32)
            pg, tg = ops.prefix_scan_u32(vals, return_total=True)
            pr, tr = ref_prefix_scan_u32(vals, return_total=True)
            assert np.array_equal(pg, pr), f"prefix_scan mismatch at N={N}"
            assert tg == tr, f"prefix_scan total mismatch at N={N}"

        for N, nb, shift, mask, with_vals in (
            (1, 256, 0, 0xFF, False),
            (257, 256, 0, 0xFF, True),
            (16384, 256, 0, 0xFF, True),
            (4096, 16, 8, 0xF, True),
            (4096, 256, 0, 0xFF, False),
        ):
            keys = rng.integers(0, 2**20, size=(N,), dtype=np.uint32)
            vals = np.arange(N, dtype=np.uint32) if with_vals else None
            res_g = ops.radix_bucket(keys, vals, num_buckets=nb, shift=shift, mask=mask)
            res_r = ref_radix_bucket(keys, vals, num_buckets=nb, shift=shift, mask=mask)
            assert np.array_equal(res_g["counts"], res_r["counts"])
            assert np.array_equal(res_g["offsets"], res_r["offsets"])

            ko = res_g["keys"]
            vo = res_g["values"]
            buckets_out = (ko >> np.uint32(shift)) & np.uint32(mask)
            # Verify bucket partition monotonicity & exact range boundaries
            for b_id in range(nb):
                start = int(res_g["offsets"][b_id])
                cnt = int(res_g["counts"][b_id])
                if cnt > 0:
                    assert np.all(buckets_out[start : start + cnt] == b_id)

            if with_vals:
                assert vo is not None
                ord_in = np.lexsort((vals, keys))
                ord_out = np.lexsort((vo, ko))
                assert np.array_equal(keys[ord_in], ko[ord_out])
                assert np.array_equal(vals[ord_in], vo[ord_out])
            else:
                assert vo is None
                assert np.array_equal(np.sort(keys), np.sort(ko))
    finally:
        ops.close()


def test_wave32_gemv_gpu() -> None:
    """Verify zero-dependency coalesced Wave32 GEMV (float4 + odd-K tail + bias + all activations)."""
    try:
        ops = ChronoMLOps(backend="auto", arena_mb=16.0)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"Chrono GPU backend unavailable: {exc}")

    rng = np.random.default_rng(7331)
    try:
        # 1D input vector [K] -> [N]
        x1 = rng.standard_normal((128,)).astype(np.float32) * 0.5
        w1 = rng.standard_normal((64, 128)).astype(np.float32) * 0.5
        b1 = rng.standard_normal((64,)).astype(np.float32) * 0.2
        y1_g = ops.wave32_gemv(x1, w1, b1, act=None)
        y1_r = ref_wave32_gemv(x1, w1, b1, act=None)
        assert y1_g.shape == (64,)
        assert float(np.max(np.abs(y1_g - y1_r))) < 1e-4

        # 2D shapes including float4 aligned & odd-K/odd-N scalar tails
        for M, N, K in ((1, 64, 128), (4, 73, 512), (7, 19, 131), (1, 256, 1024)):
            x = rng.standard_normal((M, K)).astype(np.float32) * 0.25
            w = rng.standard_normal((N, K)).astype(np.float32) * 0.25
            bias = rng.standard_normal((N,)).astype(np.float32) * 0.1
            yg = ops.wave32_gemv(x, w, bias, act=None)
            yr = ref_wave32_gemv(x, w, bias, act=None)
            assert float(np.max(np.abs(yg - yr))) < 2e-4, f"wave32_gemv linear mismatch at ({M},{N},{K})"

            yg_nb = ops.wave32_gemv(x, w, None, act=None)
            yr_nb = ref_wave32_gemv(x, w, None, act=None)
            assert float(np.max(np.abs(yg_nb - yr_nb))) < 2e-4

        # All 5 fused activations
        x = rng.standard_normal((4, 256)).astype(np.float32) * 0.3
        w = rng.standard_normal((64, 256)).astype(np.float32) * 0.3
        bias = rng.standard_normal((64,)).astype(np.float32) * 0.1
        for act in ("gelu", "silu", "safe_softplus", "relu", "elu"):
            yg = ops.wave32_gemv(x, w, bias, act=act)
            yr = ref_wave32_gemv(x, w, bias, act=act)
            assert float(np.max(np.abs(yg - yr))) < 2e-4, f"wave32_gemv act={act} mismatch"
    finally:
        ops.close()


def test_eval_linear_scan_sequence_gpu() -> None:
    """Verify full-sequence linear recurrence evaluator parity (full + chunked vs streaming)."""
    rng = np.random.default_rng(2026)
    B, T, D = 3, 64, 16
    a = rng.uniform(0.7, 0.98, size=(B, T, D)).astype(np.float32)
    b = rng.normal(0.0, 0.5, size=(B, T, D)).astype(np.float32)
    h0 = rng.normal(0.0, 0.3, size=(B, D)).astype(np.float32)

    h = h0.copy()
    stream_out = np.empty((B, T, D), dtype=np.float32)
    for t in range(T):
        h = a[:, t, :] * h + b[:, t, :]
        stream_out[:, t, :] = h

    ref_seq, ref_hf = ref_eval_linear_scan_sequence(a, b, h_init=h0, return_final=True, channel_first=False)
    np.testing.assert_allclose(ref_seq, stream_out, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(ref_hf, h, atol=1e-6, rtol=1e-6)

    try:
        ops = ChronoMLOps(backend="auto", arena_mb=16.0)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"Chrono GPU backend unavailable: {exc}")
    try:
        gpu_full, gpu_hf = ops.eval_linear_scan_sequence(a, b, h_init=h0, return_final=True, channel_first=False)
        gpu_chunk, gpu_hfc = ops.eval_linear_scan_sequence(
            a, b, h_init=h0, chunk_size=17, return_final=True, channel_first=False
        )
        np.testing.assert_allclose(gpu_full, stream_out, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(gpu_hf, h, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(gpu_chunk, stream_out, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(gpu_hfc, h, atol=1e-4, rtol=1e-4)
    finally:
        ops.close()
