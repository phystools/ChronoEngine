"""Comprehensive FP64-Referenced Parity, Edge-Case & Autotune Tests for ChronoBLAS.

Covers all 9 ChronoBLAS GPU kernels (`gpu_blas.gpu` / `metal/gpu_blas.metal`):
  1. `chrono_blas_skinny_splitk_f32` (M=1..64, NN & NT, Split-K=1/2/4/8, fused epilogue)
  2. `chrono_blas_skinny_splitk_tc_u16` (FP16 & BF16, FP32-act mixed-precision, Split-K)
  3. `chrono_blas_splitk_reduce_epilogue_f32` (alpha/beta*res/bias/all activations, F32 & F16/BF16 out)
  4. `chrono_blas_sgemm_64x64_f32` (NN/NT/TN/TT, non-pow2 ViT M=197, K=768, N=3072)
  5. `chrono_blas_sgemm_128x64_f32` (dense FP32 + L2 swizzle + fused residual/act)
  6. `chrono_blas_hgemm_tc_128x64_u16` (FP16 & BF16, NN & NT, non-pow2 shapes, TC & F32 out)
  7. `chrono_blas_fused_swiglu_f32` (single-X-load dual projection, pow2 & non-pow2)
  8. `chrono_blas_fused_swiglu_tc_u16` (FP16 & BF16 dual projection, F32 & TC out)
  9. `chrono_blas_persistent_mlp2_f32` (zero-HBM D_hid <= 256 & D_hid > 256 fallback, residual)

Hard numerical gates (vs FP64 reference):
  - FP32: rel_l2 <= 1e-5
  - FP16: rel_l2 <= 1e-3
  - BF16: rel_l2 <= 5e-3
  - Zero eager `torch` import on `import chrono_engine` / `import chrono_engine.blas`.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from chrono_engine.blas import (
    ChronoBLAS,
    bf16_u16_to_f32,
    f16_u16_to_f32,
    f32_to_bf16_u16,
    f32_to_f16_u16,
    pack_blas_flags,
    ref_gemm_f64,
    ref_mlp2_f64,
    ref_swiglu_f64,
)


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    g = np.asarray(got, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    denom = float(np.linalg.norm(r))
    if denom < 1e-12:
        return float(np.linalg.norm(g - r))
    return float(np.linalg.norm(g - r) / denom)


@pytest.fixture(scope="module")
def blas_ctx(tmp_path_factory: pytest.TempPathFactory) -> ChronoBLAS:
    cache_p = tmp_path_factory.mktemp("cblas_cache") / "gemm_autotune.json"
    try:
        ctx = ChronoBLAS(arena_bytes=32 * 1024 * 1024, cache_path=cache_p)
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"ChronoBLAS GPU runtime unavailable: {exc}")
    yield ctx
    ctx.close()


def test_zero_eager_torch_import() -> None:
    """Importing chrono_engine and chrono_engine.blas must NEVER eagerly import torch."""
    code = (
        "import sys; import chrono_engine; from chrono_engine import ChronoBLAS; "
        "import chrono_engine.blas; assert 'torch' not in sys.modules, 'torch eagerly imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_pack_blas_flags_and_bf16_roundtrip() -> None:
    f = pack_blas_flags(act="silu", trans_a=True, trans_b=True, use_bf16=True, allow_tf32=True, accum_residual=True, group_m=4)
    assert (f & 0x7) == 1
    assert (f >> 3) & 1 == 1
    assert (f >> 4) & 1 == 1
    assert (f >> 5) & 1 == 1
    assert (f >> 6) & 1 == 1
    assert (f >> 7) & 1 == 1
    assert ((f >> 8) & 0xF) == 4

    rng = np.random.default_rng(7)
    x = rng.standard_normal(256).astype(np.float32)
    u = f32_to_bf16_u16(x)
    rt = bf16_u16_to_f32(u)
    assert _rel_l2(rt, x) < 5e-3


@pytest.mark.parametrize("m", [1, 4, 7, 16, 32, 64])
@pytest.mark.parametrize("trans_b", [True, False])
@pytest.mark.parametrize("split_k", [0, 1, 4])
def test_skinny_splitk_f32_parity(blas_ctx: ChronoBLAS, m: int, trans_b: bool, split_k: int) -> None:
    rng = np.random.default_rng(100 + m + (10 if trans_b else 0) + split_k)
    k, n = 512, 260  # non-pow2 N divisible by 4 + small M
    a = (rng.standard_normal((m, k)) * 0.25).astype(np.float32)
    b = (rng.standard_normal((n, k) if trans_b else (k, n)) * 0.25).astype(np.float32)
    bias = (rng.standard_normal(n) * 0.1).astype(np.float32)
    res = (rng.standard_normal((m, n)) * 0.2).astype(np.float32)

    got = blas_ctx.gemm_f32(
        a, b, bias=bias, residual=res, alpha=1.25, beta=0.5,
        act="silu", trans_b=trans_b, algo="skinny_splitk", split_k=split_k,
    )
    ref = ref_gemm_f64(a, b, bias=bias, residual=res, alpha=1.25, beta=0.5, act="silu", trans_b=trans_b)
    err = _rel_l2(got, ref)
    assert err <= 1e-5, f"skinny_splitk_f32 m={m} trans_b={trans_b} sk={split_k} rel_l2={err:.3e}"


@pytest.mark.parametrize("act", ["linear", "gelu", "silu", "safe_softplus", "relu", "elu"])
def test_splitk_reduce_all_activations_nonpow2_n(blas_ctx: ChronoBLAS, act: str) -> None:
    rng = np.random.default_rng(2025)
    m, k, n = 5, 389, 131  # prime N & K -> exercises scalar tails in both skinny & reduce!
    a = (rng.standard_normal((m, k)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((n, k)) * 0.2).astype(np.float32)
    bias = (rng.standard_normal(n) * 0.1).astype(np.float32)
    res = (rng.standard_normal((m, n)) * 0.15).astype(np.float32)

    got = blas_ctx.gemm_f32(
        a, b, bias=bias, residual=res, alpha=0.8, beta=0.35,
        act=act, trans_b=True, algo="skinny_splitk", split_k=4,
    )
    ref = ref_gemm_f64(a, b, bias=bias, residual=res, alpha=0.8, beta=0.35, act=act, trans_b=True)
    err = _rel_l2(got, ref)
    assert err <= 1e-5, f"act={act} prime shape rel_l2={err:.3e}"


@pytest.mark.parametrize("algo", ["sgemm_64x64", "sgemm_128x64", "auto"])
@pytest.mark.parametrize("shape", [(197, 768, 3072), (133, 257, 199), (256, 256, 256)])
def test_dense_sgemm_f32_nonpow2_and_vit(blas_ctx: ChronoBLAS, algo: str, shape: tuple[int, int, int]) -> None:
    m, k, n = shape
    rng = np.random.default_rng(m * 31 + k * 7 + n)
    a = (rng.standard_normal((m, k)) * 0.15).astype(np.float32)
    b = (rng.standard_normal((n, k)) * 0.15).astype(np.float32)
    bias = (rng.standard_normal(n) * 0.1).astype(np.float32)
    res = (rng.standard_normal((m, n)) * 0.1).astype(np.float32)

    got = blas_ctx.gemm_f32(
        a, b, bias=bias, residual=res, alpha=1.1, beta=0.4,
        act="gelu", trans_b=True, algo=algo,
    )
    ref = ref_gemm_f64(a, b, bias=bias, residual=res, alpha=1.1, beta=0.4, act="gelu", trans_b=True)
    err = _rel_l2(got, ref)
    assert err <= 1e-5, f"{algo} shape={shape} rel_l2={err:.3e}"


@pytest.mark.parametrize("trans_a,trans_b", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("algo", ["sgemm_64x64", "sgemm_128x64"])
def test_sgemm_all_transpose_modes(blas_ctx: ChronoBLAS, trans_a: bool, trans_b: bool, algo: str) -> None:
    rng = np.random.default_rng(77 + int(trans_a) * 2 + int(trans_b))
    m, k, n = 140, 96, 132
    a = (rng.standard_normal((k, m) if trans_a else (m, k)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((n, k) if trans_b else (k, n)) * 0.2).astype(np.float32)
    got = blas_ctx.gemm_f32(a, b, trans_a=trans_a, trans_b=trans_b, algo=algo)
    ref = ref_gemm_f64(a, b, trans_a=trans_a, trans_b=trans_b)
    err = _rel_l2(got, ref)
    assert err <= 1e-5, f"{algo} ta={trans_a} tb={trans_b} rel_l2={err:.3e}"


@pytest.mark.parametrize("dtype,tol", [("fp16", 1e-3), ("bf16", 5e-3)])
@pytest.mark.parametrize("shape,algo,sk", [
    ((1, 512, 256), "skinny_splitk", 4),
    ((8, 512, 512), "skinny_splitk", 4),
    ((16, 384, 197), "skinny_splitk", 2),
    ((197, 768, 3072), "hgemm_128x64", 1),
    ((133, 260, 195), "hgemm_128x64", 1),
])
@pytest.mark.parametrize("trans_b", [True, False])
def test_tc_u16_gemm_fp16_bf16_parity(
    blas_ctx: ChronoBLAS,
    dtype: str,
    tol: float,
    shape: tuple[int, int, int],
    algo: str,
    sk: int,
    trans_b: bool,
) -> None:
    m, k, n = shape
    rng = np.random.default_rng(300 + m + k + n + (1 if dtype == "bf16" else 0))
    a_f32 = (rng.standard_normal((m, k)) * 0.15).astype(np.float32)
    b_f32 = (rng.standard_normal((n, k) if trans_b else (k, n)) * 0.15).astype(np.float32)
    bias = (rng.standard_normal(n) * 0.05).astype(np.float32)
    res = (rng.standard_normal((m, n)) * 0.1).astype(np.float32)

    if dtype == "bf16":
        a_in = f32_to_bf16_u16(a_f32)
        b_in = f32_to_bf16_u16(b_f32)
        a_q = bf16_u16_to_f32(a_in)
        b_q = bf16_u16_to_f32(b_in)
    else:
        a_in = f32_to_f16_u16(a_f32).view(np.float16)
        b_in = f32_to_f16_u16(b_f32).view(np.float16)
        a_q = f16_u16_to_f32(a_in)
        b_q = f16_u16_to_f32(b_in)

    # Test both F32 output and TC output!
    got_f32 = blas_ctx.gemm_tc(
        a_in, b_in, bias=bias, residual=res, dtype=dtype, out_dtype="f32",
        alpha=1.0, beta=0.5, act="silu", trans_b=trans_b, algo=algo, split_k=sk,
    )
    ref = ref_gemm_f64(a_q, b_q, bias=bias, residual=res, alpha=1.0, beta=0.5, act="silu", trans_b=trans_b)
    err = _rel_l2(got_f32, ref)
    assert err <= tol, f"tc_u16 {dtype} {algo} shape={shape} tb={trans_b} rel_l2={err:.3e} > {tol}"

    # Verify RNE TC output writeback on a representative subset
    if m <= 197 and n <= 512:
        got_tc = blas_ctx.gemm_tc(
            a_in, b_in, bias=bias, dtype=dtype, out_dtype=dtype,
            trans_b=trans_b, algo=algo, split_k=sk,
        )
        got_tc_f32 = bf16_u16_to_f32(got_tc) if dtype == "bf16" else f16_u16_to_f32(got_tc)
        ref_no_res = ref_gemm_f64(a_q, b_q, bias=bias, trans_b=trans_b)
        assert _rel_l2(got_tc_f32, ref_no_res) <= tol


def test_skinny_tc_mixed_f32_activation_arena_slice(blas_ctx: ChronoBLAS) -> None:
    """Zero-copy ChronoArenaSlice mixed-precision decode: FP32 X @ FP16/BF16 W_tc^T."""
    rng = np.random.default_rng(909)
    m, k, n = 4, 512, 256
    x_f32 = (rng.standard_normal((m, k)) * 0.2).astype(np.float32)
    w_f16 = (rng.standard_normal((n, k)) * 0.2).astype(np.float16)
    b_f32 = (rng.standard_normal(n) * 0.1).astype(np.float32)

    blas_ctx.reset_arena()
    sx = blas_ctx.alloc_slice(x_f32.shape, np.float32)
    sw = blas_ctx.alloc_slice(w_f16.shape, np.uint16)
    sb = blas_ctx.alloc_slice(b_f32.shape, np.float32)
    blas_ctx.upload_pinned(x_f32, sx)
    blas_ctx.upload_pinned(w_f16.view(np.uint16), sw)
    blas_ctx.upload_pinned(b_f32, sb)
    sy = blas_ctx.gemm_tc(sx, sw, bias=sb, dtype="fp16", out_dtype="f32", trans_b=True, split_k=4)
    got = blas_ctx.download_pinned(sy)
    ref = ref_gemm_f64(x_f32, w_f16.astype(np.float32), bias=b_f32, trans_b=True)
    assert _rel_l2(got, ref) <= 1e-3


@pytest.mark.parametrize("shape", [(64, 256, 256), (197, 768, 1024), (73, 131, 99)])
def test_fused_swiglu_f32_and_tc_parity(blas_ctx: ChronoBLAS, shape: tuple[int, int, int]) -> None:
    m, k, n = shape
    rng = np.random.default_rng(500 + m + k + n)
    x = (rng.standard_normal((m, k)) * 0.15).astype(np.float32)
    wg = (rng.standard_normal((n, k)) * 0.15).astype(np.float32)
    wu = (rng.standard_normal((n, k)) * 0.15).astype(np.float32)
    bg = (rng.standard_normal(n) * 0.05).astype(np.float32)
    bu = (rng.standard_normal(n) * 0.05).astype(np.float32)

    ref_f32 = ref_swiglu_f64(x, wg, wu, bg, bu, trans_b=True)
    got_f32 = blas_ctx.fused_swiglu_f32(x, wg, wu, bg, bu, trans_b=True)
    assert _rel_l2(got_f32, ref_f32) <= 1e-5

    # FP16 SwiGLU
    x16, wg16, wu16 = x.astype(np.float16), wg.astype(np.float16), wu.astype(np.float16)
    ref_16 = ref_swiglu_f64(x16.astype(np.float32), wg16.astype(np.float32), wu16.astype(np.float32), bg, bu, trans_b=True)
    got_16 = blas_ctx.fused_swiglu_tc(x16, wg16, wu16, bg, bu, dtype="fp16", out_dtype="f32", trans_b=True)
    assert _rel_l2(got_16, ref_16) <= 1e-3

    # BF16 SwiGLU
    xbf, wgbf, wubf = f32_to_bf16_u16(x), f32_to_bf16_u16(wg), f32_to_bf16_u16(wu)
    ref_bf = ref_swiglu_f64(bf16_u16_to_f32(xbf), bf16_u16_to_f32(wgbf), bf16_u16_to_f32(wubf), bg, bu, trans_b=True)
    got_bf = blas_ctx.fused_swiglu_tc(xbf, wgbf, wubf, bg, bu, dtype="bf16", out_dtype="f32", trans_b=True)
    assert _rel_l2(got_bf, ref_bf) <= 5e-3


@pytest.mark.parametrize("dims,act", [
    ((512, 128, 256, 64), "silu"),
    ((37, 45, 131, 19), "gelu"),
    ((64, 64, 256, 128), "elu"),
    ((48, 64, 320, 32), "relu"),  # D_hid > 256 triggers seamless scratch fallback!
])
def test_persistent_mlp2_f32_parity(blas_ctx: ChronoBLAS, dims: tuple[int, int, int, int], act: str) -> None:
    m, d_in, d_hid, d_out = dims
    rng = np.random.default_rng(800 + m + d_hid)
    x = (rng.standard_normal((m, d_in)) * 0.2).astype(np.float32)
    w1 = (rng.standard_normal((d_hid, d_in)) * 0.2).astype(np.float32)
    b1 = (rng.standard_normal(d_hid) * 0.05).astype(np.float32)
    w2 = (rng.standard_normal((d_out, d_hid)) * 0.2).astype(np.float32)
    b2 = (rng.standard_normal(d_out) * 0.05).astype(np.float32)
    res = (rng.standard_normal((m, d_out)) * 0.1).astype(np.float32)

    got = blas_ctx.persistent_mlp2_f32(x, w1, b1, w2, b2, residual=res, beta=0.5, act=act)
    ref = ref_mlp2_f64(x, w1, b1, w2, b2, residual=res, beta=0.5, act=act)
    err = _rel_l2(got, ref)
    assert err <= 1e-5, f"mlp2 dims={dims} act={act} rel_l2={err:.3e}"


def test_autotune_shape_and_json_cache_roundtrip(blas_ctx: ChronoBLAS) -> None:
    res = blas_ctx.autotune_shape(32, 256, 512, dtype="fp32", trans_b=True, warmup=2, iters=4, save_cache=True)
    assert res["best_ms"] > 0.0
    assert res["tflops"] > 0.0
    assert blas_ctx.cache_path.exists()
    # Verify subsequent gemm call hits cached entry cleanly with exact parity
    rng = np.random.default_rng(42)
    a = (rng.standard_normal((32, 512)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((256, 512)) * 0.2).astype(np.float32)
    got = blas_ctx.gemm_f32(a, b, trans_b=True)
    ref = ref_gemm_f64(a, b, trans_b=True)
    assert _rel_l2(got, ref) <= 1e-5


# ---------------------------------------------------------------------------
# Regression tests for verifier findings (#455): NumPy staging, res_tc on the
# skinny/Split-K path, misaligned slices in the Split-K reduce, MLP2 OOM code.
# ---------------------------------------------------------------------------

from chrono_engine.ml_ops import ChronoArenaSlice  # noqa: E402


def _offset_slice(sl: ChronoArenaSlice, byte_off: int, shape: tuple[int, ...]) -> ChronoArenaSlice:
    dt = np.dtype(sl.dtype)
    nbytes = int(np.prod(shape)) * dt.itemsize
    assert byte_off + nbytes <= sl.nbytes
    return ChronoArenaSlice(ptr=sl.ptr + byte_off, nbytes=nbytes, shape=tuple(shape), dtype=dt)


@pytest.mark.parametrize("dtype,tol", [("fp16", 1e-3), ("bf16", 5e-3)])
@pytest.mark.parametrize("out_dtype", ["f32", "tc"])
@pytest.mark.parametrize("algo,sk", [("skinny_splitk", 1), ("skinny_splitk", 4), ("hgemm_128x64", 1)])
def test_gemm_tc_numpy_accum_residual_seeds_out(
    blas_ctx: ChronoBLAS, dtype: str, tol: float, out_dtype: str, algo: str, sk: int,
) -> None:
    """#455-1A.1: accum_residual=True must read the caller's `out` (not stale arena memory)."""
    rng = np.random.default_rng(4551)
    m, k, n = 12, 256, 132
    a32 = (rng.standard_normal((m, k)) * 0.2).astype(np.float32)
    b32 = (rng.standard_normal((n, k)) * 0.2).astype(np.float32)
    y0 = (rng.standard_normal((m, n)) * 0.3).astype(np.float32)
    if dtype == "bf16":
        a_in, b_in = f32_to_bf16_u16(a32), f32_to_bf16_u16(b32)
        a_q, b_q = bf16_u16_to_f32(a_in), bf16_u16_to_f32(b_in)
        y0_in = f32_to_bf16_u16(y0) if out_dtype == "tc" else y0
        y0_q = bf16_u16_to_f32(y0_in) if out_dtype == "tc" else y0
    else:
        a_in, b_in = a32.astype(np.float16), b32.astype(np.float16)
        a_q, b_q = a_in.astype(np.float32), b_in.astype(np.float32)
        y0_in = y0.astype(np.float16) if out_dtype == "tc" else y0
        y0_q = y0_in.astype(np.float32)
    od = dtype if out_dtype == "tc" else "f32"
    got = blas_ctx.gemm_tc(
        a_in, b_in, out=y0_in, beta=0.75, accum_residual=True, dtype=dtype, out_dtype=od,
        trans_b=True, algo=algo, split_k=sk,
    )
    got32 = (bf16_u16_to_f32(got) if dtype == "bf16" else f16_u16_to_f32(got)) if out_dtype == "tc" else got
    ref = ref_gemm_f64(a_q, b_q, residual=y0_q, beta=0.75, trans_b=True)
    err = _rel_l2(got32, ref)
    assert err <= tol, f"accum_residual {dtype}/{out_dtype}/{algo}/sk={sk} rel_l2={err:.3e}"


@pytest.mark.parametrize("dtype,tol", [("fp16", 1e-3), ("bf16", 5e-3)])
def test_gemm_tc_numpy_uint16_residual_decoded_not_int_cast(blas_ctx: ChronoBLAS, dtype: str, tol: float) -> None:
    """#455-1A.2: a uint16 FP16/BF16 residual must be decoded, not integer-cast to float32."""
    rng = np.random.default_rng(4552)
    m, k, n = 64, 192, 96
    a32 = (rng.standard_normal((m, k)) * 0.2).astype(np.float32)
    b32 = (rng.standard_normal((n, k)) * 0.2).astype(np.float32)
    r32 = (rng.standard_normal((m, n)) * 0.5).astype(np.float32)
    if dtype == "bf16":
        a_in, b_in, r_in = f32_to_bf16_u16(a32), f32_to_bf16_u16(b32), f32_to_bf16_u16(r32)
        a_q, b_q, r_q = bf16_u16_to_f32(a_in), bf16_u16_to_f32(b_in), bf16_u16_to_f32(r_in)
    else:
        a_in, b_in, r_in = f32_to_f16_u16(a32), f32_to_f16_u16(b32), f32_to_f16_u16(r32)
        a_q, b_q, r_q = f16_u16_to_f32(a_in), f16_u16_to_f32(b_in), f16_u16_to_f32(r_in)
    got = blas_ctx.gemm_tc(a_in, b_in, residual=r_in, beta=1.0, dtype=dtype, out_dtype="f32", trans_b=True)
    ref = ref_gemm_f64(a_q, b_q, residual=r_q, beta=1.0, trans_b=True)
    err = _rel_l2(got, ref)
    assert err <= tol, f"uint16 residual {dtype} rel_l2={err:.3e}"


@pytest.mark.parametrize("dtype,tol", [("fp16", 1e-3), ("bf16", 5e-3)])
@pytest.mark.parametrize("act_f32", [False, True])
@pytest.mark.parametrize("sk", [1, 4])
@pytest.mark.parametrize("n", [256, 131])
def test_skinny_tc_res_tc_device_residual_not_dropped(
    blas_ctx: ChronoBLAS, dtype: str, tol: float, act_f32: bool, sk: int, n: int,
) -> None:
    """#455-1B: FP16/BF16 device residual on the skinny/Split-K path must contribute beta*res_tc."""
    rng = np.random.default_rng(4553 + sk + n)
    m, k = 5, 512
    x32 = (rng.standard_normal((m, k)) * 0.2).astype(np.float32)
    w32 = (rng.standard_normal((n, k)) * 0.2).astype(np.float32)
    b32 = (rng.standard_normal(n) * 0.1).astype(np.float32)
    r32 = (rng.standard_normal((m, n)) * 0.5).astype(np.float32)
    if dtype == "bf16":
        to_u16, from_u16 = f32_to_bf16_u16, bf16_u16_to_f32
    else:
        to_u16, from_u16 = f32_to_f16_u16, f16_u16_to_f32
    x_u, w_u, r_u = to_u16(x32), to_u16(w32), to_u16(r32)
    blas_ctx.reset_arena()
    if act_f32:
        sx = blas_ctx.alloc_slice((m, k), np.float32)
        blas_ctx.upload_pinned(x32, sx)
        x_ref = x32
    else:
        sx = blas_ctx.alloc_slice((m, k), np.uint16)
        blas_ctx.upload_pinned(x_u, sx)
        x_ref = from_u16(x_u)
    sw = blas_ctx.alloc_slice((n, k), np.uint16)
    sb = blas_ctx.alloc_slice((n,), np.float32)
    sr = blas_ctx.alloc_slice((m, n), np.uint16)
    blas_ctx.upload_pinned(w_u, sw)
    blas_ctx.upload_pinned(b32, sb)
    blas_ctx.upload_pinned(r_u, sr)
    sy = blas_ctx.gemm_tc(
        sx, sw, bias=sb, residual=sr, beta=0.8, act="silu", dtype=dtype, out_dtype="f32",
        trans_b=True, algo="skinny_splitk", split_k=sk,
    )
    got = blas_ctx.download_pinned(sy)
    ref = ref_gemm_f64(x_ref, from_u16(w_u), bias=b32, residual=from_u16(r_u), beta=0.8, act="silu", trans_b=True)
    err = _rel_l2(got, ref)
    assert err <= tol, f"res_tc dropped? {dtype} act_f32={act_f32} sk={sk} n={n} rel_l2={err:.3e}"


@pytest.mark.parametrize("misalign", ["bias", "res", "out", "all"])
def test_splitk_reduce_misaligned_slices_scalar_fallback(blas_ctx: ChronoBLAS, misalign: str) -> None:
    """#455-1C: N % 4 == 0 but 4B-offset (non-16B) bias/res/out slices must take the scalar path."""
    rng = np.random.default_rng(4554)
    m, k, n = 6, 1024, 260
    a = (rng.standard_normal((m, k)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((n, k)) * 0.2).astype(np.float32)
    bias = (rng.standard_normal(n) * 0.1).astype(np.float32)
    res = (rng.standard_normal((m, n)) * 0.3).astype(np.float32)

    blas_ctx.reset_arena()
    sa = blas_ctx.alloc_slice((m, k), np.float32)
    sb = blas_ctx.alloc_slice((n, k), np.float32)
    raw_bias = blas_ctx.alloc_slice((n + 4,), np.float32)
    raw_res = blas_ctx.alloc_slice((m * n + 4,), np.float32)
    raw_out = blas_ctx.alloc_slice((m * n + 4,), np.float32)
    off_b = 4 if misalign in ("bias", "all") else 0
    off_r = 4 if misalign in ("res", "all") else 0
    off_o = 4 if misalign in ("out", "all") else 0
    s_bias = _offset_slice(raw_bias, off_b, (n,))
    s_res = _offset_slice(raw_res, off_r, (m, n))
    s_out = _offset_slice(raw_out, off_o, (m, n))
    blas_ctx.upload_pinned(a, sa)
    blas_ctx.upload_pinned(b, sb)
    blas_ctx.upload_pinned(bias, s_bias)
    blas_ctx.upload_pinned(res, s_res)
    blas_ctx.memset_zero(raw_out, sync=True)

    blas_ctx.gemm_f32(
        sa, sb, bias=s_bias, residual=s_res, out=s_out, alpha=1.0, beta=0.5, act="gelu",
        trans_b=True, algo="skinny_splitk", split_k=4,
    )
    got = blas_ctx.download_pinned(s_out)
    ref = ref_gemm_f64(a, b, bias=bias, residual=res, beta=0.5, act="gelu", trans_b=True)
    err = _rel_l2(got, ref)
    assert err <= 1e-5, f"misaligned {misalign} rel_l2={err:.3e}"

    # TC Split-K with a 2B-offset (non-8B) FP16 output slice
    w16 = b.astype(np.float16)
    sw16 = blas_ctx.alloc_slice((n, k), np.uint16)
    blas_ctx.upload_pinned(w16.view(np.uint16), sw16)
    raw_tc = blas_ctx.alloc_slice((m * n + 8,), np.uint16)
    s_tc = _offset_slice(raw_tc, 2, (m, n))
    blas_ctx.gemm_tc(
        sa, sw16, bias=s_bias, out=s_tc, dtype="fp16", out_dtype="fp16", trans_b=True,
        algo="skinny_splitk", split_k=4,
    )
    got16 = f16_u16_to_f32(blas_ctx.download_pinned(s_tc))
    ref16 = ref_gemm_f64(a, w16.astype(np.float32), bias=bias, trans_b=True)
    err16 = _rel_l2(got16, ref16)
    assert err16 <= 1e-3, f"misaligned tc out rel_l2={err16:.3e}"


@pytest.mark.parametrize("d_hid", [128, 320])
def test_persistent_mlp2_numpy_accum_residual_seeds_out(blas_ctx: ChronoBLAS, d_hid: int) -> None:
    """#455-1A.3: persistent_mlp2_f32(accum_residual=True, out=Y0) computes act2(... + beta*Y0)."""
    rng = np.random.default_rng(4555 + d_hid)
    m, d_in, d_out = 40, 64, 48
    x = (rng.standard_normal((m, d_in)) * 0.2).astype(np.float32)
    w1 = (rng.standard_normal((d_hid, d_in)) * 0.2).astype(np.float32)
    b1 = (rng.standard_normal(d_hid) * 0.05).astype(np.float32)
    w2 = (rng.standard_normal((d_out, d_hid)) * 0.2).astype(np.float32)
    b2 = (rng.standard_normal(d_out) * 0.05).astype(np.float32)
    y0 = (rng.standard_normal((m, d_out)) * 0.3).astype(np.float32)
    got = blas_ctx.persistent_mlp2_f32(x, w1, b1, w2, b2, out=y0, beta=0.6, act="silu", accum_residual=True)
    ref = ref_mlp2_f64(x, w1, b1, w2, b2, residual=y0, beta=0.6, act="silu")
    err = _rel_l2(got, ref)
    assert err <= 1e-5, f"mlp2 accum_residual d_hid={d_hid} rel_l2={err:.3e}"


def test_mlp2_scratch_oom_returns_error_code_in_source() -> None:
    """#455-1D: the D_hid > 256 scratch-OOM path must return -1 (never `false` == 0 == success)."""
    src = (Path(__file__).resolve().parents[1] / "chrono_engine" / "native" / "chrono_blas_host.hpp").read_text(
        encoding="utf-8"
    )
    start = src.index("HS_EXPORT int cblas_persistent_mlp2_f32(")
    end = src.index("HS_EXPORT int cblas_autotune_shape(")
    body = src[start:end]
    assert "return false;" not in body
    assert "if (!cblas_ensure_scratch(ctx, h_bytes)) return -1;" in body
