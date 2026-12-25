"""Comprehensive Unit & Live RX 6800S (`gfx1032`) Test Suite for `ptx_to_rdna2`.

License: MITNC-1.0 (ChronoEngine — https://github.com/phystools/ChronoEngine)

Verifies all clean-room NVIDIA PTX -> AMD RDNA2 Wave32 compiler fixes & features
(ZERO external compilers, ZERO graphics APIs, `amdhip64_6.dll` ONLY):
  - G11: Exact `div.u32` / `rem.u32` (`v_subrev_nc_u32` fix, no `v129` encoding!)
  - G2 : Signed `setp.*.{s32,s16}` (`v_cmp_*_i32_e64`) vs unsigned `u32`
  - G6 : O(N) per-loop-interval VGPR liveness recycling (prologue + loop-local)
  - G1 : Backward conditional loop branches (`@%p bra LOOP` / `@!%p bra LOOP`)
         with divergent Wave32 trip counts, nesting, and EXEC restoration
  - G5 : Lazy `lgkmcnt` batching across consecutive `ds_read` / `ds_write`
  - G4 : 2D & 3D grid/block (`block_size` tuple, auto-detected `tidig_comp_cnt`)
  - G7+: `and/or/xor.pred` (with `!%p`), `shr.s32`, `ld/st.global.{u8,b8,s8}`,
         `ld/st.global.v4.*` (`global_load/store_dwordx4` + 4x fallback),
         `ld/st.shared.v2.*` (`ds_read/write_b64` + 2x fallback),
         `sin/cos.approx.f32`, and `dot2.f32.f16` (`v_dot2c_f32_f16`).
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import struct
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

from audit_hsaco_spills import _extract_amdgpu_metadata, audit_hsaco  # noqa: E402
from chrono_engine.isa.amdgpu_asm import AmdgpuIsaRunner  # noqa: E402
from chrono_engine.isa.ptx_to_rdna2 import (  # noqa: E402
    _PtxToRdna2Lowerer,
    _compute_last_use,
    compile_ptx_to_rdna2_specs,
    parse_ptx_entries,
    translate_ptx_to_rdna2_hsaco,
)


def _try_open_gfx1032_runner() -> AmdgpuIsaRunner | None:
    try:
        runner = AmdgpuIsaRunner(target_arch="gfx1032")
    except Exception:
        return None
    if runner.arch_name != "gfx1032":
        runner.close()
        return None
    return runner


def _unpack_words(code: bytes) -> tuple[int, ...]:
    return struct.unpack(f"<{len(code) // 4}I", code)


def _audit_blob_zero_spill(tmp_path: Path, name: str, blob: bytes) -> dict:
    p = tmp_path / name
    p.write_bytes(blob)
    assert audit_hsaco(p, fail_on_spill=True, show_all=True) == 0
    meta = _extract_amdgpu_metadata(blob)
    for k in meta["amdhsa.kernels"]:
        assert k[".private_segment_fixed_size"] == 0
        assert k[".wavefront_size"] == 32
    return meta


# ---------------------------------------------------------------------------
# 1. G11: Exact `div.u32` / `rem.u32` (`v_subrev_nc_u32` fix)
# ---------------------------------------------------------------------------

def test_g11_div_rem_u32_exact_live_rx6800s(tmp_path: Path) -> None:
    """Verify G11 fix: `v_subrev_nc_u32` (not `v129`) & exact `div/rem.u32` on tough divisors."""
    ptx = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_div_rem_u32(
        .param .u64 p_a,
        .param .u64 p_b,
        .param .u64 p_q,
        .param .u64 p_r,
        .param .u32 p_n
    ) {
        .reg .pred %p<2>;
        .reg .u32 %r<10>;
        .reg .u64 %rd<12>;
        ld.param.u64 %rd0, [p_a];
        ld.param.u64 %rd1, [p_b];
        ld.param.u64 %rd2, [p_q];
        ld.param.u64 %rd3, [p_r];
        ld.param.u32 %r0, [p_n];
        mov.u32 %r1, %tid.x;
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mad.lo.u32 %r4, %r2, %r3, %r1;
        setp.ge.u32 %p0, %r4, %r0;
        @%p0 bra L_END;
        mul.wide.u32 %rd4, %r4, 4;
        add.u64 %rd5, %rd0, %rd4;
        add.u64 %rd6, %rd1, %rd4;
        ld.global.u32 %r5, [%rd5];
        ld.global.u32 %r6, [%rd6];
        div.u32 %r7, %r5, %r6;
        rem.u32 %r8, %r5, %r6;
        add.u64 %rd7, %rd2, %rd4;
        add.u64 %rd8, %rd3, %rd4;
        st.global.u32 [%rd7], %r7;
        st.global.u32 [%rd8], %r8;
    L_END:
        ret;
    }
    """
    specs = compile_ptx_to_rdna2_specs(ptx, block_size=256)
    words = _unpack_words(specs[0].code)
    # Must contain VOP2 op 39 (v_subrev_nc_u32: bits[31:25] == 39 -> 0x4E000000) with src0=imm_int(1)=129
    has_subrev_imm1 = any(((w >> 25) == 39) and ((w & 0x1FF) == 129) for w in words)
    # Must NOT contain buggy VOP2 op 38 (v_sub_nc_u32) with vsrc1==129!
    has_buggy_v129 = any(((w >> 25) == 38) and (((w >> 9) & 0xFF) == 129) for w in words)
    assert has_subrev_imm1, "Expected v_subrev_nc_u32 with imm_int(1)"
    assert not has_buggy_v129, "Buggy v_sub_nc_u32 encoding v129 detected!"

    blob = translate_ptx_to_rdna2_hsaco(ptx, arch="gfx1032", block_size=256)
    _audit_blob_zero_spill(tmp_path, "g11_div_rem.hsaco", blob)

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    # Construct 1024 adversarial test cases (incl. k*b - 1, k*b, k*b + 1 up to 2^24 - 1)
    divisors = [1, 2, 3, 5, 7, 11, 13, 17, 19, 31, 97, 255, 1000, 4093, 65537]
    a_list: list[int] = []
    b_list: list[int] = []
    for b in divisors:
        for a in (
            0,
            1,
            b - 1,
            b,
            b + 1,
            2 * b - 1,
            2 * b,
            max(0, (16777215 // b) * b - 1),
            (16777215 // b) * b,
            16777215,
        ):
            a_list.append(int(a))
            b_list.append(int(b))
    rng = np.random.default_rng(11)
    rem_n = 1024 - len(a_list)
    a_list.extend(rng.integers(0, (1 << 24), size=rem_n, dtype=np.uint32).tolist())
    b_list.extend(rng.integers(1, 50000, size=rem_n, dtype=np.uint32).tolist())
    a_arr = np.asarray(a_list[:1024], dtype=np.uint32)
    b_arr = np.asarray(b_list[:1024], dtype=np.uint32)

    with runner:
        mod = runner.load_hsaco_bytes(blob)
        fn = runner.get_function(mod, "ptx_div_rem_u32")
        da, db = runner.upload(a_arr), runner.upload(b_arr)
        dq, dr = runner.alloc_bytes(a_arr.nbytes), runner.alloc_bytes(a_arr.nbytes)
        runner.launch(fn, (4, 1, 1), (256, 1, 1), [da, db, dq, dr, ctypes.c_uint32(1024)])
        got_q = runner.download(dq, (1024,), np.uint32)
        got_r = runner.download(dr, (1024,), np.uint32)
        assert np.array_equal(got_q, a_arr // b_arr)
        assert np.array_equal(got_r, a_arr % b_arr)


# ---------------------------------------------------------------------------
# 2. G2: Signed `setp.*.{s32,s16}` (`v_cmp_*_i32_e64`)
# ---------------------------------------------------------------------------

def test_g2_signed_setp_s32_s16_live_rx6800s(tmp_path: Path) -> None:
    """Verify signed `.s32` & `.s16` comparisons dispatch to `v_cmp_*_i32_e64` and handle negatives."""
    ptx = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_signed_cmp_all(
        .param .u64 p_a,
        .param .u64 p_b,
        .param .u64 p_a16,
        .param .u64 p_b16,
        .param .u64 p_mask_out,
        .param .u32 p_n
    ) {
        .reg .pred %p<10>;
        .reg .s32 %r<16>;
        .reg .u64 %rd<16>;
        ld.param.u64 %rd0, [p_a];
        ld.param.u64 %rd1, [p_b];
        ld.param.u64 %rd2, [p_a16];
        ld.param.u64 %rd3, [p_b16];
        ld.param.u64 %rd4, [p_mask_out];
        ld.param.u32 %r0, [p_n];
        mov.u32 %r1, %tid.x;
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mad.lo.u32 %r4, %r2, %r3, %r1;
        setp.ge.u32 %p0, %r4, %r0;
        @%p0 bra L_DONE;

        mul.wide.u32 %rd5, %r4, 4;
        mul.wide.u32 %rd6, %r4, 2;
        add.u64 %rd7, %rd0, %rd5;
        add.u64 %rd8, %rd1, %rd5;
        ld.global.s32 %r5, [%rd7];
        ld.global.s32 %r6, [%rd8];

        // Pack 6 s32 cmp bits (bits 0..5) + 2 s16 cmp bits (bits 6..7) into %r10
        mov.u32 %r10, 0;
        setp.lt.s32 %p1, %r5, %r6;
        selp.u32 %r11, 1, 0, %p1;
        or.b32 %r10, %r10, %r11;

        setp.le.s32 %p2, %r5, %r6;
        selp.u32 %r11, 2, 0, %p2;
        or.b32 %r10, %r10, %r11;

        setp.eq.s32 %p3, %r5, %r6;
        selp.u32 %r11, 4, 0, %p3;
        or.b32 %r10, %r10, %r11;

        setp.ne.s32 %p4, %r5, %r6;
        selp.u32 %r11, 8, 0, %p4;
        or.b32 %r10, %r10, %r11;

        setp.gt.s32 %p5, %r5, %r6;
        selp.u32 %r11, 16, 0, %p5;
        or.b32 %r10, %r10, %r11;

        setp.ge.s32 %p6, %r5, %r6;
        selp.u32 %r11, 32, 0, %p6;
        or.b32 %r10, %r10, %r11;

        add.u64 %rd9, %rd2, %rd6;
        add.u64 %rd10, %rd3, %rd6;
        ld.global.s16 %r7, [%rd9];
        ld.global.s16 %r8, [%rd10];

        setp.lt.s16 %p7, %r7, %r8;
        selp.u32 %r11, 64, 0, %p7;
        or.b32 %r10, %r10, %r11;

        setp.ge.s16 %p8, %r7, %r8;
        selp.u32 %r11, 128, 0, %p8;
        or.b32 %r10, %r10, %r11;

        add.u64 %rd11, %rd4, %rd5;
        st.global.u32 [%rd11], %r10;
    L_DONE:
        ret;
    }
    """
    specs = compile_ptx_to_rdna2_specs(ptx, block_size=64)
    words = _unpack_words(specs[0].code)
    # Check VOP3 signed i32 comparison opcodes 0x081..0x086 are emitted (dw0 = (0x35<<26)|(op<<16)|...)
    vop3_ops = {(w >> 16) & 0x3FF for w in words if (w >> 26) == 0x35}
    for expected_op in (0x081, 0x082, 0x083, 0x084, 0x085, 0x086):
        assert expected_op in vop3_ops, f"Missing signed v_cmp_*_i32_e64 op {hex(expected_op)}"

    blob = translate_ptx_to_rdna2_hsaco(ptx, arch="gfx1032", block_size=64)
    _audit_blob_zero_spill(tmp_path, "g2_signed_cmp.hsaco", blob)

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    rng = np.random.default_rng(202)
    n = 256
    a32 = rng.integers(-1000, 1000, size=n, dtype=np.int32)
    b32 = rng.integers(-1000, 1000, size=n, dtype=np.int32)
    # Explicit edge pairs (negative vs positive, INT32_MIN/MAX, equal negatives)
    edge_a = [-2147483648, -1, -5, 0, 5, 2147483647, -10, -10]
    edge_b = [2147483647, 1, 5, -1, -5, -2147483648, -10, -20]
    a32[: len(edge_a)] = edge_a
    b32[: len(edge_b)] = edge_b

    a16 = rng.integers(-32768, 32768, size=n, dtype=np.int16)
    b16 = rng.integers(-32768, 32768, size=n, dtype=np.int16)
    a16[:4] = np.array([-32768, -1, 0, 32767], dtype=np.int16)
    b16[:4] = np.array([32767, 0, -1, -32768], dtype=np.int16)

    ref = (
        ((a32 < b32).astype(np.uint32) << 0)
        | ((a32 <= b32).astype(np.uint32) << 1)
        | ((a32 == b32).astype(np.uint32) << 2)
        | ((a32 != b32).astype(np.uint32) << 3)
        | ((a32 > b32).astype(np.uint32) << 4)
        | ((a32 >= b32).astype(np.uint32) << 5)
        | ((a16 < b16).astype(np.uint32) << 6)
        | ((a16 >= b16).astype(np.uint32) << 7)
    )

    with runner:
        mod = runner.load_hsaco_bytes(blob)
        fn = runner.get_function(mod, "ptx_signed_cmp_all")
        da, db = runner.upload(a32), runner.upload(b32)
        da16, db16 = runner.upload(a16), runner.upload(b16)
        dout = runner.alloc_bytes(n * 4)
        runner.launch(fn, (4, 1, 1), (64, 1, 1), [da, db, da16, db16, dout, ctypes.c_uint32(n)])
        got = runner.download(dout, (n,), np.uint32)
        assert np.array_equal(got, ref)


# ---------------------------------------------------------------------------
# 3. G1: Backward Conditional Loops & Divergent Wave32 Trip Counts
# ---------------------------------------------------------------------------

def test_g1_backward_cond_loops_and_divergent_trips_live_rx6800s(tmp_path: Path) -> None:
    """Verify `@%p bra LOOP`, `@!%p bra LOOP`, nested divergent loops, and while-break loops LIVE."""
    ptx = """
    .version 8.0
    .target sm_80
    .address_size 64

    // 1. Do-while `@%p bra LOOP` with divergent trip counts + post-loop EXEC restore check
    .visible .entry ptx_loop_pos_pred(
        .param .u64 p_trips,
        .param .u64 p_out,
        .param .u32 p_n
    ) {
        .reg .pred %p<4>;
        .reg .s32 %r<10>;
        .reg .u64 %rd<8>;
        ld.param.u64 %rd0, [p_trips];
        ld.param.u64 %rd1, [p_out];
        ld.param.u32 %r0, [p_n];
        mov.u32 %r1, %tid.x;
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mad.lo.u32 %r4, %r2, %r3, %r1;
        setp.ge.u32 %p0, %r4, %r0;
        @%p0 bra L_END1;

        mul.wide.u32 %rd2, %r4, 4;
        add.u64 %rd3, %rd0, %rd2;
        ld.global.s32 %r5, [%rd3];   // trip >= 1
        mov.s32 %r6, 0;              // i = 0
        mov.s32 %r7, 0;              // acc = 0
    L_LOOP1:
        add.s32 %r6, %r6, 1;
        add.s32 %r7, %r7, %r6;       // acc += i (sum 1..trip)
        setp.lt.s32 %p1, %r6, %r5;
        @%p1 bra L_LOOP1;

        // Post-loop EXEC MUST be restored for ALL lanes (even lanes that exited on iter 1!)
        add.s32 %r7, %r7, 1000;
        add.u64 %rd4, %rd1, %rd2;
        st.global.s32 [%rd4], %r7;
    L_END1:
        ret;
    }

    // 2. Negated predicate `@!%p_done bra LOOP` + nested inner conditional loop
    .visible .entry ptx_loop_neg_and_nested(
        .param .u64 p_outer,
        .param .u64 p_inner,
        .param .u64 p_out,
        .param .u32 p_n
    ) {
        .reg .pred %p<4>;
        .reg .s32 %r<14>;
        .reg .u64 %rd<10>;
        ld.param.u64 %rd0, [p_outer];
        ld.param.u64 %rd1, [p_inner];
        ld.param.u64 %rd2, [p_out];
        ld.param.u32 %r0, [p_n];
        mov.u32 %r1, %tid.x;
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mad.lo.u32 %r4, %r2, %r3, %r1;
        setp.ge.u32 %p0, %r4, %r0;
        @%p0 bra L_END2;

        mul.wide.u32 %rd3, %r4, 4;
        add.u64 %rd4, %rd0, %rd3;
        add.u64 %rd5, %rd1, %rd3;
        ld.global.s32 %r5, [%rd4];   // outer_n >= 1
        ld.global.s32 %r6, [%rd5];   // inner_n >= 1
        mov.s32 %r7, 0;              // oi = 0
        mov.s32 %r8, 0;              // acc = 0
    L_OUTER:
        mov.s32 %r9, 0;              // ii = 0
    L_INNER:
        add.s32 %r8, %r8, 1;
        add.s32 %r9, %r9, 1;
        setp.ge.s32 %p1, %r9, %r6;
        @!%p1 bra L_INNER;

        add.s32 %r7, %r7, 1;
        setp.ge.s32 %p2, %r7, %r5;
        @!%p2 bra L_OUTER;

        add.u64 %rd6, %rd2, %rd3;
        st.global.s32 [%rd6], %r8;
    L_END2:
        ret;
    }

    // 3. While-loop with forward conditional break (handles 0-trip lanes cleanly!)
    .visible .entry ptx_while_zero_trip(
        .param .u64 p_trips,
        .param .u64 p_out,
        .param .u32 p_n
    ) {
        .reg .pred %p<4>;
        .reg .s32 %r<10>;
        .reg .u64 %rd<8>;
        ld.param.u64 %rd0, [p_trips];
        ld.param.u64 %rd1, [p_out];
        ld.param.u32 %r0, [p_n];
        mov.u32 %r1, %tid.x;
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mad.lo.u32 %r4, %r2, %r3, %r1;
        setp.ge.u32 %p0, %r4, %r0;
        @%p0 bra L_END3;

        mul.wide.u32 %rd2, %r4, 4;
        add.u64 %rd3, %rd0, %rd2;
        ld.global.s32 %r5, [%rd3];   // trip >= 0 (includes 0!)
        mov.s32 %r6, 0;
        mov.s32 %r7, 7;              // base = 7
    L_WHILE:
        setp.ge.s32 %p1, %r6, %r5;
        @%p1 bra L_AFTER_WHILE;
        add.s32 %r6, %r6, 1;
        add.s32 %r7, %r7, %r6;
        bra L_WHILE;
    L_AFTER_WHILE:
        add.u64 %rd4, %rd1, %rd2;
        st.global.s32 [%rd4], %r7;
    L_END3:
        ret;
    }
    """
    specs = compile_ptx_to_rdna2_specs(ptx, block_size=64)
    assert len(specs) == 3
    # Verify `s_cbranch_execnz` (SOPP op 9 -> upper 16 bits == 0xBF89) is emitted for G1 loops!
    for spec in specs[:2]:
        words = _unpack_words(spec.code)
        assert any((w >> 16) == 0xBF89 for w in words), f"{spec.name} missing s_cbranch_execnz"

    blob = translate_ptx_to_rdna2_hsaco(ptx, arch="gfx1032", block_size=64)
    _audit_blob_zero_spill(tmp_path, "g1_loops.hsaco", blob)

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    rng = np.random.default_rng(101)
    n = 128
    trips1 = rng.integers(1, 35, size=n, dtype=np.int32)
    trips1[0] = 1
    trips1[1] = 32
    trips1[31] = 1
    outer = rng.integers(1, 9, size=n, dtype=np.int32)
    inner = rng.integers(1, 9, size=n, dtype=np.int32)
    trips3 = rng.integers(0, 20, size=n, dtype=np.int32)
    trips3[0::4] = 0  # Divergent zero-trip lanes mixed inside every Wave32!

    with runner:
        mod = runner.load_hsaco_bytes(blob)
        # 1. Pos-pred do-while
        dt1 = runner.upload(trips1)
        do1 = runner.alloc_bytes(n * 4)
        runner.launch(runner.get_function(mod, "ptx_loop_pos_pred"), (2, 1, 1), (64, 1, 1), [dt1, do1, ctypes.c_uint32(n)])
        got1 = runner.download(do1, (n,), np.int32)
        ref1 = (trips1 * (trips1 + 1)) // 2 + 1000
        assert np.array_equal(got1, ref1)

        # 2. Neg-pred nested loop
        dou, din = runner.upload(outer), runner.upload(inner)
        do2 = runner.alloc_bytes(n * 4)
        runner.launch(
            runner.get_function(mod, "ptx_loop_neg_and_nested"),
            (2, 1, 1),
            (64, 1, 1),
            [dou, din, do2, ctypes.c_uint32(n)],
        )
        got2 = runner.download(do2, (n,), np.int32)
        assert np.array_equal(got2, outer * inner)

        # 3. While-loop with 0-trip divergent lanes
        dt3 = runner.upload(trips3)
        do3 = runner.alloc_bytes(n * 4)
        runner.launch(
            runner.get_function(mod, "ptx_while_zero_trip"),
            (2, 1, 1),
            (64, 1, 1),
            [dt3, do3, ctypes.c_uint32(n)],
        )
        got3 = runner.download(do3, (n,), np.int32)
        ref3 = 7 + (trips3 * (trips3 + 1)) // 2
        assert np.array_equal(got3, ref3)


# ---------------------------------------------------------------------------
# 4. G5: Lazy `lgkmcnt` Batching & `ds_read_b64` / `ds_write_b64`
# ---------------------------------------------------------------------------

def test_g5_lazy_lgkmcnt_batching_and_ds_b64_live_rx6800s(tmp_path: Path) -> None:
    """Verify lazy `lgkmcnt` batches consecutive LDS ops and `ld/st.shared.v2` emits `ds_read/write_b64`."""
    # Kernel A: 4 consecutive st.shared -> bar.sync -> 4 consecutive ld.shared -> 4 FMAs
    ptx_batch = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_lds_batched4(
        .param .u64 p_in,
        .param .u64 p_out
    ) {
        .shared .align 8 .f32 smem[128];
        .reg .u32 %r<8>;
        .reg .u64 %rd<8>;
        .reg .f32 %f<12>;
        ld.param.u64 %rd0, [p_in];
        ld.param.u64 %rd1, [p_out];
        mov.u32 %r0, %tid.x;
        shl.b32 %r1, %r0, 4;        // tid * 16 bytes (4 floats)
        cvt.u64.u32 %rd2, %r1;
        add.u64 %rd3, %rd0, %rd2;
        ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];
        mov.u32 %r2, smem;
        add.u32 %r2, %r2, %r1;
        // 4 consecutive st.shared: MUST batch with ZERO lgkmcnt waits between them!
        st.shared.f32 [%r2], %f0;
        st.shared.f32 [%r2 + 4], %f1;
        st.shared.f32 [%r2 + 8], %f2;
        st.shared.f32 [%r2 + 12], %f3;
        bar.sync 0;
        // Read partner lane's 4 floats in 4 consecutive ld.shared (ZERO lgkmcnt waits between them!)
        xor.b32 %r3, %r0, 1;
        shl.b32 %r4, %r3, 4;
        mov.u32 %r5, smem;
        add.u32 %r5, %r5, %r4;
        ld.shared.f32 %f4, [%r5];
        ld.shared.f32 %f5, [%r5 + 4];
        ld.shared.f32 %f6, [%r5 + 8];
        ld.shared.f32 %f7, [%r5 + 12];
        // First FMA triggers ONE single lgkmcnt(0) for all 4 reads!
        add.f32 %f8, %f4, %f5;
        add.f32 %f9, %f6, %f7;
        add.f32 %f10, %f8, %f9;
        shl.b32 %r6, %r0, 2;
        cvt.u64.u32 %rd4, %r6;
        add.u64 %rd5, %rd1, %rd4;
        st.global.f32 [%rd5], %f10;
        ret;
    }
    """

    # Kernel B: `ld/st.shared.v2.f32` (both 2-aligned contiguous `ds_read/write_b64` & non-contiguous fallback)
    ptx_ds64 = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_lds_b64_and_fallback(
        .param .u64 p_in,
        .param .u64 p_out_aligned,
        .param .u64 p_out_fallback
    ) {
        .shared .align 8 .f32 sbuf[64];
        .reg .u32 %r<8>;
        .reg .u64 %rd<10>;
        .reg .f32 %f<10>;
        ld.param.u64 %rd0, [p_in];
        ld.param.u64 %rd1, [p_out_aligned];
        ld.param.u64 %rd2, [p_out_fallback];
        mov.u32 %r0, %tid.x;
        shl.b32 %r1, %r0, 3;         // tid * 8 bytes (2 floats, 8-byte aligned!)
        cvt.u64.u32 %rd3, %r1;
        add.u64 %rd4, %rd0, %rd3;
        ld.global.v2.f32 {%f0, %f1}, [%rd4];   // allocates 2-aligned contiguous pair!
        mov.u32 %r2, sbuf;
        add.u32 %r2, %r2, %r1;
        st.shared.v2.f32 [%r2], {%f0, %f1};    // emits ds_write_b64!
        bar.sync 0;
        xor.b32 %r3, %r0, 31;
        shl.b32 %r4, %r3, 3;
        mov.u32 %r5, sbuf;
        add.u32 %r5, %r5, %r4;
        ld.shared.v2.f32 {%f2, %f3}, [%r5];    // emits ds_read_b64!
        add.u64 %rd5, %rd1, %rd3;
        st.global.v2.f32 [%rd5], {%f2, %f3};

        // Non-contiguous / reversed pair order triggers 2x lazy ds_write_b32 / ds_read_b32 fallback
        bar.sync 0;
        st.shared.v2.f32 [%r2], {%f3, %f2};
        // Immediate LDS RAW (same lane st.shared -> ld.shared without bar.sync!)
        ld.shared.v2.f32 {%f4, %f5}, [%r2];
        add.u64 %rd6, %rd2, %rd3;
        st.global.v2.f32 [%rd6], {%f4, %f5};
        ret;
    }
    """

    spec_batch = compile_ptx_to_rdna2_specs(ptx_batch, block_size=32)[0]
    words_batch = _unpack_words(spec_batch.code)
    # Exact RDNA2 encoding of `s_waitcnt lgkmcnt(0)` is 0xBF8CC07F
    lgkm_waits = sum(1 for w in words_batch if w == 0xBF8CC07F)
    # 1 kernarg prologue + 1 before bar.sync + 1 before first add.f32 = 3 (vs 9 without G5 batching!)
    assert lgkm_waits <= 3, f"Expected <= 3 lgkmcnt(0) waits with lazy batching, got {lgkm_waits}"

    spec_ds64 = compile_ptx_to_rdna2_specs(ptx_ds64, block_size=32)[0]
    words_ds64 = _unpack_words(spec_ds64.code)
    has_ds_write_b64 = any((w & 0xFFFF0000) == 0xD9340000 for w in words_ds64)
    has_ds_read_b64 = any((w & 0xFFFF0000) == 0xD9D80000 for w in words_ds64)
    assert has_ds_write_b64, "Expected ds_write_b64 (0xD934....) for aligned contiguous st.shared.v2"
    assert has_ds_read_b64, "Expected ds_read_b64 (0xD9D8....) for aligned contiguous ld.shared.v2"

    blob_batch = translate_ptx_to_rdna2_hsaco(ptx_batch, arch="gfx1032", block_size=32)
    blob_ds64 = translate_ptx_to_rdna2_hsaco(ptx_ds64, arch="gfx1032", block_size=32)
    _audit_blob_zero_spill(tmp_path, "g5_batch.hsaco", blob_batch)
    _audit_blob_zero_spill(tmp_path, "g5_ds64.hsaco", blob_ds64)

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    rng = np.random.default_rng(505)
    with runner:
        # 1. Batched 4x st.shared / 4x ld.shared
        x128 = rng.standard_normal((32, 4)).astype(np.float32)
        mod_b = runner.load_hsaco_bytes(blob_batch)
        dx = runner.upload(x128)
        dy = runner.alloc_bytes(32 * 4)
        runner.launch(runner.get_function(mod_b, "ptx_lds_batched4"), (1, 1, 1), (32, 1, 1), [dx, dy])
        got_b = runner.download(dy, (32,), np.float32)
        partner = x128[np.arange(32) ^ 1]
        ref_b = (partner[:, 0] + partner[:, 1]) + (partner[:, 2] + partner[:, 3])
        assert float(np.max(np.abs(got_b - ref_b))) < 1e-6

        # 2. ds_write_b64 / ds_read_b64 + non-contiguous fallback + immediate LDS RAW
        x64 = rng.standard_normal((32, 2)).astype(np.float32)
        mod_64 = runner.load_hsaco_bytes(blob_ds64)
        dx64 = runner.upload(x64)
        do_al = runner.alloc_bytes(x64.nbytes)
        do_fb = runner.alloc_bytes(x64.nbytes)
        runner.launch(
            runner.get_function(mod_64, "ptx_lds_b64_and_fallback"),
            (1, 1, 1),
            (32, 1, 1),
            [dx64, do_al, do_fb],
        )
        got_al = runner.download(do_al, (32, 2), np.float32)
        got_fb = runner.download(do_fb, (32, 2), np.float32)
        ref_al = x64[::-1]
        ref_fb = ref_al[:, ::-1]
        assert np.array_equal(got_al, ref_al)
        assert np.array_equal(got_fb, ref_fb)


# ---------------------------------------------------------------------------
# 5. G4: 2D/3D Grid & Block (Matrix Transpose + 3D Volume Indexing)
# ---------------------------------------------------------------------------

def test_g4_2d_3d_grid_block_transpose_and_3d_indexing_live_rx6800s(tmp_path: Path) -> None:
    """Verify 2D tiled matrix transpose (`block=(16,16,1)`) & 3D indexing (`block=(4,4,4)`) LIVE."""
    ptx_2d_transpose = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_transpose_2d(
        .param .u64 p_in,
        .param .u64 p_out,
        .param .u32 p_M,
        .param .u32 p_N
    ) {
        .shared .align 4 .f32 tile[256];
        .reg .pred %p<4>;
        .reg .u32 %r<16>;
        .reg .u64 %rd<10>;
        .reg .f32 %f<4>;

        ld.param.u64 %rd0, [p_in];
        ld.param.u64 %rd1, [p_out];
        ld.param.u32 %r0, [p_M];
        ld.param.u32 %r1, [p_N];

        mov.u32 %r2, %tid.x;
        mov.u32 %r3, %tid.y;
        mov.u32 %r4, %ctaid.x;
        mov.u32 %r5, %ctaid.y;
        mov.u32 %r6, %ntid.x;
        mov.u32 %r7, %ntid.y;

        // Input coordinates: col = bx*ntid.x + tx, row = by*ntid.y + ty
        mad.lo.u32 %r8, %r4, %r6, %r2;
        mad.lo.u32 %r9, %r5, %r7, %r3;
        setp.lt.u32 %p0, %r9, %r0;
        setp.lt.u32 %p1, %r8, %r1;
        and.pred %p2, %p0, %p1;
        @!%p2 bra L_AFTER_LOAD;
        mad.lo.u32 %r10, %r9, %r1, %r8;
        mul.wide.u32 %rd2, %r10, 4;
        add.u64 %rd3, %rd0, %rd2;
        ld.global.f32 %f0, [%rd3];
        // Write tile[ty * 16 + tx]
        shl.b32 %r11, %r3, 4;
        add.u32 %r11, %r11, %r2;
        shl.b32 %r11, %r11, 2;
        st.shared.f32 [tile + %r11], %f0;
    L_AFTER_LOAD:
        bar.sync 0;

        // Output coordinates (transposed block): out_col = by*16 + tx, out_row = bx*16 + ty
        mad.lo.u32 %r12, %r5, %r7, %r2;
        mad.lo.u32 %r13, %r4, %r6, %r3;
        setp.lt.u32 %p0, %r13, %r1;
        setp.lt.u32 %p1, %r12, %r0;
        and.pred %p2, %p0, %p1;
        @!%p2 bra L_DONE;
        // Read tile[tx * 16 + ty]
        shl.b32 %r14, %r2, 4;
        add.u32 %r14, %r14, %r3;
        shl.b32 %r14, %r14, 2;
        ld.shared.f32 %f1, [tile + %r14];
        mad.lo.u32 %r15, %r13, %r0, %r12;
        mul.wide.u32 %rd4, %r15, 4;
        add.u64 %rd5, %rd1, %rd4;
        st.global.f32 [%rd5], %f1;
    L_DONE:
        ret;
    }
    """

    ptx_3d_index = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_index_3d(
        .param .u64 p_out,
        .param .u32 p_X,
        .param .u32 p_Y
    ) {
        .reg .u32 %r<20>;
        .reg .u64 %rd<6>;
        ld.param.u64 %rd0, [p_out];
        ld.param.u32 %r0, [p_X];
        ld.param.u32 %r1, [p_Y];

        mov.u32 %r2, %tid.x;
        mov.u32 %r3, %tid.y;
        mov.u32 %r4, %tid.z;
        mov.u32 %r5, %ctaid.x;
        mov.u32 %r6, %ctaid.y;
        mov.u32 %r7, %ctaid.z;
        mov.u32 %r8, %ntid.x;
        mov.u32 %r9, %ntid.y;
        mov.u32 %r10, %ntid.z;

        mad.lo.u32 %r11, %r5, %r8, %r2;   // gx
        mad.lo.u32 %r12, %r6, %r9, %r3;   // gy
        mad.lo.u32 %r13, %r7, %r10, %r4;  // gz

        // linear idx = (gz * Y + gy) * X + gx
        mad.lo.u32 %r14, %r13, %r1, %r12;
        mad.lo.u32 %r15, %r14, %r0, %r11;

        // value = gz * 10000 + gy * 100 + gx
        mul.lo.u32 %r16, %r13, 10000;
        mul.lo.u32 %r17, %r12, 100;
        add.u32 %r16, %r16, %r17;
        add.u32 %r16, %r16, %r11;

        mul.wide.u32 %rd1, %r15, 4;
        add.u64 %rd2, %rd0, %rd1;
        st.global.u32 [%rd2], %r16;
        ret;
    }
    """

    spec_2d = compile_ptx_to_rdna2_specs(ptx_2d_transpose, block_size=(16, 16, 1))[0]
    assert spec_2d.tidig_comp_cnt == 1
    assert spec_2d.enable_workgroup_id_y is True
    assert spec_2d.enable_workgroup_id_z is False
    assert spec_2d.max_flat_workgroup_size == 256

    spec_3d = compile_ptx_to_rdna2_specs(ptx_3d_index, block_size=(4, 4, 4))[0]
    assert spec_3d.tidig_comp_cnt == 2
    assert spec_3d.enable_workgroup_id_y is True
    assert spec_3d.enable_workgroup_id_z is True
    assert spec_3d.max_flat_workgroup_size == 64

    blob_2d = translate_ptx_to_rdna2_hsaco(ptx_2d_transpose, arch="gfx1032", block_size=(16, 16, 1))
    blob_3d = translate_ptx_to_rdna2_hsaco(ptx_3d_index, arch="gfx1032", block_size=(4, 4, 4))
    _audit_blob_zero_spill(tmp_path, "g4_2d_transpose.hsaco", blob_2d)
    _audit_blob_zero_spill(tmp_path, "g4_3d_index.hsaco", blob_3d)

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    rng = np.random.default_rng(404)
    with runner:
        # 1. 2D matrix transpose (non-multiple-of-16 shape M=45, N=61!)
        M, N = 45, 61
        mat = rng.standard_normal((M, N)).astype(np.float32)
        mod2 = runner.load_hsaco_bytes(blob_2d)
        dm = runner.upload(mat)
        do = runner.alloc_bytes(mat.nbytes)
        runner.launch(
            runner.get_function(mod2, "ptx_transpose_2d"),
            grid=((N + 15) // 16, (M + 15) // 16, 1),
            block=(16, 16, 1),
            args=[dm, do, ctypes.c_uint32(M), ctypes.c_uint32(N)],
        )
        got_t = runner.download(do, (N, M), np.float32)
        assert np.array_equal(got_t, mat.T)

        # 2. 3D volume indexing (X=8, Y=8, Z=8 with block=(4,4,4), grid=(2,2,2))
        X, Y, Z = 8, 8, 8
        mod3 = runner.load_hsaco_bytes(blob_3d)
        do3 = runner.alloc_bytes(X * Y * Z * 4)
        runner.launch(
            runner.get_function(mod3, "ptx_index_3d"),
            grid=(2, 2, 2),
            block=(4, 4, 4),
            args=[do3, ctypes.c_uint32(X), ctypes.c_uint32(Y)],
        )
        got_3d = runner.download(do3, (Z, Y, X), np.uint32)
        zz, yy, xx = np.meshgrid(
            np.arange(Z, dtype=np.uint32),
            np.arange(Y, dtype=np.uint32),
            np.arange(X, dtype=np.uint32),
            indexing="ij",
        )
        ref_3d = zz * 10000 + yy * 100 + xx
        assert np.array_equal(got_3d, ref_3d)


# ---------------------------------------------------------------------------
# 6. G7 & Extra ML/General Ops (`pred`, `shr.s32`, `u8/s8`, `v4`, `sin/cos`, `dot2`)
# ---------------------------------------------------------------------------

def test_g7_pred_shr_s32_bytes_v4_sincos_dot2_live_rx6800s(tmp_path: Path) -> None:
    """Verify `and/or/xor.pred`, `shr.s32`, `u8/s8`, `v4`, `sin/cos`, and `dot2.f32.f16` LIVE."""
    ptx = """
    .version 8.0
    .target sm_80
    .address_size 64

    // 1. Predicate logic (`and/or/xor.pred` with `!%p`) + `shr.s32` + `ld/st.global.{u8,s8}`
    .visible .entry ptx_pred_shr_bytes(
        .param .u64 p_s32_in,
        .param .u64 p_u8_in,
        .param .u64 p_s8_in,
        .param .u64 p_pred_out,
        .param .u64 p_shr_out,
        .param .u64 p_u8_out,
        .param .u64 p_s8_i32_out,
        .param .u32 p_n
    ) {
        .reg .pred %p<10>;
        .reg .s32 %r<16>;
        .reg .u64 %rd<18>;
        ld.param.u64 %rd0, [p_s32_in];
        ld.param.u64 %rd1, [p_u8_in];
        ld.param.u64 %rd2, [p_s8_in];
        ld.param.u64 %rd3, [p_pred_out];
        ld.param.u64 %rd4, [p_shr_out];
        ld.param.u64 %rd5, [p_u8_out];
        ld.param.u64 %rd6, [p_s8_i32_out];
        ld.param.u32 %r0, [p_n];

        mov.u32 %r1, %tid.x;
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mad.lo.u32 %r4, %r2, %r3, %r1;
        setp.ge.u32 %p0, %r4, %r0;
        @%p0 bra L_END_A;

        mul.wide.u32 %rd7, %r4, 4;
        cvt.u64.u32 %rd8, %r4;

        add.u64 %rd9, %rd0, %rd7;
        ld.global.s32 %r5, [%rd9];
        // Arithmetic right shift by 3
        shr.s32 %r6, %r5, 3;
        add.u64 %rd10, %rd4, %rd7;
        st.global.s32 [%rd10], %r6;

        // Predicate logic: pA = (x >= -10), pB = (x <= 10)
        setp.ge.s32 %p1, %r5, -10;
        setp.le.s32 %p2, %r5, 10;
        and.pred %p3, %p1, %p2;        // in [-10, 10]
        and.pred %p4, %p1, !%p2;       // x > 10
        or.pred  %p5, !%p1, !%p2;      // outside [-10, 10]
        xor.pred %p6, %p1, %p2;        // x < -10 or x > 10

        mov.u32 %r7, 0;
        selp.u32 %r8, 1, 0, %p3;
        or.b32 %r7, %r7, %r8;
        selp.u32 %r8, 2, 0, %p4;
        or.b32 %r7, %r7, %r8;
        selp.u32 %r8, 4, 0, %p5;
        or.b32 %r7, %r7, %r8;
        selp.u32 %r8, 8, 0, %p6;
        or.b32 %r7, %r7, %r8;
        add.u64 %rd11, %rd3, %rd7;
        st.global.u32 [%rd11], %r7;

        // u8 load -> xor 0x5A -> store byte; s8 load -> sign-extended i32 store
        add.u64 %rd12, %rd1, %rd8;
        ld.global.u8 %r9, [%rd12];
        xor.b32 %r9, %r9, 0x5a;
        add.u64 %rd13, %rd5, %rd8;
        st.global.u8 [%rd13], %r9;

        add.u64 %rd14, %rd2, %rd8;
        ld.global.s8 %r10, [%rd14];
        add.u64 %rd15, %rd6, %rd7;
        st.global.s32 [%rd15], %r10;
    L_END_A:
        ret;
    }

    // 2. `ld/st.global.v4.f32` (4-aligned dwordx4 fast path + non-contiguous 4x fallback)
    .visible .entry ptx_global_v4_ops(
        .param .u64 p_in,
        .param .u64 p_out_fast,
        .param .u64 p_out_swiz,
        .param .u32 p_nv4
    ) {
        .reg .pred %p<2>;
        .reg .u32 %r<6>;
        .reg .u64 %rd<10>;
        .reg .f32 %f<8>;
        ld.param.u64 %rd0, [p_in];
        ld.param.u64 %rd1, [p_out_fast];
        ld.param.u64 %rd2, [p_out_swiz];
        ld.param.u32 %r0, [p_nv4];
        mov.u32 %r1, %tid.x;
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mad.lo.u32 %r4, %r2, %r3, %r1;
        setp.ge.u32 %p0, %r4, %r0;
        @%p0 bra L_END_V4;

        mul.wide.u32 %rd3, %r4, 16;
        add.u64 %rd4, %rd0, %rd3;
        ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
        add.f32 %f0, %f0, 1.0;
        add.f32 %f1, %f1, 2.0;
        add.f32 %f2, %f2, 3.0;
        add.f32 %f3, %f3, 4.0;
        add.u64 %rd5, %rd1, %rd3;
        st.global.v4.f32 [%rd5], {%f0, %f1, %f2, %f3};   // single global_store_dwordx4!
        add.u64 %rd6, %rd2, %rd3;
        st.global.v4.f32 [%rd6], {%f3, %f2, %f1, %f0};   // non-contiguous fallback (4x dword)!
    L_END_V4:
        ret;
    }

    // 3. `sin.approx.f32` & `cos.approx.f32` + `dot2.f32.f16` (both 3-op and 4-op forms!)
    .visible .entry ptx_sincos_and_dot2(
        .param .u64 p_rad,
        .param .u64 p_sin_out,
        .param .u64 p_cos_out,
        .param .u64 p_a16x2,
        .param .u64 p_b16x2,
        .param .u64 p_dot_out,
        .param .u32 p_n
    ) {
        .reg .pred %p<2>;
        .reg .u32 %r<10>;
        .reg .u64 %rd<16>;
        .reg .f32 %f<8>;
        ld.param.u64 %rd0, [p_rad];
        ld.param.u64 %rd1, [p_sin_out];
        ld.param.u64 %rd2, [p_cos_out];
        ld.param.u64 %rd3, [p_a16x2];
        ld.param.u64 %rd4, [p_b16x2];
        ld.param.u64 %rd5, [p_dot_out];
        ld.param.u32 %r0, [p_n];
        mov.u32 %r1, %tid.x;
        mov.u32 %r2, %ctaid.x;
        mov.u32 %r3, %ntid.x;
        mad.lo.u32 %r4, %r2, %r3, %r1;
        setp.ge.u32 %p0, %r4, %r0;
        @%p0 bra L_END_SD;

        mul.wide.u32 %rd6, %r4, 4;
        add.u64 %rd7, %rd0, %rd6;
        ld.global.f32 %f0, [%rd7];
        sin.approx.f32 %f1, %f0;
        cos.approx.f32 %f2, %f0;
        add.u64 %rd8, %rd1, %rd6;
        add.u64 %rd9, %rd2, %rd6;
        st.global.f32 [%rd8], %f1;
        st.global.f32 [%rd9], %f2;

        // Load two packed FP16x2 pairs (a0, a1) and (b0, b1): test 4-op + 3-op dot2.f32.f16!
        mul.wide.u32 %rd10, %r4, 8;
        add.u64 %rd11, %rd3, %rd10;
        add.u64 %rd12, %rd4, %rd10;
        ld.global.v2.u32 {%r5, %r6}, [%rd11];
        ld.global.v2.u32 {%r7, %r8}, [%rd12];
        mov.f32 %f3, 0.5;
        dot2.f32.f16 %f4, %r5, %r7, %f3;   // 4-op form: %f4 = dot2(r5, r7) + 0.5
        dot2.f32.f16 %f4, %r6, %r8;        // 3-op form: %f4 += dot2(r6, r8)
        add.u64 %rd13, %rd5, %rd6;
        st.global.f32 [%rd13], %f4;
    L_END_SD:
        ret;
    }
    """
    specs = compile_ptx_to_rdna2_specs(ptx, block_size=64)
    assert len(specs) == 3

    # Static opcode verification across all 3 kernels
    w0 = _unpack_words(specs[0].code)
    assert any((w >> 25) == 24 for w in w0), "Expected v_ashrrev_i32 (VOP2 op 24)"
    assert any(((w >> 26) == 0x37) and (((w >> 18) & 0x7F) == 8) for w in w0), "Expected global_load_ubyte (op 8)"
    assert any(((w >> 26) == 0x37) and (((w >> 18) & 0x7F) == 24) for w in w0), "Expected global_store_byte (op 24)"

    w1 = _unpack_words(specs[1].code)
    assert any(((w >> 26) == 0x37) and (((w >> 18) & 0x7F) == 14) for w in w1), "Expected global_load_dwordx4 (op 14)"
    assert any(((w >> 26) == 0x37) and (((w >> 18) & 0x7F) == 30) for w in w1), "Expected global_store_dwordx4 (op 30)"

    w2 = _unpack_words(specs[2].code)
    assert 0x3E22F983 in w2, "Expected 1/(2*pi) literal 0x3E22F983 for sin/cos"
    assert any(((w >> 25) == 0x3F) and (((w >> 9) & 0xFF) == 0x35) for w in w2), "Expected v_sin_f32 (VOP1 0x35)"
    assert any(((w >> 25) == 0x3F) and (((w >> 9) & 0xFF) == 0x36) for w in w2), "Expected v_cos_f32 (VOP1 0x36)"
    assert any((w >> 25) == 2 for w in w2), "Expected v_dot2c_f32_f16 (VOP2 op 2)"

    blob = translate_ptx_to_rdna2_hsaco(ptx, arch="gfx1032", block_size=64)
    _audit_blob_zero_spill(tmp_path, "g7_extra_ops.hsaco", blob)

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    rng = np.random.default_rng(707)
    n = 256
    with runner:
        mod = runner.load_hsaco_bytes(blob)

        # 1. pred logic + shr.s32 + u8/s8
        s32_in = rng.integers(-100, 100, size=n, dtype=np.int32)
        s32_in[:8] = np.array([-2147483648, -16, -11, -10, 0, 10, 11, 2147483647], dtype=np.int32)
        u8_in = rng.integers(0, 256, size=n, dtype=np.uint8)
        s8_in = rng.integers(-128, 128, size=n, dtype=np.int8)
        s8_in[:4] = np.array([-128, -1, 0, 127], dtype=np.int8)

        d_s32 = runner.upload(s32_in)
        d_u8 = runner.upload(u8_in)
        d_s8 = runner.upload(s8_in)
        d_pout = runner.alloc_bytes(n * 4)
        d_sout = runner.alloc_bytes(n * 4)
        d_u8out = runner.alloc_bytes(n)
        d_s8out = runner.alloc_bytes(n * 4)
        runner.launch(
            runner.get_function(mod, "ptx_pred_shr_bytes"),
            (4, 1, 1),
            (64, 1, 1),
            [d_s32, d_u8, d_s8, d_pout, d_sout, d_u8out, d_s8out, ctypes.c_uint32(n)],
        )
        got_pred = runner.download(d_pout, (n,), np.uint32)
        got_shr = runner.download(d_sout, (n,), np.int32)
        got_u8 = runner.download(d_u8out, (n,), np.uint8)
        got_s8 = runner.download(d_s8out, (n,), np.int32)

        pA = s32_in >= -10
        pB = s32_in <= 10
        ref_pred = (
            ((pA & pB).astype(np.uint32) << 0)
            | ((pA & (~pB)).astype(np.uint32) << 1)
            | (((~pA) | (~pB)).astype(np.uint32) << 2)
            | ((pA ^ pB).astype(np.uint32) << 3)
        )
        assert np.array_equal(got_pred, ref_pred)
        assert np.array_equal(got_shr, np.right_shift(s32_in, np.int32(3)))
        assert np.array_equal(got_u8, u8_in ^ np.uint8(0x5A))
        assert np.array_equal(got_s8, s8_in.astype(np.int32))

        # 2. ld/st.global.v4 (fast dwordx4 + swizzled 4x fallback)
        xv4 = rng.standard_normal((n, 4)).astype(np.float32)
        dxv4 = runner.upload(xv4)
        dof = runner.alloc_bytes(xv4.nbytes)
        dos = runner.alloc_bytes(xv4.nbytes)
        runner.launch(
            runner.get_function(mod, "ptx_global_v4_ops"),
            (4, 1, 1),
            (64, 1, 1),
            [dxv4, dof, dos, ctypes.c_uint32(n)],
        )
        got_fast = runner.download(dof, (n, 4), np.float32)
        got_swiz = runner.download(dos, (n, 4), np.float32)
        ref_fast = xv4 + np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        assert np.array_equal(got_fast, ref_fast)
        assert np.array_equal(got_swiz, ref_fast[:, ::-1])

        # 3. sin/cos + dot2.f32.f16
        rads = np.linspace(-4.0 * np.pi, 4.0 * np.pi, n, dtype=np.float32)
        a16 = rng.uniform(-2.0, 2.0, size=(n, 4)).astype(np.float16)
        b16 = rng.uniform(-2.0, 2.0, size=(n, 4)).astype(np.float16)
        drad = runner.upload(rads)
        dsin = runner.alloc_bytes(n * 4)
        dcos = runner.alloc_bytes(n * 4)
        da16 = runner.upload(a16)
        db16 = runner.upload(b16)
        ddot = runner.alloc_bytes(n * 4)
        runner.launch(
            runner.get_function(mod, "ptx_sincos_and_dot2"),
            (4, 1, 1),
            (64, 1, 1),
            [drad, dsin, dcos, da16, db16, ddot, ctypes.c_uint32(n)],
        )
        got_sin = runner.download(dsin, (n,), np.float32)
        got_cos = runner.download(dcos, (n,), np.float32)
        got_dot = runner.download(ddot, (n,), np.float32)
        assert float(np.max(np.abs(got_sin - np.sin(rads)))) < 2e-5
        assert float(np.max(np.abs(got_cos - np.cos(rads)))) < 2e-5
        ref_dot = (0.5 + np.sum(a16.astype(np.float32) * b16.astype(np.float32), axis=1)).astype(np.float32)
        assert float(np.max(np.abs(got_dot - ref_dot))) < 2e-3


# ---------------------------------------------------------------------------
# 7. G6: Per-Loop-Interval VGPR Liveness & 2D Tiled Shared-Memory GEMM LIVE
# ---------------------------------------------------------------------------

def test_g6_liveness_unit_intervals() -> None:
    """Unit-verify `_compute_last_use`: prologue expiry, loop-carried extension, loop-local reuse."""
    ptx = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry liveness_probe(.param .u32 p_n) {
        .reg .pred %p<3>;
        .reg .u32 %r<16>;
        ld.param.u32 %r0, [p_n];
        mov.u32 %r_pro1, %tid.x;
        add.u32 %r_pro2, %r_pro1, 1;
        add.u32 %r_carry, %r_pro2, 2;
        mov.u32 %r_outer_i, 0;
    L_OUTER:
        add.u32 %r_outer_local, %r_outer_i, 3;
        mov.u32 %r_inner_i, 0;
    L_INNER:
        add.u32 %r_in_tmp0, %r_outer_local, %r_inner_i;
        add.u32 %r_carry, %r_carry, %r_in_tmp0;
        add.u32 %r_in_tmp1, %r_inner_i, 7;
        add.u32 %r_carry, %r_carry, %r_in_tmp1;
        add.u32 %r_inner_i, %r_inner_i, 1;
        setp.lt.u32 %p0, %r_inner_i, %r0;
        @%p0 bra L_INNER;
        add.u32 %r_outer_i, %r_outer_i, 1;
        setp.lt.u32 %p1, %r_outer_i, %r0;
        @%p1 bra L_OUTER;
        ret;
    }
    """
    ir = parse_ptx_entries(ptx)[0]
    lu = _compute_last_use(ir.insns)
    pos = {insn.label: i for i, insn in enumerate(ir.insns) if insn.opcode == "LABEL" and insn.label}
    outer_head = pos["L_OUTER"]
    inner_head = pos["L_INNER"]
    inner_tail = next(i for i, insn in enumerate(ir.insns) if insn.opcode == "bra" and insn.operands == ["L_INNER"])
    outer_tail = next(i for i, insn in enumerate(ir.insns) if insn.opcode == "bra" and insn.operands == ["L_OUTER"])

    # 1. Dead prologue regs expire BEFORE L_OUTER!
    assert lu["%r_pro1"] < outer_head
    assert lu["%r_pro2"] < outer_head
    # 2. Loop-carried reg defined before L_OUTER stays live through outer_tail!
    assert lu["%r_carry"] == outer_tail
    # 3. Outer-loop reg read inside inner loop stays live through inner_tail, but expires BEFORE outer_tail!
    assert lu["%r_outer_local"] == inner_tail
    assert lu["%r_outer_local"] < outer_tail
    # 4. Purely inner-loop temps expire strictly BEFORE inner_tail so they recycle inside L_INNER!
    assert lu["%r_in_tmp0"] < inner_tail
    assert lu["%r_in_tmp1"] < inner_tail
    assert lu["%r_in_tmp0"] < lu["%r_in_tmp1"]


def test_g6_tiled_gemm_vgpr_reduction_and_live_rx6800s(tmp_path: Path) -> None:
    """2D tiled LDS GEMM (`64x64 @ 64x64`, unrolled K=16): verify huge VGPR drop, 0 B spill, and LIVE parity."""
    # Build an authentic SSA-style 16x16 tiled GEMM PTX kernel with 8 prologue temps +
    # 16 unrolled K-tile SSA loads/FMAs (would require >= 64 VGPRs under old global backedge hammer!).
    unroll_lines: list[str] = []
    for k in range(16):
        # Compute LDS offsets + batched ld.shared for A[ty, k] and B[k, tx] using distinct SSA temps!
        off_a = k * 4
        off_b = k * 64
        unroll_lines.append(
            f"        ld.shared.f32 %fa_{k}, [%r_sa_row + {off_a}];\n"
            f"        ld.shared.f32 %fb_{k}, [%r_sb_col + {off_b}];\n"
            f"        fma.rn.f32 %f_acc, %fa_{k}, %fb_{k}, %f_acc;"
        )
    unroll_body = "\n".join(unroll_lines)

    ptx_gemm = f"""
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_tiled_gemm_16x16(
        .param .u64 p_A,
        .param .u64 p_B,
        .param .u64 p_C,
        .param .u32 p_M,
        .param .u32 p_N,
        .param .u32 p_K
    ) {{
        .shared .align 4 .f32 tileA[256];
        .shared .align 4 .f32 tileB[256];
        .reg .pred %p<4>;
        .reg .u32 %r<40>;
        .reg .u64 %rd<16>;
        .reg .f32 %f<48>;

        ld.param.u64 %rd_A, [p_A];
        ld.param.u64 %rd_B, [p_B];
        ld.param.u64 %rd_C, [p_C];
        ld.param.u32 %r_M, [p_M];
        ld.param.u32 %r_N, [p_N];
        ld.param.u32 %r_K, [p_K];

        // Prologue temporaries (all dead before LOOP_K!)
        mov.u32 %r_tx, %tid.x;
        mov.u32 %r_ty, %tid.y;
        mov.u32 %r_bx, %ctaid.x;
        mov.u32 %r_by, %ctaid.y;
        mov.u32 %r_nx, %ntid.x;
        mov.u32 %r_ny, %ntid.y;
        mad.lo.u32 %r_row, %r_by, %r_ny, %r_ty;
        mad.lo.u32 %r_col, %r_bx, %r_nx, %r_tx;

        // Precompute LDS byte pointers (loop-invariant)
        shl.b32 %r_ty16, %r_ty, 4;
        add.u32 %r_sidx, %r_ty16, %r_tx;
        shl.b32 %r_sbyte, %r_sidx, 2;
        mov.u32 %r_baseA, tileA;
        mov.u32 %r_baseB, tileB;
        add.u32 %r_sa_wr, %r_baseA, %r_sbyte;
        add.u32 %r_sb_wr, %r_baseB, %r_sbyte;
        shl.b32 %r_ty64, %r_ty, 6;
        add.u32 %r_sa_row, %r_baseA, %r_ty64;
        shl.b32 %r_tx4, %r_tx, 2;
        add.u32 %r_sb_col, %r_baseB, %r_tx4;

        // Precompute base A row offset (row * K) and B col offset (col)
        mul.lo.u32 %r_arow_off, %r_row, %r_K;
        mov.u32 %r_k, 0;
        mov.f32 %f_acc, 0.0;

    L_TILE_K:
        // Load A[row, k + tx] and B[k + ty, col] into LDS using loop-local address temps
        add.u32 %r_ka, %r_k, %r_tx;
        add.u32 %r_aidx, %r_arow_off, %r_ka;
        mul.wide.u32 %rd_aoff, %r_aidx, 4;
        add.u64 %rd_aptr, %rd_A, %rd_aoff;
        ld.global.f32 %f_la, [%rd_aptr];

        add.u32 %r_kb, %r_k, %r_ty;
        mad.lo.u32 %r_bidx, %r_kb, %r_N, %r_col;
        mul.wide.u32 %rd_boff, %r_bidx, 4;
        add.u64 %rd_bptr, %rd_B, %rd_boff;
        ld.global.f32 %f_lb, [%rd_bptr];

        st.shared.f32 [%r_sa_wr], %f_la;
        st.shared.f32 [%r_sb_wr], %f_lb;
        bar.sync 0;

{unroll_body}

        bar.sync 0;
        add.u32 %r_k, %r_k, 16;
        setp.lt.u32 %p_k, %r_k, %r_K;
        @%p_k bra L_TILE_K;

        // Epilogue: store C[row, col]
        mad.lo.u32 %r_cidx, %r_row, %r_N, %r_col;
        mul.wide.u32 %rd_coff, %r_cidx, 4;
        add.u64 %rd_cptr, %rd_C, %rd_coff;
        st.global.f32 [%rd_cptr], %f_acc;
        ret;
    }}
    """

    ir_gemm = parse_ptx_entries(ptx_gemm)[0]
    low_new = _PtxToRdna2Lowerer(ir_gemm, block_size=(16, 16, 1))
    spec = low_new.lower()
    low_hammer = _PtxToRdna2Lowerer(ir_gemm, block_size=(16, 16, 1))
    low_hammer._expire_at = {}
    spec_hammer = low_hammer.lower()
    # Exact verified reduction: 80 VGPRs (old global backedge hammer) -> 32 VGPRs (max live 25), 0 B spills!
    assert spec_hammer.vgpr_count >= 72
    assert spec.vgpr_count <= 32, f"Expected substantial VGPR drop (<= 32 VGPRs) on tiled GEMM, got {spec.vgpr_count}"
    assert spec.vgpr_count * 2 <= spec_hammer.vgpr_count
    assert spec.tidig_comp_cnt == 1
    assert spec.enable_workgroup_id_y is True
    assert spec.group_segment_fixed_size == 2048
    # Lazy lgkmcnt: 1 prologue + 1 bar.sync + 16 A/B pairs = 18 (vs 35 eager!)
    gemm_lgkm_waits = sum(1 for w in _unpack_words(spec.code) if w == 0xBF8CC07F)
    assert gemm_lgkm_waits <= 18, f"Expected <= 18 lazy lgkmcnt waits in tiled GEMM, got {gemm_lgkm_waits}"

    blob = translate_ptx_to_rdna2_hsaco(ptx_gemm, arch="gfx1032", block_size=(16, 16, 1))
    meta = _audit_blob_zero_spill(tmp_path, "g6_tiled_gemm.hsaco", blob)
    assert meta["amdhsa.kernels"][0][".vgpr_count"] == spec.vgpr_count

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    rng = np.random.default_rng(606)
    M, N, K = 64, 64, 64
    A = rng.uniform(-1.0, 1.0, size=(M, K)).astype(np.float32)
    B = rng.uniform(-1.0, 1.0, size=(K, N)).astype(np.float32)

    with runner:
        mod = runner.load_hsaco_bytes(blob)
        fn = runner.get_function(mod, "ptx_tiled_gemm_16x16")
        dA, dB = runner.upload(A), runner.upload(B)
        dC = runner.alloc_bytes(M * N * 4)
        runner.launch(
            fn,
            grid=(N // 16, M // 16, 1),
            block=(16, 16, 1),
            args=[dA, dB, dC, ctypes.c_uint32(M), ctypes.c_uint32(N), ctypes.c_uint32(K)],
        )
        got_C = runner.download(dC, (M, N), np.float32)
        ref_C = (A.astype(np.float64) @ B.astype(np.float64)).astype(np.float32)
        assert float(np.max(np.abs(got_C - ref_C))) < 1e-4


def test_vector_load_fallbacks_b8_and_2d_laneid_live_rx6800s(tmp_path: Path) -> None:
    """Verify non-aligned `ld.global.v4` / `ld.shared.v2` fallbacks, `.b8` load/store, and 2D `%laneid` LIVE."""
    ptx = """
    .version 8.0
    .target sm_80
    .address_size 64

    // 1. Pre-allocated non-contiguous regs force 4x dword ld.global.v4 and 2x lazy ds_read_b32 ld.shared.v2
    .visible .entry ptx_vec_load_fallbacks(
        .param .u64 p_in_f32,
        .param .u64 p_out_v4,
        .param .u64 p_out_s2,
        .param .u64 p_in_b8,
        .param .u64 p_out_b8
    ) {
        .shared .align 8 .f32 sbuf[64];
        .reg .u32 %r<8>;
        .reg .u64 %rd<12>;
        .reg .f32 %f<10>;
        ld.param.u64 %rd0, [p_in_f32];
        ld.param.u64 %rd1, [p_out_v4];
        ld.param.u64 %rd2, [p_out_s2];
        ld.param.u64 %rd3, [p_in_b8];
        ld.param.u64 %rd4, [p_out_b8];
        mov.u32 %r0, %tid.x;
        // Pre-allocate %f0, %f9, %f1, %f2, %f3 with a gap so {%f0, %f1, %f2, %f3} is NOT contiguous!
        mov.f32 %f0, 0.0;
        mov.f32 %f9, 1.0;
        mov.f32 %f1, 0.0;
        mov.f32 %f2, 0.0;
        mov.f32 %f3, 0.0;
        shl.b32 %r1, %r0, 4;
        cvt.u64.u32 %rd5, %r1;
        add.u64 %rd6, %rd0, %rd5;
        ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd6];
        add.f32 %f0, %f0, %f9;
        add.u64 %rd7, %rd1, %rd5;
        st.global.v4.f32 [%rd7], {%f0, %f1, %f2, %f3};

        // Pre-allocate non-contiguous pair {%f4, %f5} with %f8 gap for ld.shared.v2 fallback
        mov.f32 %f4, 0.0;
        mov.f32 %f8, 2.0;
        mov.f32 %f5, 0.0;
        shl.b32 %r2, %r0, 3;
        st.shared.v2.f32 [sbuf + %r2], {%f2, %f3};
        ld.shared.v2.f32 {%f4, %f5}, [sbuf + %r2];
        add.f32 %f4, %f4, %f8;
        cvt.u64.u32 %rd8, %r2;
        add.u64 %rd9, %rd2, %rd8;
        st.global.v2.f32 [%rd9], {%f4, %f5};

        // ld.global.b8 / st.global.b8 roundtrip
        cvt.u64.u32 %rd10, %r0;
        add.u64 %rd11, %rd3, %rd10;
        ld.global.b8 %r3, [%rd11];
        add.u64 %rd11, %rd4, %rd10;
        st.global.b8 [%rd11], %r3;
        ret;
    }

    // 2. 2D block `(8, 8, 1)` reading `%laneid` (uses `v_mbcnt_lo_u32_b32`!)
    .visible .entry ptx_2d_laneid(
        .param .u64 p_out
    ) {
        .reg .u32 %r<8>;
        .reg .u64 %rd<4>;
        ld.param.u64 %rd0, [p_out];
        mov.u32 %r0, %tid.x;
        mov.u32 %r1, %tid.y;
        mov.u32 %r2, %laneid;
        shl.b32 %r3, %r1, 3;
        add.u32 %r3, %r3, %r0;
        mul.wide.u32 %rd1, %r3, 4;
        add.u64 %rd2, %rd0, %rd1;
        st.global.u32 [%rd2], %r2;
        ret;
    }
    """
    specs = compile_ptx_to_rdna2_specs(ptx, block_size=(8, 8, 1))
    assert len(specs) == 2
    # Confirm non-contiguous fallback did NOT emit global_load_dwordx4 or ds_read_b64 in kernel 0
    w0 = _unpack_words(specs[0].code)
    assert not any(((w >> 26) == 0x37) and (((w >> 18) & 0x7F) == 14) for w in w0)
    assert not any((w & 0xFFFF0000) == 0xD9D80000 for w in w0)
    # Confirm 2D `%laneid` emitted v_mbcnt_lo_u32_b32 (VOP3 0x365)
    w1 = _unpack_words(specs[1].code)
    assert any(((w >> 26) == 0x35) and (((w >> 16) & 0x3FF) == 0x365) for w in w1)

    blob0 = translate_ptx_to_rdna2_hsaco(
        ptx[: ptx.index("// 2. 2D")], arch="gfx1032", block_size=32
    )
    blob1 = translate_ptx_to_rdna2_hsaco(
        ".version 8.0\n.target sm_80\n.address_size 64\n" + ptx[ptx.index("// 2. 2D") :],
        arch="gfx1032",
        block_size=(8, 8, 1),
    )
    _audit_blob_zero_spill(tmp_path, "vec_fb.hsaco", blob0)
    _audit_blob_zero_spill(tmp_path, "laneid_2d.hsaco", blob1)

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    rng = np.random.default_rng(808)
    with runner:
        x4 = rng.standard_normal((32, 4)).astype(np.float32)
        b8 = rng.integers(0, 256, size=(32,), dtype=np.uint8)
        m0 = runner.load_hsaco_bytes(blob0)
        dx4, db8 = runner.upload(x4), runner.upload(b8)
        do_v4 = runner.alloc_bytes(x4.nbytes)
        do_s2 = runner.alloc_bytes(32 * 2 * 4)
        do_b8 = runner.alloc_bytes(32)
        runner.launch(runner.get_function(m0, "ptx_vec_load_fallbacks"), (1, 1, 1), (32, 1, 1), [dx4, do_v4, do_s2, db8, do_b8])
        got_v4 = runner.download(do_v4, (32, 4), np.float32)
        got_s2 = runner.download(do_s2, (32, 2), np.float32)
        got_b8 = runner.download(do_b8, (32,), np.uint8)
        ref_v4 = x4.copy()
        ref_v4[:, 0] += 1.0
        ref_s2 = x4[:, 2:4].copy()
        ref_s2[:, 0] += 2.0
        assert np.array_equal(got_v4, ref_v4)
        assert np.array_equal(got_s2, ref_s2)
        assert np.array_equal(got_b8, b8)

        m1 = runner.load_hsaco_bytes(blob1)
        do_l = runner.alloc_bytes(64 * 4)
        runner.launch(runner.get_function(m1, "ptx_2d_laneid"), (1, 1, 1), (8, 8, 1), [do_l])
        got_l = runner.download(do_l, (64,), np.uint32)
        assert np.array_equal(got_l, np.arange(64, dtype=np.uint32) & 31)


def test_v014_abs_sqrt_div_u64_imm_and_semicolon_live_rx6800s(tmp_path: Path) -> None:
    """Verify abs.f32, sqrt.approx.f32 (incl. sqrt(0)=0), div.approx.f32, add.u64 imm, and `;` multi-stmt lines."""
    ptx = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_v014_geom_ops(
        .param .u64 p_in,
        .param .u64 p_out,
        .param .u32 p_n
    ) {
        .reg .pred %p<2>;
        .reg .u32 %r<4>;
        .reg .u64 %rd<6>;
        .reg .f32 %f<8>;
        ld.param.u64 %rd0, [p_in]; ld.param.u64 %rd1, [p_out]; ld.param.u32 %r0, [p_n];
        mov.u32 %r1, %tid.x;
        setp.ge.u32 %p0, %r1, %r0;
        @%p0 bra L_END;
        mul.wide.u32 %rd2, %r1, 8;
        add.u64 %rd3, %rd0, %rd2;
        ld.global.f32 %f0, [%rd3];
        add.u64 %rd4, %rd3, 4;
        ld.global.f32 %f1, [%rd4];
        abs.f32 %f2, %f0; sqrt.approx.f32 %f3, %f2; div.approx.f32 %f4, %f3, %f1;
        mul.wide.u32 %rd5, %r1, 4;
        add.u64 %rd5, %rd1, %rd5;
        st.global.f32 [%rd5], %f4;
    L_END:
        ret;
    }
    """
    blob = translate_ptx_to_rdna2_hsaco(ptx, arch="gfx1032", block_size=64)
    _audit_blob_zero_spill(tmp_path, "v014_geom_ops.hsaco", blob)

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    n = 32
    pairs = np.empty((n, 2), dtype=np.float32)
    pairs[:, 0] = np.linspace(-9.0, 16.0, n, dtype=np.float32)
    pairs[0, 0] = 0.0
    pairs[1, 0] = -0.0
    pairs[:, 1] = np.linspace(1.0, 4.0, n, dtype=np.float32)
    ref = np.sqrt(np.abs(pairs[:, 0])) / pairs[:, 1]

    with runner:
        mod = runner.load_hsaco_bytes(blob)
        fn = runner.get_function(mod, "ptx_v014_geom_ops")
        din = runner.upload(pairs)
        dout = runner.alloc_bytes(n * 4)
        runner.launch(fn, (1, 1, 1), (64, 1, 1), [din, dout, ctypes.c_uint32(n)])
        got = runner.download(dout, (n,), np.float32)
        assert np.all(np.isfinite(got))
        assert got[0] == 0.0 and got[1] == 0.0
        assert float(np.max(np.abs(got - ref))) < 1e-5


def test_v014_setp_u64_64bit_immediates_and_regs_live_rx6800s(tmp_path: Path) -> None:
    """Verify exact 64-bit setp.{eq,ne}.u64 for 0, 0x100000000 (hi-word non-zero), small imm, and reg pairs."""
    ptx_bad = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry bad_u64_lt(.param .u64 p_a) {
        .reg .pred %p<1>; .reg .u64 %rd<1>;
        ld.param.u64 %rd0, [p_a];
        setp.lt.u64 %p0, %rd0, 8;
        ret;
    }
    """
    with pytest.raises(NotImplementedError):
        compile_ptx_to_rdna2_specs(ptx_bad, block_size=32)

    ptx = """
    .version 8.0
    .target sm_80
    .address_size 64
    .visible .entry ptx_u64_cmp(
        .param .u64 p_a,
        .param .u64 p_b,
        .param .u64 p_out
    ) {
        .reg .pred %p<4>;
        .reg .u32 %r<8>;
        .reg .u64 %rd<8>;
        ld.param.u64 %rd0, [p_a];
        ld.param.u64 %rd1, [p_b];
        ld.param.u64 %rd2, [p_out];
        mov.u32 %r0, %tid.x;
        // Build 64-bit value: rd3 = tid * 0x100000000 (for tid=0..3) or small offsets
        // Use p_a + tid*8 -> load low & high 32-bit words via two loads? Or simpler:
        // test rd4 = p_a + tid*8, compare against p_b, 0, and 0x100000000!
        // Compute rd3 = (tid == 1 ? 0x100000000 : (tid == 0 ? 0 : tid))
        setp.eq.u32 %p0, %r0, 1;
        cvt.u64.u32 %rd3, %r0;
        @%p0 add.u64 %rd3, %rd3, 0xFFFFFFFF;  // tid=1 -> 1 + 0xFFFFFFFF = 0x100000000!
        setp.eq.u64 %p1, %rd3, 0;
        setp.eq.u64 %p2, %rd3, 0x100000000;
        setp.ne.u64 %p3, %rd3, %rd0;
        selp.u32 %r1, 1, 0, %p1;
        selp.u32 %r2, 2, 0, %p2;
        selp.u32 %r3, 4, 0, %p3;
        or.b32 %r1, %r1, %r2;
        or.b32 %r1, %r1, %r3;
        mul.wide.u32 %rd4, %r0, 4;
        add.u64 %rd5, %rd2, %rd4;
        st.global.u32 [%rd5], %r1;
        ret;
    }
    """
    blob = translate_ptx_to_rdna2_hsaco(ptx, arch="gfx1032", block_size=32)
    _audit_blob_zero_spill(tmp_path, "v014_u64_cmp.hsaco", blob)

    runner = _try_open_gfx1032_runner()
    if runner is None:
        return

    with runner:
        mod = runner.load_hsaco_bytes(blob)
        fn = runner.get_function(mod, "ptx_u64_cmp")
        dout = runner.alloc_bytes(32 * 4)
        # Pass p_a = 2 (matches tid==2), p_b = 0
        runner.launch(fn, (1, 1, 1), (32, 1, 1), [ctypes.c_uint64(2), ctypes.c_uint64(0), dout])
        got = runner.download(dout, (32,), np.uint32)
        # tid=0: rd3=0 -> eq0(1), ne2(4) => 5
        # tid=1: rd3=0x100000000 -> NOT eq0, eq 0x100000000(2), ne2(4) => 6
        # tid=2: rd3=2 -> NOT eq0, NOT eq 0x100000000, NOT ne2 => 0
        # tid=3: rd3=3 -> ne2(4) => 4
        assert int(got[0]) == 5
        assert int(got[1]) == 6
        assert int(got[2]) == 0
        assert int(got[3]) == 4



