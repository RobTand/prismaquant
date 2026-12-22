#!/usr/bin/env python3
"""Exhaustive bitwise parity, CTA-reuse, security, and ABI integrity verifier for M3 utq_encode.

Verifies:
  1. Codebook SHA-256 against ABI v1 digest.
  2. All 14 rates (k2 in 2..14, 16), persistent-grid batch sizes (T=1, 17, 65, 300),
     cuts {0, 32, 64, 128, 256}, affine in {False, True}, and finite ties.
  3. All 4 ABI Amendment B status bits (0x1, 0x2, 0x4, 0x8) + exact 0x2 boundary parity.
  4. T=257 failed-to-clean CTA reuse (tile 0 fails with 0x1 and 0x2 separately; tiles 1..256
     including CTA-0 reused tile 256 match clean references bit-for-bit) + sticky status + workspace bound.
  5. Zero host sync with status under torch.cuda.set_sync_debug_mode('error').
  6. Optional (--check-moe-batch) Python host-wrapper security & strict same-device parity:
     - Shifted-overlap rejection (R1-1), per-stream workspace isolation (R1-2)
     - Unindexed "cuda" device normalization & concurrent-thread ref-counted TF32 isolation
     - Explicit arm="m1_a" production default + arm="m1_c" candidate + invalid arm rejection (M2 P1-4)
     - Invalid rate/shape/Gram rejection (R1-4) & TF32 restoration on exit/error (R1-6)
     - Exact two-slice [32, 16] (col_chunk=16, H=I_16, beta=0.0) underflow pre-feedback parity
       (u_init, v_init, u, scalar, sample z0, physical, g_s, concatenated main-pass b_p) +
       full post-encode parity (R1-7 / R1-8)
     - Exact torch.equal on ext.trellis, su, sv, scale_dtype AND exact (0-ULP ==) equality on
       scalar, proxy_error, and wire_proxy_error for MoE lockstep batch (normal + zero + silent +
       mixed dead) and short-final-chunk (N=208, col_chunk=64) across arms {m1_a, m1_c},
       actorders {H_sum, nat}, and beta in {0.0, 0.5}, with per-case provenance recorded in
       manifest["wrapper_parity_cases"] (R1-8).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

RATES_K2 = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16)
BOOK_SHA256 = "d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a"


def sha256_bytes(*arrs: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def seeded_inputs(T: int, k2: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([seed, k2, T])
    x = (rng.integers(-2048, 2048, (T, 256)) / 512.0).astype(np.float32)
    g = (rng.integers(1, 2048, (T, 256)) / 1024.0).astype(np.float16)
    return x, g


def ring_ok(codes: np.ndarray, k2: int) -> bool:
    end = np.arange(1, 257) * k2 // 2
    width = np.diff(end, prepend=0)
    w = codes.astype(np.uint32)
    return bool(np.array_equal(w >> width, np.roll(w, 1, axis=-1) & ((1 << (16 - width)) - 1)))


def _assert_raises(exc_type, fn, msg: str) -> None:
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__}: {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output JSON manifest path")
    ap.add_argument("--ref", default=None, help="Optional baseline JSON manifest to assert 100% SHA-256 bit-identity")
    ap.add_argument("--check-moe-batch", action="store_true", help="Also verify Python wrapper security & exact parity")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda:0")
    import pqx_ext.encode as E
    fn_book = getattr(E, "utq_codeword_table", None) or getattr(E, "atgq_codeword_table")
    fn_ws = getattr(E, "utq_trellis_search_workspace_bytes", None) or getattr(E, "atgq_trellis_search_workspace_bytes")
    fn_search = getattr(E, "utq_trellis_search", None) or getattr(E, "atgq_trellis_search")
    fn_pack = getattr(E, "utq_pack", None) or getattr(E, "atgq_pack")

    t0 = time.monotonic()
    manifest: dict = {
        "device": torch.cuda.get_device_name(0),
        "is_hip": int(torch.version.hip is not None),
        "cases": {},
        "integrity": {},
    }

    # 1. Codeword book SHA-256
    book_u16 = fn_book(0).cpu().numpy().view(np.uint16)
    book_sha = sha256_bytes(book_u16)
    assert book_sha == BOOK_SHA256, f"book SHA mismatch: {book_sha} != {BOOK_SHA256}"
    manifest["book_sha256"] = book_sha

    def run_one(x_np, g_np, k2, prev_np=None, cut=0, affine=False, init_status=0):
        T = x_np.shape[0]
        x = torch.from_numpy(x_np).to(dev)
        g = torch.from_numpy(g_np).to(dev)
        prev = torch.from_numpy(prev_np.view(np.int16).copy()).to(dev) if prev_np is not None else None
        co = torch.empty((T, 256), dtype=torch.int16, device=dev)
        vo = torch.empty((T, 256), dtype=torch.float32, device=dev)
        ws = torch.empty(fn_ws(T, k2), dtype=torch.uint8, device=dev)
        st = torch.tensor([init_status], dtype=torch.int32, device=dev)
        fn_search(x, g, k2, co, vo, ws, prev=prev, cut=cut, affine=affine, status=st)
        pk = torch.empty((T, 8 * k2), dtype=torch.int16, device=dev)
        fn_pack(co, k2, pk, status=st)
        bits = int(st.item())
        return co.cpu().numpy().view(np.uint16), vo.cpu().numpy(), pk.cpu().numpy(), bits

    # 2. All 14 rates across persistent-grid sizes (1, 17, 65, 300) + cut=0/32/64/128/256 + affine
    for k2 in RATES_K2:
        for T in (1, 17, 65, 300):
            x_np, g_np = seeded_inputs(T, k2, 2026)
            c, v, pk, bits = run_one(x_np, g_np, k2)
            assert bits == 0, f"k2={k2} T={T} status=0x{bits:x}"
            assert ring_ok(c, k2), f"k2={k2} T={T} ring broken"
            manifest["cases"][f"k{k2}_T{T}_c0_a0"] = sha256_bytes(c, v, pk)

        x0, g0 = seeded_inputs(72, k2, 777)
        c0, _, _, b0 = run_one(x0, g0, k2)
        assert b0 == 0
        for cut in (32, 64, 128, 256):
            for aff in (False, True):
                gz = g0.copy()
                gz[:, ::17] = 0
                c1, v1, pk1, b1 = run_one(-x0, gz, k2, prev_np=c0, cut=cut, affine=aff)
                assert b1 == 0 and ring_ok(c1, k2), f"k2={k2} cut={cut} aff={aff} failed b={b1}"
                manifest["cases"][f"k{k2}_T72_c{cut}_a{int(aff)}"] = sha256_bytes(c1, v1, pk1)

        x_z = np.zeros((4, 256), dtype=np.float32)
        g_z = np.zeros((4, 256), dtype=np.float16)
        x_r, g_r = seeded_inputs(4, k2, 999)
        for tag, xx, gg in (("g0", x_r, g_z), ("x0", x_z, g_r)):
            ct, vt, pkt, bt = run_one(xx, gg, k2)
            assert bt == 0 and ring_ok(ct, k2)
            manifest["cases"][f"k{k2}_tie_{tag}"] = sha256_bytes(ct, vt, pkt)

    # 3. ABI Amendment B Integrity Bits (0x1, 0x2, 0x4, 0x8) + T=257 CTA-reuse & workspace boundary
    for k2 in (2, 3, 4, 5, 9, 12, 16):
        # 0x1 nonfinite x
        x, g = seeded_inputs(3, k2, 55)
        x[1, 13] = np.nan
        _, v, _, b = run_one(x, g, k2)
        assert (b & 1) and np.isnan(v[1]).all() and np.isfinite(v[0]).all() and np.isfinite(v[2]).all()

        # 0x2 overflow near 255 / 256
        ones = np.full((1, 256), 0xFFFF, np.uint16)
        _, v2, _, b2 = run_one(np.full((1, 256), 512.0, np.float32), np.ones((1, 256), np.float16), k2, prev_np=ones, cut=32)
        assert (b2 & 2) and np.isnan(v2[0]).all()

        ov_flags = []
        for val in (250.0, 254.0, 255.0, 256.0):
            xo = np.zeros((1, 256), np.float32)
            xo[0, 100] = val
            co, vo, _, bo = run_one(xo, np.ones((1, 256), np.float16), k2)
            ov_flags.append(int(bool(bo & 2)))
            if bo == 0:
                manifest["cases"][f"k{k2}_ov_{int(val)}"] = sha256_bytes(co, vo)
        manifest["integrity"][f"k{k2}_ov_flags"] = ov_flags

        # 0x4 broken prev ring
        bad_prev = np.random.default_rng(123).integers(0, 65536, (2, 256), dtype=np.uint16)
        x4, g4 = seeded_inputs(2, k2, 44)
        _, v4, _, b4 = run_one(x4, g4, k2, prev_np=bad_prev, cut=64)
        assert (b4 & 4) and np.isnan(v4).all()

        # 0x8 broken pack seam
        c8, _, _, _ = run_one(x4, g4, k2)
        c8[1, 0] ^= 0x8000
        st8 = torch.zeros(1, dtype=torch.int32, device=dev)
        pk8 = torch.empty((2, 8 * k2), dtype=torch.int16, device=dev)
        fn_pack(torch.from_numpy(c8.view(np.int16).copy()).to(dev), k2, pk8, status=st8)
        assert int(st8.item()) == 8

        # T=257 failed-to-clean CTA reuse (tile 0 fails with 0x1 / 0x2; tiles 1..256 match clean ref bit-for-bit!)
        x_big, g_big = seeded_inputs(257, k2, 8888)
        c_ref, v_ref, _, b_ref = run_one(x_big, g_big, k2)
        assert b_ref == 0

        # Sticky bit preservation on clean T=257
        c_stk, v_stk, _, b_stk = run_one(x_big, g_big, k2, init_status=0x10)
        assert b_stk == 0x10 and np.array_equal(c_stk, c_ref) and np.array_equal(v_stk, v_ref)

        # Tile 0 fails with 0x1 (NaN) -> CTA 0 reuses history for tile 256 cleanly
        x_f1 = x_big.copy()
        x_f1[0, 7] = np.nan
        c_f1, v_f1, _, b_f1 = run_one(x_f1, g_big, k2)
        assert (b_f1 & 1) and np.isnan(v_f1[0]).all()
        assert np.array_equal(c_f1[1:], c_ref[1:]), f"k2={k2} CTA reuse 0x1 polluted codes"
        assert np.array_equal(v_f1[1:], v_ref[1:]), f"k2={k2} CTA reuse 0x1 polluted values"

        # Tile 0 fails with 0x2 (FP16 cost overflow) -> CTA 0 reuses history for tile 256 cleanly
        x_f2 = x_big.copy()
        g_f2 = g_big.copy()
        x_f2[0, :] = 0.0
        x_f2[0, 100] = 300.0
        g_f2[0, :] = 1.0
        c_f2, v_f2, _, b_f2 = run_one(x_f2, g_f2, k2)
        assert (b_f2 & 2) and np.isnan(v_f2[0]).all()
        assert np.array_equal(c_f2[1:], c_ref[1:]), f"k2={k2} CTA reuse 0x2 polluted codes"
        assert np.array_equal(v_f2[1:], v_ref[1:]), f"k2={k2} CTA reuse 0x2 polluted values"

    # Workspace boundary check at T=257
    for k2 in (2, 3, 5):                       # HIP adds a 4 KiB scratch slice to each block at k2 2 and 3
        ws_need = int(fn_ws(257, k2))
        assert ws_need == 256 * (1048576 + (4096 if torch.version.hip and k2 <= 3 else 0)), f"k2={k2} workspace: {ws_need}"
        x_wb, g_wb = seeded_inputs(257, k2, 111)
        _assert_raises(
            RuntimeError,
            lambda: fn_search(
                torch.from_numpy(x_wb).to(dev),
                torch.from_numpy(g_wb).to(dev),
                k2,
                torch.empty((257, 256), dtype=torch.int16, device=dev),
                torch.empty((257, 256), dtype=torch.float32, device=dev),
                torch.empty(ws_need - 256, dtype=torch.uint8, device=dev),
            ),
            "workspace smaller than required must fail",
        )
    manifest["integrity"]["cta_reuse_T257_0x1_0x2_pass"] = True

    # 4. Zero host sync with status supplied under torch.cuda.set_sync_debug_mode("error")
    x_s, g_s = seeded_inputs(64, 5, 314)
    xt, gt = torch.from_numpy(x_s).to(dev), torch.from_numpy(g_s).to(dev)
    co, vo = torch.empty((64, 256), dtype=torch.int16, device=dev), torch.empty((64, 256), dtype=torch.float32, device=dev)
    ws = torch.empty(fn_ws(64, 5), dtype=torch.uint8, device=dev)
    st = torch.zeros(1, dtype=torch.int32, device=dev)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        fn_search(xt, gt, 5, co, vo, ws, status=st)
        fn_pack(co, 5, torch.empty((64, 40), dtype=torch.int16, device=dev), status=st)
        no_sync_ok = True
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert no_sync_ok and int(st.item()) == 0
    manifest["integrity"]["zero_sync_with_status"] = True

    # 5. Python host-wrapper security, validation, and strict same-device equality checks
    if args.check_moe_batch:
        from prismaquant import utq_encode_fast as U

        DeviceEncoderContext = U.DeviceEncoderContext
        balance_store_scales = U.balance_store_scales
        encode_utq_linear_chunked = U.encode_utq_linear_chunked
        encode_utq_linear_fast = U.encode_utq_linear_fast
        encode_utq_moe_batch = U.encode_utq_moe_batch
        factor_gram = U.factor_gram
        k2_of = U.k2_of

        parity_records: dict[str, dict] = {}

        def _assert_encoded_exact(tag: str, got, ref) -> None:
            assert got.arm == ref.arm, f"{tag}: arm mismatch {got.arm!r} != {ref.arm!r}"
            t_eq = torch.equal(got.tensors["ext.trellis"].to(dev), ref.tensors["ext.trellis"].to(dev))
            su_eq = torch.equal(got.tensors["su"].to(dev), ref.tensors["su"].to(dev))
            sv_eq = torch.equal(got.tensors["sv"].to(dev), ref.tensors["sv"].to(dev))
            assert t_eq, f"{tag}: trellis mismatch"
            assert su_eq, f"{tag}: su mismatch"
            assert sv_eq, f"{tag}: sv mismatch"
            assert got.scale_dtype == ref.scale_dtype, f"{tag}: scale_dtype {got.scale_dtype} != {ref.scale_dtype}"
            assert got.scalar == ref.scalar, f"{tag}: scalar {got.scalar!r} != {ref.scalar!r}"
            p_diff = abs(got.proxy_error - ref.proxy_error)
            w_diff = abs(got.wire_proxy_error - ref.wire_proxy_error)
            assert got.proxy_error == ref.proxy_error, (
                f"{tag}: proxy_error mismatch got={got.proxy_error!r} ref={ref.proxy_error!r} diff={p_diff!r}"
            )
            assert got.wire_proxy_error == ref.wire_proxy_error, (
                f"{tag}: wire_proxy_error mismatch got={got.wire_proxy_error!r} ref={ref.wire_proxy_error!r} diff={w_diff!r}"
            )
            parity_records[tag] = {
                "arm": ref.arm,
                "scale_dtype": ref.scale_dtype,
                "scalar": ref.scalar,
                "proxy_ser": ref.proxy_error,
                "proxy_cmp": got.proxy_error,
                "proxy_abs_diff": p_diff,
                "proxy_exact": got.proxy_error == ref.proxy_error,
                "wire_ser": ref.wire_proxy_error,
                "wire_cmp": got.wire_proxy_error,
                "wire_abs_diff": w_diff,
                "wire_exact": got.wire_proxy_error == ref.wire_proxy_error,
                "tensors_exact": bool(t_eq and su_eq and sv_eq),
            }

        # (a) R1-1 (P0): Shifted-overlap rejection BEFORE chunking
        ctx1 = DeviceEncoderContext(dev, max_tiles=1)
        buf = torch.zeros((3, 256), dtype=torch.float32, device=dev)
        buf[1, 0] = float("nan")
        g_unit = torch.ones((2, 256), dtype=torch.float16, device=dev)
        _assert_raises(ValueError, lambda: ctx1.search_async(buf[:2], g_unit, 5, values_out=buf[1:]),
                       "shifted overlap x=buf[:2], values_out=buf[1:] must be rejected")
        assert bool(torch.isnan(buf[1, 0]).item()), "shifted overlap must not touch buf before raising"

        # (b) R1-2 (P0) & P2 device guard: Per-stream scratch isolation + unindexed "cuda" resolution
        ctx_unindexed = DeviceEncoderContext("cuda")
        assert ctx_unindexed.device == torch.device("cuda", torch.cuda.current_device()), (
            f"unindexed 'cuda' resolved to {ctx_unindexed.device}"
        )
        ctx = DeviceEncoderContext(dev)
        s1, s2 = torch.cuda.Stream(device=dev), torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s1):
            w1 = ctx._ensure_work(16, 5)
        with torch.cuda.stream(s2):
            w2 = ctx._ensure_work(16, 5)
        assert w1.data_ptr() != w2.data_ptr(), "concurrent streams must not share scratch workspace"
        torch.cuda.synchronize()

        # (c) M2 P1-4: Explicit arm="m1_a" production default + arm="m1_c" + invalid arm rejection
        assert U.DEFAULT_ARM == "m1_a", f"expected DEFAULT_ARM='m1_a', got {U.DEFAULT_ARM!r}"
        assert U._resolve_arm_params() == (0.0, "diag", 2.0 ** -14, "diag", 1)
        assert U._resolve_arm_params("m1_c") == (0.1, "piv", 1.0 / 256.0, "full_h", 2)
        _assert_raises(ValueError, lambda: U._resolve_arm_params("bogus_arm"), "invalid arm must fail")

        # (d) R1-4 (P1): Input validation & inconsistent scale mask rejection
        _assert_raises(ValueError, lambda: k2_of(2.0000000001), "perturbed rate must fail")
        _assert_raises(ValueError, lambda: k2_of(True), "bool rate must fail")
        _assert_raises(ValueError, lambda: factor_gram(torch.zeros((0, 0), device=dev)), "zero-dim Gram must fail")
        _assert_raises(ValueError, lambda: factor_gram(-torch.eye(16, device=dev)), "negative-diag Gram must fail")
        g_asym = torch.eye(16, device=dev)
        g_asym[0, 1] = 1.0
        _assert_raises(ValueError, lambda: factor_gram(g_asym), "asymmetric Gram must fail")
        g_nan = torch.eye(16, device=dev)
        g_nan[0, 0] = float("nan")
        _assert_raises(ValueError, lambda: factor_gram(g_nan), "NaN Gram must fail")
        _assert_raises(
            ValueError,
            lambda: balance_store_scales(
                torch.tensor([70000.0], device=dev),
                torch.tensor([0.0], device=dev),
                torch.tensor([True], device=dev),
                torch.tensor([False], device=dev),
            ),
            "inconsistent single-live-axis mask must fail",
        )

        # (e) R1-6 (P1) & P2 thread guard: TF32 isolation & restoration (serial + overlapping threads)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gf_ok = factor_gram(torch.eye(32, device=dev))
        assert torch.backends.cuda.matmul.allow_tf32 is True, "TF32 not restored after factor_gram"
        _assert_raises(ValueError, lambda: factor_gram(g_asym), "invalid Gram must fail")
        assert torch.backends.cuda.matmul.allow_tf32 is True, "TF32 not restored after exception"

        a_in_ev, b_in_ev, a_out_ev = threading.Event(), threading.Event(), threading.Event()
        thread_errs: list[BaseException] = []

        def _worker_a():
            try:
                with U._ieee_matmul_ctx():
                    assert torch.backends.cuda.matmul.allow_tf32 is False
                    assert torch.backends.cudnn.allow_tf32 is False
                    a_in_ev.set()
                    assert b_in_ev.wait(timeout=10.0), "timeout waiting for thread B"
                # Thread B is still inside _ieee_matmul_ctx -> TF32 MUST remain False
                assert torch.backends.cuda.matmul.allow_tf32 is False, "TF32 leaked early while thread B active"
                assert torch.backends.cudnn.allow_tf32 is False, "cuDNN TF32 leaked early while thread B active"
                a_out_ev.set()
            except BaseException as exc:
                thread_errs.append(exc)
                a_in_ev.set()
                a_out_ev.set()

        def _worker_b():
            try:
                assert a_in_ev.wait(timeout=10.0), "timeout waiting for thread A"
                with U._ieee_matmul_ctx():
                    assert torch.backends.cuda.matmul.allow_tf32 is False
                    assert torch.backends.cudnn.allow_tf32 is False
                    b_in_ev.set()
                    assert a_out_ev.wait(timeout=10.0), "timeout waiting for thread A exit"
                    assert torch.backends.cuda.matmul.allow_tf32 is False, "TF32 corrupted before thread B exit"
                    assert torch.backends.cudnn.allow_tf32 is False, "cuDNN TF32 corrupted before thread B exit"
            except BaseException as exc:
                thread_errs.append(exc)
                b_in_ev.set()

        ta = threading.Thread(target=_worker_a)
        tb = threading.Thread(target=_worker_b)
        ta.start()
        tb.start()
        ta.join(timeout=15.0)
        tb.join(timeout=15.0)
        assert not thread_errs, f"concurrent TF32 guard failed: {thread_errs!r}"
        assert torch.backends.cuda.matmul.allow_tf32 is True, "TF32 not restored after both threads exited"
        assert torch.backends.cudnn.allow_tf32 is True, "cuDNN TF32 not restored after both threads exited"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        # (f) R1-7 / R1-8 (P1): Two-slice [32, 16] (N=32 -> 2 slices of col_chunk=16, K=16) underflow
        #     pre-feedback exact parity + full post-encode exact parity across both arms {m1_a, m1_c}
        w_uf = torch.empty((32, 16), dtype=torch.float32, device=dev)
        w_uf[:, :8] = 2.0 ** -26
        w_uf[:, 8:] = 2.0 ** -27
        gf_uf = factor_gram(torch.eye(16, device=dev), actorder="nat")
        w_uf_t = w_uf.T.contiguous()
        for arm in ("m1_a", "m1_c"):
            eff_p_damp, eff_gain_src, eff_gain_floor, _, _ = U._resolve_arm_params(arm)
            _, p_uf = U._validate_p_out(None, 32, dev, eff_p_damp, "verify_uf")
            st_s, st_c = ctx.alloc_status(), ctx.alloc_status()
            pre_ser = U._prepare_pre_feedback_serial(
                ctx, w_uf_t, gf_uf, p_uf, 5, st_s,
                gain_src=eff_gain_src, order=6, gain_floor=eff_gain_floor, cover="none",
            )
            pre_chk = U._prepare_pre_feedback_chunked(
                ctx, w_uf, gf_uf, p_uf, 5, st_c,
                col_chunk=16, gain_src=eff_gain_src, order=6, gain_floor=eff_gain_floor, cover="none",
            )
            ctx.verify_status(st_s, "verify_uf_pre_serial")
            ctx.verify_status(st_c, "verify_uf_pre_chunked")
            assert pre_chk is not None
            assert torch.equal(pre_chk.u_init, pre_ser.u_init), f"uf[{arm}] pre-feedback u_init mismatch"
            assert torch.equal(pre_chk.v_init, pre_ser.v_init), f"uf[{arm}] pre-feedback v_init mismatch"
            assert torch.equal(pre_chk.u, pre_ser.u), f"uf[{arm}] pre-feedback u mismatch"
            assert torch.equal(pre_chk.sample, pre_ser.sample), f"uf[{arm}] pre-feedback z0 sample mismatch"
            assert torch.equal(pre_chk.physical, pre_ser.physical), f"uf[{arm}] pre-feedback physical mismatch"
            assert torch.equal(pre_chk.g_s, pre_ser.g_s), f"uf[{arm}] pre-feedback g_s mismatch"
            assert pre_chk.scalar == pre_ser.scalar, f"uf[{arm}] pre-feedback scalar mismatch"

            gref_uf = pre_ser.a_in * p_uf.sqrt()
            bp_ser = U._tile_gains_slice(ctx, gref_uf, pre_ser.u_eff, pre_ser.v_eff, eff_gain_floor)
            bp_s0 = U._tile_gains_slice(ctx, gref_uf[:, :16], pre_chk.u_eff, pre_chk.v_eff[:, :16], eff_gain_floor)
            bp_s1 = U._tile_gains_slice(ctx, gref_uf[:, 16:], pre_chk.u_eff, pre_chk.v_eff[:, 16:], eff_gain_floor)
            bp_chk = torch.cat([bp_s0, bp_s1], dim=1)
            assert bp_ser.shape == (1, 2, 256) and bp_chk.shape == (1, 2, 256)
            assert torch.equal(bp_chk, bp_ser), f"uf[{arm}] two-slice main tile gain b_p mismatch"

            if arm == "m1_a":
                # Verify omitted arm defaults to m1_a and matches explicit arm="m1_a"
                enc_uf_def = encode_utq_linear_fast(ctx, w_uf, gf_uf, 2.5, beta=0.0)
                enc_uf_ser = encode_utq_linear_fast(ctx, w_uf, gf_uf, 2.5, arm="m1_a", beta=0.0)
                _assert_encoded_exact("uf32x16_default_vs_m1_a", enc_uf_def, enc_uf_ser)
            else:
                enc_uf_ser = encode_utq_linear_fast(ctx, w_uf, gf_uf, 2.5, arm=arm, beta=0.0)
            enc_uf_chk = encode_utq_linear_chunked(
                ctx, w_uf, gf_uf, 2.5, arm=arm, col_chunk=16, beta=0.0, out_device=dev,
            )
            _assert_encoded_exact(f"uf32x16_2slice_{arm}", enc_uf_chk, enc_uf_ser)
        manifest["integrity"]["uf32x16_two_slice_pre_feedback_exact_pass"] = True

        # (g) R1-5 & R1-8 (P1): Strict 0-ULP same-device equality for MoE batch
        #     (normal + zero + silent + mixed dead) across arms {m1_a, m1_c}, actorders, beta
        rng = torch.Generator(device="cpu").manual_seed(42)
        K, N = 128, 96
        ws_list, gs_list, p_list = [], [], []
        for idx in range(6):
            w_e = torch.randn((N, K), generator=rng, dtype=torch.float32) * 0.05
            a_e = torch.randn((K, K), generator=rng, dtype=torch.float32)
            g_e = (a_e @ a_e.T) / K
            g_e = 0.5 * (g_e + g_e.T)
            p_e = torch.rand(N, generator=rng, dtype=torch.float32) + 0.1
            if idx == 3:
                w_e.zero_()                        # all-zero expert
            elif idx == 4:
                g_e.zero_()                        # silent-Gram expert with live weights
            elif idx == 5:
                w_e[:, 0:4] = 0.0                  # dead input rows
                w_e[10:14, :] = 0.0                # dead output columns
            ws_list.append(w_e)
            gs_list.append(g_e)
            p_list.append(p_e)

        for arm in ("m1_a", "m1_c"):
            for actorder in ("H_sum", "nat"):
                for beta in (0.0, 0.5):
                    batched = encode_utq_moe_batch(
                        ctx, ws_list, gs_list, 2.5, arm=arm, p_outs=p_list, beta=beta, actorder=actorder,
                    )
                    for e in range(len(ws_list)):
                        gf = factor_gram(gs_list[e].to(dev), actorder=actorder)
                        ser = encode_utq_linear_fast(ctx, ws_list[e], gf, 2.5, arm=arm, p_out=p_list[e], beta=beta)
                        _assert_encoded_exact(f"moe_{arm}_{actorder}_b{beta}_e{e}", batched[e], ser)
                    assert batched[3].proxy_error == 0.0 and batched[3].wire_proxy_error == 0.0
                    assert batched[3].scale_dtype == "fp16"
                    assert bool((batched[3].tensors["su"] == 0).all().item()) and bool((batched[3].tensors["sv"] == 0).all().item())
                    assert bool((batched[5].tensors["su"][:4] == 0).all().item()) and bool((batched[5].tensors["sv"][10:14] == 0).all().item())

        # (h) R1-8 (P1): Short-final-chunk column-chunked streaming head exact parity
        #     (N=208, K=128, col_chunk=64 -> 64+64+64+16) across arms {m1_a, m1_c} & both actorders
        w_head = torch.randn((208, 128), generator=rng, dtype=torch.float32) * 0.05
        w_head[:, 0:2] = 0.0
        w_head[192:195, :] = 0.0
        p_head = torch.rand(208, generator=rng, dtype=torch.float32) + 0.1
        for arm in ("m1_a", "m1_c"):
            for actorder in ("H_sum", "nat"):
                gf_h = factor_gram(gs_list[0].to(dev), actorder=actorder)
                ser_h = encode_utq_linear_fast(ctx, w_head, gf_h, 3.0, arm=arm, p_out=p_head, beta=0.5)
                chk_h = encode_utq_linear_chunked(
                    ctx, w_head, gf_h, 3.0, arm=arm, col_chunk=64, p_out=p_head, beta=0.5, out_device="cpu",
                )
                _assert_encoded_exact(f"chunked208_{arm}_{actorder}", chk_h, ser_h)

        manifest["wrapper_parity_cases"] = parity_records
        manifest["integrity"]["wrapper_proxy_exact_zero_ulp_pass"] = True
        manifest["integrity"]["wrapper_security_and_exact_parity_pass"] = True

    # 6. Compare against reference manifest if provided
    mismatches = []
    if args.ref:
        ref = json.loads(Path(args.ref).read_text())
        for k, v in ref["cases"].items():
            if manifest["cases"].get(k) != v:
                mismatches.append(f"case {k}: got {manifest['cases'].get(k)} != ref {v}")
        for k, v in ref["integrity"].items():
            if k.endswith("_ov_flags") and manifest["integrity"].get(k) != v:
                mismatches.append(f"integrity {k}: got {manifest['integrity'].get(k)} != ref {v}")
        manifest["ref_compare"] = {"ref": args.ref, "checked_cases": len(ref["cases"]), "mismatches": mismatches}

    manifest["elapsed_s"] = round(time.monotonic() - t0, 2)
    Path(args.out).write_text(json.dumps(manifest, indent=2))
    if mismatches:
        print(f"PARITY_FAIL: {len(mismatches)} mismatches: {mismatches[:5]}", flush=True)
        sys.exit(1)
    print(f"PARITY_PASS cases={len(manifest['cases'])} elapsed={manifest['elapsed_s']}s is_hip={manifest['is_hip']}", flush=True)


if __name__ == "__main__":
    main()
