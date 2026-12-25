#!/usr/bin/env python3
"""Exhaustive bitwise parity, CTA-reuse, security, and ABI integrity verifier for M3 urtq_encode.

Verifies:
  1. Codebook SHA-256 against ABI v1 digest.
  2. All 14 rates (k2 in 2..14, 16), persistent-grid batch sizes (T=1, 17, 65, 300),
     cuts {0, 32, 64, 128, 256}, affine in {False, True}, and finite ties.
  3. All 4 ABI Amendment B status bits (0x1, 0x2, 0x4, 0x8) + exact 0x2 boundary parity.
  4. T=257 failed-to-clean CTA reuse (tile 0 fails with 0x1 and 0x2 separately; tiles 1..256
     including CTA-0 reused tile 256 match clean references bit-for-bit) + sticky status + workspace bound.
  5. Zero host sync with status under torch.cuda.set_sync_debug_mode('error').
  6. Optional (--check-moe-batch) the host encoder prismaquant.urtq_encode_fast on this device:
     - per-stream workspace isolation and unindexed "cuda" normalization
     - IEEE matmul precision in the scope and its restoration after success and failure
     - exact (0-ULP ==) equality of trellis, scales, proxy and guard: a batch of experts (normal, zero, silent Gram,
       dead channels) against each expert alone, and column chunks of 256 and 512 against one chunk with a short last
       chunk, at feedback 0, 0.5 and 0.75, at 1, 1.5, 2.5 and 6 bits (the audit seeds 1, 4 and 21 of WS-3b R3 included)
     - the packed wire: the decode of the stored planes gives the proxy and the guard that the encoder reports
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
    fn_book = E.urtq_codeword_table
    fn_ws = E.urtq_trellis_search_workspace_bytes
    fn_search = E.urtq_trellis_search
    fn_pack = E.urtq_pack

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

    # 5. The host encoder: one loop, whose result depends on neither the batch nor the chunk width
    if args.check_moe_batch:
        from prismaquant import urtq_encode_fast as U, urtq_spec

        ctx = U.DeviceEncoderContext("cuda")
        assert ctx.device == torch.device("cuda", torch.cuda.current_device())
        streams = [torch.cuda.Stream(device=dev) for _ in range(2)]
        spaces = []
        for stream in streams:
            with torch.cuda.stream(stream):
                spaces.append(ctx._workspace(16, 5).data_ptr())
        assert spaces[0] != spaces[1], "two streams share one workspace"

        records: dict[str, dict] = {}

        def same(tag: str, got, ref) -> None:
            for name in ("ext.trellis", "su", "sv"):
                assert torch.equal(got.tensors[name].to(dev), ref.tensors[name].to(dev)), f"{tag}: {name} differs"
            for field in ("scale_dtype", "proxy_error", "guard", "beta", "sigma_reg", "floored_rows"):
                assert getattr(got, field) == getattr(ref, field), f"{tag}: {field} {getattr(got, field)!r} != {getattr(ref, field)!r}"
            records[tag] = {"proxy": ref.proxy_error, "guard": ref.guard.record(), "scale_dtype": ref.scale_dtype}

        matmul = torch.backends.cuda.matmul
        matmul.fp32_precision = "tf32"
        U.factor_gram(torch.eye(32, device=dev), 32)
        assert matmul.fp32_precision == "tf32", "precision not restored after success"
        _assert_raises(ValueError, lambda: U.factor_gram(-torch.eye(16, device=dev), 16), "negative-diagonal Gram")
        assert matmul.fp32_precision == "tf32", "precision not restored after failure"
        matmul.fp32_precision = "ieee"

        rng = torch.Generator().manual_seed(42)
        K, N = 128, 96
        ws_list, gs_list, p_list = [], [], []
        for idx in range(6):
            w_e = torch.randn((N, K), generator=rng) * 0.05
            a_e = torch.randn((K, K), generator=rng)
            ws_list.append(w_e)
            gs_list.append(a_e @ a_e.T / K)
            p_list.append(torch.rand(N, generator=rng) + 0.1)
        ws_list[3].zero_()                                   # an expert of zero weights
        gs_list[4].zero_()                                   # an expert without activation energy
        ws_list[5][:, 0:4], ws_list[5][10:14] = 0.0, 0.0     # dead input and output channels
        for max_beta in (0.0, 1.0):
            factors = [U.factor_gram(g.to(dev), 256 * (i + 1), is_moe_expert=True, max_beta=max_beta) for i, g in enumerate(gs_list)]
            for rate in (1, 1.5, 2.5, 6):
                batch = U.encode_urtq_batch(ctx, ws_list, factors, rate, p_outs=p_list)
                for e, got in enumerate(batch):
                    same(f"moe_b{factors[e].beta}_r{rate}_e{e}", got, U.encode_urtq_linear(ctx, ws_list[e], factors[e], rate, p_out=p_list[e]))
                assert batch[3].proxy_error == 0.0 and not batch[3].tensors["su"].any() and not batch[3].tensors["sv"].any()
                assert not batch[5].tensors["su"][:4].any() and not batch[5].tensors["sv"][10:14].any()

        for n, k, rate, seed in ((848, 128, 3, 1), (848, 64, 3, 4), (528, 16, 2.5, 21), (848, 128, 1, 7)):
            w_h = torch.randn((n, k), generator=torch.Generator().manual_seed(seed)) * 0.05
            w_h[:, 0:2], w_h[n - 10:n - 7] = 0.0, 0.0
            p_h = torch.rand(n, generator=rng) + 0.1
            gram = gs_list[0][:k, :k].to(dev)
            for max_beta in (0.0, 0.5, 1.0):
                factor = U.factor_gram(gram, 16 * k, max_beta=max_beta)
                whole = U.encode_urtq_linear(ctx, w_h, factor, rate, p_out=p_h)
                for chunk in (256, 512):
                    same(f"chunk{chunk}_{n}x{k}_r{rate}_b{factor.beta}",
                         U.encode_urtq_linear(ctx, w_h, factor, rate, p_out=p_h, col_chunk=chunk, out_device="cpu"), whole)
                t = whole.tensors
                w_hat = urtq_spec.render_urtq1(t["ext.trellis"], t["su"], t["sv"], rate)
                price = (0.9 * p_h + 0.1 * p_h.mean()).to(dev).double()[:, None]
                d = (w_hat - w_h.to(dev)).double()
                proxy = float((price * d * (d @ factor.h.double())).sum())
                assert abs(proxy - whole.proxy_error) <= 1e-5 * proxy, f"wire proxy {proxy} != {whole.proxy_error}"
                guard = U.guard_render(w_h.to(dev), w_hat, rate)
                assert guard.reasons == whole.guard.reasons and abs(guard.rel_frob - whole.guard.rel_frob) <= 1e-12 * guard.rel_frob

        w_uf = torch.full((32, 16), 2.0 ** -26)              # a sixth power below the FP32 range
        w_uf[:, 8:] = 2.0 ** -27
        uf = U.encode_urtq_linear(ctx, w_uf, U.factor_gram(torch.eye(16, device=dev), 512), 2.5)
        assert uf.tensors["su"].all() and uf.tensors["sv"].all() and not uf.guard.escape, uf.guard

        manifest["encoder_cases"] = records
        manifest["integrity"]["encoder_batch_and_chunk_exact"] = len(records)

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
