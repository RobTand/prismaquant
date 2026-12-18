"""CPU only, fake encoder. Budget two cores and 2 GiB per worker, including two writers or one child."""
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
import errno
import hashlib
import inspect
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save

from prismaquant import exl3_cache, exl3_encode, exl3_pool, io_engine, memory_management, mount_facts
from prismaquant.exl3_spec import MUL1_MULTIPLIER

MARKER = torch.tensor(MUL1_MULTIPLIER - (1 << 32), dtype=torch.int32)
Tier = namedtuple("Tier", "name bytes_per_second admits rdma max_bytes host_fits", defaults=(False, float("inf"), None))


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


class FakeQuantize:
    """Records each call and mutates its inputs in place, as exllamav3 1.7.4 does."""

    def __init__(self, **out):
        self.NO_SWAP, self.calls, self.finalize_calls, self.out = False, [], [], out

    def finalize_capture_H(self, h_data, args, verbose=False):
        if h_data.get("finalized"):
            return h_data.get("q_fallback", False), h_data["H"], h_data.get("L"), h_data["su"], h_data.get("diag")
        self.finalize_calls.append(SimpleNamespace(h_data=h_data, H=h_data["H"].clone(), no_swap=self.NO_SWAP,
                                                   args=dict(args), verbose=verbose))
        k = h_data["H"].shape[0]
        su = (torch.randn(k).sign() + 1e-5).sign().float().unsqueeze(1)
        h_data["H"].add_(1)
        q_fallback = h_data.get("count", 1) == 0
        L = None if q_fallback or args.get("scaled_hessian") else h_data["H"].clone()
        h_data.update(finalized=True, q_fallback=q_fallback, L=L, su=su, diag=h_data["H"].diagonal().clone())
        return q_fallback, h_data["H"], L, su, h_data["diag"]

    def _encode(self, weight, h_data, args, sv):
        k, n = weight.shape
        args["devices"].append("mutated")
        args.update(apply_out_scales=True, g_scale=1.5, q_fallback=bool(h_data.get("q_fallback")),
                    out_scales_hessian=False, zeros=False)
        suh = h_data["su"].flatten().half()
        svh = sv.flatten().half()
        trellis = (torch.zeros(k // 16, n // 16, int(16 * args["K"]), dtype=torch.int16)
                   if not args.get("no_pack") else torch.zeros(k, n, dtype=torch.int32))
        out = dict(suh=suh, svh=svh, mul1=MARKER, trellis=trellis)
        return {key: v for key, v in (out | self.out).items() if v is not None}

    def _record(self, kind, weights, h_datas, args_list):
        self.calls.append(SimpleNamespace(kind=kind, weights=[w.clone() for w in weights], h_datas=list(h_datas),
                                          H=[h["H"].clone() for h in h_datas], args=list(args_list),
                                          seen=[dict(a, devices=list(a["devices"])) for a in args_list],
                                          no_swap=self.NO_SWAP))

    def quantize_exl3(self, weight, h_data, args, return_weight_q, progress_str=None, verbose=False):
        if "seed" in args:
            torch.manual_seed(args["seed"])
        self.finalize_capture_H(h_data, args, verbose)
        sv = (torch.randn(weight.shape[1]).sign() + 1e-5).sign().float().unsqueeze(0)
        self._record("one", [weight], [h_data], [args])
        if self.out.get("raise"):
            raise RuntimeError("encoder failed")
        out = self._encode(weight, h_data, args, sv)
        return (weight * 2 if return_weight_q else None), 0.25, out

    def quantize_exl3_batch(self, weights, h_datas, args_list, progress_str=None, verbose=False):
        shared = all(h is h_datas[0] for h in h_datas)
        assert shared or all(w.shape == weights[0].shape for w in weights)
        for h, args in zip(h_datas, args_list):
            if "seed" in args:
                torch.manual_seed(args["seed"])
            self.finalize_capture_H(h, args, verbose)
        svs = []
        for w, args in zip(weights, args_list):
            if "seed" in args:
                torch.manual_seed(args["seed"])
            svs.append((torch.randn(w.shape[1]).sign() + 1e-5).sign().float().unsqueeze(0))
        self._record("batch", weights, h_datas, args_list)
        results = []
        for t, (h, args, sv) in enumerate(zip(h_datas, args_list, svs)):
            results.append((0.5, self._encode(weights[t], h, args, sv)))
            weights[t] = None
        return results


@pytest.fixture
def unified(monkeypatch):
    state = {"unified": False}
    monkeypatch.setattr(memory_management, "capability", lambda device: SimpleNamespace(unified=state["unified"]))
    return state


def hessian(n, seed=0):
    x = torch.randn(4 * n, n, generator=torch.Generator().manual_seed(seed))
    return dict(H=x.T @ x, count=4 * n, finalized=False)


def test_modules_import_without_torch_exllamav3_safetensors_or_tessera():
    subprocess.run([sys.executable, "-c", """
import sys
for name in ('torch', 'exllamav3', 'safetensors', 'numpy', 'tessera'):
    sys.modules[name] = None
from prismaquant import exl3_cache, exl3_encode
assert not any(m.startswith('prismaquant.tessera') for m in sys.modules)
"""], check=True)


def test_linear_is_transposed_padded_and_gets_fresh_arguments(unified):
    weight = torch.randn(130, 200, generator=torch.Generator().manual_seed(1)).bfloat16()
    bias, h_data, devices = torch.linspace(-1, 1, 130), hessian(200), ["cpu"]
    h_before, diag = h_data["H"].clone(), torch.rand(130, generator=torch.Generator().manual_seed(2))
    backend = FakeQuantize()
    result = exl3_encode.encode_linear(weight, h_data, 2.5, devices, bias=bias, out_hessian_diag=diag, sigma_reg=0.05,
                                       seed=7, backend=backend)
    call, = backend.calls
    fin, = backend.finalize_calls
    (dense,), (args,) = call.weights, call.seen
    assert dense.dtype == torch.float32 and dense.shape == (256, 256) and dense.is_contiguous()
    assert torch.equal(dense[:200, :130], weight.float().T) and not dense[200:].any() and not dense[:, 130:].any()
    assert fin.no_swap is False and fin.H.shape == (256, 256) and torch.equal(fin.H[:200, :200], h_before)
    assert not fin.H[200:].any() and not fin.H[:, 200:].any()
    assert args == dict(K=2.5, devices=["cpu"], mul1=True, apply_out_scales=None, no_refit=False,
                        out_hessian_diag=diag, sigma_reg=0.05, seed=7)
    assert args["out_hessian_diag"] is diag and call.no_swap is False and call.args[0]["devices"] == ["cpu", "mutated"]
    # The caller's Hessian, device list and arguments are untouched by the in-place encoder.
    assert torch.equal(h_data["H"], h_before) and h_data.keys() == {"H", "count", "finalized"}
    assert devices == ["cpu"] and not h_data["finalized"]
    assert (result.in_features, result.out_features, result.rate, result.scale_dtype) == (200, 130, 2.5, "fp16")
    assert result.tensors["bias"].dtype == torch.float16 and result.tensors["bias"].shape == (256,)
    assert torch.equal(result.tensors["bias"][:130], bias.half()) and not result.tensors["bias"][130:].any()
    assert result.quant_meta == dict(apply_out_scales=True, out_scales_hessian=False, g_scale=1.5, q_fallback=False,
                                     scale_alpha=1.0)
    assert result.proxy_error == .25 and result.weight_q is None and result.exl3_version is None
    exl3_encode.encode_linear(weight, h_data, 4, devices, refit_scales=False, backend=backend)
    assert backend.calls[-1].seen[0]["no_refit"] is True and backend.calls[-1].seen[0]["K"] == 4


def test_no_swap_follows_unified_memory_and_is_restored(unified):
    weight, backend = torch.ones(128, 128), FakeQuantize()
    for flag in (True, False):
        unified["unified"] = flag
        exl3_encode.encode_linear(weight, hessian(128), 2, ["cpu"], backend=backend)
        assert backend.calls[-1].no_swap is flag and backend.NO_SWAP is False
    unified["unified"] = True
    with pytest.raises(ValueError, match="NO_SWAP=False"):
        exl3_encode.encode_linear(weight, hessian(128), 2, ["cpu"], no_swap=False, backend=backend)
    assert len(backend.calls) == 2
    failing = FakeQuantize(**{"raise": True})
    failing.NO_SWAP = "prior"
    with pytest.raises(RuntimeError, match="encoder failed"):
        exl3_encode.encode_linear(weight, hessian(128), 2, ["cpu"], backend=failing)
    assert failing.calls[-1].no_swap is True and failing.NO_SWAP == "prior"


def test_mutation_is_opt_in_and_binds_factor_across_calls(unified):
    h_data, backend = hessian(128), FakeQuantize()
    w = torch.ones(128, 128)
    exl3_encode.encode_linear(w, h_data, 3, ["cpu"], seed=7, allow_mutate_h=True, backend=backend)
    assert backend.calls[0].h_datas[0] is h_data and h_data["finalized"] is True
    # Matching default sigma_reg=0.025 and explicit sigma_reg=0.025 succeeds without re-finalizing.
    exl3_encode.encode_linear(w, h_data, 4, ["cpu"], sigma_reg=0.025, seed=7, allow_mutate_h=True, backend=backend)
    assert len(backend.finalize_calls) == 1
    for mismatch in (dict(sigma_reg=0.05, seed=7), dict(seed=8), dict(seed=7, scaled_hessian=True)):
        with pytest.raises(ValueError, match="factor"):
            exl3_encode.encode_linear(w, h_data, 4, ["cpu"], allow_mutate_h=True, backend=backend, **mismatch)
    # Scaled -> unscaled and externally finalized unscaled with L=None are both refused.
    scaled_h = hessian(128)
    exl3_encode.encode_linear(w, scaled_h, 3, ["cpu"], scaled_hessian=True, allow_mutate_h=True, backend=backend)
    with pytest.raises(ValueError, match="factor"):
        exl3_encode.encode_linear(w, scaled_h, 4, ["cpu"], allow_mutate_h=True, backend=backend)
    scaled_h.pop(exl3_encode.FACTOR_KEY)
    with pytest.raises(ValueError, match="missing verified"):
        exl3_encode.encode_linear(w, scaled_h, 4, ["cpu"], allow_mutate_h=True, backend=backend)
    scaled_h[exl3_encode.FACTOR_KEY] = (0.025, None, False, exl3_encode.precision_mode())
    with pytest.raises(ValueError, match="missing factor L"):
        exl3_encode.encode_linear(w, scaled_h, 4, ["cpu"], allow_mutate_h=True, backend=backend)
    external_h = dict(hessian(128), finalized=True, q_fallback=False, L=torch.eye(128), su=torch.ones(128, 1))
    calls_before = len(backend.calls)
    with pytest.raises(ValueError, match="missing verified"):
        exl3_encode.encode_linear(w, external_h, 4, ["cpu"], allow_mutate_h=True, backend=backend)
    assert len(backend.calls) == calls_before


def test_distinct_hessian_dicts_do_not_share_cloned_storage(unified):
    hd = hessian(128)
    before = hd["H"].clone()
    backend = FakeQuantize()
    reqs = [dict(weight=torch.ones(128, 128), H_data=hd, rate=3, devices=["cpu"]),
            dict(weight=torch.ones(128, 128), H_data=hd.copy(), rate=3, devices=["cpu"], sigma_reg=0.1)]
    exl3_encode.encode_linear_batch(reqs, backend=backend)
    call, = backend.calls
    assert call.h_datas[0] is not call.h_datas[1]
    assert call.h_datas[0]["H"].data_ptr() != call.h_datas[1]["H"].data_ptr()
    assert torch.equal(hd["H"], before)


def test_device_normalization_and_hessian_staging(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    assert exl3_encode._normalize_device("cuda") == torch.device("cuda:2")
    assert exl3_encode._normalize_device("cuda:1") == torch.device("cuda:1")
    with pytest.raises(ValueError, match="invalid device"):
        exl3_encode._normalize_device(True)
    # CPU Hessian is moved onto the target device, H_swap_device is cleared, and meta/packed dims are checked.
    moved = []
    orig_to = torch.Tensor.to

    def spy_to(self, *a, **kw):
        if a and a[0] == torch.device("meta"):
            moved.append(tuple(self.shape))
        return orig_to(self, *a, **kw)

    monkeypatch.setattr(torch.Tensor, "to", spy_to)
    hd = dict(H=torch.ones(100, 100), count=4, finalized=False, H_swap_device="cpu")
    with pytest.raises(ValueError, match="meta Hessian"):
        exl3_encode._pad_and_stage_h(dict(H=torch.empty(100, 100, device="meta")), 100, 128, torch.device("cpu"))
    meta_h = dict(H=torch.empty(128, 128, device="meta"))
    exl3_encode._pad_and_stage_h(meta_h, 100, 128, torch.device("cuda:2"))
    assert meta_h["device"] == torch.device("cuda:2")
    with pytest.raises(ValueError, match="packed Hessian"):
        exl3_encode._pad_and_stage_h(dict(H=torch.ones(16), packed=True, n=100), 100, 128, torch.device("cpu"))
    exl3_encode._pad_and_stage_h(hd, 100, 128, torch.device("meta"))
    assert "H_swap_device" not in hd and moved == [(100, 100)] and hd["H"].shape == (128, 128)


def test_seeded_single_and_batch_share_exact_sign_stream(unified):
    w0, w1 = torch.ones(128, 128), torch.full((128, 128), 2.0)
    hd0, hd1 = hessian(128, 1), hessian(128, 2)
    s0 = exl3_encode.encode_linear(w0, hd0, 3, ["cpu"], seed=42, backend=FakeQuantize())
    b_res = exl3_encode.encode_linear_batch(
        [dict(weight=w0, H_data=hd0, rate=3, devices=["cpu"], seed=42),
         dict(weight=w1, H_data=hd1, rate=3, devices=["cpu"], seed=99)],
        backend=FakeQuantize(),
    )
    assert torch.equal(s0.tensors["suh"], b_res[0].tensors["suh"])
    assert torch.equal(s0.tensors["svh"], b_res[0].tensors["svh"])
    b_wq = exl3_encode.encode_linear_batch(
        [dict(weight=w0, H_data=hd0, rate=3, devices=["cpu"], seed=42),
         dict(weight=w1, H_data=hd1, rate=3, devices=["cpu"], seed=99)],
        return_weight_q=True, backend=FakeQuantize(),
    )
    assert torch.equal(s0.tensors["suh"], b_wq[0].tensors["suh"])
    assert torch.equal(s0.tensors["svh"], b_wq[0].tensors["svh"])


def test_zero_scale_refused_on_live_channel_and_allowed_on_dead_or_padded(unified):
    w = torch.ones(100, 128)
    w[0] = 2.0 ** -30  # Live output row whose FP16 scale underflowed to zero.
    svh = torch.ones(128, dtype=torch.half)
    svh[0] = 0.0
    with pytest.raises(ValueError, match="live output channel"):
        exl3_encode.encode_linear(w, hessian(128), 4, ["cpu"], backend=FakeQuantize(svh=svh))
    suh = torch.ones(128, dtype=torch.half)
    suh[3] = 0.0
    with pytest.raises(ValueError, match="live input channel"):
        exl3_encode.encode_linear(w, hessian(128), 4, ["cpu"], backend=FakeQuantize(suh=suh))
    # Dead output row 0 and padded row 120 may both have zero scale.
    w[0] = 0.0
    svh[120] = 0.0
    res = exl3_encode.encode_linear(w, hessian(128), 4, ["cpu"], backend=FakeQuantize(svh=svh))
    assert res.tensors["svh"][0] == 0 and res.tensors["svh"][120] == 0


def test_bf16_fallback_emits_trellis_ext(unified, tmp_path):
    wide = torch.ones(128, dtype=torch.float32)
    wide[0] = 2.0 ** -30
    res = exl3_encode.encode_linear(torch.ones(128, 128), hessian(128), 4, ["cpu"], allow_bf16=True,
                                    backend=FakeQuantize(suh=wide, svh=torch.ones(128, dtype=torch.float32)))
    assert res.scale_dtype == "bf16" and "trellis_ext" in res.tensors and "trellis" not in res.tensors
    cache, k = exl3_cache.Exl3Cache(tmp_path), key(rate=4)
    pin = cache.put_tensors(k, res.tensors)
    assert cache.get(k) == pin


def test_batch_keeps_a_cloned_shared_hessian_shared(unified):
    shared, backend = hessian(128), FakeQuantize()
    before = shared["H"].clone()
    requests = [dict(weight=torch.ones(out, 128), H_data=shared, rate=3, devices=["cpu"]) for out in (128, 256, 128)]
    results = exl3_encode.encode_linear_batch(requests, backend=backend)
    call, = backend.calls
    h_datas, args = call.h_datas, call.args
    assert call.kind == "batch" and [w.shape[1] for w in call.weights] == [128, 256, 128]
    assert h_datas[0] is h_datas[1] is h_datas[2] and h_datas[0] is not shared
    assert torch.equal(shared["H"], before) and len({id(a) for a in args} | {id(a["devices"]) for a in args}) == 6
    assert [r.out_features for r in results] == [128, 256, 128] and {r.proxy_error for r in results} == {.5}
    with pytest.raises(ValueError, match="share a Hessian"):
        exl3_encode.encode_linear_batch([requests[0], dict(requests[1], sigma_reg=0.1)], backend=backend)


@pytest.mark.parametrize("change", ["H_out", "rate", "return_weight_q", "shape", "no_pack"])
def test_batch_routes_each_linear_when_the_batch_would_drop_a_request(unified, change):
    backend, h_out = FakeQuantize(), torch.eye(100)
    requests = [dict(weight=torch.ones(100, 128), H_data=hessian(128, seed), rate=2, devices=["cpu"]) for seed in (1, 2)]
    options = {}
    if change == "H_out":
        requests[1]["H_out"] = h_out
    elif change == "rate":
        requests[1]["rate"] = 2.5
    elif change == "shape":
        requests[1]["weight"] = torch.ones(300, 128)
    elif change == "no_pack":
        requests[1]["no_pack"] = True
    else:
        options["return_weight_q"] = True
    results = exl3_encode.encode_linear_batch(requests, backend=backend, **options)
    assert [c.kind for c in backend.calls] == ["one", "one"] and [r.proxy_error for r in results] == [.25, .25]
    if change == "H_out":
        sent = backend.calls[1].seen[0]["H_out"]
        assert sent.shape == (128, 128) and torch.equal(sent[:100, :100], h_out) and sent.sum() == 100
    if change == "return_weight_q":
        assert torch.equal(results[0].weight_q, 2 * backend.calls[0].weights[0])
    same = [dict(r, H_data=hessian(128, 3)) for r in requests[:1]] * 2
    exl3_encode.encode_linear_batch(same, backend=backend)
    assert backend.calls[-1].kind == "batch"


@pytest.mark.parametrize("bad", [
    dict(codebook="mcg"), dict(mcg=True), dict(mul1=False), dict(refit_scales=1), dict(apply_out_scales=0),
    dict(devices=[]), dict(devices="cpu"), dict(rate=4.0), dict(rate=4.5), dict(out_hessian_diag=-torch.ones(100)),
    dict(out_hessian_diag=torch.ones(99)), dict(out_hessian_diag=torch.ones(100, 1)), dict(H_out=torch.ones(100, 99)),
    dict(H_out=torch.full((100, 100), torch.nan)), dict(weight=torch.full((100, 128), torch.inf)),
    dict(weight=torch.ones(128)), dict(bias=torch.ones(99)), dict(bias=torch.full((100,), 1e6)),
    dict(H_data=hessian(127)), dict(weight=torch.ones(100, 100), H_data=dict(hessian(100), finalized=True)),
    dict(H_data={}),
])
def test_invalid_requests_refuse_before_the_encoder(unified, bad):
    backend = FakeQuantize()
    request = dict(weight=torch.ones(100, 128), H_data=hessian(128), rate=4, devices=["cpu"]) | bad
    with pytest.raises(ValueError):
        exl3_encode.encode_linear(backend=backend, **request)
    assert not backend.calls


@pytest.mark.parametrize("out", [
    dict(mul1=None), dict(trellis=None), dict(mcg=MARKER), dict(mul1=MARKER + 1), dict(mul1=MARKER.reshape(1)),
    dict(trellis=torch.zeros(8, 8, 32, dtype=torch.int16)), dict(suh=torch.ones(64, dtype=torch.half)),
    dict(svh=torch.full((128,), torch.inf, dtype=torch.half)),
])
def test_encoder_output_must_match_the_priced_mul1_layout(unified, out):
    with pytest.raises(ValueError):
        exl3_encode.encode_linear(torch.ones(128, 128), hessian(128), 4, ["cpu"], backend=FakeQuantize(**out))


def test_fp16_scales_balance_without_drift_or_fail_closed():
    su, sv = torch.tensor([1., -2., 0.], dtype=torch.half), torch.tensor([.5, 0., -3.], dtype=torch.half)
    assert exl3_encode.balance_and_cast_scales(su, sv) == (su, sv, "fp16", 1.0)
    su32 = torch.tensor([2.**-20, -2.**-18, 0.])
    sv32 = torch.tensor([1., -4., 0., 2.])
    a, b, dtype, alpha = exl3_encode.balance_and_cast_scales(su32, sv32)
    # The FP16 interval is [64, 16384]; sqrt(v_max / u_max) = 1024 lies inside it.
    assert (dtype, alpha, a.dtype, b.dtype) == ("fp16", 1024, torch.float16, torch.float16)
    assert torch.equal(a, torch.tensor([2.**-10, -2.**-8, 0.], dtype=torch.half))
    assert torch.equal(b, torch.tensor([2.**-10, -2.**-8, 0., 2.**-9], dtype=torch.half))
    wide = torch.tensor([2.**-30, -1.])  # A range of 2**30 exceeds every normal FP16 interval.
    with pytest.raises(ValueError, match="strict profile"):
        exl3_encode.balance_and_cast_scales(wide, sv32)
    a, b, dtype, alpha = exl3_encode.balance_and_cast_scales(wide, sv32, allow_bf16=True)
    assert (dtype, alpha) == ("bf16", 1.0) and torch.equal(a, wide.bfloat16()) and torch.equal(b, sv32.bfloat16())
    with pytest.raises(ValueError, match="strict profile"):  # A zero side cannot rescue the other side.
        exl3_encode.balance_and_cast_scales(torch.tensor([1e5]), torch.zeros(2))
    for bad in (torch.tensor([1., torch.nan]), torch.tensor([torch.inf, 1.])):
        with pytest.raises(ValueError, match="not finite"):
            exl3_encode.balance_and_cast_scales(bad, sv32, allow_bf16=True)


def test_subnormal_encoder_scales_are_rebalanced(unified):
    suh = torch.full((128,), 2.**-20, dtype=torch.half)
    result = exl3_encode.encode_linear(torch.ones(128, 128), hessian(128), 4, ["cpu"],
                                       backend=FakeQuantize(suh=suh, svh=torch.full((128,), 4., dtype=torch.half)))
    # sqrt(4 / 2**-20) = 2**11 lies inside the FP16 interval [2**6, 2**16].
    assert result.quant_meta["scale_alpha"] == 2.**11 and result.scale_dtype == "fp16"
    assert torch.equal(result.tensors["suh"], torch.full((128,), 2.**-9, dtype=torch.half))
    assert torch.equal(result.tensors["svh"], torch.full((128,), 2.**-9, dtype=torch.half))


def key(**changes):
    return exl3_cache.CacheKey(**dict(unit="model.layers.0.mlp.down_proj", rate=2.5, codebook="mul1", source_id="src",
                                      cal_id="cal", exl3_version="1.7.4", sigma_reg=0.025, seed=0,
                                      out_scales_mode="auto", precision="ieee_fp32") | changes)


@pytest.mark.parametrize("bad", [dict(unit=u) for u in ("", ".", "..", "../x", "a/b", "a\\b", ".hidden", "a\0b")]
                         + [dict(rate=4.0), dict(rate=True), dict(sigma_reg=0), dict(sigma_reg=float("nan")),
                            dict(sigma_reg=float("inf")), dict(seed=True), dict(codebook="mcg"), dict(cal_id=""),
                            dict(precision="bf16")])
def test_cache_key_is_strict(bad):
    with pytest.raises(ValueError):
        key(**bad)


def _valid_tensors(rate=2.5, in_pad=128, out_pad=128, *, bf16=False, bias=False):
    dtype = torch.bfloat16 if bf16 else torch.half
    name = "trellis_ext" if bf16 else "trellis"
    out = {name: torch.arange((in_pad // 16) * (out_pad // 16) * int(16 * rate), dtype=torch.int16).reshape(
        in_pad // 16, out_pad // 16, int(16 * rate)),
        "suh": torch.ones(in_pad, dtype=dtype), "svh": -torch.ones(out_pad, dtype=dtype), "mul1": MARKER}
    if bias:
        out["bias"] = torch.zeros(out_pad, dtype=torch.half)
    return out


def test_cache_publishes_once_and_reads_only_the_header(tmp_path, monkeypatch):
    assert key(sigma_reg=-0.0).text() == key(sigma_reg=0.0).text()
    cache, k = exl3_cache.Exl3Cache(tmp_path), key()
    tensors = _valid_tensors(2.5)
    assert cache.get(k) is None and cache.load_tensors(k) is None
    pin = cache.put_tensors(k, tensors, meta=dict(proxy_error=.25))
    path = tmp_path / k.path
    assert pin == dict(path="model.layers.0.mlp.down_proj/EXL3_K2P5-ieee_fp32.safetensors", size=path.stat().st_size)
    assert os.listdir(path.parent) == [path.name]
    inode = path.stat().st_ino
    assert cache.put_tensors(k, tensors, meta=dict(proxy_error=.25)) == pin and path.stat().st_ino == inode
    with pytest.raises(ValueError, match="pinned size"):
        cache.put_tensors(k, _valid_tensors(2.5, 256, 128))
    other = key(source_id="oth")
    assert cache.get(other) is None
    with pytest.raises(ValueError, match="different EXL3 cache entry"):
        cache.put_tensors(other, tensors, meta=dict(proxy_error=.25))
    reads = []
    pread = os.pread
    monkeypatch.setattr(os, "pread", lambda fd, n, offset: reads.append(n) or pread(fd, n, offset))
    assert cache.get(k, size=pin["size"]) == pin
    header = int.from_bytes(path.read_bytes()[:8], "little")
    assert reads == [8, header] and sum(reads) < pin["size"] - 4096
    loaded, meta = cache.load_tensors(k)
    assert meta == dict(proxy_error=.25) and loaded.keys() == tensors.keys()
    assert all(torch.equal(loaded[n], t) for n, t in tensors.items())
    with pytest.raises(ValueError, match="pinned size"):
        cache.get(k, size=pin["size"] + 1)


def test_cache_hashes_no_payload(tmp_path, monkeypatch):
    source = inspect.getsource(exl3_cache)
    assert "hashlib" not in source and "sha256" not in source.lower()
    def refuse(*args, **kwargs):
        raise AssertionError("payload hashed")
    for name in ("sha256", "new", "file_digest"):
        monkeypatch.setattr(hashlib, name, refuse)
    cache, k = exl3_cache.Exl3Cache(tmp_path), key()
    pin = cache.put_tensors(k, _valid_tensors(2.5, bias=True))
    assert cache.get(k) == pin and cache.load_tensors(k)[1] is None


def test_cache_refuses_symlinks_and_corrupt_files(tmp_path):
    cache, k = exl3_cache.Exl3Cache(tmp_path / "pool"), key()
    pin = cache.put_tensors(k, _valid_tensors(2.5))
    real = tmp_path / "pool" / pin["path"]
    (tmp_path / "pool" / "linked").symlink_to(real.parent)
    with pytest.raises(ValueError, match="regular path"):
        cache.get(key(unit="linked"))
    (tmp_path / "pool" / "file").mkdir()
    (tmp_path / "pool" / "file" / real.name).symlink_to(real)
    with pytest.raises(ValueError, match="regular path"):
        cache.get(key(unit="file"))
    payload = real.read_bytes()
    dup_hdr = b'{"__metadata__":{"schema":"prismaquant.exl3_cache.v2","key":"' + key(unit="dup").text().encode().replace(b'"', b'\\"') + b'"},"mul1":{"dtype":"I32","shape":[],"data_offsets":[0,4]},"mul1":{"dtype":"I32","shape":[],"data_offsets":[0,4]}}'
    gap_hdr = b'{"__metadata__":{"schema":"prismaquant.exl3_cache.v2","key":"' + key(unit="gap").text().encode().replace(b'"', b'\\"') + b'"},"mul1":{"dtype":"I32","shape":[],"data_offsets":[4,8]}}'
    empty_hdr = b'{"__metadata__":{"schema":"prismaquant.exl3_cache.v2","key":"' + key(unit="empty_inv").text().encode().replace(b'"', b'\\"') + b'"}}'
    wrong_suffix = _valid_tensors(2.5)
    wrong_suffix["trellis_ext"] = wrong_suffix.pop("trellis")
    for unit, data in (
        ("short", payload[:-1]), ("long", payload + b"\0"), ("garbage", b"\xff" * 64),
        ("huge", (10**9).to_bytes(8, "little") + payload[8:]), ("empty", b""),
        ("schema", save(_valid_tensors(2.5), metadata=dict(schema="v0", key=key(unit="schema").text()))),
        ("wrong_rate", save(_valid_tensors(4), metadata=cache.metadata(key(unit="wrong_rate")))),
        ("missing_scales", save(dict(mul1=MARKER), metadata=cache.metadata(key(unit="missing_scales")))),
        ("wrong_suffix", save(wrong_suffix, metadata=cache.metadata(key(unit="wrong_suffix")))),
        ("dup", len(dup_hdr).to_bytes(8, "little") + dup_hdr + b"\0" * 4),
        ("gap", len(gap_hdr).to_bytes(8, "little") + gap_hdr + b"\0" * 8),
        ("empty_inv", len(empty_hdr).to_bytes(8, "little") + empty_hdr),
    ):
        (tmp_path / "pool" / unit).mkdir()
        (tmp_path / "pool" / unit / real.name).write_bytes(data)
        with pytest.raises(ValueError, match="corrupt"):
            cache.get(key(unit=unit))


def test_cache_publication_leaves_no_partial_file(tmp_path, monkeypatch):
    cache, k = exl3_cache.Exl3Cache(tmp_path), key()
    def fail(*args, **kwargs):
        raise OSError("link failed")
    monkeypatch.setattr(os, "link", fail)
    with pytest.raises(OSError, match="link failed"):
        cache.put_tensors(k, _valid_tensors(2.5))
    assert os.listdir(tmp_path / k.unit) == []
    with pytest.raises(ValueError, match="does not bind"):
        cache.put_bytes(k, save(_valid_tensors(2.5), metadata=cache.metadata(key(seed=1))))


def test_precision_scopes_the_factor_the_encode_and_the_key(unified, tmp_path, monkeypatch):
    w, backend = torch.ones(128, 128), FakeQuantize()
    h_data, prior = hessian(128), torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        tf32 = exl3_encode.encode_linear(w, h_data, 3, ["cpu"], seed=7, allow_mutate_h=True, backend=backend)
        assert tf32.precision == "tf32" and h_data[exl3_encode.FACTOR_KEY][-1] == "tf32"
        torch.set_float32_matmul_precision("highest")
        with pytest.raises(ValueError, match="factor"):  # a TF32 factor never serves an IEEE encode
            exl3_encode.encode_linear(w, h_data, 4, ["cpu"], seed=7, allow_mutate_h=True, backend=backend)
    finally:
        torch.set_float32_matmul_precision(prior)
    for samples in (["ieee_fp32", "tf32"], ["ieee_fp32", "ieee_fp32", "tf32"]):
        monkeypatch.setattr(exl3_encode, "precision_mode", iter(samples).__next__)
        with pytest.raises(ValueError, match="matmul mode changed"):
            exl3_encode.encode_linear(w, hessian(128), 3, ["cpu"], seed=7, backend=FakeQuantize())
    cache = exl3_cache.Exl3Cache(tmp_path)
    with pytest.raises(ValueError, match="precision"):
        cache.put_encoded(key(rate=3), tf32)
    pin = cache.put_encoded(key(rate=3, precision="tf32"), tf32)
    assert pin["path"].endswith("-tf32.safetensors") and cache.get(key(rate=3)) is None


def _tiers(tmp_path, **caps):
    out = [Tier("device", float("inf"), bool)]
    for name, rate, rdma in (("unmounted", 2e10, True), ("rdma", 1.1e10, True), ("nvme0", 1.2e9, False),
                             ("nvme1", 1.2e9, False), ("nfs", 1e8, False)):
        (tmp_path / name).mkdir(parents=True)
        out.append(Tier(str(tmp_path / name), rate, bool, rdma, max_bytes=caps.get(name, float("inf"))))
    return out


def test_scratch_requires_nfs_over_rdma_on_the_open_mount(tmp_path):
    table = tmp_path / "mountinfo"
    table.write_text("1 0 8:1 / / rw - ext4 disk rw\n60 1 0:60 / / rw - nfs4 server:/data rw,proto=rdma\n")
    with pytest.raises(ValueError, match="NFS mount over RDMA"):
        mount_facts.require_scratch_root(tmp_path, rdma=True, table=table, read_mount_id=lambda fd: 1)
    assert mount_facts.require_scratch_root(tmp_path, rdma=True, table=table, read_mount_id=lambda fd: 60) == (
        tmp_path.resolve(), 60)


def test_pool_sorts_declared_bandwidth_and_pins_only_on_discrete(tmp_path):
    slow, fast = tmp_path / "slow", tmp_path / "pinned"
    slow.mkdir()
    fast.mkdir()
    tiers = [Tier(str(slow), 1e8, bool), Tier(str(fast), 1e10, bool)]
    cache = exl3_cache.Exl3Cache(tiers)
    assert cache.pin is False
    pin = cache.put_tensors(key(), _valid_tensors())
    assert (fast / pin["path"]).is_file() and not list(slow.iterdir())
    assert exl3_cache.Exl3Cache([Tier("pinned", 1e11, bool), *tiers]).pin is True
    with pytest.raises(ValueError, match="duplicate EXL3 pool"):
        exl3_cache.Exl3Cache([fast, slow / ".." / "pinned"])


def test_pools_follow_bandwidth_and_skip_unmounted_rdma(tmp_path, monkeypatch):
    cache = exl3_cache.Exl3Cache(_tiers(tmp_path / "a"))
    assert [os.path.basename(p) for p, _, _ in cache.pools] == ["nvme0", "nvme1", "nfs"]
    # Both directories have the same device. Only one still has the verified mount ID.
    monkeypatch.setattr(exl3_pool, "_rdma_mount_id", lambda p: 60 if Path(p).name == "unmounted" else 61)
    monkeypatch.setattr(exl3_pool, "_pool_mount_id", lambda fd: 61)
    submitted, submit = [], io_engine.ENGINE.submit
    monkeypatch.setattr(io_engine.ENGINE, "submit", lambda fn, *a: submitted.append(fn.__name__) or submit(fn, *a))
    cache = exl3_cache.Exl3Cache(_tiers(tmp_path / "b"))
    assert [os.path.basename(p) for p, _, _ in cache.pools] == ["unmounted", "rdma", "nvme0", "nvme1", "nfs"]
    keys = [key(unit=f"layer{i}", precision=p) for i in range(4) for p in ("ieee_fp32", "tf32")]
    for k in keys:
        cache.put_tensors(k, _valid_tensors(2.5), meta=dict(precision=k.precision))
    assert {d.name for d in (tmp_path / "b").iterdir() if any(d.iterdir())} == {"rdma"}
    seen = []
    loads = cache.prefetch(seen.append(k) or k for k in keys)
    first = next(loads)
    assert seen == keys[:2]
    assert [m for _, m in (first, *loads)] == [dict(precision=k.precision) for k in keys]
    assert "drain" in submitted and submitted.count("load_tensors") == len(keys)


@pytest.mark.parametrize("error", [OSError(errno.ESTALE, "stale"), ValueError("no mount ID")])
def test_unreadable_mount_id_skips_rdma(tmp_path, monkeypatch, error):
    def unavailable(fd):
        raise error

    monkeypatch.setattr(exl3_pool, "_rdma_mount_id", lambda p: 60)
    cache = exl3_cache.Exl3Cache(_tiers(tmp_path)[2:4])
    monkeypatch.setattr(exl3_pool, "_pool_mount_id", unavailable)
    pin = cache.put_tensors(key(), _valid_tensors())
    assert cache.get(key()) == pin and (tmp_path / "nvme0" / key().path).is_file()
    assert not list((tmp_path / "rdma").iterdir())


@pytest.mark.parametrize("code", [errno.ENOENT, errno.ESTALE])
@pytest.mark.parametrize("during", ["scan", "admission"])
def test_unavailable_pool_invalidates_byte_count_and_spills(tmp_path, monkeypatch, code, during):
    def unavailable(_):
        raise OSError(code, "pool unavailable")

    fast, _, slow = _tiers(tmp_path)[-3:]
    if during == "scan":
        scan = exl3_cache._pool_bytes
        monkeypatch.setattr(exl3_cache, "_pool_bytes", lambda fd: unavailable(fd)
                            if os.path.samestat(os.fstat(fd), os.stat(fast.name)) else scan(fd))
    else:
        warm = exl3_cache.Exl3Cache([fast])
        assert warm._reserve(0, 1)
        warm._release(0, 1, False)
        assert warm._budgets[0].used == 0
        fast = fast._replace(admits=unavailable)
    cache = exl3_cache.Exl3Cache([fast, slow])
    pin = cache.put_tensors(key(), _valid_tensors())
    assert cache._budgets[0].used is None and cache._budgets[0].held == 0
    assert (Path(slow.name) / key().path).stat().st_size == pin["size"] and not list(Path(fast.name).iterdir())


def test_pools_charge_entries_and_puts_in_flight(tmp_path):
    probe = exl3_cache.Exl3Cache(tmp_path / "probe")
    size = probe.put_tensors(key(), _valid_tensors(2.5))["size"]
    tiers = [t for t in _tiers(tmp_path / "c", nvme0=size * 3 // 2, nvme1=size * 3 // 2) if not t.rdma]
    cache = exl3_cache.Exl3Cache(tiers)
    for i in range(3):
        cache.put_tensors(key(unit=f"u{i}"), _valid_tensors(2.5))
    counts = {d: len(os.listdir(tmp_path / "c" / d)) for d in ("nvme0", "nvme1", "nfs")}
    assert counts == {"nvme0": 1, "nvme1": 1, "nfs": 1}
    del cache
    fresh = exl3_cache.Exl3Cache(tiers)
    assert not fresh._reserve(0, size) and not fresh._reserve(1, size) and fresh._reserve(2, size)
    fresh._release(2, size, False)
    empty = exl3_cache.Exl3Cache([t for t in _tiers(tmp_path / "d", nvme0=size * 3 // 2) if t.name.endswith("nvme0")])
    assert empty._reserve(0, size) and not empty._reserve(0, size)  # a put in flight holds its bytes
    empty._release(0, size, False)
    assert empty._reserve(0, size)
    empty._release(0, size, False)


def test_pinned_load_refuses_beyond_host(tmp_path):
    tiers = [Tier("pinned", 1e10, bool), Tier(str(tmp_path), 1e9, bool, host_fits=lambda n: n <= 4096)]
    cache = exl3_cache.Exl3Cache(tiers)
    assert cache.pin
    cache.put_tensors(key(), _valid_tensors(2.5))
    with pytest.raises(MemoryError, match="pinned"):
        cache.load_tensors(key())
    assert cache._pinned == 0


def test_two_readers_share_rounded_pinned_budget(tmp_path, monkeypatch):
    tiers = [Tier("pinned", 1e10, bool), Tier(str(tmp_path), 1e9, bool, host_fits=lambda n: n <= 6144)]
    first, second = exl3_pool.Exl3Reader(tiers), exl3_pool.Exl3Reader(tiers)
    allocate = torch.empty

    def pinned(size, *, dtype, pin_memory):
        assert pin_memory and second._pinned == 4096
        return allocate(size, dtype=dtype)

    monkeypatch.setattr(torch, "empty", pinned)
    _, held = first._host_buffer(3000)
    try:
        with pytest.raises(MemoryError, match="pinned"):
            second._host_buffer(3000)
    finally:
        first._release_pinned(held)
    assert second._pinned == 0
    def refuse(*args, **kwargs):
        raise MemoryError("allocation failed")
    monkeypatch.setattr(torch, "empty", refuse)
    with pytest.raises(MemoryError, match="allocation failed"):
        first._host_buffer(3000)
    assert second._pinned == 0


def test_concurrent_caches_share_initial_scan_and_reservation(tmp_path, monkeypatch):
    a, b, tensors = key(unit="a"), key(unit="b"), _valid_tensors()
    size = len(save(tensors, metadata=exl3_cache.Exl3Cache.metadata(a)))
    fast, _, slow = _tiers(tmp_path, nvme0=size * 3 // 2)[-3:]
    first, second = (exl3_cache.Exl3Cache([fast, slow]) for _ in range(2))
    budget = first._budgets[0]
    assert budget is second._budgets[0]
    scanned, contended = threading.Event(), threading.Event()
    lock, scan = budget.lock, exl3_cache._pool_bytes

    class ObservedLock:
        def __enter__(self):
            if not lock.acquire(blocking=False):
                contended.set()
                assert lock.acquire(timeout=60)

        def __exit__(self, *exc):
            lock.release()

    def pause_after_scan(fd):
        used = scan(fd)
        if os.path.samestat(os.fstat(fd), os.stat(fast.name)):
            assert not scanned.is_set() and used == 0 and lock.locked()
            scanned.set()
            assert contended.wait(60)
        return used

    monkeypatch.setattr(budget, "lock", ObservedLock())
    monkeypatch.setattr(exl3_cache, "_pool_bytes", pause_after_scan)
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = workers.submit(first.put_tensors, a, tensors)
        assert scanned.wait(60)
        other = workers.submit(second.put_tensors, b, tensors)
        assert pending.result(60)["size"] == other.result(60)["size"] == size
    assert (Path(fast.name) / a.path).stat().st_size == (Path(slow.name) / b.path).stat().st_size == size
    for cache in (first, second):
        assert [(p.held, p.used) for p in cache._budgets] == [(0, size), (0, size)]


def _competing_writers(tmp_path):
    left, right, slow = _tiers(tmp_path)[-3:]
    blocked = [t._replace(admits=lambda n: False) for t in (left, right)]
    return exl3_cache.Exl3Cache([*blocked, slow]), exl3_cache.Exl3Cache([left, right, slow])


@pytest.mark.parametrize("conflict", [False, True])
def test_concurrent_puts_serialize_by_path(tmp_path, monkeypatch, conflict):
    slow, fast = _competing_writers(tmp_path)
    k, other = key(), key(source_id="oth") if conflict else key()
    staged, contended = threading.Event(), threading.Event()
    publish, lock_for = exl3_cache._publish_stream, exl3_cache._publish_lock_for

    def wait_for_racer(*args):
        staged.set()
        assert contended.wait(60)
        return publish(*args)

    def observe_lock(path):
        owner = lock_for(path)
        if owner.lock.locked():
            contended.set()
        return owner

    monkeypatch.setattr(exl3_cache, "_publish_stream", wait_for_racer)
    monkeypatch.setattr(exl3_cache, "_publish_lock_for", observe_lock)
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = workers.submit(slow.put_tensors, k, _valid_tensors())
        assert staged.wait(60)
        racer = workers.submit(fast.put_tensors, other, _valid_tensors())
        pin = pending.result(60)
        if conflict:
            with pytest.raises(ValueError, match="different EXL3 cache entry"):
                racer.result(60)
            assert fast.get(other) is None
        else:
            assert racer.result(60) == pin
    assert list(tmp_path.glob("*/*/*.safetensors")) == [tmp_path / "nfs" / k.path]
    assert fast.get(k) == slow.get(k) == pin


@pytest.mark.parametrize("slow_first, conflict", [(True, False), (True, True), (False, True)])
def test_other_process_publishes_between_miss_and_link(tmp_path, monkeypatch, slow_first, conflict):
    slow, fast = _competing_writers(tmp_path)
    first, second = (slow, fast) if slow_first else (fast, slow)
    k, other = key(), key(source_id="oth") if conflict else key()
    missed, linked = threading.Event(), threading.Event()
    settle = second._settle

    def pause_after_miss(k, size, own=None):
        if own is None:
            assert settle(k, size) is None
            missed.set()
            assert linked.wait(60)
            return None
        assert (Path(second.pools[own][0]) / k.path).is_file()
        return settle(k, size, own)

    # Separate processes do not share a path lock. Both must miss before the first one links.
    monkeypatch.setattr(exl3_cache, "_publish_lock_for", lambda path: exl3_cache._PathLock())
    monkeypatch.setattr(second, "_settle", pause_after_miss)
    with ThreadPoolExecutor(max_workers=2) as workers:
        racer = workers.submit(second.put_tensors, other, _valid_tensors())
        assert missed.wait(60)
        try:
            pin = workers.submit(first.put_tensors, k, _valid_tensors()).result(60)
            original, = tmp_path.glob("*/*/*.safetensors")
            before = original.read_bytes()
        finally:
            linked.set()
        if conflict:
            with pytest.raises(ValueError, match="different EXL3 cache entry"):
                racer.result(60)
        else:
            assert racer.result(60) == pin
    remaining, = tmp_path.glob("*/*/*.safetensors")
    if conflict:
        assert remaining == original and remaining.read_bytes() == before
        assert second.get(other) is None
    else:
        assert remaining.parent.parent.name in {"nvme0", "nvme1"} and not original.exists()
    assert first.get(k) == second.get(k) == pin


def test_reader_refuses_conflict_before_hit(tmp_path):
    fast, slow = tmp_path / "fast", tmp_path / "slow"
    exl3_cache.Exl3Cache(fast).put_tensors(key(source_id="oth"), _valid_tensors())
    reader = exl3_pool.Exl3Reader([fast, slow])
    assert reader.get(key()) is None
    exl3_cache.Exl3Cache(slow).put_tensors(key(), _valid_tensors())
    with pytest.raises(ValueError, match="different EXL3 cache entry"):
        reader.get(key())


def test_cache_streams_the_bytes_save_would_write(tmp_path):
    import json
    cache, k, meta = exl3_cache.Exl3Cache(tmp_path / "pinned"), key(), dict(proxy_error=.25)
    assert cache.pools[0][0].endswith("pinned") and not cache.pin  # a path, never a memory tier
    tensors = _valid_tensors(2.5, bias=True)
    pin = cache.put_tensors(k, tensors, meta=meta)
    ours, theirs = (tmp_path / "pinned" / pin["path"]).read_bytes(), save(tensors, metadata=cache.metadata(k, meta))
    n = int.from_bytes(ours[:8], "little")
    assert len(ours) == len(theirs) and json.loads(ours[8:8 + n]) == json.loads(theirs[8:8 + n])
    assert ours[8 + n:] == theirs[8 + n:]


def test_cache_sink_truncates_a_padded_tail_after_direct_io_fails(tmp_path, monkeypatch):
    data, real, calls = b"x" * 5000, os.pwrite, []
    def pwrite(fd, b, offset):
        calls.append(len(b))
        if len(calls) == 1:
            raise OSError(errno.EINVAL, "direct I/O refused")
        return real(fd, b, offset)
    monkeypatch.setattr(os, "pwrite", pwrite)
    fd = os.open(tmp_path / "f", os.O_WRONLY | os.O_CREAT)
    sink = exl3_cache._Sink(fd, True)
    sink.write(memoryview(data))
    sink.close()
    os.close(fd)
    assert calls[0] == 8192 and not sink.direct and (tmp_path / "f").read_bytes() == data


def test_put_bytes_rejects_truncated_header(tmp_path):
    cache = exl3_cache.Exl3Cache(tmp_path)
    for payload in (b"\0" * 7, (20).to_bytes(8, "little") + b"{}"):
        with pytest.raises(ValueError, match="truncated"):
            cache.put_bytes(key(), payload)
    assert not list(tmp_path.iterdir())


def test_drain_error_closes_slab_and_removes_stage(tmp_path, monkeypatch):
    slabs = []

    def fail(sink, chunk):
        slabs.append(sink.slab)
        raise OSError(errno.EIO, "drain failed")

    cache = exl3_cache.Exl3Cache(tmp_path)
    monkeypatch.setattr(exl3_cache._Sink, "write", fail)
    with pytest.raises(OSError, match="drain failed"):
        cache.put_tensors(key(), _valid_tensors())
    slab, = slabs
    assert slab.closed and not list((tmp_path / key().unit).iterdir())
    assert cache._budgets[0].held == 0


def test_zero_write_refuses_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "pwrite", lambda *args: 0)
    with pytest.raises(OSError, match="short write") as error:
        exl3_cache.Exl3Cache(tmp_path).put_tensors(key(), _valid_tensors())
    assert error.value.errno == errno.EIO and not list((tmp_path / key().unit).iterdir())


def _full_slab_entry():
    return key(rate=4), dict(trellis=torch.full((256, 256, 64), 23, dtype=torch.int16),
                             suh=torch.ones(4096, dtype=torch.half), svh=-torch.ones(4096, dtype=torch.half),
                             mul1=MARKER)


def test_sigkill_after_a_full_slab_write_leaves_no_entry(tmp_path):
    script = """
import os, runpy, sys, time, torch
from prismaquant import exl3_cache

torch.set_num_threads(1)
k, tensors = runpy.run_path(sys.argv[1])["_full_slab_entry"]()
real, written = exl3_cache.os.pwrite, 0
def pwrite(fd, data, offset):
    global written
    count = real(fd, data, offset)
    written += count
    done = offset + count
    if done == exl3_cache._SLAB:
        assert written == done == exl3_cache._SLAB
        os.write(1, b"w")
        time.sleep(600)
    return count
exl3_cache.os.pwrite = pwrite
exl3_cache.Exl3Cache(sys.argv[2]).put_tensors(k, tensors)
"""
    with subprocess.Popen([sys.executable, "-B", "-c", script, __file__, str(tmp_path)], stdout=subprocess.PIPE) as child:
        try:
            assert select.select([child.stdout], [], [], 60)[0] and child.stdout.read(1) == b"w"
            os.kill(child.pid, signal.SIGKILL)
            assert child.wait(timeout=60) == -signal.SIGKILL
        finally:
            if child.poll() is None:
                child.kill()
    cache = exl3_cache.Exl3Cache(tmp_path)
    k, tensors = _full_slab_entry()
    assert cache.get(k) is None
    stage, = (tmp_path / k.unit).iterdir()
    assert stage.suffix == ".tmp" and stage.stat().st_size == exl3_cache._SLAB
    pin = cache.put_tensors(k, tensors)
    assert pin["size"] > exl3_cache._SLAB and cache.get(k) == pin
    loaded, _ = cache.load_tensors(k)
    assert loaded.keys() == tensors.keys() and all(torch.equal(loaded[n], t) for n, t in tensors.items())
