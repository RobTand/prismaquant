"""CPU only, fake exllamav3 backend. One worker and one child use at most 2 GiB."""
import hashlib
import inspect
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save

from prismaquant import exl3_cache, exl3_encode, memory_management
from prismaquant.exl3_spec import MUL1_MULTIPLIER

MARKER = torch.tensor(MUL1_MULTIPLIER - (1 << 32), dtype=torch.int32)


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
    scaled_h[exl3_encode.FACTOR_KEY] = (0.025, None, False)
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
                                      out_scales_mode="auto") | changes)


@pytest.mark.parametrize("bad", [dict(unit=u) for u in ("", ".", "..", "../x", "a/b", "a\\b", ".hidden", "a\0b")]
                         + [dict(rate=4.0), dict(rate=True), dict(sigma_reg=0), dict(sigma_reg=float("nan")),
                            dict(sigma_reg=float("inf")), dict(seed=True), dict(codebook="mcg"), dict(cal_id="")])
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
    assert pin == dict(path="model.layers.0.mlp.down_proj/EXL3_K2P5.safetensors", size=path.stat().st_size)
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
    dup_hdr = b'{"__metadata__":{"schema":"prismaquant.exl3_cache.v1","key":"' + key(unit="dup").text().encode().replace(b'"', b'\\"') + b'"},"mul1":{"dtype":"I32","shape":[],"data_offsets":[0,4]},"mul1":{"dtype":"I32","shape":[],"data_offsets":[0,4]}}'
    gap_hdr = b'{"__metadata__":{"schema":"prismaquant.exl3_cache.v1","key":"' + key(unit="gap").text().encode().replace(b'"', b'\\"') + b'"},"mul1":{"dtype":"I32","shape":[],"data_offsets":[4,8]}}'
    empty_hdr = b'{"__metadata__":{"schema":"prismaquant.exl3_cache.v1","key":"' + key(unit="empty_inv").text().encode().replace(b'"', b'\\"') + b'"}}'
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
