"""CPU only. Allow two cores and 2 GiB per worker, including one import child."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from prismaquant import exl3_compile as compiler, exl3_encode as encoder, exl3_lane as lane, exl3_spec as ex
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.exl3_backend import validate_exl3_decoder
from prismaquant.exl3_cache import CacheKey, Exl3Cache
from prismaquant.exl3_header import check_exl3_header_key
from prismaquant.exl3_pool import Exl3Reader, decode_linear_tensors
from prismaquant.pact_campaign_io import write
from prismaquant.pact_campaign_prices import allowed_decoder_rates, assemble_exl3_prices
from prismaquant.pact_campaign_probe import measure_b2
from prismaquant.pact_campaign_wire import exl3_wires, scored_wires, stage1_wire_catalog
from prismaquant.pact_campaign_workspace import stage1_space
from prismaquant.pact_v2_binder import WorkloadCaps, bind_exl3_problem, validate_exl3_assignment

EXT, HALF, MASK = "exl3_ext", "extended_half_rates", "period16_mask"
K3, EXT3, EXT45, EXT225 = "EXL3_K3", "EXL3_EXT_KA3_M0000", "EXL3_EXT_KA4_MAAAA", "EXL3_EXT_KA2_M000F"
STRICT = CacheKey("p", 3, "mul1", "source", "draw", "1.7.4", 0.025, 7, "auto", "ieee_fp32")
ROT = dict(kind="hadamard", block_size=128, sides="in_out", scale_dtype="fp16")
DENSE = dict(structure="dense", in_features=128, out_features=128)
CAPS = WorkloadCaps(None, None, None, None)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def test_rate_grid_and_exact_layout():
    assert ex.EXTENDED_RATES_Q16 == range(16, 129)
    for k in range(1, 9):
        r = ex.resolve_extended_rate(k)
        assert (r.ka, r.mask, r.k, r.strict) == (k, 0, k, True) and type(r.k) is int
    for k, words in zip((1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5), (24, 40, 56, 72, 88, 104, 120)):
        r = ex.resolve_extended_rate(k)
        assert (r.mask, r.words, r.k, r.strict) == (0xAAAA, words, k, k <= 3.5)
    assert ex.resolve_extended_rate(2.25, 0xF) == ex.ResolvedRate(2, 15)
    assert ex.resolve_extended_rate(3.0625, 1).words == 49
    assert ex.trellis_linear_bytes(129, 100, 49, has_bias=True) == ex.LinearBytes(
        256, 128, (16, 8, 49), 12544, 512, 256, 256, 13568, 13572)
    for bad in (15, 129, True, 49.0):
        with pytest.raises(ValueError):
            ex.trellis_linear_bytes(128, 128, bad)
    for k in (7.5, 2.25):
        with pytest.raises(ValueError):
            ex.format_exl3_name(k, allow_extended=True)


@pytest.mark.parametrize("k,mask,ka", [
    (2, 0xFFFF, 1), (8, 1, 8), (True, None, None), (1, False, None), (1, 0, True), (4.0, 0, 4),
    (math.nan, None, None), (math.inf, None, None), (4.5, None, 5), (2.25, 7, 2), (2.25, None, None),
    (0, 0, 0), (9, 0, 9), (2.1, 1, 2), (2.5, -255, 2),
])
def test_invalid_rates(k, mask, ka):
    with pytest.raises(ValueError):
        ex.resolve_extended_rate(k, mask, ka=ka)


def test_descriptors_and_rotation_contract():
    make = ex.ExtendedEncodeDescriptor.from_params
    assert make(3).is_strict and make(3).suffix == ".trellis"
    d = make(4.5, quant_format=EXT, rotation=ex.R_IN_ONLY)
    assert (d.ka, d.period16_mask, d.rate, d.tile_words, d.suffix) == (4, 0xAAAA, 4.5, 72, ".ext.trellis")
    assert d.rotation_dict == dict(ROT, sides="in_only") and not d.is_strict
    off = dict(kind="none", sides="none", block_size=0)
    assert make(2, quant_format=EXT, rotation=off).scale_dtype == "fp16"
    for rot in (dict(sides="none"), dict(off, sides="in_out"), dict(off, block_size=64), dict(scale_dtype="none"),
                [("sides", "in_only"), ("sides", "in_out")], [["kind"]]):
        with pytest.raises(ValueError):
            make(2, quant_format=EXT, rotation=rot)
    for fields in (dict(ka=True), dict(period16_mask=0xFFFF), dict(quant_format="unknown"), dict(scale_dtype="bf16")):
        with pytest.raises(ValueError):
            replace(d, **fields)
    assert ex.EXTENDED_SUPPORTED_TOKENS == {"pad_tensors", "per_expert_mixed_k", HALF, MASK,
                                            "custom_rotation", "bf16_scales"}


def test_scale_recovery_and_compute_hints():
    plan = ex.balance_fp16_scales(1e-308, 1e-308, 1e308, 1e308)
    assert plan.feasible and math.isfinite(plan.alpha) and plan.alpha == pytest.approx(1e308)
    for a, b in ((torch.float16, torch.float32), (torch.float64, torch.float16)):
        with pytest.raises(ValueError, match="uncast"):
            encoder.balance_and_cast_scales(torch.ones(1, dtype=a), torch.ones(1, dtype=b), require_wide=True)
    for out in ("auto", "bf16"):
        assert ex.validate_compute_hint({"out_dtype": out}, strict_values=True) == {"out_dtype": out}
    for k, leaf in ((5.5, "p"), (6.0, "p"), (3, "lm_head"), (4, "model.lm_head")):
        assert ex.compute_hint_for(k, leaf) == {"prefill_activation": "fp16"}
    for k in (2.25, 4.5, 5.0):
        assert ex.compute_hint_for(k, "p") == {"prefill_activation": "int8"}
    for k, leaf in ((True, "p"), (math.inf, "p"), (2, "")):
        with pytest.raises(ValueError):
            ex.compute_hint_for(k, leaf)


@pytest.mark.parametrize("k,mask,rot,tokens", [
    (4.5, None, {}, {HALF}), (5.5, None, {}, {HALF}), (6.5, None, {}, {HALF}), (7.5, None, {}, {MASK}),
    (2.5, 0x5555, {}, {MASK}), (4.5, 0x5555, {}, {MASK}), (2.25, 15, {}, {MASK}),
    (2, None, ex.R_IN_ONLY, {"custom_rotation"}), (3, None, {"scale_dtype": "bf16"}, {"custom_rotation", "bf16_scales"}),
])
def test_only_extended_leaves_can_request_extensions(k, mask, rot, tokens):
    meta = dict(bits_per_weight=k, period16_mask=mask, rotation=rot)
    for fmt in ("exl3", "mul1"):
        with pytest.raises(ValueError):
            ex.extended_leaf_tokens(fmt, k, mask, rot)
        with pytest.raises(ValueError):
            ex.derive_required_must_understand({"p": dict(meta, quant_format=fmt)})
        with pytest.raises(ValueError):
            ex.ExtendedEncodeDescriptor.from_params(k, quant_format=fmt, period16_mask=mask, rotation=rot)
    assert ex.extended_leaf_tokens(EXT, k, mask, rot) == tokens
    assert ex.derive_required_must_understand({"p": dict(meta, quant_format=EXT)}) == tokens


def test_reserved_names_and_defaults():
    derive = ex.derive_required_must_understand
    meta = dict(quant_format=EXT, bits_per_weight=3)
    for leaf in ("", "ext", "a.ext", "__exl3_pad__.0"):
        with pytest.raises(ValueError):
            derive({leaf: meta})
    with pytest.raises(ValueError, match="conflicting"):
        derive({"p": meta}, rotation_defaults={"trellis": ex.R_IN_ONLY, "exl3": ROT})
    assert not derive({"p": meta}, rotation_defaults={"trellis": {}, "exl3": ROT})
    native = dict(quant_format="fp8_e4m3", rotation=dict(ROT, scale_dtype="bf16"))
    assert derive({"p": native}) == {"custom_rotation", "bf16_scales", "native_fp8_fp4"}


def test_cache_key_wire_identity():
    assert STRICT.path == "p/EXL3_K3-ieee_fp32.safetensors"
    assert STRICT.text() == ('{"cal_id":"draw","codebook":"mul1","exl3_version":"1.7.4","out_scales_mode":"auto",'
                             '"precision":"ieee_fp32","rate":3,"seed":7,"sigma_reg":0.025,"source_id":"source","unit":"p"}')
    k = replace(STRICT, rate=4.5, quant_format=EXT, scale_dtype="bf16", rotation={"sides": "in_only"})
    assert k.path == "p/EXL3_EXT_KA4_MAAAA_hadamard128_in_only_bf16-ieee_fp32.safetensors"
    alternate = replace(k, period16_mask=None, rotation=list(reversed(k.rotation)))
    assert alternate == k == CacheKey(**json.loads(k.text()))
    assert k.text() == alternate.text() == replace(k, period16_mask=0xAAAA).text()
    assert replace(STRICT, quant_format=EXT).path != STRICT.path
    for fields in (dict(period16_mask=0), dict(quant_format="exl3"), dict(rotation=ROT), dict(scale_dtype="bf16")):
        with pytest.raises(ValueError):
            replace(STRICT, **fields)


@pytest.mark.parametrize("dtype,length", [("F16", 128), ("BF16", 128), ("F16", 120), ("BF16", 120)])
def test_header_and_checkpoint_bias(dtype, length):
    key = replace(STRICT, quant_format=EXT)
    header = {"ext.trellis": dict(dtype="I16", shape=[8, 8, 48]), "mul1": dict(dtype="I32", shape=[]),
              "suh": dict(dtype="F16", shape=[128]), "svh": dict(dtype="F16", shape=[128]),
              "bias": dict(dtype=dtype, shape=[length])}
    check_exl3_header_key(header, key, (120, 100))
    for bad in (STRICT, replace(key, scale_dtype="bf16"), replace(key, rate=4.5, period16_mask=None)):
        with pytest.raises(ValueError):
            check_exl3_header_key(header, bad, (120, 100))
    with pytest.raises(ValueError):
        check_exl3_header_key(header, key, (120, 129))
    if length == 120:
        with pytest.raises(ValueError, match="bias"):
            check_exl3_header_key(header, key)
    stored = {"p." + s: h for s, h in header.items()}
    meta = dict(quant_format=EXT, bits_per_weight=3, mul1_multiplier=2212286765, stored_tensors=stored)
    args = dict(in_f=100, out_f=120, has_bias=True), {}, {"p.mul1": bytes.fromhex("2dd1dc83")}, [], {}
    assert ex._leaf_shapes("p", meta, *args)["bias"] == (dtype, [length])
    for name in ("su", "sv"):
        with pytest.raises(ValueError, match="packed"):
            ex._leaf_shapes("p", dict(meta, stored_tensors=stored | {"p." + name: {}}), *args)
    for words in (47, 48.0):
        with pytest.raises(ValueError, match="tile_words"):
            ex._leaf_shapes("p", dict(meta, tile_words=words), *args)
        with pytest.raises(ValueError, match="tile_words"):
            ex.derive_required_must_understand({"p": dict(meta, tile_words=words)})


def tensors(words, *, wide=False):
    su = torch.ones(128)
    if wide:
        su[0] = 2.0 ** -30
    return dict(trellis=torch.zeros(8, 8, words, dtype=torch.int16), suh=su, svh=torch.ones(128),
                mul1=torch.tensor(2212286765 - 2**32, dtype=torch.int32))


class Decoder:
    EXL3_EXTENDED_CAPABILITIES = {HALF, "custom_rotation", "bf16_scales"}
    had_k, had_n = 1, 4

    def reconstruct(self, w, wire, rate, first, second):
        assert not first and second and wire.shape == (8, 8, int(rate * 16))
        w.copy_(4 * torch.arange(128)[:, None] + torch.arange(128) + wire[0, 0, 0])

    def preapply_had_l_(self, w, k):
        return w + k

    def preapply_had_r_(self, w, n):
        return w + n


def pool_case(root, rate=4.5, *, wide=False):
    key = replace(STRICT, rate=rate, quant_format=EXT, scale_dtype="bf16" if wide else "fp16",
                  rotation={"sides": "in_only"} if wide else None)
    data = tensors(int(16 * rate))
    data["ext.trellis"] = data.pop("trellis").fill_(1)
    dtype = torch.bfloat16 if wide else torch.float16
    data.update(suh=torch.full((128,), 2**20 if wide else 2, dtype=dtype),
                svh=torch.full((128,), 2**-20 if wide else 3, dtype=dtype))
    pin = Exl3Cache(root).put_tensors(key, data)
    record = dict(cache_key=asdict(key), file=key.path, size=pin["size"], suffix=".ext.trellis",
                  sha256=bytes_sha256hex((root / key.path).read_bytes()), descriptor=asdict(key.descriptor))
    plan = dict(lane="exl3", stacks={}, compat_profile="extended",
                must_understand=[HALF, "bf16_scales", "custom_rotation"] if wide else [HALF])
    return key, record, plan


def wire_ref(root, fmt, record):
    shard = dict(inputs={}, catalog={fmt: {"p": record}})
    return dict(wire_shard=write(root, f"wire-{codec.sha256(shard)}.json", codec.encoded(shard)))


@pytest.mark.parametrize("fmt,rate,decode", [(EXT45, 4.5, 173824), ("EXL3_EXT_KA5_MAAAA", 5.5, 175872),
                                             ("EXL3_EXT_KA6_MAAAA", 6.5, 177920)])
@pytest.mark.parametrize("wide", [False, True])
def test_extended_cache_to_score(tmp_path, fmt, rate, decode, wide):
    key, record, plan = pool_case(tmp_path, rate, wide=wide)
    root, catalog = stage1_wire_catalog(wire_ref(tmp_path, fmt, record), tmp_path, plan)
    weight = torch.zeros(2, 3)
    space = stage1_space({"p": weight}, catalog[fmt], cuda=True, sigma_bytes=0, graph_bytes=0)
    assert (space.renders, space.host, space.decode) == (24, 4 * record["size"], decode)
    renders, cells = scored_wires({"p": weight}, [fmt], root, catalog, {}, {}, exl3_backend=Decoder())
    assert cells == {"p": {fmt: dict(shape=[2, 3], cache_path=key.path, cache_size=record["size"],
                                     wire_sha256=record["sha256"])}}
    assert exl3_wires({"p": weight}, [fmt], root, catalog, plan=plan, header_only=True) == ({}, cells)
    expected = torch.tensor([[2., 6., 10.], [3., 7., 11.]] if wide else [[24., 48., 72.], [30., 54., 78.]])
    cached = Exl3Cache(root).decode_linear(key, 3, 2, size=record["size"], backend=Decoder())
    assert torch.equal(cached, expected) and torch.equal(renders["p", fmt], expected)
    assert renders["p", fmt].dtype == weight.dtype and renders["p", fmt].is_contiguous()
    x = torch.tensor([[1., 0., 0.], [0., 0., 1.]])
    g = torch.tensor([[[1., 0.], [0., 0.]], [[0., 0.], [0., 1.]]])
    scores, seen = measure_b2(torch.tensor([[1, 2]]), {}, renders, [fmt], {}, 2, windows=[[(("p",), x, (weight,), g)]])
    assert scores == {("p", fmt): 31.25 if wide else 1665.0} and seen == {"p": 1}


def test_wire_policy_descriptor_and_decoder_before_reads(tmp_path, monkeypatch):
    key, record, plan = pool_case(tmp_path, wide=True)
    weights, catalog = {"p": torch.zeros(2, 3)}, {EXT45: {"p": record}}
    spec = wire_ref(tmp_path, EXT45, record)
    monkeypatch.setattr(Exl3Reader, "_entry", lambda *a, **kw: pytest.fail("read an unverified entry"))
    for policy in (dict(lane="exl3", stacks={}), dict(plan, must_understand=[HALF]),
                   dict(plan, must_understand=["custom_rotation", "bf16_scales"]), dict(plan, must_understand=["other"])):
        with pytest.raises(ValueError, match="must_understand|strict EXL3"):
            stage1_wire_catalog(spec, tmp_path, policy)
        with pytest.raises(ValueError, match="must_understand|strict EXL3"):
            exl3_wires(weights, [EXT45], tmp_path, catalog, plan=policy, header_only=True)
    for cap in Decoder.EXL3_EXTENDED_CAPABILITIES:
        decoder = Decoder()
        decoder.EXL3_EXTENDED_CAPABILITIES = Decoder.EXL3_EXTENDED_CAPABILITIES - {cap}
        with pytest.raises(ValueError, match=cap):
            scored_wires(weights, [EXT45], tmp_path, catalog, {}, {}, exl3_backend=decoder)
    for change in (dict(rate=5.5), dict(period16_mask=0x5555), dict(scale_dtype="fp16"),
                   dict(rotation=ROT), dict(descriptor=dict(tile_words=88)), dict(descriptor=[]),
                   dict(quant_format="mul1"), dict(suffix=".trellis"), dict(size=True), dict(sha256="bad"),
                   dict(cache_key=asdict(replace(key, period16_mask=0x5555)), file=replace(key, period16_mask=0x5555).path)):
        bad = record | change
        with pytest.raises(ValueError, match="EXL3"):
            stage1_wire_catalog(wire_ref(tmp_path, EXT45, bad), tmp_path, plan)
        with pytest.raises(ValueError, match="EXL3"):
            scored_wires(weights, [EXT45], tmp_path, {EXT45: {"p": bad}}, {}, {}, exl3_backend=Decoder())


@pytest.mark.parametrize("wide,old,new", [
    (False, "F16", "BF16"), (False, "F16", "I16"), (True, "BF16", "F16"), (True, "BF16", "I16"),
    (False, "I16", "F16"), (True, "I16", "BF16"), (False, "ext.trellis", "trellis"), (False, None, None),
])
def test_same_size_corruption_at_each_read(tmp_path, wide, old, new):
    key, record, plan = pool_case(tmp_path, wide=wide)
    path = tmp_path / key.path
    raw = path.read_bytes()
    if old:
        size = int.from_bytes(raw[:8], "little")
        header = json.loads(raw[8:8 + size])
        # Reserve space for the longer BF16 tag in a valid header of the same size.
        raw = (size + 8).to_bytes(8, "little") + raw[8:8 + size] + b" " * 8 + raw[8 + size:]
        size += 8
        record["size"] = path.write_bytes(raw)
        assert Exl3Cache(tmp_path).get(key) == dict(path=key.path, size=record["size"])
        if old == "ext.trellis":
            header[new] = header.pop(old)
        else:
            for field in header.values():
                if field.get("dtype") == old:
                    field["dtype"] = new
        raw = raw[:8] + codec.encoded(header).ljust(size) + raw[8 + size:]
        del record["sha256"]  # The header alone must reject equal-width substitutions.
        error = "corrupt EXL3 cache"
    else:
        raw = raw[:-1] + bytes([raw[-1] ^ 1])
        error = "sha256 mismatch"
    assert path.write_bytes(raw) == record["size"]
    options = dict(size=record["size"], sha256=record.get("sha256"))
    cache = Exl3Cache(tmp_path)
    for read in (cache.get, cache.read_tensors):
        with pytest.raises(ValueError, match=error):
            read(key, **options)
    with pytest.raises(ValueError, match=error):
        stage1_wire_catalog(wire_ref(tmp_path, EXT45, record), tmp_path, plan)
    for header_only in (False, True):
        with pytest.raises(ValueError, match=error):
            exl3_wires({"p": torch.zeros(2, 3)}, [EXT45], tmp_path, {EXT45: {"p": record}},
                       plan=plan, backend=Decoder(), header_only=header_only)


def test_render_binds_exact_mask_and_requires_mask_decoder():
    desc = ex.ExtendedEncodeDescriptor.from_params(2.25, quant_format=EXT, period16_mask=15)
    data = tensors(36)
    data["ext.trellis"] = data.pop("trellis").fill_(2)
    data.update(suh=data["suh"].half() * 2, svh=data["svh"].half() * 3)
    decoder = Decoder()
    decoder.EXL3_EXTENDED_CAPABILITIES = {MASK}
    levers = dict(exl3_tensors=data, exl3_backend=decoder)
    for fmt, other in ((EXT225, replace(desc, period16_mask=0xF0)), (K3, replace(STRICT, quant_format=EXT).descriptor),
                       (EXT3, STRICT.descriptor), (EXT45, desc)):
        with pytest.raises(ValueError, match="descriptor"):
            lane.render_production(torch.zeros(2, 3), fmt, levers=dict(levers, exl3_descriptor=other))
    with pytest.raises(ValueError, match="reconstruct_extended"):
        lane.render_production(torch.zeros(2, 3), EXT225, levers=levers)
    decoder.reconstruct_extended = lambda w, t, d: w.fill_(t[0, 0, 0] + d.period16_mask)
    actual = lane.render_production(torch.zeros(2, 3), EXT225, levers=levers)
    assert torch.equal(actual, torch.full((2, 3), 120.))


@pytest.mark.parametrize("rotation", [dict(kind="dct"), dict(block_size=64)])
def test_full_decoder_owns_custom_rotation_and_result(rotation):
    d = ex.ExtendedEncodeDescriptor.from_params(3, quant_format=EXT, rotation=rotation)
    data = tensors(48)
    data["ext.trellis"] = data.pop("trellis").fill_(3)
    data.update(suh=data["suh"].half() * 2, svh=data["svh"].half() * 5)
    with pytest.raises(ValueError, match="decode_extended"):
        validate_exl3_decoder(Decoder(), d)
    backend = SimpleNamespace(EXL3_EXTENDED_CAPABILITIES={"custom_rotation"})
    for result in (None, torch.empty(2, 3), torch.empty(128, 128, device="meta")):
        backend.decode_extended = lambda *args: result
        with pytest.raises(ValueError, match="shape or device"):
            decode_linear_tensors(data, 3, 2, backend=backend, descriptor=d)
    backend.decode_extended = lambda t, u, v, desc: u[:, None] * v * t[0, 0, 0] + desc.rotation_dict["block_size"]
    actual = decode_linear_tensors(data, 3, 2, backend=backend, descriptor=d)
    assert torch.equal(actual, torch.full((2, 3), 94. if "block_size" in rotation else 158.))


@pytest.mark.parametrize("sides,value", [("none", 6), ("in_only", 12), ("out_only", 18), ("in_out", 24)])
def test_rotation_sides_and_decoder_contract(sides, value):
    rot = dict(kind="none", sides=sides, block_size=0) if sides == "none" else dict(sides=sides)
    d = ex.ExtendedEncodeDescriptor.from_params(7.5, quant_format=EXT, rotation=rot)
    data = tensors(120)
    data["ext.trellis"] = data.pop("trellis").fill_(1)
    data.update(suh=data["suh"].half() * 2, svh=data["svh"].half() * 3)
    backend = SimpleNamespace(EXL3_EXTENDED_CAPABILITIES={"custom_rotation", "ka7_half"})
    for name in ("reconstruct", "preapply_had_l_", "had_k", "preapply_had_r_", "had_n"):
        if name in ("preapply_had_l_", "had_k") and sides not in ("in_only", "in_out"):
            continue
        if name in ("preapply_had_r_", "had_n") and sides not in ("out_only", "in_out"):
            continue
        with pytest.raises(ValueError, match=name):
            validate_exl3_decoder(backend, d)
        setattr(backend, name, getattr(Decoder(), name))
    assert decode_linear_tensors(data, 1, 1, backend=backend, descriptor=d).item() == value


class Backend:
    NO_SWAP = False

    def __init__(self, *, wide=False):
        self.calls, self.finalize_calls, self.wide = [], [], wide

    def finalize_capture_H(self, h, args, verbose):
        self.finalize_calls.append(args["K"])
        h.update(finalized=True, L=h["H"].clone())

    def quantize_exl3(self, weight, h, args, return_weight_q):
        self.calls.append(args.get("descriptor"))
        return None, 0.0, tensors(int(16 * args["K"]), wide=self.wide)

    def quantize_exl3_batch(self, weights, captures, args):
        self.calls.append([a["descriptor"] for a in args])
        return [(0.0, tensors(int(16 * a["K"]))) for a in args]


def request(k, **fields):
    return dict(weight=torch.ones(128, 128), H_data={"H": torch.eye(128)}, rate=k, devices=["cpu"], **fields)


@pytest.mark.parametrize("k,fields,cap", [
    (4.5, {}, HALF), (5.5, {}, HALF), (6.5, {}, HALF), (2.5, dict(period16_mask=0x5555), MASK),
    (7.5, {}, "ka7_half"), (3, dict(rotation=ex.R_IN_ONLY), "custom_rotation"),
])
def test_backend_capabilities_before_any_factor(k, fields, cap):
    backend = Backend()
    req = request(k, quant_format=EXT, **fields)
    with pytest.raises(ValueError, match=cap):
        encoder.encode_linear_batch([request(3), req], backend=backend)
    assert backend.calls == backend.finalize_calls == []
    backend.EXL3_EXTENDED_CAPABILITIES = {cap}
    result = encoder.encode_linear(**req, backend=backend)
    assert set(result.tensors) == {"ext.trellis", "mul1", "suh", "svh"}
    assert backend.calls == [result.descriptor] and backend.finalize_calls == [k]
    assert result.descriptor == ex.ExtendedEncodeDescriptor.from_params(k, quant_format=EXT, **fields)
    assert (result.quant_format, result.ka, result.period16_mask, result.rotation) == (
        EXT, int(k), result.descriptor.period16_mask, result.descriptor.rotation_dict)


def test_descriptor_conflicts_and_batch_partition():
    backend = Backend()
    d = ex.ExtendedEncodeDescriptor.from_params(2.5, quant_format=EXT)
    req = request(2.5, descriptor=d)
    for fields in (dict(rate=3), dict(ka=1), dict(period16_mask=0x5555), dict(quant_format="mul1"),
                   dict(rotation=ex.R_IN_ONLY), dict(scale_dtype="bf16"), dict(descriptor={})):
        with pytest.raises(ValueError, match="descriptor"):
            encoder.encode_linear(**(req | fields), backend=backend)
    backend.EXL3_EXTENDED_CAPABILITIES = [MASK]
    with pytest.raises(ValueError, match="CAPABILITIES"):
        encoder.encode_linear(**req, backend=backend)
    assert backend.calls == backend.finalize_calls == []
    backend.EXL3_EXTENDED_CAPABILITIES = {MASK}
    other = replace(d, period16_mask=0x5555)
    results = encoder.encode_linear_batch([req, dict(req, descriptor=other)], backend=backend)
    assert [r.descriptor for r in results] == backend.calls == [d, other]
    results = encoder.encode_linear_batch([req, req], backend=backend)
    assert backend.calls[-1] == [d, d] and all("ext.trellis" in r.tensors for r in results)


def test_final_scale_type_binds_cache(tmp_path):
    req = request(3, quant_format=EXT, scale_dtype="bf16")
    with pytest.raises(ValueError, match="allow_bf16"):
        encoder.encode_linear(**req, backend=Backend())
    clean = encoder.encode_linear(**req, allow_bf16=True, backend=Backend())
    assert clean.descriptor.scale_dtype == "fp16" and clean.quant_format == EXT
    result = encoder.encode_linear(**request(3), backend=Backend(wide=True), allow_bf16=True)
    assert result.rotation == dict(ROT, scale_dtype="bf16") and result.quant_format == EXT
    assert "ext.trellis" in result.tensors and result.tensors["suh"].dtype == torch.bfloat16
    cache, strict = Exl3Cache(tmp_path), replace(STRICT, precision=result.precision)
    with pytest.raises(ValueError, match="descriptor"):
        cache.put_encoded(strict, result)
    key = replace(strict, quant_format=EXT, scale_dtype="bf16")
    assert result.descriptor == key.descriptor
    pin = cache.put_encoded(key, result)
    assert cache.get(key) == pin and cache.get(strict) is None


class Compiler:
    def __init__(self):
        self.calls = []

    def compile(self, args, pool, keys, **options):
        self.calls.append(keys)
        data = {f"{leaf}.{s}": t for leaf, k in keys.items() for s, t in load_file(pool / k.path).items()}
        save_file(data, Path(args["out_dir"]) / "model.safetensors")


def release_inputs(tmp_path, key, words, *, corrupt=False):
    src, pool = tmp_path / "src", tmp_path / "pool"
    src.mkdir()
    (src / "config.json").write_text("{}")
    save_file({"p.weight": torch.ones(128, 128)}, src / "model.safetensors")
    data = tensors(words)
    if key.quant_format == EXT or corrupt:
        data["ext.trellis"] = data.pop("trellis")
    for name in ("suh", "svh"):
        data[name] = data[name].to(torch.bfloat16 if key.scale_dtype == "bf16" or corrupt else torch.float16)
    if corrupt:
        path = pool / key.path
        path.parent.mkdir(parents=True)
        save_file(data, path, metadata=Exl3Cache.metadata(key))
    else:
        Exl3Cache(pool).put_tensors(key, data)
    return dict(source_dir=src, pool=pool, allocation={"p": dict(cache_key=key)}, output_dir=tmp_path / "out",
                arch_info=dict(expected_leaves={"p": dict(in_f=128, out_f=128)}), backend=Compiler())


@pytest.mark.parametrize("key,words,tokens", [
    (replace(STRICT, rate=4.5, quant_format=EXT, scale_dtype="bf16"), 72, ["bf16_scales", "custom_rotation", HALF]),
    (replace(STRICT, quant_format=EXT), 48, []), (STRICT, 48, []),
])
def test_compiled_descriptor_and_profile(tmp_path, key, words, tokens):
    inputs = release_inputs(tmp_path, key, words)
    if tokens:
        inputs["allocation"]["p"]["rotation"] = {"scale_dtype": "bf16"}
    receipt = compiler.compile_checkpoint(**inputs)
    out = inputs["output_dir"]
    cfg, qcfg = (json.loads((out / name).read_bytes()) for name in ("config.json", "quantization_config.json"))
    shards, markers, _, _ = compiler.read_checkpoint_headers(out)
    violations = ex.validate_strict_exllamav3_1_7(cfg, qcfg, shards, markers, inputs["arch_info"])
    assert violations == receipt["strict_violations"]
    assert (qcfg["quant_method"], qcfg["codebook"], qcfg["must_understand"]) == ("exl3", "mul1", tokens)
    meta = qcfg["tensor_storage"]["p"]
    if key == STRICT:
        assert not violations and set(meta) == {"quant_format", "bits_per_weight", "mul1_multiplier", "stored_tensors"}
        summary = dict(quant_method="exl3", version="1.7.4", format_version="1.0", bits=3.25, codebook="mul1",
                       out_scales="auto", must_understand=[], compat_profile="exllamav3-1.7-strict",
                       shard_alignment=dict(header_align_bytes=4096, tensor_ordering="tiered_desc", pad_tensors=False))
        expected = json.dumps({"quantization_config": summary}, sort_keys=True, indent=2) + "\n"
        assert (out / "config.json").read_bytes() == expected.encode()
        assert meta["quant_format"] == "exl3" and "p.trellis" in meta["stored_tensors"]
    else:
        assert qcfg["compat_profile"] == "extended" and meta["quant_format"] == EXT
        assert meta["compute_hint"] == {"prefill_activation": "int8"}
        assert (meta["ka"], meta["period16_mask"], meta["tile_words"]) == ((4, 0xAAAA, 72) if tokens else (3, 0, 48))
        assert "p.ext.trellis" in meta["stored_tensors"]
        if tokens:
            assert meta["rotation"] == dict(ROT, scale_dtype="bf16") and qcfg["rotation_defaults"]["trellis"] == ROT
            assert violations == ["must_understand: " + t for t in tokens]
        else:
            assert violations == ["quant_format: exl3_ext"]


def test_invalid_allocation_never_reaches_compiler(tmp_path):
    key = replace(STRICT, rate=4.5, quant_format=EXT, scale_dtype="bf16")
    inputs = release_inputs(tmp_path, key, 72)
    for name, value in dict(quant_format="exl3", rate=3, bits_per_weight=4, ka=3, period16_mask=0x5555,
                            rotation={"sides": "in_only"}, scale_dtype="fp16", tile_words=73).items():
        inputs["allocation"]["p"] = {"cache_key": key, name: value}
        with pytest.raises(ValueError, match=name):
            compiler.compile_checkpoint(**inputs)
    assert inputs["backend"].calls == [] and not inputs["output_dir"].exists()


def test_strict_key_rejects_bf16_before_compilation(tmp_path):
    inputs = release_inputs(tmp_path, STRICT, 48, corrupt=True)
    with pytest.raises(ValueError, match="corrupt EXL3 cache"):
        compiler.compile_checkpoint(**inputs)
    assert inputs["backend"].calls == []


def test_format_lane_and_exact_prices():
    assert lane.format_extended_name(4, 0xAAAA) == EXT45
    assert lane.parse_extended_format_name(EXT45).k == 4.5
    activation = "fp16_unquantized"
    assert lane.format_lane(EXT45) == lane.extended_format_lane(4, 0xAAAA) == ("EXL3_EXT", activation, 1152)
    assert lane.parse_format_name(EXT225) == ("EXL3_EXT", 576)
    spec = lane.synthesize_format(EXT45)
    assert not spec.producer_eligible and spec.memory_bytes_for_shape((128, 128)) == 9732
    for bad in ("EXL3_K4P5", EXT45.lower(), EXT45 + "0", "EXL3_EXT_KA8_M0001", "EXL3_EXT_KA3_MFFFF"):
        with pytest.raises(ValueError):
            lane.format_lane(bad)
    for ka, mask in ((True, 0), (2, False), (8, 1)):
        with pytest.raises(ValueError):
            lane.format_extended_name(ka, mask)
    assert allowed_decoder_rates([K3, EXT45, EXT225], "EXL3_EXT", activation) == {576, 1152}
    assert allowed_decoder_rates([K3, EXT45, EXT225], "EXL3_MUL1", activation) == {768}


def prices(root, unit, formats, **policy):
    data = {"per_unit": {"p": {name: {"b2": 0} for name in formats}}}
    pin = write(root, "costs.json", codec.encoded(data))
    assemble_exl3_prices(dict(units={"p": unit}, sensitivity=[pin], **policy), root, root)
    return json.loads((root / "schedule.json").read_bytes())


@pytest.mark.parametrize("fmt,token,wire", [(EXT45, HALF, 9732), (EXT225, MASK, 5124),
                                             ("EXL3_EXT_KA7_MAAAA", MASK, 15876)])
def test_extended_policy_at_price_and_bind(tmp_path, fmt, token, wire):
    policy = dict(compat_profile="extended", must_understand=[token])
    for i, bad in enumerate(({}, dict(compat_profile="extended"), dict(policy, must_understand=[MASK if token == HALF else HALF]))):
        with pytest.raises(ValueError):
            validate_exl3_assignment({"p": fmt}, {"p": DENSE}, {}, True, 1, **bad)
        with pytest.raises(ValueError):
            prices(tmp_path / str(i), DENSE, [fmt], **bad)
    schedule = prices(tmp_path, DENSE, [fmt], **policy)
    assert schedule["blocks"][0][0]["wire_bytes"] == wire
    assert bind_exl3_problem(schedule, CAPS).plan.blocks[0][0].resident == (wire - 4,)
    for flag in ("q_half_bits", "allow_half_bits"):
        unit = dict(DENSE, **{flag: False})
        filtered = prices(tmp_path / flag, unit, [fmt, EXT3], **policy)
        assert [row["assignment"] for row in filtered["blocks"][0]] == [{"p": EXT3}]
        with pytest.raises(ValueError, match="rate"):
            validate_exl3_assignment({"p": fmt}, {"p": unit}, {}, True, 1, **policy)


def test_partitioned_bytes_and_equal_rate_experts():
    unit = dict(DENSE, in_features=256, tp_axis="row")
    assert validate_exl3_assignment({"p": EXT45}, {"p": unit}, {}, True, 2, compat_profile="extended",
                                    must_understand=[HALF]) == (19204, (9728, 9728))
    roles = {"a": ("layer", 0, "down"), "b": ("layer", 1, "down")}
    units = {n: dict(DENSE, structure="routed_moe", moe_role=r) for n, r in roles.items()}
    assert validate_exl3_assignment({"a": K3, "b": EXT3}, units, roles, True, 1,
                                    compat_profile="extended") == (13320, (13312,))
    with pytest.raises(ValueError, match="extended"):
        validate_exl3_assignment({"p": EXT3}, {"p": DENSE}, {}, True, 1)
    with pytest.raises(ValueError, match="rate"):
        validate_exl3_assignment({"p": "EXL3_K4P5"}, {"p": DENSE}, {}, True, 1, compat_profile="extended",
                                  must_understand=[HALF])


def test_strict_schedule_bytes(tmp_path):
    schedule = prices(tmp_path, DENSE, [K3])
    row = dict(assignment={"p": K3}, loss="0", wire_bytes=6660, phase_ms={"capacity": "0"}, operators=[],
               resident_bytes=[6656], scratch_peak=[0], activation_peak=[0], sites={}, non_decoded_resident=None,
               time_source="isolated")
    expected = dict(lane="exl3", byte_scope="exl3_safetensors_v1_payload_bytes", units={"p": DENSE}, gated=True,
                    blocks=[[row]], fixed={}, fixed_wire=0, fixed_resident=[0], token_scope="all")
    assert (tmp_path / "schedule.json").read_bytes() == codec.encoded(expected)
    assert bind_exl3_problem(schedule, CAPS).plan.scope_digest == codec.sha256({"p": DENSE})


def test_extended_import_isolation(tmp_path):
    subprocess.run([sys.executable, "-B", "-c", """
import runpy, sys
from pathlib import Path
sys.modules["tessera"] = sys.modules["exllamav3"] = None
ns = runpy.run_path(sys.argv[1])
s = ns["prices"](Path(sys.argv[2]), ns["DENSE"], [ns["EXT45"]], compat_profile="extended", must_understand=[ns["HALF"]])
assert ns["bind_exl3_problem"](s, ns["CAPS"]).plan.blocks[0][0].wire == 9732
assert not any(m.partition(".")[0] in ("tessera", "exllamav3") and mod is not None for m, mod in sys.modules.items())
""", __file__, str(tmp_path)], check=True, timeout=120)
