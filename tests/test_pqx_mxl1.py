"""MXL1 CPU contracts. Use one Torch thread and two export workers within 4 cores and 8 GiB."""
import json
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from prismaquant import mxl1, pqx_dsv41_dag as dag, pqx_dsv41_workers as workers, pqx_runtime, urtq_encode_fast as enc, urtq_spec
from prismaquant.pqx_dsv41_contract import ROUTED_ENCODER, factor_dsv41_gram, valid_routed_price
from prismaquant.pqx_release_compiler import read_checkpoint_headers
from prismaquant.pqx_spec import expand_leaf_storage, read_pqx_sidecar
from prismaquant.pqx_topology import mxl1_rank_bytes
from prismaquant.urtq_names import MXL1_TOKEN, format_mxl1_name, parse_mxl1_format_name, parse_urtq_format_name
from tests import pqx_dsv41_fixtures as fx
from tests.dag_fixtures import pqx_dsv41_sparse as cue
from tests.dag_fixtures.pqx_dsv41_dag import A, GUARD, NUMERICS, SPARKS, fake_triton, make_world, sample, single
from tests.dag_fixtures.pqx_export import export, tensors_of
from tests.urtq_tile_backend import TileBackend

RATES = {2.5: 10, 3: 12, 3.25: 13, 3.5: 14, 3.75: 15}
LEAF = "layers.0.ffn.experts.0.w1"


def rare():
    # The first block is an exception. Only the second half uses the first exponent.
    return (struct.pack("<4s4BII4fII", b"MXL1", 127, 4, 129, 127, 256, 64, 4, 0, 16, 32, 0, 1)
            + bytes(2) + b"\xff" * 30 + bytes(32) + bytes([130] * 16))


@pytest.mark.parametrize("rate,q", RATES.items())
def test_rate_sizes_and_unrotated_wire(rate, q):
    name = f"MXL1_K4_{q}"
    assert format_mxl1_name(rate) == name and parse_mxl1_format_name(name) == rate
    from prismaquant.format_registry import get_format
    from prismaquant.pact_campaign_roles import format_lane
    spec = get_format(name)
    assert spec.family == spec.render_owner == "mxl1" and spec.requires_production_render and not spec.producer_eligible
    assert format_lane(name) == ("MXL1", "bf16", 64*q)
    with pytest.raises(ValueError, match="exception count"):
        spec.bits_for_shape((16, 32))
    assert urtq_spec.quantized_format_q256(name) == 64*q
    with pytest.raises(ValueError):
        parse_urtq_format_name(name, allow_v11=True)
    layout = mxl1.linear_bytes(32, 16, rate, span=1, exceptions=0)
    assert layout.disk_bytes == layout.resident_bytes == 16*q + 92
    assert layout.trellis_shape == (2, 1, 4*q)
    plane = torch.frombuffer(bytearray(single()), dtype=torch.int16)
    tr = torch.zeros(layout.trellis_shape, dtype=torch.int16)
    assert torch.equal(urtq_spec.render_mxl1(tr, plane, rate), torch.full((16, 32), -6.))
    # A one in the last bit of the first symbol gives state 1, z=605, E2M1 value 4.
    tr[0, 0, 1] = 1 << (16 - {10: 2, 12: 3, 13: 4, 14: 3, 15: 4}[q])
    got = urtq_spec.render_mxl1(tr, plane, rate)
    assert got[0, 0] == 4 and torch.all(got[:, 16:] == -6)


@pytest.mark.parametrize("rate", [True, 2, 2.75, 3.0, 4, "3", None])
def test_no_implicit_rates(rate):
    with pytest.raises(ValueError, match="MXL1"):
        format_mxl1_name(rate)


def test_exception_pages_and_tp2():
    # Fifteen blocks of exponent 127, sixteen of 129 and one of 130.
    raw = rare()
    grid, table, _ = mxl1.unpack_plane(raw, 64, 256)
    assert grid[:, 0].tolist() == [130]*16 + [127]*240 and grid[:, 1].tolist() == [129]*256
    assert table.tolist() == [4, 0, 16, 32]
    with pytest.raises(ValueError, match="stretch"):
        mxl1.inspect_plane(raw[:20] + struct.pack("<f", -0.) + raw[24:])
    info = mxl1.plane_info(raw, 64, 256)
    assert info["row"] == [dict(span=4, exceptions=0), dict(span=1, exceptions=0)]
    unit = dict(in_features=64, out_features=256, tp_axis="row", structure="routed_moe", mxl1=info)
    assert mxl1_rank_bytes(unit, 3, [0, 1]) == (6144 + 120, [3072 + 104, 3072 + 92])
    assert mxl1_rank_bytes(unit | dict(tp_axis="column"), 3, [0, 1]) == (6264, [3192, 3172])
    narrow = dict(unit, in_features=32, out_features=32, tp_axis="column", mxl1=mxl1.plane_info(single(32), 32, 32))
    with pytest.raises(ValueError, match="routed widths"):
        mxl1_rank_bytes(narrow, 3, [0, 1])
    full = dict(narrow, tp_axis="replicated")
    assert mxl1_rank_bytes(full, 3.25, [0]) == (416 + 92, [512 + 92])
    assert mxl1_rank_bytes(dict(full, structure="dense"), 3.25, [0]) == (508, [508])
    # One exception on each page, with one live block on the final page.
    raw = struct.pack("<4s4BII3f", b"MXL1", 126, 3, 126, 127, 528, 32, 2, 4, 8)
    raw += struct.pack("<II32H", 0, 1, 0, *([0xaaaa]*31)) + struct.pack("<II", 1, 1) + bytes(64) + bytes([128]*32)
    assert mxl1.plane_info(raw, 32, 528)["exceptions"] == 2
    for off in (0, 4, 6, 8, 19, 32, 36, 100, 104, 110, 172):
        bad = bytearray(raw)
        bad[off] = 1 if off in (36, 110) else 0
        if off == 172:
            bad[off:off+16] = bytes([126]*16)
        with pytest.raises(ValueError, match="MXL1"):
            mxl1.inspect_plane(bad)


class Kernel:
    """CPU search vector with a known packed stream and decoded matrix."""

    def urtq_codeword_table(self, device):
        return torch.from_numpy(urtq_spec.codeword_table())

    def mxfp4_plane(self, scales, packed):
        assert scales.dtype == torch.uint8 and (scales == 127).all() and (packed == -1).all()
        return torch.frombuffer(bytearray(single(len(packed), packed.shape[1]*2)), dtype=torch.int16)

    def mxfp4_workspace_bytes(self, tiles, q):
        return tiles * q

    def mxfp4_search(self, x, gains, exps, plane, q, work, status):
        assert x.shape == gains.shape == (len(x), 256) and torch.all(x == -6)
        assert gains.dtype == torch.float32 and (gains > 0).all()
        assert exps.shape == (len(x), 16) and torch.all(exps == 127)
        assert plane.shape == (46,) and work.numel() == len(x)*q
        return torch.zeros((len(x), 4*q), dtype=torch.int16), torch.full_like(x, -6)

    def urtq_pack(self, *args, **kwargs):
        raise AssertionError("MXL1 used the URTQ1 encoder")

    urtq_trellis_search = urtq_trellis_search_workspace_bytes = urtq_pack


class Scalar(Kernel):
    """A 3-bit scalar codec for source exponent 127. ``render`` decodes the stored words without the encoder."""
    LEVELS = torch.tensor([-6., -3., -1.5, -.5, .5, 1.5, 3., 6.])

    def __init__(self):
        self.gains = []

    def mxfp4_search(self, x, gains, exps, plane, q, work, status):
        assert q == 12 and work.numel() == len(x)*q and all(t.is_contiguous() for t in (x, gains, exps))
        self.gains.append(gains)
        code = (x[..., None] - self.LEVELS).abs().argmin(-1)
        bits = (code[..., None] >> torch.tensor([2, 1, 0]) & 1).flatten(1).byte()
        return torch.from_numpy(np.packbits(bits.numpy(), axis=1).view("<i2").copy()), self.LEVELS[code]

    def render(self, trellis):
        bits = np.unpackbits(trellis.numpy().view("u1"), axis=-1).reshape(*trellis.shape[:2], 256, 3)
        tiles = self.LEVELS[torch.from_numpy(bits @ [4, 2, 1])][..., urtq_spec.ring_slots()]
        return tiles.transpose(1, 2).reshape(16*len(trellis), -1).T


def constant_source(n, k, kernel):
    return enc.prepare_mxl1(torch.full((n, k//32), 127, dtype=torch.uint8), torch.full((n, k//2), -1, dtype=torch.int8), "cpu", ext=kernel)


def input_gram(kind):
    """64 inputs, so the block energies give the order 1, 3, 0, 2. ``L0/e79`` has 98% of its input energy in one direction."""
    at, scale = torch.arange(64.), torch.tensor([1.2, .8, 1.4, 1.]).repeat_interleave(16)
    if kind == "correlated":
        return scale[:, None] * .97 ** (at[:, None] - at).abs() * scale
    return .98 * 64 / scale.square().sum() * torch.outer(scale, scale) + .02 * torch.eye(64)


@pytest.mark.parametrize("role", ["w1", "w2"])
@pytest.mark.parametrize("kind,limit", [("correlated", .7), ("one direction", .35)])
def test_feedback_lowers_the_full_gram_error_of_the_stored_words(kind, limit, role):
    n, k, samples, hess = 48, 64, 512, input_gram(kind)
    prior, price = None if role == "w2" else hess, torch.arange(1., n+1)
    weight = 2 * torch.randn((n, k), generator=torch.Generator().manual_seed(79))
    kernel = Scalar()
    ctx, src = enc.DeviceEncoderContext("cpu", kernel), constant_source(n, k, kernel)
    factor = factor_dsv41_gram(enc, hess, samples, prior, role)
    control = enc.factor_routed_gram(hess, samples, prior, 0., factor.sigma_reg)
    assert factor.beta == (1. if role == "w1" else .5) and torch.equal(factor.h, control.h) and factor.order.tolist() == [1, 3, 0, 2]
    errors = []
    for f in (factor, control):
        kernel.gains.clear()
        got = enc.encode_mxl1_linear(ctx, src, weight, f, 3, p_out=price)
        # The search weights are the pivots of the feedback, from the last block of the encode order to the first.
        weights = (f.omega * enc.output_price(price, n, "cpu")[0]).sqrt()
        assert torch.equal(enc.unpack_tiles(torch.stack(kernel.gains)), weights[enc._block_rows(f.order.flip(0))])
        delta = (kernel.render(got.tensors["mxl1_trellis"]) - weight).double()
        damped, plain = (float(((delta @ h.double() * delta).sum(1) * (.9 * price + .1 * price.mean())).sum()) for h in (f.h, hess))
        assert (got.beta, got.sigma_reg) == (f.beta, f.sigma_reg) and got.proxy_error == pytest.approx(damped, rel=1e-5)
        errors.append((damped, plain))
    assert all(a < limit * b for a, b in zip(*errors))


def test_search_chunks_do_not_change_the_result():
    n, k, results = 48, 64, []
    weight = 2 * torch.randn((n, k), generator=torch.Generator().manual_seed(80))
    factor = factor_dsv41_gram(enc, input_gram("correlated"), 512, input_gram("correlated"), "w3")
    for tiles, launches in ((2048, [3]*4), (2, [2, 1]*4)):
        kernel = Scalar()
        results.append(enc.encode_mxl1_linear(enc.DeviceEncoderContext("cpu", kernel, max_tiles=tiles), constant_source(n, k, kernel), weight, factor, 3))
        assert [len(g) for g in kernel.gains] == launches
    whole, parts = results
    assert all(torch.equal(t, parts.tensors[name]) for name, t in whole.tensors.items())
    assert (whole.proxy_error, whole.guard) == (parts.proxy_error, parts.guard)


@pytest.mark.parametrize("role,beta,sigma", [("w1", 1., .3), ("w3", 1., .3), ("w2", .5, 1.025 - 512/576)])
def test_routed_contract_requires_the_feedback_schedule(role, beta, sigma):
    down = role == "w2"
    row = dict(leaf=LEAF[:-2] + role, shape=[32, 64], samples=512, floored_rows=0, numeric_contract=ROUTED_ENCODER, near_miss_prior=False,
               unit_price=down, price="unit (routed policy)" if down else "swiglu_vjp_w2_norm2", beta=beta, sigma_reg=sigma, mxl1={},
               **({} if down else dict(price_sha256=A)))
    assert valid_routed_price(row, numeric_contract=ROUTED_ENCODER)
    for stale in (0, 0., 1.5 - beta):
        assert not valid_routed_price(row | dict(beta=stale), numeric_contract=ROUTED_ENCODER)


@pytest.fixture
def encoder():
    kernel = Kernel()
    ctx = enc.DeviceEncoderContext("cpu", kernel, max_tiles=7)

    def encode(leaf, fmt, unit):
        n, k = unit["out_features"], unit["in_features"]
        rate = parse_mxl1_format_name(fmt)
        src = constant_source(n, k, kernel)
        result = enc.encode_mxl1_linear(ctx, src, torch.full((n, k), -6.), enc.factor_gram(torch.eye(k), k), rate)
        assert result.proxy_error == 0 and result.guard.record()["rel_frob"] == 0
        size = n*k*RATES[rate]//32 + 92
        row = dict(leaf=leaf, format=fmt, rate=rate, shape=[n, k], scale_dtype=result.scale_dtype, unit_price=True, price="unit (routed policy)",
                   guard=result.guard.record(), guard_version=fx.GUARD["version"], rejected=[], admitted=True, proxy_error=0.,
                   wire_bytes=size, resident_bytes=size, mxl1=src.info)
        return row, result.tensors

    return encode


def test_search_sees_source_coordinates_and_exponents_in_ring_order():
    # Each byte is (-6, +6). The two K groups have opposite patterns of 1x and 2x scale.
    scales = torch.tensor([[127, 128], [128, 127]], dtype=torch.uint8).repeat(8, 1)
    packed = torch.full((16, 32), 0x7f, dtype=torch.int8)
    s = 6.6 / 0.293886130554747
    raw = struct.pack("<4s4BIIffII2H", b"MXL1", 127, 2, 127, 128, 16, 64, s, 2*s, 0, 0, 0xaaaa, 0x5555) + bytes(60)
    weights = torch.tensor([-6., 6.]).repeat(16, 32) * (scales - 126).repeat_interleave(32, 1)
    # A diagonal Gram gives no feedback. The search starts at the last entry of the block order.
    energy, searched = torch.arange(1., 65.)**2, iter((1, 3, 0, 2))
    factor = enc.GramFactor(energy.diag(), torch.eye(64), energy[:, None], torch.tensor([2, 0, 3, 1]), 1., 0.)

    class Search(Kernel):
        def mxfp4_plane(self, e, w):
            assert torch.equal(e, scales) and torch.equal(w, packed)
            return torch.frombuffer(bytearray(raw), dtype=torch.int16)

        def mxfp4_search(self, x, gains, exps, plane, q, work, status):
            b = next(searched)
            r = 16*b + 1
            assert plane.numpy().tobytes() == raw and exps.tolist() == [[127, 128]*8 if b < 2 else [128, 127]*8]
            # Ring offsets 0,1,2,4,32 read (r,c) = (0,0),(1,0),(8,0),(0,8),(0,1).
            assert x[:, [0, 1, 2, 4, 32]].tolist() == [[-6, 6, -6, -6, -12] if b < 2 else [-12, 12, -12, -12, -6]]
            assert gains[:, [0, 1, 2, 4, 32]].tolist() == [[r, r+1, r+8, r, r]]
            return torch.zeros((1, 40), dtype=torch.int16), -x.abs()

    kernel = Search()
    src = enc.prepare_mxl1(scales, packed, "cpu", ext=kernel)
    encoded = enc.encode_mxl1_linear(enc.DeviceEncoderContext("cpu", kernel), src, weights, factor, 2.5)
    assert encoded.proxy_error == sum(8 * (12**2 + 24**2) * r**2 for r in range(2, 65, 2))
    assert torch.equal(urtq_spec.render_mxl1(*encoded.tensors.values(), 2.5), -weights.abs())


def test_b2_uses_stored_plane_and_rejects_tamper(encoder, monkeypatch, tmp_path):
    fmt = "MXL1_K4_13"
    row, tensors = encoder(LEAF, fmt, dict(in_features=32, out_features=16))
    got = {f"{LEAF}|{fmt}.{p}": t for p, t in tensors.items()}
    files = SimpleNamespace(rows={LEAF: {fmt: row}}, file={(LEAF, fmt): "weights"})
    source = torch.arange(512).float().reshape(16, 32)
    fake = SimpleNamespace(files=files, original=lambda *args: source, pool=SimpleNamespace(root=tmp_path),
                           common=SimpleNamespace(read_tensors=lambda p, sha: got), sources=lambda _: [], copies=None, device="cpu")

    fake_triton(monkeypatch)
    # The sealed teacher can predate pqx-ext's MXL1 plan.
    monkeypatch.setitem(sys.modules, "pqx_ext", None)
    monkeypatch.setattr(workers, "_drop_page_cache", lambda _: None)
    loaded = workers.PoolDeltas.read(fake, "weights", "", [LEAF])
    files.take = lambda *args: loaded
    delta = workers.PoolDeltas.render(fake, LEAF)[fmt]
    assert delta.stride() == (1, 16) and torch.equal(delta, -6 - source)
    row["mxl1"]["sha256"] = "0"*64
    with pytest.raises(ValueError, match="MXL1"):
        workers.PoolDeltas.render(fake, LEAF)


def test_b2_kernel_matches_stored_render_all_shifts_and_exceptions(monkeypatch, tmp_path):
    kernel = fake_triton(monkeypatch)
    gen = torch.Generator().manual_seed(71)
    plane = torch.frombuffer(bytearray(rare()), dtype=torch.int16)
    source = torch.randn((64, 256), generator=gen).T
    monkeypatch.setattr(workers, "_drop_page_cache", lambda _: None)
    for rate, q in RATES.items():
        trellis = torch.randint(-32768, 32768, (4, 16, 4*q), generator=gen, dtype=torch.int16)
        tensors = dict(mxl1_plane=plane, mxl1_trellis=trellis)
        fake = SimpleNamespace(pool=SimpleNamespace(root=tmp_path), common=SimpleNamespace(read_tensors=lambda *_: {
            f"{LEAF}.{k}": t for k, t in tensors.items()}), sources=lambda _: [], copies=None, device="cpu")
        got, _ = workers.PoolDeltas.read(fake, "file", "", [LEAF])
        grid, stretch, info = got[f"{LEAF}.mxl1_plane"]
        assert info["exceptions"] == 1
        delta = workers._fused_delta(kernel, trellis, grid, stretch, rate, source, "cpu", lattice=True)
        expected = urtq_spec.render_mxl1(trellis, plane, rate) - source
        assert delta.stride() == (1, 256) and torch.equal(delta.view(torch.int32), expected.view(torch.int32))


def test_mismatched_source_exponents_and_unlisted_rung():
    scales = torch.full((16, 1), 128, dtype=torch.uint8)
    packed = torch.full((16, 16), -1, dtype=torch.int8)
    ext = SimpleNamespace(mxfp4_plane=lambda s, w: torch.frombuffer(bytearray(single()), dtype=torch.int16))
    with pytest.raises(ValueError, match="exponents differ"):
        enc.prepare_mxl1(scales, packed, "cpu", ext=ext)
    with pytest.raises(ValueError, match="family"):
        dag.routed_format(dict(codec_family={"640": "MXL1"}), 3)


def test_search_status_stops_publication(encoder, monkeypatch):
    real = Kernel.mxfp4_search

    def reject(*args, status):
        status.fill_(4)
        return real(*args, status=status)

    monkeypatch.setattr(Kernel, "mxfp4_search", reject)
    with pytest.raises(RuntimeError, match="status 0x4"):
        encoder(LEAF, "MXL1_K4_10", dict(in_features=32, out_features=16))


def test_lattice_only_bundle_and_plan(tmp_path, encoder):
    picks = {LEAF[:-1] + str(i): (3.25, encoder(LEAF, "MXL1_K4_13", dict(in_features=32, out_features=32))[1], "e8m0")
             for i in (1, 3, 2)}
    info = workers.bundle(SimpleNamespace(artifact_name=str), picks, tmp_path)
    assert info == dict(must_understand=[MXL1_TOKEN], leaves=3, wire_bytes=3*(416+92))
    cfg = json.loads((tmp_path / "config.json").read_bytes())
    sidecar = read_pqx_sidecar(tmp_path)
    assert sidecar["codebook"] == "none" and sorted(sidecar["must_understand"]) == [MXL1_TOKEN, "moe_reference_boundaries"]
    shards, markers, *_ = read_checkpoint_headers(tmp_path)
    for tokens in ([], [MXL1_TOKEN], ["moe_reference_boundaries"], [*sidecar["must_understand"], "custom_rotation"]):
        bad = dict(quantization_config=dict(cfg["quantization_config"], must_understand=tokens))
        with pytest.raises(ValueError):
            urtq_spec.validate_pqx_1_0(bad, dict(sidecar, must_understand=tokens), shards, markers)
    header = shards["model.safetensors"]["tensors"]
    for suffix in (".su", ".urtq1"):
        extra = dict(tensors=header | {LEAF + suffix: dict(dtype="I32", shape=[1])})
        with pytest.raises(ValueError, match="inventory"):
            urtq_spec.validate_pqx_1_0(cfg, sidecar, {"file": extra}, markers)
    with pytest.raises(ValueError, match="incomplete"):
        mxl1.check_experts(dict.fromkeys(picks, "mxl1") | {LEAF: "urtq1"})
    for peer in (LEAF.replace(".0.w1", ".1.w1"), "layers.0.ffn.experts"):
        with pytest.raises(ValueError, match="incompatible"):
            mxl1.check_experts(dict.fromkeys(picks, "mxl1") | {peer: "bf16"})

    def delta(keep):
        """Bind expert 2 of four. The plan keeps three trellises, three planes, a 192-byte table and a 32-byte map."""
        def plan(trellises, planes, g2l, *shape, limit, round_expert_bf16):
            assert shape == (32, 32, 5) and (limit, round_expert_bf16) == (10, True) and not torch.is_inference_mode_enabled()
            held = [*trellises, *(p.clone() for p in planes), g2l.clone(), torch.zeros(192, dtype=torch.uint8)]
            return SimpleNamespace(resident_tensors=lambda: keep(held))

        trellises = {n: planes["mxl1_trellis"] for n, (_, planes, _) in picks.items()}
        with torch.inference_mode():
            return workers._live_mxl1(SimpleNamespace(Mxfp4MoePlan=plan), picks, trellises, torch.tensor([-1, -1, 0, -1]), 32, 32, 5, 10, True)[1]

    assert delta(lambda held: held) == delta(lambda held: held + [held[0][:1], held[3]]) == 0
    assert delta(lambda held: held[:-1]) == -192 and delta(lambda held: held[:-2] + held[-1:]) == -32
    assert delta(lambda held: held + [held[0].clone()]) == 416 and delta(lambda held: held + [held[3].clone()]) == 92


def test_only_quarter_rate_urtq_peers_select_pqx_1_1(tmp_path, encoder):
    picks = {LEAF[:-1] + str(i): (3.75, encoder(LEAF, "MXL1_K4_15", dict(in_features=32, out_features=32))[1], "e8m0")
             for i in (1, 3, 2)}
    common = SimpleNamespace(artifact_name=str)
    workers.bundle(common, picks, tmp_path / "only", allow_v11=True)
    assert read_pqx_sidecar(tmp_path / "only")["compat_profile"] == "pqx-1.0"
    for i in (1, 3, 2):
        tensors = {"ext.trellis": torch.zeros((2, 2, 12), dtype=torch.int16),
                   "su": torch.ones(32).half(), "sv": torch.ones(32).half(),
                   "urtq1": torch.tensor(urtq_spec.URTQ1_MARKER, dtype=torch.int32)}
        picks[f"layers.0.ffn.experts.1.w{i}"] = (0.75, tensors, "fp16")
    workers.bundle(common, picks, tmp_path / "mixed", allow_v11=True)
    sidecar = read_pqx_sidecar(tmp_path / "mixed")
    assert sidecar["compat_profile"] == "pqx-1.1"
    assert set(sidecar["must_understand"]) == {MXL1_TOKEN, "urtq1", "custom_rotation", "per_expert_mixed_k",
                                               "moe_reference_boundaries", "urtq1_quarter_rates_v1"}
    assert sidecar["tensor_storage"][LEAF] == {"quant_format": "mxl1", "bits_per_weight": 3.75}


def test_mixed_pilot_preserves_triples():
    names = [f"layers.2.ffn.experts.{e}.w{r}" for e in range(3) for r in (1, 2, 3)]
    families = {"256": "URTQ1", "640": "MXL1"}
    cells = [(n, r, not (n == names[0] and r == 1)) for n in names for r in (1, 2.5)]
    rates, lost = dag.picked(cells, families=families)
    assert not lost and set(rates.values()) == {1, 2.5}
    assert rates[names[0]] == rates[names[1]] == rates[names[2]] == 2.5
    assert all(len({rates[n] for n in names[j:j+3]}) == 1 for j in (0, 3, 6))
    assert dag.parity_families(dict(codec_family=families), 2) == ("spark",)
    assert dag.parity_families({}, 2) == ("spark", "celestia")


@pytest.fixture
def campaign_env(monkeypatch):
    from vllm_pqx import runtime_contract as rc

    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    if not hasattr(rc, "MXL1_RUNTIME_CONTRACT"):
        # The standard test wheel has the old URTQ1 contract. Supply a separate, independent CPU reader.
        def price(k, n, rate, *, span, exceptions, routed, wire=False):
            assert routed and 1 <= span <= 27
            trellis = k*n*RATES[rate]//32
            plane = 16 + 4*span + 72*((k*n+16383)//16384) + 16*exceptions
            return plane + (trellis if wire else ((trellis+255)//256)*256)

        def table(urtq, mx, total, *, mxl1=0):
            assert mx == 0 and urtq + mxl1 == total and total in (4, 20, 384)
            return (148*urtq + 8*total if urtq else 0) + (192*mxl1 + 8*total if mxl1 else 0)

        runtime = SimpleNamespace(**(vars(pqx_runtime.contract()) | dict(mxl1_leaf_bytes=price, dsv41_moe_table_bytes=table)))
        monkeypatch.setattr(pqx_runtime, "contract_mxl1", lambda: runtime)
    source = fx.source_tensors

    def checkpoint(text):
        data = source(text)
        for key, (dtype, shape, buf) in data.items():
            if ".experts." in key:
                data[key] = dtype, shape, bytes([255 if dtype == "I8" else 127])*len(buf)
        return data

    monkeypatch.setattr(fx, "source_tensors", checkpoint)
    return rc


def test_planner_rejects_missing_capability_ambiguous_rung_and_wrong_role(tmp_path, campaign_env):
    text = fx.text_config()
    fx.write_source(tmp_path / "source", text, fx.source_tensors(text))
    tokens = ["per_expert_mixed_k", MXL1_TOKEN]
    fmt = "MXL1_K4_10"
    menu = dict(routed_moe=[fmt], dense=[fx.FOUR], lm_head=[fx.HEAD])
    for offered, required, topology, why in (
        (menu, tokens[:1], "tp1", "requires the extended profile and MXL1 token"),
        (dict(menu, routed_moe=[fmt, urtq_spec.format_urtq_name(2.5)]), tokens, "tp1", "ambiguous routed codec"),
        (dict(menu, dense=[fmt]), tokens, "tp1", "routed menu"),
        (menu, tokens, "ep2", "TP1 or TP2"),
    ):
        with pytest.raises(ValueError, match=why):
            fx.make_plan(tmp_path, topology, text, candidate_formats=offered, must_understand=required)


def _dense_ranks(plan):
    """The fixed and dense bytes of each rank, without the routed experts."""
    degree = plan["tensor_parallel"]
    ranks = list(plan["fixed_resident"])
    for leaf, u in plan["units"].items():
        if ".experts." in leaf:
            continue
        k, n = u["in_features"], u["out_features"]
        if u.get("tp_axis") == "row":
            k //= degree
        if u.get("tp_axis") == "column":
            n //= degree
        for r in range(degree):
            if u.get("rank", r) == r:
                ranks[r] += k*n*(6 if leaf == "lm_head" else 4)//8 + 2*(n+k)
    return ranks


@pytest.mark.parametrize("topology", ["tp1", "tp2"])
def test_pool_to_solved_release(tmp_path, topology, campaign_env, encoder):
    fmt = "MXL1_K4_13"
    menu = dict(routed_moe=[fx.MENU[0], fmt], dense=[fx.FOUR], lm_head=[fx.HEAD])
    plan, docs = fx.campaign(tmp_path, topology, candidate_formats=menu, must_understand=["per_expert_mixed_k", MXL1_TOKEN], encoder=encoder)
    # One low-sensitivity expert. Its layer holds the tables of both plans. The other layer holds only those of the MXL1 plan.
    for doc in docs:
        for leaf, values in doc["b2"].items():
            if ".experts." in leaf:
                weight = 1 if leaf.startswith("layers.0.ffn.experts.0.") else 10
                values[fx.MENU[0]], values[fmt] = 4*weight, weight
    degree, ranks = plan["tensor_parallel"], _dense_ranks(plan)
    # Each full 128 x 64 trellis uses 3328 B. A TP2 half uses a 1792 B slot.
    routed = 21*((3328 if degree == 1 else 1792) + 92) + 3*(1024//degree + 512) + (148 + 32 + 3*192 + 32) + (4*192 + 32)
    cap = max(ranks) + routed
    solved = fx.solve(tmp_path, docs, tier_rungs=[256, 832], target_rungs=[], uniform_rungs=[], target_resident_bytes=[cap])
    arm = solved["arms"][f"pact-{cap}"]
    assert arm["use"] == "experiment" and arm["tier_counts"] == {"256": 1, "832": 7}
    assert arm["resident_by_rank"] == [r + routed for r in ranks]
    release, record = export(tmp_path, f"pact-{cap}", experiment=True)
    assert "--enforce-eager" in record["serve"]["args"]
    got = tensors_of(release)
    assert record["delta_bytes"] == [0] * (2 if topology == "tp1" else 3)
    assert record["stored_bytes"] == sum(len(raw) for _, _, raw in got.values()) == arm["wire_bytes"]
    assert record["resident_by_rank"] == arm["resident_by_rank"]
    sums = (release / "SHA256SUMS").read_text()
    assert sums == "".join(f"{fx.sha(p.read_bytes())}  {p.relative_to(release)}\n" for p in sorted(release.rglob("*"))
                           if p.is_file() and p.name != "SHA256SUMS")
    sidecar = read_pqx_sidecar(release)
    config = json.loads((release / "config.json").read_bytes())
    shards, markers, *_ = read_checkpoint_headers(release)
    assert MXL1_TOKEN in urtq_spec.validate_pqx_1_0(config, sidecar, shards, markers)
    storage = expand_leaf_storage(sidecar["leaf_defaults"], sidecar["leaf_overrides"], {urtq_spec.tensor_owner(k)[0] for k in got})
    for name, choice in fx.assignment_of(tmp_path, arm).items():
        if ".experts." in name:
            assert choice == (fx.MENU[0] if name.startswith("layers.0.ffn.experts.0.") else fmt)
        if choice == fmt:
            n, k = (plan["units"][name][key] for key in ("out_features", "in_features"))
            assert got[f"{name}.mxl1_plane"] == ("I16", [46], single(n, k))
            assert got[f"{name}.mxl1_trellis"] == ("I16", [k//16, n//16, 52], bytes(3328))
            assert storage[name] == dict(quant_format="mxl1", bits_per_weight=3.25)
    if hasattr(campaign_env, "MXL1_RUNTIME_CONTRACT"):
        from vllm_pqx import dsv41  # noqa: F401  Register the model's auxiliary tensor groups.
        from vllm_pqx.release import Release
        from vllm_pqx.spec import load_and_validate_checkpoint

        pinned = Release(release, record["serve"]["env"]["PQX_RELEASE_SHA256"])
        loaded = load_and_validate_checkpoint(release, release=pinned)
        assert MXL1_TOKEN in loaded.must_understand
        assert {n: leaf.bits_per_weight for n, leaf in loaded.leaves.items() if leaf.quant_format == "mxl1"} == {
            f"layers.{layer}.ffn.experts.{e}.w{w}": 3.25
            for layer in range(2) for e in range(4) if (layer, e) != (0, 0) for w in (1, 2, 3)
        }
    name = "layers.0.ffn.experts.1.w1"
    sidecar["leaf_overrides"].setdefault(name, {})["rotation"] = "custom_rotation"
    with pytest.raises(ValueError):
        urtq_spec.validate_pqx_1_0(config, sidecar, shards, markers)


def test_repinned_marker_cannot_change_plane_digest(tmp_path, campaign_env, encoder):
    from prismaquant.pqx_b2_pool import read_unit

    menu = dict(routed_moe=[fx.MENU[0], "MXL1_K4_13"], dense=[fx.FOUR], lm_head=[fx.HEAD])
    _, docs = fx.campaign(tmp_path, candidate_formats=menu, must_understand=["per_expert_mixed_k", MXL1_TOKEN], encoder=encoder)
    part, local = fx.pool_unit(LEAF)
    pool = tmp_path / "pool"
    path = pool / part / f"{local}.json"
    marker = json.loads(path.read_bytes())
    next(r["mxl1"] for r in marker["rows"] if "mxl1" in r)["sha256"] = "0"*64
    path.write_text(json.dumps(marker))
    fx.recommit(tmp_path, docs)
    pin = json.loads((pool / "POOL_MANIFEST.json").read_bytes())["units"][part]
    with pytest.raises(ValueError, match="MXL1 plane differs"):
        read_unit(pool, docs[0]["evidence"], part, pin)


def test_full_plan_uses_existing_depth_gate_and_native_hosts(tmp_path):
    from pathlib import Path
    from prismaquant import pact_campaign_reconcile as controller

    world = make_world(tmp_path)
    families = {"256": "URTQ1", "832": "MXL1"}
    encode = dict(world.encode, menus=dict(world.encode["menus"], routed=[1, 3.25]), codec_family=families)
    stage = "dsv41_encode"
    _, docs, build, _, _ = controller._family(Path(world.recipe(encode=encode)), stage)
    graph = build(docs, tmp_path / "out", stage)
    spec = graph.prepare("dsv41_encode[L01-e000-016]", {})
    plan = dag.encode_plan(spec)
    assert plan["codec_family"] == families and "allow_v11" not in spec
    assert "dsv41_depth_gate" in graph.parents["dsv41_encode[L01-e000-016]"]
    assert {n for n in graph.nodes if n.startswith("dsv41_parity[")} == {
        "dsv41_parity[L00-spark]", "dsv41_parity[L02-spark]", "dsv41_parity[head-spark]", "dsv41_parity[head-celestia]"}
    for name, node in graph.nodes.items():
        if name.startswith("dsv41_encode[") and "-e0" in name:
            assert set(node.resource_req.eligible_hosts) <= set(SPARKS)
    for bad in ({"832": "MXL1"}, {"256": "MXL1", "832": "URTQ1"}, {"256": "URTQ1", "832": "unknown"}):
        with pytest.raises(ValueError):
            dag.make_plan(world.gen["plan"], dict(encode, codec_family=bad))


@pytest.mark.parametrize("priced", [False, True], ids=["legacy", "swiglu"])
def test_dag_encoder_reads_original_exponents_and_publishes_cells(tmp_path, monkeypatch, priced):
    from contextlib import nullcontext

    base = cue.plan_for(second=False, native=False)
    wave, = base["waves"]
    wave["codec_family"]["640"] = "MXL1"
    encode = dict(experts=6, o_groups=1, menus=base["menus"], depth_layers=[0], allow_v11=priced)
    plan = dag.make_sparse_plan(dict(layers=1), encode, [wave], source_tensors_sha256=A)
    unit = next(u for u in plan["units"] if 2.5 in u.get("rates", []))
    spec = dict(cue.work_spec(tmp_path, plan, unit), op="encode", guard=GUARD, budget=cue.BUDGET, digests=cue.DIGESTS,
                capture=cue.CAPTURE, harness={}, numerics_sha256=NUMERICS, code_sha256=dag.encode_code_sha256(NUMERICS, {}, plan=plan),
                host=dict(name="sparky", batch=4, max_tiles=16), host_pins=dict(spark=dict(image_id="fixture", wheel_sha256=A)),
                policy={"sparky": dict(kind="spark", stages=["encode"], max_experts=4)})
    spec["plan_doc"]["codec_family"] = plan["codec_family"]
    spec["mxl1"] = True
    if priced:
        spec["allow_v11"] = True
        spec["plan_doc"].update(allow_v11=True, numeric_contract=plan["numeric_contract"])
    assert dag.uses_mxl1(plan, unit) and not dag.uses_mxl1(plan, dict(unit, rates=[1]))
    for files in (dag.worker_files, dag.b2_writer_files):
        assert "mxl1.py" in files(plan=plan) and "mxl1.py" not in files(allow_v11=True)
    with pytest.raises(ValueError, match="family"):
        dag.encode_plan(dict(spec, plan_doc={k: v for k, v in spec["plan_doc"].items() if k != "codec_family"}))

    def leaves(_, layer, ids):
        return {x: (x, 0, tuple(cue.shape_of(x)), x) for e in ids for r in (1, 3, 2) for x in [f"layers.{layer}.ffn.experts.{e}.w{r}"]}

    def raw(key):
        n, k = cue.shape_of(key.rpartition(".")[0])
        if key.endswith(".weight"):
            return torch.full((n, k//2), -1, dtype=torch.int8)
        return torch.full((n, k//32), 127, dtype=torch.uint8)

    def stats(_, gate, up, down):
        if priced:
            gram = torch.eye(32), 512, torch.eye(32)
            return dict(w1=gram, w3=gram, w2=(torch.eye(64), 512, None)), dict.fromkeys(("w1", "w3"), torch.arange(1., 65.))
        return {f"w{p}": (torch.eye(64 if p == 2 else 32), 64, None) for p in (1, 2, 3)}, {}

    kernel = Kernel()
    ctx = enc.DeviceEncoderContext("cpu", backend=TileBackend(), max_tiles=8)
    ctx.backend.mxfp4_workspace_bytes, ctx.backend.mxfp4_search = kernel.mxfp4_workspace_bytes, kernel.mxfp4_search
    monkeypatch.setitem(sys.modules, "pqx_ext", kernel)
    monkeypatch.setattr(enc, "DeviceEncoderContext", lambda *a, **kw: ctx)
    c = SimpleNamespace(strict_ieee_fp32_matmul=nullcontext, live_memory=lambda: (0, 0, 0, 1))
    common = SimpleNamespace(C=c, Q=enc, Store=cue.Store, leaves=leaves, Phases=lambda _: cue.SimplePhases(),
                             fp32_weight=lambda w, s, name: torch.full((len(w), w.shape[1]*2), -6.))
    inputs = SimpleNamespace(spec=spec, common=common, kind="bank", lattice=True, contract=plan.get("numeric_contract"), unit=unit, dev="cpu", reader=SimpleNamespace(raw=raw), checked=[],
                             price=lambda k: (None, "unit (routed policy)"), bank=lambda h: SimpleNamespace(stats=stats))
    inputs.factor = workers.Inputs.factor.__get__(inputs)
    batch = workers.Inputs.batch
    inputs.batch = lambda group: batch(inputs, group)
    monkeypatch.setattr(workers, "_attach", lambda _: (common, None))
    monkeypatch.setattr(workers, "_open_source", lambda *_: ({}, None, cue.DIGESTS, False))
    monkeypatch.setattr(workers, "Inputs", lambda *_: inputs)
    monkeypatch.setattr(workers, "gpu_memory", lambda *_: dict(sample(cue.BUDGET["booked_gib"]), budget=cue.BUDGET))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    for k, v in dict(HOST="sparky", JOB="cpu", IMAGE_ID="fixture", WHEEL_SHA=A).items():
        monkeypatch.setenv("WSC_" + k, v)
    out = tmp_path / "out"
    workers.encode(spec, out, SimpleNamespace(span=lambda *a, **kw: nullcontext({}), path=tmp_path / "events.jsonl"), device="cpu")
    ref = dag.accept_dsv41("dsv41_encode", spec, out)["unit"]
    record = dag.load_dsv41_json(**ref)[0]
    assert [c for c in record["cells"] if c[1] == 2.5] == [[x, 2.5, True] for x in sorted(leaves(None, 0, unit["expert_ids"]))]
    if priced:
        for marker in record["markers"]:
            for row in dag.read(out / marker)["rows"]:
                down = row["leaf"].endswith(".w2")
                assert row["numeric_contract"] == "urtq1-2" and row["samples"] == 512
                assert row["price"] == ("unit (routed policy)" if down else "swiglu_vjp_w2_norm2")
                assert row["beta"] == (.5 if down else 1.)
            rows, head = dag.read(out / marker)["rows"], dag.dsv41_header(out / marker.replace(".json", ".safetensors"))
            if rows[0]["rate"] == 2.5:
                with pytest.raises(ValueError, match="price policy"):
                    dag.check_rows(marker, [r | dict(beta=0.) for r in rows], head, GUARD, allow_v11=True, plan=plan, numeric_contract=ROUTED_ENCODER)
    stored = tensors_of(out)
    for leaf in leaves(None, 0, unit["expert_ids"]):
        n, k = cue.shape_of(leaf)
        assert stored[f"{leaf}|MXL1_K4_10.mxl1_plane"] == ("I16", [46], single(n, k))
        assert stored[f"{leaf}|MXL1_K4_10.mxl1_trellis"] == ("I16", [k//16, n//16, 40], bytes(640))


def test_depth_kernel_gate_catches_single_changed_bit(encoder, monkeypatch):
    fake_triton(monkeypatch)
    _, planes = encoder(LEAF, "MXL1_K4_10", dict(in_features=32, out_features=16))
    picks = {LEAF: (2.5, planes, "e8m0")}
    source = torch.arange(512).view(16, 32).float()
    assert workers._verify_mxl1_b2(picks, lambda _: source, "cpu") == list(RATES)
    fused = workers._fused_delta

    def bad(kernel, tr, grid, stretch, rate, *a, **kw):
        out = fused(kernel, tr, grid, stretch, rate, *a, **kw)
        if rate == 3.75:
            out.view(torch.int32)[1, 0] ^= 1
        return out

    monkeypatch.setattr(workers, "_fused_delta", bad)
    with pytest.raises(ValueError, match="bit mismatch at 3.75"):
        workers._verify_mxl1_b2(picks, lambda _: source, "cpu")


def test_plane_cache_reads_each_payload_and_decodes_identical_bytes_once(tmp_path, monkeypatch, encoder, campaign_env):
    from prismaquant.pqx_b2_pool import pool_file_header, read_unit

    menu = dict(routed_moe=[format_mxl1_name(r) for r in RATES], dense=[fx.FOUR], lm_head=[fx.HEAD])
    _, docs = fx.campaign(tmp_path, candidate_formats=menu, must_understand=["per_expert_mixed_k", MXL1_TOKEN], encoder=encoder)
    pool = tmp_path / "pool"
    part, local = fx.pool_unit(LEAF)
    pin = json.loads((pool / "POOL_MANIFEST.json").read_bytes())["units"][part]
    decode, calls = mxl1.unpack_plane, []

    def count(raw, k, n):
        calls.append((k, n))
        return decode(raw, k, n)

    monkeypatch.setattr(mxl1, "unpack_plane", count)
    rows = read_unit(pool, docs[0]["evidence"], part, pin, federated=True)
    assert len(rows) == 30 and sorted(calls) == [(64, 128), (128, 64)]
    path = pool / part / f"{local}.safetensors"
    header, start = pool_file_header(path)
    offset = header[f"{LEAF}|MXL1_K4_15.mxl1_plane"]["data_offsets"][0]
    with path.open("r+b") as stream:
        stream.seek(start + offset + 16)
        stream.write(struct.pack("<f", 16.0))
    with pytest.raises(ValueError, match="MXL1 plane differs"):
        read_unit(pool, docs[0]["evidence"], part, pin, federated=True)
    assert calls.count((128, 64)) == 3  # The changed stretch and the original are decoded independently.


def test_b2_prefetch_rechecks_other_rates(tmp_path, encoder, monkeypatch):
    rows = {}
    for rate in RATES:
        fmt = format_mxl1_name(rate)
        _, planes = encoder(LEAF, fmt, dict(in_features=32, out_features=16))
        rows[fmt] = {f"{LEAF}|{fmt}.{key}": t for key, t in planes.items()}
    monkeypatch.setattr(workers, "_drop_page_cache", lambda _: None)
    fake = SimpleNamespace(pool=SimpleNamespace(root=tmp_path), common=SimpleNamespace(read_tensors=lambda p, _: dict(rows[p.name])),
                           sources=lambda _: [], copies=None, device="cpu", verifier=mxl1.PlaneVerifier())
    loaded = [workers.PoolDeltas.read(fake, fmt, "", [LEAF])[0][f"{LEAF}|{fmt}.mxl1_plane"][0] for fmt in rows]
    assert all(torch.equal(t, torch.full((1, 16), 127, dtype=torch.uint8)) and t.data_ptr() == loaded[0].data_ptr() for t in loaded)
    rows["MXL1_K4_15"][f"{LEAF}|MXL1_K4_15.mxl1_plane"][0] = 0
    with pytest.raises(ValueError, match="MXL1"):
        workers.PoolDeltas.read(fake, "MXL1_K4_15", "", [LEAF])


def _mixed_wave():
    base = cue.plan_for(second=False, native=False, fill=False)
    wave, = base["waves"]
    wave["codec_family"]["640"] = "MXL1"
    return dag.make_sparse_plan(dict(layers=1), dict(experts=6, o_groups=1, menus=base["menus"], depth_layers=[0]),
                                [wave], source_tensors_sha256=A)


def test_pilot_panel_too_small():
    with pytest.raises(ValueError, match="too few full-menu expert"):
        dag.pilots(_mixed_wave())


def test_federated_urtq_unit_in_lattice_wave(tmp_path):
    from prismaquant.pqx_b2_pool import read_unit
    from prismaquant.pqx_dsv41_sparse import expert_file

    plan = _mixed_wave()
    unit = next(u for u in plan["units"] if u.get("rates") == [1])
    other = next(u for u in plan["units"] if 2.5 in u.get("rates", []))
    part = unit["id"]
    here = tmp_path / part
    bind = dict(unit=part, claim="pilot")
    store = cue.Store(here)
    verified = {}
    for e in unit["expert_ids"]:
        tensors, rows = {}, []
        for p in (1, 2, 3):
            name = f"layers.0.ffn.experts.{e}.w{p}"
            n, k = cue.shape_of(name)
            label = f"{name}|{fx.MENU[0]}"
            verified[label] = A
            tensors.update({f"{label}.{s}": t for s, t in {
                "ext.trellis": torch.zeros((k//16, n//16, 16), dtype=torch.int16),
                "su": torch.ones(k, dtype=torch.float16), "sv": torch.ones(n, dtype=torch.float16),
                "urtq1": torch.tensor(urtq_spec.URTQ1_MARKER, dtype=torch.int32)}.items()})
            layout = urtq_spec.urtq_linear_bytes(k, n, 1)
            rows.append(dict(leaf=name, format=fx.MENU[0], rate=1, price="unit (routed policy)", unit_price=True,
                             scale_dtype="fp16", shape=[n, k], guard=dict(rel_frob=0.1, max_row_rel_frob=0.3, reasons=[]),
                             guard_version=fx.GUARD["version"], proxy_error=0., rejected=[], admitted=True,
                             wire_bytes=layout.disk_bytes, resident_bytes=layout.resident_bytes))
        file = expert_file(name, 1)
        (here / file).parent.mkdir(exist_ok=True, parents=True)
        store.put(file, tensors)
        store.mark(file.replace(".safetensors", ".json"), dict(bind=bind, rows=rows, guard=fx.GUARD, digests=cue.DIGESTS), [file])
    got = dag.check_unit_files(here, unit, plan, fx.GUARD, cue.DIGESTS, bind)
    doc = dict(got, bind=bind, verified=verified, schema="dsv41.pool_unit.v2", without_rate=[], code_sha256=A)
    pool = object.__new__(dag.Pool)
    pool.__dict__.update(root=tmp_path, plan=plan, allow_v11=False, guard=fx.GUARD, digests=cue.DIGESTS, federated=True)
    pool.check_files(unit, doc, preload=True)
    evidence = dict(cue.DIGESTS, bound={}, guard=fx.GUARD)

    def price(record):
        data = fx.codec.encoded(record)
        (here / "COMPLETE.json").write_bytes(data)
        return read_unit(tmp_path, evidence, part, fx.sha(data), federated=True)

    assert {r["format"] for r, *_ in price(doc)} == {fx.MENU[0]}
    bad = dict(doc, verified=verified | {f"{LEAF}|MXL1_K4_10": A})
    with pytest.raises(ValueError, match="federated"):
        pool.check_files(unit, bad)
    with pytest.raises(ValueError, match="federated"):
        price(bad)
    with pytest.raises(ValueError, match="unsupported federated"):
        pool._check_federated_cells(other, doc)
    with pytest.raises(ValueError, match="federated"):
        pool.check_files(unit, dict(doc, cells=doc["cells"] + [[LEAF, 2.5, True]]))



@pytest.mark.parametrize("topology,swapped", [("tp1", "moe_tp_fp32_partial"), ("tp2", "moe_reference_boundaries")])
def test_single_and_batch_refuse_repinned_boundary(tmp_path, topology, swapped, campaign_env, encoder):
    from prismaquant.pqx_export import export_pqx_arm, export_pqx_arms

    formats = dict(routed_moe=[fx.MENU[0], "MXL1_K4_13"], dense=[fx.FOUR], lm_head=[fx.HEAD])
    plan, docs = fx.campaign(tmp_path, topology, candidate_formats=formats, must_understand=["per_expert_mixed_k", MXL1_TOKEN], encoder=encoder)
    summary = fx.solve(tmp_path, docs, tier_rungs=[256, 832], target_rungs=[], uniform_rungs=[], target_resident_bytes=["cap"])
    root = tmp_path / "solved"
    prices = json.loads((root / "prices.json").read_bytes())
    assert prices["inputs"]["artifact"]["moe_boundary"] != swapped
    prices["inputs"]["artifact"]["moe_boundary"] = swapped

    def repin(name, doc):
        raw = fx.codec.encoded(doc)
        (root / name).write_bytes(raw)
        return dict(path=name, byte_count=len(raw), sha256=fx.sha(raw))

    def both(reason):
        ref = repin("tiered_frontier.json", summary)
        shared = dict(lane="pqx", pool="pool", workers=1, source_sha256=summary["inputs"]["b2_pool"]["source_sha256"])
        item = dict(solved=dict(path="solved/tiered_frontier.json", sha256=ref["sha256"]),
                    approved_solve_sha256=ref["sha256"], arm="pact-cap", experiment=True)
        with pytest.raises(ValueError, match=reason):
            export_pqx_arm(shared | item, tmp_path, tmp_path / "single")
        with pytest.raises(ValueError, match=reason):
            export_pqx_arms(dict(shared, arms=[dict(item, output="arm")]), tmp_path, tmp_path / "batch")
        assert not (tmp_path / "single/release").exists() and not (tmp_path / "batch/arm").exists()

    summary["prices"] = repin("prices.json", prices)
    both("decision-approved plan")
    # Even with a replacement decision the model profile is authoritative.
    plan["artifact"]["moe_boundary"] = swapped
    decision = json.loads((root / "decision.json").read_bytes())
    decision["plans"][topology] = summary["inputs"]["plan_inputs"]["sha256"] = fx.codec.sha256(plan)
    summary["decision"] = repin("decision.json", decision)
    summary["inputs"]["b2_pool"]["decision"]["sha256"] = summary["decision"]["sha256"]
    both("MoE boundary differs")



def _expand_scale_fixture(root, plan, spec, costs):
    """Replicate measured fixture spans. Vary each projection's full and TP-local plane sizes."""
    from prismaquant.pqx_topology import pool_roster_sha256

    topo = json.loads((root / spec["topology"]["path"]).read_bytes())
    block = next(b for b in topo["blocks"] if b["module"] == "layers.0.ffn.experts")
    topo["blocks"] = [b for b in topo["blocks"] if not b["module"].endswith(".experts")]
    evidence = costs["routing_evidence"]
    moments = evidence["stacks"]["layers.0.ffn.experts"]
    expand = lambda matrix: [[row * 96 for row in spans] for spans in matrix]
    stack = dict(moments, experts=list(range(384)), span_exposure=expand(moments["span_exposure"]),
                 span_cell_b2=expand(moments["span_cell_b2"]))
    for layer in range(40):
        prefix = f"layers.{layer}.ffn.experts"
        evidence["stacks"][prefix] = stack
        members = []
        for e in range(384):
            for projection in (1, 3, 2):
                template = f"layers.0.ffn.experts.{e%4}.w{projection}"
                name = f"{prefix}.{e}.w{projection}"
                members.append(name)
                k, n = (2048, 4096) if projection == 2 else (4096, 2048)
                plan["units"][name] = dict(plan["units"][template], in_features=k, out_features=n)
                plan["expert_units"][name] = dict(plan["expert_units"][template], expert=e, rows=n, cols=k, tensor=f"{name}.weight")
                evidence["unit_exposure"][name] = costs["sequences_with_gradient"][name] = evidence["unit_exposure"][template]
                span = 6 + (e+layer+projection) % 14
                left, right = (17*e + layer) % 113, (e + 13*projection) % 101
                split = [dict(span=span, exceptions=left), dict(span=span-1, exceptions=right)]
                info = dict(span=span, exceptions=left+right, row=split, column=split, sha256=fx.sha(name.encode()))
                costs["per_unit"][name] = {
                    fmt: dict(row, shape=[n, k], **(dict(mxl1=info) if "mxl1" in row else {}))
                    for fmt, row in costs["per_unit"][template].items()}
        topo["blocks"].append(dict(block, module=prefix, members=members, layer=layer))
    plan["quantizable_params"] = sum(u["out_features"]*u["in_features"] for u in plan["units"].values())
    plan["roster_sha256"] = pool_roster_sha256(
        *(plan[k] for k in ("config_sha256", "index_sha256", "units", "source_keys", "source_rows", "expert_units")),
        {b["module"]: [f for _, f in b["candidate_formats"]] for b in topo["blocks"]})
    plan["topology_sha256"] = spec["topology"]["sha256"] = fx.codec.sha256(topo)
    costs["plan_inputs_sha256"] = spec["plan_inputs"]["sha256"] = fx.codec.sha256(plan)
    for key, doc in (("plan_inputs", plan), ("topology", topo)):
        (root / spec[key]["path"]).write_bytes(fx.codec.encoded(doc))


def _inventory(plan, costs, assignment):
    """Independent wire and resident inventory for the aligned 4096 x 2048 expert fixture."""
    degree = plan["tensor_parallel"]
    ranks, wire, mapped = list(plan["fixed_resident"]), plan["fixed_wire"], set()
    wire += sum(table["disk_bytes"] for table in plan["tables"])
    for name, fmt in assignment.items():
        u = plan["units"][name]
        k, n = u["in_features"], u["out_features"]
        routed = ".experts." in name
        mx = fmt.startswith("MXL1_")
        down = routed and name.endswith(".w2")
        if down:
            mapped.add((name.split(".")[1], mx))
        if mx:
            info = costs["per_unit"][name][fmt]["mxl1"]
            tr = 4096*2048*int(fmt.split("_")[-1])//32
            wire += tr + 16 + 4*info["span"] + 72*512 + 16*info["exceptions"]
            for r in range(degree):
                shard = info if degree == 1 else info[u["tp_axis"]][r]
                ranks[r] += tr//degree + 16 + 4*shard["span"] + 72*512//degree + 16*shard["exceptions"] + 192*down
        else:
            rate = {fx.MENU[0]: 1, fx.MENU[-2]: 3, fx.FOUR: 4, fx.HEAD: 6}[fmt]
            wire += k*n*rate//8 + 2*(k+n) + 4
            if u.get("tp_axis") == "column":
                n //= degree
            if u.get("tp_axis") == "row":
                k //= degree
            for r in range(degree):
                if u.get("rank", r) == r:
                    ranks[r] += k*n*rate//8 + 2*(k+n) + 148*down
    return wire, [r + 8*384*len(mapped) for r in ranks]


@pytest.mark.parametrize("topology", ["tp1", "tp2"])
def test_15360_expert_budget_planning_solve_and_verified_replay(tmp_path, topology, campaign_env, encoder, monkeypatch):
    """One solver worker, one CPU thread and an 8 GiB memory budget per invocation."""
    from fractions import Fraction
    from prismaquant import pqx_tiered_solve as solve

    formats = dict(routed_moe=[fx.MENU[0], "MXL1_K4_10", "MXL1_K4_13"], dense=[fx.MENU[-2], fx.FOUR], lm_head=[fx.HEAD])
    plan, docs = fx.campaign(tmp_path, topology, candidate_formats=formats, must_understand=["per_expert_mixed_k", MXL1_TOKEN], encoder=encoder)
    spec = fx.solve_spec(tmp_path, docs, tier_rungs=[256, 640, 832], target_rungs=[], uniform_rungs=[], target_resident_bytes=["cap"])
    costs = solve.pool_prices(tmp_path, spec["b2_pool"], plan, spec["plan_inputs"]["sha256"], 1)
    _expand_scale_fixture(tmp_path, plan, spec, costs)
    # Substitute the synthetic sensitivity only. Exercise pricing, the routing prior, both solves and replay.
    monkeypatch.setattr(solve, "pool_prices", lambda *_: costs)
    cap = 84_000_000_000 // plan["tensor_parallel"]
    _, outside, _ = solve.rank_budget(spec, plan, solve.release_memory(plan))
    spec["admission_limit_bytes"] = cap + outside[0]
    if topology == "tp2":
        spec["target_resident_bytes"] = [cap]
    name = "pact-cap" if topology == "tp1" else f"pact-{cap}"
    root = tmp_path / "solved"
    root.mkdir()
    solve.solve_tiers(spec, tmp_path, root, fx.pact_campaign._publish_case)
    summary = json.loads((root / "tiered_frontier.json").read_bytes())
    arm, assignment = solve.verify_arm(summary, root, plan, name)
    assert summary["experts"] == 15360 and summary["resident_caps"] == [cap]*plan["tensor_parallel"]
    assert arm["status"] == "complete" and 0 < arm["tier_counts"]["256"] < 15360
    assert max(arm["resident_by_rank"]) <= cap
    assert _inventory(plan, costs, assignment) == (arm["wire_bytes"], arm["resident_by_rank"])
    assert Fraction(arm["routed_search"]["loss_gap_upper_bound"]) >= 0



def test_affine_planes_use_exact_tier_dp_with_variable_intercepts():
    from prismaquant.pqx_tiered_solve import _owner_rung_bytes

    schedule = dict(must_understand=[MXL1_TOKEN], codec_family={str(int(256*r)): "MXL1" for r in RATES})
    bases = [(184, 208), (260, 216), (236, 196)]
    slots = [0, 2, 3, 4, 5]
    menus = {e: [([str(e)], [dict(assignment={str(e): format_mxl1_name(r)},
                                   resident_bytes=[a + 512*s, b + 512*s])
                               for r, s in zip(RATES, slots) if e == 1 or s > 0])]
             for e, (a, b) in enumerate(bases)}
    rows = range(3)
    inputs = ((0, 1), rows, rows, menus, (640, 768, 832, 896, 960), slots, schedule, 2)
    assert _owner_rung_bytes(*inputs) == ((680, 620), (512, 512))
    menus[1][0][1][-1]["resident_bytes"][0] += 1
    assert _owner_rung_bytes(*inputs) is None


@pytest.mark.parametrize("lattice", [0, 1, 3, 4])
@pytest.mark.parametrize("degree", [1, 2])
def test_layer_tables_reconcile_in_price_binder_curve_release_and_runtime(degree, lattice, campaign_env, monkeypatch):
    """A layer of four experts with URTQ1 only, both codecs or MXL1 only. All five accounts have the bytes of this inventory."""
    from prismaquant import pqx_export
    from prismaquant.pact_exact_v2 import price_assignment
    from prismaquant.pact_v2_binder import PQX_BYTE_SCOPE, WorkloadCaps, bind_pqx_problem, pqx_cohorts, validate_pqx_assignment
    from prismaquant.pqx_routed_curve import RoutedCurve

    stack, urtq = "layers.0.ffn.experts", 4 - lattice
    tables = (148*urtq + 32 if urtq else 0) + (192*lattice + 32 if lattice else 0)
    expected = 3*lattice*((3328 if degree == 1 else 1792) + 92) + 3*urtq*(1024//degree + 512) + tables
    assert pqx_runtime.contract_mxl1().dsv41_moe_table_bytes(urtq, 0, 4, mxl1=lattice) == tables

    policy = dict(compat_profile="extended", must_understand=["per_expert_mixed_k", MXL1_TOKEN])
    units, experts, spans, planes = {}, [{} for _ in range(4)], {}, {}
    for e, part in enumerate(experts):
        for p, k, n in ((1, 128, 64), (3, 128, 64), (2, 64, 128)):
            name, checked = f"{stack}.{e}.w{p}", mxl1.inspect_plane(single(n, k))
            units[name] = dict(structure="routed_moe", in_features=k, out_features=n, allow_half_bits=True, mxl1=checked.info,
                               **(dict(tp_axis="row" if p == 2 else "column") if degree == 2 else {}))
            if e < lattice:
                part[name], planes[name] = "MXL1_K4_13", checked
                spans |= {f"{name}.mxl1_trellis": 3328, f"{name}.mxl1_plane": 92}
            else:
                part[name] = fx.MENU[0]
                spans |= {f"{name}.ext.trellis": 1024, f"{name}.su": 2*k, f"{name}.sv": 2*n, f"{name}.urtq1": 4}
    roles, assignment = pqx_cohorts(units, True, **policy)[1], {n: f for part in experts for n, f in part.items()}

    def price(part, **extra):
        return validate_pqx_assignment(part, units, roles, True, degree, runtime="vllm-pqx", **policy, **extra)

    assert price(assignment, include_moe_tables=True) == (sum(spans.values()), (expected,)*degree)
    zero = [0]*degree
    options = [dict(assignment=part, loss="1", wire_bytes=wire, resident_bytes=list(held), scratch_peak=zero, activation_peak=zero,
                    phase_ms=dict(capacity=0), operators=[]) for part in experts for wire, held in [price(part)]]
    problem = bind_pqx_problem(dict(lane="pqx", byte_scope=PQX_BYTE_SCOPE, units=units, blocks=[[o] for o in options], runtime="vllm-pqx",
                                    fixed=dict(fixed_wire=0, fixed_resident=zero), fixed_wire=0, fixed_resident=zero, **policy),
                               WorkloadCaps(None, None, None, None))
    assert price_assignment(problem.plan, tuple(sorted(assignment.items()))).resident_by_rank == (expected,)*degree
    menus = {(stack, e): [(list(o["assignment"]), [o])] for e, o in enumerate(options)}
    curve = RoutedCurve(list(menus), menus, {fx.MENU[0]: 256, "MXL1_K4_13": 832}, {(stack, codec): 32 for codec in ("URTQ1", "MXL1")})
    assert [res for *_, res in curve.points] == [(expected,)*degree]
    monkeypatch.setattr(pqx_export, "_file_bytes", lambda release, lattice: lattice.update(planes) or dict(spans))
    plan = dict(release_topology=f"tp{degree}", units=units, tables=[], must_understand=policy["must_understand"])
    assert pqx_export.release_bytes(None, plan, ()) == (sum(spans.values()), [expected]*degree)
    if hasattr(campaign_env, "MXL1_RUNTIME_CONTRACT"):
        assert pqx_runtime.identity_mxl1() == pqx_runtime.PIN_MXL1
        assert _live_layer_bytes(campaign_env, monkeypatch, units, assignment, degree, lattice) == expected


def _live_layer_bytes(reader, monkeypatch, units, assignment, degree, lattice):
    """Bind one rank with ``Mxl1Handle`` of the installed reader and count it with its census. Only the native plans are stand-ins:
    each one keeps its tables and its own map. The handle refuses a plan with other bytes."""
    from vllm_pqx import ops

    def plan(trellises, planes, g2l, *shape, limit, round_expert_bf16):
        held = [*trellises, *(p.clone() for p in planes), g2l.clone(), torch.zeros(64*len(planes), dtype=torch.uint8)]
        return SimpleNamespace(resident_tensors=lambda: held, workspace_bytes=lambda rows: 0)

    monkeypatch.setattr(ops, "require_mxl1_moe", lambda device: plan)
    sizes, pairs, layer = [], [], torch.nn.Module()
    shapes = {n: (u["in_features"] // (degree if n.endswith("2") else 1), u["out_features"] // (1 if n.endswith("2") else degree)) for n, u in units.items()}
    for name, (k, n) in shapes.items():
        sizes += [k*n*13//32] if assignment[name].startswith("MXL1_") else [k*n//8, 2*k, 2*n]
    layer.register_buffer("slab", torch.zeros(reader.urtq1_moe_slab_bytes(sizes), dtype=torch.uint8))
    start = 0
    for name, (k, n) in list(shapes.items())[:3*lattice]:
        size = k*n*13//32
        pairs.append((layer.slab[start:start + size].view(torch.int16).view(k//16, n//16, 52), torch.frombuffer(bytearray(single(n, k)), dtype=torch.int16)))
        start += reader.aligned_slab_slot(size)
    if pairs:
        ops.Mxl1Handle(layer, "experts", pairs, tuple(range(lattice)), global_num_experts=4, topk=2, act_limit=10., pool=ops.Urtq1WorkspacePool(), rows=8)
    if lattice < 4:
        held = [layer.slab, torch.zeros(148*(4 - lattice), dtype=torch.uint8), torch.zeros(4, dtype=torch.int64)]
        layer._pqx_urtq1_plans = (SimpleNamespace(plan=SimpleNamespace(resident_tensors=lambda: held)),)
    return pqx_runtime.census(layer, device="cpu", rc=reader)[0]


def test_another_table_contract_of_the_runtime_is_refused(campaign_env, monkeypatch):
    from prismaquant.pqx_schedule import urtq1_moe_plan_tables

    reader = vars(pqx_runtime.contract_mxl1())
    units = {f"{LEAF[:-4]}{e}.w{p}": {} for e in range(4) for p in (1, 2, 3)}
    roles = {n: ("layers.0.ffn.experts", int(n[-4]), n[-2:]) for n in units}
    names = lambda: urtq1_moe_plan_tables(units, roles, True, 1, "vllm-pqx", must_understand=[MXL1_TOKEN])["layers.0.ffn.experts"]
    assert names() == {("table", 0, f"{codec}_moe_plan:layers.0.ffn.experts"): (0, (32,)) for codec in ("urtq1", "mxl1")}
    # The reader before vllm-pqx#36 kept no MXL1 table.
    old = lambda urtq, mx, total, *, mxl1=0: 148*urtq + 8*total if urtq else 0
    monkeypatch.setattr(pqx_runtime, "contract_mxl1", lambda: SimpleNamespace(**(reader | dict(dsv41_moe_table_bytes=old))))
    with pytest.raises(ValueError, match="differ from the runtime"):
        names()


def test_curve_points_have_the_loss_and_bytes_of_real_assignments():
    """Two layers of three experts. Each map has its own power of two, so a lost, repeated or kept map changes the bytes."""
    from fractions import Fraction
    from itertools import product
    from random import Random
    from prismaquant.pqx_routed_curve import RoutedCurve

    rng, formats = Random(6661), {fx.MENU[0]: 256, "MXL1_K4_10": 640, "MXL1_K4_13": 832}
    maps = {("a", "URTQ1"): 8, ("a", "MXL1"): 16, ("b", "URTQ1"): 32, ("b", "MXL1"): 64}
    experts = [(layer, e) for layer in "ab" for e in range(3)]
    rows = {e: [dict(assignment={str(e): fmt}, loss=rng.randint(40, 60) - 15*i, resident_bytes=[1000*(rng.randint(2, 9) + 6*i) for _ in range(2)])
                for i, fmt in enumerate(formats)] for e in experts}
    every = {}
    for choice in product(range(3), repeat=6):
        picked = [rows[e][i] for e, i in zip(experts, choice)]
        held = sum(maps[plan] for plan in {(layer, "MXL1" if i else "URTQ1") for (layer, _), i in zip(experts, choice)})
        every[choice] = sum(o["loss"] for o in picked), tuple(held + sum(o["resident_bytes"][r] for o in picked) for r in range(2))
    curve = RoutedCurve(experts, {e: [([str(e)], rows[e])] for e in experts}, formats, maps)
    points = [(tag, Fraction(loss, curve.scale), res) for tag, loss, res in curve.points]
    assert len(points) > 6 and {p[1:] for p in points} <= set(every.values())
    for tag, loss, budget in points:
        picks, cert = curve.pack(tag, budget, [], {})
        found, held = every[tuple(map(list(formats.values()).index, picks))]
        best = min(cost for cost, res in every.values() if all(a <= b for a, b in zip(res, budget)))
        assert all(a <= b for a, b in zip(held, budget)) and Fraction(cert["loss_lower_bound"]) <= best <= found <= loss


def test_marginal_packing_charges_first_map_and_recovers_last_map():
    from prismaquant.pqx_routed_curve import RoutedCurve

    formats = {fx.MENU[0]: 256, "MXL1_K4_10": 640, "MXL1_K4_13": 832}
    # A non-hull 640 choice is the best feasible residual upgrade. The only expert leaves URTQ1, so the MXL1 map replaces the last URTQ1 map.
    menus = {("stack", 0): [(["leaf"], [dict(assignment={"leaf": fmt}, loss=loss, resident_bytes=held)
                for fmt, loss, held in zip(formats, [10, 8, 0], [[10, 10], [20, 22], [28, 29]])])]}
    curve = RoutedCurve(list(menus), menus, formats, {("stack", "URTQ1"): 8, ("stack", "MXL1"): 8})
    tag, loss, res = curve.window([28, 30], [0, 0], [0, 0])[0]
    assert (loss, res) == (10, (18, 18))
    picks, cert = curve.pack(tag, [28, 30], [], {})
    assert picks == (640,) and cert["method"] == "marginal_sweep_v1"
    assert curve.pack(tag, [28, 29], [], {})[0] == (256,)
    assert not curve.window([18, 17], [0, 0], [0, 0])



def test_mixed_curve_is_byte_identical_with_two_solver_workers(tmp_path, campaign_env, encoder):
    from prismaquant import pqx_tiered_solve as solve

    formats = dict(routed_moe=[fx.MENU[0], "MXL1_K4_10", "MXL1_K4_13"], dense=[fx.FOUR], lm_head=[fx.HEAD])
    plan, docs = fx.campaign(tmp_path, candidate_formats=formats, text=fx.text_config(n_routed_experts=20),
                             must_understand=["per_expert_mixed_k", MXL1_TOKEN], encoder=encoder)
    dense = plan["fixed_resident"][0]
    for n, u in plan["units"].items():
        if ".experts." not in n:
            k, out = u["in_features"], u["out_features"]
            dense += k*out*(6 if n == "lm_head" else 4)//8 + 2*(k+out)
    cap = dense + 40*7200
    spec = fx.solve_spec(tmp_path, docs, tier_rungs=[256, 640, 832], target_rungs=[], uniform_rungs=[], target_resident_bytes=[cap, "cap"])
    if not hasattr(campaign_env, "MXL1_RUNTIME_CONTRACT"):
        # Spawned workers in the legacy test environment have no MXL1 runtime.
        spec.pop("runtime")
    for count in (1, 2):
        out = tmp_path / str(count)
        out.mkdir()
        solve.solve_tiers(dict(spec, workers=count), tmp_path, out, fx.pact_campaign._publish_case)
        summary = json.loads((out / "tiered_frontier.json").read_bytes())
        arm, _ = solve.verify_arm(summary, out, plan, f"pact-{cap}")
        assert 0 < arm["tier_counts"]["256"] < 40 and arm["resident_by_rank"][0] <= cap
        assert summary["arms"]["pact-cap"]["tier_counts"] == {"832": 40}
    def files(folder):
        return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*.json")}
    assert files(tmp_path / "1") == files(tmp_path / "2")



@pytest.mark.parametrize("topology", ["tp1", "tp2"])
def test_exact_all_lattice_budget_includes_every_plane(tmp_path, topology, campaign_env, encoder):
    from prismaquant import pqx_tiered_solve as solve

    formats = dict(routed_moe=[format_mxl1_name(r) for r in RATES], dense=[fx.FOUR], lm_head=[fx.HEAD])
    plan, docs = fx.campaign(tmp_path, topology, candidate_formats=formats, must_understand=["per_expert_mixed_k", MXL1_TOKEN], encoder=encoder)
    summary = fx.solve(tmp_path, docs, tier_rungs=[640, 768, 832, 896, 960], uniform_rungs=[], target_rungs=[], target_resident_bytes=["cap"])
    arm, assignment = solve.verify_arm(summary, tmp_path / "solved", plan, "pact-cap")
    assert arm["tier_counts"] == {"960": 8} and "routed_search" not in arm
    dense = plan["fixed_wire"] + sum(table["disk_bytes"] for table in plan["tables"])
    for n, fmt in assignment.items():
        if ".experts." in n:
            assert fmt == "MXL1_K4_15"
        else:
            unit = plan["units"][n]
            k, out = unit["in_features"], unit["out_features"]
            dense += k*out*(6 if n == "lm_head" else 4)//8 + 2*(k+out) + 4
    assert arm["wire_bytes"] == dense + 24*(3840+92)
    # Each of the two layers keeps the tables of its MXL1 plan. One byte less has to lower the rate of one expert.
    ranks = [r + 24*((3840 if topology == "tp1" else 2048) + 92) + 2*(4*192 + 32) for r in _dense_ranks(plan)]
    assert arm["resident_by_rank"] == ranks
    (tmp_path / "solved").rename(tmp_path / "base")
    cap = max(ranks)
    summary = fx.solve(tmp_path, docs, tier_rungs=[640, 768, 832, 896, 960], uniform_rungs=[], target_rungs=[], target_resident_bytes=[cap, cap - 1])
    assert summary["arms"][f"pact-{cap}"]["tier_counts"] == {"960": 8}
    arm, _ = solve.verify_arm(summary, tmp_path / "solved", plan, f"pact-{cap - 1}")
    assert arm["status"] == "complete" and arm["tier_counts"] == {"896": 1, "960": 7} and max(arm["resident_by_rank"]) < cap



def test_slope_order_resolves_sub_float_differences_and_exact_ties():
    from fractions import Fraction
    from prismaquant.pqx_routed_curve import _sort_marginals

    n = 2**62
    moves = [(-n+1, n, 9), (-2, 4, 3), (-n, n+1, 7), (-1, 2, 2), (-1, 1, 3)]
    expected = sorted(moves, key=lambda m: (Fraction(m[0], m[1]), m[2]))
    _sort_marginals(moves)
    assert moves == expected
