"""The subsampled DSV4.1 probe against the production encoders, with small stand-in codecs on the CPU (#6661)."""
from copy import deepcopy
from dataclasses import replace
import math
from types import SimpleNamespace

import pytest
import torch

from prismaquant import pqx_dsv41_probe as P, urtq_encode_fast as Q, urtq_spec as U
from prismaquant.mxl1 import GAIN as STRETCH
from prismaquant.pqx_dsv41_contract import factor_dsv41_gram

E, N, K, S = 4, 192, 320, 3


class Ring:
    """Two valid circular streams for each URTQ1 tile, and a scalar MXL1 codec that reads exponents and stretches as the kernel does."""

    def __init__(self):
        self.launches = []

    def urtq_codeword_table(self, device):
        return torch.from_numpy(U.codeword_table().copy())

    def urtq_trellis_search_workspace_bytes(self, tiles, k2):
        return 1

    def urtq_trellis_search_workspace_bytes_k4(self, tiles, *, k4):
        return 1

    def urtq_trellis_search(self, x, gain, k2, codes, values, work, *, status, k4=4):
        raw = torch.tensor([0, 65535])
        again = ((raw << 5 | raw >> 11) & 0xFFFF) ^ 0xA5C3
        y = U.codeword_values(raw).float()[:, None].repeat(1, 256)
        if k4 < 4:  # A slot of width 0 has the phase codeword.
            y[:, (1 if k4 == 2 else 3)::(2 if k4 == 2 else 4)] = U.codeword_values(again).float()[:, None]
        pick = ((x[:, None] - y[None]).square() * gain.float()[:, None].square()).sum(2).argmin(1)
        codes.copy_(-pick[:, None].expand_as(codes).to(torch.int16))
        values.copy_(y[pick])

    def urtq_trellis_search_k4(self, x, gain, codes, values, work, *, k4, status):
        self.urtq_trellis_search(x, gain, None, codes, values, work, status=status, k4=k4)

    def urtq_pack(self, codes, k2, out, *, status):
        out.copy_(codes[:, :1])

    def urtq_pack_k4(self, codes, out, *, k4, status):
        out.copy_(codes[:, :1])

    def mxfp4_workspace_bytes(self, tiles, q):
        return tiles

    def mxfp4_search(self, x, gain, exps, plane, q, work, status):
        self.launches.append(len(x))
        lo, span = int(plane[2]) & 255, int(plane[2]) >> 8
        assert x.abs().max() <= 65504 and 0 <= gain.min() and gain.max() <= 65504  # The real kernel sets the status 0x1.
        assert lo >= 114 and lo + span <= 141 and int(exps.min()) >= lo and int(exps.max()) < lo + span
        table, r, e = plane[8:8 + 2 * span].clone().view(torch.float32), torch.arange(256), exps.long()
        e = e[:, (r >> 5) + (r & 4) * 2]
        unit, s = torch.exp2(e.float() - 127), table[e - lo]
        assert ((s >= 3.53125 * unit) & (s <= 6 * STRETCH * unit * 1.0001)).all()
        z = torch.linspace(-.7, .7, 16 if q > 13 else 12) * s[..., None]
        v = (z.abs() / unit[..., None]).clamp_max(6)
        pitch = torch.where(v < 2, .5, torch.where(v < 4, 1., 2.))
        level = torch.copysign(torch.round(v / pitch) * pitch * unit[..., None], z)
        pick = (level * gain[..., None] - (x * gain)[..., None]).square().argmin(2, keepdim=True)
        return pick[:, :4 * q, 0].to(torch.int16), level.gather(2, pick)[..., 0]


def gram(k, n, rng):
    x = torch.randn(n, k, generator=rng) @ (torch.eye(k) + .3 * torch.randn(k, k, generator=rng) / k ** .5) * torch.linspace(.5, 2, k)
    return x.T @ x


def lattice_source(j, rng):
    lo, span = 118 + j % 3, 4
    exps = torch.randint(lo, lo + span, (K // 32, N), generator=rng).to(torch.uint8)
    table = (3.6 + 15 * torch.rand(span, generator=rng)) * torch.exp2(torch.arange(lo, lo + span).float() - 127)
    plane = torch.cat((torch.tensor([0x584D, 0x314C, lo | span << 8, 0, 0, 0, 0, 0], dtype=torch.int16), table.view(torch.int16)))
    return Q.Mxl1Source(exps.repeat_interleave(2, 0).reshape(-1, 16), plane, plane, dict(span=span, exceptions=0))


@pytest.fixture(scope="module")
def world():
    """Projections with a dead row, a dead column and mixed prices, and two kinds of factor."""
    rng, backend = torch.Generator().manual_seed(5), Ring()
    factors = [Q.factor_routed_gram(gram(K, 900, rng), 900, gram(K, 2000, rng), 1.0, .3) if j < 3
               else Q.factor_routed_gram(gram(K, 700, rng), 700, None, .5, .4) for j in range(E)]
    weights = [torch.randn(N, K, generator=rng) * .02 * (.5 + torch.rand(N, 1, generator=rng)) for _ in range(E)]
    weights[1][5], weights[2][:, 7] = 0, 0
    prices = [None if j % 2 else .1 + torch.rand(N, generator=rng) for j in range(E)]
    return SimpleNamespace(ctx=Q.DeviceEncoderContext("cpu", backend=backend, allow_v11=True), backend=backend, factors=factors, weights=weights, prices=prices,
                           sources=[lattice_source(j, rng) for j in range(E)], every=torch.arange(N // 16).expand(E, -1),
                           some=torch.stack([torch.randperm(N // 16, generator=rng)[:S] for _ in range(E)]))


def probe_of(w, blocks, sources=None):
    return P.Probe(P.Batch(Q, w.ctx, w.weights, w.factors, w.prices, sources), blocks)


@pytest.mark.parametrize("rate", [0.5, 0.75, 1, 1.25, 1.75])
def test_urtq1_codes_and_loss_equal_production(world, monkeypatch, rate):
    monkeypatch.setattr(Q, "REFIT_PASSES", 0)
    monkeypatch.setattr(Q, "GAINS", (P.GAIN[rate],))
    stored = Q.encode_urtq_batch(world.ctx, world.weights, world.factors, rate, p_outs=world.prices, allow_v11=True)
    full, few = probe_of(world, world.every), probe_of(world, world.some)
    render = full.urtq1(rate, keep=True)
    loss = full.losses(render, False)
    assert torch.equal(torch.stack([U.urtq_windows(r.tensors["ext.trellis"], rate) for r in stored]), full.codes.long() & 0xFFFF)
    assert all(abs(float(a.sum()) / r.proxy_error - 1) < 2e-3 for a, r in zip(loss, stored))  # The stored scales are FP16.
    torch.testing.assert_close(few.losses(few.urtq1(rate), False), loss.gather(1, world.some), rtol=1e-5, atol=0)
    assert (full.losses(render, True).sum(1) <= loss.sum(1) * (1 + 1e-9)).all()  # The best scale of a column is never worse.


@pytest.mark.parametrize("rate", [2.5, 3, 3.25, 3.5, 3.75])
def test_merged_mxl1_launch_equals_production(world, rate):
    stored = [Q.encode_mxl1_linear(world.ctx, s, w, f, rate, p_out=p) for s, w, f, p in zip(world.sources, world.weights, world.factors, world.prices)]
    full, few = probe_of(world, world.every, world.sources), probe_of(world, world.some, world.sources)
    world.backend.launches.clear()
    render = full.mxl1(rate, keep=True)
    words, launches = full.codes, list(world.backend.launches)
    assert torch.equal(render, full.mxl1(rate, group=1, keep=True)) and torch.equal(words, full.codes)
    assert torch.equal(words, torch.stack([r.tensors["mxl1_trellis"] for r in stored]))
    assert launches == [E * N // 16] * (K // 16)  # One launch for each step holds all matrices.
    loss = full.losses(render, False)
    assert all(abs(float(a.sum()) / r.proxy_error - 1) < 1e-5 for a, r in zip(loss, stored))
    torch.testing.assert_close(few.losses(few.mxl1(rate), False), loss.gather(1, world.some), rtol=1e-5, atol=0)


@pytest.mark.parametrize("fit", [False, True])
def test_loss_keeps_its_digits_beside_a_dominant_direction(world, fit):
    """The energies of the source and the render are equal in 24 bits here, so their difference is noise."""
    one = torch.ones(K) / K ** .5
    w = SimpleNamespace(**vars(world) | dict(factors=[replace(f, h=f.h + 1e7 * torch.outer(one, one)) for f in world.factors]))
    probe = probe_of(w, world.some)
    error = .003 * torch.randn(probe.w.shape, generator=torch.Generator().manual_seed(2)) * probe.v * probe.live_out
    render = probe.w - (error - error.mean(1, keepdim=True))
    h, x, y = torch.stack([f.h for f in w.factors]).double(), probe.w.double(), render.double()
    if fit:
        y = y * torch.nan_to_num((x * (h @ y)).sum(1, keepdim=True) / (y * (h @ y)).sum(1, keepdim=True), nan=1.0)
    want = ((x - y) * (h @ (x - y)) * probe.p).sum(1).view(E, S, 16).sum(2)
    torch.testing.assert_close(probe.losses(render, fit), want, rtol=.005, atol=0)
    assert float((((x * (h @ x)).sum(1) * probe.p[:, 0]).view(E, S, 16).sum(2) / want).median()) > 1e5  # The energy of the source.


def test_loss_of_one_visit_is_not_negative(world):
    """The best scale of each column removes the only error that a Gram of rank 1 can see. Layer 27 has such an expert."""
    rng = torch.Generator().manual_seed(4)
    row = torch.rand(K, generator=rng)
    probe = probe_of(SimpleNamespace(**vars(world) | dict(weights=[w.abs() for w in world.weights], factors=[replace(f, h=torch.outer(row, row)) for f in world.factors])), world.every)
    loss = torch.stack([probe.losses(probe.w * (1 + .3 * torch.randn(probe.w.shape, generator=rng)), True) for _ in range(4)])
    assert (loss >= 0).all() and float(loss.max()) < 1e-9 * float(probe.losses(torch.zeros_like(probe.w), False).sum())


def column(h, w, render, fit):
    """The loss of one 16 by 16 block under the Gram ``h``, as the probe computes it."""
    probe = SimpleNamespace(w=w[None], b=SimpleNamespace(h=[h]), p=torch.ones(1, 1, 16))
    return float(P.Probe.losses(probe, render[None], fit))


def test_a_loss_below_its_rounding_is_refused():
    h, w, zero = torch.eye(16), torch.zeros(16, 16), torch.zeros(16, 16)
    h[0, 1] = h[1, 0] = 1.25
    w[0], w[1] = 1, -1
    assert float((w * (h @ w)).sum()) == -8 and Q.factor_routed_gram(h, 1, None, .5, 1.).h.isfinite().all()  # The damping hides the negative direction.
    for fit in (False, True):
        with pytest.raises(ValueError, match="not positive semidefinite"):
            column(h, w, zero, fit)
    h[0, 1] = h[1, 0] = 1 + 2 ** -23  # The true loss is zero. One rounding of an entry gives -2^-22 for each column.
    assert float((w * (h @ w)).sum()) == -16 * 2 ** -22 and column(h, w, zero, False) == 0
    h[0, 1] = h[1, 0] = 1 + 2 ** -18
    with pytest.raises(ValueError, match="not positive semidefinite"):
        column(h, w, zero, False)


def test_indefinite_gram_of_production_width_is_refused(world):
    """One direction of energy -0.02 of the mean. The limit at 5,120 inputs stays far below a wrong loss."""
    x = torch.randn(5120, 1, generator=torch.Generator().manual_seed(1))
    x = x / x.norm()
    w = x.expand(-1, 16) * 1.0
    with pytest.raises(ValueError, match="not positive semidefinite"):
        column(torch.eye(5120) - 1.02 * x @ x.T, w, torch.zeros_like(w), False)


def test_scale_of_one_visit_is_that_of_the_encoder():
    """A render of the opposite sign gets no negative scale. The encoder keeps its scale too, and its refit does not win."""
    h, w = torch.ones(16, 16), torch.zeros(16, 16)
    w[0] = 1
    assert column(h, w, -w, True) == 64 and column(h, w, w / 2, True) == 0
    live = torch.ones(16, 1, dtype=torch.bool)
    _, loss, _ = Q._refit_and_store(h, torch.ones(1, 16), torch.ones(16, 1), torch.ones(1, 16), live, live.T, lambda: [(slice(0, 16), w, -w)])
    assert loss == 64


def plane(lo, span):
    table = 4.0 * torch.exp2(torch.arange(lo, lo + span).float() - 127)
    return torch.cat((torch.tensor([0x584D, 0x314C, lo | span << 8, 0, 0, 0, 0, 0], dtype=torch.int16), table.view(torch.int16)))


def test_merge_planes_moves_each_matrix_by_a_power_of_two():
    alone = plane(119, 5)
    assert P.merge_planes([alone]) == ([0], alone)
    shifts, merged = P.merge_planes([plane(119, 5), plane(117, 7), plane(121, 3)])
    assert shifts == [114 - 119, 119 - 117, 126 - 121] and int(merged[2]) == 114 | 15 << 8
    assert torch.equal(merged[8:].clone().view(torch.float32), 4.0 * torch.exp2(torch.arange(114, 129).float() - 127))  # The stretch is that of the exponent.
    with pytest.raises(ValueError, match="do not fit"):
        P.merge_planes([plane(114, 20), plane(114, 7)])


def test_split_planes_limits_the_matrices_and_the_exponents():
    spans = lambda *v: [plane(114, n) for n in v]
    assert P.split_planes(spans(4, 4, 4, 4, 4, 4, 4), 6) == [slice(0, 6), slice(6, 7)]
    assert P.split_planes(spans(10, 10, 10), 6) == [slice(0, 2), slice(2, 3)]
    assert P.split_planes(spans(27, 2), 6) == [slice(0, 1), slice(1, 2)]  # A wide plane keeps its own header.
    for planes in (spans(4, 9, 12, 3, 26, 1), spans(27, 27)):
        assert all(sum(int(p[2]) >> 8 for p in planes[part]) <= P.EXPONENTS or part.stop - part.start == 1 for part in P.split_planes(planes, 6))


def test_pick_blocks_follows_the_predicted_loss():
    energy = torch.tensor([[1., 1, 1, 1, 1, 1, 1, 1], [0, 0, 97, 0, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float64)
    got = P.pick_blocks(energy, 4)
    assert sorted(got[0].tolist()) == [0, 2, 4, 6] or len(set(got[0].tolist())) == 4
    assert got[1].tolist() == [2, 2, 2, 2]  # Each stratum of a concentrated matrix has the same block.
    assert ((0 <= got) & (got < 8)).all()


def test_a_matrix_of_zeros_has_no_loss(world):
    w = SimpleNamespace(**vars(world) | dict(weights=[torch.zeros(N, K), *world.weights[1:]]))
    probe = probe_of(w, 4, w.sources)
    for render, fit in ((probe.urtq1(1), True), (probe.mxl1(3.25), False)):
        estimate = probe.estimate(probe.losses(render, fit))
        assert estimate[0] == 0 and estimate.isfinite().all() and (estimate[1:] > 0).all()


@pytest.mark.parametrize("scale", [1e-30, 1e12])
def test_mxl1_gain_stays_in_the_range_of_the_kernel(world, scale):
    """The kernel refuses a gain above 65,504 with the status 0x1."""
    w = SimpleNamespace(**vars(world) | dict(prices=[torch.full((N,), scale), *world.prices[1:]]))
    probe = probe_of(w, 4, w.sources)
    *_, gain, _ = probe._shifted(6)
    assert gain.isfinite().all() and 0 <= gain.min() and gain.max() <= 1
    base = probe_of(SimpleNamespace(**vars(world) | dict(prices=[None, *world.prices[1:]])), probe.blocks, world.sources)
    assert torch.equal(probe.mxl1(3.5), base.mxl1(3.5))  # The size of a constant price does not change a choice.
    probe.p[1] = 0  # Without its floor, the shift of a matrix without a gain is not finite.
    probe.lattice.clear()
    assert probe.mxl1(3.5)[[0, 2, 3]].equal(base.mxl1(3.5)[[0, 2, 3]]) and probe._shifted(6)[3][:, 1].eq(0).all()
    probe.p[1] = math.inf
    probe.lattice.clear()
    with pytest.raises(ValueError, match="outside the range"):
        probe.mxl1(3.5)


@pytest.mark.parametrize("role,n", [("w1", 40), ("w1", 0), ("w2", 4000), ("w2", 30)])
def test_undamped_factor_changes_only_the_metric(role, n):
    rng = torch.Generator().manual_seed(3)
    args = gram(K, max(n, 1), rng) * (n > 0), n, None if role == "w2" else gram(K, 3000, rng)
    want, got = factor_dsv41_gram(Q, *args, role), P.undamped_factor(Q, args, role)
    for name in want.__dataclass_fields__:
        a, b = getattr(want, name), getattr(got, name)
        if name != "h":
            assert torch.equal(a, b) if torch.is_tensor(a) else a == b, name
    metric = args[0] if role == "w2" else Q.shrink_cold_expert_gram(args[0], args[2], n)
    assert torch.equal(got.h, metric) and not torch.equal(want.h, got.h)
    if role == "w1" and n:
        assert float(metric.diagonal().sum(dtype=torch.float64)) == pytest.approx(K, rel=1e-5)
    with pytest.raises(ValueError, match="routed Gram"):
        P.undamped_factor(Q, (args[0], n, args[0] if role == "w2" else None), role)
    if not n:  # The encoder refuses a signal without a visit, and a prior without a signal.
        for bad in ((args[2], 0, args[2]), (args[0], 0, args[0])):
            with pytest.raises(ValueError, match="routed Gram signal"):
                P.undamped_factor(Q, bad, role)


def layer_inputs(world, experts):
    """What ``probe_layer`` uses of the encoder inputs. ``w1`` and ``w3`` are N by K and share a Gram, and ``w2`` is the other way round."""
    rng, leaf = torch.Generator().manual_seed(11), "layers.3.ffn.experts.{}.{}".format
    x = torch.randn(500, K, generator=rng).bfloat16()
    layers = {leaf(e, r): (None, None, (N, K), leaf(e, "w1")) if r != "w2" else (None, None, (N, K), leaf(e, "w2")) for e in range(experts) for r in P.ROLES}
    samples = {e: [60, 0, 4000, 7][e] for e in range(experts)}
    prior, seen = gram(K, 2000, rng), []
    w = {k: torch.randn(N, K, generator=rng) * .02 for k in layers}
    grams = {}
    for e, n in samples.items():
        grams[leaf(e, "w1")] = gram(K, max(n, 1), rng) * (n > 0), n, prior
        grams[leaf(e, "w2")] = gram(K, max(n, 30), rng) * (n > 0), n, None if n else prior

    def batch(step):
        seen.append(sorted({int(k.split(".")[4]) for k in step}))
        return dict(w={k: w[k] for k in step}, gram={o: grams[o] for o in {s[3] for s in step.values()}}, price={k: (None, "unit") for k in step},
                    mxl1={k: lattice_source(0, torch.Generator().manual_seed(1)) for k in step})
    common = SimpleNamespace(Q=Q, leaves=lambda t, layer, ids: {k: v for k, v in layers.items() if int(k.split(".")[4]) in ids} | {"layers.3.attn.wkv": None})
    bank = SimpleNamespace(w=torch.zeros(500, 8), x=x, dev="cpu", sweep=SimpleNamespace(TILE=128, route="kept"))
    return SimpleNamespace(common=common, t={}, batch=batch, experts=bank, w=w, grams=grams, leaf=leaf, seen=seen)


def test_probe_layer_prices_one_visit(world):
    inputs = layer_inputs(world, 3)
    inputs.grams[inputs.leaf(1, "w2")] = inputs.grams[inputs.leaf(1, "w2")][0], 0, inputs.grams[inputs.leaf(1, "w1")][2]
    labels = []
    x2, shapes, rows, waited = P.probe_layer(inputs, world.ctx, 3, [0, 1, 2], [(False, [0.5, 1], 4), (True, [3.25], 3)], batch=2, check_memory=labels.append)
    assert x2 == pytest.approx(float(inputs.experts.x.double().square().sum() / 500)) and shapes == {r: [N, K] for r in P.ROLES}
    assert waited >= 0 and inputs.seen == [[0, 1], [2]] and labels == ["experts 0 to 1", "experts 2 to 2"]
    assert [rows[str(e)]["samples"] for e in range(3)] == [60, 0, 4000] and isinstance(inputs.experts.sweep, P.Fp32Products) and inputs.experts.sweep.route == "kept"
    for e, n in ((0, 60), (1, 0), (2, 4000)):
        assert [len(v) for v in rows[str(e)]["losses"]] == [3, 3, 3] and rows[str(e)]["mxl1_planes"][0] == dict(span=4, exceptions=0, plane_bytes=32)
        for i, role in enumerate(P.ROLES):
            owner = inputs.leaf(e, "w2" if role == "w2" else "w1")
            factor = P.undamped_factor(Q, inputs.grams[owner], "w2" if role == "w2" else "w1")
            probe = P.Probe(P.Batch(Q, world.ctx, [inputs.w[inputs.leaf(e, role)]], [factor], [None]), 4)
            unit = 1 / max(n, 1) if role == "w2" else x2 / float(factor.h.diagonal().sum(dtype=torch.float64))
            assert rows[str(e)]["losses"][i][1] == pytest.approx(float(probe.estimate(probe.losses(probe.urtq1(1), True))) * unit, rel=1e-5)


PLAN = dict(menus=dict(routed=[0.5, 1, 3.25, 3.75]), codec_family={"128": "URTQ1", "256": "URTQ1", "832": "MXL1", "960": "MXL1"})
SHAPES = dict(w1=[2304, 5120], w3=[2304, 5120], w2=[5120, 2304])


def probe_doc(codec="mxl1", experts=2):
    rates = P.codec_rates(PLAN, codec)
    half = dict(span=3, exceptions=1)
    planes = [dict(span=4, exceptions=2, plane_bytes=P.plane_bytes(4, 2, SHAPES[r]), sha256="a" * 64, row=[half, half], column=[half, half]) for r in P.ROLES]
    row = dict(samples=7, losses=[[0.5] * len(rates) for _ in P.ROLES], **(dict(mxl1_planes=planes) if codec != "urtq1" else {}))
    return dict(schema=P.SCHEMA, layer=3, codec=codec, rates=rates, blocks_per_proj=8, capture_manifest_sha256="c" * 64, code_sha256="d" * 64, x2=1.5, shapes=deepcopy(SHAPES),
                experts={str(e): deepcopy(row) for e in range(experts)}, host="sparky")


def check(doc, codec="mxl1", **changed):
    return P.validate_probe_doc(doc, **dict(layer=3, codec=codec, rates=P.codec_rates(PLAN, codec), blocks=8, experts=2, capture_manifest_sha256="c" * 64, code_sha256="d" * 64) | changed)


@pytest.mark.parametrize("codec", ["urtq1", "mxl1", "all"])
def test_validate_probe_doc_accepts_each_codec(codec):
    doc = probe_doc(codec)
    assert check(doc, codec) is doc and check(doc, codec, shapes=SHAPES, files=["probe.json"]) is doc
    assert P.codec_rates(PLAN, codec) == dict(urtq1=[0.5, 1], mxl1=[3.25, 3.75], all=[0.5, 1, 3.25, 3.75])[codec]


@pytest.mark.parametrize("path,value,message", [
    (("schema",), "dsv41.probe.v0", "not a probe document"), (("layer",), 4, "another layer"), (("codec",), "urtq1", "another codec"), (("rates",), [3.25], "another rates"),
    (("blocks_per_proj",), 4, "another blocks_per_proj"), (("blocks_per_proj",), 8.0, "another blocks_per_proj"), (("capture_manifest_sha256",), "e" * 64, "another capture_manifest_sha256"),
    (("code_sha256",), "e" * 64, "another code_sha256"), (("x2",), 0.0, "no input energy"), (("x2",), math.nan, "no input energy"),
    (("shapes", "w2"), [5120], "another matrix shape"), (("experts", "1"), None, "the experts are not 0 to 1"), (("experts", "2"), {}, "the experts are not 0 to 1"),
    (("experts", "0", "samples"), -1, "expert 0 fields"), (("experts", "0", "samples"), True, "expert 0 fields"), (("experts", "0", "extra"), 1, "expert 0 fields"),
    (("experts", "1", "losses", 1), [0.5], "expert 1 needs one finite"), (("experts", "1", "losses", 2, 0), math.nan, "expert 1 needs one finite"),
    (("experts", "1", "losses", 2, 1), math.inf, "expert 1 needs one finite"), (("experts", "1", "losses", 0, 0), -1e-9, "expert 1 needs one finite"),
    (("experts", "1", "losses", 0, 0), 1, "expert 1 needs one finite"), (("experts", "0", "mxl1_planes", 2), None, "MXL1 plane fields"),
    (("experts", "0", "mxl1_planes", 1, "plane_bytes"), 1, "MXL1 plane inventory"), (("experts", "0", "mxl1_planes", 1, "row"), [], "MXL1 plane inventory"),
    (("experts", "0", "mxl1_planes", 0, "span"), 28, "MXL1 plane inventory"), (("experts", "0", "mxl1_planes", 0, "sha256"), "x", "MXL1 plane fields"),
])
def test_validate_probe_doc_fails_closed(path, value, message):
    doc = probe_doc()
    at = doc
    for k in path[:-1]:
        at = at[k]
    if value is None and path[-1] == "1":
        del at["1"]
    else:
        at[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        check(doc)


def test_validate_probe_doc_refuses_stored_tensors_and_other_shapes():
    with pytest.raises(ValueError, match="stores no tensor"):
        check(probe_doc(), files=["probe.json", "e000-R832.safetensors"])
    with pytest.raises(ValueError, match="another matrix shape"):
        check(probe_doc(), shapes=dict(SHAPES, w1=[2304, 5136]))
    with pytest.raises(ValueError, match="expert 0 fields"):
        check(probe_doc("urtq1") | dict(codec="mxl1", rates=[3.25, 3.75]))  # An MXL1 slice without its planes.
