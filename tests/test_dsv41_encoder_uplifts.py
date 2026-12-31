"""CPU coverage for the DSV4.1 routed encoder. One process, one native thread, under 1 GiB."""
from contextlib import nullcontext
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn.functional import silu

from prismaquant import pqx_dsv41_dag as D, pqx_dsv41_workers as W, urtq_encode_fast as Q, urtq_spec as U
from prismaquant.pqx_b2_pool import _check_b2_row, read_pool
from prismaquant.pqx_dsv41_contract import ROUTED_ENCODER, factor_dsv41_gram, routed_schedule
from tests import pqx_dsv41_fixtures as F
from tests.dag_fixtures.pqx_dsv41_dag import GUARD, fake_encode, make_world, put, sample, shape_of, unit_files


@pytest.mark.parametrize("n", [31, 32, 33, 5119, 5120, 5121])
def test_pooled_input_has_no_width_cliff(n):
    # Equal-trace correlation matrices at different scales. Only the observed one couples the two blocks.
    eye = torch.eye(32)
    obs = eye.clone()
    obs[0, 16] = obs[16, 0] = 0.5
    f = factor_dsv41_gram(Q, 3 * obs, n, 19 * eye, "w1")
    assert (f.beta, f.sigma_reg) == routed_schedule(n, 5120, "w3") == (1.0, 0.3)
    cross = 0.5 * n / (n + 32)
    expected = 1.3 * eye
    expected[0, 16] = expected[16, 0] = cross
    torch.testing.assert_close(f.h, expected)
    # At full feedback the second pivot is the Schur complement, in source order.
    pivots = torch.full((32, 1), 1.3)
    pivots[16] -= cross**2 / 1.3
    torch.testing.assert_close(f.omega, pivots)


@pytest.mark.parametrize("n", [1, 2303, 2304, 2305, 15000])
def test_down_uses_its_own_basis_at_every_positive_count(n):
    f = factor_dsv41_gram(Q, torch.eye(16), n, None, "w2")
    assert f.beta == 0.5 and f.sigma_reg == pytest.approx(0.025 + 16 / (16 + n))
    assert routed_schedule(n, 2304, "w2") == pytest.approx((0.5, 0.025 + 2304 / (2304 + n)))
    torch.testing.assert_close(f.h, (1 + f.sigma_reg) * torch.eye(16))


def test_no_identity_fallback_or_implicit_prior():
    eye, zero = torch.eye(16), torch.zeros(16, 16)
    for role, sigma in (("w1", 0.3), ("w3", 0.3), ("w2", 1.025)):
        f = factor_dsv41_gram(Q, zero, 0, eye * 4, role)
        torch.testing.assert_close(f.h, (1 + sigma) * 4 * eye)
    for args in ((zero, 0, None, "w2"), (eye, 0, eye, "w1"), (eye, True, eye, "w3"),
                 (eye, 1, eye, "w2"), (eye, 5120, None, "w1"), (eye, 5120, zero, "w3"),
                 (zero, 1, None, "w2"), (eye, 3, eye, "gate")):
        with pytest.raises(ValueError, match="routed Gram"):
            factor_dsv41_gram(Q, *args)


def test_pool_is_in_capture_order_and_independent_of_expert_visits():
    assert W.pooled_rows(5).tolist() == list(range(5))
    assert W.pooled_rows(128 * 2048).tolist() == list(range(8, 128 * 2048, 16))
    assert W.pooled_rows(256 * 2048).tolist() == list(range(16, 256 * 2048, 32))
    with pytest.raises(ValueError, match="empty"):
        W.pooled_rows(0)


def _swiglu(g, u, limit):
    c = torch.where(g >= limit, limit, g)
    d = torch.where(u.abs() >= limit, limit * u.sign().detach(), u)
    return c, d, silu(c) * d


def _vjp(g, u, c, d, ds, limit):
    # Independent implementation of the pinned sweep interface, only for this tiny CPU bank.
    g, u = g.detach().requires_grad_(), u.detach().requires_grad_()
    return torch.autograd.grad(_swiglu(g, u, limit)[2], (g, u), ds.expand_as(g))


def _bank(contract=ROUTED_ENCODER, *, path=None):
    sweep = SimpleNamespace(TILE=2, swiglu=_swiglu, swiglu_vjp=_vjp,
                            gram64=lambda h, x: h.add_(x.T @ x),
                            route_index=lambda ids, total: (torch.tensor([0, 1, 3, 2]), torch.zeros(4, dtype=torch.long), [0, 3, 4, 4]))
    bank = dict(x=torch.eye(16)[:4], ids=torch.tensor([[0], [0], [1], [0]]), w=torch.tensor([[0.25], [0.5], [1.], [0.125]]),
                prior_off=torch.arange(4), prior_rows=torch.tensor([2, 0, 1]), prior_w=torch.ones(3), prior_rank=torch.zeros(3))
    common = SimpleNamespace(Q=Q, mirror=lambda h: h, _NAMES=F.WIRE)
    if path:
        raw = {k: F.raw(t) for k, t in sorted(bank.items())}
        F.write_shard(path, raw)
        return W.StreamBank(common, sweep, [(path, F.tensors_sha256(raw))], 10, 3, "cpu", [0, 2], contract=contract)
    return W.ExpertBank(common, sweep, [bank], 10, 3, "cpu", contract=contract)


@pytest.mark.parametrize("stream", [False, True])
def test_both_output_prices_cover_every_routed_row_and_clamp_endpoint(tmp_path, monkeypatch, stream):
    def buffered(path, spans):
        data = bytearray(path.read_bytes())
        for start, end in spans:
            yield data, start, end - start

    monkeypatch.setattr(W, "direct", buffered)
    g = [10, 11, -11, -10, 0, 2, 3, 4] * 2
    u = [2, -2, 3, -4, -10, 10, 11, -11] * 2
    w1, w3 = (torch.tensor(values).float()[:, None].repeat(1, 16) for values in (g, u))
    w2 = torch.eye(16)
    w2[0, 1] = 3
    bank = _bank(path=tmp_path / "bank.safetensors" if stream else None)
    grams, prices = bank.stats(0, w1, w3, w2)
    h13, n, prior = grams["w1"]
    assert n == 3 and grams["w2"][2] is None
    assert h13.diagonal().tolist() == [0.25**2, 0.5**2, 0, 0.125**2] + [0] * 12
    torch.testing.assert_close(prior, torch.diag(torch.tensor([1.] * 4 + [0.] * 12)))
    for j, (gate, up) in enumerate(zip(g, u)):
        c, d = min(gate, 10), min(10, max(up, -10))
        q = 1 / (1 + math.exp(-c))
        scale = (0.25**2 + 0.5**2 + 0.125**2) / 3 * (10 if j == 1 else 1)
        dg = d * q * (1 + c * (1 - q)) if gate < 10 else 0
        du = c * q if abs(up) < 10 else 0
        assert prices["w1"][j].item() == pytest.approx(scale * dg**2, rel=2e-6)
        assert prices["w3"][j].item() == pytest.approx(scale * du**2, rel=2e-6)
    cold, none = bank.stats(2, w1, w3, w2)
    assert not none and cold["w2"][1] == 0 and cold["w2"][2].trace() > 0
    torch.testing.assert_close(cold["w1"][2], prior)
    legacy, none = _bank(None).stats(0, w1, w3, w2)
    assert not none and legacy["w2"][2] is not None and legacy["w1"][2].trace() == 1


def test_uniform_price_for_zero_gate_cotangent_with_positive_visits():
    ones = torch.ones(16, 16)
    grams, raw = _bank().stats(0, 10 * ones, ones, torch.eye(16))
    assert grams["w1"][1] == 3 and not raw["w1"].any() and raw["w3"].min() > 0
    for n in (3, 7000):
        p, floors = Q.output_price(Q.shrink_routed_price(raw["w1"], n), 16, "cpu")
        assert floors == 0 and torch.equal(p, torch.ones(1, 16))


def test_positive_part_price_shrinkage_is_continuous_and_scale_free():
    raw = torch.tensor([0., 2., 4.])
    for n in (1, 213, 255, 256):
        assert torch.equal(Q.shrink_routed_price(raw, n), torch.ones(3))
    for n, spread in ((257, 1 / 257), (512, .5), (1024, .75)):
        for scale in (1., 1e-10, 1e10):
            torch.testing.assert_close(Q.shrink_routed_price(raw * scale, n), torch.tensor([1 - spread, 1., 1 + spread]))
    for bad in (-1., math.inf, math.nan):
        with pytest.raises(ValueError, match="routed output price"):
            Q.shrink_routed_price(torch.tensor([0., bad]), 213)


CAPTURE = dict(layers=1)
ENCODE = dict(allow_v11=True, experts=1, experts_per_unit=1, o_groups=1, depth_layers=[0],
              menus=dict(head=[4], shared=[3], attn=[2]))


def test_full_v11_routed_menu_and_immutable_delta_rates():
    plan = D.make_plan(CAPTURE, ENCODE)
    D._check_pool_plan(plan, CAPTURE)
    assert plan["numeric_contract"] == "urtq1-2"
    assert plan["menus"]["routed"] == [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5]
    for rate, name, words in ((1.25, "URTQ1_KA1_M1111", 20), (1.75, "URTQ1_KA1_M7777", 28)):
        assert U.parse_urtq_format_name(name, allow_v11=True) == rate
        assert U.urtq_linear_bytes(5120, 2304, rate, allow_v11=True).trellis_shape == (320, 144, words)
        with pytest.raises(ValueError):
            U.urtq_linear_bytes(5120, 2304, rate)
    small = dict(ENCODE, menus=dict(ENCODE["menus"], routed=[1, 1.5, 2]))
    assert D.make_plan(CAPTURE, small)["menus"] == small["menus"]
    base = D.make_plan(CAPTURE, dict(small, allow_v11=False))
    delta = D.make_plan(CAPTURE, dict(ENCODE, menus=dict(routed=[1.25, 1.75])), base_plan=base,
                        base_plan_sha256="a" * 64, base_pool_manifest_sha256="b" * 64)
    assert "numeric_contract" not in base and "numeric_contract" not in delta
    assert delta["menus"]["routed"] == [1, 1.25, 1.5, 1.75, 2]
    assert D.delta_units(delta)[0]["rates"] == [1.25, 1.75]
    with pytest.raises(ValueError, match="encoder contract"):
        D._check_pool_plan(dict(delta, numeric_contract=ROUTED_ENCODER), CAPTURE)
    with pytest.raises(ValueError, match="unknown encode menu"):
        D.make_plan(CAPTURE, dict(ENCODE, menus=dict(ENCODE["menus"], route=[1, 2])))


def test_rate_count_bounds_duration_and_wire_budget_including_partial_units():
    plan = D.make_plan(CAPTURE, dict(ENCODE, experts=19, experts_per_unit=32))
    units = [u for u in plan["units"] if u["kind"] == "experts"]
    assert [u["experts"] for u in units] == [[0, 8], [8, 16], [16, 19]]
    for u in units:
        seconds, booked = D.encode_resources(u, plan)
        count = u["experts"][1] - u["experts"][0]
        for measured in (593, 564, 468):
            assert 30 + measured * count * 12 / (16 * 10) <= seconds < D.SOFT_S
        assert booked > 3_733_000_704 // 32 * count
    big = dict(units[0], experts=[0, 32])
    assert D.encode_resources(big, plan)[1] > 3_733_000_704
    # Delta units pay only for their own menu. Each expert has three equal wire sizes per rate.
    small = dict(big, rates=[1.25, 1.75])
    seconds, booked = D.encode_resources(small, plan)
    assert seconds < D.SOFT_S and 32 * (5_574_156 + 7_785_996) < booked < 500_000_000
    assert D.encode_resources(dict(kind="experts", expert_ids=[1, 3, 7], rates=plan["menus"]["routed"]), plan) == D.encode_resources(units[-1], plan)


@pytest.mark.parametrize("rate,words", [(1.25, 20), (1.75, 28)])
def test_existing_decoder_recovers_the_priced_operator(rate, words):
    rng = torch.Generator().manual_seed(6654)
    w = torch.randn(16, 32, generator=rng)
    prices = torch.arange(1, 17).float()
    prices[0] = 0
    factor = factor_dsv41_gram(Q, torch.eye(32), 5120, 7 * torch.eye(32), "w1")
    ctx = Q.DeviceEncoderContext("cpu", _ConstantRing(), allow_v11=True)
    result = Q.encode_urtq_linear(ctx, w, factor, rate, p_out=prices, allow_v11=True)
    t = result.tensors
    assert set(t) == {"ext.trellis", "urtq1", "su", "sv"} and t["urtq1"].item() == 0x31515455
    assert t["ext.trellis"].shape == (2, 1, words) and result.floored_rows == 1
    decoded = U.render_urtq1(t["ext.trellis"], t["su"], t["sv"], rate)
    prices[0] = 0.09  # 1% of the positive median.
    expected = 1.3 * ((w.double() - decoded.double()).square().sum(1) * (0.9 * prices + 0.1 * prices.mean())).sum()
    assert result.proxy_error == pytest.approx(expected.item(), rel=1e-5)


def test_routed_markers_bind_prices_to_the_expert_and_plan(tmp_path):
    plan = D.make_plan(CAPTURE, dict(ENCODE, menus=dict(ENCODE["menus"], routed=[1, 1.25])))
    unit = plan["units"][-1]
    bind = dict(unit=unit["id"])
    unit_files(tmp_path, unit, plan, {}, bind)
    stem = "layers.0.ffn.experts.0."
    inputs = W.Inputs.__new__(W.Inputs)
    inputs.lattice = False
    inputs.contract, inputs.dev, inputs.experts = ROUTED_ENCODER, "cpu", _bank()
    inputs.common = inputs.experts.common
    weights = {"w1": torch.ones(32, 16), "w3": torch.full((32, 16), 2.), "w2": torch.ones(16, 32)}
    inputs.reader = SimpleNamespace(fp32=lambda spec, device: weights[spec[0]])
    group = {stem + r: (r, 0, w.shape, stem + ("w2" if r == "w2" else "w1")) for r, w in weights.items()}
    batch = inputs.batch(group)
    raw = inputs.experts.stats(0, weights["w1"], weights["w3"], weights["w2"])[1]
    factors = {k: inputs.factor(k, v) for k, v in batch["gram"].items()}
    for i in range(2):
        path = tmp_path / f"part{i}.json"
        marker = D.read(path)
        for row in marker["rows"]:
            leaf = row["leaf"]
            p, label = batch["price"][leaf]
            factor = factors[group[leaf][3]]
            row.update(batch["provenance"][leaf], samples=3, price=label, unit_price=p is None,
                       beta=factor.beta, sigma_reg=factor.sigma_reg, floored_rows=0, near_miss_prior=False)
            if not leaf.endswith("w2"):
                assert torch.equal(p, torch.ones(32))
                assert row["price_sha256"] == hashlib.sha256(raw[leaf.split(".")[-1]].numpy().astype("<f4").tobytes()).hexdigest()
        put(path, marker)
    got = D.check_unit_files(tmp_path, unit, plan, GUARD, {}, bind)
    assert got["unit_price_leaves"] == [stem + "w2"]
    marker = D.read(tmp_path / "part0.json")
    head = D.dsv41_header(tmp_path / "part0.safetensors")
    rows = marker["rows"]
    assert rows[0]["unit_price"] is False and rows[0]["price"] == "swiglu_vjp_w2_norm2"
    with pytest.raises(ValueError, match="price policy"):
        D.check_rows("legacy", rows, head, GUARD, allow_v11=True)
    for bad in (dict(unit_price=True), dict(unit_price=0), dict(price="unit (routed policy)"), dict(price_sha256=None),
                dict(numeric_contract="urtq1-1"), dict(samples=0), dict(samples=True), dict(near_miss_prior=True),
                dict(beta=True), dict(beta=0.5), dict(sigma_reg=0.025), dict(floored_rows=32)):
        with pytest.raises(ValueError, match="price policy"):
            D.check_rows("bad", [rows[0] | bad, *rows[1:]], head, GUARD, allow_v11=True, numeric_contract=ROUTED_ENCODER)
    rows[0]["price_sha256"] = "f" * 64
    put(tmp_path / "part0.json", marker)
    with pytest.raises(ValueError, match="inconsistent encoder inputs"):
        D.check_unit_files(tmp_path, unit, plan, GUARD, {}, bind)


def test_b2_accepts_legacy_units_and_only_provenanced_gate_and_up_prices(tmp_path):
    plan = D.make_plan(CAPTURE, dict(ENCODE, menus=dict(ENCODE["menus"], routed=[1])))
    unit = plan["units"][-1]
    unit_files(tmp_path, unit, {k: v for k, v in plan.items() if k != "numeric_contract"}, {}, dict(unit=unit["id"]))
    for i in range(2):
        head = D.dsv41_header(tmp_path / f"part{i}.safetensors")
        for row in D.read(tmp_path / f"part{i}.json")["rows"]:
            leaf = row["leaf"]
            row.pop("price")  # Older B2 records have just the boolean.
            names = _check_b2_row(row, head, GUARD, "legacy")
            assert set(names) == {name for name in head if name.startswith(leaf + "|")}
            down = leaf.endswith(".w2")
            new = dict(row, numeric_contract="urtq1-2", samples=32, beta=0.5 if down else 1.0,
                       sigma_reg=1.025 - 0.5 if down else 0.3, near_miss_prior=False, floored_rows=0,
                       price="unit (routed policy)", unit_price=True)
            priced = dict(new, price="swiglu_vjp_w2_norm2", unit_price=False, price_sha256="b" * 64)
            good, wrong = (new, priced) if down else (priced, new)
            assert _check_b2_row(good, head, GUARD, "fresh", numeric_contract=ROUTED_ENCODER) == names
            cold = dict(new, samples=0, near_miss_prior=down, sigma_reg=1.025 if down else 0.3)
            assert _check_b2_row(cold, head, GUARD, "fresh", numeric_contract=ROUTED_ENCODER) == names
            with pytest.raises(ValueError, match="routed experts"):
                _check_b2_row(priced, head, GUARD, "legacy", allow_v11=True)
            for bad in (wrong, dict(row, unit_price=False), dict(priced, samples=0),
                        dict(priced, numeric_contract=None), dict(priced, price_sha256=""),
                        dict(priced, price=None), dict(priced, floored_rows=-1), dict(good, samples=True)):
                with pytest.raises(ValueError, match="routed experts"):
                    _check_b2_row(bad, head, GUARD, "bad", numeric_contract=ROUTED_ENCODER, allow_v11=True)


class _ConstantRing:
    """One constant bit per tile gives a valid circular stream for all tested rates."""

    def urtq_codeword_table(self, device):
        return torch.from_numpy(U.codeword_table().copy())

    def urtq_trellis_search_workspace_bytes(self, tiles, k2):
        return 1

    def urtq_trellis_search_workspace_bytes_k4(self, tiles, *, k4):
        return 1

    def urtq_trellis_search(self, x, gain, k2, codes, values, work, *, status):
        codes.copy_(-(x[:, :1] > 0).to(torch.int16))
        values.copy_(U.codeword_values(codes))

    def urtq_trellis_search_k4(self, x, gain, codes, values, work, *, k4, status):
        self.urtq_trellis_search(x, gain, None, codes, values, work, status=status)

    def urtq_pack(self, codes, k2, out, *, status):
        out.copy_(codes[:, :1])

    def urtq_pack_k4(self, codes, out, *, k4, status):
        out.copy_(codes[:, :1])


class _Store:
    def __init__(self, root, **kwargs):
        self.root, self.files = root, {}

    def put(self, name, tensors):
        raw = {k: F.raw(v) for k, v in tensors.items()}
        self.files[name] = dict(bytes=F.write_shard(self.root / name, raw), tensors_sha256=F.tensors_sha256(raw))

    def mark(self, name, record, files):
        put(self.root / name, dict(record, files={k: self.files[k] for k in files}))

    def read_back(self):
        for name, meta in self.files.items():
            D.dsv41_header(self.root / name, meta["tensors_sha256"])
        return len(self.files)

    def close(self):
        pass

    def stats(self):
        return dict(wait_s=0.)


class _Phases:
    def __init__(self, device):
        self.s = {}

    def __call__(self, phase):
        return nullcontext()


def _leaves(t, layer, ids=(0,)):
    stem = f"layers.{layer}.ffn.experts."
    return {f"{stem}{i}.{r}": (r, i, tuple(shape_of(r)), f"{stem}{i}.{'w1' if r == 'w3' else r}")
            for i in ids for r in ("w1", "w3", "w2")}


@pytest.fixture
def routed_cpu(tmp_path, monkeypatch):
    world = make_world(tmp_path)
    plan = D.make_plan(world.gen["plan"], dict(ENCODE, menus=dict(ENCODE["menus"], routed=[1, 1.5, 2])))
    env = dict(WSC_HOST="sparky", WSC_JOB="cpu", WSC_IMAGE_ID="image", WSC_WHEEL_SHA="wheel")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    spec = dict(op="encode", plan_doc=plan, allow_v11=True, guard=GUARD, digests=world.pins["source"],
                generation_id=world.gen["generation_id"], capture=dict(root=str(world.root), sha256=world.sha, kept={}),
                host=dict(name="sparky", batch=1, max_tiles=64), policy=world.pins["fleet"],
                host_pins=dict(spark=dict(image_id="image", wheel_sha256="wheel")), budget=D.booking(True, 16 << 30, 20 << 30),
                harness=world.pins["harness"], numerics_sha256=world.pins["numerics_sha256"])
    spec["code_sha256"] = D.encode_code_sha256(spec["numerics_sha256"], spec["harness"], allow_v11=True)
    common = SimpleNamespace(Q=Q, leaves=_leaves, tagged=lambda i, name: name + ".safetensors", Store=_Store, Phases=_Phases,
                             C=SimpleNamespace(strict_ieee_fp32_matmul=nullcontext, live_memory=lambda: (0, 4 << 30, 1 << 30, 0)))
    reader = SimpleNamespace(fp32=lambda entry, dev: torch.full(entry[2], -0.5))

    def marker(self, path, name, done):
        leaves = {k: dict(visits=0, positive=0, contributing=0) for k in _leaves({}, self.layer)}
        return dict(draw=dict(rows=done["rows"]), hits=[0], leaves=leaves, seed=17, probes=1, active_targets=5)

    monkeypatch.setattr(W.Inputs, "marker", marker)
    monkeypatch.setattr(W.Inputs, "verified", lambda *args: {})
    monkeypatch.setattr(W.Inputs, "bank", lambda self, host: _bank(self.contract))
    return spec, env, common, reader


def test_inputs_use_the_resolved_v6_plan_without_embedded_plan_doc(routed_cpu, tmp_path):
    spec, _, common, reader = routed_cpu
    unit = dict(id="box", layer=0, kind="experts", expert_ids=[0], rates=[1])
    plan = dict(spec.pop("plan_doc"), schema="dsv41.dag.v6", units=[unit])
    spec.update(unit=unit, plan=put(tmp_path / "v6.json", plan))
    inputs = W.Inputs(spec, D.encode_plan(spec), common, None, dict(n_routed_experts=1), reader, spec["digests"], False, "cpu", None)
    inputs.experts = inputs.bank(spec["host"])
    batch = inputs.batch(_leaves({}, 0))
    assert batch["gram"]["layers.0.ffn.experts.0.w1"][1] == 3
    assert batch["provenance"]["layers.0.ffn.experts.0.w3"]["numeric_contract"] == "urtq1-2"
    with pytest.raises(ValueError, match="another encode plan"):
        D.encode_plan(dict(spec, unit=dict(unit, expert_ids=[1])))


def test_encode_accept_seal_and_read_priced_pool_without_quarter_token(tmp_path, routed_cpu, monkeypatch):
    spec, env, common, reader = routed_cpu
    plan = spec["plan_doc"]
    ctx = Q.DeviceEncoderContext("cpu", _ConstantRing(), allow_v11=True)
    monkeypatch.setattr(Q, "DeviceEncoderContext", lambda *a, **k: ctx)
    monkeypatch.setattr(W, "_attach", lambda s: (common, None))
    monkeypatch.setattr(W, "_open_source", lambda *a: (dict(n_routed_experts=1), reader, spec["digests"], False))
    monkeypatch.setattr(W, "memory_sample", lambda budget, *a: sample(budget["booked_gib"]))
    monkeypatch.setattr(W, "reader_seconds", lambda t: 0.)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    telemetry = SimpleNamespace(span=lambda *a, **k: nullcontext({}))
    refs, shapes = {}, {}
    for unit in plan["units"]:
        path = tmp_path / "units" / unit["id"]
        path.mkdir(parents=True)
        job = dict(spec, unit=unit)
        if unit["kind"] == "experts":
            W.encode(job, path, telemetry, device="cpu")
        else:
            fake_encode(job, path, env)
        refs[unit["id"]] = D.accept_dsv41("dsv41_encode", job, path)["unit"]
        shapes.update({leaf: shape_of(leaf) for leaf in D.leaves_of(unit, plan)})
    seal = dict(spec, op="seal", units=refs, plan=put(tmp_path / "plan.json", plan), depth=dict(sha256="d" * 64))
    D.seal_pool(seal, tmp_path)
    pin = D.accept_dsv41("dsv41_encode", seal, tmp_path)["pool"]
    root = tmp_path / "pool"
    manifest, _ = D.load_dsv41_json(**pin)
    assert manifest["numeric_contract"] == "urtq1-2"
    rows, _, _ = D.Pool(root, pin["sha256"], plan, GUARD, spec["digests"]).layer(0)
    assert rows["layers.0.ffn.experts.0.w3"]["URTQ1_KA1_M0000"]["price"] == "swiglu_vjp_w2_norm2"
    serving = dict(source_keys={leaf: leaf + ".weight" for leaf in shapes}, expert_units={},
                   units={leaf: dict(out_features=n, in_features=k) for leaf, (n, k) in shapes.items()})

    def read(m):
        pin = put(root / "POOL_MANIFEST.json", m)
        evidence = dict(spec["digests"], guard=GUARD, bound=m["bound"], pool_manifest_sha256=pin["sha256"])
        return read_pool(root, serving, evidence, workers=1)

    cells = read(manifest)
    leaf = "layers.0.ffn.experts.0.w1"
    assert {fmt for name, fmt in cells if name == leaf} == {"URTQ1_KA1_M0000", "URTQ1_KA1_MAAAA", "URTQ1_KA2_M0000"}
    assert all(row["admitted"] for (name, _), (row, _, _) in cells.items() if name == leaf)
    for bad in (dict(manifest, numeric_contract="urtq1-1"), {k: v for k, v in manifest.items() if k != "numeric_contract"}):
        with pytest.raises(ValueError, match="encoder contract|routed experts"):
            read(bad)
        with pytest.raises(ValueError, match="encoder contract"):
            D.accept_dsv41("dsv41_encode", seal, tmp_path)
    # Re-pin a single altered price on an otherwise well-formed, approved chain of files.
    file = Path(cells[leaf, "URTQ1_KA1_M0000"][1])
    marker = (root / file).with_suffix(".json")
    record = marker.parent / "COMPLETE.json"
    m, r = D.read(marker), D.read(record)
    next(row for row in m["rows"] if row["leaf"] == leaf)["price_sha256"] = "a" * 64
    r["markers"][marker.name] = put(marker, m)["sha256"]
    manifest["units"][file.parts[0]] = put(record, r)["sha256"]
    with pytest.raises(ValueError, match="inconsistent encoder inputs"):
        read(manifest)
