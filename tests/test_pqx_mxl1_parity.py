"""Standalone parity on one CPU thread with a 1 GiB tensor budget. No serving-residency claim."""
import struct
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from prismaquant import pqx_dsv41_dag as dag, pqx_dsv41_workers as workers
from tests.dag_fixtures.pqx_dsv41_dag import A, GUARD, LIMITS, put, sample

RATES = [2.5, 3, 3.25, 3.5, 3.75]
FAMILIES = {str(int(r*256)): "MXL1" for r in RATES}
SWEEP = SimpleNamespace(swiglu=lambda g, u, limit: (g, u, F.silu(g.clamp_max(limit)) * u.clamp(-limit, limit)))


def _picks(rates):
    result = {}
    for e, rate in enumerate(rates):
        for p in (1, 3, 2):
            name = f"layers.0.ffn.experts.{e}.w{p}"
            trellis = torch.zeros((2, 2, int(16*rate)), dtype=torch.int16)
            if rate in RATES:
                data = struct.pack("<4s4BIIf", b"MXL1", 127, 1, 127, 127, 32, 32, 6.6 / 0.293886130554747) + bytes(72)
                planes = dict(mxl1_trellis=trellis, mxl1_plane=torch.frombuffer(bytearray(data), dtype=torch.int16))
                result[name] = rate, planes, "e8m0"
            else:
                planes = {"su": torch.ones(32, dtype=torch.float16), "sv": torch.ones(32, dtype=torch.float16), "ext.trellis": trellis}
                result[name] = rate, planes, "fp16"
    return result


class Lattice:
    """The documented contract of ``pqx_ext.Mxfp4MoePlan``, for experts whose weights are all -6. It writes only the slots of its experts."""

    def __init__(self, trellises, planes, g2l, h, i, topk, limit, round_expert_bf16):
        assert (h, i, limit, g2l.dtype) == (32, 32, 10, torch.int64)
        assert len(trellises) == len(planes) == 3*len(g2l[g2l >= 0]) and sorted(g2l[g2l >= 0].tolist()) == list(range(len(planes)//3))
        self.g2l, self.topk, self.round = g2l.clone(), topk, round_expert_bf16
        self.held = [*trellises, *(p.clone() for p in planes), self.g2l, torch.zeros(64*len(planes), dtype=torch.uint8)]

    def resident_tensors(self):
        return self.held

    def workspace_bytes(self, rows):
        return 512*rows

    def run_into(self, x, ids, weights, terms, work):
        assert x.dtype == torch.bfloat16 and terms.shape == (ids.numel(), 32) and ids.shape == weights.shape == (len(x), self.topk)
        assert work.dtype == torch.uint8 and work.numel() >= 512*len(x)
        w = torch.full((32, 32), -6.)
        for row, slot in (self.g2l[ids] >= 0).nonzero().tolist():
            g = u = F.linear(x[row].float(), w).bfloat16().float()
            y = F.linear((F.silu(g.clamp_max(10)) * u.clamp(-10, 10) * weights[row, slot]).bfloat16().float(), w)
            terms[row*self.topk + slot] = y.bfloat16().float() if self.round else y


@pytest.mark.parametrize("v2", [False, True])
def test_mixed_plan_binds_reference_slots_and_both_down_boundaries(v2):
    boundaries, lattices = [], []

    class Mixed(Lattice):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            assert self.g2l.tolist() == [-1, 0, -1, 1] and self.topk == 4
            lattices.append(self.round)

    class Urtq:
        def __init__(self, ts, su, sv, *args, reference, round_expert_bf16, **kw):
            g2l, h, i, topk, activation, limit = args[-6:]
            assert (reference, h, i, topk, activation, limit) == (True, 32, 32, 1, "silu", 10)
            assert g2l.tolist() == [0, -1, 1, -1]
            assert kw == ({"k4": [4]*6} if v2 else {})
            self.round = round_expert_bf16
            self.held = ts + su + sv + [g2l, torch.zeros(296, dtype=torch.uint8)]

        def resident_tensors(self):
            return self.held

        def workspace_bytes(self, rows):
            return rows

        def run_into(self, x, ids, weights, out, scratch):
            assert len(x) in (24, 256) and ids.shape == weights.shape == (len(x), 1)
            assert ids.dtype == torch.int32 and out.dtype == torch.float32
            assert ids.reshape(-1, 4).tolist() == [[0, 1, 2, 3]] * (len(x)//4)
            assert torch.all(weights > 0)
            boundaries.append((len(x), self.round))
            out.zero_()

    def live(lattice):
        ext = SimpleNamespace(Mxfp4MoePlan=lattice, Urtq1MoePlan=Urtq, Urtq1MoePlanV2=Urtq)
        return workers.live(SWEEP, _picks([1, 2.5, 1, 3]), None, "cpu", 10, 4, ext, allow_v11=v2)["moe"]

    moe = live(Mixed)
    assert moe["resident_delta"] == 0 and lattices == [True, False]
    assert sorted(boundaries) == [(24, False), (24, True), (256, False), (256, True)]
    assert moe["completed"] == [[m, b, r, p] for m in (6, 64) for b in ("complete_bf16", "partial_fp32") for r in (1, 2.5, 3) for p in ("w1", "w2", "w3")]
    for piece, size in ((-1, 2*192), (-2, 8*4), (-3, 92)):  # The table, the map and one plane.
        class Short(Lattice):
            def resident_tensors(self):
                return [t for t in self.held if t is not self.held[piece]]
        assert live(Short)["resident_delta"] == -size

    class Skips(Lattice):
        def run_into(self, x, ids, weights, terms, work):
            super().run_into(x, ids.where(ids != 3, 0), weights, terms, work)
    with pytest.raises(ValueError, match="no finite term"):
        live(Skips)


def test_interleaved_weights_terms_and_fp32_left_fold():
    x = torch.tensor([[0.5], [-1.25]], dtype=torch.bfloat16)
    ids = torch.tensor([[2, 1, 3, 0], [3, 0, 2, 1]])
    weights = torch.tensor([[0.25, 0.125, 0.375, 0.5], [0.25, 0.75, 0.5, 0.125]])
    ordered = torch.tensor([[0.5, 0.125, 0.25, 0.375], [0.75, 0.125, 0.5, 0.25]])

    def urtq(rows, ix, wr, terms, scratch):
        assert rows.tolist() == [[0.5]]*4 + [[-1.25]]*4 and scratch == 8
        assert ix.dtype == torch.int32 and ix.flatten().tolist() == [0, 1, 2, 3]*2
        assert torch.equal(wr.flatten(), ordered.flatten())
        terms.zero_()
        terms[::4], terms[2::4] = 2**26, -(2**26)

    def lattice(rows, ix, wr, terms, scratch):
        assert torch.equal(rows, x) and scratch == 2
        assert ix.tolist() == [[0, 1, 2, 3]]*2 and torch.equal(wr, ordered)
        assert terms[::2].flatten().tolist() == [2**26, -(2**26)]*2
        terms[1::4], terms[3::4] = torch.tensor([[1.5], [2.5]]), torch.tensor([[0.375], [-0.75]])

    both = [SimpleNamespace(workspace_bytes=int, run_into=run) for run in (urtq, lattice)]
    total = workers._mixed_terms(x, ids, weights, *both, torch.tensor([False, True, False, True]), int)
    # The small second term disappears between the cancelling URTQ1 slots.
    assert total.dtype == torch.float32 and total.tolist() == [[0.375], [-0.75]]


def _depth(root):
    plan = dag.make_plan(dict(layers=1), dict(experts=5, experts_per_unit=2, o_groups=1, depth_layers=[0],
                         menus=dict(attn=[3], shared=[3], head=[5], routed=RATES), codec_family=FAMILIES))
    budget = dag.booking(True, 8 << 30, 4 << 30)
    memory = dict(sample(budget["booked_gib"]), budget=budget)
    spec = dict(depth_layers=[0], plan=put(root / "plan", plan), capture=dict(sha256=A), code_sha256=A,
                parity={}, producers={}, limits=LIMITS)
    for layer in (0, -1):
        refs = {}
        for unit in plan["units"]:
            if unit["layer"] == layer:
                record = dict(memory, unit=unit, code_sha256=A, capture=spec["capture"], peak_bytes=5 << 30, wall_s=1,
                              cells=sorted([leaf, r, True] for leaf, r in dag.cells(unit, plan)))
                refs[unit["id"]] = put(root / unit["id"], record)
        units = dag._units(refs)
        listed = sorted(c for u in units.values() for c in u["cells"])
        rates, lost = dag.picked(listed, families=FAMILIES)
        assert not lost
        dense = {n: dict(rate=r, resident_delta=0, rel_m1=0, rel_m32=0) for n, r in rates.items() if ".experts." not in n}
        live = dict(linear=dense, moe=None)
        if layer == 0:
            picks = _picks([rates[f"layers.0.ffn.experts.{e}.w1"] for e in range(5)])
            live["moe"] = workers.live(SWEEP, picks, None, "cpu", 10, 1, SimpleNamespace(Mxfp4MoePlan=Lattice))["moe"]
        cohort = spec["parity"][str(layer)] = {}
        for family in dag.parity_families(plan, layer):
            req = dict(guard=GUARD, layer=layer, units=refs, family=family, limits=LIMITS, plan_doc=plan,
                       policy=dict(test=dict(kind=family, stages=["parity"])), hosts={family: dict(image_id=A, wheel_sha256=A)})
            doc = dict(memory, env=dict(WSC_HOST="test", WSC_IMAGE_ID=A, WSC_WHEEL_SHA=A), layer=layer,
                       guard=GUARD, schema="dsv41.parity.v6", codec_family=FAMILIES, units={n: dag.digest(u) for n, u in units.items()},
                       cell_list=listed, stored_guard_checked=len(listed), native_fallback=[], rates=rates, live=live,
                       resident_delta_bytes=[0]*(len(dense)+(layer == 0)), mxl1_b2_rates=RATES,
                       accounting_scope="standalone_moe_plan_unpadded_trellis_plane_table_v2")
            cohort[family] = dict(spec=req, parity=put(root / f"{layer}-{family}", doc))
    return spec


def test_depth_rechecks_completed_projections_at_both_shapes_and_boundaries(tmp_path, monkeypatch):
    spec = _depth(tmp_path)
    proof = dag.check_depth(spec)
    assert proof["verdict"] == "PASS" and proof["mxl1_b2"]["rates"] == RATES
    item = spec["parity"]["0"]["spark"]
    original = item["parity"]

    def reject(doc, reason):
        with pytest.raises(ValueError, match=reason):
            dag.check_live("skew", doc, doc["cell_list"], LIMITS, families=FAMILIES)
        item["parity"] = put(tmp_path / "changed", doc)
        with pytest.raises(ValueError, match=reason):
            dag.check_depth(spec)

    doc = dag.load_dsv41_json(**original)[0]
    assert len(doc["live"]["moe"]["completed"]) == 60
    reject(dict(doc, accounting_scope="serving"), "accounting scope")
    reject(dict(doc, mxl1_b2_rates=RATES[:-1]), "bit parity")
    doc["live"]["moe"]["completed"].remove([64, "partial_fp32", 3.25, "w2"])
    reject(doc, "incomplete MoE calls")
    monkeypatch.setattr(workers, "_pilot_routes", lambda rates, m, topk, dev: [torch.zeros((m, topk), dtype=torch.long)])
    skew = _depth(tmp_path / "skew")["parity"]["0"]["spark"]
    doc = dag.load_dsv41_json(**skew["parity"])[0]
    assert len(doc["live"]["moe"]["rates"]) == 1
    reject(doc, "each expert")
    doc["live"]["moe"]["rates"] = RATES
    reject(doc, "incomplete MoE calls")


def test_multibatch_pilots_cover_every_rate():
    batches = list(workers._pilot_routes([1, 1, 1.5, 2, *RATES], 6, 1, "cpu"))
    assert len(batches) == 2 and set(torch.cat(batches).flatten().tolist()) == set(range(9))
