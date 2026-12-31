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
    def __init__(self, tr, cpu):
        self.plane = cpu.to(device=tr.device, copy=True)

    def run_into(self, x, out):
        assert len(x) > 0
        out.copy_(F.linear(x.float(), torch.full((32, 32), -6.)))


@pytest.mark.parametrize("v2", [False, True])
def test_mixed_plan_binds_reference_slots_and_both_down_boundaries(v2):
    boundaries = []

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

    ext = SimpleNamespace(Mxfp4LatticePlan=Lattice, Urtq1MoePlan=Urtq, Urtq1MoePlanV2=Urtq)
    moe = workers.live(SWEEP, _picks([1, 2.5, 1, 3]), None, "cpu", 10, 4, ext, allow_v11=v2)["moe"]
    assert moe["resident_delta"] == 0
    assert sorted(boundaries) == [(24, False), (24, True), (256, False), (256, True)]


@pytest.mark.parametrize("complete", [False, True])
def test_interleaved_weights_terms_and_fp32_left_fold(complete):
    names = [f"{e}.w{p}" for e in range(4) for p in (1, 3, 2)]
    x = torch.tensor([[0.5], [-1.25]], dtype=torch.bfloat16)
    ids = torch.tensor([[2, 1, 3, 0], [3, 0, 2, 1]])
    weights = torch.tensor([[0.25, 0.125, 0.375, 0.5], [0.25, 0.75, 0.5, 0.125]])
    ordered = torch.tensor([[0.5, 0.125, 0.25, 0.375], [0.75, 0.125, 0.5, 0.25]])

    def run(rows, ix, wr, terms, scratch):
        assert rows.tolist() == [[0.5]]*4 + [[-1.25]]*4 and scratch == 8
        assert ix.flatten().tolist() == [0, 1, 2, 3]*2
        assert torch.equal(wr.flatten(), ordered.flatten())
        terms[::4], terms[2::4] = 2**26, -(2**26)

    def mm(n, rows):
        assert rows.dtype == torch.bfloat16
        return rows.float() * {"w1": 1.234, "w3": -2.14, "w2": 1.675}[n[-2:]]

    plan = SimpleNamespace(workspace_bytes=int, run_into=run)
    total, terms, ran = workers._mixed_terms(x, ids, weights, names, names[3:6]+names[9:], mm, plan, int, 10, complete)
    expected = torch.zeros((2, 4, 1))
    expected[:, 0], expected[:, 2] = 2**26, -(2**26)
    for slot in (1, 3):
        act = F.silu((x.float()*1.234).bfloat16().float()) * (x.float()*-2.14).bfloat16().float()
        down = (act * ordered[:, slot, None]).bfloat16().float()*1.675
        assert not torch.equal(down, down.bfloat16().float())
        expected[:, slot] = down.bfloat16() if complete else down
    # The small second term disappears between the cancelling URTQ1 slots.
    assert ran == names and torch.equal(terms, expected) and torch.equal(total, expected[:, 3])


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
            live["moe"] = workers.live(SWEEP, picks, None, "cpu", 10, 1, SimpleNamespace(Mxfp4LatticePlan=Lattice))["moe"]
        cohort = spec["parity"][str(layer)] = {}
        for family in dag.parity_families(plan, layer):
            req = dict(guard=GUARD, layer=layer, units=refs, family=family, limits=LIMITS, plan_doc=plan,
                       policy=dict(test=dict(kind=family, stages=["parity"])), hosts={family: dict(image_id=A, wheel_sha256=A)})
            doc = dict(memory, env=dict(WSC_HOST="test", WSC_IMAGE_ID=A, WSC_WHEEL_SHA=A), layer=layer,
                       guard=GUARD, schema="dsv41.parity.v6", codec_family=FAMILIES, units={n: dag.digest(u) for n, u in units.items()},
                       cell_list=listed, stored_guard_checked=len(listed), native_fallback=[], rates=rates, live=live,
                       resident_delta_bytes=[0]*(len(dense)+(layer == 0)), mxl1_b2_rates=RATES,
                       accounting_scope="standalone_unpadded_trellis_plus_plane_v1")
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
