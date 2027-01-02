"""The probe-first DSV4.1 campaign (#6661): prices, allocation, prior seed, expert-major work and the release solve. Three cores and 4 GiB."""
from copy import deepcopy
from decimal import Decimal, localcontext
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from prismaquant import pact_campaign_reconcile as controller, pact_selective_manifest as manifests, pqx_dsv41_dag as D, pqx_dsv41_probe_select as S
from prismaquant import pqx_dsv41_sparse as sparse, pqx_export, pqx_runtime, pqx_tiered_solve
from prismaquant.layer_config import LAYER_CONFIG_META_KEY, PACT_V2_ASSIGNMENT_SCHEMA
from prismaquant.pqx_b2_pool import pool_leaves
from prismaquant.pqx_dsv41_contract import ROUTED_ENCODER, RoutedInputs
from prismaquant.urtq_names import MXL1_TOKEN
from prismaquant.urtq_spec import URTQ1_QUARTER_RATES_TOKEN
from tests import pqx_dsv41_fixtures as F
from tests.dag_fixtures import pqx_dsv41_dag as lab
from tests.dag_fixtures.pqx_dsv41_dag import FIT, SPARKS, bounds, campaign, make_broker, make_world, pin, put, seal_earlier_pool, split_parity, write_capture

RATES, LAYERS, EXPERTS = [0.5, 1, 1.5, 2.5, 3.5], 2, 4
FAMILY = {"128": "URTQ1", "256": "URTQ1", "384": "URTQ1", "640": "MXL1", "896": "MXL1"}
MENUS = dict(attn=[3, 3.5, 4], shared=[3, 3.5, 4], head=[6], routed=RATES)
WAVE_B, PACKER = "e" * 64, dict(max_unit_seconds=420, setup_seconds=30, seconds_per_expert=1.2, seconds_per_expert_rung=dict(URTQ1=3.5, MXL1=3.0), max_experts_per_unit=3)
PROBE = dict(urtq1=dict(blocks=4, batch=dict(spark=24, celestia=12)), mxl1=dict(blocks=8, batch=dict(spark=24), group=6))
leaf = "layers.{}.ffn.experts.{}.{}".format
urtq = lambda rate: D.routed_format({}, rate, allow_v11=True)
mixed = lambda rate: D.routed_format(dict(codec_family=FAMILY), rate, allow_v11=True)


slot = lambda size: -(-size // 256) * 256  # Each plane of a routed expert starts at a multiple of 256 bytes in the slab of its layer.


@pytest.fixture
def reader(monkeypatch):
    """The pinned reader if the environment has it, or an independent CPU stand-in with the byte formulas of its contract."""
    try:
        return pqx_runtime.contract_mxl1()
    except (ImportError, ValueError):
        pass

    def lattice(k, n, rate, *, span, exceptions, routed, wire=False):
        trellis = k * n * int(4 * rate) // 32
        return 16 + 4 * span + 72 * -(-k * n // 16384) + 16 * exceptions + (trellis if wire else slot(trellis))

    def table(urtq, mx, total, *, mxl1=0):
        assert mx == 0 and urtq + mxl1 == total
        return (148 * urtq + 8 * total if urtq else 0) + (192 * mxl1 + 8 * total if mxl1 else 0)
    stand_in = SimpleNamespace(
        mxl1_leaf_bytes=lattice, dsv41_moe_table_bytes=table, urtq1_moe_slab_bytes=lambda sizes: sum(map(slot, sizes)), aligned_slab_slot=slot,
        urtq1_leaf_bytes_k4=lambda k, n, k4, *, bias_itemsize=0, wire=False: k * n * k4 // 32 + 2 * (k + n) + bias_itemsize * n + 4 * wire,
        urtq1_moe_table_bytes=lambda e, roles, total: 48 * e * roles + 4 * e + 8 * total if e else 0)
    monkeypatch.setattr(pqx_runtime, "contract_mxl1", lambda: stand_in)
    return stand_in


def renderer():
    rng = torch.Generator().manual_seed(11)
    return SimpleNamespace(planes=lambda k, n, rate: F.urtq1(rng, k, n, rate), write_shard=F.write_shard, tensors_sha256=F.tensors_sha256)


def write_fishers(root, shapes, visits, dense_visits=None):
    """Give the capture a routed output Fisher (and optional dense leaf visits), and pin it again. Returns the digest of its manifest."""
    manifest, rng = D.read(root / "CAPTURE_MANIFEST.json"), torch.Generator().manual_seed(7)
    for part in (p for p in manifest["parts"] if p.startswith("fisher_")):
        done = D.read(root / part / "COMPLETE.json")
        for l in range(*done["layers"]):
            facts = {leaf(l, e, r): dict(visits=visits[l][e]) for e in range(EXPERTS) for r in S.ROLES}
            if dense_visits and l in dense_visits:
                for name, count in dense_visits[l].items():
                    facts[name] = dict(visits=count)
            tensors = {f"{x}.p_out": F.raw(torch.rand(shapes[x][0], generator=rng)) for x, v in facts.items() if v["visits"] and x in shapes}
            size = F.write_shard(root / part / f"fisher_{l:02d}.safetensors", tensors, sorted(tensors))
            done["files"][f"fisher_{l:02d}.safetensors"] = dict(bytes=size, tensors_sha256=F.tensors_sha256(tensors))
            done["markers"][f"fisher_{l:02d}.json"] = put(root / part / f"fisher_{l:02d}.json", dict(leaves=facts))["sha256"]
        manifest["parts"][part] = put(root / part / "COMPLETE.json", done)["sha256"]
    return put(root / "CAPTURE_MANIFEST.json", manifest)["sha256"]


def cap_of(release, share):
    """Bytes of a rank between the smallest and the largest formats."""
    units, degree = release["units"].items(), release["tensor_parallel"]
    size = lambda routed, dense: sum(u["in_features"] * u["out_features"] * (routed if ".experts." in n else 6 if n == "lm_head" else dense) / 8 / degree for n, u in units)
    return max(release["fixed_resident"]) + int(size(.5, 3) * (1 - share) + size(3.5, 4) * share) + sum(2 * (u["in_features"] + u["out_features"]) for _, u in units)


LOST = ("layers.1.attn.wq_b", 3)  # The guard of the prior pool refused this dense cell, and one expert at 1 bpw.
REFUSED = {LOST, *((leaf(1, 1, role), 1) for role in S.ROLES)}
WEIGHT = [[1000., 30., 3., 1.], [60., 8., .5, 2.]]  # The loss of each expert. The first one always gets the highest rate.
VISITS, SAMPLES = [[50, 30, 5, 0], [40, 9, 20, 3]], [[500, 260, 40, 0], [300, 90, 210, 25]]


def _make_v6(tmp_path, monkeypatch, reader, *, dense_visits=None):
    """Two layers of four experts with real tensors: a prior pool with its B2, a unit of another campaign, and a probe recipe for TP1 and TP2."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    world, broker, root, text = make_world(tmp_path), make_broker(tmp_path, monkeypatch), tmp_path, F.text_config()
    broker.run_stage, checkpoint, plans = F.pact_campaign.main, F.source_tensors(text), {}
    F.write_source(root / "source", text, checkpoint)
    for topology in ("tp1", "tp2"):
        F.make_plan(root, topology, text, must_understand=["per_expert_mixed_k", MXL1_TOKEN, URTQ1_QUARTER_RATES_TOKEN],
                    candidate_formats=dict(dense=[urtq(r) for r in MENUS["attn"]], routed_moe=[mixed(r) for r in RATES], lm_head=[F.HEAD]))
        shutil.move(root / "plan", root / topology)
        plans[topology] = {k: pin(root / topology / f"{k}.json") for k in ("plan_inputs", "topology")}
    release = {t: D.read(p["plan_inputs"]["path"]) for t, p in plans.items()}
    shapes = {x: (release["tp1"]["units"][u]["out_features"], release["tp1"]["units"][u]["in_features"]) for x, u in pool_leaves(release["tp1"]).items()}

    source = root / "source"
    sums = {str(p.relative_to(source)): D.file_sha(p) for p in (*source.glob("*.safetensors"), source / "tokenizer.json", source / "encoding/encoding.py")}
    sources = put(root / "source_sha256.json", sums)
    tensors = put(root / "source_tensors.json", dict(tensors={k: F.sha(t[2]) for k, t in checkpoint.items()}, shards={k: v for k, v in sums.items() if k.endswith(".safetensors")}))
    draw, mask = Path(world.runtime["draws"]) / FIT, torch.ones((8, 16), dtype=torch.bool)
    save_file(dict(completion_mask=mask, input_ids=torch.arange(mask.numel()).reshape(mask.shape)), str(draw))
    pins = world.pins
    pins.update(source=D.checkpoint(release["tp1"]), source_tensors_sha256=tensors["sha256"],
                draws={FIT: dict(sha256=D.file_sha(draw), mask_sha256=F.sha(mask.numpy().tobytes()), rows=8, active_targets=120)})
    pins["method"]["seq_len"] = 16
    pins["capture"].update(layers=LAYERS, fishers=[dict(rows=[0, 2], parts=[[0, LAYERS]])])
    world.runtime.update(model=str(source), source_tensors=tensors["path"])
    world.root = root / "capture"
    world.gen, _ = write_capture(world.root, pins)
    world.sha = write_fishers(world.root, shapes, VISITS, dense_visits=dense_visits)
    world.tuning.update(draw=FIT, active={"0:4": 60, "4:8": 60}, cuts=["1:2", "0:1"], roster_sha256=release["tp1"]["roster_sha256"])
    capture = dict(root=str(world.root), sha256=world.sha, generation_id=world.gen["generation_id"])

    # The prior pool has 2.5 bpw as URTQ1, and the B2 scores it. One refused cell stays out of the menu.
    del world.encode["paired_l2"]
    world.encode.update(experts=EXPERTS, experts_per_unit=2, o_groups=8, depth_layers=[0, 1], allow_v11=True, menus=dict(MENUS, routed=[0.5, 1, 1.5, 2.5]))
    real = lab.fake_encode
    with monkeypatch.context() as patch:
        patch.setattr(lab, "fake_encode", lambda *a, **k: real(*a, refuse=REFUSED, **k))
        seal_earlier_pool(world, shapes=shapes, approval="a" * 64, renderer=renderer)
    evidence, receipts = D.read(root / "decision.json")["evidence"], {}
    size = lambda x: WEIGHT[int(x.split(".")[1])][int(x.split(".")[4])] if ".experts." in x else 200.
    renders = {f"{n}/{f}": v["tensors_sha256"] for n in D.read(root / "pool/POOL_MANIFEST.json")["units"] for f, v in D.read(root / "pool" / n / "COMPLETE.json")["files"].items()}
    for j, rows in enumerate(([0, 4], [4, 8])):
        seen = {x: 3 if ".experts." not in x else VISITS[int(x.split(".")[1])][int(x.split(".")[4])] for x in shapes}
        b2 = {x: {urtq(r): size(x) * 4. ** -r * (1 + j) if seen[x] else 0. for r in D.menu_of(x, world.encode["menus"])} for x in shapes}
        for x, r in REFUSED:
            del b2[x][urtq(r)]
        receipts[f"b2_{rows[0]:03d}_{rows[1]:03d}"] = put(root / f"prior/receipts/b2_{rows[0]:03d}_{rows[1]:03d}.json", dict(
            schema="prismaquant.pqx_b2_pool.v2", evidence=evidence, rows=rows, active_targets=60, renders=renders, contributing=seen, b2=b2))["sha256"]
    wave1 = put(root / "prior/B2_MANIFEST.json", dict(schema="dsv41.b2_manifest.v2", decision_sha256="a" * 64, active_targets=120, receipts=receipts))

    # Another campaign encoded two experts at 2.5 bpw URTQ1 and at 3.5 bpw MXL1.
    other = dict(schema="dsv41.dag.v6", allow_v11=True, menus=MENUS, groups=8, codec_family=dict(FAMILY, **{"640": "URTQ1"}), numeric_contract=ROUTED_ENCODER)
    unit = dict(id="L00-w0-r640_896-b000", kind="experts", layer=0, expert_ids=[0, 1], rates=[2.5, 3.5], source_tensors_sha256=tensors["sha256"])
    lab.fake_encode(dict(unit=unit, plan_doc=other, digests=pins["source"], capture=dict(root=capture["root"], sha256=capture["sha256"]), code_sha256=WAVE_B), root / "waveb",
                    dict(WSC_HOST="sparky", WSC_JOB="old"), shapes=shapes, renderer=renderer)
    codes = {WAVE_B, D.read(root / "encoded/L00-dense/unit.json")["code_sha256"]}
    seed = dict(schema=S.PRIOR_SEED, capture_manifest_sha256=world.sha, dense_head_pool=pin(root / "pool/POOL_MANIFEST.json"), routed_units=[pin(root / "waveb/unit.json")], code_sha256=sorted(codes))

    memory = dict(mem_available_bytes=F.IDLE, admission_limit_bytes=108 << 30, context_tokens=8192, sequences=1, kv_cache_bytes=F.KV, workers=1, runtime="vllm-pqx")
    policy = dict(schema=S.POLICY, skip_refine_b2=True, wave1_b2=wave1, prior_seed=put(root / "seed.json", seed), source_sha256=sources, packer=PACKER,
                  probe=PROBE,
                  targets=dict(one=dict(cap_bytes=cap_of(release["tp1"], .45), **plans["tp1"], solve=memory),
                               two=dict(cap_bytes=cap_of(release["tp2"], .6), **plans["tp2"], solve=dict(memory, reserve_bytes=18 << 30))))
    world.execution["memory_bounds"].update(probe_urtq1={h: bounds(9, 17) for h in SPARKS} | dict(celestia=bounds(16, 12)), probe_mxl1={h: bounds(9, 19) for h in SPARKS})
    encode = dict(menus=MENUS, experts=EXPERTS, o_groups=8, allow_v11=True, codec_family=FAMILY, depth_layers=[0, 1])
    refused, real, extra = set(), (lab.fake_probe, lab.fake_encode), {}  # ``extra`` multiplies the loss of an MXL1 cell.
    loss = lambda l, e, role, q, codec: WEIGHT[l][e] * 4. ** (-q / 256) * (.8 * extra.get((l, e, q), extra.get("mxl1", 1.)) if codec == "mxl1" else 1.) * (1 + S.ROLES.index(role))
    monkeypatch.setattr(lab, "fake_probe", lambda *a: real[0](*a, shapes=shapes, loss=loss, samples=lambda l, e: SAMPLES[l][e]))
    monkeypatch.setattr(lab, "fake_encode", lambda *a: real[1](*a, refuse=refused, shapes=shapes, renderer=renderer))

    def recipe(b2=None, **changes):
        path = Path(world.recipe(b2, encode=encode, probe=policy | changes))
        put(path, dict(D.read(path), capture=capture))
        return path

    def run(until="dsv41_solve", out="out", **changes):
        return campaign(world, broker, until, recipe=recipe(**changes), out=out)

    def output(status, node, role):
        return D.load_dsv41_json(**D.read(status["attempts"][node]["pin"]["path"])["outputs"][role])[0]

    def wave1(ref=wave1, menu=RATES):
        plan = dict(layers=LAYERS, experts=EXPERTS, allow_v11=True, menus=dict(routed=menu), codec_family=FAMILY)
        return S.read_wave1(ref, plan, seed["dense_head_pool"], pin(draw))
    return SimpleNamespace(world=world, broker=broker, extra=extra, wave1=wave1, run=run, recipe=recipe, output=output, policy=policy, capture=capture, release=release, refused=refused, root=root, shapes=shapes, loss=loss)


@pytest.fixture
def v6(tmp_path, monkeypatch, reader):
    return _make_v6(tmp_path, monkeypatch, reader)


def details(status):
    return [f"{n}: {a['detail']}" for n, a in status["attempts"].items() if a.get("detail")]


@pytest.mark.parametrize("skip", [True, False])
def test_probe_campaign_materializes_only_its_winners(v6, skip, monkeypatch):
    changes = {} if skip else dict(skip_refine_b2=False, b2=v6.world.tuning)
    end = v6.run(**changes)
    assert end["reason"] == "VERIFIED", details(end)
    nodes, output = json.loads(json.dumps(end["nodes"])), lambda *a: v6.output(end, *a)
    probes = {f"dsv41_probe[L{l:02d}-{s}]" for l in range(LAYERS) for s in S.SLICES}
    assert {n for n in nodes if n.startswith("dsv41_probe")} == probes and set(nodes["dsv41_select"]["after"]) == {"dsv41_capture", *probes}
    assert all(nodes[n]["after"] == ["dsv41_capture"] and nodes[n]["resources"]["output_bytes"] == 4 << 20 and nodes[n]["resources"]["walltime_s"] == 600 for n in probes)
    assert all(set(nodes[n]["resources"]["eligible_hosts"]) == {*SPARKS} | ({"celestia"} if "urtq1" in n else set()) for n in probes)
    assert not any("dsv41_b2" in n for n in nodes) if skip else {"dsv41_wave_decision[refine]", "dsv41_b2[refine]"} <= nodes.keys()
    assert not any("-w0-" in n or "-w1-" in n or n in ("dsv41_depth_gate", "dsv41_encode") for n in nodes)  # No panel and no anchor.

    selection, wave, plan = (output("dsv41_select", r) for r in ("selection", "wave", "plan"))
    assert selection["wave1"]["refused_cells"] == 1
    winners = {(l, e, q) for t in selection["targets"].values() for l, row in t["routed"].items() for e, q in enumerate(row)}
    cells = lambda boxes: {(b["layer"], int(e), q) for b in boxes for e, qs in b["expert_rates"].items() for q in qs}
    winners = {(int(l), e, q) for l, e, q in winners}
    assert cells(wave["seeds"]) | cells(wave["units"]) == winners and not cells(wave["seeds"]) & cells(wave["units"])
    assert cells(wave["seeds"]) == {(0, e, 896) for e in (0, 1) if (0, e, 896) in winners} and (0, 0, 896) in winners
    assert {FAMILY[str(q)] for _, _, q in winners} == {"URTQ1", "MXL1"} and (1, 1, 256) not in winners
    assert all(t["dense"].keys() == {"lm_head", *(x for x in v6.shapes if "experts." not in x or "shared" in x)} - {"head"} and t["dense"][LOST[0]] != urtq(3) for t in selection["targets"].values())
    assert all(t["certificate"]["optimal"] and max(t["resident_by_rank"]) <= t["cap_bytes"] for t in selection["targets"].values())

    # Each new unit has one codec, and MXL1 ran on a Spark. A few pilots ran live before the others started.
    for box in wave["units"]:
        record = output(f"dsv41_encode[{box['unit_id']}]", "unit")
        assert {FAMILY[str(q)] for qs in box["expert_rates"].values() for q in qs} == {box["codec"]} and len(box["expert_rates"]) <= 3
        assert record["files"].keys() == {f"e{int(e):03d}-R{q}.safetensors" for e, qs in box["expert_rates"].items() for q in qs}
        assert box["codec"] == "URTQ1" or record["host"] in SPARKS
    depth, pilots = output("dsv41_depth_gate[refine]", "depth"), S.pilot_passes(plan, not skip)
    assert depth["parity"].keys() == {f"{n}-{f}" for n, x in pilots.items() for f in x.hosts} and "mxl1_b2" in depth
    bulk = {u["id"] for u in S.new_units(plan)} - {x.unit["id"] for x in pilots.values()} - depth["producers"].keys()
    assert all(nodes[f"dsv41_encode[{n}]"]["any_after"] == ["dsv41_depth_gate[refine]"] for n in bulk)

    # The pool links the seeded files and names the encoders that made them.
    pool = Path(D.read(end["attempts"]["dsv41_encode[refine]"]["pin"]["path"])["outputs"]["pool"]["path"])
    manifest = D.read(pool)
    assert manifest["prior_seed"]["manifest_sha256"] == v6.policy["prior_seed"]["sha256"] and manifest["bound"][sparse.SEED_CODE] == D.digest(manifest["prior_seed"]["code_sha256"])
    assert os.path.samefile(pool.parent / "L01-dense/part0.safetensors", v6.root / "pool/L01-dense/part0.safetensors")
    seeded, = (u for u in plan["units"] if u["kind"] == "experts" and "seed" in u)
    assert os.path.samefile(pool.parent / seeded["id"] / "e000-R896.safetensors", v6.root / "waveb/e000-R896.safetensors")
    assert D.read(pool.parent / seeded["id"] / "COMPLETE.json")["code_sha256"] == WAVE_B != manifest["bound"]["manifest_sha256"]

    hosts = {}
    for u in (u for u in plan["units"] if u["kind"] == "experts"):
        for e in u["expert_ids"]:
            hosts.setdefault((u["layer"], e), set()).add(D.read(pool.parent / u["id"] / "COMPLETE.json")["host"] in SPARKS)
    assert {True, False} in hosts.values()  # The release solve takes an expert with cells of a Spark and of celestia.

    solved = output("dsv41_solve", "solve")
    for name, target in solved["targets"].items():
        sidecar = D.load_dsv41_json(**target["assignment"])[0]
        assert sidecar[LAYER_CONFIG_META_KEY]["schema"] == PACT_V2_ASSIGNMENT_SCHEMA == "prismaquant.pact_v2_assignment.v1"
        assert all(sidecar[leaf(l, e, r)] == mixed(sparse.rate(q)) for l, row in selection["targets"][name]["routed"].items() for e, q in enumerate(row) for r in S.ROLES)
        assert target["resident_by_rank"] == selection["targets"][name]["resident_by_rank"] and target["use"] == "experiment"
        assert target["predicted_kl"] > 0 and ("b2_kl" in target) is not skip
    assert v6.run(**changes)["attempts"] == end["attempts"]  # A restart accepts every result again.
    if skip:  # A fix of the release solve repeats no encode, and a fix of the prices repeats no probe.
        for files, until, repeated in (("PROBE_SOLVE_FILES", "dsv41_solve", "dsv41_solve"), ("PROBE_FILES", "dsv41_probe", "dsv41_probe")):
            monkeypatch.setattr(D, files, getattr(D, files)[1:])
            again = v6.run(until)
            assert again["reason"] == "VERIFIED" and {n for n, a in again["attempts"].items() if a["key"] != end["attempts"].get(n, {}).get("key")} == {repeated}


def test_a_parity_wheel_keeps_the_capture_the_probes_and_the_units(v6, monkeypatch):
    """One code version, as in a live campaign: the parity wheel is pinned after the probes, the selection and the units ran."""
    world, seen = v6.world, []
    wheel = put(world.tmp / "data/producer_spark.whl", b"producer-spark")
    world.pins["producer_hosts"] = dict(world.pins["hosts"], spark=dict(world.pins["hosts"]["spark"], wheel_sha256=wheel["sha256"]))
    world.runtime["producer_wheels"] = dict(world.runtime["wheels"], spark=wheel["path"])
    for op, file in (("probe", "probe.json"), ("encode", "unit.json"), ("parity", "parity.json")):
        def record(spec, output, env, real=getattr(lab, f"fake_{op}"), file=file):
            real(spec, output, env)
            seen.append((spec, D.read(output / file)))
        monkeypatch.setattr(lab, f"fake_{op}", record)

    first = v6.run()
    assert first["reason"] == "VERIFIED", details(first)
    before, done = list(seen), len(seen)
    split_parity(world)
    end = v6.run()
    assert end["reason"] == "VERIFIED", details(end)

    changed = {n for n, a in end["attempts"].items() if a["key"] != first["attempts"][n]["key"]}
    parity = {n for n in end["attempts"] if n.startswith("dsv41_parity")}
    kept = {n for n in end["attempts"] if n.startswith(("dsv41_capture", "dsv41_probe", "dsv41_select", "dsv41_encode[")) and n != "dsv41_encode[refine]"}
    assert parity and parity <= changed and not kept & changed and "dsv41_depth_gate[refine]" in changed

    # Only parity ran again. Each request has the pins of its own stage.
    assert {s["op"] for s, _ in seen[done:]} == {"parity"}
    for spec, _ in before:
        if spec["host"]["kind"] == "spark":
            assert (spec["host"]["wheel"], spec["host"]["pins"]) == (wheel["path"], world.pins["producer_hosts"]["spark"])
    new = [(s, d) for s, d in seen[done:] if s["family"] == "spark"]
    assert new and all((s["host"]["wheel"], s["host"]["image"], s["host"]["pins"]) == (world.runtime["parity_wheels"]["spark"], world.runtime["parity_images"]["spark"], world.pins["parity_hosts"]["spark"]) for s, _ in new)

    spec, doc = new[0]
    old, = (d for s, d in before if s["op"] == "parity" and (s["family"], s["layer"], s["units"].keys(), s.get("rates")) == ("spark", spec["layer"], spec["units"].keys(), spec.get("rates")))
    D.check_parity("new", doc, spec, D._units(spec["units"]))
    with pytest.raises(ValueError, match="another host, image or wheel"):
        D.check_parity("old", old, spec, D._units(spec["units"]))


def prior_probes(v6, index, **changes):
    """The pin of a ``dsv41.prior_probes.v1`` of the probe index of a finished campaign."""
    doc = dict(schema=S.PRIOR_PROBES, capture_manifest_sha256=v6.capture["sha256"], probe_code_sha256=index["code_sha256"], probes=index["probes"])
    return put(v6.root / f"prior_probes_{D.digest(changes)[:8]}.json", doc | changes)


def test_prior_probes_take_the_place_of_the_probe_jobs(v6, monkeypatch):
    """A new parity wheel and another probe code identity: the campaign reads the pinned documents and gives the same choice and the same solve."""
    probed_only = v6.run("dsv41_probe")
    assert probed_only["reason"] == "VERIFIED", details(probed_only)
    ref = prior_probes(v6, v6.output(probed_only, "dsv41_probe", "probes"))
    first = v6.run()
    assert first["reason"] == "VERIFIED", details(first)
    split_parity(v6.world)
    monkeypatch.setattr(D, "probe_code_sha256", lambda *a: "9" * 64)

    def probed(*a):
        raise AssertionError("a probe ran")
    monkeypatch.setattr(lab, "fake_probe", probed)
    end = v6.run(prior_probes=ref, out="again")
    assert end["reason"] == "VERIFIED", details(end)
    assert not any(n.startswith("dsv41_probe[") for n in end["nodes"]) and list(end["nodes"]["dsv41_select"]["after"]) == ["dsv41_capture"]

    old, new = (v6.output(s, "dsv41_select", "selection") for s in (first, end))
    assert new["inputs"]["probe_code_sha256"] == old["inputs"]["probe_code_sha256"] != "9" * 64 and new["inputs"]["probes"] == old["inputs"]["probes"]
    for key in ("targets", "routed_prices_sha256", "winners", "wave_sha256", "expanded_plan_sha256"):
        assert new[key] == old[key], key
    old, new = (v6.output(s, "dsv41_solve", "solve")["targets"] for s in (first, end))
    assert new.keys() == old.keys()
    for name in old:
        assert all(new[name][k] == old[name][k] for k in ("resident_by_rank", "predicted_kl", "bpp", "use"))
        sidecar = lambda t: {k: v for k, v in D.load_dsv41_json(**t[name]["assignment"])[0].items() if k != LAYER_CONFIG_META_KEY}
        assert sidecar(new) == sidecar(old)


def test_prior_probes_fail_closed(v6, capsys):
    first = v6.run("dsv41_probe")
    assert first["reason"] == "VERIFIED", details(first)
    index = v6.output(first, "dsv41_probe", "probes")
    name, probes = "L01-mxl1", index["probes"]
    for changes, message in ((dict(capture_manifest_sha256="b" * 64), "of another capture"), (dict(probe_code_sha256="x"), "identity of their probe code"),
                             (dict(probes={k: v for k, v in probes.items() if k != name}), "each layer and codec"),
                             (dict(probes=probes | {name: dict(probes[name], path="probe.json")}), "one absolute path")):
        with pytest.raises(ValueError, match=message):
            v6.run("dsv41_probe", prior_probes=prior_probes(v6, index, **changes), out="bad")

    tampered = v6.root / "tampered_probe.json"  # Other bytes under the pin of the accepted document.
    tampered.write_bytes(Path(probes[name]["path"]).read_bytes() + b" ")
    changed = probes | {name: dict(probes[name], path=str(tampered))}
    for i, changes in enumerate((dict(probes=changed), dict(probe_code_sha256="9" * 64))):
        capsys.readouterr()
        end = v6.run("dsv41_probe", prior_probes=prior_probes(v6, index, **changes), out=f"bad{i}")
        assert (end["reason"], end["first_unmet"]) == ("CONTRACT_FAILURE", "dsv41_probe"), details(end)
        assert ("another code_sha256" if i else str(tampered)) in "".join([*capsys.readouterr(), *details(end)])
    plan = v6.output(first, "dsv41_capture", "plan")
    for refs, code, message in ((changed, index["code_sha256"], "tampered_probe"), (probes, "9" * 64, "another code_sha256")):
        with pytest.raises(ValueError, match=message):
            S.read_probes(refs, plan, PROBE, v6.capture["sha256"], code)


@pytest.mark.parametrize("change,message", [
    (dict(capture=dict(sha256="a" * 64)), "another capture"), (dict(capture=None), "another capture"), (dict(capture="a" * 64), "another capture"),
    (dict(job=dict(exit=1)), "no exit status 0"), (dict(job=dict(exit=False)), "no exit status 0"), (dict(job=dict(exit=0.0)), "no exit status 0"),
    (dict(job=dict(exit="0")), "no exit status 0"), (dict(job={}), "no exit status 0"), (dict(job=None), "no exit status 0")])
def test_a_reused_probe_needs_its_capture_and_a_successful_job(v6, change, message, capsys):
    """``None`` removes the field. The pin of the manifest is correct, so only the record of the document is wrong."""
    first = v6.run("dsv41_probe")
    assert first["reason"] == "VERIFIED", details(first)
    index, plan, name = v6.output(first, "dsv41_probe", "probes"), v6.output(first, "dsv41_capture", "plan"), "L00-urtq1"
    doc = D.read(index["probes"][name]["path"]) | change
    probes = index["probes"] | {name: put(v6.root / "bad_probe.json", {k: v for k, v in doc.items() if v is not None})}
    with pytest.raises(ValueError, match=message):
        S.read_probes(probes, plan, PROBE, v6.capture["sha256"], index["code_sha256"])
    capsys.readouterr()
    end = v6.run("dsv41_probe", prior_probes=prior_probes(v6, index, probes=probes), out="bad")
    assert (end["reason"], end["first_unmet"]) == ("CONTRACT_FAILURE", "dsv41_probe"), details(end)
    assert message in "".join([*capsys.readouterr(), *details(end)])


def test_each_replay_has_the_probes_of_the_pinned_prior_probes(v6, monkeypatch):
    """The direct pins of a selection can all be correct and still differ from ``prior_probes``. A changed manifest file also stops each replay."""
    probed = v6.run("dsv41_probe")
    assert probed["reason"] == "VERIFIED", details(probed)
    ref = prior_probes(v6, v6.output(probed, "dsv41_probe", "probes"))
    seen, real = [], S.probe_release_costs
    monkeypatch.setattr(S, "probe_release_costs", lambda *a: seen.append(a) or real(*a))
    _, spec, out, plan, pool = solved(v6, monkeypatch, prior_probes=ref, out="pinned")
    base, sha, root, prices, *rest = seen[0]
    record = D.load_dsv41_json(**prices["selection"])[0]
    inputs, run = record["inputs"], F.pact_campaign.main
    accept = lambda s=spec: D.accept_dsv41("dsv41_solve", s, out, run)
    assert inputs["policy"]["prior_probes"] == ref and accept() == dict(solve=pin(out / "solve.json"))

    def other(code):
        docs = {k: D.read(v["path"]) | dict(code_sha256=code) for k, v in inputs["probes"].items()}
        return {k: put(v6.root / "other" / code[:8] / k / "probe.json", doc) for k, doc in docs.items()}

    for changes in (dict(probes=other(inputs["probe_code_sha256"])), dict(probe_code_sha256="d" * 64, probes=other("d" * 64)), dict(probe_code_sha256="d" * 64)):
        drift = dict(inputs, **changes)
        selection = put(v6.root / "replay.json", record | dict(inputs=drift))
        for replay in (lambda: S.probe_index(drift), lambda: S.probe_select(drift), lambda: real(base, sha, root, dict(prices, selection=selection), *rest),
                       lambda: S.check_probe_solve(spec | dict(selection=selection), out, plan, pool, run)):
            with pytest.raises(ValueError, match="not those of the pinned prior_probes"):
                replay()
    unpinned = spec | dict(policy={k: v for k, v in spec["policy"].items() if k != "prior_probes"})
    with pytest.raises(ValueError, match="another prior_probes than the policy"):
        S.check_probe_solve(unpinned, out, plan, pool, run)

    path = Path(ref["path"])
    raw = path.read_bytes()
    path.write_bytes(raw + b" ")
    for replay in (lambda: S.probe_index(inputs), lambda: S.probe_select(inputs), lambda: real(*seen[0]), lambda: S.check_probe_solve(spec, out, plan, pool, run), accept):
        with pytest.raises(ValueError, match=f"{path.name}: SHA-256"):
            replay()
    path.write_bytes(raw)
    assert accept() == dict(solve=pin(out / "solve.json"))


@pytest.mark.parametrize("n,prior,message", [
    ([-1., -1., 1.], 300, "visit counts"), ([np.nan, 1.], 300, "visit counts"), ([0., np.inf, 1.], 300, "visit counts"), ([-np.inf, 1.], 300, "visit counts"),
    ([1.], -1, "max_prior_visits"), ([1.], np.nan, "max_prior_visits"), ([1.], np.inf, "max_prior_visits")])
def test_expert_factor_refuses_invalid_visits(n, prior, message):
    with pytest.raises(ValueError, match=message):
        S.expert_factor(np.full((len(n), 1), 2.), n, max_prior_visits=prior)


def test_refused_winner_stops_before_the_release_solve(v6, capsys):
    """The pool keeps a cell that the guard refused. The solve lists it and publishes nothing."""
    changes = dict(packer=dict(PACKER, max_experts_per_unit=1))
    first = v6.run("dsv41_select", **changes)
    assert first["reason"] == "VERIFIED", details(first)
    plan = v6.output(first, "dsv41_select", "plan")
    lost = next(u for u in S.new_units(plan) if u["id"] not in S.pilot_passes(plan, False) and u["rates"][0] < 2)
    v6.refused.add((leaf(lost["layer"], lost["expert_ids"][0], "w2"), lost["rates"][0]))
    end = v6.run(**changes)
    assert (end["reason"], end["first_unmet"]) == ("CONTRACT_FAILURE", "dsv41_solve"), details(end)
    assert "the guard refused 1 winners" in "".join(capsys.readouterr()) and not list((v6.root / "out").rglob("targets"))


@pytest.mark.parametrize("until,nodes", [("dsv41_capture", 1), ("dsv41_probe", 6)])
def test_earlier_targets(v6, until, nodes):
    end = v6.run(until)
    assert end["reason"] == "VERIFIED" and len(end["nodes"]) == nodes, details(end)
    if nodes == 6:
        assert v6.output(end, "dsv41_probe", "probes")["probes"].keys() == {f"L{l:02d}-{s}" for l in range(LAYERS) for s in S.SLICES}


@pytest.mark.parametrize("solve,cap,message", [
    (dict(runtime=None), 0, "the solve needs runtime 'vllm-pqx'"), (dict(runtime="other"), 0, "the solve needs runtime 'vllm-pqx'"),
    (dict(reserve_bytes=(18 << 30) - 1), 0, "reserve_bytes must be at least 19327352832 per rank"), ({}, 200 << 30, "must be 'cap' or a positive integer")])
def test_a_solve_that_cannot_ship_stops_before_the_first_probe(v6, solve, cap, message):
    two = v6.policy["targets"]["two"]
    targets = dict(v6.policy["targets"], two=dict(two, cap_bytes=cap or two["cap_bytes"], solve={k: v for k, v in (two["solve"] | solve).items() if v is not None}))
    with pytest.raises(ValueError, match=message):
        v6.run(targets=targets)
    assert not v6.broker.jobs


def test_a_reader_other_than_the_pin_stops_before_the_first_probe(v6, monkeypatch):
    def refuse():
        raise ValueError("MXL1 reader differs from the pin")
    monkeypatch.setattr(pqx_runtime, "contract_mxl1", refuse)
    with pytest.raises(ValueError, match="differs from the pin"):
        v6.run()
    assert not v6.broker.jobs


def solved(v6, monkeypatch, **changes):
    """Run the campaign. Returns its status, and the request, folder, plan and pool of its release solve."""
    seen, real = [], S.build_probe_solve_artifacts
    monkeypatch.setattr(S, "build_probe_solve_artifacts", lambda *a: seen.append(a) or real(*a))
    end = v6.run(**changes)
    assert end["reason"] == "VERIFIED", details(end)
    return end, *seen[0][:4]


def test_controller_derives_each_solved_arm_again(v6, monkeypatch, capsys):
    _, spec, out, *_ = solved(v6, monkeypatch)
    accept = lambda: D.accept_dsv41("dsv41_solve", spec, out, F.pact_campaign.main)
    assert accept() == dict(solve=pin(out / "solve.json"))
    frontier, sidecar = out / "targets/two/solved/tiered_frontier.json", out / "targets/two/verified/assignment.json"
    arm = lambda change: (frontier, lambda doc: change(next(iter(doc["arms"].values()))))
    for (path, change), message in (
            (arm(lambda a: a.update(points={})), "another point"), (arm(lambda a: a.update(resident_by_rank=[0, 0])), "summary row differs"), (arm(lambda a: a.update(use="release")), "summary row differs"),
            (arm(lambda a: a.pop("points")), "has no solution"), ((sidecar, lambda doc: doc.pop(LAYER_CONFIG_META_KEY)), "published assignment"),
            ((sidecar, lambda doc: doc[LAYER_CONFIG_META_KEY].update(point_id="x")), "published assignment"), ((sidecar, lambda doc: doc.update(extra="x")), "published assignment")):
        raw = path.read_bytes()
        doc = json.loads(raw)
        change(doc)
        put(path, doc)
        with pytest.raises(ValueError, match=message):
            accept()
        path.write_bytes(raw)
    assert accept() == dict(solve=pin(out / "solve.json"))


def test_release_prices_need_the_winners_and_the_certificate_of_the_probe(v6, monkeypatch):
    seen, real = [], S.probe_release_costs
    monkeypatch.setattr(S, "probe_release_costs", lambda *a: seen.append(a) or real(*a))
    assert v6.run()["reason"] == "VERIFIED"
    plan, sha, root, prices, *rest = seen[0]
    good, _ = D.load_dsv41_json(**prices["selection"])
    for change in (lambda t: t["certificate"].update(loss=0.0), lambda t: t["routed"]["1"].reverse(), lambda t: t.update(resident_by_rank=[0] * len(t["resident_by_rank"]))):
        bad = deepcopy(good)
        change(bad["targets"][prices["target"]])
        with pytest.raises(ValueError, match="are not those of its prices"):
            real(plan, sha, root, dict(prices, selection=put(v6.root / "selection.json", bad)), *rest)
    assert real(plan, sha, root, prices, *rest)["probe_evidence"]["target"] == prices["target"]


def test_an_arm_without_a_solution_has_a_clear_error(v6, monkeypatch, capsys):
    """The selection of this test charges too few bytes, as it did before it used the slab of the runtime."""
    real = S.routed_bytes
    monkeypatch.setattr(S, "routed_bytes", lambda *a: real(*a) * 3 // 4)
    end = v6.run()
    assert (end["reason"], end["first_unmet"]) == ("CONTRACT_FAILURE", "dsv41_solve")
    assert "the release solve has no solution at" in "".join(capsys.readouterr())


@pytest.mark.parametrize("digest", ["f" * 64, None])
def test_seed_of_another_source_is_refused_at_each_gate(v6, digest, monkeypatch, capsys):
    path = v6.root / "waveb/unit.json"
    unit = D.read(path)
    assert unit["unit"].pop("source_tensors_sha256") == v6.world.pins["source_tensors_sha256"]
    unit["unit"].update(source_tensors_sha256=digest) if digest else None
    seed = put(v6.root / "foreign.json", D.read(v6.policy["prior_seed"]["path"]) | dict(routed_units=[put(path, unit)]))
    end, message = v6.run(prior_seed=seed), "does not name the source tensors of this campaign"
    assert (end["reason"], end["first_unmet"]) == ("CONTRACT_FAILURE", "dsv41_select") and message in "".join(capsys.readouterr())

    real = sparse.seed_record
    with monkeypatch.context() as patch:  # Without this check, no other one sees the foreign unit.
        patch.setattr(sparse, "seed_record", lambda u, *a: real({k: v for k, v in u.items() if k != "source_tensors_sha256"}, *a))
        _, spec, out, plan, _ = solved(v6, patch, prior_seed=seed, out="again")
    seeded, = (u for u in plan["units"] if u["kind"] == "experts" and "seed" in u)
    with pytest.raises(ValueError, match=message):
        D._seed_part(seeded, plan, D.read(seed["path"])["code_sha256"], v6.capture["sha256"])
    with pytest.raises(ValueError, match=message):
        D.accept_dsv41("dsv41_solve", spec, out, F.pact_campaign.main)
    frontier = out / "targets/one/solved/tiered_frontier.json"
    with pytest.raises(ValueError, match=message):
        pqx_tiered_solve.verify_arm(D.read(frontier), frontier.parent, v6.release["tp1"], *D.read(frontier)["arms"])


def test_wave1_receipts_are_those_of_the_draw_and_the_pool(v6):
    path = Path(v6.policy["wave1_b2"]["path"])
    manifest = D.read(path)
    first, second = ((path.parent / f"receipts/{n}.json") for n in sorted(manifest["receipts"]))
    names = [leaf(l, e, r) for l in range(LAYERS) for e in range(EXPERTS) for r in S.ROLES]
    lost = leaf(0, 3, "w1")  # No visit.
    for change, message in (
            (lambda a, b: (a.update(active_targets=1), b.update(active_targets=119)), "the mask has 60 active targets"),
            (lambda a, b: [d["b2"][x].pop(urtq(1), None) for d in (a, b) for x in names], "does not score each admitted cell"),
            (lambda a, b: a["b2"][leaf(1, 1, "w1")].update({urtq(1): 1.0}), "or it scores another one"), (lambda a, b: a["b2"].pop("head"), "receipt leaves"),
            (lambda a, b: a["b2"][names[0]].update({urtq(1): -1.0}), "invalid B2"), (lambda a, b: a["b2"][lost].update({urtq(1): 1.0}), "a loss without a contribution"),
            (lambda a, b: a["contributing"].update({names[0]: 65}), "invalid contribution count"), (lambda a, b: a["renders"].update(dict.fromkeys(list(a["renders"])[:1], "f" * 64)), "scored other bytes"),
            (lambda a, b: a["renders"].pop("head/part0.safetensors"), "scored other bytes"), (lambda a, b: b.update(rows=[0, 4]), "do not cover each row"),
            (lambda a, b: b["evidence"]["b2"].update(seed=1), "another decision")):
        docs = [D.read(p) for p in (first, second)]
        change(*docs)
        for p, doc in zip((first, second), docs):
            put(path.parent / "bad/receipts" / p.name, doc)
        bad = put(path.parent / "bad/B2_MANIFEST.json", manifest | dict(receipts={p.stem: D.file_sha(path.parent / "bad/receipts" / p.name) for p in (first, second)}))
        with pytest.raises(ValueError, match=message):
            v6.wave1(bad)
    assert v6.wave1().columns == [0, 1, 2]


def test_a_rate_without_an_admitted_score_has_no_price(v6):
    """The shared formats are those of the two menus. They do not depend on the scores that exist."""
    assert v6.wave1(menu=[1, 2.5]).columns == [0]
    with pytest.raises(ValueError, match="share no routed format"):
        v6.wave1(menu=[2.5, 3.5])


# ---- the guard refusals of the prior seed


MARKED = re.compile(r"e\d+-R\d+\.json")


def seed_unit(v6, name, layer, expert, rates, refuse=(), family=FAMILY, also=()):
    """An encoded unit of ``expert`` and of ``also`` for a prior seed. The guard refuses the ``(role, rate)`` cells of ``refuse``, of ``expert`` only."""
    unit = dict(id=name, kind="experts", layer=layer, expert_ids=sorted([expert, *also]), rates=rates, source_tensors_sha256=v6.world.pins["source_tensors_sha256"])
    plan = dict(schema="dsv41.dag.v6", allow_v11=True, menus=MENUS, groups=8, codec_family=family, numeric_contract=ROUTED_ENCODER)
    v6.refused.update((leaf(layer, expert, role), rate) for role, rate in refuse)
    lab.fake_encode(dict(unit=unit, plan_doc=plan, digests=v6.world.pins["source"], capture={k: v6.capture[k] for k in ("root", "sha256")}, code_sha256=WAVE_B), v6.root / name,
                    dict(WSC_HOST="sparky", WSC_JOB=name))
    v6.refused.clear()
    return pin(v6.root / name / "unit.json")


def seed_of(v6, *units):
    doc = D.read(v6.policy["prior_seed"]["path"])
    return put(v6.root / f"seed_{D.digest(list(units))[:8]}.json", doc | dict(routed_units=[*doc["routed_units"], *units]))


def pricer(v6):
    """The routed prices of the probes of one campaign, with the units ``extra`` after those of the prior seed."""
    end = v6.run("dsv41_select")
    assert end["reason"] == "VERIFIED", details(end)
    inputs = v6.output(end, "dsv41_select", "selection")["inputs"]
    plan = D.load_dsv41_json(**inputs["plan"])[0]
    return lambda *units: S.price_from_probes(dict(inputs, policy=dict(inputs["policy"], prior_seed=seed_of(v6, *units))), plan).routed


def masked(before, after):
    """The cells that became infinite. Each other price keeps its bits."""
    new = np.isfinite(before) & np.isinf(after)
    assert after[~new].tobytes() == before[~new].tobytes()
    return np.argwhere(new).tolist()


def test_a_refused_projection_of_the_prior_seed_moves_the_expert_through_the_release(v6, monkeypatch):
    """The unit also holds a winner of another expert. The campaign still takes that one from it, through the pool and the release solve."""
    first = v6.run("dsv41_select")
    assert first["reason"] == "VERIFIED", details(first)
    old = v6.output(first, "dsv41_select", "selection")
    l, e, q = next((int(l), e, q) for l, row in old["targets"]["one"]["routed"].items() for e, q in enumerate(row) if FAMILY[str(q)] == "URTQ1")
    # Wave B comes first in the seed, and it has 3.5 bpw of experts 0 and 1 of layer 0.
    other, kept = next((x, r) for x, r in enumerate(old["targets"]["one"]["routed"][str(l)]) if x != e and (l, r) != (0, 896))
    held = seed_unit(v6, "refused", l, e, sorted({q / 256, kept / 256}), [("w2", q / 256)], also=[other])
    end, spec, out, plan, _ = solved(v6, monkeypatch, prior_seed=seed_of(v6, held), out="again")
    new = v6.output(end, "dsv41_select", "selection")
    assert all(t["routed"][str(l)][e] != q for t in new["targets"].values())
    assert new["wave1"]["refused_cells"] == old["wave1"]["refused_cells"] + 1
    box, = (s for s in v6.output(end, "dsv41_select", "wave")["seeds"] if s["sha256"] == held["sha256"])
    assert new["targets"]["one"]["routed"][str(l)][other] == kept and kept in box["expert_rates"][str(other)] and q not in box["expert_rates"].get(str(e), [])
    assert any(u.get("seed") == dict(path=held["path"], sha256=held["sha256"]) for u in plan["units"])
    assert D.accept_dsv41("dsv41_solve", spec, out, F.pact_campaign.main) == dict(solve=pin(out / "solve.json"))
    # A request with another seed, and the summary that agrees with it.
    other_seed = v6.policy["prior_seed"]
    drift = dict(spec, policy=dict(spec["policy"], prior_seed=other_seed))
    put(out / "solve.json", D.read(out / "solve.json") | dict(prior_seed=other_seed, policy_sha256=S.codec.sha256(drift["policy"])))
    for check in (lambda: S.check_probe_solve(drift, out, *D.open_pool(drift), F.pact_campaign.main),
                  lambda: D.accept_dsv41("dsv41_solve", drift, out, F.pact_campaign.main)):
        with pytest.raises(ValueError, match="another prior_seed"):
            check()


def test_a_refused_format_masks_only_its_own_codec_and_reads_markers_only_then(v6, monkeypatch):
    """2.5 bpw is column 3. It is MXL1 in this campaign."""
    price, read, real = pricer(v6), [], S.load_dsv41_json
    monkeypatch.setattr(S, "load_dsv41_json", lambda path, *a, **k: read.append(Path(path).name) or real(path, *a, **k))
    before = price()
    assert not any(map(MARKED.fullmatch, read))
    urtq1 = seed_unit(v6, "urtq1", 0, 2, [2.5], [("w1", 2.5)], family=FAMILY | {"640": "URTQ1"})
    assert masked(before, price(urtq1)) == [] and any(map(MARKED.fullmatch, read))
    assert masked(before, price(urtq1, seed_unit(v6, "mxl1", 0, 2, [2.5], [("w1", 2.5)]))) == [[0, 2, 3]]


def test_a_refusal_follows_the_precedence_of_the_seed_index(v6):
    price, winner = pricer(v6), {(0, 2, 256)}
    before = price()
    good, bad = seed_unit(v6, "admitted", 0, 2, [1]), seed_unit(v6, "refused", 0, 2, [1], [("w2", 1)])
    for units, lost in (((good, bad), []), ((bad, good), [[0, 2, 1]]), ((bad,), [[0, 2, 1]])):
        assert masked(before, price(*units)) == lost, units
        *_, index = S.index_prior_seed(seed_of(v6, *units), v6.capture["sha256"], v6.world.pins["source_tensors_sha256"], winner)
        assert (S._seeded(index, probe_plan(), 0, 2, 256) is None) is bool(lost)


def test_refusals_of_wave1_and_of_the_prior_seed_can_leave_no_rung(v6):
    """Wave 1 refused 1 bpw of expert 1 of layer 1."""
    price = pricer(v6)
    rest = [0.5, 1.5, 2.5, 3.5]
    most = seed_unit(v6, "most", 1, 1, rest[:3], [("w1", r) for r in rest[:3]])
    assert np.isfinite(price(most)[1, 1]).tolist() == [False, False, False, False, True]
    with pytest.raises(ValueError, match="an expert without a price"):
        price(most, seed_unit(v6, "last", 1, 1, rest[3:], [("w3", 3.5)]))


MARKER, RENDER = "e002-R256.json", "e002-R256.safetensors"


def tampered(v6, name, unit_change=None, marker_change=None):
    """The pin of a copy of the unit ``refused``, with changes to its marker of 1 bpw of expert 2 and then to its record."""
    here = v6.root / name
    shutil.copytree(v6.root / "refused", here)
    record = D.read(here / "unit.json")
    if marker_change:
        marker = D.read(here / MARKER)
        marker_change(marker)
        record["markers"][MARKER] = put(here / MARKER, marker)["sha256"]
    if unit_change:
        unit_change(record)
    return put(here / "unit.json", record)


NO_RENDER = (lambda r: r["files"].pop(RENDER), lambda m: m.update(files={RENDER: None}))
NO_MARKER_DIGEST = (lambda r: r["markers"].update({MARKER: None}), None)


def test_a_refused_cell_needs_the_marker_that_its_unit_pins(v6):
    price = pricer(v6)
    good = seed_unit(v6, "refused", 0, 2, [1], [("w2", 1)])
    assert np.isinf(price(good)[0, 2, 1])

    def row(m, role):
        return next(r for r in m["rows"] if r["leaf"] == leaf(0, 2, role))

    def every_format(fmt):
        return lambda m: [r.update(format=fmt) for r in m["rows"]]

    def admitted_twice(r):
        r["cells"].append([*next(c for c in r["cells"] if not c[2])[:2], True])

    wrong = []
    for i, (unit_change, marker_change, message) in enumerate((
            (None, lambda m: row(m, "w2").update(admitted=True), "differ from the cells of the unit"),
            (lambda r: r["cells"].pop(), None, "without its three projections"),
            (lambda r: r["cells"].append(["layers.0.ffn.experts.2.w1", 1.001, True]), None, "two rates have the marker"),
            (None, lambda m: row(m, "w1").update(format=urtq(0.5)), "differ from the cells of the unit"),
            (None, lambda m: m["rows"].pop(), "differ from the cells of the unit"),
            (None, lambda m: m["guard"].update(max_row_rel_frob=9.0), "another unit or guard"),
            (None, lambda m: m["bind"].update(unit="other"), "another unit or guard"),
            (lambda r: r["unit"].update(source_tensors_sha256="f" * 64), None, "does not name the source tensors"),
            (lambda r: r.update(markers={}), None, "markers differ"),
            (lambda r: r["cells"][0].__setitem__(2, 1), None, "without a guard verdict"),
            (lambda r: r["cells"][0].append(True), None, "without a guard verdict"),
            (admitted_twice, None, "occurs twice"),
            (*NO_RENDER, "no digest"),
            (*NO_MARKER_DIGEST, "no digest"),
            (None, every_format("URTQ1_KA1_MAAAA"), "no format of the rate"),
            (None, every_format("unknown"), "no format of the rate"),
            (lambda r: r["unit"].update(expert_ids=[0]), None, "does not have the expert"),
            (None, lambda m: row(m, "w2").update(rejected=[]), "contradictory guard verdict"))):
        try:
            price(tampered(v6, f"tampered{i}", unit_change, marker_change))
        except ValueError as e:
            if not re.search(message, str(e)):
                wrong.append((i, message, str(e)))
        else:
            wrong.append((i, message, "accepted"))
    assert not wrong


@pytest.mark.parametrize("changes", (NO_RENDER, NO_MARKER_DIGEST), ids=("render", "marker"))
def test_the_seed_index_needs_the_digests_of_a_marker_and_its_file(v6, changes):
    seed_unit(v6, "refused", 0, 2, [1])
    index = lambda unit: S.index_prior_seed(seed_of(v6, unit), v6.capture["sha256"], v6.world.pins["source_tensors_sha256"], {(0, 2, 256)})
    with pytest.raises(ValueError, match="no digest"):
        index(tampered(v6, "tampered", *changes))


def index_of(v6, unit):
    return S.index_prior_seed(seed_of(v6, unit), v6.capture["sha256"], v6.world.pins["source_tensors_sha256"], {(0, 2, 256)})


def test_a_record_cannot_admit_a_cell_that_its_marker_refused(v6):
    """Without a refused cell in the records, the prices read no marker. The seed index reads the marker of each winner."""
    end = v6.run("dsv41_select")
    assert end["reason"] == "VERIFIED", details(end)
    inputs = v6.output(end, "dsv41_select", "selection")["inputs"]
    seed_unit(v6, "refused", 0, 2, RATES, [("w2", r) for r in RATES])
    here = v6.root / "refused"
    record = D.read(here / "unit.json")
    for cell in record["cells"]:
        cell[2] = True
    unit = put(here / "unit.json", record)
    for read in (lambda: index_of(v6, unit), lambda: S.probe_select(dict(inputs, policy=dict(inputs["policy"], prior_seed=seed_of(v6, unit))))):
        with pytest.raises(ValueError, match="differ from the cells of the unit"):
            read()


@pytest.mark.parametrize("change,message", (
    (lambda r: r["markers"].pop(MARKER), "markers differ from the cells"), (lambda r: r["markers"].update({"e002-R512.json": "a" * 64}), "markers differ from the cells"),
    (lambda r: r.update(cells=[]), "without a guard verdict")), ids=("missing", "extra", "empty"))
def test_the_markers_of_a_seed_record_are_those_of_its_cells(v6, change, message):
    """All cells are admitted, so the prices read no marker."""
    price = pricer(v6)
    seed_unit(v6, "refused", 0, 2, [1])
    unit = tampered(v6, "tampered", change)
    for read in (lambda: price(unit), lambda: index_of(v6, unit)):
        with pytest.raises(ValueError, match=message):
            read()


def test_a_refusal_needs_measurements_that_reject_the_cell(v6):
    price = pricer(v6)
    seed_unit(v6, "refused", 0, 2, [1], [("w2", 1)])
    stale = tampered(v6, "stale", None, lambda m: [r["guard"].update(max_row_rel_frob=1.0) for r in m["rows"] if not r["admitted"]])
    with pytest.raises(ValueError, match="contradictory guard verdict"):
        price(stale)


def test_the_release_needs_one_seed_digest_in_the_policy_the_selection_and_the_pool(v6, monkeypatch):
    """The other seed gives the same prices. So only the digests can refuse it."""
    calls, real = [], S.probe_release_costs
    monkeypatch.setattr(S, "probe_release_costs", lambda *a: calls.append(a) or real(*a))
    _, spec, out, *_ = solved(v6, monkeypatch)
    plan, sha, root, prices, *rest = calls[0]
    good, _ = D.load_dsv41_json(**prices["selection"])
    other = seed_of(v6, seed_unit(v6, "spare", 0, 2, [1]))
    policy = dict(spec["policy"], prior_seed=other)
    swapped = dict(good, inputs=dict(good["inputs"], policy=dict(good["inputs"]["policy"], prior_seed=other)))
    assert good["prior_seed_sha256"] != other["sha256"]

    def checks(selection):
        drift = dict(spec, policy=policy, selection=put(v6.root / "swapped.json", selection))
        return (lambda: S.check_probe_solve(drift, out, *D.open_pool(drift), F.pact_campaign.main),
                lambda: D.accept_dsv41("dsv41_solve", drift, out, F.pact_campaign.main))

    with pytest.raises(ValueError, match="another prior_seed"):
        real(plan, sha, root, dict(prices, selection=put(v6.root / "swapped.json", swapped)), *rest)
    # With the digest of the other seed in the selection too, only the sealed pool keeps the first one.
    for selection in (swapped, dict(swapped, prior_seed_sha256=other["sha256"])):
        for check in checks(selection):
            with pytest.raises(ValueError, match="another prior_seed"):
                check()


# ---- the live pilots


def test_one_expert_with_two_rates_gets_two_passes():
    wave = S.build_probe_wave1_manifest({(0, 0, 640), (0, 0, 896), *((1, 2, q) for q in (128, 256, 384))}, probe_plan(), PACKER, {})
    plan = sparse.rebuild_probe_plan(probe_plan(), wave)
    passes = S.pilot_passes(plan, False)
    lattice = {n: (x.rates, x.families, x.hosts) for n, x in passes.items() if x.families}
    assert sorted(lattice) == ["L00-p1-mxl1-b000", "L00-p1-mxl1-b000-pass2"] and sorted(r for rates, *_ in lattice.values() for r in rates) == [2.5, 3.5]
    assert all(families == {str(int(256 * rates[0])): "MXL1"} and hosts == ("spark",) for rates, families, hosts in lattice.values())
    assert passes["L01-p1-urtq1-b000"].rates == [0.5, 1, 1.5] and passes["L01-p1-urtq1-b000"].hosts == ("spark", "celestia")  # Each projection has its own URTQ1 rate.
    assert [x.rates for x in S.pilot_passes(sparse.rebuild_probe_plan(probe_plan(), winner_manifest()), False).values()] == [[0.5, 1.5], [3.5]]


def test_campaign_runs_each_pass_of_a_small_unit(v6, monkeypatch):
    """Only one expert gets new MXL1 cells, at 2.5 and 3.5 bpw. Each pass runs one rate live on the same unit."""
    v6.extra.update({"mxl1": 1e6, (0, 0, 896): 1., (1, 0, 640): 1., (1, 0, 896): 1.})
    real = S.solve_probe_targets

    def both(*a):  # Each target takes one of the two rates.
        targets, winners = real(*a)
        return targets, winners | {(1, 0, 640), (1, 0, 896)}
    monkeypatch.setattr(S, "solve_probe_targets", both)
    end = v6.run()
    assert end["reason"] == "VERIFIED", details(end)
    live = {n: D.read(Path(D.read(a["pin"]["path"])["outputs"]["parity"]["path"])) for n, a in end["attempts"].items() if "parity[L01-p1-mxl1" in n}
    assert sorted(live) == ["dsv41_parity[L01-p1-mxl1-b000-pass2-spark]", "dsv41_parity[L01-p1-mxl1-b000-spark]"]
    assert sorted(d["live"]["moe"]["rates"] for d in live.values()) == [[2.5], [3.5]] and len({json.dumps(d["units"]) for d in live.values()}) == 1


@pytest.mark.parametrize("seeded", [False, True])
def test_b2_of_the_winners_needs_mxl1_parity_only_for_an_mxl1_cell(v6, seeded, monkeypatch, capsys):
    """The winners have no new MXL1 cell. A seeded one still needs the proof, and one pass on the seeded unit gives it."""
    v6.extra.update({"mxl1": 1e8} | ({(0, 0, 896): 1.} if seeded else {}))
    changes = dict(skip_refine_b2=False, b2=v6.world.tuning)
    end = v6.run(**changes)
    assert end["reason"] == "VERIFIED", details(end)
    depth, wave = (v6.output(end, n, r) for n, r in (("dsv41_depth_gate[refine]", "depth"), ("dsv41_select", "wave")))
    assert {u["codec"] for u in wave["units"]} == {"URTQ1"} and bool(wave["seeds"]) is seeded
    assert ("mxl1_b2" in depth) is seeded and [n for n in depth["parity"] if "-w0-" in n] == [f"{s['unit_id']}-spark" for s in wave["seeds"]]
    if seeded:
        real = S.pilot_passes
        monkeypatch.setattr(S, "pilot_passes", lambda plan, refine_b2: real(plan, False))
        end = v6.run(**changes, packer=dict(PACKER, setup_seconds=31))
        assert end["reason"] == "CONTRACT_FAILURE" and "pool lacks MXL1 bit parity" in "".join(capsys.readouterr())


def test_recipe_fails_closed(v6):
    family = lambda path, until: controller._family(path, until)
    for until in ("dsv41_b2", "dsv41_encode", "dsv41_depth_gate"):
        with pytest.raises(ValueError, match="a probe recipe needs"):
            family(v6.recipe(), until)
    with pytest.raises(ValueError, match="needs a b2 section"):
        family(v6.recipe(skip_refine_b2=False), "dsv41_solve")
    for change, message in ((dict(price=dict(alpha_mxl1=0)), "invalid probe price"), (dict(targets={}), "no target"), (dict(packer=dict(PACKER, max_unit_seconds=556)), "max_unit_seconds"),
                            (dict(probe=dict(urtq1=v6.policy["probe"]["urtq1"])), "needs urtq1 and mxl1"), (dict(other=1), "probe policy")):
        with pytest.raises(ValueError, match=message):
            family(v6.recipe(**change), "dsv41_solve")
    _, docs, build, *_ = family(v6.recipe(), "dsv41_solve")
    graph = lambda docs, out, until: build(docs, out, until, None, F.pact_campaign.main)
    with pytest.raises(ValueError, match="needs the campaign CLI"):
        build(docs, v6.root / "out", "dsv41_solve")
    assert family(v6.recipe(), None)[3] == "dsv41_solve"  # A probe recipe has no dsv41_b2 target.
    other = put(v6.root / "other.json", dict(v6.release["tp1"], roster_sha256="f" * 64))
    docs["probe"]["targets"]["one"]["plan_inputs"] = other
    with pytest.raises(ValueError, match="another checkpoint, roster or menu"):
        graph(docs, v6.root / "out", "dsv41_solve")
    docs["execution"]["memory_bounds"]["probe_mxl1"].pop("sparky")
    docs["probe"]["targets"]["one"] = docs["probe"]["targets"]["two"]
    with pytest.raises(ValueError, match="missing memory bounds for probe_mxl1"):
        graph(docs, v6.root / "out", "dsv41_solve")


# ---- the prior seed and the new work


def test_dense_prices_are_those_of_the_admitted_cells(v6):
    docs = controller._family(v6.recipe(), "dsv41_solve")[1]
    plan, (seed, _) = D.make_plan_for_spec(v6.world.pins["capture"], docs), S.read_prior_seed(v6.policy["prior_seed"], v6.capture["sha256"])
    dense = v6.wave1().dense
    assert urtq(3) not in dense[LOST[0]] and S.check_dense_prices(plan, dense, seed) is None
    for bad in (dense | {LOST[0]: dense[LOST[0]] | {urtq(3): 1.0}}, dense | {"head": {}}):
        with pytest.raises(ValueError, match="did not score the cells that the guard admitted"):
            S.check_dense_prices(plan, bad, seed)
    with pytest.raises(ValueError, match="another menu"):
        S.check_dense_prices(dict(plan, menus=dict(MENUS, attn=[3, 3.5])), dense, seed)


def probe_plan(**changes):
    encode = dict(menus=MENUS, experts=EXPERTS, o_groups=8, allow_v11=True, codec_family=dict(FAMILY), depth_layers=[0, 1]) | changes
    seeds = {n: dict(path=f"/seed/{n}", sha256=D.digest(n)) for n in ("head", "L00-dense", "L01-dense")}
    return sparse.make_probe_plan(dict(layers=LAYERS), encode, seeds, source_tensors_sha256="a" * 64)


def test_seed_cell_is_reused_only_in_its_own_codec(v6):
    """2.5 bpw is URTQ1 in the seed and MXL1 in this campaign. The rate is equal, and the render is not."""
    plan, winners = probe_plan(), {(0, 0, 640), (0, 0, 896), (0, 1, 896), (1, 2, 128), (1, 2, 384), (1, 3, 640), (1, 0, 128)}
    find = lambda ref, capture=v6.capture["sha256"]: S.index_prior_seed(ref, capture, v6.world.pins["source_tensors_sha256"], winners)
    _, sha, index = find(v6.policy["prior_seed"])
    assert sha == v6.policy["prior_seed"]["sha256"] and (leaf(0, 0, "w1"), urtq(2.5)) in index and (leaf(0, 0, "w1"), mixed(2.5)) not in index
    assert urtq(2.5) == "URTQ1_KA2_MAAAA" and mixed(2.5) == "MXL1_K4_10" and (leaf(0, 1, "w2"), "MXL1_K4_14") in index
    assert (leaf(0, 1, "w1"), urtq(2.5)) not in index  # No winner needs it, so its marker was not read.
    wave = S.build_probe_wave1_manifest(winners, plan, PACKER, index)
    seed, = wave["seeds"]
    assert seed["expert_rates"] == {"0": [896], "1": [896]} and seed["sha256"] == D.file_sha(v6.root / "waveb/unit.json")
    assert [(u["unit_id"], u["expert_rates"]) for u in wave["units"]] == [
        ("L00-p1-mxl1-b000", {"0": [640]}), ("L01-p1-mxl1-b000", {"3": [640]}), ("L01-p1-urtq1-b000", {"0": [128], "2": [128, 384]})]
    assert wave["units"][2]["predicted_seconds"] == 30 + 2 * 1.2 + 3 * 3.5  # Two Grams and three encodes.
    grown = sparse.rebuild_probe_plan(plan, wave)
    unit = next(u for u in grown["units"] if u["id"] == "L01-p1-urtq1-b000")
    assert D.cells(unit, grown) == {(leaf(1, e, r), q) for e, q in ((0, 0.5), (2, 0.5), (2, 1.5)) for r in S.ROLES}
    assert D.encode_resources(unit, grown)[0] == 43 and not D.uses_mxl1(grown, unit) and D.uses_mxl1(grown, grown["units"][-2])
    assert all("seed" in u for u in grown["units"][:3]) and {u["id"] for u in S.new_units(grown)} == {u["unit_id"] for u in wave["units"]}
    with pytest.raises(ValueError, match="another capture"):
        find(v6.policy["prior_seed"], "f" * 64)
    doc = D.read(v6.policy["prior_seed"]["path"])
    for change, message in ((dict(code_sha256=["f" * 64]), "another encoder, capture or job"), (dict(routed_units=doc["routed_units"] * 2), "one absolute path and one SHA-256")):
        with pytest.raises(ValueError, match=message):
            find(put(v6.root / "bad.json", doc | change))
    unit = D.read(v6.root / "waveb/unit.json")
    with pytest.raises(ValueError, match="another producer host"):  # Its environment names sparky.
        find(put(v6.root / "bad.json", doc | dict(routed_units=[put(v6.root / "waveb/other.json", unit | dict(host="celestia"))])))
    (v6.root / "waveb/e000-R896.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA-256"):
        find(v6.policy["prior_seed"])


def winner_manifest():
    return S.build_probe_wave1_manifest({(0, e, q) for e in range(4) for q in (128, 384)} | {(1, 0, 896)}, probe_plan(), dict(PACKER, max_experts_per_unit=2), {})


def test_units_split_by_time_and_by_experts():
    wave = winner_manifest()
    assert [(u["unit_id"], list(u["expert_rates"])) for u in wave["units"]] == [("L00-p1-urtq1-b000", ["0", "1"]), ("L00-p1-urtq1-b001", ["2", "3"]), ("L01-p1-mxl1-b000", ["0"])]
    tight = dict(PACKER, max_unit_seconds=30 + 1.2 + 2 * 3.5)
    assert [list(u["expert_rates"]) for u in S.build_probe_wave1_manifest({(0, e, q) for e in range(4) for q in (128, 384)}, probe_plan(), tight, {})["units"]] == [["0"], ["1"], ["2"], ["3"]]
    with pytest.raises(ValueError, match="exceeds the time"):
        S.build_probe_wave1_manifest({(0, 0, q) for q in (128, 256, 384)}, probe_plan(), tight, {})


@pytest.mark.parametrize("change,message", [
    (lambda w: w["units"][0]["expert_rates"].update({"2": [128]}), "wrong cost|duplicate winner"), (lambda w: w["units"][1]["expert_rates"]["2"].append(640), "one codec"),
    (lambda w: w["units"][0]["expert_rates"]["0"].reverse(), "increasing"), (lambda w: w["units"][2].update(codec="URTQ1"), "one codec"),
    (lambda w: w["units"][1].update(unit_id="L00-p1-urtq1-b002"), "packed unit ID"), (lambda w: w["units"][0].update(predicted_seconds=1.0), "wrong cost"),
    (lambda w: w["units"][0]["expert_rates"].update({"07": [128]}), "invalid expert_rates"), (lambda w: w["codec_family"].update({"128": "FP8"}), "codec_family"),
    (lambda w: w["seeds"].append(dict(unit_id="x", layer=1, expert_rates={"0": [896]}, path="/x", sha256="a" * 64)), "duplicate winner"),
    (lambda w: w["seeds"].append(dict(unit_id="x", layer=1, expert_rates={"1": [896]}, path="x", sha256="a" * 64)), "pinned unit record"),
    (lambda w: w["units"][0]["expert_rates"]["0"].append(512), "outside the menu"), (lambda w: w.update(wave=1), "invalid winner manifest"),
])
def test_winner_manifest_fails_closed(change, message):
    wave = winner_manifest()
    assert manifests.manifest_sha256(deepcopy(wave)) == manifests.manifest_sha256(wave)
    change(wave)
    with pytest.raises(ValueError, match=message):
        manifests.validate_winner_manifest(wave)


def test_forty_layers_give_eighty_probes_behind_one_barrier(tmp_path):
    world, nodes = make_world(tmp_path), {}
    docs = dict(pins=world.pins, runtime=world.runtime, execution=world.execution, capture=dict(generation_id="b" * 32), probe=dict(probe=PROBE, targets={}))
    plan = dict(probe_plan(), layers=40, experts=384)
    D._probe_nodes(docs, plan, lambda name, after, make, *a: nodes.update({name: (after, make, a)}), lambda *a: a, dict(capture={}), controller._fleet(docs), "a" * 64, None)
    names = [f"dsv41_probe[L{l:02d}-{s}]" for s in S.SLICES for l in range(40)]
    assert set(nodes) == {*names, "dsv41_probe", "dsv41_select"} and set(nodes["dsv41_select"][0]) == {"dsv41_capture", *names}
    spec = nodes["dsv41_probe[L39-mxl1]"][1]({})
    assert spec["unit"]["rates"] == [2.5, 3.5] and spec["unit"]["expert_ids"] == list(range(384)) and spec["op"] == "probe" and spec["code_sha256"] != D._producer(docs, plan, {}, "a" * 64)[2]
    assert set(nodes["dsv41_probe[L39-mxl1]"][2][0]) == {*SPARKS} and set(nodes["dsv41_probe[L00-urtq1]"][2][0]) == {*SPARKS, "celestia"}
    assert nodes["dsv41_probe[L39-mxl1]"][2][2] > nodes["dsv41_probe[L00-urtq1]"][2][2]  # The longer jobs go first, so the Sparks start with MXL1.


# ---- prices and bytes


def test_price_is_the_formula_of_the_pilot():
    """The loops repeat ``model.py`` of the probe pilot, whose prices had the lowest held-out B2."""
    rng, beta, prior = np.random.default_rng(3), 0.15, 200
    samples, loss = rng.integers(1, 9000, (2, 5)).astype(float), rng.random((2, 3, 5, 4))
    visits = rng.integers(0, 300, (2, 3, 5)).astype(float)
    fisher, width = rng.random((2, 3, 5)) * visits, (2304, 2304, 5120)
    samples[1, 3] = 0
    got = S.price_routed(samples, loss, fisher, visits, width, lattice=np.array([False, False, True, True]), routing_prior_beta=beta, fisher_prior_visits=prior, alpha_mxl1=1.25)
    for l, e, r in itertools.product(range(2), range(5), range(4)):
        total = 0.
        for p in range(3):
            mean = fisher[l, p].sum() / visits[l, p].sum()
            row = [(fisher[l, p, i] + prior * mean) / (visits[l, p, i] + prior) / width[p] * loss[l, p, i, r] for i in range(5)]
            error = row[e] if samples[l, e] else np.median([row[i] for i in range(5) if samples[l, i]])
            total += .5 * ((1 - beta) * samples[l, e] + beta * samples[l].mean()) * visits[l, p].sum() / samples[l].sum() * error
        assert got[l, e, r] == pytest.approx(total * (1.25 if r > 1 else 1), rel=1e-12)


def test_price_digests_compare_the_cells_of_one_family():
    """In Wave B, no w1 or w3 price of celestia had the bits of a Spark. The two Sparks always agreed, and all hosts had the same counts."""
    row, fleet = dict(leaf=leaf(0, 1, "w1"), samples=7, price_sha256="a" * 64, floored_rows=0, host="sparky"), dict(sparky="spark", sparklina="spark", celestia="celestia")
    seen, other = RoutedInputs(fleet), dict(host="celestia", price_sha256="b" * 64)
    assert seen.consistent(row) and seen.consistent(row | other) and seen.consistent(row | dict(host="sparklina"))
    for bad in (dict(price_sha256="b" * 64), dict(host="sparklina", price_sha256="b" * 64), dict(host="sparklina", floored_rows=1), dict(host="celestia"), other | dict(floored_rows=100),
                other | dict(samples=8), dict(host="celestia", price_sha256=None), dict(host="typo"), dict(host=None), dict(leaf=leaf(0, 1, "w2"), host="sparklina", samples=8)):
        assert not seen.consistent(row | bad), bad
    for bad in (dict(floored_rows=1), dict(price_sha256=None)):  # The first cell of a second family has the counts of the first one.
        seen = RoutedInputs(fleet)
        assert seen.consistent(row) and not seen.consistent(row | other | bad)
    alone = RoutedInputs()  # A pool without a pinned fleet has one family.
    assert alone.consistent(row) and not alone.consistent(row | other)


def test_expert_factor_shrinks_to_one_and_uses_only_shared_rungs(v6):
    ratio, n = np.array([[2., 2., np.nan], [4., np.nan, np.nan], [np.nan] * 3]), np.array([10., 30., 50.])
    assert S.expert_factor(ratio, n).tolist() == pytest.approx([2 ** (10 / 40), 4 ** (30 / 60), 1.])
    assert S.expert_factor(np.array([[np.nan], [np.nan], [1.5]]), np.array([0., 0., 5.])).tolist() == pytest.approx([1, 1, 1.5])  # The median exposure is zero.
    wave1 = v6.wave1()
    assert [RATES[i] for i in wave1.columns] == [0.5, 1, 1.5]  # The URTQ1 cell at 2.5 bpw is not the MXL1 cell at that rate.
    assert np.isnan(wave1.joint[1, 1]).tolist() == [False, True, False] and wave1.joint[0, 0, 1] == pytest.approx(3 * 1000 * .25 * 1.5)
    assert wave1.dense["head"] == {urtq(6): pytest.approx(200 * 4. ** -6 * 1.5)} and wave1.targets == 120 and wave1.shards == 2


def test_expert_factor_keeps_an_outlier_and_is_symmetric_and_positive():
    """Layer 37, expert 290 of DSV4.1: a linear mean with a prior of the median visits gave 0.729 for a measured ratio of 5e-5."""
    outlier = S.expert_factor(np.array([[5e-5], [1.], [1.]]), np.array([3375., 9078., 9078.]))[0]
    assert outlier == pytest.approx(5e-5 ** (3375 / 3675)) and outlier < .001
    ratio, n = np.array([[5e-5, 3., np.nan], [40., .5, 2.], [1e3, 1e3, 1e3]]), np.array([7., 400., 9000.])
    assert (S.expert_factor(ratio, n) * S.expert_factor(1 / ratio, n)).tolist() == pytest.approx([1, 1, 1])
    odd = np.array([[0., np.nan, np.inf], [-1., -np.inf, np.nan], [1e-300, 2., 0.]])
    for visits in (n, np.zeros(3)):
        factor = S.expert_factor(odd, visits)
        assert np.isfinite(factor).all() and (factor > 0).all() and factor[:2].tolist() == [1, 1]


def test_expert_factor_has_the_bits_of_a_50_digit_reference():
    """The routed prices have a digest, so each factor must be the correctly rounded value, which does not depend on the CPU (#6664)."""
    nan = np.nan
    ratio = np.array([[[5e-5, 5e-5, 5e-5], [200., 200., 200.], [nan, 0., 1.7]], [[5e-5, 200., 0.3], [nan, nan, 0.], [0.9137, 1.0421, nan]]])
    n = np.array([[3375., 9078., 7.], [401., 500., 0.]])
    want = np.ones(n.shape)
    with localcontext() as ctx:
        ctx.prec = 50
        for idx in np.ndindex(n.shape):
            vals = [Decimal.from_float(float(x)) for x in ratio[idx] if np.isfinite(x) and x > 0]
            if vals and n[idx]:
                visits = Decimal.from_float(float(n[idx]))
                want[idx] = float((math.prod(vals).ln() / len(vals) * visits / (visits + 300)).exp())  # median(n) is above the cap of 300.
    assert S.expert_factor(ratio, n).tobytes() == want.tobytes()
    assert S.expert_factor(ratio[0], n[0]).tobytes() == want[0].tobytes()  # One layer: n has one dimension.


def problem(rng, ranks, layers=2, experts=3, rungs=4, blocks=2):
    size = np.sort(rng.integers(20, 400, (layers, experts, rungs, 1)), 2) + rng.integers(0, 9, (layers, experts, rungs, ranks))
    dense = np.sort(rng.integers(50, 300, (blocks, 2, 1)), 1) + rng.integers(0, 9, (blocks, 2, ranks))
    loss = -np.sort(-rng.random((layers, experts, rungs)), 2)
    loss[0, 1, 0] = np.inf
    low, high = size[:, :, 1].sum((0, 1)) + dense[:, 0].sum(0), size[:, :, -1].sum((0, 1)) + dense[:, 1].sum(0)
    room = (low + (high - low) * rng.uniform(.2, .8)).astype(np.int64) + 100
    return S.Problem(loss, size.astype(np.int64), np.array([False, False, True, True]), -np.sort(-rng.random((blocks, 2)), 1), dense.astype(np.int64), 40, room)


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("seed", range(6))
def test_allocation_equals_the_best_of_all_choices(seed, ranks):
    q = problem(np.random.default_rng(seed), ranks)
    best = math.inf
    for choice in itertools.product(range(4), repeat=6):
        routed = np.array(choice).reshape(2, 3)
        for d in itertools.product(range(2), repeat=2):
            if (q.used(routed, np.array(d)) <= q.room).all():
                best = min(best, q.total(routed, np.array(d)))
    routed, dense, certificate = S.allocate_winners(q)
    assert (q.used(routed, dense) <= q.room).all() and q.total(routed, dense) == certificate["loss"] == best and certificate["optimal"]
    assert certificate["lagrange_bound"] <= best * (1 + 1e-12) and certificate["relative_gap"] == 0
    with pytest.raises(ValueError, match="exceed the byte cap"):
        S.allocate_winners(S.Problem(**vars(q) | dict(room=q.room * 0 + 100)))


def test_codec_map_is_charged_once_for_each_layer():
    q = problem(np.random.default_rng(1), 1)
    dense, fee = np.zeros(2, dtype=int), lambda *rows: int(q.used(np.array(rows), dense)[0] - np.take_along_axis(q.size, np.array(rows)[..., None, None], 2).sum() - q.dense_size[:, 0].sum())
    assert [fee([1, 1, 1], [2, 3, 2]), fee([0, 1, 2], [1, 1, 1]), fee([0, 3, 2], [3, 1, 1])] == [80, 120, 160]


@pytest.mark.parametrize("topology", ["tp1", "tp2"])
def test_routed_bytes_have_the_table_of_each_codec(v6, topology):
    from prismaquant.mxl1 import linear_bytes, plane_info

    release, plan, ranks = v6.release[topology], probe_plan(), 1 if topology == "tp1" else 2
    shapes = [v6.shapes[leaf(0, 0, r)] for r in S.ROLES]
    planes = {(l, e): [plane_info(lab.single(n, k), k, n) for n, k in shapes] for l in range(LAYERS) for e in range(EXPERTS)}
    got = S.routed_bytes(release, plan, planes)
    assert got.shape == (LAYERS, EXPERTS, 5, ranks) and (got == got[:1, :1]).all()
    halves = [(k // (ranks if r == "w2" else 1), n // (1 if r == "w2" else ranks)) for r, (n, k) in zip(S.ROLES, shapes)]
    assert got[0, 0, 1].tolist() == [148 + sum(slot(k * n // 8) + slot(2 * k) + slot(2 * n) for k, n in halves)] * ranks
    assert got[0, 0, 1, 0] - 148 > sum(k * n // 8 + 2 * k + 2 * n for k, n in halves)  # These shapes need padding
    assert got[0, 0, 4].tolist() == [192 + sum(linear_bytes(k, n, 3.5, span=1, exceptions=0).routed_bytes for k, n in halves)] * ranks


SMALL = {leaf(l, 0, r): (128, 64) if r == "w2" else (64, 128) for l in range(LAYERS) for r in S.ROLES}  # Both halves of a TP2 split need whole blocks.


def test_probe_documents_must_cover_the_menu(tmp_path):
    plan, settings, refs = probe_plan(), dict(urtq1=dict(blocks=4), mxl1=dict(blocks=8)), {}
    for l, part in itertools.product(range(LAYERS), S.SLICES):
        spec = dict(unit=dict(layer=l, expert_ids=list(range(EXPERTS)), rates=S.codec_rates(plan, part)), codec=part, settings=settings[part], capture=dict(sha256="c" * 64), code_sha256="d" * 64,
                    budget=D.booking(True, **bounds(9, 17)))
        lab.fake_probe(spec, tmp_path / f"L{l}{part}", dict(WSC_HOST="sparky", WSC_JOB="1"), shapes=SMALL)
        refs[f"L{l:02d}-{part}"] = pin(tmp_path / f"L{l}{part}/probe.json")
    samples, loss, planes, shapes = S.read_probes(refs, plan, settings, "c" * 64, "d" * 64)
    assert samples.tolist() == [[100, 100, 0, 0]] * 2 and loss.shape == (2, 3, 4, 5) and loss[0, 0, 0].tolist() == [4. ** -r for r in RATES]
    assert len(planes) == 8 and "plane_bytes" not in planes[0, 0][0] and shapes["w2"] == [128, 64]
    with pytest.raises(ValueError, match="each layer and codec"):
        S.read_probes({k: v for k, v in refs.items() if k != "L01-mxl1"}, plan, settings, "c" * 64, "d" * 64)
    with pytest.raises(ValueError, match="another capture_manifest_sha256"):
        S.read_probes(refs, plan, settings, "b" * 64, "d" * 64)
    doc = D.read(refs["L01-mxl1"]["path"])
    doc["experts"]["2"]["samples"] = 7
    with pytest.raises(ValueError, match="saw other inputs"):
        S.read_probes(refs | {"L01-mxl1": put(tmp_path / "other.json", doc)}, plan, settings, "c" * 64, "d" * 64)
    assert list(S.file_pins(dict(a=[refs["L00-mxl1"], 3], b=dict(c=refs["L01-mxl1"], path="x")))) == [refs["L00-mxl1"], refs["L01-mxl1"]]


def test_probe_acceptance_allows_only_its_document(tmp_path):
    unit = dict(id="L00-mxl1", kind="experts", layer=0, expert_ids=[0, 1], rates=[2.5, 3.5])
    budget, pins = D.booking(True, **bounds(9, 19)), dict(image_id="image", wheel_sha256="a" * 64)
    spec = dict(op="probe", unit=unit, codec="mxl1", settings=dict(blocks=8), capture=dict(root="/c", sha256="c" * 64), code_sha256="d" * 64, budget=budget, host=dict(name="sparky"),
                host_pins=dict(spark=pins), policy=dict(sparky=dict(kind="spark")))
    lab.fake_probe(spec, tmp_path, dict(WSC_HOST="sparky", WSC_JOB="1", WSC_IMAGE_ID="image", WSC_WHEEL_SHA="a" * 64), shapes=SMALL)
    assert D.accept_dsv41("dsv41_probe", spec, tmp_path) == dict(probe=pin(tmp_path / "probe.json"))
    for change, message in ((dict(code_sha256="e" * 64), "another code_sha256"), (dict(host_pins=dict(spark=dict(pins, image_id="x"))), "another capture, image or wheel"),
                            (dict(host=dict(name="sparklina")), "another encode host"), (dict(budget=D.booking(True, **bounds(9, 18))), "another attempt budget")):
        with pytest.raises(ValueError, match=message):
            D.accept_dsv41("dsv41_probe", spec | change, tmp_path)
    (tmp_path / "e000-R640.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError, match="stores no tensor"):
        D.accept_dsv41("dsv41_probe", spec, tmp_path)
    (tmp_path / "e000-R640.safetensors").rename(tmp_path / "notes.txt")
    with pytest.raises(ValueError, match="one document"):
        D.accept_dsv41("dsv41_probe", spec, tmp_path)


def test_wave1_requires_exact_admitted_render_set_and_dense_contributions(v6):
    # A unit with a refused cell elsewhere must still bind every file that holds admitted cells.
    name = "L01-dense"
    unit_dir = v6.root / "pool" / name
    unit = D.read(unit_dir / "COMPLETE.json")
    assert unit["rejected"] >= 1
    admitted_mark = next(m for m in unit["markers"] if all(r["admitted"] for r in D.read(unit_dir / m)["rows"]))
    admitted_file = f"{name}/{Path(admitted_mark).with_suffix('.safetensors').name}"
    manifest_path = v6.root / "prior/B2_MANIFEST.json"
    orig_manifest = D.read(manifest_path)
    orig_receipts = {n: (manifest_path.parent / "receipts" / f"{n}.json").read_bytes() for n in orig_manifest["receipts"]}
    try:
        m = deepcopy(orig_manifest)
        for n in m["receipts"]:
            q = manifest_path.parent / "receipts" / f"{n}.json"
            doc = D.read(q)
            assert doc["renders"].pop(admitted_file) == unit["files"][Path(admitted_file).name]["tensors_sha256"]
            m["receipts"][n] = put(q, doc)["sha256"]
        with pytest.raises(ValueError, match="scored other bytes"):
            v6.wave1(put(manifest_path, m))

        for n, raw in orig_receipts.items():
            (manifest_path.parent / "receipts" / f"{n}.json").write_bytes(raw)
        m = deepcopy(orig_manifest)
        dense_leaf = "layers.1.ffn.shared_experts.w1"
        for n in m["receipts"]:
            q = manifest_path.parent / "receipts" / f"{n}.json"
            doc = D.read(q)
            doc["contributing"][dense_leaf] = 0
            doc["b2"][dense_leaf] = dict.fromkeys(doc["b2"][dense_leaf], 0.0)
            m["receipts"][n] = put(q, doc)["sha256"]
        with pytest.raises(ValueError, match="dense unit without a contribution"):
            v6.wave1(put(manifest_path, m))
    finally:
        for n, raw in orig_receipts.items():
            (manifest_path.parent / "receipts" / f"{n}.json").write_bytes(raw)
        put(manifest_path, orig_manifest)


def test_post_calibration_routing_prior_beta_is_not_canceled_by_wave1_factor(v6):
    """Wave 1 factor calibrates against raw capture visits (beta=0), so changing beta scales prices by exact planned exposure."""
    end = v6.run("dsv41_select")
    assert end["reason"] == "VERIFIED", details(end)
    inputs = v6.output(end, "dsv41_select", "selection")["inputs"]
    plan = D.load_dsv41_json(**inputs["plan"])[0]
    with_beta = lambda beta: S.price_from_probes(
        dict(inputs, policy=dict(inputs["policy"], price=dict(inputs["policy"]["price"], routing_prior_beta=beta, flip_mu=0.0))), plan)
    p15, p25 = with_beta(0.15), with_beta(0.25)
    assert p25.factor.tobytes() == p15.factor.tobytes()
    samples = np.asarray(SAMPLES, dtype=float)
    planned15 = 0.85 * samples + 0.15 * samples.mean(1, keepdims=True)
    planned25 = 0.75 * samples + 0.25 * samples.mean(1, keepdims=True)
    finite = np.isfinite(p15.routed)
    assert np.array_equal(finite, np.isfinite(p25.routed))
    # Layer 0 expert 2 is rare (40 vs mean 200): planned grows 64 -> 80 (exact 1.25x), NOT canceled by Wave 1 factor.
    assert (p25.routed[0, 2, 0] / p15.routed[0, 2, 0]) == pytest.approx(80.0 / 64.0, rel=1e-12)
    # Layer 0 expert 3 is unseen (samples=0, wave1.visits=0): factor is 1.0 and planned grows 30 -> 50 (exact 5/3x).
    assert p15.factor[0, 3] == 1.0 and (p25.routed[0, 3, 0] / p15.routed[0, 3, 0]) == pytest.approx(5.0 / 3.0, rel=1e-12)
    expected_ratio = np.broadcast_to((planned25 / planned15)[..., None], p15.routed.shape)
    assert np.allclose(p25.routed[finite] / p15.routed[finite], expected_ratio[finite], rtol=1e-12, atol=0.0)


def test_flip_mu_rate_distortion_is_bit_exact_and_empirical_for_mxl1():
    """Rate-distortion curve matches 50-digit Decimal bit-for-bit, and MXL1 scales from empirical seen-expert probe ratios."""
    with localcontext() as ctx:
        ctx.prec = 50
        for r in (0.5, 1, 1.25, 1.5, 1.75, 2, 2.5, 3.5, 6):
            dr = Decimal.from_float(float(r))
            want = float((Decimal("1.145") if dr <= 1 else Decimal("1.17")) * (Decimal(4) ** (-dr)))
            assert np.float64(S._exact_rate_distortion(r)).tobytes() == np.float64(want).tobytes()
    menu = [0.5, 1.5, 2.5, 3.5]
    lattice = np.array([False, False, True, True])
    samples = np.array([[100.0, 50.0, 0.0]])  # Expert 2 is unseen and must not contaminate the MXL1 median ratio.
    loss = np.ones((1, 3, 3, 4), dtype=np.float64)
    loss[:, :, :2, 1] = 2.0
    # 6 distinct seen ratios: median is (0.10 + 0.12) / 2 = 0.11; including 3 unseen 1e9 ratios would shift median to 0.20.
    loss[0, :, :2, 2] = 2.0 * np.array([[0.05, 0.12], [0.08, 0.20], [0.10, 0.25]])
    # 6 distinct seen ratios: median is (0.02 + 0.03) / 2 = 0.025; including 3 unseen 1e9 ratios would shift median to 0.04.
    loss[0, :, :2, 3] = 2.0 * np.array([[0.01, 0.03], [0.015, 0.04], [0.02, 0.05]])
    loss[:, :, 2, :] = [1.0, 1.0, 1e9, 1e9]
    rd = S._routed_rate_distortion(menu, lattice, loss, samples)
    assert rd[0] == S._exact_rate_distortion(0.5) and rd[1] == S._exact_rate_distortion(1.5)
    assert rd[2] == pytest.approx(0.11 * rd[1], rel=1e-15) and rd[3] == pytest.approx(0.025 * rd[1], rel=1e-15)
    # Zero anchor loss on all seen experts falls back to the exact parametric rate-distortion curve.
    zero_anchor = loss.copy()
    zero_anchor[:, :, :2, 1] = 0.0
    rd_fallback = S._routed_rate_distortion(menu, lattice, zero_anchor, samples)
    assert rd_fallback[2] == S._exact_rate_distortion(2.5) and rd_fallback[3] == S._exact_rate_distortion(3.5)
    assert S._format_rate_distortion("BF16") == 0.0 and S._format_rate_distortion("PASSTHROUGH") == 0.0
    assert S._format_rate_distortion(urtq(3.5)) == S._exact_rate_distortion(3.5)
    assert S._format_rate_distortion(mixed(3.5)) == S._exact_rate_distortion(3.5)
    for bad in ("FP8_E4M3", "BOGUS"):
        with pytest.raises(ValueError, match="unsupported dense format"):
            S._format_rate_distortion(bad)


def _add_dense_fisher_visits(root, dense_visits_by_layer):
    """Add dense leaf visit records to the capture Fisher files and return the new capture manifest SHA-256."""
    manifest = D.read(root / "CAPTURE_MANIFEST.json")
    for part in (p for p in manifest["parts"] if p.startswith("fisher_")):
        done = D.read(root / part / "COMPLETE.json")
        for l in range(*done["layers"]):
            fjson = root / part / f"fisher_{l:02d}.json"
            doc = D.read(fjson)
            for leaf_name, entry in dense_visits_by_layer[l].items():
                doc["leaves"][leaf_name] = entry if isinstance(entry, dict) else dict(visits=entry)
            done["markers"][f"fisher_{l:02d}.json"] = put(fjson, doc)["sha256"]
        manifest["parts"][part] = put(root / part / "COMPLETE.json", done)["sha256"]
    return put(root / "CAPTURE_MANIFEST.json", manifest)["sha256"]


def test_flip_mu_validation_dense_symmetry_and_end_to_end_replay(tmp_path, monkeypatch, reader):
    """flip_mu fails closed without dense Fisher visits or on invalid policy values, applies exact symmetric penalties, and replays cleanly."""
    with monkeypatch.context() as mp:
        v6 = _make_v6(tmp_path / "routed_case", mp, reader)
        for bad in (-0.1, True, "1.0"):
            with pytest.raises(ValueError, match="invalid probe price"):
                controller._family(v6.recipe(price=dict(flip_mu=bad)), "dsv41_solve")
        for nonfinite in (float("nan"), float("inf")):
            doc = deepcopy(v6.policy) | dict(price=dict(flip_mu=nonfinite))
            with mp.context() as inner:
                inner.setattr(S, "load_dsv41_json", lambda *a, **k: (doc, "0" * 64))
                with pytest.raises(ValueError, match="invalid probe price"):
                    S.read_probe_policy(dict(path=str(v6.root / "p.json"), sha256="0" * 64), lambda ref, *a: ref)
        bad_targets = deepcopy(v6.policy["targets"])
        bad_targets["one"]["solve"]["flip_mu"] = 1.0
        with pytest.raises(ValueError, match="set flip_mu in policy price"):
            controller._family(v6.recipe(targets=bad_targets), "dsv41_solve")

        # Routed-only capture Fisher fails closed for flip_mu > 0, and price_from_probes validates flip_mu standalone.
        first = v6.run("dsv41_select")
        assert first["reason"] == "VERIFIED", details(first)
        inputs = v6.output(first, "dsv41_select", "selection")["inputs"]
        plan = D.load_dsv41_json(**inputs["plan"])[0]
        for bad in (-0.5, True, float("nan")):
            with pytest.raises(ValueError, match="invalid probe price"):
                S.price_from_probes(dict(inputs, policy=dict(inputs["policy"], price=dict(inputs["policy"]["price"], flip_mu=bad))), plan)
        with pytest.raises(ValueError, match="dense leaf visits in capture Fisher"):
            S.price_from_probes(dict(inputs, policy=dict(inputs["policy"], price=dict(inputs["policy"]["price"], flip_mu=2.0))), plan)

        # Malformed dense and routed Fisher visit counts fail closed (strict int validation, no bool/float coercion).
        for bad_dense, match in (
            ({0: {"layers.0.attn.wq_a": True}, 1: {"layers.1.attn.wq_a": 20}}, "positive integer"),
            ({0: {"layers.0.attn.wq_a": 20.0}, 1: {"layers.1.attn.wq_a": 20}}, "positive integer"),
            ({0: {"layers.0.attn.wq_a": {}}, 1: {"layers.1.attn.wq_a": 20}}, "positive integer"),
            ({0: {"layers.0.attn.wq_a": 20, "layers.0.attn.wk_a": 21}, 1: {"layers.1.attn.wq_a": 20}}, "share one visit count"),
        ):
            bad_sha = _add_dense_fisher_visits(v6.root / "capture", bad_dense)
            with pytest.raises(ValueError, match=match):
                S._read_fisher_with_active(dict(v6.capture, sha256=bad_sha), plan)
        for bad_routed in (True, -1):
            bad_sha = _add_dense_fisher_visits(v6.root / "capture", {
                0: {"layers.0.attn.wq_a": 20, "layers.0.attn.wk_a": 20, leaf(0, 0, "w1"): bad_routed},
                1: {"layers.1.attn.wq_a": 20},
            })
            with pytest.raises(ValueError, match="non-negative integer"):
                S._read_fisher_with_active(dict(v6.capture, sha256=bad_sha), plan)

    # Consistent dense visits (20 per layer) yield exact active_experts = ((85/20) + (72/20)) / 2 = 157/40 = 3.925.
    with monkeypatch.context() as mp:
        v6_dense = _make_v6(
            tmp_path / "dense_case",
            mp,
            reader,
            dense_visits={
                0: {"layers.0.attn.wq_a": 20, "layers.0.ffn.shared_experts.w1": 20},
                1: {"layers.1.attn.wq_a": 20, "layers.1.ffn.shared_experts.w1": 20},
            },
        )

        # Run full end-to-end campaign with flip_mu=4.0 and verify exact routed + dense penalty formulas, objective decomposition, and replay digests.
        calls, real_costs = [], S.probe_release_costs
        mp.setattr(S, "probe_release_costs", lambda *a: calls.append(real_costs(*a)) or calls[-1])
        end, spec, out, _, _ = solved(v6_dense, mp, price=dict(flip_mu=4.0), out="with_flip_mu")
        assert end["reason"] == "VERIFIED", details(end)
        assert D.accept_dsv41("dsv41_solve", spec, out, F.pact_campaign.main) == dict(solve=pin(out / "solve.json"))
        assert calls and all(c["probe_evidence"]["flip_mu"] == 4.0 for c in calls)

        sel_doc = v6_dense.output(end, "dsv41_select", "selection")
        sel_inputs = sel_doc["inputs"]
        sel_plan = D.load_dsv41_json(**sel_inputs["plan"])[0]
        p0 = S.price_from_probes(dict(sel_inputs, policy=dict(sel_inputs["policy"], price=dict(sel_inputs["policy"]["price"], flip_mu=0.0))), sel_plan)
        p4 = S.price_from_probes(sel_inputs, sel_plan)
        expert_params = sum(int(p4.shapes[r][0]) * int(p4.shapes[r][1]) for r in S.ROLES)
        expected_active_params = float(LAYERS * expert_params * 157 / 40)
        assert p4.routed_active_params == pytest.approx(expected_active_params, rel=1e-15)

        # Check exact routed delta = 4.0 * exposure * rd on every finite cell, and exact dense delta on every dense block option.
        samples = np.asarray(SAMPLES, dtype=np.int64)
        planned = 0.85 * samples + 0.15 * samples.mean(1, keepdims=True)
        exposure = planned / samples.sum(1, keepdims=True) / LAYERS
        _, loss, _, _ = S.read_probes(sel_inputs["probes"], sel_plan, sel_inputs["policy"]["probe"], v6_dense.capture["sha256"], sel_inputs["probe_code_sha256"])
        lattice = np.array([FAMILY[str(int(256 * r))] == "MXL1" for r in RATES])
        rd = S._routed_rate_distortion(RATES, lattice, loss, samples)
        finite = np.isfinite(p0.routed)
        assert np.allclose(p4.routed[finite] - p0.routed[finite], ((4.0 * exposure)[..., None] * rd[None, None, :])[finite], rtol=1e-12, atol=0.0)
        assert np.array_equal(np.isinf(p0.routed), np.isinf(p4.routed))

        q0, menus0 = S.make_problem(p0, sel_plan, v6_dense.release["tp1"], v6_dense.policy["targets"]["one"]["cap_bytes"])
        q4, menus4 = S.make_problem(p4, sel_plan, v6_dense.release["tp1"], v6_dense.policy["targets"]["one"]["cap_bytes"])
        assert menus0 == menus4
        units = v6_dense.release["tp1"]["units"]
        for i, menu in enumerate(menus0):
            for j, assignment in enumerate(menu):
                expected_pen = sum(
                    4.0 * (units[n]["out_features"] * units[n]["in_features"] / expected_active_params) * S._format_rate_distortion(fmt)
                    for n, fmt in assignment.items()
                )
                assert (q4.dense_loss[i, j] - q0.dense_loss[i, j]) == pytest.approx(expected_pen, rel=1e-12, abs=1e-15)

        # Verify unregularized predicted_kl, separate flip_penalty and objective in selection.json and solve.json, plus exact release per_unit costs.
        sel_one = sel_doc["targets"]["one"]
        solve_doc = D.read(out / "solve.json")
        solve_one = solve_doc["targets"]["one"]
        rungs = S.menu_rungs(sel_plan)
        want_unreg = math.fsum([
            *(float(p0.routed[l, e, rungs.index(q256)]) for l in range(LAYERS) for e, q256 in enumerate(sel_one["routed"][str(l)])),
            *(p0.wave1.dense["head" if n == "lm_head" else n][fmt] for n, fmt in sel_one["dense"].items()),
        ])
        want_pen = math.fsum([
            *(float(4.0 * exposure[l, e] * rd[rungs.index(q256)]) for l in range(LAYERS) for e, q256 in enumerate(sel_one["routed"][str(l)])),
            *(4.0 * (units[n]["out_features"] * units[n]["in_features"] / expected_active_params) * S._format_rate_distortion(fmt)
              for n, fmt in sel_one["dense"].items()),
        ])
        assert sel_one["predicted_kl"] == pytest.approx(want_unreg, rel=1e-12)
        assert sel_one["flip_penalty"] == pytest.approx(want_pen, rel=1e-12)
        assert sel_one["objective"] == sel_one["certificate"]["loss"]
        assert sel_one["predicted_kl"] < sel_one["objective"]
        assert sel_one["predicted_kl"] + sel_one["flip_penalty"] == pytest.approx(sel_one["objective"], rel=1e-12)
        assert (solve_one["predicted_kl"], solve_one["flip_penalty"], solve_one["objective"]) == (
            sel_one["predicted_kl"], sel_one["flip_penalty"], sel_one["objective"]
        )

        # Verify release-cost oracle for target "one" matches independently computed winning-cell costs on routed and dense leaves.
        one_costs = next(c for c in calls if c["probe_evidence"]["target"] == "one")
        for l in range(LAYERS):
            for e, q256 in enumerate(sel_one["routed"][str(l)]):
                fmt = mixed(sparse.rate(q256))
                col = rungs.index(q256)
                assert one_costs["per_unit"][leaf(l, e, "w1")][fmt]["b2"] == 0.0
                assert one_costs["per_unit"][leaf(l, e, "w3")][fmt]["b2"] == 0.0
                assert one_costs["per_unit"][leaf(l, e, "w2")][fmt]["b2"] == pytest.approx(
                    float(p0.routed[l, e, col] + 4.0 * exposure[l, e] * rd[col]), rel=1e-12
                )
        for n, fmt in sel_one["dense"].items():
            dense_key = "head" if n == "lm_head" else n
            expected_dense_b2 = p0.wave1.dense[dense_key][fmt] + 4.0 * (
                units[n]["out_features"] * units[n]["in_features"] / expected_active_params
            ) * S._format_rate_distortion(fmt)
            assert one_costs["per_unit"][n][fmt]["b2"] == pytest.approx(expected_dense_b2, rel=1e-12)

        # Release verifier binds the complete pricing policy: changing outer policy flip_mu (even with a regenerated solve.json) fails closed.
        drifted_policy = deepcopy(spec["policy"])
        drifted_policy["price"]["flip_mu"] = 0.0
        drifted_spec = dict(spec, policy=drifted_policy)
        drifted_out = tmp_path / "drifted_solve_out"
        shutil.copytree(out, drifted_out)
        drifted_solve = deepcopy(solve_doc)
        drifted_solve["policy_sha256"] = S.codec.sha256(drifted_policy)
        (drifted_out / "solve.json").write_bytes(D.encode_dsv41_json(drifted_solve))
        with pytest.raises(ValueError, match="another policy than the solve request"):
            S.check_probe_solve(drifted_spec, drifted_out, *D.open_pool(drifted_spec), F.pact_campaign.main)
        with pytest.raises(ValueError, match="another policy than the solve request"):
            D.accept_dsv41("dsv41_solve", drifted_spec, drifted_out, F.pact_campaign.main)

        # Export preserves active probe_evidence.flip_mu in export.json["conditions"].
        export_mu4 = tmp_path / "export_mu4"
        export_mu4.mkdir()
        pqx_export.export_pqx_arm(
            dict(
                lane="pqx",
                solved=solve_one["solved"],
                approved_solve_sha256=solve_one["solved"]["sha256"],
                arm=solve_one["arm"],
                pool=str(Path(solve_doc["pool"]["path"]).parent),
                source_sha256=v6_dense.policy["source_sha256"],
                experiment=True,
                workers=1,
            ),
            tmp_path,
            export_mu4,
        )
        assert D.read(export_mu4 / "export.json")["conditions"]["flip_mu"] == 4.0

        # When flip_mu == 0.0, selection/solve keep the unregularized schema and export omits flip_mu from conditions.
        end0, _, out0, _, _ = solved(v6_dense, mp, price=dict(flip_mu=0.0), out="zero_flip_mu")
        assert end0["reason"] == "VERIFIED", details(end0)
        sel0_one = v6_dense.output(end0, "dsv41_select", "selection")["targets"]["one"]
        solve0_doc = D.read(out0 / "solve.json")
        solve0_one = solve0_doc["targets"]["one"]
        assert "flip_penalty" not in sel0_one and "objective" not in sel0_one
        assert "flip_penalty" not in solve0_one and "objective" not in solve0_one
        assert sel0_one["predicted_kl"] == sel0_one["certificate"]["loss"] == solve0_one["predicted_kl"]
        export_mu0 = tmp_path / "export_mu0"
        export_mu0.mkdir()
        pqx_export.export_pqx_arm(
            dict(
                lane="pqx",
                solved=solve0_one["solved"],
                approved_solve_sha256=solve0_one["solved"]["sha256"],
                arm=solve0_one["arm"],
                pool=str(Path(solve0_doc["pool"]["path"]).parent),
                source_sha256=v6_dense.policy["source_sha256"],
                experiment=True,
                workers=1,
            ),
            tmp_path,
            export_mu0,
        )
        assert "flip_mu" not in D.read(export_mu0 / "export.json")["conditions"]
