"""The probe-first DSV4.1 campaign (#6661): prices, allocation, prior seed, expert-major work and the release solve. Three cores and 4 GiB."""
from copy import deepcopy
import itertools
import json
import math
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from prismaquant import pact_campaign_reconcile as controller, pact_selective_manifest as manifests, pqx_dsv41_dag as D, pqx_dsv41_probe_select as S
from prismaquant import pqx_dsv41_sparse as sparse
from prismaquant.layer_config import LAYER_CONFIG_META_KEY, PACT_V2_ASSIGNMENT_SCHEMA
from prismaquant.pqx_b2_pool import pool_leaves
from prismaquant.pqx_dsv41_contract import ROUTED_ENCODER, RoutedInputs
from prismaquant.urtq_names import MXL1_TOKEN
from prismaquant.urtq_spec import URTQ1_QUARTER_RATES_TOKEN
from tests import pqx_dsv41_fixtures as F
from tests.dag_fixtures import pqx_dsv41_dag as lab
from tests.dag_fixtures.pqx_dsv41_dag import FIT, SPARKS, bounds, campaign, make_broker, make_world, pin, put, seal_earlier_pool, write_capture

RATES, LAYERS, EXPERTS = [0.5, 1, 1.5, 2.5, 3.5], 2, 4
FAMILY = {"128": "URTQ1", "256": "URTQ1", "384": "URTQ1", "640": "MXL1", "896": "MXL1"}
MENUS = dict(attn=[3, 3.5, 4], shared=[3, 3.5, 4], head=[6], routed=RATES)
WAVE_B, PACKER = "e" * 64, dict(max_unit_seconds=420, setup_seconds=30, seconds_per_expert=1.2, seconds_per_expert_rung=dict(URTQ1=3.5, MXL1=3.0), max_experts_per_unit=3)
leaf = "layers.{}.ffn.experts.{}.{}".format
urtq = lambda rate: D.routed_format({}, rate, allow_v11=True)
mixed = lambda rate: D.routed_format(dict(codec_family=FAMILY), rate, allow_v11=True)


def renderer():
    rng = torch.Generator().manual_seed(11)
    return SimpleNamespace(planes=lambda k, n, rate: F.urtq1(rng, k, n, rate), write_shard=F.write_shard, tensors_sha256=F.tensors_sha256)


def write_fishers(root, shapes, visits):
    """Give the capture a routed output Fisher, and pin it again. Returns the digest of its manifest."""
    manifest, rng = D.read(root / "CAPTURE_MANIFEST.json"), torch.Generator().manual_seed(7)
    for part in (p for p in manifest["parts"] if p.startswith("fisher_")):
        done = D.read(root / part / "COMPLETE.json")
        for l in range(*done["layers"]):
            facts = {leaf(l, e, r): dict(visits=visits[l][e]) for e in range(EXPERTS) for r in S.ROLES}
            tensors = {f"{x}.p_out": F.raw(torch.rand(shapes[x][0], generator=rng)) for x, v in facts.items() if v["visits"]}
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


LOST = ("layers.1.attn.wq_b", 3)  # The guard of the prior pool refused this dense cell.
WEIGHT = [[1000., 30., 3., 1.], [60., 8., .5, 2.]]  # The loss of each expert. The first one always gets the highest rate.
VISITS, SAMPLES = [[50, 30, 5, 0], [40, 9, 20, 3]], [[500, 260, 40, 0], [300, 90, 210, 25]]


@pytest.fixture
def v6(tmp_path, monkeypatch):
    """Two layers of four experts with real tensors: a prior pool with its B2, a unit of another campaign, and a probe recipe for TP1 and TP2."""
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
    world.sha = write_fishers(world.root, shapes, VISITS)
    world.tuning.update(draw=FIT, active={"0:4": 60, "4:8": 60}, cuts=["1:2", "0:1"], roster_sha256=release["tp1"]["roster_sha256"])
    capture = dict(root=str(world.root), sha256=world.sha, generation_id=world.gen["generation_id"])

    # The prior pool has 2.5 bpw as URTQ1, and the B2 scores it. One refused cell stays out of the menu.
    del world.encode["paired_l2"]
    world.encode.update(experts=EXPERTS, experts_per_unit=2, o_groups=8, depth_layers=[0, 1], allow_v11=True, menus=dict(MENUS, routed=[0.5, 1, 1.5, 2.5]))
    real = lab.fake_encode
    with monkeypatch.context() as patch:
        patch.setattr(lab, "fake_encode", lambda *a, **k: real(*a, refuse={LOST}, **k))
        seal_earlier_pool(world, shapes=shapes, approval="a" * 64, renderer=renderer)
    evidence, receipts = D.read(root / "decision.json")["evidence"], {}
    size = lambda x: WEIGHT[int(x.split(".")[1])][int(x.split(".")[4])] if ".experts." in x else 200.
    for j, rows in enumerate(([0, 4], [4, 8])):
        b2 = {x: {urtq(r): size(x) * 4. ** -r * (1 + j) for r in D.menu_of(x, world.encode["menus"])} for x in shapes}
        for role in S.ROLES:
            del b2[leaf(1, 1, role)][urtq(1)]
        del b2[LOST[0]][urtq(LOST[1])]
        seen = {x: 3 if ".experts." not in x else VISITS[int(x.split(".")[1])][int(x.split(".")[4])] for x in shapes}
        receipts[f"b2_{rows[0]:03d}_{rows[1]:03d}"] = put(root / f"prior/receipts/b2_{rows[0]:03d}_{rows[1]:03d}.json", dict(
            schema="prismaquant.pqx_b2_pool.v2", evidence=evidence, rows=rows, active_targets=60, renders={}, contributing=seen, b2=b2))["sha256"]
    wave1 = put(root / "prior/B2_MANIFEST.json", dict(schema="dsv41.b2_manifest.v2", decision_sha256="a" * 64, active_targets=120, receipts=receipts))

    # Another campaign encoded two experts at 2.5 bpw URTQ1 and at 3.5 bpw MXL1.
    other = dict(schema="dsv41.dag.v6", allow_v11=True, menus=MENUS, groups=8, codec_family=dict(FAMILY, **{"640": "URTQ1"}), numeric_contract=ROUTED_ENCODER)
    unit = dict(id="L00-w0-r640_896-b000", kind="experts", layer=0, expert_ids=[0, 1], rates=[2.5, 3.5])
    lab.fake_encode(dict(unit=unit, plan_doc=other, digests=pins["source"], capture=dict(root=capture["root"], sha256=capture["sha256"]), code_sha256=WAVE_B), root / "waveb",
                    dict(WSC_HOST="sparky", WSC_JOB="old"), shapes=shapes, renderer=renderer)
    codes = {WAVE_B, D.read(root / "encoded/L00-dense/unit.json")["code_sha256"]}
    seed = dict(schema=S.PRIOR_SEED, capture_manifest_sha256=world.sha, dense_head_pool=pin(root / "pool/POOL_MANIFEST.json"), routed_units=[pin(root / "waveb/unit.json")], code_sha256=sorted(codes))

    memory = dict(mem_available_bytes=F.IDLE, admission_limit_bytes=108 << 30, context_tokens=8192, sequences=1, kv_cache_bytes=F.KV, workers=1)
    policy = dict(schema=S.POLICY, skip_refine_b2=True, wave1_b2=wave1, prior_seed=put(root / "seed.json", seed), source_sha256=sources, packer=PACKER,
                  probe=dict(urtq1=dict(blocks=4, batch=dict(spark=24, celestia=12)), mxl1=dict(blocks=8, batch=dict(spark=24), group=6)),
                  targets=dict(one=dict(cap_bytes=cap_of(release["tp1"], .45), **plans["tp1"], solve=memory),
                               two=dict(cap_bytes=cap_of(release["tp2"], .6), **plans["tp2"], solve=dict(memory, reserve_bytes=18 << 30))))
    world.execution["memory_bounds"].update(probe_urtq1={h: bounds(9, 17) for h in SPARKS} | dict(celestia=bounds(16, 12)), probe_mxl1={h: bounds(9, 19) for h in SPARKS})
    encode = dict(menus=MENUS, experts=EXPERTS, o_groups=8, allow_v11=True, codec_family=FAMILY, depth_layers=[0, 1])
    refused, real = set(), (lab.fake_probe, lab.fake_encode)
    loss = lambda l, e, role, q, codec: WEIGHT[l][e] * 4. ** (-q / 256) * (.8 if codec == "mxl1" else 1.) * (1 + S.ROLES.index(role))
    monkeypatch.setattr(lab, "fake_probe", lambda *a: real[0](*a, shapes=shapes, loss=loss, samples=lambda l, e: SAMPLES[l][e]))
    monkeypatch.setattr(lab, "fake_encode", lambda *a: real[1](*a, refuse=refused, shapes=shapes, renderer=renderer))

    def recipe(b2=None, **changes):
        path = Path(world.recipe(b2, encode=encode, probe=policy | changes))
        put(path, dict(D.read(path), capture=capture))
        return path

    def run(until="dsv41_solve", **changes):
        return campaign(world, broker, until, recipe=recipe(**changes))

    def output(status, node, role):
        return D.load_dsv41_json(**D.read(status["attempts"][node]["pin"]["path"])["outputs"][role])[0]
    return SimpleNamespace(world=world, run=run, recipe=recipe, output=output, policy=policy, capture=capture, release=release, refused=refused, root=root, shapes=shapes, loss=loss)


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
    depth, pilots = output("dsv41_depth_gate[refine]", "depth"), S.pilot_units(plan)
    assert depth["parity"].keys() == {f"{n}-{f}" for n, families in pilots.items() for f in S.parity_hosts(families)}
    bulk = {u["id"] for u in S.new_units(plan)} - pilots.keys() - depth["producers"].keys()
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
        assert min(target["charged_slack_bytes"]) >= 0 and target["predicted_kl"] > 0 and ("b2_kl" in target) is not skip
    assert v6.run(**changes)["attempts"] == end["attempts"]  # A restart accepts every result again.
    if skip:  # A fix of the release solve repeats no encode, and a fix of the prices repeats no probe.
        for files, until, repeated in (("PROBE_SOLVE_FILES", "dsv41_solve", "dsv41_solve"), ("PROBE_FILES", "dsv41_probe", "dsv41_probe")):
            monkeypatch.setattr(D, files, getattr(D, files)[1:])
            again = v6.run(until)
            assert again["reason"] == "VERIFIED" and {n for n, a in again["attempts"].items() if a["key"] != end["attempts"].get(n, {}).get("key")} == {repeated}


def test_refused_winner_stops_before_the_release_solve(v6, capsys):
    """The pool keeps a cell that the guard refused. The solve lists it and publishes nothing."""
    changes = dict(packer=dict(PACKER, max_experts_per_unit=1))
    first = v6.run("dsv41_select", **changes)
    assert first["reason"] == "VERIFIED", details(first)
    plan = v6.output(first, "dsv41_select", "plan")
    lost = next(u for u in S.new_units(plan) if u["id"] not in S.pilot_units(plan) and u["rates"][0] < 2)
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
    _, docs, graph, *_ = family(v6.recipe(), "dsv41_solve")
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
    dense = S.read_wave1(v6.policy["wave1_b2"], plan).dense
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
    find = lambda ref, capture=v6.capture["sha256"]: S.index_prior_seed(ref, capture, winners)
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
    settings = dict(urtq1=dict(blocks=4, batch=dict(spark=24, celestia=12)), mxl1=dict(blocks=8, batch=dict(spark=24), group=6))
    docs = dict(pins=world.pins, runtime=world.runtime, execution=world.execution, capture=dict(generation_id="b" * 32), probe=dict(probe=settings, targets={}))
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


def test_price_digests_compare_the_cells_of_one_host_only():
    """In layers 5 and 29 of Wave B, no w1 or w3 price of celestia had the bits of a Spark. All hosts had the same visit counts."""
    row, seen = dict(leaf=leaf(0, 1, "w1"), samples=7, price_sha256="a" * 64, floored_rows=0, host="sparky"), RoutedInputs()
    assert seen.consistent(row) and seen.consistent(row | dict(host="celestia", price_sha256="b" * 64))
    assert not seen.consistent(row | dict(price_sha256="b" * 64)) and not seen.consistent(row | dict(host="celestia"))
    assert not seen.consistent(row | dict(leaf=leaf(0, 1, "w2"), host="sparklina", samples=8))


def test_expert_factor_shrinks_to_one_and_uses_only_shared_rungs(v6):
    ratio, n = np.array([[2., 2., np.nan], [4., np.nan, np.nan], [np.nan] * 3]), np.array([10., 30., 50.])
    assert S.expert_factor(ratio, n).tolist() == pytest.approx([(2 * 10 + 30) / 40, (4 * 30 + 30) / 60, 1.])
    plan = sparse.rebuild_probe_plan(probe_plan(), None)
    wave1 = S.read_wave1(v6.policy["wave1_b2"], plan)
    assert [RATES[i] for i in wave1.columns] == [0.5, 1, 1.5]  # The URTQ1 cell at 2.5 bpw is not the MXL1 cell at that rate.
    assert np.isnan(wave1.joint[1, 1]).tolist() == [False, True, False] and wave1.joint[0, 0, 1] == pytest.approx(3 * 1000 * .25 * 1.5)
    assert wave1.dense["head"] == {urtq(6): pytest.approx(200 * 4. ** -6 * 1.5)} and wave1.targets == 120 and wave1.shards == 2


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
    from prismaquant.urtq_spec import urtq_linear_bytes

    release, plan, ranks = v6.release[topology], probe_plan(), 1 if topology == "tp1" else 2
    shapes = [v6.shapes[leaf(0, 0, r)] for r in S.ROLES]
    planes = {(l, e): [plane_info(lab.single(n, k), k, n) for n, k in shapes] for l in range(LAYERS) for e in range(EXPERTS)}
    got = S.routed_bytes(release, plan, planes)
    assert got.shape == (LAYERS, EXPERTS, 5, ranks) and (got == got[:1, :1]).all()
    halves = [(k // (ranks if r == "w2" else 1), n // (1 if r == "w2" else ranks)) for r, (n, k) in zip(S.ROLES, shapes)]
    assert got[0, 0, 1].tolist() == [148 + sum(urtq_linear_bytes(k, n, 1).resident_bytes for k, n in halves)] * ranks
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
