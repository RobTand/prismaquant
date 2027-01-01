"""The probe-first DSV4.1 campaign (#6661): prices, allocation, prior seed, expert-major work and the release solve. Three cores and 4 GiB."""
from copy import deepcopy
from fractions import Fraction
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from prismaquant import pact_campaign_reconcile as controller, pact_selective_manifest as manifests, pqx_dsv41_dag as D, pqx_dsv41_probe_select as S
from prismaquant import pqx_dsv41_sparse as sparse, pqx_runtime, pqx_tiered_solve
from prismaquant.layer_config import LAYER_CONFIG_META_KEY, PACT_V2_ASSIGNMENT_SCHEMA
from prismaquant.pqx_dsv41_contract import RoutedInputs
from tests import pqx_dsv41_fixtures as F
from tests.dag_fixtures import pqx_dsv41_dag as lab
from tests.dag_fixtures.pqx_dsv41_dag import SPARKS, bounds, make_world, pin, put
from tests.dag_fixtures.pqx_dsv41_v6 import (  # noqa: F401
    EXPERTS, FAMILY, LAYERS, LOST, MENUS, PACKER, PROBE, RATES, WAVE_B, leaf, mixed, reader, slot, urtq, v6,
)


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
    assert S.expert_factor(ratio, n).tolist() == pytest.approx([(2 * 10 + 30) / 40, (4 * 30 + 30) / 60, 1.])
    assert S.expert_factor(np.array([[np.nan], [np.nan], [1.5]]), np.array([0., 0., 5.])).tolist() == [1, 1, 1.5]  # The median exposure is zero.
    wave1 = v6.wave1()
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


@pytest.mark.parametrize("common", [0, 2 ** 30])
@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("seed", range(6))
def test_allocation_equals_the_best_of_all_choices(seed, ranks, common):
    """``common`` bytes are in each option, so they change no choice."""
    q = problem(np.random.default_rng(seed), ranks)
    q = S.Problem(**vars(q) | dict(size=q.size + common, dense_size=q.dense_size + common, room=q.room + 8 * common))
    best = math.inf
    for choice in itertools.product(range(4), repeat=6):
        routed = np.array(choice).reshape(2, 3)
        for d in itertools.product(range(2), repeat=2):
            if (q.used(routed, np.array(d)) <= q.room).all():
                best = min(best, q.total(routed, np.array(d)))
    routed, dense, certificate = S.allocate_winners(q)
    assert (q.used(routed, dense) <= q.room).all() and q.total(routed, dense) == certificate["loss"] == best and certificate["optimal"]
    assert certificate["lagrange_bound"] <= best and certificate["relative_gap"] == 0
    with pytest.raises(ValueError, match="exceed the byte cap"):
        S.allocate_winners(S.Problem(**vars(q) | dict(room=q.room * 0 + 100)))


def menu(loss, size, room, lattice=None, layers=1):
    """Layers of one expert with the same options, and a map of 8 B. ``size`` has the bytes of each option on each rank."""
    size, same = np.array(size, dtype=np.int64), lambda x: np.repeat(x[None, None], layers, 0)
    return S.Problem(same(np.array(loss, dtype=float)), same(size), np.array(lattice or [False] * len(loss)), np.zeros((1, 1)), np.zeros((1, 1, size.shape[1]), dtype=np.int64), 8,
                     np.array([room] * size.shape[1]))


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize("x,eps", [(2 ** 30, 2. ** -25), (2 ** 23, 2. ** -32), (2 ** 40, 2. ** -50)])
def test_a_small_loss_beside_many_bytes_is_not_lost(x, eps, ranks):
    """In FP64, ``1 - eps + lam * x`` is ``1 + lam * x``. An allocation with the loss 1 had a proof, and one of the same size had less loss."""
    q = menu([1., 1 - eps, 0.], [[x] * ranks, [x] * ranks, [x + 1] * ranks], x + 8, [False, True, False])
    routed, _, proof = S.allocate_winners(q)
    assert routed.tolist() == [[1]] and proof["optimal"] and proof["lagrange_bound"] == proof["loss"] == 1 - eps and math.fsum(proof["multipliers"]) == 1 - eps
    skewed = menu([2., 1 - eps, 0.], [[x, x - 1], [x, x], [x, x + 1]] if ranks == 2 else [[x - 1], [x], [x + 1]], x + 8, [False, True, False])
    assert S._relax(skewed, [1.] * ranks, reduced=False)[0].tolist() == [[1]]
    proof = S.allocate_winners(skewed)[2]
    assert proof["optimal"] and proof["lagrange_bound"] == proof["loss"] == 1 - eps


def best_multipliers(q):
    """``(bound, least sum, largest sum or None)`` of the dual, from each of its vertices in exact arithmetic."""
    lines = []
    for row in itertools.product(range(q.loss.shape[2]), repeat=q.loss.shape[1]):
        for d in range(q.dense_loss.shape[1]):
            choice = np.array([row]), np.array([d])
            lines.append((Fraction(q.total(*choice)), [int(n) for n in q.used(*choice) - q.room]))
    walls = [(a[0] - b[0], [x - y for x, y in zip(a[1], b[1])]) for a, b in itertools.combinations(lines, 2)] + [(Fraction(0), [1, 0]), (Fraction(0), [0, 1])]
    at = set()
    for (c, (x, y)), (d, (u, v)) in itertools.combinations(walls, 2):
        if det := x * v - y * u:
            at.add((Fraction(d * y - c * v) / det, Fraction(c * u - d * x) / det))
    value = {lam: min(c + sum(x * y for x, y in zip(lam, g)) for c, g in lines) for lam in at if min(lam) >= 0}
    bound = max(value.values())
    sums = [sum(lam) for lam, v in value.items() if v == bound]
    return bound, min(sums), max(sums)


@pytest.mark.parametrize("seed", range(8))
def test_multipliers_are_exact_for_two_ranks_of_different_size(seed):
    rng = np.random.default_rng(seed)  # The losses are small binary fractions, so the sums of the oracle are exact.
    loss, size = -np.sort(-rng.integers(0, 64, (1, 2, 3)), 2) / 64, np.sort(rng.integers(5, 30, (1, 2, 3, 1)), 2) + rng.integers(0, 12, (1, 2, 3, 2))
    q = S.Problem(loss, size, np.array([False, True, False]), -np.sort(-rng.integers(0, 64, (1, 2)), 1) / 64, np.sort(rng.integers(5, 30, (1, 2, 1)), 1) + rng.integers(0, 12, (1, 2, 2)), 4,
                  np.zeros(2, dtype=np.int64))
    low, high = (getattr(size, k)((0, 1, 2)) for k in ("min", "max"))
    solved = 0
    for share in (.8, 1., 1.3):
        q = S.Problem(**vars(q) | dict(room=(3 * share * (low + high) / 2).astype(np.int64)))
        lam, _ = S._multipliers(q)
        if lam is None:
            continue
        solved += 1
        bound, least, most = best_multipliers(q)
        assert S._relax(q, lam)[0] == bound and sum(lam) == least
        last = S._multipliers(q, side=-1)[0]
        assert last is None or S._relax(q, last)[0] == bound and sum(last) == most
    assert solved


@pytest.mark.parametrize("loss,size,room,multipliers,last", [
    ([2., 0.], [[10, 9], [10, 11]], 18, [0., 1.], None), ([2., 0.], [[10, 9], [10, 11]], 19, [0., 0.], 1),
    ([12., 2., 0.], [[9, 9], [10, 9], [10, 11]], 18, [0., 1.], 11), ([12., 2., 0.], [[9, 9], [10, 9], [10, 11]], 19, [0., 0.], 1),
    ([2., 0.], [[10, 9], [10, 13]], 18, [0., .5], None), ([2., 0.], [[10, 9], [10, 13]], 19, [0., .5], Fraction(1, 2)),
    ([2., 0.], [[9, 10], [13, 10]], 19, [.5, 0.], Fraction(1, 2)), ([12., 2., 0.], [[9], [10], [11]], 18, [2.], 10), ([4., 0.], [[10], [14]], 20, [1.], 1)])
def test_multipliers_give_the_price_of_the_next_byte(loss, size, room, multipliers, last):
    """With one tight rank, the other one has no price. At a kink, the last byte saved more than the next one saves. ``None``: no cap is smaller."""
    q = menu(loss, size, room)
    assert S.allocate_winners(q)[2]["multipliers"] == multipliers
    got = S._multipliers(q, side=-1)[0]
    assert got is last is None or sum(got) == last


def test_relaxation_refuses_a_price_that_is_not_finite():
    q = menu([math.inf, 1., 0.], [[5], [6], [7]], 20)
    for lam in (1e308, math.inf, math.nan, -1.):
        with pytest.raises((ValueError, OverflowError)):
            S._relax(q, [lam])
    assert S._relax(q, [1e300], reduced=False)[0].tolist() == [[1]]
    with pytest.raises(ValueError, match="without an admitted option"):
        S._relax(menu([math.inf] * 2, [[5], [6]], 20), [1.])


def test_a_search_that_stops_has_no_proof():
    """Ten open maps are too many for one exact search. Two upgrades fit, and the relaxation does not find them."""
    proof = S.allocate_winners(menu([1., 0.], [[10], [20]], 110, [False, True], layers=5))[2]
    assert not proof["optimal"] and "open codec maps" in proof["refusal"] and proof["relative_gap"] == .4 and proof["lagrange_bound"] <= 3 < proof["loss"]


def test_sums_and_bounds_are_exact():
    rng = np.random.default_rng(3)
    values = (rng.normal(size=200) * 10. ** rng.integers(-200, 200, 200)).tolist()
    exact = sum(map(Fraction, values))
    assert S.exact_sum(values) == exact and S.exact_sum([]) == 0
    for x in (exact, Fraction(1, 3), Fraction(-1, 3), Fraction(.1)):
        low = S.round_down(x)
        assert low <= x < math.nextafter(low, math.inf)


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
