"""DeepSeek-V4.1 B2 through release solve and export. Budget four CPU cores and 4 GiB per worker."""
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from prismaquant import pact_campaign, pqx_b2_pool, pqx_compile, pqx_dsv41_dag as D, pqx_export
from prismaquant.pqx_spec import read_pqx_sidecar
from prismaquant.urtq_names import parse_urtq_format_name
from prismaquant.urtq_spec import leaf_descriptor, validate_pqx_1_0
from tests import pqx_dsv41_fixtures as F
from tests.dag_fixtures.pqx_dsv41_dag import (
    FIT,
    campaign,
    make_broker,
    make_world,
    pin,
    put,
    seal_earlier_pool,
    write_capture,
)


@pytest.fixture(scope="module", autouse=True)
def _host_pqx_b2_bridge_runner():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
        mp.delenv("PACT_IMAGE_DIGEST", raising=False)
        yield


@pytest.fixture
def world(tmp_path):
    return make_world(tmp_path)


@pytest.fixture
def broker(tmp_path, monkeypatch):
    return make_broker(tmp_path, monkeypatch)


def _real_renderer():
    rng = torch.Generator().manual_seed(11)
    return SimpleNamespace(
        planes=lambda k, n, rate: F.urtq1(rng, k, n, rate),
        write_shard=F.write_shard,
        tensors_sha256=F.tensors_sha256,
    )


def solved_bridge(world, broker, *, runtime=False):
    """Use real checkpoint and pool tensors. Only the broker and the GPU calculations are synthetic."""
    root, pins, text = world.tmp, world.pins, F.text_config()
    checkpoint = F.source_tensors(text)
    F.write_source(root / "source", text, checkpoint)
    spec = dict(model="source", lane="pqx", tensor_parallel=1, release_topology="tp1", unified_memory=True,
                excluded_components=["vision", "mtp"], compat_profile="extended", must_understand=["per_expert_mixed_k"],
                table_placements=[dict(tensor=t, kind="raw", tier="local_nvme") for t in
                                  ("layers.0.engram.embed.weight", "layers.1.engram.embed.weight", "embed.weight")],
                candidate_formats=dict(dense=[*F.MENU[-2:], F.FOUR], routed_moe=F.MENU, lm_head=[F.HEAD]))
    pact_campaign.main(["plan", put(root / "plan-spec.json", spec)["path"], str(root / "plan")])
    approved, topology = pin(root / "plan/plan_inputs.json"), pin(root / "plan/topology.json")
    plan = D.read(approved["path"])
    shapes = {leaf: (plan["units"][u]["out_features"], plan["units"][u]["in_features"]) for leaf, u in pqx_b2_pool.pool_leaves(plan).items()}
    assert len(shapes) == 55
    source = root / "source"
    sums = {str(p.relative_to(source)): D.file_sha(p) for p in (*source.glob("*.safetensors"), source / "tokenizer.json", source / "encoding/encoding.py")}
    sources = put(root / "source_sha256.json", sums)
    tensors = put(root / "source_tensors.json", dict(tensors={k: F.sha(t[2]) for k, t in checkpoint.items()},
                                                    shards={k: v for k, v in sums.items() if k.endswith(".safetensors")}))
    draw = Path(world.runtime["draws"]) / FIT
    mask = torch.ones((128, 2048), dtype=torch.bool)
    save_file(dict(completion_mask=mask, input_ids=torch.arange(mask.numel()).reshape(mask.shape) % 256), str(draw))
    active = 128 * 2047
    pins.update(source=D.checkpoint(plan), source_tensors_sha256=tensors["sha256"],
                draws={FIT: dict(sha256=D.file_sha(draw), mask_sha256=F.sha(mask.numpy().tobytes()), rows=128, active_targets=active)})
    pins["method"]["seq_len"] = 2048
    pins["capture"].update(layers=2, fishers=[dict(rows=[0, 2], parts=[[0, 2]])])
    world.runtime.update(model=str(root / "source"), source_tensors=tensors["path"])
    world.root = root / "capture"
    world.gen, world.sha = write_capture(world.root, pins)
    world.tuning.update(draw=FIT, active={"0:64": active // 2, "64:128": active // 2}, cuts=["1:2", "0:1"])
    world.encode.update(experts=4, experts_per_unit=2, o_groups=8, depth_layers=[0, 1],
                        menus=dict(attn=[3, 3.5, 4], shared=[3, 3.5, 4], head=[6], routed=[1, 1.5, 2, 2.5, 3, 3.5]))
    del world.encode["paired_l2"]
    recipe = seal_earlier_pool(world, shapes=shapes, approval=approved["sha256"], renderer=_real_renderer)
    end = campaign(world, broker, "dsv41_b2", recipe=recipe, out="out_b2")
    assert end["exit_code"] == 0 and all(n.startswith("dsv41_b2") for n in end["attempts"]), end["attempts"]
    outputs = D.read(end["attempts"]["dsv41_b2"]["pin"]["path"])["outputs"]
    receipts = [outputs[f"receipt/{s}"] for s in ("000_064", "064_128")]
    manifest = D.read(outputs["manifest"]["path"])
    assert manifest["receipts"] == {Path(r["path"]).stem: r["sha256"] for r in receipts}
    for ref in receipts:
        receipt = D.read(ref["path"])
        assert receipt.keys() == {"schema", "evidence", "rows", "active_targets", "renders", "contributing", "b2"}
        assert receipt["schema"] == "prismaquant.pqx_b2_pool.v2" and receipt["evidence"] == D.read(root / "decision.json")["evidence"]
    pool = dict(root="pool", decision=pin(root / "decision.json"), receipts=receipts, draw=pin(draw),
                capture_manifest=pin(world.root / "CAPTURE_MANIFEST.json"), source_tensors=tensors, source_sha256=sources)
    solve = dict(lane="pqx", plan_inputs=approved, topology=topology, tier_rungs=list(F.RUNGS), min_rung_q256=256,
                 target_rungs=[336], b2_pool=pool, mem_available_bytes=F.IDLE, admission_limit_bytes=108 << 30, context_tokens=8192, sequences=1, kv_cache_bytes=F.KV, workers=1)
    if runtime:
        solve["runtime"] = "vllm-pqx"
    pact_campaign.main(["solve", put(root / "solve.json", solve)["path"], str(root / "solved")])
    frontier = pin(root / "solved/tiered_frontier.json")
    arm = D.read(frontier["path"])["arms"]["tier-336"]
    assert arm["status"] == "complete" and arm["use"] == ("release" if runtime else "estimate")
    return plan, arm, frontier, pool


def check_release(release):
    shards, markers, _, _ = pqx_compile.read_checkpoint_headers(release)
    config = D.read(release / "config.json")
    assert validate_pqx_1_0(config, read_pqx_sidecar(release), shards, markers) == ["custom_rotation", "per_expert_mixed_k", "urtq1"]
    files = sorted(p for p in release.rglob("*") if p.is_file() and p != release / "SHA256SUMS")
    expected = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(release)}\n" for p in files)
    assert (release / "SHA256SUMS").read_bytes() == expected.encode()


def test_e2e_pinned_pool_b2_to_solve_compile_validate(world, broker):
    """An estimate permits a direct wire check. It never authorizes export-arm."""
    plan, arm, frontier, pool = solved_bridge(world, broker)
    root = world.tmp
    cells = pqx_b2_pool.read_pool(root / "pool", plan, D.read(pool["decision"]["path"])["evidence"], workers=1)
    headers, *_ = pqx_compile.read_checkpoint_headers(root / "source")
    names = pqx_compile.build_physical_owner_map(plan, headers, strip_suffixes=(".ffn.gate.bias_vl",))["recipe_to_leaf"]
    leaves = {}
    for unit, fmt in F.assignment_of(root, arm).items():
        row, file, sha = cells[unit, fmt]
        keys = {p: f"{row['leaf']}|{fmt}.{p}" for p in D.PLANES}
        path, wanted = str(root / "pool" / file), set(keys.values())
        planes = pqx_export.pool_file_planes((path, wanted))
        pins = pqx_export.pool_tensor_digests(path, sha, wanted)
        leaves[names[unit]] = pqx_compile.PqxLeaf(leaf_descriptor(parse_urtq_format_name(fmt)), {p: planes[k] for p, k in keys.items()},
                                                {p: pins[k] for p, k in keys.items()}, math.prod(row["shape"]))
    pqx_compile.compile_pqx_release(root / "release", leaves, config=D.read(root / "source/config.json"),
                                    private=dict(solve=frontier["sha256"]), workers=1)
    check_release(root / "release")


def test_e2e_pinned_pool_b2_to_vllm_pqx_export_arm(world, broker):
    pytest.importorskip("vllm_pqx")
    _, arm, frontier, pool = solved_bridge(world, broker, runtime=True)
    spec = dict(lane="pqx", solved=frontier, approved_solve_sha256=frontier["sha256"], arm="tier-336",
                pool=pool["root"], source_sha256=pool["source_sha256"], workers=1)
    out = world.tmp / "exported"
    pact_campaign.main(["export-arm", put(world.tmp / "export.json", spec)["path"], str(out)])
    record = D.read(out / "export.json")
    assert record["decision_sha256"] == pool["decision"]["sha256"] and record["delta_bytes"] == [0, 0]
    assert record["resident_by_rank"] == arm["resident_by_rank"] and record["stored_bytes"] == arm["wire_bytes"]
    assert record["must_understand"] == ["custom_rotation", "moe_reference_boundaries", "per_expert_mixed_k", "urtq1"]
    check_release(out / "release")


def test_host_stage_launcher_accepts_export_arms_without_widening_container_host_stages():
    from prismaquant import campaign_container_spec
    from tools import pact_host_stage

    assert "export-arms" not in campaign_container_spec.PACT_HOST_STAGES
    assert "export-arms" in campaign_container_spec.PACT_HOST_LAUNCHER_STAGES
    argv, env = pact_host_stage.host_stage_command(
        "export-arms", ["/tmp/batch.json", "/tmp/out"], environ={"PATH": "/usr/bin"}, executable="/usr/bin/python3",
    )
    assert argv == ["/usr/bin/python3", "-B", "-m", "prismaquant.pact_campaign", "export-arms", "/tmp/batch.json", "/tmp/out"]
    assert env["PYTHONPATH"] == str(pact_host_stage.CHECKOUT)
    assert env[campaign_container_spec.SAFE_PATH_ENV] == "1"
    assert int(env["PACT_SOLVE_THREADS"]) >= 1 and int(env["RAYON_NUM_THREADS"]) >= 1
    with pytest.raises(SystemExit):
        pact_host_stage.host_stage_command("export-arms", ["/tmp/only-one"], environ={}, executable="/usr/bin/python3")
    with pytest.raises(SystemExit):
        pact_host_stage.host_stage_command("unknown-stage", ["/tmp/a", "/tmp/b"], environ={}, executable="/usr/bin/python3")


def _release_pair(root, *, full):
    """Two CPU layers. Keep draw, losses, guard refusal and planned menus identical across pool layouts."""
    from prismaquant import pact_sparse_select as select
    from tests.dag_fixtures.pqx_dsv41_dag import A, GUARD, fake_encode

    refused = "layers.0.ffn.experts.1.w2"
    plan, docs = F.campaign(root, escaped=[(refused, F.MENU[1])])
    for doc in docs:
        for name in plan["expert_units"]:
            doc["contributing"][name] = 2 + int(name.split(".")[4])
    dense = F.solve_spec(root, docs, routing_prior_beta=.35, target_rungs=[336], uniform_rungs=[])
    decision = D.read(root / "decision.json")
    evidence = decision["evidence"]
    layers = (0, 1)
    panel = select.Wave0Panel(layers, dict.fromkeys(layers, (0, 1, 2, 3)), dict.fromkeys(layers, (0,)),
                              dict.fromkeys(layers, (1, 2, 3) if full else (1, 2)), F.RUNGS, (256,), 101)
    wave = select.build_selective_encode_manifest(wave=0, panel=panel, packer=select.PackerConfig(),
        requested_cells_by_layer={l: panel.cell_kind_map(l) for l in layers}, b2_probes=2)
    encode = dict(experts=4, o_groups=8, depth_layers=[0, 1], menus=dict(
        attn=[3, 3.5, 4], shared=[3, 3.5, 4], head=[6], routed=[1, 1.5, 2, 2.5, 3, 3.5]))
    dag = D.make_sparse_plan(dict(layers=2), encode, [wave], source_tensors_sha256=evidence["source_tensors_sha256"])
    assert dag["schema"] == "dsv41.dag.v6"
    shapes = {x: (plan["units"][u]["out_features"], plan["units"][u]["in_features"]) for x, u in pqx_b2_pool.pool_leaves(plan).items()}
    capture = dense["b2_pool"]["capture_manifest"]
    work, units, renders = root / "wave", {}, {}
    for unit in dag["units"]:
        output = work / "encoded" / unit["id"]
        fake_encode(dict(unit=unit, plan_doc=dag, digests=D.checkpoint(plan), capture=capture), output,
                    dict(WSC_HOST="sparky", WSC_JOB="fixture"), refuse={(refused, 1.5)}, shapes=shapes, renderer=_real_renderer)
        units[unit["id"]] = pin(output / "unit.json")
        for file, record in D.read(output / "unit.json")["files"].items():
            renders[f"{unit['id']}/{file}"] = record["tensors_sha256"]
    D.seal_pool(dict(plan=put(work / "plan.json", dag), units=units, depth=dict(sha256=A), capture=capture,
                     generation_id=evidence["bound"]["generation_id"], code_sha256=A, pins=dict(guard=GUARD, source=plan)), work)
    manifest = work / "pool/POOL_MANIFEST.json"
    evidence.update(guard=GUARD, bound=D.read(manifest)["bound"], pool_manifest_sha256=D.file_sha(manifest))
    missing = {n: F.MENU[1:] for n in plan["expert_units"] if ".experts.3." in n and not full}
    receipts = []
    for i, doc in enumerate(docs):
        for name, formats in missing.items():
            for fmt in formats:
                del doc["b2"][name][fmt]
        receipts.append(put(work / f"receipt-{i}.json", dict(doc, evidence=evidence, renders=renders)))
    pool = dict(dense["b2_pool"], root="wave/pool", decision=put(work / "decision.json", decision), receipts=receipts)
    return plan, dense, dict(dense, b2_pool=pool), missing


def _release_arm(root, output, plan, spec):
    from prismaquant.pqx_tiered_solve import verify_arm

    pact_campaign.solve_campaign(spec, root, output)
    summary = D.read(output / "tiered_frontier.json")
    row, assignment = verify_arm(summary, output, plan, "tier-336")
    assert row["status"] == "complete" and row["use"] == ("experiment" if "flip_mu" in spec else "release")
    return row, assignment


@pytest.mark.parametrize("objective", [{}, {"flip_mu": 0}, {"flip_mu": .97}])
def test_full_sparse_release_equals_dense(tmp_path, objective):
    plan, dense, sparse, _ = _release_pair(tmp_path, full=True)
    expected, assignment = _release_arm(tmp_path, tmp_path / "dense", plan, dense | objective)
    row, actual = _release_arm(tmp_path, tmp_path / "sparse", plan, sparse | objective)
    assert actual == assignment
    for field in ("resident_by_rank", "wire_bytes", "loss", "loss_scale"):
        assert row[field] == expected[field]


@pytest.mark.parametrize("objective", [{}, {"flip_mu": 0}, {"flip_mu": .97}])
def test_partial_sparse_release_prices_only_admitted_triples(tmp_path, objective):
    from fractions import Fraction
    from prismaquant.pqx_sparse_wave import sparse_frontier

    plan, _, spec, missing = _release_pair(tmp_path, full=False)
    spec |= objective
    doc = pqx_b2_pool.pool_prices(tmp_path, spec["b2_pool"], plan, spec["plan_inputs"]["sha256"], 1)
    frontier = sparse_frontier(doc, dict(solve=spec), "tp1", planning=False)
    expected = frontier["arms"]["tier-336"]
    root = tmp_path / "solved"
    row, assignment = _release_arm(tmp_path, root, plan, spec)
    schedule = D.read(root / row["schedule"]["path"])
    assert len(missing) == 6 and schedule["not_encoded"] == missing
    assert schedule["routing_prior"]["beta"] == .35
    assert schedule["routing_prior"].get("objective") == frontier["objective"]
    assert all(assignment[u] not in formats for u, formats in missing.items())
    assert all(doc["per_unit"][u][fmt]["guard"]["reasons"] == [] for u, fmt in assignment.items())
    for e, (_, q) in enumerate(expected["assignments"]):
        assert {assignment[f"layers.{e // 4}.ffn.experts.{e % 4}.w{w}"] for w in (1, 2, 3)} == {F.MENU[F.RUNGS.index(q)]}
    # A second prior changes this sum. The independent sparse solve charges the whole triple once.
    total = sum(Fraction(m[0]["loss"]) for m in schedule["blocks"] if set(m[0]["assignment"]) <= plan["expert_units"].keys())
    assert total == Fraction(expected["loss"]) > 0


def test_sparse_release_replay_rejects_changed_pins_prices_and_missing_cells(tmp_path):
    from copy import deepcopy
    from fractions import Fraction
    from prismaquant.pact_campaign_io import read_pin
    from prismaquant.pact_campaign_prices import assemble_pqx_prices, verify_pqx_routing_prior
    from prismaquant.pqx_tiered_solve import verify_arm

    plan, _, spec, missing = _release_pair(tmp_path, full=False)
    spec["flip_mu"] = .97
    root = tmp_path / "solved"
    _release_arm(tmp_path, root, plan, spec)
    summary = D.read(root / "tiered_frontier.json")
    prices = read_pin(root, summary["prices"])
    inputs, schedule = prices["inputs"], read_pin(root, prices["schedule"])
    # Export passes the complete price inputs to replay.
    assert verify_arm(summary, root, inputs, "tier-336")[0] == summary["arms"]["tier-336"]
    costs = read_pin(root, inputs["sensitivity"][0])
    name = next(iter(missing))
    for field, pattern in (("flip_mu", "flip_mu"), ("decision", "sparse pool"), ("receipts", "sparse pool")):
        changed = deepcopy(summary)
        if field == "flip_mu":
            changed["inputs"][field] = 0
        elif field == "decision":
            changed["inputs"]["b2_pool"][field]["sha256"] = "a" * 64
        else:
            changed["inputs"]["b2_pool"][field][0]["sha256"] = "a" * 64
        with pytest.raises(ValueError, match=pattern):
            verify_arm(changed, root, plan, "tier-336")

    def replay(change, label, pattern):
        pin_prices = put(root / f"{label}-prices.json", dict(prices, **change))
        with pytest.raises(ValueError, match=pattern):
            verify_arm(dict(summary, prices=pin_prices), root, plan, "tier-336")

    for label, value in (("dropped", []), ("overlap", F.MENU), ("duplicate", F.MENU[1:] * 2)):
        altered = deepcopy(schedule)
        altered["not_encoded"][name] = value
        replay(dict(schedule=put(root / f"{label}.json", altered)), label, "not_encoded")
    altered = deepcopy(schedule)
    down = next(m[0] for m in altered["blocks"] if "layers.0.ffn.experts.0.w2" in m[0]["assignment"])
    down["loss"] = str(2 * Fraction(down["loss"]))
    replay(dict(schedule=put(root / "twice.json", altered)), "twice", "routed block menus or losses")
    altered = deepcopy(schedule)
    dense = next(m[-1] for m in altered["blocks"] if "layers.0.attn.wkv" in m[0]["assignment"])
    dense["loss"] = str(Fraction(dense["loss"]) + 1)
    replay(dict(schedule=put(root / "dense.json", altered)), "dense", "dense loss differs from pinned sensitivity")
    for label in ("reprice", "missing", "pool"):
        changed = deepcopy(costs)
        if label == "reprice":
            changed["per_unit"]["layers.0.ffn.experts.0.w2"][F.MENU[0]]["b2"] *= 2
        elif label == "missing":
            changed["not_encoded"][name].pop()
        else:
            changed["evidence"]["pool_manifest_sha256"] = "a" * 64
        ref = put(root / f"{label}.json", changed)
        replay(dict(inputs=dict(inputs, sensitivity=[ref])), label, "executable sparse pricing")
    with pytest.raises(ValueError, match="executable sparse pricing"):
        assemble_pqx_prices(inputs, root, root / "forged")
    with pytest.raises(ValueError, match="executable sparse pricing"):
        assemble_pqx_prices(inputs, root, root / "unverified", sparse=costs)
    with pytest.raises(ValueError, match="executable sparse pricing"):
        verify_pqx_routing_prior(schedule, inputs, root)
