"""End-to-end DeepSeek-V4.1 pinned-pool B2 bridge to solve, compile, validate, and export-arm."""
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
