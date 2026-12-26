"""Check the DAG against the launcher's actual job documents."""
import json
from pathlib import Path
import platform
from types import SimpleNamespace

import pytest

from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_io import read_pin, write
from tests.pact_campaign_checkout import campaign_checkout, put  # noqa: F401
from tests.pact_v2_fixtures import QWEN4_ARCH, QWEN4_IMAGE


def plan_graph(monkeypatch, docs, root, until, refs):
    from prismaquant import pact_campaign_plan, pact_campaign_reconcile as controller

    documents = tuple(read_pin(root, refs[k]) for k in ("plan_inputs", "topology"))
    monkeypatch.setattr(pact_campaign_plan, "campaign_plan_documents", lambda *_: documents)
    return controller._graph(docs, root, until)


def physical_wire(dest, name):
    blob = write(dest, name, b"physical wire")
    return dict(file=name, rel_path=name, blob_sha256=blob["sha256"], source_wire_sha256=blob["sha256"],
                blob_bytes=blob["byte_count"], weight_wire_key=codec.sha256(name))


@pytest.mark.parametrize("platform,wide", [
    ("x86_64-rocm", True), ("x86_64-rocm", False), ("aarch64-cuda", True),
])
def test_wire_job_limits_experts_by_discrete_vram(tmp_path, campaign_checkout, put, platform, wide):
    """One CPU, under 1 MiB of metadata. Keep the 64 experts in one shard."""
    from prismaquant import pact_campaign

    model = tmp_path / "model"
    model.mkdir()
    units = {f"moe.{i}.w1": dict(expert=i, rows=512, cols=2048) for i in range(64)}
    if wide:
        units["moe.32.w1"].update(rows=2304, cols=5120)
    topology = put("topology", dict(blocks=[dict(module="moe", members=list(units))]))
    env = dict(capture=dict(image=QWEN4_IMAGE), serving=dict(image=QWEN4_IMAGE), producers={platform: QWEN4_IMAGE})
    plan = put("plan", dict(model=str(model), topology_sha256=topology["sha256"], stacks={"moe": {}},
        expert_units=units, fixed_members={}, environment=env, architectures=[QWEN4_ARCH], shared_files={}))
    put("request", dict(stage="wire-shard", plan_inputs=plan, topology=topology, measurement={},
                        experts_per_shard=64, work_dir=str(tmp_path / "work")))
    output = tmp_path / "jobs"
    pact_campaign.main(["jobs", str(tmp_path / "request"), str(output)])
    row, = json.loads((output / "jobs.json").read_bytes())
    job = read_pin(output, row["spec"])
    assert (job["producer_platform"], job["start"], job["end"]) == (platform, 0, 64)
    if platform == "aarch64-cuda":
        assert "moe_batch_cap" not in job
    elif wide:
        assert job["moe_batch_cap"] == 8
    else:
        assert job["moe_batch_cap"] >= 64


def absolute_pin(root, name, doc):
    ref = write(root, name, codec.encoded(doc))
    return dict(path=str(root / name), sha256=ref["sha256"])


@pytest.mark.parametrize("capacity,totals", [
    (240, [40, 80, 240]), (160, [40, 160, 160]), (140, [80, 140, 140]), (123, [118, 119, 123]),
])
def test_affine_placements_cover_each_block(tmp_path, put, capacity, totals):
    """One CPU, 2 MiB of metadata. Read the generated pins as Stage 2 does."""
    from prismaquant.pact_campaign_jobs import plan_placements, stage2_placement

    rungs = [f"PQ_FP4_R{q}" for q in (512, 640, 768)]
    costs = dict(zip(rungs, (1, 2, 6)))
    blocks = [dict(module=f"b{i}", members=[f"u{i}", f"v{i}"], candidate_formats=[[f, f] for f in rungs])
              for i in range(40)]
    topo = dict(blocks=blocks)
    policy = dict(rungs=rungs, block_bytes={b["module"]: costs for b in blocks},
                  capacity_bytes=capacity + 17, fixed_bytes=17)
    spec = dict(topology=put("topology", topo), affine_arms=dict(probe=policy))
    out = tmp_path / "placements"
    plan_placements(spec, tmp_path, out)
    arms = json.loads((out / "placements.json").read_bytes())
    assert set(arms) == {"probe-1", "probe-2", "probe-3"}
    measured = []
    for name, arm in sorted(arms.items()):
        assignment = read_pin(out, arm["assignment"])
        (layout, _), _ = stage2_placement(arm, out, topo, assignment, name)
        assert layout == "uniform"
        assert all(assignment[f"u{i}"] == assignment[f"v{i}"] for i in range(40))
        measured.append([assignment[f"u{i}"] for i in range(40)])
    assert [sum(costs[f] for f in arm) for arm in measured] == totals
    assert all(set(column) == set(rungs) for column in zip(*measured))
    if capacity == 240:
        assert measured == [[f] * 40 for f in rungs]
    if capacity == 123:
        assert all(sorted(arm.count(f) for f in rungs) == [13, 13, 14] for arm in measured)


def test_affine_capacity_refusals_and_unequal_blocks():
    """One CPU, 256 MiB. Only the two small blocks together can offset the large block."""
    from prismaquant.pact_campaign_jobs import plan_affine_arms

    rungs = [f"PQ_FP4_R{q}" for q in (512, 640, 768)]
    # In this block order the four symmetric patterns have peaks of 18, 17, 14 and 13 bytes.
    costs = {b: dict(zip(rungs, row)) for b, row in zip("bac", [(1, 4, 5), (1, 2, 8), (1, 4, 5)])}
    policy = dict(rungs=rungs, block_bytes=costs, capacity_bytes=11)
    arms = plan_affine_arms(list(costs), **policy)
    assert all(set(column) == set(rungs) for column in zip(*arms))
    assert sorted(sum(costs[b][f] for b, f in zip(costs, arm)) for arm in arms) == [10, 10, 11]
    for override, reason in [
        (dict(capacity_bytes=2), "canary"), (dict(capacity_bytes=10), "capacity"),
        (dict(rungs=rungs[:2]), "three"), (dict(rungs=rungs[:2]+rungs[1:]), "increase"),
        (dict(capacity_bytes=float("inf")), "capacity"), (dict(fixed_bytes=-1), "fixed"),
        (dict(capacity_bytes=True), "capacity"), (dict(fixed_bytes=False), "fixed"),
        (dict(block_bytes=costs | {"c": {}}), "block bytes"),
        (dict(block_bytes=costs | {"a": dict(zip(rungs, (True, 2, 8)))}), "block bytes"),
        (dict(block_bytes=costs | {"a": dict.fromkeys(rungs, float("nan"))}), "block bytes"),
        (dict(block_bytes=costs | {"b": dict.fromkeys(rungs, 0)}), "block bytes"),
    ]:
        with pytest.raises(ValueError, match=reason):
            plan_affine_arms(list(costs), **(policy | override))
    with pytest.raises(ValueError, match="invalid affine block byte roster"):
        plan_affine_arms([], rungs=rungs, block_bytes={}, capacity_bytes=11)

    # Total demand is 26 bytes. Each 9-byte rung needs at least 2 more bytes in its arm.
    costs = {b: dict(zip(rungs, (2, 2, 9))) for b in "ab"}
    with pytest.raises(ValueError, match="no three affine arms fit the resident capacity"):
        plan_affine_arms(list(costs), rungs=rungs, block_bytes=costs, capacity_bytes=10)


def test_affine_placement_names_cannot_overlap_explicit_arms(tmp_path, put):
    from prismaquant.pact_campaign_jobs import plan_placements

    rungs = [f"PQ_FP4_R{q}" for q in (512, 640, 768)]
    block = dict(module="b", members=["u"], candidate_formats=[[f, f] for f in rungs])
    spec = dict(topology=put("topology", dict(blocks=[block])),
                arms={"probe-1": dict(pattern=[0], run_length=1, layout="uniform")},
                affine_arms=dict(probe=dict(rungs=rungs, block_bytes={"b": dict(zip(rungs, (1, 2, 6)))},
                                            capacity_bytes=6)))
    out = tmp_path / "placements"
    with pytest.raises(ValueError, match="duplicate placement probe-1"):
        plan_placements(spec, tmp_path, out)
    assert not out.exists()


def test_legacy_runtime_pin_cannot_authorize_measurements():
    from prismaquant.pact_campaign_io import require_campaign_runtime

    with pytest.raises(ValueError, match="pinned schedule and runtime census"):
        require_campaign_runtime("1" * 40, "2" * 64, "3" * 64, "sha256:" + "4" * 64)


def test_wire_work_counts_scale_groups_and_shares_activation_variants():
    from prismaquant.pact_campaign_jobs import _wire_platforms
    from prismaquant.pact_campaign_plan import format_entry

    formats = ["PQ_FP4_R512_S16", "PQ_FP4_R512_S64",
               "PQ_FP4_R512_S64@e2m1_group16_ue4m3_dynamic_t2"]
    plan = dict(format_entries={f:format_entry(f) for f in formats}, rank_shapes={"u":(256,256)})
    blocks = [dict(members=["u"], candidate_formats=list(zip(formats, formats)))]
    groups = [("wire", dict(block=0, start=0, end=1), None)]
    assert _wire_platforms(groups, [], plan, blocks, {}, True)[0][2] == 2 * 256 * 256


def test_wire_speeds_and_discrete_shape_admission(tmp_path):
    """One CPU and 4 MiB of metadata for 480 independent expert slices."""
    from collections import Counter
    from prismaquant.pact_campaign_jobs import shard_rows

    units = {f"u{i}": dict(expert=i, rows=2304, cols=5120) for i in range(480)}
    topology = dict(blocks=[dict(module="stack", members=list(units))])
    plan = dict(stacks={"stack": {}}, expert_units=units, fixed_members={},
                environment=dict(producers={"aarch64-cuda": "cuda", "x86_64-rocm": "rocm"}))

    def split(**options):
        spec = dict(stage="wire-shard", experts_per_shard=1, measurement={}, **options)
        rows = list(shard_rows(spec, tmp_path, plan, topology))
        assert [(r["inputs"]["start"], r["inputs"]["end"]) for r in rows] == [(i, i+1) for i in range(480)]
        assert {r["inputs"]["moe_batch_cap"] for r in rows if r["platform"] == "x86_64-rocm"} == {8}
        return Counter(r["platform"] for r in rows)

    assert split() == {"aarch64-cuda": 334, "x86_64-rocm": 146}
    assert split(wire_speeds={"celestia": 1}) == {"aarch64-cuda": 320, "x86_64-rocm": 160}
    for invalid in ({"celestia": True}, {"celestia": 0}, {"celestia": float("inf")}, {"unknown": 1},
                    dict.fromkeys(("sparky", "sparklina"), 1e308)):
        with pytest.raises(ValueError, match="speed"):
            split(wire_speeds=invalid)
    del units["u123"]["cols"]
    with pytest.raises(ValueError, match="shape for u123"):
        split()


@pytest.mark.parametrize("stage,options,error", [
    ("stage1", dict(stage1_planning={}, layers_per_shard=1), "stage1_planning requires Stage 1 without layers_per_shard"),
    ("wire-shard", dict(stage1_planning={}), "stage1_planning requires Stage 1 without layers_per_shard"),
    ("wire-shard", dict(wire_speeds=[]), "wire_speeds must name eligible hosts"),
    ("wire-shard", dict(wire_speeds={"sparky": 1}), "wire_speeds must name eligible hosts"),
])
def test_shard_planner_rejects_invalid_options(tmp_path, stage, options, error):
    from prismaquant.pact_campaign_jobs import shard_rows

    plan = dict(stacks={}, fixed_members={})
    topology = dict(blocks=[dict(module="a", members=["a"])])
    spec = dict(stage=stage, experts_per_shard=1, measurement={}, **options)
    with pytest.raises(ValueError, match=error):
        list(shard_rows(spec, tmp_path, plan, topology))


@pytest.mark.parametrize("sparse", [True, False])
def test_b2_spans_use_original_wire_bounds_and_slice_cells(tmp_path, campaign_checkout, monkeypatch, sparse):
    """One CPU and 8 MiB. Materialize the two planned Stage 1 jobs."""
    from prismaquant import pact_campaign_jobs as jobs

    units = {f"u{i}": dict(expert=i % 2, rows=512, cols=1024) for i in range(80)}
    blocks = [dict(module=f"m{i}", layer_index=i, members=[f"u{2*i}", f"u{2*i+1}"],
                   candidate_formats=[["a", "a"], ["b", "b"]]) for i in range(40)]
    topology = absolute_pin(tmp_path, "topology", dict(blocks=blocks))
    model = tmp_path / "model"
    model.mkdir()
    plan = absolute_pin(tmp_path, "plan", dict(model=str(model), topology_sha256=topology["sha256"], expert_units=units,
        stacks={b["module"]: dict(layer=b["layer_index"]) for b in blocks}, fixed_members={}, shared_files={}))
    profile = absolute_pin(tmp_path, "profile", dict(plan_inputs_sha256=plan["sha256"], max_span_layers=20,
        layers=[dict(forward_s=1, reverse_s=0, score_s=1)] * 40, boundary_slot_bytes=1,
        hosts=[dict(name=h, device_bytes=1 << 30) for h in ("sparky", "sparklina")]))
    options = dict(image=QWEN4_IMAGE, stage1_planning=profile,
                   measurement=dict(early_stop_bounds={u: dict(a=i, b=99) for i, u in enumerate(units)}))
    if sparse:
        options["unit_formats"] = {u: ["a"] for u in units}
    docs = dict(plan={}, execution=dict(resources=dict(output_bytes=1)),
                draw=dict(wire=dict(experts_per_shard=1, layers_per_shard=1), stage1=options))
    refs = dict(plan_inputs=plan, topology=topology)
    graph = plan_graph(monkeypatch, docs, tmp_path, "stage1", refs)
    wires = {}
    parents = dict(plan=refs, capture=dict(hessian_reference=absolute_pin(tmp_path, "hessian", {})))
    for i in range(40):
        for j in range(2):
            suffix = f"m{i}-{j}-{j+1}"
            row = graph.prepare(f"wire[wire-{suffix}]", parents)["row"]
            assert row["inputs"] == dict(block=f"m{i}", start=j, end=j+1)
            wires[suffix] = absolute_pin(tmp_path / "wires", suffix, dict(inputs=row["inputs"]))
            parents[f"wire[wire-{suffix}]"] = {"shard/" + suffix: wires[suffix]}
    spans = [n for n in graph.nodes if n.startswith("stage1[")]
    assert spans == ["stage1[b2-chunk-0-l0-19]", "stage1[b2-chunk-1-l20-39]"]
    for start, name in zip((0, 40), spans, strict=True):
        names = [f"wire[wire-m{i // 2}-{i % 2}-{i % 2 + 1}]" for i in range(start, start + 40)]
        assert graph.parents[name] == ("plan", "capture", *names)
        direct = {p: parents[p] for p in graph.parents[name]}
        request = graph.prepare(name, direct)
        with pytest.raises(ValueError, match="missing wire suffix"):
            graph.prepare(name, direct | {names[0]: {}})
        with pytest.raises(ValueError, match="duplicate shard"):
            graph.prepare(name, direct | {names[0]: parents[names[1]]})
        out = tmp_path / name
        row = request.pop("row")
        spec = dict(request, stage="stage1", work_dir=str(tmp_path / "work"))
        if start == 0:
            invalid = dict(spec, measurement=spec["measurement"] | {"early_stop_bounds": []})
            with pytest.raises(ValueError, match="early_stop_bounds must be an object"):
                jobs.jobs(invalid, tmp_path, out, out, shard_row=row)
        jobs.jobs(spec, tmp_path, out, out, shard_row=row)
        job, = json.loads((out / "jobs.json").read_bytes())
        payload = read_pin(out, job["spec"])
        expected = {}
        for i, part in zip(range(start, start + 40), payload["shards"], strict=True):
            u, block, j = f"u{i}", f"m{i // 2}", i % 2
            expected[u] = dict(a=i) if sparse else dict(a=i, b=99)
            shard = dict(block=block, start=j, end=j+1, wire_shard=wires[f"{block}-{j}-{j+1}"])
            if sparse:
                shard["unit_formats"] = {u: ["a"]}
            assert part == shard
        assert payload["early_stop_bounds"] == expected


@pytest.mark.parametrize("tp,ep,world", [(1, 2, 2), (1, 3, 3), (2, 2, 4)])
def test_run_refuses_ep_without_a_routed_stack_before_submission(tmp_path, monkeypatch, capsys, tp, ep, world):
    """One CPU, 1 MiB. Exercise the CLI with pinned inputs, without opening Flux."""
    from prismaquant import pact_campaign, pact_campaign_plan, flux_jobs

    monkeypatch.setattr(flux_jobs, "_source_git", lambda *_: "1" * 40)
    topology = dict(blocks=[dict(module="proj", members=["proj"])])
    monkeypatch.setattr(pact_campaign_plan, "campaign_plan_documents", lambda spec, _: (
        dict(spec, stacks={}, fixed_members={}, topology_sha256=codec.sha256(topology)), topology))
    sections = dict(plan=dict(model=".", tensor_parallel=tp, ep_size=ep),
                    draw=dict(wire=dict(experts_per_shard=1), stage1=dict(experts_per_shard=1)),
                    measurement=dict(canary="base", arms=dict(base=dict(layout="uniform", run_length=1, pattern=[0]))),
                    execution=dict(resources=dict(filesystem=str(tmp_path), output_bytes=1)))
    def run(label, target):
        spec = dict(schema="prismaquant.pact_campaign.v1", **{
            key: absolute_pin(tmp_path, label + key, value) for key, value in sections.items()})
        path = absolute_pin(tmp_path, label, spec)["path"]
        return pact_campaign.main(["run", path, str(tmp_path / "out"), "--dry-run", "--until", target])

    assert run("early", "stage1") == 0
    capsys.readouterr()
    assert run("serving", "canary") == 3
    result = json.loads(capsys.readouterr().out)
    assert result["reason"] == "RESOURCE_REFUSAL"
    assert (result["requested_ranks"], result["available_ranks"], result["first_unmet"]) == (world, 1, "measure[base]")
    sections["execution"]["stages"] = dict(measure=dict(nodes=world, exclusive="gb10"))
    assert run("override", "canary") == 2
    del sections["execution"]["stages"]
    sections["plan"]["expert_parallel"] = ep + 1
    assert run("different", "canary") == 2
    sections["plan"]["ep_size"] = True
    assert run("invalid", "canary") == 2
    assert not (tmp_path / "out").exists()


def test_plan_binds_expert_degree_and_both_file_backed_planes(tmp_path):
    """One CPU, under 1 MiB of headers. The payload has four 32-wide rows."""
    from prismaquant import pact_campaign_reconcile as controller

    request = dict(model=str(tmp_path), tensor_parallel=1, expert_parallel=2, file_backed_tables=["lookup"])
    topology = absolute_pin(tmp_path, "topology.json", dict(blocks=["proj"], fixed_resident=[80], ep_size=2))
    rows = {"body.lookup.weight": 128, "body.lookup.scale": 4}
    shared = dict(weight_map=dict.fromkeys(rows, "rows"), files={"rows": {}}, payload_bytes=132)
    plan = dict(request, fixed_source_bytes=rows, shared_files=shared, topology_sha256=topology["sha256"],
                config_sha256=absolute_pin(tmp_path, "config.json", {})["sha256"])
    path = tmp_path / "plan_inputs.json"
    path.write_bytes(codec.encoded(plan))
    accepted = controller.accept("plan", request, tmp_path)
    assert controller._doc(accepted["plan_inputs"])["shared_files"]["payload_bytes"] == 132
    for drift in (dict(expert_parallel=1), dict(file_backed_tables=["other"]),
                  dict(shared_files=dict(shared, weight_map={"body.lookup.weight": "rows"}))):
        path.write_bytes(codec.encoded(plan | drift))
        with pytest.raises(ValueError, match="ep_size|plan differs|table inventory"):
            controller.accept("plan", request, tmp_path)


@pytest.mark.parametrize("tp,ep,world", [(1, 1, 1), (1, 2, 2), (2, 1, 2)])
def test_stage2_binds_each_rank_to_the_producer_and_measured_plan(tmp_path, tp, ep, world):
    """One CPU, under 1 MiB. TP workers need no expert inventory."""
    from prismaquant import pact_campaign_reconcile as controller

    dimensions = dict(tensor_parallel=tp, expert_parallel=ep)
    if ep > 1:
        with pytest.raises(ValueError, match="routed stack"):
            controller._check_runtime(dimensions, dict(tp=tp, ep=ep, world_size=world))
        dimensions["stacks"] = {"router": {"experts": 2}}
    plan = absolute_pin(tmp_path, "plan", dimensions)
    stored = dict(stored_blob_bytes=12, stored_blob_sha256="b" * 64, shared_alphabet_sha256="c" * 64)
    export = absolute_pin(tmp_path, "binding", dict(stored_blobs={"a" * 64: stored}))
    arm = dict(placement=dict(layout="uniform"), export_binding=export, manifest_sha256="e" * 64)
    request = dict(plan_inputs=plan, measurement={}, arms=dict(base=arm))
    root = tmp_path / "work/stage2-base"
    root.mkdir(parents=True)
    measurement = dict(plan_inputs_sha256=plan["sha256"])
    def rank(r, **change):
        census = dict(rank=r, runtime=dict(tp=tp), arm="base", measurement=measurement,
                      placement=arm["placement"], checkpoint_manifest_sha256="e" * 64, export_binding_sha256=export["sha256"])
        if ep > 1:
            census.update(runtime=dict(tp=tp, ep=ep, world_size=world), world_rank=r, tp_rank=0, ep_rank=r)
        raw = census | change
        (root / f"census-rank-{r}.json").write_bytes(codec.encoded(raw))
        (root / f"trials-rank-{r}.json").write_bytes(codec.encoded(
            dict(rows=[{"order": ["proj"]}], measurement=measurement, census_sha256=codec.sha256(raw))))
    rank(0)
    if world == 2:
        with pytest.raises(ValueError, match="rank roster"):
            controller.accept("measure", request, tmp_path)
        rank(1)
    absolute_pin(root, "execution_order.json", {})
    measured = controller.accept("measure", request, tmp_path)
    for r in range(world):
        assert controller._doc(measured[f"census/{r}"])["rank"] == r
        assert controller._doc(measured[f"trials/{r}"])["census_sha256"] == measured[f"census/{r}"]["sha256"]
    if tp == 2:
        for coordinate in ("world_rank", "tp_rank", "ep_rank"):
            rank(0, **{coordinate: 1})
            with pytest.raises(ValueError, match=coordinate):
                controller.accept("measure", request, tmp_path)
    rank(0, export_binding_sha256="d" * 64)
    with pytest.raises(ValueError, match="export binding"):
        controller.accept("measure", request, tmp_path)
    rank(0, runtime=dict(tp=tp, ep_size=3))
    with pytest.raises(ValueError, match="ep_size"):
        controller.accept("measure", request, tmp_path)


@pytest.mark.parametrize("stage", ["export-arm", "export-stage4"])
def test_reconcile_refuses_retired_export_arms(tmp_path, stage):
    from prismaquant import pact_campaign_reconcile as controller

    plan = absolute_pin(tmp_path, "plan", dict(tensor_parallel=1, expert_parallel=2))
    request = dict(plan_inputs=plan, arms=dict(base={}), measurement={})
    with pytest.raises(ValueError, match="legacy export arms are retired"):
        controller.accept(stage, request, tmp_path)


@pytest.mark.parametrize("mode", ["shared", "directory", "extra-view"])
def test_serving_checkpoint_mounts(tmp_path, campaign_checkout, mode):
    """One CPU and 8 MiB of metadata. Follow both accepted exports to their container mounts."""
    from prismaquant import pact_campaign_reconcile as controller
    from prismaquant.campaign_container_spec import validate_container, validate_pact_mounts
    from prismaquant.pact_campaign_jobs import jobs
    from tests.pact_v2_fixtures import BF

    def pinned(name, doc):
        return absolute_pin(tmp_path, name, doc)

    fmt = BF + "_R1024"
    topo = pinned("topo", dict(blocks=[dict(module="q", members=["q"], candidate_formats=[[fmt, fmt]])]))
    pinned("model/config.json", {})
    rows = pinned("replica/rows", {})["path"]
    shared = dict(files=dict(rows=dict(source=rows)), weight_map={"lookup.weight": "rows"}) if mode == "shared" else {}
    plan = pinned("plan", dict(model=str(tmp_path / "model"), shared_files=shared, architectures=[QWEN4_ARCH],
                               topology_sha256=topo["sha256"], tensor_parallel=1))
    refs = dict(plan_inputs=plan, topology=topo)
    body = tmp_path / "work/export-arm-base/checkpoint"
    manifest_name = "pqx_manifest.json"
    manifest = absolute_pin(body, manifest_name, dict(totals={}))
    config = absolute_pin(body, "config.json", {})
    index = controller.INDEX
    files = {manifest_name: manifest["path"], "config.json": config["path"], index: index, "rows": rows}
    if mode != "directory":
        pinned("view/mounts.json", {k: dict(source=v, read_only=True) for k, v in files.items()})
    draw = dict(source_files=pinned("sources", {}))
    accepted = dict(manifest=manifest, export_binding=absolute_pin(body.parent, "export_binding.json", dict(
        manifest_sha256=manifest["sha256"], tensors={}, index_sha256=pinned("view/" + index, {})["sha256"] if shared else None,
        plan_inputs_sha256=plan["sha256"], source_files_sha256=draw["source_files"]["sha256"])))
    if mode != "directory":
        accepted["checkpoint_mounts"] = controller._file(tmp_path / "view/mounts.json")
    assignment = pinned("assignment", {"q": fmt})
    placements = pinned("placements", dict(base=dict(assignment=assignment, placement=dict(layout="uniform"))))
    arm = dict(kind="uniform", uniform_endpoint="base", assignment=assignment)
    docs = dict(draw=draw, measurement=dict(canary="base", measure=dict(image=QWEN4_IMAGE)),
                selection=dict(stage4=dict(image=QWEN4_IMAGE, arms=dict(base=arm))))
    parents = dict(plan=refs, uniform=dict(placements=placements), stage2=dict(scope=plan, receipt=plan),
                   price=dict(prices=plan), gold=dict(teacher_logits=plan))
    target = "/pact-view/checkpoint" if shared else str(body)
    for stage, export, operation in (("measure", "export-arm", "stage2"), ("stage4", "export-stage4", "stage4")):
        assert ("checkpoint_mounts" in accepted) == (mode != "directory")
        parents[f"{export}[base]"] = accepted
        request = controller._prepare(docs, f"{stage}[base]", parents)
        assert request["arms"]["base"]["checkpoint"] == target
        dest = tmp_path / operation
        jobs(dict(request, stage=operation, work_dir=str(dest / "work")), tmp_path, dest, dest)
        row, = json.loads((dest / "jobs.json").read_bytes())
        payload = read_pin(dest, row["spec"])
        assert payload["checkpoint"] == target and payload.get("checkpoint_mounts") == accepted.get("checkpoint_mounts")
        launch = json.loads(row["argv"][4])
        mounts = launch["container"]["mounts"]
        validate_container(launch)
        validate_pact_mounts(launch, operation, mounts, campaign_checkout[0])
        actual = {m["target"]: (m["source"], m["readonly"]) for m in mounts if Path(m["target"]).is_relative_to(target)}
        if shared:
            assert actual == {f"{target}/{name}": (str(tmp_path / "view" / path), True) for name, path in files.items()}
            assert not any(Path(m["target"]).is_relative_to(body) for m in mounts)
            assert dict(source=str(tmp_path / "replica"), target=str(tmp_path / "replica"), readonly=True) in mounts
        else:
            assert actual == {str(body): (str(body), True)}
    if shared:
        arm["checkpoint"] = str(body)
        with pytest.raises(ValueError, match="pins differ from its export"):
            controller._prepare(docs, "stage4[base]", parents)


@pytest.mark.parametrize("stage", ["measure", "stage4"])
def test_private_worker_refuses_a_second_expert_rank_before_launch(tmp_path, stage, monkeypatch):
    from prismaquant import pact_campaign_reconcile as controller, pact_campaign_jobs

    def jobs(spec, base, output, published, **kwargs):
        write(output, "jobs.json", b'[{"hosts":1,"tensor_parallel":1}]')

    monkeypatch.setattr(pact_campaign_jobs, "jobs", jobs)
    plan = absolute_pin(tmp_path, "plan", dict(tensor_parallel=1, expert_parallel=2))
    spec = dict(plan_inputs=plan, measurement={}, arms=dict(base={}))
    with pytest.raises(ValueError, match="multi-device"):
        controller._execute(None, stage, spec, tmp_path / "worker")
    assert not (tmp_path / "worker/work").exists()


@pytest.mark.parametrize("stage,tp,ep", [("measure", 1, 2), ("stage4", 3, 1), ("capture", 2, 1)])
def test_worker_rejects_a_foreign_two_host_allocation(tmp_path, monkeypatch, stage, tp, ep):
    from prismaquant import pact_campaign_reconcile as controller

    plan = absolute_pin(tmp_path, "plan", dict(tensor_parallel=tp, expert_parallel=ep, stacks={}))
    monkeypatch.setenv("FLUX_JOB_NNODES", "2")
    with pytest.raises(ValueError, match="multi-device plan"):
        controller._measure(None, stage, dict(plan_inputs=plan, measurement={}, arms=dict(base={})), tmp_path)
    assert not (tmp_path / "jobs").exists()


@pytest.mark.parametrize("tp", [1, 2])
def test_stage4_acceptance_checks_parallelism(tmp_path, tp):
    from prismaquant import pact_campaign_reconcile as controller

    plan = absolute_pin(tmp_path, "plan", dict(tensor_parallel=tp, expert_parallel=1))
    request = dict(plan_inputs=plan, arms=dict(teacher=dict(kind="teacher")))
    root = tmp_path / "work/stage4-teacher"
    binding = dict(plan_inputs_sha256=plan["sha256"], model_sha256="m" * 64)  # The DAG teacher binds its plan.
    logits = write(root, "logits", codec.encoded(binding))
    arm = dict(arm_name="teacher", kind="teacher", verdict="pass", teacher_logits=logits, **binding)
    write(root, "arm.json", codec.encoded(arm | dict(runtime=dict(tp=tp))))
    assert controller.accept("stage4", request, tmp_path)["teacher_logits"] == dict(logits, path=str(root / "logits"))
    (root / "arm.json").write_bytes(codec.encoded(arm | dict(runtime=dict(tp=tp, ep=2))))
    with pytest.raises(ValueError, match="ep_size differs from plan"):
        controller.accept("stage4", request, tmp_path)


def test_capture_uses_canonical_identity_for_shared_grams_and_output_diagonals(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from prismaquant import pact_campaign_reconcile as controller, calibration_capture_cache as cache

    root = tmp_path / "work/capture-hessians"
    ref = write(root, "hessian_capture.references.json", b'{}')
    write(root, "hessian_capture.pin.json", codec.encoded(ref))
    diags = write(root, "hout_diags.safetensors", b"diagonals")
    identity = dict(units=["gate", "up"], hout_diag_sha256=diags["sha256"])
    owner = SimpleNamespace(canonical_manifest=lambda: dict(identity=identity))
    monkeypatch.setattr(cache, "open_hessian_reference", lambda path: nullcontext(owner))
    request = dict(measurement=dict(capture_hout_diag=True))
    refs = controller.accept("capture", request, tmp_path)
    assert Path(refs["hout_diags"]["path"]).read_bytes() == b"diagonals"
    unweighted = dict(measurement={})
    with pytest.raises(ValueError, match="captured hout_diags differ from request"):
        controller.accept("capture", unweighted, tmp_path)
    identity["hout_diag_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="different captured"):
        controller.accept("capture", request, tmp_path)
    del identity["hout_diag_sha256"]
    with pytest.raises(ValueError, match="captured hout_diags differ from request"):
        controller.accept("capture", request, tmp_path)
    assert set(controller.accept("capture", unweighted, tmp_path)) == {"hessian_reference"}


def test_package_requires_bound_prices_and_report(tmp_path):
    from prismaquant import pact_campaign_reconcile as controller

    refs = dict(plan_inputs=absolute_pin(tmp_path, "plan", dict(tensor_parallel=1, expert_parallel=2)),
                topology=absolute_pin(tmp_path, "topology", dict(ep_size=2)))
    report = absolute_pin(tmp_path, "summary", {})
    prices = absolute_pin(tmp_path, "prices", dict(inputs=refs))
    package = absolute_pin(tmp_path, "package", dict(variants=dict(blackwell=dict(prices=prices, summary=report))))
    request = controller._prepare(dict(package_pin=package), "package",
        dict(plan=refs, select=dict(selection={}), report=dict(summary=report)))
    commands = []
    controller._execute(commands.append, "package", request, tmp_path / "out")
    assert commands == [["package", str(tmp_path / "package"), str(tmp_path / "out")]]
    wrong = absolute_pin(tmp_path, "wrong", dict(tensor_parallel=1))
    for role, error in (("plan_inputs", "another plan"), ("topology", "another plan"),
                        ("report", "does not include this report")):
        mismatched = request | {role: wrong}
        with pytest.raises(ValueError, match=error):
            controller._execute(commands.append, "package", mismatched, tmp_path / "other")
        with pytest.raises(ValueError, match=error):
            controller.accept("package", mismatched, tmp_path / "out")
    assert len(commands) == 1


def test_sidecar_pins_and_stage4_requests(tmp_path, monkeypatch):
    """One CPU, 4 MiB. Join two weights and an independent lookup for a routed plan."""
    from prismaquant import pact_campaign_reconcile as controller, pact_campaign_jobs as jobs

    def pinned(name, data):
        return absolute_pin(tmp_path, name, data)

    blocks = [dict(module=n, members=[n], candidate_formats=[["f", "f"]]) for n in ("a", "b")]
    topo = pinned("topo", dict(blocks=blocks))
    emb = dict(owner="lookup", shape=[2, 3], formats=["BF16"], entries={"BF16": {"grid": "BF16"}})
    plan = pinned("plan", dict(stacks={"b": {}}, expert_units={"b": dict(expert=0, rows=2, cols=3)},
                               fixed_members={}, topology_sha256=topo["sha256"], embedding=emb,
                               mtp_plan=dict(formats={"draft": "f"}, members={"draft": ["draft"]})))
    refs = dict(plan_inputs=plan, topology=topo)
    draw = {"wire": dict(experts_per_shard=1), "capture-routes": {}, "source_files": pinned("source", {}),
            "wire-embedding": dict(image=QWEN4_IMAGE), "capture-mtp": {}, "wire-mtp": dict(image=QWEN4_IMAGE)}
    # Both students pin a checkpoint, so neither has an export-stage4 row.
    arms = dict(gold=dict(kind="teacher"), baseline=dict(kind="uniform", uniform_endpoint="base", checkpoint="/c"),
                selected=dict(kind="pact", case="mixed", point_id="p", checkpoint="/c"))
    docs = dict(plan={}, execution=dict(resources=dict(output_bytes=1)), draw=draw,
                measurement=dict(canary="base", arms={"base": {}}), selection=dict(stage4=dict(arms=arms)),
                cases=dict(cases=dict(mixed=dict(objective="workload_ms"))))
    graph = plan_graph(monkeypatch, docs, tmp_path, "stage4", refs)
    assert graph.parents["wire-embedding"] == ("plan",)
    assert graph.parents["capture-mtp"] == ("plan", "capture-routes")
    assert graph.parents["wire-mtp"] == ("plan", "capture-routes", "capture-mtp")
    assert graph.parents["wire"] == ("plan", "wire[wire-a-0-1]", "wire[wire-b-0-1]", "wire-embedding")
    assert graph.parents["stage1"] == ("plan", "stage1[b2-a-0-1]", "stage1[b2-b-0-1]", "wire-embedding")
    assert all(n.resource_req.estimated_duration_s > 0 for n in graph.nodes.values())
    parents = {"plan": refs, "capture-routes": dict(route_capture=pinned("routes", {}), routing_traces=pinned("trace", {})),
               "capture": dict(hessian_reference=pinned("fit", {}), hout_diags=pinned("hout", {})),
               "capture-mtp": dict(mtp_hessian_reference=pinned("draft", {}), mtp_hout_diags=pinned("draft-hout", {}))}

    def prepare(name):
        return graph.prepare(name, {p: parents[p] for p in graph.parents[name]})

    for name, receipt in (("wire-embedding", "wire-embedding"), ("wire-mtp", "wire-shard")):
        request = prepare(name)
        root = tmp_path / name / "work" / name
        if name == "wire-embedding":
            assert request["measurement"] == {"source_files": draw["source_files"]}
            identity = dict(unit="lookup", calibration=None, source=dict(shape=[2, 3]), recipe=dict(grid="BF16"))
            table = dict(BF16=dict(lookup=physical_wire(root, "lookup") | dict(identity=identity)))
        else:
            fields = parents["capture-routes"] | parents["capture-mtp"]
            assert request["measurement"] == fields | {"source_files": draw["source_files"]}
            table = dict(f=dict(draft=physical_wire(root, "draft")))
        inputs = refs | request["measurement"] | dict(image=QWEN4_IMAGE)
        ref = write(root, receipt + ".json", codec.encoded(dict(inputs=inputs, catalog=table)))
        write(root, receipt + ".pin.json", codec.encoded(ref))
        parents[name] = controller.accept(name, request, tmp_path / name)
    for n in ("a", "b"):
        name = f"wire[wire-{n}-0-1]"
        request = prepare(name)
        inputs = refs | request["measurement"] | request["row"]["inputs"] | dict(image=QWEN4_IMAGE)
        parents[name] = {f"shard/{n}-0-1": pinned(n, dict(inputs=inputs, catalog={"f": {n: physical_wire(tmp_path, n+".wire")}}))}
        b2 = f"stage1[b2-{n}-0-1]"
        assert graph.parents[b2] == ("plan", "capture-routes", "capture", name) + (("wire-embedding",) if n == "a" else ())
        assert prepare(b2)["measurement"].get("embedding_wire") == (parents["wire-embedding"]["embedding_wire"] if n == "a" else None)
    join = prepare("wire")
    controller._execute(None, "wire", join, tmp_path / "joined")
    parents["wire"] = controller.accept("wire", join, tmp_path / "joined")
    catalog = controller._doc(parents["wire"]["catalog"])
    assert {fmt: set(group) for fmt, group in catalog["catalog"].items()} == {"BF16": {"lookup"}, "f": {"a", "b"}}
    assert catalog["hout_diags"] == parents["capture"]["hout_diags"]
    relative = join | dict(source_files=dict(join["source_files"], path="source"))
    assert jobs.wire_catalog_records(relative, tmp_path) == catalog
    shard = controller._doc(join["shards"]["a-0-1"])
    for invalid in ("..", ""):
        shard["catalog"]["f"]["a"].update(file=invalid, rel_path=invalid)
        shards = join["shards"] | {"a-0-1": pinned(f"invalid-{len(invalid)}", shard)}
        with pytest.raises(ValueError, match="wire must be local to its shard"):
            jobs.wire_catalog_records(join | dict(shards=shards), tmp_path)
    parents["uniform"] = dict(placements=pinned("placements", dict(base=dict(assignment=pinned("assignment", {})))))
    fields = prepare("export-arm[base]")["measurement"]
    assert fields["catalog"] == parents["wire"]["catalog"]
    assert (parents["capture-mtp"] | parents["wire-mtp"] | parents["capture"]).items() <= fields.items()
    point = {k: dict(path=k, sha256=k[0] * 64) for k in ("frontier", "proposal", "assignment")}
    parents.update(stage2=dict(scope={}, receipt={}), price=dict(prices=pinned("prices", {})), solve=dict(summary=pinned(
        "summary", dict(cases=dict(mixed=dict(frontier=point["frontier"], points=dict(p=point)))))))
    # The teacher binds the plan and the draw only, so it runs before Stage 2 and pricing.
    assert graph.parents["stage4[gold]"] == ("plan", "capture-routes")
    teacher = prepare("stage4[gold]")["measurement"]
    assert not {"prices", "scope", "receipt"} & teacher.keys() and teacher["source_files"] == draw["source_files"]
    assert not any(name.startswith("export-stage4") for name in graph.nodes)
    logits = pinned("logits", {})
    parents["stage4[gold]"] = dict(teacher_logits=logits)
    for arm in ("baseline", "selected"):
        request = prepare(f"stage4[{arm}]")
        assert request["measurement"]["prices"] == parents["price"]["prices"]
        assert request["arms"][arm]["teacher_logits"] == logits
    del draw["capture-mtp"]
    with pytest.raises(ValueError, match="incomplete MTP"):
        plan_graph(monkeypatch, docs, tmp_path, "stage4", refs)


def test_tiers_case_rows_and_stage4_exports(tmp_path, monkeypatch):
    """One CPU, 2 MiB. Plan a tiered campaign, then run its solve join and bind each Stage 4 export."""
    from prismaquant import pact_campaign_reconcile as controller
    from prismaquant.pact_campaign import FRONTIER_SUMMARY_SCHEMA, join_solve
    from prismaquant.pact_campaign_io import campaign_json

    def pinned(name, data):
        return absolute_pin(tmp_path, name, data)

    blocks = [dict(module=n, members=[n], candidate_formats=[["f", "f"]]) for n in ("a", "b")]
    topo = pinned("topo", dict(blocks=blocks))
    plan = pinned("plan", dict(stacks={"b": {}}, expert_units={"b": dict(expert=0, rows=2, cols=3)},
                               fixed_members={}, topology_sha256=topo["sha256"]))
    refs = dict(plan_inputs=plan, topology=topo)
    case = dict(objective="workload_ms")
    tiers = dict(fp8=dict(price={}, report={}, cases=dict(a=case)), bw=dict(price={}, report={}, cases=dict(a=case, b=case)))
    assignment = pinned("assignment", {"a": "f"})
    arms = dict(gold=dict(kind="teacher"), control=dict(kind="uniform", uniform_endpoint="base", tier="fp8"),
                pinned=dict(kind="uniform", uniform_endpoint="fit", assignment=assignment),
                point=dict(kind="pact", case="b", point_id="p"),
                early=dict(kind="pact", case="b", point_id="p", assignment=pinned("early", {"assignment": "b"})))
    docs = dict(plan={}, execution=dict(resources=dict(output_bytes=1)), draw=dict(wire=dict(experts_per_shard=1)),
                measurement=dict(canary="base", arms={"base": {}, "fit": {}}), selection=dict(stage4=dict(arms=arms), select={}),
                cases=dict(tiers=tiers, default_tier="bw"))
    graph = plan_graph(monkeypatch, docs, tmp_path, "verify", refs)
    parents, nodes = graph.parents, graph.nodes
    common = ("plan", "capture", "wire")
    assert parents["solve[bw]"] == ("price[bw]", "stage2", "solve[bw.a]", "solve[bw.b]")
    assert parents["solve[fp8]"] == ("price[fp8]", "stage2") and "solve[fp8.a]" not in nodes
    assert parents["stage4[gold]"] == ("plan",)
    assert parents["export-stage4[pinned]"] == common
    assert parents["export-stage4[control]"] == (*common, "uniform")
    assert parents["export-stage4[point]"] == (*common, "solve[bw.b]")
    # A pinned PACT assignment exports at once. Its GPU row still reads the frontier and proposal from solve.
    assert parents["export-stage4[early]"] == common and "solve[bw.b]" in parents["stage4[early]"]
    for arm, field in (("control", "uniform_endpoint"), ("point", "point_id"), ("point", "case")):
        broken = dict(arms, **{arm: {k: v for k, v in arms[arm].items() if k != field}})
        with pytest.raises(ValueError, match=f"needs {'uniform_endpoint' if field == 'uniform_endpoint' else 'case'}"):
            plan_graph(monkeypatch, docs | dict(selection=dict(stage4=dict(arms=broken))), tmp_path, "stage4", refs)
    assert parents["stage4[control]"][:3] == ("plan", "stage2", "price[fp8]")
    # Selection checks each arm against its own tier and packaging reads the selected tier, so both read the joins.
    assert parents["select"] == ("stage2", "price", "solve", "stage4") and parents["package"] == ("plan", "report", "select")
    for name in ("price[fp8]", "solve[bw.b]", "report[bw]", "export-stage4[point]"):
        req = nodes[name].resource_req
        assert (req.placement, req.gpus, req.cores) == ("x86_64", 0, 10)
    assert parents["verify"] == ("package",) and parents["report"] == ("plan", "report[fp8]", "report[bw]")
    for name in ("solve[bw]", "report", "wire", "stage4"):
        assert (nodes[name].resource_req.gpus, nodes[name].resource_req.cores) == (0, 1)
    assert nodes["stage4[gold]"].resource_req.gpus == 1
    docs["execution"]["stages"] = {"solve": dict(cores=4)}
    assert plan_graph(monkeypatch, docs, tmp_path, "solve", refs).nodes["solve[bw.a]"].resource_req.cores == 4

    # Each case row solves only its case. The join writes the summary that one full solve writes.
    stage2 = dict(scope=pinned("scope", {}), receipt=pinned("receipt", {}))
    price = dict(schedule=pinned("schedule", {}), prices=pinned("prices", {}))
    rows, results = {}, {}
    for name in ("a", "b"):
        request = controller._prepare(docs, f"solve[bw.{name}]", {"price[bw]": price, "stage2": stage2})
        assert request["cases"] == {name: case} and request["schedule"] == price["schedule"]
        root = tmp_path / f"solve-{name}" / "result"
        frontier = write(root, f"{name}/frontier.json", codec.encoded(dict(complete=True, points=[dict(point_id="p")])))
        point = {k: write(root, f"{name}/p/{f}", codec.encoded({k: name}))
                 for k, f in (("assignment", "assignment.json"), ("proposal", "replay_proposal.json"))}
        results[name] = dict(status="optimal", frontier=frontier, points=dict(p=point))
        write(root, "stage3_frontier_summary.json", codec.encoded(dict(
            schema=FRONTIER_SUMMARY_SCHEMA, inputs=request, cases={name: results[name]})))
        rows[f"solve[bw.{name}]"] = controller.accept("solve", request, root)
    join = controller._prepare(docs, "solve[bw]", {"price[bw]": price, "stage2": stage2} | rows)
    assert join["case_summaries"] == {n: rows[f"solve[bw.{n}]"]["summary"] for n in ("a", "b")}

    def run_stage(argv):
        stage, spec, output = argv
        assert stage == "join-solve"
        join_solve(campaign_json(Path(spec).read_bytes()), Path(spec).parent, Path(output))

    out = tmp_path / "join" / "stage"
    controller._execute(run_stage, "solve", join, out)
    summary = controller.accept("solve", join, out)["summary"]
    assert Path(summary["path"]).read_bytes() == codec.encoded(dict(
        schema=FRONTIER_SUMMARY_SCHEMA, inputs=join["solve"], cases=results))
    with pytest.raises(ValueError, match="different solve request"):
        controller.accept("solve", join | dict(solve=join["solve"] | dict(cases={"a": case})), out)
    # A substituted case summary fails, even when its own pins agree with its own files.
    other = tmp_path / "other"
    forged_point = {k: write(other, f"b/p/{f}", codec.encoded({k: "forged"}))
                    for k, f in (("assignment", "assignment.json"), ("proposal", "replay_proposal.json"))}
    forged = write(other, "stage3_frontier_summary.json", codec.encoded(dict(
        schema=FRONTIER_SUMMARY_SCHEMA, inputs=dict(join["solve"], cases={"b": case}), cases={"b": dict(
            status="optimal", frontier=write(other, "b/frontier.json", Path(tmp_path / "solve-b/result/b/frontier.json").read_bytes()),
            points=dict(p=forged_point))})))
    forged = dict(forged, path=str(other / "stage3_frontier_summary.json"))
    with pytest.raises(ValueError, match="joined solve differs from its accepted case summaries"):
        controller.accept("solve", join | dict(case_summaries=join["case_summaries"] | {"b": forged}), out)
    swapped = join | dict(case_summaries=join["case_summaries"] | {"b": dict(forged, sha256=join["case_summaries"]["b"]["sha256"])})
    for call in (lambda: controller._execute(run_stage, "solve", swapped, tmp_path / "swapped" / "stage"),
                 lambda: controller.accept("solve", swapped, out)):
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            call()
    assert not (tmp_path / "swapped").exists()

    # Only an exact controller roster skips its stage. A select or report request that names tiers still runs.
    roster_doc = dict(roster_kind="tiers", tiers={})
    assert controller._roster_join("price", roster_doc) and not controller._roster_join("select", roster_doc)
    assert not controller._roster_join("report", roster_doc | dict(prices={}))
    assert not controller._roster_join("stage4", dict(teacher={}, arms={}, plan_inputs={}))
    ran = []
    controller._execute(ran.append, "select", dict(roster_doc, mode="best-kl"), tmp_path / "select" / "stage")
    assert [argv[0] for argv in ran] == ["select"]
    with pytest.raises((OSError, ValueError)):  # No selection.json: the request is not accepted as a roster.
        controller.accept("select", roster_doc, tmp_path / "select" / "stage")
    roster = controller._prepare(docs, "price", {"plan": refs, "price[fp8]": price, "price[bw]": price})
    assert roster == dict(roster_kind="tiers", tiers=dict(fp8=price, bw=price))
    controller._execute(None, "price", roster, tmp_path / "roster")
    assert controller._doc(controller.accept("price", roster, tmp_path / "roster")["roster"]) == roster

    # Selection reads every tier from the joins. Packaging reads the tier of the selected arm.
    outputs = dict(price={t: dict(prices=pinned(f"prices-{t}", {t: 1}), schedule=price["schedule"]) for t in tiers},
                   solve={t: dict(summary=pinned(f"summary-{t}", {t: 2})) for t in tiers},
                   report={t: dict(summary=pinned(f"report-{t}", {t: 3})) for t in tiers})
    joins = {}
    for stage, rows_of in outputs.items():
        request = controller._prepare(docs, stage, {"plan": refs} | {f"{stage}[{t}]": rows_of[t] for t in tiers})
        controller._execute(None, stage, request, tmp_path / f"{stage}-join")
        joins[stage] = controller.accept(stage, request, tmp_path / f"{stage}-join")
    students = ("control", "pinned", "point", "early")
    request = controller._prepare(docs, "stage4", {"stage4[gold]": dict(arm=pinned("gold-arm", {}), teacher_logits={})}
                                  | {f"stage4[{n}]": dict(arm=pinned(f"{n}-arm", {})) for n in students})
    assert request["arm_tiers"] == dict(control="fp8", pinned="bw", point="bw", early="bw")
    controller._execute(None, "stage4", request, tmp_path / "stage4-join")
    joins["stage4"] = controller.accept("stage4", request, tmp_path / "stage4-join")
    select = controller._prepare(docs, "select", joins | dict(stage2=stage2))
    sources = {t: dict(prices=outputs["price"][t]["prices"], frontier_summary=outputs["solve"][t]["summary"]) for t in tiers}
    assert select["tier_sources"] == sources and select["arm_tiers"] == request["arm_tiers"]
    assert {k: select[k] for k in ("default_tier", "prices", "frontier_summary")} == dict(default_tier="bw", **sources["bw"])
    packaged = dict(joins, plan=refs, stage1=dict(catalog=pinned("package-catalog", {})))
    declared = request["arm_tiers"]
    for label in ("control", "pinned"):  # control is in fp8, pinned in bw
        tier = declared[label]
        selection = dict(selected={"label": label}, selected_tier=tier, arm_tiers=declared)
        packaged["select"] = dict(selection=pinned(f"selection-{tier}", selection))
        package = controller._prepare(docs | dict(package={}), "package", packaged)
        assert (package["prices"], package["solved"], package["report"]) == (
            outputs["price"][tier]["prices"], outputs["solve"][tier]["summary"], outputs["report"][tier]["summary"])
        select_out = tmp_path / f"select-{label}"
        write(select_out, "validation.json", codec.encoded(dict(results=[{}])))
        write(select_out, "selection.json", codec.encoded(selection))
        assert controller.accept("select", select, select_out).keys() == {"selection", "validation"}
    # A selected tier that conflicts with the arm's recorded tier, or tiers outside the declared roster, fail closed.
    others = {k: v for k, v in declared.items() if k != "early"}
    for i, selected in enumerate((dict(selected_tier="absent", arm_tiers=declared), dict(arm_tiers=declared), {},
                                  dict(selected_tier="bw", arm_tiers=declared), dict(selected_tier="bw"),
                                  dict(selected_tier="fp8", arm_tiers=others),
                                  dict(selected_tier="fp8", arm_tiers=declared | dict(unknown="bw")),
                                  dict(selected_tier="bw", arm_tiers=declared | dict(control="bw")))):
        selection = dict(selected={"label": "control"}, **selected)
        packaged["select"] = dict(selection=pinned(f"selection-bad-{i}", selection))
        with pytest.raises(ValueError, match="selection tiers differ"):
            controller._prepare(docs | dict(package={}), "package", packaged)
        select_out = tmp_path / f"select-bad-{i}"
        write(select_out, "validation.json", codec.encoded(dict(results=[{}])))
        write(select_out, "selection.json", codec.encoded(selection))
        with pytest.raises(ValueError, match="selection tiers differ"):
            controller.accept("select", select, select_out)

    # Each export reads its own assignment: pinned, from the endpoint's placement, or from its solved point.
    wired = dict(plan=refs, capture=dict(hessian_reference=pinned("fit", {})), wire=dict(catalog=pinned("catalog", {})))
    placements = pinned("placements", dict(base=dict(assignment=dict(path="assignment", sha256=assignment["sha256"]))))
    sources = {"pinned": {}, "control": dict(uniform=dict(placements=placements)), "point": {"solve[bw.b]": rows["solve[bw.b]"]}}
    for arm, extra in sources.items():
        request = controller._prepare(docs, f"export-stage4[{arm}]", wired | extra)
        exported = request["arms"][arm]["assignment"]
        expected = assignment if arm != "point" else dict(results["b"]["points"]["p"]["assignment"],
                                                          path=str(tmp_path / "solve-b/result/b/p/assignment.json"))
        assert exported["sha256"] == expected["sha256"] and Path(exported["path"]) == Path(expected["path"])
        assert request["measurement"]["catalog"] == wired["wire"]["catalog"]
    manifest = pinned("export/checkpoint/serving_manifest.json", {})
    export = dict(manifest=manifest, export_binding=pinned("binding", {}))
    logits = pinned("logits", {})
    request = controller._prepare(docs, "stage4[point]", dict(plan=refs, stage2=stage2, **{
        "price[bw]": price, "solve[bw.b]": rows["solve[bw.b]"], "stage4[gold]": dict(teacher_logits=logits),
        "export-stage4[point]": export}))
    item = request["arms"]["point"]
    assert item["checkpoint"] == str(tmp_path / "export/checkpoint") and item["teacher_logits"] == logits
    assert item["frontier"]["sha256"] == results["b"]["frontier"]["sha256"]
    assert request["measurement"]["prices"] == price["prices"]
    early = controller._prepare(docs, "stage4[early]", dict(plan=refs, stage2=stage2, **{
        "price[bw]": price, "solve[bw.b]": rows["solve[bw.b]"], "stage4[gold]": dict(teacher_logits=logits),
        "export-stage4[early]": export}))["arms"]["early"]
    assert early["assignment"] == arms["early"]["assignment"]
    assert {k: early[k]["sha256"] for k in ("frontier", "proposal")} == {k: item[k]["sha256"] for k in ("frontier", "proposal")}
    arms["point"]["frontier"] = assignment
    arms["early"]["assignment"] = assignment
    for arm in ("point", "early"):
        with pytest.raises(ValueError, match="pins differ from the solved point"):
            controller._prepare(docs, f"stage4[{arm}]", dict(plan=refs, stage2=stage2, **{
                "price[bw]": price, "solve[bw.b]": rows["solve[bw.b]"], "stage4[gold]": dict(teacher_logits=logits),
                f"export-stage4[{arm}]": export}))
    for bad, error in ((dict(tiers, **{"b.c": tiers["fp8"]}), "dot-free"), (tiers, "default_tier")):
        with pytest.raises(ValueError, match=error):
            controller._exact_tiers(dict(tiers=bad, **({"default_tier": "bw"} if error == "dot-free" else {})), b"{}")
    raw = b'{"tiers": {"x": {"cases": {"c": {"balanced_selection": {"weight": 0.10000000000000000001}}}}}, "default_tier": "x"}'
    doc = json.loads(raw)
    controller._exact_tiers(doc, raw)
    assert doc["tiers"]["x"]["cases"]["c"]["balanced_selection"]["weight"] == "0.10000000000000000001"


def test_late_wire_dispatch_and_tail_admission(tmp_path, monkeypatch):
    """One CPU, 2 MiB. Use two roles per expert and one oversized dense matrix."""
    from prismaquant import pact_campaign_reconcile as controller

    units = {f"e{i}.{j}": dict(expert=i, rows=2304, cols=5120) for i in range(8) for j in range(2)}
    blocks = [dict(module="head", members=["head"]), dict(module="stack", members=list(units))]
    topo = absolute_pin(tmp_path, "topo", dict(blocks=blocks))
    platforms = ["aarch64-cuda", "x86_64-rocm"]
    plan = absolute_pin(tmp_path, "plan", dict(rank_shapes={"head": [248320, 2048]}, stacks={"stack": {}},
        fixed_members={}, expert_units=units, environment={"producers": dict.fromkeys(platforms, QWEN4_IMAGE)},
        topology_sha256=topo["sha256"]))
    options = dict(experts_per_shard=4, tail_experts_per_shard=2, producer_platforms=platforms)
    profile = dict(resources=dict(output_bytes=1, exclusive="gb10"))
    docs = dict(plan={}, execution=profile, draw=dict(wire=options))
    refs = dict(plan_inputs=plan, topology=topo)
    def graph():
        return plan_graph(monkeypatch, docs, tmp_path, "stage1", refs)
    big, tail, last = [f"wire[wire-stack-{suffix}]" for suffix in ("0-8", "8-12", "12-16")]
    head = "wire[wire-head-0-1]"
    profile["stages"] = {head: dict(memory_gib=64)}
    dag = graph()
    assert dag.parents["wire"] == ("plan", head, big, tail, last)
    assert dag.parents["stage1[b2-stack-12-16]"] == ("plan", "capture", last)
    req = dag.nodes[head].resource_req
    fleet = controller.dag_flux_backend
    assert req.exclusive == "gb10" and req.memory_gib == 64
    assert set(fleet.eligible_hosts_for(req, fleet._CAPACITY)) == {"sparky", "sparklina"}
    node = dag.nodes[big]
    assert node.resource_req.placement == "gpu" and node.resource_req.exclusive is None
    assert set(node.resource_req.eligible_hosts) == {"celestia", "sparky", "sparklina"}
    for full, half in ((big, tail), ("stage1[b2-stack-0-8]", "stage1[b2-stack-8-12]")):
        assert dag.nodes[full].resource_req.estimated_duration_s > dag.nodes[half].resource_req.estimated_duration_s > 0
        ready = {n: SimpleNamespace(spec=dag.nodes[n]) for n in (half, full)}
        scheduler = controller.Reconciler(dag, None, None, tmp_path)
        order = scheduler._ready(SimpleNamespace(bound=ready, records={}), controller.dag_flux_backend._CAPACITY)
        assert [name for name, _ in order] == [full, half]
    bound = {p: SimpleNamespace(spec=SimpleNamespace(node_key=codec.sha256(p))) for p in ("plan", "capture")}
    job = dag.bind(big, bound, dict(plan=refs, capture=dict(hessian_reference=plan)))
    assert "platform" not in job.request["spec"]["row"]
    for attempt, host in enumerate(("celestia", "sparky"), 1):
        dispatch = job.on_hosts(node, attempt, (host,))
        assert job.spec.node_key == dispatch.spec.node_key and job.digest != dispatch.digest
        row = dispatch.request["spec"]["row"]
        assert row["platform"] == ("x86_64-rocm" if attempt == 1 else "aarch64-cuda")
        assert row["inputs"].get("moe_batch_cap") == (8 if attempt == 1 else None)
        assert row["placement"]["flux_submit_args"] == ["--requires=host:" + host]
    assert "moe_batch_cap" not in job.request["spec"]["row"]["inputs"]
    with pytest.raises(ValueError, match="unadmitted"):
        dag.nodes[head].bind_host({}, ("celestia",))
    profile["stages"] = {"wire": dict(exclusive="gb10", estimated_duration_s=40), big: dict(estimated_duration_s=43)}
    req = graph().nodes[big].resource_req
    assert req.exclusive == "gb10" and set(req.eligible_hosts) == {"sparky", "sparklina"} and req.estimated_duration_s == 43
    profile["stages"] = {big: dict(placement="host:sparky")}
    req = graph().nodes[big].resource_req
    assert req.exclusive == "sparky" and req.eligible_hosts == ("sparky",)
    profile["stages"] = {big: dict(placement="host:sparky,sparklina")}
    req = graph().nodes[big].resource_req
    assert req.exclusive == "gb10" and set(req.eligible_hosts) == {"sparky", "sparklina"}
    profile["stages"] = {big: dict(placement="host:celestia")}
    req = graph().nodes[big].resource_req
    assert req.exclusive is None and req.eligible_hosts == ("celestia",)
    profile["stages"] = {"wire": dict(eligible_hosts=["sparky", "celestiaa"])}
    with pytest.raises(ValueError, match="unknown eligible wire host"):
        graph()
    profile["stages"] = {"wire": dict(eligible_hosts=["sparky", "celestia"])}
    assert graph().nodes[head].resource_req.eligible_hosts == ("sparky",)
    profile["stages"] = {head: dict(placement="host:celestia")}
    with pytest.raises(ValueError, match="no worker"):
        graph()
    profile["stages"] = {}
    docs["draw"]["stage1"] = {"tail_experts_per_shard": options.pop("tail_experts_per_shard")}
    assert graph().parents == dag.parents
    del docs["draw"]["stage1"]
    for invalid in (0, 5, 1.5, True, None):
        options["tail_experts_per_shard"] = invalid
        with pytest.raises(ValueError, match="tail_experts_per_shard"):
            graph()


def test_preview_authenticates_late_bound_completion(tmp_path):
    """One CPU, 8 MiB. Publish a real intent, attempt request, output tree and terminal pin."""
    from contextlib import closing
    from prismaquant import pact_campaign_reconcile as controller, pact_campaign_jobs as jobs

    records = {}
    fleet = controller.dag_flux_backend
    def submit(spec, *, after):
        path, digest, attempt = spec.argv[-3:]
        request = controller._doc(dict(path=path, sha256=digest))
        assert request["spec"]["row"]["platform"] == "x86_64-rocm"
        directory = Path(path).parent / attempt
        write(directory / "result", "data", b"produced")
        controller.publish_staged_json(directory / "completion.json", dict(key=spec.node_key, request=digest,
            attempt=spec.attempt, tree=controller._campaign_tree(directory / "result", "wire")))
        record = controller.SubmissionRecord(spec.node_key, "native")
        records[spec.node_key] = record
        return record
    backend = SimpleNamespace(submit=submit, reconcile=records.get, host_capacity=fleet._CAPACITY.copy,
        poll=lambda ids: {sid: fleet.JobStatus(controller.JobState.SUCCEEDED) for sid in ids},
        reclaim_expired_leases=lambda **kwargs: None)
    bind = jobs.wire_dispatch({"aarch64-cuda": ("sparky",), "x86_64-rocm": ("celestia",)}, None)
    node = controller.Node(("worker",), resource_req=controller.ResourceReq(gpus=1, placement="gpu"), bind_host=bind)
    graph = controller.CampaignGraph({"wire[x]": node}, root=tmp_path / "objects", store=controller.CampaignStore,
        prepare=lambda *_: dict(row=dict(name="x", inputs={})),
        accept=lambda stage, spec, root: dict(data=controller._file(root / "data")))
    with closing(controller.ControllerLedger(tmp_path / "ledger")) as ledger:
        run = controller.Reconciler(graph, backend, ledger, tmp_path / "pins")
        first = run.reconcile()
        result = run.reconcile()
    receipt = controller._doc(result.pins["wire[x]"])
    assert receipt["request"] == first.bound["wire[x]"].digest
    root = first.bound["wire[x]"].root
    assert controller._doc(dict(path=str(root / "request.json"), sha256=receipt["request"]))["spec"]["row"] == dict(name="x", inputs={})
    saved = controller.campaign_snapshot(dict(nodes=list(graph.nodes)), result, tmp_path)["attempts"]
    assert controller._preview_campaign(graph, {}, saved, lambda *_: {})["missing"] == []
    attempt = root / "request-1.json"
    original = attempt.read_bytes()
    attempt.chmod(0o600)
    attempt.write_bytes(b"{}")
    with pytest.raises(ValueError, match="saved request digest"):
        controller._preview_campaign(graph, {}, saved, lambda *_: {})
    attempt.write_bytes(original)
    attempt.chmod(0o444)
    path, = (tmp_path / "pins/intents").glob("*.json")
    path.write_bytes(codec.encoded(json.loads(path.read_bytes()) | dict(chosen_hosts=["sparky"])))
    with pytest.raises(ValueError, match="saved intent"):
        controller._preview_campaign(graph, {}, saved, lambda *_: {})


@pytest.mark.parametrize("stage,rank", [("measure", 0), ("stage4", 1)])
@pytest.mark.parametrize("tp,ep,stacks", [(1, 2, {"q": {}}), (2, 1, {}), (2, 1, {"q": {}})])
def test_launch_uses_flux_order_and_per_host_records(tmp_path, campaign_checkout, monkeypatch, stage, rank, tp, ep, stacks):
    """One CPU, 8 MiB. Build the actual job file. Intercept only the final launcher process."""
    from prismaquant import pact_campaign_reconcile as controller
    from tests.pact_v2_fixtures import BF

    model = tmp_path / "model"
    absolute_pin(model, "config.json", {})
    fmt = BF + "_R1024"
    topo = absolute_pin(tmp_path, "topo", dict(blocks=[dict(module="q", members=["q"], candidate_formats=[[fmt, fmt]])]))
    plan = absolute_pin(tmp_path, "plan", dict(model=str(model), architectures=[QWEN4_ARCH], shared_files={},
                        topology_sha256=topo["sha256"], tensor_parallel=tp, expert_parallel=ep, stacks=stacks))
    arm = dict(checkpoint=str(model), kind="teacher") if stage == "stage4" else dict(checkpoint=str(model),
        placement=dict(layout="uniform"), assignment=absolute_pin(tmp_path, "assignment", {"q": fmt}))
    config = dict(master_port=31337, env={"NCCL_IB_DISABLE": "1"}) if rank else {}
    spec = dict(plan_inputs=plan, topology=topo, measurement={}, image=QWEN4_IMAGE, arms={"arm": arm}, distributed=config)
    hosts = ["worker-z", "worker-a"]
    native = tmp_path / "native"
    absolute_pin(native, "active-allocation.json", dict(execution=dict(nodelist=hosts)))
    for key, value in dict(OUT=native, FLUX_TASK_RANK=rank, FLUX_TASK_LOCAL_ID=0, FLUX_JOB_NNODES=2,
                          FLUX_JOB_SIZE=2, NCCL_SOCKET_IFNAME="ambient", MASTER_ADDR="wrong").items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.setattr(controller.socket, "gethostname", lambda: hosts[rank] + ".fleet")
    launched = []
    monkeypatch.setattr(controller, "subprocess", SimpleNamespace(run=lambda argv, check, env: launched.append((argv, env))))
    record = native / hosts[rank]
    record.symlink_to(model)
    with pytest.raises(ValueError, match="record directory"):
        controller._measure(None, stage, spec, tmp_path / "bad")
    record.unlink()
    controller._measure(None, stage, spec, tmp_path / "ok")
    (argv, env), = launched
    assert record.is_dir() and env["PACT_CONTAINER_RECORD_DIR"] == str(record)
    launch = json.loads(argv[4])
    assert launch["distributed"] == dict(ep_size=ep, nodes=2, hosts=hosts, master_addr=hosts[0], master_port=29500,
                                         rank=rank, world_size=2, local_rank=0) | config
    row, = json.loads((tmp_path / "ok/jobs/jobs.json").read_bytes())
    assert (row["hosts"], row["tensor_parallel"], row["expert_parallel"]) == (2, tp, ep)
    monkeypatch.setenv("FLUX_TASK_RANK", str(1-rank))
    with pytest.raises(ValueError, match="Flux serving allocation"):
        controller._measure(None, stage, spec, tmp_path / "wrong")
    assert len(launched) == 1


@pytest.mark.parametrize("ep,degree", [(1, 1), (2, 0), (2, 3), (3, 2), (0, 2), (True, 2), (1, 2.0)])
def test_distributed_recipe_requires_whole_expert_groups(ep, degree):
    from prismaquant.pact_campaign_jobs import distributed_options
    with pytest.raises(ValueError, match="distributed"):
        distributed_options({}, ep, degree=degree)


def test_streamed_teacher_uses_one_private_job_in_a_tp2_campaign(tmp_path, campaign_checkout, monkeypatch):
    """One CPU, 8 MiB. Check the request and job without starting the container."""
    from prismaquant import pact_campaign_reconcile as controller

    model = tmp_path / "model"
    absolute_pin(model, "config.json", {})
    topo = absolute_pin(tmp_path, "topo", dict(blocks=[]))
    plan = dict(model=str(model), topology_sha256=topo["sha256"], tensor_parallel=2, stacks={},
                shared_files={}, architectures=[QWEN4_ARCH])
    parents = dict(plan=dict(plan_inputs=absolute_pin(tmp_path, "plan", plan), topology=topo))
    options = dict(image=QWEN4_IMAGE, arms=dict(gold=dict(kind="teacher", checkpoint=str(model))),
                   measurement=dict(teacher_reference_mode="streamed_native"))
    docs = dict(draw={}, plan=plan, selection=dict(stage4=options), execution=dict(distributed=dict(master_port=31337)))
    request = controller._prepare(docs, "stage4[gold]", parents)
    assert "distributed" not in request
    launched = []
    monkeypatch.setattr(controller, "subprocess", SimpleNamespace(run=lambda argv, check: launched.append(json.loads(argv[4]))))
    monkeypatch.setenv("FLUX_JOB_NNODES", "1")
    controller._measure(None, "stage4", request, tmp_path / "ok")
    row, = json.loads((tmp_path / "ok/jobs/jobs.json").read_bytes())
    assert (row["hosts"], row["tensor_parallel"]) == (1, 1) and "distributed" not in launched[0]
    with pytest.raises(ValueError, match="distributed launch"):
        controller._measure(None, "stage4", dict(request, distributed={}), tmp_path / "bad")
    monkeypatch.setenv("FLUX_JOB_NNODES", "2")
    with pytest.raises(ValueError, match="multi-device plan"):
        controller._measure(None, "stage4", request, tmp_path / "bad")
    assert len(launched) == 1


@pytest.mark.parametrize("bad", [dict(rank=1), dict(master_port=True), dict(master_port=80), dict(master_addr="a b"),
                                 dict(env={"PATH": "/wrong"}), dict(rdma_devices=["/dev/other"])])
def test_distributed_recipe_refuses_ambient_or_invalid_settings(bad):
    from prismaquant.pact_campaign_jobs import distributed_options
    with pytest.raises(ValueError, match="distributed"):
        distributed_options(bad, 2)


def test_stage4_accepts_a_teacher_only_in_its_requested_reference_mode(tmp_path):
    """One CPU, under 1 MiB. A streamed teacher runs no vLLM engine, so it records no tensor parallel runtime."""
    from itertools import count
    from prismaquant import pact_campaign_plan, pact_campaign_reconcile as controller
    from prismaquant.digests import bytes_sha256hex

    resident, streamed = controller.TEACHER_MODES
    plan = absolute_pin(tmp_path, "plan", dict(tensor_parallel=1, expert_parallel=1))
    model, outputs = "m" * 64, count()

    def accept(arm, doc, index, plan=plan, **measurement):
        out = tmp_path / f"out-{next(outputs)}"
        root = out / "work" / "stage4-gold"
        logits = write(root, "teacher_logits.json", codec.encoded(index))
        write(root, "arm.json", codec.encoded(dict(arm_name="gold", kind="teacher", verdict="pass",
                                                     teacher_logits=logits) | doc))
        request = dict(plan_inputs=plan, arms=dict(gold=dict(kind="teacher") | arm), measurement=measurement)
        return controller.accept("stage4", request, out)

    binding = dict(plan_inputs_sha256=plan["sha256"], model_sha256=model)
    vllm = dict(tp=1, ep=1)
    stream = dict(reference_mode=streamed, device="cuda")
    named = dict(teacher_reference_mode=streamed)
    for arm, measurement in ((named, {}), ({}, named)):
        accepted = accept(arm, binding | named | dict(runtime=stream), binding | dict(reference_mode=streamed), **measurement)
        assert controller._doc(accepted["teacher_logits"])["reference_mode"] == streamed
    accept({}, binding | dict(runtime=vllm), binding)
    accept(dict(teacher_reference_mode=resident), binding | dict(runtime=vllm), binding)
    for arm, doc, index, error in (
            ({}, binding | named | dict(runtime=stream), binding | dict(reference_mode=streamed), "reference mode differs"),
            (named, binding | dict(runtime=vllm), binding, "reference mode differs"),
            (named, binding | named | dict(runtime=vllm), binding | dict(reference_mode=streamed), "streamed teacher runtime"),
            (named, binding | named | dict(runtime=stream), binding, "plan or logits index"),
            (named, binding | named | dict(runtime=stream), binding | dict(reference_mode=streamed, model_sha256="0" * 64),
             "plan or logits index"),
            ({}, dict(binding, plan_inputs_sha256="0" * 64, runtime=vllm), binding, "plan or logits index"),
            ({}, dict(model_sha256=model, runtime=vllm), dict(model_sha256=model), "plan or logits index")):
        with pytest.raises(ValueError, match=error):
            accept(arm, doc, index)
    with pytest.raises(KeyError):  # A resident teacher still needs its vLLM runtime.
        accept({}, binding | dict(runtime=stream), binding)
    fixed = absolute_pin(tmp_path, "planned", dict(tensor_parallel=1, expert_parallel=1, **named))
    assert controller._teacher_mode({}, {}, controller._doc(fixed)) == streamed
    inherited = dict(binding, plan_inputs_sha256=fixed["sha256"])
    accept({}, inherited | named | dict(runtime=stream), inherited | dict(reference_mode=streamed), plan=fixed)
    for arm, measurement in ((dict(teacher_reference_mode=resident), {}), ({}, dict(teacher_reference_mode=resident))):
        with pytest.raises(ValueError, match="conflicting teacher reference mode"):
            accept(arm, inherited | dict(runtime=vllm), inherited, plan=fixed, **measurement)


def test_live_capacity_sizes_cpu_rows_and_recipe_limits_are_checked():
    """One CPU, under 1 MiB. A smaller live host caps the default cores. A recipe limit is always checked."""
    from dataclasses import replace
    from prismaquant import pact_campaign_reconcile as controller

    small = {h: replace(c, cores=4) for h, c in controller.dag_flux_backend._CAPACITY.items()}
    profile = dict(resources=dict(output_bytes=1))
    assert controller._stage_resources(profile, "solve[a]").cores == controller.DEFAULT_CPU_CORES
    assert controller._stage_resources(profile, "solve[a]", capacities=small).cores == 4
    assert [controller._limits({}, live)["max_concurrent"] for live in (True, False)] == [None, 8]
    assert controller._limits(dict(max_concurrent=3), True)["max_concurrent"] == 3
    for bad in (None, 0, True, "8"):
        with pytest.raises(ValueError, match="max_concurrent"):
            controller._limits(dict(max_concurrent=bad), True)


def test_reconcile_forwards_stage1_sequence_batch_only_to_stage1():
    from prismaquant import pact_campaign_reconcile as controller

    refs = {k: dict(path=f"/x/{k}.json", sha256=ch * 64) for k, ch in (("plan_inputs", "a"), ("topology", "b"),
                                                                        ("hessian_reference", "c"), ("shard", "d"))}
    parents = {
        "plan": {"plan_inputs": refs["plan_inputs"], "topology": refs["topology"]},
        "capture": {"hessian_reference": refs["hessian_reference"]},
        "stage1[s0]": {"shard/s0": refs["shard"]},
    }
    docs_base = {"draw": {"wire": {}, "capture": {}, "stage1": {"measurement": {"k_probes": 2}}}}
    docs_ov = {"draw": {"wire": {}, "capture": {}, "stage1": {"measurement": {"k_probes": 2, "sequence_batch": 4}}}}
    assert controller._prepare(docs_base, "wire[s0]", parents) == controller._prepare(docs_ov, "wire[s0]", parents)
    assert controller._prepare(docs_base, "capture", parents) == controller._prepare(docs_ov, "capture", parents)
    s1_base = controller._prepare(docs_base, "stage1[s0]", parents)
    s1_ov = controller._prepare(docs_ov, "stage1[s0]", parents)
    assert "sequence_batch" not in s1_base["measurement"] and s1_ov["measurement"]["sequence_batch"] == 4
    assert s1_base["plan_inputs"] == s1_ov["plan_inputs"]
    join_base = controller._prepare(docs_base, "stage1", {"plan": parents["plan"], "stage1[s0]": parents["stage1[s0]"]})
    join_ov = controller._prepare(docs_ov, "stage1", {"plan": parents["plan"], "stage1[s0]": parents["stage1[s0]"]})
    assert "sequence_batch" not in join_base and join_ov["sequence_batch"] == 4
