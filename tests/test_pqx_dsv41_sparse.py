"""Sparse DSV4.1 jobs on a CPU. Two cores, under 2 GiB, synthetic weights and no network."""
from contextlib import nullcontext
from copy import deepcopy
import os
import shutil
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from prismaquant import pact_campaign_reconcile as controller, pact_sparse_select as select, pqx_b2_receipts as b2, pqx_dsv41_dag as dag
from prismaquant import pqx_dsv41_sparse as sparse, pqx_dsv41_workers as worker, urtq_encode_fast as fast, urtq_spec
from prismaquant.pact_campaign_prices import _validate_doc_routing_evidence, assemble_pqx_prices, verify_pqx_routing_prior
from prismaquant.pqx_sparse_prices import sparse_pool_prices
from tests import pqx_dsv41_fixtures as tensors
from tests.dag_fixtures.pqx_dsv41_dag import (
    A, GUARD, LIMITS, NUMERICS, fake_b2, fake_encode, make_world, pin, put, sample, write_capture,
)
from tests.dag_fixtures.pqx_dsv41_sparse import BUDGET, CAPTURE, DIGESTS, SimplePhases, Store, plan_for, shape_of, work_spec
from tests.urtq_tile_backend import TileBackend

R1, R15, R2, R25 = (urtq_spec.format_urtq_name(r) for r in (1, 1.5, 2, 2.5))
METHOD = dict(draw_role="b2_fit", probe_distribution="rademacher", temperature=1, seed=12, probes=1,
              seq_len=8, draw_sha256=A, mask_sha256=A, contract=b2.CONTRACT, writer_sha256=A)


def test_sparse_plan_persists_strata_and_charges_only_real_encodes():
    plan = plan_for()
    w0, w1 = plan["waves"]
    assert plan["schema"] == "dsv41.dag.v6"
    assert w0["panel"]["0"] == dict(experts=6, expert_ids=list(range(6)), certainty=[0], random=[3])
    assert w0["codec_family"]["1088"] == "MXFP4_NATIVE"
    assert w0["cost_summary"]["charged_expert_rungs"] == 12  # Six anchors plus two experts at three more rates.
    assert w0["cost_summary"]["total_grid_expert_rungs"] == 24
    assert w0["cost_summary"]["charged_fraction"] == 0.5
    assert w1["cost_summary"]["charged_leaf_cells"] == 12
    assert w1["units"][0]["fill_cells"] == [[1, 512], [2, 384]]
    assert plan["cell_states"]["0"][1] == ["encoded"] * 3 + ["not_encoded", "zero_encode_native"]
    assert plan["cell_states"]["0"][4] == ["encoded"] + ["not_encoded"] * 3 + ["zero_encode_native"]
    assert not any(4.25 in u.get("rates", ()) for u in plan["units"])
    dag._check_pool_plan(plan, dict(layers=1))


def test_new_codec_metadata_cannot_dispatch_as_urtq1_or_change_source(tmp_path):
    plan = plan_for(native=False)
    unit = plan["units"][-1]
    spec = work_spec(tmp_path, plan, unit)
    assert plan["cell_states"]["0"][4] == ["encoded"] + ["not_encoded"] * 3
    with pytest.raises(ValueError, match="source"):
        dag.encode_plan(dict(spec, source_tensors_sha256="e" * 64))
    with pytest.raises(ValueError, match="rate capability"):
        dag.encode_plan(dict(spec, allow_v11=True))
    with pytest.raises(ValueError, match="explicit expert IDs"):
        dag.encode_plan(dict(plan_doc=dict(menus=plan["menus"]), unit=unit))
    with pytest.raises(ValueError, match="work unit"):
        dag.encode_plan(dict(spec, unit=dict(unit, expert_ids=[True, 2])))
    wave = deepcopy(plan["waves"][-1])
    del wave["codec_family"]
    with pytest.raises(ValueError, match="codec_family"):
        dag.encode_plan(dict(spec, selective_manifest=put(tmp_path / "missing.json", wave)))
    dag.encode_plan(spec)
    Path(spec["selective_manifest"]["path"]).write_bytes(b"{}")
    with pytest.raises(ValueError, match="SHA-256"):
        dag.encode_plan(spec)
    for wave in plan["waves"]:
        wave["codec_family"].update({"384": "PAIR_W16", "512": "MXFP4_LATTICE"})
    encode = dict(menus=plan["menus"], experts=6, o_groups=1, depth_layers=[0])
    mixed = dag.make_sparse_plan(dict(layers=1), encode, plan["waves"], source_tensors_sha256=A)
    with pytest.raises(ValueError, match="unsupported sparse encoder"):
        dag.encode_plan(work_spec(tmp_path, mixed, mixed["units"][-1]))
    with pytest.raises(ValueError, match="unsupported federated codec"):
        sparse.expert_rate_batch(mixed["waves"][1], unit["id"])


@pytest.mark.parametrize("change", ["panel", "fill", "wave", "zero", "state", "unit", "name", "time", "family",
                                    "seed", "price_mode", "probes", "duplicate", "order", "roster"])
def test_sparse_work_refuses_mixed_identity_or_impossible_state(change):
    plan = plan_for()
    w0, w1 = plan["waves"]
    unit = w1["units"][0]
    if change == "panel":
        w1["panel"]["0"]["random"] = [4]
    elif change == "fill":
        unit["cells_by_kind"]["fill"][0][0] = 0
    elif change == "wave":
        unit["cells_by_kind"]["anchor"] = unit["cells_by_kind"].pop("winner")
    elif change == "zero":
        w0["codec_family"]["256"] = "MXFP4_NATIVE"
    elif change == "state":
        plan["cell_states"]["0"][4][1] = "encoded"
    elif change == "unit":
        plan["units"][-1]["expert_ids"] = [1, 2, 4]
    elif change == "name":
        unit["unit_id"] = "L00-w1-r256-b000"
    elif change == "time":
        w1["packer"]["seconds_per_expert_rung"] = 150
        unit["predicted_seconds"] = 612
    elif change == "seed":
        w1["panel_seed"] += 1
    elif change == "price_mode":
        w1["price_mode"] = select.PRICE_MODE_FROZEN_RANK1
    elif change == "probes":
        w1["b2_probes"] += 1
    elif change == "duplicate":
        w2 = deepcopy(dict(w1, wave=2))
        w2["units"][0]["wave"] = 2
        w2["units"][0]["unit_id"] = unit["unit_id"].replace("-w1-", "-w2-")
        select.validate_selective_encode_manifest(w2)
        plan["waves"].append(w2)
    elif change == "order":
        plan["waves"].reverse()
    elif change == "roster":
        plan["experts"] += 1
    else:
        w1["codec_family"]["384"] = "PAIR_W16"
    if change in {"panel", "seed", "price_mode", "probes", "family", "duplicate", "order", "roster"}:
        reason = {"order": "wave order", "duplicate": "duplicate or native", "roster": "incomplete"}.get(change, "frozen Wave-0")
        with pytest.raises(ValueError, match=reason):
            sparse.routed_layout(plan["waves"], 1, plan["experts"], A)
    with pytest.raises(ValueError):
        dag._check_pool_plan(plan, plan)


def test_existing_dag_dispatches_one_pinned_pack_and_charges_its_time(tmp_path):
    world = make_world(tmp_path)
    layers = (0, 1, 2)
    panel = select.Wave0Panel(layers, dict.fromkeys(layers, tuple(range(6))), dict.fromkeys(layers, (0,)),
                              dict.fromkeys(layers, (3,)), (256, 384, 512), (256,), 42)
    w0 = select.build_selective_encode_manifest(wave=0, panel=panel, packer=select.PackerConfig(),
                                                requested_cells_by_layer={l: panel.cell_kind_map(l) for l in layers})
    w1 = select.build_selective_encode_manifest(wave=1, panel=panel, requested_cells_by_layer={1: {(1, 384): "winner", (4, 512): "winner"}},
                                                packer=select.PackerConfig(seconds_per_expert_rung=30., allow_fill=True))
    refs = [put(tmp_path / f"w{i}.json", m) for i, m in enumerate([w0, w1])]
    enc = dict(menus=dict(world.encode["menus"], routed=[1, 1.5, 2]), experts=6, o_groups=2, depth_layers=[0, 2],
               selective_manifests=[dict(r, path=Path(r["path"]).name) for r in refs])
    until = "dsv41_encode"
    def build(encode):
        _, docs, builder, *_ = controller._family(Path(world.recipe(encode=encode)), until)
        return builder(docs, tmp_path / "out", until)

    first = build(dict(enc, selective_manifests=enc["selective_manifests"][:1]))
    _, docs, builder, *_ = controller._family(Path(world.recipe(encode=enc)), until)
    graph = builder(docs, tmp_path / "out", until)
    def keys(g):
        bound, accepted = {}, {}
        for name in g.nodes:
            job = g.bind(name, bound, accepted)
            bound[name] = job
            accepted[name] = job.accepted({k: dict(path=f"/{job.spec.node_key}/{k}", sha256=job.spec.node_key)
                                           for k in ("plan", "capture", "depth", "parity", "unit")})
        return {name: job.spec.node_key for name, job in bound.items()}

    before, after = keys(first), keys(graph)
    assert before["dsv41_capture"] != after["dsv41_capture"] and before[until] != after[until]
    assert before["dsv41_depth_gate"] != after["dsv41_depth_gate"]
    old = [n for n in before if n.startswith("dsv41_encode[")]
    assert len(old) >= 10 and all(before[n] == after[n] for n in old)
    assert {graph.nodes[n].any_after for n in old} == {("dsv41_capture",), ("dsv41_depth_gate",)}
    assert all("-r256_384_512-" in n for n in graph.parents["dsv41_parity[L00-spark]"] if "-w0-" in n)
    pins = dict(docs["pins"], method=dict(docs["pins"]["method"], probes=2))
    with pytest.raises(ValueError, match="sparse probe count"):
        dag.make_plan_for_spec(dict(layers=3), dict(docs, pins=pins))
    plan = graph.prepare("dsv41_capture", {})["plan"]
    plan_pin = put(tmp_path / "accepted.json", plan)
    node, = [n for n in graph.parents[until] if "-w1-" in n]
    assert graph.nodes[node].resource_req.estimated_duration_s == 132
    assert graph.nodes[node].cache_group == "dsv41_source:L01"
    spec = graph.prepare(node, dict(dsv41_capture=dict(plan=plan_pin)))
    assert spec["unit"]["expert_ids"] == [1, 4] and spec["unit"]["rates"] == [1.5, 2]
    assert dag.encode_plan(spec)["menus"] == plan["menus"]
    put(tmp_path / "accepted.json", dict(plan, waves=[w0]))
    assert dag.encode_plan(spec)["groups"] == 2
    put(tmp_path / "w1.json", w0)
    with pytest.raises(ValueError, match="SHA-256"):
        dag.encode_plan(spec)
    with pytest.raises(ValueError, match="SHA-256"):
        builder(docs, tmp_path / "out", until)


def test_federation_preserves_one_packed_unit_and_exact_per_rate_ownership():
    manifest = plan_for()["waves"][1]
    unit, = manifest["units"]
    batch = sparse.expert_rate_batch(manifest, unit["unit_id"])
    assert batch["kind"] == "EXPERT_RATE_ENCODE" and batch["operation"] == "routed_moe_encode"
    assert batch["predicted_seconds"] == 132
    assert [(j["layer"], j["expert"], j["rate_label"], j["provenance"]) for j in batch["jobs"]] == [
        (0, 1, R15, "winner"), (0, 1, R2, "fill"), (0, 2, R15, "fill"), (0, 2, R2, "guard_fallback")]
    assert sparse.unit_from_expert_rate_batch(manifest, dag.parse_dsv41_json(dag.encode_dsv41_json(batch))) == unit
    jobs = batch["jobs"]
    for bad in (jobs[:-1], jobs[::-1], jobs + jobs, [dict(jobs[0], expert=True), *jobs[1:]]):
        with pytest.raises(ValueError, match="batch"):
            sparse.unit_from_expert_rate_batch(manifest, dict(batch, jobs=bad))
    manifest["panel_seed"] += 1
    with pytest.raises(ValueError, match="batch"):
        sparse.unit_from_expert_rate_batch(manifest, batch)


@pytest.fixture
def encode(monkeypatch, tmp_path, request):
    refused_leaf = getattr(request, "param", None)

    def leaves(_, layer, experts):
        names = [f"layers.{layer}.ffn.experts.{e}.{w}" for e in experts for w in ("w1", "w3", "w2")]
        return {x: (x, 0, tuple(shape_of(x)), x) for x in names}

    def batch(group):
        if refused_leaf == "real":
            return dict(w={x: real_input(x)[0] for x in group}, price=dict.fromkeys(group, (None, "unit (routed policy)")),
                        gram={x: real_input(x)[1] for x in group}, provenance={})
        return dict(w={x: x for x in group}, price=dict.fromkeys(group, (None, "unit (routed policy)")),
                    gram=dict.fromkeys(group, (None, 1, None)), provenance={})

    def encoded(_, names, factors, rate, **kw):
        for name in names:
            e = int(name.split(".")[4])
            seed = 1000 * e + 100 * int(name[-1]) + int(4 * rate)
            g = torch.Generator().manual_seed(seed)
            n, k = shape_of(name)
            planes = {"ext.trellis": torch.randint(-32768, 32768, (k // 16, n // 16, int(16 * rate)), dtype=torch.int16, generator=g),
                      "urtq1": torch.tensor(urtq_spec.URTQ1_MARKER, dtype=torch.int32),
                      "su": torch.ones(k, dtype=torch.float16), "sv": torch.ones(n, dtype=torch.float16)}
            worst = 2.5 if refused_leaf in (name, "all") or (e == 2 and rate == 2 and name.endswith("w2")) else 0.2
            yield SimpleNamespace(tensors=planes, scale_dtype="fp16", beta=1, sigma_reg=0, floored_rows=0, proxy_error=.5,
                                  guard=SimpleNamespace(record=lambda worst=worst: dict(rel_frob=.2, max_row_rel_frob=worst, reasons=[])))

    q = SimpleNamespace(COLLAPSE_REL_FROB=.5, COLLAPSE_ROW_REL_FROB=2., COLLAPSE_ROW_MIN_REL_FROB=.35,
                        factor_gram=lambda *a, **kw: None, DeviceEncoderContext=lambda *a, **kw: None,
                        encode_urtq_batch=lambda *a, **kw: list(encoded(*a, **kw)))
    if refused_leaf == "real":
        q = fast
        context = fast.DeviceEncoderContext
        monkeypatch.setattr(fast, "DeviceEncoderContext", lambda *a, **kw: context(*a, backend=TileBackend(), **kw))
    c = SimpleNamespace(strict_ieee_fp32_matmul=nullcontext, live_memory=lambda: (0, 0, 0, 1))
    common = SimpleNamespace(C=c, Q=q, Store=Store, leaves=leaves, Phases=lambda _: SimplePhases())
    monkeypatch.setattr(worker, "_attach", lambda _: (common, None))
    monkeypatch.setattr(worker, "_open_source", lambda spec, *_: ({}, None, spec["digests"], False))
    monkeypatch.setattr(worker, "Inputs", lambda *_: SimpleNamespace(checked=[], bank=lambda _: None, batch=batch,
        contract=None, factor=lambda owner, gram: q.factor_gram(gram[0], gram[1], is_moe_expert=True, prior=gram[2])))
    monkeypatch.setattr(worker, "gpu_memory", lambda *_: dict(sample(BUDGET["booked_gib"]), budget=BUDGET))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setenv("WSC_HOST", "sparky")
    monkeypatch.setenv("WSC_JOB", "cpu-fixture")
    monkeypatch.setenv("WSC_IMAGE_ID", "fixture-image")
    monkeypatch.setenv("WSC_WHEEL_SHA", A)

    def execute(output, plan, unit, digests=DIGESTS, capture=CAPTURE):
        spec = dict(work_spec(output.parent, plan, unit), op="encode", guard=GUARD, budget=BUDGET,
                    digests=digests, capture=capture, harness={}, numerics_sha256=NUMERICS,
                    code_sha256=dag.encode_code_sha256(NUMERICS, {}, plan=plan), host=dict(name="sparky", batch=4, max_tiles=16),
                    host_pins=dict(spark=dict(image_id="fixture-image", wheel_sha256=A)),
                    policy={"sparky": dict(kind="spark", stages=["encode"], max_experts=4)})
        telemetry = SimpleNamespace(span=lambda *a, **kw: nullcontext({}), path=tmp_path / "events.jsonl")
        worker.encode(spec, output, telemetry, device="cpu")
        ref = dag.accept_dsv41("dsv41_encode", spec, output)["unit"]
        return dag.load_dsv41_json(**ref)[0]
    return execute


def real_input(leaf):
    n, k = shape_of(leaf)
    rng = torch.Generator().manual_seed(13 * int(leaf.split(".")[4]) + int(leaf[-1]))
    x = torch.randn(192, k, generator=rng)
    return torch.randn(n, k, generator=rng) * .1, (x.T @ x, 192, None)


@pytest.mark.parametrize("encode", ["real"], indirect=True)
def test_one_expert_has_identical_bytes_with_and_without_a_nonadjacent_peer(tmp_path, encode):
    def render(tag, limit):
        plan = plan_for(limit=limit, second=False)
        unit = next(u for u in plan["units"] if 3 in u.get("expert_ids", []))
        return encode(tmp_path / tag, plan, unit)
    single, pair = render("single", 1), render("pair", 4)
    assert single["unit"]["expert_ids"] == [3] and pair["unit"]["expert_ids"] == [0, 3]
    expected = {f"e003-R{q}.safetensors" for q in (256, 384, 512, 640)}
    assert single["files"].keys() == expected
    assert pair["files"].keys() == expected | {f.replace("003", "000") for f in expected}
    ctx = fast.DeviceEncoderContext("cpu", max_tiles=7)
    dense = {}
    for role in ("w1", "w3", "w2"):
        inputs = [real_input(f"{STACK}.{e}.{role}") for e in range(6)]
        factors = [fast.factor_gram(h, n, is_moe_expert=True) for _, (h, n, _) in inputs]
        for r in (1, 1.5, 2, 2.5):
            batch = fast.encode_urtq_batch(ctx, [w for w, _ in inputs], factors, r)
            assert not torch.equal(batch[0].tensors["ext.trellis"], batch[3].tensors["ext.trellis"])
            dense.update({f"{STACK}.3.{role}|{urtq_spec.format_urtq_name(r)}.{k}": v for k, v in batch[3].tensors.items()})
    for file in expected:
        assert (tmp_path / "single" / file).read_bytes() == (tmp_path / "pair" / file).read_bytes()
        assert single["files"][file] == pair["files"][file]
        data = load_file(tmp_path / "pair" / file)
        assert len(data) == 12
        for k, v in data.items():
            assert tensors.raw(v) == tensors.raw(dense.pop(k))
    assert not dense


@pytest.mark.parametrize("encode", ["real"], indirect=True)
def test_expert_major_unit_has_the_bytes_of_one_job_for_each_rate(tmp_path, encode, monkeypatch):
    """One factor serves all rates of an expert, and the batch of a rate has only the experts that need it (#6661)."""
    from prismaquant.pqx_dsv41_contract import ROUTED_ENCODER, factor_dsv41_gram
    from prismaquant.pqx_dsv41_probe_select import build_probe_wave1_manifest, new_units

    factored = []

    def batch(group):
        return dict(w={x: real_input(x)[0] for x in group}, price=dict.fromkeys(group, (None, "unit (routed policy)")),
                    gram={x: (torch.zeros_like(real_input(x)[1][0]), 0, real_input(x)[1][0]) for x in group},
                    provenance={x: dict(numeric_contract=ROUTED_ENCODER) for x in group})

    def factor(owner, gram):
        factored.append(owner)
        return factor_dsv41_gram(fast, *gram, owner.rsplit(".", 1)[1])
    monkeypatch.setattr(worker, "Inputs", lambda *_: SimpleNamespace(checked=[], bank=lambda _: None, batch=batch, contract=ROUTED_ENCODER, factor=factor))
    context = fast.DeviceEncoderContext
    monkeypatch.setattr(fast, "DeviceEncoderContext", lambda *a, allow_v11, **kw: context(*a, **kw))  # The CPU backend has no quarter-rate search.
    section = dict(experts=6, o_groups=1, depth_layers=[0], allow_v11=True, codec_family={"256": "URTQ1", "384": "URTQ1", "512": "URTQ1", "832": "MXL1"},
                   menus=dict(attn=[3], shared=[3], head=[5], routed=[1, 1.5, 2, 3.25]))
    plan = sparse.make_probe_plan(dict(layers=1), section, {n: dict(path=f"/seed/{n}", sha256=A) for n in ("head", "L00-dense")}, source_tensors_sha256=A)
    packer = dict(max_unit_seconds=420, setup_seconds=30, seconds_per_expert=1.2, seconds_per_expert_rung=dict(URTQ1=3.5, MXL1=3.0), max_experts_per_unit=4)

    def render(tag, winners):
        grown = sparse.rebuild_probe_plan(plan, build_probe_wave1_manifest(winners, plan, packer, {}))
        unit, = new_units(grown)
        factored.clear()
        record = encode(tmp_path / tag, grown, unit)
        assert sorted(factored) == sorted(dag.leaves_of(unit, grown)) and record["unit"] == unit and {(x, r) for x, r, _ in record["cells"]} == dag.cells(unit, grown)
        return {f: (tmp_path / tag / f).read_bytes() for f in record["files"]}
    winners = [(0, 0, 256), (0, 0, 512), (0, 3, 384), (0, 3, 512), (0, 5, 256)]
    together, apart = render("together", winners), {}
    for i, cell in enumerate(winners):
        apart |= render(f"alone{i}", [cell])
    assert together == apart and together.keys() == {f"e{e:03d}-R{q}.safetensors" for _, e, q in winners}


STACK = "layers.0.ffn.experts"


def checkpoint(root, change=None):
    cfg = tensors.text_config(hidden_size=32, moe_intermediate_size=64, n_routed_experts=6)
    source = {k: v for k, v in tensors.source_tensors(cfg).items() if k.startswith(STACK + ".")}
    if change:
        key, dtype, shape = change
        source[f"{STACK}.1.w1.{key}"] = dtype, shape, bytes(np.prod(shape))
    tensors.write_source(root, cfg, source, shards=2)
    sums = {p.name: dag.file_sha(p) for p in root.glob("*.safetensors")}
    digests = dict(config_sha256=dag.file_sha(root / "config.json"), index_sha256=dag.file_sha(root / "model.safetensors.index.json"))
    ref = put(root / "source_tensors.json", dict(schema="dsv41.source_tensors.v1", index_sha256=digests["index_sha256"],
              shards=sums, tensors={k: tensors.sha(v[2]) for k, v in source.items()}))
    shared = dict(path=str(root), shards={name: f"{s.st_size} {s.st_mtime_ns} {s.st_ctime_ns}"
                                          for name in sums for s in [(root / name).stat()]})
    return digests, ref, dict(shared=shared, tensors=ref["path"])


@pytest.fixture
def sealed(tmp_path, encode, request):
    digests, source, native = checkpoint(tmp_path / "source")
    options = getattr(request, "param", {})
    plan = plan_for(source=source["sha256"], **(options if isinstance(options, dict) else dict(native=options)))
    world = make_world(tmp_path)
    pins = world.pins
    pins.update(source=digests, source_tensors_sha256=source["sha256"])
    world.runtime.update(model=native["shared"]["path"], source_tensors=source["path"])
    pins["capture"].update(layers=1, fishers=[dict(rows=[0, 2], parts=[[0, 1]])])
    gen, sha = write_capture(tmp_path / "capture", pins)
    capture = dict(sha256=sha, root=str(tmp_path / "capture"))
    code = dag.encode_code_sha256(NUMERICS, {}, plan=plan)
    refs, units = {}, {}
    generator = torch.Generator().manual_seed(11)
    renderer = SimpleNamespace(planes=lambda k, n, r: tensors.urtq1(generator, k, n, r),
                               write_shard=tensors.write_shard, tensors_sha256=tensors.tensors_sha256)
    for unit in plan["units"]:
        output = tmp_path / "encoded" / unit["id"]
        shapes = {x: shape_of(x) for x in dag.leaves_of(unit, plan)}
        for leaf, (n, k) in shapes.items():
            units[leaf] = dict(in_features=k, out_features=n, structure="routed_moe" if ".experts." in leaf else "dense")
        if unit["kind"] == "experts":
            encode(output, plan, unit, digests, capture)
        else:
            spec = dict(unit=unit, plan_doc=plan, digests=digests, capture=capture, code_sha256=code)
            fake_encode(spec, output, dict(WSC_HOST="sparky", WSC_JOB="cpu-fixture"), shapes=shapes, renderer=lambda: renderer)
        refs[unit["id"]] = pin(output / "unit.json")
    ref = put(tmp_path / "plan.json", plan)
    binding = dict(plan=ref, capture=capture, generation_id=gen["generation_id"], pins=pins)
    seal = dict(binding, op="seal", units=refs, depth=dict(sha256=A), code_sha256=code)
    if sparse.has_native(plan):
        seal["native_source"] = native
    dag.seal_pool(seal, tmp_path)
    spec = dict(binding, **dag.accept_dsv41("dsv41_encode", seal, tmp_path), budget=BUDGET,
                runtime=world.runtime, b2=world.tuning)
    _, pool = dag.open_pool(spec)
    release = dict(units=units, expert_units={x: dict(tensor=x + ".weight") for x in units if ".experts." in x},
                   source_keys={x: x + ".weight" for x in units if ".experts." not in x})
    evidence = dict(digests, bound=pool.bound, pool_manifest_sha256=pool.sha256, guard=GUARD,
                    source_tensors_sha256=source["sha256"], b2=METHOD)
    return SimpleNamespace(plan=plan, spec=spec, pool=pool, release=release, evidence=evidence, seal=seal, gen=gen)


def test_seal_binds_plan_anchors_source_and_each_expert_file(sealed):
    pool, spec = sealed.pool, sealed.spec
    path = pool.root / "POOL_MANIFEST.json"
    doc = dag.read(path)
    assert doc["schema"] == "dsv41.pool_manifest.v2" and doc["plan"] == sealed.plan
    assert doc["anchor_candidates"] == [["down", 256], ["gate", 256], ["up", 256]]
    for change in (dict(source_tensors_sha256="f" * 64), dict(method=dict(METHOD, probes=2))):
        with pytest.raises(ValueError, match="source or probe"):
            dag.open_pool(dict(spec, pins=dict(spec["pins"], **change)))
    unit = sealed.plan["units"][-1]
    payload = pool.root / unit["id"] / "e001-R384.safetensors"
    data = payload.read_bytes()
    previous = payload.stat()
    payload.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    os.utime(payload, ns=(previous.st_atime_ns, previous.st_mtime_ns - 1_000_000_000))
    with pytest.raises(ValueError, match="tensor digest"):
        dag.accept_dsv41("dsv41_encode", sealed.seal, pool.root.parent)
    with pytest.raises(ValueError, match="tensor digest"):
        dag.seal_pool(sealed.seal, pool.root.parent / "again")
    doc["anchor_candidates"].append(["up", 384])
    new = put(path, doc)
    with pytest.raises(ValueError, match="C_0"):
        dag.open_pool(dict(spec, pool=new))[1].layer(0)
    with pytest.raises(ValueError, match="C_0"):
        b2.read_pool(pool.root, sealed.release, dict(sealed.evidence, pool_manifest_sha256=new["sha256"]), workers=1)


@pytest.fixture
def scored(sealed, tmp_path, monkeypatch):
    def read(path, sha):
        dag.dsv41_header(path, sha)
        return load_file(path)

    monkeypatch.setitem(sys.modules, "dsv41_common", SimpleNamespace(read_tensors=read))
    monkeypatch.setattr(worker, "_source_reader", lambda *_: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(worker.PoolDeltas, "sources", lambda *_: [])
    monkeypatch.setattr(worker.PoolDeltas, "original", lambda self, leaf, raw: torch.zeros(shape_of(leaf)))
    monkeypatch.setattr(worker.RenderB2, "made", {})
    request = put(tmp_path / "spec.json", sealed.spec)["path"]
    units = sealed.release["units"]
    order = ["head", *sorted(sealed.release["expert_units"]), *(x for x in units if x != "head" and ".experts." not in x)]
    receipts = []
    for i in range(2):
        with worker.PoolDeltas(request, SimpleNamespace(model=None, rows={}), {}, "cpu", [-1, 0]) as deltas:
            score = worker.RenderB2(deltas, 1, 1)
            for leaf in order:
                if ".experts.5." in leaf:
                    continue
                n, k = shape_of(leaf)
                # Basis vectors isolate one coefficient of the decoded matrix.
                x, dy = torch.zeros(1, k), torch.zeros(1, n)
                x[0, 0], dy[0, 0] = 1, 1 + i / 16
                score(leaf, 0, x, dy, torch.tensor([0]))
            got = score.take()
        receipts.append(dict(schema=b2.SCHEMA, rows=[i, i + 1], active_targets=1, evidence=sealed.evidence,
                             b2=got["b2"], contributing=got["contributing"], renders=got["renders"]))

    def cost():
        return b2.pool_cost_document(sealed.release, A, sealed.pool.root, receipts, sealed.evidence, [1, 1], workers=1)

    return receipts, cost


@pytest.mark.parametrize("sealed", [False, True], indirect=True, ids=["urtq1", "native-anchor"])
def test_sparse_b2_scores_physical_cells_and_preserves_unknowns(sealed, scored):
    receipts, cost = scored
    doc = cost()
    ev = _validate_doc_routing_evidence(doc, sealed.release["expert_units"], sealed.release["units"])
    assert ev["schema"] == "prismaquant.pqx_routing_evidence.v2"
    assert ev["stacks"][STACK]["cells"] == [["down", R1], ["gate", R1], ["up", R1]]
    leaf = f"{STACK}.1.w1"
    render = doc["per_unit"][leaf][R15]["render"]
    data = load_file(sealed.pool.root / render["file"])
    weight = urtq_spec.render_urtq1(*(data[f"{leaf}|{R15}.{name}"] for name in ("ext.trellis", "su", "sv")), 1.5)
    assert receipts[0]["b2"][leaf][R15] == float(weight[0, 0]) ** 2 / 2 > 0
    assert set(receipts[0]["b2"][f"{STACK}.4.w2"]) == {R1}
    assert R2 not in receipts[0]["b2"][f"{STACK}.2.w2"]
    result = sparse_pool_prices(doc)
    raw, prices, mask = result.observed_b2[0], result.planned_b2[0], result.available_mask[0]
    assert mask[:, :4].tolist() == [[True] * 4, [True, True, True, False], [True, True, False, False],
                                    [True] * 4, [True, False, False, False], [True, False, False, False]]
    assert np.isnan(prices[~mask]).all() and np.isnan(raw[:, 4, 1:4]).all()
    assert np.isnan(raw[0, 2, 2]) and np.isfinite(raw[1:, 2, 2]).all()
    if 1088 in result.surface.anchor_rungs:
        assert mask[:, 4].all() and (raw[:, :, 4] == 0).all() and (prices[:, 4] == 0).all()
    else:
        assert prices.shape == (6, 4) and (prices[mask] > 0).all()
    assert (raw[:, 5, 0] == 0).all() and prices[5, 0] > 0
    assert ev["unit_exposure"][f"{STACK}.5.w2"] == 0 and ev["unit_exposure"][leaf] == 2


@pytest.mark.parametrize("encode", [f"{STACK}.4.w2"], indirect=True)
def test_no_admitted_encode_keeps_exposure_and_only_native_is_available(sealed, scored):
    receipts, cost = scored
    unit = next(u for u in sealed.plan["units"] if 4 in u.get("expert_ids", []))
    leaf = f"{STACK}.4.w2"
    assert sealed.pool.record(unit)["without_rate"] == [leaf]
    assert receipts[0]["b2"][leaf] == {} and receipts[0]["contributing"][leaf] == 1
    doc = cost()
    assert doc["sparse_evidence"]["C_0"]["0"] == [["gate", 256], ["up", 256]]
    prices = sparse_pool_prices(doc)
    assert prices.available_mask[0][4].tolist() == [False] * 4 + [True]
    assert np.isnan(prices.planned_b2[0][4, :4]).all() and prices.planned_b2[0][4, 4] == 0
    for key in ("b2", "contributing"):
        del receipts[0][key][leaf]
    with pytest.raises(ValueError, match="each row"):
        cost()


@pytest.mark.parametrize("sealed,encode", [(dict(second=False, native=False), f"{STACK}.4.w2")], indirect=True)
def test_guard_recovery_precedes_the_executable_price_gate(scored):
    from prismaquant.pqx_sparse_wave import sparse_frontier

    doc = scored[1]()
    solve = dict(tier_rungs=[256, 384, 512, 640], min_rung_q256=256, target_rungs=[640],
                 admission_limit_bytes=10**6, flip_mu=0)
    policy = dict(solve=solve, max_pairs=1)
    selected = sparse_frontier(doc, policy, "tp1", planning=True)
    unit, = selected["wave"]["units"]
    assert unit["cells_by_kind"]["guard_fallback"] == [[4, 640]]
    assert selected["wave"]["cost_summary"]["charged_expert_rungs"] == 1
    with pytest.raises(ValueError, match="no acquired admitted rung"):
        sparse_pool_prices(doc)
    with pytest.raises(ValueError, match="no acquired admitted rung"):
        sparse_frontier(doc, policy, "tp1", planning=False)


def test_later_cells_never_change_wave0_and_fill_never_changes_theta(scored):
    receipts, cost = scored
    first = sparse_pool_prices(cost())
    receipts[0]["b2"][f"{STACK}.1.w1"][R2] = 1e8  # Padding.
    filled = sparse_pool_prices(cost())
    np.testing.assert_array_equal(first.planned_b2[0], filled.planned_b2[0])
    receipts[0]["b2"][f"{STACK}.1.w1"][R15] = 1e7  # Requested winner.
    updated = sparse_pool_prices(cost())
    assert updated.theta[0][1] > first.theta[0][1]
    assert first.surface.k_by_layer == updated.surface.k_by_layer
    np.testing.assert_array_equal(first.surface.s_tilde[0], updated.surface.s_tilde[0])
    np.testing.assert_array_equal(first.surface.theta_wave0[0], updated.surface.theta_wave0[0])
    np.testing.assert_array_equal(first.planned_b2[0][2:], updated.planned_b2[0][2:])


def test_receipts_reject_zero_for_missing_cells_incomplete_scores_and_other_bytes(scored):
    receipts, cost = scored
    row = receipts[0]["b2"][f"{STACK}.4.w2"]
    row[R2] = 0.0
    with pytest.raises(ValueError, match="does not admit"):
        cost()
    del row[R2]
    good = row.pop(R1)
    with pytest.raises(ValueError, match="each admitted"):
        cost()
    row[R1] = good
    renders = receipts[0]["renders"]
    renders[next(iter(renders))] = A
    with pytest.raises(ValueError, match="other bytes"):
        cost()


def test_sparse_document_cannot_add_zero_loss_change_visits_or_refreeze_anchors(scored):
    _, cost = scored
    doc = cost()
    bad = deepcopy(doc)
    bad["per_unit"][f"{STACK}.4.w2"][R2] = dict(b2=0, guard=dict(reasons=[]))
    with pytest.raises(ValueError, match="unbound"):
        sparse_pool_prices(bad)
    bad = deepcopy(doc)
    bad["routing_evidence"]["stacks"][STACK]["span_exposure"][0][0][1] += 1
    with pytest.raises(ValueError, match="unbound"):
        sparse_pool_prices(bad)
    bad = deepcopy(doc)
    bad["sparse_evidence"]["C_0"]["0"].pop()
    for field in ("cells", "span_cell_b2"):
        bad["routing_evidence"]["stacks"][STACK][field].pop()
    with pytest.raises(ValueError, match="unbound"):
        sparse_pool_prices(bad)
    bad = deepcopy(doc)
    rejected = bad["per_unit"][f"{STACK}.2.w2"][R2]
    assert rejected["guard"]["reasons"] and "b2" not in rejected
    rejected["guard"]["reasons"].clear()
    rejected["b2"] = 0.0
    with pytest.raises(ValueError, match="unbound"):
        sparse_pool_prices(bad)
    doc["per_unit"][f"{STACK}.1.w1"][R15]["b2"] = 0.0
    with pytest.raises(ValueError, match="unbound"):
        sparse_pool_prices(doc)
    with pytest.raises(ValueError, match="unbound"):
        sparse_pool_prices(dict(doc))


def test_full_grid_prior_and_replay_refuse_sparse_evidence(sealed, scored, tmp_path):
    _, cost = scored
    spec = dict(units=sealed.release["units"], sensitivity=[put(tmp_path / "cost.json", cost())])
    with pytest.raises(ValueError, match="executable sparse pricing"):
        assemble_pqx_prices(spec, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="executable sparse pricing"):
        verify_pqx_routing_prior({}, spec, tmp_path)


@pytest.mark.parametrize("sealed", [dict(random=(3, 5))], indirect=True)
@pytest.mark.parametrize("encode", [f"{STACK}.5.w2"], indirect=True)
def test_inactive_panel_draw_and_rejected_expert_do_not_change_active_anchor_basis(sealed, scored):
    _, cost = scored
    doc = cost()
    assert sealed.plan["waves"][0]["panel"]["0"]["random"] == [3, 5]
    assert doc["routing_evidence"]["unit_exposure"][f"{STACK}.5.w2"] == 0
    assert doc["sparse_evidence"]["C_0"]["0"] == [["down", 256], ["gate", 256], ["up", 256]]
    prices = sparse_pool_prices(doc)
    assert not prices.available_mask[0][5, :4].any() and prices.planned_b2[0][5, 4] == 0
    assert np.isnan(prices.observed_b2[0][0, 5, :4]).all()


@pytest.mark.parametrize("sealed", [dict(mode=select.PRICE_MODE_FROZEN_RANK1)], indirect=True)
def test_frozen_prices_ignore_acquisitions_and_distinguish_unknown_from_lossless(scored):
    receipts, cost = scored
    receipts[0]["b2"][f"{STACK}.1.w1"][R15] = 1e7
    prices = sparse_pool_prices(cost())
    np.testing.assert_array_equal(prices.theta[0], prices.surface.theta_wave0[0])
    assert np.isnan(prices.planned_b2[0][4, 1:4]).all() and prices.planned_b2[0][4, 4] == 0


@pytest.mark.parametrize("change", [
    ("weight", "U8", [64, 16]), ("scale", "U8", [64, 1]), ("weight", "I8", [64, 8]), ("scale", "F8_E8M0", [64, 2]),
])
def test_native_requires_physical_group32_and_authenticated_digest(tmp_path, change):
    digests, ref, source = checkpoint(tmp_path / "model", change)
    with pytest.raises(ValueError, match="native MXFP4"):
        dag.native_shapes(plan_for(source=ref["sha256"]), source, digests["index_sha256"])
    with pytest.raises(ValueError, match="SHA-256"):
        dag.native_shapes(plan_for(source=A), source, digests["index_sha256"])


@pytest.mark.parametrize("encode", [f"{STACK}.5.w2"], indirect=True)
def test_sparse_decision_part_and_join_against_release_roster(tmp_path, sealed):
    from prismaquant.pqx_topology import pool_roster_sha256

    spec, plan, release = sealed.spec, sealed.plan, sealed.release
    units, sources = deepcopy(release["units"]), deepcopy(release["source_keys"])
    units["lm_head"] = units.pop("head")
    sources["lm_head"] = sources.pop("head")
    grouped = "layers.0.attn.wo_a.g0"
    sources[grouped] = "layers.0.attn.wo_a.weight"
    menus = {x: [urtq_spec.format_urtq_name(5 if x == "lm_head" else 3)] for x in sources}
    menus[STACK] = [R1, R15, R2, R25]
    digests = spec["pins"]["source"]
    roster = pool_roster_sha256(digests["config_sha256"], digests["index_sha256"], units, sources,
                                {grouped: [0, 64]}, release["expert_units"], menus)
    spec["b2"].update(cuts=["0:1"], roster_sha256=roster)
    evidence = dag.b2_facts(spec, plan, sealed.pool, sealed.gen["identity_sha256"], roster)
    spec["decision"] = put(tmp_path / "decision.json", dict(schema=dag.DECISION_SCHEMA, plans=dict(tp1=A), evidence=evidence))
    out = tmp_path / "decision"
    out.mkdir()
    dag.b2_decision(spec, out)
    with pytest.raises(ValueError, match="roster"):
        dag.b2_decision(dict(spec, b2=dict(spec["b2"], roster_sha256=A)), out)
    expected = dag.read(out / "expected.json")
    assert expected["0"]["menu"][f"{STACK}.4.w2"] == [R1]
    assert expected["0"]["menu"][f"{STACK}.5.w2"] == []
    assert R2 not in expected["0"]["menu"][f"{STACK}.2.w2"]
    spec.update(expected=pin(out / "expected.json"), evidence_doc=dag.read(out / "evidence.json"), layers=1,
                host=dict(name="sparky", pins=spec["pins"]["hosts"]["spark"]))
    env = dict(WSC_HOST="sparky", WSC_IMAGE_ID=spec["host"]["pins"]["image_id"], WSC_WHEEL_SHA=spec["host"]["pins"]["wheel_sha256"])
    shards = {}
    for i, rows in enumerate(([0, 2], [2, 4])):
        name = "{:03d}_{:03d}".format(*rows)
        forward = tmp_path / A / str(i + 1) / "result"
        here = tmp_path / name
        here.mkdir()
        reverse = dict(spec, part=dict(name=name, layers=[0, 1], rows=rows), forward=str(forward),
                       state=dict(dir=dag.state_dir(forward), sha256=A))
        fake_b2(reverse, here, env)
        dag.check_part(reverse, here)
        shards[name] = [pin(here / "part.json")]
        changed = dag.read(here / "b2_00.json")
        result = changed["b2"]
        result["b2"][f"{STACK}.4.w2"][R15] = 0.0
        del result["sha256"]
        result["sha256"] = dag.digest(result)
        with pytest.raises(ValueError, match="admitted cell"):
            dag.check_layer(name, 0, changed, reverse["part"], evidence, expected, 1, 2)
    *receipts, manifest = list(dag.joined_receipts(dict(spec, shards=shards)))
    assert manifest[2]["active_targets"] == 9
    assert manifest[2]["receipts"] == {Path(name).stem: tensors.sha(dag.encode_dsv41_json(doc)) for _, name, doc in receipts}
    doc = b2.pool_cost_document(release, A, sealed.pool.root, [r for _, _, r in receipts], evidence, [2, 3, 1, 3], workers=1)
    assert doc["per_unit"][f"{STACK}.1.w1"][R15]["b2"] == .25
    assert R15 not in doc["per_unit"][f"{STACK}.4.w2"]


@pytest.mark.parametrize("sealed,encode,verdict", [
    (dict(random=(3, 5)), f"{STACK}.3.w2", "PASS"),
    (dict(random=(3,)), f"{STACK}.3.w2", "missing"),
    (dict(random=(3,)), "all", "empty"),
], indirect=["sealed", "encode"])
def test_sparse_worker_parity_and_depth_require_complete_live_rate_coverage(tmp_path, sealed, monkeypatch, verdict):
    plan, seal = sealed.plan, sealed.seal
    chosen = dag.pilots(plan)
    unit = next(u for u in plan["units"] if u["id"] == chosen[0, "experts"])
    assert unit["rates"] == [1, 1.5, 2, 2.5] and 3 in unit["expert_ids"]
    policy = {h: dict(kind=h, stages=["parity"]) for h in dag.FAMILIES}
    hosts = {h: dict(image_id=h, wheel_sha256=A) for h in dag.FAMILIES}
    common = SimpleNamespace(read_tensors=lambda p, sha: load_file(p) if dag.dsv41_header(p, sha) else None,
                             leaves=lambda *_: {x: (x,) for x in sealed.release["units"]}, artifact_name=lambda x: x)
    config = dict(hidden_size=32, vocab_size=64, num_experts_per_tok=2, swiglu_limit=7.)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(worker, "_attach", lambda *_: (common, None))
    monkeypatch.setattr(worker, "_open_source", lambda *_: (config, SimpleNamespace(fp32=lambda desc, _: desc[0])))
    monkeypatch.setattr(worker, "gpu_memory", lambda *_: dict(sample(BUDGET["booked_gib"]), budget=BUDGET))

    def guard(_, leaf, *args):
        rel, worst = (.2, .2) if ".experts." in leaf else (.3, 1.)
        return SimpleNamespace(record=lambda: dict(rel_frob=rel, max_row_rel_frob=worst, reasons=[]))

    def live(_, picks, *args):
        dense = {x: dict(rate=r, resident_delta=0, rel_m1=.001, rel_m32=.001) for x, (r, *_) in picks.items() if ".experts." not in x}
        routed = set(picks) - dense.keys()
        moe = None
        if routed:
            stems = {x.rpartition(".")[0] for x in routed}
            assert routed == {f"{s}.{w}" for s in stems for w in ("w1", "w2", "w3")}
            assert f"{STACK}.3" not in stems
            errs = dict(rel_post_down=.001, rel_teacher_pre_down=.001)
            moe = dict(experts=len(stems), rates=sorted({picks[x][0] for x in routed}), resident_delta=0, m6=errs, m64=errs)
        return dict(linear=dense, moe=moe)

    monkeypatch.setattr(worker, "_guard_render_chunked", guard)
    monkeypatch.setattr(worker, "live", live)
    depth = dict(plan=seal["plan"], capture=seal["capture"], code_sha256=seal["code_sha256"], depth_layers=[0],
                 limits=LIMITS, parity={"0": {}, "-1": {}}, producers={})
    for layer in (0, -1):
        refs = {i: seal["units"][i] for (l, _), i in chosen.items() if l == layer}
        for family in dag.FAMILIES:
            spec = dict(units=refs, layer=layer, family=family, guard=GUARD, limits=LIMITS, policy=policy, hosts=hosts)
            out = tmp_path / f"parity-{family}-{layer}"
            out.mkdir()
            monkeypatch.setenv("WSC_HOST", family)
            monkeypatch.setenv("WSC_IMAGE_ID", family)
            if verdict == "empty":
                with pytest.raises(ValueError, match="no complete admitted expert"):
                    worker.parity(spec, out, SimpleNamespace(span=nullcontext), device="cpu")
                return
            worker.parity(spec, out, SimpleNamespace(span=nullcontext), device="cpu")
            depth["parity"][str(layer)][family] = dict(spec=spec, parity=pin(out / "parity.json"))
    if verdict == "missing":
        with pytest.raises(ValueError, match="planned routed rates"):
            dag.check_depth(depth)
    else:
        assert dag.check_depth(depth)["verdict"] == "PASS"
        item = depth["parity"]["0"]["celestia"]
        receipt = dag.read(item["parity"]["path"])
        assert receipt["live"]["moe"]["rates"] == [1, 1.5, 2, 2.5]
        assert receipt["stored_guard_checked"] == 8 + 3 * 3 * 4 - 4
        receipt["live"]["moe"]["rates"].pop()
        item["parity"] = put(tmp_path / "bad.json", receipt)
        with pytest.raises(ValueError, match="live MoE plan"):
            dag.check_depth(depth)


def _signed_handoff(root, spec, result):
    from prismaquant import dag_federated_protocol as wire, pqx_dsv41_federated_unit as fed

    software = wire.SoftwareProvenanceRef(A, "https://example.org", "fixture", A, 1, "1.0.0")
    key = bytes(range(32))
    digests = fed.unit_wire_digests(root, result)
    receipts = []
    for leaf, rate, ok in result["cells"]:
        fmt = urtq_spec.format_urtq_name(rate)
        receipts.append(wire.ServerVerifiedReceipt(A, A, "cell", leaf, leaf.split(".")[-1], 1, fmt,
            digests[f"{leaf}|{fmt}"], .5, ok, "CANDIDATE", software).signed(key))
    public = wire.ed25519_public_key(key)
    fed.write_federated_unit(root, spec, receipts, verifier_key=public)
    saved = dag.read(root / "unit.json")
    assert saved["schema"] == "dsv41.federated_unit.v2" and saved["cells"] == result["cells"]
    assert saved["verified"] == {f"{r.leaf_id}|{r.rate_label}": r.sha256 for r in receipts}
    return receipts, public


def test_federated_assembly_verifies_v6_work_and_signed_wires(tmp_path, encode):
    from prismaquant import pqx_dsv41_federated_unit as fed

    plan = plan_for()
    unit = plan["units"][-1]
    root = tmp_path / "worker"
    result = encode(root, plan, unit)
    spec = dict(work_spec(tmp_path, plan, unit), digests=DIGESTS, guard=GUARD, bind=result["bind"], capture=CAPTURE,
                code_sha256=result["code_sha256"], manifests={x: A for x in dag.leaves_of(unit, plan)})
    receipts, public = _signed_handoff(root, spec, result)
    put(tmp_path / "wave.json", plan["waves"][0])
    with pytest.raises(ValueError, match="SHA-256"):
        fed.write_federated_unit(root, spec, receipts, verifier_key=public)


def test_sparse_seal_refuses_foreign_unit_and_encoder(tmp_path, sealed):
    seal = sealed.seal
    refs = dict(seal["units"])
    a, b = [u["id"] for u in sealed.plan["units"] if u["kind"] == "experts"][:2]
    refs[a] = refs[b]
    with pytest.raises(ValueError, match="foreign sparse unit"):
        dag.seal_pool(dict(seal, units=refs), tmp_path / "foreign")
    with pytest.raises(ValueError, match="encoder identity"):
        dag.seal_pool(dict(seal, code_sha256=A), tmp_path / "code")
    pool = sealed.pool
    unit = pool.units[a]
    record = pool.record(unit)
    with pytest.raises(ValueError, match="guard summary"):
        pool.check_files(unit, dict(record, without_rate=["foreign"]))
    changed = put(pool.root / a / "COMPLETE.json", dict(record, code_sha256=A))
    pool.records[a] = changed["sha256"]
    with pytest.raises(ValueError, match="encoder identity"):
        pool.record(unit)
    with pytest.raises(ValueError, match="encoder identity"):
        b2.read_unit(pool.root, sealed.evidence, a, changed["sha256"], sparse=True)


def test_sparse_reader_checks_pins_unit_ownership_and_frozen_contract(sealed, monkeypatch):
    def read(evidence):
        return b2.read_pool(sealed.pool.root, sealed.release, evidence, workers=1)

    for change in (dict(source_tensors_sha256=A), dict(b2=dict(METHOD, probes=3))):
        with pytest.raises(ValueError, match="source, probes"):
            read(dict(sealed.evidence, **change))
    original = b2.ordered_process_map

    def wrong_unit(mode):
        def alter(*args, **kwargs):
            parts = list(original(*args, **kwargs))
            routed = next(rows for rows in parts if ".experts." in rows[0][0]["leaf"])
            row, path, sha = routed.pop()
            if mode == "unplanned":
                routed.append((dict(row, leaf=f"{STACK}.99.w1"), path, sha))
            return parts
        return alter

    for mode in ("missing", "unplanned"):
        monkeypatch.setattr(b2, "ordered_process_map", wrong_unit(mode))
        with pytest.raises(ValueError, match=f"{mode} sparse"):
            read(sealed.evidence)


@pytest.mark.parametrize("waves", [[], [{}], None, "absent"])
def test_open_rejects_invalid_sparse_waves_before_probe_lookup(sealed, tmp_path, waves):
    plan = dict(sealed.plan, waves=waves)
    if waves == "absent":
        del plan["waves"]
    pin_plan = put(tmp_path / "bad-plan.json", plan)
    path = sealed.pool.root / "POOL_MANIFEST.json"
    doc = dag.read(path)
    doc["bound"]["plan_sha256"] = pin_plan["sha256"]
    with pytest.raises(ValueError, match="manifest"):
        dag.open_pool(dict(sealed.spec, plan=pin_plan, pool=put(path, dict(doc, plan=plan))))


def test_pricing_changes_only_b2_identity(monkeypatch):
    plan = plan_for()
    sha = dag.file_sha
    files = set()

    def changed(path):
        files.add(path.name)
        return A if path.name in {"pact_sparse_select.py", "pact_sparse_surface.py", "pact_routed_tiered_dp.py"} else sha(path)

    encoder = dag.encode_code_sha256(NUMERICS, {}, plan=plan)
    writer = dag.writer_sha256(plan=plan)
    monkeypatch.setattr(dag, "file_sha", changed)
    assert dag.encode_code_sha256(NUMERICS, {}, plan=plan) == encoder
    assert {"pqx_dsv41_sparse.py", "pqx_dsv41_pool.py", "pact_selective_manifest.py",
            "pqx_dsv41_dag.py", "pqx_dsv41_workers.py"} <= files
    assert dag.writer_sha256(plan=plan) != writer
    assert "pact_sparse_surface.py" in files


def test_paired_plan_binds_only_exact_panel_or_complete_plan():
    plan = plan_for()
    pin = lambda doc: tensors.sha(dag.encode_dsv41_json(doc))
    for source in (plan, plan_for(second=False)):
        assert dag.paired_plan_matches(plan, pin(plan), pin(source))
    for source in (plan_for(second=False, source="f" * 64), plan_for(second=False, random=(2,))):
        assert not dag.paired_plan_matches(plan, pin(plan), pin(source))


def _dynamic_recipe(world, monkeypatch, target=512, *, anchor=256, mixed=False):
    from tests.dag_fixtures import pqx_dsv41_dag as lab
    from prismaquant.pqx_sparse_wave import POLICY

    root, layers = world.tmp, (0, 1, 2)
    rungs = (anchor, 640) if mixed else (256, 384, 512)
    panel = select.Wave0Panel(layers, dict.fromkeys(layers, tuple(range(6))), dict.fromkeys(layers, (0,)),
                              dict.fromkeys(layers, (1,)), rungs, (anchor,), 17)
    w0 = select.build_selective_encode_manifest(wave=0, panel=panel, packer=select.PackerConfig(),
                                                price_mode=select.PRICE_MODE_FROZEN_RANK1 if target == 256 else select.PRICE_MODE_POST_THETA,
                                                requested_cells_by_layer={l: panel.cell_kind_map(l) for l in layers})
    if mixed:
        w0["codec_family"]["640"] = "MXL1"
    enc = dict(menus=dict(lab.MENUS, routed=list(map(sparse.rate, rungs))), experts=6, o_groups=2, depth_layers=[0, 2], allow_v11=mixed,
               selective_manifests=[put(root / "panel.json", w0)])
    plan = sparse.make_sparse_plan(world.pins["capture"], enc, [w0], source_tensors_sha256=world.pins["source_tensors_sha256"])
    units, rows, shapes = {}, {}, {}
    for u in plan["units"]:
        for leaf in dag.leaves_of(u, plan):
            n, k = shapes[leaf] = shape_of(leaf)
            units[leaf] = dict(in_features=k, out_features=n, structure="routed_moe" if ".experts." in leaf else "dense")
            rows[leaf] = {r: dict(rate=r, shape=[n, k]) for r in dag.menu_of(leaf, plan["menus"])}
    roster = dag.dsv41_roster_sha256([rows], world.pins["source"], plan=plan, allow_v11=dag.plan_allows_v11(plan))
    units["lm_head"] = units.pop("head")
    sources, slices = {"lm_head": "head.weight"}, {}
    for name, unit in units.items():
        prefix, grouped, g = name.partition(".wo_a.g")
        if grouped:
            sources[name] = prefix + ".wo_a.weight"
            slices[name] = [i * unit["out_features"] for i in (int(g), int(g) + 1)]
        elif ".experts." not in name:
            sources.setdefault(name, name + ".weight")
    release = dict(units=units, expert_units={x: dict(tensor=x + ".weight") for x in units if ".experts." in x},
                   source_keys=sources, source_rows=slices, release_topology="tp1", roster_sha256=roster, **world.pins["source"])

    if mixed:
        from prismaquant.urtq_names import MXL1_TOKEN
        release.update(codec_family=plan["codec_family"], must_understand=["per_expert_mixed_k", MXL1_TOKEN])

    def renderer():
        generator = torch.Generator().manual_seed(14)
        return SimpleNamespace(planes=lambda k, n, r: tensors.urtq1(generator, k, n, r),
                               write_shard=tensors.write_shard, tensors_sha256=tensors.tensors_sha256)

    monkeypatch.setattr(lab, "fake_encode", lambda *a: fake_encode(*a, shapes=shapes, renderer=renderer))
    dense = next(u for u in plan["units"] if u["id"] == "L02-dense")
    here = root / "paired"
    here.mkdir()
    lab.unit_files(here, dense, plan, {}, dict(unit="L02-dense"), shapes=shapes, renderer=renderer)
    pairs = dag.read(Path(world.encode["paired_l2"]["path"]))
    for item in pairs["pairs"]:
        file = "part1" if item["leaf"] == lab.SHARED else "part0"
        item["fisher"]["tensors_sha256"] = dag.read(here / f"{file}.json")["files"][f"{file}.safetensors"]["tensors_sha256"]
    pairs.update(plan_sha256=tensors.sha(dag.encode_dsv41_json(plan)),
                 code_sha256=dag.encode_code_sha256(NUMERICS, world.pins["harness"], plan=plan, allow_v11=mixed))
    enc["paired_l2"] = put(root / "paired.json", pairs)
    solve = dict(lane="pqx", plan_inputs=put(root / "release.json", release), target_rungs=[target],
                 tier_rungs=w0["tier_rungs"], min_rung_q256=256, admission_limit_bytes=10**7, flip_mu=0.)
    replay = dict(schema="prismaquant.pqx_replay.v1", execution=dict(resources=world.execution["resources"]), solve=dict(fit=put(root / "solve.json", solve)))
    policy = dict(schema=POLICY, plan_sha256=pairs["plan_sha256"], replay=put(root / "replay.json", replay), max_pairs=5)
    return Path(world.recipe(dict(world.tuning, roster_sha256=roster), encode=enc, sparse_policy=policy))


def test_sparse_campaign_expands_recovers_and_solves_the_sealed_union(tmp_path, monkeypatch):
    from tests.dag_fixtures.pqx_dsv41_dag import campaign, make_broker
    from prismaquant import dag_telemetry as tel

    world, broker = make_world(tmp_path), make_broker(tmp_path, monkeypatch)
    recipe = _dynamic_recipe(world, monkeypatch)
    run = lambda: campaign(world, broker, "dsv41_solve", recipe=recipe)
    out = tmp_path / "out"
    checkpoint = {}

    def interrupt(backend, watched, *args):
        snap = controller.campaign_status(out)
        if any("-w1-" in name and a["pin"] for name, a in snap["attempts"].items()):
            checkpoint.update(snap)
            raise InterruptedError("simulated controller stop")
        return wait(backend, watched, *args)

    wait = controller._await_change
    with monkeypatch.context() as patch:
        patch.setattr(controller, "_await_change", interrupt)
        with pytest.raises(InterruptedError, match="controller stop"):
            status = run()
            pytest.fail(str([a["detail"] for a in status["attempts"].values() if a.get("detail")]))
    end = run()
    assert end["exit_code"] == 0, [a["detail"] for a in end["attempts"].values() if a.get("detail")]
    assert checkpoint["expanded_from"] == end["expanded_from"]
    assert dag.digest(checkpoint["nodes"]) == dag.digest(end["nodes"])
    for name, before in checkpoint["attempts"].items():
        assert before["key"] == end["attempts"][name]["key"] and before["id"] == end["attempts"][name]["id"]

    def output(node, role):
        outputs = dag.read(end["attempts"][node]["pin"]["path"])["outputs"]
        return dag.load_dsv41_json(**outputs[role])[0]

    wave = output("dsv41_select", "wave")
    assert wave["cost_summary"]["charged_leaf_cells"] == 15 and not wave["cost_summary"]["fill_expert_rungs"]
    assert [(b["layer"], b["experts"], b["rates_q256"]) for b in wave["units"]] == [(0, [2, 3, 4, 5], [512]), (1, [2], [512])]
    assert output("dsv41_depth_gate[refine]", "depth")["paired_l2"] == output("dsv41_depth_gate", "depth")["paired_l2"]
    assert output("dsv41_wave_decision[refine]", "decision")["selection_sha256"] is not None
    delta = output("dsv41_b2_decision[refine]", "expected")
    assert sum(len(r["renders"]) for r in delta.values()) == 5
    assert delta["0"]["menu"][f"{STACK}.2.w1"] == [R2]
    union = output("dsv41_b2[refine]", "receipt/000_002")
    assert union["b2"][f"{STACK}.2.w1"] == {R1: 0., R2: 0.}
    assert union["b2"]["layers.2.ffn.experts.5.w1"] == {R1: 0.}
    solved = output("dsv41_solve", "solve")
    assert solved["plan_sha256"] == output("dsv41_select", "selection")["expanded_plan_sha256"]
    assert solved["arms"]["tier-512"]["assignments"] == [["URTQ1", r] for r in (
        512, 512, 512, 512, 512, 512, 512, 512, 512, 256, 256, 256, 512, 512, 256, 256, 256, 256)]
    summary = dag.read(out / tel.SUMMARY_FILE)
    assert summary["expanded_from"] == end["expanded_from"] and summary["nodes"] == len(end["nodes"])
    assert "dsv41_solve" in summary["stages"] and summary["failed"] == 0
    again = run()
    assert again["attempts"] == end["attempts"] and again["expanded_from"] == end["expanded_from"]
    _, docs, build, *_ = controller._family(recipe, None)
    docs["sparse_policy"]["plan_sha256"] = A
    with pytest.raises(ValueError, match="policy plan digest"):
        build(docs, out, "dsv41_solve")


def test_anchor_target_reuses_prior_scores_and_cannot_approve_export(tmp_path, monkeypatch):
    from tests.dag_fixtures.pqx_dsv41_dag import campaign, make_broker

    world, broker = make_world(tmp_path), make_broker(tmp_path, monkeypatch)
    recipe = _dynamic_recipe(world, monkeypatch, target=256)
    assert controller._family(recipe, None)[3] == "dsv41_solve"
    status = campaign(world, broker, "dsv41_solve", recipe=recipe)
    assert status["exit_code"] == 0
    assert not any("refine" in n or "-w1-" in n for n in status["nodes"])
    preview = controller.run_campaign(recipe, tmp_path / "out", dry_run=True)
    assert not preview["missing"] and preview["expanded_from"] == status["expanded_from"]
    assert preview["nodes"].keys() == status["nodes"].keys()
    decision = dag.read(status["attempts"]["dsv41_wave_decision"]["pin"]["path"])["outputs"]["decision"]
    with pytest.raises(ValueError, match="not a release decision"):
        dag.read_dsv41_decision(**decision)


@pytest.mark.parametrize("topology,ranks,payload", [("tp1", 1, 19584), ("tp2", 2, 9792)])
def test_native_workspace_is_reserved_once_per_rank_and_native_never_encodes(scored, topology, ranks, payload):
    from prismaquant.pqx_sparse_wave import _mx_workspace, sparse_frontier

    def activation_peak(h, i, k):
        return 2048 * k * (4 * h + (2 * 2 + 2 * 4 + 3 * 4) * (i // ranks))

    assert _mx_workspace(5120, 2304, 6, ranks) == activation_peak(5120, 2304, 6)
    reserve = activation_peak(32, 64, 2)
    doc = scored[1]()
    solve = dict(tier_rungs=[256, 384, 512, 640, 1088], min_rung_q256=256, target_rungs=[1088],
                 admission_limit_bytes=reserve + payload, flip_mu=.97)
    policy = dict(solve=solve, max_pairs=1)
    arm = sparse_frontier(doc, policy, topology, experts_per_token=2, planning=False)["arms"]["tier-1088"]
    assert arm["assignments"] == [["MXFP4_NATIVE", 1088]] * 6
    assert arm["mx_workspace_bytes"] == reserve and arm["payload_bytes"] == arm["payload_cap_bytes"] == payload
    assert arm["loss"] == "0"
    solve["admission_limit_bytes"] -= 1
    limited = sparse_frontier(doc, policy, topology, experts_per_token=2, planning=False)["arms"]["tier-1088"]
    assert limited["payload_bytes"] < payload and any(family == "URTQ1" for family, _ in limited["assignments"])
    solve["admission_limit_bytes"] = reserve
    with pytest.raises(ValueError, match="workspace"):
        sparse_frontier(doc, policy, topology, experts_per_token=2, planning=True)


@pytest.mark.parametrize("larger_rank", [0, 1])
def test_mixed_tp2_cap_charges_each_local_plane_and_one_workspace(larger_rank):
    import struct
    from prismaquant import mxl1, pqx_sparse_wave as wave

    # Four 16-row groups. One group on the larger rank uses a second exponent.
    # w2 splits the input axis. w1 and w3 split the output axis.
    bits = [0] * 4
    bits[2 * larger_rank] = 0xffff
    units = {}
    for e in range(2):
        for w in (1, 2, 3):
            leaf = f"{STACK}.{e}.w{w}"
            n, k = shape_of(leaf)
            raw = struct.pack("<4s4BII2fII4H", b"MXL1", 127, 2, 127, 128, n, k, 4, 8, 0, 0, *bits) + bytes(56)
            units[leaf] = {"MXL1_K4_10": dict(shape=[n, k], mxl1=mxl1.plane_info(raw, k, n))}
    families = {"256": "URTQ1", "640": "MXL1"}
    plan = dict(layers=1, experts=2, codec_family=families, waves=[dict(codec_family=families | {"1088": "MXFP4_NATIVE"})])
    # Each 320-byte trellis uses a 512-byte slab slot. The two local planes take 96 and 92 bytes.
    workspace = 2048 * 2 * (4 * 32 + 24 * 32)
    solve = dict(tier_rungs=[256, 640, 1088], min_rung_q256=256, target_rungs=[256, 640])
    loss = np.array([[2., 1., 0.]] * 2)

    def arms(cap, mask):
        bounds = wave._sparse_limits(dict(per_unit=units), plan, dict(solve, admission_limit_bytes=workspace + cap), "tp2", 2)
        return list(wave._targets(loss, mask, solve, bounds))

    all_rates = np.ones_like(loss, dtype=bool)
    low, high = arms(3648, all_rates)
    assert low[1] == (256, 256) and high[1] == (640, 640)
    facts = high[2]
    assert facts["mx_workspace_bytes"] == workspace and facts["payload_cap_bytes"] == facts["payload_bytes"] == 3648
    assert facts["payload_bytes_by_rank"][larger_rank] == 3648
    assert facts["payload_bytes_by_rank"][1 - larger_rank] == 3624
    limited = arms(3647, all_rates)[1]
    assert sorted(limited[1]) == [256, 640] and max(limited[2]["payload_bytes_by_rank"]) == 2208
    solve["target_rungs"] = [640]
    with pytest.raises(ValueError, match="each rank budget"):
        arms(3647, np.array([[False, True, False]] * 2))

    # With no observation, each local plane needs room for 27 stretches and two exceptions.
    for menu in units.values():
        menu[R1] = dict(shape=menu.pop("MXL1_K4_10")["shape"])
    assert arms(4440, all_rates)[0][2]["payload_bytes_by_rank"] == [4440, 4440]
    assert sorted(arms(4439, all_rates)[0][1]) == [256, 640]


@pytest.mark.parametrize("sealed", [dict(second=False, native=False)], indirect=True)
def test_mxl1_competes_at_the_same_rate_without_claiming_an_urtq1_wire(sealed, scored, tmp_path):
    from prismaquant.pqx_sparse_wave import sparse_frontier, validate_policy

    doc = scored[1]()
    solve = dict(tier_rungs=[256, 384, 512, 640], min_rung_q256=256, target_rungs=[256],
                 admission_limit_bytes=10**6, flip_mu=0)
    solve["plan_inputs"] = put(tmp_path / "release.json", dict(release_topology="tp1"))
    policy = dict(solve=solve, max_pairs=2, mxl1={"256": .0001}, plan_sha256=sealed.spec["plan"]["sha256"])
    validate_policy(policy, sealed.plan)
    selected = sparse_frontier(doc, policy, "tp1", planning=True)
    assert selected["research_arms"]["tier-256"]["assignments"] == [["MXL1", 256]] * 6
    assert selected["arms"]["tier-256"]["assignments"] == [["URTQ1", 256]] * 6
    final = sparse_frontier(doc, policy, "tp1", planning=False)
    assert final["arms"]["tier-256"]["assignments"] == [["URTQ1", 256]] * 6
    assert final["objective"]["mu"] == 0.
    for invalid in (-1., True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="flip_mu"):
            validate_policy(dict(policy, solve=dict(solve, flip_mu=invalid)), sealed.plan)
        with pytest.raises(ValueError, match="MXL1"):
            validate_policy(dict(policy, mxl1={"256": invalid}), sealed.plan)


def test_sparse_reservation_can_save_rank_bytes_by_raising_the_rate():
    from prismaquant import pqx_sparse_wave as wave

    # The 3 bpw URTQ1 triple fits in less space than the padded 2.5 bpw lattice triple on both ranks.
    rungs = (640, 768)
    payload = np.array([[[1824, 1812], [1152, 1152]]] * 2)
    loss = np.array([[1., 4.], [1., 2.]])
    plan = dict(experts=2, cell_states={"0": [[sparse.ENCODED, sparse.MISSING]] * 2})
    prices = SimpleNamespace(surface=SimpleNamespace(tier_rungs=rungs, layers=(0,)),
                             available_mask={0: np.array([[True, False]] * 2)})

    def reserve(cap):
        return wave._boundary(prices, plan, dict(solve={}, max_pairs=1), loss, np.ones_like(loss, bool),
                              [["MXL1", "URTQ1"]] * 2, [.5, .5], [], 1536, wave._RankBudget(cap, rungs, payload))

    requested, counts = reserve(2976)
    assert requested == {0: {(1, 768): "winner"}}
    assert counts["feasibility"] == dict(wanted=1, selected=1, dropped=0)
    with pytest.raises(ValueError, match="too few pairs"):
        reserve(2975)


def test_mixed_flip_uses_only_urtq1_to_normalize_the_fitted_lattice_cost():
    from prismaquant.pqx_sparse_costs import _sparse_rate_menu

    families = {"256": "URTQ1", "640": "MXL1"}
    plan = dict(codec_family=families, waves=[dict(codec_family=families, units=[])],
                cell_states={"0": [[sparse.ENCODED] * 2]})
    doc = dict(sparse_evidence=dict(seal=dict(plan=plan)), routing_evidence=dict(stacks={
        STACK: dict(span_exposure=[[[1]]] * 3)}), per_unit={
            f"{STACK}.0.w{w}": {R1: dict(span_b2=[1.])} for w in (1, 2, 3)})
    # Each projection has unit URTQ1 sensitivity and a lattice loss of 1/8.
    shape = np.array([[.28625, .125]] * 3)
    surface = SimpleNamespace(tier_rungs=(256, 640), layers=(0,), projections=(2, 1, 3),
                              routing_prior_beta=.1, s_tilde={0: shape})
    prices = SimpleNamespace(surface=surface, available_mask={0: np.ones((1, 2), bool)},
                             theta={0: np.ones(1)}, observed_b2={0: shape[:, None, :]})

    def costs(mu):
        return _sparse_rate_menu(doc, prices, dict(solve=dict(flip_mu=mu)), False)[0][0]

    assert costs(3.) == pytest.approx([1.7175, .75])
    shape[:, 0] = 0.
    assert costs(0.).tolist() == [0., .375]
    with pytest.raises(ValueError, match="positive URTQ1 sensitivity"):
        costs(3.)


def test_flip_priority_uses_exposure_in_the_first_seven_layers_only():
    from prismaquant.pqx_sparse_wave import _boundary

    layers = range(8)
    plan = dict(experts=2, cell_states={str(l): [["encoded", "not_encoded"]] * 2 for l in layers})
    surface = SimpleNamespace(tier_rungs=(256, 512), var_log_s={l: np.zeros((3, 2)) for l in layers},
                              sampled_ok={l: np.ones((3, 2), dtype=bool) for l in layers})
    prices = SimpleNamespace(surface=surface, available_mask={l: np.array([[True, False]] * 2) for l in layers},
                             planned_b2={l: np.array([[1., np.nan]] * 2) for l in layers})
    losses = np.array([[1., .5]] * 16)
    exposure = [.01, .01] * 6 + [.01, .1, .3, .01]
    targets = [(512, [512] * 16, {})]
    def selected(mu):
        mask = np.vstack(list(prices.available_mask.values()))
        mask[:, 1] = True
        return _boundary(prices, plan, dict(max_pairs=1, solve=dict(flip_mu=mu)), losses,
                         mask, [["URTQ1"] * 2] * 16, exposure, targets, 16 * 512)[0]
    assert selected(0) == {0: {(0, 512): "winner"}}
    assert selected(.97) == {6: {(1, 512): "winner"}}
    prices.available_mask[7][0, 0] = False
    assert selected(.97) == {7: {(0, 512): "guard_fallback"}}
    prices.available_mask[7][1, 0] = False
    with pytest.raises(ValueError, match="too few pairs"):
        selected(.97)


def test_reverse_and_preload_read_only_new_files_including_guard_escapes(tmp_path, sealed, scored, monkeypatch):
    request = dict(sealed.spec, refinement={}, layers=[0, 1])
    unit = sealed.plan["units"][-1]["id"]
    expected = {f"{unit}/e{e:03d}-R{q}.safetensors" for e in (1, 2) for q in (384, 512)}
    warm = dag._preload_receipt(request, warm=True)
    assert warm["files_count"] == 4 and warm["bytes_warmed"] == sum(
        sum(v.numel() * v.element_size() for v in load_file(sealed.pool.root / f).values()) for f in expected)
    reads = set()
    original = sys.modules["dsv41_common"].read_tensors
    def read(path, sha):
        reads.add(str(path.relative_to(sealed.pool.root)))
        return original(path, sha)
    monkeypatch.setattr(sys.modules["dsv41_common"], "read_tensors", read)
    path = put(tmp_path / "refine.json", request)["path"]
    with worker.PoolDeltas(path, SimpleNamespace(model=None, rows={}), {}, "cpu", [-1, 0]) as delta:
        assert delta.cells(-1) == ({"head": []}, {})
        menu, files = delta.cells(0)
    assert reads == files.keys() == expected
    assert {k: sorted(v) for k, v in menu.items() if v} == {
        f"{STACK}.{e}.w{p}": sorted([R15] if (e, p) == (2, 2) else [R15, R2]) for e in (1, 2) for p in (1, 2, 3)}


def test_discount_needs_a_complete_strict_win_in_every_span():
    from prismaquant.pqx_sparse_costs import _paired_distortion

    curve = np.array([1., .25, .125])
    assert _paired_distortion({0: (1., 3.), 1: (4., 4.)}, [1, 2, 3], curve).tolist() == [.1875, .25, .125]
    for high in ((4., 2.), (4., 3.), (4., 0.)):
        assert np.array_equal(_paired_distortion({0: (1., 3.), 1: high}, [1, 2, 3], curve), curve)


@pytest.fixture
def lane(tmp_path, monkeypatch, request):
    from tests.dag_fixtures.pqx_dsv41_dag import campaign, make_broker

    world, broker = make_world(tmp_path), make_broker(tmp_path, monkeypatch)
    recipe = _dynamic_recipe(world, monkeypatch, **getattr(request, "param", {}))

    def run(target="dsv41_solve"):
        return campaign(world, broker, target, recipe=recipe)

    def change(section, **changes):
        doc = dag.read(recipe)
        path = Path(doc[section]["path"])
        doc[section] = put(path, dag.read(path) | changes)
        put(recipe, doc)

    def solve(**changes):
        replay = dag.read(tmp_path / "replay.json")
        replay["solve"]["fit"] = put(tmp_path / "solve.json", dag.read(tmp_path / "solve.json") | changes)
        change("sparse_policy", replay=put(tmp_path / "replay.json", replay))

    return SimpleNamespace(run=run, recipe=recipe, out=tmp_path / "out", broker=broker, change=change, solve=solve)


@pytest.mark.parametrize("lane", [dict(mixed=True, anchor=320, target=640)], indirect=True)
def test_sparse_quarter_rate_requires_serving_token(lane, tmp_path):
    end = lane.run("dsv41_select")
    assert end["reason"] == "CONTRACT_FAILURE" and end["first_unmet"] == "dsv41_select"
    ref = dag.read(end["attempts"]["dsv41_wave_decision"]["pin"]["path"])["outputs"]["decision"]
    evidence = dag.load_dsv41_json(**ref)[0]["evidence"]
    root, release = Path(evidence["bound"]["pool"]), dag.read(tmp_path / "release.json")
    token = urtq_spec.URTQ1_QUARTER_RATES_TOKEN
    with pytest.raises(ValueError, match=token):
        b2.read_pool(root, release, evidence, workers=1)
    release["must_understand"].append(token)
    cells = b2.read_pool(root, release, evidence, workers=1)
    assert (f"{STACK}.0.w1", "URTQ1_KA1_M1111") in cells


def test_sparse_b2_refuses_numeric_contract_absent_from_embedded_plan(sealed):
    path = sealed.pool.root / "POOL_MANIFEST.json"
    manifest = put(path, dict(dag.read(path), numeric_contract="urtq1-2"))
    with pytest.raises(ValueError, match="numeric contract changed"):
        b2.read_pool(sealed.pool.root, sealed.release, dict(sealed.evidence, pool_manifest_sha256=manifest["sha256"]), workers=1)


@pytest.mark.parametrize("lane", [dict(mixed=True, target=640)], indirect=True)
def test_wave_b_mixed_expansion_prices_and_signed_handoff(lane, tmp_path):
    from prismaquant import pqx_dsv41_federated_unit as fed

    end = lane.run()
    assert end["reason"] == "VERIFIED", [a["detail"] for a in end["attempts"].values() if a.get("detail")]

    def output(node, role):
        return dag.read(end["attempts"][node]["pin"]["path"])["outputs"][role]

    plan = dag.load_dsv41_json(**output("dsv41_select", "plan"))[0]
    pool = dag.load_dsv41_json(**output("dsv41_encode[refine]", "pool"))[0]
    assert pool["plan"] == plan and pool["numeric_contract"] == "urtq1-2"
    assert dag.read(tmp_path / "release.json")["must_understand"] == ["per_expert_mixed_k", "dsv41_mxl1_v1"]
    assert pool["mxl1_b2"]["rates"] == [2.5, 3, 3.25, 3.5, 3.75]
    first, wave = plan["waves"]
    assert wave["codec_family"] == {"256": "URTQ1", "640": "MXL1"}
    assert [(b["layer"], b["experts"], b["rates_q256"]) for b in wave["units"]] == [(0, [2, 3, 4, 5], [640]), (1, [2], [640])]
    solved = dag.load_dsv41_json(**output("dsv41_solve", "solve"))[0]
    assert solved["plan_sha256"] == output("dsv41_select", "plan")["sha256"]
    assert solved["arms"]["tier-640"]["assignments"] == [
        ["MXL1", 640] if e < count else ["URTQ1", 256] for count in (6, 3, 2) for e in range(6)]

    # The 33 lattice projections each need a 92-byte plane and 128 bytes of slab padding.
    assert solved["arms"]["tier-640"]["payload_bytes_by_rank"] == [26_496 + 33 * (92 + 128)]

    # A signed anchor cannot replace the native numeric encoder. Keep the accepted pool immutable.
    unit = next(u for u in plan["units"] if u.get("rates") == [1])
    ref = output(f"dsv41_encode[{unit['id']}]", "unit")
    result = dag.load_dsv41_json(**ref)[0]
    root = shutil.copytree(Path(ref["path"]).parent, tmp_path / "volunteer")
    marker = dag.read(root / next(iter(result["markers"])))
    spec = dict(work_spec(tmp_path, plan, unit), plan_doc=plan, allow_v11=True, mxl1=True,
                digests=marker["digests"], guard=GUARD, bind=result["bind"], capture=result["capture"],
                code_sha256=result["code_sha256"], manifests=dict.fromkeys(dag.leaves_of(unit, plan), A))
    assert sparse.expert_rate_batch(first, unit["id"])["jobs"][0]["rate_label"] == R1
    with pytest.raises(ValueError, match="numeric_contract"):
        _signed_handoff(root, spec, result)
    assert dag.read(root / "unit.json") == result
    lattice = next(u for u in plan["units"] if u["id"] == wave["units"][0]["unit_id"])
    mixed = spec | dict(work_spec(tmp_path, plan, lattice), plan_doc=plan)
    assert dag.encode_plan(mixed) == plan
    pinned = dict(plan=output("dsv41_select", "plan"), unit=lattice, allow_v11=True, mxl1=True,
                  source_tensors_sha256=plan["source_tensors_sha256"])
    assert dag.encode_plan(pinned) == plan
    with pytest.raises(ValueError, match="codec family"):
        dag.encode_plan(dict(pinned, mxl1=False))
    with pytest.raises(ValueError, match="another sparse source"):
        dag.encode_plan(dict(pinned, source_tensors_sha256="f" * 64))
    with pytest.raises(ValueError, match="unsupported federated codec"):
        sparse.expert_rate_batch(wave, lattice["id"])
    with pytest.raises(ValueError, match="unsupported federated codec"):
        fed.write_federated_unit(root, mixed, [], verifier_key=b"")


@pytest.mark.parametrize("lane", [dict(mixed=True, target=640)], indirect=True)
def test_mixed_tp1_trellis_only_cap_cannot_admit_the_original_eleven_experts(lane):
    lane.solve(admission_limit_bytes=26_496)
    end = lane.run()
    assert end["reason"] == "VERIFIED", [a["detail"] for a in end["attempts"].values() if a.get("detail")]
    for stage, role in (("dsv41_select", "selection"), ("dsv41_solve", "solve")):
        ref = dag.read(end["attempts"][stage]["pin"]["path"])["outputs"][role]
        arm = dag.load_dsv41_json(**ref)[0]["arms"]["tier-640"]
        assert arm["payload_cap_bytes"] == 26_496
        assert arm["assignments"].count(["MXL1", 640]) == 6
        assert arm["assignments"].count(["URTQ1", 256]) == 12
        assert arm["payload_bytes"] == 24_696 and arm["payload_bytes_by_rank"] == [24_696]


@pytest.mark.parametrize("lane", [dict(mixed=True, target=640)], indirect=True)
def test_flip_zero_refuses_a_thousandfold_loss_and_needs_no_second_wave(lane, monkeypatch):
    from functools import partial
    from tests.dag_fixtures import pqx_dsv41_dag as lab

    monkeypatch.setattr(lab, "fake_b2", partial(fake_b2, mxl1_loss=250.))
    end = lane.run()
    assert end["reason"] == "VERIFIED"
    for node, role in (("dsv41_select", "wave"), ("dsv41_solve", "solve")):
        ref = dag.read(end["attempts"][node]["pin"]["path"])["outputs"][role]
        doc = dag.load_dsv41_json(**ref)[0]
        if role == "wave":
            assert doc["units"] == [] and "dsv41_encode[refine]" not in end["attempts"]
        else:
            assert doc["objective"]["mu"] == 0.
            assert doc["arms"]["tier-640"]["assignments"] == [["URTQ1", 256]] * 18


@pytest.mark.parametrize("selector", ["missing", "unpinned"])
def test_expanded_restart_recovers_incomplete_selector_publication(lane, selector):
    end = lane.run()
    assert end["reason"] == "VERIFIED"
    failed = dict(deepcopy(end), exit_code=2, first_unmet="dsv41_select", reason="CONTRACT_FAILURE")
    if selector == "missing":
        del failed["attempts"]["dsv41_select"]
    else:
        failed["attempts"]["dsv41_select"]["pin"] = None
    put(lane.out / "status.json", failed)
    assert controller.campaign_status(lane.out)["reason"] == "CONTRACT_FAILURE"
    preview = controller.run_campaign(lane.recipe, lane.out, dry_run=True)
    assert preview["reason"] == "PREVIEW" and preview["expansion_pending"] == "dsv41_select"
    recovered = lane.run()
    assert recovered["reason"] == "VERIFIED" and recovered["expanded_from"] == end["expanded_from"]
    assert recovered["attempts"] == end["attempts"]


@pytest.mark.parametrize("node", ["dsv41_encode[L00-w1-r512-b000]", "dsv41_b2[refine-002_004-L00_02]"])
def test_refined_revision_retries_only_failed_work(lane, monkeypatch, node):
    from tests.dag_fixtures import pqx_dsv41_dag as lab

    op = "fake_encode" if "encode" in node else "fake_b2"
    original = getattr(lab, op)

    def broken(spec, *args, **kw):
        if (op == "fake_encode" and spec["unit"]["id"] in node or
                op == "fake_b2" and "refinement" in spec and spec["part"]["name"] in node):
            raise ValueError("injected worker failure")
        return original(spec, *args, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(lab, op, broken)
        failed = lane.run()
    assert failed["exit_code"] == 2 and failed["first_unmet"] == node
    before = len(lane.broker.jobs)
    lane.change("execution", revisions={node + "-typo": 1})
    with pytest.raises(ValueError, match="unknown execution.revisions"):
        lane.run()
    assert all("--check-worker" in job["args"] for job in list(lane.broker.jobs.values())[before:])
    lane.change("execution", revisions={node: 1})
    end = lane.run()
    assert end["reason"] == "VERIFIED" and end["attempts"][node]["key"] != failed["attempts"][node]["key"]
    assert failed["expanded_from"] == end["expanded_from"]
    for name, attempt in failed["attempts"].items():
        if attempt["pin"] and attempt["state"] == "SUCCEEDED":
            assert end["attempts"][name] == attempt


@pytest.mark.parametrize("lane", [dict(anchor=512)], indirect=True)
def test_rank_cap_exhaustion_stops_before_expansion(lane):
    # Eighteen triples of 6144 parameters cost 3 bytes per Q256. The rank cap
    # forces a mean of 384 despite a nominal target of 512. Three R256s are essential.
    lane.solve(admission_limit_bytes=20_736)
    lane.change("sparse_policy", max_pairs=2, mxl1={"256": 1.e-12})
    failed = lane.run()
    assert failed["exit_code"] == 2 and failed["first_unmet"] == "dsv41_select"
    assert not any("refine" in n or "-w1-" in n for n in failed["attempts"])
    lane.change("sparse_policy", max_pairs=3)
    end = lane.run()
    assert end["reason"] == "VERIFIED"
    selection = dag.read(end["attempts"]["dsv41_select"]["pin"]["path"])["outputs"]["selection"]
    assert dag.load_dsv41_json(**selection)[0]["acquisitions"]["feasibility"]["selected"] == 3
    solve = dag.read(end["attempts"]["dsv41_solve"]["pin"]["path"])["outputs"]["solve"]
    assert dag.load_dsv41_json(**solve)[0]["arms"]["tier-512"]["payload_bytes"] == 20_736


def test_policy_changes_leave_wave_zero_jobs_intact(lane):
    first = lane.run("dsv41_select")
    assert first["reason"] == "VERIFIED"
    previous = first["attempts"]["dsv41_select"]["key"]
    for change in (lambda: lane.solve(flip_mu=.97), lambda: lane.solve(target_rungs=[384]),
                   lambda: lane.change("sparse_policy", max_pairs=4)):
        change()
        next_run = lane.run("dsv41_select")
        assert next_run["reason"] == "VERIFIED"
        assert next_run["attempts"]["dsv41_select"]["key"] != previous
        previous = next_run["attempts"]["dsv41_select"]["key"]
        for name, attempt in first["attempts"].items():
            if name != "dsv41_select":
                assert next_run["attempts"][name] == attempt


def test_release_sources_and_supported_topology_are_mandatory(lane, tmp_path):
    release = dag.read(tmp_path / "release.json")
    for topology in ("ep2", "pp2"):
        lane.solve(plan_inputs=put(tmp_path / "other.json", dict(release, release_topology=topology)))
        with pytest.raises(ValueError, match="TP1 or TP2"):
            lane.run()
        assert not lane.broker.jobs
    sources = release["expert_units"]
    a, b = (f"{STACK}.{i}.w2" for i in (2, 3))
    sources[a]["tensor"], sources[b]["tensor"] = sources[b]["tensor"], sources[a]["tensor"]
    lane.solve(plan_inputs=put(tmp_path / "swap.json", release))
    refused = lane.run()
    assert refused["exit_code"] == 2 and refused["first_unmet"] == "dsv41_wave_decision"
    assert "dsv41_b2" not in refused["attempts"]


def test_qm_recipe_has_only_the_independent_validation_target(tmp_path, monkeypatch):
    pins = put(tmp_path / "pins.json", {})
    monkeypatch.setattr(dag, "QM_PINS", pins["sha256"])
    execution = put(tmp_path / "execution.json", dict(io_gate_path="gate", admission_path="admission"))
    qm = put(tmp_path / "qm.json", dict(hosts=["sparky"]))
    path = tmp_path / "recipe.json"
    put(path, dict(schema=dag.SCHEMA, pins=pins, qm=qm, execution=execution))
    assert controller._family(path, "dsv41_qm")[3:] == ("dsv41_qm", ("dsv41_qm",))
    with pytest.raises(ValueError, match="not a target"):
        controller._family(path, "dsv41_b2")


def test_native_controller_preflight_recovery_and_follow_up_plan(lane, tmp_path, monkeypatch):
    backend = controller.dag_flux_backend.FluxBackend
    init = backend.__init__
    preview = lambda: controller.run_campaign(lane.recipe, lane.out, dry_run=True)
    pending = preview()
    assert pending["target"] == "dsv41_solve" and pending["expansion_pending"] == "dsv41_select"
    assert pending["targets"] == ["dsv41_capture", "dsv41_probe", "dsv41_depth_gate", "dsv41_encode", "dsv41_b2_pilot",
                                  "dsv41_b2", "dsv41_select", "dsv41_solve"]
    assert "dsv41_solve" in pending["missing"] and pending["deferred"]["dsv41_solve"] == ["dsv41_select"]
    with monkeypatch.context() as patch:
        patch.setattr(backend, "__init__", lambda self, *a, **kw: init(self, *a, clock=lambda: lane.broker.now, **kw))
        end = controller.run_campaign(lane.recipe, lane.out, records=tmp_path / "records", ledger=tmp_path / "ledger.db")
    assert end["reason"] == "VERIFIED"
    assert any("--check-worker" in job["args"] for job in lane.broker.jobs.values())
    summary = dag.read(lane.out / "dag_efficiency_summary.json")
    gates = {n: list(node["any_after"]) for n, node in end["nodes"].items() if node["any_after"]}
    assert summary["any_after"] == gates and summary["opened_by"].keys() == gates.keys()
    assert ["dsv41_capture"] in gates.values() and ["dsv41_depth_gate[refine]"] in gates.values()
    published = lane.out / "status.json"
    put(published, dict(end, expanded_from="f" * 64))
    for action in (lambda: controller.campaign_status(lane.out), preview, lane.run):
        with pytest.raises(ValueError, match="expanded_from"):
            action()
    put(published, {k: v for k, v in end.items() if k != "expanded_from"})
    assert lane.run()["expanded_from"] == end["expanded_from"]
    wave = dag.read(end["attempts"]["dsv41_select"]["pin"]["path"])["outputs"]["wave"]
    recipe = dag.read(lane.recipe)
    encode = dag.read(recipe["encode"]["path"])
    encode["selective_manifests"].append(wave)
    recipe["encode"] = put(tmp_path / "next-encode.json", encode)
    put(lane.recipe, {k: v for k, v in recipe.items() if k not in ("sparse_policy", "b2")})
    again = lane.run("dsv41_encode")
    assert again["reason"] == "VERIFIED"
    selected = dag.load_dsv41_json(**wave)[0]
    units = {f"dsv41_encode[{u['unit_id']}]" for u in selected["units"]}
    assert units and units == {name for name in again["nodes"] if "-w1-" in name}
    for name in units:
        assert again["attempts"][name] == end["attempts"][name]


def test_research_curve_is_separate_from_executable_acquisitions(lane):
    def arms(status, node, role):
        ref = dag.read(status["attempts"][node]["pin"]["path"])["outputs"][role]
        return dag.load_dsv41_json(**ref)[0]

    baseline = lane.run()
    lane.change("sparse_policy", mxl1={"512": 1.e-12})
    with_curve = lane.run()
    assert baseline["reason"] == with_curve["reason"] == "VERIFIED"
    research = arms(with_curve, "dsv41_select", "selection")["research_arms"]["tier-512"]
    assert research["assignments"] == [["MXL1", 512]] * 18
    assert arms(baseline, "dsv41_select", "wave") == arms(with_curve, "dsv41_select", "wave")
    assert arms(baseline, "dsv41_solve", "solve")["arms"] == arms(with_curve, "dsv41_solve", "solve")["arms"]


def test_native_mxl1_curve_is_invalid(tmp_path):
    from prismaquant.pqx_sparse_wave import validate_policy

    plan = plan_for()
    solve = dict(tier_rungs=plan["waves"][0]["tier_rungs"], min_rung_q256=256, target_rungs=[512],
                 admission_limit_bytes=10**10, plan_inputs=put(tmp_path / "release.json", dict(release_topology="tp2")))
    with pytest.raises(ValueError, match="MXL1"):
        validate_policy(dict(solve=solve, mxl1={"1088": .1}, plan_sha256=put(tmp_path / "plan.json", plan)["sha256"]), plan)


@pytest.mark.parametrize("change", ["input", "output"])
def test_cold_accept_releases_ledger_and_rechecks_pins(lane, monkeypatch, tmp_path, change):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    from threading import Event

    first = lane.run("dsv41_select")
    assert first["reason"] == "VERIFIED"
    original = dag.accept_dsv41
    paused, resume = Event(), Event()
    files = {}

    def hold(stage, spec, output):
        result = original(stage, spec, output)
        if stage == "dsv41_select":
            files.update(input=Path(spec["draw"]["path"]), output=Path(result["selection"]["path"]))
            paused.set()
            assert resume.wait(120)
        return result

    monkeypatch.setattr(dag, "accept_dsv41", hold)
    with ThreadPoolExecutor(max_workers=1) as executor:
        running = executor.submit(lane.run)
        try:
            assert paused.wait(120)
            _, docs, build, *_ = controller._family(lane.recipe, "dsv41_capture")
            records = tmp_path / "records"
            backend = controller.dag_flux_backend.FluxBackend(Path(lane.broker.source["checkout"]), records,
                                                              fleet=controller._fleet(docs), clock=lambda: lane.broker.now)
            with closing(controller.ControllerLedger(tmp_path / "ledger.db")) as ledger:
                graph = build(docs, lane.out, "dsv41_capture")
                tick = controller.Reconciler(graph, backend, ledger, records / "pins", out=tmp_path / "other").reconcile()
                assert tick.pins["dsv41_capture"] == first["attempts"]["dsv41_capture"]["pin"]
            path = files[change]
            path.chmod(0o644)
            raw = path.read_bytes()
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        finally:
            resume.set()
        end = running.result(timeout=120)
    assert end["reason"] == "CONTRACT_FAILURE" and end["first_unmet"] == "dsv41_select"
    assert "expanded_from" not in end and "dsv41_solve" not in end["attempts"]


@pytest.mark.parametrize("anchor,budget", [(512, 1), (640, 2)])
def test_tightest_target_requires_cheapest_real_acquisitions(anchor, budget):
    from fractions import Fraction
    from prismaquant import pqx_sparse_wave as wave

    rungs = (256, 384, 512, 640)
    panel = select.Wave0Panel((0,), {0: tuple(range(6))}, {0: (0,)}, {0: (3,)}, rungs, (anchor,), 14)
    w0 = select.build_selective_encode_manifest(wave=0, panel=panel, requested_cells_by_layer={0: panel.cell_kind_map(0)},
                                                packer=select.PackerConfig(allow_fill=False))
    plan = sparse.make_sparse_plan(dict(layers=1), dict(experts=6, depth_layers=[0], o_groups=1,
        menus=dict(routed=[1, 1.5, 2, 2.5], head=[4], attn=[3], shared=[3])), [w0], source_tensors_sha256=A)
    current = np.array(plan["cell_states"]["0"]) == sparse.ENCODED
    losses = np.tile([.29, .146, .073, .036], (6, 1))
    surface = SimpleNamespace(tier_rungs=rungs, var_log_s={0: np.ones((3, 4))}, sampled_ok={0: np.ones((3, 4), bool)})
    prices = SimpleNamespace(surface=surface, available_mask={0: current}, planned_b2={0: np.where(current, losses, np.nan)})
    solve = dict(tier_rungs=list(rungs), min_rung_q256=256, target_rungs=[512, 384])
    mask = np.ones_like(current)
    bounds = {512: 3072, 384: 2304}, 0, 9216, Fraction(3), None
    targets = list(wave._targets(losses, mask, solve, bounds))

    def acquire(limit):
        return wave._boundary(prices, plan, dict(max_pairs=limit, solve=solve), losses, mask,
                              [["URTQ1"] * 4] * 6, [1 / 6] * 6, targets, 2304)

    requested, counts = acquire(budget)
    assert set(requested[0]) == {(i, 256) for i in range(1, budget + 1)}
    assert counts["feasibility"] == dict(wanted=budget, selected=budget, dropped=0)
    assert counts["winner"]["dropped"] == counts["winner"]["wanted"] > 0
    assert sum(c["selected"] for c in counts.values()) == budget
    actual = sparse.rebuild_sparse_plan(plan, [w0, wave._pack(plan, requested)])
    admitted = np.array(actual["cell_states"]["0"]) == sparse.ENCODED
    solved = list(wave._targets(losses, admitted, solve, bounds))
    assert sum(solved[1][1]) <= 2304
    if budget > 1:
        with pytest.raises(ValueError, match="too few pairs"):
            acquire(budget - 1)


@pytest.mark.parametrize("refused", [192, 512])
def test_guard_floor_and_common_expert_estimator(refused):
    from prismaquant.pqx_sparse_costs import _sparse_rate_menu

    rungs = (128, 192, 256, 512, 640)
    family = {str(q): "URTQ1" for q in rungs}
    states = [[sparse.ENCODED if q == refused else sparse.MISSING for q in rungs]] * 2
    states.append([sparse.ENCODED if q in (refused, 640) else sparse.MISSING for q in rungs])
    plan = dict(allow_v11=True, cell_states={"0": states}, waves=[dict(codec_family=family, units=[])])
    doc = dict(sparse_evidence=dict(seal=dict(plan=plan)), routing_evidence=dict(stacks={
        STACK: dict(span_exposure=[[[1, 1, 1]]] * 3)}))
    shape = np.array([[5., 4., 3., 2., 1.]] * 3)
    surface = SimpleNamespace(tier_rungs=rungs, layers=(0,), routing_prior_beta=.1, s_tilde={0: shape})
    available = np.zeros((3, len(rungs)), dtype=bool)
    available[2, -1] = True
    available[1, rungs.index(refused)] = True
    prices = SimpleNamespace(surface=surface, available_mask={0: available}, theta={0: np.array([1., 2., 3.])})
    costs, mask, *_ = _sparse_rate_menu(doc, prices, dict(solve={}), True)
    assert mask[0].tolist() == [q > refused for q in rungs]
    assert mask[2].tolist() == [q > refused for q in rungs]
    assert mask[1].all() and costs[1].tolist() == [30., 24., 18., 12., 6.]

    # A failed 3 bpw URTQ1 guard cannot predict the guard at 2.5 bpw on the lattice.
    surface.tier_rungs = (256, 512, 640, 768, 896)
    plan["codec_family"] = plan["waves"][0]["codec_family"] = dict.fromkeys(map(str, surface.tier_rungs), "URTQ1")
    plan["codec_family"]["640"] = "MXL1"
    plan["cell_states"]["0"] = [[sparse.MISSING] * 3 + [sparse.ENCODED] * 2] * 3
    available[:] = False
    available[:, -1] = True
    _, mask, *_ = _sparse_rate_menu(doc, prices, dict(solve={}), True)
    assert mask.tolist() == [[False, False, True, False, True]] * 3


def test_refused_panel_does_not_report_zero_uncertainty():
    from prismaquant.pqx_sparse_wave import _boundary

    plan = dict(experts=1, waves=[dict(price_mode=select.PRICE_MODE_POST_THETA)], cell_states={"0": [["encoded", "not_encoded"]]})
    surface = SimpleNamespace(tier_rungs=(256, 512), var_log_s={0: np.zeros((3, 2))},
                              sampled_ok={0: np.array([[True, False]] * 3)})
    prices = SimpleNamespace(surface=surface, available_mask={0: np.array([[True, False]])})
    cells, _ = _boundary(prices, plan, dict(solve={}, max_pairs=1), np.array([[2., 1.]]), np.ones((1, 2), bool),
                          [["URTQ1"] * 2], [1.], [(256, [256], {})], 256)
    assert cells == {0: {(0, 512): "boundary"}}

def test_feasibility_breaks_equal_byte_savings_by_loss_increase():
    from prismaquant.pqx_sparse_wave import _reserve_sparse_rates

    prices = SimpleNamespace(surface=SimpleNamespace(tier_rungs=(256, 512)),
                             available_mask={0: np.array([[False, True], [False, True]])})
    losses = np.array([[9., 1.], [10., 9.]])
    assert _reserve_sparse_rates(prices, dict(experts=2), losses, np.ones((2, 2), bool), 768, 1) == (
        {(0, 1, 256): "feasibility"}, 768)


def test_sparse_release_rejects_native_mx_and_unverified_documents(sealed, scored):
    from prismaquant.pqx_sparse_costs import sparse_release_costs

    doc = scored[1]()
    solve = dict(tier_rungs=sealed.plan["waves"][0]["tier_rungs"])
    with pytest.raises(ValueError, match="MXFP4_NATIVE"):
        sparse_release_costs(doc, solve)
    with pytest.raises(ValueError, match="unbound sparse costs"):
        sparse_release_costs(dict(doc), solve)
    doc["evidence"]["pool_manifest_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="unbound sparse costs"):
        sparse_release_costs(doc, solve)
