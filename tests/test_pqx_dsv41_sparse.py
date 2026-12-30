"""Sparse DSV4.1 jobs on a CPU. Two cores, under 2 GiB, synthetic weights and no network."""
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from prismaquant import pact_campaign_reconcile as controller, pact_sparse_select as select, pqx_b2_pool as b2, pqx_dsv41_dag as dag
from prismaquant import pqx_dsv41_sparse as sparse, pqx_dsv41_workers as worker, urtq_spec
from prismaquant.pact_campaign_prices import _validate_doc_routing_evidence, assemble_pqx_prices, verify_pqx_routing_prior
from tests import pqx_dsv41_fixtures as tensors
from tests.dag_fixtures.pqx_dsv41_dag import A, GUARD, NUMERICS, fake_encode, make_world, pin, put, sample, shape_of

DIGESTS = dict(config_sha256="b" * 64, index_sha256="c" * 64)
CAPTURE = dict(sha256="d" * 64)
R1, R15, R2, R25 = (urtq_spec.format_urtq_name(r) for r in (1, 1.5, 2, 2.5))
BUDGET = dag.booking(True, 8 << 30, 4 << 30)
METHOD = dict(draw_role="b2_fit", probe_distribution="rademacher", temperature=1, seed=12, probes=1,
              seq_len=8, draw_sha256=A, mask_sha256=A, contract=b2.CONTRACT, writer_sha256=A)


def plan_for(*, limit=16, fill=True, second=True, native=True):
    rungs = (256, 384, 512, 640) + (1088,) * native
    panel = select.Wave0Panel((0,), {0: tuple(range(6))}, {0: (0,)}, {0: (3,)}, rungs, (256,) + (1088,) * native, 42)
    families = {q: "MXFP4_NATIVE" if q == 1088 else "URTQ1" for q in rungs}
    requests = [panel.cell_kind_map(0)]
    if second:
        requests.append({(1, 384): "winner", (2, 512): "guard_fallback"})
    packer = select.PackerConfig(max_experts_per_unit=limit, seconds_per_expert_rung=30.0, allow_fill=fill)
    waves = [select.build_selective_encode_manifest(wave=w, panel=panel, requested_cells_by_layer={0: req},
                                                    packer=packer, codec_family=families) for w, req in enumerate(requests)]
    encode = dict(experts=6, o_groups=1, depth_layers=[0], menus=dict(attn=[3], shared=[3], head=[5], routed=[1, 1.5, 2, 2.5]))
    return dag.make_sparse_plan(dict(layers=1), encode, waves, source_tensors_sha256=A)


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
    spec = dict(plan=put(tmp_path / "plan.json", plan), unit=unit, source_tensors_sha256=A)
    assert plan["cell_states"]["0"][4] == ["encoded"] + ["not_encoded"] * 3
    with pytest.raises(ValueError, match="source"):
        dag.encode_plan(dict(spec, source_tensors_sha256="e" * 64))
    with pytest.raises(ValueError, match="rate capability"):
        dag.encode_plan(dict(spec, allow_v11=True))
    with pytest.raises(ValueError, match="explicit expert IDs"):
        dag.encode_plan(dict(plan_doc=dict(menus=plan["menus"]), unit=unit))
    with pytest.raises(ValueError, match="work unit"):
        dag.encode_plan(dict(spec, unit=dict(unit, expert_ids=[True, 2])))
    for wave in plan["waves"]:
        wave["codec_family"].update({"384": "PAIR_W16", "512": "MXFP4_LATTICE"})
    encode = dict(menus=plan["menus"], experts=6, o_groups=1, depth_layers=[0])
    mixed = dag.make_sparse_plan(dict(layers=1), encode, plan["waves"], source_tensors_sha256=A)
    with pytest.raises(ValueError, match="unsupported sparse encoder"):
        dag.encode_plan(dict(spec, plan=put(tmp_path / "mixed.json", mixed), unit=mixed["units"][-1]))
    with pytest.raises(ValueError, match="unsupported federated codec"):
        sparse.expert_rate_batch(mixed["waves"][1], unit["id"])


@pytest.mark.parametrize("change", ["panel", "fill", "wave", "zero", "state", "unit", "name", "time", "family"])
def test_sparse_work_refuses_mixed_identity_or_impossible_state(change, tmp_path):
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
    else:
        w1["codec_family"]["384"] = "PAIR_W16"
    with pytest.raises(ValueError):
        dag.encode_plan(dict(plan=put(tmp_path / "plan.json", plan), unit=plan["units"][-1], source_tensors_sha256=A))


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
    _, docs, builder, *_ = controller._family(Path(world.recipe(encode=enc)), until)
    graph = builder(docs, tmp_path / "out", until)
    plan = graph.prepare("dsv41_capture", {})["plan"]
    plan_pin = put(tmp_path / "accepted.json", plan)
    node, = [n for n in graph.parents[until] if "-w1-" in n]
    assert graph.nodes[node].resource_req.estimated_duration_s == 132
    assert graph.nodes[node].cache_group == "dsv41_source:L01"
    spec = graph.prepare(node, dict(dsv41_capture=dict(plan=plan_pin)))
    assert spec["unit"]["expert_ids"] == [1, 4] and spec["unit"]["rates"] == [1.5, 2]
    assert dag.encode_plan(spec) == plan
    put(tmp_path / "accepted.json", dict(plan, waves=[w0]))
    with pytest.raises(ValueError, match="SHA-256"):
        dag.encode_plan(spec)
    put(tmp_path / "w1.json", w0)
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


class Store:
    """Synchronous CPU fixture for the pinned writer. Hash tensor names, shapes, types and bytes independently."""
    def __init__(self, root, **_):
        self.root, self.files = root, {}
        root.mkdir(parents=True)

    def put(self, file, data):
        assert file not in self.files
        save_file(data, self.root / file)
        raw = {k: tensors.raw(v) for k, v in data.items()}
        self.files[file] = dict(bytes=sum(len(v[2]) for v in raw.values()), tensors_sha256=tensors.tensors_sha256(raw))

    def mark(self, name, doc, files):
        put(self.root / name, dict(doc, files={f: self.files[f] for f in files}))

    def read_back(self):
        for file, meta in self.files.items():
            dag.dsv41_header(self.root / file, meta["tensors_sha256"])
        return len(self.files)

    def close(self):
        pass

    def stats(self):
        return dict(wait_s=0)


@pytest.fixture
def encode(monkeypatch, tmp_path, request):
    refused_leaf = getattr(request, "param", None)

    def leaves(_, layer, experts):
        names = [f"layers.{layer}.ffn.experts.{e}.{w}" for e in experts for w in ("w1", "w3", "w2")]
        return {x: (x, 0, tuple(shape_of(x)), x) for x in names}

    def batch(group):
        return dict(w={x: x for x in group}, price=dict.fromkeys(group, (None, "unit (routed policy)")),
                    gram=dict.fromkeys(group, (None, 1, None)))

    def encoded(_, names, factors, rate, **kw):
        for name in names:
            e = int(name.split(".")[4])
            seed = 1000 * e + 100 * int(name[-1]) + int(4 * rate)
            g = torch.Generator().manual_seed(seed)
            n, k = shape_of(name)
            planes = {"ext.trellis": torch.randint(-32768, 32768, (k // 16, n // 16, int(16 * rate)), dtype=torch.int16, generator=g),
                      "urtq1": torch.tensor(urtq_spec.URTQ1_MARKER, dtype=torch.int32),
                      "su": torch.ones(k, dtype=torch.float16), "sv": torch.ones(n, dtype=torch.float16)}
            worst = 2.5 if name == refused_leaf or (e == 2 and rate == 2 and name.endswith("w2")) else 0.2
            yield SimpleNamespace(tensors=planes, scale_dtype="fp16", beta=1, sigma_reg=0, floored_rows=0, proxy_error=.5,
                                  guard=SimpleNamespace(record=lambda worst=worst: dict(rel_frob=.2, max_row_rel_frob=worst, reasons=[])))

    q = SimpleNamespace(COLLAPSE_REL_FROB=.5, COLLAPSE_ROW_REL_FROB=2., COLLAPSE_ROW_MIN_REL_FROB=.35,
                        factor_gram=lambda *a, **kw: None, DeviceEncoderContext=lambda *a, **kw: None,
                        encode_urtq_batch=lambda *a, **kw: list(encoded(*a, **kw)))
    c = SimpleNamespace(strict_ieee_fp32_matmul=nullcontext, live_memory=lambda: (0, 0, 0, 1))
    common = SimpleNamespace(C=c, Q=q, Store=Store, leaves=leaves, Phases=lambda _: SimplePhases())
    monkeypatch.setattr(worker, "_attach", lambda _: (common, None))
    monkeypatch.setattr(worker, "_open_source", lambda *_: ({}, None, DIGESTS, False))
    monkeypatch.setattr(worker, "Inputs", lambda *_: SimpleNamespace(checked=[], bank=lambda _: None, batch=batch))
    monkeypatch.setattr(worker, "gpu_memory", lambda *_: dict(sample(BUDGET["booked_gib"]), budget=BUDGET))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setenv("WSC_HOST", "sparky")
    monkeypatch.setenv("WSC_JOB", "cpu-fixture")
    monkeypatch.setenv("WSC_IMAGE_ID", "fixture-image")
    monkeypatch.setenv("WSC_WHEEL_SHA", A)

    def execute(output, plan, unit):
        spec = dict(op="encode", plan=put(output.parent / "plan.json", plan), unit=unit, guard=GUARD, budget=BUDGET,
                    digests=DIGESTS, source_tensors_sha256=A, capture=CAPTURE, harness={}, numerics_sha256=NUMERICS,
                    code_sha256=dag.encode_code_sha256(NUMERICS, {}, plan=plan), host=dict(name="sparky", batch=4, max_tiles=16),
                    host_pins=dict(spark=dict(image_id="fixture-image", wheel_sha256=A)),
                    policy={"sparky": dict(kind="spark", stages=["encode"], max_experts=4)})
        telemetry = SimpleNamespace(span=lambda *a, **kw: nullcontext({}), path=tmp_path / "events.jsonl")
        worker.encode(spec, output, telemetry, device="cpu")
        ref = dag.accept_dsv41("dsv41_encode", spec, output)["unit"]
        return dag.load_dsv41_json(**ref)[0]
    return execute


class SimplePhases:
    def __init__(self):
        self.s = {}

    def __call__(self, _):
        return nullcontext()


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
    for file in expected:
        assert (tmp_path / "single" / file).read_bytes() == (tmp_path / "pair" / file).read_bytes()
        assert single["files"][file] == pair["files"][file]
        assert len(load_file(tmp_path / "pair" / file)) == 12


STACK = "layers.0.ffn.experts"


@pytest.fixture
def sealed(tmp_path, encode, request):
    plan = plan_for(native=getattr(request, "param", True))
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
            encode(output, plan, unit)
        else:
            spec = dict(unit=unit, plan_doc=plan, digests=DIGESTS, capture=CAPTURE,
                        code_sha256=dag.encode_code_sha256(NUMERICS, {}, plan=plan))
            fake_encode(spec, output, dict(WSC_HOST="sparky", WSC_JOB="cpu-fixture"), shapes=shapes, renderer=lambda: renderer)
        refs[unit["id"]] = pin(output / "unit.json")
    ref = put(tmp_path / "plan.json", plan)
    binding = dict(plan=ref, capture=CAPTURE, generation_id="b" * 32)
    dag.seal_pool(dict(binding, units=refs, depth=dict(sha256=A)), tmp_path)
    pins = dict(capture=dict(layers=1), source=DIGESTS, guard=GUARD, source_tensors_sha256=A, method=METHOD)
    spec = dict(binding, pool=pin(tmp_path / "pool/POOL_MANIFEST.json"), pins=pins, budget=BUDGET)
    _, pool = dag.open_pool(spec)
    release = dict(units=units, expert_units={x: dict(tensor=x + ".weight") for x in units if ".experts." in x},
                   source_keys={x: x + ".weight" for x in units if ".experts." not in x})
    evidence = dict(DIGESTS, bound=pool.bound, pool_manifest_sha256=pool.sha256, guard=GUARD, source_tensors_sha256=A, b2=METHOD)
    return SimpleNamespace(plan=plan, spec=spec, pool=pool, release=release, evidence=evidence)


def test_seal_binds_plan_anchors_source_and_each_expert_file(sealed):
    pool, spec = sealed.pool, sealed.spec
    path = pool.root / "POOL_MANIFEST.json"
    doc = dag.read(path)
    assert doc["schema"] == "dsv41.pool_manifest.v2" and doc["plan"] == sealed.plan
    assert doc["C_0"] == {"0": [["down", 256], ["gate", 256], ["up", 256]]}
    for change in (dict(source_tensors_sha256="f" * 64), dict(method=dict(METHOD, probes=2))):
        with pytest.raises(ValueError, match="source or probe"):
            dag.open_pool(dict(spec, pins=dict(spec["pins"], **change)))
    unit = sealed.plan["units"][-1]
    payload = pool.root / unit["id"] / "e001-R384.safetensors"
    data = payload.read_bytes()
    payload.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="tensor digest"):
        pool.check_files(unit, pool.record(unit), preload=True)
    doc["C_0"]["0"].append(["up", 384])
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
    result = b2.sparse_pool_prices(doc)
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
    prices = b2.sparse_pool_prices(doc)
    assert prices.available_mask[0][4].tolist() == [False] * 4 + [True]
    assert np.isnan(prices.planned_b2[0][4, :4]).all() and prices.planned_b2[0][4, 4] == 0


def test_later_cells_never_change_wave0_and_fill_never_changes_theta(scored):
    _, cost = scored
    doc = cost()
    first = b2.sparse_pool_prices(doc)
    doc["per_unit"][f"{STACK}.1.w1"][R2]["b2"] = 1e8  # Padding.
    filled = b2.sparse_pool_prices(doc)
    np.testing.assert_array_equal(first.planned_b2[0], filled.planned_b2[0])
    doc["per_unit"][f"{STACK}.1.w1"][R15]["b2"] = 1e7  # Requested winner.
    updated = b2.sparse_pool_prices(doc)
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
    with pytest.raises(ValueError, match="sparse cells"):
        b2.sparse_pool_prices(bad)
    bad = deepcopy(doc)
    bad["routing_evidence"]["stacks"][STACK]["span_exposure"][0][0][1] += 1
    with pytest.raises(ValueError, match="exposure"):
        b2.sparse_pool_prices(bad)
    bad = deepcopy(doc)
    bad["sparse_evidence"]["C_0"]["0"].pop()
    for field in ("cells", "span_cell_b2"):
        bad["routing_evidence"]["stacks"][STACK][field].pop()
    with pytest.raises(ValueError, match="unbound"):
        b2.sparse_pool_prices(bad)
    bad["evidence"]["pool_manifest_sha256"] = tensors.sha(dag.encode_dsv41_json(bad["sparse_evidence"]))
    with pytest.raises(ValueError, match="frozen C_0"):
        b2.sparse_pool_prices(bad)


def test_full_grid_prior_and_replay_refuse_sparse_evidence(sealed, scored, tmp_path):
    _, cost = scored
    spec = dict(units=sealed.release["units"], sensitivity=[put(tmp_path / "cost.json", cost())])
    with pytest.raises(ValueError, match="executable sparse pricing"):
        assemble_pqx_prices(spec, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="executable sparse pricing"):
        verify_pqx_routing_prior({}, spec, tmp_path)
