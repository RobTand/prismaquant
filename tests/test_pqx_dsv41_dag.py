"""DeepSeek-V4.1 on the fleet DAG: the capture input, the depth gate, the hosts, the pool, B2 and one whole campaign.

The campaign test runs the real recipe reader, graph, controller, ledger, Flux backend, worker entry and acceptance. Only the broker and
the GPU containers are fakes, on virtual time. Budget four cores and 8 GiB for one test process, including helpers.
The tests of real fleet files have the ``fleet_data`` mark."""
import builtins
from contextlib import closing, contextmanager, nullcontext
from copy import deepcopy
from dataclasses import replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from prismaquant import dag_flux_backend as adapter, dag_reconciler, dag_telemetry as tel, dag_worker_telemetry as wtel, flux_jobs as flux
from prismaquant import pact_campaign_reconcile as controller, pqx_dsv41_dag as D, pqx_dsv41_workers as K
from prismaquant.dag_protocol import (
    HOST_YIELD_PAUSE_S, AdmissionHold, ExclusiveLease, HostYield, JobState, JobStatus, StorageTier, SubmissionId, SubmissionRecord,
)
from prismaquant.urtq_names import format_urtq_name
from prismaquant.urtq_spec import urtq_linear_bytes
from tests.dag_fixtures import pqx_dsv41_dag as fixtures
from tests.dag_fixtures.pqx_dsv41_dag import (
    A,
    ATTENTION,
    Broker,
    FIT,
    GIB,
    GUARD,
    LAYERS,
    LIMITS,
    MENUS,
    NUMERICS,
    SHARED,
    SPARKS,
    bounds,
    campaign,
    fake_b2,
    fake_encode,
    fake_parity,
    fake_triton,
    live_result,
    make_broker,
    make_world,
    paired_rows,
    pin,
    put,
    sample,
    seal_earlier_pool,
    shape_of,
    split_parity,
    tensor_file,
    unit_files,
    write_capture,
)

CAMPAIGN = Path("/mnt/shared/flux-jobs/dsv41-urtq1-campaign-20261225")
LIVE = CAMPAIGN / "ws-c-pact-encode/data/capture_v2"
LIVE_SHA = "088493e86e48cc1e162e9d006f8029a59acae716d6cc3be30f8b7561c9cfdaed"
LIVE_PINS = CAMPAIGN / "integration/ws-c-multi-gpu/scripts/dsv41_pins.json"


@pytest.fixture
def world(tmp_path):
    return make_world(tmp_path)


# ---- the capture ------------------------------------------------------------------------------------------------------------


def snapshot(root):
    return {str(p.relative_to(root)): (s.st_size, s.st_mtime_ns, s.st_ino) for p in root.rglob("*") for s in [p.stat()]}


def test_the_capture_is_read_and_never_written(world):
    before = snapshot(world.root)
    g, done = D.open_capture(world.root, world.sha, world.pins, files=True)
    assert g["generation_id"] == "b" * 32 and set(done) == {"rows_000_002", "rows_002_004", "fisher_000_002_L01_03", "fisher_000_002_L00_01"}
    assert snapshot(world.root) == before


@pytest.mark.parametrize("where", ["part", "generation_sha256", "identity_sha256"])
@pytest.mark.parametrize("bad", [None, "", "A" * 64, "a" * 63, 7])
def test_a_digest_of_the_manifest_is_never_optional(world, where, bad):
    """Astra WS-C R2 P1-1. A null disabled the comparison, so one manifest digest accepted changed part bytes."""
    path = world.root / "CAPTURE_MANIFEST.json"
    m = D.read(path)
    if where == "part":
        m["parts"]["rows_002_004"] = bad
        doc = D.read(world.root / "rows_002_004/COMPLETE.json")
        doc["files"]["layer_01/dense.safetensors"]["tensors_sha256"] = "c" * 64
        put(world.root / "rows_002_004/COMPLETE.json", doc)
    else:
        m[where] = bad
    with pytest.raises(ValueError, match="no SHA-256 for"):
        D.open_capture(world.root, put(path, m)["sha256"], world.pins)
    with pytest.raises(ValueError, match="needs a SHA-256"):
        D.open_capture(world.root, None, world.pins)


def test_changed_missing_or_foreign_capture_bytes_are_refused(world):
    good = world.root / "rows_000_002/COMPLETE.json"
    raw = good.read_bytes()
    good.write_bytes(raw.replace(b'"wall_s": 1.0', b'"wall_s": 2.0'))
    with pytest.raises(ValueError, match="SHA-256"):
        D.open_capture(world.root, world.sha, world.pins)
    good.write_bytes(raw)
    marker = world.root / "rows_000_002/head.meta.json"
    held = marker.read_bytes()
    marker.write_bytes(b"{}")
    with pytest.raises(ValueError, match="a marker changed"):
        D.open_capture(world.root, world.sha, world.pins, files=True)
    marker.write_bytes(held)
    (world.root / "rows_004_006").mkdir()
    with pytest.raises(ValueError, match="missing or foreign parts"):
        D.open_capture(world.root, world.sha, world.pins)
    (world.root / "rows_004_006").rmdir()
    with pytest.raises(ValueError, match="another identity in .*numerics_sha256"):
        D.open_capture(world.root, world.sha, dict(world.pins, numerics_sha256="d" * 64))


def test_the_manifest_of_the_live_capture_has_the_approved_form():
    """The bytes of the live manifest are in the fixture data, so this runs on each machine."""
    raw = (Path(__file__).parent / "fixture-data/dsv41/capture_manifest.json").read_bytes()
    m = D.parse_dsv41_json(raw)
    assert hashlib.sha256(raw).hexdigest() == LIVE_SHA and m["generation_id"] == "b53b34388fd04f83908ac093e543ecd6"
    assert len(m["parts"]) == 16 and all(map(D.is_digest, [*m["parts"].values(), m["generation_sha256"], m["identity_sha256"]]))


@pytest.mark.fleet_data
def test_the_live_capture_opens_as_the_input_of_the_dag():
    """All 16 parts of generation b53b3438, with the numerics of the live tree. Nothing there may change."""
    before = {p: p.stat().st_mtime_ns for p in LIVE.iterdir()}
    assert D.tree_sha(CAMPAIGN / "ws-c-pact-encode/scripts", D.NUMERICS) == NUMERICS
    pins = dict(D.read(LIVE_PINS), numerics_sha256=NUMERICS)
    g, done = D.open_capture(LIVE, LIVE_SHA, pins, files=True)
    assert g["generation_id"] == "b53b34388fd04f83908ac093e543ecd6" and len(done) == 16
    blocks = [d for n, d in done.items() if n.startswith("rows_")]
    assert sum(d["rows"][1] - d["rows"][0] for d in blocks) == 256 and sum(d["active_targets"] for d in blocks) == 478_750
    plan = D.make_plan(g["plan"], dict(menus=dict(MENUS, routed=[1, 1.5, 2, 2.5, 3, 3.5]), experts=384, experts_per_unit=16, o_groups=8))
    assert plan["depth_layers"] == [2, 10, 20, 30, 39] and len(D.pilots(plan)) == 11
    leaves = [x for u in plan["units"] for x in D.leaves_of(u, plan)]
    assert len(leaves) == len(set(leaves)) == 46_681 and len(plan["units"]) == 40 * 24 + 40 + 1
    assert {p: p.stat().st_mtime_ns for p in LIVE.iterdir()} == before


# ---- hosts and requests -----------------------------------------------------------------------------------------------------


def build(world, until="dsv41_encode", b2=None, **changes):
    _, docs, graph, _, _ = controller._family(Path(world.recipe(b2, **changes)), until)
    return graph(docs, world.tmp / "out", until), docs


def test_trixie_gets_only_routed_units_that_it_is_qualified_for(world):
    graph, docs = build(world)
    hosts = {n: set(v.resource_req.eligible_hosts) for n, v in graph.nodes.items() if v.resource_req.gpus}
    routed = {n for n in hosts if n.startswith("dsv41_encode[") and "-e" in n}
    bulk = {n for n in routed if "dsv41_depth_gate" in graph.parents[n]}
    assert len(bulk) == 4 and all(hosts[n] == {*SPARKS, "celestia", "trixie"} for n in bulk)
    assert all("trixie" not in v for n, v in hosts.items() if n not in routed)
    assert all(len(hosts[n]) == 1 and hosts[n] <= set(SPARKS) for n in ("dsv41_encode[head]", "dsv41_encode[L00-dense]"))  # Only the Sparks have a measured rate.
    assert hosts["dsv41_parity[L00-spark]"] == set(SPARKS) and hosts["dsv41_parity[head-celestia]"] == {"celestia"}
    policy = docs["pins"]["fleet"]
    D.admits(policy, "trixie", "encode", "experts", [0, 16])
    for stage, kind, span in (("encode", "experts", [0, 17]), ("encode", "experts", [0, 0]), ("encode", "dense", None), ("encode", "head", None), ("parity", "experts", [0, 8]), ("capture", "experts", [0, 8])):
        with pytest.raises(ValueError, match="trixie may not run"):
            D.admits(policy, "trixie", stage, kind, span)
    # The size of a unit, another wheel, and no document each take trixie out. The other hosts stay.
    big, _ = build(world, encode=dict(world.encode, experts_per_unit=32))
    assert set(big.nodes["dsv41_encode[L01-e000-032]"].resource_req.eligible_hosts) == {*SPARKS, "celestia"}
    pins = deepcopy({k: v for k, v in world.pins.items() if k != "numerics_sha256"})
    pins["hosts"]["trixie"]["wheel_sha256"] = "e" * 64
    none = {k: v for k, v in world.execution.items() if k != "host_eligibility"}
    for change in (dict(pins=pins), dict(execution=none)):
        assert set(build(world, **change)[0].nodes["dsv41_encode[L01-e000-016]"].resource_req.eligible_hosts) == {*SPARKS, "celestia"}


def test_all_encode_hosts_need_a_clean_pilot_before_bulk(world, broker, monkeypatch):
    graph, _ = build(world)
    pilots = {n: node.resource_req.eligible_hosts for n, node in graph.nodes.items()
              if n.startswith("dsv41_encode[") and n in graph.parents["dsv41_depth_gate"]}
    assert {(hosts[0], graph.prepare(n, {})["unit"]["kind"]) for n, hosts in pilots.items()} == {
        *((h, k) for h in SPARKS for k in ("experts", "dense", "head")), ("trixie", "experts"), ("celestia", "experts")}
    assert all(len(hosts) == 1 and graph.prepare(n, {})["pilot_host"] == hosts[0] for n, hosts in pilots.items())
    assert "dsv41_depth_gate" in graph.parents["dsv41_encode[L01-e000-016]"]
    original = K.launch_dsv41

    def fail(spec, output, telemetry):
        if spec.get("pilot_host") == "trixie":
            raise ValueError("failed producer pilot")
        return original(spec, output, telemetry)

    monkeypatch.setattr(K, "launch_dsv41", fail)
    result = campaign(world, broker, "dsv41_encode")
    assert result["exit_code"] == 2 and pilots[result["first_unmet"]] == ("trixie",)
    assert "dsv41_depth_gate" not in result["attempts"]
    assert all(n in pilots for n in result["attempts"] if n.startswith("dsv41_encode["))


def test_inventory_passes_measured_storage_tiers_to_flux(world):
    path = Path(world.execution["host_eligibility"]["path"])
    inventory = D.read(path)
    inventory["hosts"][0]["storage_tiers"] = [dict(name="rdma_nvme_stage", bandwidth_gbps=50, capacity_gib=300, shared=True)]
    world.execution["host_eligibility"] = put(path, inventory)
    _, docs = build(world)
    caps = adapter.fleet_capacity(controller._fleet(docs))
    assert caps["trixie"].storage_tiers == (StorageTier("rdma_nvme_stage", 50, 300, True),)
    assert caps["dl380g10"].storage_tiers == ()


def test_each_host_gets_its_own_amounts_and_settings(world):
    graph, _ = build(world)
    node = graph.nodes["dsv41_encode[L01-e000-016]"]
    assert [(h, node.resource_req.on(h).cores, node.resource_req.on(h).memory_gib) for h in ("sparky", "celestia", "trixie")] == [("sparky", 10, 36), ("celestia", 6, 24), ("trixie", 4, 10)]
    request = dict(name="x", spec=dict(op="encode"))
    card, spark = (node.bind_host(deepcopy(request), (h,))["spec"] for h in ("trixie", "sparky"))
    assert (card["host"]["batch"], card["host"]["bank_cache"], card["host"]["lab"], card["host"]["model"]) == (4, True, True, "shared") and "host_eligibility" in card
    assert (spark["host"]["batch"], spark["host"]["unified"], spark["host"]["model"]) == (8, True, "staged") and "host_eligibility" not in spark


def test_uma_booking_rounds_once_and_keeps_spark_caps():
    assert D.booking(True, GIB + 1, GIB - 1)["booked_gib"] == 2
    assert D.booking(True, GIB + 1, GIB)["booked_gib"] == 3
    assert D.booking(True, 91 * GIB - 1, 17 * GIB + 1)["booked_gib"] == 108
    for h, u in ((91 * GIB, GIB), (90 * GIB, 18 * GIB + 1), (False, GIB), (0, GIB), (1, -1)):
        with pytest.raises(ValueError):
            D.booking(True, h, u)


def test_discrete_booking_charges_host_and_checks_vram_separately():
    budget = D.booking(False, 5 * GIB + 1, 4 * GIB)
    assert budget["booked_gib"] == 6
    doc = sample(6, False)
    assert D.check_memory(doc, budget)["combined_bytes"] == 5 * GIB
    for change in (dict(gpu_envelope_bytes=4 * GIB + 1), dict(cgroup_peak_bytes=5 * GIB + 2, combined_bytes=5 * GIB + 2),
                   dict(combined_bytes=9 * GIB), dict(rss_bytes=6 * GIB), dict(gpu_envelope_bytes=0)):
        with pytest.raises(ValueError):
            D.check_memory(doc | change, budget)


def test_worker_reads_cgroup_peak_and_file_once(tmp_path):
    budget = D.booking(True, **bounds(5, 4))
    (tmp_path / "memory.peak").write_text(str(5 * GIB))
    for invalid in (None, "anon 1", "file garbage", "file 1\nfile 2"):
        if invalid is not None:
            (tmp_path / "memory.stat").write_text(invalid)
        with pytest.raises(ValueError, match="cgroup memory"):
            K.memory_sample(budget, GIB, 4 * GIB, tmp_path)
    (tmp_path / "memory.stat").write_text(f"anon 1024\nfile {3 * GIB}\nfile_mapped 4096\n")
    got = K.memory_sample(budget, GIB, 4 * GIB, tmp_path)
    assert D.check_memory(got, budget) == sample(9)
    (tmp_path / "memory.peak").unlink()
    with pytest.raises(ValueError, match="cgroup memory"):
        K.memory_sample(budget, GIB, 4 * GIB, tmp_path)


def test_work_shapes_bind_their_own_booking_and_lease(world):
    world.execution["memory_bounds"]["encode"]["sparky"] = bounds(17, 20)
    graph, _ = build(world, "dsv41_b2", dict(world.tuning, roster_sha256=A, decision=decision(world)))
    req = lambda n: graph.nodes[n].resource_req
    mixed = req("dsv41_encode[L01-e000-016]")
    assert mixed.on("trixie").exclusive is None and mixed.on("sparklina").exclusive is None
    assert (mixed.on("sparky").memory_gib, mixed.on("sparky").exclusive) == (37, "sparky")
    assert req("dsv41_encode[head]").memory_gib == 35 and req("dsv41_parity[L02-spark]").memory_gib == 28
    assert [req(f"dsv41_b2[000_002-{part}]").on("sparky").memory_gib for part in ("forward", "L02_03", "drop")] == [92, 50, 2]
    assert [req(f"dsv41_b2[000_002-{part}]").exclusive for part in ("forward", "L02_03", "drop")] == ["gb10", "gb10", None]
    assert req("dsv41_b2_pilot").memory_gib == 8
    world.execution["memory_bounds"]["encode"]["sparklina"] = bounds(18, 20)
    world.execution["memory_bounds"]["head"] = {h: bounds(25, 15) for h in SPARKS}
    graph, _ = build(world)
    assert req("dsv41_encode[head]").exclusive == req("dsv41_encode[L00-dense]").exclusive == "gb10"
    assert req("dsv41_encode[L01-dense]").on("sparklina").memory_gib == 38
    assert req("dsv41_encode[L01-e000-016]").exclusive is None
    del world.execution["memory_bounds"]["encode"]["sparky"]
    with pytest.raises(ValueError, match="missing memory bounds for encode"):
        build(world)


def test_live_fv1e_gate_needs_owned_drain_and_empty_host(tmp_path):
    gate = adapter.GpuAdmission(tmp_path / "io", tmp_path / "admit", 60, frozenset(SPARKS))
    gate.io_gate.write_text("GO 10")
    doc = dict(epoch=10, io_gate=dict(ok=True, fresh=True, verdict="GO"),
               per_spark=dict(sparky=dict(ok=True, gate_state="BACKOFF", admit_exclusive=True, external_gpu_count=0, throttled=False)))
    verify = lambda size, hosts=(): gate.verify(["sparky"], True, lambda: 10, booked_gib=size, drained=hosts)
    put(gate.admission, doc)
    verify(36)
    verify(37, SPARKS)
    free = dict(ecores_free=9, ecores_gib_free=72)
    for row in (free, dict(ecores_free=8, ecores_gib_free=64), dict(ecores_free=0, ecores_gib_free=0)):
        put(gate.admission, dict(doc, cpu_overflow=dict(fv1e=dict(sparky=row))))
        verify(108, ("sparky",))
        for hosts in ((), ("sparklina",)):
            with pytest.raises(AdmissionHold, match="drained and empty"):
                verify(37, hosts)
    for bad in (None, {"sparky": {}}, {"sparky": dict(free, ecores_free=False)}):
        put(gate.admission, dict(doc, cpu_overflow=dict(fv1e=bad)))
        with pytest.raises(ValueError, match="GPU preflight failed.*fv1e"):
            verify(37, SPARKS)


def keys(graph, accepted):
    bound = {}
    for name in graph.nodes:
        if all(p in accepted for p in graph.parents[name]):
            bound[name] = graph.bind(name, bound, accepted)
    return {n: b.spec.node_key for n, b in bound.items()}


def decision(world, **b2):
    evidence = dict({k: A for k in D.EVIDENCE["top"] - {"bound", "guard", "b2"}}, bound={k: A for k in D.EVIDENCE["bound"]}, guard=GUARD,
                    b2=dict({k: A for k in ("writer_sha256", "draw_sha256", "mask_sha256")}, contract=D.CONTRACT, seed=17, probes=1, seq_len=4, draw_role="b2_fit", probe_distribution="rademacher", temperature=1.0) | b2)
    return put(world.tmp / "decision.json", dict(schema="prismaquant.pqx_release_decision.v1", plans=dict(tp1=A), evidence=evidence))


def test_limits_do_not_change_any_logical_key(world):
    graph, _ = build(world)
    ref = dict(path="/p", sha256=A)
    accepted = {n: dict.fromkeys(("capture", "plan", "unit", "parity", "depth"), ref) for n in graph.nodes}
    original = keys(graph, accepted)
    assert len(original) == len(graph.nodes)
    for shape, host in (("encode", "trixie"), ("parity", "celestia"), ("head", "sparky")):
        world.execution["memory_bounds"][shape][host]["host_limit_bytes"] -= 1
        assert keys(build(world)[0], accepted) == original
    world.execution["resources"]["memory_gib"] = 9
    assert keys(build(world)[0], accepted) == original


def test_restart_preserves_pilots_but_enforces_new_bulk_limit(world, broker):
    pilot = campaign(world, broker, "dsv41_depth_gate")
    assert pilot["exit_code"] == 0
    for limits in world.execution["memory_bounds"]["encode"].values():
        limits["host_limit_bytes"] = 5 * GIB - 1
    world.execution["resources"]["memory_gib"] = 9
    preview = controller.run_campaign(world.recipe(), world.tmp / "out", until="dsv41_depth_gate", dry_run=True)
    assert preview["missing"] == []
    result = campaign(world, broker, "dsv41_encode")
    for name, attempt in pilot["attempts"].items():
        assert result["attempts"][name]["pin"] == attempt["pin"]
    assert result["exit_code"] == 2
    assert "host memory evidence" in result["attempts"][result["first_unmet"]]["detail"]


def test_numeric_b2_tiling_and_pilot_dependencies(world):
    tuning = dict(world.tuning, active={"0:8": 1, "16:24": 1, "8:16": 1})
    assert list(D.b2_shards(tuning, 3, 24)) == ["000_008", "008_016", "016_024"]
    for active in ({"0:8": 1}, {"0:8": 1, "7:24": 1}, {"0:8": 1, "9:24": 1}, {"0:24": 1, "00:24": 1}):
        with pytest.raises(ValueError, match="tile"):
            D.b2_shards(dict(tuning, active=active), 3, 24)
    graph, _ = build(world, "dsv41_b2", dict(world.tuning, decision=decision(world)))
    for name in ("dsv41_b2[000_002-L00_02]", "dsv41_b2[002_004-forward]", "dsv41_b2[000_002-drop]", "dsv41_b2"):
        assert "dsv41_b2_pilot" in graph.parents[name]


def test_shared_preloads_follow_the_cut_order_and_feed_every_shard(world):
    graph, _ = build(world, "dsv41_b2", dict(world.tuning, decision=decision(world)))
    top, lower = "dsv41_b2[preload-L02_03]", "dsv41_b2[preload-L00_02]"
    assert {n for n, node in graph.nodes.items() if node.resource_req.io_preload} == {top, lower}
    assert graph.parents[top] == graph.parents["dsv41_b2[000_002-forward]"]
    assert graph.parents[lower] == ("dsv41_capture", "dsv41_encode", "dsv41_b2_pilot", top)
    for label, load in (("L02_03", top), ("L00_02", lower)):
        req = graph.nodes[load].resource_req
        assert (req.placement, req.cores, req.memory_gib, req.gpus, req.walltime_s, req.estimated_duration_s,
                req.output_bytes, req.host_limit_bytes) == ("cpu", 2, 2, 0, 1800, 240, 1 << 20, 2 * GIB)
        for shard in ("000_002", "002_004"):
            reverse = graph.nodes[f"dsv41_b2[{shard}-{label}]"]
            assert reverse.cache_group == f"dsv41_pool:{label}" and load in reverse.after
            assert reverse.colocate == f"dsv41_b2[{shard}-{'forward' if load == top else 'L02_03'}]"


@pytest.fixture
def eight_shards(world):
    world.pins["capture"].update(layers=40, fishers=[dict(rows=[0, 2], parts=[[0, 40]])])
    world.encode["depth_layers"] = list(D.DEPTH_LAYERS)
    world.pins["draws"]["b2_fit.safetensors"]["rows"] = 128
    tuning = dict(world.tuning, active={f"{r}:{r+16}": 1 for r in range(0, 128, 16)},
                  cuts=[f"{l}:{l+5}" for l in range(35, -1, -5)], decision=decision(world))
    root = world.tmp / "capture40"
    _, sha = write_capture(root, world.pins)
    _, docs, builder, *_ = controller._family(Path(world.recipe(tuning)), "dsv41_b2")
    docs["capture"].update(root=str(root), sha256=sha)
    return builder(docs, world.tmp / "out", "dsv41_b2")


def test_eight_shards_share_eight_preloads_with_one_cut_of_read_ahead(eight_shards):
    graph = eight_shards
    loads = {n for n, node in graph.nodes.items() if node.resource_req.io_preload}
    assert len(loads) == 8
    for lo in range(35, -1, -5):
        label = f"L{lo:02d}_{lo+5:02d}"
        load = f"dsv41_b2[preload-{label}]"
        assert load in loads
        cuts = {n for n, node in graph.nodes.items() if node.cache_group == f"dsv41_pool:{label}"}
        assert len(cuts) == 8 and all(load in graph.parents[n] for n in cuts)
        if lo >= 10:
            later = graph.nodes[f"dsv41_b2[preload-L{lo-10:02d}_{lo-5:02d}]"]
            assert set(later.any_after) == cuts and cuts.isdisjoint(later.after)
    assert set(graph.parents["dsv41_b2[preload-L20_25]"]) == {
        "dsv41_capture", "dsv41_encode", "dsv41_b2_pilot", "dsv41_b2[preload-L25_30]"}


@pytest.fixture
def schedule(world, broker):
    """Run the production graph on virtual hosts. Each submission finishes on the next tick."""
    records, held = {}, set()

    def lease(pool, owner, ttl):
        for h in pool.hosts:
            if h not in held:
                return ExclusiveLease(h, owner, broker.now + ttl)
        raise BlockingIOError

    def submit(spec, *, after):
        records[spec.node_key] = SubmissionRecord(spec.node_key, SubmissionId(spec.argv[0]))
        return records[spec.node_key]

    backend = SimpleNamespace(host_capacity=lambda: adapter.fleet_capacity(adapter.BUILTIN_FLEET),
                              reconcile=records.get, acquire_exclusive_lease=lease, submit=submit,
                              reclaim_expired_leases=lambda **kw: None,
                              poll=lambda ids: dict.fromkeys(ids, JobStatus(JobState.SUCCEEDED)))
    with closing(dag_reconciler.ControllerLedger(world.tmp / "ledger")) as db:
        def start(nodes):
            projected = {n: replace(v, argv=(n,), after=tuple(p for p in v.after if p in nodes), bind_host=None,
                                    resource_req=replace(v.resource_req, host_limit_bytes=None, output_bytes=0))
                         for n, v in nodes.items()}
            return dag_reconciler.Reconciler(D.CampaignGraph(projected), backend, db, world.tmp / "pins")
        yield start, held


def test_held_pilot_host_does_not_block_the_other_seven_shards(eight_shards, schedule):
    start, held = schedule
    run = start({n: v for n, v in eight_shards.nodes.items() if n.startswith("dsv41_b2")})
    pilot = "dsv41_b2[000_016-forward]"
    drops = {f"dsv41_b2[{r:03d}_{r+16:03d}-drop]" for r in range(16, 128, 16)}
    for _ in range(len(run.graph.nodes)):
        state = run.reconcile()
        if "dsv41_b2_pilot" in state.records:
            held.update(state.hosts[pilot])
        live = [n for n in state.records if n.endswith("-forward]") and n != pilot
                and n.replace("-forward]", "-drop]") not in state.accepted]
        assert len(live) <= 1 and all(held.isdisjoint(state.hosts[n]) for n in live)
        for n, node in run.graph.nodes.items():
            if node.any_after and n in state.records:
                assert state.accepted.keys() & set(node.any_after)
        if drops <= state.accepted.keys():
            break
    assert drops <= state.accepted.keys() and len(state.accepted) == 82
    assert "dsv41_b2[000_016-L30_35]" not in state.records
    held.clear()
    for _ in range(10):
        state = run.reconcile()
    assert state.accepted.keys() == run.graph.nodes.keys()


def test_encode_groups_49_units_and_dispatches_the_same_layer_to_three_gpus(world, schedule):
    start, _ = schedule
    del world.execution["host_eligibility"]
    graph, _ = build(world, encode=dict(world.encode, experts=384, experts_per_unit=8))
    units = {n: node for n, node in graph.nodes.items() if n.startswith("dsv41_encode[")}
    for n, node in units.items():
        layer = graph.prepare(n, {})["unit"]["layer"]
        assert node.cache_group == ("dsv41_source:head" if layer == -1 else f"dsv41_source:L{layer:02d}")
    bulk = {n: node for n, node in units.items() if "dsv41_depth_gate" in node.after}
    assert sum(n.startswith("dsv41_encode[L01-") for n in bulk) == 49
    state = start(bulk).reconcile()
    assert set(state.hosts.values()) == {(h,) for h in (*SPARKS, "celestia")}
    events, bad = tel.read_events(world.tmp / "pins" / tel.EVENTS_FILE)
    wave = [e for e in events if e["event"] == "dispatched"]
    assert not bad and [e["wave_hit"] for e in wave] == [False, True, True]
    assert all(e["node"].startswith("dsv41_encode[L01-") and e["cache_group"] == "dsv41_source:L01" for e in wave)


def test_standalone_b2_facts_checks_every_span(world):
    for active in ({"1:999": 7, "0:1": 2}, {"0:1": 2, "1:3": 4}, {"0:3": 6, "1:4": 7}):
        with pytest.raises(ValueError, match="tile"):
            D.b2_facts(dict(b2=dict(world.tuning, active=active), pins=world.pins, runtime=world.runtime), None, None, A, A)
    name = world.tuning["draw"]
    mask = bytes([0, 1, 0, 0] * 24)
    header = json.dumps(dict(completion_mask=dict(dtype="BOOL", shape=[24, 4], data_offsets=[0, 96]))).encode()
    draw = put(Path(world.runtime["draws"]) / name, len(header).to_bytes(8, "little") + header + mask)
    world.pins["draws"][name] = dict(rows=24, active_targets=24, sha256=draw["sha256"], mask_sha256=hashlib.sha256(mask).hexdigest())
    tuning = dict(world.tuning, active={"0:8": 8, "16:24": 8, "8:16": 8})
    facts = D.b2_facts(dict(b2=tuning, pins=world.pins, runtime=world.runtime), None,
                       SimpleNamespace(sha256=A, bound={}, guard=GUARD), A, A)
    assert facts["b2"]["draw_sha256"] == draw["sha256"]


def test_a_b2_setting_changes_no_key_of_the_encode(world):
    ref = dict(path=str(world.tmp / "x"), sha256=A)
    accepted = dict(dsv41_capture=dict(capture=ref, plan=ref))
    b2 = dict(world.tuning, roster_sha256=A, decision=decision(world))
    base = keys(build(world)[0], accepted)
    for change in ({}, dict(cuts=["0:3"]), dict(hosts=dict(sparky="staged")), dict(experts_per_token=3)):
        assert {n: k for n, k in keys(build(world, "dsv41_b2", dict(b2, **change))[0], accepted).items() if n in base} == base
    assert keys(build(world, encode=dict(world.encode, menus=dict(MENUS, routed=[1])))[0], accepted) != base


@pytest.mark.parametrize("field,value", [("seed", 17.0), ("probes", 1.0), ("probes", True), ("seq_len", 4.0), ("seed", True), ("probes", 0), ("temperature", True), ("temperature", 0.0)])
def test_a_decision_of_another_number_type_stops_before_any_job(world, field, value):
    """Astra WS-C R2 P1-3. ``17.0 == 17`` let the whole B2 run pass, and the reader of PrismaQuant refused its receipts."""
    b2 = dict(world.tuning, roster_sha256=A, decision=decision(world, **{field: value}))
    with pytest.raises(ValueError, match="exact integers"):
        D.recipe(world.recipe(b2), "dsv41_b2")
    good = D.read(decision(world)["path"])["evidence"]
    facts = deepcopy(good)
    facts["b2"][field] = value
    with pytest.raises(ValueError, match=rf"differs in \['b2.{field}'\]"):
        D.decided(good, facts)
    D.decided(good, deepcopy(good))


@pytest.mark.parametrize("change", [dict(draw_role="encode"), dict(probe_distribution="gaussian"), dict(temperature=2.), dict(temperature=True)])
def test_b2_method_is_fixed_before_loading_worker_inputs(world, change):
    tuning = world.tuning | change
    with pytest.raises(ValueError, match="B2 method"):
        build(world, "dsv41_b2", dict(tuning, decision=decision(world)))
    with pytest.raises(ValueError, match="B2 method"):
        K.b2(dict(b2=tuning, pins=world.pins), None, None)
    with pytest.raises(ValueError, match="B2 method"):
        D.read_dsv41_decision(**decision(world, **change))


def test_nested_decision_must_be_pinned_before_read(world):
    bad = dict(path="/never/read", sha256=None)
    with pytest.raises(ValueError, match="SHA-256"):
        D.read_dsv41_decision(**bad)
    for pin in (bad, dict(bad, sha256=A, extra=1), dict(path=bad["path"])):
        with pytest.raises(ValueError, match="SHA-256"):
            build(world, "dsv41_b2", dict(world.tuning, decision=pin))


def test_wrong_limits_sections_and_targets_are_refused(world):
    pins = {k: v for k, v in world.pins.items() if k != "numerics_sha256"}
    with pytest.raises(ValueError, match="approved BF16 limits"):
        D.recipe(world.recipe(pins=dict(pins, parity=dict(LIMITS, rel_m1=2 ** -7))), "dsv41_encode")
    with pytest.raises(ValueError, match="only the Sparks score"):
        D.recipe(world.recipe(dict(world.tuning, hosts=dict(trixie="shared"), decision=decision(world))), "dsv41_b2")
    with pytest.raises(ValueError, match="do not tile"):
        build(world, "dsv41_b2", dict(world.tuning, cuts=["2:3", "0:1"], roster_sha256=A, decision=decision(world)))
    spec = world.recipe()
    with pytest.raises(ValueError, match="not a target"):
        controller.run_campaign(spec, world.tmp / "out", until="verify", dry_run=True)


# ---- synthetic GPU results --------------------------------------------------------------------------------------------------


ROUTED = "layers.2.ffn.experts.0.w1"
NON_ROUTED = ("layers.2.ffn.shared_experts.w1", "layers.2.self_attn.wq_b", "layers.2.mlp.down_proj", "head")


def fisher(leaf, visits=2, value=4):
    import torch

    inputs = K.Inputs.__new__(K.Inputs)
    inputs.kind = "head" if leaf == "head" else "bank" if leaf == ROUTED else "dense"
    inputs.dev, inputs.layer = "cpu", 2
    inputs.t = dict(n_routed_experts=1, vocab_size=2, hidden_size=1)
    inputs.common = SimpleNamespace(leaves=lambda *_: {leaf: (leaf, 0, (2, 1))})
    inputs.gen = dict(identity=dict(method=dict(probes=2, seq_len=2)), plan=dict(fishers=[dict(rows=[0, 1])]))
    inputs.meta = [dict(draw=dict(rows=[0, 2]), hits=[visits])]
    inputs.fishers = [({leaf + ".p_out": torch.tensor([value, 0.])} if visits else {},
                       {leaf: dict(visits=visits, contributing=visits if value else 0, positive=int(bool(value)))}, 2)]
    return inputs


@pytest.mark.parametrize("visits,value,label", [(2, 4, "unit (routed policy)"), (2, 0, "unit (verified: 2 visits, 0 completion cotangents)"),
                                                (0, 0, "unit (verified: 0 visits, 0 completion cotangents)")])
def test_routed_unit_price_after_fisher_checks(visits, value, label):
    inputs = fisher(ROUTED, visits, value)
    inputs.check_fishers()
    assert inputs.price(ROUTED) == (None, label)


@pytest.mark.parametrize("leaf", NON_ROUTED)
def test_non_routed_keeps_committed_fisher_and_refuses_zero(leaf):
    inputs = fisher(leaf)
    inputs.gen["plan"]["fishers"].append(dict(rows=[1, 4]))
    inputs.fishers.append((*fisher(leaf, visits=6, value=8).fishers[0][:2], 6))
    inputs.check_fishers()
    p_out, price = inputs.price(leaf)
    assert p_out.tolist() == [7., 0.]
    assert price == ("exact completion diagonal" if leaf == "head" else "completion-masked Rademacher estimate")
    for visits in (0, 2):
        with pytest.raises(ValueError, match="without a price"):
            fisher(leaf, visits, 0).check_fishers()


@pytest.mark.parametrize("change", [dict(visits=1), dict(positive=2), dict(contributing=0), dict(contributing=5), dict(visits=-1), dict(positive=True)])
def test_bad_fisher_counts(change):
    inputs = fisher(ROUTED)
    inputs.fishers[0][1][ROUTED].update(change)
    with pytest.raises(ValueError, match="counts|routed"):
        inputs.check_fishers()


@pytest.mark.parametrize("leaf,change", [("head", dict(visits=77, contributing=77)), ("head", dict(contributing=1)),
                                        (ATTENTION, dict(visits=3)), (SHARED, dict(visits=1))])
def test_fisher_visits_match_the_scored_population(leaf, change):
    inputs = fisher(leaf)
    inputs.fishers[0][1][leaf].update(change)
    with pytest.raises(ValueError, match="head Fisher counts|dense visits"):
        inputs.check_fishers()


def test_fisher_marker_must_match_the_committed_population(tmp_path):
    inputs = fisher("head")
    inputs.digests, inputs.layer, inputs.production = {}, -1, False
    inputs.gen.update(identity_sha256=A, generation_id="generation")
    marker = dict(layer=-1, digests={}, draw=dict(rows=[0, 1]), part=tmp_path.name, identity_sha256=A,
                  generation_id="generation", active_targets=3)
    pin = put(tmp_path / "head.json", marker)
    with pytest.raises(ValueError, match="population differs"):
        inputs.marker(tmp_path, "head.json", dict(kind="fisher", rows=[0, 1], active_targets=2, markers={"head.json": pin["sha256"]}))


def test_missing_or_extra_fisher_vector_and_mismatched_marker(tmp_path):
    for visits in (0, 2):
        inputs = fisher(ROUTED, visits, 0)
        inputs.fishers[0][0].clear()
        inputs.fishers[0][0].update(fisher(ROUTED, 2 - visits).fishers[0][0])
        with pytest.raises(ValueError, match="Fisher vector"):
            inputs.check_fishers()
    with pytest.raises(ValueError, match="marker and the committed part differ"):
        inputs.committed(tmp_path, "v", dict(files=dict(v=dict(tensors_sha256=A))), dict(files=dict(v=dict(tensors_sha256="b" * 64))))


@pytest.mark.parametrize("kind", ["experts", "dense", "head"])
def test_row_reader_requires_exact_price_and_boolean(tmp_path, kind):
    unit = dict(kind=kind, layer=2, experts=[0, 1])
    unit_files(tmp_path, unit, dict(groups=1, menus=MENUS), {}, dict(unit="x"))
    rows = D.read(tmp_path / "part0.json")["rows"]
    head = D.dsv41_header(tmp_path / "part0.safetensors")
    routed = kind == "experts"
    assert all(r["unit_price"] is routed for r in rows)
    if routed:
        rows[0]["price"] = "unit (verified: 0 visits, 0 completion cotangents)"
    D.check_rows("unit", rows, head, GUARD)
    for change in (dict(unit_price=not routed), dict(unit_price=int(routed)), dict(price=None),
                   dict(price="unit (verified: bad)"), dict(price="exact completion diagonal" if routed else "unit (routed policy)")):
        with pytest.raises(ValueError, match="price policy"):
            D.check_rows("unit", [rows[0] | change, *rows[1:]], head, GUARD)


@pytest.mark.parametrize("key", ["rel_frob", "max_row_rel_frob"])
@pytest.mark.parametrize("value", [-.01, True, math.nan, math.inf, -math.inf])
def test_dag_rejects_invalid_guard_measurements(tmp_path, key, value):
    unit_files(tmp_path, dict(kind="head", layer=-1), dict(menus=MENUS), {}, dict(unit="head"))
    rows = D.read(tmp_path / "part0.json")["rows"]
    rows[0]["guard"][key] = value
    with pytest.raises(ValueError, match="guard error"):
        D.check_rows("head", rows, D.dsv41_header(tmp_path / "part0.safetensors"), GUARD)


# ---- the depth gate ---------------------------------------------------------------------------------------------------------


def test_production_depth_requires_all_layers_and_paired_input(world, monkeypatch):
    settings = dict(world.encode, depth_layers=[10, 20, 30, 39])
    with pytest.raises(ValueError, match="depth_layers must include"):
        D.make_plan(dict(layers=40), settings)
    monkeypatch.setattr(D, "generation", lambda *_: dict(plan=dict(layers=40)))
    del settings["paired_l2"], settings["depth_layers"]
    with pytest.raises(ValueError, match="paired_l2"):
        build(world, "dsv41_depth_gate", encode=settings)


def test_l2_default_and_explicit_depths_select_dense_experts_and_head(world):
    settings = {k: v for k, v in world.encode.items() if k != "depth_layers"}
    plan = D.make_plan(dict(layers=40), settings)
    assert plan["depth_layers"] == [2, 10, 20, 30, 39]
    assert set(D.pilots(plan).values()) == {"head", *(f"L{l:02d}-{kind}" for l in (2, 10, 20, 30, 39) for kind in ("dense", "e000-016"))}
    graph, _ = build(world, "dsv41_depth_gate", encode=dict(world.encode, depth_layers=[2]))
    assert {n for n in graph.nodes if n.startswith("dsv41_parity")} == {f"dsv41_parity[{l}-{f}]" for l in ("head", "L02") for f in ("spark", "celestia")}
    for invalid in ([True], [2, 2], [], [2.0], [-1], [3]):
        with pytest.raises(ValueError, match="depth_layers"):
            D.make_plan(dict(layers=3), dict(settings, depth_layers=invalid))


@pytest.mark.parametrize("delta,omit", [(False, None), (False, 4.5), (True, None)])
def test_depth_pilots_cover_the_routed_menu_on_both_families(world, delta, omit):
    root = world.tmp / "depth"
    capture = dict(root=str(world.root), sha256=world.sha, kept={})
    shape = dict(layers=40)
    settings = dict(experts=384, experts_per_unit=16, o_groups=2)
    rates = [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5]
    menus = {k: v for k, v in MENUS.items() if k != "routed"}
    spec = dict(capture=capture, parity={}, producers={}, limits=LIMITS, routed_only=delta)
    base = {}
    if delta:
        original = D.make_plan(shape, dict(settings, menus=MENUS))
        ref = put(root / "base.json", original)
        depth = put(root / "depth.json", dict(schema="dsv41.depth.v4", verdict="PASS", plan_sha256=ref["sha256"],
                                              capture_manifest_sha256=world.sha))
        pool = put(root / "pool.json", dict(bound=dict(plan_sha256=ref["sha256"], depth_receipt_sha256=depth["sha256"])))
        spec.update(base_depth=depth, base_pool=dict(plan=ref, pool=pool))
        base = dict(base_plan=original, base_plan_sha256=ref["sha256"], base_pool_manifest_sha256=pool["sha256"])
        rates = menus["routed"] = [r for r in rates if r not in (1, 1.5)]
    plan = D.make_plan(shape, dict(settings, allow_v11=True, menus=menus), **base)
    spec.update(plan=put(root / "plan.json", plan), depth_layers=plan["depth_layers"])
    if not delta:
        pairs = D.read(world.encode["paired_l2"]["path"])
        spec["paired_l2"] = put(root / "paired.json", dict(pairs, plan_sha256=spec["plan"]["sha256"], code_sha256=A))

    units = {u["id"]: u for u in D.delta_units(plan)}
    pilots = D.pilots(plan, routed_only=delta, units=units.values())
    seen = {"spark": set(), "celestia": set()}
    budget = D.booking(True, **bounds(16, 20))
    for layer in [2, 10, 20, 30, 39] + ([] if delta else [-1]):
        refs = {}
        for (l, kind), name in pilots.items():
            if l != layer:
                continue
            unit = units[name]
            if kind == "experts":
                assert unit["experts"] == [0, 9 if delta else 8]
                cells = [[leaf, r, r != omit] for leaf, r in sorted(D.cells(unit, plan))]
                refs[name] = put(root / name / "unit.json", dict(unit=unit, cells=cells, capture=capture, code_sha256=A,
                    budget=budget, **sample(budget["booked_gib"]), peak_bytes=5 * GIB, wall_s=1.))
            else:
                fake_encode(dict(unit=unit, plan_doc=plan, digests=world.pins["source"], capture=capture),
                            root / name, dict(WSC_HOST="sparky", WSC_JOB="f1"))
                refs[name] = pin(root / name / "unit.json")
        by = spec["parity"][str(layer)] = {}
        for family, host in (("spark", "sparky"), ("celestia", "celestia")):
            request = dict(layer=layer, family=family, units=refs, guard=GUARD, limits=LIMITS,
                           policy=world.pins["fleet"], hosts=world.pins["hosts"], routed_only=delta)
            pins = request["hosts"][family]
            path = root / family / str(layer)
            fake_parity(request, path, dict(WSC_HOST=host, WSC_IMAGE_ID=pins["image_id"], WSC_WHEEL_SHA=pins["wheel_sha256"]))
            by[family] = dict(spec=request, parity=pin(path / "parity.json"))
            if layer >= 0:
                seen[family].update(D.read(path / "parity.json")["live"]["moe"]["rates"])
    assert seen == {family: set(rates) - {omit} for family in ("spark", "celestia")}
    if omit is None:
        assert D.check_depth(spec)["verdict"] == "PASS"
    else:
        with pytest.raises(ValueError, match=r"did not exercise planned rates \[4\.5\]"):
            D.check_depth(spec)


@pytest.fixture
def comparison():
    menus = dict(shared=[3, 4], attn=[3, 5])
    pairs = list(paired_rows(menus))
    cells = {(D.L2_LEAVES[p["leaf"]], p["rate"]): (True, p["fisher"]["tensors_sha256"]) for p in pairs}
    return pairs, lambda: D.check_paired_l2(pairs, menus, cells, A)


@pytest.mark.parametrize("leaf", [SHARED, ATTENTION])
def test_paired_l2_holds_only_if_summed_loss_is_higher_in_both_groups(comparison, leaf):
    pairs, verify = comparison
    first, second, third, fourth = [p for p in pairs if p["leaf"] == leaf]
    verify()  # Ties pass.
    first["fisher"]["token_loss"] = 3.
    verify()  # Only the first group is worse.
    third["fisher"]["token_loss"], fourth["fisher"]["token_loss"] = 3., 1.
    verify()  # One loss rose, but the sum did not.
    fourth["fisher"]["token_loss"] = math.nextafter(1., 2.)
    with pytest.raises(ValueError, match="higher Fisher token loss"):
        verify()
    third["unit"]["admitted"] = False
    with pytest.raises(ValueError, match="conflicting unit cell"):
        verify()
    third["unit"]["admitted"] = True
    second["fisher"]["token_loss"] = 0.
    verify()  # Only the second group is worse.
    second["unit"]["admitted"] = fourth["unit"]["admitted"] = False
    with pytest.raises(ValueError, match="higher Fisher token loss"):
        verify()  # A Fisher-only rate cannot offset the loss on common rates.


@pytest.mark.parametrize("index", range(8))
def test_paired_l2_holds_each_lost_rate_and_missing_pair(comparison, index):
    pairs, verify = comparison
    pairs[index]["fisher"]["admitted"] = False
    with pytest.raises(ValueError, match="Fisher lost unit rate"):
        verify()
    pairs.pop(index)
    with pytest.raises(ValueError, match="missing L2 pairs"):
        verify()


@pytest.mark.parametrize("arm", ["fisher", "unit"])
@pytest.mark.parametrize("key,bad", [
    ("rows", [20, 27]), ("rows", [28, 36]), ("rows", [20., 28]), ("grams_sha256", "b" * 64), ("grams_sha256", "bad"),
    ("probe_seeds", []), ("probe_seeds", [20270102, 20270101]), ("probe_seeds", [1, True]), ("admitted", 1),
    ("token_loss", math.inf), ("token_loss", math.nan), ("token_loss", -0.1), ("token_loss", True), ("token_loss", None),
])
def test_paired_l2_requires_provenance_and_valid_scores(comparison, arm, key, bad):
    pairs, verify = comparison
    row = pairs[0][arm]
    row[key] = bad
    with pytest.raises(ValueError):
        verify()
    del row[key]
    with pytest.raises(ValueError):
        verify()


def test_paired_l2_rejects_duplicate_or_unplanned_cells_and_other_pilot(comparison):
    pairs, verify = comparison
    original = pairs[0]
    for bad in (pairs[1], dict(original, rate=6), dict(original, leaf="head"), dict(original, unit=None)):
        pairs[0] = bad
        with pytest.raises(ValueError):
            verify()
    pairs[0] = original
    original["fisher"]["admitted"] = original["unit"]["admitted"] = False
    with pytest.raises(ValueError, match="differs from the pilot"):
        verify()


def test_depth_gate_binds_l2_to_the_pinned_plan_capture_and_encode_draw(world):
    graph, docs = build(world, "dsv41_depth_gate")
    data = world.tmp / "pilots"
    capture = graph.prepare("dsv41_capture", {})
    accepted = dict(dsv41_capture=dict(plan=put(data / "plan.json", capture["plan"])))
    for name in graph.nodes:
        if name == "dsv41_capture":
            continue
        spec = graph.prepare(name, accepted)
        if name == "dsv41_depth_gate":
            break
        host = spec.get("pilot_host", "sparky" if spec.get("family", "spark") == "spark" else "celestia")
        family = world.pins["fleet"][host]["kind"]
        shape = "parity" if spec["op"] == "parity" else D.encode_shape(spec["unit"])
        spec["budget"] = D.booking(host in SPARKS, **world.execution["memory_bounds"][shape][host])
        env = dict(WSC_HOST=host, WSC_JOB="f1",
                   WSC_IMAGE_ID=world.pins["hosts"][family]["image_id"], WSC_WHEEL_SHA=world.pins["hosts"][family]["wheel_sha256"])
        output = data / name
        if spec["op"] == "parity":
            fake_parity(spec, output, env)
            key = "parity"
        else:
            fake_encode(spec, output, env)
            key = "unit"
        path = output / f"{key}.json"
        accepted[name] = {key: dict(path=str(path), sha256=D.file_sha(path))}
    assert spec["require_paired_l2"] is True and spec["depth_layers"] == [0, 2]
    D.depth_gate(spec, data)
    assert D.read(D.accept_dsv41("depth", spec, data)["depth"]["path"])["paired_l2"] == docs["encode"]["paired_l2"]
    for ref in (None, dict(spec["paired_l2"], sha256=A), dict(spec["paired_l2"], path=str(data / "absent"))):
        with pytest.raises(ValueError, match="paired L2|SHA-256"):
            D.check_depth(dict(spec, paired_l2=ref))
    good = D.read(spec["paired_l2"]["path"])
    for change in (dict(code_sha256=A), dict(guard=dict(GUARD, version="different")), dict(plan_sha256=A), dict(capture_manifest_sha256=A), dict(draw_role="b2_fit"), dict(pairs=[])):
        with pytest.raises(ValueError, match="paired L2|missing L2"):
            D.check_depth(dict(spec, paired_l2=put(data / "bad.json", good | change)))
    for field, arms in (("grams_sha256", ["fisher", "unit"]), ("tensors_sha256", ["fisher"]), ("tensors_sha256", ["unit"])):
        changed = deepcopy(good)
        for arm in arms:
            changed["pairs"][0][arm][field] = "f" * 64
        with pytest.raises(ValueError, match="L2|Fisher cell"):
            D.check_depth(dict(spec, paired_l2=put(data / "bad.json", changed)))
    ref = spec["parity"]["2"]["spark"]["parity"]
    bad = D.read(ref["path"])
    empty = deepcopy(bad)
    empty["live"]["moe"] = {}
    empty["resident_delta_bytes"].pop()
    item = spec["parity"]["2"]["spark"]
    item["parity"] = put(data / "empty.json", empty)
    with pytest.raises(ValueError, match="live MoE"):
        D.check_parity("L2", empty, item["spec"], D._units(item["spec"]["units"]))
    with pytest.raises(ValueError, match="live MoE"):
        D.check_depth(spec)
    del bad["cgroup_peak_bytes"]
    spec["parity"]["2"]["spark"]["parity"] = put(data / "changed.json", bad)
    with pytest.raises(ValueError, match="cgroup_peak_bytes"):
        D.check_depth(spec)


@pytest.fixture
def judged(tmp_path, world):
    """The request and the receipt of the parity of one layer: a dense unit and an expert unit."""
    plan = D.make_plan(world.gen["plan"], world.encode)
    spec = dict(op="parity", layer=0, family="spark", limits=LIMITS, guard=GUARD, policy=world.pins["fleet"], hosts={k: world.pins["hosts"][k] for k in D.KINDS}, digests=D.checkpoint(world.pins["source"]), units={})
    for u in plan["units"]:
        if u["id"] in ("L00-dense", "L00-e000-016"):
            here = tmp_path / u["id"]
            fake_encode(dict(unit=u, plan_doc=plan, digests=spec["digests"], capture={}), here, dict(WSC_HOST="sparky", WSC_JOB="f1"), refuse={("layers.0.ffn.experts.3.w2", 1.5)})
            spec["units"][u["id"]] = dict(path=str(here / "unit.json"), sha256=D.file_sha(here / "unit.json"))
    env = dict(WSC_HOST="sparklina", WSC_JOB="f2", WSC_IMAGE_ID=world.pins["hosts"]["spark"]["image_id"], WSC_WHEEL_SHA=world.pins["hosts"]["spark"]["wheel_sha256"])
    fake_parity(spec, tmp_path / "judge", env)
    return SimpleNamespace(spec=spec, doc=D.read(tmp_path / "judge/parity.json"), units=D._units(spec["units"]), check=lambda doc, spec=spec: D.check_parity("p", doc, spec, D._units(spec["units"])))


def test_the_depth_gate_takes_a_good_receipt_and_its_limits_are_exact(judged):
    judged.check(judged.doc)
    assert LIMITS == dict(rel_m1=0.00390625, rel_m32=0.00390625, rel_post_down=0.00390625, rel_teacher_pre_down=0.0078125)
    leaf = next(iter(judged.doc["live"]["linear"]))
    for path, limit in ((("linear", leaf, "rel_m1"), 2 ** -8), (("linear", leaf, "rel_m32"), 2 ** -8), (("moe", "m6", "rel_post_down"), 2 ** -8), (("moe", "m64", "rel_teacher_pre_down"), 2 ** -7)):
        for value, good in ((limit, True), (math.nextafter(limit, 1), False), (None, False), (-1e-9, False), (True, False)):
            doc = deepcopy(judged.doc)
            doc["live"][path[0]][path[1]][path[2]] = value
            if good:
                judged.check(doc)
            else:
                with pytest.raises(ValueError, match="live errors over the limits"):
                    judged.check(doc)


@pytest.mark.parametrize("field", D.MEMORY_FIELDS)
def test_depth_and_unit_require_each_memory_field(judged, field):
    del judged.doc[field]
    with pytest.raises(ValueError, match=field):
        judged.check(judged.doc)
    unit = next(iter(judged.units.values()))
    del unit[field]
    with pytest.raises(ValueError, match=field):
        D.check_unit(unit)


@pytest.mark.parametrize("change", [dict(cgroup_peak_bytes=16 * GIB + 1), dict(cgroup_file_bytes=5 * GIB + 1),
                                    dict(gpu_envelope_bytes=20 * GIB + 1), dict(booked_gib=37), dict(combined_bytes=8 * GIB)])
def test_unit_refuses_overrun_or_false_charge(judged, change):
    with pytest.raises(ValueError):
        D.check_unit(next(iter(judged.units.values())) | change)


def test_pilot_rechecks_both_pinned_sweeps_and_memory_before_expansion(tmp_path):
    spec = dict(op="pilot", parts=[])
    for shape, layers, h, size in (("b2_forward", None, 75, 92), ("b2_reverse", [2, 3], 30, 47)):
        budget = D.booking(True, **bounds(h, 17))
        sweep = put(tmp_path / shape / "sweep", dict(wall_s=1, peaks=dict(conservative_uma=5 * GIB, cuda_reserved=4 * GIB, maxrss=GIB)))
        doc = dict(sample(size), budget=budget, part=dict(name=shape, layers=layers, rows=[0, 2]), env=dict(WSC_HOST="sparky"), sweep="sweep", files=dict(sweep=sweep["sha256"]))
        spec["parts"].append(put(tmp_path / shape / "part.json", doc))
    D.b2_pilot(spec, tmp_path)
    record = D.read(D.accept_dsv41("pilot", spec, tmp_path)["pilot"]["path"])
    assert [r["booked_gib"] for r in record["parts"].values()] == [92, 47]
    record["parts"]["b2_reverse"].pop("cgroup_file_bytes")
    put(tmp_path / "pilot.json", record)
    with pytest.raises(ValueError, match="another B2 pilot"):
        D.accept_dsv41("pilot", spec, tmp_path)
    for field in (*D.MEMORY_FIELDS, "overrun"):
        bad = dict(doc)
        if field == "overrun":
            bad.update(cgroup_peak_bytes=31 * GIB, combined_bytes=35 * GIB)
        else:
            del bad[field]
        spec["parts"][1] = put(tmp_path / "b2_reverse/part.json", bad)
        with pytest.raises(ValueError):
            D.b2_pilot(spec, tmp_path)


@pytest.mark.parametrize("field", ["cuda_reserved", "maxrss", "conservative_uma"])
@pytest.mark.parametrize("value", [-1, 0, True, 1.0, 3 * GIB, 6 * GIB])
def test_pilot_rejects_invalid_sweep_peaks(tmp_path, field, value):
    peaks = dict(cuda_reserved=4 * GIB, maxrss=GIB, conservative_uma=5 * GIB)
    peaks[field] = value
    sweep = put(tmp_path / "sweep", dict(peaks=peaks, wall_s=1))
    doc = dict(sample(36), budget=D.booking(True, **bounds(16, 20)), env=dict(WSC_HOST="sparky"),
               part=dict(name="first", layers=None), sweep="sweep", files=dict(sweep=sweep["sha256"]))
    with pytest.raises(ValueError, match=f"{field}|sweep limits"):
        D.part_memory(doc, tmp_path)


def test_sweep_peak_uses_the_larger_sampled_rss(tmp_path):
    peaks = dict(cuda_reserved=4 * GIB, maxrss=GIB - 2, rss=GIB)
    doc = dict(sample(36), budget=D.booking(True, **bounds(16, 20)), env=dict(WSC_HOST="sparky"),
               part=dict(name="first", layers=None), sweep="sweep")
    for total in (5 * GIB - 2, 5 * GIB - 1, 5 * GIB):
        sweep = put(tmp_path / "sweep", dict(peaks=dict(peaks, conservative_uma=total), wall_s=1))
        assert D.part_memory(dict(doc, files=dict(sweep=sweep["sha256"])), tmp_path)[1]["peak_bytes"] == total
    for total in (5 * GIB - 3, 5 * GIB + 1):
        sweep = put(tmp_path / "sweep", dict(peaks=dict(peaks, conservative_uma=total), wall_s=1))
        with pytest.raises(ValueError, match="sweep limits"):
            D.part_memory(dict(doc, files=dict(sweep=sweep["sha256"])), tmp_path)


def test_a_depth_receipt_without_a_routed_or_dense_measurement_is_refused(judged):
    """Astra WS-C R2 P1-2. A receipt that rejected its own experts had no MoE plan and passed."""
    lost = deepcopy(judged.doc)  # The attack of the audit: mark each w2 cell rejected, drop the MoE plan, keep the rest consistent.
    lost["cell_list"] = [[x, r, ok and not (".experts." in x and x.endswith("w2"))] for x, r, ok in lost["cell_list"]]
    lost |= dict(live=dict(lost["live"], moe=None), stored_guard_checked=sum(ok for *_, ok in lost["cell_list"]))
    lost["rates"], lost["native_fallback"] = D.picked(lost["cell_list"])
    lost["resident_delta_bytes"] = [0] * len(lost["live"]["linear"])
    with pytest.raises(ValueError, match="not of each cell"):
        judged.check(lost)
    no_moe, no_dense = deepcopy(judged.doc), deepcopy(judged.doc)
    no_moe["live"]["moe"], no_dense["live"]["linear"] = None, {}
    with pytest.raises(ValueError, match="needs a live MoE measurement"):
        judged.check(no_moe)
    with pytest.raises(ValueError, match="not those of each dense leaf"):
        judged.check(no_dense)
    with pytest.raises(ValueError, match="native fallback that the plan does not have"):
        judged.check(dict(judged.doc, native_fallback=["layers.0.attn.wq_a"]))
    # The units themselves decide which kinds are there, so a gate over only one kind is no gate.
    for drop in judged.spec["units"]:
        spec = dict(judged.spec, units={k: v for k, v in judged.spec["units"].items() if k != drop})
        listed = sorted(c for u in D._units(spec["units"]).values() for c in u["cells"])
        rates, live = live_result(listed)
        doc = dict(judged.doc, units={n: D.digest(u) for n, u in D._units(spec["units"]).items()}, cell_list=listed, stored_guard_checked=sum(ok for *_, ok in listed), rates=rates, live=live)
        with pytest.raises(ValueError, match="needs a dense and an expert unit"):
            judged.check(doc, spec)


@pytest.mark.parametrize("key", ["m6", "m64", "experts", "rates", "resident_delta"])
def test_body_parity_requires_every_routed_measurement(judged, key):
    moe = judged.doc["live"]["moe"]
    moe[key] = [True, 1.5] if key == "rates" else None
    with pytest.raises(ValueError):
        judged.check(judged.doc)
    del moe[key]
    with pytest.raises(ValueError):
        judged.check(judged.doc)


def test_head_accepts_only_a_null_moe_result():
    cells = [["head", 5, True]]
    rates, live = live_result(cells)
    doc = dict(rates=rates, live=live, native_fallback=[], resident_delta_bytes=[0])
    D.check_live("head", doc, cells, LIMITS, head=True)
    for live["moe"] in ({}, dict(experts=0)):
        with pytest.raises(ValueError, match="live MoE"):
            D.check_live("head", doc, cells, LIMITS, head=True)


def test_a_receipt_of_another_host_unit_or_resident_size_is_refused(judged):
    env = judged.doc["env"]
    for change, why in ((dict(env=dict(env, WSC_HOST="celestia")), "another host"), (dict(env=dict(env, WSC_HOST="trixie")), "another host"), (dict(env=dict(env, WSC_WHEEL_SHA=A)), "another host"),
                        (dict(units={k: A for k in judged.doc["units"]}), "another layer, guard or unit"), (dict(layer=2), "another layer"), (dict(resident_delta_bytes=[0]), "resident delta")):
        with pytest.raises(ValueError, match=why):
            judged.check(dict(judged.doc, **change))
    doc = deepcopy(judged.doc)
    doc["live"]["moe"]["resident_delta"] = 4
    doc["resident_delta_bytes"][-1] = 4
    with pytest.raises(ValueError, match="resident delta"):
        judged.check(doc)


def test_the_gate_needs_each_layer_on_both_families(judged, tmp_path):
    item = lambda layer, family: dict(parity=A, spec=dict(layer=layer, family=family))
    full = {str(l): {f: item(l, f) for f in D.FAMILIES} for l in (0, 2, -1)}
    for lost in ({k: v for k, v in full.items() if k != "-1"}, full | {"2": dict(spark=full["2"]["spark"])}):
        with pytest.raises(ValueError, match="needs a parity receipt of the layers"):
            D.depth_gate(dict(depth_layers=[0, 2], parity=lost, limits=LIMITS), tmp_path)


def test_pool_returns_only_verified_marker_rows(tmp_path, monkeypatch):
    unit = dict(id="head", kind="head", layer=-1)
    plan = dict(units=[unit], menus=MENUS)
    root = tmp_path / "pool"
    here = root / "head"
    bound = dict(pool=str(root))
    bind = dict(bound, unit="head", claim="owned")
    unit_files(here, unit, plan, {}, bind)
    got = D.check_unit_files(here, unit, plan, GUARD, {}, bind)
    ref = put(here / "COMPLETE.json", dict(got, bind=bind, job=dict(exit=0)))
    pin = put(root / "POOL_MANIFEST.json", dict(schema="dsv41.pool_manifest.v1", native_fallback=[], bound=bound, units=dict(head=ref["sha256"])))
    pool = D.Pool(root, pin["sha256"], plan, GUARD, {})
    load = D.load_dsv41_json
    marker = here / "part0.json"

    def replace_marker(path, sha256=None):
        doc, sha = load(path, sha256)
        if path == marker:
            put(marker, dict(doc, rows=[dict(row, admitted=False) for row in doc["rows"]]))
        return doc, sha

    monkeypatch.setattr(D, "load_dsv41_json", replace_marker)
    assert [r["admitted"] for r, *_ in pool.unit(unit)] == [True, True]
    assert not load(marker)[0]["rows"][0]["admitted"]
    pool.records["head"] = None
    (here / "COMPLETE.json").unlink()
    with pytest.raises(ValueError, match="unit digest"):
        pool.unit(unit)


def test_a_unit_without_an_admitted_rate_never_enters_the_pool(world, tmp_path):
    plan = D.make_plan(world.gen["plan"], world.encode)
    unit = plan["units"][2]
    leaf = "layers.2.ffn.experts.0.w1"
    with pytest.raises(ValueError, match="leaves without an admitted rate.*w1.*native fallback"):
        fake_encode(dict(unit=unit, plan_doc=plan, digests={}, capture={}), tmp_path / "u", dict(WSC_HOST="sparky", WSC_JOB="f"), refuse={(leaf, 1), (leaf, 1.5)})


# ---- the launch -------------------------------------------------------------------------------------------------------------


@pytest.fixture
def job(world, tmp_path, monkeypatch):
    """One GPU job on trixie up to its container. ``busy`` is what the lab runs."""
    state = SimpleNamespace(busy="", commands=[], code=0, state=tmp_path / "state")
    for name in ("scratch", "native", "io"):
        (tmp_path / name).mkdir()
    (tmp_path / "io/lib.so").write_bytes(b"rs")
    import zipfile
    with zipfile.ZipFile(tmp_path / "t.whl", "w") as z:
        z.writestr("pqx_ext/__init__.py", "")
    for k, v in dict(TMPDIR=tmp_path / "scratch", OUT=tmp_path / "native", FLUX_JOB_ID="f9").items():
        monkeypatch.setenv(k, str(v))
    monkeypatch.setattr(D, "STATE", state.state)

    def run(command, **_kwargs):
        state.commands.append(command)
        text = dict(image="trixie-image\n").get(command[1], state.busy if command[0] == "nvidia-smi" else "")
        return subprocess.CompletedProcess(command, 0, text, "")

    def start(command):
        state.commands.append(command)
        state.during and state.during()
        return SimpleNamespace(wait=lambda timeout: state.code)

    state.during = None
    host = dict(D.KINDS["trixie"], memory_gib=10, name="trixie", kind="trixie", model="shared", image="reg/t", wheel=str(tmp_path / "t.whl"), pins=dict(wheel_sha256=D.file_sha(tmp_path / "t.whl"), image_id="trixie-image"))
    spec = dict(op="encode", unit=dict(kind="experts", experts=[0, 16]), policy=world.pins["fleet"], host=host, capture=dict(root=str(world.root)), runtime=dict(world.runtime, io_rs_root=str(tmp_path / "io"), io_rs=dict(trixie="lib.so", spark="lib.so")))
    spec["budget"] = D.booking(False, **bounds(10, 9))
    state.launch = lambda spec=spec, n=1: K.launch_dsv41(spec, tmp_path / f"{'b' * 64}/{n}/result", SimpleNamespace(work=lambda **k: state.__dict__.update(work=k)), run, start)
    state.spec, state.native, state.tmp = spec, tmp_path / "native", tmp_path
    return state


def test_a_job_yields_to_the_lab_before_and_after_its_container(job, monkeypatch):
    monkeypatch.setattr(K, "lab_work", lambda memory, run: "a GPU process: 77" if job.busy else None)
    job.busy = "77"
    with pytest.raises(HostYield, match="trixie has other work: a GPU process: 77"):
        job.launch()
    assert not any(c[:2] == ["podman", "run"] for c in job.commands)
    job.busy, job.code, job.during = "", 1, lambda: setattr(job, "busy", "77")  # The lab came during the run, and our container lost.
    with pytest.raises(HostYield, match="ended with 1 beside other work"):
        job.launch()
    shutil.rmtree(job.tmp / "scratch/site"), [shutil.rmtree(job.tmp / "scratch" / d) for d in ("home", "tmp", "out")]
    job.busy, job.during = "", None
    with pytest.raises(subprocess.CalledProcessError):  # The same exit without other work is a failure of the job.
        job.launch(n=2)


def test_what_counts_as_lab_work(tmp_path):
    memory = tmp_path / "meminfo"
    memory.write_text("MemTotal: 1 kB\nMemAvailable: 20971520 kB\n")
    found = lambda gpu="", pods="", rc=0: lambda command, **_k: subprocess.CompletedProcess(command, rc, gpu if command[0] == "nvidia-smi" else pods, "")
    assert K.lab_work(10, found(), memory) is None
    assert "GPU process: 5" in K.lab_work(10, found(gpu="5\n"), memory) and "container: abc" in K.lab_work(10, found(pods="abc\n"), memory)
    assert "a GPU process" in K.lab_work(10, found(rc=9), memory) and "only 20 GiB" in K.lab_work(21, found(), memory)  # No answer is not a free host.


def test_the_container_command_mounts_inputs_read_only(job, monkeypatch):
    monkeypatch.setattr(K, "lab_work", lambda *_: None)
    monkeypatch.setattr(K, "cgroup_dir", lambda: job.tmp)
    (job.tmp / "memory.peak").write_text(str(6 * GIB))
    (job.tmp / "memory.stat").write_text(f"anon 100\nfile {3 * GIB}\n")
    job.during = lambda: put(job.tmp / f"{'b' * 64}/1/result/unit.json", dict(sample(10, False), timings=dict(cells=3)))
    job.launch()
    run, = [c for c in job.commands if c[:2] == ["podman", "run"]]
    mounts = [run[i + 1] for i, x in enumerate(run) if x == "-v"]
    writable = {m.split(":")[1] for m in mounts if not m.endswith(":ro")}
    assert writable == {"/scratch", "/bank", str(job.native), str(job.tmp / f"{'b' * 64}/1/result")} and any(m.startswith(str(job.spec["capture"]["root"])) and m.endswith(":ro") for m in mounts)
    env = dict(run[i + 1].split("=", 1) for i, x in enumerate(run) if x == "-e")
    assert env["PYTHONPATH"] == "/scratch/site:/s:/n" and env["WSC_MODEL_DIR"] == "/m" and env["WSC_HOST"] == "trixie" and "--pull=never" in run and "--network=none" in run
    assert job.work == dict(sample(10, False), cgroup_peak_bytes=6 * GIB, combined_bytes=6 * GIB, cells=3, host_budget_bytes=10 * GIB, vram_budget_bytes=9 * GIB)
    assert D.read(job.native / "container.json")["removed"] is True
    with pytest.raises(ValueError, match="trixie may not run"):
        job.launch(dict(job.spec, unit=dict(kind="dense", experts=None)))
    with pytest.raises(ValueError, match="not the pinned wheel"):
        job.launch(dict(job.spec, host=dict(job.spec["host"], pins=dict(job.spec["host"]["pins"], wheel_sha256=A))))


def b2_job(job):
    host = dict(job.spec["host"], **D.KINDS["spark"], name="sparky", kind="spark", lab=False)
    ref = dict(path="/p/x", sha256=A)
    return dict(job.spec, op="b2", host=host, part=dict(layers=None, rows=[0, 2]), pool=ref, plan=ref, decision=ref, expected=ref, evidence=ref,
                b2=dict(draw="b2_fit.safetensors", draw_role="b2_fit"))


def b2_mounts(job, spec):
    run = K._container(spec, job.tmp / "result", job.tmp / "scratch", "b2", "image", "state")
    return {run[i + 1] for i, arg in enumerate(run) if arg == "-v"}


@pytest.mark.parametrize("engram", [False, True])
def test_b2_container_mounts_engram_only_when_configured(job, engram):
    spec = b2_job(job)
    if not engram:
        del spec["runtime"]["engram"]
    mounts = b2_mounts(job, spec)
    draw = Path(spec["runtime"]["draws"]) / "b2_fit.safetensors"
    assert {f"{draw}:{draw}:ro", "/p:/p:ro", "/p/x:/p/x:ro"} <= mounts
    assert f"{draw.parent}:{draw.parent}:ro" not in mounts
    root = job.tmp / "data/engram"
    file = root / "b2_fit_L01.safetensors"
    assert (f"{file}:{file}:ro" in mounts) is engram and f"{root}:{root}:ro" not in mounts


FIT = "b2_fit_128x2048.safetensors"
SEALED = "heldout_eval_64x2048.safetensors"
ENCODE = "encode_512x2048.safetensors"


@contextmanager
def sealed_draws(monkeypatch, draws, sibling=True):
    """Refuse both directory scans and reads of any non-fit draw, even as root."""
    def protect(fn):
        def checked(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                p = Path(os.fsdecode(path))
                if "heldout" in p.name.lower() or p.name == ENCODE or (fn in scans and p == draws):
                    pytest.fail(f"{fn.__name__} touched {p}")
            return fn(path, *args, **kwargs)
        return checked

    scans = (os.scandir, os.listdir)
    held = draws / SEALED
    if sibling:
        held.write_bytes(b"private")
        mode = held.stat().st_mode
        held.chmod(0)
    try:
        with monkeypatch.context() as patch:
            for mod, name in ((builtins, "open"), (io, "open"), (os, "stat"), (os, "lstat"), (os, "scandir"), (os, "listdir"), (D, "file_sha")):
                patch.setattr(mod, name, protect(getattr(mod, name)))
            yield
    finally:
        if sibling:
            held.chmod(mode)


@pytest.fixture
def fit(job, world):
    draws, model, numerics = Path(world.runtime["draws"]), job.tmp / "model", job.tmp / "numerics"
    (draws / "b2_fit.safetensors").rename(draws / FIT)
    pins = world.pins
    pins["draws"][FIT] = pins["draws"].pop("b2_fit.safetensors")
    pins["draws"].update({SEALED: dict(sha256=A), ENCODE: dict(sha256=A)})
    pins["source"].update(holes=[], retained_spans={})
    for name, key in (("staged.json", "staged_manifest"), ("config.json", "config"), ("model.safetensors.index.json", "index"), ("tokenizer.json", "tokenizer")):
        pins["source"][key + "_sha256"] = put(model / name, {})["sha256"]
    for name in D.NUMERICS:
        put(numerics / name, b"test")
    pins["numerics_sha256"] = D.tree_sha(numerics)
    spec = b2_job(job)
    spec["host"]["model"] = "staged"
    spec["runtime"].update(staged_model=str(model), numerics=str(numerics), engram=str(job.tmp / "engram/b2_fit"))
    spec.update(capture=dict(root=str(world.root), sha256=world.sha), generation_id=world.gen["generation_id"],
                pins=pins, b2=dict(world.tuning, draw=FIT, roster_sha256=A), state_dir="/nvme/test", layers=LAYERS)
    return SimpleNamespace(spec=spec, draws=draws, draw=draws / FIT, model=model, identity=D.dsv41_capture_identity(pins, pins["numerics_sha256"]))


def test_b2_mounts_only_pinned_fit_files(job, fit, monkeypatch):
    root = job.tmp / "engram"
    wanted = {fit.draw, root / "b2_fit_L01.safetensors", root / "b2_fit_L14.safetensors"}
    for prefix in ("b2_fit", "encode", "heldout_eval"):
        for layer in ("01", "14"):
            path = root / f"{prefix}_L{layer}.safetensors"
            fit.spec["pins"]["engram"][path.name] = put(path, b"rows")["sha256"]
    put(root / "b2_fit_L99.safetensors", b"unpinned")
    with sealed_draws(monkeypatch, fit.draws):
        mounts = b2_mounts(job, fit.spec)
        assert {m for m in mounts if m.startswith((str(fit.draws), str(root)))} == {f"{p}:{p}:ro" for p in wanted}
        for path in (root / "b2_fit_L01.safetensors", fit.draw):
            original = path.rename(path.with_suffix(".orig"))
            path.symlink_to(original)
            with pytest.raises(ValueError, match="regular file"):
                b2_mounts(job, fit.spec)
            original.replace(path)


def test_b2_unpinned_engram_never_mounts_an_existing_directory(job, fit):
    root = job.tmp / "engram"
    active = root / "b2_fit_L01.safetensors"
    with pytest.raises(ValueError, match="Engram directory missing"):
        b2_mounts(job, fit.spec)
    put(root / "encode_L01.safetensors", b"other")
    with pytest.raises(ValueError, match="B2 Engram"):
        b2_mounts(job, fit.spec)
    put(active, b"fit")
    assert {m for m in b2_mounts(job, fit.spec) if m.startswith(str(root))} == {f"{active}:{active}:ro"}
    put(root / "heldout_eval_L01.safetensors", b"private")
    with pytest.raises(ValueError, match="needs pins"):
        b2_mounts(job, fit.spec)


def test_b2_only_accepts_fit_names_and_roles():
    for name in ("b2_fit.safetensors", FIT):
        assert D.check_b2_draw(dict(draw=name, draw_role="b2_fit"), {name: dict(role="b2_fit")}) == name
    with pytest.raises(ValueError, match="B2 method"):
        D.check_b2_draw(dict(draw=FIT))
    for stem in ("b2", "held_out_64x2048", "held-out_1", "eval_a_b", "encode_512x2048_v2", "validation_1",
                 "B2_FIT", "b2_fitX", "b2_fit_heldout", "b2_fit_\x01", "b2_fit_a:b", r"b2_fit_a\b"):
        name = f"{stem}.safetensors"
        with pytest.raises(ValueError, match="B2 draw"):
            D.check_b2_draw(dict(draw=name, draw_role="b2_fit"), {name: dict(role="b2_fit")})
        with pytest.raises(ValueError, match="B2 Engram"):
            D.check_b2_engram(f"/e/{stem}")
    for bad in ("heldout", "x:y", r"a\b", "../x", "\n", "x/../y"):
        with pytest.raises(ValueError, match="B2 Engram"):
            D.check_b2_engram("/e/b2_fit", {f"b2_fit_L{bad}.safetensors": A})


@pytest.mark.parametrize("directory", ["draws", "engram"])
def test_b2_refuses_parent_mounts_and_aliases(job, fit, monkeypatch, directory):
    spec, runtime = fit.spec, fit.spec["runtime"]
    root = Path(runtime["draws"]) if directory == "draws" else Path(runtime["engram"]).parent
    pin = put(Path(runtime["engram"]).parent / "b2_fit_L01.safetensors", b"active")
    spec["pins"]["engram"]["b2_fit_L01.safetensors"] = pin["sha256"]
    alias = job.tmp / "alias"
    alias.symlink_to(root.parent, target_is_directory=True)
    nested_link = job.tmp / "nested_link"
    nested_link.symlink_to(root / SEALED)
    output, scratch = job.tmp / "result", job.tmp / "scratch"

    def mounts(s=spec, out=output, tmp=scratch):
        return K._container(s, out, tmp, "b2", "image", "state")

    assert mounts()
    linked = job.tmp / "public/link"
    linked.parent.mkdir()
    linked.symlink_to(root, target_is_directory=True)
    via_link = runtime | {directory: str(linked if directory == "draws" else linked / "b2_fit")}
    with pytest.raises(ValueError, match="B2 mount"):
        D.check_b2_inputs(dict(spec, runtime=dict(via_link, src=str(linked.parent))))
    with pytest.raises(ValueError, match="B2 mount"):
        mounts(out=f"{root.parent}:/extra")
    for path in (root, root.parent, alias, root / "..", root / SEALED, nested_link):
        for changed in [dict(spec, capture=dict(root=path)), *(dict(spec, runtime=dict(runtime, **{k: path}))
                        for k in ("src", "model", "staged_model", "numerics", "harness", "sizing", "source_tensors", "io_rs_root"))]:
            with pytest.raises(ValueError, match="B2 mount"):
                D.check_b2_inputs(changed)
            with pytest.raises(ValueError, match="B2 mount"):
                mounts(changed)
        for key in ("plan", "pool", "expected", "evidence", "decision"):
            with pytest.raises(ValueError, match="B2 mount"):
                mounts(dict(spec, **{key: dict(path=path / "POOL_MANIFEST.json" if key == "pool" else path)}))
        with pytest.raises(ValueError, match="B2 mount"):
            mounts(out=path)
        with pytest.raises(ValueError, match="B2 mount"):
            mounts(tmp=path)
        with monkeypatch.context() as patch:
            patch.setenv("OUT", str(path))
            with pytest.raises(ValueError, match="B2 mount"):
                mounts()
        with monkeypatch.context() as patch:
            patch.setattr(D, "STATE", path)
            with pytest.raises(ValueError, match="B2 mount"):
                mounts()
        with monkeypatch.context() as patch:
            patch.setattr(K, "__file__", str(path / "package/module.py"))
            with pytest.raises(ValueError, match="B2 mount"):
                mounts()


def test_b2_rejects_invalid_draw_and_engram_inputs(world):
    for bad in (None, {}, [], *(dict(draw=x) for x in (None, "", 5, ".", "..", "b2", "sub/b2_fit.safetensors", r"sub\b2_fit.safetensors", "EVAL.safetensors", "eval_1.safetensors", "EnCode.safetensors", "xHELDOUT.safetensors"))):
        with pytest.raises(ValueError, match="B2"):
            D.check_b2_draw(bad)
    for pins in ({}, {FIT: None}, {FIT: dict(role=None)}):
        with pytest.raises(ValueError, match="fit pin"):
            D.check_b2_draw(dict(draw=FIT, draw_role="b2_fit"), pins)
    for prefix in (None, "", "/e/HELDOUT_eval", "/e/encode", "/e/eval"):
        with pytest.raises(ValueError, match="B2 Engram"):
            D.recipe(world.recipe(dict(world.tuning, decision=decision(world)), runtime=dict(world.runtime, engram=prefix)), "dsv41_b2")
    with pytest.raises(ValueError, match="B2 Engram"):
        D.check_b2_engram("/e/b2_fit", {"encode_L01.safetensors": A})


@pytest.mark.parametrize("name,role", [(SEALED, None), ("heldout_eval.safetensors", None), (ENCODE, None), ("../" + SEALED, None), (FIT, "heldout"), (FIT, "encode")])
def test_b2_refuses_foreign_draw_before_io(world, job, monkeypatch, name, role):
    tuning = dict(world.tuning, decision=decision(world))
    _, docs, graph, *_ = controller._family(Path(world.recipe(tuning)), "dsv41_b2")
    tuning["draw"] = name
    pins = {name: dict(sha256=A, rows=4) | (dict(role=role) if role else {})}
    docs["b2"], docs["pins"]["draws"] = tuning, pins
    spec = dict(b2_job(job), b2=tuning, pins=docs["pins"])
    draws = Path(world.runtime["draws"])
    recipe = world.recipe(tuning, pins=docs["pins"])
    with sealed_draws(monkeypatch, draws):
        for check in (lambda: D.recipe(recipe, "dsv41_b2"), lambda: D.b2_facts(spec, None, None, A, A),
                      lambda: graph(docs, world.tmp / "out", "dsv41_b2"), lambda: D.b2_decision(spec, None),
                      lambda: b2_mounts(job, spec), lambda: K.SweepGate(spec).verify_staged(dict(draws=pins), None, draws),
                      lambda: K.b2(spec, None, None)):
            with pytest.raises(ValueError, match="B2 draw"):
                check()


def test_b2_staged_checks_only_the_active_draw(fit, monkeypatch):
    def verify(spec):
        K.SweepGate(spec).verify_staged(fit.identity, fit.model, fit.draws)

    with sealed_draws(monkeypatch, fit.draws):
        verify(fit.spec)
        with pytest.raises(ValueError, match="B2"):
            verify({})
        for role in ("encode", "heldout"):
            identity = dict(fit.identity, draws={FIT: dict(fit.identity["draws"][FIT], role=role)})
            with pytest.raises(ValueError, match="fit pin"):
                K.SweepGate(fit.spec).verify_staged(identity, fit.model, fit.draws)
        data = fit.draw.read_bytes()
        fit.draw.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with pytest.raises(ValueError, match="draw .* changed"):
            verify(fit.spec)
        fit.draw.unlink()
        fit.draw.symlink_to(SEALED)
        with pytest.raises(ValueError, match="symlink"):
            verify(fit.spec)
        with pytest.raises(ValueError, match="symlink"):
            D.b2_facts(fit.spec, None, None, A, A)


@pytest.mark.parametrize("sibling", [False, True])
def test_b2_sweep_uses_the_pinned_fit_identity(world, fit, monkeypatch, sibling):
    spec, out = fit.spec, world.tmp / "part"
    out.mkdir()
    sha = hashlib.sha256(fit.draw.read_bytes()).hexdigest()
    provenance = dict(source="pinned_capture_markers", capture_manifest_sha256=world.sha, generation_id="b" * 32,
                      encode_verified_distinct_draws=3,
                      note="B2 is isolated from sealed draws; draw disjointness is proven by the pinned capture markers verified during encode")
    expected = dict(role="b2_fit", sha256=sha, rows=[0, 2], disjoint=None, disjoint_provenance=provenance)
    identity_sha = D.digest(fit.identity)
    put(world.root / "GENERATION.json", dict(world.gen, identity=fit.identity, identity_sha256=identity_sha))
    pool = SimpleNamespace(sha256=A, bound=dict.fromkeys(D.EVIDENCE["bound"], A), guard=GUARD)
    facts = D.b2_facts(spec, None, pool, identity_sha, A)
    spec["decision"] = put(world.tmp / "release.json", dict(schema="prismaquant.pqx_release_decision.v1", plans=dict(tp1=A), evidence=facts))

    def main(argv):
        path = Path(argv[argv.index("--draw") + 1])
        assert path == fit.draw
        assert common.draw_identity(path, (0, 2)) == sweep.draw_identity(path, (0, 2)) == expected
        put(out / "sweep_x.json", dict(identity=dict(draw=sweep.draw_identity(path, (0, 2))), peaks=dict(cuda_reserved=0, rss=1), handoff=dict(sha256=A), loop_s=1, tokens=8))

    common, sweep = SimpleNamespace(draw_identity=object()), SimpleNamespace(draw_identity=object(), main=main, Sweep=object)
    original = common.draw_identity, sweep.draw_identity
    monkeypatch.setattr(K, "_attach", lambda spec: (common, sweep))
    monkeypatch.setattr(K, "gpu_memory", lambda *args: sample(10))
    monkeypatch.setattr(K.RenderB2, "made", {})
    monkeypatch.setattr(D, "open_pool", lambda spec: (None, pool))
    with sealed_draws(monkeypatch, fit.draws, sibling):
        K.b2(spec, out, SimpleNamespace(span=nullcontext), device="cpu")
        assert (common.draw_identity, sweep.draw_identity) == original
        assert D.read(out / "sweep_x.json")["identity"]["draw"] == expected
        assert D.read(out / "part.json")["draw_disjoint_provenance"] == provenance
        sweep.main = lambda argv: common.draw_identity(fit.draws / SEALED, (0, 2))
        with pytest.raises(ValueError, match="unexpected B2 draw"):
            K.b2(spec, out, SimpleNamespace(span=nullcontext), device="cpu")
        assert (common.draw_identity, sweep.draw_identity) == original
        identity = K._b2_draw_identity(spec)
        with pytest.raises(ValueError, match="unexpected B2 draw"):
            identity(world.tmp / FIT, (0, 2))
        raw = fit.draw.read_bytes()
        fit.draw.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        with pytest.raises(ValueError, match="draw .* changed"):
            identity(fit.draw, (0, 2))
        fit.draw.unlink()
        fit.draw.symlink_to(SEALED)
        with pytest.raises(ValueError, match="unexpected B2 draw"):
            identity(fit.draw, (0, 2))


def test_forward_owner_binds_state_handoff_and_runtime(world):
    here = world.tmp / A / "1/result"
    host = dict(name="sparky", pins=world.pins["hosts"]["spark"])
    env = dict(WSC_HOST="sparky", WSC_WHEEL_SHA=host["pins"]["wheel_sha256"], WSC_IMAGE_ID=host["pins"]["image_id"])
    spec = dict(op="b2", host=host, pins=world.pins, part=dict(name="forward", layers=None, rows=[0, 2]), layers=3,
                capture=dict(sha256=world.sha), b2=world.tuning, evidence_doc=D.read(decision(world)["path"])["evidence"], generation_id="gen",
                budget=D.booking(True, **bounds(75, 17)), state=None, forward=None, expected=put(world.tmp / "expected", {}))
    fake_b2(spec, here, env)
    assert D.accept_dsv41("dsv41_b2", spec, here)["part"]["sha256"] == D.file_sha(here / "part.json")
    doc = D.read(here / "part.json")
    assert doc["state"]["dir"] == f"/nvme/b2-{A}-1"
    put(here / "part.json", dict(doc, draw_disjoint_provenance={}))
    with pytest.raises(ValueError, match="provenance"):
        D.check_part(spec, here)
    sweep = D.read(here / doc["sweep"])
    for bad in (dict(disjoint=True), dict(disjoint_provenance={})):
        changed = deepcopy(sweep)
        changed["identity"]["draw"].update(bad)
        ref = put(here / doc["sweep"], changed)
        put(here / "part.json", dict(doc, files=doc["files"] | {doc["sweep"]: ref["sha256"]}))
        with pytest.raises(ValueError, match="provenance"):
            D.check_part(spec, here)
    put(here / doc["sweep"], sweep)
    for field in ("WSC_IMAGE_ID", "WSC_WHEEL_SHA"):
        put(here / "part.json", dict(doc, env=env | {field: "other"}))
        with pytest.raises(ValueError, match="image or wheel"):
            D.check_part(spec, here)
    for change in (dict(dir=f"/nvme/b2-{A}-2"), dict(sha256=A)):
        put(here / "part.json", dict(doc, state=doc["state"] | change))
        with pytest.raises(ValueError, match="state or handoff"):
            D.check_part(spec, here)
    put(here / "part.json", doc)
    for change in (dict(probe_distribution="gaussian"), dict(temperature=True), dict(temperature=2)):
        with pytest.raises(ValueError, match="B2 method"):
            D.check_part(dict(spec, b2=spec["b2"] | change), here)
    reverse = world.tmp / ("b" * 64) / "1/result"
    below = dict(spec, forward=str(here), state=doc["state"], part=dict(name="cut", layers=[2, 3], rows=[0, 2]))
    menu = {f"layers.2.ffn.experts.{e}.{w}": ["f"] for e in range(2) for w in ("w1", "w2", "w3")}
    below["expected"] = put(world.tmp / "cut", {"-1": dict(menu={}, renders={}), "2": dict(menu=menu, renders={})})
    fake_b2(below, reverse, env)
    cut = D.check_part(below, reverse)
    assert cut["state"]["dir"] == doc["state"]["dir"]
    put(reverse / "part.json", dict(cut, state=dict(cut["state"], dir=D.state_dir(reverse))))
    with pytest.raises(ValueError, match="state or handoff"):
        D.check_part(below, reverse)
    put(reverse / "part.json", cut)
    with pytest.raises(ValueError, match="input state"):
        D.check_part(dict(below, state=dict(doc["state"], sha256=A)), reverse)
    sweep = D.read(here / doc["sweep"])
    del sweep["handoff"]
    for bad in (sweep, dict(sweep, handoff=None), dict(sweep, handoff=dict(sha256=A))):
        doc["files"][doc["sweep"]] = put(here / doc["sweep"], bad)["sha256"]
        put(here / "part.json", doc)
        with pytest.raises(ValueError, match="handoff"):
            D.check_part(spec, here)


def test_the_state_of_a_failed_forward_job_is_removed(job):
    spec = b2_job(job)
    old, other = job.state / f"b2-{'b' * 64}-1", job.state / f"b2-{A}-1"
    old.mkdir(parents=True), other.mkdir()
    seen, job.code = [], 137
    job.during = lambda: seen.extend(sorted(p.name for p in job.state.iterdir()))
    with pytest.raises(subprocess.CalledProcessError):
        job.launch(spec, 2)
    run, = [c for c in job.commands if c[:2] == ["podman", "run"]]
    draw = Path(spec["runtime"]["draws"]) / "b2_fit.safetensors"
    assert f"{draw}:{draw}:ro" in run and f"{draw.parent}:{draw.parent}:ro" not in run
    assert seen == [f"b2-{A}-1", f"b2-{'b' * 64}-2"]  # The rest of attempt 1 left first. Another shard keeps its state.
    assert [p.name for p in job.state.iterdir()] == [f"b2-{A}-1"]
    (job.state / f"b2-{A}-2").mkdir()
    out = job.tmp / "drop"
    out.mkdir()
    D.drop_state(dict(forward=str(job.tmp / A / "2/result"), shard="s"), out)
    assert not list(job.state.iterdir()) and D.read(out / "dropped.json")["shard"] == "s"
    with pytest.raises(ValueError, match="not the state of a B2 shard"):
        D.drop_state(dict(forward="/nvme/../../home", shard="s"), out)


# ---- one whole campaign on the one controller -------------------------------------------------------------------------------


@pytest.fixture
def broker(tmp_path, monkeypatch):
    return make_broker(tmp_path, monkeypatch)


@pytest.mark.parametrize("peak", [None, True, 1.0, 200 * GIB])
def test_campaign_refuses_missing_or_excessive_final_peak(world, broker, peak):
    broker.peak = peak
    result = campaign(world, broker, "dsv41_encode")
    assert result["exit_code"] == 2 and result["first_unmet"] == "dsv41_capture"
    attempt = result["attempts"]["dsv41_capture"]
    assert "final cgroup peak" in attempt["detail"] and not attempt.get("pin")
    assert all(not job["gpu"] for job in broker.jobs.values())


@pytest.mark.parametrize("peak", [None, 200 * GIB])
def test_controller_refuses_gpu_success_without_a_valid_final_peak(world, broker, peak):
    broker.gpu_peak = peak
    result = campaign(world, broker, "dsv41_encode")
    assert result["exit_code"] == 2 and result["first_unmet"].startswith("dsv41_encode[")
    failed = result["attempts"][result["first_unmet"]]
    assert "final cgroup peak" in failed["detail"] and not failed.get("pin")
    assert "dsv41_depth_gate" not in result["attempts"]


def test_final_peak_keeps_the_worker_peak_and_full_uma_envelope():
    budget = D.booking(True, **bounds(90, 18))
    D.check_final_memory(sample(108), budget, 90 * GIB)
    with pytest.raises(ValueError, match="final cgroup peak"):
        D.check_final_memory(sample(108), budget, 90 * GIB + 1)
    with pytest.raises(ValueError, match="host memory evidence"):
        D.check_final_memory(dict(sample(108), cgroup_peak_bytes=91 * GIB), budget, GIB)


@pytest.fixture
def sealed_tensors(world, monkeypatch):
    """Replace the synthetic file IDs with the encoder digests of the small, zero-filled test tensors."""
    def write(output, *args, **kwargs):
        unit_files(output, *args, **kwargs)
        for path in output.glob("part*.safetensors"):
            raw = path.read_bytes()
            start = 8 + int.from_bytes(raw[:8], "little")
            h = hashlib.sha256()
            for k, row in sorted(json.loads(raw[8:start]).items()):
                kind = {"I16": "int16", "I32": "int32", "F16": "float16", "BF16": "bfloat16"}[row["dtype"]]
                a, b = row["data_offsets"]
                h.update(f"{k}|torch.{kind}|{tuple(row['shape'])}|".encode() + raw[start+a:start+b])
            marker = D.read(path.with_suffix(".json"))
            marker["files"][path.name]["tensors_sha256"] = h.hexdigest()
            put(path.with_suffix(".json"), marker)

    monkeypatch.setattr(fixtures, "unit_files", write)
    # The approved Fisher arm must name the same L2 dense tensors as the encoder.
    output = world.tmp / "paired"
    write(output, dict(kind="dense", layer=2), D.make_plan(world.pins["capture"], world.encode), {}, dict(unit="L02-dense"))
    path = Path(world.encode["paired_l2"]["path"])
    doc = D.read(path)
    for pair in doc["pairs"]:
        file = "part1" if pair["leaf"] == SHARED else "part0"
        pair["fisher"]["tensors_sha256"] = D.read(output / f"{file}.json")["files"][f"{file}.safetensors"]["tensors_sha256"]
    world.encode["paired_l2"] = put(path, doc)


def test_the_whole_campaign_runs_on_the_one_controller_with_telemetry(world, broker, sealed_tensors):
    end = campaign(world, broker, "dsv41_encode")
    assert end["exit_code"] == 0, (end["reason"], end["first_unmet"], [a["detail"] for a in end["attempts"].values() if a["detail"]])
    events, bad = tel.read_events(world.tmp / "out" / tel.EVENTS_FILE)
    summary = D.read(world.tmp / "out" / tel.SUMMARY_FILE)
    at = lambda name, event: [e["utc"] for e in events if e.get("node") == name and e["event"] == event]
    assert bad == 0

    # The gate: only the pilots and their parity ran before it passed.
    gate, = at("dsv41_depth_gate", "completed")
    before = {e["node"] for e in events if e["event"] == "dispatched" and e["utc"] < gate}
    pilots = {"dsv41_encode[head]", *(f"dsv41_encode[L{l:02d}-{k}]" for l in (0, 2) for k in ("dense", "e000-016"))}
    extra = {n for n in before if n.startswith("dsv41_encode[pilot-")}
    assert len(extra) == 3
    assert before == {*extra, "dsv41_capture", "dsv41_depth_gate", *pilots, *(f"dsv41_parity[{l}-{f}]" for l in ("L00", "L02", "head") for f in D.FAMILIES)}

    # Each GPU host took work by itself, and trixie only routed units.
    ran = {}
    for e in events:
        if e["event"] == "completed" and e["node"].startswith("dsv41_encode["):
            ran.setdefault(e["host"], set()).add(e["node"])
    assert set(ran) == {*SPARKS, "celestia", "trixie"} and all("-e" in n for n in ran["trixie"]) and sum(map(len, ran.values())) == 10 + len(extra)
    for job in broker.jobs.values():
        if job["gpu"]:
            shares = 4 if job["host"] in SPARKS else 1
            assert any(f";gpu={shares}]" in arg for arg in job["args"])

    # trixie yielded one time. That used no retry (max_retries is 0), and the host then had 120 s without a job.
    (gone,), more = [e for e in events if e["event"] == "host_lab_yield"], [e for e in events if e["event"] == "dispatched" and "trixie" in e["hosts"]]
    assert gone["host"] == "trixie" and gone["failure"] == "HOST_YIELD" and gone["retry_after_s"] == HOST_YIELD_PAUSE_S == 120
    assert min(e["utc"] for e in more if e["utc"] > gone["utc"]) >= gone["utc"] + 120 and summary["host_lab_yields"] == 1 and summary["failed"] == 0
    retried = [a for a in end["attempts"].values() if a["attempt"] == 2]
    assert len(retried) == 1 and retried[0]["state"] == "SUCCEEDED"

    # Each unit has its phases, its power and its work per joule.
    for name in ran["trixie"]:
        hw, = [e for e in events if e.get("node") == name and e["event"] == "hardware" and e.get("cells")]
        assert {k: hw[k] for k in D.MEMORY_FIELDS} == sample(10, False)
        assert {"setup_s", "io_read_s", "compute_s", "write_s", "mean_power_w", "cells_per_joule", "peak_vram_bytes", "io_wait_s"} <= hw.keys() and hw["mean_power_w"] == 330 and hw["power_envelope_w"] == 370
    assert summary["hosts"].keys() == {*SPARKS, "celestia", "trixie"} and summary["hosts"]["trixie"]["idle_by_cause"]["host_lab_yield"] >= 0
    assert summary["stages"]["dsv41_encode"]["completed"] == 11 + len(extra) and {a["metric"] for a in summary["alerts"]} >= {"power_envelope_fraction"}
    assert summary["storage_tiers"]["shared_fs/read"]["gb_per_s"] == pytest.approx((6 << 30) / 20 / 1e9)

    # The pool has the form of its reader, and it holds links to the accepted bytes.
    ref = D.read(end["attempts"]["dsv41_encode"]["pin"]["path"])["outputs"]["pool"]
    m = D.read(ref["path"])
    pool = Path(ref["path"]).parent
    assert m["schema"] == "dsv41.pool_manifest.v1" and set(m["bound"]) == D.EVIDENCE["bound"] and m["bound"]["pool"] == str(pool) and len(m["units"]) == 10
    assert (pool / "L01-dense/part0.safetensors").stat().st_nlink == 2 and not any(p.is_symlink() for p in pool.rglob("*"))

    # B2 on the same controller, records and event file. The decision comes from a person, after the encode.
    plan = D.read(D.read(end["attempts"]["dsv41_capture"]["pin"]["path"])["outputs"]["plan"]["path"])
    held = D.Pool(pool, ref["sha256"], plan, GUARD, D.checkpoint(world.pins["source"]))
    tuning = dict(world.tuning, roster_sha256=D.dsv41_roster_sha256([held.layer(l)[0] for l in range(-1, LAYERS)], world.pins["source"]))
    facts = D.b2_facts(dict(b2=tuning, pins=world.pins, runtime=world.runtime), plan, held, world.gen["identity_sha256"], tuning["roster_sha256"])
    record = lambda e: put(world.tmp / "decision.json", dict(schema="prismaquant.pqx_release_decision.v1", plans=dict(tp1=A), evidence=e))
    jobs = len(broker.jobs)
    wrong = campaign(world, broker, "dsv41_b2", dict(tuning, decision=record(dict(facts, identity_sha256=A))))
    assert wrong["exit_code"] == 2 and wrong["first_unmet"] == "dsv41_b2_decision"
    assert not any(j["gpu"] for n, j in broker.jobs.items() if n >= 100 + jobs)  # No forward work before the decision holds.

    good = dict(tuning, decision=record(facts))
    pilot = campaign(world, broker, "dsv41_b2_pilot", good)
    assert pilot["exit_code"] == 0 and {n for n in pilot["attempts"] if n.startswith("dsv41_b2[")} == {
        "dsv41_b2[000_002-forward]", "dsv41_b2[preload-L02_03]", "dsv41_b2[000_002-L02_03]"}
    end = campaign(world, broker, "dsv41_b2", good)
    assert end["exit_code"] == 0, (end["reason"], end["first_unmet"], [a["detail"] for a in end["attempts"].values() if a["detail"]])
    events, bad = tel.read_events(world.tmp / "out" / tel.EVENTS_FILE)
    done = {e["node"]: e["host"] for e in events if e["event"] == "completed"}
    assert bad == 0 and done["dsv41_b2[preload-L02_03]"] == done["dsv41_b2[preload-L00_02]"] == "dl380g10"
    assert at("dsv41_b2[preload-L02_03]", "dispatched") == at("dsv41_b2[000_002-forward]", "dispatched")
    for shard in ("000_002", "002_004"):
        homes = {done[f"dsv41_b2[{shard}-{p}]"] for p in ("forward", "L02_03", "L00_02", "drop")}
        assert len(homes) == 1 and homes <= set(SPARKS)  # The state of a shard is on the NVMe of one host.
    receipts = D.read(end["attempts"]["dsv41_b2"]["pin"]["path"])["outputs"]
    doc = D.read(receipts["receipt/002_004"]["path"])
    assert set(doc) == {"schema", "evidence", "rows", "active_targets", "renders", "contributing", "b2"} and doc["schema"] == "prismaquant.pqx_b2_pool.v2" and doc["evidence"] == facts
    assert (doc["rows"], doc["active_targets"]) == ([2, 4], 4) and len(doc["b2"]) == len(doc["contributing"]) == 3 * (6 + 3 + 96) + 1
    assert all(type(facts["b2"][k]) is int for k in ("seed", "probes", "seq_len"))


def released(world, broker, **changes):
    end = campaign(world, broker, "dsv41_encode")
    assert end["exit_code"] == 0
    outputs = lambda name: D.read(end["attempts"][name]["pin"]["path"])["outputs"]
    ref = outputs("dsv41_encode")["pool"]
    plan = D.read(outputs("dsv41_capture")["plan"]["path"])
    pool = D.Pool(Path(ref["path"]).parent, ref["sha256"], plan, GUARD, D.checkpoint(world.pins["source"]))
    roster = D.dsv41_roster_sha256([pool.layer(l)[0] for l in range(-1, LAYERS)], world.pins["source"])
    tuning = dict(world.tuning, roster_sha256=roster, **changes)
    facts = D.b2_facts(dict(b2=tuning, pins=world.pins, runtime=world.runtime), plan, pool, world.gen["identity_sha256"], roster)
    return dict(tuning, decision=put(world.tmp / "release.json", dict(schema="prismaquant.pqx_release_decision.v1", plans=dict(tp1=A), evidence=facts)))


@pytest.fixture
def bridge(world, sealed_tensors):
    del world.encode["paired_l2"]
    return seal_earlier_pool(world)


def test_preload_checks_the_sealed_cut_and_head_once(world, bridge, monkeypatch):
    _, docs, builder, *_ = controller._family(bridge, "dsv41_b2")
    graph = builder(docs, world.tmp / "out", "dsv41_b2")
    spec = graph.prepare("dsv41_b2[preload-L02_03]", {})
    root, output = world.tmp / "pool", world.tmp / "result"
    files = [p for p in root.glob("*/*.safetensors") if p.parent.name.startswith(("L02-", "head"))]
    size = sum(len(raw) - 8 - int.from_bytes(raw[:8], "little") for raw in (p.read_bytes() for p in files))
    seen = []
    read = D.dsv41_header

    def observe(path, sha):
        seen.append(path)
        return read(path, sha)

    monkeypatch.setattr(D, "dsv41_header", observe)
    D.CPU[spec["op"]](spec, output)
    ref = D.accept_dsv41("dsv41_b2", spec, output)["preload"]
    assert seen == sorted(files, key=lambda p: (p.parent.name != "head", str(p)))
    receipt = D.read(ref["path"])
    # One head, three dense files and two files for each of the two routed units.
    assert receipt == dict(schema="dsv41.b2_preload.v1", layers=[2, 3], files_count=8, bytes_warmed=size,
                           pool_manifest_sha256=pin(root / "POOL_MANIFEST.json")["sha256"], digests_verified=True)
    for change in (dict(bytes_warmed=size+1), dict(layers=[0, 2]), dict(files_count=6), dict(digests_verified=1), dict(tier="other")):
        put(output / "preload.json", receipt | change)
        with pytest.raises(ValueError, match="invalid preload receipt"):
            D.accept_dsv41("dsv41_b2", spec, output)


def test_preload_tier_cannot_change_the_receipt_or_the_reverse_key(world, bridge):
    _, docs, builder, *_ = controller._family(bridge, "dsv41_b2")
    graph = builder(docs, world.tmp / "out", "dsv41_b2")
    load, forward = "dsv41_b2[preload-L02_03]", "dsv41_b2[000_002-forward]"
    owner = world.tmp / A / "1" / "result"
    ref = put(world.tmp / "evidence.json", {})
    parents = dict(dsv41_b2_decision=dict(expected=ref, evidence=ref))
    parents[forward] = dict(part=put(owner / "part.json", dict(state=dict(dir=D.state_dir(owner), sha256=A))))
    outputs = []
    for h, tier in (("dl380g10", "local_nvme"), ("sparky", "rdma_ram_arc")):
        out = world.tmp / h
        spec = dict(graph.prepare(load, {}), tier=tier)
        D.preload_cut(spec, out)
        receipt = D.accept_dsv41("dsv41_b2", spec, out)
        bound = keys(graph, parents | {load: receipt})
        outputs.append((receipt["preload"]["sha256"], bound["dsv41_b2[000_002-L02_03]"]))
    assert outputs[0] == outputs[1]


def test_preload_prefers_storage_even_with_a_faster_spark_tier(world, broker, bridge, monkeypatch):
    capacity = adapter.fleet_capacity
    tier = (StorageTier("rdma_ram_arc", 100, 180, True),)

    def inventory(fleet):
        return {h: replace(c, storage_tiers=tier) if h in SPARKS else c for h, c in capacity(fleet).items()}

    def read(spec, output):
        D.preload_cut(spec, output)
        if broker.host in SPARKS:
            (world.tmp / "memory.peak").write_text(str(3 * GIB))

    monkeypatch.setattr(adapter, "fleet_capacity", inventory)
    monkeypatch.setitem(D.CPU, "preload", read)
    result = campaign(world, broker, "dsv41_b2", recipe=bridge, out="out_b2")
    events, bad = tel.read_events(world.tmp / "out_b2" / tel.EVENTS_FILE)
    assert not bad and result["exit_code"] == 0 and result["reason"] == "VERIFIED"
    assert [e["hosts"] for e in events if e["event"] == "dispatched" and "preload" in e["node"]] == [["dl380g10"]] * 2


def test_preload_advises_and_hashes_a_large_tensor_in_bounded_reads(tmp_path, monkeypatch):
    path = tmp_path / "large.safetensors"
    size = tensor_file(path, {"sv": ("BF16", [16777217], (32 << 20) + 2)})
    start = path.stat().st_size - size
    digest = hashlib.sha256(b"sv|torch.bfloat16|(16777217,)|" + bytes(size)).hexdigest()
    calls, pread = [], os.pread
    def read(fd, length, offset):
        calls.append((offset, length))
        return pread(fd, length, offset)
    monkeypatch.setattr(os, "pread", read)
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, at, size, advice: calls.append((at, size, advice)))
    D.dsv41_header(path, digest)
    assert calls[:8] == [(start + (i << 22), 4 << 20) for i in range(8)]
    assert calls[8:] == [(start, 32 << 20, os.POSIX_FADV_DONTNEED), (start + (32 << 20), 2),
                         (0, start + size, os.POSIX_FADV_DONTNEED)]


@pytest.mark.parametrize("damage", ["bit", "truncate"])
def test_corrupt_preload_cannot_admit_reverse(world, broker, bridge, monkeypatch, damage):
    def corrupt_after_decision(spec, output):
        D.b2_decision(spec, output)
        path = world.tmp / "pool/head/part0.safetensors"
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + (bytes([raw[-1] ^ 1]) if damage == "bit" else b""))

    monkeypatch.setitem(D.CPU, "decision", corrupt_after_decision)
    result = campaign(world, broker, "dsv41_b2", recipe=bridge, out="out_b2")
    assert result["exit_code"] == 2 and result["first_unmet"] == "dsv41_b2[preload-L02_03]"
    assert "dsv41_b2[000_002-L02_03]" not in result["attempts"]
    assert not list((world.tmp / "out_b2").rglob("preload.json"))


def test_lower_preload_overlaps_the_next_shards_top_cut_after_the_pilot(world, broker, bridge, monkeypatch):
    def long_read(spec, output):
        D.preload_cut(spec, output)
        if spec["layers"] == [0, 2]:
            broker.at += 200

    monkeypatch.setitem(D.CPU, "preload", long_read)
    run = campaign(world, broker, "dsv41_b2", recipe=bridge, out="out_b2")
    assert run["exit_code"] == 0
    def job(name):
        return broker.jobs[int(run["attempts"][name]["id"].split("/")[-1])]

    lower = job("dsv41_b2[preload-L00_02]")
    top = job("dsv41_b2[002_004-L02_03]")
    assert job("dsv41_b2_pilot")["end"] <= lower["start"] < top["start"] < lower["end"]
    assert job("dsv41_b2[000_002-L00_02]")["start"] >= lower["end"]


@pytest.mark.parametrize("encode", [False, True])
def test_pinned_pool_starts_at_decision_and_reuses_the_pilot(world, broker, bridge, encode):
    recipe = D.read(bridge)
    if not encode:
        del recipe["encode"]
        put(bridge, recipe)
    refs = D.read(recipe["pool"]["path"])
    old = D.read(refs["pool"]["path"])["bound"]
    worker = D.tree_sha(Path(K.__file__).parent, ("pqx_dsv41_workers.py", "pqx_dsv41_contract.py"))
    assert old["manifest_sha256"] != D.digest([worker, NUMERICS, world.pins["harness"]])
    before = snapshot(world.tmp / "pool")
    pilot = None
    for target, count in (("dsv41_b2_pilot", 5), ("dsv41_b2", 13)):
        _, docs, build_graph, *_ = controller._family(bridge, target)
        graph = build_graph(docs, world.tmp / "out_b2", target)
        assert len(graph.nodes) == count and all(n.startswith("dsv41_b2") for n in graph.nodes)
        assert graph.parents["dsv41_b2_decision"] == ()
        assert graph.parents["dsv41_b2[000_002-forward]"] == ("dsv41_b2_decision",)
        spec = graph.prepare("dsv41_b2_decision", {})
        assert all(spec[k] == refs[k] for k in ("pool", "plan"))
        result = campaign(world, broker, target, recipe=bridge, out="out_b2")
        assert result["exit_code"] == 0, result["attempts"]
        outputs = lambda name: D.read(result["attempts"][name]["pin"]["path"])["outputs"]
        if pilot is None:
            pilot = outputs("dsv41_b2_pilot")
        else:
            assert outputs("dsv41_b2_pilot") == pilot
        evidence = D.read(outputs("dsv41_b2_decision")["evidence"]["path"])
        assert evidence["bound"] == old and evidence["b2"]["writer_sha256"] == D.writer_sha256()
    assert snapshot(world.tmp / "pool") == before
    manifest = D.read(outputs("dsv41_b2")["manifest"]["path"])
    assert manifest["draw_disjoint_provenance"] == D.b2_draw_disjoint_provenance(world.sha, "b" * 32)
    assert D.read(outputs("dsv41_b2")["receipt/000_002"]["path"])["evidence"] == evidence


@pytest.mark.parametrize("section,key", [("bound", "manifest_sha256"), ("b2", "writer_sha256")])
def test_pinned_pool_refuses_wrong_code_before_forward(world, broker, bridge, section, key, capsys):
    decision_path, tuning = world.tmp / "decision.json", D.read(world.tmp / "b2.json")
    decision_doc = D.read(decision_path)
    decision_doc["evidence"][section][key] = A
    tuning["decision"] = put(decision_path, decision_doc)
    put(bridge, dict(D.read(bridge), b2=put(world.tmp / "b2.json", tuning)))
    end = campaign(world, broker, "dsv41_b2", recipe=bridge, out="out_b2")
    assert end["exit_code"] == 2 and end["first_unmet"] == "dsv41_b2_decision"
    assert f"differs in ['{section}.{key}']" in capsys.readouterr().err
    assert not any(j["gpu"] for j in broker.jobs.values())


def test_pool_section_requires_b2_and_rejects_unknown_fields(world, bridge):
    target = "dsv41_b2"
    _, docs, builder, *_ = controller._family(bridge, target)
    for until in ("dsv41_capture", "dsv41_depth_gate", "dsv41_encode"):
        with pytest.raises(ValueError, match="B2 target"):
            D.recipe(bridge, until)
        with pytest.raises(ValueError, match="B2 target"):
            builder(docs, world.tmp, until)
    recipe = D.read(bridge)
    for key in ("pool", "b2"):
        missing = {key, "encode"}
        put(bridge, {k: v for k, v in recipe.items() if k not in missing})
        with pytest.raises(ValueError):
            D.recipe(bridge, target)
        with pytest.raises(ValueError):
            builder({k: v for k, v in docs.items() if k not in missing}, world.tmp, target)
    refs = docs["pool"]
    for bad in (dict(refs, extra=1), dict(refs, schema="v2"), dict(plan=refs["plan"]), dict(refs, pool=dict(refs["pool"], sha256=None)),
                dict(refs, plan=dict(refs["plan"], sha256="A" * 64)), dict(refs, plan=dict(refs["plan"], size=1)), dict(refs, pool=refs["plan"])):
        put(bridge, dict(recipe, pool=put(world.tmp / "pool.json", bad)))
        with pytest.raises(ValueError):
            D.recipe(bridge, target)
        with pytest.raises(ValueError):
            builder(dict(docs, pool=bad), world.tmp, target)
    other = dict(world.encode, experts=16)
    put(bridge, dict(recipe, pool=put(world.tmp / "pool.json", refs), encode=put(world.tmp / "encode.json", other)))
    with pytest.raises(ValueError, match="differs from encode"):
        D.recipe(bridge, target)
    with pytest.raises(ValueError, match="differs from encode"):
        builder(dict(docs, encode=other), world.tmp, target)


def test_pinned_pool_rechecks_paths_before_each_read(world, bridge):
    target, root = "dsv41_b2", world.tmp
    refs = dict(plan=dict(pin(root / "encoded/plan.json"), path="encoded/plan.json"),
                pool=dict(pin(root / "pool/POOL_MANIFEST.json"), path="pool/POOL_MANIFEST.json"))
    put(bridge, dict(D.read(bridge), pool=dict(put(root / "pool.json", refs), path="pool.json")))
    _, docs, builder, *_ = controller._family(bridge, target)
    spec = builder(docs, root, target).prepare("dsv41_b2_decision", {})
    for path in (root / "pool.json", root / "encoded/plan.json", root / "pool/POOL_MANIFEST.json", root / "pool", root / "encoded"):
        moved = path.rename(path.with_name(path.name + ".original"))
        for linked in (False, True):
            if linked:
                path.symlink_to(moved)
            with pytest.raises(ValueError, match="pool input"):
                D.recipe(bridge, target)
            if path != root / "pool.json":
                with pytest.raises(ValueError, match="pool input"):
                    builder(docs, root, target)
                with pytest.raises(ValueError, match="pool input"):
                    D.open_pool(spec)
        path.unlink()
        moved.rename(path)
        if path.is_file():
            raw = path.read_bytes()
            path.write_bytes(raw + b" ")
            with pytest.raises(ValueError, match="SHA-256"):
                D.recipe(bridge, target)
            path.write_bytes(raw)


def test_pinned_pool_binding_must_match_the_capture_and_plan(world, bridge):
    target, root = "dsv41_b2", world.tmp
    _, docs, builder, *_ = controller._family(bridge, target)
    spec = builder(docs, root, target).prepare("dsv41_b2_decision", {})
    manifest = D.read(spec["pool"]["path"])
    for change in (dict(generation_id="a" * 32), dict(plan_sha256=A), dict(capture_manifest_sha256=A), dict(extra=A),
                   dict(manifest_sha256=None), dict(depth_receipt_sha256="BAD")):
        ref = put(Path(spec["pool"]["path"]), dict(manifest, bound=manifest["bound"] | change))
        section = dict(docs["pool"], pool=ref)
        put(bridge, dict(D.read(bridge), pool=put(root / "pool.json", section)))
        with pytest.raises(ValueError, match="pool binding"):
            D.recipe(bridge, target)
        with pytest.raises(ValueError, match="pool binding"):
            builder(dict(docs, pool=section), root, target)
        with pytest.raises(ValueError, match="pool binding"):
            D.b2_decision(dict(spec, pool=ref), root)
    put(Path(spec["pool"]["path"]), manifest)
    with pytest.raises(ValueError, match="pool binding"):
        D.b2_decision(dict(spec, generation_id="a" * 32), root)
    ref = put(Path(spec["pool"]["path"]), dict(manifest, bound=dict(manifest["bound"], generation_id="a" * 32)))
    changed = dict(docs, capture=dict(docs["capture"], generation_id="a" * 32), pool=dict(docs["pool"], pool=ref))
    with pytest.raises(ValueError, match="pool binding"):
        builder(changed, root, target)
    with pytest.raises(ValueError, match="pool binding"):
        D.b2_decision(dict(spec, generation_id="a" * 32, pool=ref), root)


def test_pinned_pool_rejects_invalid_plans_without_encode(world, bridge):
    recipe = D.read(bridge)
    del recipe["encode"]
    refs = D.read(recipe["pool"]["path"])
    plan = D.read(refs["plan"]["path"])
    manifest = D.read(refs["pool"]["path"])
    units = plan["units"]
    for change in (dict(schema="other"), dict(native_fallback=["head"]), dict(extra=1), dict(units=[]), dict(units=units * 2),
                   dict(units=units[1:]), dict(units=[dict(units[0], layer=True), *units[1:]]),
                   dict(units=[*units[:-1], dict(units[-1], experts=[16, 33])]), dict(menus=[]), dict(menus=dict(MENUS, extra=[3])),
                   dict(layers=2), dict(menus=dict(MENUS, head=[])), dict(groups=False), dict(experts=32.0), dict(depth_layers=[0, 0]), dict(depth_layers=[3])):
        refs["plan"] = put(Path(refs["plan"]["path"]), plan | change)
        manifest["bound"]["plan_sha256"] = refs["plan"]["sha256"]
        refs["pool"] = put(Path(refs["pool"]["path"]), manifest)
        put(bridge, dict(recipe, pool=put(world.tmp / "pool.json", refs)))
        with pytest.raises(ValueError, match="pool|groups|experts|depth_layers"):
            D.recipe(bridge, "dsv41_b2")


@pytest.mark.parametrize("bound", [None, dict(capture_manifest_sha256=A, generation_id="b" * 32)])
def test_join_recomputes_receipts_and_manifest_from_accepted_layers(tmp_path, bound):
    scores = dict(b2={"head": {"urtq1": 0.25}}, contributing={"head": 2}, renders={"head": A})
    layer = put(tmp_path / "b2_00.json", dict(b2=scores))
    part = put(tmp_path / "part.json", dict(part=dict(rows=[0, 2], layers=[0, 1]), files={"b2_00.json": layer["sha256"]}))
    spec = dict(op="receipts", shards={"000_002": [part]}, decision=dict(sha256=A), evidence_doc={"version": 2},
                b2=dict(active={"0:2": 3}))
    if bound:
        spec["evidence_doc"]["bound"] = bound
    D.b2_receipts(spec, tmp_path)
    outputs = D.accept_dsv41("dsv41_b2", spec, tmp_path)
    path, manifest = (Path(outputs[k]["path"]) for k in ("receipt/000_002", "manifest"))
    good, original = D.read(path), D.read(manifest)
    assert good == dict(scores, schema="prismaquant.pqx_b2_pool.v2", evidence=spec["evidence_doc"], rows=[0, 2], active_targets=3)
    if bound:
        assert original["draw_disjoint_provenance"] == D.b2_draw_disjoint_provenance(A, "b" * 32)
    else:
        assert "draw_disjoint_provenance" not in original
    for change in (dict(schema="wrong"), dict(decision_sha256="b" * 64), dict(receipts={}), dict(active_targets=4), dict(draw_disjoint_provenance={})):
        put(manifest, original | change)
        with pytest.raises(ValueError, match="B2 manifest"):
            D.accept_dsv41("dsv41_b2", spec, tmp_path)
    for bad in ({}, dict(good, evidence={}), dict(good, b2={"head": {"urtq1": 0.5}}), dict(good, contributing={}),
                dict(good, rows=[1, 2]), dict(good, renders={}), dict(good, active_targets=1)):
        replacement = put(path, bad)
        put(manifest, dict(original, receipts={"b2_000_002": replacement["sha256"]}))
        with pytest.raises(ValueError, match="B2 receipt"):
            D.accept_dsv41("dsv41_b2", spec, tmp_path)


def test_one_shard_one_cut_requires_pilot_before_drop_and_completion(world, broker, sealed_tensors):
    tuning = released(world, broker, active={"0:4": 9}, cuts=["0:3"])
    result = campaign(world, broker, "dsv41_b2", tuning)
    assert result["exit_code"] == 0
    events = tel.read_events(world.tmp / "out" / tel.EVENTS_FILE)[0]
    order = [(e.get("node"), e["event"]) for e in events]
    assert (order.index(("dsv41_b2[000_004-L00_03]", "completed")) < order.index(("dsv41_b2_pilot", "completed"))
            < order.index(("dsv41_b2[000_004-drop]", "dispatched")) < order.index(("dsv41_b2", "dispatched")))


def test_only_a_host_without_other_work_uses_up_a_retry(world, broker, monkeypatch):
    """Five yields are no failure. One transient fault is, because ``max_retries`` is 0."""
    broker.yields = dict(trixie=5, celestia=2)
    assert campaign(world, broker, "dsv41_depth_gate")["exit_code"] == 0
    assert max(a["attempt"] for a in D.read(world.tmp / "out/status.json")["attempts"].values()) > 1
    monkeypatch.setattr(K, "launch_dsv41", lambda *_: (_ for _ in ()).throw(ConnectionError("lost")))
    end = campaign(world, broker, "dsv41_encode")
    assert end["exit_code"] == 4 and end["reason"] == "RETRIES_EXHAUSTED"


@pytest.mark.parametrize("change", [
    {}, dict(io_gate_path="gate"), dict(admission_path="doc"), dict(gate_max_age_s=1),
    dict(io_gate_path="a", admission_path="b", gate_max_age_s=False),
    dict(io_gate_path="a", admission_path="b", gate_max_age_s=0),
    dict(io_gate_path="a", admission_path="b", gated_spark_hosts="sparky"),
])
def test_an_incomplete_gpu_gate_refuses_the_recipe(world, change):
    execution = {k: v for k, v in world.execution.items() if k not in ("io_gate_path", "admission_path", "gate_max_age_s")}
    assert D.recipe(world.recipe(execution=execution), "dsv41_capture")[1]["gpu_admission"] is None
    with pytest.raises(ValueError, match="io_gate_path|admission_path|gate_max_age_s|gated_spark_hosts"):
        D.recipe(world.recipe(execution=execution | change), "dsv41_encode")


def test_recipe_checks_live_gates_before_gpu_work_and_recovers(world, broker, monkeypatch):
    world.execution.update(host_yield_threshold=1)
    gate = world.tmp / "gate"
    gate.write_text(f"WAIT {broker.now}")
    waits = []

    def reopen(seconds):
        status = D.read(world.tmp / "out/status.json")
        if any("IO-GATE is WAIT" in w for w in status["waiting"].values()):
            assert broker.jobs and not any(j["gpu"] for j in broker.jobs.values()) and not broker.drains
            assert set(status["attempts"]) == {"dsv41_capture"}
            assert len(list((world.tmp / "records/pins/intents").glob("*.json"))) == 1
            requests = list((world.tmp / "out/objects").glob("*/request-1.json"))
            assert [D.read(p)["name"] for p in requests] == ["dsv41_capture"]
            waits.append(seconds)
            gate.write_text(f"GO {broker.now}")
        broker.sleep(seconds)

    monkeypatch.setattr(controller.time, "sleep", reopen)
    assert campaign(world, broker, "dsv41_encode")["exit_code"] == 0
    assert len(waits) == 1 and 0 < waits[0] <= 15 and not broker.drains
    summary = D.read(world.tmp / "out" / tel.SUMMARY_FILE)
    assert summary["thresholds"]["host_yield_count"] == 1
    assert any(a["metric"] == "host_yield_count" and a["host"] == "trixie" for a in summary["alerts"])


def test_celestia_encode_uses_batch_4_within_12gib_vram_budget(world):
    """Live Opus R-4 receipt fAcAe7G1GBq hit 13.473 GiB GPU (> 12.0 GiB vram_limit_bytes) on celestia at batch=8,
    while trixie at batch=4 (fAcAf1XowV1) completed 288/288 cells at 7.297 GiB GPU in 428.66 s."""
    assert D.KINDS["celestia"] == dict(cores=6, batch=4, max_tiles=1024, unified=False, bank_cache=True)
    _, docs = D.recipe(world.recipe(), "dsv41_depth_gate")
    bound = D._bind_dsv41(docs, {})({"name": "dsv41_encode[L00-e000-016]", "spec": {"op": "encode"}}, ("celestia",))
    host = bound["spec"]["host"]
    assert (host["name"], host["kind"], host["batch"], host["cores"], host["max_tiles"], host["unified"], host["bank_cache"]) == (
        "celestia", "celestia", 4, 6, 1024, False, True
    )


def test_chunked_parity_helpers_match_unchunked_bit_exact():
    """Chunked N-tile decode, row-collapse guard, and streamed live linear/source_rel match unchunked
    implementations across non-multiple tile remainders, multiple rates, and dead-row/zero-norm edge cases."""
    import torch
    from torch.nn import functional as F
    from prismaquant import pqx_dsv41_workers as W, urtq_encode_fast as Q, urtq_spec as U

    gen = torch.Generator().manual_seed(20261226)
    common = SimpleNamespace(Q=Q)
    # 7 N-tiles with tile_chunk=3 exercises full chunks + non-multiple remainder (3 + 3 + 1 = 7, N = 112).
    k_tiles, n_tiles = 4, 7
    k, n = k_tiles * U.TILE, n_tiles * U.TILE
    for rate in (3, 3.5, 5, 6):
        words = U.urtq_rate(rate).words
        trellis = torch.randint(-32768, 32768, (k_tiles, n_tiles, words), dtype=torch.int16, generator=gen)
        su = (torch.rand(k, generator=gen) * 0.5 + 0.25).to(torch.float16)
        sv = (torch.rand(n, generator=gen) * 0.5 + 0.25).to(torch.float16)

        ref_render = U.render_urtq1(trellis, su, sv, rate)
        chunked_render = W._render_urtq1_chunked(trellis, su, sv, rate, "cpu", tile_chunk=3)
        assert chunked_render.dtype == ref_render.dtype == torch.float32
        assert chunked_render.shape == ref_render.shape == (n, k)
        assert torch.equal(chunked_render, ref_render)
        # Also verify single-chunk fast path (tile_chunk >= n_tiles) and chunk_size=1.
        assert torch.equal(W._render_urtq1_chunked(trellis, su, sv, rate, "cpu", tile_chunk=n_tiles), ref_render)
        assert torch.equal(W._render_urtq1_chunked(trellis, su, sv, rate, "cpu", tile_chunk=1), ref_render)

        source = ref_render + 0.05 * torch.randn((n, k), generator=gen, dtype=torch.float32)
        g_ref = Q.guard_render(source, ref_render, rate)
        g_chunk = W._guard_render_chunked(common, source, trellis, su, sv, rate, "cpu", tile_chunk=3)
        assert g_chunk == g_ref and g_chunk.record() == g_ref.record()

        # Dead-row leak edge case in the remainder chunk (row index n-1).
        source_dead = source.clone()
        source_dead[-1].zero_()
        assert W._guard_render_chunked(common, source_dead, trellis, su, sv, rate, "cpu", tile_chunk=3) == Q.guard_render(source_dead, ref_render, rate)

        # Streamed live linear (rel_m1, rel_m32, source_rel) matches unchunked F.linear + _rel.
        xs_ys = []
        for m in (1, 32):
            x = torch.randn(m, k, generator=gen).bfloat16()
            y = F.linear(x.float(), ref_render).bfloat16()
            xs_ys.append((m, x, y))
        live_ref = W._live_linear_chunked(trellis, su, sv, rate, source, xs_ys, "cpu", tile_chunk=n_tiles)
        live_chunk = W._live_linear_chunked(trellis, su, sv, rate, source, xs_ys, "cpu", tile_chunk=3)
        for m in (1, 32):
            expected_rel = W._rel(xs_ys[0 if m == 1 else 1][2], F.linear(xs_ys[0 if m == 1 else 1][1].float(), ref_render))
            assert abs(live_ref[f"rel_m{m}"] - expected_rel) <= 1e-15
            assert abs(live_chunk[f"rel_m{m}"] - expected_rel) <= 1e-6 * max(1.0, expected_rel)
        expected_src = W._rel(ref_render, source)
        assert abs(live_ref["source_rel"] - expected_src) <= 1e-15 * max(1.0, expected_src)
        assert abs(live_chunk["source_rel"] - expected_src) <= 1e-15 * max(1.0, expected_src)

    # Zero-reference clamp_min edge case and fail-closed shape validation.
    z = torch.zeros((n, k), dtype=torch.float32)
    zero_row = W._live_linear_chunked(trellis, su, sv, 6, z, xs_ys, "cpu", tile_chunk=3)
    assert abs(zero_row["source_rel"] - W._rel(ref_render, z)) <= 1e-15 * max(1.0, W._rel(ref_render, z))
    with pytest.raises(ValueError, match="scale tensors"):
        W._render_urtq1_chunked(trellis, su[:-1], sv, 6, "cpu", tile_chunk=3)
    with pytest.raises(ValueError, match="live_linear_chunked shape mismatch"):
        W._live_linear_chunked(trellis, su, sv, 6, z[:-1], xs_ys, "cpu", tile_chunk=3)


def test_live_frees_plan_before_source_and_streams_linear_without_changing_outputs(monkeypatch):
    """live() runs Urtq1LinearPlan and drops plan ownership BEFORE calling source(leaf), then invokes
    _live_linear_chunked with exact numerical results."""
    import gc
    import weakref
    import torch
    from torch.nn import functional as F
    from prismaquant import pqx_dsv41_workers as W, urtq_spec as U

    gen = torch.Generator().manual_seed(99)
    k_tiles, n_tiles, rate = 2, 5, 5
    k, n, words = k_tiles * U.TILE, n_tiles * U.TILE, U.urtq_rate(rate).words
    trellis = torch.randint(-32768, 32768, (k_tiles, n_tiles, words), dtype=torch.int16, generator=gen)
    su = (torch.rand(k, generator=gen) * 0.5 + 0.25).to(torch.float16)
    sv = (torch.rand(n, generator=gen) * 0.5 + 0.25).to(torch.float16)
    w_exact = U.render_urtq1(trellis, su, sv, rate)
    src = w_exact + 0.02 * torch.randn((n, k), generator=gen, dtype=torch.float32)

    events, plan_ref = [], [None]
    orig_live_linear = W._live_linear_chunked

    def spy_live_linear(*args, **kwargs):
        events.append("live_linear_chunked")
        return orig_live_linear(*args, tile_chunk=2, **kwargs)

    monkeypatch.setattr(W, "_live_linear_chunked", spy_live_linear)

    class FakeLinearPlan:
        def __init__(self, ts, sus, svs, k2s):
            self._tensors = [*ts, *sus, *svs]
            plan_ref[0] = weakref.ref(self)

        def resident_tensors(self):
            return self._tensors

        def workspace_bytes(self, m, split):
            return 256

        def run_into(self, x, y, ws):
            events.append(f"run_into:{x.shape[0]}")
            y.copy_(F.linear(x.float(), w_exact).bfloat16())

    def spy_source(leaf):
        gc.collect()
        assert plan_ref[0]() is None, "Urtq1LinearPlan must be released before loading source(leaf)"
        events.append(f"source:{leaf}")
        return src

    fake_ext = SimpleNamespace(Urtq1LinearPlan=FakeLinearPlan)
    picks = {"head": (rate, {"ext.trellis": trellis, "su": su, "sv": sv}, "fp16")}
    res = W.live(None, picks, spy_source, "cpu", 7.0, 1, ext=fake_ext)
    assert events == ["run_into:1", "run_into:32", "source:head", "live_linear_chunked"]
    row = res["linear"]["head"]
    assert row["rate"] == rate and row["resident_delta"] == 0
    assert abs(row["source_rel"] - W._rel(w_exact, src)) <= 1e-15
    assert row["rel_m1"] < 1e-2 and row["rel_m32"] < 1e-2


def parity_cells(layer):
    """One 16 by 16 tile per leaf. The two shared projections have opposite signs."""
    import torch
    from prismaquant import urtq_spec as U

    prefix = f"layers.{layer}.ffn."
    leaves = ["head"] if layer < 0 else [prefix + "shared_experts." + w for w in ("w1", "w3")] + [
        f"{prefix}experts.{e}.{w}" for e in range(2) for w in ("w1", "w3", "w2")]
    picks, sources = {}, {}
    for leaf in leaves:
        t = torch.zeros(1, 1, U.urtq_rate(3).words, dtype=torch.int16)
        su = torch.full((16,), 0.125, dtype=torch.float16)
        sv = -su if leaf.endswith("shared_experts.w3") else su.clone()
        picks[leaf] = 3, {"ext.trellis": t, "su": su, "sv": sv, "urtq1": torch.tensor(U.URTQ1_MARKER, dtype=torch.int32)}, "fp16"
        sources[leaf] = U.render_urtq1(t, su, sv, 3)
    return picks, sources


def cpu_plans(linear_delta=0, moe_delta=0):
    """Run dense and top-1 expert projections on CPU. Add storage or omit one 32-byte scale vector."""
    import torch
    from torch.nn import functional as F
    from prismaquant import urtq_spec as U

    def resident(planes, delta):
        return planes[:-1] if delta < 0 else planes + ([torch.empty(delta, dtype=torch.uint8)] if delta else [])

    class FakeLinearPlan:
        def __init__(self, ts, sus, svs, k2):
            self.planes = ts + sus + svs
            self.w = U.render_urtq1(ts[0], sus[0], svs[0], 3)

        def resident_tensors(self):
            return resident(self.planes, linear_delta)

        def workspace_bytes(self, m, split):
            return 0

        def run_into(self, x, y, workspace):
            y.copy_(F.linear(x.float(), self.w))

    class FakeMoePlan:
        def __init__(self, ts, sus, svs, _, k2, offsets, ids, h, i, topk, activation, limit):
            assert len(ids) == 2 and len(ts) == 6 and topk == 1
            self.tables = torch.empty(U.moe_plan_table_bytes(2, 3, 2), dtype=torch.uint8)
            self.planes = ts + sus + svs
            self.w, self.limit = U.render_urtq1(ts[0], sus[0], svs[0], 3), limit

        def resident_tensors(self):
            return [self.tables, *resident(self.planes, moe_delta)]

        def workspace_bytes(self, m):
            return 0

        def run_into(self, x, ids, weights, y, workspace):
            # Both experts have the same three projections. The top-1 weight scales the output.
            h = F.linear(x.float(), self.w)
            z = F.silu(h.clamp_max(self.limit)) * h.clamp(-self.limit, self.limit)
            y.copy_(weights * F.linear(z, self.w))

    def swiglu(g, u, limit):
        c, d = g.clamp_max(limit), u.clamp(-limit, limit)
        return c, d, F.silu(c) * d

    return SimpleNamespace(swiglu=swiglu), SimpleNamespace(Urtq1LinearPlan=FakeLinearPlan, Urtq1MoePlan=FakeMoePlan)


@pytest.mark.parametrize("kind,delta", [("linear", 0), ("linear", 1024), ("linear", -32), ("moe", 0), ("moe", 2048), ("moe", -32)])
def test_live_measures_resident_delta_and_rejects_byte_mismatch(kind, delta):
    head = kind == "linear"
    picks, sources = parity_cells(-1 if head else 2)
    sweep, ext = cpu_plans(**{kind + "_delta": delta})
    live = K.live(sweep, picks, sources.__getitem__, "cpu", 7.0, 1, ext)
    measured = [row["resident_delta"] for row in live["linear"].values()]
    if not head:
        measured.append(live["moe"]["resident_delta"])
    assert measured == ([delta] if head else [0, 0, delta])
    doc = dict(live=live, resident_delta_bytes=measured, native_fallback=[], rates=dict.fromkeys(picks, 3))
    with pytest.raises(ValueError, match="resident delta") if delta else nullcontext():
        D.check_live(kind, doc, [[leaf, 3, True] for leaf in picks], LIMITS, head=head)


@pytest.fixture
def run_parity(tmp_path, monkeypatch):
    """Read a pinned marker. Run the real render guard, live checks, bundle and receipt reader on CPU."""
    import torch
    from prismaquant import urtq_encode_fast as Q

    env = dict(WSC_HOST="sparky", WSC_IMAGE_ID="image", WSC_WHEEL_SHA=A)
    budget = D.booking(True, **bounds(12, 16))
    memory = dict(sample(28), budget=budget)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(K, "_dsv41_environment", lambda: env)
    monkeypatch.setattr(K, "gpu_memory", lambda *args: memory)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    guard, live = K._guard_render_chunked, K.live

    def run(layer=-1, drift=None, swap=False, device="cpu"):
        picks, sources = parity_cells(layer)
        rows, tensors, reads = [], {}, []
        for leaf, (rate, planes, scale) in picks.items():
            fmt = format_urtq_name(rate)
            record = dict(rel_frob=0., max_row_rel_frob=0., reasons=[]) | (drift or {})
            rows.append(dict(leaf=leaf, rate=rate, format=fmt, scale_dtype=scale, admitted=True, proxy_error=0., guard=record))
            tensors.update({f"{leaf}|{fmt}.{k}": v for k, v in planes.items()})
        if swap:
            sources[rows[1]["leaf"]] = sources[rows[0]["leaf"]]
        marker = put(tmp_path / "part.json", dict(rows=rows))
        unit = dict(memory, unit=dict(id="unit", layer=layer), peak_bytes=5 * GIB, wall_s=1., cells=[[leaf, 3, True] for leaf in picks],
                    markers={"part.json": marker["sha256"]}, files={"part.safetensors": dict(tensors_sha256=A)})
        spec = dict(layer=layer, units=dict(unit=put(tmp_path / "unit.json", unit)), guard=GUARD, family="spark", limits=LIMITS,
                    policy=dict(sparky=dict(kind="spark", stages=["parity"])), hosts=dict(spark=dict(image_id="image", wheel_sha256=A)))
        config = dict(hidden_size=16, vocab_size=16, num_experts_per_tok=1, swiglu_limit=7.)
        common = SimpleNamespace(Q=Q, leaves=lambda *_: {x: (x, 0, (16, 16), x) for x in sources},
                                 read_tensors=lambda *_: tensors, artifact_name=lambda x: "lm_head" if x == "head" else x)
        sweep, ext = cpu_plans()
        phase = "guard"

        def fp32(leaf_spec, dev):
            reads.append((phase, leaf_spec[0], dev))
            return sources[leaf_spec[0]]

        def cpu_guard(common, ref, t, su, sv, rate, dev):
            assert dev == device
            return guard(common, ref, t, su, sv, rate, "cpu")

        def cpu_live(sweep, picks, source, dev, limit, topk, ext):
            nonlocal phase
            phase = "live"
            assert dev == device
            return live(sweep, picks, source, "cpu", limit, topk, ext)

        monkeypatch.setattr(K, "_attach", lambda spec: (common, sweep))
        monkeypatch.setattr(K, "_open_source", lambda *_: (config, SimpleNamespace(fp32=fp32)))
        monkeypatch.setattr(K, "_guard_render_chunked", cpu_guard)
        monkeypatch.setattr(K, "live", cpu_live)
        K.parity(spec, tmp_path, SimpleNamespace(span=nullcontext), device=device, ext=ext)
        return D.read(tmp_path / "parity.json"), reads
    return run


@pytest.mark.parametrize("field", ["rel_frob", "max_row_rel_frob"])
def test_parity_record_tolerance(run_parity, field):
    for delta in (0., 5e-4):
        doc, _ = run_parity(drift={field: delta})
        assert doc["stored_guard_checked"] == 1 and doc["live"]["linear"]["head"]["source_rel"] == 0.
    with pytest.raises(ValueError, match=r"\[\] .*against the record"):
        run_parity(drift={field: 0.005})


def test_parity_binds_each_leaf_to_its_source(run_parity):
    doc, _ = run_parity(layer=0)
    assert {leaf: row["source_rel"] for leaf, row in doc["live"]["linear"].items()} == {
        "layers.0.ffn.shared_experts.w1": 0., "layers.0.ffn.shared_experts.w3": 0.}
    with pytest.raises(ValueError, match=r"stored render layers\.0\.ffn\.shared_experts\.w3 .*against the record"):
        run_parity(layer=0, swap=True)


@pytest.mark.parametrize("layer,expected", [(-1, "cpu"), (0, "cuda:0")])
def test_parity_source_device_for_guard_and_live(run_parity, layer, expected):
    doc, reads = run_parity(layer=layer, device="cuda:0")
    dense = ["head"] if layer < 0 else ["layers.0.ffn.shared_experts.w1", "layers.0.ffn.shared_experts.w3"]
    guarded = dense if layer < 0 else dense + [f"layers.0.ffn.experts.{e}.{w}" for e in (0, 1) for w in ("w1", "w3", "w2")]
    assert sorted(reads) == sorted([("guard", x, expected) for x in guarded] + [("live", x, expected) for x in dense])
    assert doc["stored_guard_checked"] == len(guarded)


def test_optional_dense_memory_bounds_rebalance_keeps_routed_encode_unchanged(world):
    """Optional memory_bounds['dense'] rebalances Spark dense H=18/U=18 (36 GiB booked) without
    lowering routed expert encode VRAM (20 GiB) or breaking recipes without a 'dense' key."""
    # Without 'dense' key: dense units inherit 'encode' bounds (backward compatible).
    world.execution["memory_bounds"]["encode"]["sparky"] = bounds(16, 20)
    world.execution["memory_bounds"]["encode"]["sparklina"] = bounds(16, 20)
    world.execution["memory_bounds"]["head"] = {h: bounds(20, 16) for h in SPARKS}
    g_default, _ = build(world)
    dense_default = g_default.nodes["dsv41_encode[L00-dense]"].resource_req
    assert (dense_default.host_limit_bytes, dense_default.vram_limit_bytes, dense_default.memory_gib) == (16 << 30, 20 << 30, 36)

    # With 'dense' key set to H=18/U=18 on Sparks: dense rebalances while experts keep H=16/U=20.
    world.execution["memory_bounds"]["dense"] = {h: bounds(18, 18) for h in SPARKS}
    g_dense, _ = build(world)
    dense_req = g_dense.nodes["dsv41_encode[L00-dense]"].resource_req
    expert_req = g_dense.nodes["dsv41_encode[L00-e000-016]"].resource_req
    head_req = g_dense.nodes["dsv41_encode[head]"].resource_req
    assert (dense_req.host_limit_bytes, dense_req.vram_limit_bytes, dense_req.memory_gib) == (18 << 30, 18 << 30, 36)
    assert (expert_req.on("sparky").host_limit_bytes, expert_req.on("sparky").vram_limit_bytes, expert_req.on("sparky").memory_gib) == (16 << 30, 20 << 30, 36)
    assert (head_req.host_limit_bytes, head_req.vram_limit_bytes, head_req.memory_gib) == (20 << 30, 16 << 30, 36)


def test_pool_deltas_uses_chunked_render_bit_exact_on_head(monkeypatch):
    """PoolDeltas.__call__ decodes large leaves via _render_urtq1_chunked with bit-exact deltas
    and without mutating source or decoding more than one chunk at a time."""
    import torch
    from prismaquant import pqx_dsv41_workers as W, urtq_spec as U

    gen = torch.Generator().manual_seed(20261227)
    k_tiles, n_tiles = 4, 7
    k, n = k_tiles * U.TILE, n_tiles * U.TILE
    source = torch.randn((n, k), generator=gen).bfloat16()
    source_orig = source.clone()

    got = {}
    expected = {}
    rows = {}
    file_map = {}
    for name, rate in (("URTQ1_KA5_M0000", 5), ("URTQ1_KA6_M0000", 6)):
        words = U.urtq_rate(rate).words
        trellis = torch.randint(-32768, 32768, (k_tiles, n_tiles, words), dtype=torch.int16, generator=gen)
        su = (torch.rand(k, generator=gen) * 0.5 + 0.25).to(torch.float16)
        sv = (torch.rand(n, generator=gen) * 0.5 + 0.25).to(torch.float16)
        got[f"head|{name}.ext.trellis"] = trellis
        got[f"head|{name}.su"] = su
        got[f"head|{name}.sv"] = sv
        expected[name] = U.render_urtq1(trellis, su, sv, rate) - source_orig.float()
        rows[name] = {"admitted": True, "rate": rate}
        file_map["head", name] = "head.safetensors"

    max_chunk_tiles = []
    orig_render = U.render_urtq1
    orig_chunked = W._render_urtq1_chunked

    def spy_render(trellis, su, sv, rate):
        max_chunk_tiles.append(int(trellis.shape[1]))
        return orig_render(trellis, su, sv, rate)

    monkeypatch.setattr(U, "render_urtq1", spy_render)
    monkeypatch.setattr(W, "_render_urtq1_chunked", lambda t, su, sv, r, d: orig_chunked(t, su, sv, r, d, tile_chunk=3))

    finished = []
    files = SimpleNamespace(
        rows={"head": rows},
        file=file_map,
        take=lambda f, leaf: (got, {"head.weight": source}),
        finished=lambda f, leaf: finished.append((f, leaf)),
    )
    deltas = object.__new__(W.PoolDeltas)
    deltas.t = {"vocab_size": n, "hidden_size": k}
    deltas.device = "cpu"
    deltas.common = deltas.experts = None
    deltas.span, deltas.finite = [-1], {}
    deltas.now = -1
    deltas.kept = {}
    deltas.files = files

    out = deltas("head")
    assert set(out) == {"URTQ1_KA5_M0000", "URTQ1_KA6_M0000"}
    assert max_chunk_tiles and max(max_chunk_tiles) <= 3
    for name in expected:
        assert torch.equal(out[name], expected[name])
    assert torch.equal(source, source_orig)
    assert finished == [("head.safetensors", "head")]
    assert deltas("head") is out


def random_planes(k, n, rate, gen):
    """``(trellis, su, sv)`` of a leaf of ``n`` outputs and ``k`` inputs."""
    import torch
    from prismaquant import urtq_spec as U
    return (torch.randint(-32768, 32768, (k // 16, n // 16, U.urtq_rate(rate).words), dtype=torch.int16, generator=gen),
            (torch.rand(k, generator=gen) * 0.5 + 0.25).half(), (torch.rand(n, generator=gen) * 0.5 + 0.25).half())


@pytest.mark.parametrize("n,k,rate", [(4112, 128, 3), (128, 512, 1.5), (512, 128, 6), (48, 48, 1)])
def test_each_delta_render_has_the_layout_of_the_first_scorer(monkeypatch, n, k, rate):
    """``U.render_urtq1(...) - source`` has the strides ``(1, N)``. The chunked render and the kernel give its bits and its strides, also for a
    source that is not contiguous."""
    import torch
    from prismaquant import urtq_spec as U
    gen, kernel = torch.Generator().manual_seed(n), fake_triton(monkeypatch)
    planes = random_planes(k, n, rate, gen)
    for source in (torch.randn(n, k, generator=gen), torch.randn(k, n, generator=gen).T):
        want = U.render_urtq1(*planes, rate) - source
        for got in (K._render_urtq1_delta(*planes, rate, source, "cpu"), K._fused_delta(kernel, *planes, rate, source, "cpu")):
            assert got.stride() == want.stride() == (1, n) and torch.equal(got.view(torch.int32), want.view(torch.int32))


def test_b2_receipt_of_a_routed_w2_has_the_bits_of_the_first_scorer(monkeypatch):
    """The audit of #6597 found another B2 in the last digits for a ``w2`` of 5120 x 2304, because its delta had the strides ``(K, 1)``."""
    import torch
    from prismaquant import urtq_spec as U
    monkeypatch.setattr(K.RenderB2, "made", {})
    gen, k, n, rate, leaf, name = torch.Generator().manual_seed(6597), 2304, 5120, 3, "layers.39.ffn.experts.0.w2", format_urtq_name(3)
    planes, source, kernel = random_planes(k, n, rate, gen), torch.randn(n, k, generator=gen).bfloat16().float(), fake_triton(monkeypatch)
    want = U.render_urtq1(*planes, rate) - source
    assert want.stride() == (1, n)
    renders = [want, K._render_urtq1_delta(*planes, rate, source, "cpu"), K._fused_delta(kernel, *planes, rate, source, "cpu")]
    assert all(x.stride() == (1, n) and torch.equal(x.view(torch.int32), want.view(torch.int32)) for x in renders)
    for rows in (1, 2, 5, 32):
        x, dy = (torch.randn(rows, k, generator=gen) * .2).bfloat16(), (torch.randn(rows, n, generator=gen) * .01).bfloat16()

        def receipt(dw):
            deltas = lambda _leaf: {name: dw}
            deltas.cells = lambda _layer: ({leaf: [name]}, {"file.safetensors": A})
            score = K.RenderB2(deltas, 1, 1)
            score(leaf, 0, x, dy, torch.zeros(rows, dtype=torch.long))
            return score.take()
        first, *others = map(receipt, renders)
        assert first["b2"][leaf][name] > 0 and others == [first, first]


def test_pool_deltas_read_drops_page_cache(tmp_path, monkeypatch):
    """PoolDeltas.read invokes _drop_page_cache on the read-once pool file path."""
    from prismaquant import pqx_dsv41_workers as W

    pool_file = tmp_path / "layer_39.safetensors"
    pool_file.write_bytes(b"placeholder")
    dropped = []
    monkeypatch.setattr(W, "_drop_page_cache", lambda p: dropped.append(p))

    deltas = object.__new__(W.PoolDeltas)
    deltas.pool = SimpleNamespace(root=tmp_path)
    deltas.t = {"vocab_size": 16, "hidden_size": 16}
    deltas.common = SimpleNamespace(read_tensors=lambda p, sha: {"k": "v"})
    deltas.source = SimpleNamespace(rows={"head.weight"}, direct=lambda k: f"direct:{k}")
    deltas.device, deltas.copies, deltas.experts = "cpu", None, None

    got, raw = deltas.read("layer_39.safetensors", "deadbeef", ["head"])
    assert got == {"k": "v"} and raw == {"head.weight": "direct:head.weight"}
    assert dropped == [pool_file]


@pytest.mark.parametrize("unified,host,device,stores,upload", [
    (True, 64, 26, (4, 2, 2), 1.625),  # The live reverse part of a Spark.
    (True, 86, 17, (4, 2, 2), 1.0625),  # The live forward part.
    (True, 64, 28, (4, 2, 2), 1.75),
    (True, 40, 30, (7, 1, 3), 1.875),
    (True, 12, 8, (2, 1, 1), .5),
    (True, 64, 4, (1, 2, 0), .25),
    (False, 24, 24, (4, 1, 2), 1.5),
    (False, 16, 12, (3, 1, 1), .75),
    (False, 10, 9, (2, 1, 1), .5625),
    (False, 1, 1, (0, 0, 0), .0625),
    (False, 1, 128, (16, 0, 8), .0625),
    (False, 512, 128, (16, 8, 8), 8)])
def test_b2_stores_and_uploads_fit_the_host_and_the_device(unified, host, device, stores, upload):
    spec = dict(budget=D.booking(unified, host * GIB, device * GIB))
    assert (K._b2_store_budgets(spec), K._b2_upload_bytes(spec)) == (stores, upload * GIB)
    ram, ahead, pending = stores
    assert ram + pending + upload <= device / 2 and ahead + upload <= host / 5  # The rest is for the sweep itself.
    if device == 26:  # The peak of the live reverse part with the stores (4, 2). The file of the head is above the budget, and it is alone.
        assert 20.16 + (ram + pending - 6) + max(upload, 2.09) < device - 3


@pytest.mark.parametrize("host,device", [(64, 26), (86, 17), (512, 128), (12, 12), (10, 9)])
def test_b2_pool_files_on_the_device_stay_in_their_bytes(monkeypatch, host, device):
    """The head and two layers with the shapes of the live pool, and 40 experts. After each leaf, all reads that started may end. The files that
    then are on the device, those of the next layer included, must fit the budget."""
    from concurrent.futures import wait
    from weakref import WeakValueDictionary
    routed, shared, attn = (1, 1.5, 2, 2.5, 3, 3.5), (3, 3.5, 4, 4.5, 5), (3, 3.5, 4, 4.5, 5, 6)

    class Tensors:
        def __getitem__(self, _key):
            return None

    def indexed(groups):
        """``groups`` = ``{file: ({leaf: (N, K)}, rates, bytes of the source of one weight)}``."""
        rows = {x: {format_urtq_name(r): dict(admitted=True, rate=r) for r in rates} for leaves, rates, _ in groups.values() for x in leaves}
        at = {(x, f): file for file, (leaves, *_) in groups.items() for x in leaves for f in rows[x]}
        return rows, at, dict.fromkeys(groups, A), {file: sum(sum(urtq_linear_bytes(k, n, r).disk_bytes for r in rates) + int(n * k * each) for n, k in leaves.values()) for file, (leaves, rates, each) in groups.items()}

    def layer(l):
        p, w13, w2 = f"layers.{l}.", (2304, 5120), (5120, 2304)
        expert = {f"L{l}-e{e:03d}-w{w}": ({f"{p}ffn.experts.{i}.w{x}": w2 if x == "2" else w13 for i in range(e, e + 8) for x in w}, routed, 0) for e in range(0, 40, 8) for w in ("13", "2")}
        dense = dict(wq_a=(1280, 5120), wkv=(512, 5120), wq_b=(32768, 1280), wo_b=(5120, 8192))
        return indexed(expert | {f"L{l}-{x}": ({f"{p}attn.{x}": shape}, attn, 1) for x, shape in dense.items()} | {f"L{l}-wo_a": ({f"{p}attn.wo_a.g{g}": (1024, 4096) for g in range(8)}, attn, 1)}
                       | {f"L{l}-shared13": ({f"{p}ffn.shared_experts.w{x}": w13 for x in "13"}, shared, .5), f"L{l}-shared2": ({f"{p}ffn.shared_experts.w2": w2}, shared, .5)})
    known = {-1: indexed({"head": ({"head": (129280, 5120)}, (5, 6), 2)}), 1: layer(1), 0: layer(0)}
    size, alive, limit = {f: n for index in known.values() for f, n in index[3].items()}, WeakValueDictionary(), K._b2_upload_bytes(dict(budget=D.booking(False, host * GIB, device * GIB)))

    def read(file, sha, names):
        got = alive[file] = Tensors()
        return got, None

    def on_device(files):
        """The bytes after each read that started. A reader can hold its last file for a moment longer than its future."""
        wait([future for x in files for _, future, _ in list(x.reads.gi_frame.f_locals["pending"] if x.reads.gi_frame else ())])
        for _ in range(500):
            if (total := sum(size[f] for f in tuple(alive))) <= bound:
                break
            threading.Event().wait(.01)
        return total
    monkeypatch.setattr(K, "_render_urtq1_delta", lambda *_: None), monkeypatch.setattr(K.PoolDeltas, "original", lambda *_: None)
    deltas = object.__new__(K.PoolDeltas)
    vars(deltas).update(known=known, read=read, upload=limit, span=[-1, 1, 0], experts={}, device="cpu", layers={}, kept={}, finite={}, now=None, files=None, source=SimpleNamespace(close=lambda: None), indexes=SimpleNamespace(close=lambda: None))
    dense = max(sum(n for f, n in known[l][3].items() if "-e" not in f) for l in (0, 1))
    pair = 2 * max(known[1][3].values())
    bound, peak, overlap = max(limit, pair, dense), 0, 0
    full = min(bound, sum(n for f, n in known[0][3].items() if "-e" in f))
    assert (bound == limit) == (device >= 12) and 2.0 < size["head"] / GIB < 2.09
    with deltas:
        deltas("head")
        assert on_device(deltas.layers.values()) <= bound and 1 in deltas.layers and "head" not in alive  # The next layer starts only when the file of the head is gone.
        for l in (1, 0):
            for leaf in (*(x for e in range(40) for x in b2_leaves(l, e)), *(x for x in known[l][0] if ".experts." not in x)):
                deltas(leaf)
                now = on_device(deltas.layers.values())
                assert now <= bound, (leaf, now, sorted(alive))
                peak = max(peak, now)
                overlap = max(overlap, now * any(f.startswith("L0") for f in alive) * (l == 1))
            assert deltas.cells(l)[1] == known[l][2]
    assert not alive and peak > full / 2 and overlap > full / 4  # The readers use the budget, also for the next layer.


E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.)


def mxfp4(weight, scale):
    """The FP32 value of each E2M1 code, low nibble first, times its UE8M0 power of two. FP64 products, so nothing rounds before the last cast."""
    import torch
    raw, s = weight.view(torch.uint8).long(), scale.view(torch.uint8).double()
    factor = torch.where(s == 255, math.nan, 2. ** (s - 127)).repeat_interleave(32, -1)
    return (torch.tensor(E2M1, dtype=torch.float64)[torch.stack((raw & 15, raw >> 4), -1).flatten(-2)] * factor).float()


def test_bf16_holds_each_finite_mxfp4_product():
    """The sweep decodes an expert to BF16. For all 256 bytes and all 256 scales, its FP32 value has the bits of the direct FP32 decode."""
    import torch
    weight, scale = torch.arange(256, dtype=torch.uint8).repeat(256, 1), torch.arange(256, dtype=torch.uint8)[:, None].repeat(1, 16)
    want = mxfp4(weight, scale)
    got, finite = want.bfloat16().float(), want.isfinite()
    assert torch.equal(finite, got.isfinite()) and finite[:253].all() and not finite[255].any()
    assert torch.equal(got[finite].view(torch.int32), want[finite].view(torch.int32))


@pytest.fixture
def b2_numerics(tmp_path, monkeypatch):
    """Two layers with four routed experts and two dense leaves of one FP8 tensor. The pool files are on disk. ``common`` has the interface of the
    pinned numerics that the worker uses. ``reads`` and ``files`` list each source tensor and each pool file that was read."""
    import torch
    from prismaquant import urtq_spec as U
    gen, H, I, E = torch.Generator().manual_seed(6597), 64, 32, 4
    w = SimpleNamespace(reads=[], files=[], threads=set(), closed=[], source={}, want={}, hook=lambda path: None, t={}, dense=[], E=E)
    source, lock, made = w.source, threading.Lock(), []
    pool, index, rates = tmp_path / "b2pool", {}, dict(a=1.5, b=3)
    pool.mkdir()

    def leaves(t, l, experts=None):
        out = {f"layers.{l}.attn.wo_a.g{g}": (f"layers.{l}.attn.wo_a", 32 * g, (32, H), "owner") for g in (0, 1)}
        return out | {(x := f"layers.{l}.ffn.experts.{e}.{k}"): (x, 0, (H, I) if k == "w2" else (I, H), "owner") for e in (range(E) if experts is None else experts) for k in ("w1", "w3", "w2")}

    def decode(stem):
        v, s = source[stem + ".weight"], source[stem + ".scale"]
        if v.dtype == torch.int8:
            return mxfp4(v, s)
        return v.float() * (2. ** (s.view(torch.uint8).double() - 127)).float().repeat_interleave(32, 0).repeat_interleave(32, 1)

    for l in (0, 1):
        rows, at, planes = {}, {}, {}
        for leaf, (stem, first, (n, k), _) in leaves(None, l).items():
            if ".experts." in leaf:
                source[stem + ".weight"] = torch.randint(-128, 128, (n, k // 2), dtype=torch.int8, generator=gen)
                source[stem + ".scale"] = torch.randint(118, 124, (n, k // 32), dtype=torch.uint8, generator=gen).view(torch.float8_e8m0fnu)
            elif not first:
                source[stem + ".weight"] = (torch.randn((64, k), generator=gen)).to(torch.float8_e4m3fn)
                source[stem + ".scale"] = torch.randint(118, 124, (2, k // 32), dtype=torch.uint8, generator=gen).view(torch.float8_e8m0fnu)
                w.dense += [f"{stem}.g0", f"{stem}.g1"]
            file = f"L{l}-e{leaf.split('.')[4]}-{'w2' if leaf.endswith('w2') else 'w13'}" if ".experts." in leaf else f"L{l}-dense"
            rows[leaf] = dict(a=dict(admitted=True, rate=1.5), b=dict(admitted=True, rate=3), c=dict(admitted=False, rate=2))
            for name, rate in rates.items():
                at[leaf, name] = file
                p = dict(su=(torch.rand(k, generator=gen) + .5).half(), sv=(torch.rand(n, generator=gen) + .5).half())
                p["ext.trellis"] = torch.randint(-32768, 32768, (k // 16, n // 16, U.urtq_rate(rate).words), dtype=torch.int16, generator=gen)
                planes.setdefault(file, {}).update({f"{leaf}|{name}.{x}": v for x, v in p.items()})
                w.want[leaf, name] = U.render_urtq1(p["ext.trellis"], p["su"], p["sv"], rate), stem, slice(first, first + n)
        for file, tensors in planes.items():
            torch.save(tensors, pool / file)
        index[l] = rows, at, {file: D.file_sha(pool / file) for file in planes}

    def expected(leaf):
        return {name: render - decode(stem)[rows] for (x, name), (render, stem, rows) in w.want.items() if x == leaf}

    class Reader:
        def __init__(self, model, rows):
            self.model, self.rows = model, rows

        def check(self, key, buf):
            return buf

        def close(self):
            w.closed.append([t for t in w.threads if t.is_alive()])

        def direct(self, key):
            with lock:
                w.reads.append(key)
            return self.check(key, source[key].reshape(-1).view(torch.uint8).clone()).view(source[key].dtype).reshape(source[key].shape)

        raw = direct

    def read_tensors(path, sha):
        with lock:
            w.files.append(path.name)
        w.threads.add(threading.current_thread())
        w.hook(path)
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha
        return torch.load(io.BytesIO(raw))

    def layer(l):
        w.threads.add(threading.current_thread())
        return index[l]

    class Sweep:
        """The expert stream of the pinned sweep: one read of each tensor, a BF16 decode, and nothing for an expert without a token."""

        def __init__(self, a, cfg, rows, digests, device, tokenizer=None):
            self.reader, self.dtype = Reader(a.model_dir, rows), torch.bfloat16

        def expert_stream(self, l, wanted):
            for e in range(E):
                raw = {f"{k}{s}": self.reader.direct(f"layers.{l}.ffn.experts.{e}.{k}{s}") for k in ("w1", "w3", "w2") for s in (".weight", ".scale")}
                if e in wanted:
                    v = {k: mxfp4(raw[k + ".weight"], raw[k + ".scale"]).bfloat16() for k in ("w1", "w3", "w2")}
                    yield e, torch.cat((v["w1"], v["w3"])), v["w2"]

        def head(self, observe, grams=None):
            observe("head")

    w.model, w.expected, w.index = tmp_path / "b2model", expected, index
    w.common = SimpleNamespace(MODEL=w.model, Reader=Reader, leaves=leaves, read_tensors=read_tensors, dequantize_mxfp4_source=mxfp4,
                               _decode_e8m0=lambda s: torch.where(s.view(torch.uint8) == 255, math.nan, 2. ** (s.view(torch.uint8).double() - 127)).float())
    w.sweep, w.pool = SimpleNamespace(Sweep=Sweep), SimpleNamespace(root=pool, layer=layer)
    w.rows = lambda: {k: dict(file="shard", data_offsets=(0, v.numel() * v.element_size())) for k, v in source.items()}
    monkeypatch.setitem(sys.modules, "dsv41_common", w.common)

    def pin_source():
        """The digest list of the source as it is now. A later change of the source is a changed file."""
        ref = put(tmp_path / "b2_source_tensors.json", dict(tensors={k: hashlib.sha256(v.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest() for k, v in source.items()}))
        return dict(source_tensors_sha256=ref["sha256"], runtime=dict(source_tensors=ref["path"]), budget=D.booking(True, 40 * GIB, 30 * GIB))

    def start(taught=True, span=(1, 0)):
        spec, experts = pin_source(), {}
        request = put(tmp_path / "b2_request.json", spec)["path"]
        with monkeypatch.context() as patch:
            patch.setattr(D, "open_pool", lambda spec: (None, w.pool))
            deltas = K.PoolDeltas(Path(request), Reader(w.model, w.rows()), w.t, "cpu", list(span), experts if taught else None)
        made.append(deltas)
        return deltas, K._b2_sweep(w.common, Sweep, spec, experts)(SimpleNamespace(model_dir=w.model), {}, w.rows(), {}, "cpu"), experts

    w.start, w.pin_source = start, pin_source
    yield w
    # An open map that only the garbage collector ends can stop the process: its end joins threads, and the thread that collects can hold their lock.
    [deltas.close() for deltas in made]
    assert not any(t.is_alive() for t in w.threads)


def b2_leaves(l, e):
    return [f"layers.{l}.ffn.experts.{e}.{k}" for k in ("w1", "w3", "w2")]


@pytest.mark.parametrize("taught", [True, False])
def test_b2_deltas_take_the_expert_of_the_sweep_bit_for_bit(b2_numerics, taught):
    """Each delta equals the render minus an independent decode of the source. With the experts of the sweep, each source tensor is read once."""
    import torch
    w = b2_numerics
    deltas, sweep, experts = w.start(taught)
    for l in (1, 0):
        for e, _gate_up, _down in sweep.expert_stream(l, {0, 1, 3}):
            assert sorted(experts) == sorted(b2_leaves(l, e))
            for _tile in range(2):  # An expert with many tokens asks again in its next tile.
                for leaf in b2_leaves(l, e):
                    got, want = deltas(leaf), w.expected(leaf)
                    assert got.keys() == want.keys() and all(torch.equal(got[f].view(torch.int32), want[f].view(torch.int32)) for f in want)
        assert not experts
        for leaf in [x for x in w.dense if x.startswith(f"layers.{l}.")] * 2:
            got, want = deltas(leaf), w.expected(leaf)
            assert got.keys() == want.keys() and all(torch.equal(got[f].view(torch.int32), want[f].view(torch.int32)) for f in want)
        menu, files = deltas.cells(l)
        assert files == w.index[l][2] and all(v == ["a", "b"] for v in menu.values())  # Also the files of expert 2, which had no token.
    assert sorted(w.files) == sorted(f for l in (0, 1) for f in w.index[l][2])
    assert {k: w.reads.count(k) for k in w.source} == {k: 1 if taught or ".experts." not in k else 2 for k in w.source}
    if taught:
        with pytest.raises(ValueError, match="does not hold this expert now"):
            deltas.original(b2_leaves(1, 0)[0], {})


@pytest.mark.parametrize("key", ["layers.1.ffn.experts.1.w3.weight", "layers.1.ffn.experts.2.w2.scale", "layers.1.attn.wo_a.weight"])
def test_b2_refuses_changed_source_bytes(b2_numerics, key):
    """One flipped bit of an expert that the sweep reads, also of an expert without a token, or of a dense leaf stops the part."""
    import torch
    w = b2_numerics
    deltas, sweep, experts = w.start()
    changed = w.source[key].clone()
    changed.view(torch.uint8)[0, 0] ^= 1
    w.source[key] = changed
    with pytest.raises(ValueError, match=f"{key}: not the bytes of the pinned source"):
        for e, *_ in sweep.expert_stream(1, {0, 1}):
            [deltas(leaf) for leaf in b2_leaves(1, e)]
        deltas("layers.1.attn.wo_a.g0")
    deltas.close()
    assert not experts and not any(t.is_alive() for t in w.threads)


def test_b2_sweep_checks_only_the_tensors_that_the_digest_list_has(b2_numerics):
    """The sweep also reads the gates and the norms. The digest list does not name them, and no delta uses them."""
    import torch
    w = b2_numerics
    _, sweep, _ = w.start()
    w.source["layers.1.ffn.gate.weight"] = torch.ones(4, 4).bfloat16()
    assert torch.equal(sweep.reader.raw("layers.1.ffn.gate.weight"), torch.ones(4, 4).bfloat16())
    w.source["layers.1.ffn.experts.9.w1.weight"] = torch.ones(4, 4, dtype=torch.int8)
    with pytest.raises(ValueError, match="not the bytes of the pinned source"):
        sweep.reader.raw("layers.1.ffn.experts.9.w1.weight")


@pytest.mark.parametrize("taught,leaf", [(False, "layers.1.ffn.experts.1.w3"), (False, "layers.1.attn.wo_a.g1"), (True, "layers.1.ffn.experts.1.w3")])
def test_b2_names_a_nonfinite_source_at_the_end_of_the_layer(b2_numerics, taught, leaf):
    """No leaf waits for the device. The layer gives no cells if one source had a nonfinite element, and the error names that leaf."""
    import torch
    w = b2_numerics
    scale = w.source[(leaf if ".experts." in leaf else leaf[:-3]) + ".scale"].view(torch.uint8)
    scale[-1, 0] = 255  # UE8M0 NaN. The committed digest is that of these bytes.
    deltas, _, experts = w.start(taught)
    if taught:
        experts[leaf] = mxfp4(w.source[leaf + ".weight"], w.source[leaf + ".scale"]).bfloat16()
    assert all(not v.isfinite().all() for v in deltas(leaf).values())
    for _ in range(2):  # A caller that goes on after the failure gets no cells from its second call.
        with pytest.raises(ValueError, match=f"nonfinite FP32 source of . leaves: .*{leaf}"):
            deltas.cells(1)


def test_b2_refuses_a_source_of_another_shape_at_once(b2_numerics):
    import torch
    deltas, _, experts = b2_numerics.start()
    experts["layers.1.ffn.experts.1.w3"] = torch.ones(16, 64).bfloat16()
    with pytest.raises(ValueError, match="source shape layers.1.ffn.experts.1.w3"):
        deltas("layers.1.ffn.experts.1.w3")
    scale = torch.full((1, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    for rows, match in ((32, "source shape"), (64, "FP8 grid")):  # Too few rows for the second group, and a grid of other blocks.
        with pytest.raises(ValueError, match=match):
            deltas.original("layers.1.attn.wo_a.g1", {"layers.1.attn.wo_a.weight": torch.ones(rows, 64).to(torch.float8_e4m3fn), "layers.1.attn.wo_a.scale": scale})


def test_b2_reads_the_next_layer_during_the_dense_leaves(b2_numerics):
    """The first dense leaf of layer 1 starts the files of layer 0 and waits for none. A stop then ends every reader."""
    w = b2_numerics
    started, release, below = threading.Event(), threading.Event(), []

    def hook(path):
        if path.name.startswith("L0"):
            below.append(path.name), started.set()
            assert release.wait(60)
    w.hook = hook
    deltas, sweep, experts = w.start()
    deltas.upload = 4 * max(deltas.index(0)[3].values())
    for e, *_ in sweep.expert_stream(1, {0}):
        [deltas(leaf) for leaf in b2_leaves(1, e)]
    assert 0 not in deltas.layers
    deltas("layers.1.attn.wo_a.g0")  # Returns while no read of layer 0 can finish.
    assert started.wait(60) and deltas.now == 1 and not deltas.layers[0].verified
    deltas("layers.1.attn.wo_a.g1")
    assert len(deltas.kept) == 2
    assert deltas.cells(1)[1] == w.index[1][2]  # The layer above is complete, whatever the readers of layer 0 do.
    assert not deltas.kept and deltas.now == 1  # Its deltas do not wait for the first expert of layer 0.
    release.set()
    deltas.close()
    assert 0 < len(below) < len(w.index[0][2])  # The reads in flight are bounded, and no other one started after the stop.
    assert not any(t.is_alive() for t in w.threads) and not any(f.held for f in deltas.layers.values())


def test_b2_closes_its_source_after_its_last_reader(b2_numerics):
    """The map of the indexes stays open after the last layer. ``close`` joins it and the file readers, and only then closes the source files."""
    w = b2_numerics
    deltas, sweep, _ = w.start(span=(1,))
    with deltas:
        for e, *_ in sweep.expert_stream(1, {0}):
            [deltas(leaf) for leaf in b2_leaves(1, e)]
        [deltas(leaf) for leaf in w.dense if leaf.startswith("layers.1.")]
        deltas.cells(1)
        index = [t for t in w.threads if t in deltas.indexes.gi_frame.f_locals["pool"]._threads]
        assert index and all(t.is_alive() for t in index) and not w.closed
    assert w.closed == [[]] and not any(t.is_alive() for t in w.threads)


def test_b2_frees_the_deltas_of_the_head_when_the_head_is_finished(b2_numerics):
    deltas, sweep, _ = b2_numerics.start()
    observe = lambda leaf: deltas.kept.update({leaf: "4.9 GiB"})
    observe.deltas = deltas
    sweep.head(observe)
    assert not deltas.kept


def test_b2_verifies_a_layer_that_no_token_reached(b2_numerics):
    w = b2_numerics
    deltas, *_ = w.start()
    assert [deltas.cells(l)[1] for l in (1, 0)] == [w.index[1][2], w.index[0][2]]
    file = deltas.pool.root / "L0-e2-w2"
    file.write_bytes(file.read_bytes()[:-1])
    deltas, *_ = w.start()
    deltas("layers.1.attn.wo_a.g0")
    with pytest.raises(AssertionError):  # The changed file was read ahead. Its failure arrives with its layer.
        deltas.cells(0)


@pytest.mark.parametrize("code,falls_back", [("EINVAL", True), ("EOPNOTSUPP", True), ("EIO", False)])
def test_b2_reads_a_source_through_the_page_cache_only_without_o_direct(b2_numerics, monkeypatch, code, falls_back):
    import errno
    import torch
    w, dropped, key = b2_numerics, [], "layers.1.attn.wo_a.weight"
    deltas, *_ = w.start()

    def refuse(_key):
        raise OSError(getattr(errno, code), code)
    deltas.source.direct = refuse
    monkeypatch.setattr(K, "_drop_page_cache", dropped.append)
    if falls_back:
        assert torch.equal(deltas.stored(key).view(torch.uint8), w.source[key].view(torch.uint8)) and dropped == [w.model / "shard"]
        w.source[key] = w.source[key].roll(1, 1)
        with pytest.raises(ValueError, match="not the bytes of the pinned source"):
            deltas.stored(key)
    else:
        with pytest.raises(OSError, match="EIO"):
            deltas.stored(key)
        assert not dropped


def test_b2_upload_waits_for_each_pinned_slab(monkeypatch):
    """A copy without blocking runs here only when its event is waited for, as a slow device does. So a slab that is filled again too early, or a
    return before the last byte, changes the result."""
    import torch
    gen = torch.Generator().manual_seed(1)
    tensors = {"x.ext.trellis": torch.randint(-32768, 32768, (4, 7, 24), dtype=torch.int16, generator=gen), "x.su": torch.rand(33, generator=gen).half(),
               "x.urtq1": torch.tensor(7, dtype=torch.int32), "y.weight": torch.randint(0, 255, (5, 201), dtype=torch.uint8, generator=gen), "y.sv": torch.rand(3, 9, generator=gen).bfloat16()}
    assert K._upload(tensors, "cpu", None) is tensors  # A host without CUDA.
    queued, pinned, recorded, streams, empty, copy = [], [], [], [], torch.empty, torch.Tensor.copy_

    class Event:
        def __init__(self, blocking):
            assert blocking  # The reader threads share the few cores of the job, so none may spin.

        def record(self, stream):
            assert stream == "copies" == streams[-1]
            self.upto = len(queued)

        def synchronize(self):
            for dst, src in queued[:self.upto]:
                copy(dst, src)
            del queued[:self.upto]

    @contextmanager
    def stream(which):
        streams.append(which)
        yield
        streams.append(None)

    def fake_empty(*size, pin_memory=False, device=None, **kw):
        out = empty(*size, **kw).fill_(0xA5)
        pinned.append(out.numel()) if pin_memory else None
        assert pin_memory or device == "cuda:0" and streams[-1] == "copies"  # The memory belongs to the stream that writes it.
        return out
    with monkeypatch.context() as patch:
        patch.setattr(K, "SLAB", 1000)
        patch.setattr(torch, "empty", fake_empty)
        patch.setattr(torch.Tensor, "copy_", lambda dst, src, non_blocking=False: queued.append((dst, src)) if non_blocking else copy(dst, src))
        patch.setattr(torch.Tensor, "record_stream", lambda self, s: recorded.append((self.untyped_storage().data_ptr(), s)), raising=False)
        for name, value in dict(Event=Event, stream=stream, default_stream=lambda device: f"default {device}").items():
            patch.setattr(torch.cuda, name, value)
        got = K._upload(tensors, "cuda:0", "copies")
    assert not queued and pinned == [1000] and streams[-1] is None
    assert got.keys() == tensors.keys() and all(got[k].dtype == v.dtype and torch.equal(got[k], v) for k, v in tensors.items())
    assert recorded == [(got["x.su"].untyped_storage().data_ptr(), "default cuda:0")]  # The sweep reads the tensors on its default stream.


@pytest.fixture
def b2_part(world, fit, b2_numerics, monkeypatch):
    """``run(main, layers)``: the whole ``b2`` call of the forward part (``None``) or of a reverse part, with ``main`` as the main of the sweep."""
    w, spec, out = b2_numerics, fit.spec, world.tmp / "part"
    out.mkdir()
    w.model = w.common.MODEL = fit.model
    identity_sha = D.digest(fit.identity)
    put(world.root / "GENERATION.json", dict(world.gen, identity=fit.identity, identity_sha256=identity_sha))
    w.pool.sha256, w.pool.bound, w.pool.guard = A, dict.fromkeys(D.EVIDENCE["bound"], A), GUARD
    scorer = SimpleNamespace(PoolDeltas=K.PoolDeltas, RenderB2=K.RenderB2)
    w.common.draw_identity = w.sweep.draw_identity = object()
    monkeypatch.setitem(sys.modules, "dsv41_b2", scorer)
    monkeypatch.setattr(K, "_attach", lambda spec: (w.common, w.sweep))
    monkeypatch.setattr(K, "gpu_memory", lambda *args: sample(10))
    monkeypatch.setattr(K.RenderB2, "made", {})
    monkeypatch.setattr(D, "open_pool", lambda spec: (None, w.pool))

    def run(main, layers):
        pinned = w.pin_source()
        spec["pins"]["source_tensors_sha256"] = pinned["source_tensors_sha256"]
        spec["runtime"]["source_tensors"] = pinned["runtime"]["source_tensors"]
        spec.update(part=dict(name="p", rows=[0, 2], layers=layers), state=dict(sha256=A, dir="/nvme/test"), budget=D.booking(True, 64 * GIB, 26 * GIB))
        facts = D.b2_facts(spec, None, w.pool, identity_sha, A)
        spec["decision"] = put(world.tmp / "release.json", dict(schema="prismaquant.pqx_release_decision.v1", plans=dict(tp1=A), evidence=facts))

        def pinned_main(argv):
            main(argv, w.sweep.Sweep(SimpleNamespace(model_dir=fit.model), {}, w.rows(), {}, "cpu"))
            put(out / "sweep_x.json", dict(identity=dict(draw=w.sweep.draw_identity(fit.draw, (0, 2))), peaks=dict(cuda_reserved=0, rss=1), handoff=dict(sha256=A), loop_s=1, tokens=8))
        w.sweep.main = pinned_main
        K.b2(spec, out, SimpleNamespace(span=lambda name: nullcontext()), device="cpu", request=Path(put(world.tmp / "request.json", spec)["path"]))
        return D.read(out / "part.json")
    return SimpleNamespace(run=run, scorer=scorer)


@pytest.mark.parametrize("layers", [None, [0, 2]], ids=["forward", "reverse"])
def test_b2_teacher_refuses_each_changed_tensor_of_the_digest_list(b2_numerics, b2_part, layers):
    """One flipped bit of a dense weight, a dense scale, the head or a routed expert stops each part at the read of the teacher. The digest list
    has no gate, so the teacher reads it with its own check."""
    import torch
    w, bad = b2_numerics, []
    w.source["head.weight"] = torch.randn(32, 64, generator=torch.Generator().manual_seed(32)).bfloat16()

    def main(argv, sweep):
        assert ("--forward" in argv) == (layers is None)
        w.source["layers.1.ffn.gate.weight"] = torch.ones(4, 4).bfloat16()
        assert torch.equal(sweep.reader.raw("layers.1.ffn.gate.weight"), torch.ones(4, 4).bfloat16())
        for key in ("layers.1.attn.wo_a.weight", "layers.1.attn.wo_a.scale", "head.weight", "layers.1.ffn.experts.2.w3.weight", "layers.1.ffn.experts.2.w2.scale"):
            read = (lambda: list(sweep.expert_stream(1, {0}))) if ".experts." in key else lambda: sweep.reader.raw(key)
            read()
            good = w.source[key]
            w.source[key] = good.clone()
            w.source[key].view(torch.uint8)[0, 0] ^= 1
            with pytest.raises(ValueError, match=f"{key}: not the bytes of the pinned source"):
                read()
            bad.append(w.source[key])
            w.source[key] = good
        w.source["head.weight"] = bad[2]
        sweep.reader.raw("head.weight")
    with pytest.raises(ValueError, match="head.weight: not the bytes of the pinned source"):  # The part ends, and it writes no record.
        b2_part.run(main, layers)
    assert len(bad) == 5


@pytest.mark.parametrize("failure", [None, "read", "score"])
def test_b2_reverse_part_restores_the_numerics_and_ends_its_readers(b2_numerics, b2_part, failure):
    """The whole ``b2`` call: the scores of the part, one read of each tensor, and nothing left of the handoff after success or failure."""
    w, scorer, seen = b2_numerics, b2_part.scorer, {}
    before = w.sweep.Sweep, scorer.PoolDeltas, w.common.draw_identity, w.sweep.draw_identity

    def main(argv, sweep):
        value = lambda flag: argv[argv.index(flag) + 1]
        seen.update(stores=[value(f"--{k}-gib") for k in ("ram", "ahead", "pending")], layers=value("--reverse-layers"))
        deltas = seen["deltas"] = scorer.PoolDeltas(Path(value("--pool")), sweep.reader, w.t, "cpu")
        if failure == "read":
            w.source["layers.0.ffn.experts.3.w1.weight"] = w.source["layers.0.ffn.experts.3.w1.weight"].roll(1, 1)
        for l in (1, 0):
            for e, *_ in sweep.expert_stream(l, {0, 1}):
                [deltas(leaf) for leaf in b2_leaves(l, e)]
                if failure == "score" and l == 0:
                    raise RuntimeError("the device failed")
            [deltas(leaf) for leaf in w.dense if leaf.startswith(f"layers.{l}.")]
            deltas.cells(l)
    if failure is None:
        assert b2_part.run(main, [0, 2])["state"] == dict(sha256=None, dir="/nvme/test")
        assert sorted(w.reads) == sorted(w.source) and sorted(w.files) == sorted(f for l in (0, 1) for f in w.index[l][2])
    else:
        with pytest.raises((ValueError, RuntimeError), match=dict(read="not the bytes of the pinned source", score="the device failed")[failure]):
            b2_part.run(main, [0, 2])
    deltas = seen["deltas"]
    assert seen["stores"] == ["4", "2", "2"] and seen["layers"] == "0:2" and deltas.span == [1, 0]
    assert deltas.experts == {} and not deltas.kept and not any(f.held for f in deltas.layers.values()) and not any(t.is_alive() for t in w.threads)
    assert w.closed == [[]] and (w.sweep.Sweep, scorer.PoolDeltas, w.common.draw_identity, w.sweep.draw_identity) == before


# ---- Design B (#6621): incremental PQX 1.1 single-DAG extension ------------------------------------------------------------


def _random_planes_v11(k, n, rate, gen):
    import torch
    from prismaquant import urtq_spec as U
    words = U.urtq_rate(rate, allow_v11=True).words
    return (torch.randint(-32768, 32768, (k // 16, n // 16, words), dtype=torch.int16, generator=gen),
            (torch.rand(k, generator=gen) * 0.5 + 0.25).half(), (torch.rand(n, generator=gen) * 0.5 + 0.25).half())


def test_v11_triton_delta_render_matches_all_18_rates_and_fixes_quarter_rate_k2(monkeypatch):
    """Unified Triton B2 render matches U.render_urtq1(...) - source bit-for-bit across all 18 v1.1 rates, fixing the old K2=w16//8 schedule."""
    import torch
    from prismaquant import urtq_spec as U

    kernel = fake_triton(monkeypatch)
    # 0.5 bpw has 8 uint16 words (old K2=words//8=1 would advance 1 bit every 2 slots with no repeat); only 0.5 and 0.75 repeat.
    assert U.urtq_rate(0.5, allow_v11=True).words == 8
    for rate in (0.5, 0.75, 1.25, 1.75):
        end_tbl, rep_tbl = K._triton_rate_schedule(rate, "cpu", allow_v11=True)
        assert end_tbl.shape == (256,) and rep_tbl.shape == (256,)
        assert int(end_tbl.max()) == U.urtq_rate(rate, allow_v11=True).words * 16
        assert bool(rep_tbl.any()) is (rate in (0.5, 0.75))
        if rate == 0.5:
            assert int(rep_tbl.sum()) == 128
        elif rate == 0.75:
            assert int(rep_tbl.sum()) == 64
    for rate in U.RATES:
        _, rep_tbl = K._triton_rate_schedule(rate, "cpu", allow_v11=False)
        assert bool(rep_tbl.any()) is False

    gen = torch.Generator().manual_seed(6621)
    n, k = 48, 32
    for rate in U.RATES_V11:
        planes = _random_planes_v11(k, n, rate, gen)
        for source in (torch.randn(n, k, generator=gen), torch.randn(k, n, generator=gen).T):
            want = U.render_urtq1(*planes, rate) - source
            for got in (K._render_urtq1_delta(*planes, rate, source, "cpu", allow_v11=True),
                        K._fused_delta(kernel, *planes, rate, source, "cpu", allow_v11=True)):
                assert got.stride() == want.stride() == (1, n)
                assert torch.equal(got.view(torch.int32), want.view(torch.int32)), f"mismatch at rate={rate}"


def test_v10_invariance_and_v11_checkout_extra_boundary(job, monkeypatch, tmp_path):
    """Both writers pin the pool reader. Only v1.1 adds the approved checkout modules."""
    worker = ("pqx_dsv41_workers.py", "pqx_dsv41_contract.py")
    writer = ("pqx_dsv41_dag.py", *worker, "pqx_dsv41_pool.py")
    assert D.worker_files(allow_v11=False) == worker
    assert D.b2_writer_files(allow_v11=False) == writer
    assert D.worker_files(allow_v11=True) == (*worker, *D.V11_CODEC_FILES)
    assert D.b2_writer_files(allow_v11=True) == (*writer, *D.V11_B2_FILES)
    assert D.writer_sha256(allow_v11=False) != D.writer_sha256(allow_v11=True)

    cmd_v10 = K._container(job.spec, tmp_path / "o1", tmp_path / "s1", "c1", "img", None)
    assert not any("PQ_DSV41_CHECKOUT_EXTRA=" in a for a in cmd_v10)
    cmd_v11_enc = K._container(job.spec | dict(allow_v11=True), tmp_path / "o2", tmp_path / "s2", "c2", "img", None)
    assert f"PQ_DSV41_CHECKOUT_EXTRA={','.join(K.V11_CODEC_MODULES)}" in cmd_v11_enc
    cmd_v11_b2 = K._container(b2_job(job) | dict(allow_v11=True), tmp_path / "o3", tmp_path / "s3", "c3", "img", None)
    assert f"PQ_DSV41_CHECKOUT_EXTRA={','.join(K.V11_B2_MODULES)}" in cmd_v11_b2

    monkeypatch.setenv("PQ_DSV41_CHECKOUT_EXTRA", "os")
    with pytest.raises(ValueError, match="unsupported PQ_DSV41_CHECKOUT_EXTRA"):
        K._checkout_modules()


def test_worker_checkout_imports_cleanly_over_minimal_pinned_src(tmp_path):
    """GPU containers import pqx_dsv41_workers/pqx_dsv41_dag over a frozen v1.0 src tree lacking controller-only modules."""
    pkg = Path(K.__file__).parent
    pinned_src = tmp_path / "pinned_src"
    pinned_pkg = pinned_src / "prismaquant"
    pinned_pkg.mkdir(parents=True)
    # Minimal pinned package matching frozen v1.0 capture src: explicitly omits dag_federated_contracts and pqx_dsv41_mode_a.
    keep_from_src = ("__init__.py", "contract_checks.py", "cost_stage_checkpoint.py", "digests.py",
                     "file_identity.py", "io_buffers.py", "io_rs.py", "io_spans.py",
                     "pqx_pool.py", "pqx_rates.py", "pqx_spec.py", "rust_engines.py",
                     "staged_manifest.py", "staged_tier_policy.py",
                     "urtq_names.py", "urtq_spec.py", "urtq_encode_fast.py")
    for mod in keep_from_src:
        shutil.copy2(pkg / mod, pinned_pkg / mod)
    script = """
import importlib.util, os, runpy, sys
from pathlib import Path
workers_path, pinned_pkg = Path(sys.argv[1]), Path(sys.argv[2])
# Boot via the exact production __main__ -> _Checkout meta_path hook.
sys.argv = [str(workers_path)]
try:
    runpy.run_path(str(workers_path), run_name="__main__")
except ValueError as exc:
    assert "not enough values to unpack" in str(exc), str(exc)
import prismaquant.pqx_dsv41_workers as W
import prismaquant.pqx_dsv41_dag as D
import prismaquant.digests as DG
import prismaquant.urtq_spec as U
assert Path(W.__file__).parent == workers_path.parent
assert Path(D.__file__).parent == workers_path.parent
assert Path(DG.__file__).parent == pinned_pkg
extra = {m for m in os.environ.get("PQ_DSV41_CHECKOUT_EXTRA", "").split(",") if m}
assert Path(U.__file__).parent == (workers_path.parent if "urtq_spec" in extra else pinned_pkg)
ue_origin = Path(importlib.util.find_spec("prismaquant.urtq_encode_fast").origin)
assert ue_origin.parent == (workers_path.parent if "urtq_encode_fast" in extra else pinned_pkg)
print("OK")
"""
    for extra_env in ("", ",".join(K.V11_CODEC_MODULES), ",".join(K.V11_B2_MODULES)):
        env = dict(os.environ, PYTHONPATH=str(pinned_src))
        if extra_env:
            env["PQ_DSV41_CHECKOUT_EXTRA"] = extra_env
        else:
            env.pop("PQ_DSV41_CHECKOUT_EXTRA", None)
        res = subprocess.run([sys.executable, "-P", "-B", "-c", script, str(Path(K.__file__)), str(pinned_pkg)],
                             env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"extra={extra_env!r}: stdout={res.stdout} stderr={res.stderr}"
    # Host-side lazy exports still resolve cleanly in the full checkout.
    assert D.FEDERATED_DAG_FAMILY.value == "DSV41_UNIT_JSON" and callable(D.verify_mode_a_pool)


def test_the_depth_gate_takes_a_parity_under_its_own_wheel(world, broker, sealed_tensors):
    split_parity(world)
    end = campaign(world, broker, "dsv41_encode")
    assert end["exit_code"] == 0, end
    envs = {n: D.read(D.read(a["pin"]["path"])["outputs"]["parity"]["path"])["env"] for n, a in end["attempts"].items() if n.startswith("dsv41_parity")}
    spark = [e["WSC_WHEEL_SHA"] for n, e in envs.items() if n.endswith("-spark]")]
    assert spark and set(spark) == {world.pins["parity_hosts"]["spark"]["wheel_sha256"]}


def _setup_v11_delta_env(world, broker):
    """Run base v1.0 encode and prepare split producer pins + delta v1.1 recipe without touching base pool."""
    base_end = campaign(world, broker, "dsv41_encode", out="out_v10")
    assert base_end["exit_code"] == 0
    base_cap = D.read(base_end["attempts"]["dsv41_capture"]["pin"]["path"])["outputs"]
    base_depth = D.read(base_end["attempts"]["dsv41_depth_gate"]["pin"]["path"])["outputs"]["depth"]
    base_pool_ref = D.read(base_end["attempts"]["dsv41_encode"]["pin"]["path"])["outputs"]["pool"]

    # Split producer wheels/pins (distinct from capture pins["hosts"]) + v1.1 trixie eligibility.
    prod_wheels = {k: put(world.tmp / f"data/v11_{k}.whl", f"v11-{k}".encode()) for k in D.KINDS}
    prod_hosts = {k: dict(world.pins["hosts"][k], wheel_sha256=prod_wheels[k]["sha256"]) for k in D.KINDS}
    pins_v11 = {k: v for k, v in world.pins.items() if k != "numerics_sha256"} | dict(producer_hosts=prod_hosts)
    runtime_v11 = dict(world.runtime, producer_wheels={k: v["path"] for k, v in prod_wheels.items()})

    elig = deepcopy(D.read(world.execution["host_eligibility"]["path"]))
    trixie_ev_path = world.tmp / "data/trixie-evidence-v11.json"
    ev = deepcopy(D.read(world.tmp / "data/trixie-evidence.json"))
    ev["kernel"] = prod_wheels["trixie"]["sha256"]
    ev_pin = put(trixie_ev_path, ev)
    elig["hosts"][0]["qualifications"]["encode"]["kernel"] = prod_wheels["trixie"]["sha256"]
    elig["hosts"][0]["qualifications"]["encode"]["evidence"] = dict(ev_pin, path="trixie-evidence-v11.json")
    exec_v11 = dict(world.execution, host_eligibility=put(world.tmp / "data/eligibility-v11.json", elig))

    delta_routed = [0.5, 0.75, 1.25, 1.75, 4, 4.5]
    encode_v11 = dict(
        menus=dict(routed=delta_routed),
        experts=world.encode["experts"],
        experts_per_unit=world.encode["experts_per_unit"],
        o_groups=world.encode["o_groups"],
        depth_layers=world.encode["depth_layers"],
        allow_v11=True,
        base_pool=dict(schema="dsv41.pool_input.v1", plan=base_cap["plan"], pool=base_pool_ref),
        base_depth=base_depth,
    )
    docs = dict(pins=pins_v11, runtime=runtime_v11, encode=encode_v11, execution=exec_v11)
    doc = dict(schema=D.SCHEMA, capture=dict(root=str(world.root), sha256=world.sha, generation_id=world.gen["generation_id"]))
    recipe_v11 = put(world.tmp / "recipe_v11.json", doc | {k: put(world.tmp / f"{k}_v11.json", v) for k, v in docs.items()})["path"]
    return SimpleNamespace(
        base_cap=base_cap, base_depth=base_depth, base_pool_ref=base_pool_ref,
        pins_v11=pins_v11, runtime_v11=runtime_v11, encode_v11=encode_v11, exec_v11=exec_v11,
        delta_routed=delta_routed, recipe_v11=recipe_v11,
    )


def _synth_release_plan_inputs(merged_plan, merged_pool, pins_source):
    """Minimal plan_inputs dict accepted by pqx_b2_pool.read_decision and pqx_b2_pool.read_pool."""
    from prismaquant.urtq_spec import URTQ1_QUARTER_RATES_TOKEN

    units, source_keys, expert_units, source_rows = {}, {}, {}, {}
    layers_rows = [merged_pool.layer(l)[0] for l in range(-1, merged_plan["layers"])]
    for rows in layers_rows:
        for leaf in rows:
            n, k = shape_of(leaf)
            units[leaf] = dict(out_features=n, in_features=k)
            if ".experts." in leaf:
                expert_units[leaf] = dict(tensor=leaf + ".weight")
            elif ".wo_a.g" in leaf:
                stem, _, g = leaf.partition(".g")
                source_keys[leaf] = stem + ".weight"
                source_rows[leaf] = [int(g) * n, (int(g) + 1) * n]
            else:
                source_keys[leaf] = leaf + ".weight"
    roster = D.dsv41_roster_sha256(layers_rows, pins_source, allow_v11=True)
    plan_inputs = dict(
        compat_profile="pqx-1.1", release_topology="tp1",
        must_understand=[URTQ1_QUARTER_RATES_TOKEN],
        config_sha256=pins_source["config_sha256"], index_sha256=pins_source["index_sha256"],
        roster_sha256=roster, units=units, source_keys=source_keys, expert_units=expert_units, source_rows=source_rows,
    )
    return plan_inputs, roster


def test_federated_unit_uses_the_plan_menu(world, sealed_tensors):
    from prismaquant import dag_federated_protocol as wire, pqx_dsv41_federated_unit as fed

    rates = [0.5, 0.75, 1, 1.25, 1.5, 1.75]
    encode = dict(world.encode, experts=1, experts_per_unit=1, menus=dict(MENUS, routed=rates))
    legacy = D.make_plan(world.pins["capture"], dict(encode, menus=MENUS))
    # The original v5 volunteer menu predates the native encoder contract.
    plan = dict(legacy, schema="dsv41.dag.v5", allow_v11=True, menus=encode["menus"])
    native = D.make_plan(world.pins["capture"], dict(encode, allow_v11=True))
    assert native == dict(plan, numeric_contract="urtq1-2")
    unit = next(u for u in plan["units"] if u["kind"] == "experts")
    out, bind = world.tmp / "federated", dict(unit=unit["id"])
    fixtures.unit_files(out, unit, plan, {}, bind)
    spec = dict(unit=unit, plan_doc=plan, guard=GUARD, digests={}, bind=bind, capture={}, code_sha256=A,
                manifests=dict.fromkeys(D.leaves_of(unit, plan), A))
    seed = bytes(range(64, 96))
    public = wire.ed25519_public_key(seed)
    runtime = wire.SoftwareProvenanceRef(A, "https://issuer.example.org", "worker", A, 1, "2.1.0")
    checked = D.check_unit_files(out, unit, plan, GUARD, {}, bind, preload=True)
    receipts = []
    for key, digest in fed.unit_wire_digests(out, checked).items():
        leaf, label = key.split("|")
        receipts.append(wire.ServerVerifiedReceipt("2" * 64, A, unit["id"], leaf, leaf.rsplit(".", 1)[1],
            1, label, digest, 0.5, True, "CANDIDATE", runtime).signed(seed))
    with pytest.raises(ValueError, match="numeric_contract"):
        fed.write_federated_unit(out, dict(spec, plan_doc=native), receipts, verifier_key=public)
    for doc, flag in ((plan, False), (legacy, True), (plan, 1)):
        with pytest.raises(ValueError, match="allow_v11 differs"):
            fed.write_federated_unit(out, dict(spec, plan_doc=doc, allow_v11=flag), receipts, verifier_key=public)
    with pytest.raises(ValueError, match="invalid URTQ1 rate"):
        fed.write_federated_unit(out, dict(spec, plan_doc=legacy, allow_v11=False), receipts, verifier_key=public)
    legacy_out = world.tmp / "legacy"
    fixtures.unit_files(legacy_out, unit, legacy, {}, bind)
    with pytest.raises(ValueError, match="unexpected federated cells"):
        fed.write_federated_unit(legacy_out, dict(spec, plan_doc=legacy), receipts, verifier_key=public)
    with pytest.raises(ValueError, match="unexpected federated cells"):
        fed.write_federated_unit(out, spec, receipts[1:], verifier_key=public)
    with pytest.raises(ValueError, match="do not support delta units"):
        fed.write_federated_unit(out, dict(spec, unit=dict(unit, delta=True)), receipts, verifier_key=public)
    assert not (out / "unit.json").exists()
    fed.write_federated_unit(out, spec, receipts, verifier_key=public)
    result = D.read(out / "unit.json")
    assert result["schema"] == "dsv41.federated_unit.v2"
    assert result["cells"] == sorted([leaf, rate, True] for leaf in spec["manifests"] for rate in rates)
    assert result["verified"] == {f"{r.leaf_id}|{r.rate_label}": r.sha256 for r in receipts}


def test_v11_delta_encode_depth_v5_and_merged_seal_preserves_base_pool(world, broker, sealed_tensors):
    """End-to-end single-DAG v1.1 delta encode: routed-only encode/depth_v5, immutable base pool, payload-hashed merged seal."""
    from prismaquant import pqx_b2_pool, pqx_dsv41_federated_unit as dsv_fed

    env = _setup_v11_delta_env(world, broker)
    base_pool_dir = Path(env.base_pool_ref["path"]).parent
    base_snap_before = snapshot(base_pool_dir)
    base_manifest_sha_before = D.file_sha(env.base_pool_ref["path"])

    end = campaign(world, broker, "dsv41_encode", recipe=env.recipe_v11, out="out_v11")
    assert end["exit_code"] == 0, end
    enc_nodes = [n for n in end["attempts"] if n.startswith("dsv41_encode[")]
    assert enc_nodes and all("-e" in n and "-v11" in n for n in enc_nodes)  # Zero dense/head re-encodes!
    assert not any(n.startswith("dsv41_parity[head") for n in end["attempts"])

    depth_ref = D.read(end["attempts"]["dsv41_depth_gate"]["pin"]["path"])["outputs"]["depth"]
    depth_doc = D.read(depth_ref["path"])
    assert depth_doc["schema"] == "dsv41.depth.v5" and depth_doc["routed_only"] is True
    assert depth_doc["base_depth"]["sha256"] == env.base_depth["sha256"]

    # Base pool must remain 100% untouched (bytes, mtimes, inodes).
    assert D.file_sha(env.base_pool_ref["path"]) == base_manifest_sha_before
    assert snapshot(base_pool_dir) == base_snap_before

    merged_plan_ref = D.read(end["attempts"]["dsv41_capture"]["pin"]["path"])["outputs"]["plan"]
    merged_pool_ref = D.read(end["attempts"]["dsv41_encode"]["pin"]["path"])["outputs"]["pool"]
    merged_plan = D.read(merged_plan_ref["path"])
    merged_manifest = D.read(merged_pool_ref["path"])
    assert merged_plan["schema"] == "dsv41.dag.v5" and merged_plan["allow_v11"] is True
    assert merged_plan["menus"]["routed"] == sorted([*MENUS["routed"], *env.delta_routed])
    assert set(merged_manifest["base_pool"]) == {"manifest_sha256", "plan_sha256", "code_sha256", "delta_code_sha256", "depth_receipt_sha256"}
    assert merged_manifest["base_pool"]["code_sha256"] != merged_manifest["base_pool"]["delta_code_sha256"]
    assert merged_manifest["base_pool"]["depth_receipt_sha256"] == env.base_depth["sha256"]

    # Hard-link check: base payload tensor file shares inode with immutable base pool.
    merged_pool_dir = Path(merged_pool_ref["path"]).parent
    assert (merged_pool_dir / "head/part0.safetensors").stat().st_ino == (base_pool_dir / "head/part0.safetensors").stat().st_ino

    # Both D.Pool and pqx_b2_pool.read_pool open the merged pool cleanly.
    pool = D.Pool(merged_pool_dir, merged_pool_ref["sha256"], merged_plan, GUARD, D.checkpoint(world.pins["source"]))
    for l in range(LAYERS):
        rows, _, _ = pool.layer(l)
        routed_fmts = {fmt for leaf, by in rows.items() if ".experts." in leaf for fmt in by}
        assert routed_fmts == {format_urtq_name(r, allow_v11=True) for r in merged_plan["menus"]["routed"]}

    plan_inputs, roster = _synth_release_plan_inputs(merged_plan, pool, world.pins["source"])
    facts = D.b2_facts(dict(b2=dict(world.tuning, roster_sha256=roster), pins=world.pins, runtime=world.runtime),
                       merged_plan, pool, world.gen["identity_sha256"], roster)
    cells = pqx_b2_pool.read_pool(merged_pool_dir, plan_inputs, facts, workers=1)
    assert len(cells) > 0 and any(fmt == format_urtq_name(0.5, allow_v11=True) for _, fmt in cells)

    # Refusals: overlapping delta rate, missing base_depth, paired_l2 alongside base_pool, tampered unit code_sha256.
    with pytest.raises(ValueError, match="overlaps base menu"):
        D.make_plan(world.pins["capture"], dict(env.encode_v11, menus=dict(routed=[0.5, 1.5])),
                    base_plan=D.read(env.base_cap["plan"]["path"]),
                    base_plan_sha256=env.base_cap["plan"]["sha256"],
                    base_pool_manifest_sha256=env.base_pool_ref["sha256"])
    with pytest.raises(ValueError, match="requires both base_pool and base_depth"):
        D._check_dsv41_encode({k: v for k, v in env.encode_v11.items() if k != "base_depth"})
    with pytest.raises(ValueError, match="does not set paired_l2"):
        D._check_dsv41_encode(dict(env.encode_v11, paired_l2=world.encode["paired_l2"]))

    # Refusal: 1-byte bit flip in a base pool tensor payload (same size, intact header) fails merged seal_pool.
    corrupt_base = world.tmp / "corrupt_base_pool"
    shutil.copytree(base_pool_dir, corrupt_base)
    base_m_doc = D.read(corrupt_base / "POOL_MANIFEST.json")
    base_m_doc["bound"]["pool"] = str(corrupt_base)
    fallback = next(uid for uid in base_m_doc["units"] if "-e" in uid)
    receipts = {"expert.w1|URTQ1_KA1_M0000": {"wire_sha256": "3" * 64}}
    base_m_doc["federated_candidate"] = True
    for uid, _ in list(base_m_doc["units"].items()):
        c_path = corrupt_base / uid / "COMPLETE.json"
        c_doc = D.read(c_path)
        c_doc["bind"]["pool"] = str(corrupt_base)
        if uid == fallback:
            c_doc["candidate_receipts"] = receipts
        for mname in list(c_doc["markers"]):
            m_path = corrupt_base / uid / mname
            m_doc = D.read(m_path)
            m_doc["bind"]["pool"] = str(corrupt_base)
            c_doc["markers"][mname] = put(m_path, m_doc)["sha256"]
        base_m_doc["units"][uid] = put(c_path, c_doc)["sha256"]
    corrupt_base_pin = put(corrupt_base / "POOL_MANIFEST.json", base_m_doc)
    corrupt_plan = D.make_plan(world.pins["capture"], env.encode_v11,
                               base_plan=D.read(env.base_cap["plan"]["path"]),
                               base_plan_sha256=env.base_cap["plan"]["sha256"],
                               base_pool_manifest_sha256=corrupt_base_pin["sha256"])
    corrupt_plan_pin = put(world.tmp / "corrupt_plan.json", corrupt_plan)
    delta_refs = {u["id"]: D.read(end["attempts"][f"dsv41_encode[{u['id']}]"]["pin"]["path"])["outputs"]["unit"]
                  for u in D.delta_units(merged_plan)}
    seal_spec = dict(
        plan=corrupt_plan_pin, capture=dict(root=str(world.root), sha256=world.sha),
        generation_id=world.gen["generation_id"], depth=dict(sha256=depth_ref["sha256"]),
        units=delta_refs,
        base_pool=dict(plan=env.base_cap["plan"], pool=corrupt_base_pin),
        pins=dict(capture=world.pins["capture"], guard=GUARD, source=D.checkpoint(world.pins["source"])),
    )
    fallback_out = world.tmp / "fallback_seal"
    D.seal_pool(seal_spec, fallback_out)
    native = D.read(fallback_out / "pool" / fallback / "COMPLETE.json")
    assert "verified" not in native and native["job"]["exit"] == 0 and native["candidate_receipts"] == receipts

    payload = corrupt_base / "head/part0.safetensors"
    p_bytes = bytearray(payload.read_bytes())
    p_bytes[-1] ^= 0x01
    payload.write_bytes(bytes(p_bytes))
    with pytest.raises(ValueError, match="tensor digest"):
        D.seal_pool(seal_spec, world.tmp / "corrupt_seal_out")

    # Refusal: federated delta units / fallback_receipts rejected by merged seal_pool and write_federated_unit.
    with pytest.raises(ValueError, match="federated delta units"):
        D.seal_pool(dict(seal_spec, plan=merged_plan_ref, base_pool=dict(plan=env.base_cap["plan"], pool=env.base_pool_ref),
                         fallback_receipts={"x": "y"}), world.tmp / "fed_seal_out")
    for delta in (True, False):
        unit = next(u for u in merged_plan["units"] if u["kind"] == "experts" and bool(u.get("delta")) is delta)
        with pytest.raises(ValueError, match="do not support delta units"):
            dsv_fed.write_federated_unit(world.tmp / "fed_unit_out", dict(
                unit=unit, plan_doc=merged_plan, allow_v11=True), [], verifier_key=None)

    # Refusal: depth gate rejects parity receipts that fail to exercise a planned delta rate (e.g. wiped out by guard refusals).
    depth_req = D.read(Path(depth_ref["path"]).parents[2] / "request.json")["spec"]
    bad_depth_req = deepcopy(depth_req)
    for l_str in bad_depth_req["parity"]:
        p_pin = bad_depth_req["parity"][l_str]["spark"]["parity"]
        p_doc = D.read(p_pin["path"])
        p_doc["live"]["moe"]["rates"] = [r for r in p_doc["live"]["moe"]["rates"] if r != 0.5]
        p_doc["cell_list"] = [[x, r, (ok if r != 0.5 else False)] for x, r, ok in p_doc["cell_list"]]
        p_doc["stored_guard_checked"] = sum(ok for *_, ok in p_doc["cell_list"])
        p_doc["rates"] = D.picked(p_doc["cell_list"])[0]
        # Update unit records so check_parity itself passes and only the missing planned delta rate trips check_depth.
        new_units = {}
        for uid, uref in bad_depth_req["parity"][l_str]["spark"]["spec"]["units"].items():
            udoc = D.read(uref["path"])
            udoc["cells"] = [[x, r, (ok if r != 0.5 else False)] for x, r, ok in udoc["cells"]]
            new_units[uid] = put(world.tmp / f"no05_u_{l_str}_{uid}.json", udoc)
        bad_depth_req["parity"][l_str]["spark"]["spec"]["units"] = new_units
        bad_depth_req["parity"][l_str]["celestia"]["spec"]["units"] = new_units
        p_doc["units"] = {uid: D.digest(D.read(r["path"])) for uid, r in new_units.items()}
        bad_depth_req["parity"][l_str]["spark"]["parity"] = put(world.tmp / f"no05_p_spark_{l_str}.json", p_doc)
        c_pin = bad_depth_req["parity"][l_str]["celestia"]["parity"]
        c_doc = D.read(c_pin["path"])
        c_doc["live"]["moe"]["rates"] = [r for r in c_doc["live"]["moe"]["rates"] if r != 0.5]
        c_doc["cell_list"] = p_doc["cell_list"]
        c_doc["stored_guard_checked"] = p_doc["stored_guard_checked"]
        c_doc["rates"] = p_doc["rates"]
        c_doc["units"] = p_doc["units"]
        bad_depth_req["parity"][l_str]["celestia"]["parity"] = put(world.tmp / f"no05_p_cel_{l_str}.json", c_doc)
    with pytest.raises(ValueError, match="did not exercise planned delta rates"):
        D.check_depth(bad_depth_req)

    bad_dir = world.tmp / "bad_merged_pool"
    shutil.copytree(merged_pool_dir, bad_dir)
    bad_m = deepcopy(merged_manifest)
    bad_m["bound"]["pool"] = str(bad_dir)
    for uid in list(bad_m["units"]):
        c_path = bad_dir / uid / "COMPLETE.json"
        c_doc = D.read(c_path)
        c_doc["bind"]["pool"] = str(bad_dir)
        for mname in list(c_doc["markers"]):
            m_path = bad_dir / uid / mname
            m_doc = D.read(m_path)
            m_doc["bind"]["pool"] = str(bad_dir)
            c_doc["markers"][mname] = put(m_path, m_doc)["sha256"]
        if uid == "L00-e000-016-v11":
            c_doc["code_sha256"] = merged_manifest["base_pool"]["code_sha256"]  # Wrong code_sha256 for delta unit!
        bad_m["units"][uid] = put(c_path, c_doc)["sha256"]
    bad_m_pin = put(bad_dir / "POOL_MANIFEST.json", bad_m)
    bad_pool = D.Pool(bad_dir, bad_m_pin["sha256"], merged_plan, GUARD, D.checkpoint(world.pins["source"]))
    with pytest.raises(ValueError, match="code_sha256 mismatch"):
        bad_pool.layer(0)
    bad_facts = dict(facts, pool_manifest_sha256=bad_m_pin["sha256"], bound=bad_m["bound"])
    with pytest.raises(ValueError, match="code_sha256 mismatch"):
        pqx_b2_pool.read_pool(bad_dir, plan_inputs, bad_facts, workers=1)


def test_v11_incremental_b2_matches_full_sweep_and_enforces_join_gates(world, broker, sealed_tensors, capsys):
    """Incremental B2 (decision.v2 + routed_formats_filter + pilot_check_formats) equals full-sweep B2, gates at dsv41_b2_pilot, and enforces provenance."""
    from prismaquant import pqx_b2_pool

    env = _setup_v11_delta_env(world, broker)
    v11_enc = campaign(world, broker, "dsv41_encode", recipe=env.recipe_v11, out="out_v11")
    assert v11_enc["exit_code"] == 0
    merged_plan_ref = D.read(v11_enc["attempts"]["dsv41_capture"]["pin"]["path"])["outputs"]["plan"]
    merged_pool_ref = D.read(v11_enc["attempts"]["dsv41_encode"]["pin"]["path"])["outputs"]["pool"]

    def make_pool_b2_recipe(name, plan_ref, pool_ref, b2_extra=None, decision_doc=None):
        plan_doc = D.read(plan_ref["path"])
        pool_obj = D.Pool(Path(pool_ref["path"]).parent, pool_ref["sha256"], plan_doc, GUARD, D.checkpoint(world.pins["source"]))
        roster = D.dsv41_roster_sha256([pool_obj.layer(l)[0] for l in range(-1, plan_doc["layers"])],
                                       world.pins["source"], allow_v11=pool_obj.allow_v11)
        b2_cfg = dict(world.tuning, roster_sha256=roster) | (b2_extra or {})
        facts = D.b2_facts(dict(b2=b2_cfg, pins=world.pins, runtime=world.runtime),
                           plan_doc, pool_obj, world.gen["identity_sha256"], roster)
        if decision_doc is None:
            decision_doc = dict(schema=D.DECISION_SCHEMA, plans=dict(tp1=A), evidence=facts)
        dec_pin = put(world.tmp / f"dec_{name}.json", decision_doc)
        b2_cfg["decision"] = dec_pin
        pool_in = dict(schema="dsv41.pool_input.v1", plan=plan_ref, pool=pool_ref)
        docs = dict(pins={k: v for k, v in world.pins.items() if k != "numerics_sha256"},
                    runtime=world.runtime, execution=world.execution, pool=pool_in, b2=b2_cfg)
        doc = dict(schema=D.SCHEMA, capture=dict(root=str(world.root), sha256=world.sha, generation_id=world.gen["generation_id"]))
        rpath = put(world.tmp / f"recipe_{name}.json", doc | {k: put(world.tmp / f"{name}_{k}.json", v) for k, v in docs.items()})["path"]
        return rpath, dec_pin, facts, plan_doc, pool_obj, roster

    # 1. Base v1.0 B2 sweep
    base_b2_recipe, base_dec_pin, base_facts, *_ = make_pool_b2_recipe("b2_base", env.base_cap["plan"], env.base_pool_ref)
    base_b2_end = campaign(world, broker, "dsv41_b2", recipe=base_b2_recipe, out="out_b2_base")
    assert base_b2_end["exit_code"] == 0
    base_out = D.read(base_b2_end["attempts"]["dsv41_b2"]["pin"]["path"])["outputs"]
    base_receipts = {s: base_out[f"receipt/{s}"] for s in ("000_002", "002_004")}

    # 2. Full-sweep v1.1 B2 over merged pool (ground-truth reference)
    full_b2_recipe, full_dec_pin, full_facts, merged_plan, merged_pool, merged_roster = make_pool_b2_recipe(
        "b2_full", merged_plan_ref, merged_pool_ref
    )
    full_b2_end = campaign(world, broker, "dsv41_b2", recipe=full_b2_recipe, out="out_b2_full")
    assert full_b2_end["exit_code"] == 0
    full_out = D.read(full_b2_end["attempts"]["dsv41_b2"]["pin"]["path"])["outputs"]

    # 3. Incremental v1.1 B2 with decision.v2 + routed_formats_filter + pilot_check_formats
    delta_fmts = [format_urtq_name(r, allow_v11=True) for r in env.delta_routed]
    pilot_fmts = [format_urtq_name(1, allow_v11=True)]
    dec_v2_doc = dict(
        schema=D.DECISION_SCHEMA_V2, plans=dict(tp1=A), evidence=full_facts,
        base_evidence=base_facts, base_decision_sha256=base_dec_pin["sha256"],
    )
    inc_b2_recipe, inc_dec_pin, *_ = make_pool_b2_recipe(
        "b2_inc", merged_plan_ref, merged_pool_ref,
        b2_extra=dict(routed_formats_filter=delta_fmts, pilot_check_formats=pilot_fmts,
                      base_decision=base_dec_pin, base_receipts=base_receipts),
        decision_doc=dec_v2_doc,
    )
    inc_b2_end = campaign(world, broker, "dsv41_b2", recipe=inc_b2_recipe, out="out_b2_inc")
    assert inc_b2_end["exit_code"] == 0, inc_b2_end
    inc_out = D.read(inc_b2_end["attempts"]["dsv41_b2"]["pin"]["path"])["outputs"]
    inc_manifest = D.read(inc_out["manifest"]["path"])
    assert inc_manifest["base_decision_sha256"] == base_dec_pin["sha256"]
    pilot_doc = D.read(D.read(inc_b2_end["attempts"]["dsv41_b2_pilot"]["pin"]["path"])["outputs"]["pilot"]["path"])
    assert pilot_doc["pilot_replay"]["formats"] == pilot_fmts and pilot_doc["pilot_replay"]["checked"] > 0
    assert pilot_doc["pilot_replay"]["active_checked"] > 0
    assert pilot_doc["pilot_replay"]["rtol"] == D.PILOT_REPLAY_RTOL and pilot_doc["pilot_replay"]["max_rel_err"] == 0.0

    # Byte-for-byte identical receipts between incremental join and full sweep!
    for s in ("000_002", "002_004"):
        assert inc_out[f"receipt/{s}"]["sha256"] == full_out[f"receipt/{s}"]["sha256"]
        assert Path(inc_out[f"receipt/{s}"]["path"]).read_bytes() == Path(full_out[f"receipt/{s}"]["path"]).read_bytes()

    # pqx_b2_pool.read_decision accepts decision.v2 and rejects disagreement on fixed fields.
    plan_inputs, _ = _synth_release_plan_inputs(merged_plan, merged_pool, world.pins["source"])
    assert pqx_b2_pool.read_decision(world.tmp, inc_dec_pin, plan_inputs, A) == full_facts
    bad_v2 = deepcopy(dec_v2_doc)
    bad_v2["base_evidence"]["b2"]["seed"] = 99
    bad_v2_pin = put(world.tmp / "dec_bad_v2.json", bad_v2)
    with pytest.raises(ValueError, match="differs in b2.seed"):
        D.read_dsv41_decision(bad_v2_pin["path"], bad_v2_pin["sha256"])
    with pytest.raises(ValueError, match="differs in b2.seed"):
        pqx_b2_pool.read_decision(world.tmp, bad_v2_pin, plan_inputs, A)

    # Preload skips dense/head and base-only expert units on non-pilot cuts.
    preload_base = dict(plan=merged_plan_ref, pool=merged_pool_ref, capture=dict(root=str(world.root), sha256=world.sha),
                        generation_id=world.gen["generation_id"], pins=world.pins,
                        b2=dict(routed_formats_filter=delta_fmts, pilot_check_formats=pilot_fmts), layers=[2, 3])
    p_non_pilot = D._preload_receipt(preload_base, warm=False)
    p_pilot = D._preload_receipt(preload_base | dict(pilot_check=True), warm=False)
    assert 0 < p_non_pilot["files_count"] < p_pilot["files_count"]

    # Pilot gate stops BEFORE remaining cuts or shards launch when pilot replay exceeds 2^-24!
    bad_replay_r = deepcopy(D.read(base_receipts["000_002"]["path"]))
    bad_replay_r["b2"]["layers.2.ffn.experts.0.w1"][pilot_fmts[0]] *= (1.0 + 1e-5)
    bad_replay_pin = put(world.tmp / "bad_replay_000_002.json", bad_replay_r)
    bad_pilot_recipe, *_ = make_pool_b2_recipe(
        "b2_inc_bad_pilot", merged_plan_ref, merged_pool_ref,
        b2_extra=dict(routed_formats_filter=delta_fmts, pilot_check_formats=pilot_fmts,
                      base_decision=base_dec_pin, base_receipts=dict(base_receipts, **{"000_002": bad_replay_pin})),
        decision_doc=dec_v2_doc,
    )
    capsys.readouterr()
    bad_pilot_end = campaign(world, broker, "dsv41_b2", recipe=bad_pilot_recipe, out="out_b2_bad_pilot")
    bad_pilot_err = capsys.readouterr().err
    assert bad_pilot_end["exit_code"] == 2 and bad_pilot_end["first_unmet"] == "dsv41_b2_pilot"
    assert "pilot replay mismatch" in bad_pilot_err
    assert "dsv41_b2[002_004-forward]" not in bad_pilot_end["attempts"]
    assert "dsv41_b2[000_002-L00_02]" not in bad_pilot_end["attempts"]

    # Dtype-derived tolerance: 8.7e-14 FP64 index_add_ reordering passes check_pilot & joined_receipts; >2^-24, 0 vs nonzero, -0.0 fail.
    pilot_ref = D.read(inc_b2_end["attempts"]["dsv41_b2_pilot"]["pin"]["path"])["outputs"]["pilot"]
    pilot_req = D.read(Path(pilot_ref["path"]).parents[2] / "request.json")["spec"]
    jitter_r = deepcopy(D.read(base_receipts["000_002"]["path"]))
    jitter_r["b2"]["layers.2.ffn.experts.0.w1"][pilot_fmts[0]] *= (1.0 + 8.7e-14)
    jitter_pin = put(world.tmp / "jitter_000_002.json", jitter_r)
    pilot_ok = D.check_pilot(dict(pilot_req, base_receipt=jitter_pin))
    assert 0.0 < pilot_ok["pilot_replay"]["max_rel_err"] <= D.PILOT_REPLAY_RTOL

    join_spec = dict(
        b2=dict(world.tuning, roster_sha256=merged_roster, routed_formats_filter=delta_fmts, pilot_check_formats=pilot_fmts,
                base_decision=base_dec_pin, base_receipts=base_receipts),
        decision=inc_dec_pin, evidence_doc=full_facts,
        expected=D.read(inc_b2_end["attempts"]["dsv41_b2_decision"]["pin"]["path"])["outputs"]["expected"],
        shards={s: [D.read(inc_b2_end["attempts"][f"dsv41_b2[{s}-{cut}]"]["pin"]["path"])["outputs"]["part"]
                    for cut in ("L02_03", "L00_02")] for s in ("000_002", "002_004")},
    )
    assert list(D.joined_receipts(dict(join_spec, b2=dict(join_spec["b2"], base_receipts=dict(base_receipts, **{"000_002": jitter_pin})))))

    # 1) Perturbed contributing count in base receipt fails both check_pilot and joined_receipts.
    bad_base = deepcopy(D.read(base_receipts["000_002"]["path"]))
    bad_base["contributing"]["layers.2.ffn.experts.0.w1"] += 1
    bad_base_pin = put(world.tmp / "bad_contrib.json", bad_base)
    with pytest.raises(ValueError, match="pilot contributing mismatch"):
        D.check_pilot(dict(pilot_req, base_receipt=bad_base_pin))
    with pytest.raises(ValueError, match="contributing counts differ"):
        list(D.joined_receipts(dict(join_spec, b2=dict(join_spec["b2"], base_receipts=dict(base_receipts, **{"000_002": bad_base_pin})))))

    # 2) Zero vs nonzero and -0.0 vs +0.0 on pilot_check_formats fail closed in both check_pilot and joined_receipts.
    for tag, bad_val in (("negzero", -0.0), ("zeronz", 1e-30)):
        bad_p = deepcopy(D.read(base_receipts["000_002"]["path"]))
        bad_p["b2"]["layers.2.ffn.experts.2.w1"][pilot_fmts[0]] = bad_val
        bad_p_pin = put(world.tmp / f"bad_pilot_{tag}.json", bad_p)
        with pytest.raises(ValueError, match="pilot replay mismatch"):
            D.check_pilot(dict(pilot_req, base_receipt=bad_p_pin))
        with pytest.raises(ValueError, match="pilot replay mismatch"):
            list(D.joined_receipts(dict(join_spec, b2=dict(join_spec["b2"], base_receipts=dict(base_receipts, **{"000_002": bad_p_pin})))))

    # 3) Provenance & partition refusals in b2_decision: empty pilot_check_formats, omitted delta format, mismatched base_pool provenance.
    dec_exp_ref = D.read(inc_b2_end["attempts"]["dsv41_b2_decision"]["pin"]["path"])["outputs"]["expected"]
    dec_req = D.read(Path(dec_exp_ref["path"]).parents[2] / "request.json")["spec"]
    with pytest.raises(ValueError, match="non-empty pilot_check_formats"):
        D.b2_decision(dict(dec_req, b2=dict(dec_req["b2"], pilot_check_formats=[])), world.tmp / "dec_empty_pilot")
    with pytest.raises(ValueError, match="differs from sealed delta formats"):
        D.b2_decision(dict(dec_req, b2=dict(dec_req["b2"], routed_formats_filter=delta_fmts[:-1])), world.tmp / "dec_omit_fmt")
    wrong_base_dec = deepcopy(D.read(base_dec_pin["path"]))
    wrong_base_dec["evidence"]["pool_manifest_sha256"] = "9" * 64
    wrong_base_pin = put(world.tmp / "wrong_base_dec.json", wrong_base_dec)
    wrong_v2 = deepcopy(dec_v2_doc)
    wrong_v2["base_evidence"] = wrong_base_dec["evidence"]
    wrong_v2["base_decision_sha256"] = wrong_base_pin["sha256"]
    wrong_v2_pin = put(world.tmp / "wrong_v2_dec.json", wrong_v2)
    with pytest.raises(ValueError, match="base_decision evidence does not match merged pool base_pool provenance"):
        D.b2_decision(dict(dec_req, decision=wrong_v2_pin, b2=dict(dec_req["b2"], base_decision=wrong_base_pin)), world.tmp / "dec_wrong_base")

    # 4) Missing base render entry (even one that the pilot cut would supply) fails closed in both b2_decision and joined_receipts.
    missing_render_r = deepcopy(D.read(base_receipts["000_002"]["path"]))
    dropped_render = next(k for k in missing_render_r["renders"] if k.startswith("L02-e000-016/"))
    del missing_render_r["renders"][dropped_render]
    missing_render_pin = put(world.tmp / "missing_render_000_002.json", missing_render_r)
    with pytest.raises(ValueError, match="renders differ from sealed base pool"):
        D.b2_decision(dict(dec_req, b2=dict(dec_req["b2"], base_receipts=dict(base_receipts, **{"000_002": missing_render_pin}))),
                      world.tmp / "dec_missing_render")
    with pytest.raises(ValueError, match="renders differ from sealed base pool"):
        list(D.joined_receipts(dict(join_spec, b2=dict(join_spec["b2"], base_receipts=dict(base_receipts, **{"000_002": missing_render_pin})))))

    # 5) Pilot replay with zero positive-contributing cells for a pilot_check format fails closed in both check_pilot and joined_receipts.
    zero_exp = deepcopy(D.read(pilot_req["expected"]["path"]))
    for leaf in list(zero_exp["2"]["pilot_menu"]):
        if ".experts.0." in leaf or ".experts.1." in leaf:
            zero_exp["2"]["pilot_menu"][leaf] = [f for f in zero_exp["2"]["pilot_menu"][leaf] if f not in pilot_fmts]
    zero_exp_pin = put(world.tmp / "zero_active_pilot_exp.json", zero_exp)
    with pytest.raises(ValueError, match="zero positive-contributing cells"):
        D.check_pilot(dict(pilot_req, expected=zero_exp_pin))

    # For joined_receipts, zero out contributing on the two active pilot experts (matching base & part with b2=0.0).
    z_base = deepcopy(D.read(base_receipts["000_002"]["path"]))
    z_part_ref = join_spec["shards"]["000_002"][0]
    z_part_dir = world.tmp / "z_pilot_part"
    shutil.copytree(Path(z_part_ref["path"]).parent, z_part_dir)
    z_part_doc = D.read(z_part_dir / "part.json")
    z_layer_doc = D.read(z_part_dir / "b2_02.json")
    for leaf in list(z_layer_doc["b2"]["contributing"]):
        if ".experts." in leaf and z_layer_doc["b2"]["contributing"][leaf] > 0:
            z_layer_doc["b2"]["contributing"][leaf] = 0
            z_layer_doc["b2"]["b2"][leaf] = {f: 0.0 for f in z_layer_doc["b2"]["b2"][leaf]}
            z_base["contributing"][leaf] = 0
            z_base["b2"][leaf] = {f: 0.0 for f in z_base["b2"][leaf]}
    z_part_doc["files"]["b2_02.json"] = put(z_part_dir / "b2_02.json", z_layer_doc)["sha256"]
    z_part_pin = put(z_part_dir / "part.json", z_part_doc)
    z_base_pin = put(world.tmp / "z_base_000_002.json", z_base)
    with pytest.raises(ValueError, match="zero positive-contributing cells"):
        list(D.joined_receipts(dict(
            join_spec,
            b2=dict(join_spec["b2"], base_receipts=dict(base_receipts, **{"000_002": z_base_pin})),
            shards=dict(join_spec["shards"], **{"000_002": [z_part_pin, join_spec["shards"]["000_002"][1]]}),
        )))


def test_b2_pool_deltas_routed_formats_filter_skips_dense_and_preserves_contributing(b2_numerics, monkeypatch):
    """PoolDeltas + RenderB2 with routed_formats_filter reads zero dense files, scores only filtered routed cells, and preserves contributing."""
    import torch

    w = b2_numerics
    monkeypatch.setattr(K.RenderB2, "made", {})
    spec = w.pin_source() | dict(b2=dict(routed_formats_filter=["a"], pilot_check_formats=["b"]), part=dict(pilot_check=False))
    request = put(w.model.parent / "b2_filt_req.json", spec)["path"]
    experts = {}
    with monkeypatch.context() as patch:
        patch.setattr(D, "open_pool", lambda _spec: (None, w.pool))
        deltas = K.PoolDeltas(Path(request), w.common.Reader(w.model, w.rows()), w.t, "cpu", [1], experts)
    sweep = K._b2_sweep(w.common, w.sweep.Sweep, spec, experts)(SimpleNamespace(model_dir=w.model), {}, w.rows(), {}, "cpu")
    gen = torch.Generator().manual_seed(6621)
    score = K.RenderB2(deltas, 2, 1)
    try:
        for e, *_ in sweep.expert_stream(1, {0, 1}):
            for leaf in b2_leaves(1, e):
                n, k = (64, 32) if leaf.endswith("w2") else (32, 64)
                score(leaf, 0, torch.randn(4, k, generator=gen).bfloat16(), torch.randn(4, n, generator=gen).bfloat16(), torch.zeros(4, dtype=torch.long))
        for leaf in (x for x in w.dense if x.startswith("layers.1.")):
            assert deltas(leaf) == {}
            score(leaf, 0, torch.randn(4, 64, generator=gen).bfloat16(), torch.randn(4, 32, generator=gen).bfloat16(), torch.zeros(4, dtype=torch.long))
        rec = score.take()
    finally:
        deltas.close()
    assert not any("dense" in f for f in w.files)
    assert not any("wo_a" in k for k in w.reads)
    for leaf in (x for x in w.dense if x.startswith("layers.1.")):
        assert rec["b2"][leaf] == {} and rec["contributing"][leaf] == 4 and rec["visits"][leaf] == 4
    assert set(rec["b2"]["layers.1.ffn.experts.0.w1"]) == {"a"} and rec["b2"]["layers.1.ffn.experts.0.w1"]["a"] > 0
    assert rec["b2"]["layers.1.ffn.experts.2.w1"] == {"a": 0.0} and rec["contributing"]["layers.1.ffn.experts.2.w1"] == 0


def test_dsv41_native_preflight_runs_without_plan_and_invalidates_on_runtime(tmp_path, monkeypatch):
    """Native Flux preflight accepts real dsv41_campaign.v1 recipes without docs['plan'] and keys cache on runtime."""
    world = make_world(tmp_path)
    probes, share_checks = [], []

    class FakeFluxBackend(adapter.FluxBackend):
        @property
        def _source(self):
            return dict(commit="1" * 40)

        def check_shares(self, host):
            share_checks.append(host)

        def check_worker(self, host, argv):
            probes.append((host, argv[-2:]))
            return f"{host} {world.execution['python']}"

    class DoneReconciler:
        def __init__(self, graph, *_a, **_kw):
            self._nodes = tuple(graph.nodes)
            self.telemetry = SimpleNamespace(summarize=lambda: None)

        def reconcile(self):
            return dag_reconciler.CampaignStatus(accepted={n: {} for n in self._nodes})

    monkeypatch.setattr(adapter, "FluxBackend", FakeFluxBackend)
    monkeypatch.setattr(controller, "require_share", lambda _path: None)
    monkeypatch.setattr(controller, "Reconciler", DoneReconciler)

    controller._worker_checks.cache_clear()
    try:
        spec = world.recipe()
        opts = dict(until="dsv41_capture", ledger=tmp_path / "ledger", records=tmp_path / "records")
        assert controller.run_campaign(spec, tmp_path / "out", **opts)["exit_code"] == 0
        assert probes == [("dl380g10", ("--check-worker", "host"))]
        # Second identical call hits _worker_checks cache and checks shares instead of re-probing.
        assert controller.run_campaign(spec, tmp_path / "out", **opts)["exit_code"] == 0
        assert probes == [("dl380g10", ("--check-worker", "host"))]
        assert share_checks == ["dl380g10"]
        # Changing runtime invalidates _worker_checks and probes again.
        changed = world.recipe(runtime=world.runtime | dict(harness="/h2"))
        assert controller.run_campaign(changed, tmp_path / "out", **opts)["exit_code"] == 0
        assert probes == [("dl380g10", ("--check-worker", "host"))] * 2
    finally:
        controller._worker_checks.cache_clear()
