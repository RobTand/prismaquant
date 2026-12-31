"""Small controller fixtures. One worker, one CPU, under 128 MiB of fixture data."""

from collections import namedtuple
from contextlib import closing
from dataclasses import asdict, replace
from graphlib import CycleError
from hashlib import sha256
import json
import sqlite3
from types import SimpleNamespace

import pytest

from prismaquant import dag_reconciler as dag
from prismaquant.dag_graph import CampaignGraph, Node
from prismaquant.dag_protocol import (
    ExclusiveLease, FailureClass, HostCapacity, JobState, JobStatus, ResourceReq, StorageTier, SubmissionId, SubmissionRecord,
    rank_cache_tiers,
)


class FakeJobBackend:
    def __init__(self):
        self.records, self.jobs, self.events = {}, {}, []
        self.capacities, self.specs = {}, []
        self.lose_ack = False

    def host_capacity(self):
        return self.capacities

    def reconcile(self, node_key):
        self.events.append(("lookup", node_key))
        return self.records.get(node_key)

    def submit(self, spec, *, after):
        key = spec.node_key
        self.specs.append(spec)
        self.events.append(("submit", key, after))
        prior = self.records.get(key)
        history = (*prior.previous, prior.submission_id) if prior else ()
        assert spec.attempt == len(history) + 1
        sid = SubmissionId(f"job-{len(self.jobs)}")
        self.jobs[sid] = JobStatus(JobState.RUNNING)
        self.records[key] = SubmissionRecord(key, sid, history)
        if self.lose_ack:
            self.lose_ack = False
            raise TimeoutError
        return self.records[key]

    def poll(self, ids):
        return {sid: self.jobs[sid] for sid in ids}

    def acquire_exclusive_lease(self, host_or_pool, owner, ttl_s):
        hosts = sorted(host_or_pool.hosts[:host_or_pool.nodes])
        return ExclusiveLease(",".join(hosts) or str(host_or_pool), owner, 100 + ttl_s)

    def reclaim_expired_leases(self, *, protected, terminal):
        self.protected = protected


@pytest.fixture
def backend():
    return FakeJobBackend()


@pytest.fixture
def ledger(tmp_path):
    with closing(dag.ControllerLedger(tmp_path / "controller.db")) as db:
        yield db


ONE = Node(("task",))
DONE = JobStatus(JobState.SUCCEEDED)
TRANSIENT = JobStatus(JobState.FAILED, FailureClass.TRANSIENT_INFRA)


def test_pending_wire_pool_cannot_fill_other_slots(tmp_path, ledger, backend):
    def rows(prefix, placement):
        req = ResourceReq(placement=placement, gpus=1)
        return {f"{prefix}{i}": replace(ONE, resource_req=req) for i in range(8)}

    graph = CampaignGraph(rows("rx", "host:celestia") | rows("spark", "aarch64-cuda"))
    options = dict(max_concurrent=4, max_concurrent_per_placement={"host:celestia": 1})
    first = dag.Reconciler(graph, backend, ledger, tmp_path, **options).reconcile()
    assert list(first.jobs) == ["rx0", "spark0", "spark1", "spark2"]
    backend.jobs.update({"job-0": JobStatus(JobState.PENDING), "job-1": DONE})
    run = dag.Reconciler(graph, backend, ledger, tmp_path, **options)
    assert run.reconcile().records["spark3"].submission_id == "job-4"
    backend.jobs["job-0"] = JobStatus(JobState.UNKNOWN)
    backend.jobs["job-2"] = DONE
    status = run.reconcile()
    assert status.records["spark4"].submission_id == "job-5"
    assert status.waiting["rx1"] == "concurrency limit on host:celestia"
    backend.jobs["job-0"] = DONE
    assert run.reconcile().records["rx1"].submission_id == "job-6"
    for bad in (0, True, 1.5):
        with pytest.raises(ValueError, match="slot cap"):
            dag.Reconciler(graph, backend, ledger, tmp_path, max_concurrent_per_placement={"rx": bad})


def test_terminal_ticks_do_not_write_and_recovery_repairs_ledger(tmp_path, ledger, backend):
    graph = CampaignGraph(dict(one=ONE, two=ONE))
    run = dag.Reconciler(graph, backend, ledger, tmp_path)
    run.reconcile()
    backend.jobs.update({"job-0": DONE, "job-1": DONE})
    db = ledger.db
    before = db.total_changes
    accepted = run.reconcile().accepted
    assert accepted.keys() == {"one", "two"} and db.total_changes > before
    statements = []
    db.set_trace_callback(statements.append)
    before = db.total_changes
    for _ in range(3):
        assert run.reconcile().accepted == accepted
    assert db.total_changes == before
    assert statements and all(sql.startswith("SELECT") for sql in statements)
    db.execute("UPDATE attempts SET state='RUNNING' WHERE id='job-0'")
    db.execute("INSERT INTO claims SELECT node,attempt,'stale',12 FROM attempts WHERE id='job-1'")
    assert run.reconcile().accepted == accepted
    assert db.execute("SELECT state FROM attempts").fetchall() == [("SUCCEEDED",)] * 2
    assert ledger.reserved("stale") == 0
    before = db.total_changes
    assert dag.Reconciler(graph, backend, ledger, tmp_path).reconcile().accepted == accepted
    assert db.total_changes == before + 2
    pin = next(tmp_path.glob("*.1.json"))
    pin.write_bytes(pin.read_bytes() + b"\n")
    before = db.total_changes
    assert run.reconcile().accepted == accepted
    assert db.total_changes == before + 1
    owner = tmp_path / "controller.json"
    owner.write_bytes(owner.read_bytes() + b"\n")
    before = db.total_changes
    assert run.reconcile().accepted == accepted
    assert db.total_changes == before + 2
    (tmp_path / "intents" / pin.name).unlink()
    with pytest.raises(ValueError, match="missing durable reservation"):
        run.reconcile()


def test_identity_wires_only_dependencies_and_rejects_bad_graphs():
    nodes = dict(first=ONE, unrelated=ONE, last=replace(ONE, after=("first",)))
    original = CampaignGraph(nodes)
    changed = CampaignGraph(nodes | {"first": replace(ONE, input_pins={"plan": "a" * 64})})
    first = original.bind("first", {}, {})
    assert first.spec.node_key != changed.bind("first", {}, {}).spec.node_key
    assert original.bind("unrelated", {}, {}) == changed.bind("unrelated", {}, {})
    with pytest.raises(KeyError):
        original.bind("last", {"first": first}, {})
    with pytest.raises(CycleError):
        CampaignGraph(nodes | {"first": replace(ONE, after=("last",))})
    with pytest.raises(ValueError, match="missing"):
        CampaignGraph({"last": nodes["last"]})


def test_any_after_controls_readiness_without_changing_pins(tmp_path, ledger, backend):
    gated = replace(ONE, any_after=("first", "second"))
    nodes = dict(load=gated, first=ONE, second=ONE)
    with pytest.raises(CycleError):
        CampaignGraph(nodes | dict(first=replace(ONE, after=("load",))))
    with pytest.raises(ValueError, match="missing"):
        CampaignGraph(dict(load=gated, first=ONE))
    graph = CampaignGraph(nodes)
    run = dag.Reconciler(graph, backend, ledger, tmp_path)
    start = run.reconcile()
    assert set(start.records) == {"first", "second"}
    backend.jobs[start.records["second"].submission_id] = DONE
    begun = run.reconcile()
    plain = CampaignGraph(dict(load=ONE)).bind("load", {}, {})
    assert begun.records["load"].node_key == plain.spec.node_key
    assert begun.bound["load"] == plain and backend.events[-1] == ("submit", plain.spec.node_key, ())
    backend.jobs[start.records["first"].submission_id] = DONE
    assert run.reconcile().records == begun.records
    assert run.telemetry.summarize()["opened_by"] == {"load": "second"}


def test_lost_ack_durable_before_call_and_restart(tmp_path, backend, monkeypatch):
    graph = CampaignGraph({"a": ONE, "b": replace(ONE, after=("a",))})
    key = graph.bind("a", {}, {}).spec.node_key
    db = tmp_path / "ledger"
    submit = backend.submit

    def inspect(spec, *, after):
        with closing(sqlite3.connect(db)) as reader:
            assert reader.execute("SELECT node,state,id FROM attempts").fetchall() == [(key, "UNKNOWN", None)]
        return submit(spec, after=after)

    with closing(dag.ControllerLedger(db)) as first, monkeypatch.context() as patch:
        patch.setattr(backend, "submit", inspect)
        backend.lose_ack = True
        status = dag.Reconciler(graph, backend, first, tmp_path).reconcile()
        assert status.jobs["a"].state == JobState.UNKNOWN
    with closing(dag.ControllerLedger(db)) as second:
        run = dag.Reconciler(graph, backend, second, tmp_path)
        assert run.reconcile().jobs["a"].state == JobState.RUNNING
        backend.jobs["job-0"] = DONE
        status = run.reconcile()
        assert status.records["b"].submission_id == "job-1"
        assert backend.events[-1] == ("submit", graph.bind("b", status.bound, status.accepted).spec.node_key, ("job-0",))
        assert [e[0] for e in backend.events if e[1] == key] == ["lookup", "submit", "lookup", "lookup"]


@pytest.mark.parametrize("conflict", [False, True])
def test_competing_publisher_must_match(tmp_path, ledger, backend, monkeypatch, conflict):
    graph = CampaignGraph({"a": ONE, "b": replace(ONE, after=("a",))})
    run = dag.Reconciler(graph, backend, ledger, tmp_path)
    run.reconcile()
    backend.jobs["job-0"] = DONE
    publish = dag.publish_staged_json

    def race(path, value):
        if "state" not in value:
            return publish(path, value)
        publish(path, value | {"submission_id": "other"} if conflict else value)
        return publish(path, value)

    monkeypatch.setattr(dag, "publish_staged_json", race)
    result = run.reconcile()
    assert result.halted == conflict
    assert ("b" in result.records) != conflict
    assert json.loads(next(tmp_path.glob("*.1.json")).read_bytes())["submission_id"] == ("other" if conflict else "job-0")


def test_canary_failure_blocks_fanout_and_report_closes_dependencies(backend, ledger, tmp_path):
    graph = CampaignGraph.pact(["base", "mixed"], "base", lambda name: Node((name,)), until="report")
    run = dag.Reconciler(graph, backend, ledger, tmp_path)
    assert "report" in graph.nodes and "stage4" not in graph.nodes
    for _ in graph.nodes:
        status = run.reconcile()
        if "canary" in status.records:
            break
        backend.jobs.update(dict.fromkeys(backend.jobs, DONE))
    backend.jobs[status.records["canary"].submission_id] = JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE)
    for _ in range(2):
        assert run.reconcile().halted
    assert status.records.keys() == {"plan", "uniform", "capture", "wire", "stage1", "export-arm[base]",
                                     "measure[base]", "canary"}
    assert len(backend.records) == len(status.records)


def test_one_trial_revision_changes_join_and_all_descendants(tmp_path, backend, ledger):
    path = tmp_path / "trials.json"
    nodes = dict(join=replace(ONE, after=("arm",)), price=replace(ONE, after=("join",)),
                 solve=replace(ONE, after=("price",)), independent=ONE)
    def observe(revision):
        path.write_text(revision)
        arm = replace(ONE, receipt=str(path), input_pins={"observation": revision * 64})
        graph = CampaignGraph(nodes | {"arm": arm})
        run = dag.Reconciler(graph, backend, ledger, tmp_path)
        for _ in range(5):
            status = run.reconcile()
            backend.jobs.update(dict.fromkeys(backend.jobs, DONE))
        assert status.accepted.keys() == graph.nodes.keys()
        assert status.bound["join"].inputs["arm/receipt"] == status.accepted["arm"]["receipt"]["sha256"]
        return {name: r.node_key for name, r in status.records.items()}
    before, after = observe("a"), observe("b")
    assert {n for n in before if before[n] != after[n]} == {"arm", "join", "price", "solve"}


def test_single_arm_bootstrap_is_distinct_from_full_measurement():
    make = lambda until: CampaignGraph.pact(["base"], "base", lambda name: ONE, until=until)
    bootstrap, full = make("canary"), make("stage2")
    assert not {"placements", "stage1", "stage2"} & bootstrap.nodes.keys()
    assert "canary" in full.parents["placements"]
    assert set(full.parents["stage2"]) >= {"placements", "measure[base]", "canary"}
    assert not {"price", "solve"} & full.nodes.keys()
    assert make("stage4").parents["stage4"] == ("plan", "stage2", "price", "solve")


@pytest.mark.parametrize("routed", [False, True])
def test_pact_arm_dependencies_and_stage4_closure(routed):
    draw = ("plan", "capture-routes") if routed else ("plan",)
    arms = ["base", "fit"]
    teacher, control, point = names = ("stage4[reference]", "stage4[control]", "stage4[point]")
    graph = CampaignGraph.pact(arms, "base", lambda _: ONE, routed=routed, until="stage4", rows={"stage4": names},
        stage4_arms={n: dict(kind=k) for n, k in zip(names, ("teacher", "uniform", "pact"), strict=True)}, mtp=True)
    parents = graph.parents
    assert parents["wire-mtp"] == (("plan", "capture-routes", "capture-mtp") if routed else ("plan", "capture-mtp"))
    common = (*draw, "capture", "wire", "capture-mtp", "wire-mtp")
    for arm, placement in zip(arms, ("uniform", "placements"), strict=True):
        export = f"export-arm[{arm}]"
        assert parents[export] == (*common, placement)
        assert parents[f"measure[{arm}]"] == (*common, placement, export)
    assert parents["canary"] == (*common, "export-arm[base]", "measure[base]")
    assert parents["placements"] == ("plan", "canary")
    assert parents["stage2"] == (*draw, "capture", "wire", "stage1", "canary", "placements",
                                 "export-arm[base]", "measure[base]", "export-arm[fit]", "measure[fit]")
    # The teacher needs only the draw: it runs before capture, wire, Stage 1 and Stage 2.
    assert parents[teacher] == draw
    assert parents[control] == (*draw, "stage2", "price", teacher)
    assert parents[point] == (*draw, "stage2", "price", "solve", teacher)
    assert parents["stage4"] == ("plan", *names) and "report" not in parents
    assert not any(name.startswith("export-stage4") for name in parents)


def test_stage3_joins_cover_every_tier_and_case():
    def make(until, stage3, **kwargs):
        return CampaignGraph.pact(["base"], "base", lambda _: ONE, until=until, stage3=stage3, **kwargs)

    tiers = {"fp8": ("a",), "bw": ("a", "b")}
    tiered = make("solve", tiers, default_tier="bw").parents
    assert tiered["solve"] == ("plan", "solve[fp8]", "solve[bw]") and "price" not in tiered
    assert make("price", tiers, default_tier="bw").parents["price"] == ("plan", "price[fp8]", "price[bw]")
    assert tiered["solve[bw]"] == ("price[bw]", "stage2", "solve[bw.a]", "solve[bw.b]")
    flat = make("verify", {None: ("a", "b")}).parents
    assert flat["solve"] == ("price", "stage2", "solve[a]", "solve[b]") and flat["verify"] == ("package",)
    # Selection and packaging read the joins, so a tiered campaign checks each arm and package against its own tier.
    for parents in (flat, make("verify", tiers, default_tier="bw").parents):
        assert (parents["select"], parents["package"], parents["verify"]) == (
            ("stage2", "price", "solve", "stage4"), ("plan", "report", "select"), ("package",))
    assert make("report", None).parents["solve"] == ("price", "stage2")
    with pytest.raises(ValueError, match="default tier"):
        make("price", {"fp8": ("a",)}, default_tier="absent")


def test_full_campaign_overlaps_unrelated_rows_on_live_capacity(tmp_path, ledger, backend):
    """One CPU, under 1 MiB. Simulate a 40-core CPU host and four one-GPU hosts. Hold the teacher until Stage 2."""
    from prismaquant.dag_graph import stage3_joins, stage_of

    backend.capacities = {c.host: c for c in (
        HostCapacity("cpu", "x86_64", "x86_64", 0, 40, 256),
        *(HostCapacity(f"spark_{h}", "aarch64-cuda", "aarch64", 1, 20, 110, 4, ("gb10",)) for h in "abcd"))}
    tiers = {"fp8": ("a",), "bw": ("a", "b")}
    gpu = {"capture", "capture-mtp", "wire-mtp", "wire", "stage1", "measure", "stage4"}
    heavy = {"price", "solve", "report", "export-arm", "export-stage4", "wire-embedding"}
    joins = stage3_joins(tiers) | {"wire", "stage1", "stage4"}

    def build(name):
        stage = stage_of(name)
        if stage in gpu and name not in joins:
            return task(600, placement="gpu", gpus=1, cores=2, memory_gib=8)
        return task(600, placement="x86_64", cores=10 if stage in heavy and name not in joins else 1)

    rows = {"wire": ("wire[w0]", "wire[w1]"), "stage1": ("stage1[s0]", "stage1[s1]"),
            "stage4": ("stage4[teacher]", "stage4[control]", "stage4[point]")}
    arms = {"stage4[teacher]": dict(kind="teacher"),
            "stage4[control]": dict(kind="uniform", price="price[fp8]", export=("uniform",)),
            "stage4[point]": dict(kind="pact", price="price[bw]", solve="solve[bw.b]", export=("solve[bw.b]",))}
    graph = CampaignGraph.pact(["base", "fit"], "base", build, rows=rows, stage4_arms=arms, mtp=True,
                               wire_embedding=True, stage3=tiers, default_tier="bw",
                               row_parents={f"stage1[s{i}]": ("plan", "capture", f"wire[w{i}]") for i in range(2)})
    run = dag.Reconciler(graph, backend, ledger, tmp_path)  # No slot ceiling: live capacity packs each host.
    together = []
    for _ in range(2 * len(graph.nodes)):
        status = run.reconcile()
        assert not any("concurrency limit" in reason for reason in status.waiting.values())
        running = {n for n, job in status.jobs.items() if job.active}
        together.append(running)
        if "verify" in status.accepted:
            break
        held = {"stage4[teacher]"} if "stage2" not in status.accepted else set()
        backend.jobs.update({status.records[n].submission_id: DONE for n in running - held})
    assert status.accepted.keys() == graph.nodes.keys()
    for group in ({"capture", "capture-mtp", "wire-embedding", "stage4[teacher]", "uniform"},
                  {"wire[w0]", "wire[w1]", "wire-mtp", "stage4[teacher]"},
                  {"stage1[s0]", "stage1[s1]", "wire", "stage4[teacher]"},
                  {"export-arm[base]", "export-stage4[control]", "stage1", "stage4[teacher]"},
                  {"measure[fit]", "stage4[teacher]"},
                  {"price[fp8]", "price[bw]"},
                  {"solve[fp8]", "solve[bw.a]", "solve[bw.b]", "stage4[control]"},
                  {"report[fp8]", "solve[bw]", "export-stage4[point]"},
                  {"report[bw]", "stage4[point]"}):
        assert any(group <= running for running in together), group


def test_infra_retry_cap_survives_ledger_loss_and_sibling_completes(backend, ledger, tmp_path):
    graph = CampaignGraph({"a": replace(ONE, resource_req=ResourceReq(walltime_s=1300)),
                           "b": ONE, "c": replace(ONE, after=("b",))})
    run = dag.Reconciler(graph, backend, ledger, tmp_path, max_retries=1)
    run.reconcile()
    backend.jobs.update({"job-0": TRANSIENT, "job-1": DONE})
    assert run.reconcile().records["a"].attempt == 2
    backend.jobs.update({"job-2": TRANSIENT, "job-3": DONE})
    ledger.close()
    ledger.path.unlink()
    with closing(dag.ControllerLedger(ledger.path)) as fresh:
        status = dag.Reconciler(graph, backend, fresh, tmp_path, max_retries=1).reconcile()
        assert not status.halted and status.jobs["c"] == DONE
        assert fresh.db.execute("SELECT attempt,id,failure FROM attempts WHERE node=? ORDER BY attempt",
                                (graph.bind("a", {}, {}).spec.node_key,)).fetchall() == [
                                    (1, "job-0", "TRANSIENT_INFRA"), (2, "job-2", "TRANSIENT_INFRA")]
        assert len(backend.jobs) == 4


@pytest.mark.parametrize("failure", [FailureClass.RESOURCE_REFUSAL, FailureClass.CONTRACT_FAILURE, FailureClass.UNCLASSIFIED])
def test_stop_before_admitting_any_sibling(failure, backend, ledger, tmp_path):
    graph = CampaignGraph(dict(a=ONE, b=ONE))
    run = dag.Reconciler(graph, backend, ledger, tmp_path, max_concurrent=1)
    run.reconcile()
    backend.jobs["job-0"] = JobStatus(JobState.FAILED, failure)
    result = run.reconcile()
    assert result.halted and result.replan_needed == (failure == FailureClass.RESOURCE_REFUSAL)
    assert run.reconcile().jobs.keys() == {"a"}


def test_reservations_rebuild_before_admission_and_release(backend, ledger, tmp_path):
    def task(size, path="/mnt/shared"):
        return Node(("task",), resource_req=ResourceReq(output_bytes=size, filesystem=path))

    graph = CampaignGraph(dict(a=task(8), b=task(1, "/alias"), c=task(8, "/other")))
    usage = lambda path: dag.DiskUsage(device_id="other" if path == "/other" else "shared", used_bytes=80, total_bytes=100)
    backend.lose_ack = True
    result = dag.Reconciler(graph, backend, ledger, tmp_path, usage=usage).reconcile()
    assert result.jobs.keys() == {"a", "c"} and "ceiling" in result.waiting["b"]
    ledger.close()
    ledger.path.unlink()
    with closing(dag.ControllerLedger(ledger.path)) as fresh:
        run = dag.Reconciler(graph, backend, fresh, tmp_path, usage=usage)
        assert run.reconcile().jobs.keys() == {"a", "c"}
        assert fresh.reserved("shared") == 8
        backend.jobs["job-0"] = DONE
        assert run.reconcile().jobs["b"].state == JobState.PENDING
        assert fresh.reserved("shared") == 1 and fresh.reserved("other") == 8


def test_ledger_refuses_unknown_and_network_mounts(tmp_path, monkeypatch):
    for facts in (None, SimpleNamespace(filesystem="nfs4")):
        monkeypatch.setattr(dag, "find_mount", lambda *a, **kw: facts)
        with pytest.raises(ValueError, match="never NFS"):
            dag.ControllerLedger(tmp_path / "no.db")
    assert not (tmp_path / "no.db").exists()


@pytest.mark.parametrize("size", [-1, True, 2**63])
def test_invalid_byte_requests(size):
    with pytest.raises(ValueError, match="output_bytes"):
        ResourceReq(output_bytes=size)


def test_uncertain_submission_keeps_space_and_slot_until_acknowledged(backend, ledger, tmp_path):
    graph = CampaignGraph(dict(a=Node(("task",), resource_req=ResourceReq(output_bytes=50)), b=ONE))
    run = dag.Reconciler(graph, backend, ledger, tmp_path, max_concurrent=1, usage=lambda _: dag.DiskUsage(device_id="fs", used_bytes=0, total_bytes=100))
    key = graph.bind("a", {}, {}).spec.node_key
    backend.lose_ack = True
    run.reconcile()
    backend.records[key] = SubmissionRecord(key, None)
    backend.jobs.clear()
    assert run.reconcile().jobs == {"a": JobStatus(JobState.UNKNOWN)}
    assert ledger.reserved("fs") == 50 and not backend.jobs
    backend.records[key] = SubmissionRecord(key, SubmissionId("late"))
    backend.jobs["late"] = DONE
    assert run.reconcile().jobs["b"].state == JobState.PENDING
    assert ledger.reserved("fs") == 0


def test_changed_published_receipt_cannot_unlock_consumer(backend, ledger, tmp_path):
    receipt = tmp_path / "evidence"
    graph = CampaignGraph(dict(a=replace(ONE, receipt=str(receipt)), b=replace(ONE, after=("a",))))
    run = dag.Reconciler(graph, backend, ledger, tmp_path)
    run.reconcile()
    receipt.write_text("original")
    backend.jobs["job-0"] = DONE
    first = CampaignGraph({"a": graph.nodes["a"]})
    assert dag.Reconciler(first, backend, ledger, tmp_path).reconcile().jobs["a"] == DONE
    receipt.write_text("modified")
    assert run.reconcile().halted
    assert backend.records.keys() == {graph.bind("a", {}, {}).spec.node_key}


@pytest.mark.parametrize("space", [("", 0, 100), ("disk", -1, 100), ("disk", 1, 0), ("disk", 1, 2**63)])
def test_unverified_capacity_never_reaches_submit(backend, ledger, tmp_path, space):
    graph = CampaignGraph(dict(a=Node(("task",), resource_req=ResourceReq(output_bytes=1))))
    with pytest.raises(ValueError):
        dag.Reconciler(graph, backend, ledger, tmp_path, usage=lambda _: dag.DiskUsage(
            device_id=space[0], used_bytes=space[1], total_bytes=space[2])).reconcile()
    assert not backend.jobs


def test_two_campaigns_rebuild_unresolved_charge_before_new_admission(tmp_path, ledger, backend):
    pins = tmp_path / "domain"
    usage = lambda _: dag.DiskUsage(device_id="storage", used_bytes=80, total_bytes=100)
    first = CampaignGraph(dict(first=replace(ONE, resource_req=ResourceReq(output_bytes=8, exclusive="gb10"))))
    second = CampaignGraph(dict(second=replace(ONE, resource_req=ResourceReq(output_bytes=1))))
    backend.lose_ack = True
    dag.Reconciler(first, backend, ledger, pins, usage=usage).reconcile()
    backend.jobs["job-0"] = JobStatus(JobState.UNKNOWN)
    ledger.close()
    ledger.path.unlink()
    with closing(dag.ControllerLedger(ledger.path)) as fresh:
        run = dag.Reconciler(second, backend, fresh, pins, usage=usage)
        assert "ceiling" in run.reconcile().waiting["second"]
        assert fresh.reserved("storage") == 8
        assert fresh.db.execute("SELECT resource,state FROM attempts").fetchall() == [("gb10", "UNKNOWN")]
        backend.jobs["job-0"] = DONE
        assert run.reconcile().records["second"].submission_id == "job-1"
        assert fresh.reserved("storage") == 1


def test_largest_exact_claim_and_one_more_byte():
    scale = ((1 << 39) + 1) * 4096
    usage = dag.DiskUsage(device_id="pool", used_bytes=80 * scale, total_bytes=100 * scale)
    assert dag.available(usage) == 8 * scale
    assert dag.available(replace(usage, used_bytes=88 * scale + 1)) == -1


def test_alias_vector_and_unknown_lease_survive_missing_native_record(backend, ledger, tmp_path):
    usage = lambda path: dag.DiskUsage(device_id="pool", used_bytes=80, total_bytes=100)
    req = ResourceReq(output_bytes=5, extra_bytes={"/scratch": 3}, exclusive="gb10")
    graph = CampaignGraph(dict(first=replace(ONE, resource_req=req),
                               second=replace(ONE, resource_req=ResourceReq(output_bytes=1))))
    backend.lose_ack = True
    result = dag.Reconciler(graph, backend, ledger, tmp_path, usage=usage).reconcile()
    key = result.records["first"].node_key
    backend.records.clear()
    ledger.close()
    ledger.path.unlink()
    with closing(dag.ControllerLedger(ledger.path)) as db:
        resumed = dag.Reconciler(graph, backend, db, tmp_path, usage=usage).reconcile()
        assert resumed.jobs == {"first": JobStatus(JobState.UNKNOWN)}
        assert resumed.waiting["second"] == "byte ceiling on pool: need 1, available 0"
        assert db.reserved("pool") == 8 and backend.protected == {key}
        assert db.db.execute("SELECT resource,expires FROM attempts").fetchall() == [("gb10", 700)]
    assert len([e for e in backend.events if e[0] == "submit"]) == 1


def test_trial_pin_alone_invalidates_full_join_and_all_descendants():
    from prismaquant.dag_protocol import compute_node_key

    pins = {"trials": "b" * 64, "census": "b" * 64}
    assert compute_node_key("join", "a" * 64, pins) == "d9a18447996dbd1de36a8dbb3586e2088b97aec943798d541a78c32dc2dc8f44"
    graph = CampaignGraph.pact(["uniform", "fit"], "uniform", lambda _: ONE)
    assert set(graph.parents["package"]) == {"plan", "report", "select"}

    def keys(digest):
        bound, accepted = {}, {}
        for name in graph.nodes:
            job = bound[name] = graph.bind(name, bound, accepted)
            refs = {"trials/0": dict(path="/same/fit/trials.json", sha256=digest)} if name == "measure[fit]" else {}
            accepted[name] = job.accepted(refs)
        return {n: job.spec.node_key for n, job in bound.items()}

    original, revised = keys("a" * 64), keys("b" * 64)
    assert {n for n in original if original[n] != revised[n]} == {
        "stage2", "price", "solve", "report", "stage4", "select", "package", "verify"}


def test_25_arm_gate_blocks_solve_then_reuses_eligible_evidence(backend, ledger, tmp_path):
    arms = [f"arm{i}" for i in range(25)]
    graph = CampaignGraph.pact(arms, arms[0], lambda _: ONE, until="solve")
    missing = {"mixed": {"objective": "workload_ms", "errors": ["prefill edge missing"]}}
    run = dag.Reconciler(graph, backend, ledger, tmp_path, gate=lambda n, _: missing if n == "price" else {})
    for _ in graph.nodes:
        status = run.reconcile()
        if status.coverage:
            break
        backend.jobs.update(dict.fromkeys(backend.jobs, DONE))
    assert status.coverage == missing and "solve" not in status.records
    assert {f"measure[{name}]" for name in arms} <= status.accepted.keys()
    assert "stage2" in status.accepted
    prior = set(backend.records)
    decode = dag.Reconciler(graph, backend, ledger, tmp_path, gate=lambda *_: {})
    resumed = decode.reconcile()
    assert set(backend.records) - prior == {resumed.records["solve"].node_key}


def test_owner_blocks_foreign_recovery_before_touching_intents(tmp_path, ledger, backend, monkeypatch):
    pins = tmp_path / "pins"
    graph = CampaignGraph(dict(job=ONE))
    run = dag.Reconciler(graph, backend, ledger, pins)
    run.reconcile()
    intent, = (pins / "intents").glob("*.json")
    before = intent.read_bytes()
    backend.records.clear()
    with closing(dag.ControllerLedger(tmp_path / "other")) as other:
        with pytest.raises(ValueError, match="controller.json"):
            dag.Reconciler(graph, backend, other, pins).reconcile()
    monkeypatch.setattr(dag.socket, "gethostname", lambda: "another-controller")
    with pytest.raises(ValueError, match="controller.json"):
        run.reconcile()
    assert intent.read_bytes() == before and len(backend.jobs) == 1


def test_shared_mount_checked_before_first_publication(ledger, backend, monkeypatch):
    run = dag.Reconciler(CampaignGraph(dict(job=ONE)), backend, ledger, dag.Path("/mnt/shared/absent/pins"))
    monkeypatch.setattr(dag.os.path, "ismount", lambda _: False)
    monkeypatch.setattr(dag.Path, "mkdir", lambda *_a, **_k: pytest.fail("created a local directory"))
    with pytest.raises(ValueError, match="not mounted"):
        run.reconcile()


def test_recovery_charges_original_device_and_verifies_each_pin_once(tmp_path, ledger, backend, monkeypatch):
    from prismaquant.dag_graph import BoundJob
    receipt = tmp_path / "receipt"
    graph = CampaignGraph(dict(job=replace(ONE, receipt=str(receipt), resource_req=ResourceReq(output_bytes=4))))
    run = dag.Reconciler(graph, backend, ledger, tmp_path,
                         usage=lambda _: dag.DiskUsage(device_id="pool", total_bytes=100, used_bytes=0))
    run.reconcile()
    run.usage = lambda _: pytest.fail("recomputed an admitted claim")
    assert run.reconcile().jobs["job"].active and ledger.reserved("pool") == 4
    backend.jobs["job-0"] = DONE
    receipt.write_bytes(b"accepted")
    accepted = run.reconcile().accepted
    with monkeypatch.context() as patch:
        patch.setattr(BoundJob, "verify", lambda *_a, **_k: pytest.fail("read an accepted tree again"))
        assert run.reconcile().accepted == accepted and ledger.reserved("pool") == 0
    receipt.write_bytes(b"tampered")
    assert dag.Reconciler(graph, backend, ledger, tmp_path).reconcile().halted


@pytest.fixture
def fleet(backend):
    backend.capacities = {c.host: c for c in (
        HostCapacity("cpu", "x86_64", "x86_64", 0, 32, 256),
        HostCapacity("discrete", "x86_64-rocm", "x86_64", 1, 8, 64),
        *(HostCapacity(h, "aarch64-cuda", "aarch64", 1, 20, 110, 4, ("gb10",)) for h in ("host_b", "host_a")),
    )}
    return backend


def task(seconds=None, **resources):
    return replace(ONE, resource_req=ResourceReq(estimated_duration_s=seconds, **resources))


@pytest.mark.parametrize("bad", [dict(gpus=1), dict(exclusive="pool"), dict(vram_limit_bytes=1),
                                  dict(per_host={"h": dict(exclusive="h")}), dict(io_preload=1)])
def test_preload_cannot_hold_a_device_or_lease(bad):
    with pytest.raises(ValueError, match="io_preload"):
        ResourceReq.from_dict({"io_preload": True} | bad)


@pytest.mark.parametrize("preload_first", [False, True])
@pytest.mark.parametrize("uma", [False, True])
def test_preloads_share_only_the_free_cores_and_booked_ram(tmp_path, ledger, backend, preload_first, uma):
    cap = HostCapacity("h", "arch-runtime", "arch", 2, 12, 32, exclusive_pools=("gb10",), uma=uma)
    backend.capacities = {"h": cap}
    # The same host envelope leaves 2 GiB on UMA and 10 GiB with discrete VRAM.
    gpu = task(100, gpus=1, cores=10, exclusive="gb10", host_limit_bytes=22 << 30,
               vram_limit_bytes=8 << 30, memory_gib=30 if uma else 22)
    io = task(200 if preload_first else 10, cores=2, memory_gib=2 if uma else 10, placement="cpu", io_preload=True)
    graph = CampaignGraph(dict(gpu=gpu, io=io), root=tmp_path / "objects", prepare=lambda *_: {}, accept=lambda *_: {},
                          store=SimpleNamespace(publish_request=publish_request))
    first = dag.Reconciler(graph, backend, ledger, tmp_path).reconcile()
    assert list(first.records) == (["io", "gpu"] if preload_first else ["gpu", "io"])
    assert first.records["io"].lease is None and first.records["gpu"].lease.hosts == ("h",)
    load = json.loads((tmp_path / "intents" / f"{first.records['io'].node_key}.1.json").read_bytes())["spec"]
    assert load["resource_req"]["io_preload"] is True and "preload_tier" not in load["resource_req"]
    assert [s.resource_req.placement for s in backend.specs] == ["host:h", "host:h"]
    bound = first.bound["gpu"]
    assert json.loads((bound.root / "request-1.json").read_bytes())["limits"] == dict(
        host_limit_bytes=22 << 30, vram_limit_bytes=8 << 30, memory_gib=30 if uma else 22)
    assert dag.Reconciler(graph, backend, ledger, tmp_path).reconcile().records == first.records
    assert backend.protected == {first.records["gpu"].node_key}


def test_gpu_lease_survives_recovery_and_only_shares_with_bounded_preloads(tmp_path, ledger, fleet):
    fleet.capacities = {"host_a": replace(fleet.capacities["host_a"], uma=True, gpus=2)}
    graph = CampaignGraph(dict(gpu=task(gpus=1, exclusive="gb10", cores=16, memory_gib=106)))
    first = dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile()
    record = first.records["gpu"]
    path = tmp_path / "intents" / f"{record.node_key}.1.json"
    spec = json.loads(path.read_bytes())["spec"]
    fields = spec["resource_req"]
    assert {"io_preload", "preload_tier"}.isdisjoint(fields)
    original = namedtuple("ResourceReq", "cores memory_gib gpus walltime_s placement filesystem output_bytes exclusive "
                          "ttl_s extra_bytes nodes eligible_hosts estimated_duration_s per_host host_limit_bytes vram_limit_bytes")
    assert original(**fields).placement == "host:host_a"
    assert asdict(dag._spec(spec))["resource_req"] == fields | {"eligible_hosts": ()}
    other = CampaignGraph(dict(
        compute=task(100), device=task(90, gpus=1), big=task(80, memory_gib=5, io_preload=True),
        wide=task(70, cores=5, io_preload=True), fits=task(60, cores=2, memory_gib=2, io_preload=True),
        extra=task(50, cores=1, memory_gib=3, io_preload=True)))
    run = dag.Reconciler(other, fleet, ledger, tmp_path)
    assert run.reconcile().records.keys() == {"fits"}
    assert run.reconcile().records.keys() == {"fits"}
    fleet.jobs[record.submission_id] = DONE
    assert run.reconcile().records.keys() == other.nodes.keys()


def test_preload_respects_cpu_and_external_leases(tmp_path, ledger, fleet, monkeypatch):
    owners = {"host_b": "e" * 64}
    monkeypatch.setattr(fleet, "lease_owners", lambda: owners, raising=False)
    graph = CampaignGraph(dict(cpu=task(100, exclusive="gb10"), io=task(10, io_preload=True, placement="cuda")))
    run = dag.Reconciler(graph, fleet, ledger, tmp_path)
    assert run.reconcile().waiting == {"io": "host capacity busy"}
    owners.clear()
    assert "io" in run.reconcile().records and fleet.specs[-1].resource_req.placement == "host:host_b"


def test_waiting_pair_reserves_even_a_gpu_host_with_free_cores(tmp_path, ledger, fleet):
    graph = CampaignGraph(dict(
        gpu=task(300, placement="host:host_a", gpus=1, exclusive="gb10"),
        pair=task(200, nodes=2, gpus=1, exclusive="gb10", cores=20),
        io=task(100, placement="host:host_a", io_preload=True)))
    run = dag.Reconciler(graph, fleet, ledger, tmp_path)
    first = run.reconcile()
    assert first.records.keys() == {"gpu"} and first.waiting.keys() == {"io", "pair"}
    fleet.jobs[first.records["gpu"].submission_id] = DONE
    pair = run.reconcile()
    assert pair.records["pair"].lease.hosts == ("host_a", "host_b") and pair.waiting.keys() == {"io"}
    fleet.jobs[pair.records["pair"].submission_id] = DONE
    assert run.reconcile().hosts["io"] == ("host_a",)


def test_measured_tiers_round_trip_and_choose_the_fastest_shared_worker(tmp_path, ledger, fleet):
    tiers = (StorageTier("hdd_nfs", 4, 800, True), StorageTier("local_nvme", 12, 500, False),
             StorageTier("host_pinned", 200, 20, False), StorageTier("rdma_ram_arc", 100, 180, True))
    cap = replace(fleet.capacities["host_b"], storage_tiers=tiers, uma=True)
    assert HostCapacity.from_dict(json.loads(json.dumps(asdict(cap)))) == cap
    assert HostCapacity.from_dict(dict(host="c", platform="arch", arch="arch", gpus=0, cores=1, memory_gib=1)).storage_tiers == ()
    assert [t.name for t in rank_cache_tiers(cap)] == ["rdma_ram_arc", "local_nvme", "hdd_nfs"]
    assert rank_cache_tiers(replace(cap, uma=False)) == (tiers[2], tiers[3], tiers[1], tiers[0])
    fleet.capacities["host_b"] = cap
    del fleet.capacities["cpu"]
    fleet.capacities["host_a"] = replace(fleet.capacities["host_a"], storage_tiers=tiers[:2])
    graph = CampaignGraph(dict(load=task(io_preload=True, placement="cpu", host_limit_bytes=1 << 30)),
                          root=tmp_path / "objects", prepare=lambda *_: {}, accept=lambda *_: {},
                          store=SimpleNamespace(publish_request=publish_request))
    run = dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile()
    spec, = fleet.specs
    assert (spec.resource_req.placement, spec.resource_req.preload_tier) == ("host:host_b", "rdma_ram_arc")
    root = run.bound["load"].root
    assert json.loads((root / "request-1.json").read_bytes())["spec"] == {}
    assert json.loads((root / "request.json").read_bytes())["spec"] == {}
    events = [json.loads(line) for line in (tmp_path / "dag_telemetry.jsonl").read_text().splitlines()]
    assert [e["preload_tier"] for e in events if e["event"] == "dispatched"] == ["rdma_ram_arc"]
    saved = json.loads((tmp_path / "intents" / f"{spec.node_key}.1.json").read_bytes())["spec"]
    assert saved["resource_req"]["io_preload"] and dag._spec(saved).resource_req.preload_tier == "rdma_ram_arc"
    fleet.capacities["host_b"] = replace(cap, storage_tiers=())
    assert dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile().jobs["load"].state == JobState.RUNNING


def test_uma_rejects_a_booking_that_excludes_device_bytes(tmp_path, ledger, fleet):
    fleet.capacities["host_a"] = replace(fleet.capacities["host_a"], uma=True)
    gpu = task(cores=10, gpus=1, placement="host:host_a", exclusive="gb10",
               memory_gib=100, host_limit_bytes=100 << 30, vram_limit_bytes=1)
    with pytest.raises(ValueError, match="insufficient host capacity"):
        dag.Reconciler(CampaignGraph(dict(gpu=gpu)), fleet, ledger, tmp_path).reconcile()
    assert not fleet.specs


@pytest.mark.parametrize("rate", [0, -1, True, float("nan"), float("inf")])
def test_unmeasured_storage_bandwidth_is_invalid(rate):
    with pytest.raises(ValueError, match="bandwidth"):
        StorageTier("path", rate, 1, True)


def test_active_wave_drains_on_the_other_host_and_then_backfills(tmp_path, ledger, fleet):
    a, b = "host_a", "host_b"
    top = "dsv41_pool:L35_40"
    def cut(group, seconds):
        return replace(task(seconds, gpus=1, exclusive="gb10"), after=("forward",), colocate="forward", cache_group=group)

    graph = CampaignGraph(dict(
        active=replace(task(500, gpus=1, placement="host:host_a"), cache_group=top),
        forward=task(20, gpus=1, placement="host:host_b"),
        drift=cut("dsv41_pool:L20_25", 200), aligned=cut(top, 10),
        fresh=replace(task(800, gpus=1, placement="host:host_b"), after=("forward",), cache_group=top)))
    first = dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile()
    fleet.jobs[first.records["forward"].submission_id] = DONE
    run = dag.Reconciler(graph, fleet, ledger, tmp_path)
    next_wave = run.reconcile()
    assert set(next_wave.waiting) == {"drift", "fresh"}
    assert next_wave.hosts["active"] == (a,) and next_wave.records["aligned"].lease.hosts == (b,)
    events = [json.loads(line) for line in (tmp_path / "dag_telemetry.jsonl").read_text().splitlines()]
    assert [(e["node"], e["wave_hit"]) for e in events if e.get("cache_group") == top] == [("active", False), ("aligned", True)]
    fleet.jobs[next_wave.records["aligned"].submission_id] = DONE
    drain = run.reconcile()
    assert drain.waiting.keys() == {"fresh"} and drain.records["drift"].lease.hosts == (b,)
    fleet.jobs[drain.records["drift"].submission_id] = DONE
    assert "fresh" in run.reconcile().records
    fleet.jobs.update(dict.fromkeys(fleet.jobs, DONE))
    assert run.reconcile().accepted.keys() == graph.nodes.keys()


def test_equal_ready_waves_start_together_with_graph_order_as_tie_break(tmp_path, ledger, fleet):
    def cut(wave):
        return replace(task(gpus=1, exclusive="gb10"), cache_group=wave)
    graph = CampaignGraph(dict(one=cut("top"), other=cut("lower"), peer=cut("top"), last=cut("lower")))
    run = dag.Reconciler(graph, fleet, ledger, tmp_path)
    first = run.reconcile()
    assert list(first.records) == ["one", "peer"]
    assert {r.lease.resource_id for r in first.records.values()} == {"host_a", "host_b"}
    fleet.jobs.update(dict.fromkeys(fleet.jobs, DONE))
    assert not run.reconcile().waiting


def test_b2_prefers_the_active_cut_across_three_hosts(tmp_path, ledger, fleet):
    fleet.capacities["host_c"] = replace(fleet.capacities["host_b"], host="host_c")
    nodes = {}
    for h, label, cost in (("a", "L35_40", 500), ("b", "L30_35", 600), ("c", "L35_40", 10)):
        home = f"forward_{h}"
        nodes[home] = task(gpus=1, placement=f"host:host_{h}")
        nodes[f"cut_{h}"] = replace(task(cost, gpus=1, exclusive="gb10"), after=(home,), colocate=home,
                                    cache_group=f"dsv41_pool:{label}")
    run = dag.Reconciler(CampaignGraph(nodes), fleet, ledger, tmp_path)
    start = run.reconcile()
    fleet.jobs[start.records["forward_a"].submission_id] = DONE
    assert run.reconcile().hosts["cut_a"] == ("host_a",)
    for h in "bc":
        fleet.jobs[start.records[f"forward_{h}"].submission_id] = DONE
    run.max_concurrent = 2
    next_wave = run.reconcile()
    assert next_wave.hosts["cut_c"] == ("host_c",) and next_wave.waiting == {"cut_b": "concurrency limit"}
    events = [json.loads(line) for line in (tmp_path / "dag_telemetry.jsonl").read_text().splitlines()]
    assert [e["node"] for e in events if e.get("wave_hit")] == ["cut_c"]


def test_one_local_chain_per_host_even_before_its_child_can_bind(tmp_path, ledger, fleet):
    forward = task(100, placement="host:host_a")
    drain = replace(ONE, after=("first", "gate"), colocate="first")
    graph = CampaignGraph(dict(first=forward, gate=task(10, placement="host:cpu"), second=forward,
                               drain=drain, drop=replace(ONE, after=("second",), colocate="second")))
    run = dag.Reconciler(graph, fleet, ledger, tmp_path)
    first = run.reconcile()
    assert first.records.keys() == {"first", "gate"}
    assert run.reconcile().records == first.records
    fleet.jobs[first.records["first"].submission_id] = DONE
    assert run.reconcile().records == first.records
    fleet.jobs[first.records["gate"].submission_id] = DONE
    drain = run.reconcile()
    assert "second" not in drain.records and drain.hosts["drain"] == ("host_a",)
    fleet.jobs[drain.records["drain"].submission_id] = DONE
    assert run.reconcile().hosts["second"] == ("host_a",)


def test_preload_keeps_local_state_until_drain_without_blocking_the_other_host(tmp_path, ledger, fleet):
    forward = task(100, gpus=1, exclusive="gb10")
    start = replace(forward, after=("first",))
    graph = CampaignGraph(dict(
        first=forward,
        load=replace(task(10, io_preload=True, placement="cpu"), after=("first",)),
        reverse=replace(forward, after=("first", "load"), colocate="first"),
        second=start, third=start,
        drain2=replace(forward, after=("second",), colocate="second"),
        drain3=replace(forward, after=("third",), colocate="third")))
    run = dag.Reconciler(graph, fleet, ledger, tmp_path)
    first = run.reconcile().records["first"]
    fleet.jobs[first.submission_id] = DONE
    warming = run.reconcile()
    assert warming.records.keys() == {"first", "load", "second"}
    assert warming.records["second"].lease.hosts != first.lease.hosts
    fleet.jobs[warming.records["load"].submission_id] = DONE
    drain = dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile()
    assert drain.records["reverse"].lease.hosts == first.lease.hosts and "third" not in drain.records
    fleet.jobs[drain.records["reverse"].submission_id] = DONE
    assert run.reconcile().records["third"].lease.hosts == first.lease.hosts


def test_restarts_restore_only_the_remaining_host_yield_pause(tmp_path, ledger, fleet, monkeypatch):
    graph = CampaignGraph(dict(work=task(gpus=1, placement="host:host_a")))
    now = 1000
    def restart():
        origin = now  # Each new controller has a different monotonic clock.
        monkeypatch.setattr(dag, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now - origin))
        return dag.Reconciler(graph, fleet, ledger, tmp_path, max_retries=0)

    run = restart()
    first = run.reconcile().records["work"]
    fleet.jobs[first.submission_id] = JobStatus(JobState.FAILED, FailureClass.HOST_YIELD)
    assert run.reconcile().retry_after_s == 120
    for now, left in ((1030, 90), (1119, 1)):
        status = restart().reconcile()
        assert status.retry_after_s == left and "yielded" in status.waiting["work"]
        assert len(fleet.specs) == 1
    now = 1120
    assert restart().reconcile().records["work"].previous == (first.submission_id,)


def test_critical_path_then_duration_scarcity_and_graph_order(tmp_path, ledger, fleet):
    graph = CampaignGraph(dict(
        short=task(60), heavy=task(600), narrow=task(600, placement="host:cpu"),
        parent=task(10), left=replace(task(700), after=("parent",)), right=replace(task(5), after=("parent",)),
        join=replace(task(20), after=("left", "right")), tail=task(walltime_s=60),
        tied=task(30), child=replace(task(570), after=("tied",))))
    result = dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile()
    assert list(result.records) == ["parent", "narrow", "heavy", "tied", "short", "tail"]
    assert result.waiting["join"] == "waiting for left"


def test_pack_every_host_and_charge_active_jobs_across_campaigns(tmp_path, ledger, fleet):
    graph = CampaignGraph(dict(
        large=task(900, placement="gpu", gpus=1, memory_gib=60, exclusive="gb10"),
        small=task(600, placement="gpu", gpus=1, memory_gib=12),
        other=task(300, placement="gpu", gpus=1, memory_gib=12),
        overflow=task(60, placement="gpu", gpus=1),
        a=task(50, cores=16, memory_gib=128), b=task(40, cores=8, memory_gib=64),
        c=task(30, cores=8, memory_gib=64)))
    result = dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile()
    assert result.waiting == {"overflow": "host capacity busy"}
    assert [s.resource_req.placement for s in fleet.specs] == [
        "host:host_a", "host:discrete", "host:host_b", "host:cpu", "host:cpu", "host:cpu"]
    fleet.jobs.update({"job-0": JobStatus(JobState.UNKNOWN), "job-1": JobStatus(JobState.PENDING)})
    other = CampaignGraph(dict(gpu=task(gpus=1), cpu=task(placement="host:cpu"),
                               shared=task(placement="host:host_a")))
    run = dag.Reconciler(other, fleet, ledger, tmp_path)
    assert run.reconcile().waiting == dict.fromkeys(other.nodes, "host capacity busy")
    fleet.jobs["job-1"] = DONE
    assert list(run.reconcile().records) == ["gpu"]
    assert fleet.specs[-1].resource_req.placement == "host:discrete"


@pytest.mark.parametrize("state", [JobState.RUNNING, JobState.PENDING, JobState.UNKNOWN])
@pytest.mark.parametrize("limits,reason", [({}, "host capacity busy"),
    ({"max_concurrent": 1}, "concurrency limit"),
    ({"max_concurrent_per_placement": {"cuda": 1}}, "concurrency limit on cuda")])
def test_cross_campaign_waits_only_for_live_attempts(tmp_path, ledger, fleet, state, limits, reason):
    first = CampaignGraph(dict(pair=task(placement="cuda", nodes=2, gpus=1)))
    record = dag.Reconciler(first, fleet, ledger, tmp_path).reconcile().records["pair"]
    fleet.jobs[record.submission_id] = JobStatus(state)
    other = CampaignGraph(dict(single=task(placement="cuda", gpus=1)))
    run = dag.Reconciler(other, fleet, ledger, tmp_path, **limits)
    status = run.reconcile()
    assert status.waiting == {"single": reason} and not status.records
    assert status.waiting_for_lease is (state != JobState.UNKNOWN)
    if state != JobState.UNKNOWN:
        fleet.jobs[record.submission_id] = DONE
        assert run.reconcile().records["single"].submission_id != record.submission_id


@pytest.mark.parametrize("unknown_owner", [False, True])
def test_external_lease_wait_excludes_unknown_owners(tmp_path, ledger, fleet, monkeypatch, unknown_owner):
    owner = "f" * 64
    if unknown_owner:
        first = CampaignGraph(dict(first=task(placement="host:host_b")))
        record = dag.Reconciler(first, fleet, ledger, tmp_path).reconcile().records["first"]
        fleet.jobs[record.submission_id] = JobStatus(JobState.UNKNOWN)
        owner = record.node_key
    owners = {"host_a": owner}
    monkeypatch.setattr(fleet, "lease_owners", lambda: owners, raising=False)
    other = CampaignGraph(dict(work=task(placement="host:host_a", gpus=1)))
    run = dag.Reconciler(other, fleet, ledger, tmp_path)
    status = run.reconcile()
    assert status.waiting == {"work": "host capacity busy"} and not status.records
    assert status.waiting_for_lease is not unknown_owner
    owners.clear()
    assert run.reconcile().records["work"].submission_id


@pytest.mark.parametrize("cores,memory", [(1, 100), (15, 1)])
def test_bin_limits_and_late_bound_placement_cap(tmp_path, ledger, fleet, cores, memory):
    node = task(placement="cuda", cores=cores, memory_gib=memory)
    graph = CampaignGraph(dict(a=node, b=node, c=node))
    run = dag.Reconciler(graph, fleet, ledger, tmp_path, max_concurrent_per_placement={"cuda": 1})
    assert list(run.reconcile().records) == ["a"]
    assert run.reconcile().waiting["b"] == "concurrency limit on cuda"
    status = dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile()
    assert status.waiting == {"c": "host capacity busy"}
    assert [s.resource_req.placement for s in fleet.specs] == ["host:host_a", "host:host_b"]


@pytest.mark.parametrize("pooled", [False, True])
def test_large_spark_job_reserves_a_host_until_smaller_jobs_finish(tmp_path, ledger, fleet, pooled):
    hosts = ("host_a", "host_b")
    small = task(10, placement="cuda", memory_gib=30)
    for_host = {} if pooled else {h: dict(exclusive=h) for h in hosts}
    large = task(100, placement="cuda", gpus=1, memory_gib=60, exclusive="gb10" if pooled else None, per_host=for_host)
    graph = CampaignGraph(dict(a=task(300, placement="host:host_a", memory_gib=30),
                               b=task(300, placement="host:host_b", memory_gib=30), large=large, small=small))
    run = dag.Reconciler(graph, fleet, ledger, tmp_path)
    first = run.reconcile()
    assert set(first.waiting) == {"large"} and fleet.specs[-1].resource_req.placement == "host:host_b"
    fleet.jobs[first.records["a"].submission_id] = DONE
    assert run.reconcile().records["large"].lease.leased_hosts == ("host_a",)


def test_reserve_draining_pair_but_backfill_unrelated_hosts(tmp_path, ledger, fleet):
    start = CampaignGraph(dict(first=task(placement="host:host_a")))
    dag.Reconciler(start, fleet, ledger, tmp_path).reconcile()
    pair = task(900, gpus=1, nodes=2, exclusive="gb10")
    graph = CampaignGraph(dict(pair=pair, short=task(30, placement="cuda", gpus=1),
                               gpu=task(20, placement="gpu", gpus=1), cpu=task(10)))
    run = dag.Reconciler(graph, fleet, ledger, tmp_path)
    result = run.reconcile()
    assert result.waiting == {"pair": "exclusive resource busy", "short": "host capacity busy"}
    assert [s.resource_req.placement for s in fleet.specs] == ["host:host_a", "host:discrete", "host:cpu"]
    fleet.jobs["job-0"] = DONE
    record = run.reconcile().records["pair"]
    assert record.lease.hosts == ("host_a", "host_b")
    assert ledger.db.execute("SELECT resource FROM attempts WHERE node=?", (record.node_key,)).fetchone() == ("host_a,host_b",)
    path = tmp_path / "intents" / f"{record.node_key}.1.json"
    intent = json.loads(path.read_bytes())
    assert intent["lease"]["hosts"] == intent["chosen_hosts"] == ["host_a", "host_b"]
    assert run.reconcile().records["pair"] == record
    for field in ("eligible_hosts", "estimated_duration_s"):
        del intent["spec"]["resource_req"][field]
    del intent["lease"]["hosts"], intent["chosen_hosts"], intent["placement"]
    intent["spec"]["resource_req"]["placement"] = "portable"
    path.write_text(json.dumps(intent))
    assert dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile().records["pair"] == record
    assert fleet.protected == {record.node_key}
    fleet.jobs[record.submission_id] = DONE
    assert run.reconcile().jobs["short"].state == JobState.PENDING and not fleet.protected


def test_legacy_unpinned_charge_and_explicit_producer_subset(tmp_path, ledger, fleet):
    fleet.capacities, capacities = {}, fleet.capacities
    graph = CampaignGraph(dict(old=task(placement="cuda", gpus=1)))
    dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile()
    fleet.capacities = capacities
    restricted = task(90, placement="gpu", eligible_hosts=("host_a",), gpus=1)
    graph = CampaignGraph(dict(restricted=restricted, free=task(60, placement="cuda", gpus=1)))
    status = dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile()
    assert status.waiting == {"restricted": "host capacity busy"}
    assert fleet.specs[-1].resource_req.placement == "host:host_b"


@pytest.mark.parametrize("shares", [2, 4])
def test_multi_node_gpu_assignment_uses_one_share_count(tmp_path, ledger, fleet, shares):
    fleet.capacities["host_b"] = replace(fleet.capacities["host_b"], shares_per_gpu=shares)
    graph = CampaignGraph(dict(pair=task(placement="gpu", nodes=2, gpus=1)))
    run = dag.Reconciler(graph, fleet, ledger, tmp_path)
    if shares == 4:
        assert "pair" in run.reconcile().records
        spec, = fleet.specs
        assert spec.resource_req.placement == "host:host_a,host_b"
    else:
        with pytest.raises(ValueError, match="insufficient host capacity"):
            run.reconcile()
        assert not fleet.specs


def test_free_gpus_in_two_cohorts_cannot_form_a_pair(tmp_path, ledger, fleet):
    fleet.capacities["discrete-b"] = replace(fleet.capacities["discrete"], host="discrete-b")
    first = CampaignGraph(dict(a=task(placement="host:discrete", gpus=1),
                               b=task(placement="host:host_a", gpus=1)))
    records = dag.Reconciler(first, fleet, ledger, tmp_path).reconcile().records
    pair = CampaignGraph(dict(pair=task(placement="gpu", nodes=2, gpus=1)))
    run = dag.Reconciler(pair, fleet, ledger, tmp_path)
    assert run.reconcile().waiting == {"pair": "host capacity busy"}
    fleet.jobs[records["b"].submission_id] = DONE
    assert "pair" in run.reconcile().records
    assert fleet.specs[-1].resource_req.placement == "host:host_a,host_b"


def test_reserve_partly_used_host_that_fits_a_shared_pair(tmp_path, ledger, fleet):
    fleet.capacities["host_c"] = replace(fleet.capacities["host_a"], host="host_c")
    first = CampaignGraph({h: task(placement=f"host:{h}", cores=20 if h != "host_c" else 1)
                           for h in ("host_a", "host_b", "host_c")})
    records = dag.Reconciler(first, fleet, ledger, tmp_path).reconcile().records
    other = CampaignGraph(dict(pair=task(900, placement="cuda", nodes=2, gpus=1),
                               backfill=task(60, placement="host:host_c", gpus=1)))
    run = dag.Reconciler(other, fleet, ledger, tmp_path)
    status = run.reconcile()
    assert status.waiting == dict.fromkeys(other.nodes, "host capacity busy") and not status.records
    fleet.jobs[records["host_a"].submission_id] = DONE
    assert "pair" in run.reconcile().records
    assert fleet.specs[-1].resource_req.placement == "host:host_a,host_c"


@pytest.mark.parametrize("resources", [
    dict(memory_gib=1024), dict(cores=33), dict(gpus=2), dict(eligible_hosts=("host_a", "missing")),
    dict(nodes=2, exclusive="gb10", eligible_hosts=("host_a",)),
])
def test_impossible_requests_fail_before_any_submission(tmp_path, ledger, fleet, resources):
    graph = CampaignGraph(dict(valid=ONE, impossible=task(**resources)))
    with pytest.raises(ValueError, match="capacity|eligible_hosts|no worker"):
        dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile()
    assert not fleet.specs


@pytest.mark.parametrize("resources", [dict(placement="rocm", exclusive="celestia", gpus=1),
    dict(placement="x86_64", exclusive="dl380g10"), dict(placement="host:celestia,sparky", nodes=2)])
def test_reconciler_refuses_unsupported_lease_or_multi_host_pin(tmp_path, ledger, fleet, resources):
    for host, source in (("celestia", "discrete"), ("sparky", "host_a"), ("dl380g10", "cpu")):
        fleet.capacities[host] = replace(fleet.capacities[source], host=host, host_only=host == "celestia")
    graph = CampaignGraph(dict(work=task(**resources)))
    with pytest.raises(ValueError, match="no worker"):
        dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile()
    assert not fleet.specs


def test_recovery_rejects_non_string_chosen_host(tmp_path, ledger, fleet):
    graph = CampaignGraph(dict(work=task(placement="host:host_a")))
    run = dag.Reconciler(graph, fleet, ledger, tmp_path)
    record = run.reconcile().records["work"]
    path = tmp_path / "intents" / f"{record.node_key}.1.json"
    intent = json.loads(path.read_bytes()) | {"chosen_hosts": [["host_a"]]}
    path.write_text(json.dumps(intent))
    with pytest.raises(ValueError, match="chosen_hosts must be a non-empty string"):
        run.reconcile()


def publish_request(root, request, digest):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "request.json"
    if not path.exists():
        path.write_bytes(dag.codec.encoded(request))
    assert sha256(path.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("abandon", [False, True])
def test_attempt_request_and_key_survive_retry_on_another_producer(tmp_path, ledger, fleet, abandon):
    def bind(request, hosts):
        request["spec"]["producer"], = hosts
        return request

    def verify(bound, record, accept, *, install):
        assert bound.request["spec"] == {"producer": "host_b"}
        assert bound.digest == sha256((bound.root / "request-2.json").read_bytes()).hexdigest()
        return {}

    root = tmp_path / "objects"
    node = replace(task(gpus=1, eligible_hosts=("host_a", "host_b")), bind_host=bind)
    graph = CampaignGraph(dict(wire=node), root=root, prepare=lambda *_: {}, accept=lambda *_: {},
                          store=SimpleNamespace(verify=verify, publish_request=publish_request))
    key = graph.bind("wire", {}, {}).spec.node_key
    run = dag.Reconciler(graph, fleet, ledger, tmp_path)
    first = run.reconcile()
    assert first.bound["wire"].request["spec"] == {}
    original = (root / key / "request-1.json").read_bytes()
    busy = CampaignGraph(dict(blocker=task(placement="host:host_a", gpus=1)))
    fleet.jobs["job-0"] = TRANSIENT
    dag.Reconciler(busy, fleet, ledger, tmp_path).reconcile()
    retry = run.reconcile().records["wire"]
    assert retry.node_key == key and retry.previous == ("job-0",)
    for number, host in enumerate(("host_a", "host_b"), 1):
        path = root / key / f"request-{number}.json"
        intent = json.loads((tmp_path / "intents" / f"{key}.{number}.json").read_bytes())
        assert intent["chosen_hosts"] == [host] and intent["spec"]["resource_req"]["placement"] == f"host:{host}"
        assert json.loads(path.read_bytes())["spec"] == {"producer": host}
        assert intent["spec"]["argv"][-3:] == [str(path), sha256(path.read_bytes()).hexdigest(), str(number)]
        assert path.stat().st_mode & 0o222 == 0
    assert (root / key / "request-1.json").read_bytes() == original
    assert json.loads((root / key / "request.json").read_bytes()) == first.bound["wire"].request
    restarted = dag.Reconciler(graph, fleet, ledger, tmp_path)
    if abandon:
        fleet.jobs[retry.submission_id] = JobStatus(JobState.UNKNOWN)
        saved = dict(key=key, id=retry.submission_id, attempt=2, state="UNKNOWN")
        assert restarted.abandon("wire", saved, root).failure == FailureClass.UNCLASSIFIED
        assert run.reconcile().halted
    else:
        fleet.jobs[retry.submission_id] = DONE
        assert restarted.reconcile().accepted["wire"]["@result"] == {"sha256": key}
        assert run.reconcile().jobs["wire"] == DONE
    path.chmod(0o600)
    path.write_bytes(original)
    with pytest.raises(ValueError, match="digest"):
        run.reconcile()


@pytest.mark.parametrize("blocked", ["storage", "drain", "wrong producer"])
def test_reservation_scope_and_untrusted_lease(tmp_path, ledger, fleet, monkeypatch, blocked):
    def acquire(pool, owner, ttl):
        if blocked == "wrong producer":
            return ExclusiveLease("host_b", owner, ttl)
        raise BlockingIOError

    monkeypatch.setattr(fleet, "acquire_exclusive_lease", acquire)
    hosts = ("host_a",) if blocked == "wrong producer" else ()
    graph = CampaignGraph(dict(drain=task(600, exclusive="gb10", eligible_hosts=hosts, output_bytes=10),
                               first=task(40, placement="cuda", gpus=1), second=task(30, placement="cuda", gpus=1)))
    run = dag.Reconciler(graph, fleet, ledger, tmp_path, usage=lambda _: dag.DiskUsage(
        device_id="fs", used_bytes=80 if blocked == "storage" else 0, total_bytes=100))
    if blocked == "wrong producer":
        with pytest.raises(ValueError, match="outside eligible"):
            run.reconcile()
        assert not fleet.specs
    elif blocked == "storage":
        assert run.reconcile().waiting == {"drain": "byte ceiling on fs: need 10, available 8"}
        assert [s.resource_req.placement for s in fleet.specs] == ["host:host_a", "host:host_b"]
    else:
        assert run.reconcile().waiting == {"drain": "exclusive resource busy", "second": "host capacity busy"}
        assert [s.resource_req.placement for s in fleet.specs] == ["host:host_b"]


def test_interrupted_before_native_submit_can_rebind_after_proven_absence(tmp_path, ledger, fleet, monkeypatch):
    def interrupt(spec, *, after):
        assert dag.Path(spec.argv[-3]).is_file()
        raise InterruptedError

    node = replace(task(placement="cuda"), bind_host=lambda request, hosts: request | {"producer": hosts[0]})
    graph = CampaignGraph(dict(work=node), root=tmp_path / "objects", prepare=lambda *_: {},
                          accept=lambda *_: {}, store=SimpleNamespace(publish_request=publish_request))
    path = graph.bind("work", {}, {}).root / "request-1.json"
    with monkeypatch.context() as patch:
        patch.setattr(fleet, "submit", interrupt)
        with pytest.raises(InterruptedError):
            dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile()
    assert json.loads(path.read_bytes())["producer"] == "host_a"
    del fleet.capacities["host_a"]
    record = dag.Reconciler(graph, fleet, ledger, tmp_path).reconcile().records["work"]
    assert record.attempt == 1 and json.loads(path.read_bytes())["producer"] == "host_b"


def test_expand_refuses_unsealed_changed_conflicting_or_unreachable_work():
    accepted = {"panel": {"@result": {"sha256": "a" * 64}}}
    graph = lambda extra: CampaignGraph({"panel": Node()}, expansion=("panel", lambda receipt: extra))
    gated = graph({"price": Node(any_after=("panel",))})
    assert gated.expand(accepted) == ("price",)
    mixed = CampaignGraph({"panel": Node(), "peer": Node()}, expansion=("panel", lambda _: {"price": Node(any_after=("panel", "peer"))}))
    with pytest.raises(ValueError, match="bypasses"):
        mixed.expand(accepted)
    g = graph({"solve": Node(after=("price",)), "price": Node(after=("panel",))})
    with pytest.raises(ValueError, match="unaccepted"):
        g.expand({})
    assert g.expand(accepted) == ("price", "solve")
    assert not g.expand(accepted)
    assert list(dict(g.walk(accepted))) == ["panel", "price", "solve"]
    assert list(dict(g.walk({}))) == ["panel"]
    with pytest.raises(ValueError, match="changed"):
        g.expand({"panel": {"@result": {"sha256": "b" * 64}}})
    for extra in ({}, {"panel": Node()}, {"other": Node()}, {"bad": Node(after=("missing",))},
                  {"a": Node(after=("b",)), "b": Node(after=("a",))}):
        g = graph(extra)
        with pytest.raises(ValueError):
            g.expand(accepted)
        assert g.parents == {"panel": ()} and list(g.nodes) == ["panel"]
