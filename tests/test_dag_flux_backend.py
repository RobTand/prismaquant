"""Exercise native launch and recovery files with no live broker. One CPU, fixtures under 64 MiB."""

from dataclasses import replace
import json
import subprocess

import pytest

from prismaquant import dag_flux_backend as adapter, flux_jobs as flux
from prismaquant.dag_protocol import ExclusiveLease, FailureClass, JobSpec, JobState, LeasePool, ResourceReq, eligible_hosts_for
from prismaquant.dag_graph import CampaignGraph, Node
from prismaquant.dag_reconciler import ControllerLedger, Reconciler


TASK = JobSpec("a" * 64, ("echo", "two words", "'quoted'", "$(echo x)", ""))


@pytest.fixture
def native(tmp_path, monkeypatch):
    checkout = tmp_path / "source"
    source = {"checkout": str(checkout), "commit": "c" * 40, "tree": "d" * 40}
    profile = {"profile": flux._PROFILE, "uri": "local:///test", "broker_starttime": "42"}
    calls = []

    def broker(args, **kwargs):
        if args == ["getattr", "broker.starttime"]:
            return subprocess.CompletedProcess(args, 0, "42", "")
        assert args[0] == "submit"
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, str(100 + len(calls)), "")

    monkeypatch.setattr(flux, "_SHARED_ROOT", tmp_path)
    monkeypatch.setattr(flux, "_source_identity", lambda root: source)
    monkeypatch.setattr(flux, "_profile_identity", lambda resources: profile)
    monkeypatch.setattr(flux, "_instance_uri", lambda: profile["uri"])
    monkeypatch.setattr(flux, "_flux_run", broker)
    return adapter.FluxBackend(checkout, tmp_path / "records"), calls


@pytest.mark.parametrize("status,code", [("succeeded", 0), ("failed", 1), ("unknown", None)])
def test_worker_preflight_checks_native_result_without_a_lease(native, monkeypatch, status, code):
    backend, calls = native
    monkeypatch.setattr(adapter, "_fv1e", lambda *_: pytest.fail("touched a drain"))

    def collect(job, *, wait):
        assert wait
        (job.record_dir / "stdout").write_text("sparky /arm/python\n")
        (job.record_dir / "stderr").write_text("worker error" if code else "")
        return flux.ExecutionResult(status, job.job_id, job.record_dir, code)

    monkeypatch.setattr(flux, "collect_job", collect)
    argv = ("/arm/python", "-I", "-B", "launcher", "run", "--check-worker", "host")
    if status == "succeeded":
        assert backend.check_worker("sparky", argv) == "sparky /arm/python"
    else:
        with pytest.raises(ValueError, match="sparky"):
            backend.check_worker("sparky", argv)
    args, = calls
    assert args[1] == "--env=-*" and "--requires=host:sparky" in args and "--env=OMP_NUM_THREADS=1" in args
    assert "--resources-shape=slot/[core=1;memory=2]" in args and tuple(args[-len(argv):]) == argv
    assert not backend.attempts() and not backend.leases.exists()


def test_idempotent_native_submission_afterok_and_recovery_file(native):
    backend, calls = native
    first = backend.submit(TASK, after=())
    path = backend.records / TASK.node_key / "1"
    receipt = path / "submission.json"
    receipt.write_text(json.dumps(json.loads(receipt.read_bytes()) | {"state": "unknown", "job_id": None}))
    restarted = adapter.FluxBackend(backend.checkout, backend.records)
    assert restarted.reconcile(TASK.node_key) == restarted.submit(TASK, after=()) == first
    child = JobSpec("b" * 64, ("worker",), after_keys=(TASK.node_key,))
    restarted.submit(child, after=(first.submission_id,))
    assert len(calls) == 2 and "--dependency=afterok:101" in calls[1]
    assert json.loads((path / "launch.json").read_bytes())["record_dir"] == str(path)
    with pytest.raises(ValueError, match="dependencies"):
        restarted.submit(replace(child, node_key="c" * 64), after=())


def test_final_cgroup_peak_belongs_to_this_job_host_and_attempt(native):
    backend, _ = native
    record = backend.submit(TASK, after=())
    path = backend.records / TASK.node_key / "1/scratch.json"
    sample = dict(job_id="101", host="dl380g10", memory_peak_bytes=123)
    path.write_text(json.dumps(sample))
    assert backend.final_cgroup_peak(record, "dl380g10") == 123
    with pytest.raises(ValueError, match="foreign memory attempt"):
        backend.final_cgroup_peak(replace(record, previous=("earlier",)), "dl380g10")
    for change in (dict(host="sparky"), dict(job_id="102")):
        path.write_text(json.dumps(sample | change))
        with pytest.raises(ValueError, match="foreign memory observation"):
            backend.final_cgroup_peak(record, "dl380g10")


def test_unknown_never_resubmits_even_on_restart(native, monkeypatch):
    backend, calls = native

    def disconnect(args, **kwargs):
        directory = backend.records / TASK.node_key / "1"
        assert json.loads((directory / "submission.json").read_bytes())["state"] == "unknown"
        calls.append(args)
        raise subprocess.TimeoutExpired("submit", 30)

    monkeypatch.setattr(flux, "_flux_run", disconnect)
    assert backend.submit(TASK, after=()).submission_id is None
    restarted = adapter.FluxBackend(backend.checkout, backend.records)
    assert restarted.submit(TASK, after=()).submission_id is None
    with pytest.raises(ValueError, match="infrastructure"):
        restarted.submit(replace(TASK, attempt=2), after=())
    assert len(calls) == 1


def test_retry_uses_new_directory_and_keeps_old_attempt(native, monkeypatch):
    backend, _ = native
    task = replace(TASK, argv=("native-task", "--worker", "plan"))
    first = backend.submit(task, after=())
    result = flux.ExecutionResult("failed", "101", backend.records / TASK.node_key / "1", 75)
    monkeypatch.setattr(flux, "collect_job", lambda saved, wait: result)
    (result.record_dir / "failure.json").write_text(json.dumps(
        adapter.failure_record(result.record_dir, "101", "plan", 75, FailureClass.TRANSIENT_INFRA)))
    second = backend.submit(replace(task, attempt=2), after=())
    assert second.previous == (first.submission_id,)
    assert backend.reconcile(TASK.node_key) == second
    assert (result.record_dir / "jobid").read_text().strip() == "101"
    assert (result.record_dir.parent / "2/jobid").read_text().strip() == "102"
    assert backend.poll([second.submission_id])[second.submission_id].state == JobState.UNKNOWN
    result = replace(result, job_id="102", record_dir=result.record_dir.parent / "2", payload_exit=2)
    assert backend.poll([second.submission_id])[second.submission_id].failure == FailureClass.UNCLASSIFIED
    result = replace(result, query_error="unverified cleanup")
    assert backend.poll([second.submission_id])[second.submission_id].state == JobState.UNKNOWN


def test_owned_drain_expiry_cannot_release_a_live_job_or_a_foreign_drain(native, spark):
    backend, calls = native
    drains = spark.drains
    lease = backend.acquire_exclusive_lease("sparky", TASK.node_key, 5)
    assert drains["sparky"].startswith("pq-") and lease.expires_at == 15
    with pytest.raises(BlockingIOError):
        backend.acquire_exclusive_lease("sparky", "b" * 64, 1)
    backend.submit(replace(TASK, resource_req=ResourceReq(exclusive="sparky", memory_gib=80, gpus=1)), after=())
    assert "--requires=host:sparky" in calls[0] and any("gpu=4" in arg for arg in calls[0])
    spark.now = 100
    backend.reclaim_expired_leases()
    assert "sparky" in drains
    spark.exit = 0
    backend.reclaim_expired_leases()
    assert drains == {}
    backend.acquire_exclusive_lease("sparky", "b" * 64, 2)
    drains["sparky"] = "someone-else"
    backend.acquire_exclusive_lease("sparklina", "c" * 64, 2)
    spark.now += 3
    backend.reclaim_expired_leases()
    assert drains == {"sparky": "someone-else"}


@pytest.mark.parametrize("failure", list(FailureClass))
def test_typed_refusal_requires_exact_native_result_and_attempt(native, monkeypatch, failure):
    backend, _ = native
    spec = replace(TASK, argv=("native-task", "--worker", "plan"))
    sid = backend.submit(spec, after=()).submission_id
    directory = backend.records / TASK.node_key / "1"
    file = directory / "failure.json"
    result = flux.ExecutionResult("failed", "101", directory, 2)
    monkeypatch.setattr(flux, "collect_job", lambda saved, wait: result)
    doc = dict(schema="prismaquant.pact_failure.v1", job_id=101, attempt=1, node_key=TASK.node_key,
               operation="plan", payload_exit=2, failure=str(failure))
    file.write_text(json.dumps(doc))
    assert backend.poll([sid])[sid].failure == failure
    for change in [dict(attempt=2), dict(operation="price"), dict(payload_exit=3), dict(job_id=102),
                   dict(node_key="b" * 64), dict(failure="bogus")]:
        file.write_text(json.dumps(doc | change))
        assert backend.poll([sid])[sid].failure == FailureClass.UNCLASSIFIED
    file.write_text(json.dumps(doc))
    result = replace(result, status="succeeded", payload_exit=0)
    assert backend.poll([sid])[sid].state == JobState.UNKNOWN


def test_reused_key_with_changed_command_or_checkout_is_refused(native, monkeypatch):
    backend, calls = native
    backend.submit(TASK, after=())
    with pytest.raises(ValueError, match="execution differs"):
        backend.submit(replace(TASK, argv=("unexpected",)), after=())
    monkeypatch.setattr(flux, "_source_identity", lambda root: {"checkout": "different"})
    with pytest.raises(ValueError, match="saved source"):
        adapter.FluxBackend(backend.checkout, backend.records).reconcile(TASK.node_key)
    assert len(calls) == 1


def test_cli_resume_rebuilds_lease_and_collects_without_relaunch(native, tmp_path, monkeypatch, capsys):
    from contextlib import closing
    import sqlite3

    backend, calls = native
    backend.clock = lambda: 40
    reason = []

    def fxe(host, *args):
        if args[:3] == ("resource", "drain", "0"):
            reason.append(args[-1])
        if args == ("resource", "undrain", "0"):
            reason.clear()
        return reason[0] if reason and args[-1] == "{reason}" else ""

    monkeypatch.setattr(adapter, "_fv1e", fxe)
    graph = CampaignGraph(dict(prepare=Node(("task",), resource_req=ResourceReq(exclusive="gb10", ttl_s=20))))
    def resume(path, adapter):
        with closing(ControllerLedger(path)) as db:
            return Reconciler(graph, adapter, db, backend.records / "pins").reconcile()
    assert resume(tmp_path / "old", backend).jobs["prepare"].state == JobState.PENDING
    assert len(reason) == 1 and "--requires=host:sparky" in calls[0]
    live = flux.ExecutionResult("running", "101", backend.records / graph.bind("prepare", {}, {}).spec.node_key / "1")
    monkeypatch.setattr(flux, "collect_job", lambda saved, wait: live)
    fresh = tmp_path / "old"
    fresh.unlink()
    resumed = adapter.FluxBackend(backend.checkout, backend.records, clock=lambda: 100)
    assert resume(fresh, resumed).jobs["prepare"].state == JobState.RUNNING
    with closing(sqlite3.connect(fresh)) as reader:
        assert reader.execute("SELECT resource,expires,state FROM attempts").fetchall() == [("sparky", 60, "RUNNING")]
    live = replace(live, status="succeeded", payload_exit=0)
    assert resume(fresh, resumed).jobs["prepare"].state == JobState.SUCCEEDED
    assert not reason and len(calls) == 1


def test_cli_waits_for_empty_host_then_recovers_lost_ack_in_one_call(native, tmp_path, monkeypatch):
    from contextlib import closing

    backend, calls = native
    backend.clock = lambda: 50
    graph = CampaignGraph(dict(prepare=Node(("task",), resource_req=ResourceReq(exclusive="gb10"))))
    drains = {"sparky": "foreign"}
    ticks = []

    def fxe(host, *args):
        if args[:3] == ("resource", "drain", "0"):
            assert host == "sparklina"
            drains[host] = args[-1]
        if args == ("resource", "undrain", "0"):
            del drains[host]
        if args[0] == "jobs":
            return "" if ticks else "still draining"
        return drains.get(host, "")

    def advance(_):
        ticks.append(len(calls))
        assert len(ticks) <= 2

    submit = backend.submit

    def lose_ack(spec, *, after):
        submit(spec, after=after)
        raise TimeoutError

    monkeypatch.setattr(adapter, "_fv1e", fxe)
    monkeypatch.setattr(backend, "submit", lose_ack)
    monkeypatch.setattr(flux, "collect_job", lambda saved, wait: flux.ExecutionResult(
        "succeeded", saved.job_id, saved.record_dir, payload_exit=0))
    with closing(ControllerLedger(tmp_path / "ledger")) as db:
        run = Reconciler(graph, backend, db, backend.records / "pins")
        assert run.reconcile().waiting_for_lease
        advance(0)
        assert run.reconcile().jobs["prepare"].state == JobState.UNKNOWN
        advance(1)
        assert run.reconcile().jobs["prepare"].state == JobState.SUCCEEDED
    assert ticks == [0, 1] and drains == {"sparky": "foreign"}
    assert len(calls) == 1 and "--requires=host:sparklina" in calls[0]


@pytest.fixture
def spark(native, monkeypatch):
    from types import SimpleNamespace

    backend, _ = native
    state = SimpleNamespace(now=10, drains={}, jobs={}, exit=None)
    backend.clock = lambda: state.now

    def fxe(host, *args):
        if args == ("resource", "drain", "-no", "{reason}"):
            return state.drains.get(host, "")
        if args == ("resource", "undrain", "0"):
            del state.drains[host]
        elif args[:3] == ("resource", "drain", "0"):
            assert host not in state.drains
            state.drains[host] = args[-1]
        else:
            assert args in (("jobs", "-no", "{id}"), ("jobs", "--filter=running", "-no", "{id}"))
            return "\n".join(job for job, phase in state.jobs.items()
                             if "--filter=running" not in args or phase in ("RUN", "CLEANUP"))
        return ""

    def collect(saved, *, wait=False):
        status = "running" if state.exit is None else "succeeded" if state.exit == 0 else "failed"
        return flux.ExecutionResult(status, saved.job_id, saved.record_dir, state.exit)

    monkeypatch.setattr(adapter, "_fv1e", fxe)
    monkeypatch.setattr(flux, "collect_job", collect)
    return state


EXCLUSIVE = replace(TASK, argv=("task", "--worker", "plan"), resource_req=ResourceReq(exclusive="sparky", ttl_s=5, memory_gib=80, gpus=1))


def test_retry_drain_survives_previous_failure_across_restart(native, spark):
    backend, calls = native
    first = backend.submit(EXCLUSIVE, after=())
    directory = backend.records / TASK.node_key / "1"
    (directory / "failure.json").write_text(json.dumps(
        adapter.failure_record(directory, "101", "plan", 75, FailureClass.TRANSIENT_INFRA)))
    spark.exit = 75
    backend.reclaim_expired_leases()
    assert not spark.drains
    spark.now += 1
    spark.jobs["other"] = "RUN"
    retry = replace(EXCLUSIVE, attempt=2)
    with pytest.raises(BlockingIOError):
        backend.submit(retry, after=())
    assert not spark.drains and len(calls) == 1
    restarted = adapter.FluxBackend(backend.checkout, backend.records, clock=backend.clock)
    spark.now += 1
    restarted.reclaim_expired_leases()
    assert not spark.drains
    spark.jobs.clear()
    second = restarted.submit(retry, after=())
    assert second.previous == (first.submission_id,) and len(calls) == 2
    spark.exit = 0
    restarted.reclaim_expired_leases()
    assert not spark.drains


def test_pending_jobs_do_not_block_a_drained_rank_after_cleanup(native, spark):
    backend, calls = native
    spark.jobs.update(queued="SCHED", finishing="CLEANUP")
    with pytest.raises(BlockingIOError):
        backend.submit(EXCLUSIVE, after=())
    assert not calls
    del spark.jobs["finishing"]
    backend.submit(EXCLUSIVE, after=())
    assert "--requires=host:sparky" in calls[0] and "sparky" in spark.drains


def test_shared_lease_cleanup_does_not_admit_another_checkout(native, spark, monkeypatch):
    backend, _ = native
    backend.submit(EXCLUSIVE, after=())
    monkeypatch.setattr(flux, "_source_identity", lambda root: {"checkout": str(root), "commit": "e" * 40})
    other = adapter.FluxBackend(backend.checkout.with_name("other"), backend.records, clock=backend.clock)
    with pytest.raises(ValueError, match="saved source"):
        other.reconcile(TASK.node_key)
    spark.now += 10
    other.reclaim_expired_leases()
    assert "sparky" in spark.drains
    spark.exit = 0
    other.reclaim_expired_leases()
    assert not spark.drains


@pytest.mark.parametrize("code", [1, 2, 75, 137, 142, 143, -9, -14, -15, None])
def test_unclassified_native_failure_never_proves_a_retry_or_resource_refusal(native, monkeypatch, code):
    backend, _ = native
    sid = backend.submit(TASK, after=()).submission_id
    monkeypatch.setattr(flux, "collect_job", lambda saved, wait: flux.ExecutionResult(
        "failed", saved.job_id, saved.record_dir, code))
    assert backend.poll([sid])[sid].failure == FailureClass.UNCLASSIFIED


def test_foreign_active_intent_is_charged_but_never_adopted(native, spark, tmp_path, monkeypatch):
    from contextlib import closing
    from prismaquant.dag_protocol import DiskUsage

    backend, calls = native
    pins = backend.records / "pins"
    usage = lambda _: DiskUsage(device_id="shared", used_bytes=80, total_bytes=100)
    foreign = CampaignGraph(dict(original=Node(("worker",), resource_req=ResourceReq(
        output_bytes=8, exclusive="sparky", ttl_s=5))))
    with closing(ControllerLedger(tmp_path / "original")) as db:
        original = Reconciler(foreign, backend, db, pins, usage=usage).reconcile().records["original"]
    key = original.node_key
    monkeypatch.setattr(flux, "_source_identity", lambda root: dict(checkout=str(root), commit="e" * 40, tree="f" * 40))
    other = adapter.FluxBackend(backend.checkout.with_name("other"), backend.records, clock=backend.clock)
    local = CampaignGraph(dict(next=Node(("next",), resource_req=ResourceReq(output_bytes=1))))
    spark.now += 10
    (tmp_path / "original").unlink()
    with closing(ControllerLedger(tmp_path / "original")) as db:
        run = Reconciler(local, other, db, pins, usage=usage)
        assert "ceiling" in run.reconcile().waiting["next"]
        assert db.reserved("shared") == 8 and "sparky" in spark.drains
        assert db.db.execute("SELECT node,resource,state FROM attempts").fetchall() == [(key, "sparky", "RUNNING")]
        refused = Reconciler(foreign, other, db, pins, usage=usage).reconcile().jobs["original"]
        assert refused.failure == FailureClass.CONTRACT_FAILURE and "saved source" in refused.detail
        assert len(calls) == 1 and not (pins / f"{key}.1.json").exists()
        spark.exit = 0
        assert run.reconcile().jobs["next"].state == JobState.PENDING
        assert db.reserved("shared") == 1 and not spark.drains and len(calls) == 2


@pytest.mark.parametrize("busy", [True, False])
def test_pool_skips_busy_or_unreachable_host_and_renews_same_drain(native, spark, monkeypatch, busy):
    backend, _ = native
    invoke = adapter._fv1e

    def fxe(host, *args):
        if host == "sparky":
            if not busy:
                raise subprocess.TimeoutExpired("fxe", 30)
            if args[0] == "jobs":
                return "active"
        return invoke(host, *args)

    monkeypatch.setattr(adapter, "_fv1e", fxe)
    backend.acquire_exclusive_lease("gb10", TASK.node_key, 5)
    reason = spark.drains["sparklina"]
    spark.now += 4
    backend.acquire_exclusive_lease("gb10", TASK.node_key, 5)
    spark.now += 2
    backend.reclaim_expired_leases()
    assert spark.drains == {"sparklina": reason}
    assert backend._owned_lease(TASK.node_key, 0).expires_at == 19
    spark.now = 20
    backend.reclaim_expired_leases()
    assert not spark.drains


def test_interrupted_directory_before_submission_is_recoverable(native):
    backend, calls = native
    directory = backend.records / TASK.node_key / "1"
    directory.mkdir(parents=True)
    assert backend.reconcile(TASK.node_key) is None and not backend.attempts()
    (directory / "launch.json").write_bytes(b"interrupted")
    assert backend.submit(TASK, after=()).submission_id.endswith("/101")
    assert len(calls) == 1 and backend.attempts() == {(TASK.node_key, 1)}


@pytest.mark.parametrize("status,code", [("failed", 137), ("canceled", None), ("failed", 142)])
def test_terminal_without_failure_record_releases_drain_and_bytes(native, spark, tmp_path, monkeypatch, status, code):
    from contextlib import closing
    from prismaquant.dag_protocol import DiskUsage
    backend, calls = native
    graph = CampaignGraph(dict(task=Node(TASK.argv, resource_req=replace(EXCLUSIVE.resource_req, output_bytes=7))))
    with closing(ControllerLedger(tmp_path / "ledger")) as ledger:
        run = Reconciler(graph, backend, ledger, backend.records / "pins",
                         usage=lambda _: DiskUsage(device_id="shared", total_bytes=100, used_bytes=0))
        run.reconcile()
        assert ledger.reserved("shared") == 7 and spark.drains
        monkeypatch.setattr(flux, "collect_job", lambda saved, wait: flux.ExecutionResult(
            status, saved.job_id, saved.record_dir, code))
        assert run.reconcile().jobs["task"].failure == FailureClass.UNCLASSIFIED
        assert run.reconcile().halted and not spark.drains and ledger.reserved("shared") == 0 and len(calls) == 1


@pytest.mark.parametrize("placement", ["x86_64", "x86_64-rocm", "rocm"])
def test_discrete_wire_uses_native_host_lock_and_single_grant(native, placement):
    backend, calls = native
    req = ResourceReq(placement=placement, gpus=1, memory_gib=40)
    host, = adapter.worker_hosts(req)
    assert host not in flux._HOSTS and adapter.WORKER_ARCH[host] == "x86_64"
    task = replace(TASK, resource_req=req, operation="wire")
    record = backend.submit(task, after=())
    backend.validate_record(task, record, ())
    args, = calls
    assert f"--requires=host:{host}" in args
    assert "--resources-shape=slot/[core=1;memory=40;gpu=1]" in args
    assert args[-len(TASK.argv)-3:-len(TASK.argv)] == ["/usr/bin/flock", "--no-fork", f"/tmp/{host}_gpu.lock"]


@pytest.mark.parametrize("placement", ["portable", "aarch64-cuda", "cuda", "gb10", "unified-memory"])
def test_gpu_pool_excludes_storage_and_preserves_native_constraints(native, placement):
    backend, calls = native
    req = ResourceReq(placement=placement, gpus=1)
    workers = adapter.worker_hosts(req)
    assert len(workers) == 2 and all(adapter.WORKER_ARCH[h] == "aarch64" for h in workers)
    backend.submit(replace(TASK, resource_req=req, operation="measure"), after=())
    args, = calls
    constraint = next(a for a in args if a.startswith("--requires="))
    assert constraint.endswith(" & " + (placement if placement in {"gb10", "unified-memory"} else "aarch64"))
    assert "--resources-shape=slot/[core=1;memory=1;gpu=4]" in args


def test_cpu_only_worker_cannot_take_a_device_or_a_gpu_lease(native):
    backend, calls = native
    storage, = adapter.worker_hosts(ResourceReq(placement="x86_64"))
    assert storage in adapter.worker_hosts(ResourceReq())
    for req in (ResourceReq(placement=f"host:{storage}", gpus=1), ResourceReq(gpus=2),
                ResourceReq(placement="unavailable", gpus=1)):
        with pytest.raises(ValueError, match="no worker|physical device"):
            backend.submit(replace(TASK, resource_req=req), after=())
    with pytest.raises(ValueError, match="no worker"):
        adapter.worker_hosts(ResourceReq(placement="rocm", exclusive="gb10", gpus=1))
    assert not calls


def test_capacity_inventory_and_override(native):
    backend, calls = native
    hosts = backend.host_capacity()
    assert {h: (c.platform, c.gpus, c.shares_per_gpu, c.cores, c.memory_gib, c.exclusive_pools)
            for h, c in hosts.items()} == {
        "dl380g10": ("x86_64", 0, 1, 40, 128, ()), "celestia": ("x86_64-rocm", 1, 1, 6, 24, ()),
        "sparky": ("aarch64-cuda", 1, 4, 10, 108, ("gb10",)),
        "sparklina": ("aarch64-cuda", 1, 4, 10, 108, ("gb10",))}
    for change in (dict(arch="x86_64"), dict(host=""), dict(gpus=True), dict(cores=0), dict(memory_gib=-1),
                   dict(shares_per_gpu=False), dict(exclusive_pools=("x", "x")), dict(exclusive_pools=("",))):
        with pytest.raises(ValueError):
            replace(hosts["sparky"], **change)
    del hosts["sparky"]
    limited = adapter.FluxBackend(backend.checkout, backend.records, host_capacities=hosts)
    assert "sparky" in backend.host_capacity()
    with pytest.raises(ValueError, match="no worker"):
        limited.submit(replace(TASK, resource_req=PAIR), after=())
    for change in (dict(nodes=True), dict(nodes=3), dict(placement="host:sparky"), dict(exclusive=None)):
        with pytest.raises(ValueError):
            adapter.worker_hosts(replace(PAIR, **change))
    assert not calls and not backend.leases.exists()


PAIR = ResourceReq(gpus=1, exclusive="gb10", nodes=2, cores=5, memory_gib=60)


def test_pair_stops_before_second_host_when_first_is_busy(native, spark, monkeypatch):
    backend, _ = native
    spark.drains["sparklina"] = "other owner"
    invoke = adapter._fv1e

    def fxe(host, *args):
        assert host == "sparklina"
        return invoke(host, *args)

    monkeypatch.setattr(adapter, "_fv1e", fxe)
    monkeypatch.setattr(adapter, "publish_staged_json", lambda *_: pytest.fail("wrote a lease"))
    with pytest.raises(BlockingIOError, match="exclusive lease unavailable"):
        backend.acquire_exclusive_lease(PAIR.exclusive, TASK.node_key, 5)
    assert not (backend.leases / "sparky.json").exists()
    assert spark.drains == {"sparklina": "other owner"}


def test_lease_pool_refuses_invalid_width_or_inventory(native, monkeypatch):
    backend, _ = native
    for pool, count in (("gb10", 0), ("gb10", True), ("", 2), (None, 2)):
        with pytest.raises(ValueError):
            LeasePool(pool, count)
    hosts = backend.host_capacity()
    limited = adapter.FluxBackend(backend.checkout, backend.records, host_capacities={"sparklina": hosts["sparklina"]})
    monkeypatch.setattr(adapter, "_fv1e", lambda *_: pytest.fail("touched a drain"))
    with pytest.raises(ValueError, match="too few hosts"):
        limited.acquire_exclusive_lease(LeasePool("gb10", 2), TASK.node_key, 5)
    assert not limited.leases.exists()


@pytest.mark.parametrize("placement,host,gpus", [("rocm", "celestia", 1), ("x86_64", "dl380g10", 0)])
def test_host_without_exclusive_pool_cannot_get_or_recover_a_lease(native, monkeypatch, placement, host, gpus):
    backend, calls = native
    monkeypatch.setattr(adapter, "_fv1e", lambda *_: pytest.fail("touched a drain"))
    req = ResourceReq(placement=placement, exclusive=host, gpus=gpus)
    with pytest.raises(ValueError, match="no worker"):
        backend.submit(replace(TASK, resource_req=req), after=())
    with pytest.raises(ValueError, match="too few hosts"):
        backend.acquire_exclusive_lease(host, TASK.node_key, 5)
    backend.leases.mkdir(parents=True)
    (backend.leases / f"{host}.json").write_text(json.dumps(dict(
        resource_id=host, owner=TASK.node_key, expires_at=100, prior_attempts=0)))
    with pytest.raises(ValueError, match="invalid lease host"):
        backend.lease_owners()
    assert not calls


def test_lease_recovery_sorts_host_names_before_file_suffix(native):
    backend, _ = native
    backend.leases.mkdir(parents=True)
    hosts = ("gpu", "gpu-1")
    spark = backend.host_capacity()["sparky"]
    backend = adapter.FluxBackend(backend.checkout, backend.records, host_capacities={
        h: replace(spark, host=h) for h in hosts})
    for host in reversed(hosts):
        (backend.leases / f"{host}.json").write_text(json.dumps(dict(
            resource_id=host, owner=TASK.node_key, expires_at=100, prior_attempts=0, count=2)))
    assert backend._owned_lease(TASK.node_key, 0) == ExclusiveLease("gpu,gpu-1", TASK.node_key, 100)


@pytest.mark.parametrize("invalid", ["a", ["a"], ("",), (1,), ("a/b",), ("a,b",)])
def test_lease_pool_requires_a_tuple_of_host_names(invalid):
    with pytest.raises(ValueError, match="host"):
        LeasePool("gb10", 1, invalid)


def test_exclusive_lease_refuses_a_string_roster():
    with pytest.raises(ValueError, match="invalid exclusive host roster"):
        ExclusiveLease("a", TASK.node_key, 100, hosts="a")


@pytest.mark.parametrize("busy", ["file", "foreign", "running", "raced"])
def test_pair_rolls_back_only_its_own_drains(native, spark, monkeypatch, busy):
    backend, calls = native
    if busy == "file":
        backend.acquire_exclusive_lease("sparky", "b" * 64, 5)
    if busy == "foreign":
        spark.drains["sparky"] = "other owner"
    before = spark.drains.copy()
    files = {p: p.read_bytes() for p in backend.leases.glob("*.json")}
    invoke = adapter._fv1e
    released = []

    def fxe(host, *args):
        if args[1] == "undrain":
            released.append(host)
        if host == "sparky" and args[0] == "jobs" and (busy == "running" or busy == "raced" and host in spark.drains):
            return "busy"
        return invoke(host, *args)

    monkeypatch.setattr(adapter, "_fv1e", fxe)
    with pytest.raises(BlockingIOError, match="exclusive lease unavailable"):
        backend.submit(replace(TASK, resource_req=PAIR), after=())
    assert "sparklina" in released and spark.drains == before and not calls
    assert {p: p.read_bytes() for p in backend.leases.glob("*.json")} == files


def test_pair_renewal_recovery_and_expiry(native, spark):
    backend, _ = native
    acquire = backend.acquire_exclusive_lease
    lease = acquire("gb10", TASK.node_key, 5, count=2)
    assert lease.resource_id == "sparklina,sparky" and lease.leased_hosts == ("sparklina", "sparky")
    original = spark.drains.copy()
    spark.now = 14
    acquire("gb10", TASK.node_key, 6, count=2)
    spark.now = 16
    backend.reclaim_expired_leases()
    assert spark.drains == original and set(original) == {"sparky", "sparklina"}
    assert [json.loads(p.read_bytes())["expires_at"] for p in backend.leases.glob("*.json")] == [20, 20]
    spark.now = 21
    backend.reclaim_expired_leases()
    assert not spark.drains and not list(backend.leases.glob("*.json"))


def test_pair_recovers_first_host_left_by_interrupted_acquisition(native, spark, monkeypatch):
    backend, _ = native
    invoke = adapter._fv1e
    fail = True
    operations = []

    def fxe(host, *args):
        if args[:3] in (("resource", "undrain", "0"), ("resource", "drain", "0")):
            operations.append((host, args[1]))
        if fail and (host == "sparky" or args == ("resource", "undrain", "0")):
            raise subprocess.TimeoutExpired("fxe", 30)
        return invoke(host, *args)

    monkeypatch.setattr(adapter, "_fv1e", fxe)
    acquire = backend.acquire_exclusive_lease
    with pytest.raises(BlockingIOError, match="unavailable"):
        acquire(PAIR.exclusive, TASK.node_key, 5)
    assert set(spark.drains) == {"sparklina"} and backend.reconcile(TASK.node_key) is None
    assert [p.name for p in backend.leases.glob("*.json")] == ["sparklina.json"]
    with pytest.raises(BlockingIOError, match="orphaned partial"):
        acquire(PAIR.exclusive, TASK.node_key, 5)
    fail = False
    operations.clear()
    assert acquire(PAIR.exclusive, TASK.node_key, 5).leased_hosts == ("sparklina", "sparky")
    assert operations == [("sparklina", "undrain"), ("sparklina", "drain"), ("sparky", "drain")]


def test_pair_partial_release_defers_controller_retry(native, spark, monkeypatch, tmp_path):
    from contextlib import closing

    backend, calls = native
    invoke = adapter._fv1e
    fail = True

    def fxe(host, *args):
        if fail and host == "sparklina" and args == ("resource", "undrain", "0"):
            raise subprocess.TimeoutExpired("fxe", 30)
        return invoke(host, *args)

    monkeypatch.setattr(adapter, "_fv1e", fxe)
    graph = CampaignGraph(dict(measure=Node(EXCLUSIVE.argv, resource_req=PAIR)))
    with closing(ControllerLedger(tmp_path / "ledger")) as db:
        run = Reconciler(graph, backend, db, backend.records / "pins")
        first = run.reconcile().records["measure"]
        key = first.node_key
        assert backend.accounting_record(key) == first
        directory = backend.records / key / "1"
        (directory / "failure.json").write_text(json.dumps(
            adapter.failure_record(directory, "101", "plan", 75, FailureClass.TRANSIENT_INFRA)))
        spark.exit = 75
        prior = backend.accounting_record(key)
        backend.reclaim_expired_leases()
        assert set(spark.drains) == {"sparklina"}
        assert backend.accounting_record(key) == replace(prior, lease=None)
        spark.exit = None
        with pytest.raises(ValueError, match="partial or conflicting"):
            backend.acquire_exclusive_lease(PAIR.exclusive, key, 5)
        assert set(spark.drains) == {"sparklina"}
        spark.exit = 75
        status = run.reconcile()
        assert status.waiting_for_lease and status.jobs["measure"].failure == FailureClass.TRANSIENT_INFRA
        assert len(calls) == 1 and [p.name for p in backend.leases.glob("*.json")] == ["sparklina.json"]
        fail = False
        second = run.reconcile().records["measure"]
        assert second.attempt == 2 and second.previous == (first.submission_id,)
        assert second.lease.leased_hosts == ("sparklina", "sparky") and len(calls) == 2


@pytest.mark.parametrize("mixed", [False, True])
def test_pair_reclaims_expired_partial_groups(native, spark, mixed):
    backend, _ = native
    backend.acquire_exclusive_lease(PAIR.exclusive, TASK.node_key, 5)
    second = backend.leases / "sparky.json"
    if mixed:
        lease = json.loads(second.read_bytes()) | {"prior_attempts": 1}
        second.write_text(json.dumps(lease))
        spark.drains["sparky"] = backend._reason(adapter._DrainLease(**lease))
    else:
        second.unlink()
        del spark.drains["sparky"]
    spark.now = 16
    backend.reclaim_expired_leases()
    assert not spark.drains and not list(backend.leases.glob("*.json"))


def test_pair_survives_controller_restart_and_releases_on_terminal(native, spark, tmp_path):
    from contextlib import closing

    backend, calls = native
    graph = CampaignGraph(dict(measure=Node(TASK.argv, resource_req=PAIR)))
    with closing(ControllerLedger(tmp_path / "ledger")) as db:
        run = Reconciler(graph, backend, db, backend.records / "pins")
        record = run.reconcile().records["measure"]
        assert record.lease.leased_hosts == ("sparklina", "sparky")
        args, = calls
        assert "--requires=host:sparklina,sparky" in args
        assert "--resources-shape=node=2/socket/numanode/slot/[core=5;memory=60;gpu=4]" in args
        assert "-N" not in args and "-n" not in args
        spark.now += 1000
        fresh = adapter.FluxBackend(backend.checkout, backend.records, clock=backend.clock)
        run = Reconciler(graph, fresh, db, backend.records / "pins")
        assert run.reconcile().jobs["measure"].state == JobState.RUNNING
        assert fresh.reconcile(record.node_key) == record and len(spark.drains) == 2
        spark.exit = 0
        assert run.reconcile().jobs["measure"].state == JobState.SUCCEEDED
    assert not spark.drains and not list(backend.leases.glob("*.json")) and len(calls) == 1


@pytest.mark.parametrize("invalid", ["sparky", b"host", ["sparky"], ("",), ("a", "a"), (1,), (" a",)])
def test_strict_producer_roster(invalid):
    with pytest.raises(ValueError, match="eligible_hosts"):
        ResourceReq(eligible_hosts=invalid)


@pytest.mark.parametrize("invalid", [True, 0, -1, 1.5, "1"])
def test_strict_duration(invalid):
    with pytest.raises(ValueError, match="estimated_duration_s"):
        ResourceReq(estimated_duration_s=invalid)


def test_worker_policy_and_scheduler_agree(native):
    backend, _ = native
    capacities = backend.host_capacity()
    pair = ("sparklina", "sparky")
    for placement, gpus, hosts in (
        ("portable", 0, ("dl380g10", *pair)), ("portable", 1, pair), ("gpu", 1, ("celestia", *pair)),
        ("x86_64", 0, ("dl380g10",)), ("x86_64", 1, ("celestia",)), ("rocm", 0, ("celestia",)),
        ("aarch64", 0, pair), ("cuda", 1, pair), ("host:sparky,sparklina", 1, pair),
    ):
        req = ResourceReq(placement=placement, gpus=gpus)
        assert eligible_hosts_for(req, capacities) == hosts
        assert tuple(sorted(adapter.worker_hosts(req, capacities))) == hosts
    req = ResourceReq(placement="gpu", gpus=1, eligible_hosts=("celestia", "sparky"))
    assert adapter.worker_hosts(req) == ("celestia", "sparky")
    with pytest.raises(ValueError, match="capacity"):
        eligible_hosts_for(replace(req, memory_gib=37), capacities)


@pytest.mark.parametrize("host", ["dl380g10", "celestia", "sparky"])
def test_concrete_launch_validates_on_restart(native, host):
    backend, calls = native
    req = ResourceReq(placement="host:" + host, gpus=int(host != "dl380g10"))
    spec = replace(TASK, resource_req=req)
    record = backend.submit(spec, after=())
    restarted = adapter.FluxBackend(backend.checkout, backend.records)
    restarted.validate_record(spec, record, ())
    assert restarted.submit(spec, after=()) == record
    args, = calls
    assert f"--requires=host:{host}" in args
    if host == "sparky":
        with pytest.raises(ValueError, match="exclusive"):
            backend.submit(replace(TASK, node_key="b" * 64, resource_req=replace(req, memory_gib=37)), after=())


def test_drain_cannot_take_a_busy_or_disallowed_producer(native, spark, tmp_path):
    from contextlib import closing

    backend, calls = native
    pins = backend.records / "pins"
    nodes = dict(shared=Node(TASK.argv, resource_req=ResourceReq(placement="host:sparky", walltime_s=900)),
                 drain=Node(TASK.argv, resource_req=ResourceReq(exclusive="gb10", eligible_hosts=("sparklina",))))
    with closing(ControllerLedger(tmp_path / "db")) as db:
        run = Reconciler(CampaignGraph(nodes), backend, db, pins)
        lease = run.reconcile().records["drain"].lease
        assert lease.leased_hosts == ("sparklina",) and set(spark.drains) == {"sparklina"}
        assert "--requires=host:sparklina" in calls[1]
        assert run.reconcile().jobs["drain"].state == JobState.RUNNING
        spark.exit = 0
        assert run.reconcile().jobs["drain"].state == JobState.SUCCEEDED
        assert not spark.drains
        backend.acquire_exclusive_lease("sparky", TASK.node_key, 10)
        other = CampaignGraph(dict(other=Node(TASK.argv, resource_req=ResourceReq(placement="cuda"))))
        Reconciler(other, backend, db, pins).reconcile()
        assert "--requires=host:sparklina" in calls[2]


@pytest.mark.parametrize("placement", ["cuda", "gpu"])
def test_shared_pair_pins_both_hosts_without_a_drain(native, tmp_path, monkeypatch, placement):
    from contextlib import closing

    backend, calls = native
    monkeypatch.setattr(adapter, "_fv1e", lambda *_: pytest.fail("drained a shared host"))
    shared = ResourceReq(nodes=2, gpus=1, placement=placement)
    capacities = backend.host_capacity()
    assert eligible_hosts_for(shared, capacities) == ("sparklina", "sparky")
    assert set(adapter.worker_hosts(shared, capacities)) == {"sparklina", "sparky"}
    graph = CampaignGraph(dict(pair=Node(TASK.argv, resource_req=shared)))
    with closing(ControllerLedger(tmp_path / "db")) as db:
        status = Reconciler(graph, backend, db, backend.records / "pins").reconcile()
    assert status.records["pair"].lease is None
    args, = calls
    assert "--requires=host:sparklina,sparky" in args
    assert "--resources-shape=node=2/socket/numanode/slot/[core=1;memory=1;gpu=4]" in args
