"""Exercise native launch and recovery files with no live broker. One CPU, fixtures under 64 MiB."""

from dataclasses import replace
import json
import shlex
import subprocess

import pytest

from prismaquant import dag_flux_backend as adapter, flux_jobs as flux
from prismaquant.dag_protocol import FailureClass, JobSpec, JobState, ResourceReq
from prismaquant.pact_campaign_reconcile import campaign_graph, main


TASK = JobSpec("a" * 64, ("echo", "two words", "'quoted'", "$(echo x)", ""))
SCHEMA = "prismaquant.campaign_dag.v1"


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
    first = backend.submit(TASK, after=())
    result = flux.ExecutionResult("failed", "101", backend.records / TASK.node_key / "1", 75)
    monkeypatch.setattr(flux, "collect_job", lambda saved, wait: result)
    second = backend.submit(replace(TASK, attempt=2), after=())
    assert second.previous == (first.submission_id,)
    assert backend.reconcile(TASK.node_key) == second
    assert (result.record_dir / "jobid").read_text().strip() == "101"
    assert (result.record_dir.parent / "2/jobid").read_text().strip() == "102"
    for code, failure in [(137, FailureClass.RESOURCE_REFUSAL), (2, FailureClass.CONTRACT_FAILURE)]:
        result = replace(result, payload_exit=code)
        assert backend.poll([second.submission_id])[second.submission_id].failure == failure
    result = replace(result, query_error="unverified cleanup")
    assert backend.poll([second.submission_id])[second.submission_id].state == JobState.UNKNOWN


@pytest.mark.parametrize("host", ["void", "mac"])
def test_proxy_renders_one_shell_safe_command(native, host):
    backend, calls = native
    backend.submit(replace(TASK, resource_req=ResourceReq(placement=f"host:{host}")), after=())
    assert "--requires=host:dl380g10" in calls[0]
    assert calls[0][-7:-1] == ["/usr/bin/ssh", "-T", "-o", "BatchMode=yes", "--", host]
    assert shlex.split(calls[0][-1]) == list(TASK.argv)


def test_owned_drain_expiry_cannot_release_a_live_job_or_a_foreign_drain(native, monkeypatch):
    backend, calls = native
    now, drains = [10], {}
    backend.clock = lambda: now[0]

    def fxe(host, *args):
        if args == ("resource", "drain", "-no", "{reason}"):
            return drains.get(host, "")
        if args == ("resource", "undrain", "0"):
            del drains[host]
        elif args[:3] == ("resource", "drain", "0"):
            assert host not in drains
            drains[host] = args[-1]
        else:
            assert args == ("jobs", "-no", "{id}")
        return ""

    monkeypatch.setattr(adapter, "_fv1e", fxe)
    lease = backend.acquire_exclusive_lease("sparky", TASK.node_key, 5)
    assert drains["sparky"].startswith("pq-") and lease.expires_at == 15
    with pytest.raises(BlockingIOError):
        backend.acquire_exclusive_lease("sparky", "b" * 64, 1)
    backend.submit(replace(TASK, resource_req=ResourceReq(exclusive="sparky", memory_gib=80, gpus=4)), after=())
    assert "--requires=host:sparky" in calls[0]
    now[0] = 100
    result = flux.ExecutionResult("running", "101", backend.records / TASK.node_key / "1")
    monkeypatch.setattr(flux, "collect_job", lambda saved, wait: result)
    backend.reclaim_expired_leases()
    assert "sparky" in drains
    result = replace(result, status="succeeded", payload_exit=0)
    backend.reclaim_expired_leases()
    assert drains == {}
    backend.acquire_exclusive_lease("sparky", "b" * 64, 2)
    drains["sparky"] = "someone-else"
    backend.acquire_exclusive_lease("sparklina", "c" * 64, 2)
    now[0] += 3
    backend.reclaim_expired_leases()
    assert drains == {"sparky": "someone-else"}


def test_cli_plan_and_filtered_dry_run_have_no_side_effects(tmp_path, capsys, monkeypatch):
    manifest = tmp_path / "campaign.json"
    manifest.write_text(json.dumps(dict(schema=SCHEMA, nodes=dict(
        prep=dict(argv=["prepare"]), stage2=dict(argv=["capture"], after=["prep"])))))
    monkeypatch.setattr(adapter, "FluxBackend", lambda *args: pytest.fail("opened backend"))
    assert main(["plan", str(manifest)]) == 0
    assert "prep <- -" in capsys.readouterr().out
    assert main(["reconcile", str(manifest), "--only-stage", "stage2", "--dry-run",
                 "--records", str(tmp_path / "records"), "--ledger", str(tmp_path / "db")]) == 0
    output = capsys.readouterr().out
    assert "stage2 <- prep" in output and "prep <-" not in output
    assert list(tmp_path.iterdir()) == [manifest]


def test_cli_pact_templates_and_explicit_overrides(tmp_path):
    stages = {name: dict(argv=[name, "{arm}"]) for name in (
        "export-arm", "stage2", "join-canary", "live-embedding-residency", "mixed-placements",
        "join-stage2-all", "price", "solve", "report", "stage4", "select", "package")}
    for name in ("join-canary", "join-stage2-all"):
        stages[name]["receipt"] = str(tmp_path / "{name}/protocol.json")
    stages["export-arm"]["resource_req"] = dict(output_bytes=25)
    stages["stage2[full]"] = dict(argv=["special"])
    graph = campaign_graph(schema=SCHEMA, arms=["base", "full"], canary="base", stages=stages)
    assert graph.specs["stage2[base]"].argv == ("stage2", "base")
    assert graph.specs["stage2[full]"].argv == ("special",)
    assert graph.receipts["join-canary"] != graph.receipts["join-stage2-all"]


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
    manifest = tmp_path / "job.json"
    manifest.write_text(json.dumps(dict(schema=SCHEMA, nodes=dict(
        prepare=dict(argv=["task"], resource_req=dict(exclusive="gb10", ttl_s=20))))))
    common = [str(manifest), "--records", str(backend.records), "--ledger"]
    assert main(["reconcile", "--once", *common, str(tmp_path / "old")], backend=backend) == 0
    assert len(reason) == 1 and "--requires=host:sparky" in calls[0]
    live = flux.ExecutionResult("running", "101", backend.records)
    monkeypatch.setattr(flux, "collect_job", lambda saved, wait: live)
    fresh = tmp_path / "fresh"
    resumed = adapter.FluxBackend(backend.checkout, backend.records, clock=lambda: 100)
    assert main(["reconcile", "--once", *common, str(fresh)], backend=resumed) == 0
    with closing(sqlite3.connect(fresh)) as reader:
        assert reader.execute("SELECT resource,expires,state FROM attempts").fetchall() == [("sparky", 60, "RUNNING")]
    assert main(["status", *common, str(fresh)], backend=resumed) == 0
    assert "RUNNING attempt=1 id=" in capsys.readouterr().out
    live = replace(live, status="succeeded", payload_exit=0)
    assert main(["reconcile", *common, str(fresh)], backend=resumed) == 0
    assert not reason and len(calls) == 1


def test_cli_waits_for_empty_host_then_recovers_lost_ack_in_one_call(native, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from prismaquant import pact_campaign_reconcile as cli

    backend, calls = native
    backend.clock = lambda: 50
    manifest = tmp_path / "pool.json"
    manifest.write_text(json.dumps(dict(schema=SCHEMA, nodes=dict(
        prepare=dict(argv=["task"], resource_req=dict(exclusive="gb10"))))))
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
    monkeypatch.setattr(cli, "time", SimpleNamespace(sleep=advance))
    monkeypatch.setattr(flux, "collect_job", lambda saved, wait: flux.ExecutionResult(
        "succeeded", saved.job_id, saved.record_dir, payload_exit=0))
    assert main(["reconcile", str(manifest), "--ledger", str(tmp_path / "ledger"),
                 "--records", str(backend.records)], backend=backend) == 0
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
            assert args[0] == "jobs"
            return "\n".join(job for job, phase in state.jobs.items()
                             if "--filter=running" not in args or phase in ("RUN", "CLEANUP"))
        return ""

    def collect(saved, *, wait=False):
        status = "running" if state.exit is None else "succeeded" if state.exit == 0 else "failed"
        return flux.ExecutionResult(status, saved.job_id, saved.record_dir, state.exit)

    monkeypatch.setattr(adapter, "_fv1e", fxe)
    monkeypatch.setattr(flux, "collect_job", collect)
    monkeypatch.setattr(flux, "cancel_job", collect)
    return state


EXCLUSIVE = replace(TASK, resource_req=ResourceReq(exclusive="sparky", ttl_s=5, memory_gib=80, gpus=4))


def test_retry_drain_survives_previous_failure_across_restart(native, spark):
    backend, calls = native
    first = backend.submit(EXCLUSIVE, after=())
    spark.exit = 75
    backend.reclaim_expired_leases()
    assert not spark.drains
    spark.now += 1
    spark.jobs["other"] = "RUN"
    retry = replace(EXCLUSIVE, attempt=2)
    with pytest.raises(BlockingIOError):
        backend.submit(retry, after=())
    reason = spark.drains["sparky"]
    assert len(calls) == 1
    restarted = adapter.FluxBackend(backend.checkout, backend.records, clock=backend.clock)
    spark.now += 1
    restarted.reclaim_expired_leases()
    assert spark.drains == {"sparky": reason}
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


def test_exit_255_is_unknown_only_for_a_saved_ssh_launch(native, spark):
    backend, _ = native
    local = backend.submit(EXCLUSIVE, after=()).submission_id
    remote = backend.submit(JobSpec("b" * 64, TASK.argv, ResourceReq(placement="host:void")), after=()).submission_id
    spark.exit = 255
    restarted = adapter.FluxBackend(backend.checkout, backend.records, clock=backend.clock, proxy_hosts=())
    jobs = restarted.poll([local, remote])
    assert jobs[remote].state == JobState.UNKNOWN
    with pytest.raises(RuntimeError, match="unconfirmed"):
        restarted.cancel(remote)
    assert jobs[local].failure == FailureClass.CONTRACT_FAILURE
    restarted.cancel(local)
    restarted.reclaim_expired_leases()
    assert not spark.drains
