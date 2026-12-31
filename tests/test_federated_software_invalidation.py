"""One CPU and less than 256 MiB per test. Use fake time, HTTPS, GPU and container commands."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
import signal
import sqlite3
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest

from prismaquant import dag_federated_protocol as wire
from prismaquant import federated_relay_client as client
from prismaquant import pq_worker_daemon_v2 as daemon
from prismaquant import pq_worker_sandbox as sandbox
from prismaquant.dag_federated_backend import FederatedPullBackend
from prismaquant.dag_federated_relay import KeylessRelayV2
from tests.dag_fixtures.federated_worker import (
    API, CONTROLLER, KEY, PIN, PUBLIC, WORKER, WORKER_ID, Process, _worker_deploy, installed_boinc,
    job as worker_job, response, write_results,
)


TARGET, NEW, BAD = "linux/arm64:cuda", "2" * 64, "f" * 64
QUEUE = wire.TrustClass.PUBLIC_VOLUNTEER


def policy(epoch=1, **changes):
    fields = dict(policy_epoch=epoch, issued_utc_s=1000, min_client_version="2.1.0",
                  allowed_worker_image_digests={}, revoked_worker_image_digests=(),
                  min_manifest_issued_utc_s=0, reason="Replace old runtime")
    return wire.SoftwarePolicy(**(fields | changes)).signed(CONTROLLER)


@pytest.fixture
def job(worker_job, tmp_path):
    worker_job.worker = daemon.VolunteerSupervisorV2(
        worker_job.launcher, worker_job.network, WORKER, progress_dir=tmp_path / "progress",
        cache=tmp_path / "cache", meter_tokens=worker_job.worker.tokens)
    return worker_job


def test_signed_policy_and_runtime_decisions(job):
    current = policy(allowed_worker_image_digests={TARGET: [PIN, NEW]}, revoked_worker_image_digests=[BAD],
                     min_manifest_issued_utc_s=900)
    raw = current.canonical_bytes()
    doc = wire.loads(raw)
    parsed = wire.SoftwarePolicy.parse(doc)
    assert parsed == current and parsed.canonical_bytes() == raw
    assert parsed.authentic(PUBLIC) and not parsed.authentic(KEY)
    assert not wire.SoftwarePolicy.parse(dict(doc, reason="Changed")).authentic(PUBLIC)
    assert parsed.etag == f'"1-{current.sha256[:16]}"'
    doc["allowed_worker_image_digests"][TARGET].clear()
    assert parsed.allowed_worker_image_digests[TARGET] == (PIN, NEW)
    with pytest.raises(TypeError):
        parsed.allowed_worker_image_digests[TARGET] = (BAD,)
    cap, manifest = job.launcher.capability, job.args["manifest"]
    assert current.check_runtime("2.1.0", cap) is None
    assert current.check_worker((2, 10, 0), cap, offer_issued_utc_s=900) is None
    assert current.check_worker("2.0.9", cap).startswith("client version")
    for digest, reason in ((BAD, "revoked"), ("3" * 64, "not allowed")):
        assert reason in current.check_worker("2.1.0", replace(cap, image_or_wheel_sha256=digest))
        assert not current.allows_manifest(replace(manifest, software=replace(manifest.software,
                                                                            image_or_wheel_sha256=digest)))
    assert "not allowed" in current.check_worker("2.1.0", replace(cap, cpu_arch="x86_64"))
    for change in (dict(os="darwin"), dict(cpu_arch="riscv"), dict(gpu_isa="unknown")):
        assert "unsupported" in current.check_worker("2.1.0", replace(cap, **change))
    assert wire.worker_policy_target(replace(cap, cpu_arch="amd64", gpu_isa="gfx1100")) == "linux/amd64:rocm"
    assert current.allows_manifest(manifest, offer_issued_utc_s=900, lease_issued_utc_s=901)
    for field in ("offer", "lease"):
        stamps = {field + "_issued_utc_s": 899}
        assert current.check_work_freshness(**stamps).startswith(field + " predates")
        assert current.check_worker("2.1.0", cap, **stamps) == current.check_work_freshness(**stamps)
        assert current.check_worker("2.0.9", cap, **stamps).startswith("client version")
        assert not current.allows_manifest(manifest, **stamps)


@pytest.mark.parametrize("version", ["2.3", "2.3.4rc1", "1.2.3\n", (1, True, 2), (1, 2, -1), (1, 2), [1, 2, 3]])
def test_strict_version(version):
    with pytest.raises(ValueError):
        wire.parse_client_version(version)


def test_invalid_policies():
    doc = asdict(policy())
    for change in (dict(policy_epoch=0), dict(policy_epoch=-1), dict(issued_utc_s=0),
                   dict(policy_epoch=wire.MAX_SAFE_INTEGER + 1), dict(min_manifest_issued_utc_s=-1),
                   dict(min_client_version="2.3.a"), dict(reason="bad!"), dict(reason="a" * 201),
                   dict(schema_version="pq.software-policy.v1"), dict(extra=0),
                   dict(revoked_worker_image_digests=[NEW, PIN]), dict(revoked_worker_image_digests=[PIN, PIN]),
                   dict(revoked_worker_image_digests=[PIN], allowed_worker_image_digests={TARGET: [PIN]}),
                   dict(revoked_worker_image_digests=[f"{i:064x}" for i in range(1000)])):
        with pytest.raises(ValueError):
            wire.SoftwarePolicy.parse(doc | change)
    for target, values in (("linux/x86_64:cuda", [PIN]), (TARGET, []), (TARGET, [BAD, PIN]),
                           (TARGET, [BAD.upper()]), (TARGET, [PIN, PIN]), (TARGET, ["sha256:" + PIN])):
        with pytest.raises(ValueError):
            wire.SoftwarePolicy.parse(dict(doc, allowed_worker_image_digests={target: values}))
    del doc["schema_version"]
    with pytest.raises(ValueError, match="noncanonical"):
        wire.SoftwarePolicy.parse(doc)


@pytest.fixture
def relay():
    with closing(KeylessRelayV2(PUBLIC, {WORKER_ID: KEY}, clock=lambda: 1000)) as app:
        def transport(method, url, headers, body):
            path = urlsplit(url)
            events = []

            async def receive():
                return dict(type="http.request", body=body)

            async def send(event):
                events.append(event)

            raw_headers = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
            if body is not None and not any(k == b"content-length" for k, _ in raw_headers):
                raw_headers.append((b"content-length", str(len(body)).encode()))
            scope = dict(type="http", scheme=path.scheme, method=method, path=path.path, query_string=path.query.encode(),
                         headers=raw_headers)
            asyncio.run(app(scope, receive, send))
            start, end = events
            return response(start["status"], end["body"], **{k.decode(): v.decode() for k, v in start["headers"]})

        yield SimpleNamespace(app=app, transport=transport, client=client.RelayClient(API, CONTROLLER, transport=transport))


def test_relay_publication_and_conditional_get(relay):
    def get(tag=""):
        result = relay.transport("GET", API + "/v2/software", {"If-None-Match": tag}, None)
        assert result.headers["cache-control"] == "no-store"
        return result.status, result.headers.get("etag"), result.read()

    def post(record):
        raw = record.canonical_bytes()
        headers = {"Content-Length": str(len(raw)), "Content-Type": "application/json"}
        return relay.transport("POST", API + "/v2/controller/software", headers, raw).status

    first, second = policy(), policy(2)
    assert get() == (404, None, b"")
    assert post(first.signed(WORKER)) == 403
    assert post(first) == post(first) == 200
    assert post(policy(reason="Conflict")) == 400
    assert get() == get("W/" + first.etag) == (200, first.etag, first.canonical_bytes())
    assert get('"older", ' + first.etag) == get("*") == (304, first.etag, b"")
    assert relay.client.publish_software_policy(second)
    assert get(first.etag) == (200, second.etag, second.canonical_bytes())
    assert post(first) == 400


def test_worker_cache_and_persistent_high_water(job):
    worker = job.worker
    assert worker.check_software_policy() is None
    for epoch in (1, 2):
        job.http.software_policy = current = policy(epoch)
        assert worker.check_software_policy() == worker.check_software_policy() == current
        assert job.http.software_requests[-1]["If-None-Match"] == current.etag
        assert wire.loads(worker.policy_epoch_path.read_bytes()) == dict(
            controller_public_key=PUBLIC.hex(), policy_epoch=epoch, policy_sha256=current.sha256)
    restarted = daemon.VolunteerSupervisorV2(job.launcher, job.network, WORKER, progress_dir=worker.progress)
    for candidate, error in ((policy(), "rollback"), (policy(2, reason="Changed"), "conflicting"),
                             (None, "missing"), (policy(3).signed(WORKER), "signature")):
        job.http.software_policy = candidate
        cached = job.network._software_cache
        with pytest.raises(ValueError, match=error):
            restarted.check_software_policy()
        if error == "signature":
            assert job.network._software_cache == cached
    assert restarted._read_policy_epoch() == (2, current.sha256)
    job.launcher.controller_key = KEY
    with pytest.raises(ValueError, match="different controller"):
        restarted.check_software_policy()


@pytest.mark.parametrize("status,error", [(304, ValueError), (403, wire.WorkerRefused), (503, ConnectionError),
                                          (408, ConnectionError), (429, ConnectionError), (200, ValueError)])
def test_invalid_and_unavailable_policy(job, status, error):
    job.network.transport = Mock(return_value=response(status, b"{}"))
    with pytest.raises(error):
        job.worker.check_software_policy()
    assert not job.worker.policy_epoch_path.exists()


def bundle(job, manifest=None, offer=None):
    manifest = manifest or job.args["manifest"]
    offer = offer or replace(job.args["offer"], manifest_sha256=manifest.sha256).signed(CONTROLLER)
    return dict(offer=asdict(offer), manifest=asdict(manifest))


@pytest.fixture
def serve(job, monkeypatch):
    monkeypatch.setattr(daemon, "_READY", job.worker.progress.parent / "ready")
    monkeypatch.setattr(daemon, "bootstrap_worker", lambda *_: job.worker)
    monkeypatch.setattr(daemon, "_controller_utc", lambda *_: 1000)
    monkeypatch.setattr(daemon, "_enroll", lambda *_: job.args["consent"])
    job.network.fetch_input_manifest = lambda _: job.args["inputs"]
    job.network.fetch_contract = lambda _: job.args["numeric_contract"]
    stop = job.worker.stop
    stop.wait = Mock(side_effect=lambda _: stop.set())

    def run(*pages, fetch_offers=None):
        job.network.fetch_offers = Mock(side_effect=fetch_offers or [
            dict(offers=items, next_cursor=i if i < len(pages) else None) for i, items in enumerate(pages, 1)])
        result = daemon.serve_v2({"campaign": "campaign"}, stop)
        if result == 76:
            assert not daemon._READY.exists() and not stop.wait.called
        return result

    return run


@pytest.mark.parametrize("case", ["revoked", "version", "digest", "empty", "multi", "mixed", "paged",
                                  "hardware", "stale", "forged"])
def test_idle_policy_and_offer_scan(job, serve, case):
    manifest = job.args["manifest"]
    if case == "revoked":
        job.http.software_policy = policy(revoked_worker_image_digests=[PIN])
        assert serve() == wire.EX_UPGRADE_REQUIRED == 76
        job.network.fetch_offers.assert_not_called()
    elif case == "forged":
        job.http.software_policy = policy().signed(WORKER)
        with pytest.raises(ValueError, match="signature"):
            serve()
        assert not daemon._READY.exists() and job.network._software_cache is None
    elif case == "hardware":
        assert serve([bundle(job, replace(manifest, k=32).signed(CONTROLLER))]) == 0
    else:
        change = dict(min_client_version="3.0.0") if case == "version" else dict(image_or_wheel_sha256=NEW)
        other = replace(manifest, software=replace(manifest.software, **change)).signed(CONTROLLER)
        wrong = bundle(job, other)
        if case in ("multi", "version"):
            job.http.software_policy = policy(allowed_worker_image_digests={TARGET: [PIN], "linux/amd64:rocm": [NEW]})
        if case == "multi":
            assert serve([wrong]) == 0 and daemon._READY.exists()
        elif case == "stale":
            job.http.software_policy = policy(min_manifest_issued_utc_s=901)
            assert serve([wrong]) == 0
        elif case in ("mixed", "paged"):
            pages = [[wrong, bundle(job)]] if case == "mixed" else [[wrong], [bundle(job)]]
            assert serve(*pages) == 0
            assert len(job.http.uploads) == 2
            job.launcher.test_runner.assert_called_once()
            return
        else:
            if case == "empty":
                job.http.software_policy = policy()
            assert serve([wrong]) == 76
    assert not job.http.posts
    job.launcher.test_runner.assert_not_called()


def live_child(job, monkeypatch, publish, grant, *, expected=sandbox.UpgradeRequired):
    proc = Process(None)
    polls = []

    class Poller(ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            future = super().submit(*args, **kwargs)
            polls.append(future)
            return future

    def start(request):
        assert job.worker.active_path.exists()
        for key in (grant.attempt_id, grant.sha256):
            directory = job.worker.progress / key
            directory.mkdir()
            (directory / "partial").write_bytes(b"partial")
        publish()
        job.launcher.sleep(16)
        before = len(polls)

        def tick(_):
            assert len(polls) > before
            error = polls[-1].exception(timeout=10)
            if expected is None:
                assert error is None
                write_results(request)
                proc.code = 0
            else:
                assert isinstance(error, expected)

        job.launcher.sleep = tick
        return proc

    monkeypatch.setattr(daemon, "ThreadPoolExecutor", Poller)
    job.launcher.test_runner = start
    return proc


def assert_aborted(job, proc, grant):
    assert proc.signals == [signal.SIGTERM, signal.SIGKILL]
    assert not job.worker.active_path.exists()
    assert not any((job.worker.progress / key).exists() for key in (grant.attempt_id, grant.sha256))
    assert job.worker._read_policy_epoch()[0] == 1
    assert not job.http.uploads and all(url.endswith("/start") for url, _ in job.http.posts)


@pytest.mark.parametrize("change", [dict(revoked_worker_image_digests=[PIN], min_manifest_issued_utc_s=901),
                                    dict(min_client_version="2.11.0")])
def test_inflight_upgrade(job, monkeypatch, serve, change):
    def publish():
        job.http.software_policy = policy(**change)
        job.network.fetch_lease_status = Mock(side_effect=AssertionError("lease read preceded revocation"))

    proc = live_child(job, monkeypatch, publish, job.grant)
    assert serve([bundle(job)]) == 76
    assert_aborted(job, proc, job.grant)


def test_stale_child_stops_and_daemon_accepts_fresh_offer(job, monkeypatch, serve):
    old = job.args["offer"]
    oid = "4" * 32
    fresh = replace(old, offer_id=oid, boinc_wu_name="pq_" + oid, boinc_result_name="pq_" + oid + "_0",
                    offer_issued_utc_s=1000, offer_generation=2,
                    supersedes_offer_id_or_none=old.offer_id).signed(CONTROLLER)
    grant = replace(job.grant, attempt_id="fresh", boinc_offer_id_or_none=oid,
                    upload_token_id="b" * 32).signed(CONTROLLER)
    runner, sleep = job.launcher.test_runner, job.launcher.sleep
    cursors = []

    def publish():
        job.http.software_policy = policy(allowed_worker_image_digests={TARGET: [PIN]}, min_manifest_issued_utc_s=1000)

    def offers(campaign, cursor):
        cursors.append(cursor)
        if len(cursors) == 1:
            return dict(offers=[bundle(job, offer=replace(old, offer_expires_utc_s=999).signed(CONTROLLER))],
                        next_cursor=7)
        if len(cursors) == 2:
            return dict(offers=[bundle(job)], next_cursor=None)
        assert cursors == [0, 7, 0] and daemon._READY.exists()
        assert_aborted(job, proc, job.grant)
        job.http.grant = grant
        job.launcher.test_runner, job.launcher.sleep = runner, sleep
        return dict(offers=[bundle(job), bundle(job, offer=fresh)], next_cursor=None)

    proc = live_child(job, monkeypatch, publish, job.grant, expected=sandbox.StaleAttempt)
    assert serve(fetch_offers=offers) == 0 and daemon._READY.exists()
    runner.assert_called_once()
    assert [doc["lease_sha256"] for url, doc in job.http.posts if url.endswith("/claim")] == [grant.sha256] * 2


def save_attempt(job, path):
    daemon._Attempt(job.args["offer"], job.args["manifest"], job.args["consent"], job.launcher.capability,
                    grant=job.grant, latest_lease=job.grant).save(path)


def test_stale_saved_attempt_is_discarded(job, serve):
    worker = job.worker
    save_attempt(job, worker.active_path)
    journal = worker.progress / job.grant.attempt_id
    journal.mkdir()
    job.http.software_policy = policy(min_manifest_issued_utc_s=901)
    assert serve([]) == 0 and daemon._READY.exists()
    assert not worker.active_path.exists() and not journal.exists() and not job.http.posts
    job.network.fetch_offers.assert_called_once_with("campaign", 0)
    job.launcher.test_runner.assert_not_called()


def test_transient_software_outage_preserves_lease(job, monkeypatch):
    def publish():
        def unavailable(method, url, headers, body):
            if url.endswith("/v2/software"):
                return response(503)
            return job.http(method, url, headers, body)

        job.network.transport = unavailable

    proc = live_child(job, monkeypatch, publish, job.grant, expected=None)
    claims = job.worker.execute(**job.args)
    assert not proc.signals and len(claims) == len(job.http.uploads) == 2


@pytest.mark.parametrize("binding", [False, True])
@pytest.mark.parametrize("change,code", [(dict(revoked_worker_image_digests=[PIN]), 76),
                                         (dict(min_manifest_issued_utc_s=901), 1)])
def test_boinc_invalidation_does_not_complete(job, tmp_path, monkeypatch, binding, change, code):
    path, state, _ = installed_boinc(job, tmp_path, monkeypatch, 0, binding)
    if binding:
        progress = state / "progress"
        active = progress / "device-0" / job.args["offer"].offer_id / "active-attempt.json"
        save_attempt(job, active)
        sync = Mock(wraps=daemon._sync_directory)
        monkeypatch.setattr(daemon, "_sync_directory", sync)
    job.http.software_policy = policy(**change)
    assert daemon.main() == code
    result = path.parent / "result.json"
    if binding:
        job.api.boinc_finish.assert_called_once_with(code)
        assert not result.exists() and not active.exists()
        assert {call.args[0] for call in sync.call_args_list} == {progress, active.parent}
    else:
        assert (path.parent / "boinc_finish_called").read_text() == f"{code}\n"
        assert wire.loads(result.read_bytes())["status"] == "advisory_running"
    assert not job.http.posts


@pytest.mark.parametrize("error", [sandbox.UpgradeRequired, sandbox.StaleAttempt])
def test_invalidation_cancels_pending_publish_without_waiting(job, monkeypatch, error):
    from prismaquant.io_engine import ENGINE

    pending = Mock()
    pending.done.return_value = False
    pending.result.side_effect = AssertionError("waited for stale upload")
    monkeypatch.setattr(ENGINE, "submit", Mock(return_value=pending))
    request = SimpleNamespace(rate_menu=[1])
    monkeypatch.setattr(sandbox, "_completed_rate", lambda *_: ("upload", b"body"))
    proc = Process(None)
    with pytest.raises(error):
        job.launcher._watch(proc, proc.pid, request, lambda _: False, Mock(),
                            Mock(side_effect=[None, error()]))
    pending.cancel.assert_called_once()
    assert proc.signals == [signal.SIGTERM, signal.SIGKILL]


@pytest.mark.parametrize("early", [False, True])
def test_deploy_backoff_and_recovery(tmp_path, early):
    deploy = Path(__file__).absolute().parents[1] / "deploy"
    unit = (deploy / "worker/pq-worker.service").read_text()
    for setting in ("StartLimitIntervalSec=0", "Type=exec", "--foreground", "Restart=on-failure", "RestartSec=5"):
        assert setting in unit
    subprocess.run(["bash", "-n", deploy / "pq-deploy"], check=True)
    script, catalog, env = _worker_deploy(tmp_path, "x86_64")
    docker = tmp_path / "docker"
    docker.write_text(docker.read_text().replace("echo 17", 'echo "$STATUS"').replace(
        "    inspect)", """    exec) [[ ! $EARLY ]];;
    inspect)
        if [[ $3 == *State.ExitCode* ]]; then echo 76; exit; fi
        if [[ $3 == *State.Running* ]]; then echo false; exit; fi"""))
    sleep = tmp_path / "sleep"
    sleep.write_text("""#!/bin/sh
flock -n "$PQ_DEPLOY_STATE/pq-worker-0/lock" true || exit 1
echo "sleep $1" >> "$PQ_DEPLOY_STATE/commands"
""")
    sleep.chmod(0o755)
    commands, state = tmp_path / "commands", tmp_path / "pq-worker-0"

    def run(status, early=False, delay=None):
        commands.write_text("")
        result = subprocess.run(["bash", script, "worker", "--foreground", "--catalog", catalog],
                                env=dict(env, STATUS=str(status), EARLY="yes" if early else ""),
                                capture_output=True, text=True, timeout=15)
        assert result.returncode == status, result.stderr
        lines = commands.read_text().splitlines()
        actions = [line.split()[0] for line in lines]
        assert {"verify", "pull", "create", "start", "exec"} <= set(actions)
        assert ("wait" in actions) == (not early)
        if delay:
            assert actions[:4] == ["info", "verify-blob", "sleep", "verify"]
            assert delay[0] <= int(lines[2].split()[1]) <= delay[1]
        else:
            assert "sleep" not in actions

    run(76, early)
    assert (state / "rejected-digest").read_text().strip() == PIN
    assert (state / "rejected-backoff").read_text().strip() == "0"
    for delay in ((15, 18), (30, 36), (60, 72), (300, 360)):
        run(76, early, delay)
        assert (state / "rejected-digest").read_text().strip() == PIN
    run(0, delay=(300, 360))
    assert not (state / "rejected-digest").exists() and not (state / "rejected-backoff").exists()
    run(76, early)
    catalog.write_text(catalog.read_text().replace(PIN, NEW))
    run(0)
    assert "PQ_WORKER_IMAGE_DIGEST=" + NEW in commands.read_text()
    assert not (state / "rejected-digest").exists() and not (state / "rejected-backoff").exists()


def request(job, offer, *, capability=None, nonce="b"):
    cap, consent = capability or job.launcher.capability, job.args["consent"]
    start = wire.SupervisorStartRequest(offer.offer_id, offer.manifest_sha256, WORKER_ID, consent.sha256,
                                        cap.sha256, 1000, nonce * 32).signed(WORKER)
    return start, consent, cap


@pytest.fixture
def controller(job, tmp_path, relay):
    root = tmp_path / "storage_pool/pq-campaigns"
    root.mkdir(parents=True)
    manifest = job.args["manifest"]
    worker = wire.WorkerIdentity(WORKER_ID, QUEUE, (manifest.operation,))
    options = dict(keys={QUEUE: CONTROLLER}, workers=[(worker, KEY)], object_root=root,
                   project_url="https://boinc.example.org/", campaign_registry=Mock())

    def open_backend():
        return FederatedPullBackend(tmp_path / "state", clock=lambda: 1000, v2=options)

    with closing(open_backend()) as backend:
        c = backend.v2
        offer = c.offer(manifest)
        grant = c.start(*request(job, offer))
        assert c.reconcile_outbound(relay.client.send)
        assert relay.app.read("lease", grant.attempt_id).sha256 == grant.sha256
        yield SimpleNamespace(c=c, offer=offer, grant=grant, reopen=open_backend)


def test_controller_revoke_and_restart(controller, job, relay):
    c, grant = controller.c, controller.grant
    renewal = c.transition(grant, "RENEW")
    second = replace(job.args["manifest"], cell_id="second").signed(CONTROLLER)
    offer = c.offer(second)
    extra = c.start(*request(job, offer, nonce="c"))
    assert c.reconcile_outbound(relay.client.send)
    result = c.invalidate_runtime(min_client_version="2.0.0", allowed_worker_image_digests={TARGET: [NEW, NEW]},
                                  revoked_worker_image_digests=[PIN], reason="Replace runtime")
    assert result["policy_epoch"] == 1 and result["policy"].authentic(PUBLIC)
    assert result["policy"].allowed_worker_image_digests == {TARGET: (NEW,)}
    assert set(result["revoked_attempts"]) == {grant.attempt_id, extra.attempt_id}
    assert set(result["cancelled_offers"]) == {controller.offer.offer_id, offer.offer_id}
    assert [row[0] for row in c.sql("SELECT kind FROM v2_outbound ORDER BY seq")] == [
        "software", "cancel", "offer_cancel", "cancel", "offer_cancel"]
    for head in (renewal, extra):
        last = c._head(head.attempt_id)
        assert last.transition == "REVOKE" and last.prev_lease_sha256_or_none == head.sha256
        assert last.authentic(PUBLIC) and last.transition_seq == head.transition_seq + 1
        row = c._cell(head.manifest_sha256)
        assert row["attempt"] is None and row["failures"] == 0 and "epoch 1" in row["revoked_reason"]
    assert c.reconcile_outbound(relay.client.send)
    with pytest.raises(wire.WorkerRefused, match="software policy"):
        c.start(*request(job, offer, nonce="d"))
    with pytest.raises(PermissionError, match="software policy"):
        c.transition(renewal, "RENEW")
    with pytest.raises(PermissionError, match="software policy"):
        c.offer(replace(second, cell_id="third").signed(CONTROLLER))
    with closing(controller.reopen()) as backend:
        restarted = backend.v2
        assert restarted.current_software_policy() == result["policy"]
        updated = replace(second, cell_id="third", software=replace(second.software,
                                                                  image_or_wheel_sha256=NEW)).signed(CONTROLLER)
        fresh = restarted.offer(updated)
        cap = replace(job.launcher.capability, image_or_wheel_sha256=NEW)
        with pytest.raises(wire.WorkerRefused, match="software policy"):
            restarted.start(*request(job, fresh, capability=replace(cap, cpu_arch="amd64"), nonce="d"))
        active = restarted.start(*request(job, fresh, capability=cap, nonce="e"))
        assert restarted.transition(active, "RENEW").transition == "RENEW"
        next_result = restarted.invalidate_runtime(min_client_version="2.1.0", min_manifest_issued_utc_s=1001,
                                                   reason="Discard old offers")
        assert next_result["policy_epoch"] == 2
        assert next_result["revoked_attempts"] == [active.attempt_id]
        assert next_result["cancelled_offers"] == [fresh.offer_id]


@pytest.fixture
def cli(controller, tmp_path):
    seed, catalog = tmp_path / "seed", tmp_path / "deploy-catalog.json"
    seed.write_bytes(CONTROLLER)
    row = dict(backend="cuda", platform="linux/arm64", digest="sha256:" + NEW,
               registry_ref="ghcr.io/robtand/pq-worker-cuda@sha256:" + NEW)
    doc = dict(schema="prismaquant.deploy.v1", tag="v2.10.0rc1", images=[row])
    catalog.write_bytes(wire.codec.encoded(doc))
    args = ["invalidate-runtime", "--state-dir", str(controller.c.state_dir), "--controller-seed-file", str(seed),
            "--relay-origin", API, "--catalog", str(catalog), "--reason", "Replace runtime"]

    def run(*flags, transport, **options):
        return client.run_invalidate_runtime([*args, *flags], clock=lambda: 1000, transport=transport, **options)

    return SimpleNamespace(args=args, run=run, catalog=catalog, doc=doc, seed=seed)


def test_catalog_preflight_never_mutates_controller(cli, controller, capsys):
    db = controller.c.state_dir / "federated.db"
    original = db.read_bytes()
    never = Mock(side_effect=AssertionError("unexpected relay request"))
    with pytest.raises(ValueError, match="not live"):
        cli.run("--allow-target", TARGET + "=sha256:" + PIN, "--min-client-version", "1.0.0", transport=never)
    with pytest.raises(ValueError, match="only one"):
        cli.run("--invalidate-before-now", "--min-manifest-issued-utc-s", "1", "--from-catalog", transport=never)
    for doc in (dict(cli.doc, schema="bad"), dict(cli.doc, images=[]),
                dict(cli.doc, images=[dict(cli.doc["images"][0], registry_ref="worker:latest")])):
        cli.catalog.write_bytes(wire.codec.encoded(doc))
        with pytest.raises(ValueError):
            cli.run("--from-catalog", transport=never)
    assert client.main([*cli.args, "--from-catalog"]) == 1
    assert "mutable" in capsys.readouterr().err
    assert db.read_bytes() == original and controller.c.current_software_policy() is None
    never.assert_not_called()


def test_bounded_catalog_transport(cli):
    url = API + "/catalog"
    for reply in (response(302, Location="http://example.org/catalog"), response(200, b" " * (1 << 20) + b"x")):
        transport = Mock(return_value=reply)
        with pytest.raises(ValueError, match="HTTPS|oversized"):
            client.load_deploy_catalog(url, transport=transport)
        transport.assert_called_once()
    transport = Mock(side_effect=[response(302, Location="/release"), response(200, cli.catalog.read_bytes())])
    info = client.load_deploy_catalog(url, transport=transport)
    assert info == dict(tag="v2.10.0rc1", version="2.10.0", targets={TARGET: NEW})


def test_relay_failure_leaves_durable_revocation(cli, controller, relay):
    c = controller.c
    with pytest.raises(ConnectionError):
        cli.run("--from-catalog", transport=lambda *_: response(503))
    assert c.current_software_policy().policy_epoch == 1
    assert [row[0] for row in c.sql("SELECT kind FROM v2_outbound ORDER BY seq")] == ["software", "cancel", "offer_cancel"]
    with closing(controller.reopen()) as backend:
        assert backend.v2.reconcile_outbound(relay.client.send)
    assert relay.app.read("lease", controller.grant.attempt_id).transition == "REVOKE"
    assert relay.app.read("software", "policy") == c.current_software_policy()


def test_transaction_rolls_back_policy_and_lease_together(controller):
    c, grant = controller.c, controller.grant
    c.sql("""CREATE TRIGGER fail_cancel BEFORE INSERT ON v2_outbound WHEN NEW.kind='offer_cancel'
             BEGIN SELECT RAISE(ABORT, 'cancel failed'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="cancel failed"):
        c.invalidate_runtime(min_client_version="2.0.0", revoked_worker_image_digests=[PIN], reason="Revoke")
    assert c.current_software_policy() is None and not c.one("SELECT 1 FROM v2_outbound")
    assert c._head(grant.attempt_id).sha256 == grant.sha256
    assert c._cell(grant.manifest_sha256)["attempt"] == grant.attempt_id


def test_cli_checks_relay_owner_and_cutoff(cli, controller, relay):
    c = controller.c
    with c.db:
        c.sql("INSERT INTO v2_relay_owner(id,relay,signer) VALUES(1,?,?)", (API, PUBLIC.hex()))
    for flags in (["--relay-origin", "https://other.example.org"], ["--queue", "TRUSTED_REMOTE_FLEET"]):
        with pytest.raises(ValueError, match="another relay or signer"):
            cli.run("--from-catalog", *flags, transport=pytest.fail)
    assert c.current_software_policy() is None
    assert cli.run("--allow-unlisted", "--min-client-version", "2.1.0", "--invalidate-before-now",
                   transport=relay.transport) == 0
    assert c.current_software_policy().min_manifest_issued_utc_s == 1001
    assert relay.app.read("lease", controller.grant.attempt_id).transition == "REVOKE"


@pytest.mark.parametrize("emergency", [False, True])
def test_cli_to_live_worker(cli, controller, job, serve, relay, monkeypatch, capsys, emergency):
    offer, grant = controller.offer, controller.grant
    boinc = Mock()
    controller.c.staging_store = SimpleNamespace(origin="https://staging.example.org", public_key=PUBLIC)
    with controller.c.db:
        pump = client.RelayPump(controller.c, relay.client, [job.args["manifest"]], boinc_submitter=boinc)
    seen = []

    def worker_transport(method, url, headers, body):
        if url.startswith(API):
            seen.append(urlsplit(url).path)
            return relay.transport(method, url, headers, body)
        return job.http(method, url, headers, body)

    def invalidate():
        flags = ["--from-catalog"]
        if emergency:
            cli.catalog.unlink()
            cli.seed.write_text(CONTROLLER.hex() + "\n")
            flags = ["--allow-unlisted", "--min-client-version", "2.1.0", "--revoke-digest", "sha256:" + PIN]
        assert cli.run(*flags, transport=relay.transport) == 0

    job.network.transport = worker_transport
    proc = live_child(job, monkeypatch, invalidate, grant)
    assert serve([bundle(job, offer=offer)]) == 76
    assert_aborted(job, proc, grant)
    assert seen[-1] == "/v2/software" and not set(seen) & {"/v2/fail", "/v2/yield", "/v2/claim"}
    published = relay.app.read("software", "policy")
    assert published == controller.c.current_software_policy()
    assert published.authentic(PUBLIC)
    if emergency:
        assert published.revoked_worker_image_digests == (PIN,)
    else:
        assert published.allowed_worker_image_digests == {TARGET: (NEW,)}
        assert published.min_client_version == "2.10.0"
    assert relay.app.read("lease", grant.attempt_id).transition == "REVOKE"
    assert relay.app.read("offer_cancel", offer.offer_id).authentic(PUBLIC)
    assert [row[0] for row in controller.c.sql("SELECT kind FROM v2_outbound")] == ["offer_cancel"]
    summary = dict(policy_epoch=1, policy_sha256=published.sha256, queue=QUEUE, revoked_attempts=[grant.attempt_id],
                   cancelled_offers=[offer.offer_id], flushed_outbound=2, pending_boinc_cancellations=1)
    assert capsys.readouterr().out == wire.codec.text(summary) + "\n"
    boinc.cancel_workunit.assert_not_called()
    assert controller.c.reconcile_outbound(pump.send)
    boinc.cancel_workunit.assert_called_once_with(offer.boinc_wu_name)
    assert not controller.c.one("SELECT 1 FROM v2_outbound")
