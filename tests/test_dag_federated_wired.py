"""One campaign with local and pull jobs. Four CPU cores and 8 GiB total, loopback only, no GPU."""

import base64
from contextlib import ExitStack, closing
from dataclasses import asdict, replace
import http.client
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from prismaquant import dag_federated_backend as fed, dag_federated_protocol as wire, dag_federated_relay as http_relay
from prismaquant import dag_telemetry as tel, pact_campaign_reconcile as controller, pq_worker_daemon as daemon
from prismaquant.dag_federated_verify import canary_case, decode_reference_leaf, encode_reference_leaf, reference_encode
from prismaquant.dag_graph import CampaignGraph, Node
from prismaquant.dag_protocol import FailureClass, JobSpec, JobState, ResourceReq
from prismaquant.dag_reconciler import ControllerLedger, Reconciler
from prismaquant.digests import bytes_sha256hex
from tests.dag_fixtures.dag_federated import (
    A, B, KEY, Clock, Local, backend, finish, guard, peer_recovers, profile, relay, submit, tick, unit,
)
from tests.dag_fixtures.pqx_dsv41_dag import make_broker


@pytest.fixture
def broker(tmp_path, monkeypatch):
    return make_broker(tmp_path, monkeypatch)

HOST = "fed-a"
PEER = "fed-b"
ADDRESS = dict(host="127.0.0.1", port=0)
LEAF = encode_reference_leaf([0, 1, 2, 3], (2, 2))


def read(path):
    return json.loads(path.read_bytes())


def events_at(path):
    events, bad = tel.read_events(path / tel.EVENTS_FILE)
    assert not bad and {e["schema"] for e in events} == {"prismaquant.dag_telemetry.v1"}
    assert "utilization" not in json.dumps(events)
    return events


def campaign(monkeypatch, tmp_path, execution, build, **kwargs):
    docs = dict(execution=execution)
    monkeypatch.setattr(controller, "_family", lambda *_: (
        wire.codec.encoded(docs), docs, build, "stage1", controller.TARGETS))
    monkeypatch.setattr(controller.dag_flux_backend.flux, "_source_git", lambda *_: "a" * 40)
    return controller.run_campaign(tmp_path / "recipe", tmp_path / "out", ledger=tmp_path / "ledger",
                                   records=tmp_path / "records", **kwargs)


def operator_status(port, token):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=10)) as client:
        client.request("GET", "/v1/status", headers={"Authorization": "Bearer " + token})
        response = client.getresponse()
        assert response.status == 200
        return json.loads(response.read())


def test_campaign_daemon_and_verified_local_consumer(tmp_path, monkeypatch, broker):
    state, out, cache = (tmp_path / name for name in ("state", "out", "cache"))
    token = "operator-test-secret"
    monkeypatch.setenv("PQ_OPERATOR_TEST", token)
    with closing(fed.FederatedPullBackend(state)) as backend:
        invite = backend.issue_invite(HOST)
    settings = dict(state_dir=str(tmp_path / "unused"), relay=ADDRESS | dict(operator_token_env="PQ_OPERATOR_TEST"),
                    max_body_bytes=65536)
    execution = dict(python={"x86_64": "/usr/bin/python3"}, federated=settings)
    local = controller.dag_flux_backend.FluxBackend(Path(broker.source["checkout"]), tmp_path / "records")
    broker.now = time.time()
    monkeypatch.setattr(controller.time, "sleep", time.sleep)
    servers, statuses = [], []
    make_server = http_relay.make_server

    def listen(address, backend, **options):
        assert options["max_body_bytes"] == backend.max_body_bytes == 65536
        assert options["blob_root"] == backend.verifier.blob_root == state / "blobs"
        servers.append(make_server(address, backend, **options))
        return servers[-1]

    monkeypatch.setattr(http_relay, "make_server", listen)
    probe = tmp_path / "nvidia-smi"
    probe.write_text(r"""#!/bin/sh
printf '%s\n' '<smi><gpu><fb_memory_usage><free>12288 MiB</free></fb_memory_usage>
<temperature><gpu_temp>45 C</gpu_temp></temperature><power_readings><power_draw>40 W</power_draw></power_readings>
<processes/></gpu></smi>'
""")
    probe.chmod(0o700)
    expected = {"plan": b"plan", "wire": LEAF, "stage1": b"plan" + LEAF}

    def execute(run_stage, stage, inputs, output):
        with broker.worker(Path(os.environ["OUT"])).hardware() as worker:
            output.mkdir()
            payload = b"plan" if stage == "plan" else b"".join(
                Path(inputs[n]["value"]["path"]).read_bytes() for n in ("plan", "wire"))
            (output / "value").write_bytes(payload)
            broker.at += 2
            worker.work(units=2)

    monkeypatch.setattr(controller, "_execute", execute)

    def accept(stage, spec, result):
        path = result / ("0.leaf" if stage == "wire" else "value")
        if stage == "wire":
            statuses.append(operator_status(servers[0].server_port, token))
        return {"value": dict(path=str(path), sha256=bytes_sha256hex(expected[stage]))}

    def build(docs, root, until, capacities):
        launcher = controller._worker_launcher(execution)
        req = ResourceReq(placement="host:dl380g10")
        nodes = {"wire": fed.batch_node([unit()]), "plan": Node((*launcher, "--worker", "plan"), resource_req=req),
                 "stage1": Node((*launcher, "--worker", "stage1"), ("plan", "wire"), req)}
        config = tmp_path / "worker.json"
        config.write_bytes(wire.codec.encoded(dict(
            profile=asdict(profile(HOST)), invite_token=invite, receipt_algorithm="ed25519",
            relay=f"http://127.0.0.1:{servers[0].server_port}", max_cache_gib=1, cache_dir=str(cache), probe="nvidia-smi")))
        proc = children.enter_context(subprocess.Popen(
            [sys.executable, "-B", "-m", "prismaquant.pq_worker_daemon", "--config", config],
            env=os.environ | {"PATH": str(tmp_path), "TMPDIR": str(tmp_path)}))
        children.callback(proc.terminate)
        deadline = time.monotonic() + 90
        wait = controller._await_change

        def watch(*args):
            assert proc.poll() is None, "daemon stopped"
            if time.monotonic() >= deadline:
                pytest.fail("daemon did not finish")
            return wait(*args)

        monkeypatch.setattr(controller, "_await_change", watch)
        return CampaignGraph(nodes, root=root / "objects", prepare=lambda name, parents: parents,
                             accept=accept, store=controller.CampaignStore)

    with ExitStack() as children:
        result = campaign(monkeypatch, tmp_path, execution, build, backend=local, federated_state_dir=state)
    assert len(broker.jobs) == 3 and all(not j["gpu"] for j in broker.jobs.values())
    assert servers[0].fileno() == -1 and (state / "blobs").is_dir() and not (tmp_path / "unused").exists()
    saved = controller.campaign_status(out)
    assert result["exit_code"] == saved["exit_code"] == 0 and saved["attempts"].keys() == expected.keys()
    for name, attempt in saved["attempts"].items():
        assert attempt["state"] == "SUCCEEDED"
        pin = read(Path(attempt["pin"]["path"]))
        directory = out / "objects" / attempt["key"] / "1"
        assert read(directory / "completion.json")["tree"] == pin["outputs"]["tree"]["sha256"]
        assert pin["outputs"]["value"]["sha256"] == bytes_sha256hex(expected[name])
        if name == "wire":
            manifest = read(directory / "result/manifest.json")
            assert manifest["units"]["0"]["output_sha256"] == bytes_sha256hex(LEAF)
            (directory / "result").chmod(0o755)
    session = cache / ".session"
    assert session.stat().st_mode & 0o777 == 0o600
    seed, _ = daemon._receipt_key(dict(receipt_algorithm="ed25519"), read(session))
    with closing(sqlite3.connect(state / "federated.db")) as db:
        algorithm, public = db.execute("SELECT algorithm,receipt_pubkey FROM workers").fetchone()
        receipt = wire.CompletionReceipt.parse(json.loads(db.execute("SELECT receipt FROM units").fetchone()[0]))
        assert algorithm == wire.HMAC and public == wire.ed25519_public_key(seed)
        assert receipt.authentic(public, "ed25519")
    status, = statuses
    cap = status["hosts"][HOST]
    assert cap["platform"] == "federated-pull" and type(cap["memory_gib"]) is int and cap["memory_gib"] == 16
    assert cap["exclusive_pools"] == ["federated", "federated-routed", "federated-full"]
    fleet = status["efficiency"]["fleet"]
    assert fleet["completed"] == 1 and fleet["energy_joules"] > 0
    assert all(type(fleet[k]) is int for k in ("completed", "cache_hits", "hedge_wins", "yield_count"))
    assert all(type(fleet[k]) is float for k in ("compute_s", "fetch_s", "upload_s", "energy_joules"))
    events = events_at(out)
    assert {e["node"] for e in events if e["event"] == "completed"} == expected.keys()
    summary = read(out / tel.SUMMARY_FILE)
    assert summary.pop("reason") == "campaign ended"
    assert summary == tel.efficiency(events, {n: v["after"] for n, v in saved["nodes"].items()})
    assert summary["schema"] == "prismaquant.dag_efficiency.v1" and "utilization" not in json.dumps(summary)
    assert summary["hardware"]["dl380g10"]["units_per_joule"] == 1 / 65
    assert summary["hardware"][HOST]["mean_power_w"] == pytest.approx(40)
    tiers = summary["storage_tiers"]
    assert tiers["http/write"]["bytes"] == len(LEAF)
    assert not {"rdma/write", "rdma/read"} & tiers.keys()
    assert [e["tier"] for e in events if e["event"] == "io_read_end" and e["host"] == HOST] == ["http"]
    assert summary["federated"]["energy_joules"] == summary["hardware"][HOST]["joules"] == fleet["energy_joules"]
    for directory in (out, tmp_path / "records"):
        assert all(token.encode() not in path.read_bytes() for path in directory.rglob("*") if path.is_file())


@pytest.mark.parametrize("peer", [True, False])
def test_polite_yield_keeps_winners_and_streams_live(tmp_path, backend, relay, peer):
    graph = CampaignGraph({"pull": fed.batch_node([unit(), unit(1)])})
    fleet = fed.CompositeFleetBackend(Local(), backend)
    calls = []

    def child(u, idle, **kwargs):
        calls.append(u.unit_id)
        if len(calls) == 2:
            idle.probe.sample = lambda: daemon.GpuSample(8, 45, 40, ((55, "game"),))
            assert idle.idle(0) is None and idle.last_probe_ok
            return None
        backend.clock.now += 2
        return reference_encode(u), 80., 2.

    first = relay.worker_id
    second = "fed-celestia" if peer else first
    worker = daemon.WorkerDaemon(relay, profile(first, vram=128, speed=8), guard(),
                                 daemon.SidecarLruCache(tmp_path / "cache", 1), child=child, clock=backend.clock)
    with closing(ControllerLedger(tmp_path / "controller")) as db:
        def restart():
            return Reconciler(graph, fleet, db, tmp_path / "pins", out=tmp_path)
        run = restart()
        record = run.reconcile().records["pull"]
        assert worker.step() == {"released": True}
        assert backend.output(record.submission_id, "0") == LEAF
        assert run.reconcile().jobs["pull"].state == JobState.PENDING
        run = restart()
        run.reconcile()
        rows = [e for e in events_at(tmp_path) if e["event"] in tel.FEDERATED_EVENTS]
        assert [(e["event"], e["unit_id"]) for e in rows] == [("federated_unit_completed", "0"), ("federated_yield", "1")]
        assert rows[1]["vram_released"] and rows[1]["lease_id"] == rows[0]["lease_id"]
        if peer:
            relay.worker_id = second
            worker = daemon.WorkerDaemon(relay, profile(second), guard(), daemon.SidecarLruCache(tmp_path / "peer", 1),
                                         child=child, clock=backend.clock)
        else:
            worker.guard = guard()
            backend.clock.now += 59
            assert worker.step() is None
            backend.clock.now += 1
        assert worker.step()["accepted"] and calls == ["0", "1", "1"]
        assert run.reconcile().records["pull"] == record
        assert "pull" in restart().reconcile().accepted
        events = events_at(tmp_path)
        lifecycle = [e for e in events if e["event"] in tel.FEDERATED_EVENTS]
        assert len(lifecycle) == len({e["event_id"] for e in lifecycle}) == 3
        assert [(e["unit_id"], e["host"]) for e in lifecycle] == [("0", first), ("1", first), ("1", second)]
        assert {e["host"] for e in events if e["event"] == "hardware"} == {first, second}
        assert [(e["unit_id"], e["host"]) for e in events if e["event"] == "compute_end"] == [("0", first), ("1", second)]
        assert all(e["tier"] in tel.TIERS for e in events if e["event"].startswith("io_"))
        summary = read(tmp_path / tel.SUMMARY_FILE)
        assert summary["federated"]["units_completed"] == 2 and summary["federated"]["yields"] == 1
        assert summary["federated"]["work_per_joule"] == 2 / 160
        assert summary["federated"]["workers"][first]["yields"] == 1
        for host in {first, second}:
            h = summary["hardware"][host]
            assert (h["mean_power_w"], h["peak_power_w"], h["power_envelope_w"]) == (40., 40., 140)
            assert h["joules"] == (80 if peer else 160) and h["units_per_joule"] == 1 / 80
        assert {a["host"] for a in summary["alerts"] if a["metric"] == "power_envelope_fraction"} == {first, second}


@pytest.mark.parametrize("walltime,reason", [(600, "lease_expired"), (60, "walltime_exceeded")])
def test_expiration_streams_before_a_movable_batch_ends(tmp_path, backend, walltime, reason):
    fleet = fed.CompositeFleetBackend(Local(), backend)
    graph = CampaignGraph({"pull": fed.batch_node([unit()], walltime_s=walltime)})
    record = tick(tmp_path, graph, fleet).records["pull"]
    grant = backend.lease("fed-sparky")
    backend.clock.now += min(walltime, 120)
    assert tick(tmp_path, graph, fleet).jobs["pull"].state == JobState.PENDING
    event, = [e for e in events_at(tmp_path / "pins") if e["event"] == "federated_lease_expired"]
    assert (event["lease_id"], event["unit_id"], event["reason"]) == (grant.lease_id, "0", reason)
    backend.heartbeat("fed-celestia")
    assert finish(backend, backend.lease("fed-celestia")).accepted
    assert tick(tmp_path, graph, fleet).records["pull"] == record
    rows = events_at(tmp_path / "pins")
    assert [e["tier"] for e in rows if e["event"] == "io_read_end"] == ["ram"]
    assert tel.efficiency(rows)["federated"]["lease_expirations"] == 1


@pytest.mark.parametrize("exclusive", [False, True])
def test_offline_window_between_inventory_and_submit(tmp_path, exclusive, monkeypatch):
    with closing(fed.FederatedPullBackend(tmp_path, clock=Clock())) as b:
        for host in (HOST, PEER):
            b.register(profile(host, B, 10), KEY)
        fleet = fed.CompositeFleetBackend(Local(), b)
        graph = CampaignGraph({"pull": fed.batch_node([unit()], transferable=False,
                                                      exclusive="federated-routed" if exclusive else None)})
        b.clock.now += 119
        b.heartbeat(PEER)
        real = b.submit

        def cross_deadline(spec, *, after):
            assert spec.resource_req.placement == "host:fed-a"
            b.clock.now += 2
            return real(spec, after=after)

        with monkeypatch.context() as m:
            m.setattr(b, "submit", cross_deadline)
            record = tick(tmp_path, graph, fleet).records["pull"]
        assert b.lease(HOST) is None
        peer_recovers(tmp_path, graph, fleet, record.submission_id, PEER)
        rows = events_at(tmp_path / "pins")
        expired, = [e for e in rows if e["event"] == "federated_lease_expired"]
        assert (expired["host"], expired["attempt"], expired["sid"]) == (HOST, 1, record.submission_id)
        assert [e["host"] for e in rows if e["event"] == "federated_unit_completed"] == [PEER]


def test_ed25519_enrollment_and_no_hmac_downgrade(backend):
    token = backend.issue_invite(HOST)
    seed = bytes(range(32))
    public = wire.ed25519_public_key(seed)
    for invalid in (b"short", bytes(32), b"\x01" + bytes(31), b"\xff" * 32, "zz" * 32, 32):
        with pytest.raises(ValueError):
            backend.enroll(profile(HOST), invite_token=token, ed25519_public_key=invalid)
    enrollment = backend.enroll(profile(HOST), invite_token=token, ed25519_public_key=public.hex())
    key = bytes.fromhex(enrollment["session_key"])
    challenge = wire.CanaryChallenge.parse(enrollment["challenge"])
    cases = {u.unit_id: canary_case(u, reference_encode(u)) for u in challenge.cases}
    answer = wire.CanaryResult(challenge.challenge_id, HOST, cases)
    with pytest.raises(wire.WorkerRefused, match="canary"):
        backend.qualify(answer.signed(key))
    assert backend.qualify(replace(answer, signature_alg="ed25519").signed(seed)) == A
    assert backend.session_key(HOST) == key
    sid = submit(backend, [unit()], HOST, pinned=True)
    verdict = finish(backend, backend.lease(HOST), key=key)
    assert not verdict.accepted and verdict.quarantine_worker
    with pytest.raises(ValueError, match="no committed"):
        backend.output(sid, "0")
    backend.revoke_worker(HOST)
    assert tuple(backend._one("SELECT secret,receipt_pubkey FROM workers WHERE host=?", HOST)) == (None, None)


def test_signing_key_sources_and_restart(tmp_path):
    seed = bytes(range(32))
    path = tmp_path / "seed"
    path.write_text(seed.hex() + "\n")
    config = dict(receipt_algorithm="ed25519")
    for source in (dict(ed25519_seed_hex=seed.hex()), dict(ed25519_seed_file=str(path))):
        key, saved = daemon._receipt_key(config | source, {})
        assert key == seed and daemon._receipt_key(config | source, saved)[0] == seed
        assert seed.hex() not in json.dumps(saved)
    with pytest.raises(ValueError):
        daemon._receipt_key(config | dict(ed25519_seed_hex=seed.hex(), ed25519_seed_file=str(path)), {})
    with pytest.raises(ValueError):
        daemon._receipt_key({}, saved)


@pytest.mark.parametrize("bad", [
    None, dict(other=1), dict(max_body_bytes=0), dict(max_body_bytes=True), dict(lease_s=0), dict(yield_pause_s=-1),
    dict(affinity_hold_s=False), dict(max_unit_failures=1.5), dict(fail_pinned_on_yield=1),
    dict(state_dir="relative"), dict(blob_root="relative"), dict(relay=None),
    *(dict(relay=ADDRESS | fields) for fields in (
        dict(other=1), dict(host=""), dict(host="0.0.0.0"), dict(port=True), dict(port=65536),
        dict(allow_insecure_tunnel=1), dict(operator_token_env=""), dict(operator_token_env="PQ_MISSING_TEST"),
        dict(operator_token_file="/missing", operator_token_env="TOKEN"), dict(certfile="/missing"),
        dict(window_s=0), dict(handshake_timeout_s=.1), dict(max_nonces=False), dict(max_connections=-1))),
])
def test_invalid_config_fails_before_dry_run(tmp_path, monkeypatch, bad):
    monkeypatch.delenv("PQ_MISSING_TEST", raising=False)
    with pytest.raises(ValueError):
        campaign(monkeypatch, tmp_path, dict(federated=bad), lambda *_: pytest.fail("built an invalid graph"),
                 dry_run=True, federated_state_dir=tmp_path / "state")
    assert not (tmp_path / "state").exists()


def test_dry_run_validates_files_without_opening_state(tmp_path, monkeypatch):
    state = tmp_path / "state"
    file = tmp_path / "operator"
    settings = dict(state_dir=str(state), relay=ADDRESS | {"operator_token_file": str(file)})
    graph = CampaignGraph({"stage1": fed.batch_node([unit()])})
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: pytest.fail("opened SQLite"))
    monkeypatch.setattr(socket, "socket", lambda *_a, **_k: pytest.fail("opened a socket"))

    def preview(**fields):
        return campaign(monkeypatch, tmp_path, dict(federated=settings | fields), lambda *_: graph, dry_run=True)

    with pytest.raises(ValueError, match="operator_token_file"):
        preview()
    file.write_text("  \n")
    with pytest.raises(ValueError, match="operator token"):
        preview()
    file.write_text("token\n")
    for bad in (tmp_path / "missing", file):
        with pytest.raises(ValueError, match="blob_root"):
            preview(blob_root=str(bad))
    assert preview()["exit_code"] == preview(blob_root=str(tmp_path))["exit_code"] == 0
    assert not state.exists()


@pytest.mark.parametrize("execution", [{}, dict(federated=dict(relay=ADDRESS))])
def test_no_state_directory_keeps_the_local_backend(tmp_path, monkeypatch, execution):
    def refused(*args, **kwargs):
        pytest.fail("started a pull worker service")
    monkeypatch.setattr(fed, "FederatedPullBackend", refused)
    monkeypatch.setattr(socket, "socket", refused)
    graph = CampaignGraph({"stage1": Node(("local",))})
    assert campaign(monkeypatch, tmp_path, execution, lambda *_: graph, backend=Local())["exit_code"] == 0
    assert not list(tmp_path.rglob("federated.db"))


@pytest.fixture
def relays(monkeypatch):
    opened = []
    make_server = http_relay.make_server

    def listen(address, backend, **options):
        server = make_server(address, backend, **options)
        opened.append((server, backend))
        return server

    monkeypatch.setattr(http_relay, "make_server", listen)
    return opened


def test_early_failure_stops_relay_and_closes_database(tmp_path, monkeypatch, relays):
    def fail(*_):
        raise RuntimeError("graph refused")

    with pytest.raises(RuntimeError, match="graph refused"):
        campaign(monkeypatch, tmp_path, dict(federated=dict(state_dir=str(tmp_path / "state"), relay=ADDRESS)),
                 fail, backend=Local())
    (server, backend), = relays
    assert server.fileno() == -1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        backend.db.execute("SELECT 1")


def test_extreme_measurements_do_not_persist(tmp_path, monkeypatch, relays):
    state = tmp_path / "state"
    with closing(fed.FederatedPullBackend(state)) as b:
        for host in (HOST, PEER):
            b.register(profile(host), KEY)
        invite = b.issue_invite("fed-new")

    def complete(client, lease, **changes):
        receipt = wire.CompletionReceipt(lease, client.worker_id, "0", bytes_sha256hex(LEAF), len(LEAF), .0625, 8,
                                         decode_reference_leaf(LEAF)[0], 1, 4, 2, 20, 5, "nvme", False, client.clock())
        payload = receipt.payload() | changes
        return client.post("complete", receipt=payload | dict(signature=wire.sign_payload(payload, KEY)),
                           output_b64=base64.b64encode(LEAF).decode())

    def workers(*_):
        (server, _), = relays
        url = f"http://127.0.0.1:{server.server_port}"
        client = daemon.RelayClient(url, HOST, KEY)
        for field, value in (("power_envelope_w", 1e-310), ("storage_tier_gbps", 1e-310), ("vram_gib", 1e-310),
                             ("vram_gib", 1e19), ("vram_gib", float(2**63))):
            with pytest.raises(daemon.RelayHttpError, match="HTTP 400"):
                client.post("enroll", profile=asdict(profile("fed-new")) | {field: value}, invite_token=invite)
        with pytest.raises(daemon.RelayHttpError, match="HTTP 400"):
            client.post("heartbeat", profile=asdict(profile(HOST)) | {"driver_version": "2", "vram_gib": 1e19})
        lease = client.post("lease")["lease_id"]
        for changes in (dict(energy_joules=1e-310), dict(energy_joules=1.7e308), dict(compute_s=1.7e308),
                        dict(energy_joules=1e308, compute_s=1e-5), dict(fetch_s=1e-310), dict(upload_s=1e308),
                        dict(power_watts_avg=1e308)):
            with pytest.raises(daemon.RelayHttpError, match="HTTP 400"):
                complete(client, lease, **changes)
        client.post("yield", **asdict(wire.LeaseYield(lease, HOST, "wake", True)))
        peer = daemon.RelayClient(url, PEER, KEY)
        assert complete(peer, peer.post("lease")["lease_id"])["accepted"]

    monkeypatch.setattr(controller, "_await_change", workers)
    graph = CampaignGraph({"stage1": fed.batch_node([unit()])})
    execution = dict(federated=dict(state_dir=str(state), relay=ADDRESS))
    for _ in range(2):
        result = campaign(monkeypatch, tmp_path, execution, lambda *_: graph, backend=Local())
        assert (result["exit_code"], result["reason"]) == (0, "VERIFIED")
    with closing(fed.FederatedPullBackend(state)) as b:
        assert {HOST, PEER} <= set(b.host_capacity())
        assert b.output(result["attempts"]["stage1"]["id"], "0") == LEAF
        assert b.summary()["fleet"]["energy_joules"] == 20


def test_relay_shutdown_interrupts_partial_reads(tmp_path, monkeypatch, relays):
    reading, eof = threading.Event(), set()
    readinto = http_relay._RequestReader.readinto

    def observe(reader, buffer):
        reading.set()
        size = readinto(reader, buffer)
        if not size:
            eof.add(reader)
        return size

    monkeypatch.setattr(http_relay._RequestReader, "readinto", observe)
    with ExitStack() as clients, ExitStack() as stack:
        b = stack.enter_context(closing(fed.FederatedPullBackend(tmp_path)))
        controller._start_relay(stack, b, ("127.0.0.1", 0), blob_root=tmp_path)
        (server, _), = relays
        sampler, = (t for t in threading.enumerate() if t.name == "federated-relay")
        for prefix in (b"", b"POST /v1/enroll HTTP/1.1\r\nContent-Length: 60000\r\n\r\n", b"GET / HTTP/1.1\r\nX-A: "):
            reading.clear()
            client = clients.enter_context(socket.create_connection(server.server_address, timeout=10))
            assert reading.wait(10)
            if prefix:
                for chunk in (prefix, b"x", b"x"):
                    reading.clear()
                    client.sendall(chunk)
                    assert reading.wait(10)
        stack.close()
        # Each handler received EOF while the client was still open.
        assert len(eof) == 3 and not sampler.is_alive() and server.fileno() == -1
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            b.db.execute("SELECT 1")


def test_enrollment_read_deadline(relay, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(http_relay, "time", SimpleNamespace(monotonic=clock))
    readinto = http_relay._RequestReader.readinto

    def advance(reader, buffer):
        count = readinto(reader, buffer)
        if count and buffer[count - 1] == ord("x"):
            clock.now += 16
        return count

    monkeypatch.setattr(http_relay._RequestReader, "readinto", advance)
    with socket.create_connection((relay.origin.hostname, relay.origin.port), timeout=10) as client:
        client.sendall(b"POST /v1/enroll HTTP/1.1\r\nContent-Length: 100\r\n\r\nx")
        with http.client.HTTPResponse(client) as response:
            response.begin()
            assert response.status == 408


def test_unknown_local_job_ignores_pull_pool(tmp_path, monkeypatch):
    class Lost(Local):
        def check_worker(self, host, argv):
            return f"{host} {sys.executable}"

        def submit(self, spec, *, after):
            raise ConnectionError("submission not confirmed")

    def wait(backend, watched, seen, retry_after_s):
        assert seen is None and not watched
        return True

    monkeypatch.setattr(controller, "_await_change", wait)
    req = ResourceReq(cores=4, placement="x86_64")
    graph = CampaignGraph({name: Node((name,), resource_req=req) for name in ("local", "stage1")})
    result = campaign(monkeypatch, tmp_path, {}, lambda *_: graph, backend=Lost(), federated_state_dir=tmp_path / "state")
    assert (result["exit_code"], result["reason"]) == (4, "UNRESOLVED")
    assert result["attempts"]["local"]["state"] == JobState.UNKNOWN
    assert result["waiting"] == {"stage1": "host capacity busy"}


@pytest.mark.parametrize("paths", ["/python", {"x86_64": "/python"}, {"federated-pull": "/python"}, {"fed-a": "/python"}])
def test_pull_only_preflight(tmp_path, paths):
    with closing(fed.FederatedPullBackend(tmp_path)) as b:
        b.register(profile(HOST), KEY)
        fleet = fed.CompositeFleetBackend(Local(), b)
        graph = CampaignGraph({"wire": fed.batch_node([unit()])})
        verified = {}
        controller._preflight(graph, dict(execution=dict(python=paths, federated=dict(state_dir=str(tmp_path)))), fleet, verified)
        assert {host for host, _ in verified} == {HOST, "fed-pool"}


def test_schema_upgrade_preserves_active_hmac_job(tmp_path):
    clock = Clock()
    with closing(fed.FederatedPullBackend(tmp_path, clock=clock)) as b:
        b.register(profile(HOST), KEY)
        sid = submit(b, [unit()], HOST)
        b.sql("ALTER TABLE jobs DROP COLUMN submitted_at")
        b.sql("ALTER TABLE jobs DROP COLUMN finished_at")
        b.sql("ALTER TABLE workers DROP COLUMN receipt_pubkey")
    with closing(fed.FederatedPullBackend(tmp_path, clock=clock)) as b:
        assert b.session_key(HOST) == KEY
        assert finish(b, b.lease(HOST)).accepted
        assert b.output(sid, "0") == LEAF
        assert b.attempt_evidence(b.reconcile(sid.split("/")[0]))["native"] == dict(
            submit=clock(), start=clock(), finish=clock())


def test_direct_exclusive_submission_on_silent_worker(tmp_path):
    with closing(fed.FederatedPullBackend(tmp_path, clock=Clock())) as b:
        b.register(profile(HOST), KEY)
        req = fed.batch_resource_req([unit()], placement="host:" + HOST, exclusive="federated-routed")
        b.clock.now += 120
        record = b.submit(JobSpec(unit().node_key, fed.batch_argv([unit()]), req), after=())
        sid = record.submission_id
        assert b.poll([sid])[sid].failure == FailureClass.TRANSIENT_INFRA
        assert b.reconcile(record.node_key) == record and record.lease is None


def test_resolve_unknown_reclaims_pull_reservation(tmp_path, monkeypatch):
    state, out = tmp_path / "state", tmp_path / "out"
    with closing(fed.FederatedPullBackend(state)) as b:
        b.register(profile(HOST), KEY)

    def disconnected(*args, **kwargs):
        raise ConnectionError("submission not confirmed")

    monkeypatch.setattr(fed.FederatedPullBackend, "submit", disconnected)
    graph = CampaignGraph({"stage1": fed.batch_node([unit()], exclusive="federated-routed")},
                          root=out / "objects", prepare=lambda *_: {}, accept=lambda *_: {}, store=controller.CampaignStore)
    result = campaign(monkeypatch, tmp_path, {}, lambda *_: graph, backend=Local(), federated_state_dir=state)
    attempt = result["attempts"]["stage1"]
    assert result["exit_code"] == 4 and attempt["state"] == JobState.UNKNOWN
    with closing(fed.FederatedPullBackend(state)) as b:
        assert b.lease_owners()[HOST] == attempt["key"]
    resolution = controller.resolve_campaign(out, "stage1", backend=Local(), ledger=tmp_path / "ledger",
                                             records=tmp_path / "records", federated_state_dir=state)
    assert resolution["reason"] == "ABANDONED" and resolution["key"] == attempt["key"]
    assert controller.campaign_status(out)["attempts"]["stage1"]["state"] == JobState.FAILED
    with closing(fed.FederatedPullBackend(state)) as b:
        assert HOST not in b.lease_owners()
