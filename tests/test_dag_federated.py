"""Four xdist workers, one core and 2 GiB each. Only loopback traffic and CPU children."""

import base64
from contextlib import closing
from dataclasses import asdict, replace
import errno
import http.client
import os
from pathlib import Path
import signal
import socket
import sqlite3
import ssl
import struct
import subprocess
import sys
from threading import Barrier, Event, Thread
from types import SimpleNamespace

import pytest

from prismaquant import dag_federated_protocol as wire, dag_federated_backend as queue, dag_flux_backend
from prismaquant import pq_worker_daemon as daemon
from prismaquant.dag_federated_backend import CompositeFleetBackend, FederatedPullBackend, batch_argv, batch_node, batch_resource_req
from prismaquant.dag_federated_protocol import (
    CanaryResult, CapabilityTier as Tier, CompletionReceipt, LeaseYield, SidecarRef, TensorSliceRef, WorkerProfile,
    WorkUnitSpec, bytes_sha256hex, codec, loads,
)
from prismaquant.dag_federated_relay import make_server
from prismaquant.dag_federated_verify import (
    AsymmetricVerifier, CanaryQualifier, canary_case, decode_reference_leaf, encode_reference_leaf,
    reference_encode, score_weighted_mse, evaluate, resolve, output_leaf, minimum_completion_bytes,
)
from prismaquant.dag_graph import CampaignGraph, Node
from prismaquant.dag_protocol import (
    FailureClass, HostCapacity, JobSpec, JobState, JobStatus, ResourceReq, SubmissionRecord, eligible_hosts_for,
)
from prismaquant.dag_reconciler import ControllerLedger, Reconciler

A, B, Q = Tier
KEY = b"fixture"
NODE = "a" * 64
ROUTED = "routed_moe_encode"
DENSE = "dense_linear_encode"


class Clock:
    now = 3600
    def __call__(self):
        return self.now


def profile(host, tier=A, vram=16, speed=2):
    arch = "aarch64" if host == "fed-sparky" else "x86_64"
    return WorkerProfile(host, arch, arch + "-cuda", 1, vram, host == "fed-sparky", 4, 128 if host == "fed-sparky" else 24,
                         speed, 16, tier, (), "1", NODE, "remote" if host == "fed-friend-laptop" else "lan", 140)


def unit(i=0, op=ROUTED, **changes):
    weights = base64.b64encode(struct.pack("<4f", .25, 1.25, 2.25, 3.25)).decode()
    params = {}
    if op == "parity_verify":
        params["candidate_leaf_b64"] = base64.b64encode(encode_reference_leaf([0, 1, 2, 3], (2, 2))).decode()
    return replace(WorkUnitSpec(str(i), NODE, 1, "group", "layer", op, B if op == ROUTED else A, 4,
                                (), None, params, 8, 8, (2, 2), weights, (1, 2)), **changes)


def submit(backend, units, host="fed-sparky", *, pinned=False, key=NODE):
    spec = JobSpec(key, batch_argv(units, transferable=not pinned), batch_resource_req(units, placement="host:" + host))
    return backend.submit(spec, after=()).submission_id


def finish(backend, grant, i=0, *, damage=False, distortion=.0625, key=KEY):
    u = grant.units[i]
    raw = reference_encode(u)
    header = decode_reference_leaf(raw)[0]
    receipt = CompletionReceipt(grant.lease_id, grant.worker_id, u.unit_id, bytes_sha256hex(raw), len(raw),
                                distortion, 8, header, 1, 4, 2, 20, 5, "nvme", True, backend.clock()).signed(key)
    return backend.complete(receipt, raw + b"x" if damage else raw)


@pytest.fixture
def backend(tmp_path):
    with closing(FederatedPullBackend(tmp_path, clock=Clock(), hedge_min_elapsed_s=5)) as b:
        for p in (profile("fed-sparky", vram=128, speed=8), profile("fed-celestia"), profile("fed-trixie", B, 10)):
            b.register(p, KEY)
        yield b


class Local:
    def __init__(self):
        self.records = {}

    def host_capacity(self):
        return {"cpu": HostCapacity("cpu", "x86_64", "x86_64", 0, 4, 8)}

    def submit(self, spec, *, after):
        assert spec.resource_req.placement == "host:cpu"
        assert not spec.after_keys and not after
        self.records[spec.node_key] = SubmissionRecord(spec.node_key, f"{spec.node_key}/1/local")
        return self.records[spec.node_key]

    def reconcile(self, key):
        return self.records.get(key)

    def poll(self, ids):
        assert all(s.endswith("/local") for s in ids)
        return {s: JobStatus(JobState.SUCCEEDED) for s in ids}

    def reclaim_expired_leases(self, **kwargs):
        self.released = kwargs


def test_one_graph_restart_and_both_dependency_directions(backend, tmp_path):
    local = Local()
    fleet = CompositeFleetBackend(local, backend)
    graph = CampaignGraph({
        "plan": Node(("plan",)),
        "route": Node(batch_argv([unit()]), ("plan",), batch_resource_req([unit()], placement="host:fed-trixie")),
        "head": Node(batch_argv([unit(1, "output_head_encode")]), ("plan",),
                     ResourceReq(memory_gib=4, placement="federated-full", exclusive="federated-full")),
        "join": Node(("join",), ("route", "head")),
    })
    with closing(ControllerLedger(tmp_path / "controller")) as ledger:
        def tick():
            return Reconciler(graph, fleet, ledger, tmp_path / "pins").reconcile()
        assert set(tick().jobs) == {"plan"}
        state = tick()
        assert state.records["route"].submission_id == state.records["route"].node_key + "/1/fed-1"
        assert fleet.lease_owners()["fed-celestia"] == state.records["head"].node_key
        assert finish(backend, backend.lease("fed-celestia")).accepted
        grant = backend.lease("fed-trixie")
        backend.yield_lease(LeaseYield(grant.lease_id, "fed-trixie", "wake", True))
        cap = fleet.host_capacity()["fed-trixie"]
        assert cap.gpus == 0 and cap.host_only and cap.exclusive_pools == ("federated", "federated-routed")
        assert tick().jobs["route"].active
        assert finish(backend, backend.lease("fed-sparky")).accepted
        assert "fed-trixie" in fleet.lease_owners()
        assert tick().jobs["join"].active
        assert set(tick().accepted) == set(graph.nodes)
        assert set(fleet.lease_owners()) == {"fed-pool", "fed-trixie"}
        assert local.released
    with pytest.raises(ValueError, match="worker_id"):
        backend.register(profile("cpu"), KEY)


@pytest.mark.parametrize("op", [DENSE, "output_head_encode", "parity_verify", "embedding_encode"])
def test_tier_b_never_gets_full_work(backend, op):
    submit(backend, [unit(op=op)])
    assert backend.lease("fed-trixie") is None
    with pytest.raises(ValueError):
        unit(op=op, required_tier=B)
    assert backend.lease("fed-sparky").units[0].operation == op


def test_affinity_vram_and_tiers(backend):
    side = SidecarRef(NODE, "hot", 1, "gram", "/data/file")
    cached = replace(profile("fed-trixie", B, 10), cached_sidecar_digests=(NODE,), capability_tier=A)
    assert backend.heartbeat("fed-trixie", profile=cached)["tier"] == B
    submit(backend, [unit(), *(unit(i, layer_id="hot", sidecar=side) for i in range(1, 12))])
    assert [u.unit_id for u in backend.lease("fed-celestia", 4).units] == ["0"]
    # The cached worker gets the first choice even when a faster host pulls first.
    assert backend.lease("fed-sparky") is None
    assert [u.unit_id for u in backend.lease("fed-trixie", 2).units] == ["1", "2"]
    assert backend.lease("fed-trixie") is None
    assert len(backend.lease("fed-sparky", 6).units) == 6
    backend.register(profile("fed-limited"), KEY)
    backend.heartbeat("fed-limited", free_vram_gib=7)
    assert [u.unit_id for u in backend.lease("fed-limited", 5).units] == ["9", "10", "11"]
    assert wire.effective_tier_policy(profile("fed-sparky")).host_spill_gib == 0
    policy = wire.effective_tier_policy(cached, {"http": .5, "rdma": 11, "nvme": 5})
    assert policy.host_spill_gib == 24 and policy.storage_tiers == ("rdma", "nvme", "http")


@pytest.mark.parametrize("damage", [True, False])
def test_quarantine_releases_batch(backend, damage):
    backend.register(profile("fed-corrupt"), KEY)
    sid = submit(backend, [unit(), unit(1)], "fed-corrupt")
    grant = backend.lease("fed-corrupt", 2)
    verdict = finish(backend, grant, damage=damage, distortion=.0625 if damage else 0)
    assert verdict.quarantine_worker and not verdict.accepted
    for action in (lambda: backend.lease("fed-corrupt"), lambda: backend.heartbeat("fed-corrupt"), lambda: finish(backend, grant)):
        with pytest.raises(PermissionError):
            action()
    other = backend.lease("fed-sparky", 2)
    assert len(other.units) == 2
    for i in range(2):
        assert finish(backend, other, i).accepted
    assert backend.poll([sid])[sid].state == JobState.SUCCEEDED
    assert "fed-corrupt" in backend.lease_owners()
    assert backend.summary()["workers"]["fed-corrupt"]["quarantine_count"] == 1


def test_durable_hedge_and_telemetry(backend, tmp_path):
    sid = submit(backend, [unit(i) for i in range(10)])
    slow = backend.lease("fed-trixie")
    for _ in range(8):
        grant = backend.lease("fed-sparky")
        backend.clock.now += 1
        assert finish(backend, grant).accepted
    ninth = backend.lease("fed-celestia")
    assert backend.lease("fed-sparky") is None
    assert finish(backend, ninth).accepted
    with closing(FederatedPullBackend(tmp_path, clock=backend.clock, hedge_min_elapsed_s=10)) as recovered:
        assert recovered.accounting_record(NODE).submission_id == sid
        assert recovered.lease("fed-sparky") is None
        recovered.clock.now += 2
        hedge = recovered.lease("fed-sparky")
        assert hedge.is_hedge and hedge.units == slow.units
        assert finish(recovered, hedge).accepted
        assert finish(recovered, slow, damage=True).reason == "superseded"
        assert recovered.output(sid, "0") == reference_encode(unit())
        assert recovered.poll([sid])[sid].state == JobState.SUCCEEDED
        stats = loads((tmp_path / "federated_efficiency_summary.json").read_bytes())["fleet"]
        assert stats["work_per_joule"] == .05 and stats["cache_hit_rate"] == 1
        assert stats["ranked_bottlenecks"] == ["compute_s", "upload_s", "fetch_s"]
        assert stats["superseded"] == stats["hedges"] == stats["hedge_wins"] == 1
        events = [loads(line) for line in (tmp_path / "federated_telemetry.jsonl").read_bytes().splitlines()]
        assert [e["worker_id"] for e in events if e.get("unit_id") == "0" and e["event"] == "completed"] == ["fed-sparky"]


def test_simultaneous_hedge_completions(backend):
    sid = submit(backend, [unit(i) for i in range(10)])
    primary = backend.lease("fed-trixie")
    for _ in range(9):
        assert finish(backend, backend.lease("fed-celestia")).accepted
    backend.clock.now += 6
    hedge = backend.lease("fed-sparky")
    assert hedge.is_hedge
    barrier = Barrier(2, timeout=10)
    verdicts = {}

    def commit(grant):
        barrier.wait()
        verdicts[grant.worker_id] = finish(backend, grant)

    threads = [Thread(target=commit, args=(g,)) for g in (primary, hedge)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(v.reason for v in verdicts.values()) == ["superseded", "verified"]
    assert backend.output(sid, "0").endswith(bytes(range(4)))
    winner, = (h for h, v in verdicts.items() if v.accepted)
    assert backend.summary()["workers"][winner]["completed"] == 1


def test_peer_population_from_verified_workers(backend):
    for i, host in enumerate(("fed-sparky", "fed-celestia", "fed-trixie")):
        submit(backend, [unit(i)], host, key=str(i) * 64)
        assert finish(backend, backend.lease(host)).accepted
    backend.register(profile("fed-outlier"), KEY)
    submit(backend, [unit(4, params={"scale": 4})], "fed-outlier")
    result = finish(backend, backend.lease("fed-outlier"), distortion=(.25**2 + 2 * 1.25**2 + 1.75**2 + 2 * .75**2) / 6)
    assert result.accepted and result.norm_score == 1
    backend.register(profile("fed-fifth"), KEY)
    submit(backend, [unit(5)], "fed-fifth", key="5" * 64)
    assert finish(backend, backend.lease("fed-fifth")).accepted
    assert not backend.summary()["fleet"]["quarantine_count"]


def test_expiry_renewal_and_pin(backend):
    sid = submit(backend, [unit()], pinned=True)
    grant = backend.lease("fed-sparky")
    backend.clock.now += 100
    backend.heartbeat("fed-sparky", lease_ids=[grant.lease_id])
    backend.clock.now += 21
    assert backend.poll([sid])[sid].active
    backend.yield_lease(LeaseYield(grant.lease_id, "fed-sparky", "exit", True))
    assert backend.poll([sid])[sid].state == JobState.PENDING
    assert "fed-sparky" in backend.lease_owners()
    assert backend.summary()["fleet"]["failure_count"] == 0


def busy_session(backend, host):
    for _ in range(40):
        backend.clock.now += 15
        backend.heartbeat(host, user_active=True)


def test_existing_worker_ledger_migrates(tmp_path):
    with closing(sqlite3.connect(tmp_path / "federated.db")) as db, db:
        db.execute("""CREATE TABLE workers(host TEXT PRIMARY KEY, profile BLOB, secret BLOB, algorithm TEXT,
                      challenge BLOB, seen REAL, paused REAL, free REAL, affinity TEXT)""")
        db.execute("INSERT INTO workers VALUES (?,?,?,?,NULL,?,0,16,NULL)",
                   ("fed-a", codec.encoded(asdict(profile("fed-a"))), KEY, wire.HMAC, Clock.now))
    with closing(FederatedPullBackend(tmp_path, clock=Clock())) as b:
        assert b.session_key("fed-a") == KEY
        sid = submit(b, [unit()], "fed-a", pinned=True)
        grant = b.lease("fed-a")
        b.yield_lease(LeaseYield(grant.lease_id, "fed-a", "wake", True))
    with closing(FederatedPullBackend(tmp_path, clock=Clock())) as b:
        busy_session(b, "fed-a")
        assert b.poll([sid])[sid].state == JobState.PENDING
        assert b.lease("fed-a") is None
        b.heartbeat("fed-a")
        assert finish(b, b.lease("fed-a")).accepted
        assert b.attempts() == {(NODE, 1)}


def test_regrade_and_expired_lease(backend):
    submit(backend, [unit()])
    grant = backend.lease("fed-trixie")
    backend.clock.now += 121
    backend.heartbeat("fed-sparky")
    assert backend.host_capacity()["fed-sparky"].gpus == 0
    with pytest.raises(ValueError):
        finish(backend, grant)
    assert backend.lease("fed-sparky").units == grant.units
    challenge = backend.heartbeat("fed-sparky", profile=replace(profile("fed-sparky"), driver_version="2"))
    assert challenge["challenge"]["worker_id"] == "fed-sparky"
    with pytest.raises(PermissionError):
        backend.lease("fed-sparky")


@pytest.mark.parametrize("mode,expected", [
    ("exact", A), ("tie", B), ("far", Q), ("kernel", Q), ("missing", Q), ("bad-signature", Q),
    ("expired", Q), ("bpp", Q), ("wire", Q),
])
def test_grades(mode, expected):
    clock = Clock()
    qualifier = CanaryQualifier(clock=clock)
    p = profile("a")
    challenge = qualifier.issue(p)
    cases = {u.unit_id: canary_case(u, reference_encode(u)) for u in challenge.cases}
    leaf = challenge.cases[0]
    if mode in ("tie", "far"):
        raw = encode_reference_leaf([0, -2, 2, 4], leaf.wire_shape, 1.00001 if mode == "tie" else 2)
        cases[DENSE] = canary_case(leaf, raw)
    elif mode == "missing":
        del cases[ROUTED]
    elif mode == "kernel":
        cases[DENSE]["kernel_diffs"] = 1
    elif mode == "bpp":
        cases[DENSE]["bpp"] = 4
    elif mode == "wire":
        cases[DENSE]["output_b64"] = "bad"
    elif mode == "expired":
        clock.now = challenge.expires_at
    result = CanaryResult(challenge.challenge_id, "a", cases).signed(b"wrong" if mode == "bad-signature" else KEY)
    assert qualifier.grade(challenge, result, KEY) == expected
    assert qualifier.needs_regrade(p, replace(p, image_digest="0" * 64))
    assert qualifier.needs_regrade(p, replace(p, platform=p.arch + "-rocm"))


def test_scorer_and_verifier():
    assert score_weighted_mse([0] * 6, [1, 2, 3, 4, 5, 6], [1, 2], (2, 3)) == (14 + 2 * 77) / 9
    u = unit()
    raw = reference_encode(u)
    header, samples = decode_reference_leaf(raw)
    assert samples == (0, 1, 2, 3)
    receipt = CompletionReceipt("l", "h", "0", bytes_sha256hex(raw), len(raw), .0625, 8, header,
                                1, 1, 1, 1, 1, "ssd", False, 1).signed(KEY)
    verify = AsymmetricVerifier().verify
    assert verify(u, receipt, raw, KEY, peers=[.01, .011, .012]).reason == "peer_outlier_crosscheck"
    assert verify(u, receipt, raw, b"wrong").quarantine_worker
    for change in (dict(output_bytes=1), dict(bpp=9), dict(wire_header={}), dict(claimed_distortion=1)):
        assert verify(u, replace(receipt, **change).signed(KEY), raw, KEY).quarantine_worker
    vector = replace(u, wire_shape=(4,), reference_hessian_diag=(1, 2, 1, 2))
    verdict = verify(vector, receipt, raw, KEY)
    assert verdict.quarantine_worker and verdict.reason == "shape or bpp differs"


@pytest.mark.parametrize("raw", ['{"k":1,"k":0}', 'NaN', '-Infinity', '1e999'])
def test_strict_json(raw):
    with pytest.raises(ValueError):
        loads(raw)


@pytest.mark.parametrize("seed,public,message,signature", [
    ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", b"",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
     "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", b"\x72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
     "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
])
def test_rfc8032_section_7_1(monkeypatch, seed, public, message, signature):
    seed, public, signature = map(bytes.fromhex, (seed, public, signature))
    monkeypatch.setitem(sys.modules, "cryptography.hazmat.primitives.asymmetric.ed25519", None)
    assert wire.ed25519_public_key(seed) == public
    assert wire._ed25519_sign(message, seed) == signature
    assert wire._ed25519_verify(message, signature, public)


def test_ed25519_and_key_separation():
    seed = bytes(range(32))
    public = wire.ed25519_public_key(seed)
    signature = wire.sign_payload({"x": 1}, seed, "ed25519")
    assert wire.verify_signature({"x": 1}, signature, public, "ed25519")
    assert not wire.verify_signature({"x": 2}, signature, public, "ed25519")
    assert not wire.verify_signature({"x": 1}, signature, public)
    order = 2**252 + 27742317777372353535851937790883648493
    for bad in (wire.sign_payload({"x": 1}, public), "zz" * 64, signature[:-2], signature + "00",
                signature[:64] + order.to_bytes(32, "little").hex(), "ff" * 32 + signature[64:]):
        assert not wire.verify_signature({"x": 1}, bad, public, "ed25519")
    for bad in (seed[:-1], seed + b"x"):
        with pytest.raises(ValueError):
            wire.ed25519_public_key(bad)
        with pytest.raises(ValueError):
            wire.sign_payload({}, bad, "ed25519")
        assert not wire.verify_signature({"x": 1}, signature, bad, "ed25519")
    for bits in (2**255 - 19, 2**255 + 1, 2):
        with pytest.raises(ValueError):
            wire._point(bits.to_bytes(32, "little"))
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    except ImportError:
        return
    key = Ed25519PrivateKey.from_private_bytes(seed)
    assert key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw) == public
    raw = codec.encoded({"x": 1})
    key.public_key().verify(bytes.fromhex(signature), raw)
    assert wire.verify_signature({"x": 1}, key.sign(raw).hex(), public, "ed25519")


def test_closed_contract():
    for change in (dict(operation="sh"), dict(params={"x": []}), dict(attempt=True), dict(vram_estimate_gib=0),
                   dict(wire_shape=(4, False)), dict(reference_hessian_diag=(0, 0))):
        with pytest.raises(ValueError):
            unit(**change)
    for data in (dict(local_path="/a/../b"), dict(local_path="a/b"), dict(url="file:///x", byte_start=0, byte_end=2),
                 dict(local_path="/a", url="http://a", byte_start=0, byte_end=1),
                 dict(url="http://a", byte_start=1, byte_end=0), dict(url="http://a", byte_start=True, byte_end=1)):
        with pytest.raises(ValueError):
            TensorSliceRef(NODE, **data)
    assert WorkUnitSpec.parse(loads(codec.encoded(asdict(unit())))) == unit()


IDLE = daemon.GpuSample(12, 50, 40, ((42, "desktop"),))


def guard(sample=IDLE, **kwargs):
    return daemon.IdleGuard(SimpleNamespace(sample=lambda: sample), clock=Clock(), compositors=["desktop"], **kwargs)


def test_idle_signals():
    assert guard().idle(11)
    assert not guard().idle(12)
    assert not guard(replace(IDLE, temp_c=76)).idle(1)
    assert not guard(replace(IDLE, power_watts=141)).idle(1)
    assert not guard(quiet_hours=(2, 6)).idle(1)
    assert guard(quiet_hours=(23, 2)).idle(1)
    other = guard(replace(IDLE, processes=((97, "game"),)))
    assert not other.idle(1) and other.idle(1, (97,))
    assert not guard(None).idle(0)


def test_probes():
    api = SimpleNamespace(nvmlInit=lambda: None, nvmlDeviceGetHandleByIndex=lambda i: i, NVML_TEMPERATURE_GPU=0,
                          nvmlDeviceGetComputeRunningProcesses=lambda i: [],
                          nvmlDeviceGetGraphicsRunningProcesses=lambda i: [SimpleNamespace(pid=42)],
                          nvmlSystemGetProcessName=lambda pid: "desktop", nvmlDeviceGetTemperature=lambda i, k: 50,
                          nvmlDeviceGetPowerUsage=lambda i: 40000,
                          nvmlSystemGetDriverVersion=lambda: b"595",
                          nvmlDeviceGetMemoryInfo=lambda i: SimpleNamespace(free=12 << 30))
    assert daemon.NvmlProbe(nvml=api).sample() == replace(IDLE, driver_version="595")
    report = {"card0": {"VRAM Total Memory (B)": 16 << 30, "VRAM Total Used Memory (B)": 4 << 30,
                        "Temperature (Sensor edge) (C)": "50", "Average Graphics Package Power (W)": 40},
              "system": {"PID 42": {"Process Name": "desktop"}}}
    assert daemon.RocmSmiProbe(run=lambda *args: codec.encoded(report)).sample() == IDLE
    xml = """<smi><gpu><fb_memory_usage><free>12288 MiB</free></fb_memory_usage>
        <temperature><gpu_temp>50 C</gpu_temp></temperature><power_readings><power_draw>40 W</power_draw></power_readings>
        <processes><process_info><pid>42</pid><process_name>desktop</process_name></process_info></processes></gpu></smi>"""
    assert daemon.NvidiaSmiProbe(run=lambda *args: xml).sample() == IDLE


@pytest.fixture
def relay(backend, tmp_path):
    with make_server(("127.0.0.1", 0), backend, operator_token="operator",
                     blob_root=tmp_path, max_body_bytes=8192) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            yield daemon.RelayClient(url, "fed-sparky", KEY, clock=backend.clock)
        finally:
            server.shutdown()
            thread.join()


def request(client, path, raw=b"", headers=None, method="POST"):
    conn = http.client.HTTPConnection(client.origin.hostname, client.origin.port, timeout=10)
    try:
        conn.request(method, path, raw, headers if headers is not None else client.headers(method, path, raw))
        response = conn.getresponse()
        response.read()
        return response.status
    finally:
        conn.close()


def test_envelope_and_limits(relay):
    path = "/v1/heartbeat"
    raw = b"{}"
    headers = relay.headers("POST", path, raw)
    assert request(relay, path, raw, headers) == 200
    assert request(relay, path, raw, headers) == 403
    assert request(relay, path, raw, relay.headers("POST", path, raw, stamp=1)) == 403
    assert request(relay, path, raw, relay.headers("POST", path, b"x")) == 403
    for data in (b'{"k":0,"k":1}', b'{"free_vram_gib":NaN}'):
        assert request(relay, path, data) == 400
    assert request(relay, path, b"x" * 8193) == 413
    assert request(relay, path, headers={"Content-Length": "-1"}) == 413
    assert request(relay, "/v1/status", method="GET") == 403
    assert request(relay, "/v1/status", headers={"Authorization": "Bearer operator"}, method="GET") == 200
    with pytest.raises(PermissionError):
        relay.post("enroll", invite_token="bad", profile=asdict(profile("fed-bad")))


def test_transports_and_cache(tmp_path, relay):
    data = b"abcdef"
    name = bytes_sha256hex(data)
    path = tmp_path / name
    path.write_bytes(data)
    url = f"http://127.0.0.1:{relay.origin.port}/v1/blob/{name}"
    ref = TensorSliceRef(bytes_sha256hex(b"bcd"), url=url, byte_start=1, byte_end=3)
    assert daemon.read_source(ref, client=relay) == b"bcd"
    with pytest.raises(ValueError, match="mismatch"):
        daemon.read_source(replace(ref, expected_sha256=NODE), client=relay)
    assert request(relay, "/v1/blob/../x", method="GET") == 400
    local = TensorSliceRef(name, local_path=str(path))
    with pytest.raises(daemon.SourceAccessError):
        daemon.read_source(local)
    roots = (tmp_path,)
    assert daemon.read_source(local, allowed_local_roots=roots) == data
    link = tmp_path / NODE
    link.symlink_to(path)
    with pytest.raises(OSError):
        daemon.read_source(replace(local, local_path=str(link)), allowed_local_roots=roots)
    assert request(relay, "/v1/blob/" + NODE, method="GET") == 500
    cache = daemon.SidecarLruCache(tmp_path / "cache", 4 / 2**30)
    def get(data):
        digest = bytes_sha256hex(data)
        p = tmp_path / digest
        p.write_bytes(data)
        return cache.get(SidecarRef(digest, "l", len(data), "gram", str(p)), allowed_local_roots=roots)
    assert get(b"aa") == (b"aa", False)
    get(b"bb")
    os.utime(cache.root / bytes_sha256hex(b"bb"), (1, 1))
    assert get(b"aa") == (b"aa", True)
    get(b"cc")
    assert {p.read_bytes() for p in cache.entries()} == {b"aa", b"cc"}
    assert sum(p.stat().st_size for p in cache.entries()) <= 4


@pytest.mark.parametrize("wake", [True, False])
def test_real_child_yield_over_http(backend, relay, tmp_path, wake):
    p = profile("fed-friend-laptop", vram=8)
    relay.worker_id = p.worker_id
    data = relay.post("enroll", profile=asdict(p), invite_token=backend.issue_invite(p.worker_id))
    relay.key = bytes.fromhex(data["session_key"])
    with pytest.raises(PermissionError):
        relay.post("lease")
    worker = daemon.WorkerDaemon(relay, p, guard(), daemon.SidecarLruCache(tmp_path / "cache", 1),
                                 sleep_fn=lambda _: None)
    assert worker.qualify(wire.CanaryChallenge.parse(data["challenge"]))
    sid = submit(backend, [unit()], p.worker_id)
    children = []
    def spawn(argv, **options):
        assert argv[3:5] == ["prismaquant.pq_worker_daemon", "--run-child-spec"]
        code = "import signal; signal.pause()" if wake else "raise SystemExit(75)"
        child = subprocess.Popen([sys.executable, "-c", code], **options)
        children.append(child)
        if wake:
            worker.guard.probe.sample = lambda: replace(IDLE, processes=((426, "game"),))
        else:
            child.wait(timeout=10)
        return child
    worker.child = lambda u, g, **kw: daemon.run_child(u, g, popen=spawn, **kw)
    post = relay.post
    def observed(action, **params):
        if action == "yield":
            assert children[0].returncode == (-15 if wake else 75)
            with pytest.raises(ProcessLookupError):
                os.killpg(children[0].pid, 0)
            assert params["vram_released"]
        return post(action, **params)
    relay.post = observed
    assert worker.step() == {"released": True}
    assert backend.lease(p.worker_id) is None
    stats = backend.summary()["fleet"]
    assert stats["failure_count"] == 0 and stats["yield_count"] == 1
    assert finish(backend, backend.lease("fed-celestia")).accepted
    assert backend.poll([sid])[sid].state == JobState.SUCCEEDED


def test_http_complete(backend, relay, tmp_path):
    sid = submit(backend, [unit()])
    worker = daemon.WorkerDaemon(relay, profile("fed-sparky"), guard(), daemon.SidecarLruCache(tmp_path / "cache", 1),
                                 sleep_fn=lambda _: None)
    assert worker.step()["accepted"]
    assert backend.output(sid, "0").endswith(b"\n\x00\x01\x02\x03")
    assert relay.post("lease") is None


@pytest.mark.parametrize("fault,reason", [
    ("missing", "relay returned HTTP 404"), ("corrupt", "relay returned HTTP 400"),
    ("range", "relay returned HTTP 416"), ("outside", "source outside allowed roots"),
    ("large", "relay returned HTTP 413"), ("denied", "PermissionError"),
])
def test_input_and_upload_failures_are_bounded(tmp_path, backend, relay, fault, reason):
    data = b"abcd"
    digest = bytes_sha256hex(data)
    url = f"http://127.0.0.1:{relay.origin.port}/v1/blob/{digest}"
    path = tmp_path / digest
    if fault == "corrupt":
        path.write_bytes(b"abcdx")
    if fault == "range":
        path.write_bytes(data)
    def encode(u, *a, **kw):
        if fault == "denied":
            raise PermissionError(errno.EACCES, "private data", "/private/path")
        return reference_encode(u), 1., 1.
    if fault == "large":
        weights = base64.b64encode(struct.pack("<f", 1.25) * 8192).decode()
        u = unit(reference_weights_b64=weights, weights_sha256=None, wire_shape=(4096, 2))
    elif fault == "denied":
        u = unit()
    else:
        source = dict(local_path=str(path)) if fault == "outside" else dict(url=url)
        u = unit(sidecar=SidecarRef(digest, "layer", 5 if fault == "range" else 4, "gram", **source))
    sid = submit(backend, [u], pinned=True)
    worker = daemon.WorkerDaemon(relay, profile(relay.worker_id), guard(), daemon.SidecarLruCache(tmp_path / "cache", 1),
                                 child=encode)
    for _ in range(3):
        assert worker.step() == {"failed": True}
    assert backend.poll([sid])[sid] == JobStatus(JobState.FAILED, FailureClass.TRANSIENT_INFRA, reason)
    assert backend._one("SELECT fail_count FROM units")[0] == 3
    healthy = submit(backend, [unit()], key="b" * 64)
    worker.child = lambda u, *a, **kw: (reference_encode(u), 1., 1.)
    assert worker.step()["accepted"]
    assert backend.poll([healthy])[healthy].state == JobState.SUCCEEDED


@pytest.mark.parametrize("error", [BrokenPipeError, ConnectionResetError])
def test_relay_rejects_before_upload_finishes(relay, monkeypatch, error):
    send = http.client.HTTPConnection.request
    def interrupted(conn, method, path, body, headers):
        send(conn, method, path, b"", headers | {"Content-Length": str(len(body))})
        raise error
    monkeypatch.setattr(http.client.HTTPConnection, "request", interrupted)
    with pytest.raises(daemon.RelayHttpError) as exc:
        relay.request("POST", "/v1/complete", b"x" * 8193)
    assert exc.value.status == 413


def test_submission_limits_include_both_encodings(tmp_path):
    with closing(FederatedPullBackend(tmp_path, max_body_bytes=6800)) as b:
        b.register(profile("fed-sparky"), KEY)
        ref = TensorSliceRef(NODE, local_path="/data/weights")
        u = unit(tensor_slices=(ref,), reference_weights_b64=None, weights_sha256=NODE, wire_shape=(2048, 2))
        for bad in (replace(u, wire_shape=(2500, 2)), replace(u, operation="routed_expert_cost_eval")):
            with pytest.raises(ValueError, match="unit leaf exceeds relay body limit"):
                submit(b, [bad])
        assert not b.attempts()
        assert submit(b, [u])


def test_parity_upload_sizes_only_the_report(backend):
    ref = TensorSliceRef(NODE, local_path="/data/weights")
    u = unit(op="parity_verify", wire_shape=(4096, 4096), tensor_slices=(ref,), weights_sha256=NODE,
             reference_weights_b64=None, reference_hessian_diag=(1,) * 4096, params={},
             candidate_leaf=TensorSliceRef("b" * 64, local_path="/data/candidate"))
    assert minimum_completion_bytes(u) < backend.max_body_bytes == 16 << 20
    assert submit(backend, [u])


@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, "full"), PermissionError(errno.EACCES, "disk")])
def test_controller_io_fault_backs_off(tmp_path, backend, relay, monkeypatch, error):
    sid = submit(backend, [unit()], pinned=True)
    def offline(*a, **kw):
        raise error
    monkeypatch.setattr(backend, "complete", offline)
    worker = daemon.WorkerDaemon(relay, profile(relay.worker_id), guard(), daemon.SidecarLruCache(tmp_path / "cache", 1),
                                 child=lambda u, *a, **kw: (reference_encode(u), 1., 1.), clock=backend.clock)
    with pytest.raises(daemon.RelayHttpError) as exc:
        worker.step()
    assert exc.value.status == 500
    assert backend.poll([sid])[sid].state == JobState.RUNNING
    assert not backend.summary()["fleet"]["failure_count"]
    grant = backend._one("SELECT lease FROM pulls")[0]
    relay.key = b"wrong"
    post, actions = relay.post, []
    def observe(action, **kwargs):
        actions.append(action)
        return post(action, **kwargs)
    relay.post = observe
    with pytest.raises(daemon.RelayAuthError):
        worker.execute(wire.LeaseGrant(grant, relay.worker_id, (unit(),), backend.clock() + 120))
    assert actions == ["complete"]


def tick(tmp, graph, fleet):
    with closing(ControllerLedger(tmp / "ledger")) as ledger:
        return Reconciler(graph, fleet, ledger, tmp / "pins").reconcile()


def test_receipt_conflict_is_local_to_revised_job(tmp_path, backend):
    fleet = CompositeFleetBackend(Local(), backend)
    receipt = tmp_path / "r.json"
    first = CampaignGraph({"wire": batch_node([unit()], receipt=receipt)})
    tick(tmp_path, first, fleet)
    assert finish(backend, backend.lease("fed-sparky")).accepted
    assert "wire" in tick(tmp_path, first, fleet).accepted
    original = receipt.read_bytes()
    revised = CampaignGraph({"wire": batch_node([unit(1)], receipt=receipt)})
    sid = tick(tmp_path, revised, fleet).records["wire"].submission_id
    assert finish(backend, backend.lease("fed-sparky")).accepted
    other = CampaignGraph({"other": Node(("local",))})
    assert tick(tmp_path, other, fleet).jobs["other"].active
    status = tick(tmp_path, revised, fleet).jobs["wire"]
    assert status.failure == FailureClass.CONTRACT_FAILURE and "conflicting artifact" in status.detail
    assert backend.poll([sid])[sid] == status
    assert "other" in tick(tmp_path, other, fleet).accepted and receipt.read_bytes() == original


def test_publish_after_disk_recovers(tmp_path, backend, relay, monkeypatch):
    receipt = tmp_path / "r.json"
    graph = CampaignGraph({"wire": batch_node([unit()], receipt=receipt)})
    fleet = CompositeFleetBackend(Local(), backend)
    sid = tick(tmp_path, graph, fleet).records["wire"].submission_id
    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "full")
    worker = daemon.WorkerDaemon(relay, profile(relay.worker_id), guard(), daemon.SidecarLruCache(tmp_path / "cache", 1),
                                 child=lambda u, *a, **kw: (reference_encode(u), 1., 1.))
    with monkeypatch.context() as faults:
        faults.setattr(queue, "publish_atomic", full)
        assert worker.step()["accepted"]
        assert backend.output(sid, "0") == reference_encode(unit())
        assert tick(tmp_path, graph, fleet).jobs["wire"].state == JobState.RUNNING
        assert not receipt.exists() and not backend._one("SELECT published FROM jobs")[0]
        other = CampaignGraph({"other": Node(("local",))})
        assert tick(tmp_path, other, fleet).jobs["other"].active
        assert "other" in tick(tmp_path, other, fleet).accepted
    assert "wire" in tick(tmp_path, graph, fleet).accepted
    assert loads(receipt.read_bytes())["units"]["0"]["output_sha256"] == bytes_sha256hex(reference_encode(unit()))


def test_inventory_wait_and_resume(tmp_path):
    with closing(FederatedPullBackend(tmp_path, clock=Clock())) as b:
        fleet = CompositeFleetBackend(Local(), b)
        graph = CampaignGraph({"pull": batch_node([unit()], transferable=False), "plan": Node(("local",))})
        state = tick(tmp_path, graph, fleet)
        assert state.waiting == {"pull": "host capacity busy"} and state.waiting_for_lease
        assert state.jobs["plan"].active
        b.register(profile("fed-a"), KEY)
        b.clock.now += 121
        state = tick(tmp_path, graph, fleet)
        assert "plan" in state.accepted and state.waiting_for_lease
        b.heartbeat("fed-a")
        assert tick(tmp_path, graph, fleet).jobs["pull"].active
        grant = b.lease("fed-a")
        previous = fleet.reclaim_expired_leases
        def race(**kw):
            previous(**kw)
            b.yield_lease(LeaseYield(grant.lease_id, grant.worker_id, "wake", True))
            fleet.reclaim_expired_leases = previous
        fleet.reclaim_expired_leases = race
        assert tick(tmp_path, graph, fleet).jobs["pull"].active
        for _ in range(5):
            busy_session(b, "fed-a")
            assert tick(tmp_path, graph, fleet).jobs["pull"].state == JobState.PENDING
            assert "fed-a" in b.lease_owners()
            b.heartbeat("fed-a")
            grant = b.lease("fed-a")
            b.yield_lease(LeaseYield(grant.lease_id, grant.worker_id, "wake", True))
            assert tick(tmp_path, graph, fleet).jobs["pull"].state == JobState.PENDING
        busy_session(b, "fed-a")
        assert tick(tmp_path, graph, fleet).jobs["pull"].state == JobState.PENDING
        b.heartbeat("fed-a")
        assert finish(b, b.lease("fed-a")).accepted
        assert "pull" in tick(tmp_path, graph, fleet).accepted
        assert len(b.attempts()) == 1 and b.summary()["fleet"]["yield_count"] == 6
        assert not b.summary()["fleet"]["failure_count"]


@pytest.mark.parametrize("lease_s,beat", [(120, 15), (6, 2)])
def test_busy_heartbeat_across_six_sessions(backend, relay, tmp_path, lease_s, beat):
    backend.lease_s = lease_s
    host = relay.worker_id
    graph = CampaignGraph({"pull": batch_node([unit()], placement="host:" + host, transferable=False)})
    sid = tick(tmp_path, graph, backend).records["pull"].submission_id
    worker = daemon.WorkerDaemon(relay, profile(host), guard(), daemon.SidecarLruCache(tmp_path / "cache", 1),
                                 child=lambda *a, **k: None, clock=backend.clock)
    with pytest.raises(ValueError):
        backend.heartbeat(host, user_active=1)
    post, actions = relay.post, []
    def observe(action, **data):
        actions.append((action, data))
        return post(action, **data)
    relay.post = observe
    for _ in range(6):
        assert worker.step() == {"released": True}
        worker.guard = guard(replace(IDLE, processes=((97, "game"),)))
        actions.clear()
        worker.step()
        worker.step()
        for _ in range(600 // beat):
            backend.clock.now += beat
            worker.step()
            row = backend._one("SELECT seen,busy,yielded FROM workers WHERE host=?", host)
            assert tuple(row) == (backend.clock(), 1, 1)
            assert host in backend.lease_owners() and backend.lease(host) is None
        assert actions == [("heartbeat", {"free_vram_gib": 0., "user_active": True})] * (1 + 600 // beat)
        assert tick(tmp_path, graph, backend).jobs["pull"].state == JobState.PENDING
        worker.guard = guard()
    worker.child = lambda u, *a, **k: (reference_encode(u), 5., 1.)
    assert worker.step()["accepted"]
    assert "pull" in tick(tmp_path, graph, backend).accepted
    assert backend.attempts() == {(sid.split("/")[0], 1)}
    assert tuple(backend._one("SELECT busy,yielded FROM workers WHERE host=?", host)) == (0, 0)


def peer_recovers(tmp_path, graph, fleet, sid, peer):
    backend = fleet.federated
    assert backend.poll([sid])[sid].failure == FailureClass.TRANSIENT_INFRA
    retry = tick(tmp_path, graph, fleet)
    assert retry.records["pull"].previous == (sid,)
    assert finish(backend, backend.lease(peer)).accepted
    assert set(tick(tmp_path, graph, fleet).accepted) == set(graph.nodes)


@pytest.mark.parametrize("event", ["sigterm", "user_then_power_off", "none", "error", "invalid"])
def test_fixed_job_after_silent_yield(tmp_path, backend, relay, event):
    host, peer = "fed-trixie", "fed-celestia"
    relay.worker_id = host
    fleet = CompositeFleetBackend(Local(), backend)
    graph = CampaignGraph({"pull": batch_node([unit()], transferable=False, eligible_hosts=(host, peer))})
    sid = tick(tmp_path, graph, fleet).records["pull"].submission_id
    def interrupt(*args, stop_event, **kwargs):
        if event == "sigterm":
            stop_event.set()
    worker = daemon.WorkerDaemon(relay, profile(host, B, 10), guard(), daemon.SidecarLruCache(tmp_path / "cache", 1),
                                 child=interrupt, clock=backend.clock)
    assert worker.step() == {"released": True}
    if event == "user_then_power_off":
        worker.guard.probe.sample = lambda: replace(IDLE, processes=((97, "game"),))
        for _ in range(40):
            backend.clock.now += 15
            worker.step()
    def broken_probe():
        if event == "error":
            raise subprocess.CalledProcessError(18, "nvidia-smi")
        if event == "invalid":
            return replace(IDLE, free_vram_gib=0, power_watts=float("nan"))
    last = backend.clock()
    worker.guard.probe.sample = broken_probe
    backend.clock.now += 119
    if event in ("none", "error", "invalid"):
        worker.step()
    assert backend._one("SELECT seen FROM workers WHERE host=?", host)[0] == last
    backend.heartbeat(peer)
    assert backend.poll([sid])[sid].state == JobState.PENDING
    backend.clock.now += 1
    peer_recovers(tmp_path, graph, fleet, sid, peer)


@pytest.mark.parametrize("change", ["quarantine", "regrade", "revoke", "offline", "busy"])
@pytest.mark.parametrize("mode", ["movable", "fixed", "exclusive"])
def test_state_change_before_submit(tmp_path, change, mode):
    host = "fed-a"
    with closing(FederatedPullBackend(tmp_path, clock=Clock())) as b:
        b.register(profile(host), KEY)
        fleet = CompositeFleetBackend(Local(), b)
        graph = CampaignGraph({
            "pull": batch_node([unit()], transferable=mode == "movable", estimated_duration_s=900,
                               exclusive="federated-routed" if mode == "exclusive" else None),
            "local": Node(("local",)),
        })
        submit_job, challenge = b.submit, None
        def race(spec, *, after):
            nonlocal challenge
            assert not fleet.local.records and spec.resource_req.placement == "host:" + host
            if change in ("quarantine", "regrade"):
                challenge = b.heartbeat(host, profile=replace(profile(host), driver_version="2"))["challenge"]
                if change == "quarantine":
                    assert b.qualify(CanaryResult(challenge["challenge_id"], host, {}).signed(KEY)) == Q
            elif change == "revoke":
                b.revoke_worker(host)
            elif change == "offline":
                b.clock.now += 600
            else:
                b.heartbeat(host, user_active=True)
            return submit_job(spec, after=after)
        b.submit = race
        state = tick(tmp_path, graph, fleet)
        b.submit = submit_job
        assert state.jobs["pull"].state == state.jobs["local"].state == JobState.PENDING
        assert state.records["local"].node_key in fleet.local.records
        if mode != "movable" and change in ("quarantine", "revoke", "offline"):
            b.register(profile("fed-b"), KEY)
            return peer_recovers(tmp_path, graph, fleet, state.records["pull"].submission_id, "fed-b")
        if change in ("quarantine", "regrade", "revoke"):
            b.clock.now += 121 if mode == "movable" else 119
        again = tick(tmp_path, graph, fleet)
        assert "local" in again.accepted and again.jobs["pull"].state == JobState.PENDING
        key = KEY
        if change in ("quarantine", "revoke"):
            enrollment = b.enroll(profile(host), invite_token=b.allow_reenroll(host))
            key, challenge = bytes.fromhex(enrollment["session_key"]), enrollment["challenge"]
        if challenge:
            challenge = wire.CanaryChallenge.parse(challenge)
            cases = {u.unit_id: canary_case(u, reference_encode(u)) for u in challenge.cases}
            assert b.qualify(CanaryResult(challenge.challenge_id, host, cases).signed(key)) == A
        b.heartbeat(host)
        assert finish(b, b.lease(host), key=key).accepted
        assert "pull" in tick(tmp_path, graph, fleet).accepted
        assert len(b.attempts()) == 1


@pytest.mark.parametrize("event", ["enroll", "regrade", "revoke"])
def test_fixed_job_during_challenge(backend, event):
    host = "fed-new"
    if event == "enroll":
        backend.enroll(profile(host), invite_token=backend.issue_invite(host))
    else:
        backend.register(profile(host), KEY)
        backend.acquire_exclusive_lease(host, NODE, 600)
        backend.heartbeat(host, profile=replace(profile(host), driver_version="2"))
    sid = submit(backend, [unit()], host, pinned=True)
    backend.clock.now += 119
    assert backend.poll([sid])[sid].state == JobState.PENDING
    if event == "revoke":
        backend.revoke_worker(host)
        assert backend._one("SELECT failure FROM jobs WHERE sid=?", sid)[0] == FailureClass.TRANSIENT_INFRA
        assert backend.lease_owners()[host] == "__worker_unavailable__"
        assert backend.reconcile(NODE).lease is None
    else:
        backend.clock.now += 1
    assert backend.poll([sid])[sid].failure == FailureClass.TRANSIENT_INFRA


@pytest.mark.parametrize("movable", [False, True])
def test_unassigned_pool_binds_only_on_qualified_pull(backend, movable):
    units = [unit(), unit(1, op=DENSE)]
    hosts = ("fed-celestia", "fed-trixie", "fed-new")
    backend.revoke_worker("fed-celestia")
    req = replace(batch_resource_req(units, eligible_hosts=hosts), cores=4)
    sid = backend.submit(JobSpec(NODE, batch_argv(units, transferable=movable), req), after=()).submission_id
    assert backend.poll([sid])[sid].state == JobState.PENDING
    assert backend._one("SELECT host FROM jobs")[0] == queue.POOL
    assert backend.lease("fed-sparky") is backend.lease("fed-trixie") is None
    backend.register(replace(profile("fed-new"), cores=3), KEY)
    assert backend.lease("fed-new") is None
    data = backend.enroll(profile("fed-celestia"), invite_token=backend.allow_reenroll("fed-celestia"))
    challenge = wire.CanaryChallenge.parse(data["challenge"])
    key = bytes.fromhex(data["session_key"])
    cases = {u.unit_id: canary_case(u, reference_encode(u)) for u in challenge.cases}
    assert backend.qualify(CanaryResult(challenge.challenge_id, "fed-celestia", cases).signed(key)) == A
    backend.heartbeat("fed-celestia", free_vram_gib=3)
    assert backend.lease("fed-celestia") is None
    backend.heartbeat("fed-celestia", free_vram_gib=4)
    for _ in units:
        assert finish(backend, backend.lease("fed-celestia"), key=key).accepted
    assert backend._one("SELECT host FROM jobs")[0] == (queue.POOL if movable else "fed-celestia")
    assert backend.poll([sid])[sid].state == JobState.SUCCEEDED


def test_real_flux_inventory_and_hooks(backend, tmp_path):
    local = dag_flux_backend.FluxBackend(Path.cwd(), tmp_path / "native")
    fleet = CompositeFleetBackend(local, backend)
    caps = fleet.host_capacity()
    for placement in ("gpu", "portable", "unified-memory", "aarch64", "x86_64", "aarch64-cuda", "cuda", "rocm"):
        req = ResourceReq(placement=placement, gpus=int(placement not in ("portable", "x86_64")))
        assert eligible_hosts_for(req, caps) == eligible_hosts_for(req, local.host_capacity())
    for h in backend.host_capacity():
        c = caps[h]
        assert c.host_only and c.gpus == 0 and (c.arch, c.platform) == ("federated", "federated-pull")
        assert fleet.check_worker(h, ("/venv/python", "--check-worker", "host")) == f"{h} /venv/python"
    assert fleet.check_worker("fed-sparky", ()) == "aarch64"
    calls = []
    local.wait = lambda ids, timeout: calls.append((ids, timeout))
    local.attempt_evidence = lambda record: calls.append(record.submission_id)
    local.map_checks = lambda fn, items: [fn(i) for i in items]
    local.check_shares = calls.append
    sid = submit(backend, [unit()])
    native = NODE + "/1/native"
    fleet.wait([sid, native], 10)
    fleet.attempt_evidence(SubmissionRecord(NODE, native))
    fleet.map_checks(fleet.check_shares, ["sparky", "fed-sparky"])
    assert calls == [([native], 1), native, "sparky"]
    assert fleet.attempt_evidence(SubmissionRecord(NODE, sid)) == {}
    with pytest.raises(ValueError, match="local host"):
        fleet.submit(JobSpec("b" * 64, batch_argv([unit()]), ResourceReq(placement="host:sparky")), after=())


@pytest.mark.parametrize("op,peak", [(ROUTED, 12), (DENSE, 4)])
def test_admission(tmp_path, op, peak):
    with closing(FederatedPullBackend(tmp_path, clock=Clock())) as b:
        b.register(profile("fed-small", B, 10), KEY)
        graph = CampaignGraph({"pull": batch_node([unit(op=op, vram_estimate_gib=peak)], transferable=False)})
        assert tick(tmp_path, graph, b).waiting_for_lease
        b.register(profile("fed-large", A, 100), KEY)
        assert tick(tmp_path, graph, b).jobs["pull"].active
        assert b.lease("fed-small") is None
        assert b.lease("fed-large").units[0].operation == op
        intent = loads(next((tmp_path / "pins/intents").glob("*.json")).read_bytes())
        assert intent["chosen_hosts"] == ["fed-large"]


def test_worker_namespace_invites_and_lost_session(backend, relay):
    for host in ("dl380g10", "sparky", "fed-pool", "fed--x"):
        with pytest.raises(ValueError):
            backend.register(profile(host), KEY)
        with pytest.raises(ValueError):
            backend.issue_invite(host)
    with pytest.raises(ValueError):
        backend.acquire_exclusive_lease("fed-pool", NODE, 10)
    with pytest.raises(ValueError):
        submit(backend, [unit()], "fed-pool")
    host = relay.worker_id = "fed-invited"
    p = profile(host)
    token = backend.issue_invite(host, ttl_s=1)
    backend.clock.now += 1
    with pytest.raises(PermissionError):
        backend.enroll(p, invite_token=token)
    token = backend.issue_invite(host)
    with pytest.raises(PermissionError):
        backend.enroll(profile("fed-other"), invite_token=token)
    data = relay.post("enroll", profile=asdict(p), invite_token=token)
    relay.key = bytes.fromhex(data["session_key"])
    challenge = wire.CanaryChallenge.parse(data["challenge"])
    cases = {u.unit_id: canary_case(u, reference_encode(u)) for u in challenge.cases}
    backend.clock.now = challenge.expires_at
    response = relay.post("canary", **asdict(CanaryResult(challenge.challenge_id, host, cases).signed(relay.key)))
    assert response["status"] == "challenge_expired"
    fresh = relay.post("canary/refresh")["challenge"]
    assert fresh["challenge_id"] != response["challenge"]["challenge_id"]
    assert relay.post("canary", **asdict(CanaryResult(fresh["challenge_id"], host, cases).signed(relay.key)))["tier"] == A
    backend.revoke_worker(host)
    for candidate in (p, profile("fed-other")):
        with pytest.raises(PermissionError):
            backend.enroll(candidate, invite_token=token)
    with pytest.raises(PermissionError):
        relay.post("heartbeat")
    new = backend.enroll(p, invite_token=backend.allow_reenroll(host))
    assert new["session_key"] != data["session_key"]


@pytest.mark.parametrize("rooted", [False, True])
def test_campaign_winner_pins(tmp_path, backend, rooted, request):
    from prismaquant.pact_campaign_reconcile import CampaignStore

    def accept(stage, spec, output):
        return {"winner": dict(path=str(output / "0.leaf"), sha256=bytes_sha256hex(reference_encode(unit())))}

    options = dict(root=tmp_path / "objects", prepare=lambda n, parents: parents,
                   accept=accept, store=CampaignStore()) if rooted else {}
    receipt = None if rooted else tmp_path / "batch.json"
    graph = CampaignGraph({"wire": batch_node([unit()], receipt=receipt),
                           "consume": batch_node([unit(1)], after=("wire",))}, **options)
    first = tick(tmp_path, graph, backend)
    assert finish(backend, backend.lease("fed-trixie")).accepted
    state = tick(tmp_path, graph, backend)
    assert "wire" in state.accepted and state.jobs["consume"].active
    key = first.records["wire"].node_key
    pin = loads(Path(state.pins["wire"]["path"]).read_bytes())
    if rooted:
        root = graph.root / key / "1"
        result = root / "result"
        request.addfinalizer(lambda: result.chmod(0o755))
        assert not result.stat().st_mode & 0o222
        assert (result / "0.leaf").read_bytes() == reference_encode(unit())
        manifest = result / "manifest.json"
        assert loads((root / "completion.json").read_bytes())["tree"] == pin["outputs"]["tree"]["sha256"]
        role = "winner"
    else:
        manifest, role = receipt, "receipt"
        assert pin["outputs"][role]["sha256"] == bytes_sha256hex(receipt.read_bytes())
    assert loads(manifest.read_bytes())["units"]["0"]["output_sha256"] == bytes_sha256hex(reference_encode(unit()))
    assert state.bound["consume"].inputs["wire/" + role] == pin["outputs"][role]["sha256"]
    assert tick(tmp_path, graph, backend).accepted["wire"] == state.accepted["wire"]


def test_large_references_and_compact_intent(tmp_path, backend):
    root = tmp_path / "blobs"
    root.mkdir()
    def ref(data):
        digest = bytes_sha256hex(data)
        path = root / digest
        path.write_bytes(data)
        return TensorSliceRef(digest, local_path=str(path))
    weights = ref(struct.pack("<f", 1.25) * (2048 ** 2))
    hessian = ref(struct.pack("<f", 1.) * 2048)
    u = unit(tensor_slices=(weights,), reference_weights_b64=None, weights_sha256=weights.expected_sha256,
             wire_shape=(2048, 2048), hessian_ref=hessian, reference_hessian_diag=())
    with pytest.raises(ValueError, match="inline"):
        unit(reference_weights_b64="A" * 65537)
    with pytest.raises(ValueError, match="bound"):
        batch_argv([unit(params={"stuff": "x" * (256 << 10)})])
    graph = CampaignGraph({"large": batch_node([u])})
    fleet = CompositeFleetBackend(Local(), backend)
    assert tick(tmp_path, graph, fleet).jobs["large"].active
    assert next((tmp_path / "pins/intents").glob("*.json")).stat().st_size < 4096
    assert tick(tmp_path, CampaignGraph({"other": Node(("cpu",))}), fleet).jobs["other"].active
    grant = backend.lease("fed-sparky")
    leaf = encode_reference_leaf([0], (1,)).split(b"\n")[0]
    raw = codec.encoded(loads(leaf) | {"shape": [2048, 2048]}) + b"\n" + b"\x01" * (2048 ** 2)
    assert commit_raw(backend, grant, raw, score=.0625).accepted


def commit_raw(backend, grant, raw, score=None):
    u = grant.units[0]
    if score is None:
        header, score = evaluate(u, output_leaf(resolve(u), raw))
    else:
        header = loads(raw.split(b"\n")[0])
    receipt = CompletionReceipt(grant.lease_id, grant.worker_id, u.unit_id, bytes_sha256hex(raw), len(raw),
                                score, 8, header, 1, 1, 1, 1, 1, "ssd", False, backend.clock()).signed(KEY)
    return backend.complete(receipt, raw)


@pytest.mark.parametrize("ceiling", [0., .0625 - 1e-7])
def test_bad_ceiling_does_not_quarantine(backend, ceiling):
    sid = submit(backend, [unit(max_distortion=ceiling)])
    verdict = finish(backend, backend.lease("fed-sparky"))
    assert not verdict.accepted and not verdict.quarantine_worker and verdict.distortion == .0625
    assert backend.poll([sid])[sid] == JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE,
                                               "unit max_distortion below reference baseline")
    assert backend.heartbeat("fed-sparky")["tier"] == A


def test_degenerate_baseline_needs_scale(backend):
    weights = base64.b64encode(struct.pack("<4f", .01, .02, .03, .04)).decode()
    u = unit(reference_weights_b64=weights, weights_sha256=None)
    sid = submit(backend, [u])
    raw = encode_reference_leaf([0] * 4, (2, 2))
    assert raw == reference_encode(u)
    verdict = commit_raw(backend, backend.lease("fed-sparky"), raw)
    assert not verdict.accepted and not verdict.quarantine_worker
    assert verdict.reason == "degenerate unit baseline (specify scale)"
    assert backend.poll([sid])[sid].failure == FailureClass.CONTRACT_FAILURE
    scaled = replace(u, params={"scale": .01})
    submit(backend, [scaled], key="b" * 64)
    assert commit_raw(backend, backend.lease("fed-sparky"), reference_encode(scaled)).accepted


@pytest.mark.parametrize("peers", [0, 2])
def test_destroyed_leaf(backend, peers):
    for i, host in enumerate(("fed-celestia", "fed-trixie")[:peers]):
        submit(backend, [unit()], host, key=str(i) * 64)
        assert finish(backend, backend.lease(host)).accepted
    sid = submit(backend, [unit()], pinned=True)
    verdict = commit_raw(backend, backend.lease("fed-sparky"), encode_reference_leaf([0] * 4, (2, 2)))
    assert verdict.quarantine_worker and verdict.reason == "distortion exceeds unit baseline"
    assert backend.poll([sid])[sid].failure == FailureClass.TRANSIENT_INFRA


@pytest.mark.parametrize("better", [False, True])
def test_independent_crosscheck(backend, better):
    weights = base64.b64encode(struct.pack("<4f", *([1.25] * 4))).decode()
    u = unit(reference_weights_b64=weights, weights_sha256=None)
    exact = encode_reference_leaf([1.25] * 4, (2, 2), .25)
    for i, host in enumerate(("fed-celestia", "fed-trixie", "fed-sparky")):
        submit(backend, [u], host, key=str(i) * 64)
        assert commit_raw(backend, backend.lease(host), exact).accepted
    backend.register(profile("fed-test"), KEY)
    sid = submit(backend, [u])
    verdict = commit_raw(backend, backend.lease("fed-test"), reference_encode(u))
    assert verdict.cross_check_required and not verdict.quarantine_worker
    assert backend.lease("fed-test") is None
    assert commit_raw(backend, backend.lease("fed-sparky"), exact if better else reference_encode(u)).accepted
    assert backend.poll([sid])[sid].state == JobState.SUCCEEDED
    assert ("fed-test" in backend.lease_owners()) == better


def test_verified_operation_reports(backend):
    parity = unit(op="parity_verify")
    report = daemon.dispatch(parity)
    assert loads(report) == dict(schema="prismaquant.federated_parity.v1", passed=True, rel_delta=0, kernel_diffs=0)
    submit(backend, [parity])
    assert commit_raw(backend, backend.lease("fed-sparky"), report).accepted
    wrong = encode_reference_leaf([1, 1, 2, 3], (2, 2))
    broken = replace(parity, params=dict(candidate_leaf_b64=base64.b64encode(wrong).decode()))
    with pytest.raises(ValueError, match="parity"):
        daemon.dispatch(broken)
    submit(backend, [broken], key="c" * 64)
    grant = backend.lease("fed-celestia")
    receipt = CompletionReceipt(grant.lease_id, grant.worker_id, "0", bytes_sha256hex(report), len(report),
                                .0625, 8, {}, 1, 1, 1, 1, 1, "ssd", False, backend.clock()).signed(KEY)
    assert backend.complete(receipt, report).quarantine_worker
    cost = unit(op="routed_expert_cost_eval", required_tier=B)
    submit(backend, [cost], key="b" * 64)
    raw = daemon.dispatch(cost)
    assert loads(raw) == dict(schema="prismaquant.federated_cost_eval.v1", bpp=8, distortion=.0625,
                              leaf_b64=base64.b64encode(reference_encode(cost)).decode(), shape=[2, 2],
                              leaf_sha256=bytes_sha256hex(reference_encode(cost)))
    assert commit_raw(backend, backend.lease("fed-trixie"), raw).accepted
    with pytest.raises(ValueError, match="cost"):
        output_leaf(resolve(cost), codec.encoded(loads(raw) | {"distortion": 0}))


def test_runtime_regrade_and_kernel_difference(backend, relay, tmp_path, monkeypatch):
    worker = daemon.WorkerDaemon(relay, profile("fed-sparky"), guard(), daemon.SidecarLruCache(tmp_path / "cache", 1))
    worker.step()
    assert worker.pending is None
    worker.guard.probe.sample = lambda: replace(IDLE, driver_version="595")
    worker.step()
    assert worker.pending and worker.profile.driver_version == "595"
    monkeypatch.setenv("PQ_WORKER_IMAGE_DIGEST", "2" * 64)
    assert daemon.detect_runtime_identity(worker.guard.probe, worker.profile).image_digest == "2" * 64
    qualifier = CanaryQualifier(clock=backend.clock, golden_encoder=lambda u: reference_encode(u))
    challenge = worker.pending
    cases = {u.unit_id: canary_case(u, reference_encode(u)) for u in challenge.cases}
    # This code change has a small enough distortion delta for the old tie rule.
    cases[DENSE] = canary_case(challenge.cases[0], encode_reference_leaf([1, -2, 2, 4], (2, 2)))
    result = CanaryResult(challenge.challenge_id, relay.worker_id, cases).signed(KEY)
    assert qualifier.grade(challenge, result, KEY) == Q


def test_continuous_batch_renewal(backend, relay, tmp_path):
    sid = submit(backend, [unit(i) for i in range(16)], pinned=True)
    times = []
    post = relay.post
    def observed(action, **data):
        if action == "heartbeat" and data.get("lease_ids"):
            times.append(backend.clock())
        response = post(action, **data)
        if action == "complete":
            for row in backend.sql("SELECT expiry FROM pulls WHERE state='live'"):
                assert row[0] == backend.clock() + 120
        return response
    relay.post = observed
    def child(u, g, **kw):
        backend.clock.now += 10
        return reference_encode(u), 5., 10.
    worker = daemon.WorkerDaemon(relay, profile("fed-sparky"), guard(), daemon.SidecarLruCache(tmp_path / "cache", 1),
                                 child=child, clock=backend.clock)
    assert worker.step()["accepted"]
    assert times == list(range(3620, 3761, 20))
    assert [r[0] for r in backend.sql("SELECT elapsed FROM units")] == [10] * 16
    assert backend.poll([sid])[sid].state == JobState.SUCCEEDED


def test_failures_stop_at_cap(backend, relay, tmp_path):
    sid = submit(backend, [unit()], pinned=True)
    def broken(*args, **kwargs):
        raise ValueError("broken encoder")
    worker = daemon.WorkerDaemon(relay, profile("fed-sparky"), guard(), daemon.SidecarLruCache(tmp_path / "cache", 1),
                                 child=broken)
    for _ in range(3):
        assert worker.step() == {"failed": True}
    assert backend.poll([sid])[sid] == JobStatus(JobState.FAILED, FailureClass.TRANSIENT_INFRA, "broken encoder")
    assert backend.lease("fed-celestia") is None


def test_failed_worker_loses_sidecar_preference(tmp_path, backend, relay):
    digest = bytes_sha256hex(b"data")
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    path = blobs / digest
    path.write_bytes(b"data")
    u = unit(sidecar=SidecarRef(digest, "layer", 4, "gram", str(path)))
    fleet = CompositeFleetBackend(Local(), backend)
    graph = CampaignGraph({"pull": batch_node([u])})
    tick(tmp_path, graph, fleet)
    backend.heartbeat(relay.worker_id, profile=replace(profile(relay.worker_id), cached_sidecar_digests=(digest,)))
    assert backend.lease("fed-celestia") is None
    grant = backend.lease(relay.worker_id)
    notice = wire.LeaseFailure(grant.lease_id, relay.worker_id, "0", "stop", 1, False)
    assert relay.post("fail", **asdict(notice)) == {"failed": True}
    state = tick(tmp_path, graph, fleet)
    assert not state.halted and state.jobs["pull"].state == JobState.PENDING
    assert backend.lease(relay.worker_id) is None
    peer = backend.lease("fed-celestia")
    assert peer.units == grant.units
    assert commit_raw(backend, peer, reference_encode(unit()), .0625).accepted
    assert "pull" in tick(tmp_path, graph, fleet).accepted


@pytest.mark.parametrize("fault", [FileNotFoundError(), daemon.EncoderFailure("child died", -9),
                                   subprocess.TimeoutExpired("probe", 4), None])
def test_controller_decides_parity_failure(tmp_path, backend, relay, fault):
    u = unit(op="parity_verify")
    if fault is None:
        bad = encode_reference_leaf([1, 1, 2, 3], (2, 2))
        u = replace(u, params=dict(candidate_leaf_b64=base64.b64encode(bad).decode()))
    sid = submit(backend, [u])
    def fail(*args, **kwargs):
        raise fault
    post, reports = relay.post, []
    def observed(action, **data):
        if action == "fail":
            reports.append(data["retryable"])
            data["retryable"] = not data["retryable"]
        return post(action, **data)
    relay.post = observed
    worker = daemon.WorkerDaemon(relay, profile(relay.worker_id), guard(), daemon.SidecarLruCache(tmp_path / "cache", 1),
                                 child=fail if fault else daemon.run_child)
    assert worker.step() == {"failed": True}
    assert reports == [fault is not None]
    if fault is None:
        assert backend.poll([sid])[sid] == JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, "parity failed")
        assert backend.lease("fed-celestia") is None
    else:
        assert backend.poll([sid])[sid].state == JobState.PENDING
        assert backend.lease(relay.worker_id) is None
        peer = backend.lease("fed-celestia")
        assert commit_raw(backend, peer, daemon.dispatch(u)).accepted
        assert backend.poll([sid])[sid].state == JobState.SUCCEEDED


def test_unresolved_controller_parity_is_retryable(backend):
    u = unit(op="parity_verify", params={}, candidate_leaf=TensorSliceRef(NODE, local_path="/unavailable"))
    sid = submit(backend, [u])
    grant = backend.lease("fed-sparky")
    backend.fail_lease(wire.LeaseFailure(grant.lease_id, grant.worker_id, "0", "failed", 1, False))
    assert backend.poll([sid])[sid].state == JobState.PENDING
    assert backend.lease("fed-celestia").units == grant.units


def test_network_retry_and_refusal(tmp_path, monkeypatch):
    stop = Event()
    waits = []
    stop.wait = waits.append
    monkeypatch.setattr(daemon, "NvidiaSmiProbe", lambda: guard().probe)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / ".session").write_bytes(codec.encoded(dict(session_key=KEY.hex())))
    errors = iter([socket.gaierror(), OSError(), http.client.HTTPException(), PermissionError("local"),
                   daemon.SourceAccessError(), daemon.RelayHttpError(500), daemon.RelayAuthError("denied")])
    def step(self):
        raise next(errors)
    monkeypatch.setattr(daemon.WorkerDaemon, "step", step)
    result = daemon._serve(dict(profile=asdict(profile("fed-a")), probe="nvidia-smi", cache_dir=str(cache),
                                max_cache_gib=1, relay="http://localhost"), stop)
    assert result == 1 and waits == [1, 2, 4, 8, 16, 32]


def test_cache_repairs_and_atomic_install(tmp_path, monkeypatch):
    cache = daemon.SidecarLruCache(tmp_path / "cache", 1)
    blob = tmp_path / "blob"
    blob.write_bytes(b"abcd")
    digest = bytes_sha256hex(b"abcd")
    path = cache.root / digest
    ref = SidecarRef(digest, "layer", 4, "gram", str(blob))
    (cache.root / ".tmp-broken").write_bytes(b"x")
    moves = []
    rename = os.replace
    def install(src, dst):
        assert src.name.startswith(".tmp-") and src.read_bytes() == b"abcd" and not dst.exists()
        moves.append(dst)
        rename(src, dst)
    monkeypatch.setattr(os, "replace", install)
    for bad in (b"", b"a", b"abcdx", b"wrong"[:4]):
        path.write_bytes(bad)
        assert cache.entries() == []
        path.write_bytes(bad)
        assert cache.get(ref, allowed_local_roots=[tmp_path]) == (b"abcd", False)
        assert cache.get(ref, allowed_local_roots=[tmp_path]) == (b"abcd", True)
    assert moves == [path] * 4


def test_fastest_hedged_and_timed_out(backend):
    units = [unit(i) for i in range(10)]
    spec = JobSpec(NODE, batch_argv(units), batch_resource_req(units, walltime_s=40))
    sid = backend.submit(spec, after=()).submission_id
    hung = backend.lease("fed-sparky")
    assert hung.unit_walltime_s == 40
    for _ in range(9):
        assert finish(backend, backend.lease("fed-celestia")).accepted
    backend.clock.now += 6
    hedge = backend.lease("fed-trixie")
    assert hedge.is_hedge and hedge.units == hung.units
    backend.heartbeat("fed-sparky", lease_ids=[hung.lease_id])
    backend.clock.now += 34
    assert backend.poll([sid])[sid].active
    assert backend.sql("SELECT state FROM pulls WHERE lease=?", (hung.lease_id,)).fetchone()[0] == "timed_out"
    assert finish(backend, hedge).accepted
    assert backend.poll([sid])[sid].state == JobState.SUCCEEDED


def test_child_walltime():
    clock = Clock()
    procs = []
    def spawn(argv, **kwargs):
        proc = subprocess.Popen([sys.executable, "-c", "import signal; signal.pause()"], **kwargs)
        procs.append(proc)
        return proc
    def advance(_):
        clock.now += 2
    with pytest.raises(daemon.EncoderFailure, match="walltime_exceeded"):
        daemon.run_child(unit(), guard(), clock=clock, sleep_fn=advance, popen=spawn, walltime_s=2)
    assert procs[0].returncode == -signal.SIGTERM


def test_affinity_deadline(backend):
    side = SidecarRef(NODE, "layer", 4, "gram", "/x")
    backend.heartbeat("fed-sparky", profile=replace(profile("fed-sparky"), cached_sidecar_digests=(NODE,)))
    submit(backend, [unit(sidecar=side)])
    assert backend.lease("fed-celestia") is None
    backend.clock.now += 30
    assert backend.lease("fed-celestia").units[0].sidecar == side


def test_no_nfs_or_cleartext(tmp_path, backend, monkeypatch):
    with pytest.raises(ValueError, match="TLS"):
        daemon.RelayClient("http://example.org", "fed-test")
    with pytest.raises(ValueError, match="TLS"):
        make_server(("0.0.0.0", 0), backend, blob_root=tmp_path)
    monkeypatch.setattr(queue, "find_mount", lambda *a, **k: SimpleNamespace(filesystem="nfs"))
    with pytest.raises(ValueError, match="NFS"):
        FederatedPullBackend(tmp_path / "nfs")


def test_telemetry_fault_and_unlocked_verification(backend, monkeypatch):
    sid = submit(backend, [unit()])
    grant = backend.lease("fed-sparky")
    def fault():
        raise OSError("disk full")
    monkeypatch.setattr(backend, "_publish", fault)
    verify = backend.verifier.verify
    started, resume = Event(), Event()
    def paused(*args, **kwargs):
        started.set()
        assert resume.wait(15)
        return verify(*args, **kwargs)
    monkeypatch.setattr(backend.verifier, "verify", paused)
    result = []
    thread = Thread(target=lambda: result.append(finish(backend, grant)))
    thread.start()
    try:
        assert started.wait(15)
        assert backend.heartbeat("fed-trixie")["tier"] == B
    finally:
        resume.set()
        thread.join()
    assert result[0].accepted and backend.telemetry_write_errors
    assert backend.poll([sid])[sid].state == JobState.SUCCEEDED


def test_real_vendor_formats():
    xml = """<nvidia_smi_log><driver_version>595.112.07</driver_version><gpu>
      <fb_memory_usage><free>N/A</free></fb_memory_usage><temperature><gpu_temp>70 C</gpu_temp></temperature>
      <gpu_power_readings><average_power_draw>62.43 W</average_power_draw>
      <instant_power_draw>62.48 W</instant_power_draw></gpu_power_readings>
      <processes>
        <process_info><pid>4121211</pid><process_name>python3</process_name>
        <used_memory>15567 MiB</used_memory></process_info>
      </processes></gpu></nvidia_smi_log>"""
    mem = lambda: "MemAvailable: 12582912 kB"
    probe = daemon.NvidiaSmiProbe(run=lambda *a: xml, meminfo_reader=mem)
    assert probe.sample() == daemon.GpuSample(12, 70, 62.48, ((4121211, "python3"),), "595.112.07")
    xml = xml[:xml.index("<processes>")] + "<processes>None</processes></gpu></nvidia_smi_log>"
    xml = xml.replace("62.48 W", "N/A")
    assert probe.sample().processes == () and probe.sample().power_watts == 62.43
    xml = xml.replace("None", "Not Supported")
    assert not daemon.IdleGuard(probe).idle(0)
    data = {"card0": {"VRAM Total Memory (B)": 16 << 30, "VRAM Total Used Memory (B)": 4 << 30,
                      "Temperature (Sensor edge) (C)": "50", "Average Graphics Package Power (W)": 40}}
    amd = daemon.RocmSmiProbe(run=lambda *a: codec.encoded(data))
    assert amd.sample().processes == ()
    data["system"] = {"PID4321": "python3, 1, 234, 0, 0", "Driver version": "6.2"}
    assert amd.sample() == daemon.GpuSample(12, 50, 40, ((4321, "python3"),), "6.2")
    busy = guard(replace(IDLE, power_watts=300, temp_c=80), power_envelope_w=320, run_max_temp_c=85)
    assert not busy.idle(0) and busy.idle(0, (123,))


def test_range_hash_once_and_preauth(tmp_path, relay, monkeypatch):
    from prismaquant import dag_federated_relay as http_relay
    name = bytes_sha256hex(b"hello")
    blob = tmp_path / name
    blob.write_bytes(b"hello")
    calls = []
    def hash_file(stream):
        calls.append(stream.name)
        return bytes_sha256hex(stream.read())
    monkeypatch.setattr(http_relay, "file_digest_sha256hex", hash_file)
    url = f"http://127.0.0.1:{relay.origin.port}/v1/blob/{name}"
    assert relay.fetch(url, 0, 1) == b"he"
    assert relay.fetch(url, 2, 4) == b"llo" and len(calls) == 1
    blob.write_bytes(b"changed")
    assert request(relay, "/v1/blob/" + name, method="GET") == 400 and len(calls) == 2
    assert request(relay, "/v1/complete", headers={"Content-Length": "5000"}) == 403
    assert request(relay, "/v1/heartbeat", headers={"Transfer-Encoding": "chunked"}) == 413


def test_tls_silent_connection(backend, tmp_path):
    key, cert = tmp_path / "key", tmp_path / "cert"
    subprocess.run(["openssl", "req", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                    "-x509", "-nodes", "-days", "1", "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1",
                    "-keyout", key, "-out", cert], check=True, capture_output=True)
    with make_server(("127.0.0.1", 0), backend, blob_root=tmp_path, certfile=cert, keyfile=key,
                     handshake_timeout_s=60, max_connections=2) as server:
        thread = Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01))
        thread.start()
        try:
            with socket.create_connection(server.server_address, timeout=10):
                client = daemon.RelayClient(f"https://127.0.0.1:{server.server_port}", "fed-sparky", KEY,
                                            ssl_context=ssl.create_default_context(cafile=cert), clock=backend.clock)
                assert client.post("heartbeat")["tier"] == A
        finally:
            server.shutdown()
            thread.join()


def test_main_sigterm_stops_process_group(backend, relay, tmp_path):
    import select
    import time

    backend.clock = time.time
    host = "fed-live"
    p = replace(profile(host), encoder_backend="gpu_production")
    backend.register(p, KEY)
    sid = submit(backend, [unit()], host, pinned=True)
    cache = tmp_path / "session"
    cache.mkdir()
    (cache / ".session").write_bytes(codec.encoded(dict(session_key=KEY.hex())))
    config = tmp_path / "settings"
    config.write_bytes(codec.encoded(dict(profile=asdict(p), relay=f"http://127.0.0.1:{relay.origin.port}",
                                          probe="nvidia-smi", cache_dir=str(cache), max_cache_gib=1,
                                          encoder="fixture_encoder:run")))
    (tmp_path / "fixture_encoder.py").write_text("""
import os, signal, subprocess, sys
def run(unit):
    helper = subprocess.Popen([sys.executable, "-c", "import signal; signal.pause()"])
    print(os.getpid(), helper.pid, flush=True)
    signal.pause()
""")
    launcher = """
from prismaquant import pq_worker_daemon as d
class Probe:
    def sample(self):
        return d.GpuSample(12, 45, 40, ())
d.NvidiaSmiProbe = Probe
raise SystemExit(d.main())
"""
    env = os.environ | {"TMPDIR": str(tmp_path), "PYTHONPATH": str(tmp_path) + os.pathsep + os.environ["PYTHONPATH"]}
    with subprocess.Popen([sys.executable, "-B", "-c", launcher, "--config", config], env=env,
                          stdout=subprocess.PIPE, text=True) as proc:
        try:
            assert select.select([proc.stdout], [], [], 30)[0]
            child, helper = map(int, proc.stdout.readline().split())
            assert os.getpgid(helper) == child
            proc.terminate()
            assert proc.wait(timeout=15) == 0
            assert select.select([proc.stdout], [], [], 10)[0] and proc.stdout.read() == ""
            with pytest.raises(ProcessLookupError):
                os.killpg(child, 0)
            assert not list(tmp_path.glob("*/unit.json"))
            assert backend.poll([sid])[sid].state == JobState.PENDING
            assert backend.summary()["workers"][host]["yield_count"] == 1
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)


def test_worker_uses_sidecar_and_tensor_bytes(backend, relay, tmp_path):
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    def store(data):
        path = blobs / bytes_sha256hex(data)
        path.write_bytes(data)
        return path
    raw = struct.pack("<4f", .25, 1.25, 2.25, 3.25)
    path, side = store(raw), store(struct.pack("<2f", 1, 2))
    u = unit(reference_weights_b64=None, weights_sha256=path.name, reference_hessian_diag=(),
             tensor_slices=(TensorSliceRef(path.name, local_path=str(path)),),
             sidecar=SidecarRef(side.name, "layer", 8, "hessian_diag", str(side)))
    sid = submit(backend, [u])
    worker = daemon.WorkerDaemon(relay, profile("fed-sparky"), guard(), daemon.SidecarLruCache(tmp_path / "cache", 1),
                                 allowed_local_roots=[blobs], sleep_fn=lambda _: None)
    assert worker.step()["accepted"]
    assert backend.output(sid, "0") == reference_encode(unit())
    assert worker.cache.entries()[0].read_bytes() == side.read_bytes()


def test_pinned_expiry_class(backend):
    sid = submit(backend, [unit()], pinned=True)
    backend.lease("fed-sparky")
    backend.clock.now += 121
    assert backend.poll([sid])[sid].failure == FailureClass.TRANSIENT_INFRA
    assert not backend.summary()["fleet"]["yield_count"]


def test_nvml_uma():
    class Unsupported(Exception):
        pass
    def memory(device):
        raise Unsupported
    api = SimpleNamespace(nvmlInit=lambda: None, nvmlDeviceGetHandleByIndex=lambda i: i, NVML_TEMPERATURE_GPU=0,
                          nvmlDeviceGetComputeRunningProcesses=lambda i: [], nvmlDeviceGetGraphicsRunningProcesses=lambda i: [],
                          nvmlDeviceGetTemperature=lambda i, k: 50, nvmlDeviceGetPowerUsage=lambda i: 40000,
                          nvmlSystemGetDriverVersion=lambda: "595", NVMLError_NotSupported=Unsupported,
                          nvmlDeviceGetMemoryInfo=memory)
    sample = daemon.NvmlProbe(nvml=api, meminfo_reader=lambda: "MemAvailable: 12582912 kB").sample()
    assert sample == daemon.GpuSample(12, 50, 40, (), "595")


def test_standalone_canary_checks_codes(backend):
    # With half-integer weights both codes have exactly the same error.
    weights = base64.b64encode(struct.pack("<4f", .5, 1.5, 2.5, 3.5)).decode()
    u = unit(op="canary_eval", reference_weights_b64=weights, weights_sha256=None)
    submit(backend, [u])
    raw = daemon.dispatch(u, encoder_fn=lambda inputs: encode_reference_leaf([1, 2, 2, 4], inputs.wire_shape))
    verdict = commit_raw(backend, backend.lease("fed-sparky"), raw)
    assert verdict.quarantine_worker and verdict.reason == "kernel differences"


def test_controller_blob_loss_does_not_quarantine(backend):
    u = unit(sidecar=SidecarRef(NODE, "layer", 10, "gram", "/missing"))
    sid = submit(backend, [u])
    grant = backend.lease("fed-sparky")
    verdict = commit_raw(backend, grant, reference_encode(unit()), score=.0625)
    assert not verdict.accepted and not verdict.quarantine_worker
    assert backend.heartbeat("fed-sparky")["tier"] == A
    assert backend.poll([sid])[sid].failure == FailureClass.CONTRACT_FAILURE


def test_optional_yield_and_partial_progress(tmp_path):
    with closing(FederatedPullBackend(tmp_path, clock=Clock(), fail_pinned_on_yield=True)) as b:
        b.register(profile("fed-sparky"), KEY)
        sid = submit(b, [unit(), unit(1)], pinned=True)
        grant = b.lease("fed-sparky", 2)
        assert finish(b, grant).accepted
        b.yield_lease(LeaseYield(grant.lease_id, grant.worker_id, "wake", True))
        status = b.poll([sid])[sid]
        if hasattr(FailureClass, "HOST_YIELD"):
            assert status.failure == FailureClass.HOST_YIELD
        else:
            assert status.state == JobState.PENDING
        assert b.output(sid, "0") == reference_encode(unit())
        b.clock.now += 61
        b.heartbeat("fed-sparky")
        if status.active:
            assert [u.unit_id for u in b.lease("fed-sparky", 2).units] == ["1"]
        else:
            sid = submit(b, [unit()], pinned=True, key="d" * 64)
        b.clock.now += 121
        assert b.poll([sid])[sid].failure == FailureClass.TRANSIENT_INFRA


def test_rejected_contracts_before_submission(backend, tmp_path):
    req = batch_resource_req([unit()], placement="host:fed-sparky")
    argv = batch_argv([unit()], transferable=False)
    path = tmp_path / "request.json"
    path.write_bytes(b"{}")
    for args, resources in ((argv, replace(req, memory_gib=1)), (argv, replace(req, gpus=1)),
                            (argv, replace(req, nodes=2)), (("cpu",), req), ((argv[0], "x" * (256 << 10)), req),
                            ((*argv, str(path), NODE, "1"), req), ((*argv, str(path), bytes_sha256hex(b"{}"), "2"), req)):
        with pytest.raises(ValueError):
            backend.submit(JobSpec(NODE, args, resources), after=())
    assert not backend.attempts()


def test_quarantine_invite_consumed(backend):
    p = profile("fed-suspect")
    token = backend.issue_invite(p.worker_id)
    data = backend.enroll(p, invite_token=token)
    key = bytes.fromhex(data["session_key"])
    assert backend.qualify(CanaryResult(data["challenge"]["challenge_id"], p.worker_id, {}).signed(key)) == Q
    for worker in (p, profile("fed-new")):
        with pytest.raises(PermissionError):
            backend.enroll(worker, invite_token=token)
    with pytest.raises(ValueError):
        backend.issue_invite(p.worker_id)
    with pytest.raises(PermissionError):
        backend.heartbeat(p.worker_id)
