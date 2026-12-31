"""Real loopback HTTPS only. Budget one CPU, three listeners and 1 GiB per test worker."""

import asyncio
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import asdict, replace
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import signal
import ssl
import subprocess
from threading import Event, Thread
from types import SimpleNamespace
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch

from prismaquant import dag_federated_prep as prep, dag_federated_protocol as wire
from prismaquant import pq_worker_daemon_v2 as daemon, pq_worker_sandbox as sandbox
from prismaquant.dag_federated_backend import FederatedPullBackend
from prismaquant.dag_federated_compute_entry import ReferenceCpuWireBackend, _verified_inputs
from prismaquant.dag_federated_enrollment import EdgeRateLimiter, EnrollmentConflict
from prismaquant.dag_federated_local_staging import LocalStagingHTTPServer, LocalStagingStore
from prismaquant.dag_federated_relay import create_relay_app
from prismaquant.dag_federated_verify_v2 import ExpertVerifier, verify_expert_wire_v2
from prismaquant.digests import bytes_sha256hex
from prismaquant.federated_relay_client import RelayClient, RelayPump, StagingClient
from tests.dag_fixtures.federated_expert import (
    CONTROLLER, MINT, NOW, approved_campaign, golden, prepare, public_config,
)


WORKER, VERIFIER = bytes(range(32, 64)), bytes(range(64, 96))
PUBLIC = wire.TrustClass.PUBLIC_VOLUNTEER
REMOTE = wire.TrustClass.TRUSTED_REMOTE_FLEET
ADDRESS = ("127.0.0.1", 0)
LEAVES = {role: role for role in wire.EXPERT_ROLE_ORDER}


@pytest.fixture
def tls(tmp_path, monkeypatch):
    chain, private, config = (tmp_path / name for name in ("localhost.pem", "localhost.key", "openssl.cnf"))
    config.write_text("[req]\ndistinguished_name=dn\n[dn]\n")
    subprocess.run(["openssl", "req", "-config", config, "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                    "-nodes", "-days", "1", "-subj", "/CN=localhost", "-keyout", private, "-out", chain,
                    "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1",
                    "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
                    "-addext", "keyUsage=critical,digitalSignature,keyCertSign,cRLSign",
                    "-addext", "subjectKeyIdentifier=hash"], check=True, capture_output=True, timeout=10)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(chain, private)
    for name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        monkeypatch.setenv(name, str(chain))
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "localhost,127.0.0.1")
    return context


@contextmanager
def listen(server, context=None):
    with server:
        if context:
            server.socket = context.wrap_socket(server.socket, server_side=True)
        thread = Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        try:
            yield f"https://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, headers, body):
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class RelayHandler(Handler):
    def dispatch(self):
        x = self.server.case
        url = urlsplit(self.path)
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        scope = dict(type="http", scheme="https", method=self.command, path=url.path,
                     query_string=url.query.encode(), client=self.client_address,
                     headers=[(k.lower().encode(), v.encode()) for k, v in self.headers.items()])
        events = []

        async def receive():
            return dict(type="http.request", body=body)

        async def send(message):
            events.append(message)

        if url.path == "/v2/start" and x.cancel:
            offer = x.cancel
            x.cancel = None
            x.client.send(PUBLIC, None, "offer_cancel", dict(kind="offer_cancel", offer_id=offer.offer_id,
                                                             workunit_name=offer.boinc_wu_name))
        asyncio.run(x.app(scope, receive, send))
        response, content = events
        status, raw = response["status"], content["body"]
        x.log.append((url.path, status, wire.loads(body) if body else None))
        if url.path == "/v2/start" and status == 200 and x.renew and "lease" in wire.loads(raw):
            # Commit the renewal between the grant response and the worker's first status read.
            x.renew = False
            x.advance("RENEW")
        self.reply(status, [(k.decode(), v.decode()) for k, v in response["headers"]], raw)

    do_GET = do_POST = dispatch


class Weights(Handler):
    def do_GET(self):
        x = self.server.case
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
        if self.path != x.weight_path or not match or "Authorization" in self.headers:
            return self.send_error(400)
        lo, hi = map(int, match.groups())
        x.ranges.append((lo, hi))
        self.reply(206, [("Content-Range", f"bytes {lo}-{hi}/{len(x.weights)}")], x.weights[lo:hi + 1])


@pytest.fixture
def expert(golden, request):
    base = wire.ComputeInputManifestV2.parse(golden["input_manifest"])
    data, entries = {}, []
    for i, role in enumerate(prep.WEIGHT_ROLES):
        raw = (0x3f80 + i * 128).to_bytes(2, "little") * 256
        data[role] = raw
        entries.append(wire.InputSliceEntry(role, "model.safetensors", i * 512, i * 512 + 511, 512,
                                            bytes_sha256hex(raw), wire.GramPacking.NONE))
    for i, role in enumerate(("GRAM_H13", "GRAM_H2", "PRIOR_H13", "PRIOR_H2"), 1):
        raw = prep.pack_gram(np.eye(16, dtype="<f4") * i)
        data[role] = raw
        entries.append(wire.InputSliceEntry(role, f"grams/{role}.bin", 0, len(raw) - 1, len(raw),
                                            bytes_sha256hex(raw), wire.GramPacking.FP32_UPPER_TRI_PACKED))
    inputs = replace(base, entries=tuple(entries))
    numeric = prep.expert_numeric_contract([(inputs, 8, LEAVES)])
    original = wire.WorkManifestV2.parse(golden["manifest"])
    computation = replace(original.computation, numeric_contract_sha256=bytes_sha256hex(numeric),
                          candidate_rate_menu=getattr(request, "param", (1, 1.5)))
    manifest = replace(original, k=16, n=16, computation=computation,
                       input_manifest_sha256=inputs.sha256).signed(CONTROLLER)
    return manifest, inputs, numeric, data, run_child


def run_child(request):
    encode = ReferenceCpuWireBackend().prepare(request, _verified_inputs(request))
    results = []
    for rate in request.rate_menu:
        body, upload = prep.serialize_expert_rate_wire(encode(rate), request.k, request.n, rate)
        result = wire.SandboxChildResult(upload)
        Path(result.output_path(request)).write_bytes(body)
        results.append(asdict(result))
    (Path(request.output_dir) / "results.json").write_bytes(wire.codec.encoded(results))
    return SimpleNamespace(pid=42, poll=lambda: 0)


class UntilIdle(Event):
    def __init__(self):
        super().__init__()
        self.waits = []

    def wait(self, seconds):
        self.waits.append(seconds)
        self.set()


@pytest.fixture
def fleet(request, tmp_path, tls, monkeypatch, public_config, expert, approved_campaign, prepare, golden):
    _, manifest = approved_campaign
    binding = manifest.binding
    queue = getattr(request, "param", PUBLIC)
    worker_key = wire.ed25519_public_key(WORKER)
    if queue == PUBLIC:
        relay_config = dict(bindings=[binding], difficulty_bits=3)
        controller_config = dict(public_config, allow_public_enrollment=True)
    else:
        worker = wire.WorkerIdentity(wire.worker_key_id_from_public_key(worker_key), queue, (manifest.operation,))
        relay_config = dict(worker_keys={worker.worker_key_id: worker_key})
        controller_config = dict(public_config, keys={queue: CONTROLLER}, workers=[(worker, worker_key)],
                                 campaign_registry=None)
    _, inputs, numeric, data, _ = expert
    x = SimpleNamespace(root=tmp_path, manifest=manifest, prepare=prepare, inputs=inputs, numeric=numeric, data=data,
                        now=NOW, log=[], menus=[], sleeps=[], ranges=[], expected_refused=[],
                        cancel=None, renew=False, head=None,
                        weights=b"".join(data[role] for role in prep.WEIGHT_ROLES),
                        weight_path=f"/{binding.public_source_hf_repo}/resolve/{binding.source_commit_sha}/model.safetensors")
    class Poller(daemon.ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            x.poll = super().submit(*args, **kwargs)
            return x.poll

    monkeypatch.setattr(daemon, "ThreadPoolExecutor", Poller)

    def now():
        return x.now

    def tick(seconds):
        if hasattr(x, "poll"):
            x.poll.exception(timeout=10)
        x.sleeps.append(seconds)
        assert len(x.sleeps) <= 12, "unexpected start or child polling loop"
        x.now += seconds
        if seconds >= 1:
            result = x.pump.tick()
            assert result["refused"] == x.expected_refused
            x.expected_refused = []
            if result["grants"]:
                x.grant, = result["grants"]
                x.head = x.grant

    def advance(transition):
        x.now = x.head.expires_utc_s if transition == "EXPIRE" else x.now + 5
        x.head = x.controller.transition(x.head, transition)
        assert x.controller.reconcile_outbound(x.pump.send)

    def bootstrap(config, stop):
        def child(request):
            x.menus.append(request.rate_menu)
            return x.run(request)
        launcher = sandbox.SandboxLauncher(MINT.public_key, worker_key, x.cap, probe, trust_class=queue,
            client_version="2.1.0", gpu_device_num=0, test_runner=child, clock=now, sleep=tick)
        network = sandbox.OriginRedirectPolicy(x.relay, x.meter, input_origin=x.mirror, allow_private_fleet_origins=True)
        x.worker = daemon.VolunteerSupervisorV2(launcher, network, WORKER, progress_dir=tmp_path / "progress",
            cache=tmp_path / "cache", stop_event=stop, lease_poll_s=2)
        return x.worker

    def publish(*cells):
        jobs = [prepare(manifest, cell) for cell in (cells or [manifest.cell_id])]
        x.pump = RelayPump(x.controller, x.client, [job["manifest"] for job in jobs])
        offers = [x.controller.offer(queue=queue, **job) for job in jobs]
        for _ in jobs:
            assert not x.pump.tick()["refused"]
        return offers

    def serve():
        stop = UntilIdle()
        assert daemon.serve_v2({"campaign": binding.campaign_id}, stop) == 0
        return stop.waits

    x.advance, x.publish, x.serve, x.run = advance, publish, serve, run_child
    probe = SimpleNamespace(sample=lambda: daemon.GpuSample(20, 40, 80, ()))
    x.cap = wire.HardwareCapabilityRecord.parse(golden["capability"])
    if queue == REMOTE:
        x.cap = replace(x.cap, rate_menu=manifest.computation.candidate_rate_menu)
    monkeypatch.setattr(daemon, "time", SimpleNamespace(time=now))
    monkeypatch.setattr(daemon, "_READY", tmp_path / "ready")
    monkeypatch.setattr(daemon, "bootstrap_worker", bootstrap)
    with ExitStack() as stack:
        stack.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        x.app = stack.enter_context(closing(create_relay_app(tmp_path / "relay.db", controller_keys=MINT.public_key,
                                                           clock=now, **relay_config)))
        x.store = stack.enter_context(closing(LocalStagingStore(tmp_path / "staging", MINT.public_key, clock=now)))
        def origin(handler):
            server = ThreadingHTTPServer(ADDRESS, handler)
            server.case = x
            return stack.enter_context(listen(server, tls))
        x.relay, x.mirror = origin(RelayHandler), origin(Weights)
        x.meter = stack.enter_context(listen(LocalStagingHTTPServer(ADDRESS, x.store, ssl_context=tls, max_connections=6)))
        x.client = RelayClient(x.relay, CONTROLLER, queue=queue, clock=now)
        store = StagingClient(x.meter, MINT.public_key, clock=now)
        backend = stack.enter_context(closing(FederatedPullBackend(tmp_path / "controller", clock=now, lease_s=20,
            v2=dict(controller_config, mint_upload_tokens=True, staging_store=store,
                    max_generations=1, offer_s=10))))
        x.controller = backend.v2
        x.worker = bootstrap({}, Event())
        yield x


def read_json(url, **options):
    with urlopen(Request(url, **options), timeout=10, context=ssl.create_default_context()) as response:
        assert response.status == 200
        return wire.loads(response.read())


def status(x):
    campaign = x.manifest.binding.campaign_id
    doc = read_json(x.relay + "/v2/status/" + campaign)
    numbers = {"as_of_utc_s", "freshness_sla_s", "completed_cells", "verified_cells", "reencoded_cells",
               "total_cells", "eta_low_s", "eta_high_s"}
    assert doc.keys() == numbers | {"campaign_id", "active_hardware_class_counts", "schema_version",
                                    "protocol", "payload_type", "signature"}
    assert doc["schema_version"] == "pq.public-campaign-status.v2" and doc["protocol"] == "pq.federated.v2"
    assert doc["campaign_id"] == campaign and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,127}", campaign)
    assert doc["payload_type"] == "application/vnd.prismaquant.public-campaign-status.v2+json"
    hardware = doc["active_hardware_class_counts"]
    assert all(re.fullmatch(r"(sm_[0-9]{2,3}|gfx[0-9]{3,4})[a-z]?", isa) for isa in hardware)
    assert all(type(v) is int and 0 <= v < 2**53 for v in [*(doc[k] for k in numbers), *hardware.values()])
    assert doc["reencoded_cells"] <= doc["verified_cells"] <= doc["completed_cells"] <= doc["total_cells"]
    assert doc["eta_low_s"] <= doc["eta_high_s"] and 0 <= x.now - doc["as_of_utc_s"] < doc["freshness_sla_s"]
    record = wire.PublicCampaignStatusSnapshot.parse(doc)
    assert record.authentic(MINT.public_key)
    with pytest.raises(ValueError):
        wire.PublicCampaignStatusSnapshot.parse(dict(doc, eta_high_s=2**53))
    signature, domain = bytes.fromhex(doc.pop("signature")), doc.pop("payload_type").encode()
    body = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    message = b"DSSEv1 %d %s %d " % (len(domain), domain, len(body)) + body
    # RFC 8410 SubjectPublicKeyInfo for the independent OpenSSL check.
    key, payload, sig = (x.root / name for name in ("controller.der", "status.dsse", "status.sig"))
    key.write_bytes(bytes.fromhex("302a300506032b6570032100") + MINT.public_key)
    payload.write_bytes(message)
    sig.write_bytes(signature)
    subprocess.run(["openssl", "pkeyutl", "-verify", "-rawin", "-pubin", "-inkey", key, "-keyform", "DER",
                    "-sigfile", sig, "-in", payload], check=True, capture_output=True, timeout=10)
    return record


def verify_cell(x, manifest, grant, claims, *, dsv41):
    assert grant.manifest_sha256 == manifest.sha256
    assert len(claims) == len(manifest.expected_rate_bytes_map)
    assert {c.upload.rate_label for c in claims} == manifest.expected_rate_bytes_map.keys()
    weights = {role: np.full((16, 16), 2**i, dtype=np.float32) for i, role in enumerate(wire.EXPERT_ROLE_ORDER)}
    verifier = ExpertVerifier(manifest=manifest, controller_public_key=MINT.public_key, leaf_ids=LEAVES,
                              weights=weights, h13=x.data["GRAM_H13"], h2=x.data["GRAM_H2"],
                              dsv41=dsv41, max_row_rel_frob=2.0 if dsv41 else None,
                              verifier_seed=VERIFIER, trusted_producer_runtime=manifest.software, clock=lambda: x.now)
    for claim in claims:
        assert claim.lease_sha256 == grant.sha256
        row = x.controller.one("SELECT path,record_sha256 FROM v2_uploads WHERE token=? AND rate=?",
                               grant.upload_token_id, claim.upload.rate_label)
        raw = Path(row["path"]).read_bytes()
        assert bytes_sha256hex(raw) == row["record_sha256"]
        doc = wire.loads(raw)
        assert wire.WorkerClaimEnvelope.parse(doc["claim"]) == claim and doc["lease"] == asdict(grant)
        data = (Path(row["path"]).parent / claim.upload.wire_sha256).read_bytes()
        receipts = verify_expert_wire_v2(verifier, claim, data, lease=grant,
                                         worker_public_key=wire.ed25519_public_key(WORKER))
        assert len(receipts) == 3 and all(r.worker_claim_sha256 == claim.sha256
                                          and r.authentic(wire.ed25519_public_key(VERIFIER)) for r in receipts)
        if dsv41:
            roles = prep.parse_expert_rate_wire(data, 16, 16, claim.upload)
            for receipt, role in zip(receipts, roles, strict=True):
                assert receipt.wire_sha256 == role.dsv41_wire_sha256(16, 16, wire._rate(receipt.rate_label))
                assert receipt.fp64_row_collapse_guard_passed is not role.guard_rejected
        else:
            assert all(r.fp64_row_collapse_guard_passed for r in receipts)
    assert x.controller.commit(manifest.sha256, grant.attempt_id, trusted_verification_passed=True)


def ack_candidates(x, keys):
    for key in keys:
        assert x.store._path(key).exists()
        x.client.flush_staging_ack(x.controller)
        assert not x.store._path(key).exists()
    assert not x.controller.pending_staging_acks(x.client.queue)
    assert not set(keys) & set(x.store.list_keys()["keys"])


def collect(x, *, expected_refused=0, dsv41=False):
    x.now += 1
    result = x.pump.tick()
    menu = x.manifest.expected_rate_bytes_map
    assert len(result["refused"]) == expected_refused and len(result["collected"]) == 3 * len(menu)
    assert len(result["claims"]) == len(menu) and not x.client.poll()
    keys = x.controller.pending_staging_acks(x.client.queue)
    assert len(keys) == len(menu) and set(keys) <= set(x.store.list_keys()["keys"])
    verify_cell(x, x.manifest, x.grant, result["claims"], dsv41=dsv41)
    ack_candidates(x, keys)
    token = MINT.authorize("REAP", x.now + 30)
    assert read_json(x.meter + "/v2/reap", method="POST", data=b"", headers={"Authorization": "Bearer " + token}) == []
    x.now += 1
    x.pump.publish_status()
    if x.client.queue == PUBLIC:
        final = status(x)
        assert final.verified_cells == final.completed_cells == 1 and not final.active_hardware_class_counts


@pytest.mark.parametrize("fleet", [REMOTE], indirect=True)
def test_trusted_remote_fleet_zero_r2_lifecycle(fleet, monkeypatch):
    x = fleet
    with pytest.raises(ValueError, match="BOINC"):
        RelayPump(x.controller, x.client, [x.manifest], boinc_submitter=object())
    offer, = x.publish()
    assert x.controller.relay_origin == x.client.origin and x.app.enrollment is None
    assert x.serve() == [5] and not x.worker.active_path.exists()
    assert x.grant.trust_class == REMOTE and x.grant.binding_mode == "DIRECT" and x.grant.boinc_offer_id_or_none is None
    assert x.grant.worker_key_id == x.worker.launcher.worker_id
    assert x.menus == [(1, 1.5)] and sorted(x.ranges) == [(0, 511), (512, 1023), (1024, 1535)]
    starts = [doc for path, code, doc in x.log if path == "/v2/start" and code == 200]
    assert len(starts) == 2 and starts[0] == starts[1] and starts[0]["request"]["offer_id"] == offer.offer_id
    collect(x)
    assert not any(path.startswith("/v2/enroll") or path == "/v2/controller/status" for path, _, _ in x.log)
    assert x.app.read("status", x.manifest.binding.campaign_id) is None

    monkeypatch.setattr("prismaquant.io_spans.PeriodicSampler", lambda *args, **kwargs: nullcontext())
    with (x.controller.state_dir / "relay-pump.lock").open("a") as public, ExitStack() as stack:
        fcntl.flock(public, fcntl.LOCK_EX | fcntl.LOCK_NB)
        x.pump.start(stack)
        assert (x.controller.state_dir / "relay-pump-trusted_remote_fleet.lock").is_file()
        with pytest.raises(BlockingIOError):
            x.pump.start(stack)


@pytest.mark.parametrize("fleet", [REMOTE], indirect=True)
@pytest.mark.parametrize("expert", [(0.5, 0.75, 1, 1.25, 1.5, 1.75)], indirect=True)
def test_dsv41_quarter_rate_worker_uploads_and_verification(fleet):
    x = fleet
    x.publish()
    assert x.serve() == [5] and x.menus == [(0.5, 0.75, 1, 1.25, 1.5, 1.75)]
    assert x.grant.binding_mode == "DIRECT" and not x.worker.active_path.exists()
    collect(x, dsv41=True)


@pytest.mark.parametrize("fleet", [REMOTE], indirect=True)
@pytest.mark.parametrize("expert", [(0.5, 0.75, 1, 1.25, 1.5, 1.75)], indirect=True)
def test_dsv41_sparse_heterogeneous_per_expert_rate_menus(fleet):
    x = fleet
    menus = {"expert-a": (0.75,), "expert-b": (0.5, 1.25, 1.75)}
    jobs = [x.prepare(replace(x.manifest, computation=replace(x.manifest.computation, candidate_rate_menu=menu)), cell)
            for cell, menu in menus.items()]
    manifests = [job["manifest"] for job in jobs]
    x.pump = RelayPump(x.controller, x.client, manifests)
    for job in jobs:
        x.controller.offer(queue=REMOTE, **job)
        assert not x.pump.tick()["refused"]
    sidecars = {key for job in jobs for key in job["sidecar_keys"].values()}
    assert set(x.store.list_keys()["keys"]) == sidecars

    # Starting the second cell can collect claims from the first.
    batches, tick = [], x.pump.tick

    def record():
        result = tick()
        assert not result["refused"]
        batches.append(result)
        return result

    x.pump.tick = record
    assert x.serve() == [5] and not x.worker.active_path.exists()
    x.now += 1
    record()
    grants = [g for batch in batches for g in batch["grants"]]
    claims = [c for batch in batches for c in batch["claims"]]
    assert len(grants) == len(x.menus) == 2
    assert {g.cell_id: menu for g, menu in zip(grants, x.menus, strict=True)} == menus
    assert len(claims) == 4 and sum(len(batch["collected"]) for batch in batches) == 12
    for manifest in manifests:
        grant, = [g for g in grants if g.cell_id == manifest.cell_id]
        assert grant.trust_class == REMOTE and grant.binding_mode == "DIRECT"
        verify_cell(x, manifest, grant, [c for c in claims if c.lease_sha256 == grant.sha256], dsv41=True)
    keys = x.controller.pending_staging_acks(REMOTE)
    assert len(keys) == 4 and set(x.store.list_keys()["keys"]) == sidecars | set(keys)
    ack_candidates(x, keys)
    for key in sidecars:
        x.controller.staging_store.access("ACK", MINT.authorize("ACK", x.now + 60, key))
        assert not x.store._path(key).exists()
    assert not x.store.list_keys()["keys"] and not x.client.poll()


def test_signed_zero_r2_lifecycle(fleet):
    x = fleet
    assert read_json(x.meter + "/healthz") == {"ok": True, "mode": "local_staging"}
    offer, = x.publish()
    assert len(x.store.list_keys()["keys"]) == 4 and status(x).completed_cells == 0
    assert daemon._controller_utc(x.worker) == NOW
    network = x.worker.network
    registration, _, _ = x.worker.enroll(x.manifest.binding, controller_utc_s=NOW)
    assert registration.capability == x.cap and registration.pow_solution
    with pytest.raises(EnrollmentConflict):
        network.post_enrollment("register", registration)
    proof = daemon.solve_pow_challenge(network.request_enrollment_challenge(), registration.worker_public_key_hex)
    forged = replace(registration, pow_solution=proof).signed(VERIFIER)
    with pytest.raises(wire.WorkerRefused, match="403"):
        network.post_enrollment("register", forged)
    x.cap = replace(x.cap, driver_ver="600")
    assert network.fetch_lease_status(registration.worker_key_id, "missing", WORKER, issued_utc_s=NOW) is None
    x.renew = True

    def execute(request):
        saved = wire.loads(x.worker.active_path.read_bytes())
        assert x.worker.active_path.stat().st_mode & 0o777 == 0o600
        assert saved["latest_lease"] == asdict(x.head) and x.head.transition == "RENEW"
        assert saved["offer"] == asdict(offer) and saved["grant"] == asdict(x.grant)
        assert set(saved["upload_tokens"]) == x.manifest.expected_rate_bytes_map.keys() | {
            "GRAM_H13", "GRAM_H2", "PRIOR_H13", "PRIOR_H2"}
        assert status(x).active_hardware_class_counts == {x.cap.gpu_isa: 1}
        x.now = x.grant.expires_utc_s + 1
        assert x.now < x.head.expires_utc_s
        return run_child(request)

    x.run = execute
    assert x.serve() == [5] and not x.worker.active_path.exists()
    assert x.menus == [(1, 1.5)] and sorted(x.ranges) == [(0, 511), (512, 1023), (1024, 1535)]
    assert x.worker.network.accounting.received == 3 * 512 + 4 * 544
    assert x.controller.stored_capability(registration.worker_key_id, x.cap.sha256) == x.cap
    publications = [path for path, code, _ in x.log if code == 200 and path.startswith("/v2/controller/")]
    assert all("/v2/controller/" + kind in publications for kind in ("time", "input", "contract", "offer", "status"))
    assert [code for path, code, _ in x.log if path.endswith("/register")] == [200, 409, 403, 409]
    update, = [daemon.CapabilityUpdateRequest.parse(doc) for path, code, doc in x.log
               if path == "/v2/enroll/capability" and code == 200]
    assert update.authentic(wire.ed25519_public_key(WORKER)) and update.capability == x.cap != registration.capability
    starts = [doc for path, _, doc in x.log if path == "/v2/start"]
    assert len(starts) == 3 and starts[0] == starts[1] == starts[2]
    assert [path for path, _, _ in x.log].count("/v2/claim") == 2
    collect(x)


def test_rejected_cancelled_and_rate_limited_offers(fleet):
    x = fleet
    rejected, cancelled, accepted = x.publish("reject", "cancel", "accept")
    refusal = wire.StartRejection(rejected.offer_id, rejected.manifest_sha256, x.worker.launcher.worker_id,
                                  "NOT_ELIGIBLE", NOW).signed(CONTROLLER)
    x.client.send(PUBLIC, None, "start_reject", asdict(refusal))
    x.cancel = cancelled
    # Spend the first request on the signed clock. The real edge limiter refuses discovery.
    x.app.rate_limiter = EdgeRateLimiter(per_ip=1, window_s=3, clock=lambda: x.now)
    assert x.serve() == [3] and not x.menus
    assert x.log[-1][1] == 429
    x.now += 3
    x.app.rate_limiter = EdgeRateLimiter(clock=lambda: x.now)
    x.client.publish_time(x.now)
    assert x.serve() == [5]
    starts = [(doc["offer_id"], code) for path, code, doc in x.log if path == "/v2/start"]
    assert starts == [(rejected.offer_id, 200), (cancelled.offer_id, 403),
                      (accepted.offer_id, 200), (accepted.offer_id, 200)]
    assert x.menus == [(1, 1.5)] and x.sleeps == [1]
    assert x.grant.manifest_sha256 == accepted.manifest_sha256
    assert len(x.pump.tick()["collected"]) == 6


@pytest.mark.parametrize("transition", ["CANCEL", "REVOKE", "EXPIRE", "SUPERSEDE"])
def test_terminal_lease_stops_live_child(fleet, transition):
    x = fleet
    x.publish()
    signals = []

    def child(request):
        assert x.worker.active_path.exists()
        x.advance(transition)
        proc = SimpleNamespace(pid=42, poll=lambda: -15 if signals else None,
                               send_signal=signals.append, wait=lambda timeout: -15)
        return proc

    x.run = child
    assert x.serve() == [5] and signals == [signal.SIGTERM]
    assert not x.worker.active_path.exists() and x.head.transition == transition
    assert not any(path in ("/v2/claim", "/v2/yield", "/v2/fail") for path, _, _ in x.log)
    assert not any(key.startswith("candidate/") for key in x.store.list_keys()["keys"])


def test_live_cpu_child_receives_renewal_then_sigterm(fleet, monkeypatch):
    import select
    import sys

    x = fleet
    x.publish()
    monkeypatch.setattr(sandbox, "time", SimpleNamespace(monotonic=lambda: x.now))
    script = """import hashlib, select, signal, sys
from pathlib import Path
data = Path(sys.argv[2]).read_bytes()
print("ready", flush=True)
while not select.select([sys.stdin], [], [], 0)[0]:
    data = hashlib.sha256(data).digest()
input()
print(Path(sys.argv[1]).read_text(), flush=True)
signal.pause()
"""

    def receive():
        assert select.select([proc.stdout], [], [], 10)[0]
        return proc.stdout.readline().strip()

    def launch(request):
        nonlocal proc
        deadline = Path(request.output_dir).parent / "lease/deadline"
        proc = subprocess.Popen([sys.executable, "-I", "-c", script, str(deadline), request.input_files[0].local_path],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert receive() == "ready"
        x.advance("RENEW")
        tick = x.worker.launcher.sleep

        def observe(seconds):
            tick(seconds)
            if x.head.transition == "RENEW" and deadline.exists():
                print("read", file=proc.stdin, flush=True)
                assert float(receive()) > request.deadline_monotonic_s
                assert proc.poll() is None
                x.now = x.grant.expires_utc_s - 4
                x.advance("CANCEL")

        x.worker.launcher.sleep = observe
        return proc

    x.run, proc = launch, None
    try:
        assert x.serve() == [5] and x.head.transition == "CANCEL"
        assert x.grant.expires_utc_s < x.now and proc.returncode == -signal.SIGTERM
        assert not x.worker.active_path.exists()
        assert not any(path in ("/v2/claim", "/v2/yield", "/v2/fail") for path, _, _ in x.log)
    finally:
        if proc is not None:
            with proc:
                if proc.poll() is None:
                    proc.kill()


def test_fresh_start_recovers_grant_after_retry_at_offer_expiry(fleet, monkeypatch):
    x = fleet
    offer, = x.publish()
    assert not x.worker.active_path.exists()
    starts = []
    reply = RelayHandler.reply

    def lose_grant(handler, status, headers, body):
        if handler.path == "/v2/start":
            starts.append((x.now, wire.loads(body).get("lease")))
            if len(starts) == 2:
                return reply(handler, 503, [("Retry-After", "300")], b"")
        return reply(handler, status, headers, body)

    monkeypatch.setattr(RelayHandler, "reply", lose_grant)
    assert x.serve() == [5] and not x.worker.active_path.exists()
    assert starts == [(NOW, None), (x.grant.issued_utc_s, asdict(x.grant)),
                      (offer.offer_expires_utc_s, asdict(x.grant))]
    assert x.menus == [(1, 1.5)]
    collect(x)


@pytest.mark.parametrize("retry_across_expiry", [False, True])
def test_crash_after_grant_replays_saved_start_before_discovery(fleet, monkeypatch, retry_across_expiry):
    x = fleet
    offer, = x.publish()
    x.cap = replace(x.cap, gpu_isa="sm_120", uma_flag=False, host_spill_gib=64)
    post = sandbox.OriginRedirectPolicy.post

    def interrupt(network, action, request):
        assert action == "start"
        saved = wire.loads(x.worker.active_path.read_bytes())
        assert saved["grant"] is None and saved["start_request"] == asdict(request)
        reply = post(network, action, request)
        if "lease" in reply:
            raise SystemExit("lost grant response")
        return reply

    with monkeypatch.context() as patch:
        patch.setattr(sandbox.OriginRedirectPolicy, "post", lambda network, action, record:
                      interrupt(network, action, record) if action == "start" else post(network, action, record))
        with pytest.raises(SystemExit, match="lost grant"):
            x.serve()
    saved = daemon._Attempt.load(x.worker.active_path, x.worker.launcher, x.manifest.binding.campaign_id)
    assert saved.capability == x.cap and saved.grant is None and not x.menus
    assert not x.worker.network.fetch_offers(x.manifest.binding.campaign_id)["offers"]
    x.cap = replace(x.cap, host_spill_gib=8)
    x.client.publish_time(x.now)
    x.log.clear()
    probes = []

    def recover(network, action, record):
        if action == "start":
            assert x.worker.active_path.exists() and record == saved.start_request
            probes.append(x.now)
            if retry_across_expiry and len(probes) == 1:
                raise sandbox.RetryableRelayError(503, "300")
        return post(network, action, record)

    monkeypatch.setattr(sandbox.OriginRedirectPolicy, "post", recover)
    assert x.serve() == [5] and not x.worker.active_path.exists()
    assert probes == [x.grant.issued_utc_s] + ([offer.offer_expires_utc_s] if retry_across_expiry else [])
    paths = [path for path, _, _ in x.log]
    assert paths.index("/v2/start") < next(i for i, path in enumerate(paths) if path.startswith("/v2/offers/"))
    assert [doc for path, _, doc in x.log if path == "/v2/start"] == [asdict(saved.start_request)]
    assert x.menus == [(1, 1.5)]
    collect(x)


@pytest.mark.parametrize("outcome,delivered", [
    ("granted", True), ("expired_granted", True), ("pending", False), ("pending", True),
    ("expired", False), ("expired", True),
])
def test_stale_saved_start_recovers_without_crash_loop(fleet, monkeypatch, outcome, delivered):
    x = fleet
    x.controller.offer_s = 10 if outcome.startswith("expired") else 180
    x.controller.ttl = 180
    offer, = x.publish()
    post = sandbox.OriginRedirectPolicy.post

    def interrupt(network, action, request):
        assert action == "start"
        if delivered:
            reply = post(network, action, request)
            if "lease" in reply:
                raise SystemExit("lost grant response")
            if outcome.endswith("granted"):
                return reply
            assert reply == {"id": request.sha256}
        raise SystemExit("crash before grant")

    with monkeypatch.context() as patch:
        patch.setattr(sandbox.OriginRedirectPolicy, "post", lambda network, action, record:
                      interrupt(network, action, record) if action == "start" else post(network, action, record))
        with pytest.raises(SystemExit):
            x.serve()
    saved = daemon._Attempt.load(x.worker.active_path, x.worker.launcher, x.manifest.binding.campaign_id)
    assert saved.grant is None and saved.start_request is not None and not x.menus
    stale = []
    if delivered and outcome in ("pending", "expired"):
        assert any(msg["id"] == saved.start_request.sha256 for msg in x.client.poll())
        stale = [dict(id=saved.start_request.sha256, kind="start", error="stale or future start")]
        if outcome == "pending":
            x.expected_refused = stale
    x.now += 61
    recovered_at = x.now
    x.client.publish_time(x.now)
    x.log.clear()
    assert x.serve() == [5] and not x.worker.active_path.exists() and not x.expected_refused
    starts = [(doc["offer_id"], code, doc["requested_utc_s"])
              for path, code, doc in x.log if path == "/v2/start"]
    assert starts and all(code == 200 for _, code, _ in starts)
    assert starts[0][0] == offer.offer_id and starts[0][2] == recovered_at >= saved.start_request.requested_utc_s + 61
    if outcome == "expired":
        assert len(starts) == 1 and not x.menus
        request, = [doc for path, _, doc in x.log if path == "/v2/start"]
        expired = dict(id=wire.codec.sha256(request), kind="start", error="outside offer interval")
        assert x.pump.tick()["refused"] == [*stale, expired] and not x.client.poll()
    else:
        assert x.menus == [(1, 1.5)]
        collect(x, expected_refused=1 if outcome in ("granted", "expired_granted") else 0)


def test_renewal_refreshes_stale_start_while_offer_open(fleet):
    x = fleet
    x.controller.offer_s = 180
    x.controller.ttl = 120
    x.publish()

    def execute(request):
        x.now += 65
        x.client.publish_time(x.now)
        x.advance("RENEW")
        return run_child(request)

    x.run = execute
    assert x.serve() == [5] and not x.worker.active_path.exists()
    assert x.head.transition == "RENEW" and x.menus == [(1, 1.5)]
    assert all(code == 200 for path, code, _ in x.log if path == "/v2/start")
    assert any(path == "/v2/lease/tokens" and code == 200 for path, code, _ in x.log)
    collect(x)


@pytest.mark.parametrize("transition", ["GRANT", "RENEW", "REVOKE", "elapsed"])
def test_restart_checks_lease_before_discovery(fleet, transition):
    x = fleet
    x.publish()

    def interrupted(request):
        def power_loss(fraction):
            assert fraction == .5
            raise ConnectionError("process lost after the first durable claim")
        x.worker.network.accounting.progress = power_loss
        return run_child(request)

    x.run = interrupted
    assert x.serve() == [5]
    first = x.worker
    assert first.active_path.exists() and len(list(first.progress.glob("*/*.done"))) == 1
    assert len([key for key in x.store.list_keys()["keys"] if key.startswith("candidate/")]) == 1
    if transition in ("RENEW", "REVOKE"):
        x.advance(transition)
    x.run = run_child
    if transition in ("RENEW", "elapsed"):
        x.now = x.grant.expires_utc_s + 1
    x.client.publish_time(x.now)
    x.log.clear()
    assert x.serve() == [5] and first is not x.worker and not first.active_path.exists()
    paths = [path for path, _, _ in x.log]
    assert paths.index("/v2/lease") < next(i for i, path in enumerate(paths) if path.startswith("/v2/offers/"))
    if transition in ("GRANT", "RENEW"):
        assert x.menus == [(1, 1.5), (1.5,)] and paths.count("/v2/claim") == 1
        assert paths.count("/v2/lease/tokens") == int(transition == "RENEW") and "/v2/start" not in paths
        assert x.worker.network.accounting.sent == 348 and x.worker.network.accounting.received == 0
        assert len(list(first.progress.glob("*/*.done"))) == 2
        collect(x)
    else:
        assert paths.count("/v2/claim") == 0 and x.menus == [(1, 1.5)]
        assert not any(path in ("/v2/fail", "/v2/yield") for path in paths)


def test_volunteer_origins_stay_public(fleet):
    x = fleet
    for private in (x.relay, "https://localhost", "https://10.0.0.1", "https://192.168.1.1", "https://[fd00::7]"):
        with pytest.raises(ValueError, match="loopback|non-public"):
            sandbox.OriginRedirectPolicy(private, "https://stage.example.org")
    policy = sandbox.OriginRedirectPolicy("https://relay.example.org", "https://stage.example.org")
    assert policy.input_origin is None and policy.hf == sandbox.HF_ORIGINS
    assert policy.contract_origin == policy.controller
    x.publish()
    private = sandbox.OriginRedirectPolicy(x.relay, x.meter, allow_private_fleet_origins=True)
    assert private.hf == sandbox.HF_ORIGINS
    assert private.fetch_contract(bytes_sha256hex(x.numeric)) == x.numeric
    with pytest.raises(ValueError, match="non-public"):
        sandbox.OriginRedirectPolicy(x.relay, x.meter, hf_origins=[x.mirror], allow_private_fleet_origins=True)
