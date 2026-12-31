"""One CPU, three bounded input readers and less than 256 MiB per test. No network or GPU."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
import io
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
from threading import Event
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import urllib3

from prismaquant import dag_federated_protocol as wire
from prismaquant import pq_worker_daemon_v2 as daemon
from prismaquant import pq_worker_sandbox as sandbox
from prismaquant.dag_federated_enrollment import EnrollmentConflict
from prismaquant.dag_federated_prep import expert_numeric_contract
from prismaquant.dag_federated_protocol_v2 import MAX_RELAY_METADATA_BYTES, RELAY_LEASE_TYPE, RELAY_TOKENS_TYPE
from prismaquant.digests import bytes_sha256hex as digest
from prismaquant.pq_worker_daemon_v2 import GpuSample, VolunteerSupervisorV2
from prismaquant.urtq_names import format_urtq_name


CONTROLLER, WORKER = bytes(range(32)), bytes(range(32, 64))
PUBLIC, KEY = map(wire.ed25519_public_key, (CONTROLLER, WORKER))
WORKER_ID = wire.worker_key_id_from_public_key(KEY)
API, METER = "https://api.example.org", "https://meter.example.org"
HUB, CDN = "https://huggingface.co", "https://cdn-lfs-us-1.hf.co"
AUTH = {"aUtHoRiZaTiOn": "secret", "x-Pq-signature": "sig", "X-PQ-Nonce": "nonce"}
NORMAL = GpuSample(20, 40, 80, ())
RATES = (1, 1.5)
PIN = "1" * 64


def response(status, data=b"", **headers):
    stream = io.BytesIO(data)
    stream.status, stream.headers = status, headers
    return stream


class Process:
    pid = 2_000_000_000

    def __init__(self, code=0):
        self.code, self.signals = code, []

    def poll(self):
        return self.code

    def send_signal(self, sig):
        self.signals.append(sig)
        if sig == signal.SIGKILL:
            self.code = -9

    def wait(self, timeout=None):
        if self.code is None:
            assert timeout == 2
            raise subprocess.TimeoutExpired("sandbox", timeout)
        return self.code


def write_results(request):
    results = []
    for rate in request.rate_menu:
        label = format_urtq_name(rate)
        parts, roles = [], []
        for i, role in enumerate(("w1", "w3", "w2")):
            part = bytes([i + 1]) * int(rate * 32) + b"UTQ1" + bytes(64)
            roles.append(wire.RoleUploadEntry(role, "leaf." + role, len(part), digest(part), role == "w3"))
            parts.append(part)
        data = b"".join(parts)
        upload = wire.UploadReceiptMeta(label, len(data), digest(data), tuple(roles))
        results.append(asdict(wire.SandboxChildResult(upload)))
        (Path(request.output_dir) / (label + ".bin")).write_bytes(data)
    (Path(request.output_dir) / "results.json").write_bytes(wire.codec.encoded(results))
    return Process()


class Https:
    def __init__(self, grant):
        self.grant = grant
        self.software_policy, self.software_requests = None, []
        self.requests, self.uploads, self.posts = [], [], []
        self.range_status, self.tamper, self.disconnect = 206, None, False
        self.tokens = None

    def __call__(self, method, url, headers, body):
        if method == "GET" and url == API + "/v2/software":
            self.software_requests.append(headers)
            policy = self.software_policy
            if policy is None:
                return response(404)
            if headers.get("If-None-Match") == policy.etag:
                return response(304, ETag=policy.etag)
            return response(200, policy.canonical_bytes(), ETag=policy.etag)
        self.requests.append((method, url, headers))
        if method == "POST":
            doc = wire.loads(body)
            if url in (API + "/v2/lease", API + "/v2/lease/tokens"):
                signature = doc.pop("signature")
                domain = RELAY_TOKENS_TYPE if url.endswith("/tokens") else RELAY_LEASE_TYPE
                assert wire.verify_dsse_ed25519(domain, wire.codec.encoded(doc), signature, KEY)
                assert doc["worker_key_id"] == WORKER_ID and doc["attempt_id"] == self.grant.attempt_id
                if url.endswith("/tokens"):
                    if self.tokens is None:
                        return response(404)
                    return response(200, wire.codec.encoded(dict(lease=asdict(self.grant), upload_tokens=self.tokens)))
                return response(200, self.grant.canonical_bytes())
            self.posts.append((url, doc))
            reply = {"id": digest(body)}
            if url.startswith(API + "/v2/enroll/"):
                reply["worker_key_id"] = WORKER_ID
            if url == API + "/v2/start":
                if len(self.posts) > 1:
                    reply["lease"] = asdict(self.grant)
                    if self.tokens:
                        reply["upload_tokens"] = self.tokens
            elif self.disconnect and url == API + "/v2/claim":
                raise ConnectionError("lost claim acknowledgment")
            return response(200, wire.codec.encoded(reply))
        if method == "PUT":
            assert url == METER + "/v2/upload"
            body = b"".join(body)
            label = headers["Authorization"].removeprefix("Bearer token-")
            assert headers["Content-Length"] == str(len(body))
            assert headers["Content-Type"] == "application/octet-stream"
            assert headers["X-PQ-Wire-SHA256"] == digest(body)
            self.uploads.append((label, body))
            key = f"candidate/campaign/cell/{self.grant.upload_token_id}/{label}"
            return response(200, wire.codec.encoded(dict(object_key=key, byte_size=len(body),
                                                          wire_sha256=digest(body), meter_receipt={"utc_day": 1})))
        if url == METER + "/v2/object":
            role = headers["Authorization"].removeprefix("Bearer ")
            data = b"evil" if self.tamper == "gram" else role.encode()[:4]
            return response(200, data)
        assert url.startswith((HUB, CDN))
        assert not AUTH.keys() & headers.keys()
        if url.startswith(HUB):
            assert url == f"{HUB}/source/model/resolve/{'2' * 40}/model.safetensors"
            return response(302, Location=CDN + "/file")
        extent = headers["Range"].removeprefix("bytes=")
        i = int(extent.split("-")[0])
        data = b"evil" if self.tamper == "weight" else bytes([i]) * 4
        return response(self.range_status, data, **{"Content-Range": f"bytes {extent}/24"})


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.setenv("GPU_DEVICE_NUM", "3")
    binding = wire.PublicCampaignBinding("campaign", PIN, "source/model", "2" * 40, "org/output", "mit", "lead", "org")
    entries = []
    for index, role in enumerate(tuple(wire.InputRole)[:5], 1):
        weight = role.startswith("WEIGHT")
        start = 4 * index if weight else 0
        raw = bytes([start]) * 4 if weight else role.encode()[:4]
        entries.append(wire.InputSliceEntry(role, "model.safetensors" if weight else "grams/sidecar.bin",
                                            start, start + 3, 4, digest(raw), wire.GramPacking.NONE if weight
                                            else wire.GramPacking.FP32_UPPER_TRI_PACKED))
    inputs = wire.ComputeInputManifestV2("cell", PIN, tuple(entries))
    numeric = expert_numeric_contract([(inputs, 32, {r: "leaf." + r for r in wire.EXPERT_ROLE_ORDER})])
    computation = wire.ComputationIdentity(PIN, "pqx", PIN, "urtq1-1", digest(numeric), RATES, PIN, PIN)
    software = wire.SoftwareProvenanceRef(PIN, "https://issuer.example.org", "signed-app", PIN, 1, "2.1.0")
    manifest = wire.WorkManifestV2(binding, computation, software, "cell", "routed_moe_encode", 16, 16,
                                   inputs.sha256).signed(CONTROLLER)
    consent = wire.VolunteerCampaignConsent(WORKER_ID, "campaign", "lead", "source/model", "org/output", "mit",
                                            800, 75, 140).signed(WORKER)
    cap = wire.HardwareCapabilityRecord("linux", "aarch64", "sm_121a", "13", "595", PIN, "fp64", (16, 16),
                                        RATES, 128, True, True, False, False, 0)
    oid = "3" * 32
    offer = wire.BoincWorkOfferRef("https://boinc.example.org/", "pq_" + oid, "pq_" + oid + "_0", oid,
                                   "campaign", "cell", manifest.sha256, 900, 1010, 1, None).signed(CONTROLLER)
    grant = wire.ControllerSignedLeaseGrant("campaign", "cell", "attempt", WORKER_ID, "PUBLIC_VOLUNTEER",
                                            manifest.sha256, oid, 1000, 1600, "a" * 32,
                                            manifest.expected_rate_bytes_map,
                                            binding_mode="LATE_ON_SUPERVISOR_START").signed(CONTROLLER)
    http, api, probe = Https(grant), Mock(), Mock()
    probe.sample.return_value = NORMAL
    accounting = sandbox.BoincAccountingHook(api)
    network = sandbox.OriginRedirectPolicy(API, METER, transport=http, accounting=accounting)
    timer = SimpleNamespace(now=12.)

    def advance(duration):
        timer.now += duration

    launcher = sandbox.SandboxLauncher(PUBLIC, KEY, cap, probe, client_version="2.10.0",
                                       cancellation=wire.ChildCancellationPolicy(grace_period_s=2),
                                       device_resolver=lambda _, index, amd: f"/dev/nvidia{index}",
                                       test_runner=Mock(side_effect=write_results), clock=lambda: timer.now, sleep=advance)
    tokens = {e.role: e.role.value for e in inputs.entries}
    tokens.update({label: "token-" + label for label in manifest.expected_rate_bytes_map})
    worker = VolunteerSupervisorV2(launcher, network, WORKER, progress_dir=tmp_path, meter_tokens=lambda _: tokens)
    args = dict(manifest=manifest, inputs=inputs, consent=consent, controller_utc_s=1000,
                numeric_contract=numeric, offer=offer)
    return SimpleNamespace(worker=worker, args=args, run=lambda **kw: worker.execute(**(args | kw)),
                           launcher=launcher, grant=grant, network=network, http=http, api=api, probe=probe)


def test_hostile_slot_cannot_select_code(job, tmp_path, monkeypatch):
    slot = tmp_path / "slot"
    slot.mkdir()
    sentinel = slot / "poisoned"
    (slot / "json.py").write_text(f"open({str(sentinel)!r}, 'w').close()\nraise RuntimeError('slot import')")
    (slot / "job.xml").write_text("<job><append_cmdline_args>1</append_cmdline_args></job>")
    for name in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "LD_PRELOAD"):
        monkeypatch.setenv(name, str(slot))
    # Install a harmless stand-in in a private venv. Isolated Python can only see the installed package.
    env_root = tmp_path / "installed"
    python = env_root / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    home = Path(sys.executable).resolve().parent
    (env_root / "pyvenv.cfg").write_text(f"home = {home}\ninclude-system-site-packages = false\n")
    package = env_root / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages/prismaquant"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "dag_federated_compute_entry.py").write_text(
        "import json, sys\ndef run_compute_child(source, dest):\n"
        "    print(json.dumps([sys.flags.isolated, sys.argv, source, dest]))\n")
    monkeypatch.setattr(sys, "executable", str(python))
    env = job.launcher.environment()
    assert not {"PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "LD_PRELOAD"} & env.keys()
    assert env["CUDA_VISIBLE_DEVICES"] == env["ROCR_VISIBLE_DEVICES"] == env["HIP_VISIBLE_DEVICES"] == "0"
    assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
    command = job.launcher.python_command()
    assert command[1] == "-I"
    run = subprocess.run([*command, "-c", "import json", "--encoder", "slot:evil"], cwd=slot,
                         env=env | {"PYTHONPATH": str(slot)}, capture_output=True, check=True, timeout=30)
    assert wire.loads(run.stdout) == [1, ["pq_routed_encode"], "/request.json", "/out/results.json"]
    assert not sentinel.exists()
    request = SimpleNamespace(input_files=[], output_dir=str(tmp_path))
    wrapped = job.launcher.command(request, tmp_path / "request.json", 4)
    assert "--unshare-net" in wrapped and wrapped[-len(command):] == command
    assert "/dev/nvidia3" in wrapped and "/dev/nvidia0" not in wrapped and str(slot) not in wrapped


@pytest.mark.parametrize("amd", [False, True])
def test_physical_gpu_two_maps_to_child_zero(job, tmp_path, amd):
    capability = job.launcher.capability
    job.probe.index = 2
    if amd:
        capability = replace(capability, gpu_isa="gfx942")
        job.probe.run.return_value = '{"card2":{"PCI Bus":"0000:A1:00.0"}}'
        for minor, bus in ((130, "96"), (136, "a1")):
            device = tmp_path / f"renderD{minor}/device"
            device.mkdir(parents=True)
            (device / "uevent").write_text(f"DRIVER=amdgpu\nPCI_SLOT_NAME=0000:{bus}:00.0\n")
    else:
        job.probe.api.nvmlDeviceGetMinorNumber.return_value = 7
    launcher = sandbox.SandboxLauncher(PUBLIC, KEY, capability, job.probe, client_version="2.10.0", gpu_device_num=2,
                                       device_resolver=lambda *args: sandbox.resolve_gpu_node(*args, drm=tmp_path),
                                       test_runner=job.launcher.test_runner, clock=job.launcher.clock,
                                       sleep=job.launcher.sleep)
    job.worker.launcher = launcher
    assert len(job.run()) == 2
    request = launcher.test_runner.call_args.args[0]
    assert request.gpu_device_num == 0
    env = launcher.environment()
    assert {env[key] for key in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                                 "GPU_DEVICE_NUM")} == {"0"}
    args = launcher.command(request, tmp_path / "request.json", 4)
    binds = [args[i + 1] for i, arg in enumerate(args) if arg == "--dev-bind"]
    optional = [args[i + 1:i + 3] for i, arg in enumerate(args) if arg == "--ro-bind-try"]
    assert ["/opt/prismaquant/pyvenv.cfg"] * 2 in optional
    if amd:
        assert binds == ["/dev/kfd", "/dev/dri/renderD136"]
        job.probe.run.assert_called_once_with(["rocm-smi", "-d", "2", "--showbus", "--json"])
        for path in ("/sys/devices/virtual/kfd", "/sys/class/drm", "/sys/bus/pci"):
            assert [path, path] in optional
    else:
        assert binds == ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia7"]
        job.probe.api.nvmlDeviceGetMinorNumber.assert_called_once_with(job.probe.device)


@pytest.mark.parametrize("url", ["http://huggingface.co/a", "https://x.huggingface.co/a",
                                 "https://127.0.0.1/a", "https://169.254.169.254/a", "https://10.1.2.3",
                                 "https://user@huggingface.co/a", HUB + ":444/a", "https://[::1]/"])
def test_closed_redirects(job, url):
    sends = []

    def send(method, target, headers, body):
        sends.append(target)
        return response(302, Location=CDN + "/b" if len(sends) == 1 else url)

    policy = sandbox.OriginRedirectPolicy(API, METER, transport=send)
    with pytest.raises(ValueError):
        policy.fetch(job.args["inputs"].entries[-1], job.args["manifest"].binding, headers=AUTH)
    assert len(sends) == 2
    with pytest.raises(ValueError):
        policy.validate(url)


def test_auth_never_follows_redirect_to_hub(job):
    calls = []

    def send(method, url, headers, body):
        calls.append(headers)
        if len(calls) == 1:
            return response(307, Location=CDN + "/object")
        return response(200, b"GRAM")

    policy = sandbox.OriginRedirectPolicy(API, METER, transport=send)
    assert policy.fetch(job.args["inputs"].entries[0], job.args["manifest"].binding, headers=AUTH) == b"GRAM"
    assert calls == [AUTH | {"Accept-Encoding": "identity"}, {"Accept-Encoding": "identity"}]
    assert sandbox.strip_pq_headers_for_origin(HUB, AUTH, pq_origins={API, METER}) == {}


@pytest.mark.parametrize("content_range, size", [("bytes 8-11/24", 4), ("bytes 4-7/7", 4),
                                                 ("bytes 4-7/*", 4), ("bytes 4-7/24", 3), ("bytes 4-7/24", 5)])
def test_range_must_match(job, content_range, size):
    entry = next(e for e in job.args["inputs"].entries if e.byte_start == 4)
    policy = sandbox.OriginRedirectPolicy(API, METER, transport=lambda *_: response(
        206, bytes([4]) * size, **{"Content-Range": content_range}))
    with pytest.raises(ValueError):
        policy.fetch(entry, job.args["manifest"].binding)


def test_late_start_raw_claims_guard_rejection_and_resume(job):
    claims = job.run()
    starts = [wire.SupervisorStartRequest.parse(doc) for url, doc in job.http.posts if url.endswith("/start")]
    assert starts[0] == starts[1] and starts[0].requested_utc_s == 1000
    starts[0].require_valid_start(job.args["offer"], job.args["manifest"], job.args["consent"],
                                  job.launcher.capability, KEY, PUBLIC)
    assert len(claims) == len(job.http.uploads) == 2
    for claim, (label, data), size in zip(claims, job.http.uploads, (300, 348), strict=True):
        claim.require_for(job.grant, job.args["manifest"], KEY)
        assert claim.upload.rate_label == label and claim.upload.wire_sha256 == digest(data)
        assert len(data) == size and claim.upload.roles[1].guard_rejected
        assert data[size // 3] == 2
    assert job.network.accounting.received == 20 and job.network.accounting.sent == 648
    job.api.boinc_fraction_done.assert_called_with(1.)
    assert "<bytes_sent>648</bytes_sent>" in job.api.boinc_send_trickle_up.call_args.args[1]
    assert job.run(grant=job.grant) == claims
    assert len(job.http.uploads) == 2 and job.launcher.test_runner.call_count == 1


def test_resume_after_lost_claim_ack_does_not_reuse_put(job):
    job.http.disconnect = True
    with pytest.raises(ConnectionError):
        job.run()
    assert job.http.posts[-1] == job.http.posts[-2] and job.http.posts[-1][0].endswith("/claim")
    assert all(not url.endswith("/fail") for url, _ in job.http.posts)
    job.http.disconnect = False
    claims = job.run(grant=job.grant)
    assert len(claims) == 2 and len(set(label for label, _ in job.http.uploads)) == len(job.http.uploads) == 2
    assert job.launcher.test_runner.call_args.args[0].rate_menu == (1.5,)


def test_signed_grant_advances_slow_clock_and_supplies_tokens(job):
    job.http.tokens = job.worker.tokens(job.grant)
    job.worker.tokens = Mock(side_effect=FileNotFoundError)
    assert len(job.run(controller_utc_s=998)) == 2
    assert job.http.posts[0][1]["requested_utc_s"] == 998
    job.worker.tokens.assert_not_called()
    assert all(not url.endswith("/fail") for url, _ in job.http.posts)


def test_restart_uses_signed_capability_after_available_ram_changes(job):
    initial = replace(job.launcher.capability, gpu_isa="sm_120", uma_flag=False, host_spill_gib=64)
    job.launcher.capability = initial
    job.launcher.test_runner.side_effect = ConnectionError("interrupted")
    with pytest.raises(ConnectionError):
        job.run()
    path = job.worker.active_path
    for change in (dict(gpu_isa="sm_121"), dict(encoding=False), dict(rate_menu=(1,)),
                   dict(image_or_wheel_sha256="a" * 64)):
        job.launcher.capability = replace(initial, **change)
        with pytest.raises(ValueError, match="runtime|ISA"):
            daemon._Attempt.load(path, job.launcher, "campaign")
    job.launcher.capability = replace(initial, host_spill_gib=24)
    saved = daemon._Attempt.load(path, job.launcher, "campaign")
    assert saved.capability == initial and saved.start_request.capability_sha256 == initial.sha256
    job.launcher.test_runner.side_effect = write_results
    assert len(job.run(recovered=saved)) == 2 and not path.exists()


@pytest.mark.parametrize("limit,value", [("max_gpu_temp_c", 39), ("max_power_watts", 79)])
@pytest.mark.parametrize("running", [False, True])
def test_recovery_obeys_stricter_local_gpu_limits(job, limit, value, running):
    job.launcher.test_runner.side_effect = ConnectionError("interrupted")
    with pytest.raises(ConnectionError):
        job.run()
    saved = daemon._Attempt.load(job.worker.active_path, job.launcher, "campaign")
    setattr(job.worker, limit, value)
    assert getattr(saved.consent, limit) > value and saved.consent.authentic(KEY)
    proc = Process(None)
    job.launcher.test_runner = Mock(return_value=proc)
    if running:
        job.probe.sample.side_effect = [replace(NORMAL, temp_c=30, power_watts=50), NORMAL, NORMAL]
    report = job.run(recovered=saved)
    report.require_for(job.grant, KEY)
    assert isinstance(report, wire.LeaseYieldReport) and not job.http.uploads
    assert job.launcher.test_runner.called == running
    assert proc.signals == ([signal.SIGTERM, signal.SIGKILL] if running else [])


@pytest.mark.parametrize("missing", ["all", "sidecar", "expired"])
def test_late_tokens_on_unchanged_lease(job, missing):
    from prismaquant.dag_federated_r2_meter import R2MeteredTokenMint

    job.http.tokens = job.worker.tokens(job.grant)
    tokens = dict(job.http.tokens)
    if missing == "expired":
        tokens["GRAM_H13"] = R2MeteredTokenMint(CONTROLLER).authorize("GET", 1000, "sidecar/campaign/gram")
    elif missing == "sidecar":
        del tokens["GRAM_H13"]
    else:
        tokens.clear()
    job.worker.tokens = Mock(side_effect=AssertionError("local fallback"))
    assert len(job.run(grant=dict(lease=asdict(job.grant), upload_tokens=tokens))) == 2
    assert [url for _, url, _ in job.http.requests].count(API + "/v2/lease/tokens") == 1
    assert len(job.http.uploads) == 2


def test_resume_after_relay_publishes_tokens_for_existing_grant(job):
    tokens = job.worker.tokens(job.grant)
    job.worker.tokens = None
    with pytest.raises(ConnectionError, match="incomplete meter"):
        job.run(grant=job.grant)
    job.launcher.test_runner.assert_not_called()
    saved = daemon._Attempt.load(job.worker.active_path, job.launcher, "campaign")
    job.http.tokens = tokens
    claims = job.run(recovered=saved)
    assert len(claims) == 2 and all(c.lease_sha256 == job.grant.sha256 for c in claims)
    assert [url for _, url, _ in job.http.requests].count(API + "/v2/lease/tokens") == 2


def trusted_direct(job):
    job.launcher.trust_class = wire.TrustClass.TRUSTED_REMOTE_FLEET
    job.http.grant = replace(job.grant, binding_mode="DIRECT", boinc_offer_id_or_none=None,
                             trust_class=job.launcher.trust_class).signed(CONTROLLER)
    return job.http.grant


def test_public_worker_requires_offer_even_for_signed_direct_grants(job):
    direct = replace(job.grant, binding_mode="DIRECT", boinc_offer_id_or_none=None).signed(CONTROLLER)
    for grant in (direct, replace(direct, trust_class="TRUSTED_REMOTE_FLEET").signed(CONTROLLER)):
        with pytest.raises(ValueError, match="signed BOINC offer"):
            job.run(grant=grant, offer=None)
    assert not job.http.requests


def test_direct_lease_response_includes_meter_capabilities(job):
    grant = trusted_direct(job)
    reply = asdict(grant) | {"upload_tokens": job.worker.tokens(grant)}
    job.worker.tokens = None
    claims = job.run(grant=reply, offer=None)
    assert len(claims) == 2 and all(c.lease_sha256 == grant.sha256 for c in claims)


@pytest.mark.parametrize("action,fault", [
    ("start", socket.gaierror(socket.EAI_AGAIN, "DNS retry")),
    ("start", 408), ("claim", 429), ("claim", 502),
    ("claim", urllib3.exceptions.ProtocolError("lost acknowledgment")),
    ("object", urllib3.exceptions.ReadTimeoutError(None, METER, "read timeout")),
    ("upload", urllib3.exceptions.ProtocolError("broken receipt")),
    ("upload", 502),
])
def test_network_fault_retries_without_penalty(job, action, fault):
    attempts = []
    first_role = job.args["inputs"].entries[0].role

    def send(method, url, headers, body):
        if url.endswith("/" + action) and (action != "object" or headers["Authorization"] == "Bearer " + first_role):
            attempts.append(body)
            if len(attempts) == 1:
                if isinstance(fault, socket.gaierror):
                    raise fault
                if isinstance(fault, int):
                    return response(fault)
                stream = job.http(method, url, headers, body)
                stream.read = Mock(side_effect=[stream.read(1), fault])
                return stream
        return job.http(method, url, headers, body)

    job.network.transport = send
    claims = job.run()
    assert len(attempts) >= 2 and len(claims) == 2
    if action in ("start", "claim"):
        assert attempts[0] == attempts[1]
    if action == "upload" and not isinstance(fault, int):
        assert job.http.uploads[0] == job.http.uploads[1]
    assert all(not url.endswith("/fail") for url, _ in job.http.posts)


@pytest.mark.parametrize("action", ["start", "upload"])
def test_stop_wakes_retry_after(job, action):
    job.launcher.sleep = time.sleep
    job.worker.lease_poll_s = 300
    offer = replace(job.args["offer"], offer_expires_utc_s=1400).signed(CONTROLLER)
    stop = job.worker.stop
    waiting, wait = Future(), stop.wait
    reports = []

    def wait_for_stop(seconds):
        waiting.set_result(seconds)
        return wait(seconds)

    def send(method, url, headers, body):
        if url.endswith("/" + action):
            return response(503, **{"Retry-After": "300"})
        if url.endswith("/yield"):
            reports.append(body)
            if len(reports) == 1:
                return response(503)
        return job.http(method, url, headers, body)

    stop.wait = wait_for_stop
    job.network.transport = send
    with ThreadPoolExecutor(1) as pool:
        task = pool.submit(job.run, offer=offer, grant=None if action == "start" else job.grant)
        try:
            assert waiting.result(timeout=5) == 300
        finally:
            stop.set()
        if action == "start":
            with pytest.raises(ConnectionError, match="start interrupted"):
                task.result(timeout=5)
            saved = daemon._Attempt.load(job.worker.active_path, job.launcher, "campaign")
            assert saved.start_request.offer_id == offer.offer_id and saved.grant is None
        else:
            report = task.result(timeout=5)
            report.require_for(job.grant, KEY)
            assert report.reason == "HOST_YIELD" and reports == [report.canonical_bytes()] * 2
            assert not job.worker.active_path.exists()


@pytest.mark.parametrize("during_backoff", [False, True])
@pytest.mark.parametrize("renew", [False, True])
def test_retry_checks_for_missed_renewal_at_expiry(job, during_backoff, renew):
    polls = []
    renewed = replace(wire.LeaseTransitionRecord.parse(asdict(job.grant)), transition="RENEW", transition_seq=1,
                      prev_lease_sha256_or_none=job.grant.sha256, issued_utc_s=1590, expires_utc_s=1800).signed(CONTROLLER)

    def send(method, url, headers, body):
        if method == "PUT":
            if not polls:
                job.launcher.sleep(599 if during_backoff else 601)
                return response(503, **{"Retry-After": "2"})
            assert wire.loads(job.worker.active_path.read_bytes())["latest_lease"] == asdict(renewed)
        if url.endswith("/lease") and (stamp := wire.loads(body)["issued_utc_s"]) >= 1600:
            polls.append(stamp)
            if during_backoff and (len(polls) == 1 or not renew):
                return response(503)
            if renew:
                job.http.grant = renewed
        return job.http(method, url, headers, body)

    job.network.transport = send
    claims = job.run(grant=job.grant)
    assert not job.worker.active_path.exists()
    if renew:
        assert polls[0] == (1600 if during_backoff else 1601)
        assert [claim.upload.rate_label for claim in claims] == [format_urtq_name(rate) for rate in RATES]
        for claim in claims:
            claim.require_for(job.grant, job.args["manifest"], KEY)
    else:
        assert polls == ([1600, 1600] if during_backoff else [1601])
        assert claims is None and not job.http.uploads and not job.http.posts


def test_retry_keeps_renewal_when_token_fetch_fails_at_expiry(job):
    renewed = replace(wire.LeaseTransitionRecord.parse(asdict(job.grant)), transition="RENEW", transition_seq=1,
                      prev_lease_sha256_or_none=job.grant.sha256, issued_utc_s=1590, expires_utc_s=1800).signed(CONTROLLER)
    job.http.tokens = job.worker.tokens(renewed)
    old = job.worker.tokens(job.grant) | {format_urtq_name(RATES[0]): "original"}
    attempt = daemon._Attempt(job.args["offer"], job.args["manifest"], job.args["consent"], job.launcher.capability,
                              grant=job.grant, latest_lease=job.grant, upload_tokens=old)
    attempt.save(job.worker.active_path)
    token_reads = []

    def send(method, url, headers, body):
        if method == "PUT" and job.http.grant == job.grant:
            job.launcher.sleep(600)
            job.http.grant = renewed
            return response(503, **{"Retry-After": "2"})
        if url.endswith("/lease/tokens"):
            token_reads.append(wire.loads(body)["issued_utc_s"])
            if len(token_reads) == 1:
                return response(503)
            assert attempt.latest_lease == renewed and attempt.upload_tokens == old
        return job.http(method, url, headers, body)

    job.network.transport = send
    claims = job.run(recovered=attempt)
    assert token_reads == [1600, 1602] and attempt.upload_tokens == job.http.tokens
    assert [claim.upload.rate_label for claim in claims] == [format_urtq_name(rate) for rate in RATES]
    assert not job.worker.active_path.exists()


@pytest.mark.parametrize("legacy", [False, True])
def test_put_stops_after_three_attempts_without_claim_or_failure(job, legacy):
    def unavailable(method, url, headers, body):
        stream = job.http(method, url, headers, body)
        if method == "PUT":
            stream.read = Mock(side_effect=urllib3.exceptions.ReadTimeoutError(None, url, "receipt timeout"))
        return stream

    job.network.transport = unavailable
    with pytest.raises(ConnectionError):
        job.run()
    assert len(job.http.uploads) == 3 and len(set(job.http.uploads)) == 1
    assert all(url.endswith("/start") for url, _ in job.http.posts)
    journal = job.worker.progress / job.grant.attempt_id
    claim = wire.WorkerClaimEnvelope.parse(wire.loads(next(journal.glob("*.put3")).read_bytes()))
    claim.require_for(job.grant, job.args["manifest"], KEY)
    assert claim.upload.wire_sha256 == digest(job.http.uploads[0][1])
    if legacy:
        journal.rename(job.worker.progress / job.grant.sha256)
    job.network.transport = job.http
    saved = daemon._Attempt.load(job.worker.active_path, job.launcher, "campaign")
    report = job.run(recovered=saved)
    report.require_for(job.grant, KEY)
    assert isinstance(report, wire.LeaseYieldReport) and not job.worker.active_path.exists()
    assert len(job.http.uploads) == 3 and job.launcher.test_runner.call_count == 1
    assert next(journal.glob("*.put3")).read_bytes() == claim.canonical_bytes()


@pytest.mark.parametrize("action", ["yield", "fail"])
def test_terminal_report_retries_identical_signed_bytes(job, action):
    sent = []

    def send(method, url, headers, body):
        if url.endswith("/" + action):
            sent.append(body)
            if len(sent) == 1:
                return response(502)
        return job.http(method, url, headers, body)

    job.network.transport = send
    job.launcher.test_runner = lambda request: Process(75 if action == "yield" else 1)
    report = job.run()
    report.require_for(job.grant, KEY)
    assert sent == [report.canonical_bytes()] * 2


@pytest.mark.parametrize("action,code", [("yield", 75), ("fail", 1)])
@pytest.mark.parametrize("renew", [True, False])
def test_report_refusal_retries_only_after_signed_renewal(job, action, code, renew):
    sent = []
    cls = wire.LeaseYieldReport if action == "yield" else wire.LeaseFailureReportV2

    def send(method, url, headers, body):
        if url.endswith("/" + action):
            sent.append(cls.parse(wire.loads(body)))
            if len(sent) == 1:
                if renew:
                    job.http.grant = replace(wire.LeaseTransitionRecord.parse(asdict(job.grant)),
                        transition="RENEW", transition_seq=1, prev_lease_sha256_or_none=job.grant.sha256,
                        issued_utc_s=1001, expires_utc_s=1700).signed(CONTROLLER)
                return response(403)
        return job.http(method, url, headers, body)

    job.network.transport = send
    job.launcher.test_runner = lambda _: Process(code)
    if renew:
        report = job.run()
        assert len(sent) == 2 and report == sent[1]
        report.require_for(job.http.grant, KEY)
        assert replace(sent[0], lease_sha256=job.http.grant.sha256).signed(WORKER) == report
    else:
        with pytest.raises(wire.WorkerRefused):
            job.run()
        assert len(sent) == 1
    sent[0].require_for(job.grant, KEY)


def test_lost_receipt_cannot_turn_a_retry_budget_shortfall_into_a_failure(job):
    job.network.accounting = sandbox.BoincAccountingHook(transfer_limit_bytes=668)

    def send(method, url, headers, body):
        stream = job.http(method, url, headers, body)
        if method == "PUT" and len(job.http.uploads) == 1:
            raise urllib3.exceptions.ProtocolError("lost receipt")
        return stream

    job.network.transport = send
    with pytest.raises(ConnectionError, match="transfer limit"):
        job.run()
    assert job.network.accounting.sent == 600
    assert all(not url.endswith("/fail") for url, _ in job.http.posts)


def test_child_yields_with_one_durable_rate(job):
    def partial(request):
        write_results(replace(request, rate_menu=(1,)))
        return Process(75)

    job.launcher.test_runner = partial
    report = job.run()
    report.require_for(job.grant, KEY)
    assert report.exit_code == 75 and report.completed_rates == (1,)
    assert [url for url, _ in job.http.posts[-2:]] == [API + "/v2/claim", API + "/v2/yield"]


def test_bad_output_is_never_signed_or_uploaded(job):
    def corrupt(request):
        proc = write_results(request)
        (Path(request.output_dir) / "URTQ1_KA1_M0000.bin").write_bytes(bytes(300))
        return proc

    job.launcher.test_runner = corrupt
    report = job.run()
    report.require_for(job.grant, KEY)
    assert isinstance(report, wire.LeaseFailureReportV2) and not job.http.uploads


def test_expired_grant_and_direct_grant(job):
    direct = trusted_direct(job)
    with pytest.raises(ValueError, match="inactive lease"):
        job.run(grant=direct, offer=None, controller_utc_s=direct.expires_utc_s)
    assert not job.http.requests
    for claim in job.run(grant=direct, offer=None):
        claim.require_for(direct, job.args["manifest"], KEY)


def test_proxy_preserves_certificate_checks_and_refuses_private_dns(monkeypatch):
    proxy = Mock()
    monkeypatch.setattr(urllib3, "ProxyManager", proxy)
    monkeypatch.setattr(sandbox, "getproxies", lambda: {"https": "http://proxy.example.org:8080"})
    monkeypatch.setattr(sandbox, "proxy_bypass", lambda host: False)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/etc/example-ca.pem")
    monkeypatch.setattr(sandbox.socket, "getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", ("10.0.0.1", 443))])
    with pytest.raises(ValueError, match="non-public"):
        sandbox._https("GET", HUB, {}, None)
    proxy.assert_not_called()
    monkeypatch.setattr(sandbox.socket, "getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", ("1.1.1.1", 443))])
    sandbox._https("GET", HUB, {}, None)
    proxy.assert_called_once_with("http://proxy.example.org:8080", cert_reqs="CERT_REQUIRED",
                                  ca_certs="/etc/example-ca.pem")
    options = proxy.return_value.urlopen.call_args.kwargs
    assert options["redirect"] is False and options["preload_content"] is False
    proxy.return_value.clear.assert_called_once()


def test_pinned_addresses_close_pools_and_replace_host(monkeypatch):
    monkeypatch.setattr(sandbox, "getproxies", lambda: {})
    monkeypatch.setattr(sandbox, "proxy_bypass", lambda host: False)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw:
                        [(0, 0, 0, "", (ip, 443)) for ip in ("1.1.1.1", "8.8.8.8")])
    first, second = Mock(), Mock()
    first.urlopen.side_effect = urllib3.exceptions.NewConnectionError(None, "unreachable")
    second.urlopen.return_value = response(200, b"ok")
    pools = Mock(side_effect=[first, second])
    monkeypatch.setattr(urllib3, "HTTPSConnectionPool", pools)
    policy = sandbox.OriginRedirectPolicy(API, METER)
    assert policy._request("GET", HUB, limit=2, headers={"hOsT": "wrong", "host": "also wrong"}) == b"ok"
    assert [call.args[0] for call in pools.call_args_list] == ["1.1.1.1", "8.8.8.8"]
    for pool in (first, second):
        assert pool.urlopen.call_args.kwargs["headers"] == {"Host": "huggingface.co", "Accept-Encoding": "identity"}
        pool.close.assert_called_once()
    assert second.urlopen.return_value.closed


@pytest.mark.parametrize("prefix", ["64:ff9b::", "::ffff:"])
@pytest.mark.parametrize("ip", ["127.0.0.1", "169.254.169.254", "10.0.0.1", "100.64.0.1"])
def test_embedded_nonpublic_ipv4_refused(prefix, ip):
    with pytest.raises(ValueError, match="non-public"):
        sandbox.OriginRedirectPolicy(f"https://[{prefix}{ip}]", METER)


@pytest.mark.parametrize("field", ["manifest", "offer", "consent", "grant"])
def test_bad_signature_stops_before_fetch(job, field):
    if field == "grant":
        job.http.grant = replace(job.grant, signature="0" * 128)
    else:
        job.args[field] = replace(job.args[field], signature="0" * 128)
    with pytest.raises(ValueError):
        job.run()
    assert all(method == "POST" for method, *_ in job.http.requests)
    job.launcher.test_runner.assert_not_called()


def test_consent_version_and_sandbox_are_mandatory(job, monkeypatch):
    for consent in (None, replace(job.args["consent"], campaign_leader_id="other").signed(WORKER)):
        with pytest.raises(ValueError, match="consent"):
            job.run(consent=consent)
    with pytest.raises(ValueError, match="numeric contract"):
        job.run(numeric_contract=b"tampered")
    with pytest.raises(ValueError, match="TUF"):
        job.run(manifest=replace(job.args["manifest"], software=replace(job.args["manifest"].software,
                                                                         min_client_version="3.0.0")).signed(CONTROLLER))
    job.launcher.test_runner = None
    monkeypatch.setattr(sandbox.os, "access", lambda *_: False)
    with pytest.raises(ValueError, match="network sandbox"):
        job.run()
    assert not job.http.requests


@pytest.mark.parametrize("error", ["200", "weight", "gram", "cap"])
def test_signed_input_failure_before_spawn(job, error):
    if error == "200":
        job.http.range_status = 200
    elif error == "cap":
        job.network.accounting = sandbox.BoincAccountingHook(job.api, transfer_limit_bytes=19)
    else:
        job.http.tamper = error
    report = job.run()
    assert isinstance(report, wire.LeaseFailureReportV2) and report.exit_code == 1
    report.require_for(job.grant, KEY)
    assert job.http.posts[-1] == (API + "/v2/fail", asdict(report))
    job.launcher.test_runner.assert_not_called()
    assert not job.http.uploads


@pytest.mark.parametrize("reason", ["temp", "power", "stop"])
def test_measured_preemption(job, reason):
    proc = Process(None)

    def start(request):
        if reason == "stop":
            job.worker.stop.set()
        return proc

    job.launcher.test_runner = start
    sample = replace(NORMAL, temp_c=76 if reason == "temp" else 40,
                     power_watts=141 if reason == "power" else 80, processes=((proc.pid, "compute"),))
    job.probe.sample.side_effect = [NORMAL, sample, sample, NORMAL]
    report = job.run()
    assert proc.signals == [signal.SIGTERM, signal.SIGKILL]
    assert isinstance(report, wire.LeaseYieldReport) and report.exit_code == 75
    report.require_for(job.grant, KEY)
    assert report.request_monotonic_s <= report.exit_monotonic_s < report.vram_released_monotonic_s
    assert job.http.posts[-1] == (API + "/v2/yield", wire.loads(report.canonical_bytes()))


@pytest.mark.parametrize("reason", ["temp", "power", "stop", "expiry"])
@pytest.mark.parametrize("tokens", [False, True])
def test_stalled_lease_poll_cannot_block_local_stop(job, reason, tokens):
    polling, terminated = Event(), Event()
    proc = Process(None)
    advance = job.launcher.sleep

    def stalled(*args, **kwargs):
        polling.set()
        assert terminated.wait(10), "the relay must not hold the child open"
        if tokens:
            return dict(lease=asdict(job.http.grant), upload_tokens=job.worker.tokens(job.http.grant))
        return job.grant

    def trip(_):
        assert polling.wait(10)
        if reason == "stop":
            job.worker.stop.set()
        elif reason == "expiry":
            advance(600)
        else:
            job.probe.sample.return_value = replace(NORMAL, **{"temp_c" if reason == "temp" else "power_watts": 150})

    def start(_):
        if tokens:
            job.http.grant = replace(wire.LeaseTransitionRecord.parse(asdict(job.grant)), transition="RENEW",
                transition_seq=1, prev_lease_sha256_or_none=job.grant.sha256, issued_utc_s=1002,
                expires_utc_s=1602).signed(CONTROLLER)
            job.network.fetch_lease_tokens = stalled
        else:
            job.network.fetch_lease_status = stalled
        job.launcher.sleep = trip
        advance(16)
        return proc

    def terminate(sig):
        assert polling.is_set() and sig == signal.SIGTERM
        proc.code = -sig
        terminated.set()

    proc.send_signal = terminate
    job.launcher.test_runner = start
    result = job.run()
    assert terminated.is_set() and not job.http.uploads
    assert result is None if reason == "expiry" else isinstance(result, wire.LeaseYieldReport)


def test_boinc_cap_reserves_before_transfer_and_covers_upload(job):
    job.network.accounting = sandbox.BoincAccountingHook(job.api, transfer_limit_bytes=319)
    report = job.run()
    report.require_for(job.grant, KEY)
    assert isinstance(report, wire.LeaseFailureReportV2)
    assert job.network.accounting.received == 20 and not job.http.uploads


@pytest.mark.parametrize("expire", [False, True])
def test_staging_interrupts_after_first_chunk(job, expire):
    reads = []

    def first_chunk(size):
        reads.append(size)
        if expire:
            job.launcher.sleep(600)
        else:
            job.worker.stop.set()
        return b"G"

    def send(method, url, headers, body):
        stream = job.http(method, url, headers, body)
        if headers.get("Authorization") == "Bearer GRAM_H13":
            stream.read = first_chunk
        return stream

    job.network.transport = send
    report = job.run()
    assert reads == [4] and not job.http.uploads
    assert report is None if expire else isinstance(report, wire.LeaseYieldReport)
    assert all(not url.endswith("/fail") for url, _ in job.http.posts)
    job.launcher.test_runner.assert_not_called()


def test_sigkill_reap_is_bounded(job):
    proc = Mock()
    proc.wait.side_effect = subprocess.TimeoutExpired("sandbox", 5)
    with pytest.raises(RuntimeError, match="SIGKILL"):
        job.launcher._stop(proc, proc.pid)
    assert [call.kwargs["timeout"] for call in proc.wait.call_args_list] == [2, 5.]
    proc.send_signal.assert_called_with(signal.SIGKILL)


def test_child_deadline_uses_monotonic_time(job, monkeypatch):
    monkeypatch.setattr(sandbox, "time", SimpleNamespace(monotonic=lambda: 5000., process_time=lambda: 0.,
                                                        CLOCK_BOOTTIME=7, clock_gettime=lambda c: 9000. if c == 7 else None))
    assert sandbox.suspend_clock() == 9000.
    job.launcher.clock = sandbox.suspend_clock
    assert len(job.run(grant=job.grant)) == 2
    assert job.launcher.test_runner.call_args.args[0].deadline_monotonic_s == 5600.
    del sandbox.time.CLOCK_BOOTTIME
    assert sandbox.suspend_clock() == 5000.


@pytest.mark.parametrize("value", ["-1", "+2", "01", "64", "1.0", " 1", ""])
def test_boinc_assignment_is_strict(tmp_path, monkeypatch, value):
    monkeypatch.setenv("GPU_DEVICE_NUM", value)
    with pytest.raises(ValueError):
        daemon._resolve_gpu_device_num(tmp_path)
    monkeypatch.setenv("GPU_DEVICE_NUM", "3")
    assert daemon._resolve_gpu_device_num(tmp_path) == 3
    init = tmp_path / "init_data.xml"
    init.write_text(f"<gpu_device_num>{value}</gpu_device_num>")
    with pytest.raises(ValueError):
        daemon._resolve_gpu_device_num(tmp_path)
    init.write_text("<gpu_device_num>63</gpu_device_num>")
    assert daemon._resolve_gpu_device_num(tmp_path) == 63


def test_boinc_slot_refuses_symlinks_and_oversize_xml(tmp_path):
    slot = tmp_path / "slot"
    slot.mkdir()
    target = tmp_path / "private"
    target.write_text("<gpu_device_num>3</gpu_device_num>")
    init = slot / "init_data.xml"
    init.symlink_to(target)
    with pytest.raises(OSError):
        daemon._resolve_gpu_device_num(slot)
    init.unlink()
    init.write_bytes(b"<init/>" + b" " * (256 << 10))
    with pytest.raises(ValueError, match="bound"):
        daemon._resolve_gpu_device_num(slot)
    result = slot / "result.json"
    sandbox.BoincAccountingHook(advisory=lambda f: daemon._boinc_advisory(slot, f)).progress(.5)
    assert wire.loads(result.read_bytes()) == {"status": "advisory_running", "fraction_done": .5}
    result.unlink()
    result.symlink_to(target)
    with pytest.raises(ValueError, match="result file"):
        daemon._boinc_advisory(slot)
    assert target.read_text() == "<gpu_device_num>3</gpu_device_num>"


def installed_boinc(job, tmp_path, monkeypatch, device, binding):
    state, slot = tmp_path / "private", tmp_path / "slot"
    slot.mkdir()
    bundle = slot / "offer_bundle.json"
    manifest, offer = job.args["manifest"], job.args["offer"]

    def save(relative, data):
        path = state / relative
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data if isinstance(data, bytes) else wire.codec.encoded(data))

    save("client.json", dict(controller_public_key=PUBLIC.hex(), devices={str(device): asdict(job.launcher.capability)},
                             probe="nvidia-smi", client_version="2.10.0", transfer_limit_bytes=1000,
                             controller_origin=API, meter_origin=METER))
    save("worker.seed", WORKER)
    monkeypatch.setattr(daemon, "time", SimpleNamespace(monotonic=lambda: 10., sleep=time.sleep))
    stamp = {"monotonic_s": 5} if binding else {"boottime_s": 7}
    save("controller_clock.json", dict(boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                                       utc_s=995, **stamp))
    save(f"inputs/{manifest.input_manifest_sha256}.json", asdict(job.args["inputs"]))
    save(f"contracts/{manifest.computation.numeric_contract_sha256}", job.args["numeric_contract"])
    save(f"consent/{manifest.binding.sha256}.json", asdict(job.args["consent"]))
    if binding:
        save(f"tokens/{job.grant.sha256}.json", job.worker.tokens(job.grant))
    else:
        job.http.tokens = job.worker.tokens(job.grant)
    if device:
        (slot / "init_data.xml").write_text(f"<app_init_data><gpu_device_num>{device}</gpu_device_num></app_init_data>")
    (slot / "client.json").write_text("poison")
    monkeypatch.chdir(slot)
    monkeypatch.setattr(os, "environ", dict(PATH="/usr/bin:/bin", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                                            PYTHONDONTWRITEBYTECODE="1", HOME="/nonexistent", LC_ALL="C"))
    launcher = sandbox.SandboxLauncher
    policy = sandbox.OriginRedirectPolicy
    probe = Mock(return_value=job.probe)
    monkeypatch.setattr(daemon, "NvidiaSmiProbe", probe)
    monkeypatch.setattr(sandbox, "SandboxLauncher", lambda *a, **kw: launcher(
        *a, **kw, test_runner=job.launcher.test_runner, clock=job.launcher.clock, sleep=job.launcher.sleep))
    monkeypatch.setattr(sandbox, "OriginRedirectPolicy", lambda *a, **kw: policy(*a, **kw, transport=job.http))
    job.api.boinc_init.return_value = 0
    monkeypatch.setitem(sys.modules, "boinc_api", job.api if binding else None)
    monkeypatch.setattr(sys, "argv", ["worker", "--boinc-offer", bundle.name])
    monkeypatch.setattr(daemon, "sys", SimpleNamespace(argv=sys.argv, flags=SimpleNamespace(isolated=True)))
    entry = daemon.run_boinc_offer
    monkeypatch.setattr(daemon, "run_boinc_offer", lambda *args: entry(*args, state=state))
    monkeypatch.setattr(daemon.signal, "signal", Mock())
    doc = dict(offer_ref=asdict(offer), work_manifest=asdict(manifest))
    bundle.write_bytes(wire.codec.encoded(doc))
    return bundle, state, probe


@pytest.mark.parametrize("device,binding", [(3, True), (2, False), (0, False)])
def test_installed_boinc_entrypoint_uses_only_data_from_slot(job, tmp_path, monkeypatch, device, binding):
    bundle, _, probe = installed_boinc(job, tmp_path, monkeypatch, device, binding)
    slot, offer = bundle.parent, job.args["offer"]
    doc = wire.loads(bundle.read_bytes())
    bundle.write_bytes(wire.codec.encoded(doc | {"offer_ref": asdict(replace(offer, signature="0" * 128))}))
    with pytest.raises(ValueError, match="unsigned BOINC"):
        daemon.main()
    assert not job.http.requests
    bundle.write_bytes(wire.codec.encoded(doc))
    assert daemon.main() == 0
    probe.assert_called_once_with(device)
    assert len(job.http.uploads) == 2 and job.http.posts[0][1]["requested_utc_s"] == 1000
    raw = (slot / "result.json").read_bytes()
    assert len(raw) <= 128 and wire.loads(raw) == {"status": "advisory_completed"}
    if binding:
        job.api.boinc_init.assert_called()
        job.api.boinc_fraction_done.assert_called_with(1.)
        job.api.boinc_finish.assert_called_once_with(0)
        assert not (slot / "boinc_finish_called").exists()
        assert not (slot / "boinc_temporary_exit").exists()
    else:
        job.api.boinc_init.assert_not_called()
        assert (slot / "boinc_finish_called").read_text() == "0\n"
        assert not (slot / "boinc_temporary_exit").exists()


@pytest.mark.parametrize("outcome", ["expired", "cancelled", "rejected"])
def test_boinc_terminal_offer_does_not_retry(job, tmp_path, monkeypatch, outcome):
    bundle, state, _ = installed_boinc(job, tmp_path, monkeypatch, 2, False)
    offer = job.args["offer"]
    if outcome == "expired":
        job.launcher.sleep(10)
    elif outcome == "cancelled":
        monkeypatch.setattr(type(job.network), "post", Mock(side_effect=wire.WorkerRefused("cancelled")))
    else:
        record = wire.StartRejection(offer.offer_id, offer.manifest_sha256, WORKER_ID, "REFUSED", 1000).signed(CONTROLLER)
        monkeypatch.setattr(type(job.network), "post", Mock(return_value=dict(rejected=asdict(record))))
    assert daemon.run_boinc_offer(bundle, None, Event()) == 1
    assert not list(state.rglob("active-attempt.json")) and not job.launcher.test_runner.called


def test_boinc_temporary_exit_resumes_device_offer_after_expiry(job, tmp_path, monkeypatch):
    bundle, state, _ = installed_boinc(job, tmp_path, monkeypatch, 2, False)
    job.http.disconnect = True
    assert daemon.run_boinc_offer(bundle, None, Event()) == 75
    active = state / "progress" / "device-2" / job.args["offer"].offer_id / "active-attempt.json"
    assert wire.loads(active.read_bytes())["grant"] == asdict(job.grant)
    job.launcher.sleep(12)
    job.http.disconnect = False
    job.http.posts.clear()
    assert daemon.run_boinc_offer(bundle, None, Event()) == 0
    assert not active.exists() and all(url.endswith("/claim") for url, _ in job.http.posts)
    assert job.launcher.test_runner.call_args.args[0].rate_menu == (1.5,)
    assert len(job.http.uploads) == 2


@pytest.mark.parametrize("binding,outcome,expected_rc", [
    (False, 75, 0),
    (True, 75, 0),
    (False, 1, 1),
    (True, 1, 1),
])
def test_boinc_exit_protocol_handles_temporary_and_final_exits(tmp_path, monkeypatch, binding, outcome, expected_rc):
    slot = tmp_path / "slot"
    slot.mkdir()
    bundle = slot / "offer_bundle.json"
    bundle.write_text("{}")
    api = Mock()
    api.boinc_init.return_value = 0
    monkeypatch.chdir(slot)
    monkeypatch.setitem(sys.modules, "boinc_api", api if binding else None)
    monkeypatch.setattr(sys, "argv", ["worker", "--boinc-offer", bundle.name])
    monkeypatch.setattr(daemon, "sys", SimpleNamespace(argv=sys.argv, flags=SimpleNamespace(isolated=True)))
    monkeypatch.setattr(daemon.signal, "signal", Mock())
    monkeypatch.setattr(daemon, "run_boinc_offer", lambda *args: outcome)
    assert daemon.main() == expected_rc
    if outcome == 75:
        if binding:
            api.boinc_temporary_exit.assert_called_once()
            delay, reason = api.boinc_temporary_exit.call_args.args
            assert delay > 0 and isinstance(reason, str) and reason
            api.boinc_finish.assert_not_called()
            assert not (slot / "boinc_temporary_exit").exists()
        else:
            lines = (slot / "boinc_temporary_exit").read_text().splitlines()
            assert len(lines) == 2 and int(lines[0]) > 0 and lines[1]
            assert not (slot / "boinc_finish_called").exists()
    else:
        if binding:
            api.boinc_finish.assert_called_once_with(1)
            api.boinc_temporary_exit.assert_not_called()
        else:
            assert (slot / "boinc_finish_called").read_text() == "1\n"
            assert not (slot / "boinc_temporary_exit").exists()


def test_boinc_exit_files_refuse_symlinks(tmp_path):
    slot = tmp_path / "slot"
    slot.mkdir()
    target = tmp_path / "protected"
    target.write_text("untouched")
    for name in ("boinc_finish_called", "boinc_temporary_exit"):
        link = slot / name
        link.symlink_to(target)
        with pytest.raises(ValueError, match="result file"):
            daemon._write_boinc_slot_file(slot, name, b"0\n")
        link.unlink()
    assert target.read_text() == "untouched"


def test_device_preflight_without_enrollment(job, monkeypatch, capsys):
    monkeypatch.delenv("PQ_WORKER_RATE_MENU", raising=False)
    domain = dict(device=3, runtime="13", gpu_isa="sm_121", vram_total_bytes=128 << 30,
                  vram_free_bytes=100 << 30, is_uma=True, host_spill_bytes=0)
    probe = Mock(return_value=wire.codec.encoded(domain))
    monkeypatch.setattr(daemon, "subprocess", Mock(check_output=probe))
    job.probe.sample.return_value = replace(NORMAL, driver_version="595")
    monkeypatch.setattr(daemon, "NvmlProbe", lambda index: {3: job.probe}[index])
    monkeypatch.setattr(sys, "argv", ["worker", "--preflight-only"])
    monkeypatch.setenv("PQ_WORKER_IMAGE_DIGEST", "sha256:" + PIN)
    assert daemon.main() == 0
    cap = wire.HardwareCapabilityRecord.parse(wire.loads(capsys.readouterr().out))
    assert cap.uma_flag and cap.host_spill_gib == 0 and cap.image_or_wheel_sha256 == PIN
    assert cap.rate_menu == (1, 1.5, 2, 2.5, 3, 3.5)
    assert cap.driver_ver == "595" and cap.vram_gib == 128 and probe.call_args.args[0][-1] == "3"
    with pytest.raises(ValueError, match="local consent"):
        daemon.bootstrap_worker(dict(campaign="campaign", consent={"campaigns": []}))

    menu = (0.5, 0.75, 1, 1.25, 1.75)
    monkeypatch.setenv("PQ_WORKER_RATE_MENU", "")
    with pytest.raises(ValueError):
        daemon.load_v2_config()
    monkeypatch.setenv("PQ_WORKER_RATE_MENU", json.dumps(menu))
    config = daemon.load_v2_config()
    assert config["rate_menu"] == list(menu)
    for flags in ({}, dict(supports_v11_quarter_rates=False), dict(supports_v11_quarter_rates=1)):
        probe.return_value = wire.codec.encoded(domain | flags)
        with pytest.raises(ValueError, match="quarter rates"):
            daemon.detect_capability(config)
    probe.return_value = wire.codec.encoded(dict(domain, supports_v11_quarter_rates=True))
    cap, _ = daemon.detect_capability(config)
    assert cap.rate_menu == menu
    with pytest.raises(ValueError, match="duplicate rate"):
        daemon.detect_capability(dict(config, rate_menu=[0.75, "URTQ1_KA0_M7777"]))
    original = job.args["manifest"]
    manifest = replace(original, computation=replace(original.computation, candidate_rate_menu=menu)).signed(CONTROLLER)
    with pytest.raises(ValueError, match="unqualified runtime"):
        job.launcher.require_runtime(manifest)
    job.launcher.capability = cap
    job.launcher.require_runtime(manifest)


def test_signed_discovery_cache_and_start(job, monkeypatch):
    monkeypatch.setattr(daemon, "_READY", job.worker.progress / "ready")
    args = job.args
    job.worker.cache = job.worker.progress / "cache"
    domain = "application/vnd.prismaquant.controller-time.v2+json"
    clock = dict(protocol=wire.PROTOCOL_V2, utc_s=1000)
    sample = dict(clock, payload_type=domain, signature=wire.sign_dsse_ed25519(domain, wire.codec.encoded(clock), CONTROLLER))
    manifest, page = args["manifest"], dict(offers=[], next_cursor=None)
    wrong = replace(manifest.software, image_or_wheel_sha256="2" * 64)
    for item in (replace(manifest, k=32).signed(CONTROLLER), replace(manifest, software=wrong).signed(CONTROLLER), manifest):
        offer = replace(args["offer"], manifest_sha256=item.sha256).signed(CONTROLLER)
        page["offers"].append(dict(offer=asdict(offer), manifest=asdict(item)))
    bodies = {"/v2/time": wire.codec.encoded(sample), "/v2/offers/campaign?cursor=0&limit=32": wire.codec.encoded(page),
              "/v2/inputs/" + args["inputs"].sha256: args["inputs"].canonical_bytes(),
              "/v2/contracts/" + digest(args["numeric_contract"]): args["numeric_contract"]}
    def fetch(method, url, headers, body):
        assert method == "GET" and url.startswith(API)
        path = url.removeprefix(API)
        if path == "/v2/software":
            return response(404)
        return response(200, bodies.pop(path) if path.startswith(("/v2/inputs/", "/v2/contracts/")) else bodies[path])
    monkeypatch.setattr(daemon, "time", SimpleNamespace(time=lambda: 1000))
    monkeypatch.setattr(daemon, "bootstrap_worker", lambda *_: job.worker)
    monkeypatch.setattr(daemon, "_enroll", lambda *_: args["consent"])
    job.network.transport = fetch
    for _ in range(2):
        stop = daemon.Event()
        execute = Mock(side_effect=lambda *a, **kw: stop.set())
        monkeypatch.setattr(job.worker, "execute", execute)
        assert daemon.serve_v2({"campaign": "campaign"}, stop) == 0
        execute.assert_called_once_with(args["manifest"], args["inputs"], args["consent"], offer=args["offer"],
                                        controller_utc_s=1000, numeric_contract=args["numeric_contract"])
    assert len(bodies) == 2
    bodies["/v2/time"] = wire.codec.encoded(dict(sample, utc_s=1001))
    with pytest.raises(ValueError, match="clock"):
        daemon._controller_utc(job.worker)
    for kwargs in (dict(limit=65), dict(cursor=-1)):
        with pytest.raises(ValueError):
            job.network.fetch_offers("campaign", **kwargs)
    for reply in (response(302, Location=HUB + "/clock"), response(200, b"x" * 4097)):
        job.network.transport = Mock(return_value=reply)
        with pytest.raises(ValueError, match="redirect|oversized"):
            job.network.fetch_controller_time()


def test_deploy_and_restore(tmp_path):
    paths = {p.name: p for p in (Path(__file__).absolute().parents[1] / "deploy").rglob("*") if p.is_file()}
    script, stub, config = paths["pq-deploy"], tmp_path / "docker", tmp_path / "config"
    assert paths["init-project.sh"] == script.parent / "boinc-server/init-project.sh"
    for path in (script, paths["init-project.sh"], paths["podman-nvidia.sh"], paths["pq-flux-run"]):
        subprocess.run(["bash", "-n", path], check=True)
    compose = (script.parent / "relay/compose.yml").read_text()
    assert all(x in compose for x in ('FORWARDED_ALLOW_IPS: "172.31.254.1"', "gateway: 172.31.254.1", "127.0.0.1:8443:8443"))
    stub.write_text("""#!/bin/bash
cd "$PQ_DEPLOY_STATE" && echo "$@" >> commands
case "$*" in
  "network inspect pq-relay-net") cat bridge.json;;
  "network create "*) echo '[{"Driver":"bridge","IPAM":{"Config":[{"Subnet":"172.31.254.0/29","Gateway":"172.31.254.1"}]}}]' > bridge.json;;
  container*) test -f pq-relay.mount;; inspect*deploy*) echo "$PWD/pq-relay";;
  inspect*Id*new) echo new;; inspect*Id*) echo old;;
  inspect*spec*) echo true:old;; inspect*) echo true;;
  create*) for arg; do [[ $arg == *:/run/secrets/pq-relay.json:ro ]] && echo "${arg%%:*}" > new.mount; done; echo new;;
  "rename old pq-relay.prev") mv pq-relay.mount pq-relay.prev.mount;;
  "rename old pq-relay") mv pq-relay.prev.mount pq-relay.mount;;
  rename*) test ! -f "$3.mount" && mv "$2.mount" "$3.mount";;
  "rm -f new") rm pq-relay.mount;; "rm old") rm pq-relay.prev.mount;;
  start*) [[ $(cat "$(cat pq-relay.mount)") != broken ]];;
  exec*) [[ $(cat "$(cat pq-relay.mount)") == good* && ! -e offline ]];;
esac""")
    stub.chmod(0o755)
    (tmp_path / "cosign").symlink_to(stub)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", PQ_DEPLOY_READY_TIMEOUT="0",
               PQ_DEPLOY_STATE=str(tmp_path), PQ_RELAY_CONFIG=str(config), FLUX_JOB_ID="fake")
    catalog, state = tmp_path / "deploy-catalog.json", tmp_path / "pq-relay"
    Path(str(catalog) + ".sigstore.json").touch()
    def deploy(*args):
        return subprocess.run(["bash", script, "relay", "--catalog", catalog, *args], env=env, capture_output=True, text=True)
    arch = "arm64" if os.uname().machine == "aarch64" else "amd64"
    identity = "https://github.com/RobTand/prismaquant/.github/workflows/release.yml@refs/tags/v2.9.0"
    config.write_text("good0")
    for ref in (":latest", "@sha256:" + PIN):
        row = dict(backend="relay", platform="linux/" + arch, registry_ref="ghcr.io/robtand/pq-relay" + ref,
                   digest="sha256:" + PIN, oidc_identity=identity, oidc_issuer="https://token.actions.githubusercontent.com")
        catalog.write_bytes(wire.codec.encoded(dict(schema="prismaquant.deploy.v1", tag="v2.9.0", images=[row])))
        run, valid = deploy("--preflight-only"), ref.startswith("@")
        log = (tmp_path / "commands").read_text()
        assert "verify-blob" in log and ("pull " in log) == valid == (run.returncode == 0) == ("READY" in run.stdout)
    assert not (tmp_path / "bridge.json").exists()
    for name in ("PQ_CONTROLLER_PUBLIC_KEY_HEX", "PQ_RELAY_PORT"):
        env[name] = ""
        run = deploy("--preflight-only")
        assert run.returncode and "legacy" in run.stderr and (tmp_path / "commands").read_text() == log
        del env[name]
    run = deploy("--flux-job")
    assert not run.returncode and "STAGED" in run.stdout and "READY" not in run.stdout and not (state / "current").is_symlink()
    assert deploy().returncode == 0
    config.write_text("goodA")
    assert deploy().returncode == 0
    pointers = [state / "current", state / "previous"]
    targets = [p.resolve(strict=True) for p in pointers]
    assert [(t / "config.json").read_text() for t in targets] == ["goodA", "good0"]
    for bad, expected in (("broken", "Rollback verified"), ("timeout", "Rollback verified"), ("offline", "Rollback failed")):
        config.write_text(bad)
        (tmp_path / bad).touch()
        run = deploy()
        assert run.returncode and expected in run.stderr and "READY" not in run.stdout
        assert ("timed out" in run.stderr) == (bad != "broken")
        assert [p.resolve(strict=True) for p in pointers] == targets
        assert Path((tmp_path / "pq-relay.mount").read_text().strip()).read_text() == "goodA"
    (tmp_path / "offline").unlink()
    assert deploy("--rollback").returncode == 0 and pointers[0].resolve() == targets[1]
    log = (tmp_path / "commands").read_text()
    assert log.count("rename old pq-relay\nstart old\nexec old") == 3
    assert log.count("network create --driver bridge --subnet 172.31.254.0/29 --gateway 172.31.254.1 pq-relay-net") == 1
    assert "--network pq-relay-net -e FORWARDED_ALLOW_IPS=172.31.254.1" in log and "127.0.0.1:8443:8443" in log
    bridge = tmp_path / "bridge.json"
    original = bridge.read_text()
    for pin in ("172.31.254.0/29", "172.31.254.1"):
        bridge.write_text(original.replace(pin, "172.17.0.1"))
        run = deploy()
        assert run.returncode and "Unexpected pq-relay-net" in run.stderr
        assert (tmp_path / "commands").read_text().count("create --label") == log.count("create --label")


def test_weights_and_contract_have_independent_origins(job):
    storage = "https://storage.example.org"
    entry = next(e for e in job.args["inputs"].entries if e.role.startswith("WEIGHT"))
    origin = Mock(side_effect=[response(302, Location=HUB + "/weights"), response(200, b"immutable")])
    policy = sandbox.OriginRedirectPolicy(API, METER, input_origin=storage, transport=origin)
    with pytest.raises(ValueError, match="unlisted origin"):
        policy.fetch(entry, job.args["manifest"].binding)
    assert origin.call_count == 1 and origin.call_args.args[1].startswith(storage + "/source/model/resolve/")
    assert policy.fetch_contract(digest(b"immutable")) == b"immutable"
    assert origin.call_args.args[1] == API + "/v2/contracts/" + digest(b"immutable")
    other = "https://contracts.example.org"
    origin.side_effect = [response(200, b"immutable")]
    policy = sandbox.OriginRedirectPolicy(API, METER, input_origin=storage, contract_origin=other, transport=origin)
    assert policy.fetch_contract(digest(b"immutable")) == b"immutable"
    assert origin.call_args.args[1] == other + "/v2/contracts/" + digest(b"immutable")


def test_bootstrap_signs_only_local_consent(job, tmp_path, monkeypatch):
    config = tmp_path / "worker.json"
    config.write_bytes(wire.codec.encoded(dict(
        controller_public_key=PUBLIC.hex(), controller_origin=API, meter_origin=METER,
        input_origin="https://storage.example.org", campaign="campaign", state_dir=str(tmp_path),
        consent=dict(campaigns=["campaign"], max_gpu_temp_c=63, max_power_watts=99, transfer_limit_bytes=77))))
    monkeypatch.setattr(daemon, "preflight_worker", lambda _: (job.launcher.capability, job.probe))
    monkeypatch.setattr(daemon, "secrets", Mock(token_hex=lambda _: "tmp", token_bytes=Mock(side_effect=[WORKER, CONTROLLER])))
    worker = daemon.bootstrap_worker(daemon.load_v2_config(config))
    state, seed = daemon.open_worker_state(tmp_path, 3)
    assert seed == WORKER and (state / "worker.seed").stat().st_mode & 0o777 == 0o600
    assert daemon.open_worker_state(tmp_path, 4)[1] == CONTROLLER
    assert worker.launcher.gpu == 3 and worker.network.accounting.limit == 77
    worker.network.transport = job.http
    binding = job.args["manifest"].binding
    request, consent, _ = worker.enroll(binding, mode="BOINC_WEAK_KEY", account_key_digest_sha256=PIN, controller_utc_s=1000)
    assert request.authentic(KEY) and consent.authentic(KEY)
    post = job.http.posts[0][1]
    assert post["consent"]["max_gpu_temp_c"] == 63 and post["consent"]["max_power_watts"] == 99
    assert post["capability"] == wire.loads(job.launcher.capability.canonical_bytes())
    worker.enroll = Mock(side_effect=[ConnectionError(), wire.WorkerRefused(), EnrollmentConflict()])
    with pytest.raises(ConnectionError):
        daemon._enroll(worker, binding, 1000)
    with pytest.raises(wire.WorkerRefused):
        daemon._enroll(worker, binding, 1000)
    assert len(job.http.posts) == 1
    pinned = next((worker.progress.parent / "enrolled/consent").iterdir())
    assert daemon._enroll(worker, binding, 1001).authentic(KEY) and wire.loads(pinned.read_bytes())["digest"] == consent.sha256
    restarted = daemon.bootstrap_worker(daemon.load_v2_config(config))
    restarted.network.transport = job.http
    for key, leader in ((PUBLIC, "other"), (KEY, binding.campaign_leader_id)):
        restarted.launcher.controller_key = key
        with pytest.raises(ValueError, match="consent changed"):
            daemon._enroll(restarted, replace(binding, campaign_leader_id=leader), 1002)
    (state / "worker.seed").chmod(0o644)
    with pytest.raises(ValueError, match="unsafe"):
        daemon.open_worker_state(tmp_path, 3)


def test_boinc_signing_directory_and_opt_in_preflight(tmp_path):
    from prismaquant.dag_boinc_adapter import _PLAN

    root = Path(__file__).absolute().parents[1] / "deploy"
    source = root / "boinc"
    plan = wire.loads((source / _PLAN).read_bytes())
    assert {p.name for p in source.iterdir()} == {
        *plan["build_inputs_sha256"], _PLAN, "project_config.xml", "docker-compose.boinc.yml"}
    assert all(digest((source / path).read_bytes()) == sha for path, sha in plan["build_inputs_sha256"].items())
    runtime = tmp_path / "docker"
    runtime.write_text("""#!/bin/bash
if [[ $* == *" run "* ]]; then
    [[ $PWD == */deploy/boinc && $* == *"--no-deps --entrypoint sh server -ec"* ]] || exit 2
    printf '%s' "$*" > "$LOG"
    cat >> "$LOG"
    exit "$CHECK_RESULT"
fi
[[ $* != *" up "* && $* != *"volume create"* ]]
""")
    runtime.chmod(0o755)
    log = tmp_path / "commands"
    env = dict(PATH=f"{tmp_path}:/usr/bin:/bin", FLUX_JOB_ID="pilot", LOG=str(log), BOINC_SERVER_SHA256=PIN,
               BOINC_PUBLIC_ORIGIN="https://boinc.example.org", BOINC_CODE_SIGN_SHA256="2"*64,
               MARIADB_PASSWORD="fixture-a", MARIADB_ROOT_PASSWORD="fixture-b", BOINC_SERVER_REPOSITORY="local/server")
    for code in (1, 0):
        run = subprocess.run(["bash", root / "pq-deploy", "boinc", "--preflight-only"],
                             env=dict(env, CHECK_RESULT=str(code)), capture_output=True, text=True)
        assert run.returncode == code and ("READY" in run.stdout) == (code == 0)
    assert all(s in log.read_text() for s in ("test -s upload_private", "test -s upload_public", "code_sign_public",
               "2"*64, "sha256sum --check", "schema.sql", "constraints.sql", "read_only: true", "network_mode: none"))


def _deploy_script(tmp_path, name, machine):
    root = Path(__file__).absolute().parents[1] / "deploy"
    (tmp_path / "lib").mkdir()
    for path in (name, "lib/podman-nvidia.sh"):
        source = (root / path).read_text().replace("/proc/sys/", f"{tmp_path}/")
        for prefix in ("/dev/nvidia", "/dev/infiniband", "/dev/kfd", "/dev/dri", "/sys/module/amdgpu",
                       "/proc/driver/nvidia/version", "/proc/self/status"):
            source = source.replace(prefix, f"{tmp_path}{prefix}")
        source = source.replace(" /usr/bin/nvidia-smi", f" {tmp_path}/nvidia-smi")
        for prefix in ("/usr/lib/$multiarch", "/lib/$multiarch", "/usr/lib64"):
            source = source.replace(f'"{prefix}"', f'"{tmp_path}{prefix}"')
        (tmp_path / path).write_text(source)
    uname = tmp_path / "uname"
    uname.write_text(f"#!/bin/sh\necho {machine}\n")
    uname.chmod(0o755)
    (tmp_path / "proc/driver/nvidia").mkdir(parents=True)
    (tmp_path / "proc/driver/nvidia/version").touch()
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev/nvidia0").symlink_to("/dev/null")
    link = tmp_path / "bin" / name
    link.parent.mkdir()
    link.symlink_to(tmp_path / name)
    return link


def _worker_deploy(tmp_path, machine):
    script = _deploy_script(tmp_path, "pq-deploy", machine)
    (tmp_path / "user").mkdir()
    (tmp_path / "user/max_user_namespaces").write_text("1")
    stub = tmp_path / "docker"
    stub.write_text("""#!/bin/bash
echo "$@" >> "$PQ_DEPLOY_STATE/commands"
case $1 in
    container) [[ $EXISTING ]];;
    inspect)
        if [[ $4 == candidate ]]; then echo candidate
        elif [[ $EXISTING == owned && $3 == *deploy* ]]; then echo "$PQ_DEPLOY_STATE/pq-worker-0"
        elif [[ $EXISTING == owned && $3 == *spec* ]]; then echo "true:$(readlink "$PQ_DEPLOY_STATE/pq-worker-0/current")"
        else echo "$EXISTING"; fi;;
    create) echo candidate;;
    wait) if [[ $SIGNAL ]]; then kill -TERM "$PPID"; exec sleep 30; else echo 17; fi;;
esac
""")
    stub.chmod(0o755)
    (tmp_path / "cosign").symlink_to(stub)
    config, catalog = tmp_path / "config", tmp_path / "catalog"
    config.write_text("{}")
    identity = "https://github.com/RobTand/prismaquant/.github/workflows/release.yml@refs/tags/v2.9.0"
    arch = "arm64" if machine in ("aarch64", "arm64") else "amd64"
    row = dict(backend="cuda", platform="linux/" + arch, registry_ref="ghcr.io/robtand/pq-worker-cuda@sha256:" + PIN,
               digest="sha256:" + PIN, oidc_identity=identity, oidc_issuer="https://token.actions.githubusercontent.com")
    catalog.write_bytes(wire.codec.encoded(dict(schema="prismaquant.deploy.v1", tag="v2.9.0", images=[row])))
    Path(str(catalog) + ".sigstore.json").touch()
    env = dict(PATH=f"{tmp_path}:/usr/bin:/bin", PQ_DEPLOY_STATE=str(tmp_path), PQ_WORKER_CONFIG=str(config))
    return script, catalog, env


@pytest.mark.parametrize("machine,triplet", [("aarch64", "aarch64-linux-gnu"), ("x86_64", "x86_64-linux-gnu")])
def test_podman_worker_mounts_selected_gpu_and_host_drivers(tmp_path, machine, triplet):
    script, catalog, env = _worker_deploy(tmp_path, machine)
    (tmp_path / "podman").symlink_to("docker")
    dev = tmp_path / "dev"
    for name in ("nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", "nvidia1", "nvidia-modeset", "nvidia1extra"):
        (dev / name).symlink_to("/dev/null")
    (dev / "nvidia2").symlink_to(script)
    smi, binary = tmp_path / "nvidia-smi", tmp_path / "nvidia-smi.595"
    binary.touch(mode=0o755)
    smi.symlink_to(binary.name)
    usr, lib, lib64 = tmp_path / "usr/lib" / triplet, tmp_path / "lib" / triplet, tmp_path / "usr/lib64"
    for directory in (usr, lib, lib64):
        directory.mkdir(parents=True)
    cuda, nvml = usr / "libcuda.so.1", lib64 / "libnvidia-ml.so.1"
    driver = usr / "libcuda.so.595"
    driver.touch()
    cuda.symlink_to(driver.name)
    (lib / driver.name).symlink_to(driver)
    (usr / "libcuda.so.broken").symlink_to("missing")
    (usr / "libcuda.so.dir").mkdir()
    (usr / "libnvidia-other.so.1").touch()
    libs = [nvml, lib / "libnvidia-cfg.so.1"]
    libs += [usr / f"libnvidia-{name}.so.1" for name in ("ptxjitcompiler", "nvvm", "gpucomp", "allocator")]
    for path in libs:
        path.touch()
    commands = tmp_path / "commands"

    def deploy(error=None, device="1"):
        commands.write_text("")
        run = subprocess.run(["bash", script, "worker", "--runtime", "podman", "--device", device, "--catalog", catalog],
                             env=env, capture_output=True, text=True)
        creates = [line.split() for line in commands.read_text().splitlines() if line.startswith("create ")]
        if error:
            assert run.returncode != 0 and error in run.stderr and not creates
        else:
            assert run.returncode == 0, run.stderr
            args, = creates
            return args

    def devices(args):
        return [v.removeprefix(str(tmp_path)) for k, v in zip(args, args[1:]) if k == "--device"]

    args = deploy()
    assert args == deploy()
    assert not any("nvidia.com/gpu" in arg for arg in args)
    assert devices(args) == ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools", "/dev/nvidia0", "/dev/nvidia1"]
    assert {"--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pid=host"} <= set(args)
    assert {"GPU_DEVICE_NUM=1", "CUDA_DEVICE_ORDER=PCI_BUS_ID", f"TRITON_LIBCUDA_PATH=/usr/lib/{triplet}"} <= {
        v for k, v in zip(args, args[1:]) if k == "-e"}
    assert [v for k, v in zip(args, args[1:]) if k == "--security-opt"] == [
        f"seccomp={tmp_path}/worker/bwrap-seccomp.json", "systempaths=unconfined"]
    mounts = [v for k, v in zip(args, args[1:]) if k == "-v"]
    assert f"{binary.resolve()}:/usr/bin/nvidia-smi:ro" in mounts
    assert sorted(m for m in mounts if ":/usr/lib/" in m) == sorted(
        f"{path.resolve()}:/usr/lib/{triplet}/{path.name}:ro" for path in [driver, cuda, *libs])
    deploy("Missing NVIDIA GPU device 2", device="2")
    binary.chmod(0o644)
    (dev / "nvidia-uvm-tools").unlink()
    (dev / "nvidia1").rename(dev / "nvidia7")
    (dev / "nvidia10").symlink_to("/dev/null")
    args = deploy()
    assert devices(args) == ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia0", "/dev/nvidia10", "/dev/nvidia7"]
    assert "GPU_DEVICE_NUM=1" in args and not any("nvidia-smi" in arg or "nvidia-uvm-tools" in arg for arg in args)
    for path in (cuda, nvml, dev / "nvidiactl", dev / "nvidia-uvm"):
        saved = path.rename(tmp_path / "missing")
        deploy("Missing host NVIDIA userspace driver libraries" if path in (cuda, nvml)
               else "Missing NVIDIA control or UVM device")
        saved.rename(path)


_FLUX_IMAGE, _FLUX_DIGEST = "localhost/pq:cached", "sha256:" + PIN
_FLUX_PODMAN_INFO = dict(Id="2" * 64, Digest=_FLUX_DIGEST, RepoDigests=[f"localhost/pq@{_FLUX_DIGEST}"])
_FLUX_ID = "sha256:" + "2" * 64
_FLUX_COMMAND = ["evaluate", "two words", "--flag", ""]
_FLUX_COMMON = ["podman", "run", "--rm", "--pull=never", "--init", "--env-host=false", "--cgroups=disabled",
                "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--tmpfs", "/tmp:rw,nosuid,nodev,mode=1777"]
_FLUX_PODMAN = [*_FLUX_COMMON, "--userns=keep-id"]
_FLUX_USER = ["--user", "1001:1002", "-e", "FLUX_JOB_ID=123"]
_FLUX_PRIVATE = ["--network=none", "--ipc=private"]


@pytest.fixture
def flux_run(tmp_path):
    script = _deploy_script(tmp_path, "pq-flux-run", "aarch64")
    identity = tmp_path / "id"
    identity.write_text('#!/bin/sh\ncase $1 in -u) echo "${CALLER%:*}";; -g) echo "${CALLER#*:}";; esac\n')
    identity.chmod(0o755)
    (tmp_path / "proc/self").mkdir()
    (tmp_path / "proc/self/status").write_text("Name:\ttest\nCpus_allowed_list:\t2-5,8,10-12\n")
    (tmp_path / "dev/infiniband").mkdir()
    (tmp_path / "dev/infiniband/uverbs0").touch()
    for name in ("nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", "nvidia1", "infiniband/uverbs1"):
        (tmp_path / "dev" / name).symlink_to("/dev/null")
    libs = tmp_path / "usr/lib/aarch64-linux-gnu"
    libs.mkdir(parents=True)
    for name in ("libcuda", "libnvidia-ml"):
        (tmp_path / name).touch()
        (libs / f"{name}.so.1").symlink_to(tmp_path / name)
    engine = tmp_path / "podman"
    engine.write_text(r"""#!/bin/bash
if [[ $1 == image ]]; then
    printf '%s\n' "${0##*/}" "$@" > inspected
    cat metadata
    [[ -s metadata ]]
else
    grep '^Cpus_allowed_list:' /proc/self/status > affinity
    printf '%s\n' "${0##*/}" "$@" > executed
    exit 17
fi
""")
    engine.chmod(0o755)
    inspected, executed = tmp_path / "inspected", tmp_path / "executed"

    def run(*options, profile="cpu", image=_FLUX_IMAGE, pin=_FLUX_DIGEST, metadata=_FLUX_PODMAN_INFO,
            job="123", dry_run=True, command=("--", *_FLUX_COMMAND), caller="1001:1002", visibility=None, error=None):
        inspected.unlink(missing_ok=True)
        executed.unlink(missing_ok=True)
        args = ["bash", script, "--profile", profile, "--image", image, *options]
        if pin is not None:
            args += ["--digest", pin]
        if dry_run:
            args.append("--dry-run")
        payload = [metadata] if isinstance(metadata, dict) else metadata
        (tmp_path / "metadata").write_text(payload if isinstance(payload, str) else json.dumps(payload))
        env = dict(PATH=f"{tmp_path}:/usr/bin:/bin", RANK="1", NCCL_DEBUG="INFO", CALLER=caller)
        env.update({"CUDA_VISIBLE_DEVICES": "0,1"} if visibility is None else visibility)
        if job is not None:
            env["FLUX_JOB_ID"] = job
        result = subprocess.run([*args, *command], cwd=tmp_path, env=env, text=True, capture_output=True)
        if error or dry_run:
            assert not executed.exists()
        if error:
            assert result.returncode != 0 and error in result.stderr and not result.stdout, result
            return
        assert result.returncode == (0 if dry_run else 17), result.stderr
        vector = (result.stdout if dry_run else executed.read_text()).splitlines()
        assert inspected.read_text().splitlines() == ["podman", "image", "inspect", image]
        return vector

    return run


@pytest.fixture
def flux_cpus(flux_run, tmp_path):
    status = tmp_path / "proc/self/status"
    status.unlink()
    status.symlink_to("/proc/self/status")
    return sorted(os.sched_getaffinity(0))


def test_flux_run_cpu_preserves_arguments_and_exit_status(flux_run, tmp_path, flux_cpus):
    data = tmp_path / "input data"
    data.touch()
    cpus = ",".join(map(str, flux_cpus[:2]))
    options = ["--name", "pq.job-1", "--workdir", "/work dir", "--entrypoint", "", "--cpuset-cpus", cpus,
               "--ro-mount", f"{data}:/input", "--rw-mount", f"{tmp_path}:/out", "--env", "PQX_TEST=a b=c",
               "--env", "HF_HUB_OFFLINE=1", "--pass-env", "RANK", "--pass-env", "NCCL_DEBUG"]
    expected = [*_FLUX_PODMAN, f"--cpuset-cpus={cpus}", *_FLUX_USER, *_FLUX_PRIVATE,
                "--name", "pq.job-1", "--workdir", "/work dir", "--entrypoint=", "-v", f"{data}:/input:ro",
                "-v", f"{tmp_path}:/out:rw", "-e", "PQX_TEST=a b=c", "-e", "HF_HUB_OFFLINE=1",
                "-e", "RANK=1", "-e", "NCCL_DEBUG=INFO", _FLUX_ID, *_FLUX_COMMAND]
    assert flux_run(*options) == expected
    assert flux_run(*options, dry_run=False) == expected


def test_flux_run_sets_process_affinity_before_podman(flux_run, tmp_path, flux_cpus):
    cpu = str(flux_cpus[-1])
    args = flux_run("--cpuset-cpus", f"{cpu}-{cpu}", dry_run=False)
    assert f"--cpuset-cpus={cpu}-{cpu}" in args
    assert (tmp_path / "affinity").read_text().split() == ["Cpus_allowed_list:", cpu]


@pytest.mark.parametrize("profile", ["gpu-eval", "tp2-serve-ib"])
def test_flux_run_podman_nvidia_profiles(flux_run, tmp_path, profile):
    dev = tmp_path / "dev"
    network = ([*_FLUX_PRIVATE, "--shm-size=4g"] if profile == "gpu-eval" else
               ["--network=host", "--ipc=host", "--ulimit", "memlock=-1:-1", "--device", str(dev / "infiniband")])
    devices = [arg for name in ("nvidiactl", "nvidia-uvm", "nvidia-uvm-tools", "nvidia0", "nvidia1")
               for arg in ("--device", str(dev / name))]
    base = [*_FLUX_PODMAN, "--cpuset-cpus=2-5,8,10-12", *_FLUX_USER, *network]
    devices += ["-v", f"{tmp_path.resolve()}/libcuda:/usr/lib/aarch64-linux-gnu/libcuda.so.1:ro",
                "-v", f"{tmp_path.resolve()}/libnvidia-ml:/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1:ro",
                "-e", "TRITON_LIBCUDA_PATH=/usr/lib/aarch64-linux-gnu"]
    assert flux_run("--device", "1", profile=profile) == [
        *base, "-e", "CUDA_DEVICE_ORDER=PCI_BUS_ID", "-e", "GPU_DEVICE_NUM=1", "-e", "CUDA_VISIBLE_DEVICES=1",
        *devices, _FLUX_ID, *_FLUX_COMMAND]
    assert flux_run("--env", "CUDA_VISIBLE_DEVICES=0,1", profile=profile) == [
        *base, "-e", "CUDA_DEVICE_ORDER=PCI_BUS_ID", *devices, "-e", "CUDA_VISIBLE_DEVICES=0,1",
        _FLUX_ID, *_FLUX_COMMAND]
    (tmp_path / "uname").write_text("#!/bin/sh\necho x86_64\n")
    (tmp_path / "usr/lib/aarch64-linux-gnu").rename(tmp_path / "usr/lib/x86_64-linux-gnu")
    args = flux_run(profile=profile)
    assert "TRITON_LIBCUDA_PATH=/usr/lib/x86_64-linux-gnu" in {v for k, v in zip(args, args[1:]) if k == "-e"}


@pytest.mark.parametrize("profile", ["gpu-eval", "tp2-serve-ib"])
def test_flux_run_requires_gpu_allocation(flux_run, profile):
    for visibility in ({}, {"CUDA_VISIBLE_DEVICES": "-1"}):
        flux_run(profile=profile, visibility=visibility, error="No Flux GPU allocation")


def test_flux_run_nvidia_allocation(flux_run):
    one = {"CUDA_VISIBLE_DEVICES": "1"}
    args = flux_run(profile="gpu-eval", visibility=one)
    assert "GPU_DEVICE_NUM=1" in args and "CUDA_VISIBLE_DEVICES=1" in args
    flux_run("--device", "0", profile="gpu-eval", visibility=one, error="Requested GPU 0 is outside the Flux GPU allocation")
    flux_run("--env", "CUDA_VISIBLE_DEVICES=0", profile="gpu-eval", visibility=one,
             error="Requested CUDA_VISIBLE_DEVICES exceeds the Flux GPU allocation")
    for options, mask in [((), "0,1"), (("--pass-env", "CUDA_VISIBLE_DEVICES"), "0,1"),
                          (("--env", "CUDA_VISIBLE_DEVICES=1"), "1")]:
        args = flux_run(*options, profile="gpu-eval")
        assert [arg for arg in args if arg.startswith(("CUDA_VISIBLE_DEVICES=", "GPU_DEVICE_NUM="))] == [
            f"CUDA_VISIBLE_DEVICES={mask}"]


@pytest.mark.parametrize("mask", ["", "-1", "NoDevFiles", "0,0", "1,", ",0", "0,,1", "1\n0", "01", "2", "64"])
def test_flux_run_rejects_invalid_nvidia_masks(flux_run, mask):
    flux_run(profile="gpu-eval", visibility={"CUDA_VISIBLE_DEVICES": mask}, error="No Flux GPU allocation")
    flux_run("--env", f"CUDA_VISIBLE_DEVICES={mask}", profile="gpu-eval",
             error="Requested CUDA_VISIBLE_DEVICES exceeds the Flux GPU allocation")


@pytest.mark.parametrize("key", ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"])
def test_flux_run_rejects_rocm_masks_on_nvidia(flux_run, key):
    flux_run("--pass-env", key, profile="gpu-eval", visibility={key: "0", "CUDA_VISIBLE_DEVICES": "0"},
             error="ROCm GPU visibility variables are not allowed on NVIDIA")


def test_flux_run_requires_podman(flux_run, tmp_path):
    (tmp_path / "docker").symlink_to("podman")
    for engine in ("docker", "other"):
        flux_run("--runtime", engine, error="Podman is required inside Flux jobs")
        assert not (tmp_path / "inspected").exists()


@pytest.mark.parametrize("machine,caller,user,expected,keep_id", [
    ("aarch64", "1001:1002", None, "1001:1002", True),
    ("arm64", "1001:1002", "1001:1002", "1001:1002", True),
    ("aarch64", "1001:1002", "333:42", "333:42", False),
    ("aarch64", "0:0", None, "0:0", False),
    ("x86_64", "1001:1002", None, "0:0", False),
    ("x86_64", "1001:1002", "1001:1002", "1001:1002", False),
])
def test_flux_run_user_mapping(flux_run, tmp_path, machine, caller, user, expected, keep_id):
    (tmp_path / "uname").write_text(f"#!/bin/sh\necho {machine}\n")
    options = ["--user", user] if user else []
    prefix = _FLUX_PODMAN if keep_id else _FLUX_COMMON
    assert flux_run("--runtime", "podman", *options, caller=caller) == [
        *prefix, "--cpuset-cpus=2-5,8,10-12", "--user", expected, "-e", "FLUX_JOB_ID=123",
        *_FLUX_PRIVATE, _FLUX_ID, *_FLUX_COMMAND]


@pytest.fixture
def rocm_run(flux_run, tmp_path):
    (tmp_path / "proc/driver/nvidia/version").unlink()
    (tmp_path / "sys/module/amdgpu").mkdir(parents=True)
    (tmp_path / "dev/kfd").symlink_to("/dev/null")
    dri = tmp_path / "dev/dri"
    dri.mkdir()
    for index in (128, 129, 130):
        (dri / f"renderD{index}").symlink_to("/dev/null")

    def run(*options, **kwargs):
        return flux_run(*options, profile="gpu-eval", **kwargs)

    return run


def test_flux_run_rocm_requires_render_device(rocm_run, tmp_path):
    dri = tmp_path / "dev/dri"
    (dri / "renderD130").unlink()
    (dri / "renderD129").unlink()
    rocm_run("--device", "0", error="Missing AMD render device")
    (dri / "renderD128").unlink()
    rocm_run("--pass-env", "HIP_VISIBLE_DEVICES", visibility={"HIP_VISIBLE_DEVICES": "0"}, error="Missing AMD render device")


def test_flux_run_rocm_visibility_and_rootless_groups(rocm_run, tmp_path):
    base = [*_FLUX_PODMAN, "--cpuset-cpus=2-5,8,10-12", *_FLUX_USER, *_FLUX_PRIVATE, "--shm-size=4g"]
    devices = ["--device", str(tmp_path / "dev/kfd"), "--device", str(tmp_path / "dev/dri"), "--group-add=keep-groups"]
    one = [*base, "-e", "GPU_DEVICE_NUM=1", "-e", "ROCR_VISIBLE_DEVICES=1", *devices, _FLUX_ID, *_FLUX_COMMAND]
    assert rocm_run("--device", "1") == one
    assert rocm_run(visibility={"HIP_VISIBLE_DEVICES": "1"}) == one
    masks = {key: "0,1" for key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")}
    assert rocm_run(visibility=masks) == [
        *base, "-e", "ROCR_VISIBLE_DEVICES=0,1", *devices, _FLUX_ID, *_FLUX_COMMAND]
    assert rocm_run("--pass-env", "HIP_VISIBLE_DEVICES", visibility=masks) == [
        *base, *devices, "-e", "HIP_VISIBLE_DEVICES=0,1", _FLUX_ID, *_FLUX_COMMAND]
    assert rocm_run("--env", "ROCR_VISIBLE_DEVICES=1") == [
        *base, *devices, "-e", "ROCR_VISIBLE_DEVICES=1", _FLUX_ID, *_FLUX_COMMAND]


def test_flux_run_rocm_root_groups_follow_selected_devices(rocm_run, tmp_path):
    stat = tmp_path / "stat"
    stat.write_text("""#!/bin/sh
[ "$1" = "-c%g" ] || exit 1
case ${2##*/} in kfd) echo 44;; renderD129) echo 106;; renderD*) echo 105;; esac
""")
    stat.chmod(0o755)

    def groups(*options):
        args = rocm_run(*options, caller="0:0", visibility={"ROCR_VISIBLE_DEVICES": "0,1,2"})
        assert "--group-add=keep-groups" not in args
        return [value for flag, value in zip(args, args[1:]) if flag == "--group-add"]

    assert groups() == ["44", "105", "106"]
    assert groups("--device", "1") == ["44", "106"]
    assert groups("--env", "HIP_VISIBLE_DEVICES=0,2") == ["44", "105"]


def test_flux_run_rejects_invalid_rocm_allocations(rocm_run):
    for masks in ({}, {"HIP_VISIBLE_DEVICES": "-1"}, {"ROCR_VISIBLE_DEVICES": "0,0"},
                  {"CUDA_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": ""},
                  {"HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "1"}):
        rocm_run(visibility=masks, error="No Flux GPU allocation")
    rocm_run("--device", "2", error="Requested GPU 2 is outside the Flux GPU allocation")
    for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        for mask in ("", "1,1", "0,2"):
            rocm_run("--env", f"{key}={mask}", error=f"Requested {key} exceeds the Flux GPU allocation")


def test_flux_run_rejects_conflicting_rocm_masks(rocm_run):
    rocm_run("--pass-env", "CUDA_VISIBLE_DEVICES", error="CUDA_VISIBLE_DEVICES is not allowed on ROCm")
    rocm_run("--env", "HIP_VISIBLE_DEVICES=1", "--pass-env", "ROCR_VISIBLE_DEVICES",
             visibility={"ROCR_VISIBLE_DEVICES": "1"}, error="Do not combine HIP_VISIBLE_DEVICES and ROCR_VISIBLE_DEVICES")


@pytest.mark.parametrize("metadata,image_id", [
    (dict(_FLUX_PODMAN_INFO, RepoDigests=[]), _FLUX_ID), (dict(Id=PIN, RepoDigests=None), _FLUX_DIGEST),
    (dict(Id=_FLUX_ID, Digest=None, RepoDigests=["a@sha256:0", f"b@{_FLUX_DIGEST}", "c@sha256:2"]), _FLUX_ID),
    (dict(Id=_FLUX_DIGEST, RepoDigests=None), _FLUX_DIGEST),
])
def test_flux_run_accepts_exact_cached_digest(flux_run, metadata, image_id):
    image = f"{_FLUX_IMAGE}@{_FLUX_DIGEST}"
    for pin in (None, _FLUX_DIGEST):
        assert flux_run(image=image, pin=pin, metadata=metadata) == [
            *_FLUX_PODMAN, "--cpuset-cpus=2-5,8,10-12", *_FLUX_USER, *_FLUX_PRIVATE, image_id, *_FLUX_COMMAND]


def test_flux_run_pins_mutable_tag_with_large_inspect_output(flux_run, flux_cpus):
    metadata = dict(Id="2" * 64, RepoDigests=[f"repo{i}@{_FLUX_ID}" for i in range(2000)] + [f"repo@{_FLUX_DIGEST}"])
    args = flux_run("--env", "PYTORCH_ALLOC_CONF=expandable_segments:True", "--entrypoint", "/bin/sh",
                    "--shm-size", "512M", metadata=metadata, dry_run=False)
    assert _FLUX_IMAGE not in args
    assert args[args.index("--shm-size=512M"):] == [
        "--shm-size=512M", "-e", "PYTORCH_ALLOC_CONF=expandable_segments:True", "--entrypoint", "/bin/sh",
        _FLUX_ID, *_FLUX_COMMAND]


def test_flux_run_rejects_unverified_images(flux_run):
    flux_run(pin=None, error="digest is required")
    flux_run(pin="sha256:1234", error="digest is required")
    flux_run(image=f"{_FLUX_IMAGE}@sha256:{'2' * 64}", error="Image and digest disagree")
    flux_run(image="--privileged", error="Invalid or missing image")
    flux_run(metadata="", error="Cannot inspect cached image")
    for metadata in (
        "{", "{}", [], [{}, {}], {}, dict(Id="other", Digest="sha256:0", RepoDigests=[]),
        dict(Id=123, Digest=_FLUX_DIGEST), dict(Id=PIN, Digest=True), dict(Digest=_FLUX_DIGEST),
        dict(Id="invalid", Digest=_FLUX_DIGEST), dict(Id=_FLUX_ID.upper(), RepoDigests=[f"repo@{_FLUX_DIGEST}"]),
        dict(Id=PIN, RepoDigests=f"repo@{_FLUX_DIGEST}"), dict(Id=PIN, RepoDigests=[f"repo@{_FLUX_DIGEST}", None]),
        dict(Id=PIN + "0", Digest="x" + _FLUX_DIGEST, RepoDigests=[f"repo@{_FLUX_DIGEST}0"]),
        dict(Id=_FLUX_ID, Digest=_FLUX_DIGEST + "0", RepoDigests=[_FLUX_DIGEST, f"repo@x{_FLUX_DIGEST}",
                                                                  f"@{_FLUX_DIGEST}", f"a@b@{_FLUX_DIGEST}"]),
    ):
        flux_run(metadata=metadata, error="Cached image digest mismatch")


def test_flux_run_requires_flux_cpu_affinity_and_command(flux_run, tmp_path):
    flux_run(job=None, error="FLUX_JOB_ID")
    assert not (tmp_path / "inspected").exists()
    for command in ((), ("cmd",), ("--",), ("--", "")):
        flux_run(command=command, error="Specify a command after --")
    assert "--cpuset-cpus=3-4,8,11" in flux_run("--cpuset-cpus", "3-4,8,11")
    for cpus in ("1", "3-8", "2,8,13", "4-3", "2-999999999999999999999"):
        flux_run("--cpuset-cpus", cpus, error="CPU list exceeds the Flux allocation")
    for cpus in ("2,,3", "2-3-4", "2 ", "2;echo"):
        flux_run("--cpuset-cpus", cpus, error="Invalid CPU list")
    (tmp_path / "proc/self/status").write_text("Name:\ttest\n")
    flux_run("--cpuset-cpus", "2", error="Invalid CPU list")


@pytest.mark.parametrize("key", [
    "LD_PRELOAD", "LD_LIBRARY_PATH", "PATH", "BASH_ENV", "ENV", "PYTHONSTARTUP",
    "CUDA_DEVICE_ORDER", "GPU_DEVICE_NUM", "TRITON_LIBCUDA_PATH", "FLUX_JOB_ID", "PQX_", "NCCL_bad",
])
def test_flux_run_rejects_environment_overrides(flux_run, key):
    flux_run("--env", f"{key}=test", error="not allowed")
    flux_run("--pass-env", key, error="not allowed")


@pytest.mark.parametrize("key", ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"])
def test_flux_run_rejects_conflicting_visibility(flux_run, key):
    for option, value in (("--env", f"{key}=0"), ("--pass-env", key)):
        flux_run(option, value, visibility={key: "0"}, error="The cpu profile does not accept GPU visibility variables")
        flux_run("--device", "0", option, value, profile="gpu-eval", visibility={key: "0"},
                 error="Do not combine --device with GPU visibility variables")
    flux_run("--env", f"{key}=", "--pass-env", key, profile="gpu-eval", visibility={key: "0"},
             error=f"Duplicate GPU visibility variable {key}")


def test_flux_run_rejects_invalid_options_and_mounts(flux_run, tmp_path):
    flux_run(profile="other", error="Specify --profile")
    flux_run("--privileged", error="Unknown option")
    flux_run("--pass-env", "WORLD_SIZE", error="Missing environment variable")
    flux_run("--env", "HOME", error="Expected KEY=VAL")
    flux_run("--device", "0", error="does not accept --device")
    flux_run("--device", "64", profile="gpu-eval", error="Invalid GPU index")
    flux_run("--shm-size", "4g", profile="tp2-serve-ib", error="does not accept --shm-size")
    for option, value in (("--name", "-bad"), ("--name", "x" * 129), ("--user", "root"),
                          ("--workdir", "relative"), ("--workdir", "/a\nb"), ("--shm-size", "0g")):
        flux_run(option, value, error="Invalid")
    source = tmp_path / "in\nput"
    source.touch()
    for option in ("--ro-mount", "--rw-mount"):
        for mount in (f"{tmp_path}:/b:rw", f"{tmp_path}:b", "a:/b", f"{tmp_path}/missing:/b", f"{tmp_path}:",
                      f"{source}:/b", f"{tmp_path}:/b\nc"):
            flux_run(option, mount, error="Invalid mount")


def test_flux_run_requires_character_devices_and_driver_libs(flux_run, tmp_path):
    (tmp_path / "dev/infiniband/uverbs1").unlink()
    flux_run(profile="tp2-serve-ib", error="Missing InfiniBand uverbs device")
    flux_run("--device", "2", profile="gpu-eval", error="Requested GPU 2 is outside the Flux GPU allocation")
    (tmp_path / "libcuda").unlink()
    flux_run(profile="gpu-eval", error="Missing host NVIDIA userspace driver libraries")
    (tmp_path / "dev/nvidiactl").unlink()
    flux_run(profile="gpu-eval", error="Missing NVIDIA control or UVM device")
    for name in ("nvidia0", "nvidia1"):
        (tmp_path / "dev" / name).unlink()
    flux_run("--env", "CUDA_VISIBLE_DEVICES=0,1", profile="gpu-eval", error="No supported GPU device or driver")


def test_worker_supervision_and_campaign_rollback(tmp_path):
    root = Path(__file__).absolute().parents[1] / "deploy"
    unit = (root / "worker/pq-worker.service").read_text()
    assert all(s in unit for s in ("Type=exec", "KillMode=mixed", "Restart=on-failure", "RestartSec=5", "--foreground"))
    assert "RemainAfterExit" not in unit and "ExecStop" not in unit
    compose_text = (root / "worker/compose.yml").read_text()
    assert "PQ_CLIENT_VERSION: ${PQ_CLIENT_VERSION:?" in compose_text
    assert "CUDA_DEVICE_ORDER: PCI_BUS_ID" in compose_text
    assert "stop_grace_period: 60s" in compose_text
    script, catalog, env = _worker_deploy(tmp_path, os.uname().machine)
    for expected, args in (("a", ["--campaign", "a"]), ("b", ["--campaign", "b"]),
                           ("a", ["--rollback"]), ("c", ["--rollback", "--campaign", "c", "--foreground"])):
        run = subprocess.run(["bash", script, "worker", "--catalog", catalog, *args], env=env, capture_output=True)
        assert run.returncode == (17 if "--foreground" in args else 0), run.stderr
        assert (tmp_path / "pq-worker-0/current/campaign").read_text().strip() == expected
        creates = [s for s in (tmp_path / "commands").read_text().splitlines() if s.startswith("create ")]
        assert "--gpus all" in creates[-1] and "-e CUDA_DEVICE_ORDER=PCI_BUS_ID" in creates[-1]
        assert f"PQ_WORKER_CAMPAIGN={expected}" in creates[-1] and "PQ_CLIENT_VERSION=2.9.0" in creates[-1]
    commands = tmp_path / "commands"
    assert commands.read_text().endswith("wait candidate\n")
    base = ["bash", script, "worker", "--catalog", catalog, "--foreground"]
    for existing, extra, expected_rc, expected_stops in (
        ("foreign", ["--campaign", "c"], 2, []),
        ("owned", ["--campaign", "c"], 0, ["stop -t 60 owned"]),
        ("owned", [], 0, ["stop -t 60 owned", "stop -t 60 candidate"]),
        ("", ["--campaign", "c"], 0, ["stop -t 60 candidate"]),
    ):
        commands.write_text("")
        run = subprocess.run([*base, *extra], env=dict(env, SIGNAL="1", EXISTING=existing),
                             capture_output=True, timeout=5)
        stops = [line for line in commands.read_text().splitlines() if line.startswith("stop ")]
        assert run.returncode == expected_rc and stops == expected_stops
        if existing == "foreign":
            assert b"another owner" in run.stderr


@pytest.mark.parametrize("mode,args", [("v1", ["--v2-config", "client"]), ("v2", ["--config", "client"]),
                                        ("v2", ["--run-child-spec", "file", "--parent-pid", "42"])])
def test_explicit_v1_entrypoint(monkeypatch, mode, args):
    monkeypatch.setenv("PQ_WORKER_MODE", mode)
    monkeypatch.setattr(sys, "argv", ["worker", *args])
    monkeypatch.setattr(daemon, "_v1_main", lambda: tuple(sys.argv[1:]))
    assert daemon.main() == (("--config", "client") if mode == "v1" else tuple(args))


def test_bootstrap_trust_and_origin_defaults(job, tmp_path, monkeypatch):
    monkeypatch.setattr(daemon, "preflight_worker", lambda _: (job.launcher.capability, job.probe))
    cfg = dict(controller_origin=API, meter_origin=METER, controller_public_key=PUBLIC.hex(), device=0,
               campaign="campaign", state_dir=str(tmp_path), consent=dict(campaigns=["campaign"],
               max_gpu_temp_c=65, max_power_watts=90, transfer_limit_bytes=100))
    worker = daemon.bootstrap_worker(cfg)
    assert worker.launcher.trust_class == wire.TrustClass.PUBLIC_VOLUNTEER
    assert worker.network.hf == sandbox.HF_ORIGINS and worker.network.contract_origin == API
    assert not worker.network.private_origins
    for invalid in ("true", 1, None):
        with pytest.raises(ValueError, match="boolean"):
            daemon.bootstrap_worker(dict(cfg, allow_private_fleet_origins=invalid))
    for invalid in ("DIRECT", "TRUSTED_FLEET"):
        with pytest.raises(ValueError):
            daemon.bootstrap_worker(dict(cfg, trust_class=invalid))
    path = tmp_path / "config"
    path.write_bytes(wire.codec.encoded(dict(cfg, trust_class="TRUSTED_REMOTE_FLEET", allow_private_fleet_origins=True,
                                             contract_origin="https://[fd00::1]")))
    worker = daemon.bootstrap_worker(daemon.load_v2_config(path))
    assert worker.launcher.trust_class == wire.TrustClass.TRUSTED_REMOTE_FLEET
    assert worker.network.contract_origin in worker.network.private_origins
    with pytest.raises(ValueError, match="public enrollment"):
        worker.enroll(job.args["manifest"].binding, controller_utc_s=1000)


def test_private_dns_permission_never_applies_to_hub(job, monkeypatch):
    policy = sandbox.OriginRedirectPolicy(API, METER, allow_private_fleet_origins=True)
    monkeypatch.setattr(sandbox.socket, "getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", ("192.168.0.8", 443))])
    pool = Mock()
    monkeypatch.setattr(urllib3, "HTTPSConnectionPool", pool)
    monkeypatch.setattr(sandbox, "getproxies", lambda: {})
    pool.return_value.urlopen.return_value = response(200, b"{}")
    assert policy.fetch_controller_time() == {}
    assert pool.call_args.kwargs["cert_reqs"] == "CERT_REQUIRED" and pool.call_args.kwargs["assert_hostname"] == "api.example.org"
    entry = next(e for e in job.args["inputs"].entries if e.role.startswith("WEIGHT"))
    with pytest.raises(ValueError, match="non-public"):
        policy.fetch(entry, job.args["manifest"].binding)
    assert pool.call_count == 1
    for origin in ("http://localhost", "https://169.254.169.254", "https://0.0.0.0", HUB + ":443"):
        with pytest.raises(ValueError):
            sandbox.OriginRedirectPolicy(origin, METER, allow_private_fleet_origins=True)


@pytest.mark.parametrize("status,value,delay", [
    (408, "0", 1), (429, "999999", 300), (503, "Thu, 01 Jan 1970 00:16:44 GMT", 4), (503, "bad", None)])
def test_http_backoff(status, value, delay, monkeypatch):
    monkeypatch.setattr(sandbox, "time", SimpleNamespace(time=lambda: 1000))
    policy = sandbox.OriginRedirectPolicy(API, METER, transport=lambda *_: response(status, **{"Retry-After": value}))
    with pytest.raises(sandbox.RetryableRelayError) as caught:
        policy.fetch_controller_time()
    assert (caught.value.status, caught.value.retry_after_s) == (status, delay)


def test_relay_metadata_bounds_and_retry_after(job):
    assert MAX_RELAY_METADATA_BYTES == 65536
    large = response(200, b" " * (MAX_RELAY_METADATA_BYTES + 1))
    job.network.transport = Mock(return_value=large)
    with pytest.raises(ValueError, match="oversized"):
        job.network.fetch_offers("campaign")
    seen = []

    def transport(method, url, headers, body):
        if url.endswith("/claim"):
            seen.append(job.launcher.clock())
            if len(seen) == 1:
                return response(429, **{"Retry-After": "7"})
        return job.http(method, url, headers, body)

    job.network.transport = transport
    assert len(job.run()) == 2 and seen[1] - seen[0] == 7


def test_readiness_requires_controller_time(job, tmp_path, monkeypatch):
    ready = tmp_path / "ready"
    ready.touch()
    monkeypatch.setattr(daemon, "_READY", ready)
    monkeypatch.setattr(daemon, "bootstrap_worker", lambda *_: job.worker)
    stop = daemon.Event()
    monkeypatch.setattr(daemon, "_controller_utc", Mock(side_effect=ConnectionError()))
    monkeypatch.setattr(stop, "wait", lambda _: stop.set())
    assert daemon.serve_v2({"campaign": "campaign"}, stop) == 0 and not ready.exists()
    stop.clear()
    monkeypatch.setattr(daemon, "_controller_utc", lambda _: 1000)
    def discover(*args):
        assert ready.exists()
        stop.set()
        return dict(offers=[], next_cursor=None)
    job.network.fetch_offers = discover
    assert daemon.serve_v2({"campaign": "campaign"}, stop) == 0 and ready.exists()


@pytest.mark.parametrize("field", ["worker_key_id", "manifest_sha256", "offer_id", "signature", None])
def test_only_authentic_bound_rejection_stops_start(job, field):
    rejected = wire.StartRejection(job.args["offer"].offer_id, job.args["manifest"].sha256,
                                   WORKER_ID, "REJECTED", 1000)
    if field in ("worker_key_id", "manifest_sha256", "offer_id"):
        rejected = replace(rejected, **{field: "b" * 64})
    rejected = rejected.signed(WORKER if field == "signature" else CONTROLLER)
    job.network.post = Mock(return_value={"rejected": asdict(rejected)})
    if field:
        with pytest.raises(ValueError, match="rejection"):
            job.run()
    else:
        assert job.run() is None
    assert job.network.post.call_count == 1
    assert job.worker.active_path.exists() == bool(field)


def test_cancel_during_renewal_token_refresh(job):
    renewed = replace(wire.LeaseTransitionRecord.parse(asdict(job.grant)), transition="RENEW", transition_seq=1,
                      prev_lease_sha256_or_none=job.grant.sha256, issued_utc_s=1001, expires_utc_s=1700).signed(CONTROLLER)
    job.network.fetch_lease_status = Mock(return_value=renewed)
    job.network.post = Mock(side_effect=[dict(lease=asdict(job.grant)), wire.WorkerRefused("cancelled offer")])
    assert job.run() is None and not job.worker.active_path.exists()
    assert job.network.post.call_args_list[0] == job.network.post.call_args_list[1]
    assert not job.launcher.test_runner.called and not job.http.uploads


@pytest.mark.parametrize("exit_code", [1, 75])
def test_renewal_while_watching_binds_reports_to_latest_head(job, exit_code):
    renewed = replace(wire.LeaseTransitionRecord.parse(asdict(job.grant)), transition="RENEW", transition_seq=1,
                      prev_lease_sha256_or_none=job.grant.sha256, issued_utc_s=1002, expires_utc_s=1700).signed(CONTROLLER)
    def run(request):
        job.http.grant = renewed
        job.launcher.sleep(601)
        return Process(exit_code)
    job.launcher.test_runner = run
    report = job.run()
    report.require_for(renewed, KEY)
    assert report.exit_code == exit_code and not job.worker.active_path.exists()
    with pytest.raises(ValueError):
        report.require_for(job.grant, KEY)


@pytest.mark.parametrize("field", ["attempt_id", "worker_key_id", "manifest_sha256", "prev_lease_sha256_or_none", "signature"])
def test_invalid_lease_head_cannot_replace_signed_grant(job, field):
    renewal = replace(wire.LeaseTransitionRecord.parse(asdict(job.grant)), transition="RENEW", transition_seq=1,
                      prev_lease_sha256_or_none=job.grant.sha256, expires_utc_s=1700)
    if field != "signature":
        renewal = replace(renewal, **{field: "b" * 64})
    job.network.fetch_lease_status = Mock(return_value=renewal.signed(WORKER if field == "signature" else CONTROLLER))
    with pytest.raises(ValueError, match="lease head"):
        job.run()
    assert not job.http.uploads and not job.launcher.test_runner.called


@pytest.mark.parametrize("cancelled", [False, True])
def test_relisted_rejections_do_not_restart(job, cancelled, monkeypatch):
    args = job.args
    stop = daemon.Event()
    job.worker.cache = job.worker.progress / "cache"
    monkeypatch.setattr(daemon, "_READY", job.worker.progress / "ready")
    monkeypatch.setattr(daemon, "bootstrap_worker", lambda *_: job.worker)
    monkeypatch.setattr(daemon, "_controller_utc", lambda *_: 1000)
    monkeypatch.setattr(daemon, "_enroll", lambda *_: args["consent"])
    monkeypatch.setattr(stop, "wait", lambda _: stop.set())
    item = dict(offer=asdict(args["offer"]), manifest=asdict(args["manifest"]))
    job.network.fetch_offers = Mock(side_effect=[dict(offers=[item], next_cursor=i) for i in (1, None)])
    job.network.fetch_input_manifest = lambda _: args["inputs"]
    job.network.fetch_contract = lambda _: args["numeric_contract"]
    rejected = wire.StartRejection(args["offer"].offer_id, args["manifest"].sha256,
                                   WORKER_ID, "REFUSED", 1000).signed(CONTROLLER)
    job.network.post = Mock(side_effect=wire.WorkerRefused() if cancelled else None,
                            return_value={"rejected": asdict(rejected)})
    assert daemon.serve_v2({"campaign": "campaign"}, stop) == 0
    assert job.network.fetch_offers.call_count == 2 and job.network.post.call_count == 1
    assert not job.launcher.test_runner.called


_ROOT = Path(__file__).absolute().parents[1]
_RELAY_DOCKERFILE = _ROOT / "docker/Dockerfile.pq-relay"


def _check_docker_imports(tmp_path, path, imports):
    text = path.read_text().replace("\\\n", " ")
    copies = "\n".join(re.findall(r"^COPY .+$", text, re.M))
    modules = sorted(set(re.findall(r"prismaquant/([A-Za-z0-9_]+\.py)\b", copies)))
    assert "dag_federated_r2_meter.py" in modules
    pkg = tmp_path / "prismaquant"
    pkg.mkdir()
    src_pkg = _ROOT / "prismaquant"
    for mod in modules:
        (pkg / mod).write_bytes((src_pkg / mod).read_bytes())
    extra = [p for p in sys.path if p and not (Path(p) / "prismaquant").is_dir()]
    probe = """
import json, pathlib, sys
stage = pathlib.Path(sys.argv[1]).resolve()
base = [p for p in sys.path if p and not (pathlib.Path(p) / 'prismaquant').is_dir()]
sys.path[:] = [str(stage)] + base + [p for p in json.loads(sys.argv[2]) if p not in base]
""" + imports + """
copied = {stage / 'prismaquant' / name for name in sys.argv[3:]}
for name, module in sys.modules.copy().items():
    if name == 'prismaquant' or name.startswith('prismaquant.'):
        assert pathlib.Path(module.__file__).resolve() in copied, (name, module.__file__)
print(main.__name__)
"""
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-u", "-c", probe, str(tmp_path), json.dumps(extra), *modules],
        capture_output=True, text=True, timeout=30,
    )
    assert run.returncode == 0 and run.stdout.strip() == "main", run.stderr


@pytest.mark.parametrize("path", [_ROOT / "docker/Dockerfile.pq-worker", _ROOT / "docker/Dockerfile.pq-worker-rocm"])
def test_worker_dockerfiles_copy_complete_importable_entrypoint(tmp_path, path):
    _check_docker_imports(tmp_path, path, """
import prismaquant.wire_producer_contract
from prismaquant.pq_worker_daemon_v2 import main
from prismaquant.dag_federated_compute_entry import run_compute_child
assert callable(run_compute_child)
""")


def test_relay_dockerfile_copy_complete_importable_entrypoint(tmp_path):
    _check_docker_imports(tmp_path, _RELAY_DOCKERFILE, "from prismaquant.dag_federated_relay import main")


def test_transient_background_lease_poll_error_preserves_live_child(job):
    poll_failed = Event()
    calls = []
    advance = job.launcher.sleep

    def fetch_status(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            poll_failed.set()
            raise ConnectionError("HTTP 503")
        return job.grant

    job.network.fetch_lease_status = fetch_status
    proc = Process(None)
    ticks = [0]

    def tick(seconds):
        advance(seconds)
        ticks[0] += 1
        if ticks[0] == 1:
            assert poll_failed.wait(5)
        elif ticks[0] >= 3 and proc.code is None:
            write_results(proc.request)
            proc.code = 0

    def start(request):
        proc.request = request
        job.launcher.sleep = tick
        advance(16)
        return proc

    job.launcher.test_runner = start
    claims = job.run()
    assert len(claims) == 2 and not proc.signals and len(calls) >= 3


def test_forced_poll_waits_for_stale_poll_and_sees_cancel(job):
    in_claim, started_stale, release_stale = Event(), Event(), Event()
    cancelled = replace(wire.LeaseTransitionRecord.parse(asdict(job.grant)), transition="CANCEL",
                        transition_seq=1, prev_lease_sha256_or_none=job.grant.sha256,
                        issued_utc_s=1016, expires_utc_s=1616).signed(CONTROLLER)
    status_calls = [0]

    def status_for_cancel(*args, **kwargs):
        status_calls[0] += 1
        if status_calls[0] <= 2:
            return job.grant
        if status_calls[0] == 3:
            started_stale.set()
            assert release_stale.wait(5)
            return job.grant
        return cancelled

    job.network.fetch_lease_status = status_for_cancel
    orig_post = job.network.post

    def refuse_claim(kind, payload, **kwargs):
        if kind == "claim":
            in_claim.set()
            assert started_stale.wait(5)
            release_stale.set()
            raise wire.WorkerRefused("cancelled")
        return orig_post(kind, payload, **kwargs)

    job.network.post = refuse_claim
    proc = Process(None)
    advance = job.launcher.sleep
    advanced = [False]

    def tick_cancel(seconds):
        advance(seconds)
        if not advanced[0] and in_claim.wait(5):
            advanced[0] = True
            advance(16)

    def start_cancel(request):
        write_results(request)
        job.launcher.sleep = tick_cancel
        return proc

    job.launcher.test_runner = start_cancel
    assert job.run() is None and status_calls[0] >= 4 and not job.worker.active_path.exists()


def test_retry_survives_transient_poll_errors_and_clears_pending(job):
    report_calls = [0]

    def status_flaky(*args, **kwargs):
        report_calls[0] += 1
        if report_calls[0] == 2:
            raise sandbox.RetryableRelayError(503, "20")
        if report_calls[0] == 3:
            raise ConnectionError("HTTP 503 during backoff poll")
        return job.grant

    job.network.fetch_lease_status = status_flaky
    job.probe.sample.return_value = replace(NORMAL, temp_c=150)
    job.launcher.test_runner = Mock(side_effect=write_results)
    report = job.run()
    assert isinstance(report, wire.LeaseYieldReport) and report_calls[0] == 4


@pytest.mark.parametrize("kind", ["image", "campaign", "corrupt"])
def test_serve_clears_incompatible_attempt_and_rejects_corrupt_before_ready(job, kind, monkeypatch):
    job.launcher.test_runner.side_effect = ConnectionError("interrupted")
    with pytest.raises(ConnectionError):
        job.run()
    assert job.worker.active_path.exists()
    ready_file = job.worker.progress / "ready"
    monkeypatch.setattr(daemon, "_READY", ready_file)
    monkeypatch.setattr(daemon, "bootstrap_worker", lambda *_: job.worker)
    monkeypatch.setattr(daemon, "_controller_utc", lambda *_: 1000)
    job.network.fetch_offers = Mock(return_value=dict(offers=[], next_cursor=None))
    stop = daemon.Event()
    monkeypatch.setattr(stop, "wait", lambda _: stop.set())

    campaign = "campaign"
    if kind == "image":
        job.launcher.capability = replace(job.launcher.capability, image_or_wheel_sha256="b" * 64)
    elif kind == "campaign":
        campaign = "other-campaign"
    else:
        job.worker.active_path.write_text("{corrupt")

    if kind == "corrupt":
        with pytest.raises(ValueError):
            daemon.serve_v2({"campaign": campaign}, stop)
        assert not ready_file.exists() and job.worker.active_path.exists()
    else:
        assert daemon.serve_v2({"campaign": campaign}, stop) == 0
        assert ready_file.exists() and not job.worker.active_path.exists()
        assert job.network.fetch_offers.call_count == 1
