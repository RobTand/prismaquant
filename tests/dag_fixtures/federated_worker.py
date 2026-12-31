"""One CPU, three bounded input readers and less than 256 MiB per test. No network or GPU."""

from dataclasses import asdict
import io
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from prismaquant import dag_federated_protocol as wire
from prismaquant import pq_worker_daemon_v2 as daemon
from prismaquant import pq_worker_sandbox as sandbox
from prismaquant.dag_federated_prep import expert_numeric_contract
from prismaquant.dag_federated_protocol_v2 import RELAY_LEASE_TYPE, RELAY_TOKENS_TYPE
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


def _deploy_script(tmp_path, name, machine):
    root = Path(__file__).absolute().parents[2] / "deploy"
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
