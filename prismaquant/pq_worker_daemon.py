"""Opt-in pull worker. Run the reference encoder in a separate process per leaf."""

import argparse
import base64
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
import ctypes
from functools import partial
import http.client
from threading import Event
import os
from pathlib import Path
from pkgutil import resolve_name
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from typing import Protocol
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET

from .dag_federated_enrollment import EnrollmentRequest, PowSolution
from .dag_federated_protocol import (
    ALLOWED_OPERATIONS, CanaryChallenge, CanaryResult, CapabilityTier, CompletionReceipt, LeaseGrant,
    LeaseFailure, LeaseYield, WorkerProfile, WorkUnitSpec, check, check_transport, codec, envelope, loads, federated_number,
    HMAC, TrustClass, VolunteerCampaignConsent, ed25519_public_key, sign_payload,
)
from .dag_federated_verify import (
    canary_case, cost_report, evaluate, output_leaf, parity_report, reference_encode, resolve_leaf,
)
from .digests import bytes_sha256hex, file_digest_sha256hex
from .file_identity import file_stat_signature
from .staged_manifest import open_regular


@dataclass(frozen=True)
class GpuSample:
    free_vram_gib: float
    temp_c: float
    power_watts: float
    processes: tuple[tuple[int, str], ...]
    driver_version: str | None = None


def _meminfo():
    return Path("/proc/meminfo").read_text()


def _available(reader):
    return int(re.search(r"^MemAvailable:\s+(\d+) kB", reader(), re.M)[1]) / 2**20


def detect_runtime_identity(probe, profile, sample=None, *, image_file="/etc/pq-worker-image-digest"):
    sample = sample or probe.sample()
    check.require(sample is not None, "missing device sample")
    image = os.getenv("PQ_WORKER_IMAGE_DIGEST")
    if not image and Path(image_file).exists():
        image = Path(image_file).read_text().strip()
    arch = getattr(probe, "arch", None) or profile.arch
    return replace(profile, driver_version=sample.driver_version or profile.driver_version,
                   image_digest=image or profile.image_digest, arch=arch,
                   platform=arch + profile.platform[len(profile.arch):])


class GpuProbe(Protocol):
    def sample(self) -> GpuSample: ...


class NvmlProbe:
    def __init__(self, index=0, *, nvml=None, meminfo_reader=_meminfo):
        self.meminfo_reader = meminfo_reader
        if nvml is None:
            import pynvml as nvml
        self.api = nvml
        nvml.nvmlInit()
        self.device = nvml.nvmlDeviceGetHandleByIndex(index)

    def sample(self):
        api, gpu = self.api, self.device
        processes = (*api.nvmlDeviceGetComputeRunningProcesses(gpu), *api.nvmlDeviceGetGraphicsRunningProcesses(gpu))
        try:
            free = api.nvmlDeviceGetMemoryInfo(gpu).free / 2**30
        except api.NVMLError_NotSupported:
            free = _available(self.meminfo_reader)
        return GpuSample(free,
                         api.nvmlDeviceGetTemperature(gpu, api.NVML_TEMPERATURE_GPU),
                         api.nvmlDeviceGetPowerUsage(gpu) / 1000,
                         tuple((p.pid, os.fsdecode(api.nvmlSystemGetProcessName(p.pid))) for p in processes),
                         os.fsdecode(api.nvmlSystemGetDriverVersion()))


_smi = partial(subprocess.check_output, timeout=4, text=True)


class NvidiaSmiProbe:
    def __init__(self, index=0, *, run=_smi, meminfo_reader=_meminfo):
        self.index, self.run, self.meminfo_reader = index, run, meminfo_reader

    def sample(self):
        root = ET.fromstring(self.run(["nvidia-smi", "-i", str(self.index), "-q", "-x"]))
        gpu = root.find("gpu")
        processes = gpu.find("processes")
        check.require(processes is not None and (processes.text or "").strip() in ("", "None"), "no process data")
        power = next(value for tag in ("gpu_power_readings/instant_power_draw", "gpu_power_readings/average_power_draw",
                                        "gpu_power_readings/power_draw", "power_readings/power_draw")
                     if (value := gpu.findtext(tag, "").strip()) not in ("", "N/A", "Not Supported"))
        free = gpu.findtext("fb_memory_usage/free").strip()
        return GpuSample(_available(self.meminfo_reader) if free == "N/A" else float(free.split()[0]) / 1024,
                         float(gpu.findtext("temperature/gpu_temp").split()[0]), float(power.split()[0]),
                         tuple((int(p.findtext("pid")), p.findtext("process_name")) for p in processes),
                         root.findtext("driver_version"))


def _graphics():
    result = subprocess.run(["fuser", "/dev/dri/renderD128"], capture_output=True, text=True, timeout=4)
    check.require(result.returncode in (0, 1) and not (result.returncode and result.stderr), "no graphics data")
    return [(int(pid), Path(f"/proc/{pid}/comm").read_text().strip()) for pid in result.stdout.split()]


class RocmSmiProbe:
    def __init__(self, index=0, *, run=_smi, graphics_probe=None):
        self.index, self.run, self.graphics = index, run, graphics_probe

    def sample(self):
        data = loads(self.run(["rocm-smi", "-d", str(self.index), "--showmeminfo", "vram", "--showtemp",
                               "--showpower", "--showdriverversion", "--showpids", "--json"]))
        card, system = data[f"card{self.index}"], data.get("system", {})
        def metric(*names):
            return float(next(card[k] for k in names if k in card))
        free = metric("VRAM Total Memory (B)") - metric("VRAM Total Used Memory (B)")
        processes = list(self.graphics()) if self.graphics else []
        driver = None
        for key, value in (card | system).items():
            if key.startswith("PID"):
                name = value.split(",")[0].strip() if isinstance(value, str) else value["Process Name"]
                processes.append((int(key[3:]), name))
            elif "version" in key.lower() and ("driver" in key.lower() or "rocm" in key.lower()):
                driver = str(value)
            elif key in system:
                check.require(key == "Processes" and not value, "unsupported process report")
        if not driver and self.run is _smi:
            with suppress(FileNotFoundError):
                driver = Path("/sys/module/amdgpu/version").read_text().strip()
        return GpuSample(free / 2**30, metric("Temperature (Sensor edge) (C)", "Temperature (Sensor junction) (C)"),
                         metric("Average Graphics Package Power (W)", "Current Socket Graphics Package Power (W)"),
                         tuple(processes), driver)


_MAX_TEMP_C, _MAX_POWER_WATTS = 75, 140


class IdleGuard:
    """Quiet hours are a half-open UTC interval. Equal endpoints permit all hours."""

    def __init__(self, probe: GpuProbe, *, user_reserve_gib=1, max_temp_c=_MAX_TEMP_C, max_power_watts=_MAX_POWER_WATTS,
                 run_max_temp_c=None, run_max_power_watts=None, power_envelope_w=0,
                 quiet_hours=(0, 0), compositors=(), clock=time.time):
        self.probe, self.clock = probe, clock
        self.last_probe_ok = False
        self.reserve = federated_number(user_reserve_gib)
        self.temp, self.power = federated_number(max_temp_c, positive=True), federated_number(max_power_watts, positive=True)
        self.run_temp = self.temp if run_max_temp_c is None else federated_number(run_max_temp_c, positive=True)
        self.envelope = federated_number(power_envelope_w)
        self.run_power = None if run_max_power_watts is None else federated_number(run_max_power_watts, positive=True)
        self.start, self.end = quiet_hours
        for hour in quiet_hours:
            check.integer(hour, where="hour", minimum=0, maximum=23)
        self.compositors = set(compositors)

    def idle(self, unit_peak_vram_gib, own_pids=()):
        self.last_probe_ok = False
        try:
            sample = self.probe.sample()
            if sample is None:
                return None
            free, temp_c, watts = federated_number(sample.free_vram_gib), federated_number(sample.temp_c), federated_number(sample.power_watts)
            self.last_probe_ok = True
            hour = time.gmtime(self.clock()).tm_hour
            quiet = self.start == self.end or (hour - self.start) % 24 < (self.end - self.start) % 24
            temp = self.run_temp if own_pids else self.temp
            power = (self.run_power or max(self.power, self.envelope)) if own_pids else self.power
            if (quiet and free >= federated_number(unit_peak_vram_gib) + self.reserve and temp_c <= temp and watts <= power
                    and all(pid in own_pids or Path(name).name in self.compositors for pid, name in sample.processes)):
                return sample
        except Exception:
            self.last_probe_ok = False
        return None


class RelayAuthError(PermissionError):
    pass


class RelayHttpError(ConnectionError):
    def __init__(self, status):
        super().__init__(f"relay returned HTTP {status}")
        self.status = status


class SourceAccessError(ValueError):
    pass


class RelayClient:
    """Keep signed requests on the configured origin. Never follow redirects."""

    def __init__(self, origin, worker_id, key=None, *, clock=time.time, allow_insecure_tunnel=False, ssl_context=None):
        self.origin = urlsplit(origin)
        check.require(self.origin.scheme in ("http", "https") and self.origin.hostname
                      and self.origin.path in ("", "/") and not self.origin.username, "invalid relay")
        check_transport(self.origin.hostname, self.origin.scheme == "https", allow_insecure_tunnel)
        self.ssl_context = ssl_context
        self.worker_id, self.key, self.clock = worker_id, key, clock

    def headers(self, method, path, raw, byte_range="", nonce=None, stamp=None):
        nonce = nonce or secrets.token_hex(16)
        stamp = str(int(self.clock()) if stamp is None else stamp)
        payload = envelope(method, path, self.worker_id, stamp, nonce, raw, byte_range)
        return {"X-PQ-Worker-Id": self.worker_id, "X-PQ-Timestamp": stamp, "X-PQ-Nonce": nonce,
                "X-PQ-Signature": sign_payload(payload, self.key)}

    def request(self, method, path, raw=b"", *, byte_range="", limit=32 << 20):
        connection = http.client.HTTPSConnection if self.origin.scheme == "https" else http.client.HTTPConnection
        options = {"context": self.ssl_context} if self.ssl_context else {}
        conn = connection(self.origin.hostname, self.origin.port, timeout=30, **options)
        headers = {} if path == "/v1/enroll" else self.headers(method, path, raw, byte_range)
        if byte_range:
            headers["Range"] = byte_range
        try:
            try:
                conn.request(method, path, raw, headers)
            except (BrokenPipeError, ConnectionResetError) as exc:
                # The relay can send 413 before the client finishes the upload.
                try:
                    response = conn.getresponse()
                except (OSError, http.client.HTTPException):
                    raise exc
            else:
                response = conn.getresponse()
            if response.status in (401, 403):
                raise RelayAuthError("relay refused worker")
            if response.status not in ((206,) if byte_range else (200, 204)):
                raise RelayHttpError(response.status)
            if byte_range:
                check.require(response.getheader("Content-Range", "").startswith("bytes " + byte_range[6:] + "/"),
                              "unexpected range")
            data = response.read(limit + 1)
            check.require(len(data) <= limit, "response too large")
            return data
        finally:
            conn.close()

    def post(self, action, **data):
        raw = self.request("POST", "/v1/" + action, codec.encoded(data))
        return loads(raw) if raw else None

    def fetch(self, url, start, end):
        source = urlsplit(url)
        check.require((source.scheme, source.netloc) == (self.origin.scheme, self.origin.netloc)
                      and source.path.startswith("/v1/blob/") and not source.query, "foreign blob origin")
        check.sha256(source.path[9:], where="blob")
        return self.request("GET", source.path, byte_range=f"bytes={start}-{end}", limit=end - start + 1)


def read_source(ref, *, allowed_local_roots=(), client=None):
    local = ref.local_path and any(Path(ref.local_path).is_relative_to(root) for root in allowed_local_roots)
    size = getattr(ref, "byte_length", None)
    if local:
        with os.fdopen(open_regular(ref.local_path), "rb") as stream:
            data = stream.read(size + 1 if size else -1)
    else:
        if not ref.url or not client:
            raise SourceAccessError("source outside allowed roots")
        start, end = (0, size - 1) if size else (ref.byte_start, ref.byte_end)
        data = client.fetch(ref.url, start, end)
        size = end - start + 1
    digest = ref.sidecar_sha256 if hasattr(ref, "sidecar_sha256") else ref.expected_sha256
    check.require((size is None or len(data) == size) and bytes_sha256hex(data) == digest, "source mismatch")
    return data


class SidecarLruCache:
    """A private directory for one daemon. Keep recency in directory metadata across restarts."""

    def __init__(self, cache_dir, max_cache_gib):
        self.root = Path(cache_dir).absolute()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.limit = int(federated_number(max_cache_gib) * 2**30)
        self.verified = {}
        self._evict(0)

    def entries(self):
        files = []
        for p in self.root.iterdir():
            if re.fullmatch("[a-f0-9]{64}", p.name):
                with os.fdopen(open_regular(p), "rb") as stream:
                    stat = os.fstat(stream.fileno())
                    identity = file_stat_signature(stat)
                    if self.verified.get(p) != identity:
                        if not stat.st_size or file_digest_sha256hex(stream) != p.name:
                            p.unlink()
                            self.verified.pop(p, None)
                            continue
                        self.verified[p] = identity
                files.append(p)
        return sorted(files, key=lambda p: p.lstat().st_mtime_ns)

    def _evict(self, incoming):
        files = self.entries()
        used = sum(p.lstat().st_size for p in files)
        for p in files:
            if used + incoming <= self.limit:
                break
            used -= p.lstat().st_size
            p.unlink()
            self.verified.pop(p, None)

    def get(self, ref, **transport):
        path = self.root / ref.sidecar_sha256
        try:
            with os.fdopen(open_regular(path), "rb") as stream:
                data = stream.read(ref.byte_length + 1)
            if len(data) == ref.byte_length and bytes_sha256hex(data) == path.name:
                os.utime(path, follow_symlinks=False)
                self.verified[path] = file_stat_signature(path.stat())
                return data, True
            path.unlink()
        except FileNotFoundError:
            pass
        data = read_source(ref, **transport)
        if len(data) <= self.limit:
            self._evict(len(data))
            tmp = self.root / (".tmp-" + secrets.token_hex(16))
            try:
                with tmp.open("x+b") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                    stream.seek(0)
                    check.require(file_digest_sha256hex(stream) == path.name, "cache mismatch")
                os.replace(tmp, path)
                self.verified[path] = file_stat_signature(path.stat())
            finally:
                tmp.unlink(missing_ok=True)
        return data, False


class ParityMismatch(ValueError):
    code = os.EX_DATAERR


def dispatch(unit, encoder_fn=reference_encode):
    check.require(unit.operation in ALLOWED_OPERATIONS, "unknown operation")
    unit = resolve_leaf(unit)
    if unit.operation == "parity_verify":
        report = parity_report(unit)
        if not report["passed"]:
            raise ParityMismatch("parity failed")
        return codec.encoded(report)
    leaf = encoder_fn(unit)
    return cost_report(unit, leaf) if unit.operation == "routed_expert_cost_eval" else leaf


def _stop_pgid(pgid, proc):
    with suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=2)
    with suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)
    proc.wait()
    # The Linux daemon adopts helpers if the encoder exits first.
    with suppress(ChildProcessError):
        while os.waitpid(-pgid, 0)[0]:
            pass


def _owner(parent):
    if sys.platform == "linux":
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
            raise SystemExit(75)


def _encoder(path):
    check.require(":" in path, "expected module:encoder")
    return resolve_name(path)


class EncoderFailure(ValueError):
    def __init__(self, reason, code=1):
        super().__init__(reason)
        self.code = code


def _daemon_sources(unit):
    return (r for r in (*unit.tensor_slices, unit.sidecar, unit.hessian_ref, unit.candidate_leaf) if r)


def _daemon_digest(ref):
    return getattr(ref, "expected_sha256", None) or ref.sidecar_sha256


def run_worker_child(unit, guard, *, heartbeat=lambda: None, clock=time.monotonic, sleep_fn=time.sleep,
              poll_s=.25, popen=subprocess.Popen, walltime_s=600, stop_event=None, encoder_fn=reference_encode,
              sources=None, on_pid=lambda pid: None):
    """Only the operator selects the encoder. Stage authenticated inputs in the private child directory."""
    check.require(unit.operation in ALLOWED_OPERATIONS, "unknown operation")
    sample = guard.idle(unit.vram_estimate_gib)
    if not sample or stop_event and stop_event.is_set():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / "unit.json"
        spec.write_bytes(codec.encoded(asdict(unit)))
        for digest, data in (sources or {}).items():
            (spec.parent / digest).write_bytes(data)
            heartbeat()
        start = previous = clock()
        energy = 0.
        proc = popen([sys.executable, "-B", "-m", "prismaquant.pq_worker_daemon", "--run-child-spec", str(spec),
                      "--parent-pid", str(os.getpid()), "--encoder", encoder_fn.__module__ + ":" + encoder_fn.__name__],
                     start_new_session=True, stdin=subprocess.DEVNULL)
        try:
            on_pid(proc.pid)
            while proc.poll() is None:
                if stop_event and stop_event.is_set():
                    return None
                current = guard.idle(0, (proc.pid,))
                if not current:
                    return None
                now = clock()
                if now - start >= walltime_s:
                    raise EncoderFailure("walltime_exceeded", 124)
                energy += (now - previous) * sample.power_watts
                previous, sample = now, current
                heartbeat()
                sleep_fn(poll_s)
            if proc.returncode == 75 or stop_event and stop_event.is_set():
                return None
            if unit.operation == "parity_verify" and proc.returncode == ParityMismatch.code:
                # A child exit code alone cannot establish a comparison failure.
                dispatch(resolve_leaf(unit, lambda ref: sources[_daemon_digest(ref)]))
            if proc.returncode:
                raise EncoderFailure("encoder failed", proc.returncode)
            now = clock()
            if now - start >= walltime_s:
                raise EncoderFailure("walltime_exceeded", 124)
            return spec.with_suffix(".leaf").read_bytes(), energy + (now - previous) * sample.power_watts, now - start
        finally:
            _stop_pgid(proc.pid, proc)


def solve_pow_challenge(challenge, worker_public_key_hex, *, max_attempts=1 << 24):
    for nonce in range(max_attempts):
        solution = PowSolution(challenge.challenge_id, worker_public_key_hex, f"{nonce:032x}")
        if solution.solves(challenge):
            return solution
    raise RuntimeError("proof of work attempt limit reached")


class VolunteerSupervisorV2:
    """Execute one authorized expert. The controller supplies UTC and per-lease R2 capabilities."""

    def __init__(self, launcher, network, signing_key, *, progress_dir, meter_tokens=None, stop_event=None,
                 max_gpu_temp_c=_MAX_TEMP_C, max_power_watts=_MAX_POWER_WATTS):
        check.require(ed25519_public_key(signing_key) == launcher.worker_key, "wrong supervisor signing key")
        self.launcher, self.network, self.signing_key = launcher, network, signing_key
        self.progress, self.tokens = Path(progress_dir).absolute(), meter_tokens
        self.stop = stop_event or Event()
        self.max_gpu_temp_c, self.max_power_watts = max_gpu_temp_c, max_power_watts

    def _consent(self, binding, controller_utc_s):
        return VolunteerCampaignConsent(self.launcher.worker_id, binding.campaign_id, binding.campaign_leader_id,
            binding.public_source_hf_repo, binding.public_target_hf_repo, binding.upstream_open_license,
            controller_utc_s, self.max_gpu_temp_c, self.max_power_watts).signed(self.signing_key)

    def enroll(self, binding, *, mode="ANONYMOUS_POW", account_key_digest_sha256=None, controller_utc_s,
               max_pow_attempts=1 << 24):
        consent = self._consent(binding, controller_utc_s)
        public, solution = self.launcher.worker_key.hex(), None
        if mode == "ANONYMOUS_POW":
            solution = solve_pow_challenge(self.network.request_enrollment_challenge(), public,
                                           max_attempts=max_pow_attempts)
        request = EnrollmentRequest(public, TrustClass.PUBLIC_VOLUNTEER, mode, consent,
                                    account_key_digest_sha256, solution).signed(self.signing_key)
        return request, consent, self.network.post_enrollment("register", request)

    def submit_consent(self, binding, *, controller_utc_s):
        consent = self._consent(binding, controller_utc_s)
        return consent, self.network.post_enrollment("consent", consent)

    def execute(self, manifest, inputs, consent, *, controller_utc_s, numeric_contract, offer=None, grant=None):
        """Use a fresh controller clock sample. Resume only with the same active signed grant."""
        from concurrent.futures import CancelledError

        from . import dag_federated_protocol as wire
        from .artifact_store import publish_atomic
        from .urtq_names import format_urtq_name, parse_urtq_format_name

        launcher, network = self.launcher, self.network
        worker, clock = launcher.worker_id, launcher.clock
        anchor = clock()
        check.integer(controller_utc_s, where="controller UTC", minimum=1)

        def now():
            return controller_utc_s + int(clock() - anchor)

        def retry(deadline, operation, *args, attempts=None, **kwargs):
            delay = .25
            while attempts != 0 and now() < deadline:
                try:
                    return operation(*args, **kwargs)
                except ConnectionError:
                    remaining = deadline - now()
                    if attempts == 1 or remaining <= 0:
                        raise
                    if attempts is not None:
                        attempts -= 1
                    launcher.sleep(min(delay, remaining))
                    delay = min(2., delay * 2)
            raise ConnectionError("transfer deadline or attempt limit reached")

        launcher.preflight(manifest, inputs, consent, numeric_contract)
        tokens = {}
        if grant is None:
            check.require(type(offer) is wire.BoincWorkOfferRef, "missing start challenge")
            request = wire.SupervisorStartRequest(offer.offer_id, manifest.sha256, worker, consent.sha256,
                                                  launcher.capability.sha256, now(), secrets.token_hex(16))
            request = request.signed(self.signing_key)
            request.require_valid_start(offer, manifest, consent, launcher.capability,
                                        launcher.worker_key, launcher.controller_key)
            while True:
                check.require(offer.offer_issued_utc_s <= now() < offer.offer_expires_utc_s, "inactive offer")
                reply = retry(offer.offer_expires_utc_s, network.post, "start", request)
                if "lease" in reply:
                    grant = reply
                    break
                if self.stop.is_set():
                    return None
                launcher.sleep(1)
        from_relay = isinstance(grant, dict)
        if from_relay:
            reply = dict(grant)
            tokens = check.mapping(reply.pop("upload_tokens", {}), where="upload capabilities")
            grant = wire.ControllerSignedLeaseGrant.parse(reply.get("lease", reply))
            check.require(grant.authentic(launcher.controller_key), "controller signature")
            controller_utc_s, anchor = max(now(), grant.issued_utc_s), clock()
        check.require(type(grant) is wire.ControllerSignedLeaseGrant, "expected signed grant")
        journal = self.progress / grant.sha256
        rates = manifest.computation.candidate_rate_menu
        completed = {}

        def staging():
            if self.stop.is_set():
                raise CancelledError
            check.require(now() < grant.expires_utc_s, "lease expired")

        def submit(claim, path):
            retry(grant.expires_utc_s, network.post, "claim", claim)
            path.rename(path.with_suffix(".done"))

        def record(claim):
            completed[parse_urtq_format_name(claim.upload.rate_label)] = claim
            network.accounting.progress(len(completed) / len(rates))

        def fetch(entry):
            headers = {}
            if entry.gram_packing != wire.GramPacking.NONE:
                headers["Authorization"] = "Bearer " + tokens[entry.role]
            return retry(grant.expires_utc_s, network.fetch, entry, manifest.binding,
                         headers=headers, active=staging, attempts=3)

        def publish(upload, data):
            label = upload.rate_label
            upload.require_budget(grant.expected_rate_bytes_map)
            claim = wire.WorkerClaimEnvelope(worker, grant.sha256, manifest.software, upload).signed(self.signing_key)
            # Keep the attempt count across restarts. Only a verified receipt permits a claim.
            paths = [journal / f"{label}.put{i}" for i in range(4)]
            attempt = next((i for i in (3, 2, 1) if paths[i].exists()), 0)
            publish_atomic(journal, claim.canonical_bytes(), name=paths[attempt].name)

            def put():
                nonlocal attempt
                paths[attempt].rename(paths[attempt + 1])
                attempt += 1
                network.upload(tokens[label], grant, upload, data)

            retry(grant.expires_utc_s, put, attempts=3 - attempt)
            path = paths[attempt]
            submit(claim, path.rename(path.with_suffix(".pending")))
            record(claim)

        identity = worker, grant.sha256, grant.attempt_id
        authorized = False
        try:
            launcher.authorize(manifest, consent, grant, offer, now())
            authorized = True
            for rate in rates:
                label = format_urtq_name(rate)
                path = journal / (label + ".pending")
                if not path.exists():
                    path = path.with_suffix(".done")
                if path.exists():
                    with os.fdopen(open_regular(path), "rb") as stream:
                        claim = wire.WorkerClaimEnvelope.parse(loads(stream.read(65536)))
                    claim.require_for(grant, manifest, launcher.worker_key)
                    check.require(claim.upload.rate_label == label, "wrong saved rate")
                    if path.suffix == ".pending":
                        submit(claim, path)
                    record(claim)
            remaining = tuple(rate for rate in rates if rate not in completed)
            if not remaining:
                return tuple(completed.values())
            needed = {format_urtq_name(rate) for rate in remaining}
            needed.update(e.role for e in inputs.entries if e.gram_packing != wire.GramPacking.NONE)
            if not needed <= tokens.keys():
                try:
                    tokens = {**self.tokens(grant), **tokens} if self.tokens else tokens
                except FileNotFoundError as exc:
                    raise ConnectionError("missing meter capabilities") from exc
                if not needed <= tokens.keys():
                    raise ConnectionError("incomplete meter capabilities")
            result = launcher.run(manifest, inputs, consent, grant, numeric_contract=numeric_contract,
                                  offer=offer, controller_utc_s=now,
                                  rates=remaining, fetch=fetch, publish=publish, stop=self.stop)
            if result is None:
                return tuple(completed[rate] for rate in rates)
            report = wire.LeaseYieldReport(*identity, result.reason, result.requested, result.exited,
                                           result.released, tuple(completed))
            action = "yield"
        except CancelledError:
            stamp = clock()
            report = wire.LeaseYieldReport(*identity, "HOST_YIELD", stamp, stamp, stamp, tuple(completed))
            action = "yield"
        except ConnectionError:
            raise
        except (ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError, OSError) as exc:
            if (authorized or from_relay) and now() >= grant.expires_utc_s:
                return None
            if not authorized:
                raise
            code = exc.returncode if isinstance(exc, subprocess.CalledProcessError) else 1
            report = wire.LeaseFailureReportV2(*identity, type(exc).__name__, code, clock())
            action = "fail"
        report = report.signed(self.signing_key)
        retry(grant.expires_utc_s, network.post, action, report)
        return report


class Regrade(Exception):
    pass


class WorkerDaemon:
    def __init__(self, client, profile, guard, cache, *, allowed_local_roots=(), clock=time.monotonic,
                 sleep_fn=time.sleep, child=run_worker_child, encoder_fn=reference_encode, stop_event=None, beat_interval_s=15,
                 signing_key: bytes | None = None):
        if signing_key is not None:
            check.require(type(signing_key) is bytes and len(signing_key) == 32, "invalid Ed25519 seed")
        self.signing_key = signing_key
        self.client, self.guard, self.cache = client, guard, cache
        self.profile = replace(profile, encoder_backend="reference_cpu" if encoder_fn is reference_encode
                               else "gpu_production")
        guard.envelope = max(guard.envelope, profile.power_envelope_w)
        self.pending = None
        self.transport = dict(client=client, allowed_local_roots=allowed_local_roots)
        self.clock, self.sleep, self.child = clock, sleep_fn, child
        self.stop, self.encoder = stop_event or Event(), encoder_fn
        self._busy_beat = self.beat_interval = federated_number(beat_interval_s, positive=True)
        self._last_beat = float("-inf")
        self._busy = False

    def _run(self, unit, **options):
        return self.child(unit, self.guard, sleep_fn=self.sleep, clock=self.clock, stop_event=self.stop,
                          encoder_fn=self.encoder, **options)

    def _sign(self, record):
        if self.signing_key is None:
            return record.signed(self.client.key)
        return replace(record, signature_alg="ed25519").signed(self.signing_key)

    def qualify(self, challenge):
        if self.client.clock() >= challenge.expires_at:
            challenge = CanaryChallenge.parse(self.client.post("canary/refresh")["challenge"])
            self.pending = challenge
        cases = {}
        for unit in challenge.cases:
            result = self._run(unit)
            if result is None:
                return False
            cases[unit.unit_id] = canary_case(unit, result[0])
        verdict = self._sign(CanaryResult(challenge.challenge_id, self.profile.worker_id, cases))
        grade = self.client.post("canary", **asdict(verdict))
        if "challenge" in grade:
            self.pending = CanaryChallenge.parse(grade["challenge"])
            return False
        if grade["tier"] == CapabilityTier.QUARANTINED:
            raise RelayAuthError("canary refused")
        return True

    def _heartbeat(self, sample=None, *, user_active=False, **fields):
        if not user_active:
            self.profile = detect_runtime_identity(self.guard.probe, self.profile, sample)
            fields["profile"] = asdict(self.profile)
        state = self.client.post("heartbeat", user_active=user_active, **fields)
        if "lease_s" in state:
            self._busy_beat = min(self.beat_interval, max(.1, state["lease_s"] / 3))
        self._last_beat, self._busy = self.clock(), user_active
        if "challenge" in state:
            self.pending = CanaryChallenge.parse(state["challenge"])
            raise Regrade

    def step(self):
        sample = self.guard.idle(0)
        if self.stop.is_set():
            return
        if not sample:
            if self.guard.last_probe_ok and not self.pending and (
                    not self._busy or self.clock() - self._last_beat >= self._busy_beat):
                with suppress(Regrade):
                    self._heartbeat(free_vram_gib=0.0, user_active=True)
            return
        if self.pending:
            if self.qualify(self.pending):
                self.pending = None
            return
        self.profile = replace(self.profile, cached_sidecar_digests=tuple(p.name for p in self.cache.entries())[:512])
        try:
            self._heartbeat(sample, free_vram_gib=sample.free_vram_gib - self.guard.reserve, user_active=False)
            data = self.client.post("lease", max_units=self.profile.max_batch_units)
            if data:
                return self.execute(LeaseGrant.parse(data))
        except Regrade:
            return

    def execute(self, grant):
        check.require(grant.worker_id == self.profile.worker_id, "foreign grant")
        beat = min(self.beat_interval, max(.1, (grant.expires_at - self.client.clock()) / 3))
        def heartbeat():
            if self.clock() - self._last_beat >= beat:
                self._heartbeat(lease_ids=[grant.lease_id])

        for unit in grant.units:
            pids = []
            start, hit, sources = self.clock(), False, {}
            try:
                heartbeat()
                for ref in _daemon_sources(unit):
                    if ref == unit.sidecar:
                        data, hit = self.cache.get(ref, **self.transport)
                    else:
                        data = read_source(ref, **self.transport)
                    sources[_daemon_digest(ref)] = data
                    heartbeat()
                inputs = resolve_leaf(unit, lambda ref: sources[_daemon_digest(ref)])
                fetch = self.clock() - start
                result = self._run(unit, heartbeat=heartbeat, sources=sources, walltime_s=grant.unit_walltime_s,
                                   on_pid=pids.append)
                if result is None or self.stop.is_set():
                    released = False
                    with suppress(Exception):
                        released = not any(pid in pids for pid, _ in self.guard.probe.sample().processes)
                    notice = LeaseYield(grant.lease_id, grant.worker_id, "wake or exit 75", released)
                    return self.client.post("yield", **asdict(notice))
                raw, energy, elapsed = result
                heartbeat()
                header, distortion = evaluate(inputs, output_leaf(inputs, raw))
                encoded = base64.b64encode(raw).decode()
                receipt = CompletionReceipt(grant.lease_id, grant.worker_id, unit.unit_id, bytes_sha256hex(raw),
                                            len(raw), distortion, header["bpp"], header, fetch, elapsed,
                                            0, energy, energy / elapsed if elapsed else 0,
                                            "cache" if hit else self.profile.locality, hit, self.client.clock())
                heartbeat()
                verdict = self.client.post("complete", receipt=asdict(self._sign(receipt)), output_b64=encoded)
                if verdict["quarantine_worker"]:
                    raise RelayAuthError("verification refused")
            except (Regrade, RelayAuthError):
                raise
            except (ValueError, TypeError, KeyError, ArithmeticError, RuntimeError, subprocess.SubprocessError,
                    FileNotFoundError, PermissionError, RelayHttpError) as exc:
                if isinstance(exc, RelayHttpError) and not 400 <= exc.status < 500:
                    raise
                local = isinstance(exc, (FileNotFoundError, PermissionError, subprocess.SubprocessError))
                reason = type(exc).__name__ if local else re.sub(r"[\s\x00-\x1f]+", " ", str(exc))[:256].strip()
                code = exc.returncode if isinstance(exc, subprocess.CalledProcessError) else getattr(exc, "code", 1)
                failure = LeaseFailure(grant.lease_id, grant.worker_id, unit.unit_id, reason or "encoder failed",
                                       code if type(code) is int and -255 <= code <= 255 else 1,
                                       not isinstance(exc, ParityMismatch))
                return self.client.post("fail", **asdict(failure))
            if not verdict["accepted"] and verdict["reason"] != "superseded":
                return verdict
        return verdict


def _receipt_key(config, session):
    algorithm = config.get("receipt_algorithm", HMAC)
    sources = config.keys() & {"ed25519_seed_hex", "ed25519_seed_file"}
    check.require(algorithm in (HMAC, "ed25519") and len(sources) <= 1 and (not sources or algorithm == "ed25519"),
                  "invalid receipt signing settings")
    if algorithm == HMAC:
        check.require("ed25519_public_key" not in session, "receipt algorithm changed")
        return None, {}
    saved = {}
    if "ed25519_seed_file" in sources:
        raw = Path(check.string(config["ed25519_seed_file"], where="seed file")).read_bytes()
        seed = raw if len(raw) == 32 else bytes.fromhex(raw.decode("ascii").strip())
    elif "ed25519_seed_hex" in sources:
        seed = bytes.fromhex(check.string(config["ed25519_seed_hex"], where="seed"))
    else:
        check.require(not session or "ed25519_seed_hex" in session, "missing session signing key")
        seed = bytes.fromhex(session["ed25519_seed_hex"]) if session else secrets.token_bytes(32)
        saved["ed25519_seed_hex"] = seed.hex()
    saved["ed25519_public_key"] = ed25519_public_key(seed).hex()
    check.require(not session or session.get("ed25519_public_key") == saved["ed25519_public_key"],
                  "receipt key changed")
    return seed, saved


def _daemon_serve(config, stop):
    profile = WorkerProfile.parse(config["profile"])
    client = RelayClient(config["relay"], profile.worker_id, allow_insecure_tunnel=config.get("allow_insecure_tunnel", False))
    probe = {"nvml": NvmlProbe, "nvidia-smi": NvidiaSmiProbe,
             "rocm-smi": lambda: RocmSmiProbe(graphics_probe=_graphics)}[config["probe"]]()
    guard = IdleGuard(probe, **config.get("idle", {}))
    cache = SidecarLruCache(config.get("cache_dir", "/cache"), config["max_cache_gib"])
    encoder = _encoder(config["encoder"]) if "encoder" in config else reference_encode
    session = cache.root / ".session"
    data = {}
    if session.exists():
        with os.fdopen(open_regular(session), "rb") as stream:
            data = loads(stream.read())
        client.key = bytes.fromhex(data["session_key"])
    signing_key, saved = _receipt_key(config, data)
    worker = WorkerDaemon(client, profile, guard, cache, allowed_local_roots=config.get("allowed_local_roots", ()),
                          encoder_fn=encoder, stop_event=stop, sleep_fn=stop.wait, signing_key=signing_key)
    if "challenge" in data:
        worker.pending = CanaryChallenge.parse(data["challenge"])
    delay = 1
    while not stop.is_set():
        try:
            if not client.key:
                sample = guard.idle(.01)
                if not sample:
                    stop.wait(5)
                    continue
                worker.profile = detect_runtime_identity(probe, worker.profile, sample)
                enrollment = dict(profile=asdict(worker.profile), invite_token=config["invite_token"])
                if signing_key is not None:
                    enrollment["ed25519_public_key"] = saved["ed25519_public_key"]
                enrolled = client.post("enroll", **enrollment)
                client.key = bytes.fromhex(enrolled["session_key"])
                worker.pending = CanaryChallenge.parse(enrolled["challenge"])
            else:
                worker.step()
            updated = dict(saved, session_key=client.key.hex())
            if worker.pending:
                updated["challenge"] = asdict(worker.pending)
            if updated != data:
                with tempfile.NamedTemporaryFile(dir=cache.root, delete=False) as tmp:
                    os.fchmod(tmp.fileno(), 0o600)
                    tmp.write(codec.encoded(updated))
                    tmp.flush()
                    os.fsync(tmp.fileno())
                os.replace(tmp.name, session)
                data = updated
            delay = 1
            stop.wait(min(5, worker._busy_beat) if worker._busy else 5)
        except RelayAuthError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        except (OSError, http.client.HTTPException, EncoderFailure, SourceAccessError, subprocess.SubprocessError):
            stop.wait(delay)
            delay = min(delay * 2, 60)


def _resolve_gpu_device_num(slot_dir):
    from .pq_worker_sandbox import parse_gpu_device_num
    from .staged_manifest import read_document

    try:
        raw, _ = read_document(Path(slot_dir).absolute() / "init_data.xml", 256 << 10)
    except FileNotFoundError:
        pass
    else:
        check.require(b"<!DOCTYPE" not in raw and b"\0" not in raw, "invalid BOINC XML")
        try:
            devices = list(ET.fromstring(raw).iter("gpu_device_num"))
        except ET.ParseError as exc:
            raise ValueError("invalid BOINC XML") from exc
        if devices:
            check.require(len(devices) == 1 and not len(devices[0]), "ambiguous GPU assignment")
            return parse_gpu_device_num(devices[0].text)
    return parse_gpu_device_num(os.environ.get("GPU_DEVICE_NUM", "0"))


def _write_boinc_slot_file(slot, name, raw):
    import stat
    from .staged_manifest import open_directory

    check.require(name in ("result.json", "boinc_finish_called", "boinc_temporary_exit"), "invalid BOINC slot file")
    check.require(len(raw) <= 128, "oversized BOINC status")
    directory = open_directory(slot)
    temporary = ".boinc-" + secrets.token_hex(16)
    try:
        with suppress(FileNotFoundError):
            check.require(stat.S_ISREG(os.lstat(name, dir_fd=directory).st_mode), "invalid BOINC result file")
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        with os.fdopen(fd, "wb") as output:
            try:
                output.write(raw)
                output.flush()
                os.fsync(fd)
                check.require(os.path.samestat(os.fstat(fd), os.lstat(temporary, dir_fd=directory)),
                              "BOINC result changed")
                os.replace(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
            finally:
                with suppress(FileNotFoundError):
                    if os.path.samestat(os.fstat(fd), os.lstat(temporary, dir_fd=directory)):
                        os.unlink(temporary, dir_fd=directory)
        os.fsync(directory)
    finally:
        os.close(directory)


def _boinc_advisory(slot, fraction=None):
    doc = ({"status": "advisory_completed"} if fraction is None else
           {"status": "advisory_running", "fraction_done": fraction})
    _write_boinc_slot_file(slot, "result.json", codec.encoded(doc) + b"\n")


def run_boinc_offer(bundle, api, stop, *, state=Path("/var/lib/prismaquant/volunteer")):
    """The slot supplies the offer and GPU assignment. The installed client owns private state."""
    from . import dag_federated_protocol as wire
    from .dag_boinc_adapter import validate_boinc_workunit_is_data_only
    from .pq_worker_sandbox import BoincAccountingHook, HF_ORIGINS, OriginRedirectPolicy, SandboxLauncher
    from .staged_manifest import read_document

    def document(name):
        return loads(read_document(state / name, 1 << 20)[0])

    offer, manifest = validate_boinc_workunit_is_data_only({"offer_bundle.json": bundle})
    config = document("client.json")
    controller = bytes.fromhex(config["controller_public_key"])
    check.require(offer.authentic(controller) and manifest.authentic(controller), "unsigned BOINC work")
    seed = read_document(state / "worker.seed", 32)[0]
    slot = bundle.absolute().parent
    device = _resolve_gpu_device_num(slot)
    cap = wire.HardwareCapabilityRecord.parse(config["devices"][str(device)])
    check.require(cap.gpu_isa.startswith("gfx") == (config["probe"] == "rocm-smi"), "wrong GPU probe")
    probe = {"nvml": NvmlProbe, "nvidia-smi": NvidiaSmiProbe, "rocm-smi": RocmSmiProbe}[config["probe"]](device)
    launcher = SandboxLauncher(controller, ed25519_public_key(seed), cap, probe, gpu_device_num=device,
                               client_version=config["client_version"])
    accounting = BoincAccountingHook(api, transfer_limit_bytes=config["transfer_limit_bytes"],
                                     advisory=partial(_boinc_advisory, slot))
    network = OriginRedirectPolicy(config["controller_origin"], config["meter_origin"],
                                   hf_origins=config.get("hf_origins", HF_ORIGINS), accounting=accounting)
    worker = VolunteerSupervisorV2(launcher, network, seed, progress_dir=state / "progress", stop_event=stop,
                                   meter_tokens=lambda lease: document(f"tokens/{lease.sha256}.json"))
    inputs = wire.ComputeInputManifestV2.parse(document(f"inputs/{manifest.input_manifest_sha256}.json"))
    consent = wire.VolunteerCampaignConsent.parse(document(f"consent/{manifest.binding.sha256}.json"))
    numeric = read_document(state / "contracts" / manifest.computation.numeric_contract_sha256, 16 << 20)[0]
    sample = document("controller_clock.json")
    check.require(sample["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                  "controller clock needs a new sample")
    accounting.progress(0.)
    # Legacy samples exclude suspend time. Never subtract timestamps from different clocks.
    elapsed = federated_number(launcher.clock() - sample["boottime_s"] if "boottime_s" in sample
                               else time.monotonic() - sample["monotonic_s"])
    try:
        result = worker.execute(manifest, inputs, consent, controller_utc_s=sample["utc_s"] + int(elapsed),
                                numeric_contract=numeric, offer=offer)
    except ConnectionError:
        return 75
    if isinstance(result, tuple):
        _boinc_advisory(slot)
        return 0
    return 75 if result is None else result.exit_code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-child-spec", type=Path)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--encoder")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--boinc-offer", type=Path)
    args = parser.parse_args()
    if args.boinc_offer:
        check.require(sys.flags.isolated and sys.argv[1:] == ["--boinc-offer", str(args.boinc_offer)],
                      "expected the fixed signed BOINC launcher")
        try:
            import boinc_api
        except ImportError:
            boinc_api = None
        else:
            check.require(boinc_api.boinc_init() in (0, None), "BOINC initialization failed")

        stop = Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
        slot = args.boinc_offer.absolute().parent
        code = run_boinc_offer(args.boinc_offer, boinc_api, stop)
        if code == 75:
            delay, reason = 60, "temporary network or GPU preemption"
            if boinc_api is not None:
                boinc_api.boinc_temporary_exit(delay, reason)
            else:
                _write_boinc_slot_file(slot, "boinc_temporary_exit", f"{delay}\n{reason}\n".encode())
            return 0
        if boinc_api is not None:
            boinc_api.boinc_finish(code)
        else:
            _write_boinc_slot_file(slot, "boinc_finish_called", f"{code}\n".encode())
        return code
    if args.run_child_spec:
        _owner(args.parent_pid)
        path = args.run_child_spec
        unit = WorkUnitSpec.parse(loads(path.read_bytes()))
        inputs = resolve_leaf(unit, lambda ref: (path.parent / _daemon_digest(ref)).read_bytes())
        try:
            raw = dispatch(inputs, _encoder(args.encoder))
        except ParityMismatch:
            return ParityMismatch.code
        path.with_suffix(".leaf").write_bytes(raw)
        return
    if not args.config:
        parser.error("supply --config")
    if os.getenv("PQ_REQUIRE_HOST_PID") and os.readlink("/proc/self/ns/pid") != "pid:[4026531836]":
        parser.error("start this container with --pid=host")
    if sys.platform == "linux":
        check.require(ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0, "cannot adopt child helpers")
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    return _daemon_serve(loads(args.config.read_bytes()), stop)


if __name__ == "__main__":
    raise SystemExit(main())
