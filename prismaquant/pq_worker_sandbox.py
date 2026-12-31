"""Volunteer HTTPS policy, BOINC accounting and the isolated v2 child."""

from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, replace
from ipaddress import IPv4Address, ip_address, ip_network
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
from threading import Lock
import time
from urllib.parse import urljoin, urlsplit
from urllib.request import getproxies, proxy_bypass
import xml.etree.ElementTree as ET

from . import dag_federated_protocol as wire
from .dag_federated_enrollment import EnrollmentConflict
from .dag_federated_protocol import check
from .dag_federated_protocol_v2 import MAX_RELAY_METADATA_BYTES, RELAY_LEASE_TYPE, RELAY_TOKENS_TYPE, retry_after
from .digests import bytes_sha256hex
from .staged_manifest import open_regular, replace_private_file
from .urtq_names import format_urtq_name


HF_ORIGINS = frozenset("https://" + name for name in (
    "huggingface.co", "cdn-lfs.hf.co", "cdn-lfs-us-1.hf.co", "cas-bridge.xethub.hf.co",
))


def _origin(url, *, pin=False):
    check.require(type(url) is str and url.isascii() and not re.search(r"[\x00-\x20\x7f\\#]", url), "invalid URL")
    parsed = urlsplit(url)
    host = parsed.hostname
    check.require(parsed.scheme == "https" and host and parsed.username is None
                  and "%" not in parsed.netloc and not parsed.netloc.endswith(":")
                  and parsed.port != 0 and (not pin or parsed.path in ("", "/") and not parsed.query),
                  "expected HTTPS origin")
    return "https://" + parsed.netloc.lower()


def strip_pq_headers_for_origin(url, headers, *, pq_origins):
    origin = _origin(url)
    if origin in pq_origins and "https://" + urlsplit(origin).hostname.rstrip(".") not in HF_ORIGINS:
        return dict(headers)
    return {k: v for k, v in headers.items() if not k.lower().startswith("x-pq-")
            and k.lower() not in ("authorization", "proxy-authorization", "cookie")}


_FLEET_NETWORKS = tuple(map(ip_network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")))


def _public(address, *, private=False):
    ip = ip_address(address)
    if ip.version == 6:
        if ip in ip_network("64:ff9b::/96"):
            ip = IPv4Address(int(ip) & 0xffffffff)
        else:
            ip = ip.ipv4_mapped or ip
    if private and (ip.is_loopback or any(ip in net for net in _FLEET_NETWORKS)):
        return
    check.require(ip.is_global and not ip.is_multicast, "non-public address")


@contextmanager
def _connection_errors():
    from urllib3.exceptions import HTTPError

    try:
        yield
    except (HTTPError, socket.gaierror, TimeoutError) as exc:
        raise ConnectionError("HTTPS transfer failed") from exc


@_connection_errors()
def _https(method, url, headers, body, *, private=False):
    """Pin the checked address on direct connections. The configured proxy owns CONNECT resolution."""
    import urllib3

    target = urlsplit(url)
    host, port = target.hostname, target.port or 443
    addresses = tuple(dict.fromkeys(row[4][0] for row in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)))
    if not addresses:
        raise ConnectionError("no addresses")
    for address in addresses:
        _public(address, private=private)
    ca = next((os.environ[name] for name in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE")
               if os.environ.get(name)), None)
    tls = dict(cert_reqs="CERT_REQUIRED", ca_certs=ca)
    headers = {k: v for k, v in headers.items() if k.lower() != "host"}
    headers["Host"] = target.netloc
    proxy = getproxies().get("https") if not proxy_bypass(host) else None
    if not proxy:
        url = target._replace(scheme="", netloc="").geturl() or "/"
    for address in addresses:
        pool = (urllib3.ProxyManager(proxy, **tls) if proxy else
                urllib3.HTTPSConnectionPool(address, port, assert_hostname=host, server_hostname=host, **tls))
        try:
            return pool.urlopen(method, url, headers=headers, body=body, timeout=30, retries=False,
                                redirect=False, preload_content=False, decode_content=False)
        except (urllib3.exceptions.ConnectTimeoutError, ConnectionRefusedError, socket.gaierror):
            if proxy or address == addresses[-1]:
                raise
        finally:
            # The streaming response owns the checked-out connection until close().
            if proxy:
                pool.clear()
            else:
                pool.close()


class BoincAccountingHook:
    """Use an initialized boinc_api binding. Stock BOINC ignores the byte fields in app status."""

    def __init__(self, api=None, *, transfer_limit_bytes=None, advisory=None):
        if transfer_limit_bytes is not None:
            check.integer(transfer_limit_bytes, where="transfer limit", minimum=0)
        self.api, self.limit, self.advisory = api, transfer_limit_bytes, advisory
        self.sent = self.received = self._reserved = self._lost = 0
        self._lock = Lock()
        self._fraction = 0.

    @contextmanager
    def transfer(self, size, *, upload=False):
        check.integer(size, where="transfer bytes", minimum=1)
        with self._lock:
            total = self.sent + self.received + self._reserved + size
            if self.limit is not None and total > self.limit:
                if total - self._lost <= self.limit:
                    raise ConnectionError("BOINC transfer limit after interrupted transfer")
                raise ValueError("BOINC transfer limit")
            if self.api and not self._reserved:
                self.api.boinc_waiting_for_network(True)
            self._reserved += size
        transferred = 0

        def count(n):
            nonlocal transferred
            transferred += n

        try:
            yield count
        except ConnectionError:
            with self._lock:
                self._lost += transferred
            raise
        finally:
            with self._lock:
                self._reserved -= size
                if self.api and not self._reserved:
                    self.api.boinc_waiting_for_network(False)
                if upload:
                    self.sent += transferred
                else:
                    self.received += transferred
                if self.api and transferred:
                    self.api.boinc_report_app_status_aux(time.process_time(), 0., self._fraction, 0,
                                                         self.sent, self.received, 0.)
                    self.api.boinc_send_trickle_up("pq_transfer", f"<bytes_sent>{self.sent}</bytes_sent>"
                                                   f"<bytes_received>{self.received}</bytes_received>")

    def progress(self, fraction):
        check.require(0 <= fraction <= 1, "invalid fraction")
        self._fraction = fraction
        if self.api:
            self.api.boinc_fraction_done(fraction)
        elif self.advisory:
            self.advisory(fraction)


class UpgradeRequired(Exception):
    pass


class StaleAttempt(Exception):
    pass


_NOT_MODIFIED = object()
MIN_VERSION_MISMATCH = "manifest min_client_version exceeds worker client version"


class RetryableRelayError(ConnectionError):
    def __init__(self, status, value):
        super().__init__(f"HTTP {status}")
        self.status = status
        delay = retry_after(value, time.time())
        self.retry_after_s = None if delay is None else min(300, max(1, delay))


class OriginRedirectPolicy:
    """Only GET may redirect. Keep controller and upload bodies on their own origins."""

    def __init__(self, controller_origin, meter_origin, *, hf_origins=HF_ORIGINS, transport=_https,
                 accounting=None, input_origin=None, contract_origin=None, allow_private_fleet_origins=False):
        check.require(type(allow_private_fleet_origins) is bool, "expected boolean allow_private_fleet_origins")
        self._software_cache = None
        self.controller = _origin(controller_origin, pin=True)
        self.meter = _origin(meter_origin, pin=True)
        self.contract_origin = self.controller if contract_origin is None else _origin(contract_origin, pin=True)
        self.input_origin = _origin(input_origin, pin=True) if input_origin is not None else None
        self.pq_origins = frozenset((self.controller, self.meter, self.contract_origin))
        mirrors = {self.input_origin} if self.input_origin else set()
        self.hf = frozenset(mirrors or (_origin(url, pin=True) for url in hf_origins))
        self.transport, self.accounting = transport, accounting or BoincAccountingHook()
        check.require(not self.pq_origins & (self.hf - mirrors)
                      and self.input_origin not in (self.controller, self.meter)
                      and (not mirrors or self.controller != self.meter), "overlapping PQ and HF origins")
        fleet = self.pq_origins | mirrors
        self.private_origins = fleet if allow_private_fleet_origins else frozenset()
        for origin in fleet | self.hf:
            host = urlsplit(origin).hostname.rstrip(".")
            private = origin in self.private_origins
            check.require(origin not in fleet or "https://" + host not in HF_ORIGINS, "overlapping PQ and HF origins")
            check.require(private or not (host == "localhost" or host.endswith(".localhost")), "loopback origin")
            if ":" in host or re.fullmatch(r"[0-9.]+", host):
                _public(host, private=private)

    def validate(self, url):
        origin = _origin(url)
        check.require(origin in self.pq_origins | self.hf, "unlisted origin")
        return origin

    @_connection_errors()
    def _request(self, method, url, *, limit, headers=None, body=None, entry=None, count=None, active=None,
                 response_headers=None):
        headers = {**(headers or {}), "Accept-Encoding": "identity"}
        first = self.validate(url)
        for _ in range(6):
            origin = self.validate(url)
            check.require(origin == first or (not self.input_origin and entry is not None
                                              and method == "GET" and origin in self.hf), "foreign redirect")
            headers = strip_pq_headers_for_origin(url, headers, pq_origins=self.pq_origins)
            if active:
                active()
            options = {"private": True} if self.transport is _https and origin in self.private_origins else {}
            with closing(self.transport(method, url, headers, body, **options)) as response:
                status = response.status
                meta = {k.lower(): v for k, v in response.headers.items()}
                if url == self.controller + "/v2/software" and method == "GET":
                    if status == 404:
                        return None
                    if status == 304:
                        check.require("If-None-Match" in headers, "unexpected software policy 304")
                        return _NOT_MODIFIED
                    if response_headers is not None:
                        response_headers.update(meta)
                if status == 409 and url == self.controller + "/v2/enroll/register":
                    raise EnrollmentConflict("duplicate enrollment")
                if status == 403 and origin == self.controller:
                    raise wire.WorkerRefused(f"HTTP 403 on {urlsplit(url).path}")
                if status == 404 and url in (self.controller + "/v2/lease", self.controller + "/v2/lease/tokens"):
                    return None
                if status in (408, 429) or 500 <= status < 600:
                    raise RetryableRelayError(status, meta.get("retry-after"))
                if status in (301, 302, 303, 307, 308):
                    check.require(method == "GET" and meta.get("location"), "refused redirect")
                    url = urljoin(url, meta["location"])
                    continue
                if "Range" in headers:
                    expected = f"bytes {entry.byte_start}-{entry.byte_end}/"
                    value = meta.get("content-range", "")
                    total = value.removeprefix(expected)
                    check.require(status == 206 and value.startswith(expected) and re.fullmatch("[1-9][0-9]*", total)
                                  and int(total) > entry.byte_end, "expected exact HTTP 206 Content-Range")
                else:
                    check.require(status in ((200,) if entry else (200, 201, 202, 204)), f"HTTP {status}")
                check.require(meta.get("content-encoding", "identity") == "identity", "encoded response")
                if entry and "content-length" in meta:
                    check.require(meta["content-length"] == str(limit), "unexpected Content-Length")
                raw = bytearray()
                while len(raw) < limit:
                    chunk = response.read(min(1 << 20, limit - len(raw)))
                    if not chunk:
                        break
                    if count:
                        count(len(chunk))
                    if active:
                        active()
                    raw.extend(chunk)
                if len(raw) == limit:
                    if count and "content-length" not in meta:
                        with self.accounting.transfer(1) as extra:
                            spill = response.read(1)
                            extra(len(spill))
                    else:
                        spill = response.read(1)
                    check.require(not spill, "oversized response")
                return raw
        raise ValueError("too many redirects")

    def fetch(self, entry, binding, *, headers=None, active=None):
        weights = entry.gram_packing == wire.GramPacking.NONE
        url = entry.source_uri_or_relpath
        if not urlsplit(url).scheme:
            check.require(re.fullmatch(r"[A-Za-z0-9_./-]+", url) and not url.startswith("/")
                          and ".." not in url.split("/"), "invalid input path")
            source = self.input_origin or "https://huggingface.co"
            base = (f"{source}/{binding.public_source_hf_repo}/resolve/{binding.source_commit_sha}"
                    if weights else self.meter)
            url = f"{base}/{url}" if weights else f"{base}/v2/object"
        origin = self.validate(url)
        check.require(origin in self.hf if weights else origin == self.meter, "wrong input origin")
        headers = dict(headers or {})
        if weights or entry.byte_start:
            headers["Range"] = f"bytes={entry.byte_start}-{entry.byte_end}"
        with self.accounting.transfer(entry.byte_size) as count:
            data = self._request("GET", url, limit=entry.byte_size, headers=headers, entry=entry, count=count,
                                 active=active)
        check.require(len(data) == entry.byte_size and bytes_sha256hex(data) == entry.sha256, "input mismatch")
        return data

    def fetch_software_policy(self, controller_key=None) -> wire.SoftwarePolicy | None:
        cached, meta = self._software_cache, {}
        headers = {"If-None-Match": cached[0]} if cached else {}
        raw = self._request("GET", self.controller + "/v2/software", limit=MAX_RELAY_METADATA_BYTES,
                            headers=headers, response_headers=meta)
        if raw is None:
            return None
        if raw is _NOT_MODIFIED:
            check.require(cached is not None, "missing cached software policy")
            return wire.SoftwarePolicy.parse(cached[1])
        doc = wire.loads(raw)
        policy = wire.SoftwarePolicy.parse(doc)
        if controller_key is not None:
            check.require(policy.authentic(controller_key), "invalid software policy signature")
        etag = policy.etag
        check.require(meta.get("etag", etag) == etag, "wrong software policy ETag")
        self._software_cache = etag, doc
        return policy

    def fetch_offers(self, campaign_id, cursor=0, limit=32):
        check.string(campaign_id, where="campaign", pattern=wire._ID)
        check.integer(cursor, where="offer cursor", minimum=0)
        check.integer(limit, where="offer limit", minimum=1, maximum=64)
        url = f"{self.controller}/v2/offers/{campaign_id}?cursor={cursor}&limit={limit}"
        page = check.mapping(wire.loads(self._request("GET", url, limit=MAX_RELAY_METADATA_BYTES)), where="offer page")
        check.require(type(page.get("offers")) is list and len(page["offers"]) <= limit, "invalid offer page")
        if page["next_cursor"] is not None:
            check.integer(page["next_cursor"], where="next cursor", minimum=0)
        return page

    def fetch_input_manifest(self, sha256):
        check.sha256(sha256, where="input manifest")
        raw = self._request("GET", self.controller + "/v2/inputs/" + sha256, limit=1 << 20)
        record = wire.ComputeInputManifestV2.parse(wire.loads(raw))
        check.require(record.sha256 == sha256, "wrong input manifest")
        return record

    def fetch_contract(self, sha256):
        check.sha256(sha256, where="numeric contract")
        raw = self._request("GET", self.contract_origin + "/v2/contracts/" + sha256, limit=16 << 20)
        check.require(bytes_sha256hex(raw) == sha256, "wrong numeric contract")
        return bytes(raw)

    def fetch_controller_time(self):
        return wire.loads(self._request("GET", self.controller + "/v2/time", limit=4096))

    def request_enrollment_challenge(self):
        from .dag_federated_enrollment import PowChallenge

        raw = self._request("POST", self.controller + "/v2/enroll/challenge", limit=MAX_RELAY_METADATA_BYTES,
                            body=b"{}", headers={"Content-Type": "application/json"})
        return PowChallenge.parse(wire.loads(raw))

    def post_enrollment(self, action, record):
        check.require(action in ("register", "consent", "capability"), "invalid enrollment action")
        reply = self.post("enroll/" + action, record)
        check.require(reply.get("worker_key_id") == record.worker_key_id, "enrollment worker mismatch")
        return reply

    def _post_json(self, action, body):
        check.require(len(body) <= MAX_RELAY_METADATA_BYTES, "oversized relay request")
        raw = self._request("POST", self.controller + "/v2/" + action, limit=MAX_RELAY_METADATA_BYTES,
                            body=body, headers={"Content-Type": "application/json"})
        return None if raw is None else check.mapping(wire.loads(raw), where="relay response")

    def _lease_read(self, action, domain, worker_key_id, attempt_id, signing_key, issued_utc_s):
        payload = dict(protocol=wire.PROTOCOL_V2, issued_utc_s=issued_utc_s, nonce=secrets.token_hex(16),
                       worker_key_id=worker_key_id, attempt_id=attempt_id)
        signature = wire.sign_dsse_ed25519(domain, wire.codec.encoded(payload), signing_key)
        return self._post_json(action, wire.codec.encoded(dict(payload, signature=signature)))

    def fetch_lease_tokens(self, lease, signing_key, *, issued_utc_s):
        return self._lease_read("lease/tokens", RELAY_TOKENS_TYPE, lease.worker_key_id, lease.attempt_id,
                                signing_key, issued_utc_s)

    def fetch_lease_status(self, worker_key_id, attempt_id, signing_key, *, issued_utc_s):
        doc = self._lease_read("lease", RELAY_LEASE_TYPE, worker_key_id, attempt_id, signing_key, issued_utc_s)
        return None if doc is None else wire.LeaseTransitionRecord.parse(doc)

    def post(self, action, record, **attachments):
        body = record.canonical_bytes()
        if attachments:
            body = wire.codec.encoded(dict(request=wire.loads(body), **attachments))
        reply = self._post_json(action, body)
        check.require(reply.get("id") == record.sha256, "relay acknowledgment mismatch")
        return reply

    def upload(self, token, lease, upload, data):
        url = self.meter + "/v2/upload"
        headers = {"Authorization": "Bearer " + token, "Content-Type": "application/octet-stream",
                   "Content-Length": str(len(data)), "X-PQ-Wire-SHA256": upload.wire_sha256}
        with self.accounting.transfer(len(data), upload=True) as count:
            def chunks():
                for pos in range(0, len(data), 1 << 20):
                    chunk = memoryview(data)[pos:pos + (1 << 20)]
                    count(len(chunk))
                    yield chunk

            raw = self._request("PUT", url, limit=MAX_RELAY_METADATA_BYTES, headers=headers, body=chunks())
        receipt = wire.loads(raw)
        key = "/".join(("candidate", lease.campaign_id, lease.cell_id, lease.upload_token_id, upload.rate_label))
        check.require(receipt["object_key"] == key and receipt["byte_size"] == upload.byte_size
                      and receipt["wire_sha256"] == upload.wire_sha256 and receipt["meter_receipt"],
                      "wrong metered upload receipt")
        return receipt


@dataclass(frozen=True)
class MeasuredYield:
    reason: str
    requested: float
    exited: float
    released: float


def suspend_clock():
    try:
        return time.clock_gettime(time.CLOCK_BOOTTIME)
    except (AttributeError, OSError):
        return time.monotonic()


def parse_gpu_device_num(value):
    check.require(isinstance(value, str) and re.fullmatch("0|[1-9][0-9]?", value), "invalid GPU assignment")
    return check.integer(int(value), where="GPU_DEVICE_NUM", minimum=0, maximum=63)


def resolve_gpu_node(probe, index, amd, *, drm=Path("/sys/class/drm")):
    """Use the telemetry device to select the only GPU node in the child."""
    if not amd and hasattr(probe, "api"):
        minor = probe.api.nvmlDeviceGetMinorNumber(probe.device)
        return f"/dev/nvidia{check.integer(minor, where='NVIDIA minor', minimum=0)}"
    check.require(probe.index == index, "GPU telemetry assignment mismatch")
    if amd:
        card = wire.loads(probe.run(["rocm-smi", "-d", str(index), "--showbus", "--json"]))[f"card{index}"]
        bus = card["PCI Bus"].lower()
        matches = []
        for node in drm.glob("renderD[0-9]*"):
            facts = (node / "device/uevent").read_text().lower().splitlines()
            if f"pci_slot_name={bus}" in facts and re.fullmatch("renderD[0-9]+", node.name):
                matches.append(node.name)
        check.require(len(matches) == 1, "ambiguous ROCm render device")
        return "/dev/dri/" + matches[0]
    gpu = ET.fromstring(probe.run(["nvidia-smi", "-i", str(index), "-q", "-x"])).find("gpu")
    minor = gpu.findtext("minor_number", "")
    check.require(re.fullmatch("[0-9]+", minor), "missing NVIDIA minor")
    return "/dev/nvidia" + minor


def _read_output(path, limit):
    with os.fdopen(open_regular(path), "rb") as stream:
        raw = stream.read(limit + 1)
    check.require(len(raw) <= limit, "oversized sandbox output")
    return raw


def _completed_rate(request, label):
    from .dag_federated_prep import parse_expert_rate_wire

    try:
        raw = _read_output(Path(request.output_dir) / "results.json", 65536)
    except FileNotFoundError:
        return None
    results = [wire.SandboxChildResult.parse(doc) for doc in wire.loads(raw)]
    labels = tuple(format_urtq_name(r, allow_v11=True) for r in request.rate_menu)
    check.require(tuple(r.upload.rate_label for r in results) == labels[:len(results)], "invalid rate sequence")
    if labels.index(label) >= len(results):
        return None
    result = results[labels.index(label)]
    upload = result.upload
    data = _read_output(result.output_path(request), upload.byte_size)
    parse_expert_rate_wire(data, request.k, request.n, upload)
    return upload, data


class SandboxLauncher:
    """The installed runtime owns the command. Only the request and verified input files enter the sandbox."""

    def __init__(self, controller_public_key, worker_public_key, capability, probe, *, client_version,
                 trust_class=wire.TrustClass.PUBLIC_VOLUNTEER, gpu_device_num=None, cancellation=wire.ChildCancellationPolicy(), test_runner=None,
                 clock=suspend_clock, sleep=time.sleep, device_resolver=resolve_gpu_node):
        wire.check_ed25519_public_key(controller_public_key)
        wire.check_ed25519_public_key(worker_public_key)
        self.controller_key, self.worker_key = controller_public_key, worker_public_key
        self.worker_id = wire.worker_key_id_from_public_key(worker_public_key)
        self.trust_class = wire.TrustClass(trust_class)
        check.require(self.trust_class in (wire.TrustClass.PUBLIC_VOLUNTEER, wire.TrustClass.TRUSTED_REMOTE_FLEET),
                      "unsupported worker trust class")
        self.capability, self.probe, self.cancellation = capability, probe, cancellation
        self.clock, self.sleep, self.test_runner = clock, sleep, test_runner
        self.version = wire.parse_client_version(client_version)
        if gpu_device_num is None:
            gpu_device_num = parse_gpu_device_num(os.environ.get("GPU_DEVICE_NUM", "0"))
        self.gpu = check.integer(gpu_device_num, where="GPU_DEVICE_NUM", minimum=0, maximum=63)
        self.device_resolver = device_resolver

    def software_mismatch_reason(self, manifest: wire.WorkManifestV2) -> str | None:
        if self.version < wire.parse_client_version(manifest.software.min_client_version):
            return MIN_VERSION_MISMATCH
        if self.capability.image_or_wheel_sha256 != manifest.software.image_or_wheel_sha256:
            return "manifest image_or_wheel_sha256 differs from worker digest"
        return None

    def require_runtime(self, manifest):
        mismatch = self.software_mismatch_reason(manifest)
        check.require(mismatch != MIN_VERSION_MISMATCH, "TUF minimum client version")
        cap = self.capability
        check.require(cap.encoding and mismatch is None
                      and manifest.k <= cap.shape_bounds[0] and manifest.n <= cap.shape_bounds[1]
                      and set(manifest.computation.candidate_rate_menu) <= set(cap.rate_menu), "unqualified runtime")

    def preflight(self, manifest, inputs, consent, numeric_contract):
        check.require(type(manifest) is wire.WorkManifestV2 and manifest.authentic(self.controller_key),
                      "invalid controller manifest")
        check.require(type(consent) is wire.VolunteerCampaignConsent
                      and consent.covers(manifest.binding, self.worker_id, self.worker_key), "invalid consent")
        check.require(type(inputs) is wire.ComputeInputManifestV2, "missing input manifest")
        inputs.require_for(manifest)
        check.require(type(numeric_contract) is bytes and len(numeric_contract) <= 16 << 20
                      and bytes_sha256hex(numeric_contract) == manifest.computation.numeric_contract_sha256,
                      "numeric contract mismatch")
        self.require_runtime(manifest)
        if self.test_runner is None:
            check.require(os.access("/usr/bin/bwrap", os.X_OK), "network sandbox unavailable")

    def authorize(self, manifest, consent, lease, offer, controller_utc_s):
        worker = wire.WorkerIdentity(self.worker_id, self.trust_class, (manifest.operation,))
        check.require(isinstance(lease, wire.LeaseTransitionRecord), "expected signed lease")
        if self.trust_class == wire.TrustClass.PUBLIC_VOLUNTEER:
            check.require(type(offer) is wire.BoincWorkOfferRef, "public worker requires signed BOINC offer")
        else:
            check.require(lease.binding_mode == "DIRECT", "fleet worker requires direct grant")
            offer = None
        lease.require_authorized(manifest, worker, self.controller_key, controller_utc_s=controller_utc_s,
                                 offer=offer, consent=consent, worker_public_key=self.worker_key)

    @staticmethod
    def environment():
        return dict(PATH="/usr/bin:/bin", HOME="/tmp", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                    CUDA_VISIBLE_DEVICES="0", HIP_VISIBLE_DEVICES="0", ROCR_VISIBLE_DEVICES="0", GPU_DEVICE_NUM="0")

    @staticmethod
    def python_command():
        return [sys.executable, "-I", "-c", _CHILD]

    def command(self, request, spec, info_fd):
        args = ["/usr/bin/bwrap", "--unshare-all", "--unshare-net", "--die-with-parent",
                "--as-pid-1", "--info-fd", str(info_fd),
                "--cap-drop", "ALL", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/"]
        for name in ("/usr/bin", "/usr/lib", "/usr/lib64", "/usr/local/bin", "/usr/local/lib",
                     "/lib", "/lib64", "/opt/prismaquant/bin", "/opt/prismaquant/lib", "/etc/ld.so.cache"):
            if Path(name).exists():
                args.extend(("--ro-bind", name, name))
        amd = self.capability.gpu_isa.startswith("gfx")
        optional = ("/sys/devices/virtual/kfd", "/sys/class/drm", "/sys/bus/pci") if amd else ()
        for name in ("/opt/prismaquant/pyvenv.cfg", *optional):
            args.extend(("--ro-bind-try", name, name))
        devices = ("/dev/kfd",) if amd else ("/dev/nvidiactl", "/dev/nvidia-uvm")
        for device in (*devices, self.device_resolver(self.probe, self.gpu, amd)):
            args.extend(("--dev-bind", device, device))
        for item in request.input_files:
            args.extend(("--ro-bind", item.local_path, item.local_path))
        return [*args, "--ro-bind", str(spec), "/request.json",
                "--ro-bind", str(spec.with_name("numeric_contract.json")), "/numeric_contract.json",
                "--ro-bind", str(spec.with_name("lease")), "/lease",
                "--bind", request.output_dir, "/out",
                "--", *self.python_command()]

    def _stop(self, proc, child_pid):
        def send(sig):
            with suppress(ProcessLookupError):
                if self.test_runner is None:
                    os.kill(child_pid, sig)
                else:
                    proc.send_signal(sig)

        send(signal.SIGTERM)
        try:
            proc.wait(timeout=self.cancellation.grace_period_s)
        except subprocess.TimeoutExpired:
            send(signal.SIGKILL)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("sandbox did not exit after SIGKILL") from exc

    def _sample(self):
        sample = self.probe.sample()
        check.require(sample is not None, "missing device sample")
        return sample

    def _watch(self, proc, child_pid, request, must_yield, publish, check_lease):
        from .io_engine import ENGINE

        pids = {child_pid}
        pending = [format_urtq_name(r, allow_v11=True) for r in request.rate_menu]
        upload = None
        abort = False
        try:
            while True:
                code = proc.poll()
                sample = self._sample()
                for pid, _ in sample.processes:
                    with suppress(ProcessLookupError):
                        if os.getpgid(pid) == proc.pid:
                            pids.add(pid)
                if code == 75 or must_yield(sample):
                    requested = self.clock()
                    if code is None:
                        self._stop(proc, child_pid)
                    exited = self.clock()
                    while any(pid in pids for pid, _ in self._sample().processes):
                        check.require(self.clock() - exited < self.cancellation.grace_period_s, "VRAM still in use")
                        self.sleep(.1)
                    released = self.clock()
                    if upload is not None:
                        upload.result()
                        upload = None
                    while pending and (result := _completed_rate(request, pending.pop(0))):
                        publish(*result)
                    return MeasuredYield("HOST_YIELD", requested, exited, released)
                if code is None:
                    check_lease()
                if code:
                    raise subprocess.CalledProcessError(code, "sandbox")
                if upload is not None and (code == 0 or upload.done()):
                    upload.result()
                    upload = None
                if upload is None:
                    if not pending:
                        if code == 0:
                            return None
                    elif result := _completed_rate(request, pending[0]):
                        pending.pop(0)
                        upload = ENGINE.submit(publish, *result)
                    elif code == 0:
                        raise ValueError("missing rate output")
                if code is None:
                    self.sleep(.1)
        except (UpgradeRequired, StaleAttempt):
            abort = True
            raise
        finally:
            if proc.poll() is None:
                self._stop(proc, child_pid)
            if upload is not None:
                if abort:
                    upload.cancel()
                else:
                    upload.result()

    def run(self, manifest, inputs, consent, lease, *, numeric_contract, offer, controller_utc_s,
            rates, fetch, publish, stop, active_lease, max_gpu_temp_c, max_power_watts):
        from .io_engine import ordered_thread_map

        self.preflight(manifest, inputs, consent, numeric_contract)
        self.authorize(manifest, consent, lease, offer, controller_utc_s())
        temp = min(max_gpu_temp_c, consent.max_gpu_temp_c)
        power = min(max_power_watts, consent.max_power_watts)

        def must_yield(sample):
            return (stop.is_set() or wire.federated_number(sample.temp_c) > temp
                    or wire.federated_number(sample.power_watts) > power)

        comp = manifest.computation
        check.require(set(rates) <= set(comp.candidate_rate_menu), "unsigned rate")
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir(mode=0o700)

            def stage(entry):
                path = root / entry.role.value
                data = fetch(entry)
                check.require(len(data) == entry.byte_size and bytes_sha256hex(data) == entry.sha256, "input mismatch")
                path.write_bytes(data)
                return wire.SandboxInputFile(str(path), entry.sha256, entry.role, entry.gram_packing)

            files = tuple(ordered_thread_map(stage, inputs.entries, max_workers=3))
            # The visibility mask maps the assigned physical card to logical device zero.
            lease = active_lease()
            deadline = root / "lease" / "deadline"
            deadline.parent.mkdir(mode=0o700)
            child_deadline = time.monotonic() + lease.expires_utc_s - controller_utc_s()

            def check_lease():
                nonlocal lease
                head = active_lease(background=True)
                if head != lease:
                    until = time.monotonic() + head.expires_utc_s - controller_utc_s()
                    replace_private_file(deadline, str(until).encode())
                    lease = head

            request = wire.SandboxChildRequest(manifest.operation, files, str(out), 0, child_deadline,
                                               manifest.k, manifest.n, rates, comp.numeric_contract_sha256,
                                               comp.encoder_contract_version, self.cancellation)
            spec = root / "request.json"
            spec.write_bytes(replace(request, output_dir="/out").canonical_bytes())
            (root / "numeric_contract.json").write_bytes(numeric_contract)
            self.authorize(manifest, consent, lease, offer, controller_utc_s())
            if must_yield(self._sample()):
                now = self.clock()
                return MeasuredYield("HOST_YIELD", now, now, now)
            if self.test_runner is not None:
                proc = self.test_runner(request)
                return self._watch(proc, proc.pid, request, must_yield, publish, check_lease)
            # Signal the actual child. Terminating the outer bwrap process would skip its grace period.
            reader, writer = os.pipe()
            with os.fdopen(reader, "rb") as info:
                with os.fdopen(writer, "wb"):
                    proc = subprocess.Popen(self.command(request, spec, writer), env=self.environment(), cwd="/",
                                            start_new_session=True, stdin=subprocess.DEVNULL, pass_fds=(writer,),
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    child_pid = check.integer(wire.loads(info.read(4096))["child-pid"], where="child PID", minimum=2)
                    return self._watch(proc, child_pid, request, must_yield, publish, check_lease)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        with suppress(subprocess.TimeoutExpired):
                            proc.wait(timeout=5.0)


_CHILD = """import sys
sys.argv = ["pq_routed_encode"]
from prismaquant.dag_federated_compute_entry import run_compute_child
raise SystemExit(run_compute_child("/request.json", "/out/results.json"))
"""
