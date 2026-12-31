"""Authenticated HTTP relay. Use TLS or a private tunnel off loopback."""

import asyncio
import base64
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import lru_cache
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
from ipaddress import collapse_addresses, ip_address, ip_network
import os
from pathlib import Path
import re
import socket
import sqlite3
import stat
from threading import BoundedSemaphore, Lock
import ssl
import time
from urllib.parse import parse_qsl

from . import dag_federated_protocol as wire
from .dag_federated_enrollment import (
    CapabilityUpdateRequest, EdgeRateLimiter, EnrollmentConflict, EnrollmentRegistry, EnrollmentRequest, client_address,
)
from .dag_federated_protocol_v2 import MAX_RELAY_METADATA_BYTES, RELAY_LEASE_TYPE, RELAY_TOKENS_TYPE
from .dag_federated_r2_meter import R2MeterError, verify_r2_capability_token
from .dag_federated_protocol import (
    CanaryResult, CompletionReceipt, LeaseFailure, LeaseYield, WorkerProfile, check, check_transport, codec, envelope, loads,
    START_REJECTION_TYPE, StartRejection, WorkerRefused, verify_signature,
)
from .digests import bytes_sha256hex, file_digest_sha256hex, text_sha256hex
from .file_identity import file_stat_signature
from .staged_manifest import open_regular


def _relay_token(value, expected):
    if not isinstance(value, str) or not hmac.compare_digest(value.encode(), expected.encode()):
        raise WorkerRefused("token refused")


class _RequestReader(io.RawIOBase):
    """Apply one deadline to all socket reads, including partial header lines."""

    def __init__(self, sock, timeout):
        self.sock = sock
        self.deadline = time.monotonic() + timeout

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.deadline is not None:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            self.sock.settimeout(remaining)
        return self.sock.recv_into(buffer)


class FederatedRelayServer(ThreadingHTTPServer):
    def __init__(self, address, handler, context, handshake_timeout_s, max_connections):
        self.context, self.handshake_timeout = context, handshake_timeout_s
        self.slots = BoundedSemaphore(check.integer(max_connections, where="connection cap", minimum=1))
        self._lock, self._clients, self._stopping = Lock(), set(), False
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        super().__init__(address, handler)

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            return self.shutdown_request(request)
        try:
            super().process_request(request, address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            with self._lock:
                if self._stopping:
                    return
                self._clients.add(request)
                if self.context:
                    wrapped = self.context.wrap_socket(request, server_side=True, do_handshake_on_connect=False)
                    self._clients.remove(request)
                    request = wrapped
                    self._clients.add(request)
            if self.context:
                request.settimeout(self.handshake_timeout)
                request.do_handshake()
            self.finish_request(request, address)
        except OSError:
            pass
        finally:
            with self._lock:
                self._clients.discard(request)
            self.slots.release()
            self.shutdown_request(request)

    def shutdown(self):
        super().shutdown()
        with self._lock:
            self._stopping = True
            clients = tuple(self._clients)
        for sock in clients:
            with suppress(OSError):
                # Interrupt I/O without clearing the handler's TLS state during a handshake.
                socket.socket.shutdown(sock, socket.SHUT_RDWR)


def make_server(address, backend, *, operator_token=None, blob_root, ssl_context=None, certfile=None, keyfile=None,
                max_body_bytes=None, window_s=60, max_nonces=4096, allow_insecure_tunnel=False,
                handshake_timeout_s=5, max_connections=32):
    check_transport(address[0], ssl_context or certfile, allow_insecure_tunnel)
    if operator_token is not None:
        check.string(operator_token, where="operator")
    verified, lock = {}, Lock()
    if max_body_bytes is None:
        max_body_bytes = backend.max_body_bytes
    check.integer(max_body_bytes, where="body cap", minimum=1)
    check.integer(window_s, where="window", minimum=1)
    check.integer(max_nonces, where="nonce cap", minimum=1)
    root = Path(blob_root).absolute()

    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def setup(self):
            super().setup()
            self.rfile.close()
            self.rfile = io.BufferedReader(_RequestReader(self.connection, self.timeout))

        def log_message(self, *args):
            pass

        def respond(self, code, data=None):
            raw = b"" if data is None else codec.encoded(data)
            self.send_response(code)
            if code == 413:
                self.close_connection = True
                self.send_header("Connection", "close")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def header(self, name, default=None):
            values = self.headers.get_all(name, [])
            check.require(len(values) <= 1, "duplicate header")
            return values[0] if values else default

        def credentials(self):
            host, stamp, nonce, signature = (self.header("X-PQ-" + k, "") for k in
                                              ("Worker-Id", "Timestamp", "Nonce", "Signature"))
            if (not re.fullmatch("[0-9a-f]{64}", signature) or not re.fullmatch("[0-9]{1,16}", stamp) or not re.fullmatch("[a-zA-Z0-9_-]{1,128}", nonce)
                    or abs(backend.clock() - int(stamp)) > window_s):
                raise WorkerRefused("expired")
            key = backend.session_key(host, pending=self.path in ("/v1/canary", "/v1/canary/refresh"))
            return host, stamp, nonce, signature, key

        def authenticate(self, raw, credentials):
            host, stamp, nonce, signature, key = credentials
            msg = envelope(self.command, self.path, host, stamp, nonce, raw, self.header("Range", ""))
            if not verify_signature(msg, signature, key):
                raise WorkerRefused("signature")
            backend.use_nonce(host, nonce, int(stamp) + window_s, max_nonces)
            return host

        def blob(self):
            digest = check.sha256(self.path.removeprefix("/v1/blob/"), where="blob")
            with os.fdopen(open_regular(root / digest), "rb") as stream:
                stat = os.fstat(stream.fileno())
                size, identity = stat.st_size, file_stat_signature(stat)
                with lock:
                    if verified.get(digest) != identity:
                        check.require(file_digest_sha256hex(stream) == digest and
                                      file_stat_signature(os.fstat(stream.fileno())) == identity, "changed blob")
                        if len(verified) >= 1024:
                            verified.pop(next(iter(verified)))
                        verified[digest] = identity
                start, end = 0, size - 1
                requested = self.header("Range")
                if requested is not None:
                    match = re.fullmatch(r"bytes=(\d+)-(\d+)", requested)
                    if not match or not 0 <= (start := int(match[1])) <= (end := int(match[2])) < size:
                        return self.respond(416)
                stream.seek(start)
                remaining = end + 1 - start
                self.send_response(206 if requested else 200)
                if requested:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(remaining))
                self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()
                while remaining:
                    chunk = stream.read(min(remaining, 1 << 20))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def dispatch(self):
            self.connection.settimeout(self.timeout)
            if self.requestline.split()[1] != self.path or ".." in self.path or "%" in self.path:
                return self.respond(400)
            if self.command == "GET":
                if self.path == "/v1/status":
                    if operator_token is None:
                        raise WorkerRefused("operator disabled")
                    _relay_token(self.header("Authorization"), "Bearer " + operator_token)
                    return self.respond(200, dict(hosts={h: asdict(c) for h, c in backend.host_capacity().items()},
                                                  efficiency=backend.summary()))
                if self.path.startswith("/v1/blob/"):
                    self.authenticate(b"", self.credentials())
                    return self.blob()
                return self.respond(404)
            cap = max_body_bytes if self.path == "/v1/complete" else min(max_body_bytes, 65536)
            sizes = self.headers.get_all("Content-Length", [])
            if ("Transfer-Encoding" in self.headers or len(sizes) != 1 or not re.fullmatch("[0-9]{1,12}", sizes[0])
                    or int(sizes[0]) > cap):
                return self.respond(413)
            credentials = None if self.path == "/v1/enroll" else self.credentials()
            if self.path == "/v1/complete":
                self.rfile.raw.deadline = None
            started = time.monotonic()
            try:
                raw = self.rfile.read(int(sizes[0]))
                upload_s = time.monotonic() - started
            except TimeoutError:
                return self.respond(408)
            finally:
                self.connection.settimeout(self.timeout)
            check.require(len(raw) == int(sizes[0]), "short request")
            if self.path == "/v1/enroll":
                doc = check.mapping(loads(raw), where="enrollment")
                check.require(doc.keys() - {"ed25519_public_key"} == {"invite_token", "profile"}, "invalid enrollment")
                if "ed25519_public_key" in doc:
                    check.string(doc["ed25519_public_key"], where="ed25519_public_key")
                return self.respond(200, backend.enroll(WorkerProfile.parse(doc["profile"]),
                                                        invite_token=doc["invite_token"],
                                                        ed25519_public_key=doc.get("ed25519_public_key")))
            host = self.authenticate(raw, credentials)
            doc = check.mapping(loads(raw), where="request")
            if self.path == "/v1/canary/refresh":
                return self.respond(200, backend.refresh_canary(host))
            if self.path == "/v1/canary":
                result = CanaryResult.parse(doc)
                check.require(result.worker_id == host, "wrong worker")
                grade = backend.qualify(result)
                return self.respond(200, grade if isinstance(grade, dict) else dict(tier=grade))
            if self.path == "/v1/heartbeat":
                if "profile" in doc:
                    doc["profile"] = WorkerProfile.parse(doc["profile"])
                return self.respond(200, backend.heartbeat(host, **doc))
            if self.path == "/v1/lease":
                grant = backend.lease(host, **doc)
                return self.respond(200, asdict(grant)) if grant else self.respond(204)
            if self.path == "/v1/complete":
                check.require(set(doc) == {"receipt", "output_b64"}, "invalid completion")
                receipt = CompletionReceipt.parse(doc["receipt"])
                check.require(receipt.worker_id == host, "wrong worker")
                verdict = backend.complete(receipt, base64.b64decode(doc["output_b64"], validate=True),
                                           upload_s=upload_s)
                return self.respond(200, asdict(verdict))
            if self.path == "/v1/fail":
                notice = LeaseFailure.parse(doc)
                check.require(notice.worker_id == host, "wrong worker")
                backend.fail_lease(notice)
                return self.respond(200, dict(failed=True))
            if self.path == "/v1/yield":
                notice = LeaseYield.parse(doc)
                check.require(notice.worker_id == host, "wrong worker")
                backend.yield_lease(notice)
                return self.respond(200, dict(released=True))
            return self.respond(404)

        def do_POST(self):
            try:
                self.dispatch()
            except WorkerRefused:
                self.respond(403)
            except FileNotFoundError:
                self.respond(404 if self.path.startswith("/v1/blob/") else 500)
            except (ValueError, TypeError, KeyError, RecursionError, ArithmeticError, sqlite3.IntegrityError):
                self.respond(400)
            except Exception:
                self.respond(500)

        do_GET = do_POST

    if certfile:
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_context.load_cert_chain(certfile, keyfile)
    return FederatedRelayServer(address, Handler, ssl_context, handshake_timeout_s, max_connections)


@dataclass(frozen=True)
class ControllerTime(wire._SignedV2):
    utc_s: int
    payload_type: str = "application/vnd.prismaquant.controller-time.v2+json"


@dataclass(frozen=True)
class ControllerInput(wire._SignedV2):
    manifest: wire.ComputeInputManifestV2
    payload_type: str = "application/vnd.prismaquant.controller-input.v2+json"

    def __post_init__(self):
        super().__post_init__()
        check.require(all(entry.gram_packing != wire.GramPacking.FP32_FULL for entry in self.manifest.entries),
                      "expected packed Gram")


CONTROLLER_CONTRACT_TYPE = "application/vnd.prismaquant.controller-contract.v2+json"
_MAX_INPUT = 1 << 20
_OFFER_PAGE_BYTES = MAX_RELAY_METADATA_BYTES - len(codec.encoded(dict(offers=[], next_cursor=2**63 - 1)))


@dataclass(frozen=True)
class ControllerContract(wire._SignedV2):
    contract: dict
    payload_type: str = CONTROLLER_CONTRACT_TYPE

    def __post_init__(self):
        super().__post_init__()
        check.require(len(codec.encoded(self.contract)) <= _MAX_INPUT, "numeric contract too large")


@dataclass(frozen=True)
class OfferCancellation(wire._SignedV2):
    kind: str
    offer_id: str
    workunit_name: str
    payload_type: str = "application/vnd.prismaquant.offer-cancel.v2+json"

    def __post_init__(self):
        super().__post_init__()
        check.require(self.kind == "offer_cancel" and self.workunit_name == "pq_" + self.offer_id,
                      "wrong cancellation target")


def _start_ref(record):
    return codec.sha256([record.worker_key_id, record.offer_id, record.manifest_sha256])


def _metadata_limit(kind):
    return _MAX_INPUT + 1024 if kind in ("input", "contract") else MAX_RELAY_METADATA_BYTES


RELAY_POLL_TYPE = "application/vnd.prismaquant.relay-poll.v2+json"
_PUBLISHED = dict(time=ControllerTime, software=wire.SoftwarePolicy, input=ControllerInput, contract=ControllerContract,
                  offer_cancel=OfferCancellation, start_reject=StartRejection,
                  manifest=wire.WorkManifestV2, offer=wire.BoincWorkOfferRef,
                  lease=wire.LeaseTransitionRecord, status=wire.PublicCampaignStatusSnapshot)
_INBOX = {"start": wire.SupervisorStartRequest, "claim": wire.WorkerClaimEnvelope,
          "fail": wire.LeaseFailureReportV2, "yield": wire.LeaseYieldReport}
_ACTIVE = (wire.LeaseTransition.GRANT, wire.LeaseTransition.RENEW)
_SIDECARS = {wire.InputRole.GRAM_H13, wire.InputRole.GRAM_H2, wire.InputRole.PRIOR_H13, wire.InputRole.PRIOR_H2}
_ENROLLMENTS = ("register", "consent", "capability_update")


def _relay_metadata(doc, limit=MAX_RELAY_METADATA_BYTES):
    raw = codec.text(doc)
    check.require(len(raw) <= limit and "/storage_pool" not in raw and "PRIVATE KEY" not in raw
                  and not re.search(r"(?i)base64|(?:^|[^a-z0-9])hf_[a-z0-9]{20,}", raw), "invalid relay metadata")
    return raw


class _InboxFull(Exception):
    pass


class KeylessRelayV2:
    """Mount this ASGI app at /v2 behind an HTTPS proxy. It never calls the controller.

    The controller posts signed records to /v2/controller/<kind>.
    It signs {protocol,issued_utc_s,nonce,ack} with RELAY_POLL_TYPE and adds signature
    for POST /v2/controller/poll. Each ack is a message digest from an earlier poll.
    Workers post signed start, claim, yield or fail records. For POST /v2/lease they
    sign {protocol,issued_utc_s,nonce,worker_key_id,attempt_id} with RELAY_LEASE_TYPE.
    POST /v2/lease/tokens uses the same fields with RELAY_TOKENS_TYPE for an active lease.
    """

    def __init__(self, controller_public_key, worker_public_keys, *, db_path=":memory:", clock=time.time,
                 max_pending_proposals=256, max_pending_per_worker=256, max_pending_total=4096,
                 tombstone_ttl_s=86400, body_timeout_s=15.0, max_concurrency=32,
                 enrollment: EnrollmentRegistry | None = None, max_pending_enrollments=256,
                 rate_limiter: EdgeRateLimiter | None = None, controller_rate_limiter: EdgeRateLimiter | None = None,
                 **unknown):
        check.require(not unknown and callable(clock), "only public keys and local relay state are allowed")
        wire.check_ed25519_public_key(controller_public_key)
        self.controller_public_key = controller_public_key
        self._owns_registry = False
        self.enrollment, self.rate_limiter = enrollment, rate_limiter
        self.controller_rate_limiter = controller_rate_limiter
        self.worker_public_keys = dict(check.mapping(worker_public_keys, where="worker public keys"))
        check.require(enrollment is None or not self.worker_public_keys, "enrollment relay cannot mix static worker keys")
        for key_id, public in self.worker_public_keys.items():
            wire.check_ed25519_public_key(public)
            check.require(key_id == wire.worker_key_id_from_public_key(public), "wrong worker key id")
        if db_path != ":memory:":
            path = Path(db_path)
            check.require("storage_pool" not in path.parts and "storage_pool" not in path.resolve().parts,
                          "relay state must be local")
            db_path = path.resolve()
        self.max_pending_proposals = check.integer(max_pending_proposals, where="proposal cap", minimum=0)
        self.max_pending_enrollments = check.integer(max_pending_enrollments, where="enrollment cap", minimum=0)
        self.max_pending_per_worker = check.integer(max_pending_per_worker, where="worker cap", minimum=0)
        self.max_pending_total = check.integer(max_pending_total, where="inbox cap", minimum=1)
        self.tombstone_ttl_s = check.integer(tombstone_ttl_s, where="retention", minimum=1)
        check.require(0 < body_timeout_s < float("inf"), "invalid body deadline")
        self._body_timeout_s = body_timeout_s
        self._slots = asyncio.Semaphore(check.integer(max_concurrency, where="concurrency", minimum=1))
        self._verified = lru_cache(maxsize=4096)(lambda kind, raw: self._verify(kind, loads(raw)))
        self._verified_tokens = lru_cache(maxsize=1024)(self._token_expiry)
        self.clock, self._lock = clock, Lock()
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self._shared_registry = enrollment and db_path != ":memory:" and db_path == enrollment.path
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS published(kind TEXT, ref TEXT, version INTEGER, worker TEXT,
                offer TEXT, doc TEXT, PRIMARY KEY(kind,ref));
            CREATE INDEX IF NOT EXISTS by_offer ON published(worker,offer);
            CREATE INDEX IF NOT EXISTS assigned_offer ON published(offer) WHERE kind='lease';
            CREATE INDEX IF NOT EXISTS campaign_offers ON published(json_extract(doc,'$.campaign_id')) WHERE kind='offer';
            CREATE INDEX IF NOT EXISTS superseded ON published(json_extract(doc,'$.supersedes_offer_id_or_none'))
                WHERE kind='offer';
            CREATE TABLE IF NOT EXISTS lease_digests(attempt TEXT, digest TEXT, PRIMARY KEY(attempt,digest));
            CREATE INDEX IF NOT EXISTS by_lease_digest ON lease_digests(digest);
            CREATE TABLE IF NOT EXISTS inbox(seq INTEGER PRIMARY KEY, id TEXT UNIQUE, kind TEXT, doc TEXT);
            CREATE INDEX IF NOT EXISTS queued ON inbox(seq) WHERE doc IS NOT NULL;
            CREATE TABLE IF NOT EXISTS nonces(nonce TEXT PRIMARY KEY, expires INTEGER);
        """)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.executemany("INSERT OR IGNORE INTO lease_digests VALUES (?,?)", (
                (ref, text_sha256hex(doc)) for ref, doc in self.db.execute(
                    "SELECT ref,doc FROM published WHERE kind='lease'") if loads(doc)["transition"] in _ACTIVE))
            if "tokens" not in {row[1] for row in self.db.execute("PRAGMA table_info(published)")}:
                self.db.execute("ALTER TABLE published ADD COLUMN tokens TEXT")
            if "acked_at" not in {row[1] for row in self.db.execute("PRAGMA table_info(inbox)")}:
                self.db.execute("ALTER TABLE inbox ADD COLUMN acked_at INTEGER")
                self.db.execute("ALTER TABLE inbox ADD COLUMN worker TEXT")
                self.db.execute("DELETE FROM inbox WHERE kind='proposal' AND doc IS NULL")
                self.db.execute("UPDATE inbox SET acked_at=? WHERE doc IS NULL", (int(clock()),))
                self.db.execute("UPDATE inbox SET worker=json_extract(doc,'$.worker_key_id') WHERE doc IS NOT NULL")
            self.db.execute("CREATE INDEX IF NOT EXISTS expired ON inbox(acked_at) WHERE acked_at IS NOT NULL")

    def close(self):
        self.db.close()
        if self._owns_registry:
            self.enrollment.close()

    def _worker_key(self, worker, *, active=True):
        if self.enrollment:
            return self.enrollment.public_key(worker, active=active)
        return self.worker_public_keys.get(worker)

    def _verify(self, kind, doc):
        _relay_metadata(doc, _metadata_limit(kind))
        cls = (_PUBLISHED if kind in _PUBLISHED else _INBOX)[kind]
        record = cls.parse(doc)
        public = (self.controller_public_key if kind in _PUBLISHED
                  else self._worker_key(record.worker_key_id))
        if kind == "lease":
            if not self._worker_key(record.worker_key_id, active=record.transition in _ACTIVE):
                raise WorkerRefused("unknown worker")
            check.require((record.trust_class == wire.TrustClass.PUBLIC_VOLUNTEER and record.boinc_offer_id_or_none)
                          or (not self.enrollment and record.trust_class == wire.TrustClass.TRUSTED_REMOTE_FLEET
                              and record.binding_mode == "DIRECT"), "wrong lease binding")
        if not public or not record.authentic(public):
            raise WorkerRefused("invalid signature")
        if kind == "input":
            check.require(len(record.manifest.canonical_bytes()) <= _MAX_INPUT, "input manifest too large")
        if kind in ("yield", "fail"):
            check.require(re.fullmatch(r"[A-Za-z0-9_ .-]{1,96}", record.reason), "invalid reason")
        if kind in ("manifest", "claim"):
            software = record.software if kind == "manifest" else record.worker_reported_runtime
            check.require(re.fullmatch(r"[A-Za-z0-9_.@:/+-]{1,512}", software.cosign_oidc_identity)
                          and len(software.cosign_oidc_issuer) <= 256, "invalid OIDC identity")
        return record

    def _check_tokens(self, grant, tokens):
        check.mapping(tokens, where="upload tokens")
        rates = grant.expected_rate_bytes_map
        check.require(grant.transition in _ACTIVE and rates.keys() <= tokens.keys() <= rates.keys() | _SIDECARS,
                      "wrong grant rates")
        expiry = grant.expires_utc_s
        for label, token in tokens.items():
            op = "PUT" if label in rates else "GET"
            cap = verify_r2_capability_token(token, self.controller_public_key, op, now=self.clock())
            check.require(grant.issued_utc_s < cap["expires_utc_s"] <= grant.expires_utc_s, "wrong capability expiry")
            expiry = min(expiry, cap["expires_utc_s"])
            if op == "PUT":
                check.require(cap["kind"] == "candidate" and cap["upload_token_id"] == grant.upload_token_id
                              and cap["rate_label"] == label and cap["campaign_id"] == grant.campaign_id
                              and cap["cell_id"] == grant.cell_id and cap["expected_byte_size"] == rates[label],
                              "wrong upload capability")
            else:
                check.require(cap["object_key"].startswith(f"sidecar/{grant.campaign_id}/"), "wrong sidecar capability")
        return expiry

    def _token_expiry(self, raw, tokens):
        # Both callers authenticate the lease. Bind the cached expiry to both exact documents.
        try:
            return self._check_tokens(wire.LeaseTransitionRecord.parse(loads(raw)), loads(tokens))
        except R2MeterError as exc:
            if exc.status_code != 410:
                raise
            return 0

    def _live_tokens(self, lease, row):
        now = self.clock()
        return (lease.transition in _ACTIVE and lease.issued_utc_s <= now < lease.expires_utc_s
                and row and row[1] and text_sha256hex(row[0]) == lease.sha256 and self._verified_tokens(*row) > now)

    def push(self, kind, doc):
        """Cache controller records. A delayed push cannot undo a cancellation."""
        if kind in ("offer", "grant", "lease"):
            _relay_metadata(doc, _OFFER_PAGE_BYTES if kind == "offer" else MAX_RELAY_METADATA_BYTES)
        if kind == "offer" and "manifest" in doc:
            check.exact_mapping(doc, keys=frozenset(("offer", "manifest")), where="offer")
            offer = self._verify("offer", doc["offer"])
            manifest = self._verify("manifest", doc["manifest"])
            check.require(offer.manifest_sha256 == manifest.sha256 and offer.cell_id == manifest.cell_id
                          and offer.campaign_id == manifest.binding.campaign_id, "wrong offer manifest")
            self.push("manifest", doc["manifest"])
            doc = doc["offer"]
        tokens = None
        if kind in ("grant", "lease") and "lease" in doc:
            check.exact_mapping(doc, where="grant bundle", keys=frozenset(("lease", "upload_tokens")))
            tokens = codec.text(check.mapping(doc["upload_tokens"], where="upload tokens"))
            doc = doc["lease"]
        if kind in ("grant", "cancel"):
            kind = "lease"
        check.require(kind in _PUBLISHED, "unknown controller message")
        record = self._verify(kind, doc)
        raw = record.canonical_bytes().decode()
        worker = offer = None
        if kind == "lease":
            if tokens is not None and self._verified_tokens(raw, tokens) <= self.clock():
                raise R2MeterError(410, "expired capability")
            ref, version = record.attempt_id, record.transition_seq
            worker, offer = record.worker_key_id, record.boinc_offer_id_or_none
        elif kind == "software":
            ref, version = "policy", record.policy_epoch
        elif kind == "time":
            ref, version = "clock", record.utc_s
            check.require(abs(self.clock() - version) <= 60, "stale or future time")
        elif kind == "input":
            ref, version = record.manifest.sha256, 0
        elif kind == "contract":
            raw = codec.text(record.contract)
            ref, version = text_sha256hex(raw), 0
        elif kind == "start_reject":
            ref, version = _start_ref(record), record.rejected_utc_s
        elif kind == "status":
            ref, version = record.campaign_id, record.as_of_utc_s
            self._fresh(record)
        else:
            ref, version = (record.sha256 if kind == "manifest" else record.offer_id), 0
        with self._lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            old = self.db.execute("SELECT version,doc,tokens FROM published WHERE kind=? AND ref=?", (kind, ref)).fetchone()
            if old:
                if old[1] == raw:
                    if tokens is not None:
                        check.require(old[2] in (None, tokens), "conflicting upload tokens")
                        self.db.execute("UPDATE published SET tokens=? WHERE kind=? AND ref=?", (tokens, kind, ref))
                    return ref
                check.require(version > old[0], "stale or conflicting publication")
                if kind == "lease":
                    prior = wire.LeaseTransitionRecord.parse(loads(old[1]))
                    check.require(prior.worker_key_id == worker and prior.boinc_offer_id_or_none == offer
                                  and prior.manifest_sha256 == record.manifest_sha256
                                  and (version != old[0] + 1 or prior.sha256 == record.prev_lease_sha256_or_none),
                                  "conflicting lease transition")
            self.db.execute("INSERT OR REPLACE INTO published VALUES (?,?,?,?,?,?,?)",
                            (kind, ref, version, worker, offer, raw, tokens))
            if kind == "lease" and record.transition in _ACTIVE:
                self.db.execute("INSERT OR IGNORE INTO lease_digests VALUES (?,?)", (ref, record.sha256))
        return ref

    def _fresh(self, status):
        check.require(-60 <= self.clock() - status.as_of_utc_s < status.freshness_sla_s, "stale or future status")

    def read(self, kind, ref):
        check.require(kind in _PUBLISHED, "unknown publication")
        with self._lock:
            row = self.db.execute("SELECT doc FROM published WHERE kind=? AND ref=?", (kind, ref)).fetchone()
        if not row:
            return None
        if kind == "contract":
            raw = row[0].encode()
            check.require(len(raw) <= _MAX_INPUT and bytes_sha256hex(raw) == ref, "wrong contract digest")
            return raw
        if kind == "input":
            return self._verify(kind, loads(row[0]))
        record = deepcopy(self._verified(kind, row[0]))
        if kind == "status":
            self._fresh(record)
        return record

    def offers(self, campaign_id, query):
        check.require(len(query) <= 64, "invalid pagination")
        params = parse_qsl(query.decode("ascii"), strict_parsing=True, max_num_fields=2)
        page = dict(params)
        check.require(len(params) == len(page) and page.keys() <= {"cursor", "limit"}
                      and all(re.fullmatch("[0-9]{1,19}", v) for v in page.values()), "invalid pagination")
        cursor = check.integer(int(page.get("cursor", 0)), where="cursor", minimum=0)
        limit = check.integer(int(page.get("limit", 64)), where="limit", minimum=1, maximum=64)
        now = self.clock()
        with self._lock:
            rows = self.db.execute("""
                SELECT p.rowid,p.doc,m.doc FROM published p JOIN published m
                  ON m.kind='manifest' AND m.ref=json_extract(p.doc,'$.manifest_sha256')
                WHERE p.kind='offer' AND json_extract(p.doc,'$.campaign_id')=? AND p.rowid>?
                  AND json_extract(p.doc,'$.offer_issued_utc_s')<=? AND json_extract(p.doc,'$.offer_expires_utc_s')>?
                  AND NOT EXISTS (SELECT 1 FROM published WHERE kind='lease' AND offer=p.ref)
                  AND NOT EXISTS (SELECT 1 FROM published WHERE kind='offer_cancel' AND ref=p.ref)
                  AND NOT EXISTS (SELECT 1 FROM published WHERE kind='offer'
                                  AND json_extract(doc,'$.supersedes_offer_id_or_none')=p.ref)
                ORDER BY p.rowid LIMIT ?
            """, (campaign_id, cursor, now, now, limit + 1)).fetchall()
        bundles, remaining = [], _OFFER_PAGE_BYTES
        for _, raw, data in rows[:limit]:
            offer, manifest = self._verified("offer", raw), self._verified("manifest", data)
            check.require(offer.manifest_sha256 == manifest.sha256 and offer.cell_id == manifest.cell_id
                          and offer.campaign_id == manifest.binding.campaign_id, "wrong offer manifest")
            bundle = dict(offer=asdict(offer), manifest=asdict(manifest))
            remaining -= len(codec.encoded(bundle)) + bool(bundles)
            if remaining < 0:
                check.require(bundles, "offer exceeds metadata page")
                break
            bundles.append(bundle)
        return dict(offers=bundles, next_cursor=rows[len(bundles) - 1][0] if len(rows) > len(bundles) else None)

    def _prune(self, db):
        db.execute("DELETE FROM inbox WHERE acked_at<=?", (int(self.clock()) - self.tombstone_ttl_s,))

    def _queue(self, kind, doc, worker=None, digest=None):
        with self._lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            return self._enqueue(self.db, kind, doc, worker, digest)

    def _enqueue(self, db, kind, doc, worker, digest=None):
        raw = _relay_metadata(doc)
        digest = digest or codec.sha256(doc)
        self._prune(db)
        if db.execute("SELECT 1 FROM inbox WHERE id=?", (digest,)).fetchone():
            return digest
        if self.enrollment and kind in ("claim", "yield", "fail"):
            row = db.execute("""
                SELECT doc FROM lease_digests JOIN published ON ref=attempt
                WHERE digest=? AND kind='lease' AND worker=? AND (? IS NULL OR ref=?)
            """, (doc["lease_sha256"], worker, doc.get("attempt_id"), doc.get("attempt_id"))).fetchone()
            if (not row or loads(row[0])["transition"] not in _ACTIVE
                    or kind != "claim" and text_sha256hex(row[0]) != doc["lease_sha256"]):
                raise WorkerRefused("unknown lease")
        enrollment = kind in _ENROLLMENTS
        total, pending = db.execute(
            "SELECT count(*),count(*) FILTER (WHERE worker IS ?) FROM inbox WHERE doc IS NOT NULL "
            "AND (kind IN (?,?,?)) = ?", (worker, *_ENROLLMENTS, enrollment)).fetchone()
        cap = self.max_pending_proposals if worker is None else self.max_pending_per_worker
        if total >= (self.max_pending_enrollments if enrollment else self.max_pending_total) or pending >= cap:
            raise _InboxFull
        db.execute("INSERT INTO inbox(id,kind,doc,worker) VALUES (?,?,?,?)", (digest, kind, raw, worker))
        return digest

    def submit(self, kind, doc):
        check.require(kind in _INBOX, "unknown worker message")
        direct = kind == "start" and "request" in doc
        if direct:
            check.require(not self.enrollment, "fleet starts require a static worker key")
            check.exact_mapping(doc, keys=frozenset(("request", "capability", "consent")), where="fleet start")
        record = self._verify(kind, doc["request"] if direct else doc)
        if kind == "start" and (self.enrollment or direct):
            manifest = self.read("manifest", record.manifest_sha256)
            offer = self.read("offer", record.offer_id)
            if not manifest or not offer:
                raise WorkerRefused("unknown campaign or offer")
            if direct:
                record.require_valid_start(offer, manifest, wire.VolunteerCampaignConsent.parse(doc["consent"]),
                                           wire.HardwareCapabilityRecord.parse(doc["capability"]),
                                           self._worker_key(record.worker_key_id), self.controller_public_key)
            else:
                wire._require_offer(offer, record.offer_id, manifest, self.controller_public_key)
                self.enrollment.require_start(record, manifest.binding)
        if kind != "start":
            return dict(id=self._queue(kind, doc, record.worker_key_id))
        wire.require_fresh_start(record, self.clock())
        result = dict(id=record.sha256)
        with self._lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("SELECT 1 FROM published WHERE kind='offer_cancel' AND ref=?", (record.offer_id,)).fetchone():
                raise WorkerRefused("cancelled offer")
            row = self.db.execute("SELECT doc,tokens FROM published WHERE kind='lease' AND worker=? AND offer=? "
                                  "ORDER BY rowid DESC LIMIT 1", (record.worker_key_id, record.offer_id)).fetchone()
            if not row and not self.enrollment:
                now = self.clock()
                row = self.db.execute("""
                    SELECT doc,tokens FROM published WHERE kind='lease' AND worker=? AND offer IS NULL
                      AND json_extract(doc,'$.manifest_sha256')=? AND json_extract(doc,'$.transition') IN (?,?)
                      AND json_extract(doc,'$.issued_utc_s')<=? AND json_extract(doc,'$.expires_utc_s')>?
                    ORDER BY rowid DESC LIMIT 1
                """, (record.worker_key_id, record.manifest_sha256, *_ACTIVE, now, now)).fetchone()
            ref = _start_ref(record)
            rejection = self.db.execute("SELECT doc FROM published WHERE kind='start_reject' AND ref=?", (ref,)).fetchone()
            if not rejection and not (row and direct):
                self._enqueue(self.db, kind, doc, record.worker_key_id, record.sha256)
        # Lease verification can take the enrollment lock. Release the inbox transaction first.
        lease = self._verified("lease", row[0]) if row else None
        if rejection and not (lease and lease.transition in _ACTIVE and lease.manifest_sha256 == record.manifest_sha256
                              and lease.issued_utc_s <= self.clock() < lease.expires_utc_s):
            rejected = self._verified("start_reject", rejection[0])
            check.require(_start_ref(rejected) == ref, "wrong start rejection")
            return dict(result, rejected=asdict(rejected))
        if lease and lease.manifest_sha256 == record.manifest_sha256:
            check.require(lease.worker_key_id == record.worker_key_id, "wrong lease recipient")
            if lease.trust_class == wire.TrustClass.TRUSTED_REMOTE_FLEET:
                if lease.transition not in _ACTIVE or not lease.issued_utc_s <= self.clock() < lease.expires_utc_s:
                    return result
            else:
                check.require(not direct and lease.boinc_offer_id_or_none == record.offer_id, "wrong lease recipient")
            if self.enrollment or direct:
                check.require(lease.campaign_id == manifest.binding.campaign_id and lease.cell_id == manifest.cell_id
                              and lease.expected_rate_bytes_map == manifest.expected_rate_bytes_map,
                              "lease differs from campaign")
            result["lease"] = asdict(lease)
            if self._live_tokens(lease, row):
                result["upload_tokens"] = loads(row[1])
        return result

    def propose(self, doc):
        check.exact_mapping(doc, keys=frozenset(("repo_id", "source_commit_sha")), where="proposal")
        wire._hf_repo(check.string(doc["repo_id"], where="repo_id"))
        check.string(doc["source_commit_sha"], where="source_commit_sha", pattern=re.compile("[0-9a-f]{40}"))
        return self._queue("proposal", dict(doc, status="PENDING_APPROVAL"))

    def _signed_request(self, doc, domain, public, fields):
        check.exact_mapping(doc, keys=frozenset(("protocol", "issued_utc_s", "nonce", "signature", *fields)),
                            where="signed request")
        payload = dict(doc)
        signature = payload.pop("signature")
        stamp = check.integer(doc["issued_utc_s"], where="issued_utc_s", minimum=1)
        nonce = check.string(doc["nonce"], where="nonce", pattern=re.compile("[0-9a-f]{32,64}"))
        if (not public or doc["protocol"] != wire.PROTOCOL_V2 or abs(self.clock() - stamp) > 60
                or not wire.verify_dsse_ed25519(domain, codec.encoded(payload), signature, public)):
            raise WorkerRefused("invalid signed request")
        with self._lock, self.db:
            self.db.execute("DELETE FROM nonces WHERE expires<?", (self.clock(),))
            if not self.db.execute("INSERT OR IGNORE INTO nonces VALUES (?,?)", (nonce, stamp + 60)).rowcount:
                raise WorkerRefused("replayed request")

    def poll(self, doc):
        self._signed_request(doc, RELAY_POLL_TYPE, self.controller_public_key, ("ack",))
        ack = doc["ack"]
        check.require(type(ack) is list and len(ack) <= 64, "invalid ack list")
        with self._lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self._prune(self.db)
            now = int(self.clock())
            for digest in ack:
                check.sha256(digest, where="ack")
                self.db.execute("DELETE FROM inbox WHERE id=? AND kind='proposal'", (digest,))
                self.db.execute("UPDATE inbox SET doc=NULL,acked_at=? WHERE id=? AND doc IS NOT NULL", (now, digest))
            rows = self.db.execute("""
                WITH pending AS (
                    SELECT seq,kind IN (?,?,?) AS enrollment,kind='proposal' AS proposal FROM inbox WHERE doc IS NOT NULL
                ), page AS (
                    SELECT seq,enrollment,row_number() OVER (PARTITION BY enrollment,proposal ORDER BY seq) AS position
                    FROM pending
                )
                SELECT id,kind,doc FROM page JOIN inbox USING(seq)
                ORDER BY kind='proposal', CASE WHEN enrollment THEN 1 WHEN position<=48 THEN 0 ELSE 2 END, seq
                LIMIT 64
            """, _ENROLLMENTS)
            return [dict(id=digest, kind=kind, record=loads(raw)) for digest, kind, raw in rows]

    def dispatch(self, method, path, doc=None, client_bucket="local", query=b""):
        if method == "GET":
            if path == "/healthz":
                return dict(ok=True, protocol=wire.PROTOCOL_V2)
            if path == "/v2/software":
                record = self.read("software", "policy")
                return asdict(record) if record else None
            if path == "/v2/time":
                sample = self.read("time", "clock")
                return asdict(sample) if sample and abs(self.clock() - sample.utc_s) <= 60 else None
            match = re.fullmatch(r"/v2/offers/([A-Za-z0-9_.-]{1,128})", path)
            if match:
                return self.offers(match[1], query)
            if path.startswith("/v2/contracts/"):
                return self.read("contract", check.sha256(path.removeprefix("/v2/contracts/"), where="contract digest"))
            if path.startswith("/v2/inputs/"):
                digest = check.sha256(path.removeprefix("/v2/inputs/"), where="input digest")
                record = self.read("input", digest)
                if record:
                    check.require(record.manifest.sha256 == digest, "wrong input digest")
                    return record.manifest.canonical_bytes()
                return None
            match = re.fullmatch(r"/v2/(manifest|offer|status)/([A-Za-z0-9_.-]{1,128})", path)
            if match:
                record = self.read(*match.groups())
                return asdict(record) if record else None
        if method != "POST":
            raise KeyError(path)
        check.mapping(doc, where="metadata")
        if path == "/v2/enroll" or path.startswith("/v2/enroll/"):
            if not self.enrollment or path == "/v2/enroll":
                raise KeyError(path)
            if path == "/v2/enroll/challenge":
                check.require(not doc, "expected empty challenge request")
                return asdict(self.enrollment.challenge(client_bucket))
            kind = path.removeprefix("/v2/enroll/")
            cls = {"register": EnrollmentRequest, "consent": wire.VolunteerCampaignConsent,
                   "capability": CapabilityUpdateRequest}[kind]
            record = cls.parse(doc)
            if cls is CapabilityUpdateRequest:
                kind = "capability_update"

            def enqueue(worker):
                if self._shared_registry:
                    self._enqueue(self.enrollment.db, kind, doc, worker, record.sha256)
                else:
                    self._queue(kind, doc, worker, record.sha256)

            if kind == "capability_update":
                worker = self.enrollment.update_capability(record, enqueue=enqueue)
            else:
                worker = self.enrollment.register(record, client_bucket, enqueue=enqueue)
            return dict(id=record.sha256, worker_key_id=worker)
        if path == "/v2/controller/poll":
            return self.poll(doc)
        if path.startswith("/v2/controller/"):
            return dict(ref=self.push(path.removeprefix("/v2/controller/"), doc))
        if path == "/v2/proposal":
            return dict(id=self.propose(doc))
        if path in ("/v2/lease", "/v2/lease/tokens"):
            worker = check.string(doc.get("worker_key_id"), where="worker")
            domain = RELAY_LEASE_TYPE if path == "/v2/lease" else RELAY_TOKENS_TYPE
            self._signed_request(doc, domain, self._worker_key(worker), ("worker_key_id", "attempt_id"))
            attempt = check.string(doc["attempt_id"], where="attempt")
            record = self.read("lease", attempt)
            if not record or record.worker_key_id != worker or record.attempt_id != attempt:
                return None
            if path == "/v2/lease":
                return asdict(record)
            with self._lock:
                row = self.db.execute("SELECT doc,tokens FROM published WHERE kind='lease' AND ref=?",
                                      (attempt,)).fetchone()
            if self._live_tokens(record, row):
                return dict(lease=asdict(record), upload_tokens=loads(row[1]))
            return None
        if path.startswith("/v2/"):
            return self.submit(path[4:], doc)
        raise KeyError(path)

    async def __call__(self, scope, receive, send):
        """ASGI HTTP handler. Read only bounded JSON metadata. Serve no v1 blob routes."""
        if scope["type"] != "http":
            raise ValueError("HTTP required")
        status, raw, retry = 200, b"", 0
        try:
            if scope["scheme"] != "https" and (scope["method"], scope["path"]) != ("GET", "/healthz"):
                raise WorkerRefused("HTTPS required")
            client = ()
            limiter = self.controller_rate_limiter if scope["path"].startswith("/v2/controller/") else self.rate_limiter
            if scope["path"] != "/healthz" and (limiter or self.enrollment and scope["path"].startswith("/v2/enroll/")):
                ip, asn = client_address(scope, limiter and limiter.trust_proxy_headers)
                if limiter:
                    retry = limiter.retry_after(ip, asn)
                    if retry:
                        raise _InboxFull
                client = (str(ip),)
            doc = None
            if scope["method"] == "POST":
                limit = _metadata_limit(scope["path"].removeprefix("/v2/controller/"))
                headers = scope["headers"]
                sizes = [v for k, v in headers if k == b"content-length"]
                types = [v.split(b";")[0].lower() for k, v in headers if k == b"content-type"]
                check.require(types == [b"application/json"] and len(sizes) == 1
                              and re.fullmatch(rb"[0-9]{1,7}", sizes[0]) and int(sizes[0]) <= limit
                              and not any(k in (b"transfer-encoding", b"content-encoding") for k, _ in headers),
                              "bounded JSON required")
                body = bytearray()
                async with asyncio.timeout(self._body_timeout_s):
                    while True:
                        event = await receive()
                        if event["type"] == "http.disconnect":
                            return
                        chunk = event.get("body", b"")
                        check.require(len(body) + len(chunk) <= int(sizes[0]), "long request")
                        body.extend(chunk)
                        if not event.get("more_body"):
                            break
                check.require(len(body) == int(sizes[0]), "short request")
                doc = loads(bytes(body))
            async with self._slots:
                result = await asyncio.to_thread(self.dispatch, scope["method"], scope["path"], doc,
                                                 client[0] if client else "local", scope.get("query_string", b""))
            if result is None:
                status = 503 if scope["path"] == "/v2/time" else 404
            else:
                raw = result if isinstance(result, bytes) else codec.encoded(result)
        except TimeoutError:
            status = 408
        except _InboxFull:
            status = 429
        except R2MeterError as exc:
            status = exc.status_code
        except EnrollmentConflict:
            status = 409
        except WorkerRefused:
            status = 403
        except KeyError:
            status = 404
        except (ValueError, TypeError, RecursionError, ArithmeticError):
            status = 400
        headers = [(b"content-type", b"application/json"), (b"cache-control", b"no-store")]
        if status == 200 and scope["method"] == "GET" and scope["path"] == "/v2/software":
            etag = f'"{result["policy_epoch"]}-{bytes_sha256hex(raw)[:16]}"'.encode()
            headers.append((b"etag", etag))
            if any(tag.strip() in (etag, b"*") for key, value in scope.get("headers", ())
                   if key.lower() == b"if-none-match" for tag in value.split(b",")):
                status, raw = 304, b""
        if retry:
            headers.append((b"retry-after", str(retry).encode()))
        await send(dict(type="http.response.start", status=status, headers=headers))
        await send(dict(type="http.response.body", body=raw))


_RELAY_CONFIG_REQUIRED = frozenset(("db_path", "controller_public_key", "bindings"))
_RELAY_CONFIG_OPTIONAL = frozenset(("account_links", "worker_keys"))
_RELAY_CONFIG_KEYS = _RELAY_CONFIG_REQUIRED | _RELAY_CONFIG_OPTIONAL
_LEGACY_RELAY_ENV_VARS = ("PQ_CONTROLLER_PUBLIC_KEY_HEX", "PQ_RELAY_PORT")
_RELAY_CONFIG_MAX_BYTES = 1 << 20
_DEPLOYED_RELAY_STATE_DIR = Path("/var/lib/prismaquant/relay")
_HEX_64 = re.compile(r"[0-9a-fA-F]{64}")
_WORKER_KEY_ID = re.compile(r"wk-[0-9a-f]{32}")
_RELAY_ACCOUNT_MODES = frozenset(("BOINC_WEAK_KEY", "SCIENCE_UNITED"))
_IPV4_MAPPED_V6 = ip_network("::ffff:0:0/96")


def _reject_legacy_relay_env(environ=None):
    env = os.environ if environ is None else environ
    present = sorted(name for name in _LEGACY_RELAY_ENV_VARS if name in env)
    if present:
        raise ValueError(
            f"unsupported legacy relay environment variable(s): {', '.join(present)}; "
            "configure controller_public_key in PQ_RELAY_CONFIG JSON and pass CLI --port"
        )


def _validated_forwarded_allow_ips(raw=None, *, environ=None):
    """Validate FORWARDED_ALLOW_IPS fail-closed without auto-widening.

    When unset, defaults to '127.0.0.1'. Accepts comma-separated exact IPv4/IPv6 host
    addresses and explicit bounded CIDRs (parsed with strict=True to reject host bits
    and normalized to canonical prefix notation, including bounded multi-host CIDRs).
    Refuses '*', catch-all CIDRs (0.0.0.0/0, ::/0, ranges covering all of
    ::ffff:0:0/96) both individually and in aggregate across multiple entries, unspecified
    host addresses (0.0.0.0, ::), non-canonical CIDRs with host bits set, empty entries,
    scoped IPv6 addresses, and hostnames.
    Parsing bounds header-trust configuration only; network topology must be verified separately.
    """
    env = os.environ if environ is None else environ
    if raw is None:
        if "FORWARDED_ALLOW_IPS" not in env:
            return "127.0.0.1"
        raw = env["FORWARDED_ALLOW_IPS"]
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("FORWARDED_ALLOW_IPS must be unset (defaults to 127.0.0.1) or a non-empty list of IPs/CIDRs")
    validated = []
    v4_nets, v6_nets = [], []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            raise ValueError("FORWARDED_ALLOW_IPS contains an empty entry")
        if token == "*":
            raise ValueError(
                "FORWARDED_ALLOW_IPS='*' is refused (unbounded proxy trust); "
                "pin exact proxy IP(s) (e.g. 172.31.254.1 or 127.0.0.1) or an explicit bounded canonical CIDR"
            )
        if "%" in token:
            raise ValueError(f"FORWARDED_ALLOW_IPS refuses scoped address {token!r}")
        if "/" in token:
            try:
                net = ip_network(token, strict=True)
            except ValueError as exc:
                raise ValueError(
                    f"invalid or non-canonical CIDR in FORWARDED_ALLOW_IPS: {token!r}; "
                    "use an exact host IP or a canonical CIDR with zero host bits"
                ) from exc
            if net.prefixlen == 0 or (net.version == 6 and _IPV4_MAPPED_V6.subnet_of(net)):
                raise ValueError(
                    f"FORWARDED_ALLOW_IPS refuses unbounded CIDR {token!r}; "
                    "pin exact proxy IP(s) or an explicit bounded canonical CIDR"
                )
            if net.num_addresses == 1 and net.network_address.is_unspecified:
                raise ValueError(f"FORWARDED_ALLOW_IPS refuses unspecified address {token!r}")
            (v4_nets if net.version == 4 else v6_nets).append(net)
            normalized = str(net.network_address) if net.num_addresses == 1 else str(net)
        else:
            try:
                addr = ip_address(token)
            except ValueError as exc:
                raise ValueError(f"invalid IP in FORWARDED_ALLOW_IPS: {token!r}") from exc
            if addr.is_unspecified:
                raise ValueError(f"FORWARDED_ALLOW_IPS refuses unspecified address {token!r}")
            net = ip_network((addr, addr.max_prefixlen), strict=True)
            (v4_nets if addr.version == 4 else v6_nets).append(net)
            normalized = str(addr)
        if normalized not in validated:
            validated.append(normalized)
    if v4_nets and any(net.prefixlen == 0 for net in collapse_addresses(v4_nets)):
        raise ValueError(
            "FORWARDED_ALLOW_IPS combined IPv4 entries cover unbounded 0.0.0.0/0; "
            "pin exact proxy IP(s) or explicit bounded canonical CIDRs"
        )
    if v6_nets and any(net.prefixlen == 0 or _IPV4_MAPPED_V6.subnet_of(net) for net in collapse_addresses(v6_nets)):
        raise ValueError(
            "FORWARDED_ALLOW_IPS combined IPv6 entries cover an unbounded address space; "
            "pin exact proxy IP(s) or explicit bounded canonical CIDRs"
        )
    return ",".join(validated)


def _read_bounded_regular_file(path_str, max_bytes):
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path_str, flags)
    try:
        st = os.fstat(fd)
        check.require(stat.S_ISREG(st.st_mode), "PQ_RELAY_CONFIG must reference a regular file")
        check.require(st.st_size <= max_bytes, "PQ_RELAY_CONFIG exceeds maximum size")
        chunks = []
        total = 0
        while True:
            chunk = os.read(fd, max_bytes + 1 - total)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            check.require(total <= max_bytes, "PQ_RELAY_CONFIG exceeds maximum size")
        return b"".join(chunks)
    finally:
        os.close(fd)


def _validated_worker_keys(raw_worker_keys, controller_key, *, hex_values=False) -> dict[str, bytes]:
    check.require(type(raw_worker_keys) is dict and raw_worker_keys, "worker_keys must be a non-empty object")
    workers = {}
    for wid, pub in raw_worker_keys.items():
        check.string(wid, where="worker key id", pattern=_WORKER_KEY_ID)
        if hex_values:
            pub = bytes.fromhex(check.string(pub, where="worker public key", pattern=_HEX_64))
        check.require(type(pub) is bytes, "worker public key must be bytes")
        wire.check_ed25519_public_key(pub)
        check.require(wire.worker_key_id_from_public_key(pub) == wid, "wrong worker key id")
        check.require(pub != controller_key, "controller key cannot be a worker key")
        workers[wid] = pub
    return workers


def _load_relay_config(environ=None, *, state_dir=None):
    """Load and strictly validate PQ_RELAY_CONFIG JSON for deployed process startup."""
    env = os.environ if environ is None else environ
    _reject_legacy_relay_env(env)
    _validated_forwarded_allow_ips(environ=env)
    raw_path = env.get("PQ_RELAY_CONFIG")
    check.require(isinstance(raw_path, str) and bool(raw_path.strip()),
                  "PQ_RELAY_CONFIG must be set to a readable JSON config file")
    config = check.mapping(loads(_read_bounded_regular_file(raw_path, _RELAY_CONFIG_MAX_BYTES)),
                           where="relay config")
    keys = set(config)
    missing = sorted(_RELAY_CONFIG_REQUIRED - keys)
    extra = sorted(keys - _RELAY_CONFIG_KEYS)
    check.require(not missing and not extra,
                  f"relay config fields differ: missing={missing}, extra={extra}")
    db_path = check.string(config["db_path"], where="relay config db_path")
    check.require(db_path.strip() == db_path and db_path != ":memory:" and not db_path.startswith("file:"),
                  "relay config db_path must be a durable local file path")
    db_target = Path(db_path)
    check.require(db_target.is_absolute(), "relay config db_path must be an absolute path")
    check.require("storage_pool" not in db_target.parts and "storage_pool" not in db_target.resolve().parts,
                  "relay state must be local")
    state_root = Path(_DEPLOYED_RELAY_STATE_DIR if state_dir is None else state_dir)
    check.require(state_root.is_dir(), f"relay persistent state directory does not exist: {state_root}")
    resolved_root = state_root.resolve()
    resolved_db = db_target.resolve()
    check.require(resolved_db.is_relative_to(resolved_root) and resolved_db != resolved_root,
                  f"relay config db_path must resolve inside persistent state directory {resolved_root}")
    check.require(not resolved_db.is_dir(), "relay config db_path must not be a directory")
    check.require(resolved_db.parent.is_dir(), f"relay config db_path parent directory does not exist: {resolved_db.parent}")
    key_hex = check.string(config["controller_public_key"], where="controller_public_key", pattern=_HEX_64)
    controller_key = bytes.fromhex(key_hex)
    wire.check_ed25519_public_key(controller_key)
    raw_bindings = config["bindings"]
    check.require(type(raw_bindings) is list, "relay config bindings must be a list")
    bindings = tuple(wire.PublicCampaignBinding.parse(item) for item in raw_bindings)
    worker_keys = None
    if "worker_keys" in config:
        check.require(not bindings and "account_links" not in config,
                      "cannot combine worker_keys with bindings or account_links")
        worker_keys = _validated_worker_keys(config["worker_keys"], controller_key, hex_values=True)
    raw_links = config.get("account_links", ())
    if "account_links" in config:
        check.require(type(raw_links) is list, "relay config account_links must be a list")
    account_links = []
    for item in raw_links:
        check.require(type(item) is list and len(item) == 3,
                      "relay config account_links entries must be [mode, digest, worker_key_id]")
        mode, digest, worker_id = item
        check.require(isinstance(mode, str) and mode in _RELAY_ACCOUNT_MODES, "invalid account link mode")
        check.sha256(digest, where="account link digest")
        check.string(worker_id, where="account link worker_key_id", pattern=_WORKER_KEY_ID)
        account_links.append((mode, digest, worker_id))
    return str(resolved_db), controller_key, bindings, tuple(account_links), worker_keys


def create_relay_app(db_path=None, *, bindings=(), controller_keys=None, account_links=(), worker_keys=None,
                     clock=time.time, difficulty_bits=18, **limits):
    """Create a durable relay with public enrollment or static remote fleet keys.

    Omit db_path to load all keys and bindings from PQ_RELAY_CONFIG.
    The deployed database must stay in the persistent relay directory.
    """
    if db_path is None:
        check.require(bindings == () and controller_keys is None and account_links == () and worker_keys is None,
                      "cannot combine PQ_RELAY_CONFIG with explicit bindings, controller_keys, account_links "
                      "or worker_keys")
        db_path, controller_keys, bindings, account_links, worker_keys = _load_relay_config()
    check.require(str(db_path) != ":memory:", "relay needs a shared database file")
    limits.setdefault("rate_limiter", EdgeRateLimiter())
    limits.setdefault("controller_rate_limiter", EdgeRateLimiter())
    if worker_keys is not None:
        check.require(not bindings and not account_links, "cannot combine worker_keys with bindings or account_links")
        public = (controller_keys[wire.TrustClass.TRUSTED_REMOTE_FLEET]
                  if isinstance(controller_keys, dict) else controller_keys)
        validated_workers = _validated_worker_keys(worker_keys, public)
        return KeylessRelayV2(public, validated_workers, enrollment=None, db_path=db_path, clock=clock, **limits)
    public = (controller_keys[wire.TrustClass.PUBLIC_VOLUNTEER]
              if isinstance(controller_keys, dict) else controller_keys)
    registry = EnrollmentRegistry(db_path, bindings=bindings, account_links=account_links,
                                  difficulty_bits=difficulty_bits, clock=clock)
    try:
        app = KeylessRelayV2(public, {}, enrollment=registry, db_path=db_path, clock=clock, **limits)
    except Exception:
        registry.close()
        raise
    app._owns_registry = True
    return app


def main(argv=None):
    """Run pq-relay behind the local HTTPS proxy.

    PQ_RELAY_CONFIG requires db_path, controller_public_key and bindings.
    Public enrollment permits account_links. Static fleet worker_keys require
    empty bindings and no account_links. Set the listener with --host and --port.
    FORWARDED_ALLOW_IPS limits trusted proxies and defaults to 127.0.0.1.
    """
    import argparse

    parser = argparse.ArgumentParser(prog="pq-relay")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args(argv)
    check.integer(args.port, where="port", minimum=1, maximum=65535)
    _reject_legacy_relay_env()
    forwarded_allow_ips = _validated_forwarded_allow_ips()
    app = create_relay_app()
    try:
        import uvicorn
        uvicorn.run(app, host=args.host, port=args.port, lifespan="off",
                    proxy_headers=True, forwarded_allow_ips=forwarded_allow_ips)
    finally:
        app.close()


if __name__ == "__main__":
    main()
