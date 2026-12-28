"""Authenticated HTTP relay. Use TLS or a private tunnel off loopback."""

import asyncio
import base64
from contextlib import suppress
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import os
from pathlib import Path
import re
import socket
import sqlite3
from threading import BoundedSemaphore, Lock
import ssl
import time

from . import dag_federated_protocol as wire
from .dag_federated_enrollment import EdgeRateLimiter, EnrollmentRegistry, EnrollmentRequest, client_address
from .dag_federated_r2_meter import R2MeterError, verify_r2_capability_token
from .dag_federated_protocol import (
    CanaryResult, CompletionReceipt, LeaseFailure, LeaseYield, WorkerProfile, check, check_transport, codec, envelope, loads,
    WorkerRefused, verify_signature,
)
from .digests import file_digest_sha256hex, text_sha256hex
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


RELAY_POLL_TYPE = "application/vnd.prismaquant.relay-poll.v2+json"
RELAY_LEASE_TYPE = "application/vnd.prismaquant.relay-lease-read.v2+json"
_PUBLISHED = dict(manifest=wire.WorkManifestV2, offer=wire.BoincWorkOfferRef,
                  lease=wire.LeaseTransitionRecord, status=wire.PublicCampaignStatusSnapshot)
_INBOX = {"start": wire.SupervisorStartRequest, "claim": wire.WorkerClaimEnvelope,
          "fail": wire.LeaseFailureReportV2, "yield": wire.LeaseYieldReport}
_ACTIVE = (wire.LeaseTransition.GRANT, wire.LeaseTransition.RENEW)
_SIDECARS = {wire.InputRole.GRAM_H13, wire.InputRole.GRAM_H2, wire.InputRole.PRIOR_H13, wire.InputRole.PRIOR_H2}
_MAX_METADATA = 16 * 1024


def _relay_metadata(doc):
    raw = codec.text(doc)
    check.require(len(raw) <= _MAX_METADATA and "/storage_pool" not in raw and "PRIVATE KEY" not in raw
                  and not re.search(r"(?i)base64|(?:^|[^a-z0-9])hf_[a-z0-9]{20,}", raw), "invalid relay metadata")
    return raw


class _InboxFull(Exception):
    pass


class KeylessRelayV2:
    """Mount this ASGI app at /v2 behind an HTTPS proxy. It never calls the controller.

    The controller posts signed records to /v2/controller/{manifest,offer,lease,status}.
    It signs {protocol,issued_utc_s,nonce,ack} with RELAY_POLL_TYPE and adds signature
    for POST /v2/controller/poll. Each ack is a message digest from an earlier poll.
    Workers post signed start, claim, yield or fail records. For POST /v2/lease they
    sign {protocol,issued_utc_s,nonce,worker_key_id,attempt_id} with RELAY_LEASE_TYPE.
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

    def _worker_key(self, worker, *, active=True):
        if self.enrollment:
            return self.enrollment.public_key(worker, active=active)
        return self.worker_public_keys.get(worker)

    def _verify(self, kind, doc):
        _relay_metadata(doc)
        cls = (_PUBLISHED if kind in _PUBLISHED else _INBOX)[kind]
        record = cls.parse(doc)
        public = (self.controller_public_key if kind in _PUBLISHED
                  else self._worker_key(record.worker_key_id))
        if kind == "lease" and not self._worker_key(record.worker_key_id, active=record.transition in _ACTIVE):
            raise WorkerRefused("unknown worker")
        if not public or not record.authentic(public):
            raise WorkerRefused("invalid signature")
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

    def push(self, kind, doc):
        """Cache controller records. A delayed push cannot undo a cancellation."""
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
        record = deepcopy(self._verified(kind, row[0]))
        if kind == "status":
            self._fresh(record)
        return record

    def _prune(self, db):
        db.execute("DELETE FROM inbox WHERE acked_at<=?", (int(self.clock()) - self.tombstone_ttl_s,))

    def _queue(self, kind, doc, worker=None):
        with self._lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            return self._enqueue(self.db, kind, doc, worker)

    def _enqueue(self, db, kind, doc, worker):
        raw = _relay_metadata(doc)
        digest = codec.sha256(doc)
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
        enrollment = kind in ("register", "consent")
        total, pending = db.execute(
            "SELECT count(*),count(*) FILTER (WHERE worker IS ?) FROM inbox WHERE doc IS NOT NULL "
            "AND (kind IN ('register','consent')) = ?", (worker, enrollment)).fetchone()
        cap = self.max_pending_proposals if worker is None else self.max_pending_per_worker
        if total >= (self.max_pending_enrollments if enrollment else self.max_pending_total) or pending >= cap:
            raise _InboxFull
        db.execute("INSERT INTO inbox(id,kind,doc,worker) VALUES (?,?,?,?)", (digest, kind, raw, worker))
        return digest

    def submit(self, kind, doc):
        check.require(kind in _INBOX, "unknown worker message")
        record = self._verify(kind, doc)
        if kind == "start" and self.enrollment:
            manifest = self.read("manifest", record.manifest_sha256)
            offer = self.read("offer", record.offer_id)
            if not manifest or not offer:
                raise WorkerRefused("unknown campaign or offer")
            wire._require_offer(offer, record.offer_id, manifest, self.controller_public_key)
            self.enrollment.require_start(record, manifest.binding)
        result = dict(id=self._queue(kind, doc, record.worker_key_id))
        if kind == "start":
            with self._lock:
                row = self.db.execute("SELECT doc,tokens FROM published WHERE worker=? AND offer=? ORDER BY rowid DESC LIMIT 1",
                                      (record.worker_key_id, record.offer_id)).fetchone()
            lease = self._verified("lease", row[0]) if row else None
            if lease and lease.manifest_sha256 == record.manifest_sha256:
                check.require(lease.worker_key_id == record.worker_key_id and lease.boinc_offer_id_or_none == record.offer_id,
                              "wrong lease recipient")
                if self.enrollment:
                    check.require(lease.trust_class == wire.TrustClass.PUBLIC_VOLUNTEER
                                  and lease.campaign_id == manifest.binding.campaign_id and lease.cell_id == manifest.cell_id
                                  and lease.expected_rate_bytes_map == manifest.expected_rate_bytes_map,
                                  "lease differs from public campaign")
                result["lease"] = asdict(lease)
                if row[1] is not None and lease.transition in _ACTIVE and self._verified_tokens(*row) > self.clock():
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
            rows = self.db.execute("SELECT id,kind,doc FROM inbox WHERE doc IS NOT NULL "
                                   "ORDER BY (kind = 'proposal') ASC, (kind IN ('register','consent')) ASC, "
                                   "seq ASC LIMIT 64")
            return [dict(id=digest, kind=kind, record=loads(raw)) for digest, kind, raw in rows]

    def dispatch(self, method, path, doc=None, client_bucket="local"):
        if method == "GET":
            match = re.fullmatch(r"/v2/(manifest|offer|status)/([A-Za-z0-9_.-]{1,128})", path)
            if match:
                record = self.read(*match.groups())
                return asdict(record) if record else None
        if method != "POST":
            raise KeyError(path)
        check.mapping(doc, where="metadata")
        if path.startswith("/v2/enroll/"):
            if not self.enrollment:
                raise KeyError(path)
            if path == "/v2/enroll/challenge":
                check.require(not doc, "expected empty challenge request")
                return asdict(self.enrollment.challenge(client_bucket))
            kind = path.removeprefix("/v2/enroll/")
            cls = {"register": EnrollmentRequest, "consent": wire.VolunteerCampaignConsent}[kind]
            record = cls.parse(doc)

            def enqueue(worker):
                if self._shared_registry:
                    self._enqueue(self.enrollment.db, kind, doc, worker)
                else:
                    self._queue(kind, doc, worker)

            worker = self.enrollment.register(record, client_bucket, enqueue=enqueue)
            return dict(id=record.sha256, worker_key_id=worker)
        if path == "/v2/controller/poll":
            return self.poll(doc)
        if path.startswith("/v2/controller/"):
            return dict(ref=self.push(path.removeprefix("/v2/controller/"), doc))
        if path == "/v2/proposal":
            return dict(id=self.propose(doc))
        if path == "/v2/lease":
            worker = check.string(doc.get("worker_key_id"), where="worker")
            self._signed_request(doc, RELAY_LEASE_TYPE, self._worker_key(worker),
                                 ("worker_key_id", "attempt_id"))
            record = self.read("lease", check.string(doc["attempt_id"], where="attempt"))
            return asdict(record) if record and record.worker_key_id == worker else None
        if path.startswith("/v2/"):
            return self.submit(path[4:], doc)
        raise KeyError(path)

    async def __call__(self, scope, receive, send):
        """ASGI HTTP handler. Read only bounded JSON metadata. Serve no v1 blob routes."""
        if scope["type"] != "http":
            raise ValueError("HTTP required")
        status, raw, retry = 200, b"", 0
        try:
            if scope["scheme"] != "https":
                raise WorkerRefused("HTTPS required")
            client = ()
            limiter = self.controller_rate_limiter if scope["path"].startswith("/v2/controller/") else self.rate_limiter
            if limiter or (self.enrollment and scope["path"].startswith("/v2/enroll/")):
                ip, asn = client_address(scope, limiter and limiter.trust_proxy_headers)
                if limiter:
                    retry = limiter.retry_after(ip, asn)
                    if retry:
                        raise _InboxFull
                client = (str(ip),)
            doc = None
            if scope["method"] == "POST":
                headers = scope["headers"]
                sizes = [v for k, v in headers if k == b"content-length"]
                types = [v.split(b";")[0].lower() for k, v in headers if k == b"content-type"]
                check.require(types == [b"application/json"] and len(sizes) == 1
                              and re.fullmatch(rb"[0-9]{1,5}", sizes[0]) and int(sizes[0]) <= _MAX_METADATA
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
                result = await asyncio.to_thread(self.dispatch, scope["method"], scope["path"], doc, *client)
            if result is None:
                status = 404
            else:
                raw = codec.encoded(result)
        except TimeoutError:
            status = 408
        except _InboxFull:
            status = 429
        except WorkerRefused:
            status = 403
        except KeyError:
            status = 404
        except (ValueError, TypeError, RecursionError, ArithmeticError):
            status = 400
        headers = [(b"content-type", b"application/json"), (b"cache-control", b"no-store")]
        if retry:
            headers.append((b"retry-after", str(retry).encode()))
        await send(dict(type="http.response.start", status=status, headers=headers))
        await send(dict(type="http.response.body", body=raw))
