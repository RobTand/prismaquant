"""Authenticated HTTP relay. Use TLS or a private tunnel off loopback."""

import base64
from contextlib import suppress
from dataclasses import asdict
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

from .dag_federated_protocol import (
    CanaryResult, CompletionReceipt, LeaseFailure, LeaseYield, WorkerProfile, check, check_transport, codec, envelope, loads,
    WorkerRefused, verify_signature,
)
from .digests import file_digest_sha256hex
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
