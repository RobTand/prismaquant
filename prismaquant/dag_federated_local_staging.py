"""Serve metered staging from one local directory per process."""

import argparse
import asyncio
from contextlib import closing, contextmanager
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import logging
import os
from pathlib import Path
import re
import socket
import sqlite3
import ssl
import tempfile
from threading import BoundedSemaphore, Event, Thread
import time
from urllib.parse import parse_qsl, urlsplit

from . import dag_federated_protocol as wire
from .dag_federated_r2_meter import (
    R2MeterError, R2SpendCeilingConfig, R2StagingReaper, SQLiteReservationMeter, verify_r2_capability_token,
)
from .digests import IncrementalSha256, bytes_sha256hex
from .staged_manifest import open_regular, read_document

_CHUNK = 256 << 10
LOCAL_MAX_OBJECT_BYTES = 256 << 20
_ROUTES = {("PUT", "/v2/upload"): "PUT", ("GET", "/v2/object"): "GET", ("HEAD", "/v2/object"): "HEAD",
           ("GET", "/v2/list"): "LIST", ("POST", "/v2/ack"): "ACK", ("POST", "/v2/reap"): "REAP"}


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class LocalStagingStore(SQLiteReservationMeter):
    _busy_status = 503

    def __init__(self, staging_dir, controller_public_key, config=None, *, clock=time.time):
        root = Path(staging_dir)
        self.origin = root.resolve().as_uri()
        self.objects, self.tmp = root / "objects", root / ".tmp"
        for directory in (root, self.objects, self.tmp):
            if directory.is_symlink() or directory.exists() and not directory.is_dir():
                raise ValueError("invalid staging directory")
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._owner = (root / ".lock").open("a")
        try:
            fcntl.flock(self._owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if isinstance(controller_public_key, str):
                if not re.fullmatch("[0-9a-fA-F]{64}", controller_public_key):
                    raise ValueError("invalid controller public key")
                controller_public_key = bytes.fromhex(controller_public_key)
            super().__init__(config or R2SpendCeilingConfig(max_single_upload_bytes=LOCAL_MAX_OBJECT_BYTES), controller_public_key,
                             db_path=root / "meter.sqlite3", clock=clock)
            self.db.execute("PRAGMA journal_mode=WAL")
            for path in self.tmp.iterdir():
                if path.is_symlink() or path.is_file():
                    path.unlink(missing_ok=True)
                else:
                    raise ValueError("unexpected temporary entry")
            # A crash can leave a renamed file before the ready transaction.
            for key, in self.db.execute("SELECT key FROM uploads WHERE state='pending'"):
                self._path(key).unlink(missing_ok=True)
            active = self.db.execute("SELECT key,size FROM uploads WHERE state IN ('ready','acked')")
            for key, size in active.fetchall():
                if not self._path(key).is_file():
                    self._reclaim(key, size)
        except BaseException:
            if hasattr(self, "db"):
                self.db.close()
            self._owner.close()
            raise
        reaper = R2StagingReaper(self)
        self.ack, self.reap = reaper.ack, reaper.reap

    def close(self):
        super().close()
        self._owner.close()

    def _path(self, key):
        return self.objects / bytes_sha256hex(key.encode("ascii"))

    def _delete(self, key, size):
        self._path(key).unlink(missing_ok=True)
        _sync_directory(self.objects)
        self._reclaim(key, size)

    def put(self, token, body, *, content_length, wire_sha256):
        doc = verify_r2_capability_token(token, self.public_key, "PUT", now=self.clock())
        return self._put(doc, body, content_length, wire_sha256)

    def access(self, op, token):
        """Use the same signed controller capabilities as the HTTP service."""
        key = verify_r2_capability_token(token, self.public_key, op, now=self.clock())["object_key"]
        if op == "ACK":
            return self.acknowledge(key)
        if op != "GET":
            raise R2MeterError(403, "invalid collection operation")

        def chunks():
            with self.open_read(key) as (stream, *_):
                yield from iter(lambda: stream.read(_CHUNK), b"")

        return chunks()

    def acknowledge(self, key):
        self.ack(key)
        return self.reap(object_key=key)

    def _put(self, doc, body, content_length, wire_sha256):
        if type(content_length) is not int or not isinstance(wire_sha256, str) or not re.fullmatch("[0-9a-f]{64}", wire_sha256):
            raise R2MeterError(400, "invalid upload headers")

        def receive(out=None):
            size, digest = 0, IncrementalSha256()
            for chunk in (body,) if isinstance(body, bytes) else body:
                size += len(chunk)
                if size > content_length:
                    break
                digest.update(chunk)
                if out is not None:
                    out.write(chunk)
            return size == content_length and digest.hexdigest() == wire_sha256

        try:
            key, receipt = self._reserve("PUT", doc, digest=wire_sha256, length=content_length)
        except R2MeterError as exc:
            # Read bounded PUTs before closing HTTP/1.0 so the sender can read the refusal.
            if exc.status_code in (409, 503) and content_length <= self.config.max_single_upload_bytes:
                receive()
            raise
        if key is None:
            if not receive():
                raise R2MeterError(409, "conflicting upload")
            return receipt
        try:
            target = self._path(key)
            fd, name = tempfile.mkstemp(dir=self.tmp)
            cleanup = Path(name)
            try:
                with os.fdopen(fd, "wb") as out:
                    if not receive(out):
                        raise R2MeterError(400, "upload integrity failure")
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(name, target)
                cleanup = target
                _sync_directory(self.objects)
                _sync_directory(self.tmp)
                result = dict(object_key=key, byte_size=content_length, wire_sha256=wire_sha256, meter_receipt=receipt)
                with self._lock, self.db:
                    self.db.execute("BEGIN IMMEDIATE")
                    self.db.execute("UPDATE uploads SET state='ready',receipt=? WHERE key=?", (wire.codec.text(result), key))
            except BaseException:
                cleanup.unlink(missing_ok=True)
                raise
            return result
        finally:
            with self._lock:
                self._busy.remove(key)

    @contextmanager
    def open_read(self, key, range_bounds=None, *, op="GET"):
        self._reserve(op, key=key)
        # An unlinked open file still uses disk space. Keep its reservation.
        with self._lock:
            if key in self._busy:
                raise R2MeterError(503, "object being removed")
            self._readers[key] += 1
        try:
            with self._open(key, range_bounds) as result:
                yield result
        finally:
            with self._lock:
                self._readers[key] -= 1
                if not self._readers[key]:
                    del self._readers[key]

    @contextmanager
    def _open(self, key, range_bounds):
        try:
            stream = os.fdopen(open_regular(self._path(key).absolute()), "rb")
        except FileNotFoundError as exc:
            raise R2MeterError(404, "missing object") from exc
        with stream:
            total = os.fstat(stream.fileno()).st_size
            if total > self.config.max_single_upload_bytes:
                raise R2MeterError(413, "object exceeds staging ceiling")
            start, end = (0, total - 1) if range_bounds is None else range_bounds
            if not 0 <= start <= end < total:
                raise R2MeterError(416, "invalid range")
            stream.seek(start)
            yield stream, start, end, total

    def list_keys(self, cursor=None, limit=1000):
        """Both stores return a null cursor on the last page."""
        if cursor is not None and (not isinstance(cursor, str) or not cursor.isascii() or len(cursor) > 512):
            raise R2MeterError(400, "invalid cursor")
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise R2MeterError(400, "invalid limit")
        self._reserve("LIST")
        with self._lock:
            keys = [row[0] for row in self.db.execute(
                "SELECT key FROM uploads WHERE state IN ('ready','acked') AND key>? ORDER BY key LIMIT ?",
                (cursor or "", limit + 1))]
        return dict(keys=keys[:limit], cursor=keys[limit - 1] if len(keys) > limit else None)


def _serve_staging(endpoint, method, path, query, fields, secure, body, start, write):
    store = endpoint.store

    def reply(status, value):
        data = wire.codec.encoded(value)
        start(status, {"Content-Type": "application/json", "Content-Length": str(len(data))})
        if method != "HEAD":
            write(data)

    try:
        headers = {}
        for name, value in fields:
            name = name.lower()
            if name in headers and name in ("authorization", "content-length", "x-forwarded-proto", "range", "x-pq-wire-sha256"):
                raise R2MeterError(400, "duplicate header")
            headers[name] = value
        if endpoint.require_https and not (secure or endpoint.trust_proxy_https and headers.get("x-forwarded-proto") == "https"):
            raise R2MeterError(403, "HTTPS required")
        if method == "GET" and path == "/healthz":
            return reply(200, dict(ok=True, mode="local_staging"))
        op = _ROUTES.get((method, path))
        if not op:
            raise R2MeterError(404, "unknown route")
        auth = headers.get("authorization", "")
        token = auth[7:] if auth.startswith("Bearer ") else ""
        doc = verify_r2_capability_token(token, store.public_key, op, now=store.clock())
        bounds = None
        if "range" in headers:
            match = re.fullmatch(r"bytes=([0-9]+)-([0-9]+)", headers["range"])
            if op != "GET" or not match:
                raise R2MeterError(416, "invalid range")
            a = match[1].lstrip("0") or "0"
            b = match[2].lstrip("0") or "0"
            if len(a) > 16 or len(b) > 16:
                raise R2MeterError(416, "invalid range")
            first, last = int(a), int(b)
            if first > last or last > wire.MAX_SAFE_INTEGER or last - first + 1 > wire.MAX_SAFE_INTEGER:
                raise R2MeterError(416, "invalid range")
            bounds = first, last
        if op == "PUT":
            length = headers.get("content-length", "")
            if "transfer-encoding" in headers or not re.fullmatch("[0-9]{1,16}", length):
                raise R2MeterError(400, "invalid framing")
            return reply(200, store._put(doc, body(int(length)), int(length), headers.get("x-pq-wire-sha256")))
        key = doc["object_key"]
        if op == "ACK":
            store.acknowledge(key)
            return start(204, {})
        if op == "REAP":
            return reply(200, store.reap())
        if op == "LIST":
            try:
                pairs = parse_qsl(query, keep_blank_values=True, max_num_fields=2)
            except ValueError as exc:
                raise R2MeterError(400, "invalid pagination") from exc
            args = dict(pairs)
            limit = args.get("limit", "1000")
            if len(args) != len(pairs) or args.keys() - {"limit", "cursor"} or not re.fullmatch("[0-9]{1,4}", limit):
                raise R2MeterError(400, "invalid pagination")
            return reply(200, store.list_keys(args.get("cursor"), int(limit)))
        with store.open_read(key, bounds, op=op) as (stream, first, last, total):
            left = last - first + 1
            meta = {"Content-Length": str(left), "Content-Type": "application/octet-stream", "Accept-Ranges": "bytes"}
            if bounds:
                meta["Content-Range"] = f"bytes {first}-{last}/{total}"
            start(206 if bounds else 200, meta)
            while method != "HEAD" and left:
                chunk = stream.read(min(_CHUNK, left))
                if not chunk:
                    raise OSError("short object")
                write(chunk)
                left -= len(chunk)
    except R2MeterError as exc:
        reply(exc.status_code, {"error": str(exc)})


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _body(self, left):
        while left:
            chunk = self.rfile.read(min(_CHUNK, left))
            if not chunk:
                break
            left -= len(chunk)
            yield chunk

    def _start(self, status, headers):
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()

    def _handle(self):
        url = urlsplit(self.path)
        _serve_staging(self.server, self.command, url.path, url.query, self.headers.items(),
               isinstance(self.connection, ssl.SSLSocket), self._body, self._start, self.wfile.write)

    do_GET = do_HEAD = do_PUT = do_POST = _handle


class LocalStagingHTTPServer(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True

    def __init__(self, address, store, *, require_https=True, trust_proxy_https=False,
                 max_connections=32, timeout_s=15, reap_interval_s=0, ssl_context=None):
        if type(require_https) is not bool or type(trust_proxy_https) is not bool:
            raise ValueError("HTTPS options must be boolean")
        self.store, self.require_https, self.trust_proxy_https = store, require_https, trust_proxy_https
        if require_https and not (ssl_context or trust_proxy_https):
            raise ValueError("HTTPS requires TLS or a trusted proxy")
        if trust_proxy_https and address[0] not in ("127.0.0.1", "::1"):
            raise ValueError("proxy requires a loopback listener")
        if type(max_connections) is not int or max_connections < 1:
            raise ValueError("invalid connection limit")
        for value in (timeout_s, reap_interval_s):
            if type(value) not in (int, float) or not 0 <= value < float("inf"):
                raise ValueError("invalid server interval")
        if not timeout_s:
            raise ValueError("invalid timeout")
        if ":" in address[0]:
            self.address_family = socket.AF_INET6
        self.slots = BoundedSemaphore(max_connections)
        self.timeout_s, self.context = timeout_s, ssl_context
        self.stop = Event()
        self.reaper = None
        super().__init__(address, _Handler)
        if reap_interval_s > 0:
            self.reaper = Thread(target=self._periodic, args=(reap_interval_s,), daemon=True)
            self.reaper.start()

    def _periodic(self, interval):
        while not self.stop.wait(interval):
            try:
                self.store.reap()
            except (OSError, sqlite3.Error):
                logging.exception("staging cleanup failed")

    def server_close(self):
        self.stop.set()
        if self.reaper:
            self.reaper.join()
        super().server_close()

    def process_request(self, request, client_address):
        if not self.slots.acquire(False):
            return self.shutdown_request(request)
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            try:
                request.settimeout(self.timeout_s)
                if self.context:
                    request = self.context.wrap_socket(request, server_side=True)
            except (OSError, ValueError):
                self.shutdown_request(request)
                return
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class LocalStagingASGI:
    def __init__(self, store, *, require_https=True, trust_proxy_https=False):
        if type(require_https) is not bool or type(trust_proxy_https) is not bool:
            raise ValueError("HTTPS options must be boolean")
        self.store, self.require_https, self.trust_proxy_https = store, require_https, trust_proxy_https

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            raise ValueError("HTTP only")
        loop = asyncio.get_running_loop()

        def wait(coro):
            future = asyncio.run_coroutine_threadsafe(coro, loop)
            try:
                return future.result(timeout=30)
            finally:
                future.cancel()

        def body(length):
            while True:
                event = wait(receive())
                if event["type"] != "http.request":
                    raise ConnectionError("client disconnected")
                yield event.get("body", b"")
                if not event.get("more_body"):
                    return

        def start(status, headers):
            fields = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
            fields.append((b"cache-control", b"no-store"))
            wait(send(dict(type="http.response.start", status=status, headers=fields)))

        async def disconnected():
            while (await receive())["type"] != "http.disconnect":
                await asyncio.sleep(0)

        monitor = asyncio.create_task(disconnected()) if scope["method"] == "GET" else None

        async def emit(data, more):
            if monitor and monitor.done():
                raise ConnectionError("client disconnected")
            await send(dict(type="http.response.body", body=data, more_body=more))

        def write(data):
            wait(emit(data, True))

        fields = [(k.decode("latin1"), v.decode("latin1")) for k, v in scope["headers"]]
        try:
            await asyncio.to_thread(_serve_staging, self, scope["method"], scope["path"],
                                    scope.get("query_string", b"").decode("latin1"), fields,
                                    scope.get("scheme") == "https", body, start, write)
            await emit(b"", False)
        except ConnectionError:
            return
        finally:
            if monitor:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)


@contextmanager
def configured_server(options):
    """Open one CLI listener. Set reap_interval_s to zero for external cleanup."""
    allowed = {"staging_dir", "controller_public_key", "bind", "port", "limits", "require_https",
               "trust_proxy_https", "tls_certfile", "tls_keyfile", "max_connections", "timeout_s", "reap_interval_s"}
    if not isinstance(options, dict) or options.keys() - allowed:
        raise ValueError("invalid staging config")
    options = options.copy()
    root, public = options.pop("staging_dir", None), options.pop("controller_public_key", None)
    host, port = options.pop("bind", "127.0.0.1"), options.pop("port", 8444)
    if not all(isinstance(v, str) and v for v in (root, public, host)) or type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("invalid staging path, key or address")
    try:
        limits = R2SpendCeilingConfig(**({"max_single_upload_bytes": LOCAL_MAX_OBJECT_BYTES} | options.pop("limits", {})))
    except TypeError as exc:
        raise ValueError("invalid limits") from exc
    if "tls_certfile" in options or "tls_keyfile" in options:
        cert, key = options.pop("tls_certfile", None), options.pop("tls_keyfile", None)
        if not all(isinstance(v, str) and v for v in (cert, key)):
            raise ValueError("TLS requires a certificate and key")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert, key)
        options["ssl_context"] = context
    options.setdefault("reap_interval_s", 60)
    with closing(LocalStagingStore(root, public, limits)) as store:
        with LocalStagingHTTPServer((host, port), store, **options) as server:
            yield server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=os.getenv("PQ_STAGING_CONFIG"))
    args = parser.parse_args(argv)
    if not args.config:
        parser.error("set --config or PQ_STAGING_CONFIG")
    with configured_server(wire.loads(read_document(args.config.absolute(), 1 << 20)[0])) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
