import asyncio
from contextlib import closing
import subprocess
from http.client import HTTPConnection, HTTPSConnection
import ssl
from unittest.mock import AsyncMock, Mock, patch
import json
from threading import Event, Thread
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from prismaquant import dag_federated_local_staging as staging
from prismaquant.dag_federated_r2_meter import R2MeterError, R2MeteredTokenMint, R2SpendCeilingConfig
from prismaquant.digests import bytes_sha256hex
from prismaquant.pq_worker_sandbox import OriginRedirectPolicy

MINT = R2MeteredTokenMint(bytes(range(32)))
LEASE = SimpleNamespace(upload_token_id="1" * 32, campaign_id="campaign", cell_id="cell")
DATA = b"abc"
UPLOAD = SimpleNamespace(rate_label="URTQ1_KA2_MAAAA", byte_size=3, wire_sha256=bytes_sha256hex(DATA))


def token(size=3, identifier=LEASE.upload_token_id):
    return MINT.mint(upload_token_id=identifier, campaign_id=LEASE.campaign_id, cell_id=LEASE.cell_id,
                     rate_label=UPLOAD.rate_label, expected_byte_size=size, expires_utc_s=200)


def store_at(path, **limits):
    return staging.LocalStagingStore(path, MINT.public_key.hex(), R2SpendCeilingConfig(**limits), clock=lambda: 100)


@pytest.fixture
def live(tmp_path, request):
    limit = getattr(request, "param", 4)
    with closing(store_at(tmp_path, max_single_upload_bytes=limit, max_unreaped_staged_bytes=limit,
                          max_reads_per_object=4)) as store:
        with staging.LocalStagingHTTPServer(("127.0.0.1", 0), store, require_https=False) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()

            def transport(method, url, headers, body):
                conn = HTTPConnection(*server.server_address, timeout=5)
                target = urlsplit(url)
                conn.request(method, target.path + ("?" + target.query if target.query else ""), body, headers)
                return conn.getresponse()

            def request(method, path, status, auth="", body=None, **headers):
                headers.update({"Authorization": "Bearer " + auth} if auth else {})
                with transport(method, path, headers, body) as reply:
                    assert reply.status == status and reply.headers["Cache-Control"] == "no-store"
                    return reply.read(), reply.headers

            try:
                request.store = store
                yield request, OriginRedirectPolicy("https://control.test", "https://meter.test", transport=transport)
            finally:
                server.shutdown()
                thread.join()


def test_loopback(live):
    request, policy = live
    assert json.loads(request("GET", "/healthz", 200)[0]) == {"ok": True, "mode": "local_staging"}
    receipt = policy.upload(token(), LEASE, UPLOAD, DATA)
    key = receipt["object_key"]
    auth = MINT.authorize("GET", 200, key)
    assert request("GET", "/v2/object", 200, auth)[0] == DATA
    data, headers = request("GET", "/v2/object", 206, auth, Range="bytes=000000000000000001-000000000000000002")
    assert data == b"bc" and headers["Content-Range"] == "bytes 1-2/3"
    data, headers = request("HEAD", "/v2/object", 200, MINT.authorize("HEAD", 200, key))
    assert not data and headers["Content-Length"] == "3"
    request("GET", "/v2/object", 416, auth, Range="bytes=0-3")
    request("GET", "/v2/object", 429, auth)
    assert json.loads(request("GET", "/v2/list", 200, MINT.authorize("LIST", 200))[0]) == dict(keys=[key], cursor=None)
    assert policy.upload(token(), LEASE, UPLOAD, DATA) == receipt
    request("POST", "/v2/ack", 204, MINT.authorize("ACK", 200, key))
    assert request.store.db.execute("SELECT staged FROM meter").fetchone() == (0,)
    assert json.loads(request("POST", "/v2/reap", 200, MINT.authorize("REAP", 200))[0]) == []
    request("GET", "/v2/object", 404, auth)


@pytest.mark.parametrize("live", [16 << 20], indirect=True)
def test_loopback_large_sidecar_replay(live):
    request, _ = live
    body = bytes(16 << 20)
    auth = MINT.mint(**vars(LEASE), kind="sidecar", rate_label=UPLOAD.rate_label,
                     expected_byte_size=len(body), expires_utc_s=200)
    headers = {"X-PQ-Wire-SHA256": bytes_sha256hex(body)}
    receipt, _ = request("PUT", "/v2/upload", 200, auth, body, **headers)
    assert request("PUT", "/v2/upload", 200, auth, body, **headers)[0] == receipt
    request("PUT", "/v2/upload", 409, auth, b"x" * len(body), **headers)
    assert request.store.r2_put_calls == 1
    assert request.store._path(json.loads(receipt)["object_key"]).read_bytes() == body


def test_busy_upload_is_retryable(live):
    request, _ = live
    headers = {"X-PQ-Wire-SHA256": UPLOAD.wire_sha256}

    def chunks():
        yield DATA[:1]
        request("PUT", "/v2/upload", 503, token(), DATA, **headers)
        yield DATA[1:]

    key = put(request.store, data=chunks())
    assert json.loads(request("PUT", "/v2/upload", 200, token(), DATA, **headers)[0])["object_key"] == key
    assert request.store.r2_put_calls == 1


def test_list_limits_and_authenticated_collection(tmp_path, live):
    request, _ = live
    auth = MINT.authorize("LIST", 200)
    for query in ("limit=0", "limit=1001", "limit=", "limit=-1", "limit=1&limit=2", "cursor=a&cursor=b"):
        request("GET", "/v2/list?" + query, 400, auth)
    assert request.store.r2_calls["LIST"] == 0
    with closing(staging.LocalStagingStore(tmp_path / "other", MINT.public_key, clock=lambda: 100)) as store:
        first, second = put(store), put(store, 2)
        assert store.list_keys(limit=1) == dict(keys=[first], cursor=first)
        assert store.list_keys(first, 1) == dict(keys=[second], cursor=None)
        get = MINT.authorize("GET", 200, first)
        assert b"".join(store.access("GET", get)) == DATA
        with pytest.raises(R2MeterError) as error:
            store.access("ACK", get)
        assert error.value.status_code == 403
        store.ack(second)
        assert store.access("ACK", MINT.authorize("ACK", 200, first)) == [first]
        assert store.list_keys() == dict(keys=[second], cursor=None)
        assert store.db.execute("SELECT staged FROM meter").fetchone() == (3,)
        assert store.reap() == [second]


def test_default_local_limit_and_explicit_override(tmp_path):
    config = dict(staging_dir=str(tmp_path), controller_public_key=MINT.public_key.hex(), port=0,
                  require_https=False, reap_interval_s=0)
    with staging.configured_server(config) as server:
        assert server.store.config.max_single_upload_bytes == 268435456
    assert R2SpendCeilingConfig().max_single_upload_bytes == 104857600
    with staging.configured_server(config | dict(limits={"max_single_upload_bytes": 2})) as server:
        server.store.clock = lambda: 100
        with pytest.raises(R2MeterError) as error:
            put(server.store)
        assert error.value.status_code == 413 and not server.store.list_keys()["keys"]


def test_fail_closed(live):
    request, policy = live
    request("GET", "/v2/list", 403, token())
    request("GET", "/v2/list", 410, MINT.authorize("LIST", 100))
    headers = {"X-PQ-Wire-SHA256": UPLOAD.wire_sha256}
    request("PUT", "/v2/upload", 400, token(), DATA)
    request("PUT", "/v2/upload", 400, token(), b"ab", **headers)
    request("PUT", "/v2/upload", 400, token(), DATA, **headers, **{"Transfer-Encoding": "chunked", "Content-Length": "3"})
    request("PUT", "/v2/upload", 413, token(5), b"abcde", **headers)
    policy.upload(token(), LEASE, UPLOAD, DATA)
    request("PUT", "/v2/upload", 409, token(4), b"abcd", **headers)
    request("PUT", "/v2/upload", 429, token(3, "2" * 32), DATA, **headers)


@pytest.mark.parametrize("op", ["GET", "HEAD", "PUT", "LIST", "ACK", "REAP"])
def test_range_before_charge(live, op):
    request, policy = live
    key = policy.upload(token(), LEASE, UPLOAD, DATA)["object_key"]
    method, path = next(route for route, name in staging._ROUTES.items() if name == op)
    auth = token() if op == "PUT" else MINT.authorize(op, 200, "" if op in ("LIST", "REAP") else key)
    before = request.store.db.total_changes
    invalid = ["bytes=2-1", "bad", "bytes=0-9007199254740991", "bytes=0-00009007199254740992",
               "bytes=9007199254740992-9007199254740992", "bytes=0-" + "9" * 5000, "bytes=" + "9" * 5000 + "-1"]
    for value in invalid if op == "GET" else ["bytes=0-1"]:
        request(method, path, 416, auth, Range=value)
    assert request.store.db.total_changes == before


def test_range_safe_integer_boundary():
    assert staging._parse_range("bytes=9007199254740990-9007199254740991") == (9007199254740990, 9007199254740991)
    assert staging._parse_range("bytes=1-9007199254740991") == (1, 9007199254740991)
    with pytest.raises(R2MeterError) as error:
        staging._parse_range("bytes=0-9007199254740991")
    assert error.value.status_code == 416


def put(store, n=1, data=DATA):
    return store.put(token(3, str(n) * 32), data, content_length=3, wire_sha256=UPLOAD.wire_sha256)["object_key"]


def test_failed_streams(tmp_path):
    with closing(store_at(tmp_path, staging_ttl_s=1)) as store:
        for body in ([b"a", b"bd"], [b"abcd"], [b"a"], [DATA]):
            with pytest.raises(R2MeterError) as error:
                put(store, data=body)
            assert error.value.status_code == (409 if body == [DATA] else 400)
            assert not any(store.tmp.iterdir()) and not any(store.objects.iterdir())
        assert store.db.execute("SELECT uploaded, staged FROM meter").fetchone() == (9, 3)
        put(store, 2)
        store.clock = lambda: 101
        assert len(store.reap()) == 2 and store.db.execute("SELECT staged FROM meter").fetchone() == (0,)


def test_restart(tmp_path):
    with closing(store_at(tmp_path)) as store:
        with pytest.raises(BlockingIOError):
            store_at(tmp_path)
        def full(fd, mode):
            stream = open(fd, mode)
            stream.write = Mock(side_effect=OSError(28, "full"))
            return stream
        with patch.object(staging.os, "fdopen", full), pytest.raises(OSError, match="full"):
            put(store)
        assert not store._busy and not any(store.tmp.iterdir()) and not any(store.objects.iterdir())
        with patch.object(staging, "_sync_directory", side_effect=[None, OSError(28, "full")]) as sync, pytest.raises(OSError):
            put(store)
        assert [c.args[0] for c in sync.call_args_list] == [store.objects, store.tmp]
        assert not store._busy and not any(store.tmp.iterdir()) and not any(store.objects.iterdir())
        pending, = store.db.execute("SELECT key FROM uploads WHERE state='pending'").fetchone()
        store._path(pending).touch()
        store._path(put(store, 2)).unlink()
        (store.tmp / "stale").touch()
        key = put(store, 3)
    with closing(store_at(tmp_path)) as store:
        assert not any(store.tmp.iterdir()) and not store._path(pending).exists()
        assert store.db.execute("SELECT staged FROM meter").fetchone() == (6,)
        with pytest.raises(R2MeterError) as error:
            put(store, 2)
        assert error.value.status_code == 409 and put(store) == pending
        assert store.db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        for table in ("meter", "campaign_meter", "uploads"):
            for _, name, kind, *_ in store.db.execute(f"PRAGMA table_info({table})"):
                assert kind != "BLOB" and not store.db.execute(f"SELECT 1 FROM {table} WHERE typeof({name})='blob'").fetchone()
        with store.open_read(key) as (stream, *_):
            store.ack(key)
            assert stream.read() == DATA and not store.reap()
        assert store.reap() == [key]


def test_pages_and_paths(tmp_path):
    for name in ("root", "objects", ".tmp"):
        link = tmp_path / name
        link.symlink_to(tmp_path)
        with pytest.raises(ValueError):
            store_at(link if name == "root" else tmp_path)
        link.unlink()
    with closing(store_at(tmp_path)) as store:
        keys = [put(store, n) for n in (1, 2, 3)]
        page = store.list_keys(limit=2)
        assert page["keys"] == keys[:2] and store.list_keys(page["cursor"], 2) == dict(keys=keys[2:], cursor=None)
        for cursor in ("x" * 513, "é"):
            with pytest.raises(R2MeterError) as error:
                store.list_keys(cursor)
            assert error.value.status_code == 400


def test_asgi(tmp_path):
    async def call(auth, status, method="PUT", scheme="https", trust=False, duplicate=False, byte_range=None):
        messages = []
        receive = AsyncMock(side_effect=[dict(type="http.request", body=b"a", more_body=True),
                                         dict(type="http.request", body=b"bc") if status else dict(type="http.disconnect")])
        if method == "GET":
            receive = asyncio.Event().wait
        async def send(event):
            if method == "GET" and not status and event.get("body"):
                raise BrokenPipeError
            messages.append(event)
        headers = [(b"authorization", b"Bearer " + auth.encode()), (b"x-forwarded-proto", b"https"),
                   (b"content-length", b"3"), (b"x-pq-wire-sha256", UPLOAD.wire_sha256.encode())]
        if byte_range is not None:
            headers.append((b"range", byte_range.encode()))
        path = "/v2/upload" if method == "PUT" else "/v2/object"
        scope = dict(type="http", method=method, path=path, scheme=scheme, headers=headers + headers[:int(duplicate)])
        await staging.LocalStagingASGI(store, trust_proxy_https=trust)(scope, receive, send)
        if status in (400, 403):
            receive.assert_not_awaited()
        assert messages[0]["status"] == status if status else len(messages) == int(method == "GET")
        if status == 206:
            assert dict(messages[0]["headers"])[b"content-range"] == b"bytes 1-2/3"
        return b"".join(m["body"] for m in messages[1:])

    with closing(store_at(tmp_path)) as store:
        before = store.db.total_changes
        asyncio.run(call("unsigned", 403))
        asyncio.run(call(token(), 400, duplicate=True))
        asyncio.run(call(token(), 403, scheme="http"))
        assert store.db.total_changes == before
        asyncio.run(call(token(), None))
        assert not store._busy and not any(store.tmp.iterdir())
        key = json.loads(asyncio.run(call(token(), 200, scheme="http", trust=True)))["object_key"]
        auth = MINT.authorize("GET", 200, key)
        assert asyncio.run(call(auth, 200, "GET")) == DATA
        for value in ("bytes=000000000000000001-000000000000000002", "bytes=" + "0" * 5000 + "1-" + "0" * 5000 + "2"):
            assert asyncio.run(call(auth, 206, "GET", byte_range=value)) == b"bc"
        asyncio.run(call(auth, 416, "GET", byte_range="bytes=0-3"))
        asyncio.run(call(auth, None, "GET"))
        store.ack(key)
        assert not store._readers and store.reap() == [key]


def test_config(tmp_path):
    config = dict(staging_dir=str(tmp_path), controller_public_key=MINT.public_key.hex(), port=0)
    for extra in ({}, dict(trust_proxy_https=True, bind="0.0.0.0"), dict(tls_keyfile="k"), dict(unknown=1),
                  dict(require_https=False, max_connections=True), dict(require_https=False, timeout_s=0),
                  dict(require_https=False, reap_interval_s=-1)):
        with pytest.raises(ValueError), staging.configured_server(config | extra):
            pytest.fail()
    proxy = dict(trust_proxy_https=True, bind="0.0.0.0", tls_certfile="cert", tls_keyfile="key")
    with patch.object(ssl.SSLContext, "load_cert_chain"), pytest.raises(ValueError, match="loopback"), staging.configured_server(config | proxy):
        pytest.fail()
    with staging.configured_server(config | dict(trust_proxy_https=True)) as server:
        assert server.reaper.is_alive()
    fired = Event()
    with staging.configured_server(config | dict(require_https=False, reap_interval_s=.01)) as server:
        server.store.reap = fired.set
        assert fired.wait(2)
    assert not server.reaper.is_alive()


def test_tls(tmp_path):
    crt, pk = tmp_path / "cert", tmp_path / "key"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(pk), "-out", str(crt),
                    "-days", "1", "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1"], check=True, capture_output=True)
    config = dict(staging_dir=str(tmp_path), controller_public_key=MINT.public_key.hex(), port=0,
                  tls_certfile=str(crt), tls_keyfile=str(pk), max_connections=1, reap_interval_s=0)
    with staging.configured_server(config) as server:
        client = ssl.create_default_context(cafile=str(crt))
        for conn in (HTTPConnection(*server.server_address, timeout=3), HTTPSConnection(*server.server_address, context=client, timeout=3)):
            Thread(target=server.handle_request).start()
            with closing(conn):
                conn.request("GET", "/healthz")
                if isinstance(conn, HTTPSConnection):
                    assert conn.getresponse().status == 200
                else:
                    with pytest.raises(ConnectionError):
                        conn.getresponse()
            assert server.slots.acquire(timeout=2)
            server.slots.release()
