"""Check the relay image inputs and the boundary between coordination and staging."""

import asyncio
from contextlib import ExitStack, closing
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import ssl
import subprocess
import sys
from threading import Thread
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from prismaquant import dag_federated_relay as relay_module
from prismaquant.dag_federated_enrollment import EnrollmentRegistry
from prismaquant.dag_federated_local_staging import configured_server
from prismaquant.dag_federated_r2_meter import R2MeteredTokenMint
from prismaquant.dag_federated_relay import (
    ControllerContract, ControllerTime, KeylessRelayV2, _validated_forwarded_allow_ips, create_relay_app, main, wire,
)
from prismaquant.federated_relay_transport import StagingClient
from prismaquant.pq_worker_sandbox import OriginRedirectPolicy


def test_dockerfile_relay_copy_manifest_and_compose_contract(tmp_path):
    root = Path(__file__).resolve().parents[1]
    pkg = tmp_path / "pkg"
    (pkg / "prismaquant").mkdir(parents=True)
    dockerfile = (root / "docker/Dockerfile.pq-relay").read_text().replace("\\\n", " ")
    copied = 0
    for line in dockerfile.splitlines():
        if line.startswith("COPY "):
            parts = line.split()
            assert parts[-1] == "./lib/python3.12/site-packages/prismaquant/"
            for source in parts[1:-1]:
                assert Path(source).parent == Path("prismaquant") and source.endswith(".py")
                shutil.copyfile(root / source, pkg / source)
                copied += 1
    assert copied > 0
    assert "install -d -o 65532 -g 65532 /var/lib/prismaquant/relay" in dockerfile
    assert "USER 65532:65532" in dockerfile
    assert "PQ_RELAY_CONFIG=/run/secrets/pq-relay.json" in dockerfile
    assert 'VOLUME ["/var/lib/prismaquant/relay"]' in dockerfile
    assert '"--host", "0.0.0.0", "--port", "8443"' in dockerfile
    subprocess.run([sys.executable, "-I", "-c", """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import prismaquant.dag_federated_relay as r
assert Path(r.__file__) == Path(sys.argv[1]) / 'prismaquant/dag_federated_relay.py'
assert callable(r.create_relay_app) and callable(r.main)
""", str(pkg)], check=True)

    compose = yaml.safe_load((root / "deploy/relay/compose.yml").read_text())
    relay = compose["services"]["relay"]
    assert relay["ports"] == ["127.0.0.1:8443:8443"]
    assert relay["user"] == "65532:65532" and relay["read_only"] is True
    assert relay["tmpfs"] == ["/tmp"]
    assert relay["cap_drop"] == ["ALL"]
    assert relay["security_opt"] == ["no-new-privileges"]
    assert relay["environment"]["FORWARDED_ALLOW_IPS"] == "172.31.254.1"
    assert "${PQ_RELAY_CONFIG:-/etc/prismaquant/pq-relay.json}:/run/secrets/pq-relay.json:ro" in relay["volumes"]
    assert "state:/var/lib/prismaquant/relay" in relay["volumes"]
    assert compose["volumes"]["state"]["name"] == "pq-relay-state"
    assert compose["networks"]["default"]["ipam"]["config"] == [
        dict(subnet="172.31.254.0/29", gateway="172.31.254.1")]


def _write_cfg(path, doc):
    path.write_text(json.dumps(doc))
    return path


@pytest.fixture
def golden():
    root = Path(__file__).resolve().parents[1]
    return json.loads((root / "tests/dag_fixtures/dag_federated_v2_golden.json").read_text())


def test_relay_config_valid_and_programmatic_compatibility(tmp_path, monkeypatch, golden):
    binding = golden["manifest"]["binding"]
    mint = R2MeteredTokenMint(secrets.token_bytes(32))
    state_dir = tmp_path / "persistent-relay"
    state_dir.mkdir()
    monkeypatch.setattr(relay_module, "_DEPLOYED_RELAY_STATE_DIR", state_dir)
    db_file = state_dir / "relay.db"
    worker_id = "wk-" + "a" * 32
    link = ["BOINC_WEAK_KEY", "1" * 64, worker_id]
    cfg = _write_cfg(tmp_path / "pq-relay.json", dict(
        db_path=str(db_file),
        controller_public_key=mint.public_key.hex().upper(),
        bindings=[binding],
        account_links=[link],
    ))
    for name in ("PQ_CONTROLLER_PUBLIC_KEY_HEX", "PQ_RELAY_PORT", "FORWARDED_ALLOW_IPS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PQ_RELAY_CONFIG", str(cfg))
    now = 1800000000
    with closing(create_relay_app(clock=lambda: now, difficulty_bits=12)) as app:
        assert app.controller_public_key == mint.public_key
        assert binding["campaign_id"] in app.enrollment.bindings
        assert tuple(link) in app.enrollment.account_links
        assert app.enrollment.bits == 12
        assert db_file.is_file()

    # Empty bindings and omitted account_links remain valid; lowercase hex remains compatible.
    cfg_min = _write_cfg(tmp_path / "pq-relay-min.json", dict(
        db_path=str(state_dir / "relay2.db"),
        controller_public_key=mint.public_key.hex(),
        bindings=[],
    ))
    monkeypatch.setenv("PQ_RELAY_CONFIG", str(cfg_min))
    with closing(create_relay_app()) as app:
        assert app.enrollment.bindings == {} and app.enrollment.account_links == frozenset()

    # Programmatic and unit-test in-memory APIs remain supported without breaking deployment rules.
    with closing(EnrollmentRegistry(":memory:")) as reg, closing(KeylessRelayV2(mint.public_key, {}, db_path=":memory:")) as mem:
        assert reg.path == ":memory:" and mem.controller_public_key == mint.public_key
    monkeypatch.delenv("PQ_RELAY_CONFIG", raising=False)
    with closing(create_relay_app(tmp_path / "prog.db", controller_keys=mint.public_key)) as app:
        assert app.controller_public_key == mint.public_key
    with pytest.raises(ValueError, match="shared database file"):
        create_relay_app(":memory:", controller_keys=mint.public_key)


def _relay_request(app, method, path, status=200, scheme="https", body=b"{}"):
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    scope = dict(type="http", method=method, path=path, scheme=scheme, headers=headers, client=("192.0.2.1", 1))
    receive, send = AsyncMock(return_value=dict(type="http.request", body=body)), AsyncMock()
    asyncio.run(app(scope, receive, send))
    head, reply = send.await_args_list
    assert head.args[0]["status"] == status
    return reply.args[0]["body"]


@pytest.fixture
def fleet_config(tmp_path, monkeypatch, golden):
    cfg, db = tmp_path / "pq-relay.json", tmp_path / "relay.db"
    public, worker = (bytes.fromhex(golden["public_keys"][name]) for name in ("controller", "worker"))
    wid = golden["supervisor_start"]["worker_key_id"]
    base = dict(db_path=str(db), controller_public_key=public.hex(), bindings=[], worker_keys={wid: worker.hex().upper()})
    _write_cfg(cfg, base)
    for name in ("PQ_CONTROLLER_PUBLIC_KEY_HEX", "PQ_RELAY_PORT", "FORWARDED_ALLOW_IPS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(relay_module, "_DEPLOYED_RELAY_STATE_DIR", tmp_path)
    monkeypatch.setenv("PQ_RELAY_CONFIG", str(cfg))
    return SimpleNamespace(cfg=cfg, db=db, public=public, worker=worker, wid=wid, base=base)


def test_static_fleet_relay_config_and_direct_start(fleet_config, golden):
    workers = {fleet_config.wid: fleet_config.worker}
    with pytest.raises(ValueError, match="cannot combine"):
        create_relay_app(worker_keys=workers)
    remote = wire.TrustClass.TRUSTED_REMOTE_FLEET
    with closing(create_relay_app(clock=lambda: golden["lease_grant"]["issued_utc_s"])) as app:
        assert isinstance(app, KeylessRelayV2) and app.enrollment is None and app._owns_registry is False
        assert app.worker_public_keys == workers and app.controller_public_key == fleet_config.public
        assert app.rate_limiter and app.controller_rate_limiter and app.rate_limiter is not app.controller_rate_limiter
        for path in ("/v2/enroll", "/v2/enroll/challenge"):
            _relay_request(app, "POST", path, 404)
        request = golden["supervisor_start"]
        offer = dict(offer=golden["boinc_offer"], manifest=golden["manifest"])
        assert app.push("offer", offer) == request["offer_id"]
        start = dict(request=request, consent=golden["consent"], capability=golden["capability"])
        assert app.submit("start", start) == {"id": wire.codec.sha256(request)}
        grant = replace(wire.LeaseTransitionRecord.parse(golden["lease_grant"]), trust_class=remote,
                        boinc_offer_id_or_none=None, binding_mode="DIRECT").signed(bytes(range(32)))
        app.push("grant", asdict(grant))
        assert app.submit("start", start)["lease"] == asdict(grant)
    with closing(create_relay_app(fleet_config.db, controller_keys={remote: fleet_config.public}, worker_keys=workers)) as app:
        assert app.enrollment is None and app._owns_registry is False and app.worker_public_keys == workers
        assert app.read("lease", grant.attempt_id) == grant


def test_static_fleet_relay_rejects_invalid_keys_and_enrollment(fleet_config, golden):
    db, public = fleet_config.db, fleet_config.public
    wid, worker = fleet_config.wid, fleet_config.worker
    link = ["BOINC_WEAK_KEY", "1" * 64, wid]
    binding = golden["manifest"]["binding"]
    for change in (dict(worker_keys={}), dict(worker_keys=None), dict(worker_keys=[]),
                   dict(worker_keys={"bad": worker.hex()}), dict(worker_keys={wid: "z" * 64}),
                   dict(worker_keys={wid: 12}), dict(worker_keys={wid: "abcd"}),
                   dict(worker_keys={wire.worker_key_id_from_public_key(bytes(32)): "00" * 32}),
                   dict(worker_keys={"wk-" + "a" * 32: worker.hex()}),
                   dict(worker_keys={wire.worker_key_id_from_public_key(public): public.hex()}),
                   dict(bindings=[binding]), dict(account_links=[]), dict(account_links=[link])):
        _write_cfg(fleet_config.cfg, fleet_config.base | change)
        with pytest.raises(ValueError):
            create_relay_app()
    for keys in ({}, [], {wid: worker.hex()}, {wid: bytearray(worker)}, {wid: bytes(32)},
                 {wire.worker_key_id_from_public_key(public): public}):
        with pytest.raises(ValueError):
            create_relay_app(db, controller_keys=public, worker_keys=keys)
    for options in (dict(bindings=[wire.PublicCampaignBinding.parse(binding)]), dict(account_links=[link])):
        with pytest.raises(ValueError, match="cannot combine"):
            create_relay_app(db, controller_keys=public, worker_keys={wid: worker}, **options)
    assert not db.exists()


def test_relay_config_fail_closed_invalid_conflicts_and_permissions(tmp_path, monkeypatch, golden):
    binding = golden["manifest"]["binding"]
    mint = R2MeteredTokenMint(secrets.token_bytes(32))
    for name in ("PQ_CONTROLLER_PUBLIC_KEY_HEX", "PQ_RELAY_PORT", "FORWARDED_ALLOW_IPS", "PQ_RELAY_CONFIG"):
        monkeypatch.delenv(name, raising=False)

    # Default deployed state root (/var/lib/prismaquant/relay) refuses /tmp/relay.db fail-closed.
    tmp_db_cfg = _write_cfg(tmp_path / "tmp-db.json", dict(
        db_path="/tmp/relay.db", controller_public_key=mint.public_key.hex(), bindings=[]))
    monkeypatch.setenv("PQ_RELAY_CONFIG", str(tmp_db_cfg))
    with pytest.raises(ValueError, match="persistent state directory"):
        create_relay_app()

    state_dir = tmp_path / "persistent-relay"
    state_dir.mkdir()
    monkeypatch.setattr(relay_module, "_DEPLOYED_RELAY_STATE_DIR", state_dir)
    base = dict(db_path=str(state_dir / "relay.db"), controller_public_key=mint.public_key.hex(), bindings=[])
    valid_cfg = _write_cfg(tmp_path / "valid.json", base)
    monkeypatch.delenv("PQ_RELAY_CONFIG", raising=False)

    # Missing, blank, nonexistent, directory, or oversized PQ_RELAY_CONFIG.
    with pytest.raises(ValueError, match="PQ_RELAY_CONFIG"):
        create_relay_app()
    monkeypatch.setenv("PQ_RELAY_CONFIG", "   ")
    with pytest.raises(ValueError, match="PQ_RELAY_CONFIG"):
        create_relay_app()
    monkeypatch.setenv("PQ_RELAY_CONFIG", str(tmp_path / "missing.json"))
    with pytest.raises(FileNotFoundError):
        create_relay_app()
    monkeypatch.setenv("PQ_RELAY_CONFIG", str(tmp_path))
    with pytest.raises(ValueError, match="regular file"):
        create_relay_app()
    fifo_path = tmp_path / "config.fifo"
    os.mkfifo(fifo_path)
    monkeypatch.setenv("PQ_RELAY_CONFIG", str(fifo_path))
    started = time.monotonic()
    with pytest.raises(ValueError, match="regular file"):
        create_relay_app()
    assert time.monotonic() - started < 2.0
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b" " * (relay_module._RELAY_CONFIG_MAX_BYTES + 1))
    monkeypatch.setenv("PQ_RELAY_CONFIG", str(oversized))
    with pytest.raises(ValueError, match="maximum size"):
        create_relay_app()

    # Conflicting inputs: legacy env vars or programmatic kwargs alongside PQ_RELAY_CONFIG.
    monkeypatch.setenv("PQ_RELAY_CONFIG", str(valid_cfg))
    for legacy, val in (("PQ_CONTROLLER_PUBLIC_KEY_HEX", mint.public_key.hex()), ("PQ_RELAY_PORT", "8443")):
        monkeypatch.setenv(legacy, val)
        with pytest.raises(ValueError, match=legacy):
            create_relay_app()
        monkeypatch.delenv(legacy)
    with pytest.raises(ValueError, match="cannot combine"):
        create_relay_app(controller_keys=mint.public_key)
    with pytest.raises(ValueError, match="cannot combine"):
        create_relay_app(bindings=[])
    with pytest.raises(ValueError, match="cannot combine"):
        create_relay_app(account_links=[])

    # Malformed JSON, duplicate keys, missing/extra fields, invalid values, persistent-root escapes, duplicate campaigns.
    dup = tmp_path / "dup.json"
    dup.write_text('{"db_path":"a","db_path":"b","controller_public_key":"' + mint.public_key.hex() + '","bindings":[]}')
    monkeypatch.setenv("PQ_RELAY_CONFIG", str(dup))
    with pytest.raises(ValueError):
        create_relay_app()
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json")
    monkeypatch.setenv("PQ_RELAY_CONFIG", str(bad_json))
    with pytest.raises(ValueError):
        create_relay_app()

    storage_pool_dir = state_dir / "storage_pool"
    storage_pool_dir.mkdir()
    escape_target = tmp_path / "outside"
    escape_target.mkdir()
    escape_link = state_dir / "escape"
    escape_link.symlink_to(escape_target)
    invalid_docs = [
        [],
        dict(db_path=base["db_path"], controller_public_key=base["controller_public_key"]),
        base | dict(port=8443),
        base | dict(controller_public_key_hex=base["controller_public_key"]),
        base | dict(db_path=":memory:"),
        base | dict(db_path="file:relay.db"),
        base | dict(db_path="relay.db"),
        base | dict(db_path="/tmp/relay.db"),
        base | dict(db_path=str(tmp_path / "outside.db")),
        base | dict(db_path=str(state_dir / ".." / "escape.db")),
        base | dict(db_path=str(escape_link / "relay.db")),
        base | dict(db_path=str(storage_pool_dir / "relay.db")),
        base | dict(db_path=str(state_dir / "no-such-dir" / "relay.db")),
        base | dict(db_path=str(state_dir)),
        base | dict(controller_public_key="abcd"),
        base | dict(controller_public_key="z" * 64),
        base | dict(controller_public_key="0" * 64),
        base | dict(controller_public_key="01" + "00" * 31),
        base | dict(bindings={}),
        base | dict(bindings=[binding, binding]),
        base | dict(account_links="not-a-list"),
        base | dict(account_links=[["BAD_MODE", "1" * 64, "wk-" + "a" * 32]]),
        base | dict(account_links=[["BOINC_WEAK_KEY", "not-sha", "wk-" + "a" * 32]]),
        base | dict(account_links=[["BOINC_WEAK_KEY", "1" * 64, "bad-worker"]]),
    ]
    for i, doc in enumerate(invalid_docs):
        p = _write_cfg(tmp_path / f"bad-{i}.json", doc)
        monkeypatch.setenv("PQ_RELAY_CONFIG", str(p))
        with pytest.raises(ValueError):
            create_relay_app()

    # Ownership/permission assumptions (when running non-root).
    if os.geteuid() != 0:
        unreadable = _write_cfg(tmp_path / "unreadable.json", base)
        unreadable.chmod(0o000)
        try:
            monkeypatch.setenv("PQ_RELAY_CONFIG", str(unreadable))
            with pytest.raises(PermissionError):
                create_relay_app()
        finally:
            unreadable.chmod(0o600)

        ro_dir = state_dir / "ro-state"
        ro_dir.mkdir()
        ro_cfg = _write_cfg(tmp_path / "ro-state.json", base | dict(db_path=str(ro_dir / "relay.db")))
        ro_dir.chmod(0o500)
        try:
            monkeypatch.setenv("PQ_RELAY_CONFIG", str(ro_cfg))
            with pytest.raises(sqlite3.OperationalError):
                create_relay_app()
        finally:
            ro_dir.chmod(0o700)


def test_forwarded_allow_ips_compatibility_and_fail_closed(tmp_path, monkeypatch):
    assert _validated_forwarded_allow_ips(environ={}) == "127.0.0.1"
    for raw, expected in [
        ("127.0.0.1", "127.0.0.1"),
        ("172.31.254.1", "172.31.254.1"),
        ("::1", "::1"),
        ("127.0.0.1, 172.31.254.1", "127.0.0.1,172.31.254.1"),
        ("172.31.254.1/32, ::1/128", "172.31.254.1,::1"),
        ("172.31.254.0/29", "172.31.254.0/29"),
        ("127.0.0.1, fd00:1::/64", "127.0.0.1,fd00:1::/64"),
        ("172.31.254.1, 172.31.254.1/32", "172.31.254.1"),
    ]:
        assert _validated_forwarded_allow_ips(raw) == expected

    for bad in ("*", "127.0.0.1,*", "0.0.0.0/0", "::/0", "::ffff:0:0/96", "::/1",
                "0.0.0.0/1,128.0.0.0/1", "0.0.0.0/1,128.0.0.0/2,192.0.0.0/2",
                "::/1,8000::/1", "::ffff:0:0/97,::ffff:128.0.0.0/97",
                "0.0.0.0", "::", "0.0.0.0/32", "::/128", "172.31.254.1/29", "fd00:1::1/64",
                "", "   ", "127.0.0.1,", ",127.0.0.1", "127.0.0.1,,::1", "localhost", "fe80::1%eth0"):
        with pytest.raises(ValueError):
            _validated_forwarded_allow_ips(bad)

    # Stubbed uvicorn verifies main() passes validated proxy settings and fails closed before serve.
    mint = R2MeteredTokenMint(secrets.token_bytes(32))
    state_dir = tmp_path / "persistent-relay"
    state_dir.mkdir()
    monkeypatch.setattr(relay_module, "_DEPLOYED_RELAY_STATE_DIR", state_dir)
    cfg = _write_cfg(tmp_path / "pq-relay.json", dict(
        db_path=str(state_dir / "relay.db"), controller_public_key=mint.public_key.hex(), bindings=[]))
    for name in ("PQ_CONTROLLER_PUBLIC_KEY_HEX", "PQ_RELAY_PORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PQ_RELAY_CONFIG", str(cfg))
    calls = []
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda *a, **kw: calls.append((a, kw))))

    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "172.31.254.1")
    main(["--host", "0.0.0.0", "--port", "8443"])
    assert len(calls) == 1
    assert calls[0][1] == dict(host="0.0.0.0", port=8443, lifespan="off",
                               proxy_headers=True, forwarded_allow_ips="172.31.254.1")

    # Factory path create_relay_app() and main() both reject '*' and legacy env before serving.
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    with pytest.raises(ValueError, match="unbounded"):
        create_relay_app()
    with pytest.raises(ValueError, match="unbounded"):
        main(["--host", "0.0.0.0", "--port", "8443"])
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "172.31.254.1")
    monkeypatch.setenv("PQ_RELAY_PORT", "8443")
    with pytest.raises(ValueError, match="PQ_RELAY_PORT"):
        main(["--host", "0.0.0.0", "--port", "8443"])
    monkeypatch.delenv("PQ_RELAY_PORT")
    with pytest.raises(ValueError, match="port"):
        main(["--host", "0.0.0.0", "--port", "0"])
    assert len(calls) == 1


def test_relay_coordination_and_local_staging_tls_plane_split(tmp_path):
    seed, now = secrets.token_bytes(32), int(time.time())
    mint = R2MeteredTokenMint(seed)
    with closing(create_relay_app(tmp_path / "relay.db", controller_keys=mint.public_key, clock=lambda: now)) as app:
        relay = partial(_relay_request, app)
        relay("GET", "/healthz", 200, "http")
        relay("POST", "/v2/enroll", 404)
        relay("POST", "/v2/enroll/challenge", 403, "http")
        challenge = json.loads(relay("POST", "/v2/enroll/challenge"))
        assert challenge["challenge_id"] and challenge["issued_utc_s"] == now < challenge["expires_utc_s"]
        sample = ControllerTime(now).signed(seed)
        relay("POST", "/v2/controller/time", body=sample.canonical_bytes())
        assert json.loads(relay("GET", "/v2/time")) == asdict(sample)
        contract = b'{"experts":{}}'
        path = "/v2/contracts/" + sha256(contract).hexdigest()
        assert not relay("GET", path, 404)
        signed = ControllerContract(json.loads(contract)).signed(seed)
        relay("POST", "/v2/controller/contract", body=signed.canonical_bytes())
        assert relay("GET", path) == contract
        relay("PUT", "/v2/upload", 404)
        relay("GET", "/v2/object", 404)

    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ed25519", "-nodes", "-keyout", key, "-out", cert,
                    "-days", "1", "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1"],
                   check=True, capture_output=True)
    context = ssl.create_default_context(cafile=str(cert))
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    config = dict(staging_dir=str(tmp_path / "stage"), controller_public_key=mint.public_key.hex(),
                  tls_certfile=str(cert), tls_keyfile=str(key), port=0, reap_interval_s=0)
    with configured_server(config) as server, ExitStack() as connections:
        def transport(method, url, headers, body):
            path = url.removeprefix("https://meter.test")
            assert (method, path) in {("PUT", "/v2/upload"), ("GET", "/v2/object"), ("POST", "/v2/ack")}
            conn = connections.enter_context(closing(HTTPSConnection(*server.server_address, context=context, timeout=5)))
            conn.request(method, path, body, headers)
            response = conn.getresponse()
            assert response.status == (204 if path == "/v2/ack" else 200)
            return response

        def request(method, path, op, obj="", status=200):
            auth = mint.authorize(op, now + 300, obj)
            with closing(HTTPSConnection(*server.server_address, context=context, timeout=5)) as conn:
                conn.request(method, path, headers={"Authorization": "Bearer " + auth})
                with conn.getresponse() as response:
                    assert response.status == status
                    return response.read()

        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            policy = OriginRedirectPolicy("https://control.test", "https://meter.test", transport=transport)
            data = b"synthetic artifact"
            lease = SimpleNamespace(upload_token_id="1" * 32, campaign_id="campaign", cell_id="cell")
            upload = SimpleNamespace(rate_label="URTQ1_KA2_MAAAA", byte_size=len(data), wire_sha256=sha256(data).hexdigest())
            token = mint.mint(**vars(lease), rate_label=upload.rate_label, expected_byte_size=len(data), expires_utc_s=now + 300)
            obj = policy.upload(token, lease, upload, data)["object_key"]
            pulled = request("GET", "/v2/object", "GET", obj)
            assert pulled == data and sha256(pulled).hexdigest() == upload.wire_sha256
            assert json.loads(request("GET", "/v2/list?limit=1", "LIST")) == dict(keys=[obj], cursor=None)
            staging = StagingClient("https://meter.test", mint.public_key, transport=transport)
            assert b"".join(staging.access("GET", mint.authorize("GET", now + 60, obj))) == data
            staging.access("ACK", mint.authorize("ACK", now + 60, obj))
            assert server.store.db.execute("SELECT staged FROM meter").fetchone() == (0,)
            assert json.loads(request("POST", "/v2/reap", "REAP")) == []
        finally:
            server.shutdown()
            thread.join()
