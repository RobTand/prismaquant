"""Check the relay image inputs and the boundary between coordination and staging."""

import asyncio
from contextlib import ExitStack, closing
from dataclasses import asdict
from hashlib import sha256
from http.client import HTTPSConnection
import json
from pathlib import Path
import secrets
import shutil
import ssl
import subprocess
import sys
from threading import Thread
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import yaml

from prismaquant.dag_federated_local_staging import configured_server
from prismaquant.dag_federated_r2_meter import R2MeteredTokenMint
from prismaquant.dag_federated_relay import ControllerTime, create_relay_app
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
    assert relay["environment"]["FORWARDED_ALLOW_IPS"] == "172.31.254.1"
    assert compose["networks"]["default"]["ipam"]["config"] == [
        dict(subnet="172.31.254.0/29", gateway="172.31.254.1")]


def test_relay_coordination_and_local_staging_tls_plane_split(tmp_path):
    seed, now = secrets.token_bytes(32), int(time.time())
    mint = R2MeteredTokenMint(seed)
    with closing(create_relay_app(tmp_path / "relay.db", controller_keys=mint.public_key, clock=lambda: now)) as app:
        def relay(method, path, status=200, scheme="https", body=b"{}"):
            headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
            scope = dict(type="http", method=method, path=path, scheme=scheme, headers=headers, client=("192.0.2.1", 1))
            receive, send = AsyncMock(return_value=dict(type="http.request", body=body)), AsyncMock()
            asyncio.run(app(scope, receive, send))
            head, reply = send.await_args_list
            assert head.args[0]["status"] == status
            return reply.args[0]["body"]

        relay("GET", "/healthz", 200, "http")
        relay("POST", "/v2/enroll/challenge", 403, "http")
        challenge = json.loads(relay("POST", "/v2/enroll/challenge"))
        assert challenge["challenge_id"] and challenge["issued_utc_s"] == now < challenge["expires_utc_s"]
        sample = ControllerTime(now).signed(seed)
        relay("POST", "/v2/controller/time", body=sample.canonical_bytes())
        assert json.loads(relay("GET", "/v2/time")) == asdict(sample)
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
            assert (method, url) == ("PUT", "https://meter.test/v2/upload")
            conn = connections.enter_context(closing(HTTPSConnection(*server.server_address, context=context, timeout=5)))
            conn.request(method, "/v2/upload", body, headers)
            response = conn.getresponse()
            assert response.status == 200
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
            assert json.loads(request("GET", "/v2/list", "LIST"))["keys"] == [obj]
            request("POST", "/v2/ack", "ACK", obj, 204)
            assert json.loads(request("POST", "/v2/reap", "REAP")) == [obj]
            assert server.store.db.execute("SELECT staged FROM meter").fetchone() == (0,)
        finally:
            server.shutdown()
            thread.join()
