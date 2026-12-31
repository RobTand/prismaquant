"""One CPU and 256 MiB per worker, or 1 GiB for DSV4.1 verification. No network or GPU."""

import asyncio
from contextlib import closing
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from prismaquant import dag_federated_protocol as wire
from prismaquant.dag_federated_r2_meter import DurableObjectMeterSimulator, R2SpendCeilingConfig
from prismaquant.digests import bytes_sha256hex
from prismaquant.federated_relay_transport import RelayClient
from tests.dag_fixtures.federated_expert import CONTROLLER, MINT, NOW, golden


WORKER = bytes(range(32, 64))
PUBLIC = wire.ed25519_public_key(WORKER)
WORKER_ID = wire.worker_key_id_from_public_key(PUBLIC)
IP = "192.0.2.1"


@pytest.fixture
def clock():
    return [NOW]


@pytest.fixture
def staging(clock):
    with closing(DurableObjectMeterSimulator(R2SpendCeilingConfig(), MINT.public_key, clock=lambda: clock[0])) as store:
        yield store


def post(app, route, body=b"{}", *, expect_read=True, method="POST", query=b""):
    path = route if route.startswith("/") else "/v2/enroll/" + route
    scope = dict(type="http", path=path, method=method, query_string=query, client=(IP, 42), scheme="https",
                 headers=[(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())])
    events = []

    async def receive():
        assert expect_read, "read a refused request"
        return dict(type="http.request", body=body)

    async def send(event):
        events.append(event)

    asyncio.run(app(scope, receive, send))
    return events


def relay_client(app, queue=wire.TrustClass.PUBLIC_VOLUNTEER):
    def transport(method, url, headers, body):
        assert headers["Content-Type"] == "application/json"
        status, data = post(app, url.removeprefix("https://relay.example.org"), body, method=method)
        response = BytesIO(data["body"])
        response.status = status["status"]
        return response

    return RelayClient("https://relay.example.org", CONTROLLER, queue=queue, transport=transport, clock=app.clock)


@pytest.fixture
def expert(golden, request):
    from prismaquant import dag_federated_prep as prep

    inputs = wire.ComputeInputManifestV2.parse(golden["input_manifest"])
    data = {entry.role: bytes(16 * 16 * 2) for entry in inputs.entries}
    data.update(GRAM_H13=bytes(prep.packed_gram_bytes(16)), GRAM_H2=bytes(prep.packed_gram_bytes(16)))
    if getattr(request, "param", None) == "priors":
        priors = tuple(replace(e, role=e.role.replace("GRAM", "PRIOR")) for e in inputs.entries[:2])
        inputs = replace(inputs, entries=inputs.entries + priors)
        data.update(PRIOR_H13=bytes([1]) * 544, PRIOR_H2=bytes([2]) * 544)
    inputs = replace(inputs, entries=tuple(
        replace(e, byte_start=0, byte_end=len(data[e.role]) - 1, byte_size=len(data[e.role]),
                gram_packing="NONE" if e.role in prep.WEIGHT_ROLES else "FP32_UPPER_TRI_PACKED",
                sha256=bytes_sha256hex(data[e.role])) for e in inputs.entries))
    leaves = {role: "leaf." + role for role in wire.EXPERT_ROLE_ORDER}
    numeric = prep.expert_numeric_contract([(inputs, 32, leaves)])
    manifest = wire.WorkManifestV2.parse(golden["manifest"])
    computation = replace(manifest.computation, numeric_contract_sha256=bytes_sha256hex(numeric),
                          candidate_rate_menu=(1, 1.5))
    manifest = replace(manifest, k=16, n=16, computation=computation,
                       input_manifest_sha256=inputs.sha256).signed(CONTROLLER)

    def run_child(spec):
        results = []
        for rate in spec.rate_menu:
            planes = dict(zip(wire.WIRE_PLANE_ORDER, (bytes(int(32 * rate)), prep.WIRE_MARKER, bytes(32), bytes(32)),
                              strict=True))
            roles = [prep.ExpertRoleWire(role, leaf, False, planes) for role, leaf in leaves.items()]
            body, upload = prep.serialize_expert_rate_wire(roles, spec.k, spec.n, rate)
            result = wire.SandboxChildResult(upload)
            Path(result.output_path(spec)).write_bytes(body)
            results.append(asdict(result))
        (Path(spec.output_dir) / "results.json").write_bytes(wire.codec.encoded(results))
        return SimpleNamespace(pid=42, poll=lambda: 0)

    return manifest, inputs, numeric, data, run_child


def worker_network(app, meter=None):
    from prismaquant.pq_worker_sandbox import OriginRedirectPolicy

    def transport(method, url, headers, body):
        status, meta = 200, {}
        if method == "GET" and url == network.controller + "/v2/software":
            policy = app.dispatch("GET", "/v2/software")
            status, raw = (404, b"") if policy is None else (200, wire.codec.encoded(policy))
        elif method == "POST":
            assert headers["Content-Type"] == "application/json"
            raw = wire.codec.encoded(app.dispatch(method, url.removeprefix(network.controller), wire.loads(body), IP))
        elif url.startswith("https://huggingface.co/"):
            assert method == "GET" and headers["Range"] == "bytes=0-511" and "Authorization" not in headers
            status, meta, raw = 206, {"Content-Range": "bytes 0-511/512"}, bytes(512)
        else:
            token = headers["Authorization"].removeprefix("Bearer ")
            if method == "GET":
                assert url == network.meter + "/v2/object"
                raw = meter.access("GET", token)
            else:
                assert method == "PUT" and url == network.meter + "/v2/upload"
                raw = wire.codec.encoded(meter.put(token, body, content_length=int(headers["Content-Length"]),
                                                   wire_sha256=headers["X-PQ-Wire-SHA256"]))
        response = BytesIO(raw)
        response.status, response.headers = status, meta
        return response

    network = OriginRedirectPolicy("https://relay.example.org", "https://meter.example.org", transport=transport)
    return network
