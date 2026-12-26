"""Shared fixtures and helpers for federated pull-worker DAG tests."""

import base64
from contextlib import closing
from dataclasses import replace
import struct
from threading import Thread
from types import SimpleNamespace

import pytest

from prismaquant import pq_worker_daemon as daemon
from prismaquant.dag_federated_backend import FederatedPullBackend, batch_argv, batch_resource_req
from prismaquant.dag_federated_protocol import (
    CapabilityTier as Tier,
    CompletionReceipt,
    WorkUnitSpec,
    WorkerProfile,
    bytes_sha256hex,
)
from prismaquant.dag_federated_relay import make_server
from prismaquant.dag_federated_verify import decode_reference_leaf, encode_reference_leaf, reference_encode
from prismaquant.dag_protocol import FailureClass, HostCapacity, JobSpec, JobState, JobStatus, SubmissionRecord
from prismaquant.dag_reconciler import ControllerLedger, Reconciler

A, B, Q = Tier
KEY = b"fixture"
NODE = "a" * 64
ROUTED = "routed_moe_encode"
DENSE = "dense_linear_encode"
IDLE = daemon.GpuSample(12, 50, 40, ((42, "desktop"),))


class Clock:
    now = 3600

    def __call__(self):
        return self.now


def profile(host, tier=A, vram=16, speed=2):
    arch = "aarch64" if host == "fed-sparky" else "x86_64"
    return WorkerProfile(host, arch, arch + "-cuda", 1, vram, host == "fed-sparky", 4, 128 if host == "fed-sparky" else 24,
                         speed, 16, tier, (), "1", NODE, "remote" if host == "fed-friend-laptop" else "lan", 140)


def unit(i=0, op=ROUTED, **changes):
    weights = base64.b64encode(struct.pack("<4f", .25, 1.25, 2.25, 3.25)).decode()
    params = {}
    if op == "parity_verify":
        params["candidate_leaf_b64"] = base64.b64encode(encode_reference_leaf([0, 1, 2, 3], (2, 2))).decode()
    return replace(WorkUnitSpec(str(i), NODE, 1, "group", "layer", op, B if op == ROUTED else A, 4,
                                (), None, params, 8, 8, (2, 2), weights, (1, 2)), **changes)


def submit(backend, units, host="fed-sparky", *, pinned=False, key=NODE):
    spec = JobSpec(key, batch_argv(units, transferable=not pinned), batch_resource_req(units, placement="host:" + host))
    return backend.submit(spec, after=()).submission_id


def finish(backend, grant, i=0, *, damage=False, distortion=.0625, key=KEY):
    u = grant.units[i]
    raw = reference_encode(u)
    header = decode_reference_leaf(raw)[0]
    receipt = CompletionReceipt(grant.lease_id, grant.worker_id, u.unit_id, bytes_sha256hex(raw), len(raw),
                                distortion, 8, header, 1, 4, 2, 20, 5, "nvme", True, backend.clock()).signed(key)
    return backend.complete(receipt, raw + b"x" if damage else raw)


@pytest.fixture
def backend(tmp_path):
    with closing(FederatedPullBackend(tmp_path, clock=Clock(), hedge_min_elapsed_s=5)) as b:
        for p in (profile("fed-sparky", vram=128, speed=8), profile("fed-celestia"), profile("fed-trixie", B, 10)):
            b.register(p, KEY)
        yield b


class Local:
    def __init__(self):
        self.records = {}

    def host_capacity(self):
        return {"cpu": HostCapacity("cpu", "x86_64", "x86_64", 0, 4, 8)}

    def submit(self, spec, *, after):
        assert spec.resource_req.placement == "host:cpu"
        assert not spec.after_keys and not after
        self.records[spec.node_key] = SubmissionRecord(spec.node_key, f"{spec.node_key}/1/local")
        return self.records[spec.node_key]

    def reconcile(self, key):
        return self.records.get(key)

    def poll(self, ids):
        assert all(s.endswith("/local") for s in ids)
        return {s: JobStatus(JobState.SUCCEEDED) for s in ids}

    def reclaim_expired_leases(self, **kwargs):
        self.released = kwargs


def guard(sample=IDLE, **kwargs):
    return daemon.IdleGuard(SimpleNamespace(sample=lambda: sample), clock=Clock(), compositors=["desktop"], **kwargs)


@pytest.fixture
def relay(backend, tmp_path):
    with make_server(("127.0.0.1", 0), backend, operator_token="operator",
                     blob_root=tmp_path, max_body_bytes=8192) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            yield daemon.RelayClient(url, "fed-sparky", KEY, clock=backend.clock)
        finally:
            server.shutdown()
            thread.join()


def tick(tmp, graph, fleet):
    with closing(ControllerLedger(tmp / "ledger")) as ledger:
        return Reconciler(graph, fleet, ledger, tmp / "pins").reconcile()


def peer_recovers(tmp_path, graph, fleet, sid, peer):
    backend = fleet.federated
    assert backend.poll([sid])[sid].failure == FailureClass.TRANSIENT_INFRA
    retry = tick(tmp_path, graph, fleet)
    assert retry.records["pull"].previous == (sid,)
    assert finish(backend, backend.lease(peer)).accepted
    assert set(tick(tmp_path, graph, fleet).accepted) == set(graph.nodes)
