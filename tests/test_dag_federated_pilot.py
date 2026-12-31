"""One CPU and 256 MiB per worker, or 1 GiB for DSV4.1 verification. No network or GPU."""

from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, replace
import hashlib
from io import BytesIO
from types import SimpleNamespace

import pytest

from prismaquant import dag_federated_enrollment as enroll, dag_federated_protocol as wire
from prismaquant import dag_federated_relay as relay_module
from prismaquant.dag_federated_r2_meter import R2MeterError, R2SpendCeilingConfig
from prismaquant.dag_federated_relay import KeylessRelayV2
from prismaquant.digests import bytes_sha256hex
from prismaquant.federated_relay_client import RelayClient, RelayPump, StagingClient
from tests.dag_fixtures.federated_expert import (
    CONTROLLER, MINT, NOW, approved_campaign, golden, prepare, public_config,
)
from tests.dag_fixtures.federated_enrollment import (
    PUBLIC, WORKER, WORKER_ID, clock, expert, post, relay_client, staging, worker_network,
)


@pytest.mark.parametrize("switch", ["allow_public_enrollment", "mint_upload_tokens"])
def test_public_policy_needs_validated_staging(switch, public_config, staging, tmp_path):
    from prismaquant import pact_campaign_reconcile as campaign
    from prismaquant.dag_federated_backend import FederatedPullBackend

    config = public_config | {switch: True}
    with pytest.raises(ValueError, match="require a staging store"):
        FederatedPullBackend(tmp_path / "state", v2=config)
    pilot = SimpleNamespace(controller=dict(config, staging_store=staging), relay_client=None, staging_store=None)
    with ExitStack() as stack, pytest.raises(ValueError, match="validated v2 relay"):
        campaign._fleet_backend(stack, None, {}, tmp_path / "state", pilot=pilot)


@pytest.fixture
def pump_case(public_config, approved_campaign, prepare, golden, tmp_path, clock, request):
    from prismaquant.dag_federated_backend import FederatedPullBackend
    from prismaquant.dag_federated_local_staging import LocalStagingStore

    _, manifest = approved_campaign
    queue = wire.TrustClass.PUBLIC_VOLUNTEER
    now = lambda: clock[0]
    with ExitStack() as stack:
        app = stack.enter_context(closing(KeylessRelayV2(MINT.public_key, {WORKER_ID: PUBLIC}, clock=now)))
        store = stack.enter_context(closing(LocalStagingStore(tmp_path / "stage", MINT.public_key,
            R2SpendCeilingConfig(staging_ttl_s=10), clock=now)))
        client = relay_client(app)

        def open_pump(work=manifest, relay=client, staging=store, *, extra=()):
            config = dict(public_config, staging_store=staging, allow_public_enrollment=True,
                          mint_upload_tokens=True, offer_s=getattr(request, "param", 10))
            backend = stack.enter_context(closing(FederatedPullBackend(tmp_path / "state", clock=now, v2=config)))
            return RelayPump(backend.v2, relay, [work, *extra])

        def enroll_worker(pump):
            cap = wire.HardwareCapabilityRecord.parse(golden["capability"])
            consent = replace(wire.VolunteerCampaignConsent.parse(golden["consent"]),
                              campaign_id=manifest.binding.campaign_id, accepted_utc_s=now()).signed(WORKER)
            pump.controller.ingest_enrollment(enroll.EnrollmentRequest(
                PUBLIC.hex(), queue, "BOINC_WEAK_KEY", consent, "d" * 64, capability=cap).signed(WORKER))
            return consent, cap

        def start(pump, offer, nonce="2" * 32):
            consent, cap = enroll_worker(pump)
            request = wire.SupervisorStartRequest(offer.offer_id, offer.manifest_sha256, WORKER_ID, consent.sha256,
                                                  cap.sha256, now(), nonce).signed(WORKER)
            app.submit("start", asdict(request))
            return request

        pump = open_pump()
        offer = pump.controller.offer(**prepare(manifest))
        yield SimpleNamespace(pump=pump, open=open_pump, start=start, enroll=enroll_worker, app=app, store=store,
                              manifest=manifest, offer=offer, queue=queue)


def queue_staging_ack(case):
    controller = case.pump.controller
    key = f"candidate/{case.offer.campaign_id}/cell/{'1' * 32}/URTQ1_KA1_M0000"
    with controller.db:
        controller.sql("INSERT INTO v2_staging_acks(queue,object_key) VALUES(?,?)", (case.queue, key))
    return key


def test_exhausted_sidecar_reoffers_without_revocation(pump_case, monkeypatch):
    case = pump_case
    put = case.store.put

    def interrupted(token, body, **headers):
        def chunks():
            yield body[:1]
            raise ConnectionError

        return put(token, chunks(), **headers)

    with monkeypatch.context() as patch:
        patch.setattr(case.store, "put", interrupted)
        for _ in range(case.store.config.max_upload_attempts):
            assert not case.pump.tick()["flushed"]
    assert not case.pump.tick()["flushed"]
    row = case.pump.controller._cell(case.manifest.sha256)
    offer = wire.BoincWorkOfferRef.parse(wire.loads(row["offer"]))
    assert row["revoked_reason"] is None and row["failures"] == 0
    assert offer.offer_generation == 2 and offer.supersedes_offer_id_or_none == case.offer.offer_id
    assert case.pump.tick()["flushed"] and case.app.read("offer", offer.offer_id) == offer
    assert case.app.read("offer", case.offer.offer_id) is None


@pytest.mark.parametrize("pump_case", [180], indirect=True)
def test_slow_sidecars_cannot_delay_start_after_restart(pump_case, prepare, clock, monkeypatch):
    case = pump_case
    assert case.pump.tick()["flushed"]
    work = [prepare(case.manifest, name) for name in ("second", "third")]
    offers = [case.pump.controller.offer(**cell) for cell in work]
    pump = case.open(extra=[cell["manifest"] for cell in work])
    request = case.start(pump, case.offer)
    put = case.store.put

    def slow(*args, **kwargs):
        if clock[0] == NOW:
            assert case.app.submit("start", asdict(request))["lease"]["issued_utc_s"] == NOW
            clock[0] += 61
        return put(*args, **kwargs)

    monkeypatch.setattr(case.store, "put", slow)
    result = pump.tick()
    assert result["grants"] and not result["flushed"] and clock[0] == NOW + 61
    assert case.app.read("offer", offers[0].offer_id) == offers[0]
    assert case.app.read("offer", offers[1].offer_id) is None


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("pump_case", [180], indirect=True)
def test_stale_start_can_retry_same_offer(pump_case, clock, expert, tmp_path, offline):
    from prismaquant.pq_worker_daemon_v2 import VolunteerSupervisorV2

    case = pump_case
    assert case.pump.tick()["flushed"]
    consent, cap = case.enroll(case.pump)

    def pause(_):
        clock[0] += 61
        result = case.pump.tick()
        assert result["refused"] and all(r["error"] == "stale or future start" for r in result["refused"])
        assert not case.pump.client.poll()

    def post(kind, record):
        reply = case.app.submit(kind, asdict(record))
        if record.requested_utc_s == NOW:
            if offline:
                raise ConnectionError
        else:
            assert reply == dict(id=record.sha256)
            supervisor.stop.set()
        return reply

    launcher = SimpleNamespace(worker_key=PUBLIC, worker_id=WORKER_ID, capability=cap, controller_key=MINT.public_key,
                               trust_class=case.queue, preflight=lambda *_: None, clock=case.app.clock, sleep=pause)
    network = worker_network(case.app)
    network.post = post
    supervisor = VolunteerSupervisorV2(launcher, network, WORKER, progress_dir=tmp_path)
    with pytest.raises(ConnectionError, match="start interrupted"):
        supervisor.execute(case.manifest, expert[1], consent, controller_utc_s=NOW, numeric_contract=expert[2],
                           offer=case.offer)
    assert supervisor.active_path.exists()
    grant, = case.pump.tick()["grants"]
    assert case.app.read("lease", grant.attempt_id).worker_key_id == WORKER_ID


def candidate(lease, manifest, label):
    size = lease.expected_rate_bytes_map[label]
    raw = bytes(size)
    leaf = bytes_sha256hex(bytes(size // 3))
    roles = tuple(wire.RoleUploadEntry(role, "leaf." + role, size // 3, leaf, False) for role in wire.EXPERT_ROLE_ORDER)
    upload = wire.UploadReceiptMeta(label, size, bytes_sha256hex(raw), roles)
    return wire.WorkerClaimEnvelope(WORKER_ID, lease.sha256, manifest.software, upload).signed(WORKER), raw


@pytest.fixture
def pending_claim(pump_case):
    case = pump_case
    assert case.pump.tick()["flushed"]
    case.start(case.pump, case.offer)
    lease, = case.pump.tick()["grants"]
    claim, raw = candidate(lease, case.manifest, next(iter(lease.expected_rate_bytes_map)))
    case.app.submit("claim", asdict(claim))
    return case, lease, claim, raw


@pytest.mark.parametrize("http", [True, False])
def test_missing_claim_revokes_lease_and_acks(pending_claim, monkeypatch, http):
    case, lease, claim, _ = pending_claim
    if http:
        staging = StagingClient("https://stage.example.org", MINT.public_key, transport=pytest.fail)
        refuse_route(staging, "object", 404, monkeypatch)
        monkeypatch.setattr(case.store, "access", staging.access)
    result = case.pump.tick()
    assert [r["id"] for r in result["refused"]] == [claim.sha256] and not case.pump.client.poll()
    assert case.app.read("lease", lease.attempt_id).transition == "REVOKE"
    row = case.pump.controller._cell(case.manifest.sha256)
    assert row["failures"] == 1 and row["attempt"] is None and row["revoked_reason"] is None


@pytest.mark.parametrize("status", [408, 410, 429, 503])
def test_meter_error_retries_claim_without_penalty(pending_claim, status):
    case, lease, claim, raw = pending_claim
    pump = case.pump

    def busy(key, token):
        raise R2MeterError(status, "try again")

    result = pump.client.tick(pump.controller, fetch_chunk=busy)
    assert not result["refused"] and not result["collected"]
    assert [m["id"] for m in pump.client.poll()] == [claim.sha256]
    assert pump.controller.claim_lease(claim).sha256 == lease.sha256
    assert pump.controller._cell(case.manifest.sha256)["failures"] == 0
    assert len(pump.client.tick(pump.controller, fetch_chunk=lambda *_: raw)["collected"]) == 3
    assert not pump.client.poll()


def test_grant_precedes_download_and_duplicate_claim_is_acked(pending_claim, prepare):
    case, lease, claim, raw = pending_claim
    work = prepare(case.manifest, "second")
    pump = case.open(extra=[work["manifest"]])
    offer = pump.controller.offer(**work)
    assert pump.controller.reconcile_outbound(pump.send)
    start = case.start(pump, offer, "3" * 32)
    duplicate = replace(claim, upload=replace(claim.upload, wire_sha256="f" * 64)).signed(WORKER)
    case.app.submit("claim", asdict(duplicate))

    def download(key, token):
        assert case.app.submit("start", asdict(start))["lease"]["manifest_sha256"] == offer.manifest_sha256
        return raw

    result = pump.client.tick(pump.controller, fetch_chunk=download)
    assert len(result["collected"]) == 3 and not pump.client.poll()
    assert result["refused"] == [dict(id=duplicate.sha256, kind="claim", error="upload token replay")]
    assert case.app.read("lease", lease.attempt_id).transition == "GRANT"
    assert pump.controller._cell(case.manifest.sha256)["failures"] == 0


def test_batched_acks_and_durable_start_rejection(pump_case, monkeypatch):
    case = pump_case
    pump = case.pump
    assert pump.tick()["flushed"]
    start = case.start(pump, case.offer)
    grant, = pump.tick()["grants"]
    requests = [replace(start, offer_id=offer, nonce=f"{i:032x}").signed(WORKER)
                for i, offer in enumerate((start.offer_id, "a" * 32, start.offer_id), 3)]
    for request in requests:
        case.app.submit("start", asdict(request))
    sent = []
    send = pump.client.send

    def trace(queue, seq, kind, message):
        sent.append((kind, message))
        return send(queue, seq, kind, message)

    monkeypatch.setattr(pump.client, "send", trace)
    assert len(pump.tick()["refused"]) == 3 and not pump.client.poll()
    assert [m["offer_id"] for kind, m in sent if kind == "start_reject"] == [start.offer_id, "a" * 32]
    assert [m["ack"] for kind, m in sent if kind == "ack"] == [[r.sha256 for r in requests]]
    other = case.open()
    sent.clear()
    other.controller.consume_relay_messages([dict(kind="start", record=asdict(requests[0]))])
    ids = [f"{i:064x}" for i in range(64)]
    with other.controller.db:
        for digest in ids:
            other.controller._emit(case.queue, "ack", dict(ack=[digest]))
    assert other.tick()["flushed"] and all(k != "start_reject" for k, _ in sent)
    assert [m["ack"] for k, m in sent if k == "ack"] == [[requests[0].sha256, *ids[:63]], ids[63:]]
    assert case.app.read("lease", grant.attempt_id).transition == "GRANT"


def test_foreign_pilot_cannot_retire_public_deliveries(pump_case):
    case = pump_case
    controller = case.pump.controller
    key = queue_staging_ack(case)
    before = tuple(controller.one("SELECT * FROM v2_outbound"))
    other = replace(case.manifest.binding, campaign_id="another")
    with pytest.raises(ValueError, match="another relay or campaign"):
        case.open(replace(case.manifest, binding=other).signed(CONTROLLER))
    with pytest.raises(ValueError, match="another relay or campaign"):
        case.open(relay=RelayClient("https://other.example.org", CONTROLLER, transport=pytest.fail))
    with pytest.raises(ValueError, match="another relay or campaign"):
        case.open(staging=StagingClient("https://other.example.org", MINT.public_key, transport=pytest.fail))
    different = case.open(replace(case.manifest, cell_id="different").signed(CONTROLLER))
    with pytest.raises(ValueError, match="outside approved pilot"):
        different.tick()
    assert tuple(controller.one("SELECT * FROM v2_outbound")) == before
    assert controller.pending_staging_acks(case.queue) == [key]
    assert controller._cell(case.manifest.sha256)["revoked_reason"] is None
    assert case.pump.tick()["flushed"]
    assert case.app.read("offer", case.offer.offer_id) == case.offer


@pytest.mark.parametrize("published", [True, False])
def test_sidecar_generation_survives_retry_and_reap(pump_case, clock, monkeypatch, expert, published):
    case = pump_case

    def unavailable(raw):
        raise ConnectionError

    with monkeypatch.context() as patch:
        if not published:
            patch.setattr(case.pump.client, "publish_input", unavailable)
        assert case.pump.tick()["flushed"] is published
    original = set(case.store.list_keys()["keys"])
    assert len(original) == 2
    clock[0] = case.offer.offer_expires_utc_s
    assert set(case.store.reap()) == original
    if published:
        case.pump.controller.sweep(case.manifest.sha256)

    with monkeypatch.context() as patch:
        patch.setattr(case.pump.client, "publish_input", unavailable)
        if not published:
            assert not case.pump.tick()["flushed"]
        assert not case.pump.tick()["flushed"]
    restaged = set(case.store.list_keys()["keys"])
    assert len(restaged) == 2 and restaged.isdisjoint(original)
    pump = case.open()
    assert pump.tick()["flushed"]
    assert set(case.store.list_keys()["keys"]) == restaged and case.store.r2_calls["PUT"] == 4
    row = pump.controller._cell(case.manifest.sha256)
    offer = wire.BoincWorkOfferRef.parse(wire.loads(row["offer"]))
    assert row["revoked_reason"] is None and case.app.read("offer", offer.offer_id) == offer
    request = case.start(pump, offer)
    assert pump.tick()["grants"]
    tokens = case.app.submit("start", asdict(request))["upload_tokens"]
    for role in ("GRAM_H13", "GRAM_H2"):
        assert b"".join(case.store.access("GET", tokens[role])) == expert[3][role]


@pytest.fixture
def schedules(monkeypatch):
    from prismaquant import io_spans

    actions = {}

    @contextmanager
    def sampler(tick, *, interval_s, name):
        actions[name] = tick, interval_s
        try:
            yield
        finally:
            del actions[name]

    monkeypatch.setattr(io_spans, "PeriodicSampler", sampler)
    return actions


def test_ack_timeout_cannot_delay_start(pump_case, schedules, clock, monkeypatch):
    case = pump_case
    key = queue_staging_ack(case)
    assert case.pump.tick()["flushed"]
    request = case.start(case.pump, case.offer)

    def stalled(op, token):
        assert op == "ACK"
        clock[0] += 61
        raise TimeoutError

    monkeypatch.setattr(case.store, "access", stalled)
    with ExitStack() as services:
        case.pump.start(services)
        schedules["relay-pump"][0]()
        assert case.pump.failure is None and clock[0] == NOW
        assert case.app.submit("start", asdict(request))["lease"]["issued_utc_s"] == NOW
        schedules["staging-ack"][0]()
        assert clock[0] == NOW + 61 and case.pump.controller.pending_staging_acks(case.queue) == [key]


def refuse_route(client, route, status, monkeypatch):
    transport = client.transport

    def respond(method, url, headers, body):
        if url.endswith("/" + route):
            response = BytesIO()
            response.status = status
            return response
        return transport(method, url, headers, body)

    monkeypatch.setattr(client, "transport", respond)


@pytest.mark.parametrize("route,status", [("input", 401), ("offer", 403), ("offer_cancel", 404), ("contract", 409)])
def test_proxy_refusal_stops_pump_and_preserves_outbox(pump_case, schedules, monkeypatch, route, status):
    case = pump_case
    controller = case.pump.controller
    if route == "offer_cancel":
        with controller.db:
            controller._emit(case.queue, route, dict(kind=route, offer_id="a" * 32, workunit_name="pq_" + "a" * 32))
    pending = "SELECT * FROM v2_outbound ORDER BY seq"
    rows = controller.sql(pending).fetchall()
    with ExitStack() as stack, monkeypatch.context() as patch:
        refuse_route(case.pump.client, route, status, patch)
        case.pump.start(stack)
        assert schedules["relay-pump"][0]() is False
        assert isinstance(case.pump.failure, wire.RelayPermanentError) and case.pump.failure.status_code == status
    assert controller.sql(pending).fetchall() == rows
    assert controller._cell(case.manifest.sha256)["revoked_reason"] is None
    assert case.open().tick()["flushed"] and case.app.read("offer", case.offer.offer_id) == case.offer


def test_telemetry_restart_and_backward_clock(pump_case, schedules, clock, monkeypatch, caplog):
    case = pump_case
    assert case.pump.tick()["flushed"]
    case.start(case.pump, case.offer)
    pump = case.open()
    calls = []
    transport = pump.client.transport

    def trace(method, url, headers, body):
        calls.append(url.rsplit("/", 1)[1])
        return transport(method, url, headers, body)

    monkeypatch.setattr(pump.client, "transport", trace)
    with ExitStack() as stack:
        pump.start(stack)
        heartbeat = schedules["relay-time"][0]
        heartbeat()
        schedules["relay-pump"][0]()
        assert pump.failure is None and "status returned HTTP 400" in caplog.text
        assert not case.app.read("status", case.offer.campaign_id).active_hardware_class_counts
        calls.clear()
        for clock[0] in (NOW, NOW - 1):
            heartbeat()
            pump.publish_status()
        assert calls == [] and pump.last_time == pump.last_status == NOW
    pump = case.open()
    pump.tick()
    assert "time returned HTTP 400" in caplog.text and pump.failure is None
    clock[0] = NOW + 1
    pump.tick()
    status = case.app.read("status", case.offer.campaign_id)
    assert status.as_of_utc_s == case.app.read("time", "clock").utc_s == NOW + 1
    assert status.active_hardware_class_counts == {"sm_121a": 1}


@pytest.mark.parametrize("route,status", [("time", 401), ("status", 403)])
def test_telemetry_auth_failure_stops_pump(pump_case, schedules, monkeypatch, route, status):
    pump = pump_case.pump
    refuse_route(pump.client, route, status, monkeypatch)
    with ExitStack() as stack:
        pump.start(stack)
        assert schedules["relay-time" if route == "time" else "relay-pump"][0]() is False
        assert isinstance(pump.failure, wire.RelayPermanentError) and pump.failure.status_code == status


def test_pump_lock_covers_startup_and_shutdown(pump_case, schedules, monkeypatch):
    from prismaquant import io_spans

    first, second = pump_case.pump, pump_case.open()
    with ExitStack() as services:
        first.start(services)
        with pytest.raises(BlockingIOError):
            second.start(services)
        assert set(schedules) == {"relay-time", "relay-pump", "staging-ack"}
    assert not schedules
    sampler = io_spans.PeriodicSampler

    def fail_start(*args, **kwargs):
        if schedules:
            raise RuntimeError("sampler failed")
        return sampler(*args, **kwargs)

    with ExitStack() as services:
        with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="sampler failed"):
            patch.setattr(io_spans, "PeriodicSampler", fail_start)
            second.start(services)
        assert not schedules
        second.start(services)
        assert "relay-pump" in schedules


def controller_backend(tmp_path, config):
    from prismaquant.dag_federated_backend import FederatedPullBackend

    return closing(FederatedPullBackend(tmp_path / "state", clock=lambda: NOW, v2=config))


@pytest.mark.parametrize("status", [400, 413])
def test_permanent_offer_refusal_does_not_block_other_outbox_rows(approved_campaign, public_config, tmp_path, status):
    _, manifest = approved_campaign
    with (controller_backend(tmp_path, public_config) as backend,
          closing(KeylessRelayV2(MINT.public_key, {}, clock=lambda: NOW)) as app):
        controller, client = backend.v2, relay_client(app)
        assert not controller.allow_public_enrollment and not controller.mint_upload_tokens
        first = controller.offer(manifest)
        second = controller.offer(replace(manifest, cell_id="second").signed(CONTROLLER))
        transport = client.transport

        def refuse_once(method, url, headers, body):
            if wire.loads(body)["offer"]["offer_id"] == first.offer_id:
                response = BytesIO()
                response.status = status
                return response
            return transport(method, url, headers, body)

        client.transport = refuse_once
        assert controller.reconcile_outbound(client.send)
        assert app.read("offer", first.offer_id) is None and app.read("offer", second.offer_id) == second
        assert controller._cell(first.manifest_sha256)["revoked_reason"] == "Relay refused offer"
        assert controller._cell(second.manifest_sha256)["revoked_reason"] is None


@pytest.fixture
def public_pilot(approved_campaign, tmp_path, public_config, prepare):
    from prismaquant import pact_campaign_reconcile as campaign

    _, manifest = approved_campaign
    pins = prepare(manifest)["publication"]
    edges = {"capture": (), "wire[pilot]": ("capture",), "wire[expert]": ("capture",),
             "wire": ("wire[pilot]", "wire[expert]"), "stage1": ("wire",), "solve": ("stage1",),
             "stage4": ("solve",), "verify": ("stage4",)}
    base = campaign.CampaignGraph({n: campaign.Node(("worker", n), p) for n, p in edges.items()}, root=tmp_path,
        prepare=lambda n, p: p, accept=campaign.accept, store=campaign.CampaignStore)
    jobs = ("qwen_depth_gate", "expert_prep", "verify_queue", "trusted_fallback", "mode_a")
    pilot = campaign.FederatedPilot(family=campaign.DagModelFamily.QWEN4_WIRE_CATALOG, depth_pilots=("wire[pilot]",),
        experts={"wire[expert]": manifest}, nodes={n: campaign.Node(("trusted", n)) for n in jobs},
        controller=dict(public_config, max_generations=1), verifier_public_key=PUBLIC,
        prepare=lambda *_: {}, accept=lambda *_: pins)

    def bind(graph, *_):
        prep, name = f"expert_prep[{manifest.sha256}]", f"federated_collect[{manifest.sha256}.0]"
        accepted = graph.accept("expert_prep", dict(manifest=asdict(manifest)), tmp_path)
        parent = SimpleNamespace(spec=SimpleNamespace(node_key="a" * 64))
        return graph.bind(name, {prep: parent}, {prep: accepted})

    return base, pilot, bind


@pytest.fixture
def remote_pilot(public_pilot):
    from prismaquant import pact_campaign_reconcile as campaign

    _, pilot, bind = public_pilot
    manifest, = pilot.experts.values()
    queue = wire.TrustClass.TRUSTED_REMOTE_FLEET
    worker = wire.WorkerIdentity(WORKER_ID, queue, (manifest.operation,))
    config = dict(keys={queue: CONTROLLER}, workers=[(worker, PUBLIC)], object_root=pilot.controller["object_root"],
                  project_url=pilot.controller["project_url"])
    jobs = ("dsv41_solve", "dsv41_export", "dsv41_served", "shipcard")
    nodes = pilot.nodes | {name: campaign.Node(("trusted", name)) for name in jobs}
    return replace(pilot, queue=queue, family=campaign.DagModelFamily.DSV41_UNIT_JSON, controller=config,
                   nodes=nodes, experts={"dsv41_encode[expert]": manifest}), bind


def test_relay_queue_policies(remote_pilot, public_pilot):
    from prismaquant import pact_campaign_reconcile as campaign

    pilot, _ = remote_pilot
    settings = dict(origin="https://relay.example.org", staging_origin="https://stage.example.org")
    client, config = campaign._public_relay(pilot, settings)
    assert client.queue == pilot.queue and not config["allow_public_enrollment"] and config["mint_upload_tokens"]
    assert "campaign_registry" not in config
    with pytest.raises(ValueError, match="BOINC"):
        campaign._public_relay(replace(pilot, boinc_submitter=object()), settings)
    mixed = pilot.controller["keys"] | {wire.TrustClass.PUBLIC_VOLUNTEER: WORKER}
    for change in (dict(workers=[]), dict(allow_public_enrollment=True), dict(keys=mixed)):
        with pytest.raises(ValueError, match="static worker keys"):
            campaign._public_relay(replace(pilot, controller=pilot.controller | change), settings)
    manifest, = pilot.experts.values()
    other = replace(manifest, binding=replace(manifest.binding, campaign_id="other")).signed(CONTROLLER)
    with pytest.raises(ValueError, match="one approved campaign"):
        campaign._public_relay(replace(pilot, experts=pilot.experts | {"other": other}), settings)
    with pytest.raises(ValueError, match="relay sender"):
        campaign._public_relay(replace(pilot, controller=dict(pilot.controller, send=pytest.fail)), settings)
    with pytest.raises(ValueError, match="signing key"):
        campaign._public_relay(replace(pilot, experts={"bad": manifest.signed(WORKER)}), settings)
    _, public, _ = public_pilot
    with pytest.raises(ValueError, match="registry"):
        campaign._public_relay(replace(public, controller=dict(public.controller, campaign_registry=None)), settings)
    changed = replace(manifest, computation=replace(manifest.computation, candidate_rate_menu=(1,))).signed(CONTROLLER)
    with pytest.raises(PermissionError, match="active campaign"):
        campaign._public_relay(replace(public, experts={"changed": changed}), settings)
    campaign._public_relay(replace(pilot, experts={"changed": changed},
                                   controller=dict(pilot.controller, campaign_registry=public.controller["campaign_registry"])),
                           settings)


@pytest.fixture
def mixed_controller(public_config, staging, tmp_path):
    keys = public_config["keys"] | {wire.TrustClass.TRUSTED_REMOTE_FLEET: WORKER}
    config = dict(public_config, keys=keys, staging_store=staging, mint_upload_tokens=True)
    with controller_backend(tmp_path, config) as backend:
        yield backend.v2


@pytest.mark.parametrize("bound", [wire.TrustClass.TRUSTED_REMOTE_FLEET, wire.TrustClass.PUBLIC_VOLUNTEER])
def test_relay_rejects_other_queue(mixed_controller, approved_campaign, bound):
    controller = mixed_controller
    _, manifest = approved_campaign
    foreign, = controller.keys.keys() - {bound}
    destination = manifest.binding.campaign_id, "https://relay.example.org"
    with pytest.raises(ValueError, match="missing staging store"):
        controller.bind_relay(*destination, bound)
    controller.staging_store.origin = "https://meter.example.org"
    with pytest.raises(ValueError, match="unknown relay queue"):
        controller.bind_relay(*destination, wire.TrustClass.TRUSTED_FLEET)
    controller.bind_relay(*destination, bound)
    with pytest.raises(ValueError, match="wrong relay queue"):
        controller.offer(manifest.signed(controller.keys[foreign]), foreign)
    with pytest.raises(ValueError, match="wrong relay queue"):
        controller.pending_staging_acks(foreign)
    with pytest.raises(ValueError, match="wrong relay queue"):
        controller.consume_relay_messages([], queue=foreign)
    with pytest.raises(ValueError, match="another relay or campaign"):
        controller.bind_relay(*destination, foreign)
    assert controller.pending_staging_acks(bound) == []


@pytest.mark.parametrize("insert", [
    "INSERT INTO v2_cells(queue,campaign,id) VALUES(?,'pilot','cell')",
    """INSERT INTO v2_outbound(queue,kind,message) VALUES(?,'ack','{"ack":[]}')""",
    "INSERT INTO v2_staging_acks(queue,object_key) VALUES(?,'candidate/pilot/cell')",
])
def test_relay_rejects_unbound_public_rows(mixed_controller, insert):
    controller = mixed_controller
    controller.staging_store.origin = "https://meter.example.org"
    with controller.db:
        controller.sql(insert, (wire.TrustClass.PUBLIC_VOLUNTEER,))
    with pytest.raises(ValueError, match="cannot assign unbound deliveries to a relay"):
        controller.bind_relay("pilot", "https://relay.example.org", wire.TrustClass.TRUSTED_REMOTE_FLEET)


def test_remote_dsv41_dag_stages_collects_and_verifies(remote_pilot, expert, staging, golden, tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file
    from prismaquant import pact_campaign_reconcile as campaign, pq_worker_daemon_v2 as daemon
    from prismaquant.pq_worker_sandbox import SandboxLauncher

    pilot, bind = remote_pilot
    manifest, = pilot.experts.values()
    _, inputs, numeric, _, run_child = expert
    edges = {"dsv41_capture": (), "dsv41_depth_gate": ("dsv41_capture",),
             "dsv41_encode[expert]": ("dsv41_depth_gate",), "dsv41_encode": ("dsv41_encode[expert]",),
             "dsv41_b2": ("dsv41_encode",)}
    base = campaign.CampaignGraph({n: campaign.Node(("worker", n), p) for n, p in edges.items()}, root=tmp_path,
        prepare=lambda n, p: p, accept=campaign.accept, store=campaign.CampaignStore)
    seed = tmp_path / "verifier"
    seed.write_bytes(bytes(range(64, 96)))
    monkeypatch.setattr(campaign.dag_flux_backend.flux, "verifier_seed_file", lambda: seed)
    reference = tmp_path / "reference.safetensors"
    save_file({k: torch.zeros((16, 16)) for k in (*wire.EXPERT_ROLE_ORDER, "h13", "h2")}, str(reference))
    pins = pilot.accept("expert_prep", {}, tmp_path) | dict(reference=campaign._file(reference))
    leaves = {role: "leaf." + role for role in wire.EXPERT_ROLE_ORDER}
    staging.origin = "https://meter.example.org"
    with ExitStack() as stack:
        stack.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        app = stack.enter_context(closing(KeylessRelayV2(MINT.public_key, {WORKER_ID: PUBLIC}, clock=staging.clock)))
        pilot = replace(pilot, relay_client=relay_client(app, pilot.queue), staging_store=staging,
                        verifier_public_key=wire.ed25519_public_key(seed.read_bytes()), accept=lambda *_: pins,
                        prepare=lambda *_: dict(runtime=asdict(manifest.software), leaf_ids=leaves))
        state = tmp_path / "state"
        fleet, store = campaign._fleet_backend(stack, None, {}, state, pilot=pilot)
        backend = fleet.federated
        controller, pump = backend.v2, backend.relay_pump
        controller.clock = app.clock
        assert store is staging and controller.registry is None and pump.boinc is None
        assert controller.mint_upload_tokens and not controller.allow_public_enrollment
        graph = campaign.federated_pilot_graph(base, pilot, controller=controller, max_failures=1, max_row_rel_frob=2.)
        bound = bind(graph)
        spec = bound.request["spec"]
        keys, publication = spec["sidecar_keys"], spec["publication"]
        assert spec["queue"] == pilot.queue and set(keys) == {"GRAM_H13", "GRAM_H2"}
        assert publication.keys() == {"input_manifest", "numeric_contract", *keys}
        for wrong, error in ((dict(publication=None), "missing prepared"), (dict(sidecar_keys=None), "wrong prepared"),
                             (dict(sidecar_keys={}), "wrong prepared"),
                             (dict(publication=dict(publication, numeric_contract=pins["input_manifest"])), "metadata pin")):
            with pytest.raises(ValueError, match=error):
                controller.offer(manifest, pilot.queue, **(dict(publication=publication, sidecar_keys=keys) | wrong))
        job = backend.submit(bound.attempt(1, write=True), after=("a" * 64 + "/1/prep",))
        other = RelayClient("https://other.example.org", CONTROLLER, queue=pilot.queue, transport=pytest.fail)
        changed = replace(manifest, binding=replace(manifest.binding, campaign_id="other")).signed(CONTROLLER)
        with pytest.raises(ValueError, match="wrong relay campaign"):
            controller.offer(changed, pilot.queue)
        for foreign in (replace(pilot, relay_client=other), replace(pilot, experts={"dsv41_encode[expert]": changed})):
            with pytest.raises(ValueError, match="another relay or campaign"):
                campaign._fleet_backend(stack, None, {}, state, pilot=foreign)
        assert pump.tick()["flushed"] and set(staging.list()) == set(keys.values())
        bundle, = app.offers(manifest.binding.campaign_id, b"")["offers"]
        offer = wire.BoincWorkOfferRef.parse(bundle["offer"])
        grants = []

        def grant(_):
            result = pump.tick()
            assert not result["refused"] and len(result["grants"]) == 1
            grants.extend(result["grants"])

        cap = wire.HardwareCapabilityRecord.parse(golden["capability"])
        probe = SimpleNamespace(sample=lambda: daemon.GpuSample(20, 40, 80, ()))
        launcher = SandboxLauncher(MINT.public_key, PUBLIC, cap, probe, client_version="2.1.0", trust_class=pilot.queue,
                                   gpu_device_num=0, clock=app.clock, sleep=grant, test_runner=run_child)
        worker = daemon.VolunteerSupervisorV2(launcher, worker_network(app, staging), WORKER, progress_dir=tmp_path / "progress")
        claims = worker.execute(manifest, inputs, daemon._enroll(worker, manifest.binding, NOW),
                                controller_utc_s=NOW, numeric_contract=numeric, offer=offer)
        lease, = grants
        assert lease.binding_mode == "DIRECT" and lease.boinc_offer_id_or_none is None
        assert len(claims) == 2 and len(pump.tick()["collected"]) == 6
        assert backend.poll([job.submission_id])[job.submission_id].state == "SUCCEEDED"
        collected = bound.verify(graph.nodes[bound.request["name"]], job, graph.accept, install=False)
        parents = {bound.request["name"]: collected, f"expert_prep[{manifest.sha256}]": pins}
        verify = graph.prepare(f"verify_queue[{manifest.sha256}.0]", parents)
        assert verify["dsv41"] and verify["controller_key"] == MINT.public_key.hex()
        verdict = campaign._verify_job(verify)
        assert verdict["state"] == "VERIFIED" and len(verdict["receipts"]) == 6
        (tmp_path / "verdict.json").write_bytes(wire.codec.encoded(verdict))
        graph.accept("verify_queue", verify, tmp_path)
        assert controller._cell(manifest.sha256)["winner"] == lease.attempt_id


def test_dry_run_uses_live_collection_key_and_staging_ceiling(public_pilot, tmp_path, monkeypatch):
    from prismaquant import pact_campaign_reconcile as campaign

    base, pilot, bind = public_pilot
    state = tmp_path / "state"
    settings = dict(origin="https://relay.example.org", staging_origin="https://stage.example.org",
                    max_single_upload_bytes=544)
    profile = dict(federated=dict(relay_v2=settings, max_unit_failures=1))
    docs = dict(execution=profile, gpu_admission=None)
    monkeypatch.setattr(campaign, "_family", lambda *_: (b"{}", docs, lambda *_: base, "verify", ["verify"]))
    monkeypatch.setattr(campaign.dag_flux_backend.flux, "_source_git", lambda *_: "a" * 40)
    monkeypatch.setattr(campaign, "_preview_campaign", bind)

    def preview():
        return campaign.run_campaign(tmp_path / "recipe", tmp_path / "out", dry_run=True,
                                     federated_state_dir=state, pilot=pilot)

    job = preview()
    assert "numeric_contract" in job.request["spec"]["publication"] and not state.exists()
    with ExitStack() as stack:
        fleet, _ = campaign._fleet_backend(stack, None, profile, state, pilot=pilot)
        live = bind(campaign.federated_pilot_graph(base, pilot, controller=fleet.federated.v2, max_failures=1))
    assert job.spec.node_key == live.spec.node_key and job.request == live.request
    settings["max_single_upload_bytes"] = 543
    with pytest.raises(ValueError, match="Gram exceeds staging ceiling"):
        preview()


@pytest.mark.parametrize("expert", ["priors"], indirect=True)
@pytest.mark.parametrize("boinc", [False, True])
def test_public_pilot_stages_before_offer_and_publishes_only_aggregates(
        approved_campaign, expert, golden, tmp_path, clock, boinc, schedules, public_pilot):
    from prismaquant import pact_campaign_reconcile as campaign
    from prismaquant.dag_federated_local_staging import LocalStagingStore

    base, pilot, bind = public_pilot
    _, manifest = approved_campaign
    _, inputs, numeric, data, _ = expert
    queue, binding = wire.TrustClass.PUBLIC_VOLUNTEER, manifest.binding
    roles = {"GRAM_H13", "GRAM_H2", "PRIOR_H13", "PRIOR_H2"}
    mode, digest = "BOINC_WEAK_KEY", "d" * 64
    calls, submitted = [], []
    with ExitStack() as stack:
        now = lambda: clock[0]
        store = stack.enter_context(closing(LocalStagingStore(tmp_path / "staging", MINT.public_key, clock=now)))
        app = stack.enter_context(closing(relay_module.create_relay_app(tmp_path / "relay.db", bindings=[binding],
            controller_keys=MINT.public_key, account_links=[(mode, digest, WORKER_ID)], clock=now)))
        client = relay_client(app)
        transport = client.transport

        def traced(method, url, headers, body):
            assert str(tmp_path).encode() not in body and b"request.json" not in body
            calls.append(url.rsplit("/", 1)[1])
            if calls[-1] == "offer":
                assert app.dispatch("GET", "/v2/inputs/" + inputs.sha256) == inputs.canonical_bytes()
                assert app.dispatch("GET", "/v2/contracts/" + hashlib.sha256(numeric).hexdigest()) == numeric
                assert len(store.list_keys()["keys"]) == 4
            return transport(method, url, headers, body)

        client.transport = traced
        submitter = SimpleNamespace(submit_workunit=lambda argv, bundle: submitted.append(wire.loads(bundle)),
                                    cancel_workunit=submitted.append)
        pilot = replace(pilot, staging_store=store, relay_client=client, boinc_submitter=submitter if boinc else None)
        with pytest.raises(ValueError, match="staging store"):
            campaign._public_relay(replace(pilot, staging_store=None), {})
        with pytest.raises(ValueError, match="signing key"):
            campaign._public_relay(replace(pilot, controller=pilot.controller | dict(keys={queue: WORKER})), {})
        remote = replace(pilot, staging_store=None)
        opts = dict(staging_origin="https://staging.example.org")
        for settings, limit in ((opts, 256 << 20), (opts | dict(staging_kind="r2"), 100 << 20),
                                (opts | dict(max_single_upload_bytes=700), 700)):
            _, resolved = campaign._public_relay(remote, settings)
            assert resolved["staging_store"].config.max_single_upload_bytes == limit
        with pytest.raises(ValueError, match="staging binding"):
            campaign._public_relay(remote, dict(staging_origin="https://RELAY.example.org:443"))
        fleet, _ = campaign._fleet_backend(stack, None, {}, tmp_path / "state", pilot=pilot)
        backend = fleet.federated
        controller, pump = backend.v2, backend.relay_pump
        controller.clock = now
        assert controller.allow_public_enrollment and controller.mint_upload_tokens
        bound = bind(campaign.federated_pilot_graph(base, pilot, controller=controller, max_failures=1))
        keys = bound.request["spec"]["sidecar_keys"]
        assert set(keys) == roles and len(set(keys.values())) == 4
        backend.submit(bound.attempt(1, write=True), after=("a" * 64 + "/1/prep",))
        assert wire.loads(controller._cell(manifest.sha256)["sidecar_keys"]) == keys
        with ExitStack() as services:
            pump.start(services)
            heartbeat, interval = schedules["relay-time"]
            assert 0 < interval <= 20
            heartbeat()
            schedules["relay-pump"][0]()
            assert pump.failure is None and calls[:5] == ["time", "poll", "input", "contract", "offer"]
        assert not schedules
        offer = app.dispatch("GET", "/v2/offers/" + binding.campaign_id)["offers"][0]["offer"]
        assert [s["offer_ref"] for s in submitted] == ([offer] if boinc else [])
        cap = wire.HardwareCapabilityRecord.parse(golden["capability"])
        consent = replace(wire.VolunteerCampaignConsent.parse(golden["consent"]), campaign_id=binding.campaign_id,
                          accepted_utc_s=NOW).signed(WORKER)
        registration = enroll.EnrollmentRequest(PUBLIC.hex(), queue, mode, consent, digest, capability=cap).signed(WORKER)
        app.dispatch("POST", "/v2/enroll/register", asdict(registration))
        start = wire.SupervisorStartRequest(offer["offer_id"], manifest.sha256, WORKER_ID, consent.sha256,
                                            cap.sha256, NOW, "2" * 32).signed(WORKER)
        app.submit("start", asdict(start))
        clock[0] += 15
        lease, = pump.tick()["grants"]
        assert app.read("time", "clock").utc_s == now()
        reply = app.submit("start", asdict(start))
        assert reply["upload_tokens"].keys() == roles | lease.expected_rate_bytes_map.keys()
        for role in roles:
            assert b"".join(store.access("GET", reply["upload_tokens"][role])) == data[role]
        status = app.read("status", binding.campaign_id)
        assert status.authentic(MINT.public_key) and status.active_hardware_class_counts == {"sm_121a": 1}
        assert status.total_cells == 1 and status.completed_cells == 0
        assert WORKER_ID.encode() not in status.canonical_bytes()
        for table in ("published", "inbox", "workers", "consents", "capabilities"):
            assert all(not isinstance(v, bytes) for row in app.db.execute(f"SELECT * FROM {table}") for v in row)
        if boinc:
            failure = wire.LeaseFailureReportV2(WORKER_ID, lease.sha256, lease.attempt_id, "IO_ERROR", 1, 10)
            app.submit("fail", asdict(failure.signed(WORKER)))
            clock[0] += 15
            assert pump.tick()["reports"] and "offer_cancel" in calls
            assert app.read("offer_cancel", offer["offer_id"]).authentic(MINT.public_key)
            assert submitted[-1:] == [offer["boinc_wu_name"]]
        else:
            for label in lease.expected_rate_bytes_map:
                claim, raw = candidate(lease, manifest, label)
                store.put(reply["upload_tokens"][label], raw, content_length=len(raw), wire_sha256=claim.upload.wire_sha256)
                app.submit("claim", asdict(claim))
            clock[0] += 15
            assert len(pump.tick()["collected"]) == 6 and not client.poll()
            for _ in lease.expected_rate_bytes_map:
                client.flush_staging_ack(controller)
            assert set(store.list_keys()["keys"]) == set(keys.values())
            assert app.read("status", binding.campaign_id).completed_cells == 1
            controller.verified(manifest.sha256, lease.attempt_id, True)
            clock[0] += 15
            assert pump.tick()["flushed"] and app.read("status", binding.campaign_id).verified_cells == 1
        assert app.read("status", binding.campaign_id).active_hardware_class_counts == {}
