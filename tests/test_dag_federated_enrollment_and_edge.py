"""One CPU and 256 MiB per worker, or 1 GiB for DSV4.1 verification. No network or GPU."""

import asyncio
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, replace
import hashlib
from http.client import HTTPResponse
from io import BytesIO
from itertools import count
from pathlib import Path
import tomllib
from types import SimpleNamespace

import pytest

from prismaquant import dag_federated_enrollment as enroll, dag_federated_protocol as wire
from prismaquant import dag_federated_relay as relay_module
from prismaquant.dag_federated_r2_meter import (
    DurableObjectMeterSimulator, R2MeterError, R2MeteredTokenMint, R2SpendCeilingConfig,
    R2StagingReaper, verify_r2_capability_token,
)
from prismaquant.dag_federated_relay import KeylessRelayV2, RELAY_POLL_TYPE
from prismaquant.digests import bytes_sha256hex
from prismaquant.federated_relay_client import RelayClient, RelayPump, StagingClient
from tests.dag_fixtures.federated_expert import (
    CONTROLLER, MINT, NOW, approved_campaign, golden, prepare, public_config,
)


ROOT = Path(__file__).parents[1]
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


@pytest.fixture
def registry(golden, tmp_path, clock, monkeypatch):
    ids = count(1)
    monkeypatch.setattr(enroll, "secrets", SimpleNamespace(token_hex=lambda n: f"{next(ids):0{2*n}x}"))
    binding = wire.PublicCampaignBinding.parse(golden["manifest"]["binding"])
    with closing(enroll.EnrollmentRegistry(tmp_path / "registry.db", clock=lambda: clock[0], difficulty_bits=5,
                                           enrollments_per_minute=1, bindings=[binding])) as registry:
        yield registry


def proof(challenge, *, bits=None, public=PUBLIC):
    # Find an exact bit boundary with a separate hash oracle.
    target = bits if bits is not None else challenge.difficulty_bits
    for i in range(10000):
        fields = dict(challenge_id=challenge.challenge_id, worker_public_key_hex=public.hex(), nonce=f"{i:032x}")
        digest = hashlib.sha256(wire.codec.encoded(fields)).digest()
        if 256 - int.from_bytes(digest, "big").bit_length() == target:
            return enroll.PowSolution(**fields)
    pytest.fail("no solution in the fixed test range")


def anonymous(golden, solution):
    return enroll.EnrollmentRequest(PUBLIC.hex(), "PUBLIC_VOLUNTEER", "ANONYMOUS_POW",
                                    golden["consent"], pow_solution=solution).signed(WORKER)


def test_challenge_single_use_exact_bits_binding_expiry_and_scaling(registry, clock, golden):
    with pytest.raises(ValueError):
        enroll.EnrollmentRegistry(challenge_ttl_s=301)
    assert registry.db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    challenge = registry.challenge(IP)
    assert challenge.difficulty_bits == 5 and challenge.expires_utc_s - NOW <= 300
    assert IP.encode() not in challenge.canonical_bytes()
    weak = proof(challenge, bits=4)
    assert not weak.solves(challenge)
    with pytest.raises(wire.WorkerRefused):
        registry.register(anonymous(golden, weak), IP)
    valid = anonymous(golden, proof(challenge))
    with pytest.raises(wire.WorkerRefused):
        registry.register(valid, "192.0.2.2")
    clock[0] = challenge.expires_utc_s
    with pytest.raises(wire.WorkerRefused):
        registry.register(valid, IP)
    current = registry.challenge(IP)
    request = anonymous(golden, proof(current))
    assert registry.register(request, IP) == WORKER_ID
    assert registry.public_key(WORKER_ID) == PUBLIC
    with pytest.raises(wire.WorkerRefused):
        registry.register(request, IP)
    # A second key cannot reuse the same challenge with fresh work.
    other = bytes([9]) * 32
    key = wire.ed25519_public_key(other)
    consent = replace(request.consent, worker_key_id=wire.worker_key_id_from_public_key(key)).signed(other)
    replay = replace(request, consent=consent, worker_public_key_hex=key.hex(),
                     pow_solution=proof(current, public=key)).signed(other)
    with pytest.raises(wire.WorkerRefused, match="consumed"):
        registry.register(replay, IP)
    pending = registry.challenge(IP)
    assert pending.difficulty_bits == 6
    clock[0] += 60
    assert registry.challenge(IP).difficulty_bits == 6
    clock[0] = pending.expires_utc_s + 60
    assert registry.challenge(IP).difficulty_bits == 5


def test_open_challenge_limit_and_proof_before_signatures(registry, golden, clock, monkeypatch):
    with pytest.raises(ValueError):
        enroll.EnrollmentRegistry(max_open_challenges=0)
    with closing(enroll.EnrollmentRegistry(clock=registry.clock, max_open_challenges=2,
                                           difficulty_bits=5, enrollments_per_minute=1)) as reg:
        first = reg.challenge(IP)
        assert first.difficulty_bits == 5 and reg.challenge("192.0.2.2").difficulty_bits == 6
        with pytest.raises(wire.WorkerRefused, match="challenge limit"):
            reg.challenge(IP)
        clock[0] = first.expires_utc_s
        assert reg.challenge(IP).difficulty_bits == 5

    challenge = registry.challenge(IP)
    weak = anonymous(golden, proof(challenge, bits=4))
    valid = anonymous(golden, proof(challenge))
    monkeypatch.setattr(wire, "verify_dsse_ed25519", lambda *args: pytest.fail("signature before proof"))
    with pytest.raises(ValueError, match="client bucket"):
        registry.register(valid)
    for request, bucket in ((weak, IP), (valid, "192.0.2.2")):
        with pytest.raises(wire.WorkerRefused, match="invalid proof"):
            registry.register(request, bucket)
    clock[0] = challenge.expires_utc_s
    with pytest.raises(wire.WorkerRefused, match="invalid proof"):
        registry.register(valid, IP)


def test_challenge_expires_during_signature_checks(registry, golden, clock, monkeypatch):
    challenge = registry.challenge(IP)
    request = anonymous(golden, proof(challenge))
    authentic = enroll.EnrollmentRequest.authentic

    def delayed(request, key):
        clock[0] = challenge.expires_utc_s
        return authentic(request, key)

    monkeypatch.setattr(enroll.EnrollmentRequest, "authentic", delayed)
    with pytest.raises(wire.WorkerRefused, match="invalid proof"):
        registry.register(request, IP)
    assert registry.public_key(WORKER_ID) is None


def test_only_signed_public_enrollment_with_matching_publisher(registry, golden):
    challenge = registry.challenge(IP)
    record = anonymous(golden, proof(challenge))
    legacy = wire.loads(record.canonical_bytes())
    assert "capability" not in legacy and enroll.EnrollmentRequest.parse(legacy).authentic(PUBLIC)
    for fields in (dict(trust_class="TRUSTED_REMOTE_FLEET"), dict(trust_class="TRUSTED_FLEET"),
                   dict(consent=None), dict(pow_solution=None), dict(account_key_digest_sha256="a" * 64),
                   dict(password="secret"), dict(worker_public_key_hex="b" * 64)):
        with pytest.raises(ValueError):
            enroll.EnrollmentRequest.parse(asdict(record) | fields)
    for fields in (dict(campaign_id="other"), dict(campaign_leader_id="other"), dict(worker_key_id="wk-other"),
                   dict(public_target_hf_repo="elsewhere/model"), dict(public_source_hf_repo="elsewhere/model"),
                   dict(upstream_open_license="MIT"), dict(accepted_utc_s=NOW + 1)):
        consent = replace(record.consent, **fields).signed(WORKER)
        with pytest.raises(wire.WorkerRefused):
            registry.register(replace(record, consent=consent).signed(WORKER), IP)
    for invalid in (record.signed(CONTROLLER), replace(record, consent=record.consent.signed(CONTROLLER)).signed(WORKER)):
        with pytest.raises(wire.WorkerRefused):
            registry.register(invalid, IP)
    assert registry.public_key(WORKER_ID) is None
    assert registry.register(record, IP) == WORKER_ID


def publish_offer(app, golden):
    app.push("offer", dict(offer=golden["boinc_offer"], manifest=golden["manifest"]))


def poll_request(nonce, ack=()):
    doc = dict(protocol=wire.PROTOCOL_V2, issued_utc_s=NOW, nonce=f"{nonce:032x}", ack=list(ack))
    signature = wire.sign_dsse_ed25519(RELAY_POLL_TYPE, wire.codec.encoded(doc), CONTROLLER)
    return dict(doc, signature=signature)


def poll(app, nonce=1, ack=()):
    return app.poll(poll_request(nonce, ack))


@pytest.mark.parametrize("mode", ["BOINC_WEAK_KEY", "SCIENCE_UNITED"])
def test_account_bridge_requires_link_and_revokes_digest(mode, golden, tmp_path):
    raw, salt = b"private-account-credential", bytes(range(16))
    digest = enroll.account_key_digest(mode, salt, raw)
    assert digest != enroll.account_key_digest(mode, salt[::-1], raw)
    assert digest != enroll.account_key_digest("SCIENCE_UNITED" if mode == "BOINC_WEAK_KEY" else "BOINC_WEAK_KEY",
                                               salt, raw)
    request = enroll.EnrollmentRequest(PUBLIC.hex(), "PUBLIC_VOLUNTEER", mode, golden["consent"], digest).signed(WORKER)
    path = tmp_path / "account.db"
    binding = wire.PublicCampaignBinding.parse(golden["manifest"]["binding"])
    other = bytes([8]) * 32
    key = wire.ed25519_public_key(other)
    other_id = wire.worker_key_id_from_public_key(key)
    links = [(mode, digest, worker) for worker in (WORKER_ID, other_id)]
    with closing(enroll.EnrollmentRegistry(path, bindings=[binding], account_links=links, clock=lambda: NOW)) as reg:
        with closing(KeylessRelayV2(MINT.public_key, {}, db_path=path, enrollment=reg, clock=lambda: NOW)) as app:
            publish_offer(app, golden)
            with pytest.raises(wire.WorkerRefused):
                reg.register(replace(request, account_key_digest_sha256="1" * 64).signed(WORKER))
            result = app.dispatch("POST", "/v2/enroll/register", asdict(request))
            assert result == dict(id=request.sha256, worker_key_id=WORKER_ID)
            assert poll(app) == [dict(id=request.sha256, kind="register", record=asdict(request))]
            app.push("grant", golden["lease_grant"])
            assert app.submit("start", golden["supervisor_start"])["lease"] == golden["lease_grant"]
            reg.revoke_account(digest)
            with pytest.raises(wire.WorkerRefused):
                app.submit("start", golden["supervisor_start"])
            grant = wire.LeaseTransitionRecord.parse(golden["lease_grant"])
            cancel = replace(grant, transition="REVOKE", transition_seq=1,
                             prev_lease_sha256_or_none=grant.sha256).signed(CONTROLLER)
            assert app.push("cancel", asdict(cancel)) == grant.attempt_id
            consent = replace(request.consent, worker_key_id=other_id).signed(other)
            with pytest.raises(wire.WorkerRefused, match="revoked"):
                reg.register(replace(request, worker_public_key_hex=key.hex(), consent=consent).signed(other))
            assert all(raw not in f.read_bytes() for f in tmp_path.glob("account.db*"))
    with closing(enroll.EnrollmentRegistry(path, bindings=[binding], account_links=links, clock=lambda: NOW)) as reg:
        with pytest.raises(wire.WorkerRefused):
            reg.register(request)


def test_relay_enrollment_consent_rotation_and_worker_revocation(registry, golden):
    with pytest.raises(ValueError, match="cannot mix static worker keys"):
        KeylessRelayV2(MINT.public_key, {WORKER_ID: PUBLIC}, enrollment=registry)
    with closing(KeylessRelayV2(MINT.public_key, {})) as disabled:
        with pytest.raises(KeyError):
            disabled.dispatch("POST", "/v2/enroll/challenge", {})
    with closing(KeylessRelayV2(MINT.public_key, {}, enrollment=registry, clock=registry.clock)) as app:
        publish_offer(app, golden)
        challenge = enroll.PowChallenge.parse(app.dispatch("POST", "/v2/enroll/challenge", {}, IP))
        request = anonymous(golden, proof(challenge))
        app.dispatch("POST", "/v2/enroll/register", asdict(request), IP)
        consent = replace(request.consent, accepted_utc_s=NOW, max_power_watts=80).signed(WORKER)
        app.dispatch("POST", "/v2/enroll/consent", asdict(consent))
        with pytest.raises(wire.WorkerRefused):
            app.dispatch("POST", "/v2/enroll/consent", golden["consent"])
        with pytest.raises(wire.WorkerRefused):
            app.submit("start", golden["supervisor_start"])
        start = replace(wire.SupervisorStartRequest.parse(golden["supervisor_start"]),
                        consent_sha256=consent.sha256).signed(WORKER)
        app.submit("start", asdict(start))
        assert [m["record"] for m in poll(app)] == [asdict(start), asdict(request), asdict(consent)]
        registry.revoke_worker(WORKER_ID)
        with pytest.raises(wire.WorkerRefused):
            app.submit("start", asdict(start))
        with pytest.raises(wire.WorkerRefused):
            registry.register(request, IP)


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


def test_duplicate_registration_requires_authentication(registry, golden):
    with closing(KeylessRelayV2(MINT.public_key, {}, enrollment=registry, clock=registry.clock)) as app:
        request = anonymous(golden, proof(registry.challenge(IP)))
        assert post(app, "register", request.canonical_bytes())[0]["status"] == 200
        assert post(app, "register", request.canonical_bytes())[0]["status"] == 409
        assert post(app, "register", request.signed(CONTROLLER).canonical_bytes())[0]["status"] == 403
        campaign = request.consent.campaign_id
        binding = registry.bindings.pop(campaign)
        assert post(app, "register", request.canonical_bytes())[0]["status"] == 403
        registry.bindings[campaign] = replace(binding, campaign_leader_id="different")
        assert post(app, "register", request.canonical_bytes())[0]["status"] == 403
        registry.bindings[campaign] = binding
        with registry.db:
            registry.db.execute("UPDATE consents SET doc=CAST(doc AS BLOB)")
        assert registry.register(request.consent) == WORKER_ID
        assert registry.db.execute("SELECT typeof(doc) FROM consents").fetchone() == ("text",)
        other = registry.challenge(IP)
        fresh = anonymous(golden, proof(other))
        for invalid in (fresh.signed(CONTROLLER), anonymous(golden, proof(other, bits=4))):
            assert post(app, "register", invalid.canonical_bytes())[0]["status"] == 403
        assert post(app, "register", fresh.canonical_bytes())[0]["status"] == 409
        registry.revoke_worker(WORKER_ID)
        assert post(app, "register", request.canonical_bytes())[0]["status"] == 403
        assert [m["id"] for m in poll(app)] == [request.sha256]


def test_signed_capability_update_and_controller_tick(approved_campaign, expert, golden, tmp_path, clock, staging, prepare):
    from prismaquant import dag_federated_backend as fed

    campaigns, manifest = approved_campaign
    queue, mode, digest = wire.TrustClass.PUBLIC_VOLUNTEER, "BOINC_WEAK_KEY", "1" * 64
    binding, inputs = manifest.binding, expert[1]
    root = tmp_path / "storage_pool/pq-campaigns"
    root.mkdir(parents=True)
    app = relay_module.create_relay_app(tmp_path / "relay.db", bindings=[binding], controller_keys={queue: MINT.public_key},
        account_links=[(mode, digest, WORKER_ID)], clock=lambda: clock[0], max_pending_enrollments=1)
    with closing(app), closing(fed.FederatedPullBackend(tmp_path / "state", clock=app.clock, v2=dict(
            keys={queue: CONTROLLER}, workers=[], project_url=golden["boinc_offer"]["boinc_project_url"],
            object_root=root, campaign_registry=campaigns, staging_store=staging,
            allow_public_enrollment=True, mint_upload_tokens=True))) as backend:
        controller, client = backend.v2, relay_client(app)

        def get(path, status=200, query=b""):
            head, data = post(app, path, method="GET", query=query)
            assert head["status"] == status
            return data["body"]

        assert wire.loads(get("/healthz")) == dict(ok=True, protocol="pq.federated.v2")
        assert not get("/v2/time", 503)
        with pytest.raises(ValueError, match="HTTPS"):
            RelayClient("http://relay.example.org", CONTROLLER)
        with pytest.raises(ValueError, match="acknowledgments"):
            client.poll(["0" * 64] * 65)
        snapshot = wire.PublicCampaignStatusSnapshot(binding.campaign_id, NOW, 60, 0, 0, 0, 2, 1, 10, {})
        assert client.publish_status(snapshot)
        assert wire.PublicCampaignStatusSnapshot.parse(wire.loads(get("/v2/status/" + binding.campaign_id))).authentic(
            MINT.public_key)
        assert client.publish_time(NOW)
        sample = relay_module.ControllerTime.parse(wire.loads(get("/v2/time")))
        assert sample.utc_s == NOW and sample.authentic(MINT.public_key)
        assert client.publish_input(inputs.canonical_bytes())
        assert get("/v2/inputs/" + manifest.input_manifest_sha256) == inputs.canonical_bytes()
        assert not get("/v2/inputs/" + "0" * 64, 404)
        offer = controller.offer(**prepare(manifest))
        other = controller.offer(**prepare(manifest, "second"))
        assert not client.tick(controller)["flushed"]
        assert app.read("offer", offer.offer_id) == offer and app.read("offer", other.offer_id) is None
        assert client.tick(controller)["flushed"]
        path = "/v2/offers/" + binding.campaign_id
        assert not get(path, 400, b"limit=65")
        page = wire.loads(get(path, query=b"limit=1"))
        assert page["offers"] == [wire.loads(wire.codec.encoded(dict(offer=asdict(offer), manifest=asdict(manifest))))]
        last = wire.loads(get(path, query=f"cursor={page['next_cursor']}".encode()))
        assert last["next_cursor"] is None and last["offers"][0]["offer"]["offer_id"] == other.offer_id

        cap = wire.HardwareCapabilityRecord.parse(golden["capability"])
        bad = replace(cap, gpu_isa="sm_86")
        consent = replace(wire.VolunteerCampaignConsent.parse(golden["consent"]), campaign_id=binding.campaign_id,
                          accepted_utc_s=NOW).signed(WORKER)
        request = enroll.EnrollmentRequest(PUBLIC.hex(), queue, mode, consent, digest, capability=bad).signed(WORKER)
        tampered = replace(request, capability=cap)
        assert post(app, "register", tampered.canonical_bytes())[0]["status"] == 403
        assert post(app, "register", request.canonical_bytes())[0]["status"] == 200
        assert post(app, "register", request.canonical_bytes())[0]["status"] == 409
        clock[0] += 1
        update = enroll.CapabilityUpdateRequest(PUBLIC.hex(), cap, clock[0]).signed(WORKER)
        assert post(app, "capability", update.canonical_bytes())[0]["status"] == 429
        assert app.enrollment.latest_capability(WORKER_ID) == bad
        start = wire.SupervisorStartRequest(other.offer_id, other.manifest_sha256, WORKER_ID, consent.sha256,
                                            bad.sha256, clock[0], "2" * 32).signed(WORKER)
        app.submit("start", asdict(start))
        result = client.tick(controller)
        assert result["enrolled"] == [WORKER_ID] and not result["grants"]
        assert "qualified" in result["refused"][0]["error"]
        reply = app.submit("start", asdict(start))
        rejected = wire.StartRejection.parse(reply["rejected"])
        assert rejected.authentic(MINT.public_key) and reply["id"] == start.sha256
        assert (rejected.worker_key_id, rejected.offer_id, rejected.manifest_sha256, rejected.rejected_utc_s) == (
            WORKER_ID, other.offer_id, other.manifest_sha256, clock[0])
        assert client.poll() == []
        assert controller.stored_capability(WORKER_ID, bad.sha256) == bad
        with pytest.raises(ValueError, match="qualified"):
            controller.start(start, consent, bad)
        forged = replace(update, capability=replace(cap, driver_ver="other"))
        assert post(app, "capability", forged.canonical_bytes())[0]["status"] == 403
        invalid = controller.consume_relay_messages([dict(kind="capability_update", record=asdict(forged))])
        assert invalid["refused"][0]["id"] == forged.sha256
        assert controller.stored_capability(WORKER_ID, forged.capability.sha256) is None
        assert post(app, "capability", update.canonical_bytes())[0]["status"] == 200
        assert app.enrollment.capability(WORKER_ID, bad.sha256) == bad
        assert app.enrollment.latest_capability(WORKER_ID) == cap
        app.submit("start", asdict(replace(start, offer_id=offer.offer_id, manifest_sha256=manifest.sha256,
                                          capability_sha256=cap.sha256).signed(WORKER)))
        result = client.tick(controller)
        grant, = result["grants"]
        assert controller.stored_capability(WORKER_ID, cap.sha256) == cap
        assert app.read("lease", grant.attempt_id).trust_class == queue and client.poll() == []
        assert [b["offer"]["offer_id"] for b in wire.loads(get(path))["offers"]] == [other.offer_id]
        clock[0] += 1
        renewal = controller.transition(grant, "RENEW")
        clock[0] = renewal.expires_utc_s
        controller.sweep(manifest.sha256)
        assert client.tick(controller)["flushed"]
        assert app.read("lease", grant.attempt_id).transition == "EXPIRE"
        assert any(b["offer"]["supersedes_offer_id_or_none"] == offer.offer_id
                   for b in wire.loads(get(path))["offers"])
        controller.release_worker(WORKER_ID)
        app.enrollment.revoke_worker(WORKER_ID)
        with pytest.raises(ValueError, match="revoked"):
            controller.ingest_enrollment(update)
        assert post(app, "capability", update.canonical_bytes())[0]["status"] == 403


def test_inbox_refusal_keeps_challenge_and_enrollment_atomic(registry, golden):
    request = anonymous(golden, proof(registry.challenge(IP)))
    body = request.canonical_bytes()
    with closing(KeylessRelayV2(MINT.public_key, {}, db_path=registry.path, enrollment=registry,
                                clock=registry.clock, max_pending_enrollments=0)) as app:
        assert post(app, "register", body)[0]["status"] == 429 and registry.public_key(WORKER_ID) is None
        assert poll(app) == []
    with closing(KeylessRelayV2(MINT.public_key, {}, db_path=registry.path, enrollment=registry, clock=registry.clock,
                                max_pending_enrollments=1, max_pending_total=2, max_pending_per_worker=1)) as app:
        proposal = app.propose(dict(repo_id="example/model", source_commit_sha="1" * 40))
        assert post(app, "register", body)[0]["status"] == 200 and registry.public_key(WORKER_ID) == PUBLIC
        consent = replace(request.consent, accepted_utc_s=NOW).signed(WORKER)
        assert post(app, "consent", consent.canonical_bytes())[0]["status"] == 429
        publish_offer(app, golden)
        start = app.submit("start", golden["supervisor_start"])
        assert [m["id"] for m in poll(app, 2)] == [start["id"], request.sha256, proposal]
        assert [m["id"] for m in poll(app, 3, [request.sha256])] == [start["id"], proposal]
        assert post(app, "consent", consent.canonical_bytes())[0]["status"] == 200
        assert [m["id"] for m in poll(app, 4)] == [start["id"], consent.sha256, proposal]


def test_public_reports_require_matching_published_lease(registry, golden):
    registry.register(anonymous(golden, proof(registry.challenge(IP))), IP)
    lease = wire.LeaseTransitionRecord.parse(golden["lease_grant"])
    failure = wire.LeaseFailureReportV2(WORKER_ID, lease.sha256, lease.attempt_id, "IO_ERROR", 1, 10).signed(WORKER)
    reports = {"claim": wire.WorkerClaimEnvelope.parse(golden["worker_claim"]),
               "yield": wire.LeaseYieldReport.parse(golden["yield_report"]), "fail": failure}
    with closing(KeylessRelayV2(MINT.public_key, {}, enrollment=registry, clock=registry.clock)) as app:
        for kind, report in reports.items():
            with pytest.raises(wire.WorkerRefused, match="unknown lease"):
                app.submit(kind, asdict(report))
        app.push("lease", golden["lease_grant"])
        for kind, report in reports.items():
            with pytest.raises(wire.WorkerRefused, match="unknown lease"):
                app.submit(kind, asdict(replace(report, lease_sha256="0" * 64).signed(WORKER)))
            if kind != "claim":
                with pytest.raises(wire.WorkerRefused, match="unknown lease"):
                    app.submit(kind, asdict(replace(report, attempt_id="other").signed(WORKER)))
            assert app.submit(kind, asdict(report)) == {"id": report.sha256}
        assert [m["kind"] for m in poll(app)] == list(reports)
        cancel = replace(lease, transition="REVOKE", transition_seq=1,
                         prev_lease_sha256_or_none=lease.sha256).signed(CONTROLLER)
        app.push("cancel", asdict(cancel))
        for digest in (lease.sha256, cancel.sha256):
            with pytest.raises(wire.WorkerRefused, match="unknown lease"):
                app.submit("fail", asdict(replace(failure, lease_sha256=digest, reason="NEW_ERROR").signed(WORKER)))


@pytest.mark.parametrize("terminal", ["REVOKE", "EXPIRE", "SUPERSEDE"])
def test_claim_uses_grant_after_renewal_but_reports_require_latest_lease(registry, golden, tmp_path, terminal):
    registry.register(anonymous(golden, proof(registry.challenge(IP))), IP)
    grant = wire.LeaseTransitionRecord.parse(golden["lease_grant"])
    renewal = replace(grant, transition="RENEW", transition_seq=1,
                      prev_lease_sha256_or_none=grant.sha256).signed(CONTROLLER)
    claim = wire.WorkerClaimEnvelope.parse(golden["worker_claim"])
    failure = wire.LeaseFailureReportV2(WORKER_ID, grant.sha256, grant.attempt_id, "IO_ERROR", 1, 10).signed(WORKER)

    def relay():
        return closing(KeylessRelayV2(MINT.public_key, {}, db_path=tmp_path / "relay.db",
                                      enrollment=registry, clock=registry.clock))

    with relay() as app:
        app.push("grant", asdict(grant))
        app.db.execute("DROP TABLE lease_digests")
    with relay() as app:
        app.push("grant", asdict(renewal))
    with relay() as app:
        assert claim.lease_sha256 == grant.sha256
        assert app.submit("claim", asdict(claim)) == {"id": claim.sha256}
        assert app.submit("claim", asdict(claim)) == {"id": claim.sha256}
        assert post(app, "/v2/yield", wire.codec.encoded(golden["yield_report"]))[0]["status"] == 403
        assert post(app, "/v2/fail", failure.canonical_bytes())[0]["status"] == 403
        assert [m["id"] for m in poll(app)] == [claim.sha256]
        cancel = replace(renewal, transition=terminal, transition_seq=2,
                         prev_lease_sha256_or_none=renewal.sha256).signed(CONTROLLER)
        app.push("cancel", asdict(cancel))
        assert app.submit("claim", asdict(claim)) == {"id": claim.sha256}
        assert poll(app, 2, [claim.sha256]) == []
        assert app.submit("claim", asdict(claim)) == {"id": claim.sha256}
        assert poll(app, 3) == []
        upload = replace(claim.upload, wire_sha256="0" * 64)
        for digest in (grant.sha256, renewal.sha256):
            late = replace(claim, lease_sha256=digest, upload=upload).signed(WORKER)
            assert post(app, "/v2/claim", late.canonical_bytes())[0]["status"] == 403


def charge(limiter, address, *headers):
    scope = dict(client=(address, 443), headers=headers)
    return limiter.retry_after(*enroll.client_address(scope, limiter.trust_proxy_headers))


@pytest.mark.parametrize("first,peer,other", [
    (IP, "192.0.2.255", "192.0.3.1"),
    ("2001:db8:1:2::4", "2001:db8:1:ffff::1", "2001:db8:2::1"),
    ("::ffff:192.0.2.1", "192.0.2.2", "192.0.3.1"),
])
def test_prefix_limiter_and_refill(first, peer, other, clock):
    limiter = enroll.EdgeRateLimiter(per_prefix=1, window_s=30, clock=lambda: clock[0])
    assert charge(limiter, first) == 0 and charge(limiter, peer) == 30
    assert charge(limiter, other) == 0
    clock[0] += 29
    assert charge(limiter, first) == 1
    clock[0] += 1
    assert charge(limiter, peer) == 0


def test_exact_address_proxy_asn_and_eviction():
    limiter = enroll.EdgeRateLimiter(per_ip=1, clock=lambda: NOW, max_buckets=4)
    proxy = (b"cf-connecting-ip", b"198.51.100.3")
    assert charge(limiter, IP) == 0 and charge(limiter, "::ffff:" + IP, proxy) == 60
    for i in range(10):
        assert charge(limiter, f"10.0.{i}.1") == 0
    assert len(limiter._buckets) == 4 and charge(limiter, IP) == 0
    trusted = enroll.EdgeRateLimiter(per_ip=1, per_asn=1, trust_proxy_headers=True, clock=lambda: NOW)
    assert charge(trusted, IP) == 0
    assert charge(trusted, IP, proxy, (b"x-asn", b"AS64500")) == 0
    assert charge(trusted, "203.0.113.4", (b"x-asn", b"64500")) == 60
    assert charge(trusted, "203.0.113.4", (b"x-asn", b"64501")) == 0
    with pytest.raises(ValueError):
        charge(trusted, IP, proxy, proxy)


def test_asgi_rate_limit_precedes_body_and_slots(registry):
    limiter = enroll.EdgeRateLimiter(per_ip=1, clock=lambda: NOW)
    with closing(KeylessRelayV2(MINT.public_key, {}, enrollment=registry, rate_limiter=limiter)) as app:
        response, body = post(app, "challenge")
        assert response["status"] == 200
        assert enroll.PowChallenge.parse(wire.loads(body["body"])).issued_utc_s == NOW
        app._slots = None
        response, _ = post(app, "challenge", expect_read=False)
        assert response["status"] == 429 and dict(response["headers"])[b"retry-after"] == b"60"


@pytest.mark.parametrize("separate", [False, True])
def test_controller_rate_limit_is_independent(registry, golden, separate):
    public = enroll.EdgeRateLimiter(per_ip=1, clock=registry.clock)
    controller = enroll.EdgeRateLimiter(per_ip=1, clock=registry.clock) if separate else None
    with closing(KeylessRelayV2(MINT.public_key, {}, enrollment=registry, clock=registry.clock,
                                rate_limiter=public, controller_rate_limiter=controller)) as app:
        assert post(app, "challenge")[0]["status"] == 200
        assert post(app, "challenge", expect_read=False)[0]["status"] == 429
        assert post(app, "/v2/controller/poll", wire.codec.encoded(poll_request(1)))[0]["status"] == 200
        body = wire.codec.encoded(golden["manifest"])
        result = post(app, "/v2/controller/manifest", body, expect_read=not separate)
        assert result[0]["status"] == (429 if separate else 200)


def test_future_lease_hides_tokens_on_both_routes(golden, clock):
    lease = replace(wire.ControllerSignedLeaseGrant.parse(golden["lease_grant"]),
                    issued_utc_s=NOW + 1).signed(CONTROLLER)
    tokens = {label: MINT.for_lease(lease, label) for label in lease.expected_rate_bytes_map}
    with closing(KeylessRelayV2(MINT.public_key, {WORKER_ID: PUBLIC}, clock=lambda: clock[0])) as app:
        app.push("grant", dict(lease=asdict(lease), upload_tokens=tokens))
        for now in (NOW, NOW + 1):
            clock[0] = now
            start = app.dispatch("POST", "/v2/start", golden["supervisor_start"])
            payload = dict(protocol=wire.PROTOCOL_V2, worker_key_id=WORKER_ID, attempt_id=lease.attempt_id,
                           issued_utc_s=now, nonce=f"{now:032x}")
            sig = wire.sign_dsse_ed25519(relay_module.RELAY_TOKENS_TYPE, wire.codec.encoded(payload), WORKER)
            bundle = app.dispatch("POST", "/v2/lease/tokens", dict(payload, signature=sig))
            if now == NOW:
                assert "upload_tokens" not in start and bundle is None
            else:
                assert start["upload_tokens"] == tokens and bundle == dict(lease=asdict(lease), upload_tokens=tokens)


def test_verified_grant_delivery_and_cancellation(golden, tmp_path, clock):
    doc, start = golden["lease_grant"], golden["supervisor_start"]
    lease = wire.ControllerSignedLeaseGrant.parse(doc)
    tokens = {label: MINT.for_lease(lease, label) for label in lease.expected_rate_bytes_map}
    first, second, *_ = tokens
    original = verify_r2_capability_token(tokens[first], MINT.public_key, "PUT", now=NOW)
    del original["op"]
    invalid = [tokens[second], tokens[first].split(".")[0] + "." + "0" * 128, "bad",
               MINT.authorize("GET", NOW + 60, "key"), R2MeteredTokenMint(WORKER).mint(**original)]
    for fields in (dict(expected_byte_size=1), dict(campaign_id="other"), dict(cell_id="other"),
                   dict(upload_token_id="1" * 32), dict(kind="sidecar"), dict(expires_utc_s=NOW),
                   dict(expires_utc_s=lease.expires_utc_s + 1)):
        invalid.append(MINT.mint(**(original | fields)))
    path = tmp_path / "relay.db"

    def relay():
        return closing(KeylessRelayV2(MINT.public_key, {WORKER_ID: PUBLIC}, db_path=path, clock=lambda: clock[0]))

    with relay() as app:
        for bundle in [{}, tokens | {"extra": tokens[first]}, *[tokens | {first: bad} for bad in invalid]]:
            with pytest.raises(ValueError):
                app.push("grant", dict(lease=doc, upload_tokens=bundle))
        expected = dict(id=wire.codec.sha256(start))
        assert app.submit("start", start) == expected
        app.push("grant", doc)
        expected["lease"] = doc
        assert app.dispatch("POST", "/v2/start", start) == expected
        app.push("grant", dict(lease=doc, upload_tokens=tokens))
        app.push("grant", doc)
    with relay() as app:
        result = app.dispatch("POST", "/v2/start", start)
        assert result == expected | dict(upload_tokens=tokens)
        assert wire.ControllerSignedLeaseGrant.parse(result["lease"]) == lease
        cancel = wire.LeaseTransitionRecord(**(doc | dict(transition="REVOKE", transition_seq=1,
                                                        prev_lease_sha256_or_none=lease.sha256))).signed(CONTROLLER)
        app.push("cancel", asdict(cancel))
        assert app.submit("start", start) == dict(id=expected["id"], lease=asdict(cancel))


@pytest.mark.parametrize("route", ["grant", "lease"])
def test_sidecar_and_renewal_tokens_expire_as_one_bundle(route, golden, tmp_path, clock, monkeypatch):
    grant = wire.LeaseTransitionRecord.parse(golden["lease_grant"])
    renewal = replace(grant, transition="RENEW", transition_seq=1, prev_lease_sha256_or_none=grant.sha256,
                      issued_utc_s=NOW + 10, expires_utc_s=NOW + 700).signed(CONTROLLER)
    start = golden["supervisor_start"]
    path = tmp_path / "relay.db"
    key = f"sidecar/{grant.campaign_id}/gram"

    def relay():
        return closing(KeylessRelayV2(MINT.public_key, {WORKER_ID: PUBLIC}, db_path=path, clock=lambda: clock[0]))

    with relay() as app:
        for lease in (grant, renewal):
            tokens = {label: MINT.for_lease(lease, label) for label in lease.expected_rate_bytes_map}
            expiry = lease.issued_utc_s + 5
            for bad in (next(iter(tokens.values())), MINT.authorize("GET", expiry, "sidecar/other/gram"),
                        MINT.authorize("GET", expiry, f"candidate/{grant.campaign_id}/gram"),
                        MINT.authorize("GET", lease.expires_utc_s + 1, key),
                        MINT.authorize("GET", lease.issued_utc_s, key), MINT.authorize("HEAD", expiry, key)):
                with pytest.raises(ValueError):
                    app.push(route, dict(lease=asdict(lease), upload_tokens=tokens | {"GRAM_H13": bad}))
            clock[0] = lease.issued_utc_s
            tokens.update({role: MINT.authorize("GET", expiry, key + role)
                           for role in ("GRAM_H13", "GRAM_H2", "PRIOR_H13", "PRIOR_H2")})
            app.push(route, dict(lease=asdict(lease), upload_tokens=tokens))
            expected = dict(id=wire.codec.sha256(start), lease=asdict(lease))
            network = worker_network(app)
            bundle = network.fetch_lease_tokens(lease, WORKER, issued_utc_s=clock[0])
            assert bundle == dict(lease=asdict(lease), upload_tokens=tokens)
            with monkeypatch.context() as patch:
                patch.setattr(relay_module, "verify_r2_capability_token",
                              lambda *args, **kw: pytest.fail("repeat token verification"))
                for now in (lease.issued_utc_s, expiry - 1):
                    clock[0] = now
                    assert app.dispatch("POST", "/v2/start", start) == expected | dict(upload_tokens=tokens)
                clock[0] = expiry
                assert app.dispatch("POST", "/v2/start", start) == expected
                payload = dict(protocol=wire.PROTOCOL_V2, issued_utc_s=expiry, nonce=f"{expiry:032x}",
                               worker_key_id=WORKER_ID, attempt_id=lease.attempt_id)
                def signed_read(domain):
                    signature = wire.sign_dsse_ed25519(domain, wire.codec.encoded(payload), WORKER)
                    return dict(payload, signature=signature)
                with pytest.raises(wire.WorkerRefused):
                    app.dispatch("POST", "/v2/lease/tokens", signed_read(relay_module.RELAY_LEASE_TYPE))
                assert app.dispatch("POST", "/v2/lease/tokens", signed_read(relay_module.RELAY_TOKENS_TYPE)) is None
            with pytest.raises(R2MeterError, match="expired"):
                app.push(route, dict(lease=asdict(lease), upload_tokens=tokens))
    with relay() as app:
        assert app.dispatch("POST", "/v2/start", start) == expected
        cancel = replace(renewal, transition="REVOKE", transition_seq=2,
                         prev_lease_sha256_or_none=renewal.sha256).signed(CONTROLLER)
        with pytest.raises(ValueError, match="wrong grant rates"):
            app.push(route, dict(lease=asdict(cancel), upload_tokens=tokens))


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


def test_relay_start_supplies_supervisor_gram_reads_and_rate_uploads(registry, golden, tmp_path, expert, prepare):
    from prismaquant.pq_worker_daemon_v2 import GpuSample, VolunteerSupervisorV2
    from prismaquant.pq_worker_sandbox import SandboxLauncher

    manifest, inputs, numeric, data, run_child = expert
    offer = replace(wire.BoincWorkOfferRef.parse(golden["boinc_offer"]),
                    manifest_sha256=manifest.sha256).signed(CONTROLLER)
    lease = replace(wire.ControllerSignedLeaseGrant.parse(golden["lease_grant"]), manifest_sha256=manifest.sha256,
                    expected_rate_bytes_map=manifest.expected_rate_bytes_map).signed(CONTROLLER)
    start = replace(wire.SupervisorStartRequest.parse(golden["supervisor_start"]),
                    manifest_sha256=manifest.sha256).signed(WORKER)
    request = anonymous(golden, proof(registry.challenge(IP)))
    registry.register(request, IP)

    def fetch(entry, binding, *, headers, active):
        active()
        if entry.gram_packing == wire.GramPacking.NONE:
            assert not headers
            return data[entry.role]
        return meter.access("GET", headers["Authorization"].removeprefix("Bearer "))

    def put(token, grant, upload, body):
        assert grant == lease and token == tokens[upload.rate_label]
        meter.put(token, body, content_length=len(body), wire_sha256=upload.wire_sha256)

    with (closing(KeylessRelayV2(MINT.public_key, {}, enrollment=registry, clock=registry.clock)) as app,
          closing(DurableObjectMeterSimulator(R2SpendCeilingConfig(), MINT.public_key, clock=registry.clock)) as meter):
        tokens = {label: MINT.for_lease(lease, label) for label in lease.expected_rate_bytes_map}
        for role, key in prepare(manifest, store=meter)["sidecar_keys"].items():
            tokens[role] = MINT.authorize("GET", lease.expires_utc_s, key)
        app.push("offer", dict(offer=asdict(offer), manifest=asdict(manifest)))
        app.push("grant", dict(lease=asdict(lease), upload_tokens=tokens))
        reply = app.dispatch("POST", "/v2/start", asdict(start))
        probe = SimpleNamespace(sample=lambda: GpuSample(20, 40, 80, ()))
        capability = wire.HardwareCapabilityRecord.parse(golden["capability"])
        launcher = SandboxLauncher(MINT.public_key, PUBLIC, capability, probe, client_version="2.1.0",
                                   gpu_device_num=0, clock=registry.clock, test_runner=run_child)
        network = SimpleNamespace(fetch=fetch, upload=put, accounting=SimpleNamespace(progress=lambda value: None),
                                  fetch_lease_status=worker_network(app).fetch_lease_status,
                                  fetch_software_policy=worker_network(app).fetch_software_policy,
                                  post=lambda kind, record: app.dispatch("POST", "/v2/" + kind, asdict(record)))
        supervisor = VolunteerSupervisorV2(launcher, network, WORKER, progress_dir=tmp_path, meter_tokens=None)
        claims = supervisor.execute(manifest, inputs, request.consent, controller_utc_s=NOW,
                                    numeric_contract=numeric, offer=offer, grant=reply)
        assert meter.r2_calls == {"GET": 2, "PUT": 4}
        assert [c.upload.rate_label for c in claims] == ["URTQ1_KA1_M0000", "URTQ1_KA1_MAAAA"]
        assert [m["id"] for m in poll(app)] == [start.sha256, *(c.sha256 for c in claims)]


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


def test_direct_fleet_start_restart_renew_and_cancel(expert, golden, tmp_path, clock, staging, prepare):
    from prismaquant import pq_worker_daemon_v2 as daemon
    from prismaquant.dag_federated_backend import FederatedPullBackend
    from prismaquant.pq_worker_sandbox import SandboxLauncher

    manifest, inputs, numeric, _, _ = expert
    remote = wire.TrustClass.TRUSTED_REMOTE_FLEET
    worker = wire.WorkerIdentity(WORKER_ID, remote, (manifest.operation,))
    cap = wire.HardwareCapabilityRecord.parse(golden["capability"])
    root = tmp_path / "storage_pool/pq-campaigns"
    root.mkdir(parents=True)
    config = dict(keys={remote: CONTROLLER}, workers=[(worker, PUBLIC)], object_root=root,
                  staging_store=staging, mint_upload_tokens=True,
                  project_url=golden["boinc_offer"]["boinc_project_url"])
    nonces = count(1)
    heads = []

    def now():
        return clock[0]

    def send(queue, seq, kind, message):
        assert queue == remote
        if kind == "ack":
            poll(app, next(nonces), message["ack"])
        else:
            app.push(kind, message)
        return True

    def authorize(_):
        result = controller.consume_relay_messages(poll(app, next(nonces)), queue=remote)
        assert not result["refused"] and len(result["grants"]) == 1
        assert controller.reconcile_outbound(send)

    def interrupt(_):
        saved = daemon._Attempt.load(supervisor.active_path, launcher, manifest.binding.campaign_id)
        heads.append(saved.latest_lease)
        raise ConnectionError("worker interrupted")

    with (closing(FederatedPullBackend(tmp_path / "controller", clock=now, v2=config)) as backend,
          closing(KeylessRelayV2(MINT.public_key, {WORKER_ID: PUBLIC}, clock=now)) as app):
        controller = backend.v2
        offer = controller.offer(queue=remote, **prepare(manifest, store=staging))
        assert controller.reconcile_outbound(send)
        network = worker_network(app, staging)
        probe = SimpleNamespace(sample=lambda: daemon.GpuSample(20, 40, 80, ()))
        launcher = SandboxLauncher(MINT.public_key, PUBLIC, cap, probe, client_version="2.1.0", trust_class=remote,
                                   gpu_device_num=0, clock=now, sleep=authorize, test_runner=interrupt)
        supervisor = daemon.VolunteerSupervisorV2(launcher, network, WORKER, progress_dir=tmp_path / "progress")
        consent = daemon._enroll(supervisor, manifest.binding, NOW)
        args = dict(manifest=manifest, inputs=inputs, consent=consent, numeric_contract=numeric, offer=offer)
        with pytest.raises(ConnectionError, match="interrupted"):
            supervisor.execute(**args, controller_utc_s=now())
        grant, = heads
        assert grant.binding_mode == "DIRECT" and grant.boinc_offer_id_or_none is None and grant.trust_class == remote
        with pytest.raises(ValueError, match="wrong lease binding"):
            public = replace(grant, trust_class="PUBLIC_VOLUNTEER").signed(CONTROLLER)
            app.push("grant", asdict(public))
        start = daemon._Attempt.load(supervisor.active_path, launcher, manifest.binding.campaign_id).start_request
        with pytest.raises(wire.WorkerRefused):
            app.submit("start", asdict(start.signed(CONTROLLER)))
        for action in ("RENEW", "CANCEL"):
            clock[0] += 1
            head = controller.transition(heads[-1], action)
            assert controller.reconcile_outbound(send)
            saved = daemon._Attempt.load(supervisor.active_path, launcher, manifest.binding.campaign_id)
            assert saved.grant.sha256 == grant.sha256
            if action == "RENEW":
                with pytest.raises(ConnectionError, match="interrupted"):
                    supervisor.execute(**args, recovered=saved, controller_utc_s=now())
                assert heads[-1].sha256 == head.sha256 and head.attempt_id == grant.attempt_id
            else:
                assert supervisor.execute(**args, recovered=saved, controller_utc_s=now()) is None
        assert not supervisor.active_path.exists() and len(heads) == 2 and not poll(app, next(nonces))


def test_supervisor_anonymous_enrollment(registry, golden, tmp_path):
    from prismaquant.pq_worker_daemon_v2 import VolunteerSupervisorV2

    binding = wire.PublicCampaignBinding.parse(golden["manifest"]["binding"])
    launcher = SimpleNamespace(worker_key=PUBLIC, worker_id=WORKER_ID, trust_class=wire.TrustClass.PUBLIC_VOLUNTEER,
                               capability=wire.HardwareCapabilityRecord.parse(golden["capability"]))
    with closing(KeylessRelayV2(MINT.public_key, {}, enrollment=registry, clock=registry.clock)) as app:
        supervisor = VolunteerSupervisorV2(launcher, worker_network(app), WORKER, progress_dir=tmp_path)
        with pytest.raises(RuntimeError, match="attempt limit"):
            supervisor.enroll(binding, controller_utc_s=NOW, max_pow_attempts=0)
        request, consent, reply = supervisor.enroll(binding, controller_utc_s=NOW, max_pow_attempts=10000)
        assert reply == dict(id=request.sha256, worker_key_id=WORKER_ID)
        assert request.capability == launcher.capability
        assert request.pow_solution and consent.covers(binding, WORKER_ID, PUBLIC)
        assert registry.public_key(WORKER_ID) == PUBLIC


def test_enrolled_supervisor_collects_metered_rates_across_restart(
        approved_campaign, expert, golden, tmp_path, clock, monkeypatch, prepare):
    from prismaquant import dag_federated_backend as fed, pq_worker_daemon_v2 as daemon
    from prismaquant.dag_federated_prep import sidecars_for_offer
    from prismaquant.pq_worker_sandbox import SandboxLauncher

    campaigns, manifest = approved_campaign
    _, inputs, numeric, _, run_child = expert
    public, binding = wire.TrustClass.PUBLIC_VOLUNTEER, manifest.binding
    mode, digest = "BOINC_WEAK_KEY", enroll.account_key_digest("BOINC_WEAK_KEY", bytes(16), b"account")
    capability = wire.HardwareCapabilityRecord.parse(golden["capability"])
    root = tmp_path / "storage_pool/pq-campaigns"
    root.mkdir(parents=True)
    serial, nonces = count(1), count(1)
    for module in (wire, fed, daemon):
        monkeypatch.setattr(module, "secrets", SimpleNamespace(token_hex=lambda n: f"{next(serial):0{2*n}x}"))

    def now():
        return clock[0]

    def backend():
        return closing(fed.FederatedPullBackend(tmp_path / "state", clock=now, v2=dict(
            keys={public: CONTROLLER}, workers=[], project_url=golden["boinc_offer"]["boinc_project_url"],
            object_root=root, campaign_registry=campaigns, staging_store=meter,
            allow_public_enrollment=True, mint_upload_tokens=True)))

    def send(queue, seq, kind, message):
        assert queue == public
        if kind == "ack":
            poll(app, next(nonces), message["ack"])
        else:
            if kind == "grant":
                lease = wire.LeaseTransitionRecord.parse(message["lease"])
                assert message["upload_tokens"].keys() == lease.expected_rate_bytes_map.keys() | keys.keys()
                for role, key in keys.items():
                    assert message["upload_tokens"][role] == MINT.authorize("GET", lease.expires_utc_s, key)
            app.push(kind, message)
        return True

    def process_start(seconds):
        messages = poll(app, next(nonces))
        assert [m["kind"] for m in messages] == ["start", "consent"]
        result = controller.consume_relay_messages(messages, capability_lookup=lambda req: capability)
        assert result["enrolled"] == [WORKER_ID] and len(result["grants"]) == 1
        assert controller.reconcile_outbound(send)

    with (closing(enroll.EnrollmentRegistry(bindings=[binding], account_links=[(mode, digest, WORKER_ID)],
                                             clock=now)) as registry,
          closing(KeylessRelayV2(MINT.public_key, {}, enrollment=registry, clock=now)) as app,
          closing(DurableObjectMeterSimulator(R2SpendCeilingConfig(), MINT.public_key, clock=now)) as meter):
        probe = SimpleNamespace(sample=lambda: daemon.GpuSample(20, 40, 80, ()))
        launcher = SandboxLauncher(MINT.public_key, PUBLIC, capability, probe, client_version="2.1.0",
                                   gpu_device_num=0, clock=now, sleep=process_start, test_runner=run_child)
        supervisor = daemon.VolunteerSupervisorV2(launcher, worker_network(app, meter), WORKER,
                                                 progress_dir=tmp_path, meter_tokens=None)
        prepared = prepare(manifest, store=meter)
        keys = prepared["sidecar_keys"]
        with backend() as first:
            controller = first.v2
            for invalid in ({"WEIGHT_W1": keys["GRAM_H2"]}, {"GRAM_H2": "sidecar/other/gram"},
                            {"GRAM_H2": f"sidecar/{binding.campaign_id}/gram-é"},
                            {"GRAM_H2": f"sidecar/{binding.campaign_id}/" + "a" * 512}):
                with pytest.raises(ValueError, match="sidecar"):
                    controller.offer(manifest, sidecar_keys=invalid, publication=prepared["publication"])
            offer = controller.offer(**prepared)
            assert controller.reconcile_outbound(send)
            request, original, reply = supervisor.enroll(binding, mode=mode, account_key_digest_sha256=digest,
                                                         controller_utc_s=now())
            assert reply == dict(id=request.sha256, worker_key_id=WORKER_ID)
            for forged in (request.signed(CONTROLLER),
                           replace(request, consent=original.signed(CONTROLLER)).signed(WORKER)):
                with pytest.raises(ValueError):
                    controller.ingest_enrollment(forged)
            assert WORKER_ID not in controller.workers
            result = controller.consume_relay_messages(poll(app, next(nonces)))
            assert result == dict(enrolled=[WORKER_ID], grants=[], reports=[], claims=[], refused=[])
            update = enroll.CapabilityUpdateRequest(PUBLIC.hex(), capability, now()).signed(WORKER)
            registry.update_capability(update)
            assert registry.db.execute("SELECT doc FROM capabilities").fetchone() == (capability.canonical_bytes().decode(),)
            controller.ingest_enrollment(update)
            for table, in first.sql("SELECT name FROM sqlite_master WHERE type='table' "
                                    "AND (name LIKE 'v2_%' OR name='worker_capabilities')"):
                assert "BLOB" not in {col["type"] for col in first.sql(f"PRAGMA table_info({table})")}
                assert all(not isinstance(v, bytes) for row in first.sql(f"SELECT * FROM {table}") for v in row)
            assert controller.ingest_enrollment(request) == WORKER_ID
            with pytest.raises(ValueError, match="conflicting enrollment"):
                controller.ingest_enrollment(replace(request, enrollment_mode="SCIENCE_UNITED").signed(WORKER))
            assert controller.reconcile_outbound(send)
        with backend() as second:
            controller = second.v2
            assert controller.workers[WORKER_ID][1] == PUBLIC
            assert controller.stored_consent(WORKER_ID, binding.campaign_id) == original
            assert controller.stored_capability(WORKER_ID, capability.sha256) == capability
            clock[0] += 1
            consent, reply = supervisor.submit_consent(binding, controller_utc_s=now())
            assert reply["id"] == consent.sha256
            claims = supervisor.execute(manifest, inputs, consent, controller_utc_s=now(),
                                        numeric_contract=numeric, offer=offer)
            assert meter.r2_calls == {"GET": 2, "PUT": 4}
            assert [c.upload.rate_label for c in claims] == ["URTQ1_KA1_M0000", "URTQ1_KA1_MAAAA"]
            with pytest.raises(ValueError, match="stale"):
                controller.ingest_enrollment(original)
            attempt = controller._cell(manifest.sha256)["attempt"]
            lease = controller._head(attempt)
            clock[0] += 1
            renewed = controller.transition(lease, "RENEW")
            assert controller.reconcile_outbound(send)
            assert app.read("lease", attempt) == renewed
            result = controller.consume_relay_messages(poll(app, next(nonces)))
            assert result["claims"] == list(claims)
            assert [m["id"] for m in poll(app, next(nonces))] == [claim.sha256 for claim in claims]

            def fetch(key, token):
                assert key.startswith(f"candidate/{binding.campaign_id}/{manifest.cell_id}/{lease.upload_token_id}/")
                raw = meter.access("GET", token)
                return [raw[:16], raw[16:]]

            def offline(key, token):
                raise ConnectionError

            client = relay_client(app)
            assert not client.tick(controller, fetch_chunk=offline)["collected"]
            assert [m["id"] for m in client.poll()] == [c.sha256 for c in claims]

            def pending(op, token):
                assert op == "ACK"
                doc = verify_r2_capability_token(token, MINT.public_key, "ACK", now=now())
                assert doc["object_key"] == first_key and doc["expires_utc_s"] == now() + 60
                assert controller.one("SELECT path FROM v2_uploads WHERE token=? AND rate=?",
                                      lease.upload_token_id, first_key.split("/")[-1])
                raise ConnectionError

            records = client.tick(controller, fetch_chunk=fetch)["collected"]
            assert [r.wire_sha256 for r in records] == [r.wire_sha256 for c in claims for r in c.upload.roles]
            first_key, second_key = controller.pending_staging_acks(public)
            with monkeypatch.context() as patch:
                patch.setattr(meter, "access", pending)
                client.flush_staging_ack(controller)
            retry = "SELECT retry_count,next_retry_utc_s FROM v2_staging_acks WHERE object_key=?"
            due = now() + 2
            assert tuple(controller.one(retry, first_key)) == (1, due)
            client.flush_staging_ack(controller)
            assert controller.pending_staging_acks(public) == [first_key] and not client.poll()
            assert R2StagingReaper(meter).reap() == [second_key]
            assert controller.reconcile_outbound(send) and not poll(app, next(nonces))
            controller.verified(manifest.sha256, attempt, True)
            assert controller._cell(manifest.sha256)["winner"] == attempt
            assert not controller.commit(manifest.sha256, attempt, trusted_verification_passed=True)

            prepared = prepare(manifest, "next")
            other, keys = prepared["manifest"], prepared["sidecar_keys"]
            offer = controller.offer(**prepared)
            start = wire.SupervisorStartRequest(offer.offer_id, other.sha256, WORKER_ID, consent.sha256,
                                                capability.sha256, now(), wire.mint_boinc_offer_id()).signed(WORKER)
            previous = controller.start(start, consent, capability)
            assert controller.reconcile_outbound(send)
            report = wire.LeaseYieldReport(WORKER_ID, previous.sha256, previous.attempt_id,
                                           "HOST_YIELD", 1, 2, 3).signed(WORKER)
            supervisor.network.post("yield", report)
            state, = controller.consume_relay_messages(poll(app, next(nonces)))["reports"]
            assert state.non_yield_failure_count == 0 and controller.reconcile_outbound(send)
            reoffer = wire.BoincWorkOfferRef.parse(wire.loads(controller._cell(other.sha256)["offer"]))
            keys = sidecars_for_offer(keys, reoffer.offer_generation)
            start = replace(start, offer_id=reoffer.offer_id, nonce=wire.mint_boinc_offer_id()).signed(WORKER)
            active = controller.start(start, consent, capability)
            controller.revoke_account(digest)
            assert controller._head(active.attempt_id).transition == "REVOKE"
            assert controller._cell(other.sha256)["attempt"] is None
            assert controller._cell(manifest.sha256)["winner"] == attempt
            with pytest.raises(ValueError, match="revoked worker"):
                controller.start(replace(start, nonce=wire.mint_boinc_offer_id()).signed(WORKER), consent, capability)
            assert controller.reconcile_outbound(send)
        with backend() as third:
            assert tuple(third.v2.one(retry, first_key)) == (1, due)
            client.flush_staging_ack(third.v2)
            assert third.v2.pending_staging_acks(public) == [first_key]
            clock[0] += 61
            result = client.tick(third.v2, fetch_chunk=offline)
            client.flush_staging_ack(third.v2)
            assert not result["collected"] and not third.v2.pending_staging_acks(public)
            assert R2StagingReaper(meter).reap() == [first_key]
            assert third.v2._cell(manifest.sha256)["winner"] == attempt
            assert WORKER_ID not in third.v2.workers
            with pytest.raises(ValueError, match="revoked worker"):
                third.v2.ingest_enrollment(request)
            seed = bytes([7]) * 32
            public_key = wire.ed25519_public_key(seed)
            other_consent = replace(consent, worker_key_id=wire.worker_key_id_from_public_key(public_key)).signed(seed)
            with pytest.raises(ValueError, match="revoked account"):
                third.v2.ingest_enrollment(replace(request, worker_public_key_hex=public_key.hex(),
                                                   consent=other_consent).signed(seed))


def truncated_staging(response):
    def transport(*args):
        stream = BytesIO(b"HTTP/1.1 200 OK\r\n" + response)
        reply = HTTPResponse(SimpleNamespace(makefile=lambda *_: stream))
        reply.begin()
        return reply

    return StagingClient("https://staging.example.org", MINT.public_key, transport=transport)


@pytest.mark.parametrize("response", [b"Content-Length: 5\r\n\r\nabc", b"Transfer-Encoding: chunked\r\n\r\n5\r\nabc"])
def test_truncated_staging_download_is_retryable(response):
    with pytest.raises(ConnectionError, match="incomplete"):
        b"".join(truncated_staging(response).access("GET", "test"))


def test_consume_relay_messages_isolates_refusals_and_drains_inbox(
        approved_campaign, golden, tmp_path, clock, monkeypatch, staging, prepare):
    from prismaquant import dag_federated_backend as fed

    campaigns, manifest = approved_campaign
    public, binding = wire.TrustClass.PUBLIC_VOLUNTEER, manifest.binding
    capability = wire.HardwareCapabilityRecord.parse(golden["capability"])
    root = tmp_path / "storage_pool/pq-campaigns"
    root.mkdir(parents=True)
    serial, nonces = count(1), count(1)
    for module in (wire, fed):
        monkeypatch.setattr(module, "secrets", SimpleNamespace(token_hex=lambda n: f"{next(serial):0{2*n}x}"))

    def now():
        return clock[0]

    def make_worker(seed_byte):
        seed = bytes([seed_byte]) * 32
        pub = wire.ed25519_public_key(seed)
        wid = wire.worker_key_id_from_public_key(pub)
        return seed, pub, wid

    seed2, pub2, wid2 = make_worker(11)
    seed3, pub3, wid3 = make_worker(12)
    seed4, pub4, wid4 = make_worker(13)
    mode = "BOINC_WEAK_KEY"
    links = [(mode, enroll.account_key_digest(mode, bytes([i]) * 16, b"acct"), wid)
             for i, wid in enumerate((WORKER_ID, wid2, wid3, wid4), 1)]

    def make_enroll(seed, pub, wid, digest, accepted=None):
        c = replace(wire.VolunteerCampaignConsent.parse(golden["consent"]), worker_key_id=wid,
                    campaign_id=binding.campaign_id, accepted_utc_s=now() if accepted is None else accepted).signed(seed)
        req = enroll.EnrollmentRequest(pub.hex(), public, mode, asdict(c),
                                       account_key_digest_sha256=digest).signed(seed)
        return req, c

    def make_start(offer, cell_manifest, seed, wid, consent_obj, *, when=None):
        return wire.SupervisorStartRequest(
            offer.offer_id, cell_manifest.sha256, wid, consent_obj.sha256, capability.sha256,
            now() if when is None else when, wire.mint_boinc_offer_id()).signed(seed)

    def make_claim(lease, cell_manifest, seed, rate_label):
        size = lease.expected_rate_bytes_map[rate_label] // 3
        parts = [bytes([i + 1]) * size for i in range(3)]
        roles = tuple(wire.RoleUploadEntry(role, f"layers.1.ffn.experts.3.{role}", size, bytes_sha256hex(data), False)
                      for role, data in zip(wire.EXPERT_ROLE_ORDER, parts, strict=True))
        meta = wire.UploadReceiptMeta(rate_label, size * 3, bytes_sha256hex(b"".join(parts)), roles)
        return wire.WorkerClaimEnvelope(lease.worker_key_id, lease.sha256, cell_manifest.software, meta).signed(seed), parts

    with (closing(enroll.EnrollmentRegistry(bindings=[binding], account_links=links, clock=now)) as registry,
          closing(KeylessRelayV2(MINT.public_key, {}, enrollment=registry, clock=now)) as app,
          closing(fed.FederatedPullBackend(tmp_path / "state", clock=now, lease_s=30, v2=dict(
              keys={public: CONTROLLER}, workers=[], project_url=golden["boinc_offer"]["boinc_project_url"],
              object_root=root, campaign_registry=campaigns, allow_public_enrollment=True, staging_store=staging,
              verify_depth=1, start_age_s=60))) as backend):
        controller = backend.v2

        def poll_now(ack=()):
            doc = dict(protocol=wire.PROTOCOL_V2, issued_utc_s=now(), nonce=f"{next(nonces):032x}", ack=list(ack))
            sig = wire.sign_dsse_ed25519(RELAY_POLL_TYPE, wire.codec.encoded(doc), CONTROLLER)
            return app.poll(dict(doc, signature=sig))

        def send(queue, seq, kind, message):
            if kind == "ack":
                poll_now(message["ack"])
            else:
                app.push(kind, message)
            return True

        req1, c1 = make_enroll(WORKER, PUBLIC, WORKER_ID, links[0][1])
        req2, c2 = make_enroll(seed2, pub2, wid2, links[1][1])
        req3, c3 = make_enroll(seed3, pub3, wid3, links[2][1])
        req4, c4 = make_enroll(seed4, pub4, wid4, links[3][1])
        for req in (req1, req2, req3):
            app.dispatch("POST", "/v2/enroll/register", asdict(req), IP)
        res = controller.consume_relay_messages(poll_now())
        assert set(res["enrolled"]) == {WORKER_ID, wid2, wid3} and not res["refused"]
        assert controller.reconcile_outbound(send) and not poll_now()

        cells = [prepare(manifest, "cell-" + suffix) for suffix in "abcd"]
        m_a, m_b, m_c, m_d = [cell["manifest"] for cell in cells]
        o_a, o_b, o_c, o_d = [controller.offer(**cell) for cell in cells]
        assert controller.reconcile_outbound(send)

        # 1. Second start on same offer + valid start behind it in same poll.
        s_a1 = make_start(o_a, m_a, WORKER, WORKER_ID, c1)
        s_a2 = make_start(o_a, m_a, seed2, wid2, c2)
        s_b1 = make_start(o_b, m_b, seed2, wid2, c2)
        for s in (s_a1, s_a2, s_b1):
            app.dispatch("POST", "/v2/start", asdict(s), IP)
        res = controller.consume_relay_messages(poll_now(), capability_lookup=lambda _: capability)
        assert [g.cell_id for g in res["grants"]] == ["cell-a", "cell-b"]
        assert [r["id"] for r in res["refused"]] == [s_a2.sha256]
        assert "cell unavailable" in res["refused"][0]["error"]
        lease_a, lease_b = res["grants"]
        assert controller.reconcile_outbound(send) and not poll_now()

        # 2. Late yield (racing EXPIRE) + revoked worker start + consent change + corrupt claim,
        #    all followed by a valid claim in the same poll.
        late_yield = wire.LeaseYieldReport(wid2, lease_b.sha256, lease_b.attempt_id,
                                           "HOST_YIELD", 1, 2, 3).signed(seed2)
        app.dispatch("POST", "/v2/yield", asdict(late_yield), IP)
        controller.transition(lease_b, "REVOKE")  # closes lease_b before late_yield is consumed
        controller.release_worker(wid3)  # revoked only on controller, not on relay
        revoked_start = make_start(o_c, m_c, seed3, wid3, c3)
        app.dispatch("POST", "/v2/start", asdict(revoked_start), IP)
        # Worker 1 sends start with c1, then newer consent c1_new in same poll.
        start_old_consent = make_start(o_c, m_c, WORKER, WORKER_ID, c1)
        clock[0] += 1
        c1_new = replace(c1, accepted_utc_s=now()).signed(WORKER)
        app.dispatch("POST", "/v2/start", asdict(start_old_consent), IP)
        app.dispatch("POST", "/v2/enroll/consent", asdict(c1_new), IP)
        rate0, rate1 = list(lease_a.expected_rate_bytes_map)
        valid_claim0, parts0 = make_claim(lease_a, m_a, WORKER, rate0)
        valid_claim1, parts1 = make_claim(lease_a, m_a, WORKER, rate1)
        app.dispatch("POST", "/v2/claim", asdict(valid_claim0), IP)
        corrupt_id = "f" * 64
        stale_claim = replace(valid_claim1, lease_sha256=lease_b.sha256).signed(WORKER)
        batch = [
            dict(id=corrupt_id, kind="claim", record={"broken": True}),
            dict(id=stale_claim.sha256, kind="claim", record=asdict(stale_claim)),
            *poll_now(),
        ]
        res = controller.consume_relay_messages(batch, capability_lookup=lambda _: capability)
        refused_ids = {r["id"] for r in res["refused"]}
        assert {corrupt_id, stale_claim.sha256, late_yield.sha256,
                revoked_start.sha256, start_old_consent.sha256} <= refused_ids
        assert res["enrolled"] == [WORKER_ID] and res["claims"] == [valid_claim0]
        assert controller.reconcile_outbound(send)
        # Only the valid uncollected claim remains in the relay inbox.
        assert [m["id"] for m in poll_now()] == [valid_claim0.sha256]

        short = truncated_staging(f"Content-Length: {valid_claim0.upload.byte_size}\r\n\r\n".encode() + parts0[0])
        result = relay_client(app).tick(controller, fetch_chunk=lambda key, token: short.access("GET", token))
        assert not result["collected"] and not result["refused"]
        assert [m["id"] for m in poll_now()] == [valid_claim0.sha256]
        assert controller._cell(m_a.sha256)["failures"] == 0
        assert controller.claim_lease(valid_claim0).sha256 == lease_a.sha256

        # 3. _reject_upload acks a corrupt R2 upload so the claim leaves the relay inbox.
        with pytest.raises(ValueError, match="declared size"):
            controller.collect(lease_a, valid_claim0, parts0[:-1])
        assert controller.reconcile_outbound(send)
        assert not poll_now()

        # 4. Missing enrollment (delayed behind active traffic) held temporarily within start_age,
        #    while a valid start behind it succeeds; then either enrolls in time or expires after start_age.
        o_b2 = wire.BoincWorkOfferRef.parse(wire.loads(controller._cell(m_b.sha256)["offer"]))
        assert controller.reconcile_outbound(send)
        app.dispatch("POST", "/v2/enroll/register", asdict(req4), IP)
        unregistered_start = make_start(o_c, m_c, seed4, wid4, c4)
        valid_start_b2 = make_start(o_b2, m_b, WORKER, WORKER_ID, c1_new)
        app.dispatch("POST", "/v2/start", asdict(unregistered_start), IP)
        app.dispatch("POST", "/v2/start", asdict(valid_start_b2), IP)
        # Simulate relay poll window delivering active starts before the delayed register arrives.
        active_only = [m for m in poll_now() if m["kind"] == "start"]
        res = controller.consume_relay_messages(active_only, capability_lookup=lambda _: capability)
        assert [g.cell_id for g in res["grants"]] == ["cell-b"] and not res["refused"]
        assert controller.reconcile_outbound(send)
        # Next poll delivers both the delayed register and the still-unacked unregistered_start -> succeeds.
        res = controller.consume_relay_messages(poll_now(), capability_lookup=lambda _: capability)
        assert res["enrolled"] == [wid4] and [g.cell_id for g in res["grants"]] == ["cell-c"] and not res["refused"]
        lease_b2 = controller._head(controller._cell(m_b.sha256)["attempt"])
        assert controller.reconcile_outbound(send) and not poll_now()

        # 5. BlockingIOError (verify_queue full) & never-arriving enrollment leave start unacked within
        #    start_age while valid message behind them succeeds; past start_age both are refused and acked.
        for label in lease_b2.expected_rate_bytes_map:
            cl, pts = make_claim(lease_b2, m_b, WORKER, label)
            controller.collect(lease_b2, cl, pts)
        blocked_start = make_start(o_d, m_d, WORKER, WORKER_ID, c1_new)
        seed5, pub5, wid5 = make_worker(14)
        c5 = replace(wire.VolunteerCampaignConsent.parse(golden["consent"]), worker_key_id=wid5,
                     campaign_id=binding.campaign_id, accepted_utc_s=now()).signed(seed5)
        orphan_start = make_start(o_d, m_d, seed5, wid5, c5)
        lease_c = controller._head(controller._cell(m_c.sha256)["attempt"])
        valid_yield_c = wire.LeaseYieldReport(wid4, lease_c.sha256, lease_c.attempt_id,
                                              "HOST_YIELD", 1, 2, 3).signed(seed4)
        app.dispatch("POST", "/v2/start", asdict(blocked_start), IP)
        app.dispatch("POST", "/v2/yield", asdict(valid_yield_c), IP)
        res = controller.consume_relay_messages([
            dict(id=orphan_start.sha256, kind="start", record=asdict(orphan_start)),
            *poll_now(),
        ], capability_lookup=lambda _: capability)
        assert not res["grants"] and not res["refused"] and len(res["reports"]) == 1
        assert controller.reconcile_outbound(send)
        assert [m["id"] for m in poll_now()] == [blocked_start.sha256]
        clock[0] += 61
        res = controller.consume_relay_messages([
            dict(id=orphan_start.sha256, kind="start", record=asdict(orphan_start)),
            *poll_now(),
        ], capability_lookup=lambda _: capability)
        assert {r["id"] for r in res["refused"]} == {orphan_start.sha256, blocked_start.sha256}
        assert all("stale" in r["error"] for r in res["refused"])
        assert controller.reconcile_outbound(send) and not poll_now()
        reply = app.submit("start", asdict(replace(s_a2, requested_utc_s=now()).signed(seed2)))
        assert wire.StartRejection.parse(reply["rejected"]).authentic(MINT.public_key)
        fresh = replace(blocked_start, requested_utc_s=now()).signed(WORKER)
        assert app.submit("start", asdict(fresh)) == dict(id=fresh.sha256)
        assert [m["id"] for m in poll_now()] == [fresh.sha256]


def test_admission_checks_actual_gram_geometry_and_store_limit(tmp_path, expert):
    from prismaquant.dag_federated_prep import packed_gram_bytes, prepared_inputs

    manifest, inputs, _, _, _ = expert
    assert packed_gram_bytes(8192) == 134234112
    entries = []
    for entry in inputs.entries:
        size = {"GRAM_H13": 134234112, "GRAM_H2": 544}.get(entry.role, 262144)
        entries.append(replace(entry, byte_end=size - 1, byte_size=size))

    def admit(gram, limit):
        large = replace(inputs, entries=(gram, *entries[1:]))
        path = tmp_path / "input.json"
        path.write_bytes(large.canonical_bytes())
        work = replace(manifest, k=8192, input_manifest_sha256=large.sha256).signed(CONTROLLER)
        return prepared_inputs(work, dict(input_manifest=dict(path=str(path), sha256=large.sha256)), limit)

    with pytest.raises(ValueError, match="Gram exceeds"):
        admit(entries[0], R2SpendCeilingConfig().max_single_upload_bytes)
    assert set(admit(entries[0], 256 << 20)[1]) == {"GRAM_H13", "GRAM_H2"}
    with pytest.raises(ValueError, match="packed Gram"):
        admit(replace(entries[0], gram_packing="FP32_FULL"), 256 << 20)
    with pytest.raises(ValueError, match="candidate exceeds"):
        admit(entries[0], 1)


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


def test_dag_submit_with_sidecar_keys_mints_gram_get_tokens(approved_campaign, prepare, staging, golden, tmp_path, clock):
    from prismaquant import dag_federated_backend as fed
    from prismaquant.artifact_store import publish_atomic
    from prismaquant.dag_protocol import JobSpec

    campaigns, manifest = approved_campaign
    public = wire.TrustClass.PUBLIC_VOLUNTEER
    capability = wire.HardwareCapabilityRecord.parse(golden["capability"])
    worker = wire.WorkerIdentity(WORKER_ID, public, ("routed_moe_encode",))
    consent = replace(wire.VolunteerCampaignConsent.parse(golden["consent"]),
                      campaign_id=manifest.binding.campaign_id,
                      accepted_utc_s=clock[0]).signed(WORKER)
    root = tmp_path / "storage_pool/pq-campaigns"
    root.mkdir(parents=True)
    prepared = prepare(manifest, store=staging)
    keys = prepared["sidecar_keys"]
    with closing(fed.FederatedPullBackend(tmp_path / "state", clock=lambda: clock[0], v2=dict(
            keys={public: CONTROLLER}, workers=[(worker, PUBLIC)],
            project_url=golden["boinc_offer"]["boinc_project_url"], object_root=root,
            campaign_registry=campaigns, staging_store=staging, mint_upload_tokens=True))) as backend:
        node = fed.collection_node(manifest, after=(), filesystem=root)
        bad_doc = dict(name="federated_collect", spec=dict(
            manifest=asdict(manifest), queue=public, sidecar_keys={"GRAM_H2": "sidecar/other/gram"}))
        bad_pin = publish_atomic(tmp_path / "bad_job", wire.codec.encoded(bad_doc), name="request.json")
        bad_spec = JobSpec("b" * 64, (*node.argv, str(tmp_path / "bad_job" / bad_pin["path"]), bad_pin["sha256"], "1"),
                           node.resource_req, operation="federated_collect")
        with pytest.raises(ValueError, match="sidecar"):
            backend.submit(bad_spec, after=())

        good_doc = dict(name="federated_collect", spec=dict(
            manifest=asdict(manifest), queue=public, sidecar_keys=keys, publication=prepared["publication"]))
        good_pin = publish_atomic(tmp_path / "good_job", wire.codec.encoded(good_doc), name="request.json")
        good_spec = JobSpec("a" * 64, (*node.argv, str(tmp_path / "good_job" / good_pin["path"]), good_pin["sha256"], "1"),
                            node.resource_req, operation="federated_collect")
        backend.submit(good_spec, after=())
        offer = wire.BoincWorkOfferRef.parse(wire.loads(backend.v2._cell(manifest.sha256)["offer"]))
        start = wire.SupervisorStartRequest(offer.offer_id, manifest.sha256, WORKER_ID, consent.sha256,
                                            capability.sha256, clock[0], "1" * 32).signed(WORKER)
        lease = backend.v2.start(start, consent, capability)
        sent = []
        assert backend.v2.reconcile_outbound(lambda q, seq, kind, msg: sent.append((kind, msg)) or True)
        grants = [msg for kind, msg in sent if kind == "grant"]
        assert len(grants) == 1
        assert grants[0]["upload_tokens"].keys() == lease.expected_rate_bytes_map.keys() | keys.keys()
        for role, key in keys.items():
            assert grants[0]["upload_tokens"][role] == MINT.authorize("GET", lease.expires_utc_s, key)


def test_static_public_worker_preserves_qualified_ops_across_enrollment_and_restart(
        approved_campaign, golden, tmp_path, clock, staging):
    from prismaquant import dag_federated_backend as fed

    campaigns, manifest = approved_campaign
    public, binding = wire.TrustClass.PUBLIC_VOLUNTEER, manifest.binding
    limited = wire.WorkerIdentity(WORKER_ID, public, ("routed_moe_encode",))
    root = tmp_path / "storage_pool/pq-campaigns"
    root.mkdir(parents=True)
    digest = enroll.account_key_digest("BOINC_WEAK_KEY", bytes(16), b"acct")
    consent = replace(wire.VolunteerCampaignConsent.parse(golden["consent"]), worker_key_id=WORKER_ID,
                      campaign_id=binding.campaign_id, accepted_utc_s=clock[0]).signed(WORKER)
    request = enroll.EnrollmentRequest(PUBLIC.hex(), public, "BOINC_WEAK_KEY", asdict(consent),
                                       account_key_digest_sha256=digest).signed(WORKER)

    def make_backend():
        return closing(fed.FederatedPullBackend(tmp_path / "state", clock=lambda: clock[0], v2=dict(
            keys={public: CONTROLLER}, workers=[(limited, PUBLIC)],
            project_url=golden["boinc_offer"]["boinc_project_url"], object_root=root,
            campaign_registry=campaigns, staging_store=staging, allow_public_enrollment=True)))

    with make_backend() as first:
        assert first.v2.ingest_enrollment(request) == WORKER_ID
        assert first.v2.workers[WORKER_ID][0].qualified_ops == ("routed_moe_encode",)
    with make_backend() as second:
        assert second.v2.workers[WORKER_ID][0].qualified_ops == ("routed_moe_encode",)


def upload(meter, campaign, identifier, body=b"abc"):
    token = MINT.mint(upload_token_id=f"{identifier:032x}", rate_label="URTQ1_KA2_MAAAA", campaign_id=campaign,
                      cell_id="cell", expected_byte_size=3, expires_utc_s=NOW + 3 * 86400)
    return meter.put(token, body, content_length=3, wire_sha256=hashlib.sha256(b"abc").hexdigest())


def refused(status, operation, *args):
    with pytest.raises(R2MeterError) as error:
        operation(*args)
    assert error.value.status_code == status


@pytest.mark.parametrize("caps", [
    dict(max_campaign_daily_bytes=3), dict(max_campaign_daily_class_a_ops=1),
    dict(max_campaign_daily_spend_usd="0.000005"),
])
def test_campaign_isolation_global_rollback_restart_and_rollover(caps, clock, tmp_path):
    config = R2SpendCeilingConfig(max_daily_class_a_ops=2, **caps)
    bucket = {}

    def meter():
        return closing(DurableObjectMeterSimulator(config, MINT.public_key, db_path=tmp_path / "meter.db",
                                                    bucket=bucket, clock=lambda: clock[0]))

    with meter() as first:
        receipt = upload(first, "alpha", 1)
        refused(429, upload, first, "alpha", 2)
    with meter() as second:
        assert upload(second, "alpha", 1) == receipt
        assert upload(second, "beta", 3)["meter_receipt"]["class_a_ops"] == 2
        refused(429, upload, second, "gamma", 4)
        assert len(bucket) == 2 and second.r2_put_calls == 1
        clock[0] += 86400
        assert upload(second, "alpha", 2)["meter_receipt"]["class_a_ops"] == 1
        assert upload(second, "beta", 5)["meter_receipt"]["class_a_ops"] == 2


def test_campaign_peak_read_spend_and_retry(clock):
    config = R2SpendCeilingConfig(max_campaign_daily_spend_usd="0.00000486")
    with closing(DurableObjectMeterSimulator(config, MINT.public_key, clock=lambda: clock[0])) as meter:
        refused(400, upload, meter, "alpha", 1, b"")
        refused(429, upload, meter, "alpha", 1)
        key = upload(meter, "beta", 2)["object_key"]
        refused(429, meter.head, key)
        assert meter.r2_calls == {"PUT": 2}
        clock[0] += 86400
        assert meter.get(key) == b"abc"
        reaper = R2StagingReaper(meter)
        reaper.ack(key)
        assert key in reaper.reap()
        assert meter.db.execute("SELECT staged,peak,b FROM campaign_meter WHERE id='beta'").fetchone() == (0, 3, 1)
        refused(429, upload, meter, "beta", 3)


def test_upgrade_carries_existing_staged_bytes(tmp_path):
    path, bucket = tmp_path / "legacy.db", {}
    config = R2SpendCeilingConfig()
    with closing(DurableObjectMeterSimulator(config, MINT.public_key, db_path=path, bucket=bucket,
                                              clock=lambda: NOW)) as first:
        upload(first, "alpha", 1)
        upload(first, "beta", 2)
        first.db.execute("DROP TABLE campaign_meter")
    with closing(DurableObjectMeterSimulator(config, MINT.public_key, db_path=path, bucket=bucket,
                                              clock=lambda: NOW + 86400)) as meter:
        assert len(R2StagingReaper(meter).reap()) == 2 and not bucket
        assert meter.db.execute("SELECT id,staged,peak FROM campaign_meter ORDER BY id").fetchall() == [
            ("alpha", 0, 3), ("beta", 0, 3)]


def test_stateless_worker_preflight_and_campaign_sql():
    folder = ROOT / "deploy/cloudflare"
    source = (folder / "r2_upload_meter_worker.js").read_text()
    config = tomllib.loads((folder / "wrangler.toml").read_text())["vars"]
    durable, edge = source.split("export default {")
    assert edge.index("await capability(request, publicKey, op)") < edge.index("return await globalMeter(env).fetch(request)")
    assert "await capability(request, this.publicKey, op)" in durable
    assert 'crypto.subtle.verify("Ed25519"' in durable and "now() < doc.expires_utc_s" in durable
    reserve = durable.split("  reserve(op, doc, digest, length)")[1].split("  async upload(")[0]
    assert reserve.index("transactionSync(") < reserve.index("INSERT OR REPLACE INTO campaign_meter") < reserve.index("UPDATE meter")
    defaults = R2SpendCeilingConfig()
    assert "MAX_CAMPAIGN_DAILY_UPLOAD_BYTES" not in config and "MAX_CAMPAIGN_DAILY_UPLOAD_BYTES" not in source
    for suffix, cap in (("BYTES", defaults.max_campaign_daily_bytes),
                        ("CLASS_A_OPS", defaults.max_campaign_daily_class_a_ops),
                        ("SPEND_USD", defaults.max_campaign_daily_spend_usd)):
        name = "MAX_CAMPAIGN_DAILY_" + suffix
        assert config[name] == str(cap) and "env." + name in durable
    assert config["MAX_DAILY_SPEND_USD"] == "5"
    assert 'params.get("limit") ?? "1000"' in durable and "+limit <= 1000" in durable
    assert "R2_STAGING.list({ cursor, limit: Number(limit) })" in durable
    assert "cursor: page.truncated ? page.cursor : null" in durable
