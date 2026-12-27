"""One CPU and less than 256 MiB per test worker. No network or GPU."""

import asyncio
from contextlib import closing
from dataclasses import asdict, replace
import hashlib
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


ROOT = Path(__file__).parents[1]
NOW = 1800000000
CONTROLLER, WORKER = bytes(range(32)), bytes(range(32, 64))
PUBLIC = wire.ed25519_public_key(WORKER)
WORKER_ID = wire.worker_key_id_from_public_key(PUBLIC)
MINT = R2MeteredTokenMint(CONTROLLER)
IP = "192.0.2.1"


@pytest.fixture
def golden():
    return wire.loads((ROOT / "tests/dag_fixtures/dag_federated_v2_golden.json").read_bytes())


@pytest.fixture
def clock():
    return [NOW]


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


def post(app, route, body=b"{}", *, expect_read=True):
    path = route if route.startswith("/") else "/v2/enroll/" + route
    scope = dict(type="http", path=path, method="POST", client=(IP, 42), scheme="https",
                 headers=[(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())])
    events = []

    async def receive():
        assert expect_read, "read a refused request"
        return dict(type="http.request", body=body)

    async def send(event):
        events.append(event)

    asyncio.run(app(scope, receive, send))
    return events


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
                app.submit("fail", asdict(replace(failure, lease_sha256=digest).signed(WORKER)))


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
            with monkeypatch.context() as patch:
                patch.setattr(relay_module, "verify_r2_capability_token",
                              lambda *args, **kw: pytest.fail("repeat token verification"))
                for now in (lease.issued_utc_s, expiry - 1):
                    clock[0] = now
                    assert app.dispatch("POST", "/v2/start", start) == expected | dict(upload_tokens=tokens)
                clock[0] = expiry
                assert app.dispatch("POST", "/v2/start", start) == expected
            with pytest.raises(R2MeterError, match="expired"):
                app.push(route, dict(lease=asdict(lease), upload_tokens=tokens))
    with relay() as app:
        assert app.dispatch("POST", "/v2/start", start) == expected
        cancel = replace(renewal, transition="REVOKE", transition_seq=2,
                         prev_lease_sha256_or_none=renewal.sha256).signed(CONTROLLER)
        with pytest.raises(ValueError, match="wrong grant rates"):
            app.push(route, dict(lease=asdict(cancel), upload_tokens=tokens))


def test_relay_start_supplies_supervisor_gram_reads_and_rate_uploads(registry, golden, tmp_path):
    from prismaquant import dag_federated_prep as prep
    from prismaquant.pq_worker_daemon import GpuSample, VolunteerSupervisorV2
    from prismaquant.pq_worker_sandbox import SandboxLauncher

    inputs = wire.ComputeInputManifestV2.parse(golden["input_manifest"])
    data = {entry.role: bytes(16 * 16 * 2) for entry in inputs.entries}
    data.update(GRAM_H13=bytes(prep.packed_gram_bytes(16)), GRAM_H2=bytes(16 * 16 * 4))
    inputs = replace(inputs, entries=tuple(
        replace(e, byte_start=0, byte_end=len(data[e.role]) - 1, byte_size=len(data[e.role]),
                sha256=bytes_sha256hex(data[e.role])) for e in inputs.entries))
    leaves = {role: "leaf." + role for role in wire.EXPERT_ROLE_ORDER}
    numeric = prep.expert_numeric_contract([(inputs, 32, leaves)])
    manifest = wire.WorkManifestV2.parse(golden["manifest"])
    computation = replace(manifest.computation, numeric_contract_sha256=bytes_sha256hex(numeric),
                          candidate_rate_menu=(1, 1.5))
    manifest = replace(manifest, k=16, n=16, computation=computation,
                       input_manifest_sha256=inputs.sha256).signed(CONTROLLER)
    offer = replace(wire.BoincWorkOfferRef.parse(golden["boinc_offer"]),
                    manifest_sha256=manifest.sha256).signed(CONTROLLER)
    lease = replace(wire.ControllerSignedLeaseGrant.parse(golden["lease_grant"]), manifest_sha256=manifest.sha256,
                    expected_rate_bytes_map=manifest.expected_rate_bytes_map).signed(CONTROLLER)
    start = replace(wire.SupervisorStartRequest.parse(golden["supervisor_start"]),
                    manifest_sha256=manifest.sha256).signed(WORKER)
    request = anonymous(golden, proof(registry.challenge(IP)))
    registry.register(request, IP)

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
        for i, role in enumerate(("GRAM_H13", "GRAM_H2"), 1):
            body = data[role]
            token = MINT.mint(kind="sidecar", campaign_id=lease.campaign_id, cell_id=lease.cell_id,
                              upload_token_id=f"{i:032x}", rate_label="URTQ1_KA1_M0000",
                              expected_byte_size=len(body), expires_utc_s=lease.expires_utc_s)
            receipt = meter.put(token, body, content_length=len(body), wire_sha256=bytes_sha256hex(body))
            tokens[role] = MINT.authorize("GET", lease.expires_utc_s, receipt["object_key"])
        app.push("offer", dict(offer=asdict(offer), manifest=asdict(manifest)))
        app.push("grant", dict(lease=asdict(lease), upload_tokens=tokens))
        reply = app.dispatch("POST", "/v2/start", asdict(start))
        probe = SimpleNamespace(sample=lambda: GpuSample(20, 40, 80, ()))
        capability = wire.HardwareCapabilityRecord.parse(golden["capability"])
        launcher = SandboxLauncher(MINT.public_key, PUBLIC, capability, probe, client_version="2.1.0",
                                   gpu_device_num=0, clock=registry.clock, test_runner=run_child)
        network = SimpleNamespace(fetch=fetch, upload=put, accounting=SimpleNamespace(progress=lambda value: None),
                                  post=lambda kind, record: app.dispatch("POST", "/v2/" + kind, asdict(record)))
        supervisor = VolunteerSupervisorV2(launcher, network, WORKER, progress_dir=tmp_path, meter_tokens=None)
        claims = supervisor.execute(manifest, inputs, request.consent, controller_utc_s=NOW,
                                    numeric_contract=numeric, offer=offer, grant=reply)
        assert meter.r2_calls == {"GET": 2, "PUT": 4}
        assert [c.upload.rate_label for c in claims] == ["URTQ1_KA1_M0000", "URTQ1_KA1_MAAAA"]
        assert [m["id"] for m in poll(app)] == [start.sha256, *(c.sha256 for c in claims)]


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
