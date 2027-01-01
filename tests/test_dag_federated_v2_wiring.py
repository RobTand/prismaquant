"""One CPU and 256 MiB per worker. Use local objects, signed fixtures and a controller clock."""

from contextlib import ExitStack, closing
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from prismaquant import dag_federated_backend as fed, dag_federated_protocol as wire
from prismaquant import pact_campaign_reconcile as campaign, pact_campaign_wire as catalog, pqx_dsv41_dag as dsv, pqx_export
from prismaquant.artifact_store import publish_atomic
from prismaquant.campaign_registry import CampaignRegistry, CampaignStatus
from prismaquant.dag_federated_contracts import (
    DagModelFamily, Dsv41CellPlane, FederatedDagStage, TrustedPoolSealContract, VolunteerEventKind as Event,
    compute_dsv41_cell_wire_sha256, resolve_mode_a_cell, validate_dag_stage_order,
)
from prismaquant.dag_graph import CampaignGraph, Node
from prismaquant.dag_protocol import FailureClass, JobSpec, JobState, JobStatus
from prismaquant.digests import IncrementalSha256, bytes_sha256hex
from prismaquant.urtq_names import format_urtq_name
from tests.dag_fixtures.dag_federated import unit

CONTROLLER, WORKER, VERIFIER = (bytes(range(i, i + 32)) for i in (0, 32, 64))
PUBLIC, REMOTE = wire.TrustClass.PUBLIC_VOLUNTEER, wire.TrustClass.TRUSTED_REMOTE_FLEET
NOW = 1800000000
GOLDEN = Path(__file__).parent / "dag_fixtures" / "dag_federated_v2_golden.json"


@pytest.fixture
def ctx(tmp_path):
    data = wire.loads(GOLDEN.read_bytes())
    root = tmp_path / "storage_pool" / "pq-campaigns"
    root.mkdir(parents=True)
    manifest = wire.WorkManifestV2.parse(data["manifest"])
    public = wire.ed25519_public_key(WORKER)
    worker = wire.WorkerIdentity(wire.worker_key_id_from_public_key(public), PUBLIC, (manifest.operation,))
    x = SimpleNamespace(now=NOW, manifest=manifest, root=root, worker=worker, public=public,
                        capability=wire.HardwareCapabilityRecord.parse(data["capability"]),
                        consent=wire.VolunteerCampaignConsent.parse(data["consent"]))
    with ExitStack() as stack:
        binding = manifest.binding
        publisher = wire.CampaignPublisherSpec("Open Lab", binding.campaign_leader_id, binding.public_target_hf_repo,
                                               binding.upstream_open_license, binding.publisher_hf_namespace)
        x.registry = stack.enter_context(closing(CampaignRegistry(tmp_path / "registry.db", publisher=publisher)))
        tree = [dict(path="config.json"), *(dict(path=w["filename"], size=w["byte_size"], lfs=dict(oid=w["lfs_sha256"]))
                                            for w in data["source"]["weight_files"])]
        x.release = wire.ReleaseIdentity(manifest.computation.sha256, 2.5, ("sm120",), *["a" * 64] * 3)
        proposal = x.registry.propose(repo_id=binding.public_source_hf_repo, source_commit_sha=binding.source_commit_sha,
            gated=False, source_public=True, target_public=True, upstream_open_license=binding.upstream_open_license,
            redistribution_approved=True, calibration_disclosure_approved=True, file_inventory=tree,
            json_contents_by_path={"config.json": dict(model_type="qwen4_moe")},
            computation=manifest.computation, releases=[x.release])
        x.registry.approve(proposal.campaign_id, operator_id="operator")
        x.manifest = replace(manifest, binding=proposal.binding).signed(CONTROLLER)
        x.consent = replace(x.consent, campaign_id=proposal.campaign_id).signed(WORKER)

        def backend(*, failures=2, **changes):
            options = dict(keys={PUBLIC: CONTROLLER}, workers=[(worker, public)], object_root=root,
                           project_url="https://boinc.example.org/pq/", offer_s=30, campaign_registry=x.registry)
            return stack.enter_context(closing(fed.FederatedPullBackend(
                tmp_path / "state", clock=lambda: x.now, max_unit_failures=failures, v2=options | changes)))
        x.backend = backend
        yield x


def request(x, offer, *, capability=None, nonce="b" * 32, when=None, seed=WORKER, consent=None):
    cap, consent = capability or x.capability, consent or x.consent
    start = wire.SupervisorStartRequest(offer.offer_id, offer.manifest_sha256, consent.worker_key_id,
        consent.sha256, cap.sha256, x.now if when is None else when, nonce).signed(seed)
    return start, consent, cap


def upload(x, lease, label, *, rejected=True):
    size = lease.expected_rate_bytes_map[label] // 3
    parts = [bytes([i]) * size for i in range(3)]
    roles = tuple(wire.RoleUploadEntry(role, f"layers.1.ffn.experts.3.{role}", size, bytes_sha256hex(data),
                                       rejected and i == 0)
                  for i, (role, data) in enumerate(zip(wire.EXPERT_ROLE_ORDER, parts, strict=True)))
    meta = wire.UploadReceiptMeta(label, size * 3, bytes_sha256hex(b"".join(parts)), roles)
    return wire.WorkerClaimEnvelope(lease.worker_key_id, lease.sha256, x.manifest.software, meta).signed(WORKER), parts


def submit_job_spec(x, directory):
    node = fed.collection_node(x.manifest, after=(), filesystem=x.root)
    request_doc = dict(name="federated_collect", spec=dict(manifest=asdict(x.manifest), queue=PUBLIC))
    pin = publish_atomic(directory, wire.codec.encoded(request_doc), name="request.json")
    argv = (*node.argv, str(directory / pin["path"]), pin["sha256"], "1")
    assert node.resource_req.output_bytes == 5400648 and node.resource_req.filesystem == str(x.root)
    return JobSpec("a" * 64, argv, node.resource_req, operation="federated_collect")


def submit(x, backend, directory):
    spec = submit_job_spec(x, directory)
    job = backend.submit(spec, after=())
    assert backend.submit(spec, after=()) == job
    offer = wire.BoincWorkOfferRef.parse(wire.loads(backend.v2._cell(x.manifest.sha256)["offer"]))
    return job.submission_id, offer


def test_controller_clock_capabilities_and_late_renewal(ctx):
    c = ctx.backend().v2
    offer = c.offer(ctx.manifest)
    assert offer.authentic(wire.ed25519_public_key(CONTROLLER))
    for change in (dict(image_or_wheel_sha256="0" * 64), dict(shape_bounds=(1024, 512)),
                   dict(shape_bounds=(2048, 256)), dict(rate_menu=(1, 2)), dict(encoding=False)):
        with pytest.raises(ValueError, match="capability"):
            c.start(*request(ctx, offer, capability=replace(ctx.capability, **change)))
    for when in (NOW - 61, NOW + 1):
        with pytest.raises(ValueError, match="stale or future"):
            c.start(*request(ctx, offer, when=when))
    with pytest.raises(ValueError, match="supervisor"):
        c.start(*request(ctx, offer, seed=VERIFIER))
    for ctx.now in (NOW - 1, offer.offer_expires_utc_s):
        with pytest.raises(ValueError, match="offer interval"):
            c.start(*request(ctx, offer))
    ctx.now -= 1
    grant = c.start(*request(ctx, offer))
    assert type(grant) is wire.ControllerSignedLeaseGrant and grant.boinc_offer_id_or_none == offer.offer_id
    with pytest.raises(ValueError, match="nonce replay"):
        c.start(*request(ctx, offer))
    ctx.now += 2
    renewal = c.transition(grant, "RENEW")
    assert renewal.transition_seq == 1 and renewal.prev_lease_sha256_or_none == grant.sha256
    renewal.require_authorized(ctx.manifest, ctx.worker, wire.ed25519_public_key(CONTROLLER),
        controller_utc_s=ctx.now, offer=offer, consent=ctx.consent, worker_public_key=ctx.public)
    for previous in (grant, replace(renewal, transition_seq=5), replace(renewal, prev_lease_sha256_or_none="9"*64)):
        with pytest.raises(ValueError, match="predecessor"):
            c.transition(previous, "RENEW")
    revoked = c.transition(renewal, "REVOKE")
    assert revoked.transition_seq == 2 and revoked.prev_lease_sha256_or_none == renewal.sha256
    for previous in (revoked, renewal):
        with pytest.raises(ValueError):
            c.transition(previous, "RENEW")


def test_direct_queue_and_distinct_signing_keys(ctx):
    remote_key = bytes(range(64, 96))
    public = wire.ed25519_public_key(remote_key)
    remote = replace(ctx.worker, trust_class=REMOTE, worker_key_id=wire.worker_key_id_from_public_key(public))
    workers = [(ctx.worker, ctx.public), (remote, public)]
    with pytest.raises(ValueError, match="distinct"):
        ctx.backend(keys={PUBLIC: CONTROLLER, REMOTE: CONTROLLER}, workers=workers)
    signing = bytes(range(96, 128))
    c = ctx.backend(keys={PUBLIC: CONTROLLER, REMOTE: signing}, workers=workers).v2
    with pytest.raises(ValueError, match="signing key"):
        c.offer(ctx.manifest, REMOTE)
    manifest = ctx.manifest.signed(signing)
    offer = c.offer(manifest, REMOTE)
    with pytest.raises(ValueError, match="queue"):
        c.start(*request(ctx, offer))
    consent = replace(ctx.consent, worker_key_id=remote.worker_key_id).signed(remote_key)
    lease = c.start(*request(ctx, offer, seed=remote_key, consent=consent))
    assert lease.trust_class == REMOTE and lease.binding_mode == "DIRECT" and lease.boinc_offer_id_or_none is None
    lease.require_authorized(manifest, remote, wire.ed25519_public_key(signing), controller_utc_s=ctx.now)


def test_restart_replays_outbound_and_preserves_tokens_and_nonce(ctx, tmp_path):
    first = ctx.backend()
    sid, offer = submit(ctx, first, tmp_path / "job")
    start = request(ctx, offer)
    lease = first.v2.start(*start, from_relay=True)
    rate, *rest = lease.expected_rate_bytes_map
    claim, parts = upload(ctx, lease, rate)
    records = first.v2.collect(lease, claim, iter(parts))
    path = Path(records[0].wire_path_or_ref)
    assert records[0].guard_rejected and path.is_relative_to(ctx.root) and path.read_bytes() == b"".join(parts)
    assert all(r.state == "CANDIDATE_COLLECTED" for r in records)
    first.close()
    second = ctx.backend(verify_depth=1)
    c = second.v2
    other = replace(ctx.manifest, cell_id="other").signed(CONTROLLER)
    with pytest.raises(BlockingIOError):
        c.offer(other)
    sent = []

    def deliver(queue, seq, kind, message):
        assert queue == PUBLIC
        sent.append((seq, kind, message))
        return True

    assert not c.reconcile_outbound(lambda *_: False)
    assert c.reconcile_outbound(deliver)
    assert [kind for _, kind, _ in sent] == ["offer", "grant", "ack"]
    assert sent[1][2] == wire.loads(lease.canonical_bytes())
    assert sent[2][2] == dict(ack=[start[0].sha256, claim.sha256])
    assert c.reconcile_outbound(deliver) and len(sent) == 3
    with pytest.raises(ValueError, match="nonce replay"):
        c.start(*request(ctx, offer))
    with pytest.raises(ValueError, match="token replay"):
        c.collect(lease, claim, parts)
    renewed = c.transition(lease, "RENEW")
    assert renewed.prev_lease_sha256_or_none == lease.sha256
    for label in rest:
        c.collect(renewed, *upload(ctx, renewed, label))
    assert second.poll([sid])[sid].state == JobState.SUCCEEDED
    result = wire.loads((tmp_path / "job/1/result/collection.json").read_bytes())
    assert result["state"] == "CANDIDATE_COLLECTED" and result["uploads"].keys() == lease.expected_rate_bytes_map.keys()
    for table, in second.sql("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'v2_%'"):
        assert "BLOB" not in {col["type"] for col in second.sql(f"PRAGMA table_info({table})")}
        assert all(not isinstance(v, bytes) for row in second.sql(f"SELECT * FROM {table}") for v in row)
    assert fed.batch_resource_req([unit()]).output_bytes > 0
    start = request(ctx, c.offer(other), nonce="d" * 32)
    with pytest.raises(BlockingIOError, match="verify_queue"):
        c.start(*start)
    with pytest.raises(ValueError, match="verification"):
        c.commit(ctx.manifest.sha256, lease.attempt_id, trusted_verification_passed=False)
    assert c.commit(ctx.manifest.sha256, lease.attempt_id, trusted_verification_passed=True)
    assert not c.commit(ctx.manifest.sha256, "loser", trusted_verification_passed=True)
    assert c.start(*start).cell_id == "other"


@pytest.mark.parametrize("event", [Event.POLL_FAILURE, Event.RELEASE_FAILURE, Event.EXPLICIT_FAILURE,
                                    Event.COMMIT_FAILURE, Event.VERIFICATION_REJECTED])
def test_volunteer_failures_complete_collection_with_trusted_route(ctx, event, tmp_path):
    backend = ctx.backend(failures=1)
    c = backend.v2
    sid, offer = submit(ctx, backend, tmp_path / "job")
    lease = c.start(*request(ctx, offer))
    if event == Event.POLL_FAILURE:
        ctx.now = lease.expires_utc_s
        assert backend.poll([sid])[sid].state == JobState.SUCCEEDED
        expired = c._head(lease.attempt_id)
        assert expired.transition == "EXPIRE" and expired.prev_lease_sha256_or_none == lease.sha256
    elif event == Event.EXPLICIT_FAILURE:
        c.report(wire.LeaseFailureReportV2(ctx.worker.worker_key_id, lease.sha256, lease.attempt_id,
                                         "CHILD_STOPPED", 2, 1).signed(WORKER))
    elif event == Event.RELEASE_FAILURE:
        c.release_worker(lease.worker_key_id)
    else:
        for label in lease.expected_rate_bytes_map:
            c.collect(lease, *upload(ctx, lease, label))
        if event == Event.COMMIT_FAILURE:
            assert c.commit(ctx.manifest.sha256, lease.attempt_id, trusted_verification_passed=True)
            c.event(lease, event)
        else:
            c.verified(ctx.manifest.sha256, lease.attempt_id, False)
    assert backend.poll([sid])[sid].state == JobState.SUCCEEDED
    assert wire.loads((tmp_path / "job/1/result/collection.json").read_bytes())["state"] == fed.FALLBACK
    assert c.commit(ctx.manifest.sha256, "trusted", trusted_verification_passed=True, fallback=True)
    assert c.event(lease, event).non_yield_failure_count == 1
    assert c._cell(ctx.manifest.sha256)["winner"] == "trusted"
    assert c.boinc_result({"state": "FAILED"}) == "ADVISORY_ONLY"
    assert c._cell(ctx.manifest.sha256)["winner"] == "trusted"


def test_bad_upload_charges_only_the_active_signed_attempt(ctx):
    c = ctx.backend(failures=2).v2
    lease = c.start(*request(ctx, c.offer(ctx.manifest)))
    claim, parts = upload(ctx, lease, next(iter(lease.expected_rate_bytes_map)))
    with pytest.raises(ValueError, match="claim"):
        c.collect(lease, claim.signed(VERIFIER), parts)
    assert c._cell(ctx.manifest.sha256)["failures"] == 0
    with pytest.raises(ValueError, match="declared size"):
        c.collect(lease, claim, parts[:-1])
    row = c._cell(ctx.manifest.sha256)
    assert row["failures"] == 1 and row["route"] == "REQUEUE"
    lease2 = c.start(*request(ctx, wire.BoincWorkOfferRef.parse(wire.loads(row["offer"])), nonce="a" * 32))
    with pytest.raises(ValueError, match="stale"):
        c.collect(lease, claim, parts)
    assert c._cell(ctx.manifest.sha256)["attempt"] == lease2.attempt_id
    c.release_worker(lease2.worker_key_id)
    assert c._cell(ctx.manifest.sha256)["route"] == fed.FALLBACK


def test_registry_rechecks_public_work_before_issuance(ctx):
    with pytest.raises(ValueError, match="public queue needs a registry"):
        ctx.backend(campaign_registry=None)
    denied = True

    def authorize(manifest):
        assert manifest == ctx.manifest
        if denied:
            raise PermissionError("revoked leader")

    c = ctx.backend(campaign_registry=SimpleNamespace(authorize_work=authorize)).v2
    with pytest.raises(PermissionError):
        c.offer(ctx.manifest)
    denied = False
    offer = c.offer(ctx.manifest)
    denied = True
    with pytest.raises(PermissionError):
        c.start(*request(ctx, offer))
    denied = False
    lease = c.start(*request(ctx, offer))
    denied = True
    with pytest.raises(PermissionError):
        c.transition(lease, "RENEW")
    assert c._head(lease.attempt_id).sha256 == lease.sha256


@pytest.mark.parametrize("published", [True, False])
@pytest.mark.parametrize("action", ["EXPIRE", "REVOKE", "yield", "offer expiry", "failure", "rejected"])
def test_campaign_stops_without_rolling_back_or_using_private_gpus(ctx, tmp_path, published, action):
    backend = ctx.backend(failures=1 if action in ("failure", "rejected") else 2,
                          max_generations=1 if action == "offer expiry" else 3)
    c, binding = backend.v2, ctx.manifest.binding
    sid, offer = submit(ctx, backend, tmp_path / "job")
    lease = None if action == "offer expiry" else c.start(*request(ctx, offer))
    if action == "rejected":
        for rate in lease.expected_rate_bytes_map:
            c.collect(lease, *upload(ctx, lease, rate))
        assert backend.poll([sid])[sid].state == JobState.SUCCEEDED
    if published:
        proposal = ctx.registry.mark_published(binding.campaign_id, ctx.release)
        assert proposal.status == CampaignStatus.ALREADY_PUBLISHED
    else:
        ctx.registry.revoke_leader(binding.campaign_leader_id)
    if action == "EXPIRE":
        ctx.now = lease.expires_utc_s
    elif action == "offer expiry":
        ctx.now = offer.offer_expires_utc_s
    elif action == "REVOKE":
        c.transition(lease, action)
    elif action == "rejected":
        collection = wire.loads((tmp_path / "job/1/result/collection.json").read_bytes())
        verdict = dict(state=Event.VERIFICATION_REJECTED, attempt=lease.attempt_id)
        with pytest.raises(ValueError, match="revoked|active campaign"):
            campaign._accept_verdict(ctx.manifest, collection, verdict, wire.ed25519_public_key(VERIFIER), c)
    else:
        c.event(lease, Event.HOST_YIELD if action == "yield" else Event.EXPLICIT_FAILURE)
    detail = "manifest does not match an active campaign" if published else "campaign leader revoked"
    expected = JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, detail)
    assert backend.poll([sid])[sid] == expected
    backend.close()
    restarted = ctx.backend()
    assert restarted.poll([sid])[sid] == expected
    c = restarted.v2
    row = c._cell(ctx.manifest.sha256)
    assert row["attempt"] is None and row["route"] != fed.FALLBACK and row["revoked_reason"] == detail
    assert row["failures"] == int(action in ("EXPIRE", "failure", "rejected"))
    if lease:
        assert c._head(lease.attempt_id).transition == ("EXPIRE" if action == "EXPIRE" else "REVOKE")
    cancel, = c.sql("SELECT message FROM v2_outbound WHERE kind='offer_cancel'").fetchall()
    assert wire.loads(cancel[0])["offer_id"] == offer.offer_id
    with pytest.raises(ValueError, match="not a trusted fallback"):
        c.commit(ctx.manifest.sha256, "private", trusted_verification_passed=True, fallback=True)


def test_worker_revocation_survives_restart(ctx):
    backend = ctx.backend()
    c = backend.v2
    grant = c.start(*request(ctx, c.offer(ctx.manifest)))
    c.release_worker(grant.worker_key_id)
    assert c._head(grant.attempt_id).transition == "REVOKE"
    offer = wire.BoincWorkOfferRef.parse(wire.loads(c._cell(ctx.manifest.sha256)["offer"]))
    assert offer.offer_generation == 2
    with pytest.raises(ValueError, match="revoked worker"):
        c.start(*request(ctx, offer, nonce="c" * 32))
    backend.close()
    c = ctx.backend(send=lambda *_: True).v2
    with pytest.raises(ValueError, match="revoked worker"):
        c.start(*request(ctx, offer, nonce="d" * 32))


def test_yield_limit_does_not_charge_a_failure(ctx):
    c = ctx.backend(max_generations=2).v2
    offer = c.offer(ctx.manifest)
    for nonce in ("c", "d"):
        lease = c.start(*request(ctx, offer, nonce=nonce * 32))
        state = c.report(wire.LeaseYieldReport(lease.worker_key_id, lease.sha256, lease.attempt_id,
                                               "keyboard", 10, 11, 12).signed(WORKER))
        assert state.non_yield_failure_count == 0
        offer = wire.BoincWorkOfferRef.parse(wire.loads(c._cell(ctx.manifest.sha256)["offer"]))
    assert offer.offer_generation == 2 and state.route == fed.FALLBACK
    assert c.one("SELECT kind FROM v2_outbound WHERE kind='offer_cancel'")


def test_upload_survives_renewal_and_local_storage_failure(ctx, monkeypatch):
    c = ctx.backend().v2
    lease = c.start(*request(ctx, c.offer(ctx.manifest)))
    claim, parts = upload(ctx, lease, next(iter(lease.expected_rate_bytes_map)))

    def conflict(*args, **kwargs):
        raise ValueError("conflicting artifact at controller")

    with monkeypatch.context() as patch:
        patch.setattr(fed, "publish_atomic", conflict)
        with pytest.raises(ValueError, match="conflicting"):
            c.collect(lease, claim, parts)
    assert c._cell(ctx.manifest.sha256)["failures"] == 0

    def stream():
        yield parts[0]
        c.transition(lease, "RENEW")
        yield from parts[1:]

    c.collect(lease, claim, stream())
    assert c._head(lease.attempt_id).transition == "RENEW"
    with pytest.raises(ValueError, match="token replay"):
        c.collect(lease, claim, parts)


def test_replay_cancellation_before_new_offer_and_verifier_backpressure(ctx):
    blocked = True
    backend = ctx.backend(verify_queue=SimpleNamespace(should_apply_lease_backpressure=lambda: blocked))
    c = backend.v2
    handshake = request(ctx, c.offer(ctx.manifest))
    with pytest.raises(BlockingIOError, match="verify_queue"):
        c.start(*handshake)
    blocked = False
    lease = c.start(*handshake)
    assert c.reconcile_outbound(lambda *_: True)
    cancel = c.transition(lease, "REVOKE")
    backend.close()
    sent = []
    c = ctx.backend(send=lambda q, i, k, m: sent.append((k, m)) is None).v2
    assert [k for k, _ in sent] == ["cancel", "offer"]
    assert wire.LeaseTransitionRecord.parse(sent[0][1]) == cancel
    with pytest.raises(ValueError, match="inactive"):
        c.transition(lease, "RENEW")
    offer = wire.BoincWorkOfferRef.parse(sent[1][1]["offer"])
    with pytest.raises(ValueError, match="nonce replay"):
        c.start(*request(ctx, offer))


def test_boinc_outage_does_not_block_remote_relay_or_restart_submission(ctx, tmp_path):
    from prismaquant.dag_boinc_adapter import outbound_sender
    from prismaquant.dag_federated_relay import KeylessRelayV2, RELAY_POLL_TYPE

    keys = {PUBLIC: CONTROLLER, REMOTE: bytes(range(96, 128))}
    first = ctx.backend(keys=keys)
    c = first.v2
    old = c.offer(replace(ctx.manifest, cell_id="previous").signed(CONTROLLER))
    remote = c.offer(replace(ctx.manifest, cell_id="remote").signed(keys[REMOTE]), REMOTE)
    first.close()
    offline, created, cancelled = True, {}, []

    def create(argv, payload):
        if offline:
            raise OSError("BOINC unavailable")
        created[argv[4]] = wire.loads(payload)

    def poll(nonce, ack):
        doc = dict(protocol=wire.PROTOCOL_V2, issued_utc_s=ctx.now, nonce=f"{nonce:032x}", ack=ack)
        return relays[PUBLIC].poll(dict(doc, signature=wire.sign_dsse_ed25519(
            RELAY_POLL_TYPE, wire.codec.encoded(doc), CONTROLLER)))

    def deliver(queue, seq, kind, message):
        if kind == "ack":
            assert poll(seq, message["ack"]) == []
        else:
            relays[queue].push(kind, message)
        return True

    with ExitStack() as stack:
        relays = {q: stack.enter_context(closing(KeylessRelayV2(
            public, {ctx.worker.worker_key_id: ctx.public}, clock=lambda: ctx.now))) for q, public in c.public.items()}
        client = SimpleNamespace(submit_workunit=create, cancel_workunit=cancelled.append)
        send = outbound_sender(client, boinc_project_url=c.project_url, controller_public_key=c.public[PUBLIC],
                               clock=lambda: ctx.now, relay_send=deliver)
        backend = ctx.backend(keys=keys, send=send, failures=1)
        assert relays[REMOTE].read("offer", remote.offer_id) == remote and not created
        spec = submit_job_spec(ctx, tmp_path / "job")
        job = backend.submit(spec, after=())
        assert backend.poll([job.submission_id])[job.submission_id].state == JobState.PENDING
        offline = False
        assert backend.submit(spec, after=()) == job
        assert backend.poll([job.submission_id])[job.submission_id].state == JobState.PENDING
        c = backend.v2
        assert c.reconcile_outbound()
        offer = wire.BoincWorkOfferRef.parse(wire.loads(c._cell(ctx.manifest.sha256)["offer"]))
        assert list(created) == [old.boinc_wu_name, offer.boinc_wu_name]
        assert wire.WorkManifestV2.parse(created[offer.boinc_wu_name]["work_manifest"]) == ctx.manifest
        start, consent, cap = request(ctx, offer)
        relay = relays[PUBLIC]
        assert relay.submit("start", asdict(start)) == dict(id=start.sha256)
        pending, = poll(100, [])
        lease = c.start(wire.SupervisorStartRequest.parse(pending["record"]), consent, cap, from_relay=True)
        assert c.reconcile_outbound() and poll(101, []) == []
        assert relay.read("lease", lease.attempt_id).sha256 == lease.sha256
        c.event(lease, Event.EXPLICIT_FAILURE)
        assert c.reconcile_outbound() and cancelled == [offer.boinc_wu_name]
        assert relay.read("lease", lease.attempt_id).transition == "REVOKE"


def test_flux_passes_only_the_verifier_file_path_to_verify_queue(tmp_path, monkeypatch):
    from prismaquant import dag_flux_backend, flux_jobs
    from prismaquant.dag_protocol import ResourceReq

    backend = dag_flux_backend.FluxBackend(tmp_path, tmp_path / "records")
    spec = JobSpec("1" * 64, ("worker", "verify_queue"), ResourceReq(placement="host:dl380g10"), operation="verify_queue")
    name, path = "PQ_VERIFIER_SEED_FILE", "/run/keys/verifier"
    monkeypatch.setenv(name, path)
    settings = backend._settings(spec, (), ())
    env = flux_jobs._environment(tmp_path, settings["environment"])
    argv = flux_jobs._native_arguments(spec.argv, dict(checkout=str(tmp_path), commit="a" * 40), settings["resources"],
                                      tmp_path, (), env, None)
    assert "--env=-*" in argv and f"--env={name}={path}" in argv
    assert name not in backend._settings(replace(spec, operation="capture"), (), ())["environment"]
    for bad in ("relative/path", "b" * 64, "/a/../b", "/keys/\x00bad", "/keys/\nline", "/keys/\rline", VERIFIER):
        with pytest.raises(ValueError, match=name) as error:
            flux_jobs._environment(tmp_path, {name: bad})
        assert str(bad) not in str(error.value)
    monkeypatch.setenv(name, "b" * 64)
    with pytest.raises(ValueError, match=name):
        backend._settings(spec, (), ())


def test_signed_receipts_must_name_the_exact_collected_claim(ctx, tmp_path, monkeypatch):
    from prismaquant import dag_federated_verify_v2 as verify

    backend = ctx.backend()
    c, manifest = backend.v2, ctx.manifest
    sid, offer = submit(ctx, backend, tmp_path / "job")
    lease = c.start(*request(ctx, offer))
    receipts = []
    for label in lease.expected_rate_bytes_map:
        claim, parts = upload(ctx, lease, label, rejected=False)
        c.collect(lease, claim, parts)
        receipts.extend(wire.ServerVerifiedReceipt(claim.sha256, manifest.sha256, manifest.cell_id, role.leaf_id,
            role.role, NOW, label, role.wire_sha256, 1., True, "CANDIDATE", manifest.software).signed(VERIFIER)
            for role in claim.upload.roles)
    assert backend.poll([sid])[sid].state == JobState.SUCCEEDED
    collection = wire.loads((tmp_path / "job/1/result/collection.json").read_bytes())
    queue = SimpleNamespace(max_cpu_threads=1, submit=lambda fn, item: SimpleNamespace(result=lambda: fn(item)))
    error = verify.WireRejected("invalid marker")

    def reject(*args, **kwargs):
        raise error

    monkeypatch.setattr(verify, "verify_expert_wire_v2", reject)
    assert campaign.verify_collected_expert(ctx, collection, queue) == dict(
        state=Event.VERIFICATION_REJECTED, attempt=lease.attempt_id)
    error = ValueError("bad verifier configuration")
    with pytest.raises(ValueError, match="configuration"):
        campaign.verify_collected_expert(ctx, collection, queue)
    verdict = dict(state="VERIFIED", attempt=lease.attempt_id, receipts=list(map(asdict, receipts)))
    public = wire.ed25519_public_key(VERIFIER)
    verdict["receipts"][0] = asdict(replace(receipts[0], worker_claim_sha256="a" * 64).signed(VERIFIER))
    with pytest.raises(ValueError, match="collected claim"):
        campaign._accept_verdict(manifest, collection, verdict, public, c)
    assert c._cell(manifest.sha256)["winner"] is None
    verdict["receipts"][0] = asdict(receipts[0])
    campaign._accept_verdict(manifest, collection, verdict, public, c)
    assert c._cell(manifest.sha256)["winner"] == lease.attempt_id


def test_yield_reissue_offer_timeout_and_advisory_isolation(ctx):
    c = ctx.backend(failures=1, max_generations=3).v2
    key = ctx.manifest.sha256
    lease = c.start(*request(ctx, c.offer(ctx.manifest)))
    notice = wire.LeaseYieldReport(ctx.worker.worker_key_id, lease.sha256, lease.attempt_id,
                                   "keyboard", 10, 11, 12).signed(WORKER)
    assert notice.exit_code == 75
    with pytest.raises(ValueError):
        c.report(replace(notice, reason="changed"))
    before = c.db.total_changes
    c.boinc_result({"attempt_id": lease.attempt_id, "exit_code": 1})
    assert c.db.total_changes == before
    assert c.report(notice).non_yield_failure_count == 0
    with pytest.raises(ValueError):
        c.report(notice)
    offer = wire.BoincWorkOfferRef.parse(wire.loads(c._cell(key)["offer"]))
    new = c.start(*request(ctx, offer, nonce="c" * 32))
    terminal = c.transition(new, "SUPERSEDE")
    assert terminal.transition_seq == 1 and terminal.prev_lease_sha256_or_none == new.sha256
    assert c._cell(key)["route"] == "REQUEUE"
    ctx.now += 30
    c.sweep(key)
    row = c._cell(key)
    assert row["route"] == fed.FALLBACK and row["failures"] == 0
    expired = wire.BoincWorkOfferRef.parse(wire.loads(row["offer"]))
    sent = []
    assert c.reconcile_outbound(lambda q, i, k, m: sent.append((k, m)) is None)
    assert sent[-1] == ("offer_cancel", dict(kind="offer_cancel", offer_id=expired.offer_id,
                                             workunit_name=expired.boinc_wu_name))


def pilot_graph(ctx, tmp_path, family):
    deep = family == DagModelFamily.DSV41_UNIT_JSON
    capture, depth, seal, score = (("dsv41_capture", "dsv41_depth_gate", "dsv41_encode", "dsv41_b2")
                                  if deep else ("capture", "qwen_depth_gate", "wire", "stage1"))
    producer, pilot = seal + "[expert]", seal + "[pilot]"
    edges = {capture: (), pilot: (capture,), producer: (capture,), seal: (pilot, producer), score: (seal,)}
    if deep:
        edges[depth] = (capture, pilot)
        edges[producer] += (depth,)
    else:
        edges["export-stage4[student]"] = ("wire", "capture", "solve")
        edges.update(solve=(score,), stage4=("solve", "export-stage4[student]"), verify=("stage4",))
    base = CampaignGraph({n: Node(("worker", n), p) for n, p in edges.items()}, root=tmp_path,
                         prepare=lambda n, p: p, accept=campaign.accept, store=campaign.CampaignStore)
    jobs = ("qwen_depth_gate", "expert_prep", "verify_queue", "trusted_fallback", "mode_a",
            "dsv41_solve", "dsv41_export", "dsv41_served", "shipcard")
    spec = campaign.FederatedPilot(family=family, experts={producer: ctx.manifest}, depth_pilots=(pilot,),
        nodes={n: Node(("trusted", n)) for n in jobs}, controller=dict(object_root=ctx.root, keys={PUBLIC: CONTROLLER}),
        verifier_public_key=wire.ed25519_public_key(VERIFIER), prepare=lambda *_: {}, accept=campaign.accept)
    return base, spec


@pytest.mark.parametrize("family", list(DagModelFamily))
def test_real_graph_orders_the_pilots_seal_and_release(ctx, tmp_path, family):
    base, spec = pilot_graph(ctx, tmp_path, family)
    deep = family == DagModelFamily.DSV41_UNIT_JSON
    depth, seal, score = (("dsv41_depth_gate", "dsv41_encode", "dsv41_b2") if deep else
                          ("qwen_depth_gate", "wire", "stage1"))
    producer, pilot = seal + "[expert]", seal + "[pilot]"
    graph = campaign.federated_pilot_graph(base, spec, max_failures=2, max_row_rel_frob=3.0)
    key = ctx.manifest.sha256
    first, second = (f"federated_collect[{key}.{i}]" for i in range(2))
    fallback = f"trusted_fallback[{key}]"
    assert depth in graph.parents[f"expert_prep[{key}]"]
    assert graph.nodes[first].argv == (fed.V2_SCHEMA, key)
    assert first in graph.parents[f"verify_queue[{key}.0]"]
    assert f"verify_queue[{key}.0]" in graph.parents[second]
    assert f"verify_queue[{key}.1]" in graph.parents[fallback] and fallback in graph.parents[seal]
    assert seal in graph.parents[score] and ("dsv41_solve" if deep else "solve") in graph.parents["mode_a"]
    assert "mode_a" in graph.parents["dsv41_export" if deep else "stage4"]
    assert graph.prepare(first, {})["manifest"] == asdict(ctx.manifest)
    verify = graph.prepare(f"verify_queue[{key}.0]", {first: dict(collection={}), f"expert_prep[{key}]": dict(reference={})})
    assert verify["dsv41"] is deep and verify.get("max_row_rel_frob") == (3.0 if deep else None)
    assert producer not in graph.nodes and pilot in graph.nodes
    stages = list(FederatedDagStage)
    stages[1], stages[3] = stages[3], stages[1]
    with pytest.raises(ValueError):
        validate_dag_stage_order((dsv if deep else catalog).FEDERATED_DAG_FAMILY, stages)
    with pytest.raises(ValueError, match="pilot"):
        campaign.federated_pilot_graph(base, replace(spec, experts={pilot: ctx.manifest}))


def json_pin(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wire.codec.encoded(doc))
    return campaign._file(path)


def test_pilot_dispatch_rejects_sparse_depth_edges_and_native_only_work(ctx, tmp_path):
    base, pilot = pilot_graph(ctx, tmp_path, DagModelFamily.DSV41_UNIT_JSON)
    target, = pilot.experts
    bulk = replace(base.nodes[target], after=(), any_after=("dsv41_depth_gate",))
    sparse = CampaignGraph(base.nodes | {target: bulk}, root=base.root, prepare=base.prepare,
                           accept=base.accept, store=base.store)
    with pytest.raises(ValueError, match="assembly-only"):
        campaign.federated_pilot_graph(sparse, pilot)
    for plan, delta, reason in ((dict(numeric_contract="urtq1-2"), False, "numeric_contract"),
                                (dict(codec_family={"640": "MXL1"}, menus=dict(routed=[2.5])), False, "codec family"), ({}, True, "delta")):
        unit = dict(kind="experts", rates=[2.5], delta=delta)
        base.prepare = lambda *_: dict(op="encode", plan_doc=plan, unit=unit)
        with pytest.raises(ValueError, match=reason):
            campaign.federated_pilot_graph(base, pilot)


def test_trusted_solve_publishes_and_recovers_the_same_solution(ctx, tmp_path, monkeypatch):
    base, pilot = pilot_graph(ctx, tmp_path, DagModelFamily.DSV41_UNIT_JSON)
    name, seen = "dsv41_solve", []

    def accept(stage, spec, output):
        seen.append((stage, spec, output.name))
        return dict(solution=campaign._file(output / "solution.json"))

    def bind():
        trusted = replace(pilot, prepare=lambda stage, parents: dict(stage=stage), accept=accept)
        graph = campaign.federated_pilot_graph(base, trusted, max_failures=1)
        parents = {p: SimpleNamespace(spec=SimpleNamespace(node_key=str(i + 1) * 64))
                   for i, p in enumerate(graph.parents[name])}
        node = graph.nodes[name]
        job = graph.bind(name, parents, dict.fromkeys(parents, {})).on_hosts(node, 1, ("dl380g10",))
        assert job.spec.operation not in campaign.PRIVATE and "limits" not in job.request
        return graph, node, job

    def run(args):
        stage, spec, output = args
        assert stage == name and wire.loads(Path(spec).read_bytes()) == dict(stage=name)
        json_pin(Path(output) / "solution.json", dict(chosen=42))

    graph, node, job = bind()
    record = job.attempt(1, write=True)
    monkeypatch.setenv("OUT", str(job.root / "1"))
    assert campaign.run_worker(run, name, *record.argv[-3:]) == 0
    installed = job.verify(node, record, graph.accept, install=True)
    assert campaign._doc(installed["solution"]) == dict(chosen=42)
    graph, node, restarted = bind()
    assert restarted.verify(node, record, graph.accept, install=False) == installed
    assert seen == [(name, dict(stage=name), "result")] * 2


@pytest.mark.parametrize("missing", ["limits", "memory"])
def test_native_solve_needs_memory_limits_and_evidence(tmp_path, missing):
    name = "dsv41_solve"
    node = Node(("worker", name))
    if missing == "memory":
        node = replace(node, resource_req=replace(node.resource_req, host_limit_bytes=1 << 30))
    graph = CampaignGraph({name: node}, root=tmp_path, prepare=lambda *_: dict(op="solve"),
                          accept=lambda *_: pytest.fail("accepted without memory evidence"), store=campaign.CampaignStore)
    job = graph.bind(name, {}, {}).on_hosts(node, 1, ("dl380g10",))
    assert job.spec.operation == name and name in campaign.PRIVATE
    result = job.root / "1" / "result"
    json_pin(result / "solve.json", {})
    campaign.publish_staged_json(result.parent / "completion.json", dict(key=job.spec.node_key, attempt=1,
                                 request=job.digest, tree=campaign._campaign_tree(result, name)))
    with pytest.raises(KeyError, match=missing):
        job.verify(node, job.attempt(1), graph.accept, install=True)


def test_qwen_stage9_prepares_with_the_rebound_catalog(ctx, tmp_path):
    base, spec = pilot_graph(ctx, tmp_path, DagModelFamily.QWEN4_WIRE_CATALOG)
    docs = dict(draw={}, selection=dict(stage4=dict(arms=dict(student=dict(assignment="approved")))))
    base.prepare = lambda name, parents: campaign._prepare(docs, name, parents)
    graph = campaign.federated_pilot_graph(base, spec)
    old = json_pin(tmp_path / "candidate/catalog.json", dict(catalog="old"))
    new = json_pin(tmp_path / "trusted/catalog.json", dict(catalog="new"))
    seal = json_pin(tmp_path / "seal.json", dict(candidate_pool_id=str(tmp_path / "candidate"),
        trusted_pool_id=str(tmp_path / "trusted"), candidate_manifest_sha256=old["sha256"],
        trusted_manifest_sha256=new["sha256"], trusted_pool_sealed=True))
    parents = dict(mode_a=dict(seal=seal, catalog=new), wire=dict(catalog=old), capture=dict(hessian_reference={}), solve={})
    name = "export-stage4[student]"
    assert "mode_a" in graph.parents[name]
    prepared = graph.prepare(name, parents)
    assert prepared["measurement"]["catalog"] == new and prepared["arms"]["student"]["assignment"] == "approved"
    assert parents["wire"]["catalog"] == old
    parents["mode_a"]["catalog"] = old
    with pytest.raises(ValueError):
        graph.prepare(name, parents)


def test_checkpoint_python_is_inert_and_outside_import_paths(tmp_path, monkeypatch):
    root = tmp_path / "source"
    (root / "encoding").mkdir(parents=True)
    name = "encoding/encoding.py"
    data = b"raise RuntimeError('checkpoint executed')\n"
    (root / name).write_bytes(data)
    pins = {name: bytes_sha256hex(data)}
    assert pqx_export.check_source_files(root, pins, {}, {name}) == {name: root / name}
    with pytest.raises(ValueError, match="digest"):
        pqx_export.check_source_files(root, {name: "f" * 64}, {}, {name})
    monkeypatch.syspath_prepend(str(root))
    with pytest.raises(ValueError, match="import path"):
        pqx_export.check_source_files(root, pins, {}, {name})


def render_file(file, leaf):
    header, data, decisions, whole = {}, bytearray(), {}, IncrementalSha256()
    for rate in (2, 3):
        key = f"{leaf}|{format_urtq_name(rate)}"
        planes = []
        for suffix, dtype, shape, raw in (
            ("ext.trellis", "I16", (1, 1, 16 * rate), bytes(32 * rate)),
            ("su", "BF16", (16,), bytes(32)), ("sv", "BF16", (16,), bytes(32)),
            ("urtq1", "I32", (), b"UTQ1"),
        ):
            name = key + "." + suffix
            planes.append(Dsv41CellPlane(name, dtype, shape, raw))
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
            data.extend(raw)
        digest = compute_dsv41_cell_wire_sha256(planes)
        decisions[key] = resolve_mode_a_cell(digest, digest, trusted_guard_passed=True, resolve_round=0,
                                              max_resolve_rounds=1)
    for name, entry in sorted(header.items()):
        lo, hi = entry["data_offsets"]
        dtype = {"I16": "torch.int16", "I32": "torch.int32", "BF16": "torch.bfloat16"}[entry["dtype"]]
        whole.update(f"{name}|{dtype}|{entry['shape']}|".encode())
        whole.update(data[lo:hi])
    raw = wire.codec.encoded(header)
    raw += b" " * (-len(raw) % 8)
    file.write_bytes(len(raw).to_bytes(8, "little") + raw + data)
    return dict(bytes=len(data), tensors_sha256=whole.hexdigest()), decisions, {min(header)}


def test_every_trusted_file_cell_needs_a_stage8_decision(tmp_path):
    file = tmp_path / "pool.safetensors"
    meta, decisions, wanted = render_file(file, "layer")
    digest = meta["tensors_sha256"]
    render = dict(file=file.name, tensors_sha256=digest)
    assert pqx_export.pool_tensor_digests(file, digest, wanted, (render, decisions)).keys() == wanted
    decisions.popitem()
    with pytest.raises(ValueError, match="unbound Stage 8 cell"):
        pqx_export.pool_tensor_digests(file, digest, wanted, (render, decisions))


@pytest.mark.parametrize("defect", [None, "fallback", "mixed", "missing", "unsigned", "other claim", "other pin", "guard", "wire", "marker",
                                    "lattice", "no plan"])
def test_dsv_mode_a_acceptance_and_export_check_each_signed_leaf(ctx, tmp_path, defect):
    from prismaquant.pqx_b2_pool import read_unit

    base, pilot = pilot_graph(ctx, tmp_path, DagModelFamily.DSV41_UNIT_JSON)
    original, pool = tmp_path / "candidate", tmp_path / "trusted"
    # A mixed pool holds MXL1 at 3 and 3.25 bpw. No URTQ1 receipt can bind a cell of these rungs.
    rate = 3 if defect == "lattice" else 2
    label, part = format_urtq_name(rate), "L01-e003-004"
    sources, trusted, pins, cells, selection = {}, {}, {}, {}, {}
    for role in wire.EXPERT_ROLE_ORDER:
        leaf = f"layers.1.ffn.experts.3.{role}"
        key = f"{leaf}|{label}"
        digest = bytes_sha256hex(leaf.encode())
        source = wire.ServerVerifiedReceipt("2" * 64, ctx.manifest.sha256, ctx.manifest.cell_id, leaf, role,
            NOW, label, digest, 1., True, "CANDIDATE", ctx.manifest.software).signed(VERIFIER)
        result = replace(source, verification_mode="MODE_A_TRUSTED_REENCODE").signed(VERIFIER)
        if defect == "fallback":
            result = replace(source, verification_mode="TRUSTED_FALLBACK_ENCODE", worker_claim_sha256=None).signed(VERIFIER)
        sources[key], trusted[key], pins[key] = asdict(source), asdict(result), source.sha256
        cells[key] = dict(candidate_wire_sha256=digest, trusted_wire_sha256=digest, trusted_guard_passed=True,
                          resolve_round=0, max_resolve_rounds=1)
        selection[leaf] = label
    unit = dict(cells=[[leaf, r, True] for leaf in selection for r in ((2, 3, 3.25) if defect in ("mixed", "lattice") else (rate,))]
                + [["layers.1.attn.wq_a", 4, True]])
    if defect == "missing":
        del trusted[key]
    elif defect == "unsigned":
        trusted[key]["signature"] = ""
    elif defect == "other claim":
        trusted[key] = asdict(replace(result, worker_claim_sha256="8" * 64).signed(VERIFIER))
    elif defect == "other pin":
        pins[key] = "a" * 64
    elif defect == "guard":
        trusted[key] = asdict(replace(result, fp64_row_collapse_guard_passed=False).signed(VERIFIER))
    elif defect == "wire":
        trusted[key] = asdict(replace(result, wire_sha256="a" * 64).signed(VERIFIER))
    elif defect == "marker":
        unit["verified"] = {}
    candidate_unit = json_pin(original / part / "COMPLETE.json", dict(unit, verified=pins, candidate_receipts=sources))
    candidate = json_pin(original / "POOL_MANIFEST.json", dict(federated_candidate=True, units={part: candidate_unit["sha256"]}))
    release_unit = json_pin(pool / part / "COMPLETE.json", unit)
    mode = dict(candidate_pool_id=str(original), candidate_manifest_sha256=candidate["sha256"], cells=cells,
                trusted_receipts=trusted)
    manifest = dict(units={part: release_unit["sha256"]}, mode_a=mode)
    if defect in ("mixed", "lattice"):
        manifest["plan"] = dict(codec_family={"512": "URTQ1", "768": "MXL1", "832": "MXL1"})
    if defect in ("mixed", "lattice", "no plan"):
        manifest["mxl1_b2"] = {}
    release = json_pin(pool / "POOL_MANIFEST.json", manifest)
    seal = dict(candidate_pool_id=str(original), candidate_manifest_sha256=candidate["sha256"],
                trusted_pool_id=str(pool), trusted_manifest_sha256=release["sha256"], trusted_pool_sealed=True)
    refs = dict(seal=json_pin(tmp_path / "seal.json", seal), pool=release)
    graph = campaign.federated_pilot_graph(base, replace(pilot, accept=lambda *_: refs))
    export = graph.prepare("dsv41_export", dict(mode_a=refs))
    assert export["verifier_public_key"] == pilot.verifier_public_key.hex()
    assert graph.prepare("shipcard", dict(mode_a=refs))["build"]["trusted_pool_manifest_sha256"] == release["sha256"]
    evidence = dict(pool_manifest_sha256=release["sha256"], bound=dict(pool=str(pool)))

    def accept():
        return graph.accept("mode_a", dict(candidate=candidate), tmp_path)

    def check_export():
        return pqx_export._release_decisions(export, manifest, pool, evidence, selection)

    if defect in (None, "fallback", "mixed"):
        assert accept() == refs
        assert check_export().keys() == cells.keys()
        selection[leaf] = format_urtq_name(3)
        with pytest.raises(ValueError, match="selected candidate"):
            check_export()
    else:
        for check in (accept, check_export):
            with pytest.raises(ValueError, match="receipt|signature|volunteer candidate|codec_family of its plan"):
                check()
        if defect == "marker":
            with pytest.raises(ValueError, match="volunteer candidate"):
                read_unit(pool, evidence, part, release_unit["sha256"])


def test_dsv_unit_retains_all_rejected_tensors_without_native_receipts(ctx, tmp_path):
    out = tmp_path / "unit"
    out.mkdir()
    unit = dict(id="L01-e003-004", kind="experts", layer=1, experts=[3, 4])
    plan = dict(menus=dict(routed=[2, 3]))
    guard = dict(version=1, base=dict(rel_frob=.5, row_rel_frob=2, row_min_rel_frob=.35), max_row_rel_frob=3)
    spec = dict(unit=unit, plan_doc=plan, guard=guard, digests={}, bind=dict(claim="federated"), manifests={},
                capture={}, code_sha256="9" * 64)
    receipts = []
    for leaf in dsv.leaves_of(unit, plan):
        spec["manifests"][leaf] = ctx.manifest.sha256
        role = leaf.rsplit(".", 1)[-1]
        file = out / f"{role}.safetensors"
        meta, decisions, _ = render_file(file, leaf)
        rows = []
        for rate in (2, 3):
            fmt, ok = format_urtq_name(rate), rate == 3
            g = dict(rel_frob=.1 if ok else 1., max_row_rel_frob=1., reasons=[] if ok else ["rel_frob"])
            rows.append(dict(leaf=leaf, format=fmt, rate=rate, shape=[16, 16], scale_dtype="bf16",
                wire_bytes=32*rate+68, resident_bytes=32*rate+64, unit_price=True, price="unit (routed policy)",
                guard_version=1, guard=g, proxy_error=1., rejected=g["reasons"], admitted=ok))
            receipts.append(wire.ServerVerifiedReceipt("2" * 64, ctx.manifest.sha256, ctx.manifest.cell_id,
                leaf, role, NOW, fmt, decisions[f"{leaf}|{fmt}"].bound_wire_sha256, 1., ok, "CANDIDATE",
                ctx.manifest.software).signed(VERIFIER))
        dsv.write_dsv41_json(file.with_suffix(".json"), dict(files={file.name: meta}, rows=rows,
                             bind=spec["bind"], digests={}, guard=guard))
    from prismaquant import pqx_dsv41_federated_unit as dsv_fed

    public = wire.ed25519_public_key(VERIFIER)
    dsv_fed.write_federated_unit(out, spec, receipts, verifier_key=public)
    doc = wire.loads((out / "unit.json").read_bytes())
    assert len(doc["verified"]) == 6 and sum(not ok for _, _, ok in doc["cells"]) == 3
    assert doc["verified"] == {k: wire.ServerVerifiedReceipt.parse(v).sha256 for k, v in doc["candidate_receipts"].items()}
    assert not {"host", "job", "wall_s", "peak_bytes", "memory"} & doc.keys()
    receipts[0] = replace(receipts[0], wire_sha256="0" * 64).signed(VERIFIER)
    with pytest.raises(ValueError, match="wire or verdict"):
        dsv_fed.write_federated_unit(out, spec, receipts, verifier_key=public)


def test_read_pool_accepts_flagged_candidate_pool_and_refuses_unflagged_volunteer_units(ctx, tmp_path):
    from prismaquant.pqx_b2_pool import read_pool

    part = "L01-e003"
    leaf = "model.layers.1.mlp.experts.3.gate_proj"
    pool = tmp_path / "candidate_pool"
    unit_dir = pool / part
    unit_dir.mkdir(parents=True)
    guard = dict(version=1, base=dict(rel_frob=.5, row_rel_frob=2, row_min_rel_frob=.35), max_row_rel_frob=3)
    digests = dict(config_sha256="a" * 64, index_sha256="b" * 64)
    bound = dict(pool=str(pool))
    bind = bound | dict(unit=part, claim="federated")
    file = unit_dir / "gate_proj.safetensors"
    meta, decisions, _ = render_file(file, leaf)
    rows, cells_list, verified = [], [], {}
    for rate in (2, 3):
        fmt, ok = format_urtq_name(rate), rate == 3
        g = dict(rel_frob=.1 if ok else 1., max_row_rel_frob=1., reasons=[] if ok else ["rel_frob"])
        rows.append(dict(leaf=leaf, format=fmt, rate=rate, shape=[16, 16], scale_dtype="bf16",
            wire_bytes=32 * rate + 68, resident_bytes=32 * rate + 64, unit_price=True, price="unit",
            guard_version=1, guard=g, proxy_error=1., rejected=g["reasons"], admitted=ok))
        cells_list.append([leaf, rate, ok])
        verified[f"{leaf}|{fmt}"] = decisions[f"{leaf}|{fmt}"].bound_wire_sha256
    marker_name = "gate_proj.json"
    dsv.write_dsv41_json(unit_dir / marker_name, dict(files={file.name: meta}, rows=rows,
                         bind=bind, digests=digests, guard=guard))
    marker_sha = wire.bytes_sha256hex((unit_dir / marker_name).read_bytes())
    dsv.write_dsv41_json(unit_dir / "COMPLETE.json", dict(
        schema="dsv41.pool_unit.v2", bind=bind, verified=verified, files={file.name: meta},
        markers={marker_name: marker_sha}, cells=sorted(cells_list), rejected=1, without_rate=[],
        unit_price_leaves=[leaf], unit_record_sha256="c" * 64))
    unit_sha = wire.bytes_sha256hex((unit_dir / "COMPLETE.json").read_bytes())
    plan = dict(units={"L1.E3.gate": dict(out_features=16, in_features=16)},
                source_keys={}, expert_units={"L1.E3.gate": dict(tensor=leaf + ".weight")})

    def write_manifest(*, flagged):
        doc = dict(schema="dsv41.pool_manifest.v1", bound=bound, native_fallback=[], units={part: unit_sha})
        if flagged:
            doc["federated_candidate"] = True
        dsv.write_dsv41_json(pool / "POOL_MANIFEST.json", doc)
        return dict(bound=bound, guard=guard, **digests,
                    pool_manifest_sha256=wire.bytes_sha256hex((pool / "POOL_MANIFEST.json").read_bytes()))

    evidence = write_manifest(flagged=True)
    loaded = read_pool(pool, plan, evidence, workers=1)
    assert loaded.keys() == {("L1.E3.gate", format_urtq_name(2)), ("L1.E3.gate", format_urtq_name(3))}

    unflagged_evidence = write_manifest(flagged=False)
    with pytest.raises(ValueError, match="volunteer candidate"):
        read_pool(pool, plan, unflagged_evidence, workers=1)


def cache_file(root, key):
    header, data = {}, bytearray()
    for name, dtype, shape, raw in (
        ("ext.trellis", "I16", [1, 1, 32], bytes(64)), ("urtq1", "I32", [], b"UTQ1"),
        ("su", "BF16", [16], bytes(32)), ("sv", "BF16", [16], bytes(32)),
    ):
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(data), len(data) + len(raw)])
        data.extend(raw)
    raw = wire.codec.encoded(header)
    raw += b" " * (-len(raw) % 8)
    path = root / key.path
    path.parent.mkdir(parents=True)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + data)
    return path, bytes_sha256hex(bytes(data))


@pytest.mark.parametrize("deep", [True, False])
def test_fallback_checks_signed_wires_and_refuses_volunteer_markers(ctx, tmp_path, deep):
    from prismaquant.pqx_pool import CacheKey

    rates = (2, 3) if deep else (2,)
    computation = replace(ctx.manifest.computation, candidate_rate_menu=rates)
    manifest = replace(ctx.manifest, computation=computation, k=16, n=16).signed(CONTROLLER)
    files, group, receipts = {}, {}, []
    for role in wire.EXPERT_ROLE_ORDER:
        leaf = f"layers.1.ffn.experts.3.{role}"
        if deep:
            name = role + ".safetensors"
            files[name], decisions, _ = render_file(tmp_path / name, leaf)
        else:
            key = CacheKey(leaf, 2, "urtq1_cubic", "source", "draw", "encoder", 0., 1, "unit", "ieee_fp32",
                           quant_format="urtq1", scale_dtype="bf16")
            path, digest = cache_file(tmp_path, key)
            group[leaf] = dict(cache_key=asdict(key), shape=[16, 16], size=path.stat().st_size,
                               sha256=bytes_sha256hex(path.read_bytes()), admitted=True)
        for label in manifest.expected_rate_bytes_map:
            if deep:
                digest = decisions[f"{leaf}|{label}"].bound_wire_sha256
            receipts.append(wire.ServerVerifiedReceipt(None, manifest.sha256, manifest.cell_id, leaf, role,
                NOW, label, digest, 1., True, "TRUSTED_FALLBACK_ENCODE", manifest.software).signed(VERIFIER))
    tree = dict(schema="dsv41.encode_unit.v1", files=files) if deep else dict(catalog={format_urtq_name(2): group})
    role = "unit" if deep else "shard/0"

    def accept():
        pins = {role: json_pin(tmp_path / "unit.json", tree),
                "receipts": json_pin(tmp_path / "receipts.json", list(map(asdict, receipts)))}
        campaign._accept_assembly(pins, dict(route=fed.FALLBACK, manifest=asdict(manifest)),
                                  wire.ed25519_public_key(VERIFIER), deep)

    accept()
    good = receipts[0]
    receipts[0] = replace(good, wire_sha256="0" * 64).signed(VERIFIER)
    with pytest.raises(ValueError, match="fallback wire"):
        accept()
    receipts[0] = good
    (tree if deep else group[leaf])["verified"] = {}
    with pytest.raises(ValueError, match="volunteer marker"):
        accept()


def test_guard_rejection_and_qwen_strict_rebind(ctx, tmp_path):
    from prismaquant.dag_federated_contracts import CandidateCellRecord
    from prismaquant.pqx_pool import CacheKey

    leaf, fmt = "layers.1.ffn.experts.3.w1", format_urtq_name(2)
    key = CacheKey(leaf, 2, "urtq1_cubic", "source", "draw", "encoder", 0., 1, "unit", "ieee_fp32",
                   quant_format="urtq1", scale_dtype="bf16")
    pool, release = tmp_path / "candidate", tmp_path / "trusted"
    path, wire_digest = cache_file(pool, key)
    record = dict(cache_key=asdict(key), shape=[16, 16], size=path.stat().st_size,
                  sha256=bytes_sha256hex(path.read_bytes()), guard=dict(reasons=["rel_frob"]))
    cell = CandidateCellRecord(leaf, 2, ctx.worker.worker_key_id, wire_digest, 132, "store/payload", True)
    receipt = wire.ServerVerifiedReceipt("2" * 64, ctx.manifest.sha256, ctx.manifest.cell_id, leaf, "w1", NOW,
                                         fmt, cell.wire_sha256, 1, False, "CANDIDATE", ctx.manifest.software).signed(VERIFIER)
    candidate = {}
    catalog.record_federated_wire(candidate, cell, record, receipt,
        verifier_key=wire.ed25519_public_key(VERIFIER), manifest_sha256=ctx.manifest.sha256, pool=pool)
    entry = candidate[fmt][leaf]
    assert entry["admitted"] is False and entry["federated"]["collected"]["wire_path_or_ref"] == "store/payload"
    assert not {"host", "job", "peak_bytes"} & entry.keys()
    seal = TrustedPoolSealContract(candidate_pool_id=str(pool), trusted_pool_id=str(release),
        candidate_manifest_sha256="3" * 64, trusted_manifest_sha256="4" * 64, trusted_pool_sealed=True)
    trusted = {fmt: {leaf: dict(record, sha256="b" * 64, admitted=True, guard=dict(reasons=[]))}}
    b2 = dict(cache_key=asdict(key), cache_size=record["size"], wire_sha256="b" * 64)
    choices = {leaf: dict(format=fmt, candidate_wire_sha256=record["sha256"], b2_cache_sha256=record["sha256"], b2_row=b2,
        verification=dict(trusted_guard_passed=True, b2_row_wire_sha256="b" * 64,
                          assignment_within_tolerance=True, resolve_round=0, max_resolve_rounds=1))}
    def rebind():
        return catalog.rebind_mode_a_catalog({fmt: {leaf: record}}, trusted, choices, seal=seal,
                                             pool_id=str(release), manifest_sha256="4" * 64)
    assert rebind() == trusted
    b2["wire_sha256"] = record["sha256"]
    with pytest.raises(ValueError, match="wire_sha256"):
        rebind()
    file, _ = cache_file(release, key)
    b2["wire_sha256"] = trusted[fmt][leaf]["sha256"] = record["sha256"]
    public = wire.ed25519_public_key(VERIFIER)
    passed = replace(receipt, fp64_row_collapse_guard_passed=True).signed(VERIFIER)
    record["guard"] = dict(reasons=[])
    cell = replace(cell, guard_rejected=False)
    args = dict(verifier_key=public, manifest_sha256=ctx.manifest.sha256, pool=pool)
    strict = {}
    catalog.record_federated_wire(strict, cell, record, receipt, **args)
    assert strict[fmt][leaf]["admitted"] is False
    with pytest.raises(ValueError, match="trusted guard"):
        catalog.record_federated_wire({}, replace(cell, guard_rejected=True), record, receipt, **args)
    candidate = {}
    catalog.record_federated_wire(candidate, cell, record, passed, **args)
    choices[leaf].update(candidate_wire_sha256=passed.wire_sha256,
                         trusted_receipt=asdict(replace(passed, verification_mode="MODE_A_TRUSTED_REENCODE").signed(VERIFIER)),
                         verification=dict(trusted_guard_passed=True, resolve_round=0, max_resolve_rounds=1))
    def verify():
        return catalog.rebind_mode_a_catalog(candidate, trusted, choices, seal=seal, pool_id=str(release),
                                             manifest_sha256="4" * 64, verifier_key=public)
    assert verify() == trusted
    file.write_bytes(file.read_bytes()[:-1] + b"X")
    trusted[fmt][leaf]["trusted_wire_sha256"] = passed.wire_sha256
    b2["wire_sha256"] = trusted[fmt][leaf]["sha256"] = bytes_sha256hex(file.read_bytes())
    with pytest.raises(ValueError, match="wrong trusted leaf"):
        verify()
