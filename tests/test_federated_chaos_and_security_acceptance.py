"""Offline federation acceptance. Each worker uses one CPU, three input readers and a 1 GiB budget."""

import asyncio
from contextlib import ExitStack, closing
from dataclasses import asdict, replace
import errno
from io import BytesIO
from itertools import count
import os
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.torch import save
import torch

from prismaquant import campaign_disk_governor as disk, dag_boinc_adapter as boinc
from prismaquant import dag_federated_backend as fed, dag_federated_compute_entry as child
from prismaquant import dag_federated_enrollment as enroll, dag_federated_prep as prep, dag_federated_protocol as wire
from prismaquant import dag_federated_r2_meter as r2, dag_federated_relay as relay
from prismaquant import dag_federated_verify_v2 as verify, federated_release_contracts as release
from prismaquant import pact_campaign_reconcile as campaign, pq_worker_daemon_v2 as daemon
from prismaquant import pq_worker_sandbox as sandbox, shipcard, shipcard_slots
from prismaquant.artifact_store import publish_atomic
from prismaquant.campaign_registry import CampaignRegistry, CampaignStatus, campaign_source_weight_identity
from prismaquant.dag_federated_contracts import PoolStorageSnapshot, VolunteerEventKind
from prismaquant.dag_protocol import FailureClass, JobSpec, JobState
from prismaquant.dag_reconciler import ControllerLedger
from prismaquant.digests import bytes_sha256hex as digest
from prismaquant.federated_release_contracts import CampaignLifecycleState as State
from prismaquant.urtq_names import format_urtq_name


CONTROLLER, WORKER, VERIFIER = (bytes([i]) * 32 for i in (1, 2, 3))
CONTROL_KEY, WORKER_KEY, VERIFY_KEY = map(wire.ed25519_public_key, (CONTROLLER, WORKER, VERIFIER))
WORKER_ID = wire.worker_key_id_from_public_key(WORKER_KEY)
PUBLIC = wire.TrustClass.PUBLIC_VOLUNTEER
PUBLISHER = wire.CampaignPublisherSpec("Open Compute Guild", "guild", "open-guild/Model-PQX", "MIT", "open-guild")
SOURCE, PROJECT = "upstream/Model", "https://boinc.example.org/pq/"
API, METER = "https://relay.example.org", "https://meter.example.org"
CDN = "https://cdn-lfs.hf.co/model.safetensors"
NOW, RATE, PIN = 1_800_000_000, 2, "a" * 64
LABEL = format_urtq_name(RATE)
CPU = child.ReferenceCpuWireBackend()
NUMERIC = wire.codec.encoded(dict(encoder=CPU.encoder_contract_version, scale=wire.WIRE_SCALE_DTYPE))
DATASET = "storage_pool/pq-campaigns"
SNAPSHOT = DATASET + "@grace"
POOL = PoolStorageSnapshot(pool_name="storage_pool", pool_total_bytes=100 << 20, pool_used_bytes=50 << 20,
                           ops_reserve_bytes=0, dataset_quota_bytes=20 << 20, dataset_used_bytes=0,
                           fs_total_bytes=100 << 20, fs_used_bytes=50 << 20,
                           outstanding_unmaterialized_claims_bytes=0)
DEMAND = dict(base_weight_bytes=2048, rolling_gram_bytes=1088, cold_expert_gram_bytes=0,
              candidate_pool_bytes=4096, trusted_pool_bytes=4096, export_bytes=1 << 20,
              scratch_bytes=4096, retry_bytes=4096, zfs_overhead_bytes=4096)


@pytest.fixture(scope="module", autouse=True)
def cpu_budget():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    serial = count(1)
    tokens = SimpleNamespace(token_hex=lambda size: f"{next(serial):0{2 * size}x}")
    for module in (wire, fed, daemon):
        monkeypatch.setattr(module, "secrets", tokens)
    monkeypatch.setenv("PQ_SHIPCARD_RS_THREADS", "1")
    root = tmp_path / DATASET
    root.mkdir(parents=True)
    weights = {role: torch.full((16, 16), i, dtype=torch.bfloat16)
               for i, role in enumerate(wire.EXPERT_ROLE_ORDER, 1)}
    model = tmp_path / "model.safetensors"
    model.write_bytes(save(weights))
    inventory = [dict(path="config.json"), dict(path=model.name, size=model.stat().st_size,
                                               lfs=dict(oid=digest(model.read_bytes())))]
    source = campaign_source_weight_identity(SOURCE, inventory)
    slices = [prep.safetensors_weight_slice(model, name, key, k=16, n=16)
              for name, key in zip(weights, prep.WEIGHT_ROLES, strict=True)]
    gram = np.eye(16, dtype=np.float32)
    inputs = prep.build_expert_input_manifest(window=prep.RollingGramWindow(tmp_path), layer=1, cell_id="expert-3",
        source_weight_digest=source.sha256, weights=slices, gram_h13=gram, gram_h2=2 * gram)
    computation = wire.ComputationIdentity(source.sha256, "pqx", PIN, CPU.encoder_contract_version,
                                           digest(NUMERIC), (RATE,), PIN, PIN)
    intake = dict(repo_id=SOURCE, source_commit_sha="1" * 40, gated=False, source_public=True, target_public=True,
                  upstream_open_license="MIT", redistribution_approved=True, calibration_disclosure_approved=True,
                  file_inventory=inventory, json_contents_by_path={"config.json": dict(model_type="qwen4_moe")},
                  computation=computation, releases=[wire.ReleaseIdentity(computation.sha256, 2.5, ("sm120",), PIN, PIN, PIN)])
    with ExitStack() as stack:
        registry = stack.enter_context(closing(CampaignRegistry(tmp_path / "registry.db", publisher=PUBLISHER)))
        proposal = registry.propose(**intake)
        cid = proposal.campaign_id
        assert proposal.status == CampaignStatus.PENDING_APPROVAL
        assert registry.approve(cid, operator_id="reviewer").status == CampaignStatus.APPROVED
        runtime = wire.SoftwareProvenanceRef(PIN, "https://issuer.example.org", "cpu-test", PIN, 1, "1.0.0")
        manifest = wire.WorkManifestV2(proposal.binding, computation, runtime, inputs.cell_id, "routed_moe_encode",
                                       16, 16, inputs.sha256).signed(CONTROLLER)
        consent = wire.VolunteerCampaignConsent(WORKER_ID, cid, "guild", SOURCE, PUBLISHER.public_target_hf_repo,
                                                "MIT", NOW - 1, 75, 120).signed(WORKER)
        cap = wire.HardwareCapabilityRecord("linux", "aarch64", "sm_121a", "13", "595", PIN, "fp64",
                                            (16, 16), (RATE,), 128, True, True, False, False, 0)
        worker = wire.WorkerIdentity(WORKER_ID, PUBLIC, (manifest.operation,))
        x = SimpleNamespace(root=root, tmp=tmp_path, now=NOW, registry=registry, intake=intake, cid=cid,
                            inputs=inputs, manifest=manifest, consent=consent, cap=cap, weights=weights)
        x.clock = lambda: x.now
        x.queue = stack.enter_context(verify.ScheduledVerifyQueue(max_queue_depth=1, max_queue_age_s=60,
                                                                  max_cpu_threads=1, clock=x.clock))
        x.verifier = verify.ExpertVerifier(manifest=manifest, controller_public_key=CONTROL_KEY,
            leaf_ids={r: r for r in weights}, weights=weights, h13=gram, h2=2 * gram, verifier_seed=VERIFIER,
            trusted_producer_runtime=replace(runtime, image_or_wheel_sha256="b" * 64), clock=x.clock)
        x.relay = stack.enter_context(closing(relay.KeylessRelayV2(
            CONTROL_KEY, {WORKER_ID: WORKER_KEY}, clock=x.clock, max_concurrency=1, body_timeout_s=60)))
        x.meter = stack.enter_context(closing(r2.DurableObjectMeterSimulator(
            r2.R2SpendCeilingConfig(), CONTROL_KEY, clock=x.clock)))

        def backend():
            return stack.enter_context(closing(fed.FederatedPullBackend(tmp_path / "state", clock=x.clock,
                max_unit_failures=2, v2=dict(keys={PUBLIC: CONTROLLER}, workers=[(worker, WORKER_KEY)],
                    object_root=root, project_url=PROJECT, campaign_registry=registry, verify_queue=x.queue))))

        x.restart = backend
        x.backend = backend()
        x.controller = x.backend.v2
        node = fed.collection_node(manifest, after=(), filesystem=root)
        request = dict(name="federated_collect", spec=dict(manifest=asdict(manifest), queue=PUBLIC))
        pin = publish_atomic(tmp_path, wire.codec.encoded(request), name="request.json")
        argv = (*node.argv, str(tmp_path / pin["path"]), pin["sha256"], "1")
        job = JobSpec(PIN, argv, node.resource_req, operation="federated_collect")
        x.sid = x.backend.submit(job, after=()).submission_id
        x.collection = tmp_path / "1/result/collection.json"
        x.bundle = tmp_path / "slot/offer_bundle.json"
        x.bundle.parent.mkdir()
        x.cancelled = []

        def submit_workunit(argv, payload):
            x.bundle.write_bytes(payload)
            offer, work = boinc.validate_boinc_workunit_is_data_only({x.bundle.name: x.bundle})
            assert argv == ["create_work", "--appname", "pq_routed_encode", "--wu_name",
                            offer.boinc_wu_name, offer.boinc_wu_name + ".json"]
            assert work.binding == manifest.binding
            x.relay.push("offer", dict(offer=asdict(offer), manifest=asdict(work)))
            if work == manifest:
                x.offer = x.relay.read("offer", offer.offer_id)

        def deliver(queue, seq, kind, message):
            assert queue == PUBLIC
            if kind == "ack":
                poll_relay(x, message["ack"])
            else:
                x.relay.push(kind, message)
            return True

        client = SimpleNamespace(submit_workunit=submit_workunit, cancel_workunit=x.cancelled.append)
        x.send = boinc.outbound_sender(client, boinc_project_url=PROJECT, controller_public_key=CONTROL_KEY,
                                       clock=x.clock, relay_send=deliver)
        assert x.controller.reconcile_outbound(x.send)
        assert x.relay.read("manifest", manifest.sha256) == manifest
        assert cell(x)["attempt"] is None
        yield x


def cell(x):
    return x.controller._cell(x.manifest.sha256)


def poll_relay(x, ack=()):
    doc = dict(protocol=wire.PROTOCOL_V2, issued_utc_s=int(x.now), nonce=wire.mint_boinc_offer_id(), ack=list(ack))
    doc["signature"] = wire.sign_dsse_ed25519(relay.RELAY_POLL_TYPE, wire.codec.encoded(doc), CONTROLLER)
    return x.relay.poll(doc)


def start_request(x, offer=None):
    offer = offer or x.offer
    return wire.SupervisorStartRequest(offer.offer_id, offer.manifest_sha256, WORKER_ID, x.consent.sha256,
                                       x.cap.sha256, x.now, wire.mint_boinc_offer_id()).signed(WORKER)


def response(status, raw=b"", **headers):
    stream = BytesIO(raw)
    stream.status, stream.headers = status, headers
    return stream


def serve(x, method, url, headers, body):
    if method == "POST":
        doc = wire.loads(body)
        reply = x.relay.dispatch(method, url.removeprefix(API), doc)
        if url == API + "/v2/start" and "lease" not in reply:
            pending, = poll_relay(x)
            assert pending["kind"] == "start" and pending["id"] == reply["id"]
            request = wire.SupervisorStartRequest.parse(pending["record"])
            x.lease = x.controller.start(request, x.consent, x.cap, from_relay=True)
            assert x.controller.reconcile_outbound(x.send)
            x.install_tokens(x.lease)
        return response(404) if reply is None else response(200, wire.codec.encoded(reply))
    if method == "PUT":
        assert url == METER + "/v2/upload"
        if x.offline:
            raise ConnectionError("upload interrupted")
        receipt = x.meter.put(headers["Authorization"].removeprefix("Bearer "), body,
                              content_length=int(headers["Content-Length"]), wire_sha256=headers["X-PQ-Wire-SHA256"])
        x.key = receipt["object_key"]
        return response(200, wire.codec.encoded(receipt))
    assert method == "GET"
    if url == API + "/v2/software":
        reply = x.relay.dispatch("GET", "/v2/software")
        return response(404) if reply is None else response(200, wire.codec.encoded(reply))
    if url == METER + "/v2/object":
        role = headers["Authorization"].removeprefix("Bearer ")
        entry = next(e for e in x.inputs.entries if e.role == role)
        return response(200, (x.tmp / entry.source_uri_or_relpath).read_bytes())
    assert {k.lower() for k in headers} == {"range", "accept-encoding"}
    if url != CDN:
        assert url == f"https://huggingface.co/{SOURCE}/resolve/{'1' * 40}/model.safetensors"
        return response(302, Location=CDN)
    raw = (x.tmp / "model.safetensors").read_bytes()
    extent = headers["Range"].removeprefix("bytes=")
    lo, hi = map(int, extent.split("-"))
    return response(206, raw[lo:hi + 1], **{"Content-Range": f"bytes {extent}/{len(raw)}"})


def run_slot(x, monkeypatch, *, offline=False):
    """Run the installed entry point with the CPU child and in-memory HTTPS endpoints."""
    state, slot = x.tmp / "private", x.bundle.parent
    x.offline = offline

    def store(name, data):
        path = state / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else wire.codec.encoded(data))

    store("client.json", dict(controller_public_key=CONTROL_KEY.hex(), devices={"0": asdict(x.cap)},
        probe="nvidia-smi", client_version="1.0.0", transfer_limit_bytes=1 << 20,
        controller_origin=API, meter_origin=METER))
    store("worker.seed", WORKER)
    store(f"inputs/{x.inputs.sha256}.json", asdict(x.inputs))
    store(f"contracts/{digest(NUMERIC)}", NUMERIC)
    store(f"consent/{x.manifest.binding.sha256}.json", asdict(x.consent))
    store("controller_clock.json", dict(utc_s=NOW, boottime_s=NOW,
        boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
    x.install_tokens = lambda grant: store(f"tokens/{grant.sha256}.json", {
        LABEL: r2.R2MeteredTokenMint(CONTROLLER).for_lease(grant, LABEL),
        "GRAM_H13": "GRAM_H13", "GRAM_H2": "GRAM_H2",
    })

    def execute(request):
        out = Path(request.output_dir)
        path = out.parent / "cpu.json"
        command = x.launcher.command(request, path, 3)
        assert command[0] == "/usr/bin/bwrap" and "--unshare-net" in command
        env = x.launcher.environment()
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        path.write_bytes(request.canonical_bytes())
        code = child.run_compute_child(path, out / "results.json", backend=CPU, monotonic=lambda: 0)
        assert code == 0
        return SimpleNamespace(pid=123, poll=lambda: code)

    def advance(seconds):
        x.now += seconds

    def cpu_launcher(*args, **kwargs):
        x.launcher = launcher(*args, **kwargs, test_runner=execute, clock=x.clock, sleep=advance,
                              device_resolver=lambda *_: "/dev/nvidia0")
        return x.launcher

    def write(directory, name, raw):
        if name == "boinc_finish_called":
            assert wire.loads((slot / "result.json").read_bytes()) == {"status": "advisory_completed"}
        original_write(directory, name, raw)

    launcher, policy = sandbox.SandboxLauncher, sandbox.OriginRedirectPolicy
    entry, original_write = daemon.run_boinc_offer, daemon._write_boinc_slot_file
    with monkeypatch.context() as patch:
        patch.setenv("GPU_DEVICE_NUM", "0")
        patch.setenv("HF_HUB_OFFLINE", "1")
        patch.setenv("TRANSFORMERS_OFFLINE", "1")
        patch.setattr(daemon, "NvidiaSmiProbe", lambda _: SimpleNamespace(sample=lambda: daemon.GpuSample(8, 38, 65, ())))
        patch.setattr(sandbox, "SandboxLauncher", cpu_launcher)
        patch.setattr(sandbox, "OriginRedirectPolicy", lambda *a, **kw: policy(
            *a, **kw, transport=lambda *args: serve(x, *args)))
        patch.setattr(daemon, "run_boinc_offer", lambda *args: entry(*args, state=state))
        patch.setattr(daemon, "_write_boinc_slot_file", write)
        patch.setattr(daemon, "signal", SimpleNamespace(SIGINT=2, SIGTERM=15, signal=lambda *_: None))
        patch.setitem(sys.modules, "boinc_api", None)
        patch.setattr(sys, "argv", ["worker", "--boinc-offer", str(x.bundle)])
        patch.setattr(daemon, "sys", SimpleNamespace(argv=sys.argv, flags=SimpleNamespace(isolated=True)))
        assert daemon.main() == 0
    outcome = boinc.record_advisory_boinc_result(x.offer.boinc_wu_name, x.offer.boinc_result_name, 0)
    assert outcome.authority == x.controller.boinc_result(outcome) == "ADVISORY_ONLY"
    assert x.backend.poll([x.sid])[x.sid].state == JobState.RUNNING
    assert cell(x)["failures"] == 0 and cell(x)["attempt"] == x.lease.attempt_id and not cell(x)["winner"]
    assert x.lease.binding_mode == "LATE_ON_SUPERVISOR_START" and x.lease.boinc_offer_id_or_none == x.offer.offer_id
    assert (slot / "result.json").stat().st_size <= 128
    temporary, finish = slot / "boinc_temporary_exit", slot / "boinc_finish_called"
    if offline:
        assert temporary.read_text().splitlines()[0] == "60" and not finish.exists()
        assert poll_relay(x) == [] and not x.meter.r2_put_calls
    else:
        assert not temporary.exists() and finish.read_bytes() == b"0\n"


def encoded_roles(x):
    """Recompute each projection from controller weights, independently of the uploaded object."""
    inputs = {key: weight.float().numpy() for key, weight in zip(prep.WEIGHT_ROLES, x.weights.values(), strict=True)}
    return CPU.prepare(SimpleNamespace(gpu_device_num=0), inputs)(RATE)


def b2_cache(path, planes):
    tensors = {}
    for name, dtype, shape in (("ext.trellis", torch.int16, (1, 1, -1)), ("urtq1", torch.int32, ()),
                               ("su", torch.bfloat16, (16,)), ("sv", torch.bfloat16, (16,))):
        tensors[name] = torch.frombuffer(bytearray(planes[name]), dtype=dtype).reshape(shape)
    path.write_bytes(save(tensors))
    return verify.B2CachePin(path, digest(path.read_bytes()))


def seal(x, candidates, claim, raw):
    candidate_dir, trusted = x.root / "candidate", x.root / "trusted"
    candidate_dir.mkdir()
    trusted.mkdir()
    roles = prep.parse_expert_rate_wire(raw, 16, 16, claim.upload)
    pins = {r.role: b2_cache(candidate_dir / r.role, r.planes) for r in roles}
    candidate_manifest = wire.codec.encoded({role: pin.sha256 for role, pin in pins.items()})
    (candidate_dir / "manifest.json").write_bytes(candidate_manifest)
    assignment = {r.leaf_id: dict(role=r.role, wire_sha256=r.wire_sha256, rate_label=LABEL,
                                  manifest_sha256=x.manifest.sha256, cell_id=x.manifest.cell_id)
                  for r in claim.upload.roles}

    trusted_roles = {r.role: b"".join(r.planes.values()) for r in encoded_roles(x)}

    def reencode(selection):
        return trusted_roles[selection.candidate.role]

    def stage(pool, receipt, data):
        return publish_atomic(Path(pool), data, name=receipt.leaf_id)["sha256"]

    engine = verify.ModeAReencodeOrchestrator(verifier=x.verifier, reencode=reencode, rescore=pytest.fail,
        resolve=pytest.fail, full_encode=pytest.fail, fallback_solve=pytest.fail, max_resolve_rounds=1)
    results = [engine.run(verify.ModeASelection(r, pins[r.role])) for r in candidates]
    assert all(r.receipt.verification_mode == "MODE_A_TRUSTED_REENCODE" for r in results)
    contract = engine.seal_pool(results, assignment=assignment, verifier_public_key=VERIFY_KEY,
        candidate_pool_id=str(candidate_dir), candidate_manifest_sha256=digest(candidate_manifest),
        trusted_pool_id=str(trusted), stage_leaf=stage,
        publish=lambda pool, data: publish_atomic(Path(pool), data, name="manifest.json")["sha256"])
    assert contract.trusted_pool_sealed
    selection = {leaf: dict(info, leaf_id=leaf) for leaf, info in assignment.items()}
    evidence = dict(verifier_public_key=VERIFY_KEY, trusted_leaves=selection,
                    trusted_pool_manifest=(trusted / "manifest.json").read_bytes())
    artifact = x.root / "export"
    artifact.mkdir()
    (artifact / "config.json").write_text('{"model_type":"qwen4_moe"}')
    sealed = b"".join((trusted / role).read_bytes() for role in wire.EXPERT_ROLE_ORDER)
    for role in prep.parse_expert_rate_wire(sealed, 16, 16, claim.upload):
        exported = b2_cache(artifact / f"{role.role}.safetensors", role.planes)
        assert exported.wire_sha256(LABEL, (16, 16)) == selection[role.leaf_id]["wire_sha256"]
    pin = contract.trusted_manifest_sha256
    shipcard.open_shipcard(artifact, build=dict(trusted_pool_manifest_sha256=pin))
    card, archive = artifact / "shipcard.json", x.root / "receipts.jsonl"
    metadata = dict(campaign_id=x.cid, policy_digest_sha256=PIN, publisher_hf_namespace=PUBLISHER.hf_namespace,
        receipt_archive_uri="hf://open-guild/receipts.jsonl", hardware_class_summary={x.cap.gpu_isa: 3},
        unique_pseudonymous_contributors=1, trusted_pool_manifest_sha256=pin)
    before = card.read_bytes()
    with pytest.raises(ValueError, match="ineligible"):
        shipcard.write_federated_receipt_archive(card, archive, candidates, **metadata, **evidence)
    assert card.read_bytes() == before and not archive.exists()
    slot = shipcard.write_federated_receipt_archive(card, archive, [r.receipt for r in results], **metadata, **evidence)
    doc = shipcard.load_shipcard(card)
    assert shipcard_slots.federated_evidence_slot(doc["slots"]["federated_provenance"], card=doc) == slot
    replay = dict(evidence, expected_trusted_pool_manifest_sha256=pin)
    assert shipcard.verify_shipcard_federated_evidence(card, archive, **replay) == slot
    with pytest.raises(ValueError, match="manifest SHA-256"):
        shipcard.verify_shipcard_federated_evidence(
            card, archive, **dict(replay, trusted_pool_manifest=evidence["trusted_pool_manifest"] + b" "))
    assert slot.verified_leaf_count == 3 and slot.receipt_archive_sha256 == digest(archive.read_bytes())
    credit = release.VolunteerPoolAttribution.from_shipcard_slot(slot, total_unit_count=3)
    readme = release.render_model_card_pool_attribution(credit)
    release.validate_model_card_pool_attribution(readme, credit)
    with pytest.raises(ValueError, match="attribution"):
        release.validate_model_card_pool_attribution(readme.replace("open-guild", "other"), credit)
    return {p.name: p.read_bytes() for p in artifact.iterdir() if p.is_file()} | {"README.md": readme.encode()}


def lifecycle(ledger, root, cid):
    return disk.CampaignLifecycleController(ledger, cid, root, expected_source_dataset=DATASET,
        findmnt_probe=lambda _: (str(root), DATASET), clock=lambda: NOW)


def publish(control, files):
    repo = PUBLISHER.public_target_hf_repo
    inventory = tuple(release.PublishedFileEntry(name, len(raw), digest(raw)) for name, raw in files.items())
    revision = release.RevisionPublicationReceipt(repo, "main", "1" * 40, "2" * 40, inventory,
                                                  "PASS", digest(files["shipcard.json"]))
    receipt = release.CampaignPublicationReceipt(control.campaign_id, PUBLISHER.hf_namespace, (revision,))
    control.publish(receipt, [(repo, "main")])
    assert control.state == State.PUBLISHED
    with pytest.raises(ValueError, match="remote verification"):
        control.plan_and_execute_prune(snapshot=pytest.fail)

    def info(*, repo_id, repo_type, revision, files_metadata):
        assert (repo_id, repo_type, revision) == (repo, "model", "2" * 40 if files_metadata else "main")
        return SimpleNamespace(sha="2" * 40, siblings=[SimpleNamespace(rfilename=k, size=len(v))
                                                      for k, v in files.items()])

    def fetch(repo_id, commit, name):
        assert (repo_id, commit) == (repo, "2" * 40)
        return files[name]

    assert control.verify_remote(SimpleNamespace(repo_info=info), stream_fetcher=fetch) == State.REMOTE_VERIFIED


def candidate(control, path, *, archive=False):
    return release.PruneCandidateFile(str(path.relative_to(control.root)), control.campaign_id, True, 0, archive)


def test_public_expert_from_signed_offer_to_verified_release_and_prune(pilot, monkeypatch):
    x = pilot
    with closing(ControllerLedger(x.tmp / "ledger.db")) as ledger:
        control = lifecycle(ledger, x.root, x.cid)
        reservation = control.governor.reserve(x.cid, POOL, **DEMAND)
        assert ledger.reserved("storage_pool") == reservation > 0
        run_slot(x, monkeypatch)
        pending, = poll_relay(x)
        assert pending["kind"] == "claim"
        claim = wire.WorkerClaimEnvelope.parse(pending["record"])
        raw = x.meter.get(x.key)
        records = x.controller.collect(x.lease, claim, [raw])
        assert x.controller.reconcile_outbound(x.send) and not poll_relay(x)
        reaper = r2.R2StagingReaper(x.meter)
        reaper.ack(x.key)
        assert reaper.reap() == [x.key] and not x.meter.list()
        path = Path(records[0].wire_path_or_ref)
        assert path.read_bytes() == raw and len(raw) == 396
        assert x.backend.poll([x.sid])[x.sid].state == JobState.SUCCEEDED
        control.transition(State.INGESTED)
        collection = wire.loads(x.collection.read_bytes())
        verdict = campaign.verify_collected_expert(x.verifier, collection, x.queue)
        assert verdict["state"] == "VERIFIED"
        candidates = list(map(wire.ServerVerifiedReceipt.parse, verdict["receipts"]))
        assert [r.role for r in candidates] == ["w1", "w3", "w2"]
        assert all(r.evidence_layer == "verified_by_server" and r.verification_mode == "CANDIDATE"
                   and r.worker_claim_sha256 == claim.sha256 and r.fp64_row_collapse_guard_passed for r in candidates)
        control.transition(State.VERIFIED)
        campaign._accept_verdict(x.manifest, collection, verdict, VERIFY_KEY, x.controller)
        assert cell(x)["winner"] == x.lease.attempt_id
        control.transition(State.ACCEPTED)
        files = seal(x, candidates, claim, raw)
        control.transition(State.SEALED)
        status = wire.PublicCampaignStatusSnapshot(x.cid, NOW, 60, 1, 1, 1, 1, 0, 0, {}).signed(CONTROLLER)
        x.relay.push("status", asdict(status))
        assert x.relay.read("status", x.cid) == status
        control.transition(State.RELEASE_VERIFIED)
        publish(control, files)
        archive = x.root / "receipts.jsonl"
        saved = archive.read_bytes()
        disposable = [p for p in x.root.rglob("*") if p.is_file() and p != archive]
        plan = [candidate(control, p) for p in disposable] + [candidate(control, archive, archive=True)]
        snapshots = {}
        control.plan_and_execute_prune(plan, grace_snapshot_name=SNAPSHOT, snapshot=snapshots.__setitem__,
                                       snapshot_exists=snapshots.__contains__)
        assert snapshots == {SNAPSHOT: 7} and control.state == State.PRUNED
        assert ledger.reserved("storage_pool") == 0 and archive.read_bytes() == saved
        assert not any(p.exists() for p in disposable)


def test_boinc_network_outage_keeps_active_lease(pilot, monkeypatch):
    run_slot(pilot, monkeypatch, offline=True)
    assert pilot.controller.transition(pilot.lease, "RENEW").prev_lease_sha256_or_none == pilot.lease.sha256


def test_boinc_rejects_hostile_slot_before_probe_or_start(pilot, monkeypatch):
    x = pilot
    path = x.bundle
    files = {path.name: path}
    for name in ("job.xml", "run.sh", "encoder"):
        with pytest.raises(ValueError, match="workunit"):
            boinc.validate_boinc_workunit_is_data_only(files | {name: b"extra"})
    with pytest.raises(ValueError, match="command line"):
        boinc.validate_boinc_workunit_is_data_only(files, command_line="/bin/sh run.sh")
    path.chmod(0o700)
    with pytest.raises(ValueError, match="executable input"):
        daemon.run_boinc_offer(path, None, Event())
    path.chmod(0o600)
    real = path.rename(x.tmp / "original")
    path.symlink_to(real)
    with pytest.raises(OSError) as refused:
        daemon.run_boinc_offer(path, None, Event())
    assert refused.value.errno == errno.ELOOP
    path.unlink()
    doc = wire.loads(real.read_bytes())
    doc["offer_ref"]["signature"] = "0" * 128
    path.write_bytes(wire.codec.encoded(doc))
    monkeypatch.setattr(daemon, "NvidiaSmiProbe", lambda _: pytest.fail("unexpected probe"))
    (x.tmp / "client.json").write_bytes(wire.codec.encoded(dict(controller_public_key=CONTROL_KEY.hex())))
    with pytest.raises(ValueError, match="unsigned BOINC"):
        daemon.run_boinc_offer(path, None, Event(), state=x.tmp)
    with pytest.raises(wire.WorkerRefused, match="signature"):
        x.relay.push("offer", doc["offer_ref"])
    assert not poll_relay(x) and cell(x)["attempt"] is None


def test_corruption_then_false_role_digest_exhausts_failure_budget(pilot):
    x = pilot
    c = x.controller
    first = c.start(start_request(x), x.consent, x.cap)
    raw, upload = prep.serialize_expert_rate_wire(encoded_roles(x), 16, 16, RATE)
    corrupt = bytes([raw[0] ^ 1]) + raw[1:]
    mint = r2.R2MeteredTokenMint(CONTROLLER)
    with pytest.raises(r2.R2MeterError, match="integrity") as refusal:
        x.meter.put(mint.for_lease(first, LABEL), corrupt, content_length=len(raw), wire_sha256=upload.wire_sha256)
    assert refusal.value.status_code == 400 and not x.meter.list()
    claim = wire.WorkerClaimEnvelope(WORKER_ID, first.sha256, x.manifest.software, upload).signed(WORKER)
    with pytest.raises(ValueError, match="SHA-256"):
        c.collect(first, claim, [corrupt])
    assert cell(x)["failures"] == 1 and cell(x)["route"] == "REQUEUE"
    assert not (x.root / x.cid / "objects" / upload.wire_sha256).exists()
    assert c.reconcile_outbound(x.send)
    second = c.start(start_request(x), x.consent, x.cap)
    assert second.attempt_id != first.attempt_id
    fake = replace(upload, roles=(replace(upload.roles[0], wire_sha256=PIN), *upload.roles[1:]))
    claim = wire.WorkerClaimEnvelope(WORKER_ID, second.sha256, x.manifest.software, fake).signed(WORKER)
    receipt = x.meter.put(mint.for_lease(second, LABEL), raw, content_length=len(raw), wire_sha256=digest(raw))
    c.collect(second, claim, [x.meter.get(receipt["object_key"])])
    assert x.backend.poll([x.sid])[x.sid].state == JobState.SUCCEEDED
    collection = wire.loads(x.collection.read_bytes())
    verdict = campaign.verify_collected_expert(x.verifier, collection, x.queue)
    assert verdict == dict(state=VolunteerEventKind.VERIFICATION_REJECTED, attempt=second.attempt_id)
    campaign._accept_verdict(x.manifest, collection, verdict, VERIFY_KEY, c)
    row = cell(x)
    assert row["failures"] == 2 and row["route"] == fed.FALLBACK
    assert row["winner"] is row["attempt"] is row["collected"] is None
    with pytest.raises(ValueError, match="not a trusted fallback"):
        c.commit(x.manifest.sha256, second.attempt_id, trusted_verification_passed=True, fallback=True)
    assert not (x.root / "trusted").exists() and not list(x.root.rglob("shipcard.json"))


def test_leader_revocation_stops_open_and_active_work_without_fallback(pilot):
    x = pilot
    c = x.controller
    lease = c.start(start_request(x), x.consent, x.cap)
    other = replace(x.manifest, cell_id="expert-4").signed(CONTROLLER)
    pending = c.offer(other)
    assert c.reconcile_outbound(x.send) and x.relay.read("offer", pending.offer_id) == pending
    x.registry.revoke_leader(PUBLISHER.campaign_leader_id)
    with pytest.raises(PermissionError, match="leader revoked"):
        c.start(start_request(x, pending), x.consent, x.cap)
    with pytest.raises(PermissionError, match="leader revoked"):
        c.transition(lease, "RENEW")
    c.transition(lease, "REVOKE")
    x.now = pending.offer_expires_utc_s
    c.sweep(other.sha256)
    cancellations = [wire.loads(row[0]) for row in c.sql("SELECT message FROM v2_outbound WHERE kind='offer_cancel'")]
    assert {m["offer_id"] for m in cancellations} == {x.offer.offer_id, pending.offer_id}
    status = x.backend.poll([x.sid])[x.sid]
    assert status.state == JobState.FAILED and status.failure == FailureClass.CONTRACT_FAILURE
    for manifest in (x.manifest, other):
        row = c._cell(manifest.sha256)
        assert row["revoked_reason"] == "campaign leader revoked" and row["route"] != fed.FALLBACK
        assert row["attempt"] is row["winner"] is None
    names = {x.offer.boinc_wu_name, pending.boinc_wu_name}
    assert c.reconcile_outbound(x.send)
    assert set(x.cancelled) == names and len(x.cancelled) == 2


def test_worker_revocation_survives_backend_restart(pilot):
    x = pilot
    lease = x.controller.start(start_request(x), x.consent, x.cap)
    x.controller.release_worker(WORKER_ID)
    x.backend.close()
    x.backend = x.restart()
    x.controller = c = x.backend.v2
    assert c.reconcile_outbound(x.send)
    assert c.one("SELECT worker FROM v2_revoked WHERE worker=?", WORKER_ID)[0] == WORKER_ID
    assert cell(x)["attempt"] is None and c._head(lease.attempt_id).transition == "REVOKE"
    assert x.relay.read("lease", lease.attempt_id).transition == "REVOKE"
    assert x.offer.supersedes_offer_id_or_none == lease.boinc_offer_id_or_none
    with pytest.raises(ValueError, match="revoked worker"):
        c.start(start_request(x), x.consent, x.cap)
    with pytest.raises(ValueError, match="inactive attempt"):
        c.transition(lease, "RENEW")


def test_stalled_body_does_not_take_dispatch_slot_but_verification_blocks_grants(pilot):
    x = pilot
    request = start_request(x)

    async def exercise():
        reading, release_body = asyncio.Event(), asyncio.Event()

        async def stalled():
            reading.set()
            await release_body.wait()
            return dict(type="http.disconnect")

        async def ready():
            return dict(type="http.request", body=request.canonical_bytes())

        async def post(path, size, receive):
            messages = []

            async def send(message):
                messages.append(message)

            headers = [(b"content-length", str(size).encode()), (b"content-type", b"application/json")]
            await x.relay(dict(type="http", scheme="https", method="POST", path=path, headers=headers), receive, send)
            return messages

        slow = asyncio.create_task(post("/v2/proposal", 64, stalled))
        try:
            await reading.wait()
            status, body = await post("/v2/start", len(request.canonical_bytes()), ready)
            assert status["status"] == 200 and wire.loads(body["body"]) == {"id": request.sha256}
            assert not slow.done()
        finally:
            release_body.set()
            await slow

    entered, resume = Event(), Event()

    def hold():
        entered.set()
        assert resume.wait(30)

    async def bounded():
        await asyncio.wait_for(exercise(), timeout=15)

    busy = x.queue.submit(hold)
    try:
        assert entered.wait(30)
        asyncio.run(bounded())
        pending, = poll_relay(x)
        start = wire.SupervisorStartRequest.parse(pending["record"])
        with pytest.raises(BlockingIOError, match="verify_queue"):
            x.controller.start(start, x.consent, x.cap, from_relay=True)
        assert cell(x)["attempt"] is None and poll_relay(x) == [pending]
    finally:
        resume.set()
        busy.result(timeout=30)
    lease = x.controller.start(start, x.consent, x.cap, from_relay=True)
    assert x.controller.reconcile_outbound(x.send)
    assert x.relay.read("lease", lease.attempt_id).sha256 == lease.sha256 and not poll_relay(x)


@pytest.mark.parametrize("limit", [
    dict(max_daily_spend_usd="0.000005"), dict(max_daily_upload_bytes=4),
    dict(max_daily_class_a_ops=1), dict(max_unreaped_staged_bytes=4),
])
def test_meter_limits_are_atomic_and_only_reaping_recovers_staging(limit):
    now = NOW
    mint = r2.R2MeteredTokenMint(CONTROLLER)
    config = r2.R2SpendCeilingConfig(staging_ttl_s=10, **limit)
    bucket = {}
    with closing(r2.DurableObjectMeterSimulator(config, CONTROL_KEY, clock=lambda: now, bucket=bucket)) as meter:
        def put(token):
            cap = mint.mint(upload_token_id=token * 32, rate_label=LABEL, campaign_id="pilot", cell_id="expert",
                            expected_byte_size=4, expires_utc_s=NOW + 172800)
            return meter.put(cap, b"data", content_length=4, wire_sha256=digest(b"data"))["object_key"]

        def counters():
            return meter.db.execute("SELECT uploaded,a,b,staged,peak FROM meter").fetchone()

        first = put("a")
        assert counters() == (4, 1, 0, 4, 4)
        with pytest.raises(r2.R2MeterError) as rejected:
            put("b")
        assert rejected.value.status_code == 429 and counters() == (4, 1, 0, 4, 4)
        assert bucket == {first: b"data"} and meter.r2_put_calls == 1
        now += 10
        assert r2.R2StagingReaper(meter).reap() == [first]
        assert not bucket and counters() == (4, 1, 0, 0, 4)
        if "max_unreaped_staged_bytes" not in limit:
            with pytest.raises(r2.R2MeterError) as daily:
                put("b")
            assert daily.value.status_code == 429
            now += 86400
        second = put("b")
        assert bucket == {second: b"data"} and meter.r2_put_calls == 2


def test_storage_pressure_and_prune_recovery_across_remount(tmp_path, monkeypatch):
    root, db = tmp_path / DATASET, tmp_path / "ledger.db"
    root.mkdir(parents=True)
    first, second, archive = (root / name for name in ("a", "b", "receipts.jsonl"))
    for path in (first, second, archive):
        path.write_text(path.name)
    with closing(ControllerLedger(db)) as ledger:
        control = lifecycle(ledger, root, "pilot")
        for used, pressure in ((75, "PAUSE"), (85, "STOP")):
            with pytest.raises(ValueError, match=pressure):
                control.governor.reserve("pilot", replace(POOL, pool_used_bytes=used << 20), **DEMAND)
            assert ledger.reserved("storage_pool") == 0
        reserved = control.governor.reserve("pilot", POOL, **DEMAND)
        for state in (State.INGESTED, State.VERIFIED, State.ACCEPTED, State.SEALED, State.RELEASE_VERIFIED):
            control.transition(state)
        publish(control, {"shipcard.json": b"card"})
        receipt, = ledger.db.execute("SELECT receipt FROM campaign_disk").fetchone()
        for invalid in (None, receipt.replace("2" * 40, "3" * 40)):
            ledger.db.execute("UPDATE campaign_disk SET receipt=?", (invalid,))
            with pytest.raises(ValueError, match="evidence"):
                control.plan_and_execute_prune(snapshot=pytest.fail)
            assert control.manifest is None and first.exists()
        ledger.db.execute("UPDATE campaign_disk SET receipt=?", (receipt,))
        plan = [candidate(control, path) for path in (first, second)]
        snapshots = {}
        with pytest.raises(ValueError, match="missing"):
            control.plan_and_execute_prune(plan, grace_snapshot_name=SNAPSHOT, snapshot=snapshots.__setitem__,
                                           snapshot_exists=lambda _: False)
        assert first.exists() and second.exists() and snapshots == {SNAPSHOT: 7}
        with pytest.raises(ValueError, match="snapshot changed"):
            control.plan_and_execute_prune(grace_snapshot_name=DATASET + "@replacement", snapshot=pytest.fail)

        def crash(name, *, dir_fd):
            if name == "b":
                raise OSError("interrupted prune")
            os.unlink(name, dir_fd=dir_fd)

        with monkeypatch.context() as patch:
            patch.setattr(disk, "os", SimpleNamespace(**(vars(os) | dict(unlink=crash))))
            with pytest.raises(OSError, match="interrupted prune"):
                control.plan_and_execute_prune(snapshot=snapshots.__setitem__, snapshot_exists=snapshots.__contains__)
        assert not first.exists() and second.exists() and ledger.reserved("storage_pool") == reserved
        device = control.device

    def remount(info):
        return SimpleNamespace(st_dev=info.st_dev + 1, st_ino=info.st_ino, st_mode=info.st_mode,
                               st_size=info.st_size, st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns)

    monkeypatch.setattr(disk, "os", SimpleNamespace(**(vars(os) | dict(
        stat=lambda *a, **kw: remount(os.stat(*a, **kw)), fstat=lambda fd: remount(os.fstat(fd))))))
    with closing(ControllerLedger(db)) as ledger:
        control = lifecycle(ledger, root, "pilot")
        assert control.device != device and control.state == State.PRUNE_PENDING
        with pytest.raises(ValueError, match="missing"):
            control.plan_and_execute_prune(snapshot=pytest.fail, snapshot_exists=lambda _: False)
        assert second.read_bytes() == b"b"
        saved = control.plan_and_execute_prune([candidate(control, archive)], snapshot=pytest.fail,
                                               snapshot_exists=snapshots.__contains__)
        assert saved.paths == ("a", "b") and control.state == State.PRUNED
        assert not second.exists() and archive.read_bytes() == b"receipts.jsonl"
        assert ledger.reserved("storage_pool") == 0


def test_source_policy_applies_before_deduplication_and_before_worker_start(pilot):
    x = pilot
    for change, error in (
        (dict(file_inventory=x.intake["file_inventory"] + [dict(path="custom.py")]), "Python file"),
        (dict(json_contents_by_path={"config.json": dict(model_type="qwen4_moe", auto_map={})}), "auto_map"),
        (dict(target_public=False), "public"),
    ):
        with pytest.raises(ValueError, match=error):
            x.registry.propose(**(x.intake | change))
    with pytest.raises(ValueError, match="routed expert"):
        replace(x.manifest, operation="shell")
    launcher = sandbox.SandboxLauncher(CONTROL_KEY, WORKER_KEY, x.cap, None, client_version="1.0.0",
                                        gpu_device_num=0, test_runner=pytest.fail, clock=x.clock)
    supervisor = daemon.VolunteerSupervisorV2(launcher, None, WORKER, progress_dir=x.tmp / "progress")
    for invalid in (None, replace(x.consent, public_target_hf_repo="other/model").signed(WORKER)):
        with pytest.raises(ValueError, match="consent"):
            supervisor.execute(x.manifest, x.inputs, invalid, controller_utc_s=NOW, numeric_contract=NUMERIC, offer=x.offer)
    with pytest.raises(ValueError, match="supervisor start"):
        x.controller.start(start_request(x), None, x.cap)
    assert not poll_relay(x) and cell(x)["attempt"] is None


def test_pinned_hub_redirect_strips_credentials_and_refuses_origin_escape(pilot):
    x = pilot
    for origin in ("https://10.0.0.1", "https://[64:ff9b::a00:1]"):
        with pytest.raises(ValueError, match="non-public address"):
            sandbox.OriginRedirectPolicy(origin, METER, transport=pytest.fail)
    entry = next(e for e in x.inputs.entries if e.role == wire.InputRole.WEIGHT_W1)
    calls = []

    def transport(method, url, headers, body):
        calls.append(url)
        assert {k.lower() for k in headers} == {"range", "accept-encoding"}
        if url == CDN:
            return response(302, Location="https://outside.example.org/weights")
        return response(302, Location=CDN)

    policy = sandbox.OriginRedirectPolicy(API, METER, transport=transport)
    headers = {"aUthorization": "Bearer token", "X-PQ-Signature": "test", "Cookie": "private"}
    with pytest.raises(ValueError, match="unlisted origin"):
        policy.fetch(entry, x.manifest.binding, headers=headers)
    assert calls == [f"https://huggingface.co/{SOURCE}/resolve/{'1' * 40}/model.safetensors", CDN]


def test_enrolled_relay_account_revocation_rate_limit_and_campaign_quota(pilot):
    x = pilot
    acct = enroll.account_key_digest("BOINC_WEAK_KEY", bytes(range(16)), b"volunteer-weak-key")
    limiter = enroll.EdgeRateLimiter(per_ip=2, window_s=60, clock=lambda: float(x.now))
    with ExitStack() as stack:
        reg = stack.enter_context(closing(enroll.EnrollmentRegistry(
            x.tmp / "enroll.db", bindings=[x.manifest.binding],
            account_links=[("BOINC_WEAK_KEY", acct, WORKER_ID)], clock=x.clock)))
        app = stack.enter_context(closing(relay.KeylessRelayV2(
            CONTROL_KEY, {}, enrollment=reg, rate_limiter=limiter, clock=x.clock)))
        request = enroll.EnrollmentRequest(
            WORKER_KEY.hex(), PUBLIC, "BOINC_WEAK_KEY", x.consent, acct).signed(WORKER)
        assert app.dispatch("POST", "/v2/enroll/register", asdict(request))["worker_key_id"] == WORKER_ID
        app.push("offer", dict(offer=asdict(x.offer), manifest=asdict(x.manifest)))
        lease = x.controller.start(start_request(x), x.consent, x.cap)
        mint = r2.R2MeteredTokenMint(CONTROLLER)
        tokens = {
            LABEL: mint.for_lease(lease, LABEL),
            "GRAM_H13": mint.authorize("GET", lease.expires_utc_s, f"sidecar/{x.cid}/h13"),
            "GRAM_H2": mint.authorize("GET", lease.expires_utc_s, f"sidecar/{x.cid}/h2"),
        }
        app.push("grant", dict(lease=asdict(lease), upload_tokens=tokens))
        start = start_request(x)
        reply = app.dispatch("POST", "/v2/start", asdict(start))
        assert reply["lease"] == asdict(lease) and reply["upload_tokens"] == tokens

        async def post_asgi(path, body):
            events = []
            headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
            scope = dict(type="http", scheme="https", method="POST", path=path,
                         client=("198.51.100.7", 443), headers=headers)

            async def receive():
                return dict(type="http.request", body=body)

            async def send(event):
                events.append(event)

            await app(scope, receive, send)
            return events[0]

        assert asyncio.run(post_asgi("/v2/enroll/challenge", b"{}"))["status"] == 200
        assert asyncio.run(post_asgi("/v2/enroll/challenge", b"{}"))["status"] == 200
        limited = asyncio.run(post_asgi("/v2/enroll/challenge", b"{}"))
        assert limited["status"] == 429 and b"retry-after" in dict(limited["headers"])
        poll_doc = dict(protocol=wire.PROTOCOL_V2, issued_utc_s=int(x.now),
                        nonce=wire.mint_boinc_offer_id(), ack=[])
        poll_doc["signature"] = wire.sign_dsse_ed25519(
            relay.RELAY_POLL_TYPE, wire.codec.encoded(poll_doc), CONTROLLER)
        assert asyncio.run(post_asgi("/v2/controller/poll", wire.codec.encoded(poll_doc)))["status"] == 200

        reg.revoke_account(acct)
        with pytest.raises(wire.WorkerRefused, match="revoked"):
            app.submit("start", asdict(start))

        cfg = r2.R2SpendCeilingConfig(max_campaign_daily_bytes=4, max_campaign_daily_class_a_ops=1)
        meter = stack.enter_context(closing(r2.DurableObjectMeterSimulator(cfg, CONTROL_KEY, clock=x.clock)))

        def put_campaign(cid, token_id):
            cap = mint.mint(upload_token_id=token_id * 32, rate_label=LABEL, campaign_id=cid,
                            cell_id="expert", expected_byte_size=4, expires_utc_s=NOW + 3600)
            return meter.put(cap, b"data", content_length=4, wire_sha256=digest(b"data"))

        assert put_campaign("alpha", "a")["byte_size"] == 4
        with pytest.raises(r2.R2MeterError) as blocked:
            put_campaign("alpha", "b")
        assert blocked.value.status_code == 429
        assert put_campaign("beta", "c")["byte_size"] == 4


def test_forged_expired_replayed_credentials_and_lease_expiry(pilot):
    x = pilot
    mint = r2.R2MeteredTokenMint(CONTROLLER)
    valid_cap = mint.mint(upload_token_id="a" * 32, rate_label=LABEL, campaign_id=x.cid,
                          cell_id=x.manifest.cell_id, expected_byte_size=4, expires_utc_s=NOW + 60)
    forged_cap = valid_cap.split(".")[0] + "." + "0" * 128
    expired_cap = mint.mint(upload_token_id="b" * 32, rate_label=LABEL, campaign_id=x.cid,
                            cell_id=x.manifest.cell_id, expected_byte_size=4, expires_utc_s=NOW)
    with pytest.raises(r2.R2MeterError) as forged:
        x.meter.put(forged_cap, b"data", content_length=4, wire_sha256=digest(b"data"))
    assert forged.value.status_code == 403
    with pytest.raises(r2.R2MeterError) as expired:
        x.meter.put(expired_cap, b"data", content_length=4, wire_sha256=digest(b"data"))
    assert expired.value.status_code == 410
    assert not x.meter.r2_calls
    assert x.meter.put(valid_cap, b"data", content_length=4, wire_sha256=digest(b"data"))["byte_size"] == 4
    with pytest.raises(r2.R2MeterError) as replayed:
        x.meter.put(valid_cap, b"XXXX", content_length=4, wire_sha256=digest(b"XXXX"))
    assert replayed.value.status_code == 409

    start = start_request(x)
    lease = x.controller.start(start, x.consent, x.cap)
    with pytest.raises(ValueError, match="nonce replay"):
        x.controller.start(start, x.consent, x.cap)
    x.now = lease.expires_utc_s
    expired_lease = x.controller.transition(lease, "EXPIRE")
    assert expired_lease.transition == "EXPIRE" and expired_lease.prev_lease_sha256_or_none == lease.sha256
    assert cell(x)["attempt"] is None and cell(x)["failures"] == 1
    raw, upload = prep.serialize_expert_rate_wire(encoded_roles(x), 16, 16, RATE)
    late_claim = wire.WorkerClaimEnvelope(WORKER_ID, lease.sha256, x.manifest.software, upload).signed(WORKER)
    late_parts = [raw]
    with pytest.raises(ValueError, match="stale lease"):
        x.controller.collect(lease, late_claim, late_parts)
