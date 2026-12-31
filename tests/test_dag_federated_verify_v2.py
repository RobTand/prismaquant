"""Offline CPU tests. Budget one core and 1 GiB per worker, up to four xdist workers."""

from dataclasses import replace
from queue import Full
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from prismaquant import dag_federated_protocol as p, dag_federated_verify_v2 as verification, urtq_spec as spec
from prismaquant.dag_federated_contracts import (
    Dsv41CellPlane, ModeACellState as State, compute_dsv41_cell_wire_sha256, fed_urtq_linear_disk_bytes,
)
from prismaquant.dag_federated_verify_v2 import (
    B2CachePin, BlindCanaryEvaluator, BlindCanarySpec, ExpertVerifier, ModeAReencodeOrchestrator, ModeASelection,
    ScheduledVerifyQueue, WireRejected, full_gram_distortion, verify_expert_wire_v2,
)
from prismaquant.digests import bytes_sha256hex as digest

CONTROLLER, WORKER, VERIFIER = (bytes([i]) * 32 for i in (1, 2, 3))
WORKER_KEY, VERIFIER_KEY = map(p.ed25519_public_key, (WORKER, VERIFIER))
WORKER_ID = p.worker_key_id_from_public_key(WORKER_KEY)
PIN, OTHER = "b" * 64, "e" * 64
LABEL, NEXT = "URTQ1_KA2_MAAAA", "URTQ1_KA3_M0000"
LEAVES = {role: f"layers.1.ffn.experts.3.{role}" for role in p.EXPERT_ROLE_ORDER}


@pytest.fixture(scope="module", autouse=True)
def _cpu_budget():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _wire(k, n, rate, index, *, patterned=False):
    """Make an independent little-endian I16, I32, BF16, BF16 fixture."""
    shape = k // 16, n // 16, int(16 * rate)
    words = np.zeros(shape, "<i2")
    if patterned:
        words.flat[:] = (np.arange(words.size) * 7451 + index).astype("<i2")
    # Powers of two keep the source residuals exact in both precisions.
    su = (0x3f80 + 128 * (np.arange(k) % 2)).astype("<u2")
    sv = (0x3f80 + 128 * (index + (np.arange(n) % 3))).astype("<u2")
    arrays = words, np.array(0x31515455, "<i4"), su, sv
    raw = b"".join(a.tobytes() for a in arrays)
    scales = [torch.from_numpy(a.view("<i2")).view(torch.bfloat16) for a in (su, sv)]
    return raw, spec.render_urtq1(torch.from_numpy(words), *scales, rate), arrays


def _expert(k=32, n=16, *, rates=(2.5, 3), patterned=False, gram_batch=None, dsv41=False):
    binding = p.PublicCampaignBinding("pilot", PIN, "lab/Model", "1" * 40, "lab/Model-PQX", "MIT", "owner", "lab")
    computation = p.ComputationIdentity(PIN, "pqx", PIN, "urtq-1", PIN, rates, PIN, PIN)
    software = p.SoftwareProvenanceRef(PIN, "https://issuer.example.org", "worker", PIN, 3, "1.0.0")
    manifest = p.WorkManifestV2(binding, computation, software, "layer-1-expert-3", "routed_moe_encode",
                                k, n, PIN).signed(CONTROLLER)
    lease = p.ControllerSignedLeaseGrant("pilot", manifest.cell_id, "try-1", WORKER_ID, "PUBLIC_VOLUNTEER",
                                         manifest.sha256, None, 1, 20, "c" * 32,
                                         manifest.expected_rate_bytes_map).signed(CONTROLLER)
    wires, weights, renders, arrays = {}, {}, {}, {}
    for i, role in enumerate(p.EXPERT_ROLE_ORDER):
        dims = (n, k) if role == "w2" else (k, n)
        wires[role], renders[role], arrays[role] = _wire(*dims, rates[0], i, patterned=patterned)
        weights[role] = renders[role] + (i + 1) / 32
    h13 = np.eye(k, dtype="<f4") * 2 + 0.125
    h2 = np.eye(n, dtype="<f4") + 0.25
    v = ExpertVerifier(manifest=manifest, controller_public_key=p.ed25519_public_key(CONTROLLER),
                       leaf_ids=LEAVES, weights=weights, h13=h13[np.triu_indices(k)].tobytes(), h2=h2.tobytes(),
                       verifier_seed=VERIFIER, trusted_producer_runtime=replace(software, image_or_wheel_sha256=OTHER),
                       gram_batch=gram_batch, dsv41=dsv41, max_row_rel_frob=2.0 if dsv41 else None, clock=lambda: 42)
    return SimpleNamespace(verifier=v, wires=wires, weights=weights, renders=renders, arrays=arrays, lease=lease,
                           h13=h13, h2=h2, manifest=manifest)


def _upload(x, *, rejected=(), wires=None, label=LABEL):
    wires = x.wires if wires is None else wires
    parts = tuple(p.RoleUploadEntry(role, LEAVES[role], len(wires[role]), digest(wires[role]), role in rejected)
                  for role in p.EXPERT_ROLE_ORDER)
    raw = b"".join(wires[role] for role in p.EXPERT_ROLE_ORDER)
    upload = p.UploadReceiptMeta(label, len(raw), digest(raw), parts)
    return p.WorkerClaimEnvelope(WORKER_ID, x.lease.sha256, x.manifest.software, upload).signed(WORKER), raw


def _verify(x, claim, raw):
    return verify_expert_wire_v2(x.verifier, claim, raw, lease=x.lease, worker_public_key=WORKER_KEY)


def _eligible(x, receipt, pin, label=LABEL):
    return p.shipcard_eligible(receipt, VERIFIER_KEY, manifest_sha256=x.manifest.sha256, cell_id=x.manifest.cell_id,
                               leaf_id=LEAVES["w1"], role="w1", rate_label=label, wire_sha256=pin)


@pytest.mark.parametrize("rate", [1, 2.5, 6.5, 8])
def test_real_wire_full_gram_guard_and_signed_per_leaf_receipts(rate):
    x = _expert(rates=(rate,), patterned=True)
    label = spec.format_urtq_name(rate)
    claim, raw = _upload(x, label=label)
    receipts = _verify(x, claim, raw)
    assert [r.role for r in receipts] == ["w1", "w3", "w2"]
    for r in receipts:
        h = x.h2 if r.role == "w2" else x.h13
        e = (x.weights[r.role].double() - x.renders[r.role].double()).numpy()
        expected = np.trace(e @ h.astype(np.float64) @ e.T)
        assert r.full_gram_distortion == expected > np.sum(e ** 2 * h.diagonal())
        assert r.verified_utc_s == 42 and r.fp64_row_collapse_guard_passed
        assert r.evidence_layer == "verified_by_server" and r.verification_mode == "CANDIDATE"
        assert r.leaf_id == LEAVES[r.role] and r.wire_sha256 == digest(x.wires[r.role])
        assert r.worker_claim_sha256 == claim.sha256 and r.rate_label == label
        assert r.trusted_producer_runtime.image_or_wheel_sha256 == OTHER
        assert r.authentic(VERIFIER_KEY) and not r.authentic(WORKER_KEY)
        assert not p.shipcard_eligible(r, VERIFIER_KEY, manifest_sha256=x.manifest.sha256,
                                       cell_id=x.manifest.cell_id, leaf_id=r.leaf_id, role=r.role,
                                       rate_label=label, wire_sha256=r.wire_sha256)


def test_fp64_reduction_preserves_small_terms_and_cross_terms():
    error = np.ones((1, 32), np.float32)
    error[0, 0] = 8192
    h = np.eye(32, dtype=np.float32)
    h[1, 2] = h[2, 1] = -0.25
    assert full_gram_distortion(error, h) == 2 ** 26 + 30.5
    vector = np.array([2 ** 24, 1, -(2 ** 24)], np.float32)
    assert full_gram_distortion(error[:, 1:4], np.outer(vector, vector)) == 1.0
    tiny = np.array([[2.0 ** -80]], np.float32)
    assert full_gram_distortion(tiny, np.ones_like(tiny)) == 2.0 ** -160
    with pytest.raises(ValueError, match="measurement"):
        full_gram_distortion(np.array([[1, -1]], np.float32), np.array([[1, 2], [2, 1]], np.float64))


def test_batch_hook_gets_all_roles_and_cannot_override_the_guard():
    batches = []

    def blas(pairs):
        batches.append(tuple(e.shape for e, _ in pairs))
        return [np.sum(e * (e @ h), dtype=np.float64) for e, h in pairs]

    x = _expert(gram_batch=blas)
    x.weights["w2"][0] = 0  # Any leak into this dead row rejects the leaf.
    claim, raw = _upload(x, rejected={"w2"})
    accepted = _verify(x, claim, raw)
    assert batches == [((16, 32), (16, 32), (32, 16))]
    assert [r.fp64_row_collapse_guard_passed for r in accepted] == [True, True, False]
    assert accepted[-1].full_gram_distortion > 0 and accepted[-1].authentic(VERIFIER_KEY)
    with pytest.raises(WireRejected, match="guard differs"):
        _verify(x, *_upload(x))


def test_confirm_real_collapse_refuse_false_rejection_and_missing_wire():
    x = _expert()
    with pytest.raises(ValueError, match="guard differs"):
        _verify(x, *_upload(x, rejected={"w1"}))
    collapsed = x.wires["w1"][:-32] + bytes(32)
    wires = x.wires | {"w1": collapsed}
    claim, raw = _upload(x, rejected={"w1"}, wires=wires)
    first, *rest = _verify(x, claim, raw)
    assert first.wire_sha256 == digest(collapsed) and first.full_gram_distortion > 0
    assert first.authentic(VERIFIER_KEY) and not first.fp64_row_collapse_guard_passed
    assert all(r.fp64_row_collapse_guard_passed for r in rest)
    with pytest.raises(ValueError, match="guard differs"):
        _verify(x, *_upload(x, wires=wires))
    with pytest.raises(ValueError, match="length"):
        _verify(x, claim, raw[len(collapsed):])
    with pytest.raises(ValueError, match="wire bytes"):
        replace(claim.upload.roles[0], byte_size=0)


def test_fp64_guard_detects_collapse_below_fp32_square_range():
    x = _expert()
    x.weights["w1"].fill_(2.0 ** -100)
    wires = x.wires | {"w1": x.wires["w1"][:-32] + bytes(32)}
    assert x.weights["w1"].square().sum() == 0
    first = _verify(x, *_upload(x, wires=wires, rejected={"w1"}))[0]
    assert not first.fp64_row_collapse_guard_passed and first.authentic(VERIFIER_KEY)
    assert first.full_gram_distortion == 16 * 32 * 6 * 2.0 ** -200


def test_campaign_limit_cannot_turn_a_false_worker_rejection_into_a_valid_claim():
    x = _expert()
    with pytest.raises(ValueError, match="max_row_rel_frob"):
        replace(x.verifier, dsv41=True)
    x.verifier = replace(x.verifier, max_row_rel_frob=0.0001)
    assert not _verify(x, *_upload(x))[0].fp64_row_collapse_guard_passed
    with pytest.raises(ValueError, match="guard differs"):
        _verify(x, *_upload(x, rejected={"w1"}))


def test_reject_wrong_pins_marker_scales_size_leaf_and_authority():
    x = _expert()
    claim, raw = _upload(x)
    a, b, c = claim.upload.roles
    for changes, message in (
        (dict(wire_sha256=OTHER), "expert payload"),
        (dict(roles=(a, replace(b, wire_sha256=OTHER), c)), "role wire"),
        (dict(roles=(a, replace(b, leaf_id="other"), c)), "role leaf"),
        (dict(roles=(replace(a, byte_size=a.byte_size - 1), replace(b, byte_size=b.byte_size + 1), c)), "byte size"),
    ):
        changed = replace(claim, upload=replace(claim.upload, **changes)).signed(WORKER)
        with pytest.raises(WireRejected, match=message):
            _verify(x, changed, raw)
    with pytest.raises(WireRejected, match="worker claim"):
        _verify(x, claim.signed(CONTROLLER), raw)
    with pytest.raises(ValueError, match="collection lease"):
        verify_expert_wire_v2(x.verifier, claim, raw, lease=x.lease.signed(WORKER), worker_public_key=WORKER_KEY)
    with pytest.raises(ValueError, match="controller manifest"):
        replace(x.verifier, manifest=x.manifest.signed(WORKER))
    data = x.wires["w3"]
    for bad, message in ((data[:160] + bytes(4) + data[164:], "marker"), (data[:-2] + b"\x80\x7f", "scale")):
        with pytest.raises(WireRejected, match=message):
            _verify(x, *_upload(x, wires=x.wires | {"w3": bad}))


def test_reject_malformed_grams_and_unusable_acceleration():
    x = _expert()
    x.h2[0, 1] = 12
    for bad in (x.h2, x.h2.astype(np.float64), np.full_like(x.h2, np.nan), bytes(4)):
        with pytest.raises(ValueError, match="Gram"):
            replace(x.verifier, h2=bad)
    for scores in ((1.0,), (1.0, -1.0, 0.0), (1.0, np.inf, 0.0), (True, 1.0, 1.0), (np.bool_(False), 1.0, 1.0)):
        with pytest.raises(ValueError):
            verify_expert_wire_v2(replace(x.verifier, gram_batch=lambda pairs: scores), *_upload(x),
                                  lease=x.lease, worker_public_key=WORKER_KEY)


def test_queue_runs_off_thread_bounds_depth_age_and_drains_on_shutdown():
    entered, release = Event(), Event()
    now = [20.0]

    def hold():
        entered.set()
        assert release.wait(30)
        return get_ident()

    q = ScheduledVerifyQueue(max_queue_depth=2, max_queue_age_s=5, max_cpu_threads=1, clock=lambda: now[0])
    with q:
        try:
            first = q.submit(hold)
            assert entered.wait(30)
            assert not q.should_apply_lease_backpressure(24.99)
            assert q.should_apply_lease_backpressure(25)
            now[0] = 22.0
            second = q.submit(pow, 3, 2)
            assert not second.running()
            assert q.should_apply_lease_backpressure(22)
            assert q.queue_metrics() == dict(depth=2, running=1, oldest_age_s=2, max_cpu_threads=1, closed=False)
            with pytest.raises(Full):
                q.submit(get_ident)
            q.shutdown(wait=False)
            with pytest.raises(RuntimeError, match="closed"):
                q.submit(get_ident)
        finally:
            release.set()
    assert first.result() != get_ident() and second.result() == 9
    assert q.queue_metrics()["depth"] == 0 and q.should_apply_lease_backpressure(100)


def test_queue_respects_numa_mask_and_physical_cores(monkeypatch):
    def topology(path):
        cpu = int(path.split("/cpu")[-1].split("/")[0])
        return SimpleNamespace(read_text=lambda: ("0,4", "1,5", "2,6", "3,7")[cpu % 4])

    monkeypatch.setattr(verification, "Path", topology)
    monkeypatch.setattr(verification, "os", SimpleNamespace(sched_getaffinity=lambda _: {0, 1, 2, 4, 5}))
    limits = dict(max_queue_depth=10, max_queue_age_s=60, max_cpu_threads=8)
    with ScheduledVerifyQueue(**limits, cpu_ids={1, 2, 5, 7}) as queue:
        assert queue.max_cpu_threads == 2
    with pytest.raises(ValueError, match="empty"):
        ScheduledVerifyQueue(**limits, cpu_ids={3, 7})


def test_sandbox_denies_affinity_without_repeating_the_job(monkeypatch):
    def denied(*_):
        raise PermissionError("seccomp")

    monkeypatch.setattr(verification, "os", SimpleNamespace(sched_getaffinity=lambda _: {1}, sched_setaffinity=denied))
    jobs = iter([3, 5])
    assert verification._verify_on_core(1, lambda: next(jobs)) == 3
    assert next(jobs) == 5


def test_failed_job_releases_capacity_for_next_verification():
    x = _expert()
    claim, raw = _upload(x)
    with ScheduledVerifyQueue(max_queue_depth=1, max_queue_age_s=10, max_cpu_threads=1) as q:
        with pytest.raises(ValueError, match="length"):
            q.submit(_verify, x, claim, raw[:-1]).result(timeout=30)
        assert not q.should_apply_lease_backpressure()
        receipts = q.submit(_verify, x, claim, raw).result(timeout=30)
        assert all(r.authentic(VERIFIER_KEY) for r in receipts)
        assert q.queue_metrics()["depth"] == 0


def test_production_canary_is_blind_and_can_only_change_qualification():
    # The test Gram is a scaled identity plus a rank-one term. Contract both terms exactly.
    def batch(pairs):
        for e, h in pairs:
            diagonal, outer = h[0, 0] - h[0, 1], h[0, 1]
            yield diagonal * np.sum(e * e, dtype=np.float64) + outer * np.sum(e.sum(1, dtype=np.float64) ** 2)

    x = _expert(2048, 512, rates=(2.5,), gram_batch=batch)
    limits = {(LABEL, role): 4_000_000 for role in p.EXPERT_ROLE_ORDER}
    private = BlindCanarySpec(x.manifest, limits)
    evaluator = BlindCanaryEvaluator(private, x.verifier)
    work = evaluator.issue().canonical_bytes()
    assert p.WorkManifestV2.parse(p.loads(work)) == x.manifest
    assert work == x.manifest.canonical_bytes() and b"golden" not in work and b"canary" not in work
    assert x.manifest.output_bytes == 998412
    worker = p.WorkerIdentity(WORKER_ID, "PUBLIC_VOLUNTEER", ("routed_expert_quantize",))
    args = dict(lease=x.lease, worker_public_key=WORKER_KEY)
    upload = _upload(x)
    verdict, graded = evaluator.grade(worker, [upload], **args)
    assert verdict.accepted and not verdict.quarantine_worker and 0 < verdict.distortion <= 4_000_000
    assert graded == replace(worker, qualified_ops=(*worker.qualified_ops, "routed_moe_encode"))
    assert graded.trust_class is p.TrustClass.PUBLIC_VOLUNTEER
    with pytest.raises(ValueError, match="cannot change trust"):
        graded.after_canary(graded.qualified_ops, trust_class="TRUSTED_FLEET")
    verdict, disqualified = evaluator.grade(graded, [], **args)
    assert not verdict.accepted and "incomplete" in verdict.reason and disqualified == worker
    strict = BlindCanaryEvaluator(replace(private, limits=limits | {(LABEL, "w3"): 0}), x.verifier)
    verdict, disqualified = strict.grade(graded, [upload], **args)
    assert disqualified == worker and not verdict.accepted and verdict.quarantine_worker
    assert "w3" in verdict.reason and verdict.distortion > 0
    with pytest.raises(ValueError, match="visible canary"):
        replace(private, manifest=replace(x.manifest, cell_id="golden-3").signed(CONTROLLER))


def test_canary_rejects_poisoned_wire_and_propagates_controller_faults():
    x = _expert(rates=(2.5,))
    spec = BlindCanarySpec(x.manifest, {(LABEL, role): 1000 for role in p.EXPERT_ROLE_ORDER})
    evaluator = BlindCanaryEvaluator(spec, x.verifier)
    worker = p.WorkerIdentity(WORKER_ID, "PUBLIC_VOLUNTEER", (x.manifest.operation,))
    args = dict(lease=x.lease, worker_public_key=WORKER_KEY)
    bad = _upload(x, wires=x.wires | {"w1": bytes(len(x.wires["w1"]))})
    with pytest.raises(WireRejected, match="marker"):
        _verify(x, *bad)
    verdict, disqualified = evaluator.grade(worker, [bad], **args)
    assert verdict == verification.VerificationVerdict(False, True, "wrong URTQ1 marker")
    assert disqualified == replace(worker, qualified_ops=())
    verdict, disqualified = evaluator.grade(worker, [_upload(x, rejected={"w1"})], **args)
    assert "guard differs" in verdict.reason and verdict.distortion == 3.0
    assert not verdict.accepted and disqualified.qualified_ops == ()
    with pytest.raises(ValueError, match="collection lease"):
        evaluator.grade(worker, [bad], lease=x.lease.signed(WORKER), worker_public_key=WORKER_KEY)

    def broken(_):
        raise ArithmeticError("controller hook")

    faulty = BlindCanaryEvaluator(spec, replace(x.verifier, gram_batch=broken))
    with pytest.raises(ArithmeticError, match="controller hook"):
        faulty.grade(worker, [_upload(x)], **args)
    assert worker.qualified_ops == (x.manifest.operation,)


def _unexpected(*_):
    pytest.fail("unexpected trusted callback")


def _orchestrator(x, **changes):
    defaults = dict(verifier=x.verifier, reencode=lambda s: x.wires[s.candidate.role], rescore=_unexpected,
                    resolve=_unexpected, full_encode=_unexpected, fallback_solve=_unexpected, max_resolve_rounds=1)
    return ModeAReencodeOrchestrator(**(defaults | changes))


def _cache(tmp_path, wire):
    """Store one 32 by 16 projection. Safetensors puts the I32 marker before the I16 trellis."""
    from safetensors.torch import save

    raw = torch.frombuffer(bytearray(wire), dtype=torch.uint8)
    data = save({"ext.trellis": raw[:-100].view(torch.int16).reshape(2, 1, -1).clone(),
                 "urtq1": raw[-100:-96].view(torch.int32).reshape(()).clone(),
                 "su": raw[-96:-32].view(torch.bfloat16).clone(), "sv": raw[-32:].view(torch.bfloat16).clone()})
    path = tmp_path / f"{digest(data)}.safetensors"
    path.write_bytes(data)
    return B2CachePin(path, digest(data))


@pytest.mark.parametrize("rate, label, words", [
    (0.5, "URTQ1_KA0_M5555", 8), (0.75, "URTQ1_KA0_M7777", 12),
    (1.25, "URTQ1_KA1_M1111", 20), (1.75, "URTQ1_KA1_M7777", 28),
])
def test_quarter_rate_layout_and_b2_pin(tmp_path, rate, label, words):
    for k, n in ((32, 16), (8192, 4096)):
        layout = spec.urtq_linear_bytes(k, n, rate, allow_v11=True)
        assert layout.trellis_shape[-1] == words
        assert fed_urtq_linear_disk_bytes(k, n, rate) == layout.disk_bytes == p.output_bytes(k, n, label)
    for k, n in ((2**31, 16), (16, 2**31), (2**19, 2**19)):
        with pytest.raises(ValueError, match="int32"):
            spec.urtq_linear_bytes(k, n, rate, allow_v11=True)
        with pytest.raises(ValueError, match="int32"):
            fed_urtq_linear_disk_bytes(k, n, rate)
    x = _expert(rates=(rate,), patterned=True)
    assert _cache(tmp_path, x.wires["w1"]).wire_sha256(label, [16, 32]) == digest(x.wires["w1"])
    with pytest.raises(ValueError, match="outside signed menu"):
        _expert().verifier._measure(label, ())


def _selection(x, tmp_path=None):
    first = _verify(x, *_upload(x))[0]
    return ModeASelection(first, None if x.verifier.dsv41 else _cache(tmp_path, x.wires["w1"]))


def _divergent(wire):
    return wire[:-2] + b"\x81\x3f"


def test_mode_a_refuses_invalid_candidate_before_reencode(tmp_path):
    x = _expert()
    selection = _selection(x, tmp_path)
    first = selection.candidate
    other = replace(x.manifest, input_manifest_sha256=OTHER).signed(CONTROLLER)
    engine = _orchestrator(x, reencode=_unexpected)
    for invalid, reason in (
        (replace(first, signature=""), "signature"),
        (first.signed(WORKER), "signature"),
        (replace(first, worker_claim_sha256=OTHER), "signature"),
        (replace(first, fp64_row_collapse_guard_passed=False).signed(VERIFIER), "guard"),
        (replace(first, verification_mode="MODE_A_TRUSTED_REENCODE").signed(VERIFIER), "CANDIDATE"),
        (replace(first, manifest_sha256=other.sha256).signed(VERIFIER), "manifest"),
    ):
        with pytest.raises(ValueError, match=reason):
            engine.run(replace(selection, candidate=invalid))


def test_exact_mode_a_binds_scored_wire_and_seals_new_trusted_pool(tmp_path):
    x = _expert()
    selection = _selection(x, tmp_path)
    first, cache = selection.candidate, selection.b2_cache
    assert digest(cache.path.read_bytes()) == cache.sha256 != first.wire_sha256
    engine = _orchestrator(x)
    with pytest.raises(ValueError, match="missing Qwen"):
        engine.run(ModeASelection(first))
    with pytest.raises(ValueError, match="cache file"):
        engine.run(ModeASelection(first, replace(cache, sha256=first.wire_sha256)))
    with pytest.raises(ValueError, match="B2 wire_sha256"):
        engine.run(ModeASelection(first, _cache(tmp_path, _divergent(x.wires["w1"]))))
    result = engine.run(selection)
    assert result.b2_cache == cache and result.receipt.wire_sha256 == first.wire_sha256
    assert result.states == (State.BIND_EXISTING_B2,)
    assert result.wire == x.wires["w1"] and result.receipt.worker_claim_sha256 == first.worker_claim_sha256
    assert result.receipt.verification_mode == "MODE_A_TRUSTED_REENCODE"
    assert _eligible(x, result.receipt, digest(result.wire))
    assert not _eligible(x, replace(result.receipt, full_gram_distortion=0), digest(result.wire))

    def publish(pool, raw):
        assert pool == "trusted"
        assert p.loads(raw)["leaves"][first.leaf_id] == dict(
            rate_label=LABEL, receipt_sha256=result.receipt.sha256, wire_sha256=digest(result.wire))
        return digest(raw)

    pins = dict(manifest_sha256=x.manifest.sha256, cell_id=first.cell_id, role="w1",
                rate_label=LABEL, wire_sha256=first.wire_sha256)
    options = dict(assignment={first.leaf_id: pins}, verifier_public_key=VERIFIER_KEY,
                   candidate_pool_id="candidate", candidate_manifest_sha256=PIN,
                   trusted_pool_id="trusted", stage_leaf=lambda pool, receipt, wire: digest(wire), publish=publish)
    seal = engine.seal_pool([result], **options)
    assert seal.trusted_manifest_sha256 != PIN
    seal.verify_release_input("trusted", seal.trusted_manifest_sha256)
    for invalid in (dict(trusted_pool_id="candidate"), dict(candidate_manifest_sha256=seal.trusted_manifest_sha256),
                    dict(assignment={first.leaf_id: pins | {"manifest_sha256": OTHER}}),
                    dict(assignment={first.leaf_id: pins, "missing": pins}),
                    dict(publish=lambda pool, raw: OTHER), dict(verifier_public_key=WORKER_KEY)):
        with pytest.raises(ValueError):
            engine.seal_pool([result], **(options | invalid))
    with pytest.raises(ValueError, match="duplicate"):
        engine.seal_pool([result, result], **options)
    with pytest.raises(ValueError, match="wire_sha256"):
        engine.seal_pool([replace(result, wire=result.wire[:-1])], **options)


def test_divergent_trusted_render_must_rescore_and_pin_new_wire(tmp_path):
    x = _expert()
    selection = _selection(x, tmp_path)
    wire = _divergent(x.wires["w1"])
    rescored = _cache(tmp_path, wire)

    def rescore(winner, raw, pin):
        assert winner == selection and raw == wire and pin == digest(wire)
        return rescored, True

    engine = _orchestrator(x, reencode=lambda s: wire, rescore=rescore)
    result = engine.run(selection)
    assert result.states == (State.REQUIRE_TRUSTED_B2_RESCORE, State.BIND_RESCORED_TRUSTED_B2)
    assert result.receipt.verification_mode == "MODE_A_TRUSTED_REENCODE"
    assert _eligible(x, result.receipt, digest(wire))
    assert result.b2_cache == rescored and rescored.sha256 != result.receipt.wire_sha256
    assert not _eligible(x, result.receipt, selection.candidate.wire_sha256)
    with pytest.raises(ValueError, match="B2 wire_sha256"):
        replace(engine, rescore=lambda *_: (selection.b2_cache, True)).run(selection)
    with pytest.raises(ValueError, match="wire size"):
        replace(engine, reencode=lambda s: wire[:-1]).run(selection)


@pytest.mark.parametrize("collapse", [False, True])
def test_failed_tolerance_or_guard_triggers_resolve_for_same_leaf(collapse, tmp_path):
    x = _expert()
    original = _selection(x, tmp_path)
    first = x.wires["w1"]
    bad = first[:-32] + bytes(32) if collapse else _divergent(first)
    wires = _expert(rates=(3,)).wires
    second = wires["w1"]
    next_claim, raw = _upload(x, wires=wires, label=NEXT)
    candidate = _verify(x, next_claim, raw)[0]
    next_winner = ModeASelection(candidate, _cache(tmp_path, second))

    def solve(winner, decision, measured):
        assert winner == original and decision.resolve_round == 1
        assert measured.passed is not collapse and measured.wire_sha256 == digest(bad)
        return next_winner

    engine = _orchestrator(x, reencode=lambda s: bad if s == original else second, resolve=solve,
                           rescore=_unexpected if collapse else lambda s, raw, pin: (_cache(tmp_path, raw), False))
    result = engine.run(original)
    before = () if collapse else (State.REQUIRE_TRUSTED_B2_RESCORE,)
    assert result.states == (*before, State.TRIGGER_BOUNDED_RESOLVE, State.BIND_EXISTING_B2)
    assert result.receipt.worker_claim_sha256 == next_claim.sha256 and _eligible(x, result.receipt, digest(second), NEXT)
    wrong = replace(candidate, leaf_id="other").signed(VERIFIER)
    with pytest.raises(ValueError, match="winning leaf"):
        replace(engine, resolve=lambda *_: replace(next_winner, candidate=wrong)).run(original)
    with pytest.raises(ValueError, match="signature"):
        replace(engine, resolve=lambda *_: replace(next_winner, candidate=candidate.signed(WORKER))).run(original)


def test_exhaustion_and_direct_trusted_fallback_validate_every_rate_and_drop_worker_claim(tmp_path):
    x = _expert()
    original = _selection(x, tmp_path)
    wire = x.wires["w1"]
    good, _, _ = _wire(32, 16, 3, 0)
    collapsed = wire[:-32] + bytes(32)
    cache = _cache(tmp_path, good)

    def full(role, labels):
        assert role == "w1" and labels == (LABEL, NEXT)
        return {LABEL: collapsed, NEXT: good}

    def solve(role, admitted):
        assert role == "w1" and admitted == {NEXT: good}
        return NEXT, cache

    engine = _orchestrator(x, reencode=lambda s: _divergent(wire),
                           rescore=lambda s, raw, pin: (_cache(tmp_path, raw), False),
                           resolve=lambda s, decision, measurement: s, full_encode=full, fallback_solve=solve)
    result = engine.run(original)
    assert result.states == (State.REQUIRE_TRUSTED_B2_RESCORE, State.TRIGGER_BOUNDED_RESOLVE,
                             State.REQUIRE_TRUSTED_B2_RESCORE, State.ESCALATE_FULL_TRUSTED_ENCODE)
    assert result.receipt == engine.fallback("w1").receipt
    assert result.b2_cache == cache
    assert result.receipt.worker_claim_sha256 is None and result.receipt.verification_mode == "TRUSTED_FALLBACK_ENCODE"
    assert result.wire == good and _eligible(x, result.receipt, digest(good), NEXT)
    for invalid in (dict(full_encode=lambda *_: {LABEL: wire}), dict(fallback_solve=lambda *_: (NEXT, OTHER)),
                    dict(fallback_solve=lambda *_: (NEXT, replace(cache, sha256=OTHER))),
                    dict(fallback_solve=lambda *_: (NEXT, _cache(tmp_path, _divergent(good)))),
                    dict(fallback_solve=lambda *_: (LABEL, _cache(tmp_path, collapsed)))):
        with pytest.raises(ValueError):
            replace(engine, **invalid).fallback("w1")


def test_dsv41_rebind_uses_named_planes_and_refuses_wrong_cell_pin():
    x = _expert(dsv41=True)
    selection = _selection(x)
    planes = [Dsv41CellPlane(f"{LEAVES['w1']}|{LABEL}.{name}", dtype, data.shape, data.tobytes())
              for name, dtype, data in zip(("ext.trellis", "urtq1", "su", "sv"), ("I16", "I32", "BF16", "BF16"),
                                           x.arrays["w1"], strict=True)]
    expected = compute_dsv41_cell_wire_sha256(planes)
    assert selection.candidate.wire_sha256 == expected != digest(x.wires["w1"])
    engine = _orchestrator(x)
    result = engine.run(selection)
    assert result.b2_cache is None and _eligible(x, result.receipt, expected)
    args = dict(new_render_file="trusted.safetensors", new_tensors_sha256=OTHER)
    cell = selection.candidate.leaf_id
    assert engine.rebind_dsv41({cell: expected}, {cell: result}, **args) == dict(file="trusted.safetensors",
                                                                               tensors_sha256=OTHER)
    with pytest.raises(ValueError, match="wire_sha256"):
        engine.rebind_dsv41({cell: PIN}, {cell: result}, **args)
