"""Controller-side checks for v2 routed URTQ1 experts, blind canaries and Mode-A sealing."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
import os
from pathlib import Path
from queue import Full
from threading import Condition
import time
from typing import TYPE_CHECKING

from . import dag_federated_protocol as protocol
from .dag_federated_protocol import check, codec, federated_number
from .dag_federated_verify import VerificationVerdict
from .digests import bytes_sha256hex
from .federated_b2_pin import B2CachePin

if TYPE_CHECKING:
    from .dag_federated_contracts import ModeACellDecision, ModeACellState


# The v1 image omits PQX, NumPy and Torch. Load them only for scheduled v2 work.
class WireRejected(ValueError):
    """The worker supplied an invalid claim or wire."""

    def __init__(self, reason, distortion=None):
        super().__init__(reason)
        self.distortion = distortion


_worker = protocol.Contract(WireRejected)


def _unpack_gram(data, width):
    """Read little-endian FP32 rows. Packed rows start at the diagonal."""
    import numpy as np

    h = np.frombuffer(data, "<f4") if isinstance(data, bytes) else np.asarray(data)
    check.require(h.dtype == np.dtype("<f4"), "expected FP32 Gram")
    if h.shape == (width * (width + 1) // 2,):
        full = np.empty((width, width), dtype=np.float32)
        offset = 0
        for i in range(width):
            full[i, i:] = full[i:, i] = h[offset:offset + width - i]
            offset += width - i
        h = full
    elif h.shape == (width * width,):
        h = h.reshape(width, width)
    check.require(h.shape == (width, width) and np.isfinite(h).all() and np.array_equal(h, h.T)
                  and (h.diagonal() >= 0).all(), "invalid symmetric Gram")
    return h


def _urtq_planes(raw, k, n, rate, checks):
    from .urtq_names import is_v11_quarter_rate
    from .urtq_spec import URTQ1_MARKER, urtq_linear_bytes

    layout = urtq_linear_bytes(k, n, rate, allow_v11=is_v11_quarter_rate(rate))
    checks.require(len(raw) == layout.disk_bytes, "wrong URTQ1 wire size")
    sizes = layout.trellis_bytes, layout.marker_bytes, layout.suh_bytes, layout.svh_bytes
    planes, offset = {}, 0
    for name, size in zip(protocol.WIRE_PLANE_ORDER, sizes, strict=True):
        planes[name] = memoryview(raw)[offset:offset + size]
        offset += size
    checks.require(int.from_bytes(planes["urtq1"], protocol.WIRE_ENDIANNESS) == URTQ1_MARKER,
                   "wrong URTQ1 marker")
    return layout, planes


def _dsv41_digest(leaf_id, rate_label, layout, planes):
    from .dag_federated_contracts import Dsv41CellPlane, compute_dsv41_cell_wire_sha256

    header = (("I16", layout.trellis_shape), ("I32", ()), ("BF16", (layout.in_pad,)), ("BF16", (layout.out_pad,)))
    return compute_dsv41_cell_wire_sha256([
        Dsv41CellPlane(f"{leaf_id}|{rate_label}.{name}", dtype, shape, bytes(planes[name]))
        for name, (dtype, shape) in zip(protocol.WIRE_PLANE_ORDER, header, strict=True)
    ])


def _render_urtq(layout, planes, rate, source, checks):
    import numpy as np
    import torch
    from .urtq_encode_fast import COL_BLOCK, row_collapse_guard
    from .urtq_spec import TILE, render_urtq1

    def words(name):
        return torch.from_numpy(np.frombuffer(planes[name], "<i2").astype(np.int16))

    trellis = words("ext.trellis").reshape(layout.trellis_shape)
    su, sv = (words(name).view(getattr(torch, protocol.WIRE_SCALE_DTYPE)) for name in ("su", "sv"))
    checks.require(torch.isfinite(su).all() and torch.isfinite(sv).all(), "nonfinite URTQ1 scale")
    # Decode one encoder block at a time. Keep only the FP32 error for the Gram batch.
    error = torch.empty(source.shape, dtype=torch.float32, device="cpu")
    ref, err = torch.empty((2, len(sv)), dtype=torch.float64, device="cpu")
    for start in range(0, len(sv), COL_BLOCK):
        s = slice(start, start + COL_BLOCK)
        block = trellis[:, start // TILE:(start + COL_BLOCK) // TILE]
        render = render_urtq1(block, su, sv[s], rate)
        weight = source[s].double()
        ref[s] = weight.square().sum(1)
        delta = weight - render.double()
        err[s] = delta.square().sum(1)
        error[s] = delta
    guard = row_collapse_guard(ref, err, rate)
    checks.require(torch.isfinite(error).all(), "nonfinite URTQ1 error")
    return error.numpy(), guard


def full_gram_distortion(error, gram):
    """Compute tr(E H Eᵀ) with FP64 products and reductions."""
    import numpy as np

    e = error.astype(np.float64, copy=False)
    return federated_number(float(np.vdot(e @ gram, e)))


@dataclass(frozen=True)
class _Measurement:
    wire_sha256: str
    distortion: float
    passed: bool
    guard_rejected: bool


@dataclass(frozen=True, kw_only=True)
class ExpertVerifier:
    """Supply controller-pinned leaf names, source weights [N,K] and the two prepared input Grams.

    The trusted gram_batch hook takes one (FP32 error, FP32 Gram) pair per leaf.
    Return one full FP64 reduction per pair in the same order. The server always runs the guard.
    Compare worker claims to the base guard. Apply max_row_rel_frob only to server admission.
    """

    manifest: protocol.WorkManifestV2
    controller_public_key: bytes
    leaf_ids: dict[str, str]
    weights: dict = field(repr=False)
    h13: object = field(repr=False)
    h2: object = field(repr=False)
    _grams: dict = field(init=False, repr=False)
    verifier_seed: bytes = field(repr=False)
    trusted_producer_runtime: protocol.SoftwareProvenanceRef
    gram_batch: Callable | None = None
    max_row_rel_frob: float | None = None
    dsv41: bool = False
    clock: Callable = time.time

    def __post_init__(self):
        import numpy as np
        import torch

        m = self.manifest
        check.require(m.authentic(self.controller_public_key), "invalid controller manifest signature")
        check.require(self.leaf_ids.keys() == self.weights.keys() == set(protocol.EXPERT_ROLE_ORDER)
                      and len(set(self.leaf_ids.values())) == 3, "wrong trusted expert roster")
        check.require(not self.dsv41 or self.max_row_rel_frob is not None, "DSV4.1 requires max_row_rel_frob")
        if self.max_row_rel_frob is not None:
            federated_number(self.max_row_rel_frob, positive=True)
        weights = {}
        for role, source in self.weights.items():
            k, n = self._dimensions(role)
            w = torch.as_tensor(source, device="cpu")
            check.require(w.is_floating_point() and w.shape == (n, k),
                          f"invalid reference weights for {role}")
            weights[role] = w.detach().float()
            check.require(torch.isfinite(weights[role]).all(), f"nonfinite weights for {role}")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "leaf_ids", dict(self.leaf_ids))
        dtype = np.float64 if self.gram_batch is None else np.float32
        h13 = _unpack_gram(self.h13, m.k).astype(dtype, copy=False)
        h2 = _unpack_gram(self.h2, m.n).astype(dtype, copy=False)
        object.__setattr__(self, "_grams", dict(w1=h13, w3=h13, w2=h2))

    def _dimensions(self, role):
        m = self.manifest
        return (m.n, m.k) if role == "w2" else (m.k, m.n)

    def _measure(self, rate_label, wires, checks=check):
        import numpy as np
        from .pqx_dsv41_contract import rejections
        from .urtq_names import parse_urtq_format_name

        rate = parse_urtq_format_name(rate_label, allow_v11=True)
        check.require(rate_label in self.manifest.expected_rate_bytes_map, "rate outside signed menu")
        batch, pins, guards = [], [], []
        for role, raw, raw_pin in wires:
            layout, planes = _urtq_planes(raw, *self._dimensions(role), rate, checks)
            digest = (_dsv41_digest(self.leaf_ids[role], rate_label, layout, planes)
                      if self.dsv41 else raw_pin)
            error, guard = _render_urtq(layout, planes, rate, self.weights[role], checks)
            guards.append(guard)
            pins.append(digest)
            batch.append((error, self._grams[role]))
        scores = (self.gram_batch(tuple(batch)) if self.gram_batch is not None
                  else (full_gram_distortion(*pair) for pair in batch))
        results = []
        for pin, score, guard in zip(pins, scores, guards, strict=True):
            check.require(not isinstance(score, (bool, np.bool_)), "invalid boolean measurement")
            distortion = federated_number(float(score))
            passed = (not guard.escape if self.max_row_rel_frob is None else
                      not rejections(distortion, guard.record(), self.max_row_rel_frob))
            results.append(_Measurement(pin, distortion, passed, guard.escape))
        return tuple(results)

    def _receipt(self, role, rate_label, result, mode, claim_sha256):
        return protocol.ServerVerifiedReceipt(
            worker_claim_sha256=claim_sha256, manifest_sha256=self.manifest.sha256,
            cell_id=self.manifest.cell_id, leaf_id=self.leaf_ids[role], role=role,
            verified_utc_s=int(self.clock()), rate_label=rate_label, wire_sha256=result.wire_sha256,
            full_gram_distortion=result.distortion, fp64_row_collapse_guard_passed=result.passed,
            verification_mode=mode, trusted_producer_runtime=self.trusted_producer_runtime,
        ).signed(self.verifier_seed)


def _require_collection_lease(verifier, lease, worker_public_key):
    m = verifier.manifest
    check.require(lease.authentic(verifier.controller_public_key) and lease.cell_id == m.cell_id
                  and lease.campaign_id == m.binding.campaign_id
                  and lease.manifest_sha256 == m.sha256
                  and lease.worker_key_id == protocol.worker_key_id_from_public_key(worker_public_key)
                  and lease.transition in (protocol.LeaseTransition.GRANT, protocol.LeaseTransition.RENEW)
                  and lease.expected_rate_bytes_map == m.expected_rate_bytes_map, "wrong collection lease")


def verify_expert_wire_v2(verifier: ExpertVerifier, claim: protocol.WorkerClaimEnvelope, raw: bytes, *,
                          lease: protocol.LeaseTransitionRecord, worker_public_key: bytes):
    """Verify one collected rate. Use the ledger lease that authorized intake, even if verification runs later."""
    _require_collection_lease(verifier, lease, worker_public_key)
    return _verify_upload(verifier, claim, raw, lease, worker_public_key)


def _verify_upload(verifier, claim, raw, lease, worker_public_key):
    from .dag_federated_contracts import CandidateCellRecord, verify_rejection_payload_contract
    from .urtq_names import parse_urtq_format_name

    _worker.require(type(claim) is protocol.WorkerClaimEnvelope, "invalid worker claim")
    try:
        claim.require_for(lease, verifier.manifest, worker_public_key)
    except ValueError as exc:
        raise WireRejected(str(exc)) from exc
    upload = claim.upload
    _worker.require(type(raw) is bytes and len(raw) == upload.byte_size and bytes_sha256hex(raw) == upload.wire_sha256,
                    "expert payload digest or length differs")
    rate = parse_urtq_format_name(upload.rate_label, allow_v11=True)
    wires, cells = [], []
    offset = 0
    for entry in upload.roles:
        size = protocol.output_bytes(*verifier._dimensions(entry.role), rate)
        _worker.require(entry.leaf_id == verifier.leaf_ids[entry.role] and entry.byte_size == size,
                        "wrong role leaf or byte size")
        wire = memoryview(raw)[offset:offset + size]
        offset += size
        digest = bytes_sha256hex(wire)
        _worker.require(digest == entry.wire_sha256, "role wire digest differs")
        cells.append(CandidateCellRecord(entry.leaf_id, rate, claim.worker_key_id, entry.wire_sha256,
                                         size, upload.wire_sha256, entry.guard_rejected))
        wires.append((entry.role, wire, digest))
    results = verifier._measure(upload.rate_label, wires, _worker)
    for cell, (_, wire, digest), result in zip(cells, wires, results, strict=True):
        try:
            verify_rejection_payload_contract(cell, observed_wire_sha256=digest,
                                              observed_byte_size=len(wire), trusted_guard_rejected=result.guard_rejected)
        except ValueError as exc:
            raise WireRejected(str(exc), result.distortion) from exc
    claim_pin = claim.sha256
    return tuple(verifier._receipt(role, upload.rate_label, result, "CANDIDATE", claim_pin)
                 for (role, _, _), result in zip(wires, results, strict=True))


def _verification_cores(cpu_ids, limit):
    """Use one hardware thread per core within the DAG job's NUMA allocation."""
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return [None]
    if cpu_ids is not None:
        allowed.intersection_update(cpu_ids)
    check.require(allowed, "empty verification CPU set")
    if limit == 1:
        return [min(allowed)]
    cores = {}
    for cpu in sorted(allowed):
        try:
            siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text()
        except OSError:
            return [min(allowed)]
        cores.setdefault(siblings, cpu)
        if len(cores) == limit:
            break
    return list(cores.values())


def _verify_on_core(cpu, call):
    if cpu is None:
        return call()
    try:
        previous = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {cpu})
    except OSError:  # Includes PermissionError when a sandbox blocks affinity changes.
        return call()
    try:
        return call()
    finally:
        os.sched_setaffinity(0, previous)


class ScheduledVerifyQueue:
    """Run DAG verification on engine threads. Count waiting and active work until each check finishes."""

    def __init__(self, *, max_queue_depth, max_queue_age_s, max_cpu_threads, cpu_ids=None, clock=time.monotonic):
        self.max_queue_depth = check.integer(max_queue_depth, where="queue depth", minimum=1)
        self.max_queue_age_s = federated_number(max_queue_age_s, positive=True)
        check.integer(max_cpu_threads, where="CPU threads", minimum=1)
        self._idle = _verification_cores(cpu_ids, min(max_cpu_threads, max_queue_depth))
        self.max_cpu_threads = len(self._idle)
        self._clock, self._closed = clock, False
        self._condition, self._waiting, self._pending = Condition(), deque(), {}

    def submit(self, fn, /, *args, **kwargs):
        """Return a Future immediately. Raise queue.Full when the DAG must defer admission."""
        from .io_engine import ENGINE, submit_tracked

        with self._condition:
            if self._closed:
                raise RuntimeError("verification queue closed")
            if len(self._pending) >= self.max_queue_depth:
                raise Full
            future, now, call = Future(), self._clock(), partial(fn, *args, **kwargs)
            if self._idle:
                submit_tracked(ENGINE, self._drain, self._idle[-1])
                self._idle.pop()
            self._pending[future] = now
            self._waiting.append((future, call))
            return future

    def _drain(self, cpu):
        while True:
            with self._condition:
                if not self._waiting:
                    self._idle.append(cpu)
                    self._condition.notify_all()
                    return
                future, call = self._waiting.popleft()
                if not future.set_running_or_notify_cancel():
                    del self._pending[future]
                    continue
            try:
                publish, value = future.set_result, _verify_on_core(cpu, call)
            except BaseException as error:
                publish, value = future.set_exception, error
            with self._condition:
                del self._pending[future]
            publish(value)
            del call, publish, value, future

    def queue_metrics(self, now_monotonic_s=None):
        with self._condition:
            now = self._clock() if now_monotonic_s is None else now_monotonic_s
            oldest = next(iter(self._pending.values()), now)
            return dict(depth=len(self._pending), running=len(self._pending) - len(self._waiting),
                        oldest_age_s=max(0.0, now - oldest), max_cpu_threads=self.max_cpu_threads, closed=self._closed)

    def should_apply_lease_backpressure(self, now_monotonic_s=None):
        metrics = self.queue_metrics(now_monotonic_s)
        return (metrics["closed"] or metrics["depth"] >= self.max_queue_depth
                or metrics["oldest_age_s"] >= self.max_queue_age_s)

    def shutdown(self, wait=True):
        with self._condition:
            self._closed = True
            if wait:
                self._condition.wait_for(lambda: len(self._idle) == self.max_cpu_threads)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.shutdown()


@dataclass(frozen=True)
class BlindCanarySpec:
    """Keep the trusted distortion limits private. Use None for a known guard rejection."""

    manifest: protocol.WorkManifestV2
    limits: dict[tuple[str, str], float | None]

    def __post_init__(self):
        check.require(not any(tag in self.manifest.cell_id.lower() for tag in ("golden", "canary")),
                      "visible canary label")
        expected = {(label, role) for label in self.manifest.expected_rate_bytes_map
                    for role in protocol.EXPERT_ROLE_ORDER}
        check.require(self.limits.keys() == expected and any(v is not None for v in self.limits.values()),
                      "incomplete canary reference")
        for limit in self.limits.values():
            if limit is not None:
                federated_number(limit)


class BlindCanaryEvaluator:
    """Select a signed production unit. Only the controller knows which results it will grade."""

    def __init__(self, spec: BlindCanarySpec, verifier: ExpertVerifier):
        check.require(spec.manifest == verifier.manifest, "wrong canary inputs")
        self.spec, self.verifier = spec, verifier

    def issue(self) -> protocol.WorkManifestV2:
        return self.spec.manifest

    def grade(
        self, worker: protocol.WorkerIdentity, uploads, *, lease, worker_public_key,
    ) -> tuple[VerificationVerdict, protocol.WorkerIdentity]:
        """Report the worst passing distortion or the first failed measurement."""
        _require_collection_lease(self.verifier, lease, worker_public_key)
        check.require(worker.worker_key_id == lease.worker_key_id
                      and worker.trust_class == lease.trust_class, "wrong canary worker")
        remaining = dict(self.spec.limits)
        op = self.spec.manifest.operation
        qualified = tuple(item for item in worker.qualified_ops if item != op)
        worst = 0.0
        try:
            for claim, raw in uploads:
                for r in _verify_upload(self.verifier, claim, raw, lease, worker_public_key):
                    key = r.rate_label, r.role
                    _worker.require(key in remaining, f"duplicate canary result {key}")
                    limit, score = remaining.pop(key), r.full_gram_distortion
                    if r.fp64_row_collapse_guard_passed != (limit is not None) or (limit is not None and score > limit):
                        raise WireRejected(f"canary {key} guard={r.fp64_row_collapse_guard_passed}, limit={limit}", score)
                    worst = max(worst, score)
            _worker.require(not remaining, "incomplete canary upload")
        except WireRejected as exc:
            return VerificationVerdict(False, True, str(exc), exc.distortion), worker.after_canary(qualified)
        return VerificationVerdict(True, False, "verified", worst), worker.after_canary((*qualified, op))


@dataclass(frozen=True)
class ModeASelection:
    candidate: protocol.ServerVerifiedReceipt
    b2_cache: B2CachePin | None = None


@dataclass(frozen=True)
class ModeAResult:
    receipt: protocol.ServerVerifiedReceipt
    wire: bytes = field(repr=False)
    decision: "ModeACellDecision"
    states: tuple["ModeACellState", ...]
    b2_cache: B2CachePin | None


@dataclass(frozen=True, kw_only=True)
class ModeAReencodeOrchestrator:
    """Run on the trusted DAG node. The encoder returns the four consecutive planes of one leaf.

    rescore(selection, wire, digest) returns the RenderB2 pin and the pinned assignment tolerance verdict.
    resolve(selection, decision, measurement) returns the new scored selection for this leaf, or None for fallback.
    full_encode(role, labels) returns all rates. fallback_solve(role, admitted) scores the passing wires and
    returns the winning label and its RenderB2 pin. Use a B2CachePin for Qwen and a cell digest for DSV4.1.
    """

    verifier: ExpertVerifier
    reencode: Callable
    rescore: Callable
    resolve: Callable
    full_encode: Callable
    fallback_solve: Callable
    max_resolve_rounds: int

    def __post_init__(self):
        check.integer(self.max_resolve_rounds, where="max_resolve_rounds", minimum=0)

    def _measure_wire(self, role, label, raw):
        check.require(type(raw) is bytes, "expected trusted URTQ1 bytes")
        result, = self.verifier._measure(label, ((role, raw, bytes_sha256hex(raw)),))
        return result

    def _b2_wire(self, pin, role, label):
        if self.verifier.dsv41:
            return check.sha256(pin, where="DSV4.1 cell")
        check.require(type(pin) is B2CachePin, "missing Qwen B2 cache pin")
        return pin.wire_sha256(label, self.verifier.weights[role].shape)

    def run(self, selection: ModeASelection) -> ModeAResult:
        from .dag_federated_contracts import ModeACellState as State, resolve_mode_a_cell, verify_b2_digest_pin

        v, role = self.verifier, None
        public = protocol.ed25519_public_key(v.verifier_seed)
        states, round_index = [], 0
        while True:
            candidate = selection.candidate
            check.require(type(candidate) is protocol.ServerVerifiedReceipt and candidate.authentic(public),
                          "invalid candidate signature")
            check.require(candidate.verification_mode == "CANDIDATE" and candidate.fp64_row_collapse_guard_passed is True,
                          "expected a guard-passed CANDIDATE")
            check.require(candidate.manifest_sha256 == v.manifest.sha256, "wrong candidate manifest")
            role = role or candidate.role
            check.require(role in v.leaf_ids and (candidate.cell_id, candidate.leaf_id, candidate.role)
                          == (v.manifest.cell_id, v.leaf_ids[role], role), "wrong winning leaf")
            label = candidate.rate_label
            check.require(label in v.manifest.expected_rate_bytes_map, "winning rate outside signed menu")
            pin = candidate.wire_sha256 if v.dsv41 else selection.b2_cache
            scored = self._b2_wire(pin, role, label)
            verify_b2_digest_pin(scored, candidate.wire_sha256)
            raw = self.reencode(selection)
            measured = self._measure_wire(role, label, raw)
            trusted = measured.wire_sha256
            decide = partial(resolve_mode_a_cell, scored, trusted, trusted_guard_passed=measured.passed,
                             resolve_round=round_index, max_resolve_rounds=self.max_resolve_rounds)
            decision = decide()
            states.append(decision.state)
            if decision.state == State.REQUIRE_TRUSTED_B2_RESCORE:
                pin, within = self.rescore(selection, raw, trusted)
                decision = decide(b2_row_wire_sha256=self._b2_wire(pin, role, label), assignment_within_tolerance=within)
                states.append(decision.state)
            if decision.state in (State.BIND_EXISTING_B2, State.BIND_RESCORED_TRUSTED_B2):
                verify_b2_digest_pin(decision.bound_wire_sha256, trusted)
                receipt = v._receipt(role, label, measured, "MODE_A_TRUSTED_REENCODE", candidate.worker_claim_sha256)
                return ModeAResult(receipt, raw, decision, tuple(states), None if v.dsv41 else pin)
            round_index = decision.resolve_round
            if decision.state == State.TRIGGER_BOUNDED_RESOLVE:
                selection = self.resolve(selection, decision, measured)
                if selection is not None:
                    continue
                states.append(State.ESCALATE_FULL_TRUSTED_ENCODE)
            return self._fallback(role, round_index, states)

    def fallback(self, role) -> ModeAResult:
        """Use full trusted encode when the DAG has no volunteer winner."""
        from .dag_federated_contracts import ModeACellState

        return self._fallback(role, 0, [ModeACellState.ESCALATE_FULL_TRUSTED_ENCODE])

    def _fallback(self, role, round_index, states):
        from .dag_federated_contracts import resolve_mode_a_cell, verify_b2_digest_pin

        check.require(role in self.verifier.leaf_ids, "unknown fallback role")
        labels = tuple(self.verifier.manifest.expected_rate_bytes_map)
        wires = dict(self.full_encode(role, labels))
        check.require(wires.keys() == set(labels), "incomplete trusted fallback rate menu")
        measured = {label: self._measure_wire(role, label, wires[label]) for label in labels}
        admitted = {label: wires[label] for label in labels if measured[label].passed}
        check.require(admitted, "no trusted fallback passed the guard")
        label, pin = self.fallback_solve(role, admitted)
        check.require(label in measured and measured[label].passed, "unverified fallback selection")
        result = measured[label]
        scored = self._b2_wire(pin, role, label)
        verify_b2_digest_pin(scored, result.wire_sha256)
        decision = resolve_mode_a_cell(scored, result.wire_sha256, trusted_guard_passed=result.passed,
                                       resolve_round=round_index, max_resolve_rounds=self.max_resolve_rounds)
        receipt = self.verifier._receipt(role, label, result, "TRUSTED_FALLBACK_ENCODE", None)
        return ModeAResult(receipt, wires[label], decision, tuple(states), None if self.verifier.dsv41 else pin)

    @staticmethod
    def seal_pool(results, *, assignment, verifier_public_key, candidate_pool_id, candidate_manifest_sha256,
                  trusted_pool_id, stage_leaf, publish):
        """Map leaf IDs to the other shipcard_eligible pins. Check both storage receipts.

        stage_leaf(pool_id, receipt, bytes) returns the stored cell digest.
        publish(pool_id, manifest_bytes) returns the digest after sealing the pool.
        """
        from .dag_federated_contracts import ModeACellState as State, TrustedPoolSealContract, verify_b2_digest_pin

        check.string(trusted_pool_id, where="trusted pool")
        check.require(candidate_pool_id != trusted_pool_id, "trusted pool must be new")
        remaining, leaves = dict(assignment), {}
        for result in results:
            r = result.receipt
            check.require(r.leaf_id in remaining, "duplicate or unexpected trusted leaf")
            check.require(result.decision.state in (State.BIND_EXISTING_B2, State.BIND_RESCORED_TRUSTED_B2)
                          and protocol.shipcard_eligible(r, verifier_public_key, leaf_id=r.leaf_id,
                                                        **remaining.pop(r.leaf_id)), "unbound trusted leaf")
            verify_b2_digest_pin(result.decision.bound_wire_sha256, r.wire_sha256)
            observed = stage_leaf(trusted_pool_id, r, result.wire)
            verify_b2_digest_pin(result.decision.bound_wire_sha256, observed)
            leaves[r.leaf_id] = dict(rate_label=r.rate_label, wire_sha256=observed, receipt_sha256=r.sha256)
        check.require(leaves and not remaining, "incomplete trusted pool")
        manifest = codec.encoded(dict(pool_id=trusted_pool_id, leaves=leaves))
        contract = TrustedPoolSealContract(candidate_pool_id=candidate_pool_id,
                                           candidate_manifest_sha256=candidate_manifest_sha256,
                                           trusted_pool_id=trusted_pool_id,
                                           trusted_manifest_sha256=bytes_sha256hex(manifest), trusted_pool_sealed=True)
        contract.verify_release_input(trusted_pool_id, publish(trusted_pool_id, manifest))
        return contract

    @staticmethod
    def rebind_dsv41(file_cells, results_by_cell, *, new_render_file, new_tensors_sha256):
        from .dag_federated_contracts import verify_dsv41_stage8_render_rebind

        return verify_dsv41_stage8_render_rebind(
            file_cells, {cell: result.decision for cell, result in results_by_cell.items()},
            new_render_file=new_render_file, new_tensors_sha256=new_tensors_sha256)
