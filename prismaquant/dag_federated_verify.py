"""Reference int8 leaves and controller-side checks. Bpp counts quantized samples."""

import base64
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from urllib.parse import urlsplit
from statistics import median
import struct
import time

from .dag_federated_protocol import (
    HMAC, CanaryChallenge, CapabilityTier as Tier, CompletionReceipt, WorkUnitSpec, check, codec, loads, federated_number,
)
from .digests import bytes_sha256hex
from .staged_manifest import open_regular

SCHEMA = "prismaquant.federated_leaf.v1"


def _verify_header(shape, scale):
    return dict(schema=SCHEMA, shape=list(shape), bpp=8, scale=scale)


def minimum_completion_bytes(unit):
    """Size the JSON and base64 fields without allocating a leaf."""
    def b64(n):
        return 4 * ((n + 2) // 3)

    header = _verify_header(unit.wire_shape, unit.params.get("scale", 1.0))
    digest = "0" * 64
    if unit.operation == "parity_verify":
        size = len(codec.encoded(_parity(unit, 0, 0.0)))
    else:
        bits, divisor = unit.expected_bpp_min.as_integer_ratio()
        size = (math.prod(unit.wire_shape) * bits + 8 * divisor - 1) // (8 * divisor)
        size += len(codec.encoded(header)) + 1
        if unit.operation == "routed_expert_cost_eval":
            size = b64(size) + len(codec.encoded(_verify_cost(header, digest, 0, "")))
    receipt = CompletionReceipt("0" * 32, "fed-a", unit.unit_id, digest, size, 0, 8, header,
                                0, 0, 0, 0, 0, "lan", True, 0, signature=digest)
    return b64(size) + len(codec.encoded(dict(receipt=asdict(receipt), output_b64="")))


def encode_reference_leaf(weights, shape, scale=1.0):
    federated_number(scale, positive=True)
    check.require(math.prod(shape) == len(weights), "leaf size differs")
    header = _verify_header(shape, scale)
    return codec.encoded(header) + b"\n" + bytes(min(127, max(-128, round(w / scale))) & 255 for w in weights)


def decode_reference_leaf(raw):
    line, data = raw.split(b"\n", 1)
    header = loads(line)
    check.require(type(header) is dict and set(header) == {"schema", "shape", "scale", "bpp"}
                  and header["schema"] == SCHEMA and type(header["shape"]) is list and header["shape"]
                  and all(type(n) is int and n > 0 for n in header["shape"])
                  and header["bpp"] == 8 and len(data) == math.prod(header["shape"])
                  and line == codec.encoded(header), "invalid leaf")
    scale = federated_number(header["scale"], positive=True)
    return header, tuple(q * scale for q in memoryview(data).cast("b"))


@dataclass(frozen=True)
class EncoderInput:
    spec: WorkUnitSpec
    weights: bytes
    diagonal: tuple
    sidecar_bytes: bytes | None
    candidate: bytes | None

    def __getattr__(self, name):
        return getattr(self.spec, name)


def blob_bytes(root, ref):
    digest = getattr(ref, "expected_sha256", None) or ref.sidecar_sha256
    name = check.sha256(urlsplit(ref.url).path.split("/")[-1], where="blob") if ref.url else digest
    with os.fdopen(open_regular(Path(root) / name), "rb") as stream:
        if getattr(ref, "byte_start", None) is not None:
            stream.seek(ref.byte_start)
            data = stream.read(ref.byte_end - ref.byte_start + 1)
        else:
            data = stream.read()
    return data


def resolve_leaf(unit, load=None):
    if isinstance(unit, EncoderInput):
        return unit

    def read(ref):
        check.require(load is not None, "missing reference loader")
        data = load(ref)
        digest = getattr(ref, "expected_sha256", None) or ref.sidecar_sha256
        size = getattr(ref, "byte_length", None)
        if getattr(ref, "byte_end", None) is not None:
            size = ref.byte_end - ref.byte_start + 1
        check.require(bytes_sha256hex(data) == digest and size in (None, len(data)), "reference mismatch")
        return data

    raw = (b"".join(map(read, unit.tensor_slices)) if unit.tensor_slices else
           base64.b64decode(unit.reference_weights_b64, validate=True))
    check.require(len(raw) == 4 * math.prod(unit.wire_shape) and bytes_sha256hex(raw) == unit.weights_sha256,
                  "weights differ")
    side = read(unit.sidecar) if unit.sidecar else None
    diag = unit.reference_hessian_diag
    if not diag:
        data = read(unit.hessian_ref) if unit.hessian_ref else side
        check.require(len(data) in (len(raw), 4 * unit.wire_shape[0], 4 * unit.wire_shape[-1]), "Hessian shape")
        diag = struct.unpack(f"<{len(data) // 4}f", data)
    candidate = None
    if unit.operation == "parity_verify":
        candidate = (read(unit.candidate_leaf) if unit.candidate_leaf else
                     base64.b64decode(unit.params["candidate_leaf_b64"], validate=True)
                     if "candidate_leaf_b64" in unit.params else side)
    if unit.tensor_slices:
        check.require(all(math.isfinite(x) for x, in struct.iter_unpack("<f", raw)), "nonfinite reference")
    if not unit.reference_hessian_diag:
        check.require(all(math.isfinite(x) and x >= 0 for x in diag) and any(diag), "invalid Hessian")
    return EncoderInput(unit, raw, diag, side, candidate)


def reference_weights(unit):
    raw = resolve_leaf(unit).weights
    return struct.unpack(f"<{len(raw) // 4}f", raw)


def score_weighted_mse(weights, decoded, diagonal, shape=None):
    """Normalize by total weight. Use the last axis for a square diagonal."""
    n = len(weights)
    check.require(n == len(decoded) and diagonal and n % len(diagonal) == 0, "incompatible weights")
    rows = shape and len(diagonal) == shape[0] and len(diagonal) != shape[-1]
    width = n // len(diagonal)
    for value in diagonal:
        federated_number(value)
    mass = math.fsum(diagonal) * width
    check.require(mass > 0, "zero weight")
    return federated_number(math.fsum(diagonal[i // width if rows else i % len(diagonal)] * (a - b) ** 2
                                   for i, (a, b) in enumerate(zip(weights, decoded))) / mass)


def evaluate(unit, raw, decoder=decode_reference_leaf, scorer=score_weighted_mse):
    unit = resolve_leaf(unit)
    header, samples = decoder(raw)
    check.require(codec.encoded(header["shape"]) == codec.encoded(unit.wire_shape) and
                  len(samples) == math.prod(unit.wire_shape) and
                  unit.expected_bpp_min <= federated_number(header["bpp"]) <= unit.expected_bpp_max, "shape or bpp differs")
    return header, scorer(reference_weights(unit), samples, unit.diagonal, unit.wire_shape)


def reference_encode(unit):
    return encode_reference_leaf(reference_weights(unit), unit.wire_shape, unit.params.get("scale", 1.0))


def kernel_diffs(actual, golden):
    a, b = (raw.split(b"\n", 1)[1] for raw in (actual, golden))
    return sum(x != y for x, y in zip(a, b, strict=True))


def _verify_cost(header, digest, score, encoded):
    return dict(schema="prismaquant.federated_cost_eval.v1", leaf_sha256=digest,
                distortion=score, bpp=header["bpp"], shape=header["shape"], leaf_b64=encoded)


def cost_report(unit, leaf):
    header, score = evaluate(unit, leaf)
    return codec.encoded(_verify_cost(header, bytes_sha256hex(leaf), score, base64.b64encode(leaf).decode()))


def _parity(unit, diffs, delta):
    return dict(schema="prismaquant.federated_parity.v1", kernel_diffs=diffs, rel_delta=delta,
                passed=not diffs and delta <= unit.params.get("max_rel_delta", .006))


def parity_report(unit):
    unit = resolve_leaf(unit)
    golden = reference_encode(unit)
    _, baseline = evaluate(unit, golden)
    _, score = evaluate(unit, unit.candidate)
    diffs = kernel_diffs(unit.candidate, golden)
    delta = abs(score - baseline) / max(baseline, 1e-12)
    return _parity(unit, diffs, delta)


def output_leaf(unit, raw):
    if unit.operation == "routed_expert_cost_eval":
        leaf = base64.b64decode(loads(raw)["leaf_b64"], validate=True)
        check.require(raw == cost_report(unit, leaf), "invalid cost report")
        return leaf
    if unit.operation == "parity_verify":
        report = parity_report(unit)
        check.require(report["passed"] and raw == codec.encoded(report), "parity failed")
        return unit.candidate
    return raw


def canary_case(unit, raw):
    header, score = evaluate(unit, raw)
    return dict(output_b64=base64.b64encode(raw).decode(), output_sha256=bytes_sha256hex(raw),
                distortion=score, bpp=header["bpp"])


class CanaryQualifier:
    def __init__(self, *, clock=time.time, ttl_s=300, golden_encoder=reference_encode):
        self.golden_encoder = golden_encoder
        self.clock, self.ttl_s = clock, ttl_s

    @staticmethod
    def needs_regrade(old, new):
        return any(getattr(old, k) != getattr(new, k) for k in ("driver_version", "image_digest", "arch", "platform", "encoder_backend"))

    def issue(self, profile, generation=1):
        expiry = self.clock() + self.ttl_s
        identity = codec.sha256([asdict(profile), generation, expiry])
        cases = tuple(WorkUnitSpec(
            op, identity, 1, "golden", op, op, tier, 0.01, (), None, {}, 8, 8, (2, 2),
            base64.b64encode(struct.pack("<4f", .499, -1.5, 2.5, last)).decode(), (1, 1))
            for op, tier, last in (("dense_linear_encode", Tier.TIER_A_FULL, 3.5),
                                   ("routed_moe_encode", Tier.TIER_B_ROUTED_ONLY, -3.5)))
        return CanaryChallenge(identity, profile.worker_id, expiry, cases)

    def grade(self, challenge, result, key, algorithm=HMAC):
        try:
            check.require(result.authentic(key, algorithm) and self.clock() < challenge.expires_at
                          and (result.worker_id, result.challenge_id) == (challenge.worker_id, challenge.challenge_id)
                          and {u.unit_id for u in challenge.cases} == set(result.cases)
                          and {u.operation for u in challenge.cases} == {"dense_linear_encode", "routed_moe_encode"},
                          "invalid challenge")
            tier = Tier.TIER_A_FULL
            for unit in challenge.cases:
                row = result.cases[unit.unit_id]
                raw = base64.b64decode(row["output_b64"], validate=True)
                actual = canary_case(unit, raw)
                check.require(codec.encoded(row) == codec.encoded(actual), "canary mismatch")
                expected = self.golden_encoder(resolve_leaf(unit))
                golden = canary_case(unit, expected)
                check.require(kernel_diffs(raw, expected) == 0, "kernel differences")
                if actual != golden:
                    check.require(abs(actual["distortion"] - golden["distortion"]) <= .006 * golden["distortion"],
                                  "outside tie")
                    tier = Tier.TIER_B_ROUTED_ONLY
            return tier
        except (ValueError, KeyError, ArithmeticError, TypeError):
            return Tier.QUARANTINED


@dataclass(frozen=True)
class VerificationVerdict:
    accepted: bool
    quarantine_worker: bool
    reason: str
    distortion: float | None = None
    cross_check_required: bool = False
    norm_score: float | None = None


class AsymmetricVerifier:
    def __init__(self, decoder=decode_reference_leaf, scorer=score_weighted_mse, *, blob_root=None,
                 max_baseline_ratio_delta=.006, strict_delta=1e-6, abs_tol=1e-6):
        self.blob_root = blob_root
        self.delta = {Tier.TIER_A_FULL: federated_number(strict_delta), Tier.TIER_B_ROUTED_ONLY: federated_number(max_baseline_ratio_delta)}
        self.abs_tol, self.baselines = federated_number(abs_tol), {}
        self.decoder, self.scorer = decoder, scorer

    def resolve(self, unit):
        return resolve_leaf(unit, lambda ref: blob_bytes(self.blob_root, ref))

    def parity_mismatch(self, spec):
        try:
            return not parity_report(self.resolve(spec))["passed"]
        except (OSError, ValueError, TypeError, KeyError, ArithmeticError, RuntimeError, struct.error):
            return False

    def verify(self, unit, receipt, raw, key, *, algorithm=HMAC, peers=()):
        """Supply one independent score per other worker for this layer and operation."""
        try:
            check.require(receipt.unit_id == unit.unit_id and receipt.authentic(key, algorithm), "signature")
            check.require(len(raw) == receipt.output_bytes and bytes_sha256hex(raw) == receipt.output_sha256,
                          "payload digest or length")
            try:
                unit = self.resolve(unit)
            except (OSError, ValueError, TypeError, struct.error):
                return VerificationVerdict(False, False, "invalid controller reference")
            leaf = output_leaf(unit, raw)
            header, score = evaluate(unit, leaf, self.decoder, self.scorer)
            check.require(codec.encoded(header) == codec.encoded(receipt.wire_header) and
                          header["bpp"] == receipt.bpp, "wire header")
            check.require(math.isclose(score, receipt.claimed_distortion, rel_tol=1e-9, abs_tol=1e-12),
                          "distortion")
            identity = codec.sha256(asdict(unit.spec))
            baseline = self.baselines.get(identity)
            if baseline is None or unit.operation == "canary_eval":
                golden = reference_encode(unit)
                _, baseline = evaluate(unit, golden, self.decoder, self.scorer)
                weights = reference_weights(unit)
                zero_score = self.scorer(weights, (0.0,) * len(weights), unit.diagonal, unit.wire_shape)
                if zero_score > 0 and baseline >= zero_score * (1 - 1e-6):
                    return VerificationVerdict(False, False, "degenerate unit baseline (specify scale)")
                if unit.operation == "canary_eval":
                    check.require(kernel_diffs(leaf, golden) == 0, "kernel differences")
                if len(self.baselines) >= 4096:
                    self.baselines.clear()
                self.baselines[identity] = baseline
            baseline_limit = baseline * (1 + self.delta[unit.required_tier]) + self.abs_tol
            check.require(score <= baseline_limit, "distortion exceeds unit baseline")
            if unit.max_distortion is not None and (
                    unit.max_distortion < baseline - self.abs_tol or score > unit.max_distortion):
                return VerificationVerdict(False, False, "unit max_distortion below reference baseline", score)
            norm = (score + 1e-12) / (baseline + 1e-12)
            if len(peers) >= 3:
                center = median(peers)
                mad = median(abs(x - center) for x in peers)
                if norm > center + max(6 * 1.4826 * mad, 1e-12) and norm > 2 * center:
                    return VerificationVerdict(False, False, "peer_outlier_crosscheck", score, True, norm)
            return VerificationVerdict(True, False, "verified", score, norm_score=norm)
        except (ArithmeticError, ValueError, KeyError, TypeError, struct.error) as exc:
            return VerificationVerdict(False, True, str(exc))
