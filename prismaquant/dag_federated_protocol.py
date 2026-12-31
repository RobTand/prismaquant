"""Closed JSON records for pull workers. Byte offsets include both endpoints."""

import base64
from dataclasses import asdict, dataclass, field as dataclass_field, fields, replace
from enum import StrEnum
import hmac
import math
import re
import secrets
import struct
from urllib.parse import urlsplit

from .contract_checks import Contract, strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, bytes_sha512digest

from .dag_federated_protocol_v2 import (
    CapabilityTier, Record, _protocol_sources,
    EX_UPGRADE_REQUIRED, SOFTWARE_POLICY_TYPE, SOFTWARE_POLICY_SCHEMA, SoftwarePolicy,
    parse_client_version, worker_policy_target,
    check, ROUTED_ONLY_OPERATIONS, TIER_A_ONLY_OPERATIONS, ALLOWED_OPERATIONS,
    HMAC, _ID, loads, federated_number,
    finite_rates, _P, _L, _D,
    _IDENTITY, _point, _BASE, _compress,
    _ed_add, _multiply, _challenge, _private_key,
    _expand, ed25519_public_key, _ed25519_sign, check_ed25519_public_key,
    _ed25519_verify, PROTOCOL_V1, PROTOCOL_V2, EXPERT_ROLE_ORDER,
    WIRE_PLANE_ORDER, WIRE_ENDIANNESS, WIRE_SCALE_DTYPE, _TOKEN,
    negotiate_protocol, dsse_pae, sign_dsse_ed25519, verify_dsse_ed25519,
    _rate, validate_rate_menu, output_bytes, expert_rate_bytes,
    upload_consumption_key, worker_key_id_from_public_key, TrustClass, LeaseTransition,
    OfferExpiryAction, GramPacking, InputRole, _REQUIRED_INPUTS,
    _require_input_roles, _HF_NAMESPACE, _HF_MODEL, _OPEN_LICENSES,
    _hf_repo, _Counts, _V2, _SignedV2,
    WeightFileEntry, SourceWeightIdentity, ComputationIdentity, ReleaseIdentity,
    PublicCampaignBinding, CampaignPublisherSpec, WorkerIdentity, SoftwareProvenanceRef,
    HardwareCapabilityRecord, InputSliceEntry, ComputeInputManifestV2, WorkManifestV2,
    BoincWorkOfferRef, resolve_expired_boinc_offer, _require_offer, _WorkerSignedV2,
    VolunteerCampaignConsent, SupervisorStartRequest, LeaseTransitionRecord, ControllerSignedLeaseGrant,
    _LeaseReport, LeaseYieldReport, LeaseFailureReportV2, RoleUploadEntry,
    UploadReceiptMeta, WorkerClaimEnvelope, _TRUSTED_MODES, ServerVerifiedReceipt,
    shipcard_eligible, SandboxInputFile, ChildCancellationPolicy, SandboxChildRequest,
    SandboxChildResult, PublicCampaignStatusSnapshot, StartRejection, START_REJECTION_TYPE, MAX_SAFE_INTEGER,
)

class WorkerRefused(PermissionError):
    """The controller refused a credential or worker."""


class RelayPermanentError(ValueError):
    """An HTTP refusal that needs a decision by the caller."""

    def __init__(self, message, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class StaleStart(ValueError):
    """The worker can sign a fresh request for this offer."""


START_MAX_AGE_S = 60


def require_fresh_start(request, now, max_age_s=START_MAX_AGE_S):
    if not 0 <= now - request.requested_utc_s <= max_age_s:
        raise StaleStart("stale or future start")


def worker_name(host):
    check.string(host, where="worker_id", pattern=re.compile(r"fed-[A-Za-z0-9][A-Za-z0-9_.-]{0,120}"))
    check.require(host != "fed-pool", "reserved worker")
    return host


def check_transport(host, secure, allow_insecure_tunnel):
    check.require(secure or host in ("localhost", "127.0.0.1", "::1") or allow_insecure_tunnel is True,
                  "TLS required off loopback")


def sign_payload(payload, key, algorithm=HMAC):
    raw = codec.encoded(payload)
    if algorithm == HMAC:
        check.require(isinstance(key, bytes) and key, "missing HMAC key")
        return hmac.digest(key, raw, "sha256").hex()
    check.require(algorithm == "ed25519", "unknown signature algorithm")
    return _ed25519_sign(raw, key).hex()


def verify_signature(payload, signature, key, algorithm=HMAC):
    if not isinstance(signature, str) or not signature.isascii():
        return False
    if algorithm == HMAC:
        return hmac.compare_digest(sign_payload(payload, key), signature)
    check.require(algorithm == "ed25519", "unknown signature algorithm")
    return bool(re.fullmatch("[0-9a-fA-F]{128}", signature) and
                _ed25519_verify(codec.encoded(payload), bytes.fromhex(signature), key))


class Signed(Record):
    def payload(self):
        doc = asdict(self)
        del doc["signature"]
        return doc

    def signed(self, key):
        return replace(self, signature=sign_payload(self.payload(), key, self.signature_alg))

    def authentic(self, key, algorithm):
        return self.signature_alg == algorithm and verify_signature(self.payload(), self.signature, key, algorithm)


@dataclass(frozen=True)
class WorkerProfile(Record):
    worker_id: str
    arch: str
    platform: str
    gpus: int
    vram_gib: float
    uma: bool
    cores: int
    memory_gib: int
    storage_tier_gbps: float
    max_batch_units: int
    capability_tier: CapabilityTier
    cached_sidecar_digests: tuple[str, ...]
    driver_version: str
    image_digest: str
    locality: str
    power_envelope_w: float
    encoder_backend: str = "reference_cpu"

    def __post_init__(self):
        super().__post_init__()
        check.require(self.arch == self.platform.partition("-")[0] and self.locality in ("lan", "remote"),
                      "invalid architecture or locality")
        check.sha256(self.image_digest.removeprefix("sha256:"), where="image")
        for digest in self.cached_sidecar_digests:
            check.sha256(digest, where="cache")
        check.require(min(self.storage_tier_gbps, self.vram_gib, self.power_envelope_w) > 0, "empty capacity")
        finite_rates(self.power_envelope_w, self.storage_tier_gbps, self.vram_gib)
        check.integer(max(1, math.floor(self.vram_gib)), where="vram_gib", minimum=1)  # host_capacity uses this value.


@dataclass(frozen=True)
class MemoryTierPolicy:
    host_spill_gib: int
    storage_tiers: tuple[str, ...]


def effective_tier_policy(profile, bandwidths=None):
    rates = dict(bandwidths or {"storage": profile.storage_tier_gbps})
    for rate in rates.values():
        federated_number(rate, positive=True)
    return MemoryTierPolicy(0 if profile.uma else profile.memory_gib, tuple(sorted(rates, key=rates.get, reverse=True)))


@dataclass(frozen=True)
class TensorSliceRef(Record):
    expected_sha256: str
    local_path: str | None = None
    url: str | None = None
    byte_start: int | None = None
    byte_end: int | None = None

    def __post_init__(self):
        super().__post_init__()
        _protocol_sources(self.local_path, self.url)
        if self.url is None:
            check.require(self.byte_start is self.byte_end is None, "ambiguous local range")
        else:
            check.require(self.local_path is None, "two tensor sources")
            check.integer(self.byte_start, where="range start", minimum=0)
            check.integer(self.byte_end, where="range end", minimum=self.byte_start)


@dataclass(frozen=True)
class SidecarRef(Record):
    sidecar_sha256: str
    layer_id: str
    byte_length: int
    kind: str
    local_path: str | None = None
    url: str | None = None

    def __post_init__(self):
        super().__post_init__()
        _protocol_sources(self.local_path, self.url)


@dataclass(frozen=True)
class WorkUnitSpec(Record):
    unit_id: str
    node_key: str
    attempt: int
    group_id: str
    layer_id: str
    operation: str
    required_tier: CapabilityTier
    vram_estimate_gib: float
    tensor_slices: tuple[TensorSliceRef, ...]
    sidecar: SidecarRef | None
    params: dict
    expected_bpp_min: float
    expected_bpp_max: float
    wire_shape: tuple[int, ...]
    reference_weights_b64: str | None = None
    reference_hessian_diag: tuple[float, ...] = ()
    weights_sha256: str | None = None
    hessian_ref: TensorSliceRef | None = None
    max_distortion: float | None = None
    candidate_leaf: TensorSliceRef | None = None

    def __post_init__(self):
        super().__post_init__()
        check.require(self.operation in ALLOWED_OPERATIONS and (
            self.required_tier == CapabilityTier.TIER_A_FULL or
            self.required_tier == CapabilityTier.TIER_B_ROUTED_ONLY and self.operation in ROUTED_ONLY_OPERATIONS),
            "operation or tier refused")
        if self.sidecar is not None:
            if not isinstance(self.sidecar, SidecarRef):
                object.__setattr__(self, "sidecar", SidecarRef.parse(self.sidecar))
            check.require(self.sidecar.layer_id == self.layer_id, "wrong sidecar")
        for k, v in self.params.items():
            check.string(k, where="parameter", pattern=_ID)
            check.require(type(v) in (str, bool, int, float, type(None)), "non-scalar parameter")
        if "scale" in self.params:
            federated_number(self.params["scale"], positive=True)
        check.require(self.vram_estimate_gib and 0 < self.expected_bpp_min <= self.expected_bpp_max, "invalid budget")
        check.require(1 <= len(self.wire_shape) <= 8, "invalid rank")
        for n in self.wire_shape:
            check.integer(n, where="dimension", minimum=1)
        size = math.prod(self.wire_shape)
        inline = self.reference_weights_b64
        check.require((inline is None) == bool(self.tensor_slices), "supply one weight source")
        if inline is not None:
            check.require(type(inline) is str and len(inline) <= 65536, "inline weights exceed bound")
            raw = base64.b64decode(inline, validate=True)
            check.require(len(raw) == 4 * size and all(math.isfinite(x) for x, in struct.iter_unpack("<f", raw)),
                          "expected finite little-endian float32 weights")
            digest = bytes_sha256hex(raw)
            check.require(self.weights_sha256 in (None, digest), "inline digest differs")
            object.__setattr__(self, "weights_sha256", digest)
        check.sha256(self.weights_sha256, where="weights")
        for field in ("hessian_ref", "candidate_leaf"):
            ref = getattr(self, field)
            if ref is not None and not isinstance(ref, TensorSliceRef):
                object.__setattr__(self, field, TensorSliceRef.parse(ref))
        if self.max_distortion is not None:
            federated_number(self.max_distortion)
        diag = self.reference_hessian_diag
        check.require(bool(diag) != bool(self.hessian_ref or self.sidecar and self.sidecar.kind == "hessian_diag"),
                      "supply one Hessian")
        if diag:
            check.require(len(diag) <= 8192 and len(diag) in (size, self.wire_shape[-1], self.wire_shape[0])
                          and any(diag), "invalid Hessian")
            for x in diag:
                federated_number(x)
        if self.operation == "parity_verify":
            federated_number(self.params.get("max_rel_delta", .006))
            check.require(sum((self.candidate_leaf is not None, "candidate_leaf_b64" in self.params,
                               bool(self.sidecar and self.sidecar.kind == "candidate_leaf"))) == 1,
                          "supply one parity candidate")


@dataclass(frozen=True)
class LeaseFailure(Record):
    lease_id: str
    worker_id: str
    unit_id: str
    reason: str
    exit_code: int
    retryable: bool


@dataclass(frozen=True)
class LeaseGrant(Record):
    lease_id: str
    worker_id: str
    units: tuple[WorkUnitSpec, ...]
    expires_at: float
    is_hedge: bool = False
    unit_walltime_s: int = 600

    def __post_init__(self):
        super().__post_init__()
        check.require(self.units and len({u.unit_id for u in self.units}) == len(self.units), "invalid batch")


@dataclass(frozen=True)
class LeaseYield(Record):
    lease_id: str
    worker_id: str
    reason: str
    vram_released: bool
    exit_code: int = 75

    def __post_init__(self):
        super().__post_init__()
        check.require(self.exit_code == 75, "invalid yield code")


@dataclass(frozen=True)
class CompletionReceipt(Signed):
    lease_id: str
    worker_id: str
    unit_id: str
    output_sha256: str
    output_bytes: int
    claimed_distortion: float
    bpp: float
    wire_header: dict
    fetch_s: float
    compute_s: float
    upload_s: float
    energy_joules: float
    power_watts_avg: float
    storage_tier: str
    cache_hit: bool
    completed_at: float
    signature_alg: str = HMAC
    signature: str = ""

    def __post_init__(self):
        super().__post_init__()
        finite_rates(self.fetch_s, self.compute_s, self.upload_s, self.energy_joules, self.power_watts_avg)


@dataclass(frozen=True)
class CanaryChallenge(Record):
    challenge_id: str
    worker_id: str
    expires_at: float
    cases: tuple[WorkUnitSpec, ...]


@dataclass(frozen=True)
class CanaryResult(Signed):
    challenge_id: str
    worker_id: str
    cases: dict
    signature_alg: str = HMAC
    signature: str = ""


def envelope(method, path, worker, timestamp, nonce, raw, byte_range=""):
    return dict(method=method, path=path, worker=worker, timestamp=timestamp, nonce=nonce,
                body_sha256=bytes_sha256hex(raw), byte_range=byte_range)


def mint_boinc_offer_id(nbytes: int = 16) -> str:
    return secrets.token_hex(check.integer(nbytes, where="nbytes", minimum=16, maximum=32))
