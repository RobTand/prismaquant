"""Closed JSON records for pull workers. Byte offsets include both endpoints."""

import base64
from dataclasses import asdict, dataclass, fields, replace
from enum import StrEnum
import hmac
import math
import re
import struct
from urllib.parse import urlsplit

from .contract_checks import Contract, strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, bytes_sha512digest

check = Contract()
ROUTED_ONLY_OPERATIONS = frozenset(("routed_moe_encode", "routed_expert_quantize", "routed_expert_cost_eval"))
TIER_A_ONLY_OPERATIONS = frozenset(("dense_linear_encode", "output_head_encode", "embedding_encode",
                                    "parity_verify", "canary_eval"))
ALLOWED_OPERATIONS = ROUTED_ONLY_OPERATIONS | TIER_A_ONLY_OPERATIONS
HMAC = "hmac-sha256"
_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")


class WorkerRefused(PermissionError):
    """The controller refused a credential or worker."""


def worker_name(host):
    check.string(host, where="worker_id", pattern=re.compile(r"fed-[A-Za-z0-9][A-Za-z0-9_.-]{0,120}"))
    check.require(host != "fed-pool", "reserved worker")
    return host


def check_transport(host, secure, allow_insecure_tunnel):
    check.require(secure or host in ("localhost", "127.0.0.1", "::1") or allow_insecure_tunnel is True,
                  "TLS required off loopback")


class CapabilityTier(StrEnum):
    TIER_A_FULL = "TIER_A_FULL"
    TIER_B_ROUTED_ONLY = "TIER_B_ROUTED_ONLY"
    QUARANTINED = "QUARANTINED"


def loads(raw):
    doc = strict_json_loads(raw, duplicate=ValueError, constant=ValueError)
    codec.encoded(doc)  # Also reject overflow such as 1e999.
    return doc


def federated_number(x, *, positive=False):
    check.require(type(x) in (float, int) and math.isfinite(x) and (x > 0 if positive else x >= 0),
                  "invalid measurement")
    return x


def finite_rates(*values):
    """Refuse a measurement whose sums, rates or power fractions could overflow."""
    check.require(all(x == 0 or 1e-60 <= x <= 1e60 for x in values), "invalid measurement")


# RFC 8032 section 5.1. Use extended Edwards coordinates (X, Y, Z, XY/Z).
_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, -1, _P) % _P
_IDENTITY = (0, 1, 1, 0)


def _point(raw):
    check.require(type(raw) is bytes and len(raw) == 32, "invalid Ed25519 point length")
    bits = int.from_bytes(raw, "little")
    sign, y = divmod(bits, 2**255)
    check.require(y < _P, "noncanonical Ed25519 point")
    square = (y*y - 1) * pow(_D*y*y + 1, -1, _P) % _P
    x = pow(square, (_P + 3) // 8, _P)
    if x*x % _P != square:
        x = x * pow(2, (_P - 1) // 4, _P) % _P
    check.require(x*x % _P == square and (x or not sign), "invalid Ed25519 point")
    if x % 2 != sign:
        x = _P - x
    return x, y, 1, x*y % _P


_BASE = _point(b"\x58" + b"\x66" * 31)


def _compress(point):
    x, y, z, _ = point
    inverse = pow(z, -1, _P)
    return (y * inverse % _P | (x * inverse % _P & 1) << 255).to_bytes(32, "little")


def _ed_add(left, right):
    x, y, z, t = left
    u, v, w, s = right
    a, b = (y-x)*(v-u), (y+x)*(v+u)
    c, d = 2*_D*t*s % _P, 2*z*w
    e, f, g, h = b-a, d-c, d+c, b+a
    return e*f % _P, g*h % _P, f*g % _P, e*h % _P


def _multiply(scalar, point=_BASE):
    result = _IDENTITY
    while scalar:
        if scalar & 1:
            result = _ed_add(result, point)
        point = _ed_add(point, point)
        scalar >>= 1
    return result


def _challenge(data):
    return int.from_bytes(bytes_sha512digest(data), "little") % _L


def _private_key(seed):
    check.require(type(seed) is bytes and len(seed) == 32, "invalid Ed25519 seed")
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except ImportError:
        return None
    return Ed25519PrivateKey.from_private_bytes(seed)


def _expand(seed):
    # Python integer operations do not give constant-time signing.
    digest = bytes_sha512digest(seed)
    scalar = int.from_bytes(digest[:32], "little") & (2**254 - 8) | 2**254
    return scalar, digest[32:]


def ed25519_public_key(seed: bytes) -> bytes:
    key = _private_key(seed)
    if key:
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        return key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return _compress(_multiply(_expand(seed)[0]))


def _ed25519_sign(message, seed):
    key = _private_key(seed)
    if key:
        return key.sign(message)
    scalar, prefix = _expand(seed)
    public = _compress(_multiply(scalar))
    nonce = _challenge(prefix + message)
    encoded = _compress(_multiply(nonce))
    s = (nonce + _challenge(encoded + public + message) * scalar) % _L
    return encoded + s.to_bytes(32, "little")


def check_ed25519_public_key(raw: bytes):
    point = _point(raw)
    check.require(point != _IDENTITY and _compress(_multiply(_L, point)) == _compress(_IDENTITY),
                  "invalid Ed25519 public key")
    return point


def _ed25519_verify(message, signature, public):
    if len(signature) != 64:
        return False
    try:
        a, r = check_ed25519_public_key(public), _point(signature[:32])
    except ValueError:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    k = _challenge(signature[:32] + public + message)
    return _compress(_multiply(s)) == _compress(_ed_add(r, _multiply(k, a)))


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


class Record:
    @classmethod
    def parse(cls, doc):
        check.mapping(doc, where=cls.__name__)
        try:
            return cls(**doc)
        except TypeError as exc:
            raise ValueError(f"invalid {cls.__name__}") from exc

    def __post_init__(self):
        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if name in ("node_key", "sidecar_sha256", "output_sha256", "expected_sha256", "challenge_id"):
                check.sha256(value, where=name)
            elif name in ("worker_id", "unit_id", "lease_id", "kind", "arch", "platform"):
                check.string(value, where=name, pattern=_ID)
            elif field.type is str and name != "signature":
                check.string(value, where=name)
            elif field.type is bool:
                check.require(type(value) is bool, name)
            elif field.type is float:
                federated_number(value)
            elif name == "exit_code":
                check.integer(value, where=name, minimum=-255, maximum=255)
            elif field.type is int:
                check.integer(value, where=name, minimum=1)
            elif field.type is CapabilityTier:
                object.__setattr__(self, name, CapabilityTier(value))
            elif getattr(field.type, "__origin__", None) is tuple:
                check.require(type(value) in (list, tuple), name)
                item = field.type.__args__[0]
                if issubclass(item, Record):
                    value = [v if isinstance(v, item) else item.parse(v) for v in value]
                object.__setattr__(self, name, tuple(value))
            elif field.type is dict:
                check.require(type(value) is dict, name)
                codec.encoded(value)
        if hasattr(self, "signature_alg"):
            check.require(self.signature_alg in (HMAC, "ed25519") and type(self.signature) is str, "invalid signature")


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


def _protocol_sources(path, url):
    check.require(path is not None or url is not None, "missing source")
    if path is not None:
        check.absolute_posix_path(path, where="local path")
    if url is not None:
        u = urlsplit(check.string(url, where="url"))
        check.require(u.scheme in ("http", "https") and u.hostname and u.username is None and not u.fragment
                      and u.port != 0 and not set(url) & set(" \\%") and ".." not in u.path.split("/"), "bad URL")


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
