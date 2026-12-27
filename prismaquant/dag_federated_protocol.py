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


# The v1 worker image omits the PQX modules. Import them only for v2 work.
PROTOCOL_V1 = "pq.federated.v1"
PROTOCOL_V2 = "pq.federated.v2"
EXPERT_ROLE_ORDER = ("w1", "w3", "w2")
WIRE_PLANE_ORDER = ("ext.trellis", "urtq1", "su", "sv")
WIRE_ENDIANNESS = "little"
WIRE_SCALE_DTYPE = "bfloat16"
_TOKEN = re.compile("[0-9a-f]{32,64}")


def negotiate_protocol(offered, *, allow_v1=False):
    """Require an explicit opt-in for the legacy transport."""
    check.require(type(offered) in (list, tuple) and all(type(v) is str for v in offered), "invalid versions")
    if PROTOCOL_V2 in offered:
        return PROTOCOL_V2
    check.require(allow_v1 is True and PROTOCOL_V1 in offered, "no common protocol")
    return PROTOCOL_V1


def dsse_pae(payload_type: str, payload: bytes) -> bytes:
    """DSSE v1 pre-authentication encoding. Lengths count bytes."""
    tag = check.string(payload_type, where="payload_type").encode()
    check.require(type(payload) is bytes, "expected payload bytes")
    return b"DSSEv1 %d %s %d " % (len(tag), tag, len(payload)) + payload


def sign_dsse_ed25519(payload_type, payload, seed):
    return _ed25519_sign(dsse_pae(payload_type, payload), seed).hex()


def verify_dsse_ed25519(payload_type, payload, signature, public):
    return bool(type(signature) is str and re.fullmatch("[0-9a-f]{128}", signature)
                and _ed25519_verify(dsse_pae(payload_type, payload), bytes.fromhex(signature), public))


def _rate(value):
    from .urtq_names import parse_urtq_format_name, urtq_rate

    return parse_urtq_format_name(value) if type(value) is str else urtq_rate(value).k


def validate_rate_menu(menu):
    """Keep roster order. Map canonical URTQ1 names to exact numeric rates."""
    from .urtq_names import RATES

    check.require(type(menu) in (tuple, list) and 0 < len(menu) <= len(RATES), "invalid rate menu")
    rates = tuple(map(_rate, menu))
    check.require(len(set(rates)) == len(rates), "duplicate rate")
    return rates


def output_bytes(k, n, rate):
    """Byte size of one projection. The routed expert has two K×N and one N×K."""
    from .urtq_spec import urtq_linear_bytes

    return urtq_linear_bytes(k, n, _rate(rate)).disk_bytes


def expert_rate_bytes(k, n, rate_menu):
    from .urtq_names import format_urtq_name

    return {format_urtq_name(r): len(EXPERT_ROLE_ORDER) * output_bytes(k, n, r) for r in validate_rate_menu(rate_menu)}


def mint_boinc_offer_id(nbytes: int = 16) -> str:
    return secrets.token_hex(check.integer(nbytes, where="nbytes", minimum=16, maximum=32))


def upload_consumption_key(upload_token_id: str, rate_label: str) -> tuple[str, str]:
    """The controller must consume each (upload token, rate) pair exactly once."""
    check.string(upload_token_id, where="upload_token_id", pattern=_TOKEN)
    _rate(check.string(rate_label, where="rate_label"))
    return upload_token_id, rate_label


def worker_key_id_from_public_key(public_key: bytes) -> str:
    check.require(type(public_key) is bytes and len(public_key) == 32, "invalid Ed25519 public key length")
    return "wk-" + bytes_sha256hex(public_key)[:32]


class TrustClass(StrEnum):
    TRUSTED_FLEET = "TRUSTED_FLEET"
    TRUSTED_REMOTE_FLEET = "TRUSTED_REMOTE_FLEET"
    PUBLIC_VOLUNTEER = "PUBLIC_VOLUNTEER"


class LeaseTransition(StrEnum):
    GRANT = "GRANT"
    RENEW = "RENEW"
    REVOKE = "REVOKE"
    EXPIRE = "EXPIRE"
    SUPERSEDE = "SUPERSEDE"


class OfferExpiryAction(StrEnum):
    REISSUE = "REISSUE"
    TRUSTED_FALLBACK = "TRUSTED_FALLBACK"


class GramPacking(StrEnum):
    NONE = "NONE"
    FP32_UPPER_TRI_PACKED = "FP32_UPPER_TRI_PACKED"
    FP32_FULL = "FP32_FULL"


class InputRole(StrEnum):
    WEIGHT_W1 = "WEIGHT_W1"
    WEIGHT_W3 = "WEIGHT_W3"
    WEIGHT_W2 = "WEIGHT_W2"
    GRAM_H13 = "GRAM_H13"
    GRAM_H2 = "GRAM_H2"
    PRIOR_H13 = "PRIOR_H13"
    PRIOR_H2 = "PRIOR_H2"

    def require_packing(self, packing):
        check.require(self.startswith("WEIGHT_") == (packing == GramPacking.NONE), "invalid Gram packing")


_REQUIRED_INPUTS = frozenset(InputRole) - {InputRole.PRIOR_H13, InputRole.PRIOR_H2}


def _require_input_roles(entries):
    roles = {entry.role for entry in entries}
    check.require(len(roles) == len(entries) and _REQUIRED_INPUTS <= roles, "duplicate or missing input role")


_HF_NAMESPACE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9_-]{0,94}[A-Za-z0-9])?")
_HF_MODEL = re.compile(r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,94}[A-Za-z0-9_])?")
# The registry must also verify public visibility and redistribution rights at the pinned commit.
_OPEN_LICENSES = frozenset(("apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc0-1.0", "cc-by-4.0",
                            "cc-by-sa-4.0", "mpl-2.0", "isc", "unlicense"))


def _hf_repo(repo):
    namespace, _, model = repo.partition("/")
    check.require(_HF_NAMESPACE.fullmatch(namespace) and _HF_MODEL.fullmatch(model)
                  and ".." not in repo and "--" not in repo and not repo.endswith(".git"), "invalid HF repo")


class _Counts(dict):
    """Keep a signed JSON map immutable and compatible with dataclasses.asdict."""

    def _immutable(self, *args, **kwargs):
        raise TypeError("immutable counts")

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _immutable


class _V2(Record):
    """A wire record has all fields, including defaults. Reject ambiguous encodings."""

    @classmethod
    def parse(cls, doc):
        record = super().parse(doc)
        check.require(record.canonical_bytes() == codec.encoded(doc), f"noncanonical {cls.__name__}")
        return record

    def canonical_bytes(self):
        return codec.encoded(asdict(self))

    @property
    def sha256(self):
        return bytes_sha256hex(self.canonical_bytes())

    def __post_init__(self):
        for field in fields(self):
            name, kind, value = field.name, field.type, getattr(self, field.name)
            if name in ("protocol", "payload_type", "evidence_layer", "schema_version", "boinc_app_name",
                        "boinc_result_authority", "signal_name", "yield_exit_code", "forced_stop_signal"):
                check.require(type(value) is kind and value == field.default, f"invalid {name}")
            elif name == "signature":
                check.require(type(value) is str and (not value or re.fullmatch("[0-9a-f]{128}", value)),
                              "invalid signature")
            elif kind == (str | None) and value is None:
                continue
            elif name == "sha256" or name.endswith(("_sha256", "_digest", "_sha256_or_none")):
                check.sha256(value, where=name)
            elif name in ("offer_id", "boinc_offer_id_or_none", "supersedes_offer_id_or_none",
                          "nonce", "upload_token_id"):
                check.string(value, where=name, pattern=_TOKEN)
            elif kind is str or kind == (str | None):
                identifier = (name.endswith(("_id", "_id_or_none")) and name != "repo_id"
                              or name in ("lane", "encoder_contract_version"))
                check.string(value, where=name, pattern=_ID if identifier else None)
                if name == "repo_id" or name.endswith("_hf_repo"):
                    _hf_repo(value)
                elif name == "upstream_open_license":
                    check.require(value.lower() in _OPEN_LICENSES, "unapproved upstream license")
                elif name == "operation":
                    check.require(value in ALLOWED_OPERATIONS and value in ("routed_moe_encode", "routed_expert_quantize"),
                                  "expected routed expert encode")
                elif name == "rate_label":
                    _rate(value)
                elif name == "role":
                    check.require(value in EXPERT_ROLE_ORDER, "invalid expert role")
            elif kind is int:
                check.integer(value, where=name, minimum=-(2**63) if name == "exit_code" else 0)
            elif kind is bool:
                check.require(type(value) is bool, name)
            elif kind is float:
                if type(value) is int:
                    check.integer(value, where=name, minimum=0)
                federated_number(value)
            elif kind in (TrustClass, LeaseTransition, InputRole, GramPacking):
                object.__setattr__(self, name, kind(value))
            elif isinstance(kind, type) and issubclass(kind, _V2):
                if type(value) is not kind:
                    object.__setattr__(self, name, kind.parse(value))
            elif getattr(kind, "__origin__", None) is tuple:
                check.require(type(value) in (list, tuple), name)
                item = kind.__args__[0]
                if name in ("rate_menu", "candidate_rate_menu", "completed_rates"):
                    value = validate_rate_menu(value) if value or name != "completed_rates" else ()
                elif isinstance(item, type) and issubclass(item, _V2):
                    value = [v if type(v) is item else item.parse(v) for v in value]
                object.__setattr__(self, name, tuple(value))
            elif kind is dict:
                object.__setattr__(self, name, _Counts(check.mapping(value, where=name)))
            else:
                check.fail(f"unknown field type for {name}")


@dataclass(frozen=True, kw_only=True)
class _SignedV2(_V2):
    protocol: str = PROTOCOL_V2
    signature: str = ""

    @classmethod
    def parse(cls, doc):
        record = super().parse(doc)
        check.require(record.signature, "missing signature")
        return record

    def payload(self):
        doc = asdict(self)
        del doc["signature"], doc["payload_type"]
        return doc

    def signed(self, seed):
        return replace(self, signature=sign_dsse_ed25519(self.payload_type, codec.encoded(self.payload()), seed))

    def authentic(self, public):
        return verify_dsse_ed25519(self.payload_type, codec.encoded(self.payload()), self.signature, public)


@dataclass(frozen=True)
class WeightFileEntry(_V2):
    filename: str
    byte_size: int
    lfs_sha256: str

    def __post_init__(self):
        super().__post_init__()
        check.absolute_posix_path("/" + self.filename, where="filename")
        check.require(self.filename.endswith(".safetensors") and self.byte_size, "invalid weight file")


@dataclass(frozen=True)
class SourceWeightIdentity(_V2):
    repo_id: str
    weight_files: tuple[WeightFileEntry, ...]

    def __post_init__(self):
        super().__post_init__()
        files = sorted(self.weight_files, key=lambda f: f.filename)
        check.require(files and len({f.filename for f in files}) == len(files), "invalid weight inventory")
        object.__setattr__(self, "weight_files", tuple(files))

    source_weight_digest = _V2.sha256


@dataclass(frozen=True)
class ComputationIdentity(_V2):
    source_weight_digest: str
    lane: str
    calibration_contract_sha256: str
    encoder_contract_version: str
    numeric_contract_sha256: str
    candidate_rate_menu: tuple[int | float, ...]
    topology_sha256: str
    preprocessing_sha256: str
    ffn_anticluster_permutation_sha256: str | None = None

    computation_digest = _V2.sha256


@dataclass(frozen=True)
class ReleaseIdentity(_V2):
    computation_digest: str
    target_bpp: float
    platform_constraints: tuple[str, ...]
    assignment_policy_sha256: str
    serving_contract_sha256: str
    export_policy_sha256: str

    def __post_init__(self):
        super().__post_init__()
        check.require(self.target_bpp > 0 and float(self.target_bpp) == self.target_bpp, "target_bpp")
        object.__setattr__(self, "target_bpp", float(self.target_bpp))
        platforms = sorted(check.string(p, where="platform", pattern=_ID) for p in self.platform_constraints)
        check.require(len(set(platforms)) == len(platforms), "duplicate platform")
        object.__setattr__(self, "platform_constraints", tuple(platforms))

    release_digest = _V2.sha256


@dataclass(frozen=True)
class PublicCampaignBinding(_V2):
    campaign_id: str
    source_weight_digest: str
    public_source_hf_repo: str
    source_commit_sha: str
    public_target_hf_repo: str
    upstream_open_license: str
    campaign_leader_id: str
    publisher_hf_namespace: str

    def __post_init__(self):
        super().__post_init__()
        check.require(re.fullmatch("[0-9a-f]{40}", self.source_commit_sha), "immutable HF commit required")
        check.require(self.public_target_hf_repo.split("/")[0] == self.publisher_hf_namespace, "wrong publisher")


@dataclass(frozen=True)
class CampaignPublisherSpec(_V2):
    licensor_name: str
    campaign_leader_id: str
    public_target_hf_repo: str
    upstream_open_license: str
    hf_namespace: str

    def __post_init__(self):
        super().__post_init__()
        check.require(self.public_target_hf_repo.split("/")[0] == self.hf_namespace, "wrong publisher")

    def bind(self, campaign_id, source: SourceWeightIdentity, source_commit_sha):
        return PublicCampaignBinding(campaign_id, source.source_weight_digest, source.repo_id, source_commit_sha,
                                     self.public_target_hf_repo, self.upstream_open_license,
                                     self.campaign_leader_id, self.hf_namespace)


@dataclass(frozen=True)
class WorkerIdentity(_V2):
    worker_key_id: str
    trust_class: TrustClass
    qualified_ops: tuple[str, ...]

    def __post_init__(self):
        super().__post_init__()
        ops = self.qualified_ops
        check.require(all(type(op) is str and op in ALLOWED_OPERATIONS for op in ops)
                      and len(set(ops)) == len(ops), "invalid qualification")

    def after_canary(self, qualified_ops, *, trust_class=None):
        check.require(trust_class is None or trust_class == self.trust_class, "canaries cannot change trust")
        return replace(self, qualified_ops=qualified_ops)


@dataclass(frozen=True)
class SoftwareProvenanceRef(_V2):
    image_or_wheel_sha256: str
    cosign_oidc_issuer: str
    cosign_oidc_identity: str
    slsa_v1_1_dsse_sha256: str
    tuf_metadata_version: int
    min_client_version: str

    def __post_init__(self):
        super().__post_init__()
        _protocol_sources(None, self.cosign_oidc_issuer)
        check.require(self.cosign_oidc_issuer.startswith("https://") and "?" not in self.cosign_oidc_issuer,
                      "invalid OIDC issuer")
        check.require(self.tuf_metadata_version and re.fullmatch(r"[0-9]+(?:\.[0-9]+){2}", self.min_client_version),
                      "invalid TUF version pin")


@dataclass(frozen=True)
class HardwareCapabilityRecord(_V2):
    os: str
    cpu_arch: str
    gpu_isa: str
    runtime_ver: str
    driver_ver: str
    image_or_wheel_sha256: str
    numerical_class: str
    shape_bounds: tuple[int, int]
    rate_menu: tuple[int | float, ...]
    vram_gib: float
    uma_flag: bool
    encoding: bool
    verification: bool
    serving: bool
    host_spill_gib: float

    def __post_init__(self):
        super().__post_init__()
        check.require(len(self.shape_bounds) == 2 and self.vram_gib > 0, "invalid device bounds")
        output_bytes(*self.shape_bounds, self.rate_menu[0])
        check.require(not self.uma_flag or self.host_spill_gib == 0, "UMA cannot spill to host RAM")

    @property
    def capability_key(self):
        return (self.os, self.cpu_arch, self.gpu_isa, self.runtime_ver, self.driver_ver, self.image_or_wheel_sha256,
                self.numerical_class, self.shape_bounds, self.rate_menu, self.vram_gib, self.uma_flag)


@dataclass(frozen=True, slots=True)
class InputSliceEntry(_V2):
    """The sha256 slot holds the digest of the inclusive byte range."""

    role: InputRole
    source_uri_or_relpath: str
    byte_start: int
    byte_end: int
    byte_size: int
    sha256: str = dataclass_field()
    gram_packing: GramPacking

    def __post_init__(self):
        _V2.__post_init__(self)
        check.require(self.byte_size == self.byte_end - self.byte_start + 1 > 0, "invalid input range")
        self.role.require_packing(self.gram_packing)


@dataclass(frozen=True)
class ComputeInputManifestV2(_V2):
    cell_id: str
    source_weight_digest: str
    entries: tuple[InputSliceEntry, ...]

    def __post_init__(self):
        super().__post_init__()
        _require_input_roles(self.entries)
        object.__setattr__(self, "entries", tuple(sorted(self.entries, key=lambda e: e.role.value)))

    def require_for(self, manifest):
        check.require(self.cell_id == manifest.cell_id
                      and self.source_weight_digest == manifest.binding.source_weight_digest
                      and self.sha256 == manifest.input_manifest_sha256, "wrong compute inputs")


@dataclass(frozen=True)
class WorkManifestV2(_SignedV2):
    """One w1, w3, w2 expert. The input manifest pins the weight ranges and Gram sidecars."""

    binding: PublicCampaignBinding
    computation: ComputationIdentity
    software: SoftwareProvenanceRef
    cell_id: str
    operation: str
    k: int
    n: int
    input_manifest_sha256: str
    payload_type: str = "application/vnd.prismaquant.work-manifest.v2+json"

    def __post_init__(self):
        super().__post_init__()
        check.require(self.binding.source_weight_digest == self.computation.source_weight_digest, "wrong source")
        check.require(self.computation.lane == "pqx", "expected PQX lane")
        check.integer(self.output_bytes, where="output_bytes", minimum=1)

    @property
    def expected_rate_bytes_map(self):
        return expert_rate_bytes(self.k, self.n, self.computation.candidate_rate_menu)

    @property
    def output_bytes(self):
        return sum(self.expected_rate_bytes_map.values())


@dataclass(frozen=True)
class BoincWorkOfferRef(_SignedV2):
    """Only a controller lease authorizes work.

    No BOINC result can change the volunteer failure count k, a lease or a winning cell.
    """

    boinc_project_url: str
    boinc_wu_name: str
    boinc_result_name: str
    offer_id: str
    campaign_id: str
    cell_id: str
    manifest_sha256: str
    offer_issued_utc_s: int
    offer_expires_utc_s: int
    offer_generation: int
    supersedes_offer_id_or_none: str | None
    boinc_result_authority: str = "ADVISORY_ONLY"
    boinc_app_name: str = "pq_routed_encode"
    min_quorum: int = 1
    target_nresults: int = 1
    max_total_results: int = 1
    max_success_results: int = 1
    max_error_results: int = 1
    payload_type: str = "application/vnd.prismaquant.boinc-offer.v2+json"

    def __post_init__(self):
        super().__post_init__()
        _protocol_sources(None, self.boinc_project_url)
        url = urlsplit(self.boinc_project_url)
        check.require(url.scheme == "https" and not url.query, "invalid BOINC project URL")
        check.require(self.boinc_wu_name == "pq_" + self.offer_id
                      and self.boinc_result_name == self.boinc_wu_name + "_0", "invalid BOINC name")
        check.require(0 < self.offer_issued_utc_s < self.offer_expires_utc_s, "invalid offer interval")
        previous = self.supersedes_offer_id_or_none
        check.require(self.offer_generation >= 1 and (self.offer_generation == 1) == (previous is None)
                      and previous != self.offer_id, "invalid offer generation")
        check.require(self.min_quorum == self.target_nresults == self.max_total_results ==
                      self.max_success_results == self.max_error_results == 1, "BOINC may issue only one result")


def resolve_expired_boinc_offer(offer: BoincWorkOfferRef, *, controller_utc_s: int,
                                max_offer_generations: int) -> OfferExpiryAction:
    """An expired offer never increments the volunteer failure count k."""
    check.integer(controller_utc_s, where="controller_utc_s", minimum=offer.offer_expires_utc_s)
    check.integer(max_offer_generations, where="max_offer_generations", minimum=1)
    if offer.offer_generation < max_offer_generations:
        return OfferExpiryAction.REISSUE
    return OfferExpiryAction.TRUSTED_FALLBACK


def _require_offer(offer, offer_id, manifest, controller_key):
    check.require(type(offer) is BoincWorkOfferRef and offer.offer_id == offer_id
                  and offer.campaign_id == manifest.binding.campaign_id and offer.cell_id == manifest.cell_id
                  and offer.manifest_sha256 == manifest.sha256 and offer.authentic(controller_key),
                  "invalid BOINC offer")


class _WorkerSignedV2(_SignedV2):
    def authentic(self, public):
        return super().authentic(public) and self.worker_key_id == worker_key_id_from_public_key(public)


@dataclass(frozen=True)
class VolunteerCampaignConsent(_WorkerSignedV2):
    worker_key_id: str
    campaign_id: str
    campaign_leader_id: str
    public_source_hf_repo: str
    public_target_hf_repo: str
    upstream_open_license: str
    accepted_utc_s: int
    max_gpu_temp_c: int
    max_power_watts: int
    payload_type: str = "application/vnd.prismaquant.campaign-consent.v2+json"

    def __post_init__(self):
        super().__post_init__()
        check.require(self.accepted_utc_s and self.max_gpu_temp_c and self.max_power_watts, "missing consent limit")

    def covers(self, binding: PublicCampaignBinding, worker_key_id, public):
        return (self.worker_key_id == worker_key_id and self.campaign_id == binding.campaign_id
                and self.campaign_leader_id == binding.campaign_leader_id
                and self.public_source_hf_repo == binding.public_source_hf_repo
                and self.public_target_hf_repo == binding.public_target_hf_repo
                and self.upstream_open_license == binding.upstream_open_license and self.authentic(public))


@dataclass(frozen=True)
class SupervisorStartRequest(_WorkerSignedV2):
    offer_id: str
    manifest_sha256: str
    worker_key_id: str
    consent_sha256: str
    capability_sha256: str
    requested_utc_s: int
    nonce: str
    payload_type: str = "application/vnd.prismaquant.supervisor-start.v2+json"

    def __post_init__(self):
        super().__post_init__()
        check.require(self.requested_utc_s > 0, "missing start time")

    def require_valid_start(self, offer, manifest, consent, capability, worker_public_key, controller_public_key):
        """The controller checks the offer deadline against its own clock at grant time."""
        check.require(type(manifest) is WorkManifestV2 and self.manifest_sha256 == manifest.sha256
                      and manifest.authentic(controller_public_key), "invalid start manifest")
        _require_offer(offer, self.offer_id, manifest, controller_public_key)
        check.require(type(consent) is VolunteerCampaignConsent and consent.sha256 == self.consent_sha256
                      and consent.covers(manifest.binding, self.worker_key_id, worker_public_key)
                      and type(capability) is HardwareCapabilityRecord and capability.sha256 == self.capability_sha256
                      and self.authentic(worker_public_key), "invalid supervisor start")


@dataclass(frozen=True)
class LeaseTransitionRecord(_SignedV2):
    campaign_id: str
    cell_id: str
    attempt_id: str
    worker_key_id: str
    trust_class: TrustClass
    manifest_sha256: str
    boinc_offer_id_or_none: str | None
    issued_utc_s: int
    expires_utc_s: int
    upload_token_id: str
    expected_rate_bytes_map: dict
    transition: LeaseTransition = LeaseTransition.GRANT
    transition_seq: int = 0
    prev_lease_sha256_or_none: str | None = None
    binding_mode: str = "DIRECT"
    payload_type: str = "application/vnd.prismaquant.lease-transition.v2+json"

    def __post_init__(self):
        super().__post_init__()
        mode = "LATE_ON_SUPERVISOR_START" if self.boinc_offer_id_or_none else "DIRECT"
        check.require(self.binding_mode == mode, "invalid lease binding mode")
        grant = self.transition == LeaseTransition.GRANT
        check.require((self.transition_seq == 0) == grant == (self.prev_lease_sha256_or_none is None),
                      "invalid lease sequence or predecessor")
        check.require(0 < self.issued_utc_s < self.expires_utc_s, "invalid lease interval")
        check.require(self.expected_rate_bytes_map, "missing rate budgets")
        for label, size in self.expected_rate_bytes_map.items():
            _rate(check.string(label, where="rate_label"))
            check.integer(size, where="rate bytes", minimum=1)

    def require_authorized(self, manifest: WorkManifestV2, worker: WorkerIdentity, controller_key, *,
                           controller_utc_s, offer=None, consent=None, worker_public_key=None):
        """Check the current ledger entry against pinned keys and the controller clock."""
        check.integer(controller_utc_s, where="controller_utc_s", minimum=1)
        check.require(self.transition in (LeaseTransition.GRANT, LeaseTransition.RENEW)
                      and self.issued_utc_s <= controller_utc_s < self.expires_utc_s, "inactive lease")
        check.require(self.authentic(controller_key) and manifest.authentic(controller_key), "controller signature")
        check.require(self.manifest_sha256 == manifest.sha256 and self.campaign_id == manifest.binding.campaign_id
                      and self.cell_id == manifest.cell_id
                      and self.expected_rate_bytes_map == manifest.expected_rate_bytes_map,
                      "lease differs from manifest")
        check.require(self.worker_key_id == worker.worker_key_id and self.trust_class == worker.trust_class
                      and manifest.operation in worker.qualified_ops, "wrong worker or operation")
        if self.boinc_offer_id_or_none is not None or offer is not None:
            _require_offer(offer, self.boinc_offer_id_or_none, manifest, controller_key)
            if self.transition == LeaseTransition.GRANT:
                check.require(offer.offer_issued_utc_s <= self.issued_utc_s < offer.offer_expires_utc_s,
                              "grant outside offer interval")
        if worker.trust_class == TrustClass.PUBLIC_VOLUNTEER:
            check.require(type(consent) is VolunteerCampaignConsent and consent.accepted_utc_s <= controller_utc_s
                          and consent.covers(manifest.binding, worker.worker_key_id, worker_public_key),
                          "missing or invalid consent")


@dataclass(frozen=True)
class ControllerSignedLeaseGrant(LeaseTransitionRecord):
    def __post_init__(self):
        super().__post_init__()
        check.require(self.transition == LeaseTransition.GRANT, "expected GRANT")


@dataclass(frozen=True)
class _LeaseReport(_WorkerSignedV2):
    worker_key_id: str
    lease_sha256: str
    attempt_id: str
    reason: str

    def require_for(self, lease: LeaseTransitionRecord, worker_public_key):
        check.require(self.worker_key_id == lease.worker_key_id and self.lease_sha256 == lease.sha256
                      and self.attempt_id == lease.attempt_id and self.authentic(worker_public_key),
                      "invalid worker lease report")


@dataclass(frozen=True)
class LeaseYieldReport(_LeaseReport):
    request_monotonic_s: float
    exit_monotonic_s: float
    vram_released_monotonic_s: float
    completed_rates: tuple[int | float, ...] = ()
    exit_code: int = 75
    payload_type: str = "application/vnd.prismaquant.lease-yield.v2+json"

    def __post_init__(self):
        super().__post_init__()
        check.require(self.exit_code == 75 and
                      self.request_monotonic_s <= self.exit_monotonic_s <= self.vram_released_monotonic_s,
                      "invalid yield")


@dataclass(frozen=True)
class LeaseFailureReportV2(_LeaseReport):
    exit_code: int
    reported_monotonic_s: float
    payload_type: str = "application/vnd.prismaquant.lease-failure.v2+json"

    def __post_init__(self):
        super().__post_init__()
        check.require(self.exit_code not in (0, 75), "success and yield are not failures")


@dataclass(frozen=True)
class RoleUploadEntry(_V2):
    role: str
    leaf_id: str
    byte_size: int
    wire_sha256: str
    guard_rejected: bool

    def __post_init__(self):
        super().__post_init__()
        check.require(self.byte_size > 0, "all roles require wire bytes, including guard rejections")


@dataclass(frozen=True)
class UploadReceiptMeta(_V2):
    """One expert at one rate. The wire digest covers all three roles in order."""

    rate_label: str
    byte_size: int
    wire_sha256: str
    roles: tuple[RoleUploadEntry, RoleUploadEntry, RoleUploadEntry]

    def __post_init__(self):
        super().__post_init__()
        check.require(tuple(r.role for r in self.roles) == EXPERT_ROLE_ORDER, "invalid expert role order")
        check.require(len({r.leaf_id for r in self.roles}) == len(self.roles), "duplicate leaf")
        check.require(sum(r.byte_size for r in self.roles) == self.byte_size, "wrong expert byte count")

    @property
    def any_guard_rejected(self):
        return any(r.guard_rejected for r in self.roles)

    def require_budget(self, expected_rate_bytes_map):
        check.require(expected_rate_bytes_map.get(self.rate_label) == self.byte_size, "unexpected upload size or rate")


@dataclass(frozen=True)
class WorkerClaimEnvelope(_WorkerSignedV2):
    worker_key_id: str
    lease_sha256: str
    worker_reported_runtime: SoftwareProvenanceRef
    upload: UploadReceiptMeta
    evidence_layer: str = "claimed_by_worker"
    payload_type: str = "application/vnd.prismaquant.worker-claim.v2+json"

    def require_for(self, lease: LeaseTransitionRecord, manifest: WorkManifestV2, worker_public_key):
        """Check the claim against the authorized lease. The server still verifies the bytes."""
        check.require(self.worker_key_id == lease.worker_key_id and self.lease_sha256 == lease.sha256
                      and lease.manifest_sha256 == manifest.sha256 and self.worker_reported_runtime == manifest.software
                      and self.authentic(worker_public_key), "invalid worker claim")
        self.upload.require_budget(lease.expected_rate_bytes_map)


_TRUSTED_MODES = ("MODE_A_TRUSTED_REENCODE", "TRUSTED_FALLBACK_ENCODE")


@dataclass(frozen=True)
class ServerVerifiedReceipt(_SignedV2):
    """The verifier signs one leaf. Its wire digest can change on a trusted re-encode.

    Use leaf_id for CandidateCellRecord.leaf and MerkleLeafInput.cell_id.
    """

    worker_claim_sha256: str | None
    manifest_sha256: str
    cell_id: str
    leaf_id: str
    role: str
    verified_utc_s: int
    rate_label: str
    wire_sha256: str
    full_gram_distortion: float
    fp64_row_collapse_guard_passed: bool
    verification_mode: str
    trusted_producer_runtime: SoftwareProvenanceRef
    evidence_layer: str = "verified_by_server"
    payload_type: str = "application/vnd.prismaquant.server-verified.v2+json"

    def __post_init__(self):
        super().__post_init__()
        check.require(self.verified_utc_s and self.verification_mode in ("CANDIDATE", *_TRUSTED_MODES),
                      "invalid verification time or mode")
        check.require(self.worker_claim_sha256 is not None or self.verification_mode == "TRUSTED_FALLBACK_ENCODE",
                      "missing worker claim")


def shipcard_eligible(receipt, verifier_public_key, *, manifest_sha256, cell_id, leaf_id, role,
                      rate_label, wire_sha256):
    """Check the pinned verifier key and the exact trusted leaf selection."""
    return (type(receipt) is ServerVerifiedReceipt and receipt.verification_mode in _TRUSTED_MODES
            and receipt.fp64_row_collapse_guard_passed and receipt.manifest_sha256 == manifest_sha256
            and receipt.cell_id == cell_id and receipt.leaf_id == leaf_id and receipt.role == role
            and receipt.rate_label == rate_label and receipt.wire_sha256 == wire_sha256
            and receipt.authentic(verifier_public_key))


@dataclass(frozen=True)
class SandboxInputFile(_V2):
    local_path: str
    expected_sha256: str
    role: InputRole
    gram_packing: GramPacking

    def __post_init__(self):
        super().__post_init__()
        check.absolute_posix_path(self.local_path, where="local_path")
        self.role.require_packing(self.gram_packing)


@dataclass(frozen=True)
class ChildCancellationPolicy(_V2):
    signal_name: str = "SIGTERM"
    grace_period_s: int = 10
    yield_exit_code: int = 75
    forced_stop_signal: str = "SIGKILL"

    def __post_init__(self):
        super().__post_init__()
        check.require(self.grace_period_s >= 1, "missing cancellation grace period")


@dataclass(frozen=True)
class SandboxChildRequest(_V2):
    operation: str
    input_files: tuple[SandboxInputFile, ...]
    output_dir: str
    gpu_device_num: int
    deadline_monotonic_s: float
    k: int
    n: int
    rate_menu: tuple[int | float, ...]
    numeric_contract_sha256: str
    encoder_contract_version: str
    cancellation: ChildCancellationPolicy

    def __post_init__(self):
        super().__post_init__()
        check.absolute_posix_path(self.output_dir, where="output_dir")
        _require_input_roles(self.input_files)
        paths = {f.local_path for f in self.input_files}
        check.require(len(paths) == len(self.input_files)
                      and all(p != self.output_dir and not p.startswith(self.output_dir + "/") for p in paths),
                      "invalid input files")
        check.require(self.deadline_monotonic_s > 0, "missing deadline")
        expert_rate_bytes(self.k, self.n, self.rate_menu)


@dataclass(frozen=True)
class SandboxChildResult(_V2):
    """One upload per completed rate. The child cannot select a path for the supervisor."""

    upload: UploadReceiptMeta

    def output_path(self, request: SandboxChildRequest):
        self.upload.require_budget(expert_rate_bytes(request.k, request.n, request.rate_menu))
        return f"{request.output_dir}/{self.upload.rate_label}.bin"


@dataclass(frozen=True)
class PublicCampaignStatusSnapshot(_SignedV2):
    campaign_id: str
    as_of_utc_s: int
    freshness_sla_s: int
    completed_cells: int
    verified_cells: int
    reencoded_cells: int
    total_cells: int
    eta_low_s: int
    eta_high_s: int
    active_hardware_class_counts: dict
    schema_version: str = "pq.public-campaign-status.v2"
    payload_type: str = "application/vnd.prismaquant.public-campaign-status.v2+json"

    def __post_init__(self):
        super().__post_init__()
        check.require("." not in self.campaign_id and self.as_of_utc_s and self.freshness_sla_s, "invalid public status")
        check.require(self.reencoded_cells <= self.verified_cells <= self.completed_cells <= self.total_cells
                      and self.eta_low_s <= self.eta_high_s, "inconsistent campaign progress")
        for isa, count in self.active_hardware_class_counts.items():
            check.string(isa, where="hardware class", pattern=re.compile(r"(?:sm_[0-9]{2,3}|gfx[0-9]{3,4})[a-z]?"))
            check.integer(count, where="hardware count", minimum=0)
