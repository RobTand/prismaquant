"""Offline BOINC release verification for the federated DSSE profile of TUF.

Keep the last accepted root in trusted storage. It sets the minimum targets version.
If targets advance independently, also persist and enforce the last accepted targets version.
Verify each update before installation. Only the offline host runs crypt_prog.
"""
from collections.abc import Sequence
from dataclasses import InitVar, asdict, dataclass, field
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory

from . import dag_federated_protocol as wire
from .dag_federated_protocol import SoftwareProvenanceRef, check, codec
from .digests import bytes_sha256hex
from .wire_producer_contract import ReleaseSigningPolicy

LAUNCHER = "pq_routed_encode-x86_64-linux-static"


def verify_software_provenance(ref: SoftwareProvenanceRef, *, trusted_policy: ReleaseSigningPolicy,
                               observed_image_digest: str, client_version: str) -> None:
    """Compare the v2 claim to verified Cosign and TUF pins and the local artifact."""
    from packaging.version import Version

    policy = trusted_policy
    check.require(type(ref) is SoftwareProvenanceRef and type(policy) is ReleaseSigningPolicy,
                  "expected release policy and provenance")
    check.require((ref.cosign_oidc_issuer, ref.cosign_oidc_identity)
                  == (policy.cosign_oidc_issuer, policy.cosign_oidc_identity), "Cosign OIDC identity mismatch")
    check.require(ref.slsa_v1_1_dsse_sha256 == policy.slsa_v1_1_dsse_sha256, "SLSA DSSE digest mismatch")
    observed = check.string(observed_image_digest, where="observed digest").removeprefix("sha256:")
    check.require(observed == ref.image_or_wheel_sha256 == policy.image_or_wheel_sha256, "artifact digest mismatch")
    check.integer(policy.min_tuf_metadata_version, where="minimum TUF version", minimum=1)
    check.require(ref.tuf_metadata_version >= policy.min_tuf_metadata_version, "TUF rollback")
    minimum = Version(check.string(policy.min_client_version, where="minimum client version"))
    client = Version(check.string(client_version, where="client version"))
    check.require(client >= Version(ref.min_client_version) >= minimum, "minimum client version")


@dataclass(frozen=True)
class TufSignature(wire._V2):
    public_key: str
    signature: str


@dataclass(frozen=True, kw_only=True)
class _Metadata(wire._V2):
    version: int
    expires_utc_s: int
    signatures: tuple[TufSignature, ...] = ()

    def __post_init__(self):
        super().__post_init__()
        check.require(self.version and self.expires_utc_s, "invalid TUF version or expiry")

    def signed_bytes(self):
        doc = asdict(self)
        del doc["signatures"]
        return codec.encoded(doc)

    def signers(self, allowed):
        payload, seen = self.signed_bytes(), set()
        for entry in self.signatures:
            key = entry.public_key
            check.require(key in allowed and key not in seen, "unknown or duplicate TUF signer")
            check.require(wire.verify_dsse_ed25519(self.payload_type, payload, entry.signature, bytes.fromhex(key)),
                          "invalid TUF signature")
            seen.add(key)
        return seen


@dataclass(frozen=True, kw_only=True)
class TufRootMetadata(_Metadata):
    payload_type = "application/vnd.prismaquant.tuf-root.v1+json"
    threshold: int
    root_keys: tuple[str, ...]
    targets_key: str
    snapshot_key: str
    timestamp_key: str
    targets_version: int

    @property
    def roles(self):
        return (self.root_keys, (self.targets_key,), (self.snapshot_key,), (self.timestamp_key,))

    def __post_init__(self):
        super().__post_init__()
        check.require(2 <= self.threshold <= len(self.root_keys) and self.targets_version, "invalid root threshold")
        keys = (*self.root_keys, self.targets_key, self.snapshot_key, self.timestamp_key)
        for key in keys:
            check.string(key, where="role public key", pattern=re.compile("[0-9a-f]{64}"))
            wire.check_ed25519_public_key(bytes.fromhex(key))
        check.require(len(set(keys)) == len(keys), "duplicate TUF role key")


@dataclass(frozen=True)
class TufTarget(wire._V2):
    logical_name: str
    artifact_sha256: str
    byte_size: int
    cosign_oidc_issuer: str
    cosign_oidc_identity: str
    slsa_v1_1_dsse_sha256: str
    min_client_version: str

    def __post_init__(self):
        super().__post_init__()
        check.require(self.byte_size and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*(?:@sha256:[0-9a-f]{64})?",
                                                    self.logical_name), "invalid TUF target")
        if "@" in self.logical_name:
            check.require(self.logical_name.endswith("@sha256:" + self.artifact_sha256), "OCI digest mismatch")

    def provenance(self, version):
        return SoftwareProvenanceRef(self.artifact_sha256, self.cosign_oidc_issuer, self.cosign_oidc_identity,
                                     self.slsa_v1_1_dsse_sha256, version, self.min_client_version)

    def policy(self, version):
        return ReleaseSigningPolicy(self.cosign_oidc_issuer, self.cosign_oidc_identity, self.slsa_v1_1_dsse_sha256,
                                    self.artifact_sha256, version, self.min_client_version)

    def verify_attestation(self, data: bytes, sigstore_bundle: bytes, *, trusted_root: Path) -> None:
        """Verify the release handoff against local Sigstore roots and the signed target."""
        check.require(type(data) is bytes and len(data) == self.byte_size
                      and bytes_sha256hex(data) == self.artifact_sha256, "artifact bytes mismatch")
        check.require(type(sigstore_bundle) is bytes, "expected Sigstore bundle bytes")
        bundle = check.mapping(wire.loads(sigstore_bundle), where="Sigstore bundle")
        envelope = check.mapping(bundle.get("dsseEnvelope"), where="DSSE envelope")
        check.require(codec.sha256(envelope) == self.slsa_v1_1_dsse_sha256, "SLSA DSSE digest mismatch")
        with TemporaryDirectory() as tmp:
            artifact, proof = Path(tmp) / "artifact", Path(tmp) / "sigstore.json"
            artifact.write_bytes(data)
            proof.write_bytes(sigstore_bundle)
            result = subprocess.run(["cosign", "verify-blob-attestation", "--type", "slsaprovenance1",
                                     "--trusted-root", trusted_root, "--bundle", proof,
                                     "--certificate-identity", self.cosign_oidc_identity,
                                     "--certificate-oidc-issuer", self.cosign_oidc_issuer, artifact], timeout=30)
            check.require(result.returncode == 0, "Cosign rejected the release attestation")


@dataclass(frozen=True, kw_only=True)
class TufTargetsMetadata(_Metadata):
    payload_type = "application/vnd.prismaquant.tuf-targets.v1+json"
    targets: tuple[TufTarget, ...]
    bundle_sha256s: tuple[str, ...]

    @property
    def by_name(self):
        return {target.logical_name: target for target in self.targets}

    def __post_init__(self):
        super().__post_init__()
        check.require(self.targets and len(self.by_name) == len(self.targets), "missing or duplicate TUF target")
        for target in self.targets:
            target.provenance(self.version)
        for digest in self.bundle_sha256s:
            check.sha256(digest, where="release bundle")
        check.require(self.bundle_sha256s and len(set(self.bundle_sha256s)) == len(self.bundle_sha256s),
                      "missing or duplicate release bundle")


@dataclass(frozen=True)
class _VerifiedTargets:
    metadata: TufTargetsMetadata
    root: TufRootMetadata = field(init=False)
    previous: InitVar[TufRootMetadata]
    updates: InitVar[Sequence[TufRootMetadata]]
    now: InitVar[int]

    def require_live(self, now):
        check.integer(now, where="current time", minimum=0)
        check.require(now < min(self.root.expires_utc_s, self.metadata.expires_utc_s), "expired TUF update")

    def __post_init__(self, previous, updates, now):
        check.require(type(previous) is TufRootMetadata and type(self.metadata) is TufTargetsMetadata,
                      "invalid TUF metadata")
        check.require(isinstance(updates, Sequence) and not isinstance(updates, (str, bytes, bytearray)),
                      "expected TUF root sequence")
        for root in updates:
            check.require(type(root) is TufRootMetadata and root.version == previous.version + 1
                          and root.targets_version >= previous.targets_version, "TUF rollback or gap")
            roles = [set(old).union(new) for old, new in zip(previous.roles, root.roles, strict=True)]
            check.require(sum(map(len, roles)) == len(set.union(*roles)), "TUF key changed roles")
            signers = root.signers(roles[0])
            for authority in (previous, root):
                check.require(len(signers.intersection(authority.root_keys)) >= authority.threshold,
                              "TUF root threshold")
            previous = root
        object.__setattr__(self, "root", previous)
        self.require_live(now)
        check.require(self.metadata.version >= self.root.targets_version, "TUF targets rollback")
        check.require(self.metadata.signers({self.root.targets_key}), "missing targets signature")


def verify_tuf_update(previous_root: TufRootMetadata, new_roots: TufRootMetadata | Sequence[TufRootMetadata],
                      targets: TufTargetsMetadata, *, now_utc_s: int) -> _VerifiedTargets:
    """Use an empty sequence on restart. Only the final root and targets must be current."""
    updates = (new_roots,) if type(new_roots) is TufRootMetadata else new_roots
    return _VerifiedTargets(targets, previous_root, updates, now_utc_s)


@dataclass(frozen=True, kw_only=True)
class BoincOfflineReleaseBundle(wire._V2):
    payload_type = "application/vnd.prismaquant.boinc-release.v1+json"
    app_name: str
    app_version: int
    launcher_elf_sha256: str
    launcher_static_verified: bool
    buda_disabled: bool
    offline_code_sign_key_id: str
    offline_ed25519_key_id: str
    boinc_signature_hex: str
    ed25519_signature_hex: str
    tuf_targets_version: int
    software_provenance: SoftwareProvenanceRef

    def __post_init__(self):
        super().__post_init__()
        check.require(re.fullmatch("[0-9a-f]{256}", self.boinc_signature_hex), "invalid BOINC RSA signature")
        check.require(re.fullmatch("[0-9a-f]{128}", self.ed25519_signature_hex), "invalid Ed25519 signature")

    def signed_bytes(self):
        doc = asdict(self)
        del doc["ed25519_signature_hex"]
        return codec.encoded(doc)


def _static_launcher(data):
    # The release builds an x86-64 ET_EXEC. Reject extended or truncated program tables.
    check.require(len(data) >= 64 and data[:7] == b"\x7fELF\x02\x01\x01", "invalid ELF64 launcher")
    kind, cpu, version, entry, offset = struct.unpack_from("<HHIQQ", data, 16)
    size, stride, count = struct.unpack_from("<HHH", data, 52)
    check.require((kind, cpu, version, size, stride) == (2, 62, 1, 64, 56)
                  and 0 < count < 65535 and 64 <= offset <= len(data) - count * stride, "invalid ELF program table")
    executable = False
    for i in range(count):
        tag, flags, start, address, _, length, memory, _ = struct.unpack_from("<II6Q", data, offset + i * stride)
        check.require(tag not in (2, 3), "dynamic ELF (PT_DYNAMIC or PT_INTERP)")
        if tag == 1:
            check.require(start + length <= len(data) and length <= memory, "invalid ELF load segment")
            executable |= bool(flags & 1 and address <= entry < address + length)
    check.require(executable, "missing executable ELF entry point")


def _public_key(key):
    """Accept raw Ed25519 bytes or the canonical BOINC public key file."""
    check.require(type(key) is bytes, "expected public key bytes")
    if len(key) == 32:
        wire.check_ed25519_public_key(key)
    else:
        check.require(re.fullmatch(rb"1024\n(?:[0-9a-f]{64}\n){8}\.\n", key), "invalid crypt_prog public key")
        lines = key.splitlines()
        modulus, exponent = (int(b"".join(lines[i:i + 4]), 16) for i in (1, 5))
        check.require(modulus.bit_length() == 1024 and modulus % 2 and 3 <= exponent < modulus and exponent % 2,
                      "invalid BOINC RSA public key")
    return key


def crypt_prog_signature_hex(output: bytes) -> str:
    """Read the output of crypt_prog -sign on the offline host."""
    check.require(type(output) is bytes and re.fullmatch(rb"(?:[0-9a-f]{64}\n){4}\.\n", output),
                  "invalid crypt_prog signature file")
    return output[:-2].replace(b"\n", b"").decode("ascii")


def _verify_crypt_prog(key, signature, data):
    """Use the stock BOINC verifier only after the TUF SHA-256 and ELF checks."""
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "pq_routed_encode").write_bytes(data)
        (path / "key").write_bytes(key)
        (path / "signature").write_text("".join(signature[i:i+64] + "\n" for i in range(0, 256, 64)) + ".\n")
        result = subprocess.run(["crypt_prog", "-verify", "pq_routed_encode", "signature", "key"],
                                cwd=path, capture_output=True, timeout=30)
        check.require(result.returncode == 0 and result.stdout.strip() == b"signature is valid",
                      "invalid crypt_prog signature")


def verify_boinc_release_bundle(bundle: BoincOfflineReleaseBundle, *, tuf_targets: _VerifiedTargets,
                                trusted_code_sign_keys, forbidden_server_keys, observed_launcher_bytes: bytes,
                                now_utc_s: int) -> None:
    """Use the result of verify_tuf_update and the server, controller and relay public keys."""
    data = observed_launcher_bytes
    check.require(type(data) is bytes, "expected launcher bytes")
    check.require(type(tuf_targets) is _VerifiedTargets and type(bundle) is BoincOfflineReleaseBundle,
                  "verify TUF metadata before the BOINC release")
    tuf_targets.require_live(now_utc_s)
    targets = tuf_targets.metadata
    check.require(bundle.app_name == "pq_routed_encode" and bundle.app_version
                  and bundle.launcher_static_verified and bundle.buda_disabled, "unsafe BOINC application")
    check.require(bundle.tuf_targets_version == targets.version == bundle.software_provenance.tuf_metadata_version,
                  "BOINC targets version mismatch")
    launcher = targets.by_name.get(LAUNCHER)
    check.require(launcher and launcher.artifact_sha256 == bundle.launcher_elf_sha256, "untrusted launcher")
    check.require(len(data) == launcher.byte_size and bytes_sha256hex(data) == launcher.artifact_sha256,
                  "launcher bytes mismatch")
    _static_launcher(data)
    ref = bundle.software_provenance
    runtimes = [t for t in targets.targets if t.artifact_sha256 == ref.image_or_wheel_sha256
                and (t.logical_name.startswith(("pq-worker-cuda@sha256:", "pq-worker-rocm@sha256:"))
                     or t.logical_name.endswith(".whl"))]
    check.require(len(runtimes) == 1, "missing or ambiguous runtime")
    check.require(ref == runtimes[0].provenance(targets.version), "runtime provenance mismatch")
    keys = check.mapping(trusted_code_sign_keys, where="offline signing keys")
    rsa = _public_key(keys.get(bundle.offline_code_sign_key_id))
    ed = _public_key(keys.get(bundle.offline_ed25519_key_id))
    check.require(len(rsa) != 32 and len(ed) == 32, "expected offline BOINC RSA and Ed25519 keys")
    forbidden = check.exact_mapping(forbidden_server_keys, keys=frozenset(("server", "controller", "relay")),
                                    where="online roles")
    online = {_public_key(k) for k in forbidden.values()}
    for key in (rsa, ed):
        check.require(key not in online and all(key.hex() not in role for role in tuf_targets.root.roles),
                      "reused signing key")
    check.require(bundle.sha256 in targets.bundle_sha256s, "BOINC bundle digest mismatch")
    check.require(wire.verify_dsse_ed25519(bundle.payload_type, bundle.signed_bytes(), bundle.ed25519_signature_hex,
                                          ed), "invalid offline Ed25519 signature")
    _verify_crypt_prog(rsa, bundle.boinc_signature_hex, data)
