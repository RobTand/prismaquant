"""Image and source pins shared by the wire launcher, encoder and reader."""
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .dag_federated_protocol import SoftwareProvenanceRef


WIRE_GPU_ARCH = {"aarch64-cuda": "sm_121", "x86_64-rocm": "gfx1201", "x86_64-cuda": "sm_86"}
PRODUCER_IMAGE_ENV = "PACT_WIRE_PRODUCER_IMAGE"


def wire_producer_images(planned, environment):
    """Bind the complete producer table and its single serving target to the plan."""
    planned = planned or {}
    environment = environment or {}
    if "producers" not in planned and "producers" not in environment:
        return {}
    images = planned.get("producers")
    if (not isinstance(images, dict) or not images or not images.keys() <= WIRE_GPU_ARCH.keys()
            or images != environment.get("producers")
            or not all(isinstance(ref, str) and re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", ref)
                       for ref in images.values())):
        raise ValueError("wire producers must match the plan and pin each supported platform by repository digest")
    require_wire_serving_image(planned, (environment.get("serving") or {}).get("image"))
    return images


def require_wire_serving_image(planned, image):
    if "producers" in (planned or {}):
        serving = (planned.get("serving") or {}).get("image")
        if not isinstance(serving, str) or not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", serving) or image != serving:
            raise ValueError("wire producers require the pinned serving image in the plan")


def probed_wire_gpu_arch(torch_module) -> str:
    """Measure the visible GPU ISA token without importing the serving package."""
    if getattr(getattr(torch_module, "version", None), "hip", None):
        name = getattr(torch_module.cuda.get_device_properties(0), "gcnArchName", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("ROCm wire producer reports no gcnArchName")
        token = name.strip().split(":", 1)[0]
        if not re.fullmatch(r"gfx[0-9a-z]+", token):
            raise ValueError(f"unexpected ROCm gcnArchName {name!r}")
        return token
    major, minor = torch_module.cuda.get_device_capability(0)
    return f"sm_{major}{minor}"


# Discovery is separate from encoder qualification. A device also needs a qualified kernel.
VOLUNTEER_GPU_ARCH_FAMILIES = {
    "cuda": frozenset("sm_75 sm_80 sm_86 sm_87 sm_89 sm_90 sm_90a sm_100 sm_100a sm_103 sm_103a "
                      "sm_110 sm_110a sm_120 sm_120a sm_121 sm_121a".split()),
    "rocm": frozenset("gfx90a gfx942 gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036 "
                      "gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201".split()),
}

# pqx-ext==0.4.1 ships and enables encoder kernels only for these ISAs.
QUALIFIED_VOLUNTEER_ENCODER_ISAS = {
    "cuda": frozenset(("sm_120", "sm_120a", "sm_121", "sm_121a")),
    "rocm": frozenset(("gfx1100", "gfx1151", "gfx1201")),
}


def validate_volunteer_gpu_isa(isa: str) -> str:
    if type(isa) is not str or not any(isa in family for family in VOLUNTEER_GPU_ARCH_FAMILIES.values()):
        raise ValueError("unsupported volunteer GPU ISA")
    return isa


def validate_volunteer_encoder_isa(isa: str, *, encoding: bool = True) -> str:
    validate_volunteer_gpu_isa(isa)
    if encoding and not any(isa in family for family in QUALIFIED_VOLUNTEER_ENCODER_ISAS.values()):
        raise ValueError("volunteer GPU ISA lacks a qualified pqx-ext encoder kernel")
    return isa


@dataclass(frozen=True)
class ReleaseSigningPolicy:
    """Use independent pins from the verified release, never from the worker claim."""

    cosign_oidc_issuer: str
    cosign_oidc_identity: str
    slsa_v1_1_dsse_sha256: str
    image_or_wheel_sha256: str
    min_tuf_metadata_version: int
    min_client_version: str


def verify_software_provenance(ref: "SoftwareProvenanceRef", *, trusted_policy: ReleaseSigningPolicy,
                               observed_image_digest: str, client_version: str) -> None:
    """Compare the v2 claim to verified Cosign and TUF pins and the local artifact."""
    # Host launchers also load this file with runpy and only the standard library.
    from packaging.version import Version

    from .dag_federated_protocol import SoftwareProvenanceRef, check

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
