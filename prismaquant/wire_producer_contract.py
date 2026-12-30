"""Image and source pins shared by the wire launcher, encoder and reader."""
from dataclasses import dataclass
from pathlib import Path
import re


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


def probed_wire_gpu_arch(torch_module=None, device: int = 0) -> str:
    """Measure the visible GPU ISA token without importing the serving package."""
    if type(torch_module) is int:
        device, torch_module = torch_module, None
    if torch_module is None:
        import torch as torch_module
    if getattr(getattr(torch_module, "version", None), "hip", None):
        name = getattr(torch_module.cuda.get_device_properties(device), "gcnArchName", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("ROCm wire producer reports no gcnArchName")
        token = name.strip().split(":", 1)[0]
        if not re.fullmatch(r"gfx[0-9a-z]+", token):
            raise ValueError(f"unexpected ROCm gcnArchName {name!r}")
        return token
    major, minor = torch_module.cuda.get_device_capability(device)
    return f"sm_{major}{minor}"


def detect_device_memory_domain(device: int = 0, *, torch_module=None):
    """Report available bytes. Never count a shared memory pool twice."""
    domain = dict(device=device, gpu_isa=None, is_uma=False, host_spill_bytes=0,
                  vram_total_bytes=0, vram_free_bytes=0)
    try:
        if torch_module is None:
            import torch as torch_module
        cuda = torch_module.cuda
        if not cuda.is_available():
            return domain
        isa = probed_wire_gpu_arch(torch_module, device)
        props = cuda.get_device_properties(device)
        uma = (isa.startswith("sm_121") or isa in {"gfx1151", "gfx1150", "gfx1103", "gfx1036", "sm_87"}
               or getattr(props, "integrated", False) is True)
        domain.update(gpu_isa=isa, is_uma=uma)
        free, total = cuda.mem_get_info(device)
        if type(free) is int and type(total) is int and 0 <= free <= total:
            domain.update(vram_total_bytes=total, vram_free_bytes=free)
        if not uma:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    domain["host_spill_bytes"] = int(line.split()[1]) * 1024
                    break
    except (ImportError, AttributeError, AssertionError, RuntimeError, ValueError, OSError, TypeError, IndexError):
        pass
    return domain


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


def encoder_qualified_gpu_arch(device=0):
    domain = detect_device_memory_domain(device)
    validate_volunteer_encoder_isa(domain["gpu_isa"])
    return domain


@dataclass(frozen=True)
class ReleaseSigningPolicy:
    """Use independent pins from the verified release, never from the worker claim."""

    cosign_oidc_issuer: str
    cosign_oidc_identity: str
    slsa_v1_1_dsse_sha256: str
    image_or_wheel_sha256: str
    min_tuf_metadata_version: int
    min_client_version: str


def measured_host_evidence(host, role, *, schema):
    """Keep measured parity counts with the exact device, image and kernel that produced them."""
    claim = host["qualifications"][role]
    if host["uma"] and host["host_bytes"]:
        raise ValueError("UMA has no independent host spill")
    if not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", claim["image"]):
        raise ValueError("qualification requires an immutable image")
    fields = ("host", "platform", "device", "gpus", "shares_per_gpu", "uma", "device_bytes", "host_bytes")
    return dict(schema=schema, role=role, **{key: host[key] for key in fields}, **claim)
