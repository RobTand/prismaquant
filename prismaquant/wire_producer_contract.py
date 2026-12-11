"""Image and source pins shared by the wire launcher, encoder and reader."""
from pathlib import Path
import re


WIRE_GPU_ARCH = {"aarch64-cuda": "sm_121", "x86_64-rocm": "gfx1201"}
PRODUCER_IMAGE_ENV = "PACT_WIRE_PRODUCER_IMAGE"
TESSERA_PRODUCER_TARGET = Path("/tessera-producer")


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
