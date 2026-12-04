"""Read pinned campaign inputs and write staged outputs."""
from pathlib import Path
import re

from .contract_checks import strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .pact_v2_binder import PinnedFile


def campaign_json(raw):
    return strict_json_loads(raw, duplicate=lambda k: ValueError(f"duplicate field {k}"),
                             constant=lambda k: ValueError(f"invalid number {k}"))


def pin(root, record):
    return PinnedFile(root / record["path"], record["sha256"])


def read_pin(root, record):
    source = pin(root, record)
    raw = source.path.read_bytes()
    if bytes_sha256hex(raw) != source.sha256:
        raise ValueError(f"SHA-256 mismatch for {source.path}")
    return campaign_json(raw)


def write(root, name, raw):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as dest:
        dest.write(raw)
    return {"path": str(name), "sha256": bytes_sha256hex(raw), "byte_count": len(raw)}


def campaign_label(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"invalid campaign label {value!r}")
    return value


def require(condition, message):
    if not condition:
        raise ValueError(message)


def measured_environment(plan, spec, lane):
    """Check the launcher image and installed packages before loading the model."""
    import os
    from importlib.metadata import version

    if plan.get("environment") is None:
        return
    pins = spec["environment"]
    for key, expected in plan["environment"].items():
        require(expected.get("image") in (None, pins[key]["image"])
                and re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", pins[key]["image"] or "")
                and expected.get("packages", {}) == pins[key].get("packages", {}), f"unbound {key} environment")
    active = pins[lane]
    require(spec["image"] == active["image"] and spec["image"].endswith("@" + os.environ["PACT_IMAGE_DIGEST"]),
            "launcher image differs from campaign")
    for package, wanted in active.get("packages", {}).items():
        require(version(package) == wanted, f"different {package} in {lane} image")


def qualified_image(plan, image):
    from tessera.serving.contract import cached_serving_contract, construction_entry
    from .tessera_serving_runtime_pin import require_pinned_tessera_runtime

    require_pinned_tessera_runtime()
    contract = cached_serving_contract()
    census = construction_entry(plan["architectures"], contract)
    require(census and census["runtime"]["image"] == image, "serving image differs from the construction census")
    require(any(c["qualification"] == "device_qualified" and c["requires_plugin"] == "tessera"
                and c["runtime"]["image"] == image for c in contract["lane_eligibility"]["cells"]),
            "serving image has no qualified Tessera cell")


def wire_roles(record):
    """A checkpoint tensor has one wire record or an ordered list of sliced records."""
    return record if isinstance(record, list) else [record]


def role_digest(digests):
    return digests[0] if len(digests) == 1 else codec.sha256(digests)


def catalog_record(catalog, fmt, unit):
    from .activation_operators import weight_format

    # Recorded Wave 2C units share weight wires across activation contracts.
    return catalog[fmt if fmt in catalog else weight_format(fmt)][unit]
