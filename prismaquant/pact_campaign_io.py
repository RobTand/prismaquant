"""Read pinned campaign inputs and write staged outputs."""
from pathlib import Path
import re

from .contract_checks import strict_json_loads
from .digests import bytes_sha256hex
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
