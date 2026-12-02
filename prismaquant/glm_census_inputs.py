"""Read bound GLM documents and identify census extensions."""
import json
from pathlib import Path

from .digests import bytes_sha256hex

CENSUS_EXTENSION_SCHEMA = "prismaquant.glm_mtp.census_extension.v1"
ATTENTION_CENSUS_EXTENSION_SCHEMA = "prismaquant.glm_attention.census_extension.v1"


def read_bound_json(path, expected_sha256):
    """``(document, sha256)`` of a JSON file whose bytes must hash as expected."""
    raw = Path(path).read_bytes()
    digest = bytes_sha256hex(raw)
    if digest != expected_sha256:
        raise RuntimeError(f"{path}: sha256 {digest} is not the bound {expected_sha256}")
    return json.loads(raw), digest
