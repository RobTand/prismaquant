"""Canonical identities and bounded storage observations for the DAG and artifact store."""

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field

from .digests import DIRECT_ASCII_STRICT, is_sha256hex


def compute_node_key(stage: str, spec_digest: str, input_pins: Mapping[str, str]) -> str:
    if (not isinstance(stage, str) or not stage.strip() or not is_sha256hex(spec_digest)
            or not isinstance(input_pins, Mapping) or any(not isinstance(role, str) or not role.strip()
            or not is_sha256hex(digest) for role, digest in input_pins.items())):
        raise ValueError("invalid stage, request digest or input pins")
    return DIRECT_ASCII_STRICT.sha256(dict(stage=stage, spec_digest=spec_digest, input_pins=dict(input_pins)))


@dataclass(frozen=True)
class ArtifactKey:
    stage: str
    spec_digest: str
    input_pins: InitVar[Mapping[str, str]]
    node_key: str = field(init=False)

    def __post_init__(self, input_pins):
        object.__setattr__(self, "node_key", compute_node_key(self.stage, self.spec_digest, input_pins))

    @classmethod
    def from_pins(cls, stage, spec_digest, input_pins):
        return cls(stage, spec_digest, input_pins)


@dataclass(frozen=True, kw_only=True)
class DiskUsage:
    device_id: str
    used_bytes: int
    total_bytes: int

    def __post_init__(self):
        if (not isinstance(self.device_id, str) or not self.device_id.strip()
                or type(self.used_bytes) is not int or type(self.total_bytes) is not int
                or not 0 <= self.used_bytes <= self.total_bytes < 1 << 63 or not self.total_bytes):
            raise ValueError("invalid filesystem identity or capacity")
