"""Qwen RenderB2 cache pin binding the whole safetensors file to four raw wire planes."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import dag_federated_protocol_v2 as protocol
from .dag_federated_protocol_v2 import check, loads
from .digests import bytes_sha256hex, chunks_sha256hex
from .safetensors_header import MAX_HEADER_BYTES, safetensors_prefix_length, validate_header_spans
from .staged_manifest import read_document
from .urtq_names import is_v11_quarter_rate, parse_urtq_format_name
from .urtq_spec import check_urtq_tensors


@dataclass(frozen=True)
class B2CachePin:
    """Qwen RenderB2 pins the entire safetensors file, including its header."""

    path: Path
    sha256: str

    def wire_sha256(self, label, shape):
        data, _ = read_document(self.path, 8 + MAX_HEADER_BYTES + protocol.output_bytes(*reversed(shape), label))
        check.require(bytes_sha256hex(data) == self.sha256, "B2 cache file SHA-256 differs")
        start = 8 + safetensors_prefix_length(data[:8], len(data), max_bytes=MAX_HEADER_BYTES,
                                               short_error="missing B2 header", range_error="invalid B2 header")
        header = check.mapping(loads(data[8:start]), where="B2 header")
        payload = memoryview(data)[start:]
        spans = validate_header_spans(header, data_bytes=len(payload), where="B2 cache")
        planes = {name: payload[a:b] for a, b, name in spans}
        check.require(planes.keys() == set(protocol.WIRE_PLANE_ORDER), "wrong B2 cache planes")
        rate = parse_urtq_format_name(label, allow_v11=True)
        check_urtq_tensors({name: header[name] for name in planes}, rate, "bf16", shape,
                           allow_v11=is_v11_quarter_rate(rate))
        return chunks_sha256hex(planes[name] for name in protocol.WIRE_PLANE_ORDER)
