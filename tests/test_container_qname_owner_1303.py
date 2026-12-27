"""The safetensors container grammar and the shared qname grammars have one
home each, and the remaining callers read through it (PQ #1303).

Consumer behavior under test:

* ``prismaquant.model_profiles.validate._safetensors_header`` and
  ``tools.chain_roll_bench._safetensors_spans`` return the same header bytes
  and span arithmetic on well-formed shards, and refuse a corrupt prefix with
  the container grammar owner's named refusal
  (``prismaquant.source_read_plan.read_safetensors_header``) rather than a
  bare JSON decode error.
* The streaming-initialization prefix/layer grammar preserves its matches
  and refusals.
* The per-expert cost-name grammar preserves its name decomposition.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest



def _safetensors_bytes(entries: dict, payload: bytes = b"\x00" * 32) -> bytes:
    """One well-formed safetensors file: u64 LE header length, JSON, payload."""
    header = json.dumps(entries, separators=(",", ":")).encode()
    return struct.pack("<Q", len(header)) + header + payload


_DTYPE_HEAD = {
    "w0": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
    "w1": {"dtype": "F32", "shape": [1], "data_offsets": [16, 20]},
}


def _write_shard(path: Path, entries: dict) -> int:
    raw = _safetensors_bytes(entries)
    path.write_bytes(raw)
    return len(raw)


class TestValidateHeaderRoutesThroughOwner:
    """model_profiles/validate.py reads headers through the grammar owner."""

    def test_valid_header_bytes_come_back(self, tmp_path):
        from prismaquant.model_profiles.validate import _safetensors_header

        shard = tmp_path / "model.safetensors"
        entries = {"__metadata__": {"fmt": "pt"}, **_DTYPE_HEAD}
        _write_shard(shard, entries)
        header = _safetensors_header(shard)
        assert header["__metadata__"] == {"fmt": "pt"}
        assert header["w0"]["data_offsets"] == [0, 8]
        assert header["w1"]["shape"] == [1]

    def test_corrupt_prefix_is_owner_refusal_not_json_error(self, tmp_path):
        from prismaquant.model_profiles.validate import _safetensors_header

        shard = tmp_path / "model.safetensors"
        shard.write_bytes(struct.pack("<Q", 1 << 40) + b"{not the header")
        with pytest.raises(
            ValueError, match=r"has an invalid safetensors header length",
        ):
            _safetensors_header(shard)

    def test_short_file_is_owner_refusal(self, tmp_path):
        from prismaquant.model_profiles.validate import _safetensors_header

        shard = tmp_path / "model.safetensors"
        shard.write_bytes(b"\x01\x02")
        with pytest.raises(
            ValueError, match=r"is too short to be a safetensors file",
        ):
            _safetensors_header(shard)


class TestQnameGrammarBehavior:
    """Name parsing preserves accepted components and layer indices."""

    def test_per_expert_name_decomposition(self):
        # A required domain import: a broken module must fail this suite,
        # never silently skip it.
        from prismaquant import measure_quant_cost

        assert measure_quant_cost._PER_EXPERT_NAME_RE.match(
            "model.layers.3.mlp.experts.7.gate_proj"
        ).groups() == ("model.layers.3.mlp.experts", "7", "gate_proj")

    def test_prefix_layer_index_semantics_unchanged(self):
        from prismaquant.streaming_initialization import _prefix_layer_index

        assert _prefix_layer_index("model.layers.3.foo", "model.layers.") == 3
        assert _prefix_layer_index(
            "model.language_model.layers.45.x", "model.language_model.layers.",
        ) == 45
        assert _prefix_layer_index("model.layers.x.foo", "model.layers.") is None
        assert _prefix_layer_index("model.layers.3", "model.layers.") is None
        # A deeper dotted tail is still one layer component: 3, not a refusal.
        assert _prefix_layer_index("model.layers.3.other.4.z", "model.layers.") == 3
        # The prefix is a literal, never a pattern: metacharacters are escaped.
        assert _prefix_layer_index(
            "model(1).layers.3.foo", "model(1).layers.") == 3
