"""Bare SHA-256 hex checks in seven modules share ``digests.is_sha256hex`` (#3061)."""
from __future__ import annotations

from pathlib import Path
import re

import pytest

from prismaquant import (
    calibration_data, joint_catalog_extension, joint_layer_quanta, shipcard_slots,
    streamed_model_identity, streaming_production_cache)
from prismaquant import tessera_route_trace_gate as gate

MODULES = (shipcard_slots, joint_layer_quanta, joint_catalog_extension,
           streamed_model_identity, calibration_data, streaming_production_cache, gate)
# A quoted bare pattern; the 40-or-64 commit and ``@sha256:`` image patterns stay.
BARE = re.compile(r"""["']\^?\[0-9a-f\]\{64\}\$?["']|[!=]= 64\b|_is_sha256_hex|_SHA256\b""")


@pytest.mark.parametrize("module", MODULES, ids=lambda module: module.__name__)
def test_no_hand_rolled_bare_hex_check(module):
    source = Path(module.__file__).read_text()
    assert BARE.findall(source) == []


def test_trace_gate_refuses_a_trailing_newline_digest():
    trace = {"schema": gate.ROUTE_TRACE_SCHEMA, gate.SERVING_SOURCE_FIELD: "a" * 64 + "\n"}
    status, detail, _ = gate.serving_source_refusal([("0", trace)], "a" * 64)
    assert status == gate.REFUSED and "malformed" in detail
    with pytest.raises(gate.TesseraRouteTraceError, match="64 lowercase hex digits"):
        gate.compare_route_traces(
            [], expected_ranks=1, config={}, platform="x", executes_by_platform={},
            formats={}, serving_source_sha256="a" * 64 + "\n")


@pytest.mark.parametrize("value", [None, b"a" * 64, "A" * 64, "a" * 64 + "\n"])
def test_vision_calibration_refuses_a_malformed_pin_as_value_error(tmp_path, value):
    with pytest.raises(ValueError, match="requires its independent SHA256"):
        calibration_data.load_vision_calibration(tmp_path / "x", expected_sha256=value)


class _Digest(str):
    pass


@pytest.mark.parametrize("value", [None, "A" * 64, "a" * 63, "a" * 64 + "\n", _Digest("a" * 64)])
def test_quanta_entry_keeps_its_exact_str_refusal(value):
    exact = {"path": "p", "sha256": value, "file_bytes": 1}
    with pytest.raises(ValueError, match="carries no entry digest"):
        joint_layer_quanta._manifest_entry_from_exact(exact, where="w")
    assert joint_layer_quanta._manifest_entry_from_exact(
        {**exact, "sha256": "a" * 64}, where="w")["sha256"] == "a" * 64
