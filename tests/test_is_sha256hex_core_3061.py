"""Bare SHA-256 hex checks in six modules share ``digests.is_sha256hex`` (#3061)."""
from __future__ import annotations

from pathlib import Path
import re

import pytest

from prismaquant import (
    calibration_data, shipcard_slots,
    streamed_model_identity, streaming_production_cache)

MODULES = (shipcard_slots,
           streamed_model_identity, calibration_data, streaming_production_cache)
# A quoted bare pattern; the 40-or-64 commit and ``@sha256:`` image patterns stay.
BARE = re.compile(r"""["']\^?\[0-9a-f\]\{64\}\$?["']|[!=]= 64\b|_is_sha256_hex|_SHA256\b""")


@pytest.mark.parametrize("module", MODULES, ids=lambda module: module.__name__)
def test_no_hand_rolled_bare_hex_check(module):
    source = Path(module.__file__).read_text()
    assert BARE.findall(source) == []


@pytest.mark.parametrize("value", [None, b"a" * 64, "A" * 64, "a" * 64 + "\n"])
def test_vision_calibration_refuses_a_malformed_pin_as_value_error(tmp_path, value):
    with pytest.raises(ValueError, match="requires its independent SHA256"):
        calibration_data.load_vision_calibration(tmp_path / "x", expected_sha256=value)


class _Digest(str):
    pass
