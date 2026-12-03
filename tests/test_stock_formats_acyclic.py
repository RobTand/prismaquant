"""Keep stock format lookup independent of lane plugins (#5666)."""
import json
from pathlib import Path

import pytest

from prismaquant import format_registry
from prismaquant.runtime_shape_validators import flashinfer_mxfp8_problem_size_accepts
from prismaquant.source_format_contracts import source_format_for_kind
from tools.ci.gate_select import dependencies


def test_stock_format_libraries_are_independent():
    root = Path(__file__).resolve().parents[1]
    members = json.loads((root / "tools/ci/cycle_members.json").read_text())["members"]
    for path, forbidden in (
        ("prismaquant/source_format_contracts.py", "format_registry"),
        ("prismaquant/runtime_shape_validators.py", "format_registry"),
        ("prismaquant/kernels/nvfp4_fused.py", "format_registry"),
        ("prismaquant/stock_formats.py", "lane_spec"),
    ):
        assert path not in members, f"{path} belongs to {members[path]['target']}"
        imports, _ = dependencies((root / path).read_text(), path, production=True)
        assert f"prismaquant.{forbidden}" not in imports


def test_stock_lookup_and_callers():
    from prismaquant import stock_formats

    assert stock_formats.FormatSpec is format_registry.FormatSpec
    assert stock_formats.REGISTRY is format_registry.REGISTRY
    assert stock_formats.FORMAT_ALIASES is format_registry.FORMAT_ALIASES
    for name in (*format_registry.REGISTRY, *format_registry.FORMAT_ALIASES):
        assert stock_formats.get_stock_format(name.lower()) is format_registry.get_format(name)
    for name, error in (("NVFP4_CB_K4", format_registry.RetiredFormatError),
                        ("UNKNOWN_STOCK_FORMAT", KeyError)):
        with pytest.raises(error) as public:
            format_registry.get_format(name)
        with pytest.raises(error) as stock:
            stock_formats.get_stock_format(name)
        assert stock.value.args == public.value.args
    assert source_format_for_kind("mxfp4") is format_registry.REGISTRY["MXFP4_SOURCE"]
    assert source_format_for_kind("unknown") is None
    assert flashinfer_mxfp8_problem_size_accepts("FP8", in_features=32, out_features=64) is None


def test_registry_rebinding_reaches_stock_functions(monkeypatch):
    spec = format_registry.REGISTRY["NVFP4"]
    monkeypatch.setattr(format_registry, "REGISTRY", {"PrivateRow": spec})
    monkeypatch.setattr(format_registry, "FORMAT_ALIASES", {"private-alias": "PrivateRow"})
    assert format_registry.get_format("PRIVATEROW") is spec
    assert format_registry.aliases_for("PRIVATE-ALIAS") == ("PrivateRow", "private-alias")
    monkeypatch.setattr(format_registry, "act_bits_quantize_input", lambda bits: False)
    assert not spec.act_quant_changes_input
