"""Keep stock format lookup independent of lane plugins (#5666)."""
from pathlib import Path

import pytest

from prismaquant import format_registry
from prismaquant.runtime_shape_validators import flashinfer_mxfp8_problem_size_accepts
from prismaquant.source_format_contracts import source_format_for_kind
from tools.ci.gate_select import dependencies
import ast


def test_stock_format_libraries_are_independent():
    root = Path(__file__).resolve().parents[1]
    for path, forbidden in (
        ("prismaquant/source_format_contracts.py", "format_registry"),
        ("prismaquant/runtime_shape_validators.py", "format_registry"),
        ("prismaquant/kernels/nvfp4_fused.py", "format_registry"),
        ("prismaquant/stock_formats.py", "lane_spec"),
    ):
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


# Moved from test_streaming_autoscale_acyclic (PQ #6031).
# Keep the streaming and autoscale libraries outside the core import cycle.
def test_streaming_libraries_are_singletons():
    root = Path(__file__).resolve().parents[1]
    names = ("autoscale", "layer_streaming", "streaming_model", "moe_imatrix", "export_gguf_direct")
    libraries = {}
    for rule in ast.parse((root / "BUILD.bazel").read_text()).body:
        match rule:
            case ast.Expr(value=ast.Call(func=ast.Name(id="pq_py_library"), keywords=args)):
                fields = {arg.arg: arg.value for arg in args}
                libraries[ast.literal_eval(fields["name"])] = ast.literal_eval(fields["srcs"])
    for name in names:
        target = "prismaquant/" + name
        assert libraries[target] == [target + ".py"]
