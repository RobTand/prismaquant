"""Lane format families: core resolves a lane's formats through lane data (#1551).

Decoupling step 6, part 1. A lane declares its format families in its lane
spec (``format_families``) and names its code plugin (``plugin``). Core asks
``format_registry.format_family_of`` whose a name is -- a prefix read off the
spec, with no plugin import -- and reaches synthesis, context admission and
the production render through ``lane_spec.family_hook``.
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from prismaquant import lane_declarations, lane_spec
from prismaquant.lane_declarations import LaneFormatFamily, LaneSpec
from prismaquant import allocator_solver as solver
from prismaquant import format_registry as fr
import argparse
import inspect
from prismaquant import allocator, format_registry

ROOT = Path(__file__).resolve().parents[1]


def _minimal_lane(**extra) -> dict:
    return {
        "schema": lane_declarations.SCHEMA,
        "id": "fourth",
        "export_container": "fourth",
        "runtime": "vllm",
        "wired_architectures": ["*"],
        "endpoint": {"kind": "none"},
        "kl_evaluator": {"kind": "validate_assignments_kl", "entrypoint": "x"},
        **extra,
    }


def test_glm_ownership_requires_one_declared_lane(monkeypatch):
    from prismaquant import glm_fused_ownership as ownership

    tessera = lane_declarations.load_lane_spec("tessera")
    other = LaneSpec.from_dict(_minimal_lane(plugin=tessera.plugin))
    for specs, error in [((), "No declared lane"), ((tessera, other), "all provide")]:
        monkeypatch.setattr(ownership, "declared_lane_specs", lambda: specs)
        with pytest.raises(LookupError, match=error):
            ownership.glm_fused_ownership_provider()


def test_glm_ownership_rejects_a_module_without_the_declared_hooks(monkeypatch, tmp_path):
    from prismaquant import glm_fused_ownership as ownership

    (tmp_path / "custom.lane.json").write_text('{"provider": "json"}')
    monkeypatch.setattr(ownership, "_PROVIDERS", tmp_path)
    monkeypatch.setattr(ownership, "_ownership_modules", ownership._ownership_modules.__wrapped__)
    spec = LaneSpec.from_dict(_minimal_lane(plugin="custom.lane"))
    monkeypatch.setattr(ownership, "declared_lane_specs", lambda: (spec,))
    with pytest.raises(LookupError, match="declares 'json'.*lacks 'glm_fused_sibling_group'"):
        ownership.glm_fused_ownership_provider()


@pytest.mark.parametrize("document", ['{', '[]', '{}', '{"provider": 1}', '{"provider": "  "}'])
def test_glm_ownership_names_invalid_provider_declarations(monkeypatch, tmp_path, document):
    from prismaquant import glm_fused_ownership as ownership

    (tmp_path / "custom.lane.json").write_text(document)
    monkeypatch.setattr(ownership, "_PROVIDERS", tmp_path)
    monkeypatch.setattr(ownership, "_ownership_modules", ownership._ownership_modules.__wrapped__)
    with pytest.raises(ValueError, match=r"custom\.lane\.json.*provider"):
        ownership.glm_fused_ownership_provider()


def test_tessera_lane_declares_its_family_and_plugin():
    spec = lane_declarations.load_lane_spec("tessera")
    assert spec.plugin == "prismaquant.tessera_lane"
    (family,) = spec.format_families
    assert (family.id, family.lane, family.name_prefix) == ("tessera", "tessera", "TESSERA_")
    assert family.requires_production_render and family.rate_axis
    assert spec.layer_config_meta_prefixes == ("tessera_",)


def test_stock_lanes_declare_no_family():
    for lane in ("compressed_tensors", "gguf"):
        assert lane_declarations.load_lane_spec(lane).format_families == ()


def test_family_claims_by_prefix_after_canonical_case():
    family = LaneFormatFamily(id="f", lane="l", name_prefix="FOURTH_", label="F")
    assert family.claims("FOURTH_A_R1") and family.claims(" fourth_a ")
    assert not family.claims("NVFP4") and not family.claims(None)


def test_lane_spec_refuses_an_unknown_schema_without_changes():
    raw = _minimal_lane(schema="prismaquant.lane_spec.v999")
    before = json.loads(json.dumps(raw))
    with pytest.raises(ValueError) as exc:
        LaneSpec.from_dict(raw)
    assert str(exc.value) == "unknown lane spec schema 'prismaquant.lane_spec.v999'"
    assert raw == before


def test_family_without_plugin_is_refused():
    with pytest.raises(ValueError, match="no `plugin`"):
        LaneSpec.from_dict(_minimal_lane(format_families=[
            {"id": "f", "name_prefix": "FOURTH_"}]))


def test_family_prefix_must_be_upper_case():
    with pytest.raises(ValueError, match="upper-case"):
        LaneSpec.from_dict(_minimal_lane(plugin="x", format_families=[
            {"id": "f", "name_prefix": "fourth_"}]))


def test_overlapping_family_prefixes_are_refused(monkeypatch):
    specs = (
        LaneSpec.from_dict(_minimal_lane(plugin="x", format_families=[
            {"id": "a", "name_prefix": "FOURTH_"}])),
        LaneSpec.from_dict({**_minimal_lane(plugin="y", format_families=[
            {"id": "b", "name_prefix": "FOURTH_X_"}]), "id": "fifth"}),
    )
    monkeypatch.setattr(lane_declarations, "declared_lane_specs", lambda: specs)
    lane_declarations.format_families.cache_clear()
    try:
        with pytest.raises(ValueError, match="one name must have one owner"):
            lane_declarations.format_families()
    finally:
        lane_declarations.format_families.cache_clear()


def test_a_family_whose_plugin_lacks_a_hook_refuses():
    family = lane_declarations.format_family_by_id("tessera")
    with pytest.raises(LookupError, match="no 'no_such_hook' hook"):
        lane_spec.family_hook(family, "no_such_hook")


def test_every_family_hook_core_calls_exists_on_the_tessera_plugin():
    family = lane_declarations.format_family_by_id("tessera")
    for hook in ("synthesize_format", "format_admitted_in_contexts",
                 "render_production", "resolved_serving_lane",
                 "require_canonical_subfamily", "format_subfamily"):
        assert callable(lane_spec.family_hook(family, hook))
    plugin = lane_spec.single_lane_plugin("serving_runtime_pin_path")
    assert plugin is lane_spec.lane_plugin("tessera")
    assert issubclass(plugin.ServingRuntimePinError, ValueError)


# Each stock path below ran in a child of its own. One child now runs them in
# this order, and each checks the lane modules loaded so far. sys.modules only
# grows, so a check fails when its path, or one before it, loads lane code.
_STOCK_PATHS = {
    "family_lookup": """
        import sys
        from prismaquant import format_registry as fr
        assert fr.format_family_of("TESSERA_E4M3_K1_R1024").id == "tessera"
        assert fr.format_family_of("NVFP4") is None
        assert fr.requires_production_render("TESSERA_E4M3_K1_R1024")
        assert not fr.requires_production_render("NVFP4")
        assert fr.rate_axis_format("TESSERA_BF16_K1_R832")
        assert not fr.rate_axis_format("FP8_DYNAMIC")
        assert fr.format_owner_label("TESSERA_X") == "Tessera"
        loaded = sorted(m for m in sys.modules
                        if m == "tessera" or m.startswith(("tessera.", "prismaquant.tessera_")))
        assert not loaded, loaded
    """,
    "registry_names": """
        import sys
        from prismaquant import format_registry as fr
        from prismaquant import allocator_solver as solver
        assert fr.promotion_class_for("NVFP4") == "NVFP4"
        assert not fr.is_whole_group_option("FP8_DYNAMIC")
        assert fr.fused_signature_for("BF16", ("family",)) is None
        assert fr.parse_family_rung("NVFP4") is None
        rows = [(10, 1.0, "a"), (12, 2.0, "b"), (8, 3.0, "c")]
        assert [r[2] for r in solver.prune_dominated(rows)] == ["c", "a"]
        loaded = sorted(m for m in sys.modules
                        if m == "tessera" or m.startswith(("tessera.", "prismaquant.tessera_")))
        assert not loaded, loaded
    """,
    "allocator_import": """
        import sys
        import prismaquant.allocator
        loaded = sorted(m for m in sys.modules
                        if m == "tessera" or m.startswith(("tessera.", "prismaquant.tessera_")))
        assert not loaded, loaded
    """,
}


@pytest.fixture(scope="module")
def stock_paths():
    code = "".join(textwrap.dedent(body) + f"print({name!r}, flush=True)\n"
                   for name, body in _STOCK_PATHS.items())
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)

    def passed(name):
        assert name in done.stdout.split(), done.stderr

    return passed


def test_family_lookup_imports_neither_the_plugin_nor_tessera(stock_paths):
    """The stock hot path asks "whose format is this?" for free."""
    stock_paths("family_lookup")


def test_registry_names_need_no_lane_import(stock_paths):
    """A stock menu's promotion and pruning questions import no lane code."""
    stock_paths("registry_names")


def test_importing_the_allocator_imports_no_lane_module(stock_paths):
    stock_paths("allocator_import")


def test_synthesized_spec_carries_its_family_capabilities():
    pytest.importorskip("tessera")
    from prismaquant import format_registry as fr

    spec = fr.get_format("TESSERA_E4M3_K1_R1024")
    family = fr.format_family_of(spec.name)
    assert spec.render_owner == family.id
    assert spec.requires_production_render is family.requires_production_render
    assert fr.get_format("NVFP4").render_owner is None
    assert fr.get_format("NVFP4").requires_production_render is False


def test_unknown_name_outside_every_family_is_the_registry_keyerror():
    from prismaquant import format_registry as fr

    with pytest.raises(KeyError, match="Unknown format"):
        fr.get_format("NOT_A_FORMAT_ANYWHERE")


def test_layer_config_meta_prefixes_come_from_the_lanes():
    assert "tessera_" in lane_spec.layer_config_meta_prefixes()


def test_lane_specs_parse_through_the_declared_registry():
    raw = {p.stem: json.loads(p.read_text()) for p in
           (ROOT / "prismaquant" / "lane_specs").glob("*.json")}
    ids = {spec.id for spec in lane_declarations.declared_lane_specs()}
    assert ids == {payload["id"] for payload in raw.values()}


# The allocator's DP receives lane facts through hooks (#1552).
# Registry formats, rungs, group options, a family class, malformed and
# non-string names: the hooks must answer each exactly as the lane's own
# grammar does.
_NAMES = (
    "NVFP4", "FP8_DYNAMIC", "BF16",
    "TESSERA_E2M1_K2_R896", "TESSERA_E4M3_K1_R1024",
    "TESSERA_E2M1_K2_G0", "TESSERA_E2M1_K2",
    "tessera_e2m1_k2_r896", " TESSERA_E2M1_K2_R896", "TESSERA_NOPE",
    None, 3,
)


@pytest.mark.parametrize("name", _NAMES)
def test_registry_grammar_hooks_agree_with_the_lane(name):
    from prismaquant import tessera_formats as tf

    assert fr.promotion_class_for(name) == tf.format_promotion_class(name)
    assert fr.is_whole_group_option(name) == tf.is_tessera_group_option(name)
    shared = ("family", "grid", "body", "plane", "q256")
    try:
        expected_sig = tf.fused_shared_signature(name, shared)
    except Exception as exc:  # noqa: BLE001 -- the hook must raise alike
        with pytest.raises(type(exc)):
            fr.fused_signature_for(name, shared)
    else:
        assert fr.fused_signature_for(name, shared) == expected_sig
    try:
        expected = tf.parse_tessera_format_name(name)
    except ValueError as exc:
        with pytest.raises(type(exc)):
            fr.parse_family_rung(name)
    else:
        assert fr.parse_family_rung(name) == expected


def test_an_illegal_rung_of_a_family_shaped_name_still_raises():
    from prismaquant.tessera_formats import TesseraFormatError

    with pytest.raises(TesseraFormatError):
        fr.parse_family_rung("TESSERA_E2M1_K2_R1")


def test_group_option_names_come_from_the_family():
    from prismaquant.tessera_formats import tessera_group_option_name

    assert (fr.whole_group_option_name("TESSERA_E2M1_K2", 4)
            == tessera_group_option_name("TESSERA_E2M1_K2", 4))
    with pytest.raises(ValueError, match="registry format"):
        fr.whole_group_option_name("NVFP4", 0)


def test_the_licence_vocabulary_is_the_lanes():
    from prismaquant import tessera_formats as tf

    assert solver.lane_fused_module_fields() == (
        tf.FUSED_MODULE_RUNG_FIELDS, tf.FUSED_MODULE_SHAPE_FIELDS,
        tf.FUSED_MODULE_RATE_FIELD)


def test_a_licence_without_a_vocabulary_refuses(monkeypatch):
    real = lane_spec.single_lane_hook
    monkeypatch.setattr(
        lane_spec, "single_lane_hook",
        lambda name: None if name == "fused_module_fields" else real(name))
    with pytest.raises(LookupError, match="fused_module_fields"):
        solver.lane_fused_module_fields()


def test_every_dp_hook_core_calls_exists_on_the_tessera_plugin():
    family = lane_declarations.format_family_by_id("tessera")
    for hook in ("promotion_class", "is_group_option", "group_option_name",
                 "fused_signature", "parse_format_name",
                 "rung_admission", "menu_mode_in_force",
                 "tensor_parallel_applicability"):
        assert callable(lane_spec.family_hook(family, hook))
    for hook in ("fused_licence", "fused_module_fields",
                 "hessian_identity", "restamp_topology"):
        assert callable(lane_spec.single_lane_hook(hook))


# The allocator CLI reaches a lane through the allocation protocol (#1558).
def _protocol() -> list[str]:
    return sorted(name for name, _ in inspect.getmembers(allocator._StockAllocationLane)
                  if not name.startswith("_"))


def test_the_tessera_plugin_is_the_allocation_lane():
    assert allocator._allocation_lane() is lane_spec.lane_plugin("tessera")


def test_the_tessera_plugin_implements_the_whole_protocol():
    plugin = lane_spec.lane_plugin("tessera")
    missing = [name for name in _protocol() if not callable(getattr(plugin, name, None))]
    assert not missing, missing


def test_the_stock_lane_answers_without_a_lane(monkeypatch):
    monkeypatch.setattr(lane_spec, "single_lane_plugin", lambda name: None)
    lane = allocator._allocation_lane()
    assert lane is allocator._StockAllocationLane
    parser = argparse.ArgumentParser()
    lane.allocation_arguments(parser)
    args = parser.parse_args([])
    assert lane.allocation_serving_target(args, target_platform="sm_121") is None
    assert lane.allocation_contexts(None, {}, None) is None
    menu = lane.allocation_menu(["NVFP4", "BF16"], ("NVFP4",), context_by_unit=None,
                                is_producer_eligible=format_registry.format_is_producer_eligible)
    assert (menu.formats, menu.widths, menu.refusal_cause) == (["NVFP4", "BF16"], {}, "")
    assert lane.allocation_hessian_identity({}, {}) == {}
    assert lane.allocation_runtime_identity() == {}
    assert lane.allocation_layer_config_meta(menu_report={}) == {}
    assert lane.allocation_selection_meta(menu_report={}) == {}
    assert lane.allocation_selection_request_path(args) is None
    assert lane.allocation_expert_projection({}, {}) == {}
    with pytest.raises(LookupError):
        lane.allocation_unit_context(None, "u", None)
    with pytest.raises(LookupError):
        lane.allocation_unit_structure("u", None)
    with pytest.raises(SystemExit, match="no declared allocation lane"):
        lane.allocation_routed_unit_rates(
            {}, {}, cost_data={}, per_linear_legal_formats=None,
            budget_bytes=1, reserve_bytes=0,
            artifact_size_for=lambda assignment: None, canonical_format=str)


def test_the_lane_owns_its_flags():
    parser = argparse.ArgumentParser()
    lane_spec.lane_plugin("tessera").allocation_arguments(parser)
    flags = {action.dest for action in parser._actions}
    assert {"tessera_platform", "tessera_runtime_image", "tessera_execution_mode",
            "tessera_residency", "tessera_materialization_plan"} <= flags


def test_the_selection_meta_keeps_its_stamp_order():
    """selection.json writes these three keys on every run, in this order."""
    meta = lane_spec.lane_plugin("tessera").allocation_selection_meta(
        menu_report={}, menu_report_agg={}, menu_widths={},
        group_menu_report={}, dev_pin={"commit": "x"})
    assert list(meta) == ["tessera_group_knapsack", "tessera_dev_pin", "tessera_menu"]
    assert meta["tessera_menu"] == {"per_linear": {}, "aggregated": {}}


def test_a_stock_layer_config_carries_no_lane_block():
    meta = lane_spec.lane_plugin("tessera").allocation_layer_config_meta(
        menu_report={}, menu_report_agg={}, menu_widths={}, group_menu_report={},
        hessian_identity={}, dev_pin={}, assignment={"u": "NVFP4"},
        cost_data={"costs": {}})
    assert meta == {}
