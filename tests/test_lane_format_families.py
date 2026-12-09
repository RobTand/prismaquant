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


def test_family_lookup_imports_neither_the_plugin_nor_tessera():
    """The stock hot path asks "whose format is this?" for free."""
    code = textwrap.dedent("""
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
    """)
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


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
