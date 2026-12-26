"""Lane format families: core resolves a lane's formats through lane data (#1551).

Decoupling step 6, part 1. A lane declares its format families in its lane
spec (``format_families``) and names its code plugin (``plugin``). Core asks
``format_registry.format_family_of`` whose a name is -- a prefix read off the
spec, with no plugin import -- and reaches synthesis, context admission and
the production render through ``lane_spec.family_hook``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from prismaquant import lane_declarations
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


def test_unknown_name_outside_every_family_is_the_registry_keyerror():
    from prismaquant import format_registry as fr

    with pytest.raises(KeyError, match="Unknown format"):
        fr.get_format("NOT_A_FORMAT_ANYWHERE")


def test_lane_specs_parse_through_the_declared_registry():
    raw = {p.stem: json.loads(p.read_text()) for p in
           (ROOT / "prismaquant" / "lane_specs").glob("*.json")}
    ids = {spec.id for spec in lane_declarations.declared_lane_specs()}
    assert ids == {payload["id"] for payload in raw.values()}
