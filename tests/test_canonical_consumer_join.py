"""Join measured quantities to the actual unit, shape, and execution scope."""
from types import SimpleNamespace

import pytest

from canonical_quality_fixtures import FAMILY, served_scope
from prismaquant.rung_allowability import (
    RungAllowabilityError, complete_scientific_price, owner_for_format,
    qualified_cost_scope, read_allowability_json, require_quality_scope_alignment,
    unit_allowability_scope,
)

FMT = f"{FAMILY}_R1024"


@pytest.mark.parametrize("raw,reason", [
    ('{"price":1,"price":2}', "duplicate JSON key"),
    ('{"price":NaN}', "nonfinite JSON"),
    ('{"price":Infinity}', "nonfinite JSON"),
    ("[]", "expected an object"),
    ("{", "cannot read"),
])
def test_read_rejects_ambiguous_publication(tmp_path, raw, reason):
    path = tmp_path / "scope.json"
    path.write_text(raw)
    with pytest.raises(RungAllowabilityError, match=reason):
        read_allowability_json(path)


def test_read_preserves_the_measured_coordinate(tmp_path):
    path = tmp_path / "scope.json"
    path.write_text('{"m":8,"routing":{"experts":[2,7]}}')
    assert read_allowability_json(path) == {"m": 8, "routing": {"experts": [2, 7]}}


@pytest.mark.parametrize("structure,shape", [("dense", (64, 128)), ("routed_moe", (3, 64, 128))])
def test_owner_receives_exact_physical_scope(structure, shape):
    owner = SimpleNamespace(scoped=True, scope_for_unit=lambda fmt, **scope: dict(fmt=fmt, **scope))
    owners = {FAMILY: owner}
    stats = dict(out_features=64, in_features=128, unit_structure="other")
    if structure == "routed_moe":
        stats.update(num_experts=3, routing="balanced")
    context = SimpleNamespace(structure=structure)
    research = SimpleNamespace(bits_for_shape_fn=SimpleNamespace(recipe="wire-a"))
    assert owner_for_format(owners, FMT) is owner
    assert unit_allowability_scope(FMT, "u", stats, context, owners, m=8, tensor_parallel=2,
                                   research_spec=research) == dict(
        fmt=FMT, unit="u", shape=shape, structure=structure, m=8,
        tensor_parallel=2, routing=stats.get("routing"), wire="wire-a")
    assert unit_allowability_scope(FMT, "u", stats, None, owners)["structure"] == "other"
    assert unit_allowability_scope("PQ_FP4_R896", "u", stats, context, owners) is None
    assert owner_for_format(owners, "UNKNOWN") is None


@pytest.mark.parametrize("field,value,reason", [
    ("validated", False, "not validated"), ("currency", "mse", "currency"),
    ("family", "PQ_FP4", "another format family"), ("shape", [4], "two actual dimensions"),
    ("shape", [4, 9], "source_weight"), ("calibration", "0" * 64, "calibration"),
    ("teacher", "0" * 64, "teacher"), ("probe_ids", [2, 3], "sample coordinates"),
    ("probe_identity_sha256", "0" * 64, "probe identity digest"),
    ("objective", {}, "objective"), ("window", {}, "window"),
])
def test_measurement_must_bind_its_own_scope(field, value, reason):
    scope = served_scope(rate=1024)
    row = dict(quality_scope=scope, predicted_dloss=0.25)
    assert complete_scientific_price(row, format_name=FMT) == 0.25
    scope[field] = value
    with pytest.raises(RungAllowabilityError, match=reason):
        complete_scientific_price(row, format_name=FMT)


@pytest.mark.parametrize("price", [True, -1, float("inf"), float("nan"), "1"])
def test_invalid_price_refuses(price):
    with pytest.raises(RungAllowabilityError, match="finite and nonnegative"):
        complete_scientific_price(dict(quality_scope=served_scope(), predicted_dloss=price))


@pytest.mark.parametrize("claims", [{"canonical_quality": {}}, {"cost_source": "canonical_qualified_chord"}])
def test_retired_producer_claim_cannot_establish_a_price(claims):
    with pytest.raises(RungAllowabilityError, match="retired producer claims"):
        complete_scientific_price(dict(quality_scope=served_scope(), predicted_dloss=0., **claims))


def test_measured_price_cannot_be_transferred_to_another_unit_or_format():
    row = dict(quality_scope=served_scope(), predicted_dloss=0.)
    with pytest.raises(RungAllowabilityError, match="actual unit"):
        qualified_cost_scope(row, family=FAMILY, unit="other")
    with pytest.raises(RungAllowabilityError, match="different format"):
        complete_scientific_price(row, format_name=FMT)
    with pytest.raises(RungAllowabilityError, match="different unit"):
        require_quality_scope_alignment(row["quality_scope"], served_scope(unit="other"), where="price")
