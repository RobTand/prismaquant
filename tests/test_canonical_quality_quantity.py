"""Synthetic regressions for complete scientific coordinates and one quantity."""
from __future__ import annotations
import copy

import pytest

from prismaquant import joint_aura_rows
from prismaquant.rung_allowability import (
    RungAllowabilityError, complete_scientific_price, make_scientific_price_sum,
    qualified_cost_scope, require_quality_scope_alignment,
)
from canonical_quality_fixtures import FAMILY, _row, complete_probe, scope_for, served_scope


def anchor_rows(*, currency=joint_aura_rows.JOINT_CURRENCY, producer="d", upper_seed=7000):
    rows = {}
    for rate, value, source, seed in ((768, 2.0, "d", 7000), (1024, 1.0, producer, upper_seed)):
        name = f"{FAMILY}_R{rate}"
        row = _row("u", name, [value] * 4, complete_probe(producer=source, seed=seed))
        row["quality_scope"] = scope_for(row)
        if currency == "served_kl":
            scope = copy.deepcopy(row["quality_scope"])
            scope["currency"] = currency
            scope["objective"]["currency"] = currency
            row = {"predicted_dloss": 1.0 if rate == 768 else 0.5, "quality_scope": scope}
        rows[name] = row
    return rows


@pytest.mark.parametrize("currency,expected", [(joint_aura_rows.JOINT_CURRENCY, [2., .5]), ("served_kl", [1., .5])])
def test_exact_quantities_keep_their_own_prices(currency, expected):
    rows = anchor_rows(currency=currency)
    assert [complete_scientific_price(row, format_name=name) for name, row in rows.items()] == expected


def validate_lower(rows):
    fmt = f"{FAMILY}_R768"
    return qualified_cost_scope(rows[fmt], family=FAMILY, unit="u", format_name=fmt)


@pytest.mark.parametrize("missing", ["family", "format", "shape", "teacher", "window", "objective",
                                    "source_weight", "activation_contract", "probe_identity", "probe_ids"])
def test_joint_anchor_requires_complete_scope(missing):
    rows = anchor_rows()
    rows[f"{FAMILY}_R768"]["quality_scope"].pop(missing)
    with pytest.raises(ValueError):
        validate_lower(rows)


def test_optional_scope_cannot_bypass_joint_sample_validation():
    rows = anchor_rows()
    rows[f"{FAMILY}_R768"]["predicted_dloss"] = 99.0
    with pytest.raises(ValueError, match="aligned samples"):
        validate_lower(rows)


def test_joint_anchor_binds_its_actual_format_key():
    rows = anchor_rows()
    wrong = _row("u", f"{FAMILY}_R1024", [2.0] * 4, complete_probe())
    wrong["quality_scope"] = scope_for(wrong)
    wrong["quality_scope"]["format"] = f"{FAMILY}_R768"
    rows[f"{FAMILY}_R768"] = wrong
    with pytest.raises(ValueError, match="produced|format"):
        validate_lower(rows)


@pytest.mark.parametrize("seed", [7000, 8000])
def test_dev_mode_keeps_producer_drift_separate_from_sample_changes(monkeypatch, capsys, seed):
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "1")
    left, right = (row["quality_scope"] for row in anchor_rows(producer="e", upper_seed=seed).values())
    if seed == 7000:
        require_quality_scope_alignment(left, right, where="measured anchors")
        assert "[DEV-MODE]" in capsys.readouterr().out
    else:
        with pytest.raises(ValueError, match="probe|sample|coordinate"):
            require_quality_scope_alignment(left, right, where="measured anchors")


def test_corrupt_own_probe_digest_still_refuses_with_optional_scope():
    rows = anchor_rows()
    rows[f"{FAMILY}_R768"]["probe_identity_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="probe identity"):
        validate_lower(rows)


def test_joint_scope_requires_the_actual_sample_evidence():
    rows = anchor_rows()
    del rows[f"{FAMILY}_R768"]["quality_scope"]["joint_anchor"]
    with pytest.raises(RungAllowabilityError, match="joint_anchor"):
        validate_lower(rows)


def test_fused_sum_preserves_prices_and_rechecks_members():
    members = [dict(unit=name, format=f"{FAMILY}_R768",
                    row=dict(quality_scope=served_scope(unit=name), predicted_dloss=price))
               for name, price in (("gate", .25), ("up", .5))]
    total = make_scientific_price_sum(members, format_name="fused")
    assert complete_scientific_price(total, format_name="fused") == .75
    members[1]["row"]["predicted_dloss"] = .125
    with pytest.raises(RungAllowabilityError, match="actual quantities"):
        complete_scientific_price(total)
    del members[1]["row"]["quality_scope"]
    with pytest.raises(RungAllowabilityError, match="cannot mix"):
        make_scientific_price_sum(members, format_name="fused")


def test_scientific_sum_checks_unique_physical_members_on_write_and_read():

    name, row = next(iter(anchor_rows(currency="served_kl").items()))
    member = dict(format=name, unit="u", row=row)
    total = make_scientific_price_sum([member], format_name=name)
    assert complete_scientific_price(total) == 1.0
    with pytest.raises(RungAllowabilityError, match="repeats"):
        make_scientific_price_sum([member, member], format_name=name)
    with pytest.raises(RungAllowabilityError, match="repeats"):
        complete_scientific_price(total | dict(canonical_members=[member, member], predicted_dloss=2.0))
