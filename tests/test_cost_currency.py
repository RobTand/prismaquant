"""The allocator must rank costs in one objective currency."""
from __future__ import annotations

import pytest

from prismaquant.cost_currency import CostCurrencyError, require_run_currency


CURRENCY = "output_mse_under_route_activation_contract"


@pytest.fixture
def campaign_family(monkeypatch):
    from types import SimpleNamespace
    from prismaquant import cost_currency, format_registry as fr

    family = SimpleNamespace(label="fixture", cost_currency=CURRENCY)
    names = {"PQ_FP8_R1024", "PQ_FP4_R896"}
    monkeypatch.setattr(cost_currency, "campaign_currency_families", lambda: (family,))
    monkeypatch.setattr(fr, "format_family_of", lambda fmt: family if fmt in names else None)
    monkeypatch.setattr(fr, "parse_family_rung", lambda fmt: fmt if fmt in names else None)


def _campaign_row():
    return {
        "output_mse": 1e-3,
        "output_mse_measured": True,
        "cost_source": "fixture_measured",
        "currency": CURRENCY,
    }


def _aura_row():
    return {
        "predicted_dloss": 1e-3,
        "weight_mse": 1e-6,
        "cost_currency": "aura_predicted_dloss",
        "cost_source": "production_arm_render",
        "fisher_application_count": 1,
    }


def _payload(cost_mode, rows):
    payload = {"costs": {"u.q_proj": dict(rows)}, "formats": list(rows)}
    if cost_mode is not None:
        payload["provenance"] = {"cost_mode": cost_mode}
    return payload


@pytest.mark.parametrize("fmt", ["NVFP4", "EXL3_K2", "URTQ1_KA3_M0000"])
@pytest.mark.parametrize("mode,reason", [(None, "cost_mode"), ("", "cost_mode"), ("other", "names no objective"),
                                         ("aura", "aura-adjoint")])
def test_real_registry_refuses_foreign_currency(fmt, mode, reason):
    with pytest.raises(CostCurrencyError, match=reason) as error:
        require_run_currency(_payload(mode, {fmt: _campaign_row()}))
    assert f"u.q_proj/{fmt}" in str(error.value)


@pytest.mark.parametrize("currency", [None, [], CURRENCY])
def test_each_explicit_currency_must_match_the_objective(currency):
    rows = {"NVFP4": {"currency": "aura-adjoint"}, "BF16": {"error": "unmeasured", "currency": None}}
    assert require_run_currency(_payload("aura", rows))["rate_rows"] == 1
    rows["EXL3_K2"] = {"currency": currency}
    with pytest.raises(CostCurrencyError, match=r"u.q_proj/EXL3_K2.*cost_mode.*aura.*expected.*aura-adjoint") as error:
        require_run_currency(_payload("aura", rows))
    assert repr(currency) in str(error.value)


def test_unstamped_table_with_campaign_rows_refuses():
    """An unstamped cost table is refused rather than compared against a
    default -- the default is exactly what the aura path would assume."""
    with pytest.raises(CostCurrencyError, match="cost_mode"):
        require_run_currency(_payload(None, {"PQ_FP4_R896": _campaign_row()}))


def test_aura_stamped_table_with_campaign_rows_refuses(campaign_family):
    """The issue's acceptance: an aura run ranks in the KL-adjoint, and an
    output-MSE row is not the same kind of quantity."""
    payload = _payload("aura", {
        "NVFP4": _aura_row(),
        "PQ_FP4_R896": _campaign_row(),
    })
    with pytest.raises(CostCurrencyError, match="aura"):
        require_run_currency(payload)


@pytest.mark.parametrize("mode", ["production-render-score", "production-render"])
def test_render_score_stamped_table_with_campaign_rows_refuses(mode):
    """The render-score objective the campaign measures was removed (#3448),
    in both spellings: its stamp names no objective, so the campaign rows have
    no currency to be ranked in."""
    payload = _payload(mode, {
        "NVFP4": {"output_mse": 2e-3, "output_mse_measured": True},
        "PQ_FP4_R896": _campaign_row(),
    })
    with pytest.raises(CostCurrencyError, match="names no objective"):
        require_run_currency(payload)


def test_stock_tables_are_outside_this_gate_jurisdiction():
    """No campaign-currency row, no refusal -- legacy unstamped stock tables
    keep their behavior; other gates own those rows."""
    assert require_run_currency(
        _payload("aura", {"NVFP4": _aura_row()}))["rate_rows"] == 0
    assert require_run_currency(
        {"costs": {"u": {"NVFP4": _aura_row()}}})["rate_rows"] == 0


def test_a_cost_mode_naming_no_objective_is_refused():
    with pytest.raises(CostCurrencyError, match="grouped-kl"):
        require_run_currency(_payload(
            "grouped-kl", {"PQ_FP4_R896": _campaign_row()}))


def test_the_expected_currency_comes_from_the_stamp_not_the_environment(monkeypatch):
    """`run-pipeline.sh` assigns COST_MODE with `:=` and never exports it,
    so an environment read compares against a default the run may never have
    used. Both directions: the stamp decides, the environment is ignored."""
    aura_stamp = _payload("aura", {"PQ_FP4_R896": _campaign_row()})
    monkeypatch.setenv("COST_MODE", "production-render-score")
    with pytest.raises(CostCurrencyError, match="aura"):
        require_run_currency(aura_stamp)

    monkeypatch.setenv("COST_MODE", "grouped-kl")
    report = require_run_currency(_payload("aura", {"NVFP4": _aura_row()}))
    assert report["cost_mode"] == "aura"
    assert report["expected_currency"] == "aura-adjoint"


def test_allocator_main_refuses_an_aura_table_with_campaign_rows(tmp_path, monkeypatch):
    """Pin the WIRING, not just the helper: deleting the `main()` call site
    must fail this test (cf. `test_allocator_main_enforcement.py`). Drives
    the real `allocator.main()` on a synthetic dense model whose cost table
    is aura-stamped yet carries a campaign-currency row."""
    import pickle
    import sys

    import prismaquant.allocator as alloc

    names = [f"model.layers.{i}.self_attn.o_proj" for i in range(2)]
    stats = {
        n: {"n_params": 4096 * 4096, "shape": [4096, 4096]}
        for n in names
    }
    probe = {"stats": stats, "meta": {"model": None}}
    costs = {
        "costs": {
            n: {
                "NVFP4": _aura_row(),
                "PQ_FP4_R896": _campaign_row(),
            }
            for n in names
        },
        "provenance": {"cost_mode": "aura"},
    }
    probe_p = tmp_path / "probe.pkl"
    cost_p = tmp_path / "cost.pkl"
    probe_p.write_bytes(pickle.dumps(probe))
    cost_p.write_bytes(pickle.dumps(costs))
    monkeypatch.setattr(sys, "argv", [
        "allocator",
        "--probe", str(probe_p),
        "--costs", str(cost_p),
        "--formats", "NVFP4",
        "--target-bits", "8.0",
        "--pareto-targets", "5.0,8.0",
        "--layer-config", str(tmp_path / "layer_config.json"),
        "--pareto-csv", str(tmp_path / "pareto.csv"),
        "--allow-default-profile",
    ])
    with pytest.raises(SystemExit, match="cost currency"):
        alloc.main()


def test_currency_refuses_non_mapping_cost_tables_without_input_changes():
    """A `costs` value that is not a mapping is refused with one exact
    message, and the gate leaves the payload as it was."""
    import copy

    for costs in (None, [], "not a table"):
        payload = {"costs": costs, "provenance": {"cost_mode": "aura"}}
        before = copy.deepcopy(payload)
        with pytest.raises(CostCurrencyError) as excinfo:
            require_run_currency(payload)
        assert str(excinfo.value) == "cost payload carries no 'costs' table"
        assert payload == before


# --- moved from test_cost_currency_missing_stamp.py -----------------------------------
# A campaign format cannot hide from its currency gate by dropping a stamp.

@pytest.mark.parametrize("currency", [None, "", "not-the-campaign-currency"])
@pytest.mark.parametrize("mode", ["production-render-score", "aura"])
def test_campaign_format_requires_its_owned_currency_stamp(currency, mode, campaign_family):
    row = {"output_mse": 1e-4, "output_mse_measured": True}
    if currency is not None:
        row["currency"] = currency
    payload = {
        "provenance": {"cost_mode": mode},
        "costs": {"named.unit": {"PQ_FP8_R1024": row}},
    }
    with pytest.raises(CostCurrencyError, match=r"named\.unit.*currency|currency.*named\.unit"):
        require_run_currency(payload)


def test_error_row_is_not_a_price_requiring_currency(campaign_family):
    payload = {"costs": {"unit": {
        "PQ_FP8_R1024": {"error": "not measured"},
        "BF16": {"predicted_dloss": 0.0},
    }}}
    assert require_run_currency(payload)["rate_rows"] == 0


def test_stock_row_is_not_reclassified_as_campaign_by_a_prefix_guess(campaign_family):
    # The actual grammar, not startswith("PQ_"), owns membership.
    payload = {"costs": {"unit": {"PQ_unrelated": {"output_mse": 1e-4}}}}
    assert require_run_currency(payload)["rate_rows"] == 0


def test_currency_gate_refuses_a_list_as_the_cost_payload():
    with pytest.raises(CostCurrencyError, match="cost payload is not a mapping"):
        require_run_currency([])
