"""Canonical consumer mechanics with a declared pure metadata dependency.

Synthetic tables prove source integration only. They qualify no speed,
weight error, served loss or serving frontier.
"""
from __future__ import annotations

import copy
import json

from functools import cache
from pathlib import Path
from types import MappingProxyType

import pytest

from prismaquant.allocator_contracts import FormatApplicability

from _rung_allowability_producer import ExternalProducer
from prismaquant import allocator
from prismaquant.rung_allowability import RungAllowability, RungAllowabilityError
from prismaquant.tessera_runtime_contract import contract_path

V3FIX = Path(__file__).parent / "fixtures" / "rung_allowability_v3"
FAMILY = "TESSERA_E4M3_K1"
BUILD_ID = "fixture-v3"
DENSE_SHAPE = {"kernel_kind": "dense", "rows": 4, "columns": 8}


def _needs_producer(monkeypatch):
    from prismaquant import rung_allowability
    producer = ExternalProducer(reuse_worker=True)
    monkeypatch.setattr(rung_allowability, "_producer_api", lambda: producer)
    monkeypatch.setenv("PRISMAQUANT_TESSERA_MENU", "research")
    return producer


def _owner(name, monkeypatch, *, format=FAMILY, rule=None):
    producer = _needs_producer(monkeypatch)
    table = json.loads((V3FIX / name).read_text())
    if rule is None:
        rule = {row["rung"]: True for row in table["rungs"]}
    return RungAllowability(
        format, MappingProxyType(dict(table["kernel_build"])),
        table["table_version"], str(V3FIX / name), table, producer,
        MappingProxyType(dict(rule)),
        frozenset(row["rung"] for row in table["rungs"]))


def _mutated(owner, change):
    table = copy.deepcopy(owner._table)
    change(table)
    table["geometry_classes"] = owner._producer.measured_geometry_classes(table)
    return RungAllowability(
        owner.format, owner.kernel_build, owner.table_version,
        owner.source_path, table, owner._producer, owner._rule, owner._rungs)


def test_whole_and_half_rungs_admit_unscoped_and_scoped(monkeypatch):
    whole = _owner("v3-whole.json", monkeypatch)
    assert whole.allows(1024)
    assert whole.allows(1024, scope=dict(DENSE_SHAPE))
    half = _owner("v3-half.json", monkeypatch)
    assert half.allows(896)
    assert half.allows(896, scope=dict(DENSE_SHAPE))


def test_unlisted_rungs_wait_or_follow_the_menu(monkeypatch):
    whole = _owner("v3-whole.json", monkeypatch)
    assert "missing_actual_measurement" in whole.refusal(768)
    # Outside the owning menu is excluded, never an option; R1280 stays a
    # pricing anchor only.
    assert "outside_performant_menu" in whole.refusal(1280)
    assert not whole.allows(1280, scope=dict(DENSE_SHAPE))


def test_listed_fractional_outside_menu_is_excluded(monkeypatch):
    menu = _owner("v3-menu.json", monkeypatch)
    assert menu.allows(1024)
    assert "outside_performant_menu" in menu.refusal(1152)
    assert "outside_performant_menu" in menu.refusal(1152, scope=dict(DENSE_SHAPE))


def test_wrong_shape_and_unresolved_explicit_scope_wait(monkeypatch):
    whole = _owner("v3-whole.json", monkeypatch)
    wrong = {"kernel_kind": "dense", "rows": 7, "columns": 7, "m": 8}
    assert "unmeasured_shape_or_M_scope" in whole.refusal(1024, scope=wrong)
    assert not whole.allows(1024, scope={"rows": 4, "columns": 8})
    assert whole.allows(1024, scope={"kernel_kind": "dense"})
    assert whole.cells_for(kernel_kind="dense", rows=4, columns=8, m=8) == ("dense:c0:M8",)
    assert whole.cells_for(kernel_kind="dense", rows=7, columns=7, m=8) == ()


def test_routed_scope_never_borrows_dense_cells(monkeypatch):
    whole = _owner("v3-whole.json", monkeypatch)
    assert whole.cells_for(kernel_kind="routed", rows=4, columns=8, m=8) == ("routed:c0:M8",)
    assert whole.allows(1024, scope={"kernel_kind": "routed", "rows": 4,
                                     "columns": 8, "m": 8})


def test_v11_rule_still_intersects_the_owner(monkeypatch):
    whole = _owner("v3-whole.json", monkeypatch, rule={})
    assert whole.refusal(1024) == "excluded by the published allowable_rungs rule"


def test_scope_spelling_refuses(monkeypatch):
    whole = _owner("v3-whole.json", monkeypatch)
    with pytest.raises(RungAllowabilityError, match="kernel_kind|structure"):
        whole.refusal(1024, scope={"kernel_kind": "tensor"})
    with pytest.raises(RungAllowabilityError, match="positive integer"):
        whole.refusal(1024, scope={"kernel_kind": "dense", "rows": 0,
                                   "columns": 8, "m": 8})
    with pytest.raises(RungAllowabilityError, match="unknown.*axis"):
        whole.refusal(1024, scope={"kernel_kind": "dense", "qubits": 4})
    with pytest.raises(RungAllowabilityError, match="mapping"):
        whole.refusal(1024, scope=["dense"])


@pytest.mark.parametrize("recipe,expected", [
    ({"z": "雪", "a": "é\n\0"}, br'{"a": "\u00e9\n\u0000", "z": "\u96ea"}'),
    ({"z": -0.0, "a": [True, None]}, b'{"a": [true, null], "z": -0.0}'),
])
def test_scope_recipe_cache_key_keeps_exact_ascii_spaced_bytes(recipe, expected):
    from prismaquant.rung_allowability import _scope_key

    assert _scope_key({"recipe": recipe})[-1].encode("utf-8") == expected
    assert _scope_key({"recipe": dict(reversed(list(recipe.items())))})[-1].encode("utf-8") == expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_scope_recipe_cache_key_still_refuses_nonfinite_values(value):
    from prismaquant.rung_allowability import _scope_key

    with pytest.raises(RungAllowabilityError, match="recipe is not JSON-serialisable"):
        _scope_key({"recipe": {"value": value}})


def _first_row(table, rung):
    return next(row for row in table["rungs"] if row["rung"] == rung)


def test_holds_and_source_refusals_survive_scoping(monkeypatch):
    whole = _owner("v3-whole.json", monkeypatch)

    def hold(table):
        row = _first_row(table, 1024)
        row["anomaly_flags"] = ["quality_failure"]
        row["quality"]["anomaly_flags"] = ["quality_failure"]
    assert "recorded_correctness_hold" in _mutated(whole, hold).refusal(
        1024, scope=dict(DENSE_SHAPE))

    def unsupported(table):
        row = _first_row(table, 1024)
        row["supported"] = False
        row["measurement_status"] = "unsupported"
    assert "recorded_source_refusal" in _mutated(whole, unsupported).refusal(1024)

    def pending(table):
        row = _first_row(table, 1024)
        row["measurement_status"] = "pending"
        row["measurements"] = []
    assert "missing_actual_measurement" in _mutated(whole, pending).refusal(1024)


def test_canonical_time_measured_inherited_and_wait(monkeypatch):
    timing = _owner("v3-timing.json", monkeypatch)
    measured = timing.canonical_time(896, cell_id="dense:c0:M8")
    assert measured["status"] == "measured"
    assert measured["measurement"]["kernel_time_us"] == 10.0
    assert measured["provenance"]["table_version"] == 1
    assert measured["numerical_qualification_inherited"] is False
    assert measured["serving_qualification_inherited"] is False
    dense_measurement = next(m for m in _first_row(timing._table, 896)["measurements"]
                             if m["cell_id"] == "dense:c0:M8")
    identity = timing.class_identity(896, dense_measurement)
    derived = timing.canonical_time(898, cell_id="dense:c0:M8", class_identity=identity)
    assert derived["status"] == "inherited"
    assert derived["kernel_time_us"] == 12.0
    assert derived["anchors"] == [896, 897]
    assert derived["menu_admitted"] is False
    waiting = timing.canonical_time(898, cell_id="dense:c0:M8")
    assert waiting["status"] == "wait"


def test_prev3_tables_wait_for_canonical_timing_but_keep_row_admission(monkeypatch):
    producer = _needs_producer(monkeypatch)
    path = Path(__file__).parent / "fixtures" / "rung_allowability" / FAMILY / "fixture-t8" / "v0001.json"
    table = json.loads(path.read_text())
    owner = RungAllowability(
        FAMILY, MappingProxyType(dict(table["kernel_build"])), 1, str(path),
        table, producer, MappingProxyType({1024: True}), frozenset((1024,)))
    assert owner.canonical_time(1024, cell_id="dense-1")["reason"] == "canonical_timing_requires_v3_table"
    assert owner.cells_for(kernel_kind="dense", rows=1, columns=1, m=1) == ()
    assert owner.allows(1024)
    assert not owner.allows(1024, scope=dict(DENSE_SHAPE))


def _anchor(unit="u", currency="served_kl", validated=True, **extra):
    from canonical_quality_fixtures import served_scope
    return served_scope(unit=unit, currency=currency, validated=validated, **extra)


def test_chord_is_exact_between_qualified_anchors(monkeypatch):
    half = _owner("v3-half.json", monkeypatch)
    result = half.chord_quality(896, lower_rung=768, upper_rung=1024,
                                lower_value=1.0, upper_value=0.5,
                                lower_scope=_anchor(), upper_scope=_anchor(rate=1024))
    assert result["value"] == 0.75
    assert result["fraction"] == 0.5
    assert result["anchors"] == [768, 1024]
    assert result["provenance"]["currency"] == "served_kl"
    assert result["provenance"]["quality_scope"]["teacher"] == _anchor()["teacher"]


@pytest.mark.parametrize("lower,upper,match", [
    (_anchor(validated=False), _anchor(rate=1024), "not validated"),
    (_anchor(currency="weight_sse"), _anchor(rate=1024), "currency"),
    (_anchor(unit="v"), _anchor(rate=1024), "unit"),
    (_anchor(calibration="a" * 64), _anchor(rate=1024, calibration="b" * 64), "calibration"),
    (_anchor(), {**_anchor(rate=1024), "family": "TESSERA_BF16_K1"}, "another format"),
])
def test_chord_withholds_unqualified_anchors(monkeypatch, lower, upper, match):
    half = _owner("v3-half.json", monkeypatch)
    with pytest.raises(RungAllowabilityError, match=match):
        half.chord_quality(896, lower_rung=768, upper_rung=1024,
                           lower_value=1.0, upper_value=0.5,
                           lower_scope=lower, upper_scope=upper)


def test_chord_withholds_bad_values_and_intervals(monkeypatch):
    half = _owner("v3-half.json", monkeypatch)
    with pytest.raises(RungAllowabilityError, match="number"):
        half.chord_quality(896, lower_rung=768, upper_rung=1024,
                           lower_value=True, upper_value=0.5,
                           lower_scope=_anchor(), upper_scope=_anchor(rate=1024))
    with pytest.raises(RungAllowabilityError, match="interval"):
        half.chord_quality(769, lower_rung=768, upper_rung=769,
                           lower_value=1.0, upper_value=0.5,
                           lower_scope=_anchor(), upper_scope=_anchor(rate=769))


def test_canonical_times_keep_raw_kernel_provenance(monkeypatch):
    from prismaquant import shape_runtime_prices as prices
    whole = _owner("v3-whole.json", monkeypatch)
    canonical = prices.canonical_rung_times(whole, 1024, kernel_kind="dense",
                                            rows=4, columns=8, m=8)
    assert canonical["cells"] == ["dense:c0:M8"]
    assert canonical["times"][0]["status"] == "measured"
    assert canonical["times"][0]["measurement"]["kernel_time_us"] == 10.0
    assert canonical["times"][0]["numerical_qualification_inherited"] is False


def test_candidate_seam_threads_scope(monkeypatch):
    from prismaquant import allocator_candidates as candidates
    whole = _owner("v3-whole.json", monkeypatch)
    rung_allowability = {FAMILY: whole}
    name = f"{FAMILY}_R1024"
    assert candidates.candidate_rung_admission(
        name, target_profile="research", rung_allowability=rung_allowability,
        allowability_scope=dict(DENSE_SHAPE)).admits("research")
    assert not candidates.candidate_rung_admission(
        name, target_profile="research", rung_allowability=rung_allowability,
        allowability_scope={"kernel_kind": "dense", "rows": 7, "columns": 7,
                            "m": 8}).admits("research")
    assert candidates.candidate_rung_admission(
        name, target_profile="research",
        rung_allowability=rung_allowability).admits("research")


def test_final_check_threads_per_unit_scope(monkeypatch):
    from prismaquant import allocator_candidates as candidates
    whole = _owner("v3-whole.json", monkeypatch)
    assignment = {"u": f"{FAMILY}_R1024"}
    candidates.require_assignment_rung_allowability(
        assignment, target_profile="research",
        rung_allowability={FAMILY: whole},
        allowability_scope_by_unit={"u": dict(DENSE_SHAPE)})
    with pytest.raises(ValueError, match="not allocation-eligible"):
        candidates.require_assignment_rung_allowability(
            assignment, target_profile="research",
            rung_allowability={FAMILY: whole},
            allowability_scope_by_unit={"u": {"kernel_kind": "dense", "rows": 7,
                                              "columns": 7, "m": 8}})


def _allocator_mtp_inputs(tmp_path, payload, *, rate=896, runtime_image=None):
    from test_glm_mtp_selection import _write_payload
    from types import SimpleNamespace

    target = SimpleNamespace(context=lambda structure: _serving_context(structure, runtime_image))
    profile = SimpleNamespace(structure_spec=lambda: {}, packed_expert_format_group=lambda name: None,
        per_expert_moe_regex=lambda: None, per_expert_mtp_regex=lambda: None)
    cost, constants = _write_payload(tmp_path, payload)
    args = SimpleNamespace(mtp_joint_cost=cost, mtp_byte_budget=501, mtp_serve_constants=constants,
        mtp_acceptance_points=None, mtp_formats=f"{FAMILY}_R{rate}", mtp_regime=8,
        mtp_tensor_parallel=1, mtp_routing=None)
    return args, target, profile


def test_allocator_mtp_uses_the_same_scoped_input(tmp_path, monkeypatch):
    from prismaquant import format_registry as registry

    payload, unit = _direct_mtp_payload(896)
    owner = _cost_owner(monkeypatch, shape=(64, 128))
    monkeypatch.setattr(registry, "format_is_producer_eligible", lambda *a, **k: True)
    args, target, profile = _allocator_mtp_inputs(tmp_path, payload)
    _, selected = allocator._select_mtp(args, serving_target=target, profile=profile,
        rung_allowability={FAMILY: owner}, target_profile="research")
    assert selected["assignment"] == {unit: f"{FAMILY}_R896"}
    assert selected["rung_allowability_scopes"][unit]["m"] == 8
    args.mtp_regime = 9
    with pytest.raises(SystemExit) as refused:
        allocator._select_mtp(args, serving_target=target, profile=profile,
            rung_allowability={FAMILY: owner}, target_profile="research")
    assert refused.value.code == 2


def test_allocator_mtp_requires_the_exact_packaged_tessera_contract(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PRISMAQUANT_TESSERA_DEV_PIN", raising=False)
    monkeypatch.setenv("PRISMAQUANT_TESSERA_MENU", "attested")
    payload, unit = _direct_mtp_payload(
        1024, unit="model.language_model.layers.45.mlp.shared_experts.gate_proj")
    fmt = f"{FAMILY}_R1024"
    payload["costs"][unit] = {fmt: payload["costs"][unit][fmt]}
    image = ("localhost/prismaquant/spark-vllm-nccl230@sha256:"
             "5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a")
    args, target, profile = _allocator_mtp_inputs(tmp_path, payload, rate=1024, runtime_image=image)
    _, selected = allocator._select_mtp(args, serving_target=target, profile=profile,
        target_profile="research")
    assert selected["assignment"] == {unit: fmt}
    assert selected["resident_bytes"] == 500

    changed = tmp_path / "runtime_contract.json"
    changed.write_bytes(contract_path().read_bytes() + b"\n")
    monkeypatch.setattr("prismaquant.tessera_runtime_contract.contract_path", lambda: changed)
    with pytest.raises(SystemExit) as refused:
        allocator._select_mtp(args, serving_target=target, profile=profile, target_profile="research")
    assert refused.value.code == 2
    assert "empty menu" in capsys.readouterr().err


def _serving_context(structure, runtime_image=None):
    from prismaquant.lane_eligibility import ServingContext
    return ServingContext(platform="sm_121", structure=structure, residency="resident",
                          runtime_image=runtime_image or "localhost/test@sha256:" + "0" * 64,
                          execution_mode="eager")


def test_body_builder_scopes_per_unit_shape(monkeypatch):
    from prismaquant import allocator_candidates as candidates, format_registry as registry
    whole = _owner("v3-whole.json", monkeypatch)
    monkeypatch.setenv("PRISMAQUANT_TESSERA_MENU", "research")
    monkeypatch.setattr(candidates, "check_stats_format_applicability",
                        lambda *a, **k: FormatApplicability(True))
    spec = registry.get_format(f"{FAMILY}_R1024")
    stats = {"good": {"in_features": 8, "out_features": 4, "n_params": 32},
             "bad": {"in_features": 7, "out_features": 7, "n_params": 49}}
    costs = {name: {spec.name: {"predicted_dloss": 0.1}} for name in stats}
    contexts = {name: _serving_context("dense") for name in stats}
    built = candidates.build_candidates({"good": stats["good"]}, costs, [spec], target_profile="research",
                                        context_by_unit=contexts,
                                        rung_allowability={FAMILY: whole}).candidates
    assert set(built) == {"good"}
    with pytest.raises(ValueError, match="no serving-eligible"):
        candidates.build_candidates(stats, costs, [spec], target_profile="research",
            context_by_unit=contexts, rung_allowability={FAMILY: whole}).candidates


def test_t4_family_waits_without_invented_admission(monkeypatch):
    t4 = _owner("v3-t4wait.json", monkeypatch, format="TESSERA_E2M1_K2")
    assert t4.refusal(128) != ""
    assert not t4.allows(128, scope={"kernel_kind": "dense", "rows": 1,
                                     "columns": 1, "m": 8})


@pytest.mark.parametrize("scope", [
    {"kernel_kind": "dense", "rows": 4},
    {"kernel_kind": "dense", "rows": 4, "columns": 8, "routing": "none"},
    {"activation_contract": "wrong"},
    {"recipe": {"body": "wrong"}},
])
def test_explicit_unresolved_scope_never_broadens(monkeypatch, scope):
    from prismaquant.allocator_candidates import candidate_rung_admission
    whole = _owner("v3-whole.json", monkeypatch)
    admission = candidate_rung_admission(f"{FAMILY}_R1024", target_profile="research",
        rung_allowability={FAMILY: whole}, allowability_scope=scope)
    assert not admission.admits("research")


def test_legacy_producer_needs_only_original_api(tmp_path, monkeypatch):
    import shutil
    import sys
    import types
    from prismaquant import rung_allowability as consumer
    from prismaquant.lane_eligibility import load_published_formats
    from _rung_allowability_producer import ExternalProducer
    original = ExternalProducer(reuse_worker=True)
    legacy = types.SimpleNamespace(**{name: getattr(original, name) for name in
        ("validate_index", "validate_table", "admit_rung")})
    import tessera
    monkeypatch.setattr(tessera, "rung_allowability", legacy, raising=False)
    monkeypatch.setitem(sys.modules, "tessera.rung_allowability", legacy)
    root = tmp_path / "publication"
    shutil.copytree(Path(__file__).parent / "fixtures" / "rung_allowability", root)
    table = json.loads((root / FAMILY / "fixture-t8" / "v0001.json").read_text())
    owner = consumer.load_rung_allowability(root,
        format_entry=load_published_formats(contract_path=contract_path())[FAMILY],
        expected_kernel_build=table["kernel_build"])
    assert owner.allows(1024)
    assert not owner.allows(1026)


@cache
def _cost_table_json(shape):
    table = json.loads((V3FIX / "v3-timing.json").read_text())
    table["scope"]["rung_max"] = 1024
    pending = _first_row(table, 898)
    table["rungs"].extend({**pending, "rung": rung} for rung in range(899, 1024))
    table["rungs"].append(_first_row(json.loads((V3FIX / "v3-whole.json").read_text()), 1024))
    if shape is not None:
        evidence = [m["evidence"] for row in table["rungs"] for m in row["measurements"]]
        for entry in table["scope"]["shapes"] + evidence:
            entry["rows"], entry["columns"] = shape
    table["geometry_classes"] = ExternalProducer(reuse_worker=True).measured_geometry_classes(table)
    return json.dumps(table)


def _cost_owner(monkeypatch, *, shape=None):
    producer = _needs_producer(monkeypatch)
    table = json.loads(_cost_table_json(shape))
    rungs = {row["rung"]: True for row in table["rungs"]}
    return RungAllowability(FAMILY, MappingProxyType(dict(table["kernel_build"])),
        1, "synthetic cost mechanics", table, producer, MappingProxyType(rungs), frozenset(rungs))


def _body_costs(unit="u"):
    return {unit: {
        f"{FAMILY}_R768": {"predicted_dloss": 1.0, "quality_scope": _anchor(unit=unit)},
        f"{FAMILY}_R1024": {"predicted_dloss": 0.5, "quality_scope": _anchor(unit=unit, rate=1024)},
        f"{FAMILY}_R896": {"predicted_dloss": 999.0}}}


def test_body_prices_the_qualified_chord_and_exact_fractional_bytes(monkeypatch):
    from prismaquant import allocator_candidates as candidates, format_registry as registry
    owner = _cost_owner(monkeypatch)
    monkeypatch.setattr(candidates, "check_stats_format_applicability",
                        lambda *a, **k: FormatApplicability(True))
    stats = {"u": {"in_features": 8, "out_features": 4, "n_params": 32, "unit_structure": "dense"}}
    specs = [registry.get_format(f"{FAMILY}_R{rung}") for rung in (896, 1024)]
    costs = _body_costs()
    build = candidates.build_candidates(stats, costs, specs, target_profile="research",
        rung_allowability={FAMILY: owner}, allowability_m=8)
    built = build.candidates
    by_format = {item.fmt: item for item in built["u"]}
    half = by_format[f"{FAMILY}_R896"]
    whole = by_format[f"{FAMILY}_R1024"]
    assert half.predicted_dloss == 0.75
    assert costs["u"][half.fmt]["predicted_dloss"] == 999.0
    from prismaquant.priced_cell import cost_entry_predicted_dloss, resolve_cost_row
    row, row_format = resolve_cost_row(build.cost_rows["u"], half.fmt)
    assert row_format == half.fmt
    assert cost_entry_predicted_dloss(stats["u"], row, format_name=half.fmt) == 0.75
    assert type(half.memory_bytes) is int and half.memory_bytes < whole.memory_bytes
    assert half.memory_bytes == candidates.serialized_candidate_payload(specs[0], (4, 8), qname="u")[0]
    scope = stats["u"]["_rung_allowability_scope_by_format"][half.fmt]
    assert (scope["rows"], scope["columns"], scope["m"]) == (4, 8, 8)
    assert scope["activation_contract"] == "fp8_per_token_dynamic"
    assert scope["recipe"] == _first_row(owner._table, 896)["measurements"][0]["geometry"]["recipe"]
    assert build.cost_rows["u"][half.fmt]["canonical_quality"]["numerical_qualification_inherited"] is False
    with pytest.raises(ValueError, match="no serving-eligible"):
        candidates.build_candidates(stats, _body_costs(), specs, target_profile="research",
            rung_allowability={FAMILY: owner}, allowability_m=9).candidates


def test_final_scope_retains_rank_local_shape_m_activation_and_recipe(monkeypatch):
    from prismaquant import allocator, allocator_candidates as candidates
    owner = _owner("v3-whole.json", monkeypatch)
    unit = "expert.gate_proj"
    assignment = {unit: f"{FAMILY}_R1024"}
    stats = {unit: {"out_features": 8, "in_features": 8, "n_params": 64, "unit_structure": "dense"}}
    scopes = allocator._final_allowability_scopes(assignment, None, stats, {FAMILY: owner},
        m=8, tensor_parallel=2)
    assert (scopes[unit]["rows"], scopes[unit]["columns"], scopes[unit]["m"]) == (4, 8, 8)
    candidates.require_assignment_rung_allowability(assignment, target_profile="research",
        rung_allowability={FAMILY: owner}, allowability_scope_by_unit=scopes)
    scopes[unit]["activation_contract"] = "wrong"
    with pytest.raises(ValueError, match="activation"):
        candidates.require_assignment_rung_allowability(assignment, target_profile="research",
            rung_allowability={FAMILY: owner}, allowability_scope_by_unit=scopes)


def _shape_price_fixture():
    from dataclasses import replace
    from lane_table_fixtures import set_cell_census
    from prismaquant import lane_eligibility as lane, shape_runtime_prices as prices
    from test_shape_runtime_prices import (_payload, _doc, _row, DENSE_E4M3, SCOPE, COMMIT, SHA)
    payload = _payload()
    for cell in payload["lane_eligibility"]["cells"]:
        if cell["family"] == FAMILY and cell["structure"] == "dense":
            set_cell_census(payload, cell, [896, 897, 1024])
    eligibility = lane._parse_table(payload["lane_eligibility"], payload["formats"], "", COMMIT, SHA,
        native_extensions=payload["native_extensions"])
    doc = _doc([_row("dense", "4x8", FAMILY, 897, 8, DENSE_E4M3, (0.023, 0.024, 0.025)),
                _row("dense", "4x8", FAMILY, 1024, 8, DENSE_E4M3, (0.049, 0.05, 0.051))],
               regimes=(8,), tensor_parallel=1)
    table = prices.admit_shape_table(prices.parse_shape_table(doc),
        scope=replace(SCOPE, tensor_parallel=1), eligibility=eligibility)
    return table, {row["family"]: row for row in payload["formats"]}


def test_actual_pact_resources_use_reconciled_class_costs_and_exact_budget(monkeypatch):
    from prismaquant import allocator_candidates as candidates, format_registry as registry
    from prismaquant import shape_runtime_prices as prices, pact_hull
    owner = _cost_owner(monkeypatch)
    monkeypatch.setattr(candidates, "check_stats_format_applicability",
                        lambda *a, **k: FormatApplicability(True))
    stats = {"u": {"in_features": 8, "out_features": 4, "n_params": 32, "unit_structure": "dense"}}
    specs = [registry.get_format(f"{FAMILY}_R{rung}") for rung in (896, 1024)]
    built = candidates.build_candidates(stats, _body_costs(), specs, target_profile="research",
        rung_allowability={FAMILY: owner}, allowability_m=8).candidates
    table, formats = _shape_price_fixture()
    members = {("u", option.fmt): {"u": option.fmt} for option in built["u"]}
    pricing = prices.build_shape_runtime_resources(table, built, option_members=members,
        member_shapes={"u": (4, 8)}, member_structure={"u": "dense"}, regime_m=8,
        published_formats=formats, rung_allowability={FAMILY: owner})
    half_key = ("u", f"{FAMILY}_R896")
    assert pricing.resources[half_key].prefill_ms == pytest.approx(0.02)
    assert pricing.prefill[half_key].source == "canonical_class"
    assert pricing.prefill[half_key].canonical["serving_qualification_inherited"] is False
    assert pricing.prefill[half_key].canonical["canonical_target"][0]["kernel_time_us"] == 10.0
    half_bytes = next(c.memory_bytes for c in built["u"] if c.fmt == half_key[1])
    budget = half_bytes + 1
    times = {key: value.prefill_ms for key, value in pricing.resources.items()}
    menu = pricing.time_candidates(built)
    hull = pact_hull.dichotomic_lower_hull(menu, times, max_memory_bytes=budget)
    assert all(dict(point.assignment) == {"u": half_key[1]} for point in hull.vertices)
    assert all(point.memory_bytes == half_bytes for point in hull.vertices)
    assert budget - hull.vertices[0].memory_bytes == 1
    assert pricing.gap_report()["canonical_prices"]
    def donor_hold(table):
        row = _first_row(table, 897)
        row["anomaly_flags"] = row["quality"]["anomaly_flags"] = ["quality_failure"]
    held = _mutated(owner, donor_hold)
    held_table = prices.build_shape_runtime_resources(table, built, option_members=members,
        member_shapes={"u": (4, 8)}, member_structure={"u": "dense"}, regime_m=8,
        published_formats=formats, rung_allowability={FAMILY: held})
    assert half_key not in held_table.resources


def test_real_surface_prediction_uses_the_qualified_neighbour_chord(monkeypatch):
    from prismaquant.tessera_rate_surface import TesseraRateSurface
    owner = _owner("v3-half.json", monkeypatch)
    surface = TesseraRateSurface("u", FAMILY, "tight_offset", "served_kl", (768, 1024),
        (1.0, 0.5), (0.1, 0.1), allowability=owner,
        anchor_scopes={768: _anchor(), 1024: _anchor(rate=1024)})
    assert surface.predict(896) == 0.75
    assert surface.predict(768) == 1.0
    with pytest.raises(RungAllowabilityError, match="screen"):
        owner.chord_cost(f"{FAMILY}_R896", unit="u", costs={
            f"{FAMILY}_R768": {"predicted_dloss": 1.0, "quality_scope": _anchor(currency="weight_sse")},
            f"{FAMILY}_R1024": {"predicted_dloss": 0.5, "quality_scope": _anchor(rate=1024, currency="weight_sse")}})



def test_independent_mtp_selector_uses_chord_prices_and_bound_wire_bytes(monkeypatch):
    from prismaquant.glm_mtp_selection import select_mtp_rungs, _recompute_recorded_quality
    from test_glm_mtp_selection import _row, _probe, ROUTED, PARAMS, CONSTANTS
    owner = _cost_owner(monkeypatch, shape=(64, 128))
    unit = ROUTED[0]
    from canonical_quality_fixtures import scope_for
    probe = _probe()
    probe.update(calibration_shape=[512, 512], token_scope="all")
    rows = {f"{FAMILY}_R{rate}": _row(unit, f"{FAMILY}_R{rate}", [value] * 4, probe)
            for rate, value in ((768, 2.0), (896, 10.0), (1024, 1.0))}
    for row in rows.values():
        row["quality_scope"] = scope_for(row)
    wire = {f"{FAMILY}_R{rate}": value for rate, value in ((768, 400), (896, 500), (1024, 600))}
    payload = {"schema": "prismaquant.glm_mtp_cost.v1", "mtp_layer": 45,
        "groups": {"g": [unit]}, "params": {unit: PARAMS}, "source_dtype": {unit: "bfloat16"},
        "costs": {unit: rows}, "wire_bytes": {unit: wire}}
    record = select_mtp_rungs(payload, byte_budget=501, constants=CONSTANTS,
        formats=[f"{FAMILY}_R896", f"{FAMILY}_R1024"], rung_allowability={FAMILY: owner},
        stats={unit: {"unit_structure": "dense"}}, allowability_m=8)
    assert record["assignment"] == {unit: f"{FAMILY}_R896"}
    assert record["E"] == 1.25
    assert record["resident_bytes"] == 500
    assert record["byte_budget"] - record["resident_bytes"] == 1
    quality = record["canonical_quality"]
    assert _recompute_recorded_quality(payload, quality)[unit][f"{FAMILY}_R896"]["predicted_dloss"] == 1.25
    quality[unit][f"{FAMILY}_R896"]["value"] = 2.0
    with pytest.raises(ValueError, match="actual bound anchors"):
        _recompute_recorded_quality(payload, quality)


def test_canonical_densify_keeps_fractional_bytes_and_withholds_unadmitted_rates(monkeypatch):
    from prismaquant.tessera_rate_surface import TesseraRateSurface, densify_rate_surface
    owner = _owner("v3-half.json", monkeypatch)
    def actual_shape(table):
        for shape in table["scope"]["shapes"]:
            shape["rows"], shape["columns"] = 64, 256
        for row in table["rungs"]:
            for measurement in row["measurements"]:
                measurement["evidence"]["rows"], measurement["evidence"]["columns"] = 64, 256
    owner = _mutated(owner, actual_shape)
    surface = TesseraRateSurface("u", FAMILY, "tight", "served_kl", (768, 1024),
        (1.0, 0.5), (0.1, 0.1), allowability=owner,
        anchor_scopes={768: _anchor(shape=(64, 256)), 1024: _anchor(rate=1024, shape=(64, 256))})
    built = densify_rate_surface(surface, (64, 256), q256_values=[896, 1024, 1280],
        allowability_scope={"kernel_kind": "dense", "m": 8})
    assert [candidate.body_rate_q256 for candidate in built] == [896]
    assert built[0].predicted_dloss_mean == 0.75
    assert type(built[0].memory_bytes) is int



def test_missing_qualified_chord_never_drops_the_actual_unit(monkeypatch):
    from prismaquant import allocator_candidates as candidates, format_registry as registry
    owner = _cost_owner(monkeypatch)
    monkeypatch.setattr(candidates, "check_stats_format_applicability",
                        lambda *a, **k: FormatApplicability(True))
    stats = {"u": {"in_features": 8, "out_features": 4, "n_params": 32, "unit_structure": "dense"}}
    fmt = f"{FAMILY}_R896"
    with pytest.raises(ValueError, match="canonical quality waits"):
        candidates.build_candidates(stats, {"u": {fmt: {"predicted_dloss": 5.0}}},
            [registry.get_format(fmt)], target_profile="research", rung_allowability={FAMILY: owner}).candidates


def test_explicit_candidate_index_uses_actual_schema_without_active_index_changes(tmp_path):
    import shutil
    from prismaquant.rung_allowability import load_rung_allowability
    from _rung_publication import FIXTURE, _formats
    root = tmp_path / "publication"
    shutil.copytree(FIXTURE, root)
    active = (root / "index.json").read_bytes()
    table = json.loads((V3FIX / "v3-timing.json").read_text())
    (root / "v3-timing.json").write_text(json.dumps(table))
    candidate = root / "index.v3-candidate.json"
    candidate.write_text(json.dumps({"schema": "fleet.rung_allowability.index.v2", "formats": {
        FAMILY: {"kernel_builds": {table["kernel_build"]["id"]: {"current_version": 1,
            "versions": {"1": {"path": "v3-timing.json", "table_schema": table["schema"],
                                 "table_status": table["table_status"]}}}}}}}))
    owner = load_rung_allowability(candidate, format_entry=_formats()[FAMILY],
        expected_kernel_build=table["kernel_build"])
    assert owner.scoped
    assert owner.allows(896, scope={"kernel_kind": "dense", "rows": 4, "columns": 8, "m": 8})
    assert "outside_performant_menu" in owner.refusal(1280, scope=DENSE_SHAPE)
    price = owner.chord_cost(f"{FAMILY}_R1152", unit="u", costs={
        f"{FAMILY}_R{q}": {"predicted_dloss": value, "quality_scope": _anchor(rate=q)}
        for q, value in [(1024, 1.0), (1280, 0.5)]})
    assert price["canonical_quality"]["anchors"] == [1024, 1280]
    assert price["predicted_dloss"] == 0.75
    assert owner.provenance()["index_source_path"] == str(candidate)
    assert (root / "index.json").read_bytes() == active



def test_unknown_parallel_cut_waits_and_invalid_known_cut_refuses(monkeypatch):
    owner = _owner("v3-whole.json", monkeypatch)
    scope = owner.scope_for_unit(f"{FAMILY}_R1024", unit="attention.q_proj",
        shape=(4, 8), structure="dense", m=8, tensor_parallel=2)
    assert not owner.allows(1024, scope=scope)
    with pytest.raises(ValueError, match="not divisible"):
        owner.scope_for_unit(f"{FAMILY}_R1024", unit="expert.gate_proj",
            shape=(5, 8), structure="dense", m=8, tensor_parallel=2)


def _direct_mtp_payload(rate, *, unit=None):
    from test_glm_mtp_selection import _row, _probe, ROUTED, PARAMS
    from canonical_quality_fixtures import scope_for
    unit = unit or ROUTED[0]
    probe = _probe()
    probe.update(calibration_shape=[512, 512], token_scope="all")
    rows = {f"{FAMILY}_R{rung}": _row(unit, f"{FAMILY}_R{rung}", [value] * 4, probe)
            for rung, value in ((768, 2.0), (1024, 1.0), (1280, 0.5))}
    for row in rows.values():
        row["quality_scope"] = scope_for(row)
    payload = {"schema": "prismaquant.glm_mtp_cost.v1", "mtp_layer": 45,
        "groups": {"g": [unit]}, "params": {unit: PARAMS}, "source_dtype": {unit: "bfloat16"},
        "costs": {unit: rows}, "wire_bytes": {unit: {f"{FAMILY}_R{rate}": 500}}}
    return payload, unit


@pytest.mark.parametrize("native", [None, lambda _unit, _rung: True], ids=["absent", "always_true"])
@pytest.mark.parametrize("problem", ["held", "unmeasured", "outside_menu", "missing_structure",
    "missing_m", "missing_routing", "wrong_m", "wrong_shape", "wrong_routing", "unknown_parallel_cut"])
def test_direct_mtp_canonical_admission_cannot_be_bypassed(monkeypatch, problem, native):
    from prismaquant.glm_mtp_selection import select_mtp_rungs
    from test_glm_mtp_selection import CONSTANTS, PARAMS
    rate = 1280 if problem == "outside_menu" else 896
    payload, unit = _direct_mtp_payload(rate)
    owner = _cost_owner(monkeypatch, shape=(64, 128))
    if problem in {"held", "unmeasured"}:
        def change(table):
            row = _first_row(table, rate)
            if problem == "held":
                row["anomaly_flags"] = row["quality"]["anomaly_flags"] = ["quality_failure"]
            else:
                row["measurement_status"], row["measurements"] = "pending", []
        owner = _mutated(owner, change)
    stats = {unit: {"unit_structure": "dense"}}
    if problem == "missing_structure":
        stats = None
    if problem == "missing_routing":
        stats[unit]["unit_structure"] = "routed_moe"
    if problem == "wrong_routing":
        stats[unit]["routing"] = "unknown"
    if problem == "wrong_shape":
        # Supplied dimensions must not replace the actual measured shape.
        def other_shape(table):
            for shape in table["scope"]["shapes"]:
                shape["rows"] = 32
            for row in table["rungs"]:
                for measurement in row["measurements"]:
                    measurement["evidence"]["rows"] = 32
        owner = _mutated(owner, other_shape)
        stats[unit].update(out_features=32, in_features=128)
    kwargs = dict(byte_budget=501, constants=CONSTANTS, rung_allowability={FAMILY: owner},
        eligible=native, stats=stats,
        allowability_m=None if problem == "missing_m" else 9 if problem == "wrong_m" else 8,
        allowability_tensor_parallel=2 if problem == "unknown_parallel_cut" else 1)
    with pytest.raises(ValueError, match="no rung fits"):
        select_mtp_rungs(payload, **kwargs)
    kwargs["byte_budget"] = 2 * PARAMS
    selected = select_mtp_rungs(payload, **kwargs)
    assert selected["assignment"] == {unit: "BF16"}
    assert selected["resident_bytes"] == 2 * PARAMS
    assert selected["E"] == 0.0
    assert selected["unattested_rungs"] == {f"{FAMILY}_R{rate}": 1}


@pytest.mark.parametrize("rate", [896, 1024])
@pytest.mark.parametrize("structure,world", [("dense", 1), ("routed_moe", 1), ("routed_moe", 2)])
def test_direct_mtp_allowed_scope_and_native_gate_intersect(monkeypatch, rate, structure, world):
    from prismaquant.glm_mtp_selection import select_mtp_rungs
    from test_glm_mtp_selection import CONSTANTS, PARAMS
    payload, unit = _direct_mtp_payload(rate)
    owner = _cost_owner(monkeypatch, shape=(64, 128))
    if world == 2:
        def rank_shape(table):
            for shape in table["scope"]["shapes"]:
                shape["rows"] = 32
            for row in table["rungs"]:
                for measurement in row["measurements"]:
                    measurement["evidence"]["rows"] = 32
        owner = _mutated(owner, rank_shape)
    name = f"{FAMILY}_R{rate}"
    routing = "balanced" if structure == "routed_moe" else None
    kwargs = dict(byte_budget=501, constants=CONSTANTS, rung_allowability={FAMILY: owner},
        stats={unit: {"unit_structure": structure, "routing": routing}},
        allowability_m=8, allowability_tensor_parallel=world)
    selected = select_mtp_rungs(payload, **kwargs, eligible=lambda _unit, _rung: True)
    assert selected["assignment"] == {unit: name}
    assert (selected["resident_bytes"], selected["E"]) == (500, 1.25 if rate == 896 else 0.5)
    scope = selected["rung_allowability_scopes"][unit]
    assert (scope["kernel_kind"], scope["rows"], scope["columns"], scope["m"]) == (structure, 64 // world, 128, 8)
    assert scope["routing"] == routing
    assert scope["activation_contract"] == "fp8_per_token_dynamic"
    assert scope["recipe"] == owner.scope_for_unit(name, unit=unit, shape=(64, 128),
        structure=structure, m=8, tensor_parallel=world, routing=routing)["recipe"]
    kwargs["byte_budget"] = 2 * PARAMS
    refused = select_mtp_rungs(payload, **kwargs, eligible=lambda _unit, _rung: False)
    assert refused["assignment"] == {unit: "BF16"}
    assert refused["unattested_rungs"] == {name: 1}



T4 = "TESSERA_E2M1_K2"


@pytest.fixture
def native_tcq(monkeypatch):
    from prismaquant.lane_eligibility import load_published_formats
    from prismaquant.rung_allowability import load_rung_allowability
    from tessera.rung_allowability import E2M1_K2_PERFORMANT_MENU
    monkeypatch.setenv("PRISMAQUANT_TESSERA_MENU", "research")
    build = dict(id=E2M1_K2_PERFORMANT_MENU["kernel_build_id"], architecture="sm_121",
                 library_variant="native_span2", activation_contract=E2M1_K2_PERFORMANT_MENU["activation_contract"])
    return load_rung_allowability(V3FIX / "t4_consumer",
        format_entry=load_published_formats(contract_path=contract_path())[T4], expected_kernel_build=build)


@pytest.mark.parametrize("kind,rows,routing,cell", [
    ("dense", 4096, "none", "dense:o_proj:M1"),
    ("routed_moe", 1024, "balanced", "routed:gate_up:M1"),
])
def test_native_tcq_only_admits_the_measured_wire_and_cell(native_tcq, kind, rows, routing, cell):
    from prismaquant import allocator_candidates as candidates
    from tessera.export import TCQ_RECIPE
    name = f"{T4}_R896"
    scope = dict(kernel_kind=kind, rows=rows, columns=4096, m=1, routing=routing,
                 activation_contract=native_tcq.kernel_build["activation_contract"], recipe=TCQ_RECIPE.to_config())
    assert native_tcq.allows(896, scope=scope)
    timing = native_tcq.canonical_time(896, cell_id=cell)
    assert timing["measurement"]["kernel_time_us"] == 10
    decode = timing["measurement"]["geometry"]["decode_width"]
    assert (decode["run_widths"], decode["arity"]) == ([7], 2)
    assert not timing["serving_qualification_inherited"]
    assert not timing["native_qualification_inherited"]
    options = dict(target_profile="research", rung_allowability={T4: native_tcq})
    admitted = candidates.candidate_rung_admission(name, allowability_scope=scope, **options)
    assert admitted.admits("research") and not admitted.admits("attested")
    cells = json.loads(contract_path().read_text())["lane_eligibility"]["cells"]
    image = next(c["runtime"]["image"] for c in cells if c["family"] == T4 and c["structure"] == kind)
    context = _serving_context(kind, runtime_image=image)
    bound = candidates.candidate_rung_admission(name, allowability_scope=scope, serving_context=context, **options)
    assert not bound.admits("attested")
    assert not bound.measured_allowable
    assert "differs from the served wire" in bound.detail
    served_scope = native_tcq.scope_for_unit(
        name, unit="u", shape=(rows, 4096), structure=kind, m=1, routing=routing)
    assert served_scope["recipe"]["body"] == "window"
    perturbations = [
        (768, {}, "unlisted rung; performance_admission_not_established"),
        (896, {"m": None}, "unmeasured_shape_or_M_scope"),
        (896, {"recipe": None}, "unmeasured_recipe_scope"),
        (896, {"recipe": served_scope["recipe"]}, "unmeasured_recipe_scope"),
        (896, {"activation_contract": "other"}, "unmeasured_activation_scope"),
        (896, {"rows": rows + 1}, "unmeasured_shape_or_M_scope"),
        (896, {"columns": None}, "unmeasured_shape_or_M_scope"),
        (896, {"m": 16}, "missing_actual_measurement"),
    ]
    if kind == "routed_moe":
        perturbations.append((896, {"routing": None}, "unmeasured_shape_or_M_scope"))
    for rung, changes, expected in perturbations:
        changed = {**scope, **changes}
        assert native_tcq.refusal(rung, scope=changed) == expected
        assert not candidates.candidate_rung_admission(f"{T4}_R{rung}", allowability_scope=changed,
                                                       **options).admits("research")


def test_native_tcq_exact_allocator_frontier(native_tcq):
    from prismaquant import allocator_candidates as candidates, format_registry as registry, pact_hull
    from types import SimpleNamespace
    name = f"{T4}_R896"
    dense = "model.layers.0.self_attn.o_proj"
    routed = [f"model.layers.0.mlp.experts.0.{role}_proj" for role in ("gate", "up")]
    rows = {dense: 4096, **dict.fromkeys(routed, 1024)}
    # Pinned TCQ wire sizes include each logical weight ID in the manifest.
    byte_cost = {dense: 8_389_977, routed[0]: 2_098_509, routed[1]: 2_098_507}
    stats = {unit: dict(in_features=4096, out_features=n, n_params=4096 * n,
                        unit_structure="dense" if unit == dense else "routed_moe",
                        routing="none" if unit == dense else "balanced") for unit, n in rows.items()}
    stats["lm_head"] = dict(in_features=4096, out_features=65536, n_params=4096 * 65536)
    costs = {unit: {name: {"predicted_dloss": 1.0}} for unit in rows}
    spec = registry.get_format(name)
    owners = {T4: native_tcq}
    built = candidates.build_candidates(stats, costs, [spec], target_profile="research",
                                         rung_allowability=owners, allowability_m=1)
    assert set(built.candidates) == set(rows)
    for unit, (option,) in built.candidates.items():
        assert option.fmt == name and option.memory_bytes == byte_cost[unit]
        assert option.memory_bytes > rows[unit] * 4096 // 2 * 7 // 8
    profile = SimpleNamespace(fused_sibling_group=dict.fromkeys(routed, "gate_up_proj").get)
    grouped, _, menu = candidates.aggregate_fused_siblings(
        stats, built.cost_rows, [spec], built.candidates, profile)
    assert len(menu) == 2
    group = next(unit for unit in menu if unit != dense)
    assert set(grouped[group]["_fused_siblings"]) == set(routed)
    # These positive operator costs are synthetic. They carry no serving qualification.
    times = {(unit, option.fmt): 0.02 for unit, options in menu.items() for option in options}
    budget = sum(byte_cost.values())
    hull = pact_hull.dichotomic_lower_hull(menu, times, max_memory_bytes=budget)
    assert hull.vertices
    for point in hull.vertices:
        selected = candidates.expand_fused_sibling_assignment(dict(point.assignment), grouped)
        assert selected == dict.fromkeys(rows, name)
        assert point.memory_bytes == budget
        bpp, _ = allocator.compute_achieved(stats, selected, {name: spec}, built.candidates)
        assert bpp == 8 * budget / (6144 * 4096)
        scopes = allocator._final_allowability_scopes(selected, None, stats, owners, m=1, research_specs={name: spec})
        candidates.require_assignment_rung_allowability(selected, target_profile="research",
            rung_allowability=owners, allowability_scope_by_unit=scopes)
    with pytest.raises(pact_hull.PactHullError, match="no assignment fits"):
        pact_hull.dichotomic_lower_hull(menu, times, max_memory_bytes=budget - 1)


def test_surface_cannot_price_window_bytes_with_native_tcq_evidence(native_tcq):
    from prismaquant.tessera_rate_surface import TesseraRateSurface, densify_rate_surface
    from tessera.export import TCQ_RECIPE
    shape = (4096, 4096)
    anchors = {q: _anchor(shape=shape, family=T4, format=f"{T4}_R{q}", rate=q) for q in (768, 896)}
    surface = TesseraRateSurface("u", T4, "tight", "served_kl", (768, 896),
        (1.0, 0.5), (0.1, 0.1), allowability=native_tcq, anchor_scopes=anchors)
    scope = dict(kernel_kind="dense", rows=4096, columns=4096, m=1,
                 activation_contract=native_tcq.kernel_build["activation_contract"], recipe=TCQ_RECIPE.to_config())
    assert native_tcq.allows(896, scope=scope)
    assert not densify_rate_surface(surface, shape, q256_values=[896], allowability_scope=scope)


def test_unit_allowability_owns_candidate_activation_scope(monkeypatch):
    from dataclasses import replace

    from prismaquant.activation_operators import FP8_T2, candidate_format
    from prismaquant.shape_runtime_prices import ShapeKey, _canonical_operator_times
    from prismaquant.tessera_menu import _admission_runtime, _route_admission

    t1_owner = _owner("v3-whole.json", monkeypatch)
    t2_table = copy.deepcopy(t1_owner._table)
    t2_table["kernel_build"]["activation_contract"] = FP8_T2
    t2_table["geometry_classes"] = t1_owner._producer.measured_geometry_classes(t2_table)
    t2_owner = RungAllowability(FAMILY, t2_table["kernel_build"], t1_owner.table_version,
        t1_owner.source_path, t2_table, t1_owner._producer, t1_owner._rule, t1_owner._rungs)
    unknown = _mutated(t1_owner, lambda t: t["kernel_build"].update(activation_contract="W4A4"))
    unknown = replace(unknown, kernel_build=unknown._table["kernel_build"])
    assert unknown.measured_activation is None
    assert not unknown.allows(1024)
    base = f"{FAMILY}_R1024"
    t2 = candidate_format(base, FP8_T2)
    runtime = _admission_runtime()
    for owner, fmt, operator, admitted in (
        (unknown, base, "fp8_per_token_dynamic", False),
        (t1_owner, base, "fp8_per_token_dynamic", True),
        (t1_owner, t2, FP8_T2, False),
        (t2_owner, base, "fp8_per_token_dynamic", False),
        (t2_owner, t2, FP8_T2, True),
    ):
        scope = owner.scope_for_unit(fmt, unit="u", shape=(4, 8), structure="dense", m=8)
        assert scope["activation_contract"] == operator
        assert owner.allows(1024, scope=scope) is admitted
        verdict = _route_admission(fmt, runtime, allowability=owner, allowability_scope=scope)
        assert verdict.measured_allowable is admitted
        key = ShapeKey("dense", "4x8", FAMILY, 1024, 8, FP8_T2 if fmt == t2 else "")
        times = _canonical_operator_times(owner, key, require_admission=False)
        assert [row["kernel_time_us"] for row in times] == ([10.0] if admitted else [])


def test_canonical_pricing_join_rejects_type_mismatched_donor_class(monkeypatch):
    from prismaquant.shape_runtime_prices import ShapeKey

    base = _cost_owner(monkeypatch)
    table, _ = _shape_price_fixture()
    key = ShapeKey("dense", "4x8", FAMILY, 896, 8)
    for target_spills, donor_spills, expected_ms in (
        (0, False, None),
        (0, 1, None),
        (0, 0, 0.02),
    ):
        def _set_spills(tbl, *, t=target_spills, d=donor_spills):
            for rung, val in ((896, t), (897, d)):
                for m in _first_row(tbl, rung)["measurements"]:
                    m["geometry"]["register_pressure"]["SPILLS"] = val

        owner = _mutated(base, _set_spills)
        priced = table.lookup(key, allowability=owner)
        if expected_ms is None:
            assert priced is None
        else:
            assert priced is not None
            assert priced.source == "canonical_class"
            assert priced.median_ms == pytest.approx(expected_ms)
