"""CPU integrations for Tessera TP allowability and measured bpp publication."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontier_receipt_fixtures import fixture_kl_receipt

from pact_signed_row_fixtures import _pr1b_signed_row
from prismaquant.joint_aura_rows import JOINT_CURRENCY


@pytest.mark.parametrize("tp_degree,nested_tp,container", [
    (1, None, None), (2, None, None), (2, 1, None), (2, 2, None), (2, None, "compressed-tensors"),
])
def test_allocator_scopes_candidates_to_the_cost_world(tmp_path, monkeypatch, tp_degree, nested_tp, container):
    import pickle
    from functools import partial

    from safetensors.torch import save_file
    import torch
    from prismaquant import allocator, tessera_lane
    from prismaquant.layer_config import load_assignment
    from prismaquant.rung_allowability import RungAllowability, V3_SCHEMA

    family = "TESSERA_E4M3_K1"
    geometry = SimpleNamespace(_table={"schema": V3_SCHEMA}, format=family)
    owner = SimpleNamespace(
        format=family, scoped=True, provenance=lambda: {},
        scope_for_unit=partial(RungAllowability.scope_for_unit, geometry),
        chord_cost=lambda fmt, *, unit, costs, fallback: fallback,
        refusal=lambda rung, *, scope: "" if (scope["rows"], scope["columns"]) == (64, 128)
        else "unmeasured rank-local geometry",
    )
    monkeypatch.setenv("PRISMAQUANT_TESSERA_MENU", "research")
    monkeypatch.setattr(tessera_lane, "allocation_rung_allowability", lambda _: {family: owner})
    unit = "model.layers.0.mlp.down_proj"
    fmt = f"{family}_R1024"
    model, probe, costs, recipe = (tmp_path / name for name in ("model", "probe", "costs", "recipe.json"))
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "tie_word_embeddings": True,
    }))
    save_file({unit + ".weight": torch.zeros((64, 256), dtype=torch.bfloat16)}, model / "model.safetensors")
    probe.write_bytes(pickle.dumps({"meta": {"model": str(model)}, "stats": {unit: {
        "in_features": 256, "out_features": 64, "n_params": 16384, "h_trace": 1.0,
        "router_path": None, "expert_id": None,
    }}}))
    row = _pr1b_signed_row(1024, (1, 0), (2, 0), family=family, unit=unit, shape=(64, 256))
    provenance = {
        "tp_degree": tp_degree, "cost_mode": "aura", "joint_activation": True,
        "cost_currency": JOINT_CURRENCY,
    }
    if nested_tp is not None:
        provenance["tessera_serving_scope"] = {"tp_degree": nested_tp}
    costs.write_bytes(pickle.dumps({"provenance": provenance,
        "formats": [fmt], "costs": {unit: {fmt: row}}}))
    image = "vllm/vllm-openai@sha256:61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14"
    argv = ["--probe", str(probe), "--costs", str(costs), "--layer-config", str(recipe),
            "--pareto-csv", str(tmp_path / "pareto.csv"), "--target-bits", "16",
            "--target-profile", "research", "--tessera-platform", "sm_121",
            "--tessera-residency", "resident", "--tessera-execution-mode", "eager",
            "--tessera-runtime-image", image]
    if container:
        before = set(tmp_path.iterdir())
        monkeypatch.setattr(allocator, "solve_scalar", lambda *a, **k: pytest.fail("allocator called solver"))
        with pytest.raises(ValueError, match="export_container conflicts with tessera_serving_scope"):
            allocator.main(argv + ["--export-container", container, "--pareto-output-dir", str(tmp_path / "points")])
        assert set(tmp_path.iterdir()) == before
    elif nested_tp is not None and nested_tp != tp_degree:
        with pytest.raises(ValueError, match="conflicting.*TP degree"):
            allocator.main(argv)
        assert not recipe.exists()
    elif tp_degree == 1:
        with pytest.raises(ValueError, match="no serving-eligible"):
            allocator.main(argv)
        assert not recipe.exists()
    else:
        allocator.main(argv)
        assert load_assignment(recipe) == {unit: fmt}
        metadata = json.loads(recipe.read_text())["__prismaquant__"]
        assert metadata["tessera_serving_scope"]["tp_degree"] == 2


@pytest.mark.parametrize("unit,qualified_rows", [("lm_head", 32), ("lm_head", 64), ("language_model.lm_head", 32)])
def test_tp2_lm_head_requires_rank_local_v3_cell(tmp_path, monkeypatch, unit, qualified_rows):
    from tessera import rung_allowability as producer
    from prismaquant import allocator, allocator_candidates, format_registry, tessera_lane
    from prismaquant.lane_eligibility import load_published_formats
    from prismaquant.model_profiles.glm5_next import Glm5NextProfile
    from prismaquant.rung_allowability import load_rung_allowability
    from prismaquant.tessera_runtime_contract import contract_path
    from prismaquant.tessera_serving_scope import ServingTarget

    family = "TESSERA_E4M3_K1"
    entry = load_published_formats(contract_path=contract_path())[family]
    fixture = Path(__file__).parent / "fixtures/rung_allowability_v3/v3-whole.json"
    table = json.loads(fixture.read_text())
    table["scope"]["grid_step_q256"] = entry["allowable_rungs"]["step_q256"]
    table["scope"]["shapes"][0].update(rows=qualified_rows, columns=256)
    table["rungs"][0]["measurements"][0]["evidence"].update(rows=qualified_rows, columns=256)
    table["geometry_classes"] = producer.measured_geometry_classes(table)
    version = {"path": "table.json", "table_schema": table["schema"], "table_status": table["table_status"]}
    build = {"current_version": 1, "versions": {"1": version}}
    (tmp_path / "index.json").write_text(json.dumps({
        "schema": "fleet.rung_allowability.index.v2",
        "formats": {family: {"kernel_builds": {"fixture-v3": build}}},
    }))
    (tmp_path / "table.json").write_text(json.dumps(table))
    owner = load_rung_allowability(tmp_path, format_entry=entry, expected_kernel_build=table["kernel_build"])
    owners = {family: owner}
    fmt = f"{family}_R1024"
    image = "vllm/vllm-openai@sha256:61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14"
    stats = {unit: {"in_features": 256, "out_features": 64, "n_params": 16384, "h_trace": 1.0,
                    "router_path": None, "expert_id": None}}
    contexts = tessera_lane.allocation_contexts(
        ServingTarget("sm_121", image, "eager", "resident"), stats, Glm5NextProfile())
    assert stats[unit]["_tessera_tensor_name"] == "lm_head.weight"
    costs = {unit: {fmt: _pr1b_signed_row(1024, (1, 0), (2, 0), family=family, unit=unit, shape=(64, 256)),
                    "BF16": {"predicted_dloss": 0.0}}}
    specs = [format_registry.get_format(name) for name in (fmt, "BF16")]
    monkeypatch.setenv("PRISMAQUANT_TESSERA_MENU", "research")
    built = allocator_candidates.build_candidates(stats, costs, specs, target_profile="research",
        context_by_unit=contexts, rung_allowability=owners, allowability_tensor_parallel=2, allowability_m=8)
    expected = {fmt, "BF16"} if qualified_rows == 32 else {"BF16"}
    assert {candidate.fmt for candidate in built.candidates[unit]} == expected
    assignment = {unit: fmt}
    final_scope = allocator._final_allowability_scopes(
        assignment, contexts, stats, owners, tensor_parallel=2, m=8)
    assert (final_scope[unit]["rows"], final_scope[unit]["columns"]) == (32, 256)
    final = dict(target_profile="research", context_by_unit=contexts, rung_allowability=owners,
                 allowability_scope_by_unit=final_scope)
    if qualified_rows == 32:
        allocator_candidates.require_assignment_rung_allowability(assignment, **final)
    else:
        with pytest.raises(ValueError, match="not allocation-eligible"):
            allocator_candidates.require_assignment_rung_allowability(assignment, **final)


@pytest.mark.parametrize("admitted,head_measured,missing", [
    (False, False, None), (True, True, None), (True, False, "bpp_scope"),
    (True, False, "bpp_quantizable_params"), (True, True, "bpp_quantizable_params"),
], ids=["body-only", "head-included", "legacy-body-with-selectable-head",
        "derive-body-count", "derive-head-inclusive-count"])
def test_selected_bpp_scope_survives_measured_frontier_publication(tmp_path, admitted, head_measured, missing):
    from prismaquant import format_registry as fr
    from prismaquant import select_validated_frontier as frontier
    from prismaquant import validate_assignments_kl as validator
    from prismaquant.shipcard import allocator_achieved_bpp, load_shipcard, open_shipcard, verify, write_shipcard
    from prismaquant.footprint import assignment_serialization_sha256

    assignment = {"model.layers.0.mlp.down_proj": "BF16", "lm_head": "BF16"}
    source = tmp_path / "assignment.json"
    population = {"body": {"params": 256}, "head": (
        {"params": 256, "mode": "selectable"} if admitted else {"mode": "fixed"})}
    source.write_text(json.dumps({"assignment": assignment, **{
        "quantizable_population": population,
        "assignment_sha256": assignment_serialization_sha256(assignment),
    }}))
    stats = {name: {"n_params": 256, "in_features": 16, "out_features": 16} for name in assignment}
    _, row = validator._resolved_assignment_row("candidate", str(source), {}, [])
    details = validator._assignment_bpp_details(
        stats, assignment, {"BF16": fr.get_format("BF16")},
        head_formats=frozenset(("BF16", "FP8_E4M3")) if head_measured else frozenset(),
    )
    row = validator._measured_assignment_row(row, {"kl_mean": .01}, details,
        read_gb_per_token=None, kl_scope="full_sequence", mode="hooks", replay_runs=[])
    scope = "body_and_head_assignment_tensor_payload" if head_measured else "body_assignment_tensor_payload"
    count = 512 if head_measured else 256
    assert row["bpp_scope"] == scope and row["bpp_quantizable_params"] == count
    rows = [row]
    if missing == "bpp_quantizable_params":
        rows.append(row | {"label": "control", "kl_mean": .02})
    if missing:
        del row[missing]
    validation, recipe = tmp_path / "validation.json", tmp_path / "layer_config.json"
    validation.write_text(json.dumps(fixture_kl_receipt({"results": rows}, kl_scope="full_sequence")))
    assert frontier.main(["--validation-json", str(validation), "--mode", "best-kl",
        "--output-layer-config", str(recipe), "--output-assignment", str(tmp_path / "selected.json"),
        "--output-summary", str(tmp_path / "summary.json")]) == 0
    selected = json.loads((tmp_path / "selected.json").read_text())["selected"]
    assert selected["label"] == "candidate" and selected["quantizable_params"] == count
    assert json.loads(recipe.read_text())["__prismaquant__"]["selected_achieved_bits_scope"] == scope
    model = tmp_path / "exported"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "qwen3"}')
    (model / "model.safetensors").write_bytes(b"weights")
    card = open_shipcard(model, build={"layer_config": str(recipe),
                                     "achieved_bpp": allocator_achieved_bpp(recipe)})
    path = model / "shipcard.json"
    write_shipcard(path, card)
    published = load_shipcard(path)
    assert published["build"]["achieved_bpp"]["scope"] == scope
    assert published["build"]["achieved_bpp"]["quantizable_params"] == count
    assert published["build"]["quantizable_population"] == population
    assert not any("achieved_bpp" in problem for problem in verify(published, model_dir=model, required=()))
    if head_measured:
        published["build"]["achieved_bpp"]["scope"] = "body_assignment_tensor_payload"
        assert "build.achieved_bpp.scope differs from the quantizable population" in verify(
            published, model_dir=model, required=(),
        )
        published["build"]["achieved_bpp"].update(scope=scope, quantizable_params=256)
        assert any("build.achieved_bpp" in problem for problem in verify(published, model_dir=model, required=()))
    else:
        published["build"]["achieved_bpp"]["quantizable_params"] = 512
        assert any("build.achieved_bpp" in problem for problem in verify(published, model_dir=model, required=()))
