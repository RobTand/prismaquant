"""CPU integrations for Tessera TP allowability and measured bpp publication."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from pact_signed_row_fixtures import _pr1b_signed_row
from prismaquant.joint_aura_rows import JOINT_CURRENCY


@pytest.mark.parametrize("tp_degree", [1, 2])
def test_allocator_scopes_candidates_to_the_cost_world(tmp_path, monkeypatch, tp_degree):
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
    costs.write_bytes(pickle.dumps({"provenance": {
        "tp_degree": tp_degree, "cost_mode": "aura", "joint_activation": True,
        "cost_currency": JOINT_CURRENCY,
    }, "formats": [fmt], "costs": {unit: {fmt: row}}}))
    image = "vllm/vllm-openai@sha256:61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14"
    argv = ["--probe", str(probe), "--costs", str(costs), "--layer-config", str(recipe),
            "--pareto-csv", str(tmp_path / "pareto.csv"), "--target-bits", "16",
            "--target-profile", "research", "--tessera-platform", "sm_121",
            "--tessera-residency", "resident", "--tessera-execution-mode", "eager",
            "--tessera-runtime-image", image]
    if tp_degree == 1:
        with pytest.raises(ValueError, match="no serving-eligible"):
            allocator.main(argv)
        assert not recipe.exists()
    else:
        allocator.main(argv)
        assert load_assignment(recipe) == {unit: fmt}
        metadata = json.loads(recipe.read_text())["__prismaquant__"]
        assert metadata["tessera_serving_scope"]["tp_degree"] == 2


@pytest.mark.parametrize("admitted", [False, True], ids=["body-only", "head-included"])
def test_selected_bpp_scope_survives_measured_frontier_publication(tmp_path, admitted):
    from prismaquant import format_registry as fr
    from prismaquant import select_validated_frontier as frontier
    from prismaquant import validate_assignments_kl as validator
    from prismaquant.shipcard import allocator_achieved_bpp, load_shipcard, open_shipcard, verify, write_shipcard
    from prismaquant.footprint import assignment_serialization_sha256

    assignment = {"model.layers.0.mlp.down_proj": "BF16", "lm_head": "BF16"}
    source = tmp_path / "assignment.json"
    population = {"head": {"params": 256, "mode": "selectable"}} if admitted else {}
    source.write_text(json.dumps({"assignment": assignment, **({
        "quantizable_population": population,
        "assignment_sha256": assignment_serialization_sha256(assignment),
    } if admitted else {})}))
    stats = {name: {"n_params": 256, "in_features": 16, "out_features": 16} for name in assignment}
    _, row = validator._resolved_assignment_row("candidate", str(source), {}, [])
    details = validator._assignment_bpp_details(
        stats, assignment, {"BF16": fr.get_format("BF16")},
        head_formats=frozenset(("BF16", "FP8_E4M3")) if admitted else frozenset(),
    )
    row = validator._measured_assignment_row(row, {"kl_mean": .01}, details,
        read_gb_per_token=None, kl_scope="full_sequence", mode="hooks", replay_runs=[])
    scope = "body_and_head_assignment_tensor_payload" if admitted else "body_assignment_tensor_payload"
    assert row["bpp_scope"] == scope and row["bpp_quantizable_params"] == (512 if admitted else 256)
    validation, recipe = tmp_path / "validation.json", tmp_path / "layer_config.json"
    validation.write_text(json.dumps({"results": [row]}))
    assert frontier.main(["--validation-json", str(validation), "--mode", "best-kl",
        "--output-layer-config", str(recipe), "--output-assignment", str(tmp_path / "selected.json"),
        "--output-summary", str(tmp_path / "summary.json")]) == 0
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
    assert not any("achieved_bpp" in problem for problem in verify(published, model_dir=model, required=()))
    if admitted:
        published["build"]["achieved_bpp"]["scope"] = "body_assignment_tensor_payload"
        assert "build.achieved_bpp.scope differs from the quantizable population" in verify(
            published, model_dir=model, required=(),
        )
