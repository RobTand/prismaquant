"""Check the output head population through selection and publication."""
import json

import pytest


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
    from prismaquant.digests import DIRECT_UTF8_STRICT
    kl_scope = "full_sequence"
    evidence = dict(kl_scope=kl_scope, draw_digest="a"*32, cache_sha256="c"*64, render_files=[],
                    source_binding={"checkpoint": "synthetic"})
    for measured in rows:
        resolved = dict(measured["resolved_assignment_payload"], measurement_inputs=evidence)
        measured.update(resolved_assignment_payload=resolved,
                        resolved_assignment_payload_sha256=DIRECT_UTF8_STRICT.sha256(resolved))
    validation.write_text(json.dumps(dict(results=rows, calibration=dict(
        kl_scope=kl_scope, calib_hash=evidence["draw_digest"]))))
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
