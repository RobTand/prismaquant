"""A GLM allocation keyed by source units reaches the producer's plan (#1388).

GLM-5.3-Flash roots its decoder under ``model.language_model.``, and the
glm5_next profile's recipe namespace folds that prefix to ``model.``.  The
allocation, Tessera's translator and its exporter all join on the SOURCE
names.  Three joins broke on the real allocation, one preflight at a time:

* the scope gate looked source-named units up in a recipe-keyed shape map and
  found no shape (``found []``);
* the plan view carried the allocator's BF16 spelling
  (``{"bits": 16, "data_type": "float"}``), which the translator refuses as a
  quantised non-Tessera choice;
* the plan view carried the vision tower's BF16 units, which the translator
  refuses as absent from its body projection.

This drives one layer-43-shaped glm5_next checkpoint through the lane CLI and
the supported PrismaQuant plan writer, so a fourth join of the same kind
fails here rather than on the fleet.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest

from prismaquant import tessera_export_lane as export
from prismaquant import tessera_plan_writer as writer
from prismaquant import tessera_serving_runtime_pin as pin
from prismaquant.tessera_serving_scope import ServingTarget

IMAGE = ("localhost/prismaquant/spark-vllm-nccl230@sha256:"
         "f8dbe1a02e33ccb7416ab40b72a83e8c725dcb6fed3e90bae4a658cce5e1b7f5")
TARGET = ServingTarget("sm_121", IMAGE, "eager", "resident")
LAYER = "model.language_model.layers.43"
EXPERT = f"{LAYER}.mlp.experts.0"
#: Source shapes of GLM-5.3-Flash's layer-43 routed expert 0.
ROUTED = {f"{EXPERT}.gate_proj": (2048, 4096), f"{EXPERT}.up_proj": (2048, 4096),
          f"{EXPERT}.down_proj": (4096, 2048)}
#: A body Linear the allocator kept BF16, in the allocator's own spelling.
BODY_BF16 = f"{LAYER}.self_attn.o_proj"
#: A vision-tower Linear: outside the text graph the profile declares.
VISUAL = "model.visual.blocks.0.attn.proj"
ROUTER = f"{LAYER}.mlp.gate"
PICK = "TESSERA_E4M3_K1_R896"
ALLOCATOR_BF16 = {"bits": 16, "data_type": "float", "group_size": None}


@pytest.fixture(autouse=True)
def _isolate_other_gates(monkeypatch):
    monkeypatch.setattr(export, "require_declared_structure", lambda model: "routed_moe")
    monkeypatch.setattr(export, "require_executes_derived_from_contract", tuple)
    monkeypatch.setattr(export, "require_producer_tools", tuple)
    monkeypatch.setattr(export, "require_producer_repo_is_pinned", tuple)
    monkeypatch.setattr(export, "require_release_pin", lambda: None)
    monkeypatch.setattr(pin, "load_tessera_serving_runtime_pin", lambda: SimpleNamespace(
        version="fixture", commit="f" * 40, serving_source_sha256=None))


def _glm_case(tmp_path, *, visual_entry=None, routed=ROUTED, extra=None):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"],
        # The one-expert population this fixture writes, at GLM's own widths,
        # and GLM-5.3-Flash's own layer counts (source config sha256
        # 33e63ec7…f943), from which the profile derives the MTP draft layer.
        "text_config": {"n_routed_experts": 1, "hidden_size": 4096,
                        "moe_intermediate_size": 2048, "num_hidden_layers": 45,
                        "num_nextn_predict_layers": 1},
    }))
    header, offset = {}, 0
    for name, shape in {**routed, BODY_BF16: (256, 256), VISUAL: (1024, 1024),
                        ROUTER: (288, 4096), **(extra or {})}.items():
        end = offset + 2 * math.prod(shape)
        header[name + ".weight"] = {"dtype": "BF16", "shape": shape,
                                    "data_offsets": [offset, end]}
        offset = end
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with (model / "model.safetensors").open("wb") as shard:
        shard.write(struct.pack("<Q", len(encoded)) + encoded)
        shard.truncate(shard.tell() + offset)
    target = TARGET.as_dict()
    payload = {name: {"data_type": "tessera", "bits": 4, "tessera_format": PICK}
               for name in ROUTED}
    payload[BODY_BF16] = dict(ALLOCATOR_BF16)
    payload[VISUAL] = dict(ALLOCATOR_BF16) if visual_entry is None else visual_entry
    payload["__prismaquant__"] = {
        "tessera_serving_scope": {
            "target": target,
            "by_unit": {name: {**target, "structure": "routed_moe"} for name in ROUTED},
        },
        "tessera_hessian": {
            "supplied": False, "identity_schema": "modern", "text_sha": "b" * 64,
            "token_count": 4096, "kwarg": ["ldl", "refit_metric"],
            "text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64, "fit_tokens": 4096,
            "stamped_rows": 7, "legacy_rows": 0, "unstamped_rows": 0,
        },
    }
    assignment = tmp_path / "layer_config.json"
    assignment.write_text(json.dumps(payload))
    return model, assignment


def _preflight(model, assignment, tmp_path):
    return export.main([
        "--model", str(model), "--assignment", str(assignment),
        "--write-build-json", str(tmp_path / "build.json"),
        "--tessera-platform", "sm_121", "--tessera-runtime-image", IMAGE,
        "--tessera-execution-mode", "eager", "--tessera-residency", "resident",
    ])


def test_glm_source_units_pass_preflight_and_the_pinned_translator(tmp_path):
    # Translation is owned by PrismaQuant; the serving package supplies the
    # supported classification surface, not a private experiment checkout.
    model, assignment = _glm_case(tmp_path)
    original = assignment.read_bytes()

    assert _preflight(model, assignment, tmp_path) == 0
    build = json.loads((tmp_path / "build.json").read_text())
    view_path = Path(build["plan_assignment"])
    view = json.loads(view_path.read_text())
    assert assignment.read_bytes() == original
    assert view[BODY_BF16] == "BF16"
    assert VISUAL not in view
    assert view["__prismaquant__"]["tessera_export_assignment"][
        "source_precision_outside_graph"] == [VISUAL]

    out = tmp_path / "plan.json"
    assert writer.main([str(view_path), str(model), str(out),
                        "--cover", "as-allocated", "--no-uniform-control"]) == 0
    plan = json.loads(out.read_text())
    # The routed expert units come back as their producer stack, at the pick.
    assert plan[f"{LAYER}.mlp.experts"] == {
        "grid": "E4M3", "q256": 896, "source_layout": "unpacked_per_expert"}, plan
    assert plan[BODY_BF16 + ".weight"] == "BF16"
    assert VISUAL + ".weight" not in plan
    assert ROUTER + ".weight" not in plan


def test_a_quantised_choice_outside_the_text_graph_is_refused(tmp_path):
    """The exporter writes the vision tower at source precision; a priced
    non-BF16 choice there would not be the written one."""
    model, assignment = _glm_case(tmp_path, visual_entry={"bits": 8, "data_type": "fp8_e4m3",
                                                          "group_size": 0})
    with pytest.raises(export.TesseraExportLaneError, match="outside the text graph"):
        export.preflight(model, target=TARGET, assignment_path=assignment)


@pytest.mark.parametrize("unit", [ROUTER, VISUAL])
def test_named_glm_projection_reaches_the_pinned_producer_plan(tmp_path, unit):
    model, assignment = _glm_case(tmp_path)
    metadata = json.loads(assignment.read_text())["__prismaquant__"]
    target = ServingTarget("sm_121", "localhost/prismaquant/spark-vllm-nccl230@sha256:"
                           "5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a",
                           "eager", "resident")
    metadata["tessera_serving_scope"] = {
        "target": target.as_dict(), "by_unit": {unit: target.context("dense").as_dict()}}
    selection = {unit: {"data_type": "tessera", "bits": 4,
                        "tessera_format": "TESSERA_E4M3_K1_R1536"}, "__prismaquant__": metadata}
    assignment.write_text(json.dumps(selection))
    with pytest.raises(export.TesseraExportLaneError, match=f"{unit}.*unattested"):
        export.require_assignment_scope(model, assignment, target=target)
    selection[unit]["tessera_format"] = "TESSERA_E4M3_K1_R1024"
    assignment.write_text(json.dumps(selection))
    original = assignment.read_bytes()
    build = export.preflight(model, target=target, assignment_path=assignment)["build"]
    output = tmp_path / "plan.json"
    assert writer.main([build["plan_assignment"], str(model), str(output),
                        "--no-uniform-control", "--export-setup-json", str(tmp_path / "setup.json")]) == 0
    plan = json.loads(output.read_text())
    assert plan[unit + ".weight"] == {"grid": "E4M3", "q256": 1024}
    assert not {name + ".weight" for name in {ROUTER, VISUAL} - {unit}} & plan.keys()
    assert assignment.read_bytes() == original
    with pytest.raises(writer.PlanError, match="require --cover as-allocated"):
        writer.main([build["plan_assignment"], str(model), str(output), "--cover", "broadcast-by-role"])


@pytest.mark.parametrize("leaf", ["o_proj", "indexer.wq_b", "kv_b_proj"])
def test_glm_projection_rung_cannot_broadcast_to_unselected_layer(tmp_path, leaf):
    selected, other = (f"model.language_model.layers.{layer}.self_attn.{leaf}"
                       for layer in (43, 44))
    model, assignment = _glm_case(tmp_path, routed={}, extra={
        selected: (256, 256), other: (256, 256)})
    assignment.write_text(json.dumps({selected: {"tessera_format": PICK}}))
    output = tmp_path / "plan.json"
    args = [str(assignment), str(model), str(output), "--no-uniform-control"]
    with pytest.raises(writer.PlanError, match="require --cover as-allocated"):
        writer.main([*args, "--cover", "broadcast-by-role"])
    assert not output.exists()
    assert writer.main(args) == 0
    assert json.loads(output.read_text())[other + ".weight"] == "BF16"
