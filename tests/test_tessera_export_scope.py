"""The real export endpoint binds selected units to their priced v5 scope."""
from prismaquant import tessera_wire_plan
from dataclasses import asdict, dataclass, replace
from functools import cache
import hashlib
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import pytest

from prismaquant import tessera_export_lane as export
from prismaquant import tessera_serving_runtime_pin as pin
from prismaquant.pipeline import stage_settings_projection


IMAGE = "example/runtime@sha256:" + "a" * 64
OTHER_IMAGE = "example/other@sha256:" + "b" * 64
PINNED_IMAGE = "vllm/vllm-openai@sha256:61fc8a896b0a4fbbbdc063bc4b0dbc25ce98e02b5050c24aeb7830ac02039b14"
DENSE = "model.layers.0.self_attn.o_proj"
EXPERT = "model.layers.0.mlp.experts.0.down_proj"
FORMAT = "TESSERA_E4M3_K1_R1024"


@dataclass(frozen=True)
class Target:
    platform: str = "sm_121"
    runtime_image: str = IMAGE
    execution_mode: str = "eager"
    residency: str = "resident"

    def as_dict(self):
        return asdict(self)


def _context(structure="dense", target=None):
    return {**(target or Target()).as_dict(), "structure": structure}


def _hessian_block(*, supplied):
    """The allocator's tessera_hessian metadata stamp, as a real one looks.

    The canonical identity triple travels whether or not a Hessian was
    supplied -- a weights-only campaign still names its calibration draw --
    which is what lets the priced-inputs gate bind a capture to an H-aware
    allocation and refuse a stray one on a weights-only allocation.
    """
    return {
        "supplied": supplied, "identity_schema": "modern",
        "text_sha": "b" * 64, "token_count": 4096,
        "kwarg": ["ldl", "refit_metric"],
        "text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64,
        "fit_tokens": 4096, "stamped_rows": 2, "legacy_rows": 0,
        "unstamped_rows": 0,
    }


def _payload():
    family = "TESSERA_E4M3_K1"
    cells = []
    for structure in ("dense", "routed_moe"):
        for regime in ("decode", "batch"):
            cells.append({
                "id": f"{structure}_{regime}", "platform": "sm_121",
                "family": family, "structure": structure, "regime": regime,
                "rungs_q256": [1024], "activation_contract": "fp8_per_token_dynamic",
                "route_status": "backed_with_serve_flag", "qualification": "device_qualified",
                "requires_plugin": "tessera", "predicates": [],
                "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"],
                "executes": [{"symbol": "torch.bmm", "decoder": "torch_window"}],
                "runtime": {"image": IMAGE, "execution_modes": ["eager"]},
            })
    return {
        "formats": [{"family": family, "kind": "tessera_wire",
                     "name_pattern": family + "_R{k}",
                     "reader_rate_range_q256": [256, 2048],
                     "residency_modes": ["resident", "streamed"]}],
        "lane_eligibility": {
            "schema": "tessera.lane-eligibility.v5",
            "platforms": {"sm_121": {}}, "regimes": ["decode", "batch"],
            "structures": ["dense", "routed_moe"], "cells": cells,
        },
    }


@cache
def _source_header(names, width=64):
    size = width * width * 2
    header = json.dumps({
        name + ".weight": {"dtype": "BF16", "shape": [width, width],
                            "data_offsets": [index * size, (index + 1) * size]}
        for index, name in enumerate(names)
    }).encode()
    return struct.pack("<Q", len(header)) + header


CONTRACT_JSON = json.dumps(_payload())


@pytest.fixture
def case(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "architectures": ["Qwen3MoeForCausalLM"], "num_experts": 2,
    }))
    (model / "model.safetensors").write_bytes(_source_header((DENSE, EXPERT)))
    contract = tmp_path / "contract.json"
    contract.write_text(CONTRACT_JSON)
    monkeypatch.setattr(export, "packaged_contract_path", lambda: contract)
    assignment = tmp_path / "layer_config.json"
    payload = {
        name: {"data_type": "tessera", "bits": 4, "tessera_format": FORMAT}
        for name in (DENSE, EXPERT)
    }
    payload["__prismaquant__"] = {"tessera_serving_scope": {
        "target": Target().as_dict(),
        "by_unit": {DENSE: _context(), EXPERT: _context("routed_moe")},
    }, "tessera_hessian": _hessian_block(supplied=False)}
    assignment.write_text(json.dumps(payload))
    return SimpleNamespace(model=model, assignment=assignment, payload=payload,
                           contract=contract)


def _save(case):
    case.assignment.write_text(json.dumps(case.payload))


def _scope(case):
    return case.payload["__prismaquant__"]["tessera_serving_scope"]


@pytest.fixture
def pinned_body(tmp_path):
    from prismaquant.tessera_serving_scope import ServingTarget

    (tmp_path / "config.json").write_text('{"model_type":"qwen3","architectures":["Qwen3ForCausalLM"]}')
    (tmp_path / "model.safetensors").write_bytes(_source_header((DENSE,), width=256))
    target = ServingTarget(platform="sm_121", runtime_image=PINNED_IMAGE,
                           execution_mode="eager", residency="resident")
    return target, tmp_path / "recipe.json"


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_pinned_body_export_enforces_tp_ceiling(pinned_body, tp):
    target, path = pinned_body
    scope = {"target": target.as_dict(), "by_unit": {DENSE: target.context("dense").as_dict()}, "tp_degree": tp}
    path.write_text(json.dumps({DENSE: FORMAT, "tessera_serving_scope": scope}))
    if tp == 4:
        with pytest.raises(export.TesseraExportLaneError, match="tp4_unattested: .*TESSERA_E4M3_K1 up to world size 2"):
            export.require_assignment_scope(path.parent, path, target=target)
    else:
        report = export.require_assignment_scope(path.parent, path, target=target)
        assert report["tp_degree"] == tp
        assert report["by_unit"][DENSE]["route_status"] == "backed_with_serve_flag"


@pytest.mark.parametrize("platform", ["gfx1201", "sm_121"])
def test_fp8_t2_dense_export_requires_tp1(pinned_body, platform):
    from dataclasses import replace

    target, path = pinned_body
    operator = "e4m3_per_row_unfloored_t2"
    cells = json.loads(export.packaged_contract_path().read_bytes())["lane_eligibility"]["cells"]
    cell = next(c for c in cells if c["platform"] == platform and c["structure"] == "dense"
                and c["activation_contract"] == operator and 1024 in c["rungs_q256"])
    target = replace(target, platform=platform, runtime_image=cell["runtime"]["image"])
    scope = {"target": target.as_dict(), "by_unit": {DENSE: target.context("dense").as_dict()}}
    for degree in (1, 2):
        scope["tp_degree"] = degree
        path.write_text(json.dumps({DENSE: "TESSERA_E4M3_K1_R1024@" + operator, "tessera_serving_scope": scope}))
        if degree == 1:
            route = export.require_assignment_scope(path.parent, path, target=target)["by_unit"][DENSE]
            assert route["route_status"] == "backed_with_serve_flag"
            assert {r["activation_contract"] for r in route["regime_routes"]} == {operator}
        else:
            with pytest.raises(export.TesseraExportLaneError, match="tp2_unattested: .*up to world size 1"):
                export.require_assignment_scope(path.parent, path, target=target, admit_research_routes=True)


@pytest.mark.parametrize("nested", [
    {"export_container": "compressed_tensors", "tp_degree": 4},
    {"serving_lane_provenance": {
        "schema": "prismaquant.serving_lane_provenance.v1", "target_profile": "other-profile",
    }},
    {"fixed_resource_scope": {"scope": "shape-only"}},
    {"population": {"stack_decisions": {DENSE: ["other.weight"]}}},
    {"mtp_selection": {"mtp_expert_wires": {"mtp.layers.0.proj": "receipt"}}},
    {"unexpected": 0},
    {},
])
def test_pareto_nested_serving_metadata_refused_at_intake(pinned_body, nested, monkeypatch):
    from prismaquant.build_production_cache import _cache_recipe_intake
    from prismaquant.layer_config import layer_config_entries
    from prismaquant.tessera_serving_scope import recipe_serving_metadata, scope_provenance

    target, path = pinned_body
    scope = scope_provenance(target, {DENSE: target.context("dense")}, tp_degree=2)
    payload = {"schema": "prismaquant.allocator.pareto_assignment.v2", "assignment": {DENSE: FORMAT},
               "export_container": "tessera", "tessera_serving_scope": scope}
    path.write_text(json.dumps(payload))
    assert recipe_serving_metadata(payload)["tessera_serving_scope"] == scope
    assert export.require_assignment_scope(path.parent, path, target=target)["tp_degree"] == 2
    for mode in ("assignment", "format-menu"):
        assert _cache_recipe_intake(path, mode)[1]["tessera_serving_scope"] == scope

    payload["assignment"]["__prismaquant__"] = nested
    path.write_text(json.dumps(payload))
    reason = "assignment.*__prismaquant__"
    with pytest.raises(ValueError, match=reason):
        recipe_serving_metadata(payload)
    with pytest.raises(ValueError, match=reason):
        layer_config_entries(payload, where=str(path))
    for mode in ("assignment", "format-menu"):
        with pytest.raises(ValueError, match=reason):
            _cache_recipe_intake(path, mode)
    with pytest.raises(export.TesseraExportLaneError, match=reason):
        export.require_assignment_scope(path.parent, path, target=target)
    with pytest.raises(export.TesseraExportLaneError, match=reason):
        export.preflight(path.parent, assignment_path=path, target=target)


def test_selected_export_units_resolve_their_own_structure(case):
    report = export.require_assignment_scope(case.model, case.assignment, target=Target())
    assert set(report["by_unit"]) == {DENSE, EXPERT}
    assert report["by_unit"][DENSE]["structure"] == "dense"
    assert report["by_unit"][EXPERT]["structure"] == "routed_moe"
    for route in report["by_unit"].values():
        assert route["route_status"] == "backed_with_serve_flag"
        assert {row["regime"] for row in route["regime_routes"]} == {"decode", "batch"}
        assert all(row["runtime_image"] == IMAGE for row in route["regime_routes"])


@pytest.mark.parametrize("field,value", [
    ("runtime_image", OTHER_IMAGE), ("execution_mode", "compiled"),
    ("residency", "streamed"), ("platform", "sm_120"),
])
def test_export_target_must_equal_the_allocation_target(case, field, value):
    with pytest.raises(export.TesseraExportLaneError, match="allocation.*target|target.*allocation"):
        export.require_assignment_scope(case.model, case.assignment,
                                        target=replace(Target(), **{field: value}))


@pytest.mark.parametrize("missing", ["scope", "target", "unit"])
def test_v5_export_refuses_missing_recorded_scope(case, missing):
    if missing == "scope":
        case.payload["__prismaquant__"].pop("tessera_serving_scope")
    elif missing == "target":
        _scope(case).pop("target")
    else:
        _scope(case)["by_unit"].pop(EXPERT)
    _save(case)
    with pytest.raises(export.TesseraExportLaneError, match="scope|context|target"):
        export.require_assignment_scope(case.model, case.assignment, target=Target())


def test_v5_export_refuses_an_unbound_target_even_when_allocation_is_bound(case):
    with pytest.raises(export.TesseraExportLaneError, match="explicit.*target|target.*required"):
        export.require_assignment_scope(case.model, case.assignment)


def test_export_rechecks_topology_instead_of_trusting_forged_dense_scope(case):
    _scope(case)["by_unit"][EXPERT]["structure"] = "dense"
    _save(case)
    with pytest.raises(export.TesseraExportLaneError, match="structure|context"):
        export.require_assignment_scope(case.model, case.assignment, target=Target())


def test_export_refuses_selected_source_tensor_that_does_not_exist(case):
    unknown = "model.layers.99.self_attn.o_proj"
    case.payload[unknown] = case.payload.pop(DENSE)
    _scope(case)["by_unit"][unknown] = _scope(case)["by_unit"].pop(DENSE)
    _save(case)
    with pytest.raises(export.TesseraExportLaneError, match="source|checkpoint|shape"):
        export.require_assignment_scope(case.model, case.assignment, target=Target())


def test_export_cannot_join_partial_regimes_from_another_runtime(case):
    payload = _payload()
    next(row for row in payload["lane_eligibility"]["cells"]
         if row["id"] == "routed_moe_batch")["runtime"]["image"] = OTHER_IMAGE
    case.contract.write_text(json.dumps(payload))
    with pytest.raises(export.TesseraExportLaneError, match="regime|unattested"):
        export.require_assignment_scope(case.model, case.assignment, target=Target())


def test_export_shape_predicates_use_checkpoint_dimensions(case):
    payload = _payload()
    for row in payload["lane_eligibility"]["cells"]:
        row["predicates"] = [{"fact": "in_features", "op": "equals", "value": 128}]
    case.contract.write_text(json.dumps(payload))
    with pytest.raises(export.TesseraExportLaneError, match="regime|unattested"):
        export.require_assignment_scope(case.model, case.assignment, target=Target())


def test_matching_shape_predicate_cannot_claim_the_producers_fused_unit(case):
    payload = _payload()
    for row in payload["lane_eligibility"]["cells"]:
        row["predicates"] = [{"fact": "out_features", "op": "equals", "value": 64}]
    case.contract.write_text(json.dumps(payload))
    with pytest.raises(export.TesseraExportLaneError, match="predicate|projection"):
        export.require_assignment_scope(case.model, case.assignment, target=Target())


def test_export_does_not_change_plain_bf16_assignments(case):
    case.payload[DENSE] = "BF16"
    _scope(case)["by_unit"].pop(DENSE)
    _save(case)
    report = export.require_assignment_scope(case.model, case.assignment, target=Target())
    assert set(report["by_unit"]) == {EXPERT}


@pytest.mark.parametrize("location", ["reserved", "meta"])
def test_recipe_tp_conflicts_fail_export(case, location):
    _scope(case)["tp_degree"] = 2
    case.payload.setdefault("__prismaquant__" if location == "reserved" else "meta", {})["tp_degree"] = 4
    _save(case)
    error = "conflicting Tessera TP degrees" if location == "reserved" else "unsupported TP degree.*meta"
    with pytest.raises(export.TesseraExportLaneError, match=error):
        export.require_assignment_scope(case.model, case.assignment, target=Target())


@pytest.mark.parametrize("passthrough", ["BF16", "PASSTHROUGH"])
def test_qwen_export_preserves_explicit_bf16_head(case, passthrough):
    from prismaquant.model_profiles import detect_profile

    path = case.model / "model.safetensors"
    path.write_bytes(_source_header((DENSE, EXPERT, "lm_head")))
    case.payload["lm_head"] = passthrough
    _save(case)
    source = case.assignment.read_bytes()
    report = export.require_assignment_scope(case.model, case.assignment, target=Target())
    plan = export._write_plan_assignment(
        case.assignment, expected_sha256=hashlib.sha256(source).hexdigest(),
        model_path=case.model, profile=detect_profile(str(case.model)), admitted_head=True)
    assert set(report["by_unit"]) == {DENSE, EXPERT}
    assert set(json.loads(Path(plan["plan_assignment"]).read_text())) == {DENSE, EXPERT, "__prismaquant__"}
    path.write_bytes(_source_header((DENSE, EXPERT)))
    with pytest.raises(export.TesseraExportLaneError, match="passthrough requires a BF16 source tensor"):
        export.require_assignment_scope(case.model, case.assignment, target=Target())
    case.payload["lm_head"] = FORMAT
    _save(case)
    with pytest.raises(export.TesseraExportLaneError, match="output head refused"):
        export.require_assignment_scope(case.model, case.assignment, target=Target())


def test_legacy_unscoped_export_keeps_its_existing_behavior(case):
    payload = _payload()
    payload["lane_eligibility"]["schema"] = "tessera.lane-eligibility.v4"
    for row in payload["lane_eligibility"]["cells"]:
        row.pop("runtime")
    case.contract.write_text(json.dumps(payload))
    case.payload.pop("__prismaquant__")
    _save(case)
    assert export.require_assignment_scope(case.model, case.assignment) is None


def _isolate_other_gates(monkeypatch):
    monkeypatch.setattr(export, "require_declared_structure", lambda model: "routed_moe")
    monkeypatch.setattr(export, "require_executes_derived_from_contract", lambda: ())
    monkeypatch.setattr(export, "require_producer_tools", lambda: ())
    monkeypatch.setattr(export, "require_release_pin", lambda: None)
    monkeypatch.setattr(pin, "load_tessera_serving_runtime_pin",
                        lambda: SimpleNamespace(version="fixture", commit="f" * 40,
                                                serving_source_sha256=None))


def test_early_preflight_refuses_v5_without_an_explicit_target(case, monkeypatch):
    _isolate_other_gates(monkeypatch)
    with pytest.raises(export.TesseraExportLaneError, match="explicit.*target|target.*required"):
        export.preflight(case.model)


def test_later_preflight_calls_selected_unit_gate(case, monkeypatch):
    _isolate_other_gates(monkeypatch)
    _scope(case)["by_unit"][EXPERT]["structure"] = "dense"
    _save(case)
    with pytest.raises(export.TesseraExportLaneError, match="structure|context"):
        export.preflight(case.model, target=Target(), assignment_path=case.assignment)


def test_cli_passes_explicit_target_and_assignment_to_preflight(case, monkeypatch):
    calls = []

    def preflight(model, **kwargs):
        calls.append((model, kwargs))
        raise export.TesseraExportLaneError("fixture stop after observing boundary")

    monkeypatch.setattr(export, "preflight", preflight)
    assert export.main([
        "--model", str(case.model), "--assignment", str(case.assignment),
        "--tessera-platform", "sm_121", "--tessera-runtime-image", IMAGE,
        "--tessera-execution-mode", "eager", "--tessera-residency", "resident",
    ]) == 2
    assert len(calls) == 1
    assert calls[0][1]["target"].as_dict() == Target().as_dict()
    assert str(calls[0][1]["assignment_path"]) == str(case.assignment)


def test_shell_gates_selected_scope_before_the_external_translator():
    driver = (Path(__file__).parents[1] / "prismaquant" / "run-pipeline.sh").read_text()
    translator = driver.index('python3 -m prismaquant.tessera_plan_writer')
    gate = driver.rfind("python3 -m prismaquant.tessera_export_lane", 0, translator)
    invocation = driver[gate:driver.index("; then", gate)]
    assert '--assignment "${WORK_DIR}/artifacts/layer_config.json"' in invocation
    assert '"${TESSERA_SCOPE_ARGS[@]}"' in invocation
    for flag in ("platform", "runtime-image", "execution-mode", "residency"):
        assert f"--tessera-{flag}" in driver


@pytest.mark.parametrize("key,value", [
    ("TESSERA_PLATFORM", "sm_121"), ("TESSERA_RUNTIME_IMAGE", IMAGE),
    ("TESSERA_EXECUTION_MODE", "eager"), ("TESSERA_RESIDENCY", "resident"),
])
def test_tessera_plan_cache_identity_changes_with_serving_target(key, value):
    legacy = {"MODEL_PATH": "model", "TESSERA_PLAN_COVER": "as-allocated",
              "ASSIGNMENT_DIGEST": "a" * 64}
    before, missing = stage_settings_projection("tessera-plan", legacy)
    assert missing == []
    after, _ = stage_settings_projection("tessera-plan", {**legacy, key: value})
    assert after != before
    assert value in after.values()


def _run_format_policy(monkeypatch, capsys, tmp_path, *, body=FORMAT,
                     scoped=True, serialisable=True, cost_override="cost.pkl",
                     explicit_platform=True):
    """Execute the driver's real inline policy under CPU-only mocked formats."""
    from prismaquant import format_registry as fr
    from prismaquant import model_profiles
    from prismaquant.model_profiles.qwen3 import Qwen3Profile

    monkeypatch.setattr(model_profiles, "detect_profile", lambda _: Qwen3Profile())
    report = tmp_path / "prepriced.json"
    report.write_text('{"tp_degree": 1}')
    for key, value in {
        "MODEL_PATH": "fixture", "PQ_ALLOW_PINNED": "",
        "PQ_EXPORT_CONTAINER": "tessera", "PQ_BODY_FORMATS": body,
        "PQ_PREPRICED_COST_REPORT": str(report) if cost_override else "",
    }.items():
        monkeypatch.setenv(key, value)

    def get_format(value):
        if value == "TESSERA":
            raise KeyError("menu token is not a shape-free format")
        return SimpleNamespace(name=value)

    monkeypatch.setattr(fr, "get_format", get_format)
    monkeypatch.setattr(fr, "format_is_producer_eligible", lambda name, **kwargs:
                        name == "BF16" or bool(kwargs.get("context_by_unit")))
    monkeypatch.setattr(tessera_wire_plan, "tessera_rung_is_serialisable", lambda _: serialisable)
    args = ["fixture", "--target-profile", "tessera_research_sm121"]
    if scoped:
        args += ["--tessera-runtime-image", IMAGE,
                 "--tessera-execution-mode", "eager", "--tessera-residency", "resident"]
        if explicit_platform:
            args += ["--tessera-platform", "sm_121"]
    monkeypatch.setattr(sys, "argv", args)
    driver = (Path(__file__).parents[1] / "prismaquant" / "run-pipeline.sh").read_text()
    block = driver[driver.index('if ! FORMAT_POLICY_TEXT="$('):]
    program = block.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    exec(compile(program, "run-pipeline.sh:head-policy", "exec"), {"__name__": "__main__"})
    return capsys.readouterr().out.splitlines()


def test_actual_shell_body_defers_scoped_tessera_admission_to_per_unit_gate(monkeypatch, capsys, tmp_path):
    lines = _run_format_policy(monkeypatch, capsys, tmp_path)
    assert lines[0] == FORMAT
    assert lines[1] == ""


def test_actual_shell_preserves_the_prepriced_tessera_menu_token(monkeypatch, capsys, tmp_path):
    lines = _run_format_policy(monkeypatch, capsys, tmp_path, body="TESSERA,BF16")
    assert lines[0] == "TESSERA,BF16"


def test_actual_shell_binds_inherited_platform_to_plan_identity(monkeypatch, capsys, tmp_path):
    lines = _run_format_policy(monkeypatch, capsys, tmp_path, explicit_platform=False)
    assert lines[2] == "sm_121"
    driver = (Path(__file__).parents[1] / "prismaquant" / "run-pipeline.sh").read_text()
    assert '"TESSERA_PLATFORM=$TESSERA_RESOLVED_PLATFORM"' in driver


@pytest.mark.parametrize("kwargs", [
    {"scoped": False}, {"serialisable": False},
    {"body": "TESSERA", "cost_override": ""},
])
def test_actual_shell_keeps_unbound_unwritable_and_uncosted_refusals(monkeypatch, capsys, tmp_path, kwargs):
    with pytest.raises(SystemExit) as error:
        _run_format_policy(monkeypatch, capsys, tmp_path, **kwargs)
    assert error.value.code == 2


def test_export_cli_writes_existing_build_anchor_from_exact_raw_assignment(case, tmp_path, monkeypatch):
    _isolate_other_gates(monkeypatch)
    raw = json.dumps(case.payload, indent=3) + "\n\n"
    case.assignment.write_text(raw)
    output = tmp_path / "tessera_build.json"
    assert export.main([
        "--model", str(case.model), "--assignment", str(case.assignment),
        "--tessera-platform", "sm_121", "--tessera-runtime-image", IMAGE,
        "--tessera-execution-mode", "eager", "--tessera-residency", "resident",
        "--write-build-json", str(output),
    ]) == 0
    build = json.loads(output.read_text())
    assert build["layer_config_sha"] == hashlib.sha256(raw.encode()).hexdigest()
    from prismaquant.digests import canonical_json_sha256
    assert build["tessera_serving_scope_sha256"] == canonical_json_sha256(_scope(case), where="scope")
    assert build["tessera_serving_target"] == _scope(case)["target"]
    assert build["layer_config"] == str(case.assignment)
    assert build["source_model"] == str(case.model)
    # A recipe that carries no serving_lane_provenance stamps no histogram.
    assert "route_histogram" not in build


def test_export_build_anchor_carries_the_recipes_route_histogram(case, tmp_path, monkeypatch):
    # #1377: the card's route histogram is the recipe's, counted once.
    from prismaquant.shipcard import route_histogram_claim

    _isolate_other_gates(monkeypatch)
    provenance = {
        "units_total": 3,
        "route_status_counts": {"backed_with_serve_flag": 2, "no_declared_lane": 1},
        "activation_contracts": {"fp8_per_token_dynamic": 2},
        "by_unit": {DENSE: {"format": FORMAT}},
    }
    case.payload["__prismaquant__"]["serving_lane_provenance"] = provenance
    _save(case)
    output = tmp_path / "tessera_build.json"
    assert export.main([
        "--model", str(case.model), "--assignment", str(case.assignment),
        "--tessera-platform", "sm_121", "--tessera-runtime-image", IMAGE,
        "--tessera-execution-mode", "eager", "--tessera-residency", "resident",
        "--write-build-json", str(output),
    ]) == 0
    build = json.loads(output.read_text())
    assert build["route_histogram"] == route_histogram_claim(provenance)
    assert "by_unit" not in build["route_histogram"]


def test_export_build_anchor_requires_an_assignment(case, tmp_path):
    output = tmp_path / "tessera_build.json"
    assert export.main(["--model", str(case.model), "--write-build-json", str(output)]) == 2
    assert not output.exists()


def test_shell_passes_the_bound_build_json_to_lane_shipcard():
    driver = (Path(__file__).parents[1] / "prismaquant" / "run-pipeline.sh").read_text()
    assert '--write-build-json "$TESSERA_BUILD_JSON"' in driver
    opening = driver[driver.index("python3 -m prismaquant.lane_shipcard open"):]
    assert '--build-json "$TESSERA_BUILD_JSON"' in opening.split("; then", 1)[0]


# ---------------------------------------------------------------------------
# #1320: a fused module's per-member rungs need a serve receipt
# ---------------------------------------------------------------------------
QKV = tuple(f"model.layers.0.self_attn.{leaf}_proj" for leaf in ("q", "k", "v"))
QKV_GROUP = "model.layers.0.self_attn.qkv_proj"


def _fused_block(receipt):
    return {"schema": "tessera.fused-module.v1", "container": "TSRFUSE1",
            "fields": {"family": "shared", "structure": "shared", "grid": "shared",
                       "body": "shared", "plane": "shared", "columns": "shared",
                       "q256": "per_member", "rows": "per_member"},
            "sidecar_q256": "int_or_per_role_list", "mixed_rung_receipt": receipt}


def _with_qkv(case, formats, *, receipt=None):
    """Give the fixture a q/k/v fused module at ``formats``; ``receipt=None``
    publishes no ``fused_module`` block at all."""
    (case.model / "model.safetensors").write_bytes(_source_header((DENSE, EXPERT, *QKV)))
    for name, fmt in zip(QKV, formats):
        if fmt == "BF16":
            case.payload[name] = {"bits": 16, "group_size": 0, "data_type": "float",
                                  "act_bits": 16, "act_data_type": "float"}
        else:
            case.payload[name] = {"data_type": "tessera", "bits": 4, "tessera_format": fmt}
            _scope(case)["by_unit"][name] = _context()
    _save(case)
    payload = _payload()
    for row in payload["lane_eligibility"]["cells"]:
        row["rungs_q256"] = [896, 1024]
    if receipt is not None:
        payload["fused_module"] = _fused_block(receipt)
    case.contract.write_text(json.dumps(payload))


def test_uniform_fused_module_never_reads_the_licence(case):
    _with_qkv(case, [FORMAT] * 3)
    report = export.require_assignment_scope(case.model, case.assignment, target=Target())
    assert set(QKV) <= set(report["by_unit"])
    assert "fused_module" not in report


def test_mixed_rung_fused_module_is_refused_without_a_serve_receipt(case):
    _with_qkv(case, ["TESSERA_E4M3_K1_R896", FORMAT, FORMAT], receipt=False)
    with pytest.raises(export.TesseraExportLaneError,
                       match=r"mixed_rung_receipt=false.*qkv_proj"):
        export.require_assignment_scope(case.model, case.assignment, target=Target())


def test_mixed_rung_fused_module_with_a_receipt_is_reported(case):
    _with_qkv(case, ["TESSERA_E4M3_K1_R896", FORMAT, FORMAT], receipt=True)
    report = export.require_assignment_scope(case.model, case.assignment, target=Target())
    assert report["fused_module"]["mixed_rung_groups"] == [QKV_GROUP]
    assert report["fused_module"]["licence"]["mixed_rung_receipt"] is True


def test_mixed_rung_fused_module_needs_a_published_licence(case):
    _with_qkv(case, ["TESSERA_E4M3_K1_R896", FORMAT, FORMAT])
    with pytest.raises(export.TesseraExportLaneError, match="does not license"):
        export.require_assignment_scope(case.model, case.assignment, target=Target())


def test_fused_module_mixing_a_tessera_wire_with_bf16_is_refused(case):
    _with_qkv(case, [FORMAT, "BF16", FORMAT], receipt=True)
    with pytest.raises(export.TesseraExportLaneError, match="mix decoder families"):
        export.require_assignment_scope(case.model, case.assignment, target=Target())


# ---------------------------------------------------------------------------
# #1275: the GLM research route is admitted only by an explicit per-run override
# ---------------------------------------------------------------------------
RESEARCH_PROFILE = "glm_packed_research_sm121"
RESEARCH_REASON = "GLM-5.3 research export on sm_121; graph-mode route not yet qualified"


def _unqualified_contract(case, qualification="compile_only"):
    payload = _payload()
    for row in payload["lane_eligibility"]["cells"]:
        row["qualification"] = qualification
    case.contract.write_text(json.dumps(payload))


def _research_provenance():
    return {
        "units_total": 2,
        "route_status_counts": {"backed_with_serve_flag": 2},
        "activation_contracts": {"fp8_per_token_dynamic": 2},
        "by_unit": {DENSE: {"format": FORMAT}},
    }


def _research_argv(case, output, *extra):
    return [
        "--model", str(case.model), "--assignment", str(case.assignment),
        "--tessera-platform", "sm_121", "--tessera-runtime-image", IMAGE,
        "--tessera-execution-mode", "eager", "--tessera-residency", "resident",
        "--target-profile", RESEARCH_PROFILE,
        "--write-build-json", str(output), *extra,
    ]


def test_research_route_is_refused_without_the_override(case, tmp_path, monkeypatch, capsys):
    _isolate_other_gates(monkeypatch)
    _unqualified_contract(case)
    case.payload["__prismaquant__"]["serving_lane_provenance"] = _research_provenance()
    _save(case)
    output = tmp_path / "tessera_build.json"
    assert export.main(_research_argv(case, output)) == 2
    assert not output.exists()
    err = capsys.readouterr().err
    assert "selected Tessera route is" in err and "device_qualified" in err


@pytest.mark.parametrize("leaf,family,rung", [
    ("0.self_attn.o_proj", "TESSERA_E4M3_K1", 896),
    ("3.self_attn.q_b_proj", "TESSERA_E4M3_K1", 896),
    ("3.self_attn.kv_b_proj", "TESSERA_BF16_K1", 1792),
], ids=["kda", "mla", "kv_b_proj"])
def test_glm_attention_export_refuses_a_rung_without_a_cell(case, leaf, family, rung):
    name = "model.language_model.layers." + leaf
    (case.model / "config.json").write_text(json.dumps({
        "model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {"num_hidden_layers": 4, "num_nextn_predict_layers": 0,
                        "layer_types": ["linear_attention"] * 3 + ["deepseek_sparse_attention"]},
    }))
    (case.model / "model.safetensors").write_bytes(_source_header((name,), width=256))
    del case.payload[DENSE], case.payload[EXPERT]
    case.payload[name] = {"data_type": "tessera", "bits": 4, "tessera_format": f"{family}_R{rung}"}
    _scope(case)["by_unit"] = {name: _context()}
    _save(case)
    contract = _payload()
    if family == "TESSERA_BF16_K1":
        contract["formats"].append(dict(contract["formats"][0],
            family=family, name_pattern=family + "_R{k}"))
    case.contract.write_text(json.dumps(contract))

    with pytest.raises(export.TesseraExportLaneError, match="selected Tessera route is unattested") as refusal:
        export.require_assignment_scope(case.model, case.assignment, target=Target())
    assert name in str(refusal.value)


def test_research_route_override_stamps_the_override_and_the_histogram(
        case, tmp_path, monkeypatch):
    from prismaquant import shipcard
    from prismaquant.shipcard import route_histogram_claim

    _isolate_other_gates(monkeypatch)
    _unqualified_contract(case)
    provenance = _research_provenance()
    case.payload["__prismaquant__"]["serving_lane_provenance"] = provenance
    _save(case)
    output = tmp_path / "tessera_build.json"
    assert export.main(_research_argv(
        case, output, "--research-route-override", RESEARCH_REASON)) == 0
    build = json.loads(output.read_text())
    assert build["route_histogram"] == route_histogram_claim(provenance)
    override = build["research_route_override"]
    assert override["schema"] == "prismaquant.research_route_override/1"
    assert override["profile"] == RESEARCH_PROFILE
    assert override["reason"] == RESEARCH_REASON
    assert override["target_platform"] == "sm_121"
    admitted = override["admitted_units"]
    assert set(admitted) == {DENSE, EXPERT}
    assert all(row["qualifications"] == ["compile_only"] for row in admitted.values())
    assert shipcard.verify_research_route_override(build) == []


def test_research_override_needs_the_route_histogram(case, tmp_path, monkeypatch, capsys):
    _isolate_other_gates(monkeypatch)
    _unqualified_contract(case)
    _save(case)
    output = tmp_path / "tessera_build.json"
    assert export.main(_research_argv(
        case, output, "--research-route-override", RESEARCH_REASON)) == 2
    assert not output.exists()
    assert "route histogram" in capsys.readouterr().err


def test_override_is_refused_on_a_non_research_profile(case, tmp_path, monkeypatch, capsys):
    _isolate_other_gates(monkeypatch)
    _unqualified_contract(case)
    case.payload["__prismaquant__"]["serving_lane_provenance"] = _research_provenance()
    _save(case)
    output = tmp_path / "tessera_build.json"
    argv = _research_argv(case, output, "--research-route-override", RESEARCH_REASON)
    argv[argv.index(RESEARCH_PROFILE)] = "vllm_packed_moe"
    assert export.main(argv) == 2
    assert not output.exists()
    assert "emulation_only" in capsys.readouterr().err


def test_override_without_a_reason_is_refused(case, tmp_path, monkeypatch):
    _isolate_other_gates(monkeypatch)
    _unqualified_contract(case)
    case.payload["__prismaquant__"]["serving_lane_provenance"] = _research_provenance()
    _save(case)
    output = tmp_path / "tessera_build.json"
    assert export.main(_research_argv(
        case, output, "--research-route-override", "  ")) == 2
    assert not output.exists()


def test_override_leaves_a_qualified_route_unstamped_and_the_gate_strict(
        case, tmp_path, monkeypatch):
    # A route that is already backed needs no admission; the override only
    # ever records what it actually admitted.
    _isolate_other_gates(monkeypatch)
    case.payload["__prismaquant__"]["serving_lane_provenance"] = _research_provenance()
    _save(case)
    output = tmp_path / "tessera_build.json"
    assert export.main(_research_argv(
        case, output, "--research-route-override", RESEARCH_REASON)) == 0
    build = json.loads(output.read_text())
    assert build["research_route_override"]["admitted_units"] == {}


def test_verify_refuses_a_malformed_research_override():
    from prismaquant import shipcard

    good = {
        "schema": "prismaquant.research_route_override/1", "profile": RESEARCH_PROFILE,
        "reason": RESEARCH_REASON, "target_platform": "sm_121", "admitted_units": {},
    }
    assert shipcard.verify_research_route_override({"research_route_override": good}) == []
    assert shipcard.verify_research_route_override({}) == []
    for mutation in ({"schema": "x"}, {"reason": ""}, {"profile": "vllm_packed_moe"},
                     {"profile": "nope"}):
        bad = {**good, **mutation}
        assert shipcard.verify_research_route_override({"research_route_override": bad}), mutation


def test_shell_admits_an_undeclared_lane_only_through_the_research_override():
    driver = (Path(__file__).parents[1] / "prismaquant" / "run-pipeline.sh").read_text()
    # the knob becomes the preflight flag, and only the allocation-bound
    # preflight receives it (the early one has no allocation to admit)
    assert '--research-route-override "$TESSERA_RESEARCH_ROUTE_OVERRIDE"' in driver
    bound = driver[driver.index("--write-build-json \"$TESSERA_BUILD_JSON\""):]
    assert '"${TESSERA_RESEARCH_OVERRIDE_ARGS[@]}"' in bound.split("; then", 1)[0]
    # the lane-support refusal is skipped only for override + emulation_only
    gate = driver[driver.index("research_override = bool("):]
    gate = gate.split("print(resolved)", 1)[0]
    assert "load_serving_profile(resolved).emulation_only" in gate
    assert "require_lane_supported(profile" in gate
    # the override is part of the settings hash
    assert '"TESSERA_RESEARCH_ROUTE_OVERRIDE=$TESSERA_RESEARCH_ROUTE_OVERRIDE"' in driver


@pytest.mark.parametrize("choice_t2,context_t2", [(True, True), (False, True), (True, False)])
def test_export_binds_the_recorded_operator(case, monkeypatch, choice_t2, context_t2):
    from prismaquant import lane_eligibility
    from prismaquant.activation_operators import FP8_T2

    if choice_t2:
        case.payload[DENSE]["activation_contract"] = FP8_T2
    _scope(case)["by_unit"][DENSE]["activation_contract"] = FP8_T2 if context_t2 else "fp8_per_token_dynamic"
    _save(case)
    table = lane_eligibility.load_eligibility_table(contract_path=case.contract)
    scoped = replace(table, cells=tuple(replace(cell, activation_contract=FP8_T2)
        if cell.structure == "dense" else cell for cell in table.cells))
    monkeypatch.setattr(lane_eligibility, "load_eligibility_table", lambda **kwargs: scoped)
    if choice_t2 != context_t2:
        with pytest.raises(export.TesseraExportLaneError, match="allocation context disagrees"):
            export.require_assignment_scope(case.model, case.assignment, target=Target())
        return
    result = export.require_assignment_scope(case.model, case.assignment, target=Target())
    assert {row["activation_contract"] for row in result["by_unit"][DENSE]["regime_routes"]} == {FP8_T2}


@pytest.mark.parametrize("rows,tp,tied,conflict,expected", [
    (64, 1, False, None, True),
    (154880, 2, False, None, True),
    (154879, 2, False, None, False),
    (154880, 4, False, None, False),
    (64, 1, True, None, False),
    (64, 1, False, "lm_head.wire_bytes", False),
    (64, 1, False, "language_model.lm_head.wire_bytes", False),
    (64, 1, False, "unlisted", False),
])
def test_current_pin_head_producer_and_cell_admission(tmp_path, rows, tp, tied, conflict, expected):
    import torch
    from safetensors.torch import save_file
    from prismaquant.model_profiles.glm5_next import Glm5NextProfile
    from prismaquant.tessera_menu import tessera_output_head_formats
    from prismaquant.tessera_serving_scope import ServingTarget, scope_provenance

    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next", "vocab_size": rows, "hidden_size": 256,
        "tie_word_embeddings": tied, "num_hidden_layers": 1, "num_nextn_predict_layers": 0,
    }))
    tensors = {"lm_head.weight": torch.zeros((rows, 256), dtype=torch.bfloat16)}
    if conflict == "unlisted":
        tensors["lm_head.wire_bytes"] = torch.zeros(1, dtype=torch.uint8)
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"lm_head.weight": "model.safetensors"},
        }))
    elif conflict:
        save_file({conflict: torch.zeros(1, dtype=torch.uint8)}, tmp_path / "other.safetensors")
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"lm_head.weight": "model.safetensors", conflict: "other.safetensors"},
        }))
    save_file(tensors, tmp_path / "model.safetensors")
    profile = Glm5NextProfile()
    target = ServingTarget(
        platform="sm_121", execution_mode="eager", residency="resident",
        runtime_image="localhost/prismaquant/spark-vllm-nccl230@sha256:"
                      "5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a",
    )
    context = target.context("dense")
    fmt = "TESSERA_E4M3_K1_R1024"
    head = "language_model.lm_head" if expected and tp == 2 else "lm_head"
    scope = scope_provenance(target, {head: context}, tp_degree=tp)
    allocation = tmp_path / "layer_config.json"
    allocation.write_text(json.dumps({
        head: fmt, "__prismaquant__": {
            "export_container": "tessera", "tessera_serving_scope": scope,
        },
    }))
    admitted = tessera_output_head_formats(tmp_path, profile, context, tensor_parallel=tp)
    if expected:
        assert {"BF16", fmt} <= admitted
        bf16 = {f"TESSERA_BF16_K1_R{rung}" for rung in (832, 880, 896, 960, 1024, 1088, 1152)} if tp == 1 else set()
        assert {name for name in admitted if name.startswith("TESSERA_BF16_")} == bf16
        assert all(name == "BF16" or name.startswith("TESSERA_E4M3_") for name in admitted - bf16)
        foreign = replace(context, runtime_image="vllm/vllm-openai@sha256:" + "a" * 64)
        assert tessera_output_head_formats(tmp_path, profile, foreign) == frozenset()
    else:
        assert admitted == frozenset()
    if tp > 1:
        if expected:
            report = export.require_assignment_scope(tmp_path, allocation, target=target)
            assert report["tp_degree"] == tp and set(report["by_unit"]) == {head}
            original = allocation.read_bytes()
            result = export._write_plan_assignment(
                allocation, expected_sha256=hashlib.sha256(original).hexdigest(),
                profile=profile, model_path=tmp_path, admitted_head=True)
            plan = json.loads(Path(result["plan_assignment"]).read_bytes())
            assert plan["lm_head"] == fmt and head not in plan
            from prismaquant.tessera_plan_writer import main as write_plan

            producer_plan = tmp_path / "plan.json"
            assert write_plan([result["plan_assignment"], str(tmp_path), str(producer_plan), "--no-uniform-control"]) == 0
            choice = json.loads(producer_plan.read_bytes())["lm_head.weight"]
            assert (choice["grid"], choice["q256"]) == ("E4M3", 1024)
            assert allocation.read_bytes() == original
        else:
            with pytest.raises(export.TesseraExportLaneError, match="output head refused"):
                export.require_assignment_scope(tmp_path, allocation, target=target)
