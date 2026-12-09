"""Check the pipeline shell contract without a model load."""

from functools import cache
import json
import os
import pickle
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "prismaquant/run-pipeline.sh"


def section(start, end):
    source = SCRIPT.read_text()
    first = source.index(start)
    return source[first:source.index(end, first)]


def stage_request():
    from prismaquant.pipeline import STAGE_SETTINGS_KEYS

    return {source: "unchanged" for keys in STAGE_SETTINGS_KEYS.values()
            for _, source in keys}


def run_shell(tmp_path):
    guard = section("require_stage_settings() {", "# CB / GGUF col-weights")
    loop = section("      VAK_PART_FILES=()", "      # Lazy expert fill")
    body = guard + "\nVALIDATED_ASSIGNMENT_ARGS=(--assignment " + shlex.quote(
        f"row={tmp_path / 'assignment.json'}") + ")\n" + loop
    env = dict(os.environ, VAK_PART_DIR=str(tmp_path), WORK_DIR=str(tmp_path),
               STAGE_SETTINGS_PATH=str(tmp_path / "stage_settings.json"),
               FRONTIER_DRAW_DIGEST="a" * 32,
               VALIDATED_FRONTIER_DATASET=str(tmp_path / "corpus.txt"))
    env["AUDIT_PYTHON"] = sys.executable
    wrapper = 'set -euo pipefail\npython3() { "$AUDIT_PYTHON" "$@"; }\n'
    return subprocess.run(["bash", "-c", wrapper + body + 'printf "%s\\n" "${VAK_PART_FILES[@]}"'],
                          env=env, text=True, capture_output=True)


def select_point(tmp_path):
    """The shell loop's two calls for one row, in process: the request digest and the settings guard."""
    from prismaquant import pipeline

    digest = pipeline.frontier_request_digest(
        tmp_path / "artifacts/layer_config.json", tmp_path / "assignment.json", tmp_path / "corpus.txt", "a" * 32)
    part = tmp_path / f"vak_row_{digest}.json"
    code, messages = pipeline.check_stage_settings(
        part, "frontier-kl-point", json.loads((tmp_path / "stage_settings.json").read_text()),
        overrides={"FRONTIER_REQUEST_DIGEST": digest})
    assert code == 0, messages
    return part


def _measure_point(tmp_path, shape):
    from prismaquant.pipeline import stage_settings_document

    settings = stage_request()
    request = tmp_path / "stage_settings.json"
    request.write_text(json.dumps(stage_settings_document(settings)))
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (tmp_path / "logs").mkdir()
    base = artifacts / "layer_config.json"
    base_payload = {"base": "BF16", "__prismaquant__": {
        "solve_diagnostics": {"4.75": {"solver_seconds": 1.0}},
    }}
    base.write_text(json.dumps(base_payload))
    assignment = tmp_path / "assignment.json"
    candidate_assignment = {"q": "NVFP4"}
    candidate_payload = candidate_assignment
    if shape == "pareto-v2":
        candidate_payload = {
            "schema": "prismaquant.allocator.pareto_assignment.v2",
            "label": "allocator_target_4p7500_achieved_4p5000_fixture",
            "source": "allocator_pareto",
            "target_bits": 4.75,
            "achieved_bits": 4.5,
            "bits_total": 576.0,
            "bits_total_with_aux": 576.0,
            "predicted_dloss": 0.125,
            "total_predicted_dloss_with_aux": 0.125,
            "format_counts": {"NVFP4": 1},
            "artifact_bytes": None,
            "artifact_byte_scope": None,
            "artifact_tensor_payload_bytes": None,
            "artifact_tensor_payload_scope": None,
            "whole_artifact_upper_bound_bytes": None,
            "target_profile": "vllm_packed_moe",
            "assignment": candidate_assignment,
        }
    assignment.write_text(json.dumps(candidate_payload, indent=2, sort_keys=True) + "\n")
    corpus = tmp_path / "corpus.txt"
    corpus.write_bytes(b"calibration text\n")
    from prismaquant.production_weight_cache import ProductionWeightCache
    probe, costs, cache = (tmp_path / name for name in ("probe.pkl", "cost.pkl", "cache.pkl"))
    probe.write_bytes(pickle.dumps({"stats": {}}))
    costs.write_bytes(pickle.dumps({"costs": {}, "provenance": {}}))
    cache.write_bytes(pickle.dumps(ProductionWeightCache(weights={}, levers={}, metadata={})))
    select_point(tmp_path).write_text(json.dumps({"results": [{"label": "row"}]}))
    return tmp_path


@pytest.fixture(scope="module")
def measured_point(tmp_path_factory):
    @cache
    def prepare(shape):
        return _measure_point(tmp_path_factory.mktemp(shape), shape)

    return prepare


REUSE_CHANGES = [
    "unchanged", "changed-candidate", "rewritten-metadata", "base-solver-seconds",
    "changed-base", "changed-corpus", "candidate-metadata",
]


def _change_inputs(tmp_path, shape, change, measured_point):
    shutil.copytree(measured_point(shape), tmp_path, dirs_exist_ok=True)
    original, = (path for path in tmp_path.glob("vak_row_*.json") if not path.name.endswith(".settings.json"))
    base = tmp_path / "artifacts/layer_config.json"
    base_payload = json.loads(base.read_text())
    assignment = tmp_path / "assignment.json"
    candidate_payload = json.loads(assignment.read_text())
    candidate_assignment = candidate_payload["assignment"] if shape == "pareto-v2" else candidate_payload
    corpus, costs, cache = (tmp_path / name for name in ("corpus.txt", "cost.pkl", "cache.pkl"))
    if change == "changed-candidate":
        candidate_assignment["q"] = "FP8_DYNAMIC"
        assignment.write_text(json.dumps(candidate_payload))
    if change == "base-solver-seconds":
        base_payload["__prismaquant__"]["solve_diagnostics"]["4.75"]["solver_seconds"] = 2.0
        base.write_text(json.dumps(base_payload))
    if change == "changed-base":
        base_payload["base"] = "FP8_DYNAMIC"
        base.write_text(json.dumps(base_payload))
    if change == "changed-corpus":
        corpus.write_bytes(b"Calibration text\n")
    if change in {"candidate-metadata", "nested-metadata"}:
        metadata_owner = candidate_assignment if change == "nested-metadata" else candidate_payload
        metadata_owner["__prismaquant__"] = {
            "solve_diagnostics": {"4.75": {"solver_seconds": 2.0}},
        }
        assignment.write_text(json.dumps(candidate_payload))
    if change == "wrapper-metadata":
        candidate_payload["predicted_dloss"] = 0.25
        assignment.write_text(json.dumps(candidate_payload))
    if change == "rewritten-metadata":
        payload = pickle.loads(costs.read_bytes())
        payload["provenance"]["additivity"] = {"measured_kl": 0.125}
        costs.write_bytes(pickle.dumps(payload))
        payload = pickle.loads(cache.read_bytes())
        payload.metadata["lazy_expert_renders"] = 1
        cache.write_bytes(pickle.dumps(payload))
    return original, assignment, candidate_payload


@pytest.mark.parametrize(("shape", "change"), [("flat", change) for change in REUSE_CHANGES])
def test_inplace_point_reuse_binds_current_assignment(tmp_path, shape, change, measured_point):
    """The shipped shell loop reuses a point only for the bytes it measured."""
    original, _, _ = _change_inputs(tmp_path, shape, change, measured_point)
    result = run_shell(tmp_path)
    assert result.returncode == 0, result.stderr
    _assert_reuse(Path(result.stdout.splitlines()[-1]), original, change)


@pytest.mark.parametrize("change", REUSE_CHANGES + ["wrapper-metadata", "nested-metadata"])
def test_pareto_v2_point_reuse_binds_current_assignment(tmp_path, change, measured_point):
    """The same binding for the pareto-v2 envelope; the shell digests raw bytes, so its shape does not matter."""
    original, assignment, candidate_payload = _change_inputs(tmp_path, "pareto-v2", change, measured_point)
    _assert_reuse(select_point(tmp_path), original, change)
    if change == "nested-metadata":
        from prismaquant.layer_config import layer_config_entries

        with pytest.raises(ValueError, match="__prismaquant__ belongs outside the assignment"):
            layer_config_entries(candidate_payload, where=str(assignment))


def _assert_reuse(selected, original, change):
    if change in {"unchanged", "rewritten-metadata"}:
        assert selected == original and selected.is_file()
    else:
        assert selected != original and not selected.exists()


def test_assignment_reader_refuses_nonexportable_selection_request(tmp_path):
    from prismaquant.layer_config import load_assignment
    from prismaquant.tessera_materialization import REQUEST_SCHEMA

    path = tmp_path / "selection.json"
    path.write_text(json.dumps({
        "schema": REQUEST_SCHEMA,
        "status": "selection_only_nonexportable",
        "assignment": {"q": "NVFP4"},
    }))
    with pytest.raises(ValueError):
        load_assignment(path)


def test_assignment_reader_preserves_flat_assignment_module(tmp_path):
    from prismaquant.layer_config import load_assignment

    path = tmp_path / "layer_config.json"
    path.write_text(json.dumps({"assignment": {"data_type": "nv_fp", "bits": 4}}))
    assert load_assignment(path) == {"assignment": "NVFP4"}


@pytest.mark.parametrize("payload", [
    {"schema": "prismaquant.allocator.pareto_assignment.v3", "assignment": {"q": "BF16"}},
    {"schema": "prismaquant.allocator.pareto_assignment.v2"},
    *({"schema": "prismaquant.allocator.pareto_assignment.v2", "assignment": value}
      for value in (None, [], "BF16", 1)),
    {"schema": "prismaquant.allocator.pareto_assignment.v2", "assignment": {"q": 0.5}},
    {"schema": "prismaquant.allocator.pareto_assignment.v2", "assignment": {
        "schema": "prismaquant.allocator.pareto_assignment.v2", "assignment": {"q": "BF16"},
    }},
])
def test_assignment_reader_refuses_malformed_pareto_envelope(tmp_path, payload):
    from prismaquant.layer_config import load_assignment

    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_assignment(path)
