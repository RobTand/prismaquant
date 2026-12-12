"""Check the pipeline shell contract without a model load."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "prismaquant/run-pipeline.sh"


def section(start, end):
    source = SCRIPT.read_text()
    first = source.index(start)
    return source[first:source.index(end, first)]


def stage_request():
    from prismaquant.pipeline import STAGE_SETTINGS_KEYS

    return {source: "unchanged" for keys in STAGE_SETTINGS_KEYS.values()
            for _, source in keys if source != "IGNORE"}


def write_measurement(values, assignment_path, output, *, kl=0.125, stderr=0.01):
    from prismaquant.digests import DIRECT_UTF8_STRICT, file_digest_sha256hex
    from prismaquant.streamed_model_identity import read_production_cache_index
    from prismaquant.footprint import assignment_serialization_sha256
    from prismaquant.layer_config import RESOLVED_ASSIGNMENT_SCHEMA, load_assignment

    assignment = load_assignment(assignment_path)
    digest = assignment_serialization_sha256(assignment)
    cache, cache_digest = read_production_cache_index(
        values["PRODUCTION_RENDER_COST_CACHE_PATH"], file_digest_sha256hex)
    draw = values["AUDIT_DRAW_HASH"]
    evidence = {
        "draw_digest": draw, "kl_scope": "full_sequence", "cache_sha256": cache_digest,
        "source_binding": cache.metadata["source_binding"],
        "render_files": cache.assignment_file_digests(assignment, {}),
    }
    resolved = {
        "schema": RESOLVED_ASSIGNMENT_SCHEMA, "assignment": assignment,
        "assignment_sha256": digest, "effective_assignment_sha256": digest, "profile_pins": [],
        "measurement_inputs": evidence,
    }
    Path(output).write_text(json.dumps({
        "model": values["MODEL_PATH"],
        "production_cache": {"sha256": cache_digest, "path": str(values["PRODUCTION_RENDER_COST_CACHE_PATH"])},
        "calibration": {"calib_hash": draw, "kl_scope": "full_sequence"},
        "results": [{
            "label": "selected", "kl_scope": "full_sequence", "kl_mean": kl, "kl_stderr": stderr, "profile_pins": [],
            "assignment_sha256": digest, "resolved_assignment_payload": resolved,
            "resolved_assignment_payload_sha256": DIRECT_UTF8_STRICT.sha256(resolved),
            "measurement_inputs": evidence,
        }],
    }))


def run_shell(tmp_path, body, values):
    env = dict(os.environ, **{key: str(value) for key, value in values.items()})
    env["AUDIT_PYTHON"] = sys.executable
    env["AUDIT_CALLS"] = str(tmp_path / "calls.txt")
    env["AUDIT_HELPER"] = __file__
    wrapper = r'''
set -euo pipefail
python3() {
  if [[ "${1:-}" == "-m" && ( "${2:-}" == "prismaquant.validate_assignments_kl" || "${2:-}" == "prismaquant.aura_cost" ) ]]; then
    printf '%s\n' "$*" >> "$AUDIT_CALLS"
    if [[ "${AUDIT_VALIDATE_FAIL:-0}" == "1" ]]; then return 1; fi
    "$AUDIT_PYTHON" - "$@" <<'PYSTUB'
import os
import runpy
import sys
args = sys.argv
write = runpy.run_path(os.environ["AUDIT_HELPER"])["write_measurement"]
write(os.environ, args[args.index("--base-assignment") + 1],
      args[args.index("--output") + 1], kl=0.75, stderr=0.02)
PYSTUB
    return 0
  fi
  if [[ "${1:-} ${2:-} ${3:-}" == "-m prismaquant.pipeline --calibration-hash" &&
        "${AUDIT_REAL_CALIBRATION:-0}" != 1 ]]; then
    "$AUDIT_PYTHON" -c '
import sys, torch
from prismaquant import pipeline
from types import SimpleNamespace
class Tokenizer:
    eos_token_id = 0
    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[int(token) for token in text.split()]]))
pipeline._calibration_tokenizer = lambda _model: Tokenizer()
raise SystemExit(pipeline.main(sys.argv[3:]))
' "$@"
    return $?
  fi
  "$AUDIT_PYTHON" "$@"
}
'''
    return subprocess.run(["bash", "-c", wrapper + body], env=env,
                          text=True, capture_output=True)



@pytest.mark.parametrize("mode", ["surrogate"])  # the tested block reads no SELECTION_MODE
def test_additivity_does_not_reuse_old_frontier_in_surrogate_run(tmp_path, mode):
    values, _settings = measurement_environment(tmp_path)
    artifacts = tmp_path / "artifacts"
    (artifacts / "validated_frontier_kl.json").write_text(json.dumps({
        "results": [{"label": "old", "kl_mean": 0.125, "kl_stderr": 0.01}],
    }))
    (artifacts / "validated_frontier_selection.json").write_text(json.dumps({
        "selected": {"label": "old"},
    }))
    block = section('  AURA_ADDITIVITY_JSON=', '  if [[ -n "$AURA_MEASURED_KL" ]]; then')
    values.update(SELECTION_MODE=mode, AURA_ADDITIVITY_GATE="report")
    result = run_shell(tmp_path, block + '\nprintf "%s" "$AURA_MEASURED_KL"', values)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "", "The report adopted an old frontier KL."


@pytest.mark.parametrize("fails", [False, True])
def test_additivity_remeasures_old_single_assignment(tmp_path, fails):
    values, _settings = measurement_environment(tmp_path)
    (tmp_path / "artifacts/aura_additivity_kl.json").write_text(json.dumps({
        "results": [{"label": "selected", "kl_mean": 0.125}],
    }))
    block = section('  AURA_ADDITIVITY_JSON=', '  if [[ -n "$AURA_MEASURED_KL" ]]; then')
    values["AUDIT_VALIDATE_FAIL"] = int(fails)
    result = run_shell(tmp_path, block + '\nprintf "AUDIT_RESULT=%s" "$AURA_MEASURED_KL"', values)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "calls.txt").exists(), "The report reused an old single-assignment KL."
    assert "--allow-pinned conv.out_proj" in (tmp_path / "calls.txt").read_text()
    assert result.stdout.endswith("AUDIT_RESULT=" + ("" if fails else "0.75"))


def measurement_environment(tmp_path, *, real_calibration=False, model=None):
    import pickle
    import torch
    from safetensors.torch import save_file
    from prismaquant.pipeline import stage_settings_document
    from prismaquant.calibration_data import load_calibration
    from prismaquant.perturbed_x_cache import calibration_data_hash
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant.streamed_model_identity import build_source_model_binding

    class Tokenizer:
        eos_token_id = 0
        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[int(t) for t in text.split()]]))

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir(exist_ok=True)
    (tmp_path / "logs").mkdir(exist_ok=True)
    assignment = artifacts / "layer_config.json"
    assignment.write_text('{"q": "FP8_DYNAMIC"}')
    rows = [[1000 * r + i for i in range(128)] for r in range(40)]
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(
        json.dumps({"text": " ".join(map(str, row))}) + "\n" for row in rows))
    model = model or tmp_path / "checkpoint"
    if not model.exists():
        model.mkdir()
        (model / "config.json").write_text('{"model_type": "test"}')
    save_file({"q.weight": torch.ones(2, 2)}, str(model / "model.safetensors"))
    if real_calibration:
        from tokenizers import Tokenizer as FastTokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast

        tokenizer = FastTokenizer(WordLevel({str(i): i for i in range(rows[-1][-1] + 1)}))
        tokenizer.pre_tokenizer = WhitespaceSplit()
        PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(str(model))
    cache = artifacts / "cache.pkl"
    render = artifacts / "render.pt"
    torch.save(torch.ones(2, 2), render)
    cache.write_bytes(pickle.dumps(ProductionWeightCache(
        weights={("q", "FP8_E4M3"): render.name}, cache_dir=str(artifacts), levers={},
        metadata={"source_binding": build_source_model_binding(model, dtype=torch.bfloat16)},
    )))
    settings = dict(stage_request(), MODEL_PATH=str(model), FORMATS="FP8_DYNAMIC", ALLOW_PINNED="conv.out_proj")
    request = artifacts / "stage_settings.json"
    request.write_text(json.dumps(stage_settings_document(settings)))
    draw_hash = calibration_data_hash(load_calibration(Tokenizer(), str(corpus), 8, 128))
    return {
        "WORK_DIR": tmp_path, "STAGE_SETTINGS_PATH": request,
        "SELECTION_MODE": "surrogate", "AURA_ADDITIVITY_GATE": "measure",
        "MODEL_PATH": str(model), "PROBE_PATH": cache, "COST_PATH": cache,
        "FORMATS": "FP8_DYNAMIC", "DATASET": corpus, "AURA_COST_NSAMPLES": 8,
        "AURA_COST_SEQLEN": 128, "AURA_COST_CALIB_SEED": 42, "DEVICE": "cuda",
        "PRODUCTION_RENDER_COST_CACHE_PATH": cache, "PRODUCTION_RENDER_COST_CACHE_DIR": artifacts,
        "ALLOW_PINNED": "conv.out_proj",
        "AUDIT_DRAW_HASH": draw_hash, "AUDIT_REAL_CALIBRATION": int(real_calibration),
    }, settings


def test_resume_checks_raw_before_recache_and_binds_selected_bytes(tmp_path):
    import pickle
    from prismaquant import pipeline
    from prismaquant.digests import DIRECT_ASCII_LAX, DIRECT_UTF8_STRICT, file_sha256hex
    from prismaquant.layer_config import load_assignment

    subprocess.run(["bash", "-n", SCRIPT], check=True)
    values, settings = measurement_environment(tmp_path)
    raw = values["PRODUCTION_RENDER_COST_CACHE_PATH"]
    output = raw.with_name("recached.pkl")
    assignment = raw.with_name("layer_config.json")
    cache = pickle.loads(raw.read_bytes())
    cache.metadata["max_act_rows"] = 128
    raw.write_bytes(pickle.dumps(cache))
    settings.update(ASSIGNMENT_DIGEST=file_sha256hex(assignment), RAW_INDEX_SHA256=file_sha256hex(raw),
                    PRODUCTION_RECACHE_MICROBATCH="2", PRODUCTION_CACHE_MAX_ACT_ROWS="128",
                    RENDER_LEVERS_SHA256=DIRECT_UTF8_STRICT.sha256({}))

    def check(path, publish=False):
        stage = "production-cache-raw" if path == raw else "production-cache-recached"
        return pipeline.check_stage_settings(path, stage, pipeline.stage_settings_document(settings),
            assignment_path=assignment, cache_dir=raw.parent, publish=publish)[0]

    assert check(raw) == 2
    assert check(raw, True) == check(raw) == 0
    assert check(output, True) == 2
    values.update(PROD_CACHE_DIR=raw.parent, PROD_CACHE_RAW=raw, CACHE_FORMATS=settings["CACHE_FORMATS"],
                  LC_DIGEST=settings["ASSIGNMENT_DIGEST"])
    request = dict(settings, RENDER_LEVERS_SHA256=DIRECT_UTF8_STRICT.sha256({"gptq": False}))
    values["STAGE_SETTINGS_PATH"].write_text(json.dumps(pipeline.stage_settings_document(request)))
    block = section("require_stage_settings() {", "# CB / GGUF col-weights") + section(
        "verify_raw_cache() {", 'PRODUCTION_CACHE_PATH=""')
    result = run_shell(tmp_path, block + "ensure_raw_cache production-cache-raw assignment\necho recache", values)
    assert result.returncode == 2 and "render options" in result.stdout, result.stderr
    assert "recache" not in result.stdout and not Path(f"{output}.settings.json").exists()
    selected = load_assignment(assignment)
    cache.metadata["activation_recache"] = dict(
        raw_index_sha256=file_sha256hex(raw), render_levers_sha256=settings["RENDER_LEVERS_SHA256"],
        assignment_sha256=DIRECT_ASCII_LAX.sha256(selected), microbatch_size=2,
        render_files=cache.assignment_file_digests(selected, {}))
    output.write_bytes(pickle.dumps(cache))
    assert check(output, True) == check(output) == 0
    original = raw.read_bytes()
    raw.write_bytes(original + b"drift")
    settings["RAW_INDEX_SHA256"] = file_sha256hex(raw)
    assert check(raw) == check(output, True) == 2
    raw.write_bytes(original)
    settings["RAW_INDEX_SHA256"] = file_sha256hex(raw)
    assert check(raw) == check(output) == 0
    raw.with_name("render.pt").write_bytes(b"changed")
    assert check(raw) == check(output) == 2


@pytest.mark.parametrize("record_name", ["validated_frontier_kl.json", "aura_additivity_kl.json"])
def test_bound_assignment_and_draw_reuses_measurement(tmp_path, record_name):
    from prismaquant import pipeline
    from prismaquant.digests import file_sha256hex

    values, settings = measurement_environment(
        tmp_path, real_calibration=record_name == "validated_frontier_kl.json")
    assignment = tmp_path / "artifacts/layer_config.json"
    record = tmp_path / "artifacts" / record_name
    write_measurement(values, assignment, record)
    projection, missing = pipeline.stage_settings_projection(
        "assignment-kl", dict(settings,
            ASSIGNMENT_DIGEST=file_sha256hex(assignment),
            DRAW_DIGEST=values["AUDIT_DRAW_HASH"],
            MEASUREMENT_DIGEST=file_sha256hex(record),
            MEASUREMENT_CACHE_DIGEST=file_sha256hex(values["PRODUCTION_RENDER_COST_CACHE_PATH"]))) if "assignment-kl" in pipeline.STAGE_SETTINGS_KEYS else ({}, [])
    assert not missing
    Path(str(record) + ".settings.json").write_text(json.dumps({
        "schema": pipeline.STAGE_MANIFEST_SCHEMA, "stages": {"assignment-kl": projection},
    }))
    block = section('  AURA_ADDITIVITY_JSON=', '  if [[ -n "$AURA_MEASURED_KL" ]]; then')
    result = run_shell(tmp_path, block + '\nprintf "AUDIT_RESULT=%s" "$AURA_MEASURED_KL"', values)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "calls.txt").exists(), "The bound record triggered a new KL measurement."
    assert result.stdout.endswith("AUDIT_RESULT=0.125")


@pytest.mark.parametrize("drift", [
    "assignment_bytes", "draw", "result_bytes", "cache", "backing", "override",
    "symlink", "source", "render", "pins",
])
def test_bound_record_rejects_changed_inputs(tmp_path, drift):
    from prismaquant import pipeline

    values, settings = measurement_environment(tmp_path)
    assignment = tmp_path / "artifacts/layer_config.json"
    record = tmp_path / "artifacts/aura_additivity_kl.json"
    backing = assignment.parent / "render.pt"
    if drift == "symlink":
        original = backing.with_name("original.pt")
        backing.rename(original)
        backing.symlink_to(original)
    write_measurement(values, assignment, record)
    document = pipeline.stage_settings_document(settings)
    kwargs = dict(draw_digest=values["AUDIT_DRAW_HASH"], cache_path=values["PRODUCTION_RENDER_COST_CACHE_PATH"])
    assert pipeline.assignment_kl_measurement(record, assignment, document, record=True, **kwargs) == (0.125, 0.01)
    if drift == "assignment_bytes":
        assignment.write_text(assignment.read_text() + "\n")
    elif drift == "draw":
        kwargs["draw_digest"] = "another-draw"
    elif drift == "result_bytes":
        record.write_text(record.read_text() + "\n")
    elif drift == "cache":
        Path(values["PRODUCTION_RENDER_COST_CACHE_PATH"]).write_bytes(b"new-cache")
    elif drift == "backing":
        replacement = tmp_path / "replacement.pt"
        replacement.write_bytes(b"replaced")
        replacement.replace(backing)
    elif drift == "override":
        override = tmp_path / "other-renders"
        override.mkdir()
        (override / backing.name).write_bytes(b"different render")
        kwargs["cache_dir_override"] = override
    elif drift == "symlink":
        replacement = tmp_path / "replacement.pt"
        replacement.write_bytes(b"different render")
        new_link = backing.with_name("new-link.pt")
        new_link.symlink_to(replacement)
        new_link.replace(backing)
    elif drift == "source":
        import torch
        from safetensors.torch import save_file

        save_file({"q.weight": torch.zeros(2, 2)},
                  Path(values["MODEL_PATH"]) / "model.safetensors")
    else:
        settings["ALLOW_PINNED" if drift == "pins" else "PRISMAQUANT_GPTQ_DAMP"] = "changed"
        document = pipeline.stage_settings_document(settings)
    assert pipeline.assignment_kl_measurement(record, assignment, document, **kwargs) is None
    if drift != "result_bytes":
        assert pipeline.assignment_kl_measurement(record, assignment, document, record=True, **kwargs) is None


def test_frontier_rechecks_losing_disk_render(tmp_path):
    import torch
    from prismaquant import pipeline

    values, _ = measurement_environment(tmp_path)
    root = tmp_path / "artifacts"
    control, candidate = root / "control.json", root / "candidate.json"
    fixed = root / "fixed.json"
    fixed.write_text('{"q":"BF16"}')
    write_measurement(values, fixed, control, kl=0.1)
    write_measurement(values, root / "layer_config.json", candidate, kl=0.5)
    paths = [control, candidate]
    args = (values["MODEL_PATH"], values["PRODUCTION_RENDER_COST_CACHE_PATH"],
            root, values["AUDIT_DRAW_HASH"], "full_sequence")
    assert pipeline.stale_frontier_measurements(paths, *args) == []
    torch.save(torch.zeros(2, 2), root / "render.pt")
    assert pipeline.stale_frontier_measurements(paths, *args) == [candidate]


@pytest.mark.parametrize("field", [
    "kl_scope", "token_scope", "eval_protocol", "cache_sha256", "source_binding", "render_files", "draw_digest",
])
def test_frontier_merge_refuses_incompatible_inputs(tmp_path, field):
    from prismaquant import pipeline
    from prismaquant.digests import DIRECT_UTF8_STRICT

    values, _ = measurement_environment(tmp_path)
    root = tmp_path / "artifacts"
    first, second = root / "first.json", root / "second.json"
    write_measurement(values, root / "layer_config.json", first)
    receipt = json.loads(first.read_text())
    second.write_text(json.dumps(receipt))
    assert len(pipeline.merge_frontier_measurements([first, second])["results"]) == 2
    if field in ("cache_sha256", "source_binding", "render_files", "draw_digest"):
        row = receipt["results"][0]
        resolved = row["resolved_assignment_payload"]
        inputs = resolved["measurement_inputs"]
        inputs[field] = {
            "cache_sha256": "a" * 64,
            "source_binding": dict(inputs["source_binding"], effective_dtype="torch.float32"),
            "render_files": [[unit, fmt, "a" * 64] for unit, fmt, _ in inputs["render_files"]],
            "draw_digest": "f" * 32,
        }[field]
        row["measurement_inputs"] = inputs
        row["resolved_assignment_payload_sha256"] = DIRECT_UTF8_STRICT.sha256(resolved)
    else:
        receipt["calibration"][field] = "other"
    second.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="scope|incompatible|common checkpoint binding|Conflicting disk render digests|calibration draw"):
        pipeline.merge_frontier_measurements([first, second])
    if field == "draw_digest":
        with pytest.raises(ValueError, match="calibration draw"):
            pipeline.merge_frontier_measurements([second])


def test_additivity_request_runs_real_validator_intake(capsys):
    """Each purpose's validator intake reads the argv the shipped shell block builds, captured once."""
    import pickle
    import torch
    import transformers
    from safetensors.torch import save_file
    from prismaquant import model_runtime, validate_assignments_kl as validator
    from prismaquant.pipeline import assignment_kl_measurement, stage_settings_document
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant.streamed_model_identity import build_source_model_binding
    from tests.test_run_pipeline_consumed_positions_audit import Tokenizer

    template = None
    for purpose in ("additivity", "selection", "held-out-selection", "changed-additivity", "many-additivity"):
        with TemporaryDirectory(dir="/var/tmp") as directory:
            tmp_path = Path(directory)
            values, settings = measurement_environment(tmp_path)
            model_path = tmp_path / "model"
            model_path.mkdir()
            (model_path / "config.json").write_text('{"model_type": "test"}')
            save_file({"q.weight": torch.ones(32, 32)}, str(model_path / "model.safetensors"))
            values.update(MODEL_PATH=str(model_path), FORMATS="BF16",
                          PROBE_PATH=str(tmp_path / "probe.pkl"), COST_PATH=str(tmp_path / "cost.pkl"))
            settings.update(MODEL_PATH=values["MODEL_PATH"], FORMATS=values["FORMATS"])
            Path(values["STAGE_SETTINGS_PATH"]).write_text(json.dumps(stage_settings_document(settings)))
            assignment = tmp_path / "artifacts/layer_config.json"
            assignment.write_text('{"q": "BF16"}')
            Path(values["PROBE_PATH"]).write_bytes(pickle.dumps({"stats": {
                "q": {"shape": (32, 32), "n_params": 1024}}}))
            Path(values["COST_PATH"]).write_bytes(pickle.dumps({
                "costs": {"q": {"BF16": {"weight_mse": 0.0}}},
                "provenance": {"calib_hash": values["AUDIT_DRAW_HASH"]}}))
            cache = ProductionWeightCache(weights={}, levers={}, metadata={
                "source_binding": build_source_model_binding(model_path, dtype=torch.bfloat16)})
            Path(values["PRODUCTION_RENDER_COST_CACHE_PATH"]).write_bytes(pickle.dumps(cache))
            if template is None:
                # A failing stub records the argv and returns before it measures anything.
                block = section('  AURA_ADDITIVITY_JSON=', '  if [[ -n "$AURA_MEASURED_KL" ]]; then')
                result = run_shell(tmp_path, block, dict(values, AUDIT_VALIDATE_FAIL=1))
                assert result.returncode == 0, result.stderr
                calls = (tmp_path / "calls.txt").read_text().splitlines()
                assert len(calls) == 1
                template = tuple(arg.replace(str(tmp_path), "{workspace}") for arg in shlex.split(calls[0])[2:])
            argv = [arg.replace("{workspace}", str(tmp_path)) for arg in template]
            if purpose in {"selection", "held-out-selection"} and "--measurement-purpose" in argv:
                index = argv.index("--measurement-purpose")
                del argv[index:index + 2]
            if purpose == "held-out-selection":
                argv.extend(["--calib-skip-first", "8"])
            if purpose == "changed-additivity":
                candidate = tmp_path / "candidate.json"
                candidate.write_text('{"q": "FP8_DYNAMIC"}')
                argv[argv.index("--assignment") + 1] = f"selected={candidate}"
            elif purpose == "many-additivity":
                argv.extend(["--assignment", f"duplicate={assignment}"])
            output = Path(argv[argv.index("--output") + 1])
            assert not output.exists(), purpose
            capsys.readouterr()
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(model_runtime, "initialize_model_runtime", lambda: None)
                patch.setattr(validator, "require_cuda_hot_path", lambda *a: torch.device("cpu"))
                patch.setattr(validator, "detect_profile_with_warning", lambda *a, **k: None)
                patch.setattr(validator, "stage_multimodal", lambda path: (path, None))
                patch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tokenizer())
                patch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **k: None)
                patch.setattr(validator, "load_bound_causal_lm",
                              lambda *a, **k: (torch.nn.Linear(32, 32, bias=False),
                                               {"missing_keys": [], "mismatched_keys": [], "error_msgs": []}))
                patch.setattr(validator, "prefetch_safetensors_checkpoint", lambda *a, **k: {})
                patch.setattr(validator, "cache_reference_log_probs", lambda *a, **k: None)
                patch.setattr(validator, "_measure_inplace_assignment_kl",
                              lambda *a, **k: (0.125, [0.125] * 8, {}))
                patch.setattr(validator.read_traffic, "assignment_read_traffic_claim", lambda *a, **k: {})
                if purpose in {"changed-additivity", "many-additivity"}:
                    with pytest.raises(SystemExit) as error:
                        validator.main(argv)
                    assert error.value.code == 2, purpose
                    assert "one current base assignment" in capsys.readouterr().err, purpose
                    assert not output.exists(), purpose
                    continue
                if purpose == "selection":
                    with pytest.raises(ValueError, match="held-out violation"):
                        validator.main(argv)
                    assert not output.exists(), purpose
                    continue
                assert validator.main(argv) == 0, purpose
            measured = json.loads(output.read_text())
            assert measured["results"][0]["kl_mean"] == 0.125, purpose
            if purpose == "additivity":
                assert measured["calibration"]["measurement_purpose"] == "additivity"
                assert measured["calibration"]["in_sample"] is True
                assert measured["calibration"]["held_out_check"]["cost"]["overlap"] == [values["AUDIT_DRAW_HASH"]]
                assert assignment_kl_measurement(output, assignment, stage_settings_document(settings),
                    draw_digest=values["AUDIT_DRAW_HASH"], cache_path=values["PRODUCTION_RENDER_COST_CACHE_PATH"],
                    record=True) == (0.125, 0.0)
            else:
                assert measured["calibration"]["in_sample"] is False, purpose
                assert measured["calibration"]["held_out_check"]["cost"]["overlap"] == [], purpose
