"""Quality receipts separate measurements from configured decisions."""
import copy
import json

import pytest
from prismaquant.quality_stage import evaluate_criteria, verify_result


def test_missing_criteria_is_not_a_pass():
    assert evaluate_criteria({"mean_kl": 0.0}, None)["status"] == "not_evaluated"


@pytest.mark.parametrize("criteria", [[{"metric": "mean_kl", "op": "le", "threshold": 0.1}],
    [{"metric": "accuracy", "op": "ge", "threshold": 0.7}]])
def test_decision_uses_measured_values(criteria):
    metric = criteria[0]["metric"]
    assert evaluate_criteria({metric: criteria[0]["threshold"]}, criteria)["status"] == "passed"
    value = 0.2 if metric == "mean_kl" else 0.6
    assert evaluate_criteria({metric: value}, criteria)["status"] == "failed"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "0"])
def test_criteria_reject_invalid_numbers(bad):
    with pytest.raises(ValueError):
        evaluate_criteria({"x": bad}, [{"metric": "x", "op": "le", "threshold": 1}])


def test_missing_metric_refuses():
    with pytest.raises(ValueError, match="missing"):
        evaluate_criteria({}, [{"metric": "x", "op": "le", "threshold": 1}])


def test_duplicate_quality_criterion_refuses_without_input_changes():
    metrics = {"accuracy": 0.8}
    criteria = [{"metric": "accuracy", "op": "ge", "threshold": 0.7},
                {"metric": "accuracy", "op": "ge", "threshold": 0.9}]
    metrics_before, criteria_before = copy.deepcopy(metrics), copy.deepcopy(criteria)
    with pytest.raises(ValueError) as error:
        evaluate_criteria(metrics, criteria)
    assert str(error.value) == "duplicate criterion"
    assert metrics == metrics_before
    assert criteria == criteria_before


def test_verifier_replays_gate_and_config_identity(owned_g3_case, monkeypatch):
    config, result = owned_g3_case
    config["criteria"] = [{"metric": "mean_kl", "op": "le", "threshold": 0.0}]
    result["gate"] = evaluate_criteria(result["measurement"]["metrics"], config["criteria"])
    assert verify_result(result, config, config_sha256="a" * 64)["status"] == "failed"
    changed = copy.deepcopy(result)
    changed["gate"]["status"] = "passed"
    with pytest.raises(ValueError, match="gate"):
        verify_result(changed, config, config_sha256="a" * 64)
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    with pytest.raises(ValueError, match="configuration"):
        verify_result(result, config, config_sha256="b" * 64)
    changed = copy.deepcopy(result)
    changed["identity"]["candidate_inputs"]["receipt"]["sha256"] = "d" * 64
    with pytest.raises(ValueError, match="candidate"):
        verify_result(changed, config, config_sha256="a" * 64)


@pytest.mark.parametrize("kind", ["configuration", "candidate"])
def test_default_provenance_drift_stamps_and_retains_owned_g3(owned_g3_case, monkeypatch, capsys, kind):
    config, result = owned_g3_case
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    stored = copy.deepcopy(result["measurement"])
    if kind == "candidate":
        config["candidate"]["receipt"]["sha256"] = "d" * 64
    gate = verify_result(result, config, config_sha256="b" * 64 if kind == "configuration" else "a" * 64)
    assert gate["status"] == "passed"
    assert result["measurement"] == stored
    assert result["dev_uncertified"] is True
    assert "[DEV-MODE]" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["configuration", "candidate"])
def test_certified_fixture_provenance_drift_refuses(owned_g3_case, monkeypatch, kind):
    config, result = owned_g3_case
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    if kind == "candidate":
        config["candidate"]["receipt"]["sha256"] = "d" * 64
    with pytest.raises(ValueError):
        verify_result(result, config, config_sha256="b" * 64 if kind == "configuration" else "a" * 64)


@pytest.fixture
def owned_g3_case(owned_g3_bytes):
    config, result = owned_g3_bytes
    return json.loads(config), json.loads(result)


@pytest.fixture(scope="module")
def owned_g3_bytes(tmp_path_factory):
    import hashlib

    import numpy as np
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from prismaquant.g3_v2 import measure_g3
    from prismaquant.quality_stage import artifact

    root = tmp_path_factory.mktemp("owned-g3")

    def bind_json(name, value):
        path = root / f"{name}.json"
        path.write_text(json.dumps(value))
        return artifact(path)

    def bind_array(name, values):
        path = root / f"{name}.npy"
        np.save(path, values, allow_pickle=False)
        return artifact(path)

    tokenizer_path = root / "tokenizer.json"
    vocab = {"[prefix]" if i == 2 else f"token{i}": i for i in range(7)}
    tokenizer_path.write_text(Tokenizer(WordLevel(vocab, unk_token="token0")).to_str())
    tokenizer = artifact(tokenizer_path)
    protocol = bind_json("protocol", {"schema": "prismaquant.g3_protocol/2", "name": "cpu-contract",
        "context_length": 5, "window_count": 2, "vocab_size": 7, "prefix_tokens": ["[prefix]"],
        "prefix_ids": [2], "tensor_parallel_size": 1, "tile_rows": 2})
    names = ["w0", "w1"]
    windows, teachers, candidates, agreements = [], [], [], []
    for i, name in enumerate(names):
        tokens = bind_array(f"tokens-{i}", np.arange(5, dtype=np.int32))
        windows.append({"window_id": name, "tokens_path": tokens["path"], "tokens_sha256": tokens["sha256"]})
        logits = np.arange(28, dtype=np.float32).reshape(4, 7) / 10 + i
        perturbed = logits + np.arange(7, dtype=np.float32) / 100
        teacher = bind_array(f"teacher-{i}", logits)
        candidate = bind_array(f"candidate-{i}", perturbed)
        teachers.append({"window_id": name, "path": teacher["path"], "file_sha256": teacher["sha256"],
                         "array_sha256": hashlib.sha256(logits.tobytes()).hexdigest()})
        candidates.append({"window_id": name, "path": candidate["path"], "file_sha256": candidate["sha256"]})
        agreements.append(logits.argmax(-1) == perturbed.argmax(-1))
    panel = bind_json("panel", {"schema": "prismaquant.g3_panel/1", "windows": windows})
    teacher = bind_json("teacher", {"windows": names, "prefix": {"ids": [2]}, "arrays": teachers,
        "panel": panel, "tokenizer": tokenizer, "source_model_identity": {"model": "cpu-contract"}})
    for row in candidates:
        row["input_tokens_sha256"] = hashlib.sha256(np.array([2, 0, 1, 2, 3, 4], dtype=np.int64)).hexdigest()
    candidate = bind_json("candidate", {"windows": names, "arrays": candidates,
        "prefix": {"ids": [2]}, "panel": panel, "tokenizer": tokenizer, "scored_slice": [1, 5]})
    config = {"schema": "prismaquant.g3_v2/1", "protocol": protocol, "tokenizer": tokenizer,
        "panel": panel, "teacher": teacher, "candidate": {"backend": "retained_logits", "receipt": candidate},
        "device": "cpu", "criteria": [{"metric": "mean_kl", "op": "le", "threshold": 1.0}]}
    facts = measure_g3(config, root / "fixture.json")
    facts["artifacts"][1] = bind_array("fixture.agreement", np.stack(agreements))
    metrics = facts.pop("metrics")
    result = {"schema": "prismaquant.quality_stage/1", "stage": "g3_v2",
        "configuration": {"schema": config["schema"], "sha256": "a" * 64, "path": str(root / "config.json")},
        "measurement": {"status": "succeeded", "metric_kind": "offline_decoded_kl", "metrics": metrics, "error": None},
        "gate": evaluate_criteria(metrics, config["criteria"]), **facts}
    return json.dumps(config).encode(), json.dumps(result).encode()

