"""Real Unigram tokenizers drive G3 preflight and retained measurement."""
from copy import deepcopy
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import Unigram

from prismaquant.g3_v2 import measure_g3, preflight_g3
from prismaquant.quality_replay import verify_g3_result
from prismaquant.quality_stage import artifact, verify_result, evaluate_criteria


def put(path, value):
    raw = json.dumps(value).encode("utf-8")
    path.write_bytes(raw)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


@pytest.fixture(scope="module")
def retained_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("g3-unigram-inputs")
    tokenizer = Tokenizer(Unigram([("<unk>", 0.0), ("one", -1.0), ("[prefix]", -2.0),
        ("three", -3.0), ("four", -4.0), ("five", -5.0), ("six", -6.0)], unk_id=0))
    tokenizer_path = root / "tokenizer.json"
    tokenizer_path.write_text(tokenizer.to_str())
    windows, teachers, candidates = [], [], []
    for index, name in enumerate(("w0", "w1")):
        tokens, teacher, candidate = (root / f"{kind}-{index}.npy" for kind in
                                     ("tokens", "teacher", "candidate"))
        logits = np.arange(28, dtype=np.float32).reshape(4, 7) / 10 + index
        np.save(tokens, np.arange(5, dtype=np.int32))
        np.save(teacher, logits)
        np.save(candidate, logits + np.arange(7, dtype=np.float32) / 100)
        windows.append({"window_id": name, "tokens_path": str(tokens),
                        "tokens_sha256": hashlib.sha256(tokens.read_bytes()).hexdigest()})
        for rows, path in ((teachers, teacher), (candidates, candidate)):
            rows.append({"window_id": name, "path": str(path),
                         "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        teachers[-1]["array_sha256"] = hashlib.sha256(logits.tobytes()).hexdigest()
    panel = put(root / "panel.json", {"schema": "prismaquant.g3_panel/1", "windows": windows})
    for path in root.iterdir():
        path.chmod(0o444)
    return artifact(tokenizer_path), panel, candidates, teachers


def make_unigram_configuration(root, retained_inputs, *, prefix):
    tokenizer, panel, candidates, teachers = deepcopy(retained_inputs)
    prefix_ids = [2] if prefix else []
    protocol = put(root / "protocol.json", {
        "schema": "prismaquant.g3_protocol/2", "name": "cpu-contract",
        "context_length": 5, "window_count": 2, "vocab_size": 7,
        "prefix_tokens": ["[prefix]"] if prefix else [], "prefix_ids": prefix_ids,
        "tensor_parallel_size": 1, "tile_rows": 2})
    for row in candidates:
        row["input_tokens_sha256"] = hashlib.sha256(np.array(prefix_ids + list(range(5)), dtype=np.int64)).hexdigest()
    candidate = put(root / "candidate.json", {"windows": ["w0", "w1"], "arrays": candidates,
        "prefix": {"ids": prefix_ids}, "panel": panel, "tokenizer": tokenizer,
        "scored_slice": [len(prefix_ids), len(prefix_ids) + 4]})
    teacher = put(root / "teacher.json", {
        "windows": ["w0", "w1"], "prefix": {"ids": prefix_ids}, "arrays": teachers,
        "panel": panel, "tokenizer": tokenizer, "source_model_identity": {"model": "cpu-contract"}})
    return {"schema": "prismaquant.g3_v2/1", "protocol": protocol, "tokenizer": tokenizer,
            "panel": panel, "teacher": teacher,
            "candidate": {"backend": "retained_logits", "receipt": candidate},
            "device": "cpu", "criteria": []}


@pytest.mark.parametrize("prefix", [False, True])
def test_real_unigram_preflight_and_retained_measurement(tmp_path, retained_inputs, prefix):
    config = make_unigram_configuration(tmp_path, retained_inputs, prefix=prefix)
    preflight = preflight_g3(config)
    assert preflight["population"]["prefix_ids"] == ([2] if prefix else [])
    facts = measure_g3(config, tmp_path / "result.json")
    assert facts["population"]["window_ids"] == ["w0", "w1"]
    assert facts["population"]["windows"] == 2 and facts["population"]["positions"] == 8
    result = {"schema": "prismaquant.quality_stage/1", "stage": "g3_v2",
        "configuration": {"schema": config["schema"], "sha256": "a" * 64},
        "measurement": {"status": "succeeded", "metric_kind": "offline_decoded_kl",
                        "metrics": facts.pop("metrics"), "error": None}, **facts}
    result["gate"] = evaluate_criteria(result["measurement"]["metrics"], config["criteria"])
    assert verify_result(result, config, config_sha256="a" * 64)["status"] == "not_evaluated"


def test_g3_verification_refuses_nonfinite_owned_kl(tmp_path, retained_inputs):
    config = make_unigram_configuration(tmp_path, retained_inputs, prefix=False)
    result = measure_g3(config, tmp_path / "result.json")
    result["measurement"] = {"metrics": result["metrics"]}
    verify_g3_result(result, config)

    array = Path(result["artifacts"][0]["path"])
    array.write_bytes(array.read_bytes()[:-8] + struct.pack("=d", float("nan")))
    result["artifacts"][0] = artifact(array)

    with pytest.raises(ValueError) as error:
        verify_g3_result(result, config)
    assert str(error.value) == "G3 owned KL data must be finite"
