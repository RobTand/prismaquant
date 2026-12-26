"""Extracted fixtures from tests/test_g3_v2.py (auto-split to avoid test-to-test imports)."""

import hashlib
import json
import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel


def bind(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def put(path, value):
    path.write_text(json.dumps(value))
    return bind(path)


def make_retained_configuration(tmp_path):
    tokenizer_object = Tokenizer(WordLevel({"token0": 0, "token1": 1, "[prefix]": 2, "token3": 3,
                                          "token4": 4, "token5": 5, "token6": 6}, unk_token="token0"))
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text(tokenizer_object.to_str())
    tokenizer = bind(tokenizer_path)
    protocol = put(tmp_path/"protocol.json", {"schema": "prismaquant.g3_protocol/2", "name": "cpu-contract",
        "context_length": 5, "window_count": 2, "vocab_size": 7, "prefix_tokens": ["[prefix]"],
        "prefix_ids": [2], "tensor_parallel_size": 1, "tile_rows": 2})
    windows, teachers, candidates = [], [], []
    for i in range(2):
        tokens = tmp_path/f"tokens-{i}.npy"
        np.save(tokens, np.arange(5, dtype=np.int32))
        windows.append({"window_id": f"w{i}", "tokens_path": str(tokens), "tokens_sha256": bind(tokens)["sha256"]})
        logits = np.arange(28, dtype=np.float32).reshape(4, 7)/10+i
        teacher = tmp_path/f"teacher-{i}.npy"
        candidate = tmp_path/f"candidate-{i}.npy"
        np.save(teacher, logits)
        np.save(candidate, logits+np.arange(7, dtype=np.float32)/100)
        teachers.append({"window_id": f"w{i}", "path": str(teacher), "file_sha256": bind(teacher)["sha256"],
                         "array_sha256": hashlib.sha256(logits.tobytes()).hexdigest()})
        candidates.append({"window_id": f"w{i}", "path": str(candidate), "file_sha256": bind(candidate)["sha256"]})
    panel = put(tmp_path/"panel.json", {"schema": "prismaquant.g3_panel/1", "windows": windows})
    teacher = put(tmp_path/"teacher.json", {"windows": ["w0", "w1"], "prefix": {"ids": [2]},
        "arrays": teachers, "panel": panel, "tokenizer": tokenizer, "source_model_identity": {"model": "cpu-contract"}})
    for row in candidates:
        row["input_tokens_sha256"] = hashlib.sha256(np.array([2, 0, 1, 2, 3, 4], dtype=np.int64)).hexdigest()
    candidate = put(tmp_path/"candidate.json", {"windows": ["w0", "w1"], "arrays": candidates,
        "prefix": {"ids": [2]}, "panel": panel, "tokenizer": tokenizer, "scored_slice": [1, 5]})
    return {"schema": "prismaquant.g3_v2/1", "protocol": protocol, "tokenizer": tokenizer,
        "panel": panel, "teacher": teacher, "candidate": {"backend": "retained_logits", "receipt": candidate},
        "device": "cpu", "criteria": []}


@pytest.fixture
def configuration(tmp_path):
    return make_retained_configuration(tmp_path)
