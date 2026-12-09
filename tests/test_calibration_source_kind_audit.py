"""Calibration input classification at the real shared loader boundary."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from prismaquant.calibration_data import load_calibration
import random
from prismaquant import calibration_data


class _Tokenizer:
    eos_token_id = 0

    def __call__(self, text, *, return_tensors="pt", truncation=False):
        return SimpleNamespace(input_ids=torch.tensor([[ord(c) % 31 + 1 for c in text]]))


@pytest.mark.parametrize("source", ["audit_calibration", "audit-owner/tiny-calibration"])
def test_hub_dataset_ids_reach_the_dataset_adapter(tmp_path, monkeypatch, source):
    monkeypatch.chdir(tmp_path)
    calls = []

    def load_dataset(name, **options):
        calls.append((name, options))
        return [{"text": "abcdefghijklmnopqrstuvwxyz"}]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    ids = load_calibration(_Tokenizer(), source, n_samples=1, seqlen=8)
    assert ids.shape == (1, 8)
    assert calls == [(source, {"split": "train", "streaming": True})] * 2


@pytest.mark.parametrize("kind", ["absolute", "explicit_relative", "parent_relative", "jsonl", "txt"])
def test_missing_explicit_local_sources_refuse_before_dataset_access(tmp_path, monkeypatch, kind):
    monkeypatch.chdir(tmp_path)
    sources = {
        "absolute": str(tmp_path / "missing" / "corpus"),
        "explicit_relative": "./missing/corpus",
        "parent_relative": "../pq-audit-missing/corpus",
        "jsonl": "missing.jsonl",
        "txt": "missing.txt",
    }

    def load_dataset(*args, **kwargs):
        pytest.fail("an explicitly local missing corpus reached the dataset adapter")

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    with pytest.raises(FileNotFoundError, match="calibration file not found"):
        load_calibration(_Tokenizer(), sources[kind], n_samples=1, seqlen=8)


@pytest.mark.parametrize("name", ["calibration.jsonl", "dataset"])
def test_existing_local_corpus_keeps_local_parsing(tmp_path, monkeypatch, name):
    path = tmp_path / name
    path.write_text(json.dumps({"text": "abcdefghijklmnopqrstuvwxyz"}) + "\n")

    def load_dataset(*args, **kwargs):
        pytest.fail("an existing local corpus reached the dataset adapter")

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    ids = load_calibration(_Tokenizer(), str(path), n_samples=1, seqlen=8)
    assert ids.shape == (1, 8)


def test_existing_directory_keeps_the_dataset_adapter_boundary(tmp_path, monkeypatch):
    directory = tmp_path / "dataset"
    directory.mkdir()
    calls = []

    def load_dataset(name, **options):
        calls.append(name)
        return [{"text": "abcdefghijklmnopqrstuvwxyz"}]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    ids = load_calibration(_Tokenizer(), str(directory), n_samples=1, seqlen=8)
    assert ids.shape == (1, 8)
    assert calls == [str(directory)] * 2


def test_calibration_refuses_a_dataset_row_without_text(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = "audit-owner/numeric-calibration"

    def load_dataset(name, **options):
        return [{"score": 7}]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    with pytest.raises(ValueError) as exc:
        load_calibration(_Tokenizer(), source, n_samples=1, seqlen=8)
    assert str(exc.value) == "Could not find text or messages field in audit-owner/numeric-calibration"


# --- moved from test_calibration_request_state.py -------------------------------------

class PositionTokenizer:
    eos_token_id = 999

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([
            [int(value) for value in text.split(",")]], dtype=torch.long))


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    source = tmp_path_factory.mktemp('calibration-request') / 'calibration.jsonl'
    source.write_text(''.join(json.dumps({'text': ','.join(
        str(row * 100 + col) for col in range(8))}) + '\n' for row in range(8)))
    source.chmod(0o444)
    return str(source)


def test_validation_request_preserves_explicit_zero_seed(corpus):
    args = SimpleNamespace(dataset=corpus, n_calib_samples=2, calib_seqlen=4,
        calib_repeats=1, calib_seed=0, calib_skip_first=0,
        calib_split='train', calib_repeat_seed_stride=997)
    tokenizer = PositionTokenizer()
    draw = calibration_data.load_validation_calibration(
        tokenizer, calibration_data.CalibrationRequest.from_namespace(args))
    expected = calibration_data.load_calibration(tokenizer, corpus, 2, 4, calib_seed=0)
    assert torch.equal(draw.selection_repeats[0], expected)


def test_corpus_sampling_preserves_the_callers_random_state(corpus):
    state = random.getstate()
    try:
        calibration_data.load_calibration(PositionTokenizer(), corpus, 2, 4, calib_seed=7)
        assert random.getstate() == state
    finally:
        random.setstate(state)
