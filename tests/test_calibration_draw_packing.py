import json
import sys
from types import SimpleNamespace

import pytest
import torch

from prismaquant import calibration_data
from prismaquant.calibration_data import load_calibration


class PositionTokenizer:
    eos_token_id = 999

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([
            [int(value) for value in text.split(",")]], dtype=torch.long))


def test_heldout_packing_does_not_reuse_the_probe_document(tmp_path):
    corpus = tmp_path / "draw.jsonl"
    corpus.write_text("".join(json.dumps({"text": text}) + "\n" for text in (
        "0,1,2,3,4,5,6,7", "100,101,102", "200,201,202")))
    tokenizer = PositionTokenizer()
    probe = load_calibration(tokenizer, str(corpus), 1, 4)
    complete = load_calibration(tokenizer, str(corpus), 3, 4)
    assert torch.equal(probe, complete[:1])
    # Each non-EOS ID names one unique source position in this corpus.
    assert set(probe.flatten().tolist()).isdisjoint(set(complete[1:].flatten().tolist()))


def test_windowed_text_sampling_keeps_eos_and_refuses_short_corpora():
    from prismaquant.calibration_data import _sample_token_windows_from_texts

    class Tokenizer:
        eos_token_id = 99

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=[[11, 12]])

    tokenizer = Tokenizer()
    windows = _sample_token_windows_from_texts(["", "text"], tokenizer, 1, 3, seed=42)
    assert windows.dtype == torch.long
    assert windows.tolist() == [[11, 12, 99]]
    try:
        _sample_token_windows_from_texts(["text"], tokenizer, 2, 3, seed=42)
    except RuntimeError as exc:
        assert str(exc) == "only built 1 calibration windows; needed 2"
    else:
        raise AssertionError("short calibration corpus was accepted")


# --- moved from test_calibration_prefix_scope.py --------------------------------------
# Requested corpus limits can change a shuffled calibration prefix.

def test_streaming_shuffle_does_not_preserve_a_smaller_requested_prefix(monkeypatch):
    rows = [{'text': ','.join(str(100 * row + col) for col in range(4))}
            for row in range(32)]
    monkeypatch.setitem(sys.modules, 'datasets', SimpleNamespace(load_dataset=lambda *a, **k: rows))
    tokenizer = PositionTokenizer()
    fit = calibration_data.load_calibration(tokenizer, 'synthetic_corpus', 1, 4, calib_seed=7)
    complete = calibration_data.load_calibration(tokenizer, 'synthetic_corpus', 3, 4, calib_seed=7)
    assert not torch.equal(fit, complete[:1])
    request = calibration_data.CalibrationRequest(
        source='synthetic_corpus', n_samples=2, seqlen=4, repeats=1,
        seed=7, skip_first=1, split='train', repeat_seed_stride=997,
    )
    with pytest.raises(ValueError, match='does not preserve the requested fit prefix'):
        calibration_data.load_validation_calibration(tokenizer, request)
