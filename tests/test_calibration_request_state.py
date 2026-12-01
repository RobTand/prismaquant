import json
import random
from types import SimpleNamespace

import pytest
import torch

from prismaquant import calibration_data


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
