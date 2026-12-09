"""Exercise the real CPU draws at the pipeline held-out boundary."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'prismaquant/run-pipeline.sh'


class Tokenizer:
    eos_token_id = 0

    def __call__(self, text, **kwargs):
        import torch
        return SimpleNamespace(input_ids=torch.tensor([[int(token) for token in text.split()]]))


def corpus_file(tmp_path, lengths):
    path = tmp_path / 'corpus.jsonl'
    path.write_text(''.join(json.dumps({'text': ' '.join(str(row * 10000 + index + 1)
        for index in range(length))}) + '\n' for row, length in enumerate(lengths)))
    return path


@pytest.fixture(scope='module')
def long_corpus(tmp_path_factory):
    return corpus_file(tmp_path_factory.mktemp('calibration-corpus'), [2048] * 120)


def shell_skip(corpus, large_cost):
    source = SCRIPT.read_text()
    start = source.index(': "${VALIDATED_FRONTIER_NSAMPLES:')
    block = source[start:source.index('# Imatrix (column-weight)', start)]
    wrapper = r'''
set -euo pipefail
python3() {
  if [[ "${1:-}" == "-m" && "${2:-}" == "prismaquant.pipeline" &&
        "${3:-}" == "--held-out-calibration-skip" ]]; then
    "$AUDIT_PYTHON" -c '
import runpy, sys, torch, transformers
from types import SimpleNamespace
class Tokenizer:
    eos_token_id = 0
    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[int(token) for token in text.split()]]))
transformers.AutoTokenizer.from_pretrained = lambda *args, **kwargs: Tokenizer()
sys.argv = ["prismaquant.pipeline", *sys.argv[3:]]
runpy.run_module("prismaquant.pipeline", run_name="__main__")
' "$@"
    return $?
  fi
  "$AUDIT_PYTHON" "$@"
}
'''
    env = dict(os.environ, AUDIT_PYTHON=sys.executable, MODEL_PATH=str(corpus.parent),
               NSAMPLES='32', SEQLEN='1024', DATASET=str(corpus),
               VALIDATED_FRONTIER_DATASET=str(corpus), COST_MODE='aura',
               SELECTION_MODE='validated-surrogate', VALIDATED_FRONTIER_MATERIALIZATION='inplace',
               TARGET_DISK_GB='', AURA_COST_NSAMPLES='64' if large_cost else '8',
               AURA_COST_SEQLEN='1024' if large_cost else '128',
               AURA_EXPERT_SEQLEN='1024' if large_cost else '512')
    result = subprocess.run(['bash', '-c', wrapper + block +
        '\nprintf "RESULT_SKIP=%s\\n" "$VALIDATED_FRONTIER_CALIB_SKIP_FIRST"'],
        env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    return int(re.search(r'RESULT_SKIP=(\d+)', result.stdout).group(1))


@pytest.mark.parametrize('large_cost', [False, True])
def test_default_and_larger_cost_draws_are_held_out(long_corpus, large_cost):
    import torch
    from prismaquant.calibration_data import CalibrationRequest, load_calibration, load_validation_calibration
    from prismaquant.perturbed_x_cache import calibration_data_hash

    corpus = long_corpus
    skip = shell_skip(corpus, large_cost)
    tokenizer = Tokenizer()
    draws = [(32, 1024), (64, 1024) if large_cost else (8, 128),
             (16, 1024) if large_cost else (16, 512)]
    fit = [load_calibration(tokenizer, str(corpus), n, length) for n, length in draws]
    request = lambda count: CalibrationRequest(str(corpus), 32, 1024, 1, 42, count, 'train', 1)
    selection = load_validation_calibration(tokenizer, request(skip)).selection_repeats[0]
    baseline = load_validation_calibration(tokenizer, request(32)).selection_repeats[0]
    selected_documents = set((selection // 10000).flatten().tolist())
    fit_documents = set().union(*(set((ids // 10000).flatten().tolist()) for ids in fit))
    assert not selected_documents & fit_documents
    assert skip == (64 if large_cost else 32)
    assert calibration_data_hash(baseline) == "fcf298d73e62a86a0da585ba0f99ca3a"
    assert torch.equal(selection, baseline) is (not large_cost)
    print('WINDOWS', json.dumps({'large_cost': large_cost, 'skip': skip,
          'selection_hash': calibration_data_hash(selection),
          'base_selection_hash': calibration_data_hash(baseline),
          'shared_documents': len(selected_documents & fit_documents)}))


@pytest.mark.parametrize("seed", [42, 7])
def test_source_documents_preserve_tokens_and_original_indices(tmp_path, seed):
    import torch
    from prismaquant.calibration_data import load_calibration

    corpus = corpus_file(tmp_path, [32] * 20)
    documents = []
    tracked = load_calibration(Tokenizer(), str(corpus), 8, 16,
                               calib_seed=seed, source_documents=documents)
    original = load_calibration(Tokenizer(), str(corpus), 8, 16, calib_seed=seed)
    assert torch.equal(tracked, original)
    assert documents == [frozenset((row // 10000).tolist()) for row in tracked]
    if seed != 42:
        assert documents != [frozenset({index}) for index in range(8)]


def test_packed_windows_report_each_document_and_preserve_tokens(tmp_path):
    import torch
    from prismaquant.calibration_data import load_calibration

    corpus = corpus_file(tmp_path, [20, 3, 5, 7, 2, 4, 6, 8, 1, 9])
    documents = []
    tracked = load_calibration(Tokenizer(), str(corpus), 4, 16, source_documents=documents)
    original = load_calibration(Tokenizer(), str(corpus), 4, 16)
    assert torch.equal(tracked, original)
    assert documents == [frozenset({0}), frozenset({1, 2, 3}),
                         frozenset({3, 4, 5, 6}), frozenset({6, 7, 8, 9})]


def test_mixed_lengths_use_consumed_documents_instead_of_max_count(tmp_path):
    from prismaquant.calibration_data import load_calibration
    from prismaquant.pipeline import held_out_calibration_skip

    corpus = corpus_file(tmp_path, [3, 128, 2048] * 140)
    draws = [(32, 1024, 42), (120, 128, 42), (16, 512, 42)]
    skip = held_out_calibration_skip(source=str(corpus), validation_source=str(corpus),
        validation_seqlen=1024, draws=draws, requested_skip=None, enforce=True,
        tokenizer=Tokenizer(), validation_samples=32)
    assert skip == 60
    consumed = []
    for count, length, seed in draws:
        load_calibration(Tokenizer(), str(corpus), count, length,
                         calib_seed=seed, source_documents=consumed)
    selected = []
    load_calibration(Tokenizer(), str(corpus), skip + 32, 1024, source_documents=selected)
    assert min(document for row in selected[skip:] for document in row) > max(
        document for row in consumed for document in row)


@pytest.mark.parametrize("source", ["nonlocal_dataset", "corpus.csv"])
def test_unmeasured_loader_sources_refuse_before_loading(tmp_path, source, monkeypatch):
    from prismaquant.calibration_data import load_calibration

    if source.endswith(".csv"):
        path = tmp_path / source
        path.write_text("text\nunsupported\n")
        source = str(path)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=lambda *a, **k: pytest.fail("unproven source loaded")))
    with pytest.raises(ValueError, match="source positions|held-out positions"):
        load_calibration(Tokenizer(), source, 1, 16, source_documents=[])


@pytest.mark.parametrize("kind", ["jsonl", "txt"])
def test_skipped_records_keep_original_source_indices(tmp_path, kind):
    from prismaquant.calibration_data import load_calibration

    corpus = tmp_path / ("source." + kind)
    text = " ".join(str(index + 1) for index in range(32))
    corpus.write_text(("{}\n\n" + json.dumps({"text": text}) + "\n")
                      if kind == "jsonl" else "\n\n" + text + "\n")
    documents = []
    load_calibration(Tokenizer(), str(corpus), 1, 16, source_documents=documents)
    assert documents == [frozenset({2})]


# --- Moved from tests/test_run_pipeline_held_out_draw_audit.py (#6031). ---
# Check the pipeline shell contract without a model load.

def section(start, end):
    source = SCRIPT.read_text()
    first = source.index(start)
    return source[first:source.index(end, first)]


def old_artifact(path, stage, settings, content):
    from prismaquant.pipeline import check_stage_settings, stage_settings_document

    rc, messages = check_stage_settings(path, stage, stage_settings_document(settings))
    assert rc == 0, messages
    path.write_text(json.dumps(content))


def run_shell(tmp_path, body, values):
    env = dict(os.environ, **{key: str(value) for key, value in values.items()})
    env["AUDIT_PYTHON"] = sys.executable
    env["AUDIT_CALLS"] = str(tmp_path / "calls.txt")
    wrapper = r'''
set -euo pipefail
python3() {
  if [[ "${1:-}" == "-m" && ( "${2:-}" == "prismaquant.validate_assignments_kl" || "${2:-}" == "prismaquant.aura_cost" ) ]]; then
    printf '%s\n' "$*" >> "$AUDIT_CALLS"
    return 0
  fi
  "$AUDIT_PYTHON" "$@"
}
'''
    return subprocess.run(["bash", "-c", wrapper + body], env=env,
                          text=True, capture_output=True)


@pytest.mark.parametrize("cost_samples", [32, 64])
def test_pipeline_held_out_skip_covers_aura_cost_draw(tmp_path, cost_samples):
    from prismaquant.calibration_data import (
        CalibrationRequest, load_calibration, load_validation_calibration,
    )
    from prismaquant.perturbed_x_cache import calibration_data_hash
    from prismaquant.validate_assignments_kl import _assert_calibration_disjoint

    corpus = tmp_path / "calibration.jsonl"
    corpus.write_text("".join(json.dumps({
        "text": " ".join(str(1000 * row + i) for i in range(16))
    }) + "\n" for row in range(100)))
    defaults = section(': "${VALIDATED_FRONTIER_NSAMPLES:', "# Imatrix (column-weight)")
    result = run_shell(tmp_path, defaults +
                       '\nprintf "%s %s %s" "$VALIDATED_FRONTIER_NSAMPLES" '
                       '"$VALIDATED_FRONTIER_SEQLEN" "$VALIDATED_FRONTIER_CALIB_SKIP_FIRST"', {
        "NSAMPLES": 32, "SEQLEN": 16, "DATASET": corpus,
        "VALIDATED_FRONTIER_DATASET": corpus, "AURA_COST_NSAMPLES": cost_samples,
        "AURA_COST_SEQLEN": 16, "AURA_EXPERT_SEQLEN": 16, "COST_MODE": "aura",
        "SELECTION_MODE": "surrogate", "VALIDATED_FRONTIER_MATERIALIZATION": "inplace",
        "TARGET_DISK_GB": "", "MODEL_PATH": "unused",
    })
    assert result.returncode == 0, result.stderr
    nsamples, seqlen, skip = map(int, result.stdout.split())
    tokenizer = Tokenizer()
    cost_ids = load_calibration(tokenizer, str(corpus), cost_samples, seqlen)
    draw = load_validation_calibration(tokenizer, CalibrationRequest(
        source=str(corpus), n_samples=nsamples, seqlen=seqlen,
        repeats=1, seed=42, skip_first=skip, split="train", repeat_seed_stride=1,
    ))
    selected = draw.selection_repeats[0]
    cost_rows = {tuple(row.tolist()) for row in cost_ids}
    overlap = cost_rows & {tuple(row.tolist()) for row in selected}
    upstream = {"cost": {calibration_data_hash(cost_ids)}}
    selection = [calibration_data_hash(selected)]
    assert not overlap, f"Selection shares {len(overlap)} windows with cost generation."
    _assert_calibration_disjoint(selection, upstream)


@pytest.fixture(scope="module")
def local_draw(tmp_path_factory):
    corpus = tmp_path_factory.mktemp("held-out") / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": " ".join(str(row * 100 + i)
        for i in range(32))}) + "\n" for row in range(300)))
    return corpus, Tokenizer()


@pytest.mark.parametrize("draws, expected", [
    ([(32, 16, 42), (64, 16, 42), (16, 16, 42)], 64),
    ([(32, 16, 42), (8, 16, 42), (96, 16, 42)], 96),
    ([(32, 16, 42), (80, 16, 42)], 80),
])
def test_skip_covers_each_active_draw(local_draw, draws, expected):
    from prismaquant.pipeline import held_out_calibration_skip

    corpus, tokenizer = local_draw
    assert held_out_calibration_skip(
        source=str(corpus), validation_source=str(corpus), validation_seqlen=16,
        draws=draws, requested_skip=None, enforce=True, tokenizer=tokenizer,
    ) == expected


@pytest.mark.parametrize("change", ["length", "seed", "small_skip"])
def test_measured_positions_extend_the_prefix(local_draw, change):
    from prismaquant.calibration_data import load_calibration
    from prismaquant.pipeline import held_out_calibration_skip

    corpus, tokenizer = local_draw
    draws = [(32, 8 if change == "length" else 16, 1 if change == "seed" else 42)]
    skip = held_out_calibration_skip(
        source=str(corpus), validation_source=str(corpus), validation_seqlen=16,
        draws=draws, requested_skip=16 if change == "small_skip" else None,
        enforce=True, tokenizer=tokenizer, validation_samples=1,
    )
    consumed, selected = [], []
    count, length, seed = draws[0]
    load_calibration(tokenizer, str(corpus), count, length, calib_seed=seed,
                     source_documents=consumed)
    load_calibration(tokenizer, str(corpus), skip + 1, 16, source_documents=selected)
    assert min(selected[skip]) > max(document for row in consumed for document in row)


def test_different_corpora_have_no_shared_position_domain(tmp_path, local_draw):
    from prismaquant.pipeline import held_out_calibration_skip

    corpus, tokenizer = local_draw
    other = tmp_path / "other.jsonl"
    other.write_text('{"text": "different"}\n')
    with pytest.raises(ValueError, match="source-position domain") as error:
        held_out_calibration_skip(
            source=str(corpus), validation_source=str(other), validation_seqlen=16,
            draws=[(32, 16, 42)], requested_skip=None, enforce=True, tokenizer=tokenizer,
        )
    assert "VALIDATED_FRONTIER_SKIP_CALIB=0" in str(error.value)


def test_corpus_alias_keeps_complete_skip(tmp_path, local_draw):
    from prismaquant.pipeline import held_out_calibration_skip

    corpus, tokenizer = local_draw
    alias = tmp_path / "alias.jsonl"
    alias.write_bytes(corpus.read_bytes())
    assert held_out_calibration_skip(
        source=str(corpus), validation_source=str(alias), validation_seqlen=16,
        draws=[(64, 16, 42)], requested_skip=None, enforce=True, tokenizer=tokenizer,
    ) == 64


def test_insufficient_safe_windows_refuse(local_draw):
    from prismaquant.pipeline import held_out_calibration_skip

    corpus, tokenizer = local_draw
    with pytest.raises(ValueError, match="cannot supply"):
        held_out_calibration_skip(
            source=str(corpus), validation_source=str(corpus), validation_seqlen=16,
            draws=[(300, 16, 42)], requested_skip=None, enforce=True, tokenizer=tokenizer,
        )
