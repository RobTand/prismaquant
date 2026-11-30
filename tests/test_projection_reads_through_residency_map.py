"""The source-projection check reads its tensor through the residency map (PQ #1529).

``tessera_expert_projection.source_unit_weight`` is the read behind the Tessera
campaign's byte-for-byte source-projection check. It opened the declared shard
with a raw ``safe_open``, so under a PrismaBuild residency map every other
source read came off the stage while this one still read the pool.

The driver is mutated, not the fixture: the staged copy holds different tensor
bytes from the declared file, so the returned tensor names the file it came
from. A reader that silently fell back to the pool would return the declared
bytes and fail here.
"""
import json

import pytest
import torch
from safetensors.torch import save_file

from prismaquant.residency_map import (
    ENV_VAR, reset_residency_resolver_for_tests, residency_report,
)
from prismaquant.tessera_expert_projection import source_unit_weight
from tests.staged_native_fixtures import bind, publish_inputs

TENSOR = 'model.layers.0.mlp.experts.0.gate_proj.weight'
ROWS, COLS = 16, 32


@pytest.fixture(autouse=True)
def _forget_resolver(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    reset_residency_resolver_for_tests()
    yield
    reset_residency_resolver_for_tests()


def _shard_path(tmp_path):
    model = tmp_path / 'model'
    model.mkdir()
    return model / 'model-00001-of-00001.safetensors'


def _projection(shard):
    return source_unit_weight(shard.parent, {'tensors': {TENSOR: shard.name}},
                              {'source_tensor': TENSOR, 'rows': ROWS, 'cols': COLS})


def test_projection_check_reads_the_staged_copy_under_a_map(tmp_path, monkeypatch):
    declared = _shard_path(tmp_path)
    expected = torch.full((ROWS, COLS), 2.0, dtype=torch.bfloat16)
    save_file({TENSOR: expected}, str(declared))
    raw = declared.read_bytes()
    header_end = 8 + int.from_bytes(raw[:8], 'little')
    start, end = json.loads(raw[8:header_end])[TENSOR]['data_offsets']
    assert start == 0
    nbytes = end - start
    assert len(expected.view(torch.uint8).numpy().tobytes()) == nbytes
    binding = publish_inputs(tmp_path, [declared], ranges={
        declared: [(0, header_end), (header_end, header_end + end)]})
    save_file({TENSOR: torch.ones(ROWS, COLS, dtype=torch.bfloat16)}, str(declared))
    bind(monkeypatch, binding)
    assert torch.equal(_projection(declared), expected)
    report = residency_report()
    assert report is not None
    assert report['bytes_from_pool'] == 0
    assert report['bytes_from_stage'] >= nbytes


def test_projection_check_reads_the_declared_file_with_no_map(tmp_path):
    declared = _shard_path(tmp_path)
    save_file({TENSOR: torch.ones(ROWS, COLS, dtype=torch.bfloat16)}, str(declared))
    weight = _projection(declared)
    assert torch.equal(weight, torch.ones(ROWS, COLS, dtype=torch.bfloat16))
    assert residency_report() is None
