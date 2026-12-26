"""Extracted fixtures from tests/test_native_source_resident_intake_audit.py (auto-split to avoid test-to-test imports)."""

from __future__ import annotations
from pathlib import Path
import tempfile
from types import SimpleNamespace
import pytest
import torch
from prismaquant import calibration_data, memory_management
from prismaquant import gpu_guard
from tests.native_source_contract_fixtures import producer_cpu_guard, producer_source


@pytest.fixture(scope="module")
def source_checkpoints(tmp_path_factory):
    return {native: producer_source(tmp_path_factory.mktemp("source"), native=native)
            for native in (True, False)}


@pytest.fixture
def owned_root(tmp_path):
    # The real validator refuses /tmp work roots. The alternative is also owned
    # by this test and removed on exit; it is not a production cache override.
    parent = None if not str(tmp_path.resolve()).startswith("/tmp") else "/var/tmp"
    if parent is None:
        yield tmp_path
    else:
        with tempfile.TemporaryDirectory(prefix="pq-native-intake-audit-", dir=parent) as directory:
            yield Path(directory)


def _setup(root, monkeypatch):
    from transformers import AutoTokenizer

    guard = producer_cpu_guard(root, monkeypatch)
    monkeypatch.setattr(memory_management, "CaptureMemoryGuard", lambda *args, **kwargs: guard)
    monkeypatch.setattr(gpu_guard, "require_cuda_hot_path", lambda *args, **kwargs: torch.device("cpu"))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: SimpleNamespace(
        pad_token_id=0, eos_token="<eos>", eos_token_id=1))
    tokens = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    monkeypatch.setattr(calibration_data, "load_wikitext_calibration_windowed", lambda *args, **kwargs: tokens)
    monkeypatch.setattr(calibration_data, "load_calibration", lambda *args, **kwargs: tokens)
    monkeypatch.setattr(calibration_data, "load_validation_calibration", lambda *args, **kwargs:
                        calibration_data.CalibrationDraw(selection_repeats=(tokens,)))
    return tokens
