"""Check allocator prices for per-rank runtime rows and refuse a scalar device budget."""
from __future__ import annotations

import json
import sys

import pytest

from prismaquant.measured_runtime_prices import RANK_RESOURCES_SCHEMA, RANK_TIMING_RULE
from test_allocator_measured_runtime_cli import admit_synthetic_table

def _per_rank_table(tmp_path):
    """The dense CLI fixture's rows, re-priced in the per-rank spelling."""
    from test_allocator_measured_runtime_cli import _main_fixture

    name, argv = _main_fixture(tmp_path)
    table_path = tmp_path / "runtime.json"
    table = json.loads(table_path.read_text())
    for entry in table["rows"]:
        scalar = entry["resources"]
        entry["resources"] = {"schema": RANK_RESOURCES_SCHEMA, "world_size": 1,
                              "timing_rule": RANK_TIMING_RULE,
                              "prefill_ms": scalar["prefill_ms"],
                              "decode_ms": scalar["decode_ms"],
                              "rank_medians_ms": {"prefill": [scalar["prefill_ms"]],
                                                  "decode": [scalar["decode_ms"]]},
                              "wire_bytes": scalar["serialized_bytes"],
                              "wire_sha256": "f" * 64,
                              "ranks": [{"rank": 0,
                                         "resident_bytes": scalar["resident_bytes"],
                                         "peak_scratch_bytes": scalar["peak_scratch_bytes"],
                                         "activation_bytes": scalar["activation_bytes"],
                                         "workspace_resident_bytes": 0,
                                         "workspace_sha256": "d" * 64,
                                         "bound_sha256": "e" * 64}]}
    table_path.write_text(json.dumps(table))
    return name, argv


def test_the_allocator_prices_a_per_rank_table_and_publishes_no_device_total(tmp_path, monkeypatch):
    admit_synthetic_table(monkeypatch)
    name, argv = _per_rank_table(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    from prismaquant import allocator
    from prismaquant.layer_config import load_assignment

    allocator.main()
    assert load_assignment(tmp_path / "layer.json")[name] == "FP8_E5M2"
    verdict = json.loads((tmp_path / "layer.json").read_text())["__prismaquant__"]["serve_constraints"]
    assert verdict["per_rank_resources"] is True
    assert verdict["device_memory_total_published"] is False
    ranked = verdict["coverage"]["memory"]["operator_rank_totals"]
    assert ranked["world_size"] == 1
    assert ranked["ranks"][0]["resident_bytes"] == 16384
    assert verdict["predicted"]["device_memory_bytes"] is None
    assert verdict["predicted"]["operator_sum_prefill_ms"] == 2
    assert verdict["certifies_p95"] is False


def test_the_allocator_refuses_a_scalar_device_budget_for_a_per_rank_table(tmp_path, monkeypatch):
    _name, argv = _per_rank_table(tmp_path)
    monkeypatch.setattr(sys, "argv", argv + ["--serve-device-budget-bytes", "1000000"])
    from prismaquant import allocator

    with pytest.raises(SystemExit, match="prices per-rank resources"):
        allocator.main()
    assert not (tmp_path / "layer.json").exists()
