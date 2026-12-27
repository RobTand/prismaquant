"""Joint render reads use the plan width or the affinity-bounded default (#1382)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from prismaquant import aura_provenance
from prismaquant.production_weight_cache import default_file_load_workers, resolve_file_hash_workers


@pytest.mark.parametrize("cores, expected", [(1, 1), (3, 3), (8, 4)])
def test_joint_plan_default_uses_the_cache_width(monkeypatch, cores, expected):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(cores)))
    assert default_file_load_workers() == resolve_file_hash_workers({}) == expected


@pytest.mark.parametrize("explicit", [1, 2, 3])
def test_explicit_plan_value_still_wins(monkeypatch, explicit):
    # Pure resolver calls: provide capacity without starting any worker pool.
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2})
    assert resolve_file_hash_workers({"file_hash_workers": explicit}) == explicit


def test_explicit_value_still_respects_the_affinity_gate(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1})
    with pytest.raises(ValueError, match="exceeds PB-assigned CPU affinity"):
        resolve_file_hash_workers({"file_hash_workers": 3})


@pytest.mark.parametrize("bad", [0, -1, "4", 2.0, True, None])
def test_non_positive_or_non_integer_explicit_value_refuses(bad):
    with pytest.raises(ValueError, match="positive file_hash_workers required"):
        resolve_file_hash_workers({"file_hash_workers": bad})


def test_regenerate_tool_routes_the_plan_key_through_the_resolver(monkeypatch):
    import sys
    from types import SimpleNamespace

    import prismaquant.joint_stage_b_head as head_module
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1})
    root = Path(__file__).resolve().parents[1]
    if str(root / "tools") not in sys.path:
        sys.path.insert(0, str(root / "tools"))
    import regenerate_joint_quanta as tool

    seen = {}

    def intake(_inputs, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(formats_by_qname={}, cells={})

    monkeypatch.setattr(head_module, "read_stage_renders", intake)
    monkeypatch.setattr(aura_provenance, "producer_package_sha256", lambda: "0" * 64)
    monkeypatch.setattr(head_module, "build_head_slices", lambda **_kwargs: {})

    def build(plan):
        return tool._build_head_slices(
            plan, plan_sha256="0" * 64, prepared={}, prepared_binding={},
            production_cache=None, layers=[], output_root="unused",
            metadata_root="unused")

    assert build({"inputs": {}}) == {}
    assert seen["workers"] == resolve_file_hash_workers({"inputs": {}})
    seen.clear()
    assert build({"inputs": {}, "file_hash_workers": 2}) == {}
    assert seen["workers"] == 2
