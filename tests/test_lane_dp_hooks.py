"""The allocator's DP receives lane facts through hooks (#1552).

Decoupling step 6, part 2a. ``allocator_solver``, ``allocator_candidates``,
``cost_currency``, ``prepriced_cost`` and ``unit_topology_restamp`` import no
lane module. A format name's grammar (promotion class, whole-group options,
the fused-module signature, the rung parse) is answered by the owning family's
plugin through ``format_registry``; the fused-module licence and its field
vocabulary by the licensing lane through ``allocator_solver``; the campaign
currency by the family's lane-spec declaration. The DP's exact reductions
(``prune_dominated``, ``collapse_to_dp_bins``) live in ``allocator_solver``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from prismaquant import allocator_solver as solver
from prismaquant import lane_spec

ROOT = Path(__file__).resolve().parents[1]


def test_a_licence_without_a_vocabulary_refuses(monkeypatch):
    real = lane_spec.single_lane_hook
    monkeypatch.setattr(
        lane_spec, "single_lane_hook",
        lambda name: None if name == "fused_module_fields" else real(name))
    with pytest.raises(LookupError, match="fused_module_fields"):
        solver.lane_fused_module_fields()
