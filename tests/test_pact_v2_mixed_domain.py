"""Compare mixed expert allocations with all feasible two-expert assignments."""
from itertools import product

import pytest

from prismaquant.pact_routed_tiered_dp import TieredDPConfig, solve_tiered_frontier, solve_tiered_per_expert_dp


def test_mixed_rungs_charge_each_expert_once_and_match_exhaustive_search():
    rates = (512, 768, 1024)
    policy = TieredDPConfig(tier_rungs=rates, prior_beta=0)
    losses = ((16, 8, 1), (3, 2, 1))
    results = solve_tiered_frontier([3, 1], losses, rates, policy)
    for result, target in zip(results, rates, strict=True):
        expected, chosen = min((losses[0][i] + losses[1][j], (rates[i], rates[j]))
                               for i, j in product(range(3), repeat=2) if rates[i] + rates[j] == 2 * target)
        assert result.expert_rungs == chosen
        assert result.expected_loss == expected
        assert result.effective_avg_q256 == target
    assert results[1].expert_rungs == (1024, 512)
    with pytest.raises(ValueError, match="exact slot total"):
        solve_tiered_per_expert_dp([3, 1], losses, 769, policy)
