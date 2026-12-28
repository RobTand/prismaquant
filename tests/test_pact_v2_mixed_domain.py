"""Compare mixed expert allocations with all feasible two-expert assignments."""
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from prismaquant.pact_routed_tiered_dp import TieredDPConfig, solve_owner_tiers


def test_mixed_rungs_charge_each_expert_once_and_match_exhaustive_search():
    rates = (512, 768, 1024)
    policy = TieredDPConfig(tier_rungs=rates)
    losses = np.array(((16, 8, 1), (3, 2, 1)), dtype=float)
    available = np.ones((2, 3), dtype=bool)
    owners = [(0,), (0,)]
    results = solve_owner_tiers(losses, available, owners, rates, policy)
    for (picks, total), target in zip(results, rates, strict=True):
        expected, chosen = min((Fraction(losses[0, i]) + Fraction(losses[1, j]), (rates[i], rates[j]))
                               for i, j in product(range(3), repeat=2) if rates[i] + rates[j] == 2 * target)
        assert picks == chosen
        assert total == expected
        assert Fraction(sum(picks), 2) == target
    assert results[1][0] == (1024, 512)
    with pytest.raises(ValueError, match="exact slot total"):
        solve_owner_tiers(losses, available, owners, (769,), policy)
