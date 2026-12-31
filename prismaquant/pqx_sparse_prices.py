"""Fit executable sparse prices from a pool that passed the receipt checks."""
from .pact_routed_tiered_dp import DEFAULT_ROUTING_PRIOR_BETA
from .pact_sparse_surface import build_executable_sparse_prices
from .pqx_sparse_costs import SparsePoolPrices, fit_sparse_pool


def sparse_pool_prices(doc, *, routing_prior_beta=DEFAULT_ROUTING_PRIOR_BETA) -> SparsePoolPrices:
    """Require an admitted rate for every expert in the frozen panel and roster."""
    return fit_sparse_pool(doc, build_executable_sparse_prices, routing_prior_beta)
