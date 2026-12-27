"""Sparse measurements cannot make the unobserved legal tails unreachable."""
from __future__ import annotations

import pytest

from prismaquant.quality_prefill_population import RateDomain, propose_full_domain_acquisition


def test_singleton_requests_outer_endpoints_without_assigning_them_prices():
    domain = RateDomain('PQ_BF16', tuple(range(256, 3585)), (3072, 3073, 3328, 3329))
    result = propose_full_domain_acquisition(domain, (1024,), max_new_points=2)
    assert result['proposed_q256'] == [256, 3584]
    assert result['legal_rate_count'] == 3329
    assert result['measured_envelope_q256'] == [1024, 1024]
    assert result['missing_legal_rate_count'] == 3328
    assert result['prices'] is None
    assert result['full_domain_measured'] is False
    assert result['all_legal_rates_retained'] is True
    assert result['proposal_reasons'] == {'256': 'missing_domain_endpoint', '3584': 'missing_domain_endpoint'}


def test_repeated_rounds_are_bounded_and_never_repeat_measured_work():
    domain = RateDomain('PQ_BF16', tuple(range(256, 3585)), (3072, 3073, 3328, 3329))
    result = propose_full_domain_acquisition(domain, (256, 1024, 3584), max_new_points=2)
    assert result['proposed_q256'] == [3072, 3073]
    result2 = propose_full_domain_acquisition(domain, (256, 1024, 3072, 3073, 3584), max_new_points=2)
    assert result2['proposed_q256'] == [3328, 3329]


def test_decision_picker_runs_after_endpoint_coverage_and_cannot_escape_domain():
    domain = RateDomain('PQ_FP8', (256, 512, 768, 1024), ())
    calls = []
    def picker(limit):
        calls.append(limit)
        return (512,)
    result = propose_full_domain_acquisition(domain, (256, 1024), max_new_points=1, refine=picker)
    assert calls == [1]
    assert result['proposed_q256'] == [512]
    with pytest.raises(ValueError, match='outside'):
        propose_full_domain_acquisition(domain, (256, 1024), max_new_points=1, refine=lambda n: (600,))


def test_recipe_boundaries_do_not_require_every_interior_grid_measurement():
    domain = RateDomain('PQ_FP8', tuple(range(256, 2049)), ())
    result = propose_full_domain_acquisition(domain, (256, 832, 960, 1088, 2048), max_new_points=1,
                                           refine=lambda n: (1024,))
    assert result['proposed_q256'] == [1024]
    assert result['legal_rate_count'] == 1793
    assert result['missing_legal_rate_count'] == 1788
    assert result['adaptive_converged'] is None
    assert 'acquisition_complete' not in result


@pytest.mark.parametrize('measured', [(True,), (256, 256), (128,)])
def test_invalid_measured_domain_is_refused(measured):
    with pytest.raises(ValueError):
        propose_full_domain_acquisition(RateDomain('f', (256, 512), ()), measured, max_new_points=1)


def test_missing_refiner_is_explicit_and_zero_cap_does_not_claim_done():
    domain = RateDomain('f', (256, 512, 768), ())
    result = propose_full_domain_acquisition(domain, (256, 768), max_new_points=1)
    assert result['next_dependency'] == 'decision_refiner'
    result = propose_full_domain_acquisition(domain, (), max_new_points=0)
    assert result['proposed_q256'] == []
    assert result['adaptive_converged'] is None
    assert 'acquisition_complete' not in result
    assert result['next_dependency'] == 'measurement_budget'


def test_exhausted_acquisition_keeps_complete_and_unmeasured_domains_distinct():
    domain = RateDomain('f', (256, 512, 768), ())
    for measured, expected, missing, dependency in [
        ([768, 256, 512], [256, 512, 768], 0, None),
        ([768, 256], [256, 768], 1, 'selection_validation_or_new_refinement_policy')]:
        before = list(measured)
        result = propose_full_domain_acquisition(domain, measured, max_new_points=2,
            refine=lambda cap: ())
        assert result == {
            'schema': 'prismaquant.domain_acquisition.v1', 'family': 'f',
            'legal_q256': [256, 512, 768], 'legal_rate_count': 3,
            'all_legal_rates_retained': True, 'measured_q256': expected,
            'measured_envelope_q256': [256, 768], 'missing_legal_rate_count': missing,
            'required_boundary_q256': [256, 768], 'missing_boundary_q256': [],
            'boundary_policy': 'seed', 'deferred_boundary_q256': [],
            'proposed_q256': [], 'proposal_reasons': {}, 'max_new_points': 2,
            'next_dependency': dependency, 'full_domain_measured': missing == 0,
            'adaptive_converged': None, 'full_grid_measurement_required_for_proposal': False,
            'prices': None, 'interpolation_error_bound': None, 'allocator_payload': False,
            'research_only': True, 'production_qualified': False}
        assert measured == before
        assert domain == RateDomain('f', (256, 512, 768), ())


def test_explicit_boundary_deferral_keeps_full_domain_and_refines_measured_support():
    domain = RateDomain('f', (256, 512, 768, 1024), ())
    result = propose_full_domain_acquisition(domain, (512, 1024), max_new_points=1,
        boundary_policy='defer', refine=lambda cap: (768,))
    assert result['proposed_q256'] == [768]
    assert result['deferred_boundary_q256'] == [256]
    assert result['legal_q256'] == [256, 512, 768, 1024]
    assert result['prices'] is None
    assert result['adaptive_converged'] is None


def test_deferring_expensive_bookends_cannot_claim_the_unknown_domain_converged():
    domain = RateDomain('f', (256, 512, 768), ())
    result = propose_full_domain_acquisition(domain, (512,), max_new_points=2,
        boundary_policy='defer', refine=lambda cap: ())
    assert result['proposed_q256'] == []
    assert result['deferred_boundary_q256'] == [256, 768]
    assert result['next_dependency'] == 'decision_bound_for_deferred_boundary'
    assert result['full_domain_measured'] is False
    with pytest.raises(ValueError, match='boundary_policy'):
        propose_full_domain_acquisition(domain, (512,), max_new_points=1, boundary_policy='guess')


def test_proposals_keep_holes_in_the_legal_grid():
    domain = RateDomain("PQ_FP8", tuple(range(256, 2049, 2)), (1024, 1026))
    result = propose_full_domain_acquisition(domain, (256, 258, 2048), max_new_points=2)
    assert result["legal_rate_count"] == 897
    assert result["proposed_q256"] == [1024, 1026]
    assert result["prices"] is None
