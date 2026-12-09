"""Invalid Fisher frames cannot publish biased stack prices as a census."""
import math

import pytest

from prismaquant.tessera_campaign_table import StackExpertSample, StackSampleError, validate_stack_sample, draw_stack_sample
import hashlib
from prismaquant.digests import DIRECT_ASCII_SPACED_LAX_DEFAULT_STR
from prismaquant.tessera_campaign_table import MergeRefused, _keystream, require_equal
import json
from pathlib import Path
from types import SimpleNamespace
from prismaquant.tessera_campaign_table import _horvitz_thompson_stack


def sample(**overrides):
    values = dict(packed_qname="experts.down_proj", packed_experts_module="experts",
                  packed_param="down_proj", num_experts=3, stack_h_trace=3.0,
                  h_trace_per_expert=(1.0, 1.0, 1.0), sampled_experts=(0, 1),
                  inclusion_prob={0: 2/3, 1: 2/3},
                  members={0: ("experts.0.w2",), 1: ("experts.1.w2",)}, seed=0)
    values.update(overrides)
    return StackExpertSample(**values)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_sampler_refuses_nonfinite_fisher_before_census(bad):
    with pytest.raises(RuntimeError, match="finite"):
        draw_stack_sample({"a": 1.0, "b": bad}, 2, seed=0, stack="s")


@pytest.mark.parametrize("bad", [math.nan, math.inf, -1.0])
def test_stack_refuses_invalid_unsampled_fisher(bad):
    with pytest.raises(StackSampleError, match="finite|negative"):
        validate_stack_sample(sample(h_trace_per_expert=(2.0, 2.0, bad)))


def test_stack_refuses_infinite_total():
    with pytest.raises(StackSampleError, match="finite"):
        validate_stack_sample(sample(stack_h_trace=math.inf))


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.1, math.nan, math.inf])
def test_supplied_unsampled_probability_is_validated(bad):
    with pytest.raises(StackSampleError, match="cannot be drawn|outside"):
        validate_stack_sample(sample(inclusion_prob={0: 2/3, 1: 2/3, 2: bad}))


def test_supplied_certainty_expert_cannot_be_absent():
    with pytest.raises(StackSampleError, match="certainty"):
        validate_stack_sample(sample(inclusion_prob={0: 0.5, 1: 0.5, 2: 1.0}))


def test_zero_weight_unsampled_expert_is_valid():
    validate_stack_sample(sample(stack_h_trace=2.0,
                                 h_trace_per_expert=(1.0, 1.0, 0.0),
                                 inclusion_prob={0: 1.0, 1: 1.0, 2: 0.0}))


def test_sampled_only_probability_contract_stays_supported():
    validate_stack_sample(sample())


def test_stack_draw_sizes_require_complete_census_counts():
    from prismaquant.tessera_campaign_table import _stack_draw_sizes

    values = {"0": 2, "1": 3, "2": 5}
    assert _stack_draw_sizes({"sizes": {"source": "counts", "values": values}}, sample()) == {
        "0": 2.0, "1": 3.0, "2": 5.0}
    for record in ({}, {"sizes": {"source": "h_trace", "values": values}},
                   {"sizes": {"source": "counts", "values": {"0": 2, "1": 3}}}):
        with pytest.raises(StackSampleError, match="census counts|one value per expert"):
            _stack_draw_sizes(record, sample())


# --- moved from test_tessera_table_digest_profiles.py ---------------------------------------
# Campaign metadata keeps its inherited comparison and sampling byte recipes.

def test_comparison_profile_keeps_spaces_unicode_nonfinite_and_fallback():
    class Label:
        def __str__(self):
            return 'héllo'

    value = {'z': float('nan'), 'a': Label(), 'n': {10: 1, 2: 3}}
    assert DIRECT_ASCII_SPACED_LAX_DEFAULT_STR.text(value) == (
        '{"a": "h\\u00e9llo", "n": {"2": 3, "10": 1}, "z": NaN}')
    assert require_equal('metadata', {'a': value, 'b': value}) is value
    with pytest.raises(MergeRefused, match=r'rows disagree on metadata: a=.*b='):
        require_equal('metadata', {'a': value, 'b': {'z': 0}})


@pytest.mark.parametrize("seed,label", [(42, "audit:stack"), (-17, "café😀")])
def test_sampling_stream_keeps_sha256_counter_word_order(seed, label):
    stream = _keystream(seed, label)
    for counter in range(3):
        expected = hashlib.sha256(f'{seed}:{label}:{counter}'.encode()).digest()
        for offset in range(0, 32, 8):
            assert next(stream) == int.from_bytes(expected[offset:offset + 8], 'big') / (1 << 64)


def test_sampling_stream_refuses_a_surrogate():
    with pytest.raises(UnicodeEncodeError) as error:
        next(_keystream(0, "\ud800"))
    assert (error.value.encoding, error.value.object, error.value.start) == ("utf-8", "0:\ud800:0", 2)


# --- moved from test_tessera_sampling_design_validation.py ----------------------------------
# Cross-check the production randomized systematic draw on measured anchors.

def test_real_stack_fixed_size_pps_point_estimate_and_paired_rungs():
    data = json.loads((Path(__file__).parent / 'fixtures/tessera_stack_lfm_layer18.json').read_text())
    stem = 'model.layers.18.feed_forward.experts'
    stack = stem + '.down_proj'
    h = data['packed_probe_rows'][stack]['h_trace_per_expert']
    index = {str(e): e for e in range(len(h))}
    weights = {unit: h[e] for unit, e in index.items()}
    formats = ('TESSERA_BF16_K1_R256', 'TESSERA_BF16_K1_R1142')
    y = [{e: h[e] * next(a['dloss'] for a in data['member_anchors'][f'{stem}.{e}.w2']
                        if a['format_name'] == fmt) for e in range(len(h))} for fmt in formats]
    y.append({e: y[0][e] - y[1][e] for e in range(len(h))})
    trials = 4000
    for n in (8, 16):
        estimates = [[], [], []]
        variances = [[], [], []]
        counts = [0] * len(h)
        for seed in range(trials):
            draw = draw_stack_sample(weights, n, seed=seed, stack=stack)
            pi = {index[unit]: p for unit, p in draw['inclusion_probability'].items()}
            ids = tuple(index[unit] for unit in draw['units'])
            assert len(ids) == len(set(ids)) == n
            sample = SimpleNamespace(sampled_experts=ids, inclusion_prob=pi, packed_qname=stack)
            for e in ids:
                counts[e] += 1
            for k, contributions in enumerate(y):
                estimate, se, _ = _horvitz_thompson_stack(sample, contributions)
                estimates[k].append(estimate)
                variances[k].append(se * se)
            assert math.isclose(estimates[2][-1], estimates[0][-1] - estimates[1][-1], rel_tol=1e-12)
        for e, p in pi.items():
            assert abs(counts[e] / trials - p) <= 6 * math.sqrt(p * (1-p) / trials) + 1/trials
        metrics = []
        for vals, v, population in zip(estimates, variances, y):
            mean = math.fsum(vals) / trials
            true_total = math.fsum(population.values())
            empirical = math.fsum((value - mean)**2 for value in vals) / (trials - 1)
            mean_reported = math.fsum(v) / trials
            assert abs(mean - true_total) < 6 * math.sqrt(empirical / trials)
            metrics.append({'relative_bias': mean / true_total - 1,
                            'empirical_variance': empirical,
                            'mean_reported_variance': mean_reported,
                            'variance_ratio': mean_reported / empirical})
        print(json.dumps({'sample_size': n, 'trials': trials, 'rungs_and_difference': metrics}))
