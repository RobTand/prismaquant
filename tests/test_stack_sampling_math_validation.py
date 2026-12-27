"""Check the fixed-size PPS draws against independent probabilities."""
import hashlib
import json
import math
from pathlib import Path

import pytest

from prismaquant.calibration_census import draw_stack_sample
from prismaquant.digests import DIRECT_ASCII_SPACED_LAX_DEFAULT_STR


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_sampler_refuses_nonfinite_fisher_before_census(bad):
    with pytest.raises(RuntimeError, match="finite"):
        draw_stack_sample({"a": 1.0, "b": bad}, 2, seed=0, stack="s")


def test_comparison_profile_keeps_spaces_unicode_nonfinite_and_fallback():
    class Label:
        def __str__(self):
            return 'héllo'

    value = {'z': float('nan'), 'a': Label(), 'n': {10: 1, 2: 3}}
    assert DIRECT_ASCII_SPACED_LAX_DEFAULT_STR.text(value) == (
        '{"a": "h\\u00e9llo", "n": {"2": 3, "10": 1}, "z": NaN}')


@pytest.mark.parametrize("seed,label", [(42, "audit:stack"), (-17, "café😀")])
def test_sampling_stream_keeps_sha256_counter_word_order(seed, label):
    names = [f"u{i:02}" for i in range(12)]
    draw = draw_stack_sample(dict.fromkeys(names, 1.0), 3, seed=seed, stack=label)
    words = [int.from_bytes(hashlib.sha256(f"{seed}:pps:{label}:{counter}".encode()).digest()[i:i+8], "big") / (1 << 64)
             for counter in range(3) for i in range(0, 32, 8)]
    for i, word in zip(range(11, 0, -1), words):
        j = int(word * (i + 1))
        names[i], names[j] = names[j], names[i]
    assert draw["permutation"] == names and draw["start"] == words[-1]


# Cross-check the production randomized systematic draw on measured anchors.


def test_real_stack_fixed_size_pps_point_estimate_and_paired_rungs():
    data = json.loads((Path(__file__).parent / 'fixtures/stack_lfm_layer18.json').read_text())
    stem = 'model.layers.18.feed_forward.experts'
    stack = stem + '.down_proj'
    h = data['packed_probe_rows'][stack]['h_trace_per_expert']
    index = {str(e): e for e in range(len(h))}
    weights = {unit: h[e] for unit, e in index.items()}
    formats = ('PQ_BF16_R256', 'PQ_BF16_R1142')
    y = [{e: h[e] * next(a['dloss'] for a in data['member_anchors'][f'{stem}.{e}.w2']
                        if a['format_name'] == fmt) for e in range(len(h))} for fmt in formats]
    y.append({e: y[0][e] - y[1][e] for e in range(len(h))})
    trials = 4000
    for n in (8, 16):
        estimates = [[], [], []]
        counts = [0] * len(h)
        for seed in range(trials):
            draw = draw_stack_sample(weights, n, seed=seed, stack=stack)
            pi = {index[unit]: p for unit, p in draw['inclusion_probability'].items()}
            ids = tuple(index[unit] for unit in draw['units'])
            assert len(ids) == len(set(ids)) == n
            for e in ids:
                counts[e] += 1
            for k, contributions in enumerate(y):
                estimates[k].append(math.fsum(contributions[e] / pi[e] for e in ids))
            assert math.isclose(estimates[2][-1], estimates[0][-1] - estimates[1][-1], rel_tol=1e-12)
        for e, p in pi.items():
            assert abs(counts[e] / trials - p) <= 6 * math.sqrt(p * (1-p) / trials) + 1/trials
        for vals, population in zip(estimates, y, strict=True):
            mean = math.fsum(vals) / trials
            empirical = math.fsum((v - mean)**2 for v in vals) / (trials - 1)
            assert abs(mean - math.fsum(population.values())) < 6 * math.sqrt(empirical / trials)
