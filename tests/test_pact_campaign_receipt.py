"""Stage 2 timing receipts. One worker uses two ranks, two modules and eight residual pairs."""

import pytest

from prismaquant.pact_campaign_receipt import _matches_prime, paired_observation, slowest_rank_trials


@pytest.mark.parametrize("compiled", [False, True])
def test_check_each_cuda_draw_before_taking_rank_maxima(compiled):
    phases = {"decode"} if compiled else set()
    fields = dict(graph_replays=1) if compiled else dict(joined={"b": 4}, left={"a": 2}, right={"b": 3})
    a = dict(fields, isolated={"a": 3, "b": 1}, whole=5.5)
    b = dict(fields, isolated={"a": 1, "b": 4}, whole=5)
    row = dict(phase="decode", rep=1, order=["a", "b"], A=a, B=b)
    other = row | dict(A=b, B=a)
    expected = dict(fields, isolated={"a": 3, "b": 4}, whole=5.5)
    assert slowest_rank_trials([[row], [other]], compiled_decode_phases=phases) == [row | dict(A=expected, B=expected)]
    for key, value in a.items():
        bad = value | {next(iter(value)): True} if isinstance(value, dict) else True
        with pytest.raises(ValueError, match="event draw"):
            slowest_rank_trials([[row], [other | {"B": a | {key: bad}}]], compiled_decode_phases=phases)
    with pytest.raises(ValueError, match="event draw"):
        slowest_rank_trials([[row | {"A": a | {"extra": 1}}]], compiled_decode_phases=phases)
    with pytest.raises(ValueError, match="trial order"):
        slowest_rank_trials([[row], [other | {"rep": True}]], compiled_decode_phases=phases)


def test_signed_residuals_exclude_booleans():
    assert paired_observation([(-1, 0)] * 8)["mean_ms"] == -1
    with pytest.raises(ValueError, match="paired trial population"):
        paired_observation([(-1, False)] * 8)


def test_stream_prime_requires_two_integer_counts():
    assert _matches_prime(1, {"prime_cycles": 1})
    assert not _matches_prime(True, {"prime_cycles": 1})
    assert not _matches_prime(1, {"prime_cycles": True})
