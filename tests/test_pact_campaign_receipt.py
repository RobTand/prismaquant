"""Stage 2 receipts. Use one CPU worker, two simulated ranks and a 2 GiB memory budget."""

import pytest

from prismaquant.pact_campaign_receipt import _affine_record, _matches_prime, paired_observation, slowest_rank_trials


def affine_record(mid, widths, *, scale=1):
    cell = dict(family="TESSERA_BF16_K1", structure="dense", activation_contract="bf16_unquantized",
                module="q", phase="decode", launch=["symbol", "decoder"], scope_sha256="a"*64)
    anchors = {str(q): dict(q256=q, ms=ms, ci95_halfwidth_ms=h, trials_sha256=[f"{q:064x}"])
               for q, ms, h in zip((512, 768, 1024), (1, mid, 3), widths, strict=True)}
    return _affine_record(cell, anchors, dict(abs_tol_ms=.05, rel_tol=0, ci_scale=scale))


@pytest.mark.parametrize("width", [.01, .3])
def test_noise_cannot_hide_a_nonlinear_midpoint(width):
    with pytest.raises(ValueError, match="R768 held-out"):
        affine_record(2.2, (0, width, 0))


def test_affine_bound_includes_both_endpoints_and_the_observed_error():
    affine_record(2, (.06, .04, 0))
    for widths in ((.06, .04, .06), (.11, 0, 0), (0, 0, .11), (0, .051, 0)):
        with pytest.raises(ValueError, match="R768 held-out"):
            affine_record(2, widths)
    with pytest.raises(ValueError, match="R768 held-out"):
        affine_record(2.02, (0, .04, 0))
    with pytest.raises(ValueError, match="R768 held-out"):
        affine_record(2, (0, .06, 0), scale=0)
    with pytest.raises(ValueError, match="R768 held-out"):
        affine_record(2, (0, .03, 0), scale=2)


def test_affine_receipt_distinguishes_ols_from_the_endpoint_chord():
    clean = affine_record(2, (.01, .01, .01))
    assert clean["max_fitted_residual_ms"] == clean["max_held_out_residual_ms"] == 0
    record = affine_record(2.03, (.01, .01, .01))
    assert record["max_held_out_residual_ms"] == pytest.approx(.03)
    assert record["max_fitted_residual_ms"] == pytest.approx(.02)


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


def test_slowest_rank_changes_between_sides_and_repetitions():
    def draw(ms):
        return dict(whole=ms, isolated={"router": ms}, joined={}, left={}, right={})

    def worker(times):
        return [dict(phase="decode", rep=i, order=["router"], A=draw(a), B=draw(b))
                for i, (a, b) in enumerate(times)]

    rows = slowest_rank_trials([worker([(5, 2), (1, 6)]), worker([(4, 7), (8, 3)])])
    assert [(row["A"]["whole"], row["B"]["whole"]) for row in rows] == [(5, 7), (8, 6)]
