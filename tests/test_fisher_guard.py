"""The Fisher floor and the row-collapse guard of the URTQ1 encoder (WS-10b), and the guard limits at 1 and 1.5 bits (WS-25).

``tests/test_pact_stage1b.py`` and ``tests/test_pact_b2_rows.py`` test the consumers: Stage 1 drops a flagged cell from its menu."""
import math

import pytest
import torch

from prismaquant import urtq_encode_fast


def test_the_fisher_floor_anchors_to_the_positive_median():
    """WS-10b: minority zeros do not move the anchor; a zero ratio is exact; a bad ratio or Fisher fails."""
    price = lambda p, **o: urtq_encode_fast.output_price(torch.tensor(p), len(p), "cpu", **o)
    damp = lambda p: 0.9 * torch.tensor(p) + 0.1 * torch.tensor(p).mean()
    got, floored = price([0.0, 10.0, 20.0, 30.0])
    assert floored == 1 and torch.allclose(got[0], damp([0.2, 10.0, 20.0, 30.0]), rtol=1e-6)
    got, floored = price([1e-12, 1e-8, 1.0, 2.0, 100.0])
    assert floored == 2 and torch.allclose(got[0], damp([1e-2, 1e-2, 1.0, 2.0, 100.0]), rtol=1e-6)
    assert price([0.0, 0.0, 0.0, 10.0, 20.0])[1] == 3
    got, floored = price([1e-12, 1.0], floor_ratio=0.0)
    assert floored == 0 and torch.equal(got[0], damp([1e-12, 1.0]))
    assert urtq_encode_fast.output_price(None, 3, "cpu")[0].tolist() == [[1.0, 1.0, 1.0]]
    for bad in (-1e-4, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="p_floor_ratio"):
            price([1.0, 2.0], floor_ratio=bad)
    for bad in ([0.0, 0.0], [-1.0, 2.0], [1.0, math.nan], [1.0, math.inf]):
        with pytest.raises(ValueError, match="output Fisher"):
            price(bad)


def _rows(*scales):
    """256 rows of unit energy and a render whose row errors have the given relative norms (the rest are exact)."""
    w = torch.randn(256, 128, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    w /= w.norm(dim=1, keepdim=True)
    err = torch.zeros(256, dtype=torch.float64)
    err[:len(scales)] = torch.tensor(scales, dtype=torch.float64)
    return w, w * (1 + err[:, None])


def test_row_collapse_guard_separates_a_collapse_from_a_coarse_rate():
    """WS-10b: the locked limits, and the two unconditional reasons."""
    assert urtq_encode_fast.guard_render(*_rows(5.0), 4) == urtq_encode_fast.RowCollapse(pytest.approx(5 / 16), pytest.approx(5.0))
    assert urtq_encode_fast.guard_render(*_rows(*[0.44] * 256), 4).reasons == ()
    assert urtq_encode_fast.guard_render(*_rows(*[3.5] * 4), 4).reasons == ("max_row_rel_frob",)
    assert urtq_encode_fast.guard_render(*_rows(*[0.6] * 256), 4).reasons == ("rel_frob",)
    w, w_hat = _rows()
    w[3] = 0.0
    assert urtq_encode_fast.guard_render(w, w_hat, 4).reasons == ("dead_row_leak",)
    w_hat[3], w_hat[0, 0] = 0.0, math.nan
    bad = urtq_encode_fast.guard_render(w, w_hat, 4)
    assert bad.escape and bad.record() == dict(rel_frob=None, max_row_rel_frob=None, reasons=["nonfinite_render"])


def test_row_collapse_guard_admits_the_error_that_one_bit_needs():
    """WS-25 measured a matrix error of 0.57 to 0.67 at 1 bit on Qwen3-4B, where the best possible is 0.50: no collapse. A real
    collapse at 1 bit is refused, and from 2 bits the locked limits hold unchanged."""
    healthy, collapsed = _rows(*[0.665] * 256), _rows(*[0.75] * 256)
    assert not urtq_encode_fast.guard_render(*healthy, 1).escape and urtq_encode_fast.guard_render(*healthy, 2).escape
    assert urtq_encode_fast.guard_render(*collapsed, 1).reasons == ("rel_frob",)
    assert not urtq_encode_fast.guard_render(*_rows(*[0.507] * 256), 1.5).escape
    assert urtq_encode_fast.guard_render(*_rows(*[0.507] * 256), 2.5).escape
