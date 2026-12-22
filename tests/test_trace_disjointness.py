"""H2 encoder/B2 disjointness tests: 64-token span overlap and short-row fallback."""
import pytest
import torch

from prismaquant.trace_disjointness import (
    DEFAULT_SPAN_TOKENS,
    TraceDisjointnessError,
    require_disjoint_rows,
)


def test_disjoint_long_sequences_pass():
    enc = torch.arange(0, 4 * 2048, dtype=torch.long).reshape(4, 2048)
    fit = torch.arange(100_000, 100_000 + 8 * 512, dtype=torch.long).reshape(8, 512)
    require_disjoint_rows(enc, fit)


def test_unequal_length_slices_of_same_stream_are_rejected():
    """Audit B §1.3: [2, 2048] vs [8, 512] of the identical token stream must fail closed."""
    stream = torch.arange(10_000, 10_000 + 4096, dtype=torch.long)
    enc = stream.reshape(2, 2048)
    fit = stream.reshape(8, 512)
    with pytest.raises(TraceDisjointnessError, match="encoder rows") as exc:
        require_disjoint_rows(enc, fit)
    assert exc.value.field == "rows"


def test_one_token_shift_is_rejected():
    """Audit B §1.3: s[0:2048] vs s[1:2049] must fail closed."""
    stream = torch.arange(50_000, 50_000 + 2049, dtype=torch.long)
    enc = stream[:2048].unsqueeze(0)
    fit = stream[1:2049].unsqueeze(0)
    with pytest.raises(TraceDisjointnessError, match="encoder rows"):
        require_disjoint_rows(enc, fit)


def test_mid_row_exact_64_token_overlap_rejected_while_63_token_passes():
    enc = torch.arange(1, 513, dtype=torch.long).unsqueeze(0)
    # 63-token shared slice surrounded by disjoint tokens must pass at default span=64.
    fit_63 = torch.arange(100_000, 100_512, dtype=torch.long).unsqueeze(0)
    fit_63[0, 100 : 100 + DEFAULT_SPAN_TOKENS - 1] = enc[0, 200 : 200 + DEFAULT_SPAN_TOKENS - 1]
    require_disjoint_rows(enc, fit_63)

    # 64-token shared slice must fail closed.
    fit_64 = fit_63.clone()
    fit_64[0, 100 : 100 + DEFAULT_SPAN_TOKENS] = enc[0, 200 : 200 + DEFAULT_SPAN_TOKENS]
    with pytest.raises(TraceDisjointnessError, match="first fit row 0"):
        require_disjoint_rows(enc, fit_64)


def test_short_row_fallback_and_mixed_length_containment():
    # Short disjoint rows with partial overlap shorter than row length pass.
    require_disjoint_rows(torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([[7, 8, 9], [1, 2, 4]]))
    # Short exact row match fails closed.
    with pytest.raises(TraceDisjointnessError, match="encoder rows"):
        require_disjoint_rows(torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([[7, 8, 9], [1, 2, 3]]))
    # Short fit slice (< 64) contained inside a long encode row (>= 64) fails closed, and symmetrically.
    long_row = torch.arange(1000, 1256, dtype=torch.long).unsqueeze(0)
    short_slice = long_row[:, 30:62]
    with pytest.raises(TraceDisjointnessError, match="encoder rows"):
        require_disjoint_rows(long_row, short_slice)
    with pytest.raises(TraceDisjointnessError, match="encoder rows"):
        require_disjoint_rows(short_slice, long_row)


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError, match="span_tokens"):
        require_disjoint_rows([[1, 2]], [[3, 4]], span_tokens=0)
    with pytest.raises(ValueError, match="integer token ids"):
        require_disjoint_rows([[True, False]], [[1, 2]])
    with pytest.raises(ValueError, match="2D sequence"):
        require_disjoint_rows(None, [[1, 2]])


def test_empty_draws_and_empty_rows_fail_closed():
    """Audit B §1.3: empty draws and empty token rows carry no verifiable identity and must fail closed."""
    with pytest.raises(TraceDisjointnessError, match="encode_rows is empty") as exc:
        require_disjoint_rows([], [[1, 2, 3]])
    assert exc.value.field == "rows"
    with pytest.raises(TraceDisjointnessError, match="fit_rows is empty") as exc:
        require_disjoint_rows([[1, 2, 3]], [])
    assert exc.value.field == "rows"
    with pytest.raises(TraceDisjointnessError, match="encode_rows is empty"):
        require_disjoint_rows(torch.empty((0, 64), dtype=torch.long), torch.arange(64).unsqueeze(0))
    with pytest.raises(TraceDisjointnessError, match="fit_rows is empty"):
        require_disjoint_rows(torch.arange(64).unsqueeze(0), torch.empty((0, 64), dtype=torch.long))
    with pytest.raises(TraceDisjointnessError, match=r"encode_rows\[0\] is empty"):
        require_disjoint_rows([[]], [[1, 2, 3]])
    with pytest.raises(TraceDisjointnessError, match=r"fit_rows\[1\] is empty"):
        require_disjoint_rows([[1, 2, 3]], [[4, 5, 6], []])


def test_forced_hash_collision_has_zero_false_positives_and_zero_false_negatives(monkeypatch):
    import prismaquant.trace_disjointness as td

    # Force heavy hash-bucket collisions by shrinking the rolling-hash modulus to 7.
    monkeypatch.setattr(td, "_MOD", 7)
    enc = [[i for i in range(128)], [1000 + i for i in range(128)]]
    fit_disjoint = [[5000 + i for i in range(128)]]
    require_disjoint_rows(enc, fit_disjoint)

    # Identical 64-token span in the second encoder row must still be caught under collisions.
    fit_overlap = [[5000 + i for i in range(32)] + enc[1][20:84] + [6000 + i for i in range(32)]]
    with pytest.raises(TraceDisjointnessError, match="first fit row 0"):
        require_disjoint_rows(enc, fit_overlap)
