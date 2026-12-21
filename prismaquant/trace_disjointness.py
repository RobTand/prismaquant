"""H2: a calibration (encoder) draw and an evaluation (B2) draw share no token span. A leaf with no PrismaQuant import."""

DEFAULT_SPAN_TOKENS = 64
_MOD = (1 << 61) - 1
_BASE1 = 1000000007
_BASE2 = 1000000009
_SALT = 0x9E3779B97F4A7C15


class TraceDisjointnessError(ValueError):
    """A calibration and an evaluation trace may not meet; ``field`` names the first offending field."""

    def __init__(self, field, detail):
        super().__init__(f"on-policy trace disjointness: {field}: {detail}")
        self.field = field


def _as_rows(rows) -> list[list[int]]:
    raw = rows.tolist() if hasattr(rows, "tolist") else rows
    if not isinstance(raw, (list, tuple)):
        raise ValueError("trace rows must be a 2D sequence of token ids")
    out = []
    for row in raw:
        if not isinstance(row, (list, tuple)):
            raise ValueError("trace rows must be a 2D sequence of token ids")
        items = list(row)
        if any(type(tok) is not int for tok in items):
            raise ValueError("trace rows must contain integer token ids")
        out.append(items)
    return out


def _iter_span_hashes(row: list[int], span: int, pow1: int, pow2: int):
    mod = _MOD
    b1 = _BASE1
    b2 = _BASE2
    salt = _SALT
    h1 = 0
    h2 = 0
    for i in range(span):
        v = (row[i] + salt) % mod
        h1 = (h1 * b1 + v) % mod
        h2 = (h2 * b2 + v) % mod
    yield 0, (h1 << 61) | h2
    for off in range(1, len(row) - span + 1):
        out_v = (row[off - 1] + salt) % mod
        in_v = (row[off + span - 1] + salt) % mod
        h1 = ((h1 - out_v * pow1) * b1 + in_v) % mod
        h2 = ((h2 - out_v * pow2) * b2 + in_v) % mod
        yield off, (h1 << 61) | h2


def _span_powers(span: int) -> tuple[int, int]:
    return pow(_BASE1, span - 1, _MOD), pow(_BASE2, span - 1, _MOD)


def require_disjoint_rows(encode_rows, fit_rows, *, span_tokens: int = DEFAULT_SPAN_TOKENS):
    """No B2 fit sequence may share a contiguous ``span_tokens``-token span with an encoder row.

    Uses a 122-bit double rolling hash with exact slice verification on bucket hits (zero false
    positives or false negatives). Rows shorter than ``span_tokens`` fall back to symmetric
    whole-row containment so short synthetic fixtures and unequal-length sub-slices fail closed.
    """
    if type(span_tokens) is not int or span_tokens < 1:
        raise ValueError(f"span_tokens must be a positive integer, got {span_tokens!r}")
    enc_list = _as_rows(encode_rows)
    fit_list = _as_rows(fit_rows)
    if not enc_list:
        raise TraceDisjointnessError("rows", "encode_rows is empty; cannot verify disjointness")
    if not fit_list:
        raise TraceDisjointnessError("rows", "fit_rows is empty; cannot verify disjointness")

    pow1, pow2 = _span_powers(span_tokens)
    seen_spans: dict[int, list[tuple[int, int]]] = {}
    enc_short_by_len: dict[int, dict[int, list[int]]] = {}

    for enc_idx, row in enumerate(enc_list):
        n_tokens = len(row)
        if n_tokens == 0:
            raise TraceDisjointnessError("rows", f"encode_rows[{enc_idx}] is empty; cannot verify disjointness")
        if n_tokens >= span_tokens:
            for off, key in _iter_span_hashes(row, span_tokens, pow1, pow2):
                bucket = seen_spans.get(key)
                if bucket is None:
                    seen_spans[key] = [(enc_idx, off)]
                else:
                    span = row[off : off + span_tokens]
                    if not any(enc_list[r][o : o + span_tokens] == span for r, o in bucket):
                        bucket.append((enc_idx, off))
        else:
            sp1, sp2 = _span_powers(n_tokens)
            _, key = next(_iter_span_hashes(row, n_tokens, sp1, sp2))
            bucket = enc_short_by_len.setdefault(n_tokens, {}).setdefault(key, [])
            if not any(enc_list[r] == row for r in bucket):
                bucket.append(enc_idx)

    shared: set[int] = set()
    fit_short_by_len: dict[int, dict[int, list[int]]] = {}

    for fit_idx, row in enumerate(fit_list):
        n_tokens = len(row)
        if n_tokens == 0:
            raise TraceDisjointnessError("rows", f"fit_rows[{fit_idx}] is empty; cannot verify disjointness")
        if n_tokens >= span_tokens:
            if seen_spans:
                for off, key in _iter_span_hashes(row, span_tokens, pow1, pow2):
                    bucket = seen_spans.get(key)
                    if bucket is not None:
                        span = row[off : off + span_tokens]
                        if any(enc_list[r][o : o + span_tokens] == span for r, o in bucket):
                            shared.add(fit_idx)
                            break
        else:
            sp1, sp2 = _span_powers(n_tokens)
            _, key = next(_iter_span_hashes(row, n_tokens, sp1, sp2))
            fit_short_by_len.setdefault(n_tokens, {}).setdefault(key, []).append(fit_idx)

    # Short fit rows contained inside any encoder row of >= length.
    for short_len, buckets in fit_short_by_len.items():
        sp1, sp2 = _span_powers(short_len)
        for enc_row in enc_list:
            if len(enc_row) < short_len:
                continue
            for off, key in _iter_span_hashes(enc_row, short_len, sp1, sp2):
                candidates = buckets.get(key)
                if candidates is None:
                    continue
                span = enc_row[off : off + short_len]
                for fi in candidates:
                    if fi not in shared and fit_list[fi] == span:
                        shared.add(fi)

    # Short encoder rows contained inside any fit row of >= length.
    for short_len, buckets in enc_short_by_len.items():
        sp1, sp2 = _span_powers(short_len)
        for fit_idx, fit_row in enumerate(fit_list):
            if fit_idx in shared or len(fit_row) < short_len:
                continue
            for off, key in _iter_span_hashes(fit_row, short_len, sp1, sp2):
                candidates = buckets.get(key)
                if candidates is None:
                    continue
                span = fit_row[off : off + short_len]
                if any(enc_list[ei] == span for ei in candidates):
                    shared.add(fit_idx)
                    break

    if shared:
        ordered = sorted(shared)
        raise TraceDisjointnessError(
            "rows",
            f"{len(ordered)} B2 fit rows overlap encoder rows (span={span_tokens}), first fit row {ordered[0]}",
        )
