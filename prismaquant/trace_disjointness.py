"""H2: a calibration (encoder) draw and an evaluation (B2) draw share no row. A leaf with no PrismaQuant import."""


class TraceDisjointnessError(ValueError):
    """A calibration and an evaluation trace may not meet; ``field`` names the first offending field."""

    def __init__(self, field, detail):
        super().__init__(f"on-policy trace disjointness: {field}: {detail}")
        self.field = field


def require_disjoint_rows(encode_rows, fit_rows):
    """No B2 fit sequence may be an encoder calibration or edit row. Rows compare by token content."""
    seen = {tuple(row) for row in encode_rows.tolist()}
    shared = [i for i, row in enumerate(fit_rows.tolist()) if tuple(row) in seen]
    if shared:
        raise TraceDisjointnessError("rows", f"{len(shared)} B2 fit rows are encoder rows, first fit row {shared[0]}")
