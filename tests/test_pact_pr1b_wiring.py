"""PACT candidate prices, serving scope and bounded fused menus."""

import pytest

from prismaquant import allocator_candidates as ac
from prismaquant.allocator_solver import Candidate
from pact_signed_row_fixtures import _pr1b_signed_row
from prismaquant.priced_cell import CAMPAIGN_INTERPOLATED_COST_SOURCE, synthesized_source_passthrough_cost_entry

Q, K, V = (f"layer.attn.{role}_proj" for role in "qkv")
T4, T8 = "PQ_FP4", "PQ_FP8"


def _pr1b_fmt(q, family=T4):
    return f"{family}_R{q}"


def candidate(name, size, loss):
    return Candidate(name, 0.0, size, loss)


@pytest.mark.parametrize(("witness", "source", "loss"), [
    ("NVFP4", "aura", 1.0), (_pr1b_fmt(416), "canonical_qualified_chord", 1.0),
    ("FP8_SOURCE", "source_passthrough", 0.0), ("FP8_SOURCE", None, 0.0),
    (_pr1b_fmt(512), "joint_aura", 1.0),
])
def test_legacy_loo_accepts_each_non_interpolated_witness(witness, source, loss):
    # The first interpolation is cheaper than the witness. Both lie exactly on its loss.
    cheap, costly = _pr1b_fmt(432), _pr1b_fmt(448)
    rows = {name: {"cost_source": CAMPAIGN_INTERPOLATED_COST_SOURCE, "rate_family": T4} for name in (cheap, costly)}
    if source == "joint_aura":
        # The legacy filter reads the candidate loss even if the row names another unit.
        rows[witness] = _pr1b_signed_row(512, (0, 0), (2, 0), unit=K)
    elif source == "source_passthrough":
        rows[witness] = synthesized_source_passthrough_cost_entry(witness)
    elif source is not None:
        rows[witness] = {"cost_source": source, "output_mse_measured": False}
    menu = [candidate(cheap, 1, loss), candidate(witness, 2, loss), candidate(costly, 3, loss)]
    band = {Q: {T4: {"max_abs_log2_error": 0}}}
    predictions = [menu[0], menu[2]]
    assert ac.drop_census_interpolated_within_loo({Q: predictions}, {Q: rows}, band)[Q] == predictions
    kept = ac.drop_census_interpolated_within_loo({Q: menu}, {Q: rows}, band)
    assert [c.fmt for c in kept[Q]] == [cheap, witness]
