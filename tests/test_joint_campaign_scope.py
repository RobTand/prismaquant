"""Bind diagnostic selections to the original calibration draw."""
import pytest
import torch

from prismaquant.joint_eval_panel import make_panel, select_panel


def test_diagnostic_subset_keeps_the_order_and_source_of_the_draw():
    ids = torch.arange(32).view(8, 4)
    calibration = {"artifact_sha256": "a" * 64}
    panel = make_panel(ids, **calibration, seed=42, size=3)
    selected, bound = select_panel(ids, calibration, panel)
    assert torch.equal(selected, ids[[3, 4, 6]]) and bound == panel
    full, bound = select_panel(ids, calibration, None)
    assert full is ids and bound is None
    with pytest.raises(ValueError, match="token hash"):
        select_panel(ids + 1, calibration, panel)
    panel["selection"]["indices"].reverse()
    with pytest.raises(ValueError, match="indices"):
        select_panel(ids, calibration, panel)
