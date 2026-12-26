"""Extracted fixtures from tests/test_layer_major_boundary_capture.py (auto-split to avoid test-to-test imports)."""

import torch


def draw():
    return torch.tensor([[1,2,3,4], [4,3,2,1], [2,3,4,1], [3,4,1,2], [1,3,2,4]])
