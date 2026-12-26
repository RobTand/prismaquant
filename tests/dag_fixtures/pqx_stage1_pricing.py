"""Extracted fixtures from tests/test_pqx_stage1_pricing.py (auto-split to avoid test-to-test imports)."""

import torch
from prismaquant import pqx_cache as cache


K1, K2, K3 = "EXL3_K1", "EXL3_K2", "EXL3_K3"


def key(rate=2):
    return cache.CacheKey("q_proj", rate, "mul1", "source", "draw", "1.7.4", 0.025, 7, "auto", "ieee_fp32")


def tensors(rate):
    return dict(trellis=torch.full((16, 24, int(16 * rate)), 3, dtype=torch.int16),
                suh=(torch.arange(256) % 3 - 1).half(), svh=(torch.arange(384) % 5 - 2).half(),
                mul1=torch.tensor(0x83DCD12D - 2**32, dtype=torch.int32))
