"""The capture digest binds each Hessian to the unit that supplied it."""

import torch

from prismaquant.hessian_capture import capture_sha256_from_hessians, capture_sha256_from_units
from prismaquant.tensor_digests import capture_tensor_identity


def test_unit_hessian_survives_a_later_probe():
    unit = "model.layers.0.mlp.down_proj"
    hessian, probe = torch.diag(torch.tensor([2., 3.])), torch.eye(2)
    expected = capture_sha256_from_units({}, {
        unit: capture_tensor_identity(hessian)["sha256"],
        "probe": capture_tensor_identity(probe)["sha256"],
    })
    assert capture_sha256_from_hessians({unit: hessian, "probe": probe}, {}) == expected
    assert capture_sha256_from_hessians({"probe": probe, unit: hessian}, {}) == expected
    assert capture_sha256_from_hessians({unit: probe, "probe": hessian}, {}) != expected
    assert capture_sha256_from_hessians({"probe": probe}, {}) != expected
