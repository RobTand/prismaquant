"""Check per-unit Hessian commitments independently of path and roster order."""
import pytest
import torch

from prismaquant.hessian_capture import capture_sha256_from_hessians, capture_sha256_from_units
from prismaquant.tensor_digests import capture_tensor_identity


UNITS = ['model.layers.0.mlp.experts.0.down_proj', 'model.layers.0.mlp.experts.1.down_proj']
TRIPLE = dict(text_sha256='a' * 64, fit_ids_sha256='b' * 64, fit_tokens=4096)


def test_content_identity_binds_each_unit_and_the_calibration_draw():
    first, second = UNITS
    hessians = {first: torch.eye(2), second: torch.eye(2) * 2}
    sealed = {name: capture_tensor_identity(value)["sha256"] for name, value in hessians.items()}
    expected = capture_sha256_from_units(TRIPLE, sealed)
    reordered = {key: hessians[key].clone() for key in reversed(UNITS)}
    assert capture_sha256_from_hessians(reordered, TRIPLE) == expected
    assert capture_sha256_from_hessians({first: hessians[second], second: hessians[first]}, TRIPLE) != expected
    assert capture_sha256_from_hessians({first: hessians[first]}, TRIPLE) != expected
    assert capture_sha256_from_hessians(hessians, dict(TRIPLE, fit_tokens=4095)) != expected
    reordered[second][0, 0] = 3
    assert capture_sha256_from_hessians(reordered, TRIPLE) != expected


@pytest.mark.parametrize("key,digest", [("", "b" * 64), ("x", "a" * 63), ("x", None)])
def test_invalid_unit_commitment_is_refused(key, digest):
    with pytest.raises(ValueError, match="commitments"):
        capture_sha256_from_units(TRIPLE, {key: digest})
