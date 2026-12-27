"""A joined price table can use only the primary Hessian capture."""
import pytest

from prismaquant.joint_catalog_extension import admitted_hessian_capture_seals


@pytest.mark.parametrize("change", [{}, {"supplied": False}, {"capture_sha256": "d" * 64},
                                    {"text_sha256": "e" * 64}, {"fit_ids_sha256": "f" * 64}, {"fit_tokens": 4095}])
def test_join_binds_every_format_to_one_capture(change):
    primary = dict(supplied=True, capture_sha256="a"*64, text_sha256="b"*64, fit_ids_sha256="c"*64, fit_tokens=4096)
    costs = {"proj": {"PQ_FP8_R1024": {"hessian_identity": primary},
                      "PQ_FP4_R896": {"hessian_identity": primary | change}}}
    if change:
        with pytest.raises(ValueError, match="mixed Hessian identities"):
            admitted_hessian_capture_seals(costs, references=[primary, primary | change])
    else:
        assert admitted_hessian_capture_seals(costs) == frozenset()
