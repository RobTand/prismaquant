"""CPU fixtures for PACT scale groups. One worker, 1 GiB, two 256 by 256 roles."""
import pytest
from prismaquant.activation_operators import NVFP4_T2

from prismaquant.activation_operators import base_rate_format, candidate_format, candidate_scale_group_k, weight_format
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_plan import format_entry
from prismaquant.pact_campaign_roles import format_lane
from prismaquant.pact_platform_tiers import format_operator

FP4 = "PQ_FP4"
STATIC = "e2m1_group16_ue4m3_static"


@pytest.mark.parametrize("k", [16, 32, 64, 128, 256])
def test_candidate_recipe_and_scale_group(k):
    plain = FP4 + "_R256"
    weight = plain + f"_S{k}"
    for operator in (None, STATIC, NVFP4_T2):
        name = weight + ("@" + operator if operator else "")
        assert candidate_scale_group_k(name) == k
        assert base_rate_format(name) == plain and weight_format(name) == weight
        assert candidate_format(plain, operator, scale_group_k=k) == candidate_format(name) == (
            name if operator == NVFP4_T2 else weight)
        assert format_operator(name) == (FP4, operator or STATIC)
        assert format_lane(candidate_format(name)) == (FP4, operator or STATIC, 256)
        assert format_entry(name)["scale_group_k"] == k
    with pytest.raises(ValueError, match="noncanonical"):
        format_lane(f"{weight}@{STATIC}")
    with pytest.raises(ValueError, match="conflicting"):
        candidate_format(name, scale_group_k=16 if k != 16 else 32)


@pytest.mark.parametrize("fmt", [FP4 + "_R512_S" + k for k in ("0", "8", "24", "512", "016", "abc", "")]
                         + [f"PQ_{f}_R512_S32" for f in ("BF16", "INT8", "FP4_K1")] + [FP4 + "_G1_S16"])
def test_refuse_unknown_scale(fmt):
    for parse in (candidate_scale_group_k, base_rate_format, candidate_format, format_operator, format_lane):
        with pytest.raises(ValueError):
            parse(fmt)


def test_default_scale_group_omits_the_suffix():
    fmt = FP4 + "_R512"
    assert candidate_scale_group_k(fmt) is None and candidate_format(fmt, STATIC) == base_rate_format(fmt) == fmt
    assert codec.encoded(format_entry(fmt)) == b'{"grid":"E2M1x2","q256":512}'
