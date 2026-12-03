import hashlib
import json
from pathlib import Path

import pytest
import torch

from prismaquant.exact_activation_contract import fp8_two_term_parts, fp8_two_term_qdq
from prismaquant.nvfp4_activation_contract import nvfp4_two_term_parts, nvfp4_two_term_qdq
from prismaquant.activation_operators import (
    FP8_T2, NVFP4_T2, candidate_format, nvfp4_static_scale_bytes, weight_format,
)

FIXTURE = Path(__file__).parent / "fixtures" / "tessera_runtime_contract_v72.json"


def test_fp8_zero_scale_rows():
    x = torch.tensor([[0., -0., 0.], [2.**-133, -2.**-133, 0.]], dtype=torch.float32)
    hi, lo = fp8_two_term_parts(x)
    assert hi[0].view(torch.uint8).tolist() == [[0, 128, 0], [126, 254, 0]]
    assert lo[0].view(torch.uint8).tolist() == [[0, 0, 0], [0, 128, 0]]
    assert hi[1].view(torch.int32).flatten().tolist() == [0, 0x92]
    assert lo[1].view(torch.int32).flatten().tolist() == [0, 0]
    assert fp8_two_term_qdq(x).view(torch.int32).tolist() == [[0, 0, 0], [65408, -2147418240, 0]]


def verify_tensor_terms(payload):
    """Compare both tensor quantizers with the device-published terms."""
    count = 0
    for record in payload["activation_quantizers"]["platforms"]["sm_121"]:
        for operator, contract in record["contracts"].items():
            if operator not in (NVFP4_T2, FP8_T2):
                continue
            for vector in contract["vectors"]:
                words = [int(word, 16) << 16 for word in vector["input_bf16_bits"]]
                rows = torch.tensor(words, dtype=torch.int64).int().view(torch.float32).reshape(vector["shape"])
                parts = nvfp4_two_term_parts(rows) if operator == NVFP4_T2 else fp8_two_term_parts(rows)
                qdq = nvfp4_two_term_qdq if operator == NVFP4_T2 else fp8_two_term_qdq
                torch.testing.assert_close(qdq(rows), parts[0][-1] + parts[1][-1], rtol=0, atol=0)
                for term, expected in zip(parts, vector["terms"], strict=True):
                    assert bytes(term[0].view(torch.uint8).flatten().tolist()).hex() == expected["codes_hex"]
                    assert [f"{bits:08x}" for bits in term[1].view(torch.int32).flatten().tolist()] == expected["row_scale_f32_bits"]
                    if operator == NVFP4_T2:
                        assert bytes(term[2].view(torch.uint8).flatten().tolist()).hex() == expected["group_scales_hex"]
                count += 1
    return count


def test_two_term_tensor_arithmetic_matches_device_vectors():
    assert verify_tensor_terms(json.loads(FIXTURE.read_bytes())) == 17


def test_dynamic_nvfp4_omits_static_residency():
    static = "e2m1_group16_ue4m3_static"
    assert nvfp4_static_scale_bytes(static) == 4
    assert nvfp4_static_scale_bytes(static, experts=8) == 104
    assert nvfp4_static_scale_bytes(NVFP4_T2) == 0
    assert nvfp4_static_scale_bytes(NVFP4_T2, experts=8) == 0


def test_activation_candidates_use_one_weight_cache_key(tmp_path):
    from prismaquant.production_weight_cache import ProductionWeightCache

    unit = "model.layers.0.mlp.down_proj"
    weight = "TESSERA_E2M1_K2_R896"
    t2 = candidate_format(weight, NVFP4_T2)
    assert t2 != weight
    assert weight_format(t2) == weight
    cache = ProductionWeightCache(weights={}, levers={})
    wire = tmp_path / "unit.wire"
    wire.write_bytes(b"original bound wire")
    cache.weights[unit, weight] = str(wire)
    keys = [cache.resolve_key(unit, fmt) for fmt in (weight, t2)]
    assert keys == [(unit, weight)] * 2
    assert {hashlib.sha256(Path(cache.weights[key]).read_bytes()).hexdigest() for key in keys} == {
        hashlib.sha256(b"original bound wire").hexdigest()}
    with pytest.raises(ValueError, match="invalid for"):
        candidate_format(weight, FP8_T2)


def test_retained_window_reads_one_render_for_both_activation_choices(tmp_path):
    from prismaquant.joint_statistics_replay import retained_window_keys
    from prismaquant.production_weight_cache import ProductionWeightCache

    weight = "TESSERA_E4M3_K1_R1024"
    t2 = candidate_format(weight, FP8_T2)
    key = ("linear", weight)
    path = tmp_path / "render.pt"
    torch.save(torch.ones(2, 2), path)
    cache = ProductionWeightCache(weights={key: str(path)}, levers={})
    assert retained_window_keys([["linear"]], {"linear": (t2, weight)}, cache) == [(0, (key,))]
