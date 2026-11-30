"""BF16 draft floors must agree with the validated source tensor identity."""
import pickle

import pytest

from prismaquant.glm_mtp_selection import select_mtp_rungs
from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry

torch = pytest.importorskip("torch")

PREFIX = "model.language_model.layers.45.mlp."
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
ROUTED = tuple(f"{PREFIX}experts.{e}.{p}" for e in range(2) for p in PROJECTIONS)
SHARED = tuple(f"{PREFIX}shared_experts.{p}" for p in PROJECTIONS)
R1024, R832 = "TESSERA_E4M3_K1_R1024", "TESSERA_E4M3_K1_R832"
PARAMS = 64 * 128
CONSTANTS = {"t_ms": 40.0, "d0_ms": 6.0, "c_ms_per_bit": 0.2, "source": "fixture"}


@pytest.fixture(scope="module")
def _priced_payload():
    from prismaquant.format_registry import get_format
    from prismaquant.glm_mtp import mtp_objective_identity, with_mtp_objective
    from prismaquant.joint_aura import activation_identity, arithmetic_identity
    from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA

    source_content = {
        "config": {"fixture": "mtp selection"},
        "weight_map": {"fixture.weight": "fixture.safetensors"},
        "shards": [{"path": "/fixture/fixture.safetensors", "size": 1, "sha256": "a" * 64}],
    }
    source_model = {"schema": STREAMED_MODEL_IDENTITY_SCHEMA, "source": "synthetic",
                    "resolved_commit": None, **source_content,
                    "content_sha256": joint_identity_sha256(source_content)}
    arithmetic = arithmetic_identity(torch.float32)
    probe = with_mtp_objective({
        "schema": "prismaquant.joint_aura.probes.v2", "seed_base": 7000,
        "n_probes": 4, "calibration_sha256": "c" * 64,
        "producer_source_sha256": "d" * 64, "source_model": source_model,
        "distribution": "rademacher", "normalization": "global_kl_fisher",
        "temperature": 1.0, "arithmetic": arithmetic,
    }, mtp_objective_identity(mtp_layer=45, sequence_length=512, n_sequences=512))
    probe_sha = joint_identity_sha256(probe)
    fmt = get_format("FP8_E4M3")
    costs, wire = {}, {}
    for name in ROUTED + SHARED:
        activation = activation_identity(fmt, {}, name)
        source = {"content_sha256": joint_identity_sha256({"source": name}),
                  "shape": [64, 128], "dtype": "torch.bfloat16", "logical_bytes": 2 * PARAMS}
        rows = {R1024: ([0.010, 0.012, 0.011, 0.009], 4 * PARAMS // 8 + 16),
                R832: ([0.030, 0.028, 0.031, 0.029], 13 * PARAMS // 32 + 16)} if name in ROUTED else {
                    R1024: ([0.020, 0.021, 0.019, 0.020], 4 * PARAMS // 8 + 16)}
        costs[name], wire[name] = {}, {}
        for rung, (signed, nbytes) in rows.items():
            operator = {"schema": "prismaquant.joint_aura.operator.v2", "qname": name,
                        "format": rung, "probe_identity_sha256": probe_sha,
                        "source_weight": dict(source, shape=list(source["shape"])),
                        "rendered_weight": {"content_sha256": joint_identity_sha256({"render": name, "format": rung}),
                                            "shape": [64, 128], "dtype": "torch.float32", "logical_bytes": 4 * PARAMS},
                        "activation": activation, "arithmetic": arithmetic}
            costs[name][rung] = make_joint_aura_entry(
                operator_identity=operator, probe_identity=probe,
                signed_components=[dict(weight=x, activation=0.0, mixed=0.0, total=x) for x in signed])
            wire[name][rung] = nbytes
    return pickle.dumps({
        "schema": "prismaquant.glm_mtp_cost.v1", "mtp_layer": 45,
        "groups": {"routed": list(ROUTED), "shared": list(SHARED)},
        "params": dict.fromkeys(ROUTED + SHARED, PARAMS),
        "source_dtype": dict.fromkeys(ROUTED + SHARED, "bfloat16"),
        "costs": costs, "wire_bytes": wire,
    })


@pytest.fixture
def payload(_priced_payload):
    return pickle.loads(_priced_payload)


def test_undersized_positive_params_cannot_manufacture_a_bf16_budget_fit(payload):
    payload["params"] = {unit: 1 for unit in payload["params"]}
    # Every validated source operator still names [64,128]. Metadata of one
    # param would invent an 18-byte full BF16 draft under this 100-byte cap.
    with pytest.raises(ValueError, match="params.*source.*shape"):
        select_mtp_rungs(payload, byte_budget=100, constants=CONSTANTS)


@pytest.mark.parametrize("unit", [ROUTED[0], SHARED[0]])
@pytest.mark.parametrize("count", [PARAMS - 1, PARAMS + 1])
def test_parameter_count_must_match_source_identity_for_every_unit(payload, unit, count):
    payload["params"][unit] = count
    with pytest.raises(ValueError, match="params.*source.*shape"):
        select_mtp_rungs(payload, byte_budget=10**12, constants=CONSTANTS)


def test_ineligible_second_rung_cannot_hide_a_different_source_count(payload):
    row = payload["costs"][ROUTED[0]][R832]
    operator = row["joint_operator_identity"]
    # Keep a complete, correctly hashed row, but price a different source
    # shape on the second rung. Eligibility must not conceal that mismatch.
    for field in ("source_weight", "rendered_weight"):
        operator[field]["shape"] = [32, 128]
        operator[field]["logical_bytes"] //= 2
    row["joint_operator_identity_sha256"] = joint_identity_sha256(operator)
    with pytest.raises(ValueError, match="params.*source.*shape"):
        select_mtp_rungs(payload, byte_budget=10**12, constants=CONSTANTS,
                         eligible=lambda _unit, rung: rung != R832)


@pytest.mark.parametrize("unit", [ROUTED[0], SHARED[0]])
@pytest.mark.parametrize("count", [1, PARAMS])
def test_empty_unit_rungs_cannot_inherit_another_units_source_identity(payload, unit, count):
    payload["costs"][unit] = {}
    payload["wire_bytes"][unit] = {}
    payload["params"][unit] = count
    with pytest.raises(ValueError, match="MTP unit .*no priced source"):
        select_mtp_rungs(payload, byte_budget=10**12, constants=CONSTANTS)


def test_priced_but_ineligible_rungs_still_bind_a_valid_bf16_fallback(payload):
    expected = 2 * PARAMS * len(payload["params"])
    result = select_mtp_rungs(payload, byte_budget=expected, constants=CONSTANTS,
                              eligible=lambda _unit, _rung: False)
    assert set(result["assignment"].values()) == {"BF16"}
    assert result["resident_bytes"] == expected
