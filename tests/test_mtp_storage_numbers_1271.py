"""Malformed unit storage numbers must not be coerced into draft budgets."""
import pickle

import pytest

from prismaquant.glm_mtp_selection import _unit_rows, select_mtp_rungs
from prismaquant.mtp_rung_selection import group_product_menu
from prismaquant.joint_aura_rows import joint_identity_sha256


PREFIX = "model.language_model.layers.45.mlp."
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
ROUTED = tuple(f"{PREFIX}experts.{expert}.{proj}" for expert in range(2) for proj in PROJECTIONS)
SHARED = tuple(f"{PREFIX}shared_experts.{proj}" for proj in PROJECTIONS)
R1024, R832 = "TESSERA_E4M3_K1_R1024", "TESSERA_E4M3_K1_R832"


@pytest.fixture(scope="module")
def payload_bytes():
    import torch

    from prismaquant.format_registry import get_format
    from prismaquant.glm_mtp import mtp_objective_identity, with_mtp_objective
    from prismaquant.joint_aura import activation_identity, arithmetic_identity
    from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
    from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA

    source = {"config": {"fixture": "mtp selection"}, "weight_map": {"fixture.weight": "fixture.safetensors"},
              "shards": [{"path": "/fixture/fixture.safetensors", "size": 1, "sha256": "a" * 64}]}
    identity = {"schema": STREAMED_MODEL_IDENTITY_SCHEMA, "source": "synthetic", "resolved_commit": None,
                **source, "content_sha256": joint_identity_sha256(source)}
    arithmetic = arithmetic_identity(torch.float32)
    probe = with_mtp_objective({
        "schema": "prismaquant.joint_aura.probes.v2", "seed_base": 7000, "n_probes": 4,
        "calibration_sha256": "c" * 64, "producer_source_sha256": "d" * 64, "source_model": identity,
        "distribution": "rademacher", "normalization": "global_kl_fisher", "temperature": 1.0,
        "arithmetic": arithmetic,
    }, mtp_objective_identity(mtp_layer=45, sequence_length=512, n_sequences=512))
    probe_sha256 = joint_identity_sha256(probe)
    names = ROUTED + SHARED
    costs, wire = {name: {} for name in names}, {name: {} for name in names}
    params = 64 * 128
    for units, rung, nbytes, scores in (
        (ROUTED, R1024, 4 * params // 8 + 16, (.010, .012, .011, .009)),
        (ROUTED, R832, 13 * params // 32 + 16, (.030, .028, .031, .029)),
        (SHARED, R1024, 4 * params // 8 + 16, (.020, .021, .019, .020)),
    ):
        for name in units:
            operator = {
                "schema": "prismaquant.joint_aura.operator.v2", "qname": name, "format": rung,
                "probe_identity_sha256": probe_sha256, "arithmetic": arithmetic,
                "source_weight": {"content_sha256": joint_identity_sha256({"source": name}),
                                  "shape": [64, 128], "dtype": "torch.bfloat16", "logical_bytes": 2 * params},
                "rendered_weight": {"content_sha256": joint_identity_sha256({"render": name, "format": rung}),
                                    "shape": [64, 128], "dtype": "torch.float32", "logical_bytes": 4 * params},
                "activation": activation_identity(get_format("FP8_E4M3"), {}, name),
            }
            costs[name][rung] = make_joint_aura_entry(
                operator_identity=operator, probe_identity=probe,
                signed_components=[dict(weight=x, activation=0.0, mixed=0.0, total=x) for x in scores],
            )
            wire[name][rung] = nbytes
    return pickle.dumps({"schema": "prismaquant.glm_mtp_cost.v1", "mtp_layer": 45, "costs": costs, "wire_bytes": wire,
                         "groups": {"routed": list(ROUTED), "shared": list(SHARED)},
                         "params": dict.fromkeys(names, params), "source_dtype": dict.fromkeys(names, "bfloat16")})


@pytest.fixture
def payload(payload_bytes):
    return pickle.loads(payload_bytes)


@pytest.mark.parametrize("bad", [True, 1.5, "4096", -1, 0])
def test_mtp_payload_refuses_invalid_wire_bytes_before_eligibility(payload, bad):
    payload["wire_bytes"][ROUTED[0]][R1024] = bad
    with pytest.raises(ValueError, match="wire_bytes.*integer"):
        _unit_rows(payload, eligible=lambda _name, _fmt: False)


@pytest.mark.parametrize("bad", [True, 1.5, "8192", -1, 0])
def test_mtp_payload_refuses_invalid_parameter_counts(payload, bad):
    payload["params"][ROUTED[0]] = bad
    with pytest.raises(ValueError, match="params.*integer"):
        _unit_rows(payload)


def test_negative_member_bytes_cannot_hide_inside_a_positive_group_total():
    rows = {"a": {"X": (0.1, -1)}, "b": {"X": (0.2, 100)}}
    with pytest.raises(ValueError, match="resident_bytes.*integer"):
        group_product_menu({"g": ["a", "b"]}, rows, params={"a": 4, "b": 4})


@pytest.mark.parametrize("bad", [True, 1.5, "100"])
def test_generic_mtp_menu_refuses_coerced_member_bytes(bad):
    rows = {"a": {"X": (0.1, bad)}}
    with pytest.raises(ValueError, match="resident_bytes.*integer"):
        group_product_menu({"g": ["a"]}, rows, params={"a": 4})


@pytest.mark.parametrize("bad", [True, 1.5, "8", -1, 0])
def test_generic_mtp_menu_requires_each_member_parameter_count(bad):
    rows = {"a": {"X": (0.1, 100)}, "b": {"X": (0.2, 100)}}
    with pytest.raises(ValueError, match="params.*integer"):
        group_product_menu({"g": ["a", "b"]}, rows, params={"a": bad, "b": 100})


@pytest.mark.parametrize("bad", [True, 1.5, "1000000000000", -1])
def test_mtp_selection_refuses_a_coerced_byte_budget(payload, bad):
    with pytest.raises(ValueError, match="byte_budget.*integer"):
        select_mtp_rungs(payload, byte_budget=bad,
                         constants={"t_ms": 40.0, "d0_ms": 6.0, "c_ms_per_bit": 0.2, "source": "fixture"})


# --- Moved from tests/test_mtp_source_param_count_1271.py (#6031). ---
# BF16 draft floors must agree with the validated source tensor identity.

PARAMS = 64 * 128
CONSTANTS = {"t_ms": 40.0, "d0_ms": 6.0, "c_ms_per_bit": 0.2, "source": "fixture"}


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
