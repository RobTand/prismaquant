"""The allocator's MTP stamper records the bound joint-cost sha (PQ #1665)."""
import hashlib
import json
import os
import pickle
from types import SimpleNamespace

import pytest
import torch

from prismaquant import format_registry, joint_aura, joint_aura_rows
from prismaquant.allocator import _select_mtp, _stamp_mtp_selection
from prismaquant.glm_mtp import mtp_objective_identity, with_mtp_objective
from prismaquant.glm_mtp_selection import load_mtp_cost
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA

_PREFIX = "model.language_model.layers.45.mlp."
_MTP_UNIT = _PREFIX + "experts.0.down_proj"
_MTP_FORMAT = "TESSERA_BF16_K1_R1024"
_CONSTANTS = {"t_ms": 40.0, "d0_ms": 6.0, "c_ms_per_bit": 0.2, "source": "fixture"}


@pytest.fixture(scope="module")
def cost_content():
    groups = {
        "routed": [_PREFIX + f"experts.{expert}.{part}" for expert in range(2)
                   for part in ("gate_proj", "up_proj", "down_proj")],
        "shared": [_PREFIX + f"shared_experts.{part}" for part in ("gate_proj", "up_proj", "down_proj")],
    }
    source = {"config": {"fixture": "mtp selection"},
              "weight_map": {"fixture.weight": "fixture.safetensors"},
              "shards": [{"path": "/fixture/fixture.safetensors", "size": 1, "sha256": "a" * 64}]}
    identity_sha256 = joint_aura_rows.joint_identity_sha256
    arithmetic = joint_aura.arithmetic_identity(torch.float32)
    probe = with_mtp_objective({
        "schema": "prismaquant.joint_aura.probes.v2", "seed_base": 7000, "n_probes": 4,
        "calibration_sha256": "c" * 64, "producer_source_sha256": "d" * 64,
        "source_model": {"schema": STREAMED_MODEL_IDENTITY_SCHEMA, "source": "synthetic",
                         "resolved_commit": None, **source, "content_sha256": identity_sha256(source)},
        "distribution": "rademacher", "normalization": "global_kl_fisher",
        "temperature": 1.0, "arithmetic": arithmetic,
    }, mtp_objective_identity(mtp_layer=45, sequence_length=512, n_sequences=512))
    probe_digest = identity_sha256(probe)
    params = 64 * 128
    r1024, r832 = "TESSERA_E4M3_K1_R1024", "TESSERA_E4M3_K1_R832"
    samples = {"routed": {r1024: (.010, .012, .011, .009), r832: (.030, .028, .031, .029)},
               "shared": {r1024: (.020, .021, .019, .020)}}
    wire_sizes = {r1024: 4 * params // 8 + 16, r832: 13 * params // 32 + 16}
    costs = {}
    for group, names in groups.items():
        for name in names:
            operator = {"schema": "prismaquant.joint_aura.operator.v2", "qname": name,
                        "probe_identity_sha256": probe_digest, "arithmetic": arithmetic,
                        "source_weight": {"content_sha256": identity_sha256({"source": name}),
                                          "shape": [64, 128], "dtype": "torch.bfloat16", "logical_bytes": 2 * params},
                        "activation": joint_aura.activation_identity(format_registry.get_format("FP8_E4M3"), {}, name)}
            costs[name] = {}
            for fmt, signed in samples[group].items():
                costs[name][fmt] = joint_aura_rows.make_joint_aura_entry(
                    operator_identity={**operator, "format": fmt, "rendered_weight": {
                        "content_sha256": identity_sha256({"render": name, "format": fmt}),
                        "shape": [64, 128], "dtype": "torch.float32", "logical_bytes": 4 * params}},
                    probe_identity=probe, signed_components=[
                        dict(weight=x, activation=0.0, mixed=0.0, total=x) for x in signed])
    return pickle.dumps({"schema": "prismaquant.glm_mtp_cost.v1", "mtp_layer": 45,
                         "groups": groups, "params": dict.fromkeys(costs, params),
                         "source_dtype": dict.fromkeys(costs, "bfloat16"), "costs": costs,
                         "wire_bytes": {name: {fmt: wire_sizes[fmt] for fmt in rows}
                                        for name, rows in costs.items()}})


def _stamp(cost, record=None):
    layer_cfg = {"__prismaquant__": {}}
    if record is None:
        record = {
            "assignment": {_MTP_UNIT: _MTP_FORMAT},
            "rung": "g0=" + _MTP_FORMAT,
            "resident_bytes": 1,
            "byte_budget": 2,
            "selection": {"regime": "test"},
        }
    _stamp_mtp_selection(cost, layer_cfg, {}, record)
    return layer_cfg["__prismaquant__"]["mtp_selection"]


def _write_cost(path, label, cost_content):
    payload = pickle.loads(cost_content)
    payload["audit_input"] = label
    path.write_bytes(pickle.dumps(payload))
    return load_mtp_cost(path)


def test_stamp_mtp_selection_stamps_joint_cost_sha(tmp_path, cost_content):
    cost = tmp_path / "merged-cost.pkl"
    source = _write_cost(cost, "bound-mtp-cost-bytes", cost_content)
    sel = _stamp(source)
    assert sel["mtp_joint_cost_sha256"] == hashlib.sha256(cost.read_bytes()).hexdigest()
    assert sel["cost_path"] == str(cost)


def test_stamp_mtp_selection_cost_sha_tracks_cost_bytes(tmp_path, cost_content):
    first = tmp_path / "first.pkl"
    second = tmp_path / "second.pkl"
    a = _write_cost(first, "first-cost", cost_content)
    b = _write_cost(second, "second-cost", cost_content)
    assert _stamp(a)["mtp_joint_cost_sha256"] != _stamp(b)["mtp_joint_cost_sha256"]


def test_replacement_after_real_selection_cannot_change_the_stamped_cost(tmp_path, cost_content):
    path = tmp_path / "cost.pkl"
    original = _write_cost(path, "selected", cost_content)
    constants = tmp_path / "constants.json"
    constants.write_text(json.dumps(_CONSTANTS))
    fixed = tmp_path / "fixed.json"
    fixed.write_text(json.dumps({group: "BF16" for group in original.payload["groups"]}))
    args = SimpleNamespace(
        mtp_joint_cost=str(path), mtp_byte_budget=10**9,
        mtp_serve_constants=str(constants), mtp_acceptance_points=None,
        mtp_fixed_formats=str(fixed), mtp_formats=None,
    )
    selected_cost, record = _select_mtp(args)
    assert set(record["assignment"].values()) == {"BF16"}
    replacement = path.with_suffix(".replacement")
    replacement.write_bytes(pickle.dumps(original.payload, protocol=5))
    # The fixture's initial default protocol may already be 5 on new Python.
    if replacement.read_bytes() == path.read_bytes():
        replacement.write_bytes(pickle.dumps(original.payload, protocol=4))
    assert replacement.read_bytes() != path.read_bytes()
    os.replace(replacement, path)
    stamped = _stamp(selected_cost, record)
    assert stamped["mtp_joint_cost_sha256"] == original.sha256
    assert stamped["mtp_joint_cost_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
    assert stamped["cost_path"] == str(path)
