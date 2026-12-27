"""Complete synthetic scientific coordinates; no measured qualification."""
from __future__ import annotations
import copy

from prismaquant import joint_aura_rows

import torch

from prismaquant import format_registry as fr, joint_aura as joint
from prismaquant.glm_mtp import mtp_objective_identity, with_mtp_objective
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA

FAMILY = "PQ_FP8"
PARAMS = 64 * 128
CONSTANTS = {"t_ms": 40.0, "d0_ms": 6.0, "c_ms_per_bit": 0.2, "source": "fixture"}


def _probe(*, objective=True, seed_base=7000):
    source_content = {
        "config": {"fixture": "mtp selection"},
        "weight_map": {"fixture.weight": "fixture.safetensors"},
        "shards": [{"path": "/fixture/fixture.safetensors", "size": 1, "sha256": "a" * 64}],
    }
    source_model = {
        "schema": STREAMED_MODEL_IDENTITY_SCHEMA, "source": "synthetic",
        "resolved_commit": None, **source_content,
        "content_sha256": joint_aura_rows.joint_identity_sha256(source_content),
    }
    probe = {
        "schema": "prismaquant.joint_aura.probes.v2", "seed_base": seed_base,
        "n_probes": 4, "calibration_sha256": "c" * 64,
        "producer_source_sha256": "d" * 64, "source_model": source_model,
        "distribution": "rademacher", "normalization": "global_kl_fisher",
        "temperature": 1.0, "arithmetic": joint.arithmetic_identity(torch.float32),
    }
    if objective:
        probe = with_mtp_objective(probe, mtp_objective_identity(mtp_layer=45, sequence_length=512,
                                                                 n_sequences=512))
    return probe


def _row(name, fmt, signed, probe):
    operator = {
        "schema": "prismaquant.joint_aura.operator.v2", "qname": name,
        "format": fmt, "probe_identity_sha256": joint_aura_rows.joint_identity_sha256(probe),
        "source_weight": {"content_sha256": joint_aura_rows.joint_identity_sha256({"source": name}),
                          "shape": [64, 128], "dtype": "torch.bfloat16", "logical_bytes": 2 * PARAMS},
        "rendered_weight": {"content_sha256": joint_aura_rows.joint_identity_sha256({"render": name, "format": fmt}),
                            "shape": [64, 128], "dtype": "torch.float32", "logical_bytes": 4 * PARAMS},
        "activation": joint.activation_identity(fr.get_format("FP8_E4M3"), {}, name),
        "arithmetic": probe["arithmetic"],
    }
    return joint_aura_rows.make_joint_aura_entry(
        operator_identity=operator, probe_identity=probe,
        signed_components=[dict(weight=float(x), activation=0.0, mixed=0.0, total=float(x))
                           for x in signed])


def complete_probe(*, producer="d", seed=7000):
    probe = _probe(objective=False, seed_base=seed)
    probe.update(calibration_shape=[2, 8], token_scope="all",
                 producer_source_sha256=producer * 64, objective="additive")
    return probe


def scope_for(row, *, family=FAMILY):
    operator, probe = row["joint_operator_identity"], row["probe_identity"]
    return {"unit": operator["qname"], "family": family, "format": operator["format"],
            "currency": row["cost_currency"], "validated": True,
            "calibration": probe["calibration_sha256"],
            "teacher": probe["source_model"]["content_sha256"],
            "window": {"calibration_shape": probe["calibration_shape"],
                       "token_scope": probe["token_scope"], "temperature": probe["temperature"]},
            "objective": {"currency": row["cost_currency"], "normalization": probe["normalization"],
                          "objective": probe.get("objective")},
            "shape": operator["source_weight"]["shape"],
            "source_weight": operator["source_weight"], "activation_contract": operator["activation"],
            "probe_ids": row["probe_ids"], "probe_identity": probe,
            "probe_identity_sha256": row["probe_identity_sha256"],
            "joint_anchor": {key: value for key, value in row.items() if key != "quality_scope"}}


def served_scope(*, unit="u", rate=768, shape=(4, 8), currency="served_kl", validated=True, **extra):
    row = _row(unit, f"{FAMILY}_R{rate}", [1.0] * 4, complete_probe())
    scope = copy.deepcopy(scope_for(row))
    scope.update(unit=unit, currency=currency, validated=validated, shape=list(shape))
    scope["source_weight"].update(shape=list(shape), logical_bytes=2 * shape[0] * shape[1])
    scope["objective"]["currency"] = currency
    scope.update(extra)
    scope["probe_identity"]["calibration_sha256"] = scope["calibration"]
    scope["probe_identity_sha256"] = joint_aura_rows.joint_identity_sha256(scope["probe_identity"])
    return scope
