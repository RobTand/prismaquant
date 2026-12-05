"""Signed joint AURA rows for CPU fixtures."""
from math import prod

from prismaquant.digests import canonical_json_sha256
from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
from prismaquant.joint_projection_contract import REFERENCE_IDENTITY


def _pr1b_signed_row(q, activation, residual, *, seed=42, family="TESSERA_E2M1_K2", unit="layer.attn.q_proj", shape=(2, 2)):
    weights = {"shape": list(shape), "dtype": "torch.float32", "logical_bytes": 4 * prod(shape)}
    teacher = {"config": {}, "weight_map": {}, "shards": [{"sha256": "b" * 64}]}
    arithmetic = {"aggregation": "sum_signed_invocations_then_square",
                  "projection_backend": REFERENCE_IDENTITY, "projection_dtype": "torch.float32",
                  "delta_dtype": "torch.float32"}
    probe = {"schema": "prismaquant.joint_aura.probes.v2", "seed_base": seed, "n_probes": len(activation),
             "source_model": {**teacher, "schema": "prismaquant.streamed_model.identity.v1",
                              "content_sha256": canonical_json_sha256(teacher, where="test teacher")},
             "temperature": 1.0, "calibration_sha256": "c" * 64, "producer_source_sha256": "d" * 64,
             "calibration_shape": [1, 4], "token_scope": "all", "distribution": "rademacher",
             "normalization": "global_kl_fisher", "arithmetic": arithmetic}
    operator = {"schema": "prismaquant.joint_aura.operator.v2", "qname": unit, "format": f"{family}_R{q}",
                "source_weight": {**weights, "content_sha256": "a" * 64},
                "rendered_weight": {**weights, "content_sha256": f"{q:064x}"},
                "activation": {"schema": "prismaquant.joint_aura.activation.v1",
                               "quantizes_input": family != "TESSERA_BF16_K1",
                               "activation_max_abs": 2.0, "input_global_scale": 1.0},
                "arithmetic": arithmetic, "probe_identity_sha256": joint_identity_sha256(probe)}
    components = [dict(activation=float(a), weight=float(w) - 0.5, mixed=0.5, total=float(a + w))
                  for a, w in zip(activation, residual, strict=True)]
    return make_joint_aura_entry(operator_identity=operator, probe_identity=probe, signed_components=components)
