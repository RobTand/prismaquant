from __future__ import annotations

import hashlib
import json

import pytest

from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
from prismaquant.native_operator_panel import EXECUTION, INPUT_SCHEMA, consume_native_receipt, freeze_native_panel


PHASES = ("prefill", "decode")


@pytest.fixture(scope="module")
def receipt_bytes():
    import torch

    from prismaquant.cost_stage_checkpoint import canonical_json_sha256
    from prismaquant.joint_aura import arithmetic_identity
    from prismaquant.production_weight_cache import _cb_cache_tensor_identity
    from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA

    unit, fmt = "fixture.dense", "TESSERA_BF16_K1_R1792"
    weight = _cb_cache_tensor_identity(torch.arange(16, dtype=torch.bfloat16).reshape(4, 4))
    tensor = _cb_cache_tensor_identity(torch.ones(1, 4, dtype=torch.bfloat16))
    source = {"config": {"fixture": True}, "weight_map": {"fixture.weight": "fixture.weight"},
              "shards": [{"path": "/fixture/panel-fixture.safetensors", "size": 1,
                          "sha256": hashlib.sha256(b"panel-fixture").hexdigest()}]}
    source_model = {"schema": STREAMED_MODEL_IDENTITY_SCHEMA, "source": "panel-fixture", "resolved_commit": None,
                    **source, "content_sha256": canonical_json_sha256(source, where="fixture model identity")}
    activation = {"schema": "prismaquant.joint_aura.activation.v1", "quantizes_input": False,
                  "activation_max_abs": None, "input_global_scale": None, "clip_enabled": False}
    arithmetic = arithmetic_identity(torch.bfloat16)
    request = {"n_probes": 3, "seed_base": 7, "token_scope": "causal", "temperature": 1.0,
               "distribution": "rademacher", "normalization": "global_kl_fisher"}
    probe = {"schema": "prismaquant.joint_aura.probes.v2", "source_model": source_model,
             "calibration_sha256": "1" * 64, "calibration_shape": [1, 4], "calibration_dtype": "torch.int64",
             "producer_source_sha256": "2" * 64, "arithmetic": arithmetic, **request}
    joint = {"schema": "prismaquant.joint_aura.operator.v2", "qname": unit, "format": fmt,
             "source_weight": weight, "rendered_weight": weight, "activation": activation,
             "arithmetic": arithmetic, "probe_identity_sha256": joint_identity_sha256(probe)}
    row = make_joint_aura_entry(operator_identity=joint, probe_identity=probe, signed_components=[
        {"weight": value, "activation": 0., "mixed": 0., "total": value} for value in (.1, -.2, .3)])
    wire = {"blob_sha256": "3" * 64, "blob_bytes": 42, "record": {"fixture": "wire-record"}}
    route = {"kind": "dense", "policy": "TESSERA_BF16:resident", "symbol": "torch.mm",
             "decoder": "fixture-window", "contract": "bf16_unquantized"}
    runtime = {"schema": "tessera.native_dense_runtime.v1", "execution": dict(EXECUTION),
               "image": "fixture/image@sha256:" + "9" * 64, "resource_collector": {"library_sha256": "5" * 64}}
    inputs = {"schema": INPUT_SCHEMA, "unit": unit, "format": fmt, "shape": [4, 4],
              "source_weight": weight, "rendered_weight": weight, "activation": activation,
              "calibration": {"calibration_sha256": "1" * 64, "shape": [1, 4], "dtype": "torch.int64"},
              "wire": wire, "numerics": {"atol": .015625, "rtol": 0.0},
              "numerics_derivation": {"schema": "prismaquant.native_gemm_tolerance.v1",
                                      "scope": "gemm_output_only", "k": 4},
              "activation_quantizer_attestation": None, "runtime_image": runtime["image"],
              "probe_request": {**request, "source_model": "panel-fixture", "source_shards": {
                  "panel-fixture.safetensors": source["shards"][0]["sha256"]}},
              "phases": {phase: {"m": 1, "input": tensor, "reference_qdq": tensor, "reference_output": tensor}
                         for phase in PHASES}}
    native = {"source_weight": weight, "rendered_weight": weight, "input_global_scale": None,
              "clip_enabled": False, "wire_sha256": wire["blob_sha256"],
              "wire_record_sha256": joint_identity_sha256(wire["record"]), "native_tensors": {"fixture": weight},
              "scheme": {"fixture": True}, "declared_route": route, "activation_contract": "bf16_unquantized"}
    preflight = {"schema": "tessera.native_dense_preflight.v1", "status": "untimed_preparation",
                 "operator": native, "runtime": runtime, "runtime_sha256": joint_identity_sha256(runtime),
                 "native_tensors_sha256": joint_identity_sha256(native["native_tensors"]),
                 "scheme_sha256": joint_identity_sha256(native["scheme"])}
    panel = freeze_native_panel(inputs, preflight, row, cost_sha256="4" * 64)
    numerics = {"status": "passed", "finite": True, "max_normalized_error": .5, **inputs["numerics"]}
    phases = {phase: {**inputs["phases"][phase],
                      "route": {**route, "state": "served", "reason": None, "shape": "M1:N4:K4"},
                      "numerics": numerics, "qdq_numerics": numerics,
                      "measurement": {"method": "cuda_events", "sample_unit": "single_apply",
                                      "samples_ms": [3., 1., 2.], "warmup_iterations": 4}} for phase in PHASES}
    trace = {"fixture": "trace", "capture": {"collector_library_sha256": "5" * 64}}
    return json.dumps({"schema": "tessera.native_dense_operator_receipt.v1", "status": "timing_admissible",
                       "panel": panel, "panel_sha256": joint_identity_sha256(panel), "operator": native,
                       "runtime": runtime, "runtime_sha256": preflight["runtime_sha256"], "phases": phases,
                       "resources": {"status": "incomplete", "resident_bytes": 64,
                                     "trace_sha256": joint_identity_sha256(trace),
                                     "phases": {phase: {} for phase in PHASES}}}).encode()


@pytest.mark.parametrize("older_phases", [(), ("prefill",), ("decode",), ("prefill", "decode")],
                         ids=["all_native", "prefill_older", "decode_older", "both_older"])
def test_schedule_summary_retains_any_observed_older_phase(receipt_bytes, tmp_path, older_phases):
    receipt = json.loads(receipt_bytes)
    panel = receipt["panel"]
    expected_arches = {}
    for phase in PHASES:
        route = receipt["phases"][phase]["route"]
        route["platform"] = "sm_121"
        route["kernel_schedule"] = (
            "cutlass_80_tensorop_s16816gemm_bf16_256x128" if phase in older_phases else
            "cutlass3x_sm120_bstensorop_s16864gemm_block_scaled_ue4m3xe2m1"
        )
        panel["phases"][phase]["expected_route"] = dict(route)
        expected_arches[phase] = "older_arch" if phase in older_phases else "native"
    receipt["panel_sha256"] = joint_identity_sha256(panel)
    path = tmp_path / "receipt.json"
    raw = json.dumps(receipt).encode()
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()

    observation = consume_native_receipt(path, expected_sha256=digest, expected_panel=panel)

    assert observation["status"] == "operator_evidence"
    assert observation["runtime_table_admissible"] is False
    assert {phase: row["kernel_arch"] for phase, row in observation["phases"].items()} == expected_arches
    assert observation["unknown"].count("native_kernel_schedule") == int(bool(older_phases))
