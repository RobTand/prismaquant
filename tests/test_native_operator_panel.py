"""Boundary fixtures for frozen inputs, real joint currency and unknown resources.

Synthetic receipt records below test intake only; they are never measurements.
The actual producer/GPU qualification is a separate recorded action.
"""

from __future__ import annotations
import copy
import hashlib
import json

import pytest
import torch

from prismaquant.joint_aura import arithmetic_identity
from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
from prismaquant.native_operator_panel import (EXECUTION, INPUT_SCHEMA, consume_native_receipt,
                                               freeze_native_panel, kernel_arch_status,
                                               observed_kernel_schedule, operator_route_identity)
from prismaquant.production_weight_cache import _cb_cache_tensor_identity
from test_streamed_cost_checkpoints import _model_identity
from prismaquant.native_panel_kind import execution_panel_from_joint
from prismaquant.native_execution_binding import freeze_execution_panel
from prismaquant.native_operator_panel import (derive_gemm_numerics,
                                               require_attested_activation_oracle,
                                               require_panel_activation_attestation,
                                               validate_native_numerics)


@pytest.fixture
def joined():
    unit, fmt = "fixture.dense", "TESSERA_BF16_K1_R1792"
    weight = _cb_cache_tensor_identity(torch.arange(16, dtype=torch.bfloat16).reshape(4, 4))
    activation = {"schema": "prismaquant.joint_aura.activation.v1", "quantizes_input": False,
                  "activation_max_abs": None, "input_global_scale": None, "clip_enabled": False}
    arithmetic = arithmetic_identity(torch.bfloat16)
    probe = {"schema": "prismaquant.joint_aura.probes.v2", "source_model": _model_identity("panel-fixture"),
             "calibration_sha256": "1" * 64, "calibration_shape": [1, 4], "calibration_dtype": "torch.int64",
             "producer_source_sha256": "2" * 64, "n_probes": 3, "seed_base": 7,
             "token_scope": "causal",
             "distribution": "rademacher", "normalization": "global_kl_fisher", "temperature": 1.0,
             "arithmetic": arithmetic}
    joint = {"schema": "prismaquant.joint_aura.operator.v2", "qname": unit, "format": fmt,
             "source_weight": weight, "rendered_weight": weight, "activation": activation,
             "arithmetic": arithmetic, "probe_identity_sha256": joint_identity_sha256(probe)}
    row = make_joint_aura_entry(operator_identity=joint, probe_identity=probe, signed_components=[
        {"weight": v, "activation": 0., "mixed": 0., "total": v} for v in (.1, -.2, .3)])
    tensor = _cb_cache_tensor_identity(torch.ones(1, 4, dtype=torch.bfloat16))
    wire = {"blob_sha256": "3" * 64, "blob_bytes": 42, "record": {"fixture": "wire-record"}}
    route = {"kind": "dense", "policy": "TESSERA_BF16:resident", "symbol": "torch.mm",
             "decoder": "fixture-window", "contract": "bf16_unquantized"}
    inputs = {"schema": INPUT_SCHEMA, "unit": unit, "format": fmt, "shape": [4, 4],
              "source_weight": weight, "rendered_weight": weight, "activation": activation,
              "calibration": {"calibration_sha256": "1" * 64, "shape": [1, 4], "dtype": "torch.int64"},
              "wire": wire,
              # Derived per panel since #574; a BF16 unit quantises no
              # activation, so it attests none and carries None.
              "numerics": {"atol": .015625, "rtol": 0.0},
              "numerics_derivation": {"schema": "prismaquant.native_gemm_tolerance.v1",
                                      "scope": "gemm_output_only", "k": 4},
              "activation_quantizer_attestation": None,
              "runtime_image": "fixture/image@sha256:" + "9" * 64,
              "probe_request": {**{key: probe[key] for key in ("n_probes", "seed_base", "token_scope",
                                  "temperature", "distribution", "normalization")},
                                "source_model": "panel-fixture", "source_shards": {
                                    "panel-fixture.safetensors": probe["source_model"]["shards"][0]["sha256"]}},
              "phases": {p: {"m": 1, "input": tensor, "reference_qdq": tensor, "reference_output": tensor}
                         for p in ("prefill", "decode")}}
    native = {"source_weight": weight, "rendered_weight": weight, "input_global_scale": None,
              "clip_enabled": False, "wire_sha256": wire["blob_sha256"],
              "wire_record_sha256": joint_identity_sha256(wire["record"]), "native_tensors": {"fixture": weight},
              "scheme": {"fixture": True}, "declared_route": route, "activation_contract": "bf16_unquantized"}
    runtime = {"schema": "tessera.native_dense_runtime.v1", "execution": dict(EXECUTION),
               "image": inputs["runtime_image"],
               "resource_collector": {"library_sha256": "5" * 64}}
    preflight = {"schema": "tessera.native_dense_preflight.v1", "status": "untimed_preparation",
                 "operator": native, "runtime": runtime, "runtime_sha256": joint_identity_sha256(runtime),
                 "native_tensors_sha256": joint_identity_sha256(native["native_tensors"]),
                 "scheme_sha256": joint_identity_sha256(native["scheme"])}
    return inputs, preflight, row


def test_freeze_joins_joint_operator_and_predeclared_tolerance(joined):
    inputs, preflight, row = joined
    panel = freeze_native_panel(*joined, cost_sha256="4" * 64)
    assert panel["joint_operator_identity_sha256"] == row["joint_operator_identity_sha256"]
    assert panel["numerics"] == inputs["numerics"]
    assert panel["phases"]["decode"]["expected_route"] == preflight["operator"]["declared_route"]


@pytest.mark.parametrize("coordinate", ["calibration", "rendered_weight", "wire", "scale", "runtime", "probe_seed", "source_bytes", "image"])
def test_self_consistent_native_facts_cannot_replace_independent_inputs(joined, coordinate):
    inputs, preflight, row = joined
    if coordinate == "calibration":
        inputs["calibration"]["calibration_sha256"] = "0" * 64
    elif coordinate == "rendered_weight":
        inputs["rendered_weight"] = dict(inputs["rendered_weight"], content_sha256="0" * 64)
    elif coordinate == "wire":
        preflight["operator"]["wire_sha256"] = "0" * 64
    elif coordinate == "scale":
        preflight["operator"]["input_global_scale"] = 1.0
    elif coordinate == "runtime":
        preflight["runtime"]["execution"]["tensor_parallel"] = 2
        preflight["runtime_sha256"] = joint_identity_sha256(preflight["runtime"])
    elif coordinate == "probe_seed":
        inputs["probe_request"]["seed_base"] += 1
    elif coordinate == "source_bytes":
        inputs["probe_request"]["source_shards"]["panel-fixture.safetensors"] = "0" * 64
    else:
        preflight["runtime"]["image"] = "another/image@sha256:" + "8" * 64
        preflight["runtime_sha256"] = joint_identity_sha256(preflight["runtime"])
    with pytest.raises(ValueError):
        freeze_native_panel(inputs, preflight, row, cost_sha256="4" * 64)


def test_legacy_cost_never_becomes_joint_currency(joined):
    inputs, preflight, _ = joined
    with pytest.raises(ValueError, match="actual joint"):
        freeze_native_panel(inputs, preflight, {"output_mse": .1}, cost_sha256="4" * 64)


def test_the_route_identity_is_the_class_not_the_gemm_symbol():
    """Two Tessera classes execute one symbol on differently packed operands.

    `TESSERA_FP8` and `TESSERA_NVFP4` both dispatch `torch._scaled_mm`, so a
    route named by its symbol alone collapses them. The identity is the whole
    declared route, canonically ordered, and is therefore independent of the
    order the producer happened to write its keys in.
    """
    fp8 = {"kind": "dense", "policy": "TESSERA_FP8:resident", "symbol": "torch._scaled_mm",
           "decoder": "torch_materialize_stock", "contract": "fp8_per_token_dynamic"}
    fp4 = {**fp8, "policy": "TESSERA_NVFP4:resident", "contract": "nvfp4_per_block_static"}
    assert fp8["symbol"] == fp4["symbol"]
    assert operator_route_identity(fp8) != operator_route_identity(fp4)
    assert operator_route_identity(fp8) == operator_route_identity(dict(reversed(list(fp8.items()))))
    assert fp8["contract"] in operator_route_identity(fp8)


@pytest.mark.parametrize("route", [{}, {"kind": "dense"}, {"symbol": " ", "kind": "dense"},
                                   {"symbol": None, "kind": "dense"}, "torch.mm"])
def test_a_route_with_no_named_symbol_is_refused(route):
    with pytest.raises(ValueError, match="declared route"):
        operator_route_identity(route)


def receipt_fixture(joined, complete=False, cost_sha256="4" * 64):
    inputs, preflight, _ = joined
    panel = freeze_native_panel(*joined, cost_sha256=cost_sha256)
    numerics = {"status": "passed", "finite": True, "max_normalized_error": .5, **inputs["numerics"]}
    phases = {p: {**inputs["phases"][p], "route": {**preflight["operator"]["declared_route"],
                                                "state": "served", "reason": None, "shape": "M1:N4:K4"},
                  "numerics": dict(numerics), "qdq_numerics": dict(numerics),
                  "measurement": {"method": "cuda_events", "sample_unit": "single_apply",
                                  "samples_ms": [3., 1., 2.], "warmup_iterations": 4}}
              for p in ("prefill", "decode")}
    trace = {"fixture": "trace", "capture": {"collector_library_sha256": "5" * 64}}
    bound = {"status": "complete_operator_bound", "composition": "sum_of_independent_peaks_including_output",
             "full_model_fixed_resources_complete": False, "peak_scratch_bytes": 128,
             "external_native_peak_bytes": 64, "torch_peak_increment_bytes": 64}
    receipt = {"schema": "tessera.native_dense_operator_receipt.v1", "status": "timing_admissible",
               "panel": panel, "panel_sha256": joint_identity_sha256(panel), "operator": preflight["operator"],
               "runtime": preflight["runtime"], "runtime_sha256": preflight["runtime_sha256"], "phases": phases,
               "resources": {"status": "complete_operator_bound" if complete else "incomplete", "resident_bytes": 64,
                             "trace_sha256": joint_identity_sha256(trace),
                             "phases": {p: {"bound": dict(bound)} if complete else {}
                                        for p in ("prefill", "decode")}}}
    return panel, receipt, trace


def write(path, value):
    path.write_text(json.dumps(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("complete", [False, True])
def test_observation_keeps_unmeasured_full_model_resources_unknown(joined, tmp_path, complete):
    panel, receipt, trace = receipt_fixture(joined, complete)
    path = tmp_path / "receipt.json"
    digest = write(path, receipt)
    trace_path = tmp_path / "trace.json"
    write(trace_path, trace)
    observation = consume_native_receipt(path, expected_sha256=digest, expected_panel=panel,
                                         memory_trace_path=trace_path if complete else None)
    assert observation["full_model_resources"] is None
    assert observation["runtime_table_admissible"] is False
    assert observation["phases"]["prefill"]["median_ms"] == 2.
    assert observation["phases"]["prefill"]["peak_scratch_bytes"] == (128 if complete else None)


@pytest.mark.parametrize("mutation", ["tolerance", "panel", "native_unknown", "composed_bound", "receipt_hash", "trace"])
def test_receipt_rejects_altered_binding_or_unproved_resource_claim(joined, tmp_path, mutation):
    panel, receipt, trace = receipt_fixture(joined, complete=True)
    if mutation == "tolerance":
        receipt["phases"]["decode"]["numerics"]["atol"] *= 2
    elif mutation == "panel":
        receipt["panel"] = dict(panel, cost_sha256="0" * 64)
        receipt["panel_sha256"] = joint_identity_sha256(receipt["panel"])
    elif mutation == "native_unknown":
        receipt["resources"]["phases"]["decode"]["bound"]["external_native_peak_bytes"] = None
    elif mutation == "composed_bound":
        receipt["resources"]["phases"]["decode"]["bound"]["peak_scratch_bytes"] = 0
    elif mutation == "trace":
        trace["capture"]["collector_library_sha256"] = "0" * 64
        receipt["resources"]["trace_sha256"] = joint_identity_sha256(trace)
    path, trace_path = tmp_path / "receipt.json", tmp_path / "trace.json"
    digest = write(path, receipt)
    write(trace_path, trace)
    with pytest.raises(ValueError):
        consume_native_receipt(path, expected_sha256="0" * 64 if mutation == "receipt_hash" else digest,
                               expected_panel=panel, memory_trace_path=trace_path)


def test_an_older_arch_schedule_is_named_in_the_observation_not_in_prose(joined, tmp_path):
    """RobTand/prismaquant#578: the BF16 sm80 schedule on sm_121.

    The observed schedule rides the observation where a gate reads it, and a
    price measured on it disclaims the native-hardware price in the
    observation's own unknown list.
    """
    panel, receipt, _ = receipt_fixture(joined)
    for phase in ("prefill", "decode"):
        receipt["phases"][phase]["route"]["platform"] = "sm_121"
        receipt["phases"][phase]["route"]["kernel_schedule"] = \
            "cutlass_80_tensorop_s16816gemm_bf16_256x128"
    panel["phases"]["prefill"]["expected_route"] = dict(receipt["phases"]["prefill"]["route"])
    panel["phases"]["decode"]["expected_route"] = dict(receipt["phases"]["decode"]["route"])
    receipt["panel"], receipt["panel_sha256"] = panel, joint_identity_sha256(panel)
    path = tmp_path / "receipt.json"
    digest = write(path, receipt)
    observation = consume_native_receipt(path, expected_sha256=digest, expected_panel=panel)
    assert observation["phases"]["prefill"]["kernel_schedule"].startswith("cutlass_80_")
    assert observation["phases"]["prefill"]["kernel_arch"] == "older_arch"
    assert "native_kernel_schedule" in observation["unknown"]


def test_a_native_family_schedule_keeps_the_native_price_claim(joined, tmp_path):
    panel, receipt, _ = receipt_fixture(joined)
    for phase in ("prefill", "decode"):
        receipt["phases"][phase]["route"]["platform"] = "sm_121"
        receipt["phases"][phase]["route"]["kernel_schedule"] = \
            "cutlass3x_sm120_bstensorop_s16864gemm_block_scaled_ue4m3xe2m1"
    panel["phases"]["prefill"]["expected_route"] = dict(receipt["phases"]["prefill"]["route"])
    panel["phases"]["decode"]["expected_route"] = dict(receipt["phases"]["decode"]["route"])
    receipt["panel"], receipt["panel_sha256"] = panel, joint_identity_sha256(panel)
    path = tmp_path / "receipt.json"
    digest = write(path, receipt)
    observation = consume_native_receipt(path, expected_sha256=digest, expected_panel=panel)
    assert observation["phases"]["decode"]["kernel_arch"] == "native"
    assert "native_kernel_schedule" not in observation["unknown"]


def test_an_unobserved_schedule_stays_unknown_without_tainting_the_price(joined, tmp_path):
    panel, receipt, _ = receipt_fixture(joined)
    path = tmp_path / "receipt.json"
    digest = write(path, receipt)
    observation = consume_native_receipt(path, expected_sha256=digest, expected_panel=panel)
    assert observation["phases"]["prefill"]["kernel_schedule"] is None
    assert observation["phases"]["prefill"]["kernel_arch"] == "unknown"
    assert "native_kernel_schedule" not in observation["unknown"]


def test_a_present_but_empty_schedule_is_a_defect():
    with pytest.raises(ValueError, match="kernel_schedule"):
        observed_kernel_schedule({"kernel_schedule": " "})
    assert observed_kernel_schedule({}) is None
    assert kernel_arch_status(None, platform="sm_121") == "unknown"
    assert kernel_arch_status("cutlass_80_x", platform=None) == "unknown"
    assert kernel_arch_status("nvjet_sm121_tss_mma_x", platform="sm_121") == "native"
    assert kernel_arch_status("cutlass_80_x", platform="sm_121") == "older_arch"


def test_execution_panel_equals_final_joint_execution_projection(joined):
    from prismaquant.native_execution_binding import freeze_execution_panel
    from prismaquant.native_panel_kind import execution_panel_from_joint
    inputs,preflight,row=joined
    final=freeze_native_panel(*joined,cost_sha256='4'*64)
    raw=freeze_execution_panel(inputs,preflight,
        source_sha256=row['probe_identity']['source_model']['content_sha256'])
    assert raw==execution_panel_from_joint(final)
    assert 'cost_sha256' not in raw
    changed=copy.deepcopy(preflight);changed['operator']['wire_sha256']='0'*64
    with pytest.raises(ValueError,match='wire bytes'):
        freeze_execution_panel(inputs,changed,source_sha256=final['source_sha256'])


# ---------------------------------------------------------------------------
# #1565: Tessera-published preflight/receipt fields are read under the #1548
# rule -- an additive field is accepted, a consumed field is required, and a
# producer's must_understand mark refuses.
# ---------------------------------------------------------------------------
MU = "must_understand"


def _with_additive_preflight(joined):
    inputs, preflight, row = copy.deepcopy(joined)
    preflight["producer_note"] = "prose"
    preflight["operator"]["compile_note"] = "prose"
    preflight["runtime"]["execution"]["cuda_graphs"] = False
    preflight["runtime_sha256"] = joint_identity_sha256(preflight["runtime"])
    return inputs, preflight, row


def test_an_additive_preflight_field_freezes_the_same_execution(joined):
    base = freeze_native_panel(*joined, cost_sha256="4" * 64)
    panel = freeze_native_panel(*_with_additive_preflight(joined), cost_sha256="4" * 64)
    assert panel["execution"] == base["execution"]
    assert panel["joint_operator_identity"] == base["joint_operator_identity"]


@pytest.mark.parametrize("where", ["preflight", "operator", "runtime", "execution"])
def test_a_must_understand_preflight_field_is_refused(joined, where):
    inputs, preflight, row = joined
    target = {"preflight": preflight, "operator": preflight["operator"],
              "runtime": preflight["runtime"], "execution": preflight["runtime"]["execution"]}[where]
    target["new_axis"] = 1
    target[MU] = ["new_axis"]
    preflight["runtime_sha256"] = joint_identity_sha256(preflight["runtime"])
    with pytest.raises(ValueError, match="must-understand"):
        freeze_native_panel(inputs, preflight, row, cost_sha256="4" * 64)


def test_a_missing_consumed_preflight_field_is_a_refusal_not_a_key_error(joined):
    inputs, preflight, row = joined
    del preflight["operator"]["scheme"]
    with pytest.raises(ValueError, match="missing field"):
        freeze_native_panel(inputs, preflight, row, cost_sha256="4" * 64)


def _receipt_targets(receipt):
    phase = receipt["phases"]["decode"]
    return {"receipt": receipt, "operator": receipt["operator"], "resources": receipt["resources"],
            "phase": phase, "route": phase["route"]}


def test_an_additive_receipt_field_gives_the_same_observation(joined, tmp_path):
    panel, receipt, trace = receipt_fixture(joined, complete=True)
    trace_path = tmp_path / "trace.json"
    write(trace_path, trace)
    path = tmp_path / "receipt.json"
    base_sha = write(path, receipt)
    base = consume_native_receipt(path, expected_sha256=base_sha,
                                  expected_panel=panel, memory_trace_path=trace_path)
    for name, target in _receipt_targets(receipt).items():
        target[f"added_{name}"] = {"schema": "tessera.future.v1"}
    new_sha = write(path, receipt)
    observed = consume_native_receipt(path, expected_sha256=new_sha,
                                      expected_panel=panel, memory_trace_path=trace_path)
    # Same path, so the only receipt-derived difference is the file's digest.
    assert json.loads(json.dumps(observed).replace(new_sha, base_sha)) == json.loads(json.dumps(base))


@pytest.mark.parametrize("where", ["receipt", "operator", "resources", "phase", "route"])
def test_a_must_understand_receipt_field_is_refused(joined, tmp_path, where):
    panel, receipt, trace = receipt_fixture(joined, complete=True)
    target = _receipt_targets(receipt)[where]
    target["new_axis"] = 1
    target[MU] = ["new_axis"]
    path, trace_path = tmp_path / "receipt.json", tmp_path / "trace.json"
    write(trace_path, trace)
    with pytest.raises(ValueError, match="must-understand"):
        consume_native_receipt(path, expected_sha256=write(path, receipt),
                               expected_panel=panel, memory_trace_path=trace_path)


def test_a_missing_consumed_receipt_field_is_a_refusal_not_a_key_error(joined, tmp_path):
    panel, receipt, _ = receipt_fixture(joined)
    del receipt["resources"]["resident_bytes"]
    path = tmp_path / "receipt.json"
    with pytest.raises(ValueError, match="missing field"):
        consume_native_receipt(path, expected_sha256=write(path, receipt), expected_panel=panel)


def test_native_platform_refuses_when_cuda_is_unavailable(monkeypatch):
    from prismaquant.native_operator_panel import native_platform

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability",
                        lambda *_: pytest.fail("queried a device after CUDA was unavailable"))
    with pytest.raises(ValueError, match="native panel: no CUDA device"):
        native_platform()


# --- Moved from tests/test_native_dense_tp_freeze.py (#6031). ---
# CPU contract fixtures for Tessera #639; no native timing or GPU evidence.

def tp2_inputs(joined, axis, rank):
    inputs, preflight, row = copy.deepcopy(joined)
    inputs['execution'] = {**EXECUTION, 'tensor_parallel': 2, 'tensor_parallel_cut_axis': axis}
    inputs['distributed'] = {'world_size': 2, 'rank': rank,
                             'init_method': 'tcp://fixture:29517', 'timeout_seconds': 120}
    full_shape = [8, 4] if axis == 'output' else [4, 8]
    inputs['wire']['record']['identity'] = {'source': {'shape': full_shape}}
    preflight['operator']['wire_record_sha256'] = joint_identity_sha256(inputs['wire']['record'])
    preflight['operator']['scheme'] = {'rows': full_shape[0], 'columns': full_shape[1],
                                      'roles': [['weight', full_shape[0]]]}
    preflight['scheme_sha256'] = joint_identity_sha256(preflight['operator']['scheme'])
    preflight['runtime'].update(execution=copy.deepcopy(inputs['execution']),
                                 distributed=copy.deepcopy(inputs['distributed']),
                                 gpu={'uuid': f'CPU-FIXTURE-RANK-{rank}'})
    preflight['runtime_sha256'] = joint_identity_sha256(preflight['runtime'])
    return inputs, preflight, row


def freeze(parts, kind):
    inputs, preflight, row = parts
    if kind == 'joint':
        return freeze_native_panel(*parts, cost_sha256='4' * 64)
    return freeze_execution_panel(inputs, preflight,
        source_sha256=row['probe_identity']['source_model']['content_sha256'])


@pytest.mark.parametrize('axis', ['input', 'output'])
@pytest.mark.parametrize('rank', [0, 1])
@pytest.mark.parametrize('kind', ['joint', 'execution'])
def test_tp2_panel_freezes_independent_world_cut_and_rank(joined, axis, rank, kind):
    parts = tp2_inputs(joined, axis, rank)
    before = copy.deepcopy(parts)
    panel = freeze(parts, kind)
    assert panel['execution'] == parts[0]['execution']
    assert panel['runtime']['distributed'] == parts[0]['distributed']
    assert panel['runtime']['gpu']['uuid'] == f'CPU-FIXTURE-RANK-{rank}'
    assert panel['shape'] == [4, 4]  # rank-local, wire retains full shape
    assert panel['wire'] == parts[0]['wire']
    assert parts == before
    assert execution_panel_from_joint(freeze(parts, 'joint')) == freeze(parts, 'execution')


@pytest.mark.parametrize('mutation', [
    lambda i, p: i.pop('execution'),
    lambda i, p: i.pop('distributed'),
    lambda i, p: i['execution'].update(tensor_parallel=True),
    lambda i, p: i['execution'].update(tensor_parallel=3),
    lambda i, p: i['execution'].update(tensor_parallel=2.0),
    lambda i, p: i['execution'].update(tensor_parallel_cut_axis='guess'),
    lambda i, p: i['execution'].update(bias=True),
    lambda i, p: i['execution'].update(unexpected='field'),
    lambda i, p: i['distributed'].update(rank=True),
    lambda i, p: i['distributed'].update(rank=2),
    lambda i, p: i['distributed'].update(world_size=1),
    lambda i, p: i['distributed'].update(timeout_seconds=0),
    lambda i, p: i['distributed'].update(init_method='file:///tmp/rendezvous'),
    lambda i, p: p['runtime']['distributed'].update(rank=1),
    lambda i, p: p['runtime']['execution'].update(tensor_parallel_cut_axis='input'),
    lambda i, p: i.update(shape=[8, 4]),
    lambda i, p: i['wire']['record']['identity']['source'].update(shape=[4, 4]),
    lambda i, p: p['operator']['scheme'].update(rows=4),
    lambda i, p: i['phases']['prefill']['reference_output'].update(shape=[1, 8]),
])
@pytest.mark.parametrize('kind', ['joint', 'execution'])
def test_tp2_freezer_refuses_bad_or_unbound_coordinates(joined, mutation, kind):
    parts = tp2_inputs(joined, 'output', 0)
    mutation(parts[0], parts[1])
    # Rehash producer facts so the semantic binding, not a stale digest, refuses.
    parts[1]['runtime_sha256'] = joint_identity_sha256(parts[1]['runtime'])
    parts[1]['scheme_sha256'] = joint_identity_sha256(parts[1]['operator']['scheme'])
    parts[1]['operator']['wire_record_sha256'] = joint_identity_sha256(parts[0]['wire']['record'])
    with pytest.raises(ValueError):
        freeze(parts, kind)


def test_explicit_tp1_preserves_legacy_panel(joined):
    original = freeze(joined, 'joint')
    parts = copy.deepcopy(joined)
    parts[0]['execution'] = dict(EXECUTION)
    assert freeze(parts, 'joint') == original
    assert freeze(parts, 'execution') == execution_panel_from_joint(original)


# --- Moved from tests/test_native_panel_schedule_summary_audit.py (#6031). ---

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


# --- Moved from tests/test_native_qdq_exact_gate.py (#6031). ---
# The activation gate has no tolerance, and the GEMM bound has a derivation.
#
# Measured 2026-09-13 on ``TESSERA_E2M1_K2_R896`` (issue #567): ``o_proj`` prefill
# 0.095703125, ``v_proj`` prefill 0.1435546875, ``v_proj`` decode 0.0078125.  The
# first two failed and the third PASSED, and the only thing between them was a
# constant that was a CLI default.  All three are code flips.

MEASURED = {"o_proj_prefill": 0.095703125, "v_proj_prefill": 0.1435546875,
            "v_proj_decode": 0.0078125}


def _error(max_abs, numerics):
    return {"status": "passed", "finite": True, "max_normalized_error": 0.5,
            "max_abs_error": max_abs, **numerics}


def test_the_activation_gate_admits_exact_agreement_only():
    numerics = {"atol": 0.25, "rtol": 0.0}
    validate_native_numerics(_error(0.0, numerics), numerics,
                             phase="prefill", kind="qdq_numerics", exact=True)


@pytest.mark.parametrize("label", sorted(MEASURED))
def test_every_measured_fp4_divergence_is_refused(label):
    """Including the one that passed."""
    numerics = {"atol": 0.25, "rtol": 0.0}
    with pytest.raises(ValueError, match="E2M1 code flipped"):
        validate_native_numerics(_error(MEASURED[label], numerics), numerics,
                                 phase="prefill", kind="qdq_numerics", exact=True)


def test_the_gemm_gate_keeps_its_tolerance():
    numerics = {"atol": 0.25, "rtol": 0.0}
    validate_native_numerics(_error(0.1, numerics), numerics,
                             phase="prefill", kind="numerics")


def test_an_absent_absolute_error_cannot_satisfy_the_exact_gate():
    numerics = {"atol": 0.25, "rtol": 0.0}
    with pytest.raises(ValueError):
        validate_native_numerics(
            {"status": "passed", "finite": True, "max_normalized_error": 0.0,
             "max_abs_error": None, **numerics},
            numerics, phase="decode", kind="qdq_numerics", exact=True)


def test_the_derived_bound_is_the_dtypes_and_the_operands():
    numerics, derivation = derive_gemm_numerics(8.0, k=1024)
    coefficient = 4.0 * 2.0 ** -8 + 2.0 * 1024 * 2.0 ** -24
    assert numerics == {"atol": coefficient * 8.0, "rtol": 0.0}
    assert derivation["coefficient"] == coefficient
    assert derivation["k"] == 1024
    assert derivation["scope"] == "gemm_output_only"


def test_the_derived_bound_moves_with_the_operands_not_with_a_default():
    small, _ = derive_gemm_numerics(1.0, k=64)
    large, _ = derive_gemm_numerics(100.0, k=64)
    assert large["atol"] == pytest.approx(100.0 * small["atol"])


def test_a_zero_operand_magnitude_bounds_at_zero():
    numerics, _ = derive_gemm_numerics(0.0, k=16)
    assert numerics == {"atol": 0.0, "rtol": 0.0}


def test_the_contraction_length_is_required():
    with pytest.raises(ValueError, match="contraction length"):
        derive_gemm_numerics(1.0, k=0)


def test_a_panel_that_priced_an_activation_carries_what_attested_it():
    stamp = {"schema": "prismaquant.activation_quantizer_attestation.v1"}
    require_panel_activation_attestation({"activation_quantizer_attestation": stamp}, True)
    with pytest.raises(ValueError, match="carries no attestation"):
        require_panel_activation_attestation({"activation_quantizer_attestation": None}, True)
    with pytest.raises(ValueError, match="carries no attestation"):
        require_panel_activation_attestation({}, True)


def test_a_panel_that_priced_nothing_must_not_carry_one():
    require_panel_activation_attestation({"activation_quantizer_attestation": None}, False)
    with pytest.raises(ValueError, match="disagree about what was priced"):
        require_panel_activation_attestation(
            {"activation_quantizer_attestation": {"schema": "x"}}, False)


def test_a_static_contract_with_no_published_table_refuses_at_freeze():
    from prismaquant.tessera_runtime_contract import TesseraContractError

    activation = {"quantizes_input": True, "quantizer": "pq.oracle",
                  "static_contract": {"execution": "e2m1_group16_ue4m3_static"}}
    with pytest.raises(TesseraContractError, match="publishes no quantiser"):
        require_attested_activation_oracle(
            activation, platform="sm_121", table={})


def test_an_attestation_is_addressed_by_platform():
    activation = {"quantizes_input": True, "quantizer": "pq.oracle",
                  "static_contract": {"execution": "e2m1_group16_ue4m3_static"}}
    with pytest.raises(ValueError, match="addressed by platform"):
        require_attested_activation_oracle(activation, platform="", table={})


def test_a_dynamic_scale_quantizer_records_that_it_is_unattested():
    """Named, not hidden.

    fp8's scale is derived from ``x``, so both sides compute the same function
    of the same tensor and every measured cell agreed at exactly 0.0.  That is
    evidence, not attestation, and the stamp says which of the two it is rather
    than leaving it to be inferred from a missing field.
    """
    stamp = require_attested_activation_oracle(
        {"quantizes_input": True, "quantizer": "pq.fp8", "static_contract": None},
        platform="sm_121", table={})
    assert stamp["status"] == "unattested_dynamic_scale"
    assert stamp["attests"] is None


def test_a_format_that_does_not_quantize_attests_nothing():
    assert require_attested_activation_oracle(
        {"quantizes_input": False}, platform="sm_121") is None


def test_the_september_18_qkv_refusals_are_one_code_flips_that_stay_refused():
    """RobTand/prismaquant#717: 3 of 7 TESSERA_E2M1_K2 cells refuse.

    Re-measured 2026-09-18 under the attested image
    (vllm/vllm-openai@sha256:61fc8a89, receipts
    frontier-qwen3-0.6b-20260918-panels/consume-native-receipts.json: 53
    admitted, 3 refused): q/k/v_proj prefill disagree by exactly 0.015625 --
    one E2M1 code at the block scale -- while o/gate/up/down_proj are
    bit-exact. The executing image is refuted as the variable, so the gate
    must keep refusing the flip rather than absorb it into a tolerance.
    """
    numerics = {"atol": 0.25, "rtol": 0.0}
    for unit in ("q_proj", "k_proj", "v_proj"):
        with pytest.raises(ValueError, match="E2M1 code flipped"):
            validate_native_numerics(_error(0.015625, numerics), numerics,
                                     phase="prefill", kind="qdq_numerics", exact=True)
    for unit in ("o_proj", "gate_proj", "up_proj", "down_proj"):
        validate_native_numerics(_error(0.0, numerics), numerics,
                                 phase="prefill", kind="qdq_numerics", exact=True)
