"""Packed decisions use the same source receipts and scope gates as a census."""
import hashlib
import json
import struct
from types import SimpleNamespace

import pytest

from prismaquant import tessera_campaign_table as campaign_table
from prismaquant import tessera_export_lane as export
from prismaquant import tessera_expert_projection as tep
from prismaquant import nvfp4_activation_contract as nac
from prismaquant.model_profiles.lfm2_moe import Lfm2MoeProfile
from prismaquant.tessera_formats import parse_tessera_format_name
from prismaquant.tessera_serving_scope import ServingTarget

STACK = "model.layers.2.feed_forward.experts"
ROUTER = "model.layers.2.feed_forward.gate"
DENSE = "model.layers.0.self_attn.out_proj"
FAMILY = "TESSERA_E4M3_K1"
FMT = f"{FAMILY}_R1024"
SHARD = "model.safetensors"
N = 64
ROLES = (("w1", "gate_proj", "w13"), ("w3", "up_proj", "w13"), ("w2", "down_proj", "w2"))
UNITS = tuple(f"{STACK}.{expert}.{role}" for expert in range(2) for role, _, _ in ROLES)
TARGET = ServingTarget("sm_121", "example/runtime@sha256:" + "a" * 64, "eager", "resident")


def _context(structure):
    return {**TARGET.as_dict(), "structure": structure}


@pytest.fixture(scope="module")
def export_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("packed-export")
    model = root / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "lfm2_moe", "architectures": ["Lfm2MoeForCausalLM"], "num_experts": 2,
    }))
    header = json.dumps({
        f"{name}.weight": {"dtype": "BF16", "shape": [N, N],
                           "data_offsets": [i * N * N * 2, (i + 1) * N * N * 2]}
        for i, name in enumerate((DENSE, ROUTER, *UNITS))
    }).encode()
    (model / SHARD).write_bytes(struct.pack("<Q", len(header)) + header)
    contract = root / "contract.json"
    contract.write_text(json.dumps({
        "formats": [{"family": FAMILY, "kind": "tessera_wire", "name_pattern": FAMILY + "_R{k}",
                     "reader_rate_range_q256": [256, 2048],
                     "residency_modes": ["resident", "streamed"]}],
        "lane_eligibility": {
            "schema": "tessera.lane-eligibility.v5", "platforms": {"sm_121": {}},
            "regimes": ["decode", "batch"], "structures": ["dense", "routed_moe"],
            "cells": [{
                "id": f"{structure}_{regime}", "platform": "sm_121", "family": FAMILY,
                "structure": structure, "regime": regime, "rungs_q256": [1024],
                "activation_contract": "fp8_per_token_dynamic",
                "route_status": "backed_with_serve_flag", "qualification": "device_qualified",
                "requires_plugin": "tessera", "predicates": [],
                "requires_serve_flags": ["TESSERA_SERVE_MODE=resident"],
                "executes": [{"symbol": "torch.bmm", "decoder": "torch_window"}],
                "runtime": {"image": TARGET.runtime_image, "execution_modes": ["eager"]},
            } for structure in ("dense", "routed_moe") for regime in ("decode", "batch")],
        },
    }))
    layout = tep.SOURCE_LAYOUT_UNPACKED
    producer_units = []
    for expert in range(2):
        for role, projection, group in ROLES:
            name = f"{STACK}.{expert}.{role}"
            producer_units.append({
                "tensor": f"{name}.weight", "wire": f"{name}.wire", "source_tensor": f"{name}.weight",
                "source_layout": layout, "source_slice": {"expert": expert, "selector": "whole", "transpose": False},
                "expert": expert, "projection": projection, "group": group, "rows": N, "cols": N,
            })
    producer = {
        "schema": tep.PROJECTION_SCHEMA,
        "stacks": {STACK: {"source_layout": layout, "grid": "E4M3", "q256": 1024,
                           "experts": 2, "units": producer_units}},
        "source": {"config_sha256": "c" * 64, "auxiliary_sha256": {}, "files": {SHARD: "f" * 64},
                   "tensors": {f"{name}.weight": SHARD for name in UNITS}},
    }
    bound = tep.bind_expert_projection(producer, declared={STACK: dict.fromkeys(UNITS, (N, N))})
    carried = tep.carried_projection(
        producer, bound, request=tep.stack_plan_request({STACK: ("E4M3", 1024)}), tool="t")
    family, rate = parse_tessera_format_name(FMT)
    grid = family.payload_grid().name
    receipts, blobs = {}, {}
    for name, unit in carried["stacks"][STACK].items():
        blob = hashlib.sha256(f"{name}:{FMT}".encode()).digest() * 4
        filename = name.replace(".", "__") + f"__{FMT}.tessera"
        blobs[filename] = blob
        receipts[name] = {
            "file": filename, "blob_sha256": hashlib.sha256(blob).hexdigest(), "blob_bytes": len(blob),
            "identity": {"schema": "tessera.cached_unit_inputs.v1", "unit": name,
                         "recipe": {"grid": grid, "q256": int(rate)},
                         "projection": {key: unit[key] for key in tep.UNIT_IDENTITY_KEYS}},
        }
    payload = {
        name: {"data_type": "tessera", "bits": 4, "tessera_format": FMT}
        for name in (DENSE, *UNITS)
    }
    payload[ROUTER] = "BF16"
    payload["__prismaquant__"] = {
        "tessera_serving_scope": {
            "target": TARGET.as_dict(),
            "by_unit": {DENSE: _context("dense"), **{name: _context("routed_moe") for name in UNITS}},
        },
        "tessera_hessian": {
            "supplied": False, "identity_schema": "modern", "text_sha": "b" * 64, "token_count": 4096,
            "kwarg": ["ldl", "refit_metric"], "text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64,
            "fit_tokens": 4096, "stamped_rows": 7, "legacy_rows": 0, "unstamped_rows": 0,
        },
        tep.POPULATION_KEY: {
            "schema": tep.POPULATION_SCHEMA, "layer_stride": 1,
            "enumerated": {"dense": [DENSE], "routed_experts": UNITS},
            "unpriced": {"dense": {}, "routed_experts": {}},
            "priced": {"dense": [DENSE], "routed_experts": UNITS, "stacks": [STACK],
                       "packed_parameters": {f"{STACK}.gate_up_proj": [2, 2 * N, N],
                                             f"{STACK}.down_proj": [2, N, N]}},
            "omitted": {"dense_outside_layer_stride": [], "packed_outside_layer_stride": {},
                        "pinned": [ROUTER]},
            "counts": {"dense_priced": 1, "routed_experts_priced": 6, "dense_omitted": 0,
                       "packed_omitted": 0, "pinned": 1},
        },
        tep.PROJECTION_KEY: carried,
        tep.EXPERT_WIRES_KEY: receipts,
        tep.STACK_FORMATS_KEY: {STACK: FMT},
    }
    for path in (model / "config.json", model / SHARD, contract):
        path.chmod(0o444)
    expanded = json.dumps(payload)
    parameters = tuple(_pack_payload(payload, wire_dir=root))
    return model, contract, expanded, json.dumps(payload), parameters, tuple(blobs.items())


@pytest.fixture
def case(tmp_path, monkeypatch, export_inputs):
    model, contract, expanded, packed, parameters, blobs = export_inputs
    monkeypatch.setattr(export, "packaged_contract_path", lambda: contract)
    wire_dir = tmp_path / "wire"
    wire_dir.mkdir()
    for filename, blob in blobs:
        (wire_dir / filename).write_bytes(blob)
    result = SimpleNamespace(model=model, assignment=tmp_path / "layer_config.json",
                             wire_dir=wire_dir, expanded=expanded, parameters=parameters)
    _load_payload(result, packed)
    return result


def _load_payload(case, template):
    case.payload = json.loads(template)
    _meta(case)[tep.WIRE_DIR_KEY] = str(case.wire_dir)
    case.receipts = _meta(case)[tep.EXPERT_WIRES_KEY]
    _save(case)


def _save(case):
    case.assignment.write_text(json.dumps(case.payload))


def _meta(case):
    return case.payload["__prismaquant__"]


def _scope(case):
    return export.require_assignment_scope(case.model, case.assignment, target=TARGET)


def _pack(case):
    parameters = _pack_payload(case.payload, wire_dir=case.wire_dir, receipts=case.receipts)
    _save(case)
    return parameters


def _pack_payload(payload, *, wire_dir, receipts=None):
    meta = payload["__prismaquant__"]
    if receipts is None:
        receipts = meta[tep.EXPERT_WIRES_KEY]
    profile = Lfm2MoeProfile()
    parameters = {f'{STACK}.gate_up_proj': (2, 2*N, N),
                  f'{STACK}.down_proj': (2, N, N)}
    samples = {}
    for name in parameters:
        stats = dict(h_trace=2.0, h_trace_per_expert=[1.0, 1.0], num_experts=2,
                     _packed_param=name.rsplit('.', 1)[1], _packed_experts_module=STACK)
        samples[name] = campaign_table.stack_sample_from_probe(name, stats, profile,
            sampled_experts=[0, 1], inclusion_prob={0: 1.0, 1: 1.0}, seed=0)
    costs = {name: {FMT: {'output_mse': 1e-4}} for name in [DENSE, *parameters]}
    population = campaign_table.campaign_population_block(
        dense_targets=[DENSE], expert_targets=UNITS, dense_all=[DENSE], pinned=[],
        population=campaign_table.ExpertPopulation(members=(),
            declared={STACK: dict.fromkeys(UNITS, (N, N))},
            packed_in_scope=parameters, omitted_outside_layer_stride={}),
        layer_stride=1, costs=costs, menus={n: [FMT] for n in costs},
        stack_samples=samples, profile=profile)
    source = dict(costs=costs,
        provenance={tep.POPULATION_KEY: population, tep.PROJECTION_KEY: meta[tep.PROJECTION_KEY],
                    'wire_dir': str(wire_dir)},
        tessera_expert_wires={n: {FMT: receipt} for n, receipt in receipts.items()})
    assignment = {n: FMT for n in costs}
    meta.update(tep.allocation_expert_projection_block(source, assignment))
    scopes = meta['tessera_serving_scope']['by_unit']
    for name in UNITS:
        del payload[name]
        del scopes[name]
    for name in parameters:
        payload[name] = {'data_type': 'tessera', 'bits': 4, 'tessera_format': FMT}
        scopes[name] = _context('routed_moe')
    return parameters


def test_packed_census_has_the_same_scope_as_expanded_receipt_backed_assignment(case):
    original = case.assignment.read_bytes()
    _load_payload(case, case.expanded)
    expanded = _scope(case)
    case.assignment.write_bytes(original)
    assert _scope(case) == expanded
    assert case.assignment.read_bytes() == original


def test_packed_scope_refuses_a_missing_unsampled_wire(case):
    name = f'{STACK}.1.w2'
    for decision in _meta(case)[tep.POPULATION_KEY]['stack_decisions'].values():
        decision['sampled_members'] = [n for n in decision['members'] if '.0.' in n]
    del _meta(case)[tep.EXPERT_WIRES_KEY][name]
    _save(case)
    with pytest.raises(export.TesseraExportLaneError, match=r'1\.w2: selected .*no priced wire'):
        _scope(case)


def test_packed_scope_refuses_wire_bytes_that_do_not_match_the_receipt(case):
    record = case.receipts[f'{STACK}.1.w2']
    (case.wire_dir/record['file']).write_bytes(b'wrong bytes')
    with pytest.raises(export.TesseraExportLaneError, match='does not match its receipt'):
        _scope(case)


def test_packed_scope_refuses_missing_source_ownership(case):
    decision = _meta(case)[tep.POPULATION_KEY]['stack_decisions'][f'{STACK}.down_proj']
    decision['members'].remove(f'{STACK}.1.w2')
    decision['sampled_members'].remove(f'{STACK}.1.w2')
    _save(case)
    with pytest.raises(export.TesseraExportLaneError, match='not in the assignment|partial stack'):
        _scope(case)


def test_packed_scope_refuses_conflicting_explicit_source_assignment(case):
    case.payload[f'{STACK}.1.w2'] = 'BF16'
    _save(case)
    with pytest.raises(export.TesseraExportLaneError, match='source assignment disagrees'):
        _scope(case)


def test_packed_scope_refuses_conflicting_source_context(case):
    _meta(case)['tessera_serving_scope']['by_unit'][f'{STACK}.1.w2'] = _context('dense')
    _save(case)
    with pytest.raises(export.TesseraExportLaneError, match='context disagrees'):
        _scope(case)


def test_packed_static_route_still_requires_its_priced_scales(case):
    for name in case.parameters:
        case.payload[name]['tessera_format'] = 'TESSERA_E2M1_K2_R896'
    _save(case)
    with pytest.raises(export.TesseraExportLaneError, match='static activation contract.*no --input-scales'):
        export.require_priced_export_inputs(case.assignment)


@pytest.mark.parametrize('defect', [None, 'missing', 'mismatch'])
def test_packed_static_scales_bind_each_source_member(case, tmp_path, defect):
    import torch
    from safetensors.torch import save_file
    for name in case.parameters:
        case.payload[name]['tessera_format'] = 'TESSERA_E2M1_K2_R896'
    values = {name: float(i + 1) for i, name in enumerate(sorted(UNITS))}
    _meta(case)['tessera_activation_static_scales'] = {
        'schema': export.PRICED_STATIC_SCALES_SCHEMA, 'units': values,
        'input_global_scale_policy': nac.LEGACY_INPUT_GLOBAL_SCALE_POLICY,
        # This selection is per-expert and per-unit by construction (#624); the
        # export gate refuses a routed allocation whose semantics are unstated,
        # so declare them here as the producer does.
        'activation_scale_grouping': {
            'schema': nac.ROUTED_EXECUTED_SCALE_GROUPING_SCHEMA,
            'grouping': nac.ACTIVATION_SCALE_GROUPING_PER_UNIT}}
    _save(case)
    tensors = {name + '.input_global_scale': torch.tensor(value)
               for name, value in values.items()}
    key = sorted(tensors)[-1]
    if defect == 'missing':
        del tensors[key]
    elif defect == 'mismatch':
        tensors[key] = tensors[key] + 1
    scales = tmp_path / 'scales.safetensors'
    # The label the campaign's writer puts on its own file; the gate binds it
    # to the allocation's declared policy (#624).
    save_file(tensors, str(scales), metadata={
        nac.INPUT_GLOBAL_SCALE_POLICY_METADATA_KEY:
            nac.LEGACY_INPUT_GLOBAL_SCALE_POLICY})
    if defect:
        with pytest.raises(export.TesseraExportLaneError, match='carries no input_global_scale|but the allocation priced'):
            export.require_priced_export_inputs(case.assignment, input_scales_path=scales)
    else:
        report = export.require_priced_export_inputs(case.assignment, input_scales_path=scales)
        assert report['input_scales_bound_units'] == len(values)
        assert report['input_global_scales'] == {n + '.input_global_scale': v for n, v in values.items()}
