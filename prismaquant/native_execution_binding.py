"""Freeze dense execution inputs before final joint-cost coordinates exist.

The schema registry in native_panel_kind owns receipt projection and late binding.
"""
from __future__ import annotations

import copy
from prismaquant.joint_aura_rows import joint_identity_sha256

from .native_execution_contract import (
    INPUT_SCHEMA, PHASES, require_native_execution, require_panel_digest,
    require_panel_match, require_reference_quantizer,
)
from .native_panel_binding import DENSE_EXECUTION_PANEL_SCHEMA as RAW_PANEL_SCHEMA


def freeze_execution_panel(inputs, preflight, *, source_sha256):
    require_panel_digest(source_sha256, 'source model')
    if inputs.get('schema') != INPUT_SCHEMA:
        raise ValueError('execution panel needs independently prepared PWC inputs')
    if (preflight.get('schema') != 'tessera.native_dense_preflight.v1'
            or preflight.get('status') != 'untimed_preparation'):
        raise ValueError('execution panel needs untimed native preflight')
    reference=require_reference_quantizer(inputs,inputs['activation'])
    operator = preflight['operator']
    for key in ('source_weight', 'rendered_weight'):
        require_panel_match(operator[key], inputs[key], key)
    require_panel_match(operator['input_global_scale'], inputs['activation']['input_global_scale'], 'input scale')
    require_panel_match(operator['clip_enabled'], False, 'native clip')
    require_panel_match(operator['wire_sha256'], inputs['wire']['blob_sha256'], 'wire bytes')
    require_panel_match(operator['wire_record_sha256'], joint_identity_sha256(inputs['wire']['record']), 'wire record')
    require_panel_match(preflight['runtime_sha256'], joint_identity_sha256(preflight['runtime']), 'runtime digest')
    require_panel_match(preflight['native_tensors_sha256'], joint_identity_sha256(operator['native_tensors']), 'native tensors')
    require_panel_match(preflight['scheme_sha256'], joint_identity_sha256(operator['scheme']), 'native scheme')
    execution = require_native_execution(inputs, preflight)
    require_panel_match(preflight['runtime']['image'], inputs['runtime_image'], 'runtime image')
    route = operator['declared_route']
    require_panel_match(route['contract'], operator['activation_contract'], 'activation route')
    identity = {'qname': inputs['unit'], 'format': inputs['format'],
                **{key: inputs[key] for key in ('source_weight','rendered_weight','activation')}}
    return copy.deepcopy({
        'schema': RAW_PANEL_SCHEMA, **({'reference_served_quantizer':reference} if reference is not None else {}), 'unit': inputs['unit'], 'format': inputs['format'],
        'shape': inputs['shape'], 'source_sha256': source_sha256,
        'calibration_sha256': inputs['calibration']['calibration_sha256'],
        'operator_identity': identity, 'operator_identity_sha256': joint_identity_sha256(identity),
        'wire': inputs['wire'], 'execution': execution, 'runtime': preflight['runtime'],
        'native_tensors_sha256': preflight['native_tensors_sha256'],
        'scheme_sha256': preflight['scheme_sha256'], 'numerics': inputs['numerics'],
        'numerics_derivation': inputs['numerics_derivation'],
        'activation_quantizer_attestation': inputs['activation_quantizer_attestation'],
        'phases': {phase: {**inputs['phases'][phase], 'expected_route': route} for phase in PHASES}})
