"""Validate the control inputs shared by Stage A and original source admission."""
from __future__ import annotations

import math
import re

from .original_source_coordinates import _GIT_OBJECT_ID, _contract, _exact, _require, _same, _snapshot


ORIGINAL_AUTHORITY_SCHEMA = 'prismaquant.original_source_authority.v1'
ORIGINAL_AUTHORITY_SCOPE = 'original_text_source_diagnostic_and_first_sequence_routed_capture'
ORIGINAL_AUTHORITY_KEYS = frozenset({
    'schema', 'scope', 'publisher', 'producer', 'source_paths', 'readset', 'runtime',
    'qualification', 'root_admission', 'calibration', 'source_model_identity',
    'source_execution', 'session', 'resources',
})
ORIGINAL_STATIC_AUTHORITY_KEYS = ORIGINAL_AUTHORITY_KEYS - {'session', 'root_admission'}
ORIGINAL_RESOURCE_KEYS = frozenset({
    'schema', 'cpu_bytes', 'material_bytes', 'source_cache_bytes', 'source_prefetch',
    'copy_bytes', 'gpu_bytes', 'native_bytes', 'serialization_bytes', 'artifact_bytes',
    'deadline_seconds', 'stall_seconds', 'host_floor_bytes', 'margin_bytes', 'claim_demand',
})
ORIGINAL_PREPARATION_KEYS = frozenset({
    'schema', 'scope', 'static_authority_sha256', 'implementation_sha256',
    'source_model_identity', 'source_execution', 'calibration', 'resources', 'head_source',
})


def _binding(value, label):
    _exact(value, {'path', 'sha256'}, label)
    _contract.absolute_posix_path(value['path'], where=f'{label} path')
    _contract.sha256(value['sha256'], where=f'{label} SHA256')
    return value


def _session(value):
    _exact(value, {'generation', 'run_identity_sha256'}, 'original source session')
    _contract.string(value['generation'], where='original session generation',
                     pattern=re.compile('[0-9a-f]{32}\\Z'))
    _contract.sha256(value['run_identity_sha256'], where='original session run identity')
    return value


def _source_execution(value):
    from .joint_aura import (
        SOURCE_EXECUTION_KEYS, SOURCE_EXECUTION_SCHEMA, _source_execution_selectors,
    )

    _exact(value, SOURCE_EXECUTION_KEYS, 'original source execution')
    _same(value['schema'], SOURCE_EXECUTION_SCHEMA, 'original execution schema')
    modules = _contract.mapping(value['modules'], where='original execution modules')
    _require(bool(modules), 'original execution has no resolved selectors')
    for name, selectors in modules.items():
        _require(type(name) is str and _source_execution_selectors(selectors),
                 'invalid original execution selector')
        for key, selector in selectors.items():
            _require(selector is None or (type(selector) is str and selector) or
                     (isinstance(selector, dict) and selector and all(
                         type(k) is str and (v is None or type(v) is str and v)
                         for k, v in selector.items())),
                     f'original execution {name}.{key} needs resolved selector values')
    return value


def _full_calibration(value, *, shape=(512, 512)):
    """Keep the original draw pinned; only Fisher explicitly passes shape=None."""
    _exact(value, {'schema', 'artifact_sha256', 'calibration_sha256', 'shape', 'dtype',
                   'provenance'}, 'original full calibration')
    _same(value['schema'], 'prismaquant.calibration_input.v1', 'full calibration schema')
    _require(isinstance(value["shape"], list) and len(value["shape"]) == 2
             and all(type(dim) is int and dim > 0 for dim in value["shape"]),
             "full calibration shape must retain two positive integer dimensions")
    if shape is not None:
        _same(value["shape"], list(shape), "full calibration shape")
    rows, seqlen = value["shape"]
    _same(value["dtype"], "torch.int64", "full calibration dtype")
    for key in ('artifact_sha256', 'calibration_sha256'):
        _contract.sha256(value[key], where=f'full calibration {key}')
    required = {"fit_ids_sha256", "fit_tokens", "model", "nsamples", "seed",
                "seqlen", "source", "split_role", "text_sha256"}
    provenance = value["provenance"]
    expected_keys = (required, required | {"fit_tokens_min"}) if shape is None else (required | {"fit_tokens_min"},)
    _require(isinstance(provenance, dict) and set(provenance) in expected_keys,
             "full calibration provenance fields differ")
    for key, expected in (("nsamples", rows), ("seqlen", seqlen), ("fit_tokens", rows * seqlen)):
        _require(type(provenance.get(key)) is int and provenance[key] == expected,
                 f"full calibration provenance {key} differs from the actual tensor shape")
    for key in ('fit_ids_sha256', 'text_sha256'):
        _contract.sha256(provenance.get(key), where=f'full calibration provenance {key}')
    if "fit_tokens_min" in provenance:
        _contract.integer(provenance["fit_tokens_min"], where="full calibration minimum fit tokens", minimum=1)
    _contract.integer(provenance['seed'], where='full calibration draw seed', minimum=0)
    for key in ('model', 'source', 'split_role'):
        _contract.string(provenance[key], where=f'full calibration provenance {key}')
    # Tokenizer bytes are in the independently bound complete producer's
    # auxiliary roster. The actual retained draw has no tokenizer field;
    # inventing one would restamp its immutable provenance/artifact identity.
    return value


def _resources(value):
    _exact(value, ORIGINAL_RESOURCE_KEYS, 'original source resources')
    _same(value['schema'], 'prismaquant.original_source_resources.v1', 'original resource schema')
    for key in ORIGINAL_RESOURCE_KEYS - {'schema', 'source_prefetch', 'claim_demand',
                                         'deadline_seconds', 'stall_seconds'}:
        _contract.integer(value[key], where=f'original resource {key}',
                          minimum=0 if key in {'gpu_bytes', 'native_bytes', 'margin_bytes'} else 1)
    for key in ('deadline_seconds', 'stall_seconds'):
        _require(type(value[key]) in (int, float) and math.isfinite(value[key]) and value[key] > 0,
                 f'original resources require finite positive {key}')
    from .stage_inputs import source_prefetch

    prefetch = source_prefetch(value)
    _require((prefetch['max_cache_slots'], prefetch['prefetch_lookahead'],
              prefetch['prefetch_workers']) == (2, 1, 1), 'original source prefetch differs from 2/1/1')
    from .flux_jobs import FluxResources
    FluxResources(**value['claim_demand'])
    _require(value['material_bytes'] <= value['cpu_bytes'] and
             value['serialization_bytes'] <= value['cpu_bytes'], 'original sub-envelope exceeds CPU bound')
    return value


def normalize_original_source_static_authority(document):
    """Pure canonical projection for issuance, not a source admission object."""
    from .streamed_model_identity import validate_streamed_model_identity

    _exact(document, ORIGINAL_STATIC_AUTHORITY_KEYS, 'original static authority')
    _same(document['schema'], ORIGINAL_AUTHORITY_SCHEMA, 'original static authority schema')
    _same(document['scope'], ORIGINAL_AUTHORITY_SCOPE, 'original static authority scope')
    publisher = _exact(document['publisher'], {'id', 'revision', 'input'}, 'original static publisher')
    _contract.string(publisher['id'], where='original static publisher ID')
    _contract.string(publisher['revision'], where='original static publisher revision', pattern=_GIT_OBJECT_ID)
    _binding(publisher['input'], 'original static publisher input')
    for key in ('producer', 'source_paths', 'readset', 'runtime', 'resources'):
        _binding(document[key], f'original static {key}')
    if document['qualification'] is not None:
        _binding(document['qualification'], 'original static qualification')
    _full_calibration(document['calibration'])
    validate_streamed_model_identity(document['source_model_identity'], where='original static authority')
    _source_execution(document['source_execution'])
    return _snapshot(document)


def normalize_original_diagnostic_preparation(document):
    from .streamed_model_identity import validate_streamed_model_identity

    _exact(document, ORIGINAL_PREPARATION_KEYS, 'original diagnostic preparation')
    _same(document['schema'], 'prismaquant.original_diagnostic_preparation.v1', 'original preparation schema')
    _same(document['scope'], 'render_free_original_source_context', 'original preparation scope')
    for key in ('static_authority_sha256', 'implementation_sha256'):
        _contract.sha256(document[key], where=f'original preparation {key}')
    validate_streamed_model_identity(document['source_model_identity'], where='original preparation')
    _source_execution(document['source_execution'])
    _full_calibration(document['calibration'])
    _binding(document['resources'], 'original preparation resource envelope')
    head = _exact(document['head_source'], {'tensors'}, 'original prepared head source')['tensors']
    _require(isinstance(head, list) and head and all(type(name) is str and name for name in head)
             and len(set(head)) == len(head), 'original prepared head tensor roster malformed')
    return _snapshot(document)


def normalize_original_diagnostic_execution(document):
    """The existing Stage-A execution fields with an explicit render-free scope."""
    from .streamed_boundary_artifacts import check_boundary_storage, LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA

    _exact(document, {'schema', 'n_calib_samples', 'calib_seqlen', 'n_probes', 'seed_base',
        'probe_microbatch', 'token_scope', 'temperature', 'boundary_storage', 'stride',
        'chain_batch_size', 'chain_probe_fusion'}, 'original diagnostic execution')
    _same(document['schema'], 'prismaquant.original_diagnostic_execution.v1', 'original execution spec schema')
    for key, expected in (('n_calib_samples', 512), ('calib_seqlen', 512), ('n_probes', 1),
                          ('seed_base', 7000), ('probe_microbatch', 1), ('chain_batch_size', 1)):
        _require(type(document[key]) is int and document[key] == expected,
                 f'original execution {key} differs')
    _same(document['token_scope'], 'all', 'original execution token scope')
    _require(type(document['temperature']) in (int, float) and document['temperature'] == 1,
             'original execution temperature differs')
    _require(document['chain_probe_fusion'] is False, 'original execution cannot inherit fused chain scope')
    _contract.integer(document['stride'], where='original execution stride', minimum=1)
    policy = check_boundary_storage(document['boundary_storage'])
    _require(isinstance(policy, dict) and policy['schema'] == LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA,
             'original execution requires the existing layer-major exact boundary owner')
    _contract.absolute_posix_path(policy['directory'], where='original exact boundary directory')
    return _snapshot(document)
