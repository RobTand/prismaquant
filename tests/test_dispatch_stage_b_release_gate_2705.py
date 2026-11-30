"""Stage B rows retain their cotangent and spill byte ceilings."""
import hashlib
import json

from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from prismaquant.joint_adjoint_slices import checkpoint_seal_sha256, stage_a_slice, write_adjoint_slice
from stage_a_spool_spec import stage_a_plan
from tools import dispatch_joint_quanta as dispatch


def _write_slice(tmp_path, campaign):
    space = '/mnt/shared/fixture/out/layer-quanta/adjoint'
    directory = f'{space}/exact-boundaries'
    entries = f'{space}/checkpoints/boundary-002/entries'
    session = {'generation': 'fixture-generation', 'run_identity_sha256': 'ab' * 32}

    def row(path):
        return {'name': path.rsplit('/', 1)[-1].removesuffix('.pt'), 'path': path,
                'sha256': hashlib.sha256(path.encode()).hexdigest(), 'file_bytes': 4096}

    checkpoint = {
        'schema': 'prismaquant.joint_adjoint_checkpoint.v1', 'boundary': 2,
        'session': {**session, 'kind': 'adjoint_checkpoint'},
        'activation_entries': [row(f'{entries}/cotangent-{p}-{b}.pt') for p in range(2) for b in range(2)],
        'shared_state_entries': [row(f'{entries}/shared-{b}.pt') for b in range(2)],
    }
    checkpoint['cotangent_sha256'] = checkpoint_seal_sha256(checkpoint)
    assert dispatch.ADJOINT_SCHEMA == 'prismaquant.joint_adjoint_capture.v1'
    receipt = {
        'schema': dispatch.ADJOINT_SCHEMA, 'status': 'complete',
        'run_identity': {'plan_sha256': campaign['plan_sha256'], 'prepared_sha256': campaign['prepared_sha256'],
                         'campaign_scope': campaign['campaign_scope'], 'read_manifest_sha256': '2' * 64,
                         'implementation_sha256': '9' * 64, 'unit_roster_sha256': '8' * 64,
                         'n_probes': 2, 'seed_base': 7, 'calibration_shape': [2, 8], 'calibration_sha256': '7' * 64},
        'stride': {'value': 1, 'source': None, 'boundaries': [3, 2, 1], 'max_chain_layers': 0},
        'boundary_storage': {'session': session, 'policy': {'prefetch_batches': 1}, 'directory': directory},
        'boundary_entries': {'1': [row(f'{directory}/fixture-generation/entries/boundary-{b}-1-at-1.pt')
                                   for b in range(2)]},
        'checkpoints': [checkpoint],
    }
    path = tmp_path / 'adjoint-slices' / 'layer-001.json'
    digest = write_adjoint_slice(path, stage_a_slice(receipt, 1), layer=1)
    return {'checkpoint_boundary': 2, 'chain_layers': [], 'slice_path': str(path), 'slice_sha256': digest}


def test_stage_b_accounting_gate_retains_requirements_and_refuses_native_launch(tmp_path, monkeypatch):
    cotangent, spill = '/home/rob/pb-scratch/cot', '/home/rob/pb-scratch/spill'
    ceilings = {'PRISMAQUANT_STAGE_B_COTANGENT_MAX_BYTES': 32 << 30,
                'PRISMAQUANT_STAGE_B_SPILL_MAX_BYTES': 199_051_640_832}
    env = {'PRISMAQUANT_STAGE_B_COTANGENT_ROOT': cotangent, 'PRISMAQUANT_STAGE_B_SPILL_ROOT': spill,
           **{name: str(value) for name, value in ceilings.items()}}
    spec = tmp_path / 'spec-hostcap32-ram-dev.json'
    spec.write_text(json.dumps({'container': {'image': 'sha256:' + '0' * 64,
                                             'mounts': [{'source': root, 'target': root} for root in (cotangent, spill)]},
                                'env': env}))
    monkeypatch.setattr(dispatch, 'SPEC_PATH', spec)
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps(stage_a_plan(tmp_path, output_root=str(tmp_path / 'campaign-root'))))
    manifest = tmp_path / 'layer-001.data-manifest.json'
    manifest_bytes = b'{"slice": "layer-001"}'
    manifest.write_bytes(manifest_bytes)
    campaign = {'plan_path': str(plan), 'plan_sha256': 'a' * 64, 'prepared_sha256': 'b' * 64,
                'prepared_path': '/fixture/prepare/prepared.json', 'read_manifest_sha256': 'd' * 64,
                'campaign_scope': {'campaign': 'dispatch-fixture', 'layers': [0, 1, 2]},
                'unit_roster_sha256': hashlib.sha256(b'roster\n').hexdigest()}
    record = {
        'schema': 'prismaquant.joint_layer_quanta.v1', 'quantum_id': 'layer-001', 'layer': 1, 'campaign': campaign,
        'read_set': {'manifest_path': str(manifest), 'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest(),
                     'source_phase': {'name': 'layer-1', 'start_bytes': 0, 'end_bytes': 2048}},
        'chunks': [{'name': 'layer-001-chunk-000', 'start_bytes': 0, 'end_bytes': 2048}],
        'windows': [{'window_index': 0, 'names': []}], 'output_space': {'root': 'layer-quanta/layer-001'},
        'adjoint': _write_slice(tmp_path, campaign),
    }
    record['identity_sha256'] = canonical_json_sha256(record, where='fixture layer-quantum record')
    path = tmp_path / 'record.json'
    path.write_text(json.dumps(record))
    argv = dispatch.quantum_argv(record, timeout_s=3600, record_path=path, output_root=tmp_path / 'out')
    variables = argv['env']
    assert {key: int(variables[key]) for key in ceilings} == ceilings
