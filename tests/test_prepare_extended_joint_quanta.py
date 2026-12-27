"""Extended metadata preserves historical layer extents and complete control head."""
import copy
import hashlib
import json
import pickle
from pathlib import Path

import pytest

from prismaquant import native_results
from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from prismaquant.joint_catalog_extension import (
    ADOPTION_SCHEMA, CATALOG_SCHEMA_V2,
    SCHEMA, added_format_recipes, extended_roster,
)
from prismaquant.production_weight_cache import ProductionWeightCache
from prismaquant.stage_a_produced_output import publish_document
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA
from prismaquant.joint_head_walk_quanta import PREPARED_SCHEMA
from produced_native_fixtures import selected_publications
from tools.prepare_extended_joint_quanta import extend_parent


def test_extension_parent_only_augments_head_and_keeps_exact_layer_body():
    parent = {'schema': 'prismaquant.prismabuild.data_manifest.v1',
        'entries': [{'path': '/old-plan', 'offset': 0, 'bytes': 10, 'sha256': None},
                    {'path': '/source', 'offset': 0, 'bytes': 30, 'sha256': None}],
        'entry_count': 2, 'total_bytes': 40, 'annotations': {'plan_sha256': 'old',
            'campaign_scope': {'full512': True}, 'layers': [0],
            'phases': [{'name': 'head', 'bytes': 10, 'cumulative_bytes': 10},
                       {'name': 'layer-0', 'bytes': 30, 'cumulative_bytes': 40}]}}
    original = copy.deepcopy(parent)
    new = {'path': '/new-plan', 'sha256': 'new'}
    added = [{'path': '/new-plan', 'offset': 0, 'bytes': 20, 'sha256': None}]
    kwargs = dict(old_plan={'sha256': 'old'}, new_plan=new,
        prepared={'formats_by_qname': {'q': ['A8', 'A4', 'BF16']}}, extension={'path': '/proof'})
    result = extend_parent(parent, added + added, **kwargs)
    assert parent == original
    assert result['entries'][-1] == original['entries'][-1]
    assert result['entry_count'] == 3 and result['total_bytes'] == 60
    assert result['annotations']['phases'] == [
        {'name': 'head', 'bytes': 30, 'cumulative_bytes': 30},
        {'name': 'layer-0', 'bytes': 30, 'cumulative_bytes': 60}]
    assert result['annotations']['campaign_scope'] == {'full512': True}
    assert result['annotations']['executable_prepared_inputs_required'] is True
    assert result['annotations']['measured_cells'] == 2
    parent['annotations']['plan_sha256'] = 'foreign'
    with pytest.raises(ValueError, match='scientific plan'):
        extend_parent(parent, added, **kwargs)



def _parent(plan_sha256):
    return {'schema': 'prismaquant.prismabuild.data_manifest.v1',
        'entries': [{'path': '/old-plan', 'offset': 0, 'bytes': 10, 'sha256': None},
                    {'path': '/source', 'offset': 0, 'bytes': 30, 'sha256': None}],
        'entry_count': 2, 'total_bytes': 40, 'annotations': {'plan_sha256': plan_sha256,
            'layers': [0],
            'phases': [{'name': 'head', 'bytes': 10, 'cumulative_bytes': 10},
                       {'name': 'layer-0', 'bytes': 30, 'cumulative_bytes': 40}]}}


_EXTEND = dict(old_plan={'sha256': 'original'}, new_plan={'path': '/new-plan', 'sha256': 'new'},
               prepared={'formats_by_qname': {'q': ['A8', 'BF16']}}, extension={'path': '/proof'})
_ADDED = [{'path': '/new-plan', 'offset': 0, 'bytes': 20, 'sha256': None}]


def test_a_parent_the_original_run_read_is_extended_though_it_names_an_older_plan():
    """R13's plan was re-derived from its parent's, which names the older plan (#1126)."""
    parent = _parent('older')
    with pytest.raises(ValueError, match='scientific plan'):
        extend_parent(parent, _ADDED, **_EXTEND)
    result = extend_parent(parent, _ADDED, read_by_original_run=True, **_EXTEND)
    assert result['annotations']['plan_sha256'] == 'new'
    assert result['entries'][-1] == parent['entries'][-1]
    assert result['annotations']['phases'][0] == {
        'name': 'head', 'bytes': 30, 'cumulative_bytes': 30}
    assert result['produced_by']['parent_admitted_by'] == {
        'rule': 'original_run_read_manifest', 'parent_plan_sha256': 'older'}


def test_a_parent_naming_the_original_plan_is_extended_as_before():
    """The sealed read changes nothing for a parent that names the original plan."""
    plain = extend_parent(_parent('original'), _ADDED, **_EXTEND)
    sealed = extend_parent(_parent('original'), _ADDED, read_by_original_run=True, **_EXTEND)
    assert plain == sealed
    assert 'parent_admitted_by' not in plain['produced_by']


_READ = 'a' * 64


def _proof(read, plan='original'):
    return {'status': 'band', 'run_identity': {'read_manifest_sha256': read, 'plan_sha256': plan}}


@pytest.mark.parametrize(('proofs', 'expected'), [
    ([_proof(_READ)], True),
    ([_proof(_READ), _proof(_READ)], True),
    ([_proof('b' * 64)], False),                   # the run read another manifest
    ([_proof(_READ), _proof('b' * 64)], False),    # proofs of two runs
    ([_proof(_READ, plan='older')], False),        # read under another plan
    ([{'status': 'band'}], False),                 # no run identity sealed
    ([], False),
])
def test_only_the_sealed_run_identity_admits_a_parent(proofs, expected):
    from tools.prepare_extended_joint_quanta import proofs_name_parent_as_read
    assert proofs_name_parent_as_read(
        proofs, parent_sha256=_READ, plan_sha256='original') is expected


def test_an_unbound_read_manifest_admits_nothing():
    """Stage A seals all zeros when the dispatcher bound no read manifest."""
    from tools.prepare_extended_joint_quanta import proofs_name_parent_as_read
    unbound = '0' * 64
    assert proofs_name_parent_as_read(
        [_proof(unbound)], parent_sha256=unbound, plan_sha256='original') is False

def _stage_b_spec(tmp_path, wait):
    """The reviewed local-scratch spec's shape, with a chosen staged-range wait."""
    import json
    scratch = tmp_path / 'scratch'
    spec = {'container': {'content_sha256': 'd'*64, 'image': 'prismaquant-glm-derivative:test',
                          'mounts': [{'readonly': False, 'source': str(scratch), 'target': str(scratch)}]},
            'container_admission_reference': 'content:sha256:' + 'b'*64,
            'cpu_memory_gb': 28,
            'env': {'PRISMAQUANT_MAX_GPU_MEM_GB': '72', 'PRISMAQUANT_PROD_ACT_SCALES': '0',
                    'PRISMAQUANT_STAGED_RANGE_WAIT_S': str(wait),
                    'PRISMAQUANT_STAGE_B_COTANGENT_ROOT': str(scratch),
                    'PRISMAQUANT_STAGE_B_COTANGENT_MAX_BYTES': str(36 * 1024 ** 3)}}
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    return path, spec


_POLICY = {'limits': {'host_bytes': 28 * 1024 ** 3, 'gpu_bytes': 72 * 1024 ** 3,
                      'physical_bytes': 100 * 1024 ** 3}}


def test_stage_b_spec_does_not_compare_retired_wait_to_grace(tmp_path):
    """The reviewed spec a52b5359... seals a 900 s wait; every quantum row refuses it (#990)."""
    from tools.prepare_extended_joint_quanta import check_stage_b_spec
    path, spec = _stage_b_spec(tmp_path, 899)
    check_stage_b_spec(path, spec, _POLICY)
    path, spec = _stage_b_spec(tmp_path, 900)
    check_stage_b_spec(path, spec, _POLICY)


def test_stage_b_spec_envelope_must_equal_the_resource_policy(tmp_path):
    from tools.prepare_extended_joint_quanta import check_stage_b_spec
    path, spec = _stage_b_spec(tmp_path, 600)
    with pytest.raises(ValueError, match='resource policy'):
        check_stage_b_spec(path, spec, {'limits': {**_POLICY['limits'], 'gpu_bytes': 64 * 1024 ** 3}})


RECEIPT_SCHEMA = "prismaquant.joint_adjoint_capture.v1"
BAND_SCHEMA = "prismaquant.joint_adjoint_capture.band.v1"
CHECKPOINT_SCHEMA = "prismaquant.joint_adjoint_checkpoint.v1"
PARENT_SHA256 = "2" * 64


def _row(path: str) -> dict:
    name = path.rsplit("/", 1)[-1].removesuffix(".pt")
    return {"name": name, "path": path,
            "sha256": hashlib.sha256(path.encode()).hexdigest(), "file_bytes": 4096}


def synthetic_receipt(*, plan_sha256: str, prepared_sha256: str, scope: dict,
                      num_layers: int, stride: int, n_batches: int = 2,
                      prefetch_batches: int = 1,
                      root: str = "/mnt/shared/fixture/out",
                      generation: str = "fixture-generation",
                      run_identity_sha256: str = "ab" * 32,
                      identity: dict | None = None) -> dict:
    """A completed Stage A receipt with every field a slice reads, as data.

    Checkpoints seal their own manifests the way ``write_adjoint_checkpoint``
    does; boundary entries are named the way the capture names them.
    ``identity`` overrides run-identity fields (calibration, roster, probes).
    """
    space = f"{root}/layer-quanta/adjoint"
    directory = f"{space}/exact-boundaries"
    boundaries = [num_layers, *[mark for mark in range(stride, num_layers, stride)][::-1]]
    session = {"generation": generation, "run_identity_sha256": run_identity_sha256}
    checkpoints = []
    for boundary in boundaries:
        entries = f"{space}/checkpoints/boundary-{boundary:03d}/entries"
        record = {
            "schema": CHECKPOINT_SCHEMA, "boundary": boundary,
            "session": {"generation": generation, "kind": "adjoint_checkpoint",
                        "run_identity_sha256": run_identity_sha256},
            "activation_entries": [_row(f"{entries}/cotangent-{probe}-{batch}.pt")
                                   for probe in range(2) for batch in range(n_batches)],
            "shared_state_entries": [_row(f"{entries}/shared-{batch}.pt")
                                     for batch in range(n_batches)],
        }
        record["cotangent_sha256"] = canonical_json_sha256(
            {key: record[key] for key in ("schema", "boundary", "session",
                                          "activation_entries", "shared_state_entries")},
            where="adjoint checkpoint")
        checkpoints.append(record)
    return {
        "schema": RECEIPT_SCHEMA,
        "status": "complete",
        "run_identity": {"plan_sha256": plan_sha256, "prepared_sha256": prepared_sha256,
                         "read_manifest_sha256": PARENT_SHA256,
                         "implementation_sha256": "9" * 64,
                         "unit_roster_sha256": "8" * 64, "campaign_scope": scope,
                         "n_probes": 2, "seed_base": 7, "calibration_shape": [n_batches, 8],
                         "calibration_sha256": "7" * 64, **(identity or {})},
        "stride": {"value": stride, "source": None, "boundaries": boundaries,
                   "max_chain_layers": stride - 1},
        "boundary_storage": {"session": session,
                             "policy": {"prefetch_batches": prefetch_batches},
                             "directory": directory},
        "boundary_entries": {
            str(k): [_row(f"{directory}/{generation}/entries/boundary-{batch}-{k}-at-{k}.pt")
                     for batch in range(n_batches)]
            for k in range(num_layers)},
        "checkpoints": checkpoints,
        # Receipt-only fields: nothing of these may reach a quantum.
        "retention": {"retained": True},
        "telemetry": {"wall_s": 1.0},
    }


def band_from_receipt(receipt: dict, boundary: int) -> dict:
    """The band of ``boundary`` a completed receipt implies: same field names."""
    marks = sorted(receipt["stride"]["boundaries"])
    lower = max([mark for mark in marks if mark < boundary], default=0)
    layers = list(range(boundary - 1, lower - 1, -1))
    return copy.deepcopy({
        "schema": BAND_SCHEMA, "status": "band",
        "band": {"boundary": boundary, "layers": layers},
        "run_identity": receipt["run_identity"], "stride": receipt["stride"],
        "boundary_storage": receipt["boundary_storage"],
        "boundary_entries": {str(k): receipt["boundary_entries"][str(k)] for k in layers},
        "checkpoints": [record for record in receipt["checkpoints"]
                        if record["boundary"] == boundary],
    })


def _model_identity(label: str):
    shard_digest = hashlib.sha256(label.encode()).hexdigest()
    value = {
        "config": {"fixture": True},
        "weight_map": {"fixture.weight": "fixture.weight"},
        "shards": [{
            "path": f"/fixture/{label}.safetensors",
            "size": 1,
            "sha256": shard_digest,
        }],
    }
    return {
        "schema": STREAMED_MODEL_IDENTITY_SCHEMA,
        "source": label,
        "resolved_commit": None,
        "content_sha256": canonical_json_sha256(
            value, where="fixture streamed model identity"
        ),
        **value,
    }


N_LAYERS = 3


@pytest.fixture
def probe():
    return {"source_model": _model_identity("join-fixture"), "calibration_sha256": "1" * 64,
            "calibration_shape": [1, 4], "n_probes": 3, "seed_base": 7000}


@pytest.fixture
def campaign():
    roster = [f"model.language_model.layers.{layer}.mlp.expert.{unit}"
              for layer in range(N_LAYERS) for unit in range(2)]
    scope = {"campaign": "join-fixture", "layers": list(range(N_LAYERS))}
    entries = [{"path": "/mnt/shared/head.bin", "offset": 0, "bytes": 512, "sha256": None}]
    phases = [{"name": "head", "bytes": 512, "cumulative_bytes": 512}]
    for layer in range(N_LAYERS):
        size = 1024 * (layer + 1)
        entries.extend([
            {"path": f"/mnt/shared/models/TEST/shard-{layer}.safetensors",
             "offset": 0, "bytes": size // 2, "sha256": None},
            {"path": f"/mnt/shared/rows/row-{layer}/cache/w0.pt",
             "offset": 0, "bytes": size // 2, "sha256": None},
        ])
        phases.append({"name": f"layer-{layer}", "bytes": size,
                       "cumulative_bytes": phases[-1]["cumulative_bytes"] + size})
    parent = {
        "schema": "prismaquant.prismabuild.data_manifest.v1", "produced_by": {"tool": "fixture"},
        "mount_prefix": "/mnt/shared", "entries": entries, "entry_count": len(entries),
        "total_bytes": phases[-1]["cumulative_bytes"],
        "annotations": {"entry_point": "prismaquant.joint_stage_b_head:read_stage_renders",
                        "plan_sha256": "a" * 64, "layers": list(range(N_LAYERS)),
                        "campaign_scope": scope, "phases": phases},
    }
    return {"roster": roster, "parent_manifest": parent}


def _write(root, name, value, *, binary=False):
    if binary:
        value = pickle.dumps(value)
    raw = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True).encode()
    path = root / name
    path.write_bytes(raw)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


ADDED_FORMAT = "PQ_FP4_R896"
CONTRACT = {"formats": [dict(family="PQ_FP4", kind="pqx_wire", grid="E2M1x2",
                             reader_rate_range_q256=[896, 896], reader_rate_step_q256=1,
                             attested_wire=[dict(q256=896, span=2)])]}


@pytest.fixture
def catalog_contract(monkeypatch):
    from prismaquant import joint_catalog_extension as extension

    def verify(adoption, *, fmt):
        assert fmt == ADDED_FORMAT
        proof = adoption["encoder_source_proof"]
        raw = Path(proof["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == proof["sha256"]
        assert json.loads(raw) == {key: adoption[key + "_encoding_identity"]["encoder_source_sha256"]
                                  for key in ("reference", "candidate")}
        return {"fences": ()}

    monkeypatch.setattr(extension, "added_format_recipes", lambda: added_format_recipes(CONTRACT))
    monkeypatch.setattr(extension, "validated_encoder_adoption", verify)


def test_catalog_requires_an_explicit_contract_and_rejects_retired_proofs():
    from prismaquant.joint_catalog_extension import validated_encoder_adoption

    with pytest.raises(ValueError, match="explicit format contract"):
        added_format_recipes()
    with pytest.raises(ValueError, match="retired proof format"):
        validated_encoder_adoption({}, fmt=ADDED_FORMAT)


def _receipt(inputs, campaign, probe, *, scope, identity=None):
    """The original run's completed receipt over the pair ``inputs``."""
    qnames = campaign['roster']
    original = json.loads(Path(inputs['original_prepared']['path']).read_bytes())
    oldplan = json.loads(Path(inputs['original_plan']['path']).read_bytes())
    return synthetic_receipt(
        plan_sha256=inputs['original_plan']['sha256'],
        prepared_sha256=inputs['original_prepared']['sha256'], scope=scope,
        num_layers=3, stride=8, root=oldplan['output_root'],
        identity={'calibration_sha256': original['calibration_input']['calibration_sha256'],
                  'calibration_shape': original['calibration_input']['shape'],
                  'n_probes': probe['n_probes'], 'seed_base': probe['seed_base'],
                  'unit_roster_sha256': hashlib.sha256(
                      ''.join(n+'\n' for n in sorted(qnames)).encode()).hexdigest(),
                  **(identity or {})})


def _pair(tmp_path, campaign, probe):
    qnames = campaign['roster']
    added = {ADDED_FORMAT: list(qnames)}
    oldfmt = 'PQ_FP8_R1024'
    source = {'content_sha256': '1'*64, 'shape': [4, 4], 'dtype': 'torch.bfloat16', 'logical_bytes': 32}
    proof = _write(tmp_path, "source-proof.json", {"reference": "4"*64, "candidate": "8"*64})
    recipe = added_format_recipes(CONTRACT)
    old_weights, old_cells, new_weights, new_cells = {}, {}, {}, {}
    declared, rosters = [], {}
    for name in qnames:
        identity = {'unit': name, 'source': {'sha256': '2'*64, 'shape': [4, 4]},
            'projection': {'kind': 'synthetic'}, 'calibration': {'hessian_sha256': '3'*64},
            'encoder_fixture_id': 'f'*64, 'encoder_source_sha256': '4'*64,
            'recipe': {**recipe(ADDED_FORMAT), 'grid': 'E4M3', 'q256': 1024, 'span': 1}}
        oldcell = {'source_weight': source, 'rendered_weight': {**source, 'content_sha256': '5'*64},
            'activation': {'input_global_scale': None}, 'encoding_identity_sha256': canonical_json_sha256(identity, where="synthetic identity"),
            'wire_sha256': '6'*64, 'render_file_sha256': '7'*64,
            'render_origin': 'encoded', 'render_comparison': 'independent_render_vs_wire'}
        old_weights[name, oldfmt] = '/fixture/' + name + '.old.pt'
        old_cells[name, oldfmt] = oldcell
        unit_added = []
        for fmt, names in sorted(added.items()):
            if name not in names:
                continue
            candidate = {**copy.deepcopy(identity), 'recipe': recipe(fmt), 'encoder_source_sha256': '8'*64}
            newcell = {**copy.deepcopy(oldcell), 'activation': {'input_global_scale': 0.5},
                'encoding_identity_sha256': canonical_json_sha256(candidate, where="synthetic candidate"),
                'catalog_source_adoption': {'schema': ADOPTION_SCHEMA,
                    'reference_pair': [name, oldfmt], 'reference_encoding_identity': identity,
                    'candidate_encoding_identity': candidate, 'encoder_source_proof': proof}}
            new_weights[name, fmt] = '/fixture/' + name + '.' + fmt + '.pt'
            new_cells[name, fmt] = newcell
            declared.append({'qname': name, 'format': fmt})
            unit_added.append(fmt)
        rosters[name] = list(extended_roster([oldfmt, 'BF16'], unit_added))
    new_weights.update(old_weights)
    new_cells.update(old_cells)
    common = {'source_model_identity': probe['source_model'],
        'source_execution': {'synthetic': True}, 'reader_identity': {'reader': 'synthetic'},
        'projection_backend': {'backend': 'synthetic'},
        'calibration_input': {'artifact_sha256': '9'*64, 'calibration_sha256': probe['calibration_sha256'],
                              'shape': probe['calibration_shape']}}
    oldplan = {'schema': 'prismaquant.joint_aura.plan.v1', 'model': '/mnt/shared/models/TEST',
        'calibration_input': {'path': '/fixture/calib.pt', 'sha256': '9'*64},
        'inputs': {'fixture': 'old'}, 'output_root': str(tmp_path / 'old-output'),
        'retained_window_budget_derivation': {'windows_by_layer': {str(i): 1 for i in range(3)}},
        'execution': {'n_probes': probe['n_probes'], 'seed_base': probe['seed_base'],
                      'source_derivative': {'fixture': 'bf16-exact'}, 'temperature': 1.0}}
    catalog = {'schema': CATALOG_SCHEMA_V2, 'formats': sorted({cell['format'] for cell in declared}),
               'sources': [{'cost': {'path': '/fixture/cost.pkl', 'sha256': 'c'*64}, 'reseal_proof': proof}],
               'cell_sources': [0] * len(declared), 'cells': declared}
    newplan = {**copy.deepcopy(oldplan),
               'inputs': {'fixture': 'new', 'candidate_overlay': _write(tmp_path, 'pair-catalog.json', catalog)},
               'output_root': str(tmp_path / 'new-output')}
    inputs = {'original_plan': _write(tmp_path, 'old-plan.json', oldplan),
              'extended_plan': _write(tmp_path, 'new-plan.json', newplan)}
    for label, weights, cells, plan in [('original', old_weights, old_cells, oldplan),
                                       ('extended', new_weights, new_cells, newplan)]:
        metadata = {**common, 'schema': PREPARED_SCHEMA, 'inputs': plan['inputs'], 'verified_cells': cells}
        cache = ProductionWeightCache(weights=weights, metadata=metadata, levers={},
                                       activation_max_abs=dict.fromkeys(qnames, 12.0))
        prepared = {**common, 'schema': PREPARED_SCHEMA, 'status': 'complete',
            'plan_sha256': inputs[label+'_plan']['sha256'],
            'production_cache': _write(tmp_path, label+'.pkl', cache, binary=True),
            'formats_by_qname': {name: (rosters[name] if label == 'extended' else [oldfmt, 'BF16'])
                                 for name in qnames}, 'measured_cells': len(cells)}
        inputs[label+'_prepared'] = _write(tmp_path, label+'-prepared.json', prepared)
    return inputs


def admitted_owner(tmp_path, declaration, monkeypatch):
    binding = publish_document(tmp_path / 'declaration.json', declaration)
    record = tmp_path / 'record'; record.mkdir()
    producer = {'schema': 'prismaquant.flux_result_producer.v1', 'job_id': '123',
        'record_dir': str(record), 'launch_sha256': 'a' * 64,
        'argv': ['fixture', '--produced-declaration', binding['path'],
            '--produced-declaration-sha256', binding['sha256']]}
    monkeypatch.setattr(native_results, 'execution_context', lambda: producer)
    register = selected_publications(monkeypatch)
    # The only terminal publication seam. Scientific metadata below is real.
    from prismaquant.stage_a_produced_output import BoundaryProducedPublication
    monkeypatch.setattr(BoundaryProducedPublication, 'finalize', lambda pub, *a, **k: register(pub))
    return producer


@pytest.mark.usefixtures("catalog_contract")
@pytest.mark.parametrize('produced_output', [False, True])
def test_prepare_reaches_the_generator_with_the_scope_the_proofs_seal(tmp_path, campaign, probe, monkeypatch, produced_output):
    """The original run read the older parent and sealed the scope for every output."""
    import gzip
    from types import SimpleNamespace
    from prismaquant.joint_adjoint_slices import write_band_receipt
    from prismaquant.joint_layer_quanta import layer_quanta
    import tools.prepare_extended_joint_quanta as pe

    inputs = _pair(tmp_path, campaign, probe)
    parent = campaign['parent_manifest']
    scope = parent['annotations']['campaign_scope']
    assert parent['annotations']['plan_sha256'] != inputs['original_plan']['sha256']
    parent_bound = _write(tmp_path, 'parent.json', parent)
    receipt = _receipt(inputs, campaign, probe, scope=scope,
                       identity={'read_manifest_sha256': parent_bound['sha256']})
    band = band_from_receipt(receipt, 3)
    band_path = tmp_path / 'band-003.json'
    band_sha = write_band_receipt(band_path, band)
    stub = _write(tmp_path, 'stub.json', {})
    pair = _write(tmp_path, 'pair.json', inputs)
    root = tmp_path / 'meta'
    seen = {}
    from prismaquant import stage_b_prep_io as prep_io
    monkeypatch.setattr(prep_io, '_BOUND', {})
    if produced_output:
        admission = tmp_path / 'admission'
        admission.mkdir()
        producer = admitted_owner(admission, prep_io.build_preparation_template(
            metadata_root=root, payload_max_bytes=1 << 24), monkeypatch)

    def generator(argv, *, finalize_publication):
        assert finalize_publication is False
        def flag(name):
            return argv[argv.index(name) + 1]
        from tools.regenerate_joint_quanta import _load_json
        published = _load_json(Path(flag('--parent-manifest')),
                               digest=flag('--parent-manifest-sha256'), where='published parent')
        extension = {'path': flag('--catalog-extension'), 'sha256': flag('--catalog-extension-sha256')}
        plan = _load_json(Path(flag('--plan')), digest=flag('--plan-sha256'), where='plan')
        prepared = _load_json(Path(flag('--prepared')), digest=flag('--prepared-sha256'), where='prepared')
        seen['parent'] = published
        seen['extension'] = extension
        seen['produced'] = layer_quanta(
            plan, prepared, published, parent_manifest_sha256=flag('--parent-manifest-sha256'),
            plan_path=flag('--plan'), plan_sha256=flag('--plan-sha256'),
            prepared_path=flag('--prepared'), prepared_sha256=flag('--prepared-sha256'),
            adjoint_receipts=[band], catalog_extension=extension, stride=8)
        if produced_output:
            publication = prep_io.bind_preparation_publication(root, required=True)
            prep_io.publish_files(publication, 'records', [
                (root / 'records.json', json.dumps(seen['produced']['records'],
                    sort_keys=True, allow_nan=False).encode(), 'quantum records')])
        return 0

    real_load = pe._load_json

    def load(path, *, digest, where):
        document = real_load(path, digest=digest, where=where)
        if where == 'extended plan':
            # The launch recipe embeds the extended plan's resource policy;
            # the fixture plan binds none (its budget check is stubbed below).
            document['stage_b_resource_policy'] = {'fixture': 'policy'}
        return document

    monkeypatch.setattr(pe, '_load_json', load)
    monkeypatch.setattr(pe, 'regenerate', generator)
    monkeypatch.setattr(pe, 'metadata_entries', lambda *a, **k: [])
    monkeypatch.setattr(pe, 'check_stage_b_spec', lambda *a, **k: None)
    monkeypatch.setattr(pe, 'stage_b_replay_mode', lambda spec: 'windowed')
    monkeypatch.setattr(pe, 'require_derived_budget',
                        lambda plan, *, plan_sha256: {'derivation': {'fixture': True}})
    args = SimpleNamespace(
        pair_inputs=Path(pair['path']), pair_inputs_sha256=pair['sha256'],
        parent_manifest=Path(parent_bound['path']), parent_manifest_sha256=parent_bound['sha256'],
        derivation=Path(stub['path']), derivation_sha256=stub['sha256'],
        spec=Path(stub['path']), spec_sha256=stub['sha256'],
        adjoint_receipt=None, adjoint_receipt_sha256=None,
        adjoint_band=[band_path], adjoint_band_sha256=[band_sha],
        metadata_root=root, data_manifest_sha256=None, allowed_tiers=None, produced_output=produced_output)
    pe.prepare(args)
    published = json.loads(gzip.decompress((root / 'parent.json.gz').read_bytes()))
    assert published['produced_by']['parent_admitted_by'] == {
        'rule': 'original_run_read_manifest', 'parent_plan_sha256': parent['annotations']['plan_sha256']}
    assert published['annotations']['campaign_scope'] == scope
    document = json.loads((root / 'catalog-extension.json').read_bytes())
    assert document['schema'] == SCHEMA
    assert document['adjoint_run_header']['run_identity']['campaign_scope'] == scope
    assert 'original_campaign_scope' not in document
    assert seen['extension']['path'] == str(root / 'catalog-extension.json')
    records = seen['produced']['records']
    assert len(records) == 3
    assert all(record['campaign']['campaign_scope'] == scope for record in records)
    assert all(record['catalog_extension'] == seen['extension'] for record in records)
    launch = json.loads((root / 'launch.bands-003.json').read_bytes())
    assert launch['catalog_extension'] == seen['extension']
    if produced_output:
        from prismaquant.stage_a_produced_output import read_bound_document
        publication = prep_io._BOUND[producer['launch_sha256']]
        assert [batch['kind'] for batch in publication.batches] == ['extension', 'inputs', 'records', 'launch']
        index_path = Path(producer['record_dir']) / 'produced' / 'index.json'
        index = json.loads(index_path.read_bytes())
        entries = [row for binding in index['groups'] for row in read_bound_document(binding)['entries']]
        expected = {str(path): path.read_bytes() for path in root.iterdir() if path.is_file()}
        assert {row['path'] for row in entries} == set(expected)
        import hashlib
        assert all(row['bytes'] == len(expected[row['path']]) and
            row['sha256'] == hashlib.sha256(expected[row['path']]).hexdigest() for row in entries)
    # A second prepare on the same root binds the extension it wrote and
    # republishes the same bytes.
    before = {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
    pe.prepare(args)
    assert before == {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}


@pytest.mark.usefixtures("catalog_contract")
def test_extension_cannot_supply_a_scope_for_an_unsealed_run(tmp_path, campaign, probe, monkeypatch):
    from prismaquant.joint_catalog_extension import create_extension

    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '0')
    inputs = _pair(tmp_path, campaign, probe)
    receipt = _write(tmp_path, 'receipt.json', _receipt(inputs, campaign, probe, scope=None))
    output = tmp_path / 'extension.json'
    with pytest.raises(ValueError, match='the original run sealed no campaign scope'):
        create_extension(inputs=inputs, adjoint_capture=receipt, output=output)
    identity = _write(tmp_path, 'identity.json', campaign['parent_manifest']['annotations']['campaign_scope'])
    with pytest.raises(ValueError, match='the Stage A header must seal its own campaign scope'):
        create_extension(inputs=inputs, adjoint_capture=receipt, output=output, campaign_identity=identity)
    assert not output.exists()


# -- control closure over v1 and v2 catalogs (PQ #1437) ------------------------

def _closure_case(root, catalog_fields):
    """The files ``control_digests`` reads, around a catalog with ``catalog_fields``."""
    root.mkdir(parents=True, exist_ok=True)
    leaf = {name: _write(root, name, name.encode()) for name in (
        'old-prepared.json', 'old-pwc.pkl', 'census.json', 'res-in.json', 'cache.pkl')}
    catalog = _write(root, 'catalog.json', {'old_prepared': leaf['old-prepared.json'],
                                           'old_pwc': leaf['old-pwc.pkl'], 'cells': [],
                                           **catalog_fields(root)})
    resources = _write(root, 'resources.json', {'inputs': {'x': leaf['res-in.json']}})
    activation = _write(root, 'activation.json', {
        'original_prepared': leaf['old-prepared.json'], 'original_cache': leaf['old-pwc.pkl'],
        'census': leaf['census.json']})
    plan = {'stage_b_resource_policy': resources, 'served_activation_policy': activation,
            'inputs': {'candidate_overlay': catalog}}
    return {}, plan, {'production_cache': leaf['cache.pkl']}


def _reseal_proof(root, name):
    fixture = _write(root, name + '.fixture.json', {'fixture': name})
    arm = _write(root, name + '.arm.json', {'arm': name})
    return _write(root, name + '.json', {'fixture_id': {'result': fixture['path']},
                                        'arms': [{'result': arm['path']}]})


def test_control_closure_reads_a_v1_catalog_as_before(tmp_path):
    from tools.prepare_extended_joint_quanta import control_digests

    def v1(root):
        return {'schema': 'prismaquant.t4_adopted_catalog.v1', 'format': 'PQ_FP4_R896',
                'cost': _write(root, 'cost.pkl', b'cost'), 'reseal_proof': _reseal_proof(root, 'proof')}
    inputs, plan, prepared = _closure_case(tmp_path, v1)
    digests = control_digests(inputs, plan, prepared)
    names = {path.rsplit('/', 1)[1] for path in digests}
    assert {'cost.pkl', 'proof.json', 'proof.fixture.json', 'proof.arm.json',
            'old-prepared.json', 'old-pwc.pkl', 'census.json', 'res-in.json', 'cache.pkl'} <= names
    assert digests[str(tmp_path / 'proof.arm.json')] is None


def test_control_closure_reads_every_source_of_a_v2_catalog(tmp_path):
    """A v2 catalog binds one cost run per source and a proof only where a
    source has one; a source with no proof adds no proof dependency."""
    from tools.prepare_extended_joint_quanta import control_digests

    def v2(root):
        return {'schema': 'prismaquant.t4_adopted_catalog.v2', 'formats': ['A', 'B'], 'carried_from': [],
                'cell_sources': [], 'sources': [
                    {'cost': _write(root, 'cost-a.pkl', b'a'), 'anchor_journal': None,
                     'reseal_proof': _reseal_proof(root, 'proof-a')},
                    {'cost': _write(root, 'cost-b.pkl', b'b'), 'anchor_journal': None,
                     'reseal_proof': None}]}
    inputs, plan, prepared = _closure_case(tmp_path, v2)
    digests = control_digests(inputs, plan, prepared)
    names = {path.rsplit('/', 1)[1] for path in digests}
    assert {'cost-a.pkl', 'cost-b.pkl', 'proof-a.json', 'proof-a.fixture.json', 'proof-a.arm.json'} <= names
    assert not any(name.startswith('proof-b') for name in names)
    assert 'cost.pkl' not in names


def test_control_closure_refuses_a_derived_scope_without_writes(tmp_path):
    from tools.prepare_extended_joint_quanta import control_digests

    def catalog(root):
        return {'schema': 'prismaquant.t4_adopted_catalog.v1', 'format': 'PQ_FP4_R896',
                'cost': _write(root, 'cost.pkl', b'cost'), 'reseal_proof': _reseal_proof(root, 'proof')}
    inputs, plan, prepared = _closure_case(tmp_path, catalog)
    identity = _write(tmp_path, 'campaign-identity.json', {'campaign': 'frozen'})
    extension = _write(tmp_path, 'extension.json', {'schema': 'prismaquant.joint_catalog_extension.v3',
        'original_campaign_scope': {'derived_from': {'campaign_identity': identity}}})
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    arguments = copy.deepcopy((inputs, plan, prepared, extension))
    with pytest.raises(ValueError, match='derived campaign scope is retired'):
        control_digests(inputs, plan, prepared, extension)
    assert (inputs, plan, prepared, extension) == arguments
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before
