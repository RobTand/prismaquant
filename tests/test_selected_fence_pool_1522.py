"""The selected-cache export re-hashes drifted overlay wires through the IO engine (PQ #1522, #1531).

The rooted selected cache rebinds every selected overlay cell to its catalog
row (``require_selected_catalog_cell``). A4 selects all 4,320 ctime-drifted
overlay wires, and that rebind re-hashed each one on the calling thread
(18.1 GB). These tests pin the IO-engine route #1531 gave the loader's
intake on this path too, and the refusals it must keep.
"""
import copy
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from prismaquant import joint_catalog_extension as jce, joint_served_activation as served
from prismaquant import tessera_expert_projection as tep
from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from prismaquant.tessera_export_lane import selected_cached_units_manifest

FMT = "TESSERA_E4M3_K1_R1024"
DENSE = "model.layers.2.mlp.down_proj"
STACK = "model.layers.2.feed_forward.experts"
SHARD = "model.safetensors"
FIXTURE = 'f' * 64


def _write(root, name, value):
    path = root / name
    raw = json.dumps(value, sort_keys=True).encode()
    path.write_bytes(raw)
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}


def _original_wires(tmp_path):
    units = []
    declared = {}
    for role, projection, rows, cols in (
        ('w1', 'gate_proj', 8, 4), ('w3', 'up_proj', 8, 4), ('w2', 'down_proj', 4, 8),
    ):
        name = f'{STACK}.0.{role}'
        tensor = f'{name}.weight'
        declared[name] = rows, cols
        units.append(dict(
            tensor=tensor, wire=f'{name}.wire', source_tensor=tensor,
            source_layout=tep.SOURCE_LAYOUT_UNPACKED, expert=0,
            source_slice={'expert': 0, 'selector': 'whole', 'transpose': False},
            projection=projection, group='w2' if role == 'w2' else 'w13', rows=rows, cols=cols,
        ))
    projection = {'schema': tep.PROJECTION_SCHEMA,
        'stacks': {STACK: {'source_layout': tep.SOURCE_LAYOUT_UNPACKED, 'grid': 'E4M3',
                           'q256': 1024, 'experts': 1, 'units': units}},
        'source': {'config_sha256': 'c' * 64, 'auxiliary_sha256': {}, 'files': {SHARD: FIXTURE},
                   'tensors': {unit['tensor']: SHARD for unit in units}}}
    carried = tep.carried_projection(
        projection, tep.bind_expert_projection(projection, declared={STACK: declared}),
        request=tep.stack_plan_request({STACK: ("E4M3", 1024)}), tool="t")
    _, experts, _ = tep.carried_units(carried)
    names = {DENSE, *experts}
    records, cells, units, costs = {}, {}, {}, {}
    for name in names:
        file = name.replace('.', '__') + f'__{FMT}.tessera'
        blob = hashlib.sha256(name.encode()).digest() * 3
        (tmp_path / file).write_bytes(blob)
        identity = {
            'schema': 'tessera.encoding_inputs.v1', 'unit': name,
            'recipe': {'grid': 'E4M3', 'q256': 1024}, 'encoder_source_sha256': '4' * 64,
            'encoder_fixture_id': FIXTURE,
            'source': {'dtype': 'torch.bfloat16', 'shape': [2, 2], 'sha256': 'a' * 64},
            'calibration': {'hessian': {'sha256': 'b' * 64}},
        }
        if name in experts:
            identity.update(schema='tessera.cached_unit_inputs.v1',
                            projection={key: experts[name][key] for key in tep.UNIT_IDENTITY_KEYS})
        record = {'file': file, 'blob_sha256': hashlib.sha256(blob).hexdigest(),
                  'blob_bytes': len(blob), 'identity': identity}
        records[name] = record
        cells[name, FMT] = {"record": record}
        units[name] = {"weight": copy.deepcopy(record["identity"]["source"]),
                       "hessian": copy.deepcopy(record["identity"]["calibration"]["hessian"])}
        costs[name] = {FMT: {"joint_operator_identity": {"source_weight": {"shape": [2, 2]}}}}
    handoff = {"costs": costs, "provenance": {
        "tessera_joint_allocation": {"status": "research_metadata_handoff"},
        tep.PROJECTION_KEY: carried, "wire_dir": str(tmp_path.resolve())}}
    metadata = {tep.PROJECTION_KEY: carried, tep.WIRE_DIR_KEY: str(tmp_path.resolve()),
                tep.EXPERT_WIRES_KEY: {name: records[name] for name in experts}}
    data = SimpleNamespace(unit_scope=None, census={"unit_shapes": {name: [2, 2] for name in names}},
        manifest={"identity": {"units": units, "encoder_source_sha256": "4" * 64}},
        payload={"provenance": {tep.PROJECTION_KEY: carried, "wire_dir": str(tmp_path.resolve())},
                 "costs": {name: {FMT: {"output_mse_measured": True,
                                      "hessian_identity": {"applied": True}}} for name in names}},
        cells=cells)
    return records, handoff, metadata, data


@pytest.fixture(scope='module')
def encoder_proof(tmp_path_factory):
    root = tmp_path_factory.mktemp('selected-proof')
    candidate = root / 'candidate-producer'
    old = {'prismaquant_source_sha256': 'a' * 64, 'encoder_source_sha256': '4' * 64}
    new = {**old, 'encoder_source_sha256': '8' * 64}
    cells = []

    def cell(qname, family, rate, body='window', plane='channel'):
        cells.append(dict(
            ok=True, byte_identical=True, dloss=0.5, stored_dloss=0.5, qname=qname,
            family=family, format_name=f'{family}_R{rate}', body_rate_q256=rate,
            blob_sha256='e' * 64, blob_bytes=10, encoder_fixture_id=FIXTURE,
            recipe_body=body, recipe_plane=plane,
        ))

    for rate in (832, 960, 1088):
        for expert in range(4):
            cell(f'layers.0.mlp.experts.{expert}.down_proj', 'TESSERA_E4M3_K1', rate)
        for family in ('TESSERA_BF16_K1', 'TESSERA_E4M3_K1'):
            for layer in range(2):
                cell(f'layers.{layer}.mlp.gate_proj', family, rate)
    cell('layers.0.mlp.up_proj', 'TESSERA_E2M1_K2', 896, 'tcq', 'lut16')
    cell('model.layers.0.mlp.experts.0.down_proj', 'TESSERA_E2M1_K2', 896, 'tcq', 'lut16')
    arm = _write(root, 'source-proof-arm.json', dict(
        kind='dense', comparison=dict(
            kind='comparison', ok=True, old_pins=old, new_pins=new,
            identity_matches_with_pins_substituted=True, dropped_settings=[], cells=cells,
        ),
        fused_engagement={'summary': dict(
            encode_windows=4, stage1_admitted=256, stage1_refused=0, stage1_fused=256,
            stage1_refusals={}, stage2_admitted=40, stage2_refused=0, stage2_fused=40,
            stage2_tripped=0, stage2_nonfinite=0, stage2_refusals={},
            stage1_counts_agree=True, stage2_counts_agree=True,
        )},
    ))
    ids = {'old': FIXTURE, 'new': FIXTURE}
    fixture = _write(root, 'source-fixture.json', dict(
        kind='fixture_id', ok=True, fixture_id_equal=True, encoder_fixture_ids=ids,
        encoder_source_sha256={'old': old['encoder_source_sha256'], 'new': new['encoder_source_sha256']},
    ))
    covered, strata = [], {}
    for cell in cells:
        kind = 'routed' if '.experts.' in cell['qname'] else 'dense'
        covered.append({**cell, 'kind': kind})
        strata.setdefault(kind, {}).setdefault(cell['family'], []).append(cell['body_rate_q256'])
    proof = {'schema': 'prismaquant.reseal_proof_bundle.v1', 'ok': True,
        'pins': {'old': old, 'new': new}, 'encoder_fixture_id_equal': True,
        'arms': [{'result': arm['path'], 'result_sha256': arm['sha256']}],
        'fixture_id': {'result': fixture['path'], 'result_sha256': fixture['sha256'],
                       'ids': ids},
        'source_checks': {'encoder': {'sha256': '8'*64, 'tree': str(candidate)}},
        'cells': covered, 'strata': strata, 'cell_count': len(cells), 'min_cells': 24}
    return _write(root, 'source-proof.json', proof), candidate


def _capture_receipt(plan, prepared):
    return {
        'schema': 'prismaquant.joint_adjoint_capture.v1', 'status': 'complete',
        'run_identity': {'plan_sha256': plan['sha256'], 'prepared_sha256': prepared['sha256'],
                         'read_manifest_sha256': '2' * 64, 'implementation_sha256': '9' * 64,
                         'unit_roster_sha256': '8' * 64, 'campaign_scope': {'fixture': 'selected-cache'},
                         'n_probes': 2, 'seed_base': 7, 'calibration_shape': [2, 8],
                         'calibration_sha256': '7' * 64},
        'stride': {'value': 1, 'source': None, 'boundaries': [2, 1], 'max_chain_layers': 0},
        'boundary_storage': {
            'session': {'generation': 'fixture-generation', 'run_identity_sha256': 'ab' * 32},
            'policy': {'prefetch_batches': 1}, 'directory': '/mnt/shared/fixture/out/exact-boundaries',
        },
    }


def _rooted_case(tmp_path, monkeypatch, encoder_proof):
    proof, candidate_package = encoder_proof
    records, handoff, metadata, data = _original_wires(tmp_path)
    added = tmp_path / 'added'
    added.mkdir()
    rows, groups, assignment = [], {}, {}
    for name in sorted(records):
        record = records[name]
        assignment[name] = FMT
        if name == DENSE:
            continue
        reference = copy.deepcopy(record['identity'])
        candidate = copy.deepcopy(record)
        candidate['identity'].update(encoder_source_sha256='8'*64, recipe=jce.added_format_recipe(jce.R13_ADDED_FORMAT))
        blob = (tmp_path / record['file']).read_bytes()
        path = added / record['file']
        path.write_bytes(blob)
        render = added / (record['file'] + '.pt')
        render.write_bytes(b'render')
        adoption = {'schema': jce.ADOPTION_SCHEMA, 'reference_pair': [name, FMT],
                    'reference_encoding_identity': reference, 'candidate_encoding_identity': candidate['identity'],
                    'encoder_source_proof': proof}
        qualified = {'act_bits': 4, 'static_contract': {'measured_as_served': True},
                     'activation_max_abs': 12.0, 'input_global_scale': 0.5}
        row = {'qname': name, 'format': jce.R13_ADDED_FORMAT, 'record': candidate,
               'wire': str(path), 'render': str(render), 'catalog_source_adoption': adoption,
               'activation': qualified}
        for key in ('wire', 'render'):
            stat = Path(row[key]).stat()
            row[key+'_stat'] = {'inode': stat.st_ino, 'bytes': stat.st_size,
                'mtime_ns': stat.st_mtime_ns, 'ctime_ns': stat.st_ctime_ns}
        rows.append(row)
        data.cells[name, jce.R13_ADDED_FORMAT] = copy.deepcopy(row)
        data.payload['costs'][name][jce.R13_ADDED_FORMAT] = copy.deepcopy(data.payload['costs'][name][FMT])
        metadata[tep.EXPERT_WIRES_KEY][name] = candidate
        assignment[name] = jce.R13_ADDED_FORMAT
        groups[name] = {'members': [name], 'max_abs': 24.0, 'input_global_scale': 0.25}
    catalog = _write(tmp_path, 'selected-overlay.json', {'schema': 'prismaquant.t4_adopted_catalog.v1', 'cells': rows})
    data.inputs = {'candidate_overlay': catalog}
    data.payload['provenance']['candidate_overlay'] = catalog
    policy = {'schema': served.SCHEMA, 'format': jce.R13_ADDED_FORMAT,
              'effective_max_abs': {name: 24.0 for name in groups},
              'qualification_max_abs': {name: 12.0 for name in groups},
              'executed_grouping': {'groups': groups},
              **{key: _write(tmp_path, key+'.json', {}) for key in ('original_prepared', 'original_cache', 'census')}}
    policy_bound = _write(tmp_path, 'policy.json', policy)
    for row in rows:
        name = row['qname']
        qualification = row['activation']
        operator = {'source_weight': {'shape': [2, 2]},
            'activation': {**qualification, 'activation_max_abs': 24.0, 'input_global_scale': 0.25},
            'served_activation_policy': served.operator_policy_record(policy_bound, policy, name, jce.R13_ADDED_FORMAT, qualification)}
        handoff['costs'][name][jce.R13_ADDED_FORMAT] = {'joint_operator_identity': operator, 'input_global_scale': 0.25}
    old_plan = _write(tmp_path, 'accepted-old-plan.json', {'inputs': {}})
    old_pwc = _write(tmp_path, 'accepted-old-pwc.json', {})
    old_prepared = _write(tmp_path, 'accepted-old-prepared.json', {'production_cache': old_pwc})
    resource = _write(tmp_path, 'accepted-resources.json', {'inputs': {'original_plan': old_plan,
        'original_prepared': old_prepared, 'candidate_overlay': catalog, 'served_activation_policy': policy_bound}})
    plan = _write(tmp_path, 'accepted-plan.json', {'inputs': data.inputs, 'served_activation_policy': policy_bound,
                                                 'stage_b_resource_policy': resource})
    new_pwc = _write(tmp_path, 'accepted-new-pwc.json', {})
    new_prepared = _write(tmp_path, 'accepted-new-prepared.json', {'production_cache': new_pwc,
        'served_activation_policy': policy_bound, 'stage_b_resource_policy': resource})
    receipt = _capture_receipt(old_plan, old_prepared)
    capture = _write(tmp_path, 'accepted-capture.json', receipt)
    inputs = {'extended_plan': plan, 'original_plan': old_plan, 'original_prepared': old_prepared,
              'extended_prepared': new_prepared}
    document = {'schema': jce.SCHEMA_V1, 'adjoint_capture': capture,
                'adjoint_receipt_sha256': canonical_json_sha256(receipt, where='capture'),
                'inputs': inputs}
    extension = _write(tmp_path, 'accepted-extension.json', document)
    handoff['provenance']['catalog_extension'] = extension
    handoff['provenance']['tessera_joint_allocation'].update(plan_sha256=plan['sha256'], prepared={'sha256': '2'*64})
    monkeypatch.setattr(jce, 'require_extension', lambda *args, **kwargs: None)
    monkeypatch.setattr(served, 'verify_policy', lambda *args, **kwargs: policy)
    packages = {'4' * 64: {'path': str(tmp_path / 'old-producer'), 'sha256': '4' * 64},
                '8' * 64: {'path': str(candidate_package), 'sha256': '8' * 64}}

    def build():
        return selected_cached_units_manifest(assignment, metadata, handoff, data,
            schema='tessera.cached_units.v2', catalog_extension=extension, producer_packages=packages)
    return SimpleNamespace(rows=rows, build=build)


@pytest.fixture
def engine(monkeypatch):
    """A fresh IO engine four reads wide, whatever this runner's CPU set, and its streams.

    Width is the engine's to decide in production; a fixed width here lets a
    test make reads complete out of order on any runner.
    """
    from prismaquant import io_engine
    fresh = io_engine.IOEngine()
    fresh.width = 4
    streams = []
    real = io_engine.read_stream

    def spy(*args, **kwargs):
        stream = real(*args, **kwargs)
        streams.append(stream)
        return stream

    monkeypatch.setattr(io_engine, 'ENGINE', fresh)
    monkeypatch.setattr(io_engine, 'read_stream', spy)
    yield SimpleNamespace(engine=fresh, streams=streams)
    if fresh._pool is not None:
        fresh._pool.shutdown(wait=True)


def _read_through_engine(engine, digests, files):
    """Every hashed file was read by one engine stream, on the engine's own threads."""
    fence = [s for s in engine.streams if s.counters['entries'] == len(files)]
    assert len(fence) == 1, f'{len(fence)} engine streams of {len(files)} entries'
    counters = fence[0].counters
    assert counters['entries_read'] == len(files)
    assert counters['pool_width'] == engine.engine.width
    assert digests.threads and all(name.startswith('pq-io') for name in digests.threads), digests.threads


class _DigestProbe:
    def __init__(self, monkeypatch, case):
        watch = {str(row[field]) for row in case.rows for field in ('wire', 'render')}
        self.paths, self.threads = [], set()
        lock = threading.Lock()
        real = hashlib.file_digest

        def probe(handle, digest):
            if str(handle.name) in watch:
                with lock:
                    self.paths.append(str(handle.name))
                    self.threads.add(threading.current_thread().name)
            return real(handle, digest)

        monkeypatch.setattr(hashlib, 'file_digest', probe)


def _touch_ctime(path):
    before = path.stat()
    link = path.with_suffix(path.suffix + '.hl')
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        os.link(path, link)
        link.unlink()
        after = path.stat()
        if after.st_ctime_ns != before.st_ctime_ns:
            assert after.st_mtime_ns == before.st_mtime_ns
            return
    pytest.fail(f'Hard-link removal did not change ctime for {path}')


def _drift_every_wire(case):
    wires = [Path(row['wire']) for row in case.rows]
    for wire in wires:
        _touch_ctime(wire)
    return wires


def test_drifted_selected_wires_are_rehashed_through_the_engine(tmp_path, monkeypatch, engine, encoder_proof):
    case = _rooted_case(tmp_path, monkeypatch, encoder_proof)
    wires = _drift_every_wire(case)
    assert len(wires) >= 2
    digests = _DigestProbe(monkeypatch, case)
    jce.FENCE_REHASHED.clear()
    manifest = case.build()
    _read_through_engine(engine, digests, wires)
    assert sorted(digests.paths) == sorted(str(w) for w in wires), 'each drifted wire hashed exactly once'
    assert jce.FENCE_REHASHED == {'selected current wire fence': len(wires)}
    assert set(manifest['encoder_adoptions']) == {row['qname'] for row in case.rows}


def test_a_mismatched_selected_rehash_refuses_and_names_the_file(tmp_path, monkeypatch, encoder_proof):
    case = _rooted_case(tmp_path, monkeypatch, encoder_proof)
    wires = _drift_every_wire(case)
    bad = wires[-1]
    before = bad.stat()
    body = bytearray(bad.read_bytes())
    body[-1] ^= 1
    bad.write_bytes(bytes(body))
    os.utime(bad, ns=(before.st_atime_ns, before.st_mtime_ns))
    _DigestProbe(monkeypatch, case)
    with pytest.raises(ValueError, match=re.escape(str(bad))) as refused:
        case.build()
    assert 'content re-hash after stat drift' in str(refused.value)


def test_a_selected_size_change_refuses_without_hashing(tmp_path, monkeypatch, encoder_proof):
    case = _rooted_case(tmp_path, monkeypatch, encoder_proof)
    wires = _drift_every_wire(case)
    with open(wires[0], 'ab') as handle:
        handle.write(b'grown')
    digests = _DigestProbe(monkeypatch, case)
    with pytest.raises(ValueError, match='selected current wire fence differs'):
        case.build()
    assert str(wires[0]) not in digests.paths, 'a size change must refuse before any hash'


def test_an_undigested_selected_render_drift_keeps_the_strict_fence(tmp_path, monkeypatch, encoder_proof):
    case = _rooted_case(tmp_path, monkeypatch, encoder_proof)
    render = Path(case.rows[0]['render'])
    _touch_ctime(render)
    digests = _DigestProbe(monkeypatch, case)
    with pytest.raises(ValueError, match='selected current render fence differs'):
        case.build()
    assert str(render) not in digests.paths
