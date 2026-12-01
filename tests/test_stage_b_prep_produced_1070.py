"""Actual generator metadata publication under an immutable native declaration.

The execution context is an offline fixture. Every generated file, descriptor,
prewrite and application manifest is real; native execution is proved separately.
"""
import hashlib
import json
from pathlib import Path
import struct

import pytest

from prismaquant import stage_b_prep_io as io, native_results
from prismaquant.stage_a_produced_output import publish_document, read_bound_document
from produced_native_fixtures import selected_publications
from tools import regenerate_joint_quanta as regen, stage_b_preparation_submission as submission


def _json_file(root, name, data):
    path = root / name
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return str(path), hashlib.sha256(raw).hexdigest()


def _source_checkpoint(root, layers):
    root.mkdir()
    weight_map = {}
    for layer in layers:
        prefix = f'model.language_model.layers.{layer}.'
        tensors = [(prefix + 'norm.weight', 32), (prefix + 'mlp.weight', 8192)]
        if layer == 0:
            tensors.insert(0, ('model.language_model.embed_tokens.weight', 4096))
        if layer == 3:
            tensors.insert(0, ('model.language_model.layers.2.extra.weight', 16))
            tensors += [('model.language_model.norm.weight', 64), ('lm_head.weight', 4096)]
        shard = f'layer-{layer}.safetensors'
        header, offset = {}, 0
        for name, size in tensors:
            header[name] = {'dtype': 'U8', 'shape': [size], 'data_offsets': [offset, offset + size]}
            weight_map[name] = shard
            offset += size
        raw = json.dumps(header).encode()
        (root / shard).write_bytes(struct.pack('<Q', len(raw)) + raw + bytes(offset))
    _json_file(root, 'model.safetensors.index.json', {'weight_map': weight_map})


@pytest.fixture(scope='module')
def generator_inputs(tmp_path_factory):
    import torch
    from prepared_input_fixtures import LAYERS, _execution, _production_pkl, _render_files
    from prismaquant.joint_adjoint_checkpoints import exact_entry_record, write_adjoint_checkpoint
    from prismaquant.joint_layer_quanta import ADJOINT_CAPTURE_SCHEMA
    from prismaquant.perturbed_x_cache import write_exact_activation_cache_entry

    root = tmp_path_factory.mktemp('stage-b-inputs')
    model, calib = root / 'model', root / 'calib.pt'
    _source_checkpoint(model, LAYERS)
    calib.write_bytes(bytes(512))
    head = model / 'head.bin'
    head.write_bytes(b'\x01' * 100)
    files = _render_files(root)
    cache = _production_pkl(root, files)
    plan, plan_sha = _json_file(root, 'plan.json', {
        'output_root': str(root / 'campaign'), 'model': str(model),
        'distributed_campaign': {}, 'execution': _execution(),
        'calibration_input': {'path': str(calib), 'sha256': 'a' * 64}})
    prepared, prepared_sha = _json_file(root, 'prepared.json', {
        'formats_by_qname': {name: [fmt] for name, fmt in files},
        'production_cache': {'path': str(cache), 'sha256': hashlib.sha256(cache.read_bytes()).hexdigest()}})
    entries = [{'path': str(head), 'offset': 0, 'bytes': 100, 'sha256': None}]
    phases = [{'name': 'head', 'bytes': 100, 'cumulative_bytes': 100}]
    scope = {'fixture': 'exec-cli'}
    for layer in LAYERS:
        entries.append({'path': str(model / f'layer-{layer}.safetensors'),
                        'offset': 0, 'bytes': 200, 'sha256': None})
        phases.append({'name': f'layer-{layer}', 'bytes': 200, 'cumulative_bytes': 300 + 200 * layer})
    parent, parent_sha = _json_file(root, 'parent.json', {
        'schema': 'prismaquant.prismabuild.data_manifest.v1', 'produced_by': {'plan': plan},
        'mount_prefix': '/mnt/shared', 'entries': entries, 'entry_count': len(entries),
        'total_bytes': phases[-1]['cumulative_bytes'],
        'annotations': {'campaign_scope': scope, 'layers': LAYERS, 'phases': phases,
                        'argv': ['python3', '-m', 'prismaquant.joint_adjoint_capture',
                                 '--prepared', prepared, '--prepared-sha256', prepared_sha]}})
    derivation, _ = _json_file(root, 'derivation.json', {'chunk_target_bytes': 200,
        'stride': 2, 'ram_window_gib': 160, 'max_resident_consumers': 2})
    partition, _ = _json_file(root, 'partition.json', {'windows_by_layer': dict.fromkeys(LAYERS, 2)})
    adjoint = root / 'adjoint-space'
    entry_dir = adjoint / 'entries'
    entry_dir.mkdir(parents=True)
    session = {'generation': 'fixture-gen-862', 'run_identity_sha256': 'cd' * 32}
    batches = range(3)
    zeros = torch.zeros(2, 4)
    boundaries = {}
    for layer in LAYERS:
        boundaries[str(layer)] = []
        for batch in batches:
            slot = f'boundary-{batch}-{layer}'
            ref = write_exact_activation_cache_entry(
                entry_dir, f'{slot}-at-{layer}', zeros,
                identity={'session': session, 'slot': slot, 'kind': 'boundary',
                          'coordinates': {'batch': batch, 'boundary': layer, 'probe': None}},
                max_tensor_bytes=1 << 20, max_file_bytes=1 << 20)
            boundaries[str(layer)].append(exact_entry_record(ref))
    keys = [(probe, batch) for probe in range(2) for batch in batches]
    checkpoints = [write_adjoint_checkpoint(
        adjoint, boundary=layer, session=dict(session, kind='adjoint_checkpoint'),
        cotangents=dict.fromkeys(keys, zeros),
        shared_adjoint={key: {'scale': 1.0} for key in keys},
        shared_pass={batch: {'mask': [0, 1]} for batch in batches}) for layer in (2, 4)]
    receipt, _ = _json_file(adjoint, 'adjoint-capture.json', {
        'schema': ADJOINT_CAPTURE_SCHEMA, 'status': 'complete', 'checkpoints': checkpoints,
        'run_identity': {'plan_sha256': plan_sha, 'prepared_sha256': prepared_sha,
                         'campaign_scope': scope},
        'stride': {'value': 2, 'source': None, 'boundaries': [4, 2], 'max_chain_layers': 1},
        'boundary_storage': {'session': session, 'directory': str(entry_dir),
                             'policy': {'prefetch_batches': 2}}, 'boundary_entries': boundaries})
    return root, ('--plan', plan, '--plan-sha256', plan_sha, '--prepared', prepared,
                  '--prepared-sha256', prepared_sha, '--parent-manifest', parent,
                  '--parent-manifest-sha256', parent_sha, '--derivation', derivation,
                  '--partition', partition, '--adjoint-receipt', receipt,
                  '--executable-readsets', '--source-layers-prefix', 'model.layers.')


@pytest.fixture
def generator_run(tmp_path, monkeypatch, generator_inputs):
    root, inputs = generator_inputs
    metadata = tmp_path / 'metadata-generation'
    out = tmp_path / 'submission'
    argv = [*inputs, '--metadata-root', str(metadata)]
    assert submission.main(['regenerate', *argv, '--out', str(out), '--mount-prefix', str(root)]) == 0
    declaration = json.loads((out / 'template.json').read_bytes())
    return metadata, [*argv, '--produced-output'], admitted_owner(tmp_path, declaration, monkeypatch)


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


def _files_under(root):
    return {str(path): path.read_bytes() for path in root.rglob('*') if path.is_file()}


def test_the_generator_commits_every_file_it_writes(generator_run):
    metadata, argv, producer = generator_run
    io.reset_preparation_publications_for_tests()
    try:
        assert regen.main(argv) == 0
        publication = io._BOUND[producer['launch_sha256']]
        assert [batch['kind'] for batch in publication.batches] == ['manifests', 'records']
        index_path = Path(producer['record_dir']) / 'produced' / 'index.json'
        assert index_path.is_file()
        entries = [entry for batch in publication.batches
            for entry in read_bound_document(batch['ref'])['entries']]
        written = _files_under(metadata)
        assert written and {entry['path'] for entry in entries} == set(written)
        for entry in entries:
            raw = written[entry['path']]
            assert entry['bytes'] == len(raw)
            assert entry['sha256'] == hashlib.sha256(raw).hexdigest()
        before = list(publication.batches)
        assert regen.main(argv) == 0
        assert publication.batches == before and _files_under(metadata) == written
    finally:
        io.reset_preparation_publications_for_tests()


def test_composed_generator_defers_finalization_until_launch_recipe(generator_run):
    from prismaquant.stage_a_produced_output import decode_produced_document
    metadata, argv, producer = generator_run
    io.reset_preparation_publications_for_tests()
    try:
        assert regen.main(argv, finalize_publication=False) == 0
        publication = io._BOUND[producer['launch_sha256']]
        index_path = Path(producer['record_dir']) / 'produced' / 'index.json'
        assert not index_path.exists()
        generated = _files_under(metadata)
        assert generated and (metadata / 'records' / 'records.json').is_file()
        launch = metadata / 'launch.json'
        payload = b'{"known": "enclosing preparation launch"}\n'
        assert io.publish_files(publication, 'launch', [(launch, payload, 'launch')]) == [launch]
        publication.finalize(Path(producer['record_dir']) / 'produced-result.json')
        index = decode_produced_document(index_path.read_bytes())
        assert index['groups'] == [publication.publication._groups[key]
                                  for key in sorted(publication.publication._groups)]
        entries = [entry for binding in index['groups']
                   for entry in read_bound_document(binding)['entries']]
        expected = {**generated, str(launch): payload}
        assert {entry['path'] for entry in entries} == set(expected)
        for entry in entries:
            raw = expected[entry['path']]
            assert Path(entry['path']).read_bytes() == raw
            assert entry['sha256'] == hashlib.sha256(raw).hexdigest()
            assert entry['bytes'] == len(raw)
    finally:
        io.reset_preparation_publications_for_tests()


def test_a_bound_publication_refuses_before_writing(tmp_path, monkeypatch):
    metadata = tmp_path / 'metadata'
    declaration = io.build_preparation_template(metadata_root=metadata,
        payload_max_bytes=io.preparation_payload_ceiling(1))
    admitted_owner(tmp_path, declaration, monkeypatch)
    io.reset_preparation_publications_for_tests()
    try:
        with pytest.raises(io.PreparationPublicationRefused, match='metadata root differs'):
            io.bind_preparation_publication(tmp_path / 'elsewhere', required=True)
        publication = io.bind_preparation_publication(metadata, required=True)
        assert io.bind_preparation_publication(metadata, required=True) is publication
        outside = tmp_path / 'outside.json'
        with pytest.raises(io.PreparationPublicationRefused, match="outside the template"):
            io.publish_files(publication, 'stray', [(outside, b'known bytes', 'stray')])
        assert not outside.exists()
        metadata.mkdir()
        inside = metadata / 'a.json'
        assert io.publish_files(publication, 'one', [(inside, b'independent A', 'a')]) == [inside]
        assert inside.read_bytes() == b'independent A'
        with pytest.raises(io.PreparationPublicationRefused, match='once per launch'):
            io.publish_files(publication, 'one', [(metadata / 'b.json', b'independent B', 'b')])
        assert not (metadata / 'b.json').exists()
    finally:
        io.reset_preparation_publications_for_tests()


@pytest.mark.parametrize('replace', [False, True])
def test_preparation_retains_first_writer_identity_until_commit(tmp_path, monkeypatch, replace):
    from prismaquant import cost_stage_checkpoint as writer
    from prismaquant.stage_a_produced_output import BoundaryProducedPublicationFailed
    metadata = tmp_path / 'metadata'
    declaration = io.build_preparation_template(metadata_root=metadata,
        payload_max_bytes=io.preparation_payload_ceiling(1))
    admitted_owner(tmp_path, declaration, monkeypatch)
    io.reset_preparation_publications_for_tests()
    actual = writer.publish_new_bytes
    saved = metadata / 'first-original'
    def publish(path, payload, **kwargs):
        result = actual(path, payload, **kwargs)
        if replace and path.name == 'first.json':
            path.rename(saved)
            path.write_bytes(payload)
        return result
    monkeypatch.setattr(writer, 'publish_new_bytes', publish)
    files = [(metadata / 'first.json', b'independent metadata one', 'first'),
             (metadata / 'second.json', b'independent metadata two', 'second')]
    try:
        publication = io.bind_preparation_publication(metadata, required=True)
        if replace:
            with pytest.raises(BoundaryProducedPublicationFailed, match='writer destination identity changed'):
                io.publish_files(publication, 'known', files)
            assert saved.read_bytes() == files[0][0].read_bytes() == files[0][1]
            assert not publication.publication._groups
        else:
            assert io.publish_files(publication, 'known', files) == [path for path, _, _ in files]
            rows = read_bound_document(publication.batches[0]['ref'])['entries']
            assert [Path(row['path']).read_bytes() for row in rows] == [raw for _, raw, _ in files]
            assert [row['sha256'] for row in rows] == [hashlib.sha256(raw).hexdigest() for _, raw, _ in files]
    finally:
        io.reset_preparation_publications_for_tests()


@pytest.mark.parametrize('replacement', ['directory', 'symlink'])
def test_preparation_parent_replacement_precedes_second_write(tmp_path, monkeypatch, replacement):
    from prismaquant import cost_stage_checkpoint as writer
    metadata = tmp_path / 'metadata'
    declaration = io.build_preparation_template(metadata_root=metadata,
        payload_max_bytes=io.preparation_payload_ceiling(1))
    admitted_owner(tmp_path, declaration, monkeypatch)
    io.reset_preparation_publications_for_tests()
    original, foreign = tmp_path / 'original', tmp_path / 'foreign'
    foreign.mkdir()
    (foreign / 'sentinel').write_bytes(b'foreign bytes')
    actual = writer.publish_new_bytes
    before = {}
    def publish(path, payload, **kwargs):
        result = actual(path, payload, **kwargs)
        if path.name == 'first.json':
            metadata.rename(original)
            if replacement == 'directory':
                metadata.mkdir()
                (metadata / 'sentinel').write_bytes(b'replacement bytes')
            else:
                metadata.symlink_to(foreign, target_is_directory=True)
            before.update(original=_files_under(original), foreign=_files_under(foreign), replaced=_files_under(metadata))
        return result
    monkeypatch.setattr(writer, 'publish_new_bytes', publish)
    try:
        publication = io.bind_preparation_publication(metadata, required=True)
        with pytest.raises((OSError, ValueError, RuntimeError)):
            io.publish_files(publication, 'known', [(metadata / 'first.json', b'first', 'first'),
                                                   (metadata / 'second.json', b'second', 'second')])
        assert not publication.publication._groups and before
        assert _files_under(original) == before['original']
        assert _files_under(foreign) == before['foreign']
        assert _files_under(metadata) == before['replaced']
    finally:
        io.reset_preparation_publications_for_tests()
