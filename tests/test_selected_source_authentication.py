"""Selected capture reuse authenticates consumed source objects, once per row."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from prismaquant import tessera_calibration_forward as calibration_forward
from prismaquant import tessera_campaign_selection as campaign_selection
import os
import sys
from safetensors.torch import save_file


def selected_source_fixture(monkeypatch, tmp_path, *, priced=False):
    """One selected-source campaign on CPU: a real shard reader, a real capture.

    Returns the campaign module, the full selected argv (streaming, units,
    census, capture and its hash), and the observation lists the
    authentication test reads.  ``priced`` gives the unit a one-rung menu so
    the run encodes and journals one anchor instead of stopping at the
    empty-menu refusal.
    """
    import prismaquant
    from safetensors.torch import save_file
    from prismaquant import autoscale, cost_streaming, layer_streaming
    from prismaquant import tessera_calibration_cache as cc
    from test_tessera_campaign_resume import _main_fixture, UNIT

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    campaign, _, argv, model, inputs = _main_fixture(monkeypatch, tmp_path, priced=priced, out_features=32)
    model.config = SimpleNamespace(_attn_implementation='eager')
    model.lm_head = torch.nn.Linear(256, 32, bias=False, dtype=torch.bfloat16)
    selected = model.model.layers[0].proj.weight.detach().clone()
    source = tmp_path/'source'
    source.mkdir()
    (source/'config.json').write_text('{}')
    tensors = {
        'head.safetensors': {'lm_head.weight': model.lm_head.weight.detach().clone()},
        'selected.safetensors': {UNIT+'.weight': selected},
        'unused.safetensors': {'unused.weight': torch.zeros(1024, 1024, dtype=torch.bfloat16)},
    }
    weight_map = {}
    for name, values in tensors.items():
        save_file(values, str(source/name))
        weight_map.update(dict.fromkeys(values, name))
    (source/'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))
    version = importlib.metadata.version('transformers')
    contract = dict(schema='prismaquant.streaming_initialization.v1',
        scope='streamed_text_source_forward', status='completed',
        transformers_version=version, model_class='SyntheticSource',
        dtype='torch.bfloat16', layers_prefix='model.layers.', num_layers=1,
        persistent_tensors=2, derived_buffers=0,
        state_sha256='a'*64, source_map_sha256='b'*64)
    calibration = campaign.th.calibration_identity(inputs['text'], inputs['tokens'], fit_tokens=4,
        source='wikitext-2-raw-v1/train', split_role='calibration', model=str(source),
        seed=0, nsamples=32, seqlen=512, fit_tokens_min=4)
    census = campaign.calibration_census({UNIT:4}, {UNIT:3.},
        args=SimpleNamespace(model=str(source), nsamples=32, seqlen=512, seed=0, layer_stride=1),
        groups={'u:'+UNIT:[UNIT]}, dense_targets=[UNIT], expert_targets=[],
        shapes={UNIT:[32,256]}, identity=calibration, model_load_contract=contract,
        attention_implementation='eager', capture_runtime=dict(torch=torch.__version__,
            cuda=torch.version.cuda, transformers=version))
    census_path = tmp_path/'census.json'
    census_path.write_text(json.dumps(census))
    canonical = cc.capture_identity(census_path, calibration=calibration, max_act_rows=4,
        model_load_contract=contract, attention_implementation='eager')
    complete = cc.publish_capture(tmp_path/'capture', census_path=census_path,
        identity=canonical, acts={UNIT:inputs['rows']}, hessians={UNIT:inputs['hessian']},
        counts=census['counts'], maxima=census['max_abs'])
    manifest_before = Path(complete['path']).read_bytes()
    copied, hashed, identities = [], [], []
    original_hash, original_identity = cc.sha256, cc.capture_identity

    def counting_hash(path, **kwargs):
        if Path(path).suffix == '.safetensors':
            hashed.append((Path(path).name, Path(path).stat().st_size))
        return original_hash(path, **kwargs)

    def record_identity(*args, **kwargs):
        result = original_identity(*args, **kwargs)
        identities.append(result)
        return result

    def build(*_args, **kwargs):
        # Keep the public campaign orchestration, and the actual shard reader.
        # Only model construction is the existing small orchestration fixture.
        authentication = kwargs.get('source_authentication')
        owned = {} if authentication is None else {'source_authentication': authentication}
        shards, keys = layer_streaming._build_weight_map(str(source), **owned)
        layer_streaming._materialize(model, ['lm_head.'], shards, keys,
            torch.device('cpu'), torch.bfloat16, **owned)

        def snapshot(names, **_kwargs):
            assert names == [UNIT]
            values = layer_streaming._read_layer_to_device('model.layers.0.', shards, keys,
                torch.bfloat16, torch.device('cpu'), **owned)
            value = values[UNIT+'.weight'].clone()
            copied.append(value)
            return {UNIT:value}, dict(schema='prismaquant.selected_source_weights.v1',
                source_forward_count=0)

        return SimpleNamespace(model=model, snapshot_selected_weights=snapshot, shutdown=lambda: None)

    monkeypatch.setattr(cc, 'sha256', counting_hash)
    monkeypatch.setattr(cc, 'capture_identity', record_identity)
    monkeypatch.setattr(cost_streaming, 'build_streamed_causal_lm', build)
    monkeypatch.setattr(autoscale, 'selected_anchor_resources', lambda *a, **k: dict(
        memory_bytes=1024**3, selected_source_weight_bytes=selected.numel()*2,
        # The campaign builds the encoder memo with the capacity the plan
        # charged for, so a stub plan publishes one too.
        encoder_memo_capacity=1,
        phases={'resident_anchors': {'factorization_scratch_bytes': 4*256**2*4}}))
    monkeypatch.setattr(calibration_forward, 'capture_activation_statistics', lambda *a, **k: pytest.fail('repeated forward'))
    selection = tmp_path/'selection.json'
    selection.write_text(json.dumps(dict(schema=campaign_selection.UNITS_SCHEMA,
        groups=[dict(key='u:'+UNIT, members=[UNIT])])) )
    argv[argv.index('--model')+1] = str(source)
    argv[argv.index('--hessian')+1] = 'require'
    selected_argv = [*argv, '--attention-implementation', 'eager', '--streaming',
        '--streaming-cache-headroom-gb', '0', '--units', str(selection),
        '--calibration-census', str(census_path), '--calibration-cache', complete['path'],
        '--calibration-cache-sha256', complete['sha256'], '--nsamples', '32',
        '--seqlen', '512', '--layer-stride', '1', '--max-act-rows', '4']
    state = dict(copied=copied, hashed=hashed, identities=identities, selected=selected,
                 canonical=canonical, complete=complete, manifest_before=manifest_before,
                 source=source)
    return campaign, selected_argv, state


def test_selected_campaign_hashes_only_consumed_shards_and_preserves_identity(
    monkeypatch, tmp_path,
):
    """The public selected path must not hash an untouched payload shard."""
    campaign, selected_argv, state = selected_source_fixture(monkeypatch, tmp_path)
    copied, hashed, identities = state['copied'], state['hashed'], state['identities']
    selected, canonical, complete = state['selected'], state['canonical'], state['complete']
    manifest_before, source = state['manifest_before'], state['source']
    assert campaign.main([*selected_argv, '--campaign-identity-bytes', '1048576']) == campaign.EXIT_EMPTY_MENU
    assert copied and torch.equal(copied[0], selected)
    assert identities and all(value == canonical for value in identities)
    assert hashlib.sha256(Path(complete['path']).read_bytes()).hexdigest() == complete['sha256']
    assert Path(complete['path']).read_bytes() == manifest_before
    expected = sorted((name, (source/name).stat().st_size)
        for name in ('head.safetensors', 'selected.safetensors'))
    print({'hashed_shards': hashed, 'hashed_payload_bytes': sum(size for _,size in hashed),
           'required_payload_bytes': sum(size for _,size in expected)})
    assert sorted(hashed) == expected


@pytest.fixture
def complete_source(tmp_path):
    from safetensors.torch import save_file
    from prismaquant import tessera_calibration_cache as cc
    root = tmp_path/'model'
    root.mkdir()
    (root/'config.json').write_text('{}')
    (root/'chat_template.jinja').write_text('immutable auxiliary')
    tensors = {'head.safetensors': {'lm_head.weight': torch.ones(2, 2)},
        'selected.safetensors': {'model.layers.0.a.weight': torch.arange(4.).reshape(2, 2),
                                 'model.layers.0.b.weight': torch.ones(2, 2)*3},
        'unused.safetensors': {'model.layers.1.a.weight': torch.ones(2, 2)*9}}
    mapping = {}
    for name, values in tensors.items():
        save_file(values, str(root/name))
        mapping.update(dict.fromkeys(values, name))
    (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map': mapping}))
    version = importlib.metadata.version('transformers')
    contract = dict(schema='prismaquant.streaming_initialization.v1',
        scope='streamed_text_source_forward', status='completed', transformers_version=version,
        model_class='SyntheticSource', dtype='torch.bfloat16', layers_prefix='model.layers.',
        num_layers=2, persistent_tensors=4, derived_buffers=0,
        state_sha256='a'*64, source_map_sha256='b'*64)
    source = dict(files={name: cc.sha256(root/name) for name in tensors}, tensors=mapping,
        config_sha256=cc.sha256(root/'config.json'),
        auxiliary_sha256={'chat_template.jinja': cc.sha256(root/'chat_template.jinja')})
    census = dict(model=str(root), model_load_contract=contract,
        capture_runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=version),
        attention_implementation='eager', nsamples=2, seqlen=2, seed=0, layer_stride=1,
        counts={'a':2}, max_abs={'a':3.}, unit_shapes={'a':[2,2]},
        anchor_groups={'u:a':['a']}, expert_projection={'producer': {'source':source}})
    census_path = tmp_path/'census.json'
    census_path.write_text(json.dumps(census))
    canonical = cc.capture_identity(census_path, calibration={'fit_ids_sha256':'draw'},
        max_act_rows=2, model_load_contract=contract, attention_implementation='eager')
    capture = cc.publish_capture(tmp_path/'capture', census_path=census_path, identity=canonical,
        acts={'a':torch.ones(2,2)}, hessians={'a':torch.eye(2)},
        counts=census['counts'], maxima=census['max_abs'])
    kwargs = dict(census_path=census_path, capture_path=capture['path'],
        expected_sha256=capture['sha256'], model=str(root), max_act_rows=2,
        attention_implementation='eager', calibration_parameters=dict(nsamples=2,seqlen=2,seed=0))
    return SimpleNamespace(root=root, census=census, canonical=canonical, kwargs=kwargs,
                           tensors=tensors, capture=capture)


def _mutate_preserving_mtime(path):
    import os
    before = path.stat()
    with path.open('r+b') as handle:
        handle.seek(-1, 2)
        old = handle.read(1)
        handle.seek(-1, 2)
        handle.write(bytes([old[0] ^ 1]))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def test_complete_source_finish_reuses_authenticated_shard_and_refuses_mutation(
    complete_source, monkeypatch,
):
    """A joint prepare may defer a SHA, but must finish the complete roster."""
    from safetensors import safe_open
    from prismaquant import tessera_calibration_cache as cc

    f = complete_source
    hashed = []
    original = cc.sha256

    def count(path, **kwargs):
        hashed.append(Path(path).name)
        return original(path, **kwargs)

    with cc.authenticate_selected_capture_source(**f.kwargs) as owner:
        monkeypatch.setattr(cc, 'sha256', count)
        with owner.safe_open(safe_open, f.root/'selected.safetensors', framework='pt') as handle:
            handle.get_tensor('model.layers.0.a.weight')
        receipt = owner.authenticate_complete_source()
        assert sorted(row['name'] for row in receipt['verified_files']) == sorted(
            [*f.tensors, 'config.json', 'model.safetensors.index.json',
             'chat_template.jinja'])
        assert hashed.count('selected.safetensors') == 1
        assert hashed.count('unused.safetensors') == 1
        assert receipt['metadata_only_shards'] == []

    owner = cc.authenticate_selected_capture_source(**f.kwargs)
    _mutate_preserving_mtime(f.root/'unused.safetensors')
    try:
        with pytest.raises(RuntimeError, match='changed during consumption|content differs'):
            owner.authenticate_complete_source()
    finally:
        with pytest.raises(RuntimeError, match='changed during consumption|content differs'):
            owner.close()


def test_legacy_adopted_source_proof_hashes_once_on_use(
    complete_source, monkeypatch, tmp_path,
):
    """A legacy proof binds the expected digest for one live index pass."""
    from safetensors import safe_open
    from prismaquant import streamed_identity_cache
    from prismaquant import tessera_calibration_cache as cc

    f = complete_source
    shards = []
    fingerprints = []
    for name in sorted(f.tensors):
        path = f.root / name
        stat = path.stat()
        shards.append({'path': str(path), 'size': stat.st_size,
                       'sha256': cc.sha256(path)})
        fingerprints.append({'path': str(path), 'device': stat.st_dev,
                             'inode': stat.st_ino, 'size': stat.st_size,
                             'mtime_ns': stat.st_mtime_ns,
                             'ctime_ns': stat.st_ctime_ns})
    identity = {'shards': shards,
                'checkpoint_weight_map': {name: path for name, path in
                                          json.loads((f.root/'model.safetensors.index.json').read_text())['weight_map'].items()}}
    cache = tmp_path / 'source-identity.json'
    cache_record = {'identity': identity, 'fingerprints': fingerprints}
    cache.write_text(json.dumps(cache_record))
    monkeypatch.setattr(streamed_identity_cache, '_read_streamed_model_identity_cache',
                        lambda *_a, **_k: (cache_record, identity))
    monkeypatch.setattr(streamed_identity_cache, '_local_checkpoint_shards',
                        lambda *_a, **_k: (identity['checkpoint_weight_map'],
                                           [Path(row['path']) for row in shards]))
    original = cc.sha256
    hashed = []

    def count(path, **kwargs):
        hashed.append(Path(path).name)
        return original(path, **kwargs)

    with cc.authenticate_selected_capture_source(**f.kwargs) as owner:
        monkeypatch.setattr(cc, 'sha256', count)
        assert owner.adopt_streamed_identity_cache(cache) == len(shards)
        with owner.safe_open(safe_open, f.root/'selected.safetensors', framework='pt') as handle:
            handle.get_tensor('model.layers.0.a.weight')
        receipt = owner.authenticate_complete_source()
        assert receipt['payload_bytes_hashed'] == (f.root/'selected.safetensors').stat().st_size
        assert all(row['proof_source'] == 'verified_streamed_identity_cache'
                   for row in receipt['verified_files']
                   if row['name'].endswith('.safetensors'))
        assert hashed == ['selected.safetensors']

    owner = cc.authenticate_selected_capture_source(**f.kwargs)
    _mutate_preserving_mtime(f.root/'selected.safetensors')
    try:
        with pytest.raises(RuntimeError, match='another object|changed'):
            owner.adopt_streamed_identity_cache(cache)
    finally:
        owner.close()


def test_the_owner_adopts_the_proof_its_pass_just_wrote(complete_source, monkeypatch, tmp_path):
    """PQ #1363: with no cache bound, the prepare hashed the source twice --
    once to write the identity cache and again in the owner's completion
    gate. The owner now adopts the cache the pass wrote, once, and the
    completion gate reads no payload bytes."""
    from prismaquant import streamed_identity_cache
    from prismaquant import tessera_calibration_cache as cc
    from prismaquant.tessera_joint_aura import _adopt_built_source_identity

    f = complete_source
    shards, fingerprints = [], []
    for name in sorted(f.tensors):
        path = f.root / name
        shards.append({'path': str(path), 'size': path.stat().st_size, 'sha256': cc.sha256(path)})
        fingerprints.append(streamed_identity_cache.stat_fingerprint(path, path.stat()))
    identity = {'shards': shards,
                'checkpoint_weight_map': json.loads(
                    (f.root/'model.safetensors.index.json').read_text())['weight_map']}
    cache = tmp_path / 'source-identity.json'
    cache_record = {'identity': identity, 'fingerprints': fingerprints}
    cache.write_text(json.dumps(cache_record))
    monkeypatch.setattr(streamed_identity_cache, '_read_streamed_model_identity_cache',
                        lambda *_a, **_k: (cache_record, identity))
    monkeypatch.setattr(streamed_identity_cache, '_local_checkpoint_shards',
                        lambda *_a, **_k: (identity['checkpoint_weight_map'],
                                           [Path(row['path']) for row in shards]))
    with cc.authenticate_selected_capture_source(**f.kwargs) as owner:
        assert _adopt_built_source_identity(owner, tmp_path / 'absent.json') == 0
        assert owner.adopted_identity_cache_sha256 is None
        assert _adopt_built_source_identity(owner, cache) == len(shards)
        assert owner.adopted_identity_cache_sha256 is not None
        assert _adopt_built_source_identity(owner, cache) == 0
        assert owner.authenticate_complete_source()['payload_bytes_hashed'] == 0


@pytest.mark.parametrize('fstype,shift,accepted', [
    ('nfs4', {'device': 2}, True),      # another mount of the same export
    ('ext4', {'device': 2}, False),     # a local device number binds the object
    ('nfs4', {'ctime_ns': 1}, False),   # same inode, another object
    ('nfs4', {'size': 1}, False),
])
def test_adoption_admits_another_nfs_mount_and_refuses_another_object(
    complete_source, monkeypatch, tmp_path, fstype, shift, accepted,
):
    """PQ #1363: a proof written on one host's mount of the pool is adoptable
    on another, whose st_dev differs, in certified mode. Any other field
    difference is refused. The owner uses the identity cache's own predicate."""
    from prismaquant import streamed_identity_cache
    from prismaquant import tessera_calibration_cache as cc

    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '0')
    monkeypatch.setattr(streamed_identity_cache, '_mount_filesystem_type', lambda _path: fstype)
    f = complete_source
    shards, fingerprints = [], []
    for name in sorted(f.tensors):
        path = f.root / name
        row = streamed_identity_cache.stat_fingerprint(path, path.stat())
        shards.append({'path': str(path), 'size': row['size'], 'sha256': cc.sha256(path)})
        fingerprints.append({key: value + shift.get(key, 0) if key != 'path' else value
                             for key, value in row.items()})
    identity = {'shards': shards,
                'checkpoint_weight_map': json.loads(
                    (f.root/'model.safetensors.index.json').read_text())['weight_map']}
    cache = tmp_path / 'source-identity.json'
    cache_record = {'identity': identity, 'fingerprints': fingerprints}
    cache.write_text(json.dumps(cache_record))
    monkeypatch.setattr(streamed_identity_cache, '_read_streamed_model_identity_cache',
                        lambda *_a, **_k: (cache_record, identity))
    monkeypatch.setattr(streamed_identity_cache, '_local_checkpoint_shards',
                        lambda *_a, **_k: (identity['checkpoint_weight_map'],
                                           [Path(row['path']) for row in shards]))
    with cc.authenticate_selected_capture_source(**f.kwargs) as owner:
        if accepted:
            assert owner.adopt_streamed_identity_cache(cache) == len(shards)
        else:
            with pytest.raises(RuntimeError, match='another object'):
                owner.adopt_streamed_identity_cache(cache)


@pytest.mark.parametrize('name', ['config.json', 'model.safetensors.index.json', 'chat_template.jinja'])
def test_metadata_tampering_refused_before_source_construction(complete_source, name):
    from prismaquant import tessera_calibration_cache as cc
    _mutate_preserving_mtime(complete_source.root/name)
    with pytest.raises(RuntimeError, match='content differs'):
        cc.authenticate_selected_capture_source(**complete_source.kwargs)


@pytest.mark.parametrize('change', ['missing_hash', 'wrong_hash', 'partial', 'missing_entry',
                                    'identity_units', 'census_draw', 'census_roster'])
def test_complete_capture_and_census_binding_fail_closed(complete_source, change):
    from prismaquant import tessera_calibration_cache as cc
    f = complete_source
    kwargs = dict(f.kwargs)
    if change == 'missing_hash':
        kwargs['expected_sha256'] = None
    elif change == 'wrong_hash':
        kwargs['expected_sha256'] = '0'*64
    elif change.startswith('census_'):
        census = dict(f.census)
        if change == 'census_draw':
            census['seed'] = 1
        else:
            census['unit_shapes'] = {'unknown':[2,2]}
        kwargs['census_path'].write_text(json.dumps(census))
    else:
        path = Path(kwargs['capture_path'])
        manifest = json.loads(path.read_text())
        if change == 'partial':
            manifest['status'] = 'capturing'
        elif change == 'missing_entry':
            manifest['entries'].clear()
        else:
            manifest['identity']['units']['a'] = [4,2]
        path.write_text(json.dumps(manifest))
        kwargs['expected_sha256'] = cc.sha256(path)
    with pytest.raises(RuntimeError):
        cc.authenticate_selected_capture_source(**kwargs)


def test_new_source_roster_entry_is_not_accepted(complete_source):
    from prismaquant import tessera_calibration_cache as cc
    (complete_source.root/'new.json').write_text('{}')
    with pytest.raises(RuntimeError, match='roster changed'):
        cc.authenticate_selected_capture_source(**complete_source.kwargs)


def test_unconsumed_payload_is_not_hashed_but_later_consumption_is_refused(complete_source, monkeypatch):
    from safetensors import safe_open
    from prismaquant import tessera_calibration_cache as cc
    f = complete_source
    _mutate_preserving_mtime(f.root/'unused.safetensors')
    owner = cc.authenticate_selected_capture_source(**f.kwargs)
    try:
        hashed = []
        original = cc.sha256
        def count(path, **kwargs):
            hashed.append(Path(path).name)
            assert kwargs['file_descriptor'] >= 0
            return original(path, **kwargs)
        monkeypatch.setattr(cc, 'sha256', count)
        with owner.safe_open(safe_open, f.root/'unused.safetensors', framework='pt') as handle:
            assert handle.get_slice('model.layers.1.a.weight').get_shape() == [2,2]
        assert not hashed
        with owner.safe_open(safe_open, f.root/'selected.safetensors', framework='pt') as handle:
            assert torch.equal(handle.get_tensor('model.layers.0.a.weight'), f.tensors['selected.safetensors']['model.layers.0.a.weight'])
        assert owner.receipt()['payload_bytes_hashed'] == (f.root/'selected.safetensors').stat().st_size
        with pytest.raises(RuntimeError, match='content differs'):
            with owner.safe_open(safe_open, f.root/'unused.safetensors', framework='pt') as handle:
                handle.get_slice('model.layers.1.a.weight')[:]
        assert hashed == ['selected.safetensors', 'unused.safetensors']
        with pytest.raises(RuntimeError, match='verification failed'):
            owner.receipt()
    finally:
        with pytest.raises(RuntimeError, match='verification failed'):
            owner.close()


def test_threaded_shared_shard_hashes_once_and_preserves_read_bytes(complete_source, monkeypatch):
    import os
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from safetensors import safe_open
    from prismaquant import tessera_calibration_cache as cc
    f = complete_source
    with cc.authenticate_selected_capture_source(**f.kwargs) as owner:
        original, hashed = cc.sha256, []
        def count(path, **kwargs):
            fd = kwargs['file_descriptor']
            assert os.fstat(fd).st_ino == Path(path).stat().st_ino
            hashed.append((Path(path).name, fd))
            return original(path, **kwargs)
        monkeypatch.setattr(cc, 'sha256', count)
        barrier = threading.Barrier(8)
        def read(_index):
            with owner.safe_open(safe_open, f.root/'selected.safetensors', framework='pt') as handle:
                barrier.wait(timeout=10)
                a = handle.get_slice('model.layers.0.a.weight')[:].clone()
                b = handle.get_tensor('model.layers.0.b.weight').clone()
                return a, b
        with ThreadPoolExecutor(max_workers=8) as pool:
            values = list(pool.map(read, range(8)))
        for a, b in values:
            assert torch.equal(a, f.tensors['selected.safetensors']['model.layers.0.a.weight'])
            assert torch.equal(b, f.tensors['selected.safetensors']['model.layers.0.b.weight'])
        assert len(hashed) == 1
        row = next(row for row in owner.receipt()['verified_files'] if row['name'].endswith('.safetensors'))
        assert row['payload_reads'] == 16
        fd = hashed[0][1]
    with pytest.raises(OSError):
        os.fstat(fd)


def test_owned_descriptor_refuses_path_replacement_before_factory_returns(complete_source):
    import os
    from prismaquant.residency_shard_reader import DescriptorShardReader
    from prismaquant import tessera_calibration_cache as cc
    f = complete_source
    owner = cc.authenticate_selected_capture_source(**f.kwargs)
    path = f.root/'selected.safetensors'
    held, released = [], []
    class Tracked:
        def __init__(self, context):
            self.context = context
        def __exit__(self, *args):
            released.append(True)
            return self.context.__exit__(*args)
    def replace(alias, **kwargs):
        held.append(alias)
        assert os.path.samestat(os.fstat(alias), path.stat())
        replacement = f.root/'replacement.tmp'
        replacement.write_bytes(path.read_bytes())
        os.replace(replacement, path)
        return Tracked(DescriptorShardReader(alias, **kwargs))
    with pytest.raises(RuntimeError, match='changed during consumption'):
        owner.safe_open(replace, path, framework='pt')
    assert released == [True]
    assert owner._readers == 0
    with pytest.raises(RuntimeError, match='changed during consumption'):
        owner.close()
    with pytest.raises(OSError):
        os.fstat(held[0])


def test_mutation_after_hash_is_rejected_and_descriptors_close(complete_source, monkeypatch):
    import os
    from safetensors import safe_open
    from prismaquant import tessera_calibration_cache as cc
    f = complete_source
    owner = cc.authenticate_selected_capture_source(**f.kwargs)
    original, descriptors = cc.sha256, []
    def mutate(path, **kwargs):
        descriptors.append(kwargs['file_descriptor'])
        result = original(path, **kwargs)
        _mutate_preserving_mtime(Path(path))
        return result
    monkeypatch.setattr(cc, 'sha256', mutate)
    with pytest.raises(RuntimeError, match='changed during consumption'):
        with owner.safe_open(safe_open, f.root/'selected.safetensors', framework='pt') as handle:
            handle.get_tensor('model.layers.0.a.weight')
    with pytest.raises(RuntimeError, match='changed during consumption'):
        owner.close()
    assert descriptors
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_read_lease_prevents_close_and_slice_escape(complete_source):
    from safetensors import safe_open
    from prismaquant import tessera_calibration_cache as cc
    f = complete_source
    owner = cc.authenticate_selected_capture_source(**f.kwargs)
    with owner.safe_open(safe_open, f.root/'selected.safetensors', framework='pt') as handle:
        view = handle.get_slice('model.layers.0.a.weight')
        with pytest.raises(RuntimeError, match='active readers'):
            owner.close()
        assert torch.equal(view[:], f.tensors['selected.safetensors']['model.layers.0.a.weight'])
    with pytest.raises(RuntimeError, match='outside its read lease'):
        view[:]
    owner.close()
    owner.close()
    with pytest.raises(RuntimeError, match='closed'):
        owner.read_json(f.root/'config.json')


def test_unknown_source_path_refused_before_open(complete_source):
    from safetensors import safe_open
    from prismaquant import tessera_calibration_cache as cc
    f = complete_source
    with cc.authenticate_selected_capture_source(**f.kwargs) as owner:
        with pytest.raises(RuntimeError, match='absent from the sealed roster'):
            owner.safe_open(safe_open, f.root/'../other.safetensors', framework='pt')


def test_layer_reader_drains_other_owned_chunks_before_error(complete_source, monkeypatch):
    import threading
    import time
    from prismaquant.residency_shard_reader import DescriptorShardReader
    from prismaquant import layer_streaming as ls, tessera_calibration_cache as cc
    f = complete_source
    started, finished = threading.Event(), threading.Event()
    class Reader:
        def __init__(self, alias, **kwargs):
            self.context = DescriptorShardReader(alias, **kwargs)
        def __enter__(self):
            self.handle = self.context.__enter__()
            return self
        def __exit__(self, *args):
            return self.context.__exit__(*args)
        def get_tensor(self, name):
            if name.endswith('a.weight'):
                assert started.wait(timeout=5)
                raise RuntimeError('intentional first chunk failure')
            started.set()
            time.sleep(0.05)
            result = self.handle.get_tensor(name)
            finished.set()
            return result
    monkeypatch.setattr(ls, 'safe_open', Reader)
    monkeypatch.setattr(ls, 'layer_read_threads', lambda: 2)
    monkeypatch.setattr(ls, '_LAYER_READ_MIN_TENSORS', 1)
    owner = cc.authenticate_selected_capture_source(**f.kwargs)
    try:
        shards, keys = ls._build_weight_map(str(f.root), source_authentication=owner)
        with pytest.raises(RuntimeError, match='intentional first chunk failure'):
            ls._read_layer_to_device('model.layers.0.', shards, keys, torch.float32,
                torch.device('cpu'), source_authentication=owner)
        assert finished.is_set()
        assert owner._readers == 0
    finally:
        with pytest.raises(RuntimeError, match='intentional first chunk failure'):
            owner.close()


def test_projected_tensor_and_scale_readers_share_source_authentication(complete_source, monkeypatch):
    from prismaquant import layer_streaming as ls, tessera_calibration_cache as cc
    from prismaquant.tessera_expert_projection import source_unit_weight
    f = complete_source
    with cc.authenticate_selected_capture_source(**f.kwargs) as owner:
        original, hashed = cc.sha256, []
        def count(path, **kwargs):
            hashed.append(Path(path).name)
            return original(path, **kwargs)
        monkeypatch.setattr(cc, 'sha256', count)
        key = 'model.layers.0.a.weight'
        source = f.census['expert_projection']['producer']['source']
        unit = dict(source_tensor=key, rows=2, cols=2)
        for _ in range(2):
            weight = source_unit_weight(f.root, source, unit, source_authentication=owner)
            assert torch.equal(weight, f.tensors['selected.safetensors'][key])
        out = {'quantized': torch.ones(4,4)}
        scales = ls.Fp8ScaleInvMap({'quantized':(str(f.root/'unused.safetensors'),
            'model.layers.1.a.weight')}, block=(2,2))
        assert ls._apply_fp8_dequant_inplace(out, scales, torch.device('cpu'),
            source_authentication=owner) == 1
        assert torch.equal(out['quantized'], torch.ones(4,4)*9)
        assert hashed == ['selected.safetensors', 'unused.safetensors']


def test_metadata_read_lease_prevents_concurrent_close(complete_source, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from prismaquant import tessera_calibration_cache as cc
    f = complete_source
    with cc.authenticate_selected_capture_source(**f.kwargs) as owner:
        entered, resume = threading.Event(), threading.Event()
        original = cc.json.loads
        def blocked(handle):
            entered.set()
            assert resume.wait(timeout=5)
            return original(handle)
        monkeypatch.setattr(cc.json, 'loads', blocked)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(owner.read_json, f.root/'config.json')
            assert entered.wait(timeout=5)
            try:
                with pytest.raises(RuntimeError, match='active readers'):
                    owner.close()
            finally:
                resume.set()
            assert future.result(timeout=5) == {}


def test_manifest_hash_and_parse_use_the_same_bytes(complete_source, monkeypatch):
    from prismaquant import tessera_calibration_cache as cc
    f = complete_source
    path = Path(f.capture['path'])
    original = Path.read_bytes
    def swap_after_read(value):
        raw = original(value)
        if value == path:
            value.write_text('{"status":"untrusted replacement"}')
        return raw
    monkeypatch.setattr(Path, 'read_bytes', swap_after_read)
    manifest = cc.require_capture_contract(path, expected_sha256=f.capture['sha256'])
    assert manifest['identity'] == f.canonical
    assert manifest['status'] == 'complete'


def test_fifo_source_replacement_refuses_without_blocking(complete_source):
    import multiprocessing
    import os
    from prismaquant import tessera_calibration_cache as cc
    f = complete_source
    path = f.root/'selected.safetensors'
    path.unlink()
    os.mkfifo(path)
    # A forked, owned probe makes a blocking-open regression bounded too.
    context = multiprocessing.get_context('fork')
    outcomes = context.Queue()
    def open_source():
        owner = cc.CaptureSourceAuthentication(f.root, f.canonical,
            f.census['expert_projection']['producer']['source'], manifest_sha256=f.capture['sha256'])
        try:
            owner.file_stat(path)
        except RuntimeError as exc:
            outcomes.put(str(exc))
        finally:
            owner.close()
    process = context.Process(target=open_source)
    process.start()
    process.join(timeout=2)
    hung = process.is_alive()
    if hung:
        process.terminate()
        process.join(timeout=5)
    try:
        assert not hung, 'source open blocked on a FIFO before regular-file validation'
        assert process.exitcode == 0
        assert 'regular file' in outcomes.get(timeout=2)
    finally:
        outcomes.close()
        outcomes.join_thread()


@pytest.mark.parametrize('failure', ['enter', 'exit'])
def test_underlying_context_failure_releases_read_lease(complete_source, failure):
    from prismaquant import tessera_calibration_cache as cc
    f = complete_source
    calls = []
    class Failing:
        def __init__(self, *_args, **_kwargs):
            pass
        def __enter__(self):
            calls.append('enter')
            if failure == 'enter':
                raise RuntimeError('context enter failure')
            return self
        def __exit__(self, *_args):
            calls.append('exit')
            if failure == 'exit':
                raise RuntimeError('context exit failure')
    owner = cc.authenticate_selected_capture_source(**f.kwargs)
    with pytest.raises(RuntimeError, match=f'context {failure} failure'):
        with owner.safe_open(Failing, f.root/'selected.safetensors', framework='pt'):
            pass
    assert calls == ['enter', 'exit']
    assert owner._readers == 0
    with pytest.raises(RuntimeError, match=f'context {failure} failure'):
        owner.close()


@pytest.mark.parametrize('failure', ['body', 'completion'])
def test_owner_keeps_the_first_failure(complete_source, failure):
    from safetensors import safe_open
    from prismaquant import tessera_calibration_cache as cc

    f = complete_source
    owner = cc.authenticate_selected_capture_source(**f.kwargs)
    first = RuntimeError('first source failure')

    def refuse(_label):
        raise first

    with pytest.raises(RuntimeError) as caught:
        if failure == 'body':
            with owner.safe_open(safe_open, f.root/'selected.safetensors', framework='pt'):
                raise first
        else:
            owner.resource_check = refuse
            owner.authenticate_complete_source()
    assert caught.value is first
    for operation in (owner.receipt, owner.require_unchanged, owner.close, owner.close):
        with pytest.raises(RuntimeError, match='first source failure'):
            operation()


def test_legitimate_hf_style_source_symlink_preserves_authentication(complete_source, tmp_path):
    from safetensors import safe_open
    from prismaquant import tessera_calibration_cache as cc
    f = complete_source
    path = f.root/'selected.safetensors'
    blob = tmp_path/'hub-blob'
    path.rename(blob)
    path.symlink_to(blob)
    with cc.authenticate_selected_capture_source(**f.kwargs) as owner:
        with owner.safe_open(safe_open, path, framework='pt') as handle:
            value = handle.get_tensor('model.layers.0.a.weight')
            assert torch.equal(value, f.tensors['selected.safetensors']['model.layers.0.a.weight'])
        assert owner.receipt()['payload_bytes_hashed'] == blob.stat().st_size


def test_page_advice_keeps_the_authenticated_descriptor_leased(tmp_path, monkeypatch):
    import os
    from safetensors import safe_open
    from safetensors.torch import save_file
    from prismaquant import layer_streaming as ls, tessera_calibration_cache as cc

    page = os.sysconf('SC_PAGE_SIZE')
    path = tmp_path / 'weights.safetensors'
    weights = torch.arange(4 * page, dtype=torch.uint8)
    save_file({'w': weights}, path)
    assert 0 < path.stat().st_size - weights.numel() < page
    with cc.CaptureSourceAuthentication.recording(tmp_path, {}) as owner:
        expected = owner.file_stat(path)
        with pytest.raises(RuntimeError, match='not been authenticated'):
            ls._advise_consumed_safetensors_pages(path, ['w'], expected, owner)
        with owner.safe_open(safe_open, path, framework='pt') as reader:
            assert torch.equal(reader.get_tensor('w'), weights)
        with owner.authenticated_fd(path) as held:
            assert os.path.samestat(os.fstat(held), expected)

        def advise(fd, start, length, mode):
            calls.append((fd, start, length, mode))
            with pytest.raises(RuntimeError, match='active readers'):
                owner.close()

        calls = []
        monkeypatch.setattr(os, 'posix_fadvise', advise)
        ls._advise_consumed_safetensors_pages(path, ['w'], expected, owner)
        assert calls == [(held, page, 3 * page, os.POSIX_FADV_DONTNEED)]


# Moved from test_stage_a_identity_proof_adoption (PQ #6031).
# PQ #1497: a Stage A row adopts the campaign's source proof instead of hashing.
#
# A selected-source row reads a few tensors from a few shards. Before this
# change it hashed each of those shards whole, on its GPU reservation, before
# its first encode. The row now adopts the campaign's streamed identity proof
# through ``CaptureSourceAuthentication.adopt_streamed_identity_cache``, the
# same check the joint pass uses (#1374), and in certified mode a proof that
# refuses leaves every read to hash fresh.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))


def _write_proof(source, out, *, config=None):
    """A real ``streamed_model.identity_cache.v1`` proof of ``source``.

    Built by the production builder, so the row validates it exactly as it
    would validate the campaign's proof. The fixture's shards are hashed here,
    before the row starts counting.
    """
    from prismaquant.streamed_model_identity import build_streamed_model_identity

    weight_map = json.loads((source / 'model.safetensors.index.json').read_text())['weight_map']
    runner = SimpleNamespace(
        model=SimpleNamespace(config=SimpleNamespace(to_dict=lambda: config or {})),
        context=SimpleNamespace(weight_ckpt={}, weight_shard={
            name: str(source / shard) for name, shard in weight_map.items()}))
    build_streamed_model_identity(runner, str(source), identity_cache_path=out)
    return out, hashlib.sha256(out.read_bytes()).hexdigest()


def _proof_argv(argv, proof, digest):
    return [*argv, '--source-identity-cache', str(proof),
            '--source-identity-cache-sha256', digest]


def test_a_row_with_an_adoptable_proof_hashes_no_payload_shard(monkeypatch, tmp_path, capsys):
    """The regression: zero full-file payload hashes, and the same weights."""
    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    proof, digest = _write_proof(state['source'], tmp_path / 'source-identity.json')
    state['hashed'].clear()
    assert campaign.main(_proof_argv(argv, proof, digest)) == campaign.EXIT_EMPTY_MENU
    assert state['hashed'] == []
    assert state['copied'] and torch.equal(state['copied'][0], state['selected'])
    assert '[source] adopted 3 full-file SHA proofs' in capsys.readouterr().out


def test_a_pinned_proof_checks_bytes_read_from_the_shard(monkeypatch, tmp_path):
    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    selected = state['source'] / 'selected.safetensors'
    proof, digest = _write_proof(state['source'], tmp_path / 'source-identity.json')
    state['hashed'].clear()
    selected_info = selected.stat()
    read = os.preadv

    def corrupt_read(fd, buffers, offset):
        count = read(fd, buffers, offset)
        if count and os.path.samestat(os.fstat(fd), selected_info):
            buffers[0][0] ^= 1
        return count

    monkeypatch.setattr(os, 'preadv', corrupt_read)
    # The corruption enters at os.preadv, so this read takes the Python pass and not the pq-io-rs single pass.
    from prismaquant import mapped_weights
    monkeypatch.setattr(mapped_weights, 'io_rs', SimpleNamespace(library=lambda: None))
    with pytest.raises(RuntimeError, match='content changed during consumption'):
        campaign.main(_proof_argv(argv, proof, digest))
    assert state['hashed'] == []


@pytest.mark.parametrize('variant', ['custom', 'extra-tensor', 'missing-tensor', 'header', 'rebuilt'])
def test_pinned_index_matches_the_roster_and_checks_header_metadata(tmp_path, monkeypatch, variant):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from prismaquant.mapped_weights import DescriptorShardReader
    from prismaquant import tessera_calibration_cache as cc

    root = tmp_path / 'model'
    root.mkdir()
    path = root / 'model.safetensors'
    expected = torch.arange(64).float().reshape(8, 8)
    save_file({'w': expected}, path)
    (root / 'model.safetensors.index.json').write_text(
        json.dumps({'weight_map': {'w': path.name}}))
    proof, pin = _write_proof(root, tmp_path / 'proof.json')
    source = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    owner = cc.CaptureSourceAuthentication(
        root, {'source_files': source, 'census_sha256': '0' * 64}, {}, manifest_sha256=None)

    if variant == 'rebuilt':
        proof, pin = _write_proof(root, proof, config={'model_type': 'changed'})
        assert json.loads(proof.read_bytes())['shard_tensor_digests'] == {}
    elif variant in ('extra-tensor', 'missing-tensor'):
        data = json.loads(proof.read_bytes())
        tensors = data['shard_tensor_digests'][str(path)]['tensor_sha256']
        if variant == 'extra-tensor':
            tensors['absent'] = tensors['w']
        else:
            del tensors['w']
        proof.write_text(json.dumps(data))
        pin = hashlib.sha256(proof.read_bytes()).hexdigest()
    assert owner.adopt_streamed_identity_cache(proof, expected_sha256=pin) == 1

    if variant == 'header':
        before = os.pread

        def read(fd, count, offset):
            data = before(fd, count, offset)
            if offset == 8:
                return data.replace(b'"w"', b'"v"')
            return data

        monkeypatch.setattr(os, 'pread', read)
        with pytest.raises(RuntimeError, match='content changed during consumption'):
            with owner.safe_open(safe_open, path, framework='pt') as reader:
                reader.keys()
        with pytest.raises(RuntimeError, match='content changed during consumption'):
            owner.close()
        return

    def custom(fd, **kwargs):
        return DescriptorShardReader(fd, **kwargs)

    with owner:
        with owner.safe_open(custom if variant == 'custom' else safe_open, path, framework='pt') as reader:
            result = reader.get_tensor('w')
        assert torch.equal(result, expected)
        assert owner.receipt()['payload_bytes_hashed'] == (0 if variant == 'custom' else 328)


@pytest.fixture
def pinned_shard(tmp_path):
    from safetensors.torch import save_file
    from prismaquant.tessera_calibration_cache import CaptureSourceAuthentication

    root = tmp_path / 'model'
    root.mkdir()
    path = root / 'model.safetensors'
    save_file({'w': torch.arange(64).float().reshape(8, 8)}, path)
    (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'w': path.name}}))
    proof, pin = _write_proof(root, tmp_path / 'proof.json')
    identity = dict(source_files={path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
                    census_sha256='0' * 64)
    owner = CaptureSourceAuthentication(root, identity, {}, manifest_sha256=None)
    assert owner.adopt_streamed_identity_cache(proof, expected_sha256=pin) == 1
    return path, owner


@pytest.mark.parametrize('operation', ['keys', 'metadata', 'shape'])
def test_pinned_custom_reader_verifies_header_for_metadata(pinned_shard, operation):
    from prismaquant.mapped_weights import DescriptorShardReader

    path, owner = pinned_shard

    def opener(fd, **kwargs):
        return DescriptorShardReader(fd, **kwargs)

    with owner:
        with owner.safe_open(opener, path, framework='pt') as reader:
            if operation == 'keys':
                assert reader.keys() == ['w']
            elif operation == 'metadata':
                assert reader.metadata() is None
            else:
                assert reader.get_slice('w').get_shape() == [8, 8]
        receipt = owner.receipt()
    assert receipt['payload_bytes_hashed'] == 0
    assert receipt['payload_bytes_verified'] == 72
    print(f'{operation=} header_verified=72 payload_hashed=0')


def test_custom_reader_without_header_proof_fails_closed_for_known_header(pinned_shard):
    from prismaquant.mapped_weights import DescriptorShardReader

    class Adapter:
        def __init__(self, fd, **kwargs):
            self.reader = DescriptorShardReader(fd, **kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.reader.__exit__(*exc)

        def keys(self):
            return self.reader.keys()

    path, owner = pinned_shard
    with pytest.raises(RuntimeError, match='cannot prove header digest'):
        with owner.safe_open(Adapter, path, framework='pt') as reader:
            reader.keys()
    for op in (owner.receipt, owner.close):
        with pytest.raises(RuntimeError, match='verification failed'):
            op()


def test_strict_completion_refuses_untouched_adopted_shard(monkeypatch, pinned_shard):
    from prismaquant import staged_tier_policy

    _, owner = pinned_shard
    monkeypatch.setattr(staged_tier_policy, '_ACTIVE', frozenset({'ssd'}))

    def read_pool(*_args):
        pytest.fail('strict completion read unstaged source bytes')

    monkeypatch.setattr(os, 'pread', read_pool)
    monkeypatch.setattr(os, 'preadv', read_pool)
    with pytest.raises(staged_tier_policy.TierPolicyRefused, match=r'whole-source-not-staged.*model\.safetensors'):
        with owner:
            owner.authenticate_complete_source()
    print('untouched adopted shard refused pool_bytes=0')


def _restamp(path):
    """Same bytes, a new ctime: the proof no longer names this object."""
    before = path.stat()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))


def _mutate_restoring_mtime(path):
    before = path.stat()
    with path.open('r+b') as handle:
        handle.seek(-1, 2)
        old = handle.read(1)
        handle.seek(-1, 2)
        handle.write(bytes([old[0] ^ 1]))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


@pytest.mark.parametrize('predicate', ['production', 'admit-anything'])
def test_a_shard_restamped_after_the_proof_refuses_adoption_and_hashes_fresh(
        monkeypatch, tmp_path, capsys, predicate):
    """The mutation test. A shard's stat fingerprint changes after the proof
    is written; the row refuses the whole proof and hashes what it reads.

    ``admit-anything`` mutates the driver, not the fixture: with the
    production reuse predicate replaced by one that admits any fingerprint,
    the same input adopts and hashes nothing. That is what shows the refusal
    comes from the fingerprint check and not from something else in the row.
    """
    from prismaquant import streamed_identity_cache

    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    proof, digest = _write_proof(state['source'], tmp_path / 'source-identity.json')
    _restamp(state['source'] / 'selected.safetensors')
    if predicate == 'admit-anything':
        monkeypatch.setattr(streamed_identity_cache, 'stat_fingerprint_reusable', lambda *_a: True)
    state['hashed'].clear()
    assert campaign.main(_proof_argv(argv, proof, digest)) == campaign.EXIT_EMPTY_MENU
    assert torch.equal(state['copied'][0], state['selected'])
    out = capsys.readouterr().out
    if predicate == 'production':
        assert 'names another object' in out
        assert 'payload reads use the current source-authentication policy' in out
        assert sorted(name for name, _ in state['hashed']) == [
            'head.safetensors', 'selected.safetensors']
    else:
        assert state['hashed'] == []


def test_a_proof_file_that_differs_from_its_declared_digest_is_not_adopted(
        monkeypatch, tmp_path, capsys):
    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    proof, _ = _write_proof(state['source'], tmp_path / 'source-identity.json')
    state['hashed'].clear()
    assert campaign.main(_proof_argv(argv, proof, '0' * 64)) == campaign.EXIT_EMPTY_MENU
    assert 'differs from its declared SHA256' in capsys.readouterr().out
    assert sorted(name for name, _ in state['hashed']) == [
        'head.safetensors', 'selected.safetensors']


def test_a_malformed_proof_is_refused_and_the_row_hashes_fresh(monkeypatch, tmp_path, capsys):
    """A proof whose shard rows lack ``path`` refuses; it never stops the row."""
    from prismaquant import streamed_identity_cache

    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    proof, _ = _write_proof(state['source'], tmp_path / 'source-identity.json')
    record = json.loads(proof.read_text())
    malformed = {**record['identity'], 'shards': [
        {key: value for key, value in row.items() if key != 'path'}
        for row in record['identity']['shards']]}
    monkeypatch.setattr(streamed_identity_cache, '_read_streamed_model_identity_cache',
                        lambda *_a, **_k: (record, malformed))
    digest = hashlib.sha256(proof.read_bytes()).hexdigest()
    state['hashed'].clear()
    assert campaign.main(_proof_argv(argv, proof, digest)) == campaign.EXIT_EMPTY_MENU
    out = capsys.readouterr().out
    assert 'streamed source identity cache shard coverage differs' in out
    assert 'payload reads use the current source-authentication policy' in out
    assert sorted(name for name, _ in state['hashed']) == [
        'head.safetensors', 'selected.safetensors']


def test_a_content_edit_behind_a_restored_mtime_still_refuses_the_row(monkeypatch, tmp_path):
    """Integrity is kept: the refused proof falls back to a fresh hash, and the
    fresh hash does not match the canonical capture."""
    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    proof, digest = _write_proof(state['source'], tmp_path / 'source-identity.json')
    _mutate_restoring_mtime(state['source'] / 'selected.safetensors')
    with pytest.raises(RuntimeError, match='content differs from sealed capture'):
        campaign.main(_proof_argv(argv, proof, digest))


def test_the_proof_flags_go_together_and_only_on_a_selected_row(monkeypatch, tmp_path, capsys):
    campaign, argv, state = selected_source_fixture(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        campaign.main([*argv, '--source-identity-cache', str(tmp_path / 'p.json')])
    assert 'go together' in capsys.readouterr().err
    plain = list(argv)
    at = plain.index('--calibration-cache')
    assert plain[at + 2] == '--calibration-cache-sha256'
    del plain[at:at + 4]
    with pytest.raises(SystemExit):
        campaign.main(_proof_argv(plain, tmp_path / 'p.json', '0' * 64))
    assert 'requires selected streaming capture reuse' in capsys.readouterr().err


@pytest.mark.parametrize('context', ['meta', 'inference'])
def test_mapped_weights_slice_after_first_import_under_torch_context(tmp_path, context):
    import subprocess
    import sys
    from safetensors.torch import save_file

    shard = tmp_path / 'cpu.safetensors'
    save_file({'w': torch.arange(24).reshape(3, 4, 2)}, shard)
    script = (
        "import sys, torch\n"
        "ctx = torch.device('meta') if sys.argv[1] == 'meta' else torch.inference_mode()\n"
        "with ctx:\n"
        "    import prismaquant.mapped_weights as mw\n"
        "assert mw._UNIT_PROXY.device.type == 'cpu' and not mw._UNIT_PROXY.is_inference()\n"
        "w = torch.arange(24).reshape(3, 4, 2)\n"
        "with open(sys.argv[2], 'rb') as f, mw.DescriptorShardReader(f.fileno(), 'pt') as r:\n"
        "    for ix in ([2, 0], True, torch.tensor(True), (True, [1])):\n"
        "        assert torch.equal(r.get_slice('w')[ix], w[ix])\n"
        "    with torch.device('meta'):\n"
        "        out = r.get_slice('w')[[2, 0]]\n"
        "        assert out.device.type == 'cpu' and torch.equal(out, w[[2, 0]])\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    proc = subprocess.run([sys.executable, '-c', script, context, str(shard)],
                          capture_output=True, text=True, check=False, env=env)
    assert proc.returncode == 0, proc.stderr or proc.stdout


# Moved from test_selected_source_validation_charge (PQ #6031).
# A selected row's source-validation charge follows the reads the row makes.
#
# RobTand/prismaquant#1491: a four-layer GLM-5.3 shared-expert row selected
# 134 MB of source weight and was charged 84 GiB, 55.2 GiB of it a
# ``source_validation_bytes`` term that summed every tensor of every selected
# layer. Two runs of that row peaked at 11.1 and 15.2 GiB on the box.
#
# What the row actually reads, and when:
#
# * The source hash runs in ``source_preparation``. The first payload read of a
#   file hashes the whole file, once per row, a block at a time with each
#   block's pages released (``tessera_calibration_cache.sha256`` with
#   ``release_read_pages``). So its charge is one hash window per distinct file,
#   not per layer.
# * ``resident_anchors`` and ``stream_projection`` read only the projection's
#   byte check: selected source tensors, whose pages are released after the
#   loop. So that charge is the selected tensors' stored bytes, not the layer's.
#
# The checkpoint here is real (safetensors shards and an index); only the model
# profile and the declared class are stood in, as in
# ``tests/test_streaming_buffer_precision.py``.
LAYERS = 4
SELECTED = [8, 16]  # shared-expert-like [out, in] BF16 weight, selected
UNSELECTED = [64, 64]  # routed-expert-like BF16 weight, never selected


def _checkpoint(tmp_path, unselected=UNSELECTED):
    """Four decoder layers over two shards, each layer a small selected
    weight beside a large unselected one, the shape of a GLM-5.3 MoE layer."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    shards = {'model-00001-of-00002.safetensors': {}, 'model-00002-of-00002.safetensors': {}}
    names = sorted(shards)
    for layer in range(LAYERS):
        shard = shards[names[layer // 2]]
        shard[f'layers.{layer}.shared.weight'] = torch.ones(SELECTED, dtype=torch.bfloat16)
        shard[f'layers.{layer}.routed.weight'] = torch.ones(unselected, dtype=torch.bfloat16)
    weight_map = {}
    for name, tensors in shards.items():
        save_file(tensors, str(tmp_path / name))
        weight_map.update(dict.fromkeys(tensors, name))
    (tmp_path / 'model.safetensors.index.json').write_text(json.dumps(dict(
        metadata={}, weight_map=weight_map)))
    (tmp_path / 'config.json').write_text(json.dumps(dict(model_type='llama',
        hidden_size=16, num_hidden_layers=LAYERS, num_attention_heads=1,
        num_key_value_heads=1, intermediate_size=16, vocab_size=8)))


def _plan(tmp_path, monkeypatch, policy):
    from prismaquant import autoscale, model_profiles, streaming_skeleton
    from prismaquant.model_profiles import DefaultProfile
    profile = DefaultProfile()
    monkeypatch.setattr(profile, 'body_layer_prefix', lambda: 'layers')
    monkeypatch.setattr(model_profiles, 'detect_profile', lambda _: profile)
    monkeypatch.setattr(streaming_skeleton, '_resolve_declared_model_cls', lambda *_: torch.nn.Module)
    shapes = {f'layers.{layer}.shared': SELECTED for layer in range(LAYERS)}
    return autoscale.selected_anchor_resources(tmp_path, unit_shapes=shapes,
        counts=dict.fromkeys(shapes, 1), max_act_rows=1, cache_slots=2,
        prefetch_workers=1, headroom_gb=0, source_snapshot_policy=policy,
        capture_load_policy=dict(schema='prismaquant.verified_activation_load.v1',
                                 max_buffer_bytes=4096, max_scratch_bytes=1024**2))


def test_selected_row_is_not_charged_whole_layers_it_never_reads(tmp_path, monkeypatch):
    small, large = tmp_path / 'small', tmp_path / 'large'
    _checkpoint(small)
    _checkpoint(large, [2 * UNSELECTED[0], 2 * UNSELECTED[1]])
    plan = _plan(small, monkeypatch, 'selected-tensors-v1')
    grown = _plan(large, monkeypatch, 'selected-tensors-v1')
    anchors = plan['phases']['resident_anchors']
    selected_bytes = LAYERS * SELECTED[0] * SELECTED[1] * 2
    widest_weight = SELECTED[0] * SELECTED[1] * 4
    # The RED line on main: it charges every tensor of the four layers, so
    # quadrupling tensors the row never reads raises the row's charge.
    assert grown['phases']['resident_anchors']['source_validation_bytes'] == (
        anchors['source_validation_bytes']), (
        'selected row charged tensors it never reads '
        f"({anchors['source_validation_bytes']} B, then "
        f"{grown['phases']['resident_anchors']['source_validation_bytes']} B once "
        f'only unselected tensors grew; {selected_bytes} B selected)')

    from prismaquant.tessera_calibration_cache import SOURCE_HASH_BLOCK_BYTES
    hash_window = 2 * SOURCE_HASH_BLOCK_BYTES
    # The projection's page window (the selected tensors), its two per-unit
    # copies, and one serial hash window.
    assert anchors['source_validation_bytes'] == selected_bytes + widest_weight + hash_window
    # The stream head's projection phase charges the same term.
    assert plan['stream_phases']['stream_projection']['source_validation_bytes'] == (
        anchors['source_validation_bytes'])
    # The hash is charged where it runs: one window for each distinct file
    # the selected tensors live in, two here.
    preparation = plan['phases']['source_preparation']
    assert preparation['source_authentication_window_bytes'] == 2 * hash_window
    assert plan['memory_bytes'] == max(sum(p.values()) for p in plan['phases'].values())


def test_whole_layer_snapshot_keeps_its_whole_layer_charge(tmp_path, monkeypatch):
    """Under whole-layer-v1 the row reads every tensor of its layers, so the
    projection window stays the layer; only the hash window is added."""
    _checkpoint(tmp_path)
    plan = _plan(tmp_path, monkeypatch, 'whole-layer-v1')
    from prismaquant.tessera_calibration_cache import SOURCE_HASH_BLOCK_BYTES
    hash_window = 2 * SOURCE_HASH_BLOCK_BYTES
    layer_bytes = LAYERS * (SELECTED[0] * SELECTED[1] + UNSELECTED[0] * UNSELECTED[1]) * 2
    widest_weight = SELECTED[0] * SELECTED[1] * 4
    anchors = plan['phases']['resident_anchors']
    assert anchors['source_validation_bytes'] == layer_bytes + widest_weight + hash_window
    assert plan['phases']['source_preparation']['source_authentication_window_bytes'] == (
        2 * hash_window)


def test_the_hash_window_is_the_block_the_guarded_hash_releases(tmp_path, monkeypatch):
    """The admission constant and the hash's release step are one number:
    each advice covers exactly the block just digested, so a hash never holds
    more than one block of read pages."""
    import os
    from prismaquant import tessera_calibration_cache as cc
    block = cc.SOURCE_HASH_BLOCK_BYTES
    path = tmp_path / 'source.bin'
    with path.open('wb') as source:
        source.truncate(2 * block + 5)
    advice = []
    monkeypatch.setattr(os, 'posix_fadvise',
                        lambda _fd, start, size, _mode: advice.append((start, size)))
    cc.sha256(path, release_read_pages=True)
    page = os.sysconf('SC_PAGE_SIZE')
    assert advice[:2] == [(0, block), (block, block)]
    assert all(size <= block for _start, size in advice)
    assert advice[-1][0] + advice[-1][1] == (2 * block + 5) // page * page
