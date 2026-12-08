"""A reusable calibration keeps full-H/prefix-X bytes and refuses stale inputs."""

from prismaquant import tessera_cell_measurement as cell_measurement
from prismaquant import tessera_calibration_forward as calibration_forward
from prismaquant import tessera_campaign_selection as campaign_selection
from prismaquant import tessera_campaign_table as campaign_table
import copy
import importlib.metadata
import prismaquant
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from prismaquant import tessera_calibration_cache as cc
from test_source_identity_validate_derivation import checkpoint  # noqa: F401 fixture


def canonical_fields():
    return dict(model_load_contract=dict(schema='prismaquant.pretrained_initialization.v1',
        scope='checkpoint_missing_state',status='completed',
        transformers_version=importlib.metadata.version('transformers')),
        attention_implementation='eager',capture_runtime=dict(torch=torch.__version__,
        cuda=torch.version.cuda,transformers=importlib.metadata.version('transformers')))


def identity(path,calibration,max_act_rows):
    fields = canonical_fields()
    return cc.capture_identity(path,calibration=calibration,max_act_rows=max_act_rows,
        model_load_contract=fields['model_load_contract'],attention_implementation='eager')


@pytest.fixture
def capture(tmp_path):
    source = tmp_path/'source'
    source.mkdir()
    (source/'config.json').write_text('{}')
    (source/'model.safetensors').write_bytes(b'bounded source fixture')
    census = dict(model=str(source),counts={'a':5,'b':7},max_abs={'a':4.,'b':8.},
                  unit_shapes={'a':[3,2],'b':[3,2]},layer_stride=1,
                  anchor_groups={'u:a':['a'],'u:b':['b']},**canonical_fields())
    path = tmp_path/'census.json'
    path.write_text(json.dumps(census))
    capture_id = identity(path,calibration={'fit_ids_sha256':'draw'},max_act_rows=2)
    acts = {'a':torch.tensor([[1.,2.],[3.,4.]]),'b':torch.ones(2,2)}
    hessians = {'a':torch.eye(2)*13,'b':torch.eye(2)*25}
    root = tmp_path/'capture'
    record = cc.publish_capture(root,census_path=path,identity=capture_id,acts=acts,
        hessians=hessians,counts=census['counts'],maxima=census['max_abs'])
    return root,path,census,capture_id,acts,hessians,record


def test_prefetch_only_selected_and_preserves_full_h_and_prefix_precision(capture):
    root,path,census,identity,acts,hessians,record = capture
    (root/'inputs/b.pt').unlink()  # unrelated units are not transferred by this quantum
    values,_ = cc.prefetch_capture(record['path'],expected_identity=identity,
        census=census,names=['a'],device='cpu',expected_sha256=record['sha256'])
    assert set(values[0]) == {'a'}
    assert torch.equal(values[0]['a'],acts['a'])
    assert torch.equal(values[1]['a'],hessians['a'])
    assert values[2] == {'a':5}


def _verified_policy():
    return dict(schema='prismaquant.verified_activation_load.v1',
                max_buffer_bytes=1024**2, max_scratch_bytes=1024**2)


@pytest.mark.parametrize('case', ['dense', 'dense_index', 'dense_alias', 'out_of_range',
    'routed', 'qwen4', 'max', 'gram', 'signed_gram', 'inputs',
    'census_bool_max', 'payload_bool_max', 'census_signed_max', 'payload_signed_max',
    'dense_layer', 'missing_profile', 'leading_zero', 'projection_alias', 'expert_count_alias', 'shard_swap',
    'census_underflow'])
def test_zero_count_capture_requires_routed_expert_and_zero_statistics(tmp_path, case):
    from prismaquant.activation_cache_io import write_activation_cache_entry
    from prismaquant.model_runtime import genuine_weight_initialization
    from safetensors.torch import save_file
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    source = tmp_path/'source'
    source.mkdir()
    config = Qwen3MoeConfig(num_hidden_layers=1, hidden_size=2, head_dim=2, num_attention_heads=1,
        num_key_value_heads=1, num_experts=8, num_experts_per_tok=1, moe_intermediate_size=4,
        vocab_size=16, experts_implementation='eager')
    with torch.random.fork_rng(), torch.no_grad(), genuine_weight_initialization():
        torch.manual_seed(33)
        model = Qwen3MoeForCausalLM(config).eval()
        moe = model.model.layers[0].mlp
        rows, routes = [], []
        ids = torch.full((1, 3), 3)
        with moe.gate.register_forward_pre_hook(lambda _, args: rows.append(args[0])):
            model(input_ids=ids, use_cache=False)
        moe.gate.weight.zero_()
        moe.gate.weight[0].copy_(rows[0].reshape(3, 2)[0])
        with moe.experts.register_forward_pre_hook(lambda _, args: routes.append(args[1].clone())):
            model(input_ids=ids, use_cache=False)
        assert torch.equal(routes[0], torch.zeros(3, 1, dtype=torch.long))
    tensors = model.state_dict()
    config = config.to_dict()
    name = {
        'dense': 'lm_head', 'dense_index': 'model.decoder.layers.0.fc1',
        'dense_alias': 'model.layers.0.experts.0.fc1',
        'out_of_range': 'model.layers.0.mlp.experts.600.gate_proj',
        'qwen4': 'model.language_model.layers.0.mlp.experts.6.gate_proj',
        'leading_zero': 'model.layers.0.mlp.experts.06.gate_proj',
        'projection_alias': 'model.layers.0.mlp.experts.6.w1',
    }.get(case, 'model.layers.0.mlp.experts.6.gate_proj')
    if case == 'dense_alias':
        dense = torch.nn.Linear(2, 4, bias=False, device='meta')
        dense.weight = torch.nn.Parameter(torch.ones(4, 2))
        assert torch.equal(dense(torch.ones(3, 2)), torch.full((3, 4), 2.))
        tensors = {name + '.weight': dense.weight}
        config = {'model_type': 'opt'}
    if case == 'qwen4':
        text = dict(config, model_type='qwen4_exp_text', num_experts=moe.experts.num_experts)
        text.pop('num_local_experts', None)
        config = dict(model_type='qwen4_exp', architectures=['Qwen4ExpForConditionalGeneration'], text_config=text)
        tensors = {key.replace('model.', 'model.language_model.', 1): value for key, value in tensors.items()}
    if case == 'dense_layer':
        config['mlp_only_layers'] = [0]
    if case == 'missing_profile':
        del config['model_type']
        config.pop('architectures', None)
    if case == 'expert_count_alias':
        config.update(num_experts=2, num_local_experts=2, n_routed_experts=8)
    (source/'config.json').write_text(json.dumps(config))
    shard = source/'model.safetensors'
    save_file({k: v for k, v in tensors.items() if '.experts.' not in k} if case == 'shard_swap'
              else tensors, shard)
    census_maximum = {'max': 7.0, 'census_bool_max': False, 'census_signed_max': -0.0}.get(case, 0.0)
    maximum = {'payload_bool_max': False, 'payload_signed_max': -0.0}.get(case, census_maximum)
    if case.startswith('census_'):
        maximum = 0.0
    x = torch.empty((0, 1 if case == 'inputs' else 2))
    h = torch.eye(2) if case == 'gram' else torch.zeros(2, 2)
    if case == 'signed_gram':
        h[0, 0] = -0.0
    census = dict(model=str(source), counts={name:0}, max_abs={name:census_maximum}, unit_shapes={name:[4,2]},
                  layer_stride=1, anchor_groups={'u:'+name:[name]}, **canonical_fields())
    path = tmp_path/'census.json'
    raw = json.dumps(census)
    if case == 'census_underflow':
        raw = raw.replace(f'"max_abs": {{"{name}": 0.0}}', f'"max_abs": {{"{name}": 1e-999}}')
        assert '1e-999' in raw
    path.write_text(raw)
    capture_id = identity(path, {'fit_ids_sha256':'draw'}, 2)
    if case == 'shard_swap':
        save_file(tensors, shard)
    if case != 'dense':
        capture_id['unrouted_experts'] = [name]
    root = tmp_path/'capture'
    publish = lambda: cc.publish_capture(root, census_path=path, identity=capture_id,
        acts={name:x}, hessians={name:h}, counts=census['counts'], maxima={name:maximum})
    manifest = root/'capture_manifest.json'
    valid = case in ('routed', 'qwen4')
    if valid:
        assert publish()['path'] == str(manifest)
    else:
        reason = {'dense':'declared unrouted expert', 'dense_index':'invalid unrouted expert scope',
                  'dense_alias':'unrouted expert scope', 'out_of_range':'invalid unrouted expert scope',
                  'dense_layer':'invalid unrouted expert scope', 'missing_profile':'invalid unrouted expert scope',
                  'leading_zero':'invalid unrouted expert scope', 'projection_alias':'invalid unrouted expert scope',
                  'expert_count_alias':'invalid unrouted expert scope',
                  'shard_swap':'shard digest differs', 'census_underflow':'rounded to zero',
                  'inputs':'tensor geometry'}.get(case, 'nonzero statistics')
        with pytest.raises(RuntimeError, match=reason):
            publish()
        assert not manifest.exists()
        if case == 'dense':
            with pytest.raises(RuntimeError, match='invalid unrouted expert scope'):
                cc.validate_capture_contract(dict(schema=cc.SCHEMA, status='complete',
                    identity=capture_id | dict(unrouted_experts=[name]), entries={name:{}}))
        # Simulate an older writer that stored the invalid tensors with valid file hashes.
        file = write_activation_cache_entry(root/'inputs', name, x, source=cc.SOURCE,
                                            hessian=h, count=0, max_abs=maximum)
        manifest.write_text(json.dumps(dict(schema=cc.SCHEMA, status='complete', identity=capture_id,
            entries={name:dict(path=str(file.relative_to(root)), sha256=cc.sha256(file))})))
    for policy in (None, _verified_policy()):
        load = lambda: cc.prefetch_capture(manifest, expected_identity=capture_id, census=census, census_path=path,
            names=[name], device='cpu', expected_sha256=cc.sha256(manifest), verified_load_policy=policy)
        if valid:
            (acts, hessians, counts, maxima), _ = load()
            assert counts == {name:0} and maxima == {name:0.}
            assert torch.equal(acts[name], x) and torch.equal(hessians[name].view(torch.int32), h.view(torch.int32))
        else:
            with pytest.raises(RuntimeError, match=reason):
                load()


@pytest.mark.parametrize('layout,unit_leaf,valid', [
    ('packed', 'mlp.experts.{e}.down_proj', True),
    ('packed', 'mlp.experts.{e}.gate_proj', True),
    ('packed', 'block_sparse_moe.experts.{e}.w1', False),
    ('source', 'block_sparse_moe.experts.{e}.w1', True),
    ('source', 'mlp.experts.{e}.down_proj', False),
    ('dual_router', 'mlp.experts.{e}.down_proj', False),
    ('dual_router_bad_shape', 'mlp.experts.{e}.down_proj', False),
    ('dual_router_scalar_source', 'mlp.experts.{e}.down_proj', False),
    ('dual_router_scalar_packed', 'block_sparse_moe.experts.{e}.w2', False),
    ('source_bad_w2_plus_packed', 'block_sparse_moe.experts.{e}.w2', False),
    ('packed+index', 'mlp.experts.{e}.down_proj', True),
    ('source+index', 'block_sparse_moe.experts.{e}.w1', True),
    ('packed+unlisted_router', 'mlp.experts.{e}.down_proj', False),
    ('source+unlisted_router', 'block_sparse_moe.experts.{e}.w1', False),
    ('packed+unlisted_router_other_shard', 'mlp.experts.{e}.down_proj', False),
    ('source+unindexed_shard', 'block_sparse_moe.experts.{e}.w1', False),
    ('source+empty_unindexed_shard', 'block_sparse_moe.experts.{e}.w1', False),
    ('packed+sibling', 'mlp.experts.{e}.down_proj', False),
    ('source+sibling', 'block_sparse_moe.experts.{e}.w2', False),
    ('packed+other_namespace', 'mlp.experts.{e}.down_proj', False),
])
def test_zero_count_minimax_namespace_follows_authenticated_checkpoint(tmp_path, layout, unit_leaf, valid):
    from prismaquant.activation_cache_io import write_activation_cache_entry
    from prismaquant.model_runtime import genuine_weight_initialization
    from safetensors.torch import save_file
    from transformers import MiniMaxM2Config, MiniMaxM2ForCausalLM

    cfg = MiniMaxM2Config(hidden_size=16, head_dim=8, rotary_dim=8, num_attention_heads=2,
        num_key_value_heads=1, num_hidden_layers=1, num_local_experts=8, num_experts_per_tok=1,
        intermediate_size=12, vocab_size=32, experts_implementation='eager', attn_implementation='eager',
        tie_word_embeddings=False)
    with genuine_weight_initialization(), torch.random.fork_rng():
        torch.manual_seed(85)
        model = MiniMaxM2ForCausalLM(cfg).eval()
    routes = []
    with torch.no_grad(), model.model.layers[0].mlp.experts.register_forward_pre_hook(
            lambda _m, args: routes.append(args[1].clone())):
        model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False)
    unused = next(i for i in range(8) if not (routes[0] == i).any())
    layout, _, split = layout.partition('+')
    source = tmp_path / 'model'
    source.mkdir()
    if layout == 'packed':
        model.save_pretrained(source, save_original_format=False)
    elif layout in ('dual_router_bad_shape', 'dual_router_scalar_source'):
        model.save_pretrained(source, save_original_format=False)
        from safetensors.torch import load_file
        tensors = load_file(str(source / 'model.safetensors'))
        extra = torch.tensor(0.0) if layout == 'dual_router_scalar_source' else tensors['model.layers.0.mlp.gate.weight'][:7].clone()
        tensors['model.layers.0.block_sparse_moe.gate.weight'] = extra
        save_file(tensors, source / 'model.safetensors', metadata={'format': 'pt'})
    else:
        cfg.save_pretrained(source)
        tensors = {}
        for key, value in model.state_dict().items():
            if layout == 'dual_router' and key == 'model.layers.0.mlp.gate.weight':
                tensors[key] = value.clone()
            elif layout == 'dual_router_scalar_packed' and key == 'model.layers.0.mlp.gate.weight':
                tensors[key] = torch.tensor(0.0)
            renamed = key.replace('.mlp.', '.block_sparse_moe.')
            if renamed.endswith('experts.gate_up_proj'):
                for idx, expert in enumerate(value):
                    for role, weight in zip(('w1', 'w3'), expert.chunk(2)):
                        tensors[renamed.removesuffix('gate_up_proj') + f'{idx}.{role}.weight'] = weight.contiguous()
            elif renamed.endswith('experts.down_proj'):
                if layout == 'source_bad_w2_plus_packed':
                    tensors[renamed] = value.clone()
                for idx, weight in enumerate(value):
                    trimmed = weight[:-1].contiguous() if layout == 'source_bad_w2_plus_packed' else weight.contiguous()
                    tensors[renamed.removesuffix('down_proj') + f'{idx}.w2.weight'] = trimmed
            else:
                tensors[renamed] = value
        save_file(tensors, source / 'model.safetensors', metadata={'format': 'pt'})
    if split:  # Two indexed shards; an index omission or a packed/explicit clash on another expert.
        from safetensors.torch import load_file
        tensors = load_file(str(source / 'model.safetensors'))
        (source / 'model.safetensors').unlink()
        layer, bad, other = 'model.layers.0.', torch.zeros(15, 12), (unused + 1) % 8
        if split == 'sibling' and layout == 'packed':
            tensors[f'{layer}mlp.experts.{other}.down_proj.weight'] = bad
        elif split == 'sibling':
            tensors[f'{layer}block_sparse_moe.experts.down_proj'] = model.state_dict()[f'{layer}mlp.experts.down_proj']
            del tensors[f'{layer}block_sparse_moe.experts.{unused}.w2.weight']
        elif split == 'other_namespace':
            tensors[f'{layer}block_sparse_moe.experts.{other}.w2.weight'] = bad
        shards = [{k: v for k, v in tensors.items() if ('.gate.' in k or '.experts.' in k) == first}
                  for first in (True, False)]
        files = ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors']
        weight_map = {key: file for file, shard in zip(files, shards) for key in shard}
        unlisted = {layer + ('block_sparse_moe' if layout == 'packed' else 'mlp') + '.gate.weight': torch.tensor(0.0)}
        if split.startswith('unlisted'):
            shards[split.endswith('other_shard')].update(unlisted)
        if split.endswith('unindexed_shard'):
            save_file({} if split.startswith('empty') else unlisted, source / 'extra.safetensors',
                      metadata={'format': 'pt'})
        for file, shard in zip(files, shards):
            save_file(shard, source / file, metadata={'format': 'pt'})
        (source / 'model.safetensors.index.json').write_text(json.dumps({'metadata': {}, 'weight_map': weight_map}))
    reason = ('unrouted expert' if not split else 'no matching routed checkpoint tensor'
              if split in ('sibling', 'other_namespace') else 'tensors differ from the checkpoint index')
    name = f'model.layers.0.{unit_leaf.format(e=unused)}'
    is_down = name.endswith(('down_proj', 'w2'))
    out_dim, in_dim = (16, 12) if is_down else (12, 16)
    x = torch.empty((0, in_dim))
    h = torch.zeros((in_dim, in_dim))
    census = dict(model=str(source), counts={name: 0}, max_abs={name: 0.0},
                  unit_shapes={name: [out_dim, in_dim]}, layer_stride=1,
                  anchor_groups={'u:' + name: [name]}, **canonical_fields())
    path = tmp_path / 'census.json'
    path.write_text(json.dumps(census))
    capture_id = identity(path, {'fit_ids_sha256': 'draw'}, 2)
    capture_id['unrouted_experts'] = [name]
    root = tmp_path / 'capture'
    manifest = root / 'capture_manifest.json'
    checks = []
    publish = lambda: cc.publish_capture(root, census_path=path, identity=capture_id, resource_check=checks.append,
        acts={name: x}, hessians={name: h}, counts=census['counts'], maxima={name: 0.0})
    if valid:
        assert publish()['path'] == str(manifest)
        assert {f'{when}_capture_hash:{file}' for when in ('before', 'after')
                for file in (files if split else ['model.safetensors'])} <= set(checks)
    else:
        with pytest.raises(RuntimeError, match=reason):
            publish()
        assert not manifest.exists()
        file = write_activation_cache_entry(root / 'inputs', name, x, source=cc.SOURCE,
                                            hessian=h, count=0, max_abs=0.0)
        manifest.write_text(json.dumps(dict(schema=cc.SCHEMA, status='complete', identity=capture_id,
            entries={name: dict(path=str(file.relative_to(root)), sha256=cc.sha256(file))})))
    for policy in (None, _verified_policy()):
        load = lambda: cc.prefetch_capture(manifest, expected_identity=capture_id, census=census,
            census_path=path, names=[name], device='cpu', expected_sha256=cc.sha256(manifest),
            verified_load_policy=policy, release_file_pages=True)
        if valid:
            (acts, hessians, counts, maxima), _ = load()
            assert counts == {name: 0} and maxima == {name: 0.0}
            assert torch.equal(acts[name], x) and torch.equal(hessians[name].view(torch.int32), h.view(torch.int32))
        else:
            with pytest.raises(RuntimeError, match=reason):
                load()


@pytest.mark.parametrize('value', [None, '', '1', 'true', '00'])
def test_dev_metadata_drift_uses_stored_capture_without_rehash(capture, monkeypatch, capsys, value):
    root, _path, census, capture_id, acts, hessians, record = capture
    if value is None:
        monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    else:
        monkeypatch.setenv('PRISMAQUANT_DEV_MODE', value)
    requested = copy.deepcopy(capture_id)
    requested['calibration']['fit_ids_sha256'] = 'running-draw'
    owner = cc.open_capture_metadata(record['path'], expected_identity=requested,
                                     expected_sha256=record['sha256'])
    manifest = Path(record['path'])
    replacement = manifest.with_suffix('.replacement')
    replacement.write_bytes(manifest.read_bytes() + b' ')
    replacement.replace(manifest)
    original_read = Path.read_bytes

    def read_bytes(path):
        if path == manifest:
            pytest.fail('metadata drift reread stored manifest')
        return original_read(path)

    monkeypatch.setattr(Path, 'read_bytes', read_bytes)
    monkeypatch.setattr(cc, 'sha256',
                        lambda *_a, **_k: pytest.fail('metadata drift rehashed capture'))
    values, receipt = cc.prefetch_capture(record['path'], census=census, names=['a'],
        device='cpu', metadata_owner=owner, verified_load_policy=_verified_policy())
    assert torch.equal(values[0]['a'], acts['a'])
    assert torch.equal(values[1]['a'], hessians['a'])
    assert receipt['sha256'] == record['sha256']
    assert receipt['dev_uncertified'] is True
    assert owner.open(record['path'])['identity']['calibration']['fit_ids_sha256'] != 'running-draw'
    assert '[DEV-MODE]' in capsys.readouterr().out
    assert not list(root.parent.glob('*.dev-archived-*'))


def _torn_second_stat(monkeypatch, method, target):
    """Make the second stat of ``target`` through ``method`` disagree."""
    from types import SimpleNamespace

    real = getattr(Path, method)
    seen = []

    def wrapper(self, *args, **kwargs):
        result = real(self, *args, **kwargs)
        if self == target:
            if seen:
                fields = {name: getattr(result, name) for name in
                          ('st_mode', 'st_dev', 'st_ino', 'st_size',
                           'st_mtime_ns', 'st_ctime_ns')}
                fields['st_mtime_ns'] = result.st_mtime_ns + 1
                return SimpleNamespace(**fields)
            seen.append(True)
        return result

    monkeypatch.setattr(Path, method, wrapper)


@pytest.mark.parametrize('mode', [None, '1', '0'])
@pytest.mark.parametrize('fence', ['metadata_owner', 'proof_digests', 'validate_cached'])
def test_torn_during_read_fences_refuse_in_both_modes(
        monkeypatch, mode, fence, capture, checkpoint):
    from prismaquant import streamed_model_identity as cs_identity
    from test_source_identity_validate_derivation import _build_cache, _llama_config_dict

    if mode is None:
        monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    else:
        monkeypatch.setenv('PRISMAQUANT_DEV_MODE', mode)
    if fence == 'metadata_owner':
        _root, _path, _census, capture_id, _acts, _hessians, record = capture
        manifest = Path(record['path'])
        _torn_second_stat(monkeypatch, 'lstat', manifest)
        with pytest.raises(RuntimeError, match='changed while its metadata was read'):
            cc.open_capture_metadata(manifest, expected_identity=capture_id,
                                     expected_sha256=record['sha256'])
    elif fence == 'proof_digests':
        root, shards = checkpoint
        config = _llama_config_dict()
        config['_name_or_path'] = str(root)
        cache, _identity = _build_cache(root, shards, config)
        declared = cc.sha256(cache)
        roster = {name: cc.sha256(path) for name, path in shards.items()}
        _torn_second_stat(monkeypatch, 'stat', cache)
        with pytest.raises(RuntimeError, match='changed while reading'):
            cc.streamed_identity_proof_digests(
                root, cache, roster, live_stat=lambda name: (root / name).stat(),
                expected_sha256=declared)
    else:
        root, shards = checkpoint
        config = _llama_config_dict()
        config['_name_or_path'] = str(root)
        cache, _identity = _build_cache(root, shards, config)
        monkeypatch.setattr(cs_identity, 'live_streaming_runner_config', lambda _source: config)
        real, seen = cs_identity._streamed_identity_stat_fingerprint, []

        def torn_second(path):  # tear the fence's own after-read fingerprint
            fingerprint = real(path)
            if path.name != 'config.json':
                return fingerprint
            seen.append(path)
            return {**fingerprint, 'torn': True} if len(seen) > 1 else fingerprint

        monkeypatch.setattr(cs_identity, '_streamed_identity_stat_fingerprint', torn_second)
        with pytest.raises(RuntimeError, match='source config changed while validating'):
            cs_identity.validate_cached_streamed_model_identity(str(root), cache)


def test_dev_prefetch_identity_metadata_adopts_stored_draw(capture, monkeypatch, capsys):
    _root, _path, census, capture_id, acts, _hessians, record = capture
    monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    requested = copy.deepcopy(capture_id)
    requested['calibration']['fit_ids_sha256'] = 'running-draw'
    values, _ = cc.prefetch_capture(record['path'], expected_identity=requested,
        census=census, names=['a'], device='cpu', expected_sha256=record['sha256'])
    assert torch.equal(values[0]['a'], acts['a'])
    assert '[DEV-MODE]' in capsys.readouterr().out


def test_dev_owned_capture_still_refuses_corrupt_payload(capture, monkeypatch):
    root, _path, census, capture_id, _acts, _hessians, record = capture
    monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    owner = cc.open_capture_metadata(record['path'], expected_identity=capture_id,
                                     expected_sha256=record['sha256'])
    (root/'inputs/a.pt').write_bytes(b'corrupt stored payload')
    with pytest.raises(RuntimeError, match='checksum|SHA256|digest'):
        cc.prefetch_capture(record['path'], census=census, names=['a'],
            device='cpu', metadata_owner=owner, verified_load_policy=_verified_policy())


def test_dev_selected_source_uses_stored_digest_without_proof_or_hash(capture, monkeypatch, capsys):
    _root, _path, census, capture_id, _acts, _hessians, record = capture
    monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    with cc.CaptureSourceAuthentication(census['model'], capture_id, {},
            manifest_sha256=record['sha256']) as owner:
        monkeypatch.setattr(cc, 'sha256',
                            lambda *_a, **_k: pytest.fail('dev source reuse rehashed'))
        assert owner.read_json(Path(census['model'])/'config.json') == {}
        receipt = owner.receipt()
        assert receipt['dev_uncertified'] is True
        assert receipt['payload_bytes_hashed'] == 0
        assert receipt['verified_files'][0]['sha256'] == capture_id['source_files']['config.json']
    assert '[DEV-MODE]' in capsys.readouterr().out


@pytest.mark.parametrize('mode', [None, '1', '0'])
@pytest.mark.parametrize('change', ['size', 'same_size_bytes'])
def test_held_descriptor_mutation_is_integrity_in_both_modes(capture, monkeypatch, mode, change):
    _root, _path, census, capture_id, _acts, _hessians, receipt = capture
    if mode is None:
        monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    else:
        monkeypatch.setenv('PRISMAQUANT_DEV_MODE', mode)
    source = Path(census['model'])/'model.safetensors'
    owner = cc.CaptureSourceAuthentication(census['model'], capture_id, {},
        manifest_sha256=receipt['sha256'])
    try:
        before = owner.file_stat(source)
        source.write_bytes(b'x' * (before.st_size + (change == 'size')))
        with pytest.raises(RuntimeError, match='authenticated source changed during consumption'):
            owner.file_stat(source)
    finally:
        with pytest.raises(RuntimeError, match='authenticated source changed during consumption'):
            owner.close()

@pytest.mark.parametrize('mode', [None, '1', '0'])
@pytest.mark.parametrize('change', ['size', 'mtime'])
def test_owned_entry_integrity_refuses_dev_stat_drift(capture, monkeypatch, mode, change):
    import os
    root, _path, _census, _identity, _acts, _hessians, receipt = capture
    if mode is None:
        monkeypatch.delenv('PRISMAQUANT_DEV_MODE', raising=False)
    else:
        monkeypatch.setenv('PRISMAQUANT_DEV_MODE', mode)
    path = root/'inputs/a.pt'
    record = cc.require_capture_contract(receipt['path'], receipt['sha256'])['entries']['a']
    verified = dict(path=record['path'], sha256=record['sha256'],
                    fingerprint=cc.capture_entry_fingerprint(path))
    if change == 'size':
        path.write_bytes(path.read_bytes()[:-1])
    else:
        before = path.stat()
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1))
    with pytest.raises(RuntimeError, match='capture entry changed'):
        cc._require_verified_entry(path, 'a', record, verified)


def test_capture_metadata_owner_reuses_one_sealed_manifest_snapshot(capture, monkeypatch):
    """Warm singleton reads do not rehash or parse the complete manifest."""
    root, _path, census, capture_id, acts, hessians, record = capture
    owner = cc.open_capture_metadata(record['path'], expected_identity=capture_id,
                                     expected_sha256=record['sha256'])
    legacy = cc._load_execution(_verified_policy(), capture_id)['identity_sha256']
    monkeypatch.setattr(cc, 'require_capture_contract',
                        lambda *_a, **_k: pytest.fail('warm prefetch reparsed manifest'))
    monkeypatch.setattr(cc, 'sha256',
                        lambda *_a, **_k: pytest.fail('warm prefetch rehashed manifest'))
    for name in ('a', 'b'):
        execution = {}
        values, receipt = cc.prefetch_capture(record['path'], census=census, names=[name],
            device='cpu', metadata_owner=owner, verified_load_policy=_verified_policy(),
            load_execution=execution)
        assert receipt == dict(path=str(Path(record['path']).resolve()), sha256=record['sha256'])
        assert execution['identity_sha256'] == legacy
        assert torch.equal(values[0][name], acts[name])
        assert torch.equal(values[1][name], hessians[name])


def test_capture_metadata_owner_refuses_manifest_or_identity_mutation(capture, monkeypatch):
    root, _path, census, capture_id, _acts, _hessians, record = capture
    owner = cc.open_capture_metadata(record['path'], expected_identity=capture_id,
                                     expected_sha256=record['sha256'])
    # The owner seals a private snapshot.  A mutable caller identity cannot be
    # slipped into a warm read, and creating a new owner from it is refused.
    changed = copy.deepcopy(capture_id)
    changed['calibration']['fit_ids_sha256'] = 'different-draw'
    with pytest.raises(TypeError, match='supplies its sealed identity'):
        cc.prefetch_capture(record['path'], expected_identity=changed, census=census,
            names=['a'], device='cpu', metadata_owner=owner)
    with pytest.raises(RuntimeError, match='identity'):
        cc.open_capture_metadata(record['path'], expected_identity=changed,
                                 expected_sha256=record['sha256'])

    sealed = owner.open(record['path'])
    with pytest.raises(TypeError):
        sealed['entries']['a']['sha256'] = '0'*64
    with pytest.raises(TypeError):
        sealed['identity']['units']['a'][0] = 999
    # The failed in-memory writes leave the warm path bound to the original
    # artifact identity rather than an altered cached entry record.
    values, _ = cc.prefetch_capture(record['path'], census=census, names=['a'],
        device='cpu', metadata_owner=owner, verified_load_policy=_verified_policy())
    assert torch.equal(values[0]['a'], _acts['a'])

    manifest = Path(record['path'])
    manifest.write_bytes(manifest.read_bytes() + b' ')
    monkeypatch.setattr(cc, '_verified_capture_entry',
                        lambda *_a, **_k: pytest.fail('loaded after manifest mutation'))
    with pytest.raises(RuntimeError, match='manifest metadata changed.*content differs'):
        cc.prefetch_capture(record['path'], census=census, names=['a'], device='cpu',
            metadata_owner=owner, verified_load_policy=_verified_policy())


def test_selected_prefetch_guards_and_advises_verified_files(capture, monkeypatch):
    from prismaquant import activation_cache_io
    root, path, census, identity, acts, hessians, record = capture
    observed, advised = [], []
    monkeypatch.setattr(activation_cache_io, 'release_activation_cache_file_pages',
        lambda path, *, expected_stat, durable: advised.append((path.name, expected_stat.st_size, durable)))
    values, _ = cc.prefetch_capture(record['path'], expected_identity=identity,
        census=census, names=['a'], device='cpu', expected_sha256=record['sha256'],
        release_file_pages=True, resource_check=lambda label, **kwargs: observed.append((label, kwargs)))
    assert advised == [('a.pt', (root/'inputs/a.pt').stat().st_size, False)]
    # ONE allocation on a CPU device: the payload the loader returns IS the
    # tensor handed on (`.to` on the same device and dtype returns the same
    # tensor), so this is the storage size once rather than the 2x the single
    # number charged for a second copy that does not exist. A device arm
    # presents the same total as `reserve_bytes` + `reserve_device_bytes`.
    assert ('before_capture_prefetch:a', {'reserve_bytes': 32}) in observed
    assert observed[-1] == ('after_capture_prefetch:a', {})
    assert torch.equal(values[0]['a'], acts['a'])
    assert torch.equal(values[1]['a'], hessians['a'])


def test_export_input_page_release_preserves_existing_file_bytes(capture, monkeypatch, tmp_path):
    from prismaquant import tessera_campaign as campaign, perturbed_x_cache
    _root, _path, census, identity, _acts, hessians, _record = capture
    calls = []
    original = perturbed_x_cache.release_activation_cache_file_pages
    def release(path, *, expected_stat):
        calls.append(path.name)
        return original(path, expected_stat=expected_stat)
    monkeypatch.setattr(perturbed_x_cache, 'release_activation_cache_file_pages', release)
    outcomes = []
    for bounded in (False, True):
        root = tmp_path/str(bounded)
        root.mkdir()
        observed = []
        path, _scales, digest = campaign.write_export_inputs(root, hessians=hessians,
            hessian_rows=census['counts'], hessian_identity=identity['calibration'],
            static_scales={}, static_scale_policy='fixture', release_file_pages=bounded,
            resource_check=(lambda label, **kwargs: observed.append(label)) if bounded else None)
        outcomes.append((path.read_bytes(), digest))
        if bounded:
            assert observed[-1] == 'after_selected_export_input_write'
    assert outcomes[0] == outcomes[1]
    assert calls == ['hessian_capture.pt.tmp']*2+['hessian_capture.pt']


def test_export_input_page_release_does_not_reread_the_archive(capture, monkeypatch, tmp_path):
    """Releasing a completed archive's pages must not read the archive again.

    The capture seal is computed in memory before the write, and
    ``release_activation_cache_file_pages`` fsyncs and advises the whole file
    from its descriptor. A hashing pass over the written bytes has no
    consumer, and on a routed GLM stack it is a full read of a 44 GB sidecar
    per row (PR #376 audit, finding 1).
    """
    from prismaquant import tessera_campaign as campaign, tessera_calibration_cache
    _root, _path, census, identity, _acts, hessians, _record = capture
    hashed = []
    original = tessera_calibration_cache.sha256
    def counting_sha256(path, **kwargs):
        hashed.append(Path(path).name)
        return original(path, **kwargs)
    monkeypatch.setattr(tessera_calibration_cache, 'sha256', counting_sha256)
    observed = []
    root = tmp_path/'bounded'
    root.mkdir()
    path, _scales, _digest = campaign.write_export_inputs(root, hessians=hessians,
        hessian_rows=census['counts'], hessian_identity=identity['calibration'],
        static_scales={}, static_scale_policy='fixture', release_file_pages=True,
        resource_check=lambda label, **kwargs: observed.append(label))
    assert path.name not in hashed
    assert not [label for label in observed if 'capture_hash' in label]


def test_completed_anchor_page_release_does_not_reread_the_entries(monkeypatch, tmp_path):
    """The rendered shard and the wire are advised out, never hashed again."""
    import types
    import torch
    from prismaquant import tessera_campaign as campaign
    from prismaquant import perturbed_x_cache, tessera_calibration_cache

    def refuse_reread(path, **kwargs):
        raise AssertionError(f'completed anchor entry was re-read: {Path(path).name}')
    monkeypatch.setattr(tessera_calibration_cache, 'sha256', refuse_reread)
    released = []
    original = perturbed_x_cache.release_activation_cache_file_pages
    def release(path, *, expected_stat):
        released.append(Path(path).name)
        return original(path, expected_stat=expected_stat)
    monkeypatch.setattr(perturbed_x_cache, 'release_activation_cache_file_pages', release)

    cache_dir = tmp_path/'cache'
    wire_dir = tmp_path/'wire'
    cache_dir.mkdir()
    wire_dir.mkdir()
    cache = types.SimpleNamespace(weights={}, cache_dir=str(cache_dir),
                                  metadata={'release_completed_anchor_file_pages': True})
    weight = torch.arange(64, dtype=torch.float32).reshape(8, 8) / 64
    activations = torch.ones(4, 8)
    from prismaquant import tessera_render
    monkeypatch.setattr(tessera_render, 'encode_tessera_unit',
                        lambda *_args, **_kwargs: (weight.clone(), b'wire-bytes'))
    anchor = cell_measurement.measure_cell(qname='layers.0.q_proj', weight=weight,
        activations=activations, format_name='TESSERA_E4M3_K1_R1024', cache=cache,
        wire_dir=wire_dir, hessian_required=False)
    rendered = cache.weights[('layers.0.q_proj', 'TESSERA_E4M3_K1_R1024')]
    assert sorted(released) == sorted([Path(rendered).name,
                                       'layers__0__q_proj__TESSERA_E4M3_K1_R1024.tessera'])
    assert anchor.wire_bytes == len(b'wire-bytes')


@pytest.mark.parametrize('change',['artifact','manifest','source','draw','geometry','scope'])
def test_prefetch_refuses_drift(capture,change):
    root,path,census,identity,acts,hessians,record = capture
    expected = copy.deepcopy(identity)
    if change == 'artifact':
        with (root/'inputs/a.pt').open('ab') as f:
            f.write(b'changed')
    elif change == 'manifest':
        with open(record['path'],'a') as f:
            f.write(' ')
    elif change == 'source':
        (path.parent/'source/model.safetensors').write_bytes(b'changed')
        expected = globals()['identity'](path,calibration=identity['calibration'],max_act_rows=2)
    elif change == 'draw':
        expected['calibration']['fit_ids_sha256'] = 'other'
    elif change == 'geometry':
        expected['units']['a'] = [4,2]
    else:
        expected['units'].pop('b')
    with pytest.raises(RuntimeError,match='checksum|identity|manifest changed'):
        cc.prefetch_capture(record['path'],expected_identity=expected,census=census,
            names=['a'],device='cpu',expected_sha256=record['sha256'])


def test_completed_journal_revalidates_artifacts(capture):
    root,path,census,identity,acts,hessians,record = capture
    again = cc.publish_capture(root,census_path=path,identity=identity,acts=acts,
        hessians=hessians,counts=census['counts'],maxima=census['max_abs'])
    assert again == record
    (root/'inputs/a.pt').unlink()
    with pytest.raises(FileNotFoundError):
        cc.publish_capture(root,census_path=path,identity=identity,acts=acts,
            hessians=hessians,counts=census['counts'],maxima=census['max_abs'])


def test_layer_writer_requires_full_scope_and_actual_witness(capture, tmp_path):
    _root, path, census, identity, acts, hessians, _record = capture
    root = tmp_path/'layer-writer'
    writer = cc.CaptureWriter(root, census_path=path, identity=identity)
    def write(name):
        writer.write(acts={name: acts[name]}, hessians={name: hessians[name]},
            counts={name: census['counts'][name]}, maxima={name: census['max_abs'][name]})
    write('a')
    assert (root/'inputs/a.pt').is_file()
    assert not (root/'capture_manifest.json').exists()
    with pytest.raises(RuntimeError, match='full census'):
        writer.finish(model_load_contract=identity['model_load_contract'])
    write('b')
    wrong = dict(identity['model_load_contract'], transformers_version='wrong-runtime')
    with pytest.raises(RuntimeError, match='actual capture initialization'):
        writer.finish(model_load_contract=wrong)
    assert not (root/'capture_manifest.json').exists()
    record = writer.finish(model_load_contract=identity['model_load_contract'])
    assert cc.require_capture_contract(record['path'])['status'] == 'complete'


def test_layer_writer_replay_refuses_changed_hessian(capture, tmp_path):
    _root, path, census, identity, acts, hessians, _record = capture
    root = tmp_path/'interrupted'
    writer = cc.CaptureWriter(root, census_path=path, identity=identity)
    writer.write(acts={'a':acts['a']}, hessians={'a':hessians['a']},
                 counts={'a':5}, maxima={'a':4.})
    resumed = cc.CaptureWriter(root, census_path=path, identity=identity)
    with pytest.raises(RuntimeError, match='replayed capture differs'):
        resumed.write(acts={'a':acts['a']}, hessians={'a':hessians['a']+torch.eye(2)},
                      counts={'a':5}, maxima={'a':4.})
    assert not (root/'capture_manifest.json').exists()


def test_layer_writer_refuses_insufficient_disk(capture, tmp_path, monkeypatch):
    import shutil
    _root, path, census, identity, acts, hessians, _record = capture
    monkeypatch.setattr(shutil, 'disk_usage', lambda _: SimpleNamespace(free=1))
    with pytest.raises(RuntimeError, match='additional disk bytes'):
        cc.CaptureWriter(tmp_path/'no-space', census_path=path, identity=identity)


@pytest.mark.parametrize('streamed_selection', [False, True])
def test_cli_capture_then_reuse_never_repeats_forward(monkeypatch,tmp_path,streamed_selection):
    # This synthetic orchestration fixture has no source CUDA allocations;
    # the real GLM test exercises the finite-cgroup guard on the native lane.
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    from test_tessera_campaign_resume import _main_fixture,UNIT
    tc,_,argv,model,inputs = _main_fixture(monkeypatch,tmp_path,out_features=32)
    model.config = SimpleNamespace(_attn_implementation='eager')
    fields = canonical_fields()
    if streamed_selection:
        fields['model_load_contract'] = dict(schema='prismaquant.streaming_initialization.v1',
            scope='streamed_text_source_forward', status='completed',
            transformers_version=importlib.metadata.version('transformers'),
            model_class='SyntheticSource', dtype='torch.bfloat16', layers_prefix='model.layers.',
            num_layers=1, persistent_tensors=1, derived_buffers=0,
            state_sha256='a'*64, source_map_sha256='b'*64)
    monkeypatch.setattr(prismaquant,'pretrained_initialization_contract',lambda model:fields['model_load_contract'])
    argv += ['--attention-implementation','eager']
    source = tmp_path/'source'
    source.mkdir()
    (source/'config.json').write_text('{}')
    (source/'model.safetensors').write_bytes(b'fixture')
    argv[argv.index('--model')+1] = str(source)
    argv[argv.index('--hessian')+1] = 'require'
    calibration = tc.th.calibration_identity(inputs['text'],inputs['tokens'],fit_tokens=4,
        source='wikitext-2-raw-v1/train',split_role='calibration',model=str(source),
        seed=0,nsamples=32,seqlen=512,fit_tokens_min=4)
    census = tc.calibration_census({UNIT:4},{UNIT:3.},args=SimpleNamespace(model=str(source),
        nsamples=32,seqlen=512,seed=0,layer_stride=1),groups={'u:'+UNIT:[UNIT]},
        dense_targets=[UNIT],expert_targets=[],shapes={UNIT:[32,256]},identity=calibration,**fields)
    census_path = tmp_path/'census.json'
    census_path.write_text(json.dumps(census))
    argv += ['--nsamples','32','--seqlen','512','--layer-stride','1',
             '--calibration-census',str(census_path)]
    root = tmp_path/'full-capture'
    assert tc.main([*argv,'--capture-calibration-out',str(root)]) == 0
    monkeypatch.setattr(calibration_forward,'capture_activation_statistics',lambda *a,**k: pytest.fail('repeated forward'))
    assert tc.main([*argv,'--capture-calibration-out',str(root)]) == 0
    if streamed_selection:
        from prismaquant import cost_streaming, autoscale
        source_calls = []
        def snapshot(names, **kwargs):
            source_calls.append(list(names))
            return {UNIT: model.model.layers[0].proj.weight.detach().clone()}, dict(
                schema='prismaquant.selected_source_weights.v1', source_forward_count=0)
        runner = SimpleNamespace(model=model, snapshot_selected_weights=snapshot,
            shutdown=lambda: source_calls.append('shutdown'))
        monkeypatch.setattr(cost_streaming, 'build_streamed_causal_lm', lambda *a, **k: runner)
        monkeypatch.setattr(autoscale, 'selected_anchor_resources', lambda *a, **k: dict(
            memory_bytes=1024**3, selected_source_weight_bytes=32768,
            # The campaign builds the encoder memo with the capacity the plan
            # charged for, so a stub plan publishes one too.
            encoder_memo_capacity=1,
            phases={'resident_anchors': {'factorization_scratch_bytes': 4*256**2*4}}))
        selection = tmp_path/'units.json'
        selection.write_text(json.dumps(dict(schema=campaign_selection.UNITS_SCHEMA,
            groups=[dict(key='u:'+UNIT, members=[UNIT])])))
        argv += ['--streaming', '--units', str(selection),
                 '--calibration-cache-sha256', cc.sha256(root/'capture_manifest.json')]
    from prismaquant.tessera_campaign_requests import ResidentCampaignWeights, SelectedCampaignWeights
    real_loaded = tc.run_loaded_campaign
    loaded = []
    def run_loaded(request, **kwargs):
        loaded.append((request.source, kwargs['calibration_cache']))
        return real_loaded(request, **kwargs)
    monkeypatch.setattr(tc, 'run_loaded_campaign', run_loaded)
    assert tc.main([*argv,'--calibration-cache',str(root/'capture_manifest.json')]) == tc.EXIT_EMPTY_MENU
    assert len(loaded) == 1
    source_request, actual_capture = loaded[0]
    assert isinstance(source_request, SelectedCampaignWeights if streamed_selection else ResidentCampaignWeights)
    assert actual_capture['path'] == str((root/'capture_manifest.json').resolve())
    assert actual_capture['sha256'] == cc.sha256(root/'capture_manifest.json')
    if streamed_selection:
        assert source_calls == [[UNIT], 'shutdown']


def test_merge_refuses_disagreeing_capture_bindings():
    from test_tessera_campaign_fanout import _payloads
    payloads = _payloads()
    for index,payload in enumerate(payloads.values()):
        payload['provenance']['calibration_cache'] = dict(path='/capture.json',sha256=str(index))
    with pytest.raises(campaign_table.MergeRefused,match='calibration_cache'):
        campaign_table.merge_payloads(payloads,census={'counts':{'a':16384,'b':16384}},capture_sha256='merged')


@pytest.mark.parametrize('field',['model_load_contract','attention_implementation','capture_runtime'])
def test_identity_refuses_legacy_or_changed_census(capture,field):
    root,path,census,capture_id,acts,hessians,record = capture
    census.pop(field)
    path.write_text(json.dumps(census))
    with pytest.raises((RuntimeError,ValueError),match='initialization|runtime|attention'):
        identity(path,calibration=capture_id['calibration'],max_act_rows=2)


@pytest.mark.parametrize('field',['model_load_contract','attention_implementation','capture_runtime','schema'])
def test_downstream_contract_refuses_unqualified_identity(capture,field):
    root,path,census,capture_id,acts,hessians,record = capture
    manifest = json.loads(Path(record['path']).read_text())
    manifest['identity'].pop(field)
    Path(record['path']).write_text(json.dumps(manifest))
    with pytest.raises((RuntimeError,ValueError),match='initialization|runtime'):
        cc.require_capture_contract(record['path'])


@pytest.mark.parametrize('kwargs_route',[False,True])
def test_boundary_callback_preserves_raw_arguments_and_reservoir(kwargs_route):
    from test_tessera_campaign_packed import _RoutedModel,EXPERT_PREFIX
    from prismaquant.production_weight_cache import _PackedExpertActivationCollector
    model = _RoutedModel().to(torch.bfloat16)
    module = model.model.layers[2].feed_forward.experts
    x = torch.arange(32,dtype=torch.bfloat16).reshape(8,4)/32
    indices = torch.arange(8).remainder(2).reshape(8,1)
    weights = torch.ones(8,1,dtype=torch.bfloat16)
    snapshots = []
    for callback in (None,lambda name,actual,args,kwargs:snapshots.append((name,actual,args,kwargs))):
        collector = _PackedExpertActivationCollector(model,{EXPERT_PREFIX},module_token_budget=3,
            store_device='cpu',boundary_consumer=callback)
        collector.install()
        try:
            if kwargs_route:
                module(x,indices=indices,weights=weights)
            else:
                module(x,indices,weights)
        finally:
            collector.remove()
        sampled = torch.cat(collector.activations[EXPERT_PREFIX])
        if callback is None:
            original = sampled
        else:
            assert torch.equal(original,sampled)
    name,actual,args,kwargs = snapshots[0]
    assert name == EXPERT_PREFIX and actual is module and args[0] is x
    assert (kwargs['indices'] if kwargs_route else args[1]) is indices
    assert (kwargs['weights'] if kwargs_route else args[2]) is weights
    assert not module._forward_pre_hooks


def test_campaign_boundary_coordinates_follow_batched_calibration_ids():
    from test_tessera_campaign_packed import _RoutedModel,EXPERT_PREFIX
    from prismaquant import tessera_campaign as tc
    class TokenModel(_RoutedModel):
        def forward(self,ids):
            hidden = torch.stack((ids.float()*2-1,ids.float(),ids.float()+1,ids.float()-1),dim=-1)
            return super().forward(hidden)
    model = TokenModel()
    tokens = [torch.tensor([[0,1],[1,0]]),torch.tensor([[0,1]])]
    captures = []
    values = calibration_forward.capture_activation_statistics(model,[EXPERT_PREFIX+'.0.w1',EXPERT_PREFIX+'.1.w1'],
        tokens,2,'cpu',want_hessian=True,
        boundary_consumer=lambda name,module,args,kwargs,coords:captures.append((args[0].clone(),coords.clone())))
    assert len(captures) == 2
    assert captures[0][1].tolist() == [[0,0],[0,1],[1,0],[1,1]]
    assert captures[1][1].tolist() == [[2,0],[2,1]]
    assert captures[0][0][:,0].tolist() == [-1,1,1,-1]
    assert all(count == 3 for count in values[2].values())


def test_layer_writer_releases_previous_resume_storage_before_next_load(capture, monkeypatch):
    from torch.multiprocessing.reductions import StorageWeakRef
    root, path, census, identity, acts, hessians, _record = capture
    writer = cc.CaptureWriter(root, census_path=path, identity=identity)
    original_load = torch.load
    storages, loaded = [], []

    def load(filename, *args, **kwargs):
        assert all(ref.expired() for ref in storages), 'previous resume entry still owns CPU storage'
        payload = original_load(filename, *args, **kwargs)
        storages.extend(StorageWeakRef(payload[key].untyped_storage())
                        for key in ('inputs', 'hessian'))
        loaded.append(Path(filename).name)
        return payload

    monkeypatch.setattr(torch, 'load', load)
    writer.write(acts=acts, hessians=hessians, counts=census['counts'], maxima=census['max_abs'])
    assert loaded == ['a.pt', 'b.pt']
    assert all(ref.expired() for ref in storages)
    assert set(writer.records) == {'a', 'b'}


def test_bounded_writer_advises_only_verified_durable_entries_and_guards_sealing(capture, monkeypatch):
    from prismaquant import activation_cache_io as cache
    root, path, census, identity, acts, hessians, _record = capture
    events = []
    from prismaquant.file_identity import file_stat_signature
    def advise(filename, *, expected_stat):
        # The signature the real advice checks (inode, size, mtime, ctime).
        # Not atime: the writer no longer reads its entry back (PQ #1896), so
        # the first read of a new entry by anything moves its atime.
        assert file_stat_signature(Path(filename).stat()) == file_stat_signature(expected_stat)
        events.append(('advice', Path(filename).name))
    monkeypatch.setattr(cache, 'release_activation_cache_file_pages', advise)
    writer = cc.CaptureWriter(root, census_path=path, identity=identity,
        release_file_pages=True, resource_check=lambda label: events.append(('check', label)))
    writer.write(acts=acts, hessians=hessians, counts=census['counts'], maxima=census['max_abs'])
    writer.finish(model_load_contract=identity['model_load_contract'])
    # The seal holds each replay-verified entry to its fingerprint and reads
    # nothing, so it has no pages to advise (PQ #1896).
    assert events == [
        ('check', 'before_capture_write:a'), ('advice', 'a.pt'), ('check', 'after_capture_write:a'),
        ('check', 'before_capture_write:b'), ('advice', 'b.pt'), ('check', 'after_capture_write:b'),
        ('check', 'before_capture_seal:a'), ('check', 'after_capture_seal:a'),
        ('check', 'before_capture_seal:b'), ('check', 'after_capture_seal:b')]
    events.clear()
    (root/'inputs/a.pt').write_bytes(b'corrupt')
    writer = cc.CaptureWriter(root, census_path=path, identity=identity, release_file_pages=True)
    with pytest.raises(RuntimeError, match='entry changed'):
        writer.write(acts=acts, hessians=hessians, counts=census['counts'], maxima=census['max_abs'])
    assert not events


def test_guarded_source_hash_matches_legacy_and_refuses_between_bounded_reads(tmp_path):
    path = tmp_path/'source.bin'
    path.write_bytes(b'a'*(17*1024**2))
    events = []
    assert cc.sha256(path, resource_check=events.append) == cc.sha256(path)
    assert sum(label.startswith('after_') for label in events) == 2
    def refuse(label):
        if label.startswith('after_'):
            raise RuntimeError('physical hash refusal')
    with pytest.raises(RuntimeError, match='physical hash refusal'):
        cc.sha256(path, resource_check=refuse)


def test_page_advice_fences_durability_and_refuses_changed_files(tmp_path, monkeypatch):
    import os
    from prismaquant.perturbed_x_cache import release_activation_cache_file_pages
    path = tmp_path/'entry.pt'
    path.write_bytes(b'complete entry')
    expected = path.stat()
    events = []
    original_fsync = os.fsync
    def fsync(fd):
        events.append('fsync')
        original_fsync(fd)
    monkeypatch.setattr(os, 'fsync', fsync)
    monkeypatch.setattr(os, 'posix_fadvise', lambda fd, start, size, mode:
                        events.append(('advice', start, size, mode)))
    release_activation_cache_file_pages(path, expected_stat=expected)
    assert events == ['fsync', ('advice', 0, 0, os.POSIX_FADV_DONTNEED)]
    assert path.read_bytes() == b'complete entry'
    events.clear()
    path.write_bytes(b'changed entry')
    with pytest.raises(RuntimeError, match='changed before page advice'):
        release_activation_cache_file_pages(path, expected_stat=expected)
    assert not events


def test_guarded_hash_advises_only_consumed_pages_and_keeps_the_content_digest(tmp_path, monkeypatch):
    import os
    path = tmp_path/'source.bin'
    path.write_bytes(b'z'*(17*1024**2+3))
    expected = cc.sha256(path)
    advice = []
    def advise(fd, start, size, mode):
        assert start+size <= os.lseek(fd, 0, os.SEEK_CUR)
        advice.append((start, size, mode))
    monkeypatch.setattr(os, 'posix_fadvise', advise)
    assert cc.sha256(path, release_read_pages=True) == expected
    assert advice == [(0, 16*1024**2, os.POSIX_FADV_DONTNEED),
                      (16*1024**2, 1024**2, os.POSIX_FADV_DONTNEED)]
    changed = []
    def change(label):
        if label.startswith('after_') and not changed:
            with path.open('r+b') as handle:
                handle.write(b'x')
            changed.append(True)
    with pytest.raises(RuntimeError, match='changed during guarded capture hashing'):
        cc.sha256(path, resource_check=change)


@pytest.mark.parametrize("selected,requested,accepted", [
    (True, "proj", True), (True, "other", False), (False, "other", True),
])
def test_cli_cache_reader_requires_coverage_not_equal_output_scope(
        monkeypatch, tmp_path, selected, requested, accepted):
    from test_tessera_campaign_resume import _main_fixture, UNIT
    tc, _, argv, model, inputs = _main_fixture(monkeypatch, tmp_path, out_features=32)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model.config = SimpleNamespace(_attn_implementation="eager")
    model.model.layers[0].other = torch.nn.Linear(256, 32, bias=False, dtype=torch.bfloat16)
    other = "model.layers.0.other"
    fields = canonical_fields()
    monkeypatch.setattr(prismaquant, "pretrained_initialization_contract",
                        lambda _model: fields["model_load_contract"])
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"cache consumer fixture source")
    argv[argv.index("--model") + 1] = str(source)
    argv[argv.index("--hessian") + 1] = "require"
    calibration = tc.th.calibration_identity(
        inputs["text"], inputs["tokens"], fit_tokens=4, source="wikitext-2-raw-v1/train",
        split_role="calibration", model=str(source), seed=0, nsamples=32, seqlen=512,
        fit_tokens_min=4)
    rows = {UNIT: inputs["rows"], other: inputs["rows"] * 0.5}
    hessians = {name: value.T @ value for name, value in rows.items()}
    maxima = {name: float(value.abs().max()) for name, value in rows.items()}
    census = tc.calibration_census(
        {UNIT: 4, other: 4}, maxima, args=SimpleNamespace(
            model=str(source), nsamples=32, seqlen=512, seed=0, layer_stride=1),
        groups={"u:" + name: [name] for name in rows}, dense_targets=list(rows),
        expert_targets=[], shapes={name: [32, 256] for name in rows},
        identity=calibration, **fields)
    census_path = tmp_path / "census.json"
    census_path.write_text(json.dumps(census))
    names = [UNIT] if selected else list(rows)
    capture_id = cc.capture_identity(
        census_path, calibration=calibration, max_act_rows=512,
        model_load_contract=fields["model_load_contract"], attention_implementation="eager",
        **({"unit_names": names} if selected else {}))
    root = tmp_path / "capture"
    record = cc.publish_capture(
        root, census_path=census_path, identity=capture_id,
        acts={name: rows[name] for name in names},
        hessians={name: hessians[name] for name in names},
        counts={name: 4 for name in names}, maxima={name: maxima[name] for name in names})
    requested_name = "model.layers.0." + requested
    selection = tmp_path / "units.json"
    selection.write_text(json.dumps({"schema": campaign_selection.UNITS_SCHEMA, "model": str(source),
        "layer_stride": 1, "groups": [{"key": "u:" + requested_name,
                                       "members": [requested_name]}]}))
    argv += ["--attention-implementation", "eager", "--nsamples", "32", "--seqlen", "512",
             "--layer-stride", "1", "--calibration-census", str(census_path),
             "--units", str(selection), "--calibration-cache", record["path"],
             "--calibration-cache-sha256", record["sha256"]]
    monkeypatch.setattr(calibration_forward, "capture_activation_statistics",
                        lambda *_args, **_kwargs: pytest.fail("cache reader repeated the forward"))
    actual_prefetch = cc.prefetch_capture
    observed = []

    def read_capture(*args, **kwargs):
        values, receipt = actual_prefetch(*args, **kwargs)
        observed.append(values)
        return values, receipt

    monkeypatch.setattr(cc, "prefetch_capture", read_capture)
    if not accepted:
        with pytest.raises(RuntimeError):
            tc.main(argv)
        assert observed == []
        return
    assert tc.main(argv) == tc.EXIT_EMPTY_MENU
    acts, loaded_h, counts, loaded_maxima = observed[0]
    assert set(acts) == {requested_name}
    torch.testing.assert_close(acts[requested_name], rows[requested_name], rtol=0, atol=0)
    torch.testing.assert_close(loaded_h[requested_name], hessians[requested_name], rtol=0, atol=0)
    assert counts == {requested_name: 4}
    assert loaded_maxima == {requested_name: maxima[requested_name]}


def test_v3_unit_selection_refuses_missing_partition():
    selection = {
        "schema": campaign_selection.UNITS_SCHEMA_V3,
        "groups": [{"key": "s:experts", "members": ["expert0.gate"]}],
    }
    with pytest.raises(RuntimeError) as exc:
        campaign_selection.validate_unit_selection(selection)
    assert str(exc.value) == "--units in-memory: v3 requires explicit expert partition metadata"
