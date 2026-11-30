"""Verified capture reads consume each source byte once before deserialization."""
import builtins
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import weakref
import zipfile

import pytest
import torch

from prismaquant import perturbed_x_cache as px
from prismaquant import tessera_calibration_cache as cc


def _publish_capture(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'config.json').write_text('{}')
    (source / 'model.safetensors').write_bytes(b'bounded source fixture')
    transformers = importlib.metadata.version('transformers')
    contract = dict(schema='prismaquant.pretrained_initialization.v1',
                    scope='checkpoint_missing_state', status='completed',
                    transformers_version=transformers)
    census = dict(model=str(source), counts={'a': 5, 'b': 7}, max_abs={'a': 4., 'b': 8.},
                  unit_shapes={'a': [3, 2], 'b': [3, 2]}, layer_stride=1,
                  anchor_groups={'u:a': ['a'], 'u:b': ['b']}, model_load_contract=contract,
                  attention_implementation='eager', capture_runtime=dict(
                      torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers))
    path = tmp_path / 'census.json'
    path.write_text(json.dumps(census))
    identity = cc.capture_identity(path, calibration={'fit_ids_sha256': 'draw'}, max_act_rows=2,
                                  model_load_contract=contract, attention_implementation='eager')
    acts = {'a': torch.tensor([[1., 2.], [3., 4.]]), 'b': torch.ones(2, 2)}
    hessians = {'a': torch.eye(2) * 13, 'b': torch.eye(2) * 25}
    root = tmp_path / 'capture'
    record = cc.publish_capture(root, census_path=path, identity=identity, acts=acts,
                                hessians=hessians, counts=census['counts'], maxima=census['max_abs'])
    return root, path, census, identity, acts, hessians, record


@pytest.fixture
def capture(tmp_path):
    return _publish_capture(tmp_path)


@pytest.fixture(scope='module')
def read_only_capture(tmp_path_factory):
    return _publish_capture(tmp_path_factory.mktemp('verified-capture'))


def policy(*, buffer=1024**2, scratch=1024**2):
    return dict(schema='prismaquant.verified_activation_load.v1',
                max_buffer_bytes=buffer, max_scratch_bytes=scratch)


def test_completed_capture_reader_does_not_fsync(read_only_capture, monkeypatch):
    _root, _path, census, identity, acts, hessians, record = read_only_capture
    calls = []
    fsync = os.fsync

    def counted(descriptor):
        calls.append(descriptor)
        return fsync(descriptor)

    monkeypatch.setattr(os, 'fsync', counted)
    values, _ = cc.prefetch_capture(record['path'], expected_identity=identity,
        census=census, names=['a'], device='cpu', release_file_pages=True)
    assert torch.equal(values[0]['a'], acts['a'])
    assert torch.equal(values[1]['a'], hessians['a'])
    assert calls == []


def test_prefetch_reads_selected_artifact_bytes_once(read_only_capture, monkeypatch):
    root, _path, census, identity, acts, hessians, record = read_only_capture
    artifact = root / 'inputs/a.pt'
    count = {'bytes': 0, 'opens': 0}
    class Counted:
        def __init__(self, handle):
            self.handle = handle
        def __getattr__(self, name):
            return getattr(self.handle, name)
        def read(self, *args):
            result = self.handle.read(*args)
            count['bytes'] += len(result)
            return result
        def readinto(self, target):
            size = self.handle.readinto(target)
            count['bytes'] += size or 0
            return size
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return self.handle.__exit__(*args)
    def counting(original):
        def opened(path, *args, **kwargs):
            result = original(path, *args, **kwargs)
            actual = Path(os.readlink(f'/proc/self/fd/{path}')) if isinstance(path, int) else Path(path)
            if actual == artifact:
                count['opens'] += 1
                return Counted(result)
            return result
        return opened
    monkeypatch.setattr(builtins, 'open', counting(builtins.open))
    monkeypatch.setattr(io, 'open', counting(io.open))
    values, _ = cc.prefetch_capture(record['path'], expected_identity=identity,
        census=census, names=['a'], device='cpu', verified_load_policy=policy())
    assert torch.equal(values[0]['a'], acts['a'])
    assert torch.equal(values[1]['a'], hessians['a'])
    assert count['bytes'] == artifact.stat().st_size, count

def load(path, **kwargs):
    return px.load_verified_activation_cache_entry(path,
        expected_sha256=kwargs.pop('expected_sha256', cc.sha256(path)),
        policy=kwargs.pop('policy', policy(buffer=8*1024**2)),
        max_storage_bytes=kwargs.pop('max_storage_bytes', 4*1024**2), **kwargs)


@pytest.mark.parametrize('config', [{}, {'schema': 'wrong'}, policy(buffer=True),
    policy(scratch=1024), {**policy(), 'unknown': 1}])
def test_closed_policy_rejects_unpriced_or_ambiguous_budget(config):
    with pytest.raises(ValueError):
        px.normalize_verified_activation_load(config)


def test_cap_refuses_before_opening_or_allocating(read_only_capture, monkeypatch):
    path = read_only_capture[0]/'inputs/a.pt'
    def refuse(*args, **kwargs):
        pytest.fail('oversized input was opened')
    # os is shared with pytest; restore the sentinel before temporary cleanup.
    with monkeypatch.context() as patch:
        patch.setattr(px.os, 'open', refuse)
        with pytest.raises(RuntimeError, match='buffer budget'):
            load(path, policy=policy(buffer=1))


def test_selected_roster_preflight_refuses_before_any_load(capture, monkeypatch):
    root, _, census, identity, _, _, receipt = capture
    (root/'inputs/b.pt').write_bytes(b'x'*(1024**2+1))
    monkeypatch.setattr(px, 'load_verified_activation_cache_entry',
                        lambda *a, **k: pytest.fail('loaded before roster preflight'))
    with pytest.raises(RuntimeError, match='buffer budget'):
        cc.prefetch_capture(receipt['path'], expected_identity=identity, census=census,
            names=['a', 'b'], device='cpu', verified_load_policy=policy())


def test_large_tensor_uses_readinto_and_releases_buffer_before_return(tmp_path, monkeypatch):
    path = tmp_path/'large.pt'
    expected = torch.arange(1024**2, dtype=torch.float32)
    torch.save({'inputs': expected}, path)
    reads, refs, checks = [], [], []
    original = px._VerifiedBufferReader
    class Watched(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            refs.append(weakref.ref(self))
        def readinto(self, target):
            reads.append(len(target))
            return super().readinto(target)
    monkeypatch.setattr(px, '_VerifiedBufferReader', Watched)
    def guard(label, **kwargs):
        checks.append(label)
        if label.startswith('after_verified_capture_buffer_release'):
            assert all(ref() is None for ref in refs)
    value, receipt = load(path, resource_check=guard)
    assert torch.equal(value['inputs'], expected)
    assert max(reads) >= expected.numel()*expected.element_size()
    assert receipt['source_read_bytes'] == path.stat().st_size
    assert receipt['archive_storage_bytes'] == expected.numel()*expected.element_size()
    assert receipt['live_buffer_bytes'] == 0 and refs[0]() is None
    assert checks[-1].startswith('after_verified_capture_buffer_release')


@pytest.mark.parametrize('failure', ['checksum', 'truncate', 'replace_read', 'replace_decode', 'symlink'])
def test_mutated_or_unsealed_source_refuses(capture, monkeypatch, failure):
    path = capture[0]/'inputs/a.pt'
    digest = cc.sha256(path)
    if failure == 'checksum':
        digest = '0'*64
    if failure == 'symlink':
        real = path.with_suffix('.real')
        path.rename(real)
        path.symlink_to(real)
    fired = False
    def guard(label, **kwargs):
        nonlocal fired
        point = 'before_verified_capture_decode' if failure == 'replace_decode' else 'before_verified_capture_read'
        if fired or not label.startswith(point):
            return
        fired = True
        if failure == 'truncate':
            with path.open('r+b') as handle:
                handle.truncate(8)
        elif failure.startswith('replace'):
            replacement = path.with_suffix('.new')
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
    with pytest.raises(RuntimeError, match='checksum|changed|truncated|nonsymlink'):
        load(path, expected_sha256=digest, resource_check=guard)


def test_archive_backing_storage_refuses_before_torch_decode(tmp_path, monkeypatch):
    path = tmp_path/'view.pt'
    torch.save({'inputs': torch.zeros(4096)[:1]}, path)
    monkeypatch.setattr(px.torch, 'load', lambda *a, **k: pytest.fail('decoded overbudget storage'))
    with pytest.raises(RuntimeError, match='backing storage'):
        load(path, max_storage_bytes=4)


def test_alias_backing_storage_is_charged_once(tmp_path):
    path = tmp_path/'alias.pt'
    tensor = torch.arange(32, dtype=torch.float32)
    torch.save({'a': tensor[:4], 'b': tensor[4:8]}, path)
    value, receipt = load(path, max_storage_bytes=128)
    assert value['a'].untyped_storage()._cdata == value['b'].untyped_storage()._cdata
    assert receipt['archive_storage_bytes'] == 128


@pytest.mark.parametrize('fault', ['opaque', 'nonfinite', 'geometry', 'extra', 'stride'])
def test_capture_rejects_noncanonical_payload(capture, fault):
    root, _, census, identity, _, _, receipt = capture
    path = root/'inputs/a.pt'
    value = torch.load(path, weights_only=True)
    if fault == 'opaque': value['max_abs'] = {4.}
    if fault == 'nonfinite': value['inputs'][0, 0] = float('nan')
    if fault == 'geometry': value['inputs'] = value['inputs'].reshape(1, 4)
    if fault == 'extra': value['hidden'] = torch.zeros(1)
    if fault == 'stride': value['inputs'] = value['inputs'].T
    torch.save(value, path)
    manifest = json.loads(Path(receipt['path']).read_text())
    manifest['entries']['a']['sha256'] = cc.sha256(path)
    Path(receipt['path']).write_text(json.dumps(manifest))
    with pytest.raises((RuntimeError, TypeError), match='opaque|nonfinite|geometry|owners|contiguous|backing storage'):
        cc.prefetch_capture(receipt['path'], expected_identity=identity, census=census,
            names=['a'], device='cpu', verified_load_policy=policy())


def test_buffer_released_on_decode_failure(read_only_capture, monkeypatch):
    refs = []
    original = px._VerifiedBufferReader
    class Watched(original):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            refs.append(weakref.ref(self))
    monkeypatch.setattr(px, '_VerifiedBufferReader', Watched)
    def fail(reader, **kwargs):
        raise RuntimeError('decode failed')
    monkeypatch.setattr(px.torch, 'load', fail)
    with pytest.raises(RuntimeError, match='decode failed') as failure:
        load(read_only_capture[0]/'inputs/a.pt')
    # A retained traceback may retain the adapter, but no raw buffer view.
    assert refs[0]() is None or refs[0]()._view is None


def test_writer_resume_seal_and_prefetch_preserve_artifact_identity(capture):
    root, path, census, identity, acts, hessians, receipt = capture
    original_manifest = Path(receipt['path']).read_bytes()
    hashes = {name: cc.sha256(root/f'inputs/{name}.pt') for name in acts}
    writer = cc.CaptureWriter(root, census_path=path, identity=identity,
                             verified_load_policy=policy())
    writer.write(acts=acts, hessians=hessians, counts=census['counts'], maxima=census['max_abs'])
    result = writer.finish(model_load_contract=identity['model_load_contract'])
    assert Path(result['path']).read_bytes() == original_manifest
    assert hashes == {name: cc.sha256(root/f'inputs/{name}.pt') for name in acts}
    assert writer.load_execution['loaded_entries'] == 2
    # The replay verified each entry; the seal holds it to the stat
    # fingerprint taken then and loads nothing again (PQ #1896).
    assert writer.seal_load_execution['loaded_entries'] == 0
    execution = {}
    values, _ = cc.prefetch_capture(result['path'], expected_identity=identity,
        census=census, names=acts, device='cpu', verified_load_policy=policy(), load_execution=execution)
    assert execution['loaded_entries'] == 2 and execution['live_buffer_bytes'] == 0
    for name in acts:
        assert torch.equal(values[0][name], acts[name])
        assert torch.equal(values[1][name], hessians[name])
    other = cc._load_execution(policy(buffer=2*1024**2), identity)
    assert other['identity_sha256'] != execution['identity_sha256']


def test_regular_file_replaced_by_fifo_does_not_block(capture, monkeypatch):
    path = capture[0]/'inputs/a.pt'
    digest = cc.sha256(path)
    original = os.open
    def replaced(name, flags, *args, **kwargs):
        if Path(name) == path:
            assert flags & os.O_NONBLOCK, 'special-file replacement could block before fstat'
            path.unlink()
            os.mkfifo(path)
        return original(name, flags, *args, **kwargs)
    monkeypatch.setattr(os, 'open', replaced)
    with pytest.raises(RuntimeError, match='changed'):
        # Supply the digest directly; do not hash the FIFO in this test helper.
        px.load_verified_activation_cache_entry(path, expected_sha256=digest,
            policy=policy(), max_storage_bytes=32)


@pytest.mark.parametrize('kind', ['compressed', 'duplicate', 'metadata'])
def test_archive_layout_refuses_before_cpu_decode(tmp_path, monkeypatch, kind):
    path = tmp_path/'invalid.pt'
    with zipfile.ZipFile(path, 'w', compression=(zipfile.ZIP_DEFLATED
            if kind == 'compressed' else zipfile.ZIP_STORED)) as archive:
        archive.writestr('archive/data.pkl', b'x'*(20000 if kind == 'metadata' else 2))
        archive.writestr('archive/data/0', b'1234')
        if kind == 'duplicate':
            archive.writestr('archive/data/0', b'1234')
    monkeypatch.setattr(px.torch, 'load', lambda *a, **k: pytest.fail('decoded invalid archive'))
    with pytest.raises(RuntimeError, match='archive|metadata'):
        load(path)


def test_many_empty_zip_entries_refuse_before_zipinfo_construction(tmp_path, monkeypatch):
    path = tmp_path/'many.pt'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('archive/data.pkl', b'00')
        for index in range(1000):
            archive.writestr(f'archive/data/{index}', b'')
    # Constructing even the directory objects must wait for scratch admission.
    monkeypatch.setattr(zipfile.ZipFile, '_RealGetContents',
        lambda *a, **k: pytest.fail('ZipInfo construction preceded metadata admission'))
    with pytest.raises(RuntimeError, match='directory.*scratch'):
        load(path)


def test_forged_small_eocd_count_cannot_hide_many_entries(tmp_path, monkeypatch):
    import struct
    path = tmp_path/'lying-directory.pt'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('archive/data.pkl', b'00')
        for index in range(40):
            archive.writestr(f'archive/data/{index}', b'')
    raw = bytearray(path.read_bytes())
    location = raw.rfind(zipfile.stringEndArchive)
    struct.pack_into('<HH', raw, location+8, 1, 1)
    path.write_bytes(raw)
    monkeypatch.setattr(zipfile.ZipFile, '_RealGetContents',
        lambda *a, **k: pytest.fail('forged count reached ZipInfo allocation'))
    with pytest.raises(RuntimeError, match='directory.*scratch|directory count'):
        load(path)


def test_declared_pickle_storage_refuses_before_any_torch_allocation(tmp_path, monkeypatch):
    import pickletools
    import struct
    path = tmp_path/'declared-storage.pt'
    torch.save({'inputs': torch.ones(1)}, path)
    with zipfile.ZipFile(path) as archive:
        entries = {entry.filename: archive.read(entry) for entry in archive.infolist()}
    name = next(name for name in entries if name.endswith('/data.pkl'))
    raw = entries[name]
    operations = list(pickletools.genops(raw))
    persistent = next(i for i, (op, _, _) in enumerate(operations) if op.name == 'BINPERSID')
    numeric = max(i for i in range(persistent) if operations[i][0].name in ('BININT','BININT1','BININT2'))
    assert operations[numeric][1] == 1
    start, stop = operations[numeric][2], operations[numeric+1][2]
    entries[name] = raw[:start]+b'J'+struct.pack('<i', 1024**3)+raw[stop:]
    with zipfile.ZipFile(path, 'w') as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    monkeypatch.setattr(px.torch, 'load',
        lambda *a, **k: pytest.fail('oversized pickle declaration reached Torch allocation'))
    with pytest.raises(RuntimeError, match='declared pickle storage'):
        load(path, max_storage_bytes=4)


@pytest.mark.parametrize('kind', ['sparse_memo', 'memoize', 'frame', 'extension'])
def test_pickle_parser_allocations_refuse_before_unpickler_construction(tmp_path, monkeypatch, kind):
    import struct
    path = tmp_path/'parser-budget.pt'
    if kind == 'sparse_memo':
        raw = b'\x80\x02}r'+struct.pack('<I', 2**30)+b'.'
    elif kind == 'memoize':
        raw = b'\x80\x04}'+b'\x94'*3000+b'.'
    elif kind == 'frame':
        raw = b'\x80\x04\x95'+struct.pack('<Q', 2**40)+b'}.'
    else:
        raw = b'\x80\x02\x82\x01.'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('archive/data.pkl', raw)
        archive.writestr('archive/data/0', b'1234')
    class ConstructorRefusal(px.pickle.Unpickler):
        def __init__(self, *args, **kwargs):
            pytest.fail('unpriced parser reached C Unpickler construction')
    monkeypatch.setattr(px.pickle, 'Unpickler', ConstructorRefusal)
    with pytest.raises(RuntimeError, match='pickle memo|pickle frame|extension pickle'):
        load(path)


def test_pickle_view_cannot_resize_one_storage_within_aggregate_cap(tmp_path, monkeypatch):
    import pickletools
    path = tmp_path/'resized-view.pt'
    # Aggregate S=8 would hide a4-byte storage resizing itself to8 during meta
    # restore, followed by the other4-byte storage during CPU reconstruction.
    torch.save({'inputs': torch.ones(1), 'hessian': torch.ones(1)}, path)
    with zipfile.ZipFile(path) as archive:
        entries = {entry.filename: archive.read(entry) for entry in archive.infolist()}
    name = next(name for name in entries if name.endswith('/data.pkl'))
    raw = entries[name]
    operations = list(pickletools.genops(raw))
    persistent = next(i for i, (op, _, _) in enumerate(operations) if op.name == 'BINPERSID')
    offset = next(i for i in range(persistent+1, len(operations)) if operations[i][0].name == 'BININT1')
    assert operations[offset][1] == 0
    start, stop = operations[offset][2], operations[offset+1][2]
    entries[name] = raw[:start]+b'K\x01'+raw[stop:]
    with zipfile.ZipFile(path, 'w') as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    monkeypatch.setattr(px.torch, 'load',
        lambda *a, **k: pytest.fail('resizing tensor geometry reached Torch allocation'))
    with pytest.raises(RuntimeError, match='geometry.*declared backing'):
        load(path, max_storage_bytes=8)


def test_source_read_views_share_private_buffer_and_price_kernel_pages(tmp_path, monkeypatch):
    path = tmp_path/'source-window.pt'
    expected = torch.zeros(17*1024**2//4, dtype=torch.float32)
    torch.save({'inputs': expected}, path)
    file_bytes, storage_bytes = path.stat().st_size, expected.numel()*4
    views, owners, guards = [], set(), []
    original = px.os.fdopen
    class Observed:
        def __init__(self, handle): self.handle = handle
        def __getattr__(self, key): return getattr(self.handle, key)
        def __enter__(self): return self
        def __exit__(self, *args): return self.handle.__exit__(*args)
        def readinto(self, target):
            assert isinstance(target, memoryview) and isinstance(target.obj, bytearray)
            assert len(target.obj) == file_bytes
            views.append(len(target)); owners.add(id(target.obj))
            return self.handle.readinto(target)
    monkeypatch.setattr(px.os, 'fdopen', lambda *a, **k: Observed(original(*a, **k)))
    value, receipt = load(path, max_storage_bytes=storage_bytes,
        policy=policy(buffer=file_bytes, scratch=4*1024**2),
        resource_check=lambda label, **kwargs: guards.append((label, kwargs['reserve_bytes'])))
    assert torch.equal(value['inputs'], expected)
    assert len(owners) == 1 and sum(views) == file_bytes
    assert 4*1024**2 < max(views) <= 16*1024**2
    assert guards[0][1] == 2*file_bytes + storage_bytes + 4*1024**2
    assert all(reserve == file_bytes+storage_bytes+4*1024**2
        for label, reserve in guards if label.startswith('before_verified_capture_read'))
    assert receipt['source_page_cache_reserve_bytes'] == file_bytes


def test_kernel_page_exposure_refuses_before_private_buffer_allocation(read_only_capture, monkeypatch):
    path = read_only_capture[0]/'inputs/a.pt'
    f = path.stat().st_size
    opened = []
    original = px.os.fdopen
    monkeypatch.setattr(px.os, 'fdopen', lambda *a, **k: opened.append(True) or original(*a, **k))
    def guard(label, reserve_bytes=0):
        if label.startswith('before_verified_capture_buffer') and reserve_bytes > 2*f+4*1024**2+1024**2-1:
            raise RuntimeError('priced source pages exceed remaining physical room')
    with pytest.raises(RuntimeError, match='priced source pages'):
        load(path, resource_check=guard)
    assert not opened


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf'),
    torch.finfo(torch.float32).max, -torch.finfo(torch.float32).max,
    2.0**-149, -2.0**-149, 0.0, -0.0])
@pytest.mark.parametrize('position', [0, 16, 32])
def test_scalar_finite_reduction_preserves_special_values(value, position):
    tensor = torch.zeros(33, dtype=torch.float32)
    tensor[position] = value
    assert px.bounded_cpu_float32_isfinite(tensor, max_scratch_bytes=1024**2) == bool(
        torch.isfinite(tensor).all())


def test_scalar_finite_reduction_empty_and_constant_allocation():
    assert px.bounded_cpu_float32_isfinite(torch.empty(0), max_scratch_bytes=1024**2)
    for count in (1, 2*1024**2):
        tensor = torch.ones(count, dtype=torch.float32)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                profile_memory=True) as profile:
            assert px.bounded_cpu_float32_isfinite(tensor, max_scratch_bytes=1024**2)
        # A scalar result may allocate; a temporary proportional to the source
        # would violate the separate metadata slot for large canonical Hessians.
        allocated = sum(max(0, event.self_cpu_memory_usage) for event in profile.events())
        assert allocated <= 64


@pytest.mark.parametrize('tensor', [torch.ones(3, 3).T, torch.ones(3, dtype=torch.float64),
    torch.ones(3, device='meta'), torch.ones(3, requires_grad=True)])
def test_scalar_finite_reduction_refuses_unaccountable_input(tensor):
    with pytest.raises(RuntimeError, match='contiguous CPU float32'):
        px.bounded_cpu_float32_isfinite(tensor, max_scratch_bytes=1024**2)


def test_scalar_finite_reduction_prices_native_thread_partials(monkeypatch):
    monkeypatch.setattr(torch, 'get_num_threads', lambda: 1024**2)
    monkeypatch.setattr(torch, 'aminmax', lambda *a, **k: pytest.fail('reduced before scratch check'))
    with pytest.raises(RuntimeError, match='scratch budget'):
        px.bounded_cpu_float32_isfinite(torch.ones(1), max_scratch_bytes=1024**2)
