"""A streamed capture authenticates its source and never rereads its own output.

The streamed capture hashed every source file before its forward, then read
the same bytes again for the tensors; a capture chain's prep did the same.
The writer then re-read every entry it had just written to hash it, and the
seal read them a third time. These tests hold the explicit legacy recording/write-digest mechanism.
The end-to-end fixture bypasses automatic admission only to exercise that
preserved mechanism; it is not positive immutable-provider qualification.
Automatic campaigns are separately refused by
``test_automatic_capture_source_qualification.py``. The mechanism checks:

* the source is hashed by the read that consumes it, through the descriptor
  the tensors are read through, before the first tensor reaches the capture;
* mutable source reads refuse changed bytes before decode (#2010);
* a census producer digest is compared at that first use and refuses before
  any tensor is read;
* a chain prep hashes nothing, and its join refuses quanta that recorded
  different digests for one file;
* each capture entry is hashed while it is written and never read back, and
  the seal holds it to the stat fingerprint taken then.
"""
from collections import Counter
import errno
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ElementTree

import pytest
import torch

from prismaquant import capture_layer_chain as chain
from prismaquant import tessera_calibration_cache as cc
from importlib.metadata import version
from prismaquant.file_identity import file_stat_signature


def _canonical_fields():
    return dict(model_load_contract=dict(schema='prismaquant.pretrained_initialization.v1',
        scope='checkpoint_missing_state',status='completed',
        transformers_version=importlib.metadata.version('transformers')),
        attention_implementation='eager',capture_runtime=dict(torch=torch.__version__,
        cuda=torch.version.cuda,transformers=importlib.metadata.version('transformers')))


@pytest.fixture
def capture(tmp_path):
    source = tmp_path/'source'
    source.mkdir()
    (source/'config.json').write_text('{}')
    (source/'model.safetensors').write_bytes(b'bounded source fixture')
    census = dict(model=str(source),counts={'a':5,'b':7},max_abs={'a':4.,'b':8.},
                  unit_shapes={'a':[3,2],'b':[3,2]},layer_stride=1,
                  anchor_groups={'u:a':['a'],'u:b':['b']},**_canonical_fields())
    path = tmp_path/'census.json'
    path.write_text(json.dumps(census))
    capture_id = cc.capture_identity(path, calibration={'fit_ids_sha256': 'draw'},
        max_act_rows=2, model_load_contract=census['model_load_contract'],
        attention_implementation='eager')
    acts = {'a':torch.tensor([[1.,2.],[3.,4.]]),'b':torch.ones(2,2)}
    hessians = {'a':torch.eye(2)*13,'b':torch.eye(2)*25}
    root = tmp_path/'capture'
    record = cc.publish_capture(root,census_path=path,identity=capture_id,acts=acts,
        hessians=hessians,counts=census['counts'],maxima=census['max_abs'])
    return root,path,census,capture_id,acts,hessians,record


def _mutate_preserving_mtime(path):
    """Flip one payload byte and restore mtime; ctime cannot be restored."""
    before = path.stat()
    with path.open('r+b') as handle:
        handle.seek(-1, 2)
        old = handle.read(1)
        handle.seek(-1, 2)
        handle.write(bytes([old[0] ^ 1]))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def _source(tmp_path, *, producer=None):
    """Two real safetensors shards, a config, and a census naming them."""
    from safetensors.torch import save_file
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'config.json').write_text('{}')
    save_file({'w': torch.arange(64, dtype=torch.float32).reshape(8, 8)},
              str(source / 'model-00001.safetensors'))
    save_file({'v': torch.ones(4, 4)}, str(source / 'model-00002.safetensors'))
    census = dict(model=str(source))
    if producer is not None:
        census['expert_projection'] = {'producer': {'source': producer}}
    path = tmp_path / 'census.json'
    path.write_text(json.dumps(census))
    return source, path


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# -- the source side ------------------------------------------------------------

@pytest.mark.parametrize(('filesystem', 'verity'), [
    (b'btrfs', False),
    (b'fuse', True),
    (b'btrfs', True),
])
def test_the_read_that_consumes_a_file_hashes_it_through_its_own_descriptor(
        tmp_path, monkeypatch, filesystem, verity):
    from safetensors import safe_open
    source, census = _source(tmp_path)
    shard = source / 'model-00001.safetensors'
    hashes = []
    original = cc.sha256

    def measure(fd, request, _buffer):
        assert os.path.samestat(os.fstat(fd), shard.stat())
        assert request == 0xC0046686
        if not verity:
            raise OSError(errno.ENODATA, 'fs-verity is inactive')

    def spy(path, **kwargs):
        hashes.append((Path(path).name, kwargs.get('file_descriptor')))
        return original(path, **kwargs)

    monkeypatch.setattr(cc.fcntl, 'ioctl', measure)
    monkeypatch.setattr(cc, 'descriptor_mount', lambda fd: (None, filesystem))
    monkeypatch.setattr(cc, 'sha256', spy)
    with cc.record_capture_source(census, model=source) as owner:
        with owner.safe_open(safe_open, shard, framework='pt') as reader:
            assert hashes == []  # opening reads the header only
            assert torch.equal(reader.get_tensor('w'),
                               torch.arange(64, dtype=torch.float32).reshape(8, 8))
            reader.get_tensor('w')
            held = owner._files[shard.name]['fd']
            assert hashes == [(shard.name, held)]
        assert hashes == [(shard.name, held)]
        receipt = owner.receipt()
    assert receipt['schema'] == cc.RECORDING_RECEIPT_SCHEMA
    assert [(row['name'], row['sha256'], row['payload_reads'])
            for row in receipt['verified_files']] == [(shard.name, _digest(shard), 2)]
    verified_bytes = 0 if verity and filesystem == b'btrfs' else 72 + 2 * 256
    assert receipt['payload_bytes_verified'] == verified_bytes
    assert receipt['verified_files'][0]['bytes_verified'] == verified_bytes
    assert receipt['metadata_only_shards'] == []


def test_bytes_that_change_between_the_hash_and_the_read_refuse(tmp_path):
    from safetensors import safe_open
    source, census = _source(tmp_path)
    shard = source / 'model-00001.safetensors'
    owner = cc.record_capture_source(census, model=source)
    reader = owner.safe_open(safe_open, shard, framework='pt')
    with pytest.raises(RuntimeError, match='changed during consumption'):
        with reader as handle:
            handle.get_tensor('w')  # the hash, then the read
            _mutate_preserving_mtime(shard)
            handle.get_tensor('w')
    # Nothing the owner recorded can be sealed: the object it hashed is gone.
    with pytest.raises(RuntimeError, match='changed during consumption'):
        owner.recorded_source_files()
    with pytest.raises(RuntimeError, match='changed during consumption'):
        owner.close()


def test_a_change_after_the_last_read_refuses_at_the_read_lease_exit(tmp_path):
    """Exercise the exit fence with deterministic observable drift, even on ZFS.

    Immediate writes can preserve ctime within a filesystem timestamp tick
    (#2010); the separate test above retains the mtime-restoration control.
    """
    from safetensors import safe_open
    from prismaquant.file_identity import file_stat_signature
    source, census = _source(tmp_path)
    shard = source / 'model-00001.safetensors'
    owner = cc.record_capture_source(census, model=source)
    with pytest.raises(RuntimeError, match='changed during consumption'):
        with owner.safe_open(safe_open, shard, framework='pt') as handle:
            handle.get_tensor('w')
            before = shard.stat()
            _mutate_preserving_mtime(shard)
            os.utime(shard, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
            assert file_stat_signature(shard.stat()) != file_stat_signature(before)
    with pytest.raises(RuntimeError, match='changed during consumption'):
        owner.close()


@pytest.mark.parametrize('recording', [False, True], ids=['sealed', 'recording'])
@pytest.mark.parametrize('development', [False, True], ids=['certified', 'development'])
def test_same_signature_payload_bytes_are_refused_before_decode(
        tmp_path, monkeypatch, recording, development):
    from safetensors import safe_open
    source, census = _source(tmp_path)
    shard = source / 'model-00001.safetensors'
    expected = _digest(shard)
    assert shard.stat().st_size == 328

    monkeypatch.setenv('PRISMAQUANT_DEV_MODE', '1' if development else '0')
    stored_digest = '0' * 64 if development else expected
    owner = (cc.record_capture_source(census, model=source) if recording else
             cc.CaptureSourceAuthentication(source, {'source_files': {shard.name: stored_digest}},
                                           {}, manifest_sha256=None))
    with owner.safe_open(safe_open, shard, framework='pt') as reader:
        assert torch.equal(reader.get_tensor('w'), torch.arange(64).float().reshape(8, 8))
    read = os.preadv

    def corrupt_buffer(fd, buffers, offset):
        count = read(fd, buffers, offset)
        if fd == owner._files[shard.name]['fd'] and count:
            buffers[0][0] ^= 1
        return count

    monkeypatch.setattr(os, 'preadv', corrupt_buffer)
    # The corruption enters at os.preadv, so this read takes the Python pass and not the pq-io-rs single pass.
    from types import SimpleNamespace
    from prismaquant import mapped_weights
    monkeypatch.setattr(mapped_weights, 'io_rs', SimpleNamespace(library=lambda: None))
    with pytest.raises(RuntimeError, match='content changed during consumption'):
        with owner.safe_open(safe_open, shard, framework='pt') as reader:
            with pytest.raises(RuntimeError, match='content changed during consumption'):
                reader.get_tensor('w')
    with pytest.raises(RuntimeError, match='content changed during consumption'):
        owner.receipt()
    with pytest.raises(RuntimeError, match='content changed during consumption'):
        owner.close()
    assert _digest(shard) == expected


@pytest.mark.parametrize('recording', [False, True], ids=['sealed', 'recording'])
@pytest.mark.parametrize(('operation', 'args'), [
    ('get_tensor', ('w',)), ('keys', ()), ('metadata', ()), ('get_slice', ('w',)),
])
def test_changed_disk_bytes_refuse_with_the_same_stat_signature(
        tmp_path, monkeypatch, recording, operation, args):
    from safetensors import safe_open
    from prismaquant.mount_facts import find_mount

    source, census = _source(tmp_path)
    shard = source / 'model-00001.safetensors'
    raw = shard.read_bytes()
    assert len(raw) == 328
    expected_sha256 = hashlib.sha256(raw).hexdigest()
    offset, updated = ((324, bytes(4)) if operation == 'get_tensor'
                       else (8, raw[8:72].replace(b'"w"', b'"z"')))
    signature = cc.file_stat_signature
    mount = find_mount(shard, table='/proc/self/mounts')
    zfs = mount is not None and mount.filesystem == 'zfs'
    with shard.open('r+b', buffering=0) as handle:
        fd = handle.fileno()
        for attempt in range(1, 1025 if zfs else 2):
            assert os.pwrite(fd, raw[offset:offset + len(updated)], offset) == len(updated)
            owner = (cc.record_capture_source(census, model=source) if recording else
                     cc.CaptureSourceAuthentication(source, {'source_files': {shard.name: expected_sha256}},
                                                    {}, manifest_sha256=None))
            with owner.safe_open(safe_open, shard, framework='pt') as reader:
                assert reader.get_tensor('w')[7, 7].item() == 63.0
            before = os.fstat(fd)
            assert os.pwrite(fd, updated, offset) == len(updated)
            os.utime(fd, ns=(before.st_atime_ns, before.st_mtime_ns))
            after = shard.stat()
            if signature(before) == signature(after):
                break
            if not zfs:
                monkeypatch.setattr(cc, 'file_stat_signature', lambda observed: signature(
                    before if os.path.samestat(observed, before) else observed))
                break
            with pytest.raises(RuntimeError, match='source changed during consumption'):
                owner.close()
        else:
            pytest.fail('ZFS did not repeat the five-field stat signature')
    assert signature(after)[:4] == signature(before)[:4] and _digest(shard) != expected_sha256
    with pytest.raises(RuntimeError, match='content changed during consumption'):
        with owner.safe_open(safe_open, shard, framework='pt') as reader:
            getattr(reader, operation)(*args)
    with pytest.raises(RuntimeError, match='content changed during consumption'):
        owner.close()
    if zfs:
        print(f'{recording=} {operation=} {attempt=} identical_stat={signature(after)}')


@pytest.mark.parametrize(('inference', 'selection'), [(True, 2), (False, [2])])
def test_scalar_slice_verifies_64_mib_with_bounded_cpu_memory(tmp_path, monkeypatch, inference, selection):
    import tracemalloc
    from safetensors import safe_open

    # A sparse fixture keeps setup below the 8 MiB working-memory budget.
    size = 64 * 1024**2
    shard = tmp_path / 'model.safetensors'
    header = b'{"w":{"dtype":"F32","shape":[16777216],"data_offsets":[0,67108864]}}'
    header += b' ' * (-len(header) % 8)
    with shard.open('wb') as stream:
        stream.write(len(header).to_bytes(8, 'little') + header)
        stream.truncate(stream.tell() + size)
        stream.seek(8, os.SEEK_CUR)
        stream.write(b'\x00\x00\xd8\x41')  # 27.0 in little-endian FP32
    with shard.open('rb') as stream:
        identity = {'source_files': {shard.name: hashlib.file_digest(stream, 'sha256').hexdigest()},
                    'census_sha256': '0' * 64}
    payload_reads = []
    info, preadv = shard.stat(), os.preadv

    def read(fd, buffers, offset):
        count = preadv(fd, buffers, offset)
        if os.path.samestat(os.fstat(fd), info):
            payload_reads.append((offset, count))
        return count

    monkeypatch.setattr(os, 'preadv', read)
    with cc.CaptureSourceAuthentication(tmp_path, identity, {}, manifest_sha256=None) as owner:
        with owner.safe_open(safe_open, shard, framework='pt') as reader:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                        profile_memory=True) as profile:
                tracemalloc.start()
                try:
                    with torch.inference_mode(inference):
                        result = reader.get_slice('w')[selection]
                    _, python_peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
        receipt = owner.receipt()
    native_bytes = sum(max(0, event.self_cpu_memory_usage) for event in profile.events())
    assert result.item() == 27.0 and result.untyped_storage().nbytes() == 4
    assert receipt['payload_bytes_hashed'] == shard.stat().st_size
    assert receipt['payload_bytes_verified'] == shard.stat().st_size
    start = 8 + len(header)
    assert payload_reads == [(start + offset, 4 * 1024**2) for offset in range(0, size, 4 * 1024**2)]
    assert python_peak + native_bytes <= 8 * 1024**2
    print(f'{selection=} {inference=} {python_peak=} {native_bytes=} verified={size}')


def test_slice_matches_torch_for_byte_mask_bool_list_nested_list_and_empty_index(tmp_path):
    import tracemalloc
    from safetensors import safe_open
    from safetensors.torch import save_file

    weights = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5)
    shard = tmp_path / 'slices.safetensors'
    save_file({
        'w': weights,
        'empty': torch.empty((1, 0), dtype=torch.float32),
        'empty_mask': torch.empty((131072, 0), dtype=torch.float32),
    }, shard)
    identity = {'source_files': {shard.name: _digest(shard)}, 'census_sha256': '0' * 64}
    byte_vec = torch.tensor([2, 0, 3], dtype=torch.uint8)
    bool_vec = torch.tensor([True, False, True])
    cases = (
        torch.tensor(1, dtype=torch.uint8),
        torch.tensor(0, dtype=torch.uint8),
        torch.tensor(2, dtype=torch.uint8),
        byte_vec,
        (byte_vec, slice(None), 1),
        (bool_vec, torch.tensor(1)),
        (torch.tensor(1, dtype=torch.int32), torch.tensor([True, True, False, False])),
        (True, torch.tensor(-1, dtype=torch.int16)),
        [True, False, True],
        [[0, 2], [1, 2]],
        [[0, 1]] * 32,
        [],
        range(0),
        (slice(None), range(2, 2)),
        [0.0, 2.0],
        [1, 2.0],
        [1.99999999],
        [-1.99999999],
        [0, 1.99999999],
        ((1.99999999, 0),),
        torch.tensor([1, 2], dtype=torch.int16).numpy(),
        torch.tensor([1, 0, 1], dtype=torch.uint8).numpy(),
        list(torch.tensor([2, 0, 1], dtype=torch.uint8).numpy()),
    )
    with cc.CaptureSourceAuthentication(tmp_path, identity, {}, manifest_sha256=None) as owner:
        with owner.safe_open(safe_open, shard, framework='pt') as reader:
            for inference in (False, True):
                with torch.inference_mode(inference):
                    for index in cases:
                        assert torch.equal(reader.get_slice('w')[index], weights[index])
            idx = torch.zeros(131072, dtype=torch.long)
            mask = torch.ones(131072, dtype=torch.bool)
            byte_mask = torch.full((131072,), 2, dtype=torch.uint8)
            for tensor_name, selection in (('empty', idx), ('empty_mask', mask), ('empty_mask', byte_mask)):
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                            profile_memory=True) as profile:
                    tracemalloc.start()
                    try:
                        empty_out = reader.get_slice(tensor_name)[selection]
                        _, py_peak = tracemalloc.get_traced_memory()
                    finally:
                        tracemalloc.stop()
                native_bytes = sum(max(0, e.self_cpu_memory_usage) for e in profile.events())
                assert list(empty_out.shape) == [131072, 0]
                assert py_peak + native_bytes <= 64 * 1024
    for bad_index, exc_type in (
        (torch.tensor([1], dtype=torch.long), IndexError),
        ((bool_vec, torch.tensor(9)), IndexError),
        ([[0, 1]] * 31, IndexError),
        (torch.tensor([1, 0, 1], dtype=torch.int8), IndexError),
        (torch.tensor([1, 1, 1], dtype=torch.int8), IndexError),
        ((False, bool_vec), IndexError),
        (torch.tensor([0, 2], dtype=torch.int64).numpy()[::-1], ValueError),
    ):
        bad_owner = cc.CaptureSourceAuthentication(tmp_path, identity, {}, manifest_sha256=None)
        target = 'empty' if torch.is_tensor(bad_index) and bad_index.dtype == torch.long else 'w'
        with pytest.raises(exc_type):
            with bad_owner.safe_open(safe_open, shard, framework='pt') as reader:
                reader.get_slice(target)[bad_index]
        with pytest.raises(RuntimeError, match='verification failed'):
            bad_owner.close()


@pytest.mark.parametrize('operation', ['get_shape', 'get_dtype'])
def test_open_slice_checks_header_after_another_lease_proves_it(tmp_path, monkeypatch, operation):
    from safetensors import safe_open

    source, census = _source(tmp_path)
    shard = source / 'model-00001.safetensors'
    owner = cc.record_capture_source(census, model=source)
    read = os.pread

    def alternate_header(fd, size, offset):
        raw = read(fd, size, offset)
        return raw.replace(b'"F32"', b'"I32"') if offset == 8 else raw

    with monkeypatch.context() as scope:
        scope.setattr(os, 'pread', alternate_header)
        first = owner.safe_open(safe_open, shard, framework='pt')
    with pytest.raises(RuntimeError, match='content changed during consumption'):
        with owner, first as reader:
            slab = reader.get_slice('w')
            with owner.safe_open(safe_open, shard, framework='pt') as second:
                assert second.get_tensor('w')[7, 7].item() == 63.0
            getattr(slab, operation)()
    print(f'{operation=} refused older header after second lease verified content')


def test_returned_cpu_storage_outlives_the_source(tmp_path):
    from safetensors import safe_open
    source, census = _source(tmp_path)
    shard = source / 'model-00001.safetensors'
    expected = torch.arange(64).float().reshape(8, 8)
    with cc.record_capture_source(census, model=source) as owner:
        with owner.safe_open(safe_open, shard, framework='pt') as reader:
            weights = reader.get_tensor('w')
        row, = owner.receipt()['verified_files']
    with shard.open('r+b') as stream:
        stream.seek(-expected.element_size() * expected.numel(), os.SEEK_END)
        stream.write(bytes(expected.element_size() * expected.numel()))
    assert torch.equal(weights, expected)
    assert row['bytes_verified'] == shard.stat().st_size


def test_a_census_producer_digest_refuses_before_the_first_tensor(tmp_path):
    source, census = _source(tmp_path, producer={'files': {'model-00001.safetensors': '0' * 64}})
    shard = source / 'model-00001.safetensors'
    reads = []

    class _Handle:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def get_tensor(self, name):
            reads.append(name)
            return torch.zeros(1)

    with pytest.raises(RuntimeError, match='differs from census producer'):
        with cc.record_capture_source(census, model=source) as owner:
            with owner.safe_open(lambda path, **_kw: _Handle(), shard) as handle:
                handle.get_tensor('w')
    assert reads == []  # refused before the read, not after it


def test_a_matching_census_producer_digest_is_recorded_as_verified(tmp_path):
    from safetensors import safe_open
    source, census = _source(tmp_path)
    digest = _digest(source / 'model-00001.safetensors')
    census.write_text(json.dumps(dict(model=str(source), expert_projection={'producer': {
        'source': {'files': {'model-00001.safetensors': digest}}}})))
    with cc.record_capture_source(census, model=source) as owner:
        with owner.safe_open(safe_open, source / 'model-00001.safetensors', framework='pt') as handle:
            handle.get_tensor('w')
        assert owner.receipt()['producer_verified'] == ['model-00001.safetensors']


def test_the_sealed_identity_is_the_full_capture_identity(capture):
    """Traversal identity plus the recorded roster is what full hashing seals."""
    _root, path, census, identity, *_rest = capture
    with cc.record_capture_source(path, model=census['model']) as owner:
        traversal = cc.capture_identity(path, calibration={'fit_ids_sha256': 'draw'},
            max_act_rows=2, model_load_contract=identity['model_load_contract'],
            attention_implementation='eager', source_authentication=owner)
        assert 'source_files' not in traversal
        assert owner.receipt()['verified_files'] == []  # the identity read nothing
        owner.authenticate_complete_source()
        assert cc.bind_capture_source(traversal, owner.recorded_source_files()) == identity
    with pytest.raises(RuntimeError, match='already binds'):
        cc.bind_capture_source(identity, identity['source_files'])


def test_a_source_file_added_during_the_capture_refuses_its_seal(tmp_path):
    source, census = _source(tmp_path)
    with cc.record_capture_source(census, model=source) as owner:
        owner.authenticate_complete_source()
        (source / 'tokenizer.json').write_text('{}')
        with pytest.raises(RuntimeError, match='roster changed during the capture'):
            owner.recorded_source_files()


def test_a_capture_reads_the_source_its_census_names(tmp_path):
    source, census = _source(tmp_path)
    other = tmp_path / 'other'
    other.mkdir()
    with pytest.raises(RuntimeError, match='the source its census names'):
        cc.record_capture_source(census, model=other)


def test_retained_pages_go_after_the_last_consumer(tmp_path, monkeypatch):
    """The payload hash keeps a file's pages; the traversal releases them later."""
    from safetensors import safe_open
    source, census = _source(tmp_path)
    advised = []
    original = os.posix_fadvise

    def spy(fd, offset, length, advice):
        advised.append((fd, offset, length, advice))
        return original(fd, offset, length, advice)
    monkeypatch.setattr(os, 'posix_fadvise', spy)
    first, second = source / 'model-00001.safetensors', source / 'model-00002.safetensors'
    with cc.record_capture_source(census, model=source, release_read_pages=True) as owner:
        for shard, key in ((first, 'w'), (second, 'v')):
            with owner.safe_open(safe_open, shard, framework='pt') as handle:
                handle.get_tensor(key)
        assert advised == []  # the hash dropped nothing the reads needed
        assert owner.release_retained_pages(keep=[second]) == (first.name,)
        fd = owner._files[first.name]['fd']
        assert advised == [(fd, 0, 0, os.POSIX_FADV_DONTNEED)]
        assert owner.release_retained_pages(keep=[second]) == ()
        assert owner.release_retained_pages() == (second.name,)
        owner.authenticate_complete_source()  # config.json: nobody reads it
        config_fd = owner._files['config.json']['fd']
        assert owner.receipt()['released_files'] == [first.name, second.name]
        advised.clear()
    # Nothing the owner retained outlives it.
    assert advised == [(config_fd, 0, 0, os.POSIX_FADV_DONTNEED)]
    # A capture without the bounded page policy leaves page cache alone.
    advised.clear()
    with cc.record_capture_source(census, model=source) as owner:
        with owner.safe_open(safe_open, first, framework='pt') as handle:
            handle.get_tensor('w')
        assert owner.release_retained_pages() == ()
    assert advised == []


# -- the capture chain ------------------------------------------------------------

@pytest.mark.parametrize('alias, definition', [
    ('fragment_path', 'capture_fragment_path'),
    ('generation_directory', 'capture_generation_directory'),
    ('owner_status_path', 'capture_owner_status_path'),
    ('_seal', '_seal_capture_document'),
    ('_read_sealed', '_read_capture_document'),
    ('prepare', 'prepare_capture_chain'),
])
def test_capture_chain_preserves_domain_qualified_definitions_and_aliases(alias, definition):
    from prismaquant import capture_layer_chain as chain
    owner = getattr(chain, definition)
    assert getattr(chain, alias) is owner
    assert owner.__name__ == definition


def _witness(layers, total, *, head_shape=(4,)):
    """A valid selected witness over a two-record head and one record per layer."""
    from prismaquant.streaming_model import (
        _SELECTED_INITIALIZATION_SCHEMA, _initialization_digest,
        validate_streaming_selected_initialization_witness,
    )

    state = {"model.embed.weight": {"shape": list(head_shape), "dtype": "torch.bfloat16",
                                    "kind": "checkpoint"},
             "model.norm.weight": {"shape": [4], "dtype": "torch.bfloat16", "kind": "checkpoint"}}
    for layer in layers:
        state[f"model.layers.{layer}.w"] = {"shape": [4, 4], "dtype": "torch.bfloat16",
                                            "kind": "checkpoint"}
    return validate_streaming_selected_initialization_witness({
        "schema": _SELECTED_INITIALIZATION_SCHEMA, "scope": "streamed_text_source_selected",
        "status": "completed", "model_class": "fixture.LM",
        # The capture contract binds the witness to the running transformers.
        "transformers_version": importlib.metadata.version("transformers"),
        "dtype": "torch.bfloat16", "layers_prefix": "model.layers.", "total_model_layers": total,
        "observed_layers": sorted(layers), "head_state_names": sorted(
            ["model.embed.weight", "model.norm.weight"]),
        "state": state, "persistent_tensors": len(state), "derived_buffers": 0,
        "state_sha256": _initialization_digest(state), "source_map_sha256": "0" * 64})


def _boundary_policy(path):
    from prismaquant.streamed_boundary_artifacts import LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA

    return {"schema": LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA, "capture_order": "layer_major",
            "directory": str(path), "max_resident_bytes": 1 << 20,
            "max_auxiliary_bytes": 1 << 20, "max_artifact_bytes": 1 << 24, "prefetch_batches": 1}


class _Chain:
    """A two-layer capture over the ``capture`` fixture's units: ``a`` in layer 0, ``b`` in 1."""

    UNITS = {(0, 1): ["a"], (1, 2): ["b"]}

    def __init__(self, tmp_path):
        from prismaquant.streaming_model import merge_selected_initialization_witnesses

        self.n_batches = 2
        self.source = tmp_path / "source"
        self.source.mkdir()
        (self.source / "config.json").write_text("{}")
        (self.source / "model.safetensors").write_bytes(b"capture chain source fixture")
        self.witnesses = {(0, 1): _witness([0], 2), (1, 2): _witness([1], 2)}
        contract = merge_selected_initialization_witnesses(self.witnesses.values())
        runtime = dict(torch=torch.__version__, cuda=torch.version.cuda,
                       transformers=importlib.metadata.version("transformers"))
        census = dict(model=str(self.source), counts={"a": 5, "b": 7},
                      max_abs={"a": 4.0, "b": 8.0}, unit_shapes={"a": [3, 2], "b": [3, 2]},
                      layer_stride=1, anchor_groups={"u:a": ["a"], "u:b": ["b"]},
                      model_load_contract=contract, attention_implementation="eager",
                      capture_runtime=runtime)
        self.census = tmp_path / "census.json"
        self.census.write_text(json.dumps(census))
        self.counts, self.maxima = census["counts"], census["max_abs"]
        self.acts = {"a": torch.tensor([[1., 2.], [3., 4.]]), "b": torch.ones(2, 2)}
        self.hessians = {"a": torch.eye(2) * 13, "b": torch.eye(2) * 25}
        self.contract = contract
        self.root = tmp_path / "capture"
        self.boundaries = tmp_path / "boundaries"
        generator = torch.Generator().manual_seed(1885)
        self.hidden = [torch.randn(1, 3, 4, generator=generator).to(torch.bfloat16)
                       for _ in range(self.n_batches)]
        self.prepare()

    def prepare(self):
        # The prep seals the traversal identity and reads no payload (PQ #1896).
        with cc.record_capture_source(self.census, model=self.source) as source:
            self.prep = chain.prepare(self.root, census_path=self.census, ranges=[(0, 1), (1, 2)],
                n_batches=self.n_batches, boundary_storage=_boundary_policy(self.boundaries),
                identity=lambda: self.identity(source))["document"]
        return self.prep

    def identity(self, source_authentication=None):
        return cc.capture_identity(self.census, calibration={"fit_ids_sha256": "draw"},
            max_act_rows=2, model_load_contract=self.contract, attention_implementation="eager",
            source_authentication=source_authentication)

    def quantum(self, layers):
        owner = chain.authenticate_quantum_source(self.root, census_path=self.census,
                                                  model=self.source)
        with owner:
            quantum = chain.ChainQuantum(self.root, layers, num_layers=2,
                                         source_authentication=owner)
            identity = self.identity(owner)
            identity = quantum.require_identity(identity, n_batches=self.n_batches)
            writer = cc.CaptureWriter(self.root, census_path=self.census, identity=identity)
            units = self.UNITS[layers]
            with quantum.owner():
                frontier = quantum.frontier()
                if frontier is not None:
                    list(frontier.hidden_batches())
                consume = quantum.boundary_consumer()
                for index, hidden in enumerate(self.hidden if consume is not None else ()):
                    consume(index, hidden)
                writer.write(acts={u: self.acts[u] for u in units},
                             hessians={u: self.hessians[u] for u in units},
                             counts={u: self.counts[u] for u in units},
                             maxima={u: self.maxima[u] for u in units})
                return quantum.complete(witness=self.witnesses[layers],
                                        verified=writer.verify_entries(units))

    def reseal(self, path, field, change):
        document = json.loads(Path(path).read_text())
        change(document)
        body = {key: value for key, value in document.items() if key != field}
        document[field] = chain.canonical_json_sha256(body, where="fixture")
        Path(path).write_text(json.dumps(document))


def test_a_capture_chain_prep_reads_no_source_payload(tmp_path, monkeypatch):
    hashed = []
    original = cc.sha256

    def spy(path, **kwargs):
        hashed.append(Path(path).name)
        return original(path, **kwargs)
    monkeypatch.setattr(cc, 'sha256', spy)
    fixture = _Chain(tmp_path)
    assert hashed == []
    assert 'source_files' not in fixture.prep['identity']


def test_a_v1_capture_chain_prep_is_refused(tmp_path):
    from prismaquant import capture_layer_chain as chain
    fixture = _Chain(tmp_path)
    fixture.reseal(chain.prep_path(fixture.root), 'prep_sha256',
                   lambda document: document.update(schema='prismaquant.capture_layer_chain.prep.v1'))
    with pytest.raises(chain.CaptureChainRefused, match='not a prismaquant.capture_layer_chain.prep.v2'):
        chain.read_prep(fixture.root)


def test_the_join_refuses_quanta_that_read_different_source_bytes(tmp_path):
    from prismaquant import capture_layer_chain as chain
    fixture = _Chain(tmp_path)
    fixture.quantum((0, 1))
    fixture.quantum((1, 2))

    def recorded(digest):
        def change(document):
            document['source_authentication']['verified_files'] = [
                {'name': 'model.safetensors', 'sha256': digest, 'payload_reads': 1}]
        return change
    fixture.reseal(chain.fragment_path(fixture.root, 0, 1), 'fragment_sha256', recorded('a' * 64))
    fixture.reseal(chain.fragment_path(fixture.root, 1, 2), 'fragment_sha256', recorded('b' * 64))
    with pytest.raises(chain.CaptureChainRefused, match='read different source bytes'):
        chain.join(fixture.root, census_path=fixture.census)
    assert not (fixture.root / 'capture_manifest.json').exists()


def test_the_join_binds_what_the_quanta_recorded_without_reading_it(tmp_path, monkeypatch):
    from prismaquant import capture_layer_chain as chain
    fixture = _Chain(tmp_path)
    fixture.quantum((0, 1))
    fixture.quantum((1, 2))
    shard = fixture.source / 'model.safetensors'

    def recorded(document):
        document['source_authentication']['verified_files'] = [
            {'name': shard.name, 'sha256': _digest(shard), 'payload_reads': 1}]
    fixture.reseal(chain.fragment_path(fixture.root, 0, 1), 'fragment_sha256', recorded)
    hashed = []
    original = cc.sha256

    def spy(path, **kwargs):
        hashed.append(Path(path).name)
        return original(path, **kwargs)
    monkeypatch.setattr(cc, 'sha256', spy)
    record = chain.join(fixture.root, census_path=fixture.census)
    assert shard.name not in hashed and 'config.json' in hashed
    assert record['source_authentication']['schema'] == cc.RECORDING_RECEIPT_SCHEMA
    rows = {row['name']: row for row in record['source_authentication']['verified_files']}
    assert rows[shard.name]['sha256_source'] == 'recorded_by_capture_reader'
    published = json.loads(Path(record['manifest']['path']).read_text())
    assert published['identity']['source_files'] == {
        name: _digest(fixture.source / name) for name in ('config.json', shard.name)}


# -- the output side ------------------------------------------------------------

def _entry_reads(monkeypatch, root):
    """Every whole-file hash or ``torch.load`` of a file under ``root``."""
    reads = []
    original_hash, original_load = cc.sha256, torch.load
    root = Path(root).resolve()

    def hash_spy(path, **kwargs):
        if root in Path(path).resolve().parents:
            reads.append(('sha256', Path(path).name))
        return original_hash(path, **kwargs)

    def load_spy(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and root in Path(path).resolve().parents:
            reads.append(('load', Path(path).name))
        return original_load(path, *args, **kwargs)
    monkeypatch.setattr(cc, 'sha256', hash_spy)
    monkeypatch.setattr(torch, 'load', load_spy)
    return reads


def test_the_capture_writer_hashes_each_entry_as_it_writes_it(capture, tmp_path, monkeypatch):
    _root, path, census, identity, acts, hessians, monolith = capture
    root = tmp_path / 'written'
    reads = _entry_reads(monkeypatch, root)
    writer = cc.CaptureWriter(root, census_path=path, identity=identity)
    writer.write(acts=acts, hessians=hessians, counts=census['counts'], maxima=census['max_abs'])
    record = writer.finish(model_load_contract=identity['model_load_contract'])
    assert reads == []
    published = json.loads(Path(record['path']).read_text())
    assert published == json.loads(Path(monolith['path']).read_text())
    for name, entry in published['entries'].items():
        assert entry['sha256'] == _digest(root / entry['path'])
    assert record['sha256'] == _digest(record['path'])


def test_publish_capture_never_reads_back_an_entry_it_wrote(capture, tmp_path, monkeypatch):
    _root, path, census, identity, acts, hessians, monolith = capture
    root = tmp_path / 'published'
    reads = _entry_reads(monkeypatch, root)
    record = cc.publish_capture(root, census_path=path, identity=identity, acts=acts,
                                hessians=hessians, counts=census['counts'], maxima=census['max_abs'])
    assert reads == []
    assert Path(record['path']).read_bytes() == Path(monolith['path']).read_bytes()
    assert record['sha256'] == _digest(record['path'])


def test_the_seal_refuses_an_entry_changed_after_its_writer_hashed_it(capture, tmp_path):
    _root, path, census, identity, acts, hessians, _monolith = capture
    root = tmp_path / 'written'
    writer = cc.CaptureWriter(root, census_path=path, identity=identity)
    writer.write(acts=acts, hessians=hessians, counts=census['counts'], maxima=census['max_abs'])
    entry = root / 'inputs' / 'a.pt'
    observed = entry.stat()
    os.utime(entry, ns=(observed.st_atime_ns, observed.st_mtime_ns + 1_000_000_000))
    with pytest.raises(RuntimeError, match='changed since its writer'):
        writer.finish(model_load_contract=identity['model_load_contract'])
    assert not (root / 'capture_manifest.json').exists()


def test_a_traversal_identity_seals_only_with_its_recorded_source(capture, tmp_path):
    _root, path, census, identity, acts, hessians, monolith = capture
    traversal = {key: value for key, value in identity.items() if key != 'source_files'}
    root = tmp_path / 'traversal'
    writer = cc.CaptureWriter(root, census_path=path, identity=traversal)
    writer.write(acts=acts, hessians=hessians, counts=census['counts'], maxima=census['max_abs'])
    with pytest.raises(RuntimeError, match='binds no source files'):
        writer.finish(model_load_contract=identity['model_load_contract'])
    record = writer.finish(model_load_contract=identity['model_load_contract'],
                           source_files=identity['source_files'])
    assert Path(record['path']).read_bytes() == Path(monolith['path']).read_bytes()
    # Downstream readers verify against the sealed manifest, as before.
    cc.require_capture_contract(record['path'], record['sha256'])
    values, _ = cc.prefetch_capture(record['path'], expected_identity=identity, census=census,
                                    names=['a'], device='cpu', expected_sha256=record['sha256'])
    assert torch.equal(values[0]['a'], acts['a'])


# -- admission ------------------------------------------------------------------

def test_the_retained_window_follows_shards_that_interleave_layers():
    """A file read by layers 0 and 3 is held from layer 0 until layer 3 is read.

    GLM-5.3-Flash's shards interleave this way (one is read by layers 4 and
    40), so a window of consecutive layers under-counts what the owner holds.
    """
    from prismaquant.autoscale import retained_source_page_bytes
    layer_files = {0: {'x'}, 1: {'b'}, 2: {'c'}, 3: {'x'}}
    size = {'x': 1000, 'b': 1, 'c': 10}
    # One slot: layer 2 runs holding c and x, which layer 3 still reads. The
    # largest single layer is only x (1000).
    assert retained_source_page_bytes(layer_files, size, 1) == 1010
    # Two slots: layer 1 runs with layer 2 read ahead, holding b, c and x. Two
    # consecutive layers' files are at most x + c (1010).
    assert retained_source_page_bytes(layer_files, size, 2) == 1011
    # Without the bounded policy nothing goes before the owner closes.
    assert retained_source_page_bytes(layer_files, size, 1, released=False) == 1011


def _three_layer_config(glm5):
    """A three-layer GLM checkpoint with KDA and DSA/MLA layers."""
    text = glm5.Glm5NextTextConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=0,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=0,
        v_head_dim=16,
        mla_use_nope=True,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=1,
        layer_types=["linear_attention", "deepseek_sparse_attention", "linear_attention"],
        mlp_layer_types=["dense", "sparse", "sparse"],
        indexer_types=["full", "full", "full"],
        index_head_dim=16,
        index_n_heads=2,
        index_topk=8,
        index_kpool=2,
        index_kpool_compress=True,
        linear_attn_config={
            "num_heads": 4,
            "head_dim": 16,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
        },
        mhc=True,
        hc_mult=4,
        hc_sinkhorn_iters=4,
        hc_eps=1e-6,
        num_nextn_predict_layers=0,
        pad_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
        rms_norm_eps=1e-5,
        dtype=torch.float32,
    )
    vision = glm5.Glm5NextVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        projection_intermediate_size=64,
        out_hidden_size=256,
        depth=1,
        num_heads=2,
        patch_size=14,
        spatial_merge_size=2,
        temporal_patch_size=2,
    )
    return glm5.Glm5NextConfig(
        text_config=text,
        vision_config=vision,
        dtype=torch.float32,
    )


def _build_model(glm5, config):
    from prismaquant import genuine_weight_initialization

    with genuine_weight_initialization():
        model = glm5.Glm5NextForConditionalGeneration(config)
    model = model.to(torch.float32).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    # `_init_weights` leaves several mHC / KDA parameters at a constant;
    # a degenerate (all-zero or all-equal) tensor would make a wrong wiring
    # agree with a right one by accident.
    for name, parameter in model.named_parameters():
        if name.endswith((".fn", ".base", ".scale", ".dt_bias", ".A_log")):
            parameter.copy_(torch.randn_like(parameter) * 0.05)
    unset = [
        name
        for name, tensor in (
            list(model.named_parameters()) + list(model.named_buffers())
        )
        if tensor is not None and not torch.isfinite(tensor).all()
    ]
    assert not unset, (
        "the reference model was built with non-finite tensors, so both "
        "sides of the parity comparison are garbage and the divergence "
        "below would read `nan` rather than localize a wiring defect; "
        f"offending tensors: {unset[:8]}"
    )
    return model


def _original_layout_tensors(model):
    # Exercise the same unpacked/legacy-name checkpoint bridge as the real
    # source, including expert fusion, KDA convolution and mHC renames.
    tensors = {}
    for name, value in model.state_dict().items():
        if name.endswith('.mlp.experts.gate_up_proj'):
            prefix = name.removesuffix('gate_up_proj')
            for expert, slab in enumerate(value):
                gate, up = slab.chunk(2, dim=0)
                tensors[f'{prefix}{expert}.gate_proj.weight'] = gate.clone().contiguous()
                tensors[f'{prefix}{expert}.up_proj.weight'] = up.clone().contiguous()
        elif name.endswith('.mlp.experts.down_proj'):
            prefix = name.removesuffix('down_proj')
            for expert, slab in enumerate(value):
                tensors[f'{prefix}{expert}.down_proj.weight'] = slab.clone().contiguous()
        elif name.endswith('.self_attn.conv1d.weight'):
            prefix = name.removesuffix('conv1d.weight')
            for label, slab in zip(('q', 'k', 'v'), value.chunk(3, dim=0)):
                tensors[f'{prefix}{label}_conv1d.weight'] = slab.clone().contiguous()
        else:
            key = name.replace('.self_attn.forget_gate.', '.self_attn.')
            key = key.replace('.attn_hc.', '.hc_attn_').replace('.ffn_hc.', '.hc_ffn_')
            tensors[key] = value.clone().contiguous()
    return tensors


_LAYER = re.compile(r"\.layers\.(\d+)\.")


def _write_sharded_checkpoint(model, source):
    from safetensors.torch import save_file

    model.config.dtype = model.dtype
    model.config.architectures = [type(model).__name__]
    model.config.save_pretrained(source)
    model.generation_config.save_pretrained(source)
    tensors = _original_layout_tensors(model)
    shards = {}
    for name, value in tensors.items():
        match = _LAYER.search(name)
        shard = ("model-visual.safetensors" if "visual" in name else
                 "model-head.safetensors" if match is None else
                 f"model-layer-{int(match[1]):03d}.safetensors")
        shards.setdefault(shard, {})[name] = value
    weight_map = {}
    for shard, part in shards.items():
        save_file(part, str(source / shard), metadata={"format": "pt"})
        weight_map.update({name: shard for name in part})
    total = sum(value.numel() * value.element_size() for value in tensors.values())
    (source / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
    return sorted(shards)


@pytest.fixture(scope='module')
def glm_checkpoint(tmp_path_factory):
    glm5 = pytest.importorskip('transformers.models.glm5_next',
                              reason='glm5_next requires transformers >= 5.16')
    source = tmp_path_factory.mktemp('capture-glm-source')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1896)
        model = _build_model(glm5, _three_layer_config(glm5)).to(torch.bfloat16)
    _write_sharded_checkpoint(model, source)
    return source


def test_admission_reports_the_retained_window_outside_the_plan(glm_checkpoint):
    """Retained pages are clean page cache: reported, never charged (PQ #1896).

    The guard's committed reading omits them and the kernel reclaims them
    before it refuses an allocation, so they are not in ``memory_bytes`` or
    any phase; what they decide is whether the source is read once.
    """
    from prismaquant.autoscale import (retained_source_page_bytes,
                                       streamed_calibration_resources)
    source = glm_checkpoint
    common = dict(unit_shapes={}, counts={}, nsamples=2, seqlen=257, max_act_rows=7,
                  prefetch_workers=1, headroom_gb=0)
    for policy, released in (('legacy', False), ('shared-inputs-bounded-v1', True)):
        for slots in (2, 3):
            plain = streamed_calibration_resources(source, cache_slots=slots,
                                                   capture_policy=policy, **common)
            plan = streamed_calibration_resources(source, cache_slots=slots,
                capture_policy=policy, source_recording=True, **common)
            assert 'source_retained_page_bytes' not in plain
            layer_files = {int(k): set(v) for k, v in plan['body_source_shards'].items()}
            sizes = {name: (source / name).stat().st_size
                     for files in layer_files.values() for name in files}
            assert plan['source_retained_page_bytes'] == retained_source_page_bytes(
                layer_files, sizes, slots, released=released) > 0
            assert plan['memory_bytes'] == plain['memory_bytes']
            for phase in (plan.get('phases') or {}).values():
                assert 'source_retained_page_bytes' not in phase
            assert 'source_retained_page_bytes' not in (plan.get('terms') or {})


# -- the streamed capture, end to end -------------------------------------------

def _glm_conv_kernel_is_cuda_only():
    """Whether transformers bound GLM's ``causal_conv1d_fn`` to the CUDA-only package.

    ``use_kernel_func_from_hub_with_fallback`` chooses once, when
    ``modeling_glm5_next`` is imported: the ``causal_conv1d`` package's
    ``causal_conv1d_fn`` when the package imports and resolves it, otherwise
    the torch path. The package rejects CPU tensors, whatever
    ``torch.cuda.is_available`` says later (PQ #1939). This mirrors that
    choice; a spec lookup would not, because a package whose extension fails
    to import still has a spec, and transformers falls back to torch for it.
    """
    try:
        getattr(importlib.import_module('causal_conv1d'), 'causal_conv1d_fn')
    except Exception:
        return False
    return True


@pytest.mark.parametrize('policy', ['legacy', 'shared-inputs-bounded-v1'])
def test_a_streamed_capture_reads_each_source_file_once(tmp_path, monkeypatch, request, policy):
    """The capture with the model on CPU.

    It runs where GLM's convolution takes CPU tensors: a worker whose
    transformers bound the torch path. A GB10 worker binds the CUDA-only
    package, so there this case skips and the CUDA case below runs instead.
    """
    if _glm_conv_kernel_is_cuda_only():
        pytest.skip('transformers bound GLM causal_conv1d_fn to the CUDA-only causal_conv1d '
                    'package at import; this CPU case runs on CPU-only workers (PQ #1939)')
    _reads_each_source_file_once(tmp_path, monkeypatch, request, policy, device='cpu')


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA; certifies nothing when skipped')
@pytest.mark.parametrize('policy', ['legacy', 'shared-inputs-bounded-v1'])
def test_a_streamed_capture_reads_each_source_file_once_on_cuda(tmp_path, monkeypatch, request, policy):
    """The capture with the model on CUDA, the device a GB10 capture uses.

    A bounded CUDA capture needs its release policy before the process starts,
    so that case runs in a child pytest (#1096); the spies below run in it.
    """
    from prismaquant.autoscale import BOUNDED_CAPTURE_ENV

    if policy == 'shared-inputs-bounded-v1' and any(
            os.environ.get(name) != value for name, value in BOUNDED_CAPTURE_ENV.items()):
        _run_in_bounded_capture_child(request, tmp_path)
        return
    _reads_each_source_file_once(tmp_path, monkeypatch, request, policy, device='cuda')


def _run_in_bounded_capture_child(request, tmp_path):
    """Run this test's node id in a child pytest that starts with the policy.

    Reports the child's outcome as this test's: a failure carries the child's
    output, a skip its reason. The child inherits the parent's per-test bound
    the way an ``own_process`` module's child does.
    """
    from conftest import _own_process_bound_args
    from prismaquant.autoscale import BOUNDED_CAPTURE_ENV
    config = request.config
    env = {name: value for name, value in os.environ.items()
           if not name.startswith('PYTEST_XDIST_')
           and name not in ('PYTEST_ADDOPTS', 'PYTEST_CURRENT_TEST')}
    env.update(BOUNDED_CAPTURE_ENV)
    junit = tmp_path/'bounded-child.junit.xml'
    argv = [sys.executable, '-m', 'pytest', '-q', '--no-header', '-p', 'no:cacheprovider',
            '--rootdir', str(config.rootpath), '--basetemp', str(tmp_path/'bounded-child'),
            '--junitxml', str(junit)]
    if config.inipath is not None:
        argv += ['-c', str(config.inipath)]
    argv += [*_own_process_bound_args(config), request.node.nodeid]
    completed = subprocess.run(argv, cwd=str(config.rootpath), env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    output = completed.stdout[-20000:]
    cases = (ElementTree.parse(junit).getroot().iter('testcase') if junit.exists() else ())
    case = next(iter(cases), None)
    if case is not None and completed.returncode == 0:
        skipped = case.find('skipped')
        if skipped is not None:
            pytest.skip(skipped.get('message') or 'skipped in the bounded-capture child')
        return
    pytest.fail(f'bounded-capture child pytest exited {completed.returncode}:\n{output}',
                pytrace=False)


def _reads_each_source_file_once(tmp_path, monkeypatch, request, policy, *, device):
    """The monolith authenticates each file once through its held descriptor.

    The census pass runs first, unobserved. During the capture every whole-file
    hash of the source is recorded with the descriptor it read through, and
    every tensor payload read through the owner with its file. Each roster file
    is hashed once for initial authentication, plus one check at exit per
    mutable tensor lease. Files with no tensor lease get one pass.
    """
    from prismaquant import tessera_campaign as campaign
    # Controlled legacy-mechanism fixture, not a qualified immutable provider.
    # The independent automatic-admission matrix exercises the real refusal.
    monkeypatch.setattr(cc, 'require_automatic_capture_source_recording', lambda: None)
    from projection_producer_fixture import require_projection_producer
    require_projection_producer(monkeypatch)
    monkeypatch.setenv('PRISMAQUANT_TMPDIR', str(tmp_path / 'staging'))
    if device == 'cpu':
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    source = request.getfixturevalue('glm_checkpoint')
    tokens = [torch.arange(257).remainder(126).add(2).reshape(1, -1),
              torch.arange(257).flip(0).remainder(126).add(2).reshape(1, -1)]
    monkeypatch.setattr(campaign, '_calibration_tokens', lambda *_: (tokens, 'tiny GLM frozen draw'))
    census = tmp_path / 'census.json'
    common = ['--model', str(source), '--out', str(tmp_path / 'unused.pkl'),
              '--menu-mode', 'research', '--nsamples', '2', '--seqlen', '257',
              '--max-act-rows', '7', '--attention-implementation', 'eager', '--streaming',
              '--streaming-cache-headroom-gb', '0']
    assert campaign.main([*common, '--cache-dir', str(tmp_path / 'census-cache'),
                          '--census-out', str(census)]) == 0
    hashed, payload = [], []
    original_hash, original_payload = cc.sha256, cc._CaptureSourceSafeOpen._payload

    def hash_spy(path, **kwargs):
        if Path(path).resolve().parent == source.resolve():
            hashed.append((Path(path).name, kwargs.get('file_descriptor') is not None))
        return original_hash(path, **kwargs)

    def payload_spy(self, **kwargs):
        payload.append(self.name)
        return original_payload(self, **kwargs)

    monkeypatch.setattr(cc, 'sha256', hash_spy)
    monkeypatch.setattr(cc._CaptureSourceSafeOpen, '_payload', payload_spy)
    out, cache_dir = tmp_path / 'capture', tmp_path / 'capture-cache'
    argv = [*common, '--calibration-census', str(census), '--cache-dir', str(cache_dir),
            '--capture-calibration-out', str(out)]
    if policy != 'legacy':
        argv += ['--streaming-capture-policy', policy]
    assert campaign.main(argv) == 0
    roster = {path.name for path in cc.capture_source_files(source)}
    assert Counter(name for name, _fd in hashed) == Counter(roster)
    assert all(through_descriptor for _name, through_descriptor in hashed)
    read = set(payload)
    assert {'model-head.safetensors', *(f'model-layer-{i:03d}.safetensors' for i in range(3))} <= read
    assert 'model-visual.safetensors' not in read  # sealed by hash, never read
    manifest = json.loads((out / 'capture_manifest.json').read_text())
    assert manifest['identity']['source_files'] == {name: _digest(source / name) for name in roster}
    receipt = json.loads((cache_dir / 'capture-source-authentication.json').read_text())
    assert receipt['schema'] == cc.RECORDING_RECEIPT_SCHEMA
    assert {row['name'] for row in receipt['verified_files']} >= roster
    if policy == 'shared-inputs-bounded-v1':
        # Each file the forward read was released after its last layer.
        assert {name for name in read if name.endswith('.safetensors')} <= set(receipt['released_files'])


@pytest.mark.parametrize('recording', [False, True], ids=['sealed', 'recording'])
def test_failed_custom_lease_blocks_receipt_and_preserves_body(tmp_path, monkeypatch, recording):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    source, census = _source(tmp_path)
    shard = source / 'model-00001.safetensors'
    owner = (cc.record_capture_source(census, model=source) if recording else
             cc.CaptureSourceAuthentication(source, {'source_files': {shard.name: _digest(shard)}},
                                           {}, manifest_sha256=None))
    checking, resume = Event(), Event()
    original = cc.sha256
    checks = []

    def pause_exit(path, **kwargs):
        checks.append(path)
        if len(checks) == 2:
            checking.set()
            assert resume.wait(timeout=10)
            raise OSError('exit verification stopped')
        return original(path, **kwargs)

    class Reader:
        def __init__(self, fd, **_kwargs):
            self.fd = fd

        def __enter__(self):
            return self

        def get_tensor(self, _name):
            return os.pread(self.fd, 1, 0)

        def __exit__(self, *args):
            raise OSError('reader cleanup stopped')

    class BodyError(Exception):
        pass

    def consume():
        with owner.safe_open(Reader, shard, framework='pt') as reader:
            assert reader.get_tensor('w') == bytes([64])
            raise BodyError('body stopped')

    monkeypatch.setattr(cc, 'sha256', pause_exit)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(consume)
        try:
            assert checking.wait(timeout=10)
            with pytest.raises(RuntimeError, match='active readers'):
                owner.receipt()
            with pytest.raises(RuntimeError, match='active readers'):
                owner.close()
        finally:
            resume.set()
        with pytest.raises(BodyError, match='body stopped') as raised:
            future.result(timeout=10)
    assert any('reader cleanup stopped' in note for note in raised.value.__notes__)
    assert any('exit verification stopped' in note for note in raised.value.__notes__)
    with pytest.raises(RuntimeError, match='source verification failed'):
        owner.receipt()
    with pytest.raises(RuntimeError, match='source verification failed'):
        owner.close()


# --- moved from test_capture_publish_fingerprint_2008.py ------------------------------
# PQ #2008: direct publication must retain the serialized entry's stat fence.
#
# This is an explicit capture operation, not immutable-provider qualification.
# Only metadata-observable drift is exercised; no same-signature byte-tamper or
# atomic multi-file snapshot guarantee is asserted.

def test_publish_refuses_drift_between_entry_write_and_seal(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'config.json').write_text('{}')
    (source / 'model.safetensors').write_bytes(b'bounded source fixture')
    transformers = version('transformers')
    load = dict(schema='prismaquant.pretrained_initialization.v1',
                scope='checkpoint_missing_state', status='completed',
                transformers_version=transformers)
    census = dict(model=str(source), counts={'a': 5, 'b': 7}, max_abs={'a': 4., 'b': 8.},
                  unit_shapes={'a': [3, 2], 'b': [3, 2]}, layer_stride=1,
                  anchor_groups={'u:a': ['a'], 'u:b': ['b']}, model_load_contract=load,
                  attention_implementation='eager',
                  capture_runtime=dict(torch=torch.__version__, cuda=torch.version.cuda,
                                       transformers=transformers))
    census_path = tmp_path / 'census.json'
    census_path.write_text(json.dumps(census))
    identity = cc.capture_identity(census_path, calibration={'fit_ids_sha256': 'draw'},
                                   max_act_rows=2, model_load_contract=load,
                                   attention_implementation='eager')
    acts = {'a': torch.tensor([[1., 2.], [3., 4.]]), 'b': torch.ones(2, 2)}
    hessians = {'a': torch.eye(2) * 13, 'b': torch.eye(2) * 25}

    root = (tmp_path / 'direct-publish').resolve()
    reads = []
    original_hash, original_load = cc.sha256, torch.load

    def hash_spy(path, **kwargs):
        if root in Path(path).resolve().parents:
            reads.append(('sha256', Path(path).name))
        return original_hash(path, **kwargs)

    def load_spy(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and root in Path(path).resolve().parents:
            reads.append(('load', Path(path).name))
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(cc, 'sha256', hash_spy)
    monkeypatch.setattr(torch, 'load', load_spy)
    original_write = cc._write_capture_entry
    changed = []

    def write_then_drift(*args, **kwargs):
        # Use the real serializer/digest/fingerprint owner. Deterministically
        # change metadata at its handoff to the publisher, after the write-time
        # fingerprint exists but before the publisher can seal this entry.
        path, record, fingerprint = original_write(*args, **kwargs)
        if not changed:
            before = path.stat()
            os.utime(path, ns=(before.st_atime_ns,
                               before.st_mtime_ns + 1_000_000_000))
            assert file_stat_signature(path.stat()) != file_stat_signature(before)
            changed.append(path)
        return path, record, fingerprint

    monkeypatch.setattr(cc, '_write_capture_entry', write_then_drift)
    with pytest.raises(RuntimeError, match='changed since its writer'):
        cc.publish_capture(root, census_path=census_path, identity=identity,
                           acts=acts, hessians=hessians,
                           counts=census['counts'], maxima=census['max_abs'])

    assert changed
    assert reads == []  # Refuse by stat fence, not a payload hash/load reread.
    assert not (Path(root) / 'capture_manifest.json').exists()
