"""A shard's tensors come off the stage, ranges included, or the read refuses.

The stage holds byte ranges, not whole shards: PrismaBuild's mover writes each
declared range as a file of its own starting at byte 0 of the range, so 34 of
the live run's 55 staged shard entries are unreadable by a path rewrite and were
read from the pool by every source open (PQ #732).

Every test here mutates the driver -- the map PrismaBuild writes, or the bytes
on the stage -- rather than the fixture, and every served tensor is compared
bit for bit against what ``safetensors.safe_open`` returns from the pool file.
A test that only asserted "a staged read happened" would pass on a reader that
served the wrong bytes.
"""
import hashlib
import json
import os
import threading

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save, save_file

from prismaquant import layer_streaming, residency_shard_reader, staged_tier_policy
from prismaquant.residency_map import (
    ENV_VAR, residency_resolver, reset_residency_resolver_for_tests,
)
from prismaquant.residency_shard_reader import staged_shard_opener


@pytest.fixture(autouse=True)
def _forget_resolver(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    reset_residency_resolver_for_tests()
    yield
    reset_residency_resolver_for_tests()


@pytest.fixture(scope='module')
def shard_bytes():
    """One real safetensors file, wide enough that dtype handling is exercised.

    The shapes are chosen so the tensors land at distinct spans; the reader is
    asked for each of them by name and its answer is compared with the pool's.
    """
    tensors = {
        'f32': torch.linspace(-3, 3, 256, dtype=torch.float32).reshape(8, 32),
        'bf16': (torch.arange(512, dtype=torch.int32).reshape(16, 32)
                 .to(torch.bfloat16)),
        'f16': torch.linspace(-1, 1, 128, dtype=torch.float16).reshape(8, 16),
        'f8': (torch.linspace(-2, 2, 64, dtype=torch.float32)
               .to(torch.float8_e4m3fn).reshape(8, 8)),
        'i8': torch.arange(-32, 32, dtype=torch.int8).reshape(8, 8),
        'u8': torch.arange(64, dtype=torch.uint8).reshape(8, 8),
        'flag': (torch.arange(64) % 3 == 0).reshape(8, 8),
        'empty': torch.zeros((0, 4), dtype=torch.float32),
    }
    return save(tensors), tuple(tensors)


@pytest.fixture
def shard(tmp_path, shard_bytes):
    raw, names = shard_bytes
    path = tmp_path / 'pool' / 'model-00001-of-00002.safetensors'
    path.parent.mkdir()
    path.write_bytes(raw)
    return path, names


def _header(path):
    """The tensor spans as absolute file offsets, the way the reader sees them."""
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], 'little')
    body = json.loads(raw[8:8 + size])
    base = 8 + size
    return {name: (base + row['data_offsets'][0], base + row['data_offsets'][1])
            for name, row in body.items() if name != '__metadata__'}


def _stage_root(tmp_path):
    root = tmp_path / 'stage' / 'prewarm'
    root.mkdir(parents=True, exist_ok=True)
    return root


def _stage_range(root, path, offset, length):
    """Stage one byte range as its own immutable object holding exactly that range."""
    directory = root / f'{path.name}.ranges'
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'{offset}-{length}'
    target.write_bytes(path.read_bytes()[offset:offset + length])
    return target


def _stage_whole(root, path):
    target = root / path.name
    target.write_bytes(path.read_bytes())
    return target


def _write_map(tmp_path, root, declared, size, staged):
    from prismaquant.staged_manifest import SCHEMA as STAGED_SCHEMA, publish_staged_json
    raw, blob = declared.read_bytes(), staged.read_bytes()
    assert len(blob) == size
    blob_sha = hashlib.sha256(blob).hexdigest()
    source_sha = blob_sha if raw == blob else hashlib.sha256(raw).hexdigest()
    extent = {'source': {'path': str(declared), 'bytes': len(raw), 'sha256': source_sha},
              'object': {'path': str(staged), 'bytes': size, 'sha256': blob_sha},
              'source_offset': 0, 'object_offset': 0, 'length': size, 'sha256': blob_sha}
    contract = tmp_path / 'residency.json.contract'
    contract_sha = publish_staged_json(contract, {
        'schema': 'prismaquant.read_contract.v1',
        'entries': [{'path': str(declared), 'offset': 0, 'bytes': size, 'sha256': blob_sha}]})
    path = tmp_path / 'residency.json'
    digest = publish_staged_json(path, {
        'schema': STAGED_SCHEMA, 'read_contract_sha256': contract_sha, 'phase_id': 'shard-reader-fixture',
        'producer': {'source_commit': '1' * 40, 'receipt_sha256': '2' * 64},
        'lifetime': {'mode': 'retained_shared_phase', 'namespace': str(root),
                     'reader_scopes': ['shard-reader-test'],
                     'retention': 'until_all_readers_stopped_or_fenced'},
        'entries': [extent]})
    return path, digest, contract, contract_sha


def _bind(monkeypatch, binding):
    path, digest, contract, contract_sha = binding
    monkeypatch.setenv(ENV_VAR, str(path))
    monkeypatch.setenv('PRISMAQUANT_STAGED_MANIFEST_SHA256', digest)
    monkeypatch.setenv('PRISMAQUANT_READ_CONTRACT_SHA256', contract_sha)
    monkeypatch.setenv('PRISMAQUANT_READ_CONTRACT_PATH', str(contract))
    # Native launch activates the ssd policy before any resolver exists.
    monkeypatch.setattr(staged_tier_policy, '_ACTIVE', frozenset({'ssd'}))
    reset_residency_resolver_for_tests()
    return residency_resolver()


def _identical(reader, pool_path, names):
    """Every tensor the reader hands back equals the pool's, bit for bit."""
    with safe_open(str(pool_path), framework='pt') as reference:
        for name in sorted(names):
            got, want = reader.get_tensor(name), reference.get_tensor(name)
            assert got.dtype == want.dtype, name
            assert got.shape == want.shape, name
            assert got.device == want.device, name
            if got.numel():
                assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), name


# -- the inert and unmapped paths -------------------------------------------

def test_without_a_map_the_opener_is_the_callers_own(shard):
    path, _ = shard
    sentinel = object()
    assert staged_shard_opener(path, sentinel) is sentinel


def test_inert_source_open_calls_safe_open_with_the_same_arguments(shard, monkeypatch):
    path, tensors = shard
    calls = []

    def recorder(*args, **kwargs):
        calls.append((args, dict(kwargs)))
        return safe_open(*args, **kwargs)

    monkeypatch.setattr(layer_streaming, 'safe_open', recorder)
    with layer_streaming._source_safe_open(str(path), framework='pt') as handle:
        assert set(handle.keys()) == set(tensors)
    assert calls == [((str(path),), {'framework': 'pt'})]


# -- whole-file and range entries -------------------------------------------

def test_a_whole_file_entry_serves_every_tensor(tmp_path, monkeypatch, shard):
    path, tensors = shard
    root = _stage_root(tmp_path)
    staged = _stage_whole(root, path)
    resolver = _bind(monkeypatch, _write_map(
        tmp_path, root, path, path.stat().st_size, staged))
    spans = _header(path)
    with layer_streaming._source_safe_open(str(path), framework='pt') as reader:
        _identical(reader, path, tensors)
    report = resolver.report()
    served = [name for name in tensors if spans[name][1] > spans[name][0]]
    assert report['range_hits'] == 1  # one covering extent, bound once and reused by every tensor
    assert report['bytes_from_stage'] >= sum(
        spans[name][1] - spans[name][0] for name in served)
    assert report['bytes_from_pool'] == 0 and len(report['fallbacks']) == 0


def test_staged_shard_refuses_a_non_object_header_without_writes(tmp_path, monkeypatch):
    path = tmp_path / 'non-object.safetensors'
    path.write_bytes((8).to_bytes(8, 'little') + b'[]      ')
    root = _stage_root(tmp_path)
    staged = _stage_whole(root, path)
    resolver = _bind(monkeypatch, _write_map(tmp_path, root, path, 16, staged))
    source_before, staged_before = path.read_bytes(), staged.read_bytes()
    with staged_shard_opener(path, safe_open)(str(path), framework='pt') as reader:
        with pytest.raises(staged_tier_policy.TierPolicyRefused) as error:
            reader.keys()
        assert str(error.value) == f'staged-tier-forbidden: header-unreadable: {path}'
    assert resolver._windows == 0
    assert path.read_bytes() == source_before
    assert staged.read_bytes() == staged_before


def test_an_entry_running_past_the_declared_file_refuses(tmp_path, monkeypatch, shard):
    from prismaquant.staged_manifest import ManifestRefused, publish_staged_json
    path, _ = shard
    root = _stage_root(tmp_path)
    size = path.stat().st_size
    staged = _stage_whole(root, path)
    map_path, _, contract, contract_sha = _write_map(tmp_path, root, path, size, staged)
    # The declared file is shorter than the extent claims: the extent no longer fits its source.
    body = json.loads(map_path.read_text())
    body['entries'][0]['source']['bytes'] = size - 1
    shrunk = tmp_path / 'shrunk.json'
    digest = publish_staged_json(shrunk, body)
    with pytest.raises(ManifestRefused, match='extent exceeds source/object bounds'):
        _bind(monkeypatch, (shrunk, digest, contract, contract_sha))


# -- the descriptor-alias seam ----------------------------------------------

class _AliasOwner:
    """Pass the held FD while the stage resolver uses the declared path."""

    def safe_open(self, factory, path, *args, **kwargs):
        self.fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        return factory(self.fd, *args, **kwargs)

    def close(self):
        os.close(self.fd)


def test_the_reader_serves_through_a_descriptor_alias(tmp_path, monkeypatch, shard):
    path, tensors = shard
    root = _stage_root(tmp_path)
    staged = _stage_whole(root, path)
    resolver = _bind(monkeypatch, _write_map(
        tmp_path, root, path, path.stat().st_size, staged))
    owner = _AliasOwner()
    try:
        context = layer_streaming._source_safe_open(
            str(path), framework='pt', source_authentication=owner)
        with context as reader:
            assert os.path.samestat(os.fstat(owner.fd), path.stat())
            _identical(reader, path, tensors)
    finally:
        owner.close()
    assert resolver.report()['range_hits'] > 0


# -- what the reader delegates ----------------------------------------------

def test_keys_metadata_and_slices_come_from_the_declared_file(tmp_path, monkeypatch, shard):
    path, tensors = shard
    root = _stage_root(tmp_path)
    staged = _stage_whole(root, path)
    resolver = _bind(monkeypatch, _write_map(
        tmp_path, root, path, path.stat().st_size, staged))
    with safe_open(str(path), framework='pt') as reference:
        with layer_streaming._source_safe_open(str(path), framework='pt') as reader:
            assert set(reader.keys()) == set(reference.keys())
            assert reader.metadata() == (reference.metadata() or {})
            for name in sorted(tensors):
                got, want = reader.get_slice(name), reference.get_slice(name)
                assert list(got.get_shape()) == list(want.get_shape())
                assert got.get_dtype() == residency_shard_reader._SAFETENSORS_DTYPES[want.get_dtype()]
    assert resolver.report()['bytes_from_stage'] == min(start for start, _ in _header(path).values())
    assert resolver.report()['bytes_from_pool'] == 0


def test_a_staged_read_reports_range_hits_and_stage_bytes(tmp_path, monkeypatch, shard):
    path, _ = shard
    root = _stage_root(tmp_path)
    staged = _stage_whole(root, path)
    resolver = _bind(monkeypatch, _write_map(
        tmp_path, root, path, path.stat().st_size, staged))
    with layer_streaming._source_safe_open(str(path), framework='pt') as reader:
        reader.get_tensor('f32')
    report = resolver.report()
    assert report['range_hits'] == 1
    assert report['bytes_from_stage'] >= _header(path)['f32'][1] - _header(path)['f32'][0]
    assert report['bytes_from_pool'] == 0


# -- the resolver's own contract --------------------------------------------

def test_staged_read_still_refuses_a_byte_range(tmp_path, monkeypatch, shard):
    """The whole-file contract is untouched; its two consumers depend on it."""
    path, _ = shard
    spans = _header(path)
    root = _stage_root(tmp_path)
    start, end = spans['f32']
    staged = _stage_range(root, path, start, end - start)
    resolver = _bind(monkeypatch, _write_map(
        tmp_path, root, path, end - start, staged))
    assert resolver.staged_read(path) is None
    report = resolver.report()
    assert report['range_misses'] >= 1  # the whole-file span is not inside the declared range
    assert report['bytes_from_stage'] == 0


def test_staged_range_refuses_a_backwards_span(tmp_path, monkeypatch, shard):
    path, _ = shard
    root = _stage_root(tmp_path)
    staged = _stage_whole(root, path)
    resolver = _bind(monkeypatch, _write_map(
        tmp_path, root, path, path.stat().st_size, staged))
    with pytest.raises(ValueError):
        resolver.staged_range(path, 64, 8)


def test_the_reader_reads_spans_larger_than_one_page(tmp_path, monkeypatch):
    """The read loop, on a span that is not a single small pread."""
    pool = tmp_path / 'pool'
    pool.mkdir(parents=True, exist_ok=True)
    big = {'w': torch.arange(1 << 20, dtype=torch.int32).to(torch.bfloat16).reshape(1024, 1024)}
    path = pool / 'model-00001-of-00001.safetensors'
    save_file(big, str(path))
    root = _stage_root(tmp_path)
    staged = _stage_whole(root, path)
    resolver = _bind(monkeypatch, _write_map(
        tmp_path, root, path, path.stat().st_size, staged))
    with layer_streaming._source_safe_open(str(path), framework='pt') as reader:
        _identical(reader, path, big)
    assert resolver.report()['range_hits'] == 1
    assert resolver.report()['bytes_from_stage'] >= big['w'].numel() * 2


def test_the_reader_module_reads_safetensors_own_dtype_table():
    """No hand-rolled dtype map: the format's own spelling or no staged read."""
    assert residency_shard_reader._SAFETENSORS_DTYPES is not None
    assert residency_shard_reader._SAFETENSORS_DTYPES['BF16'] is torch.bfloat16


# -- the span read: one stream or the mount's own (PQ #746) ------------------

NFS_OPTIONS = ('rw,noatime,vers=4.2,rsize=1048576,wsize=1048576,namlen=255,hard,'
               'proto=rdma,nconnect=16,port=20049,timeo=600,retrans=2,sec=sys')


@pytest.fixture(autouse=True)
def _forget_read_shape():
    residency_shard_reader.reset_read_shape_cache_for_tests()
    yield
    residency_shard_reader.reset_read_shape_cache_for_tests()


def _mount_table(tmp_path, rows, *, name='mounts'):
    """A mount table of our own, in the kernel's own spelling."""
    path = tmp_path / name
    path.write_text(''.join(f'{device} {point} {fstype} {options} 0 0\n'
                            for device, point, fstype, options in rows))
    return path


def _use_table(monkeypatch, table):
    monkeypatch.setattr(residency_shard_reader, 'MOUNTS_PATH', str(table))
    residency_shard_reader.reset_read_shape_cache_for_tests()


def test_the_read_shape_is_the_mounts_own_two_numbers(tmp_path, monkeypatch):
    """nconnect streams, rsize chunks -- neither one a constant of ours."""
    _use_table(monkeypatch, _mount_table(tmp_path, [
        ('/dev/root', '/', 'ext4', 'rw'),
        ('10.100.99.3:/stage/staged', '/stage/staged', 'nfs4', NFS_OPTIONS),
    ]))
    assert residency_shard_reader._read_shape(
        '/stage/staged/model-00001.safetensors.ranges/0-100') == (16, 1048576)


def test_the_nfs_mount_on_top_of_its_autofs_trigger_is_the_one_read(tmp_path, monkeypatch):
    """The live table, not a tidied one: two rows, same point, NFS on top.

    The first sweep of this change measured nothing because the autofs row
    answered first and publishes no transport count. The table below is the
    one /stage/staged actually has.
    """
    _use_table(monkeypatch, _mount_table(tmp_path, [
        ('systemd-1', '/stage/staged', 'autofs',
         'rw,relatime,fd=97,pgrp=1,timeout=0,minproto=5,maxproto=5,direct'),
        ('10.100.99.3:/stage/staged', '/stage/staged', 'nfs4', NFS_OPTIONS),
    ]))
    assert residency_shard_reader._read_shape('/stage/staged/x') == (16, 1048576)


def test_a_mount_that_publishes_no_transport_count_stays_serial(tmp_path, monkeypatch):
    """No explicit, no split: the read is the one it has always been."""
    for options in ('rw,rsize=1048576,vers=4.2',          # NFS without nconnect
                    'rw,nconnect=16,vers=4.2'):           # NFS without rsize
        _use_table(monkeypatch, _mount_table(tmp_path, [
            ('10.100.99.3:/stage/staged', '/stage/staged', 'nfs4', options)]))
        assert residency_shard_reader._read_shape('/stage/staged/x') is None
    _use_table(monkeypatch, _mount_table(tmp_path, [
        ('/dev/sda1', '/stage/staged', 'ext4', 'rw,rsize=1048576,nconnect=16')]))
    assert residency_shard_reader._read_shape('/stage/staged/x') is None


def test_the_longest_mount_point_wins_and_octal_is_decoded(tmp_path, monkeypatch):
    """The kernel resolves a path to its longest matching mount point."""
    _use_table(monkeypatch, _mount_table(tmp_path, [
        ('10.100.99.3:/shared', '/stage', 'nfs4', 'rw,rsize=4096,nconnect=2'),
        ('10.100.99.3:/prewarm', '/stage/pre\\040warm', 'nfs4', NFS_OPTIONS),
    ]))
    assert residency_shard_reader._read_shape('/stage/other') == (2, 4096)
    assert residency_shard_reader._read_shape('/stage/pre warm/x') == (16, 1048576)


def test_the_environment_can_put_the_read_back_on_one_stream(tmp_path, monkeypatch):
    """The before arm of an A/B, and the way out if a mount misreports."""
    table = _mount_table(tmp_path, [
        ('10.100.99.3:/stage/staged', '/stage/staged', 'nfs4', NFS_OPTIONS)])
    monkeypatch.setenv(residency_shard_reader.STREAMS_ENV, '1')
    _use_table(monkeypatch, table)
    assert residency_shard_reader._read_shape('/stage/staged/x') is None
    monkeypatch.setenv(residency_shard_reader.STREAMS_ENV, '4')
    residency_shard_reader.reset_read_shape_cache_for_tests()
    assert residency_shard_reader._read_shape('/stage/staged/x') == (4, 1048576)


def test_the_cuts_cover_the_span_exactly_and_align_to_the_chunk():
    """Disjoint, contiguous, summing to the span, cut on the mount's own grid."""
    for offset in (0, 1, 4095, 4096, 1048576, 1048577):
        for count in (1, 4095, 4096, 4097, 100000, 1 << 21):
            for chunk in (4096, 1 << 20):
                cuts = residency_shard_reader._cuts(offset, count, chunk)
                assert cuts[0][0] == offset
                assert sum(size for _, size in cuts) == count
                for (at, size), (next_at, _) in zip(cuts, cuts[1:]):
                    assert at + size == next_at
                    assert (at + size) % chunk == 0
                assert cuts[-1][0] + cuts[-1][1] == offset + count


@pytest.fixture(scope='module')
def big_shard_bytes():
    """A shard whose one tensor is many chunks wide at the sizes below."""
    tensors = {'w': torch.arange(1 << 19, dtype=torch.int32).to(torch.float32).reshape(512, 1024)}
    return save(tensors), tuple(tensors)


@pytest.fixture
def big_shard(tmp_path, big_shard_bytes):
    raw, names = big_shard_bytes
    path = tmp_path / 'pool' / 'model-00001-of-00001.safetensors'
    path.parent.mkdir()
    path.write_bytes(raw)
    return path, names


def test_a_span_read_on_several_streams_is_the_bytes_one_stream_read(tmp_path, monkeypatch, big_shard):
    """The claim the whole change rests on: same bytes, more streams."""
    path, tensors = big_shard
    root = _stage_root(tmp_path)
    staged = _stage_whole(root, path)
    _use_table(monkeypatch, _mount_table(tmp_path, [
        ('10.100.99.3:/prewarm', str(root), 'nfs4', 'rw,rsize=4096,nconnect=4')]))
    resolver = _bind(monkeypatch, _write_map(
        tmp_path, root, path, path.stat().st_size, staged))
    calls = []
    real = os.preadv
    monkeypatch.setattr(os, 'preadv', lambda fd, bufs, off: (calls.append(off), real(fd, bufs, off))[1])
    with layer_streaming._source_safe_open(str(path), framework='pt') as reader:
        _identical(reader, path, tensors)
    assert resolver.report()['range_hits'] == 1
    # The span really was cut: one stream would have issued one read.
    assert len(calls) > 4


def test_one_process_wide_pool_carries_every_readers_chunks(tmp_path, monkeypatch, big_shard):
    """The transports are the client's, not each reader's."""
    path, _ = big_shard
    root = _stage_root(tmp_path)
    staged = _stage_whole(root, path)
    _use_table(monkeypatch, _mount_table(tmp_path, [
        ('10.100.99.3:/prewarm', str(root), 'nfs4', 'rw,rsize=4096,nconnect=4')]))
    _bind(monkeypatch, _write_map(
        tmp_path, root, path, path.stat().st_size, staged))
    threads = set()
    real = os.preadv

    def named(fd, bufs, off):
        threads.add(threading.current_thread().name)
        return real(fd, bufs, off)

    monkeypatch.setattr(os, 'preadv', named)
    for _ in range(2):
        with layer_streaming._source_safe_open(str(path), framework='pt') as reader:
            reader.get_tensor('w')
    workers = {name for name in threads if name.startswith('pq-staged-read')}
    assert 0 < len(workers) <= 4


def test_descriptor_reads_own_independent_bytes_that_outlive_the_reader(tmp_path):
    path = tmp_path / 'shard'
    tensors = {'weight': torch.arange(12).reshape(3, 4), 'empty': torch.empty(0)}
    save_file(tensors, path, metadata={'author': 'fixture'})
    with path.open('rb') as stream, residency_shard_reader.DescriptorShardReader(stream.fileno(), 'pt') as reader:
        assert reader.keys() == ['empty', 'weight']
        assert reader.metadata() == {'author': 'fixture'}
        assert reader.get_tensor('empty').shape == (0,)
        slab = reader.get_slice('weight')
        assert (slab.get_dtype(), slab.get_shape()) == ('I64', [3, 4])
        weight = reader.get_tensor('weight')
        weight[1, 0] = -7
        alias = slab[1:, :2]
        advanced = slab[[2, 0], [3, 1]]
    assert weight[1, 0].item() == -7
    assert alias.tolist() == [[4, 5], [8, 9]]
    assert advanced.tolist() == [11, 1]
    with safe_open(path, framework='pt') as original:
        assert torch.equal(original.get_tensor('weight'), tensors['weight'])


@pytest.mark.parametrize('offsets', [[0, 2], [1, 2], [0, 1]])
def test_descriptor_header_rejects_invalid_storage_before_payload(tmp_path, offsets):
    path = tmp_path / 'bad-shard'
    header = json.dumps({'w': {'dtype': 'U8', 'shape': [1], 'data_offsets': offsets}}).encode()
    path.write_bytes(len(header).to_bytes(8, 'little') + header + b'ab')
    with path.open('rb') as stream, pytest.raises(ValueError, match='safetensors'):
        residency_shard_reader.DescriptorShardReader(stream.fileno(), 'pt')


def test_timed_staged_head_read_excludes_device_transfer(tmp_path, shard, monkeypatch):
    from prismaquant.io_spans import ExposedWaitLedger

    path, _ = shard
    root = _stage_root(tmp_path)
    _bind(monkeypatch, _write_map(tmp_path, root, path, path.stat().st_size, _stage_whole(root, path)))
    with safe_open(str(path), framework="pt") as reader:
        expected = reader.get_tensor("f32")
    model = torch.nn.Linear(32, 8, bias=False, device="meta")
    now = 10.0
    ledger = ExposedWaitLedger(clock=lambda: now)
    read, transfer = residency_shard_reader._read_span, torch.Tensor.to
    start, end = _header(path)["f32"]

    def read_span(fd, length, offset, shape):
        nonlocal now
        if (offset, length) == (start, end - start):
            now += 2
        return read(fd, length, offset, shape)

    def to(tensor, *args, **kwargs):
        nonlocal now
        if args and args[0] == "cpu":
            now += 5
        return transfer(tensor, *args, **kwargs)

    monkeypatch.setattr(residency_shard_reader, "_read_span", read_span)
    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(layer_streaming, "_safe_open_kwargs",
                        lambda _: {"framework": "pt", "device": "cpu"})
    assert layer_streaming._materialize(
        model, ["weight"], {"weight": str(path)}, {"weight": "f32"},
        torch.device("cpu"), torch.float32,
        observe_source_read=lambda: ledger.measure("source-read")) == 1
    assert torch.equal(model.weight, expected)
    # The extent hash uses the owned tensor bytes from the single tensor read.
    assert now == 17.0
    assert sum(r["end_unix"] - r["start_unix"] for r in ledger.snapshot()["intervals"]) == 2


def test_capture_checks_owned_stage_bytes_and_reads_no_pool_payload(
        tmp_path, monkeypatch, shard):
    path, _ = shard
    root = _stage_root(tmp_path)
    staged = _stage_whole(root, path)
    resolver = _bind(monkeypatch, _write_map(
        tmp_path, root, path, path.stat().st_size, staged))
    with safe_open(path, framework='pt') as reference:
        expected = reference.get_tensor('f32').clone()
    pool_inode = path.stat().st_ino
    stage_inode = staged.stat().st_ino
    calls = {'pool': 0, 'corrupt': False}
    pread, preadv = os.pread, os.preadv

    def count_pread(fd, size, offset):
        result = pread(fd, size, offset)
        if os.fstat(fd).st_ino == pool_inode:
            calls['pool'] += len(result)
        return result

    def count_preadv(fd, views, offset):
        moved = preadv(fd, views, offset)
        inode = os.fstat(fd).st_ino
        if inode == pool_inode:
            calls['pool'] += moved
        if inode == stage_inode and calls['corrupt'] and moved:
            views[0][0] ^= 1
        return moved

    monkeypatch.setattr(os, 'pread', count_pread)
    monkeypatch.setattr(os, 'preadv', count_preadv)
    with layer_streaming._source_safe_open(path, framework='pt') as reader:
        assert torch.equal(reader.get_tensor('f32'), expected)
        assert calls['pool'] == 0
        calls['corrupt'] = True
        with pytest.raises(residency_shard_reader.LeaseRefused, match='content digest mismatch'):
            reader.get_tensor('f32')
    assert calls['pool'] == resolver.report()['bytes_from_pool'] == 0
