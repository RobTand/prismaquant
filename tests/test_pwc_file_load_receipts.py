"""Integrity receipts belong to the PWC's actual tensor load and lifetime."""
from functools import lru_cache
from pathlib import Path
import hashlib
import io
import pickle

import pytest
import torch

from prismaquant.io_engine import SealedBuffer
from prismaquant.production_weight_cache import ProductionWeightCache
import os


FMT = 'TESSERA_E4M3_K1_R1024'


@lru_cache(maxsize=16)
def _render_template(index):
    tensor = torch.arange(16, dtype=torch.bfloat16, device='cpu').reshape(4, 4) + index
    buffer = io.BytesIO()
    torch.save(tensor, buffer)
    return tensor, buffer.getvalue()


def make_cache(tmp_path, count=1, *, budget=1024):
    paths = {(f'unit{i}', FMT): tmp_path / f'unit{i}.pt' for i in range(count)}
    tensors = {}
    for index, (key, path) in enumerate(paths.items()):
        tensor, blob = _render_template(index)
        tensors[key] = tensor.clone()
        path.write_bytes(blob)
    cache = ProductionWeightCache(weights={k: str(v) for k, v in paths.items()}, levers={})
    cache.enable_lru(budget)
    return cache, paths, tensors


def test_receipt_hashes_exact_single_read_and_tensor(tmp_path, monkeypatch):
    cache, paths, tensors = make_cache(tmp_path)
    key, path = next(iter(paths.items()))
    blob = path.read_bytes()
    calls = []
    original = Path.open
    class Counted:
        def __init__(self, stream):
            self.stream = stream
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return self.stream.__exit__(*args)
        def read(self, *args):
            raw = self.stream.read(*args); calls.append(('read', len(raw))); return raw
        def __getattr__(self, name):
            return getattr(self.stream, name)
    def counted(candidate, *args, **kwargs):
        stream = original(candidate, *args, **kwargs)
        if candidate == path:
            calls.append(('open', None)); return Counted(stream)
        return stream
    monkeypatch.setattr(Path, 'open', counted)
    original_fill = SealedBuffer.fill
    def counted_fill(buffer, fd):
        calls.append(('read', buffer.size))
        return original_fill(buffer, fd)
    monkeypatch.setattr(SealedBuffer, 'fill', counted_fill)
    cache.enable_file_load_receipts(max_file_bytes=len(blob))
    assert cache.prefetch([key], max_workers=1) == 1
    tensor = cache.get(*key)
    assert isinstance(tensor, torch.Tensor)
    receipt = cache.file_load_receipt(key, tensor)
    assert torch.equal(tensor, tensors[key])
    assert receipt == {'path': str(path), 'bytes': len(blob), 'sha256': hashlib.sha256(blob).hexdigest()}
    assert calls == [('open', None), ('read', len(blob))]
    receipt['sha256'] = '0' * 64
    assert cache.file_load_receipt(key, tensor)['sha256'] == hashlib.sha256(blob).hexdigest()


def test_expected_digest_refuses_changed_shard_before_prefetch_or_get(tmp_path):
    cache, paths, _ = make_cache(tmp_path)
    key, path = next(iter(paths.items()))
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    cache.require_file_load_sha256({key: expected}, max_file_bytes=path.stat().st_size)
    torch.save(torch.ones((4, 4), dtype=torch.bfloat16), path)
    with pytest.raises(RuntimeError, match='prepared PWC render checksum'):
        cache.prefetch([key], max_workers=1)
    assert isinstance(cache.weights[key], str)
    with pytest.raises(RuntimeError, match='prepared PWC render checksum'):
        cache.get(*key)


def test_expected_digest_guards_the_resident_tensor_on_every_access(tmp_path):
    cache, paths, _ = make_cache(tmp_path)
    key, path = next(iter(paths.items()))
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    cache.require_file_load_sha256({key: expected}, max_file_bytes=path.stat().st_size + 20)
    assert cache.get(*key) is not None
    tensor = cache.get(*key)
    assert isinstance(tensor, torch.Tensor)
    tensor[0, 0] += 1
    with pytest.raises(RuntimeError, match='PWC file receipt tensor or source file changed'):
        cache.get(*key)


def test_expected_digest_is_rechecked_after_lru_eviction(tmp_path):
    cache, paths, _ = make_cache(tmp_path, 2, budget=32)
    expected = {key: hashlib.sha256(path.read_bytes()).hexdigest()
                for key, path in paths.items()}
    cache.require_file_load_sha256(expected,
                                   max_file_bytes=max(path.stat().st_size for path in paths.values()))
    first, second = paths
    cache.get(*first)
    cache.get(*second)
    assert isinstance(cache.weights[first], str)
    torch.save(torch.ones((4, 4), dtype=torch.bfloat16), paths[first])
    with pytest.raises(RuntimeError, match='prepared PWC render checksum'):
        cache.get(*first)


def test_expected_digest_refuses_incomplete_roster(tmp_path):
    cache, paths, _ = make_cache(tmp_path, 2)
    key, path = next(iter(paths.items()))
    with pytest.raises(ValueError, match='complete PWC render roster'):
        cache.require_file_load_sha256({key: hashlib.sha256(path.read_bytes()).hexdigest()},
                                       max_file_bytes=path.stat().st_size)


@pytest.mark.parametrize('mutation', ['tensor', 'replacement', 'file'])
def test_receipt_refuses_drift_after_load(tmp_path, mutation):
    cache, paths, _ = make_cache(tmp_path)
    key, path = next(iter(paths.items()))
    cache.enable_file_load_receipts(max_file_bytes=path.stat().st_size)
    cache.prefetch([key], max_workers=1)
    tensor = cache.get(*key)
    assert isinstance(tensor, torch.Tensor)
    if mutation == 'tensor':
        tensor[0, 0] += 1
    elif mutation == 'replacement':
        cache.weights[key] = tensor.clone()
    else:
        path.write_bytes(path.read_bytes() + b'changed')
    with pytest.raises(RuntimeError, match='receipt|changed'):
        cache.file_load_receipt(key, tensor)


def test_receipt_dies_at_eviction_and_compaction(tmp_path):
    cache, paths, _ = make_cache(tmp_path, 2, budget=32)
    a, b = paths
    cache.enable_file_load_receipts(max_file_bytes=max(p.stat().st_size for p in paths.values()))
    old = cache.get(*a)
    cache.file_load_receipt(a, old)
    cache.get(*b)
    with pytest.raises(RuntimeError, match='receipt|resident'):
        cache.file_load_receipt(a, old)
    new = cache.get(*a)
    assert new is not old
    cache.file_load_receipt(a, new)
    cache.compact_for_pickle()
    with pytest.raises(RuntimeError, match='receipt|resident'):
        cache.file_load_receipt(a, new)
    cache.disable_file_load_receipts()
    assert pickle.loads(pickle.dumps(cache)).weights == {k: str(v) for k, v in paths.items()}


def test_read_buffer_bound_and_regular_file_required(tmp_path):
    cache, paths, _ = make_cache(tmp_path)
    key, path = next(iter(paths.items()))
    cache.enable_file_load_receipts(max_file_bytes=path.stat().st_size - 1)
    with pytest.raises((ValueError, RuntimeError), match='budget|bound'):
        cache.prefetch([key], max_workers=1)
    assert isinstance(cache.weights[key], str)
    cache.disable_file_load_receipts()
    target = path.with_suffix('.original'); path.rename(target); path.symlink_to(target)
    cache.enable_file_load_receipts(max_file_bytes=target.stat().st_size)
    with pytest.raises((ValueError, RuntimeError), match='regular|symlink'):
        cache.prefetch([key], max_workers=1)


def test_mutation_during_read_refuses_without_registering_tensor(tmp_path, monkeypatch):
    cache, paths, _ = make_cache(tmp_path)
    key, path = next(iter(paths.items()))
    cache.enable_file_load_receipts(max_file_bytes=path.stat().st_size + 20)
    original_fill = SealedBuffer.fill
    def mutate_filled_source(buffer, fd):
        complete = original_fill(buffer, fd)
        with path.open('ab') as writer:
            writer.write(b'drift')
        return complete
    monkeypatch.setattr(SealedBuffer, 'fill', mutate_filled_source)
    with pytest.raises(RuntimeError, match='changed'):
        cache.prefetch([key], max_workers=1)
    assert isinstance(cache.weights[key], str)


def test_receipt_capture_requires_unloaded_entries(tmp_path):
    cache, paths, _ = make_cache(tmp_path)
    key, path = next(iter(paths.items()))
    cache.get(*key)
    with pytest.raises(RuntimeError, match='resident|unloaded'):
        cache.enable_file_load_receipts(max_file_bytes=path.stat().st_size)


def test_small_file_read_request_ignores_large_global_bound(tmp_path, monkeypatch):
    cache, paths, _ = make_cache(tmp_path)
    key, path = next(iter(paths.items()))
    size = path.stat().st_size
    cache.enable_file_load_receipts(max_file_bytes=size * 1000)
    original_fill = SealedBuffer.fill
    def bounded_fill(buffer, fd):
        assert buffer.size == size, 'small file inherited the whole-cache read bound'
        return original_fill(buffer, fd)
    monkeypatch.setattr(SealedBuffer, 'fill', bounded_fill)
    assert cache.prefetch([key], max_workers=1) == 1


# --- Moved from tests/test_pwc_sealed_nonstream_1295.py (#6031). ---
# Bounded non-stream PWC loads use the existing sealed/mmap decoder.

@pytest.mark.parametrize('load_style', ['receipt-prefetch', 'digest-get'])
def test_bounded_pwc_decode_is_sealed_and_mapping_outlives_buffer(
    tmp_path, monkeypatch, load_style
):
    key, path = ('unit0', 'TESSERA_E4M3_K1_R1024'), tmp_path / 'unit0.pt'
    expected_tensor = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    torch.save(expected_tensor, path)
    cache = ProductionWeightCache(weights={key: str(path)}, levers={})
    cache.enable_lru(1024)
    original_bytes = path.read_bytes()
    expected_sha = hashlib.sha256(original_bytes).hexdigest()
    decoded = []
    original_decode = cache._decode_file_tensor

    def observe_decode(window_entry, raw, receipt, staged):
        decoded.append(raw)
        return original_decode(window_entry, raw, receipt, staged)

    monkeypatch.setattr(cache, '_decode_file_tensor', observe_decode)
    if load_style == 'receipt-prefetch':
        cache.enable_file_load_receipts(max_file_bytes=len(original_bytes))
        assert cache.prefetch([key], max_workers=1) == 1
    else:
        cache.require_file_load_sha256({key: expected_sha},
                                      max_file_bytes=len(original_bytes))
    tensor = cache.get(*key)
    assert isinstance(tensor, torch.Tensor)
    assert torch.equal(tensor, expected_tensor)
    assert len(decoded) == 1
    assert isinstance(decoded[0], SealedBuffer), 'bounded PWC load copied verified bytes'
    with pytest.raises(RuntimeError, match='sealed io buffer is closed'):
        decoded[0].dup_sealed_fd()
    receipt = cache.file_load_receipt(key, tensor)
    assert receipt['sha256'] == expected_sha
    assert receipt['bytes'] == len(original_bytes)
    # The mapping must be private, and the existing mutation guard remains live.
    tensor[0, 0] += 1
    assert path.read_bytes() == original_bytes
    with pytest.raises(RuntimeError, match='receipt|changed'):
        cache.file_load_receipt(key, tensor)


def test_only_sealed_bytes_can_be_borrowed_and_the_duplicate_owns_its_lifetime():
    buffer = SealedBuffer(3)
    try:
        buffer.fill_bytes(b'abc')
        with pytest.raises(RuntimeError, match='seals'):
            buffer.dup_sealed_fd()
        buffer.seal()
        with os.fdopen(buffer.dup_sealed_fd(), 'rb') as held:
            assert not os.get_inheritable(held.fileno())
            buffer.close()
            assert held.read() == b'abc'
    finally:
        buffer.close()


@pytest.mark.parametrize("decoder", ["torch-zip", "safetensors"])
def test_256_live_mapping_aliases_retain_no_descriptors(decoder):
    from safetensors.torch import save
    from descriptor_observers import open_file_stats
    from prismaquant.production_weight_cache import load_mapped_weights
    from prismaquant.residency_shard_reader import DescriptorShardReader

    weights = {"w": torch.tensor([11, 22, 33])}
    if decoder == "torch-zip":
        archive = io.BytesIO()
        torch.save(weights, archive)
        data = archive.getvalue()
    else:
        data = save(weights)
    raw = SealedBuffer(len(data))
    aliases = []
    try:
        raw.fill_bytes(data)
        raw.seal()
        with os.fdopen(raw.dup_sealed_fd(), "rb") as held:
            identity = os.fstat(held.fileno())
            first_free = os.dup(0)
            os.close(first_free)
            for index in range(256):
                if decoder == "torch-zip":
                    alias = load_mapped_weights(raw)["w"][1:]
                else:
                    with DescriptorShardReader(held.fileno(), "pt", own_cpu_bytes=False) as reader:
                        alias = reader.get_slice("w")[1:]
                assert alias.tolist() == [22, 33]
                alias[0] = index
                aliases.append(alias)
            probe = os.dup(0)
            try:
                assert probe == first_free
            finally:
                os.close(probe)
    finally:
        raw.close()
    assert not any(os.path.samestat(info, identity) for info in open_file_stats())
    assert [alias.tolist() for alias in aliases] == [[index, 33] for index in range(256)]
