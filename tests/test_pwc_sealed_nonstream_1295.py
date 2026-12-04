"""Bounded non-stream PWC loads use the existing sealed/mmap decoder."""
import hashlib
import io
import os

import pytest
import torch

from prismaquant.io_engine import SealedBuffer
from prismaquant.production_weight_cache import ProductionWeightCache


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
