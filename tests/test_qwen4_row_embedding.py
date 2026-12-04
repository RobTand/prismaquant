import os

import pytest
import torch
from safetensors.torch import save_file

from prismaquant.row_embedding import RowEmbedding


def test_requested_rows_cross_shards_and_restore_order(tmp_path, monkeypatch):
    # One CPU thread, under 1 MiB. The first logical part is in the last file.
    table = torch.arange(28, dtype=torch.float32).reshape(7, 4)
    a, z = tmp_path / "a", tmp_path / "z"
    save_file({"shard_0": table[:2], "unrelated": torch.ones(13)}, z)
    save_file({"shard_1": table[2:5], "shard_2": table[5:]}, a)
    parts = [(z, "shard_0"), (a, "shard_1"), (a, "shard_2")]
    embedding = RowEmbedding(table.shape, parts, device="cpu", dtype=torch.float64)
    reads = []
    preadv = os.preadv

    def observe(fd, buffers, offset):
        size = preadv(fd, buffers, offset)
        reads.append(size)
        return size

    monkeypatch.setattr(os, "preadv", observe)
    ids = torch.tensor([[6, 0, 6], [2, 5, 0]])
    torch.testing.assert_close(embedding(ids), table[ids].double(), rtol=0, atol=0)
    assert sorted(reads) == [16, 16, 32]
    assert embedding.weight.untyped_storage().nbytes() == 0
    assert embedding(ids[:, :0]).shape == (2, 0, 4)
    with pytest.raises(IndexError):
        embedding(torch.tensor([-1]))
    save_file({"shard_0": table[:2] + 1}, z)
    with pytest.raises(RuntimeError, match="shard changed"):
        embedding(torch.tensor([0]))
