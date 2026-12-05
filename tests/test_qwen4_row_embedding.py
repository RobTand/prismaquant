import os
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from safetensors.torch import save_file

from prismaquant.row_embedding import RowEmbedding


@pytest.mark.parametrize("parallel", [False, True])
def test_requested_rows_cross_shards_and_restore_order(tmp_path, monkeypatch, parallel):
    # At most two readers, under 1 MiB. The first logical part is in the last file.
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
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual = embedding(ids, submit_read=pool.submit if parallel else None)
    torch.testing.assert_close(actual, table[ids].double(), rtol=0, atol=0)
    assert sorted(reads) == [16, 16, 32]
    assert embedding.weight.untyped_storage().nbytes() == 0
    assert embedding(ids[:, :0]).shape == (2, 0, 4)
    with pytest.raises(IndexError):
        embedding(torch.tensor([-1]))
    save_file({"shard_0": table[:2] + 1}, z)
    with pytest.raises(RuntimeError, match="shard changed"):
        embedding(torch.tensor([0]))


def test_replica_binding_rejects_wrong_bytes_and_stale_files(tmp_path):
    import json

    from prismaquant.ngram_source import open_replica, verify_replica

    source, target = tmp_path / "source", tmp_path / "replica"
    source.mkdir()
    target.mkdir()
    key = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    values = torch.arange(8.).view(4, 2)
    for root, index, filename in ((source, "model.safetensors.index.json", "mixed.safetensors"),
                                  (target, "ngram.index.json", "rows.safetensors")):
        (root / index).write_text(json.dumps({"weight_map": {key: filename}}))
    save_file({key: values, "conv": torch.ones(2)}, source / "mixed.safetensors")
    rows = target / "rows.safetensors"
    save_file({key: values + 1}, rows)
    with pytest.raises(ValueError, match="bytes differ"):
        verify_replica(source, target)
    save_file({key: values}, rows)
    receipt = verify_replica(source, target)
    (target / "row-binding.json").write_text(json.dumps(receipt))
    assert open_replica(source, target) == ({key: "rows.safetensors"}, receipt)
    save_file({key: values + 1}, rows)
    with pytest.raises(ValueError, match="binding differs"):
        open_replica(source, target)


def test_tokenizer_uses_the_native_compat_files(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from prismaquant.calibration_data import load_calibration_tokenizer
    from prismaquant.model_profiles.registry import profile_from_config

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "Paris": 1}, unk_token="<unk>")), unk_token="<unk>")
    tokenizer.save_pretrained(tmp_path / "tokenizer-compat")
    profile = profile_from_config({"model_type": "qwen4_moe"})
    assert not profile.trust_remote_code
    assert load_calibration_tokenizer(tmp_path, profile).encode("Paris") == [1]
