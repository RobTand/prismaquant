import os
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from safetensors.torch import save_file

from prismaquant import io_rs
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
    reads, batch = [], io_rs.pread_batch

    def observe(buffers, spans):
        spans = list(spans)
        reads.append(sorted(length for *_, length in spans))
        batch(buffers, spans, workers=2)

    monkeypatch.setattr(io_rs, "pread_batch", observe)
    ids = torch.tensor([[6, 0, 6], [2, 5, 0]])
    with ThreadPoolExecutor(max_workers=2) as pool:
        actual = embedding(ids, submit_read=pool.submit if parallel else None)
    torch.testing.assert_close(actual, table[ids].double(), rtol=0, atol=0)
    assert reads == [[16, 16, 32]]
    assert embedding.weight.untyped_storage().nbytes() == 0
    assert embedding(ids[:, :0]).shape == (2, 0, 4)
    with pytest.raises(IndexError):
        embedding(torch.tensor([-1]))
    save_file({"shard_0": table[:2] + 1}, z)
    with pytest.raises(RuntimeError, match="shard changed"):
        embedding(torch.tensor([0]))


def test_failed_batch_finishes_other_shards_before_raising(tmp_path, monkeypatch):
    parts = [(tmp_path / name, "weight") for name in ("a", "b")]
    for i, (path, key) in enumerate(parts):
        save_file({key: torch.full((2, 4), float(i))}, path)
    embedding = RowEmbedding((4, 4), parts, device="cpu", dtype=torch.float32)
    batch = io_rs.pread_batch

    def short_first(buffers, spans):
        (fd, _, plane, start, length), second = spans
        first = (fd, os.fstat(fd).st_size, plane, start, length)
        buffers[0].fill(0)
        with pytest.raises(EOFError, match="span 0 truncated") as failure:
            batch(buffers, [first, second], workers=2)
        assert bytes(buffers[0][1]) == torch.ones(4).numpy().tobytes()
        raise failure.value

    monkeypatch.setattr(io_rs, "pread_batch", short_first)
    with pytest.raises(EOFError, match="span 0 truncated"):
        embedding(torch.tensor([1, 3, 1]))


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


def test_scaled_rows_read_only_unique_weight_and_scale_blocks(tmp_path, monkeypatch):
    # Two I/O jobs, under 1 MiB. Codes 0 and 255 are the two E8M0 edge cases.
    weight, scale = tmp_path / "weight", tmp_path / "scale"
    values = torch.tensor([1., 3., -2., 4.])[:, None].expand(4, 64).to(torch.float8_e4m3fn).contiguous()
    codes = torch.tensor([[0, 255], [127, 125], [120, 120], [126, 128]], dtype=torch.uint8)
    save_file({"x.weight": values}, weight)
    save_file({"x.scale": codes.view(torch.float8_e8m0fnu)}, scale)
    table = RowEmbedding((4, 64), [(weight, "x.weight")], scale_parts=[(scale, "x.scale")],
                         device="cpu", dtype=torch.bfloat16)
    assert (table.source_dtype, table.scale_dtype, table.scale_cols, table.block_size) == (
        torch.float8_e4m3fn, torch.float8_e8m0fnu, 2, 32)
    reads, batch = [], io_rs.pread_batch

    def observe(buffers, spans):
        spans = list(spans)
        reads.append(sorted((os.fstat(fd).st_size - offset, count) for fd, offset, _, _, count in spans))
        batch(buffers, spans, workers=2)

    monkeypatch.setattr(io_rs, "pread_batch", observe)
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = table(torch.tensor([[3, 0], [1, 3]]), submit_read=pool.submit)
    expected = torch.tensor([[[2., 8.], [2.**-127, float("nan")]], [[3., .75], [2., 8.]]], dtype=torch.bfloat16)
    torch.testing.assert_close(result, expected.repeat_interleave(32, dim=-1), atol=0, rtol=0, equal_nan=True)
    assert reads == [[(2, 2), (8, 4), (64, 64), (256, 128)]]
    assert table(torch.empty((1, 0), dtype=torch.long)).shape == (1, 0, 64)
    scale.rename(tmp_path / "old")
    scale.write_bytes((tmp_path / "old").read_bytes())
    with pytest.raises(RuntimeError, match="shard changed"):
        table(torch.tensor([0]))


@pytest.mark.parametrize("replica", [False, True])
def test_bind_two_native_tables_and_verify_whole_shard_identity(tmp_path, monkeypatch, replica):
    import hashlib
    import json
    from types import SimpleNamespace

    from prismaquant.ngram_source import open_replica, verify_replica
    from prismaquant.row_embedding import bind_row_embeddings

    # At most two small read jobs per lookup. All tensors use less than 1 MiB.
    monkeypatch.delenv("PRISMAQUANT_NGRAM_DIR", raising=False)
    target = tmp_path / "replica"
    target.mkdir()
    profile = SimpleNamespace(file_backed_tables=["layers.*.lookup"])
    (tmp_path / "config.json").write_text(json.dumps(vars(profile)))
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleDict()
    index, paths, hashes = {}, {}, {}
    for layer in ("1", "14"):
        block = model.layers[layer] = torch.nn.Module()
        block.lookup = torch.nn.Embedding(3, 32, device="meta")
        name = f"layers.{layer}.lookup"
        path = tmp_path / f"{layer}.safetensors"
        tensors = {name + ".weight": torch.full((3, 32), float(layer)).to(torch.float8_e4m3fn),
                   name + ".scale": torch.tensor([[127], [128], [126]], dtype=torch.uint8).view(torch.float8_e8m0fnu)}
        save_file(tensors, path)
        (target / path.name).write_bytes(path.read_bytes())
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        index.update(dict.fromkeys(tensors, path.name))
        paths.update(dict.fromkeys(tensors, str(path)))
    for path in (tmp_path / "model.safetensors.index.json", target / "ngram.index.json"):
        path.write_text(json.dumps(dict(weight_map=index)))
    binding = None
    if replica:
        binding = verify_replica(tmp_path, target)
        assert binding["shard_sha256"] == hashes
        (target / "row-binding.json").write_text(json.dumps(binding))
        monkeypatch.setenv("PRISMAQUANT_NGRAM_DIR", str(target))
    keys = {k: k for k in paths}
    excluded = bind_row_embeddings(tmp_path, profile, model, paths, keys, "cpu", torch.float32,
                                   source_authentication=None, replica_binding=binding)
    assert not paths and not keys and {str(tmp_path / name) for name in hashes} <= excluded
    for layer, expected in (("1", 2.), ("14", 28.)):
        table = model.layers[layer].lookup
        assert table.weight.untyped_storage().nbytes() == 0
        assert torch.equal(table(torch.tensor([1])), torch.full((1, 32), expected))
    if replica:
        shard = target / "14.safetensors"
        shard.rename(target / "old")
        shard.write_bytes((target / "old").read_bytes()[:-1] + b"\x02")
        with pytest.raises(ValueError, match="binding differs"):
            open_replica(tmp_path, target)
        with pytest.raises(ValueError, match="bytes differ"):
            verify_replica(tmp_path, target)


@pytest.mark.parametrize("shape", [None, (2, 1), (3, 2), (3, 0)])
def test_scaled_table_requires_exact_paired_shape(tmp_path, shape):
    tensors = {"x.weight": torch.ones(3, 32).to(torch.float8_e4m3fn)}
    if shape:
        tensors["x.scale"] = torch.zeros(shape, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    save_file(tensors, tmp_path / "table")
    with pytest.raises(ValueError, match="table scale"):
        RowEmbedding((3, 32), [(tmp_path / "table", "x.weight")], device="cpu", dtype=torch.bfloat16)


def test_boolean_scale_dimension_is_not_one():
    from prismaquant.ngram_source import validate_table_headers

    with pytest.raises(ValueError, match="table scale"):
        validate_table_headers({"x.weight": dict(dtype="F8_E4M3", shape=[2, 32]),
                                "x.scale": dict(dtype="F8_E8M0", shape=[2, True])})


def test_empty_table_declaration_cannot_select_a_lower_priority_source():
    from types import SimpleNamespace
    from prismaquant.row_embedding import bind_row_embeddings

    profile = SimpleNamespace(file_backed_tables=["fallback"])
    model = torch.nn.Module()
    model.config = SimpleNamespace(text_config=SimpleNamespace(file_backed_tables=[]))
    for explicit, top in (([], ["top"]), (None, []), (None, None)):
        model.config.file_backed_tables = top
        with pytest.raises(ValueError, match="file_backed_tables must list"):
            bind_row_embeddings(None, profile, model, {}, {}, "cpu", torch.float32,
                                source_authentication=None, file_backed_tables=explicit)
