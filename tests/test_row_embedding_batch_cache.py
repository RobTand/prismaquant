"""Check exact raw-row replay. Each case uses at most four readers and 1 MiB of tensor data."""
from contextlib import ExitStack
from functools import partial
import weakref

import pytest
import torch
from safetensors.torch import save_file

from prismaquant import io_rs
from prismaquant.file_identity import file_stat_signature
from prismaquant.row_embedding import RowEmbedding, row_embedding_draw_cache


@pytest.fixture
def make_table(tmp_path):
    with ExitStack() as stack:
        def make(name="table", source=torch.float32, output=torch.float32):
            values = torch.arange(-3, 3, dtype=torch.float32)[:, None].repeat(1, 64)
            values[0, 0] = -0.
            codes = torch.tensor([[127, 126], [125, 128], [128, 127], [127, 120], [126, 129], [128, 125]],
                                 dtype=torch.uint8)
            scaled = source == torch.float8_e4m3fn
            parts, scales = [], []
            for i, rows in enumerate((slice(0, 3), slice(3, 6))):
                weight, scale = tmp_path / f"{name}{i}", tmp_path / f"{name}{i}.scale"
                save_file({"x.weight": values[rows].to(source)}, weight)
                parts.append((weight, "x.weight"))
                if scaled:
                    save_file({"x.scale": codes[rows].view(torch.float8_e8m0fnu)}, scale)
                    scales.append((scale, "x.scale"))
            meta = tmp_path / f"{name}.json"
            meta.write_bytes(b"{}")
            table = RowEmbedding(values.shape, parts, device="cpu", dtype=output, scale_parts=scales or None,
                                 watched_metadata=[(meta, file_stat_signature(meta.stat()))])
            stack.callback(table.close)
            if scaled:
                values *= (2. ** (codes.int() - 127)).repeat_interleave(32, dim=1)
            return table, values.to(output)

        yield make


@pytest.mark.parametrize("source,output", [(torch.bfloat16, torch.bfloat16), (torch.float32, torch.float32),
                                           (torch.float32, torch.float64), (torch.float8_e4m3fn, torch.bfloat16)])
def test_one_batch_across_shards_and_prefetched_subsets(make_table, source, output):
    table, expected = make_table(source=source, output=output)
    table.forward = partial(table.forward, submit_read=lambda *_: pytest.fail("submitted a Python read"))
    ids = torch.tensor([[5, 1, 0], [2, 5, 3]])
    before = io_rs.calls["pread_batch"]
    assert torch.equal(table(ids).view(torch.uint8), expected[ids].view(torch.uint8))
    assert io_rs.calls["pread_batch"] == before + 1
    budget = 5 * (8 + 64 * source.itemsize + (2 if source == torch.float8_e4m3fn else 0))
    with table.draw_cache(max_bytes=budget) as cache:
        assert table.prefetch(iter(ids))
        assert cache.bytes_cached == budget
        for subset in (ids[1], ids[:, ::2], ids.flip(0), ids[0, 2]):
            assert torch.equal(table(subset).view(torch.uint8), expected[subset].view(torch.uint8))
        assert (cache.hits, cache.misses) == (4, 1)
        assert io_rs.calls["pread_batch"] == before + 2
    assert cache.bytes_cached == 0


def test_prefetch_checks_ids_and_budget_before_reading(make_table):
    table, expected = make_table()
    ids = torch.tensor([0, 3, 4])
    before = io_rs.calls["pread_batch"]
    with table.draw_cache(max_bytes=3 * (64 * 4 + 8) - 1) as cache:
        assert not table.prefetch(ids)
        for bad in (torch.tensor([float("nan")]), ids.float()):
            with pytest.raises(TypeError, match="integers"):
                table(bad)
        assert io_rs.calls["pread_batch"] == before
        assert torch.equal(table(ids), expected[ids])
        assert cache.bytes_cached == 0
        assert io_rs.calls["pread_batch"] == before + 1


def test_automatic_replay_of_interleaved_batches(make_table):
    table, expected = make_table(source=torch.float8_e4m3fn)
    first, second = torch.tensor([1, 4, 1]), torch.tensor([2, 5, 3])
    before = io_rs.calls["pread_batch"]
    with row_embedding_draw_cache(torch.nn.Sequential(table), max_bytes=5 * (8 + 64 + 2)) as cache:
        for ids in (first, second, first.flip(0), second.flip(0)):
            assert torch.equal(table(ids), expected[ids])
        assert io_rs.calls["pread_batch"] == before + 2
        assert (cache.hits, cache.misses, cache.bytes_cached) == (2, 2, 370)
    assert cache.bytes_cached == 0


def test_model_draw_budget_and_release_on_failure(make_table, monkeypatch):
    table, expected = make_table()
    other, _ = make_table("other")
    model = torch.nn.ModuleList([table, other])
    ids = torch.tensor([2, 0, 2])
    large = torch.arange(6)
    budget = 2 * (8 + 64 * 4)
    refs = []
    read = table._read_rows

    def observe(unique):
        buffers = read(unique)
        refs.extend(map(weakref.ref, buffers))
        return buffers

    monkeypatch.setattr(table, "_read_rows", observe)
    before = io_rs.calls["pread_batch"]
    with pytest.raises(IndexError, match="outside"):
        with row_embedding_draw_cache(model, max_bytes=budget) as cache:
            assert torch.equal(table(ids), expected[ids])
            assert refs[0]() is not None
            for _ in range(2):
                assert torch.equal(table(large), expected)
                assert torch.equal(other(ids), expected[ids])
                assert cache.bytes_cached == budget
            assert torch.equal(table(ids.flip(0)), expected[ids.flip(0)])
            assert (cache.hits, cache.misses) == (1, 5)
            assert io_rs.calls["pread_batch"] == before + 5
            table(torch.tensor([6]))
    assert cache.bytes_cached == 0 and all(ref() is None for ref in refs)
    assert torch.equal(table(ids), expected[ids])
    assert io_rs.calls["pread_batch"] == before + 6


@pytest.mark.parametrize("file", ["table0", "table1.scale", "table.json"])
@pytest.mark.parametrize("phase", ["before", "during", "replay"])
def test_unchanged_fences_survive_batching_and_replay(make_table, tmp_path, monkeypatch, file, phase):
    table, _ = make_table(source=torch.float8_e4m3fn)
    ids = torch.tensor([0, 5])
    path = tmp_path / file
    batch = io_rs.pread_batch

    def change():
        path.write_bytes(b"x")

    def mutate(buffers, spans):
        batch(buffers, spans)
        change()

    before = io_rs.calls["pread_batch"]
    with row_embedding_draw_cache([table]) as cache:
        if phase == "replay":
            table.prefetch(ids)
            ids = ids[:1]  # the other shard must still authenticate
            change()
        elif phase == "during":
            monkeypatch.setattr(io_rs, "pread_batch", mutate)
        else:
            change()
        with pytest.raises(RuntimeError, match="metadata changed" if file.endswith("json") else "shard changed"):
            table(ids)
        assert io_rs.calls["pread_batch"] == before + (phase != "before")
        assert cache.hits == 0
        if phase != "replay":
            assert cache.bytes_cached == 0


def test_cache_identity_and_scalar_results_are_private(make_table):
    table, expected = make_table()
    row = torch.tensor(2)
    with table.draw_cache():
        table(row).zero_()
        assert torch.equal(table(row), expected[2])
        table.tensor_names.add("new.weight")
        with pytest.raises(RuntimeError, match="identity changed"):
            table(row)
