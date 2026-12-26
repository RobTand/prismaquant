"""Check exact raw-row replay. Each case uses at most four readers and 1 MiB of tensor data."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import partial
from threading import Event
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
        for bad in (torch.tensor([float("nan")]), ids.float(), ids.bool(), ids.cfloat()):
            with pytest.raises(TypeError, match="integers"):
                table(bad)
        for bad in (torch.tensor([-1]), torch.tensor([2**64 - 1], dtype=torch.uint64)):
            with pytest.raises(IndexError, match="outside"):
                table.prefetch(bad)
        assert io_rs.calls["pread_batch"] == before
        assert torch.equal(table(ids), expected[ids])
        assert cache.bytes_cached == 0
        assert io_rs.calls["pread_batch"] == before + 1


@pytest.mark.parametrize("dtype", [torch.bool, torch.float32, torch.complex64])
def test_prefetch_checks_each_part_before_promotion(make_table, dtype):
    table, _ = make_table()
    with table.draw_cache() as cache:
        with pytest.raises(TypeError, match="embedding row IDs must be integers"):
            table.prefetch([torch.tensor([True], dtype=dtype), torch.tensor([1])])
        assert cache.bytes_cached == cache.misses == 0


@pytest.mark.parametrize("prefetch", [False, True])
def test_integer_width_does_not_change_cache_identity(make_table, prefetch):
    table, expected = make_table()
    ids = torch.tensor([4, 1, 4], dtype=torch.int32)
    with table.draw_cache(max_bytes=528) as cache:
        if prefetch:
            assert table.prefetch([ids[:1].byte(), ids[1:].short(), ids.int()])
        else:
            assert torch.equal(table(ids), expected[ids])
        assert torch.equal(table(ids.long()), expected[ids])
        assert (cache.hits, cache.misses, cache.bytes_cached) == (1, 1, 528)


@contextmanager
def _paused(monkeypatch, owner, method, call, ids):
    entered, resume = Event(), Event()
    original = getattr(owner, method)

    def pause(*args):
        entered.set()
        assert resume.wait(60)
        return original(*args)

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with monkeypatch.context() as patch:
                patch.setattr(owner, method, pause)
                pending = pool.submit(call, ids)
                assert entered.wait(60)
            yield pending
        finally:
            resume.set()


@pytest.mark.parametrize("boundary", ["lookup", "_read_rows"])
@pytest.mark.parametrize("prefetch", [False, True])
def test_teardown_during_lookup(make_table, monkeypatch, boundary, prefetch):
    table, expected = make_table()
    ids = torch.tensor([5, 2])
    with ExitStack() as draw:
        cache = draw.enter_context(table.draw_cache())
        batches = cache._entries[table][1]
        owner = cache if boundary == "lookup" else table
        with _paused(monkeypatch, owner, boundary, table.prefetch if prefetch else table, ids) as pending:
            draw.close()
    if prefetch:
        with pytest.raises(RuntimeError, match="active draw cache"):
            pending.result()
    else:
        assert torch.equal(pending.result(), expected[ids])
    assert cache.bytes_cached == 0 and not cache._entries and not batches and table._draw_cache is None


@pytest.mark.parametrize("same", [False, True])
def test_concurrent_prefetch_checks_the_published_draw(make_table, monkeypatch, same):
    table, expected = make_table()
    ids = torch.tensor([1, 4])
    with table.draw_cache(max_bytes=528) as cache:
        with _paused(monkeypatch, table, "_read_rows", table.prefetch, ids.int() if same else ids + 1) as pending:
            assert table.prefetch(ids)
        if same:
            assert pending.result()
        else:
            with pytest.raises(ValueError, match="a different draw is already prefetched for this table"):
                pending.result()
        assert torch.equal(table(ids.flip(0)), expected[ids.flip(0)])
        assert (cache.hits, cache.misses, cache.bytes_cached) == (1, 2, 528)


@pytest.mark.parametrize("same", [False, True])
@pytest.mark.parametrize("prefetch_first", [False, True])
def test_lookup_and_prefetch_compete_for_last_row(make_table, monkeypatch, prefetch_first, same):
    table, expected = make_table()
    first, second = torch.tensor([2]), torch.tensor([2 if same else 5])
    with table.draw_cache(max_bytes=264) as cache:
        with _paused(monkeypatch, table, "_read_rows", table if prefetch_first else table.prefetch, second) as pending:
            if prefetch_first:
                assert table.prefetch(first)
            else:
                assert torch.equal(table(first), expected[first])
        if prefetch_first:
            assert torch.equal(pending.result(), expected[second])
        else:
            assert pending.result() is same
        assert torch.equal(table(first), expected[first])
        assert (cache.hits, cache.misses, cache.bytes_cached) == (1, 2, 264)


def test_prefetch_reuses_exact_batch(make_table):
    table, expected = make_table()
    ids = torch.tensor([1, 4])
    with table.draw_cache(max_bytes=528) as cache:
        assert torch.equal(table(ids), expected[ids])
        assert table.prefetch(ids.int())
        assert torch.equal(table(ids[:1]), expected[ids[:1]])
        assert (cache.hits, cache.misses, cache.bytes_cached) == (2, 1, 528)


@pytest.mark.parametrize("rows", [[], [1, 4]])
def test_prefetch_cannot_cross_draws(make_table, rows):
    table, _ = make_table()
    with ExitStack() as draw, ExitStack() as replacement:
        cache = draw.enter_context(table.draw_cache())

        def parts():
            draw.close()
            replacement.enter_context(table.draw_cache())
            yield torch.tensor(rows, dtype=torch.int32)

        with pytest.raises(RuntimeError, match="active draw cache"):
            table.prefetch(parts())
        assert cache.bytes_cached == table._draw_cache.bytes_cached == 0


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
