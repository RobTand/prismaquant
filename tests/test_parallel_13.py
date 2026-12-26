"""Work package 13: parallel export and packaging give the bytes, the order and the refusals of one worker.

Each test controls the completion order with events and barriers. No test sleeps or reads a clock: a timeout only
bounds a test that would otherwise hang.
"""
import concurrent.futures
import hashlib
import json
import logging
import re
import resource
import threading
from collections import Counter
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from prismaquant import export_native_compressed as export
from prismaquant import footprint, gpu_guard, io_engine, io_spans, layer_streaming
from prismaquant import native_render_codec as codec
from prismaquant import pact_campaign_offload as offload
from prismaquant import pact_campaign_package as package
from prismaquant import source_prefetch, staged_tier_policy
from prismaquant import tessera_export_lane as lane
from prismaquant.bound_checkpoint import BoundCheckpoint, open_bound_checkpoint
from prismaquant.export_partition import dispatch_partitions, whole_layer_partitions
from prismaquant.model_profiles import DefaultProfile
from prismaquant.native_render_levers import NativeRenderLevers
from prismaquant.pact_checkpoint_files import checked_tensor_header, pinned_shard_identities
from prismaquant.production_weight_cache import ProductionWeightCache
from tests.dag_fixtures.export_buffer_resume import _export_fixture, export_sources  # noqa: F401 -- a fixture

GIB, MIB = 1024**3, 1024**2
WAIT = 60


@pytest.fixture
def engine(monkeypatch):
    """Install an IO engine of a given width. The default is wide enough for every reversed completion below."""
    engines = []

    def install(width=8):
        engine = io_engine.IOEngine()
        engine.width = width
        engines.append(engine)
        monkeypatch.setattr(io_engine, "ENGINE", engine)
        return engine

    install()
    yield install
    for engine in engines:
        if engine._pool is not None:
            engine._pool.shutdown()


class Load:
    """Count the calls and the bytes in flight."""

    def __init__(self):
        self.lock, self.calls, self.held, self.most_calls, self.most_held = threading.Lock(), 0, 0, 0, 0

    def __call__(self, weight=0):
        load = self

        class Call:
            def __enter__(self):
                with load.lock:
                    load.calls, load.held = load.calls + 1, load.held + weight
                    load.most_calls, load.most_held = max(load.most_calls, load.calls), max(load.most_held, load.held)

            def __exit__(self, *_exc):
                with load.lock:
                    load.calls, load.held = load.calls - 1, load.held - weight
        return Call()


class Reversed:
    """Let call ``i`` of ``count`` end only after call ``i + 1`` ends."""

    def __init__(self, count):
        self.done = [threading.Event() for _ in range(count + 1)]
        self.done[count].set()
        self.order = []

    def __call__(self, index, fn, *args, **kwargs):
        assert self.done[index + 1].wait(WAIT), "the calls did not run together"
        try:
            return fn(*args, **kwargs)
        finally:
            self.order.append(index)
            self.done[index].set()


class Quiet(OSError):
    """An exception that is false. ``Future.result`` drops it (CPython gh-132063)."""

    def __bool__(self):
        return False


def release_on_wait(monkeypatch, owner):
    """Give an event that ``owner`` sets only when it waits for work in flight.

    Work that holds this event ends before a raise only if the raising code joined it.
    """
    release = threading.Event()

    def join(futures, **kwargs):
        if futures:
            release.set()
        return wait(futures, **kwargs)

    monkeypatch.setattr(owner, "wait", join)
    return release


def refuse_submit(pool, index, started):
    """Let ``pool`` refuse its submission ``index`` after ``started``. Return the futures that it accepted."""
    submit, futures = pool.submit, []

    def refuse(fn, *args):
        if len(futures) == index:
            assert started.wait(WAIT)
            raise RuntimeError("submission refused")
        futures.append(submit(fn, *args))
        return futures[-1]

    pool.submit = refuse
    return futures


# --- the byte-bounded window ------------------------------------------------------------------------------------

def test_io_pool_window_holds_the_byte_budget_and_the_item_order(engine):
    load, together = Load(), threading.Barrier(2, timeout=WAIT)
    weights = [4, 4, 1, 2, 9, 3, 30, 5, 5, 0]

    def call(item):
        index, weight = item
        with load(weight):
            if index < 2:
                together.wait()  # The budget admits both calls at once.
            if weight == 30:
                assert load.calls == 1  # Larger than the budget: it runs alone.
            return index

    assert offload.each_on_io_pool(call, enumerate(weights), weigh=lambda item: item[1], budget=10) == list(range(10))
    assert load.most_held == 30 and load.calls == load.held == 0
    assert offload.each_on_io_pool(call, [], weigh=int) == []
    load = Load()
    small = [weight for weight in weights if weight < 30]

    def hold(weight):
        with load(weight):
            return weight

    assert offload.each_on_io_pool(hold, small * 20, weigh=int, budget=10) == small * 20
    assert load.most_held <= 10


def test_io_pool_window_blocks_the_submission_not_only_the_run(engine):
    submitted, release = [], threading.Event()
    pool = engine(8)
    submit, third = pool.submit, threading.Event()

    def record(fn, item):
        submitted.append(item)
        if item == 2:
            third.set()
        return submit(fn, item)

    pool.submit = record
    started = threading.Barrier(3, timeout=WAIT)

    def call(item):
        if item < 2:
            started.wait()
            assert release.wait(WAIT)

    caller = threading.Thread(target=offload.each_on_io_pool, args=(call, range(3)),
                              kwargs=dict(weigh=lambda _: 5, budget=10))
    caller.start()
    started.wait()
    assert submitted == [0, 1] and not third.is_set()  # Both calls hold their bytes until the release.
    release.set()
    caller.join(WAIT)
    assert not caller.is_alive() and submitted == [0, 1, 2]


@pytest.mark.parametrize("options", [dict(limit=2), dict(limit=0), dict(weigh=lambda _: 65 * MIB)])
def test_io_pool_call_limits(engine, monkeypatch, options):
    monkeypatch.setattr(io_spans, "mem_available_bytes", lambda: 0)  # Below the headroom: a large call runs alone.
    load = Load()

    def call(item):
        with load():
            return item

    assert offload.each_on_io_pool(call, range(1, 60), **options) == list(range(1, 60))
    assert load.most_calls <= max(1, options.get("limit", 1))


@pytest.mark.parametrize("available, weight", [(16 * GIB + 100 * MIB, 50 * MIB), (0, 32 * MIB)])
def test_io_pool_default_budget_is_the_memory_above_the_headroom(engine, monkeypatch, available, weight):
    monkeypatch.setattr(io_spans, "mem_available_bytes", lambda: available)
    load, together = Load(), threading.Barrier(2, timeout=WAIT)

    def call(weight):
        with load(weight):
            together.wait()

    offload.each_on_io_pool(call, [weight] * 4, weigh=int)
    assert load.most_held == 2 * weight  # Short of memory, the floor is 8 MiB for each of the 8 threads.


def test_io_pool_runs_every_item_and_raises_the_first_failure_in_item_order(engine):
    later, ran = threading.Event(), []

    def call(item):
        ran.append(item)
        if item == 1:
            assert later.wait(WAIT)
            raise OSError("first in item order")
        if item == 2:
            later.set()
            raise ValueError("first in time")

    with pytest.raises(OSError, match="first in item order"):
        offload.each_on_io_pool(call, range(40), weigh=lambda _: 1, budget=3)
    assert sorted(ran) == list(range(40))
    ran.clear()

    def refuse(item):
        if item == 39:
            raise FileNotFoundError(item)
        return 1

    with pytest.raises(FileNotFoundError):
        offload.each_on_io_pool(call, range(40), weigh=refuse)
    assert ran == []  # A size that cannot be read stops the batch before its first call.


@pytest.mark.parametrize("weigh", [lambda item: item, lambda item: None if item < 0 else item])
def test_io_pool_refuses_an_invalid_weight_before_the_first_call(engine, weigh):
    ran = []
    with pytest.raises((ValueError, TypeError)):
        offload.each_on_io_pool(ran.append, [8, 17, -9], weigh=weigh, budget=8)
    assert ran == []


def test_io_pool_joins_its_calls_when_a_submission_is_refused(engine, monkeypatch):
    release, started = release_on_wait(monkeypatch, offload), threading.Event()
    futures = refuse_submit(io_engine.ENGINE, 1, started)
    with pytest.raises(RuntimeError, match="submission refused"):
        offload.each_on_io_pool(lambda _: (started.set(), release.wait(WAIT)), range(3))
    assert len(futures) == 1 and futures[0].done()


def test_io_pool_joins_its_calls_after_an_interrupt(engine, monkeypatch):
    release, waits, ended = threading.Event(), [], []

    def interrupted(futures, **kwargs):
        waits.append(len(futures))
        if len(waits) == 1:
            raise KeyboardInterrupt
        release.set()
        return wait(futures, **kwargs)

    monkeypatch.setattr(offload, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        offload.each_on_io_pool(lambda item: release.wait(WAIT) and ended.append(item), range(3))
    assert sorted(ended) == [0, 1, 2] and waits == [3, 3]


def test_io_pool_raises_a_false_exception(engine):
    def fail(item):
        if item == 1:
            raise Quiet("a failed copy")

    with pytest.raises(Quiet, match="a failed copy"):
        offload.each_on_io_pool(fail, range(3))


@pytest.mark.parametrize("error", [OSError, RuntimeError])
def test_io_pool_budget_is_the_floor_when_free_memory_cannot_be_read(engine, monkeypatch, error):
    def unreadable():
        raise error("no MemAvailable")

    monkeypatch.setattr(io_spans, "mem_available_bytes", unreadable)
    load, together = Load(), threading.Barrier(2, timeout=WAIT)

    def call(weight):
        with load(weight):
            together.wait()

    offload.each_on_io_pool(call, [32 * MIB] * 4, weigh=int)
    assert load.most_held == 64 * MIB


@pytest.mark.parametrize("width, items", [(1, 1), (2, 2), (4, 2)])
def test_io_pool_refuses_a_call_from_its_own_threads(engine, width, items):
    engine(width)
    ran = []

    def nested(item):
        return offload.each_on_io_pool(ran.append, [item])

    with pytest.raises(RuntimeError, match="IO pool thread"):
        offload.each_on_io_pool(nested, range(items))
    with pytest.raises(RuntimeError, match="IO pool thread"):
        dispatch_partitions(_census(), PRODUCER, lambda partition, count: nested(count), map_fn=offload.each_on_io_pool)
    assert ran == []


def test_io_pool_limit_never_exceeds_four_calls_for_each_thread(engine):
    pool, full, most, futures = engine(2), threading.Event(), [], []
    submit = pool.submit

    def count(fn, item):
        futures.append(submit(fn, item))
        most.append(sum(not future.done() for future in futures))
        if len(futures) == 8:
            full.set()
        return futures[-1]

    pool.submit = count
    offload.each_on_io_pool(lambda _: full.wait(WAIT), range(40), limit=1 << 18)
    assert max(most) == 8


def test_file_weight_leaves_each_refusal_to_the_call(tmp_path):
    path, link = tmp_path / "file", tmp_path / "link"
    path.write_bytes(b"12345")
    link.symlink_to(path)
    (tmp_path / "broken").symlink_to(tmp_path / "absent")
    assert offload.file_weight(path) == offload.file_weight(link) == 5  # ``freeze_file`` also follows a link.
    for name in ("absent", "broken", ".", "nul\0byte"):
        assert offload.file_weight(tmp_path / name) == 0


# --- shard identities -------------------------------------------------------------------------------------------

@pytest.fixture
def mtp_source(tmp_path):
    names = [f"mtp-{i}.safetensors" for i in range(4)]
    for root, sign in (("model", 1), ("update", -1)):
        (tmp_path / root).mkdir()
        for i, name in enumerate(names):
            save_file({f"mtp.{i}.a": sign * torch.arange(40 * (i + 1), dtype=torch.float16),
                       f"mtp.{i}.b": torch.full((3, i + 1), sign, dtype=torch.bfloat16)}, tmp_path / root / name)
    files = {name: hashlib.sha256((tmp_path / "update" / name).read_bytes()).hexdigest() for name in names}
    return dict(model=str(tmp_path / "model")), dict(directory="update", revision="r", files=files)


@pytest.mark.parametrize("width", [1, 2, 8])
def test_mtp_shard_identities_equal_the_serial_reads(tmp_path, engine, monkeypatch, mtp_source, width):
    from prismaquant import pact_checkpoint_files

    plan, override = mtp_source
    serial = {}
    for name, digest in override["files"].items():
        header = checked_tensor_header(str(tmp_path / "model" / name))[0]
        header.pop("__metadata__", None)
        serial |= pinned_shard_identities(tmp_path / "update" / name, digest, header)
    engine(width)
    order = Reversed(len(override["files"]))
    names = list(override["files"])
    if width == 8:
        monkeypatch.setattr(pact_checkpoint_files, "pinned_shard_identities", lambda path, *args: order(
            names.index(path.name), pinned_shard_identities, path, *args))
    copy = tmp_path / "copy"
    copy.mkdir()
    stamp, mapping, identities = offload.read_mtp_source(plan, tmp_path, override, copy=copy)
    assert list(identities.items()) == list(serial.items()) and list(mapping) == list(serial)
    assert stamp["files"] == override["files"] and order.order == ([3, 2, 1, 0] if width == 8 else [])
    for name in names:
        assert (copy / name).read_bytes() == (tmp_path / "update" / name).read_bytes()
        assert (copy / name).stat().st_mode & 0o777 == 0o444


def test_mtp_shard_identities_refuse_the_first_damaged_file(tmp_path, engine, mtp_source):
    plan, override = mtp_source
    for name in ("mtp-1.safetensors", "mtp-3.safetensors"):
        path = tmp_path / "update" / name
        path.write_bytes(path.read_bytes()[:-1] + b"?")
    with pytest.raises(ValueError, match="file identity differs for mtp-1.safetensors"):
        offload.read_mtp_source(plan, tmp_path, override)
    (tmp_path / "update" / "mtp-0.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        offload.read_mtp_source(plan, tmp_path, override)


def test_mtp_shard_identities_report_a_damaged_file_before_a_later_missing_file(tmp_path, engine, mtp_source):
    plan, override = mtp_source
    path = tmp_path / "update" / "mtp-0.safetensors"
    path.write_bytes(path.read_bytes()[:-1] + b"?")
    (tmp_path / "update" / "mtp-1.safetensors").unlink()
    with pytest.raises(ValueError, match="file identity differs for mtp-0.safetensors"):
        offload.read_mtp_source(plan, tmp_path, override)


# --- packaged shards --------------------------------------------------------------------------------------------

def _rows(tmp_path, count=5):
    source = tmp_path / "source.bin"
    source.write_bytes(bytes(range(256)) * 40)
    rows = []
    for i in range(count):
        parts = {f"w.{i}.z": (dict(dtype="U8", shape=[100 + i]), (str(source), i, 100 + 2 * i)),
                 f"w.{i}.a": (dict(dtype="BF16", shape=[4, 8]), (str(source), 1000 * i, 1000 * i + 64))}
        rows.append((f"shard-{i}.safetensors", parts,
                     dict(modules={f"m{i}": dict(container_bytes=64)}, groups={"g": i}, role_units={"u": i})))
    return rows


def _package(root, rows):
    root.mkdir()
    recipe = {"kept": {}}
    return recipe, package._put_shards(root, recipe, rows)


@pytest.mark.parametrize("width", [1, 2, 8])
def test_packaged_shards_equal_the_serial_shards(tmp_path, engine, monkeypatch, width):
    rows = _rows(tmp_path)
    serial, recipe = tmp_path / "serial", {"kept": {}}
    serial.mkdir()
    frozen = {name: package._put_shard(serial, recipe, name, parts, **options) for name, parts, options in rows}
    engine(width)
    if width == 8:
        order, stable = Reversed(len(rows)), package._stable_shard
        monkeypatch.setattr(package, "_stable_shard", lambda path, parts: order(
            int(path.stem[-1]), stable, path, parts))
    parallel = _package(tmp_path / "parallel", rows)
    assert json.dumps(parallel) == json.dumps((recipe, frozen))  # Values and key order.
    for name, record in frozen.items():
        raw = (tmp_path / "parallel" / name).read_bytes()
        assert raw == (serial / name).read_bytes() and hashlib.sha256(raw).hexdigest() == record["sha256"]
        assert (tmp_path / "parallel" / name).stat().st_mode & 0o777 == 0o444


def test_a_failed_packaged_shard_leaves_no_recipe_entry(tmp_path, engine):
    rows = _rows(tmp_path)
    for i in (1, 3):
        record, (path, begin, _) = rows[i][1][f"w.{i}.z"]
        rows[i][1][f"w.{i}.z"] = record, (path, begin, 1 << 20)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / rows[3][0]).write_bytes(b"")  # Shard 3 fails with another error, at its open.
    recipe = {}
    with pytest.raises(ValueError, match="short tensor read"):
        package._put_shards(tmp_path / "out", recipe, rows)
    assert recipe == {}


def test_packaged_shards_stay_within_the_file_descriptors(tmp_path, engine, monkeypatch):
    monkeypatch.setattr(resource, "getrlimit", lambda _: (8, 8))  # Two files for each call: at most two calls.
    load, stable = Load(), package._stable_shard

    def count(path, parts):
        with load():
            return stable(path, parts)

    monkeypatch.setattr(package, "_stable_shard", count)
    _package(tmp_path / "out", _rows(tmp_path))
    assert load.most_calls <= 2


def test_packaged_shards_run_together_without_a_descriptor_limit(tmp_path, engine, monkeypatch):
    monkeypatch.setattr(resource, "getrlimit", lambda _: (resource.RLIM_INFINITY,) * 2)
    together, stable = threading.Barrier(5, timeout=WAIT), package._stable_shard

    def meet(path, parts):
        together.wait()
        return stable(path, parts)

    monkeypatch.setattr(package, "_stable_shard", meet)
    assert len(_package(tmp_path / "out", _rows(tmp_path))[1]) == 5


@pytest.mark.parametrize("sources, limit", [(8, 16), (7, 16)])
def test_a_packaged_shard_with_too_many_sources_is_refused_before_a_write(tmp_path, engine, monkeypatch, sources, limit):
    monkeypatch.setattr(resource, "getrlimit", lambda _: (limit, limit))
    rows, wide = _rows(tmp_path, 2), {}
    for i in range(sources):
        (tmp_path / f"s{i}").write_bytes(b"x")
        wide[f"t{i}"] = dict(dtype="U8", shape=[1]), (str(tmp_path / f"s{i}"), 0, 1)
    rows.append(("wide.safetensors", wide, {}))
    out, recipe = tmp_path / "out", {}
    out.mkdir()
    if 1 + sources <= limit // 2:
        assert len(package._put_shards(out, recipe, rows)) == len(recipe) == 3
        return
    with pytest.raises(ValueError, match="wide.safetensors needs 9 open files"):
        package._put_shards(out, recipe, rows)
    assert recipe == {} and list(out.iterdir()) == []


@pytest.mark.parametrize("name, patterns, refusal", [
    ("../escape.safetensors", None, "invalid or conflicting PLE shard name"),
    ("ple-00001.safetensors", ["ngram_embedding"], "invalid offload file at")])
def test_a_table_with_a_broken_link_keeps_its_own_refusal(tmp_path, engine, name, patterns, refusal):
    save_file({"base.w": torch.zeros(4, 4, dtype=torch.bfloat16)}, tmp_path / "base.safetensors")
    header, start, _ = checked_tensor_header(str(tmp_path / "base.safetensors"))
    begin, end = header["base.w"]["data_offsets"]
    shared = {"base.w": (header["base.w"], (str(tmp_path / "base.safetensors"), start + begin, start + end))}
    (tmp_path / "link").symlink_to(tmp_path / "absent")
    table = "model.ngram_embedding.weight"
    plan = dict(shared_files=dict(weight_map={table: name}, files={name: dict(source=str(tmp_path / "link"), sha256="0" * 64)}),
                fixed_source_bytes={"base.w": end - begin, table: 32}, **(dict(file_backed_tables=patterns) if patterns else {}))
    (tmp_path / "out").mkdir()
    identity = ["BF16", [4, 4], "0" * 64]
    with pytest.raises(ValueError, match=refusal):
        package._components(0, tmp_path / "out", {}, plan, shared, {"base.w": "base.safetensors"}, set(), set(),
                            dict(model_type="llama"), [], {"base.w": identity, table: identity})


def test_revisions_generate_the_loader_once_for_each_selection(tmp_path, engine):
    root, output = tmp_path / "catalog", tmp_path
    root.mkdir()
    for name in (package.INDEX, package.SENSITIVITY, package.SERVING, "a.safetensors", "b.safetensors"):
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_text(name)
    record = lambda name: dict(bytes=len(name), sha256=hashlib.sha256(name.encode()).hexdigest())
    generated = Counter()

    def write_checkpoint(choice, recipe, target):
        generated[choice.shards] += 1
        (target / "config.json").write_text(json.dumps(choice.shards))
        return ["config.json"]

    catalog = SimpleNamespace(
        shards={name: record(name) for name in ("a.safetensors", "b.safetensors")}, table=dict(assets={}), index={},
        write_checkpoint=write_checkpoint, revision_metadata=lambda name, choice: {"README.md": name.encode()},
        selected_files=lambda choice: {name: record(name) for name in choice.shards})
    one, two = (SimpleNamespace(shards=(name,), vision=False, mtp=False) for name in catalog.shards)
    choices = {"main": one, "r1": one, "r2": two, "r3": SimpleNamespace(**vars(one))}
    package._publish_revisions(output, root, catalog, dict(shards={name: dict(modules={}) for name in catalog.shards}),
                               choices, (), tmp_path, {}, None)
    assert generated == {("a.safetensors",): 1, ("b.safetensors",): 1}
    assert (output / "main" / "config.json").samefile(output / "r1" / "config.json")
    assert (output / "main" / "config.json").samefile(output / "r3" / "config.json")
    assert (output / "r2" / "config.json").read_text() == '["b.safetensors"]'
    revisions = json.loads((output / package.UPLOAD_PLAN).read_text())["revisions"]
    assert revisions["r1"]["config.json"] == revisions["r3"]["config.json"] != revisions["r2"]["config.json"]


# --- the native shard writer ------------------------------------------------------------------------------------

@pytest.fixture
def memory(monkeypatch):
    monkeypatch.setattr(export, "_host_mem_available_bytes", lambda: 1 << 50)
    monkeypatch.setattr(export, "gc", SimpleNamespace(collect=lambda: 0))


def _batches():
    shared = torch.arange(24, dtype=torch.float32)
    return [{"b.weight": shared[:8], "a.weight": shared[8:16], "tied.weight": shared[:8]},
            {"é.weight": torch.arange(100, dtype=torch.int8), "c.weight": torch.ones(3, 5, dtype=torch.bfloat16).t()},
            {"d.weight": torch.zeros(0), "e.weight": torch.arange(9, dtype=torch.float32)},
            {"f.weight": torch.arange(6, dtype=torch.int8)}]


def _export(root, writers, batches=None):
    writer = export.IncrementalSafetensorsWriter(root, 40, writers=writers)
    for batch in batches or _batches():
        writer.add_tensors(batch)
    writer.finalize()
    return {path.name: path.read_bytes() for path in root.iterdir()}


def _serial_shards(batches, limit):
    """The shard plan and bytes, from the rule and ``save_file`` alone."""
    shards, current, size = [], {}, 0
    for batch in batches:
        for key in sorted(batch):
            tensor = batch[key]
            if current and size + tensor.numel() * tensor.element_size() > limit:
                shards.append(current)
                current, size = {}, 0
            current[key] = tensor.detach().clone().contiguous()
            size += tensor.numel() * tensor.element_size()
            if size >= limit:
                shards.append(current)
                current, size = {}, 0
    return shards + [current] * bool(current)


@pytest.mark.parametrize("writers", [1, 2, 8])
def test_native_shards_do_not_depend_on_the_writers(tmp_path, engine, monkeypatch, memory, writers):
    plan = _serial_shards(_batches(), 40)
    count = len(plan)
    assert count > 4
    expected = {}
    for i, tensors in enumerate(plan, start=1):
        save_file(tensors, tmp_path / "one", metadata={"format": "pt"})
        expected[f"model-{i:05d}-of-{count:05d}.safetensors"] = (tmp_path / "one").read_bytes()
    mode = (tmp_path / "one").stat().st_mode
    order, save = Reversed(count), save_file
    if writers == 8:
        monkeypatch.setattr(export, "save_file", lambda tensors, path, **kw: order(
            int(Path(path).name[7:12]) - 1, save, tensors, path, **kw))
    written = _export(tmp_path / "out", writers)
    index = json.loads(written.pop("model.safetensors.index.json"))
    assert written == expected and {(tmp_path / "out" / name).stat().st_mode for name in written} == {mode}
    assert list(index["weight_map"].items()) == [(key, name) for name, tensors in zip(expected, plan) for key in tensors]
    assert order.order == (list(reversed(range(count))) if writers == 8 else [])


def test_native_shard_queue_is_bounded(tmp_path, engine, monkeypatch, memory):
    load, together, sealed = Load(), threading.Barrier(2, timeout=WAIT), []

    def save(tensors, path, **kw):
        sealed.append(Path(path).name)
        with load():
            if len(sealed) <= 2:
                together.wait()  # Two writers work while the caller fills the next shard.
            save_file(tensors, path, **kw)

    monkeypatch.setattr(export, "save_file", save)
    _export(tmp_path / "out", 2, [{f"{i:02d}": torch.full((10,), i, dtype=torch.float32)} for i in range(20)])
    assert load.most_calls == 2 and len(sealed) == 20


def test_native_writer_leaves_no_shard_in_flight_when_memory_is_short(tmp_path, engine, monkeypatch, memory):
    available = [16 * GIB + 40 + 40]  # The headroom, the shard in flight and the shard that the caller fills next.
    monkeypatch.setattr(export, "_host_mem_available_bytes", lambda: available[0])
    writer, release = export.IncrementalSafetensorsWriter(tmp_path / "out", 40), threading.Event()
    monkeypatch.setattr(export, "save_file", lambda *args, **kw: release.wait(WAIT) and save_file(*args, **kw))
    shard = torch.ones(10)
    writer.add_tensors({"a": shard})
    assert len(writer.in_flight) == 1  # The shard fits: the caller continues before the write ends.
    release.set()
    writer.join()
    available[0] -= 1
    for key in "bcd":
        writer.add_tensors({key: shard})
        assert writer.in_flight == {}
    writer.finalize()
    assert len(list((tmp_path / "out").glob("model-*-of-00004.safetensors"))) == 4


def test_native_writer_failure_publishes_nothing(tmp_path, engine, monkeypatch, memory):
    later = threading.Event()

    def save(tensors, path, **kw):
        name = Path(path).name
        if name == ".model-00002.safetensors.tmp":
            assert later.wait(WAIT)
            raise OSError("shard 2: no space")
        if name == ".model-00003.safetensors.tmp":
            later.set()
            raise OSError("shard 3: no space")
        save_file(tensors, path, **kw)

    monkeypatch.setattr(export, "save_file", save)
    out = tmp_path / "out"
    writer = export.IncrementalSafetensorsWriter(out, 40, writers=8)
    (out / "model.safetensors").write_bytes(b"earlier export")
    for key in "abc":
        writer.add_tensors({key: torch.ones(10)})
    writer.join()
    with pytest.raises(OSError, match="shard 2"):  # The first shard in order, not the first in time.
        writer.add_tensors({"d": torch.ones(10)})
    for _ in range(2):  # The failure stays: a caller cannot finalize after it.
        with pytest.raises(OSError, match="shard 2"):
            writer.finalize()
    assert all(future.done() for future in writer.in_flight)
    assert [path.name for path in out.iterdir() if not path.name.startswith(".")] == ["model.safetensors"]
    assert (out / "model.safetensors").read_bytes() == b"earlier export" and writer.weight_map == {}


def test_finalize_reports_a_failure_of_the_last_shard(tmp_path, engine, monkeypatch, memory):
    def save(tensors, path, **kw):
        save_file(tensors, path, **kw)
        if "c" in tensors:
            raise OSError("no space at the end")  # A complete file is present: only the error tells.

    monkeypatch.setattr(export, "save_file", save)
    writer = export.IncrementalSafetensorsWriter(tmp_path / "out", 40)
    writer.add_tensors({"a": torch.ones(10), "b": torch.ones(10), "c": torch.ones(1)})
    with pytest.raises(OSError, match="no space at the end"):
        writer.finalize()
    assert all(path.name.startswith(".") for path in (tmp_path / "out").iterdir())


def test_native_writer_refuses_a_reserved_name_that_appears(tmp_path, engine, memory):
    out = tmp_path / "out"
    writer = export.IncrementalSafetensorsWriter(out, 40)
    writer.add_tensors({"a": torch.ones(10)})
    (out / ".model-00002.safetensors.tmp").write_bytes(b"another writer")
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        writer.add_tensors({"b": torch.ones(10)})
    writer.join()
    assert (out / ".model-00002.safetensors.tmp").read_bytes() == b"another writer"
    with pytest.raises(ValueError, match="at least one"):
        export.IncrementalSafetensorsWriter(tmp_path / "none", 40, writers=0)


def held_writes(monkeypatch, release):
    """Hold each shard write until ``release``. Return the load and the names of the writes that ended."""
    load, ended = Load(), []

    def save(tensors, path, **kwargs):
        with load():
            assert release.wait(WAIT)
            save_file(tensors, path, **kwargs)
        ended.append(Path(path).name)

    monkeypatch.setattr(export, "save_file", save)
    return load, ended


def test_native_writer_owns_its_bytes_when_add_tensors_returns(tmp_path, engine, monkeypatch, memory):
    release = threading.Event()
    held_writes(monkeypatch, release)
    writer = export.IncrementalSafetensorsWriter(tmp_path / "out", 40, writers=8)
    buffer = torch.zeros(1000)
    for i in range(4):  # The caller loads each tensor into one buffer. The last one stays in the open shard.
        part = buffer[10 * i:10 * i + (10 if i < 3 else 2)]
        part.fill_(i + 1)
        writer.add_tensors({f"t{i}": part, f"t{i}.tied": part[:0]})
        buffer.fill_(-1)
    assert all(tensor.untyped_storage().nbytes() == writer._tensor_size(tensor) for tensor in writer.current.values())
    release.set()
    writer.finalize()
    for i in range(4):
        values = {key: tensor for path in (tmp_path / "out").glob("*.safetensors") for key, tensor in load_file(path).items()}
        assert torch.equal(values[f"t{i}"], torch.full((10 if i < 3 else 2,), i + 1.0))


@pytest.mark.parametrize("complete", [False, True])
def test_native_writer_never_publishes_a_shard_whose_exception_is_false(tmp_path, engine, monkeypatch, memory, complete):
    def save(tensors, path, **kwargs):
        save_file(tensors, path, **kwargs) if complete else Path(path).write_bytes(b"bad")
        if "b" in tensors:
            raise Quiet("the write failed")

    monkeypatch.setattr(export, "save_file", save)
    renames = []
    monkeypatch.setattr(export.os, "replace", lambda *paths: renames.append(paths))
    writer = export.IncrementalSafetensorsWriter(tmp_path / "out", 40, writers=8)
    writer.add_tensors({"a": torch.ones(10), "b": torch.ones(10)})
    writer.join()
    for call in (writer.finalize, writer.finalize, lambda: writer.add_tensors({"c": torch.ones(10)})):
        with pytest.raises(Quiet, match="the write failed"):
            call()
    assert renames == [] and writer.weight_map == {}


def test_native_writer_refuses_to_publish_a_cancelled_shard(tmp_path, engine, monkeypatch, memory):
    pool, release = engine(1), threading.Event()
    held_writes(monkeypatch, release)
    writer = export.IncrementalSafetensorsWriter(tmp_path / "out", 40, writers=8)
    writer.add_tensors({"a": torch.ones(10), "b": torch.ones(10)})
    assert pool.width == 1 and list(writer.in_flight)[1].cancel()  # Shard 1 holds the only thread.
    release.set()
    with pytest.raises(CancelledError):
        writer.finalize()
    assert all(path.name.startswith(".") for path in (tmp_path / "out").iterdir())


def test_two_native_writers_in_one_directory_cannot_share_a_name(tmp_path, engine, monkeypatch, memory):
    release = threading.Event()
    held_writes(monkeypatch, release)
    first, second = (export.IncrementalSafetensorsWriter(tmp_path / "out", 40) for _ in range(2))
    first.add_tensors({"a": torch.ones(10)})  # The file exists before its write starts.
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        second.add_tensors({"b": torch.zeros(10)})
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        second.finalize()
    release.set()
    first.finalize()
    assert [path.name for path in (tmp_path / "out").iterdir()] == ["model.safetensors"]
    published = load_file(tmp_path / "out" / "model.safetensors")
    assert published.keys() == {"a"} and torch.equal(published["a"], torch.ones(10))


def test_native_writer_checks_memory_before_it_starts_another_shard(tmp_path, engine, monkeypatch, memory):
    available = [1 << 50]
    monkeypatch.setattr(export, "_host_mem_available_bytes", lambda: available[0])
    load, ended = held_writes(monkeypatch, release_on_wait(monkeypatch, export))
    submit, before = io_engine.ENGINE.submit, []
    monkeypatch.setattr(io_engine.ENGINE, "submit", lambda *args: (before.append(list(ended)), submit(*args))[1])
    writer = export.IncrementalSafetensorsWriter(tmp_path / "out", 40)
    writer.add_tensors({"a": torch.ones(10)})
    assert len(writer.in_flight) == 1 and ended == []  # There was memory, so the caller continued.
    available[0] = 16 * GIB  # A layer took the memory while shard 1 is written.
    writer.add_tensors({"b": torch.ones(10)})
    assert before == [[], [".model-00001.safetensors.tmp"]] and load.most_calls == 1 and writer.in_flight == {}
    writer.finalize()


@pytest.mark.parametrize("fault", ["duplicate tensor key", "refusing to overwrite", "copy", "submission refused"])
def test_native_writer_joins_its_shards_before_it_refuses(tmp_path, engine, monkeypatch, memory, fault):
    _, ended = held_writes(monkeypatch, release_on_wait(monkeypatch, export))
    writer = export.IncrementalSafetensorsWriter(tmp_path / "out", 40, writers=8)
    writer.add_tensors({"a": torch.ones(10)})
    assert ended == [] and len(writer.in_flight) == 1
    if fault == "refusing to overwrite":
        (tmp_path / "out" / ".model-00002.safetensors.tmp").write_bytes(b"another writer")
    if fault == "submission refused":
        monkeypatch.setattr(io_engine.ENGINE, "submit", lambda *_: (_ for _ in ()).throw(RuntimeError(fault)))
    with pytest.raises((RuntimeError, AttributeError), match=None if fault == "copy" else fault):
        writer.add_tensors({"a" if fault == "duplicate tensor key" else "b": None if fault == "copy" else torch.ones(10)})
    assert ended == [".model-00001.safetensors.tmp"] and len(writer.tmp_shards) == 1


@pytest.mark.parametrize("fault", ["did not emit required persistent keys", "duplicate tensor key", "passthrough read"])
def test_export_joins_its_writers_when_it_fails_after_the_layers(tmp_path, engine, monkeypatch, memory, fault):
    source, recipe = tmp_path / "source", tmp_path / "layer_config.json"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(dict(
        model_type="gemma4", architectures=["Gemma4ForConditionalGeneration"],
        vision_config=dict(num_hidden_layers=1, hidden_size=32, head_dim=16, num_attention_heads=2,
                           num_key_value_heads=2))))
    vision = "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear"
    save_file({vision + ".weight": torch.ones(32, 32, dtype=torch.bfloat16) / 64}, source / "model.safetensors")
    recipe.write_text(json.dumps({vision: "FP8_E4M3"}))
    _, ended = held_writes(monkeypatch, release_on_wait(monkeypatch, export))

    def skeleton(*_, multimodal):
        model = owner = torch.nn.Module()
        for name in vision.split(".") if multimodal else ():
            owner.add_module(name, torch.nn.Module())
            owner = owner.get_submodule(name)
        if multimodal:
            owner.register_buffer("weight", torch.ones(32, 32))
        return model

    monkeypatch.setattr(export, "_native_export_skeleton", skeleton)
    monkeypatch.setattr(gpu_guard, "require_cuda_hot_path", lambda *a, **k: torch.device("cpu"))
    monkeypatch.setattr(export, "_ALLOCATOR_TARGET_PROFILE", "research")
    extra = {"model.vision_tower.extra": torch.ones(10)}

    def layers(*args, tensor_sink, **kwargs):
        if fault != "did not emit required persistent keys":
            tensor_sink(dict(extra))
        return {}, {}

    def passthrough(*args, **kwargs):
        if fault == "passthrough read":
            raise OSError(fault)
        return dict(extra)

    monkeypatch.setattr(export, "materialize_tensors_streaming", layers)
    monkeypatch.setattr(export, "_load_source_passthrough", passthrough)
    monkeypatch.setattr(export, "_filter_source_passthrough_against_materialized", lambda extra, *a, **k: extra)
    monkeypatch.setattr(export, "_apply_visual_recipe_quant", lambda extra, *a, **k: extra)
    with pytest.raises((ValueError, RuntimeError, OSError), match=fault):
        export.main(["--model", str(source), "--layer-config", str(recipe), "--output", str(tmp_path / "output"),
                     "--no-gptq", "--no-scale-sweep", "--shard-bytes", "40"])
    assert ended == [".model-00001.safetensors.tmp"] and not (tmp_path / "output").exists()


# --- the next layer's production-cache files --------------------------------------------------------------------

@pytest.fixture
def cached_export(tmp_path, monkeypatch, export_sources):  # noqa: F811
    run, _ = _export_fixture(tmp_path, monkeypatch, export_sources, layers=2)
    names = [f"model.layers.{i}.proj" for i in range(2)]
    cache = tmp_path / "renders"
    cache.mkdir()
    for i, name in enumerate(names):
        torch.save(torch.eye(32) * (i + 1), cache / f"{i}.pt")

    def install(disk=True):
        weights = {(name, "FP8_E4M3"): f"{i}.pt" if disk else torch.eye(32) * (i + 1) for i, name in enumerate(names)}
        monkeypatch.setattr(export, "_PRODUCTION_WEIGHT_CACHE", ProductionWeightCache(
            weights=weights, levers=NativeRenderLevers.resolve({"gptq": True}).record(), cache_dir=str(cache)))

    def bytes_of(**kwargs):
        run(assignment=dict.fromkeys(names, "FP8_E4M3"), **kwargs)
        return (tmp_path / "emitted.safetensors").read_bytes(), run.hist
    install(disk=False)
    baseline = bytes_of()
    install()
    return SimpleNamespace(run=bytes_of, baseline=baseline, install=install, cache=cache, tmp_path=tmp_path)


def test_export_reads_the_next_layer_ahead_and_joins_it_before_the_load(cached_export, engine, monkeypatch):
    reading_layer_0, release, events = threading.Event(), threading.Event(), []
    read_ahead, read_layer = export.prefetch_files_to_page_cache, layer_streaming._read_layer_to_device
    load = ProductionWeightCache.prefetch

    def ahead(paths, **kwargs):
        assert reading_layer_0.wait(WAIT)  # Layer 0 makes progress while this read is in flight.
        assert release.wait(WAIT)
        stats = read_ahead(paths, **kwargs)
        events.append(("ahead", [path.name for path in paths], kwargs["mode"], threading.current_thread().name[:5]))
        return stats

    def layer(prefix, *args, **kwargs):
        if prefix == "model.layers.0.":
            reading_layer_0.set()
        events.append(("layer", prefix))
        return read_layer(prefix, *args, **kwargs)

    def admit(self, keys, **kwargs):
        events.append(("load", [key[0] for key in keys]))
        if len(events) > 1:
            release.set()  # Without a join, the read-ahead ends only after the load of layer 1.
        return load(self, keys, **kwargs)

    def join(futures, **kwargs):
        release.set()
        return wait(futures, **kwargs)

    monkeypatch.setattr(export, "wait", join)
    monkeypatch.setattr(export, "prefetch_files_to_page_cache", ahead)
    monkeypatch.setattr(layer_streaming, "_read_layer_to_device", layer)
    monkeypatch.setattr(ProductionWeightCache, "prefetch", admit)
    assert cached_export.run() == cached_export.baseline
    aheads = [event for event in events if event[0] == "ahead"]
    assert aheads == [("ahead", ["1.pt"], "auto", "pq-io")]  # One layer ahead, and none past the last layer.
    assert events.index(aheads[0]) < events.index(("load", ["model.layers.1.proj"]))
    assert [event for event in events if event[0] != "ahead"] == [
        ("load", ["model.layers.0.proj"]), ("layer", "model.layers.0."),
        ("load", ["model.layers.1.proj"]), ("layer", "model.layers.1.")]


def test_a_failed_read_ahead_changes_neither_the_bytes_nor_the_refusal(cached_export, engine, monkeypatch):
    def fail(paths, **kwargs):
        raise OSError("read-ahead")

    monkeypatch.setattr(export, "prefetch_files_to_page_cache", fail)
    assert cached_export.run() == cached_export.baseline
    cached_export.install()
    (cached_export.cache / "1.pt").unlink()
    with pytest.raises(FileNotFoundError, match="1.pt"):  # The load of layer 1 refuses, as before.
        cached_export.run()


@pytest.mark.parametrize("refusal", ["no file roster", "key"])
def test_a_refused_read_ahead_waits_for_its_own_layer(cached_export, engine, monkeypatch, refusal):
    resume = cached_export.tmp_path / "resume"
    if refusal == "no file roster":
        def absent(self, assignment, **kwargs):
            raise AttributeError("assignment_file_paths")
        monkeypatch.setattr(ProductionWeightCache, "assignment_file_paths", absent)
        assert cached_export.run(cache=resume) == cached_export.baseline
        return
    resolve = export._production_cache_lookup_key

    def refuse(name, fmt):
        if name.startswith("model.layers.1."):
            raise ValueError("retired format in layer 1")
        return resolve(name, fmt)

    monkeypatch.setattr(export, "_production_cache_lookup_key", refuse)
    with pytest.raises(ValueError, match="retired format in layer 1"):
        cached_export.run(cache=resume)
    assert (resume / "layer_000.pt").exists() and not (resume / "layer_001.pt").exists()


def test_export_reads_nothing_ahead_for_a_replayed_layer(cached_export, engine, monkeypatch):
    calls = []
    monkeypatch.setattr(export, "prefetch_files_to_page_cache", lambda paths, **kwargs: calls.append(paths))
    resume = cached_export.tmp_path / "resume"
    assert cached_export.run(cache=resume) == cached_export.baseline and len(calls) == 1
    (resume / "layer_000.pt").unlink()
    cached_export.install()
    assert cached_export.run(cache=resume) == cached_export.baseline and len(calls) == 1


def test_a_failed_layer_joins_the_read_ahead(cached_export, engine, monkeypatch):
    release, entered, ended = release_on_wait(monkeypatch, export), threading.Event(), threading.Event()

    def ahead(paths, **kwargs):
        entered.set()
        assert release.wait(WAIT)
        ended.set()

    def layer(*args, **kwargs):
        assert entered.wait(WAIT)
        raise ValueError("layer 0")

    monkeypatch.setattr(export, "prefetch_files_to_page_cache", ahead)
    monkeypatch.setattr(layer_streaming, "_read_layer_to_device", layer)
    with pytest.raises(ValueError, match="layer 0"):
        cached_export.run()
    assert ended.is_set()


@pytest.fixture
def layer_renders(tmp_path, monkeypatch):
    """A production cache with three render files for one layer, two of them packed experts."""
    names = ["model.layers.1.self_attn.q_proj", "model.layers.1.mlp.experts.gate_up_proj", "model.layers.1.mlp.experts.down_proj"]
    for i, name in enumerate(names):
        torch.save(torch.ones(4 + i), tmp_path / f"{i}.pt")
    monkeypatch.setattr(export, "_PRODUCTION_WEIGHT_CACHE", ProductionWeightCache(
        weights={(name, "FP8_E4M3"): f"{i}.pt" for i, name in enumerate(names)},
        levers=NativeRenderLevers.resolve({"gptq": True}).record(), cache_dir=str(tmp_path)))
    return dict.fromkeys(names, "FP8_E4M3"), sum(path.stat().st_size for path in tmp_path.glob("*.pt"))


def test_read_ahead_reads_every_file_on_its_one_pool_thread(layer_renders, engine, monkeypatch):
    assignment, size = layer_renders
    threads, read = set(), source_prefetch._read_file_to_page_cache

    def record(path, **kwargs):
        threads.add(threading.current_thread().name)
        return read(path, **kwargs)

    monkeypatch.setattr(io_spans, "mem_available_bytes", lambda: 1 << 50)
    monkeypatch.setattr(source_prefetch, "_read_file_to_page_cache", record)
    stats = export._production_cache_read_ahead(assignment, prefix="model.layers.1").result(WAIT)
    assert (stats["files"], stats["prefetched_bytes"]) == (3, size)
    assert len(threads) == 1 and threads.pop().startswith("pq-io_")  # No second pool inside the engine.


def test_read_ahead_obeys_the_tier_policy_of_the_cache_load(layer_renders, engine, monkeypatch):
    assignment, _ = layer_renders
    monkeypatch.setattr(source_prefetch, "_read_file_to_page_cache", lambda *a, **k: pytest.fail("a declared file was read"))
    with staged_tier_policy.staged_tier_policy_test_context("ssd"):
        assert export._production_cache_read_ahead(assignment, prefix="model.layers.1") is None
        with pytest.raises(staged_tier_policy.TierPolicyRefused):  # The load refuses the same files.
            export._PRODUCTION_WEIGHT_CACHE.prefetch()


# --- Tessera source headers and partitions ----------------------------------------------------------------------

def _sharded_source(root, count, extra=()):
    root.mkdir()
    weight_map = {}
    for i in range(count):
        tensors = {f"model.layers.{i}.mlp.up_proj.weight": torch.zeros(2, i + 1),
                   f"model.layers.{i}.norm.weight": torch.zeros(i + 1, dtype=torch.bfloat16),
                   **{name: torch.zeros(1) for shard, name in extra if shard == i}}
        save_file(tensors, root / f"s-{i:02d}.safetensors")
        weight_map |= dict.fromkeys(tensors, f"s-{i:02d}.safetensors")
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=weight_map)))
    return root


def _shapes(source):
    shards, dtypes = {}, {}
    return json.dumps([lane._source_unit_shapes(source, DefaultProfile(), shards, source_dtypes=dtypes), shards, dtypes])


def test_source_headers_fold_in_shard_order(tmp_path, engine, monkeypatch):
    source = _sharded_source(tmp_path / "source", 8)
    engine(1)
    serial = _shapes(source)
    assert len(json.loads(serial)[1]) == 16
    engine(8)
    order, read = Reversed(8), footprint._read_safetensors_header
    monkeypatch.setattr(footprint, "_read_safetensors_header", lambda path: order(int(Path(path).stem[-2:]), read, path))
    assert _shapes(source) == serial and order.order == list(reversed(range(8)))


def test_source_header_reads_are_bounded_and_refuse_in_shard_order(tmp_path, engine, monkeypatch):
    source = _sharded_source(tmp_path / "source", 12, extra=[(1, "twice.weight"), (3, "twice.weight")])
    engine(4)
    load, read = Load(), footprint._read_safetensors_header

    def damaged(path):
        with load():
            if Path(path).name == "s-05.safetensors":
                raise OSError("a later shard")
            return read(path)

    monkeypatch.setattr(footprint, "_read_safetensors_header", damaged)
    with pytest.raises(lane.TesseraExportLaneError, match="'twice.weight' occurs in multiple shards"):
        _shapes(source)
    assert load.most_calls <= 4 and load.calls == 0


def test_source_header_reads_keep_the_callers_checkpoint_reader(tmp_path, engine, monkeypatch):
    source, together, read = _sharded_source(tmp_path / "source", 6), threading.Barrier(6, timeout=WAIT), []
    row = lambda path: dict(name=path.name, size=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    binding = dict(metadata=[row(source / "model.safetensors.index.json")],
                   shards=[row(path) for path in sorted(source.glob("*.safetensors"))])
    read_header = BoundCheckpoint.read_header

    def meet(self, path, **kwargs):
        together.wait()  # All six reads use the one real owner at once.
        read.append(Path(path).name)
        return read_header(self, path, **kwargs)

    monkeypatch.setattr(BoundCheckpoint, "read_header", meet)
    unbound = _shapes(source)
    assert read == []
    with open_bound_checkpoint(source, binding):
        assert _shapes(source) == unbound
        assert sorted(read) == [f"s-{i:02d}.safetensors" for i in range(6)]
        with open(source / "s-04.safetensors", "ab") as handle:
            handle.write(b"?")
        with pytest.raises(ValueError, match="changed during load.*s-04"):
            _shapes(source)


PRODUCER = SimpleNamespace(
    BODY_LAYER=re.compile(r"^model\.layers\.(\d+)\."),
    partition_owner=lambda name, count: int(name.split(".")[2]) % count if name.startswith("model.layers.") else 0)


def _census(layers=6):
    return {f"model.layers.{i}.{leaf}": f"s{i % 2}" for i in range(layers) for leaf in ("a", "b")} | {"embed": "s0"}


@pytest.mark.parametrize("workers", [None, 2, 6, "io-pool"])
def test_partition_dispatch_covers_one_census_in_partition_order(engine, workers):
    census = _census()
    expected = whole_layer_partitions(census, PRODUCER)
    order = Reversed(6)

    def run(partition, count):
        census[f"model.layers.{99 + partition['index']}.late"] = "s9"  # A late change of the caller's census.
        return (partition, count) if workers in (None, 2) else order(partition["index"], lambda: (partition, count))

    if workers in (None, "io-pool"):
        results = dispatch_partitions(census, PRODUCER, run, map_fn=offload.each_on_io_pool if workers else map)
    else:
        with ThreadPoolExecutor(workers) as pool:
            results = dispatch_partitions(census, PRODUCER, run, map_fn=pool.map)
    assert results == [(partition, 6) for partition in expected]
    owned = [name for partition, _ in results for name in partition["source_tensors"]]
    assert sorted(owned) == sorted(_census())
    for partition, count in results:
        assert {PRODUCER.partition_owner(name, count) for name in partition["source_tensors"]} == {partition["index"]}


def test_partition_dispatch_refuses_a_partial_result(engine):
    def run(partition, count):
        if partition["index"] in (2, 4):
            raise RuntimeError(f"partition {partition['index']}")

    with pytest.raises(RuntimeError, match="partition 2"):
        dispatch_partitions(_census(), PRODUCER, run, map_fn=offload.each_on_io_pool)
    with pytest.raises(ValueError, match="lost a result"):
        dispatch_partitions(_census(), PRODUCER, run, map_fn=lambda fn, items: [])


@pytest.mark.parametrize("order", [[0, 0, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5, 5]])
def test_partition_dispatch_refuses_results_that_do_not_cover_the_census(order):
    with pytest.raises(ValueError, match="lost a result or its order"):
        dispatch_partitions(_census(), PRODUCER, lambda partition, count: partition["index"],
                            map_fn=lambda fn, items: [fn(items[i]) for i in order])


# --- GPTQ expert owners -----------------------------------------------------------------------------------------

def _experts(count=7, rows=8, cols=32):
    generator = torch.Generator().manual_seed(13)
    weights = torch.randn(count, rows, cols, generator=generator) * 0.1
    activations = [torch.randn(48 + e, cols, generator=generator) for e in range(count)]
    activations[1] = torch.zeros(0, cols)
    for activation in activations[2:3]:
        activation[:, 5] = 0.0
    for e in range(3, count, 3):
        activations[e][0, 0] = float("nan")  # The Cholesky fails, so the expert falls back to RTN.
    return weights, activations


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("recipe", [{}, dict(static_act_order=True), dict(joint_scale_opt=True),
                                    dict(static_act_order=True, joint_scale_opt=True)])
def test_gptq_owners_render_the_same_experts(engine, caplog, recipe, override):
    levers = NativeRenderLevers.resolve()
    weights, activations = _experts()
    overrides = torch.linspace(1e-4, 4e-4, len(weights)) if override else None

    def render(owners=None, chunk=2):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            out = codec.gptq_obs_rounding_nvfp4_batched(weights, activations, expert_chunk=chunk, owners=owners,
                                                        submit=io_engine.ENGINE.submit,
                                                        global_real_overrides=overrides, levers=levers, **recipe)
        return out, [record.getMessage() for record in caplog.records]

    before = weights.clone()
    serial, warnings = render()
    if recipe:
        per_expert = [codec.gptq_obs_rounding_nvfp4(
            weights[e], activations[e], global_real_override=overrides[e] if override else None, levers=levers, **recipe)
            for e in range(len(weights))]
        assert torch.equal(serial, torch.stack(per_expert))
    else:
        assert [message.rpartition(" ")[2] for message in warnings] == ["[1]", "[0]"]  # Experts 3 and 6.
        for e in (3, 6):
            assert torch.equal(serial[e], codec.rtn_dequant_nvfp4(
                weights[e], group_size=16, global_real_override=overrides[e] if override else None, levers=levers))
    assert torch.isfinite(serial).all() and torch.equal(weights, before)
    for owners in (["cpu"], ["cpu"] * 2, ["cpu"] * 3, ["cpu"] * 8):
        parallel, messages = render(owners)
        assert torch.equal(parallel, serial) and messages == warnings
    with torch.inference_mode():
        assert torch.equal(render(["cpu"] * 2)[0], serial)


def test_gptq_owners_run_together_and_report_the_first_failure(engine, monkeypatch):
    weights, activations = _experts(4)
    levers, together = NativeRenderLevers.resolve(), threading.Barrier(2, timeout=WAIT)
    chunk = codec._gptq_nvfp4_expert_chunk

    def meet(*args, **kwargs):
        together.wait()
        return chunk(*args, **kwargs)

    monkeypatch.setattr(codec, "_gptq_nvfp4_expert_chunk", meet)
    codec.gptq_obs_rounding_nvfp4_batched(weights, activations, expert_chunk=1, owners=["cpu"] * 2,
                                          submit=io_engine.ENGINE.submit, levers=levers)
    later = threading.Event()

    def fail(part, *args, **kwargs):
        if torch.equal(part[0], weights[0]):
            assert later.wait(WAIT)
            raise RuntimeError("owner 0")
        later.set()
        raise RuntimeError("owner 1")

    monkeypatch.setattr(codec, "_gptq_nvfp4_expert_chunk", fail)
    with pytest.raises(RuntimeError, match="owner 0"):
        codec.gptq_obs_rounding_nvfp4_batched(weights, activations, expert_chunk=1, owners=["cpu"] * 2,
                                              submit=io_engine.ENGINE.submit, levers=levers)
    with pytest.raises(ValueError, match="same kind of device"):
        codec.gptq_obs_rounding_nvfp4_batched(weights, activations, owners=["cpu", "meta"],
                                              submit=io_engine.ENGINE.submit, levers=levers)


@pytest.mark.parametrize("recipe", [{}, dict(static_act_order=True, joint_scale_opt=True)])
def test_group_render_with_owners_keeps_codes_scales_and_revert_counts(engine, monkeypatch, recipe):
    weights, activations = _experts()
    activations[3], activations[6] = activations[0], activations[4]
    levers = NativeRenderLevers.resolve(dict(gptq=True, scale_sweep=False, **recipe))
    items = [(name, name, name, SimpleNamespace(weight=weight)) for name, weight in
             ((f"e{i}.down_proj", weight) for i, weight in enumerate(weights))]
    chunk = codec._gptq_nvfp4_expert_chunk

    def damaged(part, *args, **kwargs):
        out, failed = chunk(part, *args, **kwargs)
        if torch.equal(part[0], weights[2]):
            out = out * 0  # Worse than RTN: the gate must revert these two experts.
        return out, failed

    monkeypatch.setattr(codec, "_gptq_nvfp4_expert_chunk", damaged)

    def render(owners=None):
        monkeypatch.setattr(codec, "_DO_NO_HARM_STATS", Counter())
        rows = codec.quantize_2d_nvfp4_group_batched(
            items, {}, torch.device("cpu"), expert_chunk=2, owners=owners, submit=io_engine.ENGINE.submit, levers=levers,
            activations=dict(zip((item[2] for item in items), activations)),
            input_global_scales={item[2]: 1.0 for item in items})
        return rows, codec.do_no_harm_stats()

    serial, stats = render()
    assert stats["NVFP4_batched_reverts"] >= 2 and "NVFP4_batched_failures" not in stats
    for e in (2, 3):
        rtn = codec.quantize_dequantize_nvfp4(codec.rtn_dequant_nvfp4(weights[e], group_size=16, levers=levers),
                                              group_size=16, levers=levers)
        assert torch.equal(serial[e]["weight_packed"], rtn[0]) and torch.equal(serial[e]["weight_scale"], rtn[1])
    for owners in (["cpu"], ["cpu"] * 3):
        parallel, counts = render(owners)
        assert counts == stats
        for left, right in zip(serial, parallel, strict=True):
            assert left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def test_load_file_reads_a_parallel_native_export(tmp_path, engine, memory):
    _export(tmp_path / "out", 2)
    index = json.loads((tmp_path / "out" / "model.safetensors.index.json").read_text())
    loaded = {}
    for name in set(index["weight_map"].values()):
        loaded |= load_file(tmp_path / "out" / name)
    source = {key: tensor for batch in _batches() for key, tensor in batch.items()}
    assert loaded.keys() == source.keys() and all(torch.equal(loaded[key], source[key]) for key in source)


@pytest.mark.parametrize("recipe", [{}, dict(static_act_order=True, joint_scale_opt=True)])
def test_owners_keep_the_callers_autocast_in_the_render(engine, recipe):
    generator = torch.Generator().manual_seed(19)
    weights = torch.randn(5, 32, 64, generator=generator) * 0.2
    activations = [torch.randn(43 + i, 64, generator=generator) for i in range(5)]

    def render(owners, enabled=True):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
            return codec.gptq_obs_rounding_nvfp4_batched(weights, activations, expert_chunk=2, damp=0.01, owners=owners,
                                                         submit=io_engine.ENGINE.submit,
                                                         levers=NativeRenderLevers.resolve(), **recipe)

    serial = render(None)
    assert not torch.equal(render(None, enabled=False), serial)
    assert all(torch.equal(render(owners), serial) for owners in (["cpu"], ["cpu"] * 2, ["cpu"] * 3))


def test_owners_keep_the_callers_autocast_in_the_packed_weights(engine):
    generator = torch.Generator().manual_seed(19)
    weights = torch.randn(5, 13, 32, generator=generator) * 0.1
    activations = {str(i): torch.randn(37 + i, 32, generator=generator) for i in range(5)}
    items = [(str(i),) * 3 + (SimpleNamespace(weight=weight),) for i, weight in enumerate(weights)]
    levers = NativeRenderLevers.resolve(dict(gptq=True, scale_sweep=False, do_no_harm=True, gptq_fixed_damp=1.0,
                                             joint_scale_opt=True, static_act_order=True))

    def render(owners, enabled=True):
        codec.reset_do_no_harm_stats()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
            rows = codec.quantize_2d_nvfp4_group_batched(
                items, {}, torch.device("cpu"), expert_chunk=2, owners=owners, submit=io_engine.ENGINE.submit,
                levers=levers, activations=activations,
                input_global_scales=dict.fromkeys(activations, 1.0))
        return [{key: value.reshape(-1).view(torch.uint8).numpy().tobytes() for key, value in row.items()}
                for row in rows], codec.do_no_harm_stats()

    serial = render(None)
    assert [row["weight_packed"] for row in render(None, enabled=False)[0]] != [row["weight_packed"] for row in serial[0]]
    for owners in (["cpu"], ["cpu"] * 2, ["cpu"] * 3):
        assert render(owners) == serial


def test_owners_take_every_thread_local_mode_of_the_caller(engine, monkeypatch):
    pool, seen, together = engine(2), [], threading.Barrier(2, timeout=WAIT)
    # A CPU build disables a CUDA autocast. The lanes must still copy the state of a caller that has one.
    monkeypatch.setattr(torch.cuda.amp.common, "amp_definitely_not_available", lambda: False)

    def modes():
        return (torch.is_inference_mode_enabled(), torch.is_grad_enabled(), torch.is_autocast_cache_enabled(),
                *((torch.is_autocast_enabled(kind), torch.get_autocast_dtype(kind)) for kind in ("cpu", "cuda")))

    def chunk(part, *args, **kwargs):
        together.wait()
        seen.append(modes())
        return part * 2, []

    def pool_modes():
        futures = [pool.submit(lambda: (together.wait(), modes())[1]) for _ in range(2)]
        return [future.result(WAIT) for future in futures]

    monkeypatch.setattr(codec, "_gptq_nvfp4_expert_chunk", chunk)
    weights, activations = _experts(2)
    clean = pool_modes()
    with torch.autocast("cpu", dtype=torch.float16), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
        for context in (torch.enable_grad(), torch.no_grad(), torch.inference_mode()):
            seen.clear()
            with context:
                codec.gptq_obs_rounding_nvfp4_batched(weights, activations, expert_chunk=1, owners=["cpu"] * 2,
                                                      submit=io_engine.ENGINE.submit,
                                                      levers=NativeRenderLevers.resolve())
                assert seen == [modes()] * 2 and modes()[3:] == ((True, torch.float16),) * 2 and not modes()[2]
    assert pool_modes() == clean


def test_owners_keep_the_autograd_result_of_one_owner(engine):
    weights, activations = _experts()
    weights.requires_grad_()
    for context in (torch.enable_grad, torch.no_grad):
        results = []
        for owners in (None, ["cpu"] * 3):
            with context():
                results.append(codec.gptq_obs_rounding_nvfp4_batched(
                    weights, activations, expert_chunk=2, owners=owners, submit=io_engine.ENGINE.submit,
                    static_act_order=True, levers=NativeRenderLevers.resolve()))
        assert results[0].requires_grad == results[1].requires_grad == (context is torch.enable_grad)
        assert torch.equal(*results)


@pytest.mark.parametrize("chunk", [0, -1])
@pytest.mark.parametrize("owners", [None, ["cpu"] * 2])
@pytest.mark.parametrize("recipe", [{}, dict(static_act_order=True), dict(joint_scale_opt=True)])
def test_an_expert_chunk_below_one_is_refused(engine, chunk, owners, recipe):
    weights, activations = _experts()
    with pytest.raises(ValueError, match="expert_chunk must be at least 1"):
        codec.gptq_obs_rounding_nvfp4_batched(weights, activations, expert_chunk=chunk, owners=owners,
                                              levers=NativeRenderLevers.resolve(), **recipe)
    items = [(str(i),) * 3 + (SimpleNamespace(weight=weight),) for i, weight in enumerate(weights)]
    for levers in (dict(gptq=True, scale_sweep=False, **recipe), dict(gptq=False, scale_sweep=True)):
        with pytest.raises(ValueError, match="expert_chunk must be at least 1"):
            codec.quantize_2d_nvfp4_group_batched(
                items, {}, torch.device("cpu"), expert_chunk=chunk, owners=owners, levers=NativeRenderLevers.resolve(levers),
                input_global_scales={item[2]: 1.0 for item in items})


def test_owner_rosters_are_checked_before_a_device_is_asked_for_its_name(engine):
    weights, activations = _experts(4)
    levers = NativeRenderLevers.resolve()
    render = lambda owners: codec.gptq_obs_rounding_nvfp4_batched(  # noqa: E731
        weights, activations, expert_chunk=1, owners=owners, submit=io_engine.ENGINE.submit, levers=levers)
    for owners in ([], iter(())):
        with pytest.raises(ValueError, match="at least one device"):
            render(owners)
    for owners in (["cpu", "cuda:0"], ["cuda:0"], ["cuda:0", "cpu"], ["cpu", "meta"]):
        with pytest.raises(ValueError, match="same kind of device"):
            render(owners)
    assert torch.equal(render(iter(["cpu", "cpu"])), render(None))


def test_a_damp_sweep_gives_every_candidate_the_same_owners(engine, monkeypatch):
    weights, activations = _experts()
    items = [(str(i),) * 3 + (SimpleNamespace(weight=weight),) for i, weight in enumerate(weights)]
    rosters, gptq = [], codec.gptq_obs_rounding_nvfp4_batched

    def record(*args, owners, **kwargs):
        rosters.append(list(owners))
        return gptq(*args, owners=rosters[-1], **kwargs)

    monkeypatch.setattr(codec, "gptq_obs_rounding_nvfp4_batched", record)
    codec.quantize_2d_nvfp4_group_batched(
        items, {"0": torch.tensor(1e-3)}, torch.device("cpu"), owners=iter(["cpu"] * 2),  # One joint scale splits the group.
        submit=io_engine.ENGINE.submit,
        levers=NativeRenderLevers.resolve(dict(gptq=True, gptq_damp_sweep=True)), input_global_scales={item[2]: 1.0 for item in items})
    assert rosters == [["cpu"] * 2] * 10


def test_owners_raise_the_failure_of_the_first_chunk(engine, monkeypatch):
    weights, activations = _experts(3)
    later = threading.Event()

    def chunk(part, *args, **kwargs):
        if torch.equal(part[0], weights[2]):  # The second chunk of owner 0.
            later.set()
            raise RuntimeError("chunk 2")
        if torch.equal(part[0], weights[1]):
            assert later.wait(WAIT)
            raise ValueError("chunk 1")
        return part, []

    monkeypatch.setattr(codec, "_gptq_nvfp4_expert_chunk", chunk)
    with pytest.raises(ValueError, match="chunk 1"):
        codec.gptq_obs_rounding_nvfp4_batched(weights, activations, expert_chunk=1, owners=["cpu"] * 2,
                                              submit=io_engine.ENGINE.submit,
                                              levers=NativeRenderLevers.resolve())


def test_owners_raise_a_false_exception(engine, monkeypatch):
    def fail(*args, **kwargs):
        raise Quiet("a failed render")

    monkeypatch.setattr(codec, "_gptq_nvfp4_expert_chunk", fail)
    weights, activations = _experts(2)
    with pytest.raises(Quiet, match="a failed render"):
        codec.gptq_obs_rounding_nvfp4_batched(weights, activations, expert_chunk=1, owners=["cpu"] * 2,
                                              submit=io_engine.ENGINE.submit,
                                              levers=NativeRenderLevers.resolve())


def test_owners_join_when_a_submission_is_refused(engine, monkeypatch):
    release, started = release_on_wait(monkeypatch, concurrent.futures), threading.Event()
    futures = refuse_submit(io_engine.ENGINE, 1, started)

    def hold(part, *args, **kwargs):
        started.set()
        assert release.wait(WAIT)
        return part, []

    monkeypatch.setattr(codec, "_gptq_nvfp4_expert_chunk", hold)
    weights, activations = _experts(2)
    with pytest.raises(RuntimeError, match="submission refused"):
        codec.gptq_obs_rounding_nvfp4_batched(weights, activations, expert_chunk=1, owners=["cpu"] * 2,
                                              submit=io_engine.ENGINE.submit,
                                              levers=NativeRenderLevers.resolve())
    assert len(futures) == 1 and futures[0].done()


@pytest.mark.parametrize("fails", [False, True])
def test_owners_order_their_cuda_work_against_the_callers_streams(engine, monkeypatch, fails):
    """Fake streams check the order of the calls. No GPU runs here."""
    log, caller = [], threading.current_thread().name

    def note(*entry):
        log.append((threading.current_thread().name, *entry))

    class Stream:
        def __init__(self, device):
            self.name = threading.current_thread().name, str(device)

        def record_event(self):
            note("record", self.name)
            return self.name

        def wait_event(self, event):
            note("wait", self.name, event)

    monkeypatch.setattr(torch.cuda, "current_stream", Stream)
    together = threading.Barrier(2, timeout=WAIT)

    def chunk(part, *args, **kwargs):
        together.wait()
        note("render")
        if fails:
            raise ValueError("a failed render")
        return part, []

    monkeypatch.setattr(codec, "_gptq_nvfp4_expert_chunk", chunk)
    weights, _ = _experts(2)
    # The activations name the devices, because this build cannot hold a CUDA tensor.
    activations = [SimpleNamespace(device=torch.device("cuda", i)) for i in range(2)]
    call = lambda: codec.gptq_obs_rounding_nvfp4_batched(  # noqa: E731
        weights, activations, expert_chunk=1, owners=["cpu"] * 2, submit=io_engine.ENGINE.submit,
        levers=NativeRenderLevers.resolve())
    if fails:
        with pytest.raises(ValueError, match="a failed render"):
            call()
    else:
        call()
    names, workers = ["cuda:0", "cuda:1"], sorted({entry[0] for entry in log} - {caller})
    assert len(workers) == 2
    for worker in workers:  # Each owner marks its end on both devices, also when it fails.
        assert [entry[1:] for entry in log if entry[0] == worker] == [
            *(("wait", (worker, name), (caller, event)) for name in names for event in names),
            ("render",), *(("record", (worker, name)) for name in names)]
    mine = [entry[1:] for entry in log if entry[0] == caller]
    assert mine[:2] == [("record", (caller, name)) for name in names]
    assert sorted(mine[2:]) == [("wait", (caller, name), (worker, event)) for name in names for worker in workers for event in names]


@pytest.mark.parametrize("owners", [None, ["cpu"] * 2])
@pytest.mark.parametrize("recipe", [{}, dict(static_act_order=True)])
@pytest.mark.parametrize("error, propagates", [
    (torch.OutOfMemoryError("no text"), True), (RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"), True),
    (RuntimeError("DefaultCPUAllocator: can't allocate memory"), True), (MemoryError(), True),
    (RuntimeError("CUSOLVER_STATUS_ALLOC_FAILED"), True), (RuntimeError("HIPSOLVER_STATUS_ALLOC_FAILED"), True),
    (torch.linalg.LinAlgError("the input is not positive-definite"), False)])
def test_a_cholesky_that_runs_out_of_memory_is_not_a_fallback(engine, monkeypatch, owners, recipe, error, propagates):
    weights, activations = _experts(4)
    levers = NativeRenderLevers.resolve()

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(torch.linalg, "cholesky", fail)
    render = lambda: codec.gptq_obs_rounding_nvfp4_batched(  # noqa: E731
        weights, activations, expert_chunk=2, owners=owners, submit=io_engine.ENGINE.submit, levers=levers, **recipe)
    if propagates:
        with pytest.raises(type(error)):
            render()
    else:
        assert torch.equal(render(), torch.stack([codec.rtn_dequant_nvfp4(w, group_size=16, levers=levers) for w in weights]))


@pytest.mark.parametrize("fmt", ["NVFP4", "MXFP4", "FP8_E4M3", "FP8_E5M2", "MXFP8_E4M3", "MXFP8_E5M2"])
@pytest.mark.parametrize("suffix", ["", "_swept"])
def test_only_numerical_cholesky_errors_allow_rounding_fallback(monkeypatch, fmt, suffix):
    weights, acts = _experts(2)
    w, x = weights[0], acts[0]
    levers = NativeRenderLevers.resolve()
    fp8 = "FP8" in fmt
    method = "fp8_like" if fp8 else fmt.lower()
    render = getattr(codec, "gptq_obs_rounding_" + method + suffix)
    kwargs = dict(fmt=fmt) if fp8 else {}

    def fail(*args, **kw):
        raise error

    monkeypatch.setattr(torch.linalg, "cholesky", fail)
    for message in ("CUDA out of memory", "CUSOLVER_STATUS_ALLOC_FAILED", "HIPSOLVER_STATUS_ALLOC_FAILED", "unknown"):
        error = RuntimeError(message)
        with pytest.raises(RuntimeError, match=message):
            render(w, x, levers=levers, **kwargs)
    error = torch.linalg.LinAlgError("singular")
    result = render(w, x, levers=levers, **kwargs)
    if fmt == "NVFP4":
        assert torch.equal(result, codec.rtn_dequant_nvfp4(w, group_size=16, levers=levers))
        return
    if fp8:
        dtype, maximum = codec.fp8_element_dtype_and_max(fmt)
        quantize = codec.quantize_dequantize_mxfp8 if fmt.startswith("MX") else codec.quantize_dequantize_fp8_dynamic
        expected = quantize(w, element_dtype=dtype, element_max=maximum)
    else:
        expected = codec.quantize_dequantize_mxfp4(w)
    for got, want in zip(result[:2], expected, strict=True):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))


def test_per_expert_retry_propagates_allocator_failure(monkeypatch):
    weights, acts = _experts(2)

    def fail(h, **kw):
        if h.ndim == 3:
            raise torch.linalg.LinAlgError("singular batch")
        raise RuntimeError("CUSOLVER_STATUS_ALLOC_FAILED")

    monkeypatch.setattr(torch.linalg, "cholesky", fail)
    with pytest.raises(RuntimeError, match="CUSOLVER_STATUS_ALLOC_FAILED"):
        codec.gptq_obs_rounding_nvfp4_batched(weights, acts, expert_chunk=2, levers=NativeRenderLevers.resolve())
