"""Split capture, layer-interval caches and weighted scratch tiers: parity and refusals.

Each parallel path is held to its serial result, bit for bit, at one, two and
more workers and with the workers' completion order reversed. No test sleeps or
reads a wall clock: threads are ordered by events, and the capture chain's poll
runs on a fake clock whose ``sleep`` advances the predecessor.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stderr
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import random
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from prismaquant import calibration_data, hardware_tiers, io_engine
from prismaquant import capture_layer_chain as chain
from prismaquant.capture_layer_chain import CaptureChainRefused
from prismaquant.perturbed_x_cache import calibration_data_hash

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import dispatch_capture_chain as chain_dispatch  # noqa: E402
import dispatch_stage_a_split as split_dispatch  # noqa: E402
from native_dispatch_fixture import FakeNative  # noqa: E402
from tests.dag_fixtures.capture_layer_chain import _Chain, _boundary_policy  # noqa: E402
from tests.dag_fixtures.glm_mtp_capture import (  # noqa: E402, F401
    LAST, N_SEQUENCES, _runner as mtp_runner, _torch_only_causal_conv1d,
    _write_boundaries as write_boundaries, layer, mtp_source,
)
from tests.dag_fixtures.glm_routing_capture import (  # noqa: E402
    Context, Glm5NextForConditionalGeneration, TinyGlmProfile,
)
from tests.dag_fixtures.hardware_tiers import (  # noqa: E402
    fake_disk_usage, mount_table, no_device, record_scratch_homes,
)
from tests.dag_fixtures.native_source_resident_intake_audit import (  # noqa: E402, F401
    _setup as intake_setup, owned_root, source_checkpoints,
)
from tests.dag_fixtures.production_weight_cache import _TinyChain  # noqa: E402
from tests.dag_fixtures.stage_a_chain_resume import _offline_tier_policy  # noqa: E402, F401  (autouse fixture)

GB = 10**9
WORKERS = pytest.mark.parametrize("workers", [1, 2, 7])


@pytest.fixture
def engine(monkeypatch):
    """The process's I/O engine at a width of the test's choice, closed afterwards."""
    made = []

    def at(width):
        value = io_engine.IOEngine()
        value.width = width
        made.append(value)
        monkeypatch.setattr(io_engine, "ENGINE", value)
        return value

    yield at
    for value in made:
        if value._pool is not None:
            value._pool.shutdown(wait=True)


def reversed_map(function, items):
    """An executor's ``map`` whose items finish last first; results stay in item order."""
    items = list(items)
    done = [threading.Event() for _ in range(len(items) + 1)]
    done[-1].set()

    def run(index):
        try:
            value = function(items[index])
            assert done[index + 1].wait(60), "a later item did not finish"
            return value
        finally:
            done[index].set()

    with ThreadPoolExecutor(len(items)) as pool:
        return iter(list(pool.map(run, range(len(items)))))


def threaded_map(workers):
    def run(function, items):
        with ThreadPoolExecutor(workers) as pool:
            return iter(list(pool.map(function, items)))
    return run


# -- the ordered map ------------------------------------------------------------------

@WORKERS
def test_the_ordered_map_is_the_serial_loop(engine, workers):
    from prismaquant.stage_a_chain_split import map_in_order
    engine(workers)
    assert map_in_order(lambda value: value * value, range(17)) == [value * value for value in range(17)]
    assert map_in_order(str, []) == []


def test_the_ordered_map_reads_reversed_completions_in_order_and_raises_the_first_refusal(engine):
    from prismaquant.stage_a_chain_split import map_in_order
    engine(4)
    done = [threading.Event() for _ in range(5)]
    done[4].set()
    finished = []

    def run(index):
        assert done[index + 1].wait(60)
        finished.append(index)
        done[index].set()
        if index in (1, 3):
            raise RuntimeError(f"item {index}")
        return index

    with pytest.raises(RuntimeError, match="item 1"):
        map_in_order(run, range(4))
    assert finished == [3, 2, 1, 0]


def test_the_ordered_map_runs_on_the_one_pool_and_inside_it(engine, monkeypatch):
    from prismaquant.stage_a_chain_split import map_in_order
    value = engine(1)
    monkeypatch.setattr(io_engine, "ordered_io_windows", lambda *args: pytest.fail("the map made its own pool"))
    assert map_in_order(lambda outer: map_in_order(lambda inner: (outer, inner), range(2)), range(3)) == [
        [(outer, 0), (outer, 1)] for outer in range(3)]  # width 1: a nested wait would never end
    assert value._pool is not None


@pytest.mark.parametrize("fault", ["enumerate", "submit"])
def test_partial_map_drains_accepted_writes(engine, monkeypatch, tmp_path, fault):
    import concurrent.futures as futures
    from prismaquant.stage_a_chain_split import map_in_order

    pool, started, draining = engine(1), threading.Event(), threading.Event()
    wait = futures.wait
    monkeypatch.setattr(futures, "wait", lambda pending: draining.set() or wait(pending))

    def write(name):
        started.set()
        assert draining.wait(60)
        (tmp_path / name).write_bytes(b"complete")

    def items():
        yield "accepted"
        assert started.wait(60)
        if fault == "enumerate":
            raise OSError(fault)
        monkeypatch.setattr(pool, "submit", lambda *_: (_ for _ in ()).throw(OSError(fault)))
        yield "refused"

    with pytest.raises(OSError, match=fault):
        map_in_order(write, items())
    assert _tree(tmp_path) == {"accepted": b"complete"}


# -- the split joins -------------------------------------------------------------------

THREE_RANGES = [[0, 2], [2, 4], [4, 5]]


def _tree(directory) -> dict:
    return {str(path.relative_to(directory)): path.read_bytes()
            for path in sorted(Path(directory).rglob("*")) if path.is_file()}


def _reverse_starts(monkeypatch, module, name, count):
    """Make ``module.name``'s first ``count`` calls finish in the reverse of their start order."""
    original, lock, order = getattr(module, name), threading.Lock(), []
    done = [threading.Event() for _ in range(count + 1)]
    done[count].set()

    def call(*args, **kwargs):
        with lock:
            index = len(order)
            order.append(args)
        try:
            return original(*args, **kwargs)
        finally:
            assert done[index + 1].wait(60)
            done[index].set()

    monkeypatch.setattr(module, name, call)
    return order


def test_a_chain_split_joins_to_one_checkpoint_at_any_width_and_order(tmp_path, monkeypatch, engine):
    from tests.dag_fixtures import stage_a_chain_split as split
    from prismaquant import stage_a_chain_split as owner
    from prismaquant.joint_adjoint_checkpoints import adjoint_space, checkpoint_directory

    root = tmp_path / "run"
    split._run(root, monkeypatch)
    want_files, want_members = split._checkpoint_files(root, 2), split._members(root, 2)
    root.rename(tmp_path / "baseline")
    engine(1)
    _prep, _receipts, record = split._split_round(root, monkeypatch, regime={}, ranges=THREE_RANGES)
    space, target = adjoint_space(root), checkpoint_directory(adjoint_space(root), 2)
    assert split._checkpoint_files(root, 2) == want_files and split._members(root, 2) == want_members
    want = _tree(target)

    def join():
        target.rename(tmp_path / f"joined-{len(list(tmp_path.iterdir()))}")
        return owner.join_split_checkpoint(space, 2, n_probes=split.N_PROBES, n_batches=split.N_BATCHES)

    for width in (2, 3, 8):
        engine(width)
        assert join() == record and _tree(target) == want
    engine(3)
    with monkeypatch.context() as patch:
        started = _reverse_starts(patch, owner, "read_partial", 3)
        assert join() == record and _tree(target) == want
        assert len(started) == 3

    # Damage in two partials: the first range's refusal, although the last range fails first.
    target.rename(tmp_path / "joined-last")
    packs = [owner.partial_directory(space, 2, *samples) / "entries" / "shared-states.pack"
             for samples in THREE_RANGES]
    kept = [pack.read_bytes() for pack in packs]
    for pack in (packs[1], packs[2]):
        raw = bytearray(pack.read_bytes())
        raw[0] ^= 1
        pack.write_bytes(raw)
    with monkeypatch.context() as patch:
        _reverse_starts(patch, owner, "read_partial", 3)
        with pytest.raises(owner.ChainSplitRefused, match="samples-000002-000004"):
            owner.join_split_checkpoint(space, 2, n_probes=split.N_PROBES, n_batches=split.N_BATCHES)
    assert not target.exists()
    for pack, raw in zip(packs, kept):
        pack.write_bytes(raw)

    # A missing range refuses before any partial is read; an unsealed one too.
    hidden = owner.partial_directory(space, 2, 2, 4)
    hidden.rename(tmp_path / "hidden")
    monkeypatch.setattr(owner, "read_partial", lambda *a, **k: pytest.fail("a gap was read past"))
    with pytest.raises(owner.ChainSplitRefused, match="gap at 2"):
        owner.join_split_checkpoint(space, 2, n_probes=split.N_PROBES, n_batches=split.N_BATCHES)
    (tmp_path / "hidden").rename(hidden)
    (hidden / "checkpoint.json").unlink()
    with pytest.raises(owner.ChainSplitRefused, match="is not sealed"):
        owner.join_split_checkpoint(space, 2, n_probes=split.N_PROBES, n_batches=split.N_BATCHES)


def test_a_chain_split_publishes_the_pack_bytes_that_it_verified(tmp_path, monkeypatch, engine):
    """The pack's path gets other, self-consistent bytes the moment its check returns."""
    from tests.dag_fixtures import stage_a_chain_split as split
    from prismaquant import joint_adjoint_checkpoints as checkpoints, stage_a_chain_split as owner
    root = tmp_path / "run"
    engine(3)
    split._split_round(root, monkeypatch, regime={}, ranges=THREE_RANGES)
    space = checkpoints.adjoint_space(root)
    want = split._members(root, 2)
    checkpoints.checkpoint_directory(space, 2).rename(tmp_path / "joined")
    verify = owner.read_partial

    def swapped(directory, **options):
        record = verify(directory, **options)
        pack, body, index = Path(record["shared_state_entries"][0]["path"]), bytearray(), []
        for name, member in checkpoints.unpack_shared_states(pack.read_bytes()):
            other = bytes(member[:-1]) + bytes([member[-1] ^ 1])
            index.append({"name": name, "offset": len(body), "bytes": len(other),
                          "sha256": hashlib.sha256(other).hexdigest()})
            body += other
        encoded = checkpoints._shared_state_pack_index(index)
        pack.write_bytes(bytes(body) + encoded + checkpoints._shared_state_pack_trailer(len(encoded)))
        return record

    monkeypatch.setattr(owner, "read_partial", swapped)
    owner.join_split_checkpoint(space, 2, n_probes=split.N_PROBES, n_batches=split.N_BATCHES)
    assert want and split._members(root, 2) == want


def test_a_round_names_the_first_pin_that_changed(tmp_path):
    changed = tmp_path / "spec"
    changed.write_bytes(b"changed")
    pins = {key: {"path": str(path), "sha256": "1" * 64} for key, path in (
        ("spec", changed), ("prefetch_override", tmp_path / "missing"), ("base_template", changed))}
    (tmp_path / split_dispatch.ROUND_NAME).write_text(json.dumps(
        {"schema": split_dispatch.ROUND_SCHEMA, "pins": pins, "rows": []}))
    with pytest.raises(split_dispatch.SplitDispatchRefused, match="spec changed since the round was sealed"):
        split_dispatch.load_round(tmp_path)


def test_a_forward_split_joins_to_one_chain_state_at_any_width_and_order(tmp_path, monkeypatch, engine):
    from tests.dag_fixtures import stage_a_forward_split as split
    from prismaquant import stage_a_forward_split as owner
    from prismaquant.joint_adjoint_checkpoints import adjoint_space, checkpoint_directory
    from prismaquant.stage_a_chain_resume import chain_state_path

    root = tmp_path / "run"
    baseline = split._single_owner(root, monkeypatch)
    root.rename(tmp_path / "baseline")
    engine(1)
    _prep, _receipts, joined = split._forward_round(root, monkeypatch, ranges=THREE_RANGES)
    space = adjoint_space(root)
    state, target = chain_state_path(space), checkpoint_directory(space, joined["boundary"])
    want = state.read_bytes(), _tree(target)
    assert split._forward_entries(root) == baseline["forward_entries"]

    def undo(tag):
        state.rename(tmp_path / f"state-{tag}")
        target.rename(tmp_path / f"tail-{tag}")

    for width in (2, 3, 8):
        undo(width)
        engine(width)
        assert owner.join_forward_split(space) == joined
        assert (state.read_bytes(), _tree(target)) == want
    undo("reversed")
    engine(3)
    with monkeypatch.context() as patch:
        _reverse_starts(patch, owner, "_checked_fragment", 3)
        assert owner.join_forward_split(space) == joined
    assert (state.read_bytes(), _tree(target)) == want

    # An entry file of the second range changes its size, and the third range's record is gone.
    undo("damage")
    document = json.loads(owner.fragment_path(space, 2, 4).read_text())
    damaged = Path(document["boundary_entries"]["1"][0]["path"])
    raw = damaged.read_bytes()
    damaged.write_bytes(raw + b"x")
    owner.fragment_path(space, 4, 5).rename(tmp_path / "fragment")
    with monkeypatch.context() as patch:
        _reverse_starts(patch, owner, "_checked_fragment", 3)
        with pytest.raises(owner.ForwardSplitRefused, match="not the size its record names"):
            owner.join_forward_split(space)
    damaged.write_bytes(raw)
    with pytest.raises(owner.ForwardSplitRefused, match="range 4:5 wrote no entry records"):
        owner.join_forward_split(space)
    assert not state.exists() and not target.exists()


# -- the pipelined capture chain ------------------------------------------------------

class _Predecessor:
    """Layers 0:1 of a ``_Chain``, advanced one step at a time by the successor's poll."""

    def __init__(self, fixture, monkeypatch, *, fail_after=None, stop_after=None):
        self.fixture, self.fail_after, self.stop_after = fixture, fail_after, stop_after
        self.now, self.steps = 0.0, self._run()
        monkeypatch.setattr(chain, "time", SimpleNamespace(monotonic=lambda: self.now, sleep=self.sleep))

    def sleep(self, seconds):
        self.now += seconds
        next(self.steps, None)

    def _run(self):
        fixture = self.fixture
        with chain.authenticate_quantum_source(
                fixture.root, census_path=fixture.census, model=fixture.source) as source:
            quantum = chain.ChainQuantum(fixture.root, (0, 1), num_layers=2, source_authentication=source)
            identity = quantum.require_identity(fixture.identity(source), n_batches=fixture.n_batches)
            writer = fixture.cache.CaptureWriter(fixture.root, census_path=fixture.census, identity=identity)
            with quantum.owner():
                consume = quantum.boundary_consumer()
                for index, hidden in enumerate(fixture.hidden):
                    if index == self.stop_after:
                        while True:
                            yield
                    if index == self.fail_after:
                        raise RuntimeError("the predecessor failed")
                    consume(index, hidden)
                    yield
                writer.write(acts={"a": fixture.acts["a"]}, hessians={"a": fixture.hessians["a"]},
                             counts={"a": fixture.counts["a"]}, maxima={"a": fixture.maxima["a"]})
                yield
                quantum.complete(witness=fixture.witnesses[0, 1], verified=writer.verify_entries(["a"]))


def _manifest(record):
    return json.loads(Path(record["manifest"]["path"]).read_text())


@pytest.mark.parametrize("n_batches", [1, 3, 5])
def test_a_pipelined_quantum_reads_each_window_as_it_is_sealed(tmp_path, monkeypatch, n_batches):
    fixture = _Chain(tmp_path, n_batches=n_batches)
    before = _Predecessor(fixture, monkeypatch)
    # Before the first window is sealed the successor refuses, as it did without the pipeline.
    with pytest.raises(CaptureChainRefused, match="owner status None"):
        fixture.quantum((1, 2))
    next(before.steps)
    assert json.loads(chain.owner_status_path(fixture.prep, 0, 1).read_text())["status"] == "running"
    fixture.quantum((1, 2))
    received = fixture.received[1, 2]
    assert len(received) == n_batches and all(
        torch.equal(read.view(torch.uint8), written.view(torch.uint8))
        for read, written in zip(received, fixture.hidden))
    fragment = chain.read_fragment(fixture.root, fixture.prep, 1, 2)
    assert fragment["input_boundary_sha256"] == chain._boundary_sha256(
        chain.read_fragment(fixture.root, fixture.prep, 0, 1)["boundary"])
    seals = sorted(path.name for path in chain.chain_root(fixture.root).glob("*.boundary-*"))
    assert seals == [f"capture-000-001.boundary-samples-{i:06d}-{i + 1:06d}.json" for i in range(n_batches)]
    boundary = fixture.boundary_files()
    joined = chain.join(fixture.root, census_path=fixture.census)
    assert _manifest(joined) == json.loads(Path(fixture.monolith()["path"]).read_text())
    assert joined["retired_boundary_entries"] == n_batches and not any(path.exists() for path in boundary)
    assert not list(chain.chain_root(fixture.root).glob("*.boundary-*"))


@pytest.mark.parametrize("legacy", [False, True])
def test_a_serial_chain_binds_its_boundary_and_keeps_its_manifest(tmp_path, legacy):
    """A serial reader records what it read too. Only a fragment of the old schema may lack that record."""
    fixture = _Chain(tmp_path, n_batches=3)
    fixture.quantum((0, 1))
    fixture.quantum((1, 2))
    path = chain.fragment_path(fixture.root, 1, 2)
    first = chain.read_fragment(fixture.root, fixture.prep, 0, 1)
    assert "input_boundary_sha256" not in first
    assert json.loads(path.read_text())["input_boundary_sha256"] == chain._boundary_sha256(first["boundary"])
    fixture.reseal(path, "fragment_sha256", lambda fragment: fragment.pop("input_boundary_sha256"))
    with pytest.raises(CaptureChainRefused, match="read another boundary"):
        chain.join(fixture.root, census_path=fixture.census)
    fixture.reseal(path, "fragment_sha256", lambda fragment: fragment.update(
        {"schema": chain.LEGACY_FRAGMENT_SCHEMA} if legacy else
        {"input_boundary_sha256": chain._boundary_sha256(first["boundary"])}))
    assert _manifest(chain.join(fixture.root, census_path=fixture.census)) == json.loads(
        Path(fixture.monolith()["path"]).read_text())


@pytest.mark.parametrize("fault, message", [
    (dict(fail_after=2), "the predecessor failed"),
    (dict(stop_after=2), "never finished .owner status 'running'"),
])
def test_a_pipelined_quantum_refuses_a_failed_and_a_dead_predecessor(tmp_path, monkeypatch, fault, message):
    fixture = _Chain(tmp_path, n_batches=3)
    before = _Predecessor(fixture, monkeypatch, **fault)
    next(before.steps)
    with pytest.raises(RuntimeError, match=message):
        fixture.quantum((1, 2))
    if "stop_after" in fault:
        assert chain.RANGE_STALL_S <= before.now <= chain.RANGE_STALL_S + chain.RANGE_POLL_S
    assert not chain.fragment_path(fixture.root, 1, 2).exists()
    with pytest.raises(CaptureChainRefused):
        chain.join(fixture.root, census_path=fixture.census)
    before.steps.close()


def test_a_failed_predecessor_status_refuses_at_once(tmp_path, monkeypatch):
    fixture = _Chain(tmp_path, n_batches=3)
    before = _Predecessor(fixture, monkeypatch, fail_after=1)

    def sleep(seconds):
        before.now += seconds
        with pytest.raises(RuntimeError, match="predecessor failed"):
            next(before.steps)

    chain.time.sleep = sleep
    next(before.steps)
    with pytest.raises(CaptureChainRefused, match="owner status 'failed'"):
        fixture.quantum((1, 2))
    assert before.now == chain.RANGE_POLL_S
    # The retry drops the failed attempt's seals before it writes its own.
    fixture.quantum((0, 1))
    fixture.quantum((1, 2))
    assert _manifest(chain.join(fixture.root, census_path=fixture.census))["status"] == "complete"


@pytest.mark.parametrize("sealed, message", [(1, "checksum changed"), (2, "read another boundary 1")])
def test_a_pipelined_quantum_refuses_a_boundary_its_predecessor_then_replaced(tmp_path, monkeypatch, sealed, message):
    """A late retry that wrote other bytes, before the read or after it: the entry or the completed record differs."""
    fixture = _Chain(tmp_path, n_batches=2)
    before = _Predecessor(fixture, monkeypatch)

    def retry(seconds):
        before.now += seconds
        before.steps.close()
        fixture.hidden = [hidden + 1 for hidden in fixture.hidden]
        fixture.quantum((0, 1))

    chain.time.sleep = retry
    for _ in range(sealed):
        next(before.steps)
    with pytest.raises(RuntimeError, match=message):
        fixture.quantum((1, 2))
    assert not chain.fragment_path(fixture.root, 1, 2).exists()


def test_boundary_range_seals_refuse_damage_and_a_second_writer(tmp_path, monkeypatch):
    fixture = _Chain(tmp_path, n_batches=2)
    before = _Predecessor(fixture, monkeypatch)
    next(before.steps)
    path = chain.boundary_range_path(fixture.root, (0, 1), (0, 1))
    sealed = path.read_bytes()

    def refuses(message, change):
        path.write_bytes(sealed)
        change()
        with pytest.raises(CaptureChainRefused, match=message):
            fixture.quantum((1, 2))
        path.write_bytes(sealed)

    refuses("does not seal its own content", lambda: path.write_bytes(sealed.replace(b'"samples":[0,1]', b'"samples":[0,2]')))
    refuses("is not a range of this chain", lambda: fixture.reseal(
        path, "range_sha256", lambda document: document.update(prep_sha256="0" * 64)))
    refuses("does not hold batches 0:1", lambda: fixture.reseal(
        path, "range_sha256", lambda document: document.update(boundary=[])))
    # The entry's own bytes are verified before a tensor reaches the forward.
    entry = Path(json.loads(sealed)["boundary"][0]["path"])
    raw = bytearray(entry.read_bytes())
    raw[len(raw) // 2] ^= 1
    entry.write_bytes(raw)
    with pytest.raises(Exception, match="(?i)digest|sha256|differs|changed"):
        fixture.quantum((1, 2))
    # A second owner's seal of the same range is refused, not replaced.
    (tmp_path / "second").mkdir()
    fixture = _Chain(tmp_path / "second", n_batches=2)
    before = _Predecessor(fixture, monkeypatch)
    next(before.steps)
    other = chain.boundary_range_path(fixture.root, (0, 1), (1, 2))
    other.write_bytes(b"another writer")
    with pytest.raises(CaptureChainRefused, match="one owner seals a boundary range, once"):
        next(before.steps)
    assert other.read_bytes() == b"another writer"


@pytest.mark.parametrize("change, message", [
    (lambda fragment: fragment.update(input_boundary_sha256="0" * 64), "read another boundary"),
    (lambda fragment: fragment["boundary"].pop(), "does not hold batches 0:3"),
    (lambda fragment: fragment["boundary"].reverse(), "is not this chain's"),
])
def test_the_join_validates_every_boundary_before_it_retires_one(tmp_path, monkeypatch, change, message):
    fixture = _Chain(tmp_path, n_batches=3)
    before = _Predecessor(fixture, monkeypatch)
    next(before.steps)
    fixture.quantum((1, 2))
    boundary = fixture.boundary_files()
    layers = (1, 2) if "input" in message or "another" in message else (0, 1)
    fixture.reseal(chain.fragment_path(fixture.root, *layers), "fragment_sha256", change)
    with pytest.raises(CaptureChainRefused, match=message):
        chain.join(fixture.root, census_path=fixture.census)
    assert all(path.is_file() for path in boundary)
    assert not (fixture.root / "capture_manifest.json").exists()


def _owner_telemetry(fixture, *layers):
    return json.loads(chain.owner_status_path(fixture.prep, *layers).read_text())["telemetry"]


def test_a_pipelined_reader_reads_through_the_serial_readers_storage_path(tmp_path, monkeypatch):
    """The same budget, readiness check, windows and telemetry (F-03)."""
    from prismaquant import joint_forward_resume
    awaited, await_inputs = [], joint_forward_resume.await_forward_inputs
    monkeypatch.setattr(joint_forward_resume, "await_forward_inputs",
                        lambda references: awaited.append(len(references)) or await_inputs(references))
    seen = {}
    for pipelined in (False, True):
        (tmp_path / str(pipelined)).mkdir()
        fixture = _Chain(tmp_path / str(pipelined), n_batches=3)
        if pipelined:
            before = _Predecessor(fixture, monkeypatch)
            next(before.steps)
        else:
            fixture.quantum((0, 1))
        fixture.quantum((1, 2))
        telemetry = _owner_telemetry(fixture, 1, 2)
        seen[pipelined] = {key: telemetry[key] for key in (
            "prefetch_windows", "read_tensor_bytes", "live_artifact_bytes", "peak_resident_tensor_bytes")}
    assert seen[True] == seen[False] and seen[True]["prefetch_windows"] == 3 and seen[True]["read_tensor_bytes"] > 0
    assert awaited == [1] * 6


def test_a_pipelined_reader_obeys_the_artifact_budget(tmp_path, monkeypatch):
    from prismaquant.streamed_boundary_artifacts import StreamedBoundaryArtifacts
    fixture = _Chain(tmp_path, n_batches=3)
    before = _Predecessor(fixture, monkeypatch)
    next(before.steps)
    authorize = StreamedBoundaryArtifacts.authorize_forward_inputs

    def squeezed(self, references):
        self.config = {**self.config, "max_artifact_bytes": sum(entry.file_bytes for entry in references) - 1}
        return authorize(self, references)

    monkeypatch.setattr(StreamedBoundaryArtifacts, "authorize_forward_inputs", squeezed)
    with pytest.raises(RuntimeError, match="exceed artifact budget"):
        fixture.quantum((1, 2))


@pytest.mark.parametrize("change", [
    lambda entry: entry["metadata"]["identity"].update(kind="cotangent"),
    lambda entry: entry["metadata"]["identity"]["coordinates"].update(probe=0),
    lambda entry: entry["metadata"]["identity"]["coordinates"].update(batch=1),
    lambda entry: entry["metadata"]["identity"].update(slot="boundary-1-1"),
    lambda entry: entry.update(name="boundary-0-1"),
    lambda entry: entry.update(path=entry["path"] + ".other"),
])
def test_a_window_seal_names_exact_boundary_entries(tmp_path, monkeypatch, change):
    fixture = _Chain(tmp_path, n_batches=2)
    before = _Predecessor(fixture, monkeypatch)
    next(before.steps)
    fixture.reseal(chain.boundary_range_path(fixture.root, (0, 1), (0, 1)), "range_sha256",
                   lambda document: change(document["boundary"][0]))
    with pytest.raises(CaptureChainRefused, match="is not this chain's|outside the chain's boundary generation"):
        fixture.quantum((1, 2))


def _next_float(tensor):
    return torch.nextafter(tensor, torch.full_like(tensor, float("inf")))


def _unit_files(fixture, name):
    from prismaquant.cost_stage_checkpoint import unit_path
    return [path.exists() for path in (unit_path(fixture.root / "journal", name), fixture.root / "inputs" / f"{name}.pt")]


def test_a_failed_pipelined_reader_leaves_no_unit_to_block_its_retry(tmp_path, monkeypatch):
    """A producer retry that moved by one unit in the last place must not brick the capture root (F-04)."""
    fixture = _Chain(tmp_path, n_batches=2)
    before = _Predecessor(fixture, monkeypatch)
    next(before.steps), next(before.steps)
    chain.time.sleep = lambda _seconds: before.steps.close()  # the producer dies after it sealed its boundary
    with pytest.raises(CaptureChainRefused, match="owner status 'failed'"):
        fixture.quantum((1, 2))
    assert _unit_files(fixture, "b") == [False, False]
    fixture.hidden = [_next_float(hidden.float()).to(hidden.dtype) for hidden in fixture.hidden]
    fixture.acts["b"], fixture.hessians["b"] = _next_float(fixture.acts["b"]), _next_float(fixture.hessians["b"])
    fixture.quantum((0, 1))
    fixture.quantum((1, 2))
    joined = chain.join(fixture.root, census_path=fixture.census)
    entry = torch.load(fixture.root / _manifest(joined)["entries"]["b"]["path"], weights_only=True)
    assert torch.equal(entry["inputs"], fixture.acts["b"])


def test_a_failed_serial_quantum_keeps_its_units_for_the_replay_check(tmp_path):
    fixture = _Chain(tmp_path, n_batches=2)
    fixture.quantum((0, 1))
    with pytest.raises(RuntimeError, match="fixture quantum failure"):
        fixture.quantum((1, 2), fail=True)
    assert _unit_files(fixture, "b") == [True, True]
    fixture.acts["b"] = _next_float(fixture.acts["b"])
    with pytest.raises(RuntimeError, match="replayed capture differs"):
        fixture.quantum((1, 2))


def test_a_second_writer_cannot_take_a_running_range(tmp_path, monkeypatch):
    fixture = _Chain(tmp_path, n_batches=2)
    # Built before the range runs, so its construction saw a free range.
    with chain.authenticate_quantum_source(
            fixture.root, census_path=fixture.census, model=fixture.source) as source:
        late = chain.ChainQuantum(fixture.root, (0, 1), num_layers=2, source_authentication=source)
        before = _Predecessor(fixture, monkeypatch)
        next(before.steps)
        seal = chain.boundary_range_path(fixture.root, (0, 1), (0, 1))
        kept = seal.read_bytes(), Path(json.loads(seal.read_text())["boundary"][0]["path"]).read_bytes()
        with pytest.raises(CaptureChainRefused, match="have a live attempt"):
            fixture.quantum((0, 1))
        with pytest.raises(CaptureChainRefused, match="have a live attempt"), late.owner():
            pytest.fail("two attempts own one range")
        assert (seal.read_bytes(), Path(json.loads(seal.read_text())["boundary"][0]["path"]).read_bytes()) == kept
        assert json.loads(chain.owner_status_path(fixture.prep, 0, 1).read_text())["status"] == "running"
        list(before.steps)
        with pytest.raises(CaptureChainRefused, match="already complete"), late.owner():
            pytest.fail("a completed range ran again")
    assert not chain.range_claim_path(fixture.root, 0, 1).exists()
    fixture.quantum((1, 2))
    assert _manifest(chain.join(fixture.root, census_path=fixture.census))["status"] == "complete"


def test_a_living_predecessor_is_waited_for_and_a_still_one_is_not(tmp_path, monkeypatch):
    """The claim's beat, on the reader's clock, tells a slow writer from a dead one (F-17)."""
    fixture = _Chain(tmp_path, n_batches=2)
    before = _Predecessor(fixture, monkeypatch, stop_after=1)
    next(before.steps)
    claim = chain.range_claim_path(fixture.root, 0, 1)
    beats = iter(range(1, 4))

    def sleep(seconds):
        before.now += chain.RANGE_STALL_S - 1
        if (beat := next(beats, None)) is not None:
            os.utime(claim, ns=(beat, beat))

    chain.time.sleep = sleep
    with pytest.raises(CaptureChainRefused, match="never finished"):
        fixture.quantum((1, 2))
    assert 3 * (chain.RANGE_STALL_S - 1) < before.now <= 6 * chain.RANGE_STALL_S
    before.steps.close()


def test_a_join_refuses_a_foreign_path_before_it_publishes_or_retires(tmp_path):
    fixture = _Chain(tmp_path, n_batches=3)
    fixture.quantum((0, 1))
    fixture.quantum((1, 2))
    boundary = fixture.boundary_files()
    fixture.reseal(chain.fragment_path(fixture.root, 0, 1), "fragment_sha256",
                   lambda fragment: fragment["boundary"][-1].update(path=str(tmp_path / "elsewhere.pt")))
    with pytest.raises(CaptureChainRefused, match="outside the chain's boundary generation"):
        chain.join(fixture.root, census_path=fixture.census)
    assert all(path.is_file() for path in boundary) and not (fixture.root / "capture_manifest.json").exists()


@pytest.mark.parametrize("n_batches, window", [(1, 1), (5, 2), (8, 4), (9, 4), (3, 8)])
def test_boundary_ranges_tile_the_draw_in_whole_windows(n_batches, window):
    from prismaquant.stage_a_chain_split import check_ranges, require_whole_plane
    ranges = chain.boundary_ranges({"n_batches": n_batches, "boundary_storage": {"prefetch_batches": window}})
    check_ranges(ranges, n_batches=n_batches, group_size=window, where="the boundary's")
    require_whole_plane(ranges, n_batches=n_batches)
    assert all(stop - start == window for start, stop in ranges[:-1])


@pytest.fixture
def pipelined(tmp_path, monkeypatch):
    fixture = _Chain(tmp_path, root=tmp_path / "calibration-cache", prepare=False)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"model": str(fixture.source), "campaign_argv": ["--streaming"],
                                "cwd": str(tmp_path), "python": "python3", "env": {}}))
    monkeypatch.setattr(chain_dispatch, "row_memory_gb", lambda spec, members, census: 7)
    document = chain_dispatch.seal(
        spec, tmp_path, ranges="0:1,1:2", boundary_storage=_boundary_policy(fixture.boundaries),
        timeout_s=3600, bookend_timeout_s=900, pipeline=True)
    assert document["pipeline"] is True
    return fixture, chain_dispatch.round_directory(tmp_path), FakeNative(monkeypatch)


def _submitted(round_dir, **options):
    return [result["name"] for result in chain_dispatch.submit(round_dir, **options)]


def test_a_pipelined_round_starts_a_quantum_beside_its_running_predecessor(pipelined, monkeypatch):
    fixture, round_dir, fleet = pipelined
    assert _submitted(round_dir) == ["prep"]
    fixture.prepare()
    fleet.end(round_dir, "prep")
    assert _submitted(round_dir) == ["capture-000-001"]
    assert _submitted(round_dir) == ["capture-000-001"]  # no window is sealed yet
    before = _Predecessor(fixture, monkeypatch)
    next(before.steps)
    assert _submitted(round_dir) == ["capture-000-001", "capture-001-002"]
    # Its launch names no native producer: that one still runs.
    saved = json.loads((round_dir / "submissions" / "capture-001-002.json").read_text())
    assert len(fleet.submitted) == 3 and saved["row"]["demand"]["gpu"] == 1
    fixture.quantum((1, 2))
    fleet.end(round_dir, "capture-001-002")
    assert _submitted(round_dir) == ["capture-000-001"]  # the join waits for both quanta
    fleet.end(round_dir, "capture-000-001")
    assert _submitted(round_dir) == ["join"]
    chain.join(fixture.root, census_path=fixture.census)
    fleet.end(round_dir, "join")
    assert _submitted(round_dir) == [] and len(fleet.submitted) == 4


def test_a_pipelined_retry_retires_the_failed_reader_and_the_old_seals(pipelined, monkeypatch):
    fixture, round_dir, fleet = pipelined
    _submitted(round_dir)
    fixture.prepare()
    fleet.end(round_dir, "prep")
    _submitted(round_dir)
    before = _Predecessor(fixture, monkeypatch, fail_after=1)
    next(before.steps)
    _submitted(round_dir)
    fleet.end(round_dir, "capture-000-001", returncode=1)
    with pytest.raises(chain_dispatch.ChainDispatchRefused, match="capture-000-001 is failed"):
        _submitted(round_dir)
    # The reader still runs: nothing is retired.
    with pytest.raises(chain_dispatch.ChainDispatchRefused, match="capture-001-002 is running; cannot retry"):
        _submitted(round_dir, retry="capture-000-001")
    seal = chain.boundary_range_path(fixture.root, (0, 1), (0, 1))
    assert seal.exists() and not list((round_dir / "submissions").glob("*.attempt-*"))
    with pytest.raises(RuntimeError, match="predecessor failed"):
        next(before.steps)
    fleet.end(round_dir, "capture-001-002", returncode=1)
    assert _submitted(round_dir, retry="capture-000-001") == ["capture-000-001"]
    assert not seal.exists()
    assert sorted(path.name for path in (round_dir / "submissions").glob("*.attempt-1.json")) == [
        "capture-000-001.attempt-1.json", "capture-001-002.attempt-1.json"]


def test_a_late_native_failure_restarts_the_producer_and_its_successful_reader(pipelined, monkeypatch):
    fixture, round_dir, fleet = pipelined
    _submitted(round_dir)
    fixture.prepare()
    fleet.end(round_dir, "prep")
    _submitted(round_dir)
    before = _Predecessor(fixture, monkeypatch)
    next(before.steps)
    _submitted(round_dir)
    fixture.quantum((1, 2))
    fleet.end(round_dir, "capture-001-002")
    fleet.end(round_dir, "capture-000-001", returncode=1)  # after both wrote complete outputs
    with pytest.raises(chain_dispatch.ChainDispatchRefused, match="capture-000-001 is failed"):
        _submitted(round_dir)
    with pytest.raises(chain_dispatch.ChainDispatchRefused, match="succeeded; cannot retry"):
        _submitted(round_dir, retry="capture-001-002")  # nothing is wrong with the reader alone
    assert _submitted(round_dir, retry="capture-000-001") == ["capture-000-001"]
    assert _unit_files(fixture, "a") == _unit_files(fixture, "b") == [False, False]
    retired = json.loads((round_dir / "submissions" / "capture-001-002.attempt-1.json").read_text())
    assert retired["terminal_result"]["status"] == "succeeded"
    # The fresh generation may differ from the first one.
    fixture.hidden = [hidden + 1 for hidden in fixture.hidden]
    fixture.acts["b"] = _next_float(fixture.acts["b"])
    fixture.quantum((0, 1))
    fleet.end(round_dir, "capture-000-001")
    assert _submitted(round_dir) == ["capture-001-002"]
    fixture.quantum((1, 2))
    fleet.end(round_dir, "capture-001-002")
    assert _submitted(round_dir) == ["join"]
    assert _manifest(chain.join(fixture.root, census_path=fixture.census))["status"] == "complete"


def test_a_killed_attempt_blocks_its_range_until_the_dispatcher_retires_it(pipelined, monkeypatch):
    fixture, round_dir, fleet = pipelined
    _submitted(round_dir)
    fixture.prepare()
    fleet.end(round_dir, "prep")
    _submitted(round_dir)
    before = _Predecessor(fixture, monkeypatch)
    next(before.steps)
    with monkeypatch.context() as killed:  # SIGKILL: no exit path runs, so the claim and ``running`` stay
        killed.setattr(Path, "unlink", lambda *args, **kwargs: None)
        killed.setattr("prismaquant.streamed_boundary_artifacts.StreamedBoundaryArtifacts._publish_status",
                       lambda self: None)
        before.steps.close()
    assert json.loads(chain.owner_status_path(fixture.prep, 0, 1).read_text())["status"] == "running"
    with pytest.raises(CaptureChainRefused, match="--retry retires it"):
        fixture.quantum((0, 1))
    fleet.end(round_dir, "capture-000-001", returncode=137)
    assert _submitted(round_dir, retry="capture-000-001") == ["capture-000-001"]
    fixture.quantum((0, 1))
    chain.require_owner_complete(fixture.prep, 0, 1)


def test_a_retry_without_a_readable_prep_is_a_refusal(pipelined, tmp_path, capsys):
    fixture, round_dir, fleet = pipelined
    _submitted(round_dir)
    fixture.prepare()
    fleet.end(round_dir, "prep")
    _submitted(round_dir)
    fleet.end(round_dir, "capture-000-001", returncode=1)
    chain.prep_path(fixture.root).unlink()
    with pytest.raises(chain_dispatch.ChainDispatchRefused, match="no readable capture chain prep"):
        _submitted(round_dir, retry="capture-000-001")
    assert chain_dispatch.main(["submit", "--workspace", str(tmp_path), "--retry", "capture-000-001"]) == 2
    assert "refused: no readable capture chain prep" in capsys.readouterr().err


def test_wait_polls_for_the_first_window_and_walks_the_pipelined_round(pipelined, monkeypatch):
    from prismaquant import tessera_campaign_rows
    fixture, round_dir, fleet = pipelined
    collect, before, naps = fleet.collect, [], []

    def waiting(state_dir, *, wait=False):
        name = Path(state_dir).parent.name
        if wait and fleet.results[str(state_dir)]["status"] == "running":
            if name == "prep":
                fixture.prepare()
            elif name == "join":
                chain.join(fixture.root, census_path=fixture.census)
            elif name == "capture-001-002":
                fixture.quantum((1, 2))
            fleet.finish(fleet.states[str(state_dir)].job_id)
        return collect(state_dir, wait=wait)

    def nap(seconds):
        naps.append(seconds)
        before.append(_Predecessor(fixture, monkeypatch))
        next(before[0].steps)

    monkeypatch.setattr(tessera_campaign_rows, "collect_rows", waiting)
    monkeypatch.setattr(chain_dispatch, "time", SimpleNamespace(sleep=nap))
    settle = chain_dispatch._native_ending

    def ending(directory, name):
        if name == "capture-000-001" and not chain.fragment_path(fixture.root, 0, 1).exists():
            fixture.quantum((1, 2))  # the reader's poll runs its predecessor to its end
        return settle(directory, name)

    monkeypatch.setattr(chain_dispatch, "_native_ending", ending)
    monkeypatch.setattr(fixture, "quantum", _once(fixture.quantum))
    assert _submitted(round_dir, wait=True) == ["prep", "capture-000-001", "capture-001-002", "join"]
    assert naps == [chain_dispatch.POLL_S]
    chain_dispatch.require_outputs(chain_dispatch.load_round(round_dir),
                                   chain_dispatch.load_round(round_dir)["rows"][-1])


def _once(function):
    results = {}

    def call(*args):
        if args not in results:
            results[args] = function(*args)
        return results[args]
    return call


def test_ready_rows_names_every_row_of_a_level_once(tmp_path, monkeypatch):
    rows = [{"name": name, "kind": kind, **({"boundary": mark} if mark else {})} for name, kind, mark in (
        ("prep", "prep", None), ("q0", "quantum", None), ("q1", "quantum", None),
        ("join-004", "join", 4), ("band-004", "band", 4), ("join-002", "join", 2), ("band-002", "band", 2),
        ("band-set", "band-set", None))]
    document, states = {"rows": rows, "labels": ["q0", "q1"]}, {}
    monkeypatch.setattr(split_dispatch, "native_result", lambda _round, name: {
        "status": "succeeded", "payload_exit": 0, "query_error": None, **states[name]})
    (tmp_path / "submissions").mkdir()

    def end(name, **fault):
        states[name] = fault
        split_dispatch.submission_path(tmp_path, name).write_text("{}")

    def ready():
        return split_dispatch.ready_rows(tmp_path, document)

    assert ready() == ["prep"]
    end("prep")
    assert ready() == ["q0", "q1"]
    end("q0")
    # A row that did not end well holds its readers back, in each of the ways that ``native_ending`` refuses.
    for fault in (dict(status="running", payload_exit=None), dict(payload_exit=3), dict(payload_exit=None),
                  dict(query_error="the broker did not answer")):
        end("q1", **fault)
        assert ready() == []
        with pytest.raises(split_dispatch.SplitDispatchRefused, match="downstream reuse refused"):
            split_dispatch.native_ending(tmp_path, "q1")
    end("q1")
    assert ready() == ["join-004", "join-002"]
    end("join-004")
    end("join-002", status="failed", payload_exit=1)
    assert ready() == ["band-004"]


# -- the GLM sequence ranges ----------------------------------------------------------

class _Source:
    """The routing fixture's context over constant layer scales, without its shard owner."""

    install, unload = Context.install, Context.unload

    def __init__(self):
        self.model = Glm5NextForConditionalGeneration()
        with torch.no_grad():
            self.model.model.language_model.embed_tokens.weight.copy_(torch.linspace(-1, 1, 2 * 4096).reshape(2, -1))
        self.base_model = self.model.model.language_model
        self.layers = self.base_model.layers
        self.layers_prefix, self.num_layers = "model.language_model.layers.", len(self.layers)
        self.device, self.dtype = torch.device("cpu"), torch.bfloat16
        self.install_resolvers = [None] * self.num_layers
        self.audit = SimpleNamespace(observe_layer=lambda *args: None)
        self.ready, self.events = {}, []

    def schedule_prefetch(self, layer):
        if layer < self.num_layers:
            self.ready.setdefault(layer, torch.ones((), dtype=torch.bfloat16))


def _routed_runner():
    from prismaquant.cost_streaming import StreamedCausalLM
    return StreamedCausalLM(_Source(), TinyGlmProfile(), prefetch_lookahead=1, require_prefetched_residency=True)


def _routes(sequence, layer, module, args, kwargs):
    from prismaquant.stage_a_chain_seed import tensor_payload_sha256
    return [tensor_payload_sha256(value) for value in (*args, *kwargs.values())]


def test_routed_sequences_join_by_sequence_and_layer_at_any_runner_count():
    from prismaquant.glm_routing_capture import visit_routed_boundaries, visit_routed_sequences
    generator = torch.Generator().manual_seed(12)
    tokens = torch.randint(0, 2, (3, 8), generator=generator)
    alone = []
    for index in range(3):
        rows = []
        visit_routed_boundaries(_routed_runner(), tokens[index:index + 1],
                                lambda *visited: rows.append(_routes(index, *visited)))
        alone.append(rows)
    want = [(sequence, layer, alone[sequence][layer - 3]) for sequence in range(3) for layer in range(3, 45)]
    visits, final = visit_routed_sequences([_routed_runner()], tokens, _routes)
    assert visits == want and len(set(final)) == 3
    for runners, map_fn in ((2, threaded_map(2)), (3, reversed_map), (5, reversed_map)):
        assert visit_routed_sequences(
            [_routed_runner() for _ in range(runners)], tokens, _routes, map_fn=map_fn) == (visits, final)


def test_routed_sequences_refuse_a_shared_runner_a_lost_range_and_a_skipped_boundary():
    from prismaquant.glm_routing_capture import visit_routed_sequences
    tokens = torch.zeros(2, 4, dtype=torch.int64)
    runner = _routed_runner()
    with pytest.raises(ValueError, match="distinct runners"):
        visit_routed_sequences([runner, runner], tokens, _routes)
    with pytest.raises(RuntimeError, match="did not visit each boundary once"):
        visit_routed_sequences([runner, _routed_runner()], tokens, _routes,
                               map_fn=lambda function, items: map(function, list(items)[:1]))
    broken = _routed_runner()
    broken.model.model.language_model.layers[7].mlp.forward = lambda hidden: hidden
    with pytest.raises((RuntimeError, AttributeError), match="omitted its expert boundary|experts"):
        broken.model.model.language_model.layers[7].forward = lambda hidden_states, **kwargs: hidden_states
        visit_routed_sequences([broken], tokens, _routes)


def test_routed_sequences_refuse_repeated_ranges_and_final_states_and_take_any_iterable():
    from prismaquant.glm_routing_capture import visit_routed_sequences
    tokens = torch.zeros(2, 4, dtype=torch.int64)

    def twice(function, items):
        return map(function, [items[0], items[0], items[1]])

    with pytest.raises(RuntimeError, match=r"visited \(0, 3\) twice"):
        visit_routed_sequences([_routed_runner(), _routed_runner()], tokens, _routes, map_fn=twice)
    runner = _routed_runner()
    visit = runner.visit_layer_batches
    runner.visit_layer_batches = lambda batches, visitor, *, boundary_consumer: visit(
        batches, visitor, boundary_consumer=lambda index, hidden: [boundary_consumer(0, hidden) for _ in range(2)])
    with pytest.raises(RuntimeError, match="visited 0 twice"):
        visit_routed_sequences([runner], tokens, _routes)
    visits, final = visit_routed_sequences((_routed_runner() for _ in range(2)), tokens, _routes)
    assert len(visits) == 2 * 42 and len(final) == 2
    with pytest.raises(ValueError, match="n >= 1"):
        visit_routed_sequences([_routed_runner()], tokens[:0], _routes)


def test_a_final_hidden_join_holds_each_record_to_one_layer_and_its_file(tmp_path):
    from prismaquant import glm_mtp_capture as capture, perturbed_x_cache
    from prismaquant.joint_adjoint_checkpoints import exact_entry_record
    session = {"generation": "g", "run_identity_sha256": "a" * 64}

    def part(index, *, layer=8, **change):
        directory = tmp_path / f"{index}-{layer}-{len(list(tmp_path.iterdir()))}"
        directory.mkdir()
        identity = {"kind": "final_hidden", "session": session, "slot": f"final-hidden-{index}",
                    "coordinates": {"batch": index, "layer": layer}, **change}
        return [exact_entry_record(perturbed_x_cache.write_exact_activation_cache_entry(
            directory, f"final-hidden-{index}", torch.full((1, 2, 4), float(layer)), identity=identity,
            max_tensor_bytes=32, max_file_bytes=1 << 16))], []

    good = [part(1), part(0)]
    records, _check = capture.join_final_hidden(good, 2, layer=8, session=session)
    assert [record["name"] for record in records] == ["final-hidden-0", "final-hidden-1"]
    for bad in (part(0, layer=7), part(0, kind="boundary"), part(0, slot="final-hidden-1"),
                part(0, session={**session, "generation": "other"})):
        with pytest.raises(RuntimeError, match="is not layer .* in one session"):
            capture.join_final_hidden([good[0], bad], 2)
    for expected in (dict(layer=7), dict(session={**session, "generation": "other"})):
        with pytest.raises(RuntimeError, match="is not layer .* in one session"):
            capture.join_final_hidden(good, 2, **expected)
    with pytest.raises(RuntimeError, match="at least one sequence"):
        capture.join_final_hidden([], 0)
    path = Path(records[1]["path"])
    raw = path.read_bytes()
    path.write_bytes(raw[:-1])
    with pytest.raises(RuntimeError, match="not the size its record names"):
        capture.join_final_hidden(good, 2)
    path.unlink()
    with pytest.raises(RuntimeError, match="is missing"):
        capture.join_final_hidden(good, 2)


def test_final_hidden_ranges_join_to_the_single_pass(mtp_source, tmp_path):
    from prismaquant import glm_mtp_capture as capture
    env = mtp_source
    reference = mtp_runner(env, name="offload-reference")
    try:
        with torch.inference_mode():
            boundaries = reference.capture_boundaries(env.ids)
    finally:
        reference.shutdown()
    manifest = write_boundaries(env, boundaries.activations_cpu[LAST])
    session = {"generation": "g", "run_identity_sha256": "0" * 64}
    ordered = capture.ordered_boundary_records(manifest, N_SEQUENCES, layer=LAST)
    largest = max(record["tensor_bytes"] for record in ordered)

    def write(samples, tag):
        runner = mtp_runner(env, name=f"offload-{tag}")
        try:
            runner.context.schedule_prefetch(LAST)
            runner.context.install(LAST, require_prefetched=True, prefetch_following=False)
            return capture.write_final_hidden(
                runner, env.ids, ordered, boundary_session=manifest["session"], layer=LAST,
                out_dir=tmp_path / tag, session=session, read_ahead_bytes=2 * largest,
                head=runner._head(), samples=samples)
        finally:
            runner.shutdown()

    def content(records):
        return [{key: value for key, value in record.items() if key != "path"} for record in records]

    records, head_check = write(None, "whole")
    for width in range(2, N_SEQUENCES + 1):
        cuts = [round(index * N_SEQUENCES / width) for index in range(width + 1)]
        parts = [write(pair, f"part-{width}-{pair[0]}") for pair in zip(cuts, cuts[1:])]
        joined, joined_check = capture.join_final_hidden(reversed(parts), N_SEQUENCES)
        assert content(joined) == content(records) and joined_check == head_check
    with pytest.raises(RuntimeError, match="each of"):
        capture.join_final_hidden(parts[1:], N_SEQUENCES)
    with pytest.raises(RuntimeError, match="each of"):
        capture.join_final_hidden([*parts, parts[0]], N_SEQUENCES)
    with pytest.raises(RuntimeError, match="check the head on every sequence"):
        capture.join_final_hidden([(parts[0][0], []), *parts[1:]], N_SEQUENCES)
    foreign = json.loads(json.dumps(parts[0][0]))
    foreign[0]["metadata"]["identity"]["session"]["generation"] = "other"
    with pytest.raises(RuntimeError, match="one session"):
        capture.join_final_hidden([(foreign, parts[0][1]), *parts[1:]], N_SEQUENCES)
    with pytest.raises(RuntimeError, match="not a range"):
        write((N_SEQUENCES, N_SEQUENCES + 1), "outside")


# -- the probe's sequence ranges ------------------------------------------------------

def _probe_part(checkpoint, root, ids, samples, *, rows_limit):
    import pickle
    from prismaquant import incremental_probe as probe
    from prismaquant.streaming_model import _build_streaming_context
    tag = "whole" if samples is None else f"{samples[0]}-{samples[1]}"
    act = root / f"act-{tag}"
    context = _build_streaming_context(
        str(checkpoint), device=torch.device("cpu"), dtype=torch.float32, offload_folder=str(root / f"off-{tag}"),
        layers_per_shard=1, max_cache_slots=2, prefetch_workers=1, prefetch_min_available_gb=0,
        cache_headroom_gb=0, attn_implementation="eager")
    try:
        with probe._ActRowCache(str(act), rows_limit, None if samples is None else samples[0]) as rows:
            stats, routing, _embeds, _final = probe._probe_forward(
                context, calib=ids if samples is None else ids[slice(*samples)], scope=".*", exclude="(?!)",
                act_rows=rows, prefetch_lookahead=1)
        heads = probe._resident_linear_fqns(context.model, context.layers_prefix, context.num_layers)
    finally:
        context.shutdown()
    payload = {"stats": stats, **routing, "meta": {
        "nsamples": len(ids), "calib_hash": calibration_data_hash(ids),
        "activation_rows_limit": rows_limit, "activation_cache_dir": str(act)}}
    if samples is not None:
        payload = probe.probe_part(rows, payload, sequences=samples, tokens=ids.size(-1), resident_names=heads)
    path = root / f"probe-{tag}.pkl"
    path.write_bytes(pickle.dumps(payload))
    return path, payload, act


def _rows(directory):
    return {path.name: torch.load(path, weights_only=True) for path in sorted(Path(directory).glob("*.pt"))}


def _same_rows(got, want, *, exact):
    assert got.keys() == want.keys()
    for name, row in want.items():
        assert torch.equal(got[name]["row_indices"], row["row_indices"])
        if exact:
            assert torch.equal(got[name]["inputs"], row["inputs"])
        else:
            torch.testing.assert_close(got[name]["inputs"], row["inputs"])


def test_probe_ranges_join_to_the_whole_draws_rows(tmp_path, monkeypatch, engine):
    import pickle
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from prismaquant.incremental_probe import join_probe_parts
    monkeypatch.setenv("PRISMAQUANT_ACT_CACHE_WORKERS", "1")
    monkeypatch.setenv("PRISMAQUANT_LAYER_READ_THREADS", "1")
    torch.manual_seed(12)
    config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, head_dim=8, tie_word_embeddings=False)
    config._attn_implementation = "eager"
    Qwen3ForCausalLM(config).eval().save_pretrained(tmp_path / "model")
    ids = torch.randint(0, 32, (5, 6), generator=torch.Generator().manual_seed(12))
    # 11 rows of 30: the keyed selection must cut across the ranges.
    _path, whole, whole_act = _probe_part(tmp_path / "model", tmp_path, ids, None, rows_limit=11)
    parts = [_probe_part(tmp_path / "model", tmp_path, ids, samples, rows_limit=11)[0]
             for samples in ((0, 2), (2, 4), (4, 5))]
    results = []
    for width, order in ((1, parts), (2, parts[::-1]), (4, [parts[1], parts[2], parts[0]])):
        engine(width)
        joined = join_probe_parts(order, tmp_path / f"joined-{width}.pkl", tmp_path / f"act-joined-{width}")
        assert pickle.loads((tmp_path / f"joined-{width}.pkl").read_bytes()) == joined
        joined["meta"].pop("activation_cache_dir")
        results.append((joined, _rows(tmp_path / f"act-joined-{width}")))
    for joined, rows in results:
        assert joined == results[0][0]
        _same_rows(rows, results[0][1], exact=True)
    joined, rows = results[0]
    assert joined["stats"] == whole["stats"]
    assert joined["meta"]["sequence_ranges"] == [[0, 2], [2, 4], [4, 5]]
    assert joined["meta"]["calib_hash"] == calibration_data_hash(ids)
    _same_rows(rows, _rows(whole_act), exact=False)  # a smaller batch may round a matmul differently
    with pytest.raises(RuntimeError, match="do not tile"):
        join_probe_parts(parts[:2], tmp_path / "gap.pkl", tmp_path / "act-gap")
    with pytest.raises(RuntimeError, match="do not tile"):
        join_probe_parts([*parts, parts[1]], tmp_path / "twice.pkl", tmp_path / "act-twice")

    def tampered(change):
        payload = pickle.loads(parts[1].read_bytes())
        change(payload)
        (tmp_path / "tampered.pkl").write_bytes(pickle.dumps(payload))
        return [parts[0], tmp_path / "tampered.pkl", parts[2]]

    name = "model.layers.0.mlp.up_proj"
    for change in (lambda part: part["probe"]["meta"].update(calib_hash="0" * 32),
                   lambda part: part["probe"]["stats"][name].update(w_max_abs=9.0),
                   lambda part: part.update(tokens=7)):
        with pytest.raises(RuntimeError, match="not ranges of one draw over one model"):
            join_probe_parts(tampered(change), tmp_path / "bad.pkl", tmp_path / "act-bad")
    next((tmp_path / "act-2-4").glob("*up_proj.pt")).unlink()
    with pytest.raises(RuntimeError, match="does not hold one row file for each unit"):
        join_probe_parts(parts, tmp_path / "bad.pkl", tmp_path / "act-bad")
    assert not (tmp_path / "bad.pkl").exists()


def test_the_probe_cli_runs_ranges_and_joins_them(tmp_path, monkeypatch):
    """``main`` itself: a part keeps the whole draw's identity, and the join reads no model."""
    import pickle
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from prismaquant import gpu_guard, incremental_probe as probe, measure_quant_cost, schemas
    monkeypatch.setattr(gpu_guard, "require_cuda_hot_path", lambda *args, **kwargs: torch.device("cpu"))
    monkeypatch.setattr(calibration_data, "load_calibration_tokenizer", lambda *args: None)
    torch.manual_seed(12)
    config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, head_dim=8, tie_word_embeddings=False)
    Qwen3ForCausalLM(config).eval().save_pretrained(tmp_path / "model")
    ids = torch.randint(0, 32, (3, 6), generator=torch.Generator().manual_seed(12))
    monkeypatch.setattr(probe, "load_calibration", lambda *args, **kwargs: ids)

    def run(tag, *extra):
        monkeypatch.setattr(sys, "argv", [
            "incremental_probe", "--model", str(tmp_path / "model"), "--dataset", "draw", "--nsamples", "3",
            "--seqlen", "6", "--device", "cpu", "--dtype", "fp32", "--output", str(tmp_path / f"{tag}.pkl"),
            "--activation-cache-dir", str(tmp_path / f"act-{tag}"), "--work-dir", str(tmp_path / f"work-{tag}"),
            "--activation-rows-limit", "7", "--prefetch-lookahead", "1", *extra])
        probe.main()
        return pickle.loads((tmp_path / f"{tag}.pkl").read_bytes())

    whole = run("whole")
    parts = [run(f"part-{start}", "--sequence-range", f"{start}:{stop}") for start, stop in ((2, 3), (0, 2))]
    assert [part["sequences"] for part in parts] == [[2, 3], [0, 2]]
    # A part is not a probe: the readers of a probe refuse it as they are.
    with pytest.raises(schemas.SchemaValidationError, match="stats"):
        schemas.validate_probe_payload(parts[0])
    with pytest.raises(KeyError, match="stats"):
        measure_quant_cost.prepare_cost_context(
            str(tmp_path / "part-2.pkl"), str(tmp_path / "act-part-2"), "FP8_E4M3", False)
    schemas.validate_probe_payload(whole)
    with monkeypatch.context() as patch:
        patch.setattr(probe, "_build_streaming_context", lambda *a, **k: pytest.fail("the join built a model"))
        joined = run("joined", "--join-parts", str(tmp_path / "part-2.pkl"), str(tmp_path / "part-0.pkl"))
    assert joined["stats"] == whole["stats"]
    assert joined["meta"] == {**whole["meta"], "activation_cache_dir": str(tmp_path / "act-joined"),
                              "sequence_ranges": [[0, 2], [2, 3]]}
    _same_rows(_rows(tmp_path / "act-joined"), _rows(tmp_path / "act-whole"), exact=False)
    with pytest.raises(SystemExit, match="not in the 3-sequence draw"):
        run("outside", "--sequence-range", "2:4")
    for text in ("0:1:2", "0", "2:1", "1:1", "a:b", "-1:2"):
        with pytest.raises(SystemExit) as refused, redirect_stderr(io.StringIO()) as err:
            run("malformed", f"--sequence-range={text}")
        assert refused.value.code == 2 and "one range A:B" in err.getvalue()
    # The join names no model and no work directory; a probe needs both.
    monkeypatch.setattr(sys, "argv", [
        "incremental_probe", "--output", str(tmp_path / "bare.pkl"), "--activation-cache-dir", str(tmp_path / "act-bare"),
        "--join-parts", str(tmp_path / "part-2.pkl"), str(tmp_path / "part-0.pkl")])
    probe.main()
    assert pickle.loads((tmp_path / "bare.pkl").read_bytes())["stats"] == whole["stats"]
    monkeypatch.setattr(sys, "argv", ["incremental_probe", "--output", "o", "--activation-cache-dir", "a"])
    with pytest.raises(SystemExit) as refused, redirect_stderr(io.StringIO()) as err:
        probe.main()
    assert refused.value.code == 2 and "--model and --work-dir" in err.getvalue()


def _made_part(root, start, stop, *, draw=3, tokens=4, limit=5, routers=None, units=("m.unit",), width=2):
    """A range row's part without a model: each input row holds its own global row number."""
    from prismaquant import incremental_probe as probe
    act = root / f"act-{start}-{stop}"
    with probe._ActRowCache(str(act), limit, start) as rows:
        rows.start_rows(tokens)
        for unit in units:
            numbers = torch.arange(start * tokens, stop * tokens, dtype=torch.float32)
            rows.keep(unit, numbers[:, None].expand(-1, width))
        rows.flush()
    seen = (stop - start) * tokens
    stats = {unit: {"n_params": 1, "n_tokens_seen": seen, "route_prob": None, "router_path": None, "expert_id": None,
                    "in_features": width} for unit in units}
    routers = {} if routers is None else routers
    payload = {"stats": stats, "router_counts": routers, "router_totals": dict.fromkeys(routers, seen),
               "router_active_counts": {name: dict.fromkeys(mass, 1) for name, mass in routers.items()},
               "expert_info": {}, "meta": {"nsamples": draw, "activation_rows_limit": limit,
                                           "activation_cache_dir": str(act)}}
    part = probe.probe_part(rows, payload, sequences=(start, stop), tokens=tokens, resident_names=[])
    path = root / f"part-{start}-{stop}.pkl"
    path.write_bytes(pickle.dumps(part))
    return path


def test_probe_ranges_sum_the_router_tables_exactly(tmp_path):
    from prismaquant.incremental_probe import join_probe_parts
    masses = [{"0": 0.1, "10": 0.3}, {"2": 0.7, "0": 0.2}, {"0": 0.3, "10": 1e-17}]
    paths = [_made_part(tmp_path, index, index + 1, routers={"gate": mass, "idle": {}})
             for index, mass in enumerate(masses)]
    joined = join_probe_parts(paths[::-1], tmp_path / "joined.pkl", tmp_path / "act")
    assert joined["router_counts"] == {"gate": {"0": 0.6, "2": 0.7, "10": 0.3}, "idle": {}}
    assert list(joined["router_counts"]["gate"]) == ["0", "2", "10"]
    assert joined["router_totals"] == {"gate": 12, "idle": 12}
    assert joined["router_active_counts"]["gate"] == {"0": 3, "2": 1, "10": 2}
    assert joined["stats"]["m.unit"]["n_tokens_seen"] == 12
    assert joined["expert_route_stats"]["gate"]["prob"]["2"] == 0.7 / 12


def test_a_probe_range_refuses_a_unit_without_a_row_for_each_position(tmp_path):
    from prismaquant.incremental_probe import _ActRowCache
    stats = {"dense": {"n_tokens_seen": 12}, "expert": {"n_tokens_seen": 5}}
    _ActRowCache(str(tmp_path / "whole"), 4).require_every_position(stats, 12)
    ranged = _ActRowCache(str(tmp_path / "part"), 4, 2)
    ranged.require_every_position({"dense": stats["dense"]}, 12)
    with pytest.raises(RuntimeError, match=r"1 routed units .*\['expert'\]"):
        ranged.require_every_position(stats, 12)
    # A routed expert that saw every token saw them by route: its count proves no order.
    with pytest.raises(RuntimeError, match=r"1 routed units .*\['full'\]"):
        ranged.require_every_position({"full": {"n_tokens_seen": 12, "router_path": "gate"}}, 12)


def _edit_part(path, change):
    part = pickle.loads(path.read_bytes())
    change(part)
    path.write_bytes(pickle.dumps(part))


def _rewrite_rows(path, change, unit="m.unit"):
    """Change one row file and record its new digest, as a writer with a fault would."""
    part = pickle.loads(path.read_bytes())
    name = f"{unit.replace('.', '__')}.pt"
    target = Path(part["directory"]) / name
    payload = torch.load(target, weights_only=True)
    change(payload)
    torch.save(payload, target)
    part["rows"][name]["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    path.write_bytes(pickle.dumps(part))


@pytest.mark.parametrize("fault, message", [
    # F-01: another unit's name, a sibling's rows, rows out of the range or out of order, and inputs of another shape.
    (lambda path: _rewrite_rows(path, lambda rows: rows.update(name="evil")), "holds rows of 'evil'"),
    (lambda path: _rewrite_rows(path, lambda rows: rows["row_indices"].sub_(4)), "does not hold the rows of sequences"),
    (lambda path: _rewrite_rows(path, lambda rows: rows["row_indices"].fill_(5)), "does not hold the rows of sequences"),
    (lambda path: _rewrite_rows(path, lambda rows: rows.pop("row_indices")), "does not hold the rows of sequences"),
    (lambda path: _rewrite_rows(path, lambda rows: rows.update(inputs=rows["inputs"][:2], row_indices=rows["row_indices"][:2])),
     "does not hold the rows of sequences"),
    (lambda path: _rewrite_rows(path, lambda rows: rows.update(inputs=rows["inputs"][:, :1])), "not its unit's"),
    (lambda path: _rewrite_rows(path, lambda rows: rows.update(inputs=rows["inputs"][:2])), "not its unit's"),
    (lambda path: _rewrite_rows(path, lambda rows: rows.update(inputs=rows["inputs"].long())), "not its unit's"),
    (lambda path: _rewrite_rows(path, lambda rows: rows.update(inputs=rows["inputs"].bfloat16())), "in 2 forms"),
    (lambda path: _rewrite_rows(path, lambda rows: rows.update(row_selection="first rows")), "under 'first rows'"),
    # The row files are the ones the part was written with, all of them and no others.
    (lambda path: (path.parent / "act-1-2" / "m__unit.pt").write_bytes(b"torn"), "is not the row file its probe part names"),
    (lambda path: (path.parent / "act-1-2" / "m__unit.pt").unlink(), "one row file for each unit"),
    (lambda path: (path.parent / "act-1-2" / "stray.pt").write_bytes(b""), "one row file for each unit"),
    (lambda path: _edit_part(path, lambda part: part["rows"].clear()), "one row file for each unit"),
    (lambda path: _edit_part(path, lambda part: part.update(directory=part["directory"].replace("1-2", "0-1"))),
     "two probe parts name one row directory"),
    # Units that a range cannot number, and counts that its positions do not give.
    (lambda path: [_edit_part(part, lambda part: part["probe"]["stats"]["m.unit"].update(router_path="gate"))
                   for part in path.parent.glob("part-*.pkl")], "did not see every position"),
    (lambda path: _edit_part(path, lambda part: part["probe"]["stats"]["m.unit"].update(n_tokens_seen=3)),
     "did not see every position"),
    # Router tables of another roster, or with a mass that the positions cannot give.
    (lambda path: _edit_part(path, lambda part: part["probe"]["router_counts"].update(late={"0": 0.75})), "other routers"),
    (lambda path: _edit_part(path, lambda part: part["probe"]["router_counts"].pop("gate")), "other routers"),
    (lambda path: _edit_part(path, lambda part: part["probe"]["router_totals"].update(gate=5)), "other routers or totals"),
    (lambda path: _edit_part(path, lambda part: part["probe"]["router_counts"]["gate"].update({"0": float("nan")})),
     "impossible mass"),
    (lambda path: _edit_part(path, lambda part: part["probe"]["router_counts"]["gate"].update({"3": 1.0})),
     "impossible mass"),
    (lambda path: path.write_bytes(pickle.dumps(pickle.loads(path.read_bytes())["probe"])), "is not a prismaquant"),
])
def test_a_refused_probe_join_leaves_its_outputs_alone(tmp_path, fault, message):
    from prismaquant.incremental_probe import join_probe_parts
    parts = [_made_part(tmp_path, *pair, routers={"gate": {"0": 0.5}}) for pair in ((0, 1), (1, 2), (2, 3))]
    output, act = tmp_path / "joined.pkl", tmp_path / "act"
    joined = join_probe_parts(parts, output, act)
    rows = torch.load(act / "m__unit.pt", weights_only=True)
    assert rows["inputs"][:, 0].tolist() == rows["row_indices"].tolist() and rows["row_indices"].unique().numel() == 5
    kept = output.read_bytes(), _tree(act)
    # A join takes a new directory: a later one cannot touch these rows, even when it succeeds elsewhere.
    with pytest.raises(RuntimeError, match="already holds files"):
        join_probe_parts(parts, output, act)
    fault(parts[1])
    with pytest.raises(RuntimeError, match=message):
        join_probe_parts(parts, output, tmp_path / "act-again")
    assert (output.read_bytes(), _tree(act)) == kept and pickle.loads(kept[0]) == joined
    assert not [path for path in tmp_path.iterdir() if "again" in path.name]  # nor a private one left behind


def test_a_probe_join_refuses_no_parts_and_its_own_inputs(tmp_path):
    from prismaquant.incremental_probe import join_probe_parts
    parts = [_made_part(tmp_path, *pair) for pair in ((0, 1), (1, 3))]
    with pytest.raises(RuntimeError, match="at least one part"):
        join_probe_parts([], tmp_path / "o.pkl", tmp_path / "act")
    (tmp_path / "alias").symlink_to(tmp_path / "act-0-1")
    for output, act in ((parts[0], tmp_path / "act"), (tmp_path / "o.pkl", tmp_path / "act-0-1"),
                        (tmp_path / "o.pkl", tmp_path / "alias"), (tmp_path / "o.pkl", tmp_path / "act-1-3" / "in"),
                        (tmp_path / "o.pkl", tmp_path)):
        kept = _tree(tmp_path)
        with pytest.raises(RuntimeError, match="writes over none of its inputs"):
            join_probe_parts(parts, output, act)
        assert _tree(tmp_path) == kept


@pytest.mark.parametrize("where", ["source", "joined"])
def test_probe_index_cannot_replace_an_activation_row(tmp_path, where):
    from prismaquant.incremental_probe import join_probe_parts

    parts = [_made_part(tmp_path, *pair, units=("a",)) for pair in ((0, 1), (1, 3))]
    act = tmp_path / "new"
    target = (act if where == "joined" else tmp_path / "act-0-1") / "a.pt"
    alias = tmp_path / "index"
    alias.symlink_to(target)
    before = _tree(tmp_path)
    for output in (target, alias):
        with pytest.raises(RuntimeError, match=f"overlaps the {where} activation rows"):
            join_probe_parts(parts, output, act)
        assert _tree(tmp_path) == before and not act.exists() and alias.is_symlink()
    if where == "source":
        backing = target.rename(tmp_path / "backing")
        target.symlink_to(backing)
        with pytest.raises(RuntimeError, match="overlaps the source activation rows"):
            join_probe_parts(parts, backing, act)
        assert _tree(tmp_path) == before | {"backing": before["act-0-1/a.pt"]} and not act.exists()


@pytest.mark.parametrize("after", [False, True])
def test_probe_index_sync_error_preserves_the_visible_pair(tmp_path, monkeypatch, after):
    import stat
    from prismaquant.incremental_probe import join_probe_parts

    parts = [_made_part(tmp_path, *pair, units=("a",)) for pair in ((0, 1), (1, 3))]
    old, new, index = tmp_path / "old", tmp_path / "new", tmp_path / "index.pkl"
    join_probe_parts(parts, index, old)
    sync = os.fsync

    def fail(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode) == after:
            raise OSError("index sync")
        sync(fd)
    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="index sync"):
        join_probe_parts(parts, index, new)
    visible = Path(pickle.loads(index.read_bytes())["meta"]["activation_cache_dir"])
    assert visible == (new if after else old) and new.exists() is after
    assert torch.load(visible / "a.pt", weights_only=True)["name"] == "a"
    assert _tree(visible) == _tree(old) and not list(tmp_path.glob(".new.join-*"))


@pytest.mark.parametrize("where", ["save", "publish"])
def test_a_probe_join_that_fails_late_drains_its_saves_and_publishes_nothing(tmp_path, monkeypatch, engine, where):
    from prismaquant import cost_stage_checkpoint, incremental_probe as probe
    engine(2)
    units = ("m.a", "m.b", "m.c", "m.d")
    parts = [_made_part(tmp_path, *pair, units=units) for pair in ((0, 1), (1, 3))]
    before, active = threading.active_count(), []
    save = probe._save_act_rows

    def saving(target, name, *rest):
        active.append(name)
        try:
            if name == "m.a" and where == "save":
                raise OSError("the disk is full")
            return save(target, name, *rest)
        finally:
            active.remove(name)

    monkeypatch.setattr(probe, "_save_act_rows", saving)
    if where == "publish":
        monkeypatch.setattr(cost_stage_checkpoint, "atomic_write_bytes",
                            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("the disk is full")))
    for _ in range(3):
        with pytest.raises(OSError, match="the disk is full"):
            probe.join_probe_parts(parts, tmp_path / "joined.pkl", tmp_path / "act")
        assert not active and not (tmp_path / "joined.pkl").exists() and not (tmp_path / "act").exists()
        assert not list(tmp_path.glob(".act.join-*"))
    assert threading.active_count() <= before + 2  # the engine's own threads, whatever the number of joins


def test_the_row_cache_ends_its_threads_and_refuses_a_used_range_directory(tmp_path):
    from prismaquant.incremental_probe import _ActRowCache

    def savers():
        return [thread for thread in threading.enumerate() if thread.name.startswith("act-save")]

    assert not savers()
    with pytest.raises(RuntimeError, match="the forward failed"), _ActRowCache(str(tmp_path / "act"), 4, 0) as rows:
        rows.start_rows(4)
        rows.keep("unit", torch.ones(4, 2))
        rows.flush()
        raise RuntimeError("the forward failed")
    assert not savers()
    with _ActRowCache(str(tmp_path / "whole"), 4) as rows:
        rows.keep("a.b", torch.ones(4, 2))
        rows.keep("a/b", torch.ones(4, 2))
        with pytest.raises(RuntimeError, match="share the act/ file a__b.pt"):
            rows.flush()
    (tmp_path / "act" / "unit.pt").touch()
    with pytest.raises(RuntimeError, match="each sequence range needs its own directory"):
        _ActRowCache(str(tmp_path / "act"), 4, 1)


def test_probe_part_rows_follow_the_role_of_each_unit():
    """A body unit has T rows a sequence, the head none for the last position, an MTP unit none for the last two."""
    from prismaquant import incremental_probe as probe
    entry = dict(router_path=None, in_features=2)
    part = {"sequences": [1, 3], "tokens": 5, "resident_names": ["head"], "probe": {
        "meta": {"activation_rows_limit": 100}, "stats": {
            "body": dict(entry, n_tokens_seen=10), "head": dict(entry, n_tokens_seen=8),
            "mtp.layers.0.proj": dict(entry, n_tokens_seen=6),
            "experts.up": dict(entry, n_tokens_seen=10, _packed_experts_module="experts"),
            "experts.down": dict(entry, n_tokens_seen=10, _packed_experts_module="experts", in_features=3)}}}
    units = probe._part_units(part)
    assert {name: unit["rows"].tolist() for name, unit in units.items()} == {
        "body": list(range(5, 15)), "experts": list(range(5, 15)),
        "head": [5, 6, 7, 8, 10, 11, 12, 13], "mtp.layers.0.proj": [3, 4, 5, 6, 7, 8]}
    assert units["experts"]["widths"] == {2, 3} and units["head"]["limit"] == probe.LM_HEAD_ROWS


# -- batched calibration tokenization -------------------------------------------------

def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    vocabulary = {"<s>": 0, "</s>": 1, "<unk>": 2, **{f"w{index}": index + 3 for index in range(50)}}
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 0)])
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="</s>", unk_token="<unk>")


class _OneByOne:
    """The same tokenizer without its batch call: the loader's one-document path."""

    def __init__(self, tokenizer):
        self.tokenizer, self.eos_token_id, self.calls = tokenizer, tokenizer.eos_token_id, 0

    def __call__(self, text, **options):
        assert isinstance(text, str)
        self.calls += 1
        return self.tokenizer(text, **options)


def _documents(count=90, seed=12):
    rng = random.Random(seed)
    return [" ".join(f"w{rng.randrange(55)}" for _ in range(rng.choice((0, 1, 3, 9, 40)))) for _ in range(count)]


def _serial_draw(tokenizer, texts, n_samples, seqlen, seed):
    """``load_calibration``'s selection, one document at a time: the reference."""
    order = list(range(len(texts)))
    if seed != 42:
        random.Random(seed).shuffle(order)
    rng, samples, used = random.Random(seed), [], set()
    for document in order:
        ids = tokenizer(texts[document], return_tensors="pt", truncation=False).input_ids
        if ids.size(1) >= seqlen:
            start = rng.randint(0, ids.size(1) - seqlen)
            samples.append(ids[0, start:start + seqlen])
            used.add(document)
            if len(samples) >= n_samples:
                break
    buffer = []
    for document in order:
        if len(samples) >= n_samples:
            break
        if document in used:
            continue
        buffer += tokenizer(texts[document], return_tensors="pt", truncation=False).input_ids[0].tolist()
        buffer.append(tokenizer.eos_token_id)
        while len(buffer) >= seqlen and len(samples) < n_samples:
            samples.append(torch.tensor(buffer[:seqlen]))
            buffer = buffer[seqlen:]
    return torch.stack(samples[:n_samples])


def _token_and_mask_hashes(ids, eos):
    """The int64 draw hash, the campaign's int32 hash, and the hash of a mask that EOS closes."""
    return (calibration_data_hash(ids), hashlib.sha256(ids.to(torch.int32).numpy().tobytes()).hexdigest(),
            hashlib.sha256((ids != eos).numpy().tobytes()).hexdigest())


@pytest.mark.parametrize("parallel", ["false", "true"])
@pytest.mark.parametrize("batch", [1, 2, 64])
@pytest.mark.parametrize("seed", [42, 7])
def test_batched_tokenization_keeps_the_token_and_mask_hashes(tmp_path, monkeypatch, parallel, batch, seed):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", parallel)
    monkeypatch.setattr(calibration_data, "TOKENIZER_BATCH", batch)
    tokenizer, texts = _tokenizer(), _documents()
    assert tokenizer.is_fast
    corpus = tmp_path / "draw.jsonl"
    corpus.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts))
    for n_samples, seqlen in ((3, 16), (25, 16), (12, 41)):
        want = _serial_draw(tokenizer, texts, n_samples, seqlen, seed)
        batched, alone = [], []
        got = calibration_data.load_calibration(
            tokenizer, str(corpus), n_samples, seqlen, calib_seed=seed, source_documents=batched)
        one = calibration_data.load_calibration(
            _OneByOne(tokenizer), str(corpus), n_samples, seqlen, calib_seed=seed, source_documents=alone)
        assert got.dtype == torch.int64 and torch.equal(got, want) and torch.equal(one, want)
        assert batched == alone and len(batched) == n_samples
        assert _token_and_mask_hashes(got, 1) == _token_and_mask_hashes(want, 1)
        windows = calibration_data._sample_token_windows_from_texts(texts, tokenizer, n_samples, seqlen, seed=seed)
        assert _token_and_mask_hashes(windows, 1) == _token_and_mask_hashes(
            calibration_data._sample_token_windows_from_texts(
                texts, _OneByOne(tokenizer), n_samples, seqlen, seed=seed), 1)
    rows = tokenizer(texts, truncation=False)
    assert all(mask == [1] * len(ids) for ids, mask in zip(rows.input_ids, rows.attention_mask))


def test_tokenization_stops_within_one_batch_of_the_last_window(monkeypatch):
    tokenizer, seen = _tokenizer(), []

    class Counting:
        is_fast, eos_token_id = True, 1

        def __call__(self, batch, **options):
            seen.append(len(batch))
            return tokenizer(batch, **options)

    monkeypatch.setattr(calibration_data, "TOKENIZER_BATCH", 8)
    texts = ["w1 w2 w3 w4"] * 1000
    calibration_data._sample_token_windows_from_texts(texts, Counting(), 10, 5, seed=1)
    assert seen == [8, 8]
    alone = _OneByOne(tokenizer)
    calibration_data._sample_token_windows_from_texts(texts, alone, 10, 5, seed=1)
    assert alone.calls == 10


@pytest.mark.parametrize("form", [
    lambda ids: SimpleNamespace(input_ids=ids), lambda ids: {"input_ids": ids}, lambda ids: {"input_ids": [ids]},
    lambda ids: SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long)),
    lambda ids: {"input_ids": torch.tensor(ids, dtype=torch.long).numpy()}])
def test_a_minimal_slow_tokenizer_keeps_its_old_call(form):
    """No option that the window sampler never passed, and lists or tensors, by attribute or by item (F-19)."""
    class Minimal:
        eos_token_id = 0

        def __call__(self, text, *, add_special_tokens=True, truncation=False):
            return form([len(word) for word in text.split()])

    assert list(calibration_data._document_token_ids(Minimal(), ["a bb", "", "ccc"], add_special_tokens=False)) == [
        [1, 2], [], [3]]
    windows = calibration_data._sample_token_windows_from_texts(["a bb ccc"], Minimal(), 1, 4, seed=7)
    assert windows.tolist() == [[1, 2, 3, 0]]


# -- the parallel recache -------------------------------------------------------------

def _replica():
    from prismaquant.production_weight_cache import ProductionWeightCache
    return _TinyChain(), ProductionWeightCache(
        weights={("l1", "NVFP4"): 3.0 * torch.eye(32)}, levers={"gptq": True, "scale_sweep": True},
        activation_max_abs={"l1": 2.0, "l2": 2.0})


class _Siblings:
    """A profile that serves ``l1`` and ``l2`` as one fused unit."""

    def fused_sibling_group(self, name):
        return "unit" if name in ("l1", "l2") else None


@pytest.mark.parametrize("microbatch", [1, 2])
def test_recache_replicas_reduce_to_the_serial_maxima(microbatch):
    from prismaquant.production_recache import measure_production_activation_max_abs as measure
    calibration = torch.tensor([[0, 0], [2, 3], [0, 1], [3, 0], [1, 1]])
    assignment = {"l1": "NVFP4", "l2": "BF16"}
    options = dict(include_activation_quant=False, microbatch_size=microbatch, progress=False)
    model, cache = _replica()
    want = measure(model, calibration, assignment, cache, **options)
    assert want == {"l1": 2.0, "l2": 6.0}
    for count, map_fn in ((2, threaded_map(2)), (3, reversed_map), (9, reversed_map)):
        model, cache = _replica()
        assert measure(model, calibration, assignment, cache, **options, map_fn=map_fn,
                       replicas=[_replica() for _ in range(count - 1)]) == want
    with pytest.raises(ValueError, match="its own model and its own cache"):
        measure(model, calibration, assignment, cache, **options, replicas=[(_TinyChain(), cache)])


def test_refused_recache_returns_a_restored_peer_before_executor_exit(tmp_path, monkeypatch):
    from prismaquant import production_recache as recache

    bad, peer = _replica(), _replica()
    entered, release = threading.Event(), threading.Event()
    with torch.no_grad():
        bad[0].embed.weight.fill_(float("nan"))

    class Drain(threading.Condition):
        def wait_for(self, predicate):
            assert not predicate()
            release.set()
            return super().wait_for(predicate)

    def pause(*args):
        entered.set()
        assert release.wait(60)

    def wait_for_peer(*args):
        assert entered.wait(60)

    monkeypatch.setattr(recache, "Condition", Drain)
    with ThreadPoolExecutor(2) as pool, bad[0].register_forward_pre_hook(wait_for_peer), peer[0].register_forward_pre_hook(pause):
        with pytest.raises(ValueError, match="nan"):
            recache.measure_production_activation_max_abs(
                bad[0], torch.tensor([[0, 0], [1, 0]]), {"l1": "NVFP4", "l2": "BF16"}, bad[1],
                replicas=[peer], map_fn=pool.map, include_activation_quant=False, progress=False, temp_parent=tmp_path)
        assert not peer[0].l1._forward_pre_hooks and not list(tmp_path.iterdir())
        assert torch.equal(peer[0].l1(torch.ones(1, 32)), torch.ones(1, 32))
        assert pool.submit(int, "3").result() == 3


def test_the_reduction_unifies_aliases_seen_in_different_parts():
    from prismaquant.production_recache import reduce_activation_max_abs
    parts = [{"l1": 3.0, "other": 1.0}, {"l2": 5.0, "other": 0.5}, {"dead": 0.0}]
    for order in (parts, parts[::-1]):
        assert reduce_activation_max_abs(order, profile=_Siblings()) == {"l1": 5.0, "l2": 5.0, "other": 1.0}
    assert reduce_activation_max_abs(parts) == {"l1": 3.0, "l2": 5.0, "other": 1.0}


BAD_MAXIMA = pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, -float("inf"), True, None, "5.0"])


@BAD_MAXIMA
def test_a_maximum_that_no_replay_gives_is_refused_before_any_scale_changes(tmp_path, value):
    """Dropped, it would keep the unit's stale scale (F-06)."""
    from prismaquant import production_recache as recache
    with pytest.raises(ValueError, match="max_abs of l1"):
        recache.reduce_activation_max_abs([{"l1": 2.0, "l2": 1.0}, {"l1": value}], profile=_Siblings())
    _model, cache = _replica()
    kept = dict(cache.activation_max_abs), dict(cache.metadata or {})
    with pytest.raises(ValueError, match="max_abs of l1"):
        recache.recache_production_weight_cache(None, [], {"l1": "NVFP4"}, cache, max_abs={"l2": 9.0, "l1": value})
    assert (cache.activation_max_abs, dict(cache.metadata or {})) == kept
    part = tmp_path / "part.json"
    with pytest.raises(ValueError, match="max_abs of l1"):
        recache.write_max_abs_part(part, identity={}, samples=[0, 1], max_abs={"l1": value}, runtime={})
    assert not part.exists()
    part.write_text(json.dumps({"schema": recache.MAX_ABS_PART_SCHEMA, "identity": {}, "runtime": {},
                                "samples": [0, 1], "max_abs": {"l1": value}, "part_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="max_abs of l1"):
        recache.join_max_abs_parts([part], identity={})


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_replay_that_overflows_is_refused_and_not_read_as_unobserved(value):
    from prismaquant.production_recache import recache_production_weight_cache
    model, cache = _replica()
    with torch.no_grad():
        model.l1.weight.fill_(value)
    cache.weights = {("l1", "NVFP4"): torch.full((32, 32), value)}
    with pytest.raises(ValueError, match=r"gave \['l2'\] an input whose max"):
        recache_production_weight_cache(
            model, torch.tensor([[0, 1]]), {"l1": "NVFP4", "l2": "BF16"}, cache,
            include_activation_quant=False, progress=False)
    assert cache.activation_max_abs == {"l1": 2.0, "l2": 2.0}


@pytest.mark.parametrize("pick", [lambda items: items[:1], lambda items: [items[0], *items], lambda items: [items[1]] * 2])
def test_a_recache_map_returns_each_part_once(pick):
    from prismaquant.production_recache import measure_production_activation_max_abs as measure
    model, cache = _replica()
    with pytest.raises(ValueError, match="not each of them once"):
        measure(model, torch.tensor([[0, 0], [2, 3]]), {"l1": "NVFP4"}, cache, include_activation_quant=False,
                progress=False, replicas=[_replica()], map_fn=lambda function, items: map(function, pick(items)))


@pytest.mark.parametrize("count", [1, 2, 3])
def test_an_empty_calibration_measures_nothing_at_any_width(count):
    from prismaquant.production_recache import measure_production_activation_max_abs as measure
    model, cache = _replica()
    assert measure(model, torch.zeros((0, 2), dtype=torch.long), {"l1": "NVFP4"}, cache, progress=False,
                   include_activation_quant=False, replicas=[_replica() for _ in range(count - 1)]) == {}


def test_a_max_abs_part_seals_its_range_its_values_and_its_runtime(tmp_path, monkeypatch, capsys):
    from prismaquant.production_recache import join_max_abs_parts, write_max_abs_part
    identity = {"samples": 4, "microbatch_size": 2}
    paths = [tmp_path / "a.json", tmp_path / "b.json"]

    def write(runtime="one"):
        for path, samples, value in zip(paths, ([0, 2], [2, 4]), (3.0, 5.0)):
            write_max_abs_part(path, identity=identity, samples=samples, max_abs={"l1": value},
                               runtime={"torch": runtime if path == paths[1] else "one"})

    write()
    assert join_max_abs_parts(paths, identity=identity) == {"l1": 5.0}
    for change in (lambda part: part["max_abs"].update(l1=0.5), lambda part: part.update(samples=[0, 2]),
                   lambda part: part["runtime"].update(torch="two"), lambda part: part["identity"].update(samples=5)):
        write()
        part = json.loads(paths[1].read_text())
        change(part)
        paths[1].write_text(json.dumps(part))
        with pytest.raises(ValueError, match="does not seal its own content"):
            join_max_abs_parts(paths, identity=identity)
    for change in (lambda part: part.pop("runtime"), lambda part: part.update(schema="v1")):
        write()
        part = json.loads(paths[1].read_text())
        change(part)
        paths[1].write_text(json.dumps(part))
        with pytest.raises(ValueError, match="is not a prismaquant.production_recache.max_abs_part"):
            join_max_abs_parts(paths, identity=identity)
    # Two runtimes are a run seal: certified mode refuses, dev mode says so and goes on (PQ #1147).
    write(runtime="two")
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    with pytest.raises(ValueError, match="ran on another runtime"):
        join_max_abs_parts(paths, identity=identity)
    with pytest.raises(ValueError, match="ran on another runtime"):
        join_max_abs_parts(iter(paths), identity=identity)
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "1")
    assert join_max_abs_parts(paths, identity=identity) == {"l1": 5.0}
    assert "[DEV-MODE] seal recache part runtime" in capsys.readouterr().out


def test_max_abs_parts_join_only_one_recache_that_they_tile(tmp_path):
    from prismaquant.production_recache import (
        join_max_abs_parts, measure_production_activation_max_abs, recache_production_weight_cache, write_max_abs_part)
    calibration = torch.tensor([[0, 0], [2, 3], [0, 1], [3, 0], [1, 1]])
    assignment = {"l1": "NVFP4", "l2": "BF16"}
    options = dict(include_activation_quant=False, microbatch_size=2, progress=False)
    identity = {"samples": 5, "microbatch_size": 2, "calibration": calibration_data_hash(calibration)}

    def part(start, stop, **change):
        path = tmp_path / f"part-{start}-{stop}-{len(change)}.json"
        maxima = measure_production_activation_max_abs(
            _replica()[0], calibration[start:stop], assignment, _replica()[1], **options)
        write_max_abs_part(path, identity={**identity, **change}, samples=[start, stop], max_abs=maxima, runtime={})
        return path

    paths = [part(4, 5), part(0, 2), part(2, 4)]
    model, whole = _replica()
    want = recache_production_weight_cache(model, calibration, assignment, whole, **options)
    joined = join_max_abs_parts(paths, identity=identity)
    assert joined == want == join_max_abs_parts(iter(paths), identity=identity)
    _model, cache = _replica()
    assert recache_production_weight_cache(None, calibration, assignment, cache, max_abs=joined, **options) == want
    assert cache.activation_max_abs == whole.activation_max_abs and cache.metadata == whole.metadata
    for bad, message in (([*paths, paths[0]], "overlap"), (paths[:2], "do not tile"),
                         ([part(0, 3), part(3, 5)], "not whole read windows"),
                         ([*paths[:2], part(2, 4, calibration="0" * 32)], "another recache")):
        with pytest.raises((ValueError, RuntimeError), match=message):
            join_max_abs_parts(bad, identity=identity)
        with pytest.raises((ValueError, RuntimeError), match=message):
            join_max_abs_parts(iter(bad), identity=identity)


def test_the_recache_cli_measures_ranges_and_applies_them_without_a_model(
        owned_root, monkeypatch, source_checkpoints):
    import pickle
    from prismaquant import build_production_cache as producer, gpu_guard, perturbed_x_cache, production_recache
    from prismaquant import streaming_model
    root, weights = source_checkpoints[False]
    intake_setup(owned_root, monkeypatch)
    tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [4, 3, 2, 1]])
    monkeypatch.setattr(calibration_data, "load_calibration", lambda *args, **kwargs: tokens)
    monkeypatch.setattr(producer, "require_cuda_hot_path", gpu_guard.require_cuda_hot_path)
    monkeypatch.setattr(producer, "_load_cache_calibration", lambda *_: tokens)
    monkeypatch.setattr(streaming_model, "mem_available_bytes", lambda: 4 << 30)
    monkeypatch.setenv("PREFETCH_WORKERS", "1")
    key = next(name for name in weights if name.endswith(".self_attn.o_proj.weight"))
    owner = key.removesuffix(".weight")
    assignment, acts, raw = owned_root / "assignment.json", owned_root / "act", owned_root / "raw.pkl"
    assignment.write_text(json.dumps({owner: "FP8_E4M3"}))
    acts.mkdir()
    torch.save({"inputs": torch.ones(4, weights[key].shape[1]), "name": owner},
               acts / (owner.replace(".", "__") + ".pt"))
    assert producer.main([
        "--model", str(root), "--streaming", "--formats", "FP8_E4M3", "--enable", "none", "--render-scope",
        "assignment", "--render-layer-config", str(assignment), "--output", str(raw),
        "--activation-cache-dir", str(acts), "--cache-dir", str(owned_root / "weights")]) == 0

    def recache(tag, *extra):
        output = owned_root / f"{tag}.out"
        assert production_recache.main([
            "--model", str(root), "--layer-config", str(assignment), "--device", "cpu", "--no-write-sidecar",
            "--production-weight-cache", str(raw), "--output", str(output),
            "--work-root", str(owned_root / f"work-{tag}"), *extra]) == 0
        return output

    whole = pickle.loads(recache("whole").read_bytes())
    parts = [recache(f"part-{start}", "--sample-range", f"{start}:{stop}") for start, stop in ((2, 3), (0, 2))]
    assert [json.loads(part.read_text())["samples"] for part in parts] == [[2, 3], [0, 2]]
    with monkeypatch.context() as patch:
        patch.setattr(perturbed_x_cache, "load_text_model_under_work_root",
                      lambda *args, **kwargs: pytest.fail("the join loaded a model"))
        joined = pickle.loads(recache("joined", "--max-abs-parts", *map(str, parts)).read_bytes())
        with pytest.raises(RuntimeError, match="do not tile"):
            recache("gap", "--max-abs-parts", str(parts[0]))
        with pytest.raises(ValueError, match="another recache"):
            recache("changed", "--no-activation-quant", "--max-abs-parts", *map(str, parts))
        # An edited maximum would become an exported input scale.
        edited = json.loads(parts[1].read_text())
        edited["max_abs"][owner] = 987654.0
        (owned_root / "edited.json").write_text(json.dumps(edited))
        with pytest.raises(ValueError, match="does not seal its own content"):
            recache("edited", "--max-abs-parts", str(parts[0]), str(owned_root / "edited.json"))
        assert not (owned_root / "edited.out").exists()
        for bad in (["--sample-range", "0:1:2"], ["--sample-range", "0"], ["--sample-range", "0:1,1:2"],
                    ["--microbatch-size", "0"]):
            with pytest.raises(SystemExit) as refused:
                recache("malformed", *bad)
            assert refused.value.code == 2
    assert joined.activation_max_abs == whole.activation_max_abs and joined.activation_max_abs[owner] > 0
    assert joined.metadata == whole.metadata and joined.weights == whole.weights


# -- the layer-interval cache build ---------------------------------------------------

@pytest.mark.parametrize("layers, workers, rendered, ranges", [
    (61, 2, None, [[0, 31], [31, 61]]), (3, 9, None, [[0, 1], [1, 2], [2, 3]]),
    # An interval with nothing to render joins its neighbor, at either end and in the middle.
    (6, 3, {2, 3, 4}, [[0, 4], [4, 6]]), (6, 3, {0, 5}, [[0, 4], [4, 6]]), (6, 3, {0, 2}, [[0, 2], [2, 6]])])
def test_layer_interval_rows_tile_the_model_with_private_outputs(layers, workers, rendered, ranges):
    from prismaquant.build_production_cache import layer_interval_rows
    argv = ["--model", "/m", "--streaming", "--outp", "/w/cache.intervals", "--cache-dir=/w/cache",
            "--layer-intervals", str(workers), "--activation-cache-dir", "/act", "--output-unknown", "kept"]
    rows = layer_interval_rows(argv, num_layers=layers, workers=workers, rendered=rendered)
    assert [row["layers"] for row in rows] == ranges
    for row, (start, stop) in zip(rows, ranges):
        bundle = f"/w/cache.intervals.intervals/layers-{start:03d}-{stop:03d}"  # never under a file that --output names
        assert row["argv"] == [
            "--model", "/m", "--streaming", "--activation-cache-dir", "/act", "--output-unknown", "kept",
            "--layer-range", f"{start}:{stop}", "--output", f"{bundle}/cache.pkl", "--cache-dir", f"{bundle}/cache"]
        assert row["manifest"] == f"{bundle}/manifest.json"


@pytest.mark.parametrize("layers, workers, rendered", [(61, 1, None), (1, 4, None), (6, 3, {3}), (6, 3, set())])
def test_a_lone_layer_interval_is_the_whole_build(layers, workers, rendered):
    """The union refuses one bundle, so one interval keeps --output and needs no union."""
    from prismaquant.build_production_cache import layer_interval_rows
    argv = ["--model", "/m", "--output", "/w/c.pkl", "--layer-intervals", str(workers)]
    row, = layer_interval_rows([*argv, "--cache-dir", "/w/c"], num_layers=layers, workers=workers, rendered=rendered)
    assert row == {"shard_id": "whole", "layers": [0, layers], "manifest": None,
                   "argv": ["--model", "/m", "--output", "/w/c.pkl", "--cache-dir", "/w/c"]}
    row, = layer_interval_rows(argv, num_layers=layers, workers=workers, rendered=rendered)
    assert row["argv"][-2:] == ["--cache-dir", "/w/c.pkl.intervals/cache"]


def test_the_layer_interval_plan_prints_rows_and_refuses_a_partial_build(tmp_path, capsys):
    from prismaquant.build_production_cache import main
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 6}}))
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"lm_head": "NVFP4", **{
        f"model.layers.{index}.mlp.up_proj": "BF16" if index in (2, 3) else "NVFP4" for index in range(6)}}))
    build = ["--model", str(tmp_path), "--output", str(tmp_path / "c.pkl"), "--streaming",
             "--render-scope", "assignment", "--render-layer-config", str(recipe), "--activation-cache-dir", "/act"]
    assert main([*build, "--layer-intervals", "3"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert [row["layers"] for row in rows] == [[0, 4], [4, 6]]  # layers 2:4 are BF16 only
    assert not list(tmp_path.glob("*.intervals"))
    for bad in ([*build, "--layer-intervals", "0"], [*build, "--layer-intervals", "2", "--layer-range", "0:1"],
                [*build[:-2], "--layer-intervals", "2"],
                [*build[:-4], "--activation-cache-dir", "/act", "--layer-intervals", "2"]):
        with pytest.raises(SystemExit):
            main(bad)


def test_a_layer_range_without_a_profile_is_a_refusal(tmp_path, monkeypatch, capsys):
    from prismaquant import build_production_cache as producer
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"model.layers.0.mlp.up_proj": "NVFP4"}))
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 4}))
    monkeypatch.setattr(producer, "detect_profile_with_warning", lambda *args, **kwargs: None)
    monkeypatch.setattr(producer, "require_cuda_hot_path", lambda *args: torch.device("cpu"))
    monkeypatch.setattr(producer, "_load_cache_calibration", lambda *args: torch.zeros((1, 4), dtype=torch.long))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: None)
    build = ["--model", str(tmp_path), "--output", str(tmp_path / "c.pkl"), "--streaming", "--render-scope",
             "assignment", "--render-layer-config", str(recipe), "--activation-cache-dir", str(tmp_path),
             "--cache-dir", str(tmp_path / "cache")]
    assert producer.main([*build, "--layer-range", "0:1"]) == 2
    assert "--layer-range needs a model profile" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        producer.main([*build, "--layer-intervals", "2"])
    assert "--layer-intervals needs a model profile" in capsys.readouterr().err


def test_interval_renders_union_to_the_whole_build(tmp_path, monkeypatch):
    """Three interval rows over one activation cache: the root tensor has one owner, the index is complete."""
    import pickle
    from prismaquant import union_production_cache as union
    from prismaquant.measure_quant_cost import ActivationIndex
    from prismaquant.streaming_production_cache import run_streaming_render
    from tests.dag_fixtures.union_production_cache import CODE_IDENTITY, _source_identity
    monkeypatch.setattr(union, "_current_code_identity", lambda: dict(CODE_IDENTITY))
    torch.manual_seed(12)
    model = torch.nn.Module()
    model.root = torch.nn.Linear(32, 32, bias=False)
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList()
    for _ in range(3):
        block = torch.nn.Module()
        block.proj = torch.nn.Linear(32, 32, bias=False)
        model.model.layers.append(block)
    names = ["root", *(f"model.layers.{index}.proj" for index in range(3))]
    act = tmp_path / "act"
    act.mkdir()
    for name in names:
        torch.save({"inputs": torch.randn(16, 32), "name": name}, act / (name.replace(".", "__") + ".pt"))
    assignment = dict.fromkeys(names, "FP8_E4M3")

    def render(directory, layer_range):
        return run_streaming_render(
            model, layers_prefix="model.layers.", num_layers=3, render_assignment=assignment,
            act_index=ActivationIndex(act, []), formats=["FP8_E4M3"], levers={"gptq": True},
            cache_dir_path=directory, profile=None, skip_tokens=[], device=torch.device("cpu"),
            calibration_hash="4" * 32, layer_range=layer_range, progress=False)

    whole = render(tmp_path / "whole", None)
    manifests, owners = [], {}
    for start, stop in ((2, 3), (0, 1), (1, 2)):
        bundle = tmp_path / f"layers-{start}"
        bundle.mkdir()
        cache = render(bundle / "cache", (start, stop))
        owners[start] = {name for name, _fmt in cache.weights}
        cache.cache_dir = "cache"
        (bundle / "cache.pkl").write_bytes(pickle.dumps(cache))
        manifests.append(bundle / "manifest.json")
        union.create_shard_manifest(
            cache_path=bundle / "cache.pkl", cache_dir=bundle / "cache", manifest_path=manifests[-1],
            shard_id=f"layers-{start}", source_model_identity=_source_identity(),
            settings={"schema": "test"}, code_identity=CODE_IDENTITY, assignment=assignment)
    assert owners == {0: {names[0], names[1]}, 1: {names[2]}, 2: {names[3]}}
    with pytest.raises((ValueError, RuntimeError)):
        union.union_shard_manifests(manifests[:2], assignment=assignment, output_bundle=tmp_path / "gap")
    union.union_shard_manifests(manifests, assignment=assignment, output_bundle=tmp_path / "union")
    _payload, joined = union.verify_union_manifest(tmp_path / "union" / "union_manifest.json", assignment=assignment)
    assert set(joined.weights) == set(whole.weights) == {(name, "FP8_E4M3") for name in names}
    assert joined.activation_max_abs == whole.activation_max_abs
    for name in names:
        assert torch.equal(joined.get(name, "FP8_E4M3"), whole.get(name, "FP8_E4M3"))


# -- the anchor wire reader's lookahead -----------------------------------------------

def test_the_wire_reader_reads_the_next_windows_blob_during_the_last_verification(tmp_path, monkeypatch):
    from tests.dag_fixtures.joint_qualification_windows import fixture, policy
    from prismaquant import tessera_joint_aura as bridge
    runner, data, capture, _events, _live, observed = fixture(tmp_path, monkeypatch)
    config = policy()
    config["max_load_buffer_bytes"] = max(Path(cell["render"]).stat().st_size for cell in data.cells.values())
    read, verify = bridge._read_verified_wire_blob, bridge.verify_anchor_render
    started = {key: threading.Event() for key in data.cells}
    held = []

    def reading(cell):
        key = cell["anchor"]["qname"], cell["anchor"]["format_name"]
        started[key].set()
        held.append(key)
        return read(cell)

    def verifying(cell, *args, **kwargs):
        name, fmt = cell["anchor"]["qname"], cell["anchor"]["format_name"]
        formats = data.formats_by_qname[name]
        if fmt == formats[0]:  # one render per window: the next blob belongs to the next window
            assert started[name, formats[1]].wait(60), "the next window's blob waited for its window"
        assert len(held) - len([row for row in observed if row[0] == "verify"]) <= 2
        return verify(cell, *args, **kwargs)

    monkeypatch.setattr(bridge, "_read_verified_wire_blob", reading)
    monkeypatch.setattr(bridge, "verify_anchor_render", verifying)
    cache = bridge.prepare_cache(runner, data, capture=capture, max_render_bytes=10000,
                                 file_load_workers=1, qualification_window=config)
    assert [len(window["keys"]) for window in cache.metadata["prefetch"][0]["windows"]] == [1, 1, 1, 1]
    assert set(cache.metadata["verified_cells"]) == set(data.cells) and len(held) == len(data.cells)


@pytest.mark.parametrize("refuse", [True, False])
def test_the_window_guard_reads_no_wire_in_flight_and_its_refusal_unwinds_none(tmp_path, monkeypatch, refuse):
    """The next window's blob is read ahead, and it lands before the guard looks or an owner exits (F-08)."""
    from contextlib import contextmanager
    from tests.dag_fixtures.joint_qualification_windows import fixture, policy
    from prismaquant import production_weight_cache, tessera_joint_aura as bridge
    runner, data, capture, events, _live, _observed = fixture(tmp_path, monkeypatch)
    config = policy()
    config["max_load_buffer_bytes"] = max(Path(cell["render"]).stat().st_size for cell in data.cells.values())
    read, active, quiet, submitted = bridge._read_verified_wire_blob, [], [], threading.Event()

    def reading(cell):
        active.append(cell)
        submitted.set()
        try:
            threading.Event().wait(0.05)  # long enough that an undrained read is still here at the next check
            return read(cell)
        finally:
            active.remove(cell)

    window = production_weight_cache.ProductionWeightCache.resident_window

    @contextmanager
    def watched(self, *args, **kwargs):
        with window(self, *args, **kwargs) as receipt:
            try:
                yield receipt
            finally:
                quiet.append(("window exit", len(active)))

    def check(label, **_reserve):
        if label.startswith("after_joint_qualification_window"):
            quiet.append(("guard", len(active)))
            if refuse:
                raise RuntimeError("the guard refused")

    monkeypatch.setattr(bridge, "_read_verified_wire_blob", reading)
    monkeypatch.setattr(production_weight_cache.ProductionWeightCache, "resident_window", watched)
    options = dict(capture=capture, max_render_bytes=10000, file_load_workers=1, qualification_window=config,
                   qualification_guard=SimpleNamespace(check=check, snapshot=dict))
    if refuse:
        with pytest.raises(RuntimeError, match="the guard refused"):
            bridge.prepare_cache(runner, data, **options)
        assert events[-1] == ("unload", 0) and len(quiet) == 2
    else:
        bridge.prepare_cache(runner, data, **options)
        assert len(quiet) == 2 * len(data.cells)
    assert submitted.is_set() and not any(reads for _where, reads in quiet)


# -- bandwidth-weighted scratch tiers -------------------------------------------------

@pytest.fixture
def drives(tmp_path, monkeypatch):
    """Named directories, each on its own device number, on a 512-byte direct-I/O grid."""
    from prismaquant import perturbed_x_cache
    monkeypatch.setattr(perturbed_x_cache, "_direct_io_alignment", lambda fd: (512, 512))
    links = {}
    monkeypatch.setattr(hardware_tiers, "_link", lambda tier: links.get(tier.name, tier.name))

    def make(*names):
        for name in names:
            (tmp_path / name).mkdir()
        return [str(tmp_path / name) for name in names]
    make.links = links
    return make


def _tiers(paths_and_rates, *, unified=True, fits=no_device, **extra):
    return hardware_tiers.scratch_tiers(
        hardware_tiers.Capability("cuda", unified, 0),
        [dict(path=path, bytes_per_second=rate * GB, **extra.get(path, {})) for path, rate in paths_and_rates],
        fits=fits)


def _place(tiers, scope, slots, *, weighted=True, name="plane"):
    keys = [(0, slot) for slot in range(slots)]
    return hardware_tiers.planes(tiers, scope, "cpu", weighted=weighted)(name, (1024,), torch.float32, keys), keys


def _homes(plane, keys):
    members = getattr(plane, "home", None)
    return [members[key].store if members else plane.store for key in keys]


def test_a_weighted_plane_gives_each_drive_slots_in_proportion_to_its_rate(drives, monkeypatch):
    fast, middle, slow = drives("fast", "middle", "slow")
    homes = record_scratch_homes(monkeypatch)
    with ExitStack() as scope:
        plane, keys = _place(_tiers([(slow, 1), (fast, 4), (middle, 2)]), scope, 14)
        assert homes == [fast, middle, slow]
        shares = [len(store._slots) for store in dict.fromkeys(_homes(plane, keys))]
        assert shares == [8, 4, 2]  # each drive ends its share at the same time
        values = {key: torch.full((1024,), float(key[1])) for key in keys}
        for key in reversed(keys):
            plane[key] = values[key]
        assert all(torch.equal(plane[key], values[key]) for key in keys)
    # The slot owners are a function of the rates and the slot order alone.
    with ExitStack() as scope:
        again, _keys = _place(_tiers([(middle, 2), (slow, 1), (fast, 4)]), scope, 14)
        assert [list(store._slots) for store in dict.fromkeys(_homes(again, keys))] == [
            list(share) for share in hardware_tiers._shares(keys, [4 * GB, 2 * GB, 1 * GB])]


def test_the_weighted_shares_have_the_shortest_longest_transfer():
    rng = random.Random(12)
    for _ in range(200):
        rates = [rng.choice((1, 1.5, 3, 7, 12.5)) for _ in range(rng.randint(1, 3))]
        slots = rng.randint(1, 9)
        shares = hardware_tiers._shares(list(range(slots)), rates)
        assert sorted(slot for share in shares for slot in share) == list(range(slots))
        longest = max(len(share) / rate for share, rate in zip(shares, rates))
        splits = [(a, b, slots - a - b) for a in range(slots + 1) for b in range(slots + 1 - a)]
        assert longest == min(max(count / rate for count, rate in zip(split, rates)) for split in splits
                              if not any(split[len(rates):]))
    assert hardware_tiers._shares(list("abcde"), [3, 3]) == [["a", "c", "e"], ["b", "d"]]


@pytest.mark.parametrize("rates, counts", [
    ([0.5, 0.0], [10, 0]), ([10.0, -1.0], [10, 0]), ([float("nan"), 1.0], [0, 10]), ([1.0, float("nan")], [10, 0]),
    ([float("inf"), 5.0], [0, 10]), ([True, 5.0], [0, 10]), ([5.0, None], [10, 0]),
    ([0.0, 0.0], [5, 5]), ([float("inf"), float("inf")], [5, 5]), ([5.0, 5.0], [5, 5])])
def test_a_rate_that_is_no_measurement_weighs_nothing(rates, counts):
    assert [len(share) for share in hardware_tiers._shares(range(10), rates)] == counts


@pytest.mark.parametrize("rate", [float("inf"), float("nan"), -1.0, True, False])
@pytest.mark.parametrize("others", [0, 1])
def test_a_declared_rate_is_a_finite_positive_number(rate, others):
    declared = [dict(path="/a", bytes_per_second=rate), *[dict(path="/b", bytes_per_second=1)] * others]
    with pytest.raises(ValueError, match="invalid scratch tier"):
        hardware_tiers.scratch_tiers(hardware_tiers.Capability("cuda", True, 0), declared, fits=no_device)


def test_the_weighted_shares_fill_a_small_member_and_give_the_rest_away():
    def counts(slots, *members):
        shares = hardware_tiers._shares(range(slots), *members)
        return shares and [len(share) for share in shares]

    assert counts(6, [4, 2], [3, 3]) == [3, 3] and counts(7, [4, 2], [3, 3]) is None
    assert counts(11, [10, 1], [4, 99]) == [4, 7]  # a fast RAM disk of 4 slots holds 4 slots
    # The second member shares the first one's link: it takes the link's slots once the first is full.
    assert counts(12, [4, 4, 2], [3, 99, 99], ["a", "a", "b"]) == [3, 5, 4]
    assert counts(6, [4, 4, 2], [99, 99, 99], ["a", "a", "b"]) == [4, 0, 2]
    rng = random.Random(12)
    for _ in range(200):
        rates = [rng.choice((1, 1.5, 3, 7, 12.5)) for _ in range(rng.randint(2, 3))]
        room, slots = [rng.randint(0, 6) for _ in rates], rng.randint(1, 9)
        shares = hardware_tiers._shares(range(slots), rates, room)
        splits = [split for split in ((a, b, slots - a - b) for a in range(slots + 1) for b in range(slots + 1 - a))
                  if not any(split[len(rates):]) and all(count <= most for count, most in zip(split, room))]
        assert (shares is None) == (not splits)
        if splits:
            assert max(len(share) / rate for share, rate in zip(shares, rates)) == min(
                max(count / rate for count, rate in zip(split, rates)) for split in splits)


def test_a_feasible_weighted_plane_is_placed_up_to_each_ceiling(drives):
    ram, nvme = drives("ram", "nvme")
    tiers = _tiers([(ram, 4), (nvme, 2)], **{ram: dict(max_bytes=3 * 4096), nvme: dict(max_bytes=3 * 4096)})
    with ExitStack() as scope:
        plane, keys = _place(tiers, scope, 6)
        assert [len(store._slots) for store in dict.fromkeys(_homes(plane, keys))] == [3, 3]


def test_a_full_directory_hands_its_links_share_to_the_next_one_on_that_link(drives, monkeypatch):
    first, second, other = drives("first", "second", "other")
    drives.links.update({first: "hca", second: "hca"})
    homes = record_scratch_homes(monkeypatch)
    fake_disk_usage(monkeypatch, {first: [0, 10**9], second: [10**9, 10**9], other: [10**9, 10**9]})
    with ExitStack() as scope:
        plane, keys = _place(_tiers([(first, 12), (second, 10), (other, 5)]), scope, 6)
        assert homes == [second, other]
        assert [len(store._slots) for store in dict.fromkeys(_homes(plane, keys))] == [4, 2]


@pytest.mark.parametrize("rate", [4, 0])
def test_directories_of_one_link_never_stripe_a_weighted_plane(drives, monkeypatch, rate):
    a, b = drives("a", "b")
    drives.links.update({a: "one", b: "one"})
    homes = record_scratch_homes(monkeypatch)
    # ``scratch_tiers`` refuses two unmeasured directories; a caller that builds tiers can still hold them.
    tiers = [tier._replace(bytes_per_second=rate * GB) if tier.name in (a, b) else tier
             for tier in _tiers([(a, 4), (b, 4)], **{a: dict(max_bytes=5 * 4096), b: dict(max_bytes=8 * 4096)})]
    with ExitStack() as scope:
        plane, _keys = _place(tiers, scope, 8)
        assert isinstance(plane, hardware_tiers._Disk) and homes == [b]  # whole, on the one that holds it
    with ExitStack() as scope:  # the unweighted grouping, by rate alone, is not changed
        plane, _keys = _place(tiers, scope, 8, weighted=False)
        assert isinstance(plane, hardware_tiers._Stripe)


def test_a_slow_drive_that_would_lengthen_the_transfer_gets_no_slot(drives, monkeypatch):
    fast, slow = drives("fast", "slow")
    homes = record_scratch_homes(monkeypatch)
    with ExitStack() as scope:
        plane, _keys = _place(_tiers([(fast, 12.5), (slow, 1.5)]), scope, 8)
        assert isinstance(plane, hardware_tiers._Disk) and homes == [fast]


def test_a_refused_fast_store_leaves_a_stripe_on_the_remaining_links(drives, monkeypatch):
    from prismaquant import perturbed_x_cache

    fast, a, b = drives("fast", "a", "b")
    tiers = _tiers([(fast, 5), (a, 1), (b, 1)], **{d: dict(max_bytes=8192) for d in (a, b)})
    store = perturbed_x_cache.ExactCotangentScratch

    def open_store(records, *, directory, **kwargs):
        if directory == fast:
            raise OSError("cannot open fast store")
        return store(records, directory=directory, **kwargs)

    monkeypatch.setattr(perturbed_x_cache, "ExactCotangentScratch", open_store)
    with ExitStack() as scope:
        plane, keys = _place(tiers, scope, 3)
        assert [len(s._slots) for s in dict.fromkeys(_homes(plane, keys))] == [2, 1]
        for key in keys:
            plane[key] = torch.full((1024,), float(key[1]))
        assert [plane[key][0].item() for key in keys] == [0., 1., 2.]


def test_unweighted_placement_and_one_link_keep_the_fastest_drive(drives, monkeypatch):
    fast, slow = drives("fast", "slow")
    homes = record_scratch_homes(monkeypatch)
    tiers = _tiers([(fast, 4), (slow, 2)])
    with ExitStack() as scope:
        _place(tiers, scope, 12, weighted=False)
        assert homes == [fast]
        # Two directories on one device do not add their rates.
        drives.links.update({fast: "one", slow: "one"})
        _place(_tiers([(fast, 4), (slow, 2)]), scope, 12)
        assert homes == [fast, fast]


def test_a_full_or_absent_member_leaves_the_stripe_and_keeps_every_reservation(drives, tmp_path, monkeypatch, capsys):
    fast, middle, slow = drives("fast", "middle", "slow")
    # Each file system keeps 10 % free. The middle drive holds one slot; its share is four.
    state = fake_disk_usage(monkeypatch, {
        fast: [10**9, 10**9], middle: [100_000 + 4096, 10**6], slow: [10**9, 10**9]})
    absent = str(tmp_path / "absent")
    tiers = _tiers([(fast, 4), (middle, 2), (slow, 1), (absent, 3)])
    monkeypatch.setitem(state, absent, [10**9, 10**9])
    with ExitStack() as scope:
        plane, keys = _place(tiers, scope, 10)
        stores = dict.fromkeys(_homes(plane, keys))
        assert [len(store._slots) for store in stores] == [8, 1, 1]  # the middle drive gives what it has
        assert (state[fast][0], state[middle][0], state[slow][0]) == (10**9 - 8 * 4096, 100_000, 10**9 - 4096)
        assert f"skips tier {absent}" in capsys.readouterr().out
    assert (state[fast][0], state[slow][0]) == (10**9, 10**9)


def test_a_weighted_plane_holds_the_cumulative_cap_and_falls_back_to_one_drive(drives, monkeypatch):
    fast, slow = drives("fast", "slow")
    homes = record_scratch_homes(monkeypatch)
    tiers = _tiers([(fast, 2), (slow, 1)], **{slow: dict(max_bytes=2 * 4096)})
    with ExitStack() as scope:
        place = hardware_tiers.planes(tiers, scope, "cpu", weighted=True)
        keys = [(0, slot) for slot in range(6)]
        first = place("first", (1024,), torch.float32, keys)
        assert [len(store._slots) for store in dict.fromkeys(_homes(first, keys))] == [4, 2]
        second = place("second", (1024,), torch.float32, keys)  # the slow drive's cap is spent
        assert isinstance(second, hardware_tiers._Disk) and homes == [fast, slow, fast]


@pytest.mark.parametrize("unified", [True, False])
def test_memory_never_joins_a_weighted_stripe_and_unified_memory_never_spills_to_the_host(
        drives, monkeypatch, unified):
    fast, slow = drives("fast", "slow")
    made, empty = [], torch.empty

    def record(*size, pin_memory=False, **options):
        made.append((size, pin_memory))
        return empty(*size, **options)

    monkeypatch.setattr(torch, "empty", record)
    homes = record_scratch_homes(monkeypatch)
    # The host has room for the plane; the device has none.
    tiers = _tiers([(fast, 2), (slow, 1)], unified=unified)
    assert [tier.name for tier in tiers] == ["device", *([] if unified else ["pinned"]), fast, slow]
    with ExitStack() as scope:
        plane, _keys = _place(tiers, scope, 6)
        if unified:
            assert isinstance(plane, hardware_tiers._Stripe) and homes == [fast, slow]
            assert not any(pinned for _size, pinned in made)
        else:
            assert isinstance(plane, hardware_tiers._Slab) and not homes
            assert ((6, 1024), True) in [(size[0] if isinstance(size[0], tuple) else size, pin) for size, pin in made]


def test_a_local_ram_disk_is_refused_and_an_rdma_ram_disk_leads(drives, tmp_path, monkeypatch, capsys):
    ram, tmpfs, nvme = drives("ram", "tmpfs", "nvme")
    mount_table(monkeypatch, tmp_path, {
        Path(ram): ("nfs4", "rw,vers=4.2,proto=rdma,nconnect=16"), Path(tmpfs): ("tmpfs", "rw")})
    homes = record_scratch_homes(monkeypatch)
    tiers = _tiers([(tmpfs, 50), (nvme, 4), (ram, 12)], **{ram: dict(rdma=True, max_bytes=10**6)})
    with ExitStack() as scope:
        plane, keys = _place(tiers, scope, 8)
        assert homes == [tmpfs, ram, nvme] and f"skips tier {tmpfs}" in capsys.readouterr().out
        assert [len(store._slots) for store in dict.fromkeys(_homes(plane, keys))] == [6, 2]


def test_links_name_the_drive_or_the_hca(tmp_path, monkeypatch, capsys):
    def link(path, **options):
        tier, = _tiers([(str(path), 1)], **{str(path): options})[1:]
        return hardware_tiers._link(tier)

    assert link(tmp_path) == os.stat(tmp_path).st_dev
    assert link(tmp_path / "absent") == str(tmp_path / "absent")
    first, second, other = (link(path, rdma=True, max_bytes=1, hca=hca) for path, hca in (
        ("/a", "mlx5_0"), ("/b", "mlx5_0"), ("/a", "mlx5_1")))
    assert first == second != other
    # Two partitions are their drive. A device number without a block-device entry is itself.
    device, drive = os.stat(tmp_path).st_dev, tmp_path / "sys" / "nvme0n1"
    (drive / "nvme0n1p2").mkdir(parents=True)
    (drive / "dev").write_text("259:7\n")
    monkeypatch.setattr(hardware_tiers, "BLOCK_DEVICES", tmp_path / "sys")
    assert link(tmp_path) == device
    (tmp_path / "sys" / f"{os.major(device)}:{os.minor(device)}").symlink_to(drive / "nvme0n1p2")
    assert link(tmp_path) == device
    (drive / "nvme0n1p2" / "partition").write_text("2\n")
    assert link(tmp_path) == os.makedev(259, 7)
    # An rdma tier that names no HCA can share any other's: then they count as one link, and it is said.
    tiers = _tiers([("/a", 3), ("/b", 2), ("/c", 1)], **{
        "/a": dict(rdma=True, max_bytes=1, hca="mlx5_0"), "/b": dict(rdma=True, max_bytes=1)})[1:]
    assert hardware_tiers._links(tiers) == [("rdma", None), ("rdma", None), "/c"]
    assert "declares no hca" in capsys.readouterr().out
    assert hardware_tiers._links([tiers[1], tiers[2]]) == [("rdma", None), "/c"] and not capsys.readouterr().out


@WORKERS
def test_measured_tiers_take_the_slower_direction_and_drop_an_absent_drive(drives, tmp_path, capsys, engine, workers):
    engine(workers)
    a, b = drives("a", "b")
    local = threading.local()

    def clock():
        """Each worker's own fake clock: a write takes 2 s, a read 4 s."""
        marks = getattr(local, "marks", None) or iter(())
        value = next(marks, None)
        if value is None:
            local.marks = iter((2.0, 6.0))
            return 0.0
        return value

    declared = [dict(path=a, bytes_per_second=1, max_bytes=10**6), dict(path=str(tmp_path / "absent")), dict(path=b)]
    measured = hardware_tiers.measure_scratch_tiers(declared, slot_bytes=4096, slots=3, clock=clock)
    assert measured == [dict(path=a, bytes_per_second=3 * 4096 / 4.0, max_bytes=10**6),
                        dict(path=b, bytes_per_second=3 * 4096 / 4.0)]
    out = capsys.readouterr().out
    assert "leaves out tier" in out and not list(Path(a).iterdir())
    # The report names the directories that ran together: at width 1, each ran alone.
    assert [line.split(": ", 1)[1] for line in out.splitlines() if "measures together" in line] == (
        [f"['{a}']", f"['{b}']"] if workers == 1 else [f"['{a}', '{b}']"])


@pytest.mark.parametrize("marks", [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, -1, -2), (0, float("nan"), 4),
                                   (0, float("inf"), float("inf"))])
def test_a_clock_that_gives_no_interval_leaves_the_tier_out(drives, engine, capsys, marks):
    engine(1)
    a, = drives("a")
    assert hardware_tiers.measure_scratch_tiers([dict(path=a)], slot_bytes=4096, slots=1, clock=iter(marks).__next__) == []
    assert "no finite positive intervals" in capsys.readouterr().out


def test_a_measurement_stays_inside_the_ceiling_and_the_free_space_reserve(drives, engine, monkeypatch, capsys):
    from prismaquant import perturbed_x_cache
    engine(4)
    capped, tight, tiny, full = drives("capped", "tight", "tiny", "full")
    opened, store = {}, perturbed_x_cache.ExactCotangentScratch

    def record(records, *, directory, max_bytes, **options):
        opened[directory] = max_bytes
        return store(records, directory=directory, max_bytes=max_bytes, **options)

    monkeypatch.setattr(perturbed_x_cache, "ExactCotangentScratch", record)
    usage = {capped: (10**9, 10**9), tight: (100_000 + 3 * 4096, 10**6), tiny: (10**9, 10**9), full: (0, 10**9)}
    monkeypatch.setattr(hardware_tiers.shutil, "disk_usage",
                        lambda path: SimpleNamespace(free=usage[str(path)][0], total=usage[str(path)][1]))
    measured = hardware_tiers.measure_scratch_tiers(
        [dict(path=capped, max_bytes=2 * 4096 + 1), dict(path=tight), dict(path=tiny, max_bytes=1), dict(path=full)],
        slot_bytes=4096, slots=8)
    assert opened == {capped: 2 * 4096, tight: 3 * 4096}
    assert [tier["path"] for tier in measured] == [capped, tight]
    assert capsys.readouterr().out.count("no room for one 4096-byte slot") == 2


@pytest.mark.parametrize("fault", [RuntimeError("Stage B spill short direct write"), OSError("I/O error")])
@pytest.mark.parametrize("where", ["open", "write"])
def test_one_failed_measurement_costs_no_other_tier_and_leaves_no_work(drives, engine, monkeypatch, capsys, fault, where):
    from prismaquant import perturbed_x_cache
    value = engine(3)
    good, bad, fine = drives("good", "bad", "fine")
    closed, together, store = [], [], perturbed_x_cache.ExactCotangentScratch
    barrier = threading.Barrier

    class Failing(store):
        def __init__(self, records, *, directory, **options):
            self.home = directory
            if directory == bad and where == "open":
                raise fault
            super().__init__(records, directory=directory, **options)

        def __setitem__(self, key, tensor):
            if self.home == bad:
                raise fault
            super().__setitem__(key, tensor)

        def close(self):
            closed.append(getattr(self, "home", None))
            super().close()

    monkeypatch.setattr(perturbed_x_cache, "ExactCotangentScratch", Failing)
    monkeypatch.setattr(hardware_tiers.threading, "Barrier",
                        lambda parties, **options: together.append(parties) or barrier(parties, **options))
    measured = hardware_tiers.measure_scratch_tiers(
        [dict(path=path) for path in (good, bad, fine)], slot_bytes=4096, slots=2)
    assert [tier["path"] for tier in measured] == [good, fine]
    assert all(hardware_tiers._usable_rate(tier["bytes_per_second"]) for tier in measured)
    assert f"leaves out tier {bad}: {fault}" in capsys.readouterr().out
    assert together == [3 if where == "write" else 2] and {good, fine} <= set(closed)
    assert value.submit(lambda: "free").result(60) == "free"
