"""Split capture, layer-interval caches and weighted scratch tiers: parity and refusals.

Each parallel path is held to its serial result, bit for bit, at one, two and
more workers and with the workers' completion order reversed. No test sleeps or
reads a wall clock: threads are ordered by events, and the capture chain's poll
runs on a fake clock whose ``sleep`` advances the predecessor.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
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
from test_capture_layer_chain import _Chain, _boundary_policy  # noqa: E402
from test_glm_mtp_capture import (  # noqa: E402, F401
    LAST, N_SEQUENCES, _runner as mtp_runner, _torch_only_causal_conv1d,
    _write_boundaries as write_boundaries, layer, mtp_source,
)
from test_glm_routing_capture import (  # noqa: E402
    Context, Glm5NextForConditionalGeneration, TinyGlmProfile,
)
from test_hardware_tiers import (  # noqa: E402
    fake_disk_usage, mount_table, no_device, record_scratch_homes,
)
from test_native_source_resident_intake_audit import (  # noqa: E402, F401
    _setup as intake_setup, owned_root, source_checkpoints,
)
from test_production_weight_cache import _TinyChain  # noqa: E402
from test_stage_a_chain_resume import _offline_tier_policy  # noqa: E402, F401  (autouse fixture)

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
    import test_stage_a_chain_split as split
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


def test_a_forward_split_joins_to_one_chain_state_at_any_width_and_order(tmp_path, monkeypatch, engine):
    import test_stage_a_forward_split as split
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
