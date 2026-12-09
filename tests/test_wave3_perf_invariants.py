"""Wave 3 performance invariants (#6147): one route upload per phase, one GPU wait per isolate, pooled NFS calls."""
import errno
import os
import threading
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from prismaquant import io_engine
from prismaquant import pact_campaign_offload as offload
from tools.pact_runtime_live import LiveProbe


def probe_with(**torch_fields):
    probe = LiveProbe.__new__(LiveProbe)
    probe.torch = SimpleNamespace(**{"is_tensor": torch.is_tensor, "stack": torch.stack} | torch_fields)
    probe.inputs, probe.outputs, probe.counts, probe.live = {}, {}, Counter(), {}
    probe.event = lambda: SimpleNamespace(elapsed_time=lambda end: 1.)
    return probe


def test_a_phase_uploads_its_routes_once_and_the_next_phase_replaces_them():
    uploads = []
    def as_tensor(value, device):
        uploads.append(device)
        return torch.as_tensor(value)
    probe = probe_with(as_tensor=as_tensor)
    probe.begin("capture", [[7]], {"moe": [[[1, 0]], [[.75, .25]]]})
    cached = probe.routes
    assert uploads == ["cuda", "cuda"] and [t.dtype for t in cached["moe"]] == [torch.int64, torch.float32]
    for mode in ("joined", "left", "isolated", "whole", "graph_whole"):
        probe.begin(mode, [[7]])
        assert probe.routes is cached and len(uploads) == 2
    seen = {}
    def apply(layer, x, topk_weights, topk_ids):
        seen.update(ids=topk_ids, weights=topk_weights)
        return x
    probe.begin("joined", [[7]])
    probe.wrap("moe", "owner", apply)("owner", torch.ones(1), torch.zeros(1, 2), torch.zeros(1, 2, dtype=torch.int32))
    assert seen["ids"].dtype == torch.int32 and seen["ids"].tolist() == [[1, 0]] and seen["weights"].tolist() == [[.75, .25]]
    probe.begin("capture", [[7]], {})
    assert probe.routes == {} and len(uploads) == 2


def isolating(outputs, *, order=None):
    calls = Counter()
    def synchronize():
        calls["sync"] += 1
    def stack(flags):
        calls["stack"] += 1
        assert calls["sync"] == 2, "a flag was read before the one final GPU wait"
        return torch.stack(flags)
    def equal(*_):
        raise AssertionError("torch.equal waits for the GPU at each operator")
    probe = probe_with(cuda=SimpleNamespace(synchronize=synchronize, _sleep=lambda cycles: None), stack=stack, equal=equal)
    for name, (out, ref) in outputs.items():
        probe.inputs[name] = (lambda value=out: value.clone()), (), {}
        probe.outputs[name] = ref
    return probe.isolate(list(outputs) if order is None else order, 5), calls


def test_isolate_waits_once_and_keeps_value_equality():
    same = {"a": (torch.tensor([0., 1.]), torch.tensor([-0., 1.])), "b": (torch.zeros(0, 3), torch.zeros(0, 3)),
            "c": (torch.tensor([1, 2]), torch.tensor([1, 2]))}
    times, calls = isolating(same, order=["c", "a", "b"])
    assert times == {"c": 1., "a": 1., "b": 1.} and calls == Counter(sync=2, stack=1)
    assert isolating({}) == ({}, Counter(sync=2))


@pytest.mark.parametrize(("change", "first"), [
    ("value", "b"), ("nan", "a"), ("dtype", "b"), ("shape", "b"), ("late value", "c"),
])
def test_isolate_names_the_first_operator_in_order_that_differs(change, first):
    nan = torch.tensor([float("nan")])
    outputs = {"a": (torch.ones(1), torch.ones(1)), "b": (torch.ones(1), torch.ones(1)), "c": (torch.ones(1), torch.ones(1))}
    if change == "value":
        outputs |= {"b": (torch.ones(1), torch.zeros(1)), "c": (torch.ones(1), torch.zeros(1))}
    outputs |= {"nan": {"a": (nan, nan.clone())}, "dtype": {"b": (torch.ones(1), torch.ones(1, dtype=torch.float64))},
                "shape": {"b": (torch.ones(1), torch.ones(1, 1))}, "late value": {"c": (torch.ones(1), torch.zeros(1))}}.get(change, {})
    with pytest.raises(ValueError, match=f"isolated output differs at {first}$"):
        isolating(outputs)


@pytest.fixture
def engine(monkeypatch):
    engine = io_engine.IOEngine()
    engine.width = 4
    monkeypatch.setattr(io_engine, "ENGINE", engine)
    yield engine
    if engine._pool is not None:
        engine._pool.shutdown()


def test_staging_runs_on_the_pool_and_raises_the_first_failure_in_item_order(engine):
    meet = threading.Barrier(2, timeout=60)
    late, done = threading.Event(), []
    def call(item):
        if item in ("x", "y"):
            meet.wait()  # Two calls in flight at once, or the barrier breaks.
        if item == "first":
            assert late.wait(60)
            raise OSError(errno.EIO, "first")
        if item == "second":
            late.set()
            raise OSError(errno.EIO, "second")
        done.append(item)
    offload.each_on_io_pool(call, ["x", "y"])
    with pytest.raises(OSError, match="first"):
        offload.each_on_io_pool(call, ["first", "second", "z"])
    assert sorted(done) == ["x", "y", "z"]  # Every call ends before the first failure is raised.


def test_stage_unit_links_copies_across_devices_and_refuses_other_errors(tmp_path, engine, monkeypatch):
    wires = [tmp_path / f"wire-{i}" for i in range(3)]
    for i, wire in enumerate(wires):
        wire.write_bytes(bytes([i]) * 4)
    staged = [(wire, tmp_path / f"unit-{i}.tessera") for i, wire in enumerate(wires)]
    offload.each_on_io_pool(offload._stage_unit, staged)
    assert all(target.samefile(wire) for wire, target in staged)
    offload.each_on_io_pool(os.unlink, [target for _, target in staged])
    assert not any(target.exists() for _, target in staged) and all(wire.exists() for wire in wires)
    for code, copied in ((errno.EXDEV, True), (errno.EPERM, False)):
        def refuse(*_, code=code):
            raise OSError(code, os.strerror(code))
        monkeypatch.setattr(os, "link", refuse)
        if copied:
            offload.each_on_io_pool(offload._stage_unit, staged)
            assert all(t.read_bytes() == w.read_bytes() and not t.samefile(w) for w, t in staged)
        else:
            with pytest.raises(PermissionError):
                offload._stage_unit(staged[0])
