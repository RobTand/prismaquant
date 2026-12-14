"""Stage 1 uses tiny CPU tensors, one compute thread and the shared I/O engine."""
from contextlib import ExitStack, contextmanager, nullcontext
from threading import current_thread, local
from types import SimpleNamespace
from weakref import ref

import pytest
import torch

from prismaquant import hardware_tiers, layer_major
from prismaquant.io_engine import ENGINE
from prismaquant.pact_campaign_probe import projection_taps
from tests.full_model_b2 import full_model_windows


class Layer(torch.nn.Module):
    layer_kind = "full_attention"
    weight = torch.eye(2)

    def forward(self, h, scales, *, mask):
        return h * (scales[0] + mask)


class Teacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([Layer(), Layer()])

    def forward(self, input_ids, use_cache):
        scale = input_ids.float().unsqueeze(-1) / 8
        h, mask = torch.cat((scale, -scale), -1), scale.clone()
        for layer in self.model.layers:
            mask.add_(0.25)
            h = layer(h, [scale], mask=mask)
        return SimpleNamespace(logits=h)


def draw():
    return torch.tensor([[1, 2], [3, 4], [5, 6]])


def test_head_only_reserves_three_slots_even_on_a_short_decoder():
    with ExitStack() as scope:
        tiers = [hardware_tiers.Tier("device", 1, lambda _: True)]
        place = hardware_tiers.planes(tiers, scope, "cpu")
        with layer_major.LayerMajor(Teacher(), draw(), 2, 1, 42, place) as sweep:
            assert layer_major.layer_major_slot_count(2, 2) == 3
            assert set(sweep.hidden.slots) == {(i, s) for i in range(3) for s in range(3)}
            sweep.forward()
            assert list(sweep.reverse()) == [2]


def bits(window):
    return {name: tuple(t.contiguous().view(torch.uint8).numpy().tobytes() for t in (x, g))
            for (name,), x, _, g in window}


def score(sweep, waves=1):
    sweep.forward()
    result = {}
    for layer in sweep.reverse():
        dense = {} if layer == sweep.count else {str(layer): sweep.layers[layer]}
        for wave in range(waves):
            windows = sweep.windows(layer, lambda _, observe: projection_taps(dense, [], observe),
                                    expected=dense.keys(), propagate=wave == waves - 1)
            for row, window in enumerate(windows):
                for name, data in bits(window).items():
                    assert result.setdefault((row, name), data) == data
    return result


def test_one_slot_matches_wide_groups_and_all_full_model_cotangents():
    model, fit = Teacher(), draw()
    dense = dict(zip(("0", "1"), model.model.layers))
    full = full_model_windows(model, fit, dense, [], 3, 6163)
    expected = {(row, name): data for row, window in enumerate(full) for name, data in bits(window).items()}
    assert len(expected) == 6 and any(any(g) for _, g in expected.values())
    for batch in (1, 2, 3):
        with ExitStack() as scope:
            tiers = [hardware_tiers.Tier("device", 1, lambda _: True)]
            place = hardware_tiers.planes(tiers, scope, "cpu")
            with layer_major.LayerMajor(model, fit, 0, 3, 6163, place, batch=batch) as sweep:
                assert set(sweep.grads.slots) == {(0, 0), (0, 1), (0, 2)}
                assert score(sweep, waves=2) == expected


@pytest.mark.parametrize("batch, stages, kept", [(4, 6, True), (2, 4, True), (1, 3, True), (4, 3, False)])
def test_a_batched_sweep_stays_in_batch_plus_two_staging_buffers(tmp_path, monkeypatch, batch, stages, kept):
    # #6312 item 6: a plane on a directory keeps ``stages`` buffers that the host guard admits at placement. With
    # each one in use, a call takes a pageable buffer that no guard admitted. Stage 1 asks for ``batch + 2``.
    model, fit, made, make = Teacher(), torch.arange(1, 17).view(8, 2), [], hardware_tiers._Disk._buffer
    monkeypatch.setattr(hardware_tiers._Disk, "_buffer", lambda plane, pin: made.append(plane) or make(plane, pin))
    tiers = hardware_tiers.scratch_tiers(hardware_tiers.Capability("cpu", True, 0), [dict(path=str(tmp_path))],
                                         fits=lambda cpu_bytes, device_bytes: not device_bytes)
    with ExitStack() as scope:
        place = hardware_tiers.planes(tiers, scope, "cpu", stages=stages)
        with layer_major.LayerMajor(model, fit, 0, 3, 6163, place, batch=batch) as sweep:
            assert isinstance(sweep.grads, hardware_tiers._Disk) and len(sweep.grads.free) == stages
            placed = len(made)
            assert placed == 2 * stages and len(score(sweep, waves=2)) == 16
            assert (len(made) == placed) is kept  # the default three buffers do not hold a batch of four


def test_prelude_is_resident_at_placement_and_private_to_each_call(monkeypatch):
    model, fit = Teacher(), draw()
    record, held, seen = layer_major.layer_calls, [], []

    def capture(*args, **kwargs):
        hidden, calls = record(*args, **kwargs)
        if len(calls) == 2:
            held.append([ref(calls[0][0][0][0]), *(ref(kw["mask"]) for _, kw in calls)])
        return hidden, calls

    def place(*args):
        # The two verification passes have ended. Both groups must already be live.
        assert [t().shape[0] for group in held for t in group if t() is not None] == [2, 2, 2, 1, 1, 1]
        return {}

    forward = Layer.forward

    def mutate(module, h, scales, *, mask):
        out = forward(module, h, scales, mask=mask)
        scale = scales[0]
        seen.append((module, scale.clone(), mask.clone()))
        scale.zero_()
        return out

    monkeypatch.setattr(layer_major, "layer_calls", capture)
    monkeypatch.setattr(Layer, "forward", mutate)
    with layer_major.LayerMajor(model, fit, 0, 3, 6163, place, batch=2) as sweep:
        assert sweep.prelude_bytes == 72  # One shared scale and two mask versions, six floats each.
        sweep.forward()
        for i in sweep.reverse():
            def taps(_, observe, i=i):
                if i == sweep.count:
                    return nullcontext()

                def tap(module, args, kwargs, out):
                    observe(("mask",), kwargs["mask"], (), out)
                return sweep.layers[i].register_forward_hook(tap, with_kwargs=True)

            for final in (False, True):
                for window in sweep.windows(i, taps, expected={"mask"} if i < 2 else set(), propagate=final):
                    for _, mask, _, _ in window:
                        mask.zero_()  # A scoring consumer must not change the next wave.
        assert len(held) == 4
    assert all(t() is None for group in held for t in group)
    for i, layer in enumerate(model.model.layers):
        groups = [fit[:2], fit[2:]] * 3
        for ids, (_, scale, mask) in zip(groups, (row for row in seen if row[0] is layer), strict=True):
            assert torch.equal(scale[..., 0], ids / 8)
            assert torch.equal(mask[..., 0], ids / 8 + (i + 1) / 4)


def test_nondefault_consumer_finishes_before_worker_overwrites_slot(monkeypatch):
    # A recorded event takes the pending operations. Only a wait makes their results visible.
    class Stream:
        def __init__(self):
            self.pending = []

        def record_event(self):
            event, self.pending = self.pending, []
            return event

        def wait_event(self, event):
            for op in event:
                op()

        def synchronize(self):
            self.wait_event(self.record_event())

    caller, writer, active = Stream(), Stream(), local()
    active.stream = caller
    owner, reads, uses = current_thread(), [], []
    slot = torch.tensor([17])
    source = torch.tensor([29])
    caller.pending.append(lambda: reads.append(slot.item()))

    @contextmanager
    def on(stream):
        active.stream = stream
        try:
            yield
        finally:
            del active.stream

    class Plane:
        def __setitem__(self, key, value):
            assert current_thread() is not owner and active.stream is writer
            assert reads == [17] and uses == [(source, writer)]
            writer.pending.append(lambda: slot.copy_(value))

    monkeypatch.setattr(torch.cuda, "Stream", lambda device: writer)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: active.stream)
    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, stream: uses.append((t, stream)))
    io = layer_major._Overlap("cuda:1")
    try:
        io.put(Plane(), {(0, 0): source})
        io.drain()
        assert slot.item() == 29 and reads == [17]
    finally:
        io.close()


@pytest.mark.parametrize("fault", ["score", "oom", "write"])
def test_failed_wave_discards_disk_planes_and_replays_from_pins(tmp_path, monkeypatch, fault):
    model, fit = Teacher(), draw()
    with layer_major.LayerMajor(model, fit, 0, 3, 6163, lambda *_: {}) as sweep:
        expected = score(sweep)
    tiers = [hardware_tiers.Tier(str(tmp_path), 1, lambda _: True, host_fits=lambda _: True)]
    installed, jobs, files = set(), [], []
    submit = ENGINE.submit

    def track(*args):
        jobs.append(submit(*args))
        return jobs[-1]

    def run(scope):
        return layer_major.LayerMajor(model, fit, 0, 3, 6163, hardware_tiers.planes(tiers, scope, "cpu"),
                                     install=lambda layer, _: installed.add(layer), release=installed.remove)

    error = {"score": ValueError, "oom": torch.OutOfMemoryError, "write": OSError}[fault]
    with pytest.raises(error, match="injected"), monkeypatch.context() as patches, ExitStack() as scope, run(scope) as sweep:
        patches.setattr(ENGINE, "submit", track)
        files.extend(plane.store._file for plane in (sweep.hidden, sweep.grads))
        sweep.forward()
        walk = sweep.reverse()
        def taps(_, observe):
            return nullcontext()

        list(sweep.windows(next(walk), taps, propagate=True))
        layer = next(walk)
        write = type(sweep.grads.store).__setitem__

        def fail_last(store, key, value):
            if key == (0, 2):
                raise OSError("injected write")
            write(store, key, value)

        wave = sweep.windows(layer, taps, propagate=True)
        next(wave)
        assert installed == {1} and sweep.holds is None
        if fault == "score":
            raise error("injected consumer")
        if fault == "oom":
            def oom(*args, **kwargs):
                raise error("injected decoder")
            patches.setattr(sweep.layers[layer], "forward", oom)
        else:
            patches.setattr(type(sweep.grads.store), "__setitem__", fail_last)
        list(wave)
    assert not installed and jobs and all(job.done() for job in jobs)
    assert all(f.closed for f in files) and not list(tmp_path.iterdir())
    assert sweep.holds is sweep.hidden is sweep.grads is None
    assert not sweep.io.reads and not sweep.io.writes and not sweep._calls
    assert list(wave) == list(walk) == []
    with pytest.raises(RuntimeError, match="replay"):
        sweep.reverse()
    with pytest.raises(RuntimeError, match="replay"):
        sweep.forward()
    assert not installed
    with ExitStack() as scope, run(scope) as replay:
        assert score(replay) == expected


def test_fisher_refuses_detached_decoder_or_tail_and_unplaceable_scratch():
    class Disconnect(torch.nn.Module):
        def forward(self, h, *args, **kwargs):
            return h.detach().requires_grad_()

    class HeadTeacher(Teacher):
        def forward(self, input_ids, use_cache):
            h = super().forward(input_ids, use_cache).logits
            return SimpleNamespace(logits=self.lm_head(self.norm(h)))

    model = HeadTeacher()
    model.lm_head = torch.nn.Identity()
    model.norm = Disconnect()
    def run(place):
        layer_major.reverse_fisher_batch(model, draw(), model.model.layers, lambda _: nullcontext(),
                                         place, lambda h, _: torch.ones_like(h))

    with ExitStack() as scope, pytest.raises(RuntimeError, match="no scratch tier"):
        run(hardware_tiers.planes([], scope, "cpu"))
    with pytest.raises(ValueError, match="lost the head input cotangent"):
        run(lambda *_: {})
    model.norm = torch.nn.Identity()
    model.model.layers[1] = Disconnect()
    with pytest.raises(ValueError, match="lost the decoder input cotangent"):
        run(lambda *_: {})
