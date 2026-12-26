"""Replicated PACT Gram and Fisher capture gives the serial bytes. CPU only, real worker threads, less than 64 MiB.

The oracle is the one-replica path. The draws are random FP32, so a different addition order changes the bits: each
parity test has a control that shows it."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from threading import Event, Lock
from types import SimpleNamespace

import pytest
import torch

from prismaquant import grouped_experts, io_engine, memory_management, pact_campaign_fisher as fisher_stage, pact_campaign_hessian as stage
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_fisher import FisherFold, FisherShard, OutputFisher, draw_sizes
from prismaquant.pact_campaign_probe import capture_routes
from prismaquant.tessera_calibration_forward import (
    ReplicaStop, ReplicaStopped, capture_activation_statistics, capture_replicated_statistics, replica_devices, replica_windows,
    scratch_shares,
)
from tests.dag_fixtures.pact_campaign_hessian import clone_files  # noqa: F401  (the MTP fixture's clone double)

WAIT = 60  # A failure bound for a worker that never signals. No assertion reads a clock.


def reversed_windows(run, items, replicas, devices=None, **options):
    """The real pool, but each item of a window can only end after the item behind it."""
    items = list(items)
    done, count = [Event() for _ in items], len(replicas)

    def last_first(replica, pair):
        j, item = pair
        try:
            value = run(replica, item)
            if (j + 1) % count and j + 1 < len(items):
                assert done[j + 1].wait(WAIT)
            return value
        finally:
            done[j].set()
    return replica_windows(last_first, enumerate(items), replicas, devices or ["cpu"] * count, **options)


@pytest.fixture(params=["native", "reversed"])
def order(request, monkeypatch):
    if request.param == "reversed":
        monkeypatch.setattr(stage, "replica_windows", reversed_windows)
    return request.param


# --- the replica pool

def test_replica_windows_keep_item_order_and_one_item_per_replica():
    busy, seen = [Lock() for _ in range(3)], []

    def run(r, item):
        assert busy[r].acquire(blocking=False), "two items at once on one replica"
        try:
            seen.append((r, item))
            return item * 10
        finally:
            busy[r].release()
    assert list(reversed_windows(run, range(8), range(3))) == [j * 10 for j in range(8)]
    assert sorted(seen) == sorted((j % 3, j) for j in range(8))
    assert list(replica_windows(run, range(2), range(3), ["cpu"] * 3)) == [0, 10]  # Fewer items than replicas.
    assert list(replica_windows(run, [], range(3), ["cpu"] * 3)) == []


def test_each_replica_runs_on_its_own_current_device(monkeypatch):
    """The CUDA context is a double: this checks the device of each call, not a device."""
    current = [set(), set()]

    class on:
        def __init__(self, device):
            self.r = torch.device(device).index

        def __enter__(self):
            current[self.r].add("in")

        def __exit__(self, *_):
            current[self.r].clear()
    monkeypatch.setattr(torch.cuda, "device", on)
    assert list(replica_windows(lambda r, item: (r, item, current[r] == {"in"}), range(4), range(2), ["cuda:0", "cuda:1"])) == [
        (0, 0, True), (1, 1, True), (0, 2, True), (1, 3, True)]


def test_a_dead_replica_raises_after_its_started_peers_end():
    """Item 2 starts, then item 1 fails, and only that failure lets item 2 end. So the join is observable."""
    started, stop, ended = Event(), ReplicaStop(), []

    def run(r, item):
        if item == 1:
            assert started.wait(WAIT)
            raise RuntimeError("replica died")
        if item == 2:
            started.set()
            with stop.changed:
                assert stop.changed.wait_for(lambda: stop.error, WAIT)
        ended.append(item)
        return item
    walk = replica_windows(run, range(9), range(3), ["cpu"] * 3, stop=stop)
    assert next(walk) == 0
    with pytest.raises(RuntimeError, match="replica died"):
        next(walk)
    assert sorted(ended) == [0, 2]  # The window is joined, and no later window starts.


class QueuedPool(ThreadPoolExecutor):
    """The real pool, but it never starts the items that ``held`` names. They stay queued."""
    held = ()

    def submit(self, fn, *args):
        if args[-1] in self.held:
            future = Future()
            self.queued = [*getattr(self, "queued", ()), future]
            return future
        return super().submit(fn, *args)


def test_a_dead_replica_cancels_the_item_that_did_not_start(monkeypatch):
    pools = []

    class Pool(QueuedPool):
        held = (2,)

        def __init__(self, **options):
            super().__init__(**options)
            pools.append(self)
    monkeypatch.setattr(io_engine, "ThreadPoolExecutor", Pool)

    def run(r, item):
        if item == 1:
            raise RuntimeError("replica died")
        return item
    with pytest.raises(RuntimeError, match="replica died"):
        list(replica_windows(run, range(3), range(3), ["cpu"] * 3))
    assert [f.cancelled() for pool in pools for f in pool.queued] == [True]


# --- the output Fisher draw and fold

VOCAB, LENGTH = 11, 9


def head_case(seed=5, sequences=5):
    gen = torch.Generator().manual_seed(seed)
    head = torch.nn.Linear(6, VOCAB, bias=False)
    head.weight = torch.nn.Parameter(torch.randn(VOCAB, 6, generator=gen), requires_grad=False)
    hidden = torch.randn(sequences, LENGTH, 6, generator=gen) * torch.logspace(-2, 1, sequences)[:, None, None]
    mask = torch.rand(sequences, LENGTH, generator=gen) < 0.5
    mask[1] = False  # One sequence draws nothing.
    return head, hidden, mask


def pull(fisher, head, hidden, mask):
    with head.register_forward_hook(lambda _m, _a, out: fisher.tap(("head",), out)):
        return fisher.pull_head_chunks(hidden, head, logit_mask=mask, allow_empty=True)


def rows_of(mask, rows):
    return None if mask is None else mask[rows]


@pytest.mark.parametrize("masked", [False, True])
def test_assigned_states_are_the_serial_states_at_every_sequence(monkeypatch, masked):
    monkeypatch.setattr(fisher_stage, "HEAD_CHUNK", 4)
    head, hidden, mask = head_case()
    mask = mask if masked else None
    masks = [None] * len(hidden) if mask is None else mask
    planned = OutputFisher().draw_states((draw_sizes(LENGTH, VOCAB, m) for m in masks), VOCAB)
    serial = OutputFisher()
    for row in range(len(hidden)):
        assert torch.equal(serial.generator.get_state(), planned[row])
        pull(serial, head, hidden[row:row + 1], rows_of(mask, slice(row, row + 1)))
    assert torch.equal(serial.generator.get_state(), planned[-1])
    assert len({bytes(s.numpy().tobytes()) for s in planned}) == len(hidden) + (0 if masked else 1)
    # The native post-head path cuts a masked sequence into other chunks. It has its own plan.
    logits = head(hidden).requires_grad_(True)
    whole = OutputFisher().draw_states((draw_sizes(LENGTH, VOCAB, m, whole=True) for m in masks), VOCAB)
    native = OutputFisher()
    native.backward(logits, len(hidden), logit_mask=mask)
    assert torch.equal(native.generator.get_state(), whole[-1])


def sharded(head, hidden, mask, count, batch=1, states=None, commits=None):
    total = OutputFisher()
    batches = [range(i, min(i + batch, len(hidden))) for i in range(0, len(hidden), batch)]
    masks = [None] * len(hidden) if mask is None else mask
    planned = total.draw_states((draw_sizes(LENGTH, VOCAB, m) for m in masks), VOCAB)
    fold = FisherFold(total, len(batches))

    def sweep(_, r):
        own = range(r, len(batches), count)
        rows = [row for j in own for row in batches[j]]
        shard = FisherShard(fold, own, rows, states or planned)
        gradient = []
        for k, j in enumerate(own):
            part = slice(batches[j].start, batches[j].stop)
            gradient.append(pull(shard, head_copies[r], hidden[part], rows_of(mask, part)))
            shard.commit(None, k)
        return shard, rows, gradient
    head_copies = [deepcopy(head) for _ in range(count)]
    done = list(reversed_windows(sweep, range(count), range(count)))
    fold.close([shard for shard, *_ in done], "cpu")
    gradient = torch.empty_like(hidden)
    for _, rows, parts in done:
        gradient[rows] = torch.cat(parts)
    return total, gradient


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("batch", [1, 2])
def test_sharded_fisher_keeps_the_draw_and_the_ordered_sum(monkeypatch, masked, batch):
    monkeypatch.setattr(fisher_stage, "HEAD_CHUNK", 4)
    head, hidden, mask = head_case()
    mask = mask if masked else None
    serial = OutputFisher()
    expected = torch.cat([pull(serial, head, h, rows_of(mask, slice(i * batch, i * batch + len(h))))
                          for i, h in enumerate(hidden.split(batch))])
    for count in (1, 2, 3):
        total, gradient = sharded(head, hidden, mask, count, batch)
        assert torch.equal(gradient, expected) and torch.equal(total.sums["head"], serial.sums["head"])
        assert total.tokens == serial.tokens and torch.equal(total.generator.get_state(), serial.generator.get_state())
    # Controls: a seed that restarts per shard, and a sum of partial sums, both differ from the serial bits.
    restarted = [OutputFisher(), OutputFisher()]
    pieces = [pull(f, head, hidden[r::2], rows_of(mask, slice(r, None, 2))) for r, f in enumerate(restarted)]
    assert not torch.equal(pieces[1], expected[1::2])


def test_partial_sums_are_not_the_ordered_sum():
    parts = torch.randn(9, 64, generator=torch.Generator().manual_seed(2)).square()
    total, tree = OutputFisher(), [OutputFisher(), OutputFisher()]
    fold = FisherFold(total, 9)
    for j in reversed(range(9)):  # The last batch arrives first.
        fold.put("layer", j, [("u", parts[j])])
    serial = OutputFisher()
    for j in range(9):
        serial.add("u", parts[j])
        tree[j % 2].add("u", parts[j])
    assert torch.equal(total.sums["u"], serial.sums["u"])
    assert not torch.equal(tree[0].sums["u"] + tree[1].sums["u"], serial.sums["u"])


def test_fold_refuses_repeated_foreign_missing_and_misassigned_batches():
    part = [("u", torch.ones(2))]
    fold = FisherFold(OutputFisher(), 3)
    fold.put(0, 1, part)
    for batch in (1, 3, -1):  # Repeated while it waits, and outside the draw.
        with pytest.raises(ValueError, match="repeated or foreign Fisher batch"):
            fold.put(0, batch, part)
    with pytest.raises(ValueError, match="missing Fisher batches"):
        fold.close([], "cpu")
    fold.put(0, 0, part)
    with pytest.raises(ValueError, match="repeated or foreign"):  # Repeated after the fold took it.
        fold.put(0, 0, part)
    with pytest.raises(ValueError, match="missing Fisher batches"):  # A shard that never commits.
        FisherFold(OutputFisher(), 1).close([], "cpu")
    head, hidden, _ = head_case()
    states = OutputFisher().draw_states((draw_sizes(LENGTH, VOCAB) for _ in hidden), VOCAB)
    with pytest.raises(ValueError, match="assigned generator states"):  # A stale state plan.
        sharded(head, hidden, None, 2, states=[*states[:2], states[4], *states[3:]])
    shard = FisherShard(fold, [0], [0, 2], states)
    with pytest.raises(ValueError, match="splits an original batch"):
        pull(shard, head, hidden[[0, 2]], None)


def test_zero_route_and_missing_gradient_stay_separate_after_the_fold():
    total = OutputFisher()
    fold = FisherFold(total, 2)
    shards = [FisherShard(fold, [r], [], []) for r in range(2)]
    groups = {"down_proj": {0: ("hot",), 1: ("idle",), 2: ("once",)}}
    for r, ids in enumerate((torch.tensor([[0], [2]]), torch.tensor([[0], [0]]))):
        shards[r].record_routes(groups, ids, 3)
        shards[r].tokens = 2
        shards[r].parts = [("hot", torch.tensor([1., 0.]))] + ([("once", torch.tensor([4., 8.]))] if r == 0 else [])
    for r in (1, 0):
        shards[r].commit(0, 0)
    fold.close(shards, "cpu")
    assert total.routed_counts == {"hot": 3, "idle": 0, "once": 1} and total.tokens == 4
    keys, shapes = {n: n for n in ("hot", "idle", "once")}, dict.fromkeys(("hot", "idle", "once"), [2, 1])
    lost = deepcopy(total.sums)
    out = total.finish(keys, shapes, 4)
    assert torch.equal(out["idle"], torch.ones(2)) and torch.equal(out["once"], torch.tensor([1., 2.]))
    assert out["hot"][0] == 0.5 and 0 < out["hot"][1] < 1e-12
    assert total.provenance["unrouted_fallback_units"] == ["idle"] and total.provenance["floored_zero_rows"] == {"hot": 1}
    broken = OutputFisher()
    broken.sums, broken.tokens, broken.routed_counts = {"hot": lost["hot"]}, 4, {"hot": 3, "idle": 0, "once": 1}
    with pytest.raises(ValueError, match="missing units \\['once'\\]"):  # A visited unit without a gradient is an error.
        broken.finish(keys, shapes, 4)


# --- the decoder replay: every layer, both expert projections, the head

@pytest.fixture(scope="module")
def draw():
    from tests.deepseek_v41_fixtures import boundary_draw

    model, fit, _, _ = boundary_draw()
    return model, torch.cat((fit, fit[:1].flip(1)))  # Five sequences: the last batch of two is short.


def replica(model, fit, routes, guard, stream=None, eager=False):
    dense = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".indexer." not in n}
    roster, traces = {}, {}
    for i, layer in enumerate(model.model.layers):
        experts = layer.ffn.experts
        if eager:
            experts.config._experts_implementation = "eager"
        packed = {parent: {e: tuple(f"{i}.{e}.{role}" for role in roles) for e in range(4)}
                  for parent, roles in (("gate_up_proj", ("gate", "up")), ("down_proj", ("down",)))}
        roster[i] = [({n: m for n, m in dense.items() if n.startswith(f"model.layers.{i}.")}, (experts, packed))]
        traces[experts] = tuple(routes[f"fit.layers.{i}.{k}"] for k in ("topk_ids", "topk_weights"))
    roster["head"] = [({"lm_head": model.lm_head}, None)]
    return stage.Replica(model, fit, roster, traces, guard, stream)


def routes_of(model, fit, batch):
    return capture_routes(model, {i: layer.ffn.experts for i, layer in enumerate(model.model.layers)}, {"fit": fit}, batch=batch)


def open_guard(limit=1 << 40):
    asked = []

    def fits(label, reserve_bytes=0, reserve_device_bytes=0):
        asked.append(reserve_bytes + reserve_device_bytes)
        return asked[-1] <= limit
    setattr(fits, memory_management.SEPARATE_RESERVATIONS, True)
    return SimpleNamespace(check=lambda *a, **k: None, reservation_probe=lambda: fits, asked=asked)


def published(home, peers, root, batch, **options):
    """The entry files and the records of one capture, as the campaign writes them."""
    root.mkdir()
    passes = stage._fit_layers(*home[:1], None, *home[1:4], 3, home.guard, 2, batch=batch, stream=home.stream, peers=peers, **options)
    names = {}

    def watch():
        for grams in passes:
            names.update({n: n for group in grams for n in group})
            yield grams
    writer = stage._FitWrites(root, names, home.guard, 4 << 20)
    records = writer.write_layers(watch(), SimpleNamespace(require_unchanged=lambda: None), cuda=False)
    return codec.encoded(records), {n: (root / e["path"]).read_bytes() for n, e in records[0].items()}


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("mode", ["stream", "masked"])
def test_replicated_grams_publish_the_serial_files(tmp_path, draw, order, batch, mode):
    model, fit = draw
    routes, visited, options = routes_of(model, fit, batch), [], {}

    @contextmanager
    def stream(i, ahead, workspace):
        visited.append(i)
        yield
    if mode == "masked":
        mask = torch.rand(fit.shape, generator=torch.Generator().manual_seed(4)) < 0.5
        mask[:2] = False  # The first batch has no head row, so the fold starts on a later replica.
        options = dict(completion_mask=mask)
    streams = stream if mode == "stream" else None
    build = lambda: replica(deepcopy(model), fit, routes, open_guard(), streams)
    units = [set(), set()]
    serial = published(build(), (), tmp_path / "serial", batch, masked_units=units[0], **options)
    assert len(serial[1]) > 80
    for count in (2, 3, 7):  # Seven replicas are more than the batches.
        visited.clear()
        got = published(build(), [build() for _ in range(count - 1)], tmp_path / str(count), batch, masked_units=units[1], **options)
        assert got == serial and units[0] == units[1]
        batches = -(-len(fit) // batch)
        assert visited == ([i for i in range(6) for _ in range(min(count, batches))] if streams else [])


def eager_replica(model, fit, routes, limit=1 << 40):
    roster, traces = {}, {}
    for i, layer in enumerate(model.model.layers):
        roster[i] = [({f"{i}.o": layer.self_attn.o_proj}, (layer.mlp.experts, {
            "gate_up_proj": {e: (f"{i}.{e}.gate", f"{i}.{e}.up") for e in range(4)},
            "down_proj": {e: (f"{i}.{e}.down",) for e in range(4)}}))]
        traces[layer.mlp.experts] = tuple(routes[f"fit.layers.{i}.{k}"] for k in ("topk_ids", "topk_weights"))
    roster["head"] = [({"lm_head": model.lm_head}, None)]
    return stage.Replica(model, fit, roster, traces, open_guard(limit))


def test_eager_slot_replay_and_memory_splits_keep_the_serial_files(tmp_path):
    from tests.dag_fixtures.layer_major_stage1 import tiny

    model, _ = tiny("qwen3_moe")
    fit = torch.randint(0, 64, (5, 9), generator=torch.Generator().manual_seed(21))
    routes = capture_routes(model, {i: layer.mlp.experts for i, layer in enumerate(model.model.layers)}, {"fit": fit})
    build = lambda limit=1 << 40: eager_replica(deepcopy(model), fit, routes, limit)
    serial = published(build(), (), tmp_path / "serial", 1)
    assert published(build(), [build(), build()], tmp_path / "three", 1) == serial
    # A peer without room for a pass splits it on both replicas. The split changes no byte.
    calls, original = [], stage._fit_chunk
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stage, "_fit_chunk", lambda *a, **k: calls.append(1) or original(*a, **k))
        peer = build()
        published(build(), [peer], tmp_path / "wide", 1)
        wide = len(calls)
        calls.clear()
        assert published(build(), [build(max(peer.guard.asked) - 1)], tmp_path / "tight", 1) == serial
        assert len(calls) > wide
    # A tap that patches the process cannot run beside another replica.
    clamped = [build() for _ in range(2)]
    for r in clamped:
        r.model.model.layers[0].mlp.experts.swiglu_limit = 10.0
    with pytest.raises(ValueError, match="process-wide patch"):
        published(clamped[0], clamped[1:], tmp_path / "clamped", 1)


def sibling_model(change):
    """Two projections of one input family. One forward can replace the second input by an equal-Gram negative."""
    gen = torch.Generator().manual_seed(6)
    model = torch.nn.ModuleDict({n: torch.nn.Linear(5, 2, bias=False) for n in ("q_proj", "k_proj", "v_proj", "o_proj")})
    table = torch.randn(16, 5, generator=gen)

    def forward(input_ids, use_cache):
        x = table[input_ids]
        for n, module in model.items():
            module(-x if n == "v_proj" and int(input_ids[0, 0]) in change else x)
    model.forward = forward
    return model


@pytest.mark.parametrize("change", [(), (0,), (3,), (0, 1, 2, 3)])
def test_sibling_alias_survives_only_when_every_batch_shares_it(change, order):
    fit = torch.stack((torch.arange(4), torch.arange(4, 8), torch.arange(8, 12)), 1)

    def grams(count):
        parts = [stage.Replica(m, fit, {0: [(dict(m), None)]}, {}, open_guard()) for m in (sibling_model(change) for _ in range(count))]
        home, *peers = parts
        out, = stage._fit_layers(home.model, None, fit, home.roster, {}, 2, home.guard, 1, peers=peers)
        return {k: (g.count, g.visits, *g.host_tensors()) for k, g in out.items()}
    serial = grams(1)
    assert (("q_proj", "k_proj", "v_proj") in serial) == (not change)
    for count in (2, 4):
        got = grams(count)
        assert got.keys() == serial.keys()
        for key, values in serial.items():
            assert all(torch.equal(torch.as_tensor(a), torch.as_tensor(b)) for a, b in zip(values, got[key], strict=True)), key


def test_gram_fold_order_repeats_and_foreign_units():
    xs = torch.randn(6, 4, 7, generator=torch.Generator().manual_seed(8))

    def part(x, names=("u",), visits=1):
        gram = stage._FitGram(7)
        for _ in range(visits):
            gram.accumulate(x, 3)
        return {names: gram}, []
    serial = stage._FitGram(7)
    for x in xs:
        serial.accumulate(x, 3)
    total, _ = stage._fold_fit([part(x) for x in xs], 3, "cpu")
    assert all(torch.equal(a, torch.as_tensor(b)) for a, b in zip(map(torch.as_tensor, total["u",].host_tensors()), serial.host_tensors()))
    capped, held = stage._FitGram(7), []  # Six rows need all of the first batch and two rows of the second.
    for x in xs:
        capped.accumulate(x, 6)
        gram = stage._FitGram(7)
        gram.accumulate(x, 6)
        held.append(({("u",): gram}, []))
    prefix = stage._fold_fit(held, 6, "cpu")[0]["u",].host_tensors()[1]
    assert len(prefix) == 6 and torch.equal(prefix, capped.host_tensors()[1]) and torch.equal(prefix, xs.reshape(-1, 7)[:6])
    halves = [stage._fold_fit([part(x) for x in xs[r::2]], 3, "cpu")[0]["u",].hessian for r in range(2)]
    assert not torch.equal(halves[0] + halves[1], serial.hessian)  # Control: the FP32 order is observable.
    with pytest.raises(ValueError, match="one visit per forward"):
        stage._fold_fit([part(xs[0]), part(xs[1], visits=2)], 3, "cpu")
    with pytest.raises(ValueError, match="differ in their unit roster"):
        stage._fold_fit([part(xs[0]), part(xs[1], ("other",))], 3, "cpu")
    # The caller's first partial stays its own: the fold copies before it adds.
    first = part(xs[0])
    before = first[0]["u",].hessian.clone()
    stage._fold_fit([first, part(xs[1])], 3, "cpu")
    assert torch.equal(first[0]["u",].hessian, before)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("masked", [False, True])
def test_replicated_fisher_publishes_the_serial_diagonals(tmp_path, monkeypatch, draw, order, batch, masked):
    import json

    model, fit = draw
    monkeypatch.setenv("PRISMAQUANT_SCRATCH_TIERS", json.dumps([dict(path=str(tmp_path))]))
    monkeypatch.setattr(fisher_stage, "HEAD_CHUNK", 3)
    routes = routes_of(model, fit, batch)
    mask = None
    if masked:
        mask = torch.rand(fit.shape, generator=torch.Generator().manual_seed(9)) < 0.4
        mask[0] = False
    build = lambda: replica(deepcopy(model), fit, routes, open_guard())

    def run(count, name):
        home, *peers = [build() for _ in range(count)]
        fisher = stage._fit_fisher(*home[:4], batch, home.guard, logit_mask=mask, peers=peers)
        shapes = {n: [len(v)] for n, v in fisher.sums.items()}
        for module, stack in ((s[0], s[1]) for layer in home.roster.values() for _, s in layer if s):
            shapes.update({n: [getattr(module, p).shape[-2] // len(names)] for p, experts in stack.items()
                           for names in experts.values() for n in names})
        state = fisher.generator.get_state()
        tokens = fit.numel() if mask is None else int(mask.sum())
        ref = stage._publish_fisher(fisher, tmp_path / name, {n: n for n in shapes}, shapes, tokens)
        return ref["sha256"], state.tolist(), fisher.tokens, fisher.routed_counts, fisher.provenance
    serial = run(1, "serial")
    for count in (2, 3):
        assert run(count, str(count)) == serial


def test_fisher_refuses_an_eager_stack_and_a_replica_that_loses_a_batch(monkeypatch, draw):
    model, fit = draw
    routes = routes_of(model, fit, 1)
    eager = [replica(deepcopy(model), fit, routes, open_guard(), eager=True) for _ in range(2)]
    with pytest.raises(ValueError, match="use one Fisher replica"):
        stage._fit_fisher(*eager[0][:4], 1, eager[0].guard, peers=eager[1:])
    home, peer = [replica(deepcopy(model), fit, routes, open_guard()) for _ in range(2)]
    commit = FisherShard.commit
    monkeypatch.setattr(FisherShard, "commit", lambda self, owner, sequence: (
        None if self.batches[sequence] == 3 and owner == 2 else commit(self, owner, sequence)))
    with pytest.raises(ValueError, match="missing Fisher batches"):
        stage._fit_fisher(*home[:4], 1, home.guard, peers=[peer])


# --- MTP, the campaign entry points and the writer

def mtp_replica(seed=12, d=6):
    from tests.dag_fixtures.pact_campaign_hessian import _TinyMtpExperts

    gen = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.nn.Parameter(torch.randn(*shape, generator=gen), requires_grad=False)
    wrapper = torch.nn.Module()
    mtp = wrapper.mtp = torch.nn.Module()
    mtp.layers = torch.nn.ModuleList()
    for _ in range(3):
        layer = torch.nn.Module()
        layer.proj, layer.experts = torch.nn.Linear(d, d, bias=False), _TinyMtpExperts(d)
        layer.proj.weight, layer.experts.gate_up_proj, layer.experts.down_proj = rand(d, d), rand(2, 2 * d, d), rand(2, d, d)
        mtp.layers.append(layer)

    def forward(x, h, pos):
        x = x + h
        for i, layer in enumerate(mtp.layers):
            flat = layer.proj(x).reshape(-1, d)
            ids = ((pos.reshape(-1) + i) % 2).unsqueeze(-1)
            x = layer.experts(flat, ids, torch.ones_like(ids, dtype=flat.dtype)).view_as(x) + x
        return x
    mtp.forward = forward
    table = rand(32, d)
    body = SimpleNamespace(embed_tokens=lambda ids: table[ids])
    head = torch.nn.Linear(d, 13, bias=False)
    head.weight = rand(13, d)
    fit = torch.randint(0, 32, (5, 7), generator=gen)
    dense = {f"mtp.layers.{i}.proj": layer.proj for i, layer in enumerate(mtp.layers)}
    packed = {layer.experts: {"gate_up_proj": {e: (f"{i}.{e}.gate", f"{i}.{e}.up") for e in range(2)},
                              "down_proj": {e: (f"{i}.{e}.down",) for e in range(2)}} for i, layer in enumerate(mtp.layers)}
    profile = SimpleNamespace(mtp_body_hidden=lambda h, head: h)
    return stage.MtpReplica(SimpleNamespace(lm_head=head, body=body, table=table), profile, wrapper, fit, dense, packed, {}, open_guard())


@pytest.mark.parametrize("batch", [1, 2])
def test_replicated_mtp_passes_keep_the_serial_grams_and_draft_draw(monkeypatch, order, batch):
    def body_state(model, profile, fit, traces, guard, batches):
        return model.body, [model.table[(fit[b.start:b.stop] + 1) % 32] for b in batches], None
    monkeypatch.setattr(stage, "_collect_mtp_body_hidden", body_state)

    def run(count):
        home, *peers = [mtp_replica() for _ in range(count)]
        fisher = OutputFisher()
        passes = list(stage._fit_mtp_layer(*home[:-1], 2, home.guard, batch=batch, fisher=fisher, peers=peers))
        grams = [{k: (g.count, *map(torch.as_tensor, g.host_tensors())) for k, g in p.items()} for p in passes]
        return grams, fisher
    serial, expected = run(1)
    assert [len(p) for p in serial] == [10, 5] and expected.tokens == 30
    for count in (2, 3):
        got, fisher = run(count)
        assert [p.keys() for p in got] == [p.keys() for p in serial]
        for mine, theirs in zip(got, serial, strict=True):
            for key in theirs:
                assert mine[key][0] == theirs[key][0] and all(map(torch.equal, mine[key][1:], theirs[key][1:])), key
        assert fisher.sums.keys() == expected.sums.keys() and fisher.routed_counts == expected.routed_counts
        assert all(torch.equal(v, expected.sums[k]) for k, v in fisher.sums.items())
        assert torch.equal(fisher.generator.get_state(), expected.generator.get_state()) and fisher.tokens == expected.tokens


def test_capture_hessians_with_peers_writes_the_same_artifact(tmp_path, monkeypatch):
    from prismaquant import streaming_model
    from prismaquant.pact_campaign_io import campaign_json, read_pin, write
    from tests.dag_fixtures.pact_campaign_hessian import fit_fixture, grad_forward

    model, *_ = fit_fixture(tmp_path, monkeypatch, "", 1)
    spec = campaign_json((tmp_path / "spec.json").read_bytes())
    capture = stage.capture_hessians.func
    out = tmp_path / "eager"
    out.mkdir()
    # TinyFitTeacher runs its own expert loop. Only a process-wide tap can observe it.
    load = streaming_model.load_resident_source_model
    monkeypatch.setattr(streaming_model, "load_resident_source_model", lambda *a, **k: deepcopy(load(*a, **k)))
    with pytest.raises(ValueError, match="process-wide patch"):
        capture(spec, tmp_path, out, final_output=out, device="cpu", peers=["cpu"])
    # The same campaign with dense units only.
    topology, plan = read_pin(tmp_path, spec["topology"]), read_pin(tmp_path, spec["plan_inputs"])
    topology["blocks"] = topology["blocks"][:1]
    topology = write(tmp_path, "dense-topology.json", codec.encoded(topology))
    plan |= dict(stacks={}, expert_units={}, topology_sha256=topology["sha256"])
    spec |= dict(topology=topology, plan_inputs=write(tmp_path, "dense-plan.json", codec.encoded(plan)), capture_hout_diag=True)

    files = {}
    for name, peers in (("serial", []), ("peered", ["cpu"])):  # Equal path lengths: the reference bounds its metadata by them.
        out = tmp_path / name
        out.mkdir()
        with monkeypatch.context() as patch:
            models = []

            def fresh(*a, **k):
                # Each load gives a new teacher whose forward reads its own modules.
                teacher = load(*a, **k)
                other = teacher if not models else type(teacher)()
                if models:
                    other.load_state_dict(teacher.state_dict())
                    other._prismaquant_resident_source_initialization = dict(teacher._prismaquant_resident_source_initialization)
                models.append(other)
                if len(models) == 1:
                    other.__dict__.pop("forward", None)
                grad_forward(other, patch)
                return other
            patch.setattr(streaming_model, "load_resident_source_model", fresh)
            capture(spec, tmp_path, out, final_output=tmp_path / "final", device="cpu", peers=peers)
            assert len(models) == 1 + len(peers)
        files[name] = {str(p.relative_to(out)): file_sha256hex(p) for p in sorted(out.rglob("*")) if p.is_file()}
    assert files["serial"] == files["peered"] and "hout_diags.safetensors" in files["serial"]


def test_capture_mtp_hessians_with_peers_writes_the_same_artifact(tmp_path, monkeypatch, clone_files):
    """Run the campaign's own MTP test. Repeat its Fisher capture at batch one, serially and with a second teacher."""
    from prismaquant import streaming_model
    from tests.dag_fixtures import pact_campaign_hessian as campaign

    capture, files = stage.capture_mtp_hessians, {}

    def compared(spec, base, output, **options):
        capture(spec, base, output, **options)
        if not spec.get("capture_hout_diag"):
            return
        load, draft = streaming_model.load_resident_source_model, stage.mtp_draft_hidden
        with monkeypatch.context() as patch:
            # The fixture's draft is flat. A real draft keeps its sequence axis, which the draw needs.
            patch.setattr(stage, "mtp_draft_hidden", lambda mtp, body, model, x, h, pos: draft(mtp, body, model, x, h, pos).view_as(h))
            patch.setattr(stage, "campaign_experts", lambda plan: ("prismaquant_grouped", 1))
            patch.setattr(streaming_model, "load_resident_source_model", lambda *a, **k: deepcopy(load(*a, **k)))
            for name, peers in (("serial", []), ("peered", ["cpu"])):
                out = tmp_path / name
                out.mkdir()
                capture(spec, base, out, **options | dict(final_output=tmp_path / "final", peers=peers))
                files[name] = {str(p.relative_to(out)): file_sha256hex(p) for p in sorted(out.rglob("*")) if p.is_file()}
    monkeypatch.setattr(stage, "capture_mtp_hessians", compared)
    campaign.run_capture_mtp_hessians_collection_wire_mtp_and_export_arm(tmp_path, monkeypatch, clone_files)
    assert files["serial"] == files["peered"] and "hout_diags.safetensors" in files["serial"]


def test_replica_devices_and_load_contracts():
    assert replica_devices(["cuda"]) == ["cuda"]  # One device keeps its name.
    assert replica_devices(["cpu", "cpu"]) == [torch.empty(1).device] * 2  # A tensor's device has no CPU index.
    with pytest.raises(ValueError, match="distinct devices of one class"):
        replica_devices(["cpu", "mps"])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "get_device_name", lambda d: "A" if d.index < 2 else "B")
        patch.setattr(torch.cuda, "current_device", lambda: 1)
        assert replica_devices(["cuda", "cuda:0"]) == [torch.device("cuda", 1), torch.device("cuda", 0)]
        for devices in (["cuda", "cuda:1"], ["cuda:0", "cuda:2"]):  # The same device twice, and two device classes.
            with pytest.raises(ValueError, match="distinct devices of one class"):
                replica_devices(devices)
    model, other = (SimpleNamespace(_prismaquant_resident_source_initialization=dict(status=s)) for s in ("a", "b"))
    with pytest.raises(ValueError, match="different source state"):
        stage._load_contract(model, [SimpleNamespace(model=other)])


@pytest.mark.parametrize("unified", [False, True])
def test_writer_waits_for_the_copy_event_and_unified_memory_never_stages(tmp_path, monkeypatch, unified):
    """A discrete guard returns from ``submit`` with the copy in flight. The writer reads only after the event."""
    copied, log = Event(), []

    def slow_copy(tensors):
        host = [torch.full_like(t, float("nan")) for t in tensors]  # A read before the event sees these bytes.
        log.append("start")

        def ready():
            assert copied.wait(WAIT)
            log.append("event")
            for dest, t in zip(host, tensors, strict=True):
                dest.copy_(t)
            return host
        return ready
    monkeypatch.setattr(stage, "host_copy", slow_copy)
    monkeypatch.setattr(stage, "capability", lambda device: SimpleNamespace(unified=unified))
    def check(label, **_):
        if label == "after fit Hessian pass":  # Both entries are submitted, and the copy has not ended.
            log.append("submitted")
            copied.set()
    guard = SimpleNamespace(check=check, reservation_probe=lambda: lambda label, reserve_bytes: True, device="cuda")
    x = torch.randn(4, 8, generator=torch.Generator().manual_seed(3))

    def layers():
        gram = stage._FitGram()
        gram.accumulate(x, 2)
        yield {("a",): gram, ("b",): stage._FitGram(8)}  # An unrouted expert has nothing to copy.
    with ThreadPoolExecutor(2) as pool:
        monkeypatch.setattr(stage, "ENGINE", SimpleNamespace(width=3, submit=pool.submit))
        writer = stage._FitWrites(tmp_path, dict(a="a", b="b"), guard, 4 << 20)
        entries, counts, *_ = writer.write_layers(layers(), SimpleNamespace(require_unchanged=lambda: None), cuda=False)
    assert log == (["submitted"] if unified else ["start", "submitted", "event"])
    assert counts == dict(a=4, b=0)
    entry = torch.load(tmp_path / entries["a"]["path"], weights_only=True)
    assert torch.equal(entry["hessian"], x.T @ x) and torch.equal(entry["inputs"], x[:2]) and entry["max_abs"] == float(x.abs().max())


# --- the Tessera calibration forward

@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("max_rows", [0, 3])
def test_replicated_calibration_statistics_equal_the_serial_statistics(monkeypatch, shared, max_rows):
    from prismaquant import tessera_calibration_forward
    from tests.dag_fixtures.tessera_campaign_packed import EXPERT_PREFIX, _RoutedModel

    targets = ["model.layers.0.attention", *(f"{EXPERT_PREFIX}.{e}.{p}" for e in range(2) for p in ("w1", "w3", "w2"))]
    gen = torch.Generator().manual_seed(15)
    tokens = [torch.randn(1, 5, 4, generator=gen) for _ in range(7)]
    tokens[0][..., 0] = tokens[0][..., 0].abs() + 1  # The first batch never visits the second expert.
    options = dict(want_hessian=True, shared_packed_inputs=shared)
    serial = capture_activation_statistics(_RoutedModel(), targets, tokens, max_rows, "cpu", **options)
    windows = tessera_calibration_forward.replica_windows
    for count in (1, 2, 3):
        monkeypatch.setattr(tessera_calibration_forward, "replica_windows", windows)
        got = capture_replicated_statistics([(_RoutedModel(), "cpu") for _ in range(count)], targets, tokens, max_rows, **options)
        assert got.token_counts == serial.token_counts and got.max_abs == serial.max_abs
        assert got.rows.keys() == serial.rows.keys() and got.hessians.keys() == serial.hessians.keys()
        for name in targets:
            assert torch.equal(got.hessians[name], serial.hessians[name]), name
            assert (got.rows[name] is None and serial.rows[name] is None) or torch.equal(got.rows[name], serial.rows[name])
    halves = [capture_activation_statistics(_RoutedModel(), targets[:1], tokens[r::2], 0, "cpu", want_hessian=True).hessians[targets[0]]
              for r in range(2)]
    assert not torch.equal(halves[0] + halves[1], serial.hessians[targets[0]])  # Control.
    assert capture_replicated_statistics([(_RoutedModel(), "cpu")] * 1, targets, tokens, 1).hessians == {}


def test_replicated_calibration_refusals():
    from tests.dag_fixtures.tessera_campaign_packed import EXPERT_PREFIX, _RoutedModel

    model = _RoutedModel()
    with pytest.raises(ValueError, match="its own model"):
        capture_replicated_statistics([(model, "cpu")] * 2, ["model.layers.0.attention"], [torch.ones(1, 2, 4)], 1)
    idle = f"{EXPERT_PREFIX}.1.w2"
    with pytest.raises(RuntimeError, match="no routed calibration rows"):  # No batch of the draw visits it.
        capture_replicated_statistics([(_RoutedModel(), "cpu") for _ in range(2)], [idle], [torch.ones(1, 2, 4)] * 3, 1)
    twice = torch.nn.Module()
    twice.proj = torch.nn.Linear(4, 4, bias=False)
    twice.forward = partial(lambda proj, x: proj(proj(x)), twice.proj)
    with pytest.raises(RuntimeError, match="one visit per forward"):
        capture_replicated_statistics([(twice, "cpu")], ["proj"], [torch.ones(1, 2, 4)], 1)


# --- R2: the lifetime, the modes and the admission of replicated work

class JoinedPool(ThreadPoolExecutor):
    """The real pool. ``joining`` is set only when the walk joins it, so a test can hold a worker until the join."""
    joining = None

    def shutdown(self, *args, **options):
        self.joining.set()
        super().shutdown(*args, **options)


def linear_replica(run, fit, guard=None, **modules):
    """A replica whose forward is ``run(model, input_ids)`` over plain linear projections."""
    model = torch.nn.Module()
    for name, module in modules.items():
        setattr(model, name, module)
    model.forward = lambda input_ids, use_cache: run(model, input_ids)
    return stage.Replica(model, fit, {0: [(dict(modules), None)]}, {}, guard or open_guard())


def test_a_fold_error_joins_the_running_peer_and_removes_its_hooks(monkeypatch):
    joining, peer_runs, ended = Event(), Event(), []
    monkeypatch.setattr(io_engine, "ThreadPoolExecutor", type("Pool", (JoinedPool,), dict(joining=joining)))

    def run(index, model, ids):
        x = ids.float()
        if index:
            peer_runs.set()
            assert joining.wait(WAIT)  # Only the join of a closed walk lets this forward end.
        else:
            assert peer_runs.wait(WAIT)
            model.proj(x)  # The second visit is the fold's refusal, on the caller's thread.
        model.proj(x)
        ended.append(index)
    fit = torch.ones(2, 2, dtype=torch.long)
    home, peer = (linear_replica(partial(run, i), fit, proj=torch.nn.Linear(2, 2)) for i in range(2))
    with pytest.raises(ValueError, match="one visit per forward") as refused:
        list(stage._fit_layers(home.model, None, fit, home.roster, {}, 1, home.guard, 1, peers=[peer]))
    # The caller still holds the traceback, and with it the walk. So no garbage collection can end it.
    assert refused.tb and ended == [0, 1] and not any(r.model.proj._forward_hooks for r in (home, peer))


def test_a_failed_replica_stops_a_peer_at_its_next_batch():
    """The peer waits for a batch that the failed replica never gives. Its error, not the stop, reaches the caller."""
    stop, waiting = ReplicaStop(), Event()
    fold, ended = FisherFold(OutputFisher(), 4, window=1, stop=stop), []

    def run(r, item):
        if item == 1:
            assert waiting.wait(WAIT)
            raise OSError("replica lost")
        waiting.set()
        try:
            fold.admit("layer", 3)
        except ReplicaStopped as error:
            ended.append(error.__cause__)
            raise
    with pytest.raises(OSError, match="replica lost") as lost:
        list(replica_windows(run, range(2), range(2), ["cpu"] * 2, stop=stop))
    assert ended == [lost.value]
    with pytest.raises(ReplicaStopped):
        fold.put("layer", 0, [])


@pytest.mark.timeout(120)
def test_thread_start_failure_releases_fisher_agreement(monkeypatch):
    import threading

    stop, waiting, ended = ReplicaStop(), Event(), Event()
    fold = FisherFold(OutputFisher(), 2, stop=stop)
    start = threading.Thread.start

    def fail_second(thread):
        if thread.name.endswith("_1"):
            assert waiting.wait(WAIT)
            raise RuntimeError("no second thread")
        return start(thread)

    def run(*_):
        with fold.lock:
            waiting.set()
            try:
                fold.agree(1, 2)
            finally:
                ended.set()

    monkeypatch.setattr(threading.Thread, "start", fail_second)
    with pytest.raises(RuntimeError, match="no second thread") as error:
        list(replica_windows(run, range(2), range(2), ["cpu"] * 2, stop=stop))
    assert stop.error is error.value and ended.is_set() and fold.cuts == [1]


def test_a_closed_walk_joins_its_window():
    begun, stop, ended = Event(), ReplicaStop(), []

    def run(r, item):
        if item == 1:
            begun.set()
            with stop.changed:
                assert stop.changed.wait_for(lambda: stop.error, WAIT)
            ended.append(item)
        else:
            assert begun.wait(WAIT)
        return item
    walk = replica_windows(run, range(4), range(2), ["cpu"] * 2, stop=stop)
    assert next(walk) == 0
    walk.close()
    assert ended == [1]


def test_no_result_of_a_window_lives_beside_the_next_window():
    from weakref import ref

    alive, beside, both = {}, {}, [Event(), Event()]

    def run(r, item):
        if item > 1:
            both[r].set()
            assert both[1 - r].wait(WAIT)
            beside[item] = [j for j in (0, 1) if alive[j]() is not None]
        value = torch.zeros(2)
        alive[item] = ref(value)
        return value
    for value in replica_windows(run, range(4), range(2), ["cpu"] * 2):
        del value
    assert beside == {2: [], 3: []}


@pytest.mark.parametrize("count", [1, 2, 3])
def test_autocast_and_gradient_modes_do_not_depend_on_the_replica_count(count):
    gen = torch.Generator().manual_seed(31)
    data = [torch.randn(1, 5, 3, generator=gen) for _ in range(5)]
    weight = torch.randn(2, 3, generator=gen)

    def model():
        m = torch.nn.Module()
        m.proj, m.last = torch.nn.Linear(3, 2, bias=False), torch.nn.Linear(2, 2, bias=False)
        m.proj.weight.data, m.last.weight.data = weight.clone(), torch.ones(2, 2)
        m.forward = lambda x: m.last(m.proj(x))
        return m

    def capture(count):
        return capture_replicated_statistics([(model(), "cpu") for _ in range(count)], ["proj", "last"], data, 2, want_hessian=True)
    plain = capture(1).hessians
    with torch.autocast("cpu", dtype=torch.bfloat16):
        serial, got = capture_activation_statistics(model(), ["proj", "last"], data, 2, "cpu", want_hessian=True), capture(count)
        modes = list(replica_windows(lambda r, _: (torch.is_autocast_enabled("cpu"), torch.get_autocast_dtype("cpu"),
                                                   torch.is_grad_enabled()), range(4), range(count), ["cpu"] * count))
    assert modes == [(True, torch.bfloat16, True)] * 4
    for name in ("proj", "last"):
        assert got.hessians[name].dtype == torch.float32 and torch.equal(got.hessians[name], serial.hessians[name])
    assert torch.equal(got.hessians["proj"], plain["proj"])  # The FP32 inputs of the first layer give the FP32 product.
    assert not torch.equal(got.hessians["last"], plain["last"])  # Control: autocast still reaches the forward itself.
    with torch.no_grad():
        assert list(replica_windows(lambda r, _: torch.is_grad_enabled(), range(3), range(count), ["cpu"] * count)) == [False] * 3


def test_fit_grams_stay_fp32_under_autocast():
    fit = torch.arange(10).reshape(5, 2)
    table = torch.randn(10, 4, generator=torch.Generator().manual_seed(37))

    def grams(count):
        home, *peers = [linear_replica(lambda m, ids: m.proj(table[ids]), fit, proj=torch.nn.Linear(4, 2)) for _ in range(count)]
        out, = stage._fit_layers(home.model, None, fit, home.roster, {}, 2, home.guard, 1, peers=peers)
        return out["proj",].hessian
    plain = grams(1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert all(torch.equal(grams(count), plain) and grams(count).dtype == torch.float32 for count in (1, 2, 3))


@pytest.mark.parametrize("count", [1, 2, 3])
def test_a_forward_that_misses_a_dense_projection_is_refused(count):
    fit = torch.arange(6).reshape(3, 2)

    def run(model, ids):
        model.kept(ids.float())
        if int(ids[0, 0]) != 2:  # The middle sequence loses one projection.
            model.lost(ids.float())
    home, *peers = [linear_replica(run, fit, kept=torch.nn.Linear(2, 2), lost=torch.nn.Linear(2, 2)) for _ in range(count)]
    with pytest.raises(ValueError, match="no fit rows for \\['lost'\\]: the native forward missed"):
        list(stage._fit_layers(home.model, None, fit, home.roster, {}, 1, home.guard, 1, peers=peers))


def limited_guard(limit):
    """One pool. The probe and the hard check use the same limit."""
    asked = []

    def fits(label, reserve_bytes=0, reserve_device_bytes=0):
        asked.append((label, reserve_bytes, reserve_device_bytes))
        return reserve_bytes + reserve_device_bytes <= limit

    def check(label, **charge):
        if not fits(label, **charge):
            raise memory_management.ResourceRefusal(label)
    for call in (fits, check):
        setattr(call, memory_management.SEPARATE_RESERVATIONS, True)
    return SimpleNamespace(check=check, reservation_probe=lambda: fits, asked=asked)


@pytest.mark.parametrize("probe", [False, True])
def test_the_smallest_replicated_gram_pass_needs_its_joint_charge(probe):
    """The home's fold, transfer and prefix, and the peer's part, are refused before a worker starts."""
    fit, forwards = torch.arange(4).reshape(2, 2), []

    def capture(limit):
        def guard():
            g = limited_guard(limit)
            if not probe:
                del g.reservation_probe
            return g
        home, peer = (linear_replica(lambda m, ids: forwards.append(1) or m.proj(torch.ones(1, 2, 5)), fit, guard(),
                                     proj=torch.nn.Linear(5, 2)) for _ in range(2))
        out = list(stage._fit_layers(home.model, None, fit, home.roster, {}, 2, home.guard, 1, peers=[peer]))
        return out, home, peer
    _, home, peer = capture(1 << 30)
    (host, device), (peer_host, peer_device) = (max((c[1:] for c in r.guard.asked), key=sum) for r in (home, peer))
    rows, gram = 2 * 4 * 5, 4 * 5**2
    assert host == peer_host == 3 * rows and device - peer_device == 2 * gram  # Two parts and the fold hold prefix rows.
    forwards.clear()
    capture(host + device)
    assert len(forwards) == 2
    forwards.clear()
    with pytest.raises(memory_management.ResourceRefusal):
        capture(host + device - 1)
    assert not forwards


def serial_guard(model, fit, routes):
    home = replica(deepcopy(model), fit, routes, limited_guard(1 << 40))
    list(stage._fit_layers(home.model, None, fit, home.roster, home.traces, 1, home.guard, 6))
    return home.guard


def test_the_head_and_mtp_passes_need_their_joint_charge(monkeypatch, draw):
    model, fit = draw
    routes = routes_of(model, fit, 1)

    def head(limit):
        home, peer = (replica(deepcopy(model), fit, routes, limited_guard(limit))._replace(stream=None) for _ in range(2))
        list(stage._fit_layers(home.model, None, fit, home.roster, home.traces, 1, home.guard, 6, peers=[peer]))
        return [[c[1:] for c in r.guard.asked if c[0] == "before fit head Hessian"] for r in (home, peer)]
    ((host, device),), ((peer_host, peer_device),) = head(1 << 40)
    cols = model.lm_head.in_features
    assert host == peer_host and device - peer_device == 8 * cols**2
    (alone, _), = [c[1:] for c in serial_guard(model, fit, routes).asked if c[0] == "before fit head Hessian"]
    assert host == 2 * alone + 4 * cols  # Two parts and the fold's own prefix row.

    monkeypatch.setattr(stage, "_collect_mtp_body_hidden", lambda model, profile, fit, traces, guard, batches: (
        model.body, [model.table[(fit[b.start:b.stop] + 1) % 32] for b in batches], None))
    passes, run = [], stage._fit_mtp_pass
    monkeypatch.setattr(stage, "_fit_mtp_pass", lambda *a: passes.append(1) or run(*a))

    def mtp(limit):
        home, peer = (r._replace(guard=limited_guard(limit)) for r in (mtp_replica(), mtp_replica()))
        out = list(stage._fit_mtp_layer(*home[:-1], 2, home.guard, batch=2, fisher=OutputFisher(), peers=[peer]))
        return out, [c for c in home.guard.asked if c[0] == "before replicated MTP pass"]
    out, asked = mtp(1 << 40)
    assert len(asked) == len(out) == 2 and len(passes) == 6
    first, second = (sum(c[1:]) for c in asked)
    assert first > second  # The first pass also holds the Fisher fold.
    passes.clear()
    with pytest.raises(memory_management.ResourceRefusal, match="replicated MTP pass"):
        mtp(first - 1)
    assert not passes


# --- R2: the Fisher fold is charged for each head chunk, and bounded

def storage(tensors):
    """The bytes of the distinct buffers behind some tensors."""
    return sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}.values())


def test_the_fold_charge_covers_every_head_chunk_of_a_waiting_batch():
    head = torch.nn.Linear(5, 17, bias=False)
    gen = torch.Generator().manual_seed(41)
    hidden, mask = torch.randn(4, 769, 5, generator=gen), torch.rand(4, 769, generator=gen) < 0.5
    mask[3] = False  # Its chunks give zero vectors, and each still waits.
    total = OutputFisher()
    fold = FisherFold(total, 2, window=2)
    states = total.draw_states([draw_sizes(769, 17, m) for m in mask], 17)
    pull(shard := FisherShard(fold, [1], [2, 3], states), head, hidden[2:], mask[2:])
    device = storage([v for _, v in shard.parts])
    shard.commit(None, 0)
    waiting = storage([v for _, v in fold.waiting[None][1]])
    roster = {0: [(dict(head=head), None)]}
    pulls = stage._head_pulls(SimpleNamespace(lm_head=head), 2, 769)
    assert pulls == 8 and waiting == stage._fisher_fold_bytes(roster, {}, 1, head=head, pulls=pulls) == 8 * 4 * 17
    charge = stage._fisher_fold_charge(roster, {}, 2, head=head, pulls=pulls)
    assert charge == dict(cpu_bytes=2 * waiting + 4 * 17, device_bytes=2 * device)
    # DeepSeek-V4.1: 129280 tokens, 2048 positions and two sequences give 64 head vectors for each batch.
    assert stage._head_pulls(SimpleNamespace(lm_head=SimpleNamespace(out_features=129280)), 2, 2048) == 64


def test_whole_fisher_charges_both_copies_before_a_forward():
    fit = torch.arange(12).reshape(4, 3)

    def view():
        layers = {f"p{i}": torch.nn.Linear(16, 16) for i in range(8)}
        layers["lm_head"] = torch.nn.Linear(16, 16)
        r = linear_replica(lambda *_: pytest.fail("undersized forward"), fit, limited_guard(2879), **layers)
        return r._replace(roster={n: [({n: m}, None)] for n, m in layers.items()})

    home, peer = view(), view()
    # Nine vectors of 64 bytes in each of two commits, two joined copies and one set of sums.
    with pytest.raises(memory_management.ResourceRefusal, match="contribution fold"):
        stage._fit_fisher(*home[:4], 1, home.guard, peers=[peer])
    assert home.guard.asked == [("Fisher contribution fold", 2880, 0)]
    assert stage._fisher_fold_charge(home.roster, {}, 2, whole=True)["device_bytes"] == 1152
    assert stage._fisher_fold_charge(home.roster, {}, 2)["device_bytes"] == 576


def test_fisher_transfer_checks_the_actual_sums_before_copy():
    fold = FisherFold(OutputFisher(), 1)
    fold.put(0, 0, [("a", torch.ones(4)), ("b", torch.ones(7))])
    with pytest.raises(memory_management.ResourceRefusal, match="final transfer"):
        fold.close([], "meta", limited_guard(43))
    assert all(t.device.type == "cpu" for t in fold.total.sums.values())
    fold.close([], "meta", limited_guard(44))
    assert all(t.device.type == "meta" for t in fold.total.sums.values())


@pytest.mark.parametrize("capacity, prefetch", [(15, False), (25, True)])
def test_fisher_planes_share_the_live_teacher_window(draw, monkeypatch, capsys, capacity, prefetch):
    from prismaquant import pact_campaign_probe as probe
    from prismaquant.streaming_model import _LayerWindow

    model, fit = draw
    fit = fit[:1]
    home = replica(model, fit, routes_of(model, fit, 1), open_guard())
    expected = stage._fit_fisher(*home[:4], 1, home.guard)
    capsys.readouterr()
    gib, held, installs = 1 << 30, set(), []
    window = _LayerWindow([8 * gib] * 2, gib, 2 * gib)
    monkeypatch.setattr(stage, "_layer_bytes", lambda _: 8 * gib)
    monkeypatch.setattr(probe, "_stage1_layer_bytes", lambda *a: 5 * gib)

    def fits(label, reserve_bytes):
        return reserve_bytes <= (capacity - 8 * len(held)) * gib

    def install(i, ahead):
        held.add(i)
        installs.append(ahead)
        if ahead is not None:
            held.add(ahead)
        assert fits("replay", 5 * gib)

    guard = SimpleNamespace(device=fit.device, check=None, reservation_probe=lambda: fits)
    monkeypatch.setattr(probe, "streamed_teacher", lambda *a, **k: (
        model, None, None, install, held.remove, dict, window, lambda: (0, 0)))
    with probe.capture_teacher({}, {}, None, None, guard, force_streamed=True) as (_, _, stream):
        actual = stage._fit_fisher(*home[:4], 1, guard, stream)
    assert not held and installs and any(i is not None for i in installs) == prefetch
    log = capsys.readouterr().out
    for name in ("boundary.pre_mix", "cotangent.pre_mix", "head boundary", "head cotangent"):
        assert f"[scratch] {name} plane:" in log
    assert actual.sums.keys() == expected.sums.keys() and actual.tokens == expected.tokens
    assert all(torch.equal(actual.sums[n], v) for n, v in expected.sums.items())


def test_fold_stays_charged_at_source_prefetch_and_both_head_casts(draw, monkeypatch):
    from contextlib import ExitStack, nullcontext
    from prismaquant import pact_campaign_probe as probe
    from prismaquant.streaming_model import _LayerWindow

    budget, requests = 1 << 36, []
    monkeypatch.setattr(stage, "capability", lambda _: memory_management.Capability("cuda", True, 2 * budget))
    monkeypatch.setattr(stage, "_fisher_fold_charge", lambda *a, **k: dict(cpu_bytes=budget, device_bytes=0))
    model, fit = draw
    routes = routes_of(model, fit, 1)

    def guarded(r):
        r.guard.device = torch.device("cpu")
        def cast(reserve):
            requests.append(reserve(budget))
            return nullcontext()
        r.model.lm_head.fp32_weight_cache = cast
        return r

    installs = []
    with ExitStack() as scope:
        def streamed(r):
            guarded(r)
            monkeypatch.setattr(probe, "streamed_teacher", lambda *a, **k: (
                r.model, None, None, lambda i, ahead: installs.append(ahead), lambda i: None, dict,
                _LayerWindow([budget // 2] * 2, 0, 0), lambda: (0, 0)))
            _, _, stream = scope.enter_context(probe.capture_teacher({}, {}, None, None, r.guard, force_streamed=True))
            return r._replace(stream=stream)
        home, peer = map(streamed, fisher_replicas(model, fit, routes, 2, lambda: limited_guard(2 * budget - 1)))
        stage._fit_fisher(*home[:4], 1, home.guard, home.stream, peers=[peer])
    assert installs and not any(i is not None for i in installs)
    assert requests == [False, False]
    requests.clear()
    monkeypatch.setattr(stage, "_collect_mtp_body_hidden", lambda model, profile, fit, traces, guard, batches: (
        model.body, [model.table[(fit[b.start:b.stop] + 1) % 32] for b in batches], None))
    home, peer = (guarded(mtp_replica()._replace(guard=limited_guard(2 * budget - 1))) for _ in range(2))
    list(stage._fit_mtp_layer(*home[:-1], 2, home.guard, batch=2, fisher=OutputFisher(), peers=[peer]))
    assert requests == [False] * 3


def fisher_replicas(model, fit, routes, count, guard=open_guard):
    return [replica(deepcopy(model), fit, routes, guard()) for _ in range(count)]


@pytest.mark.parametrize("count", [2, 3])
def test_waiting_fisher_batches_stay_within_the_window_and_the_charge(tmp_path, monkeypatch, draw, count):
    """Replica 0 commits last in each layer, so its peers run as far ahead as the fold lets them."""
    import json

    model, fit = draw
    fit = torch.cat((fit, fit.flip(1)))
    monkeypatch.setenv("PRISMAQUANT_SCRATCH_TIERS", json.dumps([dict(path=str(tmp_path))]))
    monkeypatch.setattr(fisher_stage, "HEAD_CHUNK", 3)
    routes = routes_of(model, fit, 1)
    serial = stage._fit_fisher(*fisher_replicas(model, fit, routes, 1)[0][:4], 1, open_guard())
    put, admit, depth, held, folds = FisherFold.put, FisherFold.admit, [], [], []

    def last(self, owner, batch):
        if batch % count == 0:
            with self.lock:
                ahead = range(batch + 1, min(batch + count, self.batches))
                assert self.lock.wait_for(lambda: self.stop.error or all(b in self.waiting.get(owner, ()) for b in ahead), WAIT)
        admit(self, owner, batch)
    monkeypatch.setattr(FisherFold, "admit", last)

    def watched(self, owner, batch, parts):
        put(self, owner, batch, parts)
        with self.lock:
            folds.append(self)
            depth.append(max(max(waiting, default=0) - self.done.get(at, 0) for at, waiting in self.waiting.items()))
            held.append(storage([v for w in self.waiting.values() for rows in w.values() for _, v in rows]) + storage(self.total.sums.values()))
    monkeypatch.setattr(FisherFold, "put", watched)
    marked, charge = 1 << 40, stage._fisher_fold_charge  # Far above any workspace here, so a placement that forgets it shows.
    monkeypatch.setattr(stage, "_fisher_fold_charge", lambda *a, **k: {side: n + marked for side, n in charge(*a, **k).items()})
    home, *peers = fisher_replicas(model, fit, routes, count, lambda: limited_guard(1 << 50))
    fisher = stage._fit_fisher(*home[:4], 1, home.guard, peers=peers)
    assert all(torch.equal(fisher.sums[n], v) for n, v in serial.sums.items()) and fisher.sums.keys() == serial.sums.keys()
    assert folds[0].window == count and max(depth) == count - 1
    charges = [[c for c in r.guard.asked if c[0] == "Fisher contribution fold"] for r in (home, *peers)]
    assert all(len(c) == 1 and c == charges[0] for c in charges) and max(held) <= charges[0][0][1] - marked
    # Each later placement still holds the fold's charge beside its own.
    placed = [c for r in (home, *peers) for c in r.guard.asked if c[0] == "Fisher boundary placement"]
    assert placed and all(host >= charges[0][0][1] and device >= charges[0][0][2] for _, host, device in placed)


def test_unequal_fisher_slices_are_cut_alike(tmp_path, monkeypatch, draw):
    """One replica could place its whole share, the other one batch. Unequal cuts would make them wait for each other."""
    import json

    model, fit = draw
    monkeypatch.setenv("PRISMAQUANT_SCRATCH_TIERS", json.dumps([dict(path=str(tmp_path))]))
    routes, slices, lock, starts = routes_of(model, fit, 1), stage._fisher_slices, Lock(), []
    serial = stage._fit_fisher(*fisher_replicas(model, fit, routes, 1)[0][:4], 1, open_guard())

    def uneven(batches, *rest):
        with lock:
            starts.append(len(batches))
            short = len(starts) == 1
        return ((i, slice(b.start, b.stop)) for i, b in enumerate(batches)) if short else slices(batches, *rest)
    monkeypatch.setattr(stage, "_fisher_slices", uneven)
    sweeps = []
    from prismaquant import layer_major
    sweep = layer_major.reverse_fisher_sweep
    monkeypatch.setattr(layer_major, "reverse_fisher_sweep", lambda model, rows, *a, **k: sweeps.append(len(rows)) or sweep(model, rows, *a, **k))
    home, peer = fisher_replicas(model, fit, routes, 2)
    fisher = stage._fit_fisher(*home[:4], 1, home.guard, peers=[peer])
    assert sweeps == [1] * 5 and sorted(starts) == [2, 3]
    assert all(torch.equal(fisher.sums[n], v) for n, v in serial.sums.items())


# --- R2: one set of replica checks at each public entry

def test_every_fit_entry_checks_models_devices_and_expert_taps(monkeypatch, draw):
    model, fit = draw
    routes = routes_of(model, fit, 1)
    home, peer = fisher_replicas(model, fit, routes, 2)
    calls = {
        "gram": lambda *peers: list(stage._fit_layers(home.model, None, fit, home.roster, home.traces, 1, home.guard, 2, peers=peers)),
        "fisher": lambda *peers: stage._fit_fisher(*home[:4], 1, home.guard, peers=peers)}
    foreign = peer._replace(fit=SimpleNamespace(device=torch.device("meta")))
    for call in calls.values():
        with pytest.raises(ValueError, match="its own model"):
            call(home)
        with pytest.raises(ValueError, match="distinct devices of one class"):
            call(foreign)
    mtp = mtp_replica()
    with pytest.raises(ValueError, match="its own model"):
        list(stage._fit_mtp_layer(*mtp[:-1], 2, mtp.guard, peers=[mtp]))
    eager = replica(deepcopy(model), fit, routes, open_guard(), eager=True)
    assert all(map(grouped_experts.active, home.traces)) and not any(map(grouped_experts.active, eager.traces))
    with pytest.raises(ValueError, match="use one Fisher replica"):  # Only the peer is eager.
        calls["fisher"](eager)


def test_calibration_and_routes_check_their_replicas(monkeypatch, draw):
    from prismaquant import pact_campaign_probe as probe

    model, fit = draw
    with pytest.raises(ValueError, match="its own model"):
        capture_replicated_statistics([], ["a"], [torch.ones(1, 2, 4)], 1)
    twins = [torch.nn.Sequential(torch.nn.Linear(4, 2)) for _ in range(2)]
    with pytest.raises(ValueError, match="distinct devices of one class"):
        capture_replicated_statistics(list(zip(twins, ("cpu", "meta"))), ["0"], [torch.ones(1, 2, 4)] * 2, 1)
    stacks = lambda m: {i: layer.ffn.experts for i, layer in enumerate(m.model.layers)}
    other = deepcopy(model)
    routes = lambda *peer, count=len(fit): capture_routes(model, stacks(model), {"fit": fit[:count]}, batch=2, peers=[peer])
    for count in (1, len(fit)):  # Also when the draw is too short to give the peer a batch.
        with pytest.raises(ValueError, match="its own model"):
            routes(model, stacks(model), None, "cpu", count=count)
        with pytest.raises(ValueError, match="distinct devices of one class"):
            routes(other, stacks(other), None, "meta", count=count)
        for held in ({}, {0: stacks(other)[0]}, stacks(model)):  # No stack, a missing layer, and another replica's modules.
            with pytest.raises(ValueError, match="differ in their expert stacks"):
                routes(other, held, None, "cpu", count=count)
    run = probe._route_groups
    monkeypatch.setattr(probe, "_route_groups", lambda *a: [{k: v for k, v in taken.items() if k} for taken in run(*a)])
    with pytest.raises(ValueError, match="missed a routed stack"):  # A batch that returns without layer zero.
        routes(other, stacks(other), None, "cpu")


def test_scratch_shares_divide_every_directory(tmp_path, monkeypatch):
    from shutil import disk_usage

    declared = [dict(path=str(tmp_path), max_bytes=10), dict(path="/fast", max_bytes=7, rdma=True)]
    assert scratch_shares(declared, 1) is declared
    assert [d["max_bytes"] for d in scratch_shares(declared, 3)] == [3, 2]
    with pytest.raises(ValueError, match="less than one for each of 8 replicas"):
        scratch_shares(declared, 8)
    usage = SimpleNamespace(total=1000, used=0, free=700)
    monkeypatch.setattr("shutil.disk_usage", lambda path: usage)
    share, = scratch_shares([dict(path=str(tmp_path))], 4)  # A directory without a limit keeps a tenth free.
    assert share["max_bytes"] == 150
    usage.free = 50
    assert scratch_shares([dict(path=str(tmp_path))], 4)[0]["max_bytes"] == 1  # A full directory admits no plane.
    monkeypatch.undo()
    assert 2 * scratch_shares([dict(path=str(tmp_path))], 2)[0]["max_bytes"] <= disk_usage(tmp_path).free


def test_fisher_replicas_share_an_unlimited_scratch_directory(tmp_path, monkeypatch, draw):
    import json
    from prismaquant import hardware_tiers

    model, fit = draw
    monkeypatch.setenv("PRISMAQUANT_SCRATCH_TIERS", json.dumps([dict(path=str(tmp_path))]))
    declared, tiers = [], hardware_tiers.scratch_tiers
    monkeypatch.setattr(hardware_tiers, "scratch_tiers", lambda cap, held, **k: declared.append(held) or tiers(cap, held, **k))
    home, peer = fisher_replicas(model, fit, routes_of(model, fit, 1), 2)
    stage._fit_fisher(*home[:4], 1, home.guard, peers=[peer])
    assert len(declared) == 2 and declared[0] == declared[1] and declared[0][0]["max_bytes"] > 0


# --- R2: a batch above one, the routed blend, and the writer's page

def test_packed_rows_replay_each_batch_whole():
    gen = torch.Generator().manual_seed(43)
    experts = SimpleNamespace(num_experts=4, gate_up_proj=torch.randn(4, 12, 4, generator=gen),
                              down_proj=torch.randn(4, 4, 6, generator=gen), act_fn=torch.nn.functional.silu)
    ids, weights = torch.randint(0, 4, (3, 5, 2), generator=gen), torch.rand(3, 5, 2, generator=gen)
    hidden = torch.randn(3, 5, 4, generator=gen)
    groups = {"gate_up_proj": {e: (f"{e}.gu",) for e in range(4)}, "down_proj": {e: (f"{e}.down",) for e in range(4)}}

    def capture(batches):
        grams = {(f"{e}.{role}",): stage._FitGram(cols) for e in range(4) for role, cols in (("gu", 4), ("down", 6))}
        rows = stage._PackedFitRows(experts, groups, ids, grams, 32, batches=batches)
        out = []
        for x, i, w in zip(hidden.split(batches), ids.split(batches), weights.split(batches)):
            i, w = i.reshape(-1, 2), w.reshape(-1, 2)
            out.append(rows(lambda: (i, w), x.reshape(-1, 4), i, w))
        return torch.cat(out), grams
    out, grams = capture([2, 1])
    for expert in range(4):  # The native loop: slot then token order within one forward.
        native = stage._FitGram(4)
        for x, i in zip(hidden.split([2, 1]), ids.split([2, 1])):
            slot, token = torch.where(i.reshape(-1, 2).T == expert)
            native.accumulate(x.reshape(-1, 4)[token], 32)
        assert native.count == grams[f"{expert}.gu",].count
        assert all(map(torch.equal, native.host_tensors()[:2], grams[f"{expert}.gu",].host_tensors()[:2]))
    single, _ = capture([1, 1, 1])
    assert torch.allclose(out, single, atol=1e-5)
    with pytest.raises(ValueError, match="differ from this forward's batch"):  # The default is one sequence per forward.
        rows = stage._PackedFitRows(experts, groups, ids, capture([1, 1, 1])[1], 32)
        rows(lambda: (ids[:2].reshape(-1, 2), None), hidden[:2].reshape(-1, 4), ids[:2].reshape(-1, 2), weights[:2].reshape(-1, 2))


def test_eager_replay_of_a_batch_above_one_keeps_every_routed_row(tmp_path):
    """The replay takes the dispatch of the whole forward. A table of one sequence would give half of the rows."""
    from tests.dag_fixtures.layer_major_stage1 import tiny

    model, _ = tiny("qwen3_moe")
    fit = torch.randint(0, 64, (5, 9), generator=torch.Generator().manual_seed(22))
    routes = capture_routes(model, {i: layer.mlp.experts for i, layer in enumerate(model.model.layers)}, {"fit": fit}, batch=2)
    build = lambda: eager_replica(deepcopy(model), fit, routes)
    home = build()
    grams = {n: g for out in stage._fit_layers(home.model, None, fit, home.roster, home.traces, 3, home.guard, 2, batch=2) for n, g in out.items()}
    slots = sum(g.count for n, g in grams.items() if n[0].endswith("down"))
    assert slots == sum(ids.numel() for ids, _ in home.traces.values())
    serial = published(build(), (), tmp_path / "serial", 2)
    assert published(build(), [build(), build()], tmp_path / "three", 2) == serial


@pytest.mark.parametrize("batch", [1, 2])
def test_routed_blend_with_replicas_writes_the_serial_hessians(tmp_path, draw, order, batch):
    """``moe_hessian_eps``: the gate/up inputs reach Tessera in batch order, and each expert gets the serial bytes."""
    model, fit = draw
    routes = routes_of(model, fit, batch)

    def run(count):
        home, *peers = fisher_replicas(model, fit, routes, count)
        root = tmp_path / f"{count}"
        root.mkdir()
        names = {n: n for layer in home.roster.values() for dense, stack in layer
                 for n in (*dense, *(n for experts in (stack[1] if stack else {}).values() for group in experts.values() for n in group))}
        writes = stage._FitWrites(root, names, home.guard, 1 << 30)
        routed = stage._RoutedFit(dict(moe_hessian_eps=0.1), writes, {m: f"layer-{i}" for i, m in enumerate(home.traces)})
        passes = stage._fit_layers(home.model, None, fit, home.roster, home.traces, 3, home.guard, 2, batch=batch,
                                   routed=routed, writes=writes, peers=peers)
        entries, *records = writes.write_layers(passes, SimpleNamespace(require_unchanged=lambda: None), cuda=False)
        return codec.encoded([entries, *records, routed.receipts]), {n: file_sha256hex(root / e["path"]) for n, e in entries.items()}
    serial = run(1)
    assert len(serial[1]) > 80
    for count in (2, 3):
        assert run(count) == serial


def test_the_writer_charges_the_page_of_the_maximum(tmp_path):
    writes = stage._FitWrites(tmp_path, {}, SimpleNamespace(device="cpu"), 1 << 30)
    writes.ahead = True
    size = 4 * 6**2
    charge, ahead = writes._charge(6, 2)
    assert ahead and charge - stage._write_bytes(6, 2) == (
        memory_management.pinned_allocation_bytes(size) - size + memory_management.pinned_allocation_bytes(4))
