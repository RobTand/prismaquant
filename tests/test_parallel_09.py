"""Replicated PACT Gram and Fisher capture gives the serial bytes. CPU only, real worker threads, less than 64 MiB.

The oracle is the one-replica path. The draws are random FP32, so a different addition order changes the bits: each
parity test has a control that shows it."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from threading import Event, Lock
from types import SimpleNamespace

import pytest
import torch

from prismaquant import memory_management, pact_campaign_fisher as fisher_stage, pact_campaign_hessian as stage
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_fisher import FisherFold, FisherShard, OutputFisher, draw_sizes
from prismaquant.pact_campaign_probe import capture_routes
from prismaquant.tessera_calibration_forward import (
    capture_activation_statistics, capture_replicated_statistics, replica_devices, replica_windows,
)
from tests.test_pact_campaign_hessian import clone_files  # noqa: F401  (the MTP fixture's clone double)

WAIT = 60  # A failure bound for a worker that never signals. No assertion reads a clock.


def reversed_windows(run, items, replicas, devices=None):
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
    return replica_windows(last_first, enumerate(items), replicas, devices or ["cpu"] * count)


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


def test_a_dead_replica_raises_after_its_peers_end():
    ended = []

    def run(r, item):
        if item == 1:
            raise RuntimeError("replica died")
        ended.append(item)
        return item
    walk = replica_windows(run, range(9), range(3), ["cpu"] * 3)
    assert next(walk) == 0
    with pytest.raises(RuntimeError, match="replica died"):
        next(walk)
    assert sorted(ended) == [0, 2]  # The window is joined, and no later window starts.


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
            part = list(batches[j])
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
    from tests.test_layer_major_stage1 import tiny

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
    from tests.test_pact_campaign_hessian import _TinyMtpExperts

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
    from tests.test_pact_campaign_hessian import fit_fixture, grad_forward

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
    from tests import test_pact_campaign_hessian as campaign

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
    campaign.test_capture_mtp_hessians_collection_wire_mtp_and_export_arm(tmp_path, monkeypatch, clone_files)
    assert files["serial"] == files["peered"] and "hout_diags.safetensors" in files["serial"]


def test_replica_devices_and_load_contracts():
    assert replica_devices(["cuda"]) == ["cuda"]  # One device keeps its name.
    assert replica_devices(["cpu", "cpu"]) == [torch.device("cpu", 0)] * 2
    with pytest.raises(ValueError, match="distinct devices of one class"):
        replica_devices(["cpu", "mps"])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "get_device_name", lambda d: "A" if d.index < 2 else "B")
        assert len(replica_devices(["cuda", "cuda:1"])) == 2
        for devices in (["cuda", "cuda:0"], ["cuda:0", "cuda:2"]):  # The same device twice, and two device classes.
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
    from tests.test_tessera_campaign_packed import EXPERT_PREFIX, _RoutedModel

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
    from tests.test_tessera_campaign_packed import EXPERT_PREFIX, _RoutedModel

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
